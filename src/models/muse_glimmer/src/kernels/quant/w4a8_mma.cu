#include "kernels/quant/w4a8_mma.h"

#include "core/mask_cuda_check.h"

#include <cooperative_groups.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace mask::kernels {
namespace {

constexpr std::uint32_t kVecThreads = 1024;
constexpr std::uint32_t kVecWarps = kVecThreads / 32u;
constexpr std::uint32_t kTileBytes = static_cast<std::uint32_t>(kMmaTileBytes);
constexpr std::uint32_t kNone = 0xFFFFFFFFu;
constexpr std::uint32_t kHeadCtaCols = 256u;  // 16 row-tiles = 256 vocab rows per CTA

#define MASK_TILED_SLAB(noct) ((noct) * 2080u)

// ---------------------------------------------------------------------------------------------
// Warp & block reduction helpers (hardware redux.sync on sm_80+, shuffle tree on sm_75)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__device__ __forceinline__ std::int32_t warp_sum_i(std::int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xFFFFFFFFu, v);
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  }
  return v;
#endif
}

__device__ __forceinline__ float warp_max_nonneg_f(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(v)));
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  }
  return v;
#endif
}

__device__ __forceinline__ float block_sum_f(float v, float* red, std::uint32_t n_warps = kVecWarps) {
  v = warp_sum_f(v);
  if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32u) {
    float s = threadIdx.x < n_warps ? red[threadIdx.x] : 0.0f;
    s = warp_sum_f(s);
    if (threadIdx.x == 0u) red[0] = s;
  }
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ float block_max_f(float v, float* red, std::uint32_t n_warps = kVecWarps) {
  v = warp_max_nonneg_f(v);
  if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32u) {
    float m = threadIdx.x < n_warps ? red[threadIdx.x] : 0.0f;
    m = warp_max_nonneg_f(m);
    if (threadIdx.x == 0u) red[0] = m;
  }
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ float sigmoid_f(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_mul_f(float gate, float up) {
  return gate * sigmoid_f(gate) * up;
}

__device__ __forceinline__ float ld_parts_f(const float* base, std::uint64_t seg_stride,
                                            std::uint32_t n_seg, std::uint64_t idx) {
  float s = base[idx];
  for (std::uint32_t seg = 1u; seg < n_seg; ++seg) {
    s += base[seg * seg_stride + idx];
  }
  return s;
}

__device__ __forceinline__ void ld8_f(const float* p, float o[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
  o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void st8_f(float* p, const float v[8]) {
  reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void ld8_parts_f(const float* base, std::uint64_t seg_stride,
                                            std::uint32_t n_seg, std::uint64_t idx, float o[8]) {
  ld8_f(base + idx, o);
  for (std::uint32_t seg = 1u; seg < n_seg; ++seg) {
    float p[8];
    ld8_f(base + seg * seg_stride + idx, p);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] += p[j];
  }
}

__device__ __forceinline__ void ld8_bf16_w(const __nv_bfloat16* p, bool centered, float o[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  const float bias = centered ? 1.0f : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint16_t lo = static_cast<std::uint16_t>(words[i] & 0xFFFFu);
    const std::uint16_t hi = static_cast<std::uint16_t>(words[i] >> 16);
    o[2 * i + 0] = __uint_as_float(static_cast<std::uint32_t>(lo) << 16) + bias;
    o[2 * i + 1] = __uint_as_float(static_cast<std::uint32_t>(hi) << 16) + bias;
  }
}

// ---------------------------------------------------------------------------------------------
// GPU FRAC_Q4_256 -> 16x256 MMA Tile Repacker
// ---------------------------------------------------------------------------------------------

__global__ void repack_frac_q4_rows_kernel(
    const std::uint8_t* __restrict__ weight_packed,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ weight_offset,
    int cols,
    std::uint8_t* __restrict__ dst_tiles,
    int dst_row_offset) {
  const std::uint32_t g = blockIdx.x;
  const std::uint32_t r_local = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t n_groups = static_cast<std::uint32_t>(cols) >> 8;

  const std::uint32_t dst_row = static_cast<std::uint32_t>(dst_row_offset) + r_local;
  const std::uint32_t rt = dst_row >> 4;
  const std::uint32_t rr = dst_row & 15u;
  const std::uint32_t grp = rr & 7u;
  const std::uint32_t half = rr >> 3;

  std::uint8_t* tile = dst_tiles + (static_cast<std::uint64_t>(rt) * n_groups + g) * kTileBytes;
  const std::uint16_t* src_u16 = reinterpret_cast<const std::uint16_t*>(
      weight_packed + static_cast<std::uint64_t>(r_local) * (static_cast<std::uint64_t>(cols) >> 1) +
      static_cast<std::uint64_t>(g) * 128u);

#pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const std::uint32_t u = lane + static_cast<std::uint32_t>(iter) * 32u;
    const std::uint16_t word = src_u16[u];
    const std::uint32_t step = u >> 3;
    const std::uint32_t h = (u >> 2) & 1u;
    const std::uint32_t tig = u & 3u;
    const std::uint32_t tile_lane = grp * 4u + tig;
    const std::uint32_t at = tile_lane * 64u + step * 8u + (2u * h + half) * 2u;
    *reinterpret_cast<std::uint16_t*>(tile + at) = word;
  }

  if (lane == 0u) {
    const std::uint64_t sidx = static_cast<std::uint64_t>(r_local) * n_groups + g;
    const float sc = __half2float(weight_scale[sidx]);
    const float off = __half2float(weight_offset[sidx]);
    // w = (q + off) * sc = sc * (q - 8) + c, where c = sc * (off + 8.0f).
    const float c = sc * (off + 8.0f);
    *reinterpret_cast<float2*>(tile + 2048u + grp * 16u + half * 8u) = make_float2(sc, c);
  }
}

// ---------------------------------------------------------------------------------------------
// Native MMA + Fast 2-op __byte_perm Nibble Unpack + Fast 2-op lop3 Affine W4->FP/BF16 Dequant
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_s8(std::int32_t c[4], const std::uint32_t a[4],
                                       std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(b0));
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[2]), "r"(b1));
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(c[2]), "+r"(c[3])
      : "r"(a[1]), "r"(b0));
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(c[2]), "+r"(c[3])
      : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16_or_f16(float c[4], std::uint32_t a0, std::uint32_t a1,
                                                std::uint32_t a2, std::uint32_t a3,
                                                std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b0));
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// 2-instruction __byte_perm nibble unpack (Strata trick): expands nibbles [0..3] or [4..7]
// of a 32-bit word into 4 unsigned s8 bytes (0..15).
__device__ __forceinline__ std::uint32_t spread4_lo(std::uint32_t w) {
  return __byte_perm(w, w >> 4, 0x5140u) & 0x0F0F0F0Fu;
}
__device__ __forceinline__ std::uint32_t spread4_hi(std::uint32_t w) {
  return __byte_perm(w, w >> 4, 0x7362u) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ std::int32_t dp4a_s32(std::uint32_t a, std::uint32_t b, std::int32_t acc) {
  asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(a), "r"(b));
  return acc;
}

// Fast 2-op lop3 + fma affine W4 -> FP32 dequantizer (exact for ALL 16 nibbles and ALL offsets!).
// w = sc * (q - 8) + c = (16 + q) * sc + (c - 24 * sc).
template <int Bit>
__device__ __forceinline__ float affine4_f32(std::uint32_t q, float sc, float bias) {
  std::uint32_t bits;
  if constexpr (Bit <= 19) q <<= (19 - Bit);
  else q >>= (Bit - 19);
  asm("lop3.b32 %0, %1, 0x00780000, 0x41800000, 0xea;" : "=r"(bits) : "r"(q));
  return __fmaf_rn(__uint_as_float(bits), sc, bias);
}

__device__ __forceinline__ std::uint32_t pack_mma16_pair(float lo_v, float hi_v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi_v), "f"(lo_v));
  return out;
#else
  return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(lo_v))) |
         (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hi_v))) << 16);
#endif
}

template <int Bit>
__device__ __forceinline__ std::uint32_t affine4_pair(std::uint32_t q, float sc, float bias) {
  return pack_mma16_pair(affine4_f32<Bit>(q, sc, bias), affine4_f32<Bit + 4>(q, sc, bias));
}

// ---------------------------------------------------------------------------------------------
// GEMM Args + Fast M=1 dp4a Vector GEMV (Zero M=2..8 waste!)
// ---------------------------------------------------------------------------------------------

struct GemmArgs {
  const std::uint8_t* tiles;
  const std::int8_t* codes;
  const std::int8_t* codes_hi;
  const float* scale;
  const std::int32_t* gsum;
  float* out;
  std::uint64_t out_seg_stride;
  std::uint32_t n_rt;
  std::uint32_t n_groups;
  std::uint32_t k_split;
  std::uint32_t n_tok;
  std::uint32_t code_stride;
  std::uint32_t gsum_stride;
  std::uint32_t out_stride;
  std::uint32_t upc;
  std::uint32_t tcc;
};

// M == 1 coalesced dp4a vector GEMV directly on 16x256 MMA tiles (bit-exact to m16n8k32!).
// KW == 1: 8 warps/CTA (8 row-tiles/CTA); KW == 4 or 8: KW warps/CTA share 1 row-tile via smem.
template <int KW>
__global__ void __launch_bounds__(KW == 1 ? 256 : (KW * 32)) w4a8_gemv_m1_dp4a_kernel(GemmArgs a) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t rt = (KW == 1) ? (blockIdx.x * 8u + warp) : blockIdx.x;
  if (rt >= a.n_rt) return;

  const std::uint32_t g0 =
      (KW == 1) ? 0u : static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp) * a.n_groups / KW);
  const std::uint32_t g1 =
      (KW == 1) ? a.n_groups
                : static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp + 1u) * a.n_groups / KW);

  const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups + g0) * kTileBytes;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (std::uint32_t g = g0; g < g1; ++g) {
    const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
    const uint4 w0 = __ldg(wp + 0);
    const uint4 w1 = __ldg(wp + 1);
    const uint4 w2 = __ldg(wp + 2);
    const uint4 w3 = __ldg(wp + 3);
    const float4 gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));

    const uint4* xp = reinterpret_cast<const uint4*>(a.codes + g * 256u + tig * 64u);
    const uint4 x0 = xp[0];
    const uint4 x1 = xp[1];
    const uint4 x2 = xp[2];
    const uint4 x3 = xp[3];

    std::int32_t d0 = 0;
    std::int32_t d1 = 0;
    auto step_dp = [&](std::uint32_t lo, std::uint32_t hi, std::uint32_t b0, std::uint32_t b1) {
      d0 = dp4a_s32(spread4_lo(lo), b0, d0);
      d1 = dp4a_s32(spread4_hi(lo), b0, d1);
      d0 = dp4a_s32(spread4_lo(hi), b1, d0);
      d1 = dp4a_s32(spread4_hi(hi), b1, d1);
    };
    step_dp(w0.x, w0.y, x0.x, x0.y);
    step_dp(w0.z, w0.w, x0.z, x0.w);
    step_dp(w1.x, w1.y, x1.x, x1.y);
    step_dp(w1.z, w1.w, x1.z, x1.w);
    step_dp(w2.x, w2.y, x2.x, x2.y);
    step_dp(w2.z, w2.w, x2.z, x2.w);
    step_dp(w3.x, w3.y, x3.x, x3.y);
    step_dp(w3.z, w3.w, x3.z, x3.w);

    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);

    if (tig == 0u) {
      const std::int32_t sg = a.gsum[g];
      const float fsg = static_cast<float>(sg);
      acc0 = fmaf(gt.x, static_cast<float>(d0 - 8 * sg), fmaf(gt.y, fsg, acc0));
      acc1 = fmaf(gt.z, static_cast<float>(d1 - 8 * sg), fmaf(gt.w, fsg, acc1));
    }
    tp += kTileBytes;
  }

  if constexpr (KW == 1) {
    if (tig == 0u) {
      const float sc = a.scale[0];
      a.out[rt * 16u + grp] = acc0 * sc;
      a.out[rt * 16u + grp + 8u] = acc1 * sc;
    }
  } else {
    __shared__ float sm[KW][16];
    if (tig == 0u) {
      sm[warp][grp] = acc0;
      sm[warp][grp + 8u] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16u) {
      float sum = sm[0][threadIdx.x];
#pragma unroll
      for (int w = 1; w < KW; ++w) sum += sm[w][threadIdx.x];
      a.out[rt * 16u + threadIdx.x] = sum * a.scale[0];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Zero-DRAM-Scratch CTA-Local K-Parallelism Narrow GEMM (M <= 16, split == 1, KW = 4 or 8)
// ---------------------------------------------------------------------------------------------

template <int NTG, int PL, int KW>
__global__ void __launch_bounds__(KW * 32) w4a8_gemm_local_k_kernel(GemmArgs a) {
  __shared__ float red[KW][16][8 * NTG];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t rt = blockIdx.x;
  if (rt >= a.n_rt) return;

  const std::uint32_t g0 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp) * a.n_groups / KW);
  const std::uint32_t g1 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp + 1u) * a.n_groups / KW);

  float acc[NTG][4];
#pragma unroll
  for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tg][i] = 0.0f;

  if (g0 < g1) {
    const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups + g0) * kTileBytes;
    uint4 w[4];
    float4 gt;
    {
      const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
#pragma unroll
      for (int i = 0; i < 4; ++i) w[i] = __ldg(wp + i);
      gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    }

    for (std::uint32_t g = g0; g < g1; ++g) {
      uint4 wn[4];
      float4 gtn = gt;
      if (g + 1u < g1) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + kTileBytes + lane * 64u);
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = __ldg(wp + i);
        gtn = __ldg(reinterpret_cast<const float4*>(tp + kTileBytes + 2048u + grp * 16u));
      }

      std::int32_t c[PL][NTG][4];
#pragma unroll
      for (int p = 0; p < PL; ++p)
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
          for (int i = 0; i < 4; ++i) c[p][tg][i] = 0;

      std::int32_t gs[NTG][2];
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::uint32_t ta = static_cast<std::uint32_t>(tg) * 8u + 2u * tig;
        gs[tg][0] = ta < a.n_tok ? a.gsum[static_cast<std::uint64_t>(ta) * a.gsum_stride + g] : 0;
        gs[tg][1] = (ta + 1u) < a.n_tok
                        ? a.gsum[static_cast<std::uint64_t>(ta + 1u) * a.gsum_stride + g]
                        : 0;
      }

#pragma unroll
      for (std::uint32_t hb = 0; hb < 2u; ++hb) {
        uint4 bq[PL][NTG][2];
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
          const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + grp;
          const std::uint64_t at =
              static_cast<std::uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
#pragma unroll
          for (int p = 0; p < PL; ++p) {
            bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
            bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (tok < a.n_tok) {
            bq[0][tg][0] = *reinterpret_cast<const uint4*>(a.codes + at);
            bq[0][tg][1] = *reinterpret_cast<const uint4*>(a.codes + at + 16u);
            if constexpr (PL == 2) {
              bq[1][tg][0] = *reinterpret_cast<const uint4*>(a.codes_hi + at);
              bq[1][tg][1] = *reinterpret_cast<const uint4*>(a.codes_hi + at + 16u);
            }
          }
        }
#pragma unroll
        for (std::uint32_t s4 = 0; s4 < 4u; ++s4) {
          const std::uint32_t s = hb * 4u + s4;
          const uint4 wv = w[s >> 1];
          const std::uint32_t lo = (s & 1u) ? wv.z : wv.x;
          const std::uint32_t hi = (s & 1u) ? wv.w : wv.y;
          const std::uint32_t av[4] = {spread4_lo(lo), spread4_hi(lo), spread4_lo(hi),
                                       spread4_hi(hi)};
#pragma unroll
          for (int tg = 0; tg < NTG; ++tg) {
            const uint4 bv = bq[0][tg][s4 >> 1];
            mma_s8(c[0][tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
            if constexpr (PL == 2) {
              const uint4 hv = bq[1][tg][s4 >> 1];
              mma_s8(c[1][tg], av, (s4 & 1u) ? hv.z : hv.x, (s4 & 1u) ? hv.w : hv.y);
            }
          }
        }
      }

#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::int32_t sa = gs[tg][0];
        const std::int32_t sb = gs[tg][1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::int32_t dot = c[0][tg][i];
          if constexpr (PL == 2) dot += c[1][tg][i] * 256;
          const std::int32_t sg = (i & 1) ? sb : sa;
          const float sc = (i < 2) ? gt.x : gt.z;
          const float cc = (i < 2) ? gt.y : gt.w;
          acc[tg][i] = fmaf(sc, static_cast<float>(dot - 8 * sg),
                            fmaf(cc, static_cast<float>(sg), acc[tg][i]));
        }
      }

#pragma unroll
      for (int i = 0; i < 4; ++i) w[i] = wn[i];
      gt = gtn;
      tp += kTileBytes;
    }
  }

#pragma unroll
  for (int tg = 0; tg < NTG; ++tg) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
      const std::uint32_t row = grp + (i >= 2 ? 8u : 0u);
      red[warp][row][tok] = acc[tg][i];
    }
  }
  __syncthreads();

  constexpr std::uint32_t kTotalOut = 16u * 8u * static_cast<std::uint32_t>(NTG);
  for (std::uint32_t idx = threadIdx.x; idx < kTotalOut; idx += static_cast<std::uint32_t>(KW) * 32u) {
    const std::uint32_t row = idx / (8u * static_cast<std::uint32_t>(NTG));
    const std::uint32_t tok = idx - row * (8u * static_cast<std::uint32_t>(NTG));
    if (tok < a.n_tok) {
      float sum = red[0][row][tok];
#pragma unroll
      for (int w = 1; w < KW; ++w) sum += red[w][row][tok];
      a.out[static_cast<std::uint64_t>(tok) * a.out_stride + rt * 16u + row] = sum * a.scale[tok];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// General Small-M / Split-K W4A8 & W4A16 MMA Kernel (upgraded with 2-op __byte_perm unpack)
// ---------------------------------------------------------------------------------------------

template <int NTG, int PL>
__global__ void __launch_bounds__(256) w4a8_gemm_kernel(GemmArgs a) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t unit = blockIdx.x * a.upc + warp / a.tcc;
  const std::uint32_t chunk = warp % a.tcc;
  const std::uint32_t rt = unit / a.k_split;
  const std::uint32_t seg = unit - rt * a.k_split;
  const std::uint32_t tok0 = chunk * (8u * NTG);
  const std::uint32_t g0 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(seg) * a.n_groups / a.k_split);
  const std::uint32_t g1 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(seg + 1u) * a.n_groups / a.k_split);
  const bool live = warp < a.upc * a.tcc && rt < a.n_rt && tok0 < a.n_tok && g0 < g1;
  if (!live) return;

  const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups + g0) * kTileBytes;
  constexpr bool kAhead2 = (NTG == 2 && PL == 1);

  uint4 w[4];
  uint4 w1[4];
  float4 gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 gt1 = gt;
  {
    const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldg(wp + i);
    gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    if (kAhead2 && g0 + 1u < g1) {
      const uint4* wq = reinterpret_cast<const uint4*>(tp + kTileBytes + lane * 64u);
#pragma unroll
      for (int i = 0; i < 4; ++i) w1[i] = __ldg(wq + i);
      gt1 = __ldg(reinterpret_cast<const float4*>(tp + kTileBytes + 2048u + grp * 16u));
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) w1[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float acc[NTG][4];
#pragma unroll
  for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tg][i] = 0.0f;

  for (std::uint32_t g = g0; g < g1; ++g) {
    uint4 w2[4];
    float4 gt2 = gt1;
#pragma unroll
    for (int i = 0; i < 4; ++i) w2[i] = w1[i];
    if (g + (kAhead2 ? 2u : 1u) < g1) {
      const std::uint8_t* np = tp + (kAhead2 ? 2u : 1u) * kTileBytes;
      const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
#pragma unroll
      for (int i = 0; i < 4; ++i) w2[i] = __ldg(wp + i);
      gt2 = __ldg(reinterpret_cast<const float4*>(np + 2048u + grp * 16u));
    }

    std::int32_t c[PL][NTG][4];
#pragma unroll
    for (int p = 0; p < PL; ++p)
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
        for (int i = 0; i < 4; ++i) c[p][tg][i] = 0;

    std::int32_t gs[NTG][2];
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
      const std::uint32_t ta = tok0 + static_cast<std::uint32_t>(tg) * 8u + 2u * tig;
      gs[tg][0] = ta < a.n_tok ? a.gsum[static_cast<std::uint64_t>(ta) * a.gsum_stride + g] : 0;
      gs[tg][1] = (ta + 1u) < a.n_tok
                      ? a.gsum[static_cast<std::uint64_t>(ta + 1u) * a.gsum_stride + g]
                      : 0;
    }

#pragma unroll
    for (std::uint32_t hb = 0; hb < 2u; ++hb) {
      uint4 bq[PL][NTG][2];
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::uint32_t tok = tok0 + static_cast<std::uint32_t>(tg) * 8u + grp;
        const std::uint64_t at =
            static_cast<std::uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
#pragma unroll
        for (int p = 0; p < PL; ++p) {
          bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
          bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tok < a.n_tok) {
          bq[0][tg][0] = *reinterpret_cast<const uint4*>(a.codes + at);
          bq[0][tg][1] = *reinterpret_cast<const uint4*>(a.codes + at + 16u);
          if constexpr (PL == 2) {
            bq[1][tg][0] = *reinterpret_cast<const uint4*>(a.codes_hi + at);
            bq[1][tg][1] = *reinterpret_cast<const uint4*>(a.codes_hi + at + 16u);
          }
        }
      }
#pragma unroll
      for (std::uint32_t s4 = 0; s4 < 4u; ++s4) {
        const std::uint32_t s = hb * 4u + s4;
        const uint4 wv = w[s >> 1];
        const std::uint32_t lo = (s & 1u) ? wv.z : wv.x;
        const std::uint32_t hi = (s & 1u) ? wv.w : wv.y;
        const std::uint32_t av[4] = {spread4_lo(lo), spread4_hi(lo), spread4_lo(hi),
                                     spread4_hi(hi)};
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
          const uint4 bv = bq[0][tg][s4 >> 1];
          mma_s8(c[0][tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
          if constexpr (PL == 2) {
            const uint4 hv = bq[1][tg][s4 >> 1];
            mma_s8(c[1][tg], av, (s4 & 1u) ? hv.z : hv.x, (s4 & 1u) ? hv.w : hv.y);
          }
        }
      }
    }

#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
      const std::int32_t sa = gs[tg][0];
      const std::int32_t sb = gs[tg][1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::int32_t dot = c[0][tg][i];
        if constexpr (PL == 2) dot += c[1][tg][i] * 256;
        const std::int32_t sg = (i & 1) ? sb : sa;
        const float sc = (i < 2) ? gt.x : gt.z;
        const float cc = (i < 2) ? gt.y : gt.w;
        acc[tg][i] = fmaf(sc, static_cast<float>(dot - 8 * sg),
                          fmaf(cc, static_cast<float>(sg), acc[tg][i]));
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = kAhead2 ? w1[i] : w2[i];
      w1[i] = w2[i];
    }
    gt = kAhead2 ? gt1 : gt2;
    gt1 = gt2;
    tp += kTileBytes;
  }

  float* out = a.out + seg * a.out_seg_stride;
#pragma unroll
  for (int tg = 0; tg < NTG; ++tg) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t tok = tok0 + static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
      const std::uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
      if (tok < a.n_tok) {
        out[static_cast<std::uint64_t>(tok) * a.out_stride + row] = acc[tg][i] * a.scale[tok];
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Fast W4->BF16 Tensor-Core MMA GEMM (Strata turbo16 lop3 2-op affine dequant, M <= 16)
// Uses identical K-permutation on W and X: lane tig owns 4*tig + [0,1] and 4*tig + [2,3].
// ---------------------------------------------------------------------------------------------

template <int NTG, int KW>
__global__ void __launch_bounds__(KW * 32) w4a16_bf16_turbo_kernel(
    const std::uint8_t* __restrict__ tiles,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    std::uint32_t n_rt, std::uint32_t n_groups,
    std::uint32_t n_tok, std::uint32_t x_stride, std::uint32_t out_stride) {
  __shared__ float red[KW][16][8 * NTG];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t rt = blockIdx.x;
  if (rt >= n_rt) return;

  const std::uint32_t g0 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp) * n_groups / KW);
  const std::uint32_t g1 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp + 1u) * n_groups / KW);

  float acc[NTG][4];
#pragma unroll
  for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tg][i] = 0.0f;

  const std::uint8_t* tp = tiles + (static_cast<std::uint64_t>(rt) * n_groups + g0) * kTileBytes;
  for (std::uint32_t g = g0; g < g1; ++g) {
    const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
    uint4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldg(wp + i);
    const float4 gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    const float sc0 = gt.x;
    const float b0 = gt.y - 24.0f * gt.x;
    const float sc8 = gt.z;
    const float b8 = gt.w - 24.0f * gt.z;

    // Accumulate each 256-col group in fresh FP32 fragment then add with __fadd_rn (Strata precision trick).
    float frag[NTG][4];
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
      for (int i = 0; i < 4; ++i) frag[tg][i] = 0.0f;

#pragma unroll
    for (std::uint32_t s = 0; s < 8u; ++s) {
      const uint4 wv = w[s >> 1];
      const std::uint32_t lo = (s & 1u) ? wv.z : wv.x;
      const std::uint32_t hi = (s & 1u) ? wv.w : wv.y;

      const std::uint32_t a0_h0 = affine4_pair<0>(lo, sc0, b0);
      const std::uint32_t a1_h0 = affine4_pair<16>(lo, sc8, b8);
      const std::uint32_t a2_h0 = affine4_pair<8>(lo, sc0, b0);
      const std::uint32_t a3_h0 = affine4_pair<24>(lo, sc8, b8);

      const std::uint32_t a0_h1 = affine4_pair<0>(hi, sc0, b0);
      const std::uint32_t a1_h1 = affine4_pair<16>(hi, sc8, b8);
      const std::uint32_t a2_h1 = affine4_pair<8>(hi, sc0, b0);
      const std::uint32_t a3_h1 = affine4_pair<24>(hi, sc8, b8);

#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + grp;
        std::uint32_t xb0 = 0u, xb1 = 0u, xb2 = 0u, xb3 = 0u;
        if (tok < n_tok) {
          const float* xp = x_f32 + static_cast<std::uint64_t>(tok) * x_stride +
                            g * 256u + s * 32u + tig * 4u;
          const float4 v0 = *reinterpret_cast<const float4*>(xp);
          const float4 v1 = *reinterpret_cast<const float4*>(xp + 16u);
          xb0 = pack_mma16_pair(v0.x, v0.y);
          xb1 = pack_mma16_pair(v0.z, v0.w);
          xb2 = pack_mma16_pair(v1.x, v1.y);
          xb3 = pack_mma16_pair(v1.z, v1.w);
        }
        mma_bf16_or_f16(frag[tg], a0_h0, a1_h0, a2_h0, a3_h0, xb0, xb1);
        mma_bf16_or_f16(frag[tg], a0_h1, a1_h1, a2_h1, a3_h1, xb2, xb3);
      }
    }

#pragma unroll
    for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[tg][i] = __fadd_rn(acc[tg][i], frag[tg][i]);
    tp += kTileBytes;
  }

#pragma unroll
  for (int tg = 0; tg < NTG; ++tg) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
      const std::uint32_t row = grp + (i >= 2 ? 8u : 0u);
      red[warp][row][tok] = acc[tg][i];
    }
  }
  __syncthreads();

  constexpr std::uint32_t kTotalOut = 16u * 8u * static_cast<std::uint32_t>(NTG);
  for (std::uint32_t idx = threadIdx.x; idx < kTotalOut; idx += static_cast<std::uint32_t>(KW) * 32u) {
    const std::uint32_t row = idx / (8u * static_cast<std::uint32_t>(NTG));
    const std::uint32_t tok = idx - row * (8u * static_cast<std::uint32_t>(NTG));
    if (tok < n_tok) {
      float sum = red[0][row][tok];
#pragma unroll
      for (int w = 1; w < KW; ++w) sum += red[w][row][tok];
      out_f32[static_cast<std::uint64_t>(tok) * out_stride + rt * 16u + row] = sum;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// DFlash2 Joint Context + Noise K/V GEMM (loads each KV weight tile ONCE for BOTH batches!)
// ---------------------------------------------------------------------------------------------

struct JointKvArgs {
  const std::uint8_t* tiles;
  const std::int8_t* ctx_codes;
  const std::int8_t* ctx_codes_hi;
  const float* ctx_scale;
  const std::int32_t* ctx_gsum;
  const std::int8_t* noise_codes;
  const std::int8_t* noise_codes_hi;
  const float* noise_scale;
  const std::int32_t* noise_gsum;
  float* out_ctx;
  float* out_noise;
  std::uint32_t n_rt;
  std::uint32_t n_groups;
  std::uint32_t n_ctx;
  std::uint32_t n_noise;
  std::uint32_t ctx_code_stride;
  std::uint32_t ctx_gsum_stride;
  std::uint32_t noise_code_stride;
  std::uint32_t noise_gsum_stride;
  std::uint32_t out_stride;
};

template <int PL, int KW>
__global__ void __launch_bounds__(KW * 32) w4a8_gemm_joint_kv_kernel(JointKvArgs a) {
  // 2 batches (0=ctx, 1=noise) x KW warps x 16 rows x 16 tokens -> 8 KiB (KW=4)
  __shared__ float red[2][KW][16][16];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t rt = blockIdx.x;
  if (rt >= a.n_rt) return;

  const std::uint32_t g0 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp) * a.n_groups / KW);
  const std::uint32_t g1 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp + 1u) * a.n_groups / KW);

  float acc[2][2][4];  // [side: 0=ctx, 1=noise][tg: 0..1][4]
#pragma unroll
  for (int side = 0; side < 2; ++side)
#pragma unroll
    for (int tg = 0; tg < 2; ++tg)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[side][tg][i] = 0.0f;

  const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups + g0) * kTileBytes;
  for (std::uint32_t g = g0; g < g1; ++g) {
    const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
    uint4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldg(wp + i);
    const float4 gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));

    std::int32_t c[2][PL][2][4];
#pragma unroll
    for (int side = 0; side < 2; ++side)
#pragma unroll
      for (int p = 0; p < PL; ++p)
#pragma unroll
        for (int tg = 0; tg < 2; ++tg)
#pragma unroll
          for (int i = 0; i < 4; ++i) c[side][p][tg][i] = 0;

    std::int32_t gs[2][2][2];
#pragma unroll
    for (int tg = 0; tg < 2; ++tg) {
      const std::uint32_t ta = static_cast<std::uint32_t>(tg) * 8u + 2u * tig;
      gs[0][tg][0] = ta < a.n_ctx ? a.ctx_gsum[static_cast<std::uint64_t>(ta) * a.ctx_gsum_stride + g] : 0;
      gs[0][tg][1] = (ta + 1u) < a.n_ctx
                         ? a.ctx_gsum[static_cast<std::uint64_t>(ta + 1u) * a.ctx_gsum_stride + g]
                         : 0;
      gs[1][tg][0] = ta < a.n_noise
                         ? a.noise_gsum[static_cast<std::uint64_t>(ta) * a.noise_gsum_stride + g]
                         : 0;
      gs[1][tg][1] = (ta + 1u) < a.n_noise
                         ? a.noise_gsum[static_cast<std::uint64_t>(ta + 1u) * a.noise_gsum_stride + g]
                         : 0;
    }

#pragma unroll
    for (std::uint32_t hb = 0; hb < 2u; ++hb) {
      uint4 bq[2][PL][2][2];
#pragma unroll
      for (int tg = 0; tg < 2; ++tg) {
        const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + grp;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const std::uint32_t lim = (side == 0) ? a.n_ctx : a.n_noise;
          const std::int8_t* cp = (side == 0) ? a.ctx_codes : a.noise_codes;
          const std::int8_t* chp = (side == 0) ? a.ctx_codes_hi : a.noise_codes_hi;
          const std::uint32_t cstr = (side == 0) ? a.ctx_code_stride : a.noise_code_stride;
#pragma unroll
          for (int p = 0; p < PL; ++p) {
            bq[side][p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
            bq[side][p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (tok < lim) {
            const std::uint64_t at =
                static_cast<std::uint64_t>(tok) * cstr + g * 256u + tig * 64u + hb * 32u;
            bq[side][0][tg][0] = *reinterpret_cast<const uint4*>(cp + at);
            bq[side][0][tg][1] = *reinterpret_cast<const uint4*>(cp + at + 16u);
            if constexpr (PL == 2) {
              bq[side][1][tg][0] = *reinterpret_cast<const uint4*>(chp + at);
              bq[side][1][tg][1] = *reinterpret_cast<const uint4*>(chp + at + 16u);
            }
          }
        }
      }
#pragma unroll
      for (std::uint32_t s4 = 0; s4 < 4u; ++s4) {
        const std::uint32_t s = hb * 4u + s4;
        const uint4 wv = w[s >> 1];
        const std::uint32_t lo = (s & 1u) ? wv.z : wv.x;
        const std::uint32_t hi = (s & 1u) ? wv.w : wv.y;
        const std::uint32_t av[4] = {spread4_lo(lo), spread4_hi(lo), spread4_lo(hi),
                                     spread4_hi(hi)};
#pragma unroll
        for (int side = 0; side < 2; ++side) {
#pragma unroll
          for (int tg = 0; tg < 2; ++tg) {
            const uint4 bv = bq[side][0][tg][s4 >> 1];
            mma_s8(c[side][0][tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
            if constexpr (PL == 2) {
              const uint4 hv = bq[side][1][tg][s4 >> 1];
              mma_s8(c[side][1][tg], av, (s4 & 1u) ? hv.z : hv.x, (s4 & 1u) ? hv.w : hv.y);
            }
          }
        }
      }
    }

#pragma unroll
    for (int side = 0; side < 2; ++side) {
#pragma unroll
      for (int tg = 0; tg < 2; ++tg) {
        const std::int32_t sa = gs[side][tg][0];
        const std::int32_t sb = gs[side][tg][1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::int32_t dot = c[side][0][tg][i];
          if constexpr (PL == 2) dot += c[side][1][tg][i] * 256;
          const std::int32_t sg = (i & 1) ? sb : sa;
          const float sc = (i < 2) ? gt.x : gt.z;
          const float cc = (i < 2) ? gt.y : gt.w;
          acc[side][tg][i] = fmaf(sc, static_cast<float>(dot - 8 * sg),
                                  fmaf(cc, static_cast<float>(sg), acc[side][tg][i]));
        }
      }
    }
    tp += kTileBytes;
  }

#pragma unroll
  for (int side = 0; side < 2; ++side) {
#pragma unroll
    for (int tg = 0; tg < 2; ++tg) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
        const std::uint32_t row = grp + (i >= 2 ? 8u : 0u);
        red[side][warp][row][tok] = acc[side][tg][i];
      }
    }
  }
  __syncthreads();

  for (std::uint32_t idx = threadIdx.x; idx < 256u; idx += static_cast<std::uint32_t>(KW) * 32u) {
    const std::uint32_t row = idx >> 4;
    const std::uint32_t tok = idx & 15u;
    if (tok < a.n_ctx && a.out_ctx != nullptr) {
      float sum = red[0][0][row][tok];
#pragma unroll
      for (int w = 1; w < KW; ++w) sum += red[0][w][row][tok];
      a.out_ctx[static_cast<std::uint64_t>(tok) * a.out_stride + rt * 16u + row] =
          sum * a.ctx_scale[tok];
    }
    if (tok < a.n_noise && a.out_noise != nullptr) {
      float sum = red[1][0][row][tok];
#pragma unroll
      for (int w = 1; w < KW; ++w) sum += red[1][w][row][tok];
      a.out_noise[static_cast<std::uint64_t>(tok) * a.out_stride + rt * 16u + row] =
          sum * a.noise_scale[tok];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Overlapping cp.async Shared-Memory Tiled Prefill GEMM (+ optional Paired SwiGLU Epilogue!)
// ---------------------------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t smem_addr(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_1() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#else
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  *reinterpret_cast<std::int32_t*>(dst) = *reinterpret_cast<const std::int32_t*>(src);
}
__device__ __forceinline__ void cp_async_commit() {}
__device__ __forceinline__ void cp_async_wait_1() {}
__device__ __forceinline__ void cp_async_wait_0() {}
#endif

// When SWIGLU == true, `a.n_rt` is FFN/16 (half of stacked GU) and `up` lives at +a.n_rt row-tiles!
template <int NOCT, bool SWIGLU>
__global__ void __launch_bounds__(512, 1) w4a8_gemm_tiled_kernel(GemmArgs a) {
  extern __shared__ __align__(16) std::uint8_t gsm[];
  constexpr std::uint32_t kSlab = MASK_TILED_SLAB(NOCT);
  constexpr std::uint32_t kSums = NOCT * 2048u;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t tok0 = blockIdx.x * (8u * NOCT);
  const std::uint32_t rb = blockIdx.y / a.k_split;
  const std::uint32_t seg = blockIdx.y - rb * a.k_split;
  const std::uint32_t rt = rb * 16u + warp;
  const std::uint32_t g0 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(seg) * a.n_groups / a.k_split);
  const std::uint32_t g1 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(seg + 1u) * a.n_groups / a.k_split);
  const bool live = rt < a.n_rt && g0 < g1;
  if (g0 >= g1) return;

  const std::uint64_t up_byte_off =
      static_cast<std::uint64_t>(a.n_rt) * a.n_groups * kTileBytes;
  const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups + g0) * kTileBytes;

  uint4 wn[4], wn_u[4];
  float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 gn_u = gn;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    wn[i] = make_uint4(0u, 0u, 0u, 0u);
    wn_u[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (live) {
    const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
#pragma unroll
    for (int i = 0; i < 4; ++i) wn[i] = __ldg(wp + i);
    gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    if constexpr (SWIGLU) {
      const uint4* up = reinterpret_cast<const uint4*>(tp + up_byte_off + lane * 64u);
#pragma unroll
      for (int i = 0; i < 4; ++i) wn_u[i] = __ldg(up + i);
      gn_u = __ldg(reinterpret_cast<const float4*>(tp + up_byte_off + 2048u + grp * 16u));
    }
  }

  const std::uint32_t ch = threadIdx.x & 15u;
  const std::uint32_t tl0 = threadIdx.x >> 4;
  const std::uint32_t dst0 =
      (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
  const std::int8_t* src0 =
      a.codes + static_cast<std::uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
  const std::uint64_t src_step = static_cast<std::uint64_t>(a.code_stride) * 32u;
  const bool sum_live = threadIdx.x < 8u * NOCT && tok0 + threadIdx.x < a.n_tok;

  for (std::uint32_t b = 0; b < 2u; ++b) {
    for (std::uint32_t j = 0; j < NOCT / 4u; ++j) {
      if (tok0 + tl0 + j * 32u >= a.n_tok) {
        *reinterpret_cast<uint4*>(gsm + b * kSlab + dst0 + j * 8192u) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (threadIdx.x < 8u * NOCT && !sum_live) {
      *reinterpret_cast<std::int32_t*>(gsm + b * kSlab + kSums + threadIdx.x * 4u) = 0;
    }
  }

  auto fetch = [&](std::uint32_t g, std::uint32_t b) {
    for (std::uint32_t j = 0; j < NOCT / 4u; ++j) {
      if (tok0 + tl0 + j * 32u < a.n_tok) {
        cp_async16(gsm + b * kSlab + dst0 + j * 8192u, src0 + j * src_step + g * 256u);
      }
    }
    if (sum_live) {
      cp_async4(gsm + b * kSlab + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<std::uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
    }
    cp_async_commit();
  };

  fetch(g0, 0u);
  if (g0 + 1u < g1) {
    fetch(g0 + 1u, 1u);
    cp_async_wait_1();
  } else {
    cp_async_wait_0();
  }
  __syncthreads();

  float acc[NOCT][4];
  float acc_u[SWIGLU ? NOCT : 1][4];
#pragma unroll
  for (int o = 0; o < NOCT; ++o) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[o][i] = 0.0f;
      if constexpr (SWIGLU) acc_u[o][i] = 0.0f;
    }
  }

  for (std::uint32_t g = g0; g < g1; ++g) {
    const std::uint32_t b = (g - g0) & 1u;
    std::uint32_t av[8][4];
    std::uint32_t av_u[SWIGLU ? 8 : 1][4];
    const float4 gt = gn;
    const float4 gt_u = gn_u;
#pragma unroll
    for (std::uint32_t s = 0; s < 8u; ++s) {
      const uint4 wv = wn[s >> 1];
      const std::uint32_t lo = (s & 1u) ? wv.z : wv.x;
      const std::uint32_t hi = (s & 1u) ? wv.w : wv.y;
      av[s][0] = spread4_lo(lo);
      av[s][1] = spread4_hi(lo);
      av[s][2] = spread4_lo(hi);
      av[s][3] = spread4_hi(hi);
      if constexpr (SWIGLU) {
        const uint4 wvu = wn_u[s >> 1];
        const std::uint32_t lou = (s & 1u) ? wvu.z : wvu.x;
        const std::uint32_t hiu = (s & 1u) ? wvu.w : wvu.y;
        av_u[s][0] = spread4_lo(lou);
        av_u[s][1] = spread4_hi(lou);
        av_u[s][2] = spread4_lo(hiu);
        av_u[s][3] = spread4_hi(hiu);
      }
    }

    if (live) {
      const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
      const std::int32_t* sums = reinterpret_cast<const std::int32_t*>(gsm + b * kSlab + kSums);
      for (std::uint32_t o = 0; o < NOCT; o += 2u) {
        const std::int32_t sa0 = sums[o * 8u + 2u * tig];
        const std::int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
        const std::int32_t sa1 = sums[o * 8u + 8u + 2u * tig];
        const std::int32_t sb1 = sums[o * 8u + 8u + 2u * tig + 1u];
        std::int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
        std::int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
        std::int32_t u0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
        std::int32_t u1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
#pragma unroll
        for (std::uint32_t i = 0; i < 4u; ++i) {
          const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
          const uint4 x1 = cb[(o * 4u + 4u + i) * 32u + lane];
          mma_s8(c0, av[2u * i], x0.x, x0.y);
          mma_s8(c1, av[2u * i], x1.x, x1.y);
          mma_s8(c0, av[2u * i + 1u], x0.z, x0.w);
          mma_s8(c1, av[2u * i + 1u], x1.z, x1.w);
          if constexpr (SWIGLU) {
            mma_s8(u0, av_u[2u * i], x0.x, x0.y);
            mma_s8(u1, av_u[2u * i], x1.x, x1.y);
            mma_s8(u0, av_u[2u * i + 1u], x0.z, x0.w);
            mma_s8(u1, av_u[2u * i + 1u], x1.z, x1.w);
          }
        }
        const float fa0 = static_cast<float>(sa0);
        const float fb0 = static_cast<float>(sb0);
        const float fa1 = static_cast<float>(sa1);
        const float fb1 = static_cast<float>(sb1);
        acc[o][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[o][0]));
        acc[o][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[o][1]));
        acc[o][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[o][2]));
        acc[o][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[o][3]));
        acc[o + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[o + 1u][0]));
        acc[o + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[o + 1u][1]));
        acc[o + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[o + 1u][2]));
        acc[o + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[o + 1u][3]));
        if constexpr (SWIGLU) {
          acc_u[o][0] = fmaf(gt_u.x, static_cast<float>(u0[0]), fmaf(gt_u.y, fa0, acc_u[o][0]));
          acc_u[o][1] = fmaf(gt_u.x, static_cast<float>(u0[1]), fmaf(gt_u.y, fb0, acc_u[o][1]));
          acc_u[o][2] = fmaf(gt_u.z, static_cast<float>(u0[2]), fmaf(gt_u.w, fa0, acc_u[o][2]));
          acc_u[o][3] = fmaf(gt_u.z, static_cast<float>(u0[3]), fmaf(gt_u.w, fb0, acc_u[o][3]));
          acc_u[o + 1u][0] =
              fmaf(gt_u.x, static_cast<float>(u1[0]), fmaf(gt_u.y, fa1, acc_u[o + 1u][0]));
          acc_u[o + 1u][1] =
              fmaf(gt_u.x, static_cast<float>(u1[1]), fmaf(gt_u.y, fb1, acc_u[o + 1u][1]));
          acc_u[o + 1u][2] =
              fmaf(gt_u.z, static_cast<float>(u1[2]), fmaf(gt_u.w, fa1, acc_u[o + 1u][2]));
          acc_u[o + 1u][3] =
              fmaf(gt_u.z, static_cast<float>(u1[3]), fmaf(gt_u.w, fb1, acc_u[o + 1u][3]));
        }
      }
      if (g + 1u < g1) {
        tp += kTileBytes;
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = __ldg(wp + i);
        gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
        if constexpr (SWIGLU) {
          const uint4* up = reinterpret_cast<const uint4*>(tp + up_byte_off + lane * 64u);
#pragma unroll
          for (int i = 0; i < 4; ++i) wn_u[i] = __ldg(up + i);
          gn_u = __ldg(reinterpret_cast<const float4*>(tp + up_byte_off + 2048u + grp * 16u));
        }
      }
    }

    // Wait for the buffer we are about to reuse to finish reading before issuing g+2 fetch!
    __syncthreads();
    if (g + 2u < g1) {
      fetch(g + 2u, b);
      cp_async_wait_1();
    } else if (g + 1u < g1) {
      cp_async_wait_0();
    }
    __syncthreads();
  }
  if (!live) return;

  float* out = a.out + seg * a.out_seg_stride;
#pragma unroll
  for (std::uint32_t o = 0; o < NOCT; ++o) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
      const std::uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
      if (tok < a.n_tok) {
        const float sc = a.scale[tok];
        const float val = SWIGLU ? silu_mul_f(acc[o][i] * sc, acc_u[o][i] * sc) : (acc[o][i] * sc);
        out[static_cast<std::uint64_t>(tok) * a.out_stride + row] = val;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Cooperative Zero-DRAM Gate+Up -> SwiGLU -> INT8 Quantization (M <= 16, !act16)
// Each CTA owns EXACTLY ONE 256-col output quantization group -> ZERO atomics, ZERO DRAM temp!
// ---------------------------------------------------------------------------------------------

struct CoopSwiGluArgs {
  const std::uint8_t* tiles;
  const std::int8_t* src_codes;
  const float* src_scale;
  const std::int32_t* src_gsum;
  std::int8_t* dst_codes;
  float* dst_scale;
  std::int32_t* dst_gsum;
  float* peaks;  // [16 * n_out_groups]
  std::uint32_t n_ffn_rt;
  std::uint32_t n_groups;
  std::uint32_t n_out_groups;
  std::uint32_t n_tok;
  std::uint32_t src_code_stride;
  std::uint32_t src_gsum_stride;
  std::uint32_t dst_code_stride;
  std::uint32_t dst_gsum_stride;
};

template <int NTG>
__global__ void __launch_bounds__(128, 2) w4a8_swiglu_quant_coop_kernel(CoopSwiGluArgs a) {
  __shared__ float sm_held[8 * NTG][256];  // 8 KiB (NTG=1) or 16 KiB (NTG=2)
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;  // 0..3
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t g_out = blockIdx.x;
  const std::uint64_t up_byte_off =
      static_cast<std::uint64_t>(a.n_ffn_rt) * a.n_groups * kTileBytes;

  // Phase 1: 4 steps x 4 warps = 16 row-tiles = 256 output channels (1 full output group!)
  for (std::uint32_t st = 0u; st < 4u; ++st) {
    const std::uint32_t rt_local = st * 4u + warp;  // 0..15
    const std::uint32_t rt = g_out * 16u + rt_local;
    const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups) * kTileBytes;

    float acc_g[NTG][4], acc_u[NTG][4];
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc_g[tg][i] = 0.0f;
        acc_u[tg][i] = 0.0f;
      }

    for (std::uint32_t g = 0u; g < a.n_groups; ++g) {
      const uint4* wg_p = reinterpret_cast<const uint4*>(tp + lane * 64u);
      const uint4* wu_p = reinterpret_cast<const uint4*>(tp + up_byte_off + lane * 64u);
      uint4 wg[4], wu[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wg[i] = __ldg(wg_p + i);
        wu[i] = __ldg(wu_p + i);
      }
      const float4 gtg = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
      const float4 gtu = __ldg(reinterpret_cast<const float4*>(tp + up_byte_off + 2048u + grp * 16u));

      std::int32_t cg[NTG][4], cu[NTG][4];
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cg[tg][i] = 0;
          cu[tg][i] = 0;
        }

      std::int32_t gs[NTG][2];
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::uint32_t ta = static_cast<std::uint32_t>(tg) * 8u + 2u * tig;
        gs[tg][0] =
            ta < a.n_tok ? a.src_gsum[static_cast<std::uint64_t>(ta) * a.src_gsum_stride + g] : 0;
        gs[tg][1] = (ta + 1u) < a.n_tok
                        ? a.src_gsum[static_cast<std::uint64_t>(ta + 1u) * a.src_gsum_stride + g]
                        : 0;
      }

#pragma unroll
      for (std::uint32_t hb = 0; hb < 2u; ++hb) {
        uint4 bq[NTG][2];
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
          const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + grp;
          if (tok < a.n_tok) {
            const std::uint64_t at =
                static_cast<std::uint64_t>(tok) * a.src_code_stride + g * 256u + tig * 64u + hb * 32u;
            bq[tg][0] = *reinterpret_cast<const uint4*>(a.src_codes + at);
            bq[tg][1] = *reinterpret_cast<const uint4*>(a.src_codes + at + 16u);
          } else {
            bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
            bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (std::uint32_t s4 = 0; s4 < 4u; ++s4) {
          const std::uint32_t s = hb * 4u + s4;
          const uint4 wgv = wg[s >> 1];
          const std::uint32_t log = (s & 1u) ? wgv.z : wgv.x;
          const std::uint32_t hig = (s & 1u) ? wgv.w : wgv.y;
          const std::uint32_t avg[4] = {spread4_lo(log), spread4_hi(log), spread4_lo(hig),
                                        spread4_hi(hig)};
          const uint4 wuv = wu[s >> 1];
          const std::uint32_t lou = (s & 1u) ? wuv.z : wuv.x;
          const std::uint32_t hiu = (s & 1u) ? wuv.w : wuv.y;
          const std::uint32_t avu[4] = {spread4_lo(lou), spread4_hi(lou), spread4_lo(hiu),
                                        spread4_hi(hiu)};
#pragma unroll
          for (int tg = 0; tg < NTG; ++tg) {
            const uint4 bv = bq[tg][s4 >> 1];
            const std::uint32_t b0 = (s4 & 1u) ? bv.z : bv.x;
            const std::uint32_t b1 = (s4 & 1u) ? bv.w : bv.y;
            mma_s8(cg[tg], avg, b0, b1);
            mma_s8(cu[tg], avu, b0, b1);
          }
        }
      }

#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::int32_t sa = gs[tg][0];
        const std::int32_t sb = gs[tg][1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::int32_t sg = (i & 1) ? sb : sa;
          const float fsg = static_cast<float>(sg);
          acc_g[tg][i] = fmaf((i < 2) ? gtg.x : gtg.z, static_cast<float>(cg[tg][i] - 8 * sg),
                              fmaf((i < 2) ? gtg.y : gtg.w, fsg, acc_g[tg][i]));
          acc_u[tg][i] = fmaf((i < 2) ? gtu.x : gtu.z, static_cast<float>(cu[tg][i] - 8 * sg),
                              fmaf((i < 2) ? gtu.y : gtu.w, fsg, acc_u[tg][i]));
        }
      }
      tp += kTileBytes;
    }

#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
        const std::uint32_t col = rt_local * 16u + grp + (i >= 2 ? 8u : 0u);
        if (tok < a.n_tok) {
          const float sc = a.src_scale[tok];
          sm_held[tok][col] = silu_mul_f(acc_g[tg][i] * sc, acc_u[tg][i] * sc);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2: Per-CTA per-token peak -> grid sync!
  for (std::uint32_t tok = warp; tok < a.n_tok; tok += 4u) {
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mx = fmaxf(mx, fabsf(sm_held[tok][lane * 8u + j]));
    }
    mx = warp_max_nonneg_f(mx);
    if (lane == 0u) a.peaks[tok * a.n_out_groups + g_out] = mx;
  }

  cooperative_groups::this_grid().sync();

  // Phase 3: Global per-token scale + direct fragment-order INT8 quant + exact gsum (ZERO atomics!)
  for (std::uint32_t tok = warp; tok < a.n_tok; tok += 4u) {
    float amax = 0.0f;
    for (std::uint32_t b = lane; b < a.n_out_groups; b += 32u) {
      amax = fmaxf(amax, a.peaks[tok * a.n_out_groups + b]);
    }
    amax = warp_max_nonneg_f(amax);
    float sc = fmaxf(amax / 127.0f, 5.9604645e-8f);
    sc = __half2float(__float2half_rn(sc));
    if (isinf(sc)) sc = 65504.0f;
    if (g_out == 0u && lane == 0u) a.dst_scale[tok] = sc;

    unsigned long long lo = 0ull;
    std::int32_t gs = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      std::int32_t c = __float2int_rn(sm_held[tok][lane * 8u + j] / sc);
      c = max(-127, min(127, c));
      gs += c;
      lo |= static_cast<unsigned long long>(static_cast<std::uint8_t>(static_cast<std::int8_t>(c)))
            << (8u * j);
    }
    const std::uint32_t q = lane & 3u;
    const std::uint64_t at = static_cast<std::uint64_t>(tok) * a.dst_code_stride + g_out * 256u +
                             (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    *reinterpret_cast<std::uint32_t*>(a.dst_codes + at) = static_cast<std::uint32_t>(lo);
    *reinterpret_cast<std::uint32_t*>(a.dst_codes + at + 64u) = static_cast<std::uint32_t>(lo >> 32);
    gs = warp_sum_i(gs);
    if (lane == 0u) a.dst_gsum[static_cast<std::uint64_t>(tok) * a.dst_gsum_stride + g_out] = gs;
  }
}

// Paired Gate+Up -> SwiGLU epilogue for small-M non-cooperative path (e.g. act16 DFlash2).
template <int NTG, int PL>
__global__ void __launch_bounds__(256) w4a8_gu_swiglu_small_kernel(GemmArgs a) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t rt = blockIdx.x * 8u + warp;
  if (rt >= a.n_rt) return;

  const std::uint64_t up_byte_off =
      static_cast<std::uint64_t>(a.n_rt) * a.n_groups * kTileBytes;
  const std::uint8_t* tp = a.tiles + (static_cast<std::uint64_t>(rt) * a.n_groups) * kTileBytes;

  float acc_g[NTG][4], acc_u[NTG][4];
#pragma unroll
  for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc_g[tg][i] = 0.0f;
      acc_u[tg][i] = 0.0f;
    }

  for (std::uint32_t g = 0u; g < a.n_groups; ++g) {
    const uint4* wg_p = reinterpret_cast<const uint4*>(tp + lane * 64u);
    const uint4* wu_p = reinterpret_cast<const uint4*>(tp + up_byte_off + lane * 64u);
    uint4 wg[4], wu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wg[i] = __ldg(wg_p + i);
      wu[i] = __ldg(wu_p + i);
    }
    const float4 gtg = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    const float4 gtu = __ldg(reinterpret_cast<const float4*>(tp + up_byte_off + 2048u + grp * 16u));

    std::int32_t cg[PL][NTG][4], cu[PL][NTG][4];
#pragma unroll
    for (int p = 0; p < PL; ++p)
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cg[p][tg][i] = 0;
          cu[p][tg][i] = 0;
        }

    std::int32_t gs[NTG][2];
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
      const std::uint32_t ta = static_cast<std::uint32_t>(tg) * 8u + 2u * tig;
      gs[tg][0] = ta < a.n_tok ? a.gsum[static_cast<std::uint64_t>(ta) * a.gsum_stride + g] : 0;
      gs[tg][1] = (ta + 1u) < a.n_tok
                      ? a.gsum[static_cast<std::uint64_t>(ta + 1u) * a.gsum_stride + g]
                      : 0;
    }

#pragma unroll
    for (std::uint32_t hb = 0; hb < 2u; ++hb) {
      uint4 bq[PL][NTG][2];
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + grp;
        const std::uint64_t at =
            static_cast<std::uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
#pragma unroll
        for (int p = 0; p < PL; ++p) {
          bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
          bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tok < a.n_tok) {
          bq[0][tg][0] = *reinterpret_cast<const uint4*>(a.codes + at);
          bq[0][tg][1] = *reinterpret_cast<const uint4*>(a.codes + at + 16u);
          if constexpr (PL == 2) {
            bq[1][tg][0] = *reinterpret_cast<const uint4*>(a.codes_hi + at);
            bq[1][tg][1] = *reinterpret_cast<const uint4*>(a.codes_hi + at + 16u);
          }
        }
      }
#pragma unroll
      for (std::uint32_t s4 = 0; s4 < 4u; ++s4) {
        const std::uint32_t s = hb * 4u + s4;
        const uint4 wgv = wg[s >> 1];
        const std::uint32_t log = (s & 1u) ? wgv.z : wgv.x;
        const std::uint32_t hig = (s & 1u) ? wgv.w : wgv.y;
        const std::uint32_t avg[4] = {spread4_lo(log), spread4_hi(log), spread4_lo(hig),
                                      spread4_hi(hig)};
        const uint4 wuv = wu[s >> 1];
        const std::uint32_t lou = (s & 1u) ? wuv.z : wuv.x;
        const std::uint32_t hiu = (s & 1u) ? wuv.w : wuv.y;
        const std::uint32_t avu[4] = {spread4_lo(lou), spread4_hi(lou), spread4_lo(hiu),
                                      spread4_hi(hiu)};
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
          const uint4 bv = bq[0][tg][s4 >> 1];
          const std::uint32_t b0 = (s4 & 1u) ? bv.z : bv.x;
          const std::uint32_t b1 = (s4 & 1u) ? bv.w : bv.y;
          mma_s8(cg[0][tg], avg, b0, b1);
          mma_s8(cu[0][tg], avu, b0, b1);
          if constexpr (PL == 2) {
            const uint4 hv = bq[1][tg][s4 >> 1];
            const std::uint32_t h0 = (s4 & 1u) ? hv.z : hv.x;
            const std::uint32_t h1 = (s4 & 1u) ? hv.w : hv.y;
            mma_s8(cg[1][tg], avg, h0, h1);
            mma_s8(cu[1][tg], avu, h0, h1);
          }
        }
      }
    }

#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
      const std::int32_t sa = gs[tg][0];
      const std::int32_t sb = gs[tg][1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::int32_t dg = cg[0][tg][i], du = cu[0][tg][i];
        if constexpr (PL == 2) {
          dg += cg[1][tg][i] * 256;
          du += cu[1][tg][i] * 256;
        }
        const std::int32_t sg = (i & 1) ? sb : sa;
        const float fsg = static_cast<float>(sg);
        acc_g[tg][i] = fmaf((i < 2) ? gtg.x : gtg.z, static_cast<float>(dg - 8 * sg),
                            fmaf((i < 2) ? gtg.y : gtg.w, fsg, acc_g[tg][i]));
        acc_u[tg][i] = fmaf((i < 2) ? gtu.x : gtu.z, static_cast<float>(du - 8 * sg),
                            fmaf((i < 2) ? gtu.y : gtu.w, fsg, acc_u[tg][i]));
      }
    }
    tp += kTileBytes;
  }

#pragma unroll
  for (int tg = 0; tg < NTG; ++tg) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
      const std::uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
      if (tok < a.n_tok) {
        const float sc = a.scale[tok];
        a.out[static_cast<std::uint64_t>(tok) * a.out_stride + row] =
            silu_mul_f(acc_g[tg][i] * sc, acc_u[tg][i] * sc);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Fused LM-Head GEMM + Argmax (K_OUT == 1) / Exact FP32 Top-16 (K_OUT == 16) Epilogue
// Eliminates writing and re-reading ~25 MiB of FP32 logits per speculative round!
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ std::uint64_t make_sortable_f32_key(float score, std::uint32_t id) {
  if (score == 0.0f) score = 0.0f;  // Canonicalize -0.0f == +0.0f for lower-ID tie-breaking
  std::uint32_t u = __float_as_uint(score);
  u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  // Larger score -> larger upper 32 bits; smaller id -> larger lower 32 bits (lower-ID tie-break!)
  return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(0xFFFFFFFFu - id);
}

__device__ __forceinline__ std::uint64_t bitonic_cmp_u64(std::uint64_t x, int d, bool take_max) {
  const std::uint64_t y = __shfl_xor_sync(0xFFFFFFFFu, x, d);
  return take_max ? (x > y ? x : y) : (x < y ? x : y);
}

// Full 32-lane bitonic sort of `x` into ascending order (lanes 0..31).
__device__ __forceinline__ std::uint64_t warp_sort32_asc_u64(std::uint64_t x, int lane) {
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int d = k >> 1; d > 0; d >>= 1) {
      const bool take_max = ((lane & k) == 0) == ((lane & d) != 0);
      x = bitonic_cmp_u64(x, d, take_max);
    }
  }
  return x;
}

// Given `best` sorted DESCENDING in lanes 0..15 and `cand_asc` sorted ASCENDING in lanes 16..31,
// produces the exact top-16 in DESCENDING order in lanes 0..15!
__device__ __forceinline__ std::uint64_t warp_bitonic_merge32_desc_top16(
    std::uint64_t best_desc, std::uint64_t cand_asc, int lane) {
  std::uint64_t x = (lane < 16) ? best_desc : cand_asc;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    x = bitonic_cmp_u64(x, d, (lane & d) == 0);
  }
  return x;
}

struct LmHeadFusedArgs {
  const std::uint8_t* tiles;
  const std::int8_t* codes;
  const std::int8_t* codes_hi;
  const float* scale;
  const std::int32_t* gsum;
  HeadHit* pool;
  std::uint32_t n_rt;
  std::uint32_t n_groups;
  std::uint32_t vocab_size;
  std::uint32_t n_tok;
  std::uint32_t code_stride;
  std::uint32_t gsum_stride;
};

template <int NTG, int PL, int K_OUT>
__global__ void __launch_bounds__(256) w4a8_lm_head_fused_kernel(LmHeadFusedArgs a) {
  __shared__ float sm_scores[8 * NTG][kHeadCtaCols];  // 8 KiB (NTG=1) or 16 KiB (NTG=2)
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t cta_rt0 = blockIdx.x * 16u;
  const std::uint32_t rt0 = cta_rt0 + warp * 2u;

  float acc[2][NTG][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[j][tg][i] = 0.0f;

  const bool live0 = rt0 < a.n_rt;
  const bool live1 = (rt0 + 1u) < a.n_rt;
  if (live0) {
    const std::uint8_t* tp0 = a.tiles + (static_cast<std::uint64_t>(rt0) * a.n_groups) * kTileBytes;
    const std::uint8_t* tp1 =
        live1 ? (tp0 + static_cast<std::uint64_t>(a.n_groups) * kTileBytes) : tp0;

    for (std::uint32_t g = 0u; g < a.n_groups; ++g) {
      const uint4* wp0 = reinterpret_cast<const uint4*>(tp0 + lane * 64u);
      const uint4* wp1 = reinterpret_cast<const uint4*>(tp1 + lane * 64u);
      uint4 w0[4], w1[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w0[i] = __ldg(wp0 + i);
        if (live1) w1[i] = __ldg(wp1 + i);
      }
      const float4 gt0 = __ldg(reinterpret_cast<const float4*>(tp0 + 2048u + grp * 16u));
      const float4 gt1 =
          live1 ? __ldg(reinterpret_cast<const float4*>(tp1 + 2048u + grp * 16u)) : gt0;

      std::int32_t c[2][PL][NTG][4];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int p = 0; p < PL; ++p)
#pragma unroll
          for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
            for (int i = 0; i < 4; ++i) c[j][p][tg][i] = 0;

      std::int32_t gs[NTG][2];
#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::uint32_t ta = static_cast<std::uint32_t>(tg) * 8u + 2u * tig;
        gs[tg][0] = ta < a.n_tok ? a.gsum[static_cast<std::uint64_t>(ta) * a.gsum_stride + g] : 0;
        gs[tg][1] = (ta + 1u) < a.n_tok
                        ? a.gsum[static_cast<std::uint64_t>(ta + 1u) * a.gsum_stride + g]
                        : 0;
      }

#pragma unroll
      for (std::uint32_t hb = 0; hb < 2u; ++hb) {
        uint4 bq[PL][NTG][2];
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
          const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + grp;
          const std::uint64_t at =
              static_cast<std::uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
#pragma unroll
          for (int p = 0; p < PL; ++p) {
            bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
            bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (tok < a.n_tok) {
            bq[0][tg][0] = *reinterpret_cast<const uint4*>(a.codes + at);
            bq[0][tg][1] = *reinterpret_cast<const uint4*>(a.codes + at + 16u);
            if constexpr (PL == 2) {
              bq[1][tg][0] = *reinterpret_cast<const uint4*>(a.codes_hi + at);
              bq[1][tg][1] = *reinterpret_cast<const uint4*>(a.codes_hi + at + 16u);
            }
          }
        }
#pragma unroll
        for (std::uint32_t s4 = 0; s4 < 4u; ++s4) {
          const std::uint32_t s = hb * 4u + s4;
          const uint4 wv0 = w0[s >> 1];
          const std::uint32_t lo0 = (s & 1u) ? wv0.z : wv0.x;
          const std::uint32_t hi0 = (s & 1u) ? wv0.w : wv0.y;
          const std::uint32_t av0[4] = {spread4_lo(lo0), spread4_hi(lo0), spread4_lo(hi0),
                                        spread4_hi(hi0)};
          std::uint32_t av1[4];
          if (live1) {
            const uint4 wv1 = w1[s >> 1];
            const std::uint32_t lo1 = (s & 1u) ? wv1.z : wv1.x;
            const std::uint32_t hi1 = (s & 1u) ? wv1.w : wv1.y;
            av1[0] = spread4_lo(lo1);
            av1[1] = spread4_hi(lo1);
            av1[2] = spread4_lo(hi1);
            av1[3] = spread4_hi(hi1);
          }
#pragma unroll
          for (int tg = 0; tg < NTG; ++tg) {
            const uint4 bv = bq[0][tg][s4 >> 1];
            const std::uint32_t b0 = (s4 & 1u) ? bv.z : bv.x;
            const std::uint32_t b1 = (s4 & 1u) ? bv.w : bv.y;
            mma_s8(c[0][0][tg], av0, b0, b1);
            if (live1) mma_s8(c[1][0][tg], av1, b0, b1);
            if constexpr (PL == 2) {
              const uint4 hv = bq[1][tg][s4 >> 1];
              const std::uint32_t h0 = (s4 & 1u) ? hv.z : hv.x;
              const std::uint32_t h1 = (s4 & 1u) ? hv.w : hv.y;
              mma_s8(c[0][1][tg], av0, h0, h1);
              if (live1) mma_s8(c[1][1][tg], av1, h0, h1);
            }
          }
        }
      }

#pragma unroll
      for (int tg = 0; tg < NTG; ++tg) {
        const std::int32_t sa = gs[tg][0];
        const std::int32_t sb = gs[tg][1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::int32_t sg = (i & 1) ? sb : sa;
          const float fsg = static_cast<float>(sg);
          std::int32_t d0 = c[0][0][tg][i];
          if constexpr (PL == 2) d0 += c[0][1][tg][i] * 256;
          acc[0][tg][i] = fmaf((i < 2) ? gt0.x : gt0.z, static_cast<float>(d0 - 8 * sg),
                               fmaf((i < 2) ? gt0.y : gt0.w, fsg, acc[0][tg][i]));
          if (live1) {
            std::int32_t d1 = c[1][0][tg][i];
            if constexpr (PL == 2) d1 += c[1][1][tg][i] * 256;
            acc[1][tg][i] = fmaf((i < 2) ? gt1.x : gt1.z, static_cast<float>(d1 - 8 * sg),
                                 fmaf((i < 2) ? gt1.y : gt1.w, fsg, acc[1][tg][i]));
          }
        }
      }
      tp0 += kTileBytes;
      tp1 += kTileBytes;
    }
  }

  // Write local 256 vocab columns into shared memory (padding past vocab_size with -INF).
  const std::uint32_t base_col = cta_rt0 * 16u;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t tok = static_cast<std::uint32_t>(tg) * 8u + 2u * tig + (i & 1);
        const std::uint32_t local_col = warp * 32u + j * 16u + grp + (i >= 2 ? 8u : 0u);
        if (tok < a.n_tok) {
          const bool ok = (base_col + local_col) < a.vocab_size;
          sm_scores[tok][local_col] = ok ? (acc[j][tg][i] * a.scale[tok]) : -INFINITY;
        }
      }
    }
  }
  __syncthreads();

  // Epilogue: 8 warps reduce 256 cols -> K_OUT (1 or 16) HeadHits per token!
  for (std::uint32_t tok = warp; tok < a.n_tok; tok += 8u) {
    if constexpr (K_OUT == 1) {
      float best = -INFINITY;
      std::uint32_t best_col = kNone;
#pragma unroll
      for (std::uint32_t j = 0u; j < 8u; ++j) {
        const std::uint32_t col = j * 32u + lane;
        const float v = sm_scores[tok][col];
        if ((base_col + col) < a.vocab_size &&
            (best_col == kNone || v > best || (v == best && col < best_col))) {
          best = v;
          best_col = col;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const std::uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_col, o);
        if (oc != kNone && (best_col == kNone || ov > best || (ov == best && oc < best_col))) {
          best = ov;
          best_col = oc;
        }
      }
      if (lane == 0u) {
        a.pool[tok * gridDim.x + blockIdx.x] =
            HeadHit{best, (best_col != kNone) ? static_cast<std::int32_t>(base_col + best_col) : 0};
      }
    } else {
      // Exact FP32 Top-16 via 8 x 32-lane bitonic sort + merge (0 shared-memory bank conflicts!)
      std::uint64_t best = 0ull;
#pragma unroll
      for (std::uint32_t ch = 0u; ch < 8u; ++ch) {
        const std::uint32_t lcol = ch * 32u + lane;
        const bool ok = (base_col + lcol) < a.vocab_size;
        const std::uint64_t key =
            ok ? make_sortable_f32_key(sm_scores[tok][lcol], lcol) : 0ull;
        const std::uint64_t asc = warp_sort32_asc_u64(key, static_cast<int>(lane));
        best = warp_bitonic_merge32_desc_top16(best, asc, static_cast<int>(lane));
      }
      if (lane < 16u) {
        const std::uint32_t lcol = 0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull);
        const bool ok = (best != 0ull) && (lcol < kHeadCtaCols) && ((base_col + lcol) < a.vocab_size);
        a.pool[(tok * gridDim.x + blockIdx.x) * 16u + lane] =
            ok ? HeadHit{sm_scores[tok][lcol], static_cast<std::int32_t>(base_col + lcol)}
               : HeadHit{-INFINITY, 0x7FFFFFFF};
      }
    }
  }
}

// Single-launch argmax merge across all CTA winners -> StepState::out_tok / out_val.
__global__ void __launch_bounds__(256) head_hit_merge_argmax_kernel(
    const HeadHit* __restrict__ pool,
    StepState* __restrict__ step,
    std::uint32_t out_tok_off,
    std::uint32_t n_ctas,
    float logit_scale, float softcap) {
  __shared__ float rv[8];
  __shared__ std::int32_t ri[8];
  const std::uint32_t tok = blockIdx.x;
  const HeadHit* row = pool + static_cast<std::uint64_t>(tok) * n_ctas;

  float best = -INFINITY;
  std::int32_t bi = 0x7FFFFFFF;
  for (std::uint32_t i = threadIdx.x; i < n_ctas; i += 256u) {
    const HeadHit h = row[i];
    if (bi == 0x7FFFFFFF || h.score > best || (h.score == best && h.id < bi)) {
      best = h.score;
      bi = h.id;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
    const std::int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    if (oi != 0x7FFFFFFF && (bi == 0x7FFFFFFF || ov > best || (ov == best && oi < bi))) {
      best = ov;
      bi = oi;
    }
  }
  if ((threadIdx.x & 31u) == 0u) {
    rv[threadIdx.x >> 5] = best;
    ri[threadIdx.x >> 5] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    for (int w = 1; w < 8; ++w) {
      if (ri[w] != 0x7FFFFFFF &&
          (bi == 0x7FFFFFFF || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
        best = rv[w];
        bi = ri[w];
      }
    }
    float v = best * logit_scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    step->out_tok[out_tok_off + tok] = (bi == 0x7FFFFFFF) ? 0 : bi;
    step->out_val[out_tok_off + tok] = v;
  }
}

// Single-launch exact FP32 Top-16 merge across all CTA top-16 runs -> out_ids / out_vals.
__global__ void __launch_bounds__(256) head_hit_merge_top16_kernel(
    const HeadHit* __restrict__ pool,
    std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    std::uint32_t n_ctas,
    float logit_scale, float softcap) {
  __shared__ std::uint64_t warp_top[8][16];
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const HeadHit* row = pool + static_cast<std::uint64_t>(tok) * n_ctas * 16u;

  std::uint64_t best = 0ull;
  for (std::uint32_t c = warp; c < n_ctas; c += 8u) {
    std::uint64_t cand = 0ull;
    if (lane >= 16u) {
      // Pool entries [0..15] are already descending; reverse via (31 - lane) so [16..31] is ascending!
      const HeadHit h = row[c * 16u + (31u - lane)];
      if (h.id != 0x7FFFFFFF) {
        cand = make_sortable_f32_key(h.score, static_cast<std::uint32_t>(h.id));
      }
    }
    best = warp_bitonic_merge32_desc_top16(best, cand, static_cast<int>(lane));
  }
  if (lane < 16u) warp_top[warp][lane] = best;
  __syncthreads();

  if (warp == 0u) {
    std::uint64_t final_top = (lane < 16u) ? warp_top[0][lane] : 0ull;
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const std::uint64_t cand = (lane >= 16u) ? warp_top[w][31u - lane] : 0ull;
      final_top = warp_bitonic_merge32_desc_top16(final_top, cand, static_cast<int>(lane));
    }
    if (lane < 16u) {
      const std::uint32_t id = 0xFFFFFFFFu - static_cast<std::uint32_t>(final_top & 0xFFFFFFFFull);
      std::uint32_t u = static_cast<std::uint32_t>(final_top >> 32);
      u = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
      float v = __uint_as_float(u) * logit_scale;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      out_ids[tok * 16u + lane] = (final_top != 0ull) ? static_cast<std::int32_t>(id) : 0;
      out_vals[tok * 16u + lane] = (final_top != 0ull) ? v : -INFINITY;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Fused 1024-thread Per-Token Vector Kernel (upgraded with hardware redux.sync on sm_80+)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float vec_conv_raw(const VecKernelArgs& a, std::uint32_t t,
                                              std::uint32_t e) {
  const std::uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
  float s = 0.0f;
  for (std::uint32_t tap = 0u; tap < a.conv_kernel && tap <= t; ++tap) {
    const std::uint32_t slot = a.conv_side * a.conv_kernel + tap;
    const float dyn =
        a.conv_dyn[static_cast<std::uint64_t>(t) * proj + slot * a.conv_groups + e / a.conv_gs];
    const float base = __bfloat162float(a.conv_base[static_cast<std::uint64_t>(slot) * a.k + e]);
    const float x = ld_parts_f(a.raw, a.raw_seg_stride, a.raw_seg,
                               static_cast<std::uint64_t>(t - tap) * a.raw_stride + e);
    s += (dyn + base) * x;
  }
  return s;
}

__global__ void __launch_bounds__(kVecThreads) mask_vec_kernel(VecKernelArgs a) {
  extern __shared__ __align__(16) float sm[];
  float* red = sm;
  const std::uint32_t t = blockIdx.x;
  float* vals = (a.wide != nullptr) ? (a.wide + static_cast<std::uint64_t>(t) * a.k) : (sm + kVecWarps);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t n_groups = a.k >> 8;
  const float kf = static_cast<float>(a.k);
  const bool conv = (a.conv_dyn != nullptr);

  const bool post = (a.mode == 0u && a.raw != nullptr && a.post_gamma != nullptr);
  float inv_raw = 1.0f;
  if (post) {
    float ss = 0.0f;
    for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
      const std::uint32_t e0 = g * 256u + lane * 8u;
      float r[8];
      if (conv) {
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = vec_conv_raw(a, t, e0 + j);
      } else {
        ld8_parts_f(a.raw, a.raw_seg_stride, a.raw_seg,
                    static_cast<std::uint64_t>(t) * a.raw_stride + e0, r);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[e0 + j] = r[j];
        ss += r[j] * r[j];
      }
    }
    ss = block_sum_f(ss, red, kVecWarps);
    inv_raw = rsqrtf(ss / kf + a.post_eps);
  }

  float ss = 0.0f;
  for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
    const std::uint32_t e0 = g * 256u + lane * 8u;
    float v[8];
    if (a.mode == 1u) {
      const std::uint64_t base = static_cast<std::uint64_t>(t) * a.raw_stride + e0;
      float gate[8], up[8];
      ld8_parts_f(a.raw, a.raw_seg_stride, a.raw_seg, base, gate);
      ld8_parts_f(a.raw, a.raw_seg_stride, a.raw_seg, base + a.k, up);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = gate[j] * sigmoid_f(gate[j]) * up[j];
    } else {
      if (a.res != nullptr) {
        ld8_f(a.res + static_cast<std::uint64_t>(t) * a.k + e0, v);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.0f;
      }
      if (post) {
        float pg[8];
        ld8_bf16_w(a.post_gamma + e0, a.post_centered != 0u, pg);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = fmaf(vals[e0 + j] * inv_raw, pg[j], v[j]);
      } else if (a.raw != nullptr) {
        float r[8];
        if (conv) {
#pragma unroll
          for (int j = 0; j < 8; ++j) r[j] = vec_conv_raw(a, t, e0 + j);
        } else {
          ld8_parts_f(a.raw, a.raw_seg_stride, a.raw_seg,
                      static_cast<std::uint64_t>(t) * a.raw_stride + e0, r);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] += r[j];
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[e0 + j] = v[j];
      ss += v[j] * v[j];
    }
    if (a.steer_vec == nullptr) {
      if (a.x_out != nullptr) st8_f(a.x_out + static_cast<std::uint64_t>(t) * a.k + e0, v);
      if (a.tap_out != nullptr) st8_f(a.tap_out + static_cast<std::uint64_t>(t) * a.tap_stride + e0, v);
      if (a.live_tap_bf16 != nullptr && t + 1u == a.n_tok) {
#pragma unroll
        for (int j = 0; j < 8; ++j) a.live_tap_bf16[e0 + j] = __float2bfloat16(v[j]);
      }
    }
  }

  if (a.steer_vec != nullptr) {
    float eff = a.steer_strength;
    if (a.steer_rms_dist != 0u) {
      const float cur_ss = block_sum_f(ss, red, kVecWarps);
      eff *= sqrtf(cur_ss / kf + 1e-12f);
    }
    ss = 0.0f;
    for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
      const std::uint32_t e0 = g * 256u + lane * 8u;
      float v[8], sv[8];
      ld8_f(a.steer_vec + e0, sv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = vals[e0 + j] + eff * sv[j];
        vals[e0 + j] = v[j];
        ss += v[j] * v[j];
      }
      if (a.x_out != nullptr) st8_f(a.x_out + static_cast<std::uint64_t>(t) * a.k + e0, v);
      if (a.tap_out != nullptr) st8_f(a.tap_out + static_cast<std::uint64_t>(t) * a.tap_stride + e0, v);
      if (a.live_tap_bf16 != nullptr && t + 1u == a.n_tok) {
#pragma unroll
        for (int j = 0; j < 8; ++j) a.live_tap_bf16[e0 + j] = __float2bfloat16(v[j]);
      }
    }
  }

  float inv_v = 1.0f;
  if (a.gamma != nullptr) {
    ss = block_sum_f(ss, red, kVecWarps);
    inv_v = rsqrtf(ss / kf + a.eps);
  }
  float amax = 0.0f;
  for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
    const std::uint32_t e0 = g * 256u + lane * 8u;
    float h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = vals[e0 + j];
    if (a.gamma != nullptr) {
      float gm[8];
      ld8_bf16_w(a.gamma + e0, a.pre_centered != 0u, gm);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        h[j] = h[j] * inv_v * gm[j];
        vals[e0 + j] = h[j];
      }
    }
    if (a.h_out != nullptr) st8_f(a.h_out + static_cast<std::uint64_t>(t) * a.k + e0, h);
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(h[j]));
  }
  if (a.codes == nullptr) return;

  amax = block_max_f(amax, red, kVecWarps);
  const float lim = (a.act16 != 0u) ? 32639.0f : 127.0f;
  float scale = fmaxf(amax / lim, 5.9604645e-8f);
  if (a.act16 == 0u) {
    scale = __half2float(__float2half_rn(scale));
    if (isinf(scale)) scale = 65504.0f;
  }
  if (threadIdx.x == 0u) a.scale[t] = scale;

  const std::int32_t ilim = static_cast<std::int32_t>(lim);
  for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
    const std::uint32_t e0 = g * 256u + lane * 8u;
    unsigned long long lo = 0ull;
    unsigned long long hi = 0ull;
    std::int32_t gs = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      std::int32_t c = __float2int_rn(vals[e0 + j] / scale);
      c = max(-ilim, min(ilim, c));
      gs += c;
      const std::int32_t l = static_cast<std::int32_t>(static_cast<std::int8_t>(c & 0xFF));
      lo |= static_cast<unsigned long long>(static_cast<std::uint8_t>(l)) << (8u * j);
      hi |= static_cast<unsigned long long>(static_cast<std::uint8_t>((c - l) >> 8)) << (8u * j);
    }
    const std::uint32_t q = lane & 3u;
    const std::uint64_t at = static_cast<std::uint64_t>(t) * a.code_stride + g * 256u +
                             (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    *reinterpret_cast<std::uint32_t*>(a.codes + at) = static_cast<std::uint32_t>(lo);
    *reinterpret_cast<std::uint32_t*>(a.codes + at + 64u) = static_cast<std::uint32_t>(lo >> 32);
    if (a.act16 != 0u) {
      *reinterpret_cast<std::uint32_t*>(a.codes_hi + at) = static_cast<std::uint32_t>(hi);
      *reinterpret_cast<std::uint32_t*>(a.codes_hi + at + 64u) = static_cast<std::uint32_t>(hi >> 32);
    }
    gs = warp_sum_i(gs);
    if (lane == 0u) a.gsum[static_cast<std::uint64_t>(t) * a.gsum_stride + g] = gs;
  }
}

// ---------------------------------------------------------------------------------------------
// GPU Embedding Gather (StepState -> FP32)
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kVecThreads) embed_gather_frac_q4_f32_step_kernel(
    const std::uint8_t* __restrict__ wp,
    const __half* __restrict__ ws,
    const __half* __restrict__ wo,
    const StepState* __restrict__ step,
    float* __restrict__ out,
    int H, bool apply_norm, float eps) {
  extern __shared__ __align__(16) float sm[];
  float* red = sm;
  float* vals = sm + kVecWarps;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t n_groups = static_cast<std::uint32_t>(H) >> 8;
  const std::int32_t tok = step->tok[t];

  const std::uint8_t* row_p = wp + static_cast<std::size_t>(tok) * (static_cast<std::size_t>(H) >> 1);
  const __half* row_s = ws + static_cast<std::size_t>(tok) * n_groups;
  const __half* row_o = wo + static_cast<std::size_t>(tok) * n_groups;

  float ss = 0.0f;
  for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
    const float sc = __half2float(__ldg(row_s + g));
    const float off = __half2float(__ldg(row_o + g));
    const std::uint32_t e0 = g * 256u + lane * 8u;
    const std::uint32_t w = __ldg(reinterpret_cast<const std::uint32_t*>(row_p + (e0 >> 1)));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float q = static_cast<float>((w >> (4 * j)) & 15u);
      const float v = (q + off) * sc;
      vals[e0 + j] = v;
      ss += v * v;
    }
  }
  float inv = 1.0f;
  if (apply_norm) {
    ss = block_sum_f(ss, red, kVecWarps);
    inv = rsqrtf(ss / static_cast<float>(H) + eps);
  }
  float* dst = out + static_cast<std::size_t>(t) * H;
  for (std::uint32_t g = warp; g < n_groups; g += kVecWarps) {
    const std::uint32_t e0 = g * 256u + lane * 8u;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = vals[e0 + j] * inv;
    st8_f(dst + e0, v);
  }
}

// ---------------------------------------------------------------------------------------------
// GPU Argmax & Tree Row Compaction & Conversions
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(1024) argmax_logits_to_step_kernel(
    const float* __restrict__ y,
    StepState* __restrict__ step,
    std::uint32_t vocab_size, std::uint32_t y_stride,
    float logit_scale, float softcap) {
  __shared__ float rv[32];
  __shared__ std::uint32_t ri[32];
  const std::uint32_t t = blockIdx.x;
  const float* row = y + static_cast<std::uint64_t>(t) * y_stride;

  float best = -INFINITY;
  std::uint32_t bi = kNone;
  for (std::uint32_t r = threadIdx.x; r < vocab_size; r += 1024u) {
    const float v = row[r];
    if (bi == kNone || v > best) {
      best = v;
      bi = r;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
    const std::uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    if (oi != kNone && (bi == kNone || ov > best || (ov == best && oi < bi))) {
      best = ov;
      bi = oi;
    }
  }
  if ((threadIdx.x & 31u) == 0u) {
    rv[threadIdx.x >> 5] = best;
    ri[threadIdx.x >> 5] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    for (std::uint32_t w = 1u; w < 32u; ++w) {
      if (ri[w] != kNone && (bi == kNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
        best = rv[w];
        bi = ri[w];
      }
    }
    float v = best * logit_scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    step->out_tok[t] = static_cast<std::int32_t>(bi);
    step->out_val[t] = v;
  }
}

__global__ void __launch_bounds__(1024) tree_compact_f32_rows_kernel(
    const TreeState* __restrict__ tree, float* __restrict__ rows, std::uint32_t stride) {
  const std::uint32_t n_keep = tree->n_keep;
  for (std::uint32_t j = 0u; j < n_keep; ++j) {
    const std::uint32_t node = tree->keep[j];
    if (node != j) {
      const float* src = rows + static_cast<std::uint64_t>(node) * stride;
      float* dst = rows + static_cast<std::uint64_t>(j) * stride;
      for (std::uint32_t i = threadIdx.x; i < stride; i += 1024u) {
        dst[i] = src[i];
      }
    }
    __syncthreads();
  }
}

__global__ void convert_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                           float* __restrict__ dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

__global__ void convert_f32_to_bf16_kernel(const float* __restrict__ src,
                                           __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

// Per-device capabilities & opt-in dynamic smem cache (configured once per device).
struct DeviceSmemInfo {
  std::size_t max_optin = 48u * 1024u;
  int major = 7;
  int num_sm = 40;
  int max_coop_swiglu_ntg1 = 0;
  int max_coop_swiglu_ntg2 = 0;
  bool coop_supported = false;
  bool configured_tiled16 = false;
  bool configured_tiled16_swi = false;
  bool configured_vec = false;
  std::size_t vec_configured_bytes = 48u * 1024u;
};

std::mutex g_smem_mu;
std::unordered_map<int, DeviceSmemInfo> g_smem_info;

DeviceSmemInfo& get_device_smem_info_locked(int dev) {
  auto it = g_smem_info.find(dev);
  if (it != g_smem_info.end()) return it->second;
  DeviceSmemInfo info{};
  int optin = 0, major = 7, sm = 40, coop = 0;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      optin > 0) {
    info.max_optin = static_cast<std::size_t>(optin);
  }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
    info.major = major;
  }
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
    info.num_sm = sm;
  }
  if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess) {
    info.coop_supported = (coop != 0);
  }
  if (info.coop_supported) {
    int bps1 = 0, bps2 = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bps1, w4a8_swiglu_quant_coop_kernel<1>, 128, 0) == cudaSuccess) {
      info.max_coop_swiglu_ntg1 = bps1 * info.num_sm;
    }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bps2, w4a8_swiglu_quant_coop_kernel<2>, 128, 0) == cudaSuccess) {
      info.max_coop_swiglu_ntg2 = bps2 * info.num_sm;
    }
  }
  return g_smem_info.emplace(dev, info).first->second;
}

void ensure_kernel_smem(const void* fn, std::size_t bytes, bool& flag, std::size_t& configured) {
  if (bytes <= 48u * 1024u) return;
  if (flag && configured >= bytes) return;
  MASK_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(bytes)));
  flag = true;
  configured = bytes;
}

}  // namespace

std::size_t w4a8_device_max_optin_smem() {
  int dev = 0;
  MASK_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(g_smem_mu);
  return get_device_smem_info_locked(dev).max_optin;
}

bool w4a8_can_coop_swiglu(int ffn_cols) {
  if (ffn_cols <= 0 || (ffn_cols % 256) != 0) return false;
  int dev = 0;
  MASK_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(g_smem_mu);
  const auto& info = get_device_smem_info_locked(dev);
  const int n_out_groups = ffn_cols / 256;
  return info.coop_supported && n_out_groups <= info.max_coop_swiglu_ntg2;
}

bool w4a16_bf16_turbo_supported() {
  int dev = 0;
  MASK_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(g_smem_mu);
  return get_device_smem_info_locked(dev).major >= 8;
}

void w4a8_init_smem_attributes(int max_vec_k) {
  int dev = 0;
  MASK_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(g_smem_mu);
  auto& info = get_device_smem_info_locked(dev);
  const std::size_t smem16 = 2u * MASK_TILED_SLAB(16u);
  if (info.max_optin >= smem16) {
    std::size_t dummy = 0;
    ensure_kernel_smem(reinterpret_cast<const void*>(w4a8_gemm_tiled_kernel<16, false>), smem16,
                       info.configured_tiled16, dummy);
    dummy = 0;
    ensure_kernel_smem(reinterpret_cast<const void*>(w4a8_gemm_tiled_kernel<16, true>), smem16,
                       info.configured_tiled16_swi, dummy);
  }
  const std::size_t want_vec = (kVecWarps + static_cast<std::size_t>(max_vec_k)) * sizeof(float);
  if (want_vec <= info.max_optin && want_vec > 48u * 1024u) {
    ensure_kernel_smem(reinterpret_cast<const void*>(mask_vec_kernel), want_vec,
                       info.configured_vec, info.vec_configured_bytes);
  }
}

void repack_frac_q4_rows_to_mma_tiles(
    const std::uint8_t* weight_packed,
    const __half* weight_scale,
    const __half* weight_offset,
    int part_rows, int cols,
    std::uint8_t* dst_tiles,
    int total_rows, int dst_row_offset,
    cudaStream_t stream) {
  (void)total_rows;
  if (part_rows <= 0 || cols <= 0) return;
  const dim3 grid(static_cast<unsigned int>(cols / 256), static_cast<unsigned int>(part_rows));
  repack_frac_q4_rows_kernel<<<grid, 32, 0, stream>>>(
      weight_packed, weight_scale, weight_offset, cols, dst_tiles, dst_row_offset);
}

void w4a8_gemm(
    const PackedQ4MmaMatrix& m,
    const ActQuantBufs& act,
    int tok_off, int n_tok,
    float* out, std::size_t out_seg_stride,
    bool act16, cudaStream_t stream) {
  if (n_tok <= 0 || !m.valid()) return;

  auto make_args = [&](int off, int n) {
    GemmArgs a{};
    a.tiles = m.tiles;
    a.codes = act.codes + static_cast<std::size_t>(tok_off + off) * act.code_stride;
    a.codes_hi = (act.codes_hi != nullptr)
                     ? (act.codes_hi + static_cast<std::size_t>(tok_off + off) * act.code_stride)
                     : nullptr;
    a.scale = act.scale + (tok_off + off);
    a.gsum = act.gsum + static_cast<std::size_t>(tok_off + off) * act.gsum_stride;
    a.out = out + static_cast<std::size_t>(off) * m.rows;
    a.out_seg_stride = out_seg_stride;
    a.n_rt = static_cast<std::uint32_t>(m.n_rt);
    a.n_groups = static_cast<std::uint32_t>(m.n_groups);
    a.k_split = static_cast<std::uint32_t>(m.split);
    a.n_tok = static_cast<std::uint32_t>(n);
    a.code_stride = static_cast<std::uint32_t>(act.code_stride);
    a.gsum_stride = static_cast<std::uint32_t>(act.gsum_stride);
    a.out_stride = static_cast<std::uint32_t>(m.rows);
    return a;
  };

  // 1. Fast M == 1 coalesced dp4a vector GEMV (no M=2..8 waste, zero split-K scratch!)
  if (!act16 && n_tok == 1 && m.split == 1) {
    const GemmArgs a = make_args(0, 1);
    const int kw = (m.local_k_warps >= 8 && m.n_groups >= 8)
                       ? 8
                       : ((m.local_k_warps >= 4 && m.n_groups >= 4) ? 4 : 1);
    if (kw == 8) {
      w4a8_gemv_m1_dp4a_kernel<8><<<static_cast<unsigned int>(m.n_rt), 256, 0, stream>>>(a);
    } else if (kw == 4) {
      w4a8_gemv_m1_dp4a_kernel<4><<<static_cast<unsigned int>(m.n_rt), 128, 0, stream>>>(a);
    } else {
      w4a8_gemv_m1_dp4a_kernel<1><<<static_cast<unsigned int>((m.n_rt + 7) / 8), 256, 0, stream>>>(a);
    }
    return;
  }

  // 2. Zero-DRAM-scratch CTA-local K-parallelism narrow GEMM (M <= 16, split == 1, local_k_warps > 1)
  if (n_tok <= 16 && m.split == 1 && m.local_k_warps >= 4 && m.n_groups >= 4) {
    const GemmArgs a = make_args(0, n_tok);
    const int kw = (m.local_k_warps >= 8 && m.n_groups >= 8) ? 8 : 4;
    const bool ntg2 = (n_tok > 8);
    const unsigned int grid = static_cast<unsigned int>(m.n_rt);
    if (!act16) {
      if (kw == 8) {
        if (ntg2) w4a8_gemm_local_k_kernel<2, 1, 8><<<grid, 256, 0, stream>>>(a);
        else w4a8_gemm_local_k_kernel<1, 1, 8><<<grid, 256, 0, stream>>>(a);
      } else {
        if (ntg2) w4a8_gemm_local_k_kernel<2, 1, 4><<<grid, 128, 0, stream>>>(a);
        else w4a8_gemm_local_k_kernel<1, 1, 4><<<grid, 128, 0, stream>>>(a);
      }
    } else {
      if (kw == 8) {
        if (ntg2) w4a8_gemm_local_k_kernel<2, 2, 8><<<grid, 256, 0, stream>>>(a);
        else w4a8_gemm_local_k_kernel<1, 2, 8><<<grid, 256, 0, stream>>>(a);
      } else {
        if (ntg2) w4a8_gemm_local_k_kernel<2, 2, 4><<<grid, 128, 0, stream>>>(a);
        else w4a8_gemm_local_k_kernel<1, 2, 4><<<grid, 128, 0, stream>>>(a);
      }
    }
    return;
  }

  // 3. Large-M overlapping cp.async shared-memory tiled GEMM (M > 16, !act16)
  if (!act16 && n_tok > 16) {
    const GemmArgs a = make_args(0, n_tok);
    bool use_noct16 = false;
    {
      int dev = 0;
      MASK_CUDA_CHECK(cudaGetDevice(&dev));
      std::lock_guard<std::mutex> lk(g_smem_mu);
      auto& info = get_device_smem_info_locked(dev);
      const std::size_t smem16 = 2u * MASK_TILED_SLAB(16u);
      if (n_tok > 64 && info.max_optin >= smem16) {
        std::size_t dummy = 0;
        ensure_kernel_smem(reinterpret_cast<const void*>(w4a8_gemm_tiled_kernel<16, false>), smem16,
                           info.configured_tiled16, dummy);
        use_noct16 = true;
      }
    }
    if (use_noct16) {
      const dim3 tgrid(static_cast<unsigned int>((n_tok + 127) / 128),
                       static_cast<unsigned int>(((m.n_rt + 15) / 16) * m.split));
      w4a8_gemm_tiled_kernel<16, false><<<tgrid, 512, 2u * MASK_TILED_SLAB(16u), stream>>>(a);
    } else {
      const dim3 tgrid(static_cast<unsigned int>((n_tok + 63) / 64),
                       static_cast<unsigned int>(((m.n_rt + 15) / 16) * m.split));
      w4a8_gemm_tiled_kernel<8, false><<<tgrid, 512, 2u * MASK_TILED_SLAB(8u), stream>>>(a);
    }
    return;
  }

  // 4. General small-M / split-K / act16 path
  for (int off = 0; off < n_tok; off += 128) {
    const int n = (n_tok - off < 128) ? (n_tok - off) : 128;
    GemmArgs a = make_args(off, n);
    const std::uint32_t ntg = (n <= 8) ? 1u : ((n <= 16) ? 2u : 4u);
    const std::uint32_t chunks = (static_cast<std::uint32_t>(n) + 8u * ntg - 1u) / (8u * ntg);
    a.tcc = chunks;
    a.upc = 8u / chunks;
    const std::uint32_t units = static_cast<std::uint32_t>(m.n_rt * m.split);
    const dim3 grid((units + a.upc - 1u) / a.upc);
    if (act16) {
      switch (ntg) {
        case 1: w4a8_gemm_kernel<1, 2><<<grid, 256, 0, stream>>>(a); break;
        case 2: w4a8_gemm_kernel<2, 2><<<grid, 256, 0, stream>>>(a); break;
        default: w4a8_gemm_kernel<4, 2><<<grid, 256, 0, stream>>>(a); break;
      }
    } else {
      switch (ntg) {
        case 1: w4a8_gemm_kernel<1, 1><<<grid, 256, 0, stream>>>(a); break;
        case 2: w4a8_gemm_kernel<2, 1><<<grid, 256, 0, stream>>>(a); break;
        default: w4a8_gemm_kernel<4, 1><<<grid, 256, 0, stream>>>(a); break;
      }
    }
  }
}

void w4a16_bf16_turbo_gemm(
    const PackedQ4MmaMatrix& m,
    const float* x_f32, int x_stride,
    int tok_off, int n_tok,
    float* out_f32, int out_stride,
    cudaStream_t stream) {
  if (n_tok <= 0 || !m.valid()) return;
  const int kw = (m.local_k_warps >= 8 && m.n_groups >= 8)
                     ? 8
                     : ((m.n_groups >= 4) ? 4 : 1);
  const float* x_ptr = x_f32 + static_cast<std::size_t>(tok_off) * x_stride;
  const unsigned int grid = static_cast<unsigned int>(m.n_rt);
  const bool ntg2 = (n_tok > 8);
  if (kw == 8) {
    if (ntg2) {
      w4a16_bf16_turbo_kernel<2, 8><<<grid, 256, 0, stream>>>(
          m.tiles, x_ptr, out_f32, static_cast<std::uint32_t>(m.n_rt),
          static_cast<std::uint32_t>(m.n_groups), static_cast<std::uint32_t>(n_tok),
          static_cast<std::uint32_t>(x_stride), static_cast<std::uint32_t>(out_stride));
    } else {
      w4a16_bf16_turbo_kernel<1, 8><<<grid, 256, 0, stream>>>(
          m.tiles, x_ptr, out_f32, static_cast<std::uint32_t>(m.n_rt),
          static_cast<std::uint32_t>(m.n_groups), static_cast<std::uint32_t>(n_tok),
          static_cast<std::uint32_t>(x_stride), static_cast<std::uint32_t>(out_stride));
    }
  } else if (kw == 4) {
    if (ntg2) {
      w4a16_bf16_turbo_kernel<2, 4><<<grid, 128, 0, stream>>>(
          m.tiles, x_ptr, out_f32, static_cast<std::uint32_t>(m.n_rt),
          static_cast<std::uint32_t>(m.n_groups), static_cast<std::uint32_t>(n_tok),
          static_cast<std::uint32_t>(x_stride), static_cast<std::uint32_t>(out_stride));
    } else {
      w4a16_bf16_turbo_kernel<1, 4><<<grid, 128, 0, stream>>>(
          m.tiles, x_ptr, out_f32, static_cast<std::uint32_t>(m.n_rt),
          static_cast<std::uint32_t>(m.n_groups), static_cast<std::uint32_t>(n_tok),
          static_cast<std::uint32_t>(x_stride), static_cast<std::uint32_t>(out_stride));
    }
  } else {
    if (ntg2) {
      w4a16_bf16_turbo_kernel<2, 1><<<grid, 32, 0, stream>>>(
          m.tiles, x_ptr, out_f32, static_cast<std::uint32_t>(m.n_rt),
          static_cast<std::uint32_t>(m.n_groups), static_cast<std::uint32_t>(n_tok),
          static_cast<std::uint32_t>(x_stride), static_cast<std::uint32_t>(out_stride));
    } else {
      w4a16_bf16_turbo_kernel<1, 1><<<grid, 32, 0, stream>>>(
          m.tiles, x_ptr, out_f32, static_cast<std::uint32_t>(m.n_rt),
          static_cast<std::uint32_t>(m.n_groups), static_cast<std::uint32_t>(n_tok),
          static_cast<std::uint32_t>(x_stride), static_cast<std::uint32_t>(out_stride));
    }
  }
}

void w4a8_gemm_joint_kv(
    const PackedQ4MmaMatrix& kv_mma,
    const ActQuantBufs& ctx_act, int n_ctx,
    const ActQuantBufs& noise_act, int n_noise,
    float* out_ctx, float* out_noise,
    bool act16, cudaStream_t stream) {
  if (!kv_mma.valid() || (n_ctx <= 0 && n_noise <= 0)) return;
  JointKvArgs a{};
  a.tiles = kv_mma.tiles;
  a.ctx_codes = ctx_act.codes;
  a.ctx_codes_hi = ctx_act.codes_hi;
  a.ctx_scale = ctx_act.scale;
  a.ctx_gsum = ctx_act.gsum;
  a.noise_codes = noise_act.codes;
  a.noise_codes_hi = noise_act.codes_hi;
  a.noise_scale = noise_act.scale;
  a.noise_gsum = noise_act.gsum;
  a.out_ctx = out_ctx;
  a.out_noise = out_noise;
  a.n_rt = static_cast<std::uint32_t>(kv_mma.n_rt);
  a.n_groups = static_cast<std::uint32_t>(kv_mma.n_groups);
  a.n_ctx = static_cast<std::uint32_t>(std::max(0, std::min(16, n_ctx)));
  a.n_noise = static_cast<std::uint32_t>(std::max(0, std::min(16, n_noise)));
  a.ctx_code_stride = static_cast<std::uint32_t>(ctx_act.code_stride);
  a.ctx_gsum_stride = static_cast<std::uint32_t>(ctx_act.gsum_stride);
  a.noise_code_stride = static_cast<std::uint32_t>(noise_act.code_stride);
  a.noise_gsum_stride = static_cast<std::uint32_t>(noise_act.gsum_stride);
  a.out_stride = static_cast<std::uint32_t>(kv_mma.rows);

  const unsigned int grid = static_cast<unsigned int>(kv_mma.n_rt);
  if (kv_mma.n_groups >= 4) {
    if (act16) w4a8_gemm_joint_kv_kernel<2, 4><<<grid, 128, 0, stream>>>(a);
    else w4a8_gemm_joint_kv_kernel<1, 4><<<grid, 128, 0, stream>>>(a);
  } else {
    if (act16) w4a8_gemm_joint_kv_kernel<2, 1><<<grid, 32, 0, stream>>>(a);
    else w4a8_gemm_joint_kv_kernel<1, 1><<<grid, 32, 0, stream>>>(a);
  }
}

void w4a8_gu_swiglu_quant(
    const PackedQ4MmaMatrix& gu_mma,
    const ActQuantBufs& src_act,
    int tok_off, int n_tok,
    const ActQuantBufs& dst_act,
    float* peaks_buf,
    float* tmp_swiglu_f32,
    float* vec_wide_buf,
    bool act16, cudaStream_t stream) {
  if (n_tok <= 0 || !gu_mma.valid()) return;
  const int ffn = gu_mma.rows / 2;
  const int n_ffn_rt = ffn / 16;
  const int n_out_groups = ffn / 256;

  // Path A: Zero-DRAM Cooperative Gate+Up -> SwiGLU -> INT8 Quantization (M <= 16, !act16)
  if (!act16 && n_tok <= 16 && (ffn % 256) == 0 && peaks_buf != nullptr) {
    bool can_coop = false;
    {
      int dev = 0;
      MASK_CUDA_CHECK(cudaGetDevice(&dev));
      std::lock_guard<std::mutex> lk(g_smem_mu);
      const auto& info = get_device_smem_info_locked(dev);
      const int max_ctas = (n_tok <= 8) ? info.max_coop_swiglu_ntg1 : info.max_coop_swiglu_ntg2;
      can_coop = info.coop_supported && n_out_groups <= max_ctas;
    }
    if (can_coop) {
      CoopSwiGluArgs ca{};
      ca.tiles = gu_mma.tiles;
      ca.src_codes = src_act.codes + static_cast<std::size_t>(tok_off) * src_act.code_stride;
      ca.src_scale = src_act.scale + tok_off;
      ca.src_gsum = src_act.gsum + static_cast<std::size_t>(tok_off) * src_act.gsum_stride;
      ca.dst_codes = dst_act.codes;
      ca.dst_scale = dst_act.scale;
      ca.dst_gsum = dst_act.gsum;
      ca.peaks = peaks_buf;
      ca.n_ffn_rt = static_cast<std::uint32_t>(n_ffn_rt);
      ca.n_groups = static_cast<std::uint32_t>(gu_mma.n_groups);
      ca.n_out_groups = static_cast<std::uint32_t>(n_out_groups);
      ca.n_tok = static_cast<std::uint32_t>(n_tok);
      ca.src_code_stride = static_cast<std::uint32_t>(src_act.code_stride);
      ca.src_gsum_stride = static_cast<std::uint32_t>(src_act.gsum_stride);
      ca.dst_code_stride = static_cast<std::uint32_t>(dst_act.code_stride);
      ca.dst_gsum_stride = static_cast<std::uint32_t>(dst_act.gsum_stride);

      void* args[] = {&ca};
      const void* fn = (n_tok <= 8)
                           ? reinterpret_cast<const void*>(w4a8_swiglu_quant_coop_kernel<1>)
                           : reinterpret_cast<const void*>(w4a8_swiglu_quant_coop_kernel<2>);
      MASK_CUDA_CHECK(cudaLaunchCooperativeKernel(
          fn, dim3(static_cast<unsigned int>(n_out_groups)), dim3(128), args, 0, stream));
      return;
    }
  }

  // Path B: Paired Gate+Up -> SwiGLU epilogue into `tmp_swiglu_f32` ([n_tok, ffn]) + quant!
  GemmArgs a{};
  a.tiles = gu_mma.tiles;
  a.codes = src_act.codes + static_cast<std::size_t>(tok_off) * src_act.code_stride;
  a.codes_hi = (src_act.codes_hi != nullptr)
                   ? (src_act.codes_hi + static_cast<std::size_t>(tok_off) * src_act.code_stride)
                   : nullptr;
  a.scale = src_act.scale + tok_off;
  a.gsum = src_act.gsum + static_cast<std::size_t>(tok_off) * src_act.gsum_stride;
  a.out = tmp_swiglu_f32;
  a.out_seg_stride = 0;
  a.n_rt = static_cast<std::uint32_t>(n_ffn_rt);
  a.n_groups = static_cast<std::uint32_t>(gu_mma.n_groups);
  a.k_split = 1u;
  a.n_tok = static_cast<std::uint32_t>(n_tok);
  a.code_stride = static_cast<std::uint32_t>(src_act.code_stride);
  a.gsum_stride = static_cast<std::uint32_t>(src_act.gsum_stride);
  a.out_stride = static_cast<std::uint32_t>(ffn);

  if (!act16 && n_tok > 16) {
    bool use_noct16 = false;
    {
      int dev = 0;
      MASK_CUDA_CHECK(cudaGetDevice(&dev));
      std::lock_guard<std::mutex> lk(g_smem_mu);
      auto& info = get_device_smem_info_locked(dev);
      const std::size_t smem16 = 2u * MASK_TILED_SLAB(16u);
      if (n_tok > 64 && info.max_optin >= smem16) {
        std::size_t dummy = 0;
        ensure_kernel_smem(reinterpret_cast<const void*>(w4a8_gemm_tiled_kernel<16, true>), smem16,
                           info.configured_tiled16_swi, dummy);
        use_noct16 = true;
      }
    }
    if (use_noct16) {
      const dim3 tgrid(static_cast<unsigned int>((n_tok + 127) / 128),
                       static_cast<unsigned int>((n_ffn_rt + 15) / 16));
      w4a8_gemm_tiled_kernel<16, true><<<tgrid, 512, 2u * MASK_TILED_SLAB(16u), stream>>>(a);
    } else {
      const dim3 tgrid(static_cast<unsigned int>((n_tok + 63) / 64),
                       static_cast<unsigned int>((n_ffn_rt + 15) / 16));
      w4a8_gemm_tiled_kernel<8, true><<<tgrid, 512, 2u * MASK_TILED_SLAB(8u), stream>>>(a);
    }
  } else {
    const unsigned int grid = static_cast<unsigned int>((n_ffn_rt + 7) / 8);
    for (int off = 0; off < n_tok; off += 16) {
      const int chunk = (n_tok - off < 16) ? (n_tok - off) : 16;
      GemmArgs ac = a;
      ac.codes = a.codes + static_cast<std::size_t>(off) * src_act.code_stride;
      ac.codes_hi = (a.codes_hi != nullptr)
                        ? (a.codes_hi + static_cast<std::size_t>(off) * src_act.code_stride)
                        : nullptr;
      ac.scale = a.scale + off;
      ac.gsum = a.gsum + static_cast<std::size_t>(off) * src_act.gsum_stride;
      ac.out = a.out + static_cast<std::size_t>(off) * ffn;
      ac.n_tok = static_cast<std::uint32_t>(chunk);
      if (act16) {
        if (chunk <= 8) w4a8_gu_swiglu_small_kernel<1, 2><<<grid, 256, 0, stream>>>(ac);
        else w4a8_gu_swiglu_small_kernel<2, 2><<<grid, 256, 0, stream>>>(ac);
      } else {
        if (chunk <= 8) w4a8_gu_swiglu_small_kernel<1, 1><<<grid, 256, 0, stream>>>(ac);
        else w4a8_gu_swiglu_small_kernel<2, 1><<<grid, 256, 0, stream>>>(ac);
      }
    }
  }

  VecKernelArgs vq{};
  vq.res = tmp_swiglu_f32;
  vq.k = static_cast<std::uint32_t>(ffn);
  vq.codes = dst_act.codes;
  vq.codes_hi = act16 ? dst_act.codes_hi : nullptr;
  vq.scale = dst_act.scale;
  vq.gsum = dst_act.gsum;
  vq.code_stride = static_cast<std::uint32_t>(dst_act.code_stride);
  vq.gsum_stride = static_cast<std::uint32_t>(dst_act.gsum_stride);
  vq.act16 = act16 ? 1u : 0u;
  vq.wide = vec_wide_buf;
  mask_vec_launch(vq, n_tok, stream);
}

void w4a8_lm_head_argmax(
    const PackedQ4MmaMatrix& head_mma,
    const ActQuantBufs& act,
    int tok_off, int n_tok,
    int vocab_size,
    float logit_scale, float softcap,
    HeadHit* hit_pool,
    StepState* step_dev,
    bool act16, cudaStream_t stream) {
  if (n_tok <= 0 || !head_mma.valid()) return;
  const std::uint32_t n_ctas = static_cast<std::uint32_t>((head_mma.n_rt + 15) / 16);
  for (int off = 0; off < n_tok; off += 16) {
    const int chunk = (n_tok - off < 16) ? (n_tok - off) : 16;
    const int cur_off = tok_off + off;
    LmHeadFusedArgs a{};
    a.tiles = head_mma.tiles;
    a.codes = act.codes + static_cast<std::size_t>(cur_off) * act.code_stride;
    a.codes_hi = (act.codes_hi != nullptr)
                     ? (act.codes_hi + static_cast<std::size_t>(cur_off) * act.code_stride)
                     : nullptr;
    a.scale = act.scale + cur_off;
    a.gsum = act.gsum + static_cast<std::size_t>(cur_off) * act.gsum_stride;
    a.pool = hit_pool;
    a.n_rt = static_cast<std::uint32_t>(head_mma.n_rt);
    a.n_groups = static_cast<std::uint32_t>(head_mma.n_groups);
    a.vocab_size = static_cast<std::uint32_t>(vocab_size);
    a.n_tok = static_cast<std::uint32_t>(chunk);
    a.code_stride = static_cast<std::uint32_t>(act.code_stride);
    a.gsum_stride = static_cast<std::uint32_t>(act.gsum_stride);

    if (act16) {
      if (chunk <= 8) w4a8_lm_head_fused_kernel<1, 2, 1><<<n_ctas, 256, 0, stream>>>(a);
      else w4a8_lm_head_fused_kernel<2, 2, 1><<<n_ctas, 256, 0, stream>>>(a);
    } else {
      if (chunk <= 8) w4a8_lm_head_fused_kernel<1, 1, 1><<<n_ctas, 256, 0, stream>>>(a);
      else w4a8_lm_head_fused_kernel<2, 1, 1><<<n_ctas, 256, 0, stream>>>(a);
    }
    head_hit_merge_argmax_kernel<<<static_cast<unsigned int>(chunk), 256, 0, stream>>>(
        hit_pool, step_dev, static_cast<std::uint32_t>(off), n_ctas, logit_scale, softcap);
  }
}

void w4a8_lm_head_top16(
    const PackedQ4MmaMatrix& head_mma,
    const ActQuantBufs& act,
    int tok_off, int n_tok,
    int vocab_size,
    float logit_scale, float softcap,
    HeadHit* hit_pool,
    std::int32_t* out_ids, float* out_vals,
    bool act16, cudaStream_t stream) {
  if (n_tok <= 0 || !head_mma.valid()) return;
  const std::uint32_t n_ctas = static_cast<std::uint32_t>((head_mma.n_rt + 15) / 16);
  for (int off = 0; off < n_tok; off += 16) {
    const int chunk = (n_tok - off < 16) ? (n_tok - off) : 16;
    const int cur_off = tok_off + off;
    LmHeadFusedArgs a{};
    a.tiles = head_mma.tiles;
    a.codes = act.codes + static_cast<std::size_t>(cur_off) * act.code_stride;
    a.codes_hi = (act.codes_hi != nullptr)
                     ? (act.codes_hi + static_cast<std::size_t>(cur_off) * act.code_stride)
                     : nullptr;
    a.scale = act.scale + cur_off;
    a.gsum = act.gsum + static_cast<std::size_t>(cur_off) * act.gsum_stride;
    a.pool = hit_pool;
    a.n_rt = static_cast<std::uint32_t>(head_mma.n_rt);
    a.n_groups = static_cast<std::uint32_t>(head_mma.n_groups);
    a.vocab_size = static_cast<std::uint32_t>(vocab_size);
    a.n_tok = static_cast<std::uint32_t>(chunk);
    a.code_stride = static_cast<std::uint32_t>(act.code_stride);
    a.gsum_stride = static_cast<std::uint32_t>(act.gsum_stride);

    if (act16) {
      if (chunk <= 8) w4a8_lm_head_fused_kernel<1, 2, 16><<<n_ctas, 256, 0, stream>>>(a);
      else w4a8_lm_head_fused_kernel<2, 2, 16><<<n_ctas, 256, 0, stream>>>(a);
    } else {
      if (chunk <= 8) w4a8_lm_head_fused_kernel<1, 1, 16><<<n_ctas, 256, 0, stream>>>(a);
      else w4a8_lm_head_fused_kernel<2, 1, 16><<<n_ctas, 256, 0, stream>>>(a);
    }
    head_hit_merge_top16_kernel<<<static_cast<unsigned int>(chunk), 256, 0, stream>>>(
        hit_pool, out_ids + static_cast<std::size_t>(off) * 16u,
        out_vals + static_cast<std::size_t>(off) * 16u, n_ctas, logit_scale, softcap);
  }
}

void mask_vec_launch(const VecKernelArgs& args_in, int n_tok, cudaStream_t stream) {
  if (n_tok <= 0 || args_in.k == 0u) return;
  VecKernelArgs args = args_in;
  args.n_tok = static_cast<std::uint32_t>(n_tok);
  const std::size_t want_smem = (kVecWarps + args.k) * sizeof(float);
  std::size_t launch_smem = kVecWarps * sizeof(float);

  {
    int dev = 0;
    MASK_CUDA_CHECK(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lk(g_smem_mu);
    auto& info = get_device_smem_info_locked(dev);
    if (args.wide == nullptr || want_smem <= info.max_optin) {
      if (want_smem <= info.max_optin) {
        args.wide = nullptr;
        ensure_kernel_smem(reinterpret_cast<const void*>(mask_vec_kernel), want_smem,
                           info.configured_vec, info.vec_configured_bytes);
        launch_smem = want_smem;
      }
    }
  }
  mask_vec_kernel<<<static_cast<unsigned int>(n_tok), kVecThreads, launch_smem, stream>>>(args);
}

void embed_gather_f32_from_step(
    const QuantMatrixView& emb, const StepState* step_dev,
    float* out_f32, int n_tok, bool apply_weightless_rmsnorm,
    float rms_eps, cudaStream_t stream) {
  if (n_tok <= 0) return;
  const std::size_t smem = (kVecWarps + static_cast<std::size_t>(emb.K)) * sizeof(float);
  embed_gather_frac_q4_f32_step_kernel<<<static_cast<unsigned int>(n_tok), kVecThreads, smem, stream>>>(
      static_cast<const std::uint8_t*>(emb.weight),
      static_cast<const __half*>(emb.scale),
      static_cast<const __half*>(emb.offset),
      step_dev, out_f32, emb.K, apply_weightless_rmsnorm, rms_eps);
}

void embed_gather_host_row_f32(
    const QuantMatrixView& host_emb, std::int32_t token_id,
    float* out_row_host, bool apply_weightless_rmsnorm, float rms_eps) {
  const int H = host_emb.K;
  if (token_id < 0 || token_id >= host_emb.N) token_id = 0;

  double ss = 0.0;
  if (host_emb.format == WeightFormat::FRAC_Q4_256) {
    const int n_groups = H / 256;
    const auto* wp = static_cast<const std::uint8_t*>(host_emb.weight) +
                     static_cast<std::size_t>(token_id) * (H / 2);
    const auto* ws = static_cast<const __half*>(host_emb.scale) +
                     static_cast<std::size_t>(token_id) * n_groups;
    const auto* wo = static_cast<const __half*>(host_emb.offset) +
                     static_cast<std::size_t>(token_id) * n_groups;
    for (int g = 0; g < n_groups; ++g) {
      const float sc = __half2float(ws[g]);
      const float off = __half2float(wo[g]);
      for (int j = 0; j < 128; ++j) {
        const std::uint8_t b = wp[g * 128 + j];
        const float v0 = (static_cast<float>(b & 0xFu) + off) * sc;
        const float v1 = (static_cast<float>(b >> 4) + off) * sc;
        out_row_host[g * 256 + j * 2 + 0] = v0;
        out_row_host[g * 256 + j * 2 + 1] = v1;
        ss += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
      }
    }
  } else {
    std::vector<__nv_bfloat16> tmp(H);
    embed_gather_host_row(host_emb, token_id, tmp.data(), apply_weightless_rmsnorm, rms_eps);
    for (int i = 0; i < H; ++i) out_row_host[i] = __bfloat162float(tmp[i]);
    return;
  }

  if (apply_weightless_rmsnorm) {
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(H) + rms_eps));
    for (int i = 0; i < H; ++i) out_row_host[i] *= inv;
  }
}

void argmax_logits_to_step(
    const float* raw_logits, StepState* step_dev,
    int n_tok, int vocab_size, int y_stride,
    float logit_scale, float softcap, cudaStream_t stream) {
  if (n_tok <= 0) return;
  argmax_logits_to_step_kernel<<<static_cast<unsigned int>(n_tok), 1024, 0, stream>>>(
      raw_logits, step_dev, static_cast<std::uint32_t>(vocab_size),
      static_cast<std::uint32_t>(y_stride), logit_scale, softcap);
}

void tree_compact_f32_rows(
    const TreeState* tree_dev, float* rows, int stride, cudaStream_t stream) {
  if (stride <= 0) return;
  tree_compact_f32_rows_kernel<<<1, 1024, 0, stream>>>(
      tree_dev, rows, static_cast<std::uint32_t>(stride));
}

void convert_bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  convert_bf16_to_f32_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(
      src, dst, n);
}

void convert_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  convert_f32_to_bf16_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(
      src, dst, n);
}

}  // namespace mask::kernels
