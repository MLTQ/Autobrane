// Dynamic-dimension Sparse MoE CUDA kernels for Qwunner (sm_89 / sm_120a).
// Features:
//   - Top-K-before-softmax warp router (cuts 256 expf -> top_k expf when norm_topk_prob)
//   - Register-direct m16n8k16 Tensor-Core MoE decode (T=1..8) with on-the-fly deduplication,
//     separate gate/up in rows 0..7 / 8..15 (zero SwiGLU shuffle), bank-conflict-free down combine,
//     supporting NVFP4_G16, OQ3, VQ2, and BF16!
//   - Zero-host-sync single-launch GPU-planned grouped Tensor-Core MoE prefill (T > 8) across
//     NVFP4_G16, OQ3, VQ2, and BF16 with dynamic (E, top_k, H, I) fallback.
// Decode & prefill MMA architectures adapted from satellitedown/qwengine (Apache-2.0).

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwunner::kernels {
namespace {

__constant__ float4 kVQ2_cb[256];
__constant__ uint2 kVQ2_cb_bf16[256];
__constant__ float kOQ3_cb[8] = {-1.0f, -0.618f, -0.353f, -0.114f, 0.114f, 0.353f, 0.618f, 1.0f};
// Pre-packed BF16 bytes for register-only prmt.b32 OQ3 decode (zero __constant__ bank serialization!):
// [0]=lo_bytes(0..3), [1]=lo_bytes(4..7), [2]=hi_bytes(0..3), [3]=hi_bytes(4..7).
__constant__ std::uint32_t kOQ3_prmt[4] = {0xE9B51E80u, 0x801EB5E9u, 0xBDBEBFBFu, 0x3F3F3E3Du};

struct Oq3LutRegs {
  std::uint32_t lo03, lo47, hi03, hi47;
};

__device__ __forceinline__ Oq3LutRegs load_oq3_lut_regs() {
  return {kOQ3_prmt[0], kOQ3_prmt[1], kOQ3_prmt[2], kOQ3_prmt[3]};
}

// Register-only prmt.b32 decode of 4 3-bit OQ3 codes (low 12 bits of `codes12`) -> 2 scaled BF16x2.
__device__ __forceinline__ void oq3_decode4_bf16x2(std::uint32_t codes12, const Oq3LutRegs& lut,
                                                   __nv_bfloat162 sc, std::uint32_t& out0,
                                                   std::uint32_t& out1) {
  const std::uint32_t sel = (codes12 & 7u) | (((codes12 >> 3) & 7u) << 4) |
                            (((codes12 >> 6) & 7u) << 8) | (((codes12 >> 9) & 7u) << 12);
  const std::uint32_t lo4 = nvfp4_prmt_b32(lut.lo03, lut.lo47, sel);
  const std::uint32_t hi4 = nvfp4_prmt_b32(lut.hi03, lut.hi47, sel);
  const std::uint32_t raw0 = nvfp4_prmt_b32(lo4, hi4, 0x5140u);
  const std::uint32_t raw1 = nvfp4_prmt_b32(lo4, hi4, 0x7362u);
  const __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw0), sc);
  const __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw1), sc);
  out0 = *reinterpret_cast<const std::uint32_t*>(&s0);
  out1 = *reinterpret_cast<const std::uint32_t*>(&s1);
}

// ============================================================================
// 1. Router: Fast Warp Top-K-Before-Softmax (E <= 256, norm_topk) + General Fallback
// ============================================================================

// Monotone order key: higher float score wins; equal scores break ties toward LOWER expert ID.
__device__ __forceinline__ std::uint64_t score_id_order_key(float score, int id) {
  std::uint32_t bits = __float_as_uint(score);
  const std::uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  bits ^= mask;
  return (static_cast<std::uint64_t>(bits) << 32) | static_cast<std::uint32_t>(~id);
}

__device__ __forceinline__ float score_from_order_key(std::uint64_t key) {
  std::uint32_t bits = static_cast<std::uint32_t>(key >> 32);
  const std::uint32_t mask = (bits & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(bits ^ mask);
}

__device__ __forceinline__ int id_from_order_key(std::uint64_t key) {
  return static_cast<int>(~static_cast<std::uint32_t>(key & 0xFFFFFFFFu));
}

// 1 warp per token: selects top-K directly on raw logits (since softmax is strictly monotone and
// norm_topk renormalizes, the full-E denominator cancels -> only top_k expf calls in parallel!).
__global__ void __launch_bounds__(128)
    moe_route_topk_before_softmax_kernel(const float* __restrict__ logits, int stride, int T,
                                         int num_experts, int top_k,
                                         std::int32_t* __restrict__ idx_out,
                                         float* __restrict__ wts_out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (t >= T) return;

  const float* row = logits + static_cast<std::int64_t>(t) * stride;
  std::uint64_t keys[8];
  std::uint64_t my_best = 0ull;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const std::uint64_t key = (e < num_experts) ? score_id_order_key(row[e], e) : 0ull;
    keys[i] = key;
    if (key > my_best) my_best = key;
  }

  int my_sel_e = 0;
  float my_sel_v = 0.f;
  float vmax = 0.f;
  for (int k = 0; k < top_k; ++k) {
    std::uint64_t win = my_best;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const std::uint64_t other = __shfl_xor_sync(0xffffffffu, win, o);
      if (other > win) win = other;
    }
    if (k == 0) vmax = score_from_order_key(win);
    if (lane == k) {
      my_sel_e = id_from_order_key(win);
      my_sel_v = score_from_order_key(win);
    }
    if (my_best == win) {
      std::uint64_t next = 0ull;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (keys[i] == win) keys[i] = 0ull;
        else if (keys[i] > next) next = keys[i];
      }
      my_best = next;
    }
  }

  const float w_raw = (lane < top_k) ? expf(my_sel_v - vmax) : 0.f;
  const float wsum = warp_sum(w_raw);
  if (lane < top_k) {
    const float inv_w = (wsum > 0.f) ? (1.0f / wsum) : 0.f;
    idx_out[static_cast<std::int64_t>(t) * top_k + lane] = my_sel_e;
    wts_out[static_cast<std::int64_t>(t) * top_k + lane] = w_raw * inv_w;
  }
}

__global__ void moe_route_softmax_kernel(const float* __restrict__ logits, int stride, int T,
                                         int num_experts, int top_k, bool norm_topk,
                                         std::int32_t* __restrict__ idx_out,
                                         float* __restrict__ wts_out) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const float* row = logits + static_cast<std::int64_t>(t) * stride;

  __shared__ float probs[1024];
  __shared__ float smem[8];

  float mx = -1e30f;
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) mx = fmaxf(mx, row[e]);
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : -1e30f;
    v = warp_max(v);
    if (threadIdx.x == 0) smem[0] = v;
  }
  __syncthreads();
  const float max_l = smem[0];

  float sum = 0.f;
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
    const float p = expf(row[e] - max_l);
    probs[e] = p;
    sum += p;
  }
  sum = warp_sum(sum);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
  }
  __syncthreads();
  const float inv_sum = 1.0f / smem[0];
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) probs[e] *= inv_sum;
  __syncthreads();

  if (threadIdx.x == 0) {
    std::int32_t* o_idx = idx_out + static_cast<std::int64_t>(t) * top_k;
    float* o_wts = wts_out + static_cast<std::int64_t>(t) * top_k;
    float w_sum = 0.f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = 0;
      float best_p = -1.f;
      for (int e = 0; e < num_experts; ++e) {
        if (probs[e] > best_p) {
          best_p = probs[e];
          best_e = e;
        }
      }
      o_idx[k] = best_e;
      o_wts[k] = best_p;
      w_sum += best_p;
      probs[best_e] = -2.f;
    }
    if (norm_topk && w_sum > 0.f) {
      const float inv = 1.0f / w_sum;
      for (int k = 0; k < top_k; ++k) o_wts[k] *= inv;
    }
  }
}

// ============================================================================
// 2. Unified 32-Element Format Unpackers for Tensor-Core m16n8k16 Decode (T=1..8)
//    Each thread processes 32 contiguous K-elements (2 group-16s) into 8 MMAs
//    (streaming 4 elements = 2 bf16x2 per MMA for low register pressure & 8 CTAs/SM!).
// ============================================================================

template <MoeFormat Fmt>
struct Chunk32 {};

template <>
struct Chunk32<MoeFormat::NVFP4_G16> {
  uint4 q;
  std::uint16_t s;
};

template <>
struct Chunk32<MoeFormat::OQ3> {
  std::uint32_t w0, w1, w2;  // 12 bytes = 2 x 48-bit groups
  std::uint16_t s;
};

template <>
struct Chunk32<MoeFormat::VQ2> {
  uint2 idx;                 // 8 bytes = 8 codebook indices = 32 elements
  std::uint16_t s;
};

template <>
struct Chunk32<MoeFormat::BF16> {
  uint4 v0, v1, v2, v3;      // 64 bytes = 32 BF16 elements
};

template <MoeFormat Fmt>
__device__ __forceinline__ Chunk32<Fmt> load_chunk32(const void* w_base, const void* s_base,
                                                     std::int64_t row_idx, int K, int c,
                                                     std::uint64_t pol) {
  Chunk32<Fmt> ch{};
  if constexpr (Fmt == MoeFormat::NVFP4_G16) {
    const auto* w = static_cast<const std::uint8_t*>(w_base) + row_idx * (K >> 1) + 16 * c;
    const auto* s = static_cast<const std::uint8_t*>(s_base) + row_idx * (K >> 4) + 2 * c;
    ch.q = ldg_stream_u4(w, pol);
    ch.s = ldg_stream_u16(s, pol);
  } else if constexpr (Fmt == MoeFormat::OQ3) {
    const auto* w = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::uint8_t*>(w_base) + row_idx * ((K * 3) >> 3)) + 3 * c;
    const auto* s = static_cast<const std::uint8_t*>(s_base) + row_idx * (K >> 4) + 2 * c;
    ch.w0 = ldg_stream_u32(w + 0, pol);
    ch.w1 = ldg_stream_u32(w + 1, pol);
    ch.w2 = ldg_stream_u32(w + 2, pol);
    ch.s = ldg_stream_u16(s, pol);
  } else if constexpr (Fmt == MoeFormat::VQ2) {
    const auto* w = static_cast<const std::uint8_t*>(w_base) + row_idx * (K >> 2) + 8 * c;
    const auto* s = static_cast<const std::uint8_t*>(s_base) + row_idx * (K >> 4) + 2 * c;
    ch.idx = ldg_stream_u2(w, pol);
    ch.s = ldg_stream_u16(s, pol);
  } else {
    const auto* w = static_cast<const __nv_bfloat16*>(w_base) + row_idx * K + 32 * c;
    const auto* w4 = reinterpret_cast<const uint4*>(w);
    ch.v0 = ldg_stream_u4(w4 + 0, pol);
    ch.v1 = ldg_stream_u4(w4 + 1, pol);
    ch.v2 = ldg_stream_u4(w4 + 2, pol);
    ch.v3 = ldg_stream_u4(w4 + 3, pol);
  }
  return ch;
}

template <MoeFormat Fmt>
struct TcFrag {
  Chunk32<Fmt> r0;
  Chunk32<Fmt> r1;
  std::uint32_t x[16];  // 32 BF16 activations (16 bf16x2 pairs)
};

__device__ __forceinline__ void load_x32(std::uint32_t (&xv)[16], const __nv_bfloat16* xrow,
                                         int c) {
  if (xrow) {
    const uint4* xp = reinterpret_cast<const uint4*>(xrow + 32 * c);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 q = xp[v];
      xv[4 * v + 0] = q.x;
      xv[4 * v + 1] = q.y;
      xv[4 * v + 2] = q.z;
      xv[4 * v + 3] = q.w;
    }
  } else {
#pragma unroll
    for (int v = 0; v < 16; ++v) xv[v] = 0u;
  }
}

template <MoeFormat Fmt>
__device__ __forceinline__ void mma_frag32(const TcFrag<Fmt>& f, float (&d)[4],
                                           const Oq3LutRegs& oq3_lut,
                                           const uint2* __restrict__ s_vq2) {
  if constexpr (Fmt == MoeFormat::NVFP4_G16) {
    const float2 s0f = fp8x2_e4m3_to_float2(f.r0.s);
    const float2 s1f = fp8x2_e4m3_to_float2(f.r1.s);
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(s0f.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(s0f.y);
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(s1f.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(s1f.y);
    const std::uint32_t w0[4] = {f.r0.q.x, f.r0.q.y, f.r0.q.z, f.r0.q.w};
    const std::uint32_t w1[4] = {f.r1.q.x, f.r1.q.y, f.r1.q.z, f.r1.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      std::uint32_t a[4], b[4];
      bf16x2_from_e2m1x4(w0[w], a);
      bf16x2_from_e2m1x4(w1[w], b);
      const __nv_bfloat162 sc0 = (w < 2) ? s0_lo : s0_hi;
      const __nv_bfloat162 sc1 = (w < 2) ? s1_lo : s1_hi;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), sc0);
        const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), sc1);
        a[i] = *reinterpret_cast<const std::uint32_t*>(&ca);
        b[i] = *reinterpret_cast<const std::uint32_t*>(&cb);
      }
      mma_bf16(d[0], d[1], d[2], d[3], a[0], b[0], a[1], b[1], f.x[4 * w + 0], f.x[4 * w + 1]);
      mma_bf16(d[0], d[1], d[2], d[3], a[2], b[2], a[3], b[3], f.x[4 * w + 2], f.x[4 * w + 3]);
    }
  } else if constexpr (Fmt == MoeFormat::OQ3) {
    const float2 s0f = fp8x2_e4m3_to_float2(f.r0.s);
    const float2 s1f = fp8x2_e4m3_to_float2(f.r1.s);
    const __nv_bfloat162 sc0[2] = {__float2bfloat162_rn(s0f.x), __float2bfloat162_rn(s0f.y)};
    const __nv_bfloat162 sc1[2] = {__float2bfloat162_rn(s1f.x), __float2bfloat162_rn(s1f.y)};
    const std::uint64_t g0[2] = {
        static_cast<std::uint64_t>(f.r0.w0) | (static_cast<std::uint64_t>(f.r0.w1 & 0xFFFFu) << 32),
        static_cast<std::uint64_t>(f.r0.w1 >> 16) | (static_cast<std::uint64_t>(f.r0.w2) << 16)};
    const std::uint64_t g1[2] = {
        static_cast<std::uint64_t>(f.r1.w0) | (static_cast<std::uint64_t>(f.r1.w1 & 0xFFFFu) << 32),
        static_cast<std::uint64_t>(f.r1.w1 >> 16) | (static_cast<std::uint64_t>(f.r1.w2) << 16)};
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int sh = q * 12;
        std::uint32_t a0, a1, b0, b1;
        oq3_decode4_bf16x2(static_cast<std::uint32_t>(g0[gi] >> sh), oq3_lut, sc0[gi], a0, a1);
        oq3_decode4_bf16x2(static_cast<std::uint32_t>(g1[gi] >> sh), oq3_lut, sc1[gi], b0, b1);
        const int xk = gi * 8 + q * 2;
        mma_bf16(d[0], d[1], d[2], d[3], a0, b0, a1, b1, f.x[xk], f.x[xk + 1]);
      }
    }
  } else if constexpr (Fmt == MoeFormat::VQ2) {
    const float2 s0f = fp8x2_e4m3_to_float2(f.r0.s);
    const float2 s1f = fp8x2_e4m3_to_float2(f.r1.s);
    const __nv_bfloat162 sc0[2] = {__float2bfloat162_rn(s0f.x), __float2bfloat162_rn(s0f.y)};
    const __nv_bfloat162 sc1[2] = {__float2bfloat162_rn(s1f.x), __float2bfloat162_rn(s1f.y)};
    const std::uint32_t idx0[2] = {f.r0.idx.x, f.r0.idx.y};
    const std::uint32_t idx1[2] = {f.r1.idx.x, f.r1.idx.y};
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint2 c0 = s_vq2[(idx0[gi] >> (8 * q)) & 0xFFu];
        const uint2 c1 = s_vq2[(idx1[gi] >> (8 * q)) & 0xFFu];
        const __nv_bfloat162 ma0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&c0.x), sc0[gi]);
        const __nv_bfloat162 ma1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&c0.y), sc0[gi]);
        const __nv_bfloat162 mb0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&c1.x), sc1[gi]);
        const __nv_bfloat162 mb1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&c1.y), sc1[gi]);
        const int xk = gi * 8 + q * 2;
        mma_bf16(d[0], d[1], d[2], d[3], *reinterpret_cast<const std::uint32_t*>(&ma0),
                 *reinterpret_cast<const std::uint32_t*>(&mb0),
                 *reinterpret_cast<const std::uint32_t*>(&ma1),
                 *reinterpret_cast<const std::uint32_t*>(&mb1), f.x[xk], f.x[xk + 1]);
      }
    }
  } else {
    const uint4 a4[4] = {f.r0.v0, f.r0.v1, f.r0.v2, f.r0.v3};
    const uint4 b4[4] = {f.r1.v0, f.r1.v1, f.r1.v2, f.r1.v3};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mma_bf16(d[0], d[1], d[2], d[3], a4[w].x, b4[w].x, a4[w].y, b4[w].y, f.x[4 * w + 0],
               f.x[4 * w + 1]);
      mma_bf16(d[0], d[1], d[2], d[3], a4[w].z, b4[w].z, a4[w].w, b4[w].w, f.x[4 * w + 2],
               f.x[4 * w + 3]);
    }
  }
}

__device__ __forceinline__ std::uint64_t slot_mask64(int e, int lo, int hi) {
  const std::uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
  const std::uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
  return static_cast<std::uint64_t>(m0) | (static_cast<std::uint64_t>(m1) << 32);
}

// ============================================================================
// 3. Tensor-Core MoE Decode Kernels (T=1..8, top_k<=8, H%128==0, I%8==0 / I%128==0, H%16==0)
//    - Gate rows 0..7 in r0, Up rows 0..7 in r1 -> zero SwiGLU shuffles!
//    - On-the-fly ballot deduplication -> each unique expert read ONCE across all T tokens!
// ============================================================================

template <MoeFormat Fmt>
__global__ void __launch_bounds__(128, 6)
    moe_up_tc_decode_kernel(const __nv_bfloat16* __restrict__ x,
                            const std::int32_t* __restrict__ idx, MoeExpertsView ex, int T,
                            int top_k, __nv_bfloat16* __restrict__ out) {
  constexpr int kUpWarps = 4;
  // Transposed [kUpWarps][4][32] layout eliminates 4-way SMEM bank conflicts on store & reduce!
  __shared__ float red[kUpWarps][4][32];
  __shared__ uint2 s_vq2[(Fmt == MoeFormat::VQ2) ? 256 : 1];
  __shared__ std::uint64_t s_mask;
  __shared__ int s_expert;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;  // 0..7 (8 rows of gate & 8 rows of up, AND token index for x)
  const int t = lane & 3;   // 0..3
  const int tile = static_cast<int>(blockIdx.x);
  const int slot = static_cast<int>(blockIdx.y);
  const int nslots = T * top_k;

  const int lo = (lane < nslots) ? idx[lane] : -1;
  const int hi = (lane + 32 < nslots) ? idx[lane + 32] : -1;
  const int e = idx[slot];
  const std::uint64_t mask = slot_mask64(e, lo, hi);
  if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
  if (threadIdx.x == 0) {
    s_mask = mask;
    s_expert = e;
  }
  if constexpr (Fmt == MoeFormat::VQ2) {
    s_vq2[threadIdx.x] = kVQ2_cb_bf16[threadIdx.x];
    s_vq2[threadIdx.x + 128] = kVQ2_cb_bf16[threadIdx.x + 128];
    __syncthreads();
  }
  const Oq3LutRegs oq3_lut = (Fmt == MoeFormat::OQ3) ? load_oq3_lut_regs() : Oq3LutRegs{};

  const int K = ex.hidden;
  const int I = ex.inter;
  const std::uint32_t tk_mask = (1u << top_k) - 1u;
  const bool tok_on = (g < T) && (((mask >> (g * top_k)) & tk_mask) != 0u);
  const __nv_bfloat16* xrow = tok_on ? (x + static_cast<std::int64_t>(g) * K) : nullptr;
  const std::int64_t row_idx = static_cast<std::int64_t>(e) * I + tile * 8 + g;
  const std::uint64_t pol = l2_evict_first_policy();
  const int n_iters = (K >> 7) / kUpWarps;

  TcFrag<Fmt> nxt;
  {
    const int c0 = 4 * warp + t;
    nxt.r0 = load_chunk32<Fmt>(ex.gate_w, ex.gate_s, row_idx, K, c0, pol);
    nxt.r1 = load_chunk32<Fmt>(ex.up_w, ex.up_s, row_idx, K, c0, pol);
    load_x32(nxt.x, xrow, c0);
  }

  float d[4] = {0.f, 0.f, 0.f, 0.f};
  for (int it = 0; it < n_iters; ++it) {
    const TcFrag<Fmt> cur = nxt;
    if (it + 1 < n_iters) {
      const int cn = 4 * (warp + (it + 1) * kUpWarps) + t;
      nxt.r0 = load_chunk32<Fmt>(ex.gate_w, ex.gate_s, row_idx, K, cn, pol);
      nxt.r1 = load_chunk32<Fmt>(ex.up_w, ex.up_s, row_idx, K, cn, pol);
      load_x32(nxt.x, xrow, cn);
    }
    mma_frag32<Fmt>(cur, d, oq3_lut, s_vq2);
  }
  // Handle any tail blocks if (K/128) is not divisible by 4.
  for (int c_blk = n_iters * kUpWarps + warp; c_blk < (K >> 7); c_blk += kUpWarps) {
    TcFrag<Fmt> cur;
    const int cn = 4 * c_blk + t;
    cur.r0 = load_chunk32<Fmt>(ex.gate_w, ex.gate_s, row_idx, K, cn, pol);
    cur.r1 = load_chunk32<Fmt>(ex.up_w, ex.up_s, row_idx, K, cn, pol);
    load_x32(cur.x, xrow, cn);
    mma_frag32<Fmt>(cur, d, oq3_lut, s_vq2);
  }

#pragma unroll
  for (int v = 0; v < 4; ++v) red[warp][v][lane] = d[v];
  __syncthreads();

  if (warp == 0) {
    const int exp_id = s_expert;
    const std::uint64_t smask = s_mask;
    const float gf = (Fmt == MoeFormat::BF16) ? 1.0f : ex.gate_s2[exp_id];
    const float uf = (Fmt == MoeFormat::BF16) ? 1.0f : ex.up_s2[exp_id];
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < kUpWarps; ++ww) {
#pragma unroll
      for (int v = 0; v < 4; ++v) s[v] += red[ww][v][lane];
    }
    const float g0 = s[0] * gf;
    const float g1 = s[1] * gf;
    const float u0 = s[2] * uf;
    const float u1 = s[3] * uf;
    const int out_row = tile * 8 + g;
    const int n0 = 2 * t;
    const int n1 = 2 * t + 1;

    if (n0 < T) {
      std::uint32_t km = static_cast<std::uint32_t>(smask >> (n0 * top_k)) & tk_mask;
      if (km) {
        const __nv_bfloat16 a0 = __float2bfloat16_rn(silu_f(g0) * u0);
        while (km) {
          const int k = __ffs(km) - 1;
          km &= km - 1;
          out[(static_cast<std::int64_t>(n0) * top_k + k) * I + out_row] = a0;
        }
      }
    }
    if (n1 < T) {
      std::uint32_t km = static_cast<std::uint32_t>(smask >> (n1 * top_k)) & tk_mask;
      if (km) {
        const __nv_bfloat16 a1 = __float2bfloat16_rn(silu_f(g1) * u1);
        while (km) {
          const int k = __ffs(km) - 1;
          km &= km - 1;
          out[(static_cast<std::int64_t>(n1) * top_k + k) * I + out_row] = a1;
        }
      }
    }
  }
}

template <MoeFormat Fmt, int MaxM, int DownPar>
__global__ void __launch_bounds__(4 * DownPar * 32, 1)
    moe_down_tc_combine_kernel(const __nv_bfloat16* __restrict__ act,
                               const std::int32_t* __restrict__ idx,
                               const float* __restrict__ wts, MoeExpertsView ex, int T, int top_k,
                               float* __restrict__ out,
                               const __nv_bfloat16* __restrict__ shared_out,
                               const float* __restrict__ shared_gate_l, int shared_gate_stride) {
  constexpr int kTile = 16;
  constexpr int kDownGroups = 4;  // 4 warps cooperate across K in 128-element stripes
  constexpr int kDownWarps = kDownGroups * DownPar;
  constexpr int kYbufStride = kTile + 2;  // bank-conflict-free epilogue
  __shared__ float part[2][kDownWarps][4][32];
  __shared__ float ybuf[MaxM][8][kYbufStride];
  __shared__ uint2 s_vq2[(Fmt == MoeFormat::VQ2) ? 256 : 1];
  __shared__ int uexp[8 * MaxM];
  __shared__ unsigned long long umask[8 * MaxM];
  __shared__ float swts[8 * MaxM];
  __shared__ int nuniq;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int tile = static_cast<int>(blockIdx.x);
  const int nslots = T * top_k;
  const std::uint32_t tk_mask = (1u << top_k) - 1u;

  if constexpr (Fmt == MoeFormat::VQ2) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_vq2[i] = kVQ2_cb_bf16[i];
  }
  const Oq3LutRegs oq3_lut = (Fmt == MoeFormat::OQ3) ? load_oq3_lut_regs() : Oq3LutRegs{};

  if (warp == 0) {
    const int lo = (lane < nslots) ? idx[lane] : -1;
    const int hi = (MaxM > 4 && lane + 32 < nslots) ? idx[lane + 32] : -1;
    if (lane < nslots) swts[lane] = wts[lane];
    if (MaxM > 4 && lane + 32 < nslots) swts[lane + 32] = wts[lane + 32];
    std::uint64_t rem = (nslots == 64) ? ~0ull : ((1ull << nslots) - 1ull);
    int u = 0;
    for (; rem; ++u) {
      const int s = __ffsll(static_cast<long long>(rem)) - 1;
      const int e = __shfl_sync(0xffffffffu, (s < 32) ? lo : hi, s & 31);
      const std::uint64_t m = slot_mask64(e, lo, hi);
      rem &= ~m;
      if (lane == 0) {
        uexp[u] = e;
        umask[u] = m;
      }
    }
    if (lane == 0) nuniq = u;
  }
  __syncthreads();

  const int U = nuniq;
  const int K = ex.inter;
  const int R = ex.hidden;
  const int p = warp / kDownGroups;
  const int j_warp = warp & (kDownGroups - 1);
  const int n_chunks = K >> 7;  // K / 128 (>= 1; typically 4 for I=512)
  const std::uint64_t pol = l2_evict_first_policy();

  auto xrow_for = [&](int u) -> const __nv_bfloat16* {
    if (g >= T) return nullptr;
    const std::uint32_t km = static_cast<std::uint32_t>(umask[u] >> (g * top_k)) & tk_mask;
    return km ? (act + (static_cast<std::int64_t>(g) * top_k + (__ffs(km) - 1)) * K) : nullptr;
  };

  // Software-pipeline across experts when n_chunks == kDownGroups (I == 512, Qwen4's exact shape!):
  // overlaps DRAM load of expert (u + DownPar) with MMA + SMEM reduction of expert u.
  const bool fast_pipe = (n_chunks == kDownGroups);
  TcFrag<Fmt> nxt_fr;
  if (fast_pipe && p < U) {
    const int e0 = uexp[p];
    const std::int64_t r0_idx = static_cast<std::int64_t>(e0) * R + tile * kTile + g;
    const int c = 4 * j_warp + t;
    nxt_fr.r0 = load_chunk32<Fmt>(ex.down_w, ex.down_s, r0_idx, K, c, pol);
    nxt_fr.r1 = load_chunk32<Fmt>(ex.down_w, ex.down_s, r0_idx + 8, K, c, pol);
    load_x32(nxt_fr.x, xrow_for(p), c);
  }

  int stage = 0;
#pragma unroll 1
  for (int base = 0; base < U; base += DownPar) {
    const int st = stage;
    const int u = base + p;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    if (fast_pipe) {
      const TcFrag<Fmt> cur_fr = nxt_fr;
      const int u_nxt = u + DownPar;
      if (u_nxt < U) {
        const int en = uexp[u_nxt];
        const std::int64_t rn_idx = static_cast<std::int64_t>(en) * R + tile * kTile + g;
        const int c = 4 * j_warp + t;
        nxt_fr.r0 = load_chunk32<Fmt>(ex.down_w, ex.down_s, rn_idx, K, c, pol);
        nxt_fr.r1 = load_chunk32<Fmt>(ex.down_w, ex.down_s, rn_idx + 8, K, c, pol);
        load_x32(nxt_fr.x, xrow_for(u_nxt), c);
      }
      if (u < U) {
        mma_frag32<Fmt>(cur_fr, d, oq3_lut, s_vq2);
      }
    } else if (u < U) {
      const int e = uexp[u];
      const std::int64_t r0_idx = static_cast<std::int64_t>(e) * R + tile * kTile + g;
      const std::int64_t r1_idx = r0_idx + 8;
      const __nv_bfloat16* xr = xrow_for(u);
      for (int blk = j_warp; blk < n_chunks; blk += kDownGroups) {
        const int c = 4 * blk + t;
        TcFrag<Fmt> fr;
        fr.r0 = load_chunk32<Fmt>(ex.down_w, ex.down_s, r0_idx, K, c, pol);
        fr.r1 = load_chunk32<Fmt>(ex.down_w, ex.down_s, r1_idx, K, c, pol);
        load_x32(fr.x, xr, c);
        mma_frag32<Fmt>(fr, d, oq3_lut, s_vq2);
      }
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) part[st][warp][v][lane] = d[v];
    __syncthreads();

    if (u < U) {
      float sum = 0.f;
#pragma unroll
      for (int grp = 0; grp < kDownGroups; ++grp) {
        sum += part[st][p * kDownGroups + grp][j_warp][lane];
      }
      if constexpr (Fmt != MoeFormat::BF16) {
        sum *= ex.down_s2[uexp[u]];
      }
      const int n = 2 * t + (j_warp & 1);
      const int ch = g + ((j_warp >> 1) << 3);
      if (n < T) {
        std::uint32_t km = static_cast<std::uint32_t>(umask[u] >> (n * top_k)) & tk_mask;
        while (km) {
          const int k = __ffs(km) - 1;
          km &= km - 1;
          ybuf[n][k][ch] = sum;
        }
      }
    }
    stage ^= 1;
  }
  __syncthreads();

  if (threadIdx.x < kTile * T) {
    const int r = threadIdx.x & (kTile - 1);
    const int n = threadIdx.x / kTile;
    const int ch = tile * kTile + r;
    float acc = 0.f;
    for (int k = 0; k < top_k; ++k) {
      acc = fmaf(swts[n * top_k + k], ybuf[n][k][r], acc);
    }
    if (shared_out != nullptr && shared_gate_l != nullptr) {
      const float sg = sigmoid_f(shared_gate_l[static_cast<std::int64_t>(n) * shared_gate_stride]);
      acc = fmaf(sg, __bfloat162float(shared_out[static_cast<std::int64_t>(n) * R + ch]), acc);
    }
    out[static_cast<std::int64_t>(n) * R + ch] = acc;
  }
}

// ============================================================================
// 4. Generic Scalar SIMT Fallback for Exotic Small/Unaligned Shapes (e.g. I=64)
// ============================================================================

constexpr int kMoeWarps = 8;

__device__ __forceinline__ float dot_nvfp4_group16(uint2 packed, float gs, const __nv_bfloat16* xg) {
  const uint4* xp = reinterpret_cast<const uint4*>(xg);
  const uint4 x0 = xp[0], x1 = xp[1];
  const float2 a0 = bf16x2_to_float2(x0.x), a1 = bf16x2_to_float2(x0.y);
  const float2 a2 = bf16x2_to_float2(x0.z), a3 = bf16x2_to_float2(x0.w);
  const float2 b0 = bf16x2_to_float2(x1.x), b1 = bf16x2_to_float2(x1.y);
  const float2 b2 = bf16x2_to_float2(x1.z), b3 = bf16x2_to_float2(x1.w);
  const float2 w0 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>(packed.x & 0xFFu));
  const float2 w1 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((packed.x >> 8) & 0xFFu));
  const float2 w2 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((packed.x >> 16) & 0xFFu));
  const float2 w3 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((packed.x >> 24) & 0xFFu));
  const float2 w4 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>(packed.y & 0xFFu));
  const float2 w5 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((packed.y >> 8) & 0xFFu));
  const float2 w6 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((packed.y >> 16) & 0xFFu));
  const float2 w7 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((packed.y >> 24) & 0xFFu));
  float dot = 0.f;
  dot = fmaf(w0.x, a0.x, dot); dot = fmaf(w0.y, a0.y, dot);
  dot = fmaf(w1.x, a1.x, dot); dot = fmaf(w1.y, a1.y, dot);
  dot = fmaf(w2.x, a2.x, dot); dot = fmaf(w2.y, a2.y, dot);
  dot = fmaf(w3.x, a3.x, dot); dot = fmaf(w3.y, a3.y, dot);
  dot = fmaf(w4.x, b0.x, dot); dot = fmaf(w4.y, b0.y, dot);
  dot = fmaf(w5.x, b1.x, dot); dot = fmaf(w5.y, b1.y, dot);
  dot = fmaf(w6.x, b2.x, dot); dot = fmaf(w6.y, b2.y, dot);
  dot = fmaf(w7.x, b3.x, dot); dot = fmaf(w7.y, b3.y, dot);
  return dot * gs;
}

template <MoeFormat Fmt>
__device__ __forceinline__ float dot_dispatch_fallback(const __nv_bfloat16* x, const void* w_base,
                                                       const void* s_base, const float* s2_base,
                                                       std::int64_t row_idx, int e, int K,
                                                       int lane) {
  const std::uint64_t pol = l2_evict_first_policy();
  const int n_groups = K >> 4;
  float acc = 0.f;
  if constexpr (Fmt == MoeFormat::NVFP4_G16) {
    const auto* w_row = static_cast<const std::uint8_t*>(w_base) + row_idx * (K >> 1);
    const auto* s_row = static_cast<const std::uint8_t*>(s_base) + row_idx * n_groups;
    const float s2 = s2_base[e];
    for (int g = lane; g < n_groups; g += 32) {
      acc += dot_nvfp4_group16(ldg_stream_u2(reinterpret_cast<const uint2*>(w_row) + g, pol),
                               fp8_e4m3_to_float(s_row[g]) * s2, x + g * 16);
    }
  } else if constexpr (Fmt == MoeFormat::VQ2) {
    const auto* w_row = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::uint8_t*>(w_base) + row_idx * (K >> 2));
    const auto* s_row = static_cast<const std::uint8_t*>(s_base) + row_idx * n_groups;
    const float s2 = s2_base[e];
    for (int g = lane; g < n_groups; g += 32) {
      const std::uint32_t idx4 = ldg_stream_u32(w_row + g, pol);
      const float gs = fp8_e4m3_to_float(s_row[g]) * s2;
      const uint4* xp = reinterpret_cast<const uint4*>(x + g * 16);
      const uint4 x0 = xp[0], x1 = xp[1];
      const float2 a0 = bf16x2_to_float2(x0.x), a1 = bf16x2_to_float2(x0.y);
      const float2 a2 = bf16x2_to_float2(x0.z), a3 = bf16x2_to_float2(x0.w);
      const float2 b0 = bf16x2_to_float2(x1.x), b1 = bf16x2_to_float2(x1.y);
      const float2 b2 = bf16x2_to_float2(x1.z), b3 = bf16x2_to_float2(x1.w);
      const float4 c0 = kVQ2_cb[idx4 & 0xFFu], c1 = kVQ2_cb[(idx4 >> 8) & 0xFFu];
      const float4 c2 = kVQ2_cb[(idx4 >> 16) & 0xFFu], c3 = kVQ2_cb[(idx4 >> 24) & 0xFFu];
      float dot = 0.f;
      dot = fmaf(c0.x, a0.x, dot); dot = fmaf(c0.y, a0.y, dot);
      dot = fmaf(c0.z, a1.x, dot); dot = fmaf(c0.w, a1.y, dot);
      dot = fmaf(c1.x, a2.x, dot); dot = fmaf(c1.y, a2.y, dot);
      dot = fmaf(c1.z, a3.x, dot); dot = fmaf(c1.w, a3.y, dot);
      dot = fmaf(c2.x, b0.x, dot); dot = fmaf(c2.y, b0.y, dot);
      dot = fmaf(c2.z, b1.x, dot); dot = fmaf(c2.w, b1.y, dot);
      dot = fmaf(c3.x, b2.x, dot); dot = fmaf(c3.y, b2.y, dot);
      dot = fmaf(c3.z, b3.x, dot); dot = fmaf(c3.w, b3.y, dot);
      acc += dot * gs;
    }
  } else if constexpr (Fmt == MoeFormat::OQ3) {
    const auto* w16 = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(w_base) + row_idx * ((K * 3) >> 3));
    const auto* s_row = static_cast<const std::uint8_t*>(s_base) + row_idx * n_groups;
    const float s2 = s2_base[e];
    for (int g = lane; g < n_groups; g += 32) {
      const std::uint64_t bits = static_cast<std::uint64_t>(ldg_stream_u16(w16 + g * 3 + 0, pol)) |
                                 (static_cast<std::uint64_t>(ldg_stream_u16(w16 + g * 3 + 1, pol)) << 16) |
                                 (static_cast<std::uint64_t>(ldg_stream_u16(w16 + g * 3 + 2, pol)) << 32);
      const float gs = fp8_e4m3_to_float(s_row[g]) * s2;
      const uint4* xp = reinterpret_cast<const uint4*>(x + g * 16);
      const float2 xs[8] = {
          bf16x2_to_float2(xp[0].x), bf16x2_to_float2(xp[0].y), bf16x2_to_float2(xp[0].z), bf16x2_to_float2(xp[0].w),
          bf16x2_to_float2(xp[1].x), bf16x2_to_float2(xp[1].y), bf16x2_to_float2(xp[1].z), bf16x2_to_float2(xp[1].w)};
      float dot = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = fmaf(kOQ3_cb[(bits >> (6 * i)) & 7u], xs[i].x, dot);
        dot = fmaf(kOQ3_cb[(bits >> (6 * i + 3)) & 7u], xs[i].y, dot);
      }
      acc += dot * gs;
    }
  } else {
    const auto* wv = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w_base) + row_idx * K);
    const auto* xv = reinterpret_cast<const uint4*>(x);
    for (int i = lane; i < (K >> 3); i += 32) {
      const uint4 wp = ldg_stream_u4(wv + i, pol);
      const uint4 xp = xv[i];
      const float2 w0 = bf16x2_to_float2(wp.x), x0 = bf16x2_to_float2(xp.x);
      const float2 w1 = bf16x2_to_float2(wp.y), x1 = bf16x2_to_float2(xp.y);
      const float2 w2 = bf16x2_to_float2(wp.z), x2 = bf16x2_to_float2(xp.z);
      const float2 w3 = bf16x2_to_float2(wp.w), x3 = bf16x2_to_float2(xp.w);
      acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
      acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
      acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
      acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
  }
  return warp_sum(acc);
}

template <MoeFormat Fmt>
__global__ void __launch_bounds__(kMoeWarps * 32)
    moe_up_swiglu_fallback_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::int32_t* __restrict__ idx, MoeExpertsView ex, int T,
                                  int top_k, __nv_bfloat16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kMoeWarps + warp;
  const int tk = blockIdx.y;
  if (row >= ex.inter) return;
  const int t = tk / top_k;
  const int k = tk - t * top_k;
  const __nv_bfloat16* xt = x + static_cast<std::int64_t>(t) * ex.hidden;
  const int e = idx[static_cast<std::int64_t>(t) * top_k + k];
  const std::int64_t row_idx = static_cast<std::int64_t>(e) * ex.inter + row;
  const float gv = dot_dispatch_fallback<Fmt>(xt, ex.gate_w, ex.gate_s, ex.gate_s2, row_idx, e, ex.hidden, lane);
  const float uv = dot_dispatch_fallback<Fmt>(xt, ex.up_w, ex.up_s, ex.up_s2, row_idx, e, ex.hidden, lane);
  if (lane == 0) {
    out[static_cast<std::int64_t>(tk) * ex.inter + row] =
        __float2bfloat16_rn(silu_f(round_bf16_f(gv)) * round_bf16_f(uv));
  }
}

template <MoeFormat Fmt>
__global__ void __launch_bounds__(kMoeWarps * 32)
    moe_down_combine_fallback_kernel(const __nv_bfloat16* __restrict__ act,
                                     const std::int32_t* __restrict__ idx,
                                     const float* __restrict__ wts, MoeExpertsView ex, int T,
                                     int top_k, float* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kMoeWarps + warp;
  const int t = blockIdx.y;
  if (row >= ex.hidden || t >= T) return;
  float total = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const int e = idx[static_cast<std::int64_t>(t) * top_k + k];
    const float wt = wts[static_cast<std::int64_t>(t) * top_k + k];
    const __nv_bfloat16* ak = act + (static_cast<std::int64_t>(t) * top_k + k) * ex.inter;
    const std::int64_t row_idx = static_cast<std::int64_t>(e) * ex.hidden + row;
    const float dv = dot_dispatch_fallback<Fmt>(ak, ex.down_w, ex.down_s, ex.down_s2, row_idx, e, ex.inter, lane);
    if (lane == 0) total = fmaf(wt, round_bf16_f(dv), total);
  }
  if (lane == 0) out[static_cast<std::int64_t>(t) * ex.hidden + row] = total;
}

__global__ void moe_dedup_build_kernel(const std::int32_t* __restrict__ idx, int T, int top_k,
                                       std::int32_t* __restrict__ num_unique,
                                       std::int32_t* __restrict__ unique_expert,
                                       std::uint8_t* __restrict__ token_mask,
                                       std::uint8_t* __restrict__ slot_for_tok) {
  if (threadIdx.x != 0) return;
  int nu = 0;
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < top_k; ++k) {
      const int e = idx[t * top_k + k];
      int found = -1;
      for (int u = 0; u < nu; ++u) {
        if (unique_expert[u] == e) {
          found = u;
          break;
        }
      }
      if (found < 0) {
        found = nu++;
        unique_expert[found] = e;
        token_mask[found] = 0u;
      }
      token_mask[found] |= static_cast<std::uint8_t>(1u << t);
      slot_for_tok[found * 8 + t] = static_cast<std::uint8_t>(k);
    }
  }
  *num_unique = nu;
}

// ============================================================================
// 5. Zero-Sync Single-Launch Grouped Tensor-Core MoE Prefill (All 4 Formats!)
// ============================================================================

struct PrefillPlanWs {
  std::int32_t* counts;
  std::int32_t* tiles_n;
  int4* tiles;
  std::int32_t* pair_token;
  std::int32_t* pair_dst;
};

__global__ void moe_prefill_count_kernel(const std::int32_t* __restrict__ idx, int pairs,
                                         std::int32_t* __restrict__ counts) {
  const int p = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < pairs) atomicAdd(&counts[idx[p]], 1);
}

// Parallel 8-warp exclusive prefix sum over E <= 1024 experts + tile emit + optional scatter!
template <bool ScatterHere>
__global__ void __launch_bounds__(256)
    moe_prefill_plan_kernel(const std::int32_t* __restrict__ idx, int pairs, int E, int top_k,
                            int TR, PrefillPlanWs ws) {
  __shared__ int warp_c[8], warp_t[8], offs[1024], cursor[1024];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int running_c = 0;
  int running_t = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tid;
    const int c = (e < E) ? ws.counts[e] : 0;
    const int t = (c + TR - 1) / TR;
    int ci = c, ti = t;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, ci, d);
      const int nt = __shfl_up_sync(0xffffffffu, ti, d);
      if (lane >= d) {
        ci += nc;
        ti += nt;
      }
    }
    if (lane == 31) {
      warp_c[warp] = ci;
      warp_t[warp] = ti;
    }
    __syncthreads();

    int c_base = running_c, t_base = running_t;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < warp) {
        c_base += warp_c[j];
        t_base += warp_t[j];
      }
    }
    const int my_off = c_base + ci - c;
    const int my_tile0 = t_base + ti - t;
    if (e < E) {
      if constexpr (ScatterHere) {
        offs[e] = my_off;
        cursor[e] = 0;
      } else {
        ws.counts[e] = my_off;
      }
      for (int i = 0; i * TR < c; ++i) {
        ws.tiles[my_tile0 + i] = make_int4(e, my_off + i * TR, min(TR, c - i * TR), 0);
      }
    }
    int pass_c = 0, pass_t = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pass_c += warp_c[j];
      pass_t += warp_t[j];
    }
    running_c += pass_c;
    running_t += pass_t;
    __syncthreads();
  }
  if (tid == 0) *ws.tiles_n = running_t;

  if constexpr (ScatterHere) {
    __syncthreads();
    for (int p = tid; p < pairs; p += 256) {
      const int e = idx[p];
      const int pos = offs[e] + atomicAdd(&cursor[e], 1);
      ws.pair_token[pos] = p / top_k;
      ws.pair_dst[pos] = p;
    }
  }
}

__global__ void __launch_bounds__(256, 4)
    moe_prefill_scatter_kernel(const std::int32_t* __restrict__ idx, int pairs, int E, int top_k,
                               PrefillPlanWs ws) {
  __shared__ int local_cnt[256], local_off[256];
  const int tid = static_cast<int>(threadIdx.x);
  const int chunk = (pairs + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
  const int p_begin = static_cast<int>(blockIdx.x) * chunk;
  const int p_end = min(pairs, p_begin + chunk);

  if (E <= 256) {
    local_cnt[tid] = 0;
    __syncthreads();
    for (int p = p_begin + tid; p < p_end; p += 256) atomicAdd(&local_cnt[idx[p]], 1);
    __syncthreads();
    const int c = (tid < E) ? local_cnt[tid] : 0;
    local_off[tid] = (c > 0) ? atomicAdd(&ws.counts[tid], c) : 0;
    local_cnt[tid] = 0;
    __syncthreads();
    for (int p = p_begin + tid; p < p_end; p += 256) {
      const int e = idx[p];
      const int pos = local_off[e] + atomicAdd(&local_cnt[e], 1);
      ws.pair_token[pos] = p / top_k;
      ws.pair_dst[pos] = p;
    }
  } else {
    for (int p = p_begin + tid; p < p_end; p += 256) {
      const int e = idx[p];
      const int pos = atomicAdd(&ws.counts[e], 1);
      ws.pair_token[pos] = p / top_k;
      ws.pair_dst[pos] = p;
    }
  }
}

// Swizzled [TM, BK=64] BF16 SMEM addressing (zero bank conflicts for cp.async & ldmatrix_x4).
__device__ __forceinline__ int swz64(int row, int chunk8) {
  return row * 64 + ((chunk8 ^ (row & 7)) << 3);
}

// Loads 1 m16n8k16 B-operand (2 bf16x2 = 4 elements at k_base + {2t, 2t+1, 2t+8, 2t+9}) for weight
// row `row_idx` in group-16 `g16` (k_base = g16 * 16), scaled by group-16 E4M3 scale (s2 hoisted!).
template <MoeFormat Fmt>
__device__ __forceinline__ void load_w_mma_b(const void* w_base, const void* s_base,
                                             std::int64_t row_idx, int K, int g16, int t,
                                             std::uint64_t pol, const Oq3LutRegs& oq3_lut,
                                             const uint2* __restrict__ s_vq2, unsigned& b0,
                                             unsigned& b1) {
  if constexpr (Fmt == MoeFormat::NVFP4_G16) {
    const auto* w = static_cast<const std::uint8_t*>(w_base) + row_idx * (K >> 1) + g16 * 8;
    const auto* s = static_cast<const std::uint8_t*>(s_base) + row_idx * (K >> 4) + g16;
    const __nv_bfloat162 sc = __float2bfloat162_rn(fp8_e4m3_to_float(*s));
    const uint2 wd = ldg_stream_u2(w, pol);
    const std::uint32_t two_bytes =
        ((wd.x >> (8 * t)) & 0xFFu) | (((wd.y >> (8 * t)) & 0xFFu) << 8);
    std::uint32_t r0, r1;
    bf16x2_from_e2m1x2_pair_sw(two_bytes, r0, r1);
    const __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r0), sc);
    const __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r1), sc);
    b0 = *reinterpret_cast<const std::uint32_t*>(&s0);
    b1 = *reinterpret_cast<const std::uint32_t*>(&s1);
  } else if constexpr (Fmt == MoeFormat::OQ3) {
    const auto* w16 = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(w_base) + row_idx * ((K * 3) >> 3)) + g16 * 3;
    const auto* s = static_cast<const std::uint8_t*>(s_base) + row_idx * (K >> 4) + g16;
    const __nv_bfloat162 sc = __float2bfloat162_rn(fp8_e4m3_to_float(*s));
    const std::uint64_t bits = static_cast<std::uint64_t>(ldg_stream_u16(w16 + 0, pol)) |
                               (static_cast<std::uint64_t>(ldg_stream_u16(w16 + 1, pol)) << 16) |
                               (static_cast<std::uint64_t>(ldg_stream_u16(w16 + 2, pol)) << 32);
    const int sh_lo = 6 * t;
    const int sh_hi = 24 + 6 * t;
    const std::uint32_t codes12 = static_cast<std::uint32_t>(((bits >> sh_lo) & 0x3Fu) |
                                                             (((bits >> sh_hi) & 0x3Fu) << 6));
    oq3_decode4_bf16x2(codes12, oq3_lut, sc, b0, b1);
  } else if constexpr (Fmt == MoeFormat::VQ2) {
    const auto* w = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::uint8_t*>(w_base) + row_idx * (K >> 2)) + g16;
    const auto* s = static_cast<const std::uint8_t*>(s_base) + row_idx * (K >> 4) + g16;
    const __nv_bfloat162 sc = __float2bfloat162_rn(fp8_e4m3_to_float(*s));
    const std::uint32_t idx4 = ldg_stream_u32(w, pol);
    const uint2 clo = s_vq2[(idx4 >> (8 * (t >> 1))) & 0xFFu];
    const uint2 chi = s_vq2[(idx4 >> (8 * (2 + (t >> 1)))) & 0xFFu];
    const std::uint32_t r0 = ((t & 1) == 0) ? clo.x : clo.y;
    const std::uint32_t r1 = ((t & 1) == 0) ? chi.x : chi.y;
    const __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r0), sc);
    const __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r1), sc);
    b0 = *reinterpret_cast<const std::uint32_t*>(&s0);
    b1 = *reinterpret_cast<const std::uint32_t*>(&s1);
  } else {
    const auto* w = static_cast<const __nv_bfloat16*>(w_base) + row_idx * K + g16 * 16;
    b0 = load_vec<std::uint32_t>(w + 2 * t);
    b1 = load_vec<std::uint32_t>(w + 2 * t + 8);
  }
}

// Single-launch grouped Gate + Up + fused SwiGLU Tensor-Core kernel (64 output channels per CTA).
// 8 warps = 256 threads; each warp owns 8 channels of BOTH gate and up -> zero SwiGLU SMEM!
template <MoeFormat Fmt, int TM>
__global__ void __launch_bounds__(256, TM <= 16 ? 4 : 2)
    moe_grouped_up_mma_kernel(const __nv_bfloat16* __restrict__ x, MoeExpertsView ex,
                              PrefillPlanWs ws, __nv_bfloat16* __restrict__ act_sorted) {
  constexpr int BK = 64;
  constexpr int kStages = 2;
  constexpr int MT = TM / 16;
  __shared__ __align__(128) __nv_bfloat16 a_smem[kStages][TM * BK];
  __shared__ uint2 s_vq2[(Fmt == MoeFormat::VQ2) ? 256 : 1];

  const int ntiles_n = (ex.inter + 63) / 64;
  const int tile_idx = static_cast<int>(blockIdx.x) / ntiles_n;
  if (tile_idx >= *ws.tiles_n) return;
  if constexpr (Fmt == MoeFormat::VQ2) {
    s_vq2[threadIdx.x] = kVQ2_cb_bf16[threadIdx.x];
  }
  const Oq3LutRegs oq3_lut = (Fmt == MoeFormat::OQ3) ? load_oq3_lut_regs() : Oq3LutRegs{};
  const int n0 = (static_cast<int>(blockIdx.x) - tile_idx * ntiles_n) * 64;

  const int4 tile = ws.tiles[tile_idx];
  const int e = tile.x;
  const int pb = tile.y;
  const int n = tile.z;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int H = ex.hidden;
  const int I = ex.inter;
  const int out_row = n0 + warp * 8 + g;
  const bool row_valid = (out_row < I);
  const std::int64_t w_row_idx = static_cast<std::int64_t>(e) * I + (row_valid ? out_row : 0);

  constexpr int kLoadA = (TM + 31) / 32;
  const __nv_bfloat16* arow[kLoadA];
#pragma unroll
  for (int i = 0; i < kLoadA; ++i) {
    const int r = (tid >> 3) + 32 * i;
    const int rr = (r < n) ? r : 0;
    arow[i] = x + static_cast<std::int64_t>(ws.pair_token[pb + rr]) * H;
  }

  auto load_a = [&](int ks) {
    __nv_bfloat16* dst = a_smem[ks & 1];
#pragma unroll
    for (int i = 0; i < kLoadA; ++i) {
      const int r = (tid >> 3) + 32 * i;
      const int c8 = tid & 7;
      if (r < TM) {
        cp_async16_z<CpCache::cg>(dst + swz64(r, c8), arow[i] + ks * BK + c8 * 8,
                                  (r < n) ? 16 : 0);
      }
    }
    cp_commit();
  };

  const int KS = H / BK;
  const std::uint64_t pol = l2_evict_first_policy();
  load_a(0);

  float acc_g[MT][4] = {};
  float acc_u[MT][4] = {};

#pragma unroll 1
  for (int ks = 0; ks < KS; ++ks) {
    if (ks + 1 < KS) load_a(ks + 1);
    if (ks + 1 < KS) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    const __nv_bfloat16* A = a_smem[ks & 1];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      unsigned a_frag[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    smem_addr(A + swz64(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
      }
      unsigned bg0, bg1, bu0, bu1;
      load_w_mma_b<Fmt>(ex.gate_w, ex.gate_s, w_row_idx, H, ks * 4 + kk, t, pol, oq3_lut, s_vq2,
                        bg0, bg1);
      load_w_mma_b<Fmt>(ex.up_w, ex.up_s, w_row_idx, H, ks * 4 + kk, t, pol, oq3_lut, s_vq2,
                        bu0, bu1);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma_bf16(acc_g[mt][0], acc_g[mt][1], acc_g[mt][2], acc_g[mt][3], a_frag[mt][0],
                 a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], bg0, bg1);
        mma_bf16(acc_u[mt][0], acc_u[mt][1], acc_u[mt][2], acc_u[mt][3], a_frag[mt][0],
                 a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], bu0, bu1);
      }
    }
    __syncthreads();
  }

  const float gf = (Fmt == MoeFormat::BF16) ? 1.0f : __ldg(ex.gate_s2 + e);
  const float uf = (Fmt == MoeFormat::BF16) ? 1.0f : __ldg(ex.up_s2 + e);
  const int col0 = n0 + warp * 8 + 2 * t;
  if (col0 >= I) return;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = mt * 16 + g;
    const int r1 = r0 + 8;
    if (r0 < n) {
      const float v0 = silu_f(acc_g[mt][0] * gf) * (acc_u[mt][0] * uf);
      const float v1 = silu_f(acc_g[mt][1] * gf) * (acc_u[mt][1] * uf);
      store_vec(act_sorted + static_cast<std::int64_t>(pb + r0) * I + col0, pack_bf16x2(v0, v1));
    }
    if (r1 < n) {
      const float v0 = silu_f(acc_g[mt][2] * gf) * (acc_u[mt][2] * uf);
      const float v1 = silu_f(acc_g[mt][3] * gf) * (acc_u[mt][3] * uf);
      store_vec(act_sorted + static_cast<std::int64_t>(pb + r1) * I + col0, pack_bf16x2(v0, v1));
    }
  }
}

// Single-launch grouped Down Tensor-Core kernel (128 hidden channels per CTA, scatters to pair_dst).
template <MoeFormat Fmt, int TM>
__global__ void __launch_bounds__(256, TM <= 16 ? 4 : 2)
    moe_grouped_down_mma_kernel(const __nv_bfloat16* __restrict__ act_sorted, MoeExpertsView ex,
                                PrefillPlanWs ws, __nv_bfloat16* __restrict__ y_unsorted) {
  constexpr int BK = 64;
  constexpr int kStages = 2;
  constexpr int MT = TM / 16;
  __shared__ __align__(128) __nv_bfloat16 a_smem[kStages][TM * BK];
  __shared__ uint2 s_vq2[(Fmt == MoeFormat::VQ2) ? 256 : 1];

  const int ntiles_n = (ex.hidden + 127) / 128;
  const int tile_idx = static_cast<int>(blockIdx.x) / ntiles_n;
  if (tile_idx >= *ws.tiles_n) return;
  if constexpr (Fmt == MoeFormat::VQ2) {
    s_vq2[threadIdx.x] = kVQ2_cb_bf16[threadIdx.x];
  }
  const Oq3LutRegs oq3_lut = (Fmt == MoeFormat::OQ3) ? load_oq3_lut_regs() : Oq3LutRegs{};
  const int n0 = (static_cast<int>(blockIdx.x) - tile_idx * ntiles_n) * 128;

  const int4 tile = ws.tiles[tile_idx];
  const int e = tile.x;
  const int pb = tile.y;
  const int n = tile.z;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int H = ex.hidden;
  const int I = ex.inter;

  const int out_r0 = n0 + warp * 16 + g;
  const int out_r1 = out_r0 + 8;
  const std::int64_t w_idx0 = static_cast<std::int64_t>(e) * H + (out_r0 < H ? out_r0 : 0);
  const std::int64_t w_idx1 = static_cast<std::int64_t>(e) * H + (out_r1 < H ? out_r1 : 0);

  constexpr int kLoadA = (TM + 31) / 32;
  auto load_a = [&](int ks) {
    __nv_bfloat16* dst = a_smem[ks & 1];
#pragma unroll
    for (int i = 0; i < kLoadA; ++i) {
      const int r = (tid >> 3) + 32 * i;
      const int c8 = tid & 7;
      if (r < TM) {
        const int rr = (r < n) ? r : 0;
        cp_async16_z<CpCache::cg>(dst + swz64(r, c8),
                                  act_sorted + static_cast<std::int64_t>(pb + rr) * I + ks * BK + c8 * 8,
                                  (r < n) ? 16 : 0);
      }
    }
    cp_commit();
  };

  const int KS = I / BK;
  const std::uint64_t pol = l2_evict_first_policy();
  load_a(0);

  float acc[MT][2][4] = {};

#pragma unroll 1
  for (int ks = 0; ks < KS; ++ks) {
    if (ks + 1 < KS) load_a(ks + 1);
    if (ks + 1 < KS) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    const __nv_bfloat16* A = a_smem[ks & 1];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      unsigned a_frag[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    smem_addr(A + swz64(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
      }
      unsigned b00, b01, b10, b11;
      load_w_mma_b<Fmt>(ex.down_w, ex.down_s, w_idx0, I, ks * 4 + kk, t, pol, oq3_lut, s_vq2,
                        b00, b01);
      load_w_mma_b<Fmt>(ex.down_w, ex.down_s, w_idx1, I, ks * 4 + kk, t, pol, oq3_lut, s_vq2,
                        b10, b11);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a_frag[mt][0],
                 a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b00, b01);
        mma_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a_frag[mt][0],
                 a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b10, b11);
      }
    }
    __syncthreads();
  }

  const float df = (Fmt == MoeFormat::BF16) ? 1.0f : __ldg(ex.down_s2 + e);
  const int col_base = n0 + warp * 16 + 2 * t;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = mt * 16 + g;
    const int r1 = r0 + 8;
    if (r0 < n) {
      const int dst = ws.pair_dst[pb + r0];
      if (col_base < H) {
        store_vec(y_unsorted + static_cast<std::int64_t>(dst) * H + col_base,
                  pack_bf16x2(acc[mt][0][0] * df, acc[mt][0][1] * df));
      }
      if (col_base + 8 < H) {
        store_vec(y_unsorted + static_cast<std::int64_t>(dst) * H + col_base + 8,
                  pack_bf16x2(acc[mt][1][0] * df, acc[mt][1][1] * df));
      }
    }
    if (r1 < n) {
      const int dst = ws.pair_dst[pb + r1];
      if (col_base < H) {
        store_vec(y_unsorted + static_cast<std::int64_t>(dst) * H + col_base,
                  pack_bf16x2(acc[mt][0][2] * df, acc[mt][0][3] * df));
      }
      if (col_base + 8 < H) {
        store_vec(y_unsorted + static_cast<std::int64_t>(dst) * H + col_base + 8,
                  pack_bf16x2(acc[mt][1][2] * df, acc[mt][1][3] * df));
      }
    }
  }
}

__global__ void moe_prefill_combine_kernel(const __nv_bfloat16* __restrict__ y_unsorted,
                                           const float* __restrict__ wts, int T, int top_k, int H,
                                           float* __restrict__ out) {
  const int d2 = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
  const int t = static_cast<int>(blockIdx.y);
  if (d2 >= H || t >= T) return;
  const float* wrow = wts + static_cast<std::int64_t>(t) * top_k;
  float tot0 = 0.f, tot1 = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const float w = wrow[k];
    const float2 yv = bf16x2_to_float2(load_vec<std::uint32_t>(
        y_unsorted + (static_cast<std::int64_t>(t) * top_k + k) * H + d2));
    tot0 = fmaf(w, yv.x, tot0);
    tot1 = fmaf(w, yv.y, tot1);
  }
  store_vec(out + static_cast<std::int64_t>(t) * H + d2, make_float2(tot0, tot1));
}

inline std::size_t align256(std::size_t x) noexcept { return (x + 255ull) & ~255ull; }

template <MoeFormat Fmt>
void launch_prefill_tc_fmt(const __nv_bfloat16* x, const std::int32_t* idx, const float* wts,
                           const MoeExpertsView& ex, int T, int top_k, float* out,
                           PrefillPlanWs& pws, __nv_bfloat16* act_sorted,
                           __nv_bfloat16* y_unsorted, int TR, cudaStream_t stream) {
  const int E = ex.num_experts;
  const int pairs = T * top_k;
  const int max_tiles = std::min(E, pairs) + pairs / TR;

  QWUNNER_CUDA_CHECK(cudaMemsetAsync(pws.counts, 0, static_cast<std::size_t>(E) * 4, stream));
  moe_prefill_count_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(idx, pairs, pws.counts);
  if (T <= 256 && E <= 1024) {
    moe_prefill_plan_kernel<true><<<1, 256, 0, stream>>>(idx, pairs, E, top_k, TR, pws);
  } else {
    moe_prefill_plan_kernel<false><<<1, 256, 0, stream>>>(idx, pairs, E, top_k, TR, pws);
    const int sblocks = std::min(64, std::max(1, (pairs + 1023) / 1024));
    moe_prefill_scatter_kernel<<<sblocks, 256, 0, stream>>>(idx, pairs, E, top_k, pws);
  }

  const int up_grid = max_tiles * ((ex.inter + 63) / 64);
  const int dn_grid = max_tiles * ((ex.hidden + 127) / 128);
  if (TR == 16) {
    moe_grouped_up_mma_kernel<Fmt, 16><<<up_grid, 256, 0, stream>>>(x, ex, pws, act_sorted);
    moe_grouped_down_mma_kernel<Fmt, 16><<<dn_grid, 256, 0, stream>>>(act_sorted, ex, pws, y_unsorted);
  } else {
    moe_grouped_up_mma_kernel<Fmt, 32><<<up_grid, 256, 0, stream>>>(x, ex, pws, act_sorted);
    moe_grouped_down_mma_kernel<Fmt, 32><<<dn_grid, 256, 0, stream>>>(act_sorted, ex, pws, y_unsorted);
  }

  const dim3 cgrid(((ex.hidden / 2) + 255) / 256, static_cast<unsigned>(T));
  moe_prefill_combine_kernel<<<cgrid, 256, 0, stream>>>(y_unsorted, wts, T, top_k, ex.hidden, out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

// Legacy dequant+cuBLAS fallback ONLY if dimensions are not multiples of 64.
template <MoeFormat Fmt>
void launch_fallback_prefill(const __nv_bfloat16* x, const std::int32_t* idx, const float* wts,
                             const MoeExpertsView& ex, int T, int top_k, float* out,
                             __nv_bfloat16* act_tmp, cudaStream_t stream) {
  const dim3 ugrid((ex.inter + kMoeWarps - 1) / kMoeWarps, static_cast<unsigned>(T * top_k));
  moe_up_swiglu_fallback_kernel<Fmt><<<ugrid, kMoeWarps * 32, 0, stream>>>(x, idx, ex, T, top_k, act_tmp);
  const dim3 dgrid((ex.hidden + kMoeWarps - 1) / kMoeWarps, static_cast<unsigned>(T));
  moe_down_combine_fallback_kernel<Fmt><<<dgrid, kMoeWarps * 32, 0, stream>>>(act_tmp, idx, wts, ex, T, top_k, out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

static std::uint16_t host_f32_to_bf16_bits(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(float));
  const std::uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>((u + rb) >> 16);
}

void moe_set_vq2_codebook(const float* h_cb_256x4) {
  QWUNNER_CUDA_CHECK(cudaMemcpyToSymbol(kVQ2_cb, h_cb_256x4, 256 * sizeof(float4)));
  uint2 bf[256];
  for (int i = 0; i < 256; ++i) {
    const std::uint16_t b0 = host_f32_to_bf16_bits(h_cb_256x4[4 * i + 0]);
    const std::uint16_t b1 = host_f32_to_bf16_bits(h_cb_256x4[4 * i + 1]);
    const std::uint16_t b2 = host_f32_to_bf16_bits(h_cb_256x4[4 * i + 2]);
    const std::uint16_t b3 = host_f32_to_bf16_bits(h_cb_256x4[4 * i + 3]);
    bf[i] = make_uint2(static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16),
                       static_cast<std::uint32_t>(b2) | (static_cast<std::uint32_t>(b3) << 16));
  }
  QWUNNER_CUDA_CHECK(cudaMemcpyToSymbol(kVQ2_cb_bf16, bf, 256 * sizeof(uint2)));
}

void moe_set_oq3_codebook(const float* h_cb_8) {
  QWUNNER_CUDA_CHECK(cudaMemcpyToSymbol(kOQ3_cb, h_cb_8, 8 * sizeof(float)));
  std::uint16_t bf[8];
  for (int i = 0; i < 8; ++i) bf[i] = host_f32_to_bf16_bits(h_cb_8[i]);
  std::uint32_t prmt[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) {
    prmt[0] |= static_cast<std::uint32_t>(bf[i] & 0xFFu) << (8 * i);
    prmt[1] |= static_cast<std::uint32_t>(bf[i + 4] & 0xFFu) << (8 * i);
    prmt[2] |= static_cast<std::uint32_t>((bf[i] >> 8) & 0xFFu) << (8 * i);
    prmt[3] |= static_cast<std::uint32_t>((bf[i + 4] >> 8) & 0xFFu) << (8 * i);
  }
  QWUNNER_CUDA_CHECK(cudaMemcpyToSymbol(kOQ3_prmt, prmt, 4 * sizeof(std::uint32_t)));
}

void moe_route_softmax(const float* logits, std::int32_t logits_stride, std::int32_t T,
                       std::int32_t num_experts, std::int32_t top_k, bool norm_topk_prob,
                       std::int32_t* idx_out, float* wts_out, cudaStream_t stream) {
  if (T <= 0) return;
  if (num_experts > 1024) throw std::invalid_argument("moe_route_softmax: num_experts > 1024");
  if (norm_topk_prob && num_experts <= 256 && top_k <= 32) {
    constexpr int kWarpsPerBlock = 4;
    const unsigned blocks = static_cast<unsigned>((T + kWarpsPerBlock - 1) / kWarpsPerBlock);
    moe_route_topk_before_softmax_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        logits, logits_stride, T, num_experts, top_k, idx_out, wts_out);
  } else {
    moe_route_softmax_kernel<<<T, 256, 0, stream>>>(logits, logits_stride, T, num_experts, top_k,
                                                    norm_topk_prob, idx_out, wts_out);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void moe_up_swiglu(const __nv_bfloat16* x, const std::int32_t* idx, const MoeExpertsView& experts,
                   std::int32_t T, std::int32_t top_k, __nv_bfloat16* act_out,
                   cudaStream_t stream) {
  if (T <= 0) return;
  if (T <= 8 && top_k >= 1 && top_k <= 8 && (experts.hidden % 128) == 0 &&
      (experts.inter % 8) == 0) {
    const dim3 grid(static_cast<unsigned>(experts.inter / 8), static_cast<unsigned>(T * top_k));
    switch (experts.format) {
      case MoeFormat::NVFP4_G16:
        moe_up_tc_decode_kernel<MoeFormat::NVFP4_G16><<<grid, 128, 0, stream>>>(
            x, idx, experts, T, top_k, act_out);
        break;
      case MoeFormat::VQ2:
        moe_up_tc_decode_kernel<MoeFormat::VQ2><<<grid, 128, 0, stream>>>(
            x, idx, experts, T, top_k, act_out);
        break;
      case MoeFormat::OQ3:
        moe_up_tc_decode_kernel<MoeFormat::OQ3><<<grid, 128, 0, stream>>>(
            x, idx, experts, T, top_k, act_out);
        break;
      case MoeFormat::BF16:
        moe_up_tc_decode_kernel<MoeFormat::BF16><<<grid, 128, 0, stream>>>(
            x, idx, experts, T, top_k, act_out);
        break;
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const dim3 grid((experts.inter + kMoeWarps - 1) / kMoeWarps, static_cast<unsigned>(T * top_k));
  switch (experts.format) {
    case MoeFormat::NVFP4_G16:
      moe_up_swiglu_fallback_kernel<MoeFormat::NVFP4_G16><<<grid, kMoeWarps * 32, 0, stream>>>(
          x, idx, experts, T, top_k, act_out);
      break;
    case MoeFormat::VQ2:
      moe_up_swiglu_fallback_kernel<MoeFormat::VQ2><<<grid, kMoeWarps * 32, 0, stream>>>(
          x, idx, experts, T, top_k, act_out);
      break;
    case MoeFormat::OQ3:
      moe_up_swiglu_fallback_kernel<MoeFormat::OQ3><<<grid, kMoeWarps * 32, 0, stream>>>(
          x, idx, experts, T, top_k, act_out);
      break;
    case MoeFormat::BF16:
      moe_up_swiglu_fallback_kernel<MoeFormat::BF16><<<grid, kMoeWarps * 32, 0, stream>>>(
          x, idx, experts, T, top_k, act_out);
      break;
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void moe_down_combine(const __nv_bfloat16* act, const std::int32_t* idx, const float* wts,
                      const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                      float* out, cudaStream_t stream,
                      const __nv_bfloat16* shared_out,
                      const float* shared_gate_l,
                      std::int32_t shared_gate_stride) {
  if (T <= 0) return;
  if (T <= 8 && top_k >= 1 && top_k <= 8 && (experts.inter % 128) == 0 &&
      (experts.hidden % 16) == 0) {
    const dim3 grid(static_cast<unsigned>(experts.hidden / 16));
    auto launch_fmt = [&]<MoeFormat Fmt>() {
      auto launch_m = [&]<int MaxM>() {
        constexpr int kDownPar = 2;  // 8 warps = 256 threads: optimal SM occupancy on sm_89 & sm_120a
        moe_down_tc_combine_kernel<Fmt, MaxM, kDownPar><<<grid, 4 * kDownPar * 32, 0, stream>>>(
            act, idx, wts, experts, T, top_k, out, shared_out, shared_gate_l, shared_gate_stride);
      };
      if (T <= 4) launch_m.template operator()<4>();
      else if (T <= 6) launch_m.template operator()<6>();
      else if (T == 7) launch_m.template operator()<7>();
      else launch_m.template operator()<8>();
    };
    switch (experts.format) {
      case MoeFormat::NVFP4_G16: launch_fmt.template operator()<MoeFormat::NVFP4_G16>(); break;
      case MoeFormat::VQ2: launch_fmt.template operator()<MoeFormat::VQ2>(); break;
      case MoeFormat::OQ3: launch_fmt.template operator()<MoeFormat::OQ3>(); break;
      case MoeFormat::BF16: launch_fmt.template operator()<MoeFormat::BF16>(); break;
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const dim3 grid((experts.hidden + kMoeWarps - 1) / kMoeWarps, static_cast<unsigned>(T));
  switch (experts.format) {
    case MoeFormat::NVFP4_G16:
      moe_down_combine_fallback_kernel<MoeFormat::NVFP4_G16><<<grid, kMoeWarps * 32, 0, stream>>>(
          act, idx, wts, experts, T, top_k, out);
      break;
    case MoeFormat::VQ2:
      moe_down_combine_fallback_kernel<MoeFormat::VQ2><<<grid, kMoeWarps * 32, 0, stream>>>(
          act, idx, wts, experts, T, top_k, out);
      break;
    case MoeFormat::OQ3:
      moe_down_combine_fallback_kernel<MoeFormat::OQ3><<<grid, kMoeWarps * 32, 0, stream>>>(
          act, idx, wts, experts, T, top_k, out);
      break;
    case MoeFormat::BF16:
      moe_down_combine_fallback_kernel<MoeFormat::BF16><<<grid, kMoeWarps * 32, 0, stream>>>(
          act, idx, wts, experts, T, top_k, out);
      break;
  }
  if (shared_out != nullptr && shared_gate_l != nullptr) {
    // Fallback path: caller expects fused shared_expert_add if passed.
    // (Only reached for exotic unaligned shapes; standard Qwen4 always uses the TC path above.)
    extern void shared_expert_add(float*, const __nv_bfloat16*, const float*, std::int32_t,
                                  std::int32_t, std::int32_t, cudaStream_t);
    shared_expert_add(out, shared_out, shared_gate_l, shared_gate_stride, T, experts.hidden,
                      stream);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void moe_dedup_build(const std::int32_t* idx, std::int32_t T, std::int32_t top_k,
                     const MoeDedupView& dedup, cudaStream_t stream) {
  if (T <= 0 || T > 8) throw std::invalid_argument("moe_dedup_build: T must be in 1..8");
  moe_dedup_build_kernel<<<1, 32, 0, stream>>>(idx, T, top_k, dedup.num_unique, dedup.unique_expert,
                                               dedup.token_mask, dedup.slot_for_tok);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

__global__ void moe_dedup_reconstruct_idx_kernel(MoeDedupView dedup, int T, int top_k,
                                                 std::int32_t* __restrict__ idx_out) {
  if (threadIdx.x != 0) return;
  const int nu = *dedup.num_unique;
  for (int u = 0; u < nu; ++u) {
    const int e = dedup.unique_expert[u];
    unsigned int mask = dedup.token_mask[u];
    while (mask) {
      const int t = __ffs(mask) - 1;
      mask &= mask - 1u;
      if (t < T) {
        const int k = static_cast<int>(dedup.slot_for_tok[u * 8 + t]);
        if (k < top_k) idx_out[t * top_k + k] = e;
      }
    }
  }
}

void moe_up_swiglu_dedup(const __nv_bfloat16* x, const MoeDedupView& dedup,
                         const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                         __nv_bfloat16* act_out, cudaStream_t stream) {
  if (T <= 0) return;
  auto* idx_tmp = reinterpret_cast<std::int32_t*>(dedup.down_partials);
  moe_dedup_reconstruct_idx_kernel<<<1, 32, 0, stream>>>(dedup, T, top_k, idx_tmp);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
  moe_up_swiglu(x, idx_tmp, experts, T, top_k, act_out, stream);
}

void moe_down_combine_dedup(const __nv_bfloat16* act, const float* wts, const MoeDedupView& dedup,
                            const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                            float* out, cudaStream_t stream) {
  if (T <= 0) return;
  auto* idx_tmp = reinterpret_cast<std::int32_t*>(dedup.down_partials);
  moe_dedup_reconstruct_idx_kernel<<<1, 32, 0, stream>>>(dedup, T, top_k, idx_tmp);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
  moe_down_combine(act, idx_tmp, wts, experts, T, top_k, out, stream);
}

void moe_forward_prefill(const __nv_bfloat16* x, const std::int32_t* idx, const float* wts,
                         const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                         float* out, cublasHandle_t /*cublas*/, void* workspace,
                         std::size_t workspace_bytes, cudaStream_t stream) {
  if (T <= 0) return;
  const int E = experts.num_experts;
  const int H = experts.hidden;
  const int I = experts.inter;
  if (E > 1024) throw std::invalid_argument("moe_forward_prefill: num_experts > 1024");

  const bool tc_ok = ((H % 64) == 0) && ((I % 64) == 0) && ((H & 1) == 0);
  const int TR = (T <= 64) ? 16 : 32;

  // Partition transient workspace (`ws.dequant_ws`, typically 64 MiB) with ZERO host sync!
  const std::size_t hdr_counts = align256(static_cast<std::size_t>(E) * 4);
  const std::size_t hdr_tn = 256;
  const std::size_t per_tok_bytes =
      static_cast<std::size_t>(top_k) *
      (static_cast<std::size_t>(I) * 2 + static_cast<std::size_t>(H) * 2 + 16 + 16);
  const std::size_t fixed_hdr =
      hdr_counts + hdr_tn + align256(static_cast<std::size_t>(E) * sizeof(int4)) + 2048;

  const int max_tile_T = (workspace != nullptr && workspace_bytes > fixed_hdr)
                             ? static_cast<int>((workspace_bytes - fixed_hdr) / per_tok_bytes)
                             : 0;

  if (!tc_ok || max_tile_T < 8) {
    if (workspace == nullptr ||
        workspace_bytes < static_cast<std::size_t>(T) * top_k * I * sizeof(__nv_bfloat16)) {
      throw std::runtime_error("moe_forward_prefill: workspace too small");
    }
    auto* act_tmp = static_cast<__nv_bfloat16*>(workspace);
    switch (experts.format) {
      case MoeFormat::NVFP4_G16:
        launch_fallback_prefill<MoeFormat::NVFP4_G16>(x, idx, wts, experts, T, top_k, out, act_tmp, stream);
        break;
      case MoeFormat::VQ2:
        launch_fallback_prefill<MoeFormat::VQ2>(x, idx, wts, experts, T, top_k, out, act_tmp, stream);
        break;
      case MoeFormat::OQ3:
        launch_fallback_prefill<MoeFormat::OQ3>(x, idx, wts, experts, T, top_k, out, act_tmp, stream);
        break;
      case MoeFormat::BF16:
        launch_fallback_prefill<MoeFormat::BF16>(x, idx, wts, experts, T, top_k, out, act_tmp, stream);
        break;
    }
    return;
  }

  const int tile_cap = std::min<int>(T, max_tile_T);
  auto* base = static_cast<std::uint8_t*>(workspace);
  std::size_t off = 0;
  PrefillPlanWs pws{};
  pws.counts = reinterpret_cast<std::int32_t*>(base + off); off += hdr_counts;
  pws.tiles_n = reinterpret_cast<std::int32_t*>(base + off); off += hdr_tn;
  const std::size_t max_pairs = static_cast<std::size_t>(tile_cap) * top_k;
  const std::size_t max_tiles = static_cast<std::size_t>(E) + max_pairs / TR + 1;
  pws.tiles = reinterpret_cast<int4*>(base + off); off += align256(max_tiles * sizeof(int4));
  pws.pair_token = reinterpret_cast<std::int32_t*>(base + off); off += align256(max_pairs * 4);
  pws.pair_dst = reinterpret_cast<std::int32_t*>(base + off); off += align256(max_pairs * 4);
  auto* act_sorted = reinterpret_cast<__nv_bfloat16*>(base + off);
  off += align256(max_pairs * static_cast<std::size_t>(I) * 2);
  auto* y_unsorted = reinterpret_cast<__nv_bfloat16*>(base + off);

  for (int t0 = 0; t0 < T; t0 += tile_cap) {
    const int tile_T = std::min<int>(tile_cap, T - t0);
    const __nv_bfloat16* x_tile = x + static_cast<std::int64_t>(t0) * H;
    const std::int32_t* idx_tile = idx + static_cast<std::int64_t>(t0) * top_k;
    const float* wts_tile = wts + static_cast<std::int64_t>(t0) * top_k;
    float* out_tile = out + static_cast<std::int64_t>(t0) * H;
    switch (experts.format) {
      case MoeFormat::NVFP4_G16:
        launch_prefill_tc_fmt<MoeFormat::NVFP4_G16>(x_tile, idx_tile, wts_tile, experts, tile_T,
                                                    top_k, out_tile, pws, act_sorted, y_unsorted,
                                                    TR, stream);
        break;
      case MoeFormat::VQ2:
        launch_prefill_tc_fmt<MoeFormat::VQ2>(x_tile, idx_tile, wts_tile, experts, tile_T, top_k,
                                              out_tile, pws, act_sorted, y_unsorted, TR, stream);
        break;
      case MoeFormat::OQ3:
        launch_prefill_tc_fmt<MoeFormat::OQ3>(x_tile, idx_tile, wts_tile, experts, tile_T, top_k,
                                              out_tile, pws, act_sorted, y_unsorted, TR, stream);
        break;
      case MoeFormat::BF16:
        launch_prefill_tc_fmt<MoeFormat::BF16>(x_tile, idx_tile, wts_tile, experts, tile_T, top_k,
                                               out_tile, pws, act_sorted, y_unsorted, TR, stream);
        break;
    }
  }
}

}  // namespace qwunner::kernels
