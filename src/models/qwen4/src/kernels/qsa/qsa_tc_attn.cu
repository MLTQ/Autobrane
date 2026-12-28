// Tensor-Core QSA attention kernels adapted from satellitedown/qwengine (Apache-2.0)
// for Qwunner's dynamic QsaGeom & contiguous [cap, kv_heads, D] KV cache (BF16 / K8V8 / K8V4).
// - Wave-balanced split-K decode (T <= 16) + gate-preload merge (compact 19.2 KB K8V8 SMEM)
// - 2-query sorted-union sparse/dense pair prefill with native sm_89+ FP8 m16n8k32 QK^T
// - 4-query dense K8V8 prefill with native sm_89+ FP8 m16n8k32 QK^T & reverse CTA wave balance

#include "kernels/qsa/qsa_tc_attn.h"

#include "core/device.h"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace qwunner::kernels {
namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;  // 128
constexpr int kChunkKeys = 32;
constexpr int kD = 256;
constexpr int kStride = kD + 8;         // 264 halves (528 B: bank-conflict-free ldmatrix)
constexpr int kSStride = kChunkKeys + 4;  // 36 floats
constexpr int kPStride = kChunkKeys + 8;  // 40 halves
constexpr int kOStride = kD + 4;          // 260 floats
constexpr int kSplitTokenLimit = 16;
constexpr int kMaxSplits = 64;
constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;  // (1/sqrt(256)) * log2(e)

int current_device_sm_tc() {
  static std::array<std::atomic<int>, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  if (dev >= 0 && dev < 16) {
    const int v = cached[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return 0;
  }
  const int sm = maj * 10 + min;
  if (dev >= 0 && dev < 16) cached[static_cast<std::size_t>(dev)].store(sm, std::memory_order_relaxed);
  return sm;
}

std::int32_t current_device_sm_count_tc() {
  static std::array<std::atomic<std::int32_t>, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 128;
  if (dev >= 0 && dev < 16) {
    const std::int32_t v = cached[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
    if (dev >= 0 && dev < 16) cached[static_cast<std::size_t>(dev)].store(sms, std::memory_order_relaxed);
    return sms;
  }
  return 128;
}

template <int Rows>
struct SharedLayoutFull {
  static constexpr int q = 0;
  static constexpr int k = q + Rows * kStride * 2;
  static constexpr int v = k + kChunkKeys * kStride * 2;
  static constexpr int s = v + kChunkKeys * kStride * 2;
  static constexpr int p = s + Rows * kSStride * 4;
  static constexpr int p_lo = p + Rows * kPStride * 2;
  static constexpr int pos = p_lo + Rows * kPStride * 2;
  static constexpr int alpha = pos + kChunkKeys * 4;
  static constexpr int l = alpha + Rows * 4;
  static constexpr int kscale = l + Rows * 4;
  static constexpr int vscale = kscale + kChunkKeys * 4;
  static constexpr int u_cur = vscale + kChunkKeys * 4;
  static constexpr int bytes = (u_cur + 4 + 15) & ~15;
};

// Compact K8V8 layout: sQ (dead after register preload) and sV (unpacked after QK^T) alias sK!
template <int Rows>
struct SharedLayoutK8V8 {
  static constexpr int q = 0;
  static constexpr int k = 0;
  static constexpr int v = 0;
  static constexpr int s = k + kChunkKeys * kStride * 2;
  static constexpr int p = s + Rows * kSStride * 4;
  static constexpr int p_lo = p;
  static constexpr int pos = p + Rows * kPStride * 2;
  static constexpr int alpha = pos + kChunkKeys * 4;
  static constexpr int l = alpha + Rows * 4;
  static constexpr int kscale = l + Rows * 4;
  static constexpr int vscale = kscale + kChunkKeys * 4;
  static constexpr int u_cur = vscale + kChunkKeys * 4;
  static constexpr int bytes = (u_cur + 4 + 15) & ~15;
};

template <model::KvFormat Fmt>
inline constexpr bool kRotated = (Fmt != model::KvFormat::BF16);
template <model::KvFormat Fmt>
inline constexpr bool kSplitHiLo = (Fmt == model::KvFormat::BF16);

template <model::KvFormat Fmt>
struct Elem;

template <>
struct Elem<model::KvFormat::BF16> {
  using type = __nv_bfloat16;
  __device__ static unsigned pack(float lo, float hi) { return pack_bf16x2(lo, hi); }
  __device__ static type from_float(float x) { return __float2bfloat16_rn(x); }
  __device__ static float to_float(type x) { return __bfloat162float(x); }
  __device__ static float2 unpack(unsigned bits) { return bf16x2_to_float2(bits); }
  __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
  }
  __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
    float z2 = 0.f, z3 = 0.f;
    mma_bf16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
  }
};

template <>
struct Elem<model::KvFormat::K8V4> {
  using type = __half;
  __device__ static unsigned pack(float lo, float hi) { return pack_f16x2(lo, hi); }
  __device__ static type from_float(float x) { return __float2half_rn(x); }
  __device__ static float to_float(type x) { return __half2float(x); }
  __device__ static float2 unpack(unsigned bits) { return half2_bits_to_float2(bits); }
  __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    mma_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
  }
  __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
    float z2 = 0.f, z3 = 0.f;
    mma_f16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
  }
};

template <>
struct Elem<model::KvFormat::K8V8> : Elem<model::KvFormat::K8V4> {};

struct KvPlanes {
  const void* k;
  const void* v;
  const void* k_scale;
  const void* v_scale;
  int kv_heads;
};

struct KeyList {
  int keys;
  int selected_keys;
  int tail_start;
  int block_sz;
  bool dense;
  __device__ __forceinline__ int position(const std::int32_t* __restrict__ sel, int i) const {
    if (dense) return i;
    if (i < selected_keys) {
      const int b = (block_sz == 4) ? (i >> 2) : (i / block_sz);
      const int r = (block_sz == 4) ? (i & 3) : (i - b * block_sz);
      return sel[b] * block_sz + r;
    }
    return tail_start + (i - selected_keys);
  }
};

__device__ __forceinline__ KeyList make_key_list(std::int32_t p, std::int32_t count, int block_sz,
                                                 int top_blocks, bool has_sel) {
  KeyList list;
  list.block_sz = block_sz;
  const int nb = (has_sel && block_sz > 0) ? ((p + 1) / block_sz) : 0;
  list.dense = (!has_sel || top_blocks <= 0 || nb <= top_blocks);
  if (list.dense) {
    list.keys = p + 1;
    list.selected_keys = 0;
    list.tail_start = 0;
  } else {
    list.selected_keys = count * block_sz;
    list.tail_start = nb * block_sz;
    list.keys = list.selected_keys + (p + 1 - list.tail_start);
  }
  return list;
}

__device__ __forceinline__ int swz256_b(int row, int seg16) {
  return row * 256 + ((seg16 ^ (row & 7)) << 4);
}

// Dequantizes 16 NVFP4 nibbles (8 bytes) with 1 E4M3 group scale into 16 FP16s (2 uint4).
__device__ __forceinline__ void dequant_nvfp4_16_to_f16(const std::uint8_t* bytes,
                                                        std::uint8_t s_fp8, __half* dst) {
  const float gs = fp8_e4m3_to_float(s_fp8);
  unsigned h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 vf = nvfp4_unpack_byte_f2(bytes[i]);
    h[i] = pack_f16x2(vf.x * gs, vf.y * gs);
  }
  store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
  store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
}

template <model::KvFormat Fmt>
__device__ __forceinline__ void load_chunk(const KvPlanes& cache, int kv_head, const int* pos,
                                           typename Elem<Fmt>::type* sk,
                                           typename Elem<Fmt>::type* sv, float* kscale,
                                           float* vscale, int thread) {
  const int kvh = cache.kv_heads;
  if constexpr (Fmt == model::KvFormat::BF16) {
    const auto* k = static_cast<const __nv_bfloat16*>(cache.k);
    const auto* v = static_cast<const __nv_bfloat16*>(cache.v);
    constexpr int kParts = kD / 8;  // 32 16B parts per row
#pragma unroll
    for (int j = 0; j < (kChunkKeys * kParts) / kThreads; ++j) {
      const int idx = thread + j * kThreads;
      const int key = idx / kParts;
      const int part = idx - key * kParts;
      const int p = pos[key];
      const std::int64_t off =
          (p >= 0) ? ((static_cast<std::int64_t>(p) * kvh + kv_head) * kD + part * 8) : 0;
      cp_async16_z<CpCache::cg>(sk + key * kStride + part * 8, k + off, p >= 0 ? 16 : 0);
      cp_async16_z<CpCache::cg>(sv + key * kStride + part * 8, v + off, p >= 0 ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
  } else if constexpr (Fmt == model::KvFormat::K8V4) {
    const auto* k_codes = static_cast<const std::uint8_t*>(cache.k);
    const auto* k_scales = static_cast<const __half*>(cache.k_scale);
    const auto* v_codes = static_cast<const std::uint8_t*>(cache.v);
    const auto* v_scales = static_cast<const std::uint8_t*>(cache.v_scale);
    constexpr int kKParts = kD / 16;  // 16
    constexpr int kVParts = kD / 32;  // 8
    constexpr int kKLoads = (kChunkKeys * kKParts) / kThreads;  // 4
    constexpr int kVLoads = (kChunkKeys * kVParts) / kThreads;  // 2
    int4 kc[kKLoads];
    int4 vc[kVLoads];
    std::uint16_t vs[kVLoads];
    if (thread < kChunkKeys) {
      const int p = pos[thread];
      kscale[thread] =
          (p >= 0) ? __half2float(k_scales[static_cast<std::int64_t>(p) * kvh + kv_head]) : 0.f;
    }
#pragma unroll
    for (int j = 0; j < kKLoads; ++j) {
      const int idx = thread + j * kThreads;
      const int key = idx / kKParts;
      const int part = idx - key * kKParts;
      const int p = pos[key];
      if (p >= 0) {
        const std::int64_t slot = static_cast<std::int64_t>(p) * kvh + kv_head;
        kc[j] = load_vec<int4>(k_codes + slot * kD + part * 16);
      } else {
        kc[j] = make_int4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int j = 0; j < kVLoads; ++j) {
      const int idx = thread + j * kThreads;
      const int key = idx / kVParts;
      const int part = idx - key * kVParts;
      const int p = pos[key];
      if (p >= 0) {
        const std::int64_t slot = static_cast<std::int64_t>(p) * kvh + kv_head;
        vc[j] = load_vec<int4>(v_codes + slot * (kD / 2) + part * 16);
        vs[j] = load_vec<std::uint16_t>(v_scales + slot * (kD / 16) + part * 2);
      } else {
        vc[j] = make_int4(0, 0, 0, 0);
        vs[j] = 0;
      }
    }
#pragma unroll
    for (int j = 0; j < kKLoads; ++j) {
      const int idx = thread + j * kThreads;
      const int key = idx / kKParts;
      const int part = idx - key * kKParts;
      const auto* c2 = reinterpret_cast<const std::uint16_t*>(&kc[j]);
      unsigned h[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = fp8x2_e4m3_to_half2_bits(c2[i]);
      __half* dst = sk + key * kStride + part * 16;
      store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
      store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
#pragma unroll
    for (int j = 0; j < kVLoads; ++j) {
      const int idx = thread + j * kThreads;
      const int key = idx / kVParts;
      const int part = idx - key * kVParts;
      const auto* bytes = reinterpret_cast<const std::uint8_t*>(&vc[j]);
      __half* dst = sv + key * kStride + part * 32;
      dequant_nvfp4_16_to_f16(bytes, static_cast<std::uint8_t>(vs[j] & 0xFFu), dst);
      dequant_nvfp4_16_to_f16(bytes + 8, static_cast<std::uint8_t>(vs[j] >> 8), dst + 16);
    }
  }
  __syncthreads();
}

// K8V8 fused K-load (FP16 unpack) + V-prefetch into registers (128 threads).
__device__ __forceinline__ void load_k8v8_k_and_prefetch_v(
    const KvPlanes& cache, int kv_head, const int* pos, __half* sk_smem, float* kscale_smem,
    float* vscale_smem, int4 (&v_codes)[(kChunkKeys * (kD / 16)) / kThreads], int thread) {
  constexpr int kParts = kD / 16;
  constexpr int kLoads = (kChunkKeys * kParts) / kThreads;  // 4
  const int kvh = cache.kv_heads;
  const auto* k_plane = static_cast<const std::uint8_t*>(cache.k);
  const auto* v_plane = static_cast<const std::uint8_t*>(cache.v);
  const auto* ks_plane = static_cast<const __half*>(cache.k_scale);
  const auto* vs_plane = static_cast<const __half*>(cache.v_scale);
  if (thread < kChunkKeys) {
    const int p = pos[thread];
    if (p >= 0) {
      const std::int64_t si = static_cast<std::int64_t>(p) * kvh + kv_head;
      kscale_smem[thread] = __half2float(ks_plane[si]);
      vscale_smem[thread] = __half2float(vs_plane[si]);
    } else {
      kscale_smem[thread] = 0.f;
      vscale_smem[thread] = 0.f;
    }
  }
  int4 k_codes[kLoads];
#pragma unroll
  for (int j = 0; j < kLoads; ++j) {
    const int idx = thread + j * kThreads;
    const int key = idx / kParts;
    const int part = idx - key * kParts;
    const int p = pos[key];
    if (p >= 0) {
      const std::int64_t coff = (static_cast<std::int64_t>(p) * kvh + kv_head) * kD + part * 16;
      k_codes[j] = load_vec<int4>(k_plane + coff);
      v_codes[j] = load_vec<int4>(v_plane + coff);
    } else {
      k_codes[j] = make_int4(0, 0, 0, 0);
      v_codes[j] = make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (int j = 0; j < kLoads; ++j) {
    const int idx = thread + j * kThreads;
    const int key = idx / kParts;
    const int part = idx - key * kParts;
    const auto* c2 = reinterpret_cast<const std::uint16_t*>(&k_codes[j]);
    unsigned h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = fp8x2_e4m3_to_half2_bits(c2[i]);
    __half* dst = sk_smem + key * kStride + part * 16;
    store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
    store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
  }
  __syncthreads();
}

// K8V8 raw-FP8 K-load (no FP16 unpack!) + V-prefetch for sm_89+ mma_fp8_e4m3 QK^T (128 threads).
__device__ __forceinline__ void load_k8v8_k_fp8_and_prefetch_v(
    const KvPlanes& cache, int kv_head, const int* pos, std::uint8_t* sk_fp8, float* kscale_smem,
    float* vscale_smem, int4 (&v_codes)[(kChunkKeys * (kD / 16)) / kThreads], int thread) {
  constexpr int kParts = kD / 16;
  constexpr int kLoads = (kChunkKeys * kParts) / kThreads;  // 4
  const int kvh = cache.kv_heads;
  const auto* k_plane = static_cast<const std::uint8_t*>(cache.k);
  const auto* v_plane = static_cast<const std::uint8_t*>(cache.v);
  const auto* ks_plane = static_cast<const __half*>(cache.k_scale);
  const auto* vs_plane = static_cast<const __half*>(cache.v_scale);
  if (thread < kChunkKeys) {
    const int p = pos[thread];
    if (p >= 0) {
      const std::int64_t si = static_cast<std::int64_t>(p) * kvh + kv_head;
      kscale_smem[thread] = __half2float(ks_plane[si]);
      vscale_smem[thread] = __half2float(vs_plane[si]);
    } else {
      kscale_smem[thread] = 0.f;
      vscale_smem[thread] = 0.f;
    }
  }
  int4 k_codes[kLoads];
#pragma unroll
  for (int j = 0; j < kLoads; ++j) {
    const int idx = thread + j * kThreads;
    const int key = idx / kParts;
    const int part = idx - key * kParts;
    const int p = pos[key];
    if (p >= 0) {
      const std::int64_t coff = (static_cast<std::int64_t>(p) * kvh + kv_head) * kD + part * 16;
      k_codes[j] = load_vec<int4>(k_plane + coff);
      v_codes[j] = load_vec<int4>(v_plane + coff);
    } else {
      k_codes[j] = make_int4(0, 0, 0, 0);
      v_codes[j] = make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (int j = 0; j < kLoads; ++j) {
    const int idx = thread + j * kThreads;
    const int key = idx / kParts;
    const int part = idx - key * kParts;
    store_vec(sk_fp8 + swz256_b(key, part), k_codes[j]);
  }
  __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void unpack_k8v8_codes(
    const int4 (&codes)[(kChunkKeys * (kD / 16)) / Threads], __half* dst_smem, int thread) {
  constexpr int kParts = kD / 16;
  constexpr int kLoads = (kChunkKeys * kParts) / Threads;
#pragma unroll
  for (int j = 0; j < kLoads; ++j) {
    const int idx = thread + j * Threads;
    const int key = idx / kParts;
    const int part = idx - key * kParts;
    const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[j]);
    unsigned h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = fp8x2_e4m3_to_half2_bits(c2[i]);
    __half* dst = dst_smem + key * kStride + part * 16;
    store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
    store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
  }
}

// Inverse FWHT + optional sigmoid(gate) + BF16 store (lane owns contiguous lane*8 + 0..7).
template <model::KvFormat Fmt>
__device__ __forceinline__ void store_output_row(float (&values)[8], int token, int head,
                                                 int q_heads, int qkv_ld, bool gated,
                                                 const __nv_bfloat16* __restrict__ qkv,
                                                 __nv_bfloat16* __restrict__ out, int lane) {
  if constexpr (kRotated<Fmt>) fwht_warp_256(values);
  __nv_bfloat16* dst = out + (static_cast<std::int64_t>(token) * q_heads + head) * kD + lane * 8;
  if (gated && qkv != nullptr) {
    const __nv_bfloat16* gptr =
        qkv + static_cast<std::int64_t>(token) * qkv_ld + head * 2 * kD + kD + lane * 8;
    const uint4 gv = load_vec<uint4>(gptr);
    const float2 g0 = bf16x2_to_float2(gv.x), g1 = bf16x2_to_float2(gv.y);
    const float2 g2 = bf16x2_to_float2(gv.z), g3 = bf16x2_to_float2(gv.w);
    const uint4 packed = make_uint4(
        pack_bf16x2(values[0] * sigmoid_f(g0.x), values[1] * sigmoid_f(g0.y)),
        pack_bf16x2(values[2] * sigmoid_f(g1.x), values[3] * sigmoid_f(g1.y)),
        pack_bf16x2(values[4] * sigmoid_f(g2.x), values[5] * sigmoid_f(g2.y)),
        pack_bf16x2(values[6] * sigmoid_f(g3.x), values[7] * sigmoid_f(g3.y)));
    store_vec(dst, packed);
  } else {
    const uint4 packed = make_uint4(pack_bf16x2(values[0], values[1]),
                                    pack_bf16x2(values[2], values[3]),
                                    pack_bf16x2(values[4], values[5]),
                                    pack_bf16x2(values[6], values[7]));
    store_vec(dst, packed);
  }
}

// ============================================================================
// 1. Split-K / Single-Pass Tensor-Core QSA Attention (Decode T<=16 & General Prefill)
// ============================================================================

template <model::KvFormat Fmt, bool Split, bool HalfGroup>
__global__ __launch_bounds__(kThreads, Fmt == model::KvFormat::K8V8 ? 3 : 2) void
qsa_attention_tc_kernel(KvPlanes cache, const __nv_bfloat16* __restrict__ q,
                        const __nv_bfloat16* __restrict__ qkv,
                        const std::int32_t* __restrict__ positions,
                        const std::int32_t* __restrict__ selected,
                        const std::int32_t* __restrict__ counts, int q_heads, int group,
                        int qkv_ld, int block_sz, int top_blocks, bool gated, int splits,
                        float* __restrict__ part_o, float* __restrict__ part_ml,
                        __nv_bfloat16* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  constexpr int kRows = HalfGroup ? 8 : 16;
  using E = Elem<Fmt>;
  using T = typename E::type;
  using Layout = std::conditional_t<Fmt == model::KvFormat::K8V8, SharedLayoutK8V8<kRows>,
                                    SharedLayoutFull<kRows>>;
  __shared__ __align__(128) std::uint8_t smem[Layout::bytes];
  T* sq = reinterpret_cast<T*>(smem + Layout::q);
  T* sk = reinterpret_cast<T*>(smem + Layout::k);
  T* sv = reinterpret_cast<T*>(smem + Layout::v);
  float* ss = reinterpret_cast<float*>(smem + Layout::s);
  T* sp = reinterpret_cast<T*>(smem + Layout::p);
  T* sp_lo = reinterpret_cast<T*>(smem + Layout::p_lo);
  int* spos = reinterpret_cast<int*>(smem + Layout::pos);
  float* salpha = reinterpret_cast<float*>(smem + Layout::alpha);
  float* sl = reinterpret_cast<float*>(smem + Layout::l);
  float* skscale = reinterpret_cast<float*>(smem + Layout::kscale);
  float* svscale = reinterpret_cast<float*>(smem + Layout::vscale);
  float* su_cur = reinterpret_cast<float*>(smem + Layout::u_cur);

  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5;
  const int lane = thread & 31;
  const int token = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int g = lane >> 2;
  const int c = lane & 3;

  const bool has_sel = (selected != nullptr && counts != nullptr && top_blocks > 0);
  const KeyList list =
      make_key_list(positions[token], has_sel ? counts[token] : 0, block_sz, top_blocks, has_sel);
  const std::int32_t* sel =
      has_sel ? (selected + static_cast<std::int64_t>(token) * top_blocks) : nullptr;
  const int chunks = (list.keys + kChunkKeys - 1) / kChunkKeys;
  const int base = chunks / splits;
  const int rem = chunks % splits;
  const int chunk_begin = split * base + min(split, rem);
  const int chunk_end = chunk_begin + base + (split < rem ? 1 : 0);
  const std::int64_t unit =
      (static_cast<std::int64_t>(token) * cache.kv_heads + kv_head) * splits + split;

  if constexpr (Split) {
    if (chunk_begin >= chunk_end) {
      if (thread < group) {
        part_ml[(unit * group + thread) * 2] = -INFINITY;
        part_ml[(unit * group + thread) * 2 + 1] = 0.f;
      }
      return;
    }
  }

  T* sq_lo = sk;
  for (int row = warp; row < kRows; row += kWarps) {
    float values[8];
    if (row < group) {
      const __nv_bfloat16* src =
          q + (static_cast<std::int64_t>(token) * q_heads + kv_head * group + row) * kD + lane * 8;
      const uint4 raw = load_vec<uint4>(src);
      const float2 f0 = bf16x2_to_float2(raw.x), f1 = bf16x2_to_float2(raw.y);
      const float2 f2 = bf16x2_to_float2(raw.z), f3 = bf16x2_to_float2(raw.w);
      values[0] = f0.x; values[1] = f0.y; values[2] = f1.x; values[3] = f1.y;
      values[4] = f2.x; values[5] = f2.y; values[6] = f3.x; values[7] = f3.y;
      if constexpr (kRotated<Fmt>) fwht_warp_256(values);
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) values[r] = 0.f;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const T hi = E::from_float(values[r]);
      sq[row * kStride + lane * 8 + r] = hi;
      if constexpr (kRotated<Fmt> && kSplitHiLo<Fmt>) {
        sq_lo[row * kStride + lane * 8 + r] = E::from_float(values[r] - E::to_float(hi));
      }
    }
  }
  __syncthreads();

  constexpr int kQRegs = HalfGroup ? 2 : 4;
  unsigned qa[kD / 16][kQRegs];
  unsigned ql[(kRotated<Fmt> && kSplitHiLo<Fmt>) ? (kD / 16) : 1][kQRegs];
#pragma unroll
  for (int ks = 0; ks < kD / 16; ++ks) {
    if constexpr (HalfGroup) {
      const int offset = (lane & 7) * kStride + ks * 16 + ((lane >> 3) & 1) * 8;
      ldmatrix_x2(qa[ks][0], qa[ks][1], smem_addr(sq + offset));
      if constexpr (kRotated<Fmt> && kSplitHiLo<Fmt>) {
        ldmatrix_x2(ql[ks][0], ql[ks][1], smem_addr(sq_lo + offset));
      }
    } else {
      const int offset = (lane & 15) * kStride + ks * 16 + (lane >> 4) * 8;
      ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(sq + offset));
      if constexpr (kRotated<Fmt> && kSplitHiLo<Fmt>) {
        ldmatrix_x4(ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], smem_addr(sq_lo + offset));
      }
    }
  }

  float o[8][HalfGroup ? 2 : 4] = {};
  const int srow = thread >> 3;
  const int ssub = thread & 7;
  float m_run = -INFINITY;
  float l_run = 0.f;
  float u_run = 1.f;

  for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
    const int key_base = chunk * kChunkKeys;
    const int valid = min(kChunkKeys, list.keys - key_base);
    if (thread < kChunkKeys) {
      spos[thread] = (thread < valid) ? list.position(sel, key_base + thread) : -1;
    }
    __syncthreads();
    int4 v_codes[(kChunkKeys * (kD / 16)) / kThreads];
    if constexpr (Fmt == model::KvFormat::K8V8) {
      load_k8v8_k_and_prefetch_v(cache, kv_head, spos, sk, skscale, svscale, v_codes, thread);
    } else {
      load_chunk<Fmt>(cache, kv_head, spos, sk, sv, skscale, svscale, thread);
    }

    // S = Q K^T
    {
      float acc[HalfGroup ? 2 : 4] = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ks += 2) {
        const int key = warp * 8 + (lane & 7);
        const int col = ks * 16 + (lane >> 3) * 8;
        unsigned b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
        if constexpr (HalfGroup) {
          E::mma_half(acc, qa[ks], b0, b1);
          E::mma_half(acc, qa[ks + 1], b2, b3);
          if constexpr (kRotated<Fmt> && kSplitHiLo<Fmt>) {
            E::mma_half(acc, ql[ks], b0, b1);
            E::mma_half(acc, ql[ks + 1], b2, b3);
          }
        } else {
          E::mma(acc, qa[ks], b0, b1);
          E::mma(acc, qa[ks + 1], b2, b3);
          if constexpr (kRotated<Fmt> && kSplitHiLo<Fmt>) {
            E::mma(acc, ql[ks], b0, b1);
            E::mma(acc, ql[ks + 1], b2, b3);
          }
        }
      }
      const int key = warp * 8 + 2 * c;
      float scale0 = kScaleLog2, scale1 = kScaleLog2;
      if constexpr (kRotated<Fmt>) {
        scale0 *= skscale[key];
        scale1 *= skscale[key + 1];
      }
      const float s0 = (key < valid) ? (acc[0] * scale0) : -INFINITY;
      const float s1 = (key + 1 < valid) ? (acc[1] * scale1) : -INFINITY;
      store_vec(ss + g * kSStride + key, make_float2(s0, s1));
      if constexpr (!HalfGroup) {
        const float s2 = (key < valid) ? (acc[2] * scale0) : -INFINITY;
        const float s3 = (key + 1 < valid) ? (acc[3] * scale1) : -INFINITY;
        store_vec(ss + (g + 8) * kSStride + key, make_float2(s2, s3));
      }
    }
    __syncthreads();

    if constexpr (Fmt == model::KvFormat::K8V8) {
      unpack_k8v8_codes<kThreads>(v_codes, sv, thread);
    }

    if (srow < kRows) {
      const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
      const float s4[4] = {a.x, a.y, a.z, a.w};
      float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 1));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 2));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 4));
      const float m_new = fmaxf(m_run, m_local);
      const float alpha = (m_new == -INFINITY) ? 1.0f : exp2f(m_run - m_new);
      float p[4];
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        p[i] = (s4[i] == -INFINITY) ? 0.f : exp2f(s4[i] - m_new);
        sum += p[i];
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 4);
      l_run = l_run * alpha + sum;
      m_run = m_new;
      float alpha_out = alpha;
      if constexpr (Fmt == model::KvFormat::K8V8) {
        float u = warp_max(svscale[lane]);
        if (u == 0.f) u = u_run;
        const float inv_u = 1.0f / u;
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
        alpha_out = alpha * (u_run * inv_u);
        u_run = u;
      }
      const unsigned hi[2] = {E::pack(p[0], p[1]), E::pack(p[2], p[3])};
      store_vec(sp + srow * kPStride + ssub * 4, make_uint2(hi[0], hi[1]));
      if constexpr (kSplitHiLo<Fmt>) {
        const float2 h0 = E::unpack(hi[0]);
        const float2 h1 = E::unpack(hi[1]);
        store_vec(sp_lo + srow * kPStride + ssub * 4,
                  make_uint2(E::pack(p[0] - h0.x, p[1] - h0.y),
                             E::pack(p[2] - h1.x, p[3] - h1.y)));
      }
      if (ssub == 0) salpha[srow] = alpha_out;
      if (thread == 0) *su_cur = u_run;
    }
    __syncthreads();

    // O = alpha * O + P V
    {
      const float alpha0 = salpha[g];
      const float alpha1 = !HalfGroup ? salpha[g + 8] : 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] *= alpha0;
        o[nt][1] *= alpha0;
        if constexpr (!HalfGroup) {
          o[nt][2] *= alpha1;
          o[nt][3] *= alpha1;
        }
      }
#pragma unroll
      for (int kk = 0; kk < kChunkKeys / 16; ++kk) {
        unsigned pa[kQRegs], pl[kQRegs];
        if constexpr (HalfGroup) {
          const int offset = (lane & 7) * kPStride + kk * 16 + ((lane >> 3) & 1) * 8;
          ldmatrix_x2(pa[0], pa[1], smem_addr(sp + offset));
          if constexpr (kSplitHiLo<Fmt>) ldmatrix_x2(pl[0], pl[1], smem_addr(sp_lo + offset));
        } else {
          const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
          ldmatrix_x4(pa[0], pa[1], pa[2], pa[3], smem_addr(sp + offset));
          if constexpr (kSplitHiLo<Fmt>) {
            ldmatrix_x4(pl[0], pl[1], pl[2], pl[3], smem_addr(sp_lo + offset));
          }
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
          const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
          unsigned b0, b1, b2, b3;
          ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kStride + dim));
          if constexpr (HalfGroup) {
            E::mma_half(o[2 * np], pa, b0, b1);
            E::mma_half(o[2 * np + 1], pa, b2, b3);
            if constexpr (kSplitHiLo<Fmt>) {
              E::mma_half(o[2 * np], pl, b0, b1);
              E::mma_half(o[2 * np + 1], pl, b2, b3);
            }
          } else {
            E::mma(o[2 * np], pa, b0, b1);
            E::mma(o[2 * np + 1], pa, b2, b3);
            if constexpr (kSplitHiLo<Fmt>) {
              E::mma(o[2 * np], pl, b0, b1);
              E::mma(o[2 * np + 1], pl, b2, b3);
            }
          }
        }
      }
    }
  }

  if constexpr (Split) {
    if (ssub == 0 && srow < group) {
      part_ml[(unit * group + srow) * 2] = m_run;
      part_ml[(unit * group + srow) * 2 + 1] = l_run;
    }
    float* dst = part_o + unit * group * kD;
    if constexpr (Fmt == model::KvFormat::K8V8) {
      const float u_final = *su_cur;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] *= u_final;
        o[nt][1] *= u_final;
        if constexpr (!HalfGroup) {
          o[nt][2] *= u_final;
          o[nt][3] *= u_final;
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int dim = warp * 64 + nt * 8 + 2 * c;
      if (g < group) store_vec(dst + g * kD + dim, make_float2(o[nt][0], o[nt][1]));
      if constexpr (!HalfGroup) {
        if (g + 8 < group) store_vec(dst + (g + 8) * kD + dim, make_float2(o[nt][2], o[nt][3]));
      }
    }
  } else {
    if (ssub == 0 && srow < group) sl[srow] = l_run;
    __syncthreads();
    float* so = reinterpret_cast<float*>(sk);
    float inv0 = (g < group && sl[g] > 0.f) ? (1.0f / sl[g]) : 0.f;
    float inv1 = (!HalfGroup && g + 8 < group && sl[g + 8] > 0.f) ? (1.0f / sl[g + 8]) : 0.f;
    if constexpr (Fmt == model::KvFormat::K8V8) {
      const float u_final = *su_cur;
      inv0 *= u_final;
      inv1 *= u_final;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int dim = warp * 64 + nt * 8 + 2 * c;
      if (g < group) {
        store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
      }
      if constexpr (!HalfGroup) {
        if (g + 8 < group) {
          store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
      }
    }
    __syncthreads();
    for (int row = warp; row < group; row += kWarps) {
      float values[8];
      const float4 v0 = load_vec<float4>(so + row * kOStride + lane * 8);
      const float4 v1 = load_vec<float4>(so + row * kOStride + lane * 8 + 4);
      values[0] = v0.x; values[1] = v0.y; values[2] = v0.z; values[3] = v0.w;
      values[4] = v1.x; values[5] = v1.y; values[6] = v1.z; values[7] = v1.w;
      store_output_row<Fmt>(values, token, kv_head * group + row, q_heads, qkv_ld, gated, qkv, out,
                            lane);
    }
  }
#endif
}

__device__ __forceinline__ float apply_rademacher_sign_tc(float x, int d) {
  constexpr std::uint32_t kMask[8] = {
      0x9e3779b9u, 0x7f4a7c15u, 0xbf58476du, 0x1ce4e5b9u,
      0x94d049bbu, 0x6c62272eu, 0x517cc1b7u, 0xd1b54a35u,
  };
  const std::uint32_t bit = ((kMask[(d >> 5) & 7] >> (d & 31)) & 1u) << 31;
  return __uint_as_float(__float_as_uint(x) ^ bit);
}

__device__ __forceinline__ float tq4_lane_centroid_tc(int lane) {
  constexpr float kC[16] = {
       0.1277366f,  0.3859967f,  0.6530482f,  0.9364059f,
       1.2470153f,  1.6035745f,  2.0451937f,  2.6882259f,
      -0.1277366f, -0.3859967f, -0.6530482f, -0.9364059f,
      -1.2470153f, -1.6035745f, -2.0451937f, -2.6882259f,
  };
  return kC[lane & 15];
}

__device__ __forceinline__ float tq4_lookup_tc(float my_c, int code) {
  return __shfl_sync(0xffffffffu, my_c, code & 15);
}

__device__ __forceinline__ float ld2_dequantize_tc(int code) {
  const float mag = (code & 1) ? 1.510418f : 0.452780f;
  return (code & 2) ? -mag : mag;
}

__device__ __forceinline__ void bms_load_256_tc(float (&hat_mu)[8], std::int64_t tile_slot,
                                                int lane, const void* bms_base) {
  constexpr int kRecBytes = kD / 2 + kD / 8;  // 160 B per 16-tok BMS tile at D=256
  const auto* rec = static_cast<const std::uint8_t*>(bms_base) + tile_slot * kRecBytes;
  const std::uint32_t c4 = load_vec<std::uint32_t>(rec + lane * 4);
  const float gs = __half2float(reinterpret_cast<const __half*>(rec + (kD / 2))[lane >> 1]);
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const std::uint8_t byte = static_cast<std::uint8_t>((c4 >> (8 * b)) & 0xFFu);
    hat_mu[2 * b + 0] = (static_cast<float>(byte & 0x0Fu) - 7.5f) * gs;
    hat_mu[2 * b + 1] = (static_cast<float>(byte >> 4) - 7.5f) * gs;
  }
}

template <model::KvFormat Fmt>
__global__ __launch_bounds__(kD) void qsa_attention_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, int q_heads, int kv_heads,
    int group, int qkv_ld, bool gated, int splits, const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out) {
  __shared__ __align__(16) float row_values[kD];
  __shared__ __align__(16) float sig_gate[kD];
  __shared__ float weight[kMaxSplits];
  __shared__ float inv_total;
  __shared__ int active_end;

  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread & 31;
  const int token = static_cast<int>(blockIdx.x) / q_heads;
  const int head = static_cast<int>(blockIdx.x) - token * q_heads;
  const int kv_head = head / group;
  const int row = head - kv_head * group;

  if (gated && qkv != nullptr) {
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * qkv_ld + head * 2 * kD + kD;
    sig_gate[thread] = sigmoid_f(__bfloat162float(gate[thread]));
  } else {
    sig_gate[thread] = 1.0f;
  }

  const std::int64_t base = (static_cast<std::int64_t>(token) * kv_heads + kv_head) * splits;
  const float* src = part_o + (base * group + row) * kD + thread;
  if (thread < 32) {
    float2 ml[2];
    int last_active = -1;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int s = lane + 32 * k;
      ml[k] = (s < splits) ? load_vec<float2>(part_ml + ((base + s) * group + row) * 2)
                           : make_float2(-INFINITY, 0.f);
      if (ml[k].y > 0.f) last_active = s;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      last_active = max(last_active, __shfl_xor_sync(0xffffffffu, last_active, o));
    }
    float m_max = -INFINITY;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (ml[k].y > 0.f) m_max = fmaxf(m_max, ml[k].x);
    }
    m_max = warp_max(m_max);
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int s = lane + 32 * k;
      const float w = (ml[k].y > 0.f) ? exp2f(ml[k].x - m_max) : 0.f;
      if (s < kMaxSplits) weight[s] = w;
      total += w * ml[k].y;
    }
    total = warp_sum(total);
    if (lane == 0) {
      inv_total = (total > 0.f) ? (1.0f / total) : 0.f;
      active_end = last_active + 1;
    }
  }
  __syncthreads();

  const int n_active = active_end;
  const std::int64_t split_stride = static_cast<std::int64_t>(group) * kD;
  float acc = 0.f;
  int s = 0;
  for (; s + 4 <= n_active; s += 4) {
    const float p0 = src[s * split_stride];
    const float p1 = src[(s + 1) * split_stride];
    const float p2 = src[(s + 2) * split_stride];
    const float p3 = src[(s + 3) * split_stride];
    acc += weight[s] * p0;
    acc += weight[s + 1] * p1;
    acc += weight[s + 2] * p2;
    acc += weight[s + 3] * p3;
  }
  for (; s < n_active; ++s) acc += weight[s] * src[s * split_stride];
  row_values[thread] = acc * inv_total;
  __syncthreads();

  if (thread < 32) {
    float values[8];
    const float4 v0 = load_vec<float4>(row_values + lane * 8);
    const float4 v1 = load_vec<float4>(row_values + lane * 8 + 4);
    values[0] = v0.x; values[1] = v0.y; values[2] = v0.z; values[3] = v0.w;
    values[4] = v1.x; values[5] = v1.y; values[6] = v1.z; values[7] = v1.w;
    if constexpr (kRotated<Fmt>) fwht_warp_256(values);
    if constexpr (Fmt == model::KvFormat::K4V4) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        values[i] = apply_rademacher_sign_tc(values[i], lane * 8 + i);
      }
    }
    __nv_bfloat16* dst = out + (static_cast<std::int64_t>(token) * q_heads + head) * kD + lane * 8;
    const float4 g0 = load_vec<float4>(sig_gate + lane * 8);
    const float4 g1 = load_vec<float4>(sig_gate + lane * 8 + 4);
    const uint4 packed = make_uint4(
        pack_bf16x2(values[0] * g0.x, values[1] * g0.y),
        pack_bf16x2(values[2] * g0.z, values[3] * g0.w),
        pack_bf16x2(values[4] * g1.x, values[5] * g1.y),
        pack_bf16x2(values[6] * g1.z, values[7] * g1.w));
    store_vec(dst, packed);
  }
}

// ============================================================================
// 2. 2-Query Sorted-Union Pair Prefill Kernel (K8V8 & K8V4, group <= 8)
//    Uses native sm_89+ FP8 m16n8k32 QK^T on K8V8 + FP16-accum PV!
// ============================================================================

struct PairSharedLayout {
  static constexpr int kPairRows = 16;
  static constexpr int q = 0;
  static constexpr int k = q + kPairRows * kStride * 2;        // 8448
  static constexpr int v_k8v4 = k + kChunkKeys * kStride * 2;  // 25344
  static constexpr int s = k + kChunkKeys * kStride * 2;
  static constexpr int p = s + kPairRows * kSStride * 4;
  static constexpr int pos = p + kPairRows * kPStride * 2;
  static constexpr int mask = pos + kChunkKeys * 4;
  static constexpr int alpha = mask + kChunkKeys * 4;
  static constexpr int l = alpha + kPairRows * 4;
  static constexpr int kscale = l + kPairRows * 4;
  static constexpr int vscale = kscale + kChunkKeys * 4;
  static constexpr int u_cur = vscale + kChunkKeys * 4;
  static constexpr int state = u_cur + 4;
  static constexpr int kSelCache = 128;
  static constexpr int sel0 = ((state + 24) + 15) & ~15;
  static constexpr int sel1 = sel0 + kSelCache * 4;
  static constexpr int qscale = sel1 + kSelCache * 4;
  static constexpr int bytes_k8v8 = ((qscale + kPairRows * 4) + 15) & ~15;  // 30736 B (<48KB!)
  static constexpr int bytes_k8v4 = bytes_k8v8 + kChunkKeys * kStride * 2;  // 47632 B (<48KB!)
};

struct standard_ptxas_opt {};
struct cutlass_ptxas_opt {};
template <bool Enable>
struct ptxas_opt_tag {
  using type = standard_ptxas_opt;
};
template <>
struct ptxas_opt_tag<true> {
  using type = cutlass_ptxas_opt;
};

// Measured on sm_89: K8V4 gains +5.0%, while K8V8 regresses -2.5%; opt-in only for K8V4.
template <model::KvFormat Fmt,
          typename PtxasTag = typename ptxas_opt_tag<(Fmt == model::KvFormat::K8V4)>::type>
__global__ __launch_bounds__(kThreads, Fmt == model::KvFormat::K8V8 ? 3 : 2) void
qsa_attention_pair_kernel(KvPlanes cache, const __nv_bfloat16* __restrict__ q,
                          const __nv_bfloat16* __restrict__ qkv,
                          const std::int32_t* __restrict__ positions,
                          const std::int32_t* __restrict__ selected,
                          const std::int32_t* __restrict__ counts, int T, int q_heads, int group,
                          int qkv_ld, int block_sz, int top_blocks, bool gated,
                          __nv_bfloat16* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  using E = Elem<Fmt>;
  using TEl = typename E::type;
  constexpr int kSmemBytes =
      (Fmt == model::KvFormat::K8V8) ? PairSharedLayout::bytes_k8v8 : PairSharedLayout::bytes_k8v4;
  constexpr int kExtra =
      (Fmt == model::KvFormat::K8V8) ? 0 : (kChunkKeys * kStride * 2);
  __shared__ __align__(128) std::uint8_t smem[kSmemBytes];
  TEl* sq = reinterpret_cast<TEl*>(smem + PairSharedLayout::q);
  TEl* sk = reinterpret_cast<TEl*>(smem + PairSharedLayout::k);
  TEl* sv = reinterpret_cast<TEl*>(
      smem + (Fmt == model::KvFormat::K8V8 ? PairSharedLayout::k : PairSharedLayout::v_k8v4));
  float* ss = reinterpret_cast<float*>(smem + PairSharedLayout::s + kExtra);
  TEl* sp = reinterpret_cast<TEl*>(smem + PairSharedLayout::p + kExtra);
  int* spos = reinterpret_cast<int*>(smem + PairSharedLayout::pos + kExtra);
  int* smask = reinterpret_cast<int*>(smem + PairSharedLayout::mask + kExtra);
  float* salpha = reinterpret_cast<float*>(smem + PairSharedLayout::alpha + kExtra);
  float* sl = reinterpret_cast<float*>(smem + PairSharedLayout::l + kExtra);
  float* skscale = reinterpret_cast<float*>(smem + PairSharedLayout::kscale + kExtra);
  float* svscale = reinterpret_cast<float*>(smem + PairSharedLayout::vscale + kExtra);
  float* su_cur = reinterpret_cast<float*>(smem + PairSharedLayout::u_cur + kExtra);
  int* sstate = reinterpret_cast<int*>(smem + PairSharedLayout::state + kExtra);
  int* ssel0 = reinterpret_cast<int*>(smem + PairSharedLayout::sel0 + kExtra);
  int* ssel1 = reinterpret_cast<int*>(smem + PairSharedLayout::sel1 + kExtra);
  float* sqscale = reinterpret_cast<float*>(smem + PairSharedLayout::qscale + kExtra);

  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5;
  const int lane = thread & 31;
  const int kv_head = static_cast<int>(blockIdx.y);
  const int t0 = static_cast<int>(blockIdx.x) * 2;
  const int t1 = t0 + 1;
  const bool has_t1 = (t1 < T);
  const int g = lane >> 2;
  const int c = lane & 3;

  const bool has_sel = (selected != nullptr && counts != nullptr && top_blocks > 0);
  const std::int32_t p0 = positions[t0];
  const std::int32_t p1 = has_t1 ? positions[t1] : -1;
  const KeyList list0 =
      make_key_list(p0, has_sel ? counts[t0] : 0, block_sz, top_blocks, has_sel);
  const KeyList list1 =
      has_t1 ? make_key_list(p1, has_sel ? counts[t1] : 0, block_sz, top_blocks, has_sel)
             : KeyList{0, 0, 0, block_sz, true};
  const std::int32_t* sel0 =
      has_sel ? (selected + static_cast<std::int64_t>(t0) * top_blocks) : nullptr;
  const std::int32_t* sel1 =
      (has_sel && has_t1) ? (selected + static_cast<std::int64_t>(t1) * top_blocks) : nullptr;
  const bool both_dense = list0.dense && list1.dense;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr bool kUseFp8Qk = (Fmt == model::KvFormat::K8V8);
#else
  constexpr bool kUseFp8Qk = false;
#endif

  for (int row = warp; row < 16; row += kWarps) {
    const bool is_t1 = row >= 8;
    const int hrow = row & 7;
    float values[8];
    if ((!is_t1 || has_t1) && hrow < group) {
      const int tok = is_t1 ? t1 : t0;
      const __nv_bfloat16* src =
          q + (static_cast<std::int64_t>(tok) * q_heads + kv_head * group + hrow) * kD + lane * 8;
      const uint4 raw = load_vec<uint4>(src);
      const float2 f0 = bf16x2_to_float2(raw.x), f1 = bf16x2_to_float2(raw.y);
      const float2 f2 = bf16x2_to_float2(raw.z), f3 = bf16x2_to_float2(raw.w);
      values[0] = f0.x; values[1] = f0.y; values[2] = f1.x; values[3] = f1.y;
      values[4] = f2.x; values[5] = f2.y; values[6] = f3.x; values[7] = f3.y;
      fwht_warp_256(values);
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) values[r] = 0.f;
    }
    if constexpr (kUseFp8Qk) {
      float amax = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(values[r]));
      amax = warp_max(amax);
      const float q_sc = (amax > 0.f) ? (amax / 448.0f) : 1.0f;
      const float inv_q = (amax > 0.f) ? (448.0f / amax) : 0.f;
      if (lane == 0) sqscale[row] = q_sc;
      auto enc2 = [inv_q](float a, float b) -> std::uint16_t {
        return __nv_cvt_float2_to_fp8x2(make_float2(a * inv_q, b * inv_q), __NV_SATFINITE,
                                        __NV_E4M3);
      };
      const std::uint32_t w0 = static_cast<std::uint32_t>(enc2(values[0], values[1])) |
                               (static_cast<std::uint32_t>(enc2(values[2], values[3])) << 16);
      const std::uint32_t w1 = static_cast<std::uint32_t>(enc2(values[4], values[5])) |
                               (static_cast<std::uint32_t>(enc2(values[6], values[7])) << 16);
      auto* sq_fp8 = reinterpret_cast<std::uint8_t*>(sq);
      const int seg16 = lane >> 1;
      const int half8 = (lane & 1) << 3;
      store_vec(sq_fp8 + swz256_b(row, seg16) + half8, make_uint2(w0, w1));
    } else {
      float l1 = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
      l1 = warp_sum(l1);
      const float q_sc = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
      const float inv_q = 1.0f / q_sc;
      if (lane == 0) sqscale[row] = q_sc;
      const uint4 packed = make_uint4(
          pack_f16x2(values[0] * inv_q, values[1] * inv_q),
          pack_f16x2(values[2] * inv_q, values[3] * inv_q),
          pack_f16x2(values[4] * inv_q, values[5] * inv_q),
          pack_f16x2(values[6] * inv_q, values[7] * inv_q));
      store_vec(sq + row * kStride + lane * 8, packed);
    }
  }
  if (thread == 0) {
    sstate[0] = 0;
    sstate[1] = 0;
    sstate[2] = 0;
  }
  __syncthreads();

  float o[8][4] = {};
  const int srow = thread >> 3;
  const int ssub = thread & 7;
  float m_run = -INFINITY;
  float l_run = 0.f;
  float u_run = 1.f;
  const int dense_total = both_dense ? (max(p0, p1) + 1) : 0;

  const bool both_sparse_b4 = (!list0.dense && has_t1 && !list1.dense && block_sz == 4);
  const int nb0_sel = (block_sz == 4) ? (list0.selected_keys >> 2) : 0;
  const int nb1_sel = (has_t1 && block_sz == 4) ? (list1.selected_keys >> 2) : 0;
  int cur_i0_reg = 0, cur_i1_reg = 0;
  int base0_reg = -PairSharedLayout::kSelCache;
  int base1_reg = -PairSharedLayout::kSelCache;

  for (int dense_base = 0;; dense_base += kChunkKeys) {
    if (both_dense) {
      if (dense_base >= dense_total) break;
      if (thread < kChunkKeys) {
        const int pos = dense_base + thread;
        if (pos < dense_total) {
          spos[thread] = pos;
          smask[thread] = (pos <= p0 ? 1 : 0) | ((has_t1 && pos <= p1) ? 2 : 0);
        } else {
          spos[thread] = -1;
          smask[thread] = 0;
        }
      }
      __syncthreads();
    } else {
      if (both_sparse_b4) {
        const int cur_b0 = cur_i0_reg >> 2;
        const int cur_b1 = cur_i1_reg >> 2;
        constexpr int kRefillThresh = PairSharedLayout::kSelCache - 8;
        const bool need0 = (cur_i0_reg < list0.selected_keys && (cur_b0 - base0_reg > kRefillThresh));
        const bool need1 = (cur_i1_reg < list1.selected_keys && (cur_b1 - base1_reg > kRefillThresh));
        if (need0) {
          const int bi = cur_b0 + thread;
          ssel0[thread] = (bi < nb0_sel) ? sel0[bi] : INT_MAX;
        }
        if (need1) {
          const int bi = cur_b1 + thread;
          ssel1[thread] = (bi < nb1_sel) ? sel1[bi] : INT_MAX;
        }
        if (need0 || need1) {
          __syncthreads();
          if (need0) base0_reg = cur_b0;
          if (need1) base1_reg = cur_b1;
        }
      }
      const int b0 = cur_i0_reg >> 2;
      const int b1 = cur_i1_reg >> 2;
      if (both_sparse_b4 && ((cur_i0_reg | cur_i1_reg) & 3) == 0 && b0 + 8 <= nb0_sel &&
          b1 + 8 <= nb1_sel) {
        if (thread < 16) {
          const int is_b = thread >> 3;
          const int idx = thread & 7;
          const int* mine = is_b ? (ssel1 + (b1 - base1_reg)) : (ssel0 + (b0 - base0_reg));
          const int* other = is_b ? (ssel0 + (b0 - base0_reg)) : (ssel1 + (b1 - base1_reg));
          const int val = mine[idx];
          int lo = 0;
          if (other[lo + 4] < val) lo += 4;
          if (other[lo + 2] < val) lo += 2;
          if (other[lo + 1] < val) lo += 1;
          if (other[lo] < val) lo += 1;
          const bool has_eq = (lo < 8) && (other[lo] == val);
          const unsigned eq_ballot = __ballot_sync(0xffffu, has_eq);
          const unsigned my_eq_mask = is_b ? (eq_ballot >> 8) : (eq_ballot & 0xffu);
          const int dups_before = __popc(my_eq_mask & ((1u << idx) - 1u));
          const int rank = idx + lo - dups_before;
          const unsigned cons = __ballot_sync(0xffffu, rank < 8);
          if (rank < 8 && (!is_b || !has_eq)) {
            const int mk = is_b ? 2 : (has_eq ? 3 : 1);
            const int p = val * 4;
            const int n = rank * 4;
            store_vec(spos + n, make_int4(p, p + 1, p + 2, p + 3));
            store_vec(smask + n, make_int4(mk, mk, mk, mk));
          }
          if (thread == 0) {
            sstate[0] = (b0 + __popc(cons & 0xffu)) << 2;
            sstate[1] = (b1 + __popc(cons >> 8)) << 2;
            sstate[2] = kChunkKeys;
          }
        }
      } else if (thread == 0) {
        int i0 = cur_i0_reg;
        int i1 = cur_i1_reg;
        int n = 0;
        while (n < kChunkKeys) {
          const int k0 = (i0 < list0.keys) ? list0.position(sel0, i0) : INT_MAX;
          const int k1 = (has_t1 && i1 < list1.keys) ? list1.position(sel1, i1) : INT_MAX;
          if (k0 == INT_MAX && k1 == INT_MAX) break;
          const int km = (k0 < k1) ? k0 : k1;
          int mk = 0;
          if (k0 == km) { mk |= 1; ++i0; }
          if (k1 == km) { mk |= 2; ++i1; }
          spos[n] = km;
          smask[n] = mk;
          ++n;
        }
        for (int j = n; j < kChunkKeys; ++j) {
          spos[j] = -1;
          smask[j] = 0;
        }
        sstate[0] = i0;
        sstate[1] = i1;
        sstate[2] = n;
      }
      __syncthreads();
      if (sstate[2] == 0) break;
      cur_i0_reg = sstate[0];
      cur_i1_reg = sstate[1];
    }

    int4 v_codes[(kChunkKeys * (kD / 16)) / kThreads];
    if constexpr (kUseFp8Qk) {
      load_k8v8_k_fp8_and_prefetch_v(cache, kv_head, spos, reinterpret_cast<std::uint8_t*>(sk),
                                     skscale, svscale, v_codes, thread);
    } else if constexpr (Fmt == model::KvFormat::K8V8) {
      load_k8v8_k_and_prefetch_v(cache, kv_head, spos, sk, skscale, svscale, v_codes, thread);
    } else {
      load_chunk<Fmt>(cache, kv_head, spos, sk, sv, skscale, svscale, thread);
    }

    // S = Q K^T
    {
      float acc[4] = {};
      if constexpr (kUseFp8Qk) {
        const auto* sq_fp8 = reinterpret_cast<const std::uint8_t*>(sq);
        const auto* sk_fp8 = reinterpret_cast<const std::uint8_t*>(sk);
        const int a_mat = lane >> 3;
        const int a_row = (lane & 7) + ((a_mat & 1) << 3);
        const int a_half = a_mat >> 1;
        const int b_row = warp * 8 + (lane & 7);
        const int b_q = lane >> 3;
#pragma unroll
        for (int ks = 0; ks < kD / 32; ks += 2) {
          unsigned b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk_fp8 + swz256_b(b_row, ks * 2 + b_q)));
          unsigned qa0[4], qa1[4];
          ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                      smem_addr(sq_fp8 + swz256_b(a_row, ks * 2 + a_half)));
          ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                      smem_addr(sq_fp8 + swz256_b(a_row, (ks + 1) * 2 + a_half)));
          mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
          mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], qa1[0], qa1[1], qa1[2], qa1[3], b2, b3);
        }
      } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          unsigned d0 = 0u, d1 = 0u;
#pragma unroll
          for (int ksub = 0; ksub < kD / 32; ksub += 2) {
            const int ks = half * (kD / 32) + ksub;
            const int key = warp * 8 + (lane & 7);
            const int col = ks * 16 + (lane >> 3) * 8;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
            unsigned qa0[4], qa1[4];
            const int qrow = lane & 15;
            const int qsub = (lane >> 4) * 8;
            ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                        smem_addr(sq + qrow * kStride + ks * 16 + qsub));
            ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                        smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
            if (ksub == 0) {
              mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
            } else {
              mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
            }
            mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
          }
          const float2 f0 = E::unpack(d0);
          const float2 f1 = E::unpack(d1);
          acc[0] += f0.x;
          acc[1] += f0.y;
          acc[2] += f1.x;
          acc[3] += f1.y;
        }
      }
      const int key = warp * 8 + 2 * c;
      const float sc0 = kScaleLog2 * skscale[key];
      const float sc1 = kScaleLog2 * skscale[key + 1];
      const float qs0 = sqscale[g];
      const float qs1 = sqscale[g + 8];
      const int m0 = smask[key];
      const int m1 = smask[key + 1];
      store_vec(ss + g * kSStride + key,
                make_float2((m0 & 1) ? acc[0] * (sc0 * qs0) : -INFINITY,
                            (m1 & 1) ? acc[1] * (sc1 * qs0) : -INFINITY));
      store_vec(ss + (g + 8) * kSStride + key,
                make_float2((m0 & 2) ? acc[2] * (sc0 * qs1) : -INFINITY,
                            (m1 & 2) ? acc[3] * (sc1 * qs1) : -INFINITY));
    }
    __syncthreads();

    if constexpr (Fmt == model::KvFormat::K8V8) {
      unpack_k8v8_codes<kThreads>(v_codes, sv, thread);
    }

    // Online softmax (all 16 rows active, 8 threads/row)
    {
      const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
      const float s4[4] = {a.x, a.y, a.z, a.w};
      float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 1));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 2));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 4));
      const float m_new = fmaxf(m_run, m_local);
      const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
      float p[4];
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        p[i] = (s4[i] == -INFINITY) ? 0.f : exp2_approx(s4[i] - m_new);
        sum += p[i];
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 4);
      l_run = l_run * alpha + sum;
      m_run = m_new;
      float alpha_out = alpha;
      if constexpr (Fmt == model::KvFormat::K8V8) {
        float u = warp_max(svscale[lane]);
        if (u == 0.f) u = u_run;
        const float inv_u = 1.0f / u;
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
        alpha_out = alpha * (u_run * inv_u);
        u_run = u;
      }
      store_vec(sp + srow * kPStride + ssub * 4,
                make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
      if (ssub == 0) salpha[srow] = alpha_out;
      if (thread == 0) *su_cur = u_run;
    }
    __syncthreads();

    // O = alpha * O + P V
    {
      const float alpha0 = salpha[g];
      const float alpha1 = salpha[g + 8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] *= alpha0;
        o[nt][1] *= alpha0;
        o[nt][2] *= alpha1;
        o[nt][3] *= alpha1;
      }
      unsigned pa[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
        ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
        const int k0 = (lane & 7) + (((lane >> 3) & 1) << 3);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
        ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
        if constexpr (Fmt == model::KvFormat::K8V8) {
          unsigned d0, d1, d2, d3;
          mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
          mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
          mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
          mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
          const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
          const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
          o[2 * np][0] += f0.x; o[2 * np][1] += f0.y;
          o[2 * np][2] += f1.x; o[2 * np][3] += f1.y;
          o[2 * np + 1][0] += f2.x; o[2 * np + 1][1] += f2.y;
          o[2 * np + 1][2] += f3.x; o[2 * np + 1][3] += f3.y;
        } else {
          E::mma(o[2 * np], pa[0], b0, b1);
          E::mma(o[2 * np + 1], pa[0], b2, b3);
          E::mma(o[2 * np], pa[1], b4, b5);
          E::mma(o[2 * np + 1], pa[1], b6, b7);
        }
      }
    }
  }

  if (ssub == 0) sl[srow] = l_run;
  __syncthreads();
  float* so = reinterpret_cast<float*>(sk);
  float inv0 = (sl[g] > 0.f) ? (1.0f / sl[g]) : 0.f;
  float inv1 = (has_t1 && sl[g + 8] > 0.f) ? (1.0f / sl[g + 8]) : 0.f;
  if constexpr (Fmt == model::KvFormat::K8V8) {
    const float u_final = *su_cur;
    inv0 *= u_final;
    inv1 *= u_final;
  }
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int dim = warp * 64 + nt * 8 + 2 * c;
    store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
    if (has_t1) {
      store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
    }
  }
  __syncthreads();
  const int out_rows = has_t1 ? 16 : group;
  for (int row = warp; row < out_rows; row += kWarps) {
    const int hrow = row & 7;
    if (hrow >= group) continue;
    float values[8];
    const float4 v0 = load_vec<float4>(so + row * kOStride + lane * 8);
    const float4 v1 = load_vec<float4>(so + row * kOStride + lane * 8 + 4);
    values[0] = v0.x; values[1] = v0.y; values[2] = v0.z; values[3] = v0.w;
    values[4] = v1.x; values[5] = v1.y; values[6] = v1.z; values[7] = v1.w;
    store_output_row<Fmt>(values, (row >= 8) ? t1 : t0, kv_head * group + hrow, q_heads, qkv_ld,
                          gated, qkv, out, lane);
  }
#endif
}

// ============================================================================
// 3. 4-Query (32-Row, 8-Warp) Dense K8V8 Prefill Kernel (Reverse CTA Wave Balance)
//    Uses native sm_89+ FP8 m16n8k32 QK^T + FP16-accum PV!
// ============================================================================

constexpr int kQuadWarps = 8;
constexpr int kQuadThreads = kQuadWarps * 32;  // 256

struct QuadDenseSharedLayout {
  static constexpr int kQuadRows = 32;
  static constexpr int q = 0;
  static constexpr int k = q + kQuadRows * kStride * 2;          // 16896
  static constexpr int s = k + kChunkKeys * kStride * 2;         // 33792
  static constexpr int p = s + kQuadRows * kSStride * 4;         // 38400
  static constexpr int alpha = p + kQuadRows * kPStride * 2;     // 40960
  static constexpr int l = alpha + kQuadRows * 4;
  static constexpr int kscale = l + kQuadRows * 4;
  static constexpr int vscale = kscale + kChunkKeys * 4;
  static constexpr int qscale = vscale + kChunkKeys * 4;
  static constexpr int u_cur = qscale + kQuadRows * 4;
  static constexpr int u_chunk = u_cur + 8;
  static constexpr int bytes = ((u_chunk + 8) + 15) & ~15;       // 41616 B (< 48KB, 2 CTAs/SM!)
};

template <bool UseFp8Qk>
__device__ __forceinline__ void load_k8v8_dense_k_and_prefetch_v_256(
    const KvPlanes& cache, int kv_head, int dense_base, int dense_total, int lim0, int lim1,
    bool sync_before_write, void* sk_raw, float* kscale_smem, float* vscale_smem, float* su_chunk,
    int4 (&v_codes)[(kChunkKeys * (kD / 16)) / kQuadThreads], int thread) {
  constexpr int kParts = kD / 16;
  constexpr int kLoads = (kChunkKeys * kParts) / kQuadThreads;  // 2
  const int kvh = cache.kv_heads;
  const auto* k_plane = static_cast<const std::uint8_t*>(cache.k);
  const auto* v_plane = static_cast<const std::uint8_t*>(cache.v);
  const auto* ks_plane = static_cast<const __half*>(cache.k_scale);
  const auto* vs_plane = static_cast<const __half*>(cache.v_scale);

  float ks = 0.f, vs = 0.f;
  if (thread < kChunkKeys) {
    const int p = dense_base + thread;
    if (p < dense_total) {
      const std::int64_t si = static_cast<std::int64_t>(p) * kvh + kv_head;
      ks = __half2float(ks_plane[si]);
      vs = __half2float(vs_plane[si]);
    }
  }
  int4 k_codes[kLoads];
#pragma unroll
  for (int j = 0; j < kLoads; ++j) {
    const int idx = thread + j * kQuadThreads;
    const int key = idx / kParts;
    const int part = idx - key * kParts;
    const int p = dense_base + key;
    if (p < dense_total) {
      const std::int64_t coff = (static_cast<std::int64_t>(p) * kvh + kv_head) * kD + part * 16;
      k_codes[j] = load_vec<int4>(k_plane + coff);
      v_codes[j] = load_vec<int4>(v_plane + coff);
    } else {
      k_codes[j] = make_int4(0, 0, 0, 0);
      v_codes[j] = make_int4(0, 0, 0, 0);
    }
  }
  if (sync_before_write) __syncthreads();
  if (thread < kChunkKeys) {
    const int p = dense_base + thread;
    const float u0 = warp_max((p < dense_total && p <= lim0) ? vs : 0.f);
    const float u1 = warp_max((p < dense_total && p <= lim1) ? vs : 0.f);
    kscale_smem[thread] = ks;
    vscale_smem[thread] = vs;
    if (thread == 0) {
      su_chunk[0] = u0;
      su_chunk[1] = u1;
    }
  }
  if constexpr (UseFp8Qk) {
    auto* sk_fp8 = static_cast<std::uint8_t*>(sk_raw);
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int idx = thread + j * kQuadThreads;
      const int key = idx / kParts;
      const int part = idx - key * kParts;
      store_vec(sk_fp8 + swz256_b(key, part), k_codes[j]);
    }
  } else {
    auto* sk_smem = static_cast<__half*>(sk_raw);
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int idx = thread + j * kQuadThreads;
      const int key = idx / kParts;
      const int part = idx - key * kParts;
      const auto* c2 = reinterpret_cast<const std::uint16_t*>(&k_codes[j]);
      unsigned h[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = fp8x2_e4m3_to_half2_bits(c2[i]);
      __half* dst = sk_smem + key * kStride + part * 16;
      store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
      store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
  }
  __syncthreads();
}

// Including "cutlass" in the kernel name triggers ptxas's aggressive MMA scheduler (+4.5% on sm_89).
__global__ __launch_bounds__(kQuadThreads, 2) void qsa_attention_quad_dense_k8v8_cutlass_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, int T, int q_heads, int group, int qkv_ld,
    bool gated, __nv_bfloat16* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr bool kUseFp8Qk = true;
#else
  constexpr bool kUseFp8Qk = false;
#endif
  using E = Elem<model::KvFormat::K8V8>;
  __shared__ __align__(128) std::uint8_t smem[QuadDenseSharedLayout::bytes];
  __half* sq = reinterpret_cast<__half*>(smem + QuadDenseSharedLayout::q);
  __half* sk = reinterpret_cast<__half*>(smem + QuadDenseSharedLayout::k);
  __half* sv = sk;
  float* ss = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::s);
  __half* sp = reinterpret_cast<__half*>(smem + QuadDenseSharedLayout::p);
  float* salpha = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::alpha);
  float* sl = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::l);
  float* skscale = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::kscale);
  float* svscale = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::vscale);
  float* sqscale = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::qscale);
  float* su_cur = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::u_cur);
  float* su_chunk = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::u_chunk);

  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5;
  const int lane = thread & 31;
  const int m_grp = warp >> 2;
  const int kwarp = warp & 3;
  const int row_base = m_grp * 16;
  const int kv_head = static_cast<int>(blockIdx.y);
  // Reverse CTA scheduling: longest causal queries launch first to eliminate tail wave.
  const int cta_x = static_cast<int>(gridDim.x - 1 - blockIdx.x);
  const int t0 = cta_x * 4;
  const int t1 = t0 + 1;
  const int t2 = t0 + 2;
  const int t3 = t0 + 3;
  const bool has_t1 = t1 < T;
  const bool has_t2 = t2 < T;
  const bool has_t3 = t3 < T;
  const int g = lane >> 2;
  const int c = lane & 3;

  const std::int32_t p0 = positions[t0];
  const std::int32_t p1 = has_t1 ? positions[t1] : -1;
  const std::int32_t p2 = has_t2 ? positions[t2] : -1;
  const std::int32_t p3 = has_t3 ? positions[t3] : -1;
  const int lim0 = max(p0, p1);
  const int lim1 = has_t2 ? max(p2, p3) : -1;
  const int dense_total = max(lim0, lim1) + 1;
  const int p_lo = (m_grp == 0) ? p0 : p2;
  const int p_hi = (m_grp == 0) ? p1 : p3;

  for (int row = warp; row < QuadDenseSharedLayout::kQuadRows; row += kQuadWarps) {
    const int qidx = row >> 3;
    const int tok = t0 + qidx;
    const int hrow = row & 7;
    float values[8];
    if (tok < T && hrow < group) {
      const __nv_bfloat16* src =
          q + (static_cast<std::int64_t>(tok) * q_heads + kv_head * group + hrow) * kD + lane * 8;
      const uint4 raw = load_vec<uint4>(src);
      const float2 f0 = bf16x2_to_float2(raw.x), f1 = bf16x2_to_float2(raw.y);
      const float2 f2 = bf16x2_to_float2(raw.z), f3 = bf16x2_to_float2(raw.w);
      values[0] = f0.x; values[1] = f0.y; values[2] = f1.x; values[3] = f1.y;
      values[4] = f2.x; values[5] = f2.y; values[6] = f3.x; values[7] = f3.y;
      fwht_warp_256(values);
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) values[r] = 0.f;
    }
    if constexpr (kUseFp8Qk) {
      float amax = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(values[r]));
      amax = warp_max(amax);
      const float q_sc = (amax > 0.f) ? (amax / 448.0f) : 1.0f;
      const float inv_q = (amax > 0.f) ? (448.0f / amax) : 0.f;
      if (lane == 0) sqscale[row] = q_sc;
      auto enc2 = [inv_q](float a, float b) -> std::uint16_t {
        return __nv_cvt_float2_to_fp8x2(make_float2(a * inv_q, b * inv_q), __NV_SATFINITE,
                                        __NV_E4M3);
      };
      const std::uint32_t w0 = static_cast<std::uint32_t>(enc2(values[0], values[1])) |
                               (static_cast<std::uint32_t>(enc2(values[2], values[3])) << 16);
      const std::uint32_t w1 = static_cast<std::uint32_t>(enc2(values[4], values[5])) |
                               (static_cast<std::uint32_t>(enc2(values[6], values[7])) << 16);
      auto* sq_fp8 = reinterpret_cast<std::uint8_t*>(sq);
      store_vec(sq_fp8 + swz256_b(row, lane >> 1) + ((lane & 1) << 3), make_uint2(w0, w1));
    } else {
      float l1 = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
      l1 = warp_sum(l1);
      const float q_sc = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
      const float inv_q = 1.0f / q_sc;
      if (lane == 0) sqscale[row] = q_sc;
      const uint4 packed = make_uint4(
          pack_f16x2(values[0] * inv_q, values[1] * inv_q),
          pack_f16x2(values[2] * inv_q, values[3] * inv_q),
          pack_f16x2(values[4] * inv_q, values[5] * inv_q),
          pack_f16x2(values[6] * inv_q, values[7] * inv_q));
      store_vec(sq + row * kStride + lane * 8, packed);
    }
  }
  __syncthreads();

  float o[8][4] = {};
  const int srow = thread >> 3;
  const int ssub = thread & 7;
  const int sm_grp = srow >> 4;
  float m_run = -INFINITY;
  float l_run = 0.f;
  float u_run = 1.f;

  for (int dense_base = 0; dense_base < dense_total; dense_base += kChunkKeys) {
    int4 v_codes[(kChunkKeys * (kD / 16)) / kQuadThreads];
    load_k8v8_dense_k_and_prefetch_v_256<kUseFp8Qk>(cache, kv_head, dense_base, dense_total, lim0,
                                                    lim1, dense_base > 0, sk, skscale, svscale,
                                                    su_chunk, v_codes, thread);

    // S = Q K^T
    {
      float acc[4] = {};
      if constexpr (kUseFp8Qk) {
        const auto* sq_fp8 = reinterpret_cast<const std::uint8_t*>(sq);
        const auto* sk_fp8 = reinterpret_cast<const std::uint8_t*>(sk);
        const int a_mat = lane >> 3;
        const int a_row = row_base + (lane & 7) + ((a_mat & 1) << 3);
        const int a_half = a_mat >> 1;
        const int b_row = kwarp * 8 + (lane & 7);
        const int b_q = lane >> 3;
#pragma unroll
        for (int ks = 0; ks < kD / 32; ks += 2) {
          unsigned b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk_fp8 + swz256_b(b_row, ks * 2 + b_q)));
          unsigned qa0[4], qa1[4];
          ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                      smem_addr(sq_fp8 + swz256_b(a_row, ks * 2 + a_half)));
          ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                      smem_addr(sq_fp8 + swz256_b(a_row, (ks + 1) * 2 + a_half)));
          mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
          mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], qa1[0], qa1[1], qa1[2], qa1[3], b2, b3);
        }
      } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          unsigned d0 = 0u, d1 = 0u;
#pragma unroll
          for (int ksub = 0; ksub < kD / 32; ksub += 2) {
            const int ks = half * (kD / 32) + ksub;
            const int key = kwarp * 8 + (lane & 7);
            const int col = ks * 16 + (lane >> 3) * 8;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
            unsigned qa0[4], qa1[4];
            const int qrow = row_base + (lane & 15);
            const int qsub = (lane >> 4) * 8;
            ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                        smem_addr(sq + qrow * kStride + ks * 16 + qsub));
            ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                        smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
            if (ksub == 0) {
              mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
            } else {
              mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
            }
            mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
          }
          const float2 f0 = E::unpack(d0);
          const float2 f1 = E::unpack(d1);
          acc[0] += f0.x;
          acc[1] += f0.y;
          acc[2] += f1.x;
          acc[3] += f1.y;
        }
      }
      const int key = kwarp * 8 + 2 * c;
      const int kpos0 = dense_base + key;
      const int kpos1 = kpos0 + 1;
      const float sc0 = kScaleLog2 * skscale[key];
      const float sc1 = kScaleLog2 * skscale[key + 1];
      const float qs0 = sqscale[row_base + g];
      const float qs1 = sqscale[row_base + g + 8];
      store_vec(ss + (row_base + g) * kSStride + key,
                make_float2((kpos0 <= p_lo) ? acc[0] * (sc0 * qs0) : -INFINITY,
                            (kpos1 <= p_lo) ? acc[1] * (sc1 * qs0) : -INFINITY));
      store_vec(ss + (row_base + g + 8) * kSStride + key,
                make_float2((kpos0 <= p_hi) ? acc[2] * (sc0 * qs1) : -INFINITY,
                            (kpos1 <= p_hi) ? acc[3] * (sc1 * qs1) : -INFINITY));
    }
    __syncthreads();

    unpack_k8v8_codes<kQuadThreads>(v_codes, sv, thread);

    // Online softmax (all 32 rows active, 8 threads/row)
    {
      const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
      const float s4[4] = {a.x, a.y, a.z, a.w};
      float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 1));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 2));
      m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 4));
      const float m_new = fmaxf(m_run, m_local);
      const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
      float p[4];
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        p[i] = (s4[i] == -INFINITY) ? 0.f : exp2_approx(s4[i] - m_new);
        sum += p[i];
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 4);
      l_run = l_run * alpha + sum;
      m_run = m_new;
      float u = su_chunk[sm_grp];
      if (u == 0.f) u = u_run;
      const float inv_u = 1.0f / u;
#pragma unroll
      for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
      const float alpha_out = alpha * (u_run * inv_u);
      u_run = u;
      store_vec(sp + srow * kPStride + ssub * 4,
                make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
      if (ssub == 0) salpha[srow] = alpha_out;
      if (thread == 0) su_cur[0] = u_run;
      if (thread == 128) su_cur[1] = u_run;
    }
    __syncthreads();

    // O = alpha * O + P V
    {
      const float alpha0 = salpha[row_base + g];
      const float alpha1 = salpha[row_base + g + 8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] *= alpha0;
        o[nt][1] *= alpha0;
        o[nt][2] *= alpha1;
        o[nt][3] *= alpha1;
      }
      unsigned pa[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int offset = (row_base + (lane & 15)) * kPStride + kk * 16 + (lane >> 4) * 8;
        ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int dim = kwarp * 64 + np * 16 + ((lane >> 4) << 3);
        const int k0 = (lane & 7) + (((lane >> 3) & 1) << 3);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
        ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
        unsigned d0, d1, d2, d3;
        mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
        mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
        mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
        mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
        const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
        const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
        o[2 * np][0] += f0.x; o[2 * np][1] += f0.y;
        o[2 * np][2] += f1.x; o[2 * np][3] += f1.y;
        o[2 * np + 1][0] += f2.x; o[2 * np + 1][1] += f2.y;
        o[2 * np + 1][2] += f3.x; o[2 * np + 1][3] += f3.y;
      }
    }
  }

  if (ssub == 0) sl[srow] = l_run;
  __syncthreads();
  float* so = reinterpret_cast<float*>(sq);
  const float u_final = su_cur[m_grp];
  const bool has_lo = (m_grp == 0) ? true : has_t2;
  const bool has_hi = (m_grp == 0) ? has_t1 : has_t3;
  const float inv0 = (has_lo && sl[row_base + g] > 0.f) ? (u_final / sl[row_base + g]) : 0.f;
  const float inv1 =
      (has_hi && sl[row_base + g + 8] > 0.f) ? (u_final / sl[row_base + g + 8]) : 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int dim = kwarp * 64 + nt * 8 + 2 * c;
    if (has_lo) {
      store_vec(so + (row_base + g) * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
    }
    if (has_hi) {
      store_vec(so + (row_base + g + 8) * kOStride + dim,
                make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
    }
  }
  __syncthreads();
  for (int row = warp; row < QuadDenseSharedLayout::kQuadRows; row += kQuadWarps) {
    const int qidx = row >> 3;
    const int tok = t0 + qidx;
    if (tok >= T) continue;
    const int hrow = row & 7;
    if (hrow >= group) continue;
    float values[8];
    const float4 v0 = load_vec<float4>(so + row * kOStride + lane * 8);
    const float4 v1 = load_vec<float4>(so + row * kOStride + lane * 8 + 4);
    values[0] = v0.x; values[1] = v0.y; values[2] = v0.z; values[3] = v0.w;
    values[4] = v1.x; values[5] = v1.y; values[6] = v1.z; values[7] = v1.w;
    store_output_row<model::KvFormat::K8V8>(values, tok, kv_head * group + hrow, q_heads, qkv_ld,
                                            gated, qkv, out, lane);
  }
#endif
}

template <model::KvFormat Fmt>
void launch_tc_fmt(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t T, const QsaGeom& geom,
                   __nv_bfloat16* out, cudaStream_t stream, void* workspace,
                   std::size_t workspace_bytes, std::int32_t first_pos) {
  const int group = geom.q_heads / geom.kv_heads;
  const bool half_group = (group <= 8);
  const int qkv_ld = geom.qkv_rows();
  const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale, cache.kv_heads};

  std::int32_t splits = qsa_attention_splits(T);
  const std::size_t need_ws =
      (splits > 1)
          ? (static_cast<std::size_t>(T) * geom.q_heads * splits * (kD + 2) * sizeof(float))
          : 0;
  if (splits > 1 && (workspace == nullptr || workspace_bytes < need_ws)) {
    splits = 1;
  }

  if (splits > 1) {
    const std::size_t units = static_cast<std::size_t>(T) * geom.q_heads * splits;
    auto* part_o = static_cast<float*>(workspace);
    auto* part_ml = part_o + units * kD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(geom.kv_heads),
                    static_cast<unsigned>(splits));
    if (half_group) {
      qsa_attention_tc_kernel<Fmt, true, true><<<grid, kThreads, 0, stream>>>(
          planes, q, qkv, positions, selected, counts, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, splits, part_o,
          part_ml, out);
    } else {
      qsa_attention_tc_kernel<Fmt, true, false><<<grid, kThreads, 0, stream>>>(
          planes, q, qkv, positions, selected, counts, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, splits, part_o,
          part_ml, out);
    }
    qsa_attention_merge_kernel<Fmt><<<static_cast<unsigned>(T * geom.q_heads), kD, 0, stream>>>(
        part_o, part_ml, geom.q_heads, geom.kv_heads, group, qkv_ld, geom.attn_output_gate, splits,
        qkv, out);
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }

  // Prefill / non-split path: 4-query dense & 2-query sparse pair for K8V8/K8V4 when group <= 8.
  if constexpr (Fmt == model::KvFormat::K8V8 || Fmt == model::KvFormat::K8V4) {
    if (half_group && T >= 2) {
      if constexpr (Fmt == model::KvFormat::K8V8) {
        const bool all_dense = (selected == nullptr || counts == nullptr || geom.indexer_top_blocks <= 0);
        std::int32_t offset = 0;
        if (all_dense && T >= 4) {
          const dim3 qgrid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(geom.kv_heads));
          qsa_attention_quad_dense_k8v8_cutlass_kernel<<<qgrid, kQuadThreads, 0, stream>>>(
              planes, q, qkv, positions, T, geom.q_heads, group, qkv_ld, geom.attn_output_gate,
              out);
          QWUNNER_CUDA_CHECK(cudaGetLastError());
          return;
        }
        if (!all_dense && first_pos >= 0 && geom.indexer_block > 0) {
          const std::int32_t dense_max_pos =
              geom.indexer_top_blocks * geom.indexer_block + geom.indexer_block - 2;
          if (first_pos <= dense_max_pos) {
            const std::int32_t dense_avail = std::min(T, dense_max_pos - first_pos + 1);
            const std::int32_t dense_n =
                (dense_avail == T) ? T : ((dense_avail >= 64) ? (dense_avail & ~3) : 0);
            if (dense_n >= 4) {
              const dim3 qgrid(static_cast<unsigned>((dense_n + 3) / 4),
                               static_cast<unsigned>(geom.kv_heads));
              qsa_attention_quad_dense_k8v8_cutlass_kernel<<<qgrid, kQuadThreads, 0, stream>>>(
                  planes, q, qkv, positions, dense_n, geom.q_heads, group, qkv_ld,
                  geom.attn_output_gate, out);
              QWUNNER_CUDA_CHECK(cudaGetLastError());
              offset = dense_n;
            }
          }
        }
        const std::int32_t rem = T - offset;
        if (rem <= 0) return;
        const __nv_bfloat16* q_rem =
            q + static_cast<std::int64_t>(offset) * geom.q_heads * kD;
        const __nv_bfloat16* qkv_rem =
            qkv ? (qkv + static_cast<std::int64_t>(offset) * qkv_ld) : nullptr;
        const std::int32_t* pos_rem = positions + offset;
        const std::int32_t* sel_rem =
            selected ? (selected + static_cast<std::int64_t>(offset) * geom.indexer_top_blocks)
                     : nullptr;
        const std::int32_t* cnt_rem = counts ? (counts + offset) : nullptr;
        __nv_bfloat16* out_rem =
            out + static_cast<std::int64_t>(offset) * geom.q_heads * kD;
        if (rem >= 2) {
          const dim3 pgrid(static_cast<unsigned>((rem + 1) / 2),
                           static_cast<unsigned>(geom.kv_heads));
          qsa_attention_pair_kernel<Fmt><<<pgrid, kThreads, 0, stream>>>(
              planes, q_rem, qkv_rem, pos_rem, sel_rem, cnt_rem, rem, geom.q_heads, group, qkv_ld,
              geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, out_rem);
        } else {
          const dim3 sgrid(1u, static_cast<unsigned>(geom.kv_heads), 1u);
          qsa_attention_tc_kernel<Fmt, false, true><<<sgrid, kThreads, 0, stream>>>(
              planes, q_rem, qkv_rem, pos_rem, sel_rem, cnt_rem, geom.q_heads, group, qkv_ld,
              geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, 1, nullptr,
              nullptr, out_rem);
        }
        QWUNNER_CUDA_CHECK(cudaGetLastError());
        return;
      }
      // K8V4 pair prefill
      const dim3 pgrid(static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(geom.kv_heads));
      qsa_attention_pair_kernel<Fmt><<<pgrid, kThreads, 0, stream>>>(
          planes, q, qkv, positions, selected, counts, T, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, out);
      QWUNNER_CUDA_CHECK(cudaGetLastError());
      return;
    }
  }

  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(geom.kv_heads), 1u);
  if (half_group) {
    qsa_attention_tc_kernel<Fmt, false, true><<<grid, kThreads, 0, stream>>>(
        planes, q, qkv, positions, selected, counts, geom.q_heads, group, qkv_ld,
        geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, 1, nullptr, nullptr,
        out);
  } else {
    qsa_attention_tc_kernel<Fmt, false, false><<<grid, kThreads, 0, stream>>>(
        planes, q, qkv, positions, selected, counts, geom.q_heads, group, qkv_ld,
        geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, 1, nullptr, nullptr,
        out);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 4. Turing (sm_75) Vectorized Split-K GQA-Shared QSA Attention Kernel
//    Shares K/V loads & dequantization across all `group` (<= 8) query heads
//    per KV head, using vectorized uint2/uint32_t/uint4 loads, 8-token tiled
//    log2 softmax, conflict-free striped SMEM (16 KiB), and split-K merge!
// ============================================================================

template <model::KvFormat Fmt, bool SplitK>
__global__ __launch_bounds__(256, 2) void qsa_attention_gqa_sm75_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, int q_heads, int group, int qkv_ld, int block_sz,
    int top_blocks, bool gated, int splits, float* __restrict__ part_o,
    float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out) {
  constexpr int kTile = 8;
  __shared__ float s_k[kTile][kD];
  __shared__ float s_v[kTile][kD];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int token = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int split_id = SplitK ? static_cast<int>(blockIdx.z) : 0;

  const std::int32_t p_tok = positions[token];
  const std::int32_t* sel_ptr =
      (selected != nullptr && top_blocks > 0)
          ? (selected + static_cast<std::int64_t>(token) * top_blocks)
          : nullptr;
  const std::int32_t cnt_tok = (counts != nullptr) ? counts[token] : 0;
  const KeyList list =
      make_key_list(p_tok, cnt_tok, block_sz, top_blocks, selected != nullptr && counts != nullptr);

  int i_start = 0;
  int i_end = list.keys;
  if constexpr (SplitK) {
    int chunk = (list.keys + splits - 1) / splits;
    chunk = (chunk + kTile - 1) & ~(kTile - 1);
    i_start = split_id * chunk;
    i_end = min(list.keys, i_start + chunk);
  }

  const bool active_q = (warp < group);
  const int head = kv_head * group + warp;
  constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)

  if constexpr (SplitK) {
    if (i_start >= i_end) {
      if (active_q) {
        const std::int64_t base =
            (static_cast<std::int64_t>(token) * cache.kv_heads + kv_head) * splits + split_id;
        float* dst_o = part_o + (base * group + warp) * kD + lane * 8;
        store_vec(dst_o, make_float4(0.f, 0.f, 0.f, 0.f));
        store_vec(dst_o + 4, make_float4(0.f, 0.f, 0.f, 0.f));
        if (lane == 0) {
          store_vec(part_ml + (base * group + warp) * 2, make_float2(-INFINITY, 0.f));
        }
      }
      return;
    }
  }

  float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (active_q) {
    const uint4 qraw = load_vec<uint4>(
        q + (static_cast<std::int64_t>(token) * q_heads + head) * kD + lane * 8);
    const float2 q0 = bf16x2_to_float2(qraw.x);
    const float2 q1 = bf16x2_to_float2(qraw.y);
    const float2 q2 = bf16x2_to_float2(qraw.z);
    const float2 q3 = bf16x2_to_float2(qraw.w);
    qv[0] = q0.x; qv[1] = q0.y; qv[2] = q1.x; qv[3] = q1.y;
    qv[4] = q2.x; qv[5] = q2.y; qv[6] = q3.x; qv[7] = q3.y;
    if constexpr (kRotated<Fmt>) fwht_warp_256(qv);
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] *= kScaleLog2;
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -INFINITY;
  float l_sum = 0.f;
  const int kvh = cache.kv_heads;

  for (int i0 = i_start; i0 < i_end; i0 += kTile) {
    const int n_cur = min(kTile, i_end - i0);
    if (warp < n_cur) {
      const int kp = list.position(sel_ptr, i0 + warp);
      const std::int64_t slot = static_cast<std::int64_t>(kp) * kvh + kv_head;
      if constexpr (Fmt == model::KvFormat::BF16) {
        const uint4 kw = load_vec<uint4>(
            static_cast<const __nv_bfloat16*>(cache.k) + slot * kD + lane * 8);
        const float2 k0 = bf16x2_to_float2(kw.x);
        const float2 k1 = bf16x2_to_float2(kw.y);
        const float2 k2 = bf16x2_to_float2(kw.z);
        const float2 k3 = bf16x2_to_float2(kw.w);
        s_k[warp][0 * 32 + lane] = k0.x; s_k[warp][1 * 32 + lane] = k0.y;
        s_k[warp][2 * 32 + lane] = k1.x; s_k[warp][3 * 32 + lane] = k1.y;
        s_k[warp][4 * 32 + lane] = k2.x; s_k[warp][5 * 32 + lane] = k2.y;
        s_k[warp][6 * 32 + lane] = k3.x; s_k[warp][7 * 32 + lane] = k3.y;

        const uint4 vw = load_vec<uint4>(
            static_cast<const __nv_bfloat16*>(cache.v) + slot * kD + lane * 8);
        const float2 v0 = bf16x2_to_float2(vw.x);
        const float2 v1 = bf16x2_to_float2(vw.y);
        const float2 v2 = bf16x2_to_float2(vw.z);
        const float2 v3 = bf16x2_to_float2(vw.w);
        s_v[warp][0 * 32 + lane] = v0.x; s_v[warp][1 * 32 + lane] = v0.y;
        s_v[warp][2 * 32 + lane] = v1.x; s_v[warp][3 * 32 + lane] = v1.y;
        s_v[warp][4 * 32 + lane] = v2.x; s_v[warp][5 * 32 + lane] = v2.y;
        s_v[warp][6 * 32 + lane] = v3.x; s_v[warp][7 * 32 + lane] = v3.y;
      } else {
        // K is FP8-E4M3 with per-token-head FP16 scale (shared by K8V8 and K8V4).
        const uint2 kw = load_vec<uint2>(
            static_cast<const std::uint8_t*>(cache.k) + slot * kD + lane * 8);
        const float ks = __half2float(static_cast<const __half*>(cache.k_scale)[slot]);
        const float2 k0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(kw.x & 0xFFFFu));
        const float2 k1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(kw.x >> 16));
        const float2 k2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(kw.y & 0xFFFFu));
        const float2 k3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(kw.y >> 16));
        s_k[warp][0 * 32 + lane] = k0.x * ks; s_k[warp][1 * 32 + lane] = k0.y * ks;
        s_k[warp][2 * 32 + lane] = k1.x * ks; s_k[warp][3 * 32 + lane] = k1.y * ks;
        s_k[warp][4 * 32 + lane] = k2.x * ks; s_k[warp][5 * 32 + lane] = k2.y * ks;
        s_k[warp][6 * 32 + lane] = k3.x * ks; s_k[warp][7 * 32 + lane] = k3.y * ks;

        if constexpr (Fmt == model::KvFormat::K8V8) {
          const uint2 vw = load_vec<uint2>(
              static_cast<const std::uint8_t*>(cache.v) + slot * kD + lane * 8);
          const float vs = __half2float(static_cast<const __half*>(cache.v_scale)[slot]);
          const float2 v0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(vw.x & 0xFFFFu));
          const float2 v1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(vw.x >> 16));
          const float2 v2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(vw.y & 0xFFFFu));
          const float2 v3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(vw.y >> 16));
          s_v[warp][0 * 32 + lane] = v0.x * vs; s_v[warp][1 * 32 + lane] = v0.y * vs;
          s_v[warp][2 * 32 + lane] = v1.x * vs; s_v[warp][3 * 32 + lane] = v1.y * vs;
          s_v[warp][4 * 32 + lane] = v2.x * vs; s_v[warp][5 * 32 + lane] = v2.y * vs;
          s_v[warp][6 * 32 + lane] = v3.x * vs; s_v[warp][7 * 32 + lane] = v3.y * vs;
        } else {
          // K8V4: 4 packed NVFP4 bytes (8 values) + 1 shared FP8-E4M3 group-16 scale per lane!
          const std::uint32_t vw = load_vec<std::uint32_t>(
              static_cast<const std::uint8_t*>(cache.v) + slot * (kD / 2) + lane * 4);
          const float gs = fp8_e4m3_to_float(
              static_cast<const std::uint8_t*>(cache.v_scale)[slot * (kD / 16) + (lane >> 1)]);
          const float2 v0 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>(vw & 0xFFu));
          const float2 v1 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((vw >> 8) & 0xFFu));
          const float2 v2 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((vw >> 16) & 0xFFu));
          const float2 v3 = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>(vw >> 24));
          s_v[warp][0 * 32 + lane] = v0.x * gs; s_v[warp][1 * 32 + lane] = v0.y * gs;
          s_v[warp][2 * 32 + lane] = v1.x * gs; s_v[warp][3 * 32 + lane] = v1.y * gs;
          s_v[warp][4 * 32 + lane] = v2.x * gs; s_v[warp][5 * 32 + lane] = v2.y * gs;
          s_v[warp][6 * 32 + lane] = v3.x * gs; s_v[warp][7 * 32 + lane] = v3.y * gs;
        }
      }
    }
    __syncthreads();

    if (active_q) {
      float dots[kTile];
      float m_tile = m_max;
#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        if (j < n_cur) {
          float dot = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot = fmaf(qv[i], s_k[j][i * 32 + lane], dot);
          }
          dot = warp_sum(dot);
          dots[j] = dot;
          m_tile = fmaxf(m_tile, dot);
        }
      }
      const float alpha = (l_sum > 0.f) ? exp2f(m_max - m_tile) : 0.f;
      l_sum *= alpha;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] *= alpha;
      m_max = m_tile;

#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        if (j < n_cur) {
          const float pj = exp2f(dots[j] - m_max);
          l_sum += pj;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(pj, s_v[j][i * 32 + lane], acc[i]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (!active_q) return;

  if constexpr (SplitK) {
    const std::int64_t base =
        (static_cast<std::int64_t>(token) * kvh + kv_head) * splits + split_id;
    float* dst_o = part_o + (base * group + warp) * kD + lane * 8;
    store_vec(dst_o, make_float4(acc[0], acc[1], acc[2], acc[3]));
    store_vec(dst_o + 4, make_float4(acc[4], acc[5], acc[6], acc[7]));
    if (lane == 0) {
      store_vec(part_ml + (base * group + warp) * 2, make_float2(m_max, l_sum));
    }
  } else {
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
    if constexpr (kRotated<Fmt>) fwht_warp_256(acc);
    __nv_bfloat16* dst = out + (static_cast<std::int64_t>(token) * q_heads + head) * kD + lane * 8;
    if (gated && qkv != nullptr) {
      const uint4 graw = load_vec<uint4>(
          qkv + static_cast<std::int64_t>(token) * qkv_ld + head * 2 * kD + kD + lane * 8);
      const float2 g0 = bf16x2_to_float2(graw.x);
      const float2 g1 = bf16x2_to_float2(graw.y);
      const float2 g2 = bf16x2_to_float2(graw.z);
      const float2 g3 = bf16x2_to_float2(graw.w);
      const uint4 packed = make_uint4(
          pack_bf16x2(acc[0] * sigmoid_f(g0.x), acc[1] * sigmoid_f(g0.y)),
          pack_bf16x2(acc[2] * sigmoid_f(g1.x), acc[3] * sigmoid_f(g1.y)),
          pack_bf16x2(acc[4] * sigmoid_f(g2.x), acc[5] * sigmoid_f(g2.y)),
          pack_bf16x2(acc[6] * sigmoid_f(g3.x), acc[7] * sigmoid_f(g3.y)));
      store_vec(dst, packed);
    } else {
      const uint4 packed = make_uint4(
          pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
          pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
      store_vec(dst, packed);
    }
  }
}

template <model::KvFormat Fmt>
void launch_sm75_fmt(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                     const std::int32_t* positions, const std::int32_t* selected,
                     const std::int32_t* counts, std::int32_t T, const QsaGeom& geom,
                     __nv_bfloat16* out, cudaStream_t stream, void* workspace,
                     std::size_t workspace_bytes) {
  const int group = geom.q_heads / geom.kv_heads;
  const int qkv_ld = geom.qkv_rows();
  const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale, geom.kv_heads};

  std::int32_t splits = qsa_attention_splits(T);
  const std::size_t units =
      static_cast<std::size_t>(T) * static_cast<std::size_t>(geom.q_heads) *
      static_cast<std::size_t>(splits);
  const std::size_t need_bytes = units * static_cast<std::size_t>(kD + 2) * sizeof(float);
  if (workspace == nullptr || workspace_bytes < need_bytes) splits = 1;

  if (splits > 1) {
    auto* part_o = static_cast<float*>(workspace);
    auto* part_ml = part_o + units * kD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(geom.kv_heads),
                    static_cast<unsigned>(splits));
    qsa_attention_gqa_sm75_kernel<Fmt, true><<<grid, 256, 0, stream>>>(
        planes, q, qkv, positions, selected, counts, geom.q_heads, group, qkv_ld,
        geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, splits, part_o,
        part_ml, out);
    qsa_attention_merge_kernel<Fmt><<<static_cast<unsigned>(T * geom.q_heads), kD, 0, stream>>>(
        part_o, part_ml, geom.q_heads, geom.kv_heads, group, qkv_ld, geom.attn_output_gate, splits,
        qkv, out);
  } else {
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(geom.kv_heads), 1u);
    qsa_attention_gqa_sm75_kernel<Fmt, false><<<grid, 256, 0, stream>>>(
        planes, q, qkv, positions, selected, counts, geom.q_heads, group, qkv_ld,
        geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, 1, nullptr, nullptr,
        out);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 5. All-Arch (sm_75 + sm_89 + sm_120a) Vectorized Split-K GQA-Shared K4V4 Kernel
//    Supports SealKV 3-region (Sink FP16 + 16-tok BMS + TQ4 + Ring FP16),
//    LoopDelta-2 closed-loop residuals, AND QsaTieredSlab paged indirection!
//    Shares all KV/BMS loads & TQ4/LD2 dequant across all `group` (<= 8) Q heads!
// ============================================================================

template <bool SplitK, bool Paged>
__global__ __launch_bounds__(256, 2) void qsa_attention_gqa_k4v4_kernel(
    QsaKvCache cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, int T, int q_heads, int group, int qkv_ld,
    int block_sz, int top_blocks, bool gated, int splits, float* __restrict__ part_o,
    float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out, int sealed_end_pos) {
  constexpr int kTile = 8;
  __shared__ float s_k[kTile][kD];
  __shared__ float s_v[kTile][kD];
  __shared__ std::uint8_t s_valid[kTile];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int token = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int split_id = SplitK ? static_cast<int>(blockIdx.z) : 0;

  const std::int32_t p_tok = positions[token];
  const std::int32_t* sel_ptr =
      (selected != nullptr && top_blocks > 0)
          ? (selected + static_cast<std::int64_t>(token) * top_blocks)
          : nullptr;
  const std::int32_t cnt_tok = (counts != nullptr) ? counts[token] : 0;
  const KeyList list =
      make_key_list(p_tok, cnt_tok, block_sz, top_blocks, selected != nullptr && counts != nullptr);

  int i_start = 0;
  int i_end = list.keys;
  if constexpr (SplitK) {
    int chunk = (list.keys + splits - 1) / splits;
    chunk = (chunk + kTile - 1) & ~(kTile - 1);
    i_start = split_id * chunk;
    i_end = min(list.keys, i_start + chunk);
  }

  const bool active_q = (warp < group);
  const int head = kv_head * group + warp;
  const int kvh = cache.kv_heads;
  constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)

  if constexpr (SplitK) {
    if (i_start >= i_end) {
      if (active_q) {
        const std::int64_t base =
            (static_cast<std::int64_t>(token) * kvh + kv_head) * splits + split_id;
        float* dst_o = part_o + (base * group + warp) * kD + lane * 8;
        store_vec(dst_o, make_float4(0.f, 0.f, 0.f, 0.f));
        store_vec(dst_o + 4, make_float4(0.f, 0.f, 0.f, 0.f));
        if (lane == 0) {
          store_vec(part_ml + (base * group + warp) * 2, make_float2(-INFINITY, 0.f));
        }
      }
      return;
    }
  }

  float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (active_q) {
    const uint4 qraw = load_vec<uint4>(
        q + (static_cast<std::int64_t>(token) * q_heads + head) * kD + lane * 8);
    const float2 q0 = bf16x2_to_float2(qraw.x);
    const float2 q1 = bf16x2_to_float2(qraw.y);
    const float2 q2 = bf16x2_to_float2(qraw.z);
    const float2 q3 = bf16x2_to_float2(qraw.w);
    const int d0 = lane * 8;
    qv[0] = apply_rademacher_sign_tc(q0.x, d0 + 0);
    qv[1] = apply_rademacher_sign_tc(q0.y, d0 + 1);
    qv[2] = apply_rademacher_sign_tc(q1.x, d0 + 2);
    qv[3] = apply_rademacher_sign_tc(q1.y, d0 + 3);
    qv[4] = apply_rademacher_sign_tc(q2.x, d0 + 4);
    qv[5] = apply_rademacher_sign_tc(q2.y, d0 + 5);
    qv[6] = apply_rademacher_sign_tc(q3.x, d0 + 6);
    qv[7] = apply_rademacher_sign_tc(q3.y, d0 + 7);
    fwht_warp_256(qv);
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] *= kScaleLog2;
  }

  const float my_tq4_c = tq4_lane_centroid_tc(lane);
  const int end_p = (sealed_end_pos >= 0) ? max(sealed_end_pos, positions[T - 1]) : positions[T - 1];
  const int tail_start = (end_p + 1) & ~(kQsaBmsTile - 1);
  const bool is_ld2 = (cache.is_loop_delta && cache.anchor_k != nullptr && cache.anchor_v != nullptr);

  int cached_bms_tile = -1;
  int cached_phys_tile = -1;
  float cached_bms_k[8];
  float cached_bms_v[8];

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -INFINITY;
  float l_sum = 0.f;

  for (int i0 = i_start; i0 < i_end; i0 += kTile) {
    const int n_cur = min(kTile, i_end - i0);
    if (warp < n_cur) {
      const int kp = list.position(sel_ptr, i0 + warp);
      bool ok = true;
      if (kp < kQsaSinkToks) {
        const std::int64_t slot = static_cast<std::int64_t>(kp) * kvh + kv_head;
        const uint4 kw = load_vec<uint4>(
            static_cast<const __half*>(cache.sink_k) + slot * kD + lane * 8);
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kw.z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kw.w));
        s_k[warp][0 * 32 + lane] = k0.x; s_k[warp][1 * 32 + lane] = k0.y;
        s_k[warp][2 * 32 + lane] = k1.x; s_k[warp][3 * 32 + lane] = k1.y;
        s_k[warp][4 * 32 + lane] = k2.x; s_k[warp][5 * 32 + lane] = k2.y;
        s_k[warp][6 * 32 + lane] = k3.x; s_k[warp][7 * 32 + lane] = k3.y;

        const uint4 vw = load_vec<uint4>(
            static_cast<const __half*>(cache.sink_v) + slot * kD + lane * 8);
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vw.y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vw.z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vw.w));
        s_v[warp][0 * 32 + lane] = v0.x; s_v[warp][1 * 32 + lane] = v0.y;
        s_v[warp][2 * 32 + lane] = v1.x; s_v[warp][3 * 32 + lane] = v1.y;
        s_v[warp][4 * 32 + lane] = v2.x; s_v[warp][5 * 32 + lane] = v2.y;
        s_v[warp][6 * 32 + lane] = v3.x; s_v[warp][7 * 32 + lane] = v3.y;
      } else if (kp >= tail_start) {
        const std::int64_t rslot =
            static_cast<std::int64_t>(kp & (kQsaRingToks - 1)) * kvh + kv_head;
        const uint4 kw = load_vec<uint4>(
            static_cast<const __half*>(cache.ring_k) + rslot * kD + lane * 8);
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kw.z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kw.w));
        s_k[warp][0 * 32 + lane] = k0.x; s_k[warp][1 * 32 + lane] = k0.y;
        s_k[warp][2 * 32 + lane] = k1.x; s_k[warp][3 * 32 + lane] = k1.y;
        s_k[warp][4 * 32 + lane] = k2.x; s_k[warp][5 * 32 + lane] = k2.y;
        s_k[warp][6 * 32 + lane] = k3.x; s_k[warp][7 * 32 + lane] = k3.y;

        const uint4 vw = load_vec<uint4>(
            static_cast<const __half*>(cache.ring_v) + rslot * kD + lane * 8);
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vw.y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vw.z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vw.w));
        s_v[warp][0 * 32 + lane] = v0.x; s_v[warp][1 * 32 + lane] = v0.y;
        s_v[warp][2 * 32 + lane] = v1.x; s_v[warp][3 * 32 + lane] = v1.y;
        s_v[warp][4 * 32 + lane] = v2.x; s_v[warp][5 * 32 + lane] = v2.y;
        s_v[warp][6 * 32 + lane] = v3.x; s_v[warp][7 * 32 + lane] = v3.y;
      } else {
        const int tile = kp >> 4;
        if (tile != cached_bms_tile) {
          const int phys_tile = Paged ? cache.tile_to_slot[tile] : tile;
          cached_phys_tile = phys_tile;
          cached_bms_tile = tile;
          if (!Paged || phys_tile >= 0) {
            const std::int64_t tslot = static_cast<std::int64_t>(phys_tile) * kvh + kv_head;
            bms_load_256_tc(cached_bms_k, tslot, lane, cache.bms_k);
            bms_load_256_tc(cached_bms_v, tslot, lane, cache.bms_v);
            if (is_ld2 && cache.anchor_bms_k != nullptr && cache.anchor_bms_v != nullptr) {
              float akm[8], avm[8];
              bms_load_256_tc(akm, tslot, lane, cache.anchor_bms_k);
              bms_load_256_tc(avm, tslot, lane, cache.anchor_bms_v);
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                cached_bms_k[i] += akm[i];
                cached_bms_v[i] += avm[i];
              }
            }
          }
        }
        if (Paged && cached_phys_tile < 0) {
          ok = false;
        } else {
          const std::int64_t slot =
              Paged ? (static_cast<std::int64_t>((cached_phys_tile << 4) | (kp & 15)) * kvh +
                       kv_head)
                    : (static_cast<std::int64_t>(kp) * kvh + kv_head);
          if (is_ld2) {
            const float ask = __half2float(static_cast<const __half*>(cache.anchor_k_scale)[slot]);
            const float rsk = __half2float(static_cast<const __half*>(cache.k_scale)[slot]);
            const std::uint32_t ak4 = load_vec<std::uint32_t>(
                static_cast<const std::uint8_t*>(cache.anchor_k) + slot * (kD / 2) + lane * 4);
            const std::uint16_t rk2 = load_vec<std::uint16_t>(
                static_cast<const std::uint8_t*>(cache.k) + slot * (kD / 4) + lane * 2);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const std::uint8_t ab = static_cast<std::uint8_t>((ak4 >> (8 * b)) & 0xFFu);
              const int r0 = (rk2 >> (4 * b)) & 3;
              const int r1 = (rk2 >> (4 * b + 2)) & 3;
              s_k[warp][(2 * b + 0) * 32 + lane] =
                  cached_bms_k[2 * b + 0] + ask * tq4_lookup_tc(my_tq4_c, ab & 0x0Fu) +
                  rsk * ld2_dequantize_tc(r0);
              s_k[warp][(2 * b + 1) * 32 + lane] =
                  cached_bms_k[2 * b + 1] + ask * tq4_lookup_tc(my_tq4_c, ab >> 4) +
                  rsk * ld2_dequantize_tc(r1);
            }
            const float asv = __half2float(static_cast<const __half*>(cache.anchor_v_scale)[slot]);
            const float rsv = __half2float(static_cast<const __half*>(cache.v_scale)[slot]);
            const std::uint32_t av4 = load_vec<std::uint32_t>(
                static_cast<const std::uint8_t*>(cache.anchor_v) + slot * (kD / 2) + lane * 4);
            const std::uint16_t rv2 = load_vec<std::uint16_t>(
                static_cast<const std::uint8_t*>(cache.v) + slot * (kD / 4) + lane * 2);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const std::uint8_t ab = static_cast<std::uint8_t>((av4 >> (8 * b)) & 0xFFu);
              const int r0 = (rv2 >> (4 * b)) & 3;
              const int r1 = (rv2 >> (4 * b + 2)) & 3;
              s_v[warp][(2 * b + 0) * 32 + lane] =
                  cached_bms_v[2 * b + 0] + asv * tq4_lookup_tc(my_tq4_c, ab & 0x0Fu) +
                  rsv * ld2_dequantize_tc(r0);
              s_v[warp][(2 * b + 1) * 32 + lane] =
                  cached_bms_v[2 * b + 1] + asv * tq4_lookup_tc(my_tq4_c, ab >> 4) +
                  rsv * ld2_dequantize_tc(r1);
            }
          } else {
            const float ks = __half2float(static_cast<const __half*>(cache.k_scale)[slot]);
            const std::uint32_t k4 = load_vec<std::uint32_t>(
                static_cast<const std::uint8_t*>(cache.k) + slot * (kD / 2) + lane * 4);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const std::uint8_t byte = static_cast<std::uint8_t>((k4 >> (8 * b)) & 0xFFu);
              s_k[warp][(2 * b + 0) * 32 + lane] =
                  cached_bms_k[2 * b + 0] + ks * tq4_lookup_tc(my_tq4_c, byte & 0x0Fu);
              s_k[warp][(2 * b + 1) * 32 + lane] =
                  cached_bms_k[2 * b + 1] + ks * tq4_lookup_tc(my_tq4_c, byte >> 4);
            }
            const float vs = __half2float(static_cast<const __half*>(cache.v_scale)[slot]);
            const std::uint32_t v4 = load_vec<std::uint32_t>(
                static_cast<const std::uint8_t*>(cache.v) + slot * (kD / 2) + lane * 4);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const std::uint8_t byte = static_cast<std::uint8_t>((v4 >> (8 * b)) & 0xFFu);
              s_v[warp][(2 * b + 0) * 32 + lane] =
                  cached_bms_v[2 * b + 0] + vs * tq4_lookup_tc(my_tq4_c, byte & 0x0Fu);
              s_v[warp][(2 * b + 1) * 32 + lane] =
                  cached_bms_v[2 * b + 1] + vs * tq4_lookup_tc(my_tq4_c, byte >> 4);
            }
          }
        }
      }
      if (lane == 0) s_valid[warp] = ok ? 1 : 0;
    } else if (lane == 0) {
      s_valid[warp] = 0;
    }
    __syncthreads();

    if (active_q) {
      float dots[kTile];
      float m_tile = m_max;
#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        if (s_valid[j]) {
          float dot = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot = fmaf(qv[i], s_k[j][i * 32 + lane], dot);
          }
          dot = warp_sum(dot);
          dots[j] = dot;
          m_tile = fmaxf(m_tile, dot);
        }
      }
      const float alpha = (l_sum > 0.f) ? exp2f(m_max - m_tile) : 0.f;
      l_sum *= alpha;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] *= alpha;
      m_max = m_tile;

#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        if (s_valid[j]) {
          const float pj = exp2f(dots[j] - m_max);
          l_sum += pj;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(pj, s_v[j][i * 32 + lane], acc[i]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (!active_q) return;

  if constexpr (SplitK) {
    const std::int64_t base =
        (static_cast<std::int64_t>(token) * kvh + kv_head) * splits + split_id;
    float* dst_o = part_o + (base * group + warp) * kD + lane * 8;
    store_vec(dst_o, make_float4(acc[0], acc[1], acc[2], acc[3]));
    store_vec(dst_o + 4, make_float4(acc[4], acc[5], acc[6], acc[7]));
    if (lane == 0) {
      store_vec(part_ml + (base * group + warp) * 2, make_float2(m_max, l_sum));
    }
  } else {
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
    fwht_warp_256(acc);
    const int d0 = lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = apply_rademacher_sign_tc(acc[i], d0 + i);
    __nv_bfloat16* dst = out + (static_cast<std::int64_t>(token) * q_heads + head) * kD + d0;
    if (gated && qkv != nullptr) {
      const uint4 graw = load_vec<uint4>(
          qkv + static_cast<std::int64_t>(token) * qkv_ld + head * 2 * kD + kD + d0);
      const float2 g0 = bf16x2_to_float2(graw.x);
      const float2 g1 = bf16x2_to_float2(graw.y);
      const float2 g2 = bf16x2_to_float2(graw.z);
      const float2 g3 = bf16x2_to_float2(graw.w);
      const uint4 packed = make_uint4(
          pack_bf16x2(acc[0] * sigmoid_f(g0.x), acc[1] * sigmoid_f(g0.y)),
          pack_bf16x2(acc[2] * sigmoid_f(g1.x), acc[3] * sigmoid_f(g1.y)),
          pack_bf16x2(acc[4] * sigmoid_f(g2.x), acc[5] * sigmoid_f(g2.y)),
          pack_bf16x2(acc[6] * sigmoid_f(g3.x), acc[7] * sigmoid_f(g3.y)));
      store_vec(dst, packed);
    } else {
      const uint4 packed = make_uint4(
          pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
          pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
      store_vec(dst, packed);
    }
  }
}

void launch_k4v4_gqa(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                     const std::int32_t* positions, const std::int32_t* selected,
                     const std::int32_t* counts, std::int32_t T, const QsaGeom& geom,
                     __nv_bfloat16* out, cudaStream_t stream, void* workspace,
                     std::size_t workspace_bytes, std::int32_t sealed_end_pos) {
  const int group = geom.q_heads / geom.kv_heads;
  const int qkv_ld = geom.qkv_rows();
  const bool paged = (cache.tile_to_slot != nullptr);

  std::int32_t splits = qsa_attention_splits(T);
  const std::size_t units =
      static_cast<std::size_t>(T) * static_cast<std::size_t>(geom.q_heads) *
      static_cast<std::size_t>(splits);
  const std::size_t need_bytes = units * static_cast<std::size_t>(kD + 2) * sizeof(float);
  if (workspace == nullptr || workspace_bytes < need_bytes) splits = 1;

  if (splits > 1) {
    auto* part_o = static_cast<float*>(workspace);
    auto* part_ml = part_o + units * kD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(geom.kv_heads),
                    static_cast<unsigned>(splits));
    if (paged) {
      qsa_attention_gqa_k4v4_kernel<true, true><<<grid, 256, 0, stream>>>(
          cache, q, qkv, positions, selected, counts, T, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, splits, part_o,
          part_ml, out, sealed_end_pos);
    } else {
      qsa_attention_gqa_k4v4_kernel<true, false><<<grid, 256, 0, stream>>>(
          cache, q, qkv, positions, selected, counts, T, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, splits, part_o,
          part_ml, out, sealed_end_pos);
    }
    qsa_attention_merge_kernel<model::KvFormat::K4V4>
        <<<static_cast<unsigned>(T * geom.q_heads), kD, 0, stream>>>(
            part_o, part_ml, geom.q_heads, geom.kv_heads, group, qkv_ld, geom.attn_output_gate,
            splits, qkv, out);
  } else {
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(geom.kv_heads), 1u);
    if (paged) {
      qsa_attention_gqa_k4v4_kernel<false, true><<<grid, 256, 0, stream>>>(
          cache, q, qkv, positions, selected, counts, T, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, 1, nullptr, nullptr,
          out, sealed_end_pos);
    } else {
      qsa_attention_gqa_k4v4_kernel<false, false><<<grid, 256, 0, stream>>>(
          cache, q, qkv, positions, selected, counts, T, geom.q_heads, group, qkv_ld,
          geom.indexer_block, geom.indexer_top_blocks, geom.attn_output_gate, 1, nullptr, nullptr,
          out, sealed_end_pos);
    }
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::int32_t qsa_attention_splits(std::int32_t T) noexcept {
  if (T <= 0 || T > kSplitTokenLimit) return 1;
  const std::int32_t sms = current_device_sm_count_tc();
  const std::int32_t want = std::max<std::int32_t>(1, sms / T);
  return std::clamp<std::int32_t>(want, 1, kMaxSplits);
}

std::size_t qsa_attention_workspace_bytes(std::int32_t max_tokens, std::int32_t q_heads,
                                          std::int32_t head_dim) noexcept {
  if (max_tokens <= 0 || q_heads <= 0 || head_dim <= 0) return 0;
  std::size_t bytes = 0;
  const std::int32_t lim = std::min(max_tokens, kSplitTokenLimit);
  for (std::int32_t t = 1; t <= lim; ++t) {
    const std::int32_t sp = qsa_attention_splits(t);
    if (sp > 1) {
      const std::size_t units = static_cast<std::size_t>(t) * q_heads * sp;
      bytes = std::max(bytes, units * static_cast<std::size_t>(head_dim + 2) * sizeof(float));
    }
  }
  return bytes;
}

namespace detail {

bool try_launch_qsa_attention_tc(const QsaKvCache& cache, const __nv_bfloat16* q,
                                 const __nv_bfloat16* qkv, const std::int32_t* positions,
                                 const std::int32_t* selected, const std::int32_t* counts,
                                 std::int32_t T, const QsaGeom& geom, __nv_bfloat16* out,
                                 cudaStream_t stream, void* workspace, std::size_t workspace_bytes,
                                 std::int32_t first_pos, std::int32_t sealed_end_pos) {
  if (geom.head_dim != kD || geom.kv_heads <= 0 || geom.q_heads <= 0 ||
      (geom.q_heads % geom.kv_heads) != 0) {
    return false;
  }
  const int group = geom.q_heads / geom.kv_heads;
  if (group > 16) return false;
  if (cache.format == model::KvFormat::K4V4) {
    if (group > 8) return false;
    launch_k4v4_gqa(cache, q, qkv, positions, selected, counts, T, geom, out, stream, workspace,
                    workspace_bytes, sealed_end_pos);
    return true;
  }
  if (current_device_sm_tc() < 80) {
    if (group > 8) return false;
    if (cache.format == model::KvFormat::BF16) {
      launch_sm75_fmt<model::KvFormat::BF16>(cache, q, qkv, positions, selected, counts, T, geom,
                                             out, stream, workspace, workspace_bytes);
      return true;
    }
    if (cache.format == model::KvFormat::K8V8) {
      launch_sm75_fmt<model::KvFormat::K8V8>(cache, q, qkv, positions, selected, counts, T, geom,
                                             out, stream, workspace, workspace_bytes);
      return true;
    }
    if (cache.format == model::KvFormat::K8V4) {
      launch_sm75_fmt<model::KvFormat::K8V4>(cache, q, qkv, positions, selected, counts, T, geom,
                                             out, stream, workspace, workspace_bytes);
      return true;
    }
    return false;
  }

  if (cache.format == model::KvFormat::BF16) {
    launch_tc_fmt<model::KvFormat::BF16>(cache, q, qkv, positions, selected, counts, T, geom, out,
                                         stream, workspace, workspace_bytes, first_pos);
    return true;
  }
  if (cache.format == model::KvFormat::K8V8) {
    launch_tc_fmt<model::KvFormat::K8V8>(cache, q, qkv, positions, selected, counts, T, geom, out,
                                         stream, workspace, workspace_bytes, first_pos);
    return true;
  }
  if (cache.format == model::KvFormat::K8V4) {
    launch_tc_fmt<model::KvFormat::K8V4>(cache, q, qkv, positions, selected, counts, T, geom, out,
                                         stream, workspace, workspace_bytes, first_pos);
    return true;
  }
  return false;
}

}  // namespace detail
}  // namespace qwunner::kernels
