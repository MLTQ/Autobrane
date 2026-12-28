#include "kernels/attn/attn.h"

#include "core/mask_cuda_check.h"
#include "kernels/common/quant_codecs.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace mask::kernels {
namespace {

constexpr std::uint32_t kAttnWarps = 8u;
constexpr std::uint32_t kAttnQfWords = 8u * 32u * 4u;  // 1024 uint32 = 4096 B per plane (hi/lo)
constexpr float kInvSqrt128 = 0.08838834764831845f;

// ---------------------------------------------------------------------------------------------
// Warp helpers & KV codecs (exact Q4_GS32_ZPF16, FP8, BF16)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_min(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ std::int32_t warp_reduce_sum_i(std::int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
#endif
}

__device__ __forceinline__ float warp_reduce_max_nonneg(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
#endif
}

__device__ __forceinline__ float sigmoid_f(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ld_parts_f(const float* base, std::uint64_t seg_stride,
                                            std::uint32_t n_seg, std::uint64_t idx) {
  float s = base[idx];
  for (std::uint32_t seg = 1u; seg < n_seg; ++seg) {
    s += base[seg * seg_stride + idx];
  }
  return s;
}

__device__ __forceinline__ void ld8_parts_f(const float* base, std::uint64_t seg_stride,
                                            std::uint32_t n_seg, std::uint64_t idx, float o[8]) {
  const float4 a = reinterpret_cast<const float4*>(base + idx)[0];
  const float4 b = reinterpret_cast<const float4*>(base + idx)[1];
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
  o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
  for (std::uint32_t seg = 1u; seg < n_seg; ++seg) {
    const float4 pa = reinterpret_cast<const float4*>(base + seg * seg_stride + idx)[0];
    const float4 pb = reinterpret_cast<const float4*>(base + seg * seg_stride + idx)[1];
    o[0] += pa.x; o[1] += pa.y; o[2] += pa.z; o[3] += pa.w;
    o[4] += pb.x; o[5] += pb.y; o[6] += pb.z; o[7] += pb.w;
  }
}

__device__ __forceinline__ void store_head_bf16(
    __nv_bfloat16* dst_head, float v0, float v1, float v2, float v3, int lane) {
  dst_head[lane] = __float2bfloat16(v0);
  dst_head[lane + 32] = __float2bfloat16(v1);
  dst_head[lane + 64] = __float2bfloat16(v2);
  dst_head[lane + 96] = __float2bfloat16(v3);
}

__device__ __forceinline__ void store_head_q4_gs32(
    std::uint8_t* dst_head, float v0, float v1, float v2, float v3, int lane) {
  float vals[4] = {v0, v1, v2, v3};
  __half* scales = reinterpret_cast<__half*>(dst_head + 64);
  __half* offsets = reinterpret_cast<__half*>(dst_head + 72);

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float v = vals[g];
    const float lo = warp_reduce_min(v);
    const float hi = warp_reduce_max(v);
    const float span = (hi - lo > 0.0f) ? (hi - lo) : fabsf(hi);
    const __half sc_h = __float2half(fmaxf(span / 15.0f, 5.960464477539063e-8f));
    const float sc = __half2float(sc_h);
    const __half off_h = __float2half(lo / sc);
    const float off = __half2float(off_h);
    float qf = nearbyintf(v / sc - off);
    qf = fminf(15.0f, fmaxf(0.0f, qf));
    const std::uint32_t q = static_cast<std::uint32_t>(qf);
    const std::uint32_t q_neighbor = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
      dst_head[g * 16 + (lane >> 1)] = static_cast<std::uint8_t>(q | (q_neighbor << 4));
    }
    if (lane == 0) {
      scales[g] = sc_h;
      offsets[g] = off_h;
    }
  }
}

__device__ __forceinline__ void store_head_fp8_gs32(
    std::uint8_t* dst_head, float v0, float v1, float v2, float v3, int lane) {
  float vals[4] = {v0, v1, v2, v3};
  __half* scales = reinterpret_cast<__half*>(dst_head + 128);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float v = vals[g];
    const float amax = warp_reduce_max(fabsf(v));
    const __half sc_h = __float2half(fmaxf(amax / 448.0f, 5.960464477539063e-8f));
    const float sc = __half2float(sc_h);
    dst_head[g * 32 + lane] = float_to_fp8_e4m3fn(v / sc);
    if (lane == 0) scales[g] = sc_h;
  }
}

__device__ __forceinline__ void apply_rope_pair(float& a, float& b, float angle) {
  float s, c;
  __sincosf(angle, &s, &c);
  const float na = a * c - b * s;
  const float nb = b * c + a * s;
  a = na;
  b = nb;
}

// ---------------------------------------------------------------------------------------------
// Tensor-Core MMA Primitives
//   - mma_f16: FP16 MMA (sm_80+ m16n8k16, sm_75 2x m16n8k8) used by GQA16 FlashDecoding
//   - mma_mq:  Native BF16 MMA on sm_80+ (zero BF16->FP16 cast & no FP16 underflow!),
//              FP16 2x m16n8k8 on sm_75, used by Multi-Query Shared-KV FlashAttention!
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_f16(float c[4], std::uint32_t a0, std::uint32_t a1,
                                        std::uint32_t a2, std::uint32_t a3,
                                        std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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

__device__ __forceinline__ void mma_mq(float c[4], std::uint32_t a0, std::uint32_t a1,
                                       std::uint32_t a2, std::uint32_t a3,
                                       std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  mma_f16(c, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ std::uint32_t pack_h2(float lo, float hi) {
  return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
         (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

__device__ __forceinline__ std::uint32_t pack_mq2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint32_t q;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(q) : "f"(hi), "f"(lo));
  return q;
#else
  return pack_h2(lo, hi);
#endif
}

__device__ __forceinline__ void split_h(float x, float& hi, float& lo) {
  hi = __half2float(__float2half_rn(x));
  lo = x - hi;
}

__device__ __forceinline__ void split_mq(float x, float& hi, float& lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  hi = __bfloat162float(__float2bfloat16_rn(x));
  lo = x - hi;
#else
  split_h(x, hi, lo);
#endif
}

__device__ __forceinline__ float bf16_u16_to_f32(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using MqElem = __nv_bfloat16;
__device__ __forceinline__ MqElem f32_to_mq(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ void cp_async16_pred(void* dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                   "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit_mq() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait0_mq() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
#else
using MqElem = __half;
__device__ __forceinline__ MqElem f32_to_mq(float x) { return __float2half_rn(x); }
#endif

// ---------------------------------------------------------------------------------------------
// Legacy QK-norm + RoPE + KV Store kernel (BF16 inputs)
// ---------------------------------------------------------------------------------------------

__global__ void muse_qk_norm_rope_store_kv_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    KvCacheMode mode,
    bool is_sliding,
    int capacity,
    int T, int pos0, int n_q_heads, int n_kv_heads,
    float rms_eps, float qk_scale_factor, float rope_theta) {
  const int t = static_cast<int>(blockIdx.x);
  const int h_idx = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int pos = pos0 + t;

  if (h_idx < n_q_heads) {
    __nv_bfloat16* qh = Q + (static_cast<std::size_t>(t) * n_q_heads + h_idx) * 128;
    float v0 = __bfloat162float(qh[lane]);
    float v1 = __bfloat162float(qh[lane + 32]);
    float v2 = __bfloat162float(qh[lane + 64]);
    float v3 = __bfloat162float(qh[lane + 96]);

    const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
    v0 = __bfloat162float(__float2bfloat16(v0 * inv_rms)) * qk_scale_factor;
    v1 = __bfloat162float(__float2bfloat16(v1 * inv_rms)) * qk_scale_factor;
    v2 = __bfloat162float(__float2bfloat16(v2 * inv_rms)) * qk_scale_factor;
    v3 = __bfloat162float(__float2bfloat16(v3 * inv_rms)) * qk_scale_factor;

    if (rope_theta > 0.0f) {
      const float freq0 = powf(rope_theta, -static_cast<float>(2 * lane) / 128.0f);
      const float freq1 = powf(rope_theta, -static_cast<float>(2 * (lane + 32)) / 128.0f);
      apply_rope_pair(v0, v2, static_cast<float>(pos) * freq0);
      apply_rope_pair(v1, v3, static_cast<float>(pos) * freq1);
    }

    store_head_bf16(qh, v0, v1, v2, v3, lane);
  } else {
    const int kvh = h_idx - n_q_heads;
    __nv_bfloat16* kh = K + (static_cast<std::size_t>(t) * n_kv_heads + kvh) * 128;
    const __nv_bfloat16* vh = V + (static_cast<std::size_t>(t) * n_kv_heads + kvh) * 128;

    float k0 = __bfloat162float(kh[lane]);
    float k1 = __bfloat162float(kh[lane + 32]);
    float k2 = __bfloat162float(kh[lane + 64]);
    float k3 = __bfloat162float(kh[lane + 96]);

    const float ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
    k0 = __bfloat162float(__float2bfloat16(k0 * inv_rms));
    k1 = __bfloat162float(__float2bfloat16(k1 * inv_rms));
    k2 = __bfloat162float(__float2bfloat16(k2 * inv_rms));
    k3 = __bfloat162float(__float2bfloat16(k3 * inv_rms));

    if (rope_theta > 0.0f) {
      const float freq0 = powf(rope_theta, -static_cast<float>(2 * lane) / 128.0f);
      const float freq1 = powf(rope_theta, -static_cast<float>(2 * (lane + 32)) / 128.0f);
      apply_rope_pair(k0, k2, static_cast<float>(pos) * freq0);
      apply_rope_pair(k1, k3, static_cast<float>(pos) * freq1);
    }

    store_head_bf16(kh, k0, k1, k2, k3, lane);

    const float vv0 = __bfloat162float(vh[lane]);
    const float vv1 = __bfloat162float(vh[lane + 32]);
    const float vv2 = __bfloat162float(vh[lane + 64]);
    const float vv3 = __bfloat162float(vh[lane + 96]);

    const int slot = is_sliding ? (pos % capacity) : pos;
    const std::size_t head_slot = static_cast<std::size_t>(slot) * n_kv_heads + kvh;

    if (mode == KvCacheMode::BF16 || is_sliding) {
      store_head_bf16(static_cast<__nv_bfloat16*>(k_cache) + head_slot * 128, k0, k1, k2, k3, lane);
      store_head_bf16(static_cast<__nv_bfloat16*>(v_cache) + head_slot * 128, vv0, vv1, vv2, vv3, lane);
    } else if (mode == KvCacheMode::FP8) {
      store_head_fp8_gs32(static_cast<std::uint8_t*>(k_cache) + head_slot * kKvHeadBytesFP8,
                          k0, k1, k2, k3, lane);
      store_head_fp8_gs32(static_cast<std::uint8_t*>(v_cache) + head_slot * kKvHeadBytesFP8,
                          vv0, vv1, vv2, vv3, lane);
    } else {
      store_head_q4_gs32(static_cast<std::uint8_t*>(k_cache) + head_slot * kKvHeadBytesQ4,
                         k0, k1, k2, k3, lane);
      store_head_q4_gs32(static_cast<std::uint8_t*>(v_cache) + head_slot * kKvHeadBytesQ4,
                         vv0, vv1, vv2, vv3, lane);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Graph-Safe KV Store from FP32 Split-K Projection Output (supports BF16/FP8/Q4, Tree, & DynGuard)
// ---------------------------------------------------------------------------------------------

struct KvStoreFromYArgs {
  const StepState* step;
  const TreeState* tree;
  const float* y;
  const __nv_bfloat16* k_norm_w;
  const float* rope_freq;
  void* k_dst;
  void* v_dst;
  std::uint64_t y_seg_stride;
  std::uint32_t y_seg;
  std::uint32_t y_stride;
  std::uint32_t k_off;
  std::uint32_t v_off;
  std::uint32_t n_kv_heads;
  std::uint32_t capacity;
  KvCacheMode mode;
  std::uint8_t is_sliding;
  std::uint8_t write_node_slot;
  std::uint8_t dynamic_ntok_guard;
  float rms_eps;
};

__global__ void __launch_bounds__(32) muse_kv_store_from_y_kernel(KvStoreFromYArgs a) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (a.dynamic_ntok_guard != 0u && t >= a.step->n_tok) return;
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint32_t pos =
      a.step->pos0 + ((a.tree != nullptr) ? static_cast<std::uint32_t>(a.tree->depth[t]) : t);

  const std::uint64_t base = static_cast<std::uint64_t>(t) * a.y_stride + kvh * 128u;
  float k0 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.k_off + lane);
  float k1 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.k_off + lane + 32);
  float k2 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.k_off + lane + 64);
  float k3 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.k_off + lane + 96);

  const float ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + a.rms_eps);
  if (a.k_norm_w == nullptr) {
    k0 = __bfloat162float(__float2bfloat16(k0 * inv_rms));
    k1 = __bfloat162float(__float2bfloat16(k1 * inv_rms));
    k2 = __bfloat162float(__float2bfloat16(k2 * inv_rms));
    k3 = __bfloat162float(__float2bfloat16(k3 * inv_rms));
  } else {
    k0 = k0 * inv_rms * __bfloat162float(a.k_norm_w[lane]);
    k1 = k1 * inv_rms * __bfloat162float(a.k_norm_w[lane + 32]);
    k2 = k2 * inv_rms * __bfloat162float(a.k_norm_w[lane + 64]);
    k3 = k3 * inv_rms * __bfloat162float(a.k_norm_w[lane + 96]);
  }

  if (a.rope_freq != nullptr) {
    const float pf = static_cast<float>(pos);
    apply_rope_pair(k0, k2, pf * a.rope_freq[lane]);
    apply_rope_pair(k1, k3, pf * a.rope_freq[lane + 32]);
  }

  const float v0 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.v_off + lane);
  const float v1 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.v_off + lane + 32);
  const float v2 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.v_off + lane + 64);
  const float v3 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + a.v_off + lane + 96);

  const std::uint32_t slot =
      a.write_node_slot ? t : (a.is_sliding ? (pos % a.capacity) : pos);
  const std::size_t head_slot = static_cast<std::size_t>(slot) * a.n_kv_heads + kvh;

  if (a.is_sliding || a.mode == KvCacheMode::BF16) {
    store_head_bf16(static_cast<__nv_bfloat16*>(a.k_dst) + head_slot * 128, k0, k1, k2, k3, lane);
    store_head_bf16(static_cast<__nv_bfloat16*>(a.v_dst) + head_slot * 128, v0, v1, v2, v3, lane);
  } else if (a.mode == KvCacheMode::FP8) {
    store_head_fp8_gs32(static_cast<std::uint8_t*>(a.k_dst) + head_slot * kKvHeadBytesFP8,
                        k0, k1, k2, k3, lane);
    store_head_fp8_gs32(static_cast<std::uint8_t*>(a.v_dst) + head_slot * kKvHeadBytesFP8,
                        v0, v1, v2, v3, lane);
  } else {
    store_head_q4_gs32(static_cast<std::uint8_t*>(a.k_dst) + head_slot * kKvHeadBytesQ4,
                       k0, k1, k2, k3, lane);
    store_head_q4_gs32(static_cast<std::uint8_t*>(a.v_dst) + head_slot * kKvHeadBytesQ4,
                       v0, v1, v2, v3, lane);
  }
}

// ---------------------------------------------------------------------------------------------
// One-Shot Global Q4 / FP8 -> BF16 KV Expansion for Wide Prefill (Strata `expand` trick!)
// ---------------------------------------------------------------------------------------------

template <int MODE_INT>
__global__ void muse_kv_expand_to_bf16_kernel(
    const void* __restrict__ src_k,
    const void* __restrict__ src_v,
    const StepState* __restrict__ step,
    std::uint32_t static_total,
    std::uint32_t n_new_tok,
    std::uint32_t n_kv_heads,
    __nv_bfloat16* __restrict__ dst_k,
    __nv_bfloat16* __restrict__ dst_v) {
  const std::uint32_t total_tok = (step != nullptr) ? (step->pos0 + n_new_tok) : static_total;
  const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t total_chunks = static_cast<std::uint64_t>(total_tok) * n_kv_heads * 16u;
  if (idx >= total_chunks) return;

  const std::uint64_t head_slot = idx >> 4;
  const std::uint32_t chunk = static_cast<std::uint32_t>(idx & 15u);  // 0..15 (8 dims each)
  const std::uint32_t g = chunk >> 2;                                 // 0..3 (32 dims/group)
  const std::uint32_t sub = chunk & 3u;                               // 0..3 (8 dims/sub)

  auto decode8_bf16 = [&](const void* buf) -> uint4 {
    const auto* base = static_cast<const std::uint8_t*>(buf);
    uint4 out;
    std::uint32_t* w = reinterpret_cast<std::uint32_t*>(&out);
    if constexpr (MODE_INT == 1) {
      // FP8: 136 B/head (8-byte aligned!) -> load uint2 (8 bytes)
      const std::uint8_t* hp = base + head_slot * kKvHeadBytesFP8;
      const float sc = __half2float(reinterpret_cast<const __half*>(hp + 128)[g]);
      const uint2 raw = *reinterpret_cast<const uint2*>(hp + g * 32u + sub * 8u);
      const std::uint32_t ws[2] = {raw.x, raw.y};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float f0 = fp8_e4m3fn_to_float(ws[i] & 0xFFu) * sc;
        const float f1 = fp8_e4m3fn_to_float((ws[i] >> 8) & 0xFFu) * sc;
        const float f2 = fp8_e4m3fn_to_float((ws[i] >> 16) & 0xFFu) * sc;
        const float f3 = fp8_e4m3fn_to_float(ws[i] >> 24) * sc;
        w[2 * i + 0] = static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f0))) |
                       (static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f1))) << 16);
        w[2 * i + 1] = static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f2))) |
                       (static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f3))) << 16);
      }
    } else {
      // Q4_GS32_ZPF16: 80 B/head -> load 4 bytes (8 nibbles) + scale + offset
      const std::uint8_t* hp = base + head_slot * kKvHeadBytesQ4;
      const float sc = __half2float(reinterpret_cast<const __half*>(hp + 64)[g]);
      const float off = __half2float(reinterpret_cast<const __half*>(hp + 72)[g]);
      const std::uint32_t pack = *reinterpret_cast<const std::uint32_t*>(hp + g * 16u + sub * 4u);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float f0 = (static_cast<float>((pack >> (8 * i)) & 0xFu) + off) * sc;
        const float f1 = (static_cast<float>((pack >> (8 * i + 4)) & 0xFu) + off) * sc;
        w[i] = static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f0))) |
               (static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f1))) << 16);
      }
    }
    return out;
  };

  reinterpret_cast<uint4*>(dst_k)[idx] = decode8_bf16(src_k);
  reinterpret_cast<uint4*>(dst_v)[idx] = decode8_bf16(src_v);
}

// ---------------------------------------------------------------------------------------------
// Shared Kernel Parameter Struct + KV Pointer Resolver
// ---------------------------------------------------------------------------------------------

struct AttnKernelParams {
  const StepState* step;
  const TreeState* tree;
  const float* y;
  const __nv_bfloat16* q_bf16;
  const __nv_bfloat16* q_norm_w;
  const float* rope_freq;
  const void* kv_k;
  const void* kv_v;
  const void* node_k;
  const void* node_v;
  float* part;
  std::uint64_t y_seg_stride;
  std::uint32_t y_seg;
  std::uint32_t y_stride;
  std::uint32_t q_off;
  std::uint32_t pos0_static;
  std::uint32_t n_tok;
  std::uint32_t n_q_heads;
  std::uint32_t n_kv_heads;
  std::uint32_t capacity;
  std::uint32_t window;
  std::uint32_t causal;
  std::uint32_t tpc;
  std::uint32_t n_slice;
  std::uint32_t spc;
  std::uint8_t is_sliding;
  std::uint8_t use_node_block_kv;
  float rms_eps;
  float qk_scale_factor;
};

template <int MODE_INT>
__device__ __forceinline__ const std::uint8_t* resolve_kv_head_ptr(
    const void* kv_buf, const void* node_buf,
    std::uint32_t key, std::uint32_t pos0, std::uint32_t kvh, std::uint32_t n_kv_heads,
    std::uint32_t capacity, bool is_sliding, bool is_tree, bool use_node_block,
    const TreeState* tree, std::uint32_t t0) {
  constexpr std::size_t kHeadB =
      (MODE_INT == 0) ? kKvHeadBytesBF16 : ((MODE_INT == 1) ? kKvHeadBytesFP8 : kKvHeadBytesQ4);
  if (key >= pos0) {
    if (is_tree) {
      const std::uint32_t node = tree->anc[t0][key - pos0];
      return static_cast<const std::uint8_t*>(node_buf) +
             (static_cast<std::size_t>(node) * n_kv_heads + kvh) * kHeadB;
    }
    if (use_node_block) {
      const std::uint32_t b = key - pos0;
      return static_cast<const std::uint8_t*>(node_buf) +
             (static_cast<std::size_t>(b) * n_kv_heads + kvh) * kHeadB;
    }
  }
  const std::uint32_t slot = is_sliding ? (key % capacity) : key;
  return static_cast<const std::uint8_t*>(kv_buf) +
         (static_cast<std::size_t>(slot) * n_kv_heads + kvh) * kHeadB;
}

// Direct KV head resolver for Multi-Query Shared-KV Attention (node slots map 1:1 to `key - pos0`!).
template <int MODE_INT>
__device__ __forceinline__ const std::uint8_t* resolve_mq_kv_ptr(
    const void* kv_buf, const void* node_buf,
    std::uint32_t key, std::uint32_t pos0, std::uint32_t kvh, std::uint32_t n_kv_heads,
    std::uint32_t capacity, bool is_sliding, bool use_node_for_new) {
  constexpr std::size_t kHeadB =
      (MODE_INT == 0) ? kKvHeadBytesBF16 : ((MODE_INT == 1) ? kKvHeadBytesFP8 : kKvHeadBytesQ4);
  if (use_node_for_new && key >= pos0) {
    const std::uint32_t node = key - pos0;
    return static_cast<const std::uint8_t*>(node_buf) +
           (static_cast<std::size_t>(node) * n_kv_heads + kvh) * kHeadB;
  }
  const std::uint32_t slot = is_sliding ? (key % capacity) : key;
  return static_cast<const std::uint8_t*>(kv_buf) +
         (static_cast<std::size_t>(slot) * n_kv_heads + kvh) * kHeadB;
}

// Decode 8 consecutive KV elements at column `col` (multiple of 8) into a uint4 of 8 MqElem!
template <int MODE_INT>
__device__ __forceinline__ uint4 load_8_kv_as_mq(const std::uint8_t* head_ptr, std::uint32_t col) {
  uint4 out;
  std::uint32_t* w = reinterpret_cast<std::uint32_t*>(&out);
  if constexpr (MODE_INT == 0) {
    const uint4 raw = *reinterpret_cast<const uint4*>(head_ptr + col * 2u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return raw;  // Already 8 x BF16!
#else
    const std::uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = pack_h2(bf16_u16_to_f32(ws[i] & 0xFFFFu), bf16_u16_to_f32(ws[i] >> 16));
    }
    return out;
#endif
  } else if constexpr (MODE_INT == 1) {
    // FP8: 136 B/head (8-byte aligned!) -> uint2 load
    const std::uint32_t g = col >> 5;
    const float sc = __half2float(reinterpret_cast<const __half*>(head_ptr + 128)[g]);
    const uint2 raw = *reinterpret_cast<const uint2*>(head_ptr + col);
    const std::uint32_t ws[2] = {raw.x, raw.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      w[2 * i + 0] = pack_mq2(fp8_e4m3fn_to_float(ws[i] & 0xFFu) * sc,
                              fp8_e4m3fn_to_float((ws[i] >> 8) & 0xFFu) * sc);
      w[2 * i + 1] = pack_mq2(fp8_e4m3fn_to_float((ws[i] >> 16) & 0xFFu) * sc,
                              fp8_e4m3fn_to_float(ws[i] >> 24) * sc);
    }
    return out;
  } else {
    // Q4_GS32_ZPF16: 80 B/head -> 4-byte load of 8 nibbles
    const std::uint32_t g = col >> 5;
    const std::uint32_t sub = (col & 31u) >> 3;
    const float sc = __half2float(reinterpret_cast<const __half*>(head_ptr + 64)[g]);
    const float off = __half2float(reinterpret_cast<const __half*>(head_ptr + 72)[g]);
    const std::uint32_t pack = *reinterpret_cast<const std::uint32_t*>(head_ptr + g * 16u + sub * 4u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = (static_cast<float>((pack >> (8 * i)) & 0xFu) + off) * sc;
      const float y = (static_cast<float>((pack >> (8 * i + 4)) & 0xFu) + off) * sc;
      w[i] = pack_mq2(x, y);
    }
    return out;
  }
}

// ---------------------------------------------------------------------------------------------
// NEW #1: Multi-Query Shared-KV FlashAttention (Strata `attn_tile.cuh` + Draft-Tree anc_mask!)
//   - Each warp owns 1 Q head across 16 query tokens (M_tile = 16).
//   - G warps (G=4 or 8) in the same GQA group share ONE 16x128 K/V slab in shared memory!
//   - Cuts KV memory traffic & Q4 dequants by 4x-8x on M=16 verify/tree AND 16x on prefill!
//   - Supports SWA BF16 (with cp.async double-buffering on sm_80+), Global BF16/FP8/Q4_GS32,
//     Draft-Lattice Tree Verification (`anc_mask`), AND DFlash2 bidirectional block attention!
// ---------------------------------------------------------------------------------------------

// Tag type to selectively opt winning instantiations into ptxas's "cutlass" symbol-name scheduling pass.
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

// Measured on sm_89: G == 4 gains +6.1% (BF16, spills 64/52->0/0) and +2.7-2.9% (FP8/Q4, occ 2->3/SM).
template <int MODE_INT, int G, typename PtxasTag = typename ptxas_opt_tag<G == 4>::type>
__global__ void __launch_bounds__(G * 32) muse_attn_mq16_splitkv_kernel(AttnKernelParams a) {
  constexpr bool kUsePipe =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      (MODE_INT == 0 && G <= 8);
#else
      false;
#endif
  constexpr int kStages = kUsePipe ? 2 : 1;

  union SharedBuf {
    MqElem q_tmp[G][16][136];
    struct {
      MqElem k[kStages][16][136];
      MqElem v[kStages][16][136];
    } kv;
  };
  __shared__ __align__(16) SharedBuf sm;

  const std::uint32_t sl = blockIdx.x;
  const std::uint32_t h_blk = blockIdx.y;
  const std::uint32_t q_blk = blockIdx.z;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t rr = lane >> 2;
  const std::uint32_t tig = lane & 3u;

  const std::uint32_t group = a.n_q_heads / a.n_kv_heads;
  const std::uint32_t h = h_blk * G + warp;
  const std::uint32_t kvh = (h_blk * G) / group;
  const std::uint32_t pos0 = (a.step != nullptr) ? a.step->pos0 : a.pos0_static;
  const std::uint32_t t0 = q_blk * 16u;
  const std::uint32_t rows = (t0 < a.n_tok) ? min(16u, a.n_tok - t0) : 0u;
  if (rows == 0u || h >= a.n_q_heads) return;

  const bool is_tree = (a.tree != nullptr);
  const bool is_sliding = (a.is_sliding != 0u);
  const bool use_node = is_tree || (a.use_node_block_kv != 0u);

  // Key range across this 16-token query block
  const std::uint32_t min_p = is_tree ? pos0 : (pos0 + t0);
  const std::uint32_t kmin_cta =
      (a.window != 0u && min_p + 1u > a.window) ? (min_p + 1u - a.window) : 0u;
  const std::uint32_t kmax_cta =
      (is_tree || a.causal == 0u) ? (pos0 + a.n_tok - 1u) : (pos0 + t0 + rows - 1u);

  const std::uint32_t t_first = kmin_cta >> 4;
  const std::uint32_t n_tiles = (kmax_cta >= kmin_cta) ? ((kmax_cta >> 4) - t_first + 1u) : 0u;
  const std::uint32_t run0 =
      t_first + static_cast<std::uint32_t>(static_cast<std::uint64_t>(sl) * n_tiles / a.n_slice);
  const std::uint32_t run1 =
      t_first + static_cast<std::uint32_t>(static_cast<std::uint64_t>(sl + 1u) * n_tiles / a.n_slice);

  auto* mq_part = reinterpret_cast<AttnMqPartial*>(a.part);
  if (run0 >= run1) {
    if (lane < rows) {
      mq_part[((t0 + lane) * a.n_q_heads + h) * a.n_slice + sl].mass = 0.0f;
      mq_part[((t0 + lane) * a.n_q_heads + h) * a.n_slice + sl].peak = -INFINITY;
    }
    return;
  }

  // Step 1: Load & inline Q-norm + qk_scale + RoPE for this warp's 16 query tokens into sm.q_tmp[warp]
  for (std::uint32_t r = 0u; r < rows; ++r) {
    const std::uint32_t tok = t0 + r;
    float v0, v1, v2, v3;
    if (a.y != nullptr) {
      const std::uint64_t base = static_cast<std::uint64_t>(tok) * a.y_stride + a.q_off + h * 128u;
      v0 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane);
      v1 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane + 32u);
      v2 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane + 64u);
      v3 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane + 96u);

      const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + a.rms_eps);
      if (a.q_norm_w == nullptr) {
        v0 = __bfloat162float(__float2bfloat16(v0 * inv_rms)) * a.qk_scale_factor;
        v1 = __bfloat162float(__float2bfloat16(v1 * inv_rms)) * a.qk_scale_factor;
        v2 = __bfloat162float(__float2bfloat16(v2 * inv_rms)) * a.qk_scale_factor;
        v3 = __bfloat162float(__float2bfloat16(v3 * inv_rms)) * a.qk_scale_factor;
      } else {
        v0 = v0 * inv_rms * __bfloat162float(a.q_norm_w[lane]) * a.qk_scale_factor;
        v1 = v1 * inv_rms * __bfloat162float(a.q_norm_w[lane + 32u]) * a.qk_scale_factor;
        v2 = v2 * inv_rms * __bfloat162float(a.q_norm_w[lane + 64u]) * a.qk_scale_factor;
        v3 = v3 * inv_rms * __bfloat162float(a.q_norm_w[lane + 96u]) * a.qk_scale_factor;
      }
      if (a.rope_freq != nullptr) {
        const std::uint32_t qpos =
            is_tree ? (pos0 + static_cast<std::uint32_t>(a.tree->depth[tok])) : (pos0 + tok);
        const float pf = static_cast<float>(qpos);
        apply_rope_pair(v0, v2, pf * a.rope_freq[lane]);
        apply_rope_pair(v1, v3, pf * a.rope_freq[lane + 32u]);
      }
    } else {
      const __nv_bfloat16* qp = a.q_bf16 + (static_cast<std::size_t>(tok) * a.n_q_heads + h) * 128u;
      v0 = __bfloat162float(qp[lane]);
      v1 = __bfloat162float(qp[lane + 32u]);
      v2 = __bfloat162float(qp[lane + 64u]);
      v3 = __bfloat162float(qp[lane + 96u]);
    }
    sm.q_tmp[warp][r][lane] = f32_to_mq(v0);
    sm.q_tmp[warp][r][lane + 32u] = f32_to_mq(v1);
    sm.q_tmp[warp][r][lane + 64u] = f32_to_mq(v2);
    sm.q_tmp[warp][r][lane + 96u] = f32_to_mq(v3);
  }
  __syncwarp();

  // Pull this warp's 16x128 Q fragments into registers `qa[8][4]`!
  std::uint32_t qa[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t col = static_cast<std::uint32_t>(i) * 16u + tig * 2u;
    if (rr < rows) {
      qa[i][0] = *reinterpret_cast<const std::uint32_t*>(&sm.q_tmp[warp][rr][col]);
      qa[i][2] = *reinterpret_cast<const std::uint32_t*>(&sm.q_tmp[warp][rr][col + 8u]);
    } else {
      qa[i][0] = 0u;
      qa[i][2] = 0u;
    }
    if (rr + 8u < rows) {
      qa[i][1] = *reinterpret_cast<const std::uint32_t*>(&sm.q_tmp[warp][rr + 8u][col]);
      qa[i][3] = *reinterpret_cast<const std::uint32_t*>(&sm.q_tmp[warp][rr + 8u][col + 8u]);
    } else {
      qa[i][1] = 0u;
      qa[i][3] = 0u;
    }
  }
  __syncthreads();  // Done reading sm.q_tmp; union now switches to sm.kv!

  // Precompute per-row mask info for rows `rr` (m=0) and `rr+8` (m=1)
  std::uint32_t row_kmin[2], row_kmax[2];
  std::uint64_t row_anc[2] = {0ull, 0ull};
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const std::uint32_t r = rr + static_cast<std::uint32_t>(m) * 8u;
    const std::uint32_t tok = t0 + r;
    if (r >= rows) {
      row_kmin[m] = 1u;
      row_kmax[m] = 0u;
    } else if (is_tree) {
      const std::uint32_t dep_r = static_cast<std::uint32_t>(a.tree->depth[tok]);
      const std::uint32_t qpos = pos0 + dep_r;
      row_kmin[m] = (a.window != 0u && qpos + 1u > a.window) ? (qpos + 1u - a.window) : 0u;
      row_kmax[m] = pos0 + a.n_tok - 1u;
      std::uint64_t mask_r = a.tree->anc_mask[tok];
      if (mask_r == 0ull) {
        for (std::uint32_t d = 0u; d <= dep_r; ++d) {
          mask_r |= (1ull << a.tree->anc[tok][d]);
        }
      }
      row_anc[m] = mask_r;
    } else {
      const std::uint32_t qpos = pos0 + tok;
      row_kmin[m] = (a.window != 0u && qpos + 1u > a.window) ? (qpos + 1u - a.window) : 0u;
      row_kmax[m] = (a.causal != 0u) ? qpos : (pos0 + a.n_tok - 1u);
    }
  }

  float acc[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
  }
  float peak[2] = {-INFINITY, -INFINITY};
  float mass[2] = {0.0f, 0.0f};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  auto stage_bf16_async = [&](std::uint32_t base, int stage) {
#pragma unroll
    for (std::uint32_t u = threadIdx.x; u < 256u; u += static_cast<std::uint32_t>(G) * 32u) {
      const std::uint32_t i = u >> 4;
      const std::uint32_t col = (u & 15u) * 8u;
      const std::uint32_t key = base + i;
      const bool ok = (key >= kmin_cta && key <= kmax_cta);
      const std::uint32_t safe_key = ok ? key : kmin_cta;
      const auto* kp = resolve_mq_kv_ptr<0>(a.kv_k, a.node_k, safe_key, pos0, kvh, a.n_kv_heads,
                                            a.capacity, is_sliding, use_node);
      const auto* vp = resolve_mq_kv_ptr<0>(a.kv_v, a.node_v, safe_key, pos0, kvh, a.n_kv_heads,
                                            a.capacity, is_sliding, use_node);
      cp_async16_pred(&sm.kv.k[stage][i][col], kp + col * 2u, ok ? 16 : 0);
      cp_async16_pred(&sm.kv.v[stage][i][col], vp + col * 2u, ok ? 16 : 0);
    }
    cp_async_commit_mq();
  };
  if constexpr (kUsePipe) {
    stage_bf16_async(run0 * 16u, 0);
  }
#endif

  for (std::uint32_t tile = run0; tile < run1; ++tile) {
    const std::uint32_t base = tile * 16u;
    const int stage = kUsePipe ? static_cast<int>((tile - run0) & 1u) : 0;
    auto& K = sm.kv.k[stage];
    auto& V = sm.kv.v[stage];

    if constexpr (kUsePipe) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      cp_async_wait0_mq();
      __syncthreads();
      if (tile + 1u < run1) stage_bf16_async((tile + 1u) * 16u, stage ^ 1);
#endif
    } else {
      __syncthreads();
#pragma unroll
      for (std::uint32_t u = threadIdx.x; u < 256u; u += static_cast<std::uint32_t>(G) * 32u) {
        const std::uint32_t i = u >> 4;
        const std::uint32_t col = (u & 15u) * 8u;
        const std::uint32_t key = base + i;
        uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
        uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
        if (key >= kmin_cta && key <= kmax_cta) {
          const auto* kp = resolve_mq_kv_ptr<MODE_INT>(
              a.kv_k, a.node_k, key, pos0, kvh, a.n_kv_heads, a.capacity, is_sliding, use_node);
          const auto* vp = resolve_mq_kv_ptr<MODE_INT>(
              a.kv_v, a.node_v, key, pos0, kvh, a.n_kv_heads, a.capacity, is_sliding, use_node);
          kv_k = load_8_kv_as_mq<MODE_INT>(kp, col);
          kv_v = load_8_kv_as_mq<MODE_INT>(vp, col);
        }
        *reinterpret_cast<uint4*>(&K[i][col]) = kv_k;
        *reinterpret_cast<uint4*>(&V[i][col]) = kv_v;
      }
      __syncthreads();
    }

    // 1) S = Q * K^T (16 query rows x 16 keys)
    float z[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t col = static_cast<std::uint32_t>(i) * 16u + tig * 2u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const auto* wp = reinterpret_cast<const std::uint32_t*>(&K[rr + j * 8u][col]);
        mma_mq(z[j], qa[i][0], qa[i][1], qa[i][2], qa[i][3], wp[0], wp[4]);
      }
    }

    // 2) Mask (causal / SWA / Tree anc_mask) + online softmax + two-part probability split
    float old[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      float mx = peak[m];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t at = base + static_cast<std::uint32_t>(j >> 1) * 8u + 2u * tig + (j & 1);
        float& u = z[j >> 1][2 * m + (j & 1)];
        bool ok = (at >= row_kmin[m] && at <= row_kmax[m]);
        if (ok && is_tree && at >= pos0) {
          ok = ((row_anc[m] >> (at - pos0)) & 1ull) != 0ull;
        }
        u = ok ? (u * kInvSqrt128) : -INFINITY;
        mx = fmaxf(mx, u);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const bool active = (mx != -INFINITY);
      old[m] = (active && peak[m] != -INFINITY) ? expf(peak[m] - mx) : 0.0f;
      float den = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float& u = z[j >> 1][2 * m + (j & 1)];
        u = (active && u != -INFINITY) ? expf(u - mx) : 0.0f;
        den += u;
      }
      den += __shfl_xor_sync(0xffffffffu, den, 1);
      den += __shfl_xor_sync(0xffffffffu, den, 2);
      mass[m] = mass[m] * old[m] + den;
      peak[m] = mx;
    }

    std::uint32_t hi[4], lo[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float fa = z[j >> 1][(j & 1) * 2 + 0];
      const float fb = z[j >> 1][(j & 1) * 2 + 1];
      float ha, la, hb, lb;
      split_mq(fa, ha, la);
      split_mq(fb, hb, lb);
      hi[j] = pack_mq2(ha, hb);
      lo[j] = pack_mq2(la, lb);
    }

    // 3) O = O * old + P * V using hardware ldmatrix.m8n8.x2.trans (sm_75+ native!)
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      std::uint32_t vx, vy;
      const std::uint32_t addr =
          static_cast<std::uint32_t>(__cvta_generic_to_shared(&V[lane & 15u][j * 8]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                   : "=r"(vx), "=r"(vy)
                   : "r"(addr));
      acc[j][0] *= old[0];
      acc[j][1] *= old[0];
      acc[j][2] *= old[1];
      acc[j][3] *= old[1];
      mma_mq(acc[j], hi[0], hi[1], hi[2], hi[3], vx, vy);
      mma_mq(acc[j], lo[0], lo[1], lo[2], lo[3], vx, vy);
    }
  }

  // Write per-(tok, head, slice) partial output
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const std::uint32_t r = rr + static_cast<std::uint32_t>(m) * 8u;
    if (r >= rows) continue;
    AttnMqPartial& dst = mq_part[((t0 + r) * a.n_q_heads + h) * a.n_slice + sl];
    if (tig == 0u) {
      dst.peak = peak[m];
      dst.mass = mass[m];
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      dst.y[j * 8 + 2 * tig + 0] = acc[j][m * 2 + 0];
      dst.y[j * 8 + 2 * tig + 1] = acc[j][m * 2 + 1];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// NEW #1B: Short-Context parallel_slab Attention (Strata `attn_parallel.cuh`, sm_80+ 87 KiB smem)
// Splits a 256-key chunk across 16 warps in parallel so short M=16 prompts saturate 82-128 SMs!
// ---------------------------------------------------------------------------------------------

struct ParallelSlabSmem {
  alignas(16) __nv_bfloat16 kv[256][136];
  std::uint32_t weights[16][8][32];
  float mx[16][16], old[16][16], sum[16][16];
};

template <int MODE_INT>
__global__ void __launch_bounds__(512) muse_attn_parallel_slab_kernel(AttnKernelParams a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) char slab_buf[];
  ParallelSlabSmem& s = *reinterpret_cast<ParallelSlabSmem*>(slab_buf);
  const std::uint32_t sl = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t l = threadIdx.x & 31u;
  const std::uint32_t r = l >> 2;
  const std::uint32_t t = l & 3u;

  const std::uint32_t group = a.n_q_heads / a.n_kv_heads;
  const std::uint32_t kvh = h / group;
  const std::uint32_t pos0 = (a.step != nullptr) ? a.step->pos0 : a.pos0_static;
  const bool is_sliding = (a.is_sliding != 0u);
  const std::uint32_t kmin_cta =
      (a.window != 0u && pos0 + 1u > a.window) ? (pos0 + 1u - a.window) : 0u;
  const std::uint32_t start = (kmin_cta & ~255u) + sl * 256u;
  const std::uint32_t end = min(start + 256u, pos0 + 16u);
  const std::uint32_t base = start + warp * 16u;

  auto* mq_part = reinterpret_cast<AttnMqPartial*>(a.part);
  if (start >= end) {
    if (threadIdx.x < 16u) {
      mq_part[(threadIdx.x * a.n_q_heads + h) * a.n_slice + sl].mass = 0.0f;
      mq_part[(threadIdx.x * a.n_q_heads + h) * a.n_slice + sl].peak = -INFINITY;
    }
    return;
  }

  // Inline Q-norm + RoPE into s.kv[0..15] first (only warp 0..15 compute 1 row each -> 16 rows in parallel!)
  {
    const std::uint32_t tok = warp;
    float v0, v1, v2, v3;
    if (a.y != nullptr) {
      const std::uint64_t qbase = static_cast<std::uint64_t>(tok) * a.y_stride + a.q_off + h * 128u;
      v0 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, qbase + l);
      v1 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, qbase + l + 32u);
      v2 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, qbase + l + 64u);
      v3 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, qbase + l + 96u);
      const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + a.rms_eps);
      if (a.q_norm_w == nullptr) {
        v0 = __bfloat162float(__float2bfloat16(v0 * inv_rms)) * a.qk_scale_factor;
        v1 = __bfloat162float(__float2bfloat16(v1 * inv_rms)) * a.qk_scale_factor;
        v2 = __bfloat162float(__float2bfloat16(v2 * inv_rms)) * a.qk_scale_factor;
        v3 = __bfloat162float(__float2bfloat16(v3 * inv_rms)) * a.qk_scale_factor;
      } else {
        v0 = v0 * inv_rms * __bfloat162float(a.q_norm_w[l]) * a.qk_scale_factor;
        v1 = v1 * inv_rms * __bfloat162float(a.q_norm_w[l + 32u]) * a.qk_scale_factor;
        v2 = v2 * inv_rms * __bfloat162float(a.q_norm_w[l + 64u]) * a.qk_scale_factor;
        v3 = v3 * inv_rms * __bfloat162float(a.q_norm_w[l + 96u]) * a.qk_scale_factor;
      }
      if (a.rope_freq != nullptr) {
        const float pf = static_cast<float>(pos0 + tok);
        apply_rope_pair(v0, v2, pf * a.rope_freq[l]);
        apply_rope_pair(v1, v3, pf * a.rope_freq[l + 32u]);
      }
    } else {
      const __nv_bfloat16* qp = a.q_bf16 + (static_cast<std::size_t>(tok) * a.n_q_heads + h) * 128u;
      v0 = __bfloat162float(qp[l]);
      v1 = __bfloat162float(qp[l + 32u]);
      v2 = __bfloat162float(qp[l + 64u]);
      v3 = __bfloat162float(qp[l + 96u]);
    }
    s.kv[tok][l] = __float2bfloat16_rn(v0);
    s.kv[tok][l + 32u] = __float2bfloat16_rn(v1);
    s.kv[tok][l + 64u] = __float2bfloat16_rn(v2);
    s.kv[tok][l + 96u] = __float2bfloat16_rn(v3);
  }
  __syncthreads();

  std::uint32_t qa[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t col = static_cast<std::uint32_t>(i) * 16u + t * 2u;
    qa[i][0] = *reinterpret_cast<const std::uint32_t*>(&s.kv[r][col]);
    qa[i][1] = *reinterpret_cast<const std::uint32_t*>(&s.kv[r + 8u][col]);
    qa[i][2] = *reinterpret_cast<const std::uint32_t*>(&s.kv[r][col + 8u]);
    qa[i][3] = *reinterpret_cast<const std::uint32_t*>(&s.kv[r + 8u][col + 8u]);
  }
  __syncthreads();

  // Load 16 keys into s.kv[16*warp..16*warp+15] and hold 16 values in registers `v[8]`
  auto tile = &s.kv[16u * warp];
  uint4 v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const std::uint32_t tok = static_cast<std::uint32_t>(j) * 2u + (l >> 4);
    const std::uint32_t col = (l & 15u) * 8u;
    const std::uint32_t key = base + tok;
    uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
    v[j] = make_uint4(0u, 0u, 0u, 0u);
    if (key >= kmin_cta && key < end) {
      const auto* kp = resolve_mq_kv_ptr<MODE_INT>(
          a.kv_k, a.node_k, key, pos0, kvh, a.n_kv_heads, a.capacity, is_sliding, false);
      const auto* vp = resolve_mq_kv_ptr<MODE_INT>(
          a.kv_v, a.node_v, key, pos0, kvh, a.n_kv_heads, a.capacity, is_sliding, false);
      kv_k = load_8_kv_as_mq<MODE_INT>(kp, col);
      v[j] = load_8_kv_as_mq<MODE_INT>(vp, col);
    }
    *reinterpret_cast<uint4*>(&tile[tok][col]) = kv_k;
  }
  __syncwarp();

  float z[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const std::uint32_t col = static_cast<std::uint32_t>(j) * 16u + t * 2u;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const auto* wp = reinterpret_cast<const std::uint32_t*>(&tile[r + k * 8u][col]);
      mma_mq(z[k], qa[j][0], qa[j][1], qa[j][2], qa[j][3], wp[0], wp[4]);
    }
  }
  __syncwarp();

  // Overwrite K with held V in shared memory
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<uint4*>(&tile[j * 2u + (l >> 4)][(l & 15u) * 8u]) = v[j];
  }

  // Per-slab local max
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const std::uint32_t row = r + static_cast<std::uint32_t>(m) * 8u;
    const std::uint32_t qpos = pos0 + row;
    const std::uint32_t kmin_r = (a.window != 0u && qpos + 1u > a.window) ? (qpos + 1u - a.window) : 0u;
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t at = base + static_cast<std::uint32_t>(j >> 1) * 8u + 2u * t + (j & 1);
      float& u = z[j >> 1][2 * m + (j & 1)];
      const bool ok = (at < end && at >= kmin_r && at <= qpos);
      u = ok ? (u * kInvSqrt128) : -INFINITY;
      mx = fmaxf(mx, u);
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (t == 0u) s.mx[warp][row] = mx;
  }
  __syncthreads();

  // Prefix max across slabs -> independent two-part BF16 probabilities!
  float peak[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const std::uint32_t row = r + static_cast<std::uint32_t>(m) * 8u;
    float prev = -INFINITY;
#pragma unroll
    for (std::uint32_t i = 0; i < 16u; ++i) {
      if (i < warp) prev = fmaxf(prev, s.mx[i][row]);
    }
    const float mx = fmaxf(prev, s.mx[warp][row]);
    const bool active = (mx != -INFINITY);
    float den = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float& u = z[j >> 1][2 * m + (j & 1)];
      u = (active && u != -INFINITY) ? expf(u - mx) : 0.0f;
      den += u;
    }
    den += __shfl_xor_sync(0xffffffffu, den, 1);
    den += __shfl_xor_sync(0xffffffffu, den, 2);
    if (t == 0u) {
      s.old[warp][row] = (active && prev != -INFINITY) ? expf(prev - mx) : 0.0f;
      s.sum[warp][row] = den;
    }
    peak[m] = mx;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float fa = z[j >> 1][(j & 1) * 2 + 0];
    const float fb = z[j >> 1][(j & 1) * 2 + 1];
    float ha, la, hb, lb;
    split_mq(fa, ha, la);
    split_mq(fb, hb, lb);
    s.weights[warp][j][l] = pack_mq2(ha, hb);
    s.weights[warp][4 + j][l] = pack_mq2(la, lb);
  }
  __syncthreads();

  // Pivot: each warp owns 8 output dims across all 16 slabs!
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float mass[2] = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    std::uint32_t vx, vy;
    const std::uint32_t addr =
        static_cast<std::uint32_t>(__cvta_generic_to_shared(&s.kv[16 * j + (l & 15u)][8 * warp]));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(vx), "=r"(vy)
                 : "r"(addr));
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float af = s.old[j][r + static_cast<std::uint32_t>(m) * 8u];
      mass[m] = mass[m] * af + s.sum[j][r + static_cast<std::uint32_t>(m) * 8u];
      acc[2 * m + 0] *= af;
      acc[2 * m + 1] *= af;
    }
    const auto* w_hi = &s.weights[j][0];
    const auto* w_lo = &s.weights[j][4];
    mma_mq(acc, w_hi[0][l], w_hi[1][l], w_hi[2][l], w_hi[3][l], vx, vy);
    mma_mq(acc, w_lo[0][l], w_lo[1][l], w_lo[2][l], w_lo[3][l], vx, vy);
  }

#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const std::uint32_t row = r + static_cast<std::uint32_t>(m) * 8u;
    AttnMqPartial& d = mq_part[(row * a.n_q_heads + h) * a.n_slice + sl];
    if (warp == 15u && t == 0u) {
      d.peak = peak[m];
      d.mass = mass[m];
    }
    d.y[8 * warp + 2 * t + 0] = acc[2 * m + 0];
    d.y[8 * warp + 2 * t + 1] = acc[2 * m + 1];
  }
#else
  (void)a;
#endif
}

// ---------------------------------------------------------------------------------------------
// NEW #6: Fused Multi-Query Merge + Sigmoid Output Gate + Fragment-Order INT8/INT16 Quant!
// 1 CTA per token, 16 warps (512 threads) -> 1 warp per 256-col quantization group (= 2 Q heads)!
// Eliminates 52 mask_vec_kernel(q_dim) launches + 52 DRAM round-trips per forward pass!
// ---------------------------------------------------------------------------------------------

struct MqMergeQuantParams {
  const AttnMqPartial* part;
  const float* y;
  float* out_f32;
  __nv_bfloat16* out_bf16;
  std::int8_t* codes;
  std::int8_t* codes_hi;
  float* scale;
  std::int32_t* gsum;
  std::uint64_t y_seg_stride;
  std::uint32_t y_seg;
  std::uint32_t y_stride;
  std::int32_t gate_off;
  std::uint32_t n_q_heads;
  std::uint32_t n_slice;
  std::uint32_t code_stride;
  std::uint32_t gsum_stride;
  std::uint32_t act16;
};

__global__ void __launch_bounds__(512) muse_attn_mq_merge_gate_quant_kernel(MqMergeQuantParams a) {
  __shared__ float sm_red[16];
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t warp = threadIdx.x >> 5;   // 0..15
  const std::uint32_t lane = threadIdx.x & 31u;  // 0..31
  const std::uint32_t n_groups = (a.n_q_heads * 128u) >> 8;  // 16 for 32 heads (1 warp/group!)

  // Fast register-resident path when n_groups <= 16 (true for Muse Glimmer 32 heads & DFlash2 32 heads!)
  float reg_v[8];
  float local_amax = 0.0f;

  if (warp < n_groups) {
    const std::uint32_t h = warp * 2u + (lane >> 4);      // 0..31
    const std::uint32_t d0 = (lane & 15u) * 8u;           // 0, 8, ..., 120
    const AttnMqPartial* ps = a.part + (static_cast<std::uint64_t>(tok) * a.n_q_heads + h) * a.n_slice;

    float gm = -INFINITY;
    for (std::uint32_t s = 0u; s < a.n_slice; ++s) {
      if (ps[s].mass > 0.0f) gm = fmaxf(gm, ps[s].peak);
    }
    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) reg_v[j] = 0.0f;

    for (std::uint32_t s = 0u; s < a.n_slice; ++s) {
      const float m = ps[s].mass;
      if (m <= 0.0f) continue;
      const float pk = ps[s].peak;
      const float f = (pk == gm) ? 1.0f : expf(pk - gm);
      lsum += m * f;
      const float4 x0 = reinterpret_cast<const float4*>(ps[s].y + d0)[0];
      const float4 x1 = reinterpret_cast<const float4*>(ps[s].y + d0)[1];
      reg_v[0] += x0.x * f; reg_v[1] += x0.y * f; reg_v[2] += x0.z * f; reg_v[3] += x0.w * f;
      reg_v[4] += x1.x * f; reg_v[5] += x1.y * f; reg_v[6] += x1.z * f; reg_v[7] += x1.w * f;
    }

    const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    if (a.gate_off >= 0 && a.y != nullptr) {
      float gate[8];
      ld8_parts_f(a.y, a.y_seg_stride, a.y_seg,
                  static_cast<std::uint64_t>(tok) * a.y_stride + static_cast<std::uint32_t>(a.gate_off) +
                      h * 128u + d0,
                  gate);
#pragma unroll
      for (int j = 0; j < 8; ++j) reg_v[j] = reg_v[j] * inv_l * sigmoid_f(gate[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) reg_v[j] *= inv_l;
    }

    const std::uint64_t out_idx = static_cast<std::uint64_t>(tok) * a.n_q_heads * 128u + h * 128u + d0;
    if (a.out_f32 != nullptr) {
      reinterpret_cast<float4*>(a.out_f32 + out_idx)[0] =
          make_float4(reg_v[0], reg_v[1], reg_v[2], reg_v[3]);
      reinterpret_cast<float4*>(a.out_f32 + out_idx)[1] =
          make_float4(reg_v[4], reg_v[5], reg_v[6], reg_v[7]);
    } else if (a.out_bf16 != nullptr) {
#pragma unroll
      for (int j = 0; j < 8; ++j) a.out_bf16[out_idx + j] = __float2bfloat16(reg_v[j]);
    }

    if (a.codes != nullptr) {
#pragma unroll
      for (int j = 0; j < 8; ++j) local_amax = fmaxf(local_amax, fabsf(reg_v[j]));
    }
  }

  if (a.codes == nullptr) return;

  local_amax = warp_reduce_max_nonneg(local_amax);
  if (lane == 0u) sm_red[warp] = local_amax;
  __syncthreads();
  if (warp == 0u) {
    float mx = (lane < 16u) ? sm_red[lane] : 0.0f;
    mx = warp_reduce_max_nonneg(mx);
    if (lane == 0u) sm_red[0] = mx;
  }
  __syncthreads();

  if (warp >= n_groups) return;
  const float amax = sm_red[0];
  const float lim = (a.act16 != 0u) ? 32639.0f : 127.0f;
  float sc = fmaxf(amax / lim, 5.9604645e-8f);
  if (a.act16 == 0u) {
    sc = __half2float(__float2half_rn(sc));
    if (isinf(sc)) sc = 65504.0f;
  }
  if (threadIdx.x == 0u) a.scale[tok] = sc;

  const std::int32_t ilim = static_cast<std::int32_t>(lim);
  unsigned long long lo = 0ull;
  unsigned long long hi = 0ull;
  std::int32_t gs = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    std::int32_t c = __float2int_rn(reg_v[j] / sc);
    c = max(-ilim, min(ilim, c));
    gs += c;
    const std::int32_t l = static_cast<std::int32_t>(static_cast<std::int8_t>(c & 0xFF));
    lo |= static_cast<unsigned long long>(static_cast<std::uint8_t>(l)) << (8u * j);
    hi |= static_cast<unsigned long long>(static_cast<std::uint8_t>((c - l) >> 8)) << (8u * j);
  }
  const std::uint32_t q = lane & 3u;
  const std::uint64_t at = static_cast<std::uint64_t>(tok) * a.code_stride + warp * 256u +
                           (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
  *reinterpret_cast<std::uint32_t*>(a.codes + at) = static_cast<std::uint32_t>(lo);
  *reinterpret_cast<std::uint32_t*>(a.codes + at + 64u) = static_cast<std::uint32_t>(lo >> 32);
  if (a.act16 != 0u) {
    *reinterpret_cast<std::uint32_t*>(a.codes_hi + at) = static_cast<std::uint32_t>(hi);
    *reinterpret_cast<std::uint32_t*>(a.codes_hi + at + 64u) = static_cast<std::uint32_t>(hi >> 32);
  }
  gs = warp_reduce_sum_i(gs);
  if (lane == 0u) a.gsum[static_cast<std::uint64_t>(tok) * a.gsum_stride + warp] = gs;
}

// ---------------------------------------------------------------------------------------------
// 16:1 GQA Shared-KV + Split-KV Tensor-Core FlashDecoding Kernel (optimal for M = 1..7!)
// ---------------------------------------------------------------------------------------------

struct AttnSmem {
  std::uint32_t qf[2u * kAttnQfWords];
  union {
    __half sv[kAttnWarps][32][18];
    float tot[16][128];
  } scratch;
  float mrow[kAttnWarps][16];
  float lrow[kAttnWarps][16];
};

// Measured on sm_89: MODE_INT == 2 (Q4) gains +6.2% (eliminates 12/12B spills); MODE_INT == 0 regresses.
template <int MODE_INT, typename PtxasTag = typename ptxas_opt_tag<MODE_INT == 2>::type>
__global__ void __launch_bounds__(256, 2) muse_attn_gqa16_splitkv_kernel(AttnKernelParams a) {
  __shared__ __align__(16) AttnSmem sm;
  const std::uint32_t c = blockIdx.x;
  const std::uint32_t tg = blockIdx.y;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t tig = lane & 3u;

  const std::uint32_t group = a.n_q_heads / a.n_kv_heads;
  const std::uint32_t rows = group * a.tpc;
  const std::uint32_t pos0 = (a.step != nullptr) ? a.step->pos0 : a.pos0_static;
  const std::uint32_t t0 = tg * a.tpc;
  const std::uint32_t t_hi = min(t0 + a.tpc, a.n_tok) - 1u;
  const std::uint32_t p_end = pos0 + a.n_tok - 1u;
  const bool is_tree = (a.tree != nullptr);
  const bool is_sliding = (a.is_sliding != 0u);
  const bool use_node_block = (a.use_node_block_kv != 0u);
  const std::uint32_t dep = is_tree ? static_cast<std::uint32_t>(a.tree->depth[t0]) : 0u;

  auto get_range = [&](std::uint32_t r, std::uint32_t& first, std::uint32_t& last) {
    const std::uint32_t t = t0 + r / group;
    if (r >= rows || t >= a.n_tok) {
      first = 1u;
      last = 0u;
      return;
    }
    const std::uint32_t p = is_tree ? (pos0 + dep) : (pos0 + t);
    first = (a.window != 0u && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    last = (a.causal != 0u) ? p : p_end;
  };
  std::uint32_t fa, la, fb, lb;
  get_range(grp, fa, la);
  get_range(grp + 8u, fb, lb);

  const std::uint32_t p_lo = is_tree ? (pos0 + dep) : (pos0 + t0);
  const std::uint32_t kmin = (a.window != 0u && p_lo + 1u > a.window) ? (p_lo + 1u - a.window) : 0u;
  const std::uint32_t kmax = is_tree ? p_lo : ((a.causal != 0u) ? (pos0 + t_hi) : p_end);
  const std::uint32_t t_first = kmin >> 4;
  const std::uint32_t n_tiles = (kmax >> 4) - t_first + 1u;
  const std::uint32_t n_runs = a.n_slice * kAttnWarps;

  for (std::uint32_t i = threadIdx.x; i < 2u * kAttnQfWords; i += 256u) {
    sm.qf[i] = 0u;
  }
  __syncthreads();

  for (std::uint32_t r = warp; r < rows; r += kAttnWarps) {
    const std::uint32_t t = t0 + r / group;
    if (t >= a.n_tok) continue;
    const std::uint32_t qh = c * group + (r % group);

    float v0, v1, v2, v3;
    if (a.y != nullptr) {
      const std::uint64_t base = static_cast<std::uint64_t>(t) * a.y_stride + a.q_off + qh * 128u;
      v0 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane);
      v1 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane + 32u);
      v2 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane + 64u);
      v3 = ld_parts_f(a.y, a.y_seg_stride, a.y_seg, base + lane + 96u);

      const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + a.rms_eps);
      if (a.q_norm_w == nullptr) {
        v0 = __bfloat162float(__float2bfloat16(v0 * inv_rms)) * a.qk_scale_factor;
        v1 = __bfloat162float(__float2bfloat16(v1 * inv_rms)) * a.qk_scale_factor;
        v2 = __bfloat162float(__float2bfloat16(v2 * inv_rms)) * a.qk_scale_factor;
        v3 = __bfloat162float(__float2bfloat16(v3 * inv_rms)) * a.qk_scale_factor;
      } else {
        v0 = v0 * inv_rms * __bfloat162float(a.q_norm_w[lane]) * a.qk_scale_factor;
        v1 = v1 * inv_rms * __bfloat162float(a.q_norm_w[lane + 32u]) * a.qk_scale_factor;
        v2 = v2 * inv_rms * __bfloat162float(a.q_norm_w[lane + 64u]) * a.qk_scale_factor;
        v3 = v3 * inv_rms * __bfloat162float(a.q_norm_w[lane + 96u]) * a.qk_scale_factor;
      }
      if (a.rope_freq != nullptr) {
        const float pf = static_cast<float>(is_tree ? (pos0 + dep) : (pos0 + t));
        apply_rope_pair(v0, v2, pf * a.rope_freq[lane]);
        apply_rope_pair(v1, v3, pf * a.rope_freq[lane + 32u]);
      }
    } else {
      const __nv_bfloat16* qp = a.q_bf16 + (static_cast<std::size_t>(t) * a.n_q_heads + qh) * 128u;
      v0 = __bfloat162float(qp[lane]);
      v1 = __bfloat162float(qp[lane + 32u]);
      v2 = __bfloat162float(qp[lane + 64u]);
      v3 = __bfloat162float(qp[lane + 96u]);
    }

    const float o0 = __shfl_xor_sync(0xffffffffu, v0, 1);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, 1);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, 1);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, 1);
    if ((lane & 1u) == 0u) {
      const float even_v[4] = {v0, v1, v2, v3};
      const float odd_v[4] = {o0, o1, o2, o3};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const std::uint32_t e = static_cast<std::uint32_t>(g) * 32u + lane;
        const std::uint32_t step = e >> 4;
        const std::uint32_t er = e & 15u;
        const std::uint32_t dst_lane = (r & 7u) * 4u + ((er & 7u) >> 1);
        const std::uint32_t reg_idx = (r >> 3) + 2u * (er >> 3);
        const std::uint32_t slot = (step * 32u + dst_lane) * 4u + reg_idx;
        float h0, l0, h1, l1;
        split_h(even_v[g], h0, l0);
        split_h(odd_v[g], h1, l1);
        sm.qf[slot] = pack_h2(h0, h1);
        sm.qf[kAttnQfWords + slot] = pack_h2(l0, l1);
      }
    }
  }
  __syncthreads();

  const std::uint32_t sl_end = min(a.n_slice, (blockIdx.z + 1u) * a.spc);

  for (std::uint32_t sl = blockIdx.z * a.spc; sl < sl_end; ++sl) {
    const std::uint32_t ri = sl * kAttnWarps + warp;
    const std::uint32_t run0 =
        t_first + static_cast<std::uint32_t>(static_cast<std::uint64_t>(ri) * n_tiles / n_runs);
    const std::uint32_t run1 =
        t_first + static_cast<std::uint32_t>(static_cast<std::uint64_t>(ri + 1u) * n_tiles / n_runs);

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    for (std::uint32_t tile = run0; tile < run1; ++tile) {
      const std::uint32_t key0 = tile * 16u + grp;
      const std::uint32_t key1 = key0 + 8u;
      const bool valid0 = (key0 >= kmin && key0 <= kmax);
      const bool valid1 = (key1 >= kmin && key1 <= kmax);
      const std::uint8_t* kp0 =
          valid0 ? resolve_kv_head_ptr<MODE_INT>(a.kv_k, a.node_k, key0, pos0, c, a.n_kv_heads,
                                                 a.capacity, is_sliding, is_tree, use_node_block,
                                                 a.tree, t0)
                 : nullptr;
      const std::uint8_t* kp1 =
          valid1 ? resolve_kv_head_ptr<MODE_INT>(a.kv_k, a.node_k, key1, pos0, c, a.n_kv_heads,
                                                 a.capacity, is_sliding, is_tree, use_node_block,
                                                 a.tree, t0)
                 : nullptr;

      float sc0[4], sc1[4], off0[4], off1[4];
      if constexpr (MODE_INT == 1) {
        if (valid0) {
          const __half* s = reinterpret_cast<const __half*>(kp0 + 128);
#pragma unroll
          for (int g = 0; g < 4; ++g) sc0[g] = __half2float(s[g]);
        }
        if (valid1) {
          const __half* s = reinterpret_cast<const __half*>(kp1 + 128);
#pragma unroll
          for (int g = 0; g < 4; ++g) sc1[g] = __half2float(s[g]);
        }
      } else if constexpr (MODE_INT == 2) {
        if (valid0) {
          const __half* s = reinterpret_cast<const __half*>(kp0 + 64);
          const __half* f = reinterpret_cast<const __half*>(kp0 + 72);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            sc0[g] = __half2float(s[g]);
            off0[g] = __half2float(f[g]);
          }
        }
        if (valid1) {
          const __half* s = reinterpret_cast<const __half*>(kp1 + 64);
          const __half* f = reinterpret_cast<const __half*>(kp1 + 72);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            sc1[g] = __half2float(s[g]);
            off1[g] = __half2float(f[g]);
          }
        }
      }

      float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
      for (std::uint32_t st = 0u; st < 8u; ++st) {
        const uint4 ah = *reinterpret_cast<const uint4*>(sm.qf + (st * 32u + lane) * 4u);
        const uint4 al =
            *reinterpret_cast<const uint4*>(sm.qf + kAttnQfWords + (st * 32u + lane) * 4u);
        std::uint32_t k0_b0 = 0u, k0_b1 = 0u, k1_b0 = 0u, k1_b1 = 0u;
        const std::uint32_t g = st >> 1;
        const std::uint32_t half_st = st & 1u;

        if constexpr (MODE_INT == 0) {
          if (valid0) {
            const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(kp0) + st * 8u;
            const std::uint32_t w0 = p[tig];
            const std::uint32_t w1 = p[4u + tig];
            k0_b0 = pack_h2(bf16_u16_to_f32(w0 & 0xFFFFu), bf16_u16_to_f32(w0 >> 16));
            k0_b1 = pack_h2(bf16_u16_to_f32(w1 & 0xFFFFu), bf16_u16_to_f32(w1 >> 16));
          }
          if (valid1) {
            const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(kp1) + st * 8u;
            const std::uint32_t w0 = p[tig];
            const std::uint32_t w1 = p[4u + tig];
            k1_b0 = pack_h2(bf16_u16_to_f32(w0 & 0xFFFFu), bf16_u16_to_f32(w0 >> 16));
            k1_b1 = pack_h2(bf16_u16_to_f32(w1 & 0xFFFFu), bf16_u16_to_f32(w1 >> 16));
          }
        } else if constexpr (MODE_INT == 1) {
          if (valid0) {
            const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(kp0 + st * 16u);
            const std::uint16_t w0 = p[tig];
            const std::uint16_t w1 = p[4u + tig];
            const float s = sc0[g];
            k0_b0 = pack_h2(fp8_e4m3fn_to_float(w0 & 0xFFu) * s,
                            fp8_e4m3fn_to_float(w0 >> 8) * s);
            k0_b1 = pack_h2(fp8_e4m3fn_to_float(w1 & 0xFFu) * s,
                            fp8_e4m3fn_to_float(w1 >> 8) * s);
          }
          if (valid1) {
            const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(kp1 + st * 16u);
            const std::uint16_t w0 = p[tig];
            const std::uint16_t w1 = p[4u + tig];
            const float s = sc1[g];
            k1_b0 = pack_h2(fp8_e4m3fn_to_float(w0 & 0xFFu) * s,
                            fp8_e4m3fn_to_float(w0 >> 8) * s);
            k1_b1 = pack_h2(fp8_e4m3fn_to_float(w1 & 0xFFu) * s,
                            fp8_e4m3fn_to_float(w1 >> 8) * s);
          }
        } else {
          if (valid0) {
            const std::uint8_t* p = kp0 + g * 16u + half_st * 8u;
            const std::uint8_t b0 = p[tig];
            const std::uint8_t b1 = p[4u + tig];
            const float s = sc0[g];
            const float f = off0[g];
            k0_b0 = pack_h2((static_cast<float>(b0 & 0xFu) + f) * s,
                            (static_cast<float>(b0 >> 4) + f) * s);
            k0_b1 = pack_h2((static_cast<float>(b1 & 0xFu) + f) * s,
                            (static_cast<float>(b1 >> 4) + f) * s);
          }
          if (valid1) {
            const std::uint8_t* p = kp1 + g * 16u + half_st * 8u;
            const std::uint8_t b0 = p[tig];
            const std::uint8_t b1 = p[4u + tig];
            const float s = sc1[g];
            const float f = off1[g];
            k1_b0 = pack_h2((static_cast<float>(b0 & 0xFu) + f) * s,
                            (static_cast<float>(b0 >> 4) + f) * s);
            k1_b1 = pack_h2((static_cast<float>(b1 & 0xFu) + f) * s,
                            (static_cast<float>(b1 >> 4) + f) * s);
          }
        }

        mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, k0_b0, k0_b1);
        mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, k1_b0, k1_b1);
        mma_f16(sc[0], al.x, al.y, al.z, al.w, k0_b0, k0_b1);
        mma_f16(sc[1], al.x, al.y, al.z, al.w, k1_b0, k1_b1);
      }

      float t0m = -INFINITY;
      float t1m = -INFINITY;
#pragma unroll
      for (std::uint32_t oc = 0u; oc < 2u; ++oc) {
#pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
          const std::uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
          const bool in = (i < 2u) ? (key >= fa && key <= la) : (key >= fb && key <= lb);
          const float v = in ? (sc[oc][i] * kInvSqrt128) : -INFINITY;
          sc[oc][i] = v;
          if (i < 2u) t0m = fmaxf(t0m, v);
          else t1m = fmaxf(t1m, v);
        }
      }
      t0m = fmaxf(t0m, __shfl_xor_sync(0xffffffffu, t0m, 1));
      t0m = fmaxf(t0m, __shfl_xor_sync(0xffffffffu, t0m, 2));
      t1m = fmaxf(t1m, __shfl_xor_sync(0xffffffffu, t1m, 1));
      t1m = fmaxf(t1m, __shfl_xor_sync(0xffffffffu, t1m, 2));

      const float n0 = fmaxf(m0, t0m);
      const float n1 = fmaxf(m1, t1m);
      if (n0 != m0 || n1 != m1) {
        const float f0 = (m0 == -INFINITY) ? 0.0f : ((n0 != m0) ? expf(m0 - n0) : 1.0f);
        const float f1 = (m1 == -INFINITY) ? 0.0f : ((n1 != m1) ? expf(m1 - n1) : 1.0f);
#pragma unroll
        for (int oc = 0; oc < 16; ++oc) {
          o[oc][0] *= f0; o[oc][1] *= f0; o[oc][2] *= f1; o[oc][3] *= f1;
        }
        l0 *= f0;
        l1 *= f1;
        m0 = n0;
        m1 = n1;
      }

      std::uint32_t ph[4], pl[4];
#pragma unroll
      for (std::uint32_t oc = 0u; oc < 2u; ++oc) {
        float pr[4];
#pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
          const float mx = (i < 2u) ? m0 : m1;
          pr[i] = (sc[oc][i] == -INFINITY) ? 0.0f : expf(sc[oc][i] - mx);
        }
        l0 += pr[0] + pr[1];
        l1 += pr[2] + pr[3];
        float h[4], lw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) split_h(pr[i], h[i], lw[i]);
        ph[oc * 2u] = pack_h2(h[0], h[1]);
        ph[oc * 2u + 1u] = pack_h2(h[2], h[3]);
        pl[oc * 2u] = pack_h2(lw[0], lw[1]);
        pl[oc * 2u + 1u] = pack_h2(lw[2], lw[3]);
      }

      const std::uint32_t vk_idx = lane & 15u;
      const std::uint32_t vhalf = lane >> 4;
      const std::uint32_t vkey = tile * 16u + vk_idx;
      const bool vvalid = (vkey >= kmin && vkey <= kmax);
      const std::uint8_t* vp =
          vvalid ? resolve_kv_head_ptr<MODE_INT>(a.kv_v, a.node_v, vkey, pos0, c, a.n_kv_heads,
                                                 a.capacity, is_sliding, is_tree, use_node_block,
                                                 a.tree, t0)
                 : nullptr;

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        if (!vvalid) {
          const __half z = __float2half_rn(0.0f);
#pragma unroll
          for (int d = 0; d < 16; ++d) sm.scratch.sv[warp][vhalf * 16u + d][vk_idx] = z;
        } else if constexpr (MODE_INT == 0) {
          const std::uint32_t* p =
              reinterpret_cast<const std::uint32_t*>(vp) + g * 16u + vhalf * 8u;
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const std::uint32_t w = p[d];
            sm.scratch.sv[warp][vhalf * 16u + 2 * d + 0][vk_idx] =
                __float2half_rn(bf16_u16_to_f32(w & 0xFFFFu));
            sm.scratch.sv[warp][vhalf * 16u + 2 * d + 1][vk_idx] =
                __float2half_rn(bf16_u16_to_f32(w >> 16));
          }
        } else if constexpr (MODE_INT == 1) {
          const float s = __half2float(reinterpret_cast<const __half*>(vp + 128)[g]);
          const auto* p2 = reinterpret_cast<const uint2*>(vp + g * 32u + vhalf * 16u);
          const uint2 p2a = p2[0];
          const uint2 p2b = p2[1];
          const std::uint32_t ws[4] = {p2a.x, p2a.y, p2b.x, p2b.y};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const std::uint32_t w = ws[i];
            sm.scratch.sv[warp][vhalf * 16u + 4 * i + 0][vk_idx] =
                __float2half_rn(fp8_e4m3fn_to_float(w & 0xFFu) * s);
            sm.scratch.sv[warp][vhalf * 16u + 4 * i + 1][vk_idx] =
                __float2half_rn(fp8_e4m3fn_to_float((w >> 8) & 0xFFu) * s);
            sm.scratch.sv[warp][vhalf * 16u + 4 * i + 2][vk_idx] =
                __float2half_rn(fp8_e4m3fn_to_float((w >> 16) & 0xFFu) * s);
            sm.scratch.sv[warp][vhalf * 16u + 4 * i + 3][vk_idx] =
                __float2half_rn(fp8_e4m3fn_to_float(w >> 24) * s);
          }
        } else {
          const float s = __half2float(reinterpret_cast<const __half*>(vp + 64)[g]);
          const float f = __half2float(reinterpret_cast<const __half*>(vp + 72)[g]);
          const uint2 pack = *reinterpret_cast<const uint2*>(vp + g * 16u + vhalf * 8u);
          const std::uint32_t ws[2] = {pack.x, pack.y};
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const std::uint32_t w = ws[i];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const std::uint32_t q = (w >> (4 * n)) & 0xFu;
              sm.scratch.sv[warp][vhalf * 16u + 8 * i + n][vk_idx] =
                  __float2half_rn((static_cast<float>(q) + f) * s);
            }
          }
        }
        __syncwarp();

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int oc = g * 4 + sub;
          const __half* rv = &sm.scratch.sv[warp][sub * 8 + grp][0];
          const std::uint32_t vb0 = *reinterpret_cast<const std::uint32_t*>(rv + 2u * tig);
          const std::uint32_t vb1 = *reinterpret_cast<const std::uint32_t*>(rv + 8u + 2u * tig);
          mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], vb0, vb1);
          mma_f16(o[oc], pl[0], pl[1], pl[2], pl[3], vb0, vb1);
        }
        __syncwarp();
      }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (tig == 0u) {
      sm.mrow[warp][grp] = m0;
      sm.mrow[warp][grp + 8u] = m1;
      sm.lrow[warp][grp] = l0;
      sm.lrow[warp][grp + 8u] = l1;
    }
    __syncthreads();

    float g0 = -INFINITY;
    float g1 = -INFINITY;
#pragma unroll
    for (std::uint32_t w = 0u; w < kAttnWarps; ++w) {
      g0 = fmaxf(g0, sm.mrow[w][grp]);
      g1 = fmaxf(g1, sm.mrow[w][grp + 8u]);
    }
    const float f0 = (m0 == -INFINITY) ? 0.0f : ((m0 == g0) ? 1.0f : expf(m0 - g0));
    const float f1 = (m1 == -INFINITY) ? 0.0f : ((m1 == g1) ? 1.0f : expf(m1 - g1));

    for (std::uint32_t w = 0u; w < kAttnWarps; ++w) {
      if (warp == w) {
#pragma unroll
        for (int oc = 0; oc < 16; ++oc) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const std::uint32_t r = grp + (i >= 2 ? 8u : 0u);
            const std::uint32_t d = static_cast<std::uint32_t>(oc) * 8u + 2u * tig + (i & 1);
            const float v = o[oc][i] * ((i < 2) ? f0 : f1);
            sm.scratch.tot[r][d] = (w == 0u) ? v : (sm.scratch.tot[r][d] + v);
          }
        }
      }
      __syncthreads();
    }

    float* part =
        a.part + ((static_cast<std::uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) *
                     static_cast<std::uint64_t>(kAttnPartStride);
    for (std::uint32_t i = threadIdx.x; i < 16u * 16u; i += 256u) {
      const std::uint32_t row = i >> 4;
      const std::uint32_t d0 = (i & 15u) * 8u;
      const float* src = &sm.scratch.tot[row][d0];
      float* dst = part + row * 128u + d0;
      reinterpret_cast<float4*>(dst)[0] = reinterpret_cast<const float4*>(src)[0];
      reinterpret_cast<float4*>(dst)[1] = reinterpret_cast<const float4*>(src)[1];
    }
    if (threadIdx.x < 16u) {
      const std::uint32_t row = threadIdx.x;
      float gm = -INFINITY;
#pragma unroll
      for (std::uint32_t w = 0u; w < kAttnWarps; ++w) gm = fmaxf(gm, sm.mrow[w][row]);
      float lsum = 0.0f;
#pragma unroll
      for (std::uint32_t w = 0u; w < kAttnWarps; ++w) {
        const float mw = sm.mrow[w][row];
        if (mw != -INFINITY) lsum += sm.lrow[w][row] * ((mw == gm) ? 1.0f : expf(mw - gm));
      }
      part[16u * 128u + row] = gm;
      part[16u * 128u + 16u + row] = lsum;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------------------------
// Split-KV Merge + Optional Fused Sigmoid Gate + Optional Fused INT8/INT16 Quant (GQA16 path)
// ---------------------------------------------------------------------------------------------

struct AttnMergeParams {
  const float* part;
  const float* y;
  float* out_f32;
  __nv_bfloat16* out_bf16;
  std::int8_t* codes;
  std::int8_t* codes_hi;
  float* scale;
  std::int32_t* gsum;
  std::uint64_t y_seg_stride;
  std::uint32_t y_seg;
  std::uint32_t y_stride;
  std::int32_t gate_off;
  std::uint32_t n_tok;
  std::uint32_t n_q_heads;
  std::uint32_t n_kv_heads;
  std::uint32_t tpc;
  std::uint32_t n_slice;
  std::uint32_t code_stride;
  std::uint32_t gsum_stride;
  std::uint32_t act16;
};

__global__ void __launch_bounds__(256) muse_attn_merge_gate_kernel(AttnMergeParams a) {
  const std::uint32_t c = blockIdx.x;
  const std::uint32_t tg = blockIdx.y;
  const std::uint32_t group = a.n_q_heads / a.n_kv_heads;
  const float* part = a.part + (static_cast<std::uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice *
                                   static_cast<std::uint64_t>(kAttnPartStride);

  for (std::uint32_t i = threadIdx.x; i < group * a.tpc * 16u; i += 256u) {
    const std::uint32_t row = i >> 4;
    const std::uint32_t d0 = (i & 15u) * 8u;
    const std::uint32_t t = tg * a.tpc + row / group;
    if (t >= a.n_tok) continue;

    float gm = -INFINITY;
    for (std::uint32_t s = 0u; s < a.n_slice; ++s) {
      gm = fmaxf(gm, part[static_cast<std::uint64_t>(s) * kAttnPartStride + 16u * 128u + row]);
    }
    float lsum = 0.0f;
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t s = 0u; s < a.n_slice; ++s) {
      const float* ps = part + static_cast<std::uint64_t>(s) * kAttnPartStride;
      const float mw = ps[16u * 128u + row];
      if (mw == -INFINITY) continue;
      const float f = (mw == gm) ? 1.0f : expf(mw - gm);
      lsum += ps[16u * 128u + 16u + row] * f;
      const float4 x0 = reinterpret_cast<const float4*>(ps + row * 128u + d0)[0];
      const float4 x1 = reinterpret_cast<const float4*>(ps + row * 128u + d0)[1];
      v[0] += x0.x * f; v[1] += x0.y * f; v[2] += x0.z * f; v[3] += x0.w * f;
      v[4] += x1.x * f; v[5] += x1.y * f; v[6] += x1.z * f; v[7] += x1.w * f;
    }

    const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    const std::uint32_t h = c * group + (row % group);
    float r[8];
    if (a.gate_off >= 0 && a.y != nullptr) {
      float gate[8];
      ld8_parts_f(a.y, a.y_seg_stride, a.y_seg,
                  static_cast<std::uint64_t>(t) * a.y_stride + static_cast<std::uint32_t>(a.gate_off) +
                      h * 128u + d0,
                  gate);
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = v[j] * inv_l * sigmoid_f(gate[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = v[j] * inv_l;
    }

    const std::uint64_t out_idx = static_cast<std::uint64_t>(t) * a.n_q_heads * 128u + h * 128u + d0;
    if (a.out_f32 != nullptr) {
      reinterpret_cast<float4*>(a.out_f32 + out_idx)[0] = make_float4(r[0], r[1], r[2], r[3]);
      reinterpret_cast<float4*>(a.out_f32 + out_idx)[1] = make_float4(r[4], r[5], r[6], r[7]);
    } else if (a.out_bf16 != nullptr) {
#pragma unroll
      for (int j = 0; j < 8; ++j) a.out_bf16[out_idx + j] = __float2bfloat16(r[j]);
    }
  }
}

// Fused per-token merge + gate + quant for GQA16 path (n_q_heads == 32, tpc == 1 or 4).
__global__ void __launch_bounds__(512) muse_attn_gqa16_merge_gate_quant_kernel(AttnMergeParams a) {
  __shared__ float sm_red[16];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t group = a.n_q_heads / a.n_kv_heads;
  const std::uint32_t n_groups = (a.n_q_heads * 128u) >> 8;

  float r[8];
  float local_amax = 0.0f;

  if (warp < n_groups) {
    const std::uint32_t h = warp * 2u + (lane >> 4);
    const std::uint32_t d0 = (lane & 15u) * 8u;
    const std::uint32_t c = h / group;
    const std::uint32_t tg = t / a.tpc;
    const std::uint32_t row = (t - tg * a.tpc) * group + (h - c * group);
    const float* part = a.part + (static_cast<std::uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice *
                                     static_cast<std::uint64_t>(kAttnPartStride);

    float gm = -INFINITY;
    for (std::uint32_t s = 0u; s < a.n_slice; ++s) {
      gm = fmaxf(gm, part[static_cast<std::uint64_t>(s) * kAttnPartStride + 16u * 128u + row]);
    }
    float lsum = 0.0f;
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t s = 0u; s < a.n_slice; ++s) {
      const float* ps = part + static_cast<std::uint64_t>(s) * kAttnPartStride;
      const float mw = ps[16u * 128u + row];
      if (mw == -INFINITY) continue;
      const float f = (mw == gm) ? 1.0f : expf(mw - gm);
      lsum += ps[16u * 128u + 16u + row] * f;
      const float4 x0 = reinterpret_cast<const float4*>(ps + row * 128u + d0)[0];
      const float4 x1 = reinterpret_cast<const float4*>(ps + row * 128u + d0)[1];
      v[0] += x0.x * f; v[1] += x0.y * f; v[2] += x0.z * f; v[3] += x0.w * f;
      v[4] += x1.x * f; v[5] += x1.y * f; v[6] += x1.z * f; v[7] += x1.w * f;
    }

    const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    if (a.gate_off >= 0 && a.y != nullptr) {
      float gate[8];
      ld8_parts_f(a.y, a.y_seg_stride, a.y_seg,
                  static_cast<std::uint64_t>(t) * a.y_stride + static_cast<std::uint32_t>(a.gate_off) +
                      h * 128u + d0,
                  gate);
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = v[j] * inv_l * sigmoid_f(gate[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = v[j] * inv_l;
    }

    const std::uint64_t out_idx = static_cast<std::uint64_t>(t) * a.n_q_heads * 128u + h * 128u + d0;
    if (a.out_f32 != nullptr) {
      reinterpret_cast<float4*>(a.out_f32 + out_idx)[0] = make_float4(r[0], r[1], r[2], r[3]);
      reinterpret_cast<float4*>(a.out_f32 + out_idx)[1] = make_float4(r[4], r[5], r[6], r[7]);
    } else if (a.out_bf16 != nullptr) {
#pragma unroll
      for (int j = 0; j < 8; ++j) a.out_bf16[out_idx + j] = __float2bfloat16(r[j]);
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) local_amax = fmaxf(local_amax, fabsf(r[j]));
  }

  local_amax = warp_reduce_max_nonneg(local_amax);
  if (lane == 0u) sm_red[warp] = local_amax;
  __syncthreads();
  if (warp == 0u) {
    float mx = (lane < 16u) ? sm_red[lane] : 0.0f;
    mx = warp_reduce_max_nonneg(mx);
    if (lane == 0u) sm_red[0] = mx;
  }
  __syncthreads();

  if (warp >= n_groups) return;
  const float amax = sm_red[0];
  const float lim = (a.act16 != 0u) ? 32639.0f : 127.0f;
  float sc = fmaxf(amax / lim, 5.9604645e-8f);
  if (a.act16 == 0u) {
    sc = __half2float(__float2half_rn(sc));
    if (isinf(sc)) sc = 65504.0f;
  }
  if (threadIdx.x == 0u) a.scale[t] = sc;

  const std::int32_t ilim = static_cast<std::int32_t>(lim);
  unsigned long long lo = 0ull;
  unsigned long long hi = 0ull;
  std::int32_t gs = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    std::int32_t c = __float2int_rn(r[j] / sc);
    c = max(-ilim, min(ilim, c));
    gs += c;
    const std::int32_t l = static_cast<std::int32_t>(static_cast<std::int8_t>(c & 0xFF));
    lo |= static_cast<unsigned long long>(static_cast<std::uint8_t>(l)) << (8u * j);
    hi |= static_cast<unsigned long long>(static_cast<std::uint8_t>((c - l) >> 8)) << (8u * j);
  }
  const std::uint32_t q = lane & 3u;
  const std::uint64_t at = static_cast<std::uint64_t>(t) * a.code_stride + warp * 256u +
                           (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
  *reinterpret_cast<std::uint32_t*>(a.codes + at) = static_cast<std::uint32_t>(lo);
  *reinterpret_cast<std::uint32_t*>(a.codes + at + 64u) = static_cast<std::uint32_t>(lo >> 32);
  if (a.act16 != 0u) {
    *reinterpret_cast<std::uint32_t*>(a.codes_hi + at) = static_cast<std::uint32_t>(hi);
    *reinterpret_cast<std::uint32_t*>(a.codes_hi + at + 64u) = static_cast<std::uint32_t>(hi >> 32);
  }
  gs = warp_reduce_sum_i(gs);
  if (lane == 0u) a.gsum[static_cast<std::uint64_t>(t) * a.gsum_stride + warp] = gs;
}

// ---------------------------------------------------------------------------------------------
// Draft-Tree KV Commit Kernel (bit-exact across BF16 / FP8 / Q4_GS32_ZPF16!)
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) muse_tree_commit_kv_kernel(
    const StepState* __restrict__ step,
    const TreeState* __restrict__ tree,
    const std::uint8_t* __restrict__ node_k,
    const std::uint8_t* __restrict__ node_v,
    std::uint8_t* __restrict__ kv_k,
    std::uint8_t* __restrict__ kv_v,
    std::uint32_t n_kv_heads, std::uint32_t capacity,
    std::uint32_t head_bytes, std::uint8_t is_sliding) {
  const std::uint32_t c = blockIdx.x;
  const std::uint32_t pos0 = step->pos0;
  const std::uint32_t n_keep = tree->n_keep;
  const std::uint32_t words_per_head = head_bytes >> 2;

  for (std::uint32_t i = threadIdx.x; i < n_keep * words_per_head; i += 256u) {
    const std::uint32_t j = i / words_per_head;
    const std::uint32_t w = i - j * words_per_head;
    const std::uint32_t node = tree->keep[j];
    const std::uint32_t pos = pos0 + j;
    const std::uint32_t slot = is_sliding ? (pos % capacity) : pos;

    const std::size_t src_off =
        (static_cast<std::size_t>(node) * n_kv_heads + c) * words_per_head + w;
    const std::size_t dst_off =
        (static_cast<std::size_t>(slot) * n_kv_heads + c) * words_per_head + w;
    reinterpret_cast<std::uint32_t*>(kv_k)[dst_off] =
        reinterpret_cast<const std::uint32_t*>(node_k)[src_off];
    reinterpret_cast<std::uint32_t*>(kv_v)[dst_off] =
        reinterpret_cast<const std::uint32_t*>(node_v)[src_off];
  }
}

__global__ void __launch_bounds__(256) muse_tree_commit_kv_batch_kernel(
    const StepState* __restrict__ step,
    const TreeState* __restrict__ tree,
    const TreeCommitLayerDesc* __restrict__ descs,
    std::uint32_t n_kv_heads) {
  const std::uint32_t c = blockIdx.x;
  const TreeCommitLayerDesc d = descs[blockIdx.y];
  const std::uint32_t pos0 = step->pos0;
  const std::uint32_t n_keep = tree->n_keep;
  const std::uint32_t words_per_head = d.head_bytes >> 2;

  for (std::uint32_t i = threadIdx.x; i < n_keep * words_per_head; i += 256u) {
    const std::uint32_t j = i / words_per_head;
    const std::uint32_t w = i - j * words_per_head;
    const std::uint32_t node = tree->keep[j];
    const std::uint32_t pos = pos0 + j;
    const std::uint32_t slot = d.is_sliding ? (pos % d.capacity) : pos;

    const std::size_t src_off =
        (static_cast<std::size_t>(node) * n_kv_heads + c) * words_per_head + w;
    const std::size_t dst_off =
        (static_cast<std::size_t>(slot) * n_kv_heads + c) * words_per_head + w;
    reinterpret_cast<std::uint32_t*>(d.kv_k)[dst_off] =
        reinterpret_cast<const std::uint32_t*>(d.node_k)[src_off];
    reinterpret_cast<std::uint32_t*>(d.kv_v)[dst_off] =
        reinterpret_cast<const std::uint32_t*>(d.node_v)[src_off];
  }
}

// Per-device cached scratch & capabilities
struct AttnDeviceInfo {
  float* buf = nullptr;
  std::size_t elems = 0;
  int n_sm = 40;
  int major = 7;
  std::size_t max_optin = 48u * 1024u;
  bool slab_configured = false;
};

std::mutex g_attn_mu;
std::unordered_map<int, AttnDeviceInfo> g_attn_info;

AttnDeviceInfo& get_attn_dev_locked(int dev) {
  auto it = g_attn_info.find(dev);
  if (it != g_attn_info.end()) return it->second;
  AttnDeviceInfo info{};
  int sm = 40, major = 7, optin = 48 * 1024;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
    info.n_sm = sm;
  }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
    info.major = major;
  }
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      optin > 0) {
    info.max_optin = static_cast<std::size_t>(optin);
  }
  return g_attn_info.emplace(dev, info).first->second;
}

AttnDeviceInfo& get_attn_scratch(std::size_t needed_elems) {
  int dev = 0;
  MASK_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(g_attn_mu);
  auto& sc = get_attn_dev_locked(dev);
  if (needed_elems > sc.elems) {
    if (sc.buf != nullptr) cudaFree(sc.buf);
    const std::size_t alloc_elems = std::max(needed_elems, static_cast<std::size_t>(256 * 1024));
    MASK_CUDA_CHECK(cudaMalloc(&sc.buf, alloc_elems * sizeof(float)));
    sc.elems = alloc_elems;
  }
  return sc;
}

}  // namespace

void muse_attn_init_smem_attributes() {
  int dev = 0;
  MASK_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(g_attn_mu);
  auto& info = get_attn_dev_locked(dev);
  if (info.major >= 8 && info.max_optin >= sizeof(ParallelSlabSmem) && !info.slab_configured) {
    MASK_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(muse_attn_parallel_slab_kernel<0>),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ParallelSlabSmem))));
    MASK_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(muse_attn_parallel_slab_kernel<1>),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ParallelSlabSmem))));
    MASK_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(muse_attn_parallel_slab_kernel<2>),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ParallelSlabSmem))));
    info.slab_configured = true;
  }
}

void muse_qk_norm_rope_store_kv(
    __nv_bfloat16* Q, __nv_bfloat16* K, const __nv_bfloat16* V,
    const KvLayerView& kv,
    int T, int pos0, int n_q_heads, int n_kv_heads, int head_dim,
    float rms_eps, float qk_scale_factor, float rope_theta,
    cudaStream_t stream) {
  if (T <= 0) return;
  (void)head_dim;
  const dim3 grid(static_cast<unsigned int>(T),
                  static_cast<unsigned int>(n_q_heads + n_kv_heads));
  muse_qk_norm_rope_store_kv_kernel<<<grid, 32, 0, stream>>>(
      Q, K, V, kv.k_buf, kv.v_buf, kv.mode, kv.is_sliding, kv.capacity,
      T, pos0, n_q_heads, n_kv_heads, rms_eps, qk_scale_factor, rope_theta);
}

void muse_kv_store_from_y(
    const StepState* step_dev,
    const float* y, std::size_t y_seg_stride, int y_seg, int y_stride,
    int k_off, int v_off,
    const __nv_bfloat16* k_norm_w,
    const float* rope_freq,
    const KvLayerView& kv,
    int n_tok, int n_kv_heads, float rms_eps,
    const TreeState* tree_dev, bool write_to_node_buf,
    cudaStream_t stream,
    bool dynamic_ntok_guard) {
  if (n_tok <= 0) return;
  const bool to_node = (tree_dev != nullptr || write_to_node_buf);
  KvStoreFromYArgs a{};
  a.step = step_dev;
  a.tree = tree_dev;
  a.y = y;
  a.k_norm_w = k_norm_w;
  a.rope_freq = rope_freq;
  a.k_dst = to_node ? kv.node_k : kv.k_buf;
  a.v_dst = to_node ? kv.node_v : kv.v_buf;
  a.y_seg_stride = y_seg_stride;
  a.y_seg = static_cast<std::uint32_t>(y_seg);
  a.y_stride = static_cast<std::uint32_t>(y_stride);
  a.k_off = static_cast<std::uint32_t>(k_off);
  a.v_off = static_cast<std::uint32_t>(v_off);
  a.n_kv_heads = static_cast<std::uint32_t>(n_kv_heads);
  a.capacity = static_cast<std::uint32_t>(kv.capacity);
  a.mode = kv.mode;
  a.is_sliding = kv.is_sliding ? 1u : 0u;
  a.write_node_slot = to_node ? 1u : 0u;
  a.dynamic_ntok_guard = dynamic_ntok_guard ? 1u : 0u;
  a.rms_eps = rms_eps;

  const dim3 grid(static_cast<unsigned int>(n_kv_heads), static_cast<unsigned int>(n_tok));
  muse_kv_store_from_y_kernel<<<grid, 32, 0, stream>>>(a);
}

void muse_kv_expand_to_bf16(
    const KvLayerView& kv,
    const StepState* step_dev,
    int static_total_tokens,
    int n_new_tok,
    int n_kv_heads,
    __nv_bfloat16* dst_k_bf16,
    __nv_bfloat16* dst_v_bf16,
    cudaStream_t stream) {
  if (kv.is_sliding || kv.mode == KvCacheMode::BF16) return;
  const int max_tok = (step_dev != nullptr)
                          ? ((static_total_tokens > 0 && static_total_tokens < kv.capacity)
                                 ? static_total_tokens
                                 : kv.capacity)
                          : static_total_tokens;
  if (max_tok <= 0) return;
  const std::uint64_t total_chunks = static_cast<std::uint64_t>(max_tok) * n_kv_heads * 16u;
  const unsigned int grid = static_cast<unsigned int>((total_chunks + 255u) / 256u);
  if (kv.mode == KvCacheMode::FP8) {
    muse_kv_expand_to_bf16_kernel<1><<<grid, 256, 0, stream>>>(
        kv.k_buf, kv.v_buf, step_dev, static_cast<std::uint32_t>(static_total_tokens),
        static_cast<std::uint32_t>(n_new_tok), static_cast<std::uint32_t>(n_kv_heads),
        dst_k_bf16, dst_v_bf16);
  } else {
    muse_kv_expand_to_bf16_kernel<2><<<grid, 256, 0, stream>>>(
        kv.k_buf, kv.v_buf, step_dev, static_cast<std::uint32_t>(static_total_tokens),
        static_cast<std::uint32_t>(n_new_tok), static_cast<std::uint32_t>(n_kv_heads),
        dst_k_bf16, dst_v_bf16);
  }
}

void muse_attn_gqa16_splitkv(const AttnSplitKvArgs& args, cudaStream_t stream) {
  if (args.n_tok <= 0) return;
  const std::uint32_t n_slice = static_cast<std::uint32_t>(std::max(1, args.n_slice));
  const int group = args.n_q_heads / args.n_kv_heads;

  int n_sm = 40;
  bool slab_ok = false;
  {
    int dev = 0;
    MASK_CUDA_CHECK(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lk(g_attn_mu);
    auto& info = get_attn_dev_locked(dev);
    n_sm = info.n_sm;
    slab_ok = info.slab_configured && (info.major >= 8);
  }

  // Check if we can use the fast Multi-Query Shared-KV FlashAttention path!
  // Activates for M >= 8 when n_q_heads % 4 == 0 and group is 4 or 16 (covers Target M=16 verify,
  // Target 16-node Draft-Tree verify, Target M=64..256 prefill, AND DFlash2 M=16 block attention!).
  const bool use_mq =
      (args.n_tok >= 8) && ((args.n_q_heads % 4) == 0) && (args.n_q_heads <= 32) &&
      (group == 4 || group == 16);

  // Determine effective KV pointers & mode (supporting pre-expanded BF16 for wide global prefill!)
  const bool use_expanded =
      (!args.kv.is_sliding && args.kv.mode != KvCacheMode::BF16 &&
       args.expanded_k_bf16 != nullptr && args.expanded_v_bf16 != nullptr &&
       args.tree_dev == nullptr && !args.use_node_block_kv);
  const int eff_mode =
      (args.kv.is_sliding || args.kv.mode == KvCacheMode::BF16 || use_expanded)
          ? 0
          : ((args.kv.mode == KvCacheMode::FP8) ? 1 : 2);

  AttnKernelParams p{};
  p.step = args.step_dev;
  p.tree = args.tree_dev;
  p.y = args.y;
  p.q_bf16 = args.q_bf16;
  p.q_norm_w = args.q_norm_w;
  p.rope_freq = args.rope_freq;
  p.kv_k = use_expanded ? static_cast<const void*>(args.expanded_k_bf16) : args.kv.k_buf;
  p.kv_v = use_expanded ? static_cast<const void*>(args.expanded_v_bf16) : args.kv.v_buf;
  p.node_k = args.kv.node_k;
  p.node_v = args.kv.node_v;
  p.part = args.part_buf;
  p.y_seg_stride = args.y_seg_stride;
  p.y_seg = static_cast<std::uint32_t>(args.y_seg);
  p.y_stride = static_cast<std::uint32_t>(args.y_stride);
  p.q_off = static_cast<std::uint32_t>(args.q_off);
  p.pos0_static = static_cast<std::uint32_t>(args.pos0_static);
  p.n_tok = static_cast<std::uint32_t>(args.n_tok);
  p.n_q_heads = static_cast<std::uint32_t>(args.n_q_heads);
  p.n_kv_heads = static_cast<std::uint32_t>(args.n_kv_heads);
  p.capacity = static_cast<std::uint32_t>(args.kv.capacity);
  p.window = static_cast<std::uint32_t>(args.sliding_window);
  p.causal = static_cast<std::uint32_t>(args.causal);
  p.tpc = static_cast<std::uint32_t>(std::max(1, args.tpc));
  p.n_slice = n_slice;
  p.spc = 1u;
  p.is_sliding = args.kv.is_sliding ? 1u : 0u;
  p.use_node_block_kv = args.use_node_block_kv ? 1u : 0u;
  p.rms_eps = args.rms_eps;
  p.qk_scale_factor = args.qk_scale_factor;

  if (use_mq) {
    // Short-context parallel_slab (sm_80+, M==16, !tree, !node_block, global, guaranteed <= n_slice*256 keys!)
    const bool slab_fits_keys =
        (args.sliding_window == 0) &&
        ((args.step_dev == nullptr && (args.pos0_static + args.n_tok) <= static_cast<int>(n_slice) * 256) ||
         (args.step_dev != nullptr && n_slice == 2u));  // ctx_bucket <= 512 graph guarantees pos0 + 16 <= 512!
    const bool use_slab = slab_ok && slab_fits_keys && (args.n_tok == 16) && (args.tree_dev == nullptr) &&
                          !args.use_node_block_kv && (args.causal != 0) &&
                          (static_cast<int>(n_slice) * args.n_q_heads <= n_sm);
    if (use_slab) {
      const dim3 sgrid(n_slice, static_cast<unsigned int>(args.n_q_heads));
      if (eff_mode == 0) {
        muse_attn_parallel_slab_kernel<0><<<sgrid, 512, sizeof(ParallelSlabSmem), stream>>>(p);
      } else if (eff_mode == 1) {
        muse_attn_parallel_slab_kernel<1><<<sgrid, 512, sizeof(ParallelSlabSmem), stream>>>(p);
      } else {
        muse_attn_parallel_slab_kernel<2><<<sgrid, 512, sizeof(ParallelSlabSmem), stream>>>(p);
      }
    } else {
      // Pick G=8 for 16:1 GQA on quantized global KV (n_slice>=16) or very wide splits (n_slice>=32),
      // else G=4 so SWA BF16 at n_slice=16 launches 16x8 = 128 CTAs (100% SM saturation on 4090!).
      const bool use_g8 =
          (group == 16) && (args.n_tok <= 16) &&
          ((eff_mode != 0 && n_slice >= 16u) || (n_slice >= 32u));
      const unsigned int n_q_blk = static_cast<unsigned int>((args.n_tok + 15) / 16);
      if (use_g8) {
        const dim3 mgrid(n_slice, static_cast<unsigned int>(args.n_q_heads / 8), n_q_blk);
        if (eff_mode == 0) muse_attn_mq16_splitkv_kernel<0, 8><<<mgrid, 256, 0, stream>>>(p);
        else if (eff_mode == 1) muse_attn_mq16_splitkv_kernel<1, 8><<<mgrid, 256, 0, stream>>>(p);
        else muse_attn_mq16_splitkv_kernel<2, 8><<<mgrid, 256, 0, stream>>>(p);
      } else {
        const dim3 mgrid(n_slice, static_cast<unsigned int>(args.n_q_heads / 4), n_q_blk);
        if (eff_mode == 0) muse_attn_mq16_splitkv_kernel<0, 4><<<mgrid, 128, 0, stream>>>(p);
        else if (eff_mode == 1) muse_attn_mq16_splitkv_kernel<1, 4><<<mgrid, 128, 0, stream>>>(p);
        else muse_attn_mq16_splitkv_kernel<2, 4><<<mgrid, 128, 0, stream>>>(p);
      }
    }

    MqMergeQuantParams mg{};
    mg.part = reinterpret_cast<const AttnMqPartial*>(args.part_buf);
    mg.y = args.y;
    mg.out_f32 = args.out_f32;
    mg.out_bf16 = args.out_bf16;
    if (args.quant_out != nullptr) {
      mg.codes = args.quant_out->codes;
      mg.codes_hi = args.quant_act16 ? args.quant_out->codes_hi : nullptr;
      mg.scale = args.quant_out->scale;
      mg.gsum = args.quant_out->gsum;
      mg.code_stride = static_cast<std::uint32_t>(args.quant_out->code_stride);
      mg.gsum_stride = static_cast<std::uint32_t>(args.quant_out->gsum_stride);
      mg.act16 = args.quant_act16 ? 1u : 0u;
    }
    mg.y_seg_stride = args.y_seg_stride;
    mg.y_seg = static_cast<std::uint32_t>(args.y_seg);
    mg.y_stride = static_cast<std::uint32_t>(args.y_stride);
    mg.gate_off = args.gate_off;
    mg.n_q_heads = static_cast<std::uint32_t>(args.n_q_heads);
    mg.n_slice = n_slice;

    muse_attn_mq_merge_gate_quant_kernel<<<static_cast<unsigned int>(args.n_tok), 512, 0, stream>>>(mg);
    return;
  }

  // Fallback / M=1..7 path: 16:1 GQA Shared-KV Split-KV FlashDecoding (optimal for single-token!)
  const std::uint32_t tpc = static_cast<std::uint32_t>(std::max(1, args.tpc));
  const std::uint32_t n_tg = (static_cast<std::uint32_t>(args.n_tok) + tpc - 1u) / tpc;
  std::uint32_t spc = 1u;
  while (spc < n_slice &&
         static_cast<std::uint32_t>(args.n_kv_heads) * n_tg * ((n_slice + spc - 1u) / spc) >
             static_cast<std::uint32_t>(n_sm) * 2u) {
    spc *= 2u;
  }
  const std::uint32_t nz = (n_slice + spc - 1u) / spc;
  p.spc = spc;

  const dim3 grid(static_cast<unsigned int>(args.n_kv_heads), n_tg, nz);
  if (eff_mode == 0) {
    muse_attn_gqa16_splitkv_kernel<0><<<grid, 256, 0, stream>>>(p);
  } else if (eff_mode == 1) {
    muse_attn_gqa16_splitkv_kernel<1><<<grid, 256, 0, stream>>>(p);
  } else {
    muse_attn_gqa16_splitkv_kernel<2><<<grid, 256, 0, stream>>>(p);
  }

  AttnMergeParams mg{};
  mg.part = args.part_buf;
  mg.y = args.y;
  mg.out_f32 = args.out_f32;
  mg.out_bf16 = args.out_bf16;
  mg.y_seg_stride = args.y_seg_stride;
  mg.y_seg = static_cast<std::uint32_t>(args.y_seg);
  mg.y_stride = static_cast<std::uint32_t>(args.y_stride);
  mg.gate_off = args.gate_off;
  mg.n_tok = static_cast<std::uint32_t>(args.n_tok);
  mg.n_q_heads = static_cast<std::uint32_t>(args.n_q_heads);
  mg.n_kv_heads = static_cast<std::uint32_t>(args.n_kv_heads);
  mg.tpc = tpc;
  mg.n_slice = n_slice;

  if (args.quant_out != nullptr && args.n_q_heads <= 32 && (args.n_q_heads % 2) == 0) {
    mg.codes = args.quant_out->codes;
    mg.codes_hi = args.quant_act16 ? args.quant_out->codes_hi : nullptr;
    mg.scale = args.quant_out->scale;
    mg.gsum = args.quant_out->gsum;
    mg.code_stride = static_cast<std::uint32_t>(args.quant_out->code_stride);
    mg.gsum_stride = static_cast<std::uint32_t>(args.quant_out->gsum_stride);
    mg.act16 = args.quant_act16 ? 1u : 0u;
    muse_attn_gqa16_merge_gate_quant_kernel<<<static_cast<unsigned int>(args.n_tok), 512, 0, stream>>>(mg);
  } else {
    const dim3 mgrid(static_cast<unsigned int>(args.n_kv_heads), n_tg);
    muse_attn_merge_gate_kernel<<<mgrid, 256, 0, stream>>>(mg);
  }
}

void muse_attention_forward(
    const __nv_bfloat16* Q, const KvLayerView& kv, __nv_bfloat16* Out,
    int T, int pos0, int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, cudaStream_t stream) {
  if (T <= 0) return;
  (void)head_dim;
  const int eff_ctx = kv.is_sliding ? std::min(pos0 + T, sliding_window) : (pos0 + T);
  const int n_slice = (eff_ctx <= 512) ? 2 : ((eff_ctx <= 2048) ? 4 : ((eff_ctx <= 8192) ? 8 : 16));
  const std::size_t gqa_need =
      static_cast<std::size_t>(T) * n_kv_heads * n_slice * kAttnPartStride;
  const std::size_t mq_need =
      static_cast<std::size_t>(T) * n_q_heads * n_slice * kAttnMqPartialFloats;
  auto& sc = get_attn_scratch(std::max(gqa_need, mq_need));

  AttnSplitKvArgs args{};
  args.step_dev = nullptr;
  args.pos0_static = pos0;
  args.q_bf16 = Q;
  args.kv = kv;
  args.part_buf = sc.buf;
  args.out_bf16 = Out;
  args.n_tok = T;
  args.n_q_heads = n_q_heads;
  args.n_kv_heads = n_kv_heads;
  args.sliding_window = kv.is_sliding ? sliding_window : 0;
  args.causal = 1;
  args.tpc = 1;
  args.n_slice = n_slice;
  muse_attn_gqa16_splitkv(args, stream);
}

void muse_tree_commit_kv(
    const StepState* step_dev, const TreeState* tree_dev,
    const KvLayerView& kv, int n_kv_heads, cudaStream_t stream) {
  const std::uint32_t hb = static_cast<std::uint32_t>(kv_head_bytes(kv.mode, kv.is_sliding));
  muse_tree_commit_kv_kernel<<<static_cast<unsigned int>(n_kv_heads), 256, 0, stream>>>(
      step_dev, tree_dev,
      static_cast<const std::uint8_t*>(kv.node_k),
      static_cast<const std::uint8_t*>(kv.node_v),
      static_cast<std::uint8_t*>(kv.k_buf),
      static_cast<std::uint8_t*>(kv.v_buf),
      static_cast<std::uint32_t>(n_kv_heads),
      static_cast<std::uint32_t>(kv.capacity),
      hb, kv.is_sliding ? 1u : 0u);
}

void muse_tree_commit_kv_batch(
    const StepState* step_dev, const TreeState* tree_dev,
    const TreeCommitLayerDesc* descs_dev, int n_layers, int n_kv_heads,
    cudaStream_t stream) {
  if (n_layers <= 0 || n_kv_heads <= 0) return;
  const dim3 grid(static_cast<unsigned int>(n_kv_heads), static_cast<unsigned int>(n_layers));
  muse_tree_commit_kv_batch_kernel<<<grid, 256, 0, stream>>>(
      step_dev, tree_dev, descs_dev, static_cast<std::uint32_t>(n_kv_heads));
}

namespace {

__global__ void __launch_bounds__(32) muse_extract_qkv_from_y_kernel(
    const float* __restrict__ y,
    std::uint64_t y_seg_stride, std::uint32_t y_seg, std::uint32_t y_stride,
    std::uint32_t q_off, std::uint32_t k_off, std::uint32_t v_off,
    std::uint32_t n_q_heads, std::uint32_t n_kv_heads, float rms_eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint64_t row_base = static_cast<std::uint64_t>(t) * y_stride;

  if (h < n_q_heads) {
    const std::uint64_t base = row_base + q_off + h * 128u;
    float q0 = ld_parts_f(y, y_seg_stride, y_seg, base + lane);
    float q1 = ld_parts_f(y, y_seg_stride, y_seg, base + lane + 32);
    float q2 = ld_parts_f(y, y_seg_stride, y_seg, base + lane + 64);
    float q3 = ld_parts_f(y, y_seg_stride, y_seg, base + lane + 96);
    const float ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
    __nv_bfloat16* dst = q_out + (static_cast<std::size_t>(t) * n_q_heads + h) * 128u;
    dst[lane]      = __float2bfloat16(q0 * inv_rms);
    dst[lane + 32] = __float2bfloat16(q1 * inv_rms);
    dst[lane + 64] = __float2bfloat16(q2 * inv_rms);
    dst[lane + 96] = __float2bfloat16(q3 * inv_rms);
  } else {
    const std::uint32_t kvh = h - n_q_heads;
    const std::uint64_t kbase = row_base + k_off + kvh * 128u;
    float k0 = ld_parts_f(y, y_seg_stride, y_seg, kbase + lane);
    float k1 = ld_parts_f(y, y_seg_stride, y_seg, kbase + lane + 32);
    float k2 = ld_parts_f(y, y_seg_stride, y_seg, kbase + lane + 64);
    float k3 = ld_parts_f(y, y_seg_stride, y_seg, kbase + lane + 96);
    const float ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
    const std::size_t kv_slot = (static_cast<std::size_t>(t) * n_kv_heads + kvh) * 128u;
    __nv_bfloat16* kdst = k_out + kv_slot;
    kdst[lane]      = __float2bfloat16(k0 * inv_rms);
    kdst[lane + 32] = __float2bfloat16(k1 * inv_rms);
    kdst[lane + 64] = __float2bfloat16(k2 * inv_rms);
    kdst[lane + 96] = __float2bfloat16(k3 * inv_rms);

    const std::uint64_t vbase = row_base + v_off + kvh * 128u;
    __nv_bfloat16* vdst = v_out + kv_slot;
    vdst[lane]      = __float2bfloat16(ld_parts_f(y, y_seg_stride, y_seg, vbase + lane));
    vdst[lane + 32] = __float2bfloat16(ld_parts_f(y, y_seg_stride, y_seg, vbase + lane + 32));
    vdst[lane + 64] = __float2bfloat16(ld_parts_f(y, y_seg_stride, y_seg, vbase + lane + 64));
    vdst[lane + 96] = __float2bfloat16(ld_parts_f(y, y_seg_stride, y_seg, vbase + lane + 96));
  }
}

__global__ void __launch_bounds__(32) muse_qk_norm_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    std::uint32_t n_q_heads, std::uint32_t n_kv_heads, float rms_eps) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x);
  __nv_bfloat16* ptr = (h < n_q_heads)
                           ? (q + (static_cast<std::size_t>(t) * n_q_heads + h) * 128u)
                           : (k + (static_cast<std::size_t>(t) * n_kv_heads + (h - n_q_heads)) * 128u);
  float v0 = __bfloat162float(ptr[lane]);
  float v1 = __bfloat162float(ptr[lane + 32]);
  float v2 = __bfloat162float(ptr[lane + 64]);
  float v3 = __bfloat162float(ptr[lane + 96]);
  const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
  ptr[lane]      = __float2bfloat16(v0 * inv_rms);
  ptr[lane + 32] = __float2bfloat16(v1 * inv_rms);
  ptr[lane + 64] = __float2bfloat16(v2 * inv_rms);
  ptr[lane + 96] = __float2bfloat16(v3 * inv_rms);
}

__global__ void __launch_bounds__(512) muse_gate_quant_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ attn_bf16,
    const float* __restrict__ y,
    std::uint64_t y_seg_stride, std::uint32_t y_seg, std::uint32_t y_stride,
    std::int32_t gate_off,
    std::int8_t* __restrict__ codes,
    std::int8_t* __restrict__ codes_hi,
    float* __restrict__ scale,
    std::int32_t* __restrict__ gsum,
    std::uint32_t code_stride, std::uint32_t gsum_stride,
    std::uint32_t n_q_heads, std::uint32_t act16) {
  __shared__ float sm_red[16];
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t warp = threadIdx.x >> 5;   // 0..15
  const std::uint32_t lane = threadIdx.x & 31u;  // 0..31
  const std::uint32_t n_groups = (n_q_heads * 128u) >> 8;

  float reg_v[8];
  float local_amax = 0.0f;

  if (warp < n_groups) {
    const std::uint32_t h = warp * 2u + (lane >> 4);
    const std::uint32_t d0 = (lane & 15u) * 8u;
    const std::uint64_t idx = static_cast<std::uint64_t>(tok) * n_q_heads * 128u + h * 128u + d0;
#pragma unroll
    for (int j = 0; j < 8; ++j) reg_v[j] = __bfloat162float(attn_bf16[idx + j]);

    if (gate_off >= 0 && y != nullptr) {
      float gate[8];
      ld8_parts_f(y, y_seg_stride, y_seg,
                  static_cast<std::uint64_t>(tok) * y_stride +
                      static_cast<std::uint32_t>(gate_off) + h * 128u + d0,
                  gate);
#pragma unroll
      for (int j = 0; j < 8; ++j) reg_v[j] *= sigmoid_f(gate[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) local_amax = fmaxf(local_amax, fabsf(reg_v[j]));
  }

  local_amax = warp_reduce_max_nonneg(local_amax);
  if (lane == 0u) sm_red[warp] = local_amax;
  __syncthreads();
  if (warp == 0u) {
    float mx = (lane < 16u) ? sm_red[lane] : 0.0f;
    mx = warp_reduce_max_nonneg(mx);
    if (lane == 0u) sm_red[0] = mx;
  }
  __syncthreads();

  if (warp >= n_groups) return;
  const float amax = sm_red[0];
  const float lim = (act16 != 0u) ? 32639.0f : 127.0f;
  float sc = fmaxf(amax / lim, 5.9604645e-8f);
  if (act16 == 0u) {
    sc = __half2float(__float2half_rn(sc));
    if (isinf(sc)) sc = 65504.0f;
  }
  if (threadIdx.x == 0u) scale[tok] = sc;

  const std::int32_t ilim = static_cast<std::int32_t>(lim);
  unsigned long long lo = 0ull;
  unsigned long long hi = 0ull;
  std::int32_t gs = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    std::int32_t c = __float2int_rn(reg_v[j] / sc);
    c = max(-ilim, min(ilim, c));
    gs += c;
    const std::int32_t l = static_cast<std::int32_t>(static_cast<std::int8_t>(c & 0xFF));
    lo |= static_cast<unsigned long long>(static_cast<std::uint8_t>(l)) << (8u * j);
    hi |= static_cast<unsigned long long>(static_cast<std::uint8_t>((c - l) >> 8)) << (8u * j);
  }
  const std::uint32_t q = lane & 3u;
  const std::uint64_t at = static_cast<std::uint64_t>(tok) * code_stride + warp * 256u +
                           (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
  *reinterpret_cast<std::uint32_t*>(codes + at) = static_cast<std::uint32_t>(lo);
  *reinterpret_cast<std::uint32_t*>(codes + at + 64u) = static_cast<std::uint32_t>(lo >> 32);
  if (act16 != 0u) {
    *reinterpret_cast<std::uint32_t*>(codes_hi + at) = static_cast<std::uint32_t>(hi);
    *reinterpret_cast<std::uint32_t*>(codes_hi + at + 64u) = static_cast<std::uint32_t>(hi >> 32);
  }
  gs = warp_reduce_sum_i(gs);
  if (lane == 0u) gsum[static_cast<std::uint64_t>(tok) * gsum_stride + warp] = gs;
}

}  // namespace

void muse_extract_qkv_from_y(
    const float* y, std::size_t y_seg_stride, int y_seg, int y_stride,
    int q_off, int k_off, int v_off,
    int n_tok, int n_q_heads, int n_kv_heads, float rms_eps,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    cudaStream_t stream) {
  if (n_tok <= 0) return;
  const dim3 grid(static_cast<unsigned int>(n_q_heads + n_kv_heads), static_cast<unsigned int>(n_tok));
  muse_extract_qkv_from_y_kernel<<<grid, 32, 0, stream>>>(
      y, static_cast<std::uint64_t>(y_seg_stride), static_cast<std::uint32_t>(y_seg),
      static_cast<std::uint32_t>(y_stride), static_cast<std::uint32_t>(q_off),
      static_cast<std::uint32_t>(k_off), static_cast<std::uint32_t>(v_off),
      static_cast<std::uint32_t>(n_q_heads), static_cast<std::uint32_t>(n_kv_heads),
      rms_eps, q_out, k_out, v_out);
}

void muse_qk_norm_inplace_bf16(
    __nv_bfloat16* q, __nv_bfloat16* k,
    int n_tok, int n_q_heads, int n_kv_heads, float rms_eps,
    cudaStream_t stream) {
  if (n_tok <= 0) return;
  const dim3 grid(static_cast<unsigned int>(n_q_heads + n_kv_heads), static_cast<unsigned int>(n_tok));
  muse_qk_norm_inplace_bf16_kernel<<<grid, 32, 0, stream>>>(
      q, k, static_cast<std::uint32_t>(n_q_heads), static_cast<std::uint32_t>(n_kv_heads), rms_eps);
}

void muse_gate_quant_from_bf16(
    const __nv_bfloat16* attn_bf16,
    const float* y, std::size_t y_seg_stride, int y_seg, int y_stride, int gate_off,
    const ActQuantBufs* quant_out, bool quant_act16,
    int n_tok, int n_q_heads, cudaStream_t stream) {
  if (n_tok <= 0 || quant_out == nullptr) return;
  muse_gate_quant_from_bf16_kernel<<<static_cast<unsigned int>(n_tok), 512, 0, stream>>>(
      attn_bf16, y, static_cast<std::uint64_t>(y_seg_stride), static_cast<std::uint32_t>(y_seg),
      static_cast<std::uint32_t>(y_stride), gate_off,
      quant_out->codes, quant_act16 ? quant_out->codes_hi : nullptr,
      quant_out->scale, quant_out->gsum,
      static_cast<std::uint32_t>(quant_out->code_stride),
      static_cast<std::uint32_t>(quant_out->gsum_stride),
      static_cast<std::uint32_t>(n_q_heads), quant_act16 ? 1u : 0u);
}

}  // namespace mask::kernels
