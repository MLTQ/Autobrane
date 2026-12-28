#include "kernels/dflash/dflash.h"

#include "core/mask_cuda_check.h"
#include "kernels/common/quant_codecs.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

namespace mask::kernels {
namespace {

constexpr std::uint32_t kNone = 0xFFFFFFFFu;
constexpr std::uint32_t kMaxTopK = 32u;
constexpr std::uint32_t kGemvWarps = 16u;
constexpr std::uint32_t kGemvBatch = 4u;

__device__ __forceinline__ void mma_dfl_bf16_or_f16(
    float c[4], std::uint32_t a0, std::uint32_t a1,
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

__device__ __forceinline__ std::uint32_t pack_dfl2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint32_t q;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(q) : "f"(hi), "f"(lo));
  return q;
#else
  return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
         (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ float bf16_bits_to_f32(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}
#endif

// ---------------------------------------------------------------------------------------------
// Legacy BF16 DFlash2 kernels (kept intact for non-W4A8 fallback & unit tests)
// ---------------------------------------------------------------------------------------------

__global__ void dflash2_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ proj_coeff,
    const __nv_bfloat16* __restrict__ base_kernel,
    __nv_bfloat16* __restrict__ out,
    int block_size, int H, int taps, int group_size, int side) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(block_size) * H;
  if (idx >= total) return;

  const int b = static_cast<int>(idx / H);
  const int c = static_cast<int>(idx % H);
  const int num_groups = H / group_size;
  const int g = c / group_size;
  const int proj_stride_b = 2 * taps * num_groups;

  float acc = 0.0f;
  for (int tap = 0; tap < taps; ++tap) {
    if (b >= tap) {
      const float base =
          __bfloat162float(base_kernel[(static_cast<std::size_t>(side) * taps + tap) * H + c]);
      const float delta =
          __bfloat162float(proj_coeff[static_cast<std::size_t>(b) * proj_stride_b +
                                      (side * taps + tap) * num_groups + g]);
      const float x = __bfloat162float(hidden[static_cast<std::size_t>(b - tap) * H + c]);
      acc += (base + delta) * x;
    }
  }
  out[idx] = __float2bfloat16(acc);
}

__device__ __forceinline__ void apply_rope_pair(float& a, float& b, float angle) {
  float s, c;
  __sincosf(angle, &s, &c);
  const float na = a * c - b * s;
  const float nb = b * c + a * s;
  a = na;
  b = nb;
}

__global__ void dflash2_store_ctx_kv_kernel(
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int pos0, int n_kv_heads, int sliding_window, float rms_eps, float rope_theta) {
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int pos = pos0 + t;

  __nv_bfloat16* kh = K + (static_cast<std::size_t>(t) * n_kv_heads + h) * 128;
  const __nv_bfloat16* vh = V + (static_cast<std::size_t>(t) * n_kv_heads + h) * 128;

  float k0 = __bfloat162float(kh[lane]);
  float k1 = __bfloat162float(kh[lane + 32]);
  float k2 = __bfloat162float(kh[lane + 64]);
  float k3 = __bfloat162float(kh[lane + 96]);

  const float ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
  k0 = k0 * inv_rms * __bfloat162float(k_norm_w[lane]);
  k1 = k1 * inv_rms * __bfloat162float(k_norm_w[lane + 32]);
  k2 = k2 * inv_rms * __bfloat162float(k_norm_w[lane + 64]);
  k3 = k3 * inv_rms * __bfloat162float(k_norm_w[lane + 96]);

  const float freq0 = powf(rope_theta, -static_cast<float>(2 * lane) / 128.0f);
  const float freq1 = powf(rope_theta, -static_cast<float>(2 * (lane + 32)) / 128.0f);
  apply_rope_pair(k0, k2, static_cast<float>(pos) * freq0);
  apply_rope_pair(k1, k3, static_cast<float>(pos) * freq1);

  const int slot = pos % sliding_window;
  __nv_bfloat16* kd = k_cache + (static_cast<std::size_t>(slot) * n_kv_heads + h) * 128;
  __nv_bfloat16* vd = v_cache + (static_cast<std::size_t>(slot) * n_kv_heads + h) * 128;
  kd[lane] = __float2bfloat16(k0);
  kd[lane + 32] = __float2bfloat16(k1);
  kd[lane + 64] = __float2bfloat16(k2);
  kd[lane + 96] = __float2bfloat16(k3);
  vd[lane] = vh[lane];
  vd[lane + 32] = vh[lane + 32];
  vd[lane + 64] = vh[lane + 64];
  vd[lane + 96] = vh[lane + 96];
}

__global__ void dflash2_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int pos0, int n_q_heads, int n_kv_heads, float rms_eps, float rope_theta) {
  const int t = static_cast<int>(blockIdx.x);
  const int h_idx = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int pos = pos0 + t;

  const bool is_q = (h_idx < n_q_heads);
  const int h = is_q ? h_idx : (h_idx - n_q_heads);
  __nv_bfloat16* ptr = is_q ? (Q + (static_cast<std::size_t>(t) * n_q_heads + h) * 128)
                            : (K + (static_cast<std::size_t>(t) * n_kv_heads + h) * 128);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

  float v0 = __bfloat162float(ptr[lane]);
  float v1 = __bfloat162float(ptr[lane + 32]);
  float v2 = __bfloat162float(ptr[lane + 64]);
  float v3 = __bfloat162float(ptr[lane + 96]);

  const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
  v0 = v0 * inv_rms * __bfloat162float(nw[lane]);
  v1 = v1 * inv_rms * __bfloat162float(nw[lane + 32]);
  v2 = v2 * inv_rms * __bfloat162float(nw[lane + 64]);
  v3 = v3 * inv_rms * __bfloat162float(nw[lane + 96]);

  const float freq0 = powf(rope_theta, -static_cast<float>(2 * lane) / 128.0f);
  const float freq1 = powf(rope_theta, -static_cast<float>(2 * (lane + 32)) / 128.0f);
  apply_rope_pair(v0, v2, static_cast<float>(pos) * freq0);
  apply_rope_pair(v1, v3, static_cast<float>(pos) * freq1);

  ptr[lane] = __float2bfloat16(v0);
  ptr[lane + 32] = __float2bfloat16(v1);
  ptr[lane + 64] = __float2bfloat16(v2);
  ptr[lane + 96] = __float2bfloat16(v3);
}

__global__ void dflash2_block_attention_kernel(
    const __nv_bfloat16* __restrict__ Q_blk,
    const __nv_bfloat16* __restrict__ K_blk,
    const __nv_bfloat16* __restrict__ V_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ Out_blk,
    int block_size, int pos0, int n_q_heads, int n_kv_heads, int sliding_window) {
  const int qh = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kNumWarps = 4;

  const int kvh = qh / (n_q_heads / n_kv_heads);
  const int q_pos = pos0 + b;
  const int ctx_start = max(0, q_pos - sliding_window + 1);
  const int ctx_end = pos0;
  const int total_keys = max(0, ctx_end - ctx_start) + block_size;

  const __nv_bfloat16* qp = Q_blk + (static_cast<std::size_t>(b) * n_q_heads + qh) * 128;
  const float scale = 1.0f / sqrtf(128.0f);
  const float q0 = __bfloat162float(qp[lane]) * scale;
  const float q1 = __bfloat162float(qp[lane + 32]) * scale;
  const float q2 = __bfloat162float(qp[lane + 64]) * scale;
  const float q3 = __bfloat162float(qp[lane + 96]) * scale;

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const int n_ctx = max(0, ctx_end - ctx_start);
  for (int ki = warp; ki < total_keys; ki += kNumWarps) {
    const __nv_bfloat16* kd;
    const __nv_bfloat16* vd;
    if (ki < n_ctx) {
      const int slot = (ctx_start + ki) % sliding_window;
      kd = k_cache + (static_cast<std::size_t>(slot) * n_kv_heads + kvh) * 128;
      vd = v_cache + (static_cast<std::size_t>(slot) * n_kv_heads + kvh) * 128;
    } else {
      const int bi = ki - n_ctx;
      kd = K_blk + (static_cast<std::size_t>(bi) * n_kv_heads + kvh) * 128;
      vd = V_blk + (static_cast<std::size_t>(bi) * n_kv_heads + kvh) * 128;
    }

    const float dot = warp_reduce_sum(
        q0 * __bfloat162float(kd[lane]) +
        q1 * __bfloat162float(kd[lane + 32]) +
        q2 * __bfloat162float(kd[lane + 64]) +
        q3 * __bfloat162float(kd[lane + 96]));
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
    o0 = o0 * exp_old + exp_cur * __bfloat162float(vd[lane]);
    o1 = o1 * exp_old + exp_cur * __bfloat162float(vd[lane + 32]);
    o2 = o2 * exp_old + exp_cur * __bfloat162float(vd[lane + 64]);
    o3 = o3 * exp_old + exp_cur * __bfloat162float(vd[lane + 96]);
    m_max = new_m;
  }

  __shared__ float sm_m[kNumWarps];
  __shared__ float sm_l[kNumWarps];
  __shared__ float sm_o[kNumWarps][128];
  if (lane == 0) {
    sm_m[warp] = m_max;
    sm_l[warp] = l_sum;
  }
  sm_o[warp][lane] = o0;
  sm_o[warp][lane + 32] = o1;
  sm_o[warp][lane + 64] = o2;
  sm_o[warp][lane + 96] = o3;
  __syncthreads();

  if (warp == 0) {
    float gm = -FLT_MAX;
    for (int w = 0; w < kNumWarps; ++w) {
      if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
    }
    float gl = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int w = 0; w < kNumWarps; ++w) {
      if (sm_l[w] > 0.0f) {
        const float factor = expf(sm_m[w] - gm);
        gl += sm_l[w] * factor;
        r0 += sm_o[w][lane] * factor;
        r1 += sm_o[w][lane + 32] * factor;
        r2 += sm_o[w][lane + 64] * factor;
        r3 += sm_o[w][lane + 96] * factor;
      }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    __nv_bfloat16* op = Out_blk + (static_cast<std::size_t>(b) * n_q_heads + qh) * 128;
    op[lane] = __float2bfloat16(r0 * inv_l);
    op[lane + 32] = __float2bfloat16(r1 * inv_l);
    op[lane + 64] = __float2bfloat16(r2 * inv_l);
    op[lane + 96] = __float2bfloat16(r3 * inv_l);
  }
}

// ---------------------------------------------------------------------------------------------
// Fast 16-warp Tensor-Core BF16 GEMV (Native BF16 MMA + __ldcg streaming weight loads on sm_80+)
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kGemvWarps * 32) dflash2_gemv_bf16_kernel(
    const std::uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    std::uint32_t n_rows, std::uint32_t K, std::uint32_t n_tok) {
  __shared__ float part[kGemvWarps][16][17];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t grp = lane >> 2;
  const std::uint32_t tig = lane & 3u;
  const std::uint32_t r0 = blockIdx.x * 16u;
  const std::uint32_t n_step = K >> 4;
  const std::uint32_t s0 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp) * n_step / kGemvWarps);
  const std::uint32_t s1 =
      static_cast<std::uint32_t>(static_cast<std::uint64_t>(warp + 1u) * n_step / kGemvWarps);

  const bool row_a = (r0 + grp) < n_rows;
  const bool row_b = (r0 + grp + 8u) < n_rows;
  const std::uint16_t* wa = w + static_cast<std::uint64_t>(r0 + grp) * K + tig * 2u;
  const std::uint16_t* wb = wa + static_cast<std::uint64_t>(8u) * K;
  const float* xa = x + static_cast<std::uint64_t>(grp) * K + tig * 2u;
  const float* xb = xa + static_cast<std::uint64_t>(8u) * K;
  const bool tok_a = grp < n_tok;
  const bool tok_b = (grp + 8u) < n_tok;

  float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  auto h2_from_bf16x2 = [](std::uint32_t v) {
    return pack_dfl2(bf16_bits_to_f32(static_cast<std::uint16_t>(v)),
                     bf16_bits_to_f32(static_cast<std::uint16_t>(v >> 16)));
  };
#endif

  for (std::uint32_t sb = s0; sb < s1; sb += kGemvBatch) {
    std::uint32_t wv[kGemvBatch][4];
    float2 xv[kGemvBatch][2][2];
#pragma unroll
    for (std::uint32_t j = 0u; j < kGemvBatch; ++j) {
      const std::uint32_t k = (sb + j) * 16u;
      const bool on = (sb + j) < s1;
      // Use streaming __ldcg loads for conv/selector weights (Strata conv16 trick: avoids L2 thrashing!)
      wv[j][0] = (on && row_a) ? __ldcg(reinterpret_cast<const std::uint32_t*>(wa + k)) : 0u;
      wv[j][2] = (on && row_a) ? __ldcg(reinterpret_cast<const std::uint32_t*>(wa + k + 8u)) : 0u;
      wv[j][1] = (on && row_b) ? __ldcg(reinterpret_cast<const std::uint32_t*>(wb + k)) : 0u;
      wv[j][3] = (on && row_b) ? __ldcg(reinterpret_cast<const std::uint32_t*>(wb + k + 8u)) : 0u;
      const float2 z = make_float2(0.0f, 0.0f);
      xv[j][0][0] = (on && tok_a) ? *reinterpret_cast<const float2*>(xa + k) : z;
      xv[j][0][1] = (on && tok_a) ? *reinterpret_cast<const float2*>(xa + k + 8u) : z;
      xv[j][1][0] = (on && tok_b) ? *reinterpret_cast<const float2*>(xb + k) : z;
      xv[j][1][1] = (on && tok_b) ? *reinterpret_cast<const float2*>(xb + k + 8u) : z;
    }
#pragma unroll
    for (std::uint32_t j = 0u; j < kGemvBatch; ++j) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      // Native BF16 weights feed m16n8k16.f32.bf16.bf16.f32 DIRECTLY with ZERO conversion!
      const std::uint32_t a0 = wv[j][0];
      const std::uint32_t a1 = wv[j][1];
      const std::uint32_t a2 = wv[j][2];
      const std::uint32_t a3 = wv[j][3];
#else
      const std::uint32_t a0 = h2_from_bf16x2(wv[j][0]);
      const std::uint32_t a1 = h2_from_bf16x2(wv[j][1]);
      const std::uint32_t a2 = h2_from_bf16x2(wv[j][2]);
      const std::uint32_t a3 = h2_from_bf16x2(wv[j][3]);
#endif
#pragma unroll
      for (std::uint32_t oc = 0u; oc < 2u; ++oc) {
        mma_dfl_bf16_or_f16(
            c[oc], a0, a1, a2, a3,
            pack_dfl2(xv[j][oc][0].x, xv[j][oc][0].y),
            pack_dfl2(xv[j][oc][1].x, xv[j][oc][1].y));
      }
    }
  }

#pragma unroll
  for (std::uint32_t oc = 0u; oc < 2u; ++oc) {
#pragma unroll
    for (std::uint32_t i = 0u; i < 4u; ++i) {
      part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
    }
  }
  __syncthreads();

  const std::uint32_t row = threadIdx.x >> 4;
  const std::uint32_t tok = threadIdx.x & 15u;
  if (threadIdx.x < 256u && (r0 + row) < n_rows && tok < n_tok) {
    float sum = part[0][row][tok];
#pragma unroll
    for (std::uint32_t ww = 1u; ww < kGemvWarps; ++ww) sum += part[ww][row][tok];
    out[static_cast<std::uint64_t>(tok) * n_rows + r0 + row] = sum;
  }
}

// ---------------------------------------------------------------------------------------------
// Fast 1024-thread Two-Stage Bucket Top-K (exact tie-breaking to lower token ID)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void block_top_1024(
    float* val, const std::uint32_t* key, std::uint32_t n, std::uint32_t n_out,
    std::uint32_t* out_slot, float* out_val,
    float* rv, std::uint32_t* ri, std::uint32_t* rs) {
  for (std::uint32_t round = 0u; round < n_out; ++round) {
    float best = -INFINITY;
    std::uint32_t bk = kNone;
    std::uint32_t bs = kNone;
    for (std::uint32_t s = threadIdx.x; s < n; s += 1024u) {
      const float v = val[s];
      const std::uint32_t kk = key[s];
      if (kk != kNone && (bs == kNone || v > best || (v == best && kk < bk))) {
        best = v;
        bk = kk;
        bs = s;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
      const std::uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
      const std::uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
      if (os != kNone && (bs == kNone || ov > best || (ov == best && ok < bk))) {
        best = ov;
        bk = ok;
        bs = os;
      }
    }
    if ((threadIdx.x & 31u) == 0u) {
      const std::uint32_t w = threadIdx.x >> 5;
      rv[w] = best;
      ri[w] = bk;
      rs[w] = bs;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
      best = rv[0];
      bk = ri[0];
      bs = rs[0];
      for (std::uint32_t w = 1u; w < 32u; ++w) {
        if (rs[w] != kNone && (bs == kNone || rv[w] > best || (rv[w] == best && ri[w] < bk))) {
          best = rv[w];
          bk = ri[w];
          bs = rs[w];
        }
      }
      out_slot[round] = bs;
      out_val[round] = best;
      if (bs != kNone) val[bs] = -INFINITY;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(1024) dflash2_bucket_topk_kernel(
    const float* __restrict__ logits,
    std::uint32_t vocab_size, std::uint32_t top_k,
    std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    float logit_scale, float softcap) {
  extern __shared__ __align__(16) std::uint32_t smu[];
  const std::uint32_t slot = blockIdx.x;
  const std::uint32_t bucket = (vocab_size + 1023u) / 1024u;
  const std::uint32_t n_cand = top_k * bucket;

  float* rv = reinterpret_cast<float*>(smu);
  std::uint32_t* ri = smu + 32u;
  std::uint32_t* rs = smu + 64u;
  std::uint32_t* sel = smu + 96u;
  float* sel_v = reinterpret_cast<float*>(smu + 96u + kMaxTopK);
  float* bmax = reinterpret_cast<float*>(smu + 96u + 2u * kMaxTopK);
  std::uint32_t* bkey = smu + 96u + 2u * kMaxTopK + 1024u;
  float* cval = reinterpret_cast<float*>(bkey + 1024u);
  std::uint32_t* ckey = reinterpret_cast<std::uint32_t*>(cval) + n_cand;

  const float* row = logits + static_cast<std::uint64_t>(slot) * vocab_size;

  float best = -INFINITY;
  std::uint32_t brow = kNone;
  for (std::uint32_t r = threadIdx.x; r < vocab_size; r += 1024u) {
    const float v = row[r];
    if (brow == kNone || v > best) {
      best = v;
      brow = r;
    }
  }
  bmax[threadIdx.x] = best;
  bkey[threadIdx.x] = brow;
  __syncthreads();
  block_top_1024(bmax, bkey, 1024u, top_k, sel, sel_v, rv, ri, rs);

  for (std::uint32_t s = threadIdx.x; s < n_cand; s += 1024u) {
    const std::uint32_t b = sel[s / bucket];
    const std::uint32_t r = b + (s % bucket) * 1024u;
    const bool ok = (b != kNone && r < vocab_size);
    cval[s] = ok ? row[r] : -INFINITY;
    ckey[s] = ok ? r : kNone;
  }
  __syncthreads();
  block_top_1024(cval, ckey, n_cand, top_k, sel, sel_v, rv, ri, rs);

  if (threadIdx.x < top_k) {
    float v = sel_v[threadIdx.x] * logit_scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    const std::uint32_t win_slot = sel[threadIdx.x];
    out_ids[slot * top_k + threadIdx.x] =
        (win_slot != kNone) ? static_cast<std::int32_t>(ckey[win_slot]) : 0;
    out_vals[slot * top_k + threadIdx.x] = v;
  }
}

// ---------------------------------------------------------------------------------------------
// CandidateSelector Lattice Scorers
// ---------------------------------------------------------------------------------------------

__global__ void dflash2_score_lattice_kernel(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const __nv_bfloat16* __restrict__ gate,
    const std::int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    std::int32_t anchor_token_id,
    int num_slots, int top_k, int rank,
    float* __restrict__ out_scores) {
  const int e = static_cast<int>(blockIdx.x);
  const int pc = static_cast<int>(blockIdx.y);
  const int p = pc / top_k;
  const int c = pc % top_k;
  const int lane = static_cast<int>(threadIdx.x);

  const std::int32_t pred_id = (e == 0) ? anchor_token_id : cand_ids[(e - 1) * top_k + p];
  const std::int32_t cand_id = cand_ids[e * top_k + c];

  const __nv_bfloat16* pr = pred_cb + static_cast<std::size_t>(pred_id) * rank;
  const __nv_bfloat16* sr = succ_cb + static_cast<std::size_t>(cand_id) * rank;
  const __nv_bfloat16* gr = gate + static_cast<std::size_t>(e) * rank;

  float dot = 0.0f;
  for (int r = lane; r < rank; r += 32) {
    dot += __bfloat162float(pr[r]) * __bfloat162float(gr[r]) * __bfloat162float(sr[r]);
  }
  dot = warp_reduce_sum(dot);
  if (lane == 0) {
    out_scores[(e * top_k + p) * top_k + c] = unary_logits[e * top_k + c] + dot;
  }
}

__global__ void __launch_bounds__(256) dflash2_score_lattice_from_step_kernel(
    const StepState* __restrict__ step,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const float* __restrict__ gate_f32,
    const std::int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    int top_k, int rank,
    float* __restrict__ out_scores) {
  const int e = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int c = tid & 15;
  const int p = tid >> 4;

  // Fast coalesced shared-memory path for standard DFlash2 (top_k <= 16, rank == 256):
  // Loads each codebook row ONCE via coalesced 128-bit uint4 instead of 16x uncoalesced 2-byte loads!
  if (top_k <= 16 && rank == 256) {
    __shared__ __align__(16) __nv_bfloat16 sm_pred[16][256];
    __shared__ __align__(16) __nv_bfloat16 sm_succ[16][256];
    __shared__ __align__(16) float sm_gate[256];

    const int row = tid >> 4;   // 0..15
    const int chunk = tid & 15; // 0..15 -> 16 BF16s (32 bytes = 2 uint4s) per thread
    sm_gate[tid] = __ldg(gate_f32 + static_cast<std::size_t>(e) * 256 + tid);
    if (row < top_k) {
      const std::int32_t cand_id = cand_ids[e * top_k + row];
      const uint4* sp = reinterpret_cast<const uint4*>(
          succ_cb + static_cast<std::size_t>(cand_id) * 256 + chunk * 16);
      uint4* sd = reinterpret_cast<uint4*>(&sm_succ[row][chunk * 16]);
      sd[0] = __ldg(sp + 0);
      sd[1] = __ldg(sp + 1);

      if (e == 0) {
        if (row == 0) {
          const std::int32_t pred_id = step->tok[0];
          const uint4* pp = reinterpret_cast<const uint4*>(
              pred_cb + static_cast<std::size_t>(pred_id) * 256 + chunk * 16);
          uint4* pd = reinterpret_cast<uint4*>(&sm_pred[0][chunk * 16]);
          pd[0] = __ldg(pp + 0);
          pd[1] = __ldg(pp + 1);
        }
      } else {
        const std::int32_t pred_id = cand_ids[(e - 1) * top_k + row];
        const uint4* pp = reinterpret_cast<const uint4*>(
            pred_cb + static_cast<std::size_t>(pred_id) * 256 + chunk * 16);
        uint4* pd = reinterpret_cast<uint4*>(&sm_pred[row][chunk * 16]);
        pd[0] = __ldg(pp + 0);
        pd[1] = __ldg(pp + 1);
      }
    }
    __syncthreads();

    if (c < top_k && p < top_k) {
      const int pr_row = (e == 0) ? 0 : p;
      const __nv_bfloat16* pr = sm_pred[pr_row];
      const __nv_bfloat16* sr = sm_succ[c];
      float acc = 0.0f;
#pragma unroll 4
      for (int r = 0; r < 256; ++r) {
        acc = fmaf(__bfloat162float(sr[r]), __bfloat162float(pr[r]) * sm_gate[r], acc);
      }
      out_scores[(e * top_k + p) * top_k + c] = unary_logits[e * top_k + c] + acc;
    }
    return;
  }

  if (c >= top_k || p >= top_k) return;

  const std::int32_t pred_id = (e == 0) ? step->tok[0] : cand_ids[(e - 1) * top_k + p];
  const std::int32_t cand_id = cand_ids[e * top_k + c];

  const __nv_bfloat16* pr = pred_cb + static_cast<std::size_t>(pred_id) * rank;
  const __nv_bfloat16* sr = succ_cb + static_cast<std::size_t>(cand_id) * rank;
  const float* gr = gate_f32 + static_cast<std::size_t>(e) * rank;

  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc = fmaf(__bfloat162float(__ldg(sr + r)),
               __bfloat162float(__ldg(pr + r)) * gr[r], acc);
  }
  out_scores[(e * top_k + p) * top_k + c] = unary_logits[e * top_k + c] + acc;
}

// ---------------------------------------------------------------------------------------------
// NEW #4: GPU-Side Single-Graph Speculative Round Kernels
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(32) spec_round_prepare_dflash_gpu_kernel(
    const SpecRoundState* __restrict__ rs,
    StepState* __restrict__ df_ctx_step,
    StepState* __restrict__ df_blk_step,
    int block_size) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane == 0) {
    const std::uint32_t committed = rs->committed;
    df_ctx_step->pos0 = (rs->pos >= committed) ? (rs->pos - committed) : 0u;
    df_ctx_step->n_tok = committed;
    df_blk_step->pos0 = rs->pos;
    df_blk_step->n_tok = static_cast<std::uint32_t>(block_size);
  }
  if (lane < block_size) {
    df_blk_step->tok[lane] = (lane == 0) ? rs->anchor : rs->mask_token_id;
  }
}

__global__ void __launch_bounds__(32) dflash2_build_tree_gpu_kernel(
    const SpecRoundState* __restrict__ rs,
    const std::int32_t* __restrict__ cand_ids,
    const float* __restrict__ lattice_scores,
    int num_slots, int top_k,
    StepState* __restrict__ target_step,
    TreeState* __restrict__ target_tree) {
  __shared__ float open_logp[256];
  __shared__ std::uint8_t open_parent[256];
  __shared__ std::uint8_t open_slot[256];
  __shared__ std::uint8_t open_cand[256];
  __shared__ std::uint8_t open_used[256];

  const int lane = static_cast<int>(threadIdx.x);
  const int budget = min(static_cast<int>(rs->tree_budget), num_slots);

  if (lane == 0) {
    target_step->pos0 = rs->pos;
    target_step->n_tok = static_cast<std::uint32_t>((budget > 0 ? budget : num_slots) + 1);
    target_step->tok[0] = rs->anchor;
    target_tree->depth[0] = 0u;
    target_tree->parent[0] = 0u;
    target_tree->anc[0][0] = 0u;
    target_tree->anc_mask[0] = 1ull;
  }
  __syncwarp();

  // Linear greedy chain mode (tree_budget == 0)
  if (budget <= 0) {
    if (lane == 0) {
      int prev_idx = 0;
      for (int s = 0; s < num_slots; ++s) {
        const float* row = lattice_scores + (s * top_k + prev_idx) * top_k;
        int chosen = 0;
        float best = row[0];
        for (int c = 1; c < top_k; ++c) {
          if (row[c] > best) {
            best = row[c];
            chosen = c;
          }
        }
        const int node = s + 1;
        target_step->tok[node] = cand_ids[s * top_k + chosen];
        target_tree->depth[node] = static_cast<std::uint8_t>(node);
        target_tree->parent[node] = static_cast<std::uint8_t>(s);
        for (int d = 0; d <= node; ++d) target_tree->anc[node][d] = static_cast<std::uint8_t>(d);
        target_tree->anc_mask[node] = (1ull << (node + 1)) - 1ull;
        prev_idx = chosen;
      }
    }
    return;
  }

  // Best-first Draft-Lattice Tree Search (exact node-for-node match to dflash2_build_draft_tree_host!)
  int n_open = 0;
  auto expand = [&](float logp, std::uint8_t parent_node, int slot, int pred_idx) {
    if (slot >= num_slots || n_open + top_k > 256) return;
    const float* row = lattice_scores + (slot * top_k + pred_idx) * top_k;
    const float sc = (lane < top_k) ? row[lane] : -INFINITY;
    float mx = sc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float e = (lane < top_k) ? expf(sc - mx) : 0.0f;
    float sum_e = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_e += __shfl_xor_sync(0xffffffffu, sum_e, o);
    const float lse = mx + logf(fmaxf(sum_e, 1e-30f));
    if (lane < top_k) {
      const int idx = n_open + lane;
      open_logp[idx] = logp + sc - lse;
      open_parent[idx] = parent_node;
      open_slot[idx] = static_cast<std::uint8_t>(slot);
      open_cand[idx] = static_cast<std::uint8_t>(lane);
      open_used[idx] = 0u;
    }
    __syncwarp();
    n_open += top_k;
  };

  expand(0.0f, 0u, 0, 0);

  for (int node = 1; node <= budget; ++node) {
    float best_lp = -INFINITY;
    int best_i = -1;
    for (int i = lane; i < n_open; i += 32) {
      if (open_used[i] == 0u) {
        const float lp = open_logp[i];
        if (best_i < 0 || lp > best_lp || (lp == best_lp && i < best_i)) {
          best_lp = lp;
          best_i = i;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float olp = __shfl_xor_sync(0xffffffffu, best_lp, o);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
      if (oi >= 0 && (best_i < 0 || olp > best_lp || (olp == best_lp && oi < best_i))) {
        best_lp = olp;
        best_i = oi;
      }
    }
    if (best_i < 0) break;

    float chosen_lp = 0.0f;
    int chosen_slot = num_slots;
    int chosen_cand = 0;
    if (lane == 0) {
      open_used[best_i] = 1u;
      chosen_lp = open_logp[best_i];
      const std::uint8_t p = open_parent[best_i];
      chosen_slot = static_cast<int>(open_slot[best_i]);
      chosen_cand = static_cast<int>(open_cand[best_i]);

      target_step->tok[node] = cand_ids[chosen_slot * top_k + chosen_cand];
      const std::uint8_t dep = static_cast<std::uint8_t>(target_tree->depth[p] + 1u);
      target_tree->depth[node] = dep;
      target_tree->parent[node] = p;
      for (int d = 0; d < static_cast<int>(dep); ++d) {
        target_tree->anc[node][d] = target_tree->anc[p][d];
      }
      target_tree->anc[node][dep] = static_cast<std::uint8_t>(node);
      target_tree->anc_mask[node] = target_tree->anc_mask[p] | (1ull << node);
    }
    chosen_lp = __shfl_sync(0xffffffffu, chosen_lp, 0);
    chosen_slot = __shfl_sync(0xffffffffu, chosen_slot, 0);
    chosen_cand = __shfl_sync(0xffffffffu, chosen_cand, 0);
    expand(chosen_lp, static_cast<std::uint8_t>(node), chosen_slot + 1, chosen_cand);
  }
}

__global__ void __launch_bounds__(32) spec_round_verify_tree_gpu_kernel(
    SpecRoundState* __restrict__ rs,
    const StepState* __restrict__ target_step,
    TreeState* __restrict__ target_tree) {
  if (threadIdx.x != 0u) return;

  if (rs->stopped != 0u || rs->remaining <= 0) {
    rs->emitted_count = 0u;
    rs->accepted_count = 0u;
    rs->committed = 0u;
    target_tree->n_keep = 0u;
    return;
  }

  const int n_tok = static_cast<int>(target_step->n_tok);
  bool is_branching = false;
  for (int i = 1; i < n_tok; ++i) {
    if (static_cast<int>(target_tree->parent[i]) != i - 1) {
      is_branching = true;
      break;
    }
  }
  rs->was_tree = is_branching ? 1u : 0u;

  std::uint32_t n_keep = 1u;
  target_tree->keep[0] = 0u;
  rs->committed_inputs[0] = target_step->tok[0];

  int cur_node = 0;
  std::uint32_t emitted = 0u;
  std::uint32_t accepted = 0u;

  while (emitted < 16u) {
    const std::int32_t g = target_step->out_tok[cur_node];
    rs->emitted_ids[emitted++] = g;
    rs->anchor = g;
    rs->remaining -= 1;

    bool hit_stop = (rs->remaining <= 0);
    for (int s = 0; s < rs->num_stop; ++s) {
      if (g == rs->stop_tok[s]) {
        hit_stop = true;
        break;
      }
    }
    if (hit_stop) {
      rs->stopped = 1u;
      break;
    }

    int child = -1;
    for (int i = 1; i < n_tok; ++i) {
      if (static_cast<int>(target_tree->parent[i]) == cur_node && target_step->tok[i] == g) {
        child = i;
        break;
      }
    }
    if (child >= 0 && n_keep < 16u) {
      cur_node = child;
      target_tree->keep[n_keep] = static_cast<std::uint32_t>(child);
      rs->committed_inputs[n_keep] = target_step->tok[child];
      n_keep++;
      accepted++;
    } else {
      break;
    }
  }

  target_tree->n_keep = n_keep;
  rs->emitted_count = emitted;
  rs->accepted_count = accepted;
  rs->committed = n_keep;
  rs->pos += n_keep;
}

}  // namespace

void dflash2_grouped_conv(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* proj_coeff,
    const __nv_bfloat16* base_kernel,
    __nv_bfloat16* out,
    int block_size, int H, int taps, int group_size, int side,
    cudaStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(block_size) * H;
  if (total == 0) return;
  dflash2_grouped_conv_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      hidden, proj_coeff, base_kernel, out, block_size, H, taps, group_size, side);
}

void dflash2_store_ctx_kv(
    __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int pos0, int n_kv_heads, int sliding_window,
    float rms_eps, float rope_theta, cudaStream_t stream) {
  if (T <= 0) return;
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(n_kv_heads));
  dflash2_store_ctx_kv_kernel<<<grid, 32, 0, stream>>>(
      K, V, k_norm_w, k_cache, v_cache, pos0, n_kv_heads, sliding_window, rms_eps, rope_theta);
}

void dflash2_qk_norm_rope(
    __nv_bfloat16* Q, __nv_bfloat16* K,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    int block_size, int pos0, int n_q_heads, int n_kv_heads,
    float rms_eps, float rope_theta, cudaStream_t stream) {
  if (block_size <= 0) return;
  const dim3 grid(static_cast<unsigned int>(block_size),
                  static_cast<unsigned int>(n_q_heads + n_kv_heads));
  dflash2_qk_norm_rope_kernel<<<grid, 32, 0, stream>>>(
      Q, K, q_norm_w, k_norm_w, pos0, n_q_heads, n_kv_heads, rms_eps, rope_theta);
}

void dflash2_block_attention(
    const __nv_bfloat16* Q_blk,
    const __nv_bfloat16* K_blk,
    const __nv_bfloat16* V_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* Out_blk,
    int block_size, int pos0, int n_q_heads, int n_kv_heads,
    int sliding_window, cudaStream_t stream) {
  if (block_size <= 0) return;
  const dim3 grid(static_cast<unsigned int>(n_q_heads), static_cast<unsigned int>(block_size));
  dflash2_block_attention_kernel<<<grid, 128, 0, stream>>>(
      Q_blk, K_blk, V_blk, k_cache, v_cache, Out_blk,
      block_size, pos0, n_q_heads, n_kv_heads, sliding_window);
}

void dflash2_gemv_bf16(
    const __nv_bfloat16* W_bf16,
    const float* x_f32,
    float* out_f32,
    int n_rows, int K, int n_tok,
    cudaStream_t stream) {
  if (n_rows <= 0 || K <= 0 || n_tok <= 0) return;
  const dim3 grid(static_cast<unsigned int>((n_rows + 15) / 16));
  dflash2_gemv_bf16_kernel<<<grid, kGemvWarps * 32u, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(W_bf16), x_f32, out_f32,
      static_cast<std::uint32_t>(n_rows), static_cast<std::uint32_t>(K),
      static_cast<std::uint32_t>(n_tok));
}

void dflash2_init_topk_smem(int vocab_size, int top_k) {
  if (vocab_size <= 0 || top_k <= 0) return;
  const std::uint32_t bucket = (static_cast<std::uint32_t>(vocab_size) + 1023u) / 1024u;
  const std::size_t smem =
      (96u + 2u * kMaxTopK + 2048u + 2u * static_cast<std::uint32_t>(top_k) * bucket) *
      sizeof(std::uint32_t);
  if (smem > 48u * 1024u) {
    MASK_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(dflash2_bucket_topk_kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  }
}

void dflash2_topk_logits(
    const float* logits, int num_slots, int vocab_size, int top_k,
    std::int32_t* out_ids, float* out_vals, cudaStream_t stream,
    float logit_scale, float softcap) {
  if (num_slots <= 0 || top_k <= 0 || vocab_size <= 0) return;
  const std::uint32_t bucket = (static_cast<std::uint32_t>(vocab_size) + 1023u) / 1024u;
  const std::size_t smem =
      (96u + 2u * kMaxTopK + 2048u + 2u * static_cast<std::uint32_t>(top_k) * bucket) *
      sizeof(std::uint32_t);
  dflash2_bucket_topk_kernel<<<static_cast<unsigned int>(num_slots), 1024, smem, stream>>>(
      logits, static_cast<std::uint32_t>(vocab_size), static_cast<std::uint32_t>(top_k),
      out_ids, out_vals, logit_scale, softcap);
}

void dflash2_score_lattice(
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const __nv_bfloat16* gate,
    const std::int32_t* cand_ids,
    const float* unary_logits,
    std::int32_t anchor_token_id,
    int num_slots, int top_k, int rank,
    float* out_scores, cudaStream_t stream) {
  if (num_slots <= 0) return;
  const dim3 grid(static_cast<unsigned int>(num_slots),
                  static_cast<unsigned int>(top_k * top_k));
  dflash2_score_lattice_kernel<<<grid, 32, 0, stream>>>(
      pred_cb, succ_cb, gate, cand_ids, unary_logits, anchor_token_id,
      num_slots, top_k, rank, out_scores);
}

void dflash2_score_lattice_from_step(
    const StepState* step_dev,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const float* gate_f32,
    const std::int32_t* cand_ids,
    const float* unary_logits,
    int num_slots, int top_k, int rank,
    float* out_scores, cudaStream_t stream) {
  if (num_slots <= 0) return;
  dflash2_score_lattice_from_step_kernel<<<static_cast<unsigned int>(num_slots), 256, 0, stream>>>(
      step_dev, pred_cb, succ_cb, gate_f32, cand_ids, unary_logits, top_k, rank, out_scores);
}

void spec_round_prepare_dflash_gpu(
    const SpecRoundState* round_dev,
    StepState* df_ctx_step_dev,
    StepState* df_blk_step_dev,
    int block_size,
    cudaStream_t stream) {
  spec_round_prepare_dflash_gpu_kernel<<<1, 32, 0, stream>>>(
      round_dev, df_ctx_step_dev, df_blk_step_dev, block_size);
}

void dflash2_build_tree_gpu(
    const SpecRoundState* round_dev,
    const std::int32_t* cand_ids,
    const float* lattice_scores,
    int num_slots, int top_k,
    StepState* target_step_dev,
    TreeState* target_tree_dev,
    cudaStream_t stream) {
  dflash2_build_tree_gpu_kernel<<<1, 32, 0, stream>>>(
      round_dev, cand_ids, lattice_scores, num_slots, top_k, target_step_dev, target_tree_dev);
}

void spec_round_verify_tree_gpu(
    SpecRoundState* round_dev,
    const StepState* target_step_dev,
    TreeState* target_tree_dev,
    cudaStream_t stream) {
  spec_round_verify_tree_gpu_kernel<<<1, 32, 0, stream>>>(
      round_dev, target_step_dev, target_tree_dev);
}

DFlash2WalkResult dflash2_walk_lattice_host(
    const std::int32_t* cand_ids,
    const float* lattice_scores,
    int num_slots, int top_k,
    float temperature, bool greedy, std::mt19937_64& rng) {
  DFlash2WalkResult res;
  res.draft_tokens.resize(num_slots);
  res.cand_ids.assign(cand_ids, cand_ids + static_cast<std::size_t>(num_slots) * top_k);
  res.q_probs.assign(static_cast<std::size_t>(num_slots) * top_k, 0.0f);
  res.lattice_scores.assign(
      lattice_scores,
      lattice_scores + static_cast<std::size_t>(num_slots) * top_k * top_k);

  std::uniform_real_distribution<float> udist(0.0f, 1.0f);
  const float inv_t = 1.0f / std::max(temperature, 1e-6f);
  int prev_idx = 0;

  for (int e = 0; e < num_slots; ++e) {
    const int p = (e == 0) ? 0 : prev_idx;
    const float* row = lattice_scores + (static_cast<std::size_t>(e) * top_k + p) * top_k;
    float* q_dst = res.q_probs.data() + static_cast<std::size_t>(e) * top_k;

    int chosen = 0;
    if (greedy || temperature <= 1e-6f) {
      float best = -FLT_MAX;
      for (int c = 0; c < top_k; ++c) {
        if (row[c] > best) {
          best = row[c];
          chosen = c;
        }
      }
      q_dst[chosen] = 1.0f;
    } else {
      float m = -FLT_MAX;
      for (int c = 0; c < top_k; ++c) m = std::max(m, row[c]);
      double sum = 0.0;
      for (int c = 0; c < top_k; ++c) {
        q_dst[c] = static_cast<float>(std::exp(static_cast<double>((row[c] - m) * inv_t)));
        sum += q_dst[c];
      }
      const float inv_s = static_cast<float>(1.0 / std::max(sum, 1e-30));
      for (int c = 0; c < top_k; ++c) q_dst[c] *= inv_s;

      const float u = udist(rng);
      float cdf = 0.0f;
      chosen = top_k - 1;
      for (int c = 0; c < top_k; ++c) {
        cdf += q_dst[c];
        if (u <= cdf) {
          chosen = c;
          break;
        }
      }
    }

    res.draft_tokens[e] = cand_ids[e * top_k + chosen];
    prev_idx = chosen;
  }
  return res;
}

DFlash2TreeResult dflash2_build_draft_tree_host(
    const std::int32_t* cand_ids,
    const float* lattice_scores,
    int num_slots, int top_k, int budget) {
  DFlash2TreeResult res;
  budget = std::min(budget, kMaxTreeNodes - 1);
  if (budget <= 0 || num_slots <= 0 || top_k <= 0) return res;

  struct OpenNode {
    float logp;
    std::uint8_t parent;
    int slot;
    int cand_idx;
  };
  std::vector<OpenNode> open;
  open.reserve(static_cast<std::size_t>(budget + 1) * top_k);

  auto expand = [&](float logp, std::uint8_t parent_node, int slot, int pred_idx) {
    if (slot >= num_slots) return;
    const float* row =
        lattice_scores + (static_cast<std::size_t>(slot) * top_k + pred_idx) * top_k;
    float mx = -FLT_MAX;
    for (int i = 0; i < top_k; ++i) mx = std::max(mx, row[i]);
    double sum_e = 0.0;
    for (int i = 0; i < top_k; ++i) sum_e += std::exp(static_cast<double>(row[i] - mx));
    const float lse = mx + static_cast<float>(std::log(std::max(sum_e, 1e-30)));
    for (int i = 0; i < top_k; ++i) {
      open.push_back(OpenNode{logp + row[i] - lse, parent_node, slot, i});
    }
  };

  expand(0.0f, 0u, 0, 0);
  res.tokens.reserve(budget);
  res.parent.reserve(budget);

  while (static_cast<int>(res.tokens.size()) < budget && !open.empty()) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < open.size(); ++i) {
      if (open[i].logp > open[best].logp) best = i;
    }
    const OpenNode cur = open[best];
    open.erase(open.begin() + static_cast<std::ptrdiff_t>(best));
    res.tokens.push_back(cand_ids[cur.slot * top_k + cur.cand_idx]);
    res.parent.push_back(cur.parent);
    expand(cur.logp, static_cast<std::uint8_t>(res.tokens.size()), cur.slot + 1, cur.cand_idx);
  }

  res.is_chain = (static_cast<int>(res.tokens.size()) == num_slots);
  if (res.is_chain) {
    for (int i = 0; i < num_slots; ++i) {
      if (static_cast<int>(res.parent[i]) != i) {
        res.is_chain = false;
        break;
      }
    }
  }
  return res;
}

SuffixLookupResult lookup_continuation_host(
    const std::int32_t* text, std::size_t len, int min_match, int max_return) {
  SuffixLookupResult res;
  if (text == nullptr || len < 2 || max_return <= 0) return res;
  constexpr std::size_t kMaxMatch = 32;
  const std::size_t min_m = static_cast<std::size_t>(std::max(1, min_match));

  std::size_t best_len = 0;
  std::size_t best_end = 0;
  const std::int32_t last = text[len - 1];
  for (std::size_t end = len - 1; end >= 1; --end) {
    if (text[end - 1] != last) continue;
    std::size_t l = 1;
    while (l < kMaxMatch && l < end && text[end - 1 - l] == text[len - 1 - l]) {
      ++l;
    }
    if (l > best_len) {
      best_len = l;
      best_end = end;
      if (l == kMaxMatch) break;
    }
  }

  res.matched_len = static_cast<int>(best_len);
  if (best_len < min_m) return res;
  const std::size_t take = std::min(static_cast<std::size_t>(max_return), len - best_end);
  res.tokens.assign(text + best_end, text + best_end + take);
  return res;
}

}  // namespace mask::kernels
