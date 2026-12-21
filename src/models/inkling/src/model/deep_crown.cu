// Deep-Split L18..L22 Multi-Filament Euler Crown-Tori for Squidling (Inkling-2-Mini).
// Native C++/CUDA inference (CUDA-graph capturable) + full exact analytical-gradient 2-stage trainer.

#include "model/deep_crown.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/attn/attn.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/prefill/prefill.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ingine::model {
namespace {

using Json = nlohmann::json;
namespace dense = kernels::dense;
namespace moe = kernels::moe;
namespace attn = kernels::attn;
namespace pk = kernels::prefill;

#define DC_CUBLAS(call)                                                                     \
  do {                                                                                      \
    cublasStatus_t _st = (call);                                                            \
    if (_st != CUBLAS_STATUS_SUCCESS)                                                       \
      throw std::runtime_error("DeepCrown cuBLAS error " + std::to_string(int(_st)));       \
  } while (0)

inline void gemm_bf16(cublasHandle_t h, bool transA, bool transB,
                      const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                      int M, int N, int K, float alpha = 1.f, float beta = 0.f) {
  cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  int lda = transA ? M : K;
  int ldb = transB ? K : N;
  DC_CUBLAS(cublasGemmEx(h, opB, opA, N, M, K, &alpha,
                         B, CUDA_R_16BF, ldb, A, CUDA_R_16BF, lda,
                         &beta, C, CUDA_R_16BF, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline void gemm_bf16_to_f32(cublasHandle_t h, bool transA, bool transB,
                             const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                             int M, int N, int K, float alpha = 1.f, float beta = 0.f) {
  cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  int lda = transA ? M : K;
  int ldb = transB ? K : N;
  DC_CUBLAS(cublasGemmEx(h, opB, opA, N, M, K, &alpha,
                         B, CUDA_R_16BF, ldb, A, CUDA_R_16BF, lda,
                         &beta, C, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline dense::Matrix dense_matrix(const Dense& d) {
  return dense::Matrix{d.w.data, static_cast<const float*>(d.scale.data), d.rows()};
}

inline const float* f32p(const Tensor& t) { return static_cast<const float*>(t.data); }
inline float* f32m(const Tensor& t) { return static_cast<float*>(t.data); }
inline const __nv_bfloat16* bf16p(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }
inline __nv_bfloat16* bf16m(const Tensor& t) { return static_cast<__nv_bfloat16*>(t.data); }

// ── CUDA Helper Kernels ──────────────────────────────────────────────────────

__device__ inline float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ inline float block_sum256(float v, float* sm) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float out = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.f;
  if (wid == 0) out = warp_sum(out);
  if (threadIdx.x == 0) sm[0] = out;
  __syncthreads();
  return sm[0];
}

__global__ void k_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(in[i]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __bfloat162float(in[i]);
}

// dst[t, d] = base[t, d] + embed[d] (if ctrl == null or ctrl->enabled)
__global__ void k_add_strand_embed(const float* __restrict__ base,
                                   const __nv_bfloat16* __restrict__ emb,
                                   float* __restrict__ dst,
                                   const CrownControlDev* __restrict__ ctrl,
                                   int T, int D) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(T) * D;
  if (i >= total) return;
  int d = int(i % D);
  float v = base[i];
  if (!ctrl || ctrl->enabled) v += __bfloat162float(emb[d]);
  dst[i] = v;
}

// dst[t, d] = a[t, d] + b[t, d]
__global__ void k_vec_add_f32(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ dst, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = a[i] + b[i];
}

// dst[i] += alpha * src[i] (gated by ctrl->enabled if ctrl != null)
__global__ void k_axpy_f32_gated(float* __restrict__ dst, const float* __restrict__ src,
                                 const CrownControlDev* __restrict__ ctrl,
                                 float alpha, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (ctrl && !ctrl->enabled) return;
  dst[i] += alpha * src[i];
}

// Euler vertical pass blend: H_out = H_prev + (tanh(gate[k]) / (passes - 1)) * (H_raw - H_prev)
__global__ void k_euler_pass_blend(float* __restrict__ H_prev,
                                   const float* __restrict__ H_raw,
                                   const float* __restrict__ pass_gate,
                                   const CrownControlDev* __restrict__ ctrl,
                                   int k, float inv_nm1, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (ctrl && !ctrl->enabled) return;
  float alpha = tanhf(pass_gate[k]) * inv_nm1;
  float prev = H_prev[i];
  H_prev[i] = prev + alpha * (H_raw[i] - prev);
}

// Exact Inkling top-8 MoE router with per-strand router_bias_delta added BEFORE sigmoid!
// 1 block of 128 threads per token t (1 thread per expert e in 0..127).
__global__ void k_deep_router_topk(float* __restrict__ router_logits,         // [T, 128] in/out (+ bias_delta)
                                   const float* __restrict__ base_bias,       // [128] frozen Inkling router_bias
                                   const float* __restrict__ bias_delta,      // [128] trainable strand delta (or null)
                                   const CrownControlDev* __restrict__ ctrl,  // optional
                                   int* __restrict__ idx_out,                 // [T, 8]
                                   float* __restrict__ wts_out,               // [T, 8]
                                   int* __restrict__ counts_out,              // [128] optional (for pk::moe_route)
                                   int* __restrict__ telem_ids,               // [8] optional (last token telemetry)
                                   int T) {
  int t = blockIdx.x;
  int e = threadIdx.x;  // 0..127
  if (t >= T || e >= 128) return;

  __shared__ float sm_score[128];
  __shared__ float sm_sig[128];
  __shared__ int sm_idx[8];
  __shared__ float sm_s[8];

  float z = router_logits[size_t(t) * 128 + e];
  if (bias_delta && (!ctrl || ctrl->enabled)) {
    z += bias_delta[e];
    router_logits[size_t(t) * 128 + e] = z;
  }
  float s = 1.f / (1.f + expf(-z));
  sm_sig[e] = s;
  sm_score[e] = s + (base_bias ? base_bias[e] : 0.f);
  __syncthreads();

  if (e == 0) {
    // Exact deterministic top-8 selection (highest score, tie-break lowest expert id).
    bool used[128];
    for (int i = 0; i < 128; ++i) used[i] = false;
    float sum_s = 0.f;
    for (int slot = 0; slot < 8; ++slot) {
      int best_e = 0;
      float best_v = -1e30f;
      for (int i = 0; i < 128; ++i) {
        if (!used[i] && sm_score[i] > best_v) {
          best_v = sm_score[i];
          best_e = i;
        }
      }
      used[best_e] = true;
      sm_idx[slot] = best_e;
      sm_s[slot] = sm_sig[best_e];
      sum_s += sm_sig[best_e];
    }
    float inv = ROUTE_SCALE / (sum_s + 1e-20f);
    for (int slot = 0; slot < 8; ++slot) {
      int ei = sm_idx[slot];
      idx_out[size_t(t) * 8 + slot] = ei;
      wts_out[size_t(t) * 8 + slot] = sm_s[slot] * inv;
      if (counts_out) atomicAdd(&counts_out[ei], 1);
      if (telem_ids && t == T - 1) telem_ids[slot] = ei;
    }
  }
}

// SwiGLU forward: out[i] = bf16(silu(g[i]) * u[i])
__global__ void k_deep_silu_mul_fwd(const __nv_bfloat16* __restrict__ g,
                                    const __nv_bfloat16* __restrict__ u,
                                    __nv_bfloat16* __restrict__ out,
                                    size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gv = __bfloat162float(g[i]);
  float uv = __bfloat162float(u[i]);
  float sig = 1.f / (1.f + expf(-gv));
  out[i] = __float2bfloat16(gv * sig * uv);
}

// SwiGLU backward
__global__ void k_deep_silu_mul_bwd(const __nv_bfloat16* __restrict__ g,
                                    const __nv_bfloat16* __restrict__ u,
                                    const __nv_bfloat16* __restrict__ d_act,
                                    __nv_bfloat16* __restrict__ d_g,
                                    __nv_bfloat16* __restrict__ d_u,
                                    size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gv = __bfloat162float(g[i]);
  float uv = __bfloat162float(u[i]);
  float da = __bfloat162float(d_act[i]);
  float sig = 1.f / (1.f + expf(-gv));
  float silu = gv * sig;
  float dsilu = sig * (1.f + gv * (1.f - sig));
  d_u[i] = __float2bfloat16(da * silu);
  d_g[i] = __float2bfloat16(da * uv * dsilu);
}

// Per-strand RMSNorm from FP32 H[K, T, D] -> BF16 out[K, T, D] (w is F32 [K, D] or null)
__global__ void k_deep_rmsnorm_f32(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int T, int K, int D, float eps) {
  int row = blockIdx.x;
  if (row >= K * T) return;
  int k = row / T;
  const float* xr = x + size_t(row) * D;
  const float* wr = w ? (w + size_t(k) * D) : nullptr;
  __nv_bfloat16* orow = out + size_t(row) * D;
  float sq = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = xr[d];
    sq += v * v;
  }
  __shared__ float sm[8];
  sq = block_sum256(sq, sm);
  float rinv = rsqrtf(sq / float(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = xr[d] * rinv * (wr ? wr[d] : 1.f);
    orow[d] = __float2bfloat16(v);
  }
}

// RMSNorm backward (FP32 x [K, T, D], F32 w [K, D], BF16 d_out [K, T, D] -> FP32 d_x +=, F32 d_w +=)
__global__ void k_deep_rmsnorm_f32_bwd(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       const __nv_bfloat16* __restrict__ d_out,
                                       float* __restrict__ d_x,
                                       float* __restrict__ d_w,
                                       int T, int K, int D, float eps) {
  int row = blockIdx.x;
  if (row >= K * T) return;
  int k = row / T;
  const float* xr = x + size_t(row) * D;
  const float* wr = w ? (w + size_t(k) * D) : nullptr;
  const __nv_bfloat16* dor = d_out + size_t(row) * D;
  float* dxr = d_x + size_t(row) * D;
  float* dwr = d_w ? (d_w + size_t(k) * D) : nullptr;
  float sq = 0.f, dot = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float xv = xr[d];
    float dov = __bfloat162float(dor[d]);
    float wv = wr ? wr[d] : 1.f;
    sq += xv * xv;
    dot += dov * wv * xv;
  }
  __shared__ float sm[8];
  sq = block_sum256(sq, sm);
  dot = block_sum256(dot, sm);
  float inv_d = 1.f / float(D);
  float rinv = rsqrtf(sq * inv_d + eps);
  float rinv3 = rinv * rinv * rinv;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float xv = xr[d];
    float dov = __bfloat162float(dor[d]);
    float wv = wr ? wr[d] : 1.f;
    if (dwr) atomicAdd(&dwr[d], dov * xv * rinv);
    float gx = dov * wv * rinv - xv * (dot * inv_d * rinv3);
    dxr[d] += gx;
  }
}

// Lateral StrandLink Multi-Head Attention forward (K=4 strands + 1 null slot = 5 keys).
__global__ void k_deep_link_attn_fwd(const __nv_bfloat16* __restrict__ Q,
                                     const __nv_bfloat16* __restrict__ K_in,
                                     const __nv_bfloat16* __restrict__ V,
                                     const __nv_bfloat16* __restrict__ null_k,
                                     const __nv_bfloat16* __restrict__ null_v,
                                     const CrownControlDev* __restrict__ ctrl,
                                     __nv_bfloat16* __restrict__ ctx_out,
                                     float* __restrict__ attn_probs,   // [T, K, NH, K+1] or null
                                     float* __restrict__ telem_mass,   // [K * (K+1)] or null
                                     int T, int K, int NH, int HD) {
  int idx = blockIdx.x;
  if (idx >= T * K * NH) return;
  int h = idx % NH;
  int rem = idx / NH;
  int ki = rem % K;
  int t = rem / K;
  int LD = NH * HD;
  int d = threadIdx.x;
  if (d >= HD) return;

  bool enabled = (!ctrl || ctrl->enabled);
  bool cut = (ctrl && ctrl->cut_links);
  if (!enabled || cut) {
    ctx_out[(size_t(ki) * T + t) * LD + h * HD + d] = __float2bfloat16(0.f);
    if (d == 0 && attn_probs) {
      size_t pb = ((size_t(t) * K + ki) * NH + h) * (K + 1);
      for (int s = 0; s < K; ++s) attn_probs[pb + s] = 0.f;
      attn_probs[pb + K] = 1.f;
    }
    if (d == 0 && telem_mass && t == T - 1 && h == 0) {
      for (int s = 0; s < K; ++s) telem_mass[ki * (K + 1) + s] = 0.f;
      telem_mass[ki * (K + 1) + K] = 1.f;
    }
    return;
  }

  float qv = __bfloat162float(Q[(size_t(ki) * T + t) * LD + h * HD + d]);
  float scale = rsqrtf(float(HD));
  __shared__ float sm_scores[5];
  __shared__ float sm_probs[5];
  __shared__ float sm_red[4];

  for (int kj = 0; kj <= K; ++kj) {
    float kv = (kj < K)
                   ? __bfloat162float(K_in[(size_t(kj) * T + t) * LD + h * HD + d])
                   : __bfloat162float(null_k[size_t(ki) * LD + h * HD + d]);
    float prod = qv * kv;
    int lane = d & 31;
    int wid = d >> 5;
    prod = warp_sum(prod);
    if (lane == 0) sm_red[wid] = prod;
    __syncthreads();
    if (d == 0) {
      float dot = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
      float sc = dot * scale;
      if (kj < K && ctrl) {
        float hm = ctrl->hear[ki * K + kj];
        if (hm <= 1e-6f) sc = -1e9f;
        else sc += logf(hm);
      }
      sm_scores[kj] = sc;
    }
    __syncthreads();
  }

  if (d == 0) {
    float mx = sm_scores[0];
    for (int j = 1; j <= K; ++j) mx = fmaxf(mx, sm_scores[j]);
    float sum = 0.f;
    for (int j = 0; j <= K; ++j) {
      sm_probs[j] = expf(sm_scores[j] - mx);
      sum += sm_probs[j];
    }
    float inv = 1.f / (sum + 1e-20f);
    for (int j = 0; j <= K; ++j) sm_probs[j] *= inv;
    if (attn_probs) {
      size_t pb = ((size_t(t) * K + ki) * NH + h) * (K + 1);
      for (int j = 0; j <= K; ++j) attn_probs[pb + j] = sm_probs[j];
    }
    if (telem_mass && t == T - 1) {
      for (int j = 0; j <= K; ++j) {
        atomicAdd(&telem_mass[ki * (K + 1) + j], sm_probs[j] / float(NH));
      }
    }
  }
  __syncthreads();

  float acc = 0.f;
  for (int kj = 0; kj < K; ++kj) {
    if (ctrl && ctrl->value_off[kj]) continue;
    float vv = __bfloat162float(V[(size_t(kj) * T + t) * LD + h * HD + d]);
    acc += sm_probs[kj] * vv;
  }
  acc += sm_probs[K] * __bfloat162float(null_v[size_t(ki) * LD + h * HD + d]);
  ctx_out[(size_t(ki) * T + t) * LD + h * HD + d] = __float2bfloat16(acc);
}

// Lateral StrandLink Multi-Head Attention backward
__global__ void k_deep_link_attn_bwd(const __nv_bfloat16* __restrict__ Q,
                                     const __nv_bfloat16* __restrict__ K_in,
                                     const __nv_bfloat16* __restrict__ V,
                                     const __nv_bfloat16* __restrict__ null_k,
                                     const __nv_bfloat16* __restrict__ null_v,
                                     const float* __restrict__ attn_probs,
                                     const __nv_bfloat16* __restrict__ d_ctx,
                                     float* __restrict__ dQ,
                                     float* __restrict__ dK,
                                     float* __restrict__ dV,
                                     float* __restrict__ d_null_k,
                                     float* __restrict__ d_null_v,
                                     int T, int K, int NH, int HD) {
  int idx = blockIdx.x;
  if (idx >= T * K * NH) return;
  int h = idx % NH;
  int rem = idx / NH;
  int ki = rem % K;
  int t = rem / K;
  int LD = NH * HD;
  int d = threadIdx.x;
  if (d >= HD) return;

  size_t pb = ((size_t(t) * K + ki) * NH + h) * (K + 1);
  float dc = __bfloat162float(d_ctx[(size_t(ki) * T + t) * LD + h * HD + d]);
  float qv = __bfloat162float(Q[(size_t(ki) * T + t) * LD + h * HD + d]);
  float scale = rsqrtf(float(HD));

  __shared__ float sm_dp[5];
  __shared__ float sm_ds[5];
  __shared__ float sm_red[4];

  for (int kj = 0; kj <= K; ++kj) {
    float p = attn_probs[pb + kj];
    float vv = (kj < K)
                   ? __bfloat162float(V[(size_t(kj) * T + t) * LD + h * HD + d])
                   : __bfloat162float(null_v[size_t(ki) * LD + h * HD + d]);
    if (kj < K) atomicAdd(&dV[(size_t(kj) * T + t) * LD + h * HD + d], p * dc);
    else atomicAdd(&d_null_v[size_t(ki) * LD + h * HD + d], p * dc);
    float prod = dc * vv;
    int lane = d & 31;
    int wid = d >> 5;
    prod = warp_sum(prod);
    if (lane == 0) sm_red[wid] = prod;
    __syncthreads();
    if (d == 0) sm_dp[kj] = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    __syncthreads();
  }
  if (d == 0) {
    float dot = 0.f;
    for (int j = 0; j <= K; ++j) dot += attn_probs[pb + j] * sm_dp[j];
    for (int j = 0; j <= K; ++j) sm_ds[j] = attn_probs[pb + j] * (sm_dp[j] - dot) * scale;
  }
  __syncthreads();

  float gq = 0.f;
  for (int kj = 0; kj <= K; ++kj) {
    float ds = sm_ds[kj];
    float kv = (kj < K)
                   ? __bfloat162float(K_in[(size_t(kj) * T + t) * LD + h * HD + d])
                   : __bfloat162float(null_k[size_t(ki) * LD + h * HD + d]);
    gq += ds * kv;
    if (kj < K) atomicAdd(&dK[(size_t(kj) * T + t) * LD + h * HD + d], ds * qv);
    else atomicAdd(&d_null_k[size_t(ki) * LD + h * HD + d], ds * qv);
  }
  atomicAdd(&dQ[(size_t(ki) * T + t) * LD + h * HD + d], gq);
}

// Pack K=4 strands of RMSNorm(H[K, T, D]) into concat[T, K*D] BF16 for StrandMerge
__global__ void k_deep_merge_pack(const float* __restrict__ H,
                                  __nv_bfloat16* __restrict__ concat_out,
                                  int T, int K, int D, float eps) {
  int row = blockIdx.x;
  if (row >= K * T) return;
  int k = row / T;
  int t = row % T;
  const float* hr = H + size_t(row) * D;
  float sq = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = hr[d];
    sq += v * v;
  }
  __shared__ float sm[8];
  sq = block_sum256(sq, sm);
  float rinv = rsqrtf(sq / float(D) + eps);
  __nv_bfloat16* dst = concat_out + (size_t(t) * K + k) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    dst[d] = __float2bfloat16(hr[d] * rinv);
  }
}

__global__ void k_deep_bias_silu_f32_to_bf16(const float* __restrict__ pre,
                                             const float* __restrict__ bias,
                                             float* __restrict__ pre_plus_b,
                                             __nv_bfloat16* __restrict__ act_bf16,
                                             int T, int M_dim) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = size_t(T) * M_dim;
  if (i >= tot) return;
  int c = int(i % M_dim);
  float x = pre[i] + bias[c];
  if (pre_plus_b) pre_plus_b[i] = x;
  float s = 1.f / (1.f + expf(-x));
  act_bf16[i] = __float2bfloat16(x * s);
}

// Compute merge_w[T, K] = softmax(logits + b2) (or manual mix / solo override), and write telemetry
__global__ void k_deep_merge_softmax(const float* __restrict__ logits,
                                     const float* __restrict__ b2,
                                     const CrownControlDev* __restrict__ ctrl,
                                     float* __restrict__ w_out,
                                     float* __restrict__ telem_w,
                                     int T, int K) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  float w[4];
  if (ctrl && !ctrl->enabled) {
    for (int k = 0; k < K; ++k) w[k] = 1.f / float(K);
  } else if (ctrl && !ctrl->mix_auto) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) {
      w[k] = fmaxf(0.f, ctrl->mix[k]);
      sum += w[k];
    }
    if (sum < 1e-8f) {
      for (int k = 0; k < K; ++k) w[k] = 1.f / float(K);
    } else {
      for (int k = 0; k < K; ++k) w[k] /= sum;
    }
  } else {
    float z[4];
    float mx = -1e30f;
    for (int k = 0; k < K; ++k) {
      z[k] = logits[size_t(t) * K + k] + b2[k];
      mx = fmaxf(mx, z[k]);
    }
    float sum = 0.f;
    for (int k = 0; k < K; ++k) {
      w[k] = expf(z[k] - mx);
      sum += w[k];
    }
    for (int k = 0; k < K; ++k) w[k] /= (sum + 1e-20f);
  }
  for (int k = 0; k < K; ++k) {
    w_out[size_t(t) * K + k] = w[k];
    if (telem_w && t == T - 1) telem_w[k] = w[k];
  }
}

// Fuse H[K, T, D] and E[K, T, D] -> H_merged[T, D] and E_merged[T, D] using w[T, K]
__global__ void k_deep_merge_fuse(const float* __restrict__ H,
                                  const float* __restrict__ E,
                                  const float* __restrict__ w,
                                  float* __restrict__ H_out,
                                  float* __restrict__ E_out,
                                  int T, int K, int D) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = size_t(T) * D;
  if (i >= tot) return;
  int t = int(i / D);
  int d = int(i % D);
  float sh = 0.f, se = 0.f;
  for (int k = 0; k < K; ++k) {
    float wk = w[size_t(t) * K + k];
    size_t idx = (size_t(k) * T + t) * D + d;
    sh += wk * H[idx];
    if (E && E_out) se += wk * E[idx];
  }
  H_out[i] = sh;
  if (E && E_out) E_out[i] = se;
}

// Backward through StrandMerge fusion + routing supervision loss -> dH[K, T, D], dE[K, T, D], d_logits[T, K]
__global__ void k_deep_merge_fuse_bwd(const float* __restrict__ H,
                                      const float* __restrict__ E,
                                      const float* __restrict__ w,
                                      const float* __restrict__ dH_merged,
                                      const float* __restrict__ dE_merged,
                                      float* __restrict__ dH_k,
                                      float* __restrict__ dE_k,
                                      float* __restrict__ d_w,  // [T, K] accumulated via atomicAdd
                                      int T, int K, int D) {
  int row = blockIdx.x;
  if (row >= T) return;
  __shared__ float sm[8];
  for (int k = 0; k < K; ++k) {
    float wk = w[size_t(row) * K + k];
    float dw_acc = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      size_t mi = size_t(row) * D + d;
      size_t ki = (size_t(k) * T + row) * D + d;
      float ghm = dH_merged[mi];
      float gem = dE_merged ? dE_merged[mi] : 0.f;
      dH_k[ki] = wk * ghm;
      if (dE_k) dE_k[ki] = wk * gem;
      dw_acc += ghm * H[ki] + (E ? (gem * E[ki]) : 0.f);
    }
    dw_acc = block_sum256(dw_acc, sm);
    if (threadIdx.x == 0) d_w[size_t(row) * K + k] = dw_acc;
  }
}

__global__ void k_deep_merge_softmax_bwd(const float* __restrict__ w,
                                         const float* __restrict__ d_w,
                                         int target_dom,
                                         float route_w,
                                         float inv_T,
                                         float* __restrict__ d_logits,
                                         float* __restrict__ d_b2,
                                         int T, int K) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  float dot = 0.f;
  for (int k = 0; k < K; ++k) dot += w[size_t(t) * K + k] * d_w[size_t(t) * K + k];
  for (int k = 0; k < K; ++k) {
    float wk = w[size_t(t) * K + k];
    float dz = wk * (d_w[size_t(t) * K + k] - dot);
    if (route_w > 0.f && target_dom >= 0 && target_dom < K) {
      dz += route_w * inv_T * (wk - (k == target_dom ? 1.f : 0.f));
    }
    d_logits[size_t(t) * K + k] = dz;
    atomicAdd(&d_b2[k], dz);
  }
}

__global__ void k_deep_silu_f32_bwd(const float* __restrict__ pre_plus_b,
                                    const float* __restrict__ d_act_f32,
                                    float* __restrict__ d_pre_f32,
                                    __nv_bfloat16* __restrict__ d_pre_bf16,
                                    float* __restrict__ d_b1,
                                    int T, int M_dim) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = size_t(T) * M_dim;
  if (i >= tot) return;
  int c = int(i % M_dim);
  float x = pre_plus_b[i];
  float s = 1.f / (1.f + expf(-x));
  float ds = s * (1.f + x * (1.f - s));
  float g = d_act_f32[i] * ds;
  if (d_pre_f32) d_pre_f32[i] = g;
  if (d_pre_bf16) d_pre_bf16[i] = __float2bfloat16(g);
  if (d_b1) atomicAdd(&d_b1[c], g);
}

// Exact adjoint of Inkling's static_conv:
//   fwd: out[t, c] = (sum_{j=0..3} w[c, j] * ext[t + j] + x[t, c]) / sqrt(5), ext = [0,0,0, x]
//        (tap j=3 is current token t; tap j=2 is t-1; tap j=1 is t-2; tap j=0 is t-3)
//   bwd: d_x[t, c] = (d_out[t, c] + sum_{lag=0..3, t+lag < T} w[c, 3 - lag] * d_out[t + lag, c]) / sqrt(5)
__global__ void k_deep_static_conv_bwd(const float* __restrict__ d_out,  // [T, C]
                                       const float* __restrict__ conv_w, // [C, 4]
                                       float* __restrict__ d_x,          // [T, C]
                                       int T, int C) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = size_t(T) * C;
  if (i >= tot) return;
  int t = int(i / C);
  int c = int(i % C);
  const float* wc = conv_w + size_t(c) * 4;
  float acc = d_out[i];
  for (int lag = 0; lag < 4; ++lag) {
    int t2 = t + lag;
    if (t2 < T) acc += wc[3 - lag] * d_out[size_t(t2) * C + c];
  }
  d_x[i] = acc * 0.4472135955f;  // 1 / sqrt(5)
}

// Exact analytical MoE router backward from d_moe_sum[T, H] & frozen per-expert down[T, 8, H]!
// Computes exact d_z[T, 128] (sparse at the 8 selected experts) and accumulates d_bias_delta[128].
__global__ void k_deep_router_bwd(const float* __restrict__ d_moe_sum,     // [T, H]
                                  const __nv_bfloat16* __restrict__ down,  // [T, 8, H]
                                  const int* __restrict__ idx,             // [T, 8]
                                  const float* __restrict__ wts,           // [T, 8]
                                  const float* __restrict__ router_logits, // [T, 128] (post + bias_delta)
                                  float* __restrict__ d_z,                 // [T, 128] (pre-zeroed!)
                                  float* __restrict__ d_bias_delta,        // [128] (accumulated!)
                                  int T, int H) {
  int t = blockIdx.x;
  if (t >= T) return;
  __shared__ float sm[8];
  __shared__ float gw[8];
  __shared__ float s_sel[8];
  __shared__ int e_sel[8];

  const float* drow = d_moe_sum + size_t(t) * H;
  for (int slot = 0; slot < 8; ++slot) {
    const __nv_bfloat16* erow = down + (size_t(t) * 8 + slot) * H;
    float dot = 0.f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
      dot += drow[d] * __bfloat162float(erow[d]);
    }
    dot = block_sum256(dot, sm);
    if (threadIdx.x == 0) {
      gw[slot] = dot;
      int ei = idx[size_t(t) * 8 + slot];
      e_sel[slot] = ei;
      float z = router_logits[size_t(t) * 128 + ei];
      s_sel[slot] = 1.f / (1.f + expf(-z));
    }
    __syncthreads();
  }

  if (threadIdx.x < 8) {
    int slot = threadIdx.x;
    float sum_s = 0.f, sum_gww = 0.f;
    for (int a = 0; a < 8; ++a) {
      sum_s += s_sel[a];
      sum_gww += gw[a] * wts[size_t(t) * 8 + a];
    }
    float ds = (ROUTE_SCALE * gw[slot] - sum_gww) / (sum_s + 1e-20f);
    float s = s_sel[slot];
    float dz = ds * s * (1.f - s);
    int ei = e_sel[slot];
    d_z[size_t(t) * 128 + ei] += dz;
    if (d_bias_delta) atomicAdd(&d_bias_delta[ei], dz);
  }
}

// 128-Expert MoE Niche Repulsion gradient across all K=4 strands at one layer!
// p_bar[k, e] = mean_t sigmoid(z[k, t, e]); L_niche = lambda * sum_{i < j} cos(p_bar[i], p_bar[j])
// Adds exact dL_niche / dz[k, t, e] directly to d_z[k, t, e] and d_bias_delta[k, e] for ALL 128 experts!
__global__ void k_deep_niche_mean(const float* __restrict__ z_all,  // [K, T, 128]
                                  float* __restrict__ p_bar,        // [K, 128]
                                  int K, int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= K * 128) return;
  int k = idx / 128;
  int e = idx % 128;
  float sum = 0.f;
  for (int t = 0; t < T; ++t) {
    float z = z_all[(size_t(k) * T + t) * 128 + e];
    sum += 1.f / (1.f + expf(-z));
  }
  p_bar[idx] = sum / float(T);
}

__global__ void k_deep_niche_grad(const float* __restrict__ z_all,   // [K, T, 128]
                                  const float* __restrict__ p_bar,   // [K, 128]
                                  float* __restrict__ d_z_all,       // [K, T, 128]
                                  float* __restrict__ d_bias_all,    // [K, 128] (stride = 5*128, offset by li*128!)
                                  int bias_stride,
                                  float lambda, int K, int T) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= K * 128) return;
  int ki = idx / 128;
  int e = idx % 128;

  // Compute exact d(sum_{j != ki} cos(p_i, p_j)) / d(p_i[e])
  float norm_i2 = 0.f;
  for (int x = 0; x < 128; ++x) {
    float v = p_bar[ki * 128 + x];
    norm_i2 += v * v;
  }
  float norm_i = sqrtf(norm_i2 + 1e-12f);
  float pi_e = p_bar[ki * 128 + e];

  float dp_e = 0.f;
  for (int kj = 0; kj < K; ++kj) {
    if (kj == ki) continue;
    float norm_j2 = 0.f, dot = 0.f;
    for (int x = 0; x < 128; ++x) {
      float vi = p_bar[ki * 128 + x];
      float vj = p_bar[kj * 128 + x];
      norm_j2 += vj * vj;
      dot += vi * vj;
    }
    float norm_j = sqrtf(norm_j2 + 1e-12f);
    float denom = norm_i * norm_j;
    float pj_e = p_bar[kj * 128 + e];
    dp_e += (pj_e / denom) - (dot / (denom * norm_i2 + 1e-12f)) * pi_e;
  }

  float scale = (lambda / float(T)) * dp_e;
  float db = 0.f;
  for (int t = 0; t < T; ++t) {
    size_t zi = (size_t(ki) * T + t) * 128 + e;
    float z = z_all[zi];
    float s = 1.f / (1.f + expf(-z));
    float dz = scale * s * (1.f - s);
    d_z_all[zi] += dz;
    db += dz;
  }
  if (d_bias_all) d_bias_all[size_t(ki) * bias_stride + e] += db;
}

// Pairwise cosine^2 repulsion on strand hidden deltas (H_k - H_base)
__global__ void k_deep_repulsion_grad(const float* __restrict__ H,       // [K, T, D]
                                      const float* __restrict__ H_ref,   // [T, D] (or mean of H)
                                      float* __restrict__ dH,            // [K, T, D]
                                      float rep_w, int T, int K, int D) {
  int t = blockIdx.x;
  if (t >= T) return;
  __shared__ float sm[8];
  __shared__ float norms[4];
  __shared__ float dots[16];

  for (int k = 0; k < K; ++k) {
    float sq = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float v = H[(size_t(k) * T + t) * D + d] - H_ref[size_t(t) * D + d];
      sq += v * v;
    }
    sq = block_sum256(sq, sm);
    if (threadIdx.x == 0) norms[k] = sqrtf(sq + 1e-8f);
    __syncthreads();
  }
  for (int i = 0; i < K; ++i) {
    for (int j = i + 1; j < K; ++j) {
      float dot = 0.f;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vi = H[(size_t(i) * T + t) * D + d] - H_ref[size_t(t) * D + d];
        float vj = H[(size_t(j) * T + t) * D + d] - H_ref[size_t(t) * D + d];
        dot += vi * vj;
      }
      dot = block_sum256(dot, sm);
      if (threadIdx.x == 0) {
        dots[i * K + j] = dot;
        dots[j * K + i] = dot;
      }
      __syncthreads();
    }
  }
  float scale = rep_w / float(T * 6);
  for (int i = 0; i < K; ++i) {
    float ni = norms[i];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float vi = H[(size_t(i) * T + t) * D + d] - H_ref[size_t(t) * D + d];
      float g = 0.f;
      for (int j = 0; j < K; ++j) {
        if (j == i) continue;
        float nj = norms[j];
        float c = dots[i * K + j] / (ni * nj);
        float vj = H[(size_t(j) * T + t) * D + d] - H_ref[size_t(t) * D + d];
        g += 2.f * c * (vj / (ni * nj) - c * vi / (ni * ni));
      }
      dH[(size_t(i) * T + t) * D + d] += scale * g;
    }
  }
}

// Exact softcapped CE loss + optional KL(P_base || P_crown) anchor + assistant-only mask over 200,058 vocab:
//   s(z) = 30 * tanh(z / 30)
//   L = (1/N_mask) sum_t mask[t] * (-log p_crown(y_t)) + (kl_w / T) sum_t KL(p_base || p_crown)
__global__ void k_deep_softcap_ce_bwd(const float* __restrict__ raw_logits,
                                      const float* __restrict__ base_logits,   // optional [T, V] for KL anchor
                                      const int32_t* __restrict__ targets,
                                      const uint8_t* __restrict__ mask,        // optional [T] (1=CE, 0=prompt)
                                      __nv_bfloat16* __restrict__ d_raw_bf16,
                                      float* __restrict__ loss_out,
                                      int T, int V, float inv_masked, float kl_w, float inv_T) {
  int t = blockIdx.x;
  if (t >= T) return;
  const float* row = raw_logits + size_t(t) * V;
  const float* brow = (base_logits && kl_w > 0.f) ? (base_logits + size_t(t) * V) : nullptr;
  __nv_bfloat16* drow = d_raw_bf16 ? (d_raw_bf16 + size_t(t) * V) : nullptr;
  int tgt = targets[t];
  float m_t = mask ? float(mask[t]) : 1.f;
  constexpr float C = LOGIT_SOFTCAP;
  constexpr float invC = 1.f / C;

  __shared__ float sm[8];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  auto block_max = [&](float mx) {
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    float bmx = (threadIdx.x < 8) ? sm[threadIdx.x] : -1e30f;
    if (wid == 0) {
      for (int off = 4; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_down_sync(0xffffffffu, bmx, off));
      if (threadIdx.x == 0) sm[0] = bmx;
    }
    __syncthreads();
    return sm[0];
  };

  float mx = -1e30f;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    float s = C * tanhf(row[v] * invC);
    mx = fmaxf(mx, s);
  }
  float bmx = block_max(mx);

  float sum_exp = 0.f;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    float s = C * tanhf(row[v] * invC);
    sum_exp += expf(s - bmx);
  }
  sum_exp = block_sum256(sum_exp, sm);
  float lse = bmx + logf(sum_exp + 1e-20f);
  if (threadIdx.x == 0 && loss_out && m_t > 0.f) {
    float st = C * tanhf(row[tgt] * invC);
    atomicAdd(loss_out, (lse - st) * inv_masked);
  }
  if (!drow) return;

  float base_bmx = 0.f, inv_base_se = 0.f;
  if (brow) {
    float mx_b = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
      mx_b = fmaxf(mx_b, C * tanhf(brow[v] * invC));
    }
    base_bmx = block_max(mx_b);
    float se_b = 0.f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
      se_b += expf(C * tanhf(brow[v] * invC) - base_bmx);
    }
    se_b = block_sum256(se_b, sm);
    inv_base_se = 1.f / (se_b + 1e-20f);
  }

  float inv_se = 1.f / (sum_exp + 1e-20f);
  float kl_scale = brow ? (kl_w * inv_T) : 0.f;
  float ce_scale = m_t * inv_masked;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    float th = tanhf(row[v] * invC);
    float p = expf(C * th - bmx) * inv_se;
    float ds = ce_scale * (p - (v == tgt ? 1.f : 0.f));
    if (brow) {
      float pb = expf(C * tanhf(brow[v] * invC) - base_bmx) * inv_base_se;
      ds += kl_scale * (p - pb);
    }
    float dz = ds * (1.f - th * th);
    drow[v] = __float2bfloat16(dz);
  }
}

// Exact backward through Inkling's final_read `mix({B0, B1, B2, E_merged, new_block}, final_query, final_norm)`!
// Given d_xf[T, D] (FP32 from d_raw_logits @ unembed), computes exact d_new_block[T, D] and d_E_merged[T, D]!
__global__ void k_deep_final_read_bwd(const float* __restrict__ B0,
                                      const float* __restrict__ B1,
                                      const float* __restrict__ B2,
                                      const float* __restrict__ E_m,
                                      const float* __restrict__ S4,        // new_block = part_23 + ablate(y2_23)
                                      const float* __restrict__ q_final,   // [D]
                                      const float* __restrict__ norm_w,    // [D]
                                      const float* __restrict__ d_xf,      // [T, D]
                                      float* __restrict__ d_S4,            // [T, D]
                                      float* __restrict__ d_E_m,           // [T, D]
                                      int T, int D) {
  int t = blockIdx.x;
  if (t >= T) return;
  const float* s[5] = {
      B0 + size_t(t) * D, B1 + size_t(t) * D, B2 + size_t(t) * D,
      E_m + size_t(t) * D, S4 + size_t(t) * D};
  __shared__ float sm[8];
  __shared__ float alpha[5];
  __shared__ float rinv_s[5];
  __shared__ float dot_qs[5];
  __shared__ float d_alpha[5];

  // 1. Recompute exact attention-residual weights alpha[0..4]
  for (int i = 0; i < 5; ++i) {
    float sq = 0.f, dq = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float v = s[i][d];
      sq += v * v;
      dq += v * q_final[d];
    }
    sq = block_sum256(sq, sm);
    dq = block_sum256(dq, sm);
    if (threadIdx.x == 0) {
      rinv_s[i] = rsqrtf(sq / float(D) + EPS);
      dot_qs[i] = dq;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float logits[5];
    float mx = -1e30f;
    for (int i = 0; i < 5; ++i) {
      logits[i] = rinv_s[i] * dot_qs[i];
      mx = fmaxf(mx, logits[i]);
    }
    float se = 0.f;
    for (int i = 0; i < 5; ++i) {
      alpha[i] = expf(logits[i] - mx);
      se += alpha[i];
    }
    for (int i = 0; i < 5; ++i) alpha[i] /= (se + 1e-20f);
  }
  __syncthreads();

  // 2. Exact RMSNorm(mixed) * norm_w backward -> d_mixed
  const float* dxfr = d_xf + size_t(t) * D;
  float sq_m = 0.f, dot_m = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float m = alpha[0] * s[0][d] + alpha[1] * s[1][d] + alpha[2] * s[2][d] + alpha[3] * s[3][d] + alpha[4] * s[4][d];
    sq_m += m * m;
    dot_m += dxfr[d] * norm_w[d] * m;
  }
  sq_m = block_sum256(sq_m, sm);
  dot_m = block_sum256(dot_m, sm);
  float inv_d = 1.f / float(D);
  float rinv_m = rsqrtf(sq_m * inv_d + EPS);
  float rinv_m3 = rinv_m * rinv_m * rinv_m;

  // 3. Exact d_alpha[i] = <d_mixed, s[i]>
  for (int i = 0; i < 5; ++i) {
    float da = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float m = alpha[0] * s[0][d] + alpha[1] * s[1][d] + alpha[2] * s[2][d] + alpha[3] * s[3][d] + alpha[4] * s[4][d];
      float dm = dxfr[d] * norm_w[d] * rinv_m - m * (dot_m * inv_d * rinv_m3);
      da += dm * s[i][d];
    }
    da = block_sum256(da, sm);
    if (threadIdx.x == 0) d_alpha[i] = da;
    __syncthreads();
  }
  __shared__ float d_logit[5];
  if (threadIdx.x == 0) {
    float ad = 0.f;
    for (int i = 0; i < 5; ++i) ad += alpha[i] * d_alpha[i];
    for (int i = 0; i < 5; ++i) d_logit[i] = alpha[i] * (d_alpha[i] - ad);
  }
  __syncthreads();

  // 4. Write exact d_S4 (i=4) and d_E_m (i=3)
  float* out_s4 = d_S4 + size_t(t) * D;
  float* out_e = d_E_m ? (d_E_m + size_t(t) * D) : nullptr;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float m = alpha[0] * s[0][d] + alpha[1] * s[1][d] + alpha[2] * s[2][d] + alpha[3] * s[3][d] + alpha[4] * s[4][d];
    float dm = dxfr[d] * norm_w[d] * rinv_m - m * (dot_m * inv_d * rinv_m3);
    // d(logit_4)/d(s4) = rinv_4 * q_final - (dot_qs4 * inv_d * rinv_4^3) * s4
    float r4 = rinv_s[4];
    float dl4 = d_logit[4] * (r4 * q_final[d] - (dot_qs[4] * inv_d * r4 * r4 * r4) * s[4][d]);
    out_s4[d] = alpha[4] * dm + dl4;
    if (out_e) {
      float r3 = rinv_s[3];
      float dl3 = d_logit[3] * (r3 * q_final[d] - (dot_qs[3] * inv_d * r3 * r3 * r3) * s[3][d]);
      out_e[d] = alpha[3] * dm + dl3;
    }
  }
}

// AdamW step with optional skip_zero_grad (exact Stage-1 strand isolation!)
__global__ void k_deep_adamw_step(float* __restrict__ w_f32,
                                  __nv_bfloat16* __restrict__ w_bf16,
                                  const float* __restrict__ g_f32,
                                  float* __restrict__ m_f32,
                                  float* __restrict__ v_f32,
                                  size_t n, float lr, float wd, float b1, float b2,
                                  float inv_bc1, float inv_bc2, float grad_scale,
                                  bool skip_zero_grad) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float raw_g = g_f32[i];
  if (skip_zero_grad && raw_g == 0.f) return;
  float g = raw_g * grad_scale;
  if (!isfinite(g)) g = 0.f;
  float m = b1 * m_f32[i] + (1.f - b1) * g;
  float v = b2 * v_f32[i] + (1.f - b2) * g * g;
  m_f32[i] = m;
  v_f32[i] = v;
  float mh = m * inv_bc1;
  float vh = v * inv_bc2;
  float w = w_f32[i];
  w = w * (1.f - lr * wd) - lr * mh / (sqrtf(vh) + 1e-8f);
  w_f32[i] = w;
  if (w_bf16) w_bf16[i] = __float2bfloat16(w);
}

__global__ void k_grad_sq_norm(const float* __restrict__ g, float* __restrict__ out, size_t n) {
  float acc = 0.f;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float v = g[i];
    if (isfinite(v)) acc += v * v;
  }
  __shared__ float sm[8];
  acc = block_sum256(acc, sm);
  if (threadIdx.x == 0) atomicAdd(out, acc);
}

// ── Weight Parameter Layout (Shared between Runtime and Trainer) ─────────────

struct DeepWeights {
  DeviceBuffer strand_embed;  // BF16 [4, 2304]
  DeviceBuffer pass_gate;     // F32  [4]
  DeviceBuffer router_bias;   // F32  [4, 5, 128]
  DeviceBuffer router_A;      // BF16 [4, 5, 32, 2304]
  DeviceBuffer router_B;      // BF16 [4, 5, 128, 32]
  DeviceBuffer wo_A;          // BF16 [4, 5, 32, 3072]
  DeviceBuffer wo_B;          // BF16 [4, 5, 2304, 32]
  DeviceBuffer mlp_gate;      // BF16 [4, 5, 128, 2304]
  DeviceBuffer mlp_up;        // BF16 [4, 5, 128, 2304]
  DeviceBuffer mlp_down;      // BF16 [4, 5, 2304, 128]
  DeviceBuffer link_norm;     // F32  [2, 4, 2304]
  DeviceBuffer link_q;        // BF16 [2, 512, 2304]
  DeviceBuffer link_k;        // BF16 [2, 512, 2304]
  DeviceBuffer link_v;        // BF16 [2, 512, 2304]
  DeviceBuffer link_o;        // BF16 [2, 2304, 512]
  DeviceBuffer link_null_k;   // BF16 [2, 4, 512]
  DeviceBuffer link_null_v;   // BF16 [2, 4, 512]
  DeviceBuffer merge_w1;      // BF16 [256, 4*2304]
  DeviceBuffer merge_b1;      // F32  [256]
  DeviceBuffer merge_w2;      // BF16 [4, 256]
  DeviceBuffer merge_b2;      // F32  [4]

  const __nv_bfloat16* emb_k(int k) const { return static_cast<const __nv_bfloat16*>(strand_embed.p) + size_t(k) * DEEP_D; }
  const float* rbias_kl(int k, int li) const { return static_cast<const float*>(router_bias.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_EXPERTS; }
  const __nv_bfloat16* rA_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(router_A.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_ROUTER_RANK * DEEP_D; }
  const __nv_bfloat16* rB_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(router_B.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_EXPERTS * DEEP_ROUTER_RANK; }
  const __nv_bfloat16* woA_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(wo_A.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_WO_RANK * DEEP_ATTN_DIM; }
  const __nv_bfloat16* woB_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(wo_B.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_D * DEEP_WO_RANK; }
  const __nv_bfloat16* mg_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(mlp_gate.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_MLP_DIM * DEEP_D; }
  const __nv_bfloat16* mu_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(mlp_up.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_MLP_DIM * DEEP_D; }
  const __nv_bfloat16* md_kl(int k, int li) const { return static_cast<const __nv_bfloat16*>(mlp_down.p) + (size_t(k) * DEEP_LAYERS + li) * DEEP_D * DEEP_MLP_DIM; }

  const float* lnorm(int m) const { return static_cast<const float*>(link_norm.p) + size_t(m) * DEEP_K * DEEP_D; }
  const __nv_bfloat16* lq(int m) const { return static_cast<const __nv_bfloat16*>(link_q.p) + size_t(m) * DEEP_LINK_DIM * DEEP_D; }
  const __nv_bfloat16* lk(int m) const { return static_cast<const __nv_bfloat16*>(link_k.p) + size_t(m) * DEEP_LINK_DIM * DEEP_D; }
  const __nv_bfloat16* lv(int m) const { return static_cast<const __nv_bfloat16*>(link_v.p) + size_t(m) * DEEP_LINK_DIM * DEEP_D; }
  const __nv_bfloat16* lo(int m) const { return static_cast<const __nv_bfloat16*>(link_o.p) + size_t(m) * DEEP_D * DEEP_LINK_DIM; }
  const __nv_bfloat16* lnk(int m) const { return static_cast<const __nv_bfloat16*>(link_null_k.p) + size_t(m) * DEEP_K * DEEP_LINK_DIM; }
  const __nv_bfloat16* lnv(int m) const { return static_cast<const __nv_bfloat16*>(link_null_v.p) + size_t(m) * DEEP_K * DEEP_LINK_DIM; }
};

void save_deep_safetensors(const std::filesystem::path& path, const DeepWeights& w,
                           const std::array<std::string, DEEP_K>& aliases, int default_passes,
                           cudaStream_t stream) {
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    const void* dev_ptr;
    size_t nbytes;
  };
  std::vector<Entry> entries = {
      {"deep.strand_embed", "BF16", {DEEP_K, DEEP_D}, w.strand_embed.p, w.strand_embed.bytes},
      {"deep.pass_gate", "F32", {DEEP_K}, w.pass_gate.p, w.pass_gate.bytes},
      {"deep.router_bias", "F32", {DEEP_K, DEEP_LAYERS, DEEP_EXPERTS}, w.router_bias.p, w.router_bias.bytes},
      {"deep.router_A", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_ROUTER_RANK, DEEP_D}, w.router_A.p, w.router_A.bytes},
      {"deep.router_B", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_EXPERTS, DEEP_ROUTER_RANK}, w.router_B.p, w.router_B.bytes},
      {"deep.wo_A", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_WO_RANK, DEEP_ATTN_DIM}, w.wo_A.p, w.wo_A.bytes},
      {"deep.wo_B", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_D, DEEP_WO_RANK}, w.wo_B.p, w.wo_B.bytes},
      {"deep.mlp_gate", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_MLP_DIM, DEEP_D}, w.mlp_gate.p, w.mlp_gate.bytes},
      {"deep.mlp_up", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_MLP_DIM, DEEP_D}, w.mlp_up.p, w.mlp_up.bytes},
      {"deep.mlp_down", "BF16", {DEEP_K, DEEP_LAYERS, DEEP_D, DEEP_MLP_DIM}, w.mlp_down.p, w.mlp_down.bytes},
      {"deep.link_norm", "F32", {DEEP_LINKS, DEEP_K, DEEP_D}, w.link_norm.p, w.link_norm.bytes},
      {"deep.link_q", "BF16", {DEEP_LINKS, DEEP_LINK_DIM, DEEP_D}, w.link_q.p, w.link_q.bytes},
      {"deep.link_k", "BF16", {DEEP_LINKS, DEEP_LINK_DIM, DEEP_D}, w.link_k.p, w.link_k.bytes},
      {"deep.link_v", "BF16", {DEEP_LINKS, DEEP_LINK_DIM, DEEP_D}, w.link_v.p, w.link_v.bytes},
      {"deep.link_o", "BF16", {DEEP_LINKS, DEEP_D, DEEP_LINK_DIM}, w.link_o.p, w.link_o.bytes},
      {"deep.link_null_k", "BF16", {DEEP_LINKS, DEEP_K, DEEP_LINK_DIM}, w.link_null_k.p, w.link_null_k.bytes},
      {"deep.link_null_v", "BF16", {DEEP_LINKS, DEEP_K, DEEP_LINK_DIM}, w.link_null_v.p, w.link_null_v.bytes},
      {"deep.merge_w1", "BF16", {DEEP_MERGE_DIM, DEEP_K * DEEP_D}, w.merge_w1.p, w.merge_w1.bytes},
      {"deep.merge_b1", "F32", {DEEP_MERGE_DIM}, w.merge_b1.p, w.merge_b1.bytes},
      {"deep.merge_w2", "BF16", {DEEP_K, DEEP_MERGE_DIM}, w.merge_w2.p, w.merge_w2.bytes},
      {"deep.merge_b2", "F32", {DEEP_K}, w.merge_b2.p, w.merge_b2.bytes},
  };

  CUDA_CHECK(cudaStreamSynchronize(stream));
  Json hdr;
  Json meta;
  meta["format"] = "squidling-deep-crown-v2";
  meta["split_start"] = std::to_string(DEEP_START);
  meta["split_end"] = std::to_string(DEEP_END);
  meta["k"] = std::to_string(DEEP_K);
  meta["d"] = std::to_string(DEEP_D);
  meta["default_passes"] = std::to_string(default_passes);
  meta["aliases"] = aliases[0] + "," + aliases[1] + "," + aliases[2] + "," + aliases[3];
  hdr["__metadata__"] = meta;

  size_t off = 0;
  for (const auto& e : entries) {
    Json t;
    t["dtype"] = e.dtype;
    t["shape"] = e.shape;
    t["data_offsets"] = {off, off + e.nbytes};
    hdr[e.name] = t;
    off += e.nbytes;
  }

  std::string hdr_str = hdr.dump();
  while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');
  uint64_t hdr_len = uint64_t(hdr_str.size());

  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("DeepCrown: cannot open output " + path.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr_str.data(), std::streamsize(hdr_str.size()));

  std::vector<char> host_buf;
  for (const auto& e : entries) {
    host_buf.resize(e.nbytes);
    CUDA_CHECK(cudaMemcpy(host_buf.data(), e.dev_ptr, e.nbytes, cudaMemcpyDeviceToHost));
    out.write(host_buf.data(), std::streamsize(e.nbytes));
  }
  out.close();
}

void load_deep_safetensors(const std::filesystem::path& path, DeepWeights& w,
                           std::array<std::string, DEEP_K>& aliases, int& default_passes,
                           cudaStream_t stream) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("DeepCrown: cannot open " + path.string());
  uint64_t hdr_len = 0;
  in.read(reinterpret_cast<char*>(&hdr_len), 8);
  if (!in || hdr_len > (1ull << 26)) throw std::runtime_error("DeepCrown: invalid safetensors header");
  std::string hdr_str(hdr_len, '\0');
  in.read(hdr_str.data(), std::streamsize(hdr_len));
  Json hdr = Json::parse(hdr_str);
  const uint64_t data_base = 8 + hdr_len;

  default_passes = 2;
  if (hdr.contains("__metadata__")) {
    const auto& meta = hdr["__metadata__"];
    if (meta.contains("default_passes")) {
      default_passes = std::clamp(std::stoi(meta["default_passes"].get<std::string>()), 1, DEEP_MAX_PASSES);
    }
    if (meta.contains("aliases")) {
      std::stringstream ss(meta["aliases"].get<std::string>());
      std::string item;
      for (int k = 0; k < DEEP_K && std::getline(ss, item, ','); ++k) {
        if (!item.empty()) aliases[k] = item;
      }
    }
  }

  auto load_buf = [&](const std::string& name, DeviceBuffer& dst, size_t expected_bytes) {
    if (!hdr.contains(name)) throw std::runtime_error("DeepCrown: missing tensor " + name);
    const auto& info = hdr[name];
    uint64_t s0 = info["data_offsets"][0].get<uint64_t>();
    uint64_t s1 = info["data_offsets"][1].get<uint64_t>();
    size_t nb = size_t(s1 - s0);
    if (nb != expected_bytes) {
      throw std::runtime_error("DeepCrown: size mismatch for " + name + " (" + std::to_string(nb) + " vs " +
                               std::to_string(expected_bytes) + ")");
    }
    std::vector<char> tmp(nb);
    in.seekg(std::streamoff(data_base + s0));
    in.read(tmp.data(), std::streamsize(nb));
    dst = DeviceBuffer{nb};
    CUDA_CHECK(cudaMemcpyAsync(dst.p, tmp.data(), nb, cudaMemcpyHostToDevice, stream));
  };

  load_buf("deep.strand_embed", w.strand_embed, size_t(DEEP_K) * DEEP_D * 2);
  load_buf("deep.pass_gate", w.pass_gate, size_t(DEEP_K) * 4);
  load_buf("deep.router_bias", w.router_bias, size_t(DEEP_K) * DEEP_LAYERS * DEEP_EXPERTS * 4);
  load_buf("deep.router_A", w.router_A, size_t(DEEP_K) * DEEP_LAYERS * DEEP_ROUTER_RANK * DEEP_D * 2);
  load_buf("deep.router_B", w.router_B, size_t(DEEP_K) * DEEP_LAYERS * DEEP_EXPERTS * DEEP_ROUTER_RANK * 2);
  load_buf("deep.wo_A", w.wo_A, size_t(DEEP_K) * DEEP_LAYERS * DEEP_WO_RANK * DEEP_ATTN_DIM * 2);
  load_buf("deep.wo_B", w.wo_B, size_t(DEEP_K) * DEEP_LAYERS * DEEP_D * DEEP_WO_RANK * 2);
  load_buf("deep.mlp_gate", w.mlp_gate, size_t(DEEP_K) * DEEP_LAYERS * DEEP_MLP_DIM * DEEP_D * 2);
  load_buf("deep.mlp_up", w.mlp_up, size_t(DEEP_K) * DEEP_LAYERS * DEEP_MLP_DIM * DEEP_D * 2);
  load_buf("deep.mlp_down", w.mlp_down, size_t(DEEP_K) * DEEP_LAYERS * DEEP_D * DEEP_MLP_DIM * 2);
  load_buf("deep.link_norm", w.link_norm, size_t(DEEP_LINKS) * DEEP_K * DEEP_D * 4);
  load_buf("deep.link_q", w.link_q, size_t(DEEP_LINKS) * DEEP_LINK_DIM * DEEP_D * 2);
  load_buf("deep.link_k", w.link_k, size_t(DEEP_LINKS) * DEEP_LINK_DIM * DEEP_D * 2);
  load_buf("deep.link_v", w.link_v, size_t(DEEP_LINKS) * DEEP_LINK_DIM * DEEP_D * 2);
  load_buf("deep.link_o", w.link_o, size_t(DEEP_LINKS) * DEEP_D * DEEP_LINK_DIM * 2);
  load_buf("deep.link_null_k", w.link_null_k, size_t(DEEP_LINKS) * DEEP_K * DEEP_LINK_DIM * 2);
  load_buf("deep.link_null_v", w.link_null_v, size_t(DEEP_LINKS) * DEEP_K * DEEP_LINK_DIM * 2);
  load_buf("deep.merge_w1", w.merge_w1, size_t(DEEP_MERGE_DIM) * DEEP_K * DEEP_D * 2);
  load_buf("deep.merge_b1", w.merge_b1, size_t(DEEP_MERGE_DIM) * 4);
  load_buf("deep.merge_w2", w.merge_w2, size_t(DEEP_K) * DEEP_MERGE_DIM * 2);
  load_buf("deep.merge_b2", w.merge_b2, size_t(DEEP_K) * 4);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Helper: run one lateral StrandLink (m = 0 after L19, m = 1 after L22) on H_in [K, T, D] FP32 -> add delta to dst[K, T, D] FP32
void run_strand_link_fwd(cublasHandle_t cublas, const DeepWeights& w, int link_m,
                         const float* H_in, float* dst_add, int T,
                         __nv_bfloat16* buf_norm,   // [K, T, D]
                         __nv_bfloat16* buf_q,      // [K, T, LD]
                         __nv_bfloat16* buf_k,      // [K, T, LD]
                         __nv_bfloat16* buf_v,      // [K, T, LD]
                         __nv_bfloat16* buf_ctx,    // [K, T, LD]
                         float* buf_delta,          // [K, T, D]
                         float* attn_probs,         // [T, K, NH, K+1] or null
                         const CrownControlDev* ctrl,
                         float* telem_mass,         // [K * (K+1)] or null
                         cudaStream_t stream) {
  const int KT = DEEP_K * T;
  k_deep_rmsnorm_f32<<<KT, 256, 0, stream>>>(H_in, w.lnorm(link_m), buf_norm, T, DEEP_K, DEEP_D, EPS);
  gemm_bf16(cublas, false, true, buf_norm, w.lq(link_m), buf_q, KT, DEEP_LINK_DIM, DEEP_D);
  gemm_bf16(cublas, false, true, buf_norm, w.lk(link_m), buf_k, KT, DEEP_LINK_DIM, DEEP_D);
  gemm_bf16(cublas, false, true, buf_norm, w.lv(link_m), buf_v, KT, DEEP_LINK_DIM, DEEP_D);
  if (telem_mass) CUDA_CHECK(cudaMemsetAsync(telem_mass, 0, DEEP_K * (DEEP_K + 1) * sizeof(float), stream));
  k_deep_link_attn_fwd<<<T * DEEP_K * DEEP_LINK_HEADS, DEEP_LINK_HD, 0, stream>>>(
      buf_q, buf_k, buf_v, w.lnk(link_m), w.lnv(link_m), ctrl, buf_ctx, attn_probs, telem_mass,
      T, DEEP_K, DEEP_LINK_HEADS, DEEP_LINK_HD);
  gemm_bf16_to_f32(cublas, false, true, buf_ctx, w.lo(link_m), buf_delta, KT, DEEP_D, DEEP_LINK_DIM);
  size_t tot = size_t(KT) * DEEP_D;
  k_axpy_f32_gated<<<(tot + 255) / 256, 256, 0, stream>>>(dst_add, buf_delta, ctrl, 1.f, tot);
}

// Helper: run StrandMerge on H_in [K, T, D] and E_in [K, T, D] -> H_out [T, D], E_out [T, D]
void run_strand_merge_fwd(cublasHandle_t cublas, const DeepWeights& w,
                          const float* H_in, const float* E_in,
                          float* H_out, float* E_out, int T,
                          __nv_bfloat16* buf_concat,   // [T, K*D]
                          float* buf_h1_pre,           // [T, MERGE_DIM]
                          float* buf_h1_pb,            // [T, MERGE_DIM] (optional for bwd)
                          __nv_bfloat16* buf_h1_act,   // [T, MERGE_DIM]
                          float* buf_logits,           // [T, K]
                          float* buf_w,                // [T, K]
                          const CrownControlDev* ctrl,
                          float* telem_w,              // [K] or null
                          cudaStream_t stream) {
  k_deep_merge_pack<<<DEEP_K * T, 256, 0, stream>>>(H_in, buf_concat, T, DEEP_K, DEEP_D, EPS);
  gemm_bf16_to_f32(cublas, false, true, buf_concat, static_cast<const __nv_bfloat16*>(w.merge_w1.p),
                   buf_h1_pre, T, DEEP_MERGE_DIM, DEEP_K * DEEP_D);
  size_t hm = size_t(T) * DEEP_MERGE_DIM;
  k_deep_bias_silu_f32_to_bf16<<<(hm + 255) / 256, 256, 0, stream>>>(
      buf_h1_pre, static_cast<const float*>(w.merge_b1.p), buf_h1_pb, buf_h1_act, T, DEEP_MERGE_DIM);
  gemm_bf16_to_f32(cublas, false, true, buf_h1_act, static_cast<const __nv_bfloat16*>(w.merge_w2.p),
                   buf_logits, T, DEEP_K, DEEP_MERGE_DIM);
  k_deep_merge_softmax<<<(T + 63) / 64, 64, 0, stream>>>(
      buf_logits, static_cast<const float*>(w.merge_b2.p), ctrl, buf_w, telem_w, T, DEEP_K);
  size_t tot = size_t(T) * DEEP_D;
  k_deep_merge_fuse<<<(tot + 255) / 256, 256, 0, stream>>>(H_in, E_in, buf_w, H_out, E_out, T, DEEP_K, DEEP_D);
}

}  // namespace

// ── DeepCrown Runtime Implementation ─────────────────────────────────────────

struct DeepCrown::Impl {
  static constexpr int NUM_SLOTS = DEEP_MAX_PASSES * DEEP_K * DEEP_LAYERS;  // 60 sliding slots

  cublasHandle_t cublas = nullptr;
  DeepWeights w;
  int max_m = 8;

  // Per-strand sliding KV rings and conv states (60 slots: [pass, strand, li])
  DeviceBuffer k_ring;     // BF16 [60, 1024, 1024] = 125.8 MB
  DeviceBuffer v_ring;     // BF16 [60, 1024, 1024] = 125.8 MB
  DeviceBuffer ring_pos;   // I64  [60, 1024]       = 0.49 MB
  DeviceBuffer conv_k;     // F32  [60, 3, 1024]    = 0.74 MB
  DeviceBuffer conv_v;     // F32  [60, 3, 1024]    = 0.74 MB
  DeviceBuffer conv_attn;  // F32  [60, 3, 2304]    = 1.66 MB
  DeviceBuffer conv_mlp;   // F32  [60, 3, 2304]    = 1.66 MB

  // Fixed-address CUDA-graph-safe control & telemetry
  DeviceBuffer ctrl_dev;
  DeviceBuffer telem_dev;

  // Fixed-address decode scratch (m <= max_m, 100% CUDA-graph safe!)
  DeviceBuffer d_E_k;         // F32  [K, max_m, D]
  DeviceBuffer d_E_lap;       // F32  [K, max_m, D]
  DeviceBuffer d_H_prev;      // F32  [K, max_m, D]
  DeviceBuffer d_H_cur;       // F32  [K, max_m, D]
  DeviceBuffer d_part_k;      // F32  [K, max_m, D]
  DeviceBuffer d_y2_k;        // F32  [K, max_m, D]
  DeviceBuffer d_hid_k;       // F32  [max_m, D]
  DeviceBuffer d_router_z;    // F32  [max_m, 128]
  DeviceBuffer d_r_tmp;       // BF16 [max_m, 32]
  DeviceBuffer d_wo_tmp;      // BF16 [max_m, 32]
  DeviceBuffer d_wo_delta;    // F32  [max_m, D]
  DeviceBuffer d_mlp_g;       // BF16 [max_m, 128]
  DeviceBuffer d_mlp_u;       // BF16 [max_m, 128]
  DeviceBuffer d_mlp_a;       // BF16 [max_m, 128]
  DeviceBuffer d_mlp_delta;   // F32  [max_m, D]
  DeviceBuffer d_link_norm;   // BF16 [K, max_m, D]
  DeviceBuffer d_link_q;      // BF16 [K, max_m, 512]
  DeviceBuffer d_link_k;      // BF16 [K, max_m, 512]
  DeviceBuffer d_link_v;      // BF16 [K, max_m, 512]
  DeviceBuffer d_link_ctx;    // BF16 [K, max_m, 512]
  DeviceBuffer d_link_delta;  // F32  [K, max_m, D]
  DeviceBuffer d_m_concat;    // BF16 [max_m, K*D]
  DeviceBuffer d_m_h1_pre;    // F32  [max_m, 256]
  DeviceBuffer d_m_h1_act;    // BF16 [max_m, 256]
  DeviceBuffer d_m_logits;    // F32  [max_m, K]
  DeviceBuffer d_m_w;         // F32  [max_m, K]

  // Cached block pointer tables for dense::mix (built on warmup outside CUDA graph capture!)
  std::map<std::vector<const float*>, DeviceBuffer> tables;

  // Lazily-grown prefill scratch (prefill is never graph-captured)
  int prefill_cap = 0;
  DeviceBuffer p_E_k, p_E_lap, p_H_prev, p_H_cur, p_part_k, p_y2_k, p_hid_k;
  DeviceBuffer p_r_tmp, p_wo_tmp, p_wo_delta, p_mlp_g, p_mlp_u, p_mlp_a, p_mlp_delta;
  DeviceBuffer p_link_norm, p_link_q, p_link_k, p_link_v, p_link_ctx, p_link_delta;
  DeviceBuffer p_m_concat, p_m_h1_pre, p_m_h1_act, p_m_logits, p_m_w;

  static int slot(int pass, int k, int li) {
    return (pass * DEEP_K + k) * DEEP_LAYERS + li;
  }

  __nv_bfloat16* k_ring_at(int s) const { return static_cast<__nv_bfloat16*>(k_ring.p) + size_t(s) * WINDOW * KV_DIM; }
  __nv_bfloat16* v_ring_at(int s) const { return static_cast<__nv_bfloat16*>(v_ring.p) + size_t(s) * WINDOW * KV_DIM; }
  int64_t* ring_pos_at(int s) const { return static_cast<int64_t*>(ring_pos.p) + size_t(s) * WINDOW; }
  float* conv_k_at(int s) const { return static_cast<float*>(conv_k.p) + size_t(s) * 3 * KV_DIM; }
  float* conv_v_at(int s) const { return static_cast<float*>(conv_v.p) + size_t(s) * 3 * KV_DIM; }
  float* conv_attn_at(int s) const { return static_cast<float*>(conv_attn.p) + size_t(s) * 3 * DEEP_D; }
  float* conv_mlp_at(int s) const { return static_cast<float*>(conv_mlp.p) + size_t(s) * 3 * DEEP_D; }

  const float* const* block_table(const std::vector<const float*>& blocks) {
    auto it = tables.find(blocks);
    if (it == tables.end()) {
      DeviceBuffer b{std::max<size_t>(blocks.size(), 1) * sizeof(void*)};
      if (!blocks.empty()) b.copy_from_host(blocks.data(), blocks.size() * sizeof(void*));
      it = tables.emplace(blocks, std::move(b)).first;
    }
    return static_cast<const float* const*>(it->second.p);
  }

  void ensure_prefill(int T) {
    if (T <= prefill_cap) return;
    prefill_cap = T;
    const size_t KT = size_t(DEEP_K) * T;
    p_E_k = DeviceBuffer{KT * DEEP_D * 4};
    p_E_lap = DeviceBuffer{KT * DEEP_D * 4};
    p_H_prev = DeviceBuffer{KT * DEEP_D * 4};
    p_H_cur = DeviceBuffer{KT * DEEP_D * 4};
    p_part_k = DeviceBuffer{KT * DEEP_D * 4};
    p_y2_k = DeviceBuffer{KT * DEEP_D * 4};
    p_hid_k = DeviceBuffer{size_t(T) * DEEP_D * 4};
    p_r_tmp = DeviceBuffer{size_t(T) * DEEP_ROUTER_RANK * 2};
    p_wo_tmp = DeviceBuffer{size_t(T) * DEEP_WO_RANK * 2};
    p_wo_delta = DeviceBuffer{size_t(T) * DEEP_D * 4};
    p_mlp_g = DeviceBuffer{size_t(T) * DEEP_MLP_DIM * 2};
    p_mlp_u = DeviceBuffer{size_t(T) * DEEP_MLP_DIM * 2};
    p_mlp_a = DeviceBuffer{size_t(T) * DEEP_MLP_DIM * 2};
    p_mlp_delta = DeviceBuffer{size_t(T) * DEEP_D * 4};
    p_link_norm = DeviceBuffer{KT * DEEP_D * 2};
    p_link_q = DeviceBuffer{KT * DEEP_LINK_DIM * 2};
    p_link_k = DeviceBuffer{KT * DEEP_LINK_DIM * 2};
    p_link_v = DeviceBuffer{KT * DEEP_LINK_DIM * 2};
    p_link_ctx = DeviceBuffer{KT * DEEP_LINK_DIM * 2};
    p_link_delta = DeviceBuffer{KT * DEEP_D * 4};
    p_m_concat = DeviceBuffer{size_t(T) * DEEP_K * DEEP_D * 2};
    p_m_h1_pre = DeviceBuffer{size_t(T) * DEEP_MERGE_DIM * 4};
    p_m_h1_act = DeviceBuffer{size_t(T) * DEEP_MERGE_DIM * 2};
    p_m_logits = DeviceBuffer{size_t(T) * DEEP_K * 4};
    p_m_w = DeviceBuffer{size_t(T) * DEEP_K * 4};
  }

  ~Impl() {
    if (cublas) cublasDestroy(cublas);
  }
};

DeepCrown::DeepCrown(const std::filesystem::path& safetensors_path, int max_m, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()), path_(safetensors_path.string()) {
  impl_->max_m = max_m;
  DC_CUBLAS(cublasCreate(&impl_->cublas));
  if (stream) DC_CUBLAS(cublasSetStream(impl_->cublas, stream));

  int def_passes = 2;
  load_deep_safetensors(safetensors_path, impl_->w, aliases_, def_passes, stream);
  ctrl_.passes = def_passes;
  ctrl_.enabled = true;

  constexpr int S = Impl::NUM_SLOTS;
  impl_->k_ring = DeviceBuffer{size_t(S) * WINDOW * KV_DIM * 2};
  impl_->v_ring = DeviceBuffer{size_t(S) * WINDOW * KV_DIM * 2};
  impl_->ring_pos = DeviceBuffer{size_t(S) * WINDOW * 8};
  impl_->conv_k = DeviceBuffer{size_t(S) * 3 * KV_DIM * 4};
  impl_->conv_v = DeviceBuffer{size_t(S) * 3 * KV_DIM * 4};
  impl_->conv_attn = DeviceBuffer{size_t(S) * 3 * DEEP_D * 4};
  impl_->conv_mlp = DeviceBuffer{size_t(S) * 3 * DEEP_D * 4};
  impl_->k_ring.fill(0);
  impl_->v_ring.fill(0);
  reset_state(stream);

  impl_->ctrl_dev = DeviceBuffer{sizeof(CrownControlDev)};
  impl_->telem_dev = DeviceBuffer{sizeof(DeepTelemetryDev)};
  CrownControlDev hc;
  CUDA_CHECK(cudaMemcpyAsync(impl_->ctrl_dev.p, &hc, sizeof(hc), cudaMemcpyHostToDevice, stream));
  DeepTelemetryDev ht{};
  for (int k = 0; k < DEEP_K; ++k) ht.merge_w[k] = 0.25f;
  CUDA_CHECK(cudaMemcpyAsync(impl_->telem_dev.p, &ht, sizeof(ht), cudaMemcpyHostToDevice, stream));

  const size_t KM = size_t(DEEP_K) * max_m;
  impl_->d_E_k = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_E_lap = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_H_prev = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_H_cur = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_part_k = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_y2_k = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_hid_k = DeviceBuffer{size_t(max_m) * DEEP_D * 4};
  impl_->d_router_z = DeviceBuffer{size_t(max_m) * DEEP_EXPERTS * 4};
  impl_->d_r_tmp = DeviceBuffer{size_t(max_m) * DEEP_ROUTER_RANK * 2};
  impl_->d_wo_tmp = DeviceBuffer{size_t(max_m) * DEEP_WO_RANK * 2};
  impl_->d_wo_delta = DeviceBuffer{size_t(max_m) * DEEP_D * 4};
  impl_->d_mlp_g = DeviceBuffer{size_t(max_m) * DEEP_MLP_DIM * 2};
  impl_->d_mlp_u = DeviceBuffer{size_t(max_m) * DEEP_MLP_DIM * 2};
  impl_->d_mlp_a = DeviceBuffer{size_t(max_m) * DEEP_MLP_DIM * 2};
  impl_->d_mlp_delta = DeviceBuffer{size_t(max_m) * DEEP_D * 4};
  impl_->d_link_norm = DeviceBuffer{KM * DEEP_D * 2};
  impl_->d_link_q = DeviceBuffer{KM * DEEP_LINK_DIM * 2};
  impl_->d_link_k = DeviceBuffer{KM * DEEP_LINK_DIM * 2};
  impl_->d_link_v = DeviceBuffer{KM * DEEP_LINK_DIM * 2};
  impl_->d_link_ctx = DeviceBuffer{KM * DEEP_LINK_DIM * 2};
  impl_->d_link_delta = DeviceBuffer{KM * DEEP_D * 4};
  impl_->d_m_concat = DeviceBuffer{size_t(max_m) * DEEP_K * DEEP_D * 2};
  impl_->d_m_h1_pre = DeviceBuffer{size_t(max_m) * DEEP_MERGE_DIM * 4};
  impl_->d_m_h1_act = DeviceBuffer{size_t(max_m) * DEEP_MERGE_DIM * 2};
  impl_->d_m_logits = DeviceBuffer{size_t(max_m) * DEEP_K * 4};
  impl_->d_m_w = DeviceBuffer{size_t(max_m) * DEEP_K * 4};
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

DeepCrown::~DeepCrown() = default;

void DeepCrown::reset_state(cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(impl_->ring_pos.p, 0xff, impl_->ring_pos.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(impl_->conv_k.p, 0, impl_->conv_k.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(impl_->conv_v.p, 0, impl_->conv_v.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(impl_->conv_attn.p, 0, impl_->conv_attn.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(impl_->conv_mlp.p, 0, impl_->conv_mlp.bytes, stream));
}

DeepCrown::Snapshot DeepCrown::snapshot(cudaStream_t stream) const {
  Snapshot snap;
  for (const DeviceBuffer* b : {&impl_->ring_pos, &impl_->conv_k, &impl_->conv_v, &impl_->conv_attn, &impl_->conv_mlp}) {
    DeviceBuffer copy{b->bytes};
    CUDA_CHECK(cudaMemcpyAsync(copy.p, b->p, b->bytes, cudaMemcpyDeviceToDevice, stream));
    snap.tensors.push_back(std::move(copy));
  }
  return snap;
}

void DeepCrown::restore(const Snapshot& snap, cudaStream_t stream) {
  DeviceBuffer* dsts[5] = {&impl_->ring_pos, &impl_->conv_k, &impl_->conv_v, &impl_->conv_attn, &impl_->conv_mlp};
  for (int i = 0; i < 5 && i < int(snap.tensors.size()); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(dsts[i]->p, snap.tensors[i].p, dsts[i]->bytes, cudaMemcpyDeviceToDevice, stream));
  }
}

bool DeepCrown::set_control(const CrownControl& ctrl, cudaStream_t stream) {
  int clamped_passes = std::clamp(ctrl.passes, 1, DEEP_MAX_PASSES);
  bool need_recapture = (clamped_passes != ctrl_.passes) || (ctrl.enabled != ctrl_.enabled);
  ctrl_ = ctrl;
  ctrl_.passes = clamped_passes;
  CrownControlDev hc;
  hc.enabled = ctrl_.enabled ? 1 : 0;
  hc.cut_links = ctrl_.cut_links ? 1 : 0;
  hc.mix_auto = ctrl_.mix_auto ? 1 : 0;
  for (int i = 0; i < DEEP_K; ++i) {
    hc.mix[i] = ctrl_.mix[i];
    hc.value_off[i] = ctrl_.value_off[i];
  }
  for (int i = 0; i < DEEP_K * DEEP_K; ++i) hc.hear[i] = ctrl_.hear[i];
  CUDA_CHECK(cudaMemcpyAsync(impl_->ctrl_dev.p, &hc, sizeof(hc), cudaMemcpyHostToDevice, stream));
  return need_recapture;
}

CrownTelemetry DeepCrown::read_telemetry(cudaStream_t stream) const {
  DeepTelemetryDev ht{};
  CUDA_CHECK(cudaMemcpyAsync(&ht, impl_->telem_dev.p, sizeof(ht), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CrownTelemetry out;
  out.loaded = true;
  out.enabled = ctrl_.enabled;
  out.passes = ctrl_.passes;
  out.mode = "deep-l18";
  out.path = path_;
  out.aliases = aliases_;
  out.control = ctrl_;
  for (int k = 0; k < DEEP_K; ++k) {
    out.last_merge_w[k] = ht.merge_w[k];
    for (int s = 0; s < DEEP_TOPK; ++s) out.expert_top_ids[k][s] = ht.expert_top_ids[k * DEEP_TOPK + s];
  }
  for (int i = 0; i < DEEP_K * (DEEP_K + 1); ++i) out.last_link_mass[i] = ht.link_mass[i];

  // Compute live mean pairwise Jaccard overlap across the 4 strands' top-8 L22 experts
  double sum_j = 0.0;
  int pairs = 0;
  for (int i = 0; i < DEEP_K; ++i) {
    for (int j = i + 1; j < DEEP_K; ++j) {
      int inter = 0;
      for (int a = 0; a < DEEP_TOPK; ++a) {
        for (int b = 0; b < DEEP_TOPK; ++b) {
          if (out.expert_top_ids[i][a] == out.expert_top_ids[j][b]) {
            ++inter;
            break;
          }
        }
      }
      int uni = 2 * DEEP_TOPK - inter;
      sum_j += (uni > 0) ? double(inter) / double(uni) : 1.0;
      ++pairs;
    }
  }
  out.expert_overlap = pairs > 0 ? float(sum_j / pairs) : 1.0f;
  return out;
}

void DeepCrown::decode_l18_l22(const Weights& w, const Ablation& abl, Buffers& b, const std::int64_t* pos,
                               const LoopPlan& plan, void* attn_ws, std::size_t attn_ws_bytes,
                               const int* single_segments, bool pdl, cudaStream_t stream) {
  const int m = b.m;
  if (m > impl_->max_m) throw std::invalid_argument("DeepCrown::decode_l18_l22: m > max_m");
  DC_CUBLAS(cublasSetStream(impl_->cublas, stream));

  const int last_pass = plan.num_passes - 1;
  const int base_v18 = 6 + plan.num_passes * (LOOP_END - LOOP_START);
  const float* B0 = f32p(b.B0);
  const float* B1 = f32p(b.B1);
  const float* B2 = f32p(b.B2[last_pass]);
  float* E_shared = f32m(b.E[last_pass]);
  const float* attn_dirs = f32p(abl.attn_dirs);
  const float* attn_w = f32p(abl.attn_w);
  const float* mlp_dirs = f32p(abl.mlp_dirs);
  const float* mlp_w = f32p(abl.mlp_w);

  auto* ctrl = static_cast<const CrownControlDev*>(impl_->ctrl_dev.p);
  auto* telem = static_cast<DeepTelemetryDev*>(impl_->telem_dev.p);
  float* E_k_all = static_cast<float*>(impl_->d_E_k.p);
  float* E_lap_all = static_cast<float*>(impl_->d_E_lap.p);
  float* H_prev_all = static_cast<float*>(impl_->d_H_prev.p);
  float* H_cur_all = static_cast<float*>(impl_->d_H_cur.p);
  float* part_all = static_cast<float*>(impl_->d_part_k.p);
  float* y2_all = static_cast<float*>(impl_->d_y2_k.p);
  float* hid_tmp = static_cast<float*>(impl_->d_hid_k.p);
  const size_t md = size_t(m) * DEEP_D;

  // 1. Fork E[last_pass] -> E_k[k] = E[last_pass] + strand_embed[k]
  for (int k = 0; k < DEEP_K; ++k) {
    k_add_strand_embed<<<(md + 255) / 256, 256, 0, stream>>>(
        E_shared, impl_->w.emb_k(k), E_k_all + size_t(k) * md, ctrl, m, DEEP_D);
  }

  const int n_passes = std::clamp(ctrl_.passes, 1, DEEP_MAX_PASSES);
  auto make_mix = [&](const std::vector<const float*>& blocks, const float* base, const float* write,
                      const float* abl_r, const float* abl_w, float* partial_out, const Tensor* queries,
                      const float* norm_w, __nv_bfloat16* out_bf16) {
    dense::MixParams mp;
    mp.blocks = blocks.empty() ? nullptr : impl_->block_table(blocks);
    mp.nblocks = int(blocks.size());
    mp.base = base;
    mp.write = write;
    mp.abl_r = write ? abl_r : nullptr;
    mp.abl_d = write && abl.detect ? abl_r + size_t(NUM_VISITS) * DEEP_D : nullptr;
    mp.abl_w = write ? abl_w : nullptr;
    mp.partial_out = partial_out;
    mp.queries = queries ? f32p(*queries) : nullptr;
    mp.Q = queries ? queries->ne[1] : 1;
    mp.norm_w = norm_w;
    mp.out_bf16 = out_bf16;
    mp.out_f32 = nullptr;
    mp.M = m;
    return mp;
  };

  for (int pass = 0; pass < n_passes; ++pass) {
    // On pass 0, E_lap_k = E_k; on pass >= 1, E_lap_k = E_k + H_prev_k (recurrent feedback!)
    if (pass == 0) {
      CUDA_CHECK(cudaMemcpyAsync(E_lap_all, E_k_all, size_t(DEEP_K) * md * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      size_t tot = size_t(DEEP_K) * md;
      k_vec_add_f32<<<(tot + 255) / 256, 256, 0, stream>>>(E_k_all, H_prev_all, E_lap_all, tot);
    }

    for (int li = 0; li < DEEP_LAYERS; ++li) {
      const int l = DEEP_START + li;
      const int v = base_v18 + li;
      const int av = plan.abl_visit[v];
      const int pv = plan.abl_visit[v - 1];
      const Layer& layer = w.layers[l];
      const bool boundary = (li == 0);  // L18 is a block boundary!
      const float* r_prev = mlp_dirs + size_t(pv) * DEEP_D;
      const float* w_prev = mlp_w + 4 * size_t(pv);
      const float* r_attn = attn_dirs + size_t(av) * DEEP_D;
      const float* w_attn = attn_w + 4 * size_t(av);

      for (int k = 0; k < DEEP_K; ++k) {
        const int s = Impl::slot(pass, k, li);
        float* E_lk = E_lap_all + size_t(k) * md;
        float* part_k = part_all + size_t(k) * md;
        float* y2_k = y2_all + size_t(k) * md;

        // ---- Attention read
        std::vector<const float*> blocks = boundary
            ? std::vector<const float*>{B0, B1, B2}
            : std::vector<const float*>{B0, B1, B2, E_lk};
        const float* base_in = boundary ? E_lk : part_k;
        const float* write_in = boundary ? nullptr : y2_k;
        float* hid_k = boundary ? E_lk : hid_tmp;
        float* partial_out = boundary ? nullptr : hid_tmp;
        dense::mix(make_mix(blocks, base_in, write_in, r_prev, w_prev, partial_out,
                            &layer.attn_query, f32p(layer.attn_norm_mix), bf16m(b.xin)),
                   pdl, stream);

        // ---- Frozen sliding attention with per-strand KV ring & conv state
        dense::proj(bf16m(b.xin), m, dense_matrix(layer.wproj), single_segments, num_segs(false),
                    f32m(b.proj_sliding), pdl, stream);
        attn::DecodeArgs a;
        a.proj = f32p(b.proj_sliding);
        a.M = m;
        a.q_scale = f32p(layer.q_scale);
        a.r_scale = f32p(layer.r_scale);
        a.rel_proj = f32p(layer.rel_proj);
        a.k_conv = f32p(layer.k_conv);
        a.v_conv = f32p(layer.v_conv);
        a.conv_k_state = impl_->conv_k_at(s);
        a.conv_v_state = impl_->conv_v_at(s);
        a.k_cache = impl_->k_ring_at(s);
        a.v_cache = impl_->v_ring_at(s);
        a.cache_rows = WINDOW;
        a.kpos = impl_->ring_pos_at(s);
        a.pos = pos;
        a.window = WINDOW;
        a.log_scaling = false;
        a.workspace = attn_ws;
        a.workspace_size = attn_ws_bytes;
        a.out = bf16m(b.attn_out);
        attn::attn_decode(a, stream);

        // ---- Frozen wo + post-attn conv + Per-strand wo rank-32 LoRA delta
        dense::proj_conv(bf16m(b.attn_out), m, dense_matrix(layer.wo), f32p(layer.attn_conv),
                         impl_->conv_attn_at(s), f32m(b.y), nullptr, pdl, stream);
        gemm_bf16(impl_->cublas, false, true, bf16m(b.attn_out), impl_->w.woA_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->d_wo_tmp.p), m, DEEP_WO_RANK, DEEP_ATTN_DIM);
        gemm_bf16_to_f32(impl_->cublas, false, true, static_cast<const __nv_bfloat16*>(impl_->d_wo_tmp.p),
                         impl_->w.woB_kl(k, li), static_cast<float*>(impl_->d_wo_delta.p), m, DEEP_D, DEEP_WO_RANK);
        k_axpy_f32_gated<<<(md + 255) / 256, 256, 0, stream>>>(
            f32m(b.y), static_cast<const float*>(impl_->d_wo_delta.p), ctrl, 1.f, md);

        // ---- MLP read
        std::vector<const float*> mlp_blocks = {B0, B1, B2, E_lk};
        const float* mbase = boundary ? nullptr : hid_k;
        dense::mix(make_mix(mlp_blocks, mbase, f32p(b.y), r_attn, w_attn, part_k,
                            &layer.mlp_query, f32p(layer.mlp_norm1), bf16m(b.xm)),
                   pdl, stream);

        // ---- Per-strand steered 128-expert MoE router
        float* r_z = static_cast<float*>(impl_->d_router_z.p);
        gemm_bf16_to_f32(impl_->cublas, false, true, bf16m(b.xm), bf16p(layer.router_bf16),
                         r_z, m, DEEP_EXPERTS, DEEP_D, 1.f, 0.f);
        gemm_bf16(impl_->cublas, false, true, bf16m(b.xm), impl_->w.rA_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->d_r_tmp.p), m, DEEP_ROUTER_RANK, DEEP_D);
        gemm_bf16_to_f32(impl_->cublas, false, true, static_cast<const __nv_bfloat16*>(impl_->d_r_tmp.p),
                         impl_->w.rB_kl(k, li), r_z, m, DEEP_EXPERTS, DEEP_ROUTER_RANK, 1.f, 1.f);
        int* telem_ids = (pass == 0 && li == DEEP_LAYERS - 1) ? (telem->expert_top_ids + k * DEEP_TOPK) : nullptr;
        k_deep_router_topk<<<m, 128, 0, stream>>>(
            r_z, f32p(layer.router_bias), impl_->w.rbias_kl(k, li), ctrl,
            static_cast<int*>(b.idx.data), f32m(b.wts), nullptr, telem_ids, m);

        // ---- Frozen 128-expert NVFP4 MoE + post-MLP conv
        const Experts& ex = layer.experts;
        const moe::Format fmt = static_cast<moe::Format>(static_cast<int>(ex.fmt));
        moe::moe_up(bf16m(b.xm), m, static_cast<const int*>(b.idx.data), ex.w13.data, ex.w13_scale.data,
                    f32p(ex.w13_factor), fmt, bf16m(b.act), pdl, stream);
        moe::moe_down(bf16m(b.act), m, static_cast<const int*>(b.idx.data), f32p(b.wts), ex.w2.data, ex.w2_scale.data,
                      f32p(ex.w2_factor), fmt, f32p(layer.mlp_conv), impl_->conv_mlp_at(s), y2_k, nullptr, pdl, stream);

        // ---- Per-strand private SwiGLU residual adapter (d=128)
        gemm_bf16(impl_->cublas, false, true, bf16m(b.xm), impl_->w.mg_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->d_mlp_g.p), m, DEEP_MLP_DIM, DEEP_D);
        gemm_bf16(impl_->cublas, false, true, bf16m(b.xm), impl_->w.mu_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->d_mlp_u.p), m, DEEP_MLP_DIM, DEEP_D);
        size_t ma = size_t(m) * DEEP_MLP_DIM;
        k_deep_silu_mul_fwd<<<(ma + 255) / 256, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(impl_->d_mlp_g.p),
            static_cast<const __nv_bfloat16*>(impl_->d_mlp_u.p),
            static_cast<__nv_bfloat16*>(impl_->d_mlp_a.p), ma);
        gemm_bf16_to_f32(impl_->cublas, false, true, static_cast<const __nv_bfloat16*>(impl_->d_mlp_a.p),
                         impl_->w.md_kl(k, li), static_cast<float*>(impl_->d_mlp_delta.p), m, DEEP_D, DEEP_MLP_DIM);
        k_axpy_f32_gated<<<(md + 255) / 256, 256, 0, stream>>>(
            y2_k, static_cast<const float*>(impl_->d_mlp_delta.p), ctrl, 1.f, md);
      }

      // ---- Lateral StrandLink cross-talk after L19 (li == 1) and after L22 (li == 4)
      if (li == 1 || li == 4) {
        const int link_m = (li == 1) ? 0 : 1;
        const float* r_cur = mlp_dirs + size_t(av) * DEEP_D;
        const float* w_cur = mlp_w + 4 * size_t(av);
        // Materialize current strand states H_cur[k] = part_k + ablate(y2_k)
        for (int k = 0; k < DEEP_K; ++k) {
          dense::mix(make_mix({}, part_all + size_t(k) * md, y2_all + size_t(k) * md,
                              r_cur, w_cur, H_cur_all + size_t(k) * md, nullptr, nullptr, nullptr),
                     pdl, stream);
        }
        float* dst_add = (li == 1) ? y2_all : H_cur_all;
        float* tm = (li == 4 && pass == n_passes - 1) ? telem->link_mass : nullptr;
        run_strand_link_fwd(impl_->cublas, impl_->w, link_m, H_cur_all, dst_add, m,
                            static_cast<__nv_bfloat16*>(impl_->d_link_norm.p),
                            static_cast<__nv_bfloat16*>(impl_->d_link_q.p),
                            static_cast<__nv_bfloat16*>(impl_->d_link_k.p),
                            static_cast<__nv_bfloat16*>(impl_->d_link_v.p),
                            static_cast<__nv_bfloat16*>(impl_->d_link_ctx.p),
                            static_cast<float*>(impl_->d_link_delta.p),
                            nullptr, ctrl, tm, stream);
      }
    }

    // ---- Vertical Euler blend across passes
    if (pass == 0) {
      CUDA_CHECK(cudaMemcpyAsync(H_prev_all, H_cur_all, size_t(DEEP_K) * md * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      const float inv_nm1 = 1.f / float(n_passes - 1);
      for (int k = 0; k < DEEP_K; ++k) {
        k_euler_pass_blend<<<(md + 255) / 256, 256, 0, stream>>>(
            H_prev_all + size_t(k) * md, H_cur_all + size_t(k) * md,
            static_cast<const float*>(impl_->w.pass_gate.p), ctrl, k, inv_nm1, md);
      }
    }
  }

  // ---- StrandMerge right before L23: fuse H_prev[4, m, D] -> b.hid and E_k[4, m, D] -> b.E[last_pass]
  run_strand_merge_fwd(impl_->cublas, impl_->w, H_prev_all, E_k_all, f32m(b.hid), E_shared, m,
                       static_cast<__nv_bfloat16*>(impl_->d_m_concat.p),
                       static_cast<float*>(impl_->d_m_h1_pre.p), nullptr,
                       static_cast<__nv_bfloat16*>(impl_->d_m_h1_act.p),
                       static_cast<float*>(impl_->d_m_logits.p),
                       static_cast<float*>(impl_->d_m_w.p),
                       ctrl, telem->merge_w, stream);
}

void DeepCrown::prefill_l18_l22(const Weights& w, const Ablation& abl, const LoopPlan& plan,
                                const float* B0, const float* B1, const float* B2_last,
                                float* E_last, float* hid_out, int T, int pos0,
                                const DeepPrefillScratch& sc, cudaStream_t stream) {
  impl_->ensure_prefill(T);
  DC_CUBLAS(cublasSetStream(impl_->cublas, stream));

  const int base_v18 = 6 + plan.num_passes * (LOOP_END - LOOP_START);
  const float* attn_dirs = f32p(abl.attn_dirs);
  const float* attn_w = f32p(abl.attn_w);
  const float* mlp_dirs = f32p(abl.mlp_dirs);
  const float* mlp_w = f32p(abl.mlp_w);

  auto* ctrl = static_cast<const CrownControlDev*>(impl_->ctrl_dev.p);
  auto* telem = static_cast<DeepTelemetryDev*>(impl_->telem_dev.p);
  float* E_k_all = static_cast<float*>(impl_->p_E_k.p);
  float* E_lap_all = static_cast<float*>(impl_->p_E_lap.p);
  float* H_prev_all = static_cast<float*>(impl_->p_H_prev.p);
  float* H_cur_all = static_cast<float*>(impl_->p_H_cur.p);
  float* part_all = static_cast<float*>(impl_->p_part_k.p);
  float* y2_all = static_cast<float*>(impl_->p_y2_k.p);
  float* hid_tmp = static_cast<float*>(impl_->p_hid_k.p);
  const size_t td = size_t(T) * DEEP_D;

  auto bf16_rows = [&](const Dense& d) -> const __nv_bfloat16* {
    if (!d.fp8()) return bf16p(d.w);
    dense::dequant_rows(d.w.data, f32p(d.scale), d.rows(), d.cols(), sc.wscratch, stream);
    return sc.wscratch;
  };
  auto mix_t = [&](const std::vector<const float*>& blocks, const float* base, const float* write,
                   const float* abl_r, const float* abl_w, float* partial_out, const float* queries,
                   const float* norm_w, __nv_bfloat16* out_bf16) {
    dense::MixParams p;
    p.blocks = blocks.empty() ? nullptr : impl_->block_table(blocks);
    p.nblocks = int(blocks.size());
    p.base = base;
    p.write = write;
    p.abl_r = write ? abl_r : nullptr;
    p.abl_d = write && abl.detect ? abl_r + size_t(NUM_VISITS) * DEEP_D : nullptr;
    p.abl_w = write ? abl_w : nullptr;
    p.partial_out = partial_out;
    p.queries = queries;
    p.Q = 1;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = nullptr;
    p.M = T;
    dense::mix(p, false, stream);
  };

  for (int k = 0; k < DEEP_K; ++k) {
    k_add_strand_embed<<<(td + 255) / 256, 256, 0, stream>>>(
        E_last, impl_->w.emb_k(k), E_k_all + size_t(k) * td, ctrl, T, DEEP_D);
  }

  const int n_passes = std::clamp(ctrl_.passes, 1, DEEP_MAX_PASSES);
  const int R = PROJ_ROWS_SLIDING;

  for (int pass = 0; pass < n_passes; ++pass) {
    if (pass == 0) {
      CUDA_CHECK(cudaMemcpyAsync(E_lap_all, E_k_all, size_t(DEEP_K) * td * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      size_t tot = size_t(DEEP_K) * td;
      k_vec_add_f32<<<(tot + 255) / 256, 256, 0, stream>>>(E_k_all, H_prev_all, E_lap_all, tot);
    }

    for (int li = 0; li < DEEP_LAYERS; ++li) {
      const int l = DEEP_START + li;
      const int v = base_v18 + li;
      const int av = plan.abl_visit[v];
      const int pv = plan.abl_visit[v - 1];
      const Layer& layer = w.layers[l];
      const bool boundary = (li == 0);
      const float* r_prev = mlp_dirs + size_t(pv) * DEEP_D;
      const float* w_prev = mlp_w + 4 * size_t(pv);
      const float* r_attn = attn_dirs + size_t(av) * DEEP_D;
      const float* w_attn = attn_w + 4 * size_t(av);

      for (int k = 0; k < DEEP_K; ++k) {
        const int s = Impl::slot(pass, k, li);
        float* E_lk = E_lap_all + size_t(k) * td;
        float* part_k = part_all + size_t(k) * td;
        float* y2_k = y2_all + size_t(k) * td;

        std::vector<const float*> blocks = boundary
            ? std::vector<const float*>{B0, B1, B2_last}
            : std::vector<const float*>{B0, B1, B2_last, E_lk};
        const float* base_in = boundary ? E_lk : part_k;
        const float* write_in = boundary ? nullptr : y2_k;
        float* hid_k = boundary ? E_lk : hid_tmp;
        float* partial_out = boundary ? nullptr : hid_tmp;
        mix_t(blocks, base_in, write_in, r_prev, w_prev, partial_out,
              f32p(layer.attn_query), f32p(layer.attn_norm_mix), sc.xin);

        const __nv_bfloat16* wp = bf16_rows(layer.wproj);
        sc.gemm->run(sc.xin, DEEP_D, wp, DEEP_D, sc.proj, R, false, T, R, DEEP_D, stream);

        __nv_bfloat16* kr = impl_->k_ring_at(s);
        __nv_bfloat16* vr = impl_->v_ring_at(s);
        int64_t* rp = impl_->ring_pos_at(s);
        pk::ring_gather(kr, vr, rp, pos0, T, sc.krows, sc.vrows, sc.kpos, sc.kpos_rows, stream);
        pk::AttnPrepParams ap;
        ap.proj = sc.proj; ap.ld = R; ap.T = T; ap.pos0 = pos0; ap.full = false;
        ap.q_scale = f32p(layer.q_scale); ap.r_scale = f32p(layer.r_scale);
        ap.k_w = f32p(layer.k_conv); ap.v_w = f32p(layer.v_conv);
        ap.conv_k = impl_->conv_k_at(s); ap.conv_v = impl_->conv_v_at(s);
        ap.q = sc.q; ap.rel = sc.rel16;
        ap.k_out = sc.krows + size_t(WINDOW) * KV_DIM;
        ap.v_out = sc.vrows + size_t(WINDOW) * KV_DIM;
        pk::attn_prep(ap, stream);
        pk::ring_update(sc.krows, sc.vrows, pos0, T, kr, vr, rp, stream);
        pk::key_tile_bounds(sc.kpos, WINDOW + T, sc.bounds, stream);
        pk::conv_state_update(impl_->conv_k_at(s), sc.proj + SEG_BEGIN[SEG_K], R, T, KV_DIM, stream);
        pk::conv_state_update(impl_->conv_v_at(s), sc.proj + SEG_BEGIN[SEG_V], R, T, KV_DIM, stream);
        pk::rel_logits(sc.rel16, f32p(layer.rel_proj), T, sc.rel, stream);
        pk::AttnParams at;
        at.q = sc.q; at.k = sc.krows; at.v = sc.vrows;
        at.kpos = sc.kpos; at.bounds = sc.bounds;
        at.L = WINDOW + T; at.T = T; at.pos0 = pos0; at.window = WINDOW;
        at.rel = sc.rel; at.proj = sc.proj; at.ld = R; at.out = sc.attn_out;
        pk::attention(at, stream);

        const __nv_bfloat16* wo = bf16_rows(layer.wo);
        sc.gemm->run(sc.attn_out, DEEP_ATTN_DIM, wo, DEEP_ATTN_DIM, sc.wo_out, DEEP_D, false, T, DEEP_D, DEEP_ATTN_DIM, stream);
        pk::static_conv(sc.wo_out, DEEP_D, T, DEEP_D, f32p(layer.attn_conv), impl_->conv_attn_at(s), sc.y, stream);
        pk::conv_state_update(impl_->conv_attn_at(s), sc.wo_out, DEEP_D, T, DEEP_D, stream);

        // Per-strand wo rank-32 LoRA delta
        gemm_bf16(impl_->cublas, false, true, sc.attn_out, impl_->w.woA_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->p_wo_tmp.p), T, DEEP_WO_RANK, DEEP_ATTN_DIM);
        gemm_bf16_to_f32(impl_->cublas, false, true, static_cast<const __nv_bfloat16*>(impl_->p_wo_tmp.p),
                         impl_->w.woB_kl(k, li), static_cast<float*>(impl_->p_wo_delta.p), T, DEEP_D, DEEP_WO_RANK);
        k_axpy_f32_gated<<<(td + 255) / 256, 256, 0, stream>>>(
            sc.y, static_cast<const float*>(impl_->p_wo_delta.p), ctrl, 1.f, td);

        // MLP read
        std::vector<const float*> mlp_blocks = {B0, B1, B2_last, E_lk};
        const float* mbase = boundary ? nullptr : hid_k;
        mix_t(mlp_blocks, mbase, sc.y, r_attn, w_attn, part_k, f32p(layer.mlp_query), f32p(layer.mlp_norm1), sc.xm);

        // Per-strand steered 128-expert router
        sc.gemm->run(sc.xm, DEEP_D, bf16p(layer.router_bf16), DEEP_D, sc.router_logits, DEEP_EXPERTS, true, T, DEEP_EXPERTS, DEEP_D, stream);
        gemm_bf16(impl_->cublas, false, true, sc.xm, impl_->w.rA_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->p_r_tmp.p), T, DEEP_ROUTER_RANK, DEEP_D);
        gemm_bf16_to_f32(impl_->cublas, false, true, static_cast<const __nv_bfloat16*>(impl_->p_r_tmp.p),
                         impl_->w.rB_kl(k, li), sc.router_logits, T, DEEP_EXPERTS, DEEP_ROUTER_RANK, 1.f, 1.f);
        CUDA_CHECK(cudaMemsetAsync(sc.counts, 0, DEEP_EXPERTS * sizeof(int), stream));
        int* telem_ids = (pass == 0 && li == DEEP_LAYERS - 1) ? (telem->expert_top_ids + k * DEEP_TOPK) : nullptr;
        k_deep_router_topk<<<T, 128, 0, stream>>>(
            sc.router_logits, f32p(layer.router_bias), impl_->w.rbias_kl(k, li), ctrl,
            sc.idx, sc.wts, sc.counts, telem_ids, T);

        const pk::MoeWork work{sc.counts, sc.tiles_n, sc.tiles, sc.pair_token, sc.pair_dst};
        pk::moe_route(sc.idx, T, work, stream);
        const Experts& ex = layer.experts;
        const pk::MoeExperts me{static_cast<int>(ex.fmt), ex.w13.data, ex.w13_scale.data,
                                f32p(ex.w13_factor), ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
        pk::moe_gate_up(me, sc.xm, T, work, sc.act, stream);
        pk::moe_down(me, sc.act, T, work, sc.down, stream);
        pk::moe_combine(sc.down, sc.wts, T, sc.moe_sum, stream);
        pk::static_conv(sc.moe_sum, DEEP_D, T, DEEP_D, f32p(layer.mlp_conv), impl_->conv_mlp_at(s), y2_k, stream);
        pk::conv_state_update(impl_->conv_mlp_at(s), sc.moe_sum, DEEP_D, T, DEEP_D, stream);

        // Per-strand private SwiGLU residual adapter
        gemm_bf16(impl_->cublas, false, true, sc.xm, impl_->w.mg_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->p_mlp_g.p), T, DEEP_MLP_DIM, DEEP_D);
        gemm_bf16(impl_->cublas, false, true, sc.xm, impl_->w.mu_kl(k, li),
                  static_cast<__nv_bfloat16*>(impl_->p_mlp_u.p), T, DEEP_MLP_DIM, DEEP_D);
        size_t ma = size_t(T) * DEEP_MLP_DIM;
        k_deep_silu_mul_fwd<<<(ma + 255) / 256, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(impl_->p_mlp_g.p),
            static_cast<const __nv_bfloat16*>(impl_->p_mlp_u.p),
            static_cast<__nv_bfloat16*>(impl_->p_mlp_a.p), ma);
        gemm_bf16_to_f32(impl_->cublas, false, true, static_cast<const __nv_bfloat16*>(impl_->p_mlp_a.p),
                         impl_->w.md_kl(k, li), static_cast<float*>(impl_->p_mlp_delta.p), T, DEEP_D, DEEP_MLP_DIM);
        k_axpy_f32_gated<<<(td + 255) / 256, 256, 0, stream>>>(
            y2_k, static_cast<const float*>(impl_->p_mlp_delta.p), ctrl, 1.f, td);
      }

      if (li == 1 || li == 4) {
        const int link_m = (li == 1) ? 0 : 1;
        const float* r_cur = mlp_dirs + size_t(av) * DEEP_D;
        const float* w_cur = mlp_w + 4 * size_t(av);
        for (int k = 0; k < DEEP_K; ++k) {
          mix_t({}, part_all + size_t(k) * td, y2_all + size_t(k) * td, r_cur, w_cur,
                H_cur_all + size_t(k) * td, nullptr, nullptr, nullptr);
        }
        float* dst_add = (li == 1) ? y2_all : H_cur_all;
        float* tm = (li == 4 && pass == n_passes - 1) ? telem->link_mass : nullptr;
        run_strand_link_fwd(impl_->cublas, impl_->w, link_m, H_cur_all, dst_add, T,
                            static_cast<__nv_bfloat16*>(impl_->p_link_norm.p),
                            static_cast<__nv_bfloat16*>(impl_->p_link_q.p),
                            static_cast<__nv_bfloat16*>(impl_->p_link_k.p),
                            static_cast<__nv_bfloat16*>(impl_->p_link_v.p),
                            static_cast<__nv_bfloat16*>(impl_->p_link_ctx.p),
                            static_cast<float*>(impl_->p_link_delta.p),
                            nullptr, ctrl, tm, stream);
      }
    }

    if (pass == 0) {
      CUDA_CHECK(cudaMemcpyAsync(H_prev_all, H_cur_all, size_t(DEEP_K) * td * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      const float inv_nm1 = 1.f / float(n_passes - 1);
      for (int k = 0; k < DEEP_K; ++k) {
        k_euler_pass_blend<<<(td + 255) / 256, 256, 0, stream>>>(
            H_prev_all + size_t(k) * td, H_cur_all + size_t(k) * td,
            static_cast<const float*>(impl_->w.pass_gate.p), ctrl, k, inv_nm1, td);
      }
    }
  }

  run_strand_merge_fwd(impl_->cublas, impl_->w, H_prev_all, E_k_all, hid_out, E_last, T,
                       static_cast<__nv_bfloat16*>(impl_->p_m_concat.p),
                       static_cast<float*>(impl_->p_m_h1_pre.p), nullptr,
                       static_cast<__nv_bfloat16*>(impl_->p_m_h1_act.p),
                       static_cast<float*>(impl_->p_m_logits.p),
                       static_cast<float*>(impl_->p_m_w.p),
                       ctrl, telem->merge_w, stream);
}

// ── Full-Backprop Two-Stage Native CUDA Trainer for Deep-Split L18..L22 ──────

DeepCrownEvalMatrix train_deep_crown(const std::vector<DeepCrownChunk>& train_chunks,
                                     const std::vector<DeepCrownChunk>& val_chunks,
                                     const FrozenTail& tail,
                                     const DeepCrownTrainConfig& cfg,
                                     cudaStream_t stream,
                                     std::function<void(const std::string&)> log_cb) {
  auto log = [&](const std::string& s) {
    if (log_cb) log_cb(s);
  };
  if (train_chunks.empty() || val_chunks.empty()) {
    throw std::invalid_argument("train_deep_crown: empty train or val chunks");
  }
  int max_T = 0;
  for (const auto& c : train_chunks) max_T = std::max(max_T, c.T);
  for (const auto& c : val_chunks) max_T = std::max(max_T, c.T);
  const int n_passes = std::clamp(cfg.passes, 1, DEEP_MAX_PASSES);

  cublasHandle_t cublas = nullptr;
  DC_CUBLAS(cublasCreate(&cublas));
  DC_CUBLAS(cublasSetStream(cublas, stream));
  pk::Gemm pk_gemm;

  // 1. Dequantize frozen unembed to BF16 once (~922 MB) for blazing-fast forward & backward head GEMMs
  DeviceBuffer unembed_bf16_buf;
  const __nv_bfloat16* unembed_bf16 = nullptr;
  if (tail.unembed.fp8()) {
    unembed_bf16_buf = DeviceBuffer{size_t(UNPADDED_VOCAB) * DEEP_D * 2};
    dense::dequant_rows(tail.unembed.w.data, f32p(tail.unembed.scale), UNPADDED_VOCAB, DEEP_D,
                        static_cast<__nv_bfloat16*>(unembed_bf16_buf.p), stream);
    unembed_bf16 = static_cast<const __nv_bfloat16*>(unembed_bf16_buf.p);
  } else {
    unembed_bf16 = bf16p(tail.unembed.w);
  }

  // 2. Allocate & initialize all trainable parameters (lossless step-0 identity!)
  DeepWeights W;
  struct Param {
    std::string name;
    bool is_bf16 = true;
    bool is_private = true;  // private per-strand (Stage 1) vs shared/joint (Stage 2)
    bool is_router = false;  // also updated gently in Stage 2 under Niche Repulsion!
    size_t numel = 0;
    DeviceBuffer* bf16_buf = nullptr;
    DeviceBuffer* f32_direct = nullptr;  // for pure-F32 params
    DeviceBuffer master;
    DeviceBuffer grad;
    DeviceBuffer m;
    DeviceBuffer v;
  };
  std::vector<Param> params;
  std::mt19937 rng(20261203);

  auto add_bf16 = [&](const std::string& name, DeviceBuffer& buf, size_t n, float init_std,
                      bool is_priv, bool is_router) {
    buf = DeviceBuffer{n * 2};
    Param p;
    p.name = name; p.is_bf16 = true; p.is_private = is_priv; p.is_router = is_router;
    p.numel = n; p.bf16_buf = &buf;
    p.master = DeviceBuffer{n * 4};
    p.grad = DeviceBuffer{n * 4};
    p.m = DeviceBuffer{n * 4};
    p.v = DeviceBuffer{n * 4};
    std::vector<float> h(n, 0.f);
    if (init_std > 0.f) {
      std::normal_distribution<float> nd(0.f, init_std);
      for (size_t i = 0; i < n; ++i) h[i] = nd(rng);
    }
    CUDA_CHECK(cudaMemcpyAsync(p.master.p, h.data(), n * 4, cudaMemcpyHostToDevice, stream));
    k_f32_to_bf16<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(p.master.p),
                                                       static_cast<__nv_bfloat16*>(buf.p), n);
    p.grad.fill(0); p.m.fill(0); p.v.fill(0);
    params.push_back(std::move(p));
  };
  auto add_f32 = [&](const std::string& name, DeviceBuffer& buf, size_t n, float init_val,
                     bool is_priv, bool is_router) {
    buf = DeviceBuffer{n * 4};
    Param p;
    p.name = name; p.is_bf16 = false; p.is_private = is_priv; p.is_router = is_router;
    p.numel = n; p.f32_direct = &buf;
    p.grad = DeviceBuffer{n * 4};
    p.m = DeviceBuffer{n * 4};
    p.v = DeviceBuffer{n * 4};
    std::vector<float> h(n, init_val);
    CUDA_CHECK(cudaMemcpyAsync(buf.p, h.data(), n * 4, cudaMemcpyHostToDevice, stream));
    p.grad.fill(0); p.m.fill(0); p.v.fill(0);
    params.push_back(std::move(p));
  };

  add_bf16("strand_embed", W.strand_embed, size_t(DEEP_K) * DEEP_D, 0.f, true, false);
  add_f32("pass_gate", W.pass_gate, DEEP_K, 0.f, true, false);
  add_f32("router_bias", W.router_bias, size_t(DEEP_K) * DEEP_LAYERS * DEEP_EXPERTS, 0.f, true, true);
  add_bf16("router_A", W.router_A, size_t(DEEP_K) * DEEP_LAYERS * DEEP_ROUTER_RANK * DEEP_D,
           1.f / std::sqrt(float(DEEP_D)), true, true);
  add_bf16("router_B", W.router_B, size_t(DEEP_K) * DEEP_LAYERS * DEEP_EXPERTS * DEEP_ROUTER_RANK, 0.f, true, true);
  add_bf16("wo_A", W.wo_A, size_t(DEEP_K) * DEEP_LAYERS * DEEP_WO_RANK * DEEP_ATTN_DIM,
           1.f / std::sqrt(float(DEEP_ATTN_DIM)), true, false);
  add_bf16("wo_B", W.wo_B, size_t(DEEP_K) * DEEP_LAYERS * DEEP_D * DEEP_WO_RANK, 0.f, true, false);
  add_bf16("mlp_gate", W.mlp_gate, size_t(DEEP_K) * DEEP_LAYERS * DEEP_MLP_DIM * DEEP_D,
           1.f / std::sqrt(float(DEEP_D)), true, false);
  add_bf16("mlp_up", W.mlp_up, size_t(DEEP_K) * DEEP_LAYERS * DEEP_MLP_DIM * DEEP_D,
           1.f / std::sqrt(float(DEEP_D)), true, false);
  add_bf16("mlp_down", W.mlp_down, size_t(DEEP_K) * DEEP_LAYERS * DEEP_D * DEEP_MLP_DIM, 0.f, true, false);
  add_f32("link_norm", W.link_norm, size_t(DEEP_LINKS) * DEEP_K * DEEP_D, 1.f, false, false);
  add_bf16("link_q", W.link_q, size_t(DEEP_LINKS) * DEEP_LINK_DIM * DEEP_D, 1.f / std::sqrt(float(DEEP_D)), false, false);
  add_bf16("link_k", W.link_k, size_t(DEEP_LINKS) * DEEP_LINK_DIM * DEEP_D, 1.f / std::sqrt(float(DEEP_D)), false, false);
  add_bf16("link_v", W.link_v, size_t(DEEP_LINKS) * DEEP_LINK_DIM * DEEP_D, 1.f / std::sqrt(float(DEEP_D)), false, false);
  add_bf16("link_o", W.link_o, size_t(DEEP_LINKS) * DEEP_D * DEEP_LINK_DIM, 0.f, false, false);
  add_bf16("link_null_k", W.link_null_k, size_t(DEEP_LINKS) * DEEP_K * DEEP_LINK_DIM, 0.02f, false, false);
  add_bf16("link_null_v", W.link_null_v, size_t(DEEP_LINKS) * DEEP_K * DEEP_LINK_DIM, 0.f, false, false);
  add_bf16("merge_w1", W.merge_w1, size_t(DEEP_MERGE_DIM) * DEEP_K * DEEP_D,
           1.f / std::sqrt(float(DEEP_K * DEEP_D)), false, false);
  add_f32("merge_b1", W.merge_b1, DEEP_MERGE_DIM, 0.f, false, false);
  add_bf16("merge_w2", W.merge_w2, size_t(DEEP_K) * DEEP_MERGE_DIM, 0.f, false, false);
  add_f32("merge_b2", W.merge_b2, DEEP_K, 0.f, false, false);

  // Param index lookup
  std::map<std::string, int> pidx;
  size_t total_params = 0;
  for (int i = 0; i < int(params.size()); ++i) {
    pidx[params[i].name] = i;
    total_params += params[i].numel;
  }
  auto gptr = [&](const std::string& name) { return static_cast<float*>(params[pidx.at(name)].grad.p); };

  // 3. Allocate reusable GPU buffers for L18..L23 forward + analytical backward on max_T tokens!
  const int kpos_rows = (WINDOW + max_T + pk::kAttnKeyTile - 1) / pk::kAttnKeyTile * pk::kAttnKeyTile;
  const size_t TD = size_t(max_T) * DEEP_D;
  const size_t KTD = size_t(DEEP_K) * TD;

  DeviceBuffer d_b0_bf16{TD * 2}, d_b1_bf16{TD * 2}, d_b2_bf16{TD * 2}, d_e_bf16{TD * 2};
  DeviceBuffer d_B0{TD * 4}, d_B1{TD * 4}, d_B2{TD * 4}, d_E_in{TD * 4};
  DeviceBuffer d_targets{size_t(max_T) * 4};

  // Prefill kernel scratch (shared sequentially across strands/layers)
  DeviceBuffer d_xin{size_t(3) * TD * 2}, d_xm{TD * 2}, d_xf{TD * 2};
  DeviceBuffer d_proj{size_t(max_T) * PROJ_ROWS_FULL * 2};
  DeviceBuffer d_q{size_t(max_T) * HEADS * HEAD_DIM * 2};
  DeviceBuffer d_rel16{size_t(max_T) * HEADS * D_REL * 2};
  DeviceBuffer d_rel{size_t(max_T) * HEADS * REL_EXTENT * 2};
  DeviceBuffer d_krows{size_t(kpos_rows) * KV_DIM * 2}, d_vrows{size_t(kpos_rows) * KV_DIM * 2};
  DeviceBuffer d_kpos{size_t(kpos_rows) * 4};
  DeviceBuffer d_bounds{size_t(kpos_rows / pk::kAttnKeyTile) * sizeof(int4)};
  DeviceBuffer d_attn_out{size_t(max_T) * DEEP_ATTN_DIM * 2}, d_wo_out{TD * 2};
  DeviceBuffer d_y{TD * 4}, d_hid{TD * 4}, d_part23{TD * 4}, d_y2_23{TD * 4}, d_S4{TD * 4};
  DeviceBuffer d_counts{DEEP_EXPERTS * 4}, d_tiles_n{4};
  DeviceBuffer d_pair_tok{size_t(max_T) * DEEP_TOPK * 4}, d_pair_dst{size_t(max_T) * DEEP_TOPK * 4};
  DeviceBuffer d_tiles{size_t(pk::moe_tiles_capacity(max_T)) * sizeof(int4)};
  DeviceBuffer d_act_moe{size_t(max_T) * DEEP_TOPK * INTER * 2};
  DeviceBuffer d_moe_sum{TD * 2};
  DeviceBuffer d_wscratch{std::max(size_t(PROJ_ROWS_FULL) * DEEP_D, size_t(DEEP_D) * DEEP_ATTN_DIM) * 2};
  // Dummy zero rings & zero conv states (each training chunk starts at pos0 = 0!)
  DeviceBuffer d_k_ring_zero{size_t(WINDOW) * KV_DIM * 2};
  DeviceBuffer d_v_ring_zero{size_t(WINDOW) * KV_DIM * 2};
  DeviceBuffer d_ring_pos_neg1{size_t(WINDOW) * 8};
  DeviceBuffer d_conv_zero{size_t(3) * DEEP_D * 4};
  d_k_ring_zero.fill(0); d_v_ring_zero.fill(0);
  CUDA_CHECK(cudaMemsetAsync(d_ring_pos_neg1.p, 0xff, d_ring_pos_neg1.bytes, stream));
  d_conv_zero.fill(0);
  // L23 full-attention KV buffer (max_T rows)
  DeviceBuffer d_k23{size_t(max_T) * KV_DIM * 2}, d_v23{size_t(max_T) * KV_DIM * 2};

  // Saved per-strand activations for exact analytical backward (final pass — or pass 0 in Stage 1):
  // Keeping all K=4 × 5 layers saved for the active pass (~140 MB total for T=256!)
  DeviceBuffer d_E_k{KTD * 4}, d_E_lap{KTD * 4}, d_H_prev{KTD * 4}, d_H_raw{KTD * 4};
  DeviceBuffer d_part_k{KTD * 4}, d_y2_k{KTD * 4};
  DeviceBuffer d_H_merged{TD * 4}, d_E_merged{TD * 4};

  const size_t KL = size_t(DEEP_K) * DEEP_LAYERS;
  DeviceBuffer sv_attn_out{KL * size_t(max_T) * DEEP_ATTN_DIM * 2};  // BF16 [K, 5, T, 3072] ~31 MB
  DeviceBuffer sv_wo_tmp{KL * size_t(max_T) * DEEP_WO_RANK * 2};     // BF16 [K, 5, T, 32]
  DeviceBuffer sv_xm{KL * TD * 2};                                   // BF16 [K, 5, T, 2304] ~24 MB
  DeviceBuffer sv_r_tmp{KL * size_t(max_T) * DEEP_ROUTER_RANK * 2};  // BF16 [K, 5, T, 32]
  DeviceBuffer sv_r_z{KL * size_t(max_T) * DEEP_EXPERTS * 4};        // F32  [K, 5, T, 128]  ~2.6 MB
  DeviceBuffer sv_idx{KL * size_t(max_T) * DEEP_TOPK * 4};           // I32  [K, 5, T, 8]
  DeviceBuffer sv_wts{KL * size_t(max_T) * DEEP_TOPK * 4};           // F32  [K, 5, T, 8]
  DeviceBuffer sv_down{KL * size_t(max_T) * DEEP_TOPK * DEEP_D * 2}; // BF16 [K, 5, T, 8, 2304] ~188 MB!
  DeviceBuffer sv_mlp_g{KL * size_t(max_T) * DEEP_MLP_DIM * 2};      // BF16 [K, 5, T, 128]
  DeviceBuffer sv_mlp_u{KL * size_t(max_T) * DEEP_MLP_DIM * 2};      // BF16 [K, 5, T, 128]
  DeviceBuffer sv_mlp_a{KL * size_t(max_T) * DEEP_MLP_DIM * 2};      // BF16 [K, 5, T, 128]

  // Saved lateral StrandLink[0..1] activations
  DeviceBuffer sv_link_H[2] = {DeviceBuffer{KTD * 4}, DeviceBuffer{KTD * 4}};
  DeviceBuffer sv_link_norm[2] = {DeviceBuffer{KTD * 2}, DeviceBuffer{KTD * 2}};
  DeviceBuffer sv_link_q[2] = {DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2},
                               DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2}};
  DeviceBuffer sv_link_k[2] = {DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2},
                               DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2}};
  DeviceBuffer sv_link_v[2] = {DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2},
                               DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2}};
  DeviceBuffer sv_link_ctx[2] = {DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2},
                                 DeviceBuffer{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2}};
  DeviceBuffer sv_link_probs[2] = {DeviceBuffer{size_t(max_T) * DEEP_K * DEEP_LINK_HEADS * (DEEP_K + 1) * 4},
                                   DeviceBuffer{size_t(max_T) * DEEP_K * DEEP_LINK_HEADS * (DEEP_K + 1) * 4}};

  // Saved StrandMerge activations
  DeviceBuffer sv_m_concat{size_t(max_T) * DEEP_K * DEEP_D * 2};
  DeviceBuffer sv_m_h1_pre{size_t(max_T) * DEEP_MERGE_DIM * 4};
  DeviceBuffer sv_m_h1_pb{size_t(max_T) * DEEP_MERGE_DIM * 4};
  DeviceBuffer sv_m_h1_act{size_t(max_T) * DEEP_MERGE_DIM * 2};
  DeviceBuffer sv_m_logits{size_t(max_T) * DEEP_K * 4};
  DeviceBuffer sv_m_w{size_t(max_T) * DEEP_K * 4};

  // Logits & backward scratch
  DeviceBuffer d_logits_f32{size_t(max_T) * UNPADDED_VOCAB * 4};   // ~205 MB for T=256
  DeviceBuffer d_dlogits_bf16{size_t(max_T) * UNPADDED_VOCAB * 2}; // ~102 MB for T=256
  DeviceBuffer d_dxf{TD * 4}, d_dS4{TD * 4}, d_dE_merged{TD * 4};
  DeviceBuffer d_dH_k{KTD * 4}, d_dH_pass0{KTD * 4}, d_dE_k{KTD * 4};
  DeviceBuffer d_d_w{size_t(max_T) * DEEP_K * 4}, d_d_mlogits{size_t(max_T) * DEEP_K * 4};
  DeviceBuffer d_d_mlogits_bf16{size_t(max_T) * DEEP_K * 2};
  DeviceBuffer d_d_h1_act{size_t(max_T) * DEEP_MERGE_DIM * 4};
  DeviceBuffer d_d_h1_pre_bf16{size_t(max_T) * DEEP_MERGE_DIM * 2};
  DeviceBuffer d_d_ctx_bf16{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2};
  DeviceBuffer d_dQ{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 4};
  DeviceBuffer d_dK{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 4};
  DeviceBuffer d_dV{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 4};
  DeviceBuffer d_dQ_bf16{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2};
  DeviceBuffer d_dK_bf16{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2};
  DeviceBuffer d_dV_bf16{size_t(DEEP_K) * max_T * DEEP_LINK_DIM * 2};
  DeviceBuffer d_dlink_norm_bf16{KTD * 2};
  DeviceBuffer d_dH_bf16{TD * 2}, d_tmp_bf16{size_t(max_T) * DEEP_MLP_DIM * 2};
  DeviceBuffer d_dg_bf16{size_t(max_T) * DEEP_MLP_DIM * 2}, d_du_bf16{size_t(max_T) * DEEP_MLP_DIM * 2};
  DeviceBuffer d_dmoe_sum{TD * 4};
  DeviceBuffer d_dz_all{size_t(DEEP_K) * max_T * DEEP_EXPERTS * 4};
  DeviceBuffer d_dz_bf16{size_t(max_T) * DEEP_EXPERTS * 2};
  DeviceBuffer d_drtmp_bf16{size_t(max_T) * DEEP_ROUTER_RANK * 2};
  DeviceBuffer d_dwotmp_bf16{size_t(max_T) * DEEP_WO_RANK * 2};
  DeviceBuffer d_pbar{size_t(DEEP_K) * DEEP_EXPERTS * 4};
  DeviceBuffer d_H_base_ref{TD * 4};
  DeviceBuffer d_loss{4}, d_gnorm{4};
  DeviceBuffer d_link_delta{KTD * 4};
  DeviceBuffer d_wo_delta{TD * 4}, d_mlp_delta{TD * 4};

  // Block pointer table cache for dense::mix
  std::map<std::vector<const float*>, DeviceBuffer> mix_tables;
  auto mix_t = [&](const std::vector<const float*>& blocks, const float* base, const float* write,
                   const float* abl_r, const float* abl_w, float* partial_out, const float* queries,
                   const float* norm_w, __nv_bfloat16* out_bf16, int T) {
    const float* const* bptrs = nullptr;
    if (!blocks.empty()) {
      auto it = mix_tables.find(blocks);
      if (it == mix_tables.end()) {
        DeviceBuffer tb{blocks.size() * sizeof(void*)};
        tb.copy_from_host(blocks.data(), blocks.size() * sizeof(void*));
        it = mix_tables.emplace(blocks, std::move(tb)).first;
      }
      bptrs = static_cast<const float* const*>(it->second.p);
    }
    dense::MixParams p;
    p.blocks = bptrs;
    p.nblocks = int(blocks.size());
    p.base = base;
    p.write = write;
    p.abl_r = write ? abl_r : nullptr;
    p.abl_d = write && tail.abl.detect ? abl_r + size_t(NUM_VISITS) * DEEP_D : nullptr;
    p.abl_w = write ? abl_w : nullptr;
    p.partial_out = partial_out;
    p.queries = queries;
    p.Q = 1;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = nullptr;
    p.M = T;
    dense::mix(p, false, stream);
  };
  auto bf16_rows = [&](const Dense& d) -> const __nv_bfloat16* {
    if (!d.fp8()) return bf16p(d.w);
    dense::dequant_rows(d.w.data, f32p(d.scale), d.rows(), d.cols(),
                        static_cast<__nv_bfloat16*>(d_wscratch.p), stream);
    return static_cast<const __nv_bfloat16*>(d_wscratch.p);
  };

  const int base_v18 = 6 + tail.plan.num_passes * (LOOP_END - LOOP_START);
  const float* attn_dirs = f32p(tail.abl.attn_dirs);
  const float* attn_w = f32p(tail.abl.attn_w);
  const float* mlp_dirs = f32p(tail.abl.mlp_dirs);
  const float* mlp_w = f32p(tail.abl.mlp_w);

  // Control blocks for solo/cut/live/base modes
  DeviceBuffer ctrl_live_dev{sizeof(CrownControlDev)}, ctrl_cut_dev{sizeof(CrownControlDev)};
  DeviceBuffer ctrl_base_dev{sizeof(CrownControlDev)};
  DeviceBuffer ctrl_solo_dev[DEEP_K];
  {
    CrownControlDev c;
    c.enabled = 1; c.cut_links = 0; c.mix_auto = 1;
    CUDA_CHECK(cudaMemcpyAsync(ctrl_live_dev.p, &c, sizeof(c), cudaMemcpyHostToDevice, stream));
    c.cut_links = 1;
    CUDA_CHECK(cudaMemcpyAsync(ctrl_cut_dev.p, &c, sizeof(c), cudaMemcpyHostToDevice, stream));
    c.enabled = 0; c.cut_links = 1;
    CUDA_CHECK(cudaMemcpyAsync(ctrl_base_dev.p, &c, sizeof(c), cudaMemcpyHostToDevice, stream));
    for (int k = 0; k < DEEP_K; ++k) {
      CrownControlDev sc;
      sc.enabled = 1; sc.cut_links = 1; sc.mix_auto = 0;
      for (int j = 0; j < DEEP_K; ++j) sc.mix[j] = (j == k) ? 1.f : 0.f;
      ctrl_solo_dev[k] = DeviceBuffer{sizeof(sc)};
      CUDA_CHECK(cudaMemcpyAsync(ctrl_solo_dev[k].p, &sc, sizeof(sc), cudaMemcpyHostToDevice, stream));
    }
  }

  // Dedicated tiny L23 router idx/wts/down buffers so sv_idx/sv_wts/sv_down are NEVER clobbered!
  DeviceBuffer l23_rlogits{size_t(max_T) * DEEP_EXPERTS * 4};
  DeviceBuffer l23_idx{size_t(max_T) * DEEP_TOPK * 4};
  DeviceBuffer l23_wts{size_t(max_T) * DEEP_TOPK * 4};
  DeviceBuffer l23_down{size_t(max_T) * DEEP_TOPK * DEEP_D * 2};
  DeviceBuffer d_mask{size_t(max_T)};
  DeviceBuffer d_base_logits_f32;
  if (cfg.kl_w > 0.f) d_base_logits_f32 = DeviceBuffer{size_t(max_T) * UNPADDED_VOCAB * 4};
  int cur_masked_tokens = 1;

  // Helper: upload one chunk to GPU (with optional assistant-only CE mask!)
  auto upload_chunk = [&](const DeepCrownChunk& ck) -> int {
    int T = ck.T;
    size_t td = size_t(T) * DEEP_D;
    CUDA_CHECK(cudaMemcpyAsync(d_b0_bf16.p, ck.b0.data(), td * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b1_bf16.p, ck.b1.data(), td * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b2_bf16.p, ck.b2.data(), td * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_e_bf16.p, ck.e_in.data(), td * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_targets.p, ck.targets.data(), size_t(T) * 4, cudaMemcpyHostToDevice, stream));
    std::vector<uint8_t> m_vec(T, 1);
    if (int(ck.mask.size()) == T) m_vec = ck.mask;
    int mcnt = 0;
    for (uint8_t v : m_vec) mcnt += (v != 0);
    if (mcnt == 0) {
      std::fill(m_vec.begin(), m_vec.end(), uint8_t(1));
      mcnt = T;
    }
    cur_masked_tokens = mcnt;
    CUDA_CHECK(cudaMemcpyAsync(d_mask.p, m_vec.data(), size_t(T), cudaMemcpyHostToDevice, stream));
    k_bf16_to_f32<<<(td + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(d_b0_bf16.p), static_cast<float*>(d_B0.p), td);
    k_bf16_to_f32<<<(td + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(d_b1_bf16.p), static_cast<float*>(d_B1.p), td);
    k_bf16_to_f32<<<(td + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(d_b2_bf16.p), static_cast<float*>(d_B2.p), td);
    k_bf16_to_f32<<<(td + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(d_e_bf16.p), static_cast<float*>(d_E_in.p), td);
    return T;
  };

  auto run_l23_head = [&](int T, bool do_bwd, float* logits_dst_override = nullptr, bool use_kl = false) -> float {
    const size_t td = size_t(T) * DEEP_D;
    const Layer& l23 = tail.layers[5];
    const int v23 = base_v18 + 5;
    const int av23 = tail.plan.abl_visit[v23];
    const float* B0 = static_cast<const float*>(d_B0.p);
    const float* B1 = static_cast<const float*>(d_B1.p);
    const float* B2 = static_cast<const float*>(d_B2.p);
    const float* Em = static_cast<const float*>(d_E_merged.p);
    const float* Hm = static_cast<const float*>(d_H_merged.p);

    // L23 attention read (Q=3 full layer -> must use Q=3 in MixParams!)
    {
      std::vector<const float*> blks = {B0, B1, B2, Em};
      auto it = mix_tables.find(blks);
      if (it == mix_tables.end()) {
        DeviceBuffer tb{blks.size() * sizeof(void*)};
        tb.copy_from_host(blks.data(), blks.size() * sizeof(void*));
        it = mix_tables.emplace(blks, std::move(tb)).first;
      }
      dense::MixParams p;
      p.blocks = static_cast<const float* const*>(it->second.p);
      p.nblocks = 4;
      p.base = Hm;
      p.write = nullptr;
      p.queries = f32p(l23.attn_query);
      p.Q = 3;
      p.norm_w = f32p(l23.attn_norm_mix);
      p.out_bf16 = static_cast<__nv_bfloat16*>(d_xin.p);
      p.M = T;
      dense::mix(p, false, stream);
    }
    const int R = PROJ_ROWS_FULL;
    const __nv_bfloat16* wp = bf16_rows(l23.wproj);
    struct Part { int begin, end, input; };
    const Part parts[] = {{SEG_BEGIN[SEG_Q], SEG_BEGIN[SEG_K], 0},
                          {SEG_BEGIN[SEG_K], SEG_BEGIN[SEG_V], 1},
                          {SEG_BEGIN[SEG_V], SEG_BEGIN[SEG_K_DYN], 2},
                          {SEG_BEGIN[SEG_K_DYN], SEG_BEGIN[SEG_V_DYN], 1},
                          {SEG_BEGIN[SEG_V_DYN], SEG_BEGIN[NUM_SEGS], 2}};
    for (const Part& pt : parts) {
      pk_gemm.run(static_cast<const __nv_bfloat16*>(d_xin.p) + size_t(pt.input) * td, DEEP_D,
                  wp + size_t(pt.begin) * DEEP_D, DEEP_D,
                  static_cast<__nv_bfloat16*>(d_proj.p) + pt.begin, R, false, T, pt.end - pt.begin, DEEP_D, stream);
    }
    pk::AttnPrepParams ap;
    ap.proj = static_cast<const __nv_bfloat16*>(d_proj.p); ap.ld = R; ap.T = T; ap.pos0 = 0; ap.full = true;
    ap.q_scale = f32p(l23.q_scale); ap.r_scale = f32p(l23.r_scale);
    ap.k_w = f32p(l23.k_static); ap.v_w = f32p(l23.v_static);
    ap.conv_k = static_cast<const float*>(d_conv_zero.p); ap.conv_v = static_cast<const float*>(d_conv_zero.p);
    ap.q = static_cast<__nv_bfloat16*>(d_q.p); ap.rel = static_cast<__nv_bfloat16*>(d_rel16.p);
    ap.k_out = d_k23.p; ap.v_out = d_v23.p;
    pk::attn_prep(ap, stream);
    pk::rel_logits(static_cast<const __nv_bfloat16*>(d_rel16.p), f32p(l23.rel_proj), T,
                   static_cast<__nv_bfloat16*>(d_rel.p), stream);
    pk::AttnParams at;
    at.q = static_cast<const __nv_bfloat16*>(d_q.p); at.k = d_k23.p; at.v = d_v23.p;
    at.L = T; at.T = T; at.pos0 = 0; at.window = 0;
    at.rel = static_cast<const __nv_bfloat16*>(d_rel.p);
    at.proj = static_cast<const __nv_bfloat16*>(d_proj.p); at.ld = R;
    at.out = static_cast<__nv_bfloat16*>(d_attn_out.p);
    pk::attention(at, stream);

    const __nv_bfloat16* wo = bf16_rows(l23.wo);
    pk_gemm.run(static_cast<const __nv_bfloat16*>(d_attn_out.p), DEEP_ATTN_DIM, wo, DEEP_ATTN_DIM,
                d_wo_out.p, DEEP_D, false, T, DEEP_D, DEEP_ATTN_DIM, stream);
    pk::static_conv(static_cast<const __nv_bfloat16*>(d_wo_out.p), DEEP_D, T, DEEP_D,
                    f32p(l23.attn_conv), static_cast<const float*>(d_conv_zero.p), static_cast<float*>(d_y.p), stream);

    mix_t({B0, B1, B2, Em}, Hm, static_cast<const float*>(d_y.p),
          attn_dirs + size_t(av23) * DEEP_D, attn_w + 4 * size_t(av23),
          static_cast<float*>(d_part23.p), f32p(l23.mlp_query), f32p(l23.mlp_norm1),
          static_cast<__nv_bfloat16*>(d_xm.p), T);
    pk_gemm.run(static_cast<const __nv_bfloat16*>(d_xm.p), DEEP_D, bf16p(l23.router_bf16), DEEP_D,
                l23_rlogits.p, DEEP_EXPERTS, true, T, DEEP_EXPERTS, DEEP_D, stream);
    CUDA_CHECK(cudaMemsetAsync(d_counts.p, 0, DEEP_EXPERTS * sizeof(int), stream));
    k_deep_router_topk<<<T, 128, 0, stream>>>(
        static_cast<float*>(l23_rlogits.p), f32p(l23.router_bias), nullptr, nullptr,
        static_cast<int*>(l23_idx.p), static_cast<float*>(l23_wts.p),
        static_cast<int*>(d_counts.p), nullptr, T);
    const pk::MoeWork work{static_cast<int*>(d_counts.p), static_cast<int*>(d_tiles_n.p),
                           static_cast<int4*>(d_tiles.p), static_cast<int*>(d_pair_tok.p),
                           static_cast<int*>(d_pair_dst.p)};
    pk::moe_route(static_cast<const int*>(l23_idx.p), T, work, stream);
    const Experts& ex = l23.experts;
    const pk::MoeExperts me{static_cast<int>(ex.fmt), ex.w13.data, ex.w13_scale.data,
                            f32p(ex.w13_factor), ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
    pk::moe_gate_up(me, static_cast<const __nv_bfloat16*>(d_xm.p), T, work,
                    static_cast<__nv_bfloat16*>(d_act_moe.p), stream);
    pk::moe_down(me, static_cast<const __nv_bfloat16*>(d_act_moe.p), T, work,
                 static_cast<__nv_bfloat16*>(l23_down.p), stream);
    pk::moe_combine(static_cast<const __nv_bfloat16*>(l23_down.p), static_cast<const float*>(l23_wts.p), T,
                    static_cast<__nv_bfloat16*>(d_moe_sum.p), stream);
    pk::static_conv(static_cast<const __nv_bfloat16*>(d_moe_sum.p), DEEP_D, T, DEEP_D,
                    f32p(l23.mlp_conv), static_cast<const float*>(d_conv_zero.p), static_cast<float*>(d_y2_23.p), stream);

    // Final read: materialize S4 = part23 + ablate(y2_23) AND compute xf
    mix_t({B0, B1, B2, Em}, static_cast<const float*>(d_part23.p), static_cast<const float*>(d_y2_23.p),
          mlp_dirs + size_t(av23) * DEEP_D, mlp_w + 4 * size_t(av23),
          static_cast<float*>(d_S4.p), f32p(tail.final_query), f32p(tail.final_norm),
          static_cast<__nv_bfloat16*>(d_xf.p), T);

    // Unembed GEMM: raw_logits[T, V] = xf[T, D] @ unembed[V, D]^T
    float* ldst = logits_dst_override ? logits_dst_override : static_cast<float*>(d_logits_f32.p);
    gemm_bf16_to_f32(cublas, false, true, static_cast<const __nv_bfloat16*>(d_xf.p), unembed_bf16,
                     ldst, T, UNPADDED_VOCAB, DEEP_D);
    if (logits_dst_override) return 0.f;  // caller only wanted raw base logits for KL anchor!
    CUDA_CHECK(cudaMemsetAsync(d_loss.p, 0, 4, stream));
    k_deep_softcap_ce_bwd<<<T, 256, 0, stream>>>(
        ldst,
        (use_kl && cfg.kl_w > 0.f) ? static_cast<const float*>(d_base_logits_f32.p) : nullptr,
        static_cast<const int32_t*>(d_targets.p),
        static_cast<const uint8_t*>(d_mask.p),
        do_bwd ? static_cast<__nv_bfloat16*>(d_dlogits_bf16.p) : nullptr,
        static_cast<float*>(d_loss.p), T, UNPADDED_VOCAB,
        1.f / float(std::max(1, cur_masked_tokens)),
        use_kl ? cfg.kl_w : 0.f, 1.f / float(T));

    if (do_bwd) {
      // d_xf[T, D] = d_raw_logits[T, V] @ unembed[V, D]
      gemm_bf16_to_f32(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dlogits_bf16.p), unembed_bf16,
                       static_cast<float*>(d_dxf.p), T, DEEP_D, UNPADDED_VOCAB);
      // Exact final_read backward -> d_S4 (= dH_merged via L23 identity residual skip!) & dE_merged
      k_deep_final_read_bwd<<<T, 256, 0, stream>>>(
          B0, B1, B2, Em, static_cast<const float*>(d_S4.p),
          f32p(tail.final_query), f32p(tail.final_norm),
          static_cast<const float*>(d_dxf.p),
          static_cast<float*>(d_dS4.p), static_cast<float*>(d_dE_merged.p), T, DEEP_D);
    }
    float h_loss = 0.f;
    CUDA_CHECK(cudaMemcpyAsync(&h_loss, d_loss.p, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return h_loss;
  };

  // Helper: run L18..L22 forward for either ONE strand (solo_k >= 0) or ALL K=4 strands (solo_k < 0)
  // Saves per-layer activations for the final pass so backward is 100% exact!
  auto run_l18_l22_fwd = [&](int T, int solo_k, bool links_live, bool base_bypass, bool save_for_bwd) {
    const size_t td = size_t(T) * DEEP_D;
    const float* B0 = static_cast<const float*>(d_B0.p);
    const float* B1 = static_cast<const float*>(d_B1.p);
    const float* B2 = static_cast<const float*>(d_B2.p);
    const float* E_in = static_cast<const float*>(d_E_in.p);
    const CrownControlDev* ctrl = base_bypass
        ? static_cast<const CrownControlDev*>(ctrl_base_dev.p)
        : (solo_k >= 0 ? static_cast<const CrownControlDev*>(ctrl_solo_dev[solo_k].p)
                       : (links_live ? static_cast<const CrownControlDev*>(ctrl_live_dev.p)
                                     : static_cast<const CrownControlDev*>(ctrl_cut_dev.p)));

    const int k_beg = (solo_k >= 0) ? solo_k : 0;
    const int k_end = (solo_k >= 0) ? (solo_k + 1) : DEEP_K;
    const int np = base_bypass ? 1 : n_passes;

    for (int k = k_beg; k < k_end; ++k) {
      k_add_strand_embed<<<(td + 255) / 256, 256, 0, stream>>>(
          E_in, W.emb_k(k), static_cast<float*>(d_E_k.p) + size_t(k) * td, ctrl, T, DEEP_D);
    }

    const int R = PROJ_ROWS_SLIDING;
    for (int pass = 0; pass < np; ++pass) {
      const bool save_now = save_for_bwd && (pass == 0);
      for (int k = k_beg; k < k_end; ++k) {
        float* Ek = static_cast<float*>(d_E_k.p) + size_t(k) * td;
        float* El = static_cast<float*>(d_E_lap.p) + size_t(k) * td;
        if (pass == 0) {
          CUDA_CHECK(cudaMemcpyAsync(El, Ek, td * 4, cudaMemcpyDeviceToDevice, stream));
        } else {
          k_vec_add_f32<<<(td + 255) / 256, 256, 0, stream>>>(
              Ek, static_cast<const float*>(d_H_prev.p) + size_t(k) * td, El, td);
        }
      }

      for (int li = 0; li < DEEP_LAYERS; ++li) {
        const Layer& layer = tail.layers[li];
        const int v = base_v18 + li;
        const int av = tail.plan.abl_visit[v];
        const int pv = tail.plan.abl_visit[v - 1];
        const bool boundary = (li == 0);
        const float* r_prev = mlp_dirs + size_t(pv) * DEEP_D;
        const float* w_prev = mlp_w + 4 * size_t(pv);
        const float* r_attn = attn_dirs + size_t(av) * DEEP_D;
        const float* w_attn = attn_w + 4 * size_t(av);

        for (int k = k_beg; k < k_end; ++k) {
          const size_t kl = size_t(k) * DEEP_LAYERS + li;
          float* El = static_cast<float*>(d_E_lap.p) + size_t(k) * td;
          float* part_k = static_cast<float*>(d_part_k.p) + size_t(k) * td;
          float* y2_k = static_cast<float*>(d_y2_k.p) + size_t(k) * td;

          std::vector<const float*> blocks = boundary
              ? std::vector<const float*>{B0, B1, B2}
              : std::vector<const float*>{B0, B1, B2, El};
          mix_t(blocks, boundary ? El : part_k, boundary ? nullptr : y2_k,
                r_prev, w_prev, boundary ? nullptr : static_cast<float*>(d_hid.p),
                f32p(layer.attn_query), f32p(layer.attn_norm_mix), static_cast<__nv_bfloat16*>(d_xin.p), T);

          const __nv_bfloat16* wp = bf16_rows(layer.wproj);
          pk_gemm.run(static_cast<const __nv_bfloat16*>(d_xin.p), DEEP_D, wp, DEEP_D,
                      d_proj.p, R, false, T, R, DEEP_D, stream);

          pk::ring_gather(static_cast<const __nv_bfloat16*>(d_k_ring_zero.p),
                          static_cast<const __nv_bfloat16*>(d_v_ring_zero.p),
                          static_cast<const int64_t*>(d_ring_pos_neg1.p), 0, T,
                          static_cast<__nv_bfloat16*>(d_krows.p), static_cast<__nv_bfloat16*>(d_vrows.p),
                          static_cast<int*>(d_kpos.p), kpos_rows, stream);
          pk::AttnPrepParams ap;
          ap.proj = static_cast<const __nv_bfloat16*>(d_proj.p); ap.ld = R; ap.T = T; ap.pos0 = 0; ap.full = false;
          ap.q_scale = f32p(layer.q_scale); ap.r_scale = f32p(layer.r_scale);
          ap.k_w = f32p(layer.k_conv); ap.v_w = f32p(layer.v_conv);
          ap.conv_k = static_cast<const float*>(d_conv_zero.p); ap.conv_v = static_cast<const float*>(d_conv_zero.p);
          ap.q = static_cast<__nv_bfloat16*>(d_q.p); ap.rel = static_cast<__nv_bfloat16*>(d_rel16.p);
          ap.k_out = static_cast<__nv_bfloat16*>(d_krows.p) + size_t(WINDOW) * KV_DIM;
          ap.v_out = static_cast<__nv_bfloat16*>(d_vrows.p) + size_t(WINDOW) * KV_DIM;
          pk::attn_prep(ap, stream);
          pk::key_tile_bounds(static_cast<const int*>(d_kpos.p), WINDOW + T, static_cast<int4*>(d_bounds.p), stream);
          pk::rel_logits(static_cast<const __nv_bfloat16*>(d_rel16.p), f32p(layer.rel_proj), T,
                         static_cast<__nv_bfloat16*>(d_rel.p), stream);

          __nv_bfloat16* aout = save_now
              ? (static_cast<__nv_bfloat16*>(sv_attn_out.p) + kl * size_t(max_T) * DEEP_ATTN_DIM)
              : static_cast<__nv_bfloat16*>(d_attn_out.p);
          pk::AttnParams at;
          at.q = static_cast<const __nv_bfloat16*>(d_q.p);
          at.k = d_krows.p; at.v = d_vrows.p;
          at.kpos = static_cast<const int*>(d_kpos.p); at.bounds = static_cast<const int4*>(d_bounds.p);
          at.L = WINDOW + T; at.T = T; at.pos0 = 0; at.window = WINDOW;
          at.rel = static_cast<const __nv_bfloat16*>(d_rel.p);
          at.proj = static_cast<const __nv_bfloat16*>(d_proj.p); at.ld = R; at.out = aout;
          pk::attention(at, stream);

          const __nv_bfloat16* wo = bf16_rows(layer.wo);
          pk_gemm.run(aout, DEEP_ATTN_DIM, wo, DEEP_ATTN_DIM, d_wo_out.p, DEEP_D, false, T, DEEP_D, DEEP_ATTN_DIM, stream);
          pk::static_conv(static_cast<const __nv_bfloat16*>(d_wo_out.p), DEEP_D, T, DEEP_D,
                          f32p(layer.attn_conv), static_cast<const float*>(d_conv_zero.p),
                          static_cast<float*>(d_y.p), stream);

          // Per-strand wo rank-32 LoRA delta
          __nv_bfloat16* wo_tmp = static_cast<__nv_bfloat16*>(sv_wo_tmp.p) + kl * size_t(max_T) * DEEP_WO_RANK;
          if (!base_bypass) {
            gemm_bf16(cublas, false, true, aout, W.woA_kl(k, li), wo_tmp, T, DEEP_WO_RANK, DEEP_ATTN_DIM);
            gemm_bf16_to_f32(cublas, false, true, wo_tmp, W.woB_kl(k, li),
                             static_cast<float*>(d_wo_delta.p), T, DEEP_D, DEEP_WO_RANK);
            k_axpy_f32_gated<<<(td + 255) / 256, 256, 0, stream>>>(
                static_cast<float*>(d_y.p), static_cast<const float*>(d_wo_delta.p), ctrl, 1.f, td);
          }

          // MLP read
          __nv_bfloat16* xm_dst = save_now
              ? (static_cast<__nv_bfloat16*>(sv_xm.p) + kl * TD)
              : static_cast<__nv_bfloat16*>(d_xm.p);
          mix_t({B0, B1, B2, El}, boundary ? nullptr : static_cast<const float*>(d_hid.p),
                static_cast<const float*>(d_y.p), r_attn, w_attn, part_k,
                f32p(layer.mlp_query), f32p(layer.mlp_norm1), xm_dst, T);

          // Per-strand steered 128-expert router
          float* rz = static_cast<float*>(sv_r_z.p) + kl * size_t(max_T) * DEEP_EXPERTS;
          __nv_bfloat16* r_tmp = static_cast<__nv_bfloat16*>(sv_r_tmp.p) + kl * size_t(max_T) * DEEP_ROUTER_RANK;
          pk_gemm.run(xm_dst, DEEP_D, bf16p(layer.router_bf16), DEEP_D, rz, DEEP_EXPERTS, true, T, DEEP_EXPERTS, DEEP_D, stream);
          if (!base_bypass) {
            gemm_bf16(cublas, false, true, xm_dst, W.rA_kl(k, li), r_tmp, T, DEEP_ROUTER_RANK, DEEP_D);
            gemm_bf16_to_f32(cublas, false, true, r_tmp, W.rB_kl(k, li), rz, T, DEEP_EXPERTS, DEEP_ROUTER_RANK, 1.f, 1.f);
          }
          int* idx_kl = static_cast<int*>(sv_idx.p) + kl * size_t(max_T) * DEEP_TOPK;
          float* wts_kl = static_cast<float*>(sv_wts.p) + kl * size_t(max_T) * DEEP_TOPK;
          CUDA_CHECK(cudaMemsetAsync(d_counts.p, 0, DEEP_EXPERTS * sizeof(int), stream));
          k_deep_router_topk<<<T, 128, 0, stream>>>(
              rz, f32p(layer.router_bias), base_bypass ? nullptr : W.rbias_kl(k, li), ctrl,
              idx_kl, wts_kl, static_cast<int*>(d_counts.p), nullptr, T);

          // Frozen NVFP4 MoE
          const pk::MoeWork work{static_cast<int*>(d_counts.p), static_cast<int*>(d_tiles_n.p),
                                 static_cast<int4*>(d_tiles.p), static_cast<int*>(d_pair_tok.p),
                                 static_cast<int*>(d_pair_dst.p)};
          pk::moe_route(idx_kl, T, work, stream);
          const Experts& ex = layer.experts;
          const pk::MoeExperts me{static_cast<int>(ex.fmt), ex.w13.data, ex.w13_scale.data,
                                  f32p(ex.w13_factor), ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
          pk::moe_gate_up(me, xm_dst, T, work, static_cast<__nv_bfloat16*>(d_act_moe.p), stream);
          __nv_bfloat16* down_kl = static_cast<__nv_bfloat16*>(sv_down.p) + kl * size_t(max_T) * DEEP_TOPK * DEEP_D;
          pk::moe_down(me, static_cast<const __nv_bfloat16*>(d_act_moe.p), T, work, down_kl, stream);
          pk::moe_combine(down_kl, wts_kl, T, static_cast<__nv_bfloat16*>(d_moe_sum.p), stream);
          pk::static_conv(static_cast<const __nv_bfloat16*>(d_moe_sum.p), DEEP_D, T, DEEP_D,
                          f32p(layer.mlp_conv), static_cast<const float*>(d_conv_zero.p), y2_k, stream);

          // Per-strand private SwiGLU adapter (d=128)
          if (!base_bypass) {
            __nv_bfloat16* mg = static_cast<__nv_bfloat16*>(sv_mlp_g.p) + kl * size_t(max_T) * DEEP_MLP_DIM;
            __nv_bfloat16* mu = static_cast<__nv_bfloat16*>(sv_mlp_u.p) + kl * size_t(max_T) * DEEP_MLP_DIM;
            __nv_bfloat16* ma_p = static_cast<__nv_bfloat16*>(sv_mlp_a.p) + kl * size_t(max_T) * DEEP_MLP_DIM;
            gemm_bf16(cublas, false, true, xm_dst, W.mg_kl(k, li), mg, T, DEEP_MLP_DIM, DEEP_D);
            gemm_bf16(cublas, false, true, xm_dst, W.mu_kl(k, li), mu, T, DEEP_MLP_DIM, DEEP_D);
            size_t ma = size_t(T) * DEEP_MLP_DIM;
            k_deep_silu_mul_fwd<<<(ma + 255) / 256, 256, 0, stream>>>(mg, mu, ma_p, ma);
            gemm_bf16_to_f32(cublas, false, true, ma_p, W.md_kl(k, li),
                             static_cast<float*>(d_mlp_delta.p), T, DEEP_D, DEEP_MLP_DIM);
            k_axpy_f32_gated<<<(td + 255) / 256, 256, 0, stream>>>(
                y2_k, static_cast<const float*>(d_mlp_delta.p), ctrl, 1.f, td);
          }
        }

        // Lateral StrandLink after L19 (li == 1) and L22 (li == 4)
        if (li == 1 || li == 4) {
          const int lm = (li == 1) ? 0 : 1;
          const float* r_cur = mlp_dirs + size_t(av) * DEEP_D;
          const float* w_cur = mlp_w + 4 * size_t(av);
          for (int k = k_beg; k < k_end; ++k) {
            mix_t({}, static_cast<const float*>(d_part_k.p) + size_t(k) * td,
                  static_cast<const float*>(d_y2_k.p) + size_t(k) * td,
                  r_cur, w_cur, static_cast<float*>(d_H_raw.p) + size_t(k) * td,
                  nullptr, nullptr, nullptr, T);
          }
          if (solo_k < 0 && !base_bypass && links_live) {
            if (save_now) {
              CUDA_CHECK(cudaMemcpyAsync(sv_link_H[lm].p, d_H_raw.p, size_t(DEEP_K) * td * 4,
                                         cudaMemcpyDeviceToDevice, stream));
            }
            float* dst_add = (li == 1) ? static_cast<float*>(d_y2_k.p) : static_cast<float*>(d_H_raw.p);
            run_strand_link_fwd(cublas, W, lm, static_cast<const float*>(d_H_raw.p), dst_add, T,
                                static_cast<__nv_bfloat16*>(sv_link_norm[lm].p),
                                static_cast<__nv_bfloat16*>(sv_link_q[lm].p),
                                static_cast<__nv_bfloat16*>(sv_link_k[lm].p),
                                static_cast<__nv_bfloat16*>(sv_link_v[lm].p),
                                static_cast<__nv_bfloat16*>(sv_link_ctx[lm].p),
                                static_cast<float*>(d_link_delta.p),
                                save_now ? static_cast<float*>(sv_link_probs[lm].p) : nullptr,
                                ctrl, nullptr, stream);
          }
        }
      }

      if (pass == 0) {
        for (int k = k_beg; k < k_end; ++k) {
          CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(d_H_prev.p) + size_t(k) * td,
                                     static_cast<const float*>(d_H_raw.p) + size_t(k) * td,
                                     td * 4, cudaMemcpyDeviceToDevice, stream));
        }
      } else {
        const float inv_nm1 = 1.f / float(np - 1);
        for (int k = k_beg; k < k_end; ++k) {
          k_euler_pass_blend<<<(td + 255) / 256, 256, 0, stream>>>(
              static_cast<float*>(d_H_prev.p) + size_t(k) * td,
              static_cast<const float*>(d_H_raw.p) + size_t(k) * td,
              static_cast<const float*>(W.pass_gate.p), ctrl, k, inv_nm1, td);
        }
      }
    }

    // Fuse into d_H_merged, d_E_merged
    if (solo_k >= 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_H_merged.p, static_cast<const float*>(d_H_prev.p) + size_t(solo_k) * td,
                                 td * 4, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_E_merged.p, static_cast<const float*>(d_E_k.p) + size_t(solo_k) * td,
                                 td * 4, cudaMemcpyDeviceToDevice, stream));
    } else if (base_bypass) {
      CUDA_CHECK(cudaMemcpyAsync(d_H_merged.p, d_H_prev.p, td * 4, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_E_merged.p, d_E_in.p, td * 4, cudaMemcpyDeviceToDevice, stream));
    } else {
      run_strand_merge_fwd(cublas, W, static_cast<const float*>(d_H_prev.p),
                           static_cast<const float*>(d_E_k.p),
                           static_cast<float*>(d_H_merged.p), static_cast<float*>(d_E_merged.p), T,
                           static_cast<__nv_bfloat16*>(sv_m_concat.p),
                           static_cast<float*>(sv_m_h1_pre.p), static_cast<float*>(sv_m_h1_pb.p),
                           static_cast<__nv_bfloat16*>(sv_m_h1_act.p),
                           static_cast<float*>(sv_m_logits.p), static_cast<float*>(sv_m_w.p),
                           ctrl, nullptr, stream);
    }
  };

  // Helper: Backward through StrandLink[lm] -> accumulates gradients into link_* params AND propagates dH_k!
  auto bwd_strand_link = [&](int lm, int T) {
    const int KT = DEEP_K * T;
    const size_t ktd = size_t(KT) * DEEP_D;
    k_f32_to_bf16<<<(ktd + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(d_dH_k.p), static_cast<__nv_bfloat16*>(d_dlink_norm_bf16.p), ktd);
    // d_link_o[lm] += dH_k^T @ ctx
    gemm_bf16_to_f32(cublas, true, false,
                     static_cast<const __nv_bfloat16*>(d_dlink_norm_bf16.p),
                     static_cast<const __nv_bfloat16*>(sv_link_ctx[lm].p),
                     gptr("link_o") + size_t(lm) * DEEP_D * DEEP_LINK_DIM,
                     DEEP_D, DEEP_LINK_DIM, KT, 1.f, 1.f);
    // d_ctx = dH_k @ link_o
    gemm_bf16(cublas, false, false,
              static_cast<const __nv_bfloat16*>(d_dlink_norm_bf16.p), W.lo(lm),
              static_cast<__nv_bfloat16*>(d_d_ctx_bf16.p), KT, DEEP_LINK_DIM, DEEP_D);

    const size_t ktld = size_t(KT) * DEEP_LINK_DIM;
    CUDA_CHECK(cudaMemsetAsync(d_dQ.p, 0, ktld * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(d_dK.p, 0, ktld * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(d_dV.p, 0, ktld * 4, stream));
    k_deep_link_attn_bwd<<<T * DEEP_K * DEEP_LINK_HEADS, DEEP_LINK_HD, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(sv_link_q[lm].p),
        static_cast<const __nv_bfloat16*>(sv_link_k[lm].p),
        static_cast<const __nv_bfloat16*>(sv_link_v[lm].p),
        W.lnk(lm), W.lnv(lm),
        static_cast<const float*>(sv_link_probs[lm].p),
        static_cast<const __nv_bfloat16*>(d_d_ctx_bf16.p),
        static_cast<float*>(d_dQ.p), static_cast<float*>(d_dK.p), static_cast<float*>(d_dV.p),
        gptr("link_null_k") + size_t(lm) * DEEP_K * DEEP_LINK_DIM,
        gptr("link_null_v") + size_t(lm) * DEEP_K * DEEP_LINK_DIM,
        T, DEEP_K, DEEP_LINK_HEADS, DEEP_LINK_HD);

    k_f32_to_bf16<<<(ktld + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(d_dQ.p), static_cast<__nv_bfloat16*>(d_dQ_bf16.p), ktld);
    k_f32_to_bf16<<<(ktld + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(d_dK.p), static_cast<__nv_bfloat16*>(d_dK_bf16.p), ktld);
    k_f32_to_bf16<<<(ktld + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(d_dV.p), static_cast<__nv_bfloat16*>(d_dV_bf16.p), ktld);

    const auto* ln = static_cast<const __nv_bfloat16*>(sv_link_norm[lm].p);
    gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dQ_bf16.p), ln,
                     gptr("link_q") + size_t(lm) * DEEP_LINK_DIM * DEEP_D, DEEP_LINK_DIM, DEEP_D, KT, 1.f, 1.f);
    gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dK_bf16.p), ln,
                     gptr("link_k") + size_t(lm) * DEEP_LINK_DIM * DEEP_D, DEEP_LINK_DIM, DEEP_D, KT, 1.f, 1.f);
    gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dV_bf16.p), ln,
                     gptr("link_v") + size_t(lm) * DEEP_LINK_DIM * DEEP_D, DEEP_LINK_DIM, DEEP_D, KT, 1.f, 1.f);

    // d_norm = dQ @ link_q + dK @ link_k + dV @ link_v
    gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dQ_bf16.p), W.lq(lm),
              static_cast<__nv_bfloat16*>(d_dlink_norm_bf16.p), KT, DEEP_D, DEEP_LINK_DIM, 1.f, 0.f);
    gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dK_bf16.p), W.lk(lm),
              static_cast<__nv_bfloat16*>(d_dlink_norm_bf16.p), KT, DEEP_D, DEEP_LINK_DIM, 1.f, 1.f);
    gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dV_bf16.p), W.lv(lm),
              static_cast<__nv_bfloat16*>(d_dlink_norm_bf16.p), KT, DEEP_D, DEEP_LINK_DIM, 1.f, 1.f);
    // RMSNorm backward adds into d_dH_k!
    k_deep_rmsnorm_f32_bwd<<<KT, 256, 0, stream>>>(
        static_cast<const float*>(sv_link_H[lm].p), W.lnorm(lm),
        static_cast<const __nv_bfloat16*>(d_dlink_norm_bf16.p),
        static_cast<float*>(d_dH_k.p),
        gptr("link_norm") + size_t(lm) * DEEP_K * DEEP_D,
        T, DEEP_K, DEEP_D, EPS);
  };

  // Helper: Exact analytical backward through L18..L22 adapters + MoE routers!
  auto bwd_l18_l22 = [&](int T, int solo_k, int dom, bool stage2) {
    const size_t td = size_t(T) * DEEP_D;
    const int k_beg = (solo_k >= 0) ? solo_k : 0;
    const int k_end = (solo_k >= 0) ? (solo_k + 1) : DEEP_K;

    if (solo_k >= 0) {
      CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(d_dH_k.p) + size_t(solo_k) * td,
                                 d_dS4.p, td * 4, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(d_dE_k.p) + size_t(solo_k) * td,
                                 d_dE_merged.p, td * 4, cudaMemcpyDeviceToDevice, stream));
    } else {
      // Backward through StrandMerge
      k_deep_merge_fuse_bwd<<<T, 256, 0, stream>>>(
          static_cast<const float*>(d_H_prev.p), static_cast<const float*>(d_E_k.p),
          static_cast<const float*>(sv_m_w.p),
          static_cast<const float*>(d_dS4.p), static_cast<const float*>(d_dE_merged.p),
          static_cast<float*>(d_dH_k.p), static_cast<float*>(d_dE_k.p),
          static_cast<float*>(d_d_w.p), T, DEEP_K, DEEP_D);
      k_deep_merge_softmax_bwd<<<(T + 63) / 64, 64, 0, stream>>>(
          static_cast<const float*>(sv_m_w.p), static_cast<const float*>(d_d_w.p),
          dom, cfg.route_loss_w, 1.f / float(T),
          static_cast<float*>(d_d_mlogits.p), gptr("merge_b2"), T, DEEP_K);
      k_f32_to_bf16<<<(size_t(T) * DEEP_K + 255) / 256, 256, 0, stream>>>(
          static_cast<const float*>(d_d_mlogits.p), static_cast<__nv_bfloat16*>(d_d_mlogits_bf16.p), size_t(T) * DEEP_K);
      gemm_bf16_to_f32(cublas, true, false,
                       static_cast<const __nv_bfloat16*>(d_d_mlogits_bf16.p),
                       static_cast<const __nv_bfloat16*>(sv_m_h1_act.p),
                       gptr("merge_w2"), DEEP_K, DEEP_MERGE_DIM, T, 1.f, 1.f);
      gemm_bf16_to_f32(cublas, false, false,
                       static_cast<const __nv_bfloat16*>(d_d_mlogits_bf16.p),
                       static_cast<const __nv_bfloat16*>(W.merge_w2.p),
                       static_cast<float*>(d_d_h1_act.p), T, DEEP_MERGE_DIM, DEEP_K);
      size_t tm = size_t(T) * DEEP_MERGE_DIM;
      k_deep_silu_f32_bwd<<<(tm + 255) / 256, 256, 0, stream>>>(
          static_cast<const float*>(sv_m_h1_pb.p), static_cast<const float*>(d_d_h1_act.p),
          nullptr, static_cast<__nv_bfloat16*>(d_d_h1_pre_bf16.p), gptr("merge_b1"), T, DEEP_MERGE_DIM);
      gemm_bf16_to_f32(cublas, true, false,
                       static_cast<const __nv_bfloat16*>(d_d_h1_pre_bf16.p),
                       static_cast<const __nv_bfloat16*>(sv_m_concat.p),
                       gptr("merge_w1"), DEEP_MERGE_DIM, DEEP_K * DEEP_D, T, 1.f, 1.f);

      // Pairwise delta repulsion on H_prev vs base reference (or mean) in Stage 2
      if (cfg.rep_loss_w > 0.f) {
        k_deep_repulsion_grad<<<T, 256, 0, stream>>>(
            static_cast<const float*>(d_H_prev.p), static_cast<const float*>(d_H_merged.p),
            static_cast<float*>(d_dH_k.p), cfg.rep_loss_w, T, DEEP_K, DEEP_D);
      }
    }

    // If n_passes >= 2, compute exact gradient for pass_gate[k] from last Euler blend!
    if (n_passes >= 2 && !stage2) {
      // H_prev_after = H_prev_before + alpha_k * (H_raw - H_prev_before), alpha_k = tanh(gate_k)/(np-1)
      // Approximate H_prev_before ~ H_prev (valid near small gate_k): d(gate_k) = <dH_k, H_raw - H_prev> * (1 - th^2)/(np-1)
      std::vector<float> h_gate(DEEP_K);
      CUDA_CHECK(cudaMemcpyAsync(h_gate.data(), W.pass_gate.p, DEEP_K * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      float inv_nm1 = 1.f / float(n_passes - 1);
      for (int k = k_beg; k < k_end; ++k) {
        // Compute dot product <dH_k, H_raw - H_prev> on GPU via quick host-synced cublasSdot? Or direct kernel!
        float dot_raw = 0.f, dot_prev = 0.f;
        DC_CUBLAS(cublasSdot(cublas, int(td),
                             static_cast<const float*>(d_dH_k.p) + size_t(k) * td, 1,
                             static_cast<const float*>(d_H_raw.p) + size_t(k) * td, 1, &dot_raw));
        DC_CUBLAS(cublasSdot(cublas, int(td),
                             static_cast<const float*>(d_dH_k.p) + size_t(k) * td, 1,
                             static_cast<const float*>(d_H_prev.p) + size_t(k) * td, 1, &dot_prev));
        float th = std::tanh(h_gate[k]);
        float dg = (dot_raw - dot_prev) * (1.f - th * th) * inv_nm1;
        CUDA_CHECK(cudaMemcpyAsync(gptr("pass_gate") + k, &dg, 4, cudaMemcpyHostToDevice, stream));
      }
    }

    // Backward through StrandLink[1] (after L22) in Stage 2
    if (stage2) bwd_strand_link(1, T);

    // Backward through layers L22 -> L18!
    for (int li = DEEP_LAYERS - 1; li >= 0; --li) {
      const Layer& layer = tail.layers[li];

      // Zero router d_z_all for this layer [K, T, 128]
      CUDA_CHECK(cudaMemsetAsync(d_dz_all.p, 0, size_t(DEEP_K) * T * DEEP_EXPERTS * 4, stream));

      for (int k = k_beg; k < k_end; ++k) {
        const size_t kl = size_t(k) * DEEP_LAYERS + li;
        const float* dHk = static_cast<const float*>(d_dH_k.p) + size_t(k) * td;
        const __nv_bfloat16* xm_kl = static_cast<const __nv_bfloat16*>(sv_xm.p) + kl * TD;

        // 1. Exact analytical MoE router backward: dH_k -> exact static_conv adjoint -> <d_moe_sum, down[t, slot]> -> d_z!
        k_deep_static_conv_bwd<<<(td + 255) / 256, 256, 0, stream>>>(
            dHk, f32p(layer.mlp_conv), static_cast<float*>(d_dmoe_sum.p), T, DEEP_D);
        k_deep_router_bwd<<<T, 256, 0, stream>>>(
            static_cast<const float*>(d_dmoe_sum.p),
            static_cast<const __nv_bfloat16*>(sv_down.p) + kl * size_t(max_T) * DEEP_TOPK * DEEP_D,
            static_cast<const int*>(sv_idx.p) + kl * size_t(max_T) * DEEP_TOPK,
            static_cast<const float*>(sv_wts.p) + kl * size_t(max_T) * DEEP_TOPK,
            static_cast<const float*>(sv_r_z.p) + kl * size_t(max_T) * DEEP_EXPERTS,
            static_cast<float*>(d_dz_all.p) + size_t(k) * T * DEEP_EXPERTS,
            gptr("router_bias") + kl * DEEP_EXPERTS,
            T, DEEP_D);

        if (!stage2) {
          // Stage 1: also train private SwiGLU MLP adapter & wo rank-32 LoRA!
          k_f32_to_bf16<<<(td + 255) / 256, 256, 0, stream>>>(dHk, static_cast<__nv_bfloat16*>(d_dH_bf16.p), td);
          const __nv_bfloat16* ma_kl = static_cast<const __nv_bfloat16*>(sv_mlp_a.p) + kl * size_t(max_T) * DEEP_MLP_DIM;
          const __nv_bfloat16* mg_kl = static_cast<const __nv_bfloat16*>(sv_mlp_g.p) + kl * size_t(max_T) * DEEP_MLP_DIM;
          const __nv_bfloat16* mu_kl = static_cast<const __nv_bfloat16*>(sv_mlp_u.p) + kl * size_t(max_T) * DEEP_MLP_DIM;
          // d_mlp_down += dH^T @ act
          gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dH_bf16.p), ma_kl,
                           gptr("mlp_down") + kl * DEEP_D * DEEP_MLP_DIM, DEEP_D, DEEP_MLP_DIM, T, 1.f, 1.f);
          // d_act = dH @ mlp_down
          gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dH_bf16.p), W.md_kl(k, li),
                    static_cast<__nv_bfloat16*>(d_tmp_bf16.p), T, DEEP_MLP_DIM, DEEP_D);
          size_t ma = size_t(T) * DEEP_MLP_DIM;
          k_deep_silu_mul_bwd<<<(ma + 255) / 256, 256, 0, stream>>>(
              mg_kl, mu_kl, static_cast<const __nv_bfloat16*>(d_tmp_bf16.p),
              static_cast<__nv_bfloat16*>(d_dg_bf16.p), static_cast<__nv_bfloat16*>(d_du_bf16.p), ma);
          gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dg_bf16.p), xm_kl,
                           gptr("mlp_gate") + kl * DEEP_MLP_DIM * DEEP_D, DEEP_MLP_DIM, DEEP_D, T, 1.f, 1.f);
          gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_du_bf16.p), xm_kl,
                           gptr("mlp_up") + kl * DEEP_MLP_DIM * DEEP_D, DEEP_MLP_DIM, DEEP_D, T, 1.f, 1.f);

          // wo rank-32 LoRA backward
          const __nv_bfloat16* ao_kl = static_cast<const __nv_bfloat16*>(sv_attn_out.p) + kl * size_t(max_T) * DEEP_ATTN_DIM;
          const __nv_bfloat16* wot_kl = static_cast<const __nv_bfloat16*>(sv_wo_tmp.p) + kl * size_t(max_T) * DEEP_WO_RANK;
          gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dH_bf16.p), wot_kl,
                           gptr("wo_B") + kl * DEEP_D * DEEP_WO_RANK, DEEP_D, DEEP_WO_RANK, T, 1.f, 1.f);
          gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dH_bf16.p), W.woB_kl(k, li),
                    static_cast<__nv_bfloat16*>(d_dwotmp_bf16.p), T, DEEP_WO_RANK, DEEP_D);
          gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dwotmp_bf16.p), ao_kl,
                           gptr("wo_A") + kl * DEEP_WO_RANK * DEEP_ATTN_DIM, DEEP_WO_RANK, DEEP_ATTN_DIM, T, 1.f, 1.f);
        }
      }

      // 2. Stage 2: Add 128-Expert MoE Niche Repulsion across all 4 strands at this layer!
      if (stage2 && cfg.niche_loss_w > 0.f) {
        // Pack sv_r_z for this layer li across all K=4 strands into contiguous [K, T, 128]
        // Reuse l23_rlogits? No, allocate small contiguous z_layer buffer? Use d_H_base_ref (256*2304*4 = 2.3MB >> 4*256*128*4 = 0.5MB!)
        float* z_layer = static_cast<float*>(d_H_base_ref.p);
        for (int k = 0; k < DEEP_K; ++k) {
          const size_t kl = size_t(k) * DEEP_LAYERS + li;
          CUDA_CHECK(cudaMemcpyAsync(z_layer + size_t(k) * T * DEEP_EXPERTS,
                                     static_cast<const float*>(sv_r_z.p) + kl * size_t(max_T) * DEEP_EXPERTS,
                                     size_t(T) * DEEP_EXPERTS * 4, cudaMemcpyDeviceToDevice, stream));
        }
        k_deep_niche_mean<<<(DEEP_K * 128 + 127) / 128, 128, 0, stream>>>(
            z_layer, static_cast<float*>(d_pbar.p), DEEP_K, T);
        k_deep_niche_grad<<<(DEEP_K * 128 + 127) / 128, 128, 0, stream>>>(
            z_layer, static_cast<const float*>(d_pbar.p),
            static_cast<float*>(d_dz_all.p),
            gptr("router_bias") + size_t(li) * DEEP_EXPERTS,
            DEEP_LAYERS * DEEP_EXPERTS,
            cfg.niche_loss_w / float(DEEP_LAYERS * 6), DEEP_K, T);
      }

      // 3. Router LoRA A/B backward (both Stage 1 and Stage 2!)
      for (int k = k_beg; k < k_end; ++k) {
        const size_t kl = size_t(k) * DEEP_LAYERS + li;
        const __nv_bfloat16* xm_kl = static_cast<const __nv_bfloat16*>(sv_xm.p) + kl * TD;
        const __nv_bfloat16* rt_kl = static_cast<const __nv_bfloat16*>(sv_r_tmp.p) + kl * size_t(max_T) * DEEP_ROUTER_RANK;
        k_f32_to_bf16<<<(size_t(T) * DEEP_EXPERTS + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_dz_all.p) + size_t(k) * T * DEEP_EXPERTS,
            static_cast<__nv_bfloat16*>(d_dz_bf16.p), size_t(T) * DEEP_EXPERTS);
        gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dz_bf16.p), rt_kl,
                         gptr("router_B") + kl * DEEP_EXPERTS * DEEP_ROUTER_RANK,
                         DEEP_EXPERTS, DEEP_ROUTER_RANK, T, 1.f, 1.f);
        gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dz_bf16.p), W.rB_kl(k, li),
                  static_cast<__nv_bfloat16*>(d_drtmp_bf16.p), T, DEEP_ROUTER_RANK, DEEP_EXPERTS);
        gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_drtmp_bf16.p), xm_kl,
                         gptr("router_A") + kl * DEEP_ROUTER_RANK * DEEP_D,
                         DEEP_ROUTER_RANK, DEEP_D, T, 1.f, 1.f);
      }

      // Backward through StrandLink[0] (after L19, i.e., between li == 2 and li == 1!)
      if (stage2 && li == 2) bwd_strand_link(0, T);
    }

    // Strand embed gradient from dE_k
    if (!stage2) {
      // Sum dE_k[k, t, d] over t -> gptr("strand_embed")[k, d]
      // Use quick device reduction: 1 block per channel or simple vector sum via cublasSgemv with ones!
      static DeviceBuffer d_ones;
      if (d_ones.bytes < size_t(max_T) * 4) {
        std::vector<float> ones(max_T, 1.f);
        d_ones = DeviceBuffer{size_t(max_T) * 4};
        d_ones.copy_from_host(ones.data(), ones.size() * 4);
      }
      for (int k = k_beg; k < k_end; ++k) {
        float alpha = 1.f, beta = 1.f;
        // Row-major [T, D]^T @ [T] = col-major [D, T] @ [T] -> cublasSgemv(N, D, T, ...)
        DC_CUBLAS(cublasSgemv(cublas, CUBLAS_OP_N, DEEP_D, T, &alpha,
                              static_cast<const float*>(d_dE_k.p) + size_t(k) * td, DEEP_D,
                              static_cast<const float*>(d_ones.p), 1, &beta,
                              gptr("strand_embed") + size_t(k) * DEEP_D, 1));
      }
    }
  };

  // Optimizer helpers
  auto zero_grads = [&]() {
    for (auto& p : params) CUDA_CHECK(cudaMemsetAsync(p.grad.p, 0, p.grad.bytes, stream));
  };
  auto reset_moments = [&]() {
    for (auto& p : params) {
      CUDA_CHECK(cudaMemsetAsync(p.m.p, 0, p.m.bytes, stream));
      CUDA_CHECK(cudaMemsetAsync(p.v.p, 0, p.v.bytes, stream));
    }
  };
  auto adamw_step = [&](int step_num, float lr, bool stage2, bool skip_zero_grad) {
    CUDA_CHECK(cudaMemsetAsync(d_gnorm.p, 0, 4, stream));
    for (auto& p : params) {
      bool active = stage2 ? (!p.is_private || p.is_router) : p.is_private;
      if (!active) continue;
      int nb = int(std::min<size_t>((p.numel + 255) / 256, 512));
      k_grad_sq_norm<<<nb, 256, 0, stream>>>(static_cast<const float*>(p.grad.p), static_cast<float*>(d_gnorm.p), p.numel);
    }
    float gsq = 0.f;
    CUDA_CHECK(cudaMemcpyAsync(&gsq, d_gnorm.p, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float gnorm = std::sqrt(gsq);
    float gscale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;
    float b1 = 0.9f, b2 = 0.999f;
    float inv_bc1 = 1.f / (1.f - std::pow(b1, float(step_num)));
    float inv_bc2 = 1.f / (1.f - std::pow(b2, float(step_num)));
    for (auto& p : params) {
      bool active = stage2 ? (!p.is_private || p.is_router) : p.is_private;
      if (!active) continue;
      // Gentle 0.08x LR on routers in Stage 2 so balanced CE + Niche Repulsion sharpen niches without hurting solo PPL!
      float eff_lr = (stage2 && p.is_router) ? (lr * 0.08f)
                   : (!stage2 && p.name == "pass_gate") ? (lr * 10.0f)
                   : lr;
      float* wf = p.is_bf16 ? static_cast<float*>(p.master.p) : static_cast<float*>(p.f32_direct->p);
      __nv_bfloat16* wb = p.is_bf16 ? static_cast<__nv_bfloat16*>(p.bf16_buf->p) : nullptr;
      k_deep_adamw_step<<<(p.numel + 255) / 256, 256, 0, stream>>>(
          wf, wb, static_cast<const float*>(p.grad.p),
          static_cast<float*>(p.m.p), static_cast<float*>(p.v.p),
          p.numel, eff_lr, cfg.weight_decay, b1, b2, inv_bc1, inv_bc2, gscale, skip_zero_grad);
    }
  };

  // Host-RAM best-val snapshot helpers
  auto capture_snap = [&]() {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::vector<float>> snap(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
      snap[i].resize(params[i].numel);
      const void* src = params[i].is_bf16 ? params[i].master.p : params[i].f32_direct->p;
      CUDA_CHECK(cudaMemcpy(snap[i].data(), src, params[i].numel * 4, cudaMemcpyDeviceToHost));
    }
    return snap;
  };
  auto restore_snap = [&](const std::vector<std::vector<float>>& snap) {
    for (size_t i = 0; i < params.size(); ++i) {
      void* dst = params[i].is_bf16 ? params[i].master.p : params[i].f32_direct->p;
      CUDA_CHECK(cudaMemcpyAsync(dst, snap[i].data(), params[i].numel * 4, cudaMemcpyHostToDevice, stream));
      if (params[i].is_bf16) {
        k_f32_to_bf16<<<(params[i].numel + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(params[i].master.p),
            static_cast<__nv_bfloat16*>(params[i].bf16_buf->p), params[i].numel);
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  // Bucket chunk indices by domain
  std::array<std::vector<int>, DEEP_K> tr_dom, va_dom;
  for (int i = 0; i < int(train_chunks.size()); ++i) tr_dom[train_chunks[i].domain % DEEP_K].push_back(i);
  for (int i = 0; i < int(val_chunks.size()); ++i) va_dom[val_chunks[i].domain % DEEP_K].push_back(i);

  auto eval_domain_loss = [&](int dom, int solo_k, bool links_live, bool base_bypass, int max_eval_chunks = 20) -> double {
    const auto& idxs = va_dom[dom];
    int n_use = std::min(int(idxs.size()), max_eval_chunks);
    if (n_use == 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n_use; ++i) {
      int T = upload_chunk(val_chunks[idxs[i]]);
      run_l18_l22_fwd(T, solo_k, links_live, base_bypass, false);
      sum += double(run_l23_head(T, false));
    }
    return sum / double(n_use);
  };

  // Compute exact Step-0 Base Inkling PPL on validation set
  DeepCrownEvalMatrix ev{};
  {
    std::ostringstream ss;
    ss << "[deep-crown] Total trainable params: " << std::fixed << std::setprecision(2)
       << (double(total_params) / 1e6) << "M (" << (double(total_params) * 2.0 / 1e6)
       << " MB BF16), L18..L22 passes=" << n_passes << ". Computing Base Inkling val PPL...";
    log(ss.str());
  }
  for (int d = 0; d < DEEP_K; ++d) {
    ev.base_ppl[d] = std::exp(eval_domain_loss(d, -1, false, true, 40));
  }
  {
    std::ostringstream ss;
    ss << "[deep-crown] Base Inkling Val PPL:";
    for (int d = 0; d < DEEP_K; ++d) {
      ss << "  " << cfg.aliases[d] << "=" << std::fixed << std::setprecision(3) << ev.base_ppl[d];
    }
    log(ss.str());
  }

  // ── STAGE 1: SOLO INDIVIDUATION (LINKS CUT, ISOLATED PER STRAND!) ──────────
  log("[deep-crown] Stage 1: Solo Individuation across L18..L22 (Links CUT, exact 128-expert router + wo + SwiGLU backprop)...");
  const int val_every = std::max(50, cfg.stage1_steps_per_strand / 5);
  for (int k = 0; k < DEEP_K; ++k) {
    reset_moments();
    double best_loss = std::log(ev.base_ppl[k]);
    auto best_snap = capture_snap();
    const auto& idxs = tr_dom[k];
    if (idxs.empty()) continue;

    for (int step = 1; step <= cfg.stage1_steps_per_strand; ++step) {
      int ci = idxs[(step - 1) % idxs.size()];
      int T = upload_chunk(train_chunks[ci]);
      if (cfg.kl_w > 0.f) {
        run_l18_l22_fwd(T, -1, false, true, false);
        run_l23_head(T, false, static_cast<float*>(d_base_logits_f32.p), false);
      }
      zero_grads();
      run_l18_l22_fwd(T, k, false, false, true);
      float loss = run_l23_head(T, true, nullptr, cfg.kl_w > 0.f);
      bwd_l18_l22(T, k, k, false);

      // Warmup (10%) + Cosine LR schedule
      int warmup = std::max(10, cfg.stage1_steps_per_strand / 10);
      float lr = cfg.stage1_lr;
      if (step < warmup) {
        lr *= float(step) / float(warmup);
      } else {
        float prog = float(step - warmup) / float(std::max(1, cfg.stage1_steps_per_strand - warmup));
        lr *= 0.1f + 0.9f * 0.5f * (1.f + std::cos(3.14159265f * prog));
      }
      adamw_step(step, lr, false, /*skip_zero_grad=*/true);

      if (step % val_every == 0 || step == cfg.stage1_steps_per_strand) {
        double vloss = eval_domain_loss(k, k, false, false, 30);
        bool improved = vloss < best_loss;
        if (improved) {
          best_loss = vloss;
          best_snap = capture_snap();
        }
        std::ostringstream ss;
        ss << "  [Stage1 " << cfg.aliases[k] << "] step " << step << "/" << cfg.stage1_steps_per_strand
           << " tr_loss=" << std::fixed << std::setprecision(4) << loss
           << " val_ppl=" << std::setprecision(3) << std::exp(vloss)
           << " (best=" << std::exp(best_loss) << (improved ? " *" : "") << ")";
        log(ss.str());
      }
    }
    restore_snap(best_snap);
  }

  // ── STAGE 2: JOINT BRAIDED COLLABORATION (4-Domain Balanced Macro-Batch!) ──
  log("[deep-crown] Stage 2: Joint Braided Training (4-Domain Balanced Macro-Batch: StrandLink L19/L22 + StrandMerge + 128-Expert Niche Repulsion)...");
  reset_moments();
  double best_s2_loss = 1e9;
  auto best_s2_snap = capture_snap();
  const int val2_every = std::max(25, cfg.stage2_steps / 8);

  // Evaluate initial Stage-2 val loss before updating
  {
    double s = 0.0;
    for (int d = 0; d < DEEP_K; ++d) s += eval_domain_loss(d, -1, true, false, 16);
    best_s2_loss = s / double(DEEP_K);
    std::ostringstream ss;
    ss << "  [Stage2 init] mean_val_ppl=" << std::fixed << std::setprecision(3) << std::exp(best_s2_loss);
    log(ss.str());
  }

  for (int step = 1; step <= cfg.stage2_steps; ++step) {
    // Accumulate gradients across ALL 4 DOMAINS (1 chunk/domain = 1024 balanced tokens) per AdamW step!
    zero_grads();
    float loss_sum = 0.f;
    for (int dom = 0; dom < DEEP_K; ++dom) {
      const auto& idxs = tr_dom[dom];
      if (idxs.empty()) continue;
      int ci = idxs[(step - 1) % idxs.size()];
      int T = upload_chunk(train_chunks[ci]);
      if (cfg.kl_w > 0.f) {
        run_l18_l22_fwd(T, -1, false, true, false);
        run_l23_head(T, false, static_cast<float*>(d_base_logits_f32.p), false);
      }
      run_l18_l22_fwd(T, -1, true, false, true);
      loss_sum += run_l23_head(T, true, nullptr, cfg.kl_w > 0.f);
      bwd_l18_l22(T, -1, dom, true);
    }
    float loss = loss_sum / float(DEEP_K);

    int warmup = std::max(10, cfg.stage2_steps / 10);
    float lr = cfg.stage2_lr;
    if (step < warmup) {
      lr *= float(step) / float(warmup);
    } else {
      float prog = float(step - warmup) / float(std::max(1, cfg.stage2_steps - warmup));
      lr *= 0.1f + 0.9f * 0.5f * (1.f + std::cos(3.14159265f * prog));
    }
    adamw_step(step, lr, true, /*skip_zero_grad=*/false);

    if (step % val2_every == 0 || step == cfg.stage2_steps) {
      double s = 0.0;
      for (int d = 0; d < DEEP_K; ++d) s += eval_domain_loss(d, -1, true, false, 16);
      double mloss = s / double(DEEP_K);
      bool improved = mloss < best_s2_loss;
      if (improved) {
        best_s2_loss = mloss;
        best_s2_snap = capture_snap();
      }
      std::ostringstream ss;
      ss << "  [Stage2 Joint] step " << step << "/" << cfg.stage2_steps
         << " balanced_tr_loss=" << std::fixed << std::setprecision(4) << loss
         << " mean_val_ppl=" << std::setprecision(3) << std::exp(mloss)
         << " (best=" << std::exp(best_s2_loss) << (improved ? " *" : "") << ")";
      log(ss.str());
    }
  }
  restore_snap(best_s2_snap);

  // ── FULL 4x4 EVALUATION + 128-EXPERT NICHE DIVERGENCE MATRIX ───────────────
  log("[deep-crown] Computing full 4x4 Individuation, FrontShare, & 128-Expert MoE Niche Divergence Matrix...");
  for (int k = 0; k < DEEP_K; ++k) {
    for (int d = 0; d < DEEP_K; ++d) {
      ev.solo_ppl[k][d] = std::exp(eval_domain_loss(d, k, false, false, 30));
    }
  }
  for (int d = 0; d < DEEP_K; ++d) {
    ev.merged_cut_ppl[d] = std::exp(eval_domain_loss(d, -1, false, false, 30));
  }

  // Merged LIVE + FrontShare + 128-Expert Jaccard Overlap + Pairwise Hidden |cos|
  double sum_cos = 0.0;
  int cos_cnt = 0;
  std::array<std::array<double, DEEP_K>, DEEP_K> jac_sum{};
  int jac_cnt = 0;
  std::vector<float> h_mw(size_t(max_T) * DEEP_K);
  std::vector<float> h_Hprev(KTD);
  std::vector<float> h_Hbase(TD);
  std::vector<int> h_idx(KL * size_t(max_T) * DEEP_TOPK);

  for (int d = 0; d < DEEP_K; ++d) {
    const auto& idxs = va_dom[d];
    int n_use = std::min(int(idxs.size()), 30);
    double loss_sum = 0.0;
    std::array<double, DEEP_K> w_acc{};
    int w_toks = 0;

    for (int i = 0; i < n_use; ++i) {
      int T = upload_chunk(val_chunks[idxs[i]]);
      // Base reference H for pairwise |cos| on first 4 val chunks per domain
      bool measure_div = (i < 4);
      if (measure_div) {
        run_l18_l22_fwd(T, -1, false, true, false);
        CUDA_CHECK(cudaMemcpy(h_Hbase.data(), d_H_merged.p, size_t(T) * DEEP_D * 4, cudaMemcpyDeviceToHost));
      }
      run_l18_l22_fwd(T, -1, true, false, measure_div);
      loss_sum += double(run_l23_head(T, false));

      CUDA_CHECK(cudaMemcpy(h_mw.data(), sv_m_w.p, size_t(T) * DEEP_K * 4, cudaMemcpyDeviceToHost));
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < DEEP_K; ++k) w_acc[k] += double(h_mw[size_t(t) * DEEP_K + k]);
      }
      w_toks += T;

      if (measure_div) {
        CUDA_CHECK(cudaMemcpy(h_Hprev.data(), d_H_prev.p, size_t(DEEP_K) * T * DEEP_D * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_idx.data(), sv_idx.p, KL * size_t(max_T) * DEEP_TOPK * 4, cudaMemcpyDeviceToHost));
        // Pairwise |cos(H_i - H_base, H_j - H_base)| sampled every 8 tokens
        for (int t = 0; t < T; t += 8) {
          for (int a = 0; a < DEEP_K; ++a) {
            for (int b = a + 1; b < DEEP_K; ++b) {
              double dot = 0, na = 0, nb = 0;
              for (int c = 0; c < DEEP_D; ++c) {
                double da = double(h_Hprev[(size_t(a) * T + t) * DEEP_D + c]) - double(h_Hbase[size_t(t) * DEEP_D + c]);
                double db = double(h_Hprev[(size_t(b) * T + t) * DEEP_D + c]) - double(h_Hbase[size_t(t) * DEEP_D + c]);
                dot += da * db; na += da * da; nb += db * db;
              }
              if (na > 1e-12 && nb > 1e-12) {
                sum_cos += std::abs(dot / std::sqrt(na * nb));
                ++cos_cnt;
              }
            }
          }
          // Pairwise 128-expert top-8 Jaccard overlap across all 5 layers L18..L22
          for (int li = 0; li < DEEP_LAYERS; ++li) {
            for (int a = 0; a < DEEP_K; ++a) {
              const int* ea = h_idx.data() + ((size_t(a) * DEEP_LAYERS + li) * max_T + t) * DEEP_TOPK;
              for (int b = 0; b < DEEP_K; ++b) {
                const int* eb = h_idx.data() + ((size_t(b) * DEEP_LAYERS + li) * max_T + t) * DEEP_TOPK;
                int inter = 0;
                for (int u = 0; u < DEEP_TOPK; ++u) {
                  for (int v = 0; v < DEEP_TOPK; ++v) {
                    if (ea[u] == eb[v]) { ++inter; break; }
                  }
                }
                int uni = 2 * DEEP_TOPK - inter;
                jac_sum[a][b] += double(inter) / double(uni);
              }
            }
            ++jac_cnt;
          }
        }
      }
    }
    ev.merged_live_ppl[d] = (n_use > 0) ? std::exp(loss_sum / double(n_use)) : 0.0;
    for (int k = 0; k < DEEP_K; ++k) ev.front_share[d][k] = (w_toks > 0) ? (w_acc[k] / double(w_toks)) : 0.25;
  }

  ev.mean_pairwise_cos = (cos_cnt > 0) ? (sum_cos / double(cos_cnt)) : 0.0;
  double off_sum = 0.0;
  int off_cnt = 0;
  for (int a = 0; a < DEEP_K; ++a) {
    for (int b = 0; b < DEEP_K; ++b) {
      ev.expert_jaccard[a][b] = (jac_cnt > 0) ? (jac_sum[a][b] / double(jac_cnt)) : 1.0;
      if (a < b) {
        off_sum += ev.expert_jaccard[a][b];
        ++off_cnt;
      }
    }
  }
  ev.mean_expert_overlap = (off_cnt > 0) ? (off_sum / double(off_cnt)) : 1.0;

  std::vector<float> h_pg(DEEP_K);
  CUDA_CHECK(cudaMemcpy(h_pg.data(), W.pass_gate.p, DEEP_K * 4, cudaMemcpyDeviceToHost));
  for (int k = 0; k < DEEP_K; ++k) ev.pass_gates[k] = double(h_pg[k]);

  if (!cfg.output_path.empty()) {
    save_deep_safetensors(cfg.output_path, W, cfg.aliases, n_passes, stream);
    log("[deep-crown] Saved Deep-Split L18..L22 checkpoint -> " + cfg.output_path.string());
  }

  cublasDestroy(cublas);
  return ev;
}

}  // namespace ingine::model
