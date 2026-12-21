// Stranded Multi-Filament Euler Crown-Tori for Squidling (Inkling-2-Mini).
// Native C++/CUDA inference (CUDA-graph capturable) + full exact unrolled-BPTT two-stage trainer.

#include "model/crown_tori.h"
#include "model/deep_crown.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ingine::model {
namespace {

using Json = nlohmann::json;

#define CROWN_CUBLAS(call)                                                                  \
  do {                                                                                      \
    cublasStatus_t _st = (call);                                                            \
    if (_st != CUBLAS_STATUS_SUCCESS)                                                       \
      throw std::runtime_error("CrownTori cuBLAS error " + std::to_string(int(_st)));       \
  } while (0)

inline void gemm_bf16(cublasHandle_t h, bool transA, bool transB,
                      const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                      int M, int N, int K, float alpha = 1.f, float beta = 0.f) {
  // Row-major C[M, N] = alpha * op(A)[M, K] @ op(B)[K, N] + beta * C[M, N]
  cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  int lda = transA ? M : K;
  int ldb = transB ? K : N;
  CROWN_CUBLAS(cublasGemmEx(h, opB, opA, N, M, K, &alpha,
                            B, CUDA_R_16BF, ldb,
                            A, CUDA_R_16BF, lda,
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
  CROWN_CUBLAS(cublasGemmEx(h, opB, opA, N, M, K, &alpha,
                            B, CUDA_R_16BF, ldb,
                            A, CUDA_R_16BF, lda,
                            &beta, C, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ── CUDA Helper Kernels ──────────────────────────────────────────────────────

__device__ inline float warp_reduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ inline float block_reduce_sum256(float v, float* sm) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float out = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.f;
  if (wid == 0) out = warp_reduce_sum(out);
  if (threadIdx.x == 0) sm[0] = out;
  __syncthreads();
  return sm[0];
}

// Lift [M, D] -> h[K, M, D] (exact copy) and s[K, M, D] = x + strand_embed[k]
__global__ void k_crown_lift(const __nv_bfloat16* __restrict__ xf,
                             const __nv_bfloat16* __restrict__ strand_emb,
                             __nv_bfloat16* __restrict__ h_out,
                             __nv_bfloat16* __restrict__ s_out,
                             int M, int K, int D) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(K) * M * D;
  if (idx >= total) return;
  int d = int(idx % D);
  size_t r = idx / D;
  int m = int(r % M);
  int k = int(r / M);
  float x = __bfloat162float(xf[size_t(m) * D + d]);
  float e = __bfloat162float(strand_emb[size_t(k) * D + d]);
  h_out[idx] = __float2bfloat16(x);
  s_out[idx] = __float2bfloat16(x + e);
}

// Per-strand RMSNorm: out[k, m, d] = rmsnorm(in[k, m, d]) * rms_w[k, d]
__global__ void k_crown_rmsnorm(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                __nv_bfloat16* __restrict__ out,
                                int M, int K, int D, float eps) {
  int row = blockIdx.x;
  if (row >= K * M) return;
  int k = row / M;
  const __nv_bfloat16* xr = x + size_t(row) * D;
  const __nv_bfloat16* wr = w ? (w + size_t(k) * D) : nullptr;
  __nv_bfloat16* orow = out + size_t(row) * D;
  float sq = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  __shared__ float sm[8];
  float inv = rsqrtf(block_reduce_sum256(sq, sm) / float(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv;
    if (wr) v *= __bfloat162float(wr[d]);
    orow[d] = __float2bfloat16(v);
  }
}

__global__ void k_crown_rmsnorm_bwd(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ w,
                                    const __nv_bfloat16* __restrict__ dY,
                                    __nv_bfloat16* __restrict__ dX,
                                    float* __restrict__ dW,
                                    int M, int K, int D, float eps) {
  int row = blockIdx.x;
  if (row >= K * M) return;
  int k = row / M;
  const __nv_bfloat16* xr = x + size_t(row) * D;
  const __nv_bfloat16* wr = w ? (w + size_t(k) * D) : nullptr;
  const __nv_bfloat16* dyr = dY + size_t(row) * D;
  __nv_bfloat16* dxr = dX + size_t(row) * D;
  float* dwr = dW ? (dW + size_t(k) * D) : nullptr;

  float sq = 0.f, dot = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float xv = __bfloat162float(xr[d]);
    float dyv = __bfloat162float(dyr[d]);
    float wv = wr ? __bfloat162float(wr[d]) : 1.f;
    sq += xv * xv;
    dot += dyv * wv * xv;
  }
  __shared__ float sm[8];
  float inv = rsqrtf(block_reduce_sum256(sq, sm) / float(D) + eps);
  float mean_dot = block_reduce_sum256(dot, sm) / float(D);
  float inv3 = inv * inv * inv;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float xv = __bfloat162float(xr[d]);
    float dyv = __bfloat162float(dyr[d]);
    float wv = wr ? __bfloat162float(wr[d]) : 1.f;
    dxr[d] = __float2bfloat16(dyv * wv * inv - xv * mean_dot * inv3);
    if (dwr) atomicAdd(&dwr[d], dyv * xv * inv);
  }
}

__global__ void k_silu_mul_fwd(const __nv_bfloat16* __restrict__ g,
                               const __nv_bfloat16* __restrict__ u,
                               __nv_bfloat16* __restrict__ out, size_t N) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float gv = __bfloat162float(g[i]);
  float uv = __bfloat162float(u[i]);
  float sg = 1.f / (1.f + expf(-gv));
  out[i] = __float2bfloat16(gv * sg * uv);
}

__global__ void k_silu_mul_bwd(const __nv_bfloat16* __restrict__ g,
                               const __nv_bfloat16* __restrict__ u,
                               const __nv_bfloat16* __restrict__ dOut,
                               __nv_bfloat16* __restrict__ dG,
                               __nv_bfloat16* __restrict__ dU, size_t N) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float gv = __bfloat162float(g[i]);
  float uv = __bfloat162float(u[i]);
  float dy = __bfloat162float(dOut[i]);
  float sg = 1.f / (1.f + expf(-gv));
  float silu = gv * sg;
  float dsilu = sg * (1.f + gv * (1.f - sg));
  dU[i] = __float2bfloat16(dy * silu);
  dG[i] = __float2bfloat16(dy * uv * dsilu);
}

// Lateral StrandLink attention across K=4 strands for each token m and head h:
// Q, K, V are [K, M, H_l * Dh_l]; null_k is [H_l, Dh_l]; out is [K, M, H_l * Dh_l].
// Records optional mass_out[K, M, H_l, K+1] or averaged telemetry->link_mass[K, K+1].
__global__ void k_crown_link_attend(const __nv_bfloat16* __restrict__ Q,
                                    const __nv_bfloat16* __restrict__ Kbuf,
                                    const __nv_bfloat16* __restrict__ Vbuf,
                                    const __nv_bfloat16* __restrict__ null_k,
                                    const CrownControlDev* __restrict__ ctrl,
                                    __nv_bfloat16* __restrict__ out,
                                    float* __restrict__ attn_probs,  // optional [M, H_l, K, K+1] for backward
                                    CrownTelemetryDev* __restrict__ telem,
                                    int M, int K, int Hl, int Dh, bool force_cut) {
  // 1 block per (m, h, reader_k), blockDim.x = Dh (128)
  int idx_b = blockIdx.x;
  int reader = idx_b % K;
  int tmp = idx_b / K;
  int h = tmp % Hl;
  int m = tmp / Hl;
  if (m >= M) return;
  int d = threadIdx.x;
  if (d >= Dh) return;

  bool cut = force_cut || (ctrl && ctrl->cut_links);
  size_t q_off = (size_t(reader) * M + m) * (Hl * Dh) + size_t(h) * Dh + d;
  if (cut) {
    out[q_off] = __float2bfloat16(0.f);
    if (d == 0 && attn_probs) {
      size_t pbase = ((size_t(m) * Hl + h) * K + reader) * (K + 1);
      for (int j = 0; j < K; ++j) attn_probs[pbase + j] = 0.f;
      attn_probs[pbase + K] = 1.f;
    }
    return;
  }

  float scale = rsqrtf(float(Dh));
  float qv = __bfloat162float(Q[q_off]) * scale;
  __shared__ float sm[4];
  __shared__ float scores[CROWN_K + 1];

  auto red128 = [&](float v) {
    int lane = d & 31, wid = d >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float o = (d < 4) ? sm[d] : 0.f;
    if (wid == 0) o = warp_reduce_sum(o);
    if (d == 0) sm[0] = o;
    __syncthreads();
    return sm[0];
  };

  // Dot product with each source strand j and null slot
  for (int j = 0; j < K; ++j) {
    bool allowed = (j != reader) && (!ctrl || ctrl->hear[reader * K + j] > 0.f);
    float sc = -1e9f;
    if (allowed) {
      size_t k_off = (size_t(j) * M + m) * (Hl * Dh) + size_t(h) * Dh + d;
      sc = red128(qv * __bfloat162float(Kbuf[k_off]));
    }
    if (d == 0) scores[j] = sc;
  }
  {
    float nk = __bfloat162float(null_k[size_t(h) * Dh + d]);
    float sc = red128(qv * nk);
    if (d == 0) scores[K] = sc;
  }
  __syncthreads();

  if (d == 0) {
    float mx = scores[K];
    for (int j = 0; j < K; ++j) mx = fmaxf(mx, scores[j]);
    float s = 0.f;
    for (int j = 0; j <= K; ++j) {
      scores[j] = (scores[j] > -1e8f) ? expf(scores[j] - mx) : 0.f;
      s += scores[j];
    }
    float inv = (s > 0.f) ? (1.f / s) : 0.f;
    for (int j = 0; j <= K; ++j) scores[j] *= inv;
    if (attn_probs) {
      size_t pbase = ((size_t(m) * Hl + h) * K + reader) * (K + 1);
      for (int j = 0; j <= K; ++j) attn_probs[pbase + j] = scores[j];
    }
    if (telem && m == M - 1) {
      for (int j = 0; j <= K; ++j) {
        if (h == 0) telem->link_mass[reader * (K + 1) + j] = scores[j] / float(Hl);
        else atomicAdd(&telem->link_mass[reader * (K + 1) + j], scores[j] / float(Hl));
      }
    }
  }
  __syncthreads();

  float acc = 0.f;
  for (int j = 0; j < K; ++j) {
    if (ctrl && ctrl->value_off[j]) continue;
    size_t v_off = (size_t(j) * M + m) * (Hl * Dh) + size_t(h) * Dh + d;
    acc += scores[j] * __bfloat162float(Vbuf[v_off]);
  }
  out[q_off] = __float2bfloat16(acc);
}

// Exact backward of lateral StrandLink attention
__global__ void k_crown_link_attend_bwd(const __nv_bfloat16* __restrict__ Q,
                                        const __nv_bfloat16* __restrict__ Kbuf,
                                        const __nv_bfloat16* __restrict__ Vbuf,
                                        const __nv_bfloat16* __restrict__ null_k,
                                        const float* __restrict__ attn_probs,
                                        const __nv_bfloat16* __restrict__ dOut,
                                        float* __restrict__ dQ_f32,
                                        float* __restrict__ dK_f32,
                                        float* __restrict__ dV_f32,
                                        float* __restrict__ dNullK_f32,
                                        int M, int K, int Hl, int Dh) {
  int idx_b = blockIdx.x;
  int reader = idx_b % K;
  int tmp = idx_b / K;
  int h = tmp % Hl;
  int m = tmp / Hl;
  if (m >= M) return;
  int d = threadIdx.x;
  if (d >= Dh) return;

  float scale = rsqrtf(float(Dh));
  size_t q_off = (size_t(reader) * M + m) * (Hl * Dh) + size_t(h) * Dh + d;
  float dy = __bfloat162float(dOut[q_off]);
  float qv = __bfloat162float(Q[q_off]);
  size_t pbase = ((size_t(m) * Hl + h) * K + reader) * (K + 1);

  __shared__ float sm[4];
  __shared__ float dP[CROWN_K + 1];
  __shared__ float dS[CROWN_K + 1];

  auto red128 = [&](float v) {
    int lane = d & 31, wid = d >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float o = (d < 4) ? sm[d] : 0.f;
    if (wid == 0) o = warp_reduce_sum(o);
    if (d == 0) sm[0] = o;
    __syncthreads();
    return sm[0];
  };

  for (int j = 0; j < K; ++j) {
    float p = attn_probs[pbase + j];
    size_t j_off = (size_t(j) * M + m) * (Hl * Dh) + size_t(h) * Dh + d;
    if (p > 0.f) atomicAdd(&dV_f32[j_off], p * dy);
    float dp = red128(dy * __bfloat162float(Vbuf[j_off]));
    if (d == 0) dP[j] = dp;
  }
  if (d == 0) {
    dP[K] = 0.f;
    float dot = 0.f;
    for (int j = 0; j <= K; ++j) dot += attn_probs[pbase + j] * dP[j];
    for (int j = 0; j <= K; ++j) dS[j] = attn_probs[pbase + j] * (dP[j] - dot) * scale;
  }
  __syncthreads();

  float dq = dS[K] * __bfloat162float(null_k[size_t(h) * Dh + d]);
  atomicAdd(&dNullK_f32[size_t(h) * Dh + d], dS[K] * qv);
  for (int j = 0; j < K; ++j) {
    if (j == reader) continue;
    size_t j_off = (size_t(j) * M + m) * (Hl * Dh) + size_t(h) * Dh + d;
    dq += dS[j] * __bfloat162float(Kbuf[j_off]);
    atomicAdd(&dK_f32[j_off], dS[j] * qv);
  }
  atomicAdd(&dQ_f32[q_off], dq);
}

// Euler step update + RMS-scale-matched re-entry for next lap:
//   delta_tot = delta_ffn + (cut ? 0 : tanh(link_alpha) * delta_link)
//   h_next = h_cur + (dt * (1 + tanh(pass_gate[k]))) * delta_tot
//   s_next = rms_match(h_next, xf) + strand_embed[k]
__global__ void k_crown_euler_step(const __nv_bfloat16* __restrict__ xf,
                                   const __nv_bfloat16* __restrict__ h_in,
                                   const __nv_bfloat16* __restrict__ d_ffn,
                                   const __nv_bfloat16* __restrict__ d_link,
                                   const __nv_bfloat16* __restrict__ strand_emb,
                                   const float* __restrict__ pass_gate,
                                   const float* __restrict__ link_alpha,
                                   const CrownControlDev* __restrict__ ctrl,
                                   __nv_bfloat16* __restrict__ h_out,
                                   __nv_bfloat16* __restrict__ s_out,
                                   int M, int K, int D, float dt, float eps, bool force_cut) {
  int row = blockIdx.x;
  if (row >= K * M) return;
  int k = row / M;
  int m = row % M;
  float gk = dt * (1.f + tanhf(pass_gate[k]));
  bool cut = force_cut || (ctrl && ctrl->cut_links) || !d_link;
  float la = cut ? 0.f : tanhf(link_alpha[0]);

  const __nv_bfloat16* xfr = xf + size_t(m) * D;
  const __nv_bfloat16* hr = h_in + size_t(row) * D;
  const __nv_bfloat16* fr = d_ffn + size_t(row) * D;
  const __nv_bfloat16* lr = d_link ? (d_link + size_t(row) * D) : nullptr;
  const __nv_bfloat16* er = strand_emb + size_t(k) * D;
  __nv_bfloat16* hout = h_out + size_t(row) * D;
  __nv_bfloat16* sout = s_out ? (s_out + size_t(row) * D) : nullptr;

  float sq_h = 0.f, sq_ref = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float dv = __bfloat162float(fr[d]) + (lr ? (la * __bfloat162float(lr[d])) : 0.f);
    float hn = __bfloat162float(hr[d]) + gk * dv;
    hout[d] = __float2bfloat16(hn);
    sq_h += hn * hn;
    float rv = __bfloat162float(xfr[d]);
    sq_ref += rv * rv;
  }
  if (!sout) return;
  __shared__ float sm[8];
  float rms_h = sqrtf(block_reduce_sum256(sq_h, sm) / float(D) + eps);
  float rms_r = sqrtf(block_reduce_sum256(sq_ref, sm) / float(D) + eps);
  float sc = rms_r / rms_h;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float hn = __bfloat162float(hout[d]);
    sout[d] = __float2bfloat16(hn * sc + __bfloat162float(er[d]));
  }
}

// Backward of Euler step (accumulates dH_prev, dFFN, dLink, dPassGate, dLinkAlpha, dStrandEmb)
__global__ void k_crown_euler_step_bwd(const __nv_bfloat16* __restrict__ xf,
                                       const __nv_bfloat16* __restrict__ h_out,
                                       const __nv_bfloat16* __restrict__ d_ffn,
                                       const __nv_bfloat16* __restrict__ d_link,
                                       const float* __restrict__ pass_gate,
                                       const float* __restrict__ link_alpha,
                                       const __nv_bfloat16* __restrict__ dH_out,
                                       const __nv_bfloat16* __restrict__ dS_out,
                                       __nv_bfloat16* __restrict__ dH_in,
                                       __nv_bfloat16* __restrict__ dFFN_out,
                                       __nv_bfloat16* __restrict__ dLink_out,
                                       float* __restrict__ dPassGate,
                                       float* __restrict__ dLinkAlpha,
                                       float* __restrict__ dStrandEmb,
                                       int M, int K, int D, float dt, float eps, bool cut) {
  int row = blockIdx.x;
  if (row >= K * M) return;
  int k = row / M;
  int m = row % M;
  float tg = tanhf(pass_gate[k]);
  float gk = dt * (1.f + tg);
  float dgk = dt * (1.f - tg * tg);
  float la = cut ? 0.f : tanhf(link_alpha[0]);
  float dla = cut ? 0.f : (1.f - la * la);

  const __nv_bfloat16* xfr = xf + size_t(m) * D;
  const __nv_bfloat16* hor = h_out + size_t(row) * D;
  const __nv_bfloat16* fr = d_ffn + size_t(row) * D;
  const __nv_bfloat16* lr = d_link ? (d_link + size_t(row) * D) : nullptr;
  const __nv_bfloat16* dhor = dH_out + size_t(row) * D;
  const __nv_bfloat16* dsor = dS_out ? (dS_out + size_t(row) * D) : nullptr;

  __shared__ float sm[8];
  float sc = 1.f, mean_dot = 0.f, inv_sq_h = 0.f;
  if (dsor) {
    float sq_h = 0.f, sq_r = 0.f, dot = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float hv = __bfloat162float(hor[d]);
      float rv = __bfloat162float(xfr[d]);
      float dsv = __bfloat162float(dsor[d]);
      sq_h += hv * hv;
      sq_r += rv * rv;
      dot += dsv * hv;
      if (dStrandEmb) atomicAdd(&dStrandEmb[size_t(k) * D + d], dsv);
    }
    float ms_h = block_reduce_sum256(sq_h, sm) / float(D) + eps;
    float ms_r = block_reduce_sum256(sq_r, sm) / float(D) + eps;
    sc = sqrtf(ms_r / ms_h);
    mean_dot = block_reduce_sum256(dot, sm) / float(D);
    inv_sq_h = 1.f / ms_h;
  }

  float g_dot = 0.f, l_dot = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float dh = __bfloat162float(dhor[d]);
    if (dsor) {
      float hv = __bfloat162float(hor[d]);
      float dsv = __bfloat162float(dsor[d]);
      dh += sc * (dsv - hv * mean_dot * inv_sq_h);
    }
    dH_in[size_t(row) * D + d] = __float2bfloat16(dh);
    float fv = __bfloat162float(fr[d]);
    float lv = lr ? __bfloat162float(lr[d]) : 0.f;
    float dv = fv + la * lv;
    dFFN_out[size_t(row) * D + d] = __float2bfloat16(dh * gk);
    if (dLink_out) dLink_out[size_t(row) * D + d] = __float2bfloat16(dh * gk * la);
    g_dot += dh * dv;
    l_dot += dh * gk * lv;
  }
  float g_sum = block_reduce_sum256(g_dot, sm);
  float l_sum = block_reduce_sum256(l_dot, sm);
  if (threadIdx.x == 0) {
    if (dPassGate) atomicAdd(&dPassGate[k], g_sum * dgk);
    if (dLinkAlpha && !cut) atomicAdd(&dLinkAlpha[0], l_sum * dla);
  }
}

// Pack [K, M, D] -> RMSNorm'd [M, K*D] for StrandMerge MLP
__global__ void k_merge_pack_norm(const __nv_bfloat16* __restrict__ h,
                                  __nv_bfloat16* __restrict__ z_out,
                                  int M, int K, int D, float eps) {
  int m = blockIdx.x;
  if (m >= M) return;
  int KD = K * D;
  float sq = 0.f;
  for (int idx = threadIdx.x; idx < KD; idx += blockDim.x) {
    int k = idx / D, d = idx % D;
    float v = __bfloat162float(h[(size_t(k) * M + m) * D + d]);
    sq += v * v;
  }
  __shared__ float sm[8];
  float inv = rsqrtf(block_reduce_sum256(sq, sm) / float(KD) + eps);
  __nv_bfloat16* zr = z_out + size_t(m) * KD;
  for (int idx = threadIdx.x; idx < KD; idx += blockDim.x) {
    int k = idx / D, d = idx % D;
    float v = __bfloat162float(h[(size_t(k) * M + m) * D + d]);
    zr[idx] = __float2bfloat16(v * inv);
  }
}

__global__ void k_add_bias_silu(const __nv_bfloat16* __restrict__ in,
                                const float* __restrict__ bias,
                                __nv_bfloat16* __restrict__ pre_out,
                                __nv_bfloat16* __restrict__ act_out,
                                int M, int Dim) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(M) * Dim) return;
  int c = int(idx % Dim);
  float v = __bfloat162float(in[idx]) + bias[c];
  if (pre_out) pre_out[idx] = __float2bfloat16(v);
  act_out[idx] = __float2bfloat16(v / (1.f + expf(-v)));
}

__global__ void k_merge_softmax_combine(const __nv_bfloat16* __restrict__ logits,
                                        const float* __restrict__ b2,
                                        const __nv_bfloat16* __restrict__ h,
                                        const __nv_bfloat16* __restrict__ xf_orig,
                                        const CrownControlDev* __restrict__ ctrl,
                                        float* __restrict__ w_out,
                                        __nv_bfloat16* __restrict__ xf_out,
                                        CrownTelemetryDev* __restrict__ telem,
                                        int M, int K, int D, int solo_k) {
  int m = blockIdx.x;
  if (m >= M) return;
  __shared__ float w[CROWN_K];
  if (threadIdx.x == 0) {
    if (ctrl && !ctrl->enabled) {
      for (int k = 0; k < K; ++k) w[k] = 0.f;
    } else if (solo_k >= 0 && solo_k < K) {
      for (int k = 0; k < K; ++k) w[k] = (k == solo_k) ? 1.f : 0.f;
    } else if (ctrl && !ctrl->mix_auto) {
      float s = 0.f;
      for (int k = 0; k < K; ++k) { w[k] = fmaxf(0.f, ctrl->mix[k]); s += w[k]; }
      for (int k = 0; k < K; ++k) w[k] = (s > 1e-8f) ? (w[k] / s) : (1.f / float(K));
    } else {
      float mx = -1e9f;
      for (int k = 0; k < K; ++k) {
        float lg = __bfloat162float(logits[size_t(m) * K + k]) + b2[k];
        w[k] = lg;
        mx = fmaxf(mx, lg);
      }
      float s = 0.f;
      for (int k = 0; k < K; ++k) { w[k] = expf(w[k] - mx); s += w[k]; }
      for (int k = 0; k < K; ++k) w[k] /= s;
    }
    if (w_out) {
      for (int k = 0; k < K; ++k) w_out[size_t(m) * K + k] = w[k];
    }
    if (telem && m == M - 1) {
      for (int k = 0; k < K; ++k) telem->merge_w[k] = w[k];
    }
  }
  __syncthreads();
  if (ctrl && !ctrl->enabled) {
    if (xf_out != xf_orig) {
      for (int d = threadIdx.x; d < D; d += blockDim.x)
        xf_out[size_t(m) * D + d] = xf_orig[size_t(m) * D + d];
    }
    return;
  }
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
      acc += w[k] * __bfloat162float(h[(size_t(k) * M + m) * D + d]);
    xf_out[size_t(m) * D + d] = __float2bfloat16(acc);
  }
}

// Softcapped 30*tanh(z/30) Cross-Entropy Forward + Backward (exact match to Inkling-2-Mini head!)
__global__ void k_softcap_ce_fwd_bwd(const float* __restrict__ raw_logits,
                                     const int32_t* __restrict__ targets,
                                     __nv_bfloat16* __restrict__ dRaw_bf16,
                                     float* __restrict__ loss_sum,
                                     int M, int V, float cap) {
  int m = blockIdx.x;
  if (m >= M) return;
  int tgt = targets[m];
  const float* lr = raw_logits + size_t(m) * V;
  __nv_bfloat16* dr = dRaw_bf16 ? (dRaw_bf16 + size_t(m) * V) : nullptr;
  float inv_cap = 1.f / cap;

  float mx = -1e30f;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    float sc = cap * tanhf(lr[v] * inv_cap);
    mx = fmaxf(mx, sc);
  }
  __shared__ float sm[8];
  // Block reduce max
  {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    float o = (threadIdx.x < 8) ? sm[threadIdx.x] : -1e30f;
    if (wid == 0) {
      for (int off = 4; off > 0; off >>= 1) o = fmaxf(o, __shfl_down_sync(0xffffffffu, o, off));
      if (threadIdx.x == 0) sm[0] = o;
    }
    __syncthreads();
    mx = sm[0];
  }

  float sum_exp = 0.f;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    float sc = cap * tanhf(lr[v] * inv_cap);
    sum_exp += expf(sc - mx);
  }
  float Z = block_reduce_sum256(sum_exp, sm);
  float inv_Z = 1.f / Z;
  if (threadIdx.x == 0 && tgt >= 0 && tgt < V) {
    float sc_t = cap * tanhf(lr[tgt] * inv_cap);
    atomicAdd(loss_sum, -(sc_t - mx - logf(Z)));
  }
  if (!dr) return;
  float inv_M = 1.f / float(M);
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    float th = tanhf(lr[v] * inv_cap);
    float sc = cap * th;
    float p = expf(sc - mx) * inv_Z;
    float dsc = (p - (v == tgt ? 1.f : 0.f)) * inv_M;
    dr[v] = __float2bfloat16(dsc * (1.f - th * th));
  }
}

// Merge combine backward + optional specialist router CE supervision:
//   dH[k, m, d] = w[m, k] * dXf[m, d]
//   dW[m, k]    = dot(dXf[m], h[k, m])
//   dLogit[m,k] = w[m, k] * (dW[m, k] - sum_j w[m,j]*dW[m,j]) + route_w * (w[m,k] - 1_{k==dom[m]}) / M
__global__ void k_merge_combine_bwd(const float* __restrict__ w,
                                    const __nv_bfloat16* __restrict__ h,
                                    const __nv_bfloat16* __restrict__ dXf,
                                    const uint8_t* __restrict__ domains,
                                    __nv_bfloat16* __restrict__ dH,
                                    __nv_bfloat16* __restrict__ dLogits,
                                    float* __restrict__ dB2,
                                    int M, int K, int D, float route_w, int solo_k) {
  int m = blockIdx.x;
  if (m >= M) return;
  __shared__ float sm[8];
  __shared__ float dW[CROWN_K];

  for (int k = 0; k < K; ++k) {
    float wk = (solo_k >= 0) ? (k == solo_k ? 1.f : 0.f) : w[size_t(m) * K + k];
    float dot = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float dy = __bfloat162float(dXf[size_t(m) * D + d]);
      float hv = __bfloat162float(h[(size_t(k) * M + m) * D + d]);
      dH[(size_t(k) * M + m) * D + d] = __float2bfloat16(wk * dy);
      dot += dy * hv;
    }
    float s = block_reduce_sum256(dot, sm);
    if (threadIdx.x == 0) dW[k] = s;
    __syncthreads();
  }
  if (threadIdx.x == 0 && solo_k < 0 && dLogits) {
    float mean_dw = 0.f;
    for (int k = 0; k < K; ++k) mean_dw += w[size_t(m) * K + k] * dW[k];
    int dom = domains ? int(domains[m]) : -1;
    for (int k = 0; k < K; ++k) {
      float wk = w[size_t(m) * K + k];
      float dl = wk * (dW[k] - mean_dw);
      if (route_w > 0.f && dom >= 0 && dom < K) {
        dl += route_w * (wk - (k == dom ? 1.f : 0.f)) / float(M);
      }
      dLogits[size_t(m) * K + k] = __float2bfloat16(dl);
      if (dB2) atomicAdd(&dB2[k], dl);
    }
  }
}

// Pairwise cosine^2 repulsion gradient directly on post-loop deltas (h_final - xf):
//   L_rep = rep_w / (M * pairs) * sum_{m, i<j} cos(delta_i, delta_j)^2
__global__ void k_delta_repulsion_bwd(const __nv_bfloat16* __restrict__ xf,
                                      const __nv_bfloat16* __restrict__ h_final,
                                      __nv_bfloat16* __restrict__ dH_final,
                                      float* __restrict__ cos_accum,
                                      int M, int K, int D, float rep_w) {
  int m = blockIdx.x;
  if (m >= M) return;
  __shared__ float sm[8];
  __shared__ float nrm[CROWN_K];
  for (int k = 0; k < K; ++k) {
    float sq = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float dv = __bfloat162float(h_final[(size_t(k) * M + m) * D + d]) - __bfloat162float(xf[size_t(m) * D + d]);
      sq += dv * dv;
    }
    float s = block_reduce_sum256(sq, sm);
    if (threadIdx.x == 0) nrm[k] = sqrtf(s + 1e-8f);
    __syncthreads();
  }
  float pairs = float(K * (K - 1) / 2);
  float coeff = rep_w / (float(M) * pairs);
  for (int i = 0; i < K; ++i) {
    for (int j = i + 1; j < K; ++j) {
      float dot = 0.f;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float x0 = __bfloat162float(xf[size_t(m) * D + d]);
        float di = __bfloat162float(h_final[(size_t(i) * M + m) * D + d]) - x0;
        float dj = __bfloat162float(h_final[(size_t(j) * M + m) * D + d]) - x0;
        dot += di * dj;
      }
      float ds = block_reduce_sum256(dot, sm);
      float c = ds / (nrm[i] * nrm[j]);
      if (threadIdx.x == 0 && cos_accum) atomicAdd(cos_accum, fabsf(c));
      if (rep_w > 0.f) {
        float w_ij = 2.f * coeff * c / (nrm[i] * nrm[j]);
        float c_ni2 = c / (nrm[i] * nrm[i]);
        float c_nj2 = c / (nrm[j] * nrm[j]);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          float x0 = __bfloat162float(xf[size_t(m) * D + d]);
          float di = __bfloat162float(h_final[(size_t(i) * M + m) * D + d]) - x0;
          float dj = __bfloat162float(h_final[(size_t(j) * M + m) * D + d]) - x0;
          float gi = w_ij * dj - 2.f * coeff * c * c_ni2 * di;
          float gj = w_ij * di - 2.f * coeff * c * c_nj2 * dj;
          dH_final[(size_t(i) * M + m) * D + d] =
              __float2bfloat16(__bfloat162float(dH_final[(size_t(i) * M + m) * D + d]) + gi);
          dH_final[(size_t(j) * M + m) * D + d] =
              __float2bfloat16(__bfloat162float(dH_final[(size_t(j) * M + m) * D + d]) + gj);
        }
      }
      __syncthreads();
    }
  }
}

__global__ void k_silu_bwd_bias(const __nv_bfloat16* __restrict__ pre,
                                const __nv_bfloat16* __restrict__ dAct,
                                __nv_bfloat16* __restrict__ dPre,
                                float* __restrict__ dBias, int M, int Dim) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(M) * Dim) return;
  int c = int(idx % Dim);
  float x = __bfloat162float(pre[idx]);
  float dy = __bfloat162float(dAct[idx]);
  float sg = 1.f / (1.f + expf(-x));
  float dx = dy * sg * (1.f + x * (1.f - sg));
  dPre[idx] = __float2bfloat16(dx);
  if (dBias) atomicAdd(&dBias[c], dx);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t N) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_adamw_step(float* __restrict__ p_f32, __nv_bfloat16* __restrict__ p_bf16,
                             const float* __restrict__ grad, float* __restrict__ m, float* __restrict__ v,
                             size_t N, float lr, float wd, float bc1, float bc2, float gscale, bool skip_zero_grad) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float raw_g = grad[i];
  if (skip_zero_grad && raw_g == 0.f) return;
  float g = raw_g * gscale;
  float mi = 0.9f * m[i] + 0.1f * g;
  float vi = 0.999f * v[i] + 0.001f * g * g;
  m[i] = mi;
  v[i] = vi;
  float pv = p_f32[i];
  pv -= lr * wd * pv;
  pv -= lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
  p_f32[i] = pv;
  if (p_bf16) p_bf16[i] = __float2bfloat16(pv);
}

__global__ void k_grad_norm_sq(const float* __restrict__ g, float* __restrict__ out, size_t N) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  float v = (i < N) ? g[i] : 0.f;
  __shared__ float sm[8];
  float s = block_reduce_sum256(v * v, sm);
  if (threadIdx.x == 0) atomicAdd(out, s);
}

// ── Safetensors Writer (matches SafetensorsFile reader 1:1) ──────────────────
struct WriteEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_crown_safetensors(const std::filesystem::path& path,
                             const std::map<std::string, std::string>& meta,
                             const std::vector<WriteEntry>& entries) {
  std::filesystem::create_directories(path.parent_path());
  Json hdr;
  Json mobj = Json::object();
  for (const auto& [k, v] : meta) mobj[k] = v;
  hdr["__metadata__"] = mobj;
  uint64_t off = 0;
  for (const auto& e : entries) {
    Json t;
    t["dtype"] = e.dtype;
    t["shape"] = e.shape;
    t["data_offsets"] = Json::array({off, off + uint64_t(e.bytes.size())});
    hdr[e.name] = t;
    off += uint64_t(e.bytes.size());
  }
  std::string hstr = hdr.dump();
  while (hstr.size() % 8 != 0) hstr.push_back(' ');
  uint64_t hlen = hstr.size();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("Cannot open " + path.string() + " for writing");
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hstr.data(), hstr.size());
  for (const auto& e : entries) {
    out.write(reinterpret_cast<const char*>(e.bytes.data()), e.bytes.size());
  }
  if (!out) throw std::runtime_error("Failed writing " + path.string());
}

}  // namespace

// ═════════════════════════════════════════════════════════════════════════════
// LIVE INFERENCE RUNTIME: CrownTori
// ═════════════════════════════════════════════════════════════════════════════

struct CrownTori::Impl {
  cublasHandle_t cublas = nullptr;
  int max_m = 8;

  // Model weights on device
  DeviceBuffer strand_embed;   // BF16 [K, D]
  DeviceBuffer pass_gate;      // F32  [K]
  DeviceBuffer rms_w;          // BF16 [K, D]
  DeviceBuffer w_gate;         // BF16 [K, F, D]
  DeviceBuffer w_up;           // BF16 [K, F, D]
  DeviceBuffer w_down;         // BF16 [K, D, F]
  DeviceBuffer link_q;         // BF16 [L, D]
  DeviceBuffer link_k;         // BF16 [L, D]
  DeviceBuffer link_v;         // BF16 [L, D]
  DeviceBuffer link_o;         // BF16 [D, L]
  DeviceBuffer link_null_k;    // BF16 [Hl, Dh]
  DeviceBuffer link_alpha;     // F32  [1]
  DeviceBuffer merge_w1;       // BF16 [Mdim, K*D]
  DeviceBuffer merge_b1;       // F32  [Mdim]
  DeviceBuffer merge_w2;       // BF16 [K, Mdim]
  DeviceBuffer merge_b2;       // F32  [K]

  // Fixed-address device control & telemetry
  DeviceBuffer ctrl_dev;       // CrownControlDev
  DeviceBuffer telem_dev;      // CrownTelemetryDev

  // Pre-allocated scratch for up to max_m tokens (zero allocations at decode time!)
  DeviceBuffer h_buf, s_buf, u_buf;           // BF16 [K, max_m, D]
  DeviceBuffer gate_buf, up_buf;              // BF16 [K, max_m, F]
  DeviceBuffer d_ffn, d_link;                 // BF16 [K, max_m, D]
  DeviceBuffer lq, lk, lv, lo;                // BF16 [K, max_m, L]
  DeviceBuffer merge_z;                       // BF16 [max_m, K*D]
  DeviceBuffer merge_mid;                     // BF16 [max_m, Mdim]
  DeviceBuffer merge_logits;                  // BF16 [max_m, K]

  Impl() { CROWN_CUBLAS(cublasCreate(&cublas)); }
  ~Impl() {
    if (cublas) cublasDestroy(cublas);
  }
};

CrownTori::CrownTori(const std::filesystem::path& safetensors_path, int max_m, cudaStream_t stream)
    : path_(safetensors_path.string()) {
  SafetensorsFile st(safetensors_path);
  const auto& meta = st.metadata();
  if (auto it = meta.find("format"); it != meta.end() && it->second == "squidling-deep-crown-v2") {
    deep_ = std::make_unique<DeepCrown>(safetensors_path, std::max(1, max_m), stream);
    aliases_ = deep_->aliases();
    ctrl_ = deep_->control();
    return;
  }

  impl_ = std::make_unique<Impl>();
  impl_->max_m = std::max(1, max_m);
  if (auto it = meta.find("default_passes"); it != meta.end()) {
    ctrl_.passes = std::clamp(std::stoi(it->second), 1, CROWN_MAX_PASSES);
  }
  if (auto it = meta.find("aliases"); it != meta.end()) {
    std::stringstream ss(it->second);
    std::string item;
    int idx = 0;
    while (std::getline(ss, item, ',') && idx < CROWN_K) {
      if (!item.empty()) aliases_[idx++] = item;
    }
  }

  auto load_buf = [&](const char* name, DeviceBuffer& dst) {
    const auto bytes = st.read(name);
    dst = DeviceBuffer(bytes.size());
    dst.copy_from_host(bytes.data(), bytes.size());
  };
  load_buf("crown.strand_embed", impl_->strand_embed);
  load_buf("crown.pass_gate", impl_->pass_gate);
  load_buf("crown.rms_w", impl_->rms_w);
  load_buf("crown.w_gate", impl_->w_gate);
  load_buf("crown.w_up", impl_->w_up);
  load_buf("crown.w_down", impl_->w_down);
  load_buf("crown.link_q", impl_->link_q);
  load_buf("crown.link_k", impl_->link_k);
  load_buf("crown.link_v", impl_->link_v);
  load_buf("crown.link_o", impl_->link_o);
  load_buf("crown.link_null_k", impl_->link_null_k);
  load_buf("crown.link_alpha", impl_->link_alpha);
  load_buf("crown.merge_w1", impl_->merge_w1);
  load_buf("crown.merge_b1", impl_->merge_b1);
  load_buf("crown.merge_w2", impl_->merge_w2);
  load_buf("crown.merge_b2", impl_->merge_b2);

  // Allocate fixed control, telemetry, and scratch buffers
  impl_->ctrl_dev = DeviceBuffer(sizeof(CrownControlDev));
  impl_->telem_dev = DeviceBuffer(sizeof(CrownTelemetryDev));
  impl_->telem_dev.fill(0);

  const size_t mm = size_t(impl_->max_m);
  impl_->h_buf = DeviceBuffer(CROWN_K * mm * CROWN_D * 2);
  impl_->s_buf = DeviceBuffer(CROWN_K * mm * CROWN_D * 2);
  impl_->u_buf = DeviceBuffer(CROWN_K * mm * CROWN_D * 2);
  impl_->gate_buf = DeviceBuffer(CROWN_K * mm * CROWN_FFN * 2);
  impl_->up_buf = DeviceBuffer(CROWN_K * mm * CROWN_FFN * 2);
  impl_->d_ffn = DeviceBuffer(CROWN_K * mm * CROWN_D * 2);
  impl_->d_link = DeviceBuffer(CROWN_K * mm * CROWN_D * 2);
  impl_->lq = DeviceBuffer(CROWN_K * mm * CROWN_LINK_DIM * 2);
  impl_->lk = DeviceBuffer(CROWN_K * mm * CROWN_LINK_DIM * 2);
  impl_->lv = DeviceBuffer(CROWN_K * mm * CROWN_LINK_DIM * 2);
  impl_->lo = DeviceBuffer(CROWN_K * mm * CROWN_LINK_DIM * 2);
  impl_->merge_z = DeviceBuffer(mm * CROWN_K * CROWN_D * 2);
  impl_->merge_mid = DeviceBuffer(mm * CROWN_MERGE_DIM * 2);
  impl_->merge_logits = DeviceBuffer(mm * CROWN_K * 2);

  set_control(ctrl_, stream);
}

CrownTori::~CrownTori() = default;

bool CrownTori::is_deep() const { return deep_ != nullptr; }
bool CrownTori::is_deep_active() const { return deep_ != nullptr && deep_->enabled(); }

void CrownTori::reset_state(cudaStream_t stream) {
  if (deep_) deep_->reset_state(stream);
}

bool CrownTori::set_control(const CrownControl& ctrl, cudaStream_t stream) {
  if (deep_) {
    bool chg = deep_->set_control(ctrl, stream);
    ctrl_ = deep_->control();
    return chg;
  }
  const bool passes_changed = (ctrl_.passes != std::clamp(ctrl.passes, 1, CROWN_MAX_PASSES));
  ctrl_ = ctrl;
  ctrl_.passes = std::clamp(ctrl_.passes, 1, CROWN_MAX_PASSES);

  CrownControlDev d{};
  d.enabled = ctrl_.enabled ? 1 : 0;
  d.cut_links = ctrl_.cut_links ? 1 : 0;
  d.mix_auto = ctrl_.mix_auto ? 1 : 0;
  for (int i = 0; i < CROWN_K; ++i) {
    d.mix[i] = ctrl_.mix[i];
    d.value_off[i] = ctrl_.value_off[i];
  }
  for (int i = 0; i < CROWN_K * CROWN_K; ++i) d.hear[i] = ctrl_.hear[i];

  if (stream) {
    CUDA_CHECK(cudaMemcpyAsync(impl_->ctrl_dev.p, &d, sizeof(d), cudaMemcpyHostToDevice, stream));
  } else {
    impl_->ctrl_dev.copy_from_host(&d, sizeof(d));
  }
  return passes_changed;
}

CrownTelemetry CrownTori::read_telemetry(cudaStream_t stream) const {
  if (deep_) return deep_->read_telemetry(stream);
  CrownTelemetryDev td{};
  if (stream) {
    CUDA_CHECK(cudaMemcpyAsync(&td, impl_->telem_dev.p, sizeof(td), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  } else {
    CUDA_CHECK(cudaMemcpy(&td, impl_->telem_dev.p, sizeof(td), cudaMemcpyDeviceToHost));
  }
  CrownTelemetry out;
  out.loaded = true;
  out.enabled = ctrl_.enabled;
  out.passes = ctrl_.passes;
  out.mode = "post-l23";
  out.path = path_;
  out.aliases = aliases_;
  out.control = ctrl_;
  for (int i = 0; i < CROWN_K; ++i) out.last_merge_w[i] = td.merge_w[i];
  for (int i = 0; i < CROWN_K * (CROWN_K + 1); ++i) out.last_link_mass[i] = td.link_mass[i];
  return out;
}

void CrownTori::apply_inplace(__nv_bfloat16* xf, int m, cudaStream_t stream) const {
  if (deep_ || !impl_ || m <= 0 || m > impl_->max_m) return;
  CROWN_CUBLAS(cublasSetStream(impl_->cublas, stream));

  auto* h_buf = static_cast<__nv_bfloat16*>(impl_->h_buf.p);
  auto* s_buf = static_cast<__nv_bfloat16*>(impl_->s_buf.p);
  auto* u_buf = static_cast<__nv_bfloat16*>(impl_->u_buf.p);
  auto* gate_buf = static_cast<__nv_bfloat16*>(impl_->gate_buf.p);
  auto* up_buf = static_cast<__nv_bfloat16*>(impl_->up_buf.p);
  auto* d_ffn = static_cast<__nv_bfloat16*>(impl_->d_ffn.p);
  auto* d_link = static_cast<__nv_bfloat16*>(impl_->d_link.p);
  auto* lq = static_cast<__nv_bfloat16*>(impl_->lq.p);
  auto* lk = static_cast<__nv_bfloat16*>(impl_->lk.p);
  auto* lv = static_cast<__nv_bfloat16*>(impl_->lv.p);
  auto* lo = static_cast<__nv_bfloat16*>(impl_->lo.p);
  const auto* ctrl_dev = static_cast<const CrownControlDev*>(impl_->ctrl_dev.p);
  auto* telem_dev = static_cast<CrownTelemetryDev*>(impl_->telem_dev.p);

  const int N_km = CROWN_K * m;
  const int passes = std::clamp(ctrl_.passes, 1, CROWN_MAX_PASSES);
  const float dt = 1.f / float(passes);

  // 1. Lift 1 -> K
  size_t tot_kmd = size_t(N_km) * CROWN_D;
  k_crown_lift<<<int((tot_kmd + 255) / 256), 256, 0, stream>>>(
      xf, static_cast<const __nv_bfloat16*>(impl_->strand_embed.p), h_buf, s_buf, m, CROWN_K, CROWN_D);

  // 2. N Multi-Filament Euler ODE laps (private SwiGLU + lateral StrandLink)
  for (int p = 0; p < passes; ++p) {
    k_crown_rmsnorm<<<N_km, 256, 0, stream>>>(
        s_buf, static_cast<const __nv_bfloat16*>(impl_->rms_w.p), u_buf, m, CROWN_K, CROWN_D, EPS);

    // Private per-strand SwiGLU FFN
    for (int k = 0; k < CROWN_K; ++k) {
      const auto* uk = u_buf + size_t(k) * m * CROWN_D;
      auto* gk = gate_buf + size_t(k) * m * CROWN_FFN;
      auto* upk = up_buf + size_t(k) * m * CROWN_FFN;
      auto* fk = d_ffn + size_t(k) * m * CROWN_D;
      const auto* wg = static_cast<const __nv_bfloat16*>(impl_->w_gate.p) + size_t(k) * CROWN_FFN * CROWN_D;
      const auto* wu = static_cast<const __nv_bfloat16*>(impl_->w_up.p) + size_t(k) * CROWN_FFN * CROWN_D;
      const auto* wd = static_cast<const __nv_bfloat16*>(impl_->w_down.p) + size_t(k) * CROWN_D * CROWN_FFN;
      gemm_bf16(impl_->cublas, false, true, uk, wg, gk, m, CROWN_FFN, CROWN_D);
      gemm_bf16(impl_->cublas, false, true, uk, wu, upk, m, CROWN_FFN, CROWN_D);
      size_t nf = size_t(m) * CROWN_FFN;
      k_silu_mul_fwd<<<int((nf + 255) / 256), 256, 0, stream>>>(gk, upk, gk, nf);
      gemm_bf16(impl_->cublas, false, true, gk, wd, fk, m, CROWN_D, CROWN_FFN);
    }

    // Lateral StrandLink cross-strand attention across all K=4 filaments
    gemm_bf16(impl_->cublas, false, true, u_buf, static_cast<const __nv_bfloat16*>(impl_->link_q.p), lq, N_km, CROWN_LINK_DIM, CROWN_D);
    gemm_bf16(impl_->cublas, false, true, u_buf, static_cast<const __nv_bfloat16*>(impl_->link_k.p), lk, N_km, CROWN_LINK_DIM, CROWN_D);
    gemm_bf16(impl_->cublas, false, true, u_buf, static_cast<const __nv_bfloat16*>(impl_->link_v.p), lv, N_km, CROWN_LINK_DIM, CROWN_D);
    k_crown_link_attend<<<m * CROWN_LINK_HEADS * CROWN_K, CROWN_LINK_HD, 0, stream>>>(
        lq, lk, lv, static_cast<const __nv_bfloat16*>(impl_->link_null_k.p), ctrl_dev, lo, nullptr,
        (p == passes - 1) ? telem_dev : nullptr, m, CROWN_K, CROWN_LINK_HEADS, CROWN_LINK_HD, false);
    gemm_bf16(impl_->cublas, false, true, lo, static_cast<const __nv_bfloat16*>(impl_->link_o.p), d_link, N_km, CROWN_D, CROWN_LINK_DIM);

    // Euler ODE residual accumulation + RMS-scale-matched re-entry
    k_crown_euler_step<<<N_km, 256, 0, stream>>>(
        xf, h_buf, d_ffn, d_link,
        static_cast<const __nv_bfloat16*>(impl_->strand_embed.p),
        static_cast<const float*>(impl_->pass_gate.p),
        static_cast<const float*>(impl_->link_alpha.p),
        ctrl_dev, h_buf, (p + 1 < passes) ? s_buf : nullptr,
        m, CROWN_K, CROWN_D, dt, EPS, false);
  }

  // 3. Single Fusion via StrandMerge (K -> 1) back into xf
  auto* mz = static_cast<__nv_bfloat16*>(impl_->merge_z.p);
  auto* mmid = static_cast<__nv_bfloat16*>(impl_->merge_mid.p);
  auto* mlog = static_cast<__nv_bfloat16*>(impl_->merge_logits.p);
  k_merge_pack_norm<<<m, 256, 0, stream>>>(h_buf, mz, m, CROWN_K, CROWN_D, EPS);
  gemm_bf16(impl_->cublas, false, true, mz, static_cast<const __nv_bfloat16*>(impl_->merge_w1.p), mmid, m, CROWN_MERGE_DIM, CROWN_K * CROWN_D);
  k_add_bias_silu<<<int((size_t(m) * CROWN_MERGE_DIM + 255) / 256), 256, 0, stream>>>(
      mmid, static_cast<const float*>(impl_->merge_b1.p), nullptr, mmid, m, CROWN_MERGE_DIM);
  gemm_bf16(impl_->cublas, false, true, mmid, static_cast<const __nv_bfloat16*>(impl_->merge_w2.p), mlog, m, CROWN_K, CROWN_MERGE_DIM);
  k_merge_softmax_combine<<<m, 256, 0, stream>>>(
      mlog, static_cast<const float*>(impl_->merge_b2.p), h_buf, xf, ctrl_dev,
      nullptr, xf, telem_dev, m, CROWN_K, CROWN_D, -1);
}

// ═════════════════════════════════════════════════════════════════════════════
// FULL EXACT UNROLLED-BPTT TWO-STAGE TRAINER: train_crown_tori
// ═════════════════════════════════════════════════════════════════════════════

namespace {

struct TParam {
  std::string name;
  std::string dtype;  // "BF16" or "F32"
  std::vector<int64_t> shape;
  size_t numel = 0;
  DeviceBuffer master_f32;
  DeviceBuffer bf16;  // empty if dtype == "F32"
  DeviceBuffer grad_f32;
  DeviceBuffer m_f32;
  DeviceBuffer v_f32;
  float lr_mult = 1.f;
  bool trainable = true;
};

TParam make_param(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
                  const std::vector<float>& init, cudaStream_t stream) {
  TParam p;
  p.name = name;
  p.dtype = dtype;
  p.shape = std::move(shape);
  p.numel = init.size();
  p.master_f32 = DeviceBuffer(p.numel * 4);
  p.master_f32.copy_from_host(init.data(), p.numel * 4);
  if (dtype == "BF16") {
    p.bf16 = DeviceBuffer(p.numel * 2);
    k_f32_to_bf16<<<int((p.numel + 255) / 256), 256, 0, stream>>>(
        static_cast<const float*>(p.master_f32.p), static_cast<__nv_bfloat16*>(p.bf16.p), p.numel);
  }
  p.grad_f32 = DeviceBuffer(p.numel * 4);
  p.m_f32 = DeviceBuffer(p.numel * 4);
  p.v_f32 = DeviceBuffer(p.numel * 4);
  p.grad_f32.fill(0);
  p.m_f32.fill(0);
  p.v_f32.fill(0);
  return p;
}

}  // namespace

CrownEvalMatrix train_crown_tori(const CrownTrainSample& train_data,
                                 const CrownTrainSample& val_data,
                                 const Dense& frozen_unembed,
                                 const CrownTrainConfig& cfg,
                                 cudaStream_t stream,
                                 std::function<void(const std::string&)> log_cb) {
  auto log = [&](const std::string& s) {
    if (log_cb) log_cb(s);
  };
  const int P = std::clamp(cfg.passes, 1, CROWN_MAX_PASSES);
  const float dt = 1.f / float(P);
  const int B = std::clamp(cfg.batch_size, 4, 128);
  const int V = UNPADDED_VOCAB;

  cublasHandle_t cublas = nullptr;
  CROWN_CUBLAS(cublasCreate(&cublas));
  CROWN_CUBLAS(cublasSetStream(cublas, stream));

  // Dequantize frozen unembed to BF16 once (922 MB) for fast Tensor Core LM head fwd + bwd
  DeviceBuffer unembed_bf16_owner;
  const __nv_bfloat16* W_unembed = nullptr;
  if (frozen_unembed.fp8()) {
    unembed_bf16_owner = DeviceBuffer(size_t(V) * CROWN_D * 2);
    kernels::dense::dequant_rows(frozen_unembed.w.data, static_cast<const float*>(frozen_unembed.scale.data),
                                 V, CROWN_D, static_cast<__nv_bfloat16*>(unembed_bf16_owner.p), stream);
    W_unembed = static_cast<const __nv_bfloat16*>(unembed_bf16_owner.p);
  } else {
    W_unembed = static_cast<const __nv_bfloat16*>(frozen_unembed.w.data);
  }

  // Group train & val sample indices by domain k in [0..3]
  std::array<std::vector<size_t>, CROWN_K> tr_dom, va_dom;
  for (size_t i = 0; i < train_data.targets.size(); ++i) {
    if (train_data.domains[i] < CROWN_K && train_data.targets[i] >= 0 && train_data.targets[i] < V)
      tr_dom[train_data.domains[i]].push_back(i);
  }
  for (size_t i = 0; i < val_data.targets.size(); ++i) {
    if (val_data.domains[i] < CROWN_K && val_data.targets[i] >= 0 && val_data.targets[i] < V)
      va_dom[val_data.domains[i]].push_back(i);
  }

  // Initialize parameters (exact step-0 lossless identity: w_down=0, link_o=0, merge_w2=0!)
  std::mt19937 rng(20261203);
  auto rand_init = [&](size_t n, float std) {
    std::normal_distribution<float> nd(0.f, std);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
  };
  std::vector<TParam> params;
  auto addp = [&](const std::string& name, const std::string& dt_s, std::vector<int64_t> sh, std::vector<float> init) {
    int id = int(params.size());
    params.push_back(make_param(name, dt_s, std::move(sh), init, stream));
    return id;
  };

  // Distinct orthogonalized strand_embed init (norm ~ 0.05)
  const int p_emb = addp("crown.strand_embed", "BF16", {CROWN_K, CROWN_D}, rand_init(CROWN_K * CROWN_D, 0.02f));
  const int p_gate = addp("crown.pass_gate", "F32", {CROWN_K}, std::vector<float>(CROWN_K, 0.f));
  const int p_rms = addp("crown.rms_w", "BF16", {CROWN_K, CROWN_D}, std::vector<float>(CROWN_K * CROWN_D, 1.f));
  const int p_wg = addp("crown.w_gate", "BF16", {CROWN_K, CROWN_FFN, CROWN_D},
                        rand_init(size_t(CROWN_K) * CROWN_FFN * CROWN_D, 1.f / std::sqrt(float(CROWN_D))));
  const int p_wu = addp("crown.w_up", "BF16", {CROWN_K, CROWN_FFN, CROWN_D},
                        rand_init(size_t(CROWN_K) * CROWN_FFN * CROWN_D, 1.f / std::sqrt(float(CROWN_D))));
  const int p_wd = addp("crown.w_down", "BF16", {CROWN_K, CROWN_D, CROWN_FFN},
                        std::vector<float>(size_t(CROWN_K) * CROWN_D * CROWN_FFN, 0.f));
  const int p_lq = addp("crown.link_q", "BF16", {CROWN_LINK_DIM, CROWN_D},
                        rand_init(size_t(CROWN_LINK_DIM) * CROWN_D, 1.f / std::sqrt(float(CROWN_D))));
  const int p_lk = addp("crown.link_k", "BF16", {CROWN_LINK_DIM, CROWN_D},
                        rand_init(size_t(CROWN_LINK_DIM) * CROWN_D, 1.f / std::sqrt(float(CROWN_D))));
  const int p_lv = addp("crown.link_v", "BF16", {CROWN_LINK_DIM, CROWN_D},
                        rand_init(size_t(CROWN_LINK_DIM) * CROWN_D, 1.f / std::sqrt(float(CROWN_D))));
  const int p_lo = addp("crown.link_o", "BF16", {CROWN_D, CROWN_LINK_DIM},
                        std::vector<float>(size_t(CROWN_D) * CROWN_LINK_DIM, 0.f));
  const int p_lnk = addp("crown.link_null_k", "BF16", {CROWN_LINK_HEADS, CROWN_LINK_HD},
                         rand_init(size_t(CROWN_LINK_HEADS) * CROWN_LINK_HD, 0.05f));
  const int p_la = addp("crown.link_alpha", "F32", {1}, std::vector<float>{0.5f});
  const int p_mw1 = addp("crown.merge_w1", "BF16", {CROWN_MERGE_DIM, CROWN_K * CROWN_D},
                         rand_init(size_t(CROWN_MERGE_DIM) * CROWN_K * CROWN_D, 1.f / std::sqrt(float(CROWN_K * CROWN_D))));
  const int p_mb1 = addp("crown.merge_b1", "F32", {CROWN_MERGE_DIM}, std::vector<float>(CROWN_MERGE_DIM, 0.f));
  const int p_mw2 = addp("crown.merge_w2", "BF16", {CROWN_K, CROWN_MERGE_DIM},
                         std::vector<float>(size_t(CROWN_K) * CROWN_MERGE_DIM, 0.f));
  const int p_mb2 = addp("crown.merge_b2", "F32", {CROWN_K}, std::vector<float>(CROWN_K, 0.f));

  // Unrolled BPTT activation tapes (P+1 states; only ~8 MB total for B=32, P=6!)
  std::vector<DeviceBuffer> h_tape(P + 1), s_tape(P + 1), u_tape(P);
  std::vector<DeviceBuffer> gpre_tape(P), upre_tape(P), silu_tape(P), dffn_tape(P);
  std::vector<DeviceBuffer> lq_tape(P), lk_tape(P), lv_tape(P), lo_tape(P), dlink_tape(P), lprob_tape(P);
  for (int p = 0; p <= P; ++p) {
    h_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_D * 2);
    s_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_D * 2);
  }
  for (int p = 0; p < P; ++p) {
    u_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_D * 2);
    gpre_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_FFN * 2);
    upre_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_FFN * 2);
    silu_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_FFN * 2);
    dffn_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_D * 2);
    lq_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
    lk_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
    lv_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
    lo_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
    dlink_tape[p] = DeviceBuffer(size_t(CROWN_K) * B * CROWN_D * 2);
    lprob_tape[p] = DeviceBuffer(size_t(B) * CROWN_LINK_HEADS * CROWN_K * (CROWN_K + 1) * 4);
  }

  // Batch I/O & gradient scratch buffers
  DeviceBuffer d_xf(size_t(B) * CROWN_D * 2);
  DeviceBuffer d_xf_out(size_t(B) * CROWN_D * 2);
  DeviceBuffer d_targets(size_t(B) * 4);
  DeviceBuffer d_domains{size_t(B)};
  DeviceBuffer d_logits_f32(size_t(B) * V * 4);       // 25 MB for B=32, V=200K
  DeviceBuffer d_dlogits_bf16(size_t(B) * V * 2);     // 12.8 MB
  DeviceBuffer d_dxf(size_t(B) * CROWN_D * 2);
  DeviceBuffer d_mz(size_t(B) * CROWN_K * CROWN_D * 2);
  DeviceBuffer d_mpre(size_t(B) * CROWN_MERGE_DIM * 2);
  DeviceBuffer d_mact(size_t(B) * CROWN_MERGE_DIM * 2);
  DeviceBuffer d_mlog(size_t(B) * CROWN_K * 2);
  DeviceBuffer d_mw(size_t(B) * CROWN_K * 4);
  DeviceBuffer d_dmlog(size_t(B) * CROWN_K * 2);
  DeviceBuffer d_dmact(size_t(B) * CROWN_MERGE_DIM * 2);
  DeviceBuffer d_dmpre(size_t(B) * CROWN_MERGE_DIM * 2);
  DeviceBuffer d_dH_cur(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_dH_prev(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_dS_cur(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_dU(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_dFFN(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_dLink(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_dSilu(size_t(CROWN_K) * B * CROWN_FFN * 2);
  DeviceBuffer d_dG(size_t(CROWN_K) * B * CROWN_FFN * 2);
  DeviceBuffer d_dUp(size_t(CROWN_K) * B * CROWN_FFN * 2);
  DeviceBuffer d_dLo(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
  DeviceBuffer d_dQ_f32(size_t(CROWN_K) * B * CROWN_LINK_DIM * 4);
  DeviceBuffer d_dK_f32(size_t(CROWN_K) * B * CROWN_LINK_DIM * 4);
  DeviceBuffer d_dV_f32(size_t(CROWN_K) * B * CROWN_LINK_DIM * 4);
  DeviceBuffer d_dQ_bf16(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
  DeviceBuffer d_dK_bf16(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
  DeviceBuffer d_dV_bf16(size_t(CROWN_K) * B * CROWN_LINK_DIM * 2);
  DeviceBuffer d_tmp_kmd(size_t(CROWN_K) * B * CROWN_D * 2);
  DeviceBuffer d_loss_sum(4);
  DeviceBuffer d_cos_sum(4);
  DeviceBuffer d_gnorm(4);

  auto p_bf16 = [&](int id) { return static_cast<const __nv_bfloat16*>(params[id].bf16.p); };
  auto p_f32 = [&](int id) { return static_cast<const float*>(params[id].master_f32.p); };
  auto g_f32 = [&](int id) { return static_cast<float*>(params[id].grad_f32.p); };

  // Helper: run forward + optional backward for a batch of M <= B rows
  auto run_batch = [&](const CrownTrainSample& src, const std::vector<size_t>& idxs,
                       int solo_k, bool cut_links, bool do_backward, float route_w, float rep_w,
                       double* out_loss, std::array<double, CROWN_K>* out_w_sum = nullptr,
                       double* out_cos = nullptr) {
    const int M = int(idxs.size());
    std::vector<uint16_t> h_xf(size_t(M) * CROWN_D);
    std::vector<int32_t> h_tgt(M);
    std::vector<uint8_t> h_dom(M);
    for (int i = 0; i < M; ++i) {
      std::memcpy(h_xf.data() + size_t(i) * CROWN_D,
                  src.xf_bf16.data() + idxs[i] * CROWN_D, CROWN_D * 2);
      h_tgt[i] = src.targets[idxs[i]];
      h_dom[i] = src.domains[idxs[i]];
    }
    CUDA_CHECK(cudaMemcpyAsync(d_xf.p, h_xf.data(), size_t(M) * CROWN_D * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_targets.p, h_tgt.data(), size_t(M) * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_domains.p, h_dom.data(), size_t(M), cudaMemcpyHostToDevice, stream));

    const int N_km = CROWN_K * M;
    size_t tot_kmd = size_t(N_km) * CROWN_D;

    // 1. Lift 1 -> K
    k_crown_lift<<<int((tot_kmd + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_xf.p), p_bf16(p_emb),
        static_cast<__nv_bfloat16*>(h_tape[0].p), static_cast<__nv_bfloat16*>(s_tape[0].p),
        M, CROWN_K, CROWN_D);

    // 2. Unrolled P Euler laps
    for (int p = 0; p < P; ++p) {
      auto* s_p = static_cast<__nv_bfloat16*>(s_tape[p].p);
      auto* u_p = static_cast<__nv_bfloat16*>(u_tape[p].p);
      k_crown_rmsnorm<<<N_km, 256, 0, stream>>>(s_p, p_bf16(p_rms), u_p, M, CROWN_K, CROWN_D, EPS);

      for (int k = 0; k < CROWN_K; ++k) {
        if (solo_k >= 0 && k != solo_k) continue;
        const auto* uk = u_p + size_t(k) * M * CROWN_D;
        auto* gp = static_cast<__nv_bfloat16*>(gpre_tape[p].p) + size_t(k) * M * CROWN_FFN;
        auto* up = static_cast<__nv_bfloat16*>(upre_tape[p].p) + size_t(k) * M * CROWN_FFN;
        auto* sp = static_cast<__nv_bfloat16*>(silu_tape[p].p) + size_t(k) * M * CROWN_FFN;
        auto* fp = static_cast<__nv_bfloat16*>(dffn_tape[p].p) + size_t(k) * M * CROWN_D;
        const auto* wg = p_bf16(p_wg) + size_t(k) * CROWN_FFN * CROWN_D;
        const auto* wu = p_bf16(p_wu) + size_t(k) * CROWN_FFN * CROWN_D;
        const auto* wd = p_bf16(p_wd) + size_t(k) * CROWN_D * CROWN_FFN;
        gemm_bf16(cublas, false, true, uk, wg, gp, M, CROWN_FFN, CROWN_D);
        gemm_bf16(cublas, false, true, uk, wu, up, M, CROWN_FFN, CROWN_D);
        size_t nf = size_t(M) * CROWN_FFN;
        k_silu_mul_fwd<<<int((nf + 255) / 256), 256, 0, stream>>>(gp, up, sp, nf);
        gemm_bf16(cublas, false, true, sp, wd, fp, M, CROWN_D, CROWN_FFN);
      }

      if (!cut_links) {
        gemm_bf16(cublas, false, true, u_p, p_bf16(p_lq), static_cast<__nv_bfloat16*>(lq_tape[p].p), N_km, CROWN_LINK_DIM, CROWN_D);
        gemm_bf16(cublas, false, true, u_p, p_bf16(p_lk), static_cast<__nv_bfloat16*>(lk_tape[p].p), N_km, CROWN_LINK_DIM, CROWN_D);
        gemm_bf16(cublas, false, true, u_p, p_bf16(p_lv), static_cast<__nv_bfloat16*>(lv_tape[p].p), N_km, CROWN_LINK_DIM, CROWN_D);
        k_crown_link_attend<<<M * CROWN_LINK_HEADS * CROWN_K, CROWN_LINK_HD, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(lq_tape[p].p),
            static_cast<const __nv_bfloat16*>(lk_tape[p].p),
            static_cast<const __nv_bfloat16*>(lv_tape[p].p),
            p_bf16(p_lnk), nullptr,
            static_cast<__nv_bfloat16*>(lo_tape[p].p),
            static_cast<float*>(lprob_tape[p].p), nullptr,
            M, CROWN_K, CROWN_LINK_HEADS, CROWN_LINK_HD, false);
        gemm_bf16(cublas, false, true, static_cast<const __nv_bfloat16*>(lo_tape[p].p), p_bf16(p_lo),
                  static_cast<__nv_bfloat16*>(dlink_tape[p].p), N_km, CROWN_D, CROWN_LINK_DIM);
      }

      k_crown_euler_step<<<N_km, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_xf.p),
          static_cast<const __nv_bfloat16*>(h_tape[p].p),
          static_cast<const __nv_bfloat16*>(dffn_tape[p].p),
          cut_links ? nullptr : static_cast<const __nv_bfloat16*>(dlink_tape[p].p),
          p_bf16(p_emb), p_f32(p_gate), p_f32(p_la), nullptr,
          static_cast<__nv_bfloat16*>(h_tape[p + 1].p),
          static_cast<__nv_bfloat16*>(s_tape[p + 1].p),
          M, CROWN_K, CROWN_D, dt, EPS, cut_links);
    }

    // 3. StrandMerge (or solo selection)
    if (solo_k < 0) {
      k_merge_pack_norm<<<M, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(h_tape[P].p), static_cast<__nv_bfloat16*>(d_mz.p), M, CROWN_K, CROWN_D, EPS);
      gemm_bf16(cublas, false, true, static_cast<const __nv_bfloat16*>(d_mz.p), p_bf16(p_mw1),
                static_cast<__nv_bfloat16*>(d_mpre.p), M, CROWN_MERGE_DIM, CROWN_K * CROWN_D);
      k_add_bias_silu<<<int((size_t(M) * CROWN_MERGE_DIM + 255) / 256), 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_mpre.p), p_f32(p_mb1),
          static_cast<__nv_bfloat16*>(d_mpre.p), static_cast<__nv_bfloat16*>(d_mact.p), M, CROWN_MERGE_DIM);
      gemm_bf16(cublas, false, true, static_cast<const __nv_bfloat16*>(d_mact.p), p_bf16(p_mw2),
                static_cast<__nv_bfloat16*>(d_mlog.p), M, CROWN_K, CROWN_MERGE_DIM);
    }
    k_merge_softmax_combine<<<M, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_mlog.p), p_f32(p_mb2),
        static_cast<const __nv_bfloat16*>(h_tape[P].p), static_cast<const __nv_bfloat16*>(d_xf.p),
        nullptr, static_cast<float*>(d_mw.p), static_cast<__nv_bfloat16*>(d_xf_out.p), nullptr,
        M, CROWN_K, CROWN_D, solo_k);

    // 4. Frozen 200,058-vocab LM head + Softcap(30) Cross-Entropy
    gemm_bf16_to_f32(cublas, false, true, static_cast<const __nv_bfloat16*>(d_xf_out.p), W_unembed,
                     static_cast<float*>(d_logits_f32.p), M, V, CROWN_D);
    CUDA_CHECK(cudaMemsetAsync(d_loss_sum.p, 0, 4, stream));
    k_softcap_ce_fwd_bwd<<<M, 256, 0, stream>>>(
        static_cast<const float*>(d_logits_f32.p), static_cast<const int32_t*>(d_targets.p),
        do_backward ? static_cast<__nv_bfloat16*>(d_dlogits_bf16.p) : nullptr,
        static_cast<float*>(d_loss_sum.p), M, V, LOGIT_SOFTCAP);

    if (out_cos || (do_backward && rep_w > 0.f)) {
      CUDA_CHECK(cudaMemsetAsync(d_cos_sum.p, 0, 4, stream));
    }
    if (!do_backward) {
      if (out_cos) {
        k_delta_repulsion_bwd<<<M, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_xf.p), static_cast<const __nv_bfloat16*>(h_tape[P].p),
            static_cast<__nv_bfloat16*>(d_dH_cur.p), static_cast<float*>(d_cos_sum.p), M, CROWN_K, CROWN_D, 0.f);
      }
      float lsum = 0.f, csum = 0.f;
      CUDA_CHECK(cudaMemcpyAsync(&lsum, d_loss_sum.p, 4, cudaMemcpyDeviceToHost, stream));
      if (out_cos) CUDA_CHECK(cudaMemcpyAsync(&csum, d_cos_sum.p, 4, cudaMemcpyDeviceToHost, stream));
      std::vector<float> hw;
      if (out_w_sum) {
        hw.resize(size_t(M) * CROWN_K);
        CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_mw.p, hw.size() * 4, cudaMemcpyDeviceToHost, stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (out_loss) *out_loss += double(lsum);
      if (out_cos) *out_cos += double(csum);
      if (out_w_sum) {
        for (int i = 0; i < M; ++i)
          for (int k = 0; k < CROWN_K; ++k) (*out_w_sum)[k] += hw[size_t(i) * CROWN_K + k];
      }
      return;
    }

    // 5. FULL EXACT UNROLLED BACKWARD PASS
    // dXf[M, D] = dLogits[M, V] @ W_unembed[V, D]
    gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dlogits_bf16.p), W_unembed,
              static_cast<__nv_bfloat16*>(d_dxf.p), M, CROWN_D, V);

    // StrandMerge backward
    k_merge_combine_bwd<<<M, 256, 0, stream>>>(
        static_cast<const float*>(d_mw.p), static_cast<const __nv_bfloat16*>(h_tape[P].p),
        static_cast<const __nv_bfloat16*>(d_dxf.p), static_cast<const uint8_t*>(d_domains.p),
        static_cast<__nv_bfloat16*>(d_dH_cur.p),
        (solo_k < 0) ? static_cast<__nv_bfloat16*>(d_dmlog.p) : nullptr,
        (solo_k < 0) ? g_f32(p_mb2) : nullptr, M, CROWN_K, CROWN_D, route_w, solo_k);

    if (solo_k < 0) {
      // merge_w2, merge_w1, merge_b1 grads
      gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dmlog.p),
                       static_cast<const __nv_bfloat16*>(d_mact.p), g_f32(p_mw2), CROWN_K, CROWN_MERGE_DIM, M, 1.f, 1.f);
      gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dmlog.p), p_bf16(p_mw2),
                static_cast<__nv_bfloat16*>(d_dmact.p), M, CROWN_MERGE_DIM, CROWN_K);
      k_silu_bwd_bias<<<int((size_t(M) * CROWN_MERGE_DIM + 255) / 256), 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_mpre.p), static_cast<const __nv_bfloat16*>(d_dmact.p),
          static_cast<__nv_bfloat16*>(d_dmpre.p), g_f32(p_mb1), M, CROWN_MERGE_DIM);
      gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dmpre.p),
                       static_cast<const __nv_bfloat16*>(d_mz.p), g_f32(p_mw1), CROWN_MERGE_DIM, CROWN_K * CROWN_D, M, 1.f, 1.f);
    }

    // Add pairwise cosine^2 repulsion gradient directly onto dH_final!
    if (rep_w > 0.f && solo_k < 0) {
      k_delta_repulsion_bwd<<<M, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_xf.p), static_cast<const __nv_bfloat16*>(h_tape[P].p),
          static_cast<__nv_bfloat16*>(d_dH_cur.p), static_cast<float*>(d_cos_sum.p), M, CROWN_K, CROWN_D, rep_w);
    }

    // Unrolled backward through passes p = P-1 down to 0!
    CUDA_CHECK(cudaMemsetAsync(d_dS_cur.p, 0, tot_kmd * 2, stream));
    for (int p = P - 1; p >= 0; --p) {
      k_crown_euler_step_bwd<<<N_km, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_xf.p),
          static_cast<const __nv_bfloat16*>(h_tape[p + 1].p),
          static_cast<const __nv_bfloat16*>(dffn_tape[p].p),
          cut_links ? nullptr : static_cast<const __nv_bfloat16*>(dlink_tape[p].p),
          p_f32(p_gate), p_f32(p_la),
          static_cast<const __nv_bfloat16*>(d_dH_cur.p),
          (p + 1 < P) ? static_cast<const __nv_bfloat16*>(d_dS_cur.p) : nullptr,
          static_cast<__nv_bfloat16*>(d_dH_prev.p),
          static_cast<__nv_bfloat16*>(d_dFFN.p),
          cut_links ? nullptr : static_cast<__nv_bfloat16*>(d_dLink.p),
          g_f32(p_gate), cut_links ? nullptr : g_f32(p_la),
          (p + 1 < P) ? g_f32(p_emb) : nullptr,
          M, CROWN_K, CROWN_D, dt, EPS, cut_links);

      CUDA_CHECK(cudaMemsetAsync(d_dU.p, 0, tot_kmd * 2, stream));

      // Private SwiGLU backward per strand
      for (int k = 0; k < CROWN_K; ++k) {
        if (solo_k >= 0 && k != solo_k) continue;
        const auto* uk = static_cast<const __nv_bfloat16*>(u_tape[p].p) + size_t(k) * M * CROWN_D;
        const auto* gp = static_cast<const __nv_bfloat16*>(gpre_tape[p].p) + size_t(k) * M * CROWN_FFN;
        const auto* up = static_cast<const __nv_bfloat16*>(upre_tape[p].p) + size_t(k) * M * CROWN_FFN;
        const auto* sp = static_cast<const __nv_bfloat16*>(silu_tape[p].p) + size_t(k) * M * CROWN_FFN;
        const auto* df = static_cast<const __nv_bfloat16*>(d_dFFN.p) + size_t(k) * M * CROWN_D;
        auto* dsil = static_cast<__nv_bfloat16*>(d_dSilu.p) + size_t(k) * M * CROWN_FFN;
        auto* dg = static_cast<__nv_bfloat16*>(d_dG.p) + size_t(k) * M * CROWN_FFN;
        auto* dup = static_cast<__nv_bfloat16*>(d_dUp.p) + size_t(k) * M * CROWN_FFN;
        auto* du_k = static_cast<__nv_bfloat16*>(d_dU.p) + size_t(k) * M * CROWN_D;
        const auto* wg = p_bf16(p_wg) + size_t(k) * CROWN_FFN * CROWN_D;
        const auto* wu = p_bf16(p_wu) + size_t(k) * CROWN_FFN * CROWN_D;
        const auto* wd = p_bf16(p_wd) + size_t(k) * CROWN_D * CROWN_FFN;

        gemm_bf16_to_f32(cublas, true, false, df, sp, g_f32(p_wd) + size_t(k) * CROWN_D * CROWN_FFN, CROWN_D, CROWN_FFN, M, 1.f, 1.f);
        gemm_bf16(cublas, false, false, df, wd, dsil, M, CROWN_FFN, CROWN_D);
        size_t nf = size_t(M) * CROWN_FFN;
        k_silu_mul_bwd<<<int((nf + 255) / 256), 256, 0, stream>>>(gp, up, dsil, dg, dup, nf);
        gemm_bf16_to_f32(cublas, true, false, dg, uk, g_f32(p_wg) + size_t(k) * CROWN_FFN * CROWN_D, CROWN_FFN, CROWN_D, M, 1.f, 1.f);
        gemm_bf16_to_f32(cublas, true, false, dup, uk, g_f32(p_wu) + size_t(k) * CROWN_FFN * CROWN_D, CROWN_FFN, CROWN_D, M, 1.f, 1.f);
        gemm_bf16(cublas, false, false, dg, wg, du_k, M, CROWN_D, CROWN_FFN, 1.f, 1.f);
        gemm_bf16(cublas, false, false, dup, wu, du_k, M, CROWN_D, CROWN_FFN, 1.f, 1.f);
      }

      // Lateral StrandLink backward
      if (!cut_links) {
        const auto* u_p = static_cast<const __nv_bfloat16*>(u_tape[p].p);
        const auto* dln = static_cast<const __nv_bfloat16*>(d_dLink.p);
        gemm_bf16_to_f32(cublas, true, false, dln, static_cast<const __nv_bfloat16*>(lo_tape[p].p),
                         g_f32(p_lo), CROWN_D, CROWN_LINK_DIM, N_km, 1.f, 1.f);
        gemm_bf16(cublas, false, false, dln, p_bf16(p_lo), static_cast<__nv_bfloat16*>(d_dLo.p), N_km, CROWN_LINK_DIM, CROWN_D);

        size_t nl = size_t(N_km) * CROWN_LINK_DIM;
        CUDA_CHECK(cudaMemsetAsync(d_dQ_f32.p, 0, nl * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_dK_f32.p, 0, nl * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_dV_f32.p, 0, nl * 4, stream));
        k_crown_link_attend_bwd<<<M * CROWN_LINK_HEADS * CROWN_K, CROWN_LINK_HD, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(lq_tape[p].p),
            static_cast<const __nv_bfloat16*>(lk_tape[p].p),
            static_cast<const __nv_bfloat16*>(lv_tape[p].p),
            p_bf16(p_lnk), static_cast<const float*>(lprob_tape[p].p),
            static_cast<const __nv_bfloat16*>(d_dLo.p),
            static_cast<float*>(d_dQ_f32.p), static_cast<float*>(d_dK_f32.p),
            static_cast<float*>(d_dV_f32.p), g_f32(p_lnk),
            M, CROWN_K, CROWN_LINK_HEADS, CROWN_LINK_HD);
        k_f32_to_bf16<<<int((nl + 255) / 256), 256, 0, stream>>>(static_cast<const float*>(d_dQ_f32.p), static_cast<__nv_bfloat16*>(d_dQ_bf16.p), nl);
        k_f32_to_bf16<<<int((nl + 255) / 256), 256, 0, stream>>>(static_cast<const float*>(d_dK_f32.p), static_cast<__nv_bfloat16*>(d_dK_bf16.p), nl);
        k_f32_to_bf16<<<int((nl + 255) / 256), 256, 0, stream>>>(static_cast<const float*>(d_dV_f32.p), static_cast<__nv_bfloat16*>(d_dV_bf16.p), nl);

        gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dQ_bf16.p), u_p, g_f32(p_lq), CROWN_LINK_DIM, CROWN_D, N_km, 1.f, 1.f);
        gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dK_bf16.p), u_p, g_f32(p_lk), CROWN_LINK_DIM, CROWN_D, N_km, 1.f, 1.f);
        gemm_bf16_to_f32(cublas, true, false, static_cast<const __nv_bfloat16*>(d_dV_bf16.p), u_p, g_f32(p_lv), CROWN_LINK_DIM, CROWN_D, N_km, 1.f, 1.f);

        gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dQ_bf16.p), p_bf16(p_lq), static_cast<__nv_bfloat16*>(d_dU.p), N_km, CROWN_D, CROWN_LINK_DIM, 1.f, 1.f);
        gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dK_bf16.p), p_bf16(p_lk), static_cast<__nv_bfloat16*>(d_dU.p), N_km, CROWN_D, CROWN_LINK_DIM, 1.f, 1.f);
        gemm_bf16(cublas, false, false, static_cast<const __nv_bfloat16*>(d_dV_bf16.p), p_bf16(p_lv), static_cast<__nv_bfloat16*>(d_dU.p), N_km, CROWN_D, CROWN_LINK_DIM, 1.f, 1.f);
      }

      // RMSNorm backward -> dS_cur for next iteration down
      k_crown_rmsnorm_bwd<<<N_km, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(s_tape[p].p), p_bf16(p_rms),
          static_cast<const __nv_bfloat16*>(d_dU.p), static_cast<__nv_bfloat16*>(d_dS_cur.p),
          g_f32(p_rms), M, CROWN_K, CROWN_D, EPS);
      std::swap(d_dH_cur, d_dH_prev);
    }

    float lsum = 0.f;
    CUDA_CHECK(cudaMemcpyAsync(&lsum, d_loss_sum.p, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (out_loss) *out_loss += double(lsum) / double(M);
  };

  auto adam_step = [&](int step_idx, float base_lr, bool skip_zero_grad) {
    CUDA_CHECK(cudaMemsetAsync(d_gnorm.p, 0, 4, stream));
    for (auto& tp : params) {
      if (!tp.trainable) continue;
      k_grad_norm_sq<<<int((tp.numel + 255) / 256), 256, 0, stream>>>(
          static_cast<const float*>(tp.grad_f32.p), static_cast<float*>(d_gnorm.p), tp.numel);
    }
    float gn_sq = 0.f;
    CUDA_CHECK(cudaMemcpyAsync(&gn_sq, d_gnorm.p, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float gn = std::sqrt(gn_sq);
    float gscale = (gn > 1.0f) ? (1.0f / gn) : 1.0f;
    float bc1 = 1.f - std::pow(0.9f, float(step_idx));
    float bc2 = 1.f - std::pow(0.999f, float(step_idx));
    for (auto& tp : params) {
      if (!tp.trainable) continue;
      k_adamw_step<<<int((tp.numel + 255) / 256), 256, 0, stream>>>(
          static_cast<float*>(tp.master_f32.p),
          tp.bf16.p ? static_cast<__nv_bfloat16*>(tp.bf16.p) : nullptr,
          static_cast<const float*>(tp.grad_f32.p),
          static_cast<float*>(tp.m_f32.p), static_cast<float*>(tp.v_f32.p),
          tp.numel, base_lr * tp.lr_mult, cfg.weight_decay, bc1, bc2, gscale, skip_zero_grad);
    }
  };

  auto zero_grads = [&]() {
    for (auto& tp : params) CUDA_CHECK(cudaMemsetAsync(tp.grad_f32.p, 0, tp.numel * 4, stream));
  };

  // Helper: evaluate base Inkling (0-pass) and Crown modes on val_data (max_eval=0 => full val set!)
  auto eval_domain_ppl = [&](int dom, int solo_k, bool cut_links, bool bypass_base,
                             std::array<double, CROWN_K>* w_sum = nullptr, double* cos_out = nullptr,
                             size_t max_eval = 0) -> double {
    const auto& vlist = va_dom[dom];
    if (vlist.empty()) return 0.0;
    const size_t n_eval = (max_eval > 0 && max_eval < vlist.size()) ? max_eval : vlist.size();
    double nll = 0.0, csum = 0.0;
    for (size_t off = 0; off < n_eval; off += B) {
      size_t end = std::min(n_eval, off + B);
      std::vector<size_t> batch(vlist.begin() + off, vlist.begin() + end);
      if (bypass_base) {
        const int M = int(batch.size());
        std::vector<uint16_t> h_xf(size_t(M) * CROWN_D);
        std::vector<int32_t> h_tgt(M);
        for (int i = 0; i < M; ++i) {
          std::memcpy(h_xf.data() + size_t(i) * CROWN_D, val_data.xf_bf16.data() + batch[i] * CROWN_D, CROWN_D * 2);
          h_tgt[i] = val_data.targets[batch[i]];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_xf.p, h_xf.data(), size_t(M) * CROWN_D * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_targets.p, h_tgt.data(), size_t(M) * 4, cudaMemcpyHostToDevice, stream));
        gemm_bf16_to_f32(cublas, false, true, static_cast<const __nv_bfloat16*>(d_xf.p), W_unembed,
                         static_cast<float*>(d_logits_f32.p), M, V, CROWN_D);
        CUDA_CHECK(cudaMemsetAsync(d_loss_sum.p, 0, 4, stream));
        k_softcap_ce_fwd_bwd<<<M, 256, 0, stream>>>(
            static_cast<const float*>(d_logits_f32.p), static_cast<const int32_t*>(d_targets.p),
            nullptr, static_cast<float*>(d_loss_sum.p), M, V, LOGIT_SOFTCAP);
        float ls = 0.f;
        CUDA_CHECK(cudaMemcpyAsync(&ls, d_loss_sum.p, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        nll += double(ls);
      } else {
        run_batch(val_data, batch, solo_k, cut_links, false, 0.f, 0.f, &nll, w_sum, cos_out ? &csum : nullptr);
      }
    }
    if (cos_out) *cos_out = csum / (double(n_eval) * double(CROWN_K * (CROWN_K - 1) / 2));
    return std::exp(nll / double(n_eval));
  };

  // Host-RAM best-checkpoint snapshot/restore (prevents any late-step overfitting!)
  using ParamSnap = std::vector<std::vector<float>>;
  auto snap_params = [&]() -> ParamSnap {
    ParamSnap s(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
      s[i].resize(params[i].numel);
      CUDA_CHECK(cudaMemcpyAsync(s[i].data(), params[i].master_f32.p, params[i].numel * 4, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return s;
  };
  auto restore_params = [&](const ParamSnap& s) {
    for (size_t i = 0; i < params.size(); ++i) {
      CUDA_CHECK(cudaMemcpyAsync(params[i].master_f32.p, s[i].data(), params[i].numel * 4, cudaMemcpyHostToDevice, stream));
      if (params[i].bf16.p) {
        k_f32_to_bf16<<<int((params[i].numel + 255) / 256), 256, 0, stream>>>(
            static_cast<const float*>(params[i].master_f32.p), static_cast<__nv_bfloat16*>(params[i].bf16.p), params[i].numel);
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  CrownEvalMatrix ev{};
  for (int d = 0; d < CROWN_K; ++d) ev.base_ppl[d] = eval_domain_ppl(d, -1, true, true);
  {
    std::ostringstream oss;
    oss << "[crown] Frozen Inkling-2-Mini + RSIv3 Base Val PPL: ";
    for (int d = 0; d < CROWN_K; ++d)
      oss << cfg.aliases[d] << "=" << std::fixed << std::setprecision(3) << ev.base_ppl[d] << (d + 1 < CROWN_K ? " | " : "");
    log(oss.str());
  }

  // ── STAGE 1: SOLO INDIVIDUATION (disjoint private corpus per torus, Links CUT) ──
  log("[crown] === Stage 1: Solo Individuation (Links CUT, N=" + std::to_string(P) + " Euler laps, B=" + std::to_string(B) + ") ===");
  for (int i = 0; i < int(params.size()); ++i) {
    params[i].trainable = (i == p_emb || i == p_gate || i == p_rms || i == p_wg || i == p_wu || i == p_wd);
    params[i].lr_mult = 1.f;
  }
  const int eval_every1 = std::max(50, cfg.stage1_steps_per_strand / 8);
  const int warmup1 = std::max(10, cfg.stage1_steps_per_strand / 20);
  for (int k = 0; k < CROWN_K; ++k) {
    if (tr_dom[k].empty()) continue;
    // Fresh AdamW moments for this isolated strand so other strands receive 0 stale updates!
    for (auto& tp : params) { tp.m_f32.fill(0); tp.v_f32.fill(0); }
    double best_vp = eval_domain_ppl(k, k, true, false, nullptr, nullptr, 2048);
    ParamSnap best_snap = snap_params();
    double ema = 0.0;
    for (int st = 1; st <= cfg.stage1_steps_per_strand; ++st) {
      zero_grads();
      std::vector<size_t> batch;
      batch.reserve(B);
      for (int i = 0; i < B; ++i) batch.push_back(tr_dom[k][rng() % tr_dom[k].size()]);
      double loss = 0.0;
      run_batch(train_data, batch, k, true, true, 0.f, 0.f, &loss);
      float lr = cfg.stage1_lr;
      if (st <= warmup1) {
        lr *= float(st) / float(warmup1);
      } else {
        float prog = float(st - warmup1) / float(std::max(1, cfg.stage1_steps_per_strand - warmup1));
        lr *= (0.10f + 0.90f * 0.5f * (1.f + std::cos(3.14159265f * prog)));
      }
      adam_step(st, lr, /*skip_zero_grad=*/true);
      ema = (st == 1) ? loss : (0.95 * ema + 0.05 * loss);
      if (st == 1 || st == cfg.stage1_steps_per_strand || st % eval_every1 == 0) {
        double vp = eval_domain_ppl(k, k, true, false, nullptr, nullptr, 2048);
        bool improved = (vp < best_vp);
        if (improved) {
          best_vp = vp;
          best_snap = snap_params();
        }
        std::ostringstream oss;
        oss << "  [Stage 1 · " << cfg.aliases[k] << "] step " << st << "/" << cfg.stage1_steps_per_strand
            << " · train_ce=" << std::fixed << std::setprecision(3) << ema
            << " · val_ppl=" << vp << " (best " << best_vp << ", base " << ev.base_ppl[k] << ")"
            << (improved ? " *" : "");
        log(oss.str());
      }
    }
    restore_params(best_snap);
  }

  // ── STAGE 2: JOINT BRAIDED COLLABORATION (Links LIVE + StrandMerge, Locked Solo Basins) ──
  log("[crown] === Stage 2: Joint Braided StrandLinks + StrandMerge (Locked Solo FFNs, N=" + std::to_string(P) + ") ===");
  for (int i = 0; i < int(params.size()); ++i) {
    // Lock all Stage 1 private FFN & norm weights so Stage 2 preserves exact solo expertise and ONLY learns braiding & routing!
    if (i == p_wg || i == p_wu || i == p_wd || i == p_emb || i == p_rms) {
      params[i].trainable = false;
    } else {
      params[i].trainable = true;
      params[i].lr_mult = 1.0f;
    }
    // Reset AdamW moments cleanly for Stage 2
    params[i].m_f32.fill(0);
    params[i].v_f32.fill(0);
  }
  const int eval_every2 = std::max(80, cfg.stage2_steps / 8);
  const int warmup2 = std::max(10, cfg.stage2_steps / 20);
  auto eval_stage2_mean = [&]() {
    double s = 0.0;
    for (int d = 0; d < CROWN_K; ++d) s += std::log(std::max(1.0, eval_domain_ppl(d, -1, false, false, nullptr, nullptr, 1536)));
    return std::exp(s / double(CROWN_K));
  };
  double best_s2 = eval_stage2_mean();
  ParamSnap best_s2_snap = snap_params();
  double ema2 = 0.0;
  for (int st = 1; st <= cfg.stage2_steps; ++st) {
    zero_grads();
    // Balanced multi-domain mini-batch (equal tokens from all K=4 cognitive roles!)
    std::vector<size_t> batch;
    batch.reserve(B);
    for (int i = 0; i < B; ++i) {
      int dom = i % CROWN_K;
      if (!tr_dom[dom].empty()) batch.push_back(tr_dom[dom][rng() % tr_dom[dom].size()]);
    }
    double loss = 0.0;
    run_batch(train_data, batch, -1, false, true, cfg.route_loss_w, cfg.repulsion_w, &loss);
    float lr = cfg.stage2_lr;
    if (st <= warmup2) {
      lr *= float(st) / float(warmup2);
    } else {
      float prog = float(st - warmup2) / float(std::max(1, cfg.stage2_steps - warmup2));
      lr *= (0.10f + 0.90f * 0.5f * (1.f + std::cos(3.14159265f * prog)));
    }
    adam_step(st, lr, /*skip_zero_grad=*/false);
    ema2 = (st == 1) ? loss : (0.95 * ema2 + 0.05 * loss);
    if (st == 1 || st == cfg.stage2_steps || st % eval_every2 == 0) {
      double geo_ppl = eval_stage2_mean();
      bool imp = (geo_ppl < best_s2);
      if (imp) {
        best_s2 = geo_ppl;
        best_s2_snap = snap_params();
      }
      std::ostringstream oss;
      oss << "  [Stage 2 · Joint] step " << st << "/" << cfg.stage2_steps
          << " · mixed_ce=" << std::fixed << std::setprecision(3) << ema2
          << " · geo_val_ppl=" << geo_ppl << " (best " << best_s2 << ")" << (imp ? " *" : "");
      log(oss.str());
    }
  }
  restore_params(best_s2_snap);

  // ── 4 x 4 INDIVIDUATION & COLLABORATION EVALUATION MATRIX ──
  double cos_tot = 0.0;
  for (int dom = 0; dom < CROWN_K; ++dom) {
    for (int tor = 0; tor < CROWN_K; ++tor) {
      ev.solo_ppl[tor][dom] = eval_domain_ppl(dom, tor, true, false);
    }
    ev.merged_cut_ppl[dom] = eval_domain_ppl(dom, -1, true, false);
    std::array<double, CROWN_K> wsum = {0, 0, 0, 0};
    double cdom = 0.0;
    ev.merged_live_ppl[dom] = eval_domain_ppl(dom, -1, false, false, &wsum, &cdom);
    cos_tot += cdom;
    double tot_w = std::accumulate(wsum.begin(), wsum.end(), 0.0);
    for (int tor = 0; tor < CROWN_K; ++tor)
      ev.front_share[dom][tor] = (tot_w > 0.0) ? (wsum[tor] / tot_w) : 0.25;
  }
  ev.mean_pairwise_cos = cos_tot / double(CROWN_K);

  // ── SAVE PORTABLE .SAFETENSORS OVERLAY ──
  if (!cfg.output_path.empty()) {
    std::vector<WriteEntry> entries;
    for (const auto& tp : params) {
      WriteEntry we;
      we.name = tp.name;
      we.dtype = tp.dtype;
      we.shape = tp.shape;
      if (tp.dtype == "BF16") {
        we.bytes.resize(tp.numel * 2);
        CUDA_CHECK(cudaMemcpyAsync(we.bytes.data(), tp.bf16.p, we.bytes.size(), cudaMemcpyDeviceToHost, stream));
      } else {
        we.bytes.resize(tp.numel * 4);
        CUDA_CHECK(cudaMemcpyAsync(we.bytes.data(), tp.master_f32.p, we.bytes.size(), cudaMemcpyDeviceToHost, stream));
      }
      entries.push_back(std::move(we));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::string alias_csv;
    for (int k = 0; k < CROWN_K; ++k) alias_csv += (k ? "," : "") + cfg.aliases[k];
    std::map<std::string, std::string> meta = {
        {"format", "squidling-crown-tori-v1"},
        {"k", std::to_string(CROWN_K)},
        {"hidden", std::to_string(CROWN_D)},
        {"ffn", std::to_string(CROWN_FFN)},
        {"link_dim", std::to_string(CROWN_LINK_DIM)},
        {"link_heads", std::to_string(CROWN_LINK_HEADS)},
        {"merge_dim", std::to_string(CROWN_MERGE_DIM)},
        {"default_passes", std::to_string(P)},
        {"euler_scale", "true"},
        {"aliases", alias_csv},
    };
    write_crown_safetensors(cfg.output_path, meta, entries);
    log("[crown] Saved portable Crown-Tori overlay -> " + cfg.output_path.string());
  }

  cublasDestroy(cublas);
  return ev;
}

}  // namespace ingine::model
