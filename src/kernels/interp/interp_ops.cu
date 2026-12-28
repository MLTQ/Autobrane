#include "kernels/interp/interp_ops.h"

namespace autobrane::kernels {

namespace {

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ weight,
                                    __nv_bfloat16* __restrict__ out, int H, float eps) {
  const int t = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * H;
  __nv_bfloat16* orow = out + static_cast<int64_t>(t) * H;
  __shared__ float smem[256];
  float s2 = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = __bfloat162float(xr[i]);
    s2 += v * v;
  }
  smem[threadIdx.x] = s2;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = rsqrtf(smem[0] / static_cast<float>(H) + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float w = weight ? __bfloat162float(weight[i]) : 1.0f;
    orow[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * w);
  }
}

__global__ void residual_add_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ delta, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
}

__global__ void steer_resid_bf16_kernel(__nv_bfloat16* __restrict__ h,
                                        const float* __restrict__ dir, float strength,
                                        bool rms_matched, int H) {
  const int t = blockIdx.x;
  __nv_bfloat16* row = h + static_cast<int64_t>(t) * H;
  __shared__ float smem[256];
  float scale = strength;
  if (rms_matched) {
    float s2 = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
      const float v = __bfloat162float(row[i]);
      s2 += v * v;
    }
    smem[threadIdx.x] = s2;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
      __syncthreads();
    }
    scale = strength * sqrtf(smem[0] / static_cast<float>(H) + 1e-8f);
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    row[i] = __float2bfloat16(__bfloat162float(row[i]) + scale * dir[i]);
  }
}

__global__ void ablate_resid_dir_bf16_kernel(__nv_bfloat16* __restrict__ h,
                                             const float* __restrict__ u, float beta, int H) {
  const int t = blockIdx.x;
  __nv_bfloat16* row = h + static_cast<int64_t>(t) * H;
  __shared__ float smem[256];
  float dot = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dot += __bfloat162float(row[i]) * u[i];
  }
  smem[threadIdx.x] = dot;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  const float proj = fmaxf(0.0f, smem[0]);
  if (proj <= 0.0f) return;
  const float coeff = beta * proj;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    row[i] = __float2bfloat16(__bfloat162float(row[i]) - coeff * u[i]);
  }
}

__global__ void patch_resid_rms_matched_kernel(__nv_bfloat16* __restrict__ h, int tok_slot,
                                               const float* __restrict__ vec, float scale,
                                               float blend, int H) {
  __nv_bfloat16* row = h + static_cast<int64_t>(tok_slot) * H;
  __shared__ float s_h[256], s_v[256];
  float sh = 0.0f, sv = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float hv = __bfloat162float(row[i]);
    const float vv = vec[i];
    sh += hv * hv;
    sv += vv * vv;
  }
  s_h[threadIdx.x] = sh;
  s_v[threadIdx.x] = sv;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      s_h[threadIdx.x] += s_h[threadIdx.x + s];
      s_v[threadIdx.x] += s_v[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float target_rms = sqrtf(s_h[0] / static_cast<float>(H) + 1e-8f);
  const float vec_rms = sqrtf(s_v[0] / static_cast<float>(H) + 1e-8f);
  const float match = scale * (target_rms / vec_rms);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float orig = __bfloat162float(row[i]);
    const float rep = vec[i] * match;
    row[i] = __float2bfloat16((1.0f - blend) * orig + blend * rep);
  }
}

__global__ void jvp_perturb_kernel(__nv_bfloat16* __restrict__ h, int tok_slot,
                                   const float* __restrict__ dir, float eps_signed, int H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= H) return;
  __nv_bfloat16* row = h + static_cast<int64_t>(tok_slot) * H;
  row[i] = __float2bfloat16(__bfloat162float(row[i]) + eps_signed * dir[i]);
}

__global__ void lexotomy_kernel(float* __restrict__ logits, const int32_t* __restrict__ ids,
                                const float* __restrict__ biases, int count, int V) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int32_t tid = ids[i];
  if (tid >= 0 && tid < V) logits[tid] += biases[i];
}

}  // namespace

void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                  int T, int H, float eps, cudaStream_t stream) {
  rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(x, weight, out, H, eps);
}

void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* delta, int64_t n, cudaStream_t stream) {
  const int blocks = static_cast<int>((n + 255) / 256);
  residual_add_bf16_kernel<<<blocks, 256, 0, stream>>>(x, delta, n);
}

void steer_resid_bf16(__nv_bfloat16* h, const float* d_unit_dir, float strength,
                      bool rms_matched, int T, int H, cudaStream_t stream) {
  steer_resid_bf16_kernel<<<T, 256, 0, stream>>>(h, d_unit_dir, strength, rms_matched, H);
}

void ablate_resid_dir_bf16(__nv_bfloat16* h, const float* d_unit_dir, float beta,
                           int T, int H, cudaStream_t stream) {
  ablate_resid_dir_bf16_kernel<<<T, 256, 0, stream>>>(h, d_unit_dir, beta, H);
}

void patch_resid_rms_matched_bf16(__nv_bfloat16* h, int tok_slot, const float* d_unit_vec,
                                  float scale, float blend, int H, cudaStream_t stream) {
  patch_resid_rms_matched_kernel<<<1, 256, 0, stream>>>(h, tok_slot, d_unit_vec, scale, blend, H);
}

void jvp_perturb_bf16(__nv_bfloat16* h, int tok_slot, const float* d_dir,
                      float eps_signed, int H, cudaStream_t stream) {
  const int blocks = (H + 255) / 256;
  jvp_perturb_kernel<<<blocks, 256, 0, stream>>>(h, tok_slot, d_dir, eps_signed, H);
}

void apply_lexotomy_f32(float* d_logits, const int32_t* d_tok_ids, const float* d_biases,
                        int count, int V, cudaStream_t stream) {
  if (count <= 0) return;
  const int blocks = (count + 255) / 256;
  lexotomy_kernel<<<blocks, 256, 0, stream>>>(d_logits, d_tok_ids, d_biases, count, V);
}

namespace {

constexpr int kCbThreads = 256;
constexpr int kCbWarps = kCbThreads / 32;
constexpr int kCbMaxRank = 64;
constexpr int kCbMaxRegs = 32;  // Up to 32 * 256 = 8192 hidden dim in registers

__device__ __forceinline__ float cb_block_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, off);
  }
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float out = 0.0f;
  if (warp == 0) {
    out = (lane < kCbWarps) ? smem[lane] : 0.0f;
    for (int off = kCbWarps >> 1; off > 0; off >>= 1) {
      out += __shfl_down_sync(0xffffffffu, out, off);
    }
    if (lane == 0) smem[0] = out;
  }
  __syncthreads();
  return smem[0];
}

template <typename ElemT>
__device__ __forceinline__ float cb_load(const ElemT* p);

template <>
__device__ __forceinline__ float cb_load<__nv_bfloat16>(const __nv_bfloat16* p) {
  return __bfloat162float(*p);
}

template <>
__device__ __forceinline__ float cb_load<float>(const float* p) {
  return *p;
}

template <typename ElemT>
__device__ __forceinline__ void cb_store(ElemT* p, float v);

template <>
__device__ __forceinline__ void cb_store<__nv_bfloat16>(__nv_bfloat16* p, float v) {
  *p = __float2bfloat16(v);
}

template <>
__device__ __forceinline__ void cb_store<float>(float* p, float v) {
  *p = v;
}

template <typename ElemT>
__global__ void __launch_bounds__(kCbThreads) control_brane_kernel(
    ElemT* __restrict__ X, int H, int rank, bool nonlinear,
    const float* __restrict__ d_mu, const float* __restrict__ d_A,
    const float* __restrict__ d_c, const float* __restrict__ d_B_T,
    const float* __restrict__ d_bias, const float* __restrict__ d_gate_w,
    float gate_b, const float* __restrict__ d_global_scale, float layer_scale,
    float max_rms_ratio) {
  const float g_scale = d_global_scale ? (*d_global_scale) : 1.0f;
  const float total_scale = g_scale * layer_scale;
  if (fabsf(total_scale) < 1e-7f) return;

  const int row_idx = static_cast<int>(blockIdx.x);
  ElemT* row = X + static_cast<int64_t>(row_idx) * H;

  __shared__ float s_red[kCbWarps];
  __shared__ float s_u[kCbMaxRank];

  const int eff_rank = (rank < 0) ? 0 : (rank > kCbMaxRank ? kCbMaxRank : rank);
  float h_reg[kCbMaxRegs];
  float h_hat[kCbMaxRegs];
  float d_reg[kCbMaxRegs];

  // 1. Load row once into registers and compute pre-control RMS r_h
  float ss_h = 0.0f;
  int n_regs = 0;
  for (int d = threadIdx.x; d < H && n_regs < kCbMaxRegs; d += kCbThreads, ++n_regs) {
    const float v = cb_load(row + d);
    h_reg[n_regs] = v;
    ss_h = fmaf(v, v, ss_h);
  }
  const float r_h = sqrtf(cb_block_sum(ss_h, s_red) / static_cast<float>(H) + 1e-8f);
  const float inv_rh = 1.0f / r_h;

  for (int k = 0; k < n_regs; ++k) {
    const int d = threadIdx.x + k * kCbThreads;
    const float centered = d_mu ? (h_reg[k] - d_mu[d]) : h_reg[k];
    h_hat[k] = centered * inv_rh;
  }

  // 2. Project h_hat into rank-R Control-Brane subspace u = phi(c + A @ h_hat)
  for (int r = 0; r < eff_rank; ++r) {
    const float* ar = d_A + static_cast<int64_t>(r) * H;
    float acc = 0.0f;
    for (int k = 0; k < n_regs; ++k) {
      const int d = threadIdx.x + k * kCbThreads;
      acc = fmaf(ar[d], h_hat[k], acc);
    }
    const float dot = cb_block_sum(acc, s_red);
    if (threadIdx.x == 0) {
      float u = (d_c ? d_c[r] : 0.0f) + dot;
      if (nonlinear) {
        u = u / (1.0f + expf(-u));
      }
      s_u[r] = u;
    }
    __syncthreads();
  }

  // 3. Optional state-dependent failure-basin gate g = sigmoid(dot(gate_w, h_hat) + gate_b)
  float gate = 1.0f;
  if (d_gate_w != nullptr) {
    float g_acc = 0.0f;
    for (int k = 0; k < n_regs; ++k) {
      const int d = threadIdx.x + k * kCbThreads;
      g_acc = fmaf(d_gate_w[d], h_hat[k], g_acc);
    }
    const float g_logit = cb_block_sum(g_acc, s_red) + gate_b;
    gate = 1.0f / (1.0f + expf(-g_logit));
  }

  // 4. Lift back to residual space: delta = bias + sum_r u[r] * B_T[r, :]
  float ss_d = 0.0f;
  for (int k = 0; k < n_regs; ++k) {
    const int d = threadIdx.x + k * kCbThreads;
    float dv = d_bias ? d_bias[d] : 0.0f;
    for (int r = 0; r < eff_rank; ++r) {
      dv = fmaf(s_u[r], d_B_T[static_cast<int64_t>(r) * H + d], dv);
    }
    d_reg[k] = dv;
    ss_d = fmaf(dv, dv, ss_d);
  }
  const float rms_d = sqrtf(cb_block_sum(ss_d, s_red) / static_cast<float>(H) + 1e-12f);
  const float clamp =
      (max_rms_ratio > 0.0f && rms_d > max_rms_ratio) ? (max_rms_ratio / rms_d) : 1.0f;
  const float eff = total_scale * gate * r_h * clamp;

  for (int k = 0; k < n_regs; ++k) {
    const int d = threadIdx.x + k * kCbThreads;
    cb_store(row + d, fmaf(eff, d_reg[k], h_reg[k]));
  }
}

}  // namespace

void control_brane_apply_bf16(__nv_bfloat16* h, int T, int H, int rank, bool nonlinear,
                              const float* d_mu, const float* d_A, const float* d_c,
                              const float* d_B_T, const float* d_bias, const float* d_gate_w,
                              float gate_b, float scale, float max_rms_ratio,
                              cudaStream_t stream) {
  if (T <= 0 || H <= 0 || fabsf(scale) < 1e-7f) return;
  control_brane_kernel<__nv_bfloat16><<<T, kCbThreads, 0, stream>>>(
      h, H, rank, nonlinear, d_mu, d_A, d_c, d_B_T, d_bias, d_gate_w, gate_b, nullptr, scale,
      max_rms_ratio);
}

void control_brane_apply_f32(float* X, int T, int streams, int H, int rank, bool nonlinear,
                             const float* d_mu, const float* d_A, const float* d_c,
                             const float* d_B_T, const float* d_bias, const float* d_gate_w,
                             float gate_b, const float* d_global_scale, float layer_scale,
                             float max_rms_ratio, cudaStream_t stream) {
  const int rows = T * (streams > 0 ? streams : 1);
  if (rows <= 0 || H <= 0 || fabsf(layer_scale) < 1e-7f) return;
  control_brane_kernel<float><<<rows, kCbThreads, 0, stream>>>(
      X, H, rank, nonlinear, d_mu, d_A, d_c, d_B_T, d_bias, d_gate_w, gate_b, d_global_scale,
      layer_scale, max_rms_ratio);
}

}  // namespace autobrane::kernels
