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

}  // namespace autobrane::kernels
