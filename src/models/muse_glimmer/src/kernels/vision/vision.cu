#include "kernels/vision/vision.h"

#include "kernels/common/quant_codecs.cuh"

#include <cfloat>
#include <cmath>

namespace mask::kernels {
namespace {

__global__ void layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ X,
                                      const __nv_bfloat16* __restrict__ W,
                                      const __nv_bfloat16* __restrict__ B,
                                      __nv_bfloat16* __restrict__ Y,
                                      int D, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const __nv_bfloat16* xr = X + static_cast<std::size_t>(row) * D;
  __nv_bfloat16* yr = Y + static_cast<std::size_t>(row) * D;

  float sum = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    sum += __bfloat162float(xr[i]);
  }
  sum = warp_reduce_sum(sum);
  __shared__ float sm[8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w) tot += sm[w];
    sm[0] = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = sm[0];

  float vsum = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float d = __bfloat162float(xr[i]) - mean;
    vsum += d * d;
  }
  vsum = warp_reduce_sum(vsum);
  if (lane == 0) sm[warp] = vsum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w) tot += sm[w];
    sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = sm[0];

  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float n = (__bfloat162float(xr[i]) - mean) * inv_std;
    const float w = W ? __bfloat162float(W[i]) : 1.0f;
    const float b = B ? __bfloat162float(B[i]) : 0.0f;
    yr[i] = __float2bfloat16(n * w + b);
  }
}

__global__ void vision_pos_emb_add_kernel(__nv_bfloat16* __restrict__ emb,
                                          const __nv_bfloat16* __restrict__ table,
                                          const std::int32_t* __restrict__ idx,
                                          const float* __restrict__ wt,
                                          int N, int D) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= static_cast<std::size_t>(N) * D) return;
  const int n = static_cast<int>(g / D);
  const int d = static_cast<int>(g % D);
  float acc = 0.0f;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const float w = wt[n * 4 + t];
    if (w != 0.0f) {
      acc += w * __bfloat162float(table[static_cast<std::size_t>(idx[n * 4 + t]) * D + d]);
    }
  }
  emb[g] = __float2bfloat16(__bfloat162float(emb[g]) + acc);
}

__global__ void vision_gather_rows_kernel(const __nv_bfloat16* __restrict__ in,
                                          const std::int32_t* __restrict__ index,
                                          __nv_bfloat16* __restrict__ out,
                                          int N, int D) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= static_cast<std::size_t>(N) * D) return;
  const int r = static_cast<int>(g / D);
  const int d = static_cast<int>(g % D);
  out[g] = in[static_cast<std::size_t>(index[r]) * D + d];
}

__global__ void vision_axial_rope_2d_kernel(__nv_bfloat16* __restrict__ Q,
                                            __nv_bfloat16* __restrict__ K,
                                            const std::int32_t* __restrict__ pos_wh,
                                            int N, int n_heads, int head_dim, float theta) {
  const int half = head_dim >> 1;      // 48
  const int quarter = head_dim >> 2;   // 24
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(N) * n_heads * half;
  if (idx >= total) return;

  const int j = static_cast<int>(idx % half);
  const std::size_t nh = idx / half;
  const int n = static_cast<int>(nh / n_heads);
  const int h = static_cast<int>(nh % n_heads);

  // j in [0..quarter): axis 0 (w+1), freq index j
  // j in [quarter..half): axis 1 (h+1), freq index (j - quarter)
  const int axis = (j < quarter) ? 0 : 1;
  const int f_idx = (j < quarter) ? j : (j - quarter);
  const float pos = static_cast<float>(pos_wh[n * 2 + axis]);
  const float inv_freq = powf(theta, -static_cast<float>(2 * f_idx) / static_cast<float>(half));
  float s, c;
  __sincosf(pos * inv_freq, &s, &c);

  const std::size_t base = (static_cast<std::size_t>(n) * n_heads + h) * head_dim;
  {
    const float q0 = __bfloat162float(Q[base + j]);
    const float q1 = __bfloat162float(Q[base + j + half]);
    Q[base + j] = __float2bfloat16(q0 * c - q1 * s);
    Q[base + j + half] = __float2bfloat16(q1 * c + q0 * s);
  }
  {
    const float k0 = __bfloat162float(K[base + j]);
    const float k1 = __bfloat162float(K[base + j + half]);
    K[base + j] = __float2bfloat16(k0 * c - k1 * s);
    K[base + j + half] = __float2bfloat16(k1 * c + k0 * s);
  }
}

// Variable-length bidirectional SDPA: 1 warp (32 lanes) per (token n, head h).
// Supports any head_dim <= 128 (specifically head_dim == 96 -> 3 elements per lane).
__global__ void vision_varlen_sdpa_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ Out,
    const std::int32_t* __restrict__ cu_seqlens,
    int num_segs, int N, int n_heads, int head_dim) {
  const int h = static_cast<int>(blockIdx.x);
  const int n = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);

  // Binary search segment containing n
  int lo = 0, hi = num_segs;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (cu_seqlens[mid] <= n) lo = mid;
    else hi = mid;
  }
  const int seg_start = cu_seqlens[lo];
  const int seg_end = cu_seqlens[lo + 1];

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const __nv_bfloat16* qp = Q + (static_cast<std::size_t>(n) * n_heads + h) * head_dim;

  float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int elems = (head_dim + 31) >> 5;  // 3 for head_dim=96
  for (int e = 0; e < elems; ++e) {
    const int d = e * 32 + lane;
    if (d < head_dim) qv[e] = __bfloat162float(qp[d]) * scale;
  }

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;

  for (int k = seg_start; k < seg_end; ++k) {
    const __nv_bfloat16* kp = K + (static_cast<std::size_t>(k) * n_heads + h) * head_dim;
    const __nv_bfloat16* vp = V + (static_cast<std::size_t>(k) * n_heads + h) * head_dim;
    float dot = 0.0f;
    for (int e = 0; e < elems; ++e) {
      const int d = e * 32 + lane;
      if (d < head_dim) dot += qv[e] * __bfloat162float(kp[d]);
    }
    dot = warp_reduce_sum(dot);
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
    for (int e = 0; e < elems; ++e) {
      const int d = e * 32 + lane;
      if (d < head_dim) {
        ov[e] = ov[e] * exp_old + exp_cur * __bfloat162float(vp[d]);
      }
    }
    m_max = new_m;
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  __nv_bfloat16* op = Out + (static_cast<std::size_t>(n) * n_heads + h) * head_dim;
  for (int e = 0; e < elems; ++e) {
    const int d = e * 32 + lane;
    if (d < head_dim) op[d] = __float2bfloat16(ov[e] * inv_l);
  }
}

__global__ void gelu_exact_kernel(__nv_bfloat16* __restrict__ x, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
  }
}

__global__ void vision_pixel_shuffle_2x2_kernel(const __nv_bfloat16* __restrict__ in,
                                                const std::int32_t* __restrict__ shuffle_index,
                                                __nv_bfloat16* __restrict__ out,
                                                int N_merged, int D) {
  // Output shape [N_merged, D * 4]: out[m, c * 4 + p] = in[shuffle_index[m * 4 + p], c]
  const std::size_t total = static_cast<std::size_t>(N_merged) * D * 4;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int p = static_cast<int>(idx & 3);
  const std::size_t mc = idx >> 2;
  const int m = static_cast<int>(mc / D);
  const int c = static_cast<int>(mc % D);
  const int src_row = shuffle_index[m * 4 + p];
  out[idx] = in[static_cast<std::size_t>(src_row) * D + c];
}

}  // namespace

void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                    __nv_bfloat16* y, int N, int D, float eps, cudaStream_t stream) {
  if (N <= 0) return;
  layernorm_bf16_kernel<<<N, 256, 0, stream>>>(x, w, b, y, D, eps);
}

void vision_pos_emb_add_inplace(__nv_bfloat16* emb, const __nv_bfloat16* pos_table,
                                const std::int32_t* interp_idx, const float* interp_wt,
                                int N, int D, cudaStream_t stream) {
  if (N <= 0) return;
  const std::size_t total = static_cast<std::size_t>(N) * D;
  vision_pos_emb_add_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      emb, pos_table, interp_idx, interp_wt, N, D);
}

void vision_gather_rows(const __nv_bfloat16* in, const std::int32_t* index,
                        __nv_bfloat16* out, int N, int D, cudaStream_t stream) {
  if (N <= 0) return;
  const std::size_t total = static_cast<std::size_t>(N) * D;
  vision_gather_rows_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      in, index, out, N, D);
}

void vision_axial_rope_2d_inplace(__nv_bfloat16* Q, __nv_bfloat16* K,
                                  const std::int32_t* pos_wh, int N, int n_heads,
                                  int head_dim, float rope_theta, cudaStream_t stream) {
  if (N <= 0) return;
  const std::size_t total = static_cast<std::size_t>(N) * n_heads * (head_dim >> 1);
  vision_axial_rope_2d_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      Q, K, pos_wh, N, n_heads, head_dim, rope_theta);
}

void vision_varlen_sdpa(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                        __nv_bfloat16* Out, const std::int32_t* cu_seqlens, int num_segs,
                        int N, int n_heads, int head_dim, cudaStream_t stream) {
  if (N <= 0) return;
  const dim3 grid(static_cast<unsigned int>(n_heads), static_cast<unsigned int>(N));
  vision_varlen_sdpa_kernel<<<grid, 32, 0, stream>>>(
      Q, K, V, Out, cu_seqlens, num_segs, N, n_heads, head_dim);
}

void gelu_exact_inplace(__nv_bfloat16* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  gelu_exact_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, n);
}

void vision_pixel_shuffle_2x2(const __nv_bfloat16* in, const std::int32_t* shuffle_index,
                              __nv_bfloat16* out, int N_merged, int D, cudaStream_t stream) {
  if (N_merged <= 0) return;
  const std::size_t total = static_cast<std::size_t>(N_merged) * D * 4;
  vision_pixel_shuffle_2x2_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      in, shuffle_index, out, N_merged, D);
}

}  // namespace mask::kernels
