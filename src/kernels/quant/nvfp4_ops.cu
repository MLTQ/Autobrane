#include "kernels/quant/nvfp4_ops.h"
#include "core/cuda_check.h"

#include <cuda_fp8.h>

namespace autobrane::kernels {

namespace {

__device__ __forceinline__ float e2m1_lut(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
     -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
  };
  return kLut[nib & 0xFu];
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
}

// Warp-per-row NVFP4 GEMV for narrow batches (T <= 4): 4 warps (128 threads) -> 4 output rows/CTA.
__global__ void nvfp4_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float scale_2,
    __nv_bfloat16* __restrict__ y,
    int T, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  const int t = blockIdx.y;
  if (row >= N || t >= T) return;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * K;
  const uint8_t* w_row = w_packed + static_cast<int64_t>(row) * (K / 2);
  const uint8_t* s_row = w_scales + static_cast<int64_t>(row) * (K / 16);

  const int num_groups = K / 16;
  float acc = 0.0f;
  for (int g = lane; g < num_groups; g += 32) {
    const float sc = fp8_e4m3_to_f32(s_row[g]) * scale_2;
    const uint8_t* wp = w_row + g * 8;
    const __nv_bfloat16* xp = x_row + g * 16;
    float gsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8_t b = wp[i];
      gsum += e2m1_lut(b & 0xFu) * __bfloat162float(xp[2 * i]) +
              e2m1_lut((b >> 4) & 0xFu) * __bfloat162float(xp[2 * i + 1]);
    }
    acc += gsum * sc;
  }

  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  if (lane == 0) {
    y[static_cast<int64_t>(t) * N + row] = __float2bfloat16(acc);
  }
}

__global__ void nvfp4_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float scale_2,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K) {
  const int g_per_row = K / 16;
  const int64_t total_g = static_cast<int64_t>(N) * g_per_row;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total_g) return;

  const int row = static_cast<int>(gid / g_per_row);
  const int g = static_cast<int>(gid % g_per_row);
  const float sc = fp8_e4m3_to_f32(w_scales[gid]) * scale_2;
  const uint8_t* src = w_packed + static_cast<int64_t>(row) * (K / 2) + g * 8;
  __nv_bfloat16* dst = out_bf16 + static_cast<int64_t>(row) * K + g * 16;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t b = src[i];
    dst[2 * i] = __float2bfloat16(e2m1_lut(b & 0xFu) * sc);
    dst[2 * i + 1] = __float2bfloat16(e2m1_lut((b >> 4) & 0xFu) * sc);
  }
}

__global__ void relu2_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = fmaxf(__bfloat162float(x[i]), 0.0f);
  x[i] = __float2bfloat16(v * v);
}

__global__ void nemotron_router_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ score_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int T, int H, int E, int top_k, bool norm_topk_prob, float scale) {
  const int t = blockIdx.x;
  if (t >= T) return;

  extern __shared__ float smem[];
  float* scores = smem;            // [E]
  float* choice = smem + E;        // [E]

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * H;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    const float* w_row = gate_w + static_cast<int64_t>(e) * H;
    float dot = 0.0f;
    for (int i = 0; i < H; ++i) dot += __bfloat162float(x_row[i]) * w_row[i];
    const float s = 1.0f / (1.0f + expf(-dot));
    scores[e] = s;
    choice[e] = s + (score_bias ? score_bias[e] : 0.0f);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = 0;
      float best_v = -1e30f;
      for (int e = 0; e < E; ++e) {
        if (choice[e] > best_v) {
          best_v = choice[e];
          best_e = e;
        }
      }
      ids[k] = best_e;
      ws[k] = scores[best_e];
      wsum += ws[k];
      choice[best_e] = -1e30f;
    }
    const float inv = norm_topk_prob ? (1.0f / (wsum + 1e-20f)) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      out_ids[t * top_k + k] = ids[k];
      out_weights[t * top_k + k] = ws[k] * inv * scale;
    }
  }
}

__global__ void weighted_add_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ src,
                                         float w, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + w * __bfloat162float(src[i]));
}

}  // namespace

void bf16_linear(cublasHandle_t cublas, const __nv_bfloat16* x, const __nv_bfloat16* w,
                 __nv_bfloat16* y, int T, int N, int K, cudaStream_t stream, bool accumulate) {
  AB_CUBLAS_CHECK(cublasSetStream(cublas, stream));
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  // Row-major Y[T, N] = X[T, K] @ W[N, K]^T -> Col-major Y^T[N, T] = W[K, N]^T @ X^T[K, T]
  AB_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
      w, CUDA_R_16BF, K,
      x, CUDA_R_16BF, K,
      &beta, y, CUDA_R_16BF, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void nvfp4_linear_bf16(
    cublasHandle_t cublas, const __nv_bfloat16* x, const uint8_t* w_packed,
    const uint8_t* w_scales_e4m3, float scale_2, __nv_bfloat16* y,
    int T, int N, int K, __nv_bfloat16* deq_scratch, cudaStream_t stream) {
  if (T <= 4 || !deq_scratch) {
    dim3 grid((N + 3) / 4, T);
    nvfp4_gemv_bf16_kernel<<<grid, 128, 0, stream>>>(x, w_packed, w_scales_e4m3, scale_2, y, T, N, K);
  } else {
    const int64_t total_g = static_cast<int64_t>(N) * (K / 16);
    const int blocks = static_cast<int>((total_g + 255) / 256);
    nvfp4_dequant_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w_packed, w_scales_e4m3, scale_2, deq_scratch, N, K);
    bf16_linear(cublas, x, deq_scratch, y, T, N, K, stream, false);
  }
}

void relu2_bf16(__nv_bfloat16* x, int64_t n, cudaStream_t stream) {
  const int blocks = static_cast<int>((n + 255) / 256);
  relu2_bf16_kernel<<<blocks, 256, 0, stream>>>(x, n);
}

void nemotron_moe_route_f32(
    const __nv_bfloat16* x, const float* gate_weight, const float* score_bias,
    int32_t* out_topk_ids, float* out_topk_weights, int T, int H, int E, int top_k,
    bool norm_topk_prob, float routed_scaling_factor, cudaStream_t stream) {
  const std::size_t smem = static_cast<std::size_t>(E) * 2 * sizeof(float);
  nemotron_router_kernel<<<T, 128, smem, stream>>>(
      x, gate_weight, score_bias, out_topk_ids, out_topk_weights,
      T, H, E, top_k, norm_topk_prob, routed_scaling_factor);
}

void weighted_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, float weight, int n,
                       cudaStream_t stream) {
  const int blocks = (n + 255) / 256;
  weighted_add_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, weight, n);
}

}  // namespace autobrane::kernels
