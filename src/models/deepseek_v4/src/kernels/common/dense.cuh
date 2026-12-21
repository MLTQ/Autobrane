#pragma once

// High-throughput sm_89 GEMV kernels for DeepSeek-V4.1 dense BF16 and Block-32 FP8-E4M3 + UE8M0 projections:
//   - Engram wkv:           FP8 block-32 [25600, 6144] + UE8M0 [800, 192]
//   - Indexer wq_b:         FP8 block-32 [4096, 1280]  + UE8M0 [128, 40]
//   - DSpark mtp.*.attn.*:  FP8 block-32 + UE8M0 (plus main_proj [5120, 15360])
//   - Compressor wkv/wgate, Indexer wk/weights_proj, Markov head: BF16

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/common/mxfp4.cuh"

namespace whalord::kernels {

#ifdef __CUDACC__

// Warp-per-row BF16 weight GEMV: y[m] = sum_k bf16(W[m, k]) * x[k].
template <int WARPS_PER_BLOCK = 4>
__global__ void bf16_gemv_f32_kernel(
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const __nv_bfloat16* w = weight + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
  float acc = 0.0f;
  const int pairs = K >> 1;
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w);
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = lane; i < pairs; i += 32) {
    const float2 wf = __bfloat1622float2(w2[i]);
    const float2 xf = x2[i];
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) y[row] = acc;
}

inline void launch_bf16_gemv_f32(
    const __nv_bfloat16* weight,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  bf16_gemv_f32_kernel<kWarps><<<(M + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(weight, x, y, M, K);
}

__device__ __forceinline__ float fp8_u8_to_f32(std::uint8_t raw) {
  __nv_fp8_storage_t st = raw;
  return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&st));
}

// Vectorized uint4 + float4 Block-32 FP8-E4M3 + UE8M0 GEMV (4-6x faster than scalar byte loads!).
// Caches x[K] in shared memory when K <= 8192 (<= 32 KiB) so DSpark & Engram saturate GDDR6X!
template <int WARPS_PER_BLOCK = 4>
__global__ void fp8_block32_gemv_f32_kernel(
    const std::uint8_t* __restrict__ weight_fp8,
    const std::uint8_t* __restrict__ scales_ue8m0,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    bool cache_x) {
  extern __shared__ float sm_x[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  if (cache_x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sm4 = reinterpret_cast<float4*>(sm_x);
    for (int i = tid; i < (K >> 2); i += kThreads) sm4[i] = x4[i];
    __syncthreads();
  }

  const float* xp = cache_x ? sm_x : x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const int k_blocks = K >> 5;  // K / 32
  const uint4* w_row4 = reinterpret_cast<const uint4*>(
      weight_fp8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const std::uint8_t* s_row = scales_ue8m0 + static_cast<std::size_t>(row >> 5) * static_cast<std::size_t>(k_blocks);

  float acc = 0.0f;
  for (int bk = lane; bk < k_blocks; bk += 32) {
    const float sc = ue8m0_to_f32(s_row[bk]);
    // 32 FP8 weights = 2 x uint4 (32 bytes); 32 floats = 8 x float4
    const uint4 p0 = w_row4[bk * 2 + 0];
    const uint4 p1 = w_row4[bk * 2 + 1];
    const float4* xb4 = reinterpret_cast<const float4*>(xp + (bk << 5));
    const std::uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    float bacc = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
      const std::uint32_t u = words[wi];
      const float4 xv = xb4[wi];
      bacc = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>(u & 0xFFu)), xv.x, bacc);
      bacc = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((u >> 8) & 0xFFu)), xv.y, bacc);
      bacc = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((u >> 16) & 0xFFu)), xv.z, bacc);
      bacc = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((u >> 24) & 0xFFu)), xv.w, bacc);
    }
    acc = fmaf(bacc, sc, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) y[row] = acc;
}

inline void launch_fp8_block32_gemv_f32(
    const std::uint8_t* weight_fp8,
    const std::uint8_t* scales_ue8m0,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  const bool cache_x = (K <= 8192);
  const std::size_t smem = cache_x ? (static_cast<std::size_t>(K) * sizeof(float)) : 0ULL;
  fp8_block32_gemv_f32_kernel<kWarps><<<(M + kWarps - 1) / kWarps, kWarps * 32, smem, stream>>>(
      weight_fp8, scales_ue8m0, x, y, M, K, cache_x);
}

// Fused Block-32 FP8 gate (w1) + up (w3) + clamped SwiGLU (used by DSpark's FP8 shared expert).
template <int WARPS_PER_BLOCK = 4>
__global__ void fp8_block32_gate_up_swiglu_f32_kernel(
    const std::uint8_t* __restrict__ w1_fp8,
    const std::uint8_t* __restrict__ s1_ue8m0,
    const std::uint8_t* __restrict__ w3_fp8,
    const std::uint8_t* __restrict__ s3_ue8m0,
    const float* __restrict__ x,
    float* __restrict__ out,
    int I,
    int K,
    float swiglu_limit) {
  extern __shared__ float sm_x[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sm4 = reinterpret_cast<float4*>(sm_x);
  for (int i = tid; i < (K >> 2); i += kThreads) sm4[i] = x4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= I) return;

  const int k_blocks = K >> 5;
  const uint4* w1_row4 = reinterpret_cast<const uint4*>(
      w1_fp8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const uint4* w3_row4 = reinterpret_cast<const uint4*>(
      w3_fp8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const std::uint8_t* s1_row = s1_ue8m0 + static_cast<std::size_t>(row >> 5) * static_cast<std::size_t>(k_blocks);
  const std::uint8_t* s3_row = s3_ue8m0 + static_cast<std::size_t>(row >> 5) * static_cast<std::size_t>(k_blocks);

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (int bk = lane; bk < k_blocks; bk += 32) {
    const float sc1 = ue8m0_to_f32(s1_row[bk]);
    const float sc3 = ue8m0_to_f32(s3_row[bk]);
    const uint4 g0 = w1_row4[bk * 2 + 0];
    const uint4 g1 = w1_row4[bk * 2 + 1];
    const uint4 u0 = w3_row4[bk * 2 + 0];
    const uint4 u1 = w3_row4[bk * 2 + 1];
    const float4* xb4 = reinterpret_cast<const float4*>(sm_x + (bk << 5));
    const std::uint32_t gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const std::uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float gb = 0.0f, ub = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
      const std::uint32_t wg = gw[wi];
      const std::uint32_t wu = uw[wi];
      const float4 xv = xb4[wi];
      gb = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>(wg & 0xFFu)), xv.x, gb);
      gb = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((wg >> 8) & 0xFFu)), xv.y, gb);
      gb = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((wg >> 16) & 0xFFu)), xv.z, gb);
      gb = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((wg >> 24) & 0xFFu)), xv.w, gb);
      ub = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>(wu & 0xFFu)), xv.x, ub);
      ub = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((wu >> 8) & 0xFFu)), xv.y, ub);
      ub = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((wu >> 16) & 0xFFu)), xv.z, ub);
      ub = fmaf(fp8_u8_to_f32(static_cast<std::uint8_t>((wu >> 24) & 0xFFu)), xv.w, ub);
    }
    g_acc = fmaf(gb, sc1, g_acc);
    u_acc = fmaf(ub, sc3, u_acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    g_acc += __shfl_down_sync(0xffffffffu, g_acc, off);
    u_acc += __shfl_down_sync(0xffffffffu, u_acc, off);
  }
  if (lane == 0) {
    if (swiglu_limit > 0.0f) {
      g_acc = fminf(g_acc, swiglu_limit);
      u_acc = fminf(fmaxf(u_acc, -swiglu_limit), swiglu_limit);
    }
    const float silu_g = g_acc / (1.0f + expf(-g_acc));
    out[row] = silu_g * u_acc;
  }
}

inline void launch_fp8_block32_gate_up_swiglu_f32(
    const std::uint8_t* w1_fp8,
    const std::uint8_t* s1_ue8m0,
    const std::uint8_t* w3_fp8,
    const std::uint8_t* s3_ue8m0,
    const float* x,
    float* out,
    int I,
    int K,
    float swiglu_limit,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(float);
  fp8_block32_gate_up_swiglu_f32_kernel<kWarps><<<(I + kWarps - 1) / kWarps, kWarps * 32, smem, stream>>>(
      w1_fp8, s1_ue8m0, w3_fp8, s3_ue8m0, x, out, I, K, swiglu_limit);
}

#endif  // __CUDACC__

}  // namespace whalord::kernels
