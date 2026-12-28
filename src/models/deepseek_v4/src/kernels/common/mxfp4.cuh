#pragma once

// High-throughput sm_89 MXFP4 (E2M1 nibbles + UE8M0 group-32 scales) kernels:
//   - Register-only sm_89 PRMT (__byte_perm) E2M1 -> FP16x2 unpack (native PTX on sm_120a)
//   - Half2 shared-memory activation caching (10 KiB for K=5120 -> 4+ CTAs/SM occupancy!)
//   - Native FP16x2 `__hfma2` inner loop (16 HMMA/HFMA2 ops per 32-weight block, FP32 block scale accum)
//   - Fused gate+up+clamped SwiGLU (`mxfp4_gate_up_swiglu_f32`) & fused accumulate (`mxfp4_gemv_add_f32`)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace whalord::kernels {

#ifdef __CUDACC__

__device__ __forceinline__ __half2 e2m1_unpack_byte_h2(std::uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  std::uint32_t out;
  asm volatile("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(out) : "h"(static_cast<std::uint16_t>(byte)));
  return *reinterpret_cast<const __half2*>(&out);
#else
  constexpr std::uint32_t kLutLo = 0x3E3C3800u;  // 0.0, 0.5, 1.0, 1.5 high bytes
  constexpr std::uint32_t kLutHi = 0x46444240u;  // 2.0, 3.0, 4.0, 6.0 high bytes
  const std::uint32_t n0 = byte & 0xFu;
  const std::uint32_t n1 = (byte >> 4) & 0xFu;
  const std::uint32_t m0 = n0 & 7u;
  const std::uint32_t m1 = n1 & 7u;
  const std::uint32_t hb0 = __byte_perm((m0 < 4u) ? kLutLo : kLutHi, 0u, m0 & 3u);
  const std::uint32_t hb1 = __byte_perm((m1 < 4u) ? kLutLo : kLutHi, 0u, m1 & 3u);
  const std::uint32_t h0 = ((hb0 & 0xFFu) << 8) | ((n0 & 8u) << 12);
  const std::uint32_t h1 = ((hb1 & 0xFFu) << 8) | ((n1 & 8u) << 12);
  const std::uint32_t packed = h0 | (h1 << 16);
  return *reinterpret_cast<const __half2*>(&packed);
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127 exact subnormal
  return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

constexpr int kMxfp4SmemBlockStride = 17;  // Pad 16 -> 17 half2/block (gcd(17,32)=1 -> 0 bank conflicts!)

__device__ __forceinline__ uint4 ldg_stream_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

// Fast inner dot product: loads 16-byte uint4 (32 E2M1 nibbles), accumulates in FP16x2 (`__hfma2`)
// within the 32-element block, then scales in FP32 with exact UE8M0 power-of-2 exponent!
// Uses 17-half2 padded SMEM block stride to eliminate the 16-way shared memory bank conflict.
__device__ __forceinline__ float mxfp4_dot_row_h2(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    const __half2* __restrict__ sm_x2,
    int n_blocks,
    int lane) {
  float acc = 0.0f;
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = ldg_stream_u4(w4 + blk);
    const float scale = ue8m0_to_f32(__ldg(s_row + blk));
    const __half2* xb = sm_x2 + blk * kMxfp4SmemBlockStride;  // 16 half2 = 32 elements, padded to 17

    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    __half2 bacc0 = __float2half2_rn(0.0f);
    __half2 bacc1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      bacc0 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>(u & 0xFFu)), xb[wi * 4 + 0], bacc0);
      bacc1 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 8) & 0xFFu)), xb[wi * 4 + 1], bacc1);
      bacc0 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 16) & 0xFFu)), xb[wi * 4 + 2], bacc0);
      bacc1 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 24) & 0xFFu)), xb[wi * 4 + 3], bacc1);
    }
    const float2 s0 = __half22float2(bacc0);
    const float2 s1 = __half22float2(bacc1);
    acc = fmaf((s0.x + s0.y) + (s1.x + s1.y), scale, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

template <int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 1, bool ACCUM = false>
__global__ void mxfp4_gemv_smem_f32_kernel(
    const std::uint8_t* __restrict__ weights,
    const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[(i >> 4) * kMxfp4SmemBlockStride + (i & 15)] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::uint8_t* w_row = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
    const std::uint8_t* s_row = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
    const float val = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane);
    if (lane == 0) {
      if constexpr (ACCUM) y[row] += val;
      else y[row] = val;
    }
  }
}

template <int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 1>
__global__ void mxfp4_gate_up_swiglu_f32_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const std::uint8_t* __restrict__ w3_w,
    const std::uint8_t* __restrict__ w3_s,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    int M,
    int K,
    float swiglu_limit,
    float route_weight) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[(i >> 4) * kMxfp4SmemBlockStride + (i & 15)] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::size_t w_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
    const std::size_t s_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
    float g = mxfp4_dot_row_h2(w1_w + w_off, w1_s + s_off, sm_x2, n_blocks, lane);
    float u = mxfp4_dot_row_h2(w3_w + w_off, w3_s + s_off, sm_x2, n_blocks, lane);
    if (lane == 0) {
      if (swiglu_limit > 0.0f) {
        if (g > swiglu_limit) g = swiglu_limit;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
      }
      act_out[row] = (g / (1.0f + __expf(-g))) * u * route_weight;
    }
  }
}

inline std::size_t mxfp4_smem_bytes(int K) {
  return static_cast<std::size_t>(K >> 5) * static_cast<std::size_t>(kMxfp4SmemBlockStride) * sizeof(__half2);
}

inline void launch_mxfp4_gemv_f32(
    const std::uint8_t* weights,
    const std::uint8_t* scales,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  constexpr int kRowsPerWarp = 1;
  const int blocks = (M + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp);
  const std::size_t smem = mxfp4_smem_bytes(K);
  mxfp4_gemv_smem_f32_kernel<kWarps, kRowsPerWarp, false><<<blocks, kWarps * 32, smem, stream>>>(
      weights, scales, x, y, M, K);
}

inline void launch_mxfp4_gemv_add_f32(
    const std::uint8_t* weights,
    const std::uint8_t* scales,
    const float* x,
    float* y_accum,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  constexpr int kRowsPerWarp = 1;
  const int blocks = (M + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp);
  const std::size_t smem = mxfp4_smem_bytes(K);
  mxfp4_gemv_smem_f32_kernel<kWarps, kRowsPerWarp, true><<<blocks, kWarps * 32, smem, stream>>>(
      weights, scales, x, y_accum, M, K);
}

inline void launch_mxfp4_gate_up_swiglu_f32(
    const std::uint8_t* w1_w,
    const std::uint8_t* w1_s,
    const std::uint8_t* w3_w,
    const std::uint8_t* w3_s,
    const float* x,
    float* act_out,
    int M,
    int K,
    float swiglu_limit = 10.0f,
    float route_weight = 1.0f,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  constexpr int kRowsPerWarp = 1;
  const int blocks = (M + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp);
  const std::size_t smem = mxfp4_smem_bytes(K);
  mxfp4_gate_up_swiglu_f32_kernel<kWarps, kRowsPerWarp><<<blocks, kWarps * 32, smem, stream>>>(
      w1_w, w1_s, w3_w, w3_s, x, act_out, M, K, swiglu_limit, route_weight);
}

// ── Batched MXFP4 Slice Kernels (TB = 2..4 tokens sharing 1 weight read & 1 E2M1 unpack!) ────────
// Cuts Hot-MXFP4 VRAM traffic and E2M1 unpack instructions by 4x during K=128 batched prefill!
struct Mxfp4BatchSlice4 {
  int count = 0;
  int in_idx[4] = {0, 0, 0, 0};
  int out_idx[4] = {0, 0, 0, 0};
  float rw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
};

template <int TB>
__device__ __forceinline__ void mxfp4_dot_row_batch_h2(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    const __half2* __restrict__ sm_x2,  // [TB, n_blocks * kMxfp4SmemBlockStride]
    int tok_stride_h2,
    int n_blocks,
    int lane,
    float acc[TB]) {
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = ldg_stream_u4(w4 + blk);
    const float scale = ue8m0_to_f32(__ldg(s_row + blk));
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

    // Unpack all 16 E2M1 half2 weights ONCE and reuse across all TB tokens!
    __half2 w_h2[16];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      w_h2[wi * 4 + 0] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>(u & 0xFFu));
      w_h2[wi * 4 + 1] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 8) & 0xFFu));
      w_h2[wi * 4 + 2] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 16) & 0xFFu));
      w_h2[wi * 4 + 3] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 24) & 0xFFu));
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const __half2* xb = sm_x2 + static_cast<std::size_t>(t) * static_cast<std::size_t>(tok_stride_h2) +
                          blk * kMxfp4SmemBlockStride;
      __half2 bacc0 = __float2half2_rn(0.0f);
      __half2 bacc1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        bacc0 = __hfma2(w_h2[i + 0], xb[i + 0], bacc0);
        bacc1 = __hfma2(w_h2[i + 1], xb[i + 1], bacc1);
      }
      const float2 s0 = __half22float2(bacc0);
      const float2 s1 = __half22float2(bacc1);
      acc[t] = fmaf((s0.x + s0.y) + (s1.x + s1.y), scale, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 1, bool ACCUM = false>
__global__ void mxfp4_gemm_slice_f32_kernel(
    const std::uint8_t* __restrict__ weights,
    const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x_base,
    float* __restrict__ y_base,
    int M,
    int K,
    Mxfp4BatchSlice4 sl) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const int n_blocks = K >> 5;
  const int tok_stride_h2 = n_blocks * kMxfp4SmemBlockStride;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float2* x2 = reinterpret_cast<const float2*>(
        x_base + static_cast<std::size_t>(sl.in_idx[t]) * static_cast<std::size_t>(K));
    __half2* sm_t = sm_x2 + static_cast<std::size_t>(t) * static_cast<std::size_t>(tok_stride_h2);
    for (int i = tid; i < k2; i += kThreads) {
      sm_t[(i >> 4) * kMxfp4SmemBlockStride + (i & 15)] = __float22half2_rn(x2[i]);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::uint8_t* w_row = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
    const std::uint8_t* s_row = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
    float acc[TB];
    mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, tok_stride_h2, n_blocks, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        float* dst = y_base + static_cast<std::size_t>(sl.out_idx[t]) * static_cast<std::size_t>(M) + row;
        if constexpr (ACCUM) *dst += acc[t];
        else *dst = acc[t];
      }
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 1>
__global__ void mxfp4_gate_up_swiglu_slice_f32_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const std::uint8_t* __restrict__ w3_w,
    const std::uint8_t* __restrict__ w3_s,
    const float* __restrict__ x_base,
    float* __restrict__ act_base,
    int M,
    int K,
    float swiglu_limit,
    Mxfp4BatchSlice4 sl) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const int n_blocks = K >> 5;
  const int tok_stride_h2 = n_blocks * kMxfp4SmemBlockStride;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float2* x2 = reinterpret_cast<const float2*>(
        x_base + static_cast<std::size_t>(sl.in_idx[t]) * static_cast<std::size_t>(K));
    __half2* sm_t = sm_x2 + static_cast<std::size_t>(t) * static_cast<std::size_t>(tok_stride_h2);
    for (int i = tid; i < k2; i += kThreads) {
      sm_t[(i >> 4) * kMxfp4SmemBlockStride + (i & 15)] = __float22half2_rn(x2[i]);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::size_t w_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
    const std::size_t s_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
    float g_acc[TB], u_acc[TB];
    mxfp4_dot_row_batch_h2<TB>(w1_w + w_off, w1_s + s_off, sm_x2, tok_stride_h2, n_blocks, lane, g_acc);
    mxfp4_dot_row_batch_h2<TB>(w3_w + w_off, w3_s + s_off, sm_x2, tok_stride_h2, n_blocks, lane, u_acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        float g = g_acc[t];
        float u = u_acc[t];
        if (swiglu_limit > 0.0f) {
          if (g > swiglu_limit) g = swiglu_limit;
          if (u > swiglu_limit) u = swiglu_limit;
          if (u < -swiglu_limit) u = -swiglu_limit;
        }
        act_base[static_cast<std::size_t>(sl.out_idx[t]) * static_cast<std::size_t>(M) + row] =
            (g / (1.0f + __expf(-g))) * u * sl.rw[t];
      }
    }
  }
}

template <bool ACCUM>
inline void launch_mxfp4_gemm_slice_f32(
    const std::uint8_t* weights,
    const std::uint8_t* scales,
    const float* x_base,
    float* y_base,
    int M,
    int K,
    const Mxfp4BatchSlice4& sl,
    cudaStream_t stream = nullptr) {
  if (sl.count <= 0) return;
  if (sl.count == 1) {
    const float* xp = x_base + static_cast<std::size_t>(sl.in_idx[0]) * static_cast<std::size_t>(K);
    float* yp = y_base + static_cast<std::size_t>(sl.out_idx[0]) * static_cast<std::size_t>(M);
    if constexpr (ACCUM) launch_mxfp4_gemv_add_f32(weights, scales, xp, yp, M, K, stream);
    else launch_mxfp4_gemv_f32(weights, scales, xp, yp, M, K, stream);
    return;
  }
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(sl.count) * mxfp4_smem_bytes(K);
  switch (sl.count) {
    case 2:
      mxfp4_gemm_slice_f32_kernel<2, kWarps, 1, ACCUM><<<blocks, kWarps * 32, smem, stream>>>(
          weights, scales, x_base, y_base, M, K, sl);
      break;
    case 3:
      mxfp4_gemm_slice_f32_kernel<3, kWarps, 1, ACCUM><<<blocks, kWarps * 32, smem, stream>>>(
          weights, scales, x_base, y_base, M, K, sl);
      break;
    default:
      mxfp4_gemm_slice_f32_kernel<4, kWarps, 1, ACCUM><<<blocks, kWarps * 32, smem, stream>>>(
          weights, scales, x_base, y_base, M, K, sl);
      break;
  }
}

inline void launch_mxfp4_gate_up_swiglu_slice_f32(
    const std::uint8_t* w1_w,
    const std::uint8_t* w1_s,
    const std::uint8_t* w3_w,
    const std::uint8_t* w3_s,
    const float* x_base,
    float* act_base,
    int M,
    int K,
    float swiglu_limit,
    const Mxfp4BatchSlice4& sl,
    cudaStream_t stream = nullptr) {
  if (sl.count <= 0) return;
  if (sl.count == 1) {
    const float* xp = x_base + static_cast<std::size_t>(sl.in_idx[0]) * static_cast<std::size_t>(K);
    float* ap = act_base + static_cast<std::size_t>(sl.out_idx[0]) * static_cast<std::size_t>(M);
    launch_mxfp4_gate_up_swiglu_f32(w1_w, w1_s, w3_w, w3_s, xp, ap, M, K, swiglu_limit, sl.rw[0], stream);
    return;
  }
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(sl.count) * mxfp4_smem_bytes(K);
  switch (sl.count) {
    case 2:
      mxfp4_gate_up_swiglu_slice_f32_kernel<2, kWarps, 1><<<blocks, kWarps * 32, smem, stream>>>(
          w1_w, w1_s, w3_w, w3_s, x_base, act_base, M, K, swiglu_limit, sl);
      break;
    case 3:
      mxfp4_gate_up_swiglu_slice_f32_kernel<3, kWarps, 1><<<blocks, kWarps * 32, smem, stream>>>(
          w1_w, w1_s, w3_w, w3_s, x_base, act_base, M, K, swiglu_limit, sl);
      break;
    default:
      mxfp4_gate_up_swiglu_slice_f32_kernel<4, kWarps, 1><<<blocks, kWarps * 32, smem, stream>>>(
          w1_w, w1_s, w3_w, w3_s, x_base, act_base, M, K, swiglu_limit, sl);
      break;
  }
}

// ── High-Throughput MXFP4 -> FP16 Dequantizers for cuBLAS Tensor Core Prefill ───────────────────
__device__ __forceinline__ void mxfp4_dequant_row_to_fp16(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    __half2* __restrict__ out_h2,
    int n_blocks,
    int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = w4[blk];
    const float sc = ue8m0_to_f32(s_row[blk]);
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    uint4* dst4 = reinterpret_cast<uint4*>(out_h2 + (blk << 4));
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      auto scale_h2 = [&](__half2 v) -> std::uint32_t {
        const float2 f = __half22float2(v);
        const __half2 r = __floats2half2_rn(f.x * sc, f.y * sc);
        return *reinterpret_cast<const std::uint32_t*>(&r);
      };
      uint4 p;
      p.x = scale_h2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>(u & 0xFFu)));
      p.y = scale_h2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 8) & 0xFFu)));
      p.z = scale_h2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 16) & 0xFFu)));
      p.w = scale_h2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 24) & 0xFFu)));
      dst4[wi] = p;
    }
  }
}

template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_dequant_to_fp16_kernel(
    const std::uint8_t* __restrict__ weights,
    const std::uint8_t* __restrict__ scales,
    __half* __restrict__ out_fp16,
    int M,
    int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  __half2* dst = reinterpret_cast<__half2*>(out_fp16) + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  mxfp4_dequant_row_to_fp16(w_row, s_row, dst, n_blocks, lane);
}

template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_dequant_pair_to_fp16_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const std::uint8_t* __restrict__ w3_w,
    const std::uint8_t* __restrict__ w3_s,
    __half* __restrict__ out_w13_fp16,
    int M,
    int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;
  const int n_blocks = K >> 5;
  const std::size_t w_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::size_t s_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  __half2* out_h2 = reinterpret_cast<__half2*>(out_w13_fp16);
  mxfp4_dequant_row_to_fp16(
      w1_w + w_off, w1_s + s_off,
      out_h2 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1), n_blocks, lane);
  mxfp4_dequant_row_to_fp16(
      w3_w + w_off, w3_s + s_off,
      out_h2 + static_cast<std::size_t>(M + row) * static_cast<std::size_t>(K >> 1), n_blocks, lane);
}

inline void launch_mxfp4_dequant_to_fp16(
    const std::uint8_t* weights,
    const std::uint8_t* scales,
    __half* out_fp16,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  if (M <= 0) return;
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  mxfp4_dequant_to_fp16_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(weights, scales, out_fp16, M, K);
}

inline void launch_mxfp4_dequant_pair_to_fp16(
    const std::uint8_t* w1_w,
    const std::uint8_t* w1_s,
    const std::uint8_t* w3_w,
    const std::uint8_t* w3_s,
    __half* out_w13_fp16,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  if (M <= 0) return;
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  mxfp4_dequant_pair_to_fp16_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
      w1_w, w1_s, w3_w, w3_s, out_w13_fp16, M, K);
}

#endif  // __CUDACC__

}  // namespace whalord::kernels
