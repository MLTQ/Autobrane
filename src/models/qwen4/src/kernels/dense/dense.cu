#include "kernels/dense/dense.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4.cuh"
#include "kernels/gr/gr.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qwunner::kernels {
namespace {

int current_device_sm() {
  static int s_sm[16] = {};
  int dev = 0;
  QWUNNER_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16 && s_sm[dev] != 0) return s_sm[dev];
  int maj = 0, min = 0;
  QWUNNER_CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
  QWUNNER_CUDA_CHECK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev));
  const int sm = maj * 10 + min;
  if (dev >= 0 && dev < 16) s_sm[dev] = sm;
  return sm;
}

void check_cublas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(int(st)));
  }
}

constexpr int kGemvWarps = 8;

// Specialized T=1 BF16 GEMV with intra-CTA warp K-split (WarpsPerRow = 1 or 4) and L2 streaming hints.
template <bool OutF32, int WarpsPerRow>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_bf16_t1_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                        void* __restrict__ out, int N, int K) {
  constexpr int kRowsPerBlock = kGemvWarps / WarpsPerRow;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / WarpsPerRow;
  const int sub_warp = warp - local_row * WarpsPerRow;
  const int row = blockIdx.x * kRowsPerBlock + local_row;
  if (row >= N) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const __nv_bfloat16* wrow = w + static_cast<std::int64_t>(row) * K;
  float acc = 0.f;

  const int vec_k = K >> 3;  // 8 BF16 = 16 bytes
  const uint4* wv = reinterpret_cast<const uint4*>(wrow);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const int tid_k = sub_warp * 32 + lane;
  const int stride_k = WarpsPerRow * 32;
  for (int i = tid_k; i < vec_k; i += stride_k) {
    const uint4 wp = ldg_stream_u4(wv + i, pol);
    const uint4 xp = xv[i];
    const float2 w0 = bf16x2_to_float2(wp.x), x0 = bf16x2_to_float2(xp.x);
    const float2 w1 = bf16x2_to_float2(wp.y), x1 = bf16x2_to_float2(xp.y);
    const float2 w2 = bf16x2_to_float2(wp.z), x2 = bf16x2_to_float2(xp.z);
    const float2 w3 = bf16x2_to_float2(wp.w), x3 = bf16x2_to_float2(xp.w);
    acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
    acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
    acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
    acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
  }
  for (int c = (vec_k << 3) + tid_k; c < K; c += stride_k) {
    acc = fmaf(__bfloat162float(wrow[c]), __bfloat162float(x[c]), acc);
  }
  acc = warp_sum(acc);
  if constexpr (WarpsPerRow == 1) {
    if (lane == 0) {
      if constexpr (OutF32) static_cast<float*>(out)[row] = acc;
      else static_cast<__nv_bfloat16*>(out)[row] = __float2bfloat16_rn(acc);
    }
  } else {
    __shared__ float smem[kRowsPerBlock][WarpsPerRow];
    if (lane == 0) smem[local_row][sub_warp] = acc;
    __syncthreads();
    if (sub_warp == 0 && lane == 0) {
      float s = 0.f;
#pragma unroll
      for (int sw = 0; sw < WarpsPerRow; ++sw) s += smem[local_row][sw];
      if constexpr (OutF32) static_cast<float*>(out)[row] = s;
      else static_cast<__nv_bfloat16*>(out)[row] = __float2bfloat16_rn(s);
    }
  }
}

// Warp-per-row streaming GEMV for 2 <= T <= 8 (BF16 weights, specialized on exact T!).
template <bool OutF32, int TN>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                     void* __restrict__ out, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kGemvWarps + warp;
  if (row >= N) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const __nv_bfloat16* wrow = w + static_cast<std::int64_t>(row) * K;
  float acc[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) acc[t] = 0.f;

  const int vec_k = K >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(wrow);
  for (int i = lane; i < vec_k; i += 32) {
    const uint4 wp = ldg_stream_u4(wv + i, pol);
    const float2 w0 = bf16x2_to_float2(wp.x);
    const float2 w1 = bf16x2_to_float2(wp.y);
    const float2 w2 = bf16x2_to_float2(wp.z);
    const float2 w3 = bf16x2_to_float2(wp.w);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      const uint4 xp = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K)[i];
      const float2 x0 = bf16x2_to_float2(xp.x);
      const float2 x1 = bf16x2_to_float2(xp.y);
      const float2 x2 = bf16x2_to_float2(xp.z);
      const float2 x3 = bf16x2_to_float2(xp.w);
      acc[t] = fmaf(w0.x, x0.x, acc[t]); acc[t] = fmaf(w0.y, x0.y, acc[t]);
      acc[t] = fmaf(w1.x, x1.x, acc[t]); acc[t] = fmaf(w1.y, x1.y, acc[t]);
      acc[t] = fmaf(w2.x, x2.x, acc[t]); acc[t] = fmaf(w2.y, x2.y, acc[t]);
      acc[t] = fmaf(w3.x, x3.x, acc[t]); acc[t] = fmaf(w3.y, x3.y, acc[t]);
    }
  }
  for (int c = (vec_k << 3) + lane; c < K; c += 32) {
    const float wf = __bfloat162float(wrow[c]);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      acc[t] = fmaf(wf, __bfloat162float(x[static_cast<std::int64_t>(t) * K + c]), acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0) {
      if constexpr (OutF32) {
        static_cast<float*>(out)[static_cast<std::int64_t>(t) * N + row] = s;
      } else {
        static_cast<__nv_bfloat16*>(out)[static_cast<std::int64_t>(t) * N + row] =
            __float2bfloat16_rn(s);
      }
    }
  }
}

// Helper: dot 16 FP8 weights (uint4) against 16 BF16 activations (2 x uint4) into FP32 acc.
__device__ __forceinline__ float dot16_fp8_bf16(uint4 wp, uint4 xa, uint4 xb, float acc) {
  const float2 w0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x & 0xFFFFu));
  const float2 w1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x >> 16));
  const float2 w2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y & 0xFFFFu));
  const float2 w3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y >> 16));
  const float2 w4 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z & 0xFFFFu));
  const float2 w5 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z >> 16));
  const float2 w6 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w & 0xFFFFu));
  const float2 w7 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w >> 16));

  const float2 x0 = bf16x2_to_float2(xa.x), x1 = bf16x2_to_float2(xa.y);
  const float2 x2 = bf16x2_to_float2(xa.z), x3 = bf16x2_to_float2(xa.w);
  const float2 x4 = bf16x2_to_float2(xb.x), x5 = bf16x2_to_float2(xb.y);
  const float2 x6 = bf16x2_to_float2(xb.z), x7 = bf16x2_to_float2(xb.w);

  acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
  acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
  acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
  acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
  acc = fmaf(w4.x, x4.x, acc); acc = fmaf(w4.y, x4.y, acc);
  acc = fmaf(w5.x, x5.x, acc); acc = fmaf(w5.y, x5.y, acc);
  acc = fmaf(w6.x, x6.x, acc); acc = fmaf(w6.y, x6.y, acc);
  acc = fmaf(w7.x, x7.x, acc); acc = fmaf(w7.y, x7.y, acc);
  return acc;
}

// Ada sm_89 optimized T=1 row-scaled FP8 GEMV: 16B vectorized L2::evict_first loads + warp K-split.
template <bool OutF32, int WarpsPerRow>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_fp8_t1_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w,
                       const float* __restrict__ scales, void* __restrict__ out, int N, int K) {
  constexpr int kRowsPerBlock = kGemvWarps / WarpsPerRow;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / WarpsPerRow;
  const int sub_warp = warp - local_row * WarpsPerRow;
  const int row = blockIdx.x * kRowsPerBlock + local_row;
  if (row >= N) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const std::uint8_t* wrow = w + static_cast<std::int64_t>(row) * K;
  const float scale = scales[row];
  float acc = 0.f;

  const int tid_k = sub_warp * 32 + lane;
  const int stride_k = WarpsPerRow * 32;
  if (K <= 512 && WarpsPerRow == 1 && (K & 7) == 0) {
    // Keep all 32 warp lanes 100% active when K=256 (gr.up!) or K=512 (shared_down!): 8B (uint2) per lane.
    const int vec8_k = K >> 3;
    const uint2* wv = reinterpret_cast<const uint2*>(wrow);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = lane; i < vec8_k; i += 32) {
      const uint2 wp = ldg_stream_u2(wv + i, pol);
      const uint4 xp = xv[i];
      const float2 w0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x & 0xFFFFu));
      const float2 w1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x >> 16));
      const float2 w2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y & 0xFFFFu));
      const float2 w3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y >> 16));
      const float2 x0 = bf16x2_to_float2(xp.x), x1 = bf16x2_to_float2(xp.y);
      const float2 x2 = bf16x2_to_float2(xp.z), x3 = bf16x2_to_float2(xp.w);
      acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
      acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
      acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
      acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
  } else {
    const int vec16_k = K >> 4;  // 16 FP8 bytes = uint4
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = tid_k; i < vec16_k; i += stride_k) {
      const uint4 wp = ldg_stream_u4(wv + i, pol);
      const uint4 xa = xv[2 * i];
      const uint4 xb = xv[2 * i + 1];
      acc = dot16_fp8_bf16(wp, xa, xb, acc);
    }
    for (int c = (vec16_k << 4) + tid_k; c < K; c += stride_k) {
      acc = fmaf(fp8_e4m3_to_float(wrow[c]), __bfloat162float(x[c]), acc);
    }
  }
  acc = warp_sum(acc);
  if constexpr (WarpsPerRow == 1) {
    if (lane == 0) {
      const float s = acc * scale;
      if constexpr (OutF32) static_cast<float*>(out)[row] = s;
      else static_cast<__nv_bfloat16*>(out)[row] = __float2bfloat16_rn(s);
    }
  } else {
    __shared__ float smem[kRowsPerBlock][WarpsPerRow];
    if (lane == 0) smem[local_row][sub_warp] = acc;
    __syncthreads();
    if (sub_warp == 0 && lane == 0) {
      float s = 0.f;
#pragma unroll
      for (int sw = 0; sw < WarpsPerRow; ++sw) s += smem[local_row][sw];
      s *= scale;
      if constexpr (OutF32) static_cast<float*>(out)[row] = s;
      else static_cast<__nv_bfloat16*>(out)[row] = __float2bfloat16_rn(s);
    }
  }
}

// Ada sm_89 optimized 2 <= T <= 8 row-scaled FP8 GEMV: 16B weight loads shared across all TN tokens!
template <bool OutF32, int TN>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_fp8_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w,
                    const float* __restrict__ scales, void* __restrict__ out, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kGemvWarps + warp;
  if (row >= N) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const std::uint8_t* wrow = w + static_cast<std::int64_t>(row) * K;
  const float scale = scales[row];
  float acc[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) acc[t] = 0.f;

  const int vec16_k = K >> 4;  // 16 FP8 bytes = uint4
  const uint4* wv = reinterpret_cast<const uint4*>(wrow);
  for (int i = lane; i < vec16_k; i += 32) {
    const uint4 wp = ldg_stream_u4(wv + i, pol);
    const float2 w0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x & 0xFFFFu));
    const float2 w1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x >> 16));
    const float2 w2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y & 0xFFFFu));
    const float2 w3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y >> 16));
    const float2 w4 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z & 0xFFFFu));
    const float2 w5 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z >> 16));
    const float2 w6 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w & 0xFFFFu));
    const float2 w7 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w >> 16));
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
      const uint4 xa = xv[2 * i];
      const uint4 xb = xv[2 * i + 1];
      const float2 x0 = bf16x2_to_float2(xa.x), x1 = bf16x2_to_float2(xa.y);
      const float2 x2 = bf16x2_to_float2(xa.z), x3 = bf16x2_to_float2(xa.w);
      const float2 x4 = bf16x2_to_float2(xb.x), x5 = bf16x2_to_float2(xb.y);
      const float2 x6 = bf16x2_to_float2(xb.z), x7 = bf16x2_to_float2(xb.w);
      acc[t] = fmaf(w0.x, x0.x, acc[t]); acc[t] = fmaf(w0.y, x0.y, acc[t]);
      acc[t] = fmaf(w1.x, x1.x, acc[t]); acc[t] = fmaf(w1.y, x1.y, acc[t]);
      acc[t] = fmaf(w2.x, x2.x, acc[t]); acc[t] = fmaf(w2.y, x2.y, acc[t]);
      acc[t] = fmaf(w3.x, x3.x, acc[t]); acc[t] = fmaf(w3.y, x3.y, acc[t]);
      acc[t] = fmaf(w4.x, x4.x, acc[t]); acc[t] = fmaf(w4.y, x4.y, acc[t]);
      acc[t] = fmaf(w5.x, x5.x, acc[t]); acc[t] = fmaf(w5.y, x5.y, acc[t]);
      acc[t] = fmaf(w6.x, x6.x, acc[t]); acc[t] = fmaf(w6.y, x6.y, acc[t]);
      acc[t] = fmaf(w7.x, x7.x, acc[t]); acc[t] = fmaf(w7.y, x7.y, acc[t]);
    }
  }
  for (int c = (vec16_k << 4) + lane; c < K; c += 32) {
    const float wf = fp8_e4m3_to_float(wrow[c]);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      acc[t] = fmaf(wf, __bfloat162float(x[static_cast<std::int64_t>(t) * K + c]), acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    const float s = warp_sum(acc[t]) * scale;
    if (lane == 0) {
      if constexpr (OutF32) {
        static_cast<float*>(out)[static_cast<std::int64_t>(t) * N + row] = s;
      } else {
        static_cast<__nv_bfloat16*>(out)[static_cast<std::int64_t>(t) * N + row] =
            __float2bfloat16_rn(s);
      }
    }
  }
}

// Software-pipelined 2-row-per-warp FP8 decode SIMT (T=1..8, K % 16 == 0).
// Halves activation traffic vs 1-row/warp, streams uint4 activation chunks for T >= 5 to avoid
// register pressure, pipelines next 16B weight loads ahead of FMAs, and uses warp_sum2/warp_sum4.
template <bool OutF32, int TN>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_fp8_simt_2row_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint8_t* __restrict__ w,
                              const float* __restrict__ scales, void* __restrict__ out, int N,
                              int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * kGemvWarps + warp) * 2;
  if (row0 >= N) return;
  const int row1 = row0 + 1;
  const bool has_row1 = (row1 < N);

  const std::uint64_t pol = l2_evict_first_policy();
  const int vec16_k = K >> 4;
  const uint4* wv0 = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row0) * K);
  const uint4* wv1 =
      has_row1 ? reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row1) * K) : wv0;

  float acc[2][TN];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[r][t] = 0.f;
  }

  auto unpack_lo8 = [](uint4 wp, float2 (&wf)[4]) {
    wf[0] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x & 0xFFFFu));
    wf[1] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x >> 16));
    wf[2] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y & 0xFFFFu));
    wf[3] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y >> 16));
  };
  auto unpack_hi8 = [](uint4 wp, float2 (&wf)[4]) {
    wf[0] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z & 0xFFFFu));
    wf[1] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z >> 16));
    wf[2] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w & 0xFFFFu));
    wf[3] = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w >> 16));
  };

  if (lane < vec16_k) {
    uint4 w_cur0 = ldg_stream_u4(wv0 + lane, pol);
    uint4 w_cur1 = has_row1 ? ldg_stream_u4(wv1 + lane, pol) : make_uint4(0, 0, 0, 0);

    for (int i = lane; i < vec16_k; i += 32) {
      uint4 w_nxt0{}, w_nxt1{};
      const int ni = i + 32;
      if (ni < vec16_k) {
        w_nxt0 = ldg_stream_u4(wv0 + ni, pol);
        if (has_row1) w_nxt1 = ldg_stream_u4(wv1 + ni, pol);
      }

      if constexpr (TN >= 5) {
        // Stream activations in 8-element uint4 chunks to halve live activation registers.
        float2 w0[4], w1[4];
        unpack_lo8(w_cur0, w0);
        unpack_lo8(w_cur1, w1);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
          const uint4 xa =
              reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K)[2 * i];
          const float2 x0 = bf16x2_to_float2(xa.x), x1 = bf16x2_to_float2(xa.y);
          const float2 x2 = bf16x2_to_float2(xa.z), x3 = bf16x2_to_float2(xa.w);
          acc[0][t] = fmaf(w0[0].x, x0.x, acc[0][t]); acc[0][t] = fmaf(w0[0].y, x0.y, acc[0][t]);
          acc[0][t] = fmaf(w0[1].x, x1.x, acc[0][t]); acc[0][t] = fmaf(w0[1].y, x1.y, acc[0][t]);
          acc[0][t] = fmaf(w0[2].x, x2.x, acc[0][t]); acc[0][t] = fmaf(w0[2].y, x2.y, acc[0][t]);
          acc[0][t] = fmaf(w0[3].x, x3.x, acc[0][t]); acc[0][t] = fmaf(w0[3].y, x3.y, acc[0][t]);
          acc[1][t] = fmaf(w1[0].x, x0.x, acc[1][t]); acc[1][t] = fmaf(w1[0].y, x0.y, acc[1][t]);
          acc[1][t] = fmaf(w1[1].x, x1.x, acc[1][t]); acc[1][t] = fmaf(w1[1].y, x1.y, acc[1][t]);
          acc[1][t] = fmaf(w1[2].x, x2.x, acc[1][t]); acc[1][t] = fmaf(w1[2].y, x2.y, acc[1][t]);
          acc[1][t] = fmaf(w1[3].x, x3.x, acc[1][t]); acc[1][t] = fmaf(w1[3].y, x3.y, acc[1][t]);
        }
        unpack_hi8(w_cur0, w0);
        unpack_hi8(w_cur1, w1);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
          const uint4 xb =
              reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K)[2 * i + 1];
          const float2 x4 = bf16x2_to_float2(xb.x), x5 = bf16x2_to_float2(xb.y);
          const float2 x6 = bf16x2_to_float2(xb.z), x7 = bf16x2_to_float2(xb.w);
          acc[0][t] = fmaf(w0[0].x, x4.x, acc[0][t]); acc[0][t] = fmaf(w0[0].y, x4.y, acc[0][t]);
          acc[0][t] = fmaf(w0[1].x, x5.x, acc[0][t]); acc[0][t] = fmaf(w0[1].y, x5.y, acc[0][t]);
          acc[0][t] = fmaf(w0[2].x, x6.x, acc[0][t]); acc[0][t] = fmaf(w0[2].y, x6.y, acc[0][t]);
          acc[0][t] = fmaf(w0[3].x, x7.x, acc[0][t]); acc[0][t] = fmaf(w0[3].y, x7.y, acc[0][t]);
          acc[1][t] = fmaf(w1[0].x, x4.x, acc[1][t]); acc[1][t] = fmaf(w1[0].y, x4.y, acc[1][t]);
          acc[1][t] = fmaf(w1[1].x, x5.x, acc[1][t]); acc[1][t] = fmaf(w1[1].y, x5.y, acc[1][t]);
          acc[1][t] = fmaf(w1[2].x, x6.x, acc[1][t]); acc[1][t] = fmaf(w1[2].y, x6.y, acc[1][t]);
          acc[1][t] = fmaf(w1[3].x, x7.x, acc[1][t]); acc[1][t] = fmaf(w1[3].y, x7.y, acc[1][t]);
        }
      } else {
        float2 w0a[4], w0b[4], w1a[4], w1b[4];
        unpack_lo8(w_cur0, w0a);
        unpack_hi8(w_cur0, w0b);
        unpack_lo8(w_cur1, w1a);
        unpack_hi8(w_cur1, w1b);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
          const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
          const uint4 xa = xv[2 * i];
          const uint4 xb = xv[2 * i + 1];
          const float2 x0 = bf16x2_to_float2(xa.x), x1 = bf16x2_to_float2(xa.y);
          const float2 x2 = bf16x2_to_float2(xa.z), x3 = bf16x2_to_float2(xa.w);
          const float2 x4 = bf16x2_to_float2(xb.x), x5 = bf16x2_to_float2(xb.y);
          const float2 x6 = bf16x2_to_float2(xb.z), x7 = bf16x2_to_float2(xb.w);
          acc[0][t] = fmaf(w0a[0].x, x0.x, acc[0][t]); acc[0][t] = fmaf(w0a[0].y, x0.y, acc[0][t]);
          acc[0][t] = fmaf(w0a[1].x, x1.x, acc[0][t]); acc[0][t] = fmaf(w0a[1].y, x1.y, acc[0][t]);
          acc[0][t] = fmaf(w0a[2].x, x2.x, acc[0][t]); acc[0][t] = fmaf(w0a[2].y, x2.y, acc[0][t]);
          acc[0][t] = fmaf(w0a[3].x, x3.x, acc[0][t]); acc[0][t] = fmaf(w0a[3].y, x3.y, acc[0][t]);
          acc[0][t] = fmaf(w0b[0].x, x4.x, acc[0][t]); acc[0][t] = fmaf(w0b[0].y, x4.y, acc[0][t]);
          acc[0][t] = fmaf(w0b[1].x, x5.x, acc[0][t]); acc[0][t] = fmaf(w0b[1].y, x5.y, acc[0][t]);
          acc[0][t] = fmaf(w0b[2].x, x6.x, acc[0][t]); acc[0][t] = fmaf(w0b[2].y, x6.y, acc[0][t]);
          acc[0][t] = fmaf(w0b[3].x, x7.x, acc[0][t]); acc[0][t] = fmaf(w0b[3].y, x7.y, acc[0][t]);

          acc[1][t] = fmaf(w1a[0].x, x0.x, acc[1][t]); acc[1][t] = fmaf(w1a[0].y, x0.y, acc[1][t]);
          acc[1][t] = fmaf(w1a[1].x, x1.x, acc[1][t]); acc[1][t] = fmaf(w1a[1].y, x1.y, acc[1][t]);
          acc[1][t] = fmaf(w1a[2].x, x2.x, acc[1][t]); acc[1][t] = fmaf(w1a[2].y, x2.y, acc[1][t]);
          acc[1][t] = fmaf(w1a[3].x, x3.x, acc[1][t]); acc[1][t] = fmaf(w1a[3].y, x3.y, acc[1][t]);
          acc[1][t] = fmaf(w1b[0].x, x4.x, acc[1][t]); acc[1][t] = fmaf(w1b[0].y, x4.y, acc[1][t]);
          acc[1][t] = fmaf(w1b[1].x, x5.x, acc[1][t]); acc[1][t] = fmaf(w1b[1].y, x5.y, acc[1][t]);
          acc[1][t] = fmaf(w1b[2].x, x6.x, acc[1][t]); acc[1][t] = fmaf(w1b[2].y, x6.y, acc[1][t]);
          acc[1][t] = fmaf(w1b[3].x, x7.x, acc[1][t]); acc[1][t] = fmaf(w1b[3].y, x7.y, acc[1][t]);
        }
      }

      w_cur0 = w_nxt0;
      w_cur1 = w_nxt1;
    }
  }

  const float s0 = scales[row0];
  const float s1 = has_row1 ? scales[row1] : 0.f;
  auto store_pair = [&](int t, float v0, float v1) {
    if (lane == 0) {
      const float o0 = v0 * s0;
      const float o1 = v1 * s1;
      if constexpr (OutF32) {
        auto* op = static_cast<float*>(out) + static_cast<std::int64_t>(t) * N;
        op[row0] = o0;
        if (has_row1) op[row1] = o1;
      } else {
        auto* op = static_cast<__nv_bfloat16*>(out) + static_cast<std::int64_t>(t) * N;
        op[row0] = __float2bfloat16_rn(o0);
        if (has_row1) op[row1] = __float2bfloat16_rn(o1);
      }
    }
  };

  if constexpr ((TN & 1) == 0) {
#pragma unroll
    for (int t = 0; t < TN; t += 2) {
      warp_sum4(acc[0][t], acc[1][t], acc[0][t + 1], acc[1][t + 1]);
      store_pair(t, acc[0][t], acc[1][t]);
      store_pair(t + 1, acc[0][t + 1], acc[1][t + 1]);
    }
  } else {
#pragma unroll
    for (int t = 0; t + 1 < TN; t += 2) {
      warp_sum4(acc[0][t], acc[1][t], acc[0][t + 1], acc[1][t + 1]);
      store_pair(t, acc[0][t], acc[1][t]);
      store_pair(t + 1, acc[0][t + 1], acc[1][t + 1]);
    }
    warp_sum2(acc[0][TN - 1], acc[1][TN - 1]);
    store_pair(TN - 1, acc[0][TN - 1], acc[1][TN - 1]);
  }
}

// Small-N K-split FP8 GEMV for 2 <= T <= 8 (e.g. moe.router N=256, gr.down N=256):
// uses WarpsPerRow=4 so N=256 launches 128 CTAs instead of 16, saturating all 128 SMs on sm_89!
template <bool OutF32, int TN, int WarpsPerRow, bool GrSiluQuarter = false>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_fp8_ksplit_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w,
                           const float* __restrict__ scales, void* __restrict__ out, int N, int K) {
  constexpr int kRowsPerBlock = kGemvWarps / WarpsPerRow;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / WarpsPerRow;
  const int sub_warp = warp - local_row * WarpsPerRow;
  const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + local_row;
  if (row >= N) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const int vec16_k = K >> 4;
  const uint4* wv = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * K);
  const int tid_k = sub_warp * 32 + lane;
  const int stride_k = WarpsPerRow * 32;

  float acc[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) acc[t] = 0.f;

  for (int i = tid_k; i < vec16_k; i += stride_k) {
    const uint4 wp = ldg_stream_u4(wv + i, pol);
    const float2 w0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x & 0xFFFFu));
    const float2 w1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x >> 16));
    const float2 w2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y & 0xFFFFu));
    const float2 w3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y >> 16));
    const float2 w4 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z & 0xFFFFu));
    const float2 w5 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.z >> 16));
    const float2 w6 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w & 0xFFFFu));
    const float2 w7 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.w >> 16));
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
      const uint4 xa = xv[2 * i];
      const uint4 xb = xv[2 * i + 1];
      const float2 x0 = bf16x2_to_float2(xa.x), x1 = bf16x2_to_float2(xa.y);
      const float2 x2 = bf16x2_to_float2(xa.z), x3 = bf16x2_to_float2(xa.w);
      const float2 x4 = bf16x2_to_float2(xb.x), x5 = bf16x2_to_float2(xb.y);
      const float2 x6 = bf16x2_to_float2(xb.z), x7 = bf16x2_to_float2(xb.w);
      acc[t] = fmaf(w0.x, x0.x, acc[t]); acc[t] = fmaf(w0.y, x0.y, acc[t]);
      acc[t] = fmaf(w1.x, x1.x, acc[t]); acc[t] = fmaf(w1.y, x1.y, acc[t]);
      acc[t] = fmaf(w2.x, x2.x, acc[t]); acc[t] = fmaf(w2.y, x2.y, acc[t]);
      acc[t] = fmaf(w3.x, x3.x, acc[t]); acc[t] = fmaf(w3.y, x3.y, acc[t]);
      acc[t] = fmaf(w4.x, x4.x, acc[t]); acc[t] = fmaf(w4.y, x4.y, acc[t]);
      acc[t] = fmaf(w5.x, x5.x, acc[t]); acc[t] = fmaf(w5.y, x5.y, acc[t]);
      acc[t] = fmaf(w6.x, x6.x, acc[t]); acc[t] = fmaf(w6.y, x6.y, acc[t]);
      acc[t] = fmaf(w7.x, x7.x, acc[t]); acc[t] = fmaf(w7.y, x7.y, acc[t]);
    }
  }

  __shared__ float smem[kRowsPerBlock][WarpsPerRow][TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0) smem[local_row][sub_warp][t] = s;
  }
  __syncthreads();

  if (sub_warp == 0 && lane == 0) {
    const float scale = scales[row];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      float s = 0.f;
#pragma unroll
      for (int sw = 0; sw < WarpsPerRow; ++sw) s += smem[local_row][sw][t];
      s *= scale;
      if constexpr (GrSiluQuarter) {
        static_cast<__nv_bfloat16*>(out)[static_cast<std::int64_t>(t) * N + row] =
            __float2bfloat16_rn(silu_f(s * 0.25f));
      } else if constexpr (OutF32) {
        static_cast<float*>(out)[static_cast<std::int64_t>(t) * N + row] = s;
      } else {
        static_cast<__nv_bfloat16*>(out)[static_cast<std::int64_t>(t) * N + row] =
            __float2bfloat16_rn(s);
      }
    }
  }
}

// Fused GR up-projection (FP8_ROW [streams*H, K]) + sigmoid stream mix -> BF16 [T, H].
// Uses uint2 (8B) weight loads when K <= 512 so all 32 warp lanes stay 100% active at K=256!
template <int TN>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_fp8_gr_up_mix_kernel(const __nv_bfloat16* __restrict__ r,
                              const __nv_bfloat16* __restrict__ Xn,
                              const std::uint8_t* __restrict__ w,
                              const float* __restrict__ scales, int hidden, int streams, int K,
                              __nv_bfloat16* __restrict__ mix_out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
  if (d >= hidden) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const int vec8_k = K >> 3;  // 8 FP8 bytes = uint2, 8 BF16 activations = uint4
  float mix_sum[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) mix_sum[t] = 0.f;

  for (int s = 0; s < streams; ++s) {
    const int row = s * hidden + d;
    const uint2* wv = reinterpret_cast<const uint2*>(w + static_cast<std::int64_t>(row) * K);
    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.f;

    for (int i = lane; i < vec8_k; i += 32) {
      const uint2 wp = ldg_stream_u2(wv + i, pol);
      const float2 w0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x & 0xFFFFu));
      const float2 w1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.x >> 16));
      const float2 w2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y & 0xFFFFu));
      const float2 w3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wp.y >> 16));
#pragma unroll
      for (int t = 0; t < TN; ++t) {
        const uint4 xp = reinterpret_cast<const uint4*>(r + static_cast<std::int64_t>(t) * K)[i];
        const float2 x0 = bf16x2_to_float2(xp.x), x1 = bf16x2_to_float2(xp.y);
        const float2 x2 = bf16x2_to_float2(xp.z), x3 = bf16x2_to_float2(xp.w);
        acc[t] = fmaf(w0.x, x0.x, acc[t]); acc[t] = fmaf(w0.y, x0.y, acc[t]);
        acc[t] = fmaf(w1.x, x1.x, acc[t]); acc[t] = fmaf(w1.y, x1.y, acc[t]);
        acc[t] = fmaf(w2.x, x2.x, acc[t]); acc[t] = fmaf(w2.y, x2.y, acc[t]);
        acc[t] = fmaf(w3.x, x3.x, acc[t]); acc[t] = fmaf(w3.y, x3.y, acc[t]);
      }
    }

    const float sc = scales[row];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      const float u = warp_sum(acc[t]) * sc;
      if (lane == 0) {
        const std::int64_t xn_off =
            (static_cast<std::int64_t>(t) * streams + s) * hidden + d;
        mix_sum[t] = fmaf(sigmoid_f(u), __bfloat162float(Xn[xn_off]), mix_sum[t]);
      }
    }
  }

  if (lane == 0) {
    const float inv_s = 1.0f / static_cast<float>(streams);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      mix_out[static_cast<std::int64_t>(t) * hidden + d] =
          __float2bfloat16_rn(mix_sum[t] * inv_s);
    }
  }
}

// Fused gate_up FP8_ROW GEMV + SwiGLU -> BF16 [T, inter] (reads x ONCE for both gate & up rows!).
template <int TN, int WarpsPerRow>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_fp8_gate_up_swiglu_kernel(const __nv_bfloat16* __restrict__ x,
                                   const std::uint8_t* __restrict__ w,
                                   const float* __restrict__ scales, int inter, int K,
                                   __nv_bfloat16* __restrict__ out) {
  constexpr int kRowsPerBlock = kGemvWarps / WarpsPerRow;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / WarpsPerRow;
  const int sub_warp = warp - local_row * WarpsPerRow;
  const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + local_row;
  if (row >= inter) return;

  const std::uint64_t pol = l2_evict_first_policy();
  const int vec16_k = K >> 4;
  const uint4* wv_g = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * K);
  const uint4* wv_u =
      reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row + inter) * K);
  const int tid_k = sub_warp * 32 + lane;
  const int stride_k = WarpsPerRow * 32;

  float acc_g[TN], acc_u[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    acc_g[t] = 0.f;
    acc_u[t] = 0.f;
  }

  for (int i = tid_k; i < vec16_k; i += stride_k) {
    const uint4 wg = ldg_stream_u4(wv_g + i, pol);
    const uint4 wu = ldg_stream_u4(wv_u + i, pol);
    const float2 g0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.x & 0xFFFFu));
    const float2 g1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.x >> 16));
    const float2 g2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.y & 0xFFFFu));
    const float2 g3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.y >> 16));
    const float2 g4 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.z & 0xFFFFu));
    const float2 g5 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.z >> 16));
    const float2 g6 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.w & 0xFFFFu));
    const float2 g7 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wg.w >> 16));

    const float2 u0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.x & 0xFFFFu));
    const float2 u1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.x >> 16));
    const float2 u2 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.y & 0xFFFFu));
    const float2 u3 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.y >> 16));
    const float2 u4 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.z & 0xFFFFu));
    const float2 u5 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.z >> 16));
    const float2 u6 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.w & 0xFFFFu));
    const float2 u7 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(wu.w >> 16));

#pragma unroll
    for (int t = 0; t < TN; ++t) {
      const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
      const uint4 xa = xv[2 * i];
      const uint4 xb = xv[2 * i + 1];
      const float2 x0 = bf16x2_to_float2(xa.x), x1 = bf16x2_to_float2(xa.y);
      const float2 x2 = bf16x2_to_float2(xa.z), x3 = bf16x2_to_float2(xa.w);
      const float2 x4 = bf16x2_to_float2(xb.x), x5 = bf16x2_to_float2(xb.y);
      const float2 x6 = bf16x2_to_float2(xb.z), x7 = bf16x2_to_float2(xb.w);
      acc_g[t] = fmaf(g0.x, x0.x, acc_g[t]); acc_g[t] = fmaf(g0.y, x0.y, acc_g[t]);
      acc_g[t] = fmaf(g1.x, x1.x, acc_g[t]); acc_g[t] = fmaf(g1.y, x1.y, acc_g[t]);
      acc_g[t] = fmaf(g2.x, x2.x, acc_g[t]); acc_g[t] = fmaf(g2.y, x2.y, acc_g[t]);
      acc_g[t] = fmaf(g3.x, x3.x, acc_g[t]); acc_g[t] = fmaf(g3.y, x3.y, acc_g[t]);
      acc_g[t] = fmaf(g4.x, x4.x, acc_g[t]); acc_g[t] = fmaf(g4.y, x4.y, acc_g[t]);
      acc_g[t] = fmaf(g5.x, x5.x, acc_g[t]); acc_g[t] = fmaf(g5.y, x5.y, acc_g[t]);
      acc_g[t] = fmaf(g6.x, x6.x, acc_g[t]); acc_g[t] = fmaf(g6.y, x6.y, acc_g[t]);
      acc_g[t] = fmaf(g7.x, x7.x, acc_g[t]); acc_g[t] = fmaf(g7.y, x7.y, acc_g[t]);

      acc_u[t] = fmaf(u0.x, x0.x, acc_u[t]); acc_u[t] = fmaf(u0.y, x0.y, acc_u[t]);
      acc_u[t] = fmaf(u1.x, x1.x, acc_u[t]); acc_u[t] = fmaf(u1.y, x1.y, acc_u[t]);
      acc_u[t] = fmaf(u2.x, x2.x, acc_u[t]); acc_u[t] = fmaf(u2.y, x2.y, acc_u[t]);
      acc_u[t] = fmaf(u3.x, x3.x, acc_u[t]); acc_u[t] = fmaf(u3.y, x3.y, acc_u[t]);
      acc_u[t] = fmaf(u4.x, x4.x, acc_u[t]); acc_u[t] = fmaf(u4.y, x4.y, acc_u[t]);
      acc_u[t] = fmaf(u5.x, x5.x, acc_u[t]); acc_u[t] = fmaf(u5.y, x5.y, acc_u[t]);
      acc_u[t] = fmaf(u6.x, x6.x, acc_u[t]); acc_u[t] = fmaf(u6.y, x6.y, acc_u[t]);
      acc_u[t] = fmaf(u7.x, x7.x, acc_u[t]); acc_u[t] = fmaf(u7.y, x7.y, acc_u[t]);
    }
  }

  __shared__ float sg[kRowsPerBlock][WarpsPerRow][TN];
  __shared__ float su[kRowsPerBlock][WarpsPerRow][TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    const float rg = warp_sum(acc_g[t]);
    const float ru = warp_sum(acc_u[t]);
    if (lane == 0) {
      sg[local_row][sub_warp][t] = rg;
      su[local_row][sub_warp][t] = ru;
    }
  }
  __syncthreads();

  if (sub_warp == 0 && lane == 0) {
    const float sc_g = scales[row];
    const float sc_u = scales[row + inter];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      float vg = 0.f, vu = 0.f;
#pragma unroll
      for (int sw = 0; sw < WarpsPerRow; ++sw) {
        vg += sg[local_row][sw][t];
        vu += su[local_row][sw][t];
      }
      vg *= sc_g;
      vu *= sc_u;
      out[static_cast<std::int64_t>(t) * inter + row] = __float2bfloat16_rn(silu_f(vg) * vu);
    }
  }
}

// ============================================================================
// 1-Barrier Double-Buffered Weight-Shared FP8 A16 Tensor-Core GEMM (9 <= T < 256, sm_80+)
// Widens E4M3 weights into swizzled BF16 SMEM on the fly -> zero workspace, 1 sync/K-tile!
// Works for any dynamic (N, K) with (K % 64) == 0 && (N % 8) == 0.
// ============================================================================

__device__ __forceinline__ int fp8_a16_swz64(int row, int col) {
  return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

template <bool OutF32, int BN, int WarpsN, int MinBlocks>
__global__ void __launch_bounds__(2 * WarpsN * 32, MinBlocks)
    fp8_a16_gemm_mma_kernel(const __nv_bfloat16* __restrict__ x,
                            const std::uint8_t* __restrict__ weight_codes,
                            const float* __restrict__ row_scales, void* __restrict__ out, int T,
                            int N, int K) {
  constexpr int BM = 64;
  constexpr int BK = 64;
  constexpr int kWarpsM = 2;
  constexpr int kWarps = kWarpsM * WarpsN;
  constexpr int kThreads = kWarps * 32;
  constexpr int WM = BM / kWarpsM;       // 32 -> MT = 2
  constexpr int WN = BN / WarpsN;        // 16 -> NT = 2
  constexpr int MT = WM / 16;
  constexpr int NT = WN / 8;
  constexpr int KSUB = BK / 16;          // 4
  constexpr int kStageStride = BM + 4;   // 68 (float4-aligned rows)
  constexpr int kOperandBytes = 2 * (BM + BN) * BK * static_cast<int>(sizeof(__nv_bfloat16));
  constexpr int kStageBytes = BN * kStageStride * static_cast<int>(sizeof(float));
  constexpr int kSmemBytes = (kOperandBytes > kStageBytes) ? kOperandBytes : kStageBytes;

  __shared__ __align__(128) unsigned char shared_raw[kSmemBytes];
  auto* weight_shared = reinterpret_cast<__nv_bfloat16*>(shared_raw);
  auto* act_shared = weight_shared + 2 * BM * BK;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WarpsN;
  const int wn = warp - wm * WarpsN;
  const int gid = lane >> 2;
  const int lid = lane & 3;

  // Token tiles run on grid.x so resident CTAs share the same weight row tile in L2.
  const int token_begin = static_cast<int>(blockIdx.x) * BN;
  const int row_begin = static_cast<int>(blockIdx.y) * BM;

  float acc[MT][NT][4] = {};

  const int a_matrix = lane >> 3;
  const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_offset = (a_matrix >> 1) << 3;
  const int b_inner_row = lane & 7;
  const int b_col_offset = ((lane >> 3) & 1) << 3;

  auto stage_activation = [&](int stage, int k_tile) {
    const int k_begin = k_tile * BK;
#pragma unroll 1
    for (int item = tid; item < BN * (BK / 8); item += kThreads) {
      const int local_tok = item / (BK / 8);
      const int k8 = item - local_tok * (BK / 8);
      const int tok = token_begin + local_tok;
      const int kk = k8 * 8;
      auto* dst = &act_shared[stage * BN * BK + local_tok * BK + fp8_a16_swz64(local_tok, kk)];
      const bool valid = tok < T;
      cp_async16_z<CpCache::cg>(
          dst, x + static_cast<std::int64_t>(valid ? tok : 0) * K + k_begin + kk, valid ? 16 : 0);
    }
  };

  constexpr int kChunksPerRow = BK / 8;
  constexpr int kTotalChunks = BM * kChunksPerRow;
  constexpr int kPerThread = (kTotalChunks + kThreads - 1) / kThreads;

  auto load_weight_regs = [&](int k_tile, uint2 (&wreg)[kPerThread]) {
    const int k_begin = k_tile * BK;
#pragma unroll
    for (int s = 0; s < kPerThread; ++s) {
      const int item = tid + s * kThreads;
      if (item < kTotalChunks) {
        const int local_row = item / kChunksPerRow;
        const int col = (item - local_row * kChunksPerRow) * 8;
        const int row = min(row_begin + local_row, N - 1);
        wreg[s] = __ldg(reinterpret_cast<const uint2*>(
            weight_codes + static_cast<std::int64_t>(row) * K + k_begin + col));
      }
    }
  };

  auto widen_store_weights = [&](int stage, const uint2 (&wreg)[kPerThread]) {
    __nv_bfloat16* dst_stage = weight_shared + stage * BM * BK;
#pragma unroll
    for (int s = 0; s < kPerThread; ++s) {
      const int item = tid + s * kThreads;
      if (item < kTotalChunks) {
        const int row = item / kChunksPerRow;
        const int col = (item - row * kChunksPerRow) * 8;
        const uint2 packed = wreg[s];
        uint4 wide;
        wide.x = fp8_e4m3x2_to_bf16x2_bits(packed.x & 0xFFFFu);
        wide.y = fp8_e4m3x2_to_bf16x2_bits(packed.x >> 16);
        wide.z = fp8_e4m3x2_to_bf16x2_bits(packed.y & 0xFFFFu);
        wide.w = fp8_e4m3x2_to_bf16x2_bits(packed.y >> 16);
        store_vec(&dst_stage[row * BK + fp8_a16_swz64(row, col)], wide);
      }
    }
  };

  stage_activation(0, 0);
  cp_commit();
  {
    uint2 wreg0[kPerThread];
    load_weight_regs(0, wreg0);
    widen_store_weights(0, wreg0);
  }

  const int k_tiles = K / BK;
#pragma unroll 1
  for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
    const int stage = k_tile & 1;
    cp_wait<0>();
    __syncthreads();

    const int next = k_tile + 1;
    uint2 next_w[kPerThread];
    if (next < k_tiles) {
      stage_activation(next & 1, next);
      cp_commit();
      load_weight_regs(next, next_w);
    }

    unsigned a_frag[2][MT][4];
    unsigned b_frag[2][NT][2];
    const __nv_bfloat16* w_stage = weight_shared + stage * BM * BK;
    const __nv_bfloat16* a_stage = act_shared + stage * BN * BK;
    auto load_fragments = [&](int slot, int k_step) {
#pragma unroll
      for (int mma_row = 0; mma_row < MT; ++mma_row) {
        const int row = wm * WM + mma_row * 16 + a_row_offset;
        const int col = k_step * 16 + a_col_offset;
        ldmatrix_x4(a_frag[slot][mma_row][0], a_frag[slot][mma_row][1], a_frag[slot][mma_row][2],
                    a_frag[slot][mma_row][3],
                    smem_addr(&w_stage[row * BK + fp8_a16_swz64(row, col)]));
      }
#pragma unroll
      for (int mma_tok = 0; mma_tok < NT; ++mma_tok) {
        const int row = wn * WN + mma_tok * 8 + b_inner_row;
        const int col = k_step * 16 + b_col_offset;
        ldmatrix_x2(b_frag[slot][mma_tok][0], b_frag[slot][mma_tok][1],
                    smem_addr(&a_stage[row * BK + fp8_a16_swz64(row, col)]));
      }
    };

    load_fragments(0, 0);
#pragma unroll
    for (int k_step = 0; k_step < KSUB; ++k_step) {
      const int slot = k_step & 1;
      if (k_step + 1 < KSUB) load_fragments(slot ^ 1, k_step + 1);
#pragma unroll
      for (int mma_row = 0; mma_row < MT; ++mma_row) {
#pragma unroll
        for (int mma_tok = 0; mma_tok < NT; ++mma_tok) {
          mma_bf16(acc[mma_row][mma_tok][0], acc[mma_row][mma_tok][1], acc[mma_row][mma_tok][2],
                   acc[mma_row][mma_tok][3], a_frag[slot][mma_row][0], a_frag[slot][mma_row][1],
                   a_frag[slot][mma_row][2], a_frag[slot][mma_row][3], b_frag[slot][mma_tok][0],
                   b_frag[slot][mma_tok][1]);
        }
      }
    }

    if (next < k_tiles) {
      widen_store_weights(next & 1, next_w);
    }
  }

  __syncthreads();
  auto* staged = reinterpret_cast<float*>(shared_raw);
#pragma unroll
  for (int mma_row = 0; mma_row < MT; ++mma_row) {
    const int lr0 = wm * WM + mma_row * 16 + gid;
    const int lr1 = lr0 + 8;
    const int r0 = row_begin + lr0;
    const int r1 = row_begin + lr1;
    const float sc0 = (r0 < N) ? row_scales[r0] : 0.f;
    const float sc1 = (r1 < N) ? row_scales[r1] : 0.f;
#pragma unroll
    for (int mma_tok = 0; mma_tok < NT; ++mma_tok) {
      const int lt0 = wn * WN + mma_tok * 8 + 2 * lid;
      const float* vals = acc[mma_row][mma_tok];
      staged[lt0 * kStageStride + lr0] = vals[0] * sc0;
      staged[(lt0 + 1) * kStageStride + lr0] = vals[1] * sc0;
      staged[lt0 * kStageStride + lr1] = vals[2] * sc1;
      staged[(lt0 + 1) * kStageStride + lr1] = vals[3] * sc1;
    }
  }
  __syncthreads();

  constexpr int kVecsPerTok = BM / 8;
#pragma unroll 1
  for (int task = tid; task < BN * kVecsPerTok; task += kThreads) {
    const int lt = task / kVecsPerTok;
    const int rv = task - lt * kVecsPerTok;
    const int tok = token_begin + lt;
    const int out_row = row_begin + rv * 8;
    if (tok >= T || out_row >= N) continue;
    const float* src = staged + lt * kStageStride + rv * 8;
    const float4 v0 = load_vec<float4>(src);
    const float4 v1 = load_vec<float4>(src + 4);
    if constexpr (OutF32) {
      float* dst = static_cast<float*>(out) + static_cast<std::int64_t>(tok) * N + out_row;
      store_vec(dst, v0);
      store_vec(dst + 4, v1);
    } else {
      __nv_bfloat16* dst =
          static_cast<__nv_bfloat16*>(out) + static_cast<std::int64_t>(tok) * N + out_row;
      const uint4 packed = make_uint4(pack_bf16x2(v0.x, v0.y), pack_bf16x2(v0.z, v0.w),
                                      pack_bf16x2(v1.x, v1.y), pack_bf16x2(v1.z, v1.w));
      store_vec(dst, packed);
    }
  }
}

// ============================================================================
// Native sm_89+ 1x64 Block-Scaled FP8 E4M3 Tensor-Core GEMM (T >= 256, m16n8k32)
// ============================================================================

__global__ void __launch_bounds__(256)
    fp8_a8_quantize_block64_kernel(const __nv_bfloat16* __restrict__ input,
                                   std::uint8_t* __restrict__ codes,
                                   float* __restrict__ scales, int T, int k_blocks) {
  constexpr int kLanesPerBlock = 8;
  constexpr int kBlocksPerCta = 32;  // 256 / 8
  const std::int64_t blk_id =
      static_cast<std::int64_t>(blockIdx.x) * kBlocksPerCta + (threadIdx.x >> 3);
  const std::int64_t total = static_cast<std::int64_t>(T) * k_blocks;
  if (blk_id >= total) return;

  const int blane = static_cast<int>(threadIdx.x) & 7;
  const int tok = static_cast<int>(blk_id / k_blocks);
  const int kb = static_cast<int>(blk_id - static_cast<std::int64_t>(tok) * k_blocks);
  const std::int64_t base =
      (static_cast<std::int64_t>(tok) * k_blocks + kb) * 64 + blane * 8;

  const uint4 raw = load_vec<uint4>(input + base);
  const float2 v0 = bf16x2_to_float2(raw.x);
  const float2 v1 = bf16x2_to_float2(raw.y);
  const float2 v2 = bf16x2_to_float2(raw.z);
  const float2 v3 = bf16x2_to_float2(raw.w);
  float mx = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                   fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
  const unsigned qmask = 0xffu << (static_cast<unsigned>(threadIdx.x) & 24u);
#pragma unroll
  for (int off = 4; off >= 1; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, off, kLanesPerBlock));
  }
  const float scale = (mx > 0.f) ? (mx * (1.0f / 448.0f)) : 0.f;
  const float inv = (scale > 0.f) ? (1.0f / scale) : 0.f;
  auto enc2 = [inv](float2 v) -> std::uint16_t {
    return __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
  };
  const std::uint32_t p0 =
      static_cast<std::uint32_t>(enc2(v0)) | (static_cast<std::uint32_t>(enc2(v1)) << 16);
  const std::uint32_t p1 =
      static_cast<std::uint32_t>(enc2(v2)) | (static_cast<std::uint32_t>(enc2(v3)) << 16);
  store_vec(codes + base, make_uint2(p0, p1));
  if (blane == 0) {
    scales[static_cast<std::int64_t>(kb) * T + tok] = scale;
  }
}

__device__ __forceinline__ int fp8_mma_swz128(int row, int logical_byte) {
  const int seg = logical_byte >> 4;
  return ((seg ^ (row & 7)) << 4) | (logical_byte & 15);
}

template <bool OutF32, int BN, int WarpsRows, int MinBlocks>
__global__ void __launch_bounds__(2 * WarpsRows * 32, MinBlocks)
    fp8_block64_mma_kernel(const std::uint8_t* __restrict__ act_codes,
                           const float* __restrict__ act_scales,
                           const std::uint8_t* __restrict__ w_codes,
                           const float* __restrict__ w_scales, void* __restrict__ out, int T, int N,
                           int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  (void)act_codes; (void)act_scales; (void)w_codes; (void)w_scales; (void)out;
  (void)T; (void)N; (void)K;
  __trap();
#else
  constexpr int BM = 64;
  constexpr int BK = 128;
  constexpr int kStages = 2;
  constexpr int kWarpsTok = 2;
  constexpr int kWarps = kWarpsTok * WarpsRows;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWarpTok = BM / kWarpsTok;   // 32 -> kMmaTok = 2
  constexpr int kWarpRows = BN / WarpsRows;  // 32 -> kMmaRows = 4
  constexpr int kMmaTok = kWarpTok / 16;
  constexpr int kMmaRows = kWarpRows / 8;
  constexpr int kSegsPerRow = BK / 16;       // 8
  constexpr int kSubBlocks = BK / 64;        // 2
  constexpr int kRowGrp = (kMmaRows >= 2 && (kMmaRows % 2) == 0) ? 2 : 1;
  constexpr int kOutStride = BN + 4;         // float4-aligned
  constexpr int kOpBytes = kStages * (BM + BN) * BK;
  constexpr int kOutBytes = BM * kOutStride * static_cast<int>(sizeof(float));
  constexpr int kSmemBytes = (kOpBytes > kOutBytes) ? kOpBytes : kOutBytes;

  __shared__ __align__(128) unsigned char shared_raw[kSmemBytes];
  auto* act_shared = reinterpret_cast<std::uint8_t*>(shared_raw);
  auto* w_shared = act_shared + kStages * BM * BK;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_tok = warp / WarpsRows;
  const int warp_row = warp - warp_tok * WarpsRows;

  // Grouped L2 rasterization (group of 8 row tiles) for high weight + activation cache reuse.
  const int row_tiles = (N + BN - 1) / BN;
  const int tok_tiles = (T + BM - 1) / BM;
  constexpr int kGroupRows = 8;
  const int linear = static_cast<int>(blockIdx.x);
  const int group_span = kGroupRows * tok_tiles;
  const int group = linear / group_span;
  const int first_row = group * kGroupRows;
  const int active_rows = min(kGroupRows, row_tiles - first_row);
  const int within = linear - group * group_span;
  const int row_tile = first_row + (within % active_rows);
  const int tok_tile = within / active_rows;

  const int row_begin = row_tile * BN;
  const int tok_begin = tok_tile * BM;
  const std::uint64_t w_pol = (tok_tiles == 1) ? l2_evict_first_policy() : 0ull;

  auto stage_inputs = [&](int stage, int k_tile) {
    const int k_begin = k_tile * BK;
    auto* a_stage = act_shared + stage * BM * BK;
    auto* b_stage = w_shared + stage * BN * BK;
#pragma unroll
    for (int task = tid; task < BM * kSegsPerRow; task += kThreads) {
      const int r = task / kSegsPerRow;
      const int logical_byte = (task - r * kSegsPerRow) * 16;
      const int phys_byte = fp8_mma_swz128(r, logical_byte);
      const int tok = tok_begin + r;
      const bool valid = tok < T;
      cp_async16_z<CpCache::cg>(
          a_stage + r * BK + phys_byte,
          act_codes + static_cast<std::int64_t>(valid ? tok : 0) * K + k_begin + logical_byte,
          valid ? 16 : 0);
    }
#pragma unroll
    for (int task = tid; task < BN * kSegsPerRow; task += kThreads) {
      const int r = task / kSegsPerRow;
      const int logical_byte = (task - r * kSegsPerRow) * 16;
      const int phys_byte = fp8_mma_swz128(r, logical_byte);
      const int wrow = min(row_begin + r, N - 1);
      const auto* wsrc =
          w_codes + static_cast<std::int64_t>(wrow) * K + k_begin + logical_byte;
      if (w_pol != 0ull) {
        cp_async16_cg_policy(b_stage + r * BK + phys_byte, wsrc, w_pol);
      } else {
        cp_async<16, CpCache::cg>(b_stage + r * BK + phys_byte, wsrc);
      }
    }
  };

  const int tiles_k = K / BK;
#pragma unroll
  for (int s = 0; s < kStages; ++s) {
    if (s < tiles_k) stage_inputs(s, s);
    cp_commit();
  }

  float acc[kMmaTok][kMmaRows][4] = {};
  const int a_matrix = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b_row_off = lane & 7;
  const int b_col_byte = ((lane >> 3) & 1) * 16;
  const int acc_lane_row = lane >> 2;

#pragma unroll 1
  for (int k_tile = 0; k_tile < tiles_k; ++k_tile) {
    const int stage = k_tile % kStages;
    if (k_tile + kStages <= tiles_k) cp_wait<kStages - 1>();
    else cp_wait<0>();
    __syncthreads();

    auto release_stage = [&]() {
      __syncthreads();
      const int next_kt = k_tile + kStages;
      if (next_kt < tiles_k) {
        stage_inputs(stage, next_kt);
        cp_commit();
      }
    };

    auto load_a = [&](int k_step, unsigned (&a_frag)[kMmaTok][4]) {
#pragma unroll
      for (int mt = 0; mt < kMmaTok; ++mt) {
        const int row = warp_tok * kWarpTok + mt * 16 + a_row_off;
        const int phys_byte = fp8_mma_swz128(row, k_step * 32 + a_col_byte);
        ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    smem_addr(act_shared + stage * BM * BK + row * BK + phys_byte));
      }
    };
    auto load_b = [&](int k_step, int mr, unsigned (&b_frag)[2]) {
      const int row = warp_row * kWarpRows + mr * 8 + b_row_off;
      const int phys_byte = fp8_mma_swz128(row, k_step * 32 + b_col_byte);
      ldmatrix_x2(b_frag[0], b_frag[1],
                  smem_addr(w_shared + stage * BN * BK + row * BK + phys_byte));
    };

#pragma unroll
    for (int sb = 0; sb < kSubBlocks; ++sb) {
      const std::int64_t sb_off = static_cast<std::int64_t>(k_tile * kSubBlocks + sb) * T;
      float s0[kMmaTok], s1[kMmaTok];
#pragma unroll
      for (int mt = 0; mt < kMmaTok; ++mt) {
        const int tok0 = tok_begin + warp_tok * kWarpTok + mt * 16 + acc_lane_row;
        const int tok1 = tok0 + 8;
        s0[mt] = (tok0 < T) ? act_scales[sb_off + tok0] : 0.f;
        s1[mt] = (tok1 < T) ? act_scales[sb_off + tok1] : 0.f;
      }
      unsigned a_sb[2][kMmaTok][4];
      load_a(sb * 2 + 0, a_sb[0]);
      load_a(sb * 2 + 1, a_sb[1]);

#pragma unroll
      for (int rg = 0; rg < kMmaRows; rg += kRowGrp) {
        float sub[kMmaTok][kRowGrp][4] = {};
        unsigned b_frag[2][kRowGrp][2];
#pragma unroll
        for (int r = 0; r < kRowGrp; ++r) load_b(sb * 2 + 0, rg + r, b_frag[0][r]);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          if (ks == 0) {
#pragma unroll
            for (int r = 0; r < kRowGrp; ++r) load_b(sb * 2 + 1, rg + r, b_frag[1][r]);
            if (sb == kSubBlocks - 1 && rg + kRowGrp >= kMmaRows) {
              release_stage();
            }
          }
#pragma unroll
          for (int mt = 0; mt < kMmaTok; ++mt) {
#pragma unroll
            for (int r = 0; r < kRowGrp; ++r) {
              mma_fp8_e4m3(sub[mt][r][0], sub[mt][r][1], sub[mt][r][2], sub[mt][r][3],
                           a_sb[ks][mt][0], a_sb[ks][mt][1], a_sb[ks][mt][2], a_sb[ks][mt][3],
                           b_frag[ks][r][0], b_frag[ks][r][1]);
            }
          }
        }
#pragma unroll
        for (int mt = 0; mt < kMmaTok; ++mt) {
#pragma unroll
          for (int r = 0; r < kRowGrp; ++r) {
            acc[mt][rg + r][0] = fmaf(sub[mt][r][0], s0[mt], acc[mt][rg + r][0]);
            acc[mt][rg + r][1] = fmaf(sub[mt][r][1], s0[mt], acc[mt][rg + r][1]);
            acc[mt][rg + r][2] = fmaf(sub[mt][r][2], s1[mt], acc[mt][rg + r][2]);
            acc[mt][rg + r][3] = fmaf(sub[mt][r][3], s1[mt], acc[mt][rg + r][3]);
          }
        }
      }
    }
  }

  __syncthreads();
  const int acc_tok = lane >> 2;
  const int acc_row = 2 * (lane & 3);
  auto* shared_out = reinterpret_cast<float*>(shared_raw);
#pragma unroll
  for (int mt = 0; mt < kMmaTok; ++mt) {
    const int lt0 = warp_tok * kWarpTok + mt * 16 + acc_tok;
    const int lt1 = lt0 + 8;
#pragma unroll
    for (int mr = 0; mr < kMmaRows; ++mr) {
      const int lr0 = warp_row * kWarpRows + mr * 8 + acc_row;
      const int r0 = row_begin + lr0;
      const int r1 = r0 + 1;
      const float ws0 = (r0 < N) ? w_scales[r0] : 0.f;
      const float ws1 = (r1 < N) ? w_scales[r1] : 0.f;
      store_vec(shared_out + lt0 * kOutStride + lr0,
                make_float2(acc[mt][mr][0] * ws0, acc[mt][mr][1] * ws1));
      store_vec(shared_out + lt1 * kOutStride + lr0,
                make_float2(acc[mt][mr][2] * ws0, acc[mt][mr][3] * ws1));
    }
  }
  __syncthreads();

  constexpr int kVecsPerTok = BN / 8;
  for (int task = tid; task < BM * kVecsPerTok; task += kThreads) {
    const int lt = task / kVecsPerTok;
    const int rv = task - lt * kVecsPerTok;
    const int tok = tok_begin + lt;
    const int out_row = row_begin + rv * 8;
    if (tok >= T || out_row >= N) continue;
    const float* src = shared_out + lt * kOutStride + rv * 8;
    const float4 v0 = load_vec<float4>(src);
    const float4 v1 = load_vec<float4>(src + 4);
    if constexpr (OutF32) {
      float* dst = static_cast<float*>(out) + static_cast<std::int64_t>(tok) * N + out_row;
      store_vec(dst, v0);
      store_vec(dst + 4, v1);
    } else {
      __nv_bfloat16* dst =
          static_cast<__nv_bfloat16*>(out) + static_cast<std::int64_t>(tok) * N + out_row;
      const uint4 packed = make_uint4(pack_bf16x2(v0.x, v0.y), pack_bf16x2(v0.z, v0.w),
                                      pack_bf16x2(v1.x, v1.y), pack_bf16x2(v1.z, v1.w));
      store_vec(dst, packed);
    }
  }
#endif
}

// Warp-per-row streaming GEMV for T <= 8 (NVFP4 group-16 weights, sm_89 PRMT + sm_120a native).
template <bool OutF32>
__global__ void __launch_bounds__(kGemvWarps * 32)
    gemv_nvfp4_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w,
                      const std::uint8_t* __restrict__ scales, float scale2, void* __restrict__ out,
                      int T, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kGemvWarps + warp;
  if (row >= N) return;

  const int n_groups = K >> 4;  // 16 elements per group = 8 packed bytes
  const uint2* w_grp = reinterpret_cast<const uint2*>(w + static_cast<std::int64_t>(row) * (K >> 1));
  const std::uint8_t* s_grp = scales + static_cast<std::int64_t>(row) * n_groups;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int g = lane; g < n_groups; g += 32) {
    const uint2 packed = ldg_cs_u2(w_grp + g);
    const float gs = fp8_e4m3_to_float(s_grp[g]) * scale2;
    const std::uint32_t words[2] = {packed.x, packed.y};
    float wv[16];
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const float2 pair = nvfp4_unpack_byte_f2(static_cast<std::uint8_t>((words[wi] >> (bi * 8)) & 0xFFu));
        wv[wi * 8 + bi * 2] = pair.x;
        wv[wi * 8 + bi * 2 + 1] = pair.y;
      }
    }
    for (int t = 0; t < T; ++t) {
      const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K + g * 16);
      const uint4 x0 = xp[0];
      const uint4 x1 = xp[1];
      const float2 a0 = bf16x2_to_float2(x0.x), a1 = bf16x2_to_float2(x0.y);
      const float2 a2 = bf16x2_to_float2(x0.z), a3 = bf16x2_to_float2(x0.w);
      const float2 b0 = bf16x2_to_float2(x1.x), b1 = bf16x2_to_float2(x1.y);
      const float2 b2 = bf16x2_to_float2(x1.z), b3 = bf16x2_to_float2(x1.w);
      float dot = 0.f;
      dot = fmaf(wv[0], a0.x, dot); dot = fmaf(wv[1], a0.y, dot);
      dot = fmaf(wv[2], a1.x, dot); dot = fmaf(wv[3], a1.y, dot);
      dot = fmaf(wv[4], a2.x, dot); dot = fmaf(wv[5], a2.y, dot);
      dot = fmaf(wv[6], a3.x, dot); dot = fmaf(wv[7], a3.y, dot);
      dot = fmaf(wv[8], b0.x, dot); dot = fmaf(wv[9], b0.y, dot);
      dot = fmaf(wv[10], b1.x, dot); dot = fmaf(wv[11], b1.y, dot);
      dot = fmaf(wv[12], b2.x, dot); dot = fmaf(wv[13], b2.y, dot);
      dot = fmaf(wv[14], b3.x, dot); dot = fmaf(wv[15], b3.y, dot);
      acc[t] = fmaf(dot, gs, acc[t]);
    }
  }
  for (int t = 0; t < T; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0) {
      if constexpr (OutF32) {
        static_cast<float*>(out)[static_cast<std::int64_t>(t) * N + row] = s;
      } else {
        static_cast<__nv_bfloat16*>(out)[static_cast<std::int64_t>(t) * N + row] =
            __float2bfloat16_rn(s);
      }
    }
  }
}

__global__ void dequant_fp8_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                           const float* __restrict__ scales,
                                           __nv_bfloat16* __restrict__ dst, int N, int K) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(N) * K;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / K);
  dst[idx] = __float2bfloat16_rn(fp8_e4m3_to_float(codes[idx]) * scales[row]);
}

__global__ void dequant_nvfp4_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ scales, float scale2,
                                             __nv_bfloat16* __restrict__ dst, int N, int K) {
  const std::int64_t pair_idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total_pairs = static_cast<std::int64_t>(N) * (K >> 1);
  if (pair_idx >= total_pairs) return;
  const int half_k = K >> 1;
  const int row = static_cast<int>(pair_idx / half_k);
  const int col_pair = static_cast<int>(pair_idx - static_cast<std::int64_t>(row) * half_k);
  const int group = col_pair >> 3;
  const float gs = fp8_e4m3_to_float(scales[static_cast<std::int64_t>(row) * (K >> 4) + group]) * scale2;
  const float2 v = nvfp4_unpack_byte_f2(codes[pair_idx]);
  dst[pair_idx * 2] = __float2bfloat16_rn(v.x * gs);
  dst[pair_idx * 2 + 1] = __float2bfloat16_rn(v.y * gs);
}

__global__ void quant_fp8_row_kernel(const __nv_bfloat16* __restrict__ src, int N, int K,
                                     std::uint8_t* __restrict__ codes, float* __restrict__ scales) {
  const int row = blockIdx.x;
  if (row >= N) return;
  const __nv_bfloat16* r = src + static_cast<std::int64_t>(row) * K;
  float mx = 0.f;
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    mx = fmaxf(mx, fabsf(__bfloat162float(r[c])));
  }
  __shared__ float smem[8];
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    v = warp_max(v);
    if (threadIdx.x == 0) smem[0] = v;
  }
  __syncthreads();
  const float row_max = smem[0];
  const float scale = (row_max > 0.f) ? (row_max / 448.0f) : 1.0f;
  const float inv = (row_max > 0.f) ? (448.0f / row_max) : 0.0f;
  if (threadIdx.x == 0) scales[row] = scale;
  std::uint8_t* dst = codes + static_cast<std::int64_t>(row) * K;
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    const float q = fminf(fmaxf(__bfloat162float(r[c]) * inv, -448.0f), 448.0f);
    dst[c] = float_to_fp8_e4m3(q);
  }
}

__global__ void absmax_bf16_kernel(const __nv_bfloat16* __restrict__ src, std::int64_t n,
                                   float* __restrict__ out_max) {
  float mx = 0.f;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
  }
  __shared__ float smem[8];
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    float b = 0.f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) b = fmaxf(b, smem[w]);
    // Atomic max for non-negative float via uint32 bit-order!
    atomicMax(reinterpret_cast<unsigned int*>(out_max), __float_as_uint(b));
  }
}

__global__ void quant_nvfp4_g16_kernel(const __nv_bfloat16* __restrict__ src, int N, int K,
                                       float scale2, std::uint8_t* __restrict__ codes,
                                       std::uint8_t* __restrict__ scales) {
  const std::int64_t g_idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t n_groups = static_cast<std::int64_t>(N) * (K >> 4);
  if (g_idx >= n_groups) return;
  const __nv_bfloat16* gsrc = src + g_idx * 16;
  float vals[16];
  float gmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vals[i] = __bfloat162float(gsrc[i]);
    gmax = fmaxf(gmax, fabsf(vals[i]));
  }
  const float raw_s = (scale2 > 0.f) ? (gmax / (6.0f * scale2)) : 0.f;
  const std::uint8_t s_fp8 = float_to_fp8_e4m3(fminf(raw_s, 448.0f));
  scales[g_idx] = s_fp8;
  const float eff_s = fp8_e4m3_to_float(s_fp8) * scale2;
  const float inv = (eff_s > 0.f) ? (1.0f / eff_s) : 0.0f;
  std::uint8_t* gdst = codes + g_idx * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    gdst[i] = nvfp4_pack_f2_byte(vals[2 * i] * inv, vals[2 * i + 1] * inv);
  }
}

__global__ void embed_gather_kernel(const __nv_bfloat16* __restrict__ table,
                                    const std::int32_t* __restrict__ tokens, int T, int hidden,
                                    int streams, int vocab, float* __restrict__ X_out,
                                    __nv_bfloat16* __restrict__ emb_out) {
  const int t = blockIdx.x;
  if (t >= T) return;
  int tok = tokens[t];
  if (tok < 0 || tok >= vocab) tok = 0;
  const __nv_bfloat16* row = table + static_cast<std::int64_t>(tok) * hidden;
  float* x_base = X_out + static_cast<std::int64_t>(t) * streams * hidden;
  __nv_bfloat16* e_base = emb_out ? (emb_out + static_cast<std::int64_t>(t) * hidden) : nullptr;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    const __nv_bfloat16 v = row[d];
    const float vf = __bfloat162float(v);
    for (int s = 0; s < streams; ++s) {
      x_base[static_cast<std::int64_t>(s) * hidden + d] = vf;
    }
    if (e_base) e_base[d] = v;
  }
}

template <bool XF32>
__global__ void rmsnorm_kernel(const void* __restrict__ x, const float* __restrict__ w, int T,
                               int hidden, float eps, __nv_bfloat16* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= T) return;
  float ss = 0.f;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    const float v = XF32 ? static_cast<const float*>(x)[static_cast<std::int64_t>(t) * hidden + d]
                         : __bfloat162float(static_cast<const __nv_bfloat16*>(x)[static_cast<std::int64_t>(t) * hidden + d]);
    ss = fmaf(v, v, ss);
  }
  __shared__ float smem[8];
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  __nv_bfloat16* dst = out + static_cast<std::int64_t>(t) * hidden;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    const float v = XF32 ? static_cast<const float*>(x)[static_cast<std::int64_t>(t) * hidden + d]
                         : __bfloat162float(static_cast<const __nv_bfloat16*>(x)[static_cast<std::int64_t>(t) * hidden + d]);
    dst[d] = __float2bfloat16_rn(v * inv * w[d]);
  }
}

__global__ void swiglu_split_kernel(const __nv_bfloat16* __restrict__ gate,
                                    const __nv_bfloat16* __restrict__ up, std::int64_t n,
                                    __nv_bfloat16* __restrict__ out) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = __bfloat162float(gate[i]);
  const float u = __bfloat162float(up[i]);
  out[i] = __float2bfloat16_rn(silu_f(g) * u);
}

__global__ void swiglu_packed_kernel(const __nv_bfloat16* __restrict__ gate_up, int T, int inter,
                                     __nv_bfloat16* __restrict__ out) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * inter) return;
  const int t = static_cast<int>(idx / inter);
  const int i = static_cast<int>(idx - static_cast<std::int64_t>(t) * inter);
  const __nv_bfloat16* row = gate_up + static_cast<std::int64_t>(t) * (2 * inter);
  const float g = __bfloat162float(row[i]);
  const float u = __bfloat162float(row[inter + i]);
  out[idx] = __float2bfloat16_rn(silu_f(g) * u);
}

template <bool SrcF32>
__global__ void residual_add_kernel(float* __restrict__ dst, const void* __restrict__ src,
                                    std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = SrcF32 ? static_cast<const float*>(src)[i]
                         : __bfloat162float(static_cast<const __nv_bfloat16*>(src)[i]);
  dst[i] += v;
}

__global__ void shared_expert_add_kernel(float* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ shared,
                                         const float* __restrict__ gate_logit, int gate_stride,
                                         int T, int hidden) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * hidden) return;
  const int t = static_cast<int>(idx / hidden);
  const float g = sigmoid_f(gate_logit[static_cast<std::int64_t>(t) * gate_stride]);
  dst[idx] += g * __bfloat162float(shared[idx]);
}

__global__ void mtp_merge_streams_kernel(const __nv_bfloat16* __restrict__ h,
                                         const __nv_bfloat16* __restrict__ e, int T, int hidden,
                                         int streams, float* __restrict__ X_out) {
  const std::int64_t sh = static_cast<std::int64_t>(streams) * hidden;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * sh) return;
  const int t = static_cast<int>(idx / sh);
  const int d = static_cast<int>((idx - static_cast<std::int64_t>(t) * sh) % hidden);
  const float hv = __bfloat162float(h[idx]);
  const float ev = __bfloat162float(e[static_cast<std::int64_t>(t) * hidden + d]);
  X_out[idx] = round_bf16_f(hv + ev);
}

}  // namespace

std::size_t linear_dequant_workspace_bytes(std::int32_t max_n, std::int32_t max_k) {
  return static_cast<std::size_t>(max_n) * static_cast<std::size_t>(max_k) * sizeof(__nv_bfloat16);
}

void dequantize_weight_to_bf16(const LinearWeight& w, __nv_bfloat16* dst, cudaStream_t stream) {
  if (w.format == WeightFormat::BF16) {
    QWUNNER_CUDA_CHECK(cudaMemcpyAsync(dst, w.data,
                                       static_cast<std::size_t>(w.n) * w.k * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
    return;
  }
  constexpr int kThreads = 256;
  if (w.format == WeightFormat::FP8_ROW) {
    const std::int64_t total = static_cast<std::int64_t>(w.n) * w.k;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    dequant_fp8_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.data), static_cast<const float*>(w.scales), dst, w.n,
        w.k);
  } else {
    const std::int64_t pairs = static_cast<std::int64_t>(w.n) * (w.k >> 1);
    const int blocks = static_cast<int>((pairs + kThreads - 1) / kThreads);
    dequant_nvfp4_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.data), static_cast<const std::uint8_t*>(w.scales),
        w.scale2, dst, w.n, w.k);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void linear_forward(const __nv_bfloat16* x, std::int32_t T, const LinearWeight& w, void* out,
                    bool out_f32, cublasHandle_t cublas, void* dequant_ws,
                    std::size_t dequant_ws_bytes, cudaStream_t stream) {
  if (T <= 0 || w.n <= 0 || w.k <= 0) return;

  // Fast streaming GEMV for decode / small speculative verify steps (specialized T=1..8).
  if (T <= 8) {
    const auto launch_bf16 = [&]<bool OutF32>() {
      if (T == 1) {
        if (w.n <= 512 && w.k >= 1024) {
          constexpr int kWpr = 4;
          const int blocks = (w.n + (kGemvWarps / kWpr) - 1) / (kGemvWarps / kWpr);
          gemv_bf16_t1_kernel<OutF32, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(
              x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k);
        } else {
          const int blocks = (w.n + kGemvWarps - 1) / kGemvWarps;
          gemv_bf16_t1_kernel<OutF32, 1><<<blocks, kGemvWarps * 32, 0, stream>>>(
              x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k);
        }
        return;
      }
      const int blocks = (w.n + kGemvWarps - 1) / kGemvWarps;
      switch (T) {
        case 2: gemv_bf16_kernel<OutF32, 2><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
        case 3: gemv_bf16_kernel<OutF32, 3><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
        case 4: gemv_bf16_kernel<OutF32, 4><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
        case 5: gemv_bf16_kernel<OutF32, 5><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
        case 6: gemv_bf16_kernel<OutF32, 6><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
        case 7: gemv_bf16_kernel<OutF32, 7><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
        default: gemv_bf16_kernel<OutF32, 8><<<blocks, kGemvWarps * 32, 0, stream>>>(x, static_cast<const __nv_bfloat16*>(w.data), out, w.n, w.k); break;
      }
    };
    const auto launch_fp8 = [&]<bool OutF32>() {
      const auto* wd = static_cast<const std::uint8_t*>(w.data);
      const auto* ws = static_cast<const float*>(w.scales);
      if (T == 1) {
        if (w.n <= 512 && w.k >= 1024) {
          constexpr int kWpr = 4;
          const int blocks = (w.n + (kGemvWarps / kWpr) - 1) / (kGemvWarps / kWpr);
          gemv_fp8_t1_kernel<OutF32, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(
              x, wd, ws, out, w.n, w.k);
        } else if (w.n > 512 && w.k > 512 && (w.k % 16) == 0) {
          const int blocks = (w.n + (kGemvWarps * 2) - 1) / (kGemvWarps * 2);
          gemv_fp8_simt_2row_kernel<OutF32, 1><<<blocks, kGemvWarps * 32, 0, stream>>>(
              x, wd, ws, out, w.n, w.k);
        } else {
          const int blocks = (w.n + kGemvWarps - 1) / kGemvWarps;
          gemv_fp8_t1_kernel<OutF32, 1><<<blocks, kGemvWarps * 32, 0, stream>>>(
              x, wd, ws, out, w.n, w.k);
        }
        return;
      }
      if ((w.k % 16) == 0) {
        if (w.n <= 512 && w.k >= 1024) {
          constexpr int kWpr = 4;
          const int blocks = (w.n + (kGemvWarps / kWpr) - 1) / (kGemvWarps / kWpr);
          switch (T) {
            case 2: gemv_fp8_ksplit_kernel<OutF32, 2, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
            case 3: gemv_fp8_ksplit_kernel<OutF32, 3, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
            case 4: gemv_fp8_ksplit_kernel<OutF32, 4, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
            case 5: gemv_fp8_ksplit_kernel<OutF32, 5, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
            case 6: gemv_fp8_ksplit_kernel<OutF32, 6, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
            case 7: gemv_fp8_ksplit_kernel<OutF32, 7, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
            default: gemv_fp8_ksplit_kernel<OutF32, 8, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          }
          return;
        }
        const int blocks = (w.n + (kGemvWarps * 2) - 1) / (kGemvWarps * 2);
        switch (T) {
          case 2: gemv_fp8_simt_2row_kernel<OutF32, 2><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          case 3: gemv_fp8_simt_2row_kernel<OutF32, 3><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          case 4: gemv_fp8_simt_2row_kernel<OutF32, 4><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          case 5: gemv_fp8_simt_2row_kernel<OutF32, 5><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          case 6: gemv_fp8_simt_2row_kernel<OutF32, 6><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          case 7: gemv_fp8_simt_2row_kernel<OutF32, 7><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
          default: gemv_fp8_simt_2row_kernel<OutF32, 8><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        }
        return;
      }
      const int blocks = (w.n + kGemvWarps - 1) / kGemvWarps;
      switch (T) {
        case 2: gemv_fp8_kernel<OutF32, 2><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        case 3: gemv_fp8_kernel<OutF32, 3><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        case 4: gemv_fp8_kernel<OutF32, 4><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        case 5: gemv_fp8_kernel<OutF32, 5><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        case 6: gemv_fp8_kernel<OutF32, 6><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        case 7: gemv_fp8_kernel<OutF32, 7><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
        default: gemv_fp8_kernel<OutF32, 8><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, out, w.n, w.k); break;
      }
    };

    if (w.format == WeightFormat::BF16) {
      if (out_f32) launch_bf16.template operator()<true>();
      else launch_bf16.template operator()<false>();
    } else if (w.format == WeightFormat::FP8_ROW) {
      if (out_f32) launch_fp8.template operator()<true>();
      else launch_fp8.template operator()<false>();
    } else {
      const int blocks = (w.n + kGemvWarps - 1) / kGemvWarps;
      if (out_f32) {
        gemv_nvfp4_kernel<true><<<blocks, kGemvWarps * 32, 0, stream>>>(
            x, static_cast<const std::uint8_t*>(w.data), static_cast<const std::uint8_t*>(w.scales),
            w.scale2, out, T, w.n, w.k);
      } else {
        gemv_nvfp4_kernel<false><<<blocks, kGemvWarps * 32, 0, stream>>>(
            x, static_cast<const std::uint8_t*>(w.data), static_cast<const std::uint8_t*>(w.scales),
            w.scale2, out, T, w.n, w.k);
      }
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }

  // Native Tensor-Core FP8 prefill paths (sm_80+ A16 MMA for 9 <= T < 256, sm_89+ 1x64
  // block-scaled FP8 m16n8k32 MMA for T >= 256) -- eliminates BF16 weight dequant round-trip!
  if (w.format == WeightFormat::FP8_ROW && (w.k % 64) == 0 && (w.n % 8) == 0) {
    const int sm = current_device_sm();
    const auto* wd = static_cast<const std::uint8_t*>(w.data);
    const auto* ws = static_cast<const float*>(w.scales);

    auto launch_fp8_a16 = [&](const __nv_bfloat16* x_sub, void* out_sub, int T_sub) {
      const int row_tiles = (w.n + 63) / 64;
      if (T_sub <= 48) {
        const int tok_tiles = (T_sub + 31) / 32;
        if (out_f32) {
          fp8_a16_gemm_mma_kernel<true, 32, 2, 4>
              <<<dim3(tok_tiles, row_tiles), 128, 0, stream>>>(x_sub, wd, ws, out_sub, T_sub, w.n,
                                                               w.k);
        } else {
          fp8_a16_gemm_mma_kernel<false, 32, 2, 4>
              <<<dim3(tok_tiles, row_tiles), 128, 0, stream>>>(x_sub, wd, ws, out_sub, T_sub, w.n,
                                                               w.k);
        }
      } else {
        const int tok_tiles = (T_sub + 63) / 64;
        if (out_f32) {
          fp8_a16_gemm_mma_kernel<true, 64, 4, 2>
              <<<dim3(tok_tiles, row_tiles), 256, 0, stream>>>(x_sub, wd, ws, out_sub, T_sub, w.n,
                                                               w.k);
        } else {
          fp8_a16_gemm_mma_kernel<false, 64, 4, 2>
              <<<dim3(tok_tiles, row_tiles), 256, 0, stream>>>(x_sub, wd, ws, out_sub, T_sub, w.n,
                                                               w.k);
        }
      }
      QWUNNER_CUDA_CHECK(cudaGetLastError());
    };

    if (T >= 256 && sm >= 89 && (w.k % 128) == 0 && dequant_ws != nullptr) {
      const std::size_t per_tok =
          static_cast<std::size_t>(w.k) + static_cast<std::size_t>(w.k / 64) * sizeof(float);
      const std::size_t avail = (dequant_ws_bytes > 512) ? (dequant_ws_bytes - 512) : 0;
      const int max_t = static_cast<int>(avail / per_tok);
      const int chunk_t = (max_t >= T) ? T : ((max_t / 64) * 64);
      if (chunk_t >= 256) {
        const int k_blocks = w.k / 64;
        for (int t0 = 0; t0 < T; t0 += chunk_t) {
          const int tn = std::min(chunk_t, T - t0);
          const __nv_bfloat16* x_sub = x + static_cast<std::int64_t>(t0) * w.k;
          void* out_sub = out_f32
                              ? static_cast<void*>(static_cast<float*>(out) +
                                                   static_cast<std::int64_t>(t0) * w.n)
                              : static_cast<void*>(static_cast<__nv_bfloat16*>(out) +
                                                   static_cast<std::int64_t>(t0) * w.n);
          if (tn < 128) {
            launch_fp8_a16(x_sub, out_sub, tn);
            continue;
          }
          auto* act_codes = static_cast<std::uint8_t*>(dequant_ws);
          const std::size_t code_bytes =
              (static_cast<std::size_t>(tn) * w.k + 255) & ~std::size_t{255};
          auto* act_scales = reinterpret_cast<float*>(act_codes + code_bytes);

          const std::int64_t total_blks = static_cast<std::int64_t>(tn) * k_blocks;
          const unsigned qgrid = static_cast<unsigned>((total_blks + 31) / 32);
          fp8_a8_quantize_block64_kernel<<<qgrid, 256, 0, stream>>>(
              x_sub, act_codes, act_scales, tn, k_blocks);

          const int tok_tiles = (tn + 63) / 64;
          if (w.n >= 128) {
            const int row_tiles = (w.n + 127) / 128;
            if (out_f32) {
              fp8_block64_mma_kernel<true, 128, 4, 2>
                  <<<row_tiles * tok_tiles, 256, 0, stream>>>(
                      act_codes, act_scales, wd, ws, out_sub, tn, w.n, w.k);
            } else {
              fp8_block64_mma_kernel<false, 128, 4, 2>
                  <<<row_tiles * tok_tiles, 256, 0, stream>>>(
                      act_codes, act_scales, wd, ws, out_sub, tn, w.n, w.k);
            }
          } else {
            const int row_tiles = (w.n + 63) / 64;
            if (out_f32) {
              fp8_block64_mma_kernel<true, 64, 2, 3>
                  <<<row_tiles * tok_tiles, 128, 0, stream>>>(
                      act_codes, act_scales, wd, ws, out_sub, tn, w.n, w.k);
            } else {
              fp8_block64_mma_kernel<false, 64, 2, 3>
                  <<<row_tiles * tok_tiles, 128, 0, stream>>>(
                      act_codes, act_scales, wd, ws, out_sub, tn, w.n, w.k);
            }
          }
          QWUNNER_CUDA_CHECK(cudaGetLastError());
        }
        return;
      }
    }

    if (sm >= 80) {
      launch_fp8_a16(x, out, T);
      return;
    }
  }

  // Prefill / large-T path: cuBLAS GEMM in BF16 with FP32 accumulation (tiled if workspace is smaller than N*K).
  if (!cublas) throw std::runtime_error("linear_forward: cublasHandle required for T > 8");
  check_cublas(cublasSetStream(cublas, stream), "cublasSetStream");

  const float alpha = 1.0f, beta = 0.0f;
  const cudaDataType_t out_ty = out_f32 ? CUDA_R_32F : CUDA_R_16BF;

  if (w.format == WeightFormat::BF16) {
    // Row-major out[T, N] = x[T, K] @ W[N, K]^T  <==>  Col-major out^T[N, T] = W^T^T[N, K] @ x^T[K, T]
    check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, w.n, T, w.k, &alpha, w.data,
                              CUDA_R_16BF, w.k, x, CUDA_R_16BF, w.k, &beta, out, out_ty, w.n,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "cublasGemmEx(BF16)");
    return;
  }

  const std::size_t row_bytes = static_cast<std::size_t>(w.k) * sizeof(__nv_bfloat16);
  const std::int32_t max_rows =
      dequant_ws ? static_cast<std::int32_t>(dequant_ws_bytes / row_bytes) : 0;
  if (max_rows <= 0) {
    throw std::runtime_error("linear_forward: insufficient dequant workspace for prefill");
  }
  auto* w_bf16 = static_cast<__nv_bfloat16*>(dequant_ws);
  for (std::int32_t r0 = 0; r0 < w.n; r0 += max_rows) {
    const std::int32_t rn = std::min(max_rows, w.n - r0);
    LinearWeight slice = w;
    slice.n = rn;
    if (w.format == WeightFormat::FP8_ROW) {
      slice.data = static_cast<const std::uint8_t*>(w.data) + static_cast<std::int64_t>(r0) * w.k;
      slice.scales = static_cast<const float*>(w.scales) + r0;
    } else {
      slice.data =
          static_cast<const std::uint8_t*>(w.data) + static_cast<std::int64_t>(r0) * (w.k >> 1);
      slice.scales =
          static_cast<const std::uint8_t*>(w.scales) + static_cast<std::int64_t>(r0) * (w.k >> 4);
    }
    dequantize_weight_to_bf16(slice, w_bf16, stream);
    void* out_ptr = out_f32 ? static_cast<void*>(static_cast<float*>(out) + r0)
                            : static_cast<void*>(static_cast<__nv_bfloat16*>(out) + r0);
    check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, rn, T, w.k, &alpha, w_bf16,
                              CUDA_R_16BF, w.k, x, CUDA_R_16BF, w.k, &beta, out_ptr, out_ty, w.n,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "cublasGemmEx(dequant)");
  }
}

void quantize_bf16_to_fp8_row(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                              std::uint8_t* codes_out, float* scales_out, cudaStream_t stream) {
  quant_fp8_row_kernel<<<n, 256, 0, stream>>>(src, n, k, codes_out, scales_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

float quantize_bf16_to_nvfp4_g16(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 cudaStream_t stream) {
  if (k % 16 != 0) throw std::invalid_argument("quantize_bf16_to_nvfp4_g16: K must be multiple of 16");
  // Reuse one 4-byte device scalar per device to avoid 768x cudaMalloc/cudaFree during load!
  // Track cuda_device_epoch() so cudaDeviceReset() on model unload cleanly resets cached pointers.
  static std::mutex s_dmax_mu;
  static std::uint64_t s_dmax_epoch = 0;
  static float* s_dmax[16] = {};
  int dev = 0;
  QWUNNER_CUDA_CHECK(cudaGetDevice(&dev));
  float* d_max = nullptr;
  bool owned = false;
  {
    std::lock_guard<std::mutex> lk(s_dmax_mu);
    const std::uint64_t cur_epoch = qwunner::cuda_device_epoch();
    if (s_dmax_epoch != cur_epoch) {
      std::memset(s_dmax, 0, sizeof(s_dmax));
      s_dmax_epoch = cur_epoch;
    }
    if (dev >= 0 && dev < 16) {
      if (!s_dmax[dev]) {
        QWUNNER_CUDA_CHECK(cudaMalloc(&s_dmax[dev], sizeof(float)));
      }
      d_max = s_dmax[dev];
    }
  }
  if (!d_max) {
    QWUNNER_CUDA_CHECK(cudaMalloc(&d_max, sizeof(float)));
    owned = true;
  }
  QWUNNER_CUDA_CHECK(cudaMemsetAsync(d_max, 0, sizeof(float), stream));
  const std::int64_t total = static_cast<std::int64_t>(n) * k;
  const int blocks_max = static_cast<int>(std::min<std::int64_t>((total + 255) / 256, 1024));
  absmax_bf16_kernel<<<blocks_max, 256, 0, stream>>>(src, total, d_max);
  float h_max = 0.f;
  QWUNNER_CUDA_CHECK(cudaMemcpyAsync(&h_max, d_max, sizeof(float), cudaMemcpyDeviceToHost, stream));
  QWUNNER_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (owned) cudaFree(d_max);

  const float scale2 = (h_max > 0.f) ? (h_max / (6.0f * 448.0f)) : 1.0f;
  const std::int64_t n_groups = static_cast<std::int64_t>(n) * (k >> 4);
  const int blocks_q = static_cast<int>((n_groups + 255) / 256);
  quant_nvfp4_g16_kernel<<<blocks_q, 256, 0, stream>>>(src, n, k, scale2, codes_out, scales_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
  return scale2;
}

void embed_gather(const __nv_bfloat16* embed_table, const std::int32_t* tokens, std::int32_t T,
                  std::int32_t hidden, std::int32_t streams, std::int32_t vocab, float* X_out,
                  __nv_bfloat16* emb_out, cudaStream_t stream) {
  if (T <= 0) return;
  embed_gather_kernel<<<T, 256, 0, stream>>>(embed_table, tokens, T, hidden, streams, vocab, X_out,
                                             emb_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm(const void* x, bool x_f32, const float* weight, std::int32_t T, std::int32_t hidden,
             float eps, __nv_bfloat16* out, cudaStream_t stream) {
  if (T <= 0) return;
  if (x_f32) {
    rmsnorm_kernel<true><<<T, 256, 0, stream>>>(x, weight, T, hidden, eps, out);
  } else {
    rmsnorm_kernel<false><<<T, 256, 0, stream>>>(x, weight, T, hidden, eps, out);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void swiglu_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, std::int32_t T,
                  std::int32_t inter, __nv_bfloat16* out, cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * inter;
  if (n <= 0) return;
  swiglu_split_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(gate, up, n, out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void swiglu_packed(const __nv_bfloat16* gate_up, std::int32_t T, std::int32_t inter,
                   __nv_bfloat16* out, cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * inter;
  if (n <= 0) return;
  swiglu_packed_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(gate_up, T, inter, out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void residual_add(float* dst, const void* src, bool src_f32, std::int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  const int blocks = static_cast<int>((n + 255) / 256);
  if (src_f32) residual_add_kernel<true><<<blocks, 256, 0, stream>>>(dst, src, n);
  else residual_add_kernel<false><<<blocks, 256, 0, stream>>>(dst, src, n);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void shared_expert_add(float* dst, const __nv_bfloat16* shared, const float* gate_logit,
                       std::int32_t gate_stride, std::int32_t T, std::int32_t hidden,
                       cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * hidden;
  if (n <= 0) return;
  shared_expert_add_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
      dst, shared, gate_logit, gate_stride, T, hidden);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void mtp_merge_streams(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, float* X_out,
                       cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * streams * hidden;
  if (n <= 0) return;
  mtp_merge_streams_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
      h_proj, e_proj, T, hidden, streams, X_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void linear_gr_down_silu_quarter(const __nv_bfloat16* Xn, std::int32_t T, const LinearWeight& w_down,
                                 float* down_f32_ws, __nv_bfloat16* r_out, cublasHandle_t cublas,
                                 void* dequant_ws, std::size_t dequant_ws_bytes,
                                 cudaStream_t stream) {
  if (T <= 0 || w_down.n <= 0 || w_down.k <= 0) return;
  if (T <= 8 && w_down.format == WeightFormat::FP8_ROW && (w_down.k % 16) == 0) {
    const auto* wd = static_cast<const std::uint8_t*>(w_down.data);
    const auto* ws = static_cast<const float*>(w_down.scales);
    constexpr int kWpr = 4;
    const int blocks = (w_down.n + (kGemvWarps / kWpr) - 1) / (kGemvWarps / kWpr);
    switch (T) {
      case 1: gemv_fp8_ksplit_kernel<false, 1, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      case 2: gemv_fp8_ksplit_kernel<false, 2, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      case 3: gemv_fp8_ksplit_kernel<false, 3, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      case 4: gemv_fp8_ksplit_kernel<false, 4, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      case 5: gemv_fp8_ksplit_kernel<false, 5, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      case 6: gemv_fp8_ksplit_kernel<false, 6, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      case 7: gemv_fp8_ksplit_kernel<false, 7, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
      default: gemv_fp8_ksplit_kernel<false, 8, kWpr, true><<<blocks, kGemvWarps * 32, 0, stream>>>(Xn, wd, ws, r_out, w_down.n, w_down.k); break;
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }
  linear_forward(Xn, T, w_down, down_f32_ws, /*out_f32=*/true, cublas, dequant_ws, dequant_ws_bytes,
                 stream);
  gr_silu_quarter(down_f32_ws, T, w_down.n, r_out, stream);
}

void linear_gr_up_mix(const __nv_bfloat16* r, const __nv_bfloat16* Xn, std::int32_t T,
                      std::int32_t hidden, std::int32_t streams, const LinearWeight& w_up,
                      float* up_f32_ws, __nv_bfloat16* mix_out, cublasHandle_t cublas,
                      void* dequant_ws, std::size_t dequant_ws_bytes, cudaStream_t stream) {
  if (T <= 0 || hidden <= 0 || streams <= 0) return;
  if (T <= 8 && w_up.format == WeightFormat::FP8_ROW && (w_up.k % 8) == 0 &&
      w_up.n == streams * hidden) {
    const auto* wd = static_cast<const std::uint8_t*>(w_up.data);
    const auto* ws = static_cast<const float*>(w_up.scales);
    const int blocks = (hidden + kGemvWarps - 1) / kGemvWarps;
    switch (T) {
      case 1: gemv_fp8_gr_up_mix_kernel<1><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      case 2: gemv_fp8_gr_up_mix_kernel<2><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      case 3: gemv_fp8_gr_up_mix_kernel<3><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      case 4: gemv_fp8_gr_up_mix_kernel<4><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      case 5: gemv_fp8_gr_up_mix_kernel<5><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      case 6: gemv_fp8_gr_up_mix_kernel<6><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      case 7: gemv_fp8_gr_up_mix_kernel<7><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
      default: gemv_fp8_gr_up_mix_kernel<8><<<blocks, kGemvWarps * 32, 0, stream>>>(r, Xn, wd, ws, hidden, streams, w_up.k, mix_out); break;
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }
  linear_forward(r, T, w_up, up_f32_ws, /*out_f32=*/true, cublas, dequant_ws, dequant_ws_bytes,
                 stream);
  gr_mix(up_f32_ws, Xn, T, hidden, streams, mix_out, stream);
}

void linear_gate_up_swiglu(const __nv_bfloat16* x, std::int32_t T, std::int32_t inter,
                           const LinearWeight& w_gate_up, __nv_bfloat16* gate_up_ws,
                           __nv_bfloat16* act_out, cublasHandle_t cublas, void* dequant_ws,
                           std::size_t dequant_ws_bytes, cudaStream_t stream) {
  if (T <= 0 || inter <= 0) return;
  if (T <= 8 && w_gate_up.format == WeightFormat::FP8_ROW && (w_gate_up.k % 16) == 0 &&
      w_gate_up.n == 2 * inter) {
    const auto* wd = static_cast<const std::uint8_t*>(w_gate_up.data);
    const auto* ws = static_cast<const float*>(w_gate_up.scales);
    constexpr int kWpr = 2;
    const int blocks = (inter + (kGemvWarps / kWpr) - 1) / (kGemvWarps / kWpr);
    switch (T) {
      case 1: gemv_fp8_gate_up_swiglu_kernel<1, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      case 2: gemv_fp8_gate_up_swiglu_kernel<2, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      case 3: gemv_fp8_gate_up_swiglu_kernel<3, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      case 4: gemv_fp8_gate_up_swiglu_kernel<4, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      case 5: gemv_fp8_gate_up_swiglu_kernel<5, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      case 6: gemv_fp8_gate_up_swiglu_kernel<6, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      case 7: gemv_fp8_gate_up_swiglu_kernel<7, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
      default: gemv_fp8_gate_up_swiglu_kernel<8, kWpr><<<blocks, kGemvWarps * 32, 0, stream>>>(x, wd, ws, inter, w_gate_up.k, act_out); break;
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }
  linear_forward(x, T, w_gate_up, gate_up_ws, false, cublas, dequant_ws, dequant_ws_bytes, stream);
  swiglu_packed(gate_up_ws, T, inter, act_out, stream);
}

}  // namespace qwunner::kernels
