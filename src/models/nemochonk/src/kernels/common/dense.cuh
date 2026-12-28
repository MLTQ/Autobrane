#pragma once

// Core dense BF16, Block-1x32 MXFP8-E4M3+UE8M0, RMSNorm, LayerNorm, and Clamped-ReLU2 kernels
// for Mistral 5 ("NemoChonk") on sm_75 / sm_89 / sm_120a.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kernels/common/mxfp4.cuh"

namespace lechaton::kernels {

#ifdef __CUDACC__

// Exact FP8 E4M3FN byte -> FP32 decode (portable across sm_75, sm_89, sm_120a).
__device__ __forceinline__ float fp8_e4m3_to_f32(std::uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __nv_fp8_storage_t st = raw;
  return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&st));
#else
  const std::uint32_t s = (raw >> 7) & 1u;
  const std::uint32_t e = (raw >> 3) & 0xFu;
  const std::uint32_t m = raw & 7u;
  if (e == 15u && m == 7u) return 0.0f;  // NaN guard
  float val = 0.0f;
  if (e == 0u) {
    val = ldexpf(static_cast<float>(m), -9);  // subnormal: m * 2^-9
  } else {
    val = ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
  }
  return s ? -val : val;
#endif
}

// Exact FP32 -> FP8 E4M3FN byte encode (RTNE, clamped to [-448, 448]).
__device__ __forceinline__ std::uint8_t f32_to_fp8_e4m3(float v) {
  if (v > 448.0f) v = 448.0f;
  if (v < -448.0f) v = -448.0f;
  __nv_fp8_e4m3 q(v);
  return *reinterpret_cast<const std::uint8_t*>(&q);
}

// Upward power-of-two scale (exact match to Mistral `indexer.py` & `sparse_mqa_fp8_cache.py`):
//   scale = ceil_pow2(max(amax, amax_floor) / 448.0f)
__device__ __forceinline__ float ceil_pow2_fp8_scale(float amax, float amax_floor) {
  const float a = fmaxf(amax, amax_floor);
  const float raw = a * (1.0f / 448.0f);
  if (raw <= 0.0f) return 0.0f;
  const std::uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
  return __uint_as_float(bits);
}

// Fast FP8x2 E4M3FN -> float2 decode (hardware cvt.rn.f16x2.e4m3x2 on sm_89+, portable on sm_75).
__device__ __forceinline__ float2 fp8x2_e4m3_to_f32x2(std::uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const __nv_fp8x2_storage_t st = raw2;
  const __half2 h2 = static_cast<__half2>(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&st));
  return __half22float2(h2);
#else
  return make_float2(fp8_e4m3_to_f32(static_cast<std::uint8_t>(raw2 & 0xFFu)),
                     fp8_e4m3_to_f32(static_cast<std::uint8_t>((raw2 >> 8) & 0xFFu)));
#endif
}

// ── Online BF16 + optional F32 qscale_weight [M, K/32] -> MXFP8 (uint8 [M, K] + UE8M0 [M, K/32])
// When `qscale_f32 == nullptr`, computes exact per-block upward power-of-two scale dynamically.
static __global__ void quantize_bf16_to_mxfp8_1x32_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ qscale_f32,
    std::uint8_t* __restrict__ w_fp8,
    std::uint8_t* __restrict__ s_ue8m0,
    int M,
    int K) {
  const int k_blocks = K >> 5;
  const std::size_t blk_id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_blocks = static_cast<std::size_t>(M) * static_cast<std::size_t>(k_blocks);
  if (blk_id >= total_blocks) return;

  const std::size_t base = blk_id << 5;
  float sc = 0.0f;
  if (qscale_f32 != nullptr) {
    sc = qscale_f32[blk_id];
  } else {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      amax = fmaxf(amax, fabsf(__bfloat162float(w_bf16[base + i])));
    }
    sc = ceil_pow2_fp8_scale(amax, 1e-12f);
  }
  const std::uint32_t bits = __float_as_uint(sc);
  const std::uint8_t e8m0 = static_cast<std::uint8_t>((bits >> 23) & 0xFFu);
  s_ue8m0[blk_id] = e8m0;
  const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  for (int i = 0; i < 32; ++i) {
    const float v = __bfloat162float(w_bf16[base + i]) * inv_sc;
    w_fp8[base + i] = f32_to_fp8_e4m3(v);
  }
}

inline void launch_quantize_bf16_to_mxfp8_1x32(
    const __nv_bfloat16* w_bf16, const float* qscale_f32,
    std::uint8_t* w_fp8, std::uint8_t* s_ue8m0, int M, int K,
    cudaStream_t stream = nullptr) {
  const std::size_t total_blocks = static_cast<std::size_t>(M) * static_cast<std::size_t>(K >> 5);
  constexpr int kThreads = 256;
  const int grid = static_cast<int>((total_blocks + kThreads - 1) / kThreads);
  quantize_bf16_to_mxfp8_1x32_kernel<<<grid, kThreads, 0, stream>>>(
      w_bf16, qscale_f32, w_fp8, s_ue8m0, M, K);
}

// ── Vectorized uint4 BF16 GEMV / small-T GEMM (TB=1..4): reads weights ONCE across TB tokens ──
template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void bf16_gemm_small_t_f32_kernel(
    const __nv_bfloat16* __restrict__ weight,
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
    const int total_f4 = (TB * K) >> 2;
    for (int i = tid; i < total_f4; i += kThreads) sm4[i] = x4[i];
    __syncthreads();
  }

  const float* xp = cache_x ? sm_x : x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  float acc[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  const uint4* w8 = reinterpret_cast<const uint4*>(
      weight + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const int groups8 = K >> 3;  // 8 BF16 elements = 16 bytes per uint4
  for (int g = lane; g < groups8; g += 32) {
    const uint4 packed = w8[g];
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const float4* xf = reinterpret_cast<const float4*>(xp + t * K + (g << 3));
      const float4 x01 = xf[0];
      const float4 x23 = xf[1];
      acc[t] = fmaf(w0.x, x01.x, acc[t]);
      acc[t] = fmaf(w0.y, x01.y, acc[t]);
      acc[t] = fmaf(w1.x, x01.z, acc[t]);
      acc[t] = fmaf(w1.y, x01.w, acc[t]);
      acc[t] = fmaf(w2.x, x23.x, acc[t]);
      acc[t] = fmaf(w2.y, x23.y, acc[t]);
      acc[t] = fmaf(w3.x, x23.z, acc[t]);
      acc[t] = fmaf(w3.y, x23.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);
    if (lane == 0) {
      y[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] = acc[t];
    }
  }
}

inline void launch_bf16_matvec_f32(
    const __nv_bfloat16* weight, const float* x, float* y, int T, int M, int K,
    cudaStream_t stream = nullptr) {
  auto run_warps = [&](auto warps_tag) {
    constexpr int kWarps = decltype(warps_tag)::value;
    const int blocks = (M + kWarps - 1) / kWarps;
    int t0 = 0;
    while (t0 < T) {
      const int tb = (T - t0 >= 4) ? 4 : (T - t0);
      const float* xt = x + static_cast<std::size_t>(t0) * static_cast<std::size_t>(K);
      float* yt = y + static_cast<std::size_t>(t0) * static_cast<std::size_t>(M);
      const bool cache_x = (tb * K <= 12288);
      const std::size_t smem = cache_x ? (static_cast<std::size_t>(tb * K) * sizeof(float)) : 0ULL;
      if (tb == 1) {
        bf16_gemm_small_t_f32_kernel<1, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight, xt, yt, M, K, cache_x);
      } else if (tb == 2) {
        bf16_gemm_small_t_f32_kernel<2, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight, xt, yt, M, K, cache_x);
      } else if (tb == 3) {
        bf16_gemm_small_t_f32_kernel<3, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight, xt, yt, M, K, cache_x);
      } else {
        bf16_gemm_small_t_f32_kernel<4, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight, xt, yt, M, K, cache_x);
      }
      t0 += tb;
    }
  };
  if (M >= 2048) {
    run_warps(std::integral_constant<int, 8>{});
  } else {
    run_warps(std::integral_constant<int, 4>{});
  }
}

__device__ __forceinline__ uint4 dense_ldg_stream_u4(const uint4* ptr) {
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

// ── Block-1x32 MXFP8-E4M3 + UE8M0 GEMV / small-T GEMM (TB=1..4) ──────────────────────────────
// 100% coalesced 512-byte warp loads + L2::256B streaming + padded 5-float4 half-block SMEM
// stride (gcd(5, 8) == 1 -> ZERO LDS.128 bank conflicts!) + sm_89 hardware fp8x2->half2 decode.
constexpr int kMx8HalfBlockF4 = 5;

template <int TB, int WARPS_PER_BLOCK = 8>
__global__ void mxfp8_1x32_gemm_small_t_f32_kernel(
    const std::uint8_t* __restrict__ weight_fp8,
    const std::uint8_t* __restrict__ scales_ue8m0,  // [M, K/32]
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    bool cache_x) {
  extern __shared__ float sm_x[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k_half_blocks = K >> 4;  // 16 FP8 weights = 1 uint4 per lane -> 100% coalesced!
  const int tok_stride_f4 = k_half_blocks * kMx8HalfBlockF4;
  if (cache_x) {
    float4* sm4 = reinterpret_cast<float4*>(sm_x);
    const int k4 = K >> 2;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * static_cast<std::size_t>(K));
      float4* sm_t = sm4 + static_cast<std::size_t>(t) * static_cast<std::size_t>(tok_stride_f4);
      for (int i = tid; i < k4; i += kThreads) {
        sm_t[(i >> 2) * kMx8HalfBlockF4 + (i & 3)] = x4[i];
      }
    }
    __syncthreads();
  }

  const float4* sm4_ro = reinterpret_cast<const float4*>(sm_x);
  const float4* x4_ro = reinterpret_cast<const float4*>(x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const int k_blocks = K >> 5;
  const uint4* w_row4 = reinterpret_cast<const uint4*>(
      weight_fp8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const std::uint8_t* s_row =
      scales_ue8m0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_blocks);

  float acc[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  for (int hb = lane; hb < k_half_blocks; hb += 32) {
    const uint4 p = dense_ldg_stream_u4(w_row4 + hb);
    const float sc = ue8m0_to_f32(__ldg(s_row + (hb >> 1)));
    const std::uint32_t words[4] = {p.x, p.y, p.z, p.w};

    float2 w_lo[4];
    float2 w_hi[4];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      w_lo[wi] = fp8x2_e4m3_to_f32x2(static_cast<std::uint16_t>(u & 0xFFFFu));
      w_hi[wi] = fp8x2_e4m3_to_f32x2(static_cast<std::uint16_t>((u >> 16) & 0xFFFFu));
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const float4* xb4 = cache_x
          ? (sm4_ro + static_cast<std::size_t>(t) * static_cast<std::size_t>(tok_stride_f4) + hb * kMx8HalfBlockF4)
          : (x4_ro + ((static_cast<std::size_t>(t) * static_cast<std::size_t>(K)) >> 2) + (hb << 2));
      float bacc0 = 0.0f, bacc1 = 0.0f;
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const float4 xv = xb4[wi];
        bacc0 = fmaf(w_lo[wi].x, xv.x, bacc0);
        bacc1 = fmaf(w_lo[wi].y, xv.y, bacc1);
        bacc0 = fmaf(w_hi[wi].x, xv.z, bacc0);
        bacc1 = fmaf(w_hi[wi].y, xv.w, bacc1);
      }
      acc[t] = fmaf(bacc0 + bacc1, sc, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);
    if (lane == 0) {
      y[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] = acc[t];
    }
  }
}

inline void launch_mxfp8_1x32_matvec_f32(
    const std::uint8_t* weight_fp8, const std::uint8_t* scales_ue8m0,
    const float* x, float* y, int T, int M, int K, cudaStream_t stream = nullptr) {
  auto run_warps = [&](auto warps_tag) {
    constexpr int kWarps = decltype(warps_tag)::value;
    const int blocks = (M + kWarps - 1) / kWarps;
    int t0 = 0;
    while (t0 < T) {
      const int tb = (T - t0 >= 4) ? 4 : (T - t0);
      const float* xt = x + static_cast<std::size_t>(t0) * static_cast<std::size_t>(K);
      float* yt = y + static_cast<std::size_t>(t0) * static_cast<std::size_t>(M);
      const std::size_t smem_need =
          static_cast<std::size_t>(tb) * static_cast<std::size_t>(K >> 4) *
          static_cast<std::size_t>(kMx8HalfBlockF4) * sizeof(float4);
      const bool cache_x = (smem_need <= 49152ULL);
      const std::size_t smem = cache_x ? smem_need : 0ULL;
      if (tb == 1) {
        mxfp8_1x32_gemm_small_t_f32_kernel<1, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight_fp8, scales_ue8m0, xt, yt, M, K, cache_x);
      } else if (tb == 2) {
        mxfp8_1x32_gemm_small_t_f32_kernel<2, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight_fp8, scales_ue8m0, xt, yt, M, K, cache_x);
      } else if (tb == 3) {
        mxfp8_1x32_gemm_small_t_f32_kernel<3, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight_fp8, scales_ue8m0, xt, yt, M, K, cache_x);
      } else {
        mxfp8_1x32_gemm_small_t_f32_kernel<4, kWarps><<<blocks, kWarps * 32, smem, stream>>>(
            weight_fp8, scales_ue8m0, xt, yt, M, K, cache_x);
      }
      t0 += tb;
    }
  };
  if (M >= 2048) {
    run_warps(std::integral_constant<int, 8>{});
  } else {
    run_warps(std::integral_constant<int, 4>{});
  }
}

// ── RMSNorm (no bias, BF16 weight): y = x * rsqrt(mean(x^2) + eps) * weight ──────────────────
static __global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ y,
    int D,
    float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);
  const float* xr = x + static_cast<std::size_t>(tok) * static_cast<std::size_t>(D);
  float* yr = y + static_cast<std::size_t>(tok) * static_cast<std::size_t>(D);

  float ss = 0.0f;
  for (int i = tid; i < D; i += stride) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  // Warp + block reduction
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  __shared__ float sm[32];
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (stride >> 5)) ? sm[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int i = tid; i < D; i += stride) {
    yr[i] = xr[i] * inv * __bfloat162float(weight[i]);
  }
}

inline void launch_rmsnorm_f32(
    const float* x, const __nv_bfloat16* weight, float* y, int T, int D, float eps,
    cudaStream_t stream = nullptr) {
  const int threads = (D >= 1024) ? 256 : 128;
  rmsnorm_f32_kernel<<<T, threads, 0, stream>>>(x, weight, y, D, eps);
}

// ── LayerNorm (mean-subtracted + BF16 weight & bias, used by DSA Indexer) ────────────────────
static __global__ void layernorm_f32_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ y,
    int D,
    float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);
  const float* xr = x + static_cast<std::size_t>(tok) * static_cast<std::size_t>(D);
  float* yr = y + static_cast<std::size_t>(tok) * static_cast<std::size_t>(D);

  float sum = 0.0f;
  for (int i = tid; i < D; i += stride) sum += xr[i];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  __shared__ float sm[32];
  __shared__ float sm_mean;
  __shared__ float sm_rstd;
  if ((tid & 31) == 0) sm[tid >> 5] = sum;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (stride >> 5)) ? sm[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (tid == 0) sm_mean = v / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = sm_mean;

  float var = 0.0f;
  for (int i = tid; i < D; i += stride) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
  if ((tid & 31) == 0) sm[tid >> 5] = var;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (stride >> 5)) ? sm[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (tid == 0) sm_rstd = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float rstd = sm_rstd;
  for (int i = tid; i < D; i += stride) {
    yr[i] = (xr[i] - mean) * rstd * __bfloat162float(weight[i]) + __bfloat162float(bias[i]);
  }
}

inline void launch_layernorm_f32(
    const float* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float* y,
    int T, int D, float eps, cudaStream_t stream = nullptr) {
  const int threads = (D >= 512) ? 256 : 128;
  layernorm_f32_kernel<<<T, threads, 0, stream>>>(x, weight, bias, y, D, eps);
}

// ── Clamped Squared-ReLU elementwise: out[i] = relu(scale * tanh(x[i] / scale))^2 ────────────
static __global__ void clamped_relu2_f32_kernel(
    const float* __restrict__ x, float* __restrict__ y, std::size_t n,
    float clamp_scale, float inv_clamp_scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  y[idx] = clamped_relu2_val(x[idx], clamp_scale, inv_clamp_scale);
}

inline void launch_clamped_relu2_f32(
    const float* x, float* y, std::size_t n, float clamp_scale = 16.0f,
    cudaStream_t stream = nullptr) {
  constexpr int kThreads = 256;
  const int grid = static_cast<int>((n + kThreads - 1) / kThreads);
  clamped_relu2_f32_kernel<<<grid, kThreads, 0, stream>>>(
      x, y, n, clamp_scale, 1.0f / clamp_scale);
}

// ── Vector add: dst[i] = a[i] + b[i] ─────────────────────────────────────────────────────────
static __global__ void vec_add_f32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst,
    std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = a[idx] + b[idx];
}

inline void launch_vec_add_f32(
    const float* a, const float* b, float* dst, std::size_t n, cudaStream_t stream = nullptr) {
  constexpr int kThreads = 256;
  vec_add_f32_kernel<<<static_cast<int>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      a, b, dst, n);
}

#endif  // __CUDACC__

}  // namespace lechaton::kernels
