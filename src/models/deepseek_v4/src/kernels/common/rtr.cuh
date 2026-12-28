#pragma once

// High-throughput sm_89 branchless CUDA decoders & fused GEMV kernels for LookAtMyQuant:
//   - RTR2 (2.0b), RTR2P5 (2.5b), RTR3 (3.0b), RTR3P5 (3.5b), RTR4 (4.0b)
//   - LM6  (6-bit Lloyd-Max for 129,280-vocab lm_head, with rotated input!)
//
// v2 sm_89 Optimizations:
//   - ZERO branches & ZERO funnel-shifts inside the inner 16-column trellis loop!
//     * RTR2 (32 bits / 16 cols): single uint32 word shifted left 2 bits/col!
//     * RTR4 (64 bits / 16 cols): two uint32 words shifted left 4 bits/col!
//     * RTR2P5 (40b), RTR3 (48b), RTR3P5 (56b): single 64-bit register `buf` pre-aligned once!
//   - Half-precision shared codebook (8 KiB) + float shared x (<=20 KiB) = <= 28 KiB total smem
//     -> 3+ CTAs/SM occupancy across all 128 SMs of primary GPU!

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "whalord/codec.h"

namespace whalord::kernels {

#ifdef __CUDACC__

template <int PERIOD, int STEP0, int STEP1>
__device__ __forceinline__ float rtr_dot_row_branchless(
    const std::uint32_t* __restrict__ row_codes,
    const float* __restrict__ sm_cb,
    const float* __restrict__ x_ptr,
    int K,
    int wpr,
    int lane) {
  constexpr int PERIOD_BITS = (PERIOD == 1) ? STEP0 : (STEP0 + STEP1);
  constexpr int COLS_PER_STEP = 16;
  constexpr int CHUNK_BITS = (COLS_PER_STEP / PERIOD) * PERIOD_BITS;  // 32, 40, 48, 56, or 64!

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int col0 = lane * COLS_PER_STEP; col0 < K; col0 += 32 * COLS_PER_STEP) {
    const int start_bit = (col0 / PERIOD) * PERIOD_BITS;
    const int wi = start_bit >> 5;
    const unsigned bo = static_cast<unsigned>(start_bit & 31);

    // Seed 12-bit state immediately before col0 (1 funnel-shift per 16 cols).
    std::uint32_t state = 0u;
    if (start_bit > 0) {
      const int wi0 = (start_bit - 1) >> 5;
      const unsigned bi0 = static_cast<unsigned>((start_bit - 1) & 31);
      const std::uint32_t wc = __ldg(&row_codes[wi0]);
      const std::uint32_t wp = (wi0 > 0) ? __ldg(&row_codes[wi0 - 1]) : 0u;
      state = __funnelshift_r(wc, wp, 31u - bi0) & 0xFFFu;
    }

    // Load 16 floats via 4 coalesced L1-cached float4 loads (ZERO 16-way smem bank conflicts!).
    const float4* x4 = reinterpret_cast<const float4*>(x_ptr + col0);
    const float4 xv0 = __ldg(&x4[0]);
    const float4 xv1 = __ldg(&x4[1]);
    const float4 xv2 = __ldg(&x4[2]);
    const float4 xv3 = __ldg(&x4[3]);

    if constexpr (CHUNK_BITS == 32) {
      // RTR2: 16 columns = 1 uint32 word, 4-wide state ILP + FP32 shared codebook!
      std::uint32_t w = __ldg(&row_codes[wi]);
      auto step4 = [&](const float4& xv) {
        const std::uint32_t s0 = ((state << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        const std::uint32_t s1 = ((s0 << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        const std::uint32_t s2 = ((s1 << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        const std::uint32_t s3 = ((s2 << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        state = s3;
        const float c0 = sm_cb[s0];
        const float c1 = sm_cb[s1];
        const float c2 = sm_cb[s2];
        const float c3 = sm_cb[s3];
        acc0 = fmaf(c0, xv.x, acc0);
        acc1 = fmaf(c1, xv.y, acc1);
        acc0 = fmaf(c2, xv.z, acc0);
        acc1 = fmaf(c3, xv.w, acc1);
      };
      step4(xv0);
      step4(xv1);
      step4(xv2);
      step4(xv3);
    } else if constexpr (CHUNK_BITS == 64) {
      // RTR4: 16 columns = 1 coalesced uint2 (64-bit) load, 4-wide state ILP!
      const uint2 w01 = __ldg(reinterpret_cast<const uint2*>(row_codes + wi));
      std::uint32_t w0 = w01.x;
      std::uint32_t w1 = w01.y;
      auto step4_r4 = [&](std::uint32_t& ww, const float4& xv) {
        const std::uint32_t s0 = ((state << 4) | (ww >> 28)) & 0xFFFu; ww <<= 4;
        const std::uint32_t s1 = ((s0 << 4) | (ww >> 28)) & 0xFFFu; ww <<= 4;
        const std::uint32_t s2 = ((s1 << 4) | (ww >> 28)) & 0xFFFu; ww <<= 4;
        const std::uint32_t s3 = ((s2 << 4) | (ww >> 28)) & 0xFFFu; ww <<= 4;
        state = s3;
        const float c0 = sm_cb[s0];
        const float c1 = sm_cb[s1];
        const float c2 = sm_cb[s2];
        const float c3 = sm_cb[s3];
        acc0 = fmaf(c0, xv.x, acc0);
        acc1 = fmaf(c1, xv.y, acc1);
        acc0 = fmaf(c2, xv.z, acc0);
        acc1 = fmaf(c3, xv.w, acc1);
      };
      step4_r4(w0, xv0);
      step4_r4(w0, xv1);
      step4_r4(w1, xv2);
      step4_r4(w1, xv3);
    } else {
      // RTR2P5 (40b), RTR3 (48b), RTR3P5 (56b): 1 MSB-aligned uint64, 4-wide state ILP!
      const std::uint32_t w0 = __ldg(&row_codes[wi]);
      const std::uint32_t w1 = (wi + 1 < wpr) ? __ldg(&row_codes[wi + 1]) : 0u;
      const std::uint32_t w2 = (wi + 2 < wpr) ? __ldg(&row_codes[wi + 2]) : 0u;
      const std::uint32_t hi = __funnelshift_l(w1, w0, bo);
      const std::uint32_t lo = __funnelshift_l(w2, w1, bo);
      std::uint64_t buf = (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
      constexpr int ST_E = STEP0;
      constexpr int ST_O = (PERIOD == 1) ? STEP0 : STEP1;
      auto step4_var = [&](const float4& xv) {
        const std::uint32_t s0 = ((state << ST_E) | static_cast<std::uint32_t>(buf >> (64 - ST_E))) & 0xFFFu; buf <<= ST_E;
        const std::uint32_t s1 = ((s0 << ST_O) | static_cast<std::uint32_t>(buf >> (64 - ST_O))) & 0xFFFu; buf <<= ST_O;
        const std::uint32_t s2 = ((s1 << ST_E) | static_cast<std::uint32_t>(buf >> (64 - ST_E))) & 0xFFFu; buf <<= ST_E;
        const std::uint32_t s3 = ((s2 << ST_O) | static_cast<std::uint32_t>(buf >> (64 - ST_O))) & 0xFFFu; buf <<= ST_O;
        state = s3;
        const float c0 = sm_cb[s0];
        const float c1 = sm_cb[s1];
        const float c2 = sm_cb[s2];
        const float c3 = sm_cb[s3];
        acc0 = fmaf(c0, xv.x, acc0);
        acc1 = fmaf(c1, xv.y, acc1);
        acc0 = fmaf(c2, xv.z, acc0);
        acc1 = fmaf(c3, xv.w, acc1);
      };
      step4_var(xv0);
      step4_var(xv1);
      step4_var(xv2);
      step4_var(xv3);
    }
  }

  float acc = acc0 + acc1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

template <int PERIOD, int STEP0, int STEP1, int WARPS_PER_BLOCK = 8, int ROWS_PER_WARP = 2, bool ACCUM = false>
__global__ void rtr_gemv_f32_kernel(
    const std::uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ codebook,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int M,
    int K,
    int wpr) {
  __shared__ float sm_cb[4096];  // 16 KiB FP32 codebook -> 1 entry/bank, zero __half2float, high occupancy!
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* cb4 = reinterpret_cast<const float4*>(codebook);
  float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
  for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::uint32_t* rc = codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(wpr);
    const float acc = rtr_dot_row_branchless<PERIOD, STEP0, STEP1>(rc, sm_cb, x_rot, K, wpr, lane);
    if (lane == 0) {
      const float val = acc * __half2float(scales[row]);
      if constexpr (ACCUM) y[row] += val;
      else y[row] = val;
    }
  }
}

template <int PERIOD, int STEP0, int STEP1, int WARPS_PER_BLOCK = 8, int ROWS_PER_WARP = 2>
__global__ void rtr_gate_up_swiglu_f32_kernel(
    const std::uint32_t* __restrict__ w1_codes,
    const __half* __restrict__ w1_scales,
    const std::uint32_t* __restrict__ w3_codes,
    const __half* __restrict__ w3_scales,
    const float* __restrict__ codebook,
    const float* __restrict__ x_rot,
    float* __restrict__ act_out,
    int M,
    int K,
    int wpr,
    float swiglu_limit,
    float route_weight) {
  __shared__ float sm_cb[4096];  // 16 KiB FP32 codebook -> 6 CTAs/SM on primary GPU, 4 CTAs/SM on sidecar GPU!
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* cb4 = reinterpret_cast<const float4*>(codebook);
  float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
  for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(wpr);
    const float g_raw = rtr_dot_row_branchless<PERIOD, STEP0, STEP1>(w1_codes + off, sm_cb, x_rot, K, wpr, lane);
    const float u_raw = rtr_dot_row_branchless<PERIOD, STEP0, STEP1>(w3_codes + off, sm_cb, x_rot, K, wpr, lane);
    if (lane == 0) {
      float g = g_raw * __half2float(w1_scales[row]);
      float u = u_raw * __half2float(w3_scales[row]);
      if (swiglu_limit > 0.0f) {
        if (g > swiglu_limit) g = swiglu_limit;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
      }
      act_out[row] = (g / (1.0f + expf(-g))) * u * route_weight;
    }
  }
}

template <bool ACCUM, int WARPS_PER_BLOCK, int ROWS_PER_WARP>
inline void launch_rtr_gemv_dispatch(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_rot,
    float* y,
    int M,
    int K,
    cudaStream_t stream) {
  const int blocks = (M + WARPS_PER_BLOCK * ROWS_PER_WARP - 1) / (WARPS_PER_BLOCK * ROWS_PER_WARP);
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), rate));
  switch (rate) {
    case WeightRate::RTR2:
      rtr_gemv_f32_kernel<1, 2, 2, WARPS_PER_BLOCK, ROWS_PER_WARP, ACCUM><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
          codes, scales, codebook, x_rot, y, M, K, wpr);
      break;
    case WeightRate::RTR2P5:
      rtr_gemv_f32_kernel<2, 2, 3, WARPS_PER_BLOCK, ROWS_PER_WARP, ACCUM><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
          codes, scales, codebook, x_rot, y, M, K, wpr);
      break;
    case WeightRate::RTR3:
      rtr_gemv_f32_kernel<1, 3, 3, WARPS_PER_BLOCK, ROWS_PER_WARP, ACCUM><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
          codes, scales, codebook, x_rot, y, M, K, wpr);
      break;
    case WeightRate::RTR3P5:
      rtr_gemv_f32_kernel<2, 3, 4, WARPS_PER_BLOCK, ROWS_PER_WARP, ACCUM><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
          codes, scales, codebook, x_rot, y, M, K, wpr);
      break;
    case WeightRate::RTR4:
      rtr_gemv_f32_kernel<1, 4, 4, WARPS_PER_BLOCK, ROWS_PER_WARP, ACCUM><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
          codes, scales, codebook, x_rot, y, M, K, wpr);
      break;
    default:
      break;
  }
}

template <bool ACCUM>
inline void launch_rtr_gemv_impl(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_rot,
    float* y,
    int M,
    int K,
    cudaStream_t stream) {
  if (M >= 16384) {
    // wq_b (M=32768, K=1280): 4 warps x 16 rows = 64 rows/CTA -> 512 CTAs (4 CTAs/SM, halves redundant sm_cb loads!)
    launch_rtr_gemv_dispatch<ACCUM, 4, 16>(rate, codes, scales, codebook, x_rot, y, M, K, stream);
  } else if (M >= 4096) {
    // w2 / wo_b (M=5120): 4 warps x 2 rows = 8 rows/CTA -> 640 CTAs (exact 5 CTAs/SM across 128 SMs!)
    launch_rtr_gemv_dispatch<ACCUM, 4, 2>(rate, codes, scales, codebook, x_rot, y, M, K, stream);
  } else {
    // wq_a (M=1280) / wkv (M=512) / small M: 4 warps x 1 row = 4 rows/CTA -> 128-320 CTAs!
    launch_rtr_gemv_dispatch<ACCUM, 4, 1>(rate, codes, scales, codebook, x_rot, y, M, K, stream);
  }
}

inline void launch_rtr_gemv_f32(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_rot,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  launch_rtr_gemv_impl<false>(rate, codes, scales, codebook, x_rot, y, M, K, stream);
}

inline void launch_rtr_gemv_add_f32(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_rot,
    float* y_accum,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  launch_rtr_gemv_impl<true>(rate, codes, scales, codebook, x_rot, y_accum, M, K, stream);
}

inline void launch_rtr_gate_up_swiglu_f32(
    WeightRate rate,
    const std::uint32_t* w1_codes,
    const __half* w1_scales,
    const std::uint32_t* w3_codes,
    const __half* w3_scales,
    const float* codebook,
    const float* x_rot,
    float* act_out,
    int M,
    int K,
    float swiglu_limit = 10.0f,
    float route_weight = 1.0f,
    cudaStream_t stream = nullptr) {
  // M=2304 -> 4 warps x 1 row = 4 rows/CTA -> 576 CTAs (4.5 CTAs/SM on primary GPU, eliminates 112-SM tail wave!)
  constexpr int kWarps = 4;
  constexpr int kRowsPerWarp = 1;
  const int blocks = (M + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp);
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), rate));
  switch (rate) {
    case WeightRate::RTR2:
      rtr_gate_up_swiglu_f32_kernel<1, 2, 2, kWarps, kRowsPerWarp><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_rot, act_out, M, K, wpr, swiglu_limit, route_weight);
      break;
    case WeightRate::RTR2P5:
      rtr_gate_up_swiglu_f32_kernel<2, 2, 3, kWarps, kRowsPerWarp><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_rot, act_out, M, K, wpr, swiglu_limit, route_weight);
      break;
    case WeightRate::RTR3:
      rtr_gate_up_swiglu_f32_kernel<1, 3, 3, kWarps, kRowsPerWarp><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_rot, act_out, M, K, wpr, swiglu_limit, route_weight);
      break;
    case WeightRate::RTR3P5:
      rtr_gate_up_swiglu_f32_kernel<2, 3, 4, kWarps, kRowsPerWarp><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_rot, act_out, M, K, wpr, swiglu_limit, route_weight);
      break;
    case WeightRate::RTR4:
      rtr_gate_up_swiglu_f32_kernel<1, 4, 4, kWarps, kRowsPerWarp><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_rot, act_out, M, K, wpr, swiglu_limit, route_weight);
      break;
    default:
      break;
  }
}

__device__ __forceinline__ std::uint32_t rtr_ldg_stream_u32(const std::uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

// LM6 6-bit Lloyd-Max GEMV with shared-memory `x_rot` caching (129,280 vocab head!).
// Uses 4-group (12B = 3x u32) coalesced streaming loads when (K & 15) == 0 -> 4x fewer load ops!
template <int WARPS_PER_BLOCK = 8, int ROWS_PER_WARP = 4>
__global__ void lm6_gemv_f32_kernel(
    const std::uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ levels,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int M,
    int K) {
  extern __shared__ float smem[];
  float* sm_lut = smem;       // [64]
  float* sm_x = smem + 64;    // [K] = 20 KiB for K=5120

  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  if (tid < 64) sm_lut[tid] = levels[tid];
  const float4* x4 = reinterpret_cast<const float4*>(x_rot);
  float4* sm_x4 = reinterpret_cast<float4*>(sm_x);
  for (int i = tid; i < (K >> 2); i += kThreads) sm_x4[i] = x4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_bytes = (K >> 2) * 3;
  const int n_groups = K >> 2;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::uint8_t* cr = codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_bytes);
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((K & 15) == 0) {
      const std::uint32_t* cr32 = reinterpret_cast<const std::uint32_t*>(cr);
      const int n_chunks = n_groups >> 2;
      for (int c = lane; c < n_chunks; c += 32) {
        const std::uint32_t w0 = rtr_ldg_stream_u32(cr32 + c * 3 + 0);
        const std::uint32_t w1 = rtr_ldg_stream_u32(cr32 + c * 3 + 1);
        const std::uint32_t w2 = rtr_ldg_stream_u32(cr32 + c * 3 + 2);
        const std::uint32_t v0 = w0 & 0xFFFFFFu;
        const std::uint32_t v1 = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
        const std::uint32_t v2 = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        const std::uint32_t v3 = w2 >> 8;
        const int g0 = c << 2;
        const float4 xa = sm_x4[g0 + 0];
        const float4 xb = sm_x4[g0 + 1];
        const float4 xc = sm_x4[g0 + 2];
        const float4 xd = sm_x4[g0 + 3];
        acc0 = fmaf(sm_lut[v0 & 63u], xa.x, acc0);
        acc1 = fmaf(sm_lut[(v0 >> 6) & 63u], xa.y, acc1);
        acc0 = fmaf(sm_lut[(v0 >> 12) & 63u], xa.z, acc0);
        acc1 = fmaf(sm_lut[(v0 >> 18) & 63u], xa.w, acc1);
        acc0 = fmaf(sm_lut[v1 & 63u], xb.x, acc0);
        acc1 = fmaf(sm_lut[(v1 >> 6) & 63u], xb.y, acc1);
        acc0 = fmaf(sm_lut[(v1 >> 12) & 63u], xb.z, acc0);
        acc1 = fmaf(sm_lut[(v1 >> 18) & 63u], xb.w, acc1);
        acc0 = fmaf(sm_lut[v2 & 63u], xc.x, acc0);
        acc1 = fmaf(sm_lut[(v2 >> 6) & 63u], xc.y, acc1);
        acc0 = fmaf(sm_lut[(v2 >> 12) & 63u], xc.z, acc0);
        acc1 = fmaf(sm_lut[(v2 >> 18) & 63u], xc.w, acc1);
        acc0 = fmaf(sm_lut[v3 & 63u], xd.x, acc0);
        acc1 = fmaf(sm_lut[(v3 >> 6) & 63u], xd.y, acc1);
        acc0 = fmaf(sm_lut[(v3 >> 12) & 63u], xd.z, acc0);
        acc1 = fmaf(sm_lut[(v3 >> 18) & 63u], xd.w, acc1);
      }
    } else {
      for (int g = lane; g < n_groups; g += 32) {
        const int b = g * 3;
        const std::uint32_t v = static_cast<std::uint32_t>(cr[b]) |
                                (static_cast<std::uint32_t>(cr[b + 1]) << 8) |
                                (static_cast<std::uint32_t>(cr[b + 2]) << 16);
        const float4 xv = sm_x4[g];
        acc0 = fmaf(sm_lut[v & 63u], xv.x, acc0);
        acc1 = fmaf(sm_lut[(v >> 6) & 63u], xv.y, acc1);
        acc0 = fmaf(sm_lut[(v >> 12) & 63u], xv.z, acc0);
        acc1 = fmaf(sm_lut[(v >> 18) & 63u], xv.w, acc1);
      }
    }
    float acc = acc0 + acc1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc * __half2float(scales[row]);
  }
}

inline void launch_lm6_gemv_f32(
    const std::uint8_t* codes,
    const __half* scales,
    const float* levels,
    const float* x_rot,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 8;
  constexpr int kRowsPerWarp = 4;
  const int blocks = (M + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp);
  const std::size_t smem = (64ULL + static_cast<std::size_t>(K)) * sizeof(float);
  lm6_gemv_f32_kernel<kWarps, kRowsPerWarp><<<blocks, kWarps * 32, smem, stream>>>(
      codes, scales, levels, x_rot, y, M, K);
}

// ── Multi-Token Batched RTR GEMM & Grouped wo_a (reads weights ONCE for up to 6 tokens!) ───────
struct RtrBatchSlice6 {
  int count = 0;        // 1..6 active tokens in this tile
  int in_idx[6] = {};   // input row index in x_base [*, K]
  int out_idx[6] = {};  // output row index in y_base [*, M]
  float rw[6] = {};     // per-token route weight (for SwiGLU)
};

template <int PERIOD, int STEP0, int STEP1, int TB>
__device__ __forceinline__ void rtr_dot_row_batch_branchless(
    const std::uint32_t* __restrict__ row_codes,
    const float* __restrict__ sm_cb,
    const float* const (&x_ptrs)[TB],
    int K,
    int wpr,
    int lane,
    float (&acc)[TB]) {
  constexpr int PERIOD_BITS = (PERIOD == 1) ? STEP0 : (STEP0 + STEP1);
  constexpr int COLS_PER_STEP = 16;
  constexpr int CHUNK_BITS = (COLS_PER_STEP / PERIOD) * PERIOD_BITS;

#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  for (int col0 = lane * COLS_PER_STEP; col0 < K; col0 += 32 * COLS_PER_STEP) {
    const int start_bit = (col0 / PERIOD) * PERIOD_BITS;
    const int wi = start_bit >> 5;
    const unsigned bo = static_cast<unsigned>(start_bit & 31);

    std::uint32_t state = 0u;
    if (start_bit > 0) {
      const int wi0 = (start_bit - 1) >> 5;
      const unsigned bi0 = static_cast<unsigned>((start_bit - 1) & 31);
      const std::uint32_t wc = __ldg(&row_codes[wi0]);
      const std::uint32_t wp = (wi0 > 0) ? __ldg(&row_codes[wi0 - 1]) : 0u;
      state = __funnelshift_r(wc, wp, 31u - bi0) & 0xFFFu;
    }

    if constexpr (CHUNK_BITS == 32) {
      std::uint32_t w = rtr_ldg_stream_u32(&row_codes[wi]);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        state = ((state << 2) | (w >> 30)) & 0xFFFu; w <<= 2; const float w0 = sm_cb[state];
        state = ((state << 2) | (w >> 30)) & 0xFFFu; w <<= 2; const float w1 = sm_cb[state];
        state = ((state << 2) | (w >> 30)) & 0xFFFu; w <<= 2; const float w2 = sm_cb[state];
        state = ((state << 2) | (w >> 30)) & 0xFFFu; w <<= 2; const float w3 = sm_cb[state];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_ptrs[t] + col0) + c4);
          acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
      }
    } else if constexpr (CHUNK_BITS == 64) {
      std::uint32_t w0 = rtr_ldg_stream_u32(row_codes + wi);
      std::uint32_t w1 = rtr_ldg_stream_u32(row_codes + wi + 1);
#pragma unroll
      for (int c4 = 0; c4 < 2; ++c4) {
        state = ((state << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4; const float v0 = sm_cb[state];
        state = ((state << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4; const float v1 = sm_cb[state];
        state = ((state << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4; const float v2 = sm_cb[state];
        state = ((state << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4; const float v3 = sm_cb[state];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_ptrs[t] + col0) + c4);
          acc[t] = fmaf(v0, xv.x, fmaf(v1, xv.y, fmaf(v2, xv.z, fmaf(v3, xv.w, acc[t]))));
        }
      }
#pragma unroll
      for (int c4 = 2; c4 < 4; ++c4) {
        state = ((state << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4; const float v0 = sm_cb[state];
        state = ((state << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4; const float v1 = sm_cb[state];
        state = ((state << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4; const float v2 = sm_cb[state];
        state = ((state << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4; const float v3 = sm_cb[state];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_ptrs[t] + col0) + c4);
          acc[t] = fmaf(v0, xv.x, fmaf(v1, xv.y, fmaf(v2, xv.z, fmaf(v3, xv.w, acc[t]))));
        }
      }
    } else {
      const std::uint32_t w0 = rtr_ldg_stream_u32(&row_codes[wi]);
      const std::uint32_t w1 = (wi + 1 < wpr) ? rtr_ldg_stream_u32(&row_codes[wi + 1]) : 0u;
      const std::uint32_t w2 = (wi + 2 < wpr) ? rtr_ldg_stream_u32(&row_codes[wi + 2]) : 0u;
      const std::uint32_t hi = __funnelshift_l(w1, w0, bo);
      const std::uint32_t lo = __funnelshift_l(w2, w1, bo);
      std::uint64_t buf = (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        float wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          constexpr int s = (PERIOD == 1) ? STEP0 : 0;
          const int step = (PERIOD == 1) ? s : ((j & 1) == 0 ? STEP0 : STEP1);
          const std::uint32_t bits = static_cast<std::uint32_t>(buf >> (64 - step));
          buf <<= step;
          state = ((state << step) | bits) & 0xFFFu;
          wv[j] = sm_cb[state];
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_ptrs[t] + col0) + c4);
          acc[t] = fmaf(wv[0], xv.x, fmaf(wv[1], xv.y, fmaf(wv[2], xv.z, fmaf(wv[3], xv.w, acc[t]))));
        }
      }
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

template <int PERIOD, int STEP0, int STEP1, int TB, int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 4, bool ACCUM = false>
__global__ void rtr_gemm_slice_f32_kernel(
    const std::uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ codebook,
    const float* __restrict__ x_base,
    float* __restrict__ y_base,
    int M,
    int K,
    int wpr,
    RtrBatchSlice6 sl) {
  __shared__ float sm_cb[4096];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* cb4 = reinterpret_cast<const float4*>(codebook);
  float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
  for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
  __syncthreads();

  const float* x_ptrs[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    x_ptrs[t] = x_base + static_cast<std::size_t>(sl.in_idx[t]) * static_cast<std::size_t>(K);
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::uint32_t* rc = codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(wpr);
    float acc[TB];
    rtr_dot_row_batch_branchless<PERIOD, STEP0, STEP1, TB>(rc, sm_cb, x_ptrs, K, wpr, lane, acc);
    if (lane == 0) {
      const float sc = __half2float(scales[row]);
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        const float val = acc[t] * sc;
        float* dst = y_base + static_cast<std::size_t>(sl.out_idx[t]) * static_cast<std::size_t>(M) + row;
        if constexpr (ACCUM) *dst += val;
        else *dst = val;
      }
    }
  }
}

struct standard_ptxas_opt {};
struct cutlass_ptxas_opt {};
template <bool Enable>
struct ptxas_opt_tag {
  using type = standard_ptxas_opt;
};
template <>
struct ptxas_opt_tag<true> {
  using type = cutlass_ptxas_opt;
};

// Measured on sm_89: RTR4 (PERIOD=1, STEP0=4, STEP1=4) with TB>=3 gains +7.9% to +16.2%
// (TB=3: +11.9%, TB=4: +7.9%, TB=5: +9.8%, TB=6: +16.2%, bitwise-identical output).
// Other rates (and rtr_gemm_slice_f32_kernel) regress or are flat, so kept on standard ptxas.
template <int PERIOD, int STEP0, int STEP1, int TB, int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 4,
          typename PtxasTag = typename ptxas_opt_tag<(PERIOD == 1 && STEP0 == 4 && STEP1 == 4 && TB >= 3)>::type>
__global__ void rtr_gate_up_swiglu_slice_f32_kernel(
    const std::uint32_t* __restrict__ w1_codes,
    const __half* __restrict__ w1_scales,
    const std::uint32_t* __restrict__ w3_codes,
    const __half* __restrict__ w3_scales,
    const float* __restrict__ codebook,
    const float* __restrict__ x_base,
    float* __restrict__ act_base,
    int M,
    int K,
    int wpr,
    float swiglu_limit,
    RtrBatchSlice6 sl) {
  __shared__ float sm_cb[4096];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* cb4 = reinterpret_cast<const float4*>(codebook);
  float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
  for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
  __syncthreads();

  const float* x_ptrs[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    x_ptrs[t] = x_base + static_cast<std::size_t>(sl.in_idx[t]) * static_cast<std::size_t>(K);
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(wpr);
    float g_raw[TB], u_raw[TB];
    rtr_dot_row_batch_branchless<PERIOD, STEP0, STEP1, TB>(w1_codes + off, sm_cb, x_ptrs, K, wpr, lane, g_raw);
    rtr_dot_row_batch_branchless<PERIOD, STEP0, STEP1, TB>(w3_codes + off, sm_cb, x_ptrs, K, wpr, lane, u_raw);
    if (lane == 0) {
      const float s1 = __half2float(w1_scales[row]);
      const float s3 = __half2float(w3_scales[row]);
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        float g = g_raw[t] * s1;
        float u = u_raw[t] * s3;
        if (swiglu_limit > 0.0f) {
          if (g > swiglu_limit) g = swiglu_limit;
          if (u > swiglu_limit) u = swiglu_limit;
          if (u < -swiglu_limit) u = -swiglu_limit;
        }
        act_base[static_cast<std::size_t>(sl.out_idx[t]) * static_cast<std::size_t>(M) + row] =
            (g / (1.0f + expf(-g))) * u * sl.rw[t];
      }
    }
  }
}

// Fused grouped RTR4 kernel for wo_a (all 8 groups x TB tokens in ONE launch!).
template <int TB, int WARPS_PER_BLOCK = 8, int ROWS_PER_WARP = 4>
__global__ void rtr4_grouped_gemm_f32_kernel(
    const std::uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ codebook,
    const float* __restrict__ x_base,  // [B_tot, G * K]
    float* __restrict__ y_base,        // [B_tot, G * M]
    int G,
    int M,                             // group_out = 1024
    int K,                             // group_in  = 4096
    int wpr,
    int b_offset) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int g = static_cast<int>(blockIdx.y);
  if constexpr (TB == 1) {
    __shared__ float sm_cb[4096];
    const float4* cb4 = reinterpret_cast<const float4*>(codebook);
    float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
    for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
    __syncthreads();

    const float* xg = x_base + (static_cast<std::size_t>(b_offset) * G + g) * static_cast<std::size_t>(K);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;
    const std::uint32_t* gc = codes + static_cast<std::size_t>(g) * M * wpr;
    const __half* gs = scales + static_cast<std::size_t>(g) * M;
    float* yg = y_base + (static_cast<std::size_t>(b_offset) * G + g) * static_cast<std::size_t>(M);
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const int row = base_row + r;
      if (row >= M) break;
      const float acc = rtr_dot_row_branchless<1, 4, 4>(gc + static_cast<std::size_t>(row) * wpr, sm_cb, xg, K, wpr, lane);
      if (lane == 0) yg[row] = acc * __half2float(gs[row]);
    }
  } else {
    __shared__ float sm_cb[4096];
    const float4* cb4 = reinterpret_cast<const float4*>(codebook);
    float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
    for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
    __syncthreads();
    const float* x_ptrs[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      x_ptrs[t] = x_base + (static_cast<std::size_t>(b_offset + t) * G + g) * static_cast<std::size_t>(K);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;
    const std::uint32_t* gc = codes + static_cast<std::size_t>(g) * M * wpr;
    const __half* gs = scales + static_cast<std::size_t>(g) * M;
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const int row = base_row + r;
      if (row >= M) break;
      float acc[TB];
      rtr_dot_row_batch_branchless<1, 4, 4, TB>(gc + static_cast<std::size_t>(row) * wpr, sm_cb, x_ptrs, K, wpr, lane, acc);
      if (lane == 0) {
        const float sc = __half2float(gs[row]);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          y_base[(static_cast<std::size_t>(b_offset + t) * G + g) * static_cast<std::size_t>(M) + row] = acc[t] * sc;
        }
      }
    }
  }
}

template <bool ACCUM, int TB>
inline void launch_rtr_gemm_slice_rate(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_base,
    float* y_base,
    int M,
    int K,
    const RtrBatchSlice6& sl,
    cudaStream_t stream) {
  constexpr int kWarps = 4;
  constexpr int kRows = 4;
  const int blocks = (M + kWarps * kRows - 1) / (kWarps * kRows);
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), rate));
  switch (rate) {
    case WeightRate::RTR2:
      rtr_gemm_slice_f32_kernel<1, 2, 2, TB, kWarps, kRows, ACCUM><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, x_base, y_base, M, K, wpr, sl);
      break;
    case WeightRate::RTR2P5:
      rtr_gemm_slice_f32_kernel<2, 2, 3, TB, kWarps, kRows, ACCUM><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, x_base, y_base, M, K, wpr, sl);
      break;
    case WeightRate::RTR3:
      rtr_gemm_slice_f32_kernel<1, 3, 3, TB, kWarps, kRows, ACCUM><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, x_base, y_base, M, K, wpr, sl);
      break;
    case WeightRate::RTR3P5:
      rtr_gemm_slice_f32_kernel<2, 3, 4, TB, kWarps, kRows, ACCUM><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, x_base, y_base, M, K, wpr, sl);
      break;
    case WeightRate::RTR4:
      rtr_gemm_slice_f32_kernel<1, 4, 4, TB, kWarps, kRows, ACCUM><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, x_base, y_base, M, K, wpr, sl);
      break;
    default:
      break;
  }
}

template <bool ACCUM>
inline void launch_rtr_gemm_slice_f32(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_base,
    float* y_base,
    int M,
    int K,
    const RtrBatchSlice6& sl,
    cudaStream_t stream = nullptr) {
  if (sl.count <= 0) return;
  if (sl.count == 1) {
    const float* xp = x_base + static_cast<std::size_t>(sl.in_idx[0]) * static_cast<std::size_t>(K);
    float* yp = y_base + static_cast<std::size_t>(sl.out_idx[0]) * static_cast<std::size_t>(M);
    launch_rtr_gemv_impl<ACCUM>(rate, codes, scales, codebook, xp, yp, M, K, stream);
    return;
  }
  switch (sl.count) {
    case 2: launch_rtr_gemm_slice_rate<ACCUM, 2>(rate, codes, scales, codebook, x_base, y_base, M, K, sl, stream); break;
    case 3: launch_rtr_gemm_slice_rate<ACCUM, 3>(rate, codes, scales, codebook, x_base, y_base, M, K, sl, stream); break;
    case 4: launch_rtr_gemm_slice_rate<ACCUM, 4>(rate, codes, scales, codebook, x_base, y_base, M, K, sl, stream); break;
    case 5: launch_rtr_gemm_slice_rate<ACCUM, 5>(rate, codes, scales, codebook, x_base, y_base, M, K, sl, stream); break;
    default: launch_rtr_gemm_slice_rate<ACCUM, 6>(rate, codes, scales, codebook, x_base, y_base, M, K, sl, stream); break;
  }
}

template <bool ACCUM = false>
inline void launch_rtr_gemm_batch_f32(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_rot,
    float* y,
    int B,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  for (int b0 = 0; b0 < B; b0 += 6) {
    RtrBatchSlice6 sl;
    sl.count = (B - b0 < 6) ? (B - b0) : 6;
    for (int t = 0; t < sl.count; ++t) {
      sl.in_idx[t] = b0 + t;
      sl.out_idx[t] = b0 + t;
    }
    launch_rtr_gemm_slice_f32<ACCUM>(rate, codes, scales, codebook, x_rot, y, M, K, sl, stream);
  }
}

template <int TB>
inline void launch_rtr_gate_up_swiglu_slice_rate(
    WeightRate rate,
    const std::uint32_t* w1_codes,
    const __half* w1_scales,
    const std::uint32_t* w3_codes,
    const __half* w3_scales,
    const float* codebook,
    const float* x_base,
    float* act_base,
    int M,
    int K,
    float swiglu_limit,
    const RtrBatchSlice6& sl,
    cudaStream_t stream) {
  constexpr int kWarps = 4;
  constexpr int kRows = 4;
  const int blocks = (M + kWarps * kRows - 1) / (kWarps * kRows);
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), rate));
  switch (rate) {
    case WeightRate::RTR2:
      rtr_gate_up_swiglu_slice_f32_kernel<1, 2, 2, TB, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, wpr, swiglu_limit, sl);
      break;
    case WeightRate::RTR2P5:
      rtr_gate_up_swiglu_slice_f32_kernel<2, 2, 3, TB, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, wpr, swiglu_limit, sl);
      break;
    case WeightRate::RTR3:
      rtr_gate_up_swiglu_slice_f32_kernel<1, 3, 3, TB, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, wpr, swiglu_limit, sl);
      break;
    case WeightRate::RTR3P5:
      rtr_gate_up_swiglu_slice_f32_kernel<2, 3, 4, TB, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, wpr, swiglu_limit, sl);
      break;
    case WeightRate::RTR4:
      rtr_gate_up_swiglu_slice_f32_kernel<1, 4, 4, TB, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, wpr, swiglu_limit, sl);
      break;
    default:
      break;
  }
}

inline void launch_rtr_gate_up_swiglu_slice_f32(
    WeightRate rate,
    const std::uint32_t* w1_codes,
    const __half* w1_scales,
    const std::uint32_t* w3_codes,
    const __half* w3_scales,
    const float* codebook,
    const float* x_base,
    float* act_base,
    int M,
    int K,
    float swiglu_limit,
    const RtrBatchSlice6& sl,
    cudaStream_t stream = nullptr) {
  if (sl.count <= 0) return;
  if (sl.count == 1) {
    launch_rtr_gate_up_swiglu_f32(
        rate, w1_codes, w1_scales, w3_codes, w3_scales, codebook,
        x_base + static_cast<std::size_t>(sl.in_idx[0]) * static_cast<std::size_t>(K),
        act_base + static_cast<std::size_t>(sl.out_idx[0]) * static_cast<std::size_t>(M),
        M, K, swiglu_limit, sl.rw[0], stream);
    return;
  }
  switch (sl.count) {
    case 2: launch_rtr_gate_up_swiglu_slice_rate<2>(rate, w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, swiglu_limit, sl, stream); break;
    case 3: launch_rtr_gate_up_swiglu_slice_rate<3>(rate, w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, swiglu_limit, sl, stream); break;
    case 4: launch_rtr_gate_up_swiglu_slice_rate<4>(rate, w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, swiglu_limit, sl, stream); break;
    case 5: launch_rtr_gate_up_swiglu_slice_rate<5>(rate, w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, swiglu_limit, sl, stream); break;
    default: launch_rtr_gate_up_swiglu_slice_rate<6>(rate, w1_codes, w1_scales, w3_codes, w3_scales, codebook, x_base, act_base, M, K, swiglu_limit, sl, stream); break;
  }
}

inline void launch_rtr4_grouped_gemm_f32(
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const float* x_base,
    float* y_base,
    int B,
    int G,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 8;
  constexpr int kRows = 4;
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), WeightRate::RTR4));
  const dim3 grid((M + kWarps * kRows - 1) / (kWarps * kRows), G);
  for (int b0 = 0; b0 < B; b0 += 6) {
    const int tb = (B - b0 < 6) ? (B - b0) : 6;
    switch (tb) {
      case 1: rtr4_grouped_gemm_f32_kernel<1, kWarps, kRows><<<grid, kWarps * 32, 0, stream>>>(codes, scales, codebook, x_base, y_base, G, M, K, wpr, b0); break;
      case 2: rtr4_grouped_gemm_f32_kernel<2, kWarps, kRows><<<grid, kWarps * 32, 0, stream>>>(codes, scales, codebook, x_base, y_base, G, M, K, wpr, b0); break;
      case 3: rtr4_grouped_gemm_f32_kernel<3, kWarps, kRows><<<grid, kWarps * 32, 0, stream>>>(codes, scales, codebook, x_base, y_base, G, M, K, wpr, b0); break;
      case 4: rtr4_grouped_gemm_f32_kernel<4, kWarps, kRows><<<grid, kWarps * 32, 0, stream>>>(codes, scales, codebook, x_base, y_base, G, M, K, wpr, b0); break;
      case 5: rtr4_grouped_gemm_f32_kernel<5, kWarps, kRows><<<grid, kWarps * 32, 0, stream>>>(codes, scales, codebook, x_base, y_base, G, M, K, wpr, b0); break;
      default: rtr4_grouped_gemm_f32_kernel<6, kWarps, kRows><<<grid, kWarps * 32, 0, stream>>>(codes, scales, codebook, x_base, y_base, G, M, K, wpr, b0); break;
    }
  }
}

// Batched LM6 head (reads 500 MB head ONCE for all K <= 6 DSpark verify tokens!).
template <int TB, int WARPS_PER_BLOCK = 8, int ROWS_PER_WARP = 4>
__global__ void lm6_gemm_batch_f32_kernel(
    const std::uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ levels,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int M,
    int K,
    int b_offset) {
  __shared__ float sm_lut[64];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 64) sm_lut[tid] = levels[tid];
  __syncthreads();

  const float4* x4_ptrs[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    x4_ptrs[t] = reinterpret_cast<const float4*>(x_rot + static_cast<std::size_t>(b_offset + t) * static_cast<std::size_t>(K));
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_bytes = (K >> 2) * 3;
  const int n_groups = K >> 2;
  const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_row + r;
    if (row >= M) break;
    const std::uint8_t* cr = codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_bytes);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    if ((K & 15) == 0) {
      const std::uint32_t* cr32 = reinterpret_cast<const std::uint32_t*>(cr);
      const int n_chunks = n_groups >> 2;
      for (int c = lane; c < n_chunks; c += 32) {
        const std::uint32_t w0 = rtr_ldg_stream_u32(cr32 + c * 3 + 0);
        const std::uint32_t w1 = rtr_ldg_stream_u32(cr32 + c * 3 + 1);
        const std::uint32_t w2 = rtr_ldg_stream_u32(cr32 + c * 3 + 2);
        const std::uint32_t vs[4] = {
            w0 & 0xFFFFFFu,
            (w0 >> 24) | ((w1 & 0xFFFFu) << 8),
            (w1 >> 16) | ((w2 & 0xFFu) << 16),
            w2 >> 8,
        };
        const int g0 = c << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const std::uint32_t v = vs[j];
          const float lw0 = sm_lut[v & 63u];
          const float lw1 = sm_lut[(v >> 6) & 63u];
          const float lw2 = sm_lut[(v >> 12) & 63u];
          const float lw3 = sm_lut[(v >> 18) & 63u];
#pragma unroll
          for (int t = 0; t < TB; ++t) {
            const float4 xv = __ldg(&x4_ptrs[t][g0 + j]);
            acc[t] = fmaf(lw0, xv.x, fmaf(lw1, xv.y, fmaf(lw2, xv.z, fmaf(lw3, xv.w, acc[t]))));
          }
        }
      }
    } else {
      for (int g = lane; g < n_groups; g += 32) {
        const int b = g * 3;
        const std::uint32_t v = static_cast<std::uint32_t>(cr[b]) |
                                (static_cast<std::uint32_t>(cr[b + 1]) << 8) |
                                (static_cast<std::uint32_t>(cr[b + 2]) << 16);
        const float w0 = sm_lut[v & 63u];
        const float w1 = sm_lut[(v >> 6) & 63u];
        const float w2 = sm_lut[(v >> 12) & 63u];
        const float w3 = sm_lut[(v >> 18) & 63u];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          const float4 xv = __ldg(&x4_ptrs[t][g]);
          acc[t] = fmaf(w0, xv.x, acc[t]);
          acc[t] = fmaf(w1, xv.y, acc[t]);
          acc[t] = fmaf(w2, xv.z, acc[t]);
          acc[t] = fmaf(w3, xv.w, acc[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);
    }
    if (lane == 0) {
      const float sc = __half2float(scales[row]);
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        y[static_cast<std::size_t>(b_offset + t) * static_cast<std::size_t>(M) + row] = acc[t] * sc;
      }
    }
  }
}

inline void launch_lm6_gemm_batch_f32(
    const std::uint8_t* codes,
    const __half* scales,
    const float* levels,
    const float* x_rot,
    float* y,
    int B,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  if (B <= 0) return;
  if (B == 1) {
    launch_lm6_gemv_f32(codes, scales, levels, x_rot, y, M, K, stream);
    return;
  }
  constexpr int kWarps = 8;
  constexpr int kRows = 4;
  const int blocks = (M + kWarps * kRows - 1) / (kWarps * kRows);
  for (int b0 = 0; b0 < B; b0 += 6) {
    const int tb = (B - b0 < 6) ? (B - b0) : 6;
    switch (tb) {
      case 1: launch_lm6_gemv_f32(codes, scales, levels, x_rot + static_cast<std::size_t>(b0) * K, y + static_cast<std::size_t>(b0) * M, M, K, stream); break;
      case 2: lm6_gemm_batch_f32_kernel<2, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(codes, scales, levels, x_rot, y, M, K, b0); break;
      case 3: lm6_gemm_batch_f32_kernel<3, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(codes, scales, levels, x_rot, y, M, K, b0); break;
      case 4: lm6_gemm_batch_f32_kernel<4, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(codes, scales, levels, x_rot, y, M, K, b0); break;
      case 5: lm6_gemm_batch_f32_kernel<5, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(codes, scales, levels, x_rot, y, M, K, b0); break;
      default: lm6_gemm_batch_f32_kernel<6, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(codes, scales, levels, x_rot, y, M, K, b0); break;
    }
  }
}

// ── High-Throughput RTR -> FP16 Dequantizers for cuBLAS Tensor Core Prefill (330 TFLOPs sm_89!) ──
template <int PERIOD, int STEP0, int STEP1>
__device__ __forceinline__ void rtr_dequant_row_to_fp16(
    const std::uint32_t* __restrict__ row_codes,
    const float* __restrict__ sm_cb,
    float scale,
    __half2* __restrict__ out_h2,
    int K,
    int wpr,
    int lane) {
  constexpr int PERIOD_BITS = (PERIOD == 1) ? STEP0 : (STEP0 + STEP1);
  constexpr int COLS_PER_STEP = 16;
  constexpr int CHUNK_BITS = (COLS_PER_STEP / PERIOD) * PERIOD_BITS;

  for (int col0 = lane * COLS_PER_STEP; col0 < K; col0 += 32 * COLS_PER_STEP) {
    const int start_bit = (col0 / PERIOD) * PERIOD_BITS;
    const int wi = start_bit >> 5;
    const unsigned bo = static_cast<unsigned>(start_bit & 31);

    std::uint32_t state = 0u;
    if (start_bit > 0) {
      const int wi0 = (start_bit - 1) >> 5;
      const unsigned bi0 = static_cast<unsigned>((start_bit - 1) & 31);
      const std::uint32_t wc = __ldg(&row_codes[wi0]);
      const std::uint32_t wp = (wi0 > 0) ? __ldg(&row_codes[wi0 - 1]) : 0u;
      state = __funnelshift_r(wc, wp, 31u - bi0) & 0xFFFu;
    }

    __half2 h2[8];
    if constexpr (CHUNK_BITS == 32) {
      std::uint32_t w = __ldg(&row_codes[wi]);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const std::uint32_t s0 = ((state << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        const std::uint32_t s1 = ((s0 << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        const std::uint32_t s2 = ((s1 << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        const std::uint32_t s3 = ((s2 << 2) | (w >> 30)) & 0xFFFu; w <<= 2;
        state = s3;
        h2[g * 2 + 0] = __floats2half2_rn(sm_cb[s0] * scale, sm_cb[s1] * scale);
        h2[g * 2 + 1] = __floats2half2_rn(sm_cb[s2] * scale, sm_cb[s3] * scale);
      }
    } else if constexpr (CHUNK_BITS == 64) {
      const uint2 w01 = __ldg(reinterpret_cast<const uint2*>(row_codes + wi));
      std::uint32_t w0 = w01.x;
      std::uint32_t w1 = w01.y;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::uint32_t s0 = ((state << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4;
        const std::uint32_t s1 = ((s0 << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4;
        const std::uint32_t s2 = ((s1 << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4;
        const std::uint32_t s3 = ((s2 << 4) | (w0 >> 28)) & 0xFFFu; w0 <<= 4;
        state = s3;
        h2[g * 2 + 0] = __floats2half2_rn(sm_cb[s0] * scale, sm_cb[s1] * scale);
        h2[g * 2 + 1] = __floats2half2_rn(sm_cb[s2] * scale, sm_cb[s3] * scale);
      }
#pragma unroll
      for (int g = 2; g < 4; ++g) {
        const std::uint32_t s0 = ((state << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4;
        const std::uint32_t s1 = ((s0 << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4;
        const std::uint32_t s2 = ((s1 << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4;
        const std::uint32_t s3 = ((s2 << 4) | (w1 >> 28)) & 0xFFFu; w1 <<= 4;
        state = s3;
        h2[g * 2 + 0] = __floats2half2_rn(sm_cb[s0] * scale, sm_cb[s1] * scale);
        h2[g * 2 + 1] = __floats2half2_rn(sm_cb[s2] * scale, sm_cb[s3] * scale);
      }
    } else {
      const std::uint32_t w0 = __ldg(&row_codes[wi]);
      const std::uint32_t w1 = (wi + 1 < wpr) ? __ldg(&row_codes[wi + 1]) : 0u;
      const std::uint32_t w2 = (wi + 2 < wpr) ? __ldg(&row_codes[wi + 2]) : 0u;
      const std::uint32_t hi = __funnelshift_l(w1, w0, bo);
      const std::uint32_t lo = __funnelshift_l(w2, w1, bo);
      std::uint64_t buf = (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
      constexpr int ST_E = STEP0;
      constexpr int ST_O = (PERIOD == 1) ? STEP0 : STEP1;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const std::uint32_t s0 = ((state << ST_E) | static_cast<std::uint32_t>(buf >> (64 - ST_E))) & 0xFFFu; buf <<= ST_E;
        const std::uint32_t s1 = ((s0 << ST_O) | static_cast<std::uint32_t>(buf >> (64 - ST_O))) & 0xFFFu; buf <<= ST_O;
        const std::uint32_t s2 = ((s1 << ST_E) | static_cast<std::uint32_t>(buf >> (64 - ST_E))) & 0xFFFu; buf <<= ST_E;
        const std::uint32_t s3 = ((s2 << ST_O) | static_cast<std::uint32_t>(buf >> (64 - ST_O))) & 0xFFFu; buf <<= ST_O;
        state = s3;
        h2[g * 2 + 0] = __floats2half2_rn(sm_cb[s0] * scale, sm_cb[s1] * scale);
        h2[g * 2 + 1] = __floats2half2_rn(sm_cb[s2] * scale, sm_cb[s3] * scale);
      }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(out_h2 + (col0 >> 1));
    uint4 p0, p1;
    p0.x = *reinterpret_cast<const std::uint32_t*>(&h2[0]);
    p0.y = *reinterpret_cast<const std::uint32_t*>(&h2[1]);
    p0.z = *reinterpret_cast<const std::uint32_t*>(&h2[2]);
    p0.w = *reinterpret_cast<const std::uint32_t*>(&h2[3]);
    p1.x = *reinterpret_cast<const std::uint32_t*>(&h2[4]);
    p1.y = *reinterpret_cast<const std::uint32_t*>(&h2[5]);
    p1.z = *reinterpret_cast<const std::uint32_t*>(&h2[6]);
    p1.w = *reinterpret_cast<const std::uint32_t*>(&h2[7]);
    dst4[0] = p0;
    dst4[1] = p1;
  }
}

template <int PERIOD, int STEP0, int STEP1, int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 2>
__global__ void rtr_dequant_to_fp16_kernel(
    const std::uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ codebook,
    __half* __restrict__ out_fp16,
    int row_start,
    int rows_count,
    int K,
    int wpr) {
  __shared__ float sm_cb[4096];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* cb4 = reinterpret_cast<const float4*>(codebook);
  float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
  for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_r = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;
  const int k2 = K >> 1;

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int lr = base_r + r;
    if (lr >= rows_count) break;
    const int row = row_start + lr;
    const float sc = __half2float(scales[row]);
    const std::uint32_t* rc = codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(wpr);
    __half2* dst = reinterpret_cast<__half2*>(out_fp16) + static_cast<std::size_t>(lr) * static_cast<std::size_t>(k2);
    rtr_dequant_row_to_fp16<PERIOD, STEP0, STEP1>(rc, sm_cb, sc, dst, K, wpr, lane);
  }
}

template <int PERIOD, int STEP0, int STEP1, int WARPS_PER_BLOCK = 4, int ROWS_PER_WARP = 1>
__global__ void rtr_dequant_pair_to_fp16_kernel(
    const std::uint32_t* __restrict__ w1_codes,
    const __half* __restrict__ w1_scales,
    const std::uint32_t* __restrict__ w3_codes,
    const __half* __restrict__ w3_scales,
    const float* __restrict__ codebook,
    __half* __restrict__ out_w13_fp16,
    int M,
    int K,
    int wpr) {
  __shared__ float sm_cb[4096];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* cb4 = reinterpret_cast<const float4*>(codebook);
  float4* sm_cb4 = reinterpret_cast<float4*>(sm_cb);
  for (int i = tid; i < 1024; i += kThreads) sm_cb4[i] = cb4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_r = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * ROWS_PER_WARP;
  const int k2 = K >> 1;
  __half2* out_h2 = reinterpret_cast<__half2*>(out_w13_fp16);

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int row = base_r + r;
    if (row >= M) break;
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(wpr);
    rtr_dequant_row_to_fp16<PERIOD, STEP0, STEP1>(
        w1_codes + off, sm_cb, __half2float(w1_scales[row]),
        out_h2 + static_cast<std::size_t>(row) * static_cast<std::size_t>(k2), K, wpr, lane);
    rtr_dequant_row_to_fp16<PERIOD, STEP0, STEP1>(
        w3_codes + off, sm_cb, __half2float(w3_scales[row]),
        out_h2 + static_cast<std::size_t>(M + row) * static_cast<std::size_t>(k2), K, wpr, lane);
  }
}

inline void launch_rtr_dequant_to_fp16(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    __half* out_fp16,
    int row_start,
    int rows_count,
    int K,
    cudaStream_t stream = nullptr) {
  if (rows_count <= 0) return;
  constexpr int kWarps = 4;
  constexpr int kRows = 2;
  const int blocks = (rows_count + kWarps * kRows - 1) / (kWarps * kRows);
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), rate));
  switch (rate) {
    case WeightRate::RTR2:
      rtr_dequant_to_fp16_kernel<1, 2, 2, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, out_fp16, row_start, rows_count, K, wpr);
      break;
    case WeightRate::RTR2P5:
      rtr_dequant_to_fp16_kernel<2, 2, 3, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, out_fp16, row_start, rows_count, K, wpr);
      break;
    case WeightRate::RTR3:
      rtr_dequant_to_fp16_kernel<1, 3, 3, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, out_fp16, row_start, rows_count, K, wpr);
      break;
    case WeightRate::RTR3P5:
      rtr_dequant_to_fp16_kernel<2, 3, 4, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, out_fp16, row_start, rows_count, K, wpr);
      break;
    case WeightRate::RTR4:
      rtr_dequant_to_fp16_kernel<1, 4, 4, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          codes, scales, codebook, out_fp16, row_start, rows_count, K, wpr);
      break;
    default:
      break;
  }
}

inline void launch_rtr_dequant_pair_to_fp16(
    WeightRate rate,
    const std::uint32_t* w1_codes,
    const __half* w1_scales,
    const std::uint32_t* w3_codes,
    const __half* w3_scales,
    const float* codebook,
    __half* out_w13_fp16,
    int M,
    int K,
    cudaStream_t stream = nullptr) {
  if (M <= 0) return;
  constexpr int kWarps = 4;
  constexpr int kRows = 1;
  const int blocks = (M + kWarps * kRows - 1) / (kWarps * kRows);
  const int wpr = static_cast<int>(rtr_words_per_row(static_cast<std::size_t>(K), rate));
  switch (rate) {
    case WeightRate::RTR2:
      rtr_dequant_pair_to_fp16_kernel<1, 2, 2, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, out_w13_fp16, M, K, wpr);
      break;
    case WeightRate::RTR2P5:
      rtr_dequant_pair_to_fp16_kernel<2, 2, 3, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, out_w13_fp16, M, K, wpr);
      break;
    case WeightRate::RTR3:
      rtr_dequant_pair_to_fp16_kernel<1, 3, 3, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, out_w13_fp16, M, K, wpr);
      break;
    case WeightRate::RTR3P5:
      rtr_dequant_pair_to_fp16_kernel<2, 3, 4, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, out_w13_fp16, M, K, wpr);
      break;
    case WeightRate::RTR4:
      rtr_dequant_pair_to_fp16_kernel<1, 4, 4, kWarps, kRows><<<blocks, kWarps * 32, 0, stream>>>(
          w1_codes, w1_scales, w3_codes, w3_scales, codebook, out_w13_fp16, M, K, wpr);
      break;
    default:
      break;
  }
}

#endif  // __CUDACC__

}  // namespace whalord::kernels
