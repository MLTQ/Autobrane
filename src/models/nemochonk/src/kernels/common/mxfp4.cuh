#pragma once

// High-throughput sm_75 / sm_89 / sm_120a MXFP4 (E2M1 nibbles + UE8M0 group-32 scales) kernels
// specialized for Mistral 5 ("NemoChonk") Latent MoE experts:
//   - Register-only sm_89 PRMT (__byte_perm) E2M1 -> FP16x2 unpack (native PTX on sm_120a)
//   - Half2 shared-memory activation caching (1.5 KiB for latent K=768, 8 KiB for hidden K=4096)
//   - Fused w1 GEMV + tanh-clamped squared-ReLU: relu(clamp * tanh(x / clamp))^2 * route_weight
//   - Fused w2 GEMV + accumulate into latent output [768]
//   - Batched TB=2..4 variants for prefill and 4-token MTP speculative verification

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lechaton::kernels {

#ifdef __CUDACC__

__device__ __forceinline__ __half2 e2m1_unpack_byte_h2(std::uint32_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  std::uint32_t out;
  asm volatile("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(out) : "h"(static_cast<std::uint16_t>(byte)));
  return *reinterpret_cast<const __half2*>(&out);
#else
  // Single-PRMT branchless E2M1x2 -> FP16x2 decode:
  //   kLutLo bytes [0..3] = {0.0, 0.5, 1.0, 1.5} FP16 high bytes (byte 0 is 0x00 -> free zero low byte!)
  //   kLutHi bytes [4..7] = {2.0, 3.0, 4.0, 6.0} FP16 high bytes
  constexpr std::uint32_t kLutLo = 0x3E3C3800u;
  constexpr std::uint32_t kLutHi = 0x46444240u;
  const std::uint32_t sel = ((byte & 0x07u) << 4) | ((byte & 0x70u) << 8);
  const std::uint32_t mag = __byte_perm(kLutLo, kLutHi, sel);
  const std::uint32_t sgn = ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
  const std::uint32_t packed = mag | sgn;
  return *reinterpret_cast<const __half2*>(&packed);
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127 exact subnormal
  return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

// Exact 0.5 * ue8m0(e) with zero extra multiply (cancels the 2x scale of mx4_i8!).
__device__ __forceinline__ float ue8m0_half_to_f32(std::uint32_t e) {
  if (e == 255u) return 0.0f;
  if (e >= 2u) return __uint_as_float((e - 1u) << 23);
  if (e == 1u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(0x00200000u);               // 2^-128
}

// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4,194,303 (2^22 - 1).
__device__ __forceinline__ float i2f_fast(int v) {
  return __uint_as_float(0x4B400000u + static_cast<std::uint32_t>(v)) - 12582912.0f;
}

// 4 E2M1 nibbles (low 16 bits of x) -> 4 packed signed int8 holding exact 2 * E2M1 value
// ({0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}) in 5 PTX instructions (sm_75 / sm_89 / sm_120a).
// Idea credit: Strata / alesha-pro (MIT).
__device__ __forceinline__ int mx4_i8(std::uint32_t x) {
  std::uint32_t d;
  asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
      " prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
      " or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
      : "=r"(d)
      : "r"(x));
  return static_cast<int>(d);
}

// Quantize 4 floats per lane of one 128-element warp block.
// X16=true:  16-bit balanced split q = hi * 256 + lo (hi, lo in [-128, 127], <1e-4 error!)
// X16=false: 8-bit symmetric quantization q in [-127, 127].
template <bool X16>
__device__ __forceinline__ void quant128_warp(
    const float (&v)[4], float& scale, std::uint32_t& wh, std::uint32_t& wl) {
  float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  constexpr float kQMax = X16 ? 32512.0f : 127.0f;
  scale = (m > 0.0f) ? (m * (1.0f / kQMax)) : 1.0f;
  const float inv = (m > 0.0f) ? (kQMax / m) : 0.0f;
  wh = 0u;
  wl = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int q = __float2int_rn(v[i] * inv);
    q = max(-static_cast<int>(kQMax), min(static_cast<int>(kQMax), q));
    if constexpr (X16) {
      const int hi = (q + 128) >> 8;
      const int lo = q - (hi << 8);
      wh |= static_cast<std::uint32_t>(hi & 255) << (8 * i);
      wl |= static_cast<std::uint32_t>(lo & 255) << (8 * i);
    } else {
      wh |= static_cast<std::uint32_t>(q & 255) << (8 * i);
    }
  }
}

// 8-weight MXFP4 dot product via mx4_i8 + __dp4a + 0x4B400000 zero-I2F.
template <bool X16>
__device__ __forceinline__ float mx4_dp4a_8(
    std::uint32_t w, int2 xh, int2 xl, std::uint32_t ue8m0_e) {
  const int m0 = mx4_i8(w);
  const int m1 = mx4_i8(w >> 16);
  int s = __dp4a(m0, xh.x, 0x4B400000);
  s = __dp4a(m1, xh.y, s);
  float fs = __uint_as_float(static_cast<std::uint32_t>(s)) - 12582912.0f;
  if constexpr (X16) {
    int t = __dp4a(m0, xl.x, 0x4B400000);
    t = __dp4a(m1, xl.y, t);
    fs = fmaf(fs, 256.0f, __uint_as_float(static_cast<std::uint32_t>(t)) - 12582912.0f);
  }
  return fs * ue8m0_half_to_f32(ue8m0_e);
}

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float clamped_relu2_val(float x, float clamp_scale, float inv_clamp_scale) {
  const float c = clamp_scale * tanhf(x * inv_clamp_scale);
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

// Per-slot quantized intermediate layout inside `act_scratch` (fits easily inside 16 KiB/slot!):
//   [0 .. 4096)    int8 hi plane
//   [4096 .. 8192) int8 lo plane (X16 only)
//   [8192 .. 8320) float[32] per-128-block scales
static constexpr std::size_t kMxfp4ActSlotBytes = 4096ULL * sizeof(float);  // 16384 B (matches FP32 slot!)
static constexpr std::size_t kMxfp4ActLoOff = 4096ULL;
static constexpr std::size_t kMxfp4ActScaleOff = 8192ULL;

__device__ __forceinline__ std::uint32_t mx4_ldg_stream_u32(const std::uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ void mxfp4_w1_load4_768(
    const std::uint8_t* __restrict__ wb, const std::uint8_t* __restrict__ sb,
    int r0, int lane, std::uint32_t (&wv)[4][3], std::uint32_t (&ev)[4][3]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::size_t rw = static_cast<std::size_t>(r0 + j) * 384ULL;
    const std::size_t rs = static_cast<std::size_t>(r0 + j) * 24ULL;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
      wv[j][it] = mx4_ldg_stream_u32(reinterpret_cast<const std::uint32_t*>(wb + rw + it * 128 + lane * 4));
      ev[j][it] = __ldg(sb + rs + it * 8 + (lane >> 2));
    }
  }
}

template <int RW>
__device__ __forceinline__ void mxfp4_w2_load_half_4096(
    const std::uint8_t* __restrict__ wb, const std::uint8_t* __restrict__ sb,
    int r0, int lane, int i0, std::uint32_t (&wv)[RW][8], std::uint32_t (&ev)[RW][8]) {
#pragma unroll
  for (int j = 0; j < RW; ++j) {
    const std::size_t rw = static_cast<std::size_t>(r0 + j) * 2048ULL;
    const std::size_t rs = static_cast<std::size_t>(r0 + j) * 128ULL;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int it = i0 + u;
      wv[j][u] = mx4_ldg_stream_u32(reinterpret_cast<const std::uint32_t*>(wb + rw + it * 128 + lane * 4));
      ev[j][u] = __ldg(sb + rs + it * 8 + (lane >> 2));
    }
  }
}

template <int RW, bool X16>
__device__ __forceinline__ void mxfp4_w2_mul_half_4096(
    int i0, int lane, const std::int8_t* xq, const std::int8_t* xr, const float* xsc,
    const std::uint32_t (&wv)[RW][8], const std::uint32_t (&ev)[RW][8], float (&acc)[RW]) {
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int it = i0 + u;
    const int2 xh = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
    int2 xlo = make_int2(0, 0);
    if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
    const float xl = xsc[it * 2 + (lane >> 4)];
#pragma unroll
    for (int j = 0; j < RW; ++j) {
      acc[j] = fmaf(mx4_dp4a_8<X16>(wv[j][u], xh, xlo, ev[j][u]), xl, acc[j]);
    }
  }
}

// Single-expert dp4a W1 (768 -> 4096) with 100% lane utilization, software pipelining & fused relu2->int8 epilogue.
// Grid: dim3(32), Block: 256 (8 warps x 16 rows = 128 rows/CTA).
template <bool X16>
__global__ void __launch_bounds__(256) mxfp4_w1_dp4a_single_kernel(
    const std::uint8_t* __restrict__ blob,
    const float* __restrict__ x_latent,
    std::uint8_t* __restrict__ act_slot,
    float clamp_scale, float inv_clamp_scale) {
  __shared__ __align__(16) std::int8_t xq[768];
  __shared__ __align__(16) std::int8_t xr[X16 ? 768 : 16];
  __shared__ float xsc[6];
  __shared__ __align__(16) float hs[128];

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int chunk = static_cast<int>(blockIdx.x);

  const std::uint8_t* wb = blob;
  const std::uint8_t* sb = blob + 4096ULL * 384ULL;

  // Software-prefetch row group 0 BEFORE quantizing activation!
  std::uint32_t wvn[4][3], evn[4][3];
  mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16, lane, wvn, evn);

  if (warp < 6) {
    const float4 xv = *reinterpret_cast<const float4*>(x_latent + warp * 128 + lane * 4);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    *reinterpret_cast<std::uint32_t*>(xq + warp * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(xr + warp * 128 + lane * 4) = wl;
    if (lane == 0) xsc[warp] = sc;
  }
  __syncthreads();

  int2 xh[3], xlo[3];
  float xl[3];
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    xh[it] = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
    if constexpr (X16) xlo[it] = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
    else xlo[it] = make_int2(0, 0);
    xl[it] = xsc[it * 2 + (lane >> 4)];
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    std::uint32_t wv[4][3], ev[4][3];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int it = 0; it < 3; ++it) { wv[j][it] = wvn[j][it]; ev[j][it] = evn[j][it]; }
    if (g < 3) mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16 + (g + 1) * 4, lane, wvn, evn);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = 0.0f;
#pragma unroll
      for (int it = 0; it < 3; ++it) a = fmaf(mx4_dp4a_8<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
      const float sum = warp_sum_xor(a);
      if (lane == 0) hs[warp * 16 + g * 4 + j] = sum;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {
        clamped_relu2_val(hv.x, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.y, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.z, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.w, clamp_scale, inv_clamp_scale)};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    *reinterpret_cast<std::uint32_t*>(act_slot + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(act_slot + kMxfp4ActLoOff + chunk * 128 + lane * 4) = wl;
    if (lane == 0) reinterpret_cast<float*>(act_slot + kMxfp4ActScaleOff)[chunk] = sc;
  }
}

// Single-expert dp4a W2 (4096 -> 768) with software pipelining across the two 2048-col halves.
// Grid: dim3(48), Block: 256 (8 warps x 2 rows = 16 rows/CTA).
template <bool X16, bool ACCUM>
__global__ void __launch_bounds__(256) mxfp4_w2_dp4a_single_kernel(
    const std::uint8_t* __restrict__ blob,
    const std::uint8_t* __restrict__ act_slot,
    float* __restrict__ y_out,
    float route_weight) {
  constexpr int kRW = 2;
  __shared__ __align__(16) std::int8_t xq[4096];
  __shared__ __align__(16) std::int8_t xr[X16 ? 4096 : 16];
  __shared__ float xsc[32];

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r0 = static_cast<int>(blockIdx.x) * (8 * kRW) + warp * kRW;

  const std::uint8_t* wb = blob + (4096ULL * 384ULL + 4096ULL * 24ULL);
  const std::uint8_t* sb = wb + 768ULL * 2048ULL;

  std::uint32_t wa[kRW][8], ea[kRW][8];
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 0, wa, ea);

  *reinterpret_cast<uint4*>(xq + threadIdx.x * 16) =
      *reinterpret_cast<const uint4*>(act_slot + threadIdx.x * 16);
  if constexpr (X16) {
    *reinterpret_cast<uint4*>(xr + threadIdx.x * 16) =
        *reinterpret_cast<const uint4*>(act_slot + kMxfp4ActLoOff + threadIdx.x * 16);
  }
  if (threadIdx.x < 32) {
    xsc[threadIdx.x] = reinterpret_cast<const float*>(act_slot + kMxfp4ActScaleOff)[threadIdx.x];
  }
  __syncthreads();

  float acc[kRW] = {0.0f, 0.0f};
  std::uint32_t wb2[kRW][8], eb2[kRW][8];
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 8, wb2, eb2);
  mxfp4_w2_mul_half_4096<kRW, X16>(0, lane, xq, xr, xsc, wa, ea, acc);
  mxfp4_w2_mul_half_4096<kRW, X16>(8, lane, xq, xr, xsc, wb2, eb2, acc);

#pragma unroll
  for (int j = 0; j < kRW; ++j) {
    const float v = warp_sum_xor(acc[j]) * route_weight;
    if (lane == 0) {
      if constexpr (ACCUM) y_out[r0 + j] += v;
      else y_out[r0 + j] = v;
    }
  }
}

__device__ __forceinline__ float mxfp4_dot_row_h2(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    const __half2* __restrict__ sm_x2,
    int n_blocks,
    int lane) {
  float acc = 0.0f;
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = w4[blk];
    const float scale = ue8m0_to_f32(s_row[blk]);
    const __half2* xb = sm_x2 + (blk << 4);  // 16 half2 = 32 elements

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

template <int WARPS_PER_BLOCK = 4, bool ACCUM = false>
__global__ void mxfp4_gemv_f32_kernel(
    const std::uint8_t* __restrict__ weights,
    const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    float out_scale) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float val = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane) * out_scale;
  if (lane == 0) {
    if constexpr (ACCUM) {
      y[row] += val;
    } else {
      y[row] = val;
    }
  }
}

// Fused non-gated MXFP4 w1 GEMV + Clamped Squared-ReLU for NemoChonk experts!
// Note: K = expert_latent_dim = 768 -> n_blocks = 24 (< 32!), so a single warp finishes 1 row in
// ONE loop iteration with ZERO extra loops!
template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_w1_clamped_relu2_f32_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    int M,
    int K,
    float clamp_scale,
    float inv_clamp_scale,
    float route_weight) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = w1_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w1_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float v = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane);
  if (lane == 0) {
    act_out[row] = clamped_relu2_val(v, clamp_scale, inv_clamp_scale) * route_weight;
  }
}

// Batched TB=2..4 MXFP4 dot product: unpacks E2M1 nibbles ONCE and reuses across all TB tokens.
template <int TB>
__device__ __forceinline__ void mxfp4_dot_row_batch_h2(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    const __half2* __restrict__ sm_x2,  // [TB, K/2]
    int k2,
    int n_blocks,
    int lane,
    float acc[TB]) {
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = w4[blk];
    const float scale = ue8m0_to_f32(s_row[blk]);
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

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
      const __half2* xb = sm_x2 + t * k2 + (blk << 4);
      __half2 bacc0 = __float2half2_rn(0.0f);
      __half2 bacc1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int j = 0; j < 16; j += 2) {
        bacc0 = __hfma2(w_h2[j], xb[j], bacc0);
        bacc1 = __hfma2(w_h2[j + 1], xb[j + 1], bacc1);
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

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_w1_clamped_relu2_batch_f32_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const float* __restrict__ x_batch,  // [TB, K]
    float* __restrict__ act_batch,      // [TB, M]
    int M,
    int K,
    float clamp_scale,
    float inv_clamp_scale,
    float4 rw4) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x_batch);
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = w1_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w1_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
    const float rws[4] = {rw4.x, rw4.y, rw4.z, rw4.w};
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      act_batch[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] =
          clamped_relu2_val(acc[t], clamp_scale, inv_clamp_scale) * rws[t];
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_w2_accum_batch_f32_kernel(
    const std::uint8_t* __restrict__ w2_w,
    const std::uint8_t* __restrict__ w2_s,
    const float* __restrict__ act_batch,  // [TB, K]
    float* __restrict__ y_batch,          // [TB, M]
    int M,
    int K) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(act_batch);
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = w2_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w2_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      y_batch[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] += acc[t];
    }
  }
}

inline void launch_mxfp4_gemv_f32(
    const std::uint8_t* weights, const std::uint8_t* scales, const float* x, float* y,
    int M, int K, float out_scale = 1.0f, cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
  mxfp4_gemv_f32_kernel<kWarps, false><<<blocks, kWarps * 32, smem, stream>>>(
      weights, scales, x, y, M, K, out_scale);
}

inline void launch_mxfp4_gemv_add_f32(
    const std::uint8_t* weights, const std::uint8_t* scales, const float* x, float* y_accum,
    int M, int K, float out_scale = 1.0f, cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
  mxfp4_gemv_f32_kernel<kWarps, true><<<blocks, kWarps * 32, smem, stream>>>(
      weights, scales, x, y_accum, M, K, out_scale);
}

inline void launch_mxfp4_w1_clamped_relu2_f32(
    const std::uint8_t* w1_w, const std::uint8_t* w1_s, const float* x, float* act_out,
    int M, int K, float clamp_scale = 16.0f, float route_weight = 1.0f,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 8;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
  mxfp4_w1_clamped_relu2_f32_kernel<kWarps><<<blocks, kWarps * 32, smem, stream>>>(
      w1_w, w1_s, x, act_out, M, K, clamp_scale, 1.0f / clamp_scale, route_weight);
}

#endif  // __CUDACC__

}  // namespace lechaton::kernels
