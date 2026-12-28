#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qwunner::kernels {

__device__ __forceinline__ float sigmoid_f(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}
__device__ __forceinline__ float silu_f(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}
__device__ __forceinline__ float softplus_f(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float round_bf16_f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ float2 bf16x2_to_float2(std::uint32_t bits) {
  const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&bits);
  return __bfloat1622float2(p);
}

// Ada-native lossless FP8 E4M3x2 -> float2 via hardware cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ float2 fp8x2_e4m3_to_float2(std::uint16_t raw) {
  __nv_fp8x2_e4m3 x;
  x.__x = raw;
  return static_cast<float2>(x);
}

__device__ __forceinline__ float fp8_e4m3_to_float(std::uint8_t raw) {
  const std::uint16_t dup = static_cast<std::uint16_t>(raw) | (static_cast<std::uint16_t>(raw) << 8);
  return fp8x2_e4m3_to_float2(dup).x;
}

__device__ __forceinline__ std::uint8_t float_to_fp8_e4m3(float v) {
  __nv_fp8_e4m3 x(v);
  return x.__x;
}

// Ada/Ampere+ (sm_80+) L2 streaming cache policy: mark one-pass weights/experts as evict_first
// so they never evict hot activations, KV caches, or the L2-resident 32K draft head!
__device__ __forceinline__ std::uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint64_t pol = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0;
#endif
}

// Streaming L2 evict-first loads with 256B L2 prefetch on sm_80+ (fallback to ld.global.cs on sm_75).
__device__ __forceinline__ uint4 ldg_stream_u4(const void* p, std::uint64_t pol) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
#else
  (void)pol;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ uint2 ldg_stream_u2(const void* p, std::uint64_t pol) {
  uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(pol));
#else
  (void)pol;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ std::uint32_t ldg_stream_u32(const void* p, std::uint64_t pol) {
  std::uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
               : "=r"(v)
               : "l"(p), "l"(pol));
#else
  (void)pol;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ std::uint16_t ldg_stream_u16(const void* p, std::uint64_t pol) {
  std::uint16_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
#else
  (void)pol;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
#endif
  return v;
}

// Streaming L2 evict-first loads for one-pass weights / KV caches (compat wrappers).
__device__ __forceinline__ uint4 ldg_cs_u4(const void* p) {
  return ldg_stream_u4(p, l2_evict_first_policy());
}

__device__ __forceinline__ uint2 ldg_cs_u2(const void* p) {
  return ldg_stream_u2(p, l2_evict_first_policy());
}

}  // namespace qwunner::kernels
