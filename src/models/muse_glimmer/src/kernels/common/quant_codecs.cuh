#pragma once

// Exact quantization codecs for Meta Muse Glimmer 1.5:
//   - INT4 fractional_q4 (group_size 256): dequant = (u4 + offset_f16) * scale_f16
//   - INT4 affine (group_size 32, vision): dequant = u4 * scale_f16 + min_f16
//   - INT8 symmetric (group_size 32, vision): dequant = i8 * scale_f16
//   - NVFP4 (FP4 E2M1, group_size 16, FP8 E4M3FN block scale + FP32 tensor scale):
//     both sm_89 PRMT register-only and sm_120a native PTX
//   - MXFP8 (FP8 E4M3FN + UE8M0 scale per 32, vision NVFP4 checkpoint)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace mask::kernels {

// Exact FP8 E4M3FN (finite-only, bias=7, max=448.0) -> float32 decoder (host + device).
// On device (sm_89+), uses native single-instruction FP8 E4M3 conversion instead of software ldexpf!
__host__ __device__ __forceinline__ float fp8_e4m3fn_to_float(std::uint8_t bits) noexcept {
#ifdef __CUDA_ARCH__
  if ((bits & 0x7Fu) == 0x7Fu) return 0.0f;  // exact NaN guard matching host
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
#else
  const std::uint32_t sign = (bits >> 7) & 1u;
  const std::uint32_t exp = (bits >> 3) & 0xFu;
  const std::uint32_t mant = bits & 0x7u;
  float val = 0.0f;
  if (exp == 0u) {
    val = static_cast<float>(mant) * (1.0f / 512.0f);  // 2^-6 * (mant / 8)
  } else if (exp == 15u && mant == 7u) {
    val = 0.0f;  // NaN guard
  } else {
    const int e = static_cast<int>(exp) - 7;
    const float m = 1.0f + static_cast<float>(mant) * 0.125f;
    val = ldexpf(m, e);
  }
  return sign ? -val : val;
#endif
}

__host__ __device__ __forceinline__ std::uint8_t float_to_fp8_e4m3fn(float v) noexcept {
#ifdef __CUDA_ARCH__
  return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
  const std::uint8_t sign = (v < 0.0f || std::signbit(v)) ? 0x80u : 0u;
  float a = fabsf(v);
  if (!(a > 0.0f)) return sign;
  if (a >= 448.0f) return static_cast<std::uint8_t>(sign | 0x7Eu);
  if (a < 0.015625f) {  // subnormal: < 2^-6
    int m = static_cast<int>(nearbyintf(a * 512.0f));
    if (m <= 0) return sign;
    if (m >= 8) return static_cast<std::uint8_t>(sign | 0x08u);
    return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(m));
  }
  int e = 0;
  const float frac = frexpf(a, &e);  // a = frac * 2^e, frac in [0.5, 1)
  int exp = (e - 1) + 7;
  int mant = static_cast<int>(nearbyintf((frac * 2.0f - 1.0f) * 8.0f));
  if (mant == 8) {
    mant = 0;
    ++exp;
  }
  if (exp >= 15 && mant >= 7) {
    exp = 15;
    mant = 6;
  }
  if (exp <= 0) return sign;
  return static_cast<std::uint8_t>(sign | (static_cast<std::uint8_t>(exp) << 3) |
                                   static_cast<std::uint8_t>(mant & 7));
#endif
}

// UE8M0 power-of-two scale (MXFP8/MXFP4): 2^(e - 127)
__host__ __device__ __forceinline__ float ue8m0_to_float(std::uint8_t e) noexcept {
  if (e == 255u) return 0.0f;
  const std::uint32_t bits = static_cast<std::uint32_t>(e) << 23;
  float out;
#ifdef __CUDA_ARCH__
  out = __uint_as_float(bits);
#else
  union { std::uint32_t u; float f; } cvt{bits};
  out = cvt.f;
#endif
  return out;
}

// Host-side E2M1 FP4 decode/encode (exact RTNE).
__host__ __device__ __forceinline__ float nvfp4_e2m1_decode_scalar(std::uint8_t nibble) noexcept {
  constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nibble & 0xFu];
}

__host__ __device__ __forceinline__ std::uint8_t nvfp4_e2m1_encode_scalar(float v) noexcept {
  const std::uint8_t sign = std::signbit(v) ? 8u : 0u;
  const float a = fabsf(v);
  std::uint8_t code = 7u;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  return static_cast<std::uint8_t>(sign | code);
}

#ifdef __CUDACC__

__device__ __forceinline__ __half2 nvfp4_unpack_byte_h2(std::uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  std::uint32_t out;
  asm volatile(
      "{\n"
      ".reg .b8 b0;\n"
      "cvt.u8.u32 b0, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "}\n"
      : "=r"(out)
      : "r"(static_cast<std::uint32_t>(byte)));
  return *reinterpret_cast<const __half2*>(&out);
#else
  constexpr std::uint32_t kLutLo = 0x3E3C3800u;
  constexpr std::uint32_t kLutHi = 0x46444240u;
  const std::uint32_t n0 = byte & 0xFu;
  const std::uint32_t n1 = (byte >> 4) & 0xFu;
  const std::uint32_t m0 = n0 & 7u;
  const std::uint32_t m1 = n1 & 7u;
  const std::uint32_t hb0 = __byte_perm((m0 < 4u) ? kLutLo : kLutHi, 0u, (m0 & 3u));
  const std::uint32_t hb1 = __byte_perm((m1 < 4u) ? kLutLo : kLutHi, 0u, (m1 & 3u));
  const std::uint32_t h0 = ((hb0 & 0xFFu) << 8) | ((n0 & 8u) << 12);
  const std::uint32_t h1 = ((hb1 & 0xFFu) << 8) | ((n1 & 8u) << 12);
  const std::uint32_t packed = h0 | (h1 << 16);
  return *reinterpret_cast<const __half2*>(&packed);
#endif
}

__device__ __forceinline__ float2 nvfp4_unpack_byte_f2(std::uint8_t byte) {
  return __half22float2(nvfp4_unpack_byte_h2(byte));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

#endif  // __CUDACC__

}  // namespace mask::kernels
