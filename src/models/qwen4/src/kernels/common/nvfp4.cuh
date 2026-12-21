#pragma once

// Bit-exact NVFP4 (FP4 E2M1) unpack & pack codecs for BOTH:
//   - primary GPU / Ada Lovelace (sm_89): register-only PRMT (__byte_perm) unpack adapted from Squidling
//   - sm_120a GPU / Blackwell (sm_120a): native cvt.rn.f16x2.e2m1x2 / cvt.rn.satfinite.e2m1x2.f32 PTX
//
// E2M1 table (4-bit nibble: [sign | exp(2) | mant(1)]):
//   0..7:  0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
//   8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qwunner::kernels {

#ifdef __CUDACC__
// Unpack one packed byte (low nibble = x, high nibble = y) into half2 (exact on sm_89 and sm_120a).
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
  // Squidling sm_89 register-only PRMT E2M1 -> FP16x2 decoder.
  // Magnitude high-bytes of FP16 for codes 0..7:
  //   0x00 (0.0), 0x38 (0.5), 0x3C (1.0), 0x3E (1.5) -> 0x3E3C3800
  //   0x40 (2.0), 0x42 (3.0), 0x44 (4.0), 0x46 (6.0) -> 0x46444240
  // Note: low byte of FP16 is 0x00 for every E2M1 value!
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

// Round-to-nearest-even (ties to even) scalar float -> 4-bit E2M1 nibble.
// Midpoints between consecutive E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
//   0.25 (even=0), 0.75 (even=2), 1.25 (even=2), 1.75 (even=4), 2.5 (even=4), 3.5 (even=6), 5.0 (even=6).
__device__ __forceinline__ std::uint8_t nvfp4_pack_scalar_rtne(float v) {
  const std::uint32_t sign = (std::signbit(v) ? 8u : 0u);
  const float a = fabsf(v);
  std::uint32_t code;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  else code = 7u;
  return static_cast<std::uint8_t>(sign | code);
}

// Pack two floats (lo, hi) into one E2M1x2 byte (exact RTNE on both sm_89 and sm_120a).
__device__ __forceinline__ std::uint8_t nvfp4_pack_f2_byte(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  std::uint16_t out;
  asm volatile("{\n.reg .b8 b0;\ncvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\ncvt.u16.u8 %0, b0;\n}\n"
               : "=h"(out)
               : "f"(lo), "f"(hi));
  return static_cast<std::uint8_t>(out);
#else
  return static_cast<std::uint8_t>(nvfp4_pack_scalar_rtne(lo) | (nvfp4_pack_scalar_rtne(hi) << 4));
#endif
}

// Bit-exact hardware PRMT / Blackwell native decode of 4 packed E2M1 bytes (8 weights) -> 4 BF16x2 words.
__device__ __forceinline__ std::uint32_t nvfp4_prmt_b32(std::uint32_t a, std::uint32_t b,
                                                        std::uint32_t sel) {
  std::uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ void bf16x2_from_e2m1x2_pair_sw(std::uint32_t two_bytes,
                                                           std::uint32_t& h0, std::uint32_t& h1) {
  const std::uint32_t sel = two_bytes & 0x7777u;
  const std::uint32_t lo4 = nvfp4_prmt_b32(0xC0800000u, 0xC0804000u, sel);
  const std::uint32_t hi4m = nvfp4_prmt_b32(0x3F3F3F00u, 0x40404040u, sel);
  const std::uint32_t s4 = nvfp4_prmt_b32(0x80808080u, 0x80808080u, two_bytes);
  const std::uint32_t hi4 = hi4m | ((s4 << 7) & 0x80808080u);
  h0 = nvfp4_prmt_b32(lo4, hi4, 0x5140u);
  h1 = nvfp4_prmt_b32(lo4, hi4, 0x7362u);
}

__device__ __forceinline__ void bf16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&b)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
      "}"
      : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
      : "r"(w));
#else
  std::uint32_t f[4];
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}"
      : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
      : "r"(w));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 v =
        __float22bfloat162_rn(__half22float2(*reinterpret_cast<const __half2*>(&f[i])));
    b[i] = *reinterpret_cast<const std::uint32_t*>(&v);
  }
#endif
#else
  bf16x2_from_e2m1x2_pair_sw(w, b[0], b[1]);
  bf16x2_from_e2m1x2_pair_sw(w >> 16, b[2], b[3]);
#endif
}
#endif  // __CUDACC__

// Host-side reference helpers for tests & load-time quantization.
inline float nvfp4_decode_host(std::uint8_t nibble) {
  static constexpr float kTable[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kTable[nibble & 0xFu];
}

inline std::uint8_t nvfp4_encode_host(float v) {
  const std::uint8_t sign = std::signbit(v) ? 8u : 0u;
  const float a = std::fabs(v);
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

}  // namespace qwunner::kernels
