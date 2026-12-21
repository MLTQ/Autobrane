#pragma once

// Normalized Sylvester Walsh-Hadamard transform (FWHT) in warp registers.
// Orthogonal & self-inverse: H_D * H_D = I_D.
// Each warp (32 lanes) transforms a D-element vector where each lane holds D/32 elements:
//   - D=256: 8 elements/lane (3 local butterfly stages + 5 warp-shuffle stages, scale 1/16)
//   - D=128: 4 elements/lane (2 local butterfly stages + 5 warp-shuffle stages, scale 1/sqrt(128))
//   - D=64:  2 elements/lane (1 local butterfly stage  + 5 warp-shuffle stages, scale 1/8)

#include <cuda_runtime.h>

namespace qwunner::kernels {

__device__ __forceinline__ void fwht_warp_256(float (&v)[8]) {
  // Stage 0 (stride 1), Stage 1 (stride 2), Stage 2 (stride 4) in registers.
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], b0 = v[i + 2];
    float a1 = v[i + 1], b1 = v[i + 3];
    v[i] = a0 + b0;
    v[i + 2] = a0 - b0;
    v[i + 1] = a1 + b1;
    v[i + 3] = a1 - b1;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = v[i], b = v[i + 4];
    v[i] = a + b;
    v[i + 4] = a - b;
  }
  // Stages 3..7 across the 32 warp lanes (lane holds elements [lane*8 .. lane*8+7]).
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int bit = 1; bit < 32; bit <<= 1) {
    const bool upper = (lane & bit) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
      v[i] = upper ? (other - v[i]) : (v[i] + other);
    }
  }
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= kScale;
}

__device__ __forceinline__ void fwht_warp_128(float (&v)[4]) {
  {
    float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a0 - b0;
    v[2] = a1 + b1; v[3] = a1 - b1;
  }
  {
    float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
    v[0] = a0 + b0; v[2] = a0 - b0;
    v[1] = a1 + b1; v[3] = a1 - b1;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int bit = 1; bit < 32; bit <<= 1) {
    const bool upper = (lane & bit) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
      v[i] = upper ? (other - v[i]) : (v[i] + other);
    }
  }
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= kScale;
}

__device__ __forceinline__ void fwht_warp_64(float (&v)[2]) {
  const float a = v[0], b = v[1];
  v[0] = a + b;
  v[1] = a - b;
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int bit = 1; bit < 32; bit <<= 1) {
    const bool upper = (lane & bit) != 0;
    const float o0 = __shfl_xor_sync(0xffffffffu, v[0], bit);
    const float o1 = __shfl_xor_sync(0xffffffffu, v[1], bit);
    v[0] = upper ? (o0 - v[0]) : (v[0] + o0);
    v[1] = upper ? (o1 - v[1]) : (v[1] + o1);
  }
  constexpr float kScale = 0.125f;  // 1 / sqrt(64)
  v[0] *= kScale;
  v[1] *= kScale;
}

}  // namespace qwunner::kernels
