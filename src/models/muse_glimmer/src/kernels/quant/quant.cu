#include "kernels/quant/quant.h"

#include "core/mask_cuda_check.h"
#include "kernels/common/quant_codecs.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace mask::kernels {
namespace {

// ──────────────────────────────────────────────────────────────────────────────
// Vectorized W4/W8/BF16 GEMV kernels (1 warp = 1 output row, M <= 16 batched)
// Each warp loops over K in strides of 32 lanes (with 128-bit/64-bit loads for Q4).
// ──────────────────────────────────────────────────────────────────────────────

template <bool OutF32, bool Accumulate, int MFixed>
__global__ void gemv_frac_q4_256_kernel(
    const std::uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int M_runtime, int N, int K) {
  // 4 warps per block (128 threads), 1 warp per output row.
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const int M = (MFixed > 0) ? MFixed : M_runtime;
  constexpr int kAccSize = (MFixed > 0) ? MFixed : 16;

  const int num_groups = K >> 8;  // K / 256
  const std::uint8_t* wp_row = W_packed + static_cast<std::size_t>(row) * (K >> 1);
  const __half* ws_row = W_scale + static_cast<std::size_t>(row) * num_groups;
  const __half* wo_row = W_offset + static_cast<std::size_t>(row) * num_groups;

  float acc[kAccSize];
#pragma unroll
  for (int m = 0; m < kAccSize; ++m) acc[m] = 0.0f;

  // Each group has 256 weights = 128 packed bytes = 32 lanes * 4 bytes (8 weights per lane!).
  for (int g = 0; g < num_groups; ++g) {
    const float sc = __half2float(ws_row[g]);
    const float off = __half2float(wo_row[g]);
    const int k_base = (g << 8) + (lane << 3);  // 8 weights per lane

    const std::uint32_t packed4 =
        *reinterpret_cast<const std::uint32_t*>(wp_row + (g << 7) + (lane << 2));

    float w[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t b = (packed4 >> (i * 8)) & 0xFFu;
      const float q0 = static_cast<float>(b & 0xFu);
      const float q1 = static_cast<float>(b >> 4);
      w[i * 2 + 0] = (q0 + off) * sc;
      w[i * 2 + 1] = (q1 + off) * sc;
    }

    if constexpr (MFixed > 0) {
#pragma unroll
      for (int m = 0; m < MFixed; ++m) {
        const __nv_bfloat162* x2 =
            reinterpret_cast<const __nv_bfloat162*>(X + static_cast<std::size_t>(m) * K + k_base);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        acc[m] += w[0] * f0.x + w[1] * f0.y + w[2] * f1.x + w[3] * f1.y +
                  w[4] * f2.x + w[5] * f2.y + w[6] * f3.x + w[7] * f3.y;
      }
    } else {
      for (int m = 0; m < M; ++m) {
        const __nv_bfloat162* x2 =
            reinterpret_cast<const __nv_bfloat162*>(X + static_cast<std::size_t>(m) * K + k_base);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        acc[m] += w[0] * f0.x + w[1] * f0.y + w[2] * f1.x + w[3] * f1.y +
                  w[4] * f2.x + w[5] * f2.y + w[6] * f3.x + w[7] * f3.y;
      }
    }
  }

  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  auto store_m = [&](int m, float s) {
    if (lane == 0) {
      s += bval;
      const std::size_t idx = static_cast<std::size_t>(m) * N + row;
      if constexpr (OutF32) {
        float* yp = static_cast<float*>(Y);
        yp[idx] = Accumulate ? (yp[idx] + s) : s;
      } else {
        __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y);
        yp[idx] = __float2bfloat16(Accumulate ? (__bfloat162float(yp[idx]) + s) : s);
      }
    }
  };
  if constexpr (MFixed > 0) {
#pragma unroll
    for (int m = 0; m < MFixed; ++m) store_m(m, warp_reduce_sum(acc[m]));
  } else {
    for (int m = 0; m < M; ++m) store_m(m, warp_reduce_sum(acc[m]));
  }
}

template <bool OutF32, bool Accumulate, int MFixed>
__global__ void gemv_nvfp4_16_kernel(
    const std::uint8_t* __restrict__ W_packed,
    const std::uint8_t* __restrict__ W_scale_fp8,
    float global_scale,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int M_runtime, int N, int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const int M = (MFixed > 0) ? MFixed : M_runtime;
  constexpr int kAccSize = (MFixed > 0) ? MFixed : 16;

  const int num_groups = K >> 4;  // K / 16
  const std::uint8_t* wp_row = W_packed + static_cast<std::size_t>(row) * (K >> 1);
  const std::uint8_t* ws_row = W_scale_fp8 + static_cast<std::size_t>(row) * num_groups;

  float acc[kAccSize];
#pragma unroll
  for (int m = 0; m < kAccSize; ++m) acc[m] = 0.0f;

  // Each lane handles one 16-weight group (8 packed bytes) per step across 32 lanes (512 weights/iter).
  for (int g = lane; g < num_groups; g += 32) {
    const float sc = fp8_e4m3fn_to_float(ws_row[g]) * global_scale;
    const int k_base = g << 4;
    const std::uint64_t packed8 =
        *reinterpret_cast<const std::uint64_t*>(wp_row + (g << 3));

    float w[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t byte = static_cast<std::uint8_t>((packed8 >> (i * 8)) & 0xFFu);
      const float2 p = nvfp4_unpack_byte_f2(byte);
      w[i * 2 + 0] = p.x * sc;
      w[i * 2 + 1] = p.y * sc;
    }

    if constexpr (MFixed > 0) {
#pragma unroll
      for (int m = 0; m < MFixed; ++m) {
        const __nv_bfloat162* x2 =
            reinterpret_cast<const __nv_bfloat162*>(X + static_cast<std::size_t>(m) * K + k_base);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float2 xf = __bfloat1622float2(x2[i]);
          dot += w[i * 2 + 0] * xf.x + w[i * 2 + 1] * xf.y;
        }
        acc[m] += dot;
      }
    } else {
      for (int m = 0; m < M; ++m) {
        const __nv_bfloat162* x2 =
            reinterpret_cast<const __nv_bfloat162*>(X + static_cast<std::size_t>(m) * K + k_base);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float2 xf = __bfloat1622float2(x2[i]);
          dot += w[i * 2 + 0] * xf.x + w[i * 2 + 1] * xf.y;
        }
        acc[m] += dot;
      }
    }
  }

  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  auto store_m = [&](int m, float s) {
    if (lane == 0) {
      s += bval;
      const std::size_t idx = static_cast<std::size_t>(m) * N + row;
      if constexpr (OutF32) {
        float* yp = static_cast<float*>(Y);
        yp[idx] = Accumulate ? (yp[idx] + s) : s;
      } else {
        __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y);
        yp[idx] = __float2bfloat16(Accumulate ? (__bfloat162float(yp[idx]) + s) : s);
      }
    }
  };
  if constexpr (MFixed > 0) {
#pragma unroll
    for (int m = 0; m < MFixed; ++m) store_m(m, warp_reduce_sum(acc[m]));
  } else {
    for (int m = 0; m < M; ++m) store_m(m, warp_reduce_sum(acc[m]));
  }
}

template <bool OutF32, bool Accumulate>
__global__ void gemv_int4_affine_32_kernel(
    const std::uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_min,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int M, int N, int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const int num_groups = K >> 5;  // K / 32
  const std::uint8_t* wp_row = W_packed + static_cast<std::size_t>(row) * (K >> 1);
  const __half* ws_row = W_scale + static_cast<std::size_t>(row) * num_groups;
  const __half* wm_row = W_min + static_cast<std::size_t>(row) * num_groups;

  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int g = lane; g < num_groups; g += 32) {
    const float sc = __half2float(ws_row[g]);
    const float mn = __half2float(wm_row[g]);
    const int k_base = g << 5;
    const std::uint8_t* gp = wp_row + (g << 4);
    for (int m = 0; m < M; ++m) {
      const __nv_bfloat162* x2 =
          reinterpret_cast<const __nv_bfloat162*>(X + static_cast<std::size_t>(m) * K + k_base);
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t b = gp[i];
        const float w0 = static_cast<float>(b & 0xFu) * sc + mn;
        const float w1 = static_cast<float>(b >> 4) * sc + mn;
        const float2 xf = __bfloat1622float2(x2[i]);
        dot += w0 * xf.x + w1 * xf.y;
      }
      acc[m] += dot;
    }
  }

  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) {
      s += bval;
      const std::size_t idx = static_cast<std::size_t>(m) * N + row;
      if constexpr (OutF32) {
        float* yp = static_cast<float*>(Y);
        yp[idx] = Accumulate ? (yp[idx] + s) : s;
      } else {
        __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y);
        yp[idx] = __float2bfloat16(Accumulate ? (__bfloat162float(yp[idx]) + s) : s);
      }
    }
  }
}

template <bool OutF32, bool Accumulate>
__global__ void gemv_int8_sym_32_kernel(
    const std::int8_t* __restrict__ W_i8,
    const __half* __restrict__ W_scale,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int M, int N, int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const int num_groups = K >> 5;
  const std::int8_t* wr = W_i8 + static_cast<std::size_t>(row) * K;
  const __half* ws = W_scale + static_cast<std::size_t>(row) * num_groups;

  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int g = lane; g < num_groups; g += 32) {
    const float sc = __half2float(ws[g]);
    const int k_base = g << 5;
    for (int m = 0; m < M; ++m) {
      const __nv_bfloat16* xr = X + static_cast<std::size_t>(m) * K + k_base;
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        dot += static_cast<float>(wr[k_base + i]) * __bfloat162float(xr[i]);
      }
      acc[m] += dot * sc;
    }
  }

  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) {
      s += bval;
      const std::size_t idx = static_cast<std::size_t>(m) * N + row;
      if constexpr (OutF32) {
        float* yp = static_cast<float*>(Y);
        yp[idx] = Accumulate ? (yp[idx] + s) : s;
      } else {
        __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y);
        yp[idx] = __float2bfloat16(Accumulate ? (__bfloat162float(yp[idx]) + s) : s);
      }
    }
  }
}

template <bool OutF32, bool Accumulate>
__global__ void gemv_mxfp8_32_kernel(
    const std::uint8_t* __restrict__ W_fp8,
    const std::uint8_t* __restrict__ W_scale_inv,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int M, int N, int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const int num_groups = K >> 5;
  const std::uint8_t* wr = W_fp8 + static_cast<std::size_t>(row) * K;
  const std::uint8_t* ws = W_scale_inv + static_cast<std::size_t>(row) * num_groups;

  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int g = lane; g < num_groups; g += 32) {
    const float sc = ue8m0_to_float(ws[g]);
    const int k_base = g << 5;
    for (int m = 0; m < M; ++m) {
      const __nv_bfloat16* xr = X + static_cast<std::size_t>(m) * K + k_base;
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        dot += fp8_e4m3fn_to_float(wr[k_base + i]) * __bfloat162float(xr[i]);
      }
      acc[m] += dot * sc;
    }
  }

  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) {
      s += bval;
      const std::size_t idx = static_cast<std::size_t>(m) * N + row;
      if constexpr (OutF32) {
        float* yp = static_cast<float*>(Y);
        yp[idx] = Accumulate ? (yp[idx] + s) : s;
      } else {
        __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y);
        yp[idx] = __float2bfloat16(Accumulate ? (__bfloat162float(yp[idx]) + s) : s);
      }
    }
  }
}

template <bool OutF32, bool Accumulate>
__global__ void gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int M, int N, int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const __nv_bfloat16* wr = W + static_cast<std::size_t>(row) * K;
  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  const int K2 = K >> 1;
  const __nv_bfloat162* wr2 = reinterpret_cast<const __nv_bfloat162*>(wr);
  for (int k2 = lane; k2 < K2; k2 += 32) {
    const float2 wf = __bfloat1622float2(wr2[k2]);
    for (int m = 0; m < M; ++m) {
      const __nv_bfloat162* xr2 =
          reinterpret_cast<const __nv_bfloat162*>(X + static_cast<std::size_t>(m) * K);
      const float2 xf = __bfloat1622float2(xr2[k2]);
      acc[m] += wf.x * xf.x + wf.y * xf.y;
    }
  }
  if ((K & 1) && lane == 0) {
    const float wlast = __bfloat162float(wr[K - 1]);
    for (int m = 0; m < M; ++m) {
      acc[m] += wlast * __bfloat162float(X[static_cast<std::size_t>(m) * K + (K - 1)]);
    }
  }

  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) {
      s += bval;
      const std::size_t idx = static_cast<std::size_t>(m) * N + row;
      if constexpr (OutF32) {
        float* yp = static_cast<float*>(Y);
        yp[idx] = Accumulate ? (yp[idx] + s) : s;
      } else {
        __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y);
        yp[idx] = __float2bfloat16(Accumulate ? (__bfloat162float(yp[idx]) + s) : s);
      }
    }
  }
}

// ──────────────────────────────────────────────────────────────────────────────
// Row-slice dequantization kernels -> BF16 (for prefill / vision cuBLAS GEMM)
// ──────────────────────────────────────────────────────────────────────────────

__global__ void dequant_frac_q4_256_kernel(
    const std::uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    __nv_bfloat16* __restrict__ out,
    int row0, int n_rows, int K) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_pairs = static_cast<std::size_t>(n_rows) * (K >> 1);
  if (idx >= total_pairs) return;

  const int half_k = K >> 1;
  const int r = static_cast<int>(idx / half_k);
  const int c2 = static_cast<int>(idx % half_k);
  const int row = row0 + r;
  const int col = c2 << 1;
  const int g = col >> 8;
  const int num_g = K >> 8;

  const std::uint8_t b = W_packed[static_cast<std::size_t>(row) * half_k + c2];
  const float sc = __half2float(W_scale[static_cast<std::size_t>(row) * num_g + g]);
  const float off = __half2float(W_offset[static_cast<std::size_t>(row) * num_g + g]);
  const float v0 = (static_cast<float>(b & 0xFu) + off) * sc;
  const float v1 = (static_cast<float>(b >> 4) + off) * sc;
  reinterpret_cast<__nv_bfloat162*>(out)[idx] = __floats2bfloat162_rn(v0, v1);
}

__global__ void dequant_nvfp4_16_kernel(
    const std::uint8_t* __restrict__ W_packed,
    const std::uint8_t* __restrict__ W_scale,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int row0, int n_rows, int K) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_pairs = static_cast<std::size_t>(n_rows) * (K >> 1);
  if (idx >= total_pairs) return;

  const int half_k = K >> 1;
  const int r = static_cast<int>(idx / half_k);
  const int c2 = static_cast<int>(idx % half_k);
  const int row = row0 + r;
  const int g = (c2 << 1) >> 4;
  const int num_g = K >> 4;

  const std::uint8_t b = W_packed[static_cast<std::size_t>(row) * half_k + c2];
  const float sc = fp8_e4m3fn_to_float(W_scale[static_cast<std::size_t>(row) * num_g + g]) * global_scale;
  const float2 p = nvfp4_unpack_byte_f2(b);
  reinterpret_cast<__nv_bfloat162*>(out)[idx] = __floats2bfloat162_rn(p.x * sc, p.y * sc);
}

__global__ void dequant_int4_affine_32_kernel(
    const std::uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_min,
    __nv_bfloat16* __restrict__ out,
    int row0, int n_rows, int K) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_pairs = static_cast<std::size_t>(n_rows) * (K >> 1);
  if (idx >= total_pairs) return;

  const int half_k = K >> 1;
  const int r = static_cast<int>(idx / half_k);
  const int c2 = static_cast<int>(idx % half_k);
  const int row = row0 + r;
  const int g = (c2 << 1) >> 5;
  const int num_g = K >> 5;

  const std::uint8_t b = W_packed[static_cast<std::size_t>(row) * half_k + c2];
  const float sc = __half2float(W_scale[static_cast<std::size_t>(row) * num_g + g]);
  const float mn = __half2float(W_min[static_cast<std::size_t>(row) * num_g + g]);
  const float v0 = static_cast<float>(b & 0xFu) * sc + mn;
  const float v1 = static_cast<float>(b >> 4) * sc + mn;
  reinterpret_cast<__nv_bfloat162*>(out)[idx] = __floats2bfloat162_rn(v0, v1);
}

__global__ void dequant_int8_sym_32_kernel(
    const std::int8_t* __restrict__ W_i8,
    const __half* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ out,
    int row0, int n_rows, int K) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n_rows) * K;
  if (idx >= total) return;

  const int r = static_cast<int>(idx / K);
  const int c = static_cast<int>(idx % K);
  const int row = row0 + r;
  const int g = c >> 5;
  const int num_g = K >> 5;
  const float sc = __half2float(W_scale[static_cast<std::size_t>(row) * num_g + g]);
  out[idx] = __float2bfloat16(static_cast<float>(W_i8[static_cast<std::size_t>(row) * K + c]) * sc);
}

__global__ void dequant_mxfp8_32_kernel(
    const std::uint8_t* __restrict__ W_fp8,
    const std::uint8_t* __restrict__ W_scale_inv,
    __nv_bfloat16* __restrict__ out,
    int row0, int n_rows, int K) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n_rows) * K;
  if (idx >= total) return;

  const int r = static_cast<int>(idx / K);
  const int c = static_cast<int>(idx % K);
  const int row = row0 + r;
  const int g = c >> 5;
  const int num_g = K >> 5;
  const float sc = ue8m0_to_float(W_scale_inv[static_cast<std::size_t>(row) * num_g + g]);
  out[idx] = __float2bfloat16(fp8_e4m3fn_to_float(W_fp8[static_cast<std::size_t>(row) * K + c]) * sc);
}

__global__ void add_bias_rows_bf16_kernel(__nv_bfloat16* __restrict__ Y,
                                          const __nv_bfloat16* __restrict__ bias,
                                          int M, int N, int col0, int n_cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(M) * n_cols;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / n_cols);
  const int c = static_cast<int>(idx % n_cols);
  const int col = col0 + c;
  const std::size_t pos = static_cast<std::size_t>(m) * N + col;
  Y[pos] = __float2bfloat16(__bfloat162float(Y[pos]) + __bfloat162float(bias[col]));
}

__global__ void add_bias_rows_f32_kernel(float* __restrict__ Y,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int M, int N, int col0, int n_cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(M) * n_cols;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / n_cols);
  const int c = static_cast<int>(idx % n_cols);
  const int col = col0 + c;
  Y[static_cast<std::size_t>(m) * N + col] += __bfloat162float(bias[col]);
}

// ──────────────────────────────────────────────────────────────────────────────
// Norms, activation, gating, steering, softcap, embedding gather
// ──────────────────────────────────────────────────────────────────────────────

__global__ void quant_dequant_int8_per_token_kernel(__nv_bfloat16* __restrict__ X, int K) {
  const int row = static_cast<int>(blockIdx.x);
  __nv_bfloat16* xr = X + static_cast<std::size_t>(row) * K;
  float amax = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
    amax = fmaxf(amax, fabsf(__bfloat162float(xr[i])));
  }
  amax = warp_reduce_max(amax);
  __shared__ float sm[8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  float gmax = 0.0f;
  if (threadIdx.x == 0) {
    for (int w = 0; w < static_cast<int>(blockDim.x) >> 5; ++w) gmax = fmaxf(gmax, sm[w]);
    sm[0] = gmax;
  }
  __syncthreads();
  const float scale = __half2float(__float2half(fmaxf(sm[0] / 127.0f, 5.960464477539063e-8f)));
  const float inv_s = 1.0f / scale;
  for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
    float q = nearbyintf(__bfloat162float(xr[i]) * inv_s);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    xr[i] = __float2bfloat16(q * scale);
  }
}

template <int Mode>  // 0 = weightless, 1 = centered (1 + w), 2 = standard (w)
__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ X,
                               const __nv_bfloat16* __restrict__ W,
                               __nv_bfloat16* __restrict__ Y,
                               int H, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const __nv_bfloat16* xr = X + static_cast<std::size_t>(row) * H;
  __nv_bfloat16* yr = Y + static_cast<std::size_t>(row) * H;

  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    ss += v * v;
  }
  ss = warp_reduce_sum(ss);
  __shared__ float sm[8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w) tot += sm[w];
    sm[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv_rms = sm[0];

  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    if constexpr (Mode == 1) {
      v *= (1.0f + __bfloat162float(W[i]));
    } else if constexpr (Mode == 2) {
      v *= __bfloat162float(W[i]);
    }
    yr[i] = __float2bfloat16(v);
  }
}

__global__ void post_norm_residual_add_kernel(__nv_bfloat16* __restrict__ resid,
                                              const __nv_bfloat16* __restrict__ delta,
                                              const __nv_bfloat16* __restrict__ W,
                                              int H, float post_eps) {
  const int row = static_cast<int>(blockIdx.x);
  __nv_bfloat16* rr = resid + static_cast<std::size_t>(row) * H;
  const __nv_bfloat16* dr = delta + static_cast<std::size_t>(row) * H;

  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(dr[i]);
    ss += v * v;
  }
  ss = warp_reduce_sum(ss);
  __shared__ float sm[8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w) tot += sm[w];
    sm[0] = rsqrtf(tot / static_cast<float>(H) + post_eps);
  }
  __syncthreads();
  const float inv_rms = sm[0];

  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    // Match PyTorch: hidden_states = residual + post_norm(delta).to(bf16)
    const __nv_bfloat16 normed =
        __float2bfloat16(__bfloat162float(dr[i]) * inv_rms * (1.0f + __bfloat162float(W[i])));
    rr[i] = __float2bfloat16(__bfloat162float(rr[i]) + __bfloat162float(normed));
  }
}

__global__ void residual_add_kernel(__nv_bfloat16* __restrict__ dst,
                                    const __nv_bfloat16* __restrict__ src, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
  }
}

__global__ void swiglu_mul_kernel(const __nv_bfloat16* __restrict__ gate,
                                  const __nv_bfloat16* __restrict__ up,
                                  __nv_bfloat16* __restrict__ out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    const float silu_g = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(silu_g * u);
  }
}

__global__ void sigmoid_gate_mul_kernel(__nv_bfloat16* __restrict__ attn_out,
                                        const __nv_bfloat16* __restrict__ gate, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float a = __bfloat162float(attn_out[i]);
    const float g = __bfloat162float(gate[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    attn_out[i] = __float2bfloat16(a * sig);
  }
}

__global__ void logit_scale_softcap_kernel(float* __restrict__ logits, std::size_t n,
                                           float output_mult, float softcap) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = logits[i] * output_mult;
    if (softcap > 0.0f) {
      v = softcap * tanhf(v / softcap);
    }
    logits[i] = v;
  }
}

__global__ void steering_add_kernel(__nv_bfloat16* __restrict__ H_buf,
                                    const float* __restrict__ vec,
                                    int H, float strength, bool rms_distributed) {
  const int row = static_cast<int>(blockIdx.x);
  __nv_bfloat16* hr = H_buf + static_cast<std::size_t>(row) * H;
  float eff = strength;
  if (rms_distributed) {
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
      const float v = __bfloat162float(hr[i]);
      ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sm[8];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
      float tot = 0.0f;
      for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w) tot += sm[w];
      sm[0] = sqrtf(tot / static_cast<float>(H) + 1e-8f);
    }
    __syncthreads();
    eff *= sm[0];
  }
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    hr[i] = __float2bfloat16(__bfloat162float(hr[i]) + eff * vec[i]);
  }
}

__global__ void embed_gather_kernel(
    WeightFormat fmt,
    const void* __restrict__ weight,
    const void* __restrict__ scale,
    const void* __restrict__ offset,
    float global_scale,
    int vocab_size, int H,
    const std::int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    bool apply_norm, float rms_eps) {
  const int t = static_cast<int>(blockIdx.x);
  int id = ids[t];
  if (id < 0 || id >= vocab_size) id = 0;
  __nv_bfloat16* yr = out + static_cast<std::size_t>(t) * H;

  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    float v = 0.0f;
    if (fmt == WeightFormat::FRAC_Q4_256) {
      const auto* wp = static_cast<const std::uint8_t*>(weight) + static_cast<std::size_t>(id) * (H >> 1);
      const auto* ws = static_cast<const __half*>(scale) + static_cast<std::size_t>(id) * (H >> 8);
      const auto* wo = static_cast<const __half*>(offset) + static_cast<std::size_t>(id) * (H >> 8);
      const std::uint8_t b = wp[i >> 1];
      const float q = static_cast<float>((i & 1) ? (b >> 4) : (b & 0xFu));
      const int g = i >> 8;
      v = (q + __half2float(wo[g])) * __half2float(ws[g]);
    } else if (fmt == WeightFormat::NVFP4_16) {
      const auto* wp = static_cast<const std::uint8_t*>(weight) + static_cast<std::size_t>(id) * (H >> 1);
      const auto* ws = static_cast<const std::uint8_t*>(scale) + static_cast<std::size_t>(id) * (H >> 4);
      const std::uint8_t b = wp[i >> 1];
      const std::uint8_t nib = (i & 1) ? (b >> 4) : (b & 0xFu);
      const float sc = fp8_e4m3fn_to_float(ws[i >> 4]) * global_scale;
      v = nvfp4_e2m1_decode_scalar(nib) * sc;
    } else {
      const auto* wb = static_cast<const __nv_bfloat16*>(weight) + static_cast<std::size_t>(id) * H;
      v = __bfloat162float(wb[i]);
    }
    yr[i] = __float2bfloat16(v);
    ss += v * v;
  }

  if (!apply_norm) return;
  ss = warp_reduce_sum(ss);
  __shared__ float sm[8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w) tot += sm[w];
    sm[0] = rsqrtf(tot / static_cast<float>(H) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = sm[0];
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    yr[i] = __float2bfloat16(__bfloat162float(yr[i]) * inv_rms);
  }
}

template <bool OutF32, bool Accumulate>
void launch_gemv(const QuantMatrixView& W, const __nv_bfloat16* X, void* Y, int M,
                 cudaStream_t stream) {
  const int blocks = (W.N + 3) / 4;
  constexpr int threads = 128;
  switch (W.format) {
    case WeightFormat::FRAC_Q4_256:
      if (M == 1) {
        gemv_frac_q4_256_kernel<OutF32, Accumulate, 1><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(W.weight), static_cast<const __half*>(W.scale),
            static_cast<const __half*>(W.offset), W.bias, X, Y, M, W.N, W.K);
      } else if (M == 16) {
        gemv_frac_q4_256_kernel<OutF32, Accumulate, 16><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(W.weight), static_cast<const __half*>(W.scale),
            static_cast<const __half*>(W.offset), W.bias, X, Y, M, W.N, W.K);
      } else {
        gemv_frac_q4_256_kernel<OutF32, Accumulate, 0><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(W.weight), static_cast<const __half*>(W.scale),
            static_cast<const __half*>(W.offset), W.bias, X, Y, M, W.N, W.K);
      }
      break;
    case WeightFormat::NVFP4_16:
      if (M == 1) {
        gemv_nvfp4_16_kernel<OutF32, Accumulate, 1><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(W.weight), static_cast<const std::uint8_t*>(W.scale),
            W.global_scale, W.bias, X, Y, M, W.N, W.K);
      } else if (M == 16) {
        gemv_nvfp4_16_kernel<OutF32, Accumulate, 16><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(W.weight), static_cast<const std::uint8_t*>(W.scale),
            W.global_scale, W.bias, X, Y, M, W.N, W.K);
      } else {
        gemv_nvfp4_16_kernel<OutF32, Accumulate, 0><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(W.weight), static_cast<const std::uint8_t*>(W.scale),
            W.global_scale, W.bias, X, Y, M, W.N, W.K);
      }
      break;
    case WeightFormat::INT4_AFFINE_32:
      gemv_int4_affine_32_kernel<OutF32, Accumulate><<<blocks, threads, 0, stream>>>(
          static_cast<const std::uint8_t*>(W.weight), static_cast<const __half*>(W.scale),
          static_cast<const __half*>(W.offset), W.bias, X, Y, M, W.N, W.K);
      break;
    case WeightFormat::INT8_SYM_32:
      gemv_int8_sym_32_kernel<OutF32, Accumulate><<<blocks, threads, 0, stream>>>(
          static_cast<const std::int8_t*>(W.weight), static_cast<const __half*>(W.scale),
          W.bias, X, Y, M, W.N, W.K);
      break;
    case WeightFormat::MXFP8_32:
      gemv_mxfp8_32_kernel<OutF32, Accumulate><<<blocks, threads, 0, stream>>>(
          static_cast<const std::uint8_t*>(W.weight), static_cast<const std::uint8_t*>(W.scale),
          W.bias, X, Y, M, W.N, W.K);
      break;
    case WeightFormat::BF16:
      gemv_bf16_kernel<OutF32, Accumulate><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(W.weight), W.bias, X, Y, M, W.N, W.K);
      break;
  }
}

void run_cublas_gemm(cublasHandle_t cublas, const QuantMatrixView& W,
                     const __nv_bfloat16* X, void* Y, bool out_f32, int M,
                     const QuantWorkspace* ws, cudaStream_t stream, bool accumulate) {
  MASK_CUBLAS_CHECK(cublasSetStream(cublas, stream));
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  const cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;

  if (W.format == WeightFormat::BF16) {
    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major Y^T[N, M] = W^T^T[N, K] @ X^T[K, M]
    MASK_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K, &alpha,
        W.weight, CUDA_R_16BF, W.K,
        X, CUDA_R_16BF, W.K,
        &beta, Y, c_type, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (W.bias) {
      const std::size_t total = static_cast<std::size_t>(M) * W.N;
      const int blocks = static_cast<int>((total + 255) / 256);
      if (out_f32) {
        add_bias_rows_f32_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<float*>(Y), W.bias, M, W.N, 0, W.N);
      } else {
        add_bias_rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(Y), W.bias, M, W.N, 0, W.N);
      }
    }
    return;
  }

  if (!ws || !ws->dequant_buf || ws->dequant_elems < static_cast<std::size_t>(W.K)) {
    // Fallback to batched GEMV chunks of 16 if no workspace provided
    for (int m0 = 0; m0 < M; m0 += 16) {
      const int mc = std::min(16, M - m0);
      const __nv_bfloat16* xm = X + static_cast<std::size_t>(m0) * W.K;
      void* ym = out_f32
                     ? static_cast<void*>(static_cast<float*>(Y) + static_cast<std::size_t>(m0) * W.N)
                     : static_cast<void*>(static_cast<__nv_bfloat16*>(Y) + static_cast<std::size_t>(m0) * W.N);
      if (out_f32) {
        if (accumulate) launch_gemv<true, true>(W, xm, ym, mc, stream);
        else launch_gemv<true, false>(W, xm, ym, mc, stream);
      } else {
        if (accumulate) launch_gemv<false, true>(W, xm, ym, mc, stream);
        else launch_gemv<false, false>(W, xm, ym, mc, stream);
      }
    }
    return;
  }

  const int chunk_rows = std::max(1, std::min(W.N, static_cast<int>(ws->dequant_elems / W.K)));
  for (int row0 = 0; row0 < W.N; row0 += chunk_rows) {
    const int nr = std::min(chunk_rows, W.N - row0);
    dequant_rows_to_bf16(W, row0, nr, ws->dequant_buf, stream);
    void* y_ptr = out_f32
                      ? static_cast<void*>(static_cast<float*>(Y) + row0)
                      : static_cast<void*>(static_cast<__nv_bfloat16*>(Y) + row0);
    MASK_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        nr, M, W.K, &alpha,
        ws->dequant_buf, CUDA_R_16BF, W.K,
        X, CUDA_R_16BF, W.K,
        &beta, y_ptr, c_type, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (W.bias) {
      const std::size_t total = static_cast<std::size_t>(M) * nr;
      const int blocks = static_cast<int>((total + 255) / 256);
      if (out_f32) {
        add_bias_rows_f32_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<float*>(Y), W.bias, M, W.N, row0, nr);
      } else {
        add_bias_rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(Y), W.bias, M, W.N, row0, nr);
      }
    }
  }
}

}  // namespace

void dequant_rows_to_bf16(const QuantMatrixView& W, int row0, int n_rows,
                          __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (n_rows <= 0) return;
  if (W.format == WeightFormat::BF16) {
    const auto* src = static_cast<const __nv_bfloat16*>(W.weight) + static_cast<std::size_t>(row0) * W.K;
    MASK_CUDA_CHECK(cudaMemcpyAsync(out_bf16, src, static_cast<std::size_t>(n_rows) * W.K * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    return;
  }
  constexpr int threads = 256;
  if (W.format == WeightFormat::FRAC_Q4_256) {
    const std::size_t pairs = static_cast<std::size_t>(n_rows) * (W.K >> 1);
    const int blocks = static_cast<int>((pairs + threads - 1) / threads);
    dequant_frac_q4_256_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(W.weight), static_cast<const __half*>(W.scale),
        static_cast<const __half*>(W.offset), out_bf16, row0, n_rows, W.K);
  } else if (W.format == WeightFormat::NVFP4_16) {
    const std::size_t pairs = static_cast<std::size_t>(n_rows) * (W.K >> 1);
    const int blocks = static_cast<int>((pairs + threads - 1) / threads);
    dequant_nvfp4_16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(W.weight), static_cast<const std::uint8_t*>(W.scale),
        W.global_scale, out_bf16, row0, n_rows, W.K);
  } else if (W.format == WeightFormat::INT4_AFFINE_32) {
    const std::size_t pairs = static_cast<std::size_t>(n_rows) * (W.K >> 1);
    const int blocks = static_cast<int>((pairs + threads - 1) / threads);
    dequant_int4_affine_32_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(W.weight), static_cast<const __half*>(W.scale),
        static_cast<const __half*>(W.offset), out_bf16, row0, n_rows, W.K);
  } else if (W.format == WeightFormat::INT8_SYM_32) {
    const std::size_t total = static_cast<std::size_t>(n_rows) * W.K;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    dequant_int8_sym_32_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::int8_t*>(W.weight), static_cast<const __half*>(W.scale),
        out_bf16, row0, n_rows, W.K);
  } else if (W.format == WeightFormat::MXFP8_32) {
    const std::size_t total = static_cast<std::size_t>(n_rows) * W.K;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    dequant_mxfp8_32_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(W.weight), static_cast<const std::uint8_t*>(W.scale),
        out_bf16, row0, n_rows, W.K);
  }
}

void quant_dequant_int8_per_token(__nv_bfloat16* x, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return;
  quant_dequant_int8_per_token_kernel<<<M, 256, 0, stream>>>(x, K);
}

void linear_forward(cublasHandle_t cublas, const QuantMatrixView& W,
                    const __nv_bfloat16* X, __nv_bfloat16* Y, int M,
                    const QuantWorkspace* ws, cudaStream_t stream,
                    bool int8_act_sim, bool accumulate) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  (void)int8_act_sim;  // Caller may pre-quantize X via quant_dequant_int8_per_token if desired
  if (M <= 16 && (W.format != WeightFormat::BF16 || M <= 4)) {
    if (accumulate) launch_gemv<false, true>(W, X, Y, M, stream);
    else launch_gemv<false, false>(W, X, Y, M, stream);
    return;
  }
  run_cublas_gemm(cublas, W, X, Y, /*out_f32=*/false, M, ws, stream, accumulate);
}

void linear_forward_f32(cublasHandle_t cublas, const QuantMatrixView& W,
                        const __nv_bfloat16* X, float* Y, int M,
                        const QuantWorkspace* ws, cudaStream_t stream,
                        bool int8_act_sim) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  (void)int8_act_sim;
  if (M <= 16 && (W.format != WeightFormat::BF16 || M <= 4)) {
    launch_gemv<true, false>(W, X, Y, M, stream);
    return;
  }
  run_cublas_gemm(cublas, W, X, Y, /*out_f32=*/true, M, ws, stream, /*accumulate=*/false);
}

void embed_gather_gpu(const QuantMatrixView& emb, const std::int32_t* token_ids_dev,
                      __nv_bfloat16* out_bf16, int T, bool apply_weightless_rmsnorm,
                      float rms_eps, cudaStream_t stream) {
  if (T <= 0) return;
  embed_gather_kernel<<<T, 256, 0, stream>>>(
      emb.format, emb.weight, emb.scale, emb.offset, emb.global_scale,
      emb.N, emb.K, token_ids_dev, out_bf16, apply_weightless_rmsnorm, rms_eps);
}

void embed_gather_host_row(const QuantMatrixView& host_emb, std::int32_t token_id,
                           __nv_bfloat16* out_row_host, bool apply_weightless_rmsnorm,
                           float rms_eps) {
  const int id = (token_id >= 0 && token_id < host_emb.N) ? token_id : 0;
  const int H = host_emb.K;
  double ss = 0.0;
  thread_local std::vector<float> tmp;
  tmp.resize(static_cast<std::size_t>(H));

  if (host_emb.format == WeightFormat::FRAC_Q4_256) {
    const auto* wp = static_cast<const std::uint8_t*>(host_emb.weight) + static_cast<std::size_t>(id) * (H >> 1);
    const auto* ws = static_cast<const __half*>(host_emb.scale) + static_cast<std::size_t>(id) * (H >> 8);
    const auto* wo = static_cast<const __half*>(host_emb.offset) + static_cast<std::size_t>(id) * (H >> 8);
    for (int g = 0; g < (H >> 8); ++g) {
      const float sc = __half2float(ws[g]);
      const float off = __half2float(wo[g]);
      for (int j = 0; j < 128; ++j) {
        const std::uint8_t b = wp[(g << 7) + j];
        const float v0 = (static_cast<float>(b & 0xFu) + off) * sc;
        const float v1 = (static_cast<float>(b >> 4) + off) * sc;
        tmp[(g << 8) + j * 2 + 0] = v0;
        tmp[(g << 8) + j * 2 + 1] = v1;
        ss += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
      }
    }
  } else if (host_emb.format == WeightFormat::NVFP4_16) {
    const auto* wp = static_cast<const std::uint8_t*>(host_emb.weight) + static_cast<std::size_t>(id) * (H >> 1);
    const auto* ws = static_cast<const std::uint8_t*>(host_emb.scale) + static_cast<std::size_t>(id) * (H >> 4);
    for (int g = 0; g < (H >> 4); ++g) {
      const float sc = fp8_e4m3fn_to_float(ws[g]) * host_emb.global_scale;
      for (int j = 0; j < 8; ++j) {
        const std::uint8_t b = wp[(g << 3) + j];
        const float v0 = nvfp4_e2m1_decode_scalar(b & 0xFu) * sc;
        const float v1 = nvfp4_e2m1_decode_scalar(b >> 4) * sc;
        tmp[(g << 4) + j * 2 + 0] = v0;
        tmp[(g << 4) + j * 2 + 1] = v1;
        ss += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
      }
    }
  } else {
    const auto* wb = static_cast<const __nv_bfloat16*>(host_emb.weight) + static_cast<std::size_t>(id) * H;
    for (int i = 0; i < H; ++i) {
      const float v = __bfloat162float(wb[i]);
      tmp[i] = v;
      ss += static_cast<double>(v) * v;
    }
  }

  const float inv_rms = apply_weightless_rmsnorm
                            ? static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(H) + rms_eps))
                            : 1.0f;
  for (int i = 0; i < H; ++i) {
    out_row_host[i] = __float2bfloat16(tmp[i] * inv_rms);
  }
}

void rmsnorm_weightless(const __nv_bfloat16* x, __nv_bfloat16* y, int T, int H, float eps,
                        cudaStream_t stream) {
  if (T <= 0) return;
  rmsnorm_kernel<0><<<T, 256, 0, stream>>>(x, nullptr, y, H, eps);
}

void rmsnorm_centered(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                      int T, int H, float eps, cudaStream_t stream) {
  if (T <= 0) return;
  rmsnorm_kernel<1><<<T, 256, 0, stream>>>(x, w, y, H, eps);
}

void rmsnorm_standard(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                      int T, int H, float eps, cudaStream_t stream) {
  if (T <= 0) return;
  rmsnorm_kernel<2><<<T, 256, 0, stream>>>(x, w, y, H, eps);
}

void post_norm_residual_add(__nv_bfloat16* resid, const __nv_bfloat16* delta,
                            const __nv_bfloat16* w, int T, int H, float post_eps,
                            cudaStream_t stream) {
  if (T <= 0) return;
  post_norm_residual_add_kernel<<<T, 256, 0, stream>>>(resid, delta, w, H, post_eps);
}

void residual_add(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  residual_add_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

void swiglu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  swiglu_mul_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
}

void sigmoid_gate_mul_inplace(__nv_bfloat16* attn_out, const __nv_bfloat16* gate,
                              std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  sigmoid_gate_mul_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(attn_out, gate, n);
}

void logit_scale_softcap_inplace(float* logits, std::size_t n, float output_mult,
                                 float softcap, cudaStream_t stream) {
  if (n == 0) return;
  logit_scale_softcap_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
      logits, n, output_mult, softcap);
}

void steering_add_inplace(__nv_bfloat16* h, const float* unit_vec, int T, int H,
                          float strength, bool rms_distributed, cudaStream_t stream) {
  if (T <= 0 || strength == 0.0f) return;
  steering_add_kernel<<<T, 256, 0, stream>>>(h, unit_vec, H, strength, rms_distributed);
}

namespace {

__global__ void ablate_resid_dirs_f32_kernel(
    float* __restrict__ h,
    const float* __restrict__ ablate_vecs,
    const float* __restrict__ ablate_betas,
    std::uint32_t layer_mask,
    int n_ablate, int H) {
  __shared__ float smem[256];
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  float* row = h + static_cast<std::size_t>(tok) * H;
  for (int k = 0; k < n_ablate; ++k) {
    if (((layer_mask >> k) & 1u) == 0u) continue;
    const float* u = ablate_vecs + static_cast<std::size_t>(k) * H;
    const float beta = ablate_betas[k];
    float local_dot = 0.0f;
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      local_dot += row[i] * u[i];
    }
    smem[tid] = local_dot;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float dot = smem[0];
    if (dot > 0.0f) {
      const float sub = beta * dot;
      for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
        row[i] -= sub * u[i];
      }
    }
    __syncthreads();
  }
}

__global__ void ablate_resid_dirs_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const float* __restrict__ ablate_vecs,
    const float* __restrict__ ablate_betas,
    std::uint32_t layer_mask,
    int n_ablate, int H) {
  __shared__ float smem[256];
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __nv_bfloat16* row = h + static_cast<std::size_t>(tok) * H;
  for (int k = 0; k < n_ablate; ++k) {
    if (((layer_mask >> k) & 1u) == 0u) continue;
    const float* u = ablate_vecs + static_cast<std::size_t>(k) * H;
    const float beta = ablate_betas[k];
    float local_dot = 0.0f;
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      local_dot += __bfloat162float(row[i]) * u[i];
    }
    smem[tid] = local_dot;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float dot = smem[0];
    if (dot > 0.0f) {
      const float sub = beta * dot;
      for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
        row[i] = __float2bfloat16_rn(__bfloat162float(row[i]) - sub * u[i]);
      }
    }
    __syncthreads();
  }
}

__global__ void patch_resid_rms_matched_f32_kernel(
    float* __restrict__ h,
    const float* __restrict__ unit_vec,
    int tok_slot, int H, float scale, float blend) {
  __shared__ float smem[256];
  const int tid = static_cast<int>(threadIdx.x);
  float* row = h + static_cast<std::size_t>(tok_slot) * H;
  float local_sq = 0.0f;
  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
    const float v = row[i];
    local_sq += v * v;
  }
  smem[tid] = local_sq;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  const float rms = sqrtf(smem[0] / static_cast<float>(H) + 1e-6f);
  const float gain = rms * scale;
  const float keep = 1.0f - blend;
  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
    row[i] = keep * row[i] + blend * (unit_vec[i] * gain);
  }
}

__global__ void patch_resid_rms_matched_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const float* __restrict__ unit_vec,
    int tok_slot, int H, float scale, float blend) {
  __shared__ float smem[256];
  const int tid = static_cast<int>(threadIdx.x);
  __nv_bfloat16* row = h + static_cast<std::size_t>(tok_slot) * H;
  float local_sq = 0.0f;
  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(row[i]);
    local_sq += v * v;
  }
  smem[tid] = local_sq;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  const float rms = sqrtf(smem[0] / static_cast<float>(H) + 1e-6f);
  const float gain = rms * scale;
  const float keep = 1.0f - blend;
  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(row[i]);
    row[i] = __float2bfloat16_rn(keep * v + blend * (unit_vec[i] * gain));
  }
}

__global__ void patch_resid_additive_f32_kernel(
    float* __restrict__ h,
    const float* __restrict__ delta_vec,
    int tok_slot, int H, float scale) {
  float* row = h + static_cast<std::size_t>(tok_slot) * H;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    row[i] += scale * delta_vec[i];
  }
}

__global__ void patch_resid_additive_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const float* __restrict__ delta_vec,
    int tok_slot, int H, float scale) {
  __nv_bfloat16* row = h + static_cast<std::size_t>(tok_slot) * H;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    row[i] = __float2bfloat16_rn(__bfloat162float(row[i]) + scale * delta_vec[i]);
  }
}

}  // namespace

void ablate_resid_dirs_f32(float* h, const float* ablate_vecs, const float* ablate_betas,
                           std::uint32_t layer_mask, int n_ablate, int T, int H,
                           cudaStream_t stream) {
  if (T <= 0 || n_ablate <= 0 || layer_mask == 0u) return;
  ablate_resid_dirs_f32_kernel<<<T, 256, 0, stream>>>(
      h, ablate_vecs, ablate_betas, layer_mask, n_ablate, H);
}

void ablate_resid_dirs_bf16(__nv_bfloat16* h, const float* ablate_vecs, const float* ablate_betas,
                            std::uint32_t layer_mask, int n_ablate, int T, int H,
                            cudaStream_t stream) {
  if (T <= 0 || n_ablate <= 0 || layer_mask == 0u) return;
  ablate_resid_dirs_bf16_kernel<<<T, 256, 0, stream>>>(
      h, ablate_vecs, ablate_betas, layer_mask, n_ablate, H);
}

void patch_resid_rms_matched_f32(float* h, const float* unit_vec, int tok_slot, int H,
                                 float scale, float blend, cudaStream_t stream) {
  if (H <= 0 || !unit_vec) return;
  patch_resid_rms_matched_f32_kernel<<<1, 256, 0, stream>>>(
      h, unit_vec, tok_slot, H, scale, blend);
}

void patch_resid_rms_matched_bf16(__nv_bfloat16* h, const float* unit_vec, int tok_slot, int H,
                                  float scale, float blend, cudaStream_t stream) {
  if (H <= 0 || !unit_vec) return;
  patch_resid_rms_matched_bf16_kernel<<<1, 256, 0, stream>>>(
      h, unit_vec, tok_slot, H, scale, blend);
}

void patch_resid_additive_f32(float* h, const float* delta_vec, int tok_slot, int H,
                              float scale, cudaStream_t stream) {
  if (H <= 0 || !delta_vec) return;
  patch_resid_additive_f32_kernel<<<1, 256, 0, stream>>>(h, delta_vec, tok_slot, H, scale);
}

void patch_resid_additive_bf16(__nv_bfloat16* h, const float* delta_vec, int tok_slot, int H,
                               float scale, cudaStream_t stream) {
  if (H <= 0 || !delta_vec) return;
  patch_resid_additive_bf16_kernel<<<1, 256, 0, stream>>>(h, delta_vec, tok_slot, H, scale);
}

}  // namespace mask::kernels
