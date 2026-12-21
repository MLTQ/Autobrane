#include "model/modality_bus.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "model/model_data.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {
namespace {

using Json = nlohmann::ordered_json;

constexpr double kPi = 3.14159265358979323846;

struct DeviceGuard {
  int prev = -1;
  explicit DeviceGuard(int target) {
    if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
    if (target >= 0 && target != prev) CUDA_CHECK(cudaSetDevice(target));
  }
  ~DeviceGuard() {
    if (prev >= 0) (void)cudaSetDevice(prev);
  }
};

#define CUBLAS_CHECK(expr)                                                                     \
  do {                                                                                         \
    cublasStatus_t st_ = (expr);                                                               \
    if (st_ != CUBLAS_STATUS_SUCCESS)                                                          \
      throw std::runtime_error(std::string("cuBLAS error ") + std::to_string(int(st_)) + " @ " \
                               + __FILE__ + ":" + std::to_string(__LINE__));                   \
  } while (0)

inline std::uint16_t float_to_bf16_bits(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

inline float bf16_bits_to_float(std::uint16_t b) {
  std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

inline float fp16_bits_to_float(std::uint16_t h) {
  const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1fu;
  std::uint32_t mant = h & 0x3ffu;
  std::uint32_t w = 0;
  if (exp == 0) {
    if (mant != 0) {
      exp = 127 - 14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      w = sign | (exp << 23) | (mant << 13);
    } else {
      w = sign;
    }
  } else if (exp == 31) {
    w = sign | 0x7f800000u | (mant << 13);
  } else {
    w = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

// Reads any F32/F16/BF16 safetensors tensor into host float vector.
std::vector<float> read_tensor_f32(const SafetensorsFile& sf, const std::string& name) {
  const SafetensorsTensor& t = sf.at(name);
  const std::size_t n = static_cast<std::size_t>(t.numel());
  std::vector<float> out(n);
  if (t.dtype == "F32") {
    sf.read(t, out.data());
  } else if (t.dtype == "F16") {
    std::vector<std::uint16_t> raw(n);
    sf.read(t, raw.data());
    for (std::size_t i = 0; i < n; ++i) out[i] = fp16_bits_to_float(raw[i]);
  } else if (t.dtype == "BF16") {
    std::vector<std::uint16_t> raw(n);
    sf.read(t, raw.data());
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_float(raw[i]);
  } else {
    throw std::runtime_error("unsupported safetensors dtype " + t.dtype + " for " + name);
  }
  return out;
}

std::vector<__half> to_half_vec(const std::vector<float>& src) {
  std::vector<__half> dst(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) dst[i] = __float2half(src[i]);
  return dst;
}

// --------------------------------------------------------------------------------------- Audio / WAV DSP

std::uint16_t rd_u16(const std::uint8_t* p) { return std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8); }
std::uint32_t rd_u32(const std::uint8_t* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

std::vector<float> resample_linear(std::span<const float> in, int src_sr, int dst_sr) {
  if (in.empty() || src_sr <= 0 || dst_sr <= 0) return {};
  if (src_sr == dst_sr) return std::vector<float>(in.begin(), in.end());
  const double ratio = double(src_sr) / double(dst_sr);
  const std::size_t out_n = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(double(in.size()) / ratio)));
  std::vector<float> out(out_n);
  for (std::size_t i = 0; i < out_n; ++i) {
    const double pos = double(i) * ratio;
    const std::size_t idx = static_cast<std::size_t>(pos);
    const double frac = pos - double(idx);
    const float a = in[std::min(idx, in.size() - 1)];
    const float b = in[std::min(idx + 1, in.size() - 1)];
    out[i] = static_cast<float>(a * (1.0 - frac) + b * frac);
  }
  return out;
}

// Exact OpenAI Whisper Slaney mel filterbank + reflect-padded STFT (n_fft=400, hop=160).
struct WhisperMelTables {
  int n_mels = 80;
  static constexpr int kNfft = 400;
  static constexpr int kHop = 160;
  static constexpr int kBins = kNfft / 2 + 1;  // 201
  static constexpr int kFrames = 3000;         // 30 seconds at 100 Hz

  std::vector<float> hann;     // [400]
  std::vector<float> cos_tab;  // [201 * 400]
  std::vector<float> sin_tab;  // [201 * 400]
  std::vector<float> filters;  // [n_mels * 201]

  explicit WhisperMelTables(int mels) : n_mels(mels) {
    hann.resize(kNfft);
    for (int n = 0; n < kNfft; ++n) hann[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / kNfft)));
    cos_tab.resize(kBins * kNfft);
    sin_tab.resize(kBins * kNfft);
    for (int k = 0; k < kBins; ++k) {
      for (int n = 0; n < kNfft; ++n) {
        const double ang = 2.0 * kPi * k * n / kNfft;
        cos_tab[k * kNfft + n] = static_cast<float>(std::cos(ang));
        sin_tab[k * kNfft + n] = static_cast<float>(-std::sin(ang));
      }
    }
    // Slaney mel scale (matches librosa.filters.mel(sr=16000, n_fft=400, n_mels=mels))
    auto hz_to_mel = [](double f) {
      constexpr double f_sp = 200.0 / 3.0;
      constexpr double min_log_hz = 1000.0;
      constexpr double min_log_mel = min_log_hz / f_sp;
      const double logstep = std::log(6.4) / 27.0;
      return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) / logstep : f / f_sp;
    };
    auto mel_to_hz = [](double m) {
      constexpr double f_sp = 200.0 / 3.0;
      constexpr double min_log_hz = 1000.0;
      constexpr double min_log_mel = min_log_hz / f_sp;
      const double logstep = std::log(6.4) / 27.0;
      return m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : f_sp * m;
    };
    const double mel_min = hz_to_mel(0.0);
    const double mel_max = hz_to_mel(8000.0);
    std::vector<double> f_pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
      const double m = mel_min + (mel_max - mel_min) * double(i) / double(n_mels + 1);
      f_pts[i] = mel_to_hz(m);
    }
    filters.assign(std::size_t(n_mels) * kBins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
      const double f_l = f_pts[m], f_c = f_pts[m + 1], f_r = f_pts[m + 2];
      const double enorm = 2.0 / std::max(1e-12, f_r - f_l);
      for (int k = 0; k < kBins; ++k) {
        const double f = double(k) * 16000.0 / double(kNfft);
        double w = 0.0;
        if (f >= f_l && f <= f_c) w = (f - f_l) / std::max(1e-12, f_c - f_l);
        else if (f > f_c && f <= f_r) w = (f_r - f) / std::max(1e-12, f_r - f_c);
        filters[std::size_t(m) * kBins + k] = static_cast<float>(w * enorm);
      }
    }
  }

  // Returns [3000, n_mels] row-major (time-major) log-mel spectrogram matching OpenAI Whisper.
  std::vector<float> compute(std::span<const float> pcm16k) const {
    constexpr int kMaxSamples = kFrames * kHop;  // 480,000 (30s)
    const int n_pcm = std::min<int>(int(pcm16k.size()), kMaxSamples);
    // Only compute STFT on frames that overlap non-zero PCM; remaining frames are exact silent floor.
    const int active_frames = std::min(kFrames, std::max(1, (n_pcm + kNfft / 2) / kHop + 2));
    std::vector<float> mel_raw(std::size_t(kFrames) * n_mels, -10.0f);
    std::vector<float> frame(kNfft);
    std::vector<float> power(kBins);
    float max_val = -10.0f;

    auto sample_at = [&](int idx) -> float {
      // Reflect pad at left edge (idx < 0), zero pad past n_pcm (matches 30s zero-padded Whisper input).
      if (idx < 0) idx = -idx;
      if (idx >= n_pcm) return 0.0f;
      return pcm16k[static_cast<std::size_t>(idx)];
    };

    for (int t = 0; t < active_frames; ++t) {
      const int center = t * kHop;
      for (int n = 0; n < kNfft; ++n) frame[n] = sample_at(center - kNfft / 2 + n) * hann[n];
      for (int k = 0; k < kBins; ++k) {
        const float* ct = cos_tab.data() + k * kNfft;
        const float* st = sin_tab.data() + k * kNfft;
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < kNfft; ++n) {
          re += frame[n] * ct[n];
          im += frame[n] * st[n];
        }
        power[k] = re * re + im * im;
      }
      float* dst = mel_raw.data() + std::size_t(t) * n_mels;
      for (int m = 0; m < n_mels; ++m) {
        const float* flt = filters.data() + std::size_t(m) * kBins;
        float sum = 0.0f;
        for (int k = 0; k < kBins; ++k) sum += flt[k] * power[k];
        const float lg = std::log10(std::max(sum, 1e-10f));
        dst[m] = lg;
        if (lg > max_val) max_val = lg;
      }
    }
    const float floor_val = max_val - 8.0f;
    for (float& v : mel_raw) {
      if (v < floor_val) v = floor_val;
      v = (v + 4.0f) * 0.25f;
    }
    return mel_raw;
  }
};

// --------------------------------------------------------------------------------------- Whisper CUDA Kernels

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void im2col_1d_kernel(const __half* __restrict__ in, int T_in, int C_in, int stride,
                                 __half* __restrict__ out, int T_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T_out * C_in * 3;
  if (idx >= total) return;
  const int k = idx % 3;
  const int rem = idx / 3;
  const int c = rem % C_in;
  const int t_out = rem / C_in;
  const int t_in = t_out * stride + k - 1;
  out[idx] = (t_in >= 0 && t_in < T_in) ? in[std::size_t(t_in) * C_in + c] : __float2half(0.0f);
}

__device__ __forceinline__ float exact_gelu(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__global__ void bias_gelu_kernel(__half* __restrict__ x, const float* __restrict__ bias, int T, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * D) {
    const int c = idx % D;
    x[idx] = __float2half(exact_gelu(__half2float(x[idx]) + bias[c]));
  }
}

__global__ void add_pos_kernel(__half* __restrict__ x, const float* __restrict__ pos, int T, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * D) x[idx] = __float2half(__half2float(x[idx]) + pos[idx]);
}

__global__ void add_bias_kernel(__half* __restrict__ x, const float* __restrict__ bias, int T, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * D) x[idx] = __float2half(__half2float(x[idx]) + bias[idx % D]);
}

__global__ void add_bias_residual_kernel(__half* __restrict__ res, const __half* __restrict__ delta,
                                         const float* __restrict__ bias, int T, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * D) res[idx] = __float2half(__half2float(res[idx]) + __half2float(delta[idx]) + bias[idx % D]);
}

__global__ void layernorm_f16_kernel(const __half* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ b, __half* __restrict__ out, int D) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __half* xr = x + std::size_t(row) * D;
  __half* yr = out + std::size_t(row) * D;

  float sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) sum += __half2float(xr[i]);
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  __shared__ float smem[32];
  if ((tid & 31) == 0) smem[tid >> 5] = sum;
  __syncthreads();
  float mean = 0.0f;
  if (tid < 32) {
    const int nw = blockDim.x >> 5;
    float v = tid < nw ? smem[tid] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) smem[0] = v / float(D);
  }
  __syncthreads();
  mean = smem[0];

  float var_sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) {
    const float d = __half2float(xr[i]) - mean;
    var_sum += d * d;
  }
  for (int o = 16; o > 0; o >>= 1) var_sum += __shfl_down_sync(0xffffffffu, var_sum, o);
  if ((tid & 31) == 0) smem[tid >> 5] = var_sum;
  __syncthreads();
  if (tid < 32) {
    const int nw = blockDim.x >> 5;
    float v = tid < nw ? smem[tid] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) smem[0] = rsqrtf(v / float(D) + 1e-5f);
  }
  __syncthreads();
  const float rstd = smem[0];
  for (int i = tid; i < D; i += blockDim.x) {
    const float val = (__half2float(xr[i]) - mean) * rstd * w[i] + b[i];
    yr[i] = __float2half(val);
  }
}

__global__ void layernorm_f16_to_f32_kernel(const __half* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, float* __restrict__ out, int D) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __half* xr = x + std::size_t(row) * D;
  float* yr = out + std::size_t(row) * D;

  float sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) sum += __half2float(xr[i]);
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  __shared__ float smem[32];
  if ((tid & 31) == 0) smem[tid >> 5] = sum;
  __syncthreads();
  if (tid < 32) {
    const int nw = blockDim.x >> 5;
    float v = tid < nw ? smem[tid] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) smem[0] = v / float(D);
  }
  __syncthreads();
  const float mean = smem[0];

  float var_sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) {
    const float d = __half2float(xr[i]) - mean;
    var_sum += d * d;
  }
  for (int o = 16; o > 0; o >>= 1) var_sum += __shfl_down_sync(0xffffffffu, var_sum, o);
  if ((tid & 31) == 0) smem[tid >> 5] = var_sum;
  __syncthreads();
  if (tid < 32) {
    const int nw = blockDim.x >> 5;
    float v = tid < nw ? smem[tid] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) smem[0] = rsqrtf(v / float(D) + 1e-5f);
  }
  __syncthreads();
  const float rstd = smem[0];
  for (int i = tid; i < D; i += blockDim.x) {
    yr[i] = (__half2float(xr[i]) - mean) * rstd * w[i] + b[i];
  }
}

// Memory-free tiled online-softmax bidirectional multi-head attention for Whisper (head_dim == 64).
// Grid: ((T + 3) / 4, n_heads), Block: 128 (4 warps, 1 query row per warp).
__global__ void whisper_mha_hd64_kernel(const __half* __restrict__ Q, const __half* __restrict__ K,
                                        const __half* __restrict__ V, __half* __restrict__ O, int T, int D) {
  constexpr int HD = 64;
  constexpr int TK = 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.y;
  const int q_idx = blockIdx.x * 4 + warp;
  const int h_off = h * HD;

  float q0 = 0.0f, q1 = 0.0f;
  if (q_idx < T) {
    const __half* qp = Q + std::size_t(q_idx) * D + h_off;
    q0 = __half2float(qp[lane]) * 0.125f;
    q1 = __half2float(qp[lane + 32]) * 0.125f;
  }

  __shared__ __half sK[TK][HD];
  __shared__ __half sV[TK][HD];

  float m = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;

  for (int k0 = 0; k0 < T; k0 += TK) {
    // Cooperative load of TK x 64 K and V tiles (128 threads load 2048 elements = 16 elems/thread)
    for (int idx = threadIdx.x; idx < TK * HD; idx += 128) {
      const int tk = idx / HD;
      const int d = idx % HD;
      const int kg = k0 + tk;
      if (kg < T) {
        sK[tk][d] = K[std::size_t(kg) * D + h_off + d];
        sV[tk][d] = V[std::size_t(kg) * D + h_off + d];
      } else {
        sK[tk][d] = __float2half(0.0f);
        sV[tk][d] = __float2half(0.0f);
      }
    }
    __syncthreads();

    if (q_idx < T) {
      const int k_end = min(TK, T - k0);
      for (int tk = 0; tk < k_end; ++tk) {
        float dot = q0 * __half2float(sK[tk][lane]) + q1 * __half2float(sK[tk][lane + 32]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float m_new = fmaxf(m, dot);
        const float alpha = __expf(m - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        o0 = o0 * alpha + p * __half2float(sV[tk][lane]);
        o1 = o1 * alpha + p * __half2float(sV[tk][lane + 32]);
        m = m_new;
      }
    }
    __syncthreads();
  }

  if (q_idx < T) {
    const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    __half* op = O + std::size_t(q_idx) * D + h_off;
    op[lane] = __float2half(o0 * inv_l);
    op[lane + 32] = __float2half(o1 * inv_l);
  }
}

void gemm_f16_tn(cublasHandle_t handle, const __half* A, const __half* B, __half* C, int M, int N, int K) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, K, A, CUDA_R_16F, K,
                            &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// --------------------------------------------------------------------------------------- Cholesky Ridge Solver

// In-place double-precision Cholesky factorization L L^T = A (lower triangle of n x n row-major).
bool cholesky_factor(std::vector<double>& a, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = a[std::size_t(i) * n + j];
      for (int k = 0; k < j; ++k) sum -= a[std::size_t(i) * n + k] * a[std::size_t(j) * n + k];
      if (i == j) {
        if (sum <= 1e-14) return false;
        a[std::size_t(i) * n + j] = std::sqrt(sum);
      } else {
        a[std::size_t(i) * n + j] = sum / a[std::size_t(j) * n + j];
      }
    }
  }
  return true;
}

// Solves (L L^T) X = B where L is lower-triangular [n, n] and B is [n, m] row-major (overwritten with X).
void cholesky_solve_rhs(const std::vector<double>& L, int n, std::vector<double>& B, int m) {
  // Forward substitution L Y = B
  for (int i = 0; i < n; ++i) {
    const double diag = L[std::size_t(i) * n + i];
    double* bi = B.data() + std::size_t(i) * m;
    for (int k = 0; k < i; ++k) {
      const double lik = L[std::size_t(i) * n + k];
      const double* bk = B.data() + std::size_t(k) * m;
      for (int j = 0; j < m; ++j) bi[j] -= lik * bk[j];
    }
    const double inv = 1.0 / diag;
    for (int j = 0; j < m; ++j) bi[j] *= inv;
  }
  // Back substitution L^T X = Y
  for (int i = n - 1; i >= 0; --i) {
    const double diag = L[std::size_t(i) * n + i];
    double* bi = B.data() + std::size_t(i) * m;
    for (int k = i + 1; k < n; ++k) {
      const double lki = L[std::size_t(k) * n + i];
      const double* bk = B.data() + std::size_t(k) * m;
      for (int j = 0; j < m; ++j) bi[j] -= lki * bk[j];
    }
    const double inv = 1.0 / diag;
    for (int j = 0; j < m; ++j) bi[j] *= inv;
  }
}

struct SafetensorsOutEntry {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  const void* data = nullptr;
  std::size_t bytes = 0;
};

void write_safetensors_file(const std::filesystem::path& path, const std::map<std::string, std::string>& metadata,
                            const std::vector<SafetensorsOutEntry>& entries) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  Json hdr = Json::object();
  if (!metadata.empty()) {
    Json meta = Json::object();
    for (const auto& [k, v] : metadata) meta[k] = v;
    hdr["__metadata__"] = std::move(meta);
  }
  std::uint64_t off = 0;
  for (const auto& e : entries) {
    Json t = Json::object();
    t["dtype"] = e.dtype;
    t["shape"] = e.shape;
    t["data_offsets"] = Json::array({off, off + std::uint64_t(e.bytes)});
    hdr[e.name] = std::move(t);
    off += std::uint64_t(e.bytes);
  }
  std::string hdr_str = hdr.dump();
  while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write safetensors file: " + path.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& e : entries) {
    if (e.bytes > 0) out.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.bytes));
  }
  if (!out) throw std::runtime_error("failed while writing safetensors file: " + path.string());
}

}  // namespace

// --------------------------------------------------------------------------------------- Audio / WAV API

std::vector<float> decode_wav_16k(std::span<const std::uint8_t> bytes, std::string& err) {
  if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    err = "not a RIFF/WAVE file";
    return {};
  }
  std::uint16_t audio_fmt = 0, channels = 0, bits = 0;
  std::uint32_t sample_rate = 0;
  const std::uint8_t* pcm_ptr = nullptr;
  std::uint32_t pcm_bytes = 0;

  std::size_t off = 12;
  while (off + 8 <= bytes.size()) {
    const std::uint8_t* ch = bytes.data() + off;
    const std::uint32_t sz = rd_u32(ch + 4);
    off += 8;
    if (off + sz > bytes.size()) break;
    if (std::memcmp(ch, "fmt ", 4) == 0 && sz >= 16) {
      audio_fmt = rd_u16(bytes.data() + off + 0);
      channels = rd_u16(bytes.data() + off + 2);
      sample_rate = rd_u32(bytes.data() + off + 4);
      bits = rd_u16(bytes.data() + off + 14);
      if (audio_fmt == 0xFFFE && sz >= 40) audio_fmt = rd_u16(bytes.data() + off + 24);
    } else if (std::memcmp(ch, "data", 4) == 0) {
      pcm_ptr = bytes.data() + off;
      pcm_bytes = sz;
    }
    off += sz + (sz & 1u);
  }
  if (!pcm_ptr || channels == 0 || sample_rate == 0) {
    err = "WAV missing fmt or data chunk";
    return {};
  }
  const int bytes_per_sample = bits / 8;
  if (bytes_per_sample <= 0) {
    err = "invalid WAV bit depth";
    return {};
  }
  const std::size_t frame_bytes = std::size_t(channels) * bytes_per_sample;
  const std::size_t n_frames = pcm_bytes / frame_bytes;
  if (n_frames == 0) {
    err = "WAV has zero audio frames";
    return {};
  }
  std::vector<float> mono(n_frames, 0.0f);
  for (std::size_t i = 0; i < n_frames; ++i) {
    double acc = 0.0;
    for (int c = 0; c < int(channels); ++c) {
      const std::uint8_t* p = pcm_ptr + i * frame_bytes + std::size_t(c) * bytes_per_sample;
      double v = 0.0;
      if (audio_fmt == 3 && bits == 32) {
        float f;
        std::memcpy(&f, p, 4);
        v = f;
      } else if (audio_fmt == 1 && bits == 16) {
        std::int16_t s = static_cast<std::int16_t>(rd_u16(p));
        v = double(s) / 32768.0;
      } else if (audio_fmt == 1 && bits == 8) {
        v = (double(p[0]) - 128.0) / 128.0;
      } else if (audio_fmt == 1 && bits == 24) {
        std::int32_t s = (std::int32_t(p[0]) | (std::int32_t(p[1]) << 8) | (std::int32_t(p[2]) << 16));
        if (s & 0x800000) s |= ~0xffffff;
        v = double(s) / 8388608.0;
      } else if (audio_fmt == 1 && bits == 32) {
        std::int32_t s = static_cast<std::int32_t>(rd_u32(p));
        v = double(s) / 2147483648.0;
      } else {
        err = "unsupported WAV encoding (fmt=" + std::to_string(audio_fmt) + ", bits=" + std::to_string(bits) + ")";
        return {};
      }
      acc += v;
    }
    mono[i] = static_cast<float>(std::clamp(acc / double(channels), -1.0, 1.0));
  }
  return resample_linear(mono, int(sample_rate), 16000);
}

std::vector<float> decode_audio_16k(std::span<const std::uint8_t> bytes, std::string_view format_hint,
                                    std::string& err) {
  (void)format_hint;
  std::string wav_err;
  auto wav = decode_wav_16k(bytes, wav_err);
  if (!wav.empty()) return wav;
  // Fallback: write temp file and decode via native ffmpeg CLI (MP3/FLAC/OGG/M4A/WEBM).
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_in = "/tmp/squidling_bus_in_" + std::to_string(stamp) + ".bin";
  const std::filesystem::path tmp_out = "/tmp/squidling_bus_out_" + std::to_string(stamp) + ".wav";
  {
    std::ofstream f(tmp_in, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  const std::string cmd = "ffmpeg -y -hide_banner -loglevel error -i \"" + tmp_in.string() +
                          "\" -ac 1 -ar 16000 -f wav \"" + tmp_out.string() + "\"";
  const int rc = std::system(cmd.c_str());
  std::error_code ec;
  std::filesystem::remove(tmp_in, ec);
  if (rc != 0) {
    std::filesystem::remove(tmp_out, ec);
    err = "audio decode failed (" + wav_err + "; ffmpeg exit " + std::to_string(rc) + ")";
    return {};
  }
  std::ifstream in(tmp_out, std::ios::binary);
  std::vector<std::uint8_t> out_bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::filesystem::remove(tmp_out, ec);
  return decode_wav_16k(out_bytes, err);
}

std::vector<std::uint8_t> encode_wav_16k(std::span<const float> pcm16k) {
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(pcm16k.size() * 2);
  const std::uint32_t riff_size = 36 + data_bytes;
  std::vector<std::uint8_t> buf(44 + data_bytes);
  auto wr32 = [&](std::size_t off, std::uint32_t v) {
    buf[off] = v & 0xffu;
    buf[off + 1] = (v >> 8) & 0xffu;
    buf[off + 2] = (v >> 16) & 0xffu;
    buf[off + 3] = (v >> 24) & 0xffu;
  };
  auto wr16 = [&](std::size_t off, std::uint16_t v) {
    buf[off] = v & 0xffu;
    buf[off + 1] = (v >> 8) & 0xffu;
  };
  std::memcpy(buf.data(), "RIFF", 4);
  wr32(4, riff_size);
  std::memcpy(buf.data() + 8, "WAVEfmt ", 8);
  wr32(16, 16);
  wr16(20, 1);
  wr16(22, 1);
  wr32(24, 16000);
  wr32(28, 32000);
  wr16(32, 2);
  wr16(34, 16);
  std::memcpy(buf.data() + 36, "data", 4);
  wr32(40, data_bytes);
  for (std::size_t i = 0; i < pcm16k.size(); ++i) {
    const float clamped = std::clamp(pcm16k[i], -1.0f, 1.0f);
    const std::int16_t s = static_cast<std::int16_t>(std::lrint(clamped * 32767.0f));
    wr16(44 + i * 2, static_cast<std::uint16_t>(s));
  }
  return buf;
}

// --------------------------------------------------------------------------------------- Procedural Acoustic Corpus

namespace {

void apply_reverb(std::vector<float>& x, float decay) {
  const int delays[] = {370, 610, 997, 1481, 2111, 3109};
  std::vector<float> y = x;
  for (int d : delays) {
    float g = decay;
    for (std::size_t i = std::size_t(d); i < x.size(); ++i) y[i] += g * y[i - std::size_t(d)] * 0.28f;
  }
  float pk = 1e-6f;
  for (float v : y) pk = std::max(pk, std::abs(v));
  if (pk > 0.95f) {
    const float s = 0.92f / pk;
    for (float& v : y) v *= s;
  }
  x = std::move(y);
}

std::vector<float> make_bursts(int count, float freq_hz, bool reverb, std::mt19937& rng) {
  constexpr int sr = 16000;
  constexpr int N = sr * 3;  // 3 seconds
  std::vector<float> x(N, 0.0f);
  std::uniform_real_distribution<float> jitter(-0.04f, 0.04f);
  const float span = 2.2f;
  const float step = span / float(std::max(count, 1));
  for (int b = 0; b < count; ++b) {
    const int t0 = std::clamp(int((0.3f + (b + 0.5f) * step + jitter(rng)) * sr), 0, N - 2400);
    const int dur = int(0.14f * sr);
    for (int i = 0; i < dur && t0 + i < N; ++i) {
      const float env = std::sin(float(kPi) * float(i) / float(dur));
      const float ph = float(2.0 * kPi * freq_hz * i / sr);
      x[std::size_t(t0 + i)] += 0.65f * env * (std::sin(ph) + 0.35f * std::sin(2.0f * ph));
    }
  }
  if (reverb) apply_reverb(x, 0.72f);
  return x;
}

std::vector<float> make_sweep(float f0, float f1, bool reverb) {
  constexpr int sr = 16000;
  constexpr int N = sr * 3;
  std::vector<float> x(N, 0.0f);
  double phase = 0.0;
  for (int i = 0; i < N; ++i) {
    const double u = double(i) / double(N);
    const double f = f0 * std::pow(f1 / f0, u);
    phase += 2.0 * kPi * f / sr;
    const float env = std::min(1.0f, float(i) / 800.0f) * std::min(1.0f, float(N - i) / 800.0f);
    x[std::size_t(i)] = 0.6f * env * static_cast<float>(std::sin(phase));
  }
  if (reverb) apply_reverb(x, 0.65f);
  return x;
}

std::vector<float> make_siren(float base_hz, float rate_hz, bool reverb) {
  constexpr int sr = 16000;
  constexpr int N = sr * 3;
  std::vector<float> x(N, 0.0f);
  double phase = 0.0;
  for (int i = 0; i < N; ++i) {
    const double t = double(i) / sr;
    const double f = base_hz + base_hz * 0.45 * std::sin(2.0 * kPi * rate_hz * t);
    phase += 2.0 * kPi * f / sr;
    x[std::size_t(i)] = 0.55f * static_cast<float>(std::sin(phase) + 0.25 * std::sin(3.0 * phase));
  }
  if (reverb) apply_reverb(x, 0.6f);
  return x;
}

std::vector<float> make_rain(float brightness, std::mt19937& rng) {
  constexpr int sr = 16000;
  constexpr int N = sr * 3;
  std::vector<float> x(N, 0.0f);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  float lp = 0.0f;
  for (int i = 0; i < N; ++i) {
    const float w = nd(rng) * 0.25f;
    lp = lp * (1.0f - brightness) + w * brightness;
    x[std::size_t(i)] = lp;
  }
  return x;
}

std::vector<float> make_dual_event(float f_first, float f_second) {
  constexpr int sr = 16000;
  constexpr int N = sr * 4;  // 2s + 2s
  std::vector<float> x(N, 0.0f);
  for (int seg = 0; seg < 2; ++seg) {
    const float f = seg == 0 ? f_first : f_second;
    const int base = seg * (sr * 2) + int(0.25f * sr);
    const int dur = int(1.4f * sr);
    for (int i = 0; i < dur && base + i < N; ++i) {
      const float env = std::min(1.0f, float(i) / 800.0f) * std::min(1.0f, float(dur - i) / 800.0f);
      const float ph = float(2.0 * kPi * f * i / sr);
      x[std::size_t(base + i)] = 0.6f * env * (std::sin(ph) + 0.2f * std::sin(2.0f * ph));
    }
  }
  return x;
}

}  // namespace

std::vector<AcousticCalibrationItem> synthesize_acoustic_corpus(int seed) {
  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  std::vector<AcousticCalibrationItem> items;
  items.reserve(140);

  // 1. Burst counts (1..5) x pitch (low/mid/high) x room (dry/reverberant) = 60 clips
  const std::pair<const char*, float> pitches[] = {{"low-pitched", 220.0f}, {"mid-pitched", 520.0f}, {"high-pitched", 1180.0f}};
  const char* num_words[] = {"one", "two", "three", "four", "five"};
  for (int c = 1; c <= 5; ++c) {
    for (const auto& [pname, fbase] : pitches) {
      for (int rev = 0; rev < 2; ++rev) {
        for (int rep = 0; rep < 2; ++rep) {
          const float f = fbase * (rep == 0 ? 0.94f : 1.07f);
          std::string desc = std::string(num_words[c - 1]) + " distinct " + pname + " " +
                             (c == 1 ? "beep burst" : "beep bursts") +
                             (rev ? " recorded indoors in a reverberant echoey room." : " recorded dry outdoors with no echo.");
          items.push_back({std::move(desc), make_bursts(c, f, rev != 0, rng)});
        }
      }
    }
  }
  // 2. Rising & falling pitch sweeps (20 clips)
  for (int i = 0; i < 10; ++i) {
    const float f_lo = 180.0f + i * 25.0f;
    const float f_hi = 1100.0f + i * 90.0f;
    const bool rev = (i % 2 == 1);
    items.push_back({std::string("A smooth rising pitch sweep climbing from low to high frequency") +
                         (rev ? " in an echoey indoor hall." : " cleanly without reverb."),
                     make_sweep(f_lo, f_hi, rev)});
    items.push_back({std::string("A descending pitch sweep falling from high to low frequency") +
                         (rev ? " in a reverberant indoor room." : " cleanly without echo."),
                     make_sweep(f_hi, f_lo, rev)});
  }
  // 3. Sirens & alarms (16 clips)
  for (int i = 0; i < 8; ++i) {
    const float base = 520.0f + i * 65.0f;
    const float rate = 1.4f + i * 0.35f;
    items.push_back({"A loud oscillating emergency siren alarm wailing up and down.", make_siren(base, rate, i % 2 == 1)});
    items.push_back({"A steady rain shower and soft rushing white noise texture outdoors.", make_rain(0.15f + 0.08f * i, rng)});
  }
  // 4. Dual-event temporal ordering (24 clips)
  for (int i = 0; i < 12; ++i) {
    const float lo = 180.0f + i * 18.0f;
    const float hi = 1050.0f + i * 70.0f;
    items.push_back({"First a deep low-pitched bass tone, followed second by a bright high-pitched whistle tone.",
                     make_dual_event(lo, hi)});
    items.push_back({"First a bright high-pitched whistle tone, followed second by a deep low-pitched bass tone.",
                     make_dual_event(hi, lo)});
  }
  return items;
}

std::vector<float> synthesize_test_clip(std::string_view preset) {
  std::mt19937 rng(1337);
  if (preset == "bursts_3") return make_bursts(3, 540.0f, false, rng);
  if (preset == "bursts_5_reverb") return make_bursts(5, 620.0f, true, rng);
  if (preset == "reverb_bell") return make_bursts(2, 880.0f, true, rng);
  if (preset == "pitch_high") return make_sweep(900.0f, 1800.0f, false);
  if (preset == "pitch_low") return make_sweep(420.0f, 140.0f, false);
  if (preset == "order_low_high") return make_dual_event(210.0f, 1280.0f);
  if (preset == "order_high_low") return make_dual_event(1280.0f, 210.0f);
  if (preset == "alarm_siren") return make_siren(720.0f, 2.2f, true);
  if (preset == "rain_noise") return make_rain(0.35f, rng);
  return make_bursts(3, 520.0f, false, rng);
}

std::string discover_default_whisper_path() {
  std::vector<std::filesystem::path> roots;
  if (const char* home = std::getenv("HOME")) {
    roots.push_back(std::filesystem::path(home) / ".cache" / "huggingface" / "hub");
  }
  roots.push_back(std::filesystem::current_path() / "models");

  const char* preferred[] = {"models--openai--whisper-small.en", "models--openai--whisper-small",
                             "models--openai--whisper-base.en",  "models--openai--whisper-base",
                             "models--openai--whisper-tiny.en",  "models--openai--whisper-tiny",
                             "models--openai--whisper-medium.en", "models--openai--whisper-large-v3-turbo"};
  std::error_code ec;
  for (const auto& root : roots) {
    if (!std::filesystem::exists(root, ec)) continue;
    for (const char* name : preferred) {
      const auto snaps = root / name / "snapshots";
      if (!std::filesystem::exists(snaps, ec)) continue;
      for (const auto& ent : std::filesystem::directory_iterator(snaps, ec)) {
        const auto cand = ent.path() / "model.safetensors";
        if (std::filesystem::exists(cand, ec) && std::filesystem::file_size(cand, ec) > 1000000) {
          return cand.string();
        }
      }
    }
    // Also check any direct models/whisper*/model.safetensors
    for (const auto& ent : std::filesystem::directory_iterator(root, ec)) {
      const std::string fn = ent.path().filename().string();
      if (fn.find("whisper") != std::string::npos) {
        const auto cand = ent.path() / "model.safetensors";
        if (std::filesystem::exists(cand, ec) && std::filesystem::file_size(cand, ec) > 1000000) {
          return cand.string();
        }
      }
    }
  }
  return {};
}

// --------------------------------------------------------------------------------------- WhisperEncoder

struct WhisperLayerWeights {
  const float *ln1_w = nullptr, *ln1_b = nullptr;
  const __half *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
  const float *bq = nullptr, *bv = nullptr, *bo = nullptr;
  const float *ln2_w = nullptr, *ln2_b = nullptr;
  const __half *wfc1 = nullptr, *wfc2 = nullptr;
  const float *bfc1 = nullptr, *bfc2 = nullptr;
};

struct WhisperEncoder::Impl {
  std::string path;
  int device = 0;
  int n_mels = 80;
  int d_model = 768;
  int ffn_dim = 3072;
  int n_layers = 12;
  int n_heads = 12;
  int max_pos = 1500;

  std::unique_ptr<WhisperMelTables> mel;
  cublasHandle_t cublas = nullptr;
  cudaStream_t stream = nullptr;
  std::vector<DeviceBuffer> storage;

  const __half *conv1_w = nullptr, *conv2_w = nullptr;
  const float *conv1_b = nullptr, *conv2_b = nullptr;
  const float* pos_emb = nullptr;
  const float *ln_post_w = nullptr, *ln_post_b = nullptr;
  std::vector<WhisperLayerWeights> layers;

  // Scratch buffers (allocated once for max_pos = 1500)
  DeviceBuffer mel_f32, mel_f16, col1, h1, col2, x, norm_buf, q, k, v, attn_out, proj_out, ffn, out_f32;
  std::mutex mu;

  ~Impl() {
    DeviceGuard dg(device);
    if (stream) cudaStreamSynchronize(stream);
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
  }
};

WhisperEncoder::WhisperEncoder(const std::filesystem::path& safetensors_path, int preferred_device)
    : impl_(std::make_unique<Impl>()) {
  impl_->path = safetensors_path.string();
  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  int cur_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  if (preferred_device >= 0 && preferred_device < dev_count) {
    impl_->device = preferred_device;
  } else if (dev_count > 1) {
    // Prefer whichever GPU has the most free VRAM (usually secondary sidecar GPU when primary GPU holds Inkling).
    std::size_t best_free = 0;
    int best_dev = cur_dev;
    for (int d = 0; d < dev_count; ++d) {
      DeviceGuard probe(d);
      std::size_t f = 0, t = 0;
      if (cudaMemGetInfo(&f, &t) == cudaSuccess && f > best_free) {
        best_free = f;
        best_dev = d;
      }
    }
    impl_->device = best_dev;
  } else {
    impl_->device = cur_dev;
  }

  DeviceGuard dg(impl_->device);
  CUDA_CHECK(cudaStreamCreate(&impl_->stream));
  CUBLAS_CHECK(cublasCreate(&impl_->cublas));
  CUBLAS_CHECK(cublasSetStream(impl_->cublas, impl_->stream));

  SafetensorsFile sf(safetensors_path);
  const auto& c1 = sf.at("model.encoder.conv1.weight");
  if (c1.shape.size() != 3 || c1.shape[2] != 3) {
    throw std::runtime_error("unexpected whisper conv1 shape in " + impl_->path);
  }
  impl_->d_model = int(c1.shape[0]);
  impl_->n_mels = int(c1.shape[1]);
  impl_->n_heads = impl_->d_model / 64;
  if (impl_->d_model % 64 != 0) throw std::runtime_error("whisper d_model must be multiple of 64");

  const auto& pos = sf.at("model.encoder.embed_positions.weight");
  impl_->max_pos = int(pos.shape[0]);

  const auto& fc1_0 = sf.at("model.encoder.layers.0.fc1.weight");
  impl_->ffn_dim = int(fc1_0.shape[0]);

  int nl = 0;
  while (sf.contains("model.encoder.layers." + std::to_string(nl) + ".fc1.weight")) ++nl;
  if (nl == 0) throw std::runtime_error("no whisper encoder layers found in " + impl_->path);
  impl_->n_layers = nl;
  impl_->mel = std::make_unique<WhisperMelTables>(impl_->n_mels);

  auto upload_f32 = [&](const std::string& name) -> const float* {
    auto v = read_tensor_f32(sf, name);
    impl_->storage.emplace_back(v.size() * sizeof(float));
    impl_->storage.back().copy_from_host(v.data(), v.size() * sizeof(float));
    return static_cast<const float*>(impl_->storage.back().p);
  };
  auto upload_f16 = [&](const std::string& name) -> const __half* {
    auto v = to_half_vec(read_tensor_f32(sf, name));
    impl_->storage.emplace_back(v.size() * sizeof(__half));
    impl_->storage.back().copy_from_host(v.data(), v.size() * sizeof(__half));
    return static_cast<const __half*>(impl_->storage.back().p);
  };

  impl_->conv1_w = upload_f16("model.encoder.conv1.weight");
  impl_->conv1_b = upload_f32("model.encoder.conv1.bias");
  impl_->conv2_w = upload_f16("model.encoder.conv2.weight");
  impl_->conv2_b = upload_f32("model.encoder.conv2.bias");
  impl_->pos_emb = upload_f32("model.encoder.embed_positions.weight");
  impl_->ln_post_w = upload_f32("model.encoder.layer_norm.weight");
  impl_->ln_post_b = upload_f32("model.encoder.layer_norm.bias");

  impl_->layers.resize(static_cast<std::size_t>(impl_->n_layers));
  for (int i = 0; i < impl_->n_layers; ++i) {
    const std::string p = "model.encoder.layers." + std::to_string(i) + ".";
    auto& l = impl_->layers[static_cast<std::size_t>(i)];
    l.ln1_w = upload_f32(p + "self_attn_layer_norm.weight");
    l.ln1_b = upload_f32(p + "self_attn_layer_norm.bias");
    l.wq = upload_f16(p + "self_attn.q_proj.weight");
    l.bq = upload_f32(p + "self_attn.q_proj.bias");
    l.wk = upload_f16(p + "self_attn.k_proj.weight");
    l.wv = upload_f16(p + "self_attn.v_proj.weight");
    l.bv = upload_f32(p + "self_attn.v_proj.bias");
    l.wo = upload_f16(p + "self_attn.out_proj.weight");
    l.bo = upload_f32(p + "self_attn.out_proj.bias");
    l.ln2_w = upload_f32(p + "final_layer_norm.weight");
    l.ln2_b = upload_f32(p + "final_layer_norm.bias");
    l.wfc1 = upload_f16(p + "fc1.weight");
    l.bfc1 = upload_f32(p + "fc1.bias");
    l.wfc2 = upload_f16(p + "fc2.weight");
    l.bfc2 = upload_f32(p + "fc2.bias");
  }

  const std::size_t T_mel = std::size_t(impl_->max_pos) * 2;
  const std::size_t T = std::size_t(impl_->max_pos);
  const std::size_t D = std::size_t(impl_->d_model);
  const std::size_t F = std::size_t(impl_->ffn_dim);
  impl_->mel_f32 = DeviceBuffer(T_mel * impl_->n_mels * sizeof(float));
  impl_->mel_f16 = DeviceBuffer(T_mel * impl_->n_mels * sizeof(__half));
  impl_->col1 = DeviceBuffer(T_mel * impl_->n_mels * 3 * sizeof(__half));
  impl_->h1 = DeviceBuffer(T_mel * D * sizeof(__half));
  impl_->col2 = DeviceBuffer(T * D * 3 * sizeof(__half));
  impl_->x = DeviceBuffer(T * D * sizeof(__half));
  impl_->norm_buf = DeviceBuffer(T * D * sizeof(__half));
  impl_->q = DeviceBuffer(T * D * sizeof(__half));
  impl_->k = DeviceBuffer(T * D * sizeof(__half));
  impl_->v = DeviceBuffer(T * D * sizeof(__half));
  impl_->attn_out = DeviceBuffer(T * D * sizeof(__half));
  impl_->proj_out = DeviceBuffer(T * D * sizeof(__half));
  impl_->ffn = DeviceBuffer(T * F * sizeof(__half));
  impl_->out_f32 = DeviceBuffer(T * D * sizeof(float));
}

WhisperEncoder::~WhisperEncoder() = default;

int WhisperEncoder::d_model() const { return impl_->d_model; }
int WhisperEncoder::n_mels() const { return impl_->n_mels; }
int WhisperEncoder::n_layers() const { return impl_->n_layers; }
int WhisperEncoder::device() const { return impl_->device; }
const std::string& WhisperEncoder::path() const { return impl_->path; }

std::vector<float> WhisperEncoder::encode_slots(std::span<const float> pcm16k, int slots) {
  if (slots < 1) throw std::invalid_argument("WhisperEncoder::encode_slots: slots must be >= 1");
  std::lock_guard<std::mutex> lk(impl_->mu);
  DeviceGuard dg(impl_->device);

  const int T_mel = impl_->max_pos * 2;
  const int T = impl_->max_pos;
  const int D = impl_->d_model;
  const int F = impl_->ffn_dim;
  const cudaStream_t s = impl_->stream;

  const std::vector<float> mel_host = impl_->mel->compute(pcm16k);
  CUDA_CHECK(cudaMemcpyAsync(impl_->mel_f32.p, mel_host.data(), mel_host.size() * sizeof(float),
                             cudaMemcpyHostToDevice, s));

  auto* mel_f32 = static_cast<float*>(impl_->mel_f32.p);
  auto* mel_f16 = static_cast<__half*>(impl_->mel_f16.p);
  auto* col1 = static_cast<__half*>(impl_->col1.p);
  auto* h1 = static_cast<__half*>(impl_->h1.p);
  auto* col2 = static_cast<__half*>(impl_->col2.p);
  auto* x = static_cast<__half*>(impl_->x.p);
  auto* norm_buf = static_cast<__half*>(impl_->norm_buf.p);
  auto* q = static_cast<__half*>(impl_->q.p);
  auto* k = static_cast<__half*>(impl_->k.p);
  auto* v = static_cast<__half*>(impl_->v.p);
  auto* attn_out = static_cast<__half*>(impl_->attn_out.p);
  auto* proj_out = static_cast<__half*>(impl_->proj_out.p);
  auto* ffn = static_cast<__half*>(impl_->ffn.p);
  auto* out_f32 = static_cast<float*>(impl_->out_f32.p);

  const int n_mel_elems = T_mel * impl_->n_mels;
  f32_to_f16_kernel<<<(n_mel_elems + 255) / 256, 256, 0, s>>>(mel_f32, mel_f16, n_mel_elems);

  // conv1: [T_mel, n_mels] -> [T_mel, D]
  const int col1_n = T_mel * impl_->n_mels * 3;
  im2col_1d_kernel<<<(col1_n + 255) / 256, 256, 0, s>>>(mel_f16, T_mel, impl_->n_mels, 1, col1, T_mel);
  gemm_f16_tn(impl_->cublas, col1, impl_->conv1_w, h1, T_mel, D, impl_->n_mels * 3);
  bias_gelu_kernel<<<(T_mel * D + 255) / 256, 256, 0, s>>>(h1, impl_->conv1_b, T_mel, D);

  // conv2: [T_mel, D] -> [T, D] (stride 2)
  const int col2_n = T * D * 3;
  im2col_1d_kernel<<<(col2_n + 255) / 256, 256, 0, s>>>(h1, T_mel, D, 2, col2, T);
  gemm_f16_tn(impl_->cublas, col2, impl_->conv2_w, x, T, D, D * 3);
  bias_gelu_kernel<<<(T * D + 255) / 256, 256, 0, s>>>(x, impl_->conv2_b, T, D);
  add_pos_kernel<<<(T * D + 255) / 256, 256, 0, s>>>(x, impl_->pos_emb, T, D);

  const dim3 mha_grid((T + 3) / 4, impl_->n_heads);
  for (int i = 0; i < impl_->n_layers; ++i) {
    const auto& l = impl_->layers[static_cast<std::size_t>(i)];
    layernorm_f16_kernel<<<T, 256, 0, s>>>(x, l.ln1_w, l.ln1_b, norm_buf, D);
    gemm_f16_tn(impl_->cublas, norm_buf, l.wq, q, T, D, D);
    add_bias_kernel<<<(T * D + 255) / 256, 256, 0, s>>>(q, l.bq, T, D);
    gemm_f16_tn(impl_->cublas, norm_buf, l.wk, k, T, D, D);
    gemm_f16_tn(impl_->cublas, norm_buf, l.wv, v, T, D, D);
    add_bias_kernel<<<(T * D + 255) / 256, 256, 0, s>>>(v, l.bv, T, D);

    whisper_mha_hd64_kernel<<<mha_grid, 128, 0, s>>>(q, k, v, attn_out, T, D);

    gemm_f16_tn(impl_->cublas, attn_out, l.wo, proj_out, T, D, D);
    add_bias_residual_kernel<<<(T * D + 255) / 256, 256, 0, s>>>(x, proj_out, l.bo, T, D);

    layernorm_f16_kernel<<<T, 256, 0, s>>>(x, l.ln2_w, l.ln2_b, norm_buf, D);
    gemm_f16_tn(impl_->cublas, norm_buf, l.wfc1, ffn, T, F, D);
    bias_gelu_kernel<<<(T * F + 255) / 256, 256, 0, s>>>(ffn, l.bfc1, T, F);
    gemm_f16_tn(impl_->cublas, ffn, l.wfc2, proj_out, T, D, F);
    add_bias_residual_kernel<<<(T * D + 255) / 256, 256, 0, s>>>(x, proj_out, l.bfc2, T, D);
  }

  layernorm_f16_to_f32_kernel<<<T, 256, 0, s>>>(x, impl_->ln_post_w, impl_->ln_post_b, out_f32, D);
  CUDA_CHECK(cudaGetLastError());

  // Active audio frame span at 50 Hz (hop 160 * conv2 stride 2 = 320 samples/frame).
  const int active_frames = std::clamp(int((pcm16k.size() + 319) / 320), std::max(1, slots), T);
  std::vector<float> active_host(std::size_t(active_frames) * D);
  CUDA_CHECK(cudaMemcpyAsync(active_host.data(), out_f32, active_host.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));

  // Adaptive K-segment temporal mean pooling over [0, active_frames) -> [slots, D].
  std::vector<float> pooled(std::size_t(slots) * D, 0.0f);
  for (int k_slot = 0; k_slot < slots; ++k_slot) {
    const int f0 = (k_slot * active_frames) / slots;
    const int f1 = std::max(f0 + 1, ((k_slot + 1) * active_frames) / slots);
    const float inv = 1.0f / float(f1 - f0);
    float* dst = pooled.data() + std::size_t(k_slot) * D;
    for (int f = f0; f < f1; ++f) {
      const float* src = active_host.data() + std::size_t(f) * D;
      for (int d = 0; d < D; ++d) dst[d] += src[d];
    }
    for (int d = 0; d < D; ++d) dst[d] *= inv;
  }
  return pooled;
}

// --------------------------------------------------------------------------------------- Ridge Adapter

std::vector<std::uint16_t> RidgeAdapter::project_bf16(std::span<const float> x_rows, int n_rows, bool placebo,
                                                      float* out_rms) const {
  const int d_in = info.d_in;
  const int d_out = info.d_out;
  if (n_rows < 1 || d_in <= 0 || d_out != HIDDEN) throw std::invalid_argument("RidgeAdapter: invalid dimensions");
  if (int(x_rows.size()) < n_rows * d_in) throw std::invalid_argument("RidgeAdapter: input buffer too small");

  std::vector<std::uint16_t> out(std::size_t(n_rows) * d_out);
  std::vector<float> xn(static_cast<std::size_t>(d_in));
  std::vector<float> y(static_cast<std::size_t>(d_out));
  double rms_acc = 0.0;

  for (int r = 0; r < n_rows; ++r) {
    const float* xr = x_rows.data() + std::size_t(r) * d_in;
    for (int i = 0; i < d_in; ++i) xn[i] = (xr[i] - x_mean[i]) / x_std[i];
    const int sb_idx = !slot_bias.empty() ? (r % std::max(1, info.slots)) : -1;
    for (int o = 0; o < d_out; ++o) {
      const float* wr = weight.data() + std::size_t(o) * d_in;
      double acc = double(bias[o]);
      if (sb_idx >= 0) acc += double(slot_bias[std::size_t(sb_idx) * d_out + o]);
      for (int i = 0; i < d_in; ++i) acc += double(wr[i]) * double(xn[i]);
      y[o] = static_cast<float>(acc);
    }
    if (placebo) {
      // Deterministic norm-matched channel-shuffled placebo control.
      std::mt19937 rng(0x5A17C0DEu ^ std::uint32_t(r * 2654435761u));
      std::shuffle(y.begin(), y.end(), rng);
    }
    double sq = 0.0;
    for (int o = 0; o < d_out; ++o) {
      sq += double(y[o]) * double(y[o]);
      out[std::size_t(r) * d_out + o] = float_to_bf16_bits(y[o]);
    }
    rms_acc += std::sqrt(sq / double(d_out));
  }
  if (out_rms) *out_rms = static_cast<float>(rms_acc / double(n_rows));
  return out;
}

RidgeAdapter load_ridge_adapter(const std::filesystem::path& path) {
  SafetensorsFile sf(path);
  RidgeAdapter a;
  a.info.adapter_path = path.string();
  a.info.loaded = true;
  const auto& meta = sf.metadata();
  auto meta_str = [&](const char* k, const char* def) -> std::string {
    auto it = meta.find(k);
    return it != meta.end() ? it->second : std::string(def);
  };
  auto meta_int = [&](const char* k, int def) -> int {
    auto it = meta.find(k);
    if (it == meta.end()) return def;
    try {
      return std::stoi(it->second);
    } catch (...) {
      return def;
    }
  };
  auto meta_flt = [&](const char* k, float def) -> float {
    auto it = meta.find(k);
    if (it == meta.end()) return def;
    try {
      return std::stof(it->second);
    } catch (...) {
      return def;
    }
  };

  a.info.encoder_kind = meta_str("encoder_kind", "whisper");
  a.info.encoder_path = meta_str("encoder_path", "");
  a.info.label = meta_str("label", path.stem().string().c_str());
  a.info.layer = meta_int("layer", 5);
  a.info.point = meta_str("point", "post") == "pre" ? PatchPoint::PreLayer : PatchPoint::PostLayer;
  a.info.slots = std::max(1, meta_int("slots", 4));
  a.info.ridge_alpha = meta_flt("ridge_alpha", 10.0f);
  a.info.n_train = meta_int("n_train", 0);
  a.info.val_cos = meta_flt("val_cos", 0.0f);
  a.info.val_r2 = meta_flt("val_r2", 0.0f);
  a.target_rms = meta_flt("target_rms", 0.0f);

  const auto& wt = sf.at("ridge.weight");
  if (wt.shape.size() != 2 || wt.shape[0] != HIDDEN) {
    throw std::runtime_error("ridge.weight must have shape [2304, d_in]");
  }
  a.info.d_out = int(wt.shape[0]);
  a.info.d_in = int(wt.shape[1]);
  a.weight = read_tensor_f32(sf, "ridge.weight");
  a.bias = read_tensor_f32(sf, "ridge.bias");
  a.x_mean = read_tensor_f32(sf, "ridge.x_mean");
  a.x_std = read_tensor_f32(sf, "ridge.x_std");
  if (sf.contains("ridge.slot_bias")) a.slot_bias = read_tensor_f32(sf, "ridge.slot_bias");
  return a;
}

RidgeFitOutput fit_and_save_ridge_adapter(std::span<const float> X_all, std::span<const float> Y_all, int n_clips,
                                          int slots, int d_in, int layer, PatchPoint point, float fixed_alpha,
                                          const std::string& label, const std::string& encoder_path,
                                          const std::filesystem::path& out_path) {
  const auto t0 = std::chrono::steady_clock::now();
  constexpr int D_OUT = HIDDEN;
  if (n_clips < 4 || slots < 1 || d_in < 1) throw std::invalid_argument("Ridge fit requires >= 4 clips");
  const int N = n_clips * slots;
  if (int(X_all.size()) < N * d_in || int(Y_all.size()) < N * D_OUT) {
    throw std::invalid_argument("Ridge fit: X/Y buffer size mismatch");
  }

  // Deterministic clip-level 85/15 train/val split (never leaks slots from same clip).
  std::vector<int> perm(static_cast<std::size_t>(n_clips));
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937 rng(20261202u);
  std::shuffle(perm.begin(), perm.end(), rng);
  const int n_val_clips = std::max(1, std::min(n_clips / 5, std::max(1, int(std::llround(n_clips * 0.15)))));
  const int n_tr_clips = n_clips - n_val_clips;

  auto collect_rows = [&](int c_begin, int c_end) {
    std::vector<int> rows;
    rows.reserve(std::size_t(c_end - c_begin) * slots);
    for (int ci = c_begin; ci < c_end; ++ci) {
      const int c = perm[static_cast<std::size_t>(ci)];
      for (int s = 0; s < slots; ++s) rows.push_back(c * slots + s);
    }
    return rows;
  };
  const std::vector<int> tr_rows = collect_rows(0, n_tr_clips);
  const std::vector<int> va_rows = collect_rows(n_tr_clips, n_clips);

  auto compute_stats = [&](const std::vector<int>& rows, std::vector<float>& xm, std::vector<float>& xs,
                           std::vector<float>& ym) {
    xm.assign(d_in, 0.0f);
    xs.assign(d_in, 0.0f);
    ym.assign(D_OUT, 0.0f);
    const double inv = 1.0 / double(rows.size());
    for (int r : rows) {
      const float* xr = X_all.data() + std::size_t(r) * d_in;
      const float* yr = Y_all.data() + std::size_t(r) * D_OUT;
      for (int i = 0; i < d_in; ++i) xm[i] += static_cast<float>(xr[i] * inv);
      for (int o = 0; o < D_OUT; ++o) ym[o] += static_cast<float>(yr[o] * inv);
    }
    for (int r : rows) {
      const float* xr = X_all.data() + std::size_t(r) * d_in;
      for (int i = 0; i < d_in; ++i) {
        const double d = double(xr[i]) - double(xm[i]);
        xs[i] += static_cast<float>(d * d * inv);
      }
    }
    for (int i = 0; i < d_in; ++i) xs[i] = std::max(1e-4f, std::sqrt(xs[i]));
  };

  auto build_gram_rhs = [&](const std::vector<int>& rows, const std::vector<float>& xm, const std::vector<float>& xs,
                            const std::vector<float>& ym, std::vector<double>& G, std::vector<double>& RHS) {
    G.assign(std::size_t(d_in) * d_in, 0.0);
    RHS.assign(std::size_t(d_in) * D_OUT, 0.0);
    std::vector<double> xn(d_in);
    for (int r : rows) {
      const float* xr = X_all.data() + std::size_t(r) * d_in;
      const float* yr = Y_all.data() + std::size_t(r) * D_OUT;
      for (int i = 0; i < d_in; ++i) xn[i] = (double(xr[i]) - double(xm[i])) / double(xs[i]);
      for (int i = 0; i < d_in; ++i) {
        const double xi = xn[i];
        double* gi = G.data() + std::size_t(i) * d_in;
        for (int j = 0; j <= i; ++j) gi[j] += xi * xn[j];
        double* ri = RHS.data() + std::size_t(i) * D_OUT;
        for (int o = 0; o < D_OUT; ++o) ri[o] += xi * (double(yr[o]) - double(ym[o]));
      }
    }
    for (int i = 0; i < d_in; ++i) {
      for (int j = i + 1; j < d_in; ++j) G[std::size_t(i) * d_in + j] = G[std::size_t(j) * d_in + i];
    }
  };

  auto solve_for_alpha = [&](const std::vector<double>& G, const std::vector<double>& RHS, double alpha,
                             std::vector<float>& W_out_in) -> bool {
    std::vector<double> L = G;
    for (int i = 0; i < d_in; ++i) L[std::size_t(i) * d_in + i] += alpha;
    if (!cholesky_factor(L, d_in)) return false;
    std::vector<double> B = RHS;  // [d_in, D_OUT]
    cholesky_solve_rhs(L, d_in, B, D_OUT);
    W_out_in.resize(std::size_t(D_OUT) * d_in);
    for (int o = 0; o < D_OUT; ++o) {
      for (int i = 0; i < d_in; ++i) {
        W_out_in[std::size_t(o) * d_in + i] = static_cast<float>(B[std::size_t(i) * D_OUT + o]);
      }
    }
    return true;
  };

  std::vector<float> xm_tr, xs_tr, ym_tr;
  compute_stats(tr_rows, xm_tr, xs_tr, ym_tr);
  std::vector<double> G_tr, RHS_tr;
  build_gram_rhs(tr_rows, xm_tr, xs_tr, ym_tr, G_tr, RHS_tr);

  std::vector<double> alphas;
  if (fixed_alpha > 0.0f) {
    alphas = {double(fixed_alpha)};
  } else {
    alphas = {0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0};
  }

  double best_alpha = alphas.front();
  double best_cos = -2.0;
  double best_r2 = -1e9;
  std::vector<float> W_try;
  std::vector<double> xn(d_in);

  for (double alpha : alphas) {
    if (!solve_for_alpha(G_tr, RHS_tr, alpha, W_try)) continue;
    double cos_sum = 0.0, sse = 0.0, sst = 0.0;
    for (int r : va_rows) {
      const float* xr = X_all.data() + std::size_t(r) * d_in;
      const float* yr = Y_all.data() + std::size_t(r) * D_OUT;
      for (int i = 0; i < d_in; ++i) xn[i] = (double(xr[i]) - double(xm_tr[i])) / double(xs_tr[i]);
      double dot = 0.0, np = 0.0, ny = 0.0;
      for (int o = 0; o < D_OUT; ++o) {
        const float* wr = W_try.data() + std::size_t(o) * d_in;
        double pred = double(ym_tr[o]);
        for (int i = 0; i < d_in; ++i) pred += double(wr[i]) * xn[i];
        const double yt = double(yr[o]);
        dot += pred * yt;
        np += pred * pred;
        ny += yt * yt;
        const double err = yt - pred;
        const double dev = yt - double(ym_tr[o]);
        sse += err * err;
        sst += dev * dev;
      }
      cos_sum += dot / std::max(1e-12, std::sqrt(np * ny));
    }
    const double mean_cos = cos_sum / double(va_rows.size());
    const double r2 = 1.0 - sse / std::max(1e-12, sst);
    if (mean_cos > best_cos) {
      best_cos = mean_cos;
      best_r2 = r2;
      best_alpha = alpha;
    }
  }

  // Refit final closed-form Ridge on ALL clips using the selected best_alpha.
  std::vector<int> all_rows(static_cast<std::size_t>(N));
  std::iota(all_rows.begin(), all_rows.end(), 0);
  std::vector<float> xm_all, xs_all, ym_all;
  compute_stats(all_rows, xm_all, xs_all, ym_all);
  std::vector<double> G_all, RHS_all;
  build_gram_rhs(all_rows, xm_all, xs_all, ym_all, G_all, RHS_all);
  std::vector<float> W_final;
  if (!solve_for_alpha(G_all, RHS_all, best_alpha, W_final)) {
    throw std::runtime_error("Ridge Cholesky solve failed (singular Gram matrix)");
  }

  double target_rms_acc = 0.0;
  for (int r = 0; r < N; ++r) {
    const float* yr = Y_all.data() + std::size_t(r) * D_OUT;
    double sq = 0.0;
    for (int o = 0; o < D_OUT; ++o) sq += double(yr[o]) * double(yr[o]);
    target_rms_acc += std::sqrt(sq / double(D_OUT));
  }
  const float target_rms = static_cast<float>(target_rms_acc / double(N));

  std::map<std::string, std::string> meta;
  meta["encoder_kind"] = "whisper";
  meta["encoder_path"] = encoder_path;
  meta["label"] = label;
  meta["layer"] = std::to_string(layer);
  meta["point"] = (point == PatchPoint::PreLayer) ? "pre" : "post";
  meta["slots"] = std::to_string(slots);
  meta["d_in"] = std::to_string(d_in);
  meta["d_out"] = std::to_string(D_OUT);
  meta["ridge_alpha"] = std::to_string(best_alpha);
  meta["n_train"] = std::to_string(n_clips);
  meta["val_cos"] = std::to_string(best_cos);
  meta["val_r2"] = std::to_string(best_r2);
  meta["target_rms"] = std::to_string(target_rms);

  std::vector<SafetensorsOutEntry> entries = {
      {"ridge.weight", "F32", {D_OUT, d_in}, W_final.data(), W_final.size() * sizeof(float)},
      {"ridge.bias", "F32", {D_OUT}, ym_all.data(), ym_all.size() * sizeof(float)},
      {"ridge.x_mean", "F32", {d_in}, xm_all.data(), xm_all.size() * sizeof(float)},
      {"ridge.x_std", "F32", {d_in}, xs_all.data(), xs_all.size() * sizeof(float)},
  };
  write_safetensors_file(out_path, meta, entries);

  // Sidecar JSON for instant discovery in the Qt desktop loader
  std::filesystem::path json_path = out_path;
  json_path.replace_extension(".json");
  Json sidecar = {
      {"label", label},
      {"adapter_path", out_path.string()},
      {"encoder_kind", "whisper"},
      {"encoder_path", encoder_path},
      {"layer", layer},
      {"point", point == PatchPoint::PreLayer ? "pre" : "post"},
      {"slots", slots},
      {"d_in", d_in},
      {"d_out", D_OUT},
      {"ridge_alpha", best_alpha},
      {"n_train", n_tr_clips},
      {"n_val", n_val_clips},
      {"n_clips", n_clips},
      {"val_cos", best_cos},
      {"val_r2", best_r2},
      {"target_rms", target_rms},
  };
  {
    std::ofstream jf(json_path, std::ios::trunc);
    if (jf) jf << sidecar.dump(2) << "\n";
  }

  RidgeFitOutput out;
  out.adapter.info.loaded = true;
  out.adapter.info.adapter_path = out_path.string();
  out.adapter.info.encoder_kind = "whisper";
  out.adapter.info.encoder_path = encoder_path;
  out.adapter.info.label = label;
  out.adapter.info.layer = layer;
  out.adapter.info.point = point;
  out.adapter.info.slots = slots;
  out.adapter.info.d_in = d_in;
  out.adapter.info.d_out = D_OUT;
  out.adapter.info.ridge_alpha = static_cast<float>(best_alpha);
  out.adapter.info.n_train = n_clips;
  out.adapter.info.val_cos = static_cast<float>(best_cos);
  out.adapter.info.val_r2 = static_cast<float>(best_r2);
  out.adapter.weight = std::move(W_final);
  out.adapter.bias = std::move(ym_all);
  out.adapter.x_mean = std::move(xm_all);
  out.adapter.x_std = std::move(xs_all);
  out.adapter.target_rms = target_rms;
  out.n_train = n_tr_clips;
  out.n_val = n_val_clips;
  out.alpha = static_cast<float>(best_alpha);
  out.val_cos = static_cast<float>(best_cos);
  out.val_r2 = static_cast<float>(best_r2);
  out.solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

}  // namespace ingine::model
