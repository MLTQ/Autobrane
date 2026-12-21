#include "kernels/resid/wide_residual.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace lechaton::kernels {

namespace {

__device__ __forceinline__ float sigmoidf_exact(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float2 bf162_to_f32x2(std::uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

__global__ void wide_resid_init_f32_kernel(
    const float* __restrict__ embed, float* __restrict__ streams,
    int T, int H, int num_streams) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  if (idx >= total) return;
  const int tok = static_cast<int>(idx / static_cast<std::size_t>(H));
  const int col = static_cast<int>(idx % static_cast<std::size_t>(H));
  const float v = embed[idx];
  float* dst = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  for (int s = 0; s < num_streams; ++s) {
    dst[static_cast<std::size_t>(s) * static_cast<std::size_t>(H) + col] = v;
  }
}

__global__ void __launch_bounds__(256) wide_resid_init_v4_3s_kernel(
    const float* __restrict__ embed, float* __restrict__ streams, int T, int H4) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H4);
  if (idx >= total) return;
  const int tok = static_cast<int>(idx / static_cast<std::size_t>(H4));
  const int col = static_cast<int>(idx - static_cast<std::size_t>(tok) * static_cast<std::size_t>(H4));
  const float4 v = reinterpret_cast<const float4*>(embed)[idx];
  float4* dst = reinterpret_cast<float4*>(streams) + static_cast<std::size_t>(tok) * (3ULL * static_cast<std::size_t>(H4));
  dst[col] = v;
  dst[static_cast<std::size_t>(H4) + col] = v;
  dst[2ULL * static_cast<std::size_t>(H4) + col] = v;
}

// Fused float4-vectorized 3-stream Wide Residual step (write + 0/1/2 reads + RMSNorm in ONE pass!).
// K4 = ceil((H / 4) / 256): K4 = 3 for H = 3072 (Nano), K4 = 6 for H = 5632 (Flash).
template <int K4, int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(256) wide_resid_step_v4_3s_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_weight0,
    float* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_weight1,
    float* __restrict__ out1,
    int H, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int H4 = H >> 2;

  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
  float r0 = 1.0f, r1 = 1.0f, r2 = 1.0f;
  if constexpr (DO_WRITE) {
    w0 = 2.0f * sigmoidf_exact(__bfloat162float(write_logit[0]));
    w1 = 2.0f * sigmoidf_exact(__bfloat162float(write_logit[1]));
    w2 = 2.0f * sigmoidf_exact(__bfloat162float(write_logit[2]));
    r0 = 1.0f - max_forget * sigmoidf_exact(-__bfloat162float(retention_logit[0]));
    r1 = 1.0f - max_forget * sigmoidf_exact(-__bfloat162float(retention_logit[1]));
    r2 = 1.0f - max_forget * sigmoidf_exact(-__bfloat162float(retention_logit[2]));
  }

  float f0a = 0.0f, f0b = 0.0f, f0c = 0.0f;
  float f1a = 0.0f, f1b = 0.0f, f1c = 0.0f;
  uint2 wreg0[NREADS >= 1 ? K4 : 1];
  uint2 wreg1[NREADS >= 2 ? K4 : 1];
  if constexpr (NREADS >= 1) {
    f0a = sigmoidf_exact(__bfloat162float(read_logit0[0]));
    f0b = sigmoidf_exact(__bfloat162float(read_logit0[1]));
    f0c = sigmoidf_exact(__bfloat162float(read_logit0[2]));
    const uint2* p0 = reinterpret_cast<const uint2*>(norm_weight0);
#pragma unroll
    for (int k = 0; k < K4; ++k) {
      const int i = tid + k * 256;
      wreg0[k] = (i < H4) ? p0[i] : make_uint2(0u, 0u);
    }
  }
  if constexpr (NREADS >= 2) {
    f1a = sigmoidf_exact(__bfloat162float(read_logit1[0]));
    f1b = sigmoidf_exact(__bfloat162float(read_logit1[1]));
    f1c = sigmoidf_exact(__bfloat162float(read_logit1[2]));
    const uint2* p1 = reinterpret_cast<const uint2*>(norm_weight1);
#pragma unroll
    for (int k = 0; k < K4; ++k) {
      const int i = tid + k * 256;
      wreg1[k] = (i < H4) ? p1[i] : make_uint2(0u, 0u);
    }
  }

  float4* st0 = reinterpret_cast<float4*>(streams + static_cast<std::size_t>(t) * 3ULL * static_cast<std::size_t>(H));
  float4* st1 = st0 + H4;
  float4* st2 = st1 + H4;
  const float4* u4 = DO_WRITE ? (reinterpret_cast<const float4*>(update) + static_cast<std::size_t>(t) * H4) : nullptr;
  const float4* e4 = (DO_WRITE && extra_update != nullptr)
                         ? (reinterpret_cast<const float4*>(extra_update) + static_cast<std::size_t>(t) * H4)
                         : nullptr;

  float4 xr0[NREADS >= 1 ? K4 : 1];
  float4 xr1[NREADS >= 2 ? K4 : 1];
  float ssq0 = 0.0f, ssq1 = 0.0f;

#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int i = tid + k * 256;
    if (i < H4) {
      float4 a = st0[i];
      float4 b = st1[i];
      float4 c = st2[i];
      if constexpr (DO_WRITE) {
        float4 u = u4[i];
        if (e4 != nullptr) {
          const float4 e = e4[i];
          u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
        }
        a.x = fmaf(u.x, w0, a.x * r0); a.y = fmaf(u.y, w0, a.y * r0);
        a.z = fmaf(u.z, w0, a.z * r0); a.w = fmaf(u.w, w0, a.w * r0);
        b.x = fmaf(u.x, w1, b.x * r1); b.y = fmaf(u.y, w1, b.y * r1);
        b.z = fmaf(u.z, w1, b.z * r1); b.w = fmaf(u.w, w1, b.w * r1);
        c.x = fmaf(u.x, w2, c.x * r2); c.y = fmaf(u.y, w2, c.y * r2);
        c.z = fmaf(u.z, w2, c.z * r2); c.w = fmaf(u.w, w2, c.w * r2);
        st0[i] = a; st1[i] = b; st2[i] = c;
      }
      if constexpr (NREADS >= 1) {
        float4 m;
        m.x = fmaf(a.x, f0a, fmaf(b.x, f0b, c.x * f0c));
        m.y = fmaf(a.y, f0a, fmaf(b.y, f0b, c.y * f0c));
        m.z = fmaf(a.z, f0a, fmaf(b.z, f0b, c.z * f0c));
        m.w = fmaf(a.w, f0a, fmaf(b.w, f0b, c.w * f0c));
        xr0[k] = m;
        ssq0 = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ssq0))));
      }
      if constexpr (NREADS >= 2) {
        float4 m;
        m.x = fmaf(a.x, f1a, fmaf(b.x, f1b, c.x * f1c));
        m.y = fmaf(a.y, f1a, fmaf(b.y, f1b, c.y * f1c));
        m.z = fmaf(a.z, f1a, fmaf(b.z, f1b, c.z * f1c));
        m.w = fmaf(a.w, f1a, fmaf(b.w, f1b, c.w * f1c));
        xr1[k] = m;
        ssq1 = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ssq1))));
      }
    }
  }

  if constexpr (NREADS == 0) return;

  __shared__ float sm0[8], sm1[8];
  const int lane = tid & 31;
  const int wid = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
    if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
  }
  if (lane == 0) {
    sm0[wid] = ssq0;
    if constexpr (NREADS >= 2) sm1[wid] = ssq1;
  }
  __syncthreads();
  if (wid == 0) {
    float v0 = (lane < 8) ? sm0[lane] : 0.0f;
    float v1 = (NREADS >= 2 && lane < 8) ? sm1[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v0 += __shfl_xor_sync(0xffffffffu, v0, off);
      if constexpr (NREADS >= 2) v1 += __shfl_xor_sync(0xffffffffu, v1, off);
    }
    if (lane == 0) {
      sm0[0] = rsqrtf(v0 / static_cast<float>(H) + eps);
      if constexpr (NREADS >= 2) sm1[0] = rsqrtf(v1 / static_cast<float>(H) + eps);
    }
  }
  __syncthreads();

  if constexpr (NREADS >= 1) {
    const float inv0 = sm0[0];
    float4* o4 = reinterpret_cast<float4*>(out0 + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
#pragma unroll
    for (int k = 0; k < K4; ++k) {
      const int i = tid + k * 256;
      if (i < H4) {
        const float2 w01 = bf162_to_f32x2(wreg0[k].x);
        const float2 w23 = bf162_to_f32x2(wreg0[k].y);
        const float4 m = xr0[k];
        o4[i] = make_float4(m.x * inv0 * w01.x, m.y * inv0 * w01.y, m.z * inv0 * w23.x, m.w * inv0 * w23.y);
      }
    }
  }
  if constexpr (NREADS >= 2) {
    const float inv1 = sm1[0];
    float4* o4 = reinterpret_cast<float4*>(out1 + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
#pragma unroll
    for (int k = 0; k < K4; ++k) {
      const int i = tid + k * 256;
      if (i < H4) {
        const float2 w01 = bf162_to_f32x2(wreg1[k].x);
        const float2 w23 = bf162_to_f32x2(wreg1[k].y);
        const float4 m = xr1[k];
        o4[i] = make_float4(m.x * inv1 * w01.x, m.y * inv1 * w01.y, m.z * inv1 * w23.x, m.w * inv1 * w23.y);
      }
    }
  }
}

// Generic scalar fallbacks for arbitrary num_streams != 3 or H > 6144
__global__ void wide_resid_read_rmsnorm_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ out,
    int H, int num_streams, float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  float rf[8];
  for (int s = 0; s < num_streams; ++s) rf[s] = sigmoidf_exact(__bfloat162float(read_logit[s]));

  const float* sr = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  float* dst = out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);

  float ss = 0.0f;
  for (int col = tid; col < H; col += stride) {
    float mix = 0.0f;
    for (int s = 0; s < num_streams; ++s) mix = fmaf(rf[s], sr[static_cast<std::size_t>(s) * H + col], mix);
    dst[col] = mix;
    ss = fmaf(mix, mix, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  __shared__ float sm[32];
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (stride >> 5)) ? sm[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int col = tid; col < H; col += stride) {
    dst[col] = dst[col] * inv * __bfloat162float(norm_weight[col]);
  }
}

__global__ void wide_resid_dual_read_rmsnorm_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_weight1,
    float* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ norm_weight2,
    float* __restrict__ out2,
    int H, int num_streams, float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  float rf1[8], rf2[8];
  for (int s = 0; s < num_streams; ++s) {
    rf1[s] = sigmoidf_exact(__bfloat162float(read_logit1[s]));
    rf2[s] = sigmoidf_exact(__bfloat162float(read_logit2[s]));
  }
  const float* sr = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  float* dst1 = out1 + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);
  float* dst2 = out2 + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);

  float ss1 = 0.0f, ss2 = 0.0f;
  for (int col = tid; col < H; col += stride) {
    float mix1 = 0.0f, mix2 = 0.0f;
    for (int s = 0; s < num_streams; ++s) {
      const float x = sr[static_cast<std::size_t>(s) * H + col];
      mix1 = fmaf(rf1[s], x, mix1);
      mix2 = fmaf(rf2[s], x, mix2);
    }
    dst1[col] = mix1;
    dst2[col] = mix2;
    ss1 = fmaf(mix1, mix1, ss1);
    ss2 = fmaf(mix2, mix2, ss2);
  }
  for (int off = 16; off > 0; off >>= 1) {
    ss1 += __shfl_down_sync(0xffffffffu, ss1, off);
    ss2 += __shfl_down_sync(0xffffffffu, ss2, off);
  }
  __shared__ float sm1[32], sm2[32];
  if ((tid & 31) == 0) { sm1[tid >> 5] = ss1; sm2[tid >> 5] = ss2; }
  __syncthreads();
  if (tid < 32) {
    float v1 = (tid < (stride >> 5)) ? sm1[tid] : 0.0f;
    float v2 = (tid < (stride >> 5)) ? sm2[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
      v2 += __shfl_down_sync(0xffffffffu, v2, off);
    }
    if (tid == 0) {
      sm1[0] = rsqrtf(v1 / static_cast<float>(H) + eps);
      sm2[0] = rsqrtf(v2 / static_cast<float>(H) + eps);
    }
  }
  __syncthreads();
  const float inv1 = sm1[0], inv2 = sm2[0];
  for (int col = tid; col < H; col += stride) {
    dst1[col] = dst1[col] * inv1 * __bfloat162float(norm_weight1[col]);
    dst2[col] = dst2[col] * inv2 * __bfloat162float(norm_weight2[col]);
  }
}

__global__ void wide_resid_write_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int T, int H, int num_streams, float max_forget) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  if (idx >= total) return;
  const int tok = static_cast<int>(idx / static_cast<std::size_t>(H));
  const int col = static_cast<int>(idx % static_cast<std::size_t>(H));
  float upd = update[idx];
  if (extra_update != nullptr) upd += extra_update[idx];
  float* sr = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  for (int s = 0; s < num_streams; ++s) {
    const float w = 2.0f * sigmoidf_exact(__bfloat162float(write_logit[s]));
    const float ret = 1.0f - max_forget * sigmoidf_exact(-__bfloat162float(retention_logit[s]));
    const std::size_t off = static_cast<std::size_t>(s) * static_cast<std::size_t>(H) + col;
    sr[off] = fmaf(upd, w, sr[off] * ret);
  }
}

}  // namespace

void launch_wide_resid_init_f32(
    const float* embed, float* streams, int T, int H, int num_streams, cudaStream_t stream) {
  if (num_streams == 3 && (H & 3) == 0) {
    const int H4 = H >> 2;
    const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H4);
    wide_resid_init_v4_3s_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        embed, streams, T, H4);
    return;
  }
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  wide_resid_init_f32_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      embed, streams, T, H, num_streams);
}

void launch_wide_resid_step_f32(
    float* streams,
    const float* update,
    const float* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read_logit0,
    const __nv_bfloat16* norm_weight0,
    float* out0,
    const __nv_bfloat16* read_logit1,
    const __nv_bfloat16* norm_weight1,
    float* out1,
    int T, int H, int num_streams, float eps,
    cudaStream_t stream) {
  const bool dw = (update != nullptr && write_logit != nullptr && retention_logit != nullptr);
  const int nr = (read_logit0 != nullptr && out0 != nullptr)
                     ? ((read_logit1 != nullptr && out1 != nullptr) ? 2 : 1)
                     : 0;
  if (!dw && nr == 0) return;

  if (num_streams == 3 && (H & 3) == 0 && H <= 6144) {
    const bool small_h = (H <= 3072);
    auto dispatch_k4 = [&](auto k4_tag) {
      constexpr int kK4 = decltype(k4_tag)::value;
      if (dw) {
        if (nr == 2) {
          wide_resid_step_v4_3s_kernel<kK4, 2, true><<<T, 256, 0, stream>>>(
              streams, update, extra_update, write_logit, retention_logit, max_forget,
              read_logit0, norm_weight0, out0, read_logit1, norm_weight1, out1, H, eps);
        } else if (nr == 1) {
          wide_resid_step_v4_3s_kernel<kK4, 1, true><<<T, 256, 0, stream>>>(
              streams, update, extra_update, write_logit, retention_logit, max_forget,
              read_logit0, norm_weight0, out0, nullptr, nullptr, nullptr, H, eps);
        } else {
          wide_resid_step_v4_3s_kernel<kK4, 0, true><<<T, 256, 0, stream>>>(
              streams, update, extra_update, write_logit, retention_logit, max_forget,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, H, eps);
        }
      } else {
        if (nr == 2) {
          wide_resid_step_v4_3s_kernel<kK4, 2, false><<<T, 256, 0, stream>>>(
              streams, nullptr, nullptr, nullptr, nullptr, max_forget,
              read_logit0, norm_weight0, out0, read_logit1, norm_weight1, out1, H, eps);
        } else {
          wide_resid_step_v4_3s_kernel<kK4, 1, false><<<T, 256, 0, stream>>>(
              streams, nullptr, nullptr, nullptr, nullptr, max_forget,
              read_logit0, norm_weight0, out0, nullptr, nullptr, nullptr, H, eps);
        }
      }
    };
    if (small_h) dispatch_k4(std::integral_constant<int, 3>{});
    else dispatch_k4(std::integral_constant<int, 6>{});
    return;
  }

  // Fallback for num_streams != 3 or H > 6144
  if (dw) {
    const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
    wide_resid_write_f32_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, T, H, num_streams, max_forget);
  }
  if (nr == 2) {
    wide_resid_dual_read_rmsnorm_f32_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit0, norm_weight0, out0, read_logit1, norm_weight1, out1, H, num_streams, eps);
  } else if (nr == 1) {
    wide_resid_read_rmsnorm_f32_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit0, norm_weight0, out0, H, num_streams, eps);
  }
}

void launch_wide_resid_read_rmsnorm_f32(
    const float* streams, const __nv_bfloat16* read_logit, const __nv_bfloat16* norm_weight,
    float* out, int T, int H, int num_streams, float eps, cudaStream_t stream) {
  launch_wide_resid_step_f32(
      const_cast<float*>(streams), nullptr, nullptr, nullptr, nullptr, 0.0f,
      read_logit, norm_weight, out, nullptr, nullptr, nullptr,
      T, H, num_streams, eps, stream);
}

void launch_wide_resid_dual_read_rmsnorm_f32(
    const float* streams,
    const __nv_bfloat16* read_logit1, const __nv_bfloat16* norm_weight1, float* out1,
    const __nv_bfloat16* read_logit2, const __nv_bfloat16* norm_weight2, float* out2,
    int T, int H, int num_streams, float eps, cudaStream_t stream) {
  launch_wide_resid_step_f32(
      const_cast<float*>(streams), nullptr, nullptr, nullptr, nullptr, 0.0f,
      read_logit1, norm_weight1, out1, read_logit2, norm_weight2, out2,
      T, H, num_streams, eps, stream);
}

void launch_wide_resid_write_f32(
    float* streams, const float* update, const float* extra_update,
    const __nv_bfloat16* write_logit, const __nv_bfloat16* retention_logit,
    int T, int H, int num_streams, float max_forget, cudaStream_t stream) {
  launch_wide_resid_step_f32(
      streams, update, extra_update, write_logit, retention_logit, max_forget,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      T, H, num_streams, 1e-5f, stream);
}

}  // namespace lechaton::kernels
