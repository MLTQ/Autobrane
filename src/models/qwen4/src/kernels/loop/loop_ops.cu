// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "kernels/loop/loop_ops.h"

#include "core/device.h"

#include <cmath>
#include <cstdint>

namespace qwunner::kernels {
namespace {

constexpr int kBlockThreads = 256;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = (lane < (kBlockThreads / 32)) ? smem[lane] : 0.0f;
    w = warp_reduce_sum(w);
    if (lane == 0) smem[0] = w;
  }
  __syncthreads();
  return smem[0];
}

// Fast register-cached path for H == 2048 (8 elements/thread) and dynamic fallback for arbitrary H.
template <int FixedH>
__global__ __launch_bounds__(kBlockThreads) void workspace_entry_prep_kernel(
    const float* __restrict__ anchor, const float* __restrict__ s_prev,
    const float* __restrict__ norm_s_1p, const float* __restrict__ norm_a_1p,
    const float* __restrict__ gs_tanh, bool mul_ref_rms, std::int32_t hidden, std::int32_t streams,
    float rms_eps, __nv_bfloat16* __restrict__ cat_bf16, float* __restrict__ mixed_f32) {
  __shared__ float smem[8];
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int H = (FixedH > 0) ? FixedH : hidden;
  const std::size_t SH = static_cast<std::size_t>(streams) * static_cast<std::size_t>(H);
  const std::size_t row_off = static_cast<std::size_t>(t) * SH;
  const std::size_t stream_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(H);

  const float* a_ptr = anchor + row_off + stream_off;
  const float* s_ptr = s_prev + row_off + stream_off;
  const float* ns_w = norm_s_1p + stream_off;
  const float* na_w = norm_a_1p + stream_off;
  const float* gs_w = gs_tanh + stream_off;
  float* out_ptr = mixed_f32 + row_off + stream_off;
  __nv_bfloat16* cat_s = cat_bf16 + static_cast<std::size_t>(t) * (2 * SH) + stream_off;
  __nv_bfloat16* cat_a = cat_s + SH;

  if constexpr (FixedH > 0) {
    constexpr int kPer = FixedH / kBlockThreads;
    float af[kPer], sf[kPer];
    float sum_a2 = 0.0f, sum_s2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      const float av = a_ptr[d];
      const float sv = s_ptr[d];
      af[i] = av;
      sf[i] = sv;
      sum_a2 += av * av;
      sum_s2 += sv * sv;
    }
    const float mean_a2 = block_reduce_sum(sum_a2, smem) * (1.0f / static_cast<float>(FixedH));
    const float mean_s2 = block_reduce_sum(sum_s2, smem) * (1.0f / static_cast<float>(FixedH));
    const float rms_a = sqrtf(mean_a2 + rms_eps);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = rsqrtf(mean_s2 + rms_eps);

    float ns[kPer];
    float sum_ns2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      const float v_ns = sf[i] * inv_rms_s * ns_w[d];
      const float v_na = af[i] * inv_rms_a * na_w[d];
      ns[i] = v_ns;
      sum_ns2 += v_ns * v_ns;
      cat_s[d] = __float2bfloat16(v_ns);
      cat_a[d] = __float2bfloat16(v_na);
    }
    float s_scale = rms_a;
    if (!mul_ref_rms) {
      const float mean_ns2 = block_reduce_sum(sum_ns2, smem) * (1.0f / static_cast<float>(FixedH));
      s_scale = rms_a / sqrtf(mean_ns2 + rms_eps);
    }
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      const float shat = ns[i] * s_scale;
      out_ptr[d] = af[i] + gs_w[d] * (shat - af[i]);
    }
  } else {
    float sum_a2 = 0.0f, sum_s2 = 0.0f;
    for (int d = tid; d < H; d += kBlockThreads) {
      const float av = a_ptr[d];
      const float sv = s_ptr[d];
      sum_a2 += av * av;
      sum_s2 += sv * sv;
    }
    const float inv_H = 1.0f / static_cast<float>(H);
    const float rms_a = sqrtf(block_reduce_sum(sum_a2, smem) * inv_H + rms_eps);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = rsqrtf(block_reduce_sum(sum_s2, smem) * inv_H + rms_eps);

    float sum_ns2 = 0.0f;
    for (int d = tid; d < H; d += kBlockThreads) {
      const float v_ns = s_ptr[d] * inv_rms_s * ns_w[d];
      const float v_na = a_ptr[d] * inv_rms_a * na_w[d];
      sum_ns2 += v_ns * v_ns;
      cat_s[d] = __float2bfloat16(v_ns);
      cat_a[d] = __float2bfloat16(v_na);
    }
    float s_scale = rms_a;
    if (!mul_ref_rms) {
      const float mean_ns2 = block_reduce_sum(sum_ns2, smem) * inv_H;
      s_scale = rms_a / sqrtf(mean_ns2 + rms_eps);
    }
    for (int d = tid; d < H; d += kBlockThreads) {
      const float av = a_ptr[d];
      const float v_ns = s_ptr[d] * inv_rms_s * ns_w[d];
      const float shat = v_ns * s_scale;
      out_ptr[d] = av + gs_w[d] * (shat - av);
    }
  }
}

template <int FixedH>
__global__ __launch_bounds__(kBlockThreads) void workspace_entry_finish_kernel(
    const float* __restrict__ anchor, const float* __restrict__ mixed_f32,
    const __nv_bfloat16* __restrict__ delta_bf16, const float* __restrict__ gm_eff,
    bool delta_rms_match, std::int32_t hidden, std::int32_t streams, float rms_eps,
    float* __restrict__ x_out) {
  __shared__ float smem[8];
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int H = (FixedH > 0) ? FixedH : hidden;
  const std::size_t SH = static_cast<std::size_t>(streams) * static_cast<std::size_t>(H);
  const std::size_t row_off = static_cast<std::size_t>(t) * SH;
  const std::size_t stream_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(H);

  const float* a_ptr = anchor + row_off + stream_off;
  const float* m_ptr = mixed_f32 + row_off + stream_off;
  const __nv_bfloat16* d_ptr = delta_bf16 + row_off + stream_off;
  const float* gm_w = gm_eff + stream_off;
  float* out_ptr = x_out + row_off + stream_off;

  if constexpr (FixedH > 0) {
    constexpr int kPer = FixedH / kBlockThreads;
    float df[kPer];
    float sum_a2 = 0.0f, sum_d2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      const float dv = __bfloat162float(d_ptr[d]);
      df[i] = dv;
      if (delta_rms_match) {
        const float av = a_ptr[d];
        sum_a2 += av * av;
        sum_d2 += dv * dv;
      }
    }
    float scale = 1.0f;
    if (delta_rms_match) {
      const float inv_H = 1.0f / static_cast<float>(FixedH);
      scale = sqrtf(block_reduce_sum(sum_a2, smem) * inv_H + rms_eps) /
              sqrtf(block_reduce_sum(sum_d2, smem) * inv_H + rms_eps);
    }
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      out_ptr[d] = m_ptr[d] + gm_w[d] * (df[i] * scale);
    }
  } else {
    float scale = 1.0f;
    if (delta_rms_match) {
      float sum_a2 = 0.0f, sum_d2 = 0.0f;
      for (int d = tid; d < H; d += kBlockThreads) {
        const float av = a_ptr[d];
        const float dv = __bfloat162float(d_ptr[d]);
        sum_a2 += av * av;
        sum_d2 += dv * dv;
      }
      const float inv_H = 1.0f / static_cast<float>(H);
      scale = sqrtf(block_reduce_sum(sum_a2, smem) * inv_H + rms_eps) /
              sqrtf(block_reduce_sum(sum_d2, smem) * inv_H + rms_eps);
    }
    for (int d = tid; d < H; d += kBlockThreads) {
      out_ptr[d] = m_ptr[d] + gm_w[d] * (__bfloat162float(d_ptr[d]) * scale);
    }
  }
}

template <int FixedH>
__global__ __launch_bounds__(kBlockThreads) void mixer_norm_kernel(
    const float* __restrict__ m_source, const float* __restrict__ norm_1p, std::int32_t hidden,
    std::int32_t streams, float rms_eps, __nv_bfloat16* __restrict__ u_bf16) {
  __shared__ float smem[8];
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int H = (FixedH > 0) ? FixedH : hidden;
  const std::size_t SH = static_cast<std::size_t>(streams) * static_cast<std::size_t>(H);
  const std::size_t row_off = static_cast<std::size_t>(t) * SH;
  const std::size_t stream_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(H);

  const float* m_ptr = m_source + row_off + stream_off;
  const float* nw_ptr = norm_1p + stream_off;
  __nv_bfloat16* u_ptr = u_bf16 + row_off + stream_off;

  if constexpr (FixedH > 0) {
    constexpr int kPer = FixedH / kBlockThreads;
    float mf[kPer];
    float sum_m2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      const float mv = m_ptr[d];
      mf[i] = mv;
      sum_m2 += mv * mv;
    }
    const float inv_rms_m =
        rsqrtf(block_reduce_sum(sum_m2, smem) * (1.0f / static_cast<float>(FixedH)) + rms_eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      u_ptr[d] = __float2bfloat16(mf[i] * inv_rms_m * nw_ptr[d]);
    }
  } else {
    float sum_m2 = 0.0f;
    for (int d = tid; d < H; d += kBlockThreads) {
      const float mv = m_ptr[d];
      sum_m2 += mv * mv;
    }
    const float inv_rms_m =
        rsqrtf(block_reduce_sum(sum_m2, smem) * (1.0f / static_cast<float>(H)) + rms_eps);
    for (int d = tid; d < H; d += kBlockThreads) {
      u_ptr[d] = __float2bfloat16(m_ptr[d] * inv_rms_m * nw_ptr[d]);
    }
  }
}

template <int FixedH>
__global__ __launch_bounds__(kBlockThreads) void mixer_finish_kernel(
    float* __restrict__ x_inout, const __nv_bfloat16* __restrict__ delta_bf16,
    const float* __restrict__ one_plus_dkappa, const float* __restrict__ gamma_eff,
    bool delta_rms_match, std::int32_t hidden, std::int32_t streams, float rms_eps) {
  __shared__ float smem[8];
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int H = (FixedH > 0) ? FixedH : hidden;
  const std::size_t SH = static_cast<std::size_t>(streams) * static_cast<std::size_t>(H);
  const std::size_t row_off = static_cast<std::size_t>(t) * SH;
  const std::size_t stream_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(H);

  float* x_ptr = x_inout + row_off + stream_off;
  const __nv_bfloat16* d_ptr = delta_bf16 + row_off + stream_off;
  const float* dk_w = one_plus_dkappa + stream_off;
  const float* gm_w = gamma_eff + stream_off;

  if constexpr (FixedH > 0) {
    constexpr int kPer = FixedH / kBlockThreads;
    float xf[kPer], df[kPer];
    float sum_x2 = 0.0f, sum_d2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      const float xv = x_ptr[d];
      const float dv = __bfloat162float(d_ptr[d]);
      xf[i] = xv;
      df[i] = dv;
      if (delta_rms_match) {
        sum_x2 += xv * xv;
        sum_d2 += dv * dv;
      }
    }
    float scale = 1.0f;
    if (delta_rms_match) {
      const float inv_H = 1.0f / static_cast<float>(FixedH);
      scale = sqrtf(block_reduce_sum(sum_x2, smem) * inv_H + rms_eps) /
              sqrtf(block_reduce_sum(sum_d2, smem) * inv_H + rms_eps);
    }
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = tid + i * kBlockThreads;
      x_ptr[d] = dk_w[d] * xf[i] + gm_w[d] * (df[i] * scale);
    }
  } else {
    float scale = 1.0f;
    if (delta_rms_match) {
      float sum_x2 = 0.0f, sum_d2 = 0.0f;
      for (int d = tid; d < H; d += kBlockThreads) {
        const float xv = x_ptr[d];
        const float dv = __bfloat162float(d_ptr[d]);
        sum_x2 += xv * xv;
        sum_d2 += dv * dv;
      }
      const float inv_H = 1.0f / static_cast<float>(H);
      scale = sqrtf(block_reduce_sum(sum_x2, smem) * inv_H + rms_eps) /
              sqrtf(block_reduce_sum(sum_d2, smem) * inv_H + rms_eps);
    }
    for (int d = tid; d < H; d += kBlockThreads) {
      x_ptr[d] = dk_w[d] * x_ptr[d] + gm_w[d] * (__bfloat162float(d_ptr[d]) * scale);
    }
  }
}

__global__ __launch_bounds__(kBlockThreads) void loop_cd_per_stream_kernel(
    float* __restrict__ s_final, const float* __restrict__ s_ref, float omega, std::int32_t hidden,
    std::int32_t streams, float rms_eps) {
  __shared__ float smem[8];
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t off =
      (static_cast<std::size_t>(t) * static_cast<std::size_t>(streams) + static_cast<std::size_t>(h)) *
      static_cast<std::size_t>(hidden);
  float* mf_ptr = s_final + off;
  const float* rf_ptr = s_ref + off;

  float sum_m2 = 0.0f, sum_raw2 = 0.0f;
  for (int d = tid; d < hidden; d += kBlockThreads) {
    const float mv = mf_ptr[d];
    const float rv = rf_ptr[d];
    const float ev = mv + omega * (mv - rv);
    sum_m2 += mv * mv;
    sum_raw2 += ev * ev;
  }
  const float inv_H = 1.0f / static_cast<float>(hidden);
  const float scale = sqrtf(block_reduce_sum(sum_m2, smem) * inv_H + rms_eps) /
                      sqrtf(block_reduce_sum(sum_raw2, smem) * inv_H + rms_eps);
  for (int d = tid; d < hidden; d += kBlockThreads) {
    const float mv = mf_ptr[d];
    const float rv = rf_ptr[d];
    mf_ptr[d] = (mv + omega * (mv - rv)) * scale;
  }
}

__global__ __launch_bounds__(kBlockThreads) void loop_cd_global_kernel(
    float* __restrict__ s_final, const float* __restrict__ s_ref, float omega,
    std::int32_t stream_hidden, float rms_eps) {
  __shared__ float smem[8];
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t off = static_cast<std::size_t>(t) * static_cast<std::size_t>(stream_hidden);
  float* mf_ptr = s_final + off;
  const float* rf_ptr = s_ref + off;

  float sum_m2 = 0.0f, sum_raw2 = 0.0f;
  for (int d = tid; d < stream_hidden; d += kBlockThreads) {
    const float mv = mf_ptr[d];
    const float rv = rf_ptr[d];
    const float ev = mv + omega * (mv - rv);
    sum_m2 += mv * mv;
    sum_raw2 += ev * ev;
  }
  const float inv_SH = 1.0f / static_cast<float>(stream_hidden);
  const float scale = sqrtf(block_reduce_sum(sum_m2, smem) * inv_SH + rms_eps) /
                      sqrtf(block_reduce_sum(sum_raw2, smem) * inv_SH + rms_eps);
  for (int d = tid; d < stream_hidden; d += kBlockThreads) {
    const float mv = mf_ptr[d];
    const float rv = rf_ptr[d];
    mf_ptr[d] = (mv + omega * (mv - rv)) * scale;
  }
}

}  // namespace

void loop_workspace_entry_prep(const float* anchor, const float* s_prev,
                               const float* norm_s_1p, const float* norm_a_1p,
                               const float* gs_tanh, bool mul_ref_rms, std::int32_t tokens,
                               std::int32_t hidden, std::int32_t streams, float rms_eps,
                               __nv_bfloat16* cat_bf16, float* mixed_f32, cudaStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || streams <= 0) return;
  const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(streams));
  if (hidden == 2048) {
    workspace_entry_prep_kernel<2048><<<grid, kBlockThreads, 0, stream>>>(
        anchor, s_prev, norm_s_1p, norm_a_1p, gs_tanh, mul_ref_rms, hidden, streams, rms_eps,
        cat_bf16, mixed_f32);
  } else {
    workspace_entry_prep_kernel<0><<<grid, kBlockThreads, 0, stream>>>(
        anchor, s_prev, norm_s_1p, norm_a_1p, gs_tanh, mul_ref_rms, hidden, streams, rms_eps,
        cat_bf16, mixed_f32);
  }
  CUDA_CHECK(cudaGetLastError());
}

void loop_workspace_entry_finish(const float* anchor, const float* mixed_f32,
                                 const __nv_bfloat16* delta_bf16, const float* gm_eff,
                                 bool delta_rms_match, std::int32_t tokens, std::int32_t hidden,
                                 std::int32_t streams, float rms_eps, float* x_out,
                                 cudaStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || streams <= 0) return;
  const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(streams));
  if (hidden == 2048) {
    workspace_entry_finish_kernel<2048><<<grid, kBlockThreads, 0, stream>>>(
        anchor, mixed_f32, delta_bf16, gm_eff, delta_rms_match, hidden, streams, rms_eps, x_out);
  } else {
    workspace_entry_finish_kernel<0><<<grid, kBlockThreads, 0, stream>>>(
        anchor, mixed_f32, delta_bf16, gm_eff, delta_rms_match, hidden, streams, rms_eps, x_out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void loop_mixer_norm(const float* m_source, const float* norm_1p, std::int32_t tokens,
                     std::int32_t hidden, std::int32_t streams, float rms_eps,
                     __nv_bfloat16* u_bf16, cudaStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || streams <= 0) return;
  const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(streams));
  if (hidden == 2048) {
    mixer_norm_kernel<2048><<<grid, kBlockThreads, 0, stream>>>(
        m_source, norm_1p, hidden, streams, rms_eps, u_bf16);
  } else {
    mixer_norm_kernel<0><<<grid, kBlockThreads, 0, stream>>>(
        m_source, norm_1p, hidden, streams, rms_eps, u_bf16);
  }
  CUDA_CHECK(cudaGetLastError());
}

void loop_mixer_finish(float* x_inout, const __nv_bfloat16* delta_bf16,
                       const float* one_plus_dkappa_eff, const float* gamma_eff,
                       bool delta_rms_match, std::int32_t tokens, std::int32_t hidden,
                       std::int32_t streams, float rms_eps, cudaStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || streams <= 0) return;
  const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(streams));
  if (hidden == 2048) {
    mixer_finish_kernel<2048><<<grid, kBlockThreads, 0, stream>>>(
        x_inout, delta_bf16, one_plus_dkappa_eff, gamma_eff, delta_rms_match, hidden, streams,
        rms_eps);
  } else {
    mixer_finish_kernel<0><<<grid, kBlockThreads, 0, stream>>>(
        x_inout, delta_bf16, one_plus_dkappa_eff, gamma_eff, delta_rms_match, hidden, streams,
        rms_eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden(float* s_final_inout, const float* s_ref, float omega, bool global_rms,
                    std::int32_t tokens, std::int32_t hidden, std::int32_t streams, float rms_eps,
                    cudaStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || streams <= 0 || omega == 0.0f) return;
  if (global_rms) {
    loop_cd_global_kernel<<<static_cast<unsigned>(tokens), kBlockThreads, 0, stream>>>(
        s_final_inout, s_ref, omega, hidden * streams, rms_eps);
  } else {
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(streams));
    loop_cd_per_stream_kernel<<<grid, kBlockThreads, 0, stream>>>(
        s_final_inout, s_ref, omega, hidden, streams, rms_eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwunner::kernels
