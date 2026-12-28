#include "kernels/gr/gr.h"

#include "core/device.h"
#include "kernels/common/math.cuh"

namespace qwunner::kernels {
namespace {

constexpr int kGrThreads = 256;
constexpr int kGrWarps = kGrThreads / 32;

__device__ __forceinline__ float block_sum_f(float v, float* smem) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
  __syncthreads();
  float tot = 0.f;
  if (threadIdx.x < 32) {
    float wv = (threadIdx.x < kGrWarps) ? smem[threadIdx.x] : 0.f;
    wv = warp_sum(wv);
    if (threadIdx.x == 0) smem[0] = wv;
  }
  __syncthreads();
  tot = smem[0];
  __syncthreads();
  return tot;
}

template <bool HasInject>
__global__ void __launch_bounds__(kGrThreads)
    gr_norm_kernel(const float* __restrict__ X, const float* __restrict__ hc_norm,
                   const __nv_bfloat16* __restrict__ inject, int T, int hidden, int streams,
                   float eps, __nv_bfloat16* __restrict__ Xn, float* __restrict__ inj) {
  __shared__ float smem[kGrWarps];
  const int t = blockIdx.x;
  if (t >= T) return;

  const std::int64_t width = static_cast<std::int64_t>(streams) * hidden;
  const float* xt = X + static_cast<std::int64_t>(t) * width;
  __nv_bfloat16* xnt = Xn + static_cast<std::int64_t>(t) * width;

  // Fast parallel-across-streams path for Qwen4's 4-stream GR (2 warps/stream -> 0 extra __syncthreads!).
  if (streams == 4 && (hidden & 3) == 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = warp >> 1;      // 0..3
    const int sub = warp & 1;     // 0..1 (2 warps per stream)
    const int tid_s = sub * 32 + lane;
    const int vec_h = hidden >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xt + static_cast<std::int64_t>(s) * hidden);
    const float4* h4 = reinterpret_cast<const float4*>(hc_norm + static_cast<std::int64_t>(s) * hidden);
    __nv_bfloat16* xns = xnt + static_cast<std::int64_t>(s) * hidden;

    float ss = 0.f;
    for (int i = tid_s; i < vec_h; i += 64) {
      const float4 v = x4[i];
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((smem[s * 2] + smem[s * 2 + 1]) / static_cast<float>(hidden) + eps);
    for (int i = tid_s; i < vec_h; i += 64) {
      const float4 v = x4[i];
      const float4 h = h4[i];
      const int d = i << 2;
      xns[d]     = __float2bfloat16_rn(v.x * inv * h.x);
      xns[d + 1] = __float2bfloat16_rn(v.y * inv * h.y);
      xns[d + 2] = __float2bfloat16_rn(v.z * inv * h.z);
      xns[d + 3] = __float2bfloat16_rn(v.w * inv * h.w);
    }
    if constexpr (HasInject) {
      __syncthreads();
      // Compute all 4 inject dots in parallel (2 warps per inject row r=0..3)!
      const int vec_w = static_cast<int>(width >> 3);
      const uint4* w4 = reinterpret_cast<const uint4*>(inject + static_cast<std::int64_t>(s) * width);
      const uint4* xn4 = reinterpret_cast<const uint4*>(xnt);
      float dot = 0.f;
      for (int i = tid_s; i < vec_w; i += 64) {
        const uint4 wp = w4[i];
        const uint4 xp = xn4[i];
        const float2 a0 = bf16x2_to_float2(wp.x), b0 = bf16x2_to_float2(xp.x);
        const float2 a1 = bf16x2_to_float2(wp.y), b1 = bf16x2_to_float2(xp.y);
        const float2 a2 = bf16x2_to_float2(wp.z), b2 = bf16x2_to_float2(xp.z);
        const float2 a3 = bf16x2_to_float2(wp.w), b3 = bf16x2_to_float2(xp.w);
        dot = fmaf(a0.x, b0.x, dot); dot = fmaf(a0.y, b0.y, dot);
        dot = fmaf(a1.x, b1.x, dot); dot = fmaf(a1.y, b1.y, dot);
        dot = fmaf(a2.x, b2.x, dot); dot = fmaf(a2.y, b2.y, dot);
        dot = fmaf(a3.x, b3.x, dot); dot = fmaf(a3.y, b3.y, dot);
      }
      dot = warp_sum(dot);
      if (lane == 0) smem[warp] = dot;
      __syncthreads();
      if (sub == 0 && lane == 0) {
        inj[static_cast<std::int64_t>(t) * 4 + s] =
            2.0f * sigmoid_f((smem[s * 2] + smem[s * 2 + 1]) * 0.25f);
      }
    }
    return;
  }

  // Generic path for any stream count (e.g. streams=1 for Qwen4-27B or custom).
  for (int s = 0; s < streams; ++s) {
    const float* xs = xt + static_cast<std::int64_t>(s) * hidden;
    const float* hs = hc_norm + static_cast<std::int64_t>(s) * hidden;
    __nv_bfloat16* xns = xnt + static_cast<std::int64_t>(s) * hidden;

    float ss = 0.f;
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      const float v = xs[d];
      ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_f(ss, smem);
    const float inv = rsqrtf(total_ss / static_cast<float>(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      xns[d] = __float2bfloat16_rn(xs[d] * inv * hs[d]);
    }
  }

  if constexpr (HasInject) {
    __syncthreads();
    const float inv_s = 1.0f / static_cast<float>(streams);
    for (int r = 0; r < streams; ++r) {
      const __nv_bfloat16* wrow = inject + static_cast<std::int64_t>(r) * width;
      float dot = 0.f;
      for (std::int64_t i = threadIdx.x; i < width; i += kGrThreads) {
        dot = fmaf(__bfloat162float(wrow[i]), __bfloat162float(xnt[i]), dot);
      }
      const float total = block_sum_f(dot, smem);
      if (threadIdx.x == 0) {
        inj[static_cast<std::int64_t>(t) * streams + r] = 2.0f * sigmoid_f(total * inv_s);
      }
    }
  }
}

__global__ void gr_silu_quarter_kernel(const float* __restrict__ in, std::int64_t n,
                                       __nv_bfloat16* __restrict__ out) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2bfloat16_rn(silu_f(in[i] * 0.25f));
}

__global__ void gr_mix_kernel(const float* __restrict__ up_logits,
                              const __nv_bfloat16* __restrict__ Xn, int T, int hidden, int streams,
                              __nv_bfloat16* __restrict__ mix_out) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * hidden) return;
  const int t = static_cast<int>(idx / hidden);
  const int d = static_cast<int>(idx - static_cast<std::int64_t>(t) * hidden);
  const std::int64_t base = static_cast<std::int64_t>(t) * streams * hidden + d;
  float sum = 0.f;
  for (int s = 0; s < streams; ++s) {
    const std::int64_t off = base + static_cast<std::int64_t>(s) * hidden;
    sum = fmaf(sigmoid_f(up_logits[off]), __bfloat162float(Xn[off]), sum);
  }
  mix_out[idx] = __float2bfloat16_rn(sum / static_cast<float>(streams));
}

template <bool YF32>
__global__ void gr_write_kernel(float* __restrict__ X, const float* __restrict__ inj,
                                const void* __restrict__ y, int T, int hidden, int streams) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * hidden) return;
  const int t = static_cast<int>(idx / hidden);
  const int d = static_cast<int>(idx - static_cast<std::int64_t>(t) * hidden);
  const float yv = YF32 ? static_cast<const float*>(y)[idx]
                        : __bfloat162float(static_cast<const __nv_bfloat16*>(y)[idx]);
  float* x_base = X + static_cast<std::int64_t>(t) * streams * hidden + d;
  if (streams == 1 || inj == nullptr) {
    x_base[0] += yv;
  } else {
    const float* it = inj + static_cast<std::int64_t>(t) * streams;
    for (int s = 0; s < streams; ++s) {
      x_base[static_cast<std::int64_t>(s) * hidden] += it[s] * yv;
    }
  }
}

template <bool HasInject, bool YF32>
__global__ void __launch_bounds__(kGrThreads)
    gr_write_and_norm_kernel(float* __restrict__ X, const float* __restrict__ prev_inj,
                             const void* __restrict__ prev_y, const float* __restrict__ hc_norm,
                             const __nv_bfloat16* __restrict__ inject, int T, int hidden,
                             int streams, float eps, __nv_bfloat16* __restrict__ Xn,
                             float* __restrict__ inj_out) {
  __shared__ float smem[kGrWarps];
  const int t = blockIdx.x;
  if (t >= T) return;

  const std::int64_t width = static_cast<std::int64_t>(streams) * hidden;
  float* xt = X + static_cast<std::int64_t>(t) * width;
  __nv_bfloat16* xnt = Xn + static_cast<std::int64_t>(t) * width;

  if (streams == 4 && (hidden & 3) == 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = warp >> 1;      // 0..3
    const int sub = warp & 1;     // 0..1
    const int tid_s = sub * 32 + lane;
    const int vec_h = hidden >> 2;
    const float pinj = (prev_inj != nullptr) ? prev_inj[static_cast<std::int64_t>(t) * 4 + s] : 1.0f;

    float4* x4 = reinterpret_cast<float4*>(xt + static_cast<std::int64_t>(s) * hidden);
    const float4* h4 = reinterpret_cast<const float4*>(hc_norm + static_cast<std::int64_t>(s) * hidden);
    __nv_bfloat16* xns = xnt + static_cast<std::int64_t>(s) * hidden;

    const float4* yf4 = YF32
        ? reinterpret_cast<const float4*>(static_cast<const float*>(prev_y) + static_cast<std::int64_t>(t) * hidden)
        : nullptr;
    const uint2* yb4 = YF32
        ? nullptr
        : reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(prev_y) + static_cast<std::int64_t>(t) * hidden);

    float ss = 0.f;
    for (int i = tid_s; i < vec_h; i += 64) {
      float4 v = x4[i];
      if constexpr (YF32) {
        const float4 yv = yf4[i];
        v.x = fmaf(pinj, yv.x, v.x);
        v.y = fmaf(pinj, yv.y, v.y);
        v.z = fmaf(pinj, yv.z, v.z);
        v.w = fmaf(pinj, yv.w, v.w);
      } else {
        const uint2 yp = yb4[i];
        const float2 y0 = bf16x2_to_float2(yp.x);
        const float2 y1 = bf16x2_to_float2(yp.y);
        v.x = fmaf(pinj, y0.x, v.x);
        v.y = fmaf(pinj, y0.y, v.y);
        v.z = fmaf(pinj, y1.x, v.z);
        v.w = fmaf(pinj, y1.y, v.w);
      }
      x4[i] = v;
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((smem[s * 2] + smem[s * 2 + 1]) / static_cast<float>(hidden) + eps);
    for (int i = tid_s; i < vec_h; i += 64) {
      const float4 v = x4[i];
      const float4 h = h4[i];
      const int d = i << 2;
      xns[d]     = __float2bfloat16_rn(v.x * inv * h.x);
      xns[d + 1] = __float2bfloat16_rn(v.y * inv * h.y);
      xns[d + 2] = __float2bfloat16_rn(v.z * inv * h.z);
      xns[d + 3] = __float2bfloat16_rn(v.w * inv * h.w);
    }
    if constexpr (HasInject) {
      __syncthreads();
      const int vec_w = static_cast<int>(width >> 3);
      const uint4* w4 = reinterpret_cast<const uint4*>(inject + static_cast<std::int64_t>(s) * width);
      const uint4* xn4 = reinterpret_cast<const uint4*>(xnt);
      float dot = 0.f;
      for (int i = tid_s; i < vec_w; i += 64) {
        const uint4 wp = w4[i];
        const uint4 xp = xn4[i];
        const float2 a0 = bf16x2_to_float2(wp.x), b0 = bf16x2_to_float2(xp.x);
        const float2 a1 = bf16x2_to_float2(wp.y), b1 = bf16x2_to_float2(xp.y);
        const float2 a2 = bf16x2_to_float2(wp.z), b2 = bf16x2_to_float2(xp.z);
        const float2 a3 = bf16x2_to_float2(wp.w), b3 = bf16x2_to_float2(xp.w);
        dot = fmaf(a0.x, b0.x, dot); dot = fmaf(a0.y, b0.y, dot);
        dot = fmaf(a1.x, b1.x, dot); dot = fmaf(a1.y, b1.y, dot);
        dot = fmaf(a2.x, b2.x, dot); dot = fmaf(a2.y, b2.y, dot);
        dot = fmaf(a3.x, b3.x, dot); dot = fmaf(a3.y, b3.y, dot);
      }
      dot = warp_sum(dot);
      if (lane == 0) smem[warp] = dot;
      __syncthreads();
      if (sub == 0 && lane == 0) {
        inj_out[static_cast<std::int64_t>(t) * 4 + s] =
            2.0f * sigmoid_f((smem[s * 2] + smem[s * 2 + 1]) * 0.25f);
      }
    }
    return;
  }

  for (int s = 0; s < streams; ++s) {
    float* xs = xt + static_cast<std::int64_t>(s) * hidden;
    const float* hs = hc_norm + static_cast<std::int64_t>(s) * hidden;
    __nv_bfloat16* xns = xnt + static_cast<std::int64_t>(s) * hidden;
    const float pinj = (streams == 1 || prev_inj == nullptr)
                           ? 1.0f
                           : prev_inj[static_cast<std::int64_t>(t) * streams + s];

    float ss = 0.f;
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      const float yv = YF32
          ? static_cast<const float*>(prev_y)[static_cast<std::int64_t>(t) * hidden + d]
          : __bfloat162float(static_cast<const __nv_bfloat16*>(prev_y)[static_cast<std::int64_t>(t) * hidden + d]);
      const float v = fmaf(pinj, yv, xs[d]);
      xs[d] = v;
      ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_f(ss, smem);
    const float inv = rsqrtf(total_ss / static_cast<float>(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      xns[d] = __float2bfloat16_rn(xs[d] * inv * hs[d]);
    }
  }

  if constexpr (HasInject) {
    __syncthreads();
    const float inv_s = 1.0f / static_cast<float>(streams);
    for (int r = 0; r < streams; ++r) {
      const __nv_bfloat16* wrow = inject + static_cast<std::int64_t>(r) * width;
      float dot = 0.f;
      for (std::int64_t i = threadIdx.x; i < width; i += kGrThreads) {
        dot = fmaf(__bfloat162float(wrow[i]), __bfloat162float(xnt[i]), dot);
      }
      const float total = block_sum_f(dot, smem);
      if (threadIdx.x == 0) {
        inj_out[static_cast<std::int64_t>(t) * streams + r] = 2.0f * sigmoid_f(total * inv_s);
      }
    }
  }
}

template <bool YF32>
__global__ void __launch_bounds__(kGrThreads)
    gr_write_steer_kernel(float* __restrict__ X, const float* __restrict__ inj,
                          const void* __restrict__ y, const float* __restrict__ steer_vec,
                          const float* __restrict__ scale_dev, int T, int hidden, int streams) {
  __shared__ float smem[kGrWarps];
  const int t = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (t >= T || s >= streams) return;

  float* xs = X + (static_cast<std::int64_t>(t) * streams + s) * static_cast<std::int64_t>(hidden);
  const float injs = (streams == 1 || inj == nullptr)
                         ? 1.0f
                         : inj[static_cast<std::int64_t>(t) * streams + s];
  const float mode = (scale_dev != nullptr && steer_vec != nullptr) ? *scale_dev : 0.0f;

  if (mode == 0.0f) {
    if ((hidden & 3) == 0) {
      const int vec_h = hidden >> 2;
      float4* x4 = reinterpret_cast<float4*>(xs);
      if constexpr (YF32) {
        const float4* y4 = reinterpret_cast<const float4*>(
            static_cast<const float*>(y) + static_cast<std::int64_t>(t) * hidden);
        for (int i = threadIdx.x; i < vec_h; i += kGrThreads) {
          float4 v = x4[i];
          const float4 yv = y4[i];
          v.x = fmaf(injs, yv.x, v.x);
          v.y = fmaf(injs, yv.y, v.y);
          v.z = fmaf(injs, yv.z, v.z);
          v.w = fmaf(injs, yv.w, v.w);
          x4[i] = v;
        }
      } else {
        const uint2* y4 = reinterpret_cast<const uint2*>(
            static_cast<const __nv_bfloat16*>(y) + static_cast<std::int64_t>(t) * hidden);
        for (int i = threadIdx.x; i < vec_h; i += kGrThreads) {
          float4 v = x4[i];
          const uint2 yp = y4[i];
          const float2 y0 = bf16x2_to_float2(yp.x);
          const float2 y1 = bf16x2_to_float2(yp.y);
          v.x = fmaf(injs, y0.x, v.x);
          v.y = fmaf(injs, y0.y, v.y);
          v.z = fmaf(injs, y1.x, v.z);
          v.w = fmaf(injs, y1.y, v.w);
          x4[i] = v;
        }
      }
    } else {
      for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
        const float yv = YF32
            ? static_cast<const float*>(y)[static_cast<std::int64_t>(t) * hidden + d]
            : __bfloat162float(static_cast<const __nv_bfloat16*>(y)[static_cast<std::int64_t>(t) * hidden + d]);
        xs[d] = fmaf(injs, yv, xs[d]);
      }
    }
    return;
  }

  // Write-back + pre-steering RMS measurement in one pass.
  float ss0 = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    const float yv = YF32
        ? static_cast<const float*>(y)[static_cast<std::int64_t>(t) * hidden + d]
        : __bfloat162float(static_cast<const __nv_bfloat16*>(y)[static_cast<std::int64_t>(t) * hidden + d]);
    const float v = fmaf(injs, yv, xs[d]);
    xs[d] = v;
    ss0 = fmaf(v, v, ss0);
  }
  const float r0 = sqrtf(block_sum_f(ss0, smem) / static_cast<float>(hidden) + 1e-12f);
  const float* vs = steer_vec + static_cast<std::int64_t>(s) * static_cast<std::int64_t>(hidden);

  if (mode < 0.0f) {
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      xs[d] = fmaf(r0, vs[d], xs[d]);
    }
    return;
  }

  float ss1 = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    const float xn = fmaf(r0, vs[d], xs[d]);
    xs[d] = xn;
    ss1 = fmaf(xn, xn, ss1);
  }
  const float r1 = sqrtf(block_sum_f(ss1, smem) / static_cast<float>(hidden) + 1e-12f);
  const float renorm = r0 / r1;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    xs[d] *= renorm;
  }
}

}  // namespace

void gr_norm(const float* X, const float* hc_norm, const __nv_bfloat16* inject, std::int32_t T,
             std::int32_t hidden, std::int32_t streams, float rms_eps, __nv_bfloat16* Xn_out,
             float* inj_out, cudaStream_t stream) {
  if (T <= 0) return;
  if (inject != nullptr && inj_out != nullptr) {
    gr_norm_kernel<true><<<T, kGrThreads, 0, stream>>>(X, hc_norm, inject, T, hidden, streams,
                                                       rms_eps, Xn_out, inj_out);
  } else {
    gr_norm_kernel<false><<<T, kGrThreads, 0, stream>>>(X, hc_norm, nullptr, T, hidden, streams,
                                                        rms_eps, Xn_out, nullptr);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_silu_quarter(const float* down_f32, std::int32_t T, std::int32_t lowrank,
                     __nv_bfloat16* r_out, cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * lowrank;
  if (n <= 0) return;
  gr_silu_quarter_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(down_f32, n, r_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_mix(const float* up_logits, const __nv_bfloat16* Xn, std::int32_t T, std::int32_t hidden,
            std::int32_t streams, __nv_bfloat16* mix_out, cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * hidden;
  if (n <= 0) return;
  gr_mix_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(up_logits, Xn, T, hidden,
                                                                       streams, mix_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_write(float* X, const float* inj, const void* y, bool y_f32, std::int32_t T,
              std::int32_t hidden, std::int32_t streams, cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * hidden;
  if (n <= 0) return;
  const int blocks = static_cast<int>((n + 255) / 256);
  if (y_f32) {
    gr_write_kernel<true><<<blocks, 256, 0, stream>>>(X, inj, y, T, hidden, streams);
  } else {
    gr_write_kernel<false><<<blocks, 256, 0, stream>>>(X, inj, y, T, hidden, streams);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_write_and_norm(float* X, const float* prev_inj, const void* prev_y, bool prev_y_f32,
                       const float* hc_norm, const __nv_bfloat16* inject, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, float rms_eps,
                       __nv_bfloat16* Xn_out, float* inj_out, cudaStream_t stream) {
  if (T <= 0) return;
  const bool has_inj = (inject != nullptr && inj_out != nullptr);
  if (has_inj && prev_y_f32) {
    gr_write_and_norm_kernel<true, true><<<T, kGrThreads, 0, stream>>>(
        X, prev_inj, prev_y, hc_norm, inject, T, hidden, streams, rms_eps, Xn_out, inj_out);
  } else if (has_inj && !prev_y_f32) {
    gr_write_and_norm_kernel<true, false><<<T, kGrThreads, 0, stream>>>(
        X, prev_inj, prev_y, hc_norm, inject, T, hidden, streams, rms_eps, Xn_out, inj_out);
  } else if (!has_inj && prev_y_f32) {
    gr_write_and_norm_kernel<false, true><<<T, kGrThreads, 0, stream>>>(
        X, prev_inj, prev_y, hc_norm, nullptr, T, hidden, streams, rms_eps, Xn_out, nullptr);
  } else {
    gr_write_and_norm_kernel<false, false><<<T, kGrThreads, 0, stream>>>(
        X, prev_inj, prev_y, hc_norm, nullptr, T, hidden, streams, rms_eps, Xn_out, nullptr);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_write_steer(float* X, const float* inj, const void* y, bool y_f32,
                    const float* steer_vec, const float* scale_dev, std::int32_t T,
                    std::int32_t hidden, std::int32_t streams, cudaStream_t stream) {
  if (T <= 0 || streams <= 0) return;
  const dim3 grid(T, streams);
  if (y_f32) {
    gr_write_steer_kernel<true><<<grid, kGrThreads, 0, stream>>>(
        X, inj, y, steer_vec, scale_dev, T, hidden, streams);
  } else {
    gr_write_steer_kernel<false><<<grid, kGrThreads, 0, stream>>>(
        X, inj, y, steer_vec, scale_dev, T, hidden, streams);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

__global__ void gr_capture_tap_kernel(const float* __restrict__ X, int T, int hidden, int streams,
                                      __nv_bfloat16* __restrict__ tap_out) {
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  const float* xt = X + static_cast<std::int64_t>(T - 1) * streams * hidden + d;
  float sum = 0.f;
  for (int s = 0; s < streams; ++s) {
    sum += xt[static_cast<std::int64_t>(s) * hidden];
  }
  tap_out[d] = __float2bfloat16_rn(sum / static_cast<float>(streams));
}

__global__ void gr_capture_all_tokens_mix_kernel(const float* __restrict__ X, int T, int hidden,
                                                 int streams,
                                                 __nv_bfloat16* __restrict__ mix_out) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(T) * hidden;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / hidden);
  const int d = static_cast<int>(idx % hidden);
  const float* xt = X + static_cast<std::int64_t>(t) * streams * hidden + d;
  float sum = 0.f;
  for (int s = 0; s < streams; ++s) {
    sum += xt[static_cast<std::int64_t>(s) * hidden];
  }
  mix_out[idx] = __float2bfloat16_rn(sum / static_cast<float>(streams));
}

__global__ void gr_stream_rms_kernel(const float* __restrict__ X, int T, int hidden, int streams,
                                     float* __restrict__ stream_rms_out) {
  __shared__ float smem[kGrWarps];
  const int s = blockIdx.x;
  if (s >= streams) return;
  const float* xs =
      X + (static_cast<std::int64_t>(T - 1) * streams + s) * static_cast<std::int64_t>(hidden);
  float ss = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    const float v = xs[d];
    ss = fmaf(v, v, ss);
  }
  const float tot = block_sum_f(ss, smem);
  if (threadIdx.x == 0) {
    stream_rms_out[s] = sqrtf(tot / static_cast<float>(hidden));
  }
}

// Exact RMS-relative steering hook (CUDA-graph hot-swappable).
//   *scale_dev == 0.0f: no-op
//   *scale_dev >  0.0f: norm-preserving spherical (X' = X + r0 * v, then renorm to r0)
//   *scale_dev <  0.0f: exact Off Policy RMS-matched additive (X += r0 * v)
__global__ void __launch_bounds__(kGrThreads)
    gr_apply_steering_kernel(float* __restrict__ X, const float* __restrict__ steer_vec,
                             const float* __restrict__ scale_dev, int T, int hidden, int streams) {
  const float mode = *scale_dev;
  if (mode == 0.0f) return;
  __shared__ float smem[kGrWarps];
  const int t = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (t >= T || s >= streams) return;

  float* xs = X + (static_cast<std::int64_t>(t) * streams + s) * static_cast<std::int64_t>(hidden);
  const float* vs = steer_vec + static_cast<std::int64_t>(s) * static_cast<std::int64_t>(hidden);

  // 1. Measure pre-steering stream RMS r0.
  float ss0 = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    const float v = xs[d];
    ss0 = fmaf(v, v, ss0);
  }
  const float r0 = sqrtf(block_sum_f(ss0, smem) / static_cast<float>(hidden) + 1e-12f);

  // 2. Apply RMS-relative perturbation.
  if (mode < 0.0f) {
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      xs[d] = fmaf(r0, vs[d], xs[d]);
    }
    return;
  }

  float ss1 = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    const float xn = fmaf(r0, vs[d], xs[d]);
    xs[d] = xn;
    ss1 = fmaf(xn, xn, ss1);
  }
  const float r1 = sqrtf(block_sum_f(ss1, smem) / static_cast<float>(hidden) + 1e-12f);

  // 3. Exact hypersphere projection back to original RMS r0.
  const float renorm = r0 / r1;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    xs[d] *= renorm;
  }
}

// Recurrent middle-block loop bridge Stage 1: bottleneck down-projection z = silu(w_down @ [n_in, n_out]).
__global__ void __launch_bounds__(kGrThreads)
    gr_loop_gate_down_kernel(const float* __restrict__ X_entry, const float* __restrict__ X_exit,
                             const std::int32_t* __restrict__ gate_active_dev,
                             const float* __restrict__ w_down, float* __restrict__ z_out,
                             int T, int hidden, int streams, int rank) {
  if (*gate_active_dev == 0) return;
  __shared__ float smem[kGrWarps];
  const int t = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (t >= T || r >= rank) return;

  const float* xin = X_entry + static_cast<std::int64_t>(t) * streams * hidden;
  const float* xout = X_exit + static_cast<std::int64_t>(t) * streams * hidden;
  const float inv_s = 1.0f / static_cast<float>(streams);

  // Compute RMS of stream-averaged X_entry and X_exit.
  float ss_in = 0.f, ss_out = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    float mi = 0.f, mo = 0.f;
    for (int s = 0; s < streams; ++s) {
      mi += xin[static_cast<std::int64_t>(s) * hidden + d];
      mo += xout[static_cast<std::int64_t>(s) * hidden + d];
    }
    mi *= inv_s;
    mo *= inv_s;
    ss_in = fmaf(mi, mi, ss_in);
    ss_out = fmaf(mo, mo, ss_out);
  }
  const float inv_rin = rsqrtf(block_sum_f(ss_in, smem) / static_cast<float>(hidden) + 1e-6f);
  const float inv_rout = rsqrtf(block_sum_f(ss_out, smem) / static_cast<float>(hidden) + 1e-6f);

  const float* wd = w_down + static_cast<std::int64_t>(r) * (2 * hidden);
  float dot = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    float mi = 0.f, mo = 0.f;
    for (int s = 0; s < streams; ++s) {
      mi += xin[static_cast<std::int64_t>(s) * hidden + d];
      mo += xout[static_cast<std::int64_t>(s) * hidden + d];
    }
    dot = fmaf(wd[d], (mi * inv_s) * inv_rin, dot);
    dot = fmaf(wd[hidden + d], (mo * inv_s) * inv_rout, dot);
  }
  const float tot = block_sum_f(dot, smem);
  if (threadIdx.x == 0) {
    z_out[static_cast<std::int64_t>(t) * rank + r] = silu_f(tot);
  }
}

// Recurrent middle-block loop bridge Stage 2: per-stream RMS-matched blend + cross-stream mix + tanh gate.
__global__ void __launch_bounds__(kGrThreads)
    gr_loop_bridge_mix_kernel(const float* __restrict__ X_entry, float* __restrict__ X_exit_inout,
                              const float* __restrict__ beta_dev,
                              const std::int32_t* __restrict__ gate_active_dev,
                              const float* __restrict__ gate_params,
                              const float* __restrict__ z_in, int T, int hidden, int streams,
                              int rank) {
  __shared__ float smem[kGrWarps];
  __shared__ float sr_in[8];
  __shared__ float sr_out[8];
  __shared__ float s_alpha[8];
  __shared__ float s_mix[64];
  __shared__ float s_z[64];

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;

  const bool use_gate = (gate_active_dev != nullptr && *gate_active_dev != 0 &&
                         gate_params != nullptr && z_in != nullptr);
  const float beta = (beta_dev != nullptr) ? *beta_dev : 0.0f;

  const float* xin = X_entry + static_cast<std::int64_t>(t) * streams * hidden;
  float* xout = X_exit_inout + static_cast<std::int64_t>(t) * streams * hidden;

  // 1. Measure per-stream RMS of X_entry and X_exit.
  for (int s = 0; s < streams; ++s) {
    float ssi = 0.f, sso = 0.f;
    const float* xi = xin + static_cast<std::int64_t>(s) * hidden;
    const float* xo = xout + static_cast<std::int64_t>(s) * hidden;
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      const float vi = xi[d], vo = xo[d];
      ssi = fmaf(vi, vi, ssi);
      sso = fmaf(vo, vo, sso);
    }
    const float ti = block_sum_f(ssi, smem);
    const float to = block_sum_f(sso, smem);
    if (threadIdx.x == 0) {
      sr_in[s] = sqrtf(ti / static_cast<float>(hidden) + 1e-12f);
      sr_out[s] = sqrtf(to / static_cast<float>(hidden) + 1e-12f);
    }
  }
  if (threadIdx.x < streams) {
    s_alpha[threadIdx.x] = use_gate ? gate_params[threadIdx.x] : beta;
  }
  if (threadIdx.x < streams * streams) {
    s_mix[threadIdx.x] = use_gate ? gate_params[streams + threadIdx.x] : 0.0f;
  }
  if (use_gate && threadIdx.x < rank && rank <= 64) {
    s_z[threadIdx.x] = z_in[static_cast<std::int64_t>(t) * rank + threadIdx.x];
  }
  __syncthreads();

  const std::int64_t SH = static_cast<std::int64_t>(streams) * hidden;
  const float* w_up = use_gate ? (gate_params + streams + streams * streams +
                                  static_cast<std::int64_t>(rank) * (2 * hidden))
                               : nullptr;

  // 2. Compute new streams into registers first (so cross-stream reads of xout never alias writes!).
  for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
    float xo_d[8];
    for (int s = 0; s < streams; ++s) xo_d[s] = xout[static_cast<std::int64_t>(s) * hidden + d];

    for (int s = 0; s < streams; ++s) {
      const float a = s_alpha[s];
      float acc = (1.0f - a) * xin[static_cast<std::int64_t>(s) * hidden + d];
      for (int sp = 0; sp < streams; ++sp) {
        const float coeff = ((sp == s) ? a : 0.0f) + s_mix[s * streams + sp];
        if (coeff != 0.0f) {
          acc = fmaf(coeff * (sr_in[s] / sr_out[sp]), xo_d[sp], acc);
        }
      }
      if (use_gate) {
        float g = 0.f;
        const std::int64_t col = static_cast<std::int64_t>(s) * hidden + d;
        for (int r = 0; r < rank; ++r) {
          g = fmaf(w_up[static_cast<std::int64_t>(r) * SH + col], s_z[r], g);
        }
        acc = fmaf(sr_in[s], tanhf(g), acc);
      }
      xout[static_cast<std::int64_t>(s) * hidden + d] = acc;
    }
  }
}

void gr_capture_tap(const float* X, std::int32_t T, std::int32_t hidden, std::int32_t streams,
                    __nv_bfloat16* tap_out, float* stream_rms_out, cudaStream_t stream) {
  if (T <= 0) return;
  if (tap_out != nullptr) {
    gr_capture_tap_kernel<<<(hidden + 255) / 256, 256, 0, stream>>>(X, T, hidden, streams, tap_out);
  }
  if (stream_rms_out != nullptr) {
    gr_stream_rms_kernel<<<streams, kGrThreads, 0, stream>>>(X, T, hidden, streams, stream_rms_out);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_capture_all_tokens_mix(const float* X, std::int32_t T, std::int32_t hidden,
                               std::int32_t streams, __nv_bfloat16* mix_out, cudaStream_t stream) {
  if (T <= 0 || mix_out == nullptr) return;
  const std::int64_t total = static_cast<std::int64_t>(T) * hidden;
  gr_capture_all_tokens_mix_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      X, T, hidden, streams, mix_out);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

// Single-block per-stream RMS-matched residual patch for Patchscopes / SelfIE peak decoding.
// Matches each of the `streams` live residual streams' RMS norm so patching never causes norm shock.
__global__ void gr_patch_rms_matched_kernel(float* __restrict__ X,
                                            const float* __restrict__ unit_vec,
                                            std::int32_t tok_slot, std::int32_t hidden,
                                            std::int32_t streams, float scale, float blend) {
  __shared__ float smem[kGrThreads];
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t tok_base =
      static_cast<std::int64_t>(tok_slot) * static_cast<std::int64_t>(streams) * hidden;
  for (int s = 0; s < streams; ++s) {
    float* st = X + tok_base + static_cast<std::int64_t>(s) * hidden;
    float local_sq = 0.0f;
    for (int d = tid; d < hidden; d += kGrThreads) {
      const float v = st[d];
      local_sq = fmaf(v, v, local_sq);
    }
    smem[tid] = local_sq;
    __syncthreads();
    for (int stride = kGrThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float rms = sqrtf(smem[0] / static_cast<float>(hidden) + 1e-6f);
    const float gain = rms * scale;
    const float keep = 1.0f - blend;
    for (int d = tid; d < hidden; d += kGrThreads) {
      st[d] = keep * st[d] + blend * (unit_vec[d] * gain);
    }
    __syncthreads();
  }
}

// CUDA-graph-capturable per-token, per-stream orthogonal directional ablation:
//   For each active ablated unit-L2 direction u_k (bit k set in *layer_mask_dev):
//     dot = <X[t, s], u_k>
//     if (dot > 0) X[t, s] -= beta_k * dot * u_k
// Leaves unrelated activations (dot <= 0) completely untouched and exits in 1 read when inactive.
__global__ void __launch_bounds__(kGrThreads)
    gr_ablate_dirs_kernel(float* __restrict__ X, const float* __restrict__ ablate_vecs,
                          const float* __restrict__ ablate_betas,
                          const std::uint32_t* __restrict__ ablate_smasks,
                          const std::uint32_t* __restrict__ layer_mask_dev, int T, int hidden,
                          int streams, int max_dirs) {
  const std::uint32_t lmask = *layer_mask_dev;
  if (lmask == 0u) return;
  const int t = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (t >= T || s >= streams) return;

  __shared__ float smem[kGrWarps];
  float* st = X + (static_cast<std::int64_t>(t) * streams + s) * static_cast<std::int64_t>(hidden);

  std::uint32_t rem = lmask;
  while (rem != 0u) {
    const int k = __ffs(static_cast<int>(rem)) - 1;
    rem &= (rem - 1u);
    if (k < 0 || k >= max_dirs) break;
    if (((ablate_smasks[k] >> s) & 1u) == 0u) continue;
    const float beta = ablate_betas[k];
    if (beta <= 0.0f) continue;
    const float* u = ablate_vecs + static_cast<std::int64_t>(k) * hidden;
    float local_dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
      local_dot = fmaf(st[d], u[d], local_dot);
    }
    const float dot = block_sum_f(local_dot, smem);
    if (dot > 0.0f) {
      const float sub = beta * dot;
      for (int d = threadIdx.x; d < hidden; d += kGrThreads) {
        st[d] -= sub * u[d];
      }
    }
  }
}

void gr_apply_steering(float* X, const float* steer_vec, const float* scale_dev, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, cudaStream_t stream) {
  if (T <= 0 || steer_vec == nullptr || scale_dev == nullptr) return;
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(streams));
  gr_apply_steering_kernel<<<grid, kGrThreads, 0, stream>>>(X, steer_vec, scale_dev, T, hidden,
                                                            streams);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

__global__ void gr_patch_additive_kernel(float* __restrict__ X,
                                         const float* __restrict__ delta_vec,
                                         std::int32_t tok_slot, std::int32_t hidden,
                                         std::int32_t streams, float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t tok_base =
      static_cast<std::int64_t>(tok_slot) * static_cast<std::int64_t>(streams) * hidden;
  for (int s = 0; s < streams; ++s) {
    float* st = X + tok_base + static_cast<std::int64_t>(s) * hidden;
    for (int d = tid; d < hidden; d += kGrThreads) {
      st[d] = fmaf(scale, delta_vec[d], st[d]);
    }
  }
}

__global__ void gr_patch_ablate_slot_kernel(float* __restrict__ X,
                                            const float* __restrict__ unit_vec,
                                            std::int32_t tok_slot, std::int32_t hidden,
                                            std::int32_t streams, float scale) {
  __shared__ float s_buf[kGrThreads];
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t tok_base =
      static_cast<std::int64_t>(tok_slot) * static_cast<std::int64_t>(streams) * hidden;
  for (int s = 0; s < streams; ++s) {
    float* st = X + tok_base + static_cast<std::int64_t>(s) * hidden;
    float acc = 0.0f;
    for (int d = tid; d < hidden; d += kGrThreads) {
      acc += st[d] * unit_vec[d];
    }
    s_buf[tid] = acc;
    __syncthreads();
    for (int stride = kGrThreads >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) s_buf[tid] += s_buf[tid + stride];
      __syncthreads();
    }
    const float dot = s_buf[0];
    if (dot > 0.0f) {
      const float coef = scale * dot;
      for (int d = tid; d < hidden; d += kGrThreads) {
        st[d] -= coef * unit_vec[d];
      }
    }
    __syncthreads();
  }
}

void gr_patch_rms_matched(float* X, const float* unit_vec, std::int32_t tok_slot, std::int32_t T,
                          std::int32_t hidden, std::int32_t streams, float scale, float blend,
                          cudaStream_t stream) {
  if (T <= 0 || X == nullptr || unit_vec == nullptr || tok_slot < 0 || tok_slot >= T) return;
  gr_patch_rms_matched_kernel<<<1, kGrThreads, 0, stream>>>(X, unit_vec, tok_slot, hidden, streams,
                                                            scale, blend);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_patch_additive(float* X, const float* delta_vec, std::int32_t tok_slot, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, float scale,
                       cudaStream_t stream) {
  if (T <= 0 || X == nullptr || delta_vec == nullptr || tok_slot < 0 || tok_slot >= T) return;
  gr_patch_additive_kernel<<<1, kGrThreads, 0, stream>>>(X, delta_vec, tok_slot, hidden, streams,
                                                         scale);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_patch_ablate_slot(float* X, const float* unit_vec, std::int32_t tok_slot, std::int32_t T,
                          std::int32_t hidden, std::int32_t streams, float scale,
                          cudaStream_t stream) {
  if (T <= 0 || X == nullptr || unit_vec == nullptr || tok_slot < 0 || tok_slot >= T) return;
  gr_patch_ablate_slot_kernel<<<1, kGrThreads, 0, stream>>>(X, unit_vec, tok_slot, hidden, streams,
                                                            scale);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_ablate_dirs(float* X, const float* ablate_vecs, const float* ablate_betas,
                    const std::uint32_t* ablate_smasks, const std::uint32_t* layer_mask_dev,
                    std::int32_t T, std::int32_t hidden, std::int32_t streams,
                    std::int32_t max_dirs, cudaStream_t stream) {
  if (T <= 0 || X == nullptr || ablate_vecs == nullptr || ablate_betas == nullptr ||
      ablate_smasks == nullptr || layer_mask_dev == nullptr || max_dirs <= 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(streams));
  gr_ablate_dirs_kernel<<<grid, kGrThreads, 0, stream>>>(
      X, ablate_vecs, ablate_betas, ablate_smasks, layer_mask_dev, T, hidden, streams, max_dirs);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gr_loop_bridge(const float* X_entry, float* X_exit_inout, const float* beta_dev,
                    const std::int32_t* gate_active_dev, const float* gate_params, float* gate_z_ws,
                    std::int32_t T, std::int32_t hidden, std::int32_t streams, std::int32_t rank,
                    cudaStream_t stream) {
  if (T <= 0) return;
  if (gate_active_dev != nullptr && gate_params != nullptr && gate_z_ws != nullptr && rank > 0) {
    const float* w_down = gate_params + streams + streams * streams;
    const dim3 g_down(static_cast<unsigned int>(T), static_cast<unsigned int>(rank));
    gr_loop_gate_down_kernel<<<g_down, kGrThreads, 0, stream>>>(
        X_entry, X_exit_inout, gate_active_dev, w_down, gate_z_ws, T, hidden, streams, rank);
    QWUNNER_CUDA_CHECK(cudaGetLastError());
  }
  gr_loop_bridge_mix_kernel<<<static_cast<unsigned int>(T), kGrThreads, 0, stream>>>(
      X_entry, X_exit_inout, beta_dev, gate_active_dev, gate_params, gate_z_ws, T, hidden, streams,
      rank);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kGrCbMaxRank = 64;
constexpr int kGrCbMaxRegs = 32;

__global__ void __launch_bounds__(kGrThreads) gr_control_brane_kernel(
    float* __restrict__ X, int hidden, int streams, int rank, bool nonlinear,
    const float* __restrict__ d_mu, const float* __restrict__ d_A, const float* __restrict__ d_c,
    const float* __restrict__ d_B_T, const float* __restrict__ d_bias,
    const float* __restrict__ d_gate_w, float gate_b, const float* __restrict__ d_global_scale,
    float layer_scale, float max_rms_ratio) {
  const float g_scale = d_global_scale ? (*d_global_scale) : 1.0f;
  const float total_scale = g_scale * layer_scale;
  if (fabsf(total_scale) < 1e-7f) return;

  const int t = static_cast<int>(blockIdx.x);
  float* xt = X + static_cast<std::int64_t>(t) * streams * hidden;
  const float inv_s = 1.0f / static_cast<float>(streams);

  __shared__ float smem[kGrWarps];
  __shared__ float s_u[kGrCbMaxRank];

  const int eff_rank = (rank < 0) ? 0 : (rank > kGrCbMaxRank ? kGrCbMaxRank : rank);
  float h_reg[kGrCbMaxRegs];
  float h_hat[kGrCbMaxRegs];
  float d_reg[kGrCbMaxRegs];

  // 1. Compute stream-averaged residual (matches W_PK / extract_residuals exactly!) and its RMS
  float ss_h = 0.0f;
  int n_regs = 0;
  for (int d = threadIdx.x; d < hidden && n_regs < kGrCbMaxRegs; d += kGrThreads, ++n_regs) {
    float v = 0.0f;
    for (int s = 0; s < streams; ++s) {
      v += xt[static_cast<std::int64_t>(s) * hidden + d];
    }
    v *= inv_s;
    h_reg[n_regs] = v;
    ss_h = fmaf(v, v, ss_h);
  }
  const float r_h = sqrtf(block_sum_f(ss_h, smem) / static_cast<float>(hidden) + 1e-8f);
  const float inv_rh = 1.0f / r_h;

  for (int k = 0; k < n_regs; ++k) {
    const int d = threadIdx.x + k * kGrThreads;
    h_hat[k] = (d_mu ? (h_reg[k] - d_mu[d]) : h_reg[k]) * inv_rh;
  }

  // 2. Project h_hat into rank-R Control-Brane subspace
  for (int r = 0; r < eff_rank; ++r) {
    const float* ar = d_A + static_cast<std::int64_t>(r) * hidden;
    float acc = 0.0f;
    for (int k = 0; k < n_regs; ++k) {
      const int d = threadIdx.x + k * kGrThreads;
      acc = fmaf(ar[d], h_hat[k], acc);
    }
    const float dot = block_sum_f(acc, smem);
    if (threadIdx.x == 0) {
      float u = (d_c ? d_c[r] : 0.0f) + dot;
      if (nonlinear) u = u / (1.0f + expf(-u));
      s_u[r] = u;
    }
    __syncthreads();
  }

  // 3. Optional state-dependent failure-basin gate g(h_hat)
  float gate = 1.0f;
  if (d_gate_w != nullptr) {
    float g_acc = 0.0f;
    for (int k = 0; k < n_regs; ++k) {
      const int d = threadIdx.x + k * kGrThreads;
      g_acc = fmaf(d_gate_w[d], h_hat[k], g_acc);
    }
    const float g_logit = block_sum_f(g_acc, smem) + gate_b;
    gate = 1.0f / (1.0f + expf(-g_logit));
  }

  // 4. Lift back from 256D brane to residual space and apply RMS-clamped delta across all GR streams
  float ss_d = 0.0f;
  for (int k = 0; k < n_regs; ++k) {
    const int d = threadIdx.x + k * kGrThreads;
    float dv = d_bias ? d_bias[d] : 0.0f;
    for (int r = 0; r < eff_rank; ++r) {
      dv = fmaf(s_u[r], d_B_T[static_cast<std::int64_t>(r) * hidden + d], dv);
    }
    d_reg[k] = dv;
    ss_d = fmaf(dv, dv, ss_d);
  }
  const float rms_d = sqrtf(block_sum_f(ss_d, smem) / static_cast<float>(hidden) + 1e-12f);
  const float clamp =
      (max_rms_ratio > 0.0f && rms_d > max_rms_ratio) ? (max_rms_ratio / rms_d) : 1.0f;
  const float base_eff = total_scale * gate * clamp;

  for (int s = 0; s < streams; ++s) {
    float* xs = xt + static_cast<std::int64_t>(s) * hidden;
    float ss_s = 0.0f;
    for (int k = 0; k < n_regs; ++k) {
      const int d = threadIdx.x + k * kGrThreads;
      const float sv = xs[d];
      ss_s = fmaf(sv, sv, ss_s);
    }
    const float r_s = sqrtf(block_sum_f(ss_s, smem) / static_cast<float>(hidden) + 1e-8f);
    const float eff_s = base_eff * r_s;
    for (int k = 0; k < n_regs; ++k) {
      const int d = threadIdx.x + k * kGrThreads;
      xs[d] = fmaf(eff_s, d_reg[k], xs[d]);
    }
  }
}

}  // namespace

void gr_apply_control_brane(float* X, std::int32_t T, std::int32_t hidden, std::int32_t streams,
                            std::int32_t rank, bool nonlinear, const float* d_mu, const float* d_A,
                            const float* d_c, const float* d_B_T, const float* d_bias,
                            const float* d_gate_w, float gate_b, const float* d_global_scale,
                            float layer_scale, float max_rms_ratio, cudaStream_t stream) {
  if (T <= 0 || hidden <= 0 || streams <= 0 || X == nullptr || fabsf(layer_scale) < 1e-7f) return;
  gr_control_brane_kernel<<<static_cast<unsigned int>(T), kGrThreads, 0, stream>>>(
      X, hidden, streams, rank, nonlinear, d_mu, d_A, d_c, d_B_T, d_bias, d_gate_w, gate_b,
      d_global_scale, layer_scale, max_rms_ratio);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwunner::kernels
