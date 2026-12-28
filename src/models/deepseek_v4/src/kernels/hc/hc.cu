#include "kernels/hc/hc.h"

#include <cmath>
#include <cstdint>

#include "core/cuda_check.h"

namespace whalord::kernels {

namespace {

__device__ __forceinline__ float sigmoidf_exact(float v) {
  return 1.0f / (1.0f + expf(-v));
}

constexpr int kHcSplit = 4;  // 24 x 4 = 96 CTAs/token -> lights up primary GPU's 128 SMs!

// Stage 1 (Multi-CTA across SMs): 96 CTAs per token (4 K-splits per row of hc_fn [24, 4*D]).
// Row 0 CTAs also compute sum(x^2) partials for RMS normalization in the same pass!
__global__ void hc_mixes_proj_f32_kernel(
    const float* __restrict__ x_streams,
    const float* __restrict__ hc_fn,
    float* __restrict__ mix_part,   // [B, 24, kHcSplit]
    float* __restrict__ x_sq_part,  // [B, kHcSplit]
    int B,
    int D) {
  const int r = static_cast<int>(blockIdx.x);  // 0..23
  const int s = static_cast<int>(blockIdx.y);  // 0..kHcSplit-1
  const int b = static_cast<int>(blockIdx.z);
  if (b >= B || r >= 24 || s >= kHcSplit) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hc_dim = 4 * D;
  const int hc_dim4 = hc_dim >> 2;
  const int chunk = (hc_dim4 + kHcSplit - 1) / kHcSplit;
  const int i_begin = s * chunk;
  const int i_end = (i_begin + chunk < hc_dim4) ? (i_begin + chunk) : hc_dim4;

  const float4* x4 = reinterpret_cast<const float4*>(
      x_streams + static_cast<std::size_t>(b) * static_cast<std::size_t>(hc_dim));
  const float4* fn4 = reinterpret_cast<const float4*>(
      hc_fn + static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_dim));

  float dot = 0.0f;
  float sq = 0.0f;
  if (r == 0) {
    for (int i = i_begin + tid; i < i_end; i += 256) {
      const float4 xv = x4[i];
      const float4 fv = fn4[i];
      dot = fmaf(xv.x, fv.x, dot);
      dot = fmaf(xv.y, fv.y, dot);
      dot = fmaf(xv.z, fv.z, dot);
      dot = fmaf(xv.w, fv.w, dot);
      sq = fmaf(xv.x, xv.x, sq);
      sq = fmaf(xv.y, xv.y, sq);
      sq = fmaf(xv.z, xv.z, sq);
      sq = fmaf(xv.w, xv.w, sq);
    }
  } else {
    for (int i = i_begin + tid; i < i_end; i += 256) {
      const float4 xv = x4[i];
      const float4 fv = fn4[i];
      dot = fmaf(xv.x, fv.x, dot);
      dot = fmaf(xv.y, fv.y, dot);
      dot = fmaf(xv.z, fv.z, dot);
      dot = fmaf(xv.w, fv.w, dot);
    }
  }

  __shared__ float sm_d[8];
  __shared__ float sm_s[8];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (r == 0) sq += __shfl_down_sync(0xffffffffu, sq, off);
  }
  if (lane == 0) {
    sm_d[warp] = dot;
    if (r == 0) sm_s[warp] = sq;
  }
  __syncthreads();

  if (tid == 0) {
    float td = 0.0f, ts = 0.0f;
    for (int w = 0; w < 8; ++w) {
      td += sm_d[w];
      if (r == 0) ts += sm_s[w];
    }
    mix_part[(static_cast<std::size_t>(b) * 24 + r) * kHcSplit + s] = td;
    if (r == 0) x_sq_part[static_cast<std::size_t>(b) * kHcSplit + s] = ts;
  }
}

// Stage 2: 16-lane warp-parallel reduction of 4 K-splits + Exact 20-iter Sinkhorn on [B, 24].
__global__ void hc_sinkhorn_finish_f32_kernel(
    const float* __restrict__ mix_part,
    const float* __restrict__ x_sq_part,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int B,
    int D,
    int sinkhorn_iters,
    float hc_eps,
    float norm_eps) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int lane = static_cast<int>(threadIdx.x);

  const float* sqp = x_sq_part + static_cast<std::size_t>(b) * kHcSplit;
  const float x_sq_tot = (sqp[0] + sqp[1]) + (sqp[2] + sqp[3]);
  const float rsq = rsqrtf(x_sq_tot / static_cast<float>(4 * D) + norm_eps);
  const float* mp = mix_part + static_cast<std::size_t>(b) * 24 * kHcSplit;

  // Lanes 0..3 compute pre_out, lanes 4..7 compute post_out in parallel!
  if (lane < 4) {
    const float* rp = mp + lane * kHcSplit;
    const float m = (rp[0] + rp[1]) + (rp[2] + rp[3]);
    pre_out[static_cast<std::size_t>(b) * 4 + lane] =
        sigmoidf_exact((m * rsq) * hc_scale[0] + hc_base[lane]) + hc_eps;
  } else if (lane < 8) {
    const float* rp = mp + lane * kHcSplit;
    const float m = (rp[0] + rp[1]) + (rp[2] + rp[3]);
    post_out[static_cast<std::size_t>(b) * 4 + (lane - 4)] =
        2.0f * sigmoidf_exact((m * rsq) * hc_scale[1] + hc_base[lane]);
  }

  // Lanes 0..15 hold c[j][k] (j = lane >> 2, k = lane & 3) and run all 20 Sinkhorn iters in parallel via warp shuffles!
  const unsigned mask16 = 0x0000FFFFu;
  if (lane < 16) {
    const int idx = 8 + lane;
    const float* rp = mp + idx * kHcSplit;
    const float m = (rp[0] + rp[1]) + (rp[2] + rp[3]);
    float v = (m * rsq) * hc_scale[2] + hc_base[idx];

    // Row-wise softmax across lanes [4*j .. 4*j+3] (bits 0, 1)
    float rmax = v;
    rmax = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 2));
    v = expf(v - rmax);
    float rsum = v;
    rsum += __shfl_xor_sync(mask16, rsum, 1);
    rsum += __shfl_xor_sync(mask16, rsum, 2);
    v = v * __frcp_rn(rsum) + hc_eps;

    // Initial column normalization across lanes [k, k+4, k+8, k+12] (bits 2, 3)
    float csum = v;
    csum += __shfl_xor_sync(mask16, csum, 4);
    csum += __shfl_xor_sync(mask16, csum, 8);
    v *= __frcp_rn(csum + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
      float rs = v;
      rs += __shfl_xor_sync(mask16, rs, 1);
      rs += __shfl_xor_sync(mask16, rs, 2);
      v *= __frcp_rn(rs + hc_eps);

      float cs = v;
      cs += __shfl_xor_sync(mask16, cs, 4);
      cs += __shfl_xor_sync(mask16, cs, 8);
      v *= __frcp_rn(cs + hc_eps);
    }
    comb_out[static_cast<std::size_t>(b) * 16 + lane] = v;
  }
}

__global__ void hc_pre_f32_kernel(
    const float* __restrict__ x_streams,
    const float* __restrict__ pre,
    float* __restrict__ y_out,
    int B,
    int D) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;
  const float* x = x_streams + static_cast<std::size_t>(b) * 4ULL * static_cast<std::size_t>(D);
  const float* p = pre + static_cast<std::size_t>(b) * 4ULL;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  if ((D & 3) == 0) {
    const int d4 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int n4 = D >> 2;
    if (d4 >= n4) return;
    const float4* x0 = reinterpret_cast<const float4*>(x + 0 * D);
    const float4* x1 = reinterpret_cast<const float4*>(x + 1 * D);
    const float4* x2 = reinterpret_cast<const float4*>(x + 2 * D);
    const float4* x3 = reinterpret_cast<const float4*>(x + 3 * D);
    const float4 v0 = x0[d4], v1 = x1[d4], v2 = x2[d4], v3 = x3[d4];
    float4* out4 = reinterpret_cast<float4*>(y_out + static_cast<std::size_t>(b) * static_cast<std::size_t>(D));
    out4[d4] = make_float4(
        fmaf(p0, v0.x, fmaf(p1, v1.x, fmaf(p2, v2.x, p3 * v3.x))),
        fmaf(p0, v0.y, fmaf(p1, v1.y, fmaf(p2, v2.y, p3 * v3.y))),
        fmaf(p0, v0.z, fmaf(p1, v1.z, fmaf(p2, v2.z, p3 * v3.z))),
        fmaf(p0, v0.w, fmaf(p1, v1.w, fmaf(p2, v2.w, p3 * v3.w))));
    return;
  }
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  y_out[static_cast<std::size_t>(b) * static_cast<std::size_t>(D) + d] =
      p0 * x[0 * D + d] + p1 * x[1 * D + d] + p2 * x[2 * D + d] + p3 * x[3 * D + d];
}

__global__ void hc_post_f32_kernel(
    const float* __restrict__ x_sublayer,
    const float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ y_streams,
    int B,
    int D) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;
  const float* res = residual + static_cast<std::size_t>(b) * 4ULL * static_cast<std::size_t>(D);
  const float* po = post + static_cast<std::size_t>(b) * 4ULL;
  const float* cm = comb + static_cast<std::size_t>(b) * 16ULL;
  float* out = y_streams + static_cast<std::size_t>(b) * 4ULL * static_cast<std::size_t>(D);

  if ((D & 3) == 0) {
    const int d4 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int n4 = D >> 2;
    if (d4 >= n4) return;
    const float4 xd = reinterpret_cast<const float4*>(
        x_sublayer + static_cast<std::size_t>(b) * static_cast<std::size_t>(D))[d4];
    const float4 r0 = reinterpret_cast<const float4*>(res + 0 * D)[d4];
    const float4 r1 = reinterpret_cast<const float4*>(res + 1 * D)[d4];
    const float4 r2 = reinterpret_cast<const float4*>(res + 2 * D)[d4];
    const float4 r3 = reinterpret_cast<const float4*>(res + 3 * D)[d4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float c0 = cm[0 * 4 + i], c1 = cm[1 * 4 + i], c2 = cm[2 * 4 + i], c3 = cm[3 * 4 + i];
      const float pi = po[i];
      float4* o4 = reinterpret_cast<float4*>(out + i * D);
      o4[d4] = make_float4(
          fmaf(pi, xd.x, fmaf(c0, r0.x, fmaf(c1, r1.x, fmaf(c2, r2.x, c3 * r3.x)))),
          fmaf(pi, xd.y, fmaf(c0, r0.y, fmaf(c1, r1.y, fmaf(c2, r2.y, c3 * r3.y)))),
          fmaf(pi, xd.z, fmaf(c0, r0.z, fmaf(c1, r1.z, fmaf(c2, r2.z, c3 * r3.z)))),
          fmaf(pi, xd.w, fmaf(c0, r0.w, fmaf(c1, r1.w, fmaf(c2, r2.w, c3 * r3.w)))));
    }
    return;
  }

  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  const float xd = x_sublayer[static_cast<std::size_t>(b) * static_cast<std::size_t>(D) + d];
  const float r0 = res[0 * D + d];
  const float r1 = res[1 * D + d];
  const float r2 = res[2 * D + d];
  const float r3 = res[3 * D + d];

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float mixed = cm[0 * 4 + i] * r0 + cm[1 * 4 + i] * r1 + cm[2 * 4 + i] * r2 + cm[3 * 4 + i] * r3;
    out[i * D + d] = fmaf(po[i], xd, mixed);
  }
}

__global__ void hc_ablate_4stream_f32_kernel(
    float* __restrict__ h_streams,   // [B, 4, D]
    const float* __restrict__ u_hat, // [4, D] unit vectors
    float4 alphas,
    int B,
    int D,
    bool positive_only) {
  const int s = static_cast<int>(blockIdx.x);  // 0..3
  const int b = static_cast<int>(blockIdx.y);  // 0..B-1
  if (b >= B || s >= 4) return;
  const float alpha = (s == 0) ? alphas.x : (s == 1 ? alphas.y : (s == 2 ? alphas.z : alphas.w));
  if (alpha == 0.0f) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* hs = h_streams + (static_cast<std::size_t>(b) * 4ULL + static_cast<std::size_t>(s)) * static_cast<std::size_t>(D);
  const float* us = u_hat + static_cast<std::size_t>(s) * static_cast<std::size_t>(D);

  float dot = 0.0f;
  float sq = 0.0f;
  if ((D & 3) == 0) {
    const float4* h4 = reinterpret_cast<const float4*>(hs);
    const float4* u4 = reinterpret_cast<const float4*>(us);
    const int d4 = D >> 2;
    for (int i = tid; i < d4; i += 256) {
      const float4 hv = h4[i];
      const float4 uv = u4[i];
      dot = fmaf(hv.x, uv.x, dot);
      dot = fmaf(hv.y, uv.y, dot);
      dot = fmaf(hv.z, uv.z, dot);
      dot = fmaf(hv.w, uv.w, dot);
      if (positive_only) {
        sq = fmaf(hv.x, hv.x, sq);
        sq = fmaf(hv.y, hv.y, sq);
        sq = fmaf(hv.z, hv.z, sq);
        sq = fmaf(hv.w, hv.w, sq);
      }
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float hv = hs[i];
      dot = fmaf(hv, us[i], dot);
      if (positive_only) sq = fmaf(hv, hv, sq);
    }
  }

  __shared__ float sm[8];
  __shared__ float sm_sq[8];
  __shared__ float sm_scale;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (positive_only) sq += __shfl_down_sync(0xffffffffu, sq, off);
  }
  if (lane == 0) {
    sm[warp] = dot;
    if (positive_only) sm_sq[warp] = sq;
  }
  __syncthreads();
  if (tid == 0) {
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    const float tot_sq = positive_only
        ? ((sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]))
        : 0.0f;
    // DeepSeek-V4.1 BOS attention sink reaches CoordRMS ~77-160 (vs 0.13-1.2 on content tokens);
    // never ablate attention-sink tokens (CoordRMS > 10.0) so unrelated prompts stay 100% intact!
    const bool is_sink = positive_only && (tot_sq > 100.0f * static_cast<float>(D));
    sm_scale = (is_sink || (positive_only && tot <= 0.0f)) ? 0.0f : (-alpha * tot);
  }
  __syncthreads();
  const float sc = sm_scale;
  if (sc == 0.0f) return;

  if ((D & 3) == 0) {
    float4* h4 = reinterpret_cast<float4*>(hs);
    const float4* u4 = reinterpret_cast<const float4*>(us);
    const int d4 = D >> 2;
    for (int i = tid; i < d4; i += 256) {
      float4 hv = h4[i];
      const float4 uv = u4[i];
      hv.x = fmaf(sc, uv.x, hv.x);
      hv.y = fmaf(sc, uv.y, hv.y);
      hv.z = fmaf(sc, uv.z, hv.z);
      hv.w = fmaf(sc, uv.w, hv.w);
      h4[i] = hv;
    }
  } else {
    for (int i = tid; i < D; i += 256) hs[i] = fmaf(sc, us[i], hs[i]);
  }
}

struct HcScratch {
  float* mix_raw = nullptr;
  float* x_sq = nullptr;
  int cap_b = 0;
  int dev_id = -1;
  std::uint64_t epoch = 0;
  ~HcScratch() {
    if (dev_id >= 0 && epoch == ::whalord::cuda_context_epoch() && (mix_raw || x_sq)) {
      int prev = 0;
      cudaGetDevice(&prev);
      cudaSetDevice(dev_id);
      if (mix_raw) cudaFree(mix_raw);
      if (x_sq) cudaFree(x_sq);
      cudaSetDevice(prev);
    }
  }
  void ensure(int B, int dev) {
    const std::uint64_t cur_epoch = ::whalord::cuda_context_epoch();
    if (epoch != cur_epoch) {
      mix_raw = nullptr;
      x_sq = nullptr;
      cap_b = 0;
      dev_id = -1;
      epoch = cur_epoch;
    }
    if (B <= cap_b && dev == dev_id) return;
    if (mix_raw) cudaFree(mix_raw);
    if (x_sq) cudaFree(x_sq);
    dev_id = dev;
    cap_b = B > 32 ? B : 32;
    WHALORD_CUDA_CHECK(cudaMalloc(&mix_raw, static_cast<std::size_t>(cap_b) * 24 * kHcSplit * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaMalloc(&x_sq, static_cast<std::size_t>(cap_b) * kHcSplit * sizeof(float)));
  }
};

HcScratch& hc_scratch(int dev) {
  thread_local HcScratch s[16];
  return s[dev & 15];
}

}  // namespace

void launch_hc_mixes_and_sinkhorn_f32(
    const float* x_streams,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,
    float* post_out,
    float* comb_out,
    int B,
    int D,
    int sinkhorn_iters,
    float hc_eps,
    float norm_eps,
    cudaStream_t stream) {
  int dev = 0;
  WHALORD_CUDA_CHECK(cudaGetDevice(&dev));
  auto& sc = hc_scratch(dev);
  sc.ensure(B, dev);
  dim3 grid(24, kHcSplit, B);
  hc_mixes_proj_f32_kernel<<<grid, 256, 0, stream>>>(x_streams, hc_fn, sc.mix_raw, sc.x_sq, B, D);
  hc_sinkhorn_finish_f32_kernel<<<B, 32, 0, stream>>>(
      sc.mix_raw, sc.x_sq, hc_scale, hc_base, pre_out, post_out, comb_out, B, D, sinkhorn_iters, hc_eps, norm_eps);
}

void launch_hc_pre_f32(
    const float* x_streams,
    const float* pre,
    float* y_out,
    int B,
    int D,
    cudaStream_t stream) {
  const int n = ((D & 3) == 0) ? (D >> 2) : D;
  dim3 grid((n + 255) / 256, B);
  hc_pre_f32_kernel<<<grid, 256, 0, stream>>>(x_streams, pre, y_out, B, D);
}

void launch_hc_post_f32(
    const float* x_sublayer,
    const float* residual,
    const float* post,
    const float* comb,
    float* y_streams,
    int B,
    int D,
    cudaStream_t stream) {
  const int n = ((D & 3) == 0) ? (D >> 2) : D;
  dim3 grid((n + 255) / 256, B);
  hc_post_f32_kernel<<<grid, 256, 0, stream>>>(x_sublayer, residual, post, comb, y_streams, B, D);
}

void launch_hc_ablate_4stream_f32(
    float* h_streams,
    const float* u_hat,
    float alpha0,
    float alpha1,
    float alpha2,
    float alpha3,
    int B,
    int D,
    cudaStream_t stream,
    bool positive_only) {
  if (B <= 0 || D <= 0) return;
  if (alpha0 == 0.0f && alpha1 == 0.0f && alpha2 == 0.0f && alpha3 == 0.0f) return;
  dim3 grid(4, B);
  hc_ablate_4stream_f32_kernel<<<grid, 256, 0, stream>>>(
      h_streams, u_hat, make_float4(alpha0, alpha1, alpha2, alpha3), B, D, positive_only);
}

}  // namespace whalord::kernels
