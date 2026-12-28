#include "kernels/moe/moe.h"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "core/cuda_check.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/mxfp4.cuh"
#include "kernels/common/paley_rht.cuh"
#include "kernels/common/rtr.cuh"

namespace whalord::kernels {

namespace {

__device__ __forceinline__ float softplusf_stable(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}

template <typename WeightT>
__device__ __forceinline__ float router_dot_smem(const WeightT* we, const float* sm_x, int D, int lane);

template <>
__device__ __forceinline__ float router_dot_smem<float>(const float* we, const float* sm_x, int D, int lane) {
  const float4* w4 = reinterpret_cast<const float4*>(we);
  const float4* x4 = reinterpret_cast<const float4*>(sm_x);
  const int d4 = D >> 2;
  float dot = 0.0f;
  for (int i = lane; i < d4; i += 32) {
    const float4 wv = w4[i], xv = x4[i];
    dot = fmaf(wv.x, xv.x, dot);
    dot = fmaf(wv.y, xv.y, dot);
    dot = fmaf(wv.z, xv.z, dot);
    dot = fmaf(wv.w, xv.w, dot);
  }
  return dot;
}

template <>
__device__ __forceinline__ float router_dot_smem<__nv_bfloat16>(const __nv_bfloat16* we, const float* sm_x, int D, int lane) {
  const uint2* w4 = reinterpret_cast<const uint2*>(we);
  const float4* x4 = reinterpret_cast<const float4*>(sm_x);
  const int d4 = D >> 2;
  float dot0 = 0.0f;
  float dot1 = 0.0f;
  for (int i = lane; i < d4; i += 32) {
    const uint2 pk = __ldg(&w4[i]);
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
    const float4 xv = x4[i];
    dot0 = fmaf(w0.x, xv.x, dot0);
    dot1 = fmaf(w0.y, xv.y, dot1);
    dot0 = fmaf(w1.x, xv.z, dot0);
    dot1 = fmaf(w1.y, xv.w, dot1);
  }
  return dot0 + dot1;
}

// Multi-CTA Router Stage 1: 48 CTAs across 128 SMs (8 warps/CTA = 1 warp/expert, shared x[D]).
template <typename WeightT, int WARPS_PER_BLOCK = 8>
__global__ void deepseek_router_scores_kernel(
    const float* __restrict__ x,
    const WeightT* __restrict__ gate_weight,
    const float* __restrict__ bias,
    const std::uint8_t* __restrict__ resident,
    float* __restrict__ scores_out,
    float* __restrict__ sel_out,
    int B,
    int D,
    int E,
    float inv_gate_temp,
    float sticky_bias) {
  extern __shared__ float sm_x[];
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(b) * static_cast<std::size_t>(D));
  float4* sm4 = reinterpret_cast<float4*>(sm_x);
  for (int i = tid; i < (D >> 2); i += kThreads) sm4[i] = x4[i];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int e = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (e >= E) return;

  const WeightT* we = gate_weight + static_cast<std::size_t>(e) * static_cast<std::size_t>(D);
  float dot = router_dot_smem(we, sm_x, D, lane);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);

  if (lane == 0) {
    const float sc = sqrtf(softplusf_stable(dot * inv_gate_temp));
    float sel = sc + (bias ? bias[e] : 0.0f);
    if (resident && sticky_bias > 0.0f && resident[e]) {
      // Tier-aware sticky bonus: full bonus for 0-copy L1 VRAM (2), 0.4x for L2 RAM (1).
      sel += (resident[e] >= 2u) ? sticky_bias : (0.4f * sticky_bias);
    }
    const std::size_t idx = static_cast<std::size_t>(b) * static_cast<std::size_t>(E) + static_cast<std::size_t>(e);
    scores_out[idx] = sc;
    sel_out[idx] = sel;
  }
}

// Multi-CTA Router Stage 2: 32-lane warp-parallel exact top-k selection + L3-miss tail gate (< 1 us!).
__device__ __forceinline__ void warp_argmax_deterministic(float& val, int& idx) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, val, off);
    const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
    if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
      val = ov;
      idx = oi;
    }
  }
}

__global__ void deepseek_router_topk_kernel(
    const float* __restrict__ scores,
    float* __restrict__ sel,
    const std::uint8_t* __restrict__ resident,
    int* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int B,
    int E,
    int topk,
    float route_scale,
    bool norm_topk_prob,
    float l3_miss_gate,
    int max_l3_per_token,
    float k0_miss_guard) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int lane = static_cast<int>(threadIdx.x);

  const float* sc_g = scores + static_cast<std::size_t>(b) * static_cast<std::size_t>(E);
  float* sl_g = sel + static_cast<std::size_t>(b) * static_cast<std::size_t>(E);
  int* out_idx = topk_indices + static_cast<std::size_t>(b) * static_cast<std::size_t>(topk);
  float* out_w = topk_weights + static_cast<std::size_t>(b) * static_cast<std::size_t>(topk);

  // Cache scores, selection logits, and residency mask in shared memory when E <= 512 (DeepSeek-V4.1 has E=384!).
  __shared__ float sm_sc[512];
  __shared__ float sm_sl[512];
  __shared__ std::uint8_t sm_res[512];
  const bool use_smem = (E <= 512);
  if (use_smem) {
    for (int e = lane; e < E; e += 32) {
      sm_sc[e] = sc_g[e];
      sm_sl[e] = sl_g[e];
      sm_res[e] = resident ? resident[e] : 0u;
    }
    __syncwarp();
  }
  const float* sc = use_smem ? sm_sc : sc_g;
  float* sl = use_smem ? sm_sl : sl_g;
  const std::uint8_t* res = resident ? (use_smem ? sm_res : resident) : nullptr;

  int picked_e[16];
  float picked_w[16];
  float sum_raw = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float best_v = -1e38f;
    int best_e = -1;
    for (int e = lane; e < E; e += 32) {
      const float v = sl[e];
      if (v > best_v) {
        best_v = v;
        best_e = e;
      }
    }
    warp_argmax_deterministic(best_v, best_e);
    picked_e[k] = best_e;
    if (lane == 0 && best_e >= 0) sl[best_e] = -1e38f;
    __syncwarp();
    const float pw = (best_e >= 0) ? sc[best_e] : 0.0f;
    picked_w[k] = pw;
    sum_raw += pw;
  }

  // Surgical L3-Miss-Only Tail Gate & Max-L3 Budget (32-lane warp-parallel scan!)
  if (res && (l3_miss_gate > 0.0f || max_l3_per_token >= 0)) {
    int l3_kept = 0;
    const float inv_raw = 1.0f / (sum_raw + 1e-20f);
    for (int k = 0; k < topk; ++k) {
      const int pe = picked_e[k];
      if (res[pe]) continue;  // L1A, L1B, or L2 hit: always keep untouched!
      const bool over_budget = (max_l3_per_token >= 0 && l3_kept >= max_l3_per_token);
      const bool below_gate = (k >= 1 && l3_miss_gate > 0.0f && (picked_w[k] * inv_raw) < l3_miss_gate);
      if (!over_budget && !below_gate) {
        ++l3_kept;
        continue;
      }
      int best_l1 = -1, best_any = -1;
      float best_l1_v = -1e38f, best_any_v = -1e38f;
      for (int e = lane; e < E; e += 32) {
        const std::uint8_t r = res[e];
        if (!r) continue;
        const float v = sl[e];
        if (v > best_any_v) {
          best_any_v = v;
          best_any = e;
        }
        if (r >= 2u && v > best_l1_v) {
          best_l1_v = v;
          best_l1 = e;
        }
      }
      warp_argmax_deterministic(best_any_v, best_any);
      warp_argmax_deterministic(best_l1_v, best_l1);

      int best_res = best_any;
      float best_rv = best_any_v;
      if (best_l1 >= 0 && best_l1_v > -1e35f &&
          (best_any < 0 || sc[best_l1] >= 0.85f * sc[best_any])) {
        best_res = best_l1;
        best_rv = best_l1_v;
      }
      if (best_res >= 0 && best_rv > -1e35f) {
        if (k == 0 && k0_miss_guard > 0.0f && sc[best_res] < k0_miss_guard * picked_w[0]) {
          ++l3_kept;
          continue;
        }
        // For tail slots (k >= 1), only substitute a genuinely resonant resident expert (>= 45% of original score);
        // otherwise cleanly drop the tail slot instead of polluting the residual stream with an unrelated expert!
        if (k >= 1 && sc[best_res] < 0.45f * picked_w[k]) {
          picked_e[k] = -1;
          picked_w[k] = 0.0f;
          continue;
        }
        picked_e[k] = best_res;
        picked_w[k] = sc[best_res];
        if (lane == 0) sl[best_res] = -1e38f;
        __syncwarp();
      } else if (k >= 1) {
        picked_e[k] = -1;
        picked_w[k] = 0.0f;
      } else {
        ++l3_kept;
      }
    }
  }

  if (lane == 0) {
    float sum_w = 0.0f;
    for (int k = 0; k < topk; ++k) {
      if (picked_e[k] >= 0) sum_w += picked_w[k];
    }
    const float denom = (norm_topk_prob && topk > 1) ? (sum_w + 1e-20f) : 1.0f;
    for (int k = 0; k < topk; ++k) {
      out_idx[k] = picked_e[k];
      out_w[k] = (picked_e[k] >= 0) ? ((picked_w[k] / denom) * route_scale) : 0.0f;
    }
  }
}

struct RouterScratch {
  float* scores = nullptr;
  float* sel = nullptr;
  std::size_t cap = 0;
  int dev_id = -1;
  std::uint64_t epoch = 0;
  ~RouterScratch() {
    if (dev_id >= 0 && epoch == ::whalord::cuda_context_epoch() && (scores || sel)) {
      int prev = 0;
      cudaGetDevice(&prev);
      cudaSetDevice(dev_id);
      if (scores) cudaFree(scores);
      if (sel) cudaFree(sel);
      cudaSetDevice(prev);
    }
  }
  void ensure(std::size_t n, int dev) {
    const std::uint64_t cur_epoch = ::whalord::cuda_context_epoch();
    if (epoch != cur_epoch) {
      scores = nullptr;
      sel = nullptr;
      cap = 0;
      dev_id = -1;
      epoch = cur_epoch;
    }
    if (n <= cap && dev == dev_id) return;
    if (scores) cudaFree(scores);
    if (sel) cudaFree(sel);
    dev_id = dev;
    cap = n > 4096 ? n : 4096;
    WHALORD_CUDA_CHECK(cudaMalloc(&scores, cap * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaMalloc(&sel, cap * sizeof(float)));
  }
};

RouterScratch& router_scratch(int dev) {
  thread_local RouterScratch s[16];
  return s[dev & 15];
}

__global__ void clamped_swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int N,
    float swiglu_limit,
    float weight_scale) {
  auto eval = [&](float g, float u) -> float {
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    return (g / (1.0f + __expf(-g))) * u * weight_scale;
  };
  if ((N & 3) == 0) {
    const int i4 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i4 >= (N >> 2)) return;
    const float4 gv = reinterpret_cast<const float4*>(gate)[i4];
    const float4 uv = reinterpret_cast<const float4*>(up)[i4];
    reinterpret_cast<float4*>(out)[i4] = make_float4(
        eval(gv.x, uv.x), eval(gv.y, uv.y), eval(gv.z, uv.z), eval(gv.w, uv.w));
    return;
  }
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= N) return;
  out[i] = eval(gate[i], up[i]);
}

__global__ void vec_add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int N) {
  if ((N & 3) == 0) {
    const int i4 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i4 >= (N >> 2)) return;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4 s = reinterpret_cast<const float4*>(src)[i4];
    float4 d = d4[i4];
    d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
    d4[i4] = d;
    return;
  }
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < N) dst[i] += src[i];
}

const float* select_rtr_codebook(WeightRate rate, const RtrCodebookTable& cbs) {
  switch (rate) {
    case WeightRate::RTR2: return cbs.cb_rtr2;
    case WeightRate::RTR2P5: return cbs.cb_rtr2p5;
    case WeightRate::RTR3: return cbs.cb_rtr3;
    case WeightRate::RTR3P5: return cbs.cb_rtr3p5;
    case WeightRate::RTR4: return cbs.cb_rtr4;
    default: return nullptr;
  }
}

template <typename WeightT>
void launch_router_impl(
    const float* x,
    const WeightT* gate_weight,
    const float* bias,
    const std::uint8_t* resident,
    int* topk_indices,
    float* topk_weights,
    int B,
    int D,
    int E,
    int topk,
    float gate_temp,
    float route_scale,
    bool norm_topk_prob,
    float sticky_bias,
    cudaStream_t stream,
    float l3_miss_gate = 0.0f,
    int max_l3_per_token = -1,
    float k0_miss_guard = 0.62f) {
  int dev = 0;
  WHALORD_CUDA_CHECK(cudaGetDevice(&dev));
  auto& sc = router_scratch(dev);
  sc.ensure(static_cast<std::size_t>(B) * static_cast<std::size_t>(E), dev);
  constexpr int kWarps = 4;  // 96 CTAs for E=384 -> lights up 75% of primary GPU SMs (2x vs 48 CTAs)!
  dim3 grid((E + kWarps - 1) / kWarps, B);
  const std::size_t smem = static_cast<std::size_t>(D) * sizeof(float);
  deepseek_router_scores_kernel<WeightT, kWarps><<<grid, kWarps * 32, smem, stream>>>(
      x, gate_weight, bias, resident, sc.scores, sc.sel, B, D, E, 1.0f / gate_temp, sticky_bias);
  deepseek_router_topk_kernel<<<B, 32, 0, stream>>>(
      sc.scores, sc.sel, resident, topk_indices, topk_weights, B, E, topk, route_scale, norm_topk_prob,
      l3_miss_gate, max_l3_per_token, k0_miss_guard);
}

}  // namespace

void launch_deepseek_router_f32(
    const float* x,
    const float* gate_weight,
    const float* bias,
    const std::uint8_t* resident,
    int* topk_indices,
    float* topk_weights,
    int B,
    int D,
    int E,
    int topk,
    float gate_temp,
    float route_scale,
    bool norm_topk_prob,
    float sticky_bias,
    cudaStream_t stream) {
  launch_router_impl<float>(
      x, gate_weight, bias, resident, topk_indices, topk_weights, B, D, E, topk,
      gate_temp, route_scale, norm_topk_prob, sticky_bias, stream);
}

void launch_deepseek_router_bf16w_f32(
    const float* x,
    const __nv_bfloat16* gate_weight,
    const float* bias,
    const std::uint8_t* resident,
    int* topk_indices,
    float* topk_weights,
    int B,
    int D,
    int E,
    int topk,
    float gate_temp,
    float route_scale,
    bool norm_topk_prob,
    float sticky_bias,
    cudaStream_t stream,
    float l3_miss_gate,
    int max_l3_per_token,
    float k0_miss_guard) {
  launch_router_impl<__nv_bfloat16>(
      x, gate_weight, bias, resident, topk_indices, topk_weights, B, D, E, topk,
      gate_temp, route_scale, norm_topk_prob, sticky_bias, stream, l3_miss_gate, max_l3_per_token, k0_miss_guard);
}

void launch_clamped_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int N,
    float swiglu_limit,
    float weight_scale,
    cudaStream_t stream) {
  const int n = ((N & 3) == 0) ? (N >> 2) : N;
  clamped_swiglu_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      gate, up, out, N, swiglu_limit, weight_scale);
}

void launch_vec_add_f32(float* y_dst, const float* y_src, int N, cudaStream_t stream) {
  const int n = ((N & 3) == 0) ? (N >> 2) : N;
  vec_add_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(y_dst, y_src, N);
}

void launch_hybrid_expert_ffn_decode(
    WeightRate rate,
    const void* expert_blob_dev,
    const float* x_raw,
    const float* x_rot_dim,
    const RtrCodebookTable& cbs,
    const HybridExpertWorkspace& ws,
    float* y_accum,
    int dim,
    int inter_dim,
    float route_weight,
    float swiglu_limit,
    cudaStream_t stream) {
  const auto layout = compute_expert_layout(rate, static_cast<std::size_t>(dim), static_cast<std::size_t>(inter_dim));
  const auto* base = static_cast<const std::uint8_t*>(expert_blob_dev);

  if (rate == WeightRate::MXFP4) {
    // Hot-MXFP4 path: ZERO input rotation, 2 fused sm_89 launches (gate+up+SwiGLU -> w2+accum)!
    launch_mxfp4_gate_up_swiglu_f32(
        base + layout.w1.codes_offset, base + layout.w1.scales_offset,
        base + layout.w3.codes_offset, base + layout.w3.scales_offset,
        x_raw, ws.act_buf, inter_dim, dim, swiglu_limit, route_weight, stream);
    launch_mxfp4_gemv_add_f32(
        base + layout.w2.codes_offset, base + layout.w2.scales_offset,
        ws.act_buf, y_accum, dim, inter_dim, stream);
  } else if (is_rtr_rate(rate)) {
    // Cold-RTR path: 3 fused launches (gate+up+SwiGLU -> Paley-RHT(inter) -> w2+accum)!
    const float* cb = select_rtr_codebook(rate, cbs);
    launch_rtr_gate_up_swiglu_f32(
        rate,
        reinterpret_cast<const std::uint32_t*>(base + layout.w1.codes_offset),
        reinterpret_cast<const __half*>(base + layout.w1.scales_offset),
        reinterpret_cast<const std::uint32_t*>(base + layout.w3.codes_offset),
        reinterpret_cast<const __half*>(base + layout.w3.scales_offset),
        cb, x_rot_dim, ws.act_buf, inter_dim, dim, swiglu_limit, route_weight, stream);
    launch_paley_rht_in(ws.act_buf, cbs.sign_scale_inter, cbs.paley_inter, ws.act_rot_buf, 1, inter_dim, 1.0f, stream);
    launch_rtr_gemv_add_f32(
        rate,
        reinterpret_cast<const std::uint32_t*>(base + layout.w2.codes_offset),
        reinterpret_cast<const __half*>(base + layout.w2.scales_offset),
        cb, ws.act_rot_buf, y_accum, dim, inter_dim, stream);
  } else {
    throw std::invalid_argument("launch_hybrid_expert_ffn_decode: unsupported expert rate");
  }
}

void launch_hybrid_expert_ffn_batch(
    WeightRate rate,
    const void* expert_blob_dev,
    const float* x_raw_base,
    const float* x_rot_base,
    const RtrCodebookTable& cbs,
    const HybridExpertWorkspace& ws,
    float* y_accum_base,
    int dim,
    int inter_dim,
    const int* tok_indices,
    const float* route_weights,
    int count,
    float swiglu_limit,
    cudaStream_t stream) {
  if (count <= 0) return;
  if (count == 1) {
    const int t = tok_indices[0];
    launch_hybrid_expert_ffn_decode(
        rate, expert_blob_dev,
        x_raw_base + static_cast<std::size_t>(t) * static_cast<std::size_t>(dim),
        x_rot_base + static_cast<std::size_t>(t) * static_cast<std::size_t>(dim),
        cbs, ws,
        y_accum_base + static_cast<std::size_t>(t) * static_cast<std::size_t>(dim),
        dim, inter_dim, route_weights[0], swiglu_limit, stream);
    return;
  }
  const auto layout = compute_expert_layout(rate, static_cast<std::size_t>(dim), static_cast<std::size_t>(inter_dim));
  const auto* base = static_cast<const std::uint8_t*>(expert_blob_dev);
  if (rate == WeightRate::MXFP4) {
    const auto* w1_w = base + layout.w1.codes_offset;
    const auto* w1_s = base + layout.w1.scales_offset;
    const auto* w3_w = base + layout.w3.codes_offset;
    const auto* w3_s = base + layout.w3.scales_offset;
    const auto* w2_w = base + layout.w2.codes_offset;
    const auto* w2_s = base + layout.w2.scales_offset;
    for (int i0 = 0; i0 < count; i0 += 4) {
      const int tb = (count - i0 < 4) ? (count - i0) : 4;
      Mxfp4BatchSlice4 sl_up, sl_dn;
      sl_up.count = tb;
      sl_dn.count = tb;
      for (int b = 0; b < tb; ++b) {
        sl_up.in_idx[b] = tok_indices[i0 + b];
        sl_up.out_idx[b] = b;
        sl_up.rw[b] = route_weights[i0 + b];
        sl_dn.in_idx[b] = b;
        sl_dn.out_idx[b] = tok_indices[i0 + b];
      }
      launch_mxfp4_gate_up_swiglu_slice_f32(
          w1_w, w1_s, w3_w, w3_s, x_raw_base, ws.act_buf, inter_dim, dim, swiglu_limit, sl_up, stream);
      launch_mxfp4_gemm_slice_f32<true>(
          w2_w, w2_s, ws.act_buf, y_accum_base, dim, inter_dim, sl_dn, stream);
    }
    return;
  }
  const float* cb = select_rtr_codebook(rate, cbs);
  const auto* w1_c = reinterpret_cast<const std::uint32_t*>(base + layout.w1.codes_offset);
  const auto* w1_s = reinterpret_cast<const __half*>(base + layout.w1.scales_offset);
  const auto* w3_c = reinterpret_cast<const std::uint32_t*>(base + layout.w3.codes_offset);
  const auto* w3_s = reinterpret_cast<const __half*>(base + layout.w3.scales_offset);
  const auto* w2_c = reinterpret_cast<const std::uint32_t*>(base + layout.w2.codes_offset);
  const auto* w2_s = reinterpret_cast<const __half*>(base + layout.w2.scales_offset);

  for (int i0 = 0; i0 < count; i0 += 6) {
    const int tb = (count - i0 < 6) ? (count - i0) : 6;
    RtrBatchSlice6 sl_up, sl_dn;
    sl_up.count = tb;
    sl_dn.count = tb;
    for (int b = 0; b < tb; ++b) {
      sl_up.in_idx[b] = tok_indices[i0 + b];
      sl_up.out_idx[b] = b;
      sl_up.rw[b] = route_weights[i0 + b];
      sl_dn.in_idx[b] = b;
      sl_dn.out_idx[b] = tok_indices[i0 + b];
    }
    launch_rtr_gate_up_swiglu_slice_f32(
        rate, w1_c, w1_s, w3_c, w3_s, cb, x_rot_base, ws.act_buf, inter_dim, dim, swiglu_limit, sl_up, stream);
    launch_paley_rht_in(ws.act_buf, cbs.sign_scale_inter, cbs.paley_inter, ws.act_rot_buf, tb, inter_dim, 1.0f, stream);
    launch_rtr_gemm_slice_f32<true>(
        rate, w2_c, w2_s, cb, ws.act_rot_buf, y_accum_base, dim, inter_dim, sl_dn, stream);
  }
}

namespace {

inline void check_cublas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error (") + std::to_string(static_cast<int>(st)) + ") in " + what);
  }
}

struct TcTokMap128 {
  int count = 0;
  int idx[128] = {};
  float rw[128] = {};
};

__global__ void cast_f32_to_fp16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n_elems) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int n2 = n_elems >> 1;
  if (i >= n2) return;
  const float2 v = reinterpret_cast<const float2*>(src)[i];
  reinterpret_cast<__half2*>(dst)[i] = __float22half2_rn(v);
}

__global__ void gather_rows_f32_to_fp16_kernel(
    const float* __restrict__ src_base,
    __half* __restrict__ dst_fp16,
    int K,
    TcTokMap128 map) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= map.count) return;
  const int k2 = K >> 1;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= k2) return;
  const float2* sr = reinterpret_cast<const float2*>(
      src_base + static_cast<std::size_t>(map.idx[t]) * static_cast<std::size_t>(K));
  __half2* dr = reinterpret_cast<__half2*>(dst_fp16) + static_cast<std::size_t>(t) * static_cast<std::size_t>(k2);
  dr[i] = __float22half2_rn(sr[i]);
}

__global__ void gather_group_f32_to_fp16_kernel(
    const float* __restrict__ src_base,
    __half* __restrict__ dst_fp16,
    int B,
    int G,
    int g,
    int K) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;
  const int k2 = K >> 1;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= k2) return;
  const float2* sr = reinterpret_cast<const float2*>(
      src_base + (static_cast<std::size_t>(b) * static_cast<std::size_t>(G) + static_cast<std::size_t>(g)) *
                     static_cast<std::size_t>(K));
  __half2* dr = reinterpret_cast<__half2*>(dst_fp16) + static_cast<std::size_t>(b) * static_cast<std::size_t>(k2);
  dr[i] = __float22half2_rn(sr[i]);
}

__global__ void swiglu_gu_to_f32_kernel(
    const float* __restrict__ gu_f32,
    float* __restrict__ act_f32,
    int inter_dim,
    float swiglu_limit,
    TcTokMap128 map) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= map.count) return;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= inter_dim) return;
  const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(2 * inter_dim);
  float g = gu_f32[row_off + i];
  float u = gu_f32[row_off + inter_dim + i];
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  act_f32[static_cast<std::size_t>(t) * static_cast<std::size_t>(inter_dim) + i] =
      (g / (1.0f + expf(-g))) * u * map.rw[t];
}

__global__ void swiglu_gu_to_fp16_kernel(
    const float* __restrict__ gu_f32,
    __half* __restrict__ act_fp16,
    int inter_dim,
    float swiglu_limit,
    TcTokMap128 map) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= map.count) return;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= inter_dim) return;
  const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(2 * inter_dim);
  float g = gu_f32[row_off + i];
  float u = gu_f32[row_off + inter_dim + i];
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  act_fp16[static_cast<std::size_t>(t) * static_cast<std::size_t>(inter_dim) + i] =
      __float2half_rn((g / (1.0f + expf(-g))) * u * map.rw[t]);
}

__global__ void swiglu_gu_unit_to_f32_kernel(
    const float* __restrict__ gu_f32,
    float* __restrict__ act_f32,
    int B,
    int inter_dim,
    float swiglu_limit) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= B) return;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= inter_dim) return;
  const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(2 * inter_dim);
  float g = gu_f32[row_off + i];
  float u = gu_f32[row_off + inter_dim + i];
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  act_f32[static_cast<std::size_t>(t) * static_cast<std::size_t>(inter_dim) + i] =
      (g / (1.0f + expf(-g))) * u;
}

__global__ void scatter_add_rows_f32_kernel(
    const float* __restrict__ src_f32,
    float* __restrict__ dst_base,
    int D,
    TcTokMap128 map) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= map.count) return;
  const int d4 = D >> 2;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= d4) return;
  const float4 s = reinterpret_cast<const float4*>(
      src_f32 + static_cast<std::size_t>(t) * static_cast<std::size_t>(D))[i];
  float4* d = reinterpret_cast<float4*>(
      dst_base + static_cast<std::size_t>(map.idx[t]) * static_cast<std::size_t>(D));
  float4 cur = d[i];
  cur.x += s.x;
  cur.y += s.y;
  cur.z += s.z;
  cur.w += s.w;
  d[i] = cur;
}

}  // namespace

void launch_hybrid_expert_ffn_tc(
    WeightRate rate,
    const void* expert_blob_dev,
    const float* x_raw_base,
    const float* x_rot_base,
    const RtrCodebookTable& cbs,
    const TensorCoreWorkspace& tc,
    float* y_accum_base,
    int dim,
    int inter_dim,
    const int* tok_indices,
    const float* route_weights,
    int count,
    float swiglu_limit,
    cudaStream_t stream) {
  if (count <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(expert_ffn)");

  const auto layout = compute_expert_layout(rate, static_cast<std::size_t>(dim), static_cast<std::size_t>(inter_dim));
  const auto* base = static_cast<const std::uint8_t*>(expert_blob_dev);
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // Dequantize [w1; w3] ONCE for all tokens (even if count > 128)!
  if (rate == WeightRate::MXFP4) {
    launch_mxfp4_dequant_pair_to_fp16(
        base + layout.w1.codes_offset, base + layout.w1.scales_offset,
        base + layout.w3.codes_offset, base + layout.w3.scales_offset,
        tc.w_fp16, inter_dim, dim, stream);
  } else if (is_rtr_rate(rate)) {
    const float* cb = select_rtr_codebook(rate, cbs);
    launch_rtr_dequant_pair_to_fp16(
        rate,
        reinterpret_cast<const std::uint32_t*>(base + layout.w1.codes_offset),
        reinterpret_cast<const __half*>(base + layout.w1.scales_offset),
        reinterpret_cast<const std::uint32_t*>(base + layout.w3.codes_offset),
        reinterpret_cast<const __half*>(base + layout.w3.scales_offset),
        cb, tc.w_fp16, inter_dim, dim, stream);
  } else {
    throw std::invalid_argument("launch_hybrid_expert_ffn_tc: unsupported expert rate");
  }

  for (int i0 = 0; i0 < count; i0 += 128) {
    const int n = (count - i0 < 128) ? (count - i0) : 128;
    TcTokMap128 map;
    map.count = n;
    for (int t = 0; t < n; ++t) {
      map.idx[t] = tok_indices[i0 + t];
      map.rw[t] = route_weights[i0 + t];
    }

    // 1. Gather & cast input rows -> tc.x_fp16 [n, dim]
    const float* x_src = (rate == WeightRate::MXFP4) ? x_raw_base : x_rot_base;
    gather_rows_f32_to_fp16_kernel<<<dim3(((dim >> 1) + 255) / 256, n), 256, 0, stream>>>(
        x_src, tc.x_fp16, dim, map);

    // 2. Fused Gate+Up FP16 Tensor Core GEMM -> tc.gu_f32 [n, 2 * inter_dim]
    check_cublas(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            2 * inter_dim, n, dim,
            &alpha,
            tc.w_fp16, CUDA_R_16F, dim,
            tc.x_fp16, CUDA_R_16F, dim,
            &beta,
            tc.gu_f32, CUDA_R_32F, 2 * inter_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "cublasGemmEx(expert_w13)");

    // 3. Clamped SwiGLU (+ Paley-RHT for Cold-RTR) -> tc.x_fp16 [n, inter_dim]
    if (rate == WeightRate::MXFP4) {
      swiglu_gu_to_fp16_kernel<<<dim3((inter_dim + 255) / 256, n), 256, 0, stream>>>(
          tc.gu_f32, tc.x_fp16, inter_dim, swiglu_limit, map);
    } else {
      swiglu_gu_to_f32_kernel<<<dim3((inter_dim + 255) / 256, n), 256, 0, stream>>>(
          tc.gu_f32, tc.act_f32, inter_dim, swiglu_limit, map);
      launch_paley_rht_in(
          tc.act_f32, cbs.sign_scale_inter, cbs.paley_inter, tc.act_rot_f32, n, inter_dim, 1.0f, stream);
      const int n_act = n * inter_dim;
      cast_f32_to_fp16_kernel<<<((n_act >> 1) + 255) / 256, 256, 0, stream>>>(
          tc.act_rot_f32, tc.x_fp16, n_act);
    }

    // 4. Dequantize w2 -> tc.w_fp16 [dim, inter_dim]
    if (i0 == 0 || count > 128) {
      if (rate == WeightRate::MXFP4) {
        launch_mxfp4_dequant_to_fp16(
            base + layout.w2.codes_offset, base + layout.w2.scales_offset,
            tc.w_fp16, dim, inter_dim, stream);
      } else {
        const float* cb = select_rtr_codebook(rate, cbs);
        launch_rtr_dequant_to_fp16(
            rate,
            reinterpret_cast<const std::uint32_t*>(base + layout.w2.codes_offset),
            reinterpret_cast<const __half*>(base + layout.w2.scales_offset),
            cb, tc.w_fp16, 0, dim, inter_dim, stream);
      }
    }

    // 5. Down-proj FP16 Tensor Core GEMM -> tc.out_f32 [n, dim]
    check_cublas(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            dim, n, inter_dim,
            &alpha,
            tc.w_fp16, CUDA_R_16F, inter_dim,
            tc.x_fp16, CUDA_R_16F, inter_dim,
            &beta,
            tc.out_f32, CUDA_R_32F, dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "cublasGemmEx(expert_w2)");

    // 6. Scatter-add tc.out_f32 -> y_accum_base[tok_indices[t]]
    scatter_add_rows_f32_kernel<<<dim3(((dim >> 2) + 255) / 256, n), 256, 0, stream>>>(
        tc.out_f32, y_accum_base, dim, map);

    // If count > 128 (rare), restore [w1; w3] before next 128-token chunk.
    if (i0 + 128 < count) {
      if (rate == WeightRate::MXFP4) {
        launch_mxfp4_dequant_pair_to_fp16(
            base + layout.w1.codes_offset, base + layout.w1.scales_offset,
            base + layout.w3.codes_offset, base + layout.w3.scales_offset,
            tc.w_fp16, inter_dim, dim, stream);
      } else {
        const float* cb = select_rtr_codebook(rate, cbs);
        launch_rtr_dequant_pair_to_fp16(
            rate,
            reinterpret_cast<const std::uint32_t*>(base + layout.w1.codes_offset),
            reinterpret_cast<const __half*>(base + layout.w1.scales_offset),
            reinterpret_cast<const std::uint32_t*>(base + layout.w3.codes_offset),
            reinterpret_cast<const __half*>(base + layout.w3.scales_offset),
            cb, tc.w_fp16, inter_dim, dim, stream);
      }
    }
  }
}

void launch_shared_expert_ffn_tc(
    const std::uint32_t* w1_codes,
    const __half* w1_scales,
    const std::uint32_t* w3_codes,
    const __half* w3_scales,
    const std::uint32_t* w2_codes,
    const __half* w2_scales,
    const RtrCodebookTable& cbs,
    const TensorCoreWorkspace& tc,
    const float* x_rot,
    float* y_out,
    int B,
    int dim,
    int inter_dim,
    float swiglu_limit,
    cudaStream_t stream) {
  if (B <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(shared_ffn)");
  const float alpha = 1.0f;
  const float beta = 0.0f;

  const int n_in = B * dim;
  cast_f32_to_fp16_kernel<<<((n_in >> 1) + 255) / 256, 256, 0, stream>>>(x_rot, tc.x_fp16, n_in);
  launch_rtr_dequant_pair_to_fp16(
      WeightRate::RTR4, w1_codes, w1_scales, w3_codes, w3_scales, cbs.cb_rtr4,
      tc.w_fp16, inter_dim, dim, stream);
  check_cublas(
      cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          2 * inter_dim, B, dim,
          &alpha,
          tc.w_fp16, CUDA_R_16F, dim,
          tc.x_fp16, CUDA_R_16F, dim,
          &beta,
          tc.gu_f32, CUDA_R_32F, 2 * inter_dim,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "cublasGemmEx(shared_w13)");

  swiglu_gu_unit_to_f32_kernel<<<dim3((inter_dim + 255) / 256, B), 256, 0, stream>>>(
      tc.gu_f32, tc.act_f32, B, inter_dim, swiglu_limit);
  launch_paley_rht_in(
      tc.act_f32, cbs.sign_scale_inter, cbs.paley_inter, tc.act_rot_f32, B, inter_dim, 1.0f, stream);
  const int n_act = B * inter_dim;
  cast_f32_to_fp16_kernel<<<((n_act >> 1) + 255) / 256, 256, 0, stream>>>(tc.act_rot_f32, tc.x_fp16, n_act);

  launch_rtr_dequant_to_fp16(
      WeightRate::RTR4, w2_codes, w2_scales, cbs.cb_rtr4, tc.w_fp16, 0, dim, inter_dim, stream);
  check_cublas(
      cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          dim, B, inter_dim,
          &alpha,
          tc.w_fp16, CUDA_R_16F, inter_dim,
          tc.x_fp16, CUDA_R_16F, inter_dim,
          &beta,
          y_out, CUDA_R_32F, dim,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "cublasGemmEx(shared_w2)");
}

void launch_rtr_gemm_tc(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const TensorCoreWorkspace& tc,
    const float* x_rot,
    float* y,
    int B,
    int M,
    int K,
    cudaStream_t stream) {
  if (B <= 0 || M <= 0 || K <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(rtr_gemm)");
  const float alpha = 1.0f;
  const float beta = 0.0f;

  const int n_in = B * K;
  cast_f32_to_fp16_kernel<<<((n_in >> 1) + 255) / 256, 256, 0, stream>>>(x_rot, tc.x_fp16, n_in);

  int tile_m = static_cast<int>(tc.w_fp16_elems / static_cast<std::size_t>(K));
  tile_m = (tile_m / 16) * 16;
  if (tile_m < 16) tile_m = 16;
  if (tile_m > M) tile_m = M;

  for (int row0 = 0; row0 < M; row0 += tile_m) {
    const int rows = (M - row0 < tile_m) ? (M - row0) : tile_m;
    launch_rtr_dequant_to_fp16(rate, codes, scales, codebook, tc.w_fp16, row0, rows, K, stream);
    check_cublas(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            rows, B, K,
            &alpha,
            tc.w_fp16, CUDA_R_16F, K,
            tc.x_fp16, CUDA_R_16F, K,
            &beta,
            y + row0, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "cublasGemmEx(rtr_gemm)");
  }
}

void launch_rtr4_grouped_gemm_tc(
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const TensorCoreWorkspace& tc,
    const float* x_base,
    float* y_base,
    int B,
    int G,
    int M,
    int K,
    cudaStream_t stream) {
  if (B <= 0 || G <= 0 || M <= 0 || K <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(rtr4_grouped)");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const std::size_t wpr = rtr_words_per_row(static_cast<std::size_t>(K), WeightRate::RTR4);

  for (int g = 0; g < G; ++g) {
    gather_group_f32_to_fp16_kernel<<<dim3(((K >> 1) + 255) / 256, B), 256, 0, stream>>>(
        x_base, tc.x_fp16, B, G, g, K);
    const std::uint32_t* gc = codes + static_cast<std::size_t>(g) * static_cast<std::size_t>(M) * wpr;
    const __half* gs = scales + static_cast<std::size_t>(g) * static_cast<std::size_t>(M);
    launch_rtr_dequant_to_fp16(WeightRate::RTR4, gc, gs, codebook, tc.w_fp16, 0, M, K, stream);
    check_cublas(
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            M, B, K,
            &alpha,
            tc.w_fp16, CUDA_R_16F, K,
            tc.x_fp16, CUDA_R_16F, K,
            &beta,
            y_base + static_cast<std::size_t>(g) * static_cast<std::size_t>(M),
            CUDA_R_32F, G * M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "cublasGemmEx(rtr4_grouped)");
  }
}

namespace {

__global__ void fp8_block32_dequant_to_fp16_kernel(
    const std::uint8_t* __restrict__ weight_fp8,
    const std::uint8_t* __restrict__ scales_ue8m0,
    __half* __restrict__ dst_fp16,
    int row0,
    int rows,
    int K) {
  const int chunks_per_row = K >> 4;  // 16 FP8 weights per thread (all share 1 UE8M0 scale!)
  const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(chunks_per_row);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (idx >= total) return;

  const int r = static_cast<int>(idx / static_cast<std::size_t>(chunks_per_row));
  const int c16 = static_cast<int>(idx % static_cast<std::size_t>(chunks_per_row));
  const int row = row0 + r;
  const int k_blocks = K >> 5;
  const float sc = ue8m0_to_f32(
      scales_ue8m0[static_cast<std::size_t>(row >> 5) * static_cast<std::size_t>(k_blocks) +
                   static_cast<std::size_t>(c16 >> 1)]);

  const uint4 pk = reinterpret_cast<const uint4*>(
      weight_fp8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K))[c16];

  auto unpack_word = [sc](std::uint32_t u, __half2& h0, __half2& h1) {
    h0 = __float22half2_rn(make_float2(
        fp8_u8_to_f32(static_cast<std::uint8_t>(u & 0xFFu)) * sc,
        fp8_u8_to_f32(static_cast<std::uint8_t>((u >> 8) & 0xFFu)) * sc));
    h1 = __float22half2_rn(make_float2(
        fp8_u8_to_f32(static_cast<std::uint8_t>((u >> 16) & 0xFFu)) * sc,
        fp8_u8_to_f32(static_cast<std::uint8_t>((u >> 24) & 0xFFu)) * sc));
  };

  __half2 h[8];
  unpack_word(pk.x, h[0], h[1]);
  unpack_word(pk.y, h[2], h[3]);
  unpack_word(pk.z, h[4], h[5]);
  unpack_word(pk.w, h[6], h[7]);

  uint4* dst4 = reinterpret_cast<uint4*>(
      dst_fp16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(K)) + static_cast<std::size_t>(c16) * 2ULL;
  dst4[0] = *reinterpret_cast<const uint4*>(&h[0]);
  dst4[1] = *reinterpret_cast<const uint4*>(&h[4]);
}

__global__ void bf16_to_fp16_rows_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    __half* __restrict__ dst_fp16,
    std::size_t n_pairs) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_pairs) return;
  const __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(src_bf16)[idx];
  reinterpret_cast<__half2*>(dst_fp16)[idx] = __float22half2_rn(__bfloat1622float2(v));
}

__global__ void i8_to_fp16_kernel(
    const std::int8_t* __restrict__ src_i8,
    __half* __restrict__ dst_fp16,
    std::size_t n_quads) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_quads) return;
  const char4 c = reinterpret_cast<const char4*>(src_i8)[idx];
  __half2* d2 = reinterpret_cast<__half2*>(dst_fp16) + idx * 2ULL;
  d2[0] = __float22half2_rn(make_float2(static_cast<float>(c.x), static_cast<float>(c.y)));
  d2[1] = __float22half2_rn(make_float2(static_cast<float>(c.z), static_cast<float>(c.w)));
}

__global__ void indexer_reduce_relu_weighted_tile_kernel(
    const float* __restrict__ raw_dots_f32,   // [b_cur * H, T_cur]
    const float* __restrict__ weights_batch,  // [B, H]
    const float* __restrict__ index_k_sc,     // [max_comp_len]
    const std::uint8_t* __restrict__ cand_bits,
    std::size_t cand_stride_bytes,
    float* __restrict__ scores_batch,         // [B, score_stride]
    std::size_t score_stride,
    int b0,
    int b_cur,
    int t0,
    int T_cur,
    int start_pos0,
    int compress_ratio,
    int H) {
  const int b_local = static_cast<int>(blockIdx.y);
  if (b_local >= b_cur) return;
  const int b = b0 + b_local;
  const float* wb = weights_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(H);

  __shared__ float sm_w[64];
  if (static_cast<int>(threadIdx.x) < H && static_cast<int>(threadIdx.x) < 64) {
    sm_w[threadIdx.x] = wb[threadIdx.x];
  }
  __syncthreads();

  const int t_local = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t_local >= T_cur) return;
  const int t = t0 + t_local;
  const int clen = (start_pos0 + b + 1) / compress_ratio;
  if (t >= clen) return;

  if (cand_bits) {
    const std::uint8_t byte = cand_bits[static_cast<std::size_t>(b) * cand_stride_bytes + static_cast<std::size_t>(t >> 3)];
    if ((byte & static_cast<std::uint8_t>(1u << (t & 7))) == 0u) {
      scores_batch[static_cast<std::size_t>(b) * score_stride + static_cast<std::size_t>(t)] = -1e38f;
      return;
    }
  }

  const float* col =
      raw_dots_f32 +
      static_cast<std::size_t>(b_local) * static_cast<std::size_t>(H) * static_cast<std::size_t>(T_cur) +
      static_cast<std::size_t>(t_local);
  float acc = 0.0f;
  for (int h = 0; h < H; ++h) {
    const float d = col[static_cast<std::size_t>(h) * static_cast<std::size_t>(T_cur)];
    if (d > 0.0f) {
      const float w = (h < 64) ? sm_w[h] : wb[h];
      acc = fmaf(d, w, acc);
    }
  }
  scores_batch[static_cast<std::size_t>(b) * score_stride + static_cast<std::size_t>(t)] = acc * index_k_sc[t];
}

}  // namespace

void launch_fp8_block32_gemm_tc(
    const std::uint8_t* weight_fp8,
    const std::uint8_t* scales_ue8m0,
    const TensorCoreWorkspace& tc,
    const float* x,
    float* y,
    int B,
    int M,
    int K,
    cudaStream_t stream) {
  if (B <= 0 || M <= 0 || K <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(fp8_gemm)");
  const float alpha = 1.0f;
  const float beta = 0.0f;

  const std::size_t x_cap = (tc.x_fp16_elems > 0) ? tc.x_fp16_elems : (512ULL * 8192ULL);
  int b_tile = static_cast<int>(x_cap / static_cast<std::size_t>(K));
  if (b_tile < 1) b_tile = 1;
  if (b_tile > B) b_tile = B;

  int tile_m = static_cast<int>(tc.w_fp16_elems / static_cast<std::size_t>(K));
  tile_m = (tile_m / 32) * 32;
  if (tile_m < 32) tile_m = 32;
  if (tile_m > M) tile_m = M;

  for (int b0 = 0; b0 < B; b0 += b_tile) {
    const int b_cur = (B - b0 < b_tile) ? (B - b0) : b_tile;
    const int n_in = b_cur * K;
    cast_f32_to_fp16_kernel<<<((n_in >> 1) + 255) / 256, 256, 0, stream>>>(
        x + static_cast<std::size_t>(b0) * static_cast<std::size_t>(K), tc.x_fp16, n_in);
    for (int row0 = 0; row0 < M; row0 += tile_m) {
      const int rows = (M - row0 < tile_m) ? (M - row0) : tile_m;
      const std::size_t n_chunks = static_cast<std::size_t>(rows) * static_cast<std::size_t>(K >> 4);
      fp8_block32_dequant_to_fp16_kernel<<<static_cast<unsigned int>((n_chunks + 255ULL) / 256ULL), 256, 0, stream>>>(
          weight_fp8, scales_ue8m0, tc.w_fp16, row0, rows, K);
      check_cublas(
          cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              rows, b_cur, K,
              &alpha,
              tc.w_fp16, CUDA_R_16F, K,
              tc.x_fp16, CUDA_R_16F, K,
              &beta,
              y + static_cast<std::size_t>(b0) * static_cast<std::size_t>(M) + row0, CUDA_R_32F, M,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmEx(fp8_block32_gemm)");
    }
  }
}

void launch_bf16_gemm_tc(
    const __nv_bfloat16* weight_bf16,
    const TensorCoreWorkspace& tc,
    const float* x,
    float* y,
    int B,
    int M,
    int K,
    float alpha,
    cudaStream_t stream) {
  if (B <= 0 || M <= 0 || K <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(bf16_gemm)");
  const float beta = 0.0f;

  const std::size_t x_cap = (tc.x_fp16_elems > 0) ? tc.x_fp16_elems : (512ULL * 8192ULL);
  int b_tile = static_cast<int>(x_cap / static_cast<std::size_t>(K));
  if (b_tile < 1) b_tile = 1;
  if (b_tile > B) b_tile = B;

  int tile_m = static_cast<int>(tc.w_fp16_elems / static_cast<std::size_t>(K));
  tile_m = (tile_m / 16) * 16;
  if (tile_m < 16) tile_m = 16;
  if (tile_m > M) tile_m = M;

  for (int b0 = 0; b0 < B; b0 += b_tile) {
    const int b_cur = (B - b0 < b_tile) ? (B - b0) : b_tile;
    const int n_in = b_cur * K;
    cast_f32_to_fp16_kernel<<<((n_in >> 1) + 255) / 256, 256, 0, stream>>>(
        x + static_cast<std::size_t>(b0) * static_cast<std::size_t>(K), tc.x_fp16, n_in);
    for (int row0 = 0; row0 < M; row0 += tile_m) {
      const int rows = (M - row0 < tile_m) ? (M - row0) : tile_m;
      const std::size_t n_pairs = (static_cast<std::size_t>(rows) * static_cast<std::size_t>(K)) >> 1;
      bf16_to_fp16_rows_kernel<<<static_cast<unsigned int>((n_pairs + 255ULL) / 256ULL), 256, 0, stream>>>(
          weight_bf16 + static_cast<std::size_t>(row0) * static_cast<std::size_t>(K), tc.w_fp16, n_pairs);
      check_cublas(
          cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              rows, b_cur, K,
              &alpha,
              tc.w_fp16, CUDA_R_16F, K,
              tc.x_fp16, CUDA_R_16F, K,
              &beta,
              y + static_cast<std::size_t>(b0) * static_cast<std::size_t>(M) + row0, CUDA_R_32F, M,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmEx(bf16_gemm)");
    }
  }
}

void launch_indexer_score_batch_i8k_bitcand_tc(
    const float* q_idx_batch,
    const std::int8_t* index_k_i8,
    const float* index_k_sc,
    const float* weights_batch,
    const std::uint8_t* cand_bits,
    std::size_t cand_stride_bytes,
    float* scores_batch,
    std::size_t score_stride,
    const TensorCoreWorkspace& tc,
    int B,
    int start_pos0,
    int compress_ratio,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream) {
  if (B <= 0 || compress_ratio <= 0 || index_n_heads <= 0 || index_head_dim <= 0) return;
  auto handle = reinterpret_cast<cublasHandle_t>(tc.cublas_handle);
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream(idx_score_tc)");
  const float alpha = 1.0f;
  const float beta = 0.0f;

  const std::size_t x_cap = (tc.x_fp16_elems > 0) ? tc.x_fp16_elems : (512ULL * 8192ULL);
  const std::size_t w_f32_cap = tc.w_fp16_elems / 2ULL;  // reinterpret tc.w_fp16 as float* scratch!
  const std::size_t q_tok_elems = static_cast<std::size_t>(index_n_heads) * static_cast<std::size_t>(index_head_dim);

  // Chunk B <= 32 so Q_fp16 + K_tile_fp16 fit inside tc.x_fp16 and raw_dots_f32 fits inside tc.w_fp16!
  const int b_chunk = 32;
  for (int b0 = 0; b0 < B; b0 += b_chunk) {
    const int b_cur = (B - b0 < b_chunk) ? (B - b0) : b_chunk;
    const int max_comp_len = (start_pos0 + b0 + b_cur) / compress_ratio;
    if (max_comp_len <= 0) continue;

    const int M_q = b_cur * index_n_heads;
    const std::size_t q_elems = static_cast<std::size_t>(b_cur) * q_tok_elems;
    const std::size_t k_off = ((q_elems + 255ULL) / 256ULL) * 256ULL;
    const std::size_t x_rem = (x_cap > k_off) ? (x_cap - k_off) : 0ULL;
    const std::size_t t_from_x = x_rem / static_cast<std::size_t>(index_head_dim);
    const std::size_t t_from_w = w_f32_cap / static_cast<std::size_t>(M_q);
    int T_tile = static_cast<int>(std::min<std::size_t>({4096ULL, t_from_x, t_from_w}));
    T_tile = (T_tile / 16) * 16;
    if (T_tile < 16) T_tile = 16;

    __half* q_fp16 = tc.x_fp16;
    __half* k_fp16 = tc.x_fp16 + k_off;
    float* raw_dots_f32 = reinterpret_cast<float*>(tc.w_fp16);

    cast_f32_to_fp16_kernel<<<static_cast<unsigned int>(((q_elems >> 1) + 255ULL) / 256ULL), 256, 0, stream>>>(
        q_idx_batch + static_cast<std::size_t>(b0) * q_tok_elems, q_fp16, static_cast<int>(q_elems));

    for (int t0 = 0; t0 < max_comp_len; t0 += T_tile) {
      const int T_cur = (max_comp_len - t0 < T_tile) ? (max_comp_len - t0) : T_tile;
      const std::size_t n_quads = (static_cast<std::size_t>(T_cur) * static_cast<std::size_t>(index_head_dim)) >> 2;
      i8_to_fp16_kernel<<<static_cast<unsigned int>((n_quads + 255ULL) / 256ULL), 256, 0, stream>>>(
          index_k_i8 + static_cast<std::size_t>(t0) * static_cast<std::size_t>(index_head_dim), k_fp16, n_quads);
      check_cublas(
          cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              T_cur, M_q, index_head_dim,
              &alpha,
              k_fp16, CUDA_R_16F, index_head_dim,
              q_fp16, CUDA_R_16F, index_head_dim,
              &beta,
              raw_dots_f32, CUDA_R_32F, T_cur,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmEx(idx_score_tc)");
      indexer_reduce_relu_weighted_tile_kernel<<<dim3((T_cur + 255) / 256, b_cur), 256, 0, stream>>>(
          raw_dots_f32, weights_batch, index_k_sc, cand_bits, cand_stride_bytes,
          scores_batch, score_stride, b0, b_cur, t0, T_cur, start_pos0, compress_ratio, index_n_heads);
    }
  }
}

}  // namespace whalord::kernels
