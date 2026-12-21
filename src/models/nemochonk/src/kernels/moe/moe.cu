#include "kernels/moe/moe.h"

#include <cfloat>
#include <cmath>
#include <cstddef>

#include "kernels/common/mxfp4.cuh"

namespace lechaton::kernels {

namespace {

__device__ __forceinline__ float sigmoidf_moe(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// 1 block per token, 256 threads, supports up to 1024 experts (Nano/Flash have 512).
// Deterministic lower-expert-ID tie-breaking matching Mistral's Triton `_sigmoid_bias_topk_kernel`.
__global__ void moe_sigmoid_bias_topk_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    const std::uint8_t* __restrict__ residency_mask,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts, int topk, float routed_scale, int bias_on_logits, float sticky_bias) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  __shared__ float sm_scores[1024];
  __shared__ float sm_keys[1024];
  __shared__ float sm_best_val[8];
  __shared__ int sm_best_id[8];

  const float* row = logits + static_cast<std::size_t>(tok) * num_experts;
  for (int e = tid; e < num_experts; e += stride) {
    const float l = row[e];
    const float sc = sigmoidf_moe(l);
    const float b = (router_biases != nullptr) ? router_biases[e] : 0.0f;
    float key = (bias_on_logits ? l : sc) + b;
    if (residency_mask != nullptr && sticky_bias != 0.0f && residency_mask[e] != 0u) {
      key += sticky_bias;
    }
    if (isnan(key)) key = INFINITY;
    sm_scores[e] = sc;
    sm_keys[e] = key;
  }
  __syncthreads();

  int* ids_out = topk_ids + static_cast<std::size_t>(tok) * topk;
  float* w_out = topk_weights + static_cast<std::size_t>(tok) * topk;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = stride >> 5;

  float sum_w = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float best_v = -FLT_MAX;
    int best_e = num_experts;
    for (int e = tid; e < num_experts; e += stride) {
      const float v = sm_keys[e];
      if (v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      sm_best_val[warp] = best_v;
      sm_best_id[warp] = best_e;
    }
    __syncthreads();

    if (tid == 0) {
      float gv = -FLT_MAX;
      int ge = num_experts;
      for (int w = 0; w < n_warps; ++w) {
        if (sm_best_val[w] > gv || (sm_best_val[w] == gv && sm_best_id[w] < ge)) {
          gv = sm_best_val[w];
          ge = sm_best_id[w];
        }
      }
      ids_out[k] = ge;
      const float sw = sm_scores[ge];
      w_out[k] = sw;
      sum_w += sw;
      sm_keys[ge] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
    for (int k = 0; k < topk; ++k) {
      w_out[k] *= inv_sum;
    }
  }
}

// Resident-masked Fast Partial-MTP router (mirrors Strata's k_mtp_router_topk).
__global__ void __launch_bounds__(256) moe_mtp_router_topk_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    const std::uint8_t* __restrict__ res_mask,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts, int topk, float routed_scale, int bias_on_logits, int router_mode) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm_scores[1024];
  __shared__ float sm_keys[1024];
  __shared__ float sm_best_val[8];
  __shared__ int sm_best_id[8];

  const bool mask_before = (router_mode == 0) && (res_mask != nullptr);
  const float* row = logits + static_cast<std::size_t>(tok) * num_experts;
  for (int e = tid; e < num_experts; e += 256) {
    const bool ok = (!mask_before) || (res_mask[e] != 0u);
    if (ok) {
      const float l = row[e];
      const float sc = sigmoidf_moe(l);
      const float b = (router_biases != nullptr) ? router_biases[e] : 0.0f;
      float key = (bias_on_logits ? l : sc) + b;
      if (isnan(key)) key = INFINITY;
      sm_scores[e] = sc;
      sm_keys[e] = key;
    } else {
      sm_scores[e] = 0.0f;
      sm_keys[e] = -FLT_MAX;
    }
  }
  __syncthreads();

  int* ids_out = topk_ids + static_cast<std::size_t>(tok) * topk;
  float* w_out = topk_weights + static_cast<std::size_t>(tok) * topk;

  float sum_w = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float best_v = -FLT_MAX;
    int best_e = num_experts;
    for (int e = tid; e < num_experts; e += 256) {
      const float v = sm_keys[e];
      if (v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      sm_best_val[warp] = best_v;
      sm_best_id[warp] = best_e;
    }
    __syncthreads();

    if (tid == 0) {
      float gv = -FLT_MAX;
      int ge = 0;
      for (int w = 0; w < 8; ++w) {
        if (sm_best_val[w] > gv || (sm_best_val[w] == gv && sm_best_id[w] < ge)) {
          gv = sm_best_val[w];
          ge = sm_best_id[w];
        }
      }
      ids_out[k] = ge;
      const float sw = sm_scores[ge];
      w_out[k] = sw;
      sum_w += sw;
      sm_keys[ge] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
    for (int k = 0; k < topk; ++k) {
      const int eid = ids_out[k];
      const bool keep = (res_mask == nullptr) || (res_mask[eid] != 0u);
      w_out[k] = keep ? (w_out[k] * inv_sum) : 0.0f;
    }
  }
}

// ── Software-pipelined mx4_i8 + __dp4a Multi-Expert kernels (768 -> 4096 -> 768) ─────────────

template <bool X16>
__global__ void __launch_bounds__(256) mxfp4_multi_w1_dp4a_kernel(
    MultiExpertBatch batch,
    const float* __restrict__ x_latent_all,
    std::uint8_t* __restrict__ act_multi_bytes,
    float clamp_scale, float inv_clamp_scale) {
  __shared__ __align__(16) std::int8_t xq[768];
  __shared__ __align__(16) std::int8_t xr[X16 ? 768 : 16];
  __shared__ float xsc[6];
  __shared__ __align__(16) float hs[128];

  const int e = static_cast<int>(blockIdx.y);
  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  if (base == nullptr) return;
  const int tok = batch.tok_ids[e];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int chunk = static_cast<int>(blockIdx.x);

  const std::uint8_t* wb = base;
  const std::uint8_t* sb = base + 4096ULL * 384ULL;

  std::uint32_t wvn[4][3], evn[4][3];
  mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16, lane, wvn, evn);

  if (warp < 6) {
    const float4 xv = *reinterpret_cast<const float4*>(
        x_latent_all + static_cast<std::size_t>(tok) * 768ULL + warp * 128 + lane * 4);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    *reinterpret_cast<std::uint32_t*>(xq + warp * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(xr + warp * 128 + lane * 4) = wl;
    if (lane == 0) xsc[warp] = sc;
  }
  __syncthreads();

  int2 xh[3], xlo[3];
  float xl[3];
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    xh[it] = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
    if constexpr (X16) xlo[it] = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
    else xlo[it] = make_int2(0, 0);
    xl[it] = xsc[it * 2 + (lane >> 4)];
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    std::uint32_t wv[4][3], ev[4][3];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int it = 0; it < 3; ++it) { wv[j][it] = wvn[j][it]; ev[j][it] = evn[j][it]; }
    if (g < 3) mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16 + (g + 1) * 4, lane, wvn, evn);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = 0.0f;
#pragma unroll
      for (int it = 0; it < 3; ++it) a = fmaf(mx4_dp4a_8<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
      const float sum = warp_sum_xor(a);
      if (lane == 0) hs[warp * 16 + g * 4 + j] = sum;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {
        clamped_relu2_val(hv.x, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.y, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.z, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.w, clamp_scale, inv_clamp_scale)};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    std::uint8_t* act_slot = act_multi_bytes + static_cast<std::size_t>(e) * kMxfp4ActSlotBytes;
    *reinterpret_cast<std::uint32_t*>(act_slot + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(act_slot + kMxfp4ActLoOff + chunk * 128 + lane * 4) = wl;
    if (lane == 0) reinterpret_cast<float*>(act_slot + kMxfp4ActScaleOff)[chunk] = sc;
  }
}

template <bool X16>
__global__ void __launch_bounds__(256) mxfp4_multi_w2_dp4a_kernel(
    MultiExpertBatch batch,
    const std::uint8_t* __restrict__ act_multi_bytes,
    float* __restrict__ partial_y) {
  constexpr int kRW = 2;
  __shared__ __align__(16) std::int8_t xq[4096];
  __shared__ __align__(16) std::int8_t xr[X16 ? 4096 : 16];
  __shared__ float xsc[32];

  const int e = static_cast<int>(blockIdx.y);
  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  if (base == nullptr) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r0 = static_cast<int>(blockIdx.x) * (8 * kRW) + warp * kRW;

  const std::uint8_t* wb = base + (4096ULL * 384ULL + 4096ULL * 24ULL);
  const std::uint8_t* sb = wb + 768ULL * 2048ULL;

  std::uint32_t wa[kRW][8], ea[kRW][8];
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 0, wa, ea);

  const std::uint8_t* act_slot = act_multi_bytes + static_cast<std::size_t>(e) * kMxfp4ActSlotBytes;
  *reinterpret_cast<uint4*>(xq + threadIdx.x * 16) =
      *reinterpret_cast<const uint4*>(act_slot + threadIdx.x * 16);
  if constexpr (X16) {
    *reinterpret_cast<uint4*>(xr + threadIdx.x * 16) =
        *reinterpret_cast<const uint4*>(act_slot + kMxfp4ActLoOff + threadIdx.x * 16);
  }
  if (threadIdx.x < 32) {
    xsc[threadIdx.x] = reinterpret_cast<const float*>(act_slot + kMxfp4ActScaleOff)[threadIdx.x];
  }
  __syncthreads();

  float acc[kRW] = {0.0f, 0.0f};
  std::uint32_t wb2[kRW][8], eb2[kRW][8];
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 8, wb2, eb2);
  mxfp4_w2_mul_half_4096<kRW, X16>(0, lane, xq, xr, xsc, wa, ea, acc);
  mxfp4_w2_mul_half_4096<kRW, X16>(8, lane, xq, xr, xsc, wb2, eb2, acc);

  const float rw = batch.weights[e];
  const std::size_t out_row_base = static_cast<std::size_t>(batch.out_slots[e]) * 768ULL;
#pragma unroll
  for (int j = 0; j < kRW; ++j) {
    const float v = warp_sum_xor(acc[j]) * rw;
    if (lane == 0) partial_y[out_row_base + r0 + j] = v;
  }
}

// ── Device-side residency table dp4a kernels (ZERO host sync for L1 hits / pinned MTP!) ─────
template <bool X16>
__global__ void __launch_bounds__(256) mxfp4_table_w1_dp4a_kernel(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ d_topk_ids,
    const float* __restrict__ x_latent_all,
    std::uint8_t* __restrict__ act_multi_bytes,
    int topk, float clamp_scale, float inv_clamp_scale) {
  __shared__ __align__(16) std::int8_t xq[768];
  __shared__ __align__(16) std::int8_t xr[X16 ? 768 : 16];
  __shared__ float xsc[6];
  __shared__ __align__(16) float hs[128];

  const int p = static_cast<int>(blockIdx.y);
  const int eid = d_topk_ids[p];
  const auto* base = static_cast<const std::uint8_t*>(d_exp_ptrs[eid]);
  if (base == nullptr) return;
  const int tok = p / topk;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int chunk = static_cast<int>(blockIdx.x);

  const std::uint8_t* wb = base;
  const std::uint8_t* sb = base + 4096ULL * 384ULL;

  std::uint32_t wvn[4][3], evn[4][3];
  mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16, lane, wvn, evn);

  if (warp < 6) {
    const float4 xv = *reinterpret_cast<const float4*>(
        x_latent_all + static_cast<std::size_t>(tok) * 768ULL + warp * 128 + lane * 4);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    *reinterpret_cast<std::uint32_t*>(xq + warp * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(xr + warp * 128 + lane * 4) = wl;
    if (lane == 0) xsc[warp] = sc;
  }
  __syncthreads();

  int2 xh[3], xlo[3];
  float xl[3];
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    xh[it] = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
    if constexpr (X16) xlo[it] = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
    else xlo[it] = make_int2(0, 0);
    xl[it] = xsc[it * 2 + (lane >> 4)];
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    std::uint32_t wv[4][3], ev[4][3];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int it = 0; it < 3; ++it) { wv[j][it] = wvn[j][it]; ev[j][it] = evn[j][it]; }
    if (g < 3) mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16 + (g + 1) * 4, lane, wvn, evn);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = 0.0f;
#pragma unroll
      for (int it = 0; it < 3; ++it) a = fmaf(mx4_dp4a_8<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
      const float sum = warp_sum_xor(a);
      if (lane == 0) hs[warp * 16 + g * 4 + j] = sum;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {
        clamped_relu2_val(hv.x, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.y, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.z, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.w, clamp_scale, inv_clamp_scale)};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    std::uint8_t* act_slot = act_multi_bytes + static_cast<std::size_t>(p) * kMxfp4ActSlotBytes;
    *reinterpret_cast<std::uint32_t*>(act_slot + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(act_slot + kMxfp4ActLoOff + chunk * 128 + lane * 4) = wl;
    if (lane == 0) reinterpret_cast<float*>(act_slot + kMxfp4ActScaleOff)[chunk] = sc;
  }
}

template <bool X16>
__global__ void __launch_bounds__(256) mxfp4_table_w2_dp4a_kernel(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const std::uint8_t* __restrict__ act_multi_bytes,
    float* __restrict__ partial_y) {
  constexpr int kRW = 2;
  __shared__ __align__(16) std::int8_t xq[4096];
  __shared__ __align__(16) std::int8_t xr[X16 ? 4096 : 16];
  __shared__ float xsc[32];

  const int p = static_cast<int>(blockIdx.y);
  const int eid = d_topk_ids[p];
  const auto* base = static_cast<const std::uint8_t*>(d_exp_ptrs[eid]);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r0 = static_cast<int>(blockIdx.x) * (8 * kRW) + warp * kRW;

  if (base == nullptr) return;
  const float rw = d_topk_weights[p];
  const std::size_t out_row_base = static_cast<std::size_t>(p) * 768ULL;
  if (rw == 0.0f) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < kRW; ++j) partial_y[out_row_base + r0 + j] = 0.0f;
    }
    return;
  }

  const std::uint8_t* wb = base + (4096ULL * 384ULL + 4096ULL * 24ULL);
  const std::uint8_t* sb = wb + 768ULL * 2048ULL;

  std::uint32_t wa[kRW][8], ea[kRW][8];
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 0, wa, ea);

  const std::uint8_t* act_slot = act_multi_bytes + static_cast<std::size_t>(p) * kMxfp4ActSlotBytes;
  *reinterpret_cast<uint4*>(xq + threadIdx.x * 16) =
      *reinterpret_cast<const uint4*>(act_slot + threadIdx.x * 16);
  if constexpr (X16) {
    *reinterpret_cast<uint4*>(xr + threadIdx.x * 16) =
        *reinterpret_cast<const uint4*>(act_slot + kMxfp4ActLoOff + threadIdx.x * 16);
  }
  if (threadIdx.x < 32) {
    xsc[threadIdx.x] = reinterpret_cast<const float*>(act_slot + kMxfp4ActScaleOff)[threadIdx.x];
  }
  __syncthreads();

  float acc[kRW] = {0.0f, 0.0f};
  std::uint32_t wb2[kRW][8], eb2[kRW][8];
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 8, wb2, eb2);
  mxfp4_w2_mul_half_4096<kRW, X16>(0, lane, xq, xr, xsc, wa, ea, acc);
  mxfp4_w2_mul_half_4096<kRW, X16>(8, lane, xq, xr, xsc, wb2, eb2, acc);

#pragma unroll
  for (int j = 0; j < kRW; ++j) {
    const float v = warp_sum_xor(acc[j]) * rw;
    if (lane == 0) partial_y[out_row_base + r0 + j] = v;
  }
}

// ── Deduplicated Shared-Expert dp4a Kernels (TB = 2..8 sharing same weights ONCE!) ──────────
template <int TB, bool X16>
__global__ void __launch_bounds__(256) mxfp4_multi_indexed_w1_dp4a_kernel(
    MultiIndexedBatch batch,
    const float* __restrict__ x_all,
    std::uint8_t* __restrict__ act_multi_bytes,
    float clamp_scale, float inv_clamp_scale) {
  __shared__ __align__(16) std::int8_t xq[TB * 768];
  __shared__ __align__(16) std::int8_t xr[X16 ? (TB * 768) : 16];
  __shared__ float xsc[TB * 6];
  __shared__ __align__(16) float hs[TB][128];

  const int e = static_cast<int>(blockIdx.y);
  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  if (base == nullptr) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int chunk = static_cast<int>(blockIdx.x);

  const std::uint8_t* wb = base;
  const std::uint8_t* sb = base + 4096ULL * 384ULL;

  // Quantize all TB*6 blocks of 128 floats cooperatively across 8 warps!
  for (int blk = warp; blk < TB * 6; blk += 8) {
    const int t = blk / 6;
    const int c = blk - t * 6;
    const int tok = batch.tok_ids[e][t];
    const float4 xv = *reinterpret_cast<const float4*>(
        x_all + static_cast<std::size_t>(tok) * 768ULL + c * 128 + lane * 4);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    *reinterpret_cast<std::uint32_t*>(xq + t * 768 + c * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(xr + t * 768 + c * 128 + lane * 4) = wl;
    if (lane == 0) xsc[t * 6 + c] = sc;
  }
  __syncthreads();

  // Process 16 rows/warp (2 rows at a time to keep register usage tight across TB<=8!)
  for (int g = 0; g < 8; ++g) {
    const int r0 = chunk * 128 + warp * 16 + g * 2;
    std::uint32_t wv[2][3], ev[2][3];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const std::size_t rw = static_cast<std::size_t>(r0 + j) * 384ULL;
      const std::size_t rs = static_cast<std::size_t>(r0 + j) * 24ULL;
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        wv[j][it] = *reinterpret_cast<const std::uint32_t*>(wb + rw + it * 128 + lane * 4);
        ev[j][it] = sb[rs + it * 8 + (lane >> 2)];
      }
    }
    // Decode E2M1 -> int8 ONCE and reuse across all TB tokens!
    int m0[2][3], m1[2][3];
    float wsc[2][3];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        m0[j][it] = mx4_i8(wv[j][it]);
        m1[j][it] = mx4_i8(wv[j][it] >> 16);
        wsc[j][it] = ue8m0_half_to_f32(ev[j][it]);
      }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int2 xh = *reinterpret_cast<const int2*>(xq + t * 768 + it * 256 + lane * 8);
        int2 xlo = make_int2(0, 0);
        if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + t * 768 + it * 256 + lane * 8);
        const float xl = xsc[t * 6 + it * 2 + (lane >> 4)];
        {
          int s = __dp4a(m0[0][it], xh.x, 0x4B400000);
          s = __dp4a(m1[0][it], xh.y, s);
          float fs = __uint_as_float(static_cast<std::uint32_t>(s)) - 12582912.0f;
          if constexpr (X16) {
            int l = __dp4a(m0[0][it], xlo.x, 0x4B400000);
            l = __dp4a(m1[0][it], xlo.y, l);
            fs = fmaf(fs, 256.0f, __uint_as_float(static_cast<std::uint32_t>(l)) - 12582912.0f);
          }
          a0 = fmaf(fs * wsc[0][it], xl, a0);
        }
        {
          int s = __dp4a(m0[1][it], xh.x, 0x4B400000);
          s = __dp4a(m1[1][it], xh.y, s);
          float fs = __uint_as_float(static_cast<std::uint32_t>(s)) - 12582912.0f;
          if constexpr (X16) {
            int l = __dp4a(m0[1][it], xlo.x, 0x4B400000);
            l = __dp4a(m1[1][it], xlo.y, l);
            fs = fmaf(fs, 256.0f, __uint_as_float(static_cast<std::uint32_t>(l)) - 12582912.0f);
          }
          a1 = fmaf(fs * wsc[1][it], xl, a1);
        }
      }
      const float s0 = warp_sum_xor(a0);
      const float s1 = warp_sum_xor(a1);
      if (lane == 0) {
        hs[t][warp * 16 + g * 2 + 0] = s0;
        hs[t][warp * 16 + g * 2 + 1] = s1;
      }
    }
  }
  __syncthreads();

  // Epilogue: each warp t < TB quantizes its 128 relu^2 outputs in parallel!
  if (warp < TB) {
    const int t = warp;
    const float4 hv = *reinterpret_cast<const float4*>(hs[t] + lane * 4);
    float v[4] = {
        clamped_relu2_val(hv.x, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.y, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.z, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.w, clamp_scale, inv_clamp_scale)};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    const std::size_t slot = static_cast<std::size_t>(e) * static_cast<std::size_t>(TB) + t;
    std::uint8_t* act_slot = act_multi_bytes + slot * kMxfp4ActSlotBytes;
    *reinterpret_cast<std::uint32_t*>(act_slot + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(act_slot + kMxfp4ActLoOff + chunk * 128 + lane * 4) = wl;
    if (lane == 0) reinterpret_cast<float*>(act_slot + kMxfp4ActScaleOff)[chunk] = sc;
  }
}

// Batched shared-expert dp4a W2 (TB = 2..8): reads weights ONCE across all TB tokens!
// Reads quantized activations directly from L1/L2 cache (tiny 4-8 KiB/tok -> 0 SMEM limit on sm_75 & sm_89!).
template <int TB, bool X16>
__global__ void __launch_bounds__(256) mxfp4_multi_indexed_w2_dp4a_kernel(
    MultiIndexedBatch batch,
    const std::uint8_t* __restrict__ act_multi_bytes,
    float* __restrict__ partial_y_all) {
  const int e = static_cast<int>(blockIdx.y);
  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  if (base == nullptr) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= 768) return;

  const std::uint8_t* wb = base + (4096ULL * 384ULL + 4096ULL * 24ULL) + static_cast<std::size_t>(row) * 2048ULL;
  const std::uint8_t* sb = base + (4096ULL * 384ULL + 4096ULL * 24ULL + 768ULL * 2048ULL) + static_cast<std::size_t>(row) * 128ULL;

  const std::uint8_t* act_base =
      act_multi_bytes + static_cast<std::size_t>(e) * static_cast<std::size_t>(TB) * kMxfp4ActSlotBytes;

  float acc[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  for (int it = 0; it < 16; ++it) {
    const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(wb + it * 128 + lane * 4);
    const float wsc = ue8m0_half_to_f32(sb[it * 8 + (lane >> 2)]);
    const int m0 = mx4_i8(w);
    const int m1 = mx4_i8(w >> 16);
    const int xoff = it * 256 + lane * 8;
    const int sc_idx = it * 2 + (lane >> 4);
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const std::uint8_t* ap = act_base + static_cast<std::size_t>(t) * kMxfp4ActSlotBytes;
      const int2 xh = *reinterpret_cast<const int2*>(ap + xoff);
      int s = __dp4a(m0, xh.x, 0x4B400000);
      s = __dp4a(m1, xh.y, s);
      float fs = __uint_as_float(static_cast<std::uint32_t>(s)) - 12582912.0f;
      if constexpr (X16) {
        const int2 xlo = *reinterpret_cast<const int2*>(ap + kMxfp4ActLoOff + xoff);
        int l = __dp4a(m0, xlo.x, 0x4B400000);
        l = __dp4a(m1, xlo.y, l);
        fs = fmaf(fs, 256.0f, __uint_as_float(static_cast<std::uint32_t>(l)) - 12582912.0f);
      }
      const float xl = reinterpret_cast<const float*>(ap + kMxfp4ActScaleOff)[sc_idx];
      acc[t] = fmaf(fs * wsc, xl, acc[t]);
    }
  }

#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float v = warp_sum_xor(acc[t]) * batch.weights[e][t];
    if (lane == 0) {
      partial_y_all[static_cast<std::size_t>(batch.out_slots[e][t]) * 768ULL + row] = v;
    }
  }
}

// ── General Half2 fallback kernels (for non-768x4096 geometries, e.g., Flash-422B / unit tests) ──

template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_w1_clamped_relu2_f32_kernel(
    MultiExpertBatch batch,
    const float* __restrict__ x_latent_all,
    float* __restrict__ act_multi,
    int M, int K,
    std::size_t w1_w_bytes,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tok = batch.tok_ids[e];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(
      x_latent_all + static_cast<std::size_t>(tok) * static_cast<std::size_t>(K));
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const std::uint8_t* w1_w = base;
  const std::uint8_t* w1_s = base + w1_w_bytes;
  const int n_blocks = K >> 5;

  const std::uint8_t* w_row = w1_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w1_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float v = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane);
  if (lane == 0) {
    act_multi[static_cast<std::size_t>(e) * static_cast<std::size_t>(M) + row] =
        clamped_relu2_val(v, clamp_scale, inv_clamp_scale);
  }
}

template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_w2_f32_kernel(
    MultiExpertBatch batch,
    const float* __restrict__ act_multi,
    float* __restrict__ partial_y,
    int M, int K,
    std::size_t w2_w_off, std::size_t w2_s_off) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(
      act_multi + static_cast<std::size_t>(e) * static_cast<std::size_t>(K));
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const std::uint8_t* w2_w = base + w2_w_off;
  const std::uint8_t* w2_s = base + w2_s_off;
  const int n_blocks = K >> 5;

  const std::uint8_t* w_row = w2_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w2_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float val = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane) * batch.weights[e];
  if (lane == 0) {
    partial_y[static_cast<std::size_t>(batch.out_slots[e]) * static_cast<std::size_t>(M) + row] = val;
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_indexed_w1_clamped_relu2_f32_kernel(
    IndexedExpertRun run,
    const float* __restrict__ x_all,
    float* __restrict__ act_batch,
    int M, int K,
    std::size_t w1_w_bytes,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float2* x2 = reinterpret_cast<const float2*>(
        x_all + static_cast<std::size_t>(run.tok_ids[t]) * static_cast<std::size_t>(K));
    __half2* dst = sm_x2 + t * k2;
    for (int i = tid; i < k2; i += kThreads) {
      dst[i] = __float22half2_rn(x2[i]);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(run.ptr);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row = base + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w1_w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      act_batch[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] =
          clamped_relu2_val(acc[t], clamp_scale, inv_clamp_scale);
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_indexed_w2_f32_kernel(
    IndexedExpertRun run,
    const float* __restrict__ act_batch,
    float* __restrict__ partial_y_all,
    int M, int K,
    std::size_t w2_w_off, std::size_t w2_s_off) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(act_batch);
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(run.ptr);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row =
      base + w2_w_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w2_s_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      partial_y_all[static_cast<std::size_t>(run.out_slots[t]) * static_cast<std::size_t>(M) + row] =
          acc[t] * run.weights[t];
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_indexed_w1_clamped_relu2_f32_kernel(
    MultiIndexedBatch batch,
    const float* __restrict__ x_all,
    float* __restrict__ act_multi,
    int M, int K,
    std::size_t w1_w_bytes,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float2* x2 = reinterpret_cast<const float2*>(
        x_all + static_cast<std::size_t>(batch.tok_ids[e][t]) * static_cast<std::size_t>(K));
    __half2* dst = sm_x2 + t * k2;
    for (int i = tid; i < k2; i += kThreads) {
      dst[i] = __float22half2_rn(x2[i]);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row = base + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w1_w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
    const std::size_t base_row = static_cast<std::size_t>(e) * static_cast<std::size_t>(TB);
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      act_multi[(base_row + static_cast<std::size_t>(t)) * static_cast<std::size_t>(M) + row] =
          clamped_relu2_val(acc[t], clamp_scale, inv_clamp_scale);
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_indexed_w2_f32_kernel(
    MultiIndexedBatch batch,
    const float* __restrict__ act_multi,
    float* __restrict__ partial_y_all,
    int M, int K,
    std::size_t w2_w_off, std::size_t w2_s_off) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(
      act_multi + static_cast<std::size_t>(e) * static_cast<std::size_t>(TB) * static_cast<std::size_t>(K));
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row =
      base + w2_w_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w2_s_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      partial_y_all[static_cast<std::size_t>(batch.out_slots[e][t]) * static_cast<std::size_t>(M) + row] =
          acc[t] * batch.weights[e][t];
    }
  }
}

__global__ void reduce_canonical_latent_kernel(
    const float* __restrict__ partial_y_all,
    float* __restrict__ y_out,
    int topk, int latent_dim) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= latent_dim) return;
  const std::size_t base_slot = static_cast<std::size_t>(tok) * static_cast<std::size_t>(topk);
  float sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    sum += partial_y_all[(base_slot + static_cast<std::size_t>(k)) * static_cast<std::size_t>(latent_dim) + i];
  }
  y_out[static_cast<std::size_t>(tok) * static_cast<std::size_t>(latent_dim) + i] = sum;
}

}  // namespace

void launch_moe_sigmoid_bias_topk_f32(
    const float* logits, const float* router_biases, const std::uint8_t* residency_mask,
    int* topk_ids, float* topk_weights, int T, int num_experts, int topk,
    float routed_scale, RouterBiasSpace bias_space, float sticky_bias, cudaStream_t stream) {
  moe_sigmoid_bias_topk_f32_kernel<<<T, 256, 0, stream>>>(
      logits, router_biases, residency_mask, topk_ids, topk_weights,
      num_experts, topk, routed_scale, bias_space == RouterBiasSpace::Logit ? 1 : 0, sticky_bias);
}

void launch_moe_mtp_router_topk_f32(
    const float* logits, const float* router_biases, const std::uint8_t* res_mask,
    int* topk_ids, float* topk_weights, int T, int num_experts, int topk,
    float routed_scale, RouterBiasSpace bias_space, int router_mode, cudaStream_t stream) {
  if (T <= 0 || topk <= 0) return;
  moe_mtp_router_topk_f32_kernel<<<T, 256, 0, stream>>>(
      logits, router_biases, res_mask, topk_ids, topk_weights,
      num_experts, topk, routed_scale, bias_space == RouterBiasSpace::Logit ? 1 : 0, router_mode);
}

void launch_moe_mxfp4_expert_f32(
    const void* expert_blob, const float* x_latent, float* act_scratch, float* y_latent_accum,
    int latent_dim, int expert_hidden_dim, float clamp_scale, float route_weight,
    cudaStream_t stream, bool use_x16) {
  const auto* base = static_cast<const std::uint8_t*>(expert_blob);
  if (latent_dim == 768 && expert_hidden_dim == 4096) {
    auto* act_bytes = reinterpret_cast<std::uint8_t*>(act_scratch);
    const float inv_clamp = 1.0f / clamp_scale;
    if (use_x16) {
      mxfp4_w1_dp4a_single_kernel<true><<<32, 256, 0, stream>>>(
          base, x_latent, act_bytes, clamp_scale, inv_clamp);
      mxfp4_w2_dp4a_single_kernel<true, true><<<48, 256, 0, stream>>>(
          base, act_bytes, y_latent_accum, route_weight);
    } else {
      mxfp4_w1_dp4a_single_kernel<false><<<32, 256, 0, stream>>>(
          base, x_latent, act_bytes, clamp_scale, inv_clamp);
      mxfp4_w2_dp4a_single_kernel<false, true><<<48, 256, 0, stream>>>(
          base, act_bytes, y_latent_accum, route_weight);
    }
    return;
  }

  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);

  const std::uint8_t* w1_w = base;
  const std::uint8_t* w1_s = base + w1_w_bytes;
  const std::uint8_t* w2_w = base + w1_w_bytes + w1_s_bytes;
  const std::uint8_t* w2_s = base + w1_w_bytes + w1_s_bytes + w2_w_bytes;

  launch_mxfp4_w1_clamped_relu2_f32(
      w1_w, w1_s, x_latent, act_scratch, expert_hidden_dim, latent_dim,
      clamp_scale, /*route_weight=*/1.0f, stream);
  launch_mxfp4_gemv_add_f32(
      w2_w, w2_s, act_scratch, y_latent_accum, latent_dim, expert_hidden_dim,
      /*out_scale=*/route_weight, stream);
}

void launch_moe_mxfp4_multi_expert_partial_f32(
    const MultiExpertBatch& batch,
    const float* x_latent,
    float* act_scratch_multi,
    float* partial_y_multi,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream,
    bool use_x16) {
  if (batch.count <= 0) return;
  if (latent_dim == 768 && expert_hidden_dim == 4096) {
    auto* act_bytes = reinterpret_cast<std::uint8_t*>(act_scratch_multi);
    const float inv_clamp = 1.0f / clamp_scale;
    if (use_x16) {
      mxfp4_multi_w1_dp4a_kernel<true><<<dim3(32, batch.count), 256, 0, stream>>>(
          batch, x_latent, act_bytes, clamp_scale, inv_clamp);
      mxfp4_multi_w2_dp4a_kernel<true><<<dim3(48, batch.count), 256, 0, stream>>>(
          batch, act_bytes, partial_y_multi);
    } else {
      mxfp4_multi_w1_dp4a_kernel<false><<<dim3(32, batch.count), 256, 0, stream>>>(
          batch, x_latent, act_bytes, clamp_scale, inv_clamp);
      mxfp4_multi_w2_dp4a_kernel<false><<<dim3(48, batch.count), 256, 0, stream>>>(
          batch, act_bytes, partial_y_multi);
    }
    return;
  }

  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::size_t w2_w_off = w1_w_bytes + w1_s_bytes;
  const std::size_t w2_s_off = w2_w_off + w2_w_bytes;

  constexpr int kWarpsW1 = 8;
  constexpr int kWarpsW2 = 4;
  const dim3 g1((expert_hidden_dim + kWarpsW1 - 1) / kWarpsW1, batch.count);
  const std::size_t sm1 = static_cast<std::size_t>(latent_dim) * sizeof(__half);
  mxfp4_multi_w1_clamped_relu2_f32_kernel<kWarpsW1><<<g1, kWarpsW1 * 32, sm1, stream>>>(
      batch, x_latent, act_scratch_multi, expert_hidden_dim, latent_dim,
      w1_w_bytes, clamp_scale, 1.0f / clamp_scale);

  const dim3 g2((latent_dim + kWarpsW2 - 1) / kWarpsW2, batch.count);
  const std::size_t sm2 = static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
  mxfp4_multi_w2_f32_kernel<kWarpsW2><<<g2, kWarpsW2 * 32, sm2, stream>>>(
      batch, act_scratch_multi, partial_y_multi, latent_dim, expert_hidden_dim,
      w2_w_off, w2_s_off);
}

void launch_moe_mxfp4_table_dp4a_f32(
    const void* const* d_exp_ptrs,
    const int* d_topk_ids,
    const float* d_topk_weights,
    const float* d_x_latent_all,
    float* act_scratch_multi,
    float* partial_y_all,
    int TB, int topk,
    float clamp_scale,
    cudaStream_t stream,
    bool use_x16) {
  const int np = TB * topk;
  if (np <= 0) return;
  auto* act_bytes = reinterpret_cast<std::uint8_t*>(act_scratch_multi);
  const float inv_clamp = 1.0f / clamp_scale;
  if (use_x16) {
    mxfp4_table_w1_dp4a_kernel<true><<<dim3(32, np), 256, 0, stream>>>(
        d_exp_ptrs, d_topk_ids, d_x_latent_all, act_bytes, topk, clamp_scale, inv_clamp);
    mxfp4_table_w2_dp4a_kernel<true><<<dim3(48, np), 256, 0, stream>>>(
        d_exp_ptrs, d_topk_ids, d_topk_weights, act_bytes, partial_y_all);
  } else {
    mxfp4_table_w1_dp4a_kernel<false><<<dim3(32, np), 256, 0, stream>>>(
        d_exp_ptrs, d_topk_ids, d_x_latent_all, act_bytes, topk, clamp_scale, inv_clamp);
    mxfp4_table_w2_dp4a_kernel<false><<<dim3(48, np), 256, 0, stream>>>(
        d_exp_ptrs, d_topk_ids, d_topk_weights, act_bytes, partial_y_all);
  }
}

void launch_moe_mxfp4_multi_indexed_batch_f32(
    const MultiIndexedBatch& batch,
    const float* x_latent_all,
    float* act_scratch_multi,
    float* partial_y_all,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream,
    bool use_x16) {
  if (batch.num_experts <= 0) return;
  if (latent_dim == 768 && expert_hidden_dim == 4096) {
    auto* act_bytes = reinterpret_cast<std::uint8_t*>(act_scratch_multi);
    const float inv_clamp = 1.0f / clamp_scale;
    const dim3 g1(32, batch.num_experts);
    const dim3 g2(768 / 8, batch.num_experts);

    auto run_tb = [&](auto tb_tag) {
      constexpr int kTB = decltype(tb_tag)::value;
      if (use_x16) {
        mxfp4_multi_indexed_w1_dp4a_kernel<kTB, true><<<g1, 256, 0, stream>>>(
            batch, x_latent_all, act_bytes, clamp_scale, inv_clamp);
        mxfp4_multi_indexed_w2_dp4a_kernel<kTB, true><<<g2, 256, 0, stream>>>(
            batch, act_bytes, partial_y_all);
      } else {
        mxfp4_multi_indexed_w1_dp4a_kernel<kTB, false><<<g1, 256, 0, stream>>>(
            batch, x_latent_all, act_bytes, clamp_scale, inv_clamp);
        mxfp4_multi_indexed_w2_dp4a_kernel<kTB, false><<<g2, 256, 0, stream>>>(
            batch, act_bytes, partial_y_all);
      }
    };
    switch (batch.tb) {
      case 2: run_tb(std::integral_constant<int, 2>{}); break;
      case 3: run_tb(std::integral_constant<int, 3>{}); break;
      case 4: run_tb(std::integral_constant<int, 4>{}); break;
      case 5: run_tb(std::integral_constant<int, 5>{}); break;
      case 6: run_tb(std::integral_constant<int, 6>{}); break;
      case 7: run_tb(std::integral_constant<int, 7>{}); break;
      default: run_tb(std::integral_constant<int, 8>{}); break;
    }
    return;
  }

  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::size_t w2_w_off = w1_w_bytes + w1_s_bytes;
  const std::size_t w2_s_off = w2_w_off + w2_w_bytes;

  constexpr int kWarpsW1 = 8;
  constexpr int kWarpsW2 = 4;
  const dim3 g1((expert_hidden_dim + kWarpsW1 - 1) / kWarpsW1, batch.num_experts);
  const dim3 g2((latent_dim + kWarpsW2 - 1) / kWarpsW2, batch.num_experts);
  const float inv_clamp = 1.0f / clamp_scale;

  auto dispatch = [&](auto tag) {
    constexpr int kTB = decltype(tag)::value;
    const std::size_t sm1 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(latent_dim) * sizeof(__half);
    const std::size_t sm2 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
    mxfp4_multi_indexed_w1_clamped_relu2_f32_kernel<kTB, kWarpsW1><<<g1, kWarpsW1 * 32, sm1, stream>>>(
        batch, x_latent_all, act_scratch_multi, expert_hidden_dim, latent_dim,
        w1_w_bytes, clamp_scale, inv_clamp);
    mxfp4_multi_indexed_w2_f32_kernel<kTB, kWarpsW2><<<g2, kWarpsW2 * 32, sm2, stream>>>(
        batch, act_scratch_multi, partial_y_all, latent_dim, expert_hidden_dim,
        w2_w_off, w2_s_off);
  };

  if (batch.tb == 2) dispatch(std::integral_constant<int, 2>{});
  else if (batch.tb == 3) dispatch(std::integral_constant<int, 3>{});
  else dispatch(std::integral_constant<int, 4>{});
}

void launch_moe_mxfp4_indexed_batch_f32(
    const IndexedExpertRun& run,
    const float* x_latent_all,
    float* act_scratch_batch,
    float* partial_y_all,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream) {
  if (run.count <= 0) return;
  if (latent_dim == 768 && expert_hidden_dim == 4096) {
    if (run.count == 1) {
      MultiExpertBatch mb{};
      mb.count = 1;
      mb.ptrs[0] = run.ptr;
      mb.tok_ids[0] = run.tok_ids[0];
      mb.out_slots[0] = run.out_slots[0];
      mb.weights[0] = run.weights[0];
      launch_moe_mxfp4_multi_expert_partial_f32(
          mb, x_latent_all, act_scratch_batch, partial_y_all,
          latent_dim, expert_hidden_dim, clamp_scale, stream);
      return;
    }
    MultiIndexedBatch sb{};
    sb.num_experts = 1;
    sb.tb = run.count;
    sb.ptrs[0] = run.ptr;
    for (int t = 0; t < run.count; ++t) {
      sb.tok_ids[0][t] = run.tok_ids[t];
      sb.out_slots[0][t] = run.out_slots[t];
      sb.weights[0][t] = run.weights[t];
    }
    launch_moe_mxfp4_multi_indexed_batch_f32(
        sb, x_latent_all, act_scratch_batch, partial_y_all,
        latent_dim, expert_hidden_dim, clamp_scale, stream);
    return;
  }

  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::size_t w2_w_off = w1_w_bytes + w1_s_bytes;
  const std::size_t w2_s_off = w2_w_off + w2_w_bytes;

  constexpr int kWarps = 4;
  const int b1 = (expert_hidden_dim + kWarps - 1) / kWarps;
  const int b2 = (latent_dim + kWarps - 1) / kWarps;
  const float inv_clamp = 1.0f / clamp_scale;

  auto dispatch = [&](auto tag) {
    constexpr int kTB = decltype(tag)::value;
    const std::size_t sm1 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(latent_dim) * sizeof(__half);
    const std::size_t sm2 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
    mxfp4_indexed_w1_clamped_relu2_f32_kernel<kTB, kWarps><<<b1, kWarps * 32, sm1, stream>>>(
        run, x_latent_all, act_scratch_batch, expert_hidden_dim, latent_dim,
        w1_w_bytes, clamp_scale, inv_clamp);
    mxfp4_indexed_w2_f32_kernel<kTB, kWarps><<<b2, kWarps * 32, sm2, stream>>>(
        run, act_scratch_batch, partial_y_all, latent_dim, expert_hidden_dim,
        w2_w_off, w2_s_off);
  };

  if (run.count == 1) dispatch(std::integral_constant<int, 1>{});
  else if (run.count == 2) dispatch(std::integral_constant<int, 2>{});
  else if (run.count == 3) dispatch(std::integral_constant<int, 3>{});
  else dispatch(std::integral_constant<int, 4>{});
}

void launch_moe_reduce_latent_f32(
    const float* partial_y_all, float* y_latent_out,
    int T, int topk, int latent_dim, cudaStream_t stream) {
  const dim3 grid((latent_dim + 255) / 256, T);
  reduce_canonical_latent_kernel<<<grid, 256, 0, stream>>>(
      partial_y_all, y_latent_out, topk, latent_dim);
}

void launch_moe_mxfp4_expert_batch_f32(
    const void* expert_blob, const float* x_latent_batch, float* act_scratch_batch,
    float* y_latent_accum_batch, int TB, int latent_dim, int expert_hidden_dim,
    float clamp_scale, const float* route_weights, cudaStream_t stream) {
  if (TB <= 0) return;
  if (TB == 1) {
    launch_moe_mxfp4_expert_f32(
        expert_blob, x_latent_batch, act_scratch_batch, y_latent_accum_batch,
        latent_dim, expert_hidden_dim, clamp_scale, route_weights[0], stream);
    return;
  }

  const auto* base = static_cast<const std::uint8_t*>(expert_blob);
  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::uint8_t* w1_w = base;
  const std::uint8_t* w1_s = base + w1_w_bytes;
  const std::uint8_t* w2_w = base + w1_w_bytes + w1_s_bytes;
  const std::uint8_t* w2_s = base + w1_w_bytes + w1_s_bytes + w2_w_bytes;

  float4 rw4{route_weights[0],
             TB > 1 ? route_weights[1] : 0.0f,
             TB > 2 ? route_weights[2] : 0.0f,
             TB > 3 ? route_weights[3] : 0.0f};
  constexpr int kWarps = 4;
  const int b1 = (expert_hidden_dim + kWarps - 1) / kWarps;
  const int b2 = (latent_dim + kWarps - 1) / kWarps;
  const float inv_clamp = 1.0f / clamp_scale;

  auto dispatch = [&](auto tag) {
    constexpr int kTB = decltype(tag)::value;
    const std::size_t sm1 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(latent_dim) * sizeof(__half);
    const std::size_t sm2 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
    mxfp4_w1_clamped_relu2_batch_f32_kernel<kTB, kWarps><<<b1, kWarps * 32, sm1, stream>>>(
        w1_w, w1_s, x_latent_batch, act_scratch_batch, expert_hidden_dim, latent_dim,
        clamp_scale, inv_clamp, rw4);
    mxfp4_w2_accum_batch_f32_kernel<kTB, kWarps><<<b2, kWarps * 32, sm2, stream>>>(
        w2_w, w2_s, act_scratch_batch, y_latent_accum_batch, latent_dim, expert_hidden_dim);
  };

  if (TB == 2) dispatch(std::integral_constant<int, 2>{});
  else if (TB == 3) dispatch(std::integral_constant<int, 3>{});
  else dispatch(std::integral_constant<int, 4>{});
}

}  // namespace lechaton::kernels
