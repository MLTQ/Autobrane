#include "kernels/dense/bitplane_lmhead.h"

#include "core/device.h"
#include "kernels/common/math.cuh"

#include <cmath>
#include <stdexcept>

namespace qwunner::kernels {
namespace {

inline constexpr std::size_t align256(std::size_t x) noexcept { return (x + 255ull) & ~255ull; }

struct BpWsLayout {
  int* qx_even;             // [8, K/8] int32 (4 int8 even elements per word)
  int* qx_odd;              // [8, K/8] int32 (4 int8 odd elements per word)
  float* qx_scale;          // [8, K/32]
  int* qx_bias;             // [8, K/32] (= 8 * sum(qx))
  float* x_norm;            // [8, K/256] (L2 norm of x per 256-elem block, rounded up)
  float* x_qerr;            // [8, K/256] (L2 norm of (x - qx_deq) per 256-elem block, rounded up)
  __half* err_fp16;         // [8, N]     per-row Stage-1 upper-bound error radius
  std::uint32_t* max_lb_u;  // [8]        ordered-uint32 max guaranteed lower bound
  unsigned int* surv_cnt;   // [8]        number of surviving rows per token
  std::int32_t* surv_rows;  // [8, kBpMaxSurv] surviving row indices
};

inline BpWsLayout parse_bp_ws(void* base, std::int32_t n, std::int32_t k) noexcept {
  auto* p = static_cast<std::uint8_t*>(base);
  const std::size_t T = kBpMaxTokens;
  const std::size_t ng = static_cast<std::size_t>(k >> 5);
  const std::size_t nb = static_cast<std::size_t>(k >> 8);
  BpWsLayout ws{};
  ws.qx_even = reinterpret_cast<int*>(p);
  p += align256(T * static_cast<std::size_t>(k >> 3) * sizeof(int));
  ws.qx_odd = reinterpret_cast<int*>(p);
  p += align256(T * static_cast<std::size_t>(k >> 3) * sizeof(int));
  ws.qx_scale = reinterpret_cast<float*>(p);
  p += align256(T * ng * sizeof(float));
  ws.qx_bias = reinterpret_cast<int*>(p);
  p += align256(T * ng * sizeof(int));
  ws.x_norm = reinterpret_cast<float*>(p);
  p += align256(T * nb * sizeof(float));
  ws.x_qerr = reinterpret_cast<float*>(p);
  p += align256(T * nb * sizeof(float));
  ws.err_fp16 = reinterpret_cast<__half*>(p);
  p += align256(T * static_cast<std::size_t>(n) * sizeof(__half));
  ws.max_lb_u = reinterpret_cast<std::uint32_t*>(p);
  p += align256(T * sizeof(std::uint32_t));
  ws.surv_cnt = reinterpret_cast<unsigned int*>(p);
  p += align256(T * sizeof(unsigned int));
  ws.surv_rows = reinterpret_cast<std::int32_t*>(p);
  return ws;
}

__device__ __forceinline__ std::uint32_t bp_float_to_ordered_u32(float f) {
  if (f == 0.0f) f = 0.0f;
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float bp_ordered_u32_to_float(std::uint32_t o) {
  const std::uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

// Load-time quantization: 1 warp per row, quantizes BF16 [N, K] into exact lossless split
// Q8_0 (q in [-119, +119] = 16 * q_hi + q_lo) + per-256-elem L2 norms rho_lo & rho_hi.
__global__ void quantize_bf16_to_bp_q8_kernel(const __nv_bfloat16* __restrict__ src,
                                              std::uint8_t* __restrict__ hi4,
                                              std::uint8_t* __restrict__ lo4,
                                              __half* __restrict__ d_out,
                                              __half* __restrict__ rho_lo_out,
                                              __half* __restrict__ rho_hi_out, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (row >= N) return;

  const __nv_bfloat16* srow = src + static_cast<std::int64_t>(row) * K;
  std::uint8_t* hi_row = hi4 + static_cast<std::int64_t>(row) * (K >> 1);
  std::uint8_t* lo_row = lo4 + static_cast<std::int64_t>(row) * (K >> 1);
  __half* d_row = d_out + static_cast<std::int64_t>(row) * (K >> 5);
  __half* rlo_row = rho_lo_out + static_cast<std::int64_t>(row) * (K >> 8);
  __half* rhi_row = rho_hi_out + static_cast<std::int64_t>(row) * (K >> 8);

  const int n_blocks = K >> 8;  // 256-elem Cauchy-Schwarz blocks (8 for K=2048)
  for (int b = 0; b < n_blocks; ++b) {
    float ss_lo = 0.f;
    float ss_hi = 0.f;
    for (int sub = 0; sub < 8; ++sub) {
      const int g = b * 8 + sub;
      const float v = __bfloat162float(srow[g * 32 + lane]);
      const float amax = warp_max(fabsf(v));
      const __half dh = __float2half_rn(amax > 0.f ? (amax / 119.0f) : 0.0f);
      const float d = __half2float(dh);
      const float inv = (amax > 0.f && d > 0.f) ? (1.0f / d) : 0.0f;
      if (lane == 0) d_row[g] = dh;

      int q = max(-119, min(119, static_cast<int>(rintf(v * inv))));
      // Exact lossless split for q in [-119, +119]:
      //   q_hi in [-7, +7], q_lo = q - 16 * q_hi in [-8, +7].
      const int q_hi = ((q + 136) >> 4) - 8;
      const int q_lo = q - 16 * q_hi;
      const float w_lo = d * static_cast<float>(q_lo);
      const float w_hi = d * static_cast<float>(16 * q_hi);
      ss_lo = fmaf(w_lo, w_lo, ss_lo);
      ss_hi = fmaf(w_hi, w_hi, ss_hi);

      const int u_hi = q_hi + 8;  // [1..15]
      const int u_lo = q_lo + 8;  // [0..15]
      const int u_hi_odd = __shfl_xor_sync(0xffffffffu, u_hi, 1);
      const int u_lo_odd = __shfl_xor_sync(0xffffffffu, u_lo, 1);
      if ((lane & 1) == 0) {
        hi_row[g * 16 + (lane >> 1)] =
            static_cast<std::uint8_t>((u_hi & 0xFu) | ((u_hi_odd & 0xFu) << 4));
        lo_row[g * 16 + (lane >> 1)] =
            static_cast<std::uint8_t>((u_lo & 0xFu) | ((u_lo_odd & 0xFu) << 4));
      }
    }
    ss_lo = warp_sum(ss_lo);
    ss_hi = warp_sum(ss_hi);
    if (lane == 0) {
      // Pad upward by 1.005x so FP16 quantization of rho is a guaranteed upper bound!
      rlo_row[b] = __float2half_rn(sqrtf(ss_lo) * 1.005f);
      rhi_row[b] = __float2half_rn(sqrtf(ss_hi) * 1.005f);
    }
  }
}

// Stage 0 (< 2 us): quantize x[0..T-1, 0..K-1] into group-32 INT8 even/odd words + per-256 norms,
// and initialize max_lb_u / surv_cnt.
__global__ void bp_prep_x_kernel(const __nv_bfloat16* __restrict__ x, int T, int K,
                                 BpWsLayout ws) {
  const int t = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.x);  // 256-elem block index in [0..K/256)
  const int lane = threadIdx.x & 31;
  const int n_blocks = K >> 8;
  const int n_groups = K >> 5;
  if (t >= T || b >= n_blocks) return;

  if (b == 0 && lane == 0) {
    ws.max_lb_u[t] = 0u;  // -inf in ordered u32
    ws.surv_cnt[t] = 0u;
  }

  const __nv_bfloat16* xt = x + static_cast<std::int64_t>(t) * K;
  float ss_x = 0.f;
  float ss_err = 0.f;

  for (int sub = 0; sub < 8; ++sub) {
    const int g = b * 8 + sub;
    const float v = __bfloat162float(xt[g * 32 + lane]);
    const float amax = warp_max(fabsf(v));
    const float sc = (amax > 0.f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, static_cast<int>(rintf(v * inv))));
    const float dx = v - static_cast<float>(q) * sc;
    ss_x = fmaf(v, v, ss_x);
    ss_err = fmaf(dx, dx, ss_err);

    const int sum_q = static_cast<int>(warp_sum(static_cast<float>(q)));
    if (lane == 0) {
      ws.qx_scale[t * n_groups + g] = sc;
      ws.qx_bias[t * n_groups + g] = sum_q * 8;
    }

    // Pack 4 consecutive even elements (lanes 0,2,4,6 -> word 0; 8,10,12,14 -> word 1; ...)
    // and 4 consecutive odd elements into int32 words matching hi4 nibble order!
    const int q_b = static_cast<int>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
    const int q_p2 = __shfl_xor_sync(0xffffffffu, q_b, 2);
    const int q_p4 = __shfl_xor_sync(0xffffffffu, q_b, 4);
    const int q_p6 = __shfl_xor_sync(0xffffffffu, q_b, 6);
    if ((lane & 7) == 0) {
      const int w_idx = (t * n_groups + g) * 4 + (lane >> 3);
      ws.qx_even[w_idx] = q_b | (q_p2 << 8) | (q_p4 << 16) | (q_p6 << 24);
    } else if ((lane & 7) == 1) {
      const int w_idx = (t * n_groups + g) * 4 + (lane >> 3);
      ws.qx_odd[w_idx] = q_b | (q_p2 << 8) | (q_p4 << 16) | (q_p6 << 24);
    }
  }
  ss_x = warp_sum(ss_x);
  ss_err = warp_sum(ss_err);
  if (lane == 0) {
    ws.x_norm[t * n_blocks + b] = sqrtf(ss_x) * 1.005f;
    ws.x_qerr[t * n_blocks + b] = sqrtf(ss_err) * 1.005f;
  }
}

// Stage 1 (persistent 512-CTA SMEM-cached x + LDS.128 + __dp4a):
// Loads quantized x ONCE per CTA into SMEM (512 times instead of 31,040 -> 60x less L2 traffic!),
// streams ONLY hi4 + d + rho_lo/rho_hi (1.76x less DRAM than FP8_ROW!), and reduces max_lb in
// registers with ONE single atomicMax per CTA at the end!
template <int TN>
__global__ void __launch_bounds__(256)
    bp_stage1_kernel(BitPlaneLmHeadView w, BpWsLayout ws, float* __restrict__ logits, int T_dyn) {
  constexpr int kWarps = 8;
  constexpr int kT = (TN > 0) ? TN : kBpMaxTokens;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int Tn = (TN > 0) ? TN : T_dyn;
  const int K = w.k;
  const int n_groups = K >> 5;
  const int n_blocks = K >> 8;

  // Cache qx_even/qx_odd/qx_scale/qx_bias/x_norm/x_qerr in SMEM when K <= 2048 (~20.5 KiB for T=8).
  constexpr int kMaxSmemG = 64;  // K <= 2048
  constexpr int kMaxSmemB = 8;
  __shared__ int4 s_qe[kT][kMaxSmemG];
  __shared__ int4 s_qo[kT][kMaxSmemG];
  __shared__ float s_qs[kT][kMaxSmemG];
  __shared__ int s_qb[kT][kMaxSmemG];
  __shared__ float s_xn[kT][kMaxSmemB];
  __shared__ float s_xq[kT][kMaxSmemB];
  __shared__ float s_cta_max_lb[kT][kWarps];

  const bool use_smem = (n_groups <= kMaxSmemG && n_blocks <= kMaxSmemB);
  if (use_smem) {
    const int tot_g = Tn * n_groups;
    const auto* qe4 = reinterpret_cast<const int4*>(ws.qx_even);
    const auto* qo4 = reinterpret_cast<const int4*>(ws.qx_odd);
    for (int idx = tid; idx < tot_g; idx += 256) {
      const int t = idx / n_groups;
      const int g = idx - t * n_groups;
      s_qe[t][g] = qe4[idx];
      s_qo[t][g] = qo4[idx];
      s_qs[t][g] = ws.qx_scale[idx];
      s_qb[t][g] = ws.qx_bias[idx];
    }
    const int tot_b = Tn * n_blocks;
    for (int idx = tid; idx < tot_b; idx += 256) {
      const int t = idx / n_blocks;
      const int b = idx - t * n_blocks;
      s_xn[t][b] = ws.x_norm[idx];
      s_xq[t][b] = ws.x_qerr[idx];
    }
    __syncthreads();
  }

  float warp_max_lb[kT];
#pragma unroll
  for (int t = 0; t < kT; ++t) warp_max_lb[t] = -1e30f;

  const std::uint64_t pol = l2_evict_first_policy();
  const int row_step = static_cast<int>(gridDim.x) * kWarps;
  const int row_start = static_cast<int>(blockIdx.x) * kWarps + warp;

  for (int row = row_start; row < w.n; row += row_step) {
    const auto* hi_row = w.hi4 + static_cast<std::int64_t>(row) * (K >> 1);
    const auto* d_row = w.d + static_cast<std::int64_t>(row) * n_groups;
    const auto* rlo_row = w.rho_lo + static_cast<std::int64_t>(row) * n_blocks;
    const auto* rhi_row = w.rho_hi + static_cast<std::int64_t>(row) * n_blocks;

    float acc[kT];
    float err[kT];
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      acc[t] = 0.f;
      err[t] = 0.f;
    }

    for (int g = lane; g < n_groups; g += 32) {
      const uint4 wp = ldg_stream_u4(hi_row + g * 16, pol);
      const float dg16 = __half2float(d_row[g]) * 16.0f;
      const int he0 = static_cast<int>(wp.x & 0x0F0F0F0Fu);
      const int ho0 = static_cast<int>((wp.x >> 4) & 0x0F0F0F0Fu);
      const int he1 = static_cast<int>(wp.y & 0x0F0F0F0Fu);
      const int ho1 = static_cast<int>((wp.y >> 4) & 0x0F0F0F0Fu);
      const int he2 = static_cast<int>(wp.z & 0x0F0F0F0Fu);
      const int ho2 = static_cast<int>((wp.z >> 4) & 0x0F0F0F0Fu);
      const int he3 = static_cast<int>(wp.w & 0x0F0F0F0Fu);
      const int ho3 = static_cast<int>((wp.w >> 4) & 0x0F0F0F0Fu);

#pragma unroll
      for (int t = 0; t < kT; ++t) {
        if (TN == 0 && t >= Tn) break;
        int4 qe, qo;
        float qs;
        int qb;
        if (use_smem) {
          qe = s_qe[t][g];
          qo = s_qo[t][g];
          qs = s_qs[t][g];
          qb = s_qb[t][g];
        } else {
          const int tg = t * n_groups + g;
          qe = reinterpret_cast<const int4*>(ws.qx_even)[tg];
          qo = reinterpret_cast<const int4*>(ws.qx_odd)[tg];
          qs = ws.qx_scale[tg];
          qb = ws.qx_bias[tg];
        }
        int idot = 0;
        idot = __dp4a(qe.x, he0, idot);
        idot = __dp4a(qo.x, ho0, idot);
        idot = __dp4a(qe.y, he1, idot);
        idot = __dp4a(qo.y, ho1, idot);
        idot = __dp4a(qe.z, he2, idot);
        idot = __dp4a(qo.z, ho2, idot);
        idot = __dp4a(qe.w, he3, idot);
        idot = __dp4a(qo.w, ho3, idot);
        acc[t] = fmaf(static_cast<float>(idot - qb), dg16 * qs, acc[t]);
      }
    }

    for (int b = lane; b < n_blocks; b += 32) {
      const float rlo = __half2float(rlo_row[b]);
      const float rhi = __half2float(rhi_row[b]);
#pragma unroll
      for (int t = 0; t < kT; ++t) {
        if (TN == 0 && t >= Tn) break;
        const float xn = use_smem ? s_xn[t][b] : ws.x_norm[t * n_blocks + b];
        const float xq = use_smem ? s_xq[t][b] : ws.x_qerr[t * n_blocks + b];
        err[t] = fmaf(rlo, xn, err[t]);
        err[t] = fmaf(rhi, xq, err[t]);
      }
    }

#pragma unroll
    for (int t = 0; t < kT; ++t) {
      if (TN == 0 && t >= Tn) break;
      const float s_hi = warp_sum(acc[t]);
      const float e_tot = warp_sum(err[t]);
      if (lane == 0) {
        const std::int64_t out_idx = static_cast<std::int64_t>(t) * w.n + row;
        logits[out_idx] = s_hi;
        ws.err_fp16[out_idx] = __float2half_rn(e_tot);
        warp_max_lb[t] = fmaxf(warp_max_lb[t], s_hi - e_tot);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      if (TN == 0 && t >= Tn) break;
      s_cta_max_lb[t][warp] = warp_max_lb[t];
    }
  }
  __syncthreads();

  if (tid < Tn) {
    const int t = tid;
    float mx = s_cta_max_lb[t][0];
#pragma unroll
    for (int ww = 1; ww < kWarps; ++ww) mx = fmaxf(mx, s_cta_max_lb[t][ww]);
    if (mx > -1e29f) {
      atomicMax(&ws.max_lb_u[t], bp_float_to_ordered_u32(mx));
    }
  }
}

// Stage 1b (~14 us): scans only logits + err_fp16 (11.8 MB total for T=8) and collects all
// surviving rows whose upper bound `s_hi + err >= max_lb - margin`.
__global__ void bp_filter_kernel(const float* __restrict__ logits, BpWsLayout ws, int N, int T,
                                 float margin) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T) return;
  const float cut = bp_ordered_u32_to_float(ws.max_lb_u[t]) - margin;
  const float* lrow = logits + static_cast<std::int64_t>(t) * N;
  const __half* erow = ws.err_fp16 + static_cast<std::int64_t>(t) * N;
  std::int32_t* sdst = ws.surv_rows + static_cast<std::int64_t>(t) * kBpMaxSurv;

  const int idx0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int step = static_cast<int>(gridDim.x * blockDim.x);
  for (int row = idx0; row < N; row += step) {
    const float ub = lrow[row] + __half2float(erow[row]);
    if (ub >= cut) {
      const unsigned int slot = atomicAdd(&ws.surv_cnt[t], 1u);
      if (slot < static_cast<unsigned int>(kBpMaxSurv)) {
        sdst[slot] = row;
      }
    }
  }
}

// Exact FP32 Q8_0 dot product for one row (reconstructs q = 16*q_hi + q_lo against exact BF16 x).
__device__ __forceinline__ float bp_exact_row_dot(const __nv_bfloat16* __restrict__ xt,
                                                  const BitPlaneLmHeadView& w, int row, int lane) {
  const int K = w.k;
  const int n_groups = K >> 5;
  const auto* hi_row = w.hi4 + static_cast<std::int64_t>(row) * (K >> 1);
  const auto* lo_row = w.lo4 + static_cast<std::int64_t>(row) * (K >> 1);
  const auto* d_row = w.d + static_cast<std::int64_t>(row) * n_groups;

  float acc = 0.f;
  for (int g = lane; g < n_groups; g += 32) {
    const float d = __half2float(d_row[g]);
    const uint4 h4 = *reinterpret_cast<const uint4*>(hi_row + g * 16);
    const uint4 l4 = *reinterpret_cast<const uint4*>(lo_row + g * 16);
    const uint4* xv = reinterpret_cast<const uint4*>(xt + g * 32);
    const std::uint32_t hw[4] = {h4.x, h4.y, h4.z, h4.w};
    const std::uint32_t lw[4] = {l4.x, l4.y, l4.z, l4.w};
    float gdot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 xp = xv[j];  // 8 BF16 elements
      const std::uint32_t xp_w[4] = {xp.x, xp.y, xp.z, xp.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 xf = bf16x2_to_float2(xp_w[k]);
        const int hbyte = static_cast<int>((hw[j] >> (k * 8)) & 0xFFu);
        const int lbyte = static_cast<int>((lw[j] >> (k * 8)) & 0xFFu);
        const int q0 = 16 * ((hbyte & 0xF) - 8) + ((lbyte & 0xF) - 8);
        const int q1 = 16 * ((hbyte >> 4) - 8) + ((lbyte >> 4) - 8);
        gdot = fmaf(xf.x, static_cast<float>(q0), gdot);
        gdot = fmaf(xf.y, static_cast<float>(q1), gdot);
      }
    }
    acc = fmaf(gdot, d, acc);
  }
  return warp_sum(acc);
}

// Stage 2 (fixed 64 CTAs/token -> 100% CUDA-Graph safe, ~2 us when ~50-500 rows survive!):
// Overwrites logits[t, row] with exact FP32 Q8_0 dot product for every surviving row (or full
// exact fallback over all N rows if surv_cnt > kBpMaxSurv!).
__global__ void __launch_bounds__(256)
    bp_stage2_kernel(const __nv_bfloat16* __restrict__ x, BitPlaneLmHeadView w, BpWsLayout ws,
                     float* __restrict__ logits, int T) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T) return;
  const unsigned int cnt = ws.surv_cnt[t];
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wid = static_cast<int>(blockIdx.x) * 8 + warp_in_cta;
  const int stride = static_cast<int>(gridDim.x) * 8;
  const __nv_bfloat16* xt = x + static_cast<std::int64_t>(t) * w.k;
  float* lrow = logits + static_cast<std::int64_t>(t) * w.n;

  if (cnt <= static_cast<unsigned int>(kBpMaxSurv)) {
    const std::int32_t* srows = ws.surv_rows + static_cast<std::int64_t>(t) * kBpMaxSurv;
    for (int i = wid; i < static_cast<int>(cnt); i += stride) {
      const int row = srows[i];
      const float val = bp_exact_row_dot(xt, w, row, lane);
      if (lane == 0) lrow[row] = val;
    }
  } else {
    // Pathological overflow fallback: evaluate exact Q8_0 across all N rows!
    for (int row = wid; row < w.n; row += stride) {
      const float val = bp_exact_row_dot(xt, w, row, lane);
      if (lane == 0) lrow[row] = val;
    }
  }
}

__global__ void __launch_bounds__(256)
    bp_exact_all_kernel(const __nv_bfloat16* __restrict__ x, BitPlaneLmHeadView w,
                        float* __restrict__ logits, int T) {
  const int t = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t >= T || row >= w.n) return;
  const float val = bp_exact_row_dot(x + static_cast<std::int64_t>(t) * w.k, w, row, lane);
  if (lane == 0) logits[static_cast<std::int64_t>(t) * w.n + row] = val;
}

__global__ void __launch_bounds__(256)
    bp_score_supplement_kernel(const __nv_bfloat16* __restrict__ x, int rows, BitPlaneLmHeadView w,
                               const std::int32_t* __restrict__ supp_ids,
                               const std::int32_t* __restrict__ supp_count_dev,
                               float* __restrict__ supp_logits) {
  const int s_cnt = supp_count_dev ? *supp_count_dev : 0;
  const int t = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int si = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t >= rows || si >= s_cnt) return;
  const int tok = supp_ids[si];
  float val = -1e30f;
  if (tok >= 0 && tok < w.n) {
    val = bp_exact_row_dot(x + static_cast<std::int64_t>(t) * w.k, w, tok, lane);
  }
  if (lane == 0) supp_logits[static_cast<std::int64_t>(t) * 512 + si] = val;
}

}  // namespace

std::size_t bitplane_lmhead_weight_bytes(std::int32_t n, std::int32_t k) noexcept {
  const std::size_t N = static_cast<std::size_t>(n);
  const std::size_t K = static_cast<std::size_t>(k);
  return align256(N * (K >> 1)) +                      // hi4
         align256(N * (K >> 1)) +                      // lo4
         align256(N * (K >> 5) * sizeof(__half)) +     // d
         align256(N * (K >> 8) * sizeof(__half)) +     // rho_lo
         align256(N * (K >> 8) * sizeof(__half));      // rho_hi
}

BitPlaneLmHeadView bitplane_lmhead_view(std::int32_t n, std::int32_t k, void* base) noexcept {
  auto* p = static_cast<std::uint8_t*>(base);
  const std::size_t N = static_cast<std::size_t>(n);
  const std::size_t K = static_cast<std::size_t>(k);
  BitPlaneLmHeadView v{};
  v.n = n;
  v.k = k;
  v.hi4 = p;
  p += align256(N * (K >> 1));
  v.lo4 = p;
  p += align256(N * (K >> 1));
  v.d = reinterpret_cast<const __half*>(p);
  p += align256(N * (K >> 5) * sizeof(__half));
  v.rho_lo = reinterpret_cast<const __half*>(p);
  p += align256(N * (K >> 8) * sizeof(__half));
  v.rho_hi = reinterpret_cast<const __half*>(p);
  return v;
}

void quantize_bf16_to_bitplane_q8(const __nv_bfloat16* src_bf16, const BitPlaneLmHeadView& dst,
                                  cudaStream_t stream) {
  if ((dst.k & 255) != 0) {
    throw std::invalid_argument("quantize_bf16_to_bitplane_q8: K must be a multiple of 256");
  }
  const int warps_per_blk = 8;
  const int grid = (dst.n + warps_per_blk - 1) / warps_per_blk;
  quantize_bf16_to_bp_q8_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
      src_bf16, const_cast<std::uint8_t*>(dst.hi4), const_cast<std::uint8_t*>(dst.lo4),
      const_cast<__half*>(dst.d), const_cast<__half*>(dst.rho_lo), const_cast<__half*>(dst.rho_hi),
      dst.n, dst.k);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

std::size_t bitplane_lmhead_workspace_bytes(std::int32_t n, std::int32_t k) noexcept {
  const std::size_t T = kBpMaxTokens;
  const std::size_t ng = static_cast<std::size_t>(k >> 5);
  const std::size_t nb = static_cast<std::size_t>(k >> 8);
  return align256(T * static_cast<std::size_t>(k >> 3) * sizeof(int)) +
         align256(T * static_cast<std::size_t>(k >> 3) * sizeof(int)) +
         align256(T * ng * sizeof(float)) +
         align256(T * ng * sizeof(int)) +
         align256(T * nb * sizeof(float)) +
         align256(T * nb * sizeof(float)) +
         align256(T * static_cast<std::size_t>(n) * sizeof(__half)) +
         align256(T * sizeof(std::uint32_t)) +
         align256(T * sizeof(unsigned int)) +
         align256(T * static_cast<std::size_t>(kBpMaxSurv) * sizeof(std::int32_t));
}

void bitplane_lmhead_forward(const __nv_bfloat16* x, std::int32_t T,
                             const BitPlaneLmHeadView& w, float* logits_out, void* workspace,
                             cudaStream_t stream, float margin) {
  if (T <= 0 || T > kBpMaxTokens) {
    throw std::invalid_argument("bitplane_lmhead_forward: T must be in [1..8]");
  }
  const BpWsLayout ws = parse_bp_ws(workspace, w.n, w.k);
  const int n_blocks = w.k >> 8;

  // Stage 0: prep quantized x + Cauchy-Schwarz norms.
  bp_prep_x_kernel<<<dim3(n_blocks, T), 32, 0, stream>>>(x, T, w.k, ws);

  // Stage 1: persistent 512-CTA hi4 + Cauchy-Schwarz scan with SMEM-cached x.
  const int grid1 = std::min<int>(512, (w.n + 7) / 8);
  switch (T) {
    case 1: bp_stage1_kernel<1><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 1); break;
    case 2: bp_stage1_kernel<2><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 2); break;
    case 3: bp_stage1_kernel<3><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 3); break;
    case 4: bp_stage1_kernel<4><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 4); break;
    case 5: bp_stage1_kernel<5><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 5); break;
    case 6: bp_stage1_kernel<6><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 6); break;
    case 7: bp_stage1_kernel<7><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 7); break;
    case 8: bp_stage1_kernel<8><<<grid1, 256, 0, stream>>>(w, ws, logits_out, 8); break;
    default: bp_stage1_kernel<0><<<grid1, 256, 0, stream>>>(w, ws, logits_out, T); break;
  }

  // Stage 1b: filter surviving rows.
  bp_filter_kernel<<<dim3(256, T), 256, 0, stream>>>(logits_out, ws, w.n, T, margin);

  // Stage 2: exact FP32 Q8_0 refinement on surviving rows.
  bp_stage2_kernel<<<dim3(64, T), 256, 0, stream>>>(x, w, ws, logits_out, T);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void bitplane_lmhead_forward_exact_all(const __nv_bfloat16* x, std::int32_t T,
                                       const BitPlaneLmHeadView& w, float* logits_out,
                                       cudaStream_t stream) {
  if (T <= 0) return;
  const int grid = (w.n + 7) / 8;
  bp_exact_all_kernel<<<dim3(grid, T), 256, 0, stream>>>(x, w, logits_out, T);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void bitplane_lmhead_score_supplement(const __nv_bfloat16* x, std::int32_t rows,
                                      const BitPlaneLmHeadView& w, const std::int32_t* supp_ids,
                                      const std::int32_t* supp_count_dev, float* supp_logits,
                                      cudaStream_t stream) {
  if (rows <= 0) return;
  // Max 512 supplement IDs -> 64 CTAs of 8 warps (100% CUDA-Graph safe!).
  bp_score_supplement_kernel<<<dim3(64, rows), 256, 0, stream>>>(x, rows, w, supp_ids,
                                                                supp_count_dev, supp_logits);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwunner::kernels
