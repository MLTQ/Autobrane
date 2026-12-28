#include "kernels/attn/selective_attn.h"

#include "core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace autobrane::kernels {

namespace {

constexpr int kChunkSize = 64;
constexpr int kMaxHeadDim = 256;
constexpr int kMaxGroups = kMaxHeadDim / 32;  // 8
constexpr int kMaxSplitK = 8;
constexpr int kMaxTreeLevels = 20;            // Up to 2^20 * 64 = 67M tokens
constexpr int kMaxBeamJ = 128;
constexpr int kMaxCandBlocks = 512;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

// Consecutive-pair RoPE rotation R_p = \bigoplus_{m=0}^{d/2-1} Rot(p * theta_m).
// Within a warp, lane (2m) and lane (2m+1) are adjacent and exchange via shfl_xor(1).
__device__ __forceinline__ float apply_rope_lane(
    float val, int lane, int group_idx, int pos, const float* __restrict__ inv_freq) {
  const float partner = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
  const int pair_idx = (group_idx * 32 + lane) >> 1;
  const float angle = static_cast<float>(pos) * inv_freq[pair_idx];
  float s, c;
  __sincosf(angle, &s, &c);
  if ((lane & 1) == 0) {
    return c * val - s * partner;
  } else {
    return s * partner + c * val;
  }
}

__device__ __forceinline__ uint32_t quant3_code(float x, float lo, float step) {
  if (step <= 0.0f) return 0u;
  float qf = floorf((x - lo) / step + 0.5f);
  qf = fminf(fmaxf(qf, 0.0f), 7.0f);
  return static_cast<uint32_t>(qf);
}

__device__ __forceinline__ float dequant3_bitplane(
    uint32_t w0, uint32_t w1, uint32_t w2, int lane, float lo, float step) {
  const uint32_t q =
      ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2);
  return lo + static_cast<float>(q) * step;
}

__device__ __forceinline__ void lse_accumulate(float& m, float& l, float log_val) {
  if (log_val <= -1e29f) return;
  if (m <= -1e29f) {
    m = log_val;
    l = 1.0f;
    return;
  }
  if (log_val > m) {
    l = l * expf(m - log_val) + 1.0f;
    m = log_val;
  } else {
    l += expf(log_val - m);
  }
}

// ---------------------------------------------------------------------------------------------
// 1. Append incoming BF16 K, V into sink [0, S) and circular hot ring [S, ...).
// ---------------------------------------------------------------------------------------------
__global__ void append_hot_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ sink_k,
    __nv_bfloat16* __restrict__ sink_v,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    int T, int pos0, int S, int hot_ring_cap, int kv_dim) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t tot = static_cast<int64_t>(T) * kv_dim;
  if (idx >= tot) return;
  const int t = static_cast<int>(idx / kv_dim);
  const int d = static_cast<int>(idx % kv_dim);
  const int pos = pos0 + t;
  if (pos < S) {
    const int64_t dst = static_cast<int64_t>(pos) * kv_dim + d;
    sink_k[dst] = k_in[idx];
    sink_v[dst] = v_in[idx];
  } else {
    const int slot = pos % hot_ring_cap;
    const int64_t dst = static_cast<int64_t>(slot) * kv_dim + d;
    ring_k[dst] = k_in[idx];
    ring_v[dst] = v_in[idx];
  }
}

// ---------------------------------------------------------------------------------------------
// 2. Restore hot BF16 tokens from cold 3-bit K/V if truncate() rolls back past sealed chunks.
// ---------------------------------------------------------------------------------------------
__global__ void restore_ring_from_cold_kernel(
    const uint32_t* __restrict__ cold_k_q3,
    const __half* __restrict__ cold_k_lo,
    const __half* __restrict__ cold_k_step,
    const uint32_t* __restrict__ cold_v_q3,
    const __half* __restrict__ cold_v_lo,
    const __half* __restrict__ cold_v_step,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    int pos_start, int count, int S, int hot_ring_cap,
    int n_kv_heads, int head_dim) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (t >= count || h >= n_kv_heads) return;

  const int pos = pos_start + t;
  const int cold_tok = pos - S;
  const int chunk = cold_tok / kChunkSize;
  const int n_groups = head_dim / 32;
  const int slot = pos % hot_ring_cap;
  const int kv_dim = n_kv_heads * head_dim;

  const uint32_t* kq_row = cold_k_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * (n_groups * 3);
  const __half* klo_row = cold_k_lo + (static_cast<int64_t>(chunk) * n_kv_heads + h) * head_dim;
  const __half* kst_row = cold_k_step + (static_cast<int64_t>(chunk) * n_kv_heads + h) * head_dim;

  const uint32_t* vq_row = cold_v_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * (n_groups * 3);
  const __half* vlo_row = cold_v_lo + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * n_groups;
  const __half* vst_row = cold_v_step + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * n_groups;

  __nv_bfloat16* rk = ring_k + static_cast<int64_t>(slot) * kv_dim + h * head_dim;
  __nv_bfloat16* rv = ring_v + static_cast<int64_t>(slot) * kv_dim + h * head_dim;

  for (int g = 0; g < n_groups; ++g) {
    const int d = g * 32 + lane;
    const float kf = dequant3_bitplane(
        kq_row[g * 3 + 0], kq_row[g * 3 + 1], kq_row[g * 3 + 2],
        lane, __half2float(klo_row[d]), __half2float(kst_row[d]));
    const float vf = dequant3_bitplane(
        vq_row[g * 3 + 0], vq_row[g * 3 + 1], vq_row[g * 3 + 2],
        lane, __half2float(vlo_row[g]), __half2float(vst_row[g]));
    rk[d] = __float2bfloat16(kf);
    rv[d] = __float2bfloat16(vf);
  }
}

// ---------------------------------------------------------------------------------------------
// 3. Seal cold 64-token chunks:
//    - Q_{3,ch}(k^{(0)}_{A_m}) per-channel 3-bit keys (bitplane packed)
//    - Q_{3,32}(v_j) group-32 per-token 3-bit values (bitplane packed)
//    - Leaf node box X_{A_m} (outward-rounded FP16) & exact FP32 mean (K_D, v_hat_D)
//    - Q4 sub-block signatures sigma_{bi} = Q_4(mean(||u||_2) * mean(unit(u)))
// Grid: (num_chunks, n_kv_heads), Block: 128 (4 warps).
// ---------------------------------------------------------------------------------------------
__global__ void seal_chunks_kernel(
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    uint32_t* __restrict__ cold_k_q3,
    __half* __restrict__ cold_k_lo,
    __half* __restrict__ cold_k_step,
    uint32_t* __restrict__ cold_v_q3,
    __half* __restrict__ cold_v_lo,
    __half* __restrict__ cold_v_step,
    __half* __restrict__ tree_box_lo,
    __half* __restrict__ tree_box_hi,
    float* __restrict__ tree_mean_k,
    float* __restrict__ tree_mean_v,
    int32_t* __restrict__ tree_count,
    uint8_t* __restrict__ sig_q4,
    __half* __restrict__ sig_lo,
    __half* __restrict__ sig_step,
    const float* __restrict__ rope_inv_freq,
    const uint8_t* __restrict__ pi_mask,
    int m_start, int S, int hot_ring_cap,
    int n_kv_heads, int head_dim,
    int sigs_per_chunk, int subblock_len,
    bool has_rope, int rho) {
  const int m = m_start + blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_groups = head_dim >> 5;
  const int kv_dim = n_kv_heads * head_dim;

  __shared__ float s_k_lo[kMaxHeadDim];
  __shared__ float s_k_step[kMaxHeadDim];
  __shared__ float s_box_lo[4][kMaxHeadDim];
  __shared__ float s_box_hi[4][kMaxHeadDim];
  __shared__ float s_k_sum[4][kMaxHeadDim];
  __shared__ float s_v_sum[4][kMaxHeadDim];

  // Pass 1: per-channel min/max of pre-RoPE k^{(0)} over the 64 tokens in chunk m
  __half* klo_dst = cold_k_lo + (static_cast<int64_t>(m) * n_kv_heads + h) * head_dim;
  __half* kst_dst = cold_k_step + (static_cast<int64_t>(m) * n_kv_heads + h) * head_dim;
  for (int c = tid; c < head_dim; c += blockDim.x) {
    float lo = 1e30f;
    float hi = -1e30f;
    for (int tau = 0; tau < kChunkSize; ++tau) {
      const int pos = S + m * kChunkSize + tau;
      const int slot = pos % hot_ring_cap;
      const float val = __bfloat162float(ring_k[static_cast<int64_t>(slot) * kv_dim + h * head_dim + c]);
      lo = fminf(lo, val);
      hi = fmaxf(hi, val);
    }
    const float step = (hi > lo) ? ((hi - lo) / 7.0f) : 0.0f;
    const __half lo_h = __float2half(lo);
    const __half st_h = __float2half(step);
    klo_dst[c] = lo_h;
    kst_dst[c] = st_h;
    s_k_lo[c] = __half2float(lo_h);
    s_k_step[c] = __half2float(st_h);
  }
  for (int c = tid; c < head_dim; c += blockDim.x) {
    for (int w = 0; w < 4; ++w) {
      s_box_lo[w][c] = 1e30f;
      s_box_hi[w][c] = -1e30f;
      s_k_sum[w][c] = 0.0f;
      s_v_sum[w][c] = 0.0f;
    }
  }
  __syncthreads();

  // Pass 2: each warp processes whole sub-blocks (sigs_per_chunk is 4 or 16 -> multiple of 4).
  for (int sub = warp_id; sub < sigs_per_chunk; sub += 4) {
    float sub_norm_sum = 0.0f;
    float sub_unit_sum[kMaxGroups];
#pragma unroll
    for (int g = 0; g < kMaxGroups; ++g) sub_unit_sum[g] = 0.0f;

    const int tau_start = sub * subblock_len;
    const int tau_end = tau_start + subblock_len;
    for (int tau = tau_start; tau < tau_end; ++tau) {
      const int cold_tok = m * kChunkSize + tau;
      const int pos = S + cold_tok;
      const int slot = pos % hot_ring_cap;

      const __nv_bfloat16* rk = ring_k + static_cast<int64_t>(slot) * kv_dim + h * head_dim;
      const __nv_bfloat16* rv = ring_v + static_cast<int64_t>(slot) * kv_dim + h * head_dim;

      uint32_t* kq_dst = cold_k_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * (n_groups * 3);
      uint32_t* vq_dst = cold_v_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * (n_groups * 3);
      __half* vlo_dst = cold_v_lo + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * n_groups;
      __half* vst_dst = cold_v_step + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * n_groups;

      float u_reg[kMaxGroups];
      float u_sq = 0.0f;

      for (int g = 0; g < n_groups; ++g) {
        const int c = g * 32 + lane;

        // 1) Value Q_{3,32}(v_j)
        const float vf = __bfloat162float(rv[c]);
        const float vlo = warp_min(vf);
        const float vhi = warp_max(vf);
        const float vstep = (vhi > vlo) ? ((vhi - vlo) / 7.0f) : 0.0f;
        const __half vlo_h = __float2half(vlo);
        const __half vst_h = __float2half(vstep);
        const float vlo_f = __half2float(vlo_h);
        const float vst_f = __half2float(vst_h);
        const uint32_t vq = quant3_code(vf, vlo_f, vst_f);
        const uint32_t vb0 = __ballot_sync(0xFFFFFFFFu, (vq >> 0) & 1u);
        const uint32_t vb1 = __ballot_sync(0xFFFFFFFFu, (vq >> 1) & 1u);
        const uint32_t vb2 = __ballot_sync(0xFFFFFFFFu, (vq >> 2) & 1u);
        if (lane == 0) {
          vq_dst[g * 3 + 0] = vb0;
          vq_dst[g * 3 + 1] = vb1;
          vq_dst[g * 3 + 2] = vb2;
          vlo_dst[g] = vlo_h;
          vst_dst[g] = vst_h;
        }
        const float v_hat = vlo_f + static_cast<float>(vq) * vst_f;
        s_v_sum[warp_id][c] += v_hat;

        // 2) Key Q_{3,ch}(k^{(0)}_{A(j)})
        const float kf = __bfloat162float(rk[c]);
        const float klo_f = s_k_lo[c];
        const float kst_f = s_k_step[c];
        const uint32_t kq = quant3_code(kf, klo_f, kst_f);
        const uint32_t kb0 = __ballot_sync(0xFFFFFFFFu, (kq >> 0) & 1u);
        const uint32_t kb1 = __ballot_sync(0xFFFFFFFFu, (kq >> 1) & 1u);
        const uint32_t kb2 = __ballot_sync(0xFFFFFFFFu, (kq >> 2) & 1u);
        if (lane == 0) {
          kq_dst[g * 3 + 0] = kb0;
          kq_dst[g * 3 + 1] = kb1;
          kq_dst[g * 3 + 2] = kb2;
        }
        const float k_pre = klo_f + static_cast<float>(kq) * kst_f;

        // 3) Post-RoPE key K_j = R_j k_hat_j^{(0)}
        const float K_j = has_rope ? apply_rope_lane(k_pre, lane, g, pos, rope_inv_freq) : k_pre;
        s_box_lo[warp_id][c] = fminf(s_box_lo[warp_id][c], K_j);
        s_box_hi[warp_id][c] = fmaxf(s_box_hi[warp_id][c], K_j);
        s_k_sum[warp_id][c] += K_j;

        // 4) Sub-block signature vector u_j = Pi R_{rho * j} k_hat_j^{(0)}
        float u_val = (has_rope && rho != 0) ? K_j : k_pre;
        if (has_rope && pi_mask != nullptr && pi_mask[c >> 1] == 0) {
          u_val = 0.0f;
        }
        u_reg[g] = u_val;
        u_sq += u_val * u_val;
      }

      const float norm_u = sqrtf(warp_sum(u_sq));
      sub_norm_sum += norm_u;
      const float inv_norm = (norm_u > 1e-12f) ? (1.0f / norm_u) : 0.0f;
      for (int g = 0; g < n_groups; ++g) {
        sub_unit_sum[g] += u_reg[g] * inv_norm;
      }
    }

    // Quantize sub-block signature sigma_{bi} = Q_4(mean(||u||_2) * mean(unit(u)))
    const float inv_a = 1.0f / static_cast<float>(subblock_len);
    const float mean_norm = sub_norm_sum * inv_a;
    float sig_val[kMaxGroups];
    float slo = 1e30f;
    float shi = -1e30f;
    for (int g = 0; g < n_groups; ++g) {
      sig_val[g] = mean_norm * (sub_unit_sum[g] * inv_a);
      slo = fminf(slo, sig_val[g]);
      shi = fmaxf(shi, sig_val[g]);
    }
    slo = warp_min(slo);
    shi = warp_max(shi);
    const float sstep = (shi > slo) ? ((shi - slo) / 15.0f) : 0.0f;
    const __half slo_h = __float2half(slo);
    const __half sst_h = __float2half(sstep);
    const float slo_f = __half2float(slo_h);
    const float sst_f = __half2float(sst_h);

    const int64_t sig_idx = static_cast<int64_t>(m * sigs_per_chunk + sub) * n_kv_heads + h;
    if (lane == 0) {
      sig_lo[sig_idx] = slo_h;
      sig_step[sig_idx] = sst_h;
    }
    uint8_t* sq_dst = sig_q4 + sig_idx * (head_dim >> 1);
    for (int g = 0; g < n_groups; ++g) {
      uint32_t q4 = 0u;
      if (sst_f > 0.0f) {
        float qf = floorf((sig_val[g] - slo_f) / sst_f + 0.5f);
        q4 = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), 15.0f));
      }
      // Pack pairs of adjacent lanes (even = low nibble, odd = high nibble)
      const uint32_t partner_q4 = __shfl_xor_sync(0xFFFFFFFFu, q4, 1);
      if ((lane & 1) == 0) {
        sq_dst[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q4 & 0xFu) | ((partner_q4 & 0xFu) << 4));
      }
    }
  }
  __syncthreads();

  // Pass 3: Reduce 4 warps into leaf node m (level 0, offset 0)
  const int64_t leaf_off = (static_cast<int64_t>(m) * n_kv_heads + h) * head_dim;
  for (int c = tid; c < head_dim; c += blockDim.x) {
    float lo = fminf(fminf(s_box_lo[0][c], s_box_lo[1][c]), fminf(s_box_lo[2][c], s_box_lo[3][c]));
    float hi = fmaxf(fmaxf(s_box_hi[0][c], s_box_hi[1][c]), fmaxf(s_box_hi[2][c], s_box_hi[3][c]));
    float ks = s_k_sum[0][c] + s_k_sum[1][c] + s_k_sum[2][c] + s_k_sum[3][c];
    float vs = s_v_sum[0][c] + s_v_sum[1][c] + s_v_sum[2][c] + s_v_sum[3][c];
    // Outward FP16 rounding guarantees strict soundness: [box_lo, box_hi] contains [min K, max K]
    tree_box_lo[leaf_off + c] = __float2half_rd(lo);
    tree_box_hi[leaf_off + c] = __float2half_ru(hi);
    tree_mean_k[leaf_off + c] = ks * (1.0f / static_cast<float>(kChunkSize));
    tree_mean_v[leaf_off + c] = vs * (1.0f / static_cast<float>(kChunkSize));
  }
  if (h == 0 && tid == 0) {
    tree_count[m] = kChunkSize;
  }
}

// ---------------------------------------------------------------------------------------------
// 4. Bottom-up dyadic segment tree level update.
// Grid: (p_count, n_kv_heads), Block: 128.
// ---------------------------------------------------------------------------------------------
__global__ void update_tree_level_kernel(
    __half* __restrict__ tree_box_lo,
    __half* __restrict__ tree_box_hi,
    float* __restrict__ tree_mean_k,
    float* __restrict__ tree_mean_v,
    int32_t* __restrict__ tree_count,
    int off_prev, int off_cur,
    int prev_level_count, int p_start,
    int n_kv_heads, int head_dim) {
  const int p = p_start + blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;

  const int left = 2 * p;
  const int right = left + 1;
  const bool has_r = (right < prev_level_count);

  const int32_t cL = tree_count[off_prev + left];
  const int32_t cR = has_r ? tree_count[off_prev + right] : 0;
  const int32_t cTot = cL + cR;
  if (h == 0 && tid == 0) {
    tree_count[off_cur + p] = cTot;
  }

  const int64_t l_off = (static_cast<int64_t>(off_prev + left) * n_kv_heads + h) * head_dim;
  const int64_t p_off = (static_cast<int64_t>(off_cur + p) * n_kv_heads + h) * head_dim;

  if (!has_r) {
    for (int c = tid; c < head_dim; c += blockDim.x) {
      tree_box_lo[p_off + c] = tree_box_lo[l_off + c];
      tree_box_hi[p_off + c] = tree_box_hi[l_off + c];
      tree_mean_k[p_off + c] = tree_mean_k[l_off + c];
      tree_mean_v[p_off + c] = tree_mean_v[l_off + c];
    }
  } else {
    const int64_t r_off = (static_cast<int64_t>(off_prev + right) * n_kv_heads + h) * head_dim;
    const float wL = static_cast<float>(cL) / static_cast<float>(cTot);
    const float wR = static_cast<float>(cR) / static_cast<float>(cTot);
    for (int c = tid; c < head_dim; c += blockDim.x) {
      const float lo = fminf(__half2float(tree_box_lo[l_off + c]), __half2float(tree_box_lo[r_off + c]));
      const float hi = fmaxf(__half2float(tree_box_hi[l_off + c]), __half2float(tree_box_hi[r_off + c]));
      tree_box_lo[p_off + c] = __float2half_rd(lo);
      tree_box_hi[p_off + c] = __float2half_ru(hi);
      tree_mean_k[p_off + c] = wL * tree_mean_k[l_off + c] + wR * tree_mean_k[r_off + c];
      tree_mean_v[p_off + c] = wL * tree_mean_v[l_off + c] + wR * tree_mean_v[r_off + c];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 5. Top-Down Dyadic Beam Search + Q4 Sub-block Rerank + Shared & Round-Robin Block Selection.
// Grid: (T, n_kv_heads), Block: 128 (4 warps).
// Dynamic shared memory:
//   - s_ux [gqa * d] floats
//   - s_qsig [gqa * d] floats (only if has_rope, else aliased to s_ux)
//   - s_bscores [gqa * max_cand_blocks] floats (max_cand_blocks = J * (C / B))
// ---------------------------------------------------------------------------------------------
__global__ void route_dyadic_and_blocks_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __half* __restrict__ tree_box_lo,
    const __half* __restrict__ tree_box_hi,
    const uint8_t* __restrict__ sig_q4,
    const __half* __restrict__ sig_lo,
    const __half* __restrict__ sig_step,
    const int32_t* __restrict__ level_offsets,
    const float* __restrict__ rope_inv_freq,
    const uint8_t* __restrict__ pi_mask,
    int32_t* __restrict__ sel_blocks,
    int32_t* __restrict__ sel_count_out,
    int32_t* __restrict__ res_nodes,
    uint8_t* __restrict__ res_mask,
    int32_t* __restrict__ res_count_out,
    int T, int pos0, int M, int H,
    int n_q_heads, int n_kv_heads, int head_dim,
    int J, int B, int r, int k_s, int k_g, int P,
    int max_res_nodes, bool has_rope, int rho) {
  const int t_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  if (t_idx >= T || h >= n_kv_heads) return;

  const int gqa = n_q_heads / n_kv_heads;
  const int q_pos = pos0 + t_idx;
  const int n_groups = head_dim >> 5;
  const int blocks_per_chunk = kChunkSize / B;
  const int sigs_per_chunk = blocks_per_chunk * r;
  const int max_cand_blocks = J * blocks_per_chunk;

  if (M <= 0) {
    if (tid == 0) {
      sel_count_out[t_idx * n_kv_heads + h] = 0;
      res_count_out[t_idx * n_kv_heads + h] = 0;
    }
    return;
  }

  extern __shared__ float smem_f[];
  float* s_ux = smem_f;
  float* s_qsig = has_rope ? (s_ux + gqa * head_dim) : s_ux;
  float* s_bscores = has_rope ? (s_qsig + gqa * head_dim) : (s_ux + gqa * head_dim);

  // Step A: Load & unit-normalize all gqa query heads for KV head h
  for (int gi = warp_id; gi < gqa; gi += 4) {
    const int qh = h * gqa + gi;
    const __nv_bfloat16* qr =
        q_in + (static_cast<int64_t>(t_idx) * n_q_heads + qh) * head_dim;
    float q_pre[kMaxGroups];
    float q_rot[kMaxGroups];
    float sq_rot = 0.0f;
    float sq_sig = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      const float v = __bfloat162float(qr[c]);
      q_pre[g] = v;
      const float vr = has_rope ? apply_rope_lane(v, lane, g, q_pos, rope_inv_freq) : v;
      q_rot[g] = vr;
      sq_rot += vr * vr;
      if (has_rope) {
        float vs = (rho != 0) ? vr : v;
        if (pi_mask != nullptr && pi_mask[c >> 1] == 0) vs = 0.0f;
        sq_sig += vs * vs;
      }
    }
    const float norm_rot = sqrtf(warp_sum(sq_rot));
    const float inv_rot = (norm_rot > 1e-12f) ? (1.0f / norm_rot) : 0.0f;
    const float norm_sig = has_rope ? sqrtf(warp_sum(sq_sig)) : norm_rot;
    const float inv_sig = (norm_sig > 1e-12f) ? (1.0f / norm_sig) : 0.0f;
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      s_ux[gi * head_dim + c] = q_rot[g] * inv_rot;
      if (has_rope) {
        float vs = (rho != 0) ? q_rot[g] : q_pre[g];
        if (pi_mask != nullptr && pi_mask[c >> 1] == 0) vs = 0.0f;
        s_qsig[gi * head_dim + c] = vs * inv_sig;
      }
    }
  }
  __syncthreads();

  // Step B: Top-Down Dyadic Beam Search from level H down to level 0
  __shared__ int32_t s_frontier[kMaxBeamJ];
  __shared__ int32_t s_cand_nodes[2 * kMaxBeamJ];
  __shared__ float s_cand_scores[2 * kMaxBeamJ];
  __shared__ int32_t s_frontier_n;
  __shared__ int32_t s_cand_n;
  __shared__ int32_t s_res_count;

  int32_t* my_res_nodes = res_nodes + static_cast<int64_t>(t_idx * n_kv_heads + h) * max_res_nodes;
  uint8_t* my_res_mask = res_mask + static_cast<int64_t>(t_idx * n_kv_heads + h) * max_res_nodes;
  int32_t* my_sel_blocks = sel_blocks + static_cast<int64_t>(t_idx * n_kv_heads + h) * P;

  if (tid == 0) {
    s_frontier[0] = 0;
    s_frontier_n = 1;
    s_res_count = 0;
  }
  __syncthreads();

  for (int lvl = H; lvl >= 1; --lvl) {
    const int child_lvl = lvl - 1;
    const int child_level_cnt = (M + (1 << child_lvl) - 1) >> child_lvl;
    const int child_off = level_offsets[child_lvl];

    if (tid == 0) {
      int cn = 0;
      for (int i = 0; i < s_frontier_n; ++i) {
        const int idx = s_frontier[i];
        const int left = 2 * idx;
        const int right = left + 1;
        s_cand_nodes[cn++] = left;
        if (right < child_level_cnt) s_cand_nodes[cn++] = right;
      }
      s_cand_n = cn;
    }
    __syncthreads();

    const int cn = s_cand_n;
    if (cn <= J) {
      for (int i = tid; i < cn; i += blockDim.x) {
        s_frontier[i] = s_cand_nodes[i];
      }
      if (tid == 0) s_frontier_n = cn;
      __syncthreads();
      continue;
    }

    // Score each candidate child node: pi_A = max_{g in G} u_A(unit(x_g))
    for (int ci = warp_id; ci < cn; ci += 4) {
      const int flat_id = child_off + s_cand_nodes[ci];
      const int64_t base = (static_cast<int64_t>(flat_id) * n_kv_heads + h) * head_dim;
      float lo_r[kMaxGroups];
      float hi_r[kMaxGroups];
      for (int g = 0; g < n_groups; ++g) {
        const int c = g * 32 + lane;
        lo_r[g] = __half2float(tree_box_lo[base + c]);
        hi_r[g] = __half2float(tree_box_hi[base + c]);
      }
      float best = -1e30f;
      for (int gi = 0; gi < gqa; ++gi) {
        float acc = 0.0f;
        const float* ux = s_ux + gi * head_dim;
        for (int g = 0; g < n_groups; ++g) {
          const int c = g * 32 + lane;
          const float qv = ux[c];
          acc += (qv >= 0.0f) ? (qv * hi_r[g]) : (qv * lo_r[g]);
        }
        const float sc = warp_sum(acc);
        best = fmaxf(best, sc);
      }
      if (lane == 0) s_cand_scores[ci] = best;
    }
    __syncthreads();

    // Deterministic parallel rank-count Top_J partition: sort_{(-score, min_idx)}
    const int base_res = s_res_count;
    for (int i = tid; i < cn; i += blockDim.x) {
      const float si = s_cand_scores[i];
      const int ni = s_cand_nodes[i];
      int rank = 0;
      for (int j = 0; j < cn; ++j) {
        if (j == i) continue;
        const float sj = s_cand_scores[j];
        if (sj > si || (sj == si && s_cand_nodes[j] < ni)) ++rank;
      }
      if (rank < J) {
        s_frontier[rank] = ni;
      } else {
        const int rp = base_res + (rank - J);
        if (rp < max_res_nodes) {
          my_res_nodes[rp] = child_off + ni;
          my_res_mask[rp] = 0xFFu;
        }
      }
    }
    if (tid == 0) {
      s_frontier_n = J;
      s_res_count = base_res + (cn - J);
    }
    __syncthreads();
  }

  // Step C: Score candidate blocks C from surviving leaf chunks F_H using Q4 signatures
  const int fn = s_frontier_n;
  const int n_cand_blocks = fn * blocks_per_chunk;

  for (int bi = warp_id; bi < n_cand_blocks; bi += 4) {
    const int fi = bi / blocks_per_chunk;
    const int local_b = bi % blocks_per_chunk;
    const int chunk_m = s_frontier[fi];

    for (int gi = 0; gi < gqa; ++gi) {
      float best_sub = -1e30f;
      const float* qs = s_qsig + gi * head_dim;
      for (int sb = 0; sb < r; ++sb) {
        const int sub_in_chunk = local_b * r + sb;
        const int64_t sig_idx =
            static_cast<int64_t>(chunk_m * sigs_per_chunk + sub_in_chunk) * n_kv_heads + h;
        const float slo = __half2float(sig_lo[sig_idx]);
        const float sst = __half2float(sig_step[sig_idx]);
        const uint8_t* sq = sig_q4 + sig_idx * (head_dim >> 1);
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
          const int c = g * 32 + lane;
          const uint8_t packed = sq[g * 16 + (lane >> 1)];
          const uint32_t nib = (lane & 1) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
          const float sv = slo + static_cast<float>(nib) * sst;
          acc += qs[c] * sv;
        }
        best_sub = fmaxf(best_sub, warp_sum(acc));
      }
      if (lane == 0) {
        s_bscores[gi * max_cand_blocks + bi] = best_sub;
      }
    }
  }
  __syncthreads();

  // Step D: Shared GQA Top_{k_s} + Round-Robin per-head Top_{k_g} up to budget P,
  //         plus append unselected leaves (or partial leaf remainders when B < C) to R.
  if (tid == 0) {
    uint8_t chosen[kMaxCandBlocks];
    int32_t global_blk[kMaxCandBlocks];
    for (int bi = 0; bi < n_cand_blocks; ++bi) {
      chosen[bi] = 0;
      const int fi = bi / blocks_per_chunk;
      const int local_b = bi % blocks_per_chunk;
      global_blk[bi] = s_frontier[fi] * blocks_per_chunk + local_b;
    }

    int sel_n = 0;
    const int eff_P = (P < n_cand_blocks) ? P : n_cand_blocks;
    const int eff_ks = (k_s < eff_P) ? k_s : eff_P;

    // 1) Shared top-k_s by max_g s_{gb}
    for (int pick = 0; pick < eff_ks; ++pick) {
      int best_bi = -1;
      float best_sc = -1e30f;
      for (int bi = 0; bi < n_cand_blocks; ++bi) {
        if (chosen[bi]) continue;
        float mx = -1e30f;
        for (int gi = 0; gi < gqa; ++gi) {
          mx = fmaxf(mx, s_bscores[gi * max_cand_blocks + bi]);
        }
        if (best_bi < 0 || mx > best_sc || (mx == best_sc && global_blk[bi] < global_blk[best_bi])) {
          best_bi = bi;
          best_sc = mx;
        }
      }
      if (best_bi >= 0) {
        chosen[best_bi] = 1;
        my_sel_blocks[sel_n++] = global_blk[best_bi];
      }
    }

    // 2) Per-head top-k_g in C \ S, merged via RoundRobin starting at head (q_pos mod |G|)
    if (sel_n < eff_P && k_g > 0) {
      constexpr int kMaxHeadLocal = 32;
      constexpr int kMaxKg = 16;
      const int eff_kg = (k_g < kMaxKg) ? k_g : kMaxKg;
      int16_t head_picks[kMaxHeadLocal][kMaxKg];
      int head_cnt[kMaxHeadLocal];
      const int gqa_cap = (gqa < kMaxHeadLocal) ? gqa : kMaxHeadLocal;

      for (int gi = 0; gi < gqa_cap; ++gi) {
        int cnt = 0;
        uint8_t used_here[kMaxCandBlocks];
        for (int bi = 0; bi < n_cand_blocks; ++bi) used_here[bi] = chosen[bi];
        for (int pk = 0; pk < eff_kg; ++pk) {
          int best_bi = -1;
          float best_sc = -1e30f;
          for (int bi = 0; bi < n_cand_blocks; ++bi) {
            if (used_here[bi]) continue;
            const float sc = s_bscores[gi * max_cand_blocks + bi];
            if (best_bi < 0 || sc > best_sc ||
                (sc == best_sc && global_blk[bi] < global_blk[best_bi])) {
              best_bi = bi;
              best_sc = sc;
            }
          }
          if (best_bi < 0) break;
          used_here[best_bi] = 1;
          head_picks[gi][cnt++] = static_cast<int16_t>(best_bi);
        }
        head_cnt[gi] = cnt;
      }

      const int g0 = q_pos % gqa_cap;
      int head_cursor[kMaxHeadLocal];
      for (int gi = 0; gi < gqa_cap; ++gi) head_cursor[gi] = 0;

      bool progress = true;
      while (sel_n < eff_P && progress) {
        progress = false;
        for (int step = 0; step < gqa_cap && sel_n < eff_P; ++step) {
          const int gi = (g0 + step) % gqa_cap;
          while (head_cursor[gi] < head_cnt[gi]) {
            const int bi = head_picks[gi][head_cursor[gi]++];
            if (!chosen[bi]) {
              chosen[bi] = 1;
              my_sel_blocks[sel_n++] = global_blk[bi];
              progress = true;
              break;
            }
          }
        }
      }
    }

    // 3) Remaining unselected leaves / partial leaf remainders -> R
    int rc = s_res_count;
    for (int fi = 0; fi < fn; ++fi) {
      const int chunk_m = s_frontier[fi];
      if (blocks_per_chunk == 1) {
        if (!chosen[fi] && rc < max_res_nodes) {
          my_res_nodes[rc] = chunk_m;  // level 0 offset is 0
          my_res_mask[rc] = 0xFFu;
          ++rc;
        }
      } else {
        uint8_t keep = 0u;
        for (int lb = 0; lb < blocks_per_chunk; ++lb) {
          if (!chosen[fi * blocks_per_chunk + lb]) keep |= static_cast<uint8_t>(1u << lb);
        }
        const uint8_t full_mask = static_cast<uint8_t>((1u << blocks_per_chunk) - 1u);
        if (keep != 0u && rc < max_res_nodes) {
          my_res_nodes[rc] = chunk_m;
          my_res_mask[rc] = (keep == full_mask) ? 0xFFu : keep;
          ++rc;
        }
      }
    }

    sel_count_out[t_idx * n_kv_heads + h] = sel_n;
    res_count_out[t_idx * n_kv_heads + h] = rc;
  }
}

// ---------------------------------------------------------------------------------------------
// 6. Selective Attention Compute Kernel (Single-Pass or Split-K) + Online Certificate L_g.
// Grid: (T * n_splits, n_q_heads), Block: 32 (1 warp).
// When n_splits == 1: writes directly to `out` (and optional `kl_cert_out`).
// When n_splits > 1: writes partial (m, l, o, log_z_plus) for `selective_attn_merge_kernel`.
// ---------------------------------------------------------------------------------------------
__global__ void selective_attn_compute_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ sink_k,
    const __nv_bfloat16* __restrict__ sink_v,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    const uint32_t* __restrict__ cold_k_q3,
    const __half* __restrict__ cold_k_lo,
    const __half* __restrict__ cold_k_step,
    const uint32_t* __restrict__ cold_v_q3,
    const __half* __restrict__ cold_v_lo,
    const __half* __restrict__ cold_v_step,
    const __half* __restrict__ tree_box_lo,
    const __half* __restrict__ tree_box_hi,
    const float* __restrict__ tree_mean_k,
    const float* __restrict__ tree_mean_v,
    const int32_t* __restrict__ tree_count,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_count_arr,
    const int32_t* __restrict__ res_nodes,
    const uint8_t* __restrict__ res_mask,
    const int32_t* __restrict__ res_count_arr,
    const float* __restrict__ rope_inv_freq,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    float* __restrict__ split_zplus,
    float* __restrict__ kl_cert_out,
    float* __restrict__ log_z_hat_out,
    float* __restrict__ log_z_plus_out,
    int T, int pos0, int S, int M, int hot_ring_cap,
    int n_q_heads, int n_kv_heads, int head_dim,
    int B, int P, int max_res_nodes, int eta,
    float attn_scale, bool has_rope, bool compute_cert, int n_splits) {
  const int t_idx = blockIdx.x / n_splits;
  const int sp = blockIdx.x % n_splits;
  const int qh = blockIdx.y;
  const int lane = threadIdx.x;
  if (t_idx >= T || qh >= n_q_heads) return;

  const int gqa = n_q_heads / n_kv_heads;
  const int kvh = qh / gqa;
  const int n_groups = head_dim >> 5;
  const int kv_dim = n_kv_heads * head_dim;
  const int q_pos = pos0 + t_idx;
  const int s_lim = (S < q_pos + 1) ? S : (q_pos + 1);
  const int hot_start = s_lim + M * kChunkSize;
  const int hot_cnt = (q_pos + 1 > hot_start) ? (q_pos + 1 - hot_start) : 0;

  // Load query x_g = R_{q_pos} q_{t,g}^{(0)} * attn_scale
  const __nv_bfloat16* qr =
      q_in + (static_cast<int64_t>(t_idx) * n_q_heads + qh) * head_dim;
  float xv[kMaxGroups];
  float ov[kMaxGroups];
#pragma unroll
  for (int g = 0; g < kMaxGroups; ++g) {
    xv[g] = 0.0f;
    ov[g] = 0.0f;
  }
  for (int g = 0; g < n_groups; ++g) {
    const int c = g * 32 + lane;
    const float qf = __bfloat162float(qr[c]);
    const float qrot = has_rope ? apply_rope_lane(qf, lane, g, q_pos, rope_inv_freq) : qf;
    xv[g] = qrot * attn_scale;
  }

  float m_hat = -1e30f;
  float l_hat = 0.0f;
  float m_plus = -1e30f;
  float l_plus = 0.0f;

  auto attend_token = [&](float dot, const float vv[kMaxGroups]) {
    if (compute_cert) lse_accumulate(m_plus, l_plus, dot);
    const float nm = fmaxf(m_hat, dot);
    const float alpha = (m_hat <= -1e29f) ? 0.0f : expf(m_hat - nm);
    const float w = expf(dot - nm);
    l_hat = l_hat * alpha + w;
    for (int g = 0; g < n_groups; ++g) ov[g] = ov[g] * alpha + w * vv[g];
    m_hat = nm;
  };

  // 1) Hot sink tokens [0, s_lim)
  for (int pos = sp; pos < s_lim; pos += n_splits) {
    const __nv_bfloat16* kr = sink_k + static_cast<int64_t>(pos) * kv_dim + kvh * head_dim;
    const __nv_bfloat16* vr = sink_v + static_cast<int64_t>(pos) * kv_dim + kvh * head_dim;
    float dot = 0.0f;
    float vv[kMaxGroups];
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      const float kp = __bfloat162float(kr[c]);
      const float kj = has_rope ? apply_rope_lane(kp, lane, g, pos, rope_inv_freq) : kp;
      dot += xv[g] * kj;
      vv[g] = __bfloat162float(vr[c]);
    }
    attend_token(warp_sum(dot), vv);
  }

  // 2) Hot recent window [hot_start, q_pos]
  for (int i = sp; i < hot_cnt; i += n_splits) {
    const int pos = hot_start + i;
    const int slot = pos % hot_ring_cap;
    const __nv_bfloat16* kr = ring_k + static_cast<int64_t>(slot) * kv_dim + kvh * head_dim;
    const __nv_bfloat16* vr = ring_v + static_cast<int64_t>(slot) * kv_dim + kvh * head_dim;
    float dot = 0.0f;
    float vv[kMaxGroups];
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      const float kp = __bfloat162float(kr[c]);
      const float kj = has_rope ? apply_rope_lane(kp, lane, g, pos, rope_inv_freq) : kp;
      dot += xv[g] * kj;
      vv[g] = __bfloat162float(vr[c]);
    }
    attend_token(warp_sum(dot), vv);
  }

  if (M > 0) {
    const int sel_n = sel_count_arr[t_idx * n_kv_heads + kvh];
    const int32_t* my_sel = sel_blocks + static_cast<int64_t>(t_idx * n_kv_heads + kvh) * P;

    // 3) Selected cold blocks U (3-bit K & V dequantized on the fly in registers)
    for (int bi = sp; bi < sel_n; bi += n_splits) {
      const int blk = my_sel[bi];
      const int tok0 = blk * B;
      const int chunk = tok0 / kChunkSize;
      const __half* klo_row = cold_k_lo + (static_cast<int64_t>(chunk) * n_kv_heads + kvh) * head_dim;
      const __half* kst_row = cold_k_step + (static_cast<int64_t>(chunk) * n_kv_heads + kvh) * head_dim;

      float klo_r[kMaxGroups];
      float kst_r[kMaxGroups];
      for (int g = 0; g < n_groups; ++g) {
        const int c = g * 32 + lane;
        klo_r[g] = __half2float(klo_row[c]);
        kst_r[g] = __half2float(kst_row[c]);
      }

      for (int tau = 0; tau < B; ++tau) {
        const int cold_tok = tok0 + tau;
        const int pos = S + cold_tok;
        const uint32_t* kq_row =
            cold_k_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * (n_groups * 3);
        const uint32_t* vq_row =
            cold_v_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * (n_groups * 3);
        const __half* vlo_row =
            cold_v_lo + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * n_groups;
        const __half* vst_row =
            cold_v_step + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * n_groups;

        float dot = 0.0f;
        float vv[kMaxGroups];
        for (int g = 0; g < n_groups; ++g) {
          const float k_pre = dequant3_bitplane(
              kq_row[g * 3 + 0], kq_row[g * 3 + 1], kq_row[g * 3 + 2],
              lane, klo_r[g], kst_r[g]);
          const float kj = has_rope ? apply_rope_lane(k_pre, lane, g, pos, rope_inv_freq) : k_pre;
          dot += xv[g] * kj;
          vv[g] = dequant3_bitplane(
              vq_row[g * 3 + 0], vq_row[g * 3 + 1], vq_row[g * 3 + 2],
              lane, __half2float(vlo_row[g]), __half2float(vst_row[g]));
        }
        attend_token(warp_sum(dot), vv);
      }
    }

    // 4) Residual nodes R (mass-weighted centroids when eta == 1, plus Z_g^+ secant bound)
    if (eta != 0 || compute_cert) {
      const int res_n = res_count_arr[t_idx * n_kv_heads + kvh];
      const int32_t* my_res =
          res_nodes + static_cast<int64_t>(t_idx * n_kv_heads + kvh) * max_res_nodes;
      const uint8_t* my_rmask =
          res_mask + static_cast<int64_t>(t_idx * n_kv_heads + kvh) * max_res_nodes;

      for (int ri = sp; ri < res_n; ri += n_splits) {
        const int node = my_res[ri];
        const uint8_t rmask = my_rmask[ri];
        const int64_t node_base = (static_cast<int64_t>(node) * n_kv_heads + kvh) * head_dim;

        int32_t cnt = 0;
        float z_bar = 0.0f;
        float mv[kMaxGroups];

        if (rmask == 0xFFu) {
          cnt = tree_count[node];
          const float* mk = tree_mean_k + node_base;
          const float* mv_ptr = tree_mean_v + node_base;
          float dot = 0.0f;
          for (int g = 0; g < n_groups; ++g) {
            const int c = g * 32 + lane;
            dot += xv[g] * mk[c];
            mv[g] = mv_ptr[c];
          }
          z_bar = warp_sum(dot);
        } else {
          // Partial leaf remainder D = A \ U for B < C: sum exact unselected sub-blocks
          const int chunk = node;  // level 0 node index == chunk index
          const __half* klo_row =
              cold_k_lo + (static_cast<int64_t>(chunk) * n_kv_heads + kvh) * head_dim;
          const __half* kst_row =
              cold_k_step + (static_cast<int64_t>(chunk) * n_kv_heads + kvh) * head_dim;
          float klo_r[kMaxGroups], kst_r[kMaxGroups];
          float k_acc[kMaxGroups], v_acc[kMaxGroups];
          for (int g = 0; g < n_groups; ++g) {
            const int c = g * 32 + lane;
            klo_r[g] = __half2float(klo_row[c]);
            kst_r[g] = __half2float(kst_row[c]);
            k_acc[g] = 0.0f;
            v_acc[g] = 0.0f;
          }
          const int blocks_per_chunk = kChunkSize / B;
          for (int lb = 0; lb < blocks_per_chunk; ++lb) {
            if (((rmask >> lb) & 1u) == 0u) continue;
            cnt += B;
            const int tok0 = chunk * kChunkSize + lb * B;
            for (int tau = 0; tau < B; ++tau) {
              const int cold_tok = tok0 + tau;
              const int pos = S + cold_tok;
              const uint32_t* kq_row =
                  cold_k_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * (n_groups * 3);
              const uint32_t* vq_row =
                  cold_v_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * (n_groups * 3);
              const __half* vlo_row =
                  cold_v_lo + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * n_groups;
              const __half* vst_row =
                  cold_v_step + (static_cast<int64_t>(cold_tok) * n_kv_heads + kvh) * n_groups;
              for (int g = 0; g < n_groups; ++g) {
                const float k_pre = dequant3_bitplane(
                    kq_row[g * 3 + 0], kq_row[g * 3 + 1], kq_row[g * 3 + 2],
                    lane, klo_r[g], kst_r[g]);
                const float kj =
                    has_rope ? apply_rope_lane(k_pre, lane, g, pos, rope_inv_freq) : k_pre;
                k_acc[g] += kj;
                v_acc[g] += dequant3_bitplane(
                    vq_row[g * 3 + 0], vq_row[g * 3 + 1], vq_row[g * 3 + 2],
                    lane, __half2float(vlo_row[g]), __half2float(vst_row[g]));
              }
            }
          }
          const float inv_cnt = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
          float dot = 0.0f;
          for (int g = 0; g < n_groups; ++g) {
            dot += xv[g] * (k_acc[g] * inv_cnt);
            mv[g] = v_acc[g] * inv_cnt;
          }
          z_bar = warp_sum(dot);
        }

        if (cnt <= 0) continue;
        const float log_cnt = logf(static_cast<float>(cnt));

        if (eta != 0) {
          const float z_eff = z_bar + log_cnt;
          const float nm = fmaxf(m_hat, z_eff);
          const float alpha = (m_hat <= -1e29f) ? 0.0f : expf(m_hat - nm);
          const float w = expf(z_eff - nm);
          l_hat = l_hat * alpha + w;
          for (int g = 0; g < n_groups; ++g) ov[g] = ov[g] * alpha + w * mv[g];
          m_hat = nm;
        }

        if (compute_cert) {
          const __half* blo = tree_box_lo + node_base;
          const __half* bhi = tree_box_hi + node_base;
          float lo_acc = 0.0f;
          float hi_acc = 0.0f;
          for (int g = 0; g < n_groups; ++g) {
            const int c = g * 32 + lane;
            const float bl = __half2float(blo[c]);
            const float bh = __half2float(bhi[c]);
            const float qv = xv[g];
            lo_acc += (qv >= 0.0f) ? (qv * bl) : (qv * bh);
            hi_acc += (qv >= 0.0f) ? (qv * bh) : (qv * bl);
          }
          const float l_gD = warp_sum(lo_acc);
          const float h_gD = warp_sum(hi_acc);
          float log_c;
          if (h_gD > l_gD + 1e-7f) {
            const float zc = fminf(fmaxf(z_bar, l_gD), h_gD);
            const float inv_span = 1.0f / (h_gD - l_gD);
            const float w_lo = (h_gD - zc) * inv_span;
            const float w_hi = (zc - l_gD) * inv_span;
            log_c = h_gD + logf(fmaxf(w_hi + w_lo * expf(l_gD - h_gD), 1e-38f));
          } else {
            log_c = h_gD;
          }
          lse_accumulate(m_plus, l_plus, log_cnt + log_c);
        }
      }
    }
  }

  if (n_splits == 1) {
    const float inv_l = 1.0f / fmaxf(l_hat, 1e-30f);
    __nv_bfloat16* orow = out + (static_cast<int64_t>(t_idx) * n_q_heads + qh) * head_dim;
    for (int g = 0; g < n_groups; ++g) {
      orow[g * 32 + lane] = __float2bfloat16(ov[g] * inv_l);
    }
    if (compute_cert && lane == 0 && t_idx == T - 1) {
      const float log_zh = m_hat + logf(fmaxf(l_hat, 1e-38f));
      const float log_zp = m_plus + logf(fmaxf(l_plus, 1e-38f));
      const float lg = fmaxf(0.0f, log_zp - log_zh);
      if (kl_cert_out) kl_cert_out[qh] = lg;
      if (log_z_hat_out) log_z_hat_out[qh] = log_zh;
      if (log_z_plus_out) log_z_plus_out[qh] = log_zp;
    }
  } else {
    // Store partial split result for merge kernel (used for T == 1 decode)
    const int slot = qh * n_splits + sp;
    if (lane == 0) {
      split_m[slot] = m_hat;
      split_l[slot] = l_hat;
      if (compute_cert) {
        split_zplus[slot] = (l_plus > 0.0f) ? (m_plus + logf(l_plus)) : -1e30f;
      }
    }
    float* o_dst = split_o + static_cast<int64_t>(slot) * head_dim;
    for (int g = 0; g < n_groups; ++g) {
      o_dst[g * 32 + lane] = ov[g];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 7. Split-K Merge Kernel (for T == 1 high-occupancy decode).
// Grid: (n_q_heads), Block: 32 (1 warp).
// ---------------------------------------------------------------------------------------------
__global__ void selective_attn_merge_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const float* __restrict__ split_zplus,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ kl_cert_out,
    float* __restrict__ log_z_hat_out,
    float* __restrict__ log_z_plus_out,
    int n_q_heads, int head_dim, int n_splits, bool compute_cert) {
  const int qh = blockIdx.x;
  const int lane = threadIdx.x;
  if (qh >= n_q_heads) return;
  const int n_groups = head_dim >> 5;

  float m_tot = -1e30f;
  float l_tot = 0.0f;
  float o_tot[kMaxGroups];
#pragma unroll
  for (int g = 0; g < kMaxGroups; ++g) o_tot[g] = 0.0f;

  float mp_tot = -1e30f;
  float lp_tot = 0.0f;

  for (int sp = 0; sp < n_splits; ++sp) {
    const int slot = qh * n_splits + sp;
    const float ms = split_m[slot];
    const float ls = split_l[slot];
    if (compute_cert) {
      const float lzp = split_zplus[slot];
      if (lzp > -1e29f) lse_accumulate(mp_tot, lp_tot, lzp);
    }
    if (ls <= 0.0f || ms <= -1e29f) continue;
    const float nm = fmaxf(m_tot, ms);
    const float a_prev = (m_tot <= -1e29f) ? 0.0f : expf(m_tot - nm);
    const float a_cur = expf(ms - nm);
    l_tot = l_tot * a_prev + ls * a_cur;
    const float* os = split_o + static_cast<int64_t>(slot) * head_dim;
    for (int g = 0; g < n_groups; ++g) {
      o_tot[g] = o_tot[g] * a_prev + os[g * 32 + lane] * a_cur;
    }
    m_tot = nm;
  }

  const float inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
  __nv_bfloat16* orow = out + static_cast<int64_t>(qh) * head_dim;
  for (int g = 0; g < n_groups; ++g) {
    orow[g * 32 + lane] = __float2bfloat16(o_tot[g] * inv_l);
  }
  if (compute_cert && lane == 0) {
    const float log_zh = m_tot + logf(fmaxf(l_tot, 1e-38f));
    const float log_zp = mp_tot + logf(fmaxf(lp_tot, 1e-38f));
    const float lg = fmaxf(0.0f, log_zp - log_zh);
    if (kl_cert_out) kl_cert_out[qh] = lg;
    if (log_z_hat_out) log_z_hat_out[qh] = log_zh;
    if (log_z_plus_out) log_z_plus_out[qh] = log_zp;
  }
}

// ---------------------------------------------------------------------------------------------
// 8. Debug export kernel (for FP64 oracle verification of D_KL and output error theorems).
// ---------------------------------------------------------------------------------------------
__global__ void debug_export_kv_kernel(
    const __nv_bfloat16* __restrict__ sink_k,
    const __nv_bfloat16* __restrict__ sink_v,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    const uint32_t* __restrict__ cold_k_q3,
    const __half* __restrict__ cold_k_lo,
    const __half* __restrict__ cold_k_step,
    const uint32_t* __restrict__ cold_v_q3,
    const __half* __restrict__ cold_v_lo,
    const __half* __restrict__ cold_v_step,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int n, int S, int M, int hot_ring_cap,
    int n_kv_heads, int head_dim, bool has_rope) {
  const int pos = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (pos >= n || h >= n_kv_heads) return;

  const int n_groups = head_dim >> 5;
  const int kv_dim = n_kv_heads * head_dim;
  const int s_lim = (S < n) ? S : n;
  const int cold_end = s_lim + M * kChunkSize;

  float* kd = k_out + (static_cast<int64_t>(pos) * n_kv_heads + h) * head_dim;
  float* vd = v_out + (static_cast<int64_t>(pos) * n_kv_heads + h) * head_dim;

  if (pos < s_lim) {
    const __nv_bfloat16* kr = sink_k + static_cast<int64_t>(pos) * kv_dim + h * head_dim;
    const __nv_bfloat16* vr = sink_v + static_cast<int64_t>(pos) * kv_dim + h * head_dim;
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      const float kp = __bfloat162float(kr[c]);
      kd[c] = has_rope ? apply_rope_lane(kp, lane, g, pos, rope_inv_freq) : kp;
      vd[c] = __bfloat162float(vr[c]);
    }
  } else if (pos >= cold_end) {
    const int slot = pos % hot_ring_cap;
    const __nv_bfloat16* kr = ring_k + static_cast<int64_t>(slot) * kv_dim + h * head_dim;
    const __nv_bfloat16* vr = ring_v + static_cast<int64_t>(slot) * kv_dim + h * head_dim;
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      const float kp = __bfloat162float(kr[c]);
      kd[c] = has_rope ? apply_rope_lane(kp, lane, g, pos, rope_inv_freq) : kp;
      vd[c] = __bfloat162float(vr[c]);
    }
  } else {
    const int cold_tok = pos - S;
    const int chunk = cold_tok / kChunkSize;
    const uint32_t* kq_row =
        cold_k_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * (n_groups * 3);
    const __half* klo_row = cold_k_lo + (static_cast<int64_t>(chunk) * n_kv_heads + h) * head_dim;
    const __half* kst_row = cold_k_step + (static_cast<int64_t>(chunk) * n_kv_heads + h) * head_dim;
    const uint32_t* vq_row =
        cold_v_q3 + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * (n_groups * 3);
    const __half* vlo_row = cold_v_lo + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * n_groups;
    const __half* vst_row = cold_v_step + (static_cast<int64_t>(cold_tok) * n_kv_heads + h) * n_groups;
    for (int g = 0; g < n_groups; ++g) {
      const int c = g * 32 + lane;
      const float kp = dequant3_bitplane(
          kq_row[g * 3 + 0], kq_row[g * 3 + 1], kq_row[g * 3 + 2],
          lane, __half2float(klo_row[c]), __half2float(kst_row[c]));
      kd[c] = has_rope ? apply_rope_lane(kp, lane, g, pos, rope_inv_freq) : kp;
      vd[c] = dequant3_bitplane(
          vq_row[g * 3 + 0], vq_row[g * 3 + 1], vq_row[g * 3 + 2],
          lane, __half2float(vlo_row[g]), __half2float(vst_row[g]));
    }
  }
}

int ceil_log2_u(int x) noexcept {
  int h = 0;
  int p = 1;
  while (p < x) {
    p <<= 1;
    ++h;
  }
  return h;
}

void compute_tree_layout(int max_chunks, std::vector<int>& offsets, int& total_nodes, int& levels) {
  offsets.clear();
  if (max_chunks <= 0) {
    total_nodes = 0;
    levels = 0;
    offsets.push_back(0);
    return;
  }
  int cnt = max_chunks;
  int off = 0;
  while (true) {
    offsets.push_back(off);
    off += cnt;
    if (cnt == 1) break;
    cnt = (cnt + 1) >> 1;
  }
  offsets.push_back(off);
  total_nodes = off;
  levels = static_cast<int>(offsets.size()) - 1;
}

template <typename T>
void alloc_cold(T*& ptr, std::size_t count, bool on_host,
                std::size_t& vram_acc, std::size_t& host_acc) {
  ptr = nullptr;
  if (count == 0) return;
  const std::size_t bytes = count * sizeof(T);
  if (on_host) {
    AB_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), bytes, cudaHostAllocMapped));
    host_acc += bytes;
  } else {
    AB_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    vram_acc += bytes;
  }
}

template <typename T>
void free_cold(T*& ptr, bool on_host) {
  if (!ptr) return;
  if (on_host) {
    cudaFreeHost(ptr);
  } else {
    cudaFree(ptr);
  }
  ptr = nullptr;
}

template <typename T>
void alloc_gpu(T*& ptr, std::size_t count, std::size_t& vram_acc) {
  ptr = nullptr;
  if (count == 0) return;
  const std::size_t bytes = count * sizeof(T);
  AB_CUDA_CHECK(cudaMalloc(&ptr, bytes));
  vram_acc += bytes;
}

template <typename T>
void free_gpu(T*& ptr) {
  if (!ptr) return;
  cudaFree(ptr);
  ptr = nullptr;
}

}  // namespace

SelectiveKvCache::~SelectiveKvCache() { release(); }

SelectiveKvCache::SelectiveKvCache(SelectiveKvCache&& o) noexcept {
  *this = std::move(o);
}

SelectiveKvCache& SelectiveKvCache::operator=(SelectiveKvCache&& o) noexcept {
  if (this == &o) return *this;
  release();
  cfg_ = o.cfg_;
  device_id_ = o.device_id_;
  initialized_ = o.initialized_;
  num_tokens_ = o.num_tokens_;
  num_cold_chunks_ = o.num_cold_chunks_;
  cap_chunks_ = o.cap_chunks_;
  cap_tokens_ = o.cap_tokens_;
  max_levels_ = o.max_levels_;
  hot_ring_cap_ = o.hot_ring_cap_;
  sigs_per_chunk_ = o.sigs_per_chunk_;
  blocks_per_chunk_ = o.blocks_per_chunk_;
  subblocks_per_block_ = o.subblocks_per_block_;
  subblock_len_ = o.subblock_len_;
  vram_bytes_ = o.vram_bytes_;
  host_bytes_ = o.host_bytes_;
  level_offsets_ = std::move(o.level_offsets_);
  total_tree_nodes_ = o.total_tree_nodes_;
  d_sink_k_ = o.d_sink_k_; o.d_sink_k_ = nullptr;
  d_sink_v_ = o.d_sink_v_; o.d_sink_v_ = nullptr;
  d_ring_k_ = o.d_ring_k_; o.d_ring_k_ = nullptr;
  d_ring_v_ = o.d_ring_v_; o.d_ring_v_ = nullptr;
  cold_k_q3_ = o.cold_k_q3_; o.cold_k_q3_ = nullptr;
  cold_k_lo_ = o.cold_k_lo_; o.cold_k_lo_ = nullptr;
  cold_k_step_ = o.cold_k_step_; o.cold_k_step_ = nullptr;
  cold_v_q3_ = o.cold_v_q3_; o.cold_v_q3_ = nullptr;
  cold_v_lo_ = o.cold_v_lo_; o.cold_v_lo_ = nullptr;
  cold_v_step_ = o.cold_v_step_; o.cold_v_step_ = nullptr;
  d_tree_box_lo_ = o.d_tree_box_lo_; o.d_tree_box_lo_ = nullptr;
  d_tree_box_hi_ = o.d_tree_box_hi_; o.d_tree_box_hi_ = nullptr;
  d_tree_mean_k_ = o.d_tree_mean_k_; o.d_tree_mean_k_ = nullptr;
  d_tree_mean_v_ = o.d_tree_mean_v_; o.d_tree_mean_v_ = nullptr;
  d_tree_count_ = o.d_tree_count_; o.d_tree_count_ = nullptr;
  d_sig_q4_ = o.d_sig_q4_; o.d_sig_q4_ = nullptr;
  d_sig_lo_ = o.d_sig_lo_; o.d_sig_lo_ = nullptr;
  d_sig_step_ = o.d_sig_step_; o.d_sig_step_ = nullptr;
  d_rope_inv_freq_ = o.d_rope_inv_freq_; o.d_rope_inv_freq_ = nullptr;
  d_pi_mask_ = o.d_pi_mask_; o.d_pi_mask_ = nullptr;
  d_level_offsets_ = o.d_level_offsets_; o.d_level_offsets_ = nullptr;
  d_sel_blocks_ = o.d_sel_blocks_; o.d_sel_blocks_ = nullptr;
  d_sel_count_ = o.d_sel_count_; o.d_sel_count_ = nullptr;
  d_res_nodes_ = o.d_res_nodes_; o.d_res_nodes_ = nullptr;
  d_res_mask_ = o.d_res_mask_; o.d_res_mask_ = nullptr;
  d_res_count_ = o.d_res_count_; o.d_res_count_ = nullptr;
  max_res_nodes_ = o.max_res_nodes_;
  d_split_m_ = o.d_split_m_; o.d_split_m_ = nullptr;
  d_split_l_ = o.d_split_l_; o.d_split_l_ = nullptr;
  d_split_o_ = o.d_split_o_; o.d_split_o_ = nullptr;
  d_split_zplus_ = o.d_split_zplus_; o.d_split_zplus_ = nullptr;
  d_last_kl_ = o.d_last_kl_; o.d_last_kl_ = nullptr;
  o.initialized_ = false;
  o.vram_bytes_ = 0;
  o.host_bytes_ = 0;
  return *this;
}

void SelectiveKvCache::estimate_bytes(
    const SelectiveAttnConfig& cfg, int tokens,
    std::size_t* out_vram_bytes, std::size_t* out_host_bytes) {
  const std::size_t Hkv = static_cast<std::size_t>(cfg.n_kv_heads);
  const std::size_t D = static_cast<std::size_t>(cfg.head_dim);
  const std::size_t n_groups = D / 32;
  const int C = kChunkSize;
  const int hot_ring_cap = (cfg.W + 2) * C;
  const int chunks = std::max(1, (std::max(0, tokens - cfg.S) + C - 1) / C);
  const std::size_t cold_toks = static_cast<std::size_t>(chunks) * C;

  std::vector<int> offs;
  int tot_nodes = 0, lvls = 0;
  compute_tree_layout(chunks, offs, tot_nodes, lvls);

  const int subblock_len = std::max(1, cfg.B / std::max(1, cfg.r));
  const int sigs_per_chunk = C / subblock_len;

  // Hot BF16 buffers (always GPU)
  std::size_t vram = 2ULL * static_cast<std::size_t>(cfg.S + hot_ring_cap) * Hkv * D * 2ULL;

  // Dyadic segment tree (always GPU): 2*FP16 box + 2*FP32 mean + int32 count
  vram += static_cast<std::size_t>(tot_nodes) * (Hkv * D * (2ULL * 2ULL + 2ULL * 4ULL) + 4ULL);

  // Q4 sub-block signatures (always GPU)
  const std::size_t tot_sigs = static_cast<std::size_t>(chunks) * sigs_per_chunk * Hkv;
  vram += tot_sigs * (D / 2ULL + 4ULL);

  // Small scratch buffers
  vram += 512ULL * 1024ULL;

  // Cold 3-bit K/V payloads & scales (GPU or Host RAM)
  const std::size_t cold_bytes =
      2ULL * cold_toks * Hkv * n_groups * 3ULL * sizeof(uint32_t) +          // K & V 3-bit bitplanes
      2ULL * static_cast<std::size_t>(chunks) * Hkv * D * sizeof(__half) +   // K per-channel lo/step
      2ULL * cold_toks * Hkv * n_groups * sizeof(__half);                    // V group-32 lo/step

  std::size_t host = 0;
  if (cfg.cold_on_host) {
    host = cold_bytes;
  } else {
    vram += cold_bytes;
  }
  if (out_vram_bytes) *out_vram_bytes = vram;
  if (out_host_bytes) *out_host_bytes = host;
}

void SelectiveKvCache::init(const SelectiveAttnConfig& cfg, int device_id) {
  release();
  if (cfg.head_dim <= 0 || (cfg.head_dim % 32) != 0 || cfg.head_dim > kMaxHeadDim) {
    throw std::invalid_argument("SelectiveKvCache: head_dim must be a multiple of 32 in [32, 256]");
  }
  if (cfg.n_kv_heads <= 0 || cfg.n_q_heads <= 0 || (cfg.n_q_heads % cfg.n_kv_heads) != 0) {
    throw std::invalid_argument("SelectiveKvCache: invalid GQA head configuration");
  }
  if (cfg.B != 64 && cfg.B != 16) {
    throw std::invalid_argument("SelectiveKvCache: B must be 64 or 16");
  }
  if (cfg.r <= 0 || (cfg.B % cfg.r) != 0) {
    throw std::invalid_argument("SelectiveKvCache: r must divide B");
  }
  const int a = cfg.B / cfg.r;
  if ((kChunkSize % a) != 0 || ((kChunkSize / a) % 4) != 0) {
    throw std::invalid_argument("SelectiveKvCache: C / (B/r) must be a multiple of 4");
  }
  if (cfg.J <= 0 || cfg.J > kMaxBeamJ) {
    throw std::invalid_argument("SelectiveKvCache: J must be in [1, 128]");
  }
  if (cfg.W < 1) {
    throw std::invalid_argument("SelectiveKvCache: W must be >= 1");
  }

  cfg_ = cfg;
  cfg_.C = kChunkSize;
  if (cfg_.attn_scale <= 0.0f) {
    cfg_.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
  }
  blocks_per_chunk_ = kChunkSize / cfg_.B;
  subblocks_per_block_ = cfg_.r;
  subblock_len_ = a;
  sigs_per_chunk_ = kChunkSize / a;
  if (cfg_.J * blocks_per_chunk_ > kMaxCandBlocks) {
    throw std::invalid_argument("SelectiveKvCache: J * (C/B) exceeds kMaxCandBlocks (512)");
  }
  if (cfg_.P > cfg_.J * blocks_per_chunk_) {
    cfg_.P = cfg_.J * blocks_per_chunk_;
  }
  if (cfg_.k_s > cfg_.P) cfg_.k_s = cfg_.P;

  if (device_id >= 0) {
    device_id_ = device_id;
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
  } else {
    AB_CUDA_CHECK(cudaGetDevice(&device_id_));
  }

  hot_ring_cap_ = (cfg_.W + 2) * kChunkSize;
  const int max_possible_chunks = std::max(1, (std::max(0, cfg_.max_ctx - cfg_.S) + kChunkSize - 1) / kChunkSize);
  const int max_h = ceil_log2_u(std::max(1, max_possible_chunks));
  max_res_nodes_ = cfg_.J * (max_h + 2) + cfg_.J;

  // Allocate fixed-size hot buffers, RoPE tables, and static per-step scratch
  const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
  if (cfg_.S > 0) {
    alloc_gpu(d_sink_k_, static_cast<std::size_t>(cfg_.S) * kv_dim, vram_bytes_);
    alloc_gpu(d_sink_v_, static_cast<std::size_t>(cfg_.S) * kv_dim, vram_bytes_);
  }
  alloc_gpu(d_ring_k_, static_cast<std::size_t>(hot_ring_cap_) * kv_dim, vram_bytes_);
  alloc_gpu(d_ring_v_, static_cast<std::size_t>(hot_ring_cap_) * kv_dim, vram_bytes_);

  if (cfg_.rope_theta > 0.0f) {
    const int half_d = cfg_.head_dim / 2;
    std::vector<float> h_inv(static_cast<std::size_t>(half_d));
    std::vector<uint8_t> h_pi(static_cast<std::size_t>(half_d), 0);
    int pi_cnt = 0;
    const float lambda = static_cast<float>(subblock_len_);
    constexpr float kHalfPi = 1.5707963267948966f;
    for (int m = 0; m < half_d; ++m) {
      h_inv[m] = std::pow(cfg_.rope_theta, -2.0f * static_cast<float>(m) / static_cast<float>(cfg_.head_dim));
      if (h_inv[m] * (lambda - 1.0f) < kHalfPi) {
        h_pi[m] = 1;
        ++pi_cnt;
      }
    }
    if (pi_cnt == 0) std::fill(h_pi.begin(), h_pi.end(), 1);  // J = empty => Pi = I_d
    alloc_gpu(d_rope_inv_freq_, static_cast<std::size_t>(half_d), vram_bytes_);
    alloc_gpu(d_pi_mask_, static_cast<std::size_t>(half_d), vram_bytes_);
    AB_CUDA_CHECK(cudaMemcpy(d_rope_inv_freq_, h_inv.data(), half_d * sizeof(float), cudaMemcpyHostToDevice));
    AB_CUDA_CHECK(cudaMemcpy(d_pi_mask_, h_pi.data(), half_d * sizeof(uint8_t), cudaMemcpyHostToDevice));
  }

  alloc_gpu(d_level_offsets_, static_cast<std::size_t>(kMaxTreeLevels + 2), vram_bytes_);
  alloc_gpu(d_sel_blocks_, static_cast<std::size_t>(kChunkSize) * cfg_.n_kv_heads * std::max(1, cfg_.P), vram_bytes_);
  alloc_gpu(d_sel_count_, static_cast<std::size_t>(kChunkSize) * cfg_.n_kv_heads, vram_bytes_);
  alloc_gpu(d_res_nodes_, static_cast<std::size_t>(kChunkSize) * cfg_.n_kv_heads * max_res_nodes_, vram_bytes_);
  alloc_gpu(d_res_mask_, static_cast<std::size_t>(kChunkSize) * cfg_.n_kv_heads * max_res_nodes_, vram_bytes_);
  alloc_gpu(d_res_count_, static_cast<std::size_t>(kChunkSize) * cfg_.n_kv_heads, vram_bytes_);

  alloc_gpu(d_split_m_, static_cast<std::size_t>(cfg_.n_q_heads) * kMaxSplitK, vram_bytes_);
  alloc_gpu(d_split_l_, static_cast<std::size_t>(cfg_.n_q_heads) * kMaxSplitK, vram_bytes_);
  alloc_gpu(d_split_o_, static_cast<std::size_t>(cfg_.n_q_heads) * kMaxSplitK * cfg_.head_dim, vram_bytes_);
  alloc_gpu(d_split_zplus_, static_cast<std::size_t>(cfg_.n_q_heads) * kMaxSplitK, vram_bytes_);
  alloc_gpu(d_last_kl_, static_cast<std::size_t>(cfg_.n_q_heads), vram_bytes_);
  AB_CUDA_CHECK(cudaMemset(d_last_kl_, 0, static_cast<std::size_t>(cfg_.n_q_heads) * sizeof(float)));

  const int init_toks = std::min(cfg_.max_ctx, std::max(cfg_.initial_ctx, cfg_.S + (cfg_.W + 4) * kChunkSize));
  const int init_chunks = std::max(16, (std::max(0, init_toks - cfg_.S) + kChunkSize - 1) / kChunkSize);
  allocate_for_chunks(init_chunks, nullptr);

  num_tokens_ = 0;
  num_cold_chunks_ = 0;
  initialized_ = true;
}

void SelectiveKvCache::allocate_for_chunks(int new_max_chunks, cudaStream_t stream) {
  if (new_max_chunks <= cap_chunks_) return;
  AB_CUDA_CHECK(cudaSetDevice(device_id_));

  const std::size_t Hkv = static_cast<std::size_t>(cfg_.n_kv_heads);
  const std::size_t D = static_cast<std::size_t>(cfg_.head_dim);
  const std::size_t n_groups = D / 32;
  const std::size_t new_cold_toks = static_cast<std::size_t>(new_max_chunks) * kChunkSize;

  std::vector<int> new_offs;
  int new_tot_nodes = 0, new_lvls = 0;
  compute_tree_layout(new_max_chunks, new_offs, new_tot_nodes, new_lvls);
  if (new_lvls > kMaxTreeLevels) {
    throw std::runtime_error("SelectiveKvCache: tree height exceeds kMaxTreeLevels");
  }

  std::size_t new_vram = 0, new_host = 0;
  uint32_t* n_kq3 = nullptr;
  __half* n_klo = nullptr;
  __half* n_kst = nullptr;
  uint32_t* n_vq3 = nullptr;
  __half* n_vlo = nullptr;
  __half* n_vst = nullptr;
  alloc_cold(n_kq3, new_cold_toks * Hkv * n_groups * 3, cfg_.cold_on_host, new_vram, new_host);
  alloc_cold(n_klo, static_cast<std::size_t>(new_max_chunks) * Hkv * D, cfg_.cold_on_host, new_vram, new_host);
  alloc_cold(n_kst, static_cast<std::size_t>(new_max_chunks) * Hkv * D, cfg_.cold_on_host, new_vram, new_host);
  alloc_cold(n_vq3, new_cold_toks * Hkv * n_groups * 3, cfg_.cold_on_host, new_vram, new_host);
  alloc_cold(n_vlo, new_cold_toks * Hkv * n_groups, cfg_.cold_on_host, new_vram, new_host);
  alloc_cold(n_vst, new_cold_toks * Hkv * n_groups, cfg_.cold_on_host, new_vram, new_host);

  __half* n_blo = nullptr;
  __half* n_bhi = nullptr;
  float* n_mk = nullptr;
  float* n_mv = nullptr;
  int32_t* n_cnt = nullptr;
  alloc_gpu(n_blo, static_cast<std::size_t>(new_tot_nodes) * Hkv * D, new_vram);
  alloc_gpu(n_bhi, static_cast<std::size_t>(new_tot_nodes) * Hkv * D, new_vram);
  alloc_gpu(n_mk, static_cast<std::size_t>(new_tot_nodes) * Hkv * D, new_vram);
  alloc_gpu(n_mv, static_cast<std::size_t>(new_tot_nodes) * Hkv * D, new_vram);
  alloc_gpu(n_cnt, static_cast<std::size_t>(new_tot_nodes), new_vram);

  const std::size_t new_tot_sigs = static_cast<std::size_t>(new_max_chunks) * sigs_per_chunk_ * Hkv;
  uint8_t* n_sq4 = nullptr;
  __half* n_slo = nullptr;
  __half* n_sst = nullptr;
  alloc_gpu(n_sq4, new_tot_sigs * (D / 2), new_vram);
  alloc_gpu(n_slo, new_tot_sigs, new_vram);
  alloc_gpu(n_sst, new_tot_sigs, new_vram);

  // Preserve existing cold chunks & leaf nodes on elastic growth
  if (num_cold_chunks_ > 0 && cold_k_q3_ != nullptr) {
    const std::size_t used_toks = static_cast<std::size_t>(num_cold_chunks_) * kChunkSize;
    const auto kind = cfg_.cold_on_host ? cudaMemcpyHostToHost : cudaMemcpyDeviceToDevice;
    if (cfg_.cold_on_host) {
      if (stream) AB_CUDA_CHECK(cudaStreamSynchronize(stream));
      std::memcpy(n_kq3, cold_k_q3_, used_toks * Hkv * n_groups * 3 * sizeof(uint32_t));
      std::memcpy(n_klo, cold_k_lo_, static_cast<std::size_t>(num_cold_chunks_) * Hkv * D * sizeof(__half));
      std::memcpy(n_kst, cold_k_step_, static_cast<std::size_t>(num_cold_chunks_) * Hkv * D * sizeof(__half));
      std::memcpy(n_vq3, cold_v_q3_, used_toks * Hkv * n_groups * 3 * sizeof(uint32_t));
      std::memcpy(n_vlo, cold_v_lo_, used_toks * Hkv * n_groups * sizeof(__half));
      std::memcpy(n_vst, cold_v_step_, used_toks * Hkv * n_groups * sizeof(__half));
    } else {
      AB_CUDA_CHECK(cudaMemcpyAsync(n_kq3, cold_k_q3_, used_toks * Hkv * n_groups * 3 * sizeof(uint32_t), kind, stream));
      AB_CUDA_CHECK(cudaMemcpyAsync(n_klo, cold_k_lo_, static_cast<std::size_t>(num_cold_chunks_) * Hkv * D * sizeof(__half), kind, stream));
      AB_CUDA_CHECK(cudaMemcpyAsync(n_kst, cold_k_step_, static_cast<std::size_t>(num_cold_chunks_) * Hkv * D * sizeof(__half), kind, stream));
      AB_CUDA_CHECK(cudaMemcpyAsync(n_vq3, cold_v_q3_, used_toks * Hkv * n_groups * 3 * sizeof(uint32_t), kind, stream));
      AB_CUDA_CHECK(cudaMemcpyAsync(n_vlo, cold_v_lo_, used_toks * Hkv * n_groups * sizeof(__half), kind, stream));
      AB_CUDA_CHECK(cudaMemcpyAsync(n_vst, cold_v_step_, used_toks * Hkv * n_groups * sizeof(__half), kind, stream));
    }

    // Copy level 0 leaves (offset 0) and signatures, then rebuild upper levels cleanly
    const std::size_t used_leaves = static_cast<std::size_t>(num_cold_chunks_);
    AB_CUDA_CHECK(cudaMemcpyAsync(n_blo, d_tree_box_lo_, used_leaves * Hkv * D * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
    AB_CUDA_CHECK(cudaMemcpyAsync(n_bhi, d_tree_box_hi_, used_leaves * Hkv * D * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
    AB_CUDA_CHECK(cudaMemcpyAsync(n_mk, d_tree_mean_k_, used_leaves * Hkv * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    AB_CUDA_CHECK(cudaMemcpyAsync(n_mv, d_tree_mean_v_, used_leaves * Hkv * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    AB_CUDA_CHECK(cudaMemcpyAsync(n_cnt, d_tree_count_, used_leaves * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));

    const std::size_t used_sigs = used_leaves * sigs_per_chunk_ * Hkv;
    AB_CUDA_CHECK(cudaMemcpyAsync(n_sq4, d_sig_q4_, used_sigs * (D / 2), cudaMemcpyDeviceToDevice, stream));
    AB_CUDA_CHECK(cudaMemcpyAsync(n_slo, d_sig_lo_, used_sigs * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
    AB_CUDA_CHECK(cudaMemcpyAsync(n_sst, d_sig_step_, used_sigs * sizeof(__half), cudaMemcpyDeviceToDevice, stream));

    if (stream) AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  // Track old dynamic bytes so vram_bytes_/host_bytes_ stays exact
  if (cap_chunks_ > 0) {
    const std::size_t old_cold_toks = static_cast<std::size_t>(cap_chunks_) * kChunkSize;
    const std::size_t old_cold_b =
        2ULL * old_cold_toks * Hkv * n_groups * 3ULL * sizeof(uint32_t) +
        2ULL * static_cast<std::size_t>(cap_chunks_) * Hkv * D * sizeof(__half) +
        2ULL * old_cold_toks * Hkv * n_groups * sizeof(__half);
    const std::size_t old_tree_b =
        static_cast<std::size_t>(total_tree_nodes_) * (Hkv * D * (2ULL * sizeof(__half) + 2ULL * sizeof(float)) + sizeof(int32_t));
    const std::size_t old_sig_b =
        static_cast<std::size_t>(cap_chunks_) * sigs_per_chunk_ * Hkv * (D / 2ULL + 2ULL * sizeof(__half));
    vram_bytes_ -= (old_tree_b + old_sig_b + (cfg_.cold_on_host ? 0 : old_cold_b));
    if (cfg_.cold_on_host) host_bytes_ -= old_cold_b;
  }

  free_cold(cold_k_q3_, cfg_.cold_on_host);
  free_cold(cold_k_lo_, cfg_.cold_on_host);
  free_cold(cold_k_step_, cfg_.cold_on_host);
  free_cold(cold_v_q3_, cfg_.cold_on_host);
  free_cold(cold_v_lo_, cfg_.cold_on_host);
  free_cold(cold_v_step_, cfg_.cold_on_host);
  free_gpu(d_tree_box_lo_);
  free_gpu(d_tree_box_hi_);
  free_gpu(d_tree_mean_k_);
  free_gpu(d_tree_mean_v_);
  free_gpu(d_tree_count_);
  free_gpu(d_sig_q4_);
  free_gpu(d_sig_lo_);
  free_gpu(d_sig_step_);

  cold_k_q3_ = n_kq3;
  cold_k_lo_ = n_klo;
  cold_k_step_ = n_kst;
  cold_v_q3_ = n_vq3;
  cold_v_lo_ = n_vlo;
  cold_v_step_ = n_vst;
  d_tree_box_lo_ = n_blo;
  d_tree_box_hi_ = n_bhi;
  d_tree_mean_k_ = n_mk;
  d_tree_mean_v_ = n_mv;
  d_tree_count_ = n_cnt;
  d_sig_q4_ = n_sq4;
  d_sig_lo_ = n_slo;
  d_sig_step_ = n_sst;

  cap_chunks_ = new_max_chunks;
  cap_tokens_ = cfg_.S + (cap_chunks_ + cfg_.W) * kChunkSize;
  level_offsets_ = std::move(new_offs);
  total_tree_nodes_ = new_tot_nodes;
  max_levels_ = new_lvls;
  vram_bytes_ += new_vram;
  host_bytes_ += new_host;

  AB_CUDA_CHECK(cudaMemcpyAsync(
      d_level_offsets_, level_offsets_.data(),
      level_offsets_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

  if (num_cold_chunks_ > 0) {
    update_tree_range(0, num_cold_chunks_, stream);
  }
}

void SelectiveKvCache::ensure_capacity(int needed_tokens, cudaStream_t stream) {
  if (!initialized_) throw std::runtime_error("SelectiveKvCache not initialized");
  if (needed_tokens > cfg_.max_ctx) {
    throw std::runtime_error("SelectiveKvCache: needed_tokens exceeds max_ctx");
  }
  const int needed_chunks =
      std::max(1, (std::max(0, needed_tokens - cfg_.S) + kChunkSize - 1) / kChunkSize);
  if (needed_chunks <= cap_chunks_) return;
  int new_cap = cap_chunks_;
  while (new_cap < needed_chunks) new_cap = std::max(16, new_cap * 2);
  const int max_chunks = std::max(1, (std::max(0, cfg_.max_ctx - cfg_.S) + kChunkSize - 1) / kChunkSize);
  new_cap = std::min(new_cap, max_chunks);
  allocate_for_chunks(new_cap, stream);
}

void SelectiveKvCache::release() {
  if (initialized_) {
    cudaSetDevice(device_id_);
  }
  free_gpu(d_sink_k_);
  free_gpu(d_sink_v_);
  free_gpu(d_ring_k_);
  free_gpu(d_ring_v_);
  free_cold(cold_k_q3_, cfg_.cold_on_host);
  free_cold(cold_k_lo_, cfg_.cold_on_host);
  free_cold(cold_k_step_, cfg_.cold_on_host);
  free_cold(cold_v_q3_, cfg_.cold_on_host);
  free_cold(cold_v_lo_, cfg_.cold_on_host);
  free_cold(cold_v_step_, cfg_.cold_on_host);
  free_gpu(d_tree_box_lo_);
  free_gpu(d_tree_box_hi_);
  free_gpu(d_tree_mean_k_);
  free_gpu(d_tree_mean_v_);
  free_gpu(d_tree_count_);
  free_gpu(d_sig_q4_);
  free_gpu(d_sig_lo_);
  free_gpu(d_sig_step_);
  free_gpu(d_rope_inv_freq_);
  free_gpu(d_pi_mask_);
  free_gpu(d_level_offsets_);
  free_gpu(d_sel_blocks_);
  free_gpu(d_sel_count_);
  free_gpu(d_res_nodes_);
  free_gpu(d_res_mask_);
  free_gpu(d_res_count_);
  free_gpu(d_split_m_);
  free_gpu(d_split_l_);
  free_gpu(d_split_o_);
  free_gpu(d_split_zplus_);
  free_gpu(d_last_kl_);

  level_offsets_.clear();
  num_tokens_ = 0;
  num_cold_chunks_ = 0;
  cap_chunks_ = 0;
  cap_tokens_ = 0;
  total_tree_nodes_ = 0;
  max_levels_ = 0;
  vram_bytes_ = 0;
  host_bytes_ = 0;
  initialized_ = false;
}

void SelectiveKvCache::reset(cudaStream_t stream) {
  num_tokens_ = 0;
  num_cold_chunks_ = 0;
  if (initialized_ && d_last_kl_) {
    AB_CUDA_CHECK(cudaMemsetAsync(d_last_kl_, 0, static_cast<std::size_t>(cfg_.n_q_heads) * sizeof(float), stream));
  }
}

void SelectiveKvCache::truncate(int new_len, cudaStream_t stream) {
  if (!initialized_) return;
  if (new_len <= 0) {
    reset(stream);
    return;
  }
  if (new_len >= num_tokens_) return;

  const int old_cold_end = std::min(cfg_.S, num_tokens_) + num_cold_chunks_ * kChunkSize;
  const int new_s = std::min(cfg_.S, new_len);
  const int new_M = std::max(0, ((new_len - new_s + kChunkSize - 1) / kChunkSize) - cfg_.W);
  const int new_cold_end = new_s + new_M * kChunkSize;

  // If new hot window dips into tokens that were sealed and possibly overwritten in the hot ring,
  // restore [new_cold_end, min(new_len, old_cold_end)) from the cold 3-bit store into d_ring.
  const int restore_end = std::min(new_len, old_cold_end);
  if (new_M < num_cold_chunks_ && restore_end > new_cold_end) {
    const int restore_cnt = restore_end - new_cold_end;
    dim3 grid(restore_cnt, cfg_.n_kv_heads);
    restore_ring_from_cold_kernel<<<grid, 32, 0, stream>>>(
        cold_k_q3_, cold_k_lo_, cold_k_step_,
        cold_v_q3_, cold_v_lo_, cold_v_step_,
        d_ring_k_, d_ring_v_,
        new_cold_end, restore_cnt, cfg_.S, hot_ring_cap_,
        cfg_.n_kv_heads, cfg_.head_dim);
  }

  const int old_M = num_cold_chunks_;
  num_tokens_ = new_len;
  num_cold_chunks_ = new_M;

  // Only the rightmost ancestor path of chunk (new_M - 1) changes when shrinking M!
  if (new_M > 0 && new_M < old_M) {
    update_tree_range(new_M - 1, new_M, stream);
  }
}

void SelectiveKvCache::seal_chunks(int m_start, int m_end, cudaStream_t stream) {
  if (m_end <= m_start) return;
  const int count = m_end - m_start;
  dim3 grid(count, cfg_.n_kv_heads);
  seal_chunks_kernel<<<grid, 128, 0, stream>>>(
      d_ring_k_, d_ring_v_,
      cold_k_q3_, cold_k_lo_, cold_k_step_,
      cold_v_q3_, cold_v_lo_, cold_v_step_,
      d_tree_box_lo_, d_tree_box_hi_, d_tree_mean_k_, d_tree_mean_v_, d_tree_count_,
      d_sig_q4_, d_sig_lo_, d_sig_step_,
      d_rope_inv_freq_, d_pi_mask_,
      m_start, cfg_.S, hot_ring_cap_,
      cfg_.n_kv_heads, cfg_.head_dim,
      sigs_per_chunk_, subblock_len_,
      cfg_.rope_theta > 0.0f, cfg_.rho);
}

void SelectiveKvCache::update_tree_range(int m_start, int m_end, cudaStream_t stream) {
  if (num_cold_chunks_ <= 1 || m_end <= m_start) return;
  const int H = ceil_log2_u(num_cold_chunks_);
  int prev_cnt = num_cold_chunks_;
  int p_lo = m_start;
  int p_hi = m_end - 1;
  for (int lvl = 1; lvl <= H; ++lvl) {
    p_lo >>= 1;
    p_hi >>= 1;
    const int p_count = p_hi - p_lo + 1;
    dim3 grid(p_count, cfg_.n_kv_heads);
    update_tree_level_kernel<<<grid, 128, 0, stream>>>(
        d_tree_box_lo_, d_tree_box_hi_, d_tree_mean_k_, d_tree_mean_v_, d_tree_count_,
        level_offsets_[lvl - 1], level_offsets_[lvl],
        prev_cnt, p_lo,
        cfg_.n_kv_heads, cfg_.head_dim);
    prev_cnt = (prev_cnt + 1) >> 1;
  }
}

void SelectiveKvCache::append_only(
    const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    int T, int pos0, cudaStream_t stream) {
  if (!initialized_ || T <= 0) return;
  if (pos0 < num_tokens_) truncate(pos0, stream);
  ensure_capacity(pos0 + T, stream);

  const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
  int done = 0;
  while (done < T) {
    const int slice = std::min(kChunkSize, T - done);
    const int p0 = pos0 + done;
    const int64_t off = static_cast<int64_t>(done) * kv_dim;
    const int64_t tot = static_cast<int64_t>(slice) * kv_dim;
    append_hot_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        d_k + off, d_v + off, d_sink_k_, d_sink_v_, d_ring_k_, d_ring_v_,
        slice, p0, cfg_.S, hot_ring_cap_, kv_dim);

    num_tokens_ = p0 + slice;
    const int s = std::min(cfg_.S, num_tokens_);
    const int target_M = std::max(0, ((num_tokens_ - s + kChunkSize - 1) / kChunkSize) - cfg_.W);
    if (target_M > num_cold_chunks_) {
      const int old_M = num_cold_chunks_;
      seal_chunks(old_M, target_M, stream);
      num_cold_chunks_ = target_M;
      update_tree_range(old_M, target_M, stream);
    }
    done += slice;
  }
}

void SelectiveKvCache::run_single_slice(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k,
    const __nv_bfloat16* d_v, __nv_bfloat16* d_out,
    int T, int pos0, cudaStream_t stream,
    float* d_kl_cert_out, float* d_z_hat_out, float* d_z_plus_out) {
  const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

  // 1) Append hot BF16 K, V
  if (d_k != nullptr && d_v != nullptr) {
    const int64_t tot = static_cast<int64_t>(T) * kv_dim;
    append_hot_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        d_k, d_v, d_sink_k_, d_sink_v_, d_ring_k_, d_ring_v_,
        T, pos0, cfg_.S, hot_ring_cap_, kv_dim);
    num_tokens_ = pos0 + T;
    const int s = std::min(cfg_.S, num_tokens_);
    const int target_M = std::max(0, ((num_tokens_ - s + kChunkSize - 1) / kChunkSize) - cfg_.W);
    if (target_M > num_cold_chunks_) {
      const int old_M = num_cold_chunks_;
      seal_chunks(old_M, target_M, stream);
      num_cold_chunks_ = target_M;
      update_tree_range(old_M, target_M, stream);
    }
  }

  // 2) Top-down dyadic beam search + Q4 sub-block rerank + GQA block selection
  const int M = num_cold_chunks_;
  const bool has_rope = cfg_.rope_theta > 0.0f;
  const int gqa = cfg_.n_q_heads / cfg_.n_kv_heads;
  if (M > 0) {
    const int H = ceil_log2_u(M);
    const int max_cand_blocks = cfg_.J * blocks_per_chunk_;
    const std::size_t smem_bytes =
        static_cast<std::size_t>(gqa) *
        (static_cast<std::size_t>(has_rope ? 2 : 1) * cfg_.head_dim + max_cand_blocks) *
        sizeof(float);
    dim3 rgrid(T, cfg_.n_kv_heads);
    route_dyadic_and_blocks_kernel<<<rgrid, 128, smem_bytes, stream>>>(
        d_q, d_tree_box_lo_, d_tree_box_hi_,
        d_sig_q4_, d_sig_lo_, d_sig_step_,
        d_level_offsets_, d_rope_inv_freq_, d_pi_mask_,
        d_sel_blocks_, d_sel_count_, d_res_nodes_, d_res_mask_, d_res_count_,
        T, pos0, M, H,
        cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.head_dim,
        cfg_.J, cfg_.B, cfg_.r, cfg_.k_s, cfg_.k_g, cfg_.P,
        max_res_nodes_, has_rope, cfg_.rho);
  }

  // 3) Fused Selective Attention (Split-K = 8 for T == 1 high occupancy, single-pass for T > 1)
  const bool want_cert = cfg_.compute_cert || (d_kl_cert_out != nullptr) ||
                         (d_z_hat_out != nullptr) || (d_z_plus_out != nullptr);
  float* cert_dst = d_kl_cert_out ? d_kl_cert_out : (want_cert ? d_last_kl_ : nullptr);
  const int n_splits = (T == 1 && cfg_.n_q_heads < 128) ? kMaxSplitK : 1;

  dim3 agrid(T * n_splits, cfg_.n_q_heads);
  selective_attn_compute_kernel<<<agrid, 32, 0, stream>>>(
      d_q, d_sink_k_, d_sink_v_, d_ring_k_, d_ring_v_,
      cold_k_q3_, cold_k_lo_, cold_k_step_,
      cold_v_q3_, cold_v_lo_, cold_v_step_,
      d_tree_box_lo_, d_tree_box_hi_, d_tree_mean_k_, d_tree_mean_v_, d_tree_count_,
      d_sel_blocks_, d_sel_count_, d_res_nodes_, d_res_mask_, d_res_count_,
      d_rope_inv_freq_,
      d_out, d_split_m_, d_split_l_, d_split_o_, d_split_zplus_,
      cert_dst, d_z_hat_out, d_z_plus_out,
      T, pos0, cfg_.S, M, hot_ring_cap_,
      cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.head_dim,
      cfg_.B, cfg_.P, max_res_nodes_, cfg_.eta,
      cfg_.attn_scale, has_rope, want_cert, n_splits);

  if (n_splits > 1) {
    selective_attn_merge_kernel<<<cfg_.n_q_heads, 32, 0, stream>>>(
        d_split_m_, d_split_l_, d_split_o_, d_split_zplus_,
        d_out, cert_dst, d_z_hat_out, d_z_plus_out,
        cfg_.n_q_heads, cfg_.head_dim, n_splits, want_cert);
  }
}

void SelectiveKvCache::append_and_attend(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k,
    const __nv_bfloat16* d_v, __nv_bfloat16* d_out,
    int T, int pos0, cudaStream_t stream,
    float* d_kl_cert_out, float* d_z_hat_out, float* d_z_plus_out) {
  if (!initialized_ || T <= 0) return;
  if (pos0 < num_tokens_) truncate(pos0, stream);
  ensure_capacity(pos0 + T, stream);

  const int q_dim = cfg_.n_q_heads * cfg_.head_dim;
  const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

  // Slice into <= C=64 chunks (or 1 when W==1) so every query sees a strictly causal cold tree!
  const int slice_cap = (cfg_.W >= 2) ? kChunkSize : 1;
  int done = 0;
  while (done < T) {
    const int slice = std::min(slice_cap, T - done);
    const bool is_last = (done + slice == T);
    run_single_slice(
        d_q + static_cast<int64_t>(done) * q_dim,
        d_k + static_cast<int64_t>(done) * kv_dim,
        d_v + static_cast<int64_t>(done) * kv_dim,
        d_out + static_cast<int64_t>(done) * q_dim,
        slice, pos0 + done, stream,
        is_last ? d_kl_cert_out : nullptr,
        is_last ? d_z_hat_out : nullptr,
        is_last ? d_z_plus_out : nullptr);
    done += slice;
  }
}

void SelectiveKvCache::attend_single(
    const __nv_bfloat16* d_q, __nv_bfloat16* d_out,
    int q_pos, cudaStream_t stream,
    float* d_kl_cert_out, float* d_z_hat_out, float* d_z_plus_out) {
  if (!initialized_) return;
  run_single_slice(d_q, nullptr, nullptr, d_out, 1, q_pos, stream,
                   d_kl_cert_out, d_z_hat_out, d_z_plus_out);
}

SelectiveAttnStats SelectiveKvCache::stats() const noexcept {
  SelectiveAttnStats st;
  st.num_tokens = num_tokens_;
  st.num_cold_chunks = num_cold_chunks_;
  st.capacity_tokens = cap_tokens_;
  st.vram_bytes = vram_bytes_;
  st.host_bytes = host_bytes_;
  return st;
}

std::vector<float> SelectiveKvCache::read_last_kl_certs(cudaStream_t stream) const {
  std::vector<float> out(static_cast<std::size_t>(cfg_.n_q_heads), 0.0f);
  if (!initialized_ || !d_last_kl_) return out;
  AB_CUDA_CHECK(cudaMemcpyAsync(
      out.data(), d_last_kl_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void SelectiveKvCache::debug_export_quantized_kv(
    std::vector<float>& k_out, std::vector<float>& v_out, cudaStream_t stream) const {
  const std::size_t total = static_cast<std::size_t>(num_tokens_) * cfg_.n_kv_heads * cfg_.head_dim;
  k_out.assign(total, 0.0f);
  v_out.assign(total, 0.0f);
  if (!initialized_ || num_tokens_ == 0) return;

  float* d_ko = nullptr;
  float* d_vo = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_ko, total * sizeof(float)));
  AB_CUDA_CHECK(cudaMalloc(&d_vo, total * sizeof(float)));
  dim3 grid(num_tokens_, cfg_.n_kv_heads);
  debug_export_kv_kernel<<<grid, 32, 0, stream>>>(
      d_sink_k_, d_sink_v_, d_ring_k_, d_ring_v_,
      cold_k_q3_, cold_k_lo_, cold_k_step_,
      cold_v_q3_, cold_v_lo_, cold_v_step_,
      d_rope_inv_freq_, d_ko, d_vo,
      num_tokens_, cfg_.S, num_cold_chunks_, hot_ring_cap_,
      cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_theta > 0.0f);
  AB_CUDA_CHECK(cudaMemcpyAsync(k_out.data(), d_ko, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaMemcpyAsync(v_out.data(), d_vo, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaFree(d_ko);
  cudaFree(d_vo);
}

}  // namespace autobrane::kernels
