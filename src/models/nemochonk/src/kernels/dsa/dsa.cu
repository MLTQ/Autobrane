#include "kernels/dsa/dsa.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels/common/dense.cuh"

namespace lechaton::kernels {

namespace {

__device__ __forceinline__ std::uint32_t ord_u32(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ std::uint32_t warp_inc_scan(std::uint32_t v, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(
    const std::uint32_t* s_hist, std::uint32_t* s_grp, int tid, std::uint32_t rem_in,
    std::uint32_t& bin_out, std::uint32_t& rem_out, std::uint32_t& cnt_out) {
  constexpr int BPT = N_BINS / 256;
  const int b_hi = (N_BINS - 1) - tid * BPT;
  std::uint32_t gsum = 0;
#pragma unroll
  for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
  s_grp[tid] = gsum;
  __syncthreads();
  if (tid == 0) {
    std::uint32_t rem = rem_in;
    std::uint32_t chosen = 0;
    for (int g = 0; g < 256; ++g) {
      const std::uint32_t gs = s_grp[g];
      if (gs >= rem) {
        const int bh = (N_BINS - 1) - g * BPT;
        for (int k = 0; k < BPT; ++k) {
          const std::uint32_t c = s_hist[bh - k];
          if (c >= rem) { chosen = static_cast<std::uint32_t>(bh - k); break; }
          rem -= c;
        }
        break;
      }
      rem -= gs;
    }
    bin_out = chosen;
    rem_out = rem;
    cnt_out = s_hist[chosen];
  }
  __syncthreads();
}

// Exact 528-byte FP8 KV writer matching `sparse_mqa_fp8_cache.py` (supports strided fused QKV!)
__global__ void dsa_kv_write_fp8_f32_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    std::uint8_t* __restrict__ kv_cache,
    int start_pos, int row_stride, float amax_floor) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int pos = start_pos + tok;

  std::uint8_t* row = kv_cache + static_cast<std::size_t>(pos) * kDsaFp8KvRowBytes;
  float* scales = reinterpret_cast<float*>(row + 512);

  __shared__ float sm_max[4];
  __shared__ float sm_inv_sc;
  const float* srcs[2] = {
      k + static_cast<std::size_t>(tok) * static_cast<std::size_t>(row_stride),
      v + static_cast<std::size_t>(tok) * static_cast<std::size_t>(row_stride)};

  for (int part = 0; part < 2; ++part) {
    for (int grp = 0; grp < 2; ++grp) {
      const float val = srcs[part][grp * 128 + tid];
      float am = fabsf(val);
      for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off));
      if ((tid & 31) == 0) sm_max[tid >> 5] = am;
      __syncthreads();
      if (tid == 0) {
        float gmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float sc = ceil_pow2_fp8_scale(gmax, amax_floor);
        scales[part * 2 + grp] = sc;
        sm_inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      }
      __syncthreads();
      row[part * 256 + grp * 128 + tid] = f32_to_fp8_e4m3(val * sm_inv_sc);
      __syncthreads();
    }
  }
}

__global__ void dsa_kv_write_bf16_f32_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ kv_cache,
    int start_pos, int row_stride) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __nv_bfloat16* row = kv_cache + static_cast<std::size_t>(start_pos + tok) * 512;
  const std::size_t off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(row_stride) + tid;
  row[tid] = __float2bfloat16(k[off]);
  row[256 + tid] = __float2bfloat16(v[off]);
}

__global__ void dsa_indexer_k_write_fp8_f32_kernel(
    const float* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    std::uint8_t* __restrict__ idx_cache,
    int start_pos, int D, int row_stride, float eps, float amax_floor) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid >= D) return;

  const float x = k_raw[static_cast<std::size_t>(tok) * static_cast<std::size_t>(row_stride) + tid];
  __shared__ float sm[4];
  __shared__ float sm_mean;
  __shared__ float sm_rstd;
  __shared__ float sm_inv_sc;

  float s = x;
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (tid == 0) sm_mean = (sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(D);
  __syncthreads();
  const float mean = sm_mean;

  const float diff = x - mean;
  float v = diff * diff;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  if (tid == 0) sm_rstd = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(D) + eps);
  __syncthreads();
  const float rstd = sm_rstd;

  const float normed = __bfloat162float(
      __float2bfloat16(diff * rstd * __bfloat162float(k_norm_w[tid]) + __bfloat162float(k_norm_b[tid])));

  float am = fabsf(normed);
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off));
  if ((tid & 31) == 0) sm[tid >> 5] = am;
  __syncthreads();

  std::uint8_t* row = idx_cache + static_cast<std::size_t>(start_pos + tok) * kDsaFp8IdxRowBytes;
  if (tid == 0) {
    const float gmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float sc = ceil_pow2_fp8_scale(gmax, amax_floor);
    *reinterpret_cast<float*>(row + 128) = sc;
    sm_inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  }
  __syncthreads();
  row[tid] = f32_to_fp8_e4m3(normed * sm_inv_sc);
}

__global__ void dsa_indexer_score_fp8_f32_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ weights_proj,
    const std::uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ scores_out,
    int causal_len, int n_idx_heads, int idx_head_dim, float weights_scale) {
  extern __shared__ float sm_q[];
  const int tid = static_cast<int>(threadIdx.x);
  const int total_q = n_idx_heads * idx_head_dim;
  for (int i = tid; i < total_q; i += blockDim.x) sm_q[i] = q_idx[i];
  float* sm_w = sm_q + total_q;
  if (tid < n_idx_heads) sm_w[tid] = weights_proj[tid] * weights_scale;
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pos = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
  if (pos >= causal_len) return;

  const std::uint8_t* row = idx_k_cache + static_cast<std::size_t>(pos) * kDsaFp8IdxRowBytes;
  const float k_scale = *reinterpret_cast<const float*>(row + 128);

  float kv[4];
  const int base_c = lane * 4;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    kv[c] = (base_c + c < idx_head_dim) ? (fp8_e4m3_to_f32(row[base_c + c]) * k_scale) : 0.0f;
  }

  float total_score = 0.0f;
  for (int h = 0; h < n_idx_heads; ++h) {
    const float* qh = sm_q + h * idx_head_dim + base_c;
    float dot = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (base_c + c < idx_head_dim) dot = fmaf(qh[c], kv[c], dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) total_score = fmaf(sm_w[h], fmaxf(0.0f, dot), total_score);
  }
  if (lane == 0) scores_out[pos] = total_score;
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mqa_mma_bf16(float* x, const std::uint32_t* a, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)x; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float x, float y) {
  return static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x))) |
         (static_cast<std::uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(y))) << 16);
}
#endif

// 64x64 4-warp BF16 mma.sync DSA Indexer Scorer reading directly from 132-byte FP8 indexer K cache!
// Including "cutlass" in the kernel name triggers ptxas's aggressive MMA scheduler (+18.2% on sm_89).
__global__ void __launch_bounds__(128, 2) dsa_indexer_scores_tc_fp8_cutlass_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const std::uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int w_row_stride, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int KSTR = 136;
  const int j0 = static_cast<int>(blockIdx.x) * 64;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int tc = min(64, T - t0);
  if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
  const int jc = min(64, (pos_start + t0 + tc) - j0);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int c = lane & 3;

  __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
  __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
  __shared__ float sW[64][8];

  if (tid < 64) {
    for (int h = 0; h < idx_heads; ++h) {
      sW[tid][h] = (tid < tc)
                       ? (w_idx[static_cast<std::size_t>(t0 + tid) * static_cast<std::size_t>(w_row_stride) + h] * w_scale)
                       : 0.0f;
    }
  }

  // Stage K[j0..j0+63, 0..127] from 132-byte FP8 rows -> BF16 SMEM ONCE across all idx_heads!
  // 64 rows x 128 cols = 8192 elems = 4096 pairs = 32 pairs/thread.
  for (int it = 0; it < 32; ++it) {
    const int p = tid + it * 128;
    const int jr = p >> 6;          // 0..63
    const int col2 = (p & 63) << 1; // 0, 2, ..., 126
    if (jr < jc) {
      const std::uint8_t* row = idx_k_cache + static_cast<std::size_t>(j0 + jr) * kDsaFp8IdxRowBytes;
      const float sc = *reinterpret_cast<const float*>(row + 128);
      const std::uint16_t raw2 = *reinterpret_cast<const std::uint16_t*>(row + col2);
      const float2 f2 = fp8x2_e4m3_to_f32x2(raw2);
      *reinterpret_cast<std::uint32_t*>(&sK[jr][col2]) = pack_bf16x2(f2.x * sc, f2.y * sc);
    } else {
      *reinterpret_cast<std::uint32_t*>(&sK[jr][col2]) = 0u;
    }
  }

  float tot[8][4] = {};
  const int m0 = wid * 16;

  for (int h = 0; h < idx_heads; ++h) {
    for (int it = 0; it < 32; ++it) {
      const int p = tid + it * 128;
      const int qr = p >> 6;
      const int col2 = (p & 63) << 1;
      if (qr < tc) {
        const float2 q2 = *reinterpret_cast<const float2*>(
            q_idx + (static_cast<std::size_t>(t0 + qr) * idx_heads + h) * 128 + col2);
        *reinterpret_cast<std::uint32_t*>(&sQ[qr][col2]) = pack_bf16x2(q2.x, q2.y);
      } else {
        *reinterpret_cast<std::uint32_t*>(&sQ[qr][col2]) = 0u;
      }
    }
    __syncthreads();

    float dot[8][4] = {};
#pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 16) {
      std::uint32_t a[4];
      a[0] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
      a[1] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
      a[2] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
      a[3] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
        mqa_mma_bf16(dot[n], a, b0, b1);
      }
    }
    const float w0 = sW[m0 + r + 0][h];
    const float w1 = sW[m0 + r + 8][h];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
      tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
      tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
      tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
    }
    if (h + 1 < idx_heads) __syncthreads();
  }

  const int qr0 = m0 + r;
  const int qr1 = qr0 + 8;
  const int lim0 = pos_start + t0 + qr0;
  const int lim1 = pos_start + t0 + qr1;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int col0 = j0 + n * 8 + 2 * c;
    const int col1 = col0 + 1;
    if (qr0 < tc) {
      if (col0 <= lim0) scores[static_cast<std::size_t>(t0 + qr0) * score_stride + col0] = tot[n][0];
      if (col1 <= lim0) scores[static_cast<std::size_t>(t0 + qr0) * score_stride + col1] = tot[n][1];
    }
    if (qr1 < tc) {
      if (col0 <= lim1) scores[static_cast<std::size_t>(t0 + qr1) * score_stride + col0] = tot[n][2];
      if (col1 <= lim1) scores[static_cast<std::size_t>(t0 + qr1) * score_stride + col1] = tot[n][3];
    }
  }
#else
  (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
  (void)pos_start; (void)T; (void)score_stride; (void)w_row_stride; (void)idx_heads; (void)w_scale;
#endif
}

// Deterministic 11+11+10-bit radix Top-K (exact ascending index order, lowest-index tie-breaking,
// 4 CTAs/SM, works up to 1M tokens; adapted from Strata ncx_dsa_prefill.cuh, MIT).
__global__ void __launch_bounds__(256, 4) dsa_select_topk_det_fast_kernel(
    const float* __restrict__ scores, int stride, int* __restrict__ topk_out,
    int pos_start, int topk, bool single_len_mode, int fixed_len) {
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int kv_len = single_len_mode ? fixed_len : (pos_start + t + 1);
  int* dst = topk_out + static_cast<std::size_t>(t) * topk;

  if (kv_len <= topk) {
    for (int i = tid; i < topk; i += 256) dst[i] = (i < kv_len) ? i : -1;
    return;
  }

  const float* s_row = scores + static_cast<std::size_t>(t) * stride;
  __shared__ std::uint32_t s_hist[2048];
  __shared__ std::uint32_t s_grp[256];
  __shared__ std::uint32_t s_cand[1024];
  __shared__ std::uint32_t s_wgt[8], s_weq[8];
  __shared__ std::uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

  // Pass 1: 11 bits [31:21]
  for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
  __syncthreads();

  const int n4 = kv_len >> 2;
  const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(s_row) & 15u) == 0u);
  if (aligned4) {
    const float4* r4 = reinterpret_cast<const float4*>(s_row);
    for (int j4 = tid; j4 < n4; j4 += 256) {
      const float4 v = __ldg(r4 + j4);
      atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
      atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
      atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
      atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
    }
    for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
      atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
    }
  } else {
    for (int j = tid; j < kv_len; j += 256) {
      atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
    }
  }
  __syncthreads();

  find_bin_desc<2048>(s_hist, s_grp, tid, static_cast<std::uint32_t>(topk), s_bin, s_rem, s_cnt);
  const std::uint32_t b1 = s_bin;
  const std::uint32_t b1_cnt = s_cnt;
  const std::uint32_t rem1 = s_rem;
  std::uint32_t thresh = b1 << 21;
  std::uint32_t need_ties = rem1;

  if (b1_cnt > 1u) {
    // Pass 2: 11 bits [20:10] + SMEM candidate cache + min==max tie short-circuit
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    if (tid == 0) { s_ccnt = 0u; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
    __syncthreads();

    const bool cache_cand = (b1_cnt <= 1024u);
    std::uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
    auto proc_p2 = [&](float fv) {
      const std::uint32_t k = ord_u32(fv);
      if ((k >> 21) == b1) {
        atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        if (k < lmin) lmin = k;
        if (k > lmax) lmax = k;
        if (cache_cand) {
          const std::uint32_t ci = atomicAdd(&s_ccnt, 1u);
          if (ci < 1024u) s_cand[ci] = k;
        }
      }
    };
    if (aligned4) {
      const float4* r4 = reinterpret_cast<const float4*>(s_row);
      for (int j4 = tid; j4 < n4; j4 += 256) {
        const float4 v = __ldg(r4 + j4);
        proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
      }
      for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
    } else {
      for (int j = tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
    }
    if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
    if (lmax != 0u) atomicMax(&s_bmax, lmax);
    __syncthreads();

    if (s_bmin == s_bmax) {
      thresh = s_bmin;
      need_ties = rem1;
    } else {
      find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
      const std::uint32_t b2 = s_bin;
      const std::uint32_t b2_cnt = s_cnt;
      const std::uint32_t rem2 = s_rem;
      const std::uint32_t pref2 = (b1 << 21) | (b2 << 10);
      thresh = pref2;
      need_ties = rem2;

      if (b2_cnt > 1u) {
        // Pass 3: low 10 bits [9:0]
        for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
        __syncthreads();

        if (cache_cand) {
          const std::uint32_t nc = min(s_ccnt, 1024u);
          for (std::uint32_t ci = static_cast<std::uint32_t>(tid); ci < nc; ci += 256u) {
            const std::uint32_t k = s_cand[ci];
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
          }
        } else {
          auto proc_p3 = [&](float fv) {
            const std::uint32_t k = ord_u32(fv);
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
          };
          if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
              const float4 v = __ldg(r4 + j4);
              proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
          } else {
            for (int j = tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
          }
        }
        __syncthreads();

        find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
        thresh = pref2 | s_bin;
        need_ties = s_rem;
      } else {
        if (tid == 0) s_pref = pref2;
        __syncthreads();
        if (cache_cand) {
          const std::uint32_t nc = min(s_ccnt, 1024u);
          for (std::uint32_t ci = static_cast<std::uint32_t>(tid); ci < nc; ci += 256u) {
            const std::uint32_t k = s_cand[ci];
            if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
          }
        } else {
          for (int j = tid; j < kv_len; j += 256) {
            const std::uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
          }
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
      }
    }
  } else {
    if (tid == 0) s_pref = thresh;
    __syncthreads();
    for (int j = tid; j < kv_len; j += 256) {
      const std::uint32_t k = ord_u32(__ldg(s_row + j));
      if ((k >> 21) == b1) s_pref = k;
    }
    __syncthreads();
    thresh = s_pref;
    need_ties = 1u;
  }

  // Deterministic ascending emit (1024 elements/chunk)
  if (tid == 0) { s_out = 0u; s_ties = 0u; }
  __syncthreads();

  for (int base = 0; base < kv_len; base += 1024) {
    const std::uint32_t cur_ties = s_ties;
    const std::uint32_t cur_out = s_out;
    if (cur_out >= static_cast<std::uint32_t>(topk)) break;
    const int j0 = base + tid * 4;
    std::uint32_t gt_m = 0u, eq_m = 0u;
    if (aligned4 && j0 + 3 < kv_len) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
      const std::uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
      gt_m = static_cast<std::uint32_t>(k0 > thresh) | (static_cast<std::uint32_t>(k1 > thresh) << 1) |
             (static_cast<std::uint32_t>(k2 > thresh) << 2) | (static_cast<std::uint32_t>(k3 > thresh) << 3);
      eq_m = static_cast<std::uint32_t>(k0 == thresh) | (static_cast<std::uint32_t>(k1 == thresh) << 1) |
             (static_cast<std::uint32_t>(k2 == thresh) << 2) | (static_cast<std::uint32_t>(k3 == thresh) << 3);
    } else {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (j0 + m < kv_len) {
          const std::uint32_t k = ord_u32(__ldg(s_row + j0 + m));
          if (k > thresh) gt_m |= (1u << m);
          else if (k == thresh) eq_m |= (1u << m);
        }
      }
    }
    const std::uint32_t n_eq = static_cast<std::uint32_t>(__popc(eq_m));
    const std::uint32_t eq_inc = warp_inc_scan(n_eq, lane);
    if (lane == 31) s_weq[warp] = eq_inc;
    __syncthreads();

    std::uint32_t eq_before = cur_ties + (eq_inc - n_eq);
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

    std::uint32_t sel_m = gt_m;
    std::uint32_t e_cur = eq_before;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (eq_m & (1u << m)) {
        if (e_cur < need_ties) sel_m |= (1u << m);
        ++e_cur;
      }
    }
    const std::uint32_t n_sel = static_cast<std::uint32_t>(__popc(sel_m));
    const std::uint32_t sel_inc = warp_inc_scan(n_sel, lane);
    if (lane == 31) s_wgt[warp] = sel_inc;
    __syncthreads();

    std::uint32_t out_pos = cur_out + (sel_inc - n_sel);
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (sel_m & (1u << m)) {
        if (static_cast<int>(out_pos) < topk) dst[out_pos] = j0 + m;
        ++out_pos;
      }
    }
    if (tid == 0) {
      std::uint32_t teq = 0u, tsel = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
      s_ties = cur_ties + teq;
      s_out = cur_out + tsel;
    }
    __syncthreads();
  }
}

template <bool FP8_KV>
__global__ void dsa_sparse_mqa_attn_f32_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_cache,
    const int* __restrict__ topk_indices,
    float* __restrict__ out,
    int head_dim, int k_count, float scale) {
  constexpr int kWarps = 8;
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* qh = q + static_cast<std::size_t>(h) * head_dim;
  float q_reg[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) q_reg[i] = qh[lane * 8 + i] * scale;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float m_max = -FLT_MAX;
  float l_sum = 0.0f;

  for (int j = warp; j < k_count; j += kWarps) {
    const int pos = (topk_indices != nullptr) ? topk_indices[j] : j;
    if (pos < 0) continue;

    float k_reg[8], v_reg[8];
    if constexpr (FP8_KV) {
      const std::uint8_t* row =
          static_cast<const std::uint8_t*>(kv_cache) + static_cast<std::size_t>(pos) * kDsaFp8KvRowBytes;
      const float* scales = reinterpret_cast<const float*>(row + 512);
      const int grp = (lane * 8) >> 7;
      const float ks = scales[grp];
      const float vs = scales[2 + grp];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane * 8 + i;
        k_reg[i] = fp8_e4m3_to_f32(row[c]) * ks;
        v_reg[i] = fp8_e4m3_to_f32(row[256 + c]) * vs;
      }
    } else {
      const __nv_bfloat16* row =
          static_cast<const __nv_bfloat16*>(kv_cache) + static_cast<std::size_t>(pos) * 512;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane * 8 + i;
        k_reg[i] = __bfloat162float(row[c]);
        v_reg[i] = __bfloat162float(row[256 + c]);
      }
    }

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    const float new_m = fmaxf(m_max, dot);
    const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_m);
    const float p = expf(dot - new_m);
    l_sum = l_sum * alpha + p;
    m_max = new_m;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + p * v_reg[i];
  }

  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_o[kWarps][256];
  if (lane == 0) { sm_m[warp] = m_max; sm_l[warp] = l_sum; }
#pragma unroll
  for (int i = 0; i < 8; ++i) sm_o[warp][lane * 8 + i] = acc[i];
  __syncthreads();

  float global_m = -FLT_MAX;
  for (int w = 0; w < kWarps; ++w) global_m = fmaxf(global_m, sm_m[w]);

  float global_l = 0.0f, global_o = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    if (sm_l[w] > 0.0f) {
      const float scale_w = expf(sm_m[w] - global_m);
      global_l += sm_l[w] * scale_w;
      global_o = fmaf(sm_o[w][tid], scale_w, global_o);
    }
  }
  out[static_cast<std::size_t>(h) * head_dim + tid] =
      (global_l > 0.0f) ? (global_o / global_l) : 0.0f;
}

// Whole-Row 4-Warp D-Split BF16 Tensor Core MQA Prefill (sm_80+, 16 Q heads, D=256, FP8 or BF16 KV!)
// Adapted cleanly from Strata ncx_dsa_prefill.cuh (MIT) to read FP8 528B or BF16 512B KV directly.
template <bool Sparse, bool FP8_KV>
__global__ void __launch_bounds__(128, 4) dsa_mqa_prefill_tc_w4_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_cache,
    const int* __restrict__ sparse_idx,
    float* __restrict__ o,
    int pos_start, int T, int topk, int q_row_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int STRIDE = 264;
  __shared__ __align__(16) __nv_bfloat16 sm_k[16][STRIDE];
  __shared__ __align__(16) __nv_bfloat16 sm_v[16][STRIDE];
  __shared__ float sm_qk[4][16][16];

  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int c = lane & 3;
  const int d_base = wid * 64;
  const float* q_tok = q + static_cast<std::size_t>(tok) * static_cast<std::size_t>(q_row_stride);
  const int kv_len = Sparse ? topk : (pos_start + tok + 1);
  const int* sp_row = Sparse ? (sparse_idx + static_cast<std::size_t>(tok) * topk) : nullptr;

  std::uint32_t qreg[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int d0 = d_base + ks * 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* qp = q_tok + static_cast<std::size_t>(r + (j & 1) * 8) * 256 + d0 + 2 * c + (j >> 1) * 8;
      qreg[ks][j] = pack_bf16x2(qp[0], qp[1]);
    }
  }

  auto stage_kv_tile = [&](int offset) {
    // 16 rows x 256 cols = 4096 elems = 2048 pairs = 16 pairs/thread for K and 16 pairs/thread for V
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * 128;
      const int row = idx >> 7;          // 0..15
      const int col2 = (idx & 127) << 1; // 0, 2, ..., 254
      const int i = offset + row;
      const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
      if (p >= 0) {
        if constexpr (FP8_KV) {
          const std::uint8_t* kvr =
              static_cast<const std::uint8_t*>(kv_cache) + static_cast<std::size_t>(p) * kDsaFp8KvRowBytes;
          const float* sc = reinterpret_cast<const float*>(kvr + 512);
          const int grp = col2 >> 7;
          const float ks = sc[grp], vs = sc[2 + grp];
          const float2 kf = fp8x2_e4m3_to_f32x2(*reinterpret_cast<const std::uint16_t*>(kvr + col2));
          const float2 vf = fp8x2_e4m3_to_f32x2(*reinterpret_cast<const std::uint16_t*>(kvr + 256 + col2));
          *reinterpret_cast<std::uint32_t*>(&sm_k[row][col2]) = pack_bf16x2(kf.x * ks, kf.y * ks);
          *reinterpret_cast<std::uint32_t*>(&sm_v[row][col2]) = pack_bf16x2(vf.x * vs, vf.y * vs);
        } else {
          const __nv_bfloat16* kvr =
              static_cast<const __nv_bfloat16*>(kv_cache) + static_cast<std::size_t>(p) * 512;
          *reinterpret_cast<std::uint32_t*>(&sm_k[row][col2]) =
              *reinterpret_cast<const std::uint32_t*>(kvr + col2);
          *reinterpret_cast<std::uint32_t*>(&sm_v[row][col2]) =
              *reinterpret_cast<const std::uint32_t*>(kvr + 256 + col2);
        }
      } else {
        *reinterpret_cast<std::uint32_t*>(&sm_k[row][col2]) = 0u;
        *reinterpret_cast<std::uint32_t*>(&sm_v[row][col2]) = 0u;
      }
    }
  };

  float acc[8][4] = {};
  float m[2] = {-FLT_MAX, -FLT_MAX};
  float s[2] = {0.0f, 0.0f};

  for (int tile = 0; tile < kv_len; tile += 16) {
    stage_kv_tile(tile);
    __syncthreads();

    float zp[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = d_base + ks * 16;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const std::uint32_t* kp = reinterpret_cast<const std::uint32_t*>(&sm_k[r + j * 8][d0 + 2 * c]);
        mqa_mma_bf16(zp[j], qreg[ks], kp[0], kp[4]);
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
      sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
      sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
      sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
    }
    __syncthreads();

    std::uint32_t hi[4], lo[4];
    float scale[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int qh = r + u * 8;
      float zv[4];
      float mx = m[u];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = (j >> 1) * 8 + 2 * c + (j & 1);
        const int p = tile + col;
        const bool ok = Sparse ? (p < topk && sp_row[p] >= 0) : (p < kv_len);
        float val = sm_qk[0][qh][col] + sm_qk[1][qh][col] + sm_qk[2][qh][col] + sm_qk[3][qh][col];
        val = ok ? (val * 0.0625f) : -FLT_MAX;
        zv[j] = val;
        mx = fmaxf(mx, val);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
      scale[u] = (m[u] <= -3.0e38f) ? 0.0f : __expf(m[u] - mx);
      m[u] = mx;
      float den = 0.0f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float x = (zv[j * 2] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2] - mx);
        const float y = (zv[j * 2 + 1] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2 + 1] - mx);
        den += x + y;
        hi[j * 2 + u] = pack_bf16x2(x, y);
        lo[j * 2 + u] = pack_bf16x2(
            x - __bfloat162float(__float2bfloat16_rn(x)),
            y - __bfloat162float(__float2bfloat16_rn(y)));
      }
      den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
      den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
      s[u] = fmaf(s[u], scale[u], den);
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      std::uint32_t v0, v1;
      const std::uint32_t addr = static_cast<std::uint32_t>(
          __cvta_generic_to_shared(&sm_v[lane & 15][d_base + j * 8]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                   : "=r"(v0), "=r"(v1) : "r"(addr));
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
      mqa_mma_bf16(acc[j], hi, v0, v1);
      mqa_mma_bf16(acc[j], lo, v0, v1);
    }
    __syncthreads();
  }

  float* o_tok = o + static_cast<std::size_t>(tok) * (16ULL * 256ULL);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int head = r + (i >> 1) * 8;
      const std::size_t d = static_cast<std::size_t>(head) * 256 + d_base + j * 8 + c * 2 + (i & 1);
      o_tok[d] = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
    }
  }
#else
  (void)q; (void)kv_cache; (void)sparse_idx; (void)o;
  (void)pos_start; (void)T; (void)topk; (void)q_row_stride;
#endif
}

__global__ void dsa_split_qkv_batch_f32_kernel(
    const float* __restrict__ qkv_fused, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, int T, int q_sz, int kv_sz) {
  const int row_sz = q_sz + 2 * kv_sz;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (idx >= T * row_sz) return;
  const int t = idx / row_sz;
  const int c = idx - t * row_sz;
  const float val = qkv_fused[idx];
  if (c < q_sz) q_out[static_cast<std::size_t>(t) * q_sz + c] = val;
  else if (c < q_sz + kv_sz) k_out[static_cast<std::size_t>(t) * kv_sz + (c - q_sz)] = val;
  else v_out[static_cast<std::size_t>(t) * kv_sz + (c - q_sz - kv_sz)] = val;
}

__global__ void dsa_split_idx_kw_batch_f32_kernel(
    const float* __restrict__ kw_fused, float* __restrict__ k_out, float* __restrict__ w_out,
    int T, int idx_hd, int idx_h) {
  const int row_sz = idx_hd + idx_h;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (idx >= T * row_sz) return;
  const int t = idx / row_sz;
  const int c = idx - t * row_sz;
  const float val = kw_fused[idx];
  if (c < idx_hd) k_out[static_cast<std::size_t>(t) * idx_hd + c] = val;
  else w_out[static_cast<std::size_t>(t) * idx_h + (c - idx_hd)] = val;
}

int current_sm_major() {
  static int s_maj[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  dev &= 15;
  if (s_maj[dev] == 0) {
    int m = 0;
    cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev);
    s_maj[dev] = m;
  }
  return s_maj[dev];
}

}  // namespace

void launch_dsa_split_qkv_batch_f32(
    const float* qkv_fused, float* q_out, float* k_out, float* v_out,
    int T, int q_sz, int kv_sz, cudaStream_t stream) {
  const int total = T * (q_sz + 2 * kv_sz);
  dsa_split_qkv_batch_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      qkv_fused, q_out, k_out, v_out, T, q_sz, kv_sz);
}

void launch_dsa_split_idx_kw_batch_f32(
    const float* kw_fused, float* k_out, float* w_out,
    int T, int idx_hd, int idx_h, cudaStream_t stream) {
  const int total = T * (idx_hd + idx_h);
  dsa_split_idx_kw_batch_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      kw_fused, k_out, w_out, T, idx_hd, idx_h);
}

void launch_dsa_kv_write_fp8_f32(
    const float* k, const float* v, std::uint8_t* kv_cache_fp8,
    int start_pos, int T, float scale_floor, cudaStream_t stream, int row_stride) {
  const int stride = (row_stride > 0) ? row_stride : 256;
  dsa_kv_write_fp8_f32_kernel<<<T, 128, 0, stream>>>(
      k, v, kv_cache_fp8, start_pos, stride, 448.0f * scale_floor);
}

void launch_dsa_kv_write_bf16_f32(
    const float* k, const float* v, __nv_bfloat16* kv_cache_bf16,
    int start_pos, int T, cudaStream_t stream, int row_stride) {
  const int stride = (row_stride > 0) ? row_stride : 256;
  dsa_kv_write_bf16_f32_kernel<<<T, 256, 0, stream>>>(k, v, kv_cache_bf16, start_pos, stride);
}

void launch_dsa_indexer_k_write_fp8_f32(
    const float* k_raw, const __nv_bfloat16* k_norm_w, const __nv_bfloat16* k_norm_b,
    std::uint8_t* idx_k_cache_fp8, int start_pos, int T, int idx_head_dim,
    float norm_eps, float amax_floor, cudaStream_t stream, int row_stride) {
  const int stride = (row_stride > 0) ? row_stride : idx_head_dim;
  dsa_indexer_k_write_fp8_f32_kernel<<<T, 128, 0, stream>>>(
      k_raw, k_norm_w, k_norm_b, idx_k_cache_fp8, start_pos, idx_head_dim, stride, norm_eps, amax_floor);
}

void launch_dsa_indexer_score_fp8_f32(
    const float* q_idx, const float* weights_proj, const std::uint8_t* idx_k_cache_fp8,
    float* scores_out, int causal_len, int n_idx_heads, int idx_head_dim, cudaStream_t stream) {
  constexpr int kWarps = 4;
  const int blocks = (causal_len + kWarps - 1) / kWarps;
  const std::size_t smem =
      static_cast<std::size_t>(n_idx_heads * idx_head_dim + n_idx_heads) * sizeof(float);
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_head_dim) * static_cast<float>(n_idx_heads));
  dsa_indexer_score_fp8_f32_kernel<<<blocks, kWarps * 32, smem, stream>>>(
      q_idx, weights_proj, idx_k_cache_fp8, scores_out, causal_len, n_idx_heads, idx_head_dim, w_scale);
}

void launch_dsa_indexer_score_fp8_batch_f32(
    const float* q_idx, const float* weights_proj, const std::uint8_t* idx_k_cache_fp8,
    float* scores_out, int pos_start, int T, int score_stride,
    int n_idx_heads, int idx_head_dim, cudaStream_t stream, int w_row_stride) {
  if (T <= 0) return;
  const int wstride = (w_row_stride > 0) ? w_row_stride : n_idx_heads;
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_head_dim) * static_cast<float>(n_idx_heads));
  if (current_sm_major() >= 8 && T >= 8 && idx_head_dim == 128 && n_idx_heads <= 8) {
    const int max_kv = pos_start + T;
    const dim3 grid((max_kv + 63) / 64, (T + 63) / 64);
    dsa_indexer_scores_tc_fp8_cutlass_kernel<<<grid, 128, 0, stream>>>(
        q_idx, weights_proj, idx_k_cache_fp8, scores_out,
        pos_start, T, score_stride, wstride, n_idx_heads, w_scale);
    return;
  }
  for (int t = 0; t < T; ++t) {
    const int causal_len = pos_start + t + 1;
    launch_dsa_indexer_score_fp8_f32(
        q_idx + static_cast<std::size_t>(t) * n_idx_heads * idx_head_dim,
        weights_proj + static_cast<std::size_t>(t) * wstride,
        idx_k_cache_fp8,
        scores_out + static_cast<std::size_t>(t) * score_stride,
        causal_len, n_idx_heads, idx_head_dim, stream);
  }
}

void launch_dsa_select_topk_f32(
    const float* scores, int* topk_indices, int causal_len, int topk, cudaStream_t stream) {
  dsa_select_topk_det_fast_kernel<<<1, 256, 0, stream>>>(
      scores, causal_len, topk_indices, 0, topk, /*single_len_mode=*/true, causal_len);
}

void launch_dsa_select_topk_batch_f32(
    const float* scores, int score_stride, int* topk_indices,
    int pos_start, int T, int topk, cudaStream_t stream) {
  if (T <= 0) return;
  dsa_select_topk_det_fast_kernel<<<T, 256, 0, stream>>>(
      scores, score_stride, topk_indices, pos_start, topk, /*single_len_mode=*/false, 0);
}

void launch_dsa_sparse_mqa_attn_f32(
    const float* q, const void* kv_cache, const int* topk_indices, float* out,
    int n_heads, int head_dim, int k_count, bool fp8_kv, cudaStream_t stream) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (fp8_kv) {
    dsa_sparse_mqa_attn_f32_kernel<true><<<n_heads, 256, 0, stream>>>(
        q, kv_cache, topk_indices, out, head_dim, k_count, scale);
  } else {
    dsa_sparse_mqa_attn_f32_kernel<false><<<n_heads, 256, 0, stream>>>(
        q, kv_cache, topk_indices, out, head_dim, k_count, scale);
  }
}

void launch_dsa_mqa_prefill_batch_f32(
    const float* q, const void* kv_cache, const int* sparse_idx, float* out,
    int pos_start, int T, int n_heads, int head_dim, int topk, bool fp8_kv,
    cudaStream_t stream, int q_row_stride) {
  if (T <= 0) return;
  const int qstride = (q_row_stride > 0) ? q_row_stride : (n_heads * head_dim);
  if (current_sm_major() >= 8 && n_heads == 16 && head_dim == 256 && T >= 4) {
    if (sparse_idx != nullptr) {
      if (fp8_kv) {
        dsa_mqa_prefill_tc_w4_kernel<true, true><<<T, 128, 0, stream>>>(
            q, kv_cache, sparse_idx, out, pos_start, T, topk, qstride);
      } else {
        dsa_mqa_prefill_tc_w4_kernel<true, false><<<T, 128, 0, stream>>>(
            q, kv_cache, sparse_idx, out, pos_start, T, topk, qstride);
      }
    } else {
      if (fp8_kv) {
        dsa_mqa_prefill_tc_w4_kernel<false, true><<<T, 128, 0, stream>>>(
            q, kv_cache, nullptr, out, pos_start, T, topk, qstride);
      } else {
        dsa_mqa_prefill_tc_w4_kernel<false, false><<<T, 128, 0, stream>>>(
            q, kv_cache, nullptr, out, pos_start, T, topk, qstride);
      }
    }
    return;
  }

  for (int t = 0; t < T; ++t) {
    const int k_count = (sparse_idx != nullptr) ? topk : (pos_start + t + 1);
    const int* row_idx = (sparse_idx != nullptr) ? (sparse_idx + static_cast<std::size_t>(t) * topk) : nullptr;
    launch_dsa_sparse_mqa_attn_f32(
        q + static_cast<std::size_t>(t) * qstride,
        kv_cache, row_idx,
        out + static_cast<std::size_t>(t) * n_heads * head_dim,
        n_heads, head_dim, k_count, fp8_kv, stream);
  }
}

}  // namespace lechaton::kernels
