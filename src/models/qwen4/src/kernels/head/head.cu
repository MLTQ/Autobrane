#include "kernels/head/head.h"

#include "core/device.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace qwunner::kernels {
namespace {

constexpr int kStatParts = 128;
constexpr int kMaxTopK = 512;
constexpr int kCandCap = 1024;
constexpr int kHistBins = 2048;

__device__ __host__ __forceinline__ std::uint64_t splitmix64(std::uint64_t& x) {
  std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__device__ __forceinline__ double uniform01(std::uint64_t& rng) {
  return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
  if (isnan(f)) f = -1e30f;
  const std::uint32_t u = __float_as_uint(f);
  const std::uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__global__ void __launch_bounds__(1024)
    argmax_f32_kernel(const float* __restrict__ logits, int vocab,
                      std::int32_t* __restrict__ out_id) {
  const int r = static_cast<int>(blockIdx.x);
  const float* row = logits + static_cast<std::int64_t>(r) * vocab;
  float best_v = -1e30f;
  int best_i = 0;
  const int vec_n = vocab >> 2;
  const float4* vptr = reinterpret_cast<const float4*>(row);
  for (int vi = threadIdx.x; vi < vec_n; vi += blockDim.x) {
    const float4 v = vptr[vi];
    const int base = vi << 2;
    if (v.x > best_v) { best_v = v.x; best_i = base; }
    if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
    if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
    if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
  }
  for (int i = (vec_n << 2) + threadIdx.x; i < vocab; i += blockDim.x) {
    const float v = row[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if ((threadIdx.x & 31) == 0) {
    sv[threadIdx.x >> 5] = best_v;
    si[threadIdx.x >> 5] = best_i;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float bv = sv[threadIdx.x];
    int bi = si[threadIdx.x];
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (threadIdx.x == 0) out_id[r] = bi;
  }
}

__global__ void apply_logit_bias_kernel(float* __restrict__ logits, int T, int vocab,
                                        const std::int32_t* __restrict__ ids,
                                        const float* __restrict__ biases,
                                        const std::int32_t* __restrict__ count_dev) {
  const int n = *count_dev;
  if (n <= 0) return;
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::int32_t id = ids[i];
  if (id < 0 || id >= vocab) return;
  const float b = biases[i];
  for (int t = 0; t < T; ++t) {
    logits[static_cast<std::int64_t>(t) * vocab + id] += b;
  }
}

// Causal per-row repetition/frequency/presence penalty over recent_ids + batch_toks[0..row-1].
__global__ void apply_penalties_kernel(float* __restrict__ logits, int T, int vocab,
                                       const std::int32_t* __restrict__ recent_ids,
                                       int recent_count,
                                       const std::int32_t* __restrict__ batch_toks,
                                       float rep_pen, float freq_pen, float pres_pen) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= T) return;
  const int extra = (batch_toks != nullptr) ? r : 0;
  const int total = recent_count + extra;
  if (total <= 0) return;

  constexpr int kMaxWin = 1024;
  __shared__ std::int32_t s_toks[kMaxWin];
  const int n = min(total, kMaxWin);
  const int drop = total - n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int src_i = drop + i;
    s_toks[i] = (src_i < recent_count) ? recent_ids[src_i] : batch_toks[src_i - recent_count];
  }
  __syncthreads();

  float* row = logits + static_cast<std::int64_t>(r) * vocab;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const std::int32_t id = s_toks[i];
    if (id < 0 || id >= vocab) continue;
    // Only the first occurrence of `id` applies the penalty (exact deduplication, zero atomics!).
    bool first = true;
    int cnt = 1;
    for (int j = 0; j < n; ++j) {
      if (s_toks[j] == id) {
        if (j < i) {
          first = false;
          break;
        }
        if (j > i) ++cnt;
      }
    }
    if (!first) continue;
    float l = row[id];
    if (rep_pen != 1.0f) {
      l = (l > 0.f) ? (l / rep_pen) : (l * rep_pen);
    }
    l -= freq_pen * static_cast<float>(cnt) + pres_pen;
    row[id] = l;
  }
}

struct StatPart {
  double m;
  double m2;
  double s0;
  double s1;
  double s2;
};

__device__ __forceinline__ void top2_push(float& a1, float& a2, float v) {
  if (v > a1) {
    a2 = a1;
    a1 = v;
  } else if (v > a2) {
    a2 = v;
  }
}

__device__ __forceinline__ void warp_top2_f(float& a1, float& a2) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float b1 = __shfl_down_sync(0xffffffffu, a1, off);
    const float b2 = __shfl_down_sync(0xffffffffu, a2, off);
    top2_push(a1, a2, b1);
    top2_push(a1, a2, b2);
  }
}

__global__ void __launch_bounds__(256)
    dyn_temp_stats_stage1_kernel(const float* __restrict__ logits, int T, int vocab,
                                 StatPart* __restrict__ parts) {
  const int part = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= T) return;

  const int chunk = (vocab + kStatParts - 1) / kStatParts;
  const int lo = part * chunk;
  const int hi = min(vocab, lo + chunk);
  const float* row = logits + static_cast<std::int64_t>(r) * vocab;

  float mx = -1e30f;
  float mx2 = -1e30f;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    top2_push(mx, mx2, row[i]);
  }
  warp_top2_f(mx, mx2);
  __shared__ float smx[8];
  __shared__ float smx2[8];
  if ((threadIdx.x & 31) == 0) {
    smx[threadIdx.x >> 5] = mx;
    smx2[threadIdx.x >> 5] = mx2;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v1 = (threadIdx.x < 8) ? smx[threadIdx.x] : -1e30f;
    float v2 = (threadIdx.x < 8) ? smx2[threadIdx.x] : -1e30f;
    warp_top2_f(v1, v2);
    if (threadIdx.x == 0) {
      smx[0] = v1;
      smx2[0] = v2;
    }
  }
  __syncthreads();
  const float mf = smx[0];
  const float mf2 = smx2[0];
  float s0 = 0.f, s1 = 0.f, s2 = 0.f;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    const float d = row[i] - mf;
    const float w = __expf(d);
    const float wd = w * d;
    s0 += w;
    s1 += wd;
    s2 = fmaf(wd, d, s2);
  }
  s0 = warp_sum_f(s0);
  s1 = warp_sum_f(s1);
  s2 = warp_sum_f(s2);
  __shared__ double ss0[8], ss1[8], ss2[8];
  if ((threadIdx.x & 31) == 0) {
    ss0[threadIdx.x >> 5] = static_cast<double>(s0);
    ss1[threadIdx.x >> 5] = static_cast<double>(s1);
    ss2[threadIdx.x >> 5] = static_cast<double>(s2);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      t0 += ss0[w];
      t1 += ss1[w];
      t2 += ss2[w];
    }
    parts[r * kStatParts + part] =
        StatPart{static_cast<double>(mf), static_cast<double>(mf2), t0, t1, t2};
  }
}

__global__ void fill_flat_eff_temp_kernel(const RowThermalSpec* __restrict__ specs, int T,
                                          float* __restrict__ eff_temp_out,
                                          float* __restrict__ ent_out) {
  const int r = static_cast<int>(threadIdx.x);
  if (r >= T) return;
  const RowThermalSpec spec = specs[r];
  eff_temp_out[r] = (spec.t_base > 0.f) ? fmaxf(0.05f, spec.t_base + fmaxf(0.f, spec.rep_boost)) : 0.f;
  if (ent_out) ent_out[r] = 0.f;
}

__global__ void __launch_bounds__(128)
    dyn_temp_stats_stage2_kernel(const float* __restrict__ logits, int T, int vocab,
                                 const StatPart* __restrict__ parts,
                                 const RowThermalSpec* __restrict__ specs,
                                 DynTempConfig cfg,
                                 float* __restrict__ eff_temp_out,
                                 float* __restrict__ out_max,
                                 float* __restrict__ out_entropy,
                                 float* __restrict__ out_varentropy,
                                 float* __restrict__ out_p_close,
                                 float* __restrict__ out_stats4) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= T) return;

  const StatPart p = parts[r * kStatParts + threadIdx.x];
  __shared__ StatPart sp[kStatParts];
  sp[threadIdx.x] = p;
  __syncthreads();

  if (threadIdx.x != 0) return;

  double m = -1e30;
  double m2 = -1e30;
  for (int i = 0; i < kStatParts; ++i) {
    if (sp[i].s0 <= 0.0) continue;
    const double a = sp[i].m;
    const double b = sp[i].m2;
    if (a > m) {
      m2 = m;
      m = a;
    } else if (a > m2) {
      m2 = a;
    }
    if (b > m2) m2 = b;
  }
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int i = 0; i < kStatParts; ++i) {
    if (sp[i].s0 <= 0.0) continue;
    const double delta = sp[i].m - m;
    const double sc = exp(delta);
    s0 += sc * sp[i].s0;
    s1 += sc * (sp[i].s1 + delta * sp[i].s0);
    s2 += sc * (sp[i].s2 + 2.0 * delta * sp[i].s1 + delta * delta * sp[i].s0);
  }
  const double inv_s0 = (s0 > 0.0) ? (1.0 / s0) : 0.0;
  const double mu_d = s1 * inv_s0;
  const float H = static_cast<float>(fmax(0.0, log(fmax(s0, 1e-30)) - mu_d));
  const float V = static_cast<float>(fmax(0.0, s2 * inv_s0 - mu_d * mu_d));
  const float p1 = static_cast<float>(fmin(1.0, fmax(0.0, inv_s0)));
  const float p2 = (m2 > -1e29 && s0 > 0.0)
                       ? static_cast<float>(fmin(1.0, fmax(0.0, exp(m2 - m) * inv_s0)))
                       : 0.0f;
  const float margin = fminf(1.0f, fmaxf(0.0f, p1 - p2));

  float p_close = 0.f;
  if (cfg.close_think_id >= 0 && cfg.close_think_id < vocab && s0 > 0.0) {
    const double lc = static_cast<double>(
        logits[static_cast<std::int64_t>(r) * vocab + cfg.close_think_id]);
    p_close = static_cast<float>(exp(lc - m) * inv_s0);
  }

  if (specs && eff_temp_out) {
    const RowThermalSpec spec = specs[r];
    float eff_t = 0.f;
    if (spec.t_base > 0.f) {
      float t_dyn = spec.t_base;
      if (cfg.enabled) {
        const float span = fmaxf(1e-4f, cfg.h_hi - cfg.h_lo);
        const float se = fminf(fmaxf((H - cfg.h_lo) / span, 0.f), 1.f);
        const float dv =
            1.0f / (1.0f + fmaxf(0.f, cfg.v_damp) * fmaxf(0.f, sqrtf(fmaxf(0.f, V)) - 1.0f));
        t_dyn = spec.t_min + (spec.t_max - spec.t_min) * se * dv;
      }
      if (spec.in_thinking != 0 && cfg.think_anneal > 0.f && cfg.close_think_id >= 0) {
        const float an = fminf(fmaxf(p_close / 0.15f, 0.f), 1.f) *
                         fminf(fmaxf(cfg.think_anneal, 0.f), 1.f);
        t_dyn = t_dyn + (spec.anneal_floor - t_dyn) * an;
      }
      eff_t = fmaxf(0.05f, t_dyn + fmaxf(0.f, spec.rep_boost));
    }
    eff_temp_out[r] = eff_t;
  }
  if (out_max) out_max[r] = static_cast<float>(m);
  if (out_entropy) out_entropy[r] = H;
  if (out_varentropy) out_varentropy[r] = V;
  if (out_p_close) out_p_close[r] = p_close;
  if (out_stats4) {
    out_stats4[r * 4 + 0] = H;
    out_stats4[r * 4 + 1] = p1;
    out_stats4[r * 4 + 2] = margin;
    out_stats4[r * 4 + 3] = V;
  }
}

__device__ __forceinline__ bool cand_better(float va, int ia, float vb, int ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ unsigned long long head_score_id_key(float v, int id) {
  if (v == 0.0f) v = 0.0f;
  return (static_cast<unsigned long long>(float_to_ordered_u32(v)) << 32) |
         static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

__device__ __forceinline__ float head_key_score(unsigned long long key) {
  const std::uint32_t o = static_cast<std::uint32_t>(key >> 32);
  const std::uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

__device__ __forceinline__ int head_key_id(unsigned long long key) {
  return static_cast<int>(0xffffffffu - static_cast<std::uint32_t>(key));
}

__device__ __forceinline__ unsigned long long head_warp_sort32_desc(unsigned long long v, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool asc = ((lane & size) != 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
      const bool lo_lane = ((lane & stride) == 0);
      const bool take_max = (lo_lane != asc);
      v = take_max ? (v > o ? v : o) : (v < o ? v : o);
    }
  }
  return v;
}

// 4-instruction shfl_up single-key insert into sorted descending top-20 (lanes 0..19).
__device__ __forceinline__ unsigned long long head_warp_insert1_top20(unsigned long long top20,
                                                                      unsigned long long k_new,
                                                                      int lane) {
  const unsigned gt_mask = __ballot_sync(0xffffffffu, lane < 20 && top20 > k_new);
  const int pos = __popc(gt_mask);
  const unsigned long long shifted = __shfl_up_sync(0xffffffffu, top20, 1);
  return (lane < pos) ? top20 : ((lane == pos) ? k_new : shifted);
}

__device__ __forceinline__ unsigned long long head_warp_merge_top20_from32(
    unsigned long long top20, unsigned long long in_key, int cap, int lane) {
  const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
  unsigned int mask = __ballot_sync(0xffffffffu, in_key > thresh);
  if (mask == 0u) return top20;
  if (__popc(mask) <= 4) {
    while (mask != 0u) {
      const int src = __ffs(mask) - 1;
      mask &= mask - 1u;
      const unsigned long long k_new = __shfl_sync(0xffffffffu, in_key, src);
      top20 = head_warp_insert1_top20(top20, k_new, lane);
    }
    return top20;
  }
  if (mask & 0x00000FFFu) {
    const unsigned long long s = __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 20) : 0);
    top20 = head_warp_sort32_desc((lane < 20) ? top20 : s, lane);
  }
  if (mask & 0x00FFF000u) {
    const unsigned long long s = __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 8) : 0);
    top20 = head_warp_sort32_desc((lane < 20) ? top20 : s, lane);
  }
  if (mask & 0xFF000000u) {
    const unsigned long long s =
        __shfl_sync(0xffffffffu, in_key, (lane >= 20 && lane < 28) ? (lane + 4) : 0);
    top20 = head_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? s : 0ull), lane);
  }
  return top20;
}

__device__ __forceinline__ unsigned long long head_warp_merge_top20_sorted(
    unsigned long long top20, unsigned long long cand20, int cap, int lane) {
  const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
  const unsigned int mask = __ballot_sync(0xffffffffu, lane < cap && cand20 > thresh);
  if (mask == 0u) return top20;
  const int cnt = __popc(mask);
  if (cnt <= 4) {
    for (int i = 0; i < cnt; ++i) {
      const unsigned long long k_new = __shfl_sync(0xffffffffu, cand20, i);
      top20 = head_warp_insert1_top20(top20, k_new, lane);
    }
    return top20;
  }
  const unsigned long long lo12 = __shfl_sync(0xffffffffu, cand20, (lane >= 20) ? (lane - 20) : 0);
  top20 = head_warp_sort32_desc((lane < 20) ? top20 : lo12, lane);
  if (mask & 0x000FF000u) {
    const unsigned long long thresh2 = __shfl_sync(0xffffffffu, top20, cap - 1);
    const unsigned long long c12 = __shfl_sync(0xffffffffu, cand20, 12);
    if (c12 > thresh2) {
      const unsigned long long hi8 =
          __shfl_sync(0xffffffffu, cand20, (lane >= 20 && lane < 28) ? (lane - 8) : 0);
      top20 = head_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? hi8 : 0ull), lane);
    }
  }
  return top20;
}

// 1 CTA (1024 threads) per row: single-pass threshold-bounded top-20 (shfl_up insert) OR exact
// multi-pass radix Top-K (k <= 512) + Top-P + lossless / FLy entropy-gated spec verification!
__global__ void __launch_bounds__(1024)
    gpu_topk_topp_sample_or_verify_kernel(const float* __restrict__ logits, int T, int vocab,
                                          const float* __restrict__ eff_temp_dev,
                                          const float* __restrict__ entropy_dev,
                                          float top_p, int top_k,
                                          const std::int32_t* __restrict__ draft_ids,
                                          std::uint64_t rng_seed,
                                          float spec_relaxed_tau,
                                          float spec_relaxed_entropy,
                                          std::int32_t* __restrict__ out_tokens,
                                          std::int32_t* __restrict__ out_accepted) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= T) return;

  const float* row = logits + static_cast<std::int64_t>(r) * vocab;
  const float eff_t = eff_temp_dev[r];
  const std::int32_t draft_id = (draft_ids != nullptr) ? draft_ids[r] : -1;
  const float row_H = (entropy_dev != nullptr) ? entropy_dev[r] : 0.0f;

  // Greedy path (eff_t <= 0): fast vectorized argmax + optional FLy entropy-gated relaxed accept!
  if (eff_t <= 0.f) {
    float best_v = -1e30f;
    int best_i = 0;
    const int vec_n = vocab >> 2;
    const float4* vptr = reinterpret_cast<const float4*>(row);
    for (int vi = threadIdx.x; vi < vec_n; vi += blockDim.x) {
      const float4 v = vptr[vi];
      const int base = vi << 2;
      if (v.x > best_v) { best_v = v.x; best_i = base; }
      if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
      if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
      if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (vec_n << 2) + threadIdx.x; i < vocab; i += blockDim.x) {
      const float v = row[i];
      if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (cand_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
      sv[threadIdx.x >> 5] = best_v;
      si[threadIdx.x >> 5] = best_i;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      float bv = sv[threadIdx.x];
      int bi = si[threadIdx.x];
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (threadIdx.x == 0) {
        int pick = bi;
        int acc = (draft_id >= 0 && bi == draft_id) ? 1 : 0;
        if (!acc && draft_id >= 0 && draft_id < vocab && spec_relaxed_tau > 0.0f &&
            row_H >= spec_relaxed_entropy) {
          const float dv = row[draft_id];
          if (isfinite(dv) && (bv - dv) <= spec_relaxed_tau) {
            pick = draft_id;
            acc = 1;
          }
        }
        out_tokens[r] = pick;
        if (out_accepted) out_accepted[r] = acc;
      }
    }
    return;
  }

  const int k = (top_k > 0 && top_k < vocab) ? min(top_k, kMaxTopK) : min(vocab, kMaxTopK);

  __shared__ std::uint32_t s_hist[kHistBins];
  __shared__ float s_cand_v[kCandCap];
  __shared__ int s_cand_i[kCandCap];
  __shared__ int s_cand_cnt;
  __shared__ int s_b1, s_b2, s_b3;
  __shared__ int s_need_ref2, s_need_ref3;
  __shared__ int s_rem_final;

  int n_cand = 0;

  // Fast single-pass threshold-bounded top-20 path (zero SMEM atomics, shfl_up 4-inst insert!).
  if (k <= 20 && vocab >= 20) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..31
    const int lane = static_cast<int>(threadIdx.x) & 31;
    unsigned long long top20 = 0ull;
    float thresh_f = -1e38f;

    // 1 single coalesced pass across vocab (32 warps x 32 lanes = 1024 elems/step)!
    for (int base = warp * 32; base < vocab; base += 1024) {
      const int v = base + lane;
      const bool in = (v < vocab);
      const float x = in ? row[v] : -1e38f;
      if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
        const unsigned long long key = (in && x >= thresh_f) ? head_score_id_key(x, v) : 0ull;
        top20 = head_warp_merge_top20_from32(top20, key, k, lane);
        const unsigned long long tu = __shfl_sync(0xffffffffu, top20, k - 1);
        thresh_f = (tu == 0ull) ? -1e38f : head_key_score(tu);
      }
    }

    // 5-stage parallel tree reduction across 32 warps using s_hist as 32 x 20 u64 scratch (5120 B <= 8192 B!).
    auto* s_wtop = reinterpret_cast<unsigned long long*>(s_hist);
    if (lane < 20) s_wtop[warp * 20 + lane] = top20;
    __syncthreads();
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      if (warp < stride) {
        const unsigned long long cand = (lane < 20) ? s_wtop[(warp + stride) * 20 + lane] : 0ull;
        top20 = head_warp_merge_top20_sorted(top20, cand, k, lane);
        if (stride > 1 && lane < 20) s_wtop[warp * 20 + lane] = top20;
      }
      if (stride > 1) __syncthreads();
    }
    if (warp == 0 && lane < k) {
      s_cand_v[lane] = head_key_score(top20);
      s_cand_i[lane] = head_key_id(top20);
    }
    __syncthreads();
    n_cand = k;
  } else {
  // Pass 1: top 11 bits of order-preserving IEEE-754 u32.
  for (int b = threadIdx.x; b < kHistBins; b += blockDim.x) s_hist[b] = 0u;
  if (threadIdx.x == 0) s_cand_cnt = 0;
  __syncthreads();

  for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
    const std::uint32_t key = float_to_ordered_u32(row[i]);
    atomicAdd(&s_hist[key >> 21], 1u);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int acc = 0;
    int cut = 0;
    for (int b = kHistBins - 1; b >= 0; --b) {
      const int c = static_cast<int>(s_hist[b]);
      if (acc + c >= k) {
        cut = b;
        break;
      }
      acc += c;
    }
    s_b1 = cut;
    s_need_ref2 = (acc + static_cast<int>(s_hist[cut]) > kCandCap) ? 1 : 0;
    s_rem_final = k - acc;
  }
  __syncthreads();

  if (!s_need_ref2) {
    const int b1 = s_b1;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
      const float v = row[i];
      const int b = static_cast<int>(float_to_ordered_u32(v) >> 21);
      if (b >= b1) {
        const int pos = atomicAdd(&s_cand_cnt, 1);
        if (pos < kCandCap) {
          s_cand_v[pos] = v;
          s_cand_i[pos] = i;
        }
      }
    }
    __syncthreads();
  } else {
    // Collect strictly > b1, then refine b1 on middle 11 bits.
    const int b1 = s_b1;
    for (int b = threadIdx.x; b < kHistBins; b += blockDim.x) s_hist[b] = 0u;
    __syncthreads();

    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
      const float v = row[i];
      const std::uint32_t key = float_to_ordered_u32(v);
      const int top11 = static_cast<int>(key >> 21);
      if (top11 > b1) {
        const int pos = atomicAdd(&s_cand_cnt, 1);
        if (pos < kCandCap) {
          s_cand_v[pos] = v;
          s_cand_i[pos] = i;
        }
      } else if (top11 == b1) {
        atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      const int need = s_rem_final;
      int acc = 0;
      int cut = 0;
      for (int b = kHistBins - 1; b >= 0; --b) {
        const int c = static_cast<int>(s_hist[b]);
        if (acc + c >= need) {
          cut = b;
          break;
        }
        acc += c;
      }
      s_b2 = cut;
      s_need_ref3 = (s_cand_cnt + acc + static_cast<int>(s_hist[cut]) > kCandCap) ? 1 : 0;
      s_rem_final = need - acc;
    }
    __syncthreads();

    if (!s_need_ref3) {
      const int b2 = s_b2;
      for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = row[i];
        const std::uint32_t key = float_to_ordered_u32(v);
        if (static_cast<int>(key >> 21) == b1 && static_cast<int>((key >> 10) & 2047u) >= b2) {
          const int pos = atomicAdd(&s_cand_cnt, 1);
          if (pos < kCandCap) {
            s_cand_v[pos] = v;
            s_cand_i[pos] = i;
          }
        }
      }
      __syncthreads();
    } else {
      // Collect > b2, then refine on bottom 10 bits (exact IEEE-754 value!).
      const int b2 = s_b2;
      for (int b = threadIdx.x; b < 1024; b += blockDim.x) s_hist[b] = 0u;
      __syncthreads();

      for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = row[i];
        const std::uint32_t key = float_to_ordered_u32(v);
        if (static_cast<int>(key >> 21) == b1) {
          const int mid11 = static_cast<int>((key >> 10) & 2047u);
          if (mid11 > b2) {
            const int pos = atomicAdd(&s_cand_cnt, 1);
            if (pos < kCandCap) {
              s_cand_v[pos] = v;
              s_cand_i[pos] = i;
            }
          } else if (mid11 == b2) {
            atomicAdd(&s_hist[key & 1023u], 1u);
          }
        }
      }
      __syncthreads();

      if (threadIdx.x == 0) {
        const int need = s_rem_final;
        int acc = 0;
        int cut = 0;
        for (int b = 1023; b >= 0; --b) {
          const int c = static_cast<int>(s_hist[b]);
          if (acc + c >= need) {
            cut = b;
            break;
          }
          acc += c;
        }
        s_b3 = cut;
        s_rem_final = need - acc;
      }
      __syncthreads();

      const int b3 = s_b3;
      const std::uint32_t exact_key =
          (static_cast<std::uint32_t>(b1) << 21) | (static_cast<std::uint32_t>(b2) << 10) |
          static_cast<std::uint32_t>(b3);
      for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = row[i];
        const std::uint32_t key = float_to_ordered_u32(v);
        if (static_cast<int>(key >> 21) == b1 && static_cast<int>((key >> 10) & 2047u) == b2 &&
            static_cast<int>(key & 1023u) > b3) {
          const int pos = atomicAdd(&s_cand_cnt, 1);
          if (pos < kCandCap) {
            s_cand_v[pos] = v;
            s_cand_i[pos] = i;
          }
        }
      }
      __syncthreads();
      // Exact tie-breaking on lowest token id for elements matching exact_key.
      if (threadIdx.x == 0) {
        int taken = 0;
        const int want = s_rem_final;
        for (int i = 0; i < vocab && taken < want && s_cand_cnt < kCandCap; ++i) {
          const float v = row[i];
          if (float_to_ordered_u32(v) == exact_key) {
            s_cand_v[s_cand_cnt] = v;
            s_cand_i[s_cand_cnt] = i;
            ++s_cand_cnt;
            ++taken;
          }
        }
      }
      __syncthreads();
    }
  }

  // Pad unused candidate slots to kCandCap=1024 and run parallel bitonic sort descending by (val, -id).
  n_cand = min(s_cand_cnt, kCandCap);
  if (threadIdx.x >= n_cand) {
    s_cand_v[threadIdx.x] = -1e38f;
    s_cand_i[threadIdx.x] = INT_MAX;
  }
  __syncthreads();

  for (int size = 2; size <= kCandCap; size <<= 1) {
    const bool dir_desc = ((threadIdx.x & size) == 0);
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int partner = threadIdx.x ^ stride;
      if (partner > threadIdx.x) {
        const float va = s_cand_v[threadIdx.x];
        const int ia = s_cand_i[threadIdx.x];
        const float vb = s_cand_v[partner];
        const int ib = s_cand_i[partner];
        const bool a_better = cand_better(va, ia, vb, ib);
        if (dir_desc ? !a_better : a_better) {
          s_cand_v[threadIdx.x] = vb;
          s_cand_i[threadIdx.x] = ib;
          s_cand_v[partner] = va;
          s_cand_i[partner] = ia;
        }
      }
      __syncthreads();
    }
  }
  }  // else (radix top-K for k > 20)

  // Thread 0 computes exact normalized top-k / top-p distribution and samples / spec-verifies.
  if (threadIdx.x != 0) return;

  const int k_use = min(k, n_cand);
  if (k_use <= 0) {
    out_tokens[r] = 0;
    if (out_accepted) out_accepted[r] = 0;
    return;
  }

  const double inv_t = 1.0 / static_cast<double>(eff_t);
  const double mx = static_cast<double>(s_cand_v[0]) * inv_t;
  double probs[kMaxTopK];
  double sum = 0.0;
  for (int i = 0; i < k_use; ++i) {
    const double p = exp(static_cast<double>(s_cand_v[i]) * inv_t - mx);
    probs[i] = p;
    sum += p;
  }
  const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
  for (int i = 0; i < k_use; ++i) probs[i] *= inv_sum;

  int keep = k_use;
  if (top_p > 0.f && top_p < 1.0f) {
    double cum = 0.0;
    for (int i = 0; i < k_use; ++i) {
      cum += probs[i];
      if (cum >= static_cast<double>(top_p)) {
        keep = i + 1;
        break;
      }
    }
  }
  double keep_sum = 0.0;
  for (int i = 0; i < keep; ++i) keep_sum += probs[i];
  const double inv_keep = (keep_sum > 0.0) ? (1.0 / keep_sum) : 0.0;
  for (int i = 0; i < keep; ++i) probs[i] *= inv_keep;

  std::uint64_t rng = rng_seed ^ (static_cast<std::uint64_t>(r) * 0x9e3779b97f4a7c15ULL +
                                  0x517cc1b727220a95ULL);

  if (draft_id >= 0) {
    int d_pos = -1;
    for (int i = 0; i < keep; ++i) {
      if (s_cand_i[i] == draft_id) {
        d_pos = i;
        break;
      }
    }
    const double p_draft = (d_pos >= 0) ? probs[d_pos] : 0.0;
    const double accept_p =
        (spec_relaxed_tau > 0.0f && row_H >= spec_relaxed_entropy)
            ? fmin(1.0, p_draft * exp(static_cast<double>(spec_relaxed_tau)))
            : p_draft;
    const double u1 = uniform01(rng);
    if (u1 < accept_p) {
      out_tokens[r] = draft_id;
      if (out_accepted) out_accepted[r] = 1;
      return;
    }
    // Rejected: draw from exact residual p'(x) = p(x) / (1 - p_draft) for x != draft_id.
    double rem_sum = 0.0;
    for (int i = 0; i < keep; ++i) {
      if (i != d_pos) rem_sum += probs[i];
    }
    if (rem_sum <= 1e-15) {
      out_tokens[r] = s_cand_i[0];
      if (out_accepted) out_accepted[r] = (s_cand_i[0] == draft_id) ? 1 : 0;
      return;
    }
    const double u2 = uniform01(rng) * rem_sum;
    double acc = 0.0;
    int pick = (d_pos == 0 && keep > 1) ? s_cand_i[1] : s_cand_i[0];
    for (int i = 0; i < keep; ++i) {
      if (i == d_pos) continue;
      pick = s_cand_i[i];
      acc += probs[i];
      if (acc >= u2) break;
    }
    out_tokens[r] = pick;
    if (out_accepted) out_accepted[r] = 0;
    return;
  }

  // Standard direct sample from normalized top-k / top-p distribution.
  const double u = uniform01(rng);
  double acc = 0.0;
  int pick = s_cand_i[keep - 1];
  for (int i = 0; i < keep; ++i) {
    acc += probs[i];
    if (acc >= u) {
      pick = s_cand_i[i];
      break;
    }
  }
  out_tokens[r] = pick;
  if (out_accepted) out_accepted[r] = 0;
}

}  // namespace

std::size_t gpu_sampler_scratch_bytes(std::int32_t max_rows) {
  const std::size_t n = static_cast<std::size_t>(std::max(1, max_rows));
  const std::size_t parts_b = ((n * kStatParts * sizeof(StatPart) + 255ull) & ~255ull);
  const std::size_t eff_b = ((n * sizeof(float) + 255ull) & ~255ull);
  const std::size_t ent_b = ((n * sizeof(float) + 255ull) & ~255ull);
  return parts_b + eff_b + ent_b;
}

void argmax_f32(const float* logits, std::int32_t vocab, std::int32_t* out_id, cudaStream_t stream) {
  argmax_f32_kernel<<<1, 1024, 0, stream>>>(logits, vocab, out_id);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void argmax_f32_batch(const float* logits, std::int32_t T, std::int32_t vocab,
                      std::int32_t* out_ids, cudaStream_t stream) {
  if (T <= 0) return;
  argmax_f32_kernel<<<static_cast<unsigned int>(T), 1024, 0, stream>>>(logits, vocab, out_ids);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void apply_logit_bias_f32(float* logits, std::int32_t T, std::int32_t vocab,
                          const std::int32_t* ids, const float* biases,
                          const std::int32_t* count_dev, std::int32_t max_rules,
                          cudaStream_t stream) {
  if (T <= 0 || max_rules <= 0 || ids == nullptr || biases == nullptr || count_dev == nullptr) return;
  apply_logit_bias_kernel<<<(max_rules + 255) / 256, 256, 0, stream>>>(logits, T, vocab, ids,
                                                                       biases, count_dev);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void dyn_temp_stats_f32(const float* logits, std::int32_t T, std::int32_t vocab,
                        const RowThermalSpec* specs_dev, const DynTempConfig& cfg,
                        void* scratch, float* eff_temp_dev, float* out_max_dev,
                        float* out_entropy, float* out_varentropy, float* out_p_close,
                        cudaStream_t stream, float* out_stats4_dev) {
  if (T <= 0) return;
  auto* parts = static_cast<StatPart*>(scratch);
  const dim3 grid1(kStatParts, static_cast<unsigned int>(T));
  dyn_temp_stats_stage1_kernel<<<grid1, 256, 0, stream>>>(logits, T, vocab, parts);
  dyn_temp_stats_stage2_kernel<<<static_cast<unsigned int>(T), kStatParts, 0, stream>>>(
      logits, T, vocab, parts, specs_dev, cfg, eff_temp_dev, out_max_dev, out_entropy,
      out_varentropy, out_p_close, out_stats4_dev);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gpu_logit_stats_f32(const float* logits, std::int32_t T, std::int32_t vocab,
                         void* scratch, float* out_stats4_dev, cudaStream_t stream) {
  if (T <= 0 || !logits || !scratch || !out_stats4_dev) return;
  DynTempConfig dummy{};
  dyn_temp_stats_f32(logits, T, vocab, nullptr, dummy, scratch, nullptr, nullptr, nullptr, nullptr,
                     nullptr, stream, out_stats4_dev);
}

void gpu_sample_or_verify_f32(float* logits, std::int32_t T, std::int32_t vocab,
                              const RowThermalSpec* specs_dev, const DynTempConfig& dyn_cfg,
                              float top_p, std::int32_t top_k,
                              const std::int32_t* recent_ids_dev, std::int32_t recent_count,
                              const std::int32_t* batch_toks_dev,
                              float repetition_penalty, float frequency_penalty,
                              float presence_penalty,
                              const std::int32_t* draft_ids_dev,
                              std::uint64_t rng_seed,
                              void* scratch,
                              std::int32_t* out_tokens_dev,
                              std::int32_t* out_accepted_dev,
                              float* out_eff_temp_dev,
                              cudaStream_t stream,
                              float spec_relaxed_tau,
                              float spec_relaxed_entropy,
                              float* out_stats4_dev) {
  if (T <= 0) return;

  const bool has_pen =
      (repetition_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f) &&
      (recent_count > 0 || (batch_toks_dev != nullptr && T > 1));
  if (has_pen) {
    apply_penalties_kernel<<<static_cast<unsigned int>(T), 256, 0, stream>>>(
        logits, T, vocab, recent_ids_dev, recent_count, batch_toks_dev,
        repetition_penalty, frequency_penalty, presence_penalty);
  }

  auto* parts = static_cast<StatPart*>(scratch);
  const std::size_t parts_b =
      ((static_cast<std::size_t>(T) * kStatParts * sizeof(StatPart) + 255ull) & ~255ull);
  const std::size_t eff_b = ((static_cast<std::size_t>(T) * sizeof(float) + 255ull) & ~255ull);
  auto* base_u8 = static_cast<std::uint8_t*>(scratch);
  float* eff_t =
      out_eff_temp_dev ? out_eff_temp_dev : reinterpret_cast<float*>(base_u8 + parts_b);
  float* ent_buf = reinterpret_cast<float*>(base_u8 + parts_b + eff_b);

  const bool need_dyn_stats =
      dyn_cfg.enabled || (dyn_cfg.think_anneal > 0.f && dyn_cfg.close_think_id >= 0) ||
      (spec_relaxed_tau > 0.f) || (out_stats4_dev != nullptr);
  if (need_dyn_stats) {
    dyn_temp_stats_f32(logits, T, vocab, specs_dev, dyn_cfg, parts, eff_t, nullptr, ent_buf, nullptr,
                       nullptr, stream, out_stats4_dev);
  } else {
    fill_flat_eff_temp_kernel<<<1, 32, 0, stream>>>(specs_dev, T, eff_t, ent_buf);
  }
  gpu_topk_topp_sample_or_verify_kernel<<<static_cast<unsigned int>(T), 1024, 0, stream>>>(
      logits, T, vocab, eff_t, ent_buf, top_p, top_k, draft_ids_dev, rng_seed, spec_relaxed_tau,
      spec_relaxed_entropy, out_tokens_dev, out_accepted_dev);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

std::int32_t sample_logits_host(std::span<float> logits, float temperature, float top_p,
                                std::int32_t top_k, std::span<const std::int32_t> recent_tokens,
                                float repetition_penalty, float frequency_penalty,
                                float presence_penalty, std::uint64_t& rng_state) {
  const int V = static_cast<int>(logits.size());
  if (!recent_tokens.empty() &&
      (repetition_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f)) {
    std::unordered_map<std::int32_t, int> counts;
    for (auto id : recent_tokens) {
      if (id >= 0 && id < V) counts[id]++;
    }
    for (const auto& [id, cnt] : counts) {
      float& l = logits[id];
      if (repetition_penalty != 1.0f) {
        l = (l > 0.f) ? (l / repetition_penalty) : (l * repetition_penalty);
      }
      l -= frequency_penalty * static_cast<float>(cnt) + presence_penalty;
    }
  }

  if (temperature <= 0.f) {
    int best = 0;
    for (int i = 1; i < V; ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  const float inv_t = 1.0f / temperature;
  int k = (top_k > 0 && top_k < V) ? top_k : std::min(V, 256);
  std::vector<int> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });

  const float mx = logits[idx[0]] * inv_t;
  std::vector<float> probs(k);
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    const float p = std::exp(logits[idx[i]] * inv_t - mx);
    probs[i] = p;
    sum += p;
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  for (int i = 0; i < k; ++i) probs[i] *= inv_sum;

  int keep = k;
  if (top_p > 0.f && top_p < 1.0f) {
    float cum = 0.f;
    for (int i = 0; i < k; ++i) {
      cum += probs[i];
      if (cum >= top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  float keep_sum = 0.f;
  for (int i = 0; i < keep; ++i) keep_sum += probs[i];
  const double u = static_cast<double>(splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * keep_sum;
  double acc = 0.0;
  for (int i = 0; i < keep; ++i) {
    acc += probs[i];
    if (acc >= u) return idx[i];
  }
  return idx[keep - 1];
}

}  // namespace qwunner::kernels
