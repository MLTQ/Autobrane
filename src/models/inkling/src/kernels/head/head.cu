// Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for ingine.
// Token selection kernels (see head.h). fngine's sampler keeps a top-20 candidate list; engine.Engine
// samples from the full top-k/top-p distribution, so this file keeps fngine's ordering key, argmax tie rule
// and splitmix counter RNG and replaces the candidate pipeline with exact radix selections over the row:
//   * top-k: the k-th largest z by a 4-pass MSB radix select (8-bit digits) over order-preserving keys;
//   * top-p: the boundary token by the same descent over the probability mass in 2^-40 fixed point
//     (integer sums, so the result does not depend on the summation order);
//   * the draw: Gumbel-max (argmax of z + G, G = -log E, E exponential) over the kept tokens, an exact sample of
//     the renormalised distribution without a prefix scan.
// Up to 8 rows every selection runs as multi-block passes (256 blocks per row, the last block of a row combines;
// top-k / top-p one launch per digit); more rows use one CTA of 1024 threads per row (every pass streams the row
// from L2). Both give the same draws.
#include "kernels/head/head.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace ingine::kernels::head {
namespace {

constexpr int kBlock = 1024;
constexpr int kWarps = kBlock / 32;
constexpr double kMassOne = 1099511627776.0;  // 2^40: fixed-point probability scale

// Order-preserving key of a finite float: larger float, larger key.
__device__ __forceinline__ std::uint32_t fkey(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__host__ __device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// 64 random bits for (seed, counter, row, index): a pure function of its inputs.
__device__ __forceinline__ unsigned long long random64(unsigned long long seed, unsigned long long counter,
                                                       std::uint32_t row, std::uint32_t index) {
  const unsigned long long k = splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull));
  return splitmix64(k ^ ((static_cast<unsigned long long>(row) << 32) | index));
}

// 24 random bits (uniform()).
__device__ __forceinline__ std::uint32_t random_bits(unsigned long long seed, unsigned long long counter,
                                                     std::uint32_t row, std::uint32_t index) {
  return static_cast<std::uint32_t>(random64(seed, counter, row, index) >> 40);
}

// Gumbel noise G = -log(E), E = -log(1 - v) a standard exponential, v uniform in (0, 1) from 64 random bits in
// floating point: the 24 bits from the leading one of k on (exact in float) and the leading-zero count as
// exponent, so v keeps 24 significant bits down to 2^-64 (v < 1 always; v > 0: k < 2^24 adds 1/2) and E (computed
// as -log1p(-v) for v < 1/2, -log(1 - v) above, both exact operations) resolves the extreme upper tail of G that
// decides draws of rare tokens: a token wins a Gumbel-max draw with its exact probability down to ratios of about
// e^-44 to the most likely one. (A 24-bit uniform resolves only e^-17: at a 200058-token vocabulary that
// under-samples the far tail, and its largest value rounded u to 1 in float, an infinite noise that made 1 draw
// in 84 a uniformly random token.)
__device__ __forceinline__ float gumbel(unsigned long long seed, unsigned long long counter, std::uint32_t row,
                                        std::uint32_t index) {
  const unsigned long long k = random64(seed, counter, row, index);
  const int z = min(__clzll(static_cast<long long>(k)), 40);
  const float m = static_cast<float>(static_cast<std::uint32_t>(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
  const float v = m * __int_as_float((127 - 24 - z) << 23);  // m * 2^-(24 + z)
  const float e = v < 0.5f ? -log1pf(-v) : -logf(1.0f - v);
  return -logf(e);
}

__device__ __forceinline__ bool better(float value, int index, float best_value, int best_index) {
  return value > best_value || (value == best_value && index < best_index);
}

struct Reduce {
  float f[kWarps];
  int i[kWarps];
  float bf;
  int bi;
};

// Block sum in a fixed order (deterministic). Contains two barriers.
__device__ float block_sum(float v, Reduce& r) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int w = 0; w < kWarps; ++w) s += r.f[w];
    r.bf = s;
  }
  __syncthreads();
  return r.bf;
}

__device__ float block_max(float v, Reduce& r) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = r.f[0];
    for (int w = 1; w < kWarps; ++w) s = fmaxf(s, r.f[w]);
    r.bf = s;
  }
  __syncthreads();
  return r.bf;
}

// (value, index) argmax, ties to the lower index; returns the index (INT_MAX if every value was -inf/NaN).
__device__ int block_argmax(float v, int i, Reduce& r) {
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v, r.i[threadIdx.x >> 5] = i;
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = r.f[0];
    int bi = r.i[0];
    for (int w = 1; w < kWarps; ++w)
      if (better(r.f[w], r.i[w], bv, bi)) bv = r.f[w], bi = r.i[w];
    r.bi = bi;
  }
  __syncthreads();
  return r.bi;
}

__global__ void __launch_bounds__(kBlock) argmax_kernel(const float* __restrict__ logits, int V, long long stride,
                                                       std::int32_t* __restrict__ out) {
  __shared__ Reduce red;
  const float* row = logits + blockIdx.x * stride;
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  const int v4_end = (V >> 2);
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int v4 = threadIdx.x; v4 < v4_end; v4 += kBlock) {
    const float4 x = row4[v4];
    const int base = v4 << 2;
    if (better(x.x, base + 0, bv, bi)) bv = x.x, bi = base + 0;
    if (better(x.y, base + 1, bv, bi)) bv = x.y, bi = base + 1;
    if (better(x.z, base + 2, bv, bi)) bv = x.z, bi = base + 2;
    if (better(x.w, base + 3, bv, bi)) bv = x.w, bi = base + 3;
  }
  for (int v = (v4_end << 2) + threadIdx.x; v < V; v += kBlock) {
    const float x = row[v];
    if (better(x, v, bv, bi)) bv = x, bi = v;
  }
  const int best = block_argmax(bv, bi, red);
  if (threadIdx.x == 0) out[blockIdx.x] = best == INT_MAX ? 0 : best;
}

struct Select {
  std::uint32_t hist[256];
  unsigned long long mass[256];
  std::uint32_t prefix;
  int nocut;
};

// Key of the k-th largest (1-based) z = row * inv_t over the row.
__device__ std::uint32_t kth_key(const float* row, int V, float inv_t, int k, Select& s) {
  std::uint32_t prefix = 0, mask = 0;
  int remaining = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += kBlock) s.hist[b] = 0;
    __syncthreads();
    for (int v = threadIdx.x; v < V; v += kBlock) {
      const std::uint32_t key = fkey(row[v] * inv_t);
      if ((key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int b = 255;
      for (; b > 0; --b) {
        if (static_cast<int>(s.hist[b]) >= remaining) break;
        remaining -= static_cast<int>(s.hist[b]);
      }
      s.prefix = prefix | (static_cast<std::uint32_t>(b) << shift);
    }
    __syncthreads();
    prefix = s.prefix;
    mask |= 0xffu << shift;
    // every thread has read s.prefix before thread 0 rewrites it (after the next two barriers)
  }
  return prefix;
}

// Fixed-point probability of a token (0 outside the top-k set).
// 2^40 is an exact FP32 power-of-2 (pure exponent add +40, ZERO mantissa rounding -> bit-exact vs FP64 at 64x speed!).
__device__ __forceinline__ unsigned long long fixed_mass(float p) {
  return static_cast<unsigned long long>(p * 1099511627776.0f);
}

// Key of the last token top-p keeps: the first one (descending) whose inclusive mass exceeds `limit`.
// Sets s.nocut when no token does (everything is kept).
__device__ std::uint32_t top_p_key(const float* row, int V, float inv_t, std::uint32_t kth, float zmax, float inv_sum,
                                   unsigned long long limit, Select& s) {
  std::uint32_t prefix = 0, mask = 0;
  unsigned long long above = 0;
  if (threadIdx.x == 0) s.nocut = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += kBlock) s.mass[b] = 0;
    __syncthreads();
    for (int v = threadIdx.x; v < V; v += kBlock) {
      const float z = row[v] * inv_t;
      const std::uint32_t key = fkey(z);
      if (key >= kth && (key & mask) == prefix) {
        const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
        if (q) atomicAdd(&s.mass[(key >> shift) & 255u], q);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int b = 255;
      bool hit = false;
      for (; b >= 0; --b) {
        if (above + s.mass[b] > limit) {
          hit = true;
          break;
        }
        above += s.mass[b];
      }
      if (!hit) {
        s.nocut = 1;
        b = 0;
      }
      s.prefix = prefix | (static_cast<std::uint32_t>(b) << shift);
    }
    __syncthreads();
    if (s.nocut) return kth;  // uniform across the block
    prefix = s.prefix;
    mask |= 0xffu << shift;
  }
  return prefix;
}

__device__ __forceinline__ float device_eval_dynamic_temp(float H, float Vent, const LiveTempState& st,
                                                          const DynTempConfig& cfg) {
  const float boost = fmaxf(0.f, fminf(st.rep_boost, 0.45f));
  if (!cfg.enabled) {
    return fmaxf(0.05f, fminf(st.t_base + boost, 2.0f));
  }
  const float t_lo = fmaxf(0.05f, st.t_min);
  const float t_hi = fmaxf(t_lo, st.t_max);
  const float span_h = fmaxf(1e-4f, cfg.h_hi - cfg.h_lo);
  const float e = fmaxf(0.f, fminf(1.f, (H - cfg.h_lo) / span_h));
  const float se = e * e * (3.f - 2.f * e);
  const float dv = fmaxf(0.55f, 1.f / (1.f + fmaxf(0.f, cfg.v_damp) * fmaxf(0.f, Vent - cfg.v_thresh)));
  const float cap = fmaxf(t_hi, fminf(cfg.max_cap, 2.0f));
  const float t = t_lo + (t_hi - t_lo) * se * dv + boost;
  return fmaxf(t_lo, fminf(t, fminf(t_hi + boost, cap)));
}

// MODE 0: one Gumbel-max draw per row into out; MODE 1: the distribution into probs [rows, V].
template <int MODE>
__global__ void __launch_bounds__(kBlock) dist_kernel(const float* __restrict__ logits, int V, long long stride,
                                                     float inv_t, int top_k, float top_p, unsigned long long seed,
                                                     unsigned long long counter, std::int32_t* __restrict__ out,
                                                     float* __restrict__ probs,
                                                     const LiveTempState* __restrict__ live_temp,
                                                     DynTempConfig dyn_cfg, float* __restrict__ eff_temp_out) {
  __shared__ Reduce red;
  __shared__ Select sel;
  const int r = blockIdx.x;
  const float* row = logits + r * stride;

  if (live_temp || dyn_cfg.enabled) {
    LiveTempState st;
    if (live_temp) {
      st = *live_temp;
    } else {
      const float t_nom = inv_t > 0.f ? (1.f / inv_t) : 1.f;
      st.t_base = t_nom;
      st.t_min = fmaxf(0.15f, t_nom * 0.25f);
      st.t_max = t_nom;
      st.rep_boost = 0.f;
    }
    float t_eff = 1.f;
    if (dyn_cfg.enabled) {
      float mx0 = -CUDART_INF_F;
      for (int v = threadIdx.x; v < V; v += kBlock) mx0 = fmaxf(mx0, row[v]);
      const float z0 = block_max(mx0, red);
      float a0 = 0.f, a1 = 0.f, a2 = 0.f;
      if (z0 > -CUDART_INF_F) {
        for (int v = threadIdx.x; v < V; v += kBlock) {
          const float u = z0 - row[v];
          const float w = expf(-u);
          a0 += w;
          a1 += w * u;
          a2 += w * u * u;
        }
      }
      const float s0 = block_sum(a0, red);
      const float s1 = block_sum(a1, red);
      const float s2 = block_sum(a2, red);
      const float mean_u = s0 > 0.f ? (s1 / s0) : 0.f;
      const float H = s0 > 0.f ? fmaxf(0.f, mean_u + logf(s0)) : 0.f;
      const float Vent = s0 > 0.f ? fmaxf(0.f, s2 / s0 - mean_u * mean_u) : 0.f;
      t_eff = device_eval_dynamic_temp(H, Vent, st, dyn_cfg);
    } else {
      t_eff = device_eval_dynamic_temp(0.f, 0.f, st, dyn_cfg);
    }
    inv_t = 1.f / t_eff;
    if (eff_temp_out && threadIdx.x == 0) eff_temp_out[r] = t_eff;
  }

  const std::uint32_t kth = (top_k > 0 && top_k < V) ? kth_key(row, V, inv_t, top_k, sel) : 0u;

  float mx = -CUDART_INF_F;
  for (int v = threadIdx.x; v < V; v += kBlock) mx = fmaxf(mx, row[v] * inv_t);
  const float zmax = block_max(mx, red);

  float s = 0.f;
  for (int v = threadIdx.x; v < V; v += kBlock) {
    const float z = row[v] * inv_t;
    if (fkey(z) >= kth) s += expf(z - zmax);
  }
  const float sum = block_sum(s, red);
  const float inv_sum = 1.f / sum;

  std::uint32_t thr = kth;
  bool cut = false;
  if (top_p < 1.f) {
    const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(top_p) * kMassOne);
    thr = top_p_key(row, V, inv_t, kth, zmax, inv_sum, limit, sel);
    cut = !sel.nocut;
  }

  if constexpr (MODE == 0) {
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int v = threadIdx.x; v < V; v += kBlock) {
      const float z = row[v] * inv_t;
      if (fkey(z) >= thr) {
        const float score = z + gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v));
        if (better(score, v, bv, bi)) bv = score, bi = v;
      }
    }
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
  } else {
    float* pr = probs + static_cast<long long>(r) * V;
    if (cut) {
      float k = 0.f;
      for (int v = threadIdx.x; v < V; v += kBlock) {
        const float z = row[v] * inv_t;
        if (fkey(z) >= thr) k += expf(z - zmax) / sum;
      }
      const float kept = block_sum(k, red);
      for (int v = threadIdx.x; v < V; v += kBlock) {
        const float z = row[v] * inv_t;
        pr[v] = fkey(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.f;
      }
    } else {
      for (int v = threadIdx.x; v < V; v += kBlock) {
        const float z = row[v] * inv_t;
        pr[v] = fkey(z) >= kth ? expf(z - zmax) / sum : 0.f;
      }
    }
  }
}

__global__ void __launch_bounds__(kBlock) multinomial_kernel(const float* __restrict__ probs, int V, long long stride,
                                                            unsigned long long seed, unsigned long long counter,
                                                            std::int32_t* __restrict__ out) {
  __shared__ Reduce red;
  const int r = blockIdx.x;
  const float* row = probs + r * stride;
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = threadIdx.x; v < V; v += kBlock) {
    const float p = row[v];
    if (p > 0.f) {
      const float score = logf(p) + gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v));
      if (better(score, v, bv, bi)) bv = score, bi = v;
    }
  }
  const int best = block_argmax(bv, bi, red);
  if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
}

__global__ void uniform_kernel(int n, unsigned long long seed, unsigned long long counter, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = static_cast<float>(random_bits(seed, counter, 0xffffffffu, static_cast<std::uint32_t>(i))) *
                      (1.0f / 16777216.0f);
}

// ---- multi-block passes (rows <= kFastRows): kParts blocks per row each reduce a contiguous slice; the last
// block of a row to finish (atomic counter, reset by it) combines the slice results in slice order. The
// result equals the one-CTA kernels' exactly for the selections (max score, lowest index on ties) and up to
// the summation order for the softmax sum.
constexpr int kFast = 256;
constexpr int kFastWarps = kFast / 32;
constexpr int kParts = 256;  // blocks per row (= kFast: the last block combines one part per thread)
constexpr int kFastRows = 8;

struct SelectPartials {
  float v[kFastRows][kParts];
  int i[kFastRows][kParts];
  unsigned done[kFastRows];
};
struct SoftmaxPartials {
  float m[kFastRows][kParts];  // slice max of z
  float s[kFastRows][kParts];  // slice sum of exp(z - m)
  float zmax[kFastRows], sum[kFastRows];
  unsigned done[kFastRows];
};
struct DynTempPartials {
  float m[kFastRows][kParts];
  float s0[kFastRows][kParts];
  float s1[kFastRows][kParts];
  float s2[kFastRows][kParts];
  float inv_t[kFastRows];
  float eff_t[kFastRows];
  unsigned done[kFastRows];
};
// one set per entry point (argmax, sample, sample_from_probs; sampling_probs)
__device__ SelectPartials g_select[3];
__device__ SoftmaxPartials g_softmax;
__device__ DynTempPartials g_dyntemp[2];  // 0: sample, 1: sampling_probs

enum class Score { Logit, GumbelLogit, GumbelProb };

struct FastReduce {
  float f[kFastWarps];
  int i[kFastWarps];
  bool last;
};

// (value, index) argmax over the block, ties to the lower index; result in thread 0.
__device__ __forceinline__ void fast_argmax(float& v, int& i, FastReduce& r) {
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v, r.i[threadIdx.x >> 5] = i;
  __syncthreads();
  if (threadIdx.x == 0)
    for (int w = 1; w < kFastWarps; ++w)
      if (better(r.f[w], r.i[w], v, i)) v = r.f[w], i = r.i[w];
}

// True in every thread of the block that finished its row last (after publishing its own part).
__device__ __forceinline__ bool finish_part(unsigned* done, FastReduce& r) {
  if (threadIdx.x == 0) {
    __threadfence();
    r.last = atomicAdd(done, 1u) == kParts - 1;
  }
  __syncthreads();
  if (!r.last) return false;
  __threadfence();
  return true;
}

// Block-wide max / sum over kFast threads (fixed order: deterministic); every thread gets the result.
__device__ __forceinline__ float fast_max(float v, FastReduce& r) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  v = r.f[0];
  for (int w = 1; w < kFastWarps; ++w) v = fmaxf(v, r.f[w]);
  return v;
}
__device__ __forceinline__ float fast_sum(float v, FastReduce& r) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  v = 0.f;
  for (int w = 0; w < kFastWarps; ++w) v += r.f[w];
  return v;
}

// Computes exact per-row Shannon entropy H and varentropy V_ent at T=1 across kParts slices, then evaluates
// device_eval_dynamic_temp() -> writes inv_t[r] and eff_t[r] (plus optional eff_temp_out[r]).
__global__ void __launch_bounds__(kFast) dyn_temp_stats_kernel(const float* __restrict__ in, int V, long long stride,
                                                               float fallback_t,
                                                               const LiveTempState* __restrict__ live_temp,
                                                               DynTempConfig cfg, DynTempPartials* __restrict__ part,
                                                               float* __restrict__ eff_temp_out) {
  __shared__ FastReduce red;
  __shared__ float bmax;
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v0 = b * chunk, v1 = min(V, (b + 1) * chunk);

  float m = -CUDART_INF_F;
  for (int v = v0 + threadIdx.x; v < v1; v += kFast) m = fmaxf(m, row[v]);
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = red.f[0];
    for (int w = 1; w < kFastWarps; ++w) x = fmaxf(x, red.f[w]);
    bmax = x;
  }
  __syncthreads();
  m = bmax;

  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  if (m > -CUDART_INF_F) {
    for (int v = v0 + threadIdx.x; v < v1; v += kFast) {
      const float u = m - row[v];
      const float w = expf(-u);
      a0 += w;
      a1 += w * u;
      a2 += w * u * u;
    }
  }
  const float bs0 = fast_sum(a0, red);
  const float bs1 = fast_sum(a1, red);
  const float bs2 = fast_sum(a2, red);
  if (threadIdx.x == 0) {
    part->m[r][b] = m;
    part->s0[r][b] = bs0;
    part->s1[r][b] = bs1;
    part->s2[r][b] = bs2;
  }
  if (!finish_part(&part->done[r], red)) return;

  // One slice per thread (kParts == kFast == 256): exact shift merge to global zmax!
  const float mk = const_cast<volatile float&>(part->m[r][threadIdx.x]);
  const float s0k = const_cast<volatile float&>(part->s0[r][threadIdx.x]);
  const float s1k = const_cast<volatile float&>(part->s1[r][threadIdx.x]);
  const float s2k = const_cast<volatile float&>(part->s2[r][threadIdx.x]);
  const float zmax = fast_max(mk, red);
  float c0 = 0.f, c1 = 0.f, c2 = 0.f;
  if (mk > -CUDART_INF_F) {
    const float d = zmax - mk;
    const float fk = expf(-d);
    c0 = fk * s0k;
    c1 = fk * (s1k + d * s0k);
    c2 = fk * (s2k + 2.f * d * s1k + d * d * s0k);
  }
  const float S0 = fast_sum(c0, red);
  const float S1 = fast_sum(c1, red);
  const float S2 = fast_sum(c2, red);
  if (threadIdx.x == 0) {
    LiveTempState st;
    if (live_temp) {
      st = *live_temp;
    } else {
      st.t_base = fallback_t;
      st.t_min = fmaxf(0.15f, fallback_t * 0.25f);
      st.t_max = fallback_t;
      st.rep_boost = 0.f;
    }
    const float mean_u = S0 > 0.f ? (S1 / S0) : 0.f;
    const float H = S0 > 0.f ? fmaxf(0.f, mean_u + logf(S0)) : 0.f;
    const float Vent = S0 > 0.f ? fmaxf(0.f, S2 / S0 - mean_u * mean_u) : 0.f;
    const float t_eff = device_eval_dynamic_temp(H, Vent, st, cfg);
    part->eff_t[r] = t_eff;
    part->inv_t[r] = 1.f / t_eff;
    if (eff_temp_out) eff_temp_out[r] = t_eff;
    part->done[r] = 0;
  }
}

__global__ void static_live_temp_kernel(int rows, const LiveTempState* __restrict__ live_temp, DynTempConfig cfg,
                                        DynTempPartials* __restrict__ part, float* __restrict__ eff_temp_out) {
  const int r = threadIdx.x;
  if (r >= rows) return;
  const float t_eff = device_eval_dynamic_temp(0.f, 0.f, *live_temp, cfg);
  part->eff_t[r] = t_eff;
  part->inv_t[r] = 1.f / t_eff;
  if (eff_temp_out) eff_temp_out[r] = t_eff;
}

// thr (optional, per row): only tokens whose key fkey(z) >= thr[r] take part (top-k / top-p truncation)
template <Score S>
__global__ void __launch_bounds__(kFast) select_kernel(const float* __restrict__ in, int V, long long stride, float inv_t,
                                                       unsigned long long seed, unsigned long long counter,
                                                       SelectPartials* __restrict__ part, std::int32_t* __restrict__ out,
                                                       const std::uint32_t* __restrict__ thr,
                                                       const float* __restrict__ inv_t_rows) {
  __shared__ FastReduce red;
  const int r = blockIdx.y, b = blockIdx.x;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    float s;
    if constexpr (S == Score::Logit) {
      s = row[v];
    } else if constexpr (S == Score::GumbelLogit) {
      const float z = __fmul_rn(row[v], it);
      if (thr && fkey(z) < thr[r]) continue;
      s = __fadd_rn(z, gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
    } else {
      const float p = row[v];
      if (!(p > 0.f)) continue;
      s = __fadd_rn(logf(p), gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
    }
    if (better(s, v, bv, bi)) bv = s, bi = v;
  }
  fast_argmax(bv, bi, red);
  if (threadIdx.x == 0) part->v[r][b] = bv, part->i[r][b] = bi;
  if (!finish_part(&part->done[r], red)) return;
  bv = -CUDART_INF_F;
  bi = INT_MAX;
  if (threadIdx.x < kParts) {
    bv = const_cast<volatile float&>(part->v[r][threadIdx.x]);
    bi = const_cast<volatile int&>(part->i[r][threadIdx.x]);
  }
  fast_argmax(bv, bi, red);
  if (threadIdx.x == 0) {
    out[r] = bi == INT_MAX ? 0 : bi;
    part->done[r] = 0;
  }
}

// softmax statistics of z = row * inv_t per row: zmax and sum exp(z - zmax) into g_softmax
__global__ void __launch_bounds__(kFast) softmax_stats_kernel(const float* __restrict__ in, int V, long long stride,
                                                              float inv_t, const float* __restrict__ inv_t_rows,
                                                              SoftmaxPartials* __restrict__ part) {
  __shared__ FastReduce red;
  __shared__ float bmax;
  const int r = blockIdx.y, b = blockIdx.x;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v0 = b * chunk, v1 = min(V, (b + 1) * chunk);
  float m = -CUDART_INF_F;
  for (int v = v0 + threadIdx.x; v < v1; v += kFast) m = fmaxf(m, __fmul_rn(row[v], it));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = red.f[0];
    for (int w = 1; w < kFastWarps; ++w) x = fmaxf(x, red.f[w]);
    bmax = x;
  }
  __syncthreads();
  m = bmax;
  float s = 0.f;
  if (m > -CUDART_INF_F)
    for (int v = v0 + threadIdx.x; v < v1; v += kFast) s += expf(__fmul_rn(row[v], it) - m);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    part->m[r][b] = m;
    part->s[r][b] = x;
  }
  if (!finish_part(&part->done[r], red)) return;
  // one part per thread (kParts == kFast), combined by block reductions
  const float mk = const_cast<volatile float&>(part->m[r][threadIdx.x]);
  const float sk = const_cast<volatile float&>(part->s[r][threadIdx.x]);
  const float zmax = fast_max(mk, red);
  const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.f, red);
  if (threadIdx.x == 0) {
    part->zmax[r] = zmax;
    part->sum[r] = sum;
    part->done[r] = 0;
  }
}

__global__ void __launch_bounds__(kFast) softmax_write_kernel(const float* __restrict__ in, int V, long long stride,
                                                              float inv_t, const float* __restrict__ inv_t_rows,
                                                              const SoftmaxPartials* __restrict__ part,
                                                              float* __restrict__ probs) {
  const int r = blockIdx.y, b = blockIdx.x;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  float* pr = probs + static_cast<long long>(r) * V;
  const float zmax = part->zmax[r], sum = part->sum[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) pr[v] = expf(__fmul_rn(row[v], it) - zmax) / sum;
}

// ---- multi-block top-k / top-p: dist_kernel's selections pass by pass (one launch per 8-bit digit, the last
// block of a row decides it), so the k-th key and the top-p boundary are the one-CTA kernel's (the top-p mass is
// summed in fixed point, independent of the order; only the softmax sum's rounding may differ).
struct TruncState {
  std::uint32_t hist[kFastRows][256];
  unsigned long long mass[kFastRows][256];
  std::uint32_t prefix[kFastRows];
  int remaining[kFastRows];
  unsigned long long above[kFastRows];
  std::uint32_t kth[kFastRows], thr[kFastRows];
  int nocut[kFastRows];
  float zmax[kFastRows], sum[kFastRows], kept[kFastRows];
  float m[kFastRows][kParts], s[kFastRows][kParts];
  unsigned done[kFastRows];
};
__device__ TruncState g_trunc[2];  // sample, sampling_probs

// key bits above the digit at `shift` (the digits decided by earlier passes)
__device__ __forceinline__ std::uint32_t pass_mask(int shift) { return shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u); }

__global__ void trunc_init_kernel(int rows, int top_k, TruncState* __restrict__ st) {
  const int r = threadIdx.x;
  if (r >= rows) return;
  st->prefix[r] = 0;
  st->remaining[r] = top_k;
  st->above[r] = 0;
  st->kth[r] = st->thr[r] = 0;
  st->nocut[r] = 0;
  st->kept[r] = 1.f;
}

// one digit of the k-th largest key (kth_key)
__global__ void __launch_bounds__(kFast) kth_pass_kernel(const float* __restrict__ in, int V, long long stride,
                                                         float inv_t, const float* __restrict__ inv_t_rows, int shift,
                                                         TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  __shared__ unsigned h[256];
  const int r = blockIdx.y, b = blockIdx.x;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  for (int i = threadIdx.x; i < 256; i += kFast) h[i] = 0;
  __syncthreads();
  const std::uint32_t prefix = st->prefix[r], mask = pass_mask(shift);
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  // most keys share the digit (similar magnitudes): accumulate runs per thread, one atomic per change of digit
  std::uint32_t run_bin = 256, run = 0;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    const std::uint32_t key = fkey(__fmul_rn(row[v], it));
    if ((key & mask) != prefix) continue;
    const std::uint32_t bin = (key >> shift) & 255u;
    if (bin != run_bin) {
      if (run) atomicAdd(&h[run_bin], run);
      run_bin = bin, run = 0;
    }
    ++run;
  }
  if (run) atomicAdd(&h[run_bin], run);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += kFast)
    if (h[i]) atomicAdd(&st->hist[r][i], h[i]);
  if (!finish_part(&st->done[r], red)) return;
  // the row's histogram into shared memory in parallel (and cleared for the next pass), then the descent
  for (int i = threadIdx.x; i < 256; i += kFast) {
    h[i] = const_cast<volatile std::uint32_t&>(st->hist[r][i]);
    st->hist[r][i] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int rem = st->remaining[r];
    int d = 255;
    for (; d > 0; --d) {
      const int c = int(h[d]);
      if (c >= rem) break;
      rem -= c;
    }
    const std::uint32_t p = prefix | (static_cast<std::uint32_t>(d) << shift);
    st->remaining[r] = rem;
    st->prefix[r] = p;
    if (shift == 0) st->kth[r] = st->thr[r] = p;
    st->done[r] = 0;
  }
}

// zmax over the row, sum of exp(z - zmax) over keys >= kth; resets the prefix for the top-p passes
__global__ void __launch_bounds__(kFast) trunc_stats_kernel(const float* __restrict__ in, int V, long long stride,
                                                            float inv_t, const float* __restrict__ inv_t_rows,
                                                            TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  __shared__ float bmax;
  const int r = blockIdx.y, b = blockIdx.x;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  const std::uint32_t kth = st->kth[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v0 = b * chunk, v1 = min(V, (b + 1) * chunk);
  float m = -CUDART_INF_F;
  for (int v = v0 + threadIdx.x; v < v1; v += kFast) m = fmaxf(m, __fmul_rn(row[v], it));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = red.f[0];
    for (int w = 1; w < kFastWarps; ++w) x = fmaxf(x, red.f[w]);
    bmax = x;
  }
  __syncthreads();
  m = bmax;
  float s = 0.f;
  if (m > -CUDART_INF_F)
    for (int v = v0 + threadIdx.x; v < v1; v += kFast) {
      const float z = __fmul_rn(row[v], it);
      if (fkey(z) >= kth) s += expf(z - m);
    }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    st->m[r][b] = m;
    st->s[r][b] = x;
  }
  if (!finish_part(&st->done[r], red)) return;
  const float mk = const_cast<volatile float&>(st->m[r][threadIdx.x]);
  const float sk = const_cast<volatile float&>(st->s[r][threadIdx.x]);
  const float zmax = fast_max(mk, red);
  const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.f, red);
  if (threadIdx.x == 0) {
    st->zmax[r] = zmax;
    st->sum[r] = sum;
    st->prefix[r] = 0;
    st->done[r] = 0;
  }
}

// one digit of the top-p boundary key (top_p_key): the first key, descending, whose inclusive mass exceeds limit
__global__ void __launch_bounds__(kFast) mass_pass_kernel(const float* __restrict__ in, int V, long long stride,
                                                          float inv_t, const float* __restrict__ inv_t_rows, int shift,
                                                          unsigned long long limit, TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  __shared__ unsigned long long h[256];
  const int r = blockIdx.y, b = blockIdx.x;
  if (st->nocut[r]) return;  // decided by an earlier pass: everything kept
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  for (int i = threadIdx.x; i < 256; i += kFast) h[i] = 0;
  __syncthreads();
  const std::uint32_t prefix = st->prefix[r], mask = pass_mask(shift), kth = st->kth[r];
  const float zmax = st->zmax[r], inv_sum = 1.f / st->sum[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  std::uint32_t run_bin = 256;
  unsigned long long run = 0;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    const float z = __fmul_rn(row[v], it);
    const std::uint32_t key = fkey(z);
    if (key < kth || (key & mask) != prefix) continue;
    const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
    if (!q) continue;
    const std::uint32_t bin = (key >> shift) & 255u;
    if (bin != run_bin) {
      if (run) atomicAdd(&h[run_bin], run);
      run_bin = bin, run = 0;
    }
    run += q;
  }
  if (run) atomicAdd(&h[run_bin], run);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += kFast)
    if (h[i]) atomicAdd(&st->mass[r][i], h[i]);
  if (!finish_part(&st->done[r], red)) return;
  for (int i = threadIdx.x; i < 256; i += kFast) {
    h[i] = const_cast<volatile unsigned long long&>(st->mass[r][i]);
    st->mass[r][i] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long above = st->above[r];
    int d = 255;
    bool hit = false;
    for (; d >= 0; --d) {
      if (above + h[d] > limit) {
        hit = true;
        break;
      }
      above += h[d];
    }
    st->above[r] = above;
    if (!hit) {
      st->nocut[r] = 1;
      st->thr[r] = kth;
    } else {
      const std::uint32_t p = prefix | (static_cast<std::uint32_t>(d) << shift);
      st->prefix[r] = p;
      if (shift == 0) st->thr[r] = p;
    }
    st->done[r] = 0;
  }
}

// kept = sum over keys >= thr of exp(z - zmax) / sum, when top-p cut the row (else 1)
__global__ void __launch_bounds__(kFast) trunc_kept_kernel(const float* __restrict__ in, int V, long long stride,
                                                           float inv_t, const float* __restrict__ inv_t_rows,
                                                           TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  const int r = blockIdx.y, b = blockIdx.x;
  if (st->nocut[r]) return;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  const std::uint32_t thr = st->thr[r];
  const float zmax = st->zmax[r], sum = st->sum[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  float k = 0.f;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    const float z = __fmul_rn(row[v], it);
    if (fkey(z) >= thr) k += expf(z - zmax) / sum;
  }
  for (int o = 16; o > 0; o >>= 1) k += __shfl_xor_sync(0xffffffffu, k, o);
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = k;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    st->s[r][b] = x;
  }
  if (!finish_part(&st->done[r], red)) return;
  const float kept = fast_sum(const_cast<volatile float&>(st->s[r][threadIdx.x]), red);
  if (threadIdx.x == 0) {
    st->kept[r] = kept;
    st->done[r] = 0;
  }
}

__global__ void __launch_bounds__(kFast) trunc_write_kernel(const float* __restrict__ in, int V, long long stride,
                                                            float inv_t, const float* __restrict__ inv_t_rows,
                                                            const TruncState* __restrict__ st,
                                                            float* __restrict__ probs) {
  const int r = blockIdx.y, b = blockIdx.x;
  const float it = inv_t_rows ? inv_t_rows[r] : inv_t;
  const float* row = in + r * stride;
  float* pr = probs + static_cast<long long>(r) * V;
  const std::uint32_t thr = st->thr[r];
  const float zmax = st->zmax[r], sum = st->sum[r], kept = st->kept[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    const float z = __fmul_rn(row[v], it);
    pr[v] = fkey(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.f;
  }
}

template <class T>
T* symbol(const T& sym) {
  void* p = nullptr;
  CUDA_CHECK(cudaGetSymbolAddress(&p, sym));
  return static_cast<T*>(p);
}

template <class T>
T* cached_symbol(const T& sym, std::atomic<std::uint64_t>& epoch_cache, std::atomic<T*>& ptr_cache) {
  const std::uint64_t cur = ingine::cuda_device_epoch();
  if (epoch_cache.load(std::memory_order_acquire) != cur) {
    T* p = symbol(sym);
    ptr_cache.store(p, std::memory_order_release);
    epoch_cache.store(cur, std::memory_order_release);
    return p;
  }
  return ptr_cache.load(std::memory_order_acquire);
}

const float* launch_dyn_temp(const float* in, int rows, int V, std::int64_t stride, const SamplingParams& p, int entry,
                             cudaStream_t stream) {
  if (!p.live_temp && !p.dyn_temp.enabled) return nullptr;
  static std::atomic<std::uint64_t> epoch_cache{0};
  static std::atomic<DynTempPartials*> ptr_cache{nullptr};
  DynTempPartials* const parts = cached_symbol(g_dyntemp[0], epoch_cache, ptr_cache);
  DynTempPartials* part = parts + entry;
  if (p.dyn_temp.enabled) {
    dyn_temp_stats_kernel<<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, p.temperature, p.live_temp,
                                                                    p.dyn_temp, part, p.eff_temp_out);
  } else {
    static_live_temp_kernel<<<1, 32, 0, stream>>>(rows, p.live_temp, p.dyn_temp, part, p.eff_temp_out);
  }
  CUDA_CHECK(cudaGetLastError());
  return reinterpret_cast<const float*>(reinterpret_cast<const char*>(part) + offsetof(DynTempPartials, inv_t));
}

template <Score S>
void launch_select(const float* in, int rows, int V, std::int64_t stride, float inv_t, unsigned long long seed,
                   unsigned long long counter, int entry, std::int32_t* out, cudaStream_t stream,
                   const std::uint32_t* thr = nullptr, const float* inv_t_rows = nullptr) {
  static std::atomic<std::uint64_t> epoch_cache{0};
  static std::atomic<SelectPartials*> ptr_cache{nullptr};
  SelectPartials* const part = cached_symbol(g_select[0], epoch_cache, ptr_cache);
  select_kernel<S><<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, seed, counter, part + entry, out,
                                                             thr, inv_t_rows);
  CUDA_CHECK(cudaGetLastError());
}

void launch_softmax(const float* in, int rows, int V, std::int64_t stride, float inv_t, const float* inv_t_rows,
                    float* probs, cudaStream_t stream) {
  static std::atomic<std::uint64_t> epoch_cache{0};
  static std::atomic<SoftmaxPartials*> ptr_cache{nullptr};
  SoftmaxPartials* const part = cached_symbol(g_softmax, epoch_cache, ptr_cache);
  softmax_stats_kernel<<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, inv_t_rows, part);
  CUDA_CHECK(cudaGetLastError());
  softmax_write_kernel<<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, inv_t_rows, part, probs);
  CUDA_CHECK(cudaGetLastError());
}

bool top_k_active(const SamplingParams& p, int V) { return p.top_k > 0 && p.top_k < V; }
// the multi-block paths: up to kFastRows rows; sampling without top-k / top-p
bool plain_sampling(const SamplingParams& p, int V) { return !top_k_active(p, V) && p.top_p >= 1.f; }

// The top-k / top-p selections of `rows` rows into g_trunc[entry]; returns it (thr per row: the lowest key kept).
TruncState* launch_truncation(const float* in, int rows, int V, std::int64_t stride, float inv_t,
                              const float* inv_t_rows, const SamplingParams& p, int entry, cudaStream_t stream) {
  static std::atomic<std::uint64_t> epoch_cache{0};
  static std::atomic<TruncState*> ptr_cache{nullptr};
  TruncState* const states = cached_symbol(g_trunc[0], epoch_cache, ptr_cache);
  TruncState* st = states + entry;
  const dim3 grid(kParts, rows);
  trunc_init_kernel<<<1, 32, 0, stream>>>(rows, top_k_active(p, V) ? p.top_k : 0, st);
  if (top_k_active(p, V))
    for (int shift = 24; shift >= 0; shift -= 8)
      kth_pass_kernel<<<grid, kFast, 0, stream>>>(in, V, stride, inv_t, inv_t_rows, shift, st);
  trunc_stats_kernel<<<grid, kFast, 0, stream>>>(in, V, stride, inv_t, inv_t_rows, st);
  if (p.top_p < 1.f) {
    const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(p.top_p) * kMassOne);
    for (int shift = 24; shift >= 0; shift -= 8)
      mass_pass_kernel<<<grid, kFast, 0, stream>>>(in, V, stride, inv_t, inv_t_rows, shift, limit, st);
  }
  CUDA_CHECK(cudaGetLastError());
  return st;
}

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("head: ") + what);
}

void check_rows(const void* p, int rows, int V, std::int64_t stride) {
  require(p != nullptr && rows >= 0 && V > 0 && stride >= V, "bad logits/probs arguments");
}

}  // namespace

void argmax(const float* logits, int rows, int V, std::int64_t stride, std::int32_t* out, cudaStream_t stream) {
  check_rows(logits, rows, V, stride);
  if (rows == 0) return;
  if (rows <= kFastRows)
    launch_select<Score::Logit>(logits, rows, V, stride, 1.f, 0, 0, 0, out, stream);
  else
    argmax_kernel<<<rows, kBlock, 0, stream>>>(logits, V, stride, out);
  CUDA_CHECK(cudaGetLastError());
}

void sampling_probs(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params,
                    float* probs, cudaStream_t stream) {
  check_rows(logits, rows, V, stride);
  require(params.temperature > 0.f || params.live_temp != nullptr, "sampling_probs needs temperature > 0");
  if (rows == 0) return;
  const float inv_t = params.temperature > 0.f ? (1.0f / params.temperature) : 1.0f;
  if (rows <= kFastRows) {
    const float* inv_t_rows = launch_dyn_temp(logits, rows, V, stride, params, 1, stream);
    if (plain_sampling(params, V)) {
      launch_softmax(logits, rows, V, stride, inv_t, inv_t_rows, probs, stream);
      return;
    }
    TruncState* st = launch_truncation(logits, rows, V, stride, inv_t, inv_t_rows, params, 1, stream);
    const dim3 grid(kParts, rows);
    if (params.top_p < 1.f) trunc_kept_kernel<<<grid, kFast, 0, stream>>>(logits, V, stride, inv_t, inv_t_rows, st);
    trunc_write_kernel<<<grid, kFast, 0, stream>>>(logits, V, stride, inv_t, inv_t_rows, st, probs);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  dist_kernel<1><<<rows, kBlock, 0, stream>>>(logits, V, stride, inv_t, params.top_k, params.top_p, 0ull, 0ull,
                                              nullptr, probs, params.live_temp, params.dyn_temp, params.eff_temp_out);
  CUDA_CHECK(cudaGetLastError());
}

void sample(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params, SamplerRng& rng,
            std::int32_t* out, cudaStream_t stream) {
  check_rows(logits, rows, V, stride);
  if (rows == 0) return;
  if (params.temperature <= 0.f && params.live_temp == nullptr) {
    argmax(logits, rows, V, stride, out, stream);
    return;
  }
  const float inv_t = params.temperature > 0.f ? (1.0f / params.temperature) : 1.0f;
  if (rows <= kFastRows) {
    const float* inv_t_rows = launch_dyn_temp(logits, rows, V, stride, params, 0, stream);
    if (plain_sampling(params, V)) {
      launch_select<Score::GumbelLogit>(logits, rows, V, stride, inv_t, rng.seed, rng.counter++, 1, out, stream,
                                        nullptr, inv_t_rows);
      return;
    }
    const TruncState* st = launch_truncation(logits, rows, V, stride, inv_t, inv_t_rows, params, 0, stream);
    const auto* thr = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const char*>(st) + offsetof(TruncState, thr));
    launch_select<Score::GumbelLogit>(logits, rows, V, stride, inv_t, rng.seed, rng.counter++, 1, out, stream, thr,
                                      inv_t_rows);
    return;
  }
  dist_kernel<0><<<rows, kBlock, 0, stream>>>(logits, V, stride, inv_t, params.top_k, params.top_p, rng.seed,
                                              rng.counter++, out, nullptr, params.live_temp, params.dyn_temp,
                                              params.eff_temp_out);
  CUDA_CHECK(cudaGetLastError());
}

void sample_from_probs(const float* probs, int rows, int V, std::int64_t stride, SamplerRng& rng, std::int32_t* out,
                       cudaStream_t stream) {
  check_rows(probs, rows, V, stride);
  if (rows == 0) return;
  if (rows <= kFastRows)
    launch_select<Score::GumbelProb>(probs, rows, V, stride, 1.f, rng.seed, rng.counter++, 2, out, stream);
  else
    multinomial_kernel<<<rows, kBlock, 0, stream>>>(probs, V, stride, rng.seed, rng.counter++, out);
  CUDA_CHECK(cudaGetLastError());
}

constexpr int kMaxPenaltyHistory = 1024;

__global__ void apply_penalties_kernel(float* __restrict__ logits, int V, const std::int32_t* __restrict__ history,
                                       int n, float rep_pen, float freq_pen, float pres_pen) {
  __shared__ std::int32_t s_hist[kMaxPenaltyHistory];
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    s_hist[i] = history[i];
  }
  __syncthreads();

  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const std::int32_t tok = s_hist[i];
    if (tok < 0 || tok >= V) continue;
    // Only the first occurrence of `tok` updates logits[tok] -> zero races, exact counts.
    bool first = true;
    for (int j = 0; j < i; ++j) {
      if (s_hist[j] == tok) {
        first = false;
        break;
      }
    }
    if (!first) continue;
    int count = 1;
    for (int j = i + 1; j < n; ++j) {
      if (s_hist[j] == tok) ++count;
    }
    float l = logits[tok];
    if (rep_pen != 1.0f && rep_pen > 0.0f) {
      l = (l > 0.0f) ? (l / rep_pen) : (l * rep_pen);
    }
    if (pres_pen != 0.0f) l -= pres_pen;
    if (freq_pen != 0.0f) l -= freq_pen * static_cast<float>(count);
    logits[tok] = l;
  }
}

__global__ void apply_logit_bias_kernel(float* __restrict__ logits, int V, const std::int32_t* __restrict__ ids,
                                        const float* __restrict__ vals, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const std::int32_t id = ids[i];
  if (id >= 0 && id < V) logits[id] += vals[i];
}

__device__ __forceinline__ void ink_top2_push(float& a1, float& a2, float v) {
  if (v > a1) {
    a2 = a1;
    a1 = v;
  } else if (v > a2) {
    a2 = v;
  }
}

__global__ void __launch_bounds__(256)
    logit_stats_row_kernel(const float* __restrict__ logits, int V, std::int32_t selected_token,
                           float* __restrict__ out5) {
  float m1 = -CUDART_INF_F;
  float m2 = -CUDART_INF_F;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = logits[i];
    if (isfinite(v)) ink_top2_push(m1, m2, v);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float b1 = __shfl_down_sync(0xffffffffu, m1, off);
    const float b2 = __shfl_down_sync(0xffffffffu, m2, off);
    ink_top2_push(m1, m2, b1);
    ink_top2_push(m1, m2, b2);
  }
  __shared__ float sm1[8], sm2[8];
  if ((threadIdx.x & 31) == 0) {
    sm1[threadIdx.x >> 5] = m1;
    sm2[threadIdx.x >> 5] = m2;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float g1 = -CUDART_INF_F, g2 = -CUDART_INF_F;
    for (int w = 0; w < 8; ++w) {
      ink_top2_push(g1, g2, sm1[w]);
      ink_top2_push(g1, g2, sm2[w]);
    }
    sm1[0] = g1;
    sm2[0] = g2;
  }
  __syncthreads();

  const float gm1 = sm1[0];
  const float gm2 = sm2[0];
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  if (isfinite(gm1)) {
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
      const float v = logits[i];
      if (!isfinite(v)) continue;
      const double d = static_cast<double>(v - gm1);
      if (d < -40.0) continue;
      const double e = exp(d);
      s0 += e;
      s1 += e * d;
      s2 += e * d * d;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, off);
    s1 += __shfl_down_sync(0xffffffffu, s1, off);
    s2 += __shfl_down_sync(0xffffffffu, s2, off);
  }
  __shared__ double ss0[8], ss1[8], ss2[8];
  if ((threadIdx.x & 31) == 0) {
    ss0[threadIdx.x >> 5] = s0;
    ss1[threadIdx.x >> 5] = s1;
    ss2[threadIdx.x >> 5] = s2;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
    for (int w = 0; w < 8; ++w) {
      t0 += ss0[w];
      t1 += ss1[w];
      t2 += ss2[w];
    }
    if (t0 > 0.0 && isfinite(gm1)) {
      const double inv_s0 = 1.0 / t0;
      const double mu_d = t1 * inv_s0;
      const float H = static_cast<float>(fmax(0.0, log(t0) - mu_d));
      const float Vent = static_cast<float>(fmax(0.0, t2 * inv_s0 - mu_d * mu_d));
      const float p1 = static_cast<float>(fmin(1.0, fmax(0.0, inv_s0)));
      const float p2 = isfinite(gm2)
                           ? static_cast<float>(fmin(1.0, fmax(0.0, exp(static_cast<double>(gm2 - gm1)) * inv_s0)))
                           : 0.0f;
      const float margin = fminf(1.0f, fmaxf(0.0f, p1 - p2));
      float sel_p = CUDART_NAN_F;
      if (selected_token >= 0 && selected_token < V) {
        const float vs = logits[selected_token];
        if (isfinite(vs)) {
          const double ds = static_cast<double>(vs - gm1);
          sel_p = static_cast<float>((ds < -60.0) ? 0.0 : fmin(1.0, fmax(0.0, exp(ds) * inv_s0)));
        }
      }
      out5[0] = H;
      out5[1] = p1;
      out5[2] = margin;
      out5[3] = Vent;
      out5[4] = sel_p;
    } else {
      out5[0] = CUDART_NAN_F;
      out5[1] = CUDART_NAN_F;
      out5[2] = CUDART_NAN_F;
      out5[3] = CUDART_NAN_F;
      out5[4] = CUDART_NAN_F;
    }
  }
}

void uniform(int n, SamplerRng& rng, float* out, cudaStream_t stream) {
  require(n >= 0 && (n == 0 || out != nullptr), "bad uniform arguments");
  if (n == 0) return;
  uniform_kernel<<<(n + 255) / 256, 256, 0, stream>>>(n, rng.seed, rng.counter++, out);
  CUDA_CHECK(cudaGetLastError());
}

void apply_penalties(float* logits, int V, const std::int32_t* history, int history_len, float repetition_penalty,
                     float frequency_penalty, float presence_penalty, cudaStream_t stream) {
  if (!logits || V <= 0 || !history || history_len <= 0) return;
  if (repetition_penalty == 1.0f && frequency_penalty == 0.0f && presence_penalty == 0.0f) return;
  const int n = history_len > kMaxPenaltyHistory ? kMaxPenaltyHistory : history_len;
  const std::int32_t* tail = history + (history_len - n);
  apply_penalties_kernel<<<1, 256, 0, stream>>>(logits, V, tail, n, repetition_penalty, frequency_penalty,
                                                presence_penalty);
  CUDA_CHECK(cudaGetLastError());
}

void apply_logit_bias(float* logits, int V, const std::int32_t* ids, const float* vals, int count,
                      cudaStream_t stream) {
  if (!logits || V <= 0 || !ids || !vals || count <= 0) return;
  apply_logit_bias_kernel<<<(count + 255) / 256, 256, 0, stream>>>(logits, V, ids, vals, count);
  CUDA_CHECK(cudaGetLastError());
}

void logit_stats_row(const float* logits, int V, std::int32_t selected_token, float* out_stats5_dev,
                     cudaStream_t stream) {
  if (!logits || V <= 0 || !out_stats5_dev) return;
  logit_stats_row_kernel<<<1, 256, 0, stream>>>(logits, V, selected_token, out_stats5_dev);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::head
