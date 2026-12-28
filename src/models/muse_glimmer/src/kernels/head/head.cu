#include "kernels/head/head.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <unordered_map>

namespace mask::kernels {
namespace {

__global__ void argmax_stage1_kernel(const float* __restrict__ logits,
                                     float* __restrict__ block_vals,
                                     std::int32_t* __restrict__ block_ids,
                                     int vocab_size) {
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
  int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;

  float best_v = -FLT_MAX;
  std::int32_t best_i = 0;
  for (; idx < vocab_size; idx += stride) {
    const float v = logits[idx];
    if (v > best_v) {
      best_v = v;
      best_i = idx;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const std::int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float sm_v[8];
  __shared__ std::int32_t sm_i[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float gv = -FLT_MAX;
    std::int32_t gi = 0;
    for (int w = 0; w < 8; ++w) {
      if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) {
        gv = sm_v[w];
        gi = sm_i[w];
      }
    }
    block_vals[blockIdx.x] = gv;
    block_ids[blockIdx.x] = gi;
  }
}

__global__ void argmax_stage2_kernel(const float* __restrict__ block_vals,
                                     const std::int32_t* __restrict__ block_ids,
                                     std::int32_t* __restrict__ out_id, int n_blocks) {
  const int tid = static_cast<int>(threadIdx.x);
  float best_v = (tid < n_blocks) ? block_vals[tid] : -FLT_MAX;
  std::int32_t best_i = (tid < n_blocks) ? block_ids[tid] : 0;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const std::int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float sm_v[8];
  __shared__ std::int32_t sm_i[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float gv = -FLT_MAX;
    std::int32_t gi = 0;
    for (int w = 0; w < 8; ++w) {
      if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) {
        gv = sm_v[w];
        gi = sm_i[w];
      }
    }
    *out_id = gi;
  }
}

__global__ void __launch_bounds__(1024) extract_topk_stats_batch_kernel(
    const float* __restrict__ logits, int vocab_size, float inv_t, int top_k,
    GpuRowTopK* __restrict__ out_rows) {
  constexpr int kMaxCand = 2048;
  __shared__ float sm_max[32];
  __shared__ std::int32_t sm_maxi[32];
  __shared__ double sm_se[32];
  __shared__ double sm_sxe[32];
  __shared__ std::uint32_t sm_hist[257];
  __shared__ float sm_cand_v[kMaxCand];
  __shared__ std::int32_t sm_cand_i[kMaxCand];
  __shared__ float sm_max_l;
  __shared__ std::int32_t sm_max_i;
  __shared__ std::int32_t sm_cut_bin;
  __shared__ std::uint32_t sm_cand_cnt;
  __shared__ std::int32_t sm_overflow;
  __shared__ std::int32_t sm_slot[32];

  const int row_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<std::size_t>(row_idx) * vocab_size;

  // Pass 1: Exact max_l + argmax
  float best_v = -FLT_MAX;
  std::int32_t best_i = 0;
  for (int i = tid; i < vocab_size; i += 1024) {
    const float v = row[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const std::int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    sm_max[warp] = best_v;
    sm_maxi[warp] = best_i;
  }
  if (tid < 257) sm_hist[tid] = 0u;
  __syncthreads();

  if (tid == 0) {
    float gv = -FLT_MAX;
    std::int32_t gi = 0;
    for (int w = 0; w < 32; ++w) {
      if (sm_max[w] > gv || (sm_max[w] == gv && sm_maxi[w] < gi)) {
        gv = sm_max[w];
        gi = sm_maxi[w];
      }
    }
    sm_max_l = gv;
    sm_max_i = gi;
    sm_cand_cnt = 0u;
    sm_overflow = 0;
  }
  __syncthreads();

  const float max_l = sm_max_l;
  const float span = fmaxf(30.0f / inv_t, 1e-4f);
  const float bin_scale = 255.0f / span;
  const float lo_thresh = max_l - span;

  // Pass 2: Exact FP64 sum_exp, sum_x_exp + 256-bin histogram over active window x >= -30
  double se = 0.0;
  double sxe = 0.0;
  for (int i = tid; i < vocab_size; i += 1024) {
    const float v = row[i];
    const double x = static_cast<double>(v - max_l) * static_cast<double>(inv_t);
    if (x >= -30.0) {
      const double e = exp(x);
      se += e;
      sxe += x * e;
    }
    if (v >= lo_thresh) {
      int b = static_cast<int>((max_l - v) * bin_scale);
      b = max(0, min(255, b));
      atomicAdd(&sm_hist[b], 1u);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    se += __shfl_down_sync(0xffffffffu, se, off);
    sxe += __shfl_down_sync(0xffffffffu, sxe, off);
  }
  if (lane == 0) {
    sm_se[warp] = se;
    sm_sxe[warp] = sxe;
  }
  __syncthreads();

  if (tid == 0) {
    double gse = 0.0, gsxe = 0.0;
    for (int w = 0; w < 32; ++w) {
      gse += sm_se[w];
      gsxe += sm_sxe[w];
    }
    out_rows[row_idx].max_l = max_l;
    out_rows[row_idx].max_id = sm_max_i;
    out_rows[row_idx].sum_exp = gse;
    out_rows[row_idx].sum_x_exp = gsxe;

    std::uint32_t acc = 0u;
    int cut = 255;
    for (int b = 0; b < 256; ++b) {
      acc += sm_hist[b];
      if (static_cast<int>(acc) >= top_k) {
        cut = b;
        break;
      }
    }
    sm_cut_bin = cut;
    if (acc > static_cast<std::uint32_t>(kMaxCand)) {
      sm_overflow = 1;
      out_rows[row_idx].overflow = 1;
      out_rows[row_idx].count = 0;
    } else {
      out_rows[row_idx].overflow = 0;
    }
  }
  __syncthreads();
  if (sm_overflow != 0) return;

  // Pass 3: Collect all candidates in bins [0..cut_bin] into shared memory
  const int cut_bin = sm_cut_bin;
  for (int i = tid; i < vocab_size; i += 1024) {
    const float v = row[i];
    if (v >= lo_thresh) {
      int b = static_cast<int>((max_l - v) * bin_scale);
      b = max(0, min(255, b));
      if (b <= cut_bin) {
        const std::uint32_t pos = atomicAdd(&sm_cand_cnt, 1u);
        if (pos < static_cast<std::uint32_t>(kMaxCand)) {
          sm_cand_v[pos] = v;
          sm_cand_i[pos] = i;
        }
      }
    }
  }
  __syncthreads();

  const int total_cand = static_cast<int>(min(sm_cand_cnt, static_cast<std::uint32_t>(kMaxCand)));
  const int out_k = min(top_k, total_cand);
  if (tid == 0) out_rows[row_idx].count = out_k;

  // Extract exact descending top-K in shared memory (1024 threads -> <=2 iters/thread per round!)
  for (int k = 0; k < out_k; ++k) {
    float bv = -FLT_MAX;
    std::int32_t bi = 0x7FFFFFFF;
    std::int32_t bs = -1;
    for (int s = tid; s < total_cand; s += 1024) {
      const float v = sm_cand_v[s];
      const std::int32_t id = sm_cand_i[s];
      if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
        bs = s;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const std::int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      const std::int32_t os = __shfl_down_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bs = os;
      }
    }
    if (lane == 0) {
      sm_max[warp] = bv;
      sm_maxi[warp] = bi;
      sm_slot[warp] = bs;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = -FLT_MAX;
      std::int32_t gi = 0x7FFFFFFF;
      std::int32_t gs = -1;
      for (int w = 0; w < 32; ++w) {
        if (sm_max[w] > gv || (sm_max[w] == gv && sm_maxi[w] < gi)) {
          gv = sm_max[w];
          gi = sm_maxi[w];
          gs = sm_slot[w];
        }
      }
      out_rows[row_idx].vals[k] = gv;
      out_rows[row_idx].ids[k] = gi;
      if (gs >= 0) sm_cand_v[gs] = -INFINITY;
    }
    __syncthreads();
  }
}

void compute_filtered_probs(const float* logits, int vocab_size, const SamplingParams& params,
                            std::vector<std::pair<float, std::int32_t>>& kept,
                            float& out_entropy) {
  const float inv_t = 1.0f / std::max(params.temperature, 1e-6f);
  float max_l = -FLT_MAX;
  int max_i = 0;
  for (int i = 0; i < vocab_size; ++i) {
    if (logits[i] > max_l) {
      max_l = logits[i];
      max_i = i;
    }
  }

  // Single-pass exact softmax + Shannon entropy via H = ln(Z) - (sum x_i * e^{x_i}) / Z.
  // Eliminates the second 200K std::exp pass, all 200K std::log calls, and skips dead tail x < -30 (e^-30 < 1e-13).
  double sum_exp = 0.0;
  double sum_x_exp = 0.0;
  kept.clear();
  kept.reserve(256);
  for (int i = 0; i < vocab_size; ++i) {
    const double x = static_cast<double>(logits[i] - max_l) * static_cast<double>(inv_t);
    if (x < -30.0) continue;
    const double e = std::exp(x);
    sum_exp += e;
    sum_x_exp += x * e;
    if (e >= 1e-10) {
      kept.emplace_back(static_cast<float>(e), i);
    }
  }
  const double inv_sum = 1.0 / std::max(sum_exp, 1e-30);
  const double ent = std::max(0.0, std::log(std::max(sum_exp, 1e-30)) - sum_x_exp * inv_sum);
  out_entropy = static_cast<float>(ent);

  const float floor_thresh = static_cast<float>(std::max(
      (params.min_p > 0.0f) ? (params.min_p * inv_sum) : 0.0, 1e-10));
  std::size_t w = 0;
  for (std::size_t i = 0; i < kept.size(); ++i) {
    const float p = static_cast<float>(static_cast<double>(kept[i].first) * inv_sum);
    if (p >= floor_thresh) {
      kept[w++] = {p, kept[i].second};
    }
  }
  kept.resize(w);

  if (kept.empty()) {
    kept.emplace_back(1.0f, max_i);
    return;
  }

  std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
    return a.first > b.first;
  });

  if (params.top_k > 0 && static_cast<int>(kept.size()) > params.top_k) {
    kept.resize(static_cast<std::size_t>(params.top_k));
  }
  if (params.top_p < 1.0f && params.top_p > 0.0f) {
    double cum = 0.0;
    std::size_t keep_n = 0;
    for (; keep_n < kept.size(); ++keep_n) {
      cum += kept[keep_n].first;
      if (cum >= params.top_p) {
        ++keep_n;
        break;
      }
    }
    kept.resize(std::max<std::size_t>(1, keep_n));
  }

  double renorm = 0.0;
  for (const auto& kv : kept) renorm += kv.first;
  const float inv_r = static_cast<float>(1.0 / std::max(renorm, 1e-30));
  for (auto& kv : kept) kv.first *= inv_r;
}

}  // namespace

void gpu_extract_topk_stats_batch(
    const float* logits_dev, int n_rows, int vocab_size,
    float inv_t, int top_k, GpuRowTopK* out_dev, cudaStream_t stream) {
  if (n_rows <= 0 || vocab_size <= 0 || top_k <= 0) return;
  const int k = std::min(top_k, kMaxGpuTopK);
  extract_topk_stats_batch_kernel<<<static_cast<unsigned int>(n_rows), 1024, 0, stream>>>(
      logits_dev, vocab_size, inv_t, k, out_dev);
}

SpecVerifyResult verify_dflash2_from_topk_host(
    const GpuRowTopK* rows, int num_drafts,
    const std::int32_t* draft_tokens,
    const std::int32_t* cand_ids, const float* q_probs, int draft_top_k,
    const SamplingParams& params, std::mt19937_64& rng) {
  SpecVerifyResult res;
  std::uniform_real_distribution<float> udist(0.0f, 1.0f);
  const double inv_t = 1.0 / static_cast<double>(std::max(params.temperature, 1e-6f));
  std::vector<std::pair<float, std::int32_t>> kept;
  kept.reserve(kMaxGpuTopK);

  auto build_kept = [&](const GpuRowTopK& r, float& out_ent) {
    kept.clear();
    const double sum_exp = std::max(r.sum_exp, 1e-30);
    const double inv_sum = 1.0 / sum_exp;
    out_ent = static_cast<float>(std::max(0.0, std::log(sum_exp) - r.sum_x_exp * inv_sum));
    const float floor_thresh = static_cast<float>(std::max(
        (params.min_p > 0.0f) ? (params.min_p * inv_sum) : 0.0, 1e-10));
    const int n = std::min(r.count, params.top_k > 0 ? params.top_k : r.count);
    for (int j = 0; j < n; ++j) {
      const double x = static_cast<double>(r.vals[j] - r.max_l) * inv_t;
      if (x < -30.0) continue;
      const double e = std::exp(x);
      if (e < 1e-10) continue;
      const float p = static_cast<float>(e * inv_sum);
      if (p >= floor_thresh) {
        kept.emplace_back(p, r.ids[j]);
      }
    }
    if (kept.empty()) {
      kept.emplace_back(1.0f, r.max_id);
      return;
    }
    if (params.top_p < 1.0f && params.top_p > 0.0f) {
      double cum = 0.0;
      std::size_t keep_n = 0;
      for (; keep_n < kept.size(); ++keep_n) {
        cum += kept[keep_n].first;
        if (cum >= params.top_p) {
          ++keep_n;
          break;
        }
      }
      kept.resize(std::max<std::size_t>(1, keep_n));
    }
    double renorm = 0.0;
    for (const auto& kv : kept) renorm += kv.first;
    const float inv_r = static_cast<float>(1.0 / std::max(renorm, 1e-30));
    for (auto& kv : kept) kv.first *= inv_r;
  };

  for (int i = 0; i < num_drafts; ++i) {
    build_kept(rows[i], res.last_entropy);
    const std::int32_t draft_tok = draft_tokens[i];
    float p_draft = 0.0f;
    for (const auto& [p, id] : kept) {
      if (id == draft_tok) {
        p_draft = p;
        break;
      }
    }
    float q_draft = 1.0f;
    if (cand_ids && q_probs && draft_top_k > 0) {
      q_draft = 0.0f;
      for (int c = 0; c < draft_top_k; ++c) {
        if (cand_ids[i * draft_top_k + c] == draft_tok) {
          q_draft = q_probs[i * draft_top_k + c];
          break;
        }
      }
    }
    const float accept_prob =
        (q_draft > 0.0f) ? std::min(1.0f, p_draft / q_draft) : (p_draft > 0.0f ? 1.0f : 0.0f);
    if (udist(rng) <= accept_prob) {
      res.tokens.push_back(draft_tok);
      res.accepted_count++;
    } else {
      std::unordered_map<std::int32_t, float> q_map;
      if (cand_ids && q_probs && draft_top_k > 0) {
        for (int c = 0; c < draft_top_k; ++c) {
          q_map[cand_ids[i * draft_top_k + c]] += q_probs[i * draft_top_k + c];
        }
      } else {
        q_map[draft_tok] = 1.0f;
      }
      double rsum = 0.0;
      std::vector<std::pair<float, std::int32_t>> resid;
      resid.reserve(kept.size());
      for (const auto& [p, id] : kept) {
        const auto qit = q_map.find(id);
        const float qv = (qit != q_map.end()) ? qit->second : 0.0f;
        const float diff = std::max(0.0f, p - qv);
        if (diff > 0.0f) {
          resid.emplace_back(diff, id);
          rsum += diff;
        }
      }
      std::int32_t sampled = kept[0].second;
      if (rsum > 1e-12) {
        const float u = udist(rng) * static_cast<float>(rsum);
        float cdf = 0.0f;
        sampled = resid.back().second;
        for (const auto& [d, id] : resid) {
          cdf += d;
          if (u <= cdf) {
            sampled = id;
            break;
          }
        }
      }
      res.tokens.push_back(sampled);
      return res;
    }
  }

  // All drafts accepted -> sample bonus token from row `num_drafts`
  build_kept(rows[num_drafts], res.last_entropy);
  const float u = udist(rng);
  float cdf = 0.0f;
  std::int32_t bonus_tok = kept.back().second;
  for (const auto& [p, id] : kept) {
    cdf += p;
    if (u <= cdf) {
      bonus_tok = id;
      break;
    }
  }
  res.tokens.push_back(bonus_tok);
  return res;
}

void gpu_argmax_f32(const float* logits_dev, int vocab_size,
                    float* scratch_vals_256, std::int32_t* scratch_ids_256,
                    std::int32_t* out_id_dev, cudaStream_t stream) {
  constexpr int kBlocks = 256;
  argmax_stage1_kernel<<<kBlocks, 256, 0, stream>>>(logits_dev, scratch_vals_256, scratch_ids_256,
                                                    vocab_size);
  argmax_stage2_kernel<<<1, 256, 0, stream>>>(scratch_vals_256, scratch_ids_256, out_id_dev,
                                              kBlocks);
}

void apply_penalties_host(float* logits, int vocab_size,
                          const std::vector<std::int32_t>& recent_tokens,
                          const SamplingParams& params) {
  const bool need_rep = (params.repetition_penalty != 1.0f);
  const bool need_pres = (params.presence_penalty != 0.0f);
  const bool need_freq = (params.frequency_penalty != 0.0f);
  if ((!need_rep && !need_pres && !need_freq) || recent_tokens.empty()) return;

  std::unordered_map<std::int32_t, int> counts;
  counts.reserve(std::min<std::size_t>(recent_tokens.size(), 512));
  for (std::int32_t tok : recent_tokens) {
    if (tok >= 0 && tok < vocab_size) counts[tok]++;
  }
  for (const auto& [tok, cnt] : counts) {
    float& v = logits[tok];
    if (need_rep) {
      v = (v > 0.0f) ? (v / params.repetition_penalty) : (v * params.repetition_penalty);
    }
    if (need_pres) v -= params.presence_penalty;
    if (need_freq) v -= params.frequency_penalty * static_cast<float>(cnt);
  }
}

SampleResult sample_token_host(float* logits, int vocab_size,
                               const SamplingParams& params,
                               const std::vector<std::int32_t>& recent_tokens,
                               std::mt19937_64& rng) {
  apply_penalties_host(logits, vocab_size, recent_tokens, params);
  SampleResult res;
  res.eff_temp = params.temperature;

  if (params.temperature <= 1e-6f) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
      if (logits[i] > best_v) {
        best_v = logits[i];
        best = i;
      }
    }
    double sum_e = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
      if (std::isfinite(logits[i])) sum_e += std::exp(static_cast<double>(logits[i] - best_v));
    }
    res.token_id = best;
    res.entropy = 0.0f;
    res.logprob = static_cast<float>(-std::log(std::max(sum_e, 1.0)));
    return res;
  }

  std::vector<std::pair<float, std::int32_t>> kept;
  compute_filtered_probs(logits, vocab_size, params, kept, res.entropy);

  std::uniform_real_distribution<float> udist(0.0f, 1.0f);
  const float u = udist(rng);
  float cdf = 0.0f;
  res.token_id = kept.back().second;
  float chosen_p = kept.back().first;
  for (const auto& [p, id] : kept) {
    cdf += p;
    if (u <= cdf) {
      res.token_id = id;
      chosen_p = p;
      break;
    }
  }
  res.logprob = (chosen_p > 1e-12f) ? std::log(chosen_p) : -20.0f;
  return res;
}

SpecVerifyResult verify_dflash2_host(
    const float* target_logits, int num_drafts, int vocab_size,
    const std::int32_t* draft_tokens,
    const std::int32_t* cand_ids, const float* q_probs, int top_k,
    const SamplingParams& params,
    const std::vector<std::int32_t>& recent_tokens,
    std::mt19937_64& rng) {
  SpecVerifyResult res;
  std::vector<std::int32_t> history = recent_tokens;
  std::vector<float> row_buf(static_cast<std::size_t>(vocab_size));
  std::uniform_real_distribution<float> udist(0.0f, 1.0f);

  const bool greedy = (params.temperature <= 1e-6f);

  for (int i = 0; i < num_drafts; ++i) {
    std::copy_n(target_logits + static_cast<std::size_t>(i) * vocab_size, vocab_size, row_buf.data());
    apply_penalties_host(row_buf.data(), vocab_size, history, params);
    const std::int32_t draft_tok = draft_tokens[i];

    if (greedy) {
      int best = 0;
      float best_v = row_buf[0];
      for (int v = 1; v < vocab_size; ++v) {
        if (row_buf[v] > best_v) {
          best_v = row_buf[v];
          best = v;
        }
      }
      if (best == draft_tok) {
        res.tokens.push_back(draft_tok);
        history.push_back(draft_tok);
        res.accepted_count++;
      } else {
        res.tokens.push_back(best);
        return res;
      }
    } else {
      std::vector<std::pair<float, std::int32_t>> kept;
      compute_filtered_probs(row_buf.data(), vocab_size, params, kept, res.last_entropy);

      float p_draft = 0.0f;
      for (const auto& [p, id] : kept) {
        if (id == draft_tok) {
          p_draft = p;
          break;
        }
      }
      float q_draft = 1.0f;
      if (cand_ids && q_probs && top_k > 0) {
        q_draft = 0.0f;
        for (int c = 0; c < top_k; ++c) {
          if (cand_ids[i * top_k + c] == draft_tok) {
            q_draft = q_probs[i * top_k + c];
            break;
          }
        }
      }

      const float accept_prob = (q_draft > 0.0f) ? std::min(1.0f, p_draft / q_draft) : (p_draft > 0.0f ? 1.0f : 0.0f);
      if (udist(rng) <= accept_prob) {
        res.tokens.push_back(draft_tok);
        history.push_back(draft_tok);
        res.accepted_count++;
      } else {
        // Sample from residual distribution norm(max(0, p(x) - q(x)))
        std::unordered_map<std::int32_t, float> q_map;
        if (cand_ids && q_probs && top_k > 0) {
          for (int c = 0; c < top_k; ++c) {
            q_map[cand_ids[i * top_k + c]] += q_probs[i * top_k + c];
          }
        } else {
          q_map[draft_tok] = 1.0f;
        }

        double rsum = 0.0;
        std::vector<std::pair<float, std::int32_t>> resid;
        resid.reserve(kept.size());
        for (const auto& [p, id] : kept) {
          const auto qit = q_map.find(id);
          const float qv = (qit != q_map.end()) ? qit->second : 0.0f;
          const float diff = std::max(0.0f, p - qv);
          if (diff > 0.0f) {
            resid.emplace_back(diff, id);
            rsum += diff;
          }
        }
        std::int32_t sampled = kept[0].second;
        if (rsum > 1e-12) {
          const float u = udist(rng) * static_cast<float>(rsum);
          float cdf = 0.0f;
          sampled = resid.back().second;
          for (const auto& [d, id] : resid) {
            cdf += d;
            if (u <= cdf) {
              sampled = id;
              break;
            }
          }
        }
        res.tokens.push_back(sampled);
        return res;
      }
    }
  }

  // All `num_drafts` accepted! Sample the bonus token from row `num_drafts`.
  std::copy_n(target_logits + static_cast<std::size_t>(num_drafts) * vocab_size, vocab_size,
              row_buf.data());
  const auto bonus = sample_token_host(row_buf.data(), vocab_size, params, history, rng);
  res.tokens.push_back(bonus.token_id);
  res.last_entropy = bonus.entropy;
  return res;
}

}  // namespace mask::kernels
