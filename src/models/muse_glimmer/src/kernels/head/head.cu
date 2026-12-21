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

void compute_filtered_probs(const float* logits, int vocab_size, const SamplingParams& params,
                            std::vector<std::pair<float, std::int32_t>>& kept,
                            float& out_entropy) {
  const float inv_t = 1.0f / std::max(params.temperature, 1e-6f);
  float max_l = -FLT_MAX;
  for (int i = 0; i < vocab_size; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }

  double sum_exp = 0.0;
  for (int i = 0; i < vocab_size; ++i) {
    sum_exp += std::exp(static_cast<double>((logits[i] - max_l) * inv_t));
  }
  const double inv_sum = 1.0 / std::max(sum_exp, 1e-30);
  const double min_prob_thresh = (params.min_p > 0.0f) ? (params.min_p * inv_sum) : 0.0;

  double ent = 0.0;
  kept.clear();
  kept.reserve(256);
  // Also skip negligible tail < 1e-9 when top_k or top_p will cut anyway
  const double floor_thresh = std::max(min_prob_thresh, 1e-10);
  for (int i = 0; i < vocab_size; ++i) {
    const double p = std::exp(static_cast<double>((logits[i] - max_l) * inv_t)) * inv_sum;
    if (p > 1e-12) ent -= p * std::log(p);
    if (p >= floor_thresh) {
      kept.emplace_back(static_cast<float>(p), i);
    }
  }
  out_entropy = static_cast<float>(ent);

  if (kept.empty()) {
    const int best = static_cast<int>(std::max_element(logits, logits + vocab_size) - logits);
    kept.emplace_back(1.0f, best);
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
