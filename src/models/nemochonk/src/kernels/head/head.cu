#include "kernels/head/head.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <numeric>

#include "kernels/common/dense.cuh"

namespace lechaton::kernels {

namespace {

// Two-stage fast GPU argmax (stage 1: 256 blocks -> partial maxes, stage 2: 1 block -> final id).
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits, float* __restrict__ block_vals,
    std::int32_t* __restrict__ block_ids, int vocab_size) {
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

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals, const std::int32_t* __restrict__ block_ids,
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

void compute_filtered_probs(
    const float* logits, int vocab_size, const SamplingParams& params,
    std::vector<std::pair<float, std::int32_t>>& kept, float& out_entropy) {
  const float inv_t = 1.0f / std::max(params.temperature, 1e-6f);
  float max_l = -FLT_MAX;
  for (int i = 0; i < vocab_size; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }

  // First pass: softmax sum + max probability for min_p threshold!
  // Using log-space threshold avoids sorting all 262,144 entries when min_p > 0!
  double sum_exp = 0.0;
  for (int i = 0; i < vocab_size; ++i) {
    sum_exp += std::exp(static_cast<double>((logits[i] - max_l) * inv_t));
  }
  const double inv_sum = 1.0 / std::max(sum_exp, 1e-30);

  double ent = 0.0;
  const double max_prob = inv_sum;  // exp(0) / sum_exp
  const double min_prob_thresh = (params.min_p > 0.0f) ? (params.min_p * max_prob) : 0.0;

  kept.clear();
  kept.reserve(256);
  for (int i = 0; i < vocab_size; ++i) {
    const double p = std::exp(static_cast<double>((logits[i] - max_l) * inv_t)) * inv_sum;
    if (p > 1e-12) ent -= p * std::log(p);
    if (p >= min_prob_thresh) {
      kept.emplace_back(static_cast<float>(p), i);
    }
  }
  out_entropy = static_cast<float>(ent);

  if (kept.empty()) {
    int best = static_cast<int>(std::max_element(logits, logits + vocab_size) - logits);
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

void launch_lm_head_bf16_f32(
    const __nv_bfloat16* lm_head, const float* hidden, float* logits,
    int T, int vocab_size, int H, cudaStream_t stream) {
  launch_bf16_matvec_f32(lm_head, hidden, logits, T, vocab_size, H, stream);
}

void launch_argmax_f32(
    const float* logits, std::int32_t* out_token_id, int vocab_size, cudaStream_t stream) {
  // Small static scratch allocated lazily per device (256 * 8 bytes = 2 KiB)
  static thread_local float* s_vals = nullptr;
  static thread_local std::int32_t* s_ids = nullptr;
  constexpr int kBlocks = 256;
  if (!s_vals) {
    cudaMalloc(&s_vals, kBlocks * sizeof(float));
    cudaMalloc(&s_ids, kBlocks * sizeof(std::int32_t));
  }
  argmax_stage1_kernel<<<kBlocks, 256, 0, stream>>>(logits, s_vals, s_ids, vocab_size);
  argmax_stage2_kernel<<<1, 256, 0, stream>>>(s_vals, s_ids, out_token_id, kBlocks);
}

SampleResult sample_logits_host_f32(
    const float* logits, int vocab_size, const SamplingParams& params, std::mt19937_64& rng) {
  SampleResult res;
  if (params.temperature <= 0.0f) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
      if (logits[i] > best_v) {
        best_v = logits[i];
        best = i;
      }
    }
    res.token_id = best;
    res.prob = 1.0f;
    res.entropy = 0.0f;
    return res;
  }

  std::vector<std::pair<float, std::int32_t>> kept;
  compute_filtered_probs(logits, vocab_size, params, kept, res.entropy);

  std::uniform_real_distribution<double> uni(0.0, 1.0);
  const double u = uni(rng);
  double cum = 0.0;
  for (const auto& [p, id] : kept) {
    cum += p;
    if (u <= cum) {
      res.token_id = id;
      res.prob = p;
      return res;
    }
  }
  res.token_id = kept.back().second;
  res.prob = kept.back().first;
  return res;
}

std::vector<std::int32_t> verify_speculative_lossless_f32(
    const std::int32_t* draft_ids, const float* draft_probs, const float* target_logits,
    int K, int vocab_size, const SamplingParams& params, std::mt19937_64& rng) {
  std::vector<std::int32_t> accepted;
  accepted.reserve(static_cast<std::size_t>(K + 1));

  if (params.temperature <= 0.0f) {
    for (int i = 0; i < K; ++i) {
      const float* tl = target_logits + static_cast<std::size_t>(i) * vocab_size;
      const auto r = sample_logits_host_f32(tl, vocab_size, params, rng);
      if (r.token_id == draft_ids[i]) {
        accepted.push_back(draft_ids[i]);
      } else {
        accepted.push_back(r.token_id);
        return accepted;
      }
    }
    // All K accepted -> bonus token from position K
    const float* tl = target_logits + static_cast<std::size_t>(K) * vocab_size;
    accepted.push_back(sample_logits_host_f32(tl, vocab_size, params, rng).token_id);
    return accepted;
  }

  // Exact point-mass rejection sampling for T > 0 (provably lossless for any draft token d!):
  //   Accept d with probability p(d); on reject, resample from p(x | x != d).
  //   Proof: P(emit d) = p(d); P(emit x != d) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x).
  (void)draft_probs;
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  std::vector<std::pair<float, std::int32_t>> kept;
  float ent = 0.0f;

  for (int i = 0; i < K; ++i) {
    const float* tl = target_logits + static_cast<std::size_t>(i) * vocab_size;
    compute_filtered_probs(tl, vocab_size, params, kept, ent);
    const std::int32_t d_id = draft_ids[i];

    float p_d = 0.0f;
    for (const auto& [p, id] : kept) {
      if (id == d_id) {
        p_d = p;
        break;
      }
    }
    if (uni(rng) < static_cast<double>(p_d)) {
      accepted.push_back(d_id);
    } else {
      double rem_sum = 0.0;
      for (auto& [p, id] : kept) {
        if (id == d_id) p = 0.0f;
        rem_sum += p;
      }
      if (rem_sum <= 1e-15) {
        accepted.push_back(d_id);
      } else {
        const double u = uni(rng) * rem_sum;
        double cum = 0.0;
        std::int32_t chosen = kept.back().second;
        for (const auto& [p, id] : kept) {
          cum += p;
          if (u <= cum) {
            chosen = id;
            break;
          }
        }
        accepted.push_back(chosen);
      }
      return accepted;
    }
  }

  // All K accepted -> sample bonus token from position K!
  const float* tl = target_logits + static_cast<std::size_t>(K) * vocab_size;
  accepted.push_back(sample_logits_host_f32(tl, vocab_size, params, rng).token_id);
  return accepted;
}

}  // namespace lechaton::kernels
