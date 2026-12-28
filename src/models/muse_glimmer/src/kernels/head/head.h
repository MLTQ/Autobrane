#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <random>
#include <vector>

namespace mask::kernels {

struct SamplingParams {
  float temperature = 1.0f;
  float top_p = 0.95f;
  int top_k = 64;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  std::uint64_t seed = 42;
};

struct SampleResult {
  std::int32_t token_id = 0;
  float entropy = 0.0f;
  float eff_temp = 0.0f;
  float logprob = 0.0f;
};

struct SpecVerifyResult {
  // Emitted tokens: accepted_drafts (0..num_drafts) + 1 bonus/residual token.
  std::vector<std::int32_t> tokens;
  int accepted_count = 0;
  float last_entropy = 0.0f;
};

static constexpr int kMaxGpuTopK = 256;

struct GpuRowTopK {
  float max_l = -1e30f;
  std::int32_t max_id = 0;
  std::int32_t count = 0;
  std::int32_t overflow = 0;  // non-zero => host fallback to full logits
  double sum_exp = 0.0;
  double sum_x_exp = 0.0;
  float vals[kMaxGpuTopK];
  std::int32_t ids[kMaxGpuTopK];
};

// GPU exact top-K + FP64 softmax partition/entropy stats for up to 16 rows in ~50 us
// (replaces 12.93 MB logit D2H + 15-24 ms single-threaded CPU exp/sort in stochastic verify!).
void gpu_extract_topk_stats_batch(
    const float* logits_dev, int n_rows, int vocab_size,
    float inv_t, int top_k, GpuRowTopK* out_dev, cudaStream_t stream);

// Exact Leviathan/Chen stochastic DFlash2 verifier consuming GPU-extracted top-K rows (zero quality loss!).
SpecVerifyResult verify_dflash2_from_topk_host(
    const GpuRowTopK* rows, int num_drafts,
    const std::int32_t* draft_tokens,
    const std::int32_t* cand_ids, const float* q_probs, int draft_top_k,
    const SamplingParams& params, std::mt19937_64& rng);

// Fast two-stage GPU argmax over FP32 logits [vocab_size].
void gpu_argmax_f32(const float* logits_dev, int vocab_size,
                    float* scratch_vals_256, std::int32_t* scratch_ids_256,
                    std::int32_t* out_id_dev, cudaStream_t stream);

// Apply repetition/presence/frequency penalties in-place on host logits.
void apply_penalties_host(float* logits, int vocab_size,
                          const std::vector<std::int32_t>& recent_tokens,
                          const SamplingParams& params);

// Sample a single token from host FP32 logits (with optional penalties, temp/top_k/top_p/min_p).
SampleResult sample_token_host(float* logits, int vocab_size,
                               const SamplingParams& params,
                               const std::vector<std::int32_t>& recent_tokens,
                               std::mt19937_64& rng);

// Exact mathematically lossless verification for DFlash2 drafted tokens:
//   target_logits: [num_drafts + 1, vocab_size] FP32 (row 0 predicts draft[0], ..., row num_drafts predicts bonus)
//   draft_tokens:  [num_drafts]
//   cand_ids:      [num_drafts * top_k] (optional; if null or greedy, uses point-mass q(draft)=1)
//   q_probs:       [num_drafts * top_k] (draft proposal distribution over candidate set)
// Satisfies exact Leviathan et al. / Chen et al. rejection sampling:
//   accept draft[i] with prob min(1, p(draft[i]) / q(draft[i]));
//   on first reject, sample from norm(max(0, p - q));
//   if all accepted, sample bonus token from p[num_drafts].
SpecVerifyResult verify_dflash2_host(
    const float* target_logits, int num_drafts, int vocab_size,
    const std::int32_t* draft_tokens,
    const std::int32_t* cand_ids, const float* q_probs, int top_k,
    const SamplingParams& params,
    const std::vector<std::int32_t>& recent_tokens,
    std::mt19937_64& rng);

}  // namespace mask::kernels
