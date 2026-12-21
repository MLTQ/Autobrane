#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <random>
#include <vector>

namespace lechaton::kernels {

struct SamplingParams {
  // Mistral 5 recommended defaults: temperature=1.0, top_p=1.0, min_p=0.005
  float temperature = 1.0f;
  float top_p = 1.0f;
  float min_p = 0.005f;
  int top_k = 0;
  float repeat_penalty = 1.0f;
  std::uint64_t seed = 42;
  // Continuous auto-think / thinking-budget control (-1 = unlimited, 0 = ban think_open_id, >0 = force think_close_id)
  int max_think_tokens = -1;
  std::int32_t think_open_id = 34;
  std::int32_t think_close_id = 35;
  bool start_in_thinking = false;
};

struct SampleResult {
  std::int32_t token_id = 0;
  float prob = 0.0f;
  float entropy = 0.0f;
};

// FP32 output logits (`unemb_logits_in_fp32 = true`):
//   logits[t, v] = sum_k BF16(lm_head[v, k]) * h[t, k]
void launch_lm_head_bf16_f32(
    const __nv_bfloat16* lm_head, const float* hidden, float* logits,
    int T, int vocab_size, int H, cudaStream_t stream = nullptr);

// Fast GPU argmax over `[vocab_size]` FP32 logits (for greedy T=0 decode with zero full-vocab D2H!)
void launch_argmax_f32(
    const float* logits, std::int32_t* out_token_id, int vocab_size, cudaStream_t stream = nullptr);

// Exact temperature + min_p + top_k + top_p sampling on host FP32 logits (returns token + entropy).
SampleResult sample_logits_host_f32(
    const float* logits, int vocab_size, const SamplingParams& params, std::mt19937_64& rng);

// Lossless speculative rejection verification for native 3-step MTP:
// Given `K` drafted tokens `draft_ids[0..K-1]`, their draft probabilities `draft_probs[0..K-1]`,
// and `K+1` target logit vectors `target_logits[0..K]` (each of length `vocab_size`),
// returns the accepted prefix tokens plus 1 bonus/resampled token (exact target distribution at any T >= 0!).
std::vector<std::int32_t> verify_speculative_lossless_f32(
    const std::int32_t* draft_ids,
    const float* draft_probs,   // nullptr if greedy
    const float* target_logits, // [(K+1) * vocab_size]
    int K, int vocab_size,
    const SamplingParams& params,
    std::mt19937_64& rng);

}  // namespace lechaton::kernels
