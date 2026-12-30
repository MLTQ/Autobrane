#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace qwunner::kernels {

// Per-row thermal envelope passed on device to the fused Entropy-Varentropy controller.
struct RowThermalSpec {
  float t_base = 0.65f;        // phase base temperature (0 => greedy)
  float t_min = 0.15f;         // low-entropy floor (== t_base for flat or answer-only thinking)
  float t_max = 0.65f;         // high-entropy ceiling (== t_base)
  float rep_boost = 0.0f;      // smooth repetition-pressure thermal kick (>= 0)
  float anneal_floor = 0.65f;  // target floor for optional </think> convergence annealing
  std::int32_t in_thinking = 0;
};

struct DynTempConfig {
  bool enabled = false;
  float h_lo = 0.15f;
  float h_hi = 1.80f;
  float v_damp = 0.20f;
  float think_anneal = 0.0f;         // optional </think> convergence annealing strength [0..1]
  std::int32_t close_think_id = -1;  // e.g. 248069 for Qwen4 </think>
};

// Scratch workspace size (bytes) needed by `gpu_sample_or_verify_f32` for up to `max_rows` (<= 8).
std::size_t gpu_sampler_scratch_bytes(std::int32_t max_rows);

// Fast GPU argmax over FP32 logits [vocab] -> writes winning token id to *out_id (device int32).
void argmax_f32(const float* logits, std::int32_t vocab, std::int32_t* out_id, cudaStream_t stream);

// Batched GPU argmax over FP32 logits [T, vocab] -> writes T winning token ids in 1 launch.
void argmax_f32_batch(const float* logits, std::int32_t T, std::int32_t vocab,
                      std::int32_t* out_ids, cudaStream_t stream);

// CUDA-graph-capturable Lexotomy logit bias: reads `*count_dev` on GPU (capped at `max_rules`) and
// adds `biases[i]` to `logits[t * vocab + ids[i]]` for every `t in [0, T)`.
void apply_logit_bias_f32(float* logits, std::int32_t T, std::int32_t vocab,
                          const std::int32_t* ids, const float* biases,
                          const std::int32_t* count_dev, std::int32_t max_rules,
                          cudaStream_t stream);

// Computes exact full-vocab Shannon entropy H_r, varentropy V_r, </think> probability p_close,
// and effective sampling temperature `eff_temp[r]` for `T` rows (`1 <= T <= 8`) on GPU.
// `scratch` must have at least `gpu_sampler_scratch_bytes(T)` bytes.
// `out_entropy`, `out_varentropy`, `out_p_close` are optional (may be nullptr).
void dyn_temp_stats_f32(const float* logits, std::int32_t T, std::int32_t vocab,
                        const RowThermalSpec* specs_dev, const DynTempConfig& cfg,
                        void* scratch, float* eff_temp_dev, float* out_max_dev,
                        float* out_entropy, float* out_varentropy, float* out_p_close,
                        cudaStream_t stream, float* out_stats4_dev = nullptr);

// Computes exact full-vocab T=1 logit uncertainty scalars [T, 4] = {H, top1_prob, top2_margin, V}
// on GPU using the existing sampler scratch buffer (used by fast greedy tap telemetry).
void gpu_logit_stats_f32(const float* logits, std::int32_t T, std::int32_t vocab,
                         void* scratch, float* out_stats4_dev, cudaStream_t stream);

// Fused GPU penalty + dynamic-temp + exact Top-K/Top-P sampler & lossless point-mass spec verifier.
// - `logits` [T, vocab] is modified in-place if penalties are active (recent_count > 0).
// - `recent_ids` [recent_count] + optional `batch_toks` [T] (for causal per-row penalty counts in
//   verify batches: row r sees recent_ids + batch_toks[0..r]).
// - `draft_ids` [T]: if `draft_ids[r] >= 0`, performs 100% lossless point-mass rejection sampling
//   against `draft_ids[r]` (accepts with exact target prob p(d), else draws from exact residual
//   p(x != d)/(1 - p(d))); if `draft_ids[r] < 0`, samples directly from target distribution.
// - Outputs `out_tokens[T]` (accepted draft or sampled/residual token) and `out_accepted[T]` (0/1).
// - `out_eff_temp` [T] optional device buffer receiving effective temperature per row.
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
                              float spec_relaxed_tau = 0.0f,
                              float spec_relaxed_entropy = 0.6f,
                              float* out_stats4_dev = nullptr);

// Host-side top-k / top-p / temperature / penalty sampler (kept as reference / CPU fallback).
std::int32_t sample_logits_host(std::span<float> logits, float temperature, float top_p,
                                std::int32_t top_k, std::span<const std::int32_t> recent_tokens,
                                float repetition_penalty, float frequency_penalty,
                                float presence_penalty, std::uint64_t& rng_state);

}  // namespace qwunner::kernels
