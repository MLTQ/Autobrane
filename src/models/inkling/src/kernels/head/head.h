// Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for ingine.
// Token selection over FP32 logits rows (vocabulary 200058): greedy argmax and engine.Engine's sampling
// (temperature, top-k, top-p, then a multinomial draw), plus the distribution and random draws the
// speculative acceptance (engine._accept) needs.
//
// Semantics (engine._probs): z = logits * (1 / temperature) (torch divides by a scalar via its reciprocal);
// top-k (k in [1, V)) keeps z >= the k-th largest z (ties kept, as masked_fill(logits < kth)); p = softmax(z);
// top-p (< 1) sorts p descending and drops every token whose exclusive cumulative probability exceeds top_p,
// then renormalises. Tokens tied with the last kept one are kept too (torch's unstable sort may split such
// ties; float ties at the boundary are the only difference). Draws use a counter-based RNG: a pure
// function of (seed, counter, row, index), so a seeded request is reproducible and graph replay is safe;
// every launcher that draws randomness uses rng.counter and then increments it.
//
// No workspace, no host synchronisation; all outputs are device memory on `stream`. Up to 8 rows, every entry
// point splits each row over 256 blocks (a few microseconds at V = 200058; top-k / top-p select their threshold
// key digit by digit, one launch per 8-bit digit, ~25 us of GPU time per row) and combines the slices through
// per-entry-point state in static device memory: calls of the same entry point must not run concurrently (one
// stream, as the Generator uses). Their draws equal the one-CTA kernels' (more than 8 rows) token for token.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ingine::kernels::head {

struct SamplerRng {
  std::uint64_t seed = 0;
  std::uint64_t counter = 0;
};

// Live 16-byte device-resident thermal envelope updated asynchronously per decode step (zero CUDA graph re-capture).
struct LiveTempState {
  float t_base = 1.0f;     // nominal temp for current phase (used directly when dyn_temp.enabled == false)
  float t_min = 0.20f;     // floor temp for confident / deterministic tokens when dyn_temp.enabled == true
  float t_max = 1.00f;     // ceiling temp for high-entropy branching tokens when dyn_temp.enabled == true
  float rep_boost = 0.0f;  // smooth additive repetition-pressure boost [0, 0.45]
};

// Per-row Entropy-Varentropy Dynamic Temperature controller (fused into GPU head reduction, 100% --spec-tree lossless).
struct DynTempConfig {
  bool enabled = false;    // true => compute per-row T_r from exact logit (entropy H_r, varentropy V_r)
  float h_lo = 0.15f;      // entropy (nats) below which T_r stays at t_min (>96% confident token)
  float h_hi = 2.50f;      // entropy (nats) at which exploration reaches full strength
  float v_thresh = 1.50f;  // varentropy (nats^2) above which heavy-tail safety damping engages
  float v_damp = 0.20f;    // damping strength for high varentropy (clamped >= 0.55)
  float max_cap = 1.25f;   // hard safety ceiling on effective temperature
};

inline float eval_dynamic_temp(float H, float Vent, const LiveTempState& st, const DynTempConfig& cfg) {
  const float boost = std::fmax(0.0f, std::fmin(st.rep_boost, 0.45f));
  if (!cfg.enabled) {
    return std::fmax(0.05f, std::fmin(st.t_base + boost, 2.0f));
  }
  const float t_lo = std::fmax(0.05f, st.t_min);
  const float t_hi = std::fmax(t_lo, st.t_max);
  const float span_h = std::fmax(1e-4f, cfg.h_hi - cfg.h_lo);
  const float e = std::fmax(0.0f, std::fmin(1.0f, (H - cfg.h_lo) / span_h));
  const float se = e * e * (3.0f - 2.0f * e);  // C1 smoothstep
  const float dv = std::fmax(0.55f, 1.0f / (1.0f + std::fmax(0.0f, cfg.v_damp) * std::fmax(0.0f, Vent - cfg.v_thresh)));
  const float cap = std::fmax(t_hi, std::fmin(cfg.max_cap, 2.0f));
  const float t = t_lo + (t_hi - t_lo) * se * dv + boost;
  return std::fmax(t_lo, std::fmin(t, std::fmin(t_hi + boost, cap)));
}

struct SamplingParams {
  float temperature = 1.0f;  // <= 0: greedy (sample() = argmax)
  int top_k = 0;             // <= 0 or >= V: disabled
  float top_p = 1.0f;        // >= 1: disabled
  const LiveTempState* live_temp = nullptr;  // optional device LiveTempState (overrides scalar temperature on GPU)
  DynTempConfig dyn_temp{};
  float* eff_temp_out = nullptr;             // optional device float[rows] diagnostic output
};

// out[r] = first index of the maximum of row r (torch.argmax). logits fp32 [rows, stride], V <= stride.
void argmax(const float* logits, int rows, int V, std::int64_t stride, std::int32_t* out, cudaStream_t stream);

// probs[r, v] = engine._probs(logits[r], params) (requires temperature > 0); probs fp32 [rows, V].
void sampling_probs(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params,
                    float* probs, cudaStream_t stream);

// out[r] = one draw from engine._probs(logits[r]) (Gumbel-max over the kept tokens); temperature <= 0: argmax.
void sample(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params,
            SamplerRng& rng, std::int32_t* out, cudaStream_t stream);

// out[r] = one draw from the non-negative weights probs[r] (torch.multinomial of the normalised row;
// an all-zero row gives 0).
void sample_from_probs(const float* probs, int rows, int V, std::int64_t stride, SamplerRng& rng,
                       std::int32_t* out, cudaStream_t stream);

// out[i] = uniform in [0, 1), i < n (24-bit resolution, like torch.rand for FP32).
void uniform(int n, SamplerRng& rng, float* out, cudaStream_t stream);

// In-place repetition / frequency / presence penalties on one logits row [V] given recent token IDs
// `history[0..history_len-1]` (device int32; capped at 1024 most recent tokens).
void apply_penalties(float* logits, int V, const std::int32_t* history, int history_len, float repetition_penalty,
                     float frequency_penalty, float presence_penalty, cudaStream_t stream);

// In-place additive sparse logit biases: logits[ids[i]] += vals[i] for i in [0, count) (distinct ids).
void apply_logit_bias(float* logits, int V, const std::int32_t* ids, const float* vals, int count, cudaStream_t stream);

// Computes exact full-vocab T=1 logit stats for a single row on GPU:
// out_stats5[0..4] = {entropy_nats, top1_prob, top2_margin, varentropy, selected_prob}.
void logit_stats_row(const float* logits, int V, std::int32_t selected_token, float* out_stats5_dev,
                     cudaStream_t stream);

}  // namespace ingine::kernels::head
