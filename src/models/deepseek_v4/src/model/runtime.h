#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cache/expert_cache.h"
#include "core/cuda_check.h"
#include "kernels/engram/engram.h"
#include "kernels/moe/moe.h"
#include "model/dspark.h"
#include "model/rs_lens.h"
#include "model/spine_weights.h"
#include "model/tap_stream.h"
#include "whalord/cache.h"
#include "whalord/config.h"
#include "whalord/interp.h"

namespace whalord {

struct RuntimeOptions {
  int device_id = 0;
  int dspark_device_id = -1;        // -1 = same as device_id; >=0 = dedicated secondary GPU (e.g. sidecar GPU!)
  bool kv_sidecar = false;          // Offload INT8 compressed KV + Indexer K/scoring/gather to secondary GPU!
  int kv_device_id = -1;            // -1 = auto-pick secondary GPU when kv_sidecar=true (e.g. sidecar GPU!)
  bool enable_sidecar_l1 = false;   // Tier 1B Remote L1 Expert Co-Processor on secondary GPU (parallel Cold-RTR!)
  std::size_t sidecar_l1_bytes = 0; // 0 = auto-size from free VRAM on secondary GPU (preserving 1M INT8 KV headroom!)
  std::size_t max_ctx = 1048576;    // Native 1M YaRN context (lazy-growing INT8 KV starts at 13 MiB -> 1.62 GiB @ 1M!)
  std::size_t l1_vram_bytes = 14ULL * 1024ULL * 1024ULL * 1024ULL;
  std::size_t l2_ram_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  float sticky_router_bias = 0.0f;  // 0.0 = stock exact routing; >0 = cache-friendly sticky bias
  float l3_miss_gate = 0.0f;        // 0.0 = exact stock; >0 = substitute L3-miss experts with share < gate
  int max_l3_per_layer = -1;        // -1 = unlimited exact stock; 0 = ZERO-NVME TURBO; 1..5 = cap L3 misses/layer
  bool enable_lookahead = false;    // Optional pre-attention async NVMe lookahead (off by default to avoid over-read)
  bool enable_engram = true;
  bool enable_dspark = false;       // Load 4.12 GB DSpark block-5 speculative drafter
  std::string dspark_path;          // Defaults to <model_dir>/dspark/dspark_rtr2.safetensors
  float dspark_min_conf = 0.0f;     // Confidence threshold to prune low-prob tail drafts (0 = verify all 5)
  int dspark_max_draft = 5;         // Max drafts to verify (1..5)
  bool profile_hot_experts = true;

  // Interpretability & Live Telemetry
  std::string tap_socket;           // Optional AF_UNIX SOCK_DGRAM socket (e.g. /tmp/whalord-taps.sock)
  int tap_count = 8;                // Live ITAP layer taps (default 8: L4,L9,L14,L19,L24,L29,L34,Final; supports 4..40)
  bool neuron_lens = false;         // Enable Neuron Lens / R-Lens / S-Lens mode
  std::string rs_lens_path;         // Optional pre-fitted R/S-lens .safetensors pack

  // Persistent Disk KV Prefix Cache (~40 MB per 20K-token Hermes System+Tools prefix -> ~30 ms cold restore!)
  std::string kv_cache_dir;                                            // Empty = disabled
  std::size_t kv_cache_max_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB LRU cap on disk (supports 4K..512K ladder)
};

// Compute geometric static-prefix disk KV cache cutpoints in `(reuse, pin_cut]`:
//   - Powers of two (4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K) strictly inside `(reuse, pin_cut)`
//     with at least 512 tokens before `pin_cut` so mutations at any depth salvage 50-99% of prefix!
//   - Exact `pin_cut` end (when `pin_cut >= 512` and `pin_cut > reuse`).
// Never persists per-turn conversation history — strictly static System+Tools prefixes (zero per-turn NVMe writes!).
inline std::vector<int> compute_static_disk_kv_cuts(int reuse, int pin_cut) {
  std::vector<int> cuts;
  if (pin_cut <= reuse || pin_cut < 512) return cuts;
  for (int c = 4096; c < pin_cut && c <= 524288; c <<= 1) {
    if (c > reuse && (pin_cut - c) >= 512) {
      cuts.push_back(c);
    }
  }
  cuts.push_back(pin_cut);
  return cuts;
}

struct StepTimingsMs {
  double engram_ms = 0.0;
  double attn_ms = 0.0;
  double router_ms = 0.0;
  double expert_fetch_ms = 0.0;
  double expert_compute_ms = 0.0;
  double head_ms = 0.0;
  double dspark_ms = 0.0;
  double total_ms = 0.0;
};

struct SpecStats {
  std::uint64_t verify_steps = 0;
  std::uint64_t drafted_tokens = 0;
  std::uint64_t accepted_drafts = 0;
  std::uint64_t emitted_tokens = 0;
  double mean_tokens_per_step() const noexcept {
    return verify_steps ? static_cast<double>(emitted_tokens) / static_cast<double>(verify_steps) : 0.0;
  }
  double draft_accept_rate() const noexcept {
    return drafted_tokens ? static_cast<double>(accepted_drafts) / static_cast<double>(drafted_tokens) : 0.0;
  }
};

struct DecisionQuestionTokens {
  std::vector<int> suffix_tokens;
  std::vector<std::vector<int>> option_token_ids;
};

struct DecisionQuestionLogits {
  std::vector<float> option_logits;
  float full_logsumexp = 0.0f;
};

struct DecisionBatchResult {
  int prefix_tokens = 0;
  int reused_prefix_tokens = 0;
  int question_tokens = 0;
  double prefix_ms = 0.0;
  double questions_ms = 0.0;
  bool cancelled = false;
  std::vector<DecisionQuestionLogits> questions;
};

// Zero-NVMe-write cross-unload host-RAM KV snapshot (survives `/v1/unload` -> `/v1/load`
// when vram-swap-proxy swaps GPU models, restoring 65K+ sessions in ~30 ms with 0 disk wear!).
struct KvRamStash {
  std::uint64_t model_hash = 0;
  std::uint64_t steer_hash = 0;
  std::vector<int> tokens;
  std::vector<std::int32_t> engram;
  std::vector<float> window_kv;
  std::vector<float> comp_state_kv;
  std::vector<float> comp_state_sc;
  std::size_t n_rows[4] = {};
  std::vector<std::int8_t> comp_kv[4];
  std::vector<float> comp_kv_sc[4];
  std::vector<std::int8_t> index_k[4];
  std::vector<float> index_k_sc[4];

  bool empty() const noexcept { return tokens.empty(); }
  std::size_t approx_bytes() const noexcept {
    std::size_t total = tokens.size() * sizeof(int) + engram.size() * sizeof(std::int32_t) +
                        window_kv.size() * sizeof(float) + comp_state_kv.size() * sizeof(float) +
                        comp_state_sc.size() * sizeof(float);
    for (int s = 0; s < 4; ++s) {
      total += comp_kv[s].size() * sizeof(std::int8_t) + comp_kv_sc[s].size() * sizeof(float) +
               index_k[s].size() * sizeof(std::int8_t) + index_k_sc[s].size() * sizeof(float);
    }
    return total;
  }
  void clear() noexcept {
    model_hash = 0;
    steer_hash = 0;
    tokens.clear(); tokens.shrink_to_fit();
    engram.clear(); engram.shrink_to_fit();
    window_kv.clear(); window_kv.shrink_to_fit();
    comp_state_kv.clear(); comp_state_kv.shrink_to_fit();
    comp_state_sc.clear(); comp_state_sc.shrink_to_fit();
    for (int s = 0; s < 4; ++s) {
      n_rows[s] = 0;
      comp_kv[s].clear(); comp_kv[s].shrink_to_fit();
      comp_kv_sc[s].clear(); comp_kv_sc[s].shrink_to_fit();
      index_k[s].clear(); index_k[s].shrink_to_fit();
      index_k_sc[s].clear(); index_k_sc[s].shrink_to_fit();
    }
  }
};

// Single-token RMS-matched or additive 4-stream HC residual injection for Patchscopes / SelfIE / JVP.
struct ResidualPatch {
  int block_idx = 3;                  // Inject right AFTER this layer (-1 = right after 4-stream embed init, before L0)
  int tok_slot = 0;                   // Token index in [0..K-1]
  const float* d_unit_vec = nullptr;  // [D] FP32 vector on GPU
  float scale = 1.4f;                 // Scale multiplier (RMS-matched gain or additive eps)
  float blend = 1.0f;                 // 1.0 = full replace; <1.0 = linear blend
  bool additive = false;              // true => exact additive perturbation h[tok, s, :] += scale * vec
};

struct ExternalTapSink {
  std::function<void(const void* taps_dev, void* stream, std::uint16_t phase,
                     std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                     std::uint16_t spec_width, std::uint32_t meta_packed)>
      emit_device_bf16;
  std::function<void(std::uint16_t phase, std::int32_t pos,
                     std::span<const std::int32_t> tokens)>
      emit_tokens;
  std::function<void(std::uint16_t phase, std::int32_t token_id, std::int32_t pos,
                     float entropy_nats, float top1_prob, float top2_margin,
                     float varentropy, float eff_temp, float selected_prob,
                     std::uint32_t flags)>
      emit_logits;
  std::function<void(std::int32_t pos)> emit_idle;
};

struct PerturbedEvalResult {
  std::vector<float> dst_residuals;   // [D] or [T, D] FP32 stream-averaged residual at dst_layer
  std::vector<float> logits;          // [V] FP32 logits at tok_slot (when want_logits == true)
};

struct PeakDecodeResult {
  std::vector<int> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool reused_prefix = false;
};

// Counterfactual branch-and-steer options for live Xenobrane concept sculpting:
// Prefills tokens [0..N-2] cleanly under `base_specs` (suppressing prefill ITAP packets
// so the desktop viewer preserves the original prefix intact), injects `branch_specs` at
// the exact paused branch token N-1, and either holds them (`impulse_only=false`) or
// releases back to `base_specs` right after token N-1 (`impulse_only=true`).
struct BranchSteerOptions {
  std::vector<SteeringSpec> base_specs;
  std::vector<SteeringSpec> branch_specs;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
};

// Complete 40-layer DeepSeek-V4.1-Flash-1214 Inference Runtime on primary GPU + 55 GB RAM + NVMe.
// Supports Hot-MXFP4 (pinned L1) + Cold-RTR (dynamic L1 LRU / L2 pinned RAM / L3 dual-NVMe O_DIRECT),
// zero-VRAM FP4 Engram streaming, sticky cache-aware routing, native DSpark block-5 speculative decoding,
// AND full live Mechanistic Interpretability (4-stream HC Steering, Lexotomy, 4-depth Logit/R/S-Lens,
// MoE Expert/Neuron Lens, Trajectory/Residual Extraction, and ITAP/ITOK live tap telemetry).
class DeepSeekV41Runtime {
 public:
  static constexpr int kMaxSpecBatch = 6;     // 1 current token + 5 DSpark draft tokens
  static constexpr int kMaxSideL1Batch = 16;  // Tier 1B remote L1 only runs on small decode batches (K < 16)
  static constexpr int kMaxBatch = 512;       // Max chunk size for batched prefill (4x less L2 PCIe than 128!)

  DeepSeekV41Runtime(const ManifestInfo& manifest, const RuntimeOptions& opts);
  ~DeepSeekV41Runtime();

  DeepSeekV41Runtime(const DeepSeekV41Runtime&) = delete;
  DeepSeekV41Runtime& operator=(const DeepSeekV41Runtime&) = delete;

  void reset_sequence();

  // Chunked batched prefill (deduplicates MoE fetches across up to 32 prompt tokens -> 5-10x faster!).
  // Returns the first sampled token after the prompt.
  int prefill_prompt(
      const std::vector<int>& token_ids,
      float temperature = 0.0f,
      float top_p = 1.0f,
      int top_k = 0,
      std::uint64_t rng_seed = 42,
      int chunk_size = 16);

  // Extended prefill with full SamplingParams (dynamic temp, penalties, lexotomy) + live ITAP/ITOK telemetry.
  int prefill_prompt_ex(
      const std::vector<int>& token_ids,
      const SamplingParams& sp,
      bool in_thinking,
      int chunk_size = 16,
      float* out_eff_temp = nullptr,
      float* out_rep_boost = nullptr);

  // Multi-level KV prefix-cached prefill: maintains up to 8 bit-exact host checkpoints along
  // the current sequence (pinning the leading System+Tools prefix at `pinned_prefix_len`, plus
  // periodic mid-prefill and turn-end checkpoints) so agent loops and new sessions sharing a
  // system prompt skip re-prefilling in ~1 ms!
  // `on_chunk(pos, total)` (if set) runs after each chunk; returning false aborts prefill cleanly (-1).
  int prefill_prompt_cached_ex(
      const std::vector<int>& token_ids,
      std::size_t checkpoint_len,
      const SamplingParams& sp,
      bool in_thinking,
      int chunk_size = 512,
      float* out_eff_temp = nullptr,
      float* out_rep_boost = nullptr,
      std::size_t* out_reused_tokens = nullptr,
      std::size_t pinned_prefix_len = 0,
      const std::function<bool(int pos, int total)>& on_chunk = {});
  // Save a bit-exact KV checkpoint after decode finishes so Turn N+1 reuses Turn N's generated
  // assistant tokens (thinking + content + tool calls) too!
  void save_kv_checkpoint_after_decode(const std::vector<int>& full_tokens, std::size_t kv_len);
  // Zero-NVMe-write cross-unload host-RAM stash (exports/imports deepest KV checkpoint up to max_bytes).
  bool export_deepest_kv_checkpoint_ram(
      KvRamStash& out, std::size_t max_bytes = 512ULL * 1024ULL * 1024ULL);
  bool import_kv_checkpoint_ram(const KvRamStash& in, std::size_t* out_loaded_tokens = nullptr);
  void clear_kv_checkpoint() noexcept { kv_ckpts_.clear(); }
  std::size_t kv_checkpoint_count() const noexcept { return kv_ckpts_.size(); }

  struct DiskKvEntryInfo {
    std::string filename;
    std::uint32_t n_tokens = 0;
    std::uint64_t file_bytes = 0;
    std::uint64_t steer_hash = 0;
    bool compatible = false;
  };

  // Prebuild & persist a bit-exact KV prefix snapshot (.whkv) on NVMe so cold restarts restore in ~25 ms!
  std::size_t prebuild_kv_prefix_to_disk(
      const std::vector<int>& token_ids,
      int chunk_size = 512,
      std::size_t* out_reused_tokens = nullptr,
      std::string* out_saved_path = nullptr,
      std::uint64_t* out_saved_bytes = nullptr,
      const std::function<bool(int pos, int total)>& on_chunk = {});
  std::vector<DiskKvEntryInfo> list_disk_kv_caches() const;
  std::size_t clear_disk_kv_caches();
  const std::string& kv_cache_dir() const noexcept { return opts_.kv_cache_dir; }

  // Standard 1-token forward pass (used for non-speculative decode).
  int forward_and_sample(
      int token_id,
      int pos,
      bool compute_logits,
      float temperature = 0.0f,
      float top_p = 1.0f,
      int top_k = 0,
      std::uint64_t rng_seed = 42);

  // Extended 1-token decode with SamplingParams (dynamic temp, penalties, lexotomy) + live ITAP/ITOK telemetry.
  int decode_step_ex(
      int token_id,
      int pos,
      const SamplingParams& sp,
      const std::vector<int>& recent_tokens,
      bool in_thinking,
      int think_tokens,
      float* out_eff_temp = nullptr,
      float* out_rep_boost = nullptr);

  // Speculative decode step using native DSpark block-5 drafter + deduplicated 6-token MoE verify.
  std::vector<int> speculative_decode_step(
      int cur_token,
      int start_pos,
      float temperature = 0.0f,
      float top_p = 1.0f,
      int top_k = 0,
      std::uint64_t rng_seed = 42);

  // ── Live Interpretability & Control-Plane Hooks ──────────────────────────────────────────────
  void set_steering(const std::vector<SteeringSpec>& specs);
  void set_lexotomy(const std::vector<LexotomyRule>& rules);
  void set_sticky_bias(float bias) noexcept { opts_.sticky_router_bias = bias; }
  float sticky_bias() const noexcept { return opts_.sticky_router_bias; }
  void set_l3_miss_gate(float gate) noexcept { opts_.l3_miss_gate = gate; }
  float l3_miss_gate() const noexcept { return opts_.l3_miss_gate; }
  void set_max_l3_per_layer(int cap) noexcept { opts_.max_l3_per_layer = cap; }
  int max_l3_per_layer() const noexcept { return opts_.max_l3_per_layer; }
  void set_lookahead_enabled(bool en) noexcept { opts_.enable_lookahead = en; }
  bool lookahead_enabled() const noexcept { return opts_.enable_lookahead; }

  void set_neuron_lens_enabled(bool enabled) noexcept { neuron_lens_enabled_ = enabled; }
  NeuronLensStatus load_rs_lens(const std::string& path);
  void unload_rs_lens();
  NeuronLensStatus neuron_lens_status() const { return rs_lens_.status(neuron_lens_enabled_); }

  // 4-depth Logit-Lens / R-Lens / S-Lens + live MoE Expert / Shared-MLP / Attention Neuron Lens!
  LensProbeResult probe_lens_ex(
      const std::vector<int>& prompt,
      int top_k = 8,
      LensMode mode = LensMode::Logit,
      bool hub_strip = true,
      bool include_neurons = false,
      int neuron_layer = -1,
      int max_units_per_depth = 6);

  // Decode an arbitrary residual direction (e.g. Affect Lab steering vector) through R-lens & S-lens.
  VectorDecodeResult decode_vector_rs(
      const std::vector<float>& vec,
      int layer,
      int top_k = 8,
      bool hub_strip = true);

  // Single-pass residual extraction for Affect Lab contrastive vectors (`fp_solve`).
  std::vector<float> extract_residual(const std::vector<int>& prompt, int layer);
  std::vector<float> extract_all_residuals(const std::vector<int>& prompt);

  // Single-pass all-token trajectory extraction for `tools/fit_rs_lens.py`.
  TrajectoryResult extract_trajectory(const std::vector<int>& prompt);

  // Fast arbitrary-block pooled residual extraction for Xenobrane free-form concept sculpting
  // (`POST /v1/xenobrane/extract`). Automatically suspends steering, ablation, and live ITAP taps,
  // and early-exits right after `max(blocks)`.
  std::vector<float> extract_taps(
      const std::vector<int>& prompt,
      const std::vector<int>& blocks,
      TapPoolMode pool = TapPoolMode::MeanNoBos,
      bool fast_cache = false);

  // Layer-major batched residual tap extraction across many prompts (e.g. 1,000+ Xenobrane/Autobrane
  // concepts): sweeps layers 0..max(blocks) ONCE, streaming each routed MoE expert from L1/L2/NVMe
  // at most ONCE per super-batch instead of once per prompt (~50-75x faster, 100% exact routing!).
  // Returns flat [prompts.size() * blocks.size() * dim] FP32.
  std::vector<float> extract_taps_layer_major(
      const std::vector<std::vector<int>>& prompts,
      const std::vector<int>& blocks,
      TapPoolMode pool = TapPoolMode::MeanNoBos,
      bool final_readout_last_layer = false,
      const std::function<void(double, const std::string&)>& progress_cb = {},
      const std::atomic<bool>* cancel = nullptr);

  // Counterfactual branch-and-steer prefill: prefills `token_ids[0..N-2]` under `bopts.base_specs`
  // with prefill ITAP suppression, switches to `bopts.branch_specs` at `token_ids[N-1]`, samples
  // the first forked token (emitted at `pos = N`), and optionally releases back to `base_specs`
  // if `bopts.impulse_only` is true.
  int prefill_prompt_branch_ex(
      const std::vector<int>& token_ids,
      const SamplingParams& sp,
      bool in_thinking,
      const BranchSteerOptions& bopts,
      int chunk_size = 512,
      float* out_eff_temp = nullptr,
      float* out_rep_boost = nullptr);

  const std::vector<int>& live_tap_layers() const noexcept { return live_tap_layers_; }
  void set_suppress_taps(bool s) noexcept { suppress_taps_ = s; }

  // Exact mean cross-entropy NLL over `tokens[start_pos .. end)`.
  double score_sequence_nll(const std::vector<int>& tokens, int start_pos);

  // Zero-output-token shared-prefix decision scorer: prefills `prefix_tokens` once into the
  // 10.5 MiB KV checkpoint (reusing existing prefix cache when matched!) and scores all
  // `questions` via MoE-deduplicated batched suffix forward passes.
  // `on_chunk(pos, total)` (if set) runs after each chunk; returning false aborts cleanly (res.cancelled=true).
  DecisionBatchResult score_decision_batch(
      const std::vector<int>& prefix_tokens,
      const std::vector<DecisionQuestionTokens>& questions,
      bool reuse_prefix = true,
      int chunk_size = 512,
      std::size_t pinned_prefix_len = 0,
      const std::function<bool(int pos, int total)>& on_chunk = {});

  // Patchscopes / SelfIE live residual peak decoder:
  // Injects `residual_vec` [D] (RMS-matched per HC stream) at `placeholder_id` after `inject_block`
  // inside a cached few-shot prefix, then greedily decodes `max_new_tokens` concept tokens.
  // Automatically suppresses live ITAP/ITOK taps, steering, and ablation during decoding.
  PeakDecodeResult decode_patchscope(
      const std::vector<int>& prefix_ids,
      int placeholder_id,
      const std::vector<int>& suffix_ids,
      const std::vector<float>& residual_vec,
      int inject_block = 3,
      int max_new_tokens = 8,
      float patch_scale = 1.4f,
      float patch_blend = 1.0f,
      int eos_id = 1,
      int newline_id = -1,
      int think_open_id = -1,
      int eot_id = -1);

  // Live tap notifications (no-op when tap socket is unset or no client is bound).
  void emit_tap_tokens(TapPhase phase, int pos, const std::vector<int>& tokens);
  void emit_tap_idle(int pos);
  void set_external_tap_sink(const ExternalTapSink* sink);

  // Public GPU projection & central finite-difference JVP helpers for Autobrane Logit/Jacobian Lens.
  void project_to_logits(const float* x_host, std::vector<float>& logits_out) {
    project_vec_to_logits_gpu(x_host, logits_out);
  }
  std::vector<LensTokenProb> project_s_lens_topk(const float* q_host, float mean_dot, int top_k) const {
    return score_embed_s_lens(q_host, mean_dot, top_k);
  }
  PerturbedEvalResult eval_perturbed(
      const std::vector<int>& prompt, int src_layer, int dst_layer, int tok_slot,
      const std::vector<float>& delta_vec, float scale, bool all_positions, bool want_logits);
  std::size_t primary_vram_used_bytes() const;
  std::size_t sidecar_vram_used_bytes() const;
  int kv_used_tokens() const noexcept { return static_cast<int>(engram_history_.size()); }

  const ManifestInfo& manifest() const noexcept { return manifest_; }
  const RuntimeOptions& options() const noexcept { return opts_; }
  bool dspark_ready() const noexcept { return dspark_.loaded(); }
  bool kv_sidecar_active() const noexcept { return kv_sidecar_active_; }
  int kv_device_id() const noexcept { return kv_dev_; }
  bool sidecar_l1_active() const noexcept { return side_l1_active_; }
  int sidecar_l1_device_id() const noexcept { return side_l1_dev_; }
  std::size_t sidecar_l1_vram_bytes() const noexcept { return side_l1_bytes_; }
  std::size_t kv_allocated_tokens() const noexcept { return kv_cap_tokens_; }
  std::size_t kv_vram_bytes() const noexcept;
  void preallocate_kv_tokens(std::size_t tokens) { ensure_kv_capacity(tokens); }
  const StepTimingsMs& last_timings() const noexcept { return last_timings_; }
  const ExpertCacheStats& cache_stats() const noexcept { return cache_->stats(); }
  const SpecStats& spec_stats() const noexcept { return spec_stats_; }
  void reset_cache_stats() noexcept {
    cache_->reset_stats();
    spec_stats_ = {};
  }

  void export_hot_profile(const std::string& json_path, std::size_t max_count = 1024) const {
    cache_->export_hot_profile_json(json_path, max_count);
  }

 private:
  enum class LogitsMode { None, LastOnly, All };
  enum class L3BudgetMode { Exact, Prefill, Decode };

  struct CapturedNeuronRaw {
    int layer = 0;
    std::string kind;   // "moe_expert" | "shared_mlp" | "attn_hc"
    int expert = -1;
    int top_neuron = 0;
    int pole = 1;
    float activation = 0.0f;
    float router_weight = 1.0f;
    float write_norm = 0.0f;
    float effect_size = 0.0f;
    std::vector<float> write_vec;  // [5120] delta written into residual stream
  };

  struct ProbeCaptureState {
    bool active = false;
    bool capture_all_layers = false;
    bool capture_trajectory = false;
    bool capture_neurons = false;
    int target_layer = -1;            // >=0 for extract_residual or single neuron layer
    int stop_after_layer = -1;        // >=0 early-exit after this layer (for fast extract_taps)
    int traj_tokens_offset = 0;       // start_pos offset into trajectory buffer
    int traj_total_tokens = 0;
    const std::vector<int>* tap_blocks = nullptr;
    int tap_tok_start = 0;
    int tap_tok_end = 0;
    std::vector<double>* tap_accum = nullptr;  // [tap_blocks->size() * D] FP64 accumulator

    std::array<int, 4> tap_layers = {9, 19, 29, 39};
    std::array<std::vector<float>, 4> depth_h4;     // [4 * D] per tap depth
    std::array<std::vector<float>, 4> depth_mix;    // [D] per tap depth
    std::vector<float> final_mix;                   // [D] post-hc_pre after L39
    std::vector<float> single_layer_mix;            // [D] for extract_residual
    std::vector<float> all_layers_h4;               // [L * 4 * D] for extract_all_residuals
    TrajectoryResult* traj_out = nullptr;
    std::vector<CapturedNeuronRaw> neurons;
  };

  void allocate_state();
  void init_sidecar_l1();
  void clear_ablation_ops();
  void free_state();
  std::size_t estimate_kv_vram_bytes(std::size_t cap_tokens) const noexcept;
  void ensure_kv_capacity(std::size_t needed_tokens);
  void run_engram_batch(int lid, int engram_idx, int start_pos, int K);
  void run_attention_batch(int lid, int start_pos, int K, bool skip_sidecar_kv_mirror = false);
  void run_moe_batch(int lid, int K, L3BudgetMode budget_mode);
  void forward_batch_layers(
      const int* token_ids,
      int start_pos,
      int K,
      LogitsMode logits_mode,
      L3BudgetMode budget_mode = L3BudgetMode::Exact,
      const ResidualPatch* patch = nullptr);

  void flush_sidecar_kv_ring();
  void save_kv_checkpoint_locked(const int* tokens, std::size_t len, bool pinned);
  std::size_t find_best_kv_checkpoint(const std::vector<int>& token_ids, std::size_t max_len) const noexcept;
  void restore_kv_checkpoint_at(std::size_t idx);
  bool save_kv_prefix_to_disk_locked(
      const int* tokens,
      std::size_t len,
      std::string* out_path = nullptr,
      std::uint64_t* out_bytes = nullptr);
  std::string find_best_disk_kv_prefix(
      const std::vector<int>& token_ids,
      std::size_t max_len,
      std::size_t* out_matched_len = nullptr) const;
  bool load_kv_prefix_from_disk_locked(const std::string& path, std::size_t* out_loaded_tokens = nullptr);
  void prune_disk_kv_cache_locked();

  // GPU readout helper: projects a single host vector `x [D]` through `final_norm -> Paley-RHT -> lm6_head`.
  void project_vec_to_logits_gpu(const float* x_host, std::vector<float>& logits_out);
  // Multi-threaded host S-Lens embedding dot-product scan over mmap'd `embed.bin`!
  std::vector<LensTokenProb> score_embed_s_lens(const float* q_host, float mean_dot, int top_k) const;
  std::vector<LensTokenProb> topk_probs_from_logits(
      const std::vector<float>& logits, int top_k, float* out_entropy = nullptr) const;

  void apply_lexotomy_host(float* logits) const;
  int sample_logits_host(const float* logits, float temperature, float top_p, int top_k, std::uint64_t seed) const;
  int sample_logits_advanced(
      std::vector<float>& logits,
      const SamplingParams& sp,
      const std::vector<int>& recent_tokens,
      bool in_thinking,
      int think_tokens,
      std::uint64_t seed,
      float* out_eff_temp,
      float* out_rep_boost) const;

  struct DeviceSelector {
    explicit DeviceSelector(int dev) { WHALORD_CUDA_CHECK(cudaSetDevice(dev)); }
  };

  ManifestInfo manifest_;
  RuntimeOptions opts_;
  DeviceSelector device_selector_;  // Must run BEFORE creating compute_stream_/copy_stream_/events!
  SpineWeights spine_;
  DSparkDrafter dspark_;
  std::unique_ptr<HybridExpertCache> cache_;
  kernels::EngramFp4Store engram_store_;
  void emit_tap_device_internal(
      TapPhase phase, int token_id, int pos, std::uint16_t spec_accepted,
      std::uint16_t spec_width, std::uint32_t meta_packed) noexcept;
  void emit_tap_logits_from_host(
      TapPhase phase, int token_id, int pos, const std::vector<float>& logits,
      float eff_temp, bool in_thinking) noexcept;
  void emit_tap_tokens_internal(TapPhase phase, int pos, std::span<const std::int32_t> tokens) noexcept;
  void emit_tap_idle_internal(int pos) noexcept;
  bool any_tap_enabled() const noexcept {
    return (tap_streamer_ && tap_streamer_->enabled()) || has_ext_tap_sink_;
  }

  std::unique_ptr<TapStreamer> tap_streamer_;
  ExternalTapSink ext_tap_sink_;
  bool has_ext_tap_sink_ = false;
  RSLensPack rs_lens_;
  bool neuron_lens_enabled_ = false;

  CudaStream compute_stream_;
  CudaStream copy_stream_;
  CudaEvent copy_done_ev_;
  CudaEvent staging_free_ev_;
  std::vector<cudaEvent_t> stage_events_;  // 5 events/layer + 2 head events for zero-stall GPU timing!

  std::vector<std::int32_t> engram_history_;
  bool have_dspark_hidden_ = false;

  // On-the-fly FP64 YaRN RoPE inverse frequencies (256 B each for any context up to 1M+!)
  double* d_inv_freq_window_ = nullptr;
  double* d_inv_freq_compress_ = nullptr;

  // Dynamic Lazy-Growth BF16 KV caches + Optional Secondary-GPU (sidecar GPU) KV Sidecar!
  int kv_dev_ = 0;
  bool kv_sidecar_active_ = false;
  std::size_t kv_cap_tokens_ = 0;
  cudaStream_t kv_stream_ = nullptr;      // Non-blocking stream on kv_dev_ when kv_sidecar_active_

  float* d_window_kv_ = nullptr;          // [40, 128, 512] FP32 on main GPU (10.5 MiB constant)
  float* d_window_kv_snap_ = nullptr;     // [40, kMaxSpecBatch, 512] rollback snapshot on main GPU
  std::int8_t* d_compress_kv_[4] = {};    // [kv_cap/ratio, 512] INT8 on kv_dev_ (13 MiB @ 8K -> 1.25 GiB @ 1M!)
  float* d_compress_kv_sc_[4] = {};       // [kv_cap/ratio] FP32 per-row scale on kv_dev_ (10 MiB @ 1M)
  std::int8_t* d_index_k_[4] = {};        // [kv_cap/ratio, 128] INT8 on kv_dev_ (3.2 MiB @ 8K -> 320 MiB @ 1M!)
  float* d_index_k_sc_[4] = {};           // [kv_cap/ratio] FP32 per-row scale on kv_dev_ (10 MiB @ 1M)
  float* d_comp_state_kv_[4] = {};        // [2, 512] on main GPU
  float* d_comp_state_sc_[4] = {};        // [2, 512] on main GPU
  float* d_comp_snap_kv_ = nullptr;       // [kMaxSpecBatch, 4, 2, 512] per-step compressor snapshots
  float* d_comp_snap_sc_ = nullptr;       // [kMaxSpecBatch, 4, 2, 512]
  float* h_kv_ckpt_window_ = nullptr;     // [40, 128, 512] pinned host DMA staging buffer (10.5 MiB, 0 B VRAM!)
  float* h_kv_ckpt_comp_kv_ = nullptr;    // [4, 2, 512] pinned host compressor state staging (16 KiB)
  float* h_kv_ckpt_comp_sc_ = nullptr;    // [4, 2, 512] pinned host compressor state staging (16 KiB)
  struct KvCheckpoint {
    std::vector<int> tokens;
    std::vector<std::int32_t> engram;
    std::vector<float> window_kv;      // [n_layers * window_size * head_dim]
    std::vector<float> comp_state_kv;  // [4 * 2 * head_dim]
    std::vector<float> comp_state_sc;  // [4 * 2 * head_dim]
    bool pinned = false;
  };
  static constexpr std::size_t kMaxKvCheckpoints = 8;
  std::vector<KvCheckpoint> kv_ckpts_;
  std::uint64_t model_hash_ = 0;
  std::uint64_t steer_hash_ = 0;
  std::size_t cand_stride_bytes_ = 0;     // ceil(kv_cap / 8): bit-packed candidate mask (8x smaller VRAM!)
  std::size_t idx_scores_cap_ = 0;        // float count of d_idx_scores_ on kv_dev_ (fixed 4M floats = 16 MiB!)
  std::uint8_t* d_candidates_ = nullptr;  // [kMaxBatch, cand_stride_bytes_] bit-packed on kv_dev_ (64 MiB @ 1M, 256 MiB @ 4M!)
  float* d_idx_scores_ = nullptr;         // [idx_scores_cap_] batched score scratch on kv_dev_ (16 MiB)
  int* d_idx_topk_ = nullptr;             // [kMaxBatch, index_topk] on kv_dev_
  int active_comp_kv_slot_ = -1;
  int active_comp_topk_len_[kMaxBatch] = {};

  // Sidecar bounce, 32K hot on-primary GPU KV+Indexer mirror (~45 MiB -> ZERO sidecar GPU syncs <= 32K!),
  // 2x32-token zero-CPU-sync pipelined batched gather for >32K -> 4M+, & 4-deep async write ring!
  static constexpr int kKvWriteRing = 4;
  static constexpr int kSideGatherChunk = 32;
  static constexpr std::size_t kMainKvMirrorMaxTokens = 32768ULL;
  std::size_t main_kv_mirror_tokens_ = 0;
  std::size_t mirror_cand_stride_bytes_ = 0;
  std::size_t mirror_idx_scores_cap_ = 0;
  std::size_t main_kv_mirror_slots_[4] = {};
  std::int8_t* d_kv_row_i8_ = nullptr;           // [512] INT8 quant scratch on main GPU
  std::int8_t* d_idx_row_i8_ = nullptr;          // [128] INT8 quant scratch on main GPU
  float* d_row_sc_main_ = nullptr;               // [1] FP32 row scale scratch on main GPU
  std::int8_t* d_short_comp_kv_main_[4] = {};    // [mirror_slots, 512] INT8 hot mirror on main GPU
  float* d_short_comp_kv_sc_main_[4] = {};       // [mirror_slots] FP32 scales on main GPU
  std::int8_t* d_short_idx_k_main_[4] = {};      // [mirror_slots, 128] INT8 indexer K mirror on main GPU
  float* d_short_idx_k_sc_main_[4] = {};         // [mirror_slots] FP32 indexer scales on main GPU
  std::uint8_t* d_mirror_candidates_ = nullptr;  // [kMaxBatch, mirror_cand_stride_bytes_] bit-packed on main GPU (2 MiB)
  float* d_mirror_idx_scores_ = nullptr;         // [mirror_idx_scores_cap_] batched score scratch on main GPU (4 MiB)
  int* d_mirror_idx_topk_ = nullptr;             // [kMaxBatch, index_topk] on main GPU
  std::int8_t* d_gathered_kv_main_ = nullptr;    // [kMaxBatch, index_topk, 512] INT8 on main GPU (32 MiB)
  float* d_gathered_kv_sc_main_ = nullptr;       // [kMaxBatch, index_topk] FP32 scales on main GPU (256 KiB)
  float* d_idx_q_batch_ = nullptr;               // [kMaxBatch, index_n_heads, index_head_dim] on main GPU (2 MiB)
  float* d_idx_w_batch_ = nullptr;               // [kMaxBatch, index_n_heads] on main GPU (16 KiB)
  float* d_idx_q_side_ = nullptr;                // [kMaxBatch, index_n_heads, index_head_dim] on kv_dev_ (2 MiB)
  float* d_idx_w_side_ = nullptr;                // [kMaxBatch, index_n_heads] on kv_dev_ (16 KiB)
  std::int8_t* d_gathered_kv_side_ = nullptr;    // [2 * kSideGatherChunk, index_topk, 512] INT8 on kv_dev_ (16 MiB)
  float* d_gathered_kv_sc_side_ = nullptr;       // [2 * kSideGatherChunk, index_topk] FP32 scales on kv_dev_ (128 KiB)
  std::int8_t* h_kv_bounce_ = nullptr;           // [2 * kSideGatherChunk, index_topk, 512] pinned host bounce (16 MiB)
  float* h_kv_sc_bounce_ = nullptr;              // [2 * kSideGatherChunk, index_topk] pinned host scale bounce (128 KiB)
  float* h_idx_q_bounce_ = nullptr;              // [kMaxBatch, index_n_heads, index_head_dim] pinned host bounce (2 MiB)
  float* h_idx_w_bounce_ = nullptr;              // [kMaxBatch, index_n_heads] pinned host bounce (16 KiB)
  cudaEvent_t kv_gather_ready_ev_[2] = {};       // on kv_dev_: ping-pong gather D2H ready for GPU 1
  cudaEvent_t main_gather_done_ev_[2] = {};      // on main GPU: ping-pong gather H2D consumed by GPU 1
  // 4-deep async cross-GPU KV write ring (332 KiB pinned host -> ZERO GPU 1 stalls during short-ctx decode/prefill!)
  std::int8_t* h_comp_kv_wr_[kKvWriteRing] = {}; // [4, kMaxBatch, 512]
  float* h_comp_kv_sc_wr_[kKvWriteRing] = {};    // [4, kMaxBatch]
  std::int8_t* h_idx_k_wr_[kKvWriteRing] = {};   // [4, kMaxBatch, 128]
  float* h_idx_k_sc_wr_[kKvWriteRing] = {};      // [4, kMaxBatch]
  cudaEvent_t kv_d2h_ready_ev_[kKvWriteRing][4] = {};
  cudaEvent_t kv_h2d_done_ev_[kKvWriteRing] = {};
  bool kv_ring_in_flight_[kKvWriteRing] = {};
  int kv_write_ring_idx_ = 0;
  bool kv_async_writes_this_step_ = false;

  // Tier 1B Remote L1 Expert Co-Processor state on secondary GPU (e.g. sidecar GPU 8 GB!)
  int side_l1_dev_ = -1;
  bool side_l1_active_ = false;
  std::size_t side_l1_bytes_ = 0;
  cudaStream_t side_compute_stream_ = nullptr;
  cudaStream_t side_copy_stream_ = nullptr;
  cudaEvent_t side_copy_done_ev_ = nullptr;
  void* side_cb_slab_ = nullptr;                 // Mirrored RTR2..4 codebooks + Paley-2304/sign_2304 (109 KiB!)
  kernels::RtrCodebookTable side_rtr_cbs_{};
  float* d_x_rot_side_ = nullptr;                // [KMAX, 5120] on side_l1_dev_ (640 KiB)
  float* d_sub_out_side_ = nullptr;              // [KMAX, 5120] on side_l1_dev_ (640 KiB)
  kernels::HybridExpertWorkspace side_moe_ws_{};
  float* d_remote_out_main_ = nullptr;           // [KMAX, 5120] on main GPU (640 KiB)
  float* h_x_rot_bounce_ = nullptr;              // [KMAX, 5120] portable+mapped pinned host bounce (640 KiB)
  float* h_sub_out_bounce_ = nullptr;            // [KMAX, 5120] portable+mapped pinned host bounce (640 KiB)
  float* d_x_rot_mapped_side_ = nullptr;         // GPU 0 zero-copy mapped alias of h_x_rot_bounce_ (bypasses H2D DMA!)
  float* d_sub_out_mapped_side_ = nullptr;       // GPU 0 zero-copy mapped alias of h_sub_out_bounce_ (bypasses D2H DMA!)

  // Batched activation buffers (sized for K <= kMaxBatch)
  float* d_h_ = nullptr;                  // [K, 4, 5120]
  float* d_h_res_ = nullptr;              // [K, 4, 5120]
  float* d_pre_mix_ = nullptr;            // [K, 4]
  float* d_next_pre_mix_ = nullptr;       // [K, 4]
  float* d_post_mix_ = nullptr;           // [K, 4]
  float* d_comb_mix_ = nullptr;           // [K, 16]
  float* d_x_ = nullptr;                  // [K, 5120]
  float* d_x_norm_ = nullptr;             // [K, 5120]
  float* d_x_rot_5120_ = nullptr;         // [K, 5120]
  float* d_sub_out_ = nullptr;            // [K, 5120]
  float* d_main_hiddens_ = nullptr;       // [K, 3 * 5120] captured at L37, L38, L39 for DSpark!
  float* d_last_main_hidden_ = nullptr;   // [3 * 5120] last accepted token's main_hidden
  float* d_logits_ = nullptr;             // [KSPEC, 129280]

  // Interpretability & live telemetry GPU buffers (tiny: < 6.8 MiB total!)
  struct AblateOp {
    float* d_u_hat = nullptr;     // [4, D] unit-normalized direction per stream on main GPU
    float alphas[4] = {};         // per-stream orthogonalization strength (1.0 = exact 100% abliteration)
    bool positive_only = false;   // true = Xenobrane one-sided ablation (only strip dot > 0)
  };
  std::uint16_t* d_tap_buf_ = nullptr;    // [num_live_taps_, 5120] BF16 live multi-depth residual taps
  int num_live_taps_ = 8;
  std::vector<int> live_tap_layers_;      // [num_live_taps_ - 1] layer indices (last slot = post-hc_pre Final)
  float* d_steer_delta_ = nullptr;        // [40, 4, 5120] FP32 compiled fixed 4-stream HC steering delta
  std::vector<std::uint8_t> steer_layer_active_;
  bool steer_any_active_ = false;
  float* d_steer_rms_delta_ = nullptr;    // [40, 4, 5120] FP32 live per-stream RMS-matched 4-stream HC steering delta
  std::vector<std::uint8_t> steer_rms_layer_active_;
  bool steer_rms_any_active_ = false;
  std::vector<std::vector<AblateOp>> ablate_layer_ops_;
  bool ablate_any_active_ = false;
  bool suppress_taps_ = false;
  float* d_patch_vec_ = nullptr;
  KvRamStash patch_prefix_cache_;
  std::vector<LexotomyRule> lexotomy_rules_;
  ProbeCaptureState* probe_state_ = nullptr;

  // Single-token attention scratch (reused across batch slots t=0..K-1)
  float* d_qr_ = nullptr;
  float* d_qr_rot_1280_ = nullptr;
  float* d_q_ = nullptr;
  float* d_kv_ = nullptr;
  float* d_comp_latent_ = nullptr;
  float* d_idx_q_ = nullptr;
  float* d_idx_w_ = nullptr;
  float* d_idx_k_new_ = nullptr;
  float* d_attn_o_ = nullptr;
  float* d_wo_a_rot_ = nullptr;
  float* d_wo_a_out_ = nullptr;
  float* d_wo_b_rot_ = nullptr;

  // Engram staging (double-buffered for L1 & L14 async background prefetch, sized for K * 24 rows)
  void engram_worker_loop();
  void start_engram_prefetch_async(int engram_idx, int start_pos, int K);
  void wait_engram_prefetch(int engram_idx);
  std::uint8_t* h_engram_w_ = nullptr;   // [2, KMAX, 24, 128]
  std::uint8_t* h_engram_s_ = nullptr;   // [2, KMAX, 24, 8]
  std::uint8_t* d_engram_w_ = nullptr;
  std::uint8_t* d_engram_s_ = nullptr;
  float* d_engram_f32_ = nullptr;
  float* d_engram_kv_ = nullptr;
  std::thread engram_worker_;
  std::mutex engram_mu_;
  std::condition_variable engram_cv_;
  std::condition_variable engram_done_cv_;
  std::vector<std::uint64_t> engram_job_ids_;
  int engram_job_eidx_ = -1;
  int engram_job_K_ = 0;
  std::uint8_t* engram_job_hw_ = nullptr;
  std::uint8_t* engram_job_hs_ = nullptr;
  bool engram_job_ready_ = false;
  bool engram_job_busy_ = false;
  bool engram_worker_stop_ = false;
  bool engram_prefetched_[2] = {false, false};

  // Persistent pinned logits & pre-uploaded identity HC pre-mix (eliminates per-step pageable H2D/D2H!).
  float* h_logits_pinned_ = nullptr;     // [kMaxSpecBatch * vocab_size]
  float* d_id_pre_ = nullptr;            // [kMaxBatch * 4]
  bool profile_stages_ = false;          // Opt-in via AUTOBRANE_PROFILE_STAGES=1 (saves 283 CUDA driver calls/tok!)

  // MoE router, residency & 2-phase overlapped cache plan (sized for K <= kMaxBatch)
  int* d_topk_idx_ = nullptr;
  float* d_topk_w_ = nullptr;
  int* h_topk_idx_ = nullptr;
  float* h_topk_w_ = nullptr;
  std::uint8_t* h_resident_ = nullptr;
  std::uint8_t* d_resident_ = nullptr;
  float* h_embed_batch_ = nullptr;
  BatchAcquirePlan acquire_plan_{};
  kernels::HybridExpertWorkspace moe_ws_{};
  kernels::TensorCoreWorkspace tc_ws_{};

  StepTimingsMs last_timings_{};
  SpecStats spec_stats_{};
};

}  // namespace whalord
