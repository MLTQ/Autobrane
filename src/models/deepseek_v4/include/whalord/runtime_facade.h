#pragma once

// Header-isolated, CUDA-free facade over Whalord's DeepSeek-V4.1 runtime, tokenizer,
// chat template renderer, and budget estimator. Prevents any header shadowing between
// Whalord's internal `src/core/` and Autobrane's `src/core/`.

#include "whalord/cache.h"
#include "whalord/config.h"
#include "whalord/interp.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace whalord {

struct FacadeExternalTapSink {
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

struct FacadeBudgetResult {
  bool manifest_loaded = false;
  std::size_t primary_vram_required_bytes = 0;
  std::size_t sidecar_vram_required_bytes = 0;
  std::size_t host_ram_required_bytes = 0;
  std::string summary;
  std::vector<std::string> warnings;
};

struct FacadeLoadParams {
  std::string model_dir;
  std::vector<std::string> nvme_stripe_dirs;
  std::string hot_overlay_path;
  std::size_t max_pinned_experts = 512;
  int device_id = 0;
  int sidecar_device_id = -1;
  bool kv_sidecar = false;
  bool enable_sidecar_l1 = false;
  std::size_t sidecar_l1_bytes = 0;
  std::size_t max_ctx = 1048576;
  std::size_t l1_vram_bytes = 14ULL << 30;
  std::size_t l2_ram_bytes = 16ULL << 30;
  bool enable_engram = true;
  bool enable_dspark = false;
  std::string dspark_path;
  int dspark_device_id = -1;
  int tap_count = 8;
  std::string rs_lens_path;
  std::string kv_cache_dir;
  float sticky_router_bias = 0.0f;
  float l3_miss_gate = 0.0f;
  int max_l3_per_layer = -1;
};

struct FacadeRenderedPrompt {
  std::vector<int> token_ids;
  std::size_t system_prefix_tokens = 0;
  std::size_t checkpoint_len = 0;
  bool enable_thinking = true;
  bool has_tools = false;
};

struct FacadeDecisionQuestion {
  std::vector<int> suffix_tokens;
  std::vector<std::vector<int>> option_token_ids;
};

struct FacadeDecisionLogits {
  std::vector<float> option_logits;
  float full_logsumexp = 0.0f;
};

struct FacadePeakDecode {
  std::vector<int> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool reused_prefix = false;
};

struct FacadeBranchOpts {
  std::vector<SteeringSpec> base_specs;
  std::vector<SteeringSpec> branch_specs;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
};

struct FacadePerturbedEval {
  std::vector<float> dst_residuals;
  std::vector<float> logits;
};

struct FacadeParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments;
};

struct FacadeParsedCompletion {
  std::string content;
  std::vector<FacadeParsedToolCall> tool_calls;
};

class FacadeDsmlSplitter {
 public:
  explicit FacadeDsmlSplitter(bool enabled);
  ~FacadeDsmlSplitter();
  FacadeDsmlSplitter(const FacadeDsmlSplitter&) = delete;
  FacadeDsmlSplitter& operator=(const FacadeDsmlSplitter&) = delete;

  void feed(const std::string& piece, std::string& safe_content_out);
  FacadeParsedCompletion finish(const std::string& id_prefix, std::string& trailing_content_out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct FacadeTelemetry {
  std::size_t primary_vram_used_bytes = 0;
  std::size_t sidecar_vram_used_bytes = 0;
  std::size_t host_ram_used_bytes = 0;
  int kv_used_tokens = 0;
  int kv_max_tokens = 0;
  double l1_hit_rate = 0.0;
  double l1_plus_l2_hit_rate = 0.0;
  double spec_accept_rate = 0.0;
  bool dspark_ready = false;
  bool kv_sidecar_active = false;
  bool sidecar_l1_active = false;
};

// Pure-CPU budget planner (0 B VRAM).
FacadeBudgetResult plan_deepseek_budget(
    const std::string& model_dir,
    const std::vector<std::string>& nvme_stripe_dirs,
    const std::string& hot_overlay_path,
    std::size_t max_pinned_experts,
    std::size_t primary_vram_avail,
    std::size_t sidecar_vram_avail,
    std::size_t host_ram_avail,
    std::size_t max_ctx,
    bool enable_sidecar_kv,
    bool enable_sidecar_l1b,
    bool enable_dspark);

// Pimpl wrapper around DeepSeekV41Runtime + Tokenizer + KvRamStash.
class DeepSeekRuntimeFacade {
 public:
  DeepSeekRuntimeFacade();
  ~DeepSeekRuntimeFacade();
  DeepSeekRuntimeFacade(const DeepSeekRuntimeFacade&) = delete;
  DeepSeekRuntimeFacade& operator=(const DeepSeekRuntimeFacade&) = delete;

  void load(const FacadeLoadParams& params);
  void unload();
  [[nodiscard]] bool is_loaded() const noexcept;

  [[nodiscard]] DeepSeekV41Config config() const;
  [[nodiscard]] std::vector<int> live_tap_layers() const;
  [[nodiscard]] FacadeTelemetry telemetry() const;
  [[nodiscard]] int primary_device_id() const noexcept;

  // Tokenizer & chat rendering
  [[nodiscard]] std::vector<int> encode(const std::string& text, bool add_bos = false) const;
  [[nodiscard]] std::vector<int> encode_plain(const std::string& text) const;
  [[nodiscard]] std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
  [[nodiscard]] std::string decode_token(int id) const;
  [[nodiscard]] FacadeRenderedPrompt render_chat_request(
      const std::string& messages_json,
      const std::string& tools_json,
      bool has_enable_thinking,
      bool enable_thinking,
      const std::string& reasoning_effort) const;
  [[nodiscard]] int bos_id() const noexcept;
  [[nodiscard]] int eos_id() const noexcept;
  [[nodiscard]] int eot_id() const noexcept;
  [[nodiscard]] int think_start_id() const noexcept;
  [[nodiscard]] int think_end_id() const noexcept;

  // Prefill & Decode
  int prefill_cached_ex(
      const std::vector<int>& token_ids,
      std::size_t checkpoint_len,
      const SamplingParams& sp,
      bool in_thinking,
      int chunk_size,
      float* out_eff_temp,
      float* out_rep_boost,
      std::size_t* out_reused_tokens,
      std::size_t pinned_prefix_len,
      const std::function<bool(int pos, int total)>& on_chunk);
  int decode_step_ex(
      int token_id,
      int pos,
      const SamplingParams& sp,
      const std::vector<int>& recent_tokens,
      bool in_thinking,
      int think_tokens,
      float* out_eff_temp,
      float* out_rep_boost);
  std::vector<int> speculative_decode_step(
      int cur_token, int start_pos, float temperature, float top_p, int top_k, std::uint64_t seed);
  void save_kv_checkpoint_after_decode(const std::vector<int>& full_tokens, std::size_t kv_len);

  // Evaluation
  std::vector<FacadeDecisionLogits> score_decision_batch(
      const std::vector<int>& prefix_tokens,
      const std::vector<FacadeDecisionQuestion>& questions,
      bool reuse_prefix,
      int chunk_size);
  double score_sequence_nll(const std::vector<int>& tokens, int start_pos);

  // Interpretability & Control Plane
  void set_steering(const std::vector<SteeringSpec>& specs);
  void set_lexotomy(const std::vector<LexotomyRule>& rules);
  void set_external_tap_sink(const FacadeExternalTapSink* sink);
  void set_suppress_taps(bool suppress);
  void emit_tap_tokens(std::uint16_t phase, int pos, const std::vector<int>& tokens);
  void emit_tap_idle(int pos);

  std::vector<float> extract_taps(
      const std::vector<int>& prompt, const std::vector<int>& blocks, TapPoolMode pool);
  std::vector<float> extract_taps_layer_major(
      const std::vector<std::vector<int>>& prompts,
      const std::vector<int>& blocks,
      TapPoolMode pool,
      bool final_readout_last_layer,
      const std::function<void(double, const std::string&)>& progress_cb = {},
      const std::atomic<bool>* cancel = nullptr);
  TrajectoryResult extract_trajectory(const std::vector<int>& prompt);
  FacadePeakDecode decode_patchscope(
      const std::vector<int>& prefix_ids, int placeholder_id, const std::vector<int>& suffix_ids,
      const std::vector<float>& residual_vec, int inject_block, int max_new_tokens,
      float patch_scale, float patch_blend, int eos_id, int newline_id, int think_open_id,
      int eot_id);
  int prefill_branch_ex(
      const std::vector<int>& token_ids, const SamplingParams& sp, bool in_thinking,
      const FacadeBranchOpts& bopts, int chunk_size, float* out_eff_temp, float* out_rep_boost);

  void project_to_logits(const float* x_host, std::vector<float>& logits_out);
  std::vector<LensTokenProb> project_s_lens_topk(const float* q_host, float mean_dot,
                                                 int top_k) const;
  FacadePerturbedEval eval_perturbed(
      const std::vector<int>& prompt, int src_layer, int dst_layer, int tok_slot,
      const std::vector<float>& delta_vec, float scale, bool all_positions, bool want_logits);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace whalord
