#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace autobrane {

struct SamplingParams {
  float temperature = 0.7f;
  float thinking_temperature = 0.9f;
  float top_p = 0.95f;
  int top_k = 64;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  bool dyn_temp = false;
  bool dyn_temp_answer_only = true;
  float dyn_temp_min = 0.15f;
  float dyn_temp_h_lo = 0.15f;
  float dyn_temp_h_hi = 1.80f;
  float dyn_temp_v_damp = 0.20f;
  bool thermal_kick = false;
  std::optional<uint64_t> seed;
};

struct PromptImage {
  int pos = 0;
  int width = 0;
  int height = 0;
  std::shared_ptr<const std::vector<uint8_t>> rgb;
};

struct Prompt {
  std::string raw_text;                      // Rendered prompt text (optional if token_ids filled)
  std::vector<int32_t> token_ids;            // Tokenized prompt IDs (empty => backend tokenizes)
  std::vector<PromptImage> images;           // Optional decoded RGB images
  std::string messages_json;                 // Optional raw OpenAI messages JSON for chat templating
  std::string tools_json;                    // Optional raw OpenAI tools JSON
  std::optional<bool> enable_thinking;
  std::optional<std::string> reasoning_effort;
};

struct GenerateParams {
  int max_new_tokens = 1024;
  int think_budget = -1;  // -1 = unlimited, 0 = thinking disabled, >0 = continuous thinking token cap
  SamplingParams sampling;
  std::vector<int32_t> stop_ids;
  std::vector<std::string> stop_strings;
  bool stream_taps = true;
  bool enable_spec = true;
};

struct ToolCall {
  int index = 0;
  std::string id;
  std::string name;
  std::string arguments;  // JSON-encoded object string
};

struct TokenDelta {
  int32_t token_id = -1;
  std::string text;
  std::string reasoning_text;
  std::vector<ToolCall> tool_calls;
  bool is_thinking = false;
  float logprob = 0.0f;
  bool has_logprob = false;
};

using TokenCallback = std::function<bool(const TokenDelta&)>;
using ProgressCb = std::function<void(double fraction, const std::string& stage)>;

struct GenerateStats {
  int prompt_tokens = 0;
  int reused_tokens = 0;
  int generated_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  int spec_rounds = 0;
  int spec_accepted = 0;
  std::string finish_reason = "stop";
  std::string full_text;
  std::string full_reasoning;
  std::vector<ToolCall> tool_calls;

  [[nodiscard]] double prefill_tps() const noexcept {
    return prefill_seconds > 1e-6 ? static_cast<double>(prompt_tokens - reused_tokens) / prefill_seconds : 0.0;
  }
  [[nodiscard]] double decode_tps() const noexcept {
    return decode_seconds > 1e-6 ? static_cast<double>(generated_tokens) / decode_seconds : 0.0;
  }
};

struct BudgetReport {
  bool fits = true;
  std::size_t primary_vram_required_bytes = 0;
  std::size_t primary_vram_available_bytes = 0;
  std::size_t sidecar_vram_required_bytes = 0;
  std::size_t sidecar_vram_available_bytes = 0;
  std::size_t host_ram_required_bytes = 0;
  std::size_t host_ram_available_bytes = 0;
  std::string summary;
  std::vector<std::string> warnings;
};

struct TelemetrySnapshot {
  bool loaded = false;
  bool busy = false;
  std::string state = "unloaded";  // "unloaded" | "loading" | "loaded" | "unloading" | "error"
  int active_requests = 0;
  std::size_t primary_vram_used_bytes = 0;
  std::size_t sidecar_vram_used_bytes = 0;
  std::size_t host_ram_used_bytes = 0;
  int kv_used_tokens = 0;
  int kv_max_tokens = 0;
  double last_prefill_tps = 0.0;
  double last_decode_tps = 0.0;
  double spec_accept_rate = 0.0;
  double l1_hit_rate = 0.0;
  double l1_plus_l2_hit_rate = 0.0;
  int active_steering_count = 0;
  int active_sculpt_lock_count = 0;
  int active_loop_passes = 0;
  float effective_temp = 0.0f;
  bool lora_loaded = false;
  float lora_scale = 0.0f;
  std::string lora_name;
  std::string lora_mode;
  std::size_t lora_vram_bytes = 0;
  std::string last_error;
};

// Calibrated decision / logprob evaluation (compatible with shared /v1/decisions)
struct DecisionChoice {
  std::string label;
  std::vector<int32_t> token_ids;
};

struct DecisionRequest {
  Prompt prompt;
  std::vector<DecisionChoice> choices;
  bool return_entropy = true;
};

struct DecisionResult {
  std::vector<double> logprobs;
  std::vector<double> probs;
  int best_index = -1;
  double entropy = 0.0;
};

// Zero-output-token shared-prefix calibrated decision batch (full /v1/decisions & Auto-Think API)
struct DecisionBatchQuestion {
  std::string suffix_text;
  std::vector<std::vector<int32_t>> option_token_ids;
};

struct DecisionBatchItemResult {
  std::vector<float> option_logits;
  float full_logsumexp = 0.0f;
  int suffix_tokens = 0;
};

struct DecisionBatchReq {
  std::string system_prompt;
  std::string input_text;
  std::string messages_json;
  bool null_mode = false;
  bool enable_thinking = false;
  bool reuse_prefix = true;
  std::string answer_prefix;
  std::vector<DecisionBatchQuestion> questions;
};

struct DecisionBatchRes {
  std::vector<DecisionBatchItemResult> questions;
  int prefix_tokens = 0;
  int reused_prefix_tokens = 0;
  double prefix_ms = 0.0;
  double questions_ms = 0.0;
  bool cancelled = false;
};

}  // namespace autobrane
