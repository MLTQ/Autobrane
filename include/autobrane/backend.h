#pragma once

#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/mechinterp.h"
#include "autobrane/types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace autobrane {

class RSLensPack;
class TapStreamer;

enum ModelCaps : uint64_t {
  kCapText             = 1ULL << 0,
  kCapVision           = 1ULL << 1,
  kCapThinking         = 1ULL << 2,
  kCapSpeculative      = 1ULL << 3,
  kCapSidecarKV        = 1ULL << 4,
  kCapTieredMoE        = 1ULL << 5,
  kCapFirstTimePack    = 1ULL << 6,
  kCapSteering         = 1ULL << 7,
  kCapAblation         = 1ULL << 8,
  kCapSelfIE           = 1ULL << 9,
  kCapLexotomy         = 1ULL << 10,
  kCapLogitLens        = 1ULL << 11,
  kCapJacobianLens     = 1ULL << 12,
  kCapLoopDepth        = 1ULL << 13,
  kCapMultiSelfStrands = 1ULL << 14,
  kCapRSLensPack       = 1ULL << 15,
  kCapLora             = 1ULL << 16,
};

struct ModelInfo {
  std::string id;               // Registry key: "qwen4", "nemochonk", "deepseek", "muse", "inkling", "choir", "cascade"
  std::string family;           // Architecture family
  std::string display_name;     // Model brand name (no runner slang)
  std::string model_id;         // OpenAI /v1/models ID
  std::string theme_hex;        // Runner signature accent color
  int num_layers = 0;
  int hidden_dim = 0;
  int vocab_size = 0;
  int max_ctx = 0;
  std::vector<int> default_tap_layers;
  std::vector<std::string> tap_labels;
  uint64_t caps = 0;
};

class ModelBackend {
 public:
  virtual ~ModelBackend() = default;

  // Lifecycle (unload() must leave 0 B allocated across primary and optional sidecar GPUs)
  virtual ModelInfo info() const = 0;
  virtual BudgetReport plan_budget(const ProfileConfig& cfg,
                                   const HardwareInventory& hw) const = 0;
  virtual void load(const ProfileConfig& cfg, const HardwareInventory& hw,
                    ProgressCb progress = nullptr) = 0;
  virtual void unload() = 0;
  virtual bool is_loaded() const = 0;
  virtual TelemetrySnapshot telemetry() const = 0;

  // Generation & Calibrated Evaluation
  virtual GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                                 const TokenCallback& on_tokens,
                                 std::atomic<bool>& cancel) = 0;
  virtual DecisionResult eval_decisions(const DecisionRequest& req) = 0;
  virtual std::vector<int32_t> encode_plain_text(const std::string& /*text*/) const { return {}; }
  virtual DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                                std::atomic<bool>& /*cancel*/) {
    DecisionBatchRes out;
    out.questions.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      DecisionRequest dr;
      dr.prompt.raw_text = req.system_prompt + "\n\nContext:\n" +
                           (req.null_mode ? std::string("N/A") : req.input_text) + "\n\n" +
                           q.suffix_text + "\n" + req.answer_prefix;
      dr.prompt.enable_thinking = req.enable_thinking;
      for (const auto& tids : q.option_token_ids) {
        DecisionChoice ch;
        ch.token_ids = tids;
        dr.choices.push_back(std::move(ch));
      }
      const auto r = eval_decisions(dr);
      DecisionBatchItemResult item;
      item.option_logits.reserve(r.logprobs.size());
      for (double lp : r.logprobs) item.option_logits.push_back(static_cast<float>(lp));
      item.full_logsumexp = 0.0f;  // eval_decisions returns normalized logprobs
      out.questions.push_back(std::move(item));
    }
    return out;
  }
  virtual double eval_nll(std::span<const int32_t> tokens) = 0;
  virtual double eval_nll_from(std::span<const int32_t> tokens, int /*start_pos*/) {
    return eval_nll(tokens);
  }

  // Universal Mechinterp: Autobrane, Steering, SelfIE, Logit Lens, Jacobian Lens
  virtual ResidualBatch extract_residuals(const ResidualExtractReq& req) = 0;
  virtual SelfIEResult decode_peak(const SelfIEReq& req) = 0;
  virtual void set_steering(const std::vector<SteeringSpec>& specs) = 0;
  virtual void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) = 0;
  virtual void set_control_brane(const ControlBraneSpec& /*spec*/) {}
  virtual bool supports_control_brane() const { return false; }
  virtual BranchSteerResult branch_steer(const BranchSteerReq& req) = 0;
  virtual void set_lexotomy(const LexotomySpec& spec) = 0;
  virtual void set_tap_streamer(TapStreamer* streamer) = 0;

  virtual LogitLensResult run_logit_lens(const LogitLensReq& req) = 0;
  virtual JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) = 0;

  // Universal causal-patching, direct logit projection & token decode hooks
  virtual std::string decode_token_text(int32_t /*token_id*/) const { return {}; }
  virtual std::vector<float> project_residuals_to_logits(std::span<const float> /*vecs_f32*/,
                                                         int /*count*/) {
    return {};
  }
  virtual PatchedForwardResult eval_patched_forward(const PatchedForwardReq& /*req*/) {
    return {};
  }

  // Optional family extensions
  virtual const RSLensPack* rs_lens_pack() const { return nullptr; }
  virtual ChoirExtension* choir_ext() { return nullptr; }
  virtual LoopExtension* loop_ext() { return nullptr; }
  virtual LoraExtension* lora_ext() { return nullptr; }
};

using BackendFactoryFn = std::function<std::unique_ptr<ModelBackend>(const ProfileConfig&)>;

// Auto-detects checkpoint family from config.json / params.json / manifest files.
std::string detect_checkpoint_family(const std::filesystem::path& model_dir);

// Global registry of compiled model backends.
class BackendRegistry {
 public:
  static BackendRegistry& instance();

  void register_family(const std::string& family, BackendFactoryFn factory);
  [[nodiscard]] bool has_family(const std::string& family) const;
  [[nodiscard]] std::vector<std::string> families() const;
  std::unique_ptr<ModelBackend> create(const ProfileConfig& cfg) const;

 private:
  BackendRegistry() = default;
  std::map<std::string, BackendFactoryFn> factories_;
};

// Registers all compiled-in backends (muse_glimmer, nemochonk, qwen4, deepseek_v4, inkling, choir, nemotron_cascade).
void register_builtin_backends();

}  // namespace autobrane
