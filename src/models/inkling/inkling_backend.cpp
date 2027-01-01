#include "inkling_backend.h"

#include "autobrane/decision_api.h"
#include "core/cuda_check.h"
#include "core/tap_stream.h"
#include "interp/breath_bridge.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"

#include "image/image.h"
#include "ingine/generator.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace autobrane {
namespace {

constexpr int kInklingHidden = 2304;
constexpr int kInklingVocab = 200058;
constexpr int kInklingLoopStart = 6;
constexpr int kInklingLoopEnd = 18;
constexpr int kInklingLayers = 24;

constexpr int kInklingMaxPasses = 18;

int num_visits_for_passes(int passes) {
  const int p = std::clamp(passes, 3, kInklingMaxPasses);
  return kInklingLoopStart + (kInklingLoopEnd - kInklingLoopStart) * p + (kInklingLayers - kInklingLoopEnd);
}

std::vector<int> default_taps_for_passes(int passes) {
  const int p = std::clamp(passes, 3, kInklingMaxPasses);
  const int nv = num_visits_for_passes(p);
  return {5, 6 + 12 + 5, 6 + (p - 1) * 12 + 11, nv - 1};
}

std::vector<std::string> default_tap_labels_for_passes(int passes) {
  const int p = std::clamp(passes, 3, kInklingMaxPasses);
  return {"D0_L5", "D1_L11p1", "D2_L17p" + std::to_string(p - 1), "D3_final"};
}

std::string visit_label(int v, int passes) {
  const int nv = num_visits_for_passes(passes);
  if (v < 0 || v >= nv) return "D3_final";
  if (v < kInklingLoopStart) return "V" + std::to_string(v) + "_L" + std::to_string(v);
  const int loop_span = (kInklingLoopEnd - kInklingLoopStart) * passes;
  if (v < kInklingLoopStart + loop_span) {
    const int rem = v - kInklingLoopStart;
    const int pass = rem / (kInklingLoopEnd - kInklingLoopStart);
    const int layer = kInklingLoopStart + rem % (kInklingLoopEnd - kInklingLoopStart);
    return "V" + std::to_string(v) + "_L" + std::to_string(layer) + "p" + std::to_string(pass);
  }
  const int layer = kInklingLoopEnd + (v - (kInklingLoopStart + loop_span));
  return "V" + std::to_string(v) + "_L" + std::to_string(layer);
}

bool has_drafter_files(const std::filesystem::path& model_dir) {
  if (model_dir.empty() || !std::filesystem::exists(model_dir)) return false;
  if (std::filesystem::exists(model_dir / "dspark.safetensors") ||
      std::filesystem::exists(model_dir / "drafter.safetensors") ||
      std::filesystem::exists(model_dir / "draft")) {
    return true;
  }
  const auto idx = model_dir / "model.safetensors.index.json";
  if (std::filesystem::exists(idx)) {
    try {
      std::ifstream ifs(idx);
      auto j = nlohmann::json::parse(ifs);
      if (j.contains("weight_map") && j["weight_map"].is_object()) {
        for (const auto& [k, _] : j["weight_map"].items()) {
          if (k.find("draft") != std::string::npos || k.find("dspark") != std::string::npos) return true;
        }
      }
    } catch (...) {
    }
  }
  return false;
}

bool has_vision_files(const std::filesystem::path& model_dir) {
  if (model_dir.empty() || !std::filesystem::exists(model_dir)) return false;
  const auto idx = model_dir / "model.safetensors.index.json";
  if (std::filesystem::exists(idx)) {
    try {
      std::ifstream ifs(idx);
      auto j = nlohmann::json::parse(ifs);
      if (j.contains("weight_map") && j["weight_map"].is_object()) {
        for (const auto& [k, _] : j["weight_map"].items()) {
          if (k.find("vision") != std::string::npos) return true;
        }
      }
    } catch (...) {
    }
  }
  return false;
}

class InklingBackend final : public ModelBackend, public LoopExtension, public LoraExtension {
 public:
  explicit InklingBackend(ProfileConfig cfg) : cfg_(std::move(cfg)) {
    active_passes_ = (cfg_.loop_passes >= 3 && cfg_.loop_passes <= kInklingMaxPasses) ? cfg_.loop_passes : 3;
    init_breath_from_profile_locked(cfg_);
  }

  ~InklingBackend() override {
    try {
      unload();
    } catch (...) {
    }
  }

  ModelInfo info() const override {
    std::lock_guard<std::mutex> lk(mu_);
    const int p = gen_ ? gen_->loop_passes() : active_passes_;
    ModelInfo mi;
    mi.id = cfg_.id.empty() ? "inkling" : cfg_.id;
    mi.family = "inkling";
    mi.display_name = cfg_.display_name.empty() ? "Inkling-2" : cfg_.display_name;
    mi.model_id = !cfg_.model_id.empty()
                      ? cfg_.model_id
                      : (cfg_.ablation_path.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated");
    mi.theme_hex = "#38BDF8";
    mi.num_layers = num_visits_for_passes(p);
    mi.hidden_dim = kInklingHidden;
    mi.vocab_size = kInklingVocab;
    mi.max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 131072;
    mi.default_tap_layers = default_taps_for_passes(p);
    mi.tap_labels = default_tap_labels_for_passes(p);
    mi.caps = kCapText | kCapVision | kCapThinking | kCapSpeculative | kCapSidecarKV | kCapSteering | kCapAblation |
              kCapSelfIE | kCapLexotomy | kCapLogitLens | kCapJacobianLens | kCapLoopDepth | kCapLora |
              (rs_lens_.loaded() ? kCapRSLensPack : 0ULL);
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport r;
    const int passes = (cfg.loop_passes >= 3 && cfg.loop_passes <= kInklingMaxPasses) ? cfg.loop_passes : 3;
    const int ctx = cfg.max_ctx > 0 ? cfg.max_ctx : 131072;
    const int nf = 1 + 2 * passes + 1;
    const bool use_sidecar = cfg.enable_sidecar_kv && hw.has_sidecar_gpu() && cfg.kv_format != "fp8" &&
                             cfg.kv_format != "field";

    // Base Inkling-2-Mini weights: ~14.4 GiB NVFP4 experts + dense spine (~1.2 GiB FP8 or ~2.3 GiB BF16)
    std::size_t weights_b = 14400ULL * 1024 * 1024;
    if (!cfg.spine_fp8) weights_b += 1100ULL * 1024 * 1024;
    if (!cfg.embed_cpu) weights_b += 950ULL * 1024 * 1024;
    if (cfg.enable_vision) weights_b += 640ULL * 1024 * 1024;
    if (cfg.enable_spec) weights_b += 550ULL * 1024 * 1024;
    if (!cfg.lora_path.empty() && cfg.lora_mode != "merge") {
      // Runtime LoRA: ~1.0-1.2 GiB in auto/fp8, ~2.0 GiB in bf16 for full MoE+attn grafts
      weights_b += (cfg.lora_dtype == "bf16") ? (2048ULL * 1024 * 1024) : (1200ULL * 1024 * 1024);
    }

    // KV cache bytes across full visits
    std::size_t bytes_per_tok_full = 0;
    if (cfg.kv_format == "bf16") {
      bytes_per_tok_full = static_cast<std::size_t>(nf) * 2ULL * 1024ULL * 2ULL;
    } else if (cfg.kv_format == "fp8") {
      bytes_per_tok_full = static_cast<std::size_t>(nf) * 2ULL * 1024ULL;
    } else if (cfg.kv_format == "tq4") {
      bytes_per_tok_full = static_cast<std::size_t>(nf) * 2ULL * 528ULL;
    } else {
      // LoopDelta-TQ default: L5 + L23 anchors + 2 TQ4 anchors per breath (L11 & L17)
      const int bl = (cfg.breath_len > 0 && cfg.breath_len <= passes) ? cfg.breath_len : 0;
      const int n_breaths = (bl > 0) ? ((passes + bl - 1) / bl) : 1;
      const std::size_t anchors = std::min<std::size_t>(nf, static_cast<std::size_t>(2 + 2 * n_breaths));
      const std::size_t deltas = static_cast<std::size_t>(nf) - anchors;
      bytes_per_tok_full = 2ULL * (anchors * 528ULL + deltas * 288ULL);
    }
    const std::size_t full_kv_b = (cfg.kv_format == "field")
                                      ? (256ULL * 1024 * 1024)
                                      : (static_cast<std::size_t>(ctx) * bytes_per_tok_full);
    const std::size_t scratch_and_sliding_b = 1400ULL * 1024 * 1024;

    r.primary_vram_required_bytes = weights_b + scratch_and_sliding_b + (use_sidecar ? 0ULL : full_kv_b);
    r.primary_vram_available_bytes = hw.usable_primary_vram();
    r.sidecar_vram_required_bytes = use_sidecar ? (full_kv_b + 128ULL * 1024 * 1024) : 0ULL;
    r.sidecar_vram_available_bytes =
        (hw.sidecar() && hw.sidecar()->free_vram_bytes > 0) ? hw.sidecar()->free_vram_bytes : 0ULL;
    r.host_ram_required_bytes = cfg.embed_cpu ? (1200ULL * 1024 * 1024) : (256ULL * 1024 * 1024);
    r.host_ram_available_bytes = hw.usable_host_ram();

    r.fits = (r.primary_vram_available_bytes >= r.primary_vram_required_bytes) &&
             (!use_sidecar || r.sidecar_vram_available_bytes >= r.sidecar_vram_required_bytes);
    r.summary = "Inkling-2 (" + std::to_string(passes) + "-pass, ctx=" + std::to_string(ctx) +
                (use_sidecar ? ", dual-GPU sidecar KV" : ", single-GPU") + ")";
    if (!r.fits) {
      r.warnings.push_back("Estimated VRAM exceeds currently available GPU memory; consider embed_cpu=true or smaller max_ctx.");
    }
    return r;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw, ProgressCb progress) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (loaded_) return;
    cfg_ = cfg;
    state_str_ = "loading";
    last_error_.clear();

    try {
      if (!hw.has_primary_gpu()) {
        throw std::runtime_error("Inkling-2 requires a CUDA GPU (none detected)");
      }
      if (cfg_.model_dir.empty() || !std::filesystem::exists(cfg_.model_dir)) {
        throw std::runtime_error("Inkling-2 model directory not found: " + cfg_.model_dir.string());
      }
      if (progress) progress(0.05, "Loading Inkling-2 tokenizer and chat template");

      chat_fmt_ = std::make_unique<ingine::text::ChatFormat>(ingine::text::ChatFormat::load(cfg_.model_dir));

      ingine::model::RuntimeOptions opt;
      opt.primary_device = hw.primary_device;
      const bool use_sidecar = cfg_.enable_sidecar_kv && hw.has_sidecar_gpu() && cfg_.kv_format != "fp8" &&
                               cfg_.kv_format != "field";
      opt.sidecar_device = use_sidecar ? hw.sidecar_device : -1;
      opt.model_dir = cfg_.model_dir;
      if (!cfg_.ablation_path.empty() && std::filesystem::exists(cfg_.ablation_path)) {
        opt.ablation = cfg_.ablation_path;
      }
      if (!cfg_.es_overlay_path.empty() && std::filesystem::exists(cfg_.es_overlay_path)) {
        opt.es_weights = cfg_.es_overlay_path;
      }
      if (!cfg_.lora_path.empty() && std::filesystem::exists(cfg_.lora_path)) {
        opt.lora_path = cfg_.lora_path;
        opt.lora_scale = cfg_.lora_scale;
        opt.lora_mode = cfg_.lora_mode.empty() ? "runtime" : cfg_.lora_mode;
        opt.lora_dtype = cfg_.lora_dtype.empty() ? "auto" : cfg_.lora_dtype;
      }
      opt.loop_passes = (cfg_.loop_passes >= 3 && cfg_.loop_passes <= kInklingMaxPasses) ? cfg_.loop_passes : 3;
      opt.max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 131072;
      opt.prefill_chunk = cfg_.prefill_chunk > 0 ? cfg_.prefill_chunk : 1024;
      opt.draft_ctx = cfg_.draft_ctx > 0 ? cfg_.draft_ctx : 8192;
      opt.dense_fp8 = cfg_.spine_fp8;
      opt.embed_cpu = cfg_.embed_cpu;

      if (cfg_.kv_format == "fp8") {
        opt.kv_fp8 = true;
      } else if (cfg_.kv_format == "tq4") {
        opt.kv_tq4 = true;
      } else if (cfg_.kv_format == "field") {
        opt.kv_field = true;
      } else if (cfg_.kv_format == "bf16") {
        // leave all quantized KV flags false
      } else {
        opt.kv_loopdelta = true;
      }
      opt.kv_sidecar = use_sidecar;

      if (!cfg_.expert_pack_path.empty() && std::filesystem::exists(cfg_.expert_pack_path)) {
        opt.experts_quant = cfg_.expert_pack_path;
      } else if (cfg_.experts_quant == "nvfp4") {
        opt.experts_fp4 = 4;
      }

      opt.spec = cfg_.enable_spec && has_drafter_files(cfg_.model_dir);
      opt.vision = cfg_.enable_vision && has_vision_files(cfg_.model_dir);
      opt.tap_socket.clear();  // Managed externally via Autobrane shared TapStreamer
      opt.tap_all_visits = true;
      opt.start_unloaded = false;

      if (progress) progress(0.20, "Loading Inkling-2 weights and capturing CUDA graphs");
      gen_ = ingine::model::make_generator(opt);
      active_passes_ = gen_->loop_passes();
      primary_dev_ = gen_->primary_device_id();
      sidecar_dev_ = gen_->sidecar_device_id();
      if (tap_streamer_) {
        push_tap_sink_locked();
      }

      if (!cfg_.rs_lens_path.empty() && std::filesystem::exists(cfg_.rs_lens_path)) {
        try {
          rs_lens_.load(cfg_.rs_lens_path, num_visits_for_passes(active_passes_), kInklingHidden);
        } catch (const std::exception& ex) {
          spdlog::warn("[inkling] Ignoring R/S-Lens pack {}: {}", cfg_.rs_lens_path.string(), ex.what());
        }
      }

      // Re-apply any steering, sculpt locks, breath config, or lexotomy configured prior to load.
      push_combined_pins_locked();
      if (breath_spec_.breath_len == 0 && breath_spec_.rank == 0 && breath_spec_.bridge_path.empty() &&
          (cfg_.breath_len > 0 || cfg_.breath_beta > 0.0f || !cfg_.breath_bridge_path.empty())) {
        init_breath_from_profile_locked(cfg_);
      }
      if (!breath_spec_.bridge_path.empty() && breath_spec_.A.empty()) {
        try {
          hydrate_bridge_from_path_locked(breath_spec_);
        } catch (const std::exception& ex) {
          spdlog::warn("[inkling] Ignoring breath bridge {}: {}", breath_spec_.bridge_path, ex.what());
        }
      }
      if (breath_spec_.breath_len > 0 || breath_spec_.beta > 0.0f || breath_spec_.rank > 0) {
        gen_->set_loop_breath(to_ingine_breath(breath_spec_));
      }
      if (!lexotomy_.token_ids.empty()) {
        gen_->set_logit_biases(lexotomy_.token_ids, lexotomy_.biases);
      }

      loaded_ = true;
      state_str_ = "loaded";
      if (progress) progress(1.0, "Inkling-2 ready");
    } catch (const std::exception& ex) {
      last_error_ = ex.what();
      state_str_ = "error";
      gen_.reset();
      chat_fmt_.reset();
      rs_lens_.unload();
      loaded_ = false;
      throw;
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    state_str_ = "unloading";
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    if (gen_) {
      gen_->unload();
      gen_.reset();
    }
    chat_fmt_.reset();
    rs_lens_.unload();
    last_prompt_and_gen_ids_.clear();
    loaded_ = false;
    primary_dev_ = -1;
    sidecar_dev_ = -1;
    state_str_ = "unloaded";
  }

  bool is_loaded() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return loaded_ && gen_ && gen_->is_loaded();
  }

  TelemetrySnapshot telemetry() const override {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot t;
    t.loaded = loaded_ && gen_ && gen_->is_loaded();
    t.busy = busy_.load(std::memory_order_acquire);
    t.state = state_str_;
    t.active_requests = t.busy ? 1 : 0;
    t.kv_max_tokens = cfg_.max_ctx > 0 ? cfg_.max_ctx : 131072;
    t.kv_used_tokens = t.loaded ? gen_->kv_used_tokens() : 0;
    t.last_prefill_tps = last_prefill_tps_;
    t.last_decode_tps = last_decode_tps_;
    t.spec_accept_rate = last_spec_accept_rate_;
    t.active_steering_count = static_cast<int>(steering_specs_.size());
    t.active_sculpt_lock_count = static_cast<int>(sculpt_locks_.size());
    t.active_loop_passes = t.loaded ? gen_->loop_passes() : active_passes_;
    t.effective_temp = last_effective_temp_;
    if (t.loaded) {
      const auto ls = gen_->get_lora();
      t.lora_loaded = ls.loaded;
      t.lora_scale = ls.scale;
      t.lora_name = ls.name;
      t.lora_mode = ls.mode;
      t.lora_vram_bytes = ls.vram_bytes;
    }
    t.last_error = last_error_;

    if (t.loaded) {
      int prev = -1;
      cudaGetDevice(&prev);
      auto used_on = [](int dev) -> std::size_t {
        if (dev < 0) return 0;
        if (cudaSetDevice(dev) != cudaSuccess) return 0;
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
        return total_b > free_b ? (total_b - free_b) : 0;
      };
      t.primary_vram_used_bytes = used_on(primary_dev_);
      if (sidecar_dev_ >= 0 && sidecar_dev_ != primary_dev_) {
        t.sidecar_vram_used_bytes = used_on(sidecar_dev_);
      }
      if (prev >= 0) cudaSetDevice(prev);
    }
    return t;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params, const TokenCallback& on_tokens,
                         std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prefill_ids;
    std::vector<ingine::model::PromptImage> prompt_images;
    prepare_prompt_locked(prompt, prompt_ids, prefill_ids, prompt_images);

    ingine::model::Sampling smp = make_sampling(params.sampling);
    if (params.think_budget >= 0) {
      smp.max_think_tokens = params.think_budget;
    } else if (prompt.enable_thinking.has_value() && !(*prompt.enable_thinking)) {
      smp.max_think_tokens = 0;
    }
    std::vector<int32_t> stop_ids = chat_fmt_->stop_ids();
    for (int32_t sid : params.stop_ids) {
      if (std::find(stop_ids.begin(), stop_ids.end(), sid) == stop_ids.end()) stop_ids.push_back(sid);
    }

    struct TapSuppressGuard {
      TapStreamer* ts;
      bool prev;
      bool active;
      ~TapSuppressGuard() {
        if (active && ts) ts->set_suppressed(prev);
      }
    } tap_guard{tap_streamer_, tap_streamer_ ? tap_streamer_->suppressed() : false,
                !params.stream_taps && tap_streamer_ != nullptr};
    if (!params.stream_taps && tap_streamer_) {
      tap_streamer_->set_suppressed(true);
    }

    auto parser = chat_fmt_->parser(prefill_ids, params.stop_strings);
    std::vector<int32_t> generated_ids;
    generated_ids.reserve(static_cast<std::size_t>(std::max(1, params.max_new_tokens)));

    ingine::model::Prompt ip;
    ip.ids = prompt_ids;
    ip.images = prompt_images;

    const auto gs = gen_->generate(
        ip, params.max_new_tokens, smp, stop_ids, [&](std::span<const int32_t> toks) -> bool {
          for (int32_t tid : toks) {
            if (cancel.load(std::memory_order_acquire)) return false;
            generated_ids.push_back(tid);
            const auto deltas = parser.feed(tid);
            if (on_tokens) {
              for (const auto& d : deltas) {
                TokenDelta td;
                td.token_id = tid;
                td.text = d.content;
                td.reasoning_text = d.reasoning_content;
                td.is_thinking = !d.reasoning_content.empty();
                if (d.tool_call.has_value()) {
                  td.tool_calls.push_back(ToolCall{
                      d.tool_call->index,
                      d.tool_call->id.value_or(std::string{}),
                      d.tool_call->name.value_or(std::string{}),
                      d.tool_call->arguments});
                }
                if (!on_tokens(td)) return false;
              }
            }
            if (parser.finished()) return false;
          }
          return !cancel.load(std::memory_order_acquire);
        });

    const auto tail_deltas = parser.finish();
    if (on_tokens) {
      for (const auto& d : tail_deltas) {
        TokenDelta td;
        td.token_id = -1;
        td.text = d.content;
        td.reasoning_text = d.reasoning_content;
        td.is_thinking = !d.reasoning_content.empty();
        if (d.tool_call.has_value()) {
          td.tool_calls.push_back(ToolCall{
              d.tool_call->index,
              d.tool_call->id.value_or(std::string{}),
              d.tool_call->name.value_or(std::string{}),
              d.tool_call->arguments});
        }
        on_tokens(td);
      }
    }

    const auto comp = parser.result();
    GenerateStats out;
    out.prompt_tokens = gs.prompt_tokens;
    out.reused_tokens = gs.reused_tokens;
    out.generated_tokens = gs.generated_tokens;
    out.prefill_seconds = gs.prefill_seconds;
    out.decode_seconds = gs.decode_seconds;
    out.spec_rounds = gs.spec_rounds;
    out.spec_accepted = gs.spec_accepted;
    out.full_text = comp.content;
    out.full_reasoning = comp.reasoning_content;
    out.tool_calls.reserve(comp.tool_calls.size());
    for (std::size_t i = 0; i < comp.tool_calls.size(); ++i) {
      out.tool_calls.push_back(ToolCall{
          static_cast<int>(i), comp.tool_calls[i].id, comp.tool_calls[i].name,
          comp.tool_calls[i].arguments});
    }
    out.finish_reason = comp.finish_reason.value_or(
        !out.tool_calls.empty()
            ? "tool_calls"
            : ((gs.generated_tokens >= params.max_new_tokens) ? "length" : "stop"));

    last_prompt_and_gen_ids_ = prompt_ids;
    last_prompt_and_gen_ids_.insert(last_prompt_and_gen_ids_.end(), generated_ids.begin(), generated_ids.end());
    last_prefill_tps_ = out.prefill_tps();
    last_decode_tps_ = out.decode_tps();
    last_spec_accept_rate_ =
        (gs.spec_rounds > 0) ? (static_cast<double>(gs.spec_accepted) / static_cast<double>(gs.spec_rounds)) : 0.0;
    last_effective_temp_ = params.sampling.temperature;
    return out;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prefill_ids;
    std::vector<ingine::model::PromptImage> prompt_images;
    prepare_prompt_locked(req.prompt, prompt_ids, prefill_ids, prompt_images);

    ingine::model::DecisionQuestionTokens q;
    q.option_token_ids.reserve(req.choices.size());
    for (const auto& ch : req.choices) {
      if (!ch.token_ids.empty()) {
        q.option_token_ids.push_back(ch.token_ids);
      } else {
        auto enc = chat_fmt_->tokenizer().encode(ch.label, false);
        if (enc.empty()) enc.push_back(0);
        q.option_token_ids.push_back({enc.front()});
      }
    }

    ingine::model::Prompt ip;
    ip.ids = prompt_ids;
    ip.images = prompt_images;
    const auto batch = gen_->score_decision_batch(ip, {q}, true);

    DecisionResult res;
    if (batch.questions.empty()) return res;
    const auto& ql = batch.questions.front();
    const std::size_t K = ql.option_logits.size();
    res.logprobs.resize(K);
    res.probs.resize(K);
    double mx = -1e300;
    for (std::size_t i = 0; i < K; ++i) {
      res.logprobs[i] = static_cast<double>(ql.option_logits[i]) - static_cast<double>(ql.full_logsumexp);
      if (res.logprobs[i] > mx) {
        mx = res.logprobs[i];
        res.best_index = static_cast<int>(i);
      }
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < K; ++i) {
      res.probs[i] = std::exp(res.logprobs[i] - mx);
      sum += res.probs[i];
    }
    double ent = 0.0;
    for (std::size_t i = 0; i < K; ++i) {
      res.probs[i] /= std::max(sum, 1e-300);
      if (req.return_entropy && res.probs[i] > 1e-12) ent -= res.probs[i] * std::log(res.probs[i]);
    }
    res.entropy = ent;
    return res;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    return chat_fmt_->tokenizer().encode(text, /*allow_special=*/false);
  }

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    if (cancel.load(std::memory_order_acquire)) {
      DecisionBatchRes r;
      r.cancelled = true;
      return r;
    }

    const auto& tok = chat_fmt_->tokenizer();
    auto append_special = [&](std::vector<int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = tok.encode(s, /*allow_special=*/true);
      dst.insert(dst.end(), t.begin(), t.end());
    };
    auto append_data = [&](std::vector<int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = tok.encode(s, /*allow_special=*/false);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    std::vector<int32_t> prefix_ids;
    if (!req.null_mode && !req.messages_json.empty()) {
      auto msgs = nlohmann::ordered_json::parse(req.messages_json);
      ingine::text::ChatOptions opts;
      opts.enable_thinking = false;
      const auto rendered = chat_fmt_->render(msgs, nullptr, opts);
      prefix_ids = rendered.ids;
      append_special(prefix_ids, "<|im_start|>user\n");
    } else {
      if (!req.system_prompt.empty()) {
        append_special(prefix_ids, "<|im_start|>system\n");
        append_data(prefix_ids, req.system_prompt);
        append_special(prefix_ids, "<|im_end|>\n");
      }
      append_special(prefix_ids, "<|im_start|>user\n");
      append_data(prefix_ids, std::string("Context:\n") +
                                  (req.null_mode ? std::string(decision_api::kNullContextPlaceholder)
                                                 : req.input_text) +
                                  "\n\n");
    }

    std::vector<ingine::model::DecisionQuestionTokens> qtoks;
    qtoks.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      ingine::model::DecisionQuestionTokens qt;
      append_data(qt.suffix_tokens, q.suffix_text);
      append_special(qt.suffix_tokens, "<|im_end|>\n<|im_start|>assistant\n");
      append_special(qt.suffix_tokens,
                     req.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
      if (!req.answer_prefix.empty()) append_data(qt.suffix_tokens, req.answer_prefix);
      qt.option_token_ids = q.option_token_ids;
      qtoks.push_back(std::move(qt));
    }

    ingine::model::Prompt ip;
    ip.ids = prefix_ids;
    const auto batch = gen_->score_decision_batch(ip, qtoks, req.reuse_prefix);
    DecisionBatchRes out;
    out.prefix_tokens = batch.prefix_tokens;
    out.reused_prefix_tokens = batch.reused_prefix_tokens;
    out.prefix_ms = batch.prefix_ms;
    out.questions_ms = batch.questions_ms;
    out.questions.reserve(batch.questions.size());
    for (std::size_t i = 0; i < batch.questions.size(); ++i) {
      DecisionBatchItemResult item;
      item.option_logits = batch.questions[i].option_logits;
      item.full_logsumexp = batch.questions[i].full_logsumexp;
      item.suffix_tokens =
          (i < qtoks.size()) ? static_cast<int>(qtoks[i].suffix_tokens.size()) : 0;
      out.questions.push_back(std::move(item));
    }
    return out;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    return gen_->eval_nll(tokens);
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const int passes = gen_->loop_passes();
    const int nv = num_visits_for_passes(passes);
    std::vector<int> req_visits;
    if (req.layers.empty()) {
      req_visits.clear();  // extract_trajectory uses canonical 4 taps [D0_L5, D1_L11p1, D2_L17pLast, D3_final]
    } else {
      req_visits.reserve(req.layers.size());
      for (int l : req.layers) {
        if (l < 0 || l >= nv) req_visits.push_back(-1);
        else req_visits.push_back(l);
      }
    }

    ResidualBatch out;
    out.hidden_dim = kInklingHidden;
    const auto& tok = chat_fmt_->tokenizer();

    const std::size_t total_p = req.prompts.size();
    for (std::size_t pi = 0; pi < total_p; ++pi) {
      if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
      const std::string& ptxt = req.prompts[pi];
      auto ids = tok.encode(ptxt, true);
      if (ids.empty()) ids.push_back(0);
      const auto tr = gen_->extract_trajectory(ids, req_visits, /*as_fp32=*/true, /*apply_steering=*/false);
      const int L = tr.num_taps;
      const int T = tr.tokens;
      const int H = tr.hidden;

      if (out.num_layers == 0) {
        out.num_layers = L;
        out.layer_labels = tr.tap_names;
        if (req_visits.empty()) {
          out.layer_indices = default_taps_for_passes(passes);
        } else {
          out.layer_indices.reserve(req_visits.size());
          for (int v : req_visits) out.layer_indices.push_back(v < 0 ? nv - 1 : v);
        }
      }
      out.item_token_counts.push_back(T);

      if (req.pool == "all_tokens") {
        const std::size_t base = out.data.size();
        out.data.resize(base + static_cast<std::size_t>(T) * L * H);
        for (int t = 0; t < T; ++t) {
          out.token_ids.push_back(ids[static_cast<std::size_t>(t)]);
          out.token_texts.push_back(tok.decode_lossy(std::span<const int32_t>(&ids[static_cast<std::size_t>(t)], 1)));
          for (int d = 0; d < L; ++d) {
            const float* src = tr.fp32.data() + (static_cast<std::size_t>(d) * T + t) * H;
            float* dst = out.data.data() + base + (static_cast<std::size_t>(t) * L + d) * H;
            std::memcpy(dst, src, static_cast<std::size_t>(H) * sizeof(float));
          }
        }
        out.num_items += T;
      } else {
        const std::size_t base = out.data.size();
        out.data.resize(base + static_cast<std::size_t>(L) * H, 0.0f);
        for (int d = 0; d < L; ++d) {
          float* dst = out.data.data() + base + static_cast<std::size_t>(d) * H;
          if (req.pool == "last") {
            const float* src = tr.fp32.data() + (static_cast<std::size_t>(d) * T + (T - 1)) * H;
            std::memcpy(dst, src, static_cast<std::size_t>(H) * sizeof(float));
          } else {
            const float inv = 1.0f / static_cast<float>(std::max(1, T));
            for (int t = 0; t < T; ++t) {
              const float* src = tr.fp32.data() + (static_cast<std::size_t>(d) * T + t) * H;
              for (int c = 0; c < H; ++c) dst[c] += src[c];
            }
            for (int c = 0; c < H; ++c) dst[c] *= inv;
          }
        }
        ++out.num_items;
      }
      if (req.progress_cb && (((pi + 1) & 15) == 0 || pi + 1 == total_p)) {
        req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                        "Concepts " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
      }
    }
    return out;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    const auto& tok = chat_fmt_->tokenizer();
    std::vector<int32_t> prefix_ids;
    if (auto bos = tok.token_id("<|begin_of_text|>"); bos.has_value()) prefix_ids.push_back(*bos);
    const std::string p_txt =
        !req.prefix_override.empty()
            ? req.prefix_override
            : std::string(
                  "cat -> Domestic feline\n"
                  "photosynthesis -> Plant light energy conversion\n"
                  "Westphalia -> Early modern European sovereignty\n"
                  "qualia -> Subjective conscious experience\n");
    const std::string s_txt =
        !req.suffix_override.empty() ? req.suffix_override : std::string(" ->");
    auto p = tok.encode(p_txt, false);
    prefix_ids.insert(prefix_ids.end(), p.begin(), p.end());
    auto suffix_ids = tok.encode(s_txt, false);

    const auto ph_toks = tok.encode("X", false);
    const int32_t placeholder_id = ph_toks.empty() ? 1 : ph_toks[0];
    const auto nl_toks = tok.encode("\n", false);
    const int32_t nl_id = nl_toks.empty() ? -1 : nl_toks[0];
    const int32_t think_open_id = tok.token_id(ingine::text::CONTENT_THINKING).value_or(-1);

    std::vector<int32_t> stop_ids = chat_fmt_->stop_ids();
    auto add_stop = [&](std::string_view tag) {
      if (auto tid = tok.token_id(tag); tid.has_value()) {
        if (std::find(stop_ids.begin(), stop_ids.end(), *tid) == stop_ids.end()) stop_ids.push_back(*tid);
      }
    };
    add_stop(ingine::text::END_MESSAGE);
    add_stop(ingine::text::END_SAMPLING);
    add_stop(ingine::text::ENDOFTEXT);

    const int inject_block = req.inject_layer >= 0 ? req.inject_layer : 5;
    const auto dec = gen_->decode_patchscope(
        prefix_ids, placeholder_id, suffix_ids, req.residual, inject_block, std::max(1, req.max_tokens),
        /*patch_scale=*/1.0f, /*patch_blend=*/1.0f, stop_ids, nl_id, think_open_id);

    std::vector<int32_t> plain_ids;
    for (int32_t tid : dec.token_ids) {
      if (!tok.is_special(tid)) plain_ids.push_back(tid);
    }
    std::string clean = tok.decode_lossy(plain_ids);
    if (const auto p_nl = clean.find('\n'); p_nl != std::string::npos) clean.resize(p_nl);
    if (const auto p_ar = clean.find("->"); p_ar != std::string::npos && p_ar > 0) clean.resize(p_ar);
    auto is_trim = [](unsigned char ch) {
      return ch == ' ' || ch == '\t' || ch == '\r' || ch == '"' || ch == '\'' || ch == '`';
    };
    while (!clean.empty() && is_trim(static_cast<unsigned char>(clean.front()))) clean.erase(clean.begin());
    while (!clean.empty() && (is_trim(static_cast<unsigned char>(clean.back())) || clean.back() == '.')) {
      clean.pop_back();
    }

    SelfIEResult out;
    out.verbalization = std::move(clean);
    out.token_ids = dec.token_ids;
    out.latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    steering_specs_ = specs;
    push_combined_pins_locked();
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    sculpt_locks_ = locks;
    push_combined_pins_locked();
  }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const int nv = num_visits_for_passes(gen_->loop_passes());
    std::vector<int32_t> prefix;
    if (!last_prompt_and_gen_ids_.empty()) {
      const int cut = std::clamp(req.branch_pos + 1, 1, static_cast<int>(last_prompt_and_gen_ids_.size()));
      prefix.assign(last_prompt_and_gen_ids_.begin(), last_prompt_and_gen_ids_.begin() + cut);
    } else {
      prefix.push_back(chat_fmt_->tokenizer().token_id("<|begin_of_text|>").value_or(0));
    }

    ingine::model::BranchSteerOptions bopt;
    bopt.impulse_only = (req.mode == "impulse");
    bopt.suppress_prefill_taps = true;
    for (const auto& lk_spec : req.pins) {
      bopt.branch_pins.push_back(to_sculpt_pin(lk_spec, nv));
    }

    ingine::model::Sampling smp;
    smp.temperature = 0.7f;
    smp.top_p = 0.95f;
    smp.top_k = 64;
    const auto stop_ids = chat_fmt_->stop_ids();
    auto parser = chat_fmt_->parser({}, {});

    BranchSteerResult out;
    out.branch_pos = static_cast<int>(prefix.size()) - 1;
    out.hidden_dim = kInklingHidden;

    ingine::model::Prompt ip;
    ip.ids = prefix;
    gen_->generate_branch(ip, std::max(1, req.max_tokens), smp, stop_ids, bopt,
                          [&](std::span<const int32_t> toks) -> bool {
                            for (int32_t tid : toks) {
                              out.token_ids.push_back(tid);
                              (void)parser.feed(tid);
                              if (parser.finished()) return false;
                            }
                            return true;
                          });
    (void)parser.finish();
    const auto comp = parser.result();
    out.text = comp.content;
    out.reasoning = comp.reasoning_content;

    // Extract residual trajectory over the branched tokens for UI visualization.
    if (!out.token_ids.empty()) {
      std::vector<int32_t> full = prefix;
      full.insert(full.end(), out.token_ids.begin(), out.token_ids.end());
      const auto tr = gen_->extract_trajectory(full, {}, /*as_fp32=*/true, /*apply_steering=*/true);
      const int T_all = tr.tokens;
      const int T_b = static_cast<int>(out.token_ids.size());
      const int t0 = std::max(0, T_all - T_b);
      out.num_taps = tr.num_taps;
      out.taps_flat.resize(static_cast<std::size_t>(T_all - t0) * tr.num_taps * tr.hidden);
      for (int t = t0; t < T_all; ++t) {
        for (int d = 0; d < tr.num_taps; ++d) {
          const float* src = tr.fp32.data() + (static_cast<std::size_t>(d) * T_all + t) * tr.hidden;
          float* dst =
              out.taps_flat.data() + (static_cast<std::size_t>(t - t0) * tr.num_taps + d) * tr.hidden;
          std::memcpy(dst, src, static_cast<std::size_t>(tr.hidden) * sizeof(float));
        }
      }
    }
    return out;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    lexotomy_ = spec;
    if (gen_ && loaded_) {
      gen_->set_logit_biases(lexotomy_.token_ids, lexotomy_.biases);
    }
  }

  void set_tap_streamer(TapStreamer* streamer) override {
    std::lock_guard<std::mutex> lk(mu_);
    tap_streamer_ = streamer;
    if (gen_ && loaded_) {
      push_tap_sink_locked();
    }
  }

  void push_tap_sink_locked() {
    if (!gen_) return;
    if (!tap_streamer_) {
      gen_->set_external_tap_sink(nullptr, false);
      return;
    }
    TapStreamer* ts = tap_streamer_;
    // Ensure IMET advertises Inkling's exact 8 chronological live visit taps when all_visits=true.
    const int p = std::clamp(active_passes_, 3, kInklingMaxPasses);
    const int nv = num_visits_for_passes(p);
    TapStreamMetadata meta;
    meta.model_key = cfg_.id.empty() ? "inkling" : cfg_.id;
    meta.model_id = cfg_.model_id.empty() ? "inkling-2-mini-abliterated" : cfg_.model_id;
    meta.family = "inkling";
    meta.num_layers = nv;
    meta.hidden_dim = kInklingHidden;
    meta.vocab_size = kInklingVocab;
    meta.tap_layers = {5, 11, 17, 23, 29, 35, 41, nv - 1};
    meta.tap_labels = {"V5_L5", "V11_L11p0", "V17_L17p0", "V23_L11p1",
                       "V29_L17p1", "V35_L11p2", "V41_L17p2", "D3_final"};
    meta.loaded = true;
    meta.has_logits = true;
    meta.has_attn = false;
    ts->set_stream_metadata(std::move(meta));

    ingine::model::ExternalTapSink sink;
    sink.emit_host_bf16 = [ts](std::span<const std::uint16_t> taps_bf16, std::int32_t num_taps,
                               std::int32_t hidden_dim, std::uint16_t phase, std::int32_t token_id,
                               std::int32_t pos, std::uint16_t spec_accepted,
                               std::uint16_t spec_width, std::uint32_t meta_packed) {
      ts->emit_host_bf16(taps_bf16, num_taps, hidden_dim, static_cast<TapPhase>(phase), token_id,
                         pos, spec_accepted, spec_width, meta_packed);
    };
    sink.emit_tokens = [ts](std::uint16_t phase, std::int32_t pos,
                            std::span<const std::int32_t> tokens) {
      ts->emit_tokens(static_cast<TapPhase>(phase), pos, tokens);
    };
    sink.emit_logits = [ts](std::uint16_t phase, std::int32_t token_id, std::int32_t pos,
                            float entropy_nats, float top1_prob, float top2_margin,
                            float varentropy, float eff_temp, float selected_prob,
                            std::uint32_t flags) {
      TapLogitStats st;
      st.entropy_nats = entropy_nats;
      st.top1_prob = top1_prob;
      st.top2_margin = top2_margin;
      st.varentropy = varentropy;
      st.eff_temp = eff_temp;
      st.selected_prob = selected_prob;
      st.flags = flags;
      ts->emit_logits(static_cast<TapPhase>(phase), token_id, pos, st);
    };
    sink.emit_idle = [ts](std::int32_t pos) { ts->emit_idle(pos); };
    gen_->set_external_tap_sink(&sink, /*all_visits=*/true);
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> ids;
    std::vector<int32_t> prefill_ids;
    std::vector<ingine::model::PromptImage> imgs;
    prepare_prompt_locked(req.prompt, ids, prefill_ids, imgs);
    if (ids.empty()) ids.push_back(0);

    const int passes = gen_->loop_passes();
    const int nv = num_visits_for_passes(passes);
    std::vector<int> visits = req.layers;
    if (visits.empty()) {
      // Balanced depth stride across all visits + final normed hidden (-1)
      const int stride = std::max(1, nv / 16);
      for (int v = 0; v < nv; v += stride) visits.push_back(v);
      visits.push_back(-1);
    } else {
      for (int& v : visits) {
        if (v < 0 || v >= nv) v = -1;
      }
    }

    const auto tr = gen_->extract_trajectory(ids, visits, /*as_fp32=*/true, /*apply_steering=*/false);
    const int L = tr.num_taps;
    const int T = tr.tokens;
    const int H = tr.hidden;
    const int pos_start = std::max(0, T - std::max(1, req.max_positions));
    const int n_pos = T - pos_start;
    const auto& tok = chat_fmt_->tokenizer();

    LogitLensResult res;
    res.layers.reserve(visits.size());
    res.layer_labels.reserve(visits.size());
    for (int v : visits) {
      res.layers.push_back(v < 0 ? nv : v);
      res.layer_labels.push_back(visit_label(v, passes));
    }
    for (int t = pos_start; t < T; ++t) {
      res.prompt_token_ids.push_back(ids[static_cast<std::size_t>(t)]);
      res.prompt_token_texts.push_back(tok.decode_lossy(std::span<const int32_t>(&ids[static_cast<std::size_t>(t)], 1)));
    }

    // Gather [n_pos * L, H] FP32 residuals and project all rows to logits in batched GPU head calls.
    std::vector<float> flat_h(static_cast<std::size_t>(n_pos) * L * H);
    for (int p = 0; p < n_pos; ++p) {
      const int t = pos_start + p;
      for (int li = 0; li < L; ++li) {
        const float* src = tr.fp32.data() + (static_cast<std::size_t>(li) * T + t) * H;
        float* dst = flat_h.data() + (static_cast<std::size_t>(p) * L + li) * H;
        std::memcpy(dst, src, static_cast<std::size_t>(H) * sizeof(float));
      }
    }
    const auto all_logits = gen_->project_residuals_to_logits(flat_h, n_pos * L);

    auto dec_tok = [&tok](int32_t id) { return tok.decode_lossy(std::span<const int32_t>(&id, 1)); };

    res.cells.reserve(static_cast<std::size_t>(n_pos) * L);
    for (int p = 0; p < n_pos; ++p) {
      const std::size_t final_off = (static_cast<std::size_t>(p) * L + (L - 1)) * kInklingVocab;
      const auto final_probs =
          softmax_f32(std::span<const float>(all_logits.data() + final_off, kInklingVocab));
      for (int li = 0; li < L; ++li) {
        const std::size_t off = (static_cast<std::size_t>(p) * L + li) * kInklingVocab;
        res.cells.push_back(analyze_logit_lens_cell(
            res.layers[static_cast<std::size_t>(li)], p,
            std::span<const float>(all_logits.data() + off, kInklingVocab), final_probs, req.top_k,
            req.track_tokens, dec_tok));
      }
    }
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> ids;
    std::vector<int32_t> prefill_ids;
    std::vector<ingine::model::PromptImage> imgs;
    prepare_prompt_locked(req.prompt, ids, prefill_ids, imgs);
    if (ids.empty()) ids.push_back(0);

    const int T = static_cast<int>(ids.size());
    const int nv = num_visits_for_passes(gen_->loop_passes());
    const int src_l = std::clamp(req.src_layer, 0, nv - 1);
    const int dst_l = (req.dst_layer < 0 || req.dst_layer >= nv) ? -1 : std::max(src_l, req.dst_layer);
    const int tok_pos = req.token_pos < 0 ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);
    const int H = kInklingHidden;
    const auto& tok = chat_fmt_->tokenizer();
    auto dec_tok = [&tok](int32_t id) { return tok.decode_lossy(std::span<const int32_t>(&id, 1)); };

    auto decode_vocab = [&](const std::vector<float>& vec, int k) {
      const auto lg = gen_->project_residuals_to_logits(vec, 1);
      const auto pr = softmax_f32(lg);
      return analyze_logit_lens_cell(0, 0, lg, pr, k, {}, dec_tok).top_k;
    };

    if (req.mode == JacobianMode::RSLensCompare) {
      const auto base_h = gen_->eval_perturbed_layer(ids, src_l, src_l, tok_pos, {}, 0.0f);
      JacobianLensResult jr;
      jr.mode = JacobianMode::RSLensCompare;
      jr.src_layer = src_l;
      jr.dst_layer = dst_l < 0 ? nv : dst_l;
      jr.token_pos = tok_pos;
      jr.has_rs_pack = rs_lens_.loaded();
      jr.depth_band = RSLensPack::depth_band(src_l, nv);

      std::vector<float> r_out(H), s_out(H);
      rs_lens_.apply_r(src_l, base_h, r_out, req.hub_strip, rs_lens_.loaded() ? rs_lens_.final_rms() : 0.0f);
      rs_lens_.apply_s(src_l, base_h, s_out, req.hub_strip, false);
      const auto r_lg = gen_->project_residuals_to_logits(r_out, 1);
      jr.vocab_skew = RSLensPack::vocab_skew(r_lg);
      jr.r_lens_top = decode_vocab(r_out, req.top_k);
      jr.s_lens_top = decode_vocab(s_out, req.top_k);
      jr.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return jr;
    }

    // Measure baseline L2 norm at (src_l, tok_pos) to scale central finite-difference epsilon above BF16 ULP
    const auto base_src = gen_->eval_perturbed_layer(ids, src_l, src_l, tok_pos, {}, 0.0f);
    double s2 = 0.0;
    for (float v : base_src) s2 += static_cast<double>(v) * v;
    const float norm_h = static_cast<float>(std::sqrt(s2 + 1e-8));
    const float eps = std::max(1e-3f, std::max(0.05f, req.eps_scale) * norm_h);
    const float inv_2eps = 0.5f / eps;

    if (req.mode == JacobianMode::LayerSpectrum) {
      auto jvp_eval = [&](const std::vector<float>& v_in) -> std::vector<float> {
        const auto yp = gen_->eval_perturbed_layer(ids, src_l, dst_l, tok_pos, v_in, +eps);
        const auto ym = gen_->eval_perturbed_layer(ids, src_l, dst_l, tok_pos, v_in, -eps);
        std::vector<float> y(H);
        for (int i = 0; i < H; ++i) y[i] = (yp[i] - ym[i]) * inv_2eps;
        return y;
      };
      return solve_jacobian_spectrum_jvp(primary_dev_, H, src_l, dst_l < 0 ? nv : dst_l, tok_pos, req.rank,
                                         req.top_k, jvp_eval, decode_vocab);
    }

    if (req.mode == JacobianMode::TokenCausal) {
      const int max_t = std::min(T, 24);
      const int t_off = T - max_t;
      JacobianLensResult jr;
      jr.mode = JacobianMode::TokenCausal;
      jr.src_layer = src_l;
      jr.dst_layer = dst_l < 0 ? nv : dst_l;
      jr.token_pos = tok_pos;
      jr.causal_dim = max_t;
      jr.causal_matrix.assign(static_cast<std::size_t>(max_t) * max_t, 0.0f);
      for (int t = t_off; t < T; ++t) {
        jr.token_texts.push_back(dec_tok(ids[static_cast<std::size_t>(t)]));
      }

      std::mt19937_64 rng(2026);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> probe(H);
      double pn2 = 0.0;
      for (float& x : probe) {
        x = nd(rng);
        pn2 += static_cast<double>(x) * x;
      }
      const float pinv = static_cast<float>(1.0 / std::sqrt(std::max(pn2, 1e-12)));
      for (float& x : probe) x *= pinv;

      std::vector<float> yp_all, ym_all;
      for (int i = 0; i < max_t; ++i) {
        const int t1 = t_off + i;
        (void)gen_->eval_perturbed_layer(ids, src_l, dst_l, t1, probe, +eps, &yp_all, nullptr);
        (void)gen_->eval_perturbed_layer(ids, src_l, dst_l, t1, probe, -eps, &ym_all, nullptr);
        for (int j = i; j < max_t; ++j) {
          const int t2 = t_off + j;
          double n2 = 0.0;
          const float* p2 = yp_all.data() + static_cast<std::size_t>(t2) * H;
          const float* m2 = ym_all.data() + static_cast<std::size_t>(t2) * H;
          for (int c = 0; c < H; ++c) {
            const double d = static_cast<double>(p2[c] - m2[c]) * inv_2eps;
            n2 += d * d;
          }
          jr.causal_matrix[static_cast<std::size_t>(j) * max_t + i] = static_cast<float>(std::sqrt(n2));
        }
      }
      jr.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return jr;
    }

    // ConceptLogit mode: d logits / d beta_k along each probe direction
    JacobianLensResult jr;
    jr.mode = JacobianMode::ConceptLogit;
    jr.src_layer = src_l;
    jr.dst_layer = nv;
    jr.token_pos = tok_pos;
    std::vector<float> lg_p, lg_m;
    const int k = std::clamp(req.top_k, 1, 32);
    for (const auto& sp : req.probe_directions) {
      if (static_cast<int>(sp.direction.size()) != H) continue;
      (void)gen_->eval_perturbed_layer(ids, src_l, -1, tok_pos, sp.direction, +eps, nullptr, &lg_p);
      (void)gen_->eval_perturbed_layer(ids, src_l, -1, tok_pos, sp.direction, -eps, nullptr, &lg_m);
      std::vector<float> dlg(kInklingVocab);
      double n2 = 0.0;
      for (int v = 0; v < kInklingVocab; ++v) {
        dlg[v] = (lg_p[v] - lg_m[v]) * inv_2eps;
        n2 += static_cast<double>(dlg[v]) * dlg[v];
      }
      JacobianLensResult::ConceptSensitivity cs;
      cs.label = sp.label.empty() ? sp.slug : sp.label;
      cs.logit_l2_norm = static_cast<float>(std::sqrt(n2));
      std::vector<int> idx(kInklingVocab);
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return dlg[a] > dlg[b]; });
      for (int i = 0; i < k; ++i) {
        cs.top_promoted.push_back({idx[i], dec_tok(idx[i]), 0.0f, dlg[idx[i]]});
      }
      std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return dlg[a] < dlg[b]; });
      for (int i = 0; i < k; ++i) {
        cs.top_suppressed.push_back({idx[i], dec_tok(idx[i]), 0.0f, dlg[idx[i]]});
      }
      jr.concept_sensitivities.push_back(std::move(cs));
    }
    jr.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return jr;
  }

  const RSLensPack* rs_lens_pack() const override {
    return rs_lens_.loaded() ? &rs_lens_ : nullptr;
  }

  std::string decode_token_text(int32_t token_id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!chat_fmt_) return {};
    return chat_fmt_->tokenizer().decode_lossy(std::span<const int32_t>(&token_id, 1));
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    if (count <= 0 || vecs_f32.empty()) return {};
    return gen_->project_residuals_to_logits(vecs_f32, count);
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const int L = num_visits_for_passes(gen_->loop_passes());
    const int H = kInklingHidden;
    const int V = kInklingVocab;
    std::vector<std::int32_t> ids(req.token_ids.begin(), req.token_ids.end());
    const int T = static_cast<int>(ids.size());
    const int slot = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int src_l = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, L - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);

    std::vector<float> delta = req.delta_vec;
    float sc = req.scale;
    if (req.directional_ablate && src_l >= 0 && static_cast<int>(delta.size()) == H) {
      const auto base_h = gen_->eval_perturbed_layer(ids, -1, src_l, slot, {}, 0.0f);
      if (static_cast<int>(base_h.size()) == H) {
        double dot = 0.0;
        for (int i = 0; i < H; ++i) dot += static_cast<double>(base_h[i]) * delta[i];
        sc = (dot > 0.0) ? static_cast<float>(-req.scale * dot) : 0.0f;
      }
    }

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, L - 1);

    out.supported = true;
    out.hidden_dim = H;
    out.vocab_size = V;
    out.num_tokens = T;
    out.captured_layers = cap_layers;
    out.captured_residuals.resize(cap_layers.size() * static_cast<std::size_t>(T) * H, 0.0f);

    std::vector<float> final_all;
    for (std::size_t ci = 0; ci < cap_layers.size(); ++ci) {
      std::vector<float> h_all;
      (void)gen_->eval_perturbed_layer(ids, src_l, cap_layers[ci], slot, delta, sc, &h_all, nullptr);
      if (h_all.size() >= static_cast<std::size_t>(T) * H) {
        std::copy_n(h_all.data(), static_cast<std::size_t>(T) * H,
                    out.captured_residuals.data() + ci * static_cast<std::size_t>(T) * H);
        if (cap_layers[ci] == L - 1) final_all = h_all;
      }
    }
    if (req.return_logits) {
      std::vector<float> final_mixed;
      std::vector<float> direct_logits;
      (void)gen_->eval_perturbed_layer(
          ids, src_l, -1, slot, delta, sc, &final_mixed,
          (l_pos == T - 1) ? &direct_logits : nullptr);
      if (l_pos == T - 1 && !direct_logits.empty()) {
        out.logits = std::move(direct_logits);
      } else if (final_mixed.size() >= static_cast<std::size_t>(l_pos + 1) * H) {
        out.logits = gen_->project_residuals_to_logits(
            std::span<const float>(final_mixed.data() + static_cast<std::size_t>(l_pos) * H, H), 1);
      }
    }
    return out;
  }

  // ── LoopExtension ───────────────────────────────────────────────────────────────────────────

  LoopExtension* loop_ext() override { return this; }

  int loop_passes() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return (gen_ && loaded_) ? gen_->loop_passes() : active_passes_;
  }

  std::vector<int> supported_loop_passes() const override { return {3, 4, 5, 6, 7, 8, 9, 12, 15, 18}; }

  void set_loop_passes(int passes) override {
    if (passes < 3 || passes > kInklingMaxPasses) {
      throw std::invalid_argument("Inkling-2 supports loop_passes in 3.." + std::to_string(kInklingMaxPasses) +
                                  ", got " + std::to_string(passes));
    }
    std::lock_guard<std::mutex> lk(mu_);
    active_passes_ = passes;
    cfg_.loop_passes = passes;
    if (gen_ && loaded_) {
      if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
      gen_->set_loop_passes(passes);
      push_combined_pins_locked();
    }
  }

  bool supports_loop_breath() const override { return true; }

  LoopBreathSpec loop_breath() const override {
    std::lock_guard<std::mutex> lk(mu_);
    if (gen_ && loaded_) {
      auto s = from_ingine_breath(gen_->loop_breath());
      s.bridge_path = breath_spec_.bridge_path;
      s.bridge_lora_tag = breath_spec_.bridge_lora_tag;
      return s;
    }
    return breath_spec_;
  }

  void set_loop_breath(const LoopBreathSpec& spec) override {
    if (spec.breath_len < 0 || spec.breath_len > kInklingMaxPasses) {
      throw std::invalid_argument("Inkling-2 breath_len must be in 0.." + std::to_string(kInklingMaxPasses));
    }
    std::lock_guard<std::mutex> lk(mu_);
    LoopBreathSpec next = spec;
    if (!next.bridge_path.empty()) {
      const bool needs_materialize =
          next.A.empty() || next.B_T.empty() ||
          next.bridge_path != loaded_bridge_path_ ||
          (loaded_bridge_.has_value() && std::abs(next.alpha_id - breath_spec_.alpha_id) > 1e-6f);
      if (needs_materialize) {
        hydrate_bridge_from_path_locked(next);
      }
    } else if (next.rank == 0) {
      loaded_bridge_.reset();
      loaded_bridge_path_.clear();
      next.bridge_lora_tag.clear();
    } else {
      // Inline base64 bridge supplied directly
      loaded_bridge_.reset();
      loaded_bridge_path_.clear();
    }
    breath_spec_ = std::move(next);
    cfg_.breath_len = breath_spec_.breath_len;
    cfg_.breath_beta = breath_spec_.beta;
    cfg_.breath_mode = breath_spec_.mode;
    cfg_.breath_alpha_id = breath_spec_.alpha_id;
    cfg_.breath_bridge_path = breath_spec_.bridge_path;
    if (gen_ && loaded_) {
      if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
      gen_->set_loop_breath(to_ingine_breath(breath_spec_));
      push_combined_pins_locked();
    }
  }

  // ── LoraExtension ───────────────────────────────────────────────────────────────────────────

  LoraExtension* lora_ext() override { return this; }

  LoraStatus lora_status() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return lora_status_locked();
  }

  LoraStatus set_lora(const LoraLoadSpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.lora_path = spec.path;
    cfg_.lora_scale = spec.scale;
    cfg_.lora_mode = lora_mode_to_string(spec.mode);
    cfg_.lora_dtype = lora_dtype_to_string(spec.dtype);
    if (!loaded_ || !gen_) {
      return lora_status_locked();
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    ingine::model::LoraLoadRequest req;
    req.path = spec.path;
    req.scale = spec.scale;
    req.mode = cfg_.lora_mode;
    req.dtype = cfg_.lora_dtype;
    return from_ingine_lora(gen_->set_lora(req));
  }

  LoraStatus set_lora_scale(float scale) override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.lora_scale = scale;
    if (!loaded_ || !gen_) {
      return lora_status_locked();
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    return from_ingine_lora(gen_->set_lora_scale(scale));
  }

  LoraStatus clear_lora() override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.lora_path.clear();
    if (!loaded_ || !gen_) {
      return lora_status_locked();
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    return from_ingine_lora(gen_->clear_lora());
  }

 private:
  static LoraStatus from_ingine_lora(const ingine::model::LoraStateInfo& src) {
    LoraStatus out;
    out.supported = true;
    out.loaded = src.loaded;
    out.active = src.active;
    out.path = src.path;
    out.name = src.name;
    out.base_model = src.base_model;
    out.mode = src.mode;
    out.dtype = src.dtype;
    out.rank = src.rank;
    out.alpha = src.alpha;
    out.peft_scaling = src.peft_scaling;
    out.scale = src.scale;
    out.num_attn_adapters = src.num_attn_adapters;
    out.num_moe_adapters = src.num_moe_adapters;
    out.vram_bytes = src.vram_bytes;
    out.load_ms = src.load_ms;
    out.live_scale_supported = src.live_scale_supported;
    out.error = src.error;
    return out;
  }

  LoraStatus lora_status_locked() const {
    if (loaded_ && gen_) {
      return from_ingine_lora(gen_->get_lora());
    }
    LoraStatus out;
    out.supported = true;
    out.loaded = false;
    out.active = false;
    out.path = cfg_.lora_path.string();
    out.name = cfg_.lora_path.empty() ? std::string{} : cfg_.lora_path.filename().string();
    out.mode = cfg_.lora_mode.empty() ? "runtime" : cfg_.lora_mode;
    out.dtype = cfg_.lora_dtype.empty() ? "auto" : cfg_.lora_dtype;
    out.scale = cfg_.lora_scale;
    out.live_scale_supported = (out.mode != "merge");
    return out;
  }
  struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_release); }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
  };

  void ensure_loaded_locked() const {
    if (!loaded_ || !gen_ || !chat_fmt_) {
      throw std::runtime_error("Inkling-2 backend is not loaded");
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
  }

  static ingine::model::SculptPinSpec to_sculpt_pin(const SculptLockSpec& s, int num_visits) {
    ingine::model::SculptPinSpec p;
    p.id = s.id;
    p.label = s.label;
    p.strength = s.directional_ablate ? 0.0f : s.strength;
    p.ui_strength = s.strength;
    p.visit_start = std::clamp(s.layer_start, 0, num_visits - 1);
    p.visit_end = s.layer_end < 0 ? (num_visits - 1) : std::clamp(s.layer_end, p.visit_start, num_visits - 1);
    p.rms_distributed = true;
    p.directional_ablate = s.directional_ablate;
    p.ablate_beta = s.directional_ablate ? std::abs(s.strength) : 0.0f;
    p.vector = s.direction;
    return p;
  }

  static ingine::model::SculptPinSpec to_sculpt_pin(const SteeringSpec& s, int num_visits) {
    ingine::model::SculptPinSpec p;
    p.id = s.slug;
    p.label = s.label;
    p.strength = s.directional_ablate ? 0.0f : s.strength;
    p.ui_strength = s.strength;
    p.visit_start = std::clamp(s.layer_start, 0, num_visits - 1);
    p.visit_end = s.layer_end < 0 ? (num_visits - 1) : std::clamp(s.layer_end, p.visit_start, num_visits - 1);
    p.rms_distributed = s.rms_distributed;
    p.directional_ablate = s.directional_ablate;
    p.ablate_beta = s.directional_ablate ? std::abs(s.strength) : 0.0f;
    p.vector = s.direction;
    return p;
  }

  void push_combined_pins_locked() {
    if (!gen_) return;
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    const int nv = num_visits_for_passes(gen_->loop_passes());
    std::vector<ingine::model::SculptPinSpec> combined;
    combined.reserve(steering_specs_.size() + sculpt_locks_.size());
    for (const auto& s : steering_specs_) {
      if (static_cast<int>(s.direction.size()) == kInklingHidden) combined.push_back(to_sculpt_pin(s, nv));
    }
    for (const auto& l : sculpt_locks_) {
      if (static_cast<int>(l.direction.size()) == kInklingHidden) combined.push_back(to_sculpt_pin(l, nv));
    }
    gen_->set_sculpt_locks(combined);
  }

  static ingine::model::Sampling make_sampling(const SamplingParams& s) {
    ingine::model::Sampling out;
    out.temperature = s.temperature;
    out.thinking_temperature = s.thinking_temperature;
    out.top_p = s.top_p;
    out.top_k = s.top_k;
    out.repetition_penalty = s.repetition_penalty;
    out.frequency_penalty = s.frequency_penalty;
    out.presence_penalty = s.presence_penalty;
    out.dyn_temp = s.dyn_temp;
    out.dyn_temp_answer_only = s.dyn_temp_answer_only;
    out.dyn_temp_min = s.dyn_temp_min;
    out.dyn_temp_h_lo = s.dyn_temp_h_lo;
    out.dyn_temp_h_hi = s.dyn_temp_h_hi;
    out.dyn_temp_v_damp = s.dyn_temp_v_damp;
    out.thermal_kick = s.thermal_kick;
    out.seed = s.seed;
    return out;
  }

  void prepare_prompt_locked(const Prompt& prompt, std::vector<int32_t>& ids, std::vector<int32_t>& prefill_ids,
                             std::vector<ingine::model::PromptImage>& images) const {
    ids.clear();
    prefill_ids.clear();
    images.clear();

    if (!prompt.token_ids.empty()) {
      ids = prompt.token_ids;
    } else if (!prompt.messages_json.empty()) {
      try {
        auto msgs = nlohmann::ordered_json::parse(prompt.messages_json);
        nlohmann::ordered_json tools = nullptr;
        if (!prompt.tools_json.empty()) tools = nlohmann::ordered_json::parse(prompt.tools_json);
        ingine::text::ChatOptions opts;
        opts.enable_thinking = prompt.enable_thinking.value_or(cfg_.auto_think);
        if (prompt.reasoning_effort.has_value()) opts.reasoning_effort = *prompt.reasoning_effort;
        const auto rendered = chat_fmt_->render(msgs, tools, opts);
        ids = rendered.ids;
        prefill_ids = rendered.prefill_ids;
      } catch (const std::exception& ex) {
        spdlog::warn("[inkling] Chat template render fallback to raw_text: {}", ex.what());
        ids = chat_fmt_->tokenizer().encode(prompt.raw_text, true);
      }
    } else {
      ids = chat_fmt_->tokenizer().encode(prompt.raw_text, true);
    }

    // Attach optional RGB images (expanding placeholder slots if needed)
    for (const auto& img : prompt.images) {
      if (!img.rgb || img.width <= 0 || img.height <= 0) continue;
      ingine::model::PromptImage pi;
      pi.pos = img.pos;
      pi.width = img.width;
      pi.height = img.height;
      pi.rgb = img.rgb;
      images.push_back(std::move(pi));
    }
  }

  static ingine::model::LoopBreathConfig to_ingine_breath(const LoopBreathSpec& s) {
    ingine::model::LoopBreathConfig c;
    c.breath_len = s.breath_len;
    c.beta = s.beta;
    c.mode = s.mode;
    c.rank = s.rank;
    c.alpha_id = s.alpha_id;
    c.has_gate = s.has_gate;
    c.gate_b = s.gate_b;
    c.mu_in = s.mu_in;
    c.mu_out = s.mu_out;
    c.A = s.A;
    c.B_T = s.B_T;
    c.gate_w = s.gate_w;
    return c;
  }

  static LoopBreathSpec from_ingine_breath(const ingine::model::LoopBreathConfig& c) {
    LoopBreathSpec s;
    s.breath_len = c.breath_len;
    s.beta = c.beta;
    s.mode = c.mode;
    s.rank = c.rank;
    s.alpha_id = c.alpha_id;
    s.has_gate = c.has_gate;
    s.gate_b = c.gate_b;
    s.mu_in = c.mu_in;
    s.mu_out = c.mu_out;
    s.A = c.A;
    s.B_T = c.B_T;
    s.gate_w = c.gate_w;
    return s;
  }

  void hydrate_bridge_from_path_locked(LoopBreathSpec& spec) {
    if (spec.bridge_path.empty()) return;
    if (!loaded_bridge_.has_value() || loaded_bridge_path_ != spec.bridge_path) {
      loaded_bridge_ = load_breath_bridge_npz(spec.bridge_path);
      loaded_bridge_path_ = spec.bridge_path;
    }
    materialize_breath_spec(*loaded_bridge_, spec.alpha_id, spec);
  }

  void init_breath_from_profile_locked(const ProfileConfig& cfg) {
    breath_spec_.breath_len = cfg.breath_len;
    breath_spec_.beta = cfg.breath_beta;
    breath_spec_.mode = cfg.breath_mode;
    breath_spec_.alpha_id = cfg.breath_alpha_id;
    breath_spec_.bridge_path = cfg.breath_bridge_path.string();
    if (!breath_spec_.bridge_path.empty() && std::filesystem::exists(breath_spec_.bridge_path)) {
      try {
        hydrate_bridge_from_path_locked(breath_spec_);
      } catch (const std::exception& ex) {
        spdlog::warn("[inkling] Failed loading configured breath_bridge_path {}: {}", breath_spec_.bridge_path,
                     ex.what());
      }
    }
  }

  ProfileConfig cfg_;
  mutable std::mutex mu_;
  std::atomic<bool> busy_{false};
  bool loaded_ = false;
  std::string state_str_ = "unloaded";
  std::string last_error_;
  int active_passes_ = 3;
  LoopBreathSpec breath_spec_{};
  std::optional<BreathBridgeData> loaded_bridge_;
  std::string loaded_bridge_path_;
  int primary_dev_ = -1;
  int sidecar_dev_ = -1;

  std::unique_ptr<ingine::text::ChatFormat> chat_fmt_;
  std::unique_ptr<ingine::model::Generator> gen_;
  RSLensPack rs_lens_;
  TapStreamer* tap_streamer_ = nullptr;

  std::vector<SteeringSpec> steering_specs_;
  std::vector<SculptLockSpec> sculpt_locks_;
  LexotomySpec lexotomy_;
  std::vector<int32_t> last_prompt_and_gen_ids_;

  double last_prefill_tps_ = 0.0;
  double last_decode_tps_ = 0.0;
  double last_spec_accept_rate_ = 0.0;
  float last_effective_temp_ = 0.7f;
};

}  // namespace

std::unique_ptr<ModelBackend> create_inkling_backend(const ProfileConfig& cfg) {
  return std::make_unique<InklingBackend>(cfg);
}

}  // namespace autobrane
