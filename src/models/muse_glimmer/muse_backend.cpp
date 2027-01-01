#include "muse_backend.h"

// Internal Mask runtime headers (resolved privately from src/models/muse_glimmer/)
#include "mask/config.h"
#include "model/budget.h"
#include "model/runtime.h"
#include "text/chat_template.h"
#include "text/image_processor.h"
#include "text/tokenizer.h"

// Autobrane core & mechinterp headers
#include "autobrane/decision_api.h"
#include "autobrane/lora.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace autobrane {
namespace {

using json = nlohmann::json;

inline float bf16_bits_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

mask::KvCacheMode parse_kv_mode(const std::string& kv_format) {
  if (kv_format == "bf16") return mask::KvCacheMode::BF16;
  if (kv_format == "fp8") return mask::KvCacheMode::FP8;
  if (kv_format == "selective" || kv_format == "flat" || kv_format == "selective_host") {
    return mask::KvCacheMode::SELECTIVE_Q3;
  }
  return mask::KvCacheMode::Q4_GS32_ZPF16;
}

std::vector<int> default_muse_tap_layers(int num_layers) {
  std::vector<int> out;
  if (num_layers >= 8) {
    for (int k = 1; k <= 8; ++k) {
      out.push_back(std::max(0, (k * num_layers) / 8 - 1));
    }
  } else if (num_layers >= 4) {
    out = {std::max(0, num_layers / 4 - 1), std::max(0, num_layers / 2 - 1),
           std::max(0, (3 * num_layers) / 4 - 1), num_layers - 1};
  } else if (num_layers > 0) {
    out = {num_layers - 1};
  }
  return out;
}

std::vector<std::string> make_layer_labels(const std::vector<int>& layers) {
  std::vector<std::string> labels;
  labels.reserve(layers.size());
  for (int l : layers) labels.push_back("L" + std::to_string(l));
  return labels;
}

std::vector<float> normalize_unit_rms(const std::vector<float>& in, int H) {
  std::vector<float> out(static_cast<std::size_t>(H), 0.0f);
  if (static_cast<int>(in.size()) != H) return out;
  double sq = 0.0;
  for (int i = 0; i < H; ++i) {
    const float v = std::isfinite(in[static_cast<std::size_t>(i)]) ? in[static_cast<std::size_t>(i)] : 0.0f;
    out[static_cast<std::size_t>(i)] = v;
    sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const double rms = std::sqrt(sq / static_cast<double>(std::max(1, H)) + 1e-12);
  if (rms < 1e-8) return out;
  const float inv = static_cast<float>(1.0 / rms);
  for (float& v : out) v *= inv;
  return out;
}

std::vector<LogitLensTokenProb> topk_from_logits(
    std::span<const float> logits, int top_k,
    const std::function<std::string(int32_t)>& decode_fn) {
  const int V = static_cast<int>(logits.size());
  if (V == 0) return {};
  const auto probs = softmax_f32(logits);
  const int k = std::clamp(top_k, 1, std::min(64, V));
  std::vector<int> idx(static_cast<std::size_t>(V));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  std::vector<LogitLensTokenProb> out;
  out.reserve(static_cast<std::size_t>(k));
  for (int i = 0; i < k; ++i) {
    const int tid = idx[static_cast<std::size_t>(i)];
    out.push_back(LogitLensTokenProb{
        tid, decode_fn ? decode_fn(tid) : std::to_string(tid),
        probs[static_cast<std::size_t>(tid)], logits[static_cast<std::size_t>(tid)]});
  }
  return out;
}

class MuseBackend final : public ModelBackend, public LoraExtension {
 public:
  explicit MuseBackend(ProfileConfig cfg) : cfg_(std::move(cfg)) {
    try_peek_manifest();
  }

  ~MuseBackend() override { unload(); }

  ModelInfo info() const override {
    std::lock_guard<std::mutex> lk(mu_);
    ModelInfo mi;
    mi.id = cfg_.id.empty() ? "muse" : cfg_.id;
    mi.family = "muse_glimmer";
    mi.display_name = cfg_.display_name.empty() ? "Meta Muse Glimmer 1.5" : cfg_.display_name;
    mi.model_id = cfg_.model_id.empty() ? "Muse-Glimmer-1.5-30B-INT4" : cfg_.model_id;
    mi.theme_hex = "#0866FF";
    mi.num_layers = manifest_ready_ ? manifest_.config.text.num_hidden_layers : 52;
    mi.hidden_dim = manifest_ready_ ? manifest_.config.text.hidden_size : 6656;
    mi.vocab_size = manifest_ready_ ? manifest_.config.text.vocab_size : 202048;
    mi.max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 131072;
    mi.default_tap_layers = runtime_ ? runtime_->tap_layers() : default_muse_tap_layers(mi.num_layers);
    mi.tap_labels = make_layer_labels(mi.default_tap_layers);
    mi.caps = kCapText | kCapVision | kCapThinking | kCapSpeculative | kCapSteering |
              kCapAblation | kCapSelfIE | kCapLexotomy | kCapLogitLens | kCapJacobianLens |
              kCapLora;
    if (!cfg_.rs_lens_path.empty() || rs_lens_.loaded()) {
      mi.caps |= kCapRSLensPack;
    }
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport rep;
    rep.primary_vram_available_bytes = hw.usable_primary_vram();
    rep.sidecar_vram_available_bytes =
        hw.has_sidecar_gpu() && hw.sidecar() ? hw.sidecar()->free_vram_bytes : 0;
    rep.host_ram_available_bytes = hw.usable_host_ram();

    try {
      mask::CheckpointManifest mf;
      if (!cfg.model_dir.empty() && std::filesystem::exists(cfg.model_dir)) {
        mf = mask::load_checkpoint_manifest(cfg.model_dir.string(), cfg.draft_dir.string());
      } else if (manifest_ready_) {
        mf = manifest_;
      } else {
        rep.fits = false;
        rep.warnings.push_back("Checkpoint directory not found: " + cfg.model_dir.string());
        rep.summary = "Meta Muse Glimmer 1.5 checkpoint missing";
        return rep;
      }

      mask::BudgetOptions bopts;
      bopts.max_ctx = static_cast<std::size_t>(cfg.max_ctx > 0 ? cfg.max_ctx : 131072);
      bopts.kv_mode = parse_kv_mode(cfg.kv_format);
      bopts.embed_on_cpu = cfg.embed_cpu;
      bopts.load_vision = cfg.enable_vision;
      bopts.load_assistant = cfg.enable_spec;

      const auto b = mask::estimate_memory_budget(mf, bopts);
      rep.primary_vram_required_bytes = b.total_gpu_bytes;
      rep.sidecar_vram_required_bytes = 0;
      rep.host_ram_required_bytes = b.total_host_bytes;
      rep.summary = mask::format_memory_budget(mf, b);

      if (!hw.has_primary_gpu()) {
        rep.fits = false;
        rep.warnings.push_back("No CUDA GPU detected in HardwareInventory.");
      } else {
        if (b.total_gpu_bytes > rep.primary_vram_available_bytes) {
          rep.fits = false;
          rep.warnings.push_back("Estimated GPU footprint exceeds usable primary GPU VRAM.");
        }
        if (b.total_host_bytes > rep.host_ram_available_bytes) {
          rep.fits = false;
          rep.warnings.push_back("Estimated host RAM footprint exceeds available host RAM.");
        }
      }
    } catch (const std::exception& ex) {
      rep.fits = false;
      rep.warnings.push_back(ex.what());
    }
    return rep;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw,
            ProgressCb progress = nullptr) override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    state_ = "loading";
    last_error_.clear();

    try {
      if (!hw.has_primary_gpu()) {
        throw std::runtime_error("MuseBackend: no primary CUDA GPU available");
      }
      if (cfg_.model_dir.empty() || !std::filesystem::exists(cfg_.model_dir)) {
        throw std::runtime_error("MuseBackend: checkpoint directory not found: " +
                                 cfg_.model_dir.string());
      }

      if (progress) progress(0.10, "Loading Muse Glimmer manifest and tokenizer");
      manifest_ = mask::load_checkpoint_manifest(cfg_.model_dir.string(), cfg_.draft_dir.string());
      manifest_ready_ = true;
      tokenizer_ = std::make_unique<mask::text::Tokenizer>(manifest_.tokenizer_path);

      if (progress) progress(0.30, "Loading W4A8 MMA weights, DFlash2 drafter, and KV caches");
      mask::RuntimeOptions ropts;
      ropts.device_id = hw.primary_device;
      ropts.max_ctx = static_cast<std::size_t>(cfg_.max_ctx > 0 ? cfg_.max_ctx : 131072);
      ropts.kv_mode = parse_kv_mode(cfg_.kv_format);
      if (ropts.kv_mode == mask::KvCacheMode::SELECTIVE_Q3) {
        ropts.selective_cold_on_host = (cfg_.kv_format == "selective_host") || (ropts.max_ctx >= 262144ULL);
        auto extra_int = [&](const char* key, int def) {
          auto it = cfg_.extra.find(key);
          if (it == cfg_.extra.end()) return def;
          try { return std::stoi(it->second); } catch (...) { return def; }
        };
        ropts.selective_j = extra_int("selective_j", ropts.selective_j);
        ropts.selective_p = extra_int("selective_p", ropts.selective_p);
        ropts.selective_eta = extra_int("selective_eta", ropts.selective_eta);
        if (auto it = cfg_.extra.find("selective_cold_host"); it != cfg_.extra.end()) {
          ropts.selective_cold_on_host = (it->second == "1" || it->second == "true" || it->second == "yes");
        }
        if (auto it = cfg_.extra.find("selective_cert"); it != cfg_.extra.end()) {
          ropts.selective_cert = (it->second == "1" || it->second == "true" || it->second == "yes");
        }
      }
      ropts.embed_on_cpu = cfg_.embed_cpu;
      ropts.load_vision = cfg_.enable_vision;
      ropts.load_assistant = cfg_.enable_spec;
      ropts.use_dflash2 = cfg_.enable_spec;
      ropts.tap_socket.clear();  // Managed externally via Autobrane TapStreamer
      ropts.tap_layers = default_muse_tap_layers(manifest_.config.text.num_hidden_layers);

      if (auto it = cfg_.extra.find("use_cuda_graphs"); it != cfg_.extra.end()) {
        ropts.use_cuda_graphs = (it->second != "0" && it->second != "false");
      }
      if (auto it = cfg_.extra.find("use_draft_tree"); it != cfg_.extra.end()) {
        ropts.use_draft_tree = (it->second != "0" && it->second != "false");
      }
      if (auto it = cfg_.extra.find("use_copy_lookup"); it != cfg_.extra.end()) {
        ropts.use_copy_lookup = (it->second != "0" && it->second != "false");
      }
      if (auto it = cfg_.extra.find("target_act16"); it != cfg_.extra.end()) {
        ropts.target_act16 = (it->second == "1" || it->second == "true");
      }
      if (auto it = cfg_.extra.find("drafter_act16"); it != cfg_.extra.end()) {
        ropts.drafter_act16 = (it->second == "1" || it->second == "true");
      }
      if (auto it = cfg_.extra.find("int8_act_sim"); it != cfg_.extra.end()) {
        ropts.int8_act_sim = (it->second == "1" || it->second == "true");
      }

      std::size_t free_before = 0, total_mem = 0;
      cudaSetDevice(hw.primary_device);
      cudaMemGetInfo(&free_before, &total_mem);

      runtime_ = std::make_unique<mask::MaskRuntime>(manifest_, ropts);
      primary_device_ = runtime_->device_id();

      std::size_t free_after = 0;
      cudaMemGetInfo(&free_after, &total_mem);
      primary_vram_used_bytes_ = (free_before > free_after)
                                     ? (free_before - free_after)
                                     : runtime_->weights().gpu_bytes();
      host_ram_used_bytes_ = runtime_->weights().host_bytes();

      if (progress) progress(0.90, "Attaching mechinterp hooks and optional R/S-Lens pack");
      attach_tap_sink_locked();
      apply_combined_steering_locked();
      if (!lexotomy_spec_.token_ids.empty()) {
        runtime_->set_lexotomy(lexotomy_spec_.token_ids, lexotomy_spec_.biases);
      }
      if (!cfg_.lora_path.empty()) {
        if (parse_lora_mode(cfg_.lora_mode) == LoraMode::Merge) {
          throw std::runtime_error(
              "MuseBackend: merge mode is not supported for Muse Glimmer; use runtime mode");
        }
        const auto lst = runtime_->set_lora(cfg_.lora_path, cfg_.lora_scale);
        spdlog::info("[MuseBackend] Loaded LoRA {} (r={}, scale={:.2f}, sites={})",
                     lst.name, lst.rank, lst.scale, lst.num_attn_adapters);
      }

      rs_lens_.unload();
      if (!cfg_.rs_lens_path.empty() && std::filesystem::exists(cfg_.rs_lens_path)) {
        try {
          rs_lens_.load(cfg_.rs_lens_path, manifest_.config.text.num_hidden_layers,
                        manifest_.config.text.hidden_size);
        } catch (const std::exception& ex) {
          spdlog::warn("[MuseBackend] Failed to load R/S-Lens pack {}: {}",
                       cfg_.rs_lens_path.string(), ex.what());
        }
      }

      state_ = "loaded";
      if (progress) progress(1.0, "Loaded");
      spdlog::info("[MuseBackend] Loaded {} on device {} (kv={}, max_ctx={}, dflash2={}, vision={})",
                   manifest_.config.model_name, primary_device_,
                   mask::kv_cache_mode_name(ropts.kv_mode), ropts.max_ctx,
                   runtime_->has_dflash2() ? "on" : "off",
                   runtime_->has_vision() ? "on" : "off");
    } catch (const std::exception& ex) {
      runtime_.reset();
      rs_lens_.unload();
      primary_vram_used_bytes_ = 0;
      host_ram_used_bytes_ = 0;
      state_ = "error";
      last_error_ = ex.what();
      throw;
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    state_ = "unloading";
    if (runtime_) {
      const int dev = runtime_->device_id();
      runtime_->set_external_tap_sink({});
      runtime_.reset();
      if (dev >= 0 && cudaSetDevice(dev) == cudaSuccess) {
        cudaDeviceSynchronize();
      }
    }
    rs_lens_.unload();
    primary_vram_used_bytes_ = 0;
    host_ram_used_bytes_ = 0;
    last_prefill_tps_ = 0.0;
    last_decode_tps_ = 0.0;
    last_spec_accept_rate_ = 0.0;
    state_ = "unloaded";
  }

  bool is_loaded() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return runtime_ != nullptr;
  }

  TelemetrySnapshot telemetry() const override {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot t;
    t.loaded = (runtime_ != nullptr);
    t.busy = busy_.load(std::memory_order_relaxed);
    t.state = state_;
    t.active_requests = t.busy ? 1 : 0;
    t.primary_vram_used_bytes = primary_vram_used_bytes_;
    t.sidecar_vram_used_bytes = 0;
    t.host_ram_used_bytes = host_ram_used_bytes_;
    t.kv_used_tokens = runtime_ ? runtime_->seq_len() : 0;
    t.kv_max_tokens = runtime_ ? static_cast<int>(runtime_->max_ctx()) : cfg_.max_ctx;
    t.last_prefill_tps = last_prefill_tps_;
    t.last_decode_tps = last_decode_tps_;
    t.spec_accept_rate = last_spec_accept_rate_;
    t.l1_hit_rate = 1.0;
    t.l1_plus_l2_hit_rate = 1.0;
    t.active_steering_count = static_cast<int>(steering_specs_.size());
    t.active_sculpt_lock_count = static_cast<int>(sculpt_lock_specs_.size());
    t.effective_temp = last_effective_temp_;
    t.last_error = last_error_;
    return t;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens,
                         std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<int32_t> prompt_ids;
    std::vector<std::vector<uint16_t>> img_embeds;
    bool use_muse_channel_parser = false;
    encode_prompt_locked(prompt, prompt_ids, img_embeds, use_muse_channel_parser);

    if (prompt_ids.empty()) {
      prompt_ids.push_back(tokenizer_->bos_id());
    }

    mask::kernels::SamplingParams sp = to_mask_sampling(params.sampling);
    last_effective_temp_ = sp.temperature;

    const bool prev_df = runtime_->has_dflash2();
    runtime_->set_use_dflash2(params.enable_spec && runtime_->weights().dflash2().loaded);

    const bool prev_sup = ext_tap_streamer_ ? ext_tap_streamer_->suppressed() : false;
    struct GenRestoreGuard {
      mask::MaskRuntime* rt;
      bool prev_df;
      TapStreamer* ts;
      bool restore_ts;
      bool prev_sup;
      ~GenRestoreGuard() {
        if (restore_ts && ts) ts->set_suppressed(prev_sup);
        if (rt) rt->set_use_dflash2(prev_df);
      }
    } gen_guard{runtime_.get(), prev_df, ext_tap_streamer_, ext_tap_streamer_ && !params.stream_taps,
                prev_sup};
    if (ext_tap_streamer_ && !params.stream_taps) {
      ext_tap_streamer_->set_suppressed(true);
    }

    std::vector<std::int32_t> stops = {
        manifest_.config.text.eos_token_id,
        manifest_.config.text.eot_token_id,
    };
    for (int32_t s : params.stop_ids) {
      if (std::find(stops.begin(), stops.end(), s) == stops.end()) stops.push_back(s);
    }

    mask::text::Tokenizer::StreamDecoder sdec;
    mask::text::MuseStreamParser parser;
    std::string raw_accum;
    bool stopped_by_string = false;
    bool callback_stopped = false;

    const auto mstats = runtime_->generate_stream(
        prompt_ids, img_embeds, params.max_new_tokens, sp, stops,
        [&](std::int32_t tid, bool& in_thinking) -> bool {
          if (cancel.load(std::memory_order_relaxed)) return false;

          const std::string piece = tokenizer_->is_special(tid)
                                        ? tokenizer_->decode_token(tid, false)
                                        : sdec.push(*tokenizer_, tid, false);

          TokenDelta delta;
          delta.token_id = tid;
          delta.logprob = runtime_->last_token_logprob();
          delta.has_logprob = runtime_->has_last_token_logprob();
          if (use_muse_channel_parser) {
            auto d = parser.push_piece(piece);
            in_thinking = d.in_thinking;
            delta.is_thinking = d.in_thinking;
            delta.reasoning_text = d.reasoning_delta;
            delta.text = d.content_delta + d.commentary_delta;
            if (!d.completed_tool_calls.empty()) {
              const int base_idx = std::max(
                  0, static_cast<int>(parser.tool_calls().size()) -
                         static_cast<int>(d.completed_tool_calls.size()));
              for (std::size_t i = 0; i < d.completed_tool_calls.size(); ++i) {
                const auto& tc = d.completed_tool_calls[i];
                delta.tool_calls.push_back(
                    ToolCall{base_idx + static_cast<int>(i), tc.id, tc.name, tc.arguments_json});
              }
            }
            if (d.turn_finished) {
              if (on_tokens &&
                  (!delta.text.empty() || !delta.reasoning_text.empty() || !delta.tool_calls.empty())) {
                on_tokens(delta);
              }
              return false;
            }
          } else {
            if (!tokenizer_->is_special(tid)) {
              delta.text = piece;
              raw_accum += piece;
            }
            in_thinking = false;
            delta.is_thinking = false;
          }

          if (!params.stop_strings.empty()) {
            const std::string& hay = use_muse_channel_parser ? parser.full_content() : raw_accum;
            for (const auto& ss : params.stop_strings) {
              if (!ss.empty() && hay.size() >= ss.size() &&
                  hay.compare(hay.size() - ss.size(), ss.size(), ss) == 0) {
                stopped_by_string = true;
                return false;
              }
            }
          }

          if (on_tokens &&
              (!delta.text.empty() || !delta.reasoning_text.empty() || !delta.tool_calls.empty())) {
            if (!on_tokens(delta)) {
              callback_stopped = true;
              return false;
            }
          }
          return true;
        },
        &cancel, nullptr);

    if (use_muse_channel_parser) {
      const auto fin = parser.finish();
      if (on_tokens && (!fin.content_delta.empty() || !fin.commentary_delta.empty() ||
                        !fin.reasoning_delta.empty() || !fin.completed_tool_calls.empty())) {
        TokenDelta td;
        td.text = fin.content_delta + fin.commentary_delta;
        td.reasoning_text = fin.reasoning_delta;
        td.is_thinking = fin.in_thinking;
        const int base_idx = std::max(
            0, static_cast<int>(parser.tool_calls().size()) -
                   static_cast<int>(fin.completed_tool_calls.size()));
        for (std::size_t i = 0; i < fin.completed_tool_calls.size(); ++i) {
          const auto& tc = fin.completed_tool_calls[i];
          td.tool_calls.push_back(
              ToolCall{base_idx + static_cast<int>(i), tc.id, tc.name, tc.arguments_json});
        }
        on_tokens(td);
      }
    }

    // Record last run for counterfactual branch_steer()
    last_run_prompt_ids_ = prompt_ids;
    last_run_gen_ids_ = mstats.generated_ids;
    last_run_sampling_ = sp;
    last_run_used_chat_parser_ = use_muse_channel_parser;

    GenerateStats out;
    out.prompt_tokens = mstats.prompt_tokens;
    out.reused_tokens = 0;
    out.generated_tokens = mstats.generated_tokens;
    out.prefill_seconds = mstats.prefill_ms * 1e-3;
    out.decode_seconds = mstats.decode_ms * 1e-3;
    out.spec_rounds = mstats.dflash_steps;
    out.spec_accepted = mstats.dflash_accepted;
    if (use_muse_channel_parser) {
      out.full_text = parser.full_content() + parser.full_commentary();
      out.full_reasoning = parser.full_reasoning();
      const auto& ptcs = parser.tool_calls();
      out.tool_calls.reserve(ptcs.size());
      for (std::size_t i = 0; i < ptcs.size(); ++i) {
        out.tool_calls.push_back(
            ToolCall{static_cast<int>(i), ptcs[i].id, ptcs[i].name, ptcs[i].arguments_json});
      }
    } else {
      out.full_text = raw_accum;
    }
    if (cancel.load(std::memory_order_relaxed) || callback_stopped) {
      out.finish_reason = "cancelled";
    } else if (stopped_by_string) {
      out.finish_reason = "stop";
    } else if (use_muse_channel_parser && !parser.tool_calls().empty()) {
      out.finish_reason = "tool_calls";
    } else if (mstats.generated_tokens >= params.max_new_tokens) {
      out.finish_reason = "length";
    } else {
      out.finish_reason = "stop";
    }

    last_prefill_tps_ = out.prefill_tps();
    last_decode_tps_ = out.decode_tps();
    last_spec_accept_rate_ =
        mstats.dflash_drafted > 0
            ? static_cast<double>(mstats.dflash_accepted) / static_cast<double>(mstats.dflash_drafted)
            : 0.0;
    return out;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<int32_t> prefix_ids;
    std::vector<std::vector<uint16_t>> img_embeds;
    bool unused_chat = false;
    encode_prompt_locked(req.prompt, prefix_ids, img_embeds, unused_chat);
    if (prefix_ids.empty()) prefix_ids.push_back(tokenizer_->bos_id());

    mask::DecisionQuestionTokens q;
    q.option_token_ids.reserve(req.choices.size());
    for (const auto& c : req.choices) {
      if (!c.token_ids.empty()) {
        q.option_token_ids.push_back(c.token_ids);
      } else {
        std::vector<int32_t> tids;
        auto enc_plain = tokenizer_->encode(c.label, false, false);
        if (!enc_plain.empty()) tids.push_back(enc_plain[0]);
        auto enc_space = tokenizer_->encode(" " + c.label, false, false);
        if (!enc_space.empty() &&
            std::find(tids.begin(), tids.end(), enc_space[0]) == tids.end()) {
          tids.push_back(enc_space[0]);
        }
        q.option_token_ids.push_back(std::move(tids));
      }
    }

    const auto batch = runtime_->eval_decisions(prefix_ids, {q}, nullptr);
    DecisionResult res;
    if (batch.questions.empty()) return res;
    const auto& qr = batch.questions[0];

    const std::size_t M = qr.option_logits.size();
    res.logprobs.resize(M, -1e9);
    res.probs.resize(M, 0.0);
    if (M == 0) return res;

    double max_l = -1e30;
    for (std::size_t i = 0; i < M; ++i) {
      res.logprobs[i] = static_cast<double>(qr.option_logits[i]) - qr.full_logsumexp;
      if (static_cast<double>(qr.option_logits[i]) > max_l) {
        max_l = static_cast<double>(qr.option_logits[i]);
        res.best_index = static_cast<int>(i);
      }
    }
    double sum_e = 0.0;
    for (std::size_t i = 0; i < M; ++i) {
      res.probs[i] = std::exp(static_cast<double>(qr.option_logits[i]) - max_l);
      sum_e += res.probs[i];
    }
    const double inv = 1.0 / std::max(sum_e, 1e-30);
    double ent = 0.0;
    for (std::size_t i = 0; i < M; ++i) {
      res.probs[i] *= inv;
      if (req.return_entropy && res.probs[i] > 1e-12) {
        ent -= res.probs[i] * std::log(res.probs[i]);
      }
    }
    res.entropy = ent;
    return res;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    return tokenizer_->encode(text, /*add_bos=*/false, /*allow_special=*/false);
  }

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<mask::text::ChatMessage> pfx_msgs;
    if (!req.null_mode && !req.messages_json.empty()) {
      const auto jmsgs = json::parse(req.messages_json);
      bool has_sys = false;
      for (const auto& jm : jmsgs) {
        if (!jm.is_object()) continue;
        mask::text::ChatMessage cm;
        cm.role = jm.value("role", "user");
        if (cm.role == "system" || cm.role == "developer") has_sys = true;
        if (jm.contains("content") && jm["content"].is_string()) {
          cm.content = jm["content"].get<std::string>();
        }
        pfx_msgs.push_back(std::move(cm));
      }
      if (!has_sys && !req.system_prompt.empty()) {
        pfx_msgs.insert(pfx_msgs.begin(), mask::text::ChatMessage{"system", req.system_prompt});
      }
      pfx_msgs.push_back(mask::text::ChatMessage{"user", ""});
    } else {
      if (!req.system_prompt.empty()) {
        pfx_msgs.push_back(mask::text::ChatMessage{"system", req.system_prompt});
      }
      pfx_msgs.push_back(mask::text::ChatMessage{
          "user",
          std::string("Context:\n") +
              (req.null_mode ? std::string(decision_api::kNullContextPlaceholder) : req.input_text) +
              "\n\n"});
    }
    mask::text::ChatRenderOptions copts;
    copts.reasoning_effort = "low";
    copts.add_generation_prompt = false;
    std::string pfx_str = mask::text::render_muse_chat_prompt(pfx_msgs, copts);
    if (pfx_str.ends_with("<|eot|>")) pfx_str.resize(pfx_str.size() - 7);
    const auto prefix_ids = tokenizer_->encode(pfx_str, /*add_bos=*/false, /*allow_special=*/true);

    std::vector<mask::DecisionQuestionTokens> qtoks;
    qtoks.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      mask::DecisionQuestionTokens dt;
      dt.suffix_tokens = tokenizer_->encode(q.suffix_text, /*add_bos=*/false, /*allow_special=*/false);
      const auto tail = tokenizer_->encode(
          "<|eot|><|start|>assistant to=user<|message|>", /*add_bos=*/false, /*allow_special=*/true);
      dt.suffix_tokens.insert(dt.suffix_tokens.end(), tail.begin(), tail.end());
      if (!req.answer_prefix.empty()) {
        const auto ap = tokenizer_->encode(req.answer_prefix, /*add_bos=*/false, /*allow_special=*/false);
        dt.suffix_tokens.insert(dt.suffix_tokens.end(), ap.begin(), ap.end());
      }
      dt.option_token_ids = q.option_token_ids;
      qtoks.push_back(std::move(dt));
    }

    const auto batch = runtime_->eval_decisions(prefix_ids, qtoks, &cancel);
    DecisionBatchRes out;
    out.prefix_tokens = batch.prefix_tokens;
    out.reused_prefix_tokens = batch.reused_prefix_tokens;
    out.prefix_ms = batch.prefix_ms;
    out.questions_ms = batch.questions_ms;
    out.cancelled = batch.cancelled;
    out.questions.reserve(batch.questions.size());
    for (std::size_t i = 0; i < batch.questions.size(); ++i) {
      DecisionBatchItemResult item;
      item.option_logits = batch.questions[i].option_logits;
      item.full_logsumexp = static_cast<float>(batch.questions[i].full_logsumexp);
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
    return runtime_->eval_nll(std::vector<std::int32_t>(tokens.begin(), tokens.end()));
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const int L = manifest_.config.text.num_hidden_layers;
    const int H = manifest_.config.text.hidden_size;

    std::vector<int> layers = req.layers.empty() ? runtime_->tap_layers() : req.layers;
    for (int& l : layers) l = std::clamp(l, 0, L - 1);

    ResidualBatch batch;
    batch.num_layers = static_cast<int>(layers.size());
    batch.hidden_dim = H;
    batch.layer_indices = layers;
    batch.layer_labels = make_layer_labels(layers);

    if (req.prompts.empty() || layers.empty()) return batch;

    if (req.pool == "all_tokens") {
      int total_tokens = 0;
      for (const auto& p : req.prompts) {
        auto ids = tokenizer_->encode(p, /*add_bos=*/true, /*allow_special=*/false);
        if (ids.empty()) ids.push_back(tokenizer_->bos_id());
        const int T = static_cast<int>(ids.size());
        auto traj_bf16 = runtime_->extract_trajectory(ids, layers);  // [num_layers, T, H]

        batch.item_token_counts.push_back(T);
        for (int32_t tid : ids) {
          batch.token_ids.push_back(tid);
          batch.token_texts.push_back(tokenizer_->decode_token(tid, false));
        }

        const std::size_t old_sz = batch.data.size();
        batch.data.resize(old_sz + static_cast<std::size_t>(T) * layers.size() * H);
        // Transpose [num_layers, T, H] BF16 -> [T, num_layers, H] FP32
        for (int t = 0; t < T; ++t) {
          for (std::size_t li = 0; li < layers.size(); ++li) {
            const std::size_t src_off = (li * static_cast<std::size_t>(T) + static_cast<std::size_t>(t)) * H;
            const std::size_t dst_off =
                old_sz + (static_cast<std::size_t>(t) * layers.size() + li) * H;
            for (int h = 0; h < H; ++h) {
              batch.data[dst_off + h] = bf16_bits_to_f32(traj_bf16[src_off + h]);
            }
          }
        }
        total_tokens += T;
      }
      batch.num_items = total_tokens;
    } else {
      mask::TapPoolMode pm = mask::TapPoolMode::Mean;
      if (req.pool == "last") pm = mask::TapPoolMode::Last;
      else if (req.pool == "mean_no_bos" || req.pool == "mean_nobos") pm = mask::TapPoolMode::MeanNoBos;

      const std::size_t total_p = req.prompts.size();
      batch.num_items = static_cast<int>(total_p);
      batch.data.resize(static_cast<std::size_t>(batch.num_items) * layers.size() * H);
      for (std::size_t pi = 0; pi < total_p; ++pi) {
        if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
        auto ids = tokenizer_->encode(req.prompts[pi], /*add_bos=*/true, /*allow_special=*/false);
        if (ids.empty()) ids.push_back(tokenizer_->bos_id());
        batch.item_token_counts.push_back(static_cast<int>(ids.size()));
        auto taps = runtime_->extract_taps(ids, layers, pm);
        for (std::size_t li = 0; li < layers.size(); ++li) {
          std::copy_n(taps[li].data(), H,
                      batch.data.data() + (pi * layers.size() + li) * H);
        }
        if (req.progress_cb && (((pi + 1) & 15) == 0 || pi + 1 == total_p)) {
          req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                          "Concepts " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
        }
      }
    }
    return batch;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (req.wait_lock) {
      lk.lock();
    } else if (!lk.try_lock()) {
      SelfIEResult r;
      return r;
    }
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const int H = manifest_.config.text.hidden_size;
    if (static_cast<int>(req.residual.size()) != H) {
      throw std::invalid_argument("MuseBackend::decode_peak residual dimension mismatch");
    }

    const std::string prefix_txt =
        !req.prefix_override.empty()
            ? req.prefix_override
            : std::string(
                  "cat -> Domestic feline\n"
                  "photosynthesis -> Plant light energy conversion\n"
                  "Westphalia -> Early modern European sovereignty\n"
                  "qualia -> Subjective conscious experience\n");
    const std::string suffix_txt =
        !req.suffix_override.empty() ? req.suffix_override : std::string(" ->");
    const auto prefix_ids = tokenizer_->encode(prefix_txt, /*add_bos=*/true, /*allow_special=*/false);
    const auto suffix_ids = tokenizer_->encode(suffix_txt, /*add_bos=*/false, /*allow_special=*/false);
    const auto ph_toks = tokenizer_->encode("X", false, false);
    const int32_t placeholder_id = ph_toks.empty() ? 1 : ph_toks[0];
    const auto nl_toks = tokenizer_->encode("\n", false, false);
    const int32_t nl_id = nl_toks.empty() ? -1 : nl_toks[0];

    const int inject_blk = (req.inject_layer >= 0) ? req.inject_layer : 10;
    const int max_toks = std::clamp(req.max_tokens, 2, 32);

    const auto dec = runtime_->decode_patchscope(
        prefix_ids, placeholder_id, suffix_ids, req.residual,
        inject_blk, max_toks, /*patch_scale=*/1.0f, /*patch_blend=*/1.0f,
        manifest_.config.text.eos_token_id, manifest_.config.text.eot_token_id, nl_id);

    std::string clean = tokenizer_->decode(dec.token_ids, /*skip_special=*/true);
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
    out.latency_ms = dec.prefill_ms + dec.decode_ms;
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    const int L = manifest_ready_ ? manifest_.config.text.num_hidden_layers : 52;
    const int H = manifest_ready_ ? manifest_.config.text.hidden_size : 6656;

    steering_specs_.clear();
    for (const auto& s : specs) {
      if (static_cast<int>(s.direction.size()) != H) continue;
      if (std::fabs(s.strength) < 1e-5f && !s.directional_ablate) continue;
      mask::SteeringSpec ms;
      ms.slug = s.slug;
      ms.label = s.label;
      ms.strength = s.strength;
      ms.layer_start = std::clamp(s.layer_start, 0, L - 1);
      ms.layer_end = (s.layer_end < 0) ? (L - 1) : std::clamp(s.layer_end, ms.layer_start, L - 1);
      ms.rms_distributed = s.rms_distributed;
      ms.directional_ablate = s.directional_ablate;
      ms.ablate_beta = s.directional_ablate ? std::clamp(std::fabs(s.strength), 0.1f, 1.5f) : 0.0f;
      ms.vector = normalize_unit_rms(s.direction, H);
      steering_specs_.push_back(std::move(ms));
    }
    apply_combined_steering_locked();
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    sculpt_lock_specs_ = convert_sculpt_locks_locked(locks);
    apply_combined_steering_locked();
  }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    if (last_run_prompt_ids_.empty()) {
      throw std::runtime_error("MuseBackend::branch_steer: no previous generation run recorded");
    }

    std::vector<int32_t> full_ids = last_run_prompt_ids_;
    full_ids.insert(full_ids.end(), last_run_gen_ids_.begin(), last_run_gen_ids_.end());
    const int total_n = static_cast<int>(full_ids.size());
    const int branch_pos = std::clamp(req.branch_pos, 0, total_n - 1);
    const int keep_len = branch_pos + 1;
    std::vector<int32_t> branch_prefix(full_ids.begin(), full_ids.begin() + keep_len);

    auto pin_specs = convert_sculpt_locks_locked(req.pins);
    mask::BranchSteerOptions bopts;
    bopts.base_specs = combined_steering_locked();
    bopts.branch_specs = bopts.base_specs;
    bopts.branch_specs.insert(bopts.branch_specs.end(), pin_specs.begin(), pin_specs.end());
    bopts.impulse_only = (req.mode == "impulse");
    bopts.suppress_prefill_taps = true;

    const std::vector<std::int32_t> stops = {
        manifest_.config.text.eos_token_id,
        manifest_.config.text.eot_token_id,
    };

    mask::kernels::SamplingParams sp = last_run_sampling_;
    sp.seed = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

    mask::text::Tokenizer::StreamDecoder sdec;
    mask::text::MuseStreamParser parser;
    std::string new_text;
    std::string new_reasoning;

    const auto gstats = runtime_->generate_stream(
        branch_prefix, {}, std::clamp(req.max_tokens, 1, 4096), sp, stops,
        [&](std::int32_t tid, bool& in_thinking) {
          const std::string piece = tokenizer_->is_special(tid)
                                        ? tokenizer_->decode_token(tid, false)
                                        : sdec.push(*tokenizer_, tid, false);
          if (last_run_used_chat_parser_) {
            auto d = parser.push_piece(piece);
            in_thinking = d.in_thinking;
            new_reasoning.append(d.reasoning_delta);
            new_text.append(d.content_delta);
            new_text.append(d.commentary_delta);
            return !d.turn_finished;
          }
          if (!tokenizer_->is_special(tid)) new_text.append(piece);
          return true;
        },
        nullptr, &bopts);
    if (last_run_used_chat_parser_) parser.finish();

    // Update last run so recursive branching works seamlessly
    const int p_len = static_cast<int>(last_run_prompt_ids_.size());
    std::vector<int32_t> merged_gen;
    if (keep_len > p_len) {
      merged_gen.assign(full_ids.begin() + p_len, full_ids.begin() + keep_len);
    }
    merged_gen.insert(merged_gen.end(), gstats.generated_ids.begin(), gstats.generated_ids.end());
    last_run_gen_ids_ = std::move(merged_gen);

    BranchSteerResult out;
    out.branch_pos = branch_pos;
    out.token_ids = gstats.generated_ids;
    out.text = std::move(new_text);
    out.reasoning = std::move(new_reasoning);
    out.hidden_dim = manifest_.config.text.hidden_size;
    out.num_taps = static_cast<int>(runtime_->tap_layers().size());

    // Capture continuation trajectory taps [T_branch, num_taps, H] for visualization
    if (!gstats.generated_ids.empty()) {
      std::vector<int32_t> forked = branch_prefix;
      forked.insert(forked.end(), gstats.generated_ids.begin(), gstats.generated_ids.end());
      const auto& tlayers = runtime_->tap_layers();
      auto traj = runtime_->extract_trajectory(forked, tlayers);
      const int T_all = static_cast<int>(forked.size());
      const int T_b = static_cast<int>(gstats.generated_ids.size());
      const int H = out.hidden_dim;
      out.taps_flat.resize(static_cast<std::size_t>(T_b) * tlayers.size() * H);
      for (int t = 0; t < T_b; ++t) {
        const int global_t = keep_len + t;
        for (std::size_t li = 0; li < tlayers.size(); ++li) {
          const std::size_t src = (li * static_cast<std::size_t>(T_all) + static_cast<std::size_t>(global_t)) * H;
          const std::size_t dst = (static_cast<std::size_t>(t) * tlayers.size() + li) * H;
          for (int h = 0; h < H; ++h) out.taps_flat[dst + h] = bf16_bits_to_f32(traj[src + h]);
        }
      }
    }
    return out;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    lexotomy_spec_ = spec;
    if (runtime_) {
      runtime_->set_lexotomy(spec.token_ids, spec.biases);
    }
  }

  void set_tap_streamer(TapStreamer* streamer) override {
    std::lock_guard<std::mutex> lk(mu_);
    ext_tap_streamer_ = streamer;
    attach_tap_sink_locked();
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    const int L = manifest_.config.text.num_hidden_layers;
    const int H = manifest_.config.text.hidden_size;
    const int V = manifest_.config.text.vocab_size;

    std::vector<int32_t> ids;
    std::vector<std::vector<uint16_t>> unused_imgs;
    bool unused_chat = false;
    encode_prompt_locked(req.prompt, ids, unused_imgs, unused_chat);
    if (ids.empty()) ids.push_back(tokenizer_->bos_id());

    std::vector<int> req_layers = req.layers;
    if (req_layers.empty()) {
      // Dense cortical stride across all 52 layers including layer 0 and final layer
      req_layers.push_back(0);
      for (int l = 3; l < L; l += 4) req_layers.push_back(l);
      if (req_layers.back() != L - 1) req_layers.push_back(L - 1);
    }
    for (int& l : req_layers) l = std::clamp(l, 0, L - 1);

    // Ensure final layer is captured so KL-to-final is exact
    std::vector<int> cap_layers = req_layers;
    int final_cap_idx = -1;
    for (std::size_t i = 0; i < cap_layers.size(); ++i) {
      if (cap_layers[i] == L - 1) {
        final_cap_idx = static_cast<int>(i);
        break;
      }
    }
    if (final_cap_idx < 0) {
      final_cap_idx = static_cast<int>(cap_layers.size());
      cap_layers.push_back(L - 1);
    }

    auto traj_bf16 = runtime_->extract_trajectory(ids, cap_layers);  // [cap_layers.size(), T, H]
    const int T = static_cast<int>(ids.size());
    const int max_pos = std::clamp(req.max_positions, 1, T);
    const int pos_start = T - max_pos;

    auto extract_layer_slice_f32 = [&](int cap_idx) {
      std::vector<float> buf(static_cast<std::size_t>(max_pos) * H);
      for (int p = 0; p < max_pos; ++p) {
        const std::size_t src =
            (static_cast<std::size_t>(cap_idx) * T + static_cast<std::size_t>(pos_start + p)) * H;
        for (int h = 0; h < H; ++h) {
          buf[static_cast<std::size_t>(p) * H + h] = bf16_bits_to_f32(traj_bf16[src + h]);
        }
      }
      return buf;
    };

    // Project final layer once to compute final_probs[p] for KL divergence
    const auto final_h = extract_layer_slice_f32(final_cap_idx);
    const auto final_logits_all =
        runtime_->project_residuals_to_logits(final_h.data(), max_pos, /*apply_final_norm=*/true,
                                              /*apply_softcap=*/true);
    std::vector<std::vector<float>> final_probs(static_cast<std::size_t>(max_pos));
    for (int p = 0; p < max_pos; ++p) {
      final_probs[static_cast<std::size_t>(p)] =
          softmax_f32(std::span<const float>(final_logits_all.data() + static_cast<std::size_t>(p) * V, V));
    }

    auto decode_fn = [&](int32_t tid) { return tokenizer_->decode_token(tid, false); };

    LogitLensResult res;
    res.layers = req_layers;
    res.layer_labels = make_layer_labels(req_layers);
    res.prompt_token_ids.assign(ids.begin() + pos_start, ids.end());
    res.prompt_token_texts.reserve(static_cast<std::size_t>(max_pos));
    for (int32_t tid : res.prompt_token_ids) {
      res.prompt_token_texts.push_back(tokenizer_->decode_token(tid, false));
    }
    res.cells.reserve(static_cast<std::size_t>(max_pos) * req_layers.size());

    for (std::size_t li = 0; li < req_layers.size(); ++li) {
      const int layer = req_layers[li];
      const std::vector<float>* logits_ptr = &final_logits_all;
      std::vector<float> layer_logits;
      if (static_cast<int>(li) != final_cap_idx) {
        const auto lh = extract_layer_slice_f32(static_cast<int>(li));
        layer_logits = runtime_->project_residuals_to_logits(
            lh.data(), max_pos, /*apply_final_norm=*/true, /*apply_softcap=*/true);
        logits_ptr = &layer_logits;
      }
      for (int p = 0; p < max_pos; ++p) {
        auto cell = analyze_logit_lens_cell(
            layer, pos_start + p,
            std::span<const float>(logits_ptr->data() + static_cast<std::size_t>(p) * V, V),
            final_probs[static_cast<std::size_t>(p)], req.top_k, req.track_tokens, decode_fn);
        res.cells.push_back(std::move(cell));
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    const int L = manifest_.config.text.num_hidden_layers;
    const int H = manifest_.config.text.hidden_size;
    const int V = manifest_.config.text.vocab_size;

    std::vector<int32_t> ids;
    std::vector<std::vector<uint16_t>> unused_imgs;
    bool unused_chat = false;
    encode_prompt_locked(req.prompt, ids, unused_imgs, unused_chat);
    if (ids.empty()) ids.push_back(tokenizer_->bos_id());

    const int T = static_cast<int>(ids.size());
    const int src_layer = std::clamp(req.src_layer, 0, L - 1);
    const int dst_layer = (req.dst_layer < 0) ? (L - 1) : std::clamp(req.dst_layer, src_layer, L - 1);
    const int tok_pos = (req.token_pos < 0) ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);
    const int inject_after = (src_layer < dst_layer) ? src_layer : (src_layer - 1);

    auto decode_fn = [&](int32_t tid) { return tokenizer_->decode_token(tid, false); };
    auto vocab_decode_fn = [&](const std::vector<float>& vec, int top_k) {
      const auto logits = runtime_->project_residuals_to_logits(
          vec.data(), 1, /*apply_final_norm=*/true, /*apply_softcap=*/true);
      return topk_from_logits(logits, top_k, decode_fn);
    };

    // Baseline residual at src_layer for RMS-scaled finite-difference epsilon
    std::vector<int32_t> prefix_to_pos(ids.begin(), ids.begin() + tok_pos + 1);
    auto base_src_bf16 = runtime_->extract_trajectory(prefix_to_pos, {src_layer});
    std::vector<float> h_src(static_cast<std::size_t>(H));
    double s2 = 0.0;
    for (int h = 0; h < H; ++h) {
      const float v = bf16_bits_to_f32(base_src_bf16[static_cast<std::size_t>(tok_pos) * H + h]);
      h_src[static_cast<std::size_t>(h)] = v;
      s2 += static_cast<double>(v) * v;
    }
    const float norm_h = static_cast<float>(std::sqrt(s2 + 1e-8));
    const float eps = std::max(1e-3f, std::max(0.05f, req.eps_scale) * norm_h);

    if (req.mode == JacobianMode::LayerSpectrum) {
      auto jvp_eval_fn = [&](const std::vector<float>& v_in) -> std::vector<float> {
        std::vector<float> hp, hm;
        runtime_->extract_perturbed_layer(prefix_to_pos, inject_after, dst_layer, tok_pos,
                                          v_in, +eps, /*capture_dst_all_pos=*/true,
                                          /*capture_last_logits=*/false, &hp, nullptr);
        runtime_->extract_perturbed_layer(prefix_to_pos, inject_after, dst_layer, tok_pos,
                                          v_in, -eps, /*capture_dst_all_pos=*/true,
                                          /*capture_last_logits=*/false, &hm, nullptr);
        std::vector<float> y(static_cast<std::size_t>(H), 0.0f);
        const std::size_t off = static_cast<std::size_t>(tok_pos) * H;
        const float inv2e = 0.5f / eps;
        for (int h = 0; h < H; ++h) {
          y[static_cast<std::size_t>(h)] = (hp[off + h] - hm[off + h]) * inv2e;
        }
        return y;
      };
      return solve_jacobian_spectrum_jvp(primary_device_, H, src_layer, dst_layer, tok_pos,
                                         req.rank, req.top_k, jvp_eval_fn, vocab_decode_fn);
    }

    JacobianLensResult res;
    res.mode = req.mode;
    res.src_layer = src_layer;
    res.dst_layer = dst_layer;
    res.token_pos = tok_pos;

    if (req.mode == JacobianMode::TokenCausal) {
      const int max_causal = std::min(T, 24);
      const int p0 = T - max_causal;
      res.causal_dim = max_causal;
      res.token_texts.reserve(static_cast<std::size_t>(max_causal));
      for (int p = p0; p < T; ++p) {
        res.token_texts.push_back(tokenizer_->decode_token(ids[static_cast<std::size_t>(p)], false));
      }
      res.causal_matrix.assign(static_cast<std::size_t>(max_causal) * max_causal, 0.0f);

      const int n_probes = std::clamp(req.rank, 2, 4);
      std::mt19937_64 rng(2026);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<std::vector<float>> probes(static_cast<std::size_t>(n_probes),
                                             std::vector<float>(static_cast<std::size_t>(H)));
      for (int k = 0; k < n_probes; ++k) {
        double n2 = 0.0;
        for (int h = 0; h < H; ++h) {
          probes[static_cast<std::size_t>(k)][static_cast<std::size_t>(h)] = nd(rng);
          n2 += static_cast<double>(probes[static_cast<std::size_t>(k)][static_cast<std::size_t>(h)]) *
                probes[static_cast<std::size_t>(k)][static_cast<std::size_t>(h)];
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(std::max(n2, 1e-12)));
        for (float& x : probes[static_cast<std::size_t>(k)]) x *= inv;
      }

      const float inv2e = 0.5f / eps;
      for (int t1 = 0; t1 < max_causal; ++t1) {
        std::vector<double> accum(static_cast<std::size_t>(max_causal), 0.0);
        for (int k = 0; k < n_probes; ++k) {
          std::vector<float> hp, hm;
          runtime_->extract_perturbed_layer(ids, inject_after, dst_layer, p0 + t1,
                                            probes[static_cast<std::size_t>(k)], +eps,
                                            /*capture_dst_all_pos=*/true,
                                            /*capture_last_logits=*/false, &hp, nullptr);
          runtime_->extract_perturbed_layer(ids, inject_after, dst_layer, p0 + t1,
                                            probes[static_cast<std::size_t>(k)], -eps,
                                            /*capture_dst_all_pos=*/true,
                                            /*capture_last_logits=*/false, &hm, nullptr);
          for (int t2 = t1; t2 < max_causal; ++t2) {
            const std::size_t off = static_cast<std::size_t>(p0 + t2) * H;
            double d2 = 0.0;
            for (int h = 0; h < H; ++h) {
              const double jv = static_cast<double>(hp[off + h] - hm[off + h]) * inv2e;
              d2 += jv * jv;
            }
            accum[static_cast<std::size_t>(t2)] += d2;
          }
        }
        for (int t2 = t1; t2 < max_causal; ++t2) {
          res.causal_matrix[static_cast<std::size_t>(t2) * max_causal + t1] =
              static_cast<float>(std::sqrt(accum[static_cast<std::size_t>(t2)] / n_probes));
        }
      }
    } else if (req.mode == JacobianMode::ConceptLogit) {
      const int inject_l = (req.src_layer > 0) ? src_layer : (L / 2);
      const float inv2e = 0.5f / eps;
      for (const auto& dir : req.probe_directions) {
        if (static_cast<int>(dir.direction.size()) != H) continue;
        std::vector<float> u = dir.direction;
        double n2 = 0.0;
        for (float x : u) n2 += static_cast<double>(x) * x;
        const float inv = static_cast<float>(1.0 / std::sqrt(std::max(n2, 1e-12)));
        for (float& x : u) x *= inv;

        std::vector<float> lp, lm;
        runtime_->extract_perturbed_layer(prefix_to_pos, inject_l, L - 1, tok_pos,
                                          u, +eps, /*capture_dst_all_pos=*/false,
                                          /*capture_last_logits=*/true, nullptr, &lp);
        runtime_->extract_perturbed_layer(prefix_to_pos, inject_l, L - 1, tok_pos,
                                          u, -eps, /*capture_dst_all_pos=*/false,
                                          /*capture_last_logits=*/true, nullptr, &lm);

        std::vector<float> dl(static_cast<std::size_t>(V));
        double norm2 = 0.0;
        for (int v = 0; v < V; ++v) {
          const float d = (lp[static_cast<std::size_t>(v)] - lm[static_cast<std::size_t>(v)]) * inv2e;
          dl[static_cast<std::size_t>(v)] = d;
          norm2 += static_cast<double>(d) * d;
        }

        const int k = std::clamp(req.top_k, 1, std::min(32, V));
        std::vector<int> idx(static_cast<std::size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);

        JacobianLensResult::ConceptSensitivity cs;
        cs.label = dir.label.empty() ? dir.slug : dir.label;
        cs.logit_l2_norm = static_cast<float>(std::sqrt(norm2));

        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return dl[a] > dl[b]; });
        for (int i = 0; i < k; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_promoted.push_back(LogitLensTokenProb{tid, decode_fn(tid), 0.0f, dl[tid]});
        }
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return dl[a] < dl[b]; });
        for (int i = 0; i < k; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_suppressed.push_back(LogitLensTokenProb{tid, decode_fn(tid), 0.0f, dl[tid]});
        }
        res.concept_sensitivities.push_back(std::move(cs));
      }
    } else if (req.mode == JacobianMode::RSLensCompare) {
      res.has_rs_pack = rs_lens_.loaded();
      res.depth_band = RSLensPack::depth_band(src_layer, L);
      if (rs_lens_.loaded()) {
        std::vector<float> r_vec(static_cast<std::size_t>(H));
        std::vector<float> s_vec(static_cast<std::size_t>(H));
        rs_lens_.apply_r(src_layer, h_src, r_vec, req.hub_strip, rs_lens_.final_rms());
        rs_lens_.apply_s(src_layer, h_src, s_vec, req.hub_strip, /*apply_metric=*/false);

        const auto r_logits = runtime_->project_residuals_to_logits(
            r_vec.data(), 1, /*apply_final_norm=*/true, /*apply_softcap=*/true);
        const auto s_logits = runtime_->project_residuals_to_logits(
            s_vec.data(), 1, /*apply_final_norm=*/true, /*apply_softcap=*/true);
        res.vocab_skew = RSLensPack::vocab_skew(r_logits);
        res.r_lens_top = topk_from_logits(r_logits, req.top_k, decode_fn);
        res.s_lens_top = topk_from_logits(s_logits, req.top_k, decode_fn);
      } else {
        const auto direct_logits = runtime_->project_residuals_to_logits(
            h_src.data(), 1, /*apply_final_norm=*/true, /*apply_softcap=*/true);
        res.vocab_skew = RSLensPack::vocab_skew(direct_logits);
        res.r_lens_top = topk_from_logits(direct_logits, req.top_k, decode_fn);
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  const RSLensPack* rs_lens_pack() const override {
    return rs_lens_.loaded() ? &rs_lens_ : nullptr;
  }

  std::string decode_token_text(int32_t token_id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return tokenizer_ ? tokenizer_->decode_token(token_id, false) : std::string{};
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const int H = manifest_.config.text.hidden_size;
    if (count <= 0 || H <= 0 ||
        vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) {
      return {};
    }
    return runtime_->project_residuals_to_logits(vecs_f32.data(), count, /*apply_final_norm=*/true,
                                                 /*apply_softcap=*/false);
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const int L = manifest_.config.text.num_hidden_layers;
    const int H = manifest_.config.text.hidden_size;
    const int V = manifest_.config.text.vocab_size;
    std::vector<int32_t> ids(req.token_ids.begin(), req.token_ids.end());
    const int T = static_cast<int>(ids.size());
    const int slot = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int src_l = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, L - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);

    std::vector<float> delta = req.delta_vec;
    float sc = req.scale;
    if (req.directional_ablate && src_l >= 0 && static_cast<int>(delta.size()) == H) {
      auto base_bf16 = runtime_->extract_trajectory(ids, {src_l});
      if (base_bf16.size() >= static_cast<std::size_t>(slot + 1) * H) {
        double dot = 0.0;
        for (int i = 0; i < H; ++i) {
          dot += static_cast<double>(bf16_bits_to_f32(base_bf16[static_cast<std::size_t>(slot) * H + i])) *
                 delta[static_cast<std::size_t>(i)];
        }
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

    bool got_logits = false;
    for (std::size_t ci = 0; ci < cap_layers.size(); ++ci) {
      std::vector<float> h_cap, lg_last;
      const bool want_last = req.return_logits && !got_logits && l_pos == T - 1 && cap_layers[ci] == L - 1;
      runtime_->extract_perturbed_layer(ids, src_l, cap_layers[ci], slot, delta, sc, true,
                                        want_last, &h_cap, want_last ? &lg_last : nullptr);
      if (h_cap.size() >= static_cast<std::size_t>(T) * H) {
        std::copy_n(h_cap.data(), static_cast<std::size_t>(T) * H,
                    out.captured_residuals.data() + ci * static_cast<std::size_t>(T) * H);
      }
      if (want_last && static_cast<int>(lg_last.size()) >= V) {
        out.logits = std::move(lg_last);
        got_logits = true;
      }
    }
    if (req.return_logits && !got_logits) {
      std::vector<float> h_fin, lg_last;
      runtime_->extract_perturbed_layer(ids, src_l, L - 1, slot, delta, sc, true,
                                        l_pos == T - 1, &h_fin, l_pos == T - 1 ? &lg_last : nullptr);
      if (l_pos == T - 1 && static_cast<int>(lg_last.size()) >= V) {
        out.logits = std::move(lg_last);
      } else if (h_fin.size() >= static_cast<std::size_t>(l_pos + 1) * H) {
        out.logits = runtime_->project_residuals_to_logits(
            h_fin.data() + static_cast<std::size_t>(l_pos) * H, 1, /*apply_final_norm=*/true,
            /*apply_softcap=*/true);
      }
    }
    return out;
  }

 private:
  struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
    ~BusyGuard() { flag.store(false, std::memory_order_relaxed); }
  };

  void try_peek_manifest() {
    if (cfg_.model_dir.empty() || !std::filesystem::exists(cfg_.model_dir)) return;
    try {
      manifest_ = mask::load_checkpoint_manifest(cfg_.model_dir.string(), cfg_.draft_dir.string());
      manifest_ready_ = true;
    } catch (...) {
    }
  }

  void ensure_loaded_locked() const {
    if (!runtime_ || !tokenizer_) {
      throw std::runtime_error("MuseBackend: model is not loaded");
    }
    if (primary_device_ >= 0) cudaSetDevice(primary_device_);
  }

  void attach_tap_sink_locked() {
    if (!runtime_) return;
    if (!ext_tap_streamer_) {
      runtime_->set_external_tap_sink({});
      return;
    }
    TapStreamer* ts = ext_tap_streamer_;
    mask::ExternalTapSink sink;
    sink.has_listener = [ts]() -> bool {
      return ts && !ts->suppressed() &&
             (ts->subscriber_count() > 0 ||
              (!ts->socket_path().empty() && (::access(ts->socket_path().c_str(), F_OK) == 0)));
    };
    sink.emit_device = [ts](const void* taps_dev, cudaStream_t producer_stream,
                            mask::TapPhase phase, std::int32_t token_id, std::int32_t pos,
                            std::uint16_t spec_accepted, std::uint16_t spec_width,
                            std::uint32_t meta_packed) {
      if (!ts) return;
      ts->emit_device_bf16(taps_dev, producer_stream, static_cast<autobrane::TapPhase>(phase),
                           token_id, pos, spec_accepted, spec_width, meta_packed);
    };
    sink.emit_tokens = [ts](mask::TapPhase phase, std::int32_t pos,
                            std::span<const std::int32_t> tokens) {
      if (!ts) return;
      ts->emit_tokens(static_cast<autobrane::TapPhase>(phase), pos, tokens);
    };
    sink.emit_logits = [ts](mask::TapPhase phase, std::int32_t token_id, std::int32_t pos,
                            float entropy_nats, float top1_prob, float top2_margin,
                            float varentropy, float eff_temp, float selected_prob,
                            std::uint32_t flags) {
      if (!ts) return;
      TapLogitStats st;
      st.entropy_nats = entropy_nats;
      st.top1_prob = top1_prob;
      st.top2_margin = top2_margin;
      st.varentropy = varentropy;
      st.eff_temp = eff_temp;
      st.selected_prob = selected_prob;
      st.flags = flags;
      ts->emit_logits(static_cast<autobrane::TapPhase>(phase), token_id, pos, st);
    };
    sink.emit_idle = [ts](std::int32_t pos) {
      if (!ts) return;
      ts->emit_idle(pos);
    };
    runtime_->set_external_tap_sink(std::move(sink));
  }

  std::vector<mask::SteeringSpec> convert_sculpt_locks_locked(
      const std::vector<SculptLockSpec>& locks) const {
    const int L = manifest_ready_ ? manifest_.config.text.num_hidden_layers : 52;
    const int H = manifest_ready_ ? manifest_.config.text.hidden_size : 6656;
    constexpr float kCalibratedGain = 0.14f;

    std::vector<mask::SteeringSpec> out;
    for (const auto& sp : locks) {
      if (static_cast<int>(sp.direction.size()) != H) continue;
      if (std::fabs(sp.strength) < 1e-4f) continue;

      const float signed_ui = sp.directional_ablate ? -std::fabs(sp.strength) : sp.strength;
      const float clamped_ui = std::clamp(signed_ui, -2.5f, 2.5f);

      mask::SteeringSpec ms;
      ms.slug = sp.id.empty() ? "sculpt" : sp.id;
      ms.label = sp.label.empty() ? ms.slug : sp.label;
      ms.strength = clamped_ui * kCalibratedGain;
      ms.layer_start = (sp.layer_start > 0 || sp.layer_end >= 0)
                           ? std::clamp(sp.layer_start, 0, L - 1)
                           : std::min(18, L - 1);
      ms.layer_end = (sp.layer_end < 0)
                         ? std::min(36, L - 1)
                         : std::clamp(sp.layer_end, ms.layer_start, L - 1);
      ms.rms_distributed = true;
      ms.directional_ablate = sp.directional_ablate;
      ms.ablate_beta = sp.directional_ablate
                           ? std::clamp(std::fabs(clamped_ui) * 0.65f, 0.15f, 1.35f)
                           : 0.0f;
      ms.vector = normalize_unit_rms(sp.direction, H);
      out.push_back(std::move(ms));
    }
    return out;
  }

  std::vector<mask::SteeringSpec> combined_steering_locked() const {
    std::vector<mask::SteeringSpec> out = steering_specs_;
    out.insert(out.end(), sculpt_lock_specs_.begin(), sculpt_lock_specs_.end());
    return out;
  }

  void apply_combined_steering_locked() {
    if (!runtime_) return;
    runtime_->set_steering(combined_steering_locked());
  }

  mask::kernels::SamplingParams to_mask_sampling(const SamplingParams& s) const {
    mask::kernels::SamplingParams out;
    out.temperature = s.temperature;
    out.top_p = s.top_p;
    out.top_k = s.top_k;
    out.min_p = s.min_p;
    out.repetition_penalty = s.repetition_penalty;
    out.presence_penalty = s.presence_penalty;
    out.frequency_penalty = s.frequency_penalty;
    out.seed = s.seed.value_or(
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    return out;
  }

  void encode_prompt_locked(const Prompt& prompt,
                            std::vector<int32_t>& out_ids,
                            std::vector<std::vector<uint16_t>>& out_img_embeds,
                            bool& out_used_chat_parser) {
    out_ids.clear();
    out_img_embeds.clear();
    out_used_chat_parser = false;

    if (!prompt.token_ids.empty()) {
      out_ids = prompt.token_ids;
      return;
    }

    if (!prompt.messages_json.empty()) {
      try {
        const auto jmsgs = json::parse(prompt.messages_json);
        if (jmsgs.is_array()) {
          std::vector<mask::text::ChatMessage> msgs;
          for (const auto& jm : jmsgs) {
            if (!jm.is_object()) continue;
            mask::text::ChatMessage cm;
            cm.role = jm.value("role", "user");
            cm.reasoning_content = jm.value("reasoning_content", "");
            if (cm.reasoning_content.empty()) cm.reasoning_content = jm.value("reasoning", "");
            cm.tool_name = jm.value("name", "");
            cm.tool_call_id = jm.value("tool_call_id", "");

            if (jm.contains("content")) {
              const auto& c = jm["content"];
              if (c.is_string()) {
                cm.content = c.get<std::string>();
              } else if (c.is_array()) {
                for (const auto& part : c) {
                  if (!part.is_object()) continue;
                  const std::string ptype = part.value("type", "");
                  if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                    cm.content += part.value("text", "");
                  } else if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                    std::string uri;
                    if (part.contains("image_url")) {
                      if (part["image_url"].is_string()) uri = part["image_url"].get<std::string>();
                      else if (part["image_url"].is_object()) uri = part["image_url"].value("url", "");
                    } else if (part.contains("url") && part["url"].is_string()) {
                      uri = part["url"].get<std::string>();
                    } else if (part.contains("source") && part["source"].is_object()) {
                      const auto& src = part["source"];
                      if (src.value("type", "") == "base64") {
                        uri = "data:" + src.value("media_type", "image/png") + ";base64," +
                              src.value("data", "");
                      }
                    }
                    if (!uri.empty() && runtime_->has_vision()) {
                      auto proc = mask::text::process_image_url_or_path(uri);
                      out_img_embeds.push_back(runtime_->encode_image(proc));
                      cm.content += "<|image_start|>";
                      for (int k = 0; k < proc.num_merged_tokens; ++k) cm.content += "<|patch|>";
                      cm.content += "<|image_end|>";
                    }
                  }
                }
              }
            }

            if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
              for (const auto& jtc : jm["tool_calls"]) {
                if (!jtc.is_object()) continue;
                mask::text::ChatToolCall tc;
                tc.id = jtc.value("id", "");
                const auto& fn = jtc.contains("function") ? jtc["function"] : jtc;
                tc.name = fn.value("name", "");
                if (fn.contains("arguments")) {
                  tc.arguments_json = fn["arguments"].is_string()
                                          ? fn["arguments"].get<std::string>()
                                          : fn["arguments"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                }
                cm.tool_calls.push_back(std::move(tc));
              }
            }
            msgs.push_back(std::move(cm));
          }

          mask::text::ChatRenderOptions copts;
          if (prompt.reasoning_effort.has_value() && !prompt.reasoning_effort->empty()) {
            copts.reasoning_effort = *prompt.reasoning_effort;
          } else if (prompt.enable_thinking.has_value() && !(*prompt.enable_thinking)) {
            copts.reasoning_effort = "low";
          } else {
            copts.reasoning_effort = cfg_.auto_think ? "high" : "low";
          }
          if (!prompt.tools_json.empty()) {
            try {
              copts.tools = json::parse(prompt.tools_json);
            } catch (...) {
            }
          }
          const std::string rendered = mask::text::render_muse_chat_prompt(msgs, copts);
          out_ids = tokenizer_->encode(rendered, /*add_bos=*/false, /*allow_special=*/true);
          out_used_chat_parser = true;
          return;
        }
      } catch (...) {
      }
    }

    // Raw text + optional PromptImage RGB buffers
    std::string text = prompt.raw_text;
    if (!prompt.images.empty() && runtime_->has_vision()) {
      std::string prefix_img;
      for (const auto& img : prompt.images) {
        if (!img.rgb || img.width <= 0 || img.height <= 0) continue;
        auto proc = mask::text::process_rgb_image(img.rgb->data(), img.width, img.height);
        out_img_embeds.push_back(runtime_->encode_image(proc));
        prefix_img += "<|image_start|>";
        for (int k = 0; k < proc.num_merged_tokens; ++k) prefix_img += "<|patch|>";
        prefix_img += "<|image_end|>";
      }
      text = prefix_img + text;
    }
    if (!text.empty()) {
      out_ids = tokenizer_->encode(text, /*add_bos=*/true, /*allow_special=*/true);
    }
  }

  LoraExtension* lora_ext() override { return this; }

  LoraStatus lora_status() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return lora_status_locked();
  }

  LoraStatus set_lora(const LoraLoadSpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (spec.mode == LoraMode::Merge) {
      throw std::runtime_error(
          "MuseBackend: merge mode is not supported for Muse Glimmer; use runtime mode");
    }
    if (spec.path.empty()) {
      return clear_lora_locked();
    }
    if (!runtime_) {
      cfg_.lora_path = spec.path;
      cfg_.lora_scale = spec.scale;
      cfg_.lora_mode = "runtime";
      cfg_.lora_dtype = "bf16";
      return lora_status_locked();
    }
    const auto st = from_mask_lora(runtime_->set_lora(spec.path, spec.scale));
    cfg_.lora_path = spec.path;
    cfg_.lora_scale = spec.scale;
    cfg_.lora_mode = "runtime";
    cfg_.lora_dtype = "bf16";
    return st;
  }

  LoraStatus set_lora_scale(float scale) override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.lora_scale = scale;
    if (!runtime_) {
      return lora_status_locked();
    }
    const auto raw = runtime_->set_lora_scale(scale);
    if (!raw.loaded) return lora_status_locked();
    return from_mask_lora(raw);
  }

  LoraStatus clear_lora() override {
    std::lock_guard<std::mutex> lk(mu_);
    return clear_lora_locked();
  }

 private:
  static LoraStatus from_mask_lora(const mask::LoraInfo& src) {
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
    if (runtime_) {
      const auto raw = runtime_->lora_info();
      if (raw.loaded) return from_mask_lora(raw);
    }
    LoraStatus out;
    out.supported = true;
    out.loaded = false;
    out.active = false;
    out.path = cfg_.lora_path.string();
    out.name = cfg_.lora_path.empty() ? std::string{} : cfg_.lora_path.filename().string();
    out.mode = "runtime";
    out.dtype = "bf16";
    out.scale = cfg_.lora_scale;
    out.live_scale_supported = true;
    return out;
  }

  LoraStatus clear_lora_locked() {
    cfg_.lora_path.clear();
    if (runtime_) {
      runtime_->clear_lora();
    }
    return lora_status_locked();
  }

  ProfileConfig cfg_;
  mutable std::mutex mu_;
  std::atomic<bool> busy_{false};
  std::string state_ = "unloaded";
  std::string last_error_;

  bool manifest_ready_ = false;
  mask::CheckpointManifest manifest_;
  std::unique_ptr<mask::text::Tokenizer> tokenizer_;
  std::unique_ptr<mask::MaskRuntime> runtime_;
  RSLensPack rs_lens_;

  int primary_device_ = -1;
  std::size_t primary_vram_used_bytes_ = 0;
  std::size_t host_ram_used_bytes_ = 0;
  double last_prefill_tps_ = 0.0;
  double last_decode_tps_ = 0.0;
  double last_spec_accept_rate_ = 0.0;
  float last_effective_temp_ = 0.0f;

  TapStreamer* ext_tap_streamer_ = nullptr;
  std::vector<mask::SteeringSpec> steering_specs_;
  std::vector<mask::SteeringSpec> sculpt_lock_specs_;
  LexotomySpec lexotomy_spec_;

  std::vector<int32_t> last_run_prompt_ids_;
  std::vector<int32_t> last_run_gen_ids_;
  mask::kernels::SamplingParams last_run_sampling_{};
  bool last_run_used_chat_parser_ = false;
};

}  // namespace

std::unique_ptr<ModelBackend> create_muse_backend(const ProfileConfig& cfg) {
  return std::make_unique<MuseBackend>(cfg);
}

}  // namespace autobrane
