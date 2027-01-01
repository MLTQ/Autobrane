#include "qwen4_backend.h"

#include "autobrane/decision_api.h"
#include "autobrane/lora.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"
#include "qwunner/config.h"
#include "qwunner/generator.h"
#include "text/chat.h"
#include "text/image_processor.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <optional>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace autobrane {
namespace {

using json = nlohmann::json;

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

float bf16_bits_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
}

qwunner::model::KvFormat parse_kv_format(const std::string& raw) {
  const auto s = to_lower_copy(raw);
  if (s == "bf16") return qwunner::model::KvFormat::BF16;
  if (s == "fp8" || s == "k8v8") return qwunner::model::KvFormat::K8V8;
  if (s == "k4v4" || s == "q4" || s == "tq4" || s == "loopdelta") {
    return qwunner::model::KvFormat::K4V4;
  }
  return qwunner::model::KvFormat::K8V4;  // "auto" or "k8v4"
}

qwunner::model::IdxFormat parse_idx_format(const std::string& raw) {
  const auto s = to_lower_copy(raw);
  if (s == "bf16") return qwunner::model::IdxFormat::BF16;
  if (s == "fp8") return qwunner::model::IdxFormat::FP8;
  if (s == "q4" || s == "q4_0") return qwunner::model::IdxFormat::Q4_0;
  return qwunner::model::IdxFormat::Auto;
}

std::vector<int> compute_tap_layers(int num_layers) {
  if (num_layers <= 0) return {};
  if (num_layers < 4) {
    std::vector<int> out;
    for (int i = 0; i < num_layers; ++i) out.push_back(i);
    return out;
  }
  return {
      std::clamp(num_layers / 4 - 1, 0, num_layers - 1),
      std::clamp(num_layers / 2 - 1, 0, num_layers - 1),
      std::clamp((3 * num_layers) / 4 - 1, 0, num_layers - 1),
      num_layers - 1,
  };
}

std::vector<std::string> compute_tap_labels(const std::vector<int>& layers, int num_layers) {
  std::vector<std::string> labels;
  labels.reserve(layers.size());
  for (int l : layers) {
    if (l == num_layers - 1) {
      labels.push_back("L" + std::to_string(l) + " (Final)");
    } else {
      labels.push_back("L" + std::to_string(l));
    }
  }
  return labels;
}

std::string trim_verbalization(std::string raw) {
  if (const auto p_nl = raw.find('\n'); p_nl != std::string::npos) raw.resize(p_nl);
  if (const auto p_ar = raw.find("->"); p_ar != std::string::npos && p_ar > 0) raw.resize(p_ar);
  auto is_trim = [](unsigned char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '"' || ch == '\'' || ch == '`';
  };
  while (!raw.empty() && is_trim(static_cast<unsigned char>(raw.front()))) raw.erase(raw.begin());
  while (!raw.empty() && (is_trim(static_cast<unsigned char>(raw.back())) || raw.back() == '.')) {
    raw.pop_back();
  }
  return raw;
}

qwunner::model::SteeringSpec to_qw_steer(const SteeringSpec& sp, int num_layers) {
  qwunner::model::SteeringSpec out;
  out.slug = sp.slug;
  out.label = sp.label.empty() ? sp.slug : sp.label;
  out.strength = sp.strength;
  out.layer_start = std::max(0, sp.layer_start);
  out.layer_end = (sp.layer_end < 0) ? (num_layers - 1) : std::min(sp.layer_end, num_layers - 1);
  out.stream_mask = sp.stream_mask & 0xFu;
  if (out.stream_mask == 0u) out.stream_mask = 0xFu;
  out.rms_distributed = sp.rms_distributed;
  out.directional_ablate = sp.directional_ablate;
  if (sp.directional_ablate) {
    out.ablate_beta = std::max(0.0f, std::abs(sp.strength));
  }
  out.vector = sp.direction;
  return out;
}

qwunner::model::SteeringSpec to_qw_lock(const SculptLockSpec& sp, int num_layers) {
  qwunner::model::SteeringSpec out;
  out.slug = sp.id.empty() ? "sculpt_lock" : sp.id;
  out.label = sp.label.empty() ? out.slug : sp.label;
  out.layer_start = std::max(0, sp.layer_start);
  out.layer_end = (sp.layer_end < 0) ? (num_layers - 1) : std::min(sp.layer_end, num_layers - 1);
  out.stream_mask = 0xFu;
  out.rms_distributed = true;
  out.directional_ablate = sp.directional_ablate;
  if (sp.directional_ablate) {
    out.ablate_beta = std::clamp(std::abs(sp.strength), 0.0f, 1.5f);
    out.strength = -std::abs(sp.strength);
  } else {
    out.strength = sp.strength;
  }
  out.vector = sp.direction;
  return out;
}

double logsumexp_span(const std::vector<float>& vals) {
  if (vals.empty()) return -1e30;
  float mx = vals[0];
  for (float v : vals) mx = std::max(mx, v);
  double s = 0.0;
  for (float v : vals) s += std::exp(static_cast<double>(v - mx));
  return static_cast<double>(mx) + std::log(std::max(s, 1e-30));
}

class Qwen4Backend final : public ModelBackend, public LoopExtension, public LoraExtension {
 public:
  explicit Qwen4Backend(const ProfileConfig& cfg) : profile_(cfg) {
    loop_passes_ = std::clamp(cfg.loop_passes > 0 ? cfg.loop_passes : 1, 1, 4);
    try_probe_metadata(cfg.model_dir);
  }

  ~Qwen4Backend() override {
    try {
      unload();
    } catch (...) {
    }
  }

  ModelInfo info() const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    std::lock_guard<std::mutex> lk(meta_mu_);
    ModelInfo mi;
    mi.id = profile_.id.empty() ? "qwen4" : profile_.id;
    mi.family = "qwen4";
    mi.display_name = profile_.display_name.empty() ? "Qwen 4" : profile_.display_name;
    mi.model_id = profile_.model_id.empty() ? "Qwen4-35B-A3B" : profile_.model_id;
    mi.theme_hex = "#FF6B35";
    mi.num_layers = model_cfg_valid_ ? model_cfg_.layers : 40;
    mi.hidden_dim = model_cfg_valid_ ? model_cfg_.hidden : 2048;
    mi.vocab_size = model_cfg_valid_ ? model_cfg_.vocab : 248320;
    mi.max_ctx = loaded_.load(std::memory_order_acquire) && gen_
                     ? gen_->max_model_len()
                     : (profile_.max_ctx > 0 ? profile_.max_ctx : 65536);
    mi.default_tap_layers = compute_tap_layers(mi.num_layers);
    mi.tap_labels = compute_tap_labels(mi.default_tap_layers, mi.num_layers);
    mi.caps = kCapText | kCapThinking | kCapSpeculative | kCapSidecarKV | kCapSteering |
              kCapAblation | kCapSelfIE | kCapLexotomy | kCapLogitLens | kCapJacobianLens |
              kCapLoopDepth | kCapRSLensPack | kCapLora;
    if (!model_cfg_valid_ || model_cfg_.vision.present) {
      mi.caps |= kCapVision;
    }
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport rep;
    const auto* pri = hw.primary();
    const auto* sc = hw.sidecar();
    rep.primary_vram_available_bytes = hw.usable_primary_vram();
    rep.sidecar_vram_available_bytes =
        sc ? (sc->free_vram_bytes > 0 ? sc->free_vram_bytes : sc->total_vram_bytes) : 0;
    rep.host_ram_available_bytes = hw.usable_host_ram();

    qwunner::model::ModelConfig mc;
    bool have_mc = false;
    if (!cfg.model_dir.empty() && std::filesystem::exists(cfg.model_dir / "config.json")) {
      try {
        mc = qwunner::model::ModelConfig::load_dir(cfg.model_dir);
        have_mc = true;
      } catch (...) {
      }
    }
    if (!have_mc) {
      std::lock_guard<std::mutex> lk(meta_mu_);
      if (model_cfg_valid_) {
        mc = model_cfg_;
        have_mc = true;
      }
    }
    if (!have_mc) {
      rep.fits = pri != nullptr;
      rep.summary = "Checkpoint config.json not present yet; exact budget available after download.";
      return rep;
    }

    const bool use_sidecar = cfg.enable_sidecar_kv && hw.has_sidecar_gpu();
    qwunner::model::MemoryEstimateOptions opt;
    opt.max_ctx = cfg.max_ctx > 0 ? cfg.max_ctx : 65536;
    opt.dense_fp8 = true;
    opt.embed_cpu = cfg.embed_cpu;
    opt.enable_mtp = false;  // matches RuntimeOptions::mtp default (false) in load()
    opt.enable_vision = cfg.enable_vision && mc.vision.present;
    opt.kv_sidecar = use_sidecar;
    opt.kv_format = parse_kv_format(cfg.kv_format);
    if (auto it = cfg.extra.find("idx_format"); it != cfg.extra.end() && !it->second.empty()) {
      opt.idx_format = parse_idx_format(it->second);
    }
    if (!use_sidecar) {
      if (auto it = cfg.extra.find("kv_slab_tokens"); it != cfg.extra.end() && !it->second.empty()) {
        opt.kv_slab_tokens = std::stoi(it->second);
      }
    }
    if (!cfg.expert_pack_path.empty() && std::filesystem::exists(cfg.expert_pack_path)) {
      const auto q = to_lower_copy(cfg.experts_quant);
      if (q == "vq2") opt.expert_bpw_override = 2.8f;
      else opt.expert_bpw_override = 3.5f;  // OQ3 default pack
    }

    const auto est = qwunner::model::estimate_memory(mc, opt);
    rep.primary_vram_required_bytes = est.primary_gpu_bytes(use_sidecar);
    if (!cfg.lora_path.empty() && cfg.lora_mode != "merge" && std::filesystem::exists(cfg.lora_path)) {
      try {
        const auto desc = inspect_lora_adapter(cfg.lora_path);
        // Runtime BF16/FP8 LoRA takes at most ~file_bytes (half when FP32->BF16).
        rep.primary_vram_required_bytes += desc.file_bytes + (4ULL << 20);
      } catch (...) {
      }
    }
    rep.sidecar_vram_required_bytes = est.sidecar_gpu_bytes(use_sidecar);
    rep.host_ram_required_bytes = est.total_host_ram_bytes();

    const bool pri_ok = pri != nullptr &&
                        rep.primary_vram_required_bytes <= rep.primary_vram_available_bytes;
    const bool sc_ok = !use_sidecar ||
                       rep.sidecar_vram_required_bytes <= rep.sidecar_vram_available_bytes;
    const bool ram_ok = rep.host_ram_required_bytes <= rep.host_ram_available_bytes;
    rep.fits = pri_ok && sc_ok;

    std::ostringstream oss;
    oss << "Qwen4 (" << mc.layers << "L, H=" << mc.hidden << ", ctx=" << opt.max_ctx
        << ", kv=" << qwunner::model::to_string(opt.kv_format) << "): primary VRAM "
        << (rep.primary_vram_required_bytes >> 20) << " / "
        << (rep.primary_vram_available_bytes >> 20) << " MiB";
    if (use_sidecar) {
      oss << ", sidecar VRAM " << (rep.sidecar_vram_required_bytes >> 20) << " / "
          << (rep.sidecar_vram_available_bytes >> 20) << " MiB";
    }
    oss << ", host mmap/RAM " << (rep.host_ram_required_bytes >> 20) << " MiB";
    rep.summary = oss.str();

    if (!pri_ok) {
      rep.warnings.push_back("Estimated primary VRAM exceeds currently free primary GPU VRAM.");
    }
    if (!sc_ok) {
      rep.warnings.push_back("Sidecar KV estimate exceeds secondary GPU free VRAM; disable sidecar or lower max_ctx.");
    }
    if (!ram_ok) {
      rep.warnings.push_back("Host PLE mmap + embeddings exceed usable RAM guard; OS demand-paging will apply.");
    }
    return rep;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw,
            ProgressCb progress = nullptr) override {
    std::lock_guard<std::mutex> lk(mu_);
    std::unique_lock<std::shared_mutex> llk(life_mu_);
    if (loaded_.load(std::memory_order_acquire)) return;
    if (!hw.has_primary_gpu()) {
      throw std::runtime_error("Qwen4 backend requires a CUDA-capable primary GPU");
    }
    if (cfg.model_dir.empty() || !std::filesystem::exists(cfg.model_dir)) {
      throw std::runtime_error("Qwen4 model_dir does not exist: " + cfg.model_dir.string());
    }

    state_str_ = "loading";
    last_error_.clear();
    profile_ = cfg;
    last_hw_ = hw;
    primary_dev_ = hw.primary_device;

    try {
      if (progress) progress(0.05, "Loading Qwen4 tokenizer & config");
      try_probe_metadata(cfg.model_dir);
      chat_ = std::make_unique<qwunner::text::ChatFormat>(
          qwunner::text::ChatFormat::load(cfg.model_dir));

      qwunner::model::RuntimeOptions opt;
      opt.model_dir = cfg.model_dir;
      opt.primary_device = hw.primary_device;
      opt.kv_sidecar = cfg.enable_sidecar_kv && hw.has_sidecar_gpu();
      opt.sidecar_device = opt.kv_sidecar ? hw.sidecar_device : -1;
      opt.max_ctx = cfg.max_ctx;
      opt.prefill_chunk = cfg.prefill_chunk > 0 ? cfg.prefill_chunk : 1024;
      opt.kv_format = parse_kv_format(cfg.kv_format);
      opt.embed_cpu = cfg.embed_cpu;
      opt.enable_vision = cfg.enable_vision;
      opt.start_unloaded = false;
      opt.loop_passes = std::clamp(cfg.loop_passes > 0 ? cfg.loop_passes : loop_passes_, 1, 4);
      loop_passes_ = opt.loop_passes;

      if (!cfg.expert_pack_path.empty() && std::filesystem::exists(cfg.expert_pack_path)) {
        opt.experts_quant = cfg.expert_pack_path;
      }
      if (cfg.enable_spec && !cfg.draft_dir.empty() && std::filesystem::exists(cfg.draft_dir)) {
        opt.dflash_dir = cfg.draft_dir;
      }
      if (!cfg.enable_spec) {
        opt.spec_mode = "none";
      }
      if (!cfg.rs_lens_path.empty() && std::filesystem::exists(cfg.rs_lens_path)) {
        opt.rs_lens_path = cfg.rs_lens_path;
        opt.neuron_lens = true;
      }
      if (!cfg.lora_path.empty() && std::filesystem::exists(cfg.lora_path)) {
        opt.lora_path = cfg.lora_path;
        opt.lora_scale = cfg.lora_scale;
        opt.lora_mode = cfg.lora_mode.empty() ? "runtime" : cfg.lora_mode;
        opt.lora_dtype = cfg.lora_dtype.empty() ? "auto" : cfg.lora_dtype;
      }

      // Optional backend-specific extras from ProfileConfig::extra
      auto get_extra = [&](const char* k) -> std::optional<std::string> {
        auto it = cfg.extra.find(k);
        if (it != cfg.extra.end() && !it->second.empty()) return it->second;
        return std::nullopt;
      };
      if (auto v = get_extra("ple_dir")) opt.ple_dir = *v;
      if (auto v = get_extra("dmtp_dir")) opt.dmtp_dir = *v;
      if (auto v = get_extra("loop_dir")) opt.loop_dir = *v;
      if (auto v = get_extra("loop_gate_path")) opt.loop_gate_path = *v;
      if (auto v = get_extra("kv_cache_dir")) opt.kv_cache_dir = *v;
      if (auto v = get_extra("spec_mode")) opt.spec_mode = *v;
      if (auto v = get_extra("ple_int4")) opt.ple_int4 = (*v == "1" || *v == "true");
      if (auto v = get_extra("prefix_cache_gb")) opt.prefix_cache_gb = std::stod(*v);
      if (auto v = get_extra("kv_slab_tokens")) opt.kv_slab_tokens = std::stoi(*v);
      if (auto v = get_extra("idx_format")) opt.idx_format = parse_idx_format(*v);
      if (auto v = get_extra("kv_vmm")) opt.kv_vmm = (*v == "1" || *v == "true");
      if (auto v = get_extra("qsa_expand")) opt.qsa_expand = std::stoi(*v);
      if (auto v = get_extra("qsa_head_bonus")) opt.qsa_head_bonus = std::stof(*v);
      if (auto v = get_extra("qsa_shared_idx")) opt.qsa_shared_idx = (*v == "1" || *v == "true");
      if (auto v = get_extra("index_weights_path")) opt.index_weights_path = *v;
      if (auto v = get_extra("mflash_lookahead")) opt.mflash_lookahead = (*v == "1" || *v == "true");

      const auto* pri_info = hw.primary();
      const auto* sc_info = hw.sidecar();
      spdlog::info(
          "[qwen4] Loading checkpoint {} on primary GPU {} ({}){}",
          cfg.model_dir.string(), hw.primary_device,
          pri_info ? pri_info->name : "CUDA",
          opt.kv_sidecar
              ? (" + sidecar GPU " + std::to_string(hw.sidecar_device) + " (" +
                 (sc_info ? sc_info->name : "CUDA") + ")")
              : "");

      if (progress) progress(0.20, "Allocating Qwen4 GPU runtime & loading weights");
      gen_ = qwunner::model::make_generator(opt);
      {
        std::lock_guard<std::mutex> mlk(meta_mu_);
        model_cfg_ = gen_->config();
        model_cfg_valid_ = true;
      }

      if (!cfg.rs_lens_path.empty() && std::filesystem::exists(cfg.rs_lens_path)) {
        try {
          rs_lens_pack_.load(cfg.rs_lens_path, model_cfg_.layers, model_cfg_.hidden);
        } catch (const std::exception& ex) {
          spdlog::warn("[qwen4] Failed to load Autobrane RSLensPack ({}): {}",
                       cfg.rs_lens_path.string(), ex.what());
        }
      }

      if (progress) progress(0.92, "Applying armed steering, lexotomy, and tap hooks");
      push_combined_steering_locked();
      push_lexotomy_locked();
      push_tap_sink_locked();

      loaded_.store(true, std::memory_order_release);
      state_str_ = "loaded";
      if (progress) progress(1.0, "Qwen4 ready");
    } catch (const std::exception& ex) {
      last_error_ = ex.what();
      state_str_ = "error";
      gen_.reset();
      chat_.reset();
      rs_lens_pack_.unload();
      loaded_.store(false, std::memory_order_release);
      throw;
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    std::unique_lock<std::shared_mutex> llk(life_mu_);
    if (!loaded_.load(std::memory_order_acquire) && !gen_) {
      state_str_ = "unloaded";
      return;
    }
    state_str_ = "unloading";
    loaded_.store(false, std::memory_order_release);
    if (gen_) {
      gen_->set_external_tap_sink(nullptr);
      gen_->unload();
      gen_.reset();
    }
    rs_lens_pack_.unload();
    chat_.reset();
    state_str_ = "unloaded";
  }

  bool is_loaded() const override { return loaded_.load(std::memory_order_acquire); }

  TelemetrySnapshot telemetry() const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    TelemetrySnapshot t;
    t.loaded = loaded_.load(std::memory_order_acquire);
    t.active_requests = active_reqs_.load(std::memory_order_relaxed);
    t.busy = t.active_requests > 0;
    t.state = t.loaded ? "loaded" : state_str_;
    t.last_prefill_tps = last_prefill_tps_.load(std::memory_order_relaxed);
    t.last_decode_tps = last_decode_tps_.load(std::memory_order_relaxed);
    t.spec_accept_rate = last_spec_accept_.load(std::memory_order_relaxed);
    t.active_loop_passes = loop_passes_;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      t.active_steering_count = static_cast<int>(steering_specs_.size());
      t.active_sculpt_lock_count = static_cast<int>(sculpt_locks_.size());
      t.last_error = last_error_;
    }
    if (t.loaded && gen_) {
      const auto rt = gen_->runtime_telemetry();
      t.primary_vram_used_bytes = rt.primary_vram_used_bytes;
      t.sidecar_vram_used_bytes = rt.sidecar_vram_used_bytes;
      t.kv_used_tokens = rt.kv_used_tokens;
      t.kv_max_tokens = rt.kv_max_tokens;
      t.effective_temp = rt.effective_temp;
      const auto ls = gen_->get_lora();
      t.lora_loaded = ls.loaded;
      t.lora_scale = ls.scale;
      t.lora_name = ls.name;
      t.lora_mode = ls.mode;
      t.lora_vram_bytes = ls.vram_bytes;
    }
    return t;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens,
                         std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    bool start_in_thinking = prompt.enable_thinking.value_or(profile_.auto_think);
    qwunner::text::ExpandedVisionPrompt expanded;
    bool has_vision_input = false;
    std::vector<std::int32_t> prompt_ids;

    if (!prompt.token_ids.empty()) {
      prompt_ids = prompt.token_ids;
    } else if (!prompt.messages_json.empty()) {
      const auto msgs = json::parse(prompt.messages_json);
      const auto tools = prompt.tools_json.empty() ? json() : json::parse(prompt.tools_json);
      qwunner::text::ChatOptions copt;
      copt.enable_thinking = start_in_thinking;
      if (prompt.reasoning_effort) copt.reasoning_effort = *prompt.reasoning_effort;
      if (gen_->has_vision()) {
        expanded = chat_->render_multimodal(msgs, tools, copt);
        prompt_ids = expanded.token_ids;
        has_vision_input = !expanded.images.empty();
      } else {
        prompt_ids = chat_->render(msgs, tools, copt);
      }
    } else {
      prompt_ids = chat_->tokenizer().encode(prompt.raw_text, /*allow_special=*/true);
      start_in_thinking = false;
    }

    // Handle caller-supplied raw RGB PromptImages when present alongside raw_text/token_ids.
    if (!has_vision_input && !prompt.images.empty() && gen_->has_vision()) {
      std::vector<qwunner::text::ProcessedImage> imgs;
      imgs.reserve(prompt.images.size());
      for (const auto& img : prompt.images) {
        if (img.rgb && img.width > 0 && img.height > 0) {
          imgs.push_back(qwunner::text::process_image_rgb(img.rgb->data(), img.width, img.height));
        }
      }
      if (!imgs.empty()) {
        const auto pad_id = chat_->tokenizer().token_id("<|image_pad|>").value_or(248056);
        expanded = qwunner::text::expand_vision_tokens_and_mrope(prompt_ids, std::move(imgs),
                                                                 pad_id);
        prompt_ids = expanded.token_ids;
        has_vision_input = !expanded.images.empty();
      }
    }

    if (prompt_ids.empty()) {
      prompt_ids.push_back(model_cfg_.bos_token_id);
    }

    qwunner::model::Sampling smp = build_sampling(params.sampling);
    if (params.think_budget >= 0) {
      smp.max_think_tokens = params.think_budget;
    } else if (prompt.enable_thinking.has_value() && !(*prompt.enable_thinking)) {
      smp.max_think_tokens = 0;
    }
    std::vector<std::int32_t> stop_ids = params.stop_ids.empty() ? chat_->stop_ids() : params.stop_ids;
    const json tools_json = prompt.tools_json.empty() ? json() : json::parse(prompt.tools_json);
    qwunner::text::ChatOptions copt;
    copt.enable_thinking = start_in_thinking;
    auto parser = chat_->parser(copt, tools_json, params.stop_strings);

    // Honor per-request stream_taps flag cleanly
    const bool prev_tap_sup = tap_streamer_ ? tap_streamer_->suppressed() : false;
    if (tap_streamer_ && !params.stream_taps) tap_streamer_->set_suppressed(true);
    struct TapSupRestore {
      TapStreamer* ts;
      bool prev;
      bool active;
      ~TapSupRestore() {
        if (active && ts) ts->set_suppressed(prev);
      }
    } tap_sup_guard{tap_streamer_, prev_tap_sup, tap_streamer_ != nullptr && !params.stream_taps};

    std::vector<std::int32_t> gen_ids;
    std::string full_text;
    std::string full_reasoning;
    std::vector<ToolCall> tool_calls;
    bool hit_stop = false;

    auto convert_tcs = [](const std::vector<qwunner::text::ToolCall>& src) {
      std::vector<ToolCall> dst;
      dst.reserve(src.size());
      for (const auto& tc : src) {
        dst.push_back(ToolCall{tc.index, tc.id, tc.name, tc.arguments});
      }
      return dst;
    };

    auto cb = [&](std::span<const std::int32_t> toks) -> bool {
      if (cancel.load(std::memory_order_acquire)) return false;
      if (toks.empty()) return true;  // prefill chunk keepalive
      for (std::int32_t tid : toks) {
        gen_ids.push_back(tid);
        const auto d = parser.feed(tid);
        full_reasoning += d.reasoning_content;
        full_text += d.content;
        auto d_tcs = convert_tcs(d.tool_calls);
        for (const auto& tc : d_tcs) tool_calls.push_back(tc);
        if (on_tokens && (!d.content.empty() || !d.reasoning_content.empty() || !d_tcs.empty())) {
          TokenDelta td;
          td.token_id = tid;
          td.text = d.content;
          td.reasoning_text = d.reasoning_content;
          td.tool_calls = std::move(d_tcs);
          td.is_thinking = !d.reasoning_content.empty() && d.content.empty();
          if (!on_tokens(td)) return false;
        }
        if (parser.finished()) {
          hit_stop = true;
          return false;
        }
      }
      return true;
    };

    qwunner::model::GenerateStats qst;
    if (has_vision_input) {
      std::vector<qwunner::model::VisionImageInput> vis_inputs;
      vis_inputs.reserve(expanded.images.size());
      for (const auto& pi : expanded.images) {
        vis_inputs.push_back(qwunner::model::VisionImageInput{
            pi.image.patches_bf16.data(), pi.image.grid_h, pi.image.grid_w,
            pi.token_offset, pi.token_count, pi.image.content_hash});
      }
      qwunner::model::VisionPrompt vp;
      vp.images = vis_inputs;
      vp.mrope_t = expanded.mrope_t;
      vp.mrope_h = expanded.mrope_h;
      vp.mrope_w = expanded.mrope_w;
      vp.mrope_delta = expanded.mrope_delta;
      qst = gen_->generate_multimodal(prompt_ids, vp, params.max_new_tokens, smp, stop_ids, cb);
    } else {
      qst = gen_->generate(prompt_ids, params.max_new_tokens, smp, stop_ids, cb);
    }

    const auto tail = parser.finish();
    auto tail_tcs = convert_tcs(tail.tool_calls);
    for (const auto& tc : tail_tcs) tool_calls.push_back(tc);
    if (!tail.reasoning_content.empty() || !tail.content.empty() || !tail_tcs.empty()) {
      full_reasoning += tail.reasoning_content;
      full_text += tail.content;
      if (on_tokens) {
        TokenDelta td;
        td.text = tail.content;
        td.reasoning_text = tail.reasoning_content;
        td.tool_calls = std::move(tail_tcs);
        td.is_thinking = !tail.reasoning_content.empty() && tail.content.empty();
        on_tokens(td);
      }
    }

    // Record last run for counterfactual branch_steer()
    last_prompt_ids_ = prompt_ids;
    last_gen_ids_ = gen_ids;
    last_start_in_thinking_ = start_in_thinking;
    last_sampling_ = smp;

    GenerateStats out;
    out.prompt_tokens = qst.prompt_tokens;
    out.reused_tokens = qst.reused_tokens + qst.ring_restored_tokens;
    out.generated_tokens = qst.generated_tokens;
    out.prefill_seconds = qst.prefill_seconds;
    out.decode_seconds = qst.decode_seconds;
    out.spec_rounds = qst.spec_rounds + qst.lookup_rounds;
    out.spec_accepted = qst.spec_accepted + qst.lookup_accepted;
    out.tool_calls = std::move(tool_calls);
    out.finish_reason = cancel.load(std::memory_order_acquire)
                            ? "cancelled"
                            : (!out.tool_calls.empty()
                                   ? "tool_calls"
                                   : (hit_stop || parser.finished() ? "stop" : "length"));
    out.full_text = std::move(full_text);
    out.full_reasoning = std::move(full_reasoning);

    last_prefill_tps_.store(out.prefill_tps(), std::memory_order_relaxed);
    last_decode_tps_.store(out.decode_tps(), std::memory_order_relaxed);
    if (out.spec_rounds > 0) {
      last_spec_accept_.store(
          static_cast<double>(out.spec_accepted) / static_cast<double>(out.spec_rounds),
          std::memory_order_relaxed);
    }
    return out;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    std::vector<std::int32_t> prefix_ids = tokenize_prompt_locked(req.prompt);
    if (prefix_ids.empty()) prefix_ids.push_back(model_cfg_.bos_token_id);

    qwunner::model::DecisionQuestionTokens q;
    // Always keep at least one token in suffix_tokens so score_decision_batch never
    // encounters an empty tail when prefix_ids aligns with a prefix-cache boundary.
    q.suffix_tokens.push_back(prefix_ids.back());
    prefix_ids.pop_back();
    q.option_token_ids.reserve(req.choices.size());
    for (const auto& ch : req.choices) {
      if (!ch.token_ids.empty()) {
        q.option_token_ids.push_back(ch.token_ids);
      } else {
        auto ids = chat_->tokenizer().encode(ch.label, /*allow_special=*/true);
        std::vector<std::int32_t> variants;
        if (!ids.empty()) variants.push_back(ids.front());
        if (!ch.label.empty() && ch.label[0] != ' ') {
          auto sp_ids = chat_->tokenizer().encode(" " + ch.label, /*allow_special=*/true);
          if (!sp_ids.empty() && (variants.empty() || sp_ids.front() != variants.front())) {
            variants.push_back(sp_ids.front());
          }
        }
        if (variants.empty()) variants.push_back(0);
        q.option_token_ids.push_back(std::move(variants));
      }
    }

    DecisionResult res;
    if (q.option_token_ids.empty()) return res;

    const auto batch = gen_->score_decision_batch(prefix_ids, {q}, /*reuse_prefix=*/true);
    if (batch.questions.empty()) return res;

    const auto& ql = batch.questions.front();
    const std::size_t n = ql.option_logits.size();
    res.logprobs.resize(n);
    res.probs.resize(n);
    const double lse = logsumexp_span(ql.option_logits);
    double best_lp = -1e30;
    double ent = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double lp = static_cast<double>(ql.option_logits[i]) - lse;
      const double p = std::exp(lp);
      res.logprobs[i] = static_cast<double>(ql.option_logits[i] - ql.full_logsumexp);
      res.probs[i] = p;
      if (lp > best_lp) {
        best_lp = lp;
        res.best_index = static_cast<int>(i);
      }
      if (p > 1e-12) ent -= p * std::log(p);
    }
    res.entropy = req.return_entropy ? ent : 0.0;
    return res;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    return chat_->tokenizer().encode(text, /*allow_special=*/false);
  }

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    if (cancel.load(std::memory_order_acquire)) {
      DecisionBatchRes r;
      r.cancelled = true;
      return r;
    }

    const auto& tok = chat_->tokenizer();
    auto append_special = [&](std::vector<std::int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = tok.encode(s, /*allow_special=*/true);
      dst.insert(dst.end(), t.begin(), t.end());
    };
    auto append_data = [&](std::vector<std::int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = tok.encode(s, /*allow_special=*/false);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    std::vector<std::int32_t> prefix_ids;
    if (!req.null_mode && !req.messages_json.empty()) {
      json msgs = json::parse(req.messages_json);
      bool has_sys = false;
      for (const auto& m : msgs) {
        if (m.is_object() && m.contains("role") && m["role"].is_string()) {
          const std::string r = m["role"].get<std::string>();
          if (r == "system" || r == "developer") has_sys = true;
        }
      }
      if (!has_sys && !req.system_prompt.empty()) {
        json with_sys = json::array();
        with_sys.push_back(json{{"role", "system"}, {"content", req.system_prompt}});
        for (const auto& m : msgs) with_sys.push_back(m);
        msgs = std::move(with_sys);
      }
      qwunner::text::ChatOptions copt;
      copt.enable_thinking = false;
      prefix_ids = chat_->render(msgs, json(), copt);
      const auto asst_tail =
          tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", /*allow_special=*/true);
      if (prefix_ids.size() >= asst_tail.size() &&
          std::equal(asst_tail.begin(), asst_tail.end(),
                     prefix_ids.end() - static_cast<std::ptrdiff_t>(asst_tail.size()))) {
        prefix_ids.resize(prefix_ids.size() - asst_tail.size());
      }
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

    std::vector<qwunner::model::DecisionQuestionTokens> qtoks;
    qtoks.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      qwunner::model::DecisionQuestionTokens qt;
      append_data(qt.suffix_tokens, q.suffix_text);
      append_special(qt.suffix_tokens, "<|im_end|>\n<|im_start|>assistant\n");
      append_special(qt.suffix_tokens,
                     req.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
      if (!req.answer_prefix.empty()) append_data(qt.suffix_tokens, req.answer_prefix);
      qt.option_token_ids = q.option_token_ids;
      qtoks.push_back(std::move(qt));
    }

    const auto batch = gen_->score_decision_batch(prefix_ids, qtoks, req.reuse_prefix);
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
    return eval_nll_from(tokens, 1);
  }

  double eval_nll_from(std::span<const int32_t> tokens, int start_pos) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    return gen_->score_sequence_nll(tokens, std::max(1, start_pos));
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    const int L = model_cfg_.layers;
    const int H = model_cfg_.hidden;
    std::vector<int> layers = req.layers.empty() ? compute_tap_layers(L) : req.layers;
    for (int& l : layers) l = std::clamp(l, 0, L - 1);

    ResidualBatch batch;
    batch.num_layers = static_cast<int>(layers.size());
    batch.hidden_dim = H;
    batch.layer_indices = layers;
    batch.layer_labels = compute_tap_labels(layers, L);

    const bool all_tokens = (req.pool == "all_tokens");
    const bool use_last = (req.pool == "last");
    const bool use_final_readout = (req.readout == "final");

    const std::size_t total_p = req.prompts.size();
    for (std::size_t pi = 0; pi < total_p; ++pi) {
      if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
      const auto& prompt_str = req.prompts[pi];
      auto ids = chat_->tokenizer().encode(prompt_str, /*allow_special=*/true);
      if (ids.empty()) ids = chat_->tokenizer().encode(" ", /*allow_special=*/false);
      if (ids.empty()) ids.push_back(model_cfg_.bos_token_id);

      const auto traj = gen_->extract_trajectory(ids);
      const int T = std::max(1, traj.tokens);
      batch.item_token_counts.push_back(T);

      if (all_tokens) {
        for (int t = 0; t < T; ++t) {
          const int32_t tid = ids[static_cast<std::size_t>(t)];
          batch.token_ids.push_back(tid);
          batch.token_texts.push_back(chat_->tokenizer().token_bytes(tid));
          for (int l : layers) {
            const std::uint16_t* row =
                (use_final_readout && l == L - 1)
                    ? (traj.final_mix_bf16.data() + static_cast<std::size_t>(t) * H)
                    : (traj.layer_mix_bf16.data() +
                       (static_cast<std::size_t>(l) * T + static_cast<std::size_t>(t)) * H);
            for (int d = 0; d < H; ++d) {
              const float v = bf16_bits_to_f32(row[d]);
              batch.data.push_back(std::isfinite(v) ? v : 0.0f);
            }
          }
          batch.num_items++;
        }
      } else {
        for (int l : layers) {
          const bool use_fin = (use_final_readout && l == L - 1);
          const std::uint16_t* base =
              use_fin ? traj.final_mix_bf16.data()
                      : (traj.layer_mix_bf16.data() + static_cast<std::size_t>(l) * T * H);
          if (use_last) {
            const std::uint16_t* row = base + static_cast<std::size_t>(T - 1) * H;
            for (int d = 0; d < H; ++d) {
              const float v = bf16_bits_to_f32(row[d]);
              batch.data.push_back(std::isfinite(v) ? v : 0.0f);
            }
          } else {
            const float inv_t = 1.0f / static_cast<float>(T);
            for (int d = 0; d < H; ++d) {
              double acc = 0.0;
              for (int t = 0; t < T; ++t) {
                const float v = bf16_bits_to_f32(base[static_cast<std::size_t>(t) * H + d]);
                if (std::isfinite(v)) acc += static_cast<double>(v);
              }
              batch.data.push_back(static_cast<float>(acc) * inv_t);
            }
          }
        }
        batch.num_items++;
      }
      if (req.progress_cb && (((pi + 1) & 15) == 0 || pi + 1 == total_p)) {
        req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                        "Concepts " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
      }
    }
    return batch;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (req.wait_lock) {
      lk.lock();
    } else if (!lk.try_lock()) {
      throw std::runtime_error("Qwen4 backend is busy");
    }
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    if (static_cast<int>(req.residual.size()) != model_cfg_.hidden) {
      throw std::invalid_argument("decode_peak: residual length mismatch");
    }

    const auto& tok = chat_->tokenizer();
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
    const auto prefix_ids = tok.encode(prefix_txt, /*allow_special=*/false);
    const auto suffix_ids = tok.encode(suffix_txt, /*allow_special=*/false);
    const auto ph_toks = tok.encode("X", /*allow_special=*/false);
    const std::int32_t placeholder_id = ph_toks.empty() ? 1 : ph_toks[0];
    const auto nl_toks = tok.encode("\n", /*allow_special=*/false);
    const std::int32_t nl_id = nl_toks.empty() ? -1 : nl_toks[0];
    const auto open_think = tok.token_id("<think>").value_or(248068);
    const auto stop_ids = chat_->stop_ids();

    const int inject_block = (req.inject_layer >= 0) ? req.inject_layer : 1;
    const int max_toks = std::clamp(req.max_tokens, 2, 24);
    const auto dec = gen_->decode_patchscope(
        prefix_ids, placeholder_id, suffix_ids, req.residual, inject_block, max_toks,
        /*patch_scale=*/1.0f, /*patch_blend=*/1.0f, stop_ids, nl_id, open_think);

    SelfIEResult out;
    out.token_ids = dec.token_ids;
    out.verbalization = trim_verbalization(tok.decode(dec.token_ids));
    out.latency_ms = dec.prefill_ms + dec.decode_ms;
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      steering_specs_ = specs;
    }
    if (loaded_.load(std::memory_order_acquire) && gen_) {
      push_combined_steering_locked();
    }
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      sculpt_locks_ = locks;
    }
    if (loaded_.load(std::memory_order_acquire) && gen_) {
      push_combined_steering_locked();
    }
  }

  void set_control_brane(const ControlBraneSpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      control_brane_ = spec;
    }
    if (loaded_.load(std::memory_order_acquire) && gen_) {
      qwunner::model::ControlBraneConfig cfg;
      cfg.scale = spec.scale;
      cfg.layers.reserve(spec.layers.size());
      for (const auto& ls : spec.layers) {
        qwunner::model::ControlBraneLayer ql;
        ql.layer = ls.layer;
        ql.rank = ls.rank;
        ql.nonlinear = ls.nonlinear;
        ql.has_gate = ls.has_gate;
        ql.layer_scale = ls.layer_scale;
        ql.max_rms_ratio = ls.max_rms_ratio;
        ql.gate_b = ls.gate_b;
        ql.mu = ls.mu;
        ql.A = ls.A;
        ql.c = ls.c;
        ql.B_T = ls.B_T;
        ql.bias = ls.bias;
        ql.gate_w = ls.gate_w;
        cfg.layers.push_back(std::move(ql));
      }
      gen_->set_control_brane(cfg);
    }
  }

  bool supports_control_brane() const override { return true; }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    if (last_prompt_ids_.empty()) {
      throw std::runtime_error("branch_steer: no previous generation recorded yet");
    }

    std::vector<std::int32_t> full_ids = last_prompt_ids_;
    full_ids.insert(full_ids.end(), last_gen_ids_.begin(), last_gen_ids_.end());
    const int total_n = static_cast<int>(full_ids.size());
    const int keep_len = std::clamp(req.branch_pos > 0 ? req.branch_pos : total_n, 1, total_n);
    std::vector<std::int32_t> branch_prefix(full_ids.begin(), full_ids.begin() + keep_len);

    qwunner::model::BranchSteerOptions bopts;
    bopts.base_specs = build_combined_steering_locked();
    bopts.branch_specs = bopts.base_specs;
    for (const auto& pin : req.pins) {
      bopts.branch_specs.push_back(to_qw_lock(pin, model_cfg_.layers));
    }
    bopts.impulse_only = (req.mode == "impulse");
    bopts.suppress_prefill_taps = true;

    const auto stop_ids = chat_->stop_ids();
    bool think_at_branch = last_start_in_thinking_;
    const int p_len = static_cast<int>(last_prompt_ids_.size());
    if (keep_len > p_len) {
      for (int i = p_len; i < keep_len; ++i) {
        if (full_ids[static_cast<std::size_t>(i)] == last_sampling_.open_think_id) {
          think_at_branch = true;
        } else if (full_ids[static_cast<std::size_t>(i)] == last_sampling_.close_think_id) {
          think_at_branch = false;
        }
      }
    }

    qwunner::text::ChatOptions copt;
    copt.enable_thinking = think_at_branch;
    auto parser = chat_->parser(copt);

    BranchSteerResult res;
    res.branch_pos = keep_len;
    res.hidden_dim = model_cfg_.hidden;
    const auto tap_layers = compute_tap_layers(model_cfg_.layers);
    res.num_taps = static_cast<int>(tap_layers.size());

    auto smp = last_sampling_;
    smp.seed = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());

    auto on_tok = [&](std::span<const std::int32_t> toks) -> bool {
      for (std::int32_t tid : toks) {
        res.token_ids.push_back(tid);
        const auto d = parser.feed(tid);
        res.reasoning += d.reasoning_content;
        res.text += d.content;
        if (parser.finished()) return false;
      }
      return true;
    };

    const int max_new = std::clamp(req.max_tokens, 1, 4096);
    gen_->generate(branch_prefix, max_new, smp, stop_ids, on_tok, &bopts);
    const auto tail = parser.finish();
    res.reasoning += tail.reasoning_content;
    res.text += tail.content;

    // Update last run so recursive branching works seamlessly
    std::vector<std::int32_t> merged_gen;
    if (keep_len > p_len) {
      merged_gen.assign(full_ids.begin() + p_len, full_ids.begin() + keep_len);
    }
    merged_gen.insert(merged_gen.end(), res.token_ids.begin(), res.token_ids.end());
    last_gen_ids_ = std::move(merged_gen);

    return res;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      lexotomy_ = spec;
    }
    if (loaded_.load(std::memory_order_acquire) && gen_) {
      push_lexotomy_locked();
    }
  }

  void set_tap_streamer(TapStreamer* streamer) override {
    std::lock_guard<std::mutex> lk(mu_);
    tap_streamer_ = streamer;
    if (loaded_.load(std::memory_order_acquire) && gen_) {
      push_tap_sink_locked();
    }
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::int32_t> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty()) ids.push_back(model_cfg_.bos_token_id);

    const int L = model_cfg_.layers;
    const int H = model_cfg_.hidden;
    const int V = model_cfg_.vocab;

    const auto traj = gen_->extract_trajectory(ids);
    const int T = std::max(1, traj.tokens);
    const int max_pos = std::clamp(req.max_positions, 1, T);
    const int pos_start = T - max_pos;

    std::vector<int> layers = req.layers;
    if (layers.empty()) {
      const int stride = (L > 20) ? 2 : 1;
      for (int l = 0; l < L; l += stride) layers.push_back(l);
      if (layers.empty() || layers.back() != L - 1) layers.push_back(L - 1);
    } else {
      for (int& l : layers) l = std::clamp(l, 0, L - 1);
      std::sort(layers.begin(), layers.end());
      layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    }

    LogitLensResult res;
    res.layers = layers;
    res.layer_labels = compute_tap_labels(layers, L);
    res.prompt_token_ids.assign(ids.begin() + pos_start, ids.begin() + T);
    res.prompt_token_texts.reserve(res.prompt_token_ids.size());
    for (int32_t tid : res.prompt_token_ids) {
      res.prompt_token_texts.push_back(chat_->tokenizer().token_bytes(tid));
    }

    // 1. Compute final_probs for each trailing position from traj.final_mix_bf16
    std::vector<float> final_vecs(static_cast<std::size_t>(max_pos) * H);
    for (int pi = 0; pi < max_pos; ++pi) {
      const int t = pos_start + pi;
      const std::uint16_t* row = traj.final_mix_bf16.data() + static_cast<std::size_t>(t) * H;
      for (int d = 0; d < H; ++d) {
        final_vecs[static_cast<std::size_t>(pi) * H + d] = bf16_bits_to_f32(row[d]);
      }
    }
    const auto final_logits = gen_->project_lm_head_f32(final_vecs, max_pos);
    std::vector<std::vector<float>> final_probs(static_cast<std::size_t>(max_pos));
    for (int pi = 0; pi < max_pos; ++pi) {
      final_probs[static_cast<std::size_t>(pi)] = softmax_f32(
          std::span<const float>(final_logits.data() + static_cast<std::size_t>(pi) * V, V));
    }

    auto decode_tok = [this](int32_t tid) { return chat_->tokenizer().token_bytes(tid); };

    // 2. For each requested layer, project all trailing positions in one batched GPU lm_head call
    res.cells.reserve(static_cast<std::size_t>(max_pos) * layers.size());
    std::vector<float> layer_vecs(static_cast<std::size_t>(max_pos) * H);
    for (int l : layers) {
      for (int pi = 0; pi < max_pos; ++pi) {
        const int t = pos_start + pi;
        const std::uint16_t* row =
            (l == L - 1)
                ? (traj.final_mix_bf16.data() + static_cast<std::size_t>(t) * H)
                : (traj.layer_mix_bf16.data() +
                   (static_cast<std::size_t>(l) * T + static_cast<std::size_t>(t)) * H);
        for (int d = 0; d < H; ++d) {
          layer_vecs[static_cast<std::size_t>(pi) * H + d] = bf16_bits_to_f32(row[d]);
        }
      }
      const auto logits_batch = gen_->project_lm_head_f32(layer_vecs, max_pos);
      for (int pi = 0; pi < max_pos; ++pi) {
        res.cells.push_back(analyze_logit_lens_cell(
            l, pos_start + pi,
            std::span<const float>(logits_batch.data() + static_cast<std::size_t>(pi) * V, V),
            final_probs[static_cast<std::size_t>(pi)], req.top_k, req.track_tokens, decode_tok));
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::int32_t> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty()) ids.push_back(model_cfg_.bos_token_id);

    const int L = model_cfg_.layers;
    const int H = model_cfg_.hidden;
    const int V = model_cfg_.vocab;
    const int T = std::min<int>(static_cast<int>(ids.size()),
                                profile_.prefill_chunk > 0 ? profile_.prefill_chunk : 1024);
    ids.resize(static_cast<std::size_t>(T));

    const int src_l = std::clamp(req.src_layer, 0, L - 1);
    const int dst_l = (req.dst_layer < 0) ? (L - 1) : std::clamp(req.dst_layer, src_l, L - 1);
    const int tok_pos = (req.token_pos < 0) ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);

    auto vocab_decode = [&](const std::vector<float>& vec, int k) -> std::vector<LogitLensTokenProb> {
      const auto logits = gen_->project_lm_head_f32(vec, 1);
      if (static_cast<int>(logits.size()) < V) return {};
      const auto probs = softmax_f32(std::span<const float>(logits.data(), V));
      const int kk = std::clamp(k, 1, std::min(64, V));
      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return logits[a] > logits[b]; });
      std::vector<LogitLensTokenProb> out;
      out.reserve(static_cast<std::size_t>(kk));
      for (int i = 0; i < kk; ++i) {
        const int tid = idx[static_cast<std::size_t>(i)];
        out.push_back(LogitLensTokenProb{
            tid, chat_->tokenizer().token_bytes(tid), probs[tid], logits[tid]});
      }
      return out;
    };

    // Measure live residual L2 norm at (src_l, tok_pos) for BF16-safe finite-difference step eps
    auto measure_eps = [&]() -> float {
      const auto base = gen_->eval_perturbed(ids, src_l, src_l, tok_pos, {}, 0.0f, false, false);
      double ss = 0.0;
      for (float v : base.dst_residuals) ss += static_cast<double>(v) * v;
      const float norm_h = static_cast<float>(std::sqrt(ss + 1e-8));
      return std::max(1e-3f, std::max(0.05f, req.eps_scale) * std::max(norm_h, 1e-2f));
    };

    if (req.mode == JacobianMode::LayerSpectrum) {
      const float eps = measure_eps();
      auto jvp_fn = [&](const std::vector<float>& v) -> std::vector<float> {
        const auto pos = gen_->eval_perturbed(ids, src_l, dst_l, tok_pos, v, +eps, false, false);
        const auto neg = gen_->eval_perturbed(ids, src_l, dst_l, tok_pos, v, -eps, false, false);
        std::vector<float> y(static_cast<std::size_t>(H), 0.0f);
        const float inv = 0.5f / eps;
        for (int i = 0; i < H; ++i) {
          y[static_cast<std::size_t>(i)] =
              (pos.dst_residuals[static_cast<std::size_t>(i)] -
               neg.dst_residuals[static_cast<std::size_t>(i)]) *
              inv;
        }
        return y;
      };
      return solve_jacobian_spectrum_jvp(primary_dev_, H, src_l, dst_l, tok_pos, req.rank,
                                         req.top_k, jvp_fn, vocab_decode);
    }

    if (req.mode == JacobianMode::TokenCausal) {
      JacobianLensResult res;
      res.mode = JacobianMode::TokenCausal;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tok_pos;

      const int win = std::min(T, 24);
      const int t_off = T - win;
      res.causal_dim = win;
      res.token_texts.reserve(static_cast<std::size_t>(win));
      for (int i = 0; i < win; ++i) {
        res.token_texts.push_back(chat_->tokenizer().token_bytes(ids[static_cast<std::size_t>(t_off + i)]));
      }
      res.causal_matrix.assign(static_cast<std::size_t>(win) * win, 0.0f);

      const float eps = measure_eps();
      // Deterministic isotropic unit direction for causal sensitivity probing
      std::vector<float> dir(static_cast<std::size_t>(H));
      const float inv_sq = 1.0f / std::sqrt(static_cast<float>(H));
      for (int d = 0; d < H; ++d) {
        dir[static_cast<std::size_t>(d)] = (((d * 2654435761u) >> 31) ? 1.0f : -1.0f) * inv_sq;
      }

      const float inv_2e = 0.5f / eps;
      for (int i = 0; i < win; ++i) {
        const int t1 = t_off + i;
        const auto pos = gen_->eval_perturbed(ids, src_l, dst_l, t1, dir, +eps, true, false);
        const auto neg = gen_->eval_perturbed(ids, src_l, dst_l, t1, dir, -eps, true, false);
        for (int j = i; j < win; ++j) {
          const int t2 = t_off + j;
          double n2 = 0.0;
          const std::size_t row_off = static_cast<std::size_t>(t2) * H;
          for (int d = 0; d < H; ++d) {
            const double diff =
                static_cast<double>(pos.dst_residuals[row_off + d] - neg.dst_residuals[row_off + d]) *
                inv_2e;
            n2 += diff * diff;
          }
          res.causal_matrix[static_cast<std::size_t>(j) * win + i] =
              static_cast<float>(std::sqrt(n2));
        }
      }
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    if (req.mode == JacobianMode::ConceptLogit) {
      JacobianLensResult res;
      res.mode = JacobianMode::ConceptLogit;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tok_pos;

      const float eps = measure_eps();
      const float inv_2e = 0.5f / eps;
      const int kk = std::clamp(req.top_k, 1, std::min(32, V));

      for (const auto& sp : req.probe_directions) {
        if (static_cast<int>(sp.direction.size()) != H) continue;
        const auto pos =
            gen_->eval_perturbed(ids, src_l, dst_l, tok_pos, sp.direction, +eps, false, true);
        const auto neg =
            gen_->eval_perturbed(ids, src_l, dst_l, tok_pos, sp.direction, -eps, false, true);
        std::vector<float> dl(static_cast<std::size_t>(V));
        double n2 = 0.0;
        for (int v = 0; v < V; ++v) {
          const float g = (pos.logits[v] - neg.logits[v]) * inv_2e;
          dl[static_cast<std::size_t>(v)] = g;
          n2 += static_cast<double>(g) * g;
        }

        JacobianLensResult::ConceptSensitivity cs;
        cs.label = sp.label.empty() ? sp.slug : sp.label;
        cs.logit_l2_norm = static_cast<float>(std::sqrt(n2));

        std::vector<int> idx(static_cast<std::size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dl[a] > dl[b]; });
        for (int i = 0; i < kk; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_promoted.push_back(
              LogitLensTokenProb{tid, chat_->tokenizer().token_bytes(tid), 0.0f, dl[tid]});
        }
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dl[a] < dl[b]; });
        for (int i = 0; i < kk; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_suppressed.push_back(
              LogitLensTokenProb{tid, chat_->tokenizer().token_bytes(tid), 0.0f, dl[tid]});
        }
        res.concept_sensitivities.push_back(std::move(cs));
      }
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    // JacobianMode::RSLensCompare (uses autobrane::RSLensPack when configured)
    JacobianLensResult res;
    res.mode = JacobianMode::RSLensCompare;
    res.src_layer = src_l;
    res.dst_layer = dst_l;
    res.token_pos = tok_pos;
    res.depth_band = RSLensPack::depth_band(src_l, L);
    res.has_rs_pack = rs_lens_pack_.loaded();

    const auto base = gen_->eval_perturbed(ids, src_l, src_l, tok_pos, {}, 0.0f, false, false);
    const auto& x = base.dst_residuals;
    std::vector<float> r_vec(static_cast<std::size_t>(H));
    std::vector<float> s_vec(static_cast<std::size_t>(H));
    if (rs_lens_pack_.loaded()) {
      rs_lens_pack_.apply_r(src_l, x, r_vec, req.hub_strip, rs_lens_pack_.final_rms());
      rs_lens_pack_.apply_s(src_l, x, s_vec, req.hub_strip, /*apply_metric=*/false);
    } else {
      r_vec = x;
      s_vec = x;
    }

    const auto r_logits = gen_->project_lm_head_f32(r_vec, 1);
    if (static_cast<int>(r_logits.size()) >= V) {
      res.vocab_skew = RSLensPack::vocab_skew(std::span<const float>(r_logits.data(), V));
      const auto r_probs = softmax_f32(std::span<const float>(r_logits.data(), V));
      const int kk = std::clamp(req.top_k, 1, std::min(32, V));
      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return r_logits[a] > r_logits[b]; });
      for (int i = 0; i < kk; ++i) {
        const int tid = idx[static_cast<std::size_t>(i)];
        res.r_lens_top.push_back(LogitLensTokenProb{
            tid, chat_->tokenizer().token_bytes(tid), r_probs[tid], r_logits[tid]});
      }
    }

    const auto s_top = gen_->project_embed_topk_f32(s_vec, req.top_k);
    for (const auto& tp : s_top) {
      res.s_lens_top.push_back(LogitLensTokenProb{
          tp.token_id, chat_->tokenizer().token_bytes(tp.token_id), tp.prob, tp.logit});
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  const RSLensPack* rs_lens_pack() const override {
    return rs_lens_pack_.loaded() ? &rs_lens_pack_ : nullptr;
  }

  std::string decode_token_text(int32_t token_id) const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    if (!chat_) return {};
    return chat_->tokenizer().token_bytes(token_id);
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    if (count <= 0 || vecs_f32.empty()) return {};
    return gen_->project_lm_head_f32(vecs_f32, count);
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const int L = model_cfg_.layers;
    const int H = model_cfg_.hidden;
    const int V = model_cfg_.vocab;
    std::vector<std::int32_t> ids(req.token_ids.begin(), req.token_ids.end());
    std::vector<std::int32_t> cap_l(req.capture_layers.begin(), req.capture_layers.end());
    for (auto& l : cap_l) l = std::clamp(l, 0, L - 1);

    const auto r = gen_->eval_patched_trajectory(
        ids, req.patch_layer, req.patch_layer_end, req.patch_pos, req.delta_vec, req.scale,
        req.directional_ablate, cap_l, req.return_logits, req.logits_pos);

    out.supported = true;
    out.used_multi_layer_stream =
        (req.patch_layer >= 0 && req.patch_layer_end > req.patch_layer);
    out.hidden_dim = H;
    out.vocab_size = V;
    int t_eff = static_cast<int>(ids.size());
    if (!cap_l.empty() && H > 0) {
      t_eff = static_cast<int>(r.dst_residuals.size() /
                               (cap_l.size() * static_cast<std::size_t>(H)));
    }
    out.num_tokens = t_eff;
    out.captured_layers.assign(cap_l.begin(), cap_l.end());
    out.captured_residuals = std::move(r.dst_residuals);
    out.logits = std::move(r.logits);
    return out;
  }

  // ── Optional LoopExtension ────────────────────────────────────────────────────────────────────
  LoopExtension* loop_ext() override { return this; }

  int loop_passes() const override { return loop_passes_; }

  std::vector<int> supported_loop_passes() const override { return {1, 2, 3, 4}; }

  void set_loop_passes(int passes) override {
    const int clamped = std::clamp(passes, 1, 4);
    const bool was_loaded = loaded_.load(std::memory_order_acquire);
    if (clamped == loop_passes_) return;
    loop_passes_ = clamped;
    profile_.loop_passes = clamped;
    if (was_loaded) {
      const ProfileConfig pcopy = profile_;
      const HardwareInventory hwcopy = last_hw_;
      unload();
      load(pcopy, hwcopy, nullptr);
    }
  }

 private:
  struct ActiveReqGuard {
    std::atomic<int>& counter;
    explicit ActiveReqGuard(std::atomic<int>& c) : counter(c) {
      counter.fetch_add(1, std::memory_order_relaxed);
    }
    ~ActiveReqGuard() { counter.fetch_sub(1, std::memory_order_relaxed); }
  };

  void try_probe_metadata(const std::filesystem::path& model_dir) {
    if (model_dir.empty() || !std::filesystem::exists(model_dir / "config.json")) return;
    try {
      auto mc = qwunner::model::ModelConfig::load_dir(model_dir);
      std::lock_guard<std::mutex> lk(meta_mu_);
      model_cfg_ = std::move(mc);
      model_cfg_valid_ = true;
    } catch (...) {
    }
  }

  void ensure_loaded_locked() const {
    if (!loaded_.load(std::memory_order_acquire) || !gen_ || !chat_) {
      throw std::runtime_error("Qwen4 backend is not loaded");
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
  }

  std::vector<std::int32_t> tokenize_prompt_locked(const Prompt& prompt) const {
    if (!prompt.token_ids.empty()) return prompt.token_ids;
    if (!prompt.messages_json.empty()) {
      const auto msgs = json::parse(prompt.messages_json);
      const auto tools = prompt.tools_json.empty() ? json() : json::parse(prompt.tools_json);
      qwunner::text::ChatOptions copt;
      copt.enable_thinking = prompt.enable_thinking.value_or(profile_.auto_think);
      if (prompt.reasoning_effort) copt.reasoning_effort = *prompt.reasoning_effort;
      return chat_->render(msgs, tools, copt);
    }
    return chat_->tokenizer().encode(prompt.raw_text, /*allow_special=*/true);
  }

  qwunner::model::Sampling build_sampling(const SamplingParams& s) const {
    qwunner::model::Sampling out;
    out.temperature = s.temperature;
    out.thinking_temperature = s.thinking_temperature;
    out.top_p = s.top_p;
    out.top_k = s.top_k;
    out.seed = s.seed;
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
    if (chat_) {
      out.open_think_id = chat_->tokenizer().token_id("<think>").value_or(248068);
      out.close_think_id = chat_->tokenizer().token_id("</think>").value_or(248069);
    }
    return out;
  }

  std::vector<qwunner::model::SteeringSpec> build_combined_steering_locked() const {
    std::vector<qwunner::model::SteeringSpec> merged;
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    const int L = model_cfg_valid_ ? model_cfg_.layers : 40;
    merged.reserve(steering_specs_.size() + sculpt_locks_.size());
    for (const auto& sp : steering_specs_) merged.push_back(to_qw_steer(sp, L));
    for (const auto& lk : sculpt_locks_) merged.push_back(to_qw_lock(lk, L));
    return merged;
  }

  void push_combined_steering_locked() {
    if (!gen_) return;
    const auto merged = build_combined_steering_locked();
    gen_->set_steering(merged);
  }

  void push_lexotomy_locked() {
    if (!gen_) return;
    std::vector<qwunner::model::LexotomyRule> rules;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      const std::size_t n = std::min(lexotomy_.token_ids.size(), lexotomy_.biases.size());
      rules.reserve(n);
      for (std::size_t i = 0; i < n; ++i) {
        rules.push_back(qwunner::model::LexotomyRule{lexotomy_.token_ids[i], lexotomy_.biases[i]});
      }
    }
    gen_->set_lexotomy(rules);
  }

  void push_tap_sink_locked() {
    if (!gen_) return;
    if (!tap_streamer_) {
      gen_->set_external_tap_sink(nullptr);
      return;
    }
    TapStreamer* ts = tap_streamer_;
    qwunner::model::ExternalTapSink sink;
    sink.emit_device_bf16 = [ts](const void* taps_dev, void* stream, std::uint16_t phase,
                                 std::int32_t token_id, std::int32_t pos,
                                 std::uint16_t spec_accepted, std::uint16_t spec_width,
                                 std::uint32_t meta_packed) {
      ts->emit_device_bf16(taps_dev, static_cast<cudaStream_t>(stream),
                           static_cast<TapPhase>(phase), token_id, pos, spec_accepted, spec_width,
                           meta_packed);
    };
    sink.emit_xeno_device_bf16 = [ts](const void* xeno_dev, std::int32_t num_layers, void* stream,
                                      std::uint16_t phase, std::int32_t token_id, std::int32_t pos,
                                      std::uint16_t spec_accepted, std::uint16_t spec_width,
                                      std::uint32_t meta_packed) {
      ts->emit_xeno_device_bf16(xeno_dev, num_layers, static_cast<cudaStream_t>(stream),
                                static_cast<TapPhase>(phase), token_id, pos, spec_accepted,
                                spec_width, meta_packed);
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
    sink.set_suppressed = [ts](bool sup) { ts->set_suppressed(sup); };
    sink.is_suppressed = [ts]() { return ts->suppressed(); };
    gen_->set_external_tap_sink(&sink);
  }

  static LoraStatus from_qw_lora(const qwunner::model::LoraStateInfo& src) {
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
    if (loaded_.load(std::memory_order_acquire) && gen_) {
      return from_qw_lora(gen_->get_lora());
    }
    LoraStatus out;
    out.supported = true;
    out.loaded = false;
    out.active = false;
    out.path = profile_.lora_path.string();
    out.name = profile_.lora_path.empty() ? std::string{} : profile_.lora_path.filename().string();
    out.mode = profile_.lora_mode.empty() ? "runtime" : profile_.lora_mode;
    out.dtype = profile_.lora_dtype.empty() ? "auto" : profile_.lora_dtype;
    out.scale = profile_.lora_scale;
    out.live_scale_supported = (out.mode != "merge");
    return out;
  }

 public:
  // ── LoraExtension ───────────────────────────────────────────────────────────────────────────

  LoraExtension* lora_ext() override { return this; }

  LoraStatus lora_status() const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    return lora_status_locked();
  }

  LoraStatus set_lora(const LoraLoadSpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_.load(std::memory_order_acquire) || !gen_) {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      profile_.lora_path = spec.path;
      profile_.lora_scale = spec.scale;
      profile_.lora_mode = lora_mode_to_string(spec.mode);
      profile_.lora_dtype = lora_dtype_to_string(spec.dtype);
      return lora_status_locked();
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    qwunner::model::LoraLoadRequest req;
    req.path = spec.path;
    req.scale = spec.scale;
    req.mode = lora_mode_to_string(spec.mode);
    req.dtype = lora_dtype_to_string(spec.dtype);
    const auto st = from_qw_lora(gen_->set_lora(req));
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      profile_.lora_path = spec.path;
      profile_.lora_scale = spec.scale;
      profile_.lora_mode = req.mode;
      profile_.lora_dtype = req.dtype;
    }
    return st;
  }

  LoraStatus set_lora_scale(float scale) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_.load(std::memory_order_acquire) || !gen_) {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      profile_.lora_scale = scale;
      return lora_status_locked();
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    const auto st = from_qw_lora(gen_->set_lora_scale(scale));
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      profile_.lora_scale = scale;
    }
    return st;
  }

  LoraStatus clear_lora() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_.load(std::memory_order_acquire) || !gen_) {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      profile_.lora_path.clear();
      return lora_status_locked();
    }
    if (primary_dev_ >= 0) cudaSetDevice(primary_dev_);
    const auto st = from_qw_lora(gen_->clear_lora());
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      profile_.lora_path.clear();
    }
    return st;
  }

 private:

  mutable std::mutex mu_;
  mutable std::shared_mutex life_mu_;
  mutable std::mutex meta_mu_;
  mutable std::mutex ctrl_mu_;

  ProfileConfig profile_;
  HardwareInventory last_hw_;
  int primary_dev_ = -1;
  int loop_passes_ = 1;
  qwunner::model::ModelConfig model_cfg_;
  bool model_cfg_valid_ = false;

  std::unique_ptr<qwunner::text::ChatFormat> chat_;
  std::unique_ptr<qwunner::model::Generator> gen_;
  RSLensPack rs_lens_pack_;
  TapStreamer* tap_streamer_ = nullptr;

  std::atomic<bool> loaded_{false};
  std::atomic<int> active_reqs_{0};
  std::atomic<double> last_prefill_tps_{0.0};
  std::atomic<double> last_decode_tps_{0.0};
  std::atomic<double> last_spec_accept_{0.0};
  std::string state_str_ = "unloaded";
  std::string last_error_;

  std::vector<SteeringSpec> steering_specs_;
  std::vector<SculptLockSpec> sculpt_locks_;
  ControlBraneSpec control_brane_;
  LexotomySpec lexotomy_;

  std::vector<std::int32_t> last_prompt_ids_;
  std::vector<std::int32_t> last_gen_ids_;
  bool last_start_in_thinking_ = false;
  qwunner::model::Sampling last_sampling_;
};

}  // namespace

std::unique_ptr<ModelBackend> create_qwen4_backend(const ProfileConfig& cfg) {
  return std::make_unique<Qwen4Backend>(cfg);
}

}  // namespace autobrane
