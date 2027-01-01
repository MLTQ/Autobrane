#include "deepseek_backend.h"

#include "autobrane/decision_api.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"
#include "whalord/runtime_facade.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace autobrane {
namespace {

float bf16_bits_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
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

double logsumexp_vec(const std::vector<float>& vals) {
  if (vals.empty()) return -1e30;
  float mx = vals[0];
  for (float v : vals) mx = std::max(mx, v);
  double s = 0.0;
  for (float v : vals) s += std::exp(static_cast<double>(v - mx));
  return static_cast<double>(mx) + std::log(std::max(s, 1e-30));
}

std::vector<std::string> make_tap_labels(const std::vector<int>& layers, int n_layers) {
  std::vector<std::string> out;
  out.reserve(layers.size());
  for (int l : layers) {
    if (l == n_layers - 1) out.push_back("Final");
    else out.push_back("L" + std::to_string(l));
  }
  return out;
}

whalord::SteeringSpec to_wh_steer(const SteeringSpec& sp, int n_layers) {
  whalord::SteeringSpec out;
  out.slug = sp.slug;
  out.label = sp.label.empty() ? sp.slug : sp.label;
  out.strength = sp.strength;
  out.layer_start = std::max(0, sp.layer_start);
  out.layer_end = (sp.layer_end < 0) ? (n_layers - 1) : std::min(sp.layer_end, n_layers - 1);
  out.stream_mask = sp.stream_mask & 0xFu;
  if (out.stream_mask == 0u) out.stream_mask = 0xFu;
  out.rms_distributed = sp.rms_distributed;
  out.rms_matched = sp.rms_distributed;
  out.directional_ablate = sp.directional_ablate;
  if (sp.directional_ablate) {
    out.ablate_beta = std::clamp(std::abs(sp.strength), 0.0f, 1.5f);
  }
  out.vector = sp.direction;
  return out;
}

whalord::SteeringSpec to_wh_lock(const SculptLockSpec& sp, int n_layers) {
  whalord::SteeringSpec out;
  out.slug = sp.id.empty() ? "sculpt_lock" : sp.id;
  out.label = sp.label.empty() ? out.slug : sp.label;
  out.layer_start = std::max(0, sp.layer_start);
  out.layer_end = (sp.layer_end < 0) ? (n_layers - 1) : std::min(sp.layer_end, n_layers - 1);
  out.stream_mask = 0xFu;
  out.rms_distributed = true;
  out.rms_matched = true;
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

std::vector<std::string> paths_to_strings(const std::vector<std::filesystem::path>& ps) {
  std::vector<std::string> out;
  out.reserve(ps.size());
  for (const auto& p : ps) {
    if (!p.empty()) out.push_back(p.string());
  }
  return out;
}

std::string resolve_dspark_path(const ProfileConfig& cfg) {
  if (!cfg.draft_dir.empty()) {
    if (std::filesystem::is_regular_file(cfg.draft_dir)) return cfg.draft_dir.string();
    const auto cand = cfg.draft_dir / "dspark_rtr2.safetensors";
    if (std::filesystem::exists(cand)) return cand.string();
  }
  if (!cfg.model_dir.empty()) {
    const auto cand = cfg.model_dir / "dspark" / "dspark_rtr2.safetensors";
    if (std::filesystem::exists(cand)) return cand.string();
  }
  return {};
}

class DeepSeekV4Backend final : public ModelBackend {
 public:
  explicit DeepSeekV4Backend(const ProfileConfig& cfg) : profile_(cfg) {}

  ~DeepSeekV4Backend() override {
    try {
      unload();
    } catch (...) {
    }
  }

  ModelInfo info() const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    ModelInfo mi;
    mi.id = profile_.id.empty() ? "deepseek" : profile_.id;
    mi.family = "deepseek_v4";
    mi.display_name = profile_.display_name.empty() ? "DeepSeek-V4.1" : profile_.display_name;
    mi.model_id = profile_.model_id.empty() ? "deepseek-v4.1-flash" : profile_.model_id;
    mi.theme_hex = "#2563EB";
    const auto dc = loaded_.load(std::memory_order_acquire) ? facade_.config() : whalord::DeepSeekV41Config{};
    mi.num_layers = dc.n_layers;
    mi.hidden_dim = dc.dim;
    mi.vocab_size = dc.vocab_size;
    mi.max_ctx = profile_.max_ctx > 0 ? profile_.max_ctx : 1048576;
    mi.default_tap_layers = loaded_.load(std::memory_order_acquire)
                                ? facade_.live_tap_layers()
                                : std::vector<int>{4, 9, 14, 19, 24, 29, 34, 39};
    mi.tap_labels = make_tap_labels(mi.default_tap_layers, mi.num_layers);
    mi.caps = kCapText | kCapThinking | kCapSpeculative | kCapSidecarKV | kCapTieredMoE |
              kCapSteering | kCapAblation | kCapSelfIE | kCapLexotomy | kCapLogitLens |
              kCapJacobianLens | kCapRSLensPack;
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

    const std::string hot_overlay =
        (!cfg.expert_pack_path.empty() && std::filesystem::exists(cfg.expert_pack_path))
            ? cfg.expert_pack_path.string()
            : std::string();
    const std::size_t pinned =
        cfg.max_pinned_experts > 0 ? static_cast<std::size_t>(cfg.max_pinned_experts) : 512ULL;
    const bool use_sc_kv = cfg.enable_sidecar_kv && hw.has_sidecar_gpu();
    const bool use_sc_l1b = cfg.enable_sidecar_l1b && hw.has_sidecar_gpu();
    const auto fb = whalord::plan_deepseek_budget(
        cfg.model_dir.string(), paths_to_strings(cfg.nvme_stripe_dirs), hot_overlay, pinned,
        rep.primary_vram_available_bytes, rep.sidecar_vram_available_bytes,
        rep.host_ram_available_bytes,
        static_cast<std::size_t>(cfg.max_ctx > 0 ? cfg.max_ctx : 1048576),
        use_sc_kv, use_sc_l1b, cfg.enable_spec);

    rep.primary_vram_required_bytes = fb.primary_vram_required_bytes;
    rep.sidecar_vram_required_bytes = fb.sidecar_vram_required_bytes;
    rep.host_ram_required_bytes = fb.host_ram_required_bytes;
    rep.summary = fb.summary;
    rep.warnings = fb.warnings;
    rep.fits = pri != nullptr &&
               (!fb.manifest_loaded ||
                rep.primary_vram_required_bytes <= rep.primary_vram_available_bytes);
    return rep;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw,
            ProgressCb progress = nullptr) override {
    std::lock_guard<std::mutex> lk(mu_);
    std::unique_lock<std::shared_mutex> llk(life_mu_);
    if (loaded_.load(std::memory_order_acquire)) return;
    if (!hw.has_primary_gpu()) {
      throw std::runtime_error("DeepSeek-V4.1 backend requires a CUDA-capable primary GPU");
    }
    if (cfg.model_dir.empty() || !std::filesystem::exists(cfg.model_dir)) {
      throw std::runtime_error("DeepSeek-V4.1 model_dir does not exist: " + cfg.model_dir.string());
    }

    state_str_ = "loading";
    last_error_.clear();
    profile_ = cfg;

    try {
      if (progress) progress(0.08, "Preparing DeepSeek-V4.1 manifest, stripes, and VRAM budget");

      whalord::FacadeLoadParams lp;
      lp.model_dir = cfg.model_dir.string();
      lp.nvme_stripe_dirs = paths_to_strings(cfg.nvme_stripe_dirs);
      if (!cfg.expert_pack_path.empty() && std::filesystem::exists(cfg.expert_pack_path)) {
        lp.hot_overlay_path = cfg.expert_pack_path.string();
      }
      lp.max_pinned_experts =
          cfg.max_pinned_experts > 0 ? static_cast<std::size_t>(cfg.max_pinned_experts) : 512ULL;
      lp.device_id = hw.primary_device;

      const bool has_sc = hw.has_sidecar_gpu();
      lp.kv_sidecar = cfg.enable_sidecar_kv && has_sc;
      lp.enable_sidecar_l1 = cfg.enable_sidecar_l1b && has_sc;
      lp.sidecar_device_id = (lp.kv_sidecar || lp.enable_sidecar_l1) ? hw.sidecar_device : -1;
      lp.max_ctx = static_cast<std::size_t>(cfg.max_ctx > 0 ? cfg.max_ctx : 1048576);

      auto get_extra = [&](const char* k) -> std::optional<std::string> {
        auto it = cfg.extra.find(k);
        if (it != cfg.extra.end() && !it->second.empty()) return it->second;
        return std::nullopt;
      };

      // Optional DSpark speculative drafter (resolve sidecar placement BEFORE sizing L1 VRAM!)
      const std::string dspark_file = resolve_dspark_path(cfg);
      if (cfg.enable_spec && !dspark_file.empty()) {
        lp.enable_dspark = true;
        lp.dspark_path = dspark_file;
        lp.dspark_device_id = lp.device_id;
        if (auto v = get_extra("dspark_sidecar"); v && (*v == "1" || *v == "true") && has_sc) {
          lp.dspark_device_id = hw.sidecar_device;
        }
      }

      // Let DeepSeek fill VRAM and RAM to the brim: `runtime.cu` enforces exact post-load
      // `cudaMemGetInfo()` and `/proc/meminfo` safety clamps after spine + DSpark are allocated.
      const std::size_t pri_free = hw.primary() ? hw.primary()->free_vram_bytes : hw.usable_primary_vram();
      constexpr std::size_t kSpineAndWsReserve = 4700ULL << 20;  // ~4.5 GiB compact spine + activations
      const std::size_t dspark_pri_reserve =
          (lp.enable_dspark && lp.dspark_device_id == lp.device_id) ? (4250ULL << 20) : 0ULL;
      const std::size_t pri_overhead = kSpineAndWsReserve + dspark_pri_reserve + (512ULL << 20);
      const std::size_t max_safe_l1 =
          pri_free > pri_overhead ? (pri_free - pri_overhead) : (1ULL << 30);
      if (cfg.l1_vram_gb > 0.0) {
        const auto req_l1 = static_cast<std::size_t>(cfg.l1_vram_gb * double(1ULL << 30));
        lp.l1_vram_bytes = std::min(req_l1, max_safe_l1);
      } else {
        lp.l1_vram_bytes = max_safe_l1;
      }

      const std::size_t ram_avail = hw.host_ram_avail_bytes > 0 ? hw.host_ram_avail_bytes : hw.usable_host_ram();
      constexpr std::size_t kMinOsHeadroom = 4ULL << 30;
      const std::size_t max_safe_l2 =
          ram_avail > kMinOsHeadroom ? (ram_avail - kMinOsHeadroom) : (4ULL << 30);
      if (cfg.l2_ram_gb > 0.0) {
        const auto req_l2 = static_cast<std::size_t>(cfg.l2_ram_gb * double(1ULL << 30));
        lp.l2_ram_bytes = std::min(req_l2, max_safe_l2);
      } else {
        lp.l2_ram_bytes = max_safe_l2;
      }

      // Ensure pinned hot-MXFP4 experts (~16.5 MiB each) leave >= 40% of L1 VRAM for dynamic LRU + staging!
      {
        constexpr std::size_t kApproxHotExpertBytes = 17ULL << 20;
        const std::size_t max_pin_budget = (lp.l1_vram_bytes * 60ULL) / 100ULL;
        const std::size_t safe_pinned = max_pin_budget / kApproxHotExpertBytes;
        if (lp.max_pinned_experts > safe_pinned) {
          lp.max_pinned_experts = safe_pinned;
        }
      }

      if (!cfg.rs_lens_path.empty() && std::filesystem::exists(cfg.rs_lens_path)) {
        lp.rs_lens_path = cfg.rs_lens_path.string();
      }

      if (auto v = get_extra("kv_cache_dir")) lp.kv_cache_dir = *v;
      if (auto v = get_extra("sticky_router_bias")) lp.sticky_router_bias = std::stof(*v);
      if (auto v = get_extra("l3_miss_gate")) lp.l3_miss_gate = std::stof(*v);
      if (auto v = get_extra("max_l3_per_layer")) lp.max_l3_per_layer = std::stoi(*v);
      if (auto v = get_extra("enable_engram")) lp.enable_engram = (*v != "0" && *v != "false");

      const auto* pri_info = hw.primary();
      const auto* sc_info = hw.sidecar();
      spdlog::info(
          "[deepseek_v4] Loading {} on primary GPU {} ({}) [L1={:.2f} GiB, L2={:.2f} GiB, stripes={}, dspark={}{}]",
          cfg.model_dir.string(), hw.primary_device, pri_info ? pri_info->name : "CUDA",
          double(lp.l1_vram_bytes) / double(1ULL << 30),
          double(lp.l2_ram_bytes) / double(1ULL << 30), lp.nvme_stripe_dirs.size(),
          lp.enable_dspark ? "on" : "off",
          (lp.kv_sidecar || lp.enable_sidecar_l1)
              ? (", sidecar GPU " + std::to_string(hw.sidecar_device) + " (" +
                 (sc_info ? sc_info->name : "CUDA") + ")")
              : "");

      if (progress) progress(0.25, "Loading DeepSeek-V4.1 spine, 3-tier cache, and Engram");
      facade_.load(lp);

      const auto dc = facade_.config();
      if (!cfg.rs_lens_path.empty() && std::filesystem::exists(cfg.rs_lens_path)) {
        try {
          rs_lens_pack_.load(cfg.rs_lens_path, dc.n_layers, dc.dim);
        } catch (const std::exception& ex) {
          spdlog::warn("[deepseek_v4] Failed to load Autobrane RSLensPack ({}): {}",
                       cfg.rs_lens_path.string(), ex.what());
        }
      }

      if (progress) progress(0.92, "Applying armed steering, lexotomy, and tap hooks");
      push_combined_steering_locked();
      push_lexotomy_locked();
      push_tap_sink_locked();

      loaded_.store(true, std::memory_order_release);
      state_str_ = "loaded";
      if (progress) progress(1.0, "DeepSeek-V4.1 ready");
    } catch (const std::exception& ex) {
      last_error_ = ex.what();
      state_str_ = "error";
      facade_.unload();
      rs_lens_pack_.unload();
      loaded_.store(false, std::memory_order_release);
      throw;
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    std::unique_lock<std::shared_mutex> llk(life_mu_);
    if (!loaded_.load(std::memory_order_acquire) && !facade_.is_loaded()) {
      state_str_ = "unloaded";
      return;
    }
    state_str_ = "unloading";
    loaded_.store(false, std::memory_order_release);
    facade_.unload();
    rs_lens_pack_.unload();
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
    t.effective_temp = last_eff_temp_.load(std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      t.active_steering_count = static_cast<int>(steering_specs_.size());
      t.active_sculpt_lock_count = static_cast<int>(sculpt_locks_.size());
      t.last_error = last_error_;
    }
    if (t.loaded) {
      const auto ft = facade_.telemetry();
      t.primary_vram_used_bytes = ft.primary_vram_used_bytes;
      t.sidecar_vram_used_bytes = ft.sidecar_vram_used_bytes;
      t.host_ram_used_bytes = ft.host_ram_used_bytes;
      t.kv_used_tokens = ft.kv_used_tokens;
      t.kv_max_tokens = ft.kv_max_tokens;
      t.l1_hit_rate = ft.l1_hit_rate;
      t.l1_plus_l2_hit_rate = ft.l1_plus_l2_hit_rate;
      t.spec_accept_rate = ft.spec_accept_rate;
    }
    return t;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens,
                         std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    std::vector<int> prompt_ids;
    std::size_t sys_prefix_len = 0;
    std::size_t ckpt_len = 0;
    bool in_thinking = false;

    if (!prompt.token_ids.empty()) {
      prompt_ids.assign(prompt.token_ids.begin(), prompt.token_ids.end());
    } else if (!prompt.messages_json.empty()) {
      const auto r = facade_.render_chat_request(
          prompt.messages_json, prompt.tools_json, prompt.enable_thinking.has_value(),
          prompt.enable_thinking.value_or(profile_.auto_think),
          prompt.reasoning_effort.value_or(std::string()));
      prompt_ids = r.token_ids;
      sys_prefix_len = r.system_prefix_tokens;
      ckpt_len = r.checkpoint_len;
      in_thinking = r.enable_thinking;
    } else {
      prompt_ids = facade_.encode(prompt.raw_text, /*add_bos=*/true);
      in_thinking = false;
    }

    if (prompt_ids.empty()) prompt_ids.push_back(facade_.bos_id());

    const bool start_in_thinking = in_thinking;
    whalord::SamplingParams sp = build_sampling(params.sampling);

    struct TapSuppressGuard {
      whalord::DeepSeekRuntimeFacade& f;
      bool restore;
      ~TapSuppressGuard() {
        if (restore) f.set_suppress_taps(false);
      }
    } tap_guard{facade_, !params.stream_taps};
    if (!params.stream_taps) facade_.set_suppress_taps(true);

    const int chunk_sz = std::clamp(profile_.prefill_chunk > 0 ? profile_.prefill_chunk : 512, 1, 512);
    std::size_t reused_tokens = 0;
    float eff_temp = sp.temperature;
    float rep_boost = 0.0f;

    const auto t_pf0 = std::chrono::steady_clock::now();
    int cur = facade_.prefill_cached_ex(
        prompt_ids, ckpt_len, sp, in_thinking, chunk_sz, &eff_temp, &rep_boost, &reused_tokens,
        sys_prefix_len, [&](int, int) { return !cancel.load(std::memory_order_acquire); });
    const double prefill_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

    GenerateStats out;
    out.prompt_tokens = static_cast<int>(prompt_ids.size());
    out.reused_tokens = static_cast<int>(reused_tokens);
    out.prefill_seconds = prefill_sec;

    if (cur < 0 || cancel.load(std::memory_order_acquire)) {
      out.finish_reason = "cancelled";
      return out;
    }

    auto is_stop_id = [&](int tid) -> bool {
      if (tid == facade_.eos_id() || tid == facade_.eot_id() || tid < 0) return true;
      for (int32_t s : params.stop_ids) {
        if (tid == s) return true;
      }
      return false;
    };

    const bool can_spec =
        params.enable_spec && facade_.telemetry().dspark_ready && !sp.dyn_temp &&
        std::abs(sp.repetition_penalty - 1.0f) < 1e-5f && std::abs(sp.frequency_penalty) < 1e-5f &&
        std::abs(sp.presence_penalty) < 1e-5f;

    const auto t_dc0 = std::chrono::steady_clock::now();
    std::vector<int> history = prompt_ids;
    std::vector<int> gen_ids;
    int pos = static_cast<int>(prompt_ids.size());
    int think_toks = 0;
    const int max_ctx = profile_.max_ctx > 0 ? profile_.max_ctx : 1048576;
    const int max_new = std::min(params.max_new_tokens, std::max(1, max_ctx - pos - 1));
    bool hit_stop = false;
    bool hit_cancel = false;
    whalord::FacadeDsmlSplitter dsml_splitter(!prompt.tools_json.empty());

    auto emit_one = [&](int tid) -> bool {
      if (is_stop_id(tid)) {
        hit_stop = true;
        return false;
      }
      history.push_back(tid);
      gen_ids.push_back(tid);
      out.generated_tokens = static_cast<int>(gen_ids.size());

      if (tid == facade_.think_start_id()) {
        in_thinking = true;
        return true;
      }
      if (tid == facade_.think_end_id()) {
        in_thinking = false;
        return true;
      }

      const std::string piece = facade_.decode_token(tid);
      TokenDelta td;
      td.token_id = tid;
      td.is_thinking = in_thinking;
      if (in_thinking) {
        td.reasoning_text = piece;
        out.full_reasoning += piece;
        ++think_toks;
      } else {
        std::string safe_piece;
        dsml_splitter.feed(piece, safe_piece);
        td.text = safe_piece;
        out.full_text += safe_piece;
      }

      for (const auto& ss : params.stop_strings) {
        if (!ss.empty() && out.full_text.size() >= ss.size() &&
            out.full_text.compare(out.full_text.size() - ss.size(), ss.size(), ss) == 0) {
          out.full_text.resize(out.full_text.size() - ss.size());
          hit_stop = true;
          return false;
        }
      }

      if (on_tokens && (!td.text.empty() || !td.reasoning_text.empty()) && !on_tokens(td)) {
        hit_cancel = true;
        return false;
      }
      if (cancel.load(std::memory_order_acquire)) {
        hit_cancel = true;
        return false;
      }
      return true;
    };

    while (static_cast<int>(gen_ids.size()) < max_new && pos < max_ctx - 1) {
      if (!emit_one(cur)) break;
      if (static_cast<int>(gen_ids.size()) >= max_new || pos >= max_ctx - 1) break;

      if (can_spec && (max_new - static_cast<int>(gen_ids.size())) >= 2) {
        const auto accepted = facade_.speculative_decode_step(
            cur, pos, sp.temperature, sp.top_p, sp.top_k,
            sp.seed + static_cast<std::uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
        out.spec_rounds += 1;
        if (accepted.empty()) break;
        const int n_acc = static_cast<int>(accepted.size());
        if (n_acc > 1) out.spec_accepted += (n_acc - 1);
        pos += n_acc;
        bool stop_loop = false;
        for (int i = 0; i + 1 < n_acc; ++i) {
          if (static_cast<int>(gen_ids.size()) >= max_new || !emit_one(accepted[i])) {
            stop_loop = true;
            break;
          }
        }
        if (stop_loop) break;
        cur = accepted.back();
      } else {
        cur = facade_.decode_step_ex(cur, pos++, sp, history, in_thinking, think_toks, &eff_temp,
                                     &rep_boost);
        last_eff_temp_.store(eff_temp, std::memory_order_relaxed);
      }
    }

    std::string dsml_trailing;
    const auto parsed_dsml = dsml_splitter.finish("call_wh_", dsml_trailing);
    if (!dsml_trailing.empty() || !parsed_dsml.tool_calls.empty()) {
      out.full_text += dsml_trailing;
      TokenDelta td;
      td.text = dsml_trailing;
      for (std::size_t i = 0; i < parsed_dsml.tool_calls.size(); ++i) {
        const auto& ptc = parsed_dsml.tool_calls[i];
        ToolCall tc{static_cast<int>(i), ptc.id, ptc.name, ptc.arguments};
        out.tool_calls.push_back(tc);
        td.tool_calls.push_back(std::move(tc));
      }
      if (on_tokens && (!td.text.empty() || !td.tool_calls.empty())) {
        on_tokens(td);
      }
    }

    const double decode_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dc0).count();
    out.decode_seconds = decode_sec;
    out.finish_reason = hit_cancel
                            ? "cancelled"
                            : (!out.tool_calls.empty() ? "tool_calls" : (hit_stop ? "stop" : "length"));

    facade_.emit_tap_idle(pos);
    if (!gen_ids.empty() && static_cast<std::size_t>(pos) <= history.size()) {
      facade_.save_kv_checkpoint_after_decode(history, static_cast<std::size_t>(pos));
    }

    last_prompt_ids_ = std::move(prompt_ids);
    last_gen_ids_ = std::move(gen_ids);
    last_start_in_thinking_ = start_in_thinking;
    last_sampling_ = sp;

    last_prefill_tps_.store(out.prefill_tps(), std::memory_order_relaxed);
    last_decode_tps_.store(out.decode_tps(), std::memory_order_relaxed);
    return out;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    std::vector<int> prefix_ids = tokenize_prompt_locked(req.prompt);
    if (prefix_ids.empty()) prefix_ids.push_back(facade_.bos_id());

    whalord::FacadeDecisionQuestion q;
    q.option_token_ids.reserve(req.choices.size());
    for (const auto& ch : req.choices) {
      if (!ch.token_ids.empty()) {
        q.option_token_ids.emplace_back(ch.token_ids.begin(), ch.token_ids.end());
      } else {
        auto ids = facade_.encode(ch.label, /*add_bos=*/false);
        std::vector<int> variants;
        if (!ids.empty()) variants.push_back(ids.front());
        if (!ch.label.empty() && ch.label[0] != ' ') {
          auto sp_ids = facade_.encode(" " + ch.label, /*add_bos=*/false);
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

    const int chunk_sz = std::clamp(profile_.prefill_chunk > 0 ? profile_.prefill_chunk : 512, 1, 512);
    const auto batch = facade_.score_decision_batch(prefix_ids, {q}, /*reuse_prefix=*/true, chunk_sz);
    if (batch.empty()) return res;

    const auto& ql = batch.front();
    const std::size_t n = ql.option_logits.size();
    res.logprobs.resize(n);
    res.probs.resize(n);
    const double lse = logsumexp_vec(ql.option_logits);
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
    const auto ids = facade_.encode_plain(text);
    return std::vector<int32_t>(ids.begin(), ids.end());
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

    auto append_enc = [&](std::vector<int>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = facade_.encode_plain(s);
      dst.insert(dst.end(), t.begin(), t.end());
    };
    auto append_special = [&](std::vector<int>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = facade_.encode(s, /*add_bos=*/false);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    std::vector<int> prefix_ids;
    if (!req.null_mode && !req.messages_json.empty()) {
      auto rendered = facade_.render_chat_request(
          req.messages_json, "", /*has_enable_thinking=*/true, /*enable_thinking=*/false, "");
      prefix_ids = std::move(rendered.token_ids);
      append_special(prefix_ids, "<｜User｜>");
    } else {
      prefix_ids.push_back(facade_.bos_id());
      if (!req.system_prompt.empty()) append_enc(prefix_ids, req.system_prompt);
      append_special(prefix_ids, "<｜User｜>");
      append_enc(prefix_ids, std::string("Context:\n") +
                                 (req.null_mode ? std::string(decision_api::kNullContextPlaceholder)
                                                : req.input_text) +
                                 "\n\n");
    }

    std::vector<whalord::FacadeDecisionQuestion> qtoks;
    qtoks.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      whalord::FacadeDecisionQuestion qt;
      append_enc(qt.suffix_tokens, q.suffix_text);
      append_special(qt.suffix_tokens, "<｜Assistant｜>");
      if (req.enable_thinking) {
        if (facade_.think_start_id() >= 0) qt.suffix_tokens.push_back(facade_.think_start_id());
        append_enc(qt.suffix_tokens, "\n");
      } else {
        if (facade_.think_end_id() >= 0) qt.suffix_tokens.push_back(facade_.think_end_id());
      }
      if (!req.answer_prefix.empty()) append_enc(qt.suffix_tokens, req.answer_prefix);
      qt.option_token_ids.reserve(q.option_token_ids.size());
      for (const auto& ov : q.option_token_ids) {
        qt.option_token_ids.emplace_back(ov.begin(), ov.end());
      }
      qtoks.push_back(std::move(qt));
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int chunk_sz = std::clamp(profile_.prefill_chunk > 0 ? profile_.prefill_chunk : 512, 1, 512);
    const auto batch = facade_.score_decision_batch(prefix_ids, qtoks, req.reuse_prefix, chunk_sz);
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    DecisionBatchRes out;
    out.prefix_tokens = static_cast<int>(prefix_ids.size());
    out.questions_ms = total_ms;
    out.questions.reserve(batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i) {
      DecisionBatchItemResult item;
      item.option_logits = batch[i].option_logits;
      item.full_logsumexp = batch[i].full_logsumexp;
      item.suffix_tokens =
          (i < qtoks.size()) ? static_cast<int>(qtoks[i].suffix_tokens.size()) : 0;
      out.questions.push_back(std::move(item));
    }
    return out;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    std::vector<int> ids(tokens.begin(), tokens.end());
    return facade_.score_sequence_nll(ids, /*start_pos=*/1);
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    const auto dc = facade_.config();
    const int L = dc.n_layers;
    const int H = dc.dim;
    std::vector<int> layers = req.layers.empty() ? facade_.live_tap_layers() : req.layers;
    for (int& l : layers) l = std::clamp(l, 0, L - 1);

    ResidualBatch batch;
    batch.num_layers = static_cast<int>(layers.size());
    batch.hidden_dim = H;
    batch.layer_indices = layers;
    batch.layer_labels = make_tap_labels(layers, L);

    const bool all_tokens = (req.pool == "all_tokens");
    const bool use_final_readout = (req.readout == "final");

    // Layer-major batched extraction for multi-prompt pooled requests (Xenobrane / Autobrane builds):
    // sweeps layers 0..max_layer ONCE, streaming each routed MoE expert at most once per super-batch
    // instead of thrashing NVMe once per prompt (~50-75x faster with exact stock routing!).
    if (!all_tokens && req.prompts.size() >= 4) {
      std::vector<std::vector<int>> encoded;
      encoded.reserve(req.prompts.size());
      batch.item_token_counts.reserve(req.prompts.size());
      for (const auto& pstr : req.prompts) {
        auto ids = facade_.encode(pstr, /*add_bos=*/true);
        if (ids.empty()) ids.push_back(facade_.bos_id());
        batch.item_token_counts.push_back(static_cast<int>(ids.size()));
        encoded.push_back(std::move(ids));
      }
      whalord::TapPoolMode mode = whalord::TapPoolMode::MeanNoBos;
      if (req.pool == "last") mode = whalord::TapPoolMode::Last;
      else if (req.pool == "mean") mode = whalord::TapPoolMode::Mean;

      batch.data = facade_.extract_taps_layer_major(
          encoded, layers, mode, use_final_readout, req.progress_cb, req.cancel);
      batch.num_items = static_cast<int>(req.prompts.size());
      return batch;
    }

    const bool need_traj = all_tokens ||
                           (use_final_readout &&
                            std::find(layers.begin(), layers.end(), L - 1) != layers.end());

    const std::size_t total_p = req.prompts.size();
    for (std::size_t pi = 0; pi < total_p; ++pi) {
      if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
      const auto& pstr = req.prompts[pi];
      auto ids = facade_.encode(pstr, /*add_bos=*/true);
      if (ids.empty()) ids.push_back(facade_.bos_id());

      if (!need_traj) {
        whalord::TapPoolMode mode = whalord::TapPoolMode::MeanNoBos;
        if (req.pool == "last") mode = whalord::TapPoolMode::Last;
        else if (req.pool == "mean") mode = whalord::TapPoolMode::Mean;
        const auto flat = facade_.extract_taps(ids, layers, mode);
        batch.item_token_counts.push_back(static_cast<int>(ids.size()));
        batch.data.insert(batch.data.end(), flat.begin(), flat.end());
        batch.num_items++;
      } else {
        const auto traj = facade_.extract_trajectory(ids);
        const int T = std::max(1, traj.tokens);
        batch.item_token_counts.push_back(T);
        if (all_tokens) {
          for (int t = 0; t < T; ++t) {
            const int32_t tid = ids[static_cast<std::size_t>(t)];
            batch.token_ids.push_back(tid);
            batch.token_texts.push_back(facade_.decode_token(tid));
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
          const bool use_last = (req.pool == "last");
          const int t0 = (req.pool != "mean" && T > 1) ? 1 : 0;
          const int cnt = std::max(1, T - t0);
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
              const float inv = 1.0f / static_cast<float>(cnt);
              for (int d = 0; d < H; ++d) {
                double acc = 0.0;
                for (int t = t0; t < T; ++t) {
                  const float v = bf16_bits_to_f32(base[static_cast<std::size_t>(t) * H + d]);
                  if (std::isfinite(v)) acc += static_cast<double>(v);
                }
                batch.data.push_back(static_cast<float>(acc) * inv);
              }
            }
          }
          batch.num_items++;
        }
      }
      if (req.progress_cb && total_p > 0) {
        req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                        "Prompt " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
      }
    }
    return batch;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (req.wait_lock) {
      lk.lock();
    } else if (!lk.try_lock()) {
      throw std::runtime_error("DeepSeek-V4.1 backend is busy");
    }
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    const auto dc = facade_.config();
    if (static_cast<int>(req.residual.size()) != dc.dim) {
      throw std::invalid_argument("decode_peak: residual length mismatch");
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
    std::vector<int> prefix_ids;
    prefix_ids.push_back(facade_.bos_id());
    const auto pf_body = facade_.encode_plain(prefix_txt);
    prefix_ids.insert(prefix_ids.end(), pf_body.begin(), pf_body.end());
    const auto suffix_ids = facade_.encode_plain(suffix_txt);
    const auto ph_toks = facade_.encode_plain("X");
    const int placeholder_id = ph_toks.empty() ? 1 : ph_toks[0];
    const auto nl_toks = facade_.encode_plain("\n");
    const int nl_id = nl_toks.empty() ? -1 : nl_toks[0];

    const int inject_block = (req.inject_layer >= 0) ? req.inject_layer : 3;
    const int max_toks = std::clamp(req.max_tokens, 2, 24);
    const auto dec = facade_.decode_patchscope(
        prefix_ids, placeholder_id, suffix_ids, req.residual, inject_block, max_toks,
        /*patch_scale=*/1.4f, /*patch_blend=*/1.0f, facade_.eos_id(), nl_id,
        facade_.think_start_id(), facade_.eot_id());

    SelfIEResult out;
    out.token_ids.assign(dec.token_ids.begin(), dec.token_ids.end());
    out.verbalization = trim_verbalization(facade_.decode(dec.token_ids, /*skip_special=*/true));
    out.latency_ms = dec.prefill_ms + dec.decode_ms;
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      steering_specs_ = specs;
    }
    if (loaded_.load(std::memory_order_acquire)) {
      push_combined_steering_locked();
    }
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      sculpt_locks_ = locks;
    }
    if (loaded_.load(std::memory_order_acquire)) {
      push_combined_steering_locked();
    }
  }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    if (last_prompt_ids_.empty()) {
      throw std::runtime_error("branch_steer: no previous generation recorded yet");
    }

    const auto dc = facade_.config();
    std::vector<int> full_ids = last_prompt_ids_;
    full_ids.insert(full_ids.end(), last_gen_ids_.begin(), last_gen_ids_.end());
    const int total_n = static_cast<int>(full_ids.size());
    const int p_len = static_cast<int>(last_prompt_ids_.size());
    const int keep_len = std::clamp(req.branch_pos > 0 ? req.branch_pos : total_n, 1, total_n);
    std::vector<int> branch_prefix(full_ids.begin(), full_ids.begin() + keep_len);

    bool in_think = last_start_in_thinking_;
    int think_toks = 0;
    if (keep_len > p_len) {
      for (int i = p_len; i < keep_len; ++i) {
        if (full_ids[static_cast<std::size_t>(i)] == facade_.think_start_id()) in_think = true;
        else if (full_ids[static_cast<std::size_t>(i)] == facade_.think_end_id()) in_think = false;
        else if (in_think) ++think_toks;
      }
    }

    whalord::FacadeBranchOpts bopts;
    bopts.base_specs = build_combined_steering_locked();
    bopts.branch_specs = bopts.base_specs;
    for (const auto& pin : req.pins) {
      bopts.branch_specs.push_back(to_wh_lock(pin, dc.n_layers));
    }
    bopts.impulse_only = (req.mode == "impulse");
    bopts.suppress_prefill_taps = true;

    struct RestoreGuard {
      whalord::DeepSeekRuntimeFacade& f;
      const std::vector<whalord::SteeringSpec>& base;
      ~RestoreGuard() {
        f.set_suppress_taps(false);
        f.set_steering(base);
      }
    } restore_guard{facade_, bopts.base_specs};

    auto sp = last_sampling_;
    sp.seed = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const int chunk_sz = std::clamp(profile_.prefill_chunk > 0 ? profile_.prefill_chunk : 512, 1, 512);

    float eff_t = sp.temperature;
    float rep_b = 0.0f;
    int cur = facade_.prefill_branch_ex(branch_prefix, sp, in_think, bopts, chunk_sz, &eff_t, &rep_b);

    BranchSteerResult res;
    res.branch_pos = keep_len;
    res.hidden_dim = dc.dim;
    res.num_taps = static_cast<int>(facade_.live_tap_layers().size());

    std::vector<int> history = branch_prefix;
    std::vector<int> new_gen;
    int pos = static_cast<int>(branch_prefix.size());
    const int max_ctx = profile_.max_ctx > 0 ? profile_.max_ctx : 1048576;
    const int max_new = std::clamp(req.max_tokens, 1, std::max(1, max_ctx - pos - 1));

    for (int step = 0; step < max_new; ++step) {
      if (cur == facade_.eos_id() || cur == facade_.eot_id() || cur < 0) break;
      history.push_back(cur);
      new_gen.push_back(cur);
      res.token_ids.push_back(cur);
      if (cur == facade_.think_start_id()) {
        in_think = true;
      } else if (cur == facade_.think_end_id()) {
        in_think = false;
      } else {
        const std::string piece = facade_.decode_token(cur);
        if (in_think) {
          res.reasoning += piece;
          ++think_toks;
        } else {
          res.text += piece;
        }
      }
      if (step + 1 >= max_new || pos >= max_ctx - 1) break;
      cur = facade_.decode_step_ex(cur, pos++, sp, history, in_think, think_toks, &eff_t, &rep_b);
    }
    facade_.emit_tap_idle(pos);

    std::vector<int> merged_gen;
    if (keep_len > p_len) {
      merged_gen.assign(full_ids.begin() + p_len, full_ids.begin() + keep_len);
    }
    merged_gen.insert(merged_gen.end(), new_gen.begin(), new_gen.end());
    last_gen_ids_ = std::move(merged_gen);
    return res;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      lexotomy_ = spec;
    }
    if (loaded_.load(std::memory_order_acquire)) {
      push_lexotomy_locked();
    }
  }

  void set_tap_streamer(TapStreamer* streamer) override {
    std::lock_guard<std::mutex> lk(mu_);
    tap_streamer_ = streamer;
    if (loaded_.load(std::memory_order_acquire)) {
      push_tap_sink_locked();
    }
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty()) ids.push_back(facade_.bos_id());

    const auto dc = facade_.config();
    const int L = dc.n_layers;
    const int H = dc.dim;

    const auto traj = facade_.extract_trajectory(ids);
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
    res.layer_labels = make_tap_labels(layers, L);
    res.prompt_token_ids.reserve(static_cast<std::size_t>(max_pos));
    res.prompt_token_texts.reserve(static_cast<std::size_t>(max_pos));
    for (int pi = 0; pi < max_pos; ++pi) {
      const int tid = ids[static_cast<std::size_t>(pos_start + pi)];
      res.prompt_token_ids.push_back(tid);
      res.prompt_token_texts.push_back(facade_.decode_token(tid));
    }

    // 1. Compute final layer probabilities for each trailing position
    std::vector<std::vector<float>> final_probs(static_cast<std::size_t>(max_pos));
    std::vector<float> vec_f32(static_cast<std::size_t>(H));
    std::vector<float> logits;
    for (int pi = 0; pi < max_pos; ++pi) {
      const int t = pos_start + pi;
      const std::uint16_t* row = traj.final_mix_bf16.data() + static_cast<std::size_t>(t) * H;
      for (int d = 0; d < H; ++d) vec_f32[static_cast<std::size_t>(d)] = bf16_bits_to_f32(row[d]);
      facade_.project_to_logits(vec_f32.data(), logits);
      final_probs[static_cast<std::size_t>(pi)] = softmax_f32(logits);
    }

    auto decode_tok = [this](int32_t tid) { return facade_.decode_token(tid); };

    res.cells.reserve(static_cast<std::size_t>(max_pos) * layers.size());
    for (int l : layers) {
      for (int pi = 0; pi < max_pos; ++pi) {
        const int t = pos_start + pi;
        const std::uint16_t* row =
            (l == L - 1)
                ? (traj.final_mix_bf16.data() + static_cast<std::size_t>(t) * H)
                : (traj.layer_mix_bf16.data() +
                   (static_cast<std::size_t>(l) * T + static_cast<std::size_t>(t)) * H);
        for (int d = 0; d < H; ++d) vec_f32[static_cast<std::size_t>(d)] = bf16_bits_to_f32(row[d]);
        facade_.project_to_logits(vec_f32.data(), logits);
        res.cells.push_back(analyze_logit_lens_cell(
            l, pos_start + pi, logits, final_probs[static_cast<std::size_t>(pi)], req.top_k,
            req.track_tokens, decode_tok));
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

    std::vector<int> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty()) ids.push_back(facade_.bos_id());

    const auto dc = facade_.config();
    const int L = dc.n_layers;
    const int H = dc.dim;
    const int V = dc.vocab_size;
    const int T = std::min<int>(static_cast<int>(ids.size()), 512);
    ids.resize(static_cast<std::size_t>(T));

    const int src_l = std::clamp(req.src_layer, 0, L - 1);
    const int dst_l = (req.dst_layer < 0) ? (L - 1) : std::clamp(req.dst_layer, src_l, L - 1);
    const int tok_pos = (req.token_pos < 0) ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);

    auto vocab_decode = [&](const std::vector<float>& vec, int k) -> std::vector<LogitLensTokenProb> {
      std::vector<float> logits;
      facade_.project_to_logits(vec.data(), logits);
      if (static_cast<int>(logits.size()) < V) return {};
      const auto probs = softmax_f32(logits);
      const int kk = std::clamp(k, 1, std::min(64, V));
      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return logits[a] > logits[b]; });
      std::vector<LogitLensTokenProb> out;
      out.reserve(static_cast<std::size_t>(kk));
      for (int i = 0; i < kk; ++i) {
        const int tid = idx[static_cast<std::size_t>(i)];
        out.push_back(LogitLensTokenProb{tid, facade_.decode_token(tid), probs[tid], logits[tid]});
      }
      return out;
    };

    auto measure_eps = [&]() -> float {
      const auto base = facade_.eval_perturbed(ids, src_l, src_l, tok_pos, {}, 0.0f, false, false);
      double ss = 0.0;
      for (float v : base.dst_residuals) ss += static_cast<double>(v) * v;
      const float norm_h = static_cast<float>(std::sqrt(ss + 1e-8));
      return std::max(1e-3f, std::max(0.05f, req.eps_scale) * std::max(norm_h, 1e-2f));
    };

    if (req.mode == JacobianMode::LayerSpectrum) {
      const float eps = measure_eps();
      auto jvp_fn = [&](const std::vector<float>& v) -> std::vector<float> {
        const auto pos = facade_.eval_perturbed(ids, src_l, dst_l, tok_pos, v, +eps, false, false);
        const auto neg = facade_.eval_perturbed(ids, src_l, dst_l, tok_pos, v, -eps, false, false);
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
      return solve_jacobian_spectrum_jvp(facade_.primary_device_id(), H, src_l, dst_l, tok_pos,
                                         req.rank, req.top_k, jvp_fn, vocab_decode);
    }

    if (req.mode == JacobianMode::TokenCausal) {
      JacobianLensResult res;
      res.mode = JacobianMode::TokenCausal;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tok_pos;

      const int win = std::min(T, 20);
      const int t_off = T - win;
      res.causal_dim = win;
      res.token_texts.reserve(static_cast<std::size_t>(win));
      for (int i = 0; i < win; ++i) {
        res.token_texts.push_back(facade_.decode_token(ids[static_cast<std::size_t>(t_off + i)]));
      }
      res.causal_matrix.assign(static_cast<std::size_t>(win) * win, 0.0f);

      const float eps = measure_eps();
      std::vector<float> dir(static_cast<std::size_t>(H));
      const float inv_sq = 1.0f / std::sqrt(static_cast<float>(H));
      for (int d = 0; d < H; ++d) {
        dir[static_cast<std::size_t>(d)] = (((d * 2654435761u) >> 31) ? 1.0f : -1.0f) * inv_sq;
      }

      const float inv_2e = 0.5f / eps;
      for (int i = 0; i < win; ++i) {
        const int t1 = t_off + i;
        const auto pos = facade_.eval_perturbed(ids, src_l, dst_l, t1, dir, +eps, true, false);
        const auto neg = facade_.eval_perturbed(ids, src_l, dst_l, t1, dir, -eps, true, false);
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
            facade_.eval_perturbed(ids, src_l, dst_l, tok_pos, sp.direction, +eps, false, true);
        const auto neg =
            facade_.eval_perturbed(ids, src_l, dst_l, tok_pos, sp.direction, -eps, false, true);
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
              LogitLensTokenProb{tid, facade_.decode_token(tid), 0.0f, dl[tid]});
        }
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dl[a] < dl[b]; });
        for (int i = 0; i < kk; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_suppressed.push_back(
              LogitLensTokenProb{tid, facade_.decode_token(tid), 0.0f, dl[tid]});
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

    const auto base = facade_.eval_perturbed(ids, src_l, src_l, tok_pos, {}, 0.0f, false, false);
    const auto& x = base.dst_residuals;
    std::vector<float> r_vec(static_cast<std::size_t>(H));
    std::vector<float> s_vec(static_cast<std::size_t>(H));
    float mean_dot = 0.0f;
    if (rs_lens_pack_.loaded()) {
      rs_lens_pack_.apply_r(src_l, x, r_vec, req.hub_strip, rs_lens_pack_.final_rms());
      rs_lens_pack_.apply_s(src_l, x, s_vec, req.hub_strip, /*apply_metric=*/true);
      mean_dot = rs_lens_pack_.embed_mean_dot(s_vec);
    } else {
      r_vec = x;
      s_vec = x;
    }

    std::vector<float> r_logits;
    facade_.project_to_logits(r_vec.data(), r_logits);
    if (static_cast<int>(r_logits.size()) >= V) {
      res.vocab_skew = RSLensPack::vocab_skew(r_logits);
      const auto r_probs = softmax_f32(r_logits);
      const int kk = std::clamp(req.top_k, 1, std::min(32, V));
      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return r_logits[a] > r_logits[b]; });
      for (int i = 0; i < kk; ++i) {
        const int tid = idx[static_cast<std::size_t>(i)];
        res.r_lens_top.push_back(
            LogitLensTokenProb{tid, facade_.decode_token(tid), r_probs[tid], r_logits[tid]});
      }
    }

    const auto s_top = facade_.project_s_lens_topk(s_vec.data(), mean_dot, req.top_k);
    for (const auto& tp : s_top) {
      res.s_lens_top.push_back(
          LogitLensTokenProb{tp.token_id, facade_.decode_token(tp.token_id), tp.prob, tp.logit});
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
    return facade_.is_loaded() ? facade_.decode_token(token_id) : std::string{};
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    const auto dc = facade_.config();
    const int H = dc.dim;
    const int V = dc.vocab_size;
    if (count <= 0 || H <= 0 || V <= 0 ||
        vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) {
      return {};
    }
    std::vector<float> out(static_cast<std::size_t>(count) * static_cast<std::size_t>(V));
    std::vector<float> row_lg;
    for (int i = 0; i < count; ++i) {
      facade_.project_to_logits(vecs_f32.data() + static_cast<std::size_t>(i) * H, row_lg);
      if (static_cast<int>(row_lg.size()) >= V) {
        std::copy_n(row_lg.data(), V, out.data() + static_cast<std::size_t>(i) * V);
      }
    }
    return out;
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const auto dc = facade_.config();
    const int L = dc.n_layers;
    const int H = dc.dim;
    const int V = dc.vocab_size;
    std::vector<int> ids(req.token_ids.begin(), req.token_ids.end());
    constexpr int kMaxPerturbedBatch = 512;
    const int T = std::min<int>(static_cast<int>(ids.size()), kMaxPerturbedBatch);
    ids.resize(static_cast<std::size_t>(T));
    const int slot = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int src_l = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, L - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, L - 1);

    std::vector<float> delta = req.delta_vec;
    float sc = req.scale;
    if (req.directional_ablate && src_l >= 0 && static_cast<int>(delta.size()) == H) {
      const int probe_dst = (src_l == L - 1) ? -1 : src_l;
      const auto base = facade_.eval_perturbed(ids, -1, probe_dst, slot, {}, 0.0f, false, false);
      if (static_cast<int>(base.dst_residuals.size()) == H) {
        double dot = 0.0;
        for (int i = 0; i < H; ++i) dot += static_cast<double>(base.dst_residuals[i]) * delta[i];
        sc = (dot > 0.0) ? static_cast<float>(-req.scale * dot) : 0.0f;
      }
    }

    out.supported = true;
    out.hidden_dim = H;
    out.vocab_size = V;
    out.num_tokens = T;
    out.captured_layers = cap_layers;
    out.captured_residuals.resize(cap_layers.size() * static_cast<std::size_t>(T) * H, 0.0f);

    std::vector<float> final_all;
    for (std::size_t ci = 0; ci < cap_layers.size(); ++ci) {
      const int dst_arg = (cap_layers[ci] == L - 1) ? -1 : cap_layers[ci];
      const auto r = facade_.eval_perturbed(ids, src_l, dst_arg, slot, delta, sc, true, false);
      if (r.dst_residuals.size() >= static_cast<std::size_t>(T) * H) {
        std::copy_n(r.dst_residuals.data(), static_cast<std::size_t>(T) * H,
                    out.captured_residuals.data() + ci * static_cast<std::size_t>(T) * H);
        if (cap_layers[ci] == L - 1) final_all = r.dst_residuals;
      }
    }
    if (req.return_logits) {
      if (final_all.size() < static_cast<std::size_t>(T) * H) {
        const auto r = facade_.eval_perturbed(ids, src_l, -1, slot, delta, sc, true, false);
        final_all = r.dst_residuals;
      }
      if (final_all.size() >= static_cast<std::size_t>(l_pos + 1) * H) {
        facade_.project_to_logits(final_all.data() + static_cast<std::size_t>(l_pos) * H, out.logits);
      }
    }
    return out;
  }

 private:
  struct ActiveReqGuard {
    std::atomic<int>& counter;
    explicit ActiveReqGuard(std::atomic<int>& c) : counter(c) {
      counter.fetch_add(1, std::memory_order_relaxed);
    }
    ~ActiveReqGuard() { counter.fetch_sub(1, std::memory_order_relaxed); }
  };

  void ensure_loaded_locked() const {
    if (!loaded_.load(std::memory_order_acquire) || !facade_.is_loaded()) {
      throw std::runtime_error("DeepSeek-V4.1 backend is not loaded");
    }
    const int dev = facade_.primary_device_id();
    if (dev >= 0) cudaSetDevice(dev);
  }

  std::vector<int> tokenize_prompt_locked(const Prompt& prompt) const {
    if (!prompt.token_ids.empty()) {
      return std::vector<int>(prompt.token_ids.begin(), prompt.token_ids.end());
    }
    if (!prompt.messages_json.empty()) {
      return facade_
          .render_chat_request(prompt.messages_json, prompt.tools_json,
                               prompt.enable_thinking.has_value(),
                               prompt.enable_thinking.value_or(profile_.auto_think),
                               prompt.reasoning_effort.value_or(std::string()))
          .token_ids;
    }
    return facade_.encode(prompt.raw_text, /*add_bos=*/true);
  }

  whalord::SamplingParams build_sampling(const SamplingParams& s) const {
    whalord::SamplingParams out;
    out.temperature = s.temperature;
    out.thinking_temperature = s.thinking_temperature;
    out.top_p = s.top_p;
    out.top_k = s.top_k;
    out.seed = s.seed.value_or(static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()));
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
    out.open_think_id = facade_.think_start_id();
    out.close_think_id = facade_.think_end_id();
    return out;
  }

  std::vector<whalord::SteeringSpec> build_combined_steering_locked() const {
    std::vector<whalord::SteeringSpec> merged;
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    const int L = facade_.is_loaded() ? facade_.config().n_layers : 40;
    merged.reserve(steering_specs_.size() + sculpt_locks_.size());
    for (const auto& sp : steering_specs_) merged.push_back(to_wh_steer(sp, L));
    for (const auto& lk : sculpt_locks_) merged.push_back(to_wh_lock(lk, L));
    return merged;
  }

  void push_combined_steering_locked() {
    if (!facade_.is_loaded()) return;
    facade_.set_steering(build_combined_steering_locked());
  }

  void push_lexotomy_locked() {
    if (!facade_.is_loaded()) return;
    std::vector<whalord::LexotomyRule> rules;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      const std::size_t n = std::min(lexotomy_.token_ids.size(), lexotomy_.biases.size());
      rules.reserve(n);
      for (std::size_t i = 0; i < n; ++i) {
        rules.push_back(whalord::LexotomyRule{lexotomy_.token_ids[i], lexotomy_.biases[i]});
      }
    }
    facade_.set_lexotomy(rules);
  }

  void push_tap_sink_locked() {
    if (!facade_.is_loaded()) return;
    if (!tap_streamer_) {
      facade_.set_external_tap_sink(nullptr);
      return;
    }
    TapStreamer* ts = tap_streamer_;
    whalord::FacadeExternalTapSink sink;
    sink.emit_device_bf16 = [ts](const void* taps_dev, void* stream, std::uint16_t phase,
                                 std::int32_t token_id, std::int32_t pos,
                                 std::uint16_t spec_accepted, std::uint16_t spec_width,
                                 std::uint32_t meta_packed) {
      ts->emit_device_bf16(taps_dev, static_cast<cudaStream_t>(stream),
                           static_cast<TapPhase>(phase), token_id, pos, spec_accepted, spec_width,
                           meta_packed);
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
    facade_.set_external_tap_sink(&sink);
  }

  mutable std::mutex mu_;
  mutable std::shared_mutex life_mu_;
  mutable std::mutex ctrl_mu_;

  ProfileConfig profile_;
  whalord::DeepSeekRuntimeFacade facade_;
  RSLensPack rs_lens_pack_;
  TapStreamer* tap_streamer_ = nullptr;

  std::atomic<bool> loaded_{false};
  std::atomic<int> active_reqs_{0};
  std::atomic<double> last_prefill_tps_{0.0};
  std::atomic<double> last_decode_tps_{0.0};
  std::atomic<float> last_eff_temp_{0.0f};
  std::string state_str_ = "unloaded";
  std::string last_error_;

  std::vector<SteeringSpec> steering_specs_;
  std::vector<SculptLockSpec> sculpt_locks_;
  LexotomySpec lexotomy_;

  std::vector<int> last_prompt_ids_;
  std::vector<int> last_gen_ids_;
  bool last_start_in_thinking_ = false;
  whalord::SamplingParams last_sampling_;
};

}  // namespace

std::unique_ptr<ModelBackend> create_deepseek_backend(const ProfileConfig& cfg) {
  return std::make_unique<DeepSeekV4Backend>(cfg);
}

}  // namespace autobrane
