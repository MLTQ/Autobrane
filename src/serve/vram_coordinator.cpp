#include "serve/vram_coordinator.h"
#include "core/tap_stream.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <regex>

namespace autobrane {

namespace {

int64_t now_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

void publish_tap_metadata(TapStreamer* ts, const std::string& canonical, const ModelInfo& mi) {
  if (!ts) return;
  TapStreamMetadata meta;
  meta.model_key = canonical;
  meta.model_id = !mi.model_id.empty() ? mi.model_id : canonical;
  meta.family = mi.family;
  meta.num_layers = mi.num_layers;
  meta.hidden_dim = mi.hidden_dim;
  meta.vocab_size = mi.vocab_size;
  meta.tap_layers.reserve(mi.default_tap_layers.size());
  for (int l : mi.default_tap_layers) meta.tap_layers.push_back(static_cast<int32_t>(l));
  meta.tap_labels = mi.tap_labels;
  meta.loaded = (mi.hidden_dim > 0);
  meta.has_logits = true;
  meta.has_attn = false;
  ts->set_stream_metadata(std::move(meta));
}

}  // namespace

VRAMCoordinator::VRAMCoordinator(AutobraneConfig cfg, HardwareInventory hw)
    : cfg_(std::move(cfg)), hw_(std::move(hw)) {}

VRAMCoordinator::~VRAMCoordinator() {
  stop();
  try {
    unload_all("shutdown");
  } catch (...) {
  }
}

void VRAMCoordinator::register_backend(const std::string& model_key,
                                       std::unique_ptr<ModelBackend> backend) {
  TelemetrySnapshot init_snap = backend ? backend->telemetry() : TelemetrySnapshot{};
  {
    std::lock_guard<std::mutex> lk(swap_mu_);
    backends_[model_key] = std::move(backend);
  }
  {
    std::lock_guard<std::mutex> tl(telemetry_cache_mu_);
    cached_telemetry_[model_key] = std::move(init_snap);
  }
}

void VRAMCoordinator::start() {
  std::lock_guard<std::mutex> lk(intent_mu_);
  if (intent_thread_.joinable()) return;
  stop_worker_ = false;
  intent_thread_ = std::thread(&VRAMCoordinator::intent_worker_loop, this);
}

void VRAMCoordinator::stop() {
  {
    std::lock_guard<std::mutex> lk(intent_mu_);
    stop_worker_ = true;
  }
  intent_cv_.notify_all();
  if (intent_thread_.joinable()) intent_thread_.join();
}

void VRAMCoordinator::cancel_active_generation() { active_cancel_.store(true); }

void VRAMCoordinator::bind_primary_device() const {
  if (hw_.has_primary_gpu()) {
    cudaSetDevice(hw_.primary_device);
  }
}

void VRAMCoordinator::verify_zero_vram_after_unload() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return;
  int prev = -1;
  cudaGetDevice(&prev);
  for (const auto& g : hw_.gpus) {
    if (cudaSetDevice(g.device_id) == cudaSuccess) {
      cudaDeviceSynchronize();
    }
  }
  if (prev >= 0) cudaSetDevice(prev);
  if (cfg_.unload_settle_seconds > 0.0) {
    std::this_thread::sleep_for(
        std::chrono::milliseconds(static_cast<int>(cfg_.unload_settle_seconds * 1000.0)));
  }
  {
    std::lock_guard<std::mutex> hlk(hw_mu_);
    refresh_vram_free(hw_);
  }
}

ModelBackend* VRAMCoordinator::ensure_loaded(const std::string& model_key,
                                             const std::string& reason) {
  std::optional<ProfileConfig> profile_opt = model_profile(model_key);
  const std::string canonical = profile_opt ? profile_opt->id : model_key;

  bind_primary_device();
  std::lock_guard<std::mutex> lk(swap_mu_);
  auto it = backends_.find(canonical);
  if (it == backends_.end() || !it->second) {
    throw std::runtime_error("Unknown or unregistered model backend: " + model_key);
  }

  if (active_key_ == canonical && it->second->is_loaded()) {
    return it->second.get();
  }

  const auto t0 = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> sl(state_mu_);
    swapping_ = true;
    active_op_ = "swap -> " + canonical + " (" + reason + ")";
  }

  SwapEvent ev;
  ev.target = canonical;
  ev.reason = reason;
  ev.timestamp_ms = now_ms();

  try {
    // 1. Force-cancel and strictly unload any other loaded backend
    if (!active_key_.empty() && active_key_ != canonical) {
      if (cfg_.force_unload) cancel_active_generation();
      std::lock_guard<std::mutex> el(exec_mu_);
      auto prev_it = backends_.find(active_key_);
      if (prev_it != backends_.end() && prev_it->second && prev_it->second->is_loaded()) {
        spdlog::info("[VRAMCoordinator] Unloading {} before loading {} ({})",
                     active_key_, canonical, reason);
        prev_it->second->set_tap_streamer(nullptr);
        if (tap_streamer_) {
          tap_streamer_->set_active_model("");
          tap_streamer_->reconfigure(0, 0);
          tap_streamer_->clear_stream_metadata();
        }
        prev_it->second->unload();
      }
      {
        std::lock_guard<std::mutex> sl(state_mu_);
        active_key_.clear();
      }
      verify_zero_vram_after_unload();
    }

    // 2. Load the requested backend using live hardware inventory & latest ProfileConfig
    HardwareInventory hw_for_load;
    {
      std::lock_guard<std::mutex> hlk(hw_mu_);
      refresh_vram_free(hw_);
      hw_for_load = hw_;
    }
    profile_opt = model_profile(canonical);
    ProfileConfig effective = profile_opt ? *profile_opt : ProfileConfig{};
    if (effective.id.empty()) effective.id = canonical;
    spdlog::info("[VRAMCoordinator] Loading {} ({}) max_ctx={} l2_ram_gb={:.1f} kv={}",
                 canonical, reason, effective.max_ctx, effective.l2_ram_gb, effective.kv_format);
    it->second->load(effective, hw_for_load, nullptr);

    // 3. Re-attach shared TapStreamer & apply any armed sculpt locks (e.g. ported from Xenobrane tab!)
    if (tap_streamer_) {
      if (hw_.has_primary_gpu()) cudaSetDevice(hw_.primary_device);
      const auto mi = it->second->info();
      const int nt = mi.default_tap_layers.empty() ? 4 : static_cast<int>(mi.default_tap_layers.size());
      if (mi.hidden_dim > 0) tap_streamer_->reconfigure(mi.hidden_dim, nt);
      tap_streamer_->set_active_model(canonical);
      publish_tap_metadata(tap_streamer_, canonical, mi);
      it->second->set_tap_streamer(tap_streamer_);
    }
    std::vector<SculptLockSpec> locks_to_apply;
    ControlBraneSpec cb_to_apply;
    PostLoadHook hook_copy;
    {
      std::lock_guard<std::mutex> sl(state_mu_);
      auto lit = armed_locks_.find(canonical);
      if (lit != armed_locks_.end()) locks_to_apply = lit->second;
      auto cbit = armed_control_branes_.find(canonical);
      if (cbit != armed_control_branes_.end()) cb_to_apply = cbit->second;
      config_dirty_[canonical] = false;
      hook_copy = post_load_hook_;
    }
    if (!locks_to_apply.empty()) {
      it->second->set_sculpt_locks(locks_to_apply);
    }
    if (!cb_to_apply.layers.empty() && it->second->supports_control_brane()) {
      it->second->set_control_brane(cb_to_apply);
    }
    if (hook_copy) {
      try {
        hook_copy(canonical, *it->second);
      } catch (const std::exception& hex) {
        spdlog::warn("[VRAMCoordinator] post-load hook warning on {}: {}", canonical, hex.what());
      }
    }

    {
      std::lock_guard<std::mutex> sl(state_mu_);
      active_key_ = canonical;
    }
    {
      std::map<std::string, TelemetrySnapshot> fresh;
      for (const auto& [k, b] : backends_) {
        if (b) fresh[k] = b->telemetry();
      }
      std::lock_guard<std::mutex> tl(telemetry_cache_mu_);
      cached_telemetry_ = std::move(fresh);
    }
    ev.ok = true;
  } catch (const std::exception& ex) {
    ev.ok = false;
    ev.error = ex.what();
    spdlog::error("[VRAMCoordinator] Failed loading {}: {}", canonical, ex.what());
    try {
      it->second->unload();
      verify_zero_vram_after_unload();
    } catch (...) {
    }
    {
      std::lock_guard<std::mutex> sl(state_mu_);
      swapping_ = false;
      active_op_.clear();
      ev.duration_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      last_swap_ = ev;
    }
    throw;
  }

  ev.duration_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  {
    std::lock_guard<std::mutex> sl(state_mu_);
    swapping_ = false;
    active_op_.clear();
    last_swap_ = ev;
  }
  return it->second.get();
}

void VRAMCoordinator::unload_all(const std::string& reason) {
  bind_primary_device();
  std::lock_guard<std::mutex> lk(swap_mu_);
  const auto t0 = std::chrono::steady_clock::now();
  if (cfg_.force_unload) cancel_active_generation();

  {
    std::lock_guard<std::mutex> sl(state_mu_);
    swapping_ = true;
    active_op_ = "unload_all (" + reason + ")";
  }

  bool unloaded_any = false;
  {
    std::lock_guard<std::mutex> el(exec_mu_);
    for (auto& [k, b] : backends_) {
      if (b && b->is_loaded()) {
        spdlog::info("[VRAMCoordinator] Unloading {} ({})", k, reason);
        b->set_tap_streamer(nullptr);
        if (tap_streamer_) {
          tap_streamer_->set_active_model("");
          tap_streamer_->reconfigure(0, 0);
          tap_streamer_->clear_stream_metadata();
        }
        b->unload();
        unloaded_any = true;
      }
    }
    {
      std::lock_guard<std::mutex> sl(state_mu_);
      active_key_.clear();
    }
  }
  if (unloaded_any) verify_zero_vram_after_unload();
  {
    std::map<std::string, TelemetrySnapshot> fresh;
    for (const auto& [k, b] : backends_) {
      if (b) fresh[k] = b->telemetry();
    }
    std::lock_guard<std::mutex> tl(telemetry_cache_mu_);
    cached_telemetry_ = std::move(fresh);
  }

  SwapEvent ev;
  ev.target = "";
  ev.reason = reason;
  ev.ok = true;
  ev.timestamp_ms = now_ms();
  ev.duration_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::lock_guard<std::mutex> sl(state_mu_);
  swapping_ = false;
  active_op_.clear();
  last_swap_ = ev;
}

void VRAMCoordinator::submit_intent(std::optional<std::string> target, const std::string& reason) {
  {
    std::lock_guard<std::mutex> lk(intent_mu_);
    ++intent_gen_;
    has_pending_intent_ = true;
    pending_target_ = std::move(target);
    pending_reason_ = reason;
  }
  intent_cv_.notify_one();
}

void VRAMCoordinator::intent_worker_loop() {
  while (true) {
    std::optional<std::string> target;
    std::string reason;
    {
      std::unique_lock<std::mutex> lk(intent_mu_);
      intent_cv_.wait(lk, [&]() { return stop_worker_ || has_pending_intent_; });
      if (stop_worker_) break;
      target = std::move(pending_target_);
      reason = std::move(pending_reason_);
      has_pending_intent_ = false;
    }

    SwapEvent wev;
    wev.target = target.value_or("");
    wev.reason = reason;
    wev.timestamp_ms = now_ms();
    const auto t0 = std::chrono::steady_clock::now();
    try {
      if (target.has_value() && !target->empty()) {
        ensure_loaded(*target, reason);
      } else if (cfg_.hermes.unload_on_cloud) {
        unload_all(reason);
      }
      wev.ok = true;
    } catch (const std::exception& ex) {
      wev.ok = false;
      wev.error = ex.what();
    }
    wev.duration_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> sl(state_mu_);
    last_watcher_ = wev;
  }
}

std::optional<std::string> VRAMCoordinator::resolve_backend(const std::string& base_url,
                                                            const std::string& provider,
                                                            const std::string& model) const {
  // 1. Check base_url (localhost port / path prefix)
  if (!base_url.empty()) {
    static const std::regex url_re(R"(^https?://([^:/]+)(?::(\d+))?(/.*)?$)", std::regex::icase);
    std::smatch m;
    if (std::regex_match(base_url, m, url_re)) {
      const std::string host = to_lower(m[1].str());
      const int port = m[2].matched ? std::stoi(m[2].str()) : 80;
      const std::string path = to_lower(m[3].matched ? m[3].str() : "");
      if (host == "127.0.0.1" || host == "localhost" || host == "::1") {
        for (const auto& mc : cfg_.models) {
          if (mc.legacy_port > 0 && port == mc.legacy_port) return mc.id;
        }
        if (port == cfg_.port) {
          if (path.empty() || path == "/") {
            // Master port without model prefix: fall through to provider/model lookup.
          } else {
            auto slash = path.find('/', 1);
            const std::string seg =
                path.substr(1, slash == std::string::npos ? std::string::npos : slash - 1);
            if (const auto* mc = cfg_.find_model(seg)) return mc->id;
            if (seg != "v1") return std::nullopt;
          }
        } else {
          return std::nullopt;
        }
      } else {
        // Remote host -> cloud model
        return std::nullopt;
      }
    }
  }

  // 2. Check provider aliases
  const std::string prov = to_lower(provider);
  if (!prov.empty()) {
    if (const auto* mc = cfg_.find_model(prov)) return mc->id;
    if (prov != "custom" && prov != "local" && prov != "auto" &&
        prov != "autobrane" && prov != "custom:autobrane") {
      return std::nullopt;
    }
  }

  // 3. Check model ID
  if (!model.empty()) {
    if (const auto* mc = cfg_.find_model(model)) return mc->id;
  }
  return std::nullopt;
}

void VRAMCoordinator::set_armed_sculpt_locks(const std::string& model_key,
                                             std::vector<SculptLockSpec> locks,
                                             bool apply_if_loaded) {
  const auto* profile = cfg_.find_model(model_key);
  const std::string canonical = profile ? profile->id : model_key;
  {
    std::lock_guard<std::mutex> sl(state_mu_);
    armed_locks_[canonical] = locks;
  }
  if (apply_if_loaded) {
    std::lock_guard<std::mutex> lk(swap_mu_);
    auto it = backends_.find(canonical);
    if (it != backends_.end() && it->second && it->second->is_loaded()) {
      it->second->set_sculpt_locks(locks);
    }
  }
}

std::vector<SculptLockSpec> VRAMCoordinator::armed_sculpt_locks(
    const std::string& model_key) const {
  const auto* profile = cfg_.find_model(model_key);
  const std::string canonical = profile ? profile->id : model_key;
  std::lock_guard<std::mutex> sl(state_mu_);
  auto it = armed_locks_.find(canonical);
  return it == armed_locks_.end() ? std::vector<SculptLockSpec>{} : it->second;
}

void VRAMCoordinator::set_armed_control_brane(const std::string& model_key, ControlBraneSpec spec,
                                              bool apply_if_loaded) {
  const auto* profile = cfg_.find_model(model_key);
  const std::string canonical = profile ? profile->id : model_key;
  {
    std::lock_guard<std::mutex> sl(state_mu_);
    armed_control_branes_[canonical] = spec;
  }
  if (apply_if_loaded) {
    std::lock_guard<std::mutex> lk(swap_mu_);
    auto it = backends_.find(canonical);
    if (it != backends_.end() && it->second && it->second->is_loaded() &&
        it->second->supports_control_brane()) {
      it->second->set_control_brane(spec);
    }
  }
}

ControlBraneSpec VRAMCoordinator::armed_control_brane(const std::string& model_key) const {
  const auto* profile = cfg_.find_model(model_key);
  const std::string canonical = profile ? profile->id : model_key;
  std::lock_guard<std::mutex> sl(state_mu_);
  auto it = armed_control_branes_.find(canonical);
  return it == armed_control_branes_.end() ? ControlBraneSpec{} : it->second;
}

bool VRAMCoordinator::apply_loop_passes(const std::string& model_key, int passes) {
  std::optional<ProfileConfig> profile_opt = model_profile(model_key);
  const std::string canonical = profile_opt ? profile_opt->id : model_key;
  bind_primary_device();
  std::lock_guard<std::mutex> swap_lk(swap_mu_);
  std::lock_guard<std::mutex> exec_lk(exec_mu_);
  auto it = backends_.find(canonical);
  if (it == backends_.end() || !it->second || !it->second->is_loaded()) {
    return false;
  }
  auto* le = it->second->loop_ext();
  if (!le) return false;
  le->set_loop_passes(passes);
  // Re-attach coordinator tap streamer, armed sculpt locks, and post-load hook in case the backend
  // internally unloaded/reloaded (e.g. Qwen4 loop pass change).
  if (it->second->is_loaded()) {
    if (tap_streamer_) {
      bind_primary_device();
      const auto mi = it->second->info();
      const int nt = mi.default_tap_layers.empty() ? 4 : static_cast<int>(mi.default_tap_layers.size());
      if (mi.hidden_dim > 0) tap_streamer_->reconfigure(mi.hidden_dim, nt);
      tap_streamer_->set_active_model(canonical);
      publish_tap_metadata(tap_streamer_, canonical, mi);
      it->second->set_tap_streamer(tap_streamer_);
    }
    std::vector<SculptLockSpec> locks_to_apply;
    PostLoadHook hook_copy;
    {
      std::lock_guard<std::mutex> sl(state_mu_);
      auto lit = armed_locks_.find(canonical);
      if (lit != armed_locks_.end()) locks_to_apply = lit->second;
      hook_copy = post_load_hook_;
    }
    if (!locks_to_apply.empty()) {
      it->second->set_sculpt_locks(locks_to_apply);
    }
    if (hook_copy) {
      try {
        hook_copy(canonical, *it->second);
      } catch (const std::exception& hex) {
        spdlog::warn("[VRAMCoordinator] post-load hook warning on {}: {}", canonical, hex.what());
      }
    }
  }
  return true;
}

bool VRAMCoordinator::apply_loop_breath(const std::string& model_key, const LoopBreathSpec& spec) {
  std::optional<ProfileConfig> profile_opt = model_profile(model_key);
  const std::string canonical = profile_opt ? profile_opt->id : model_key;
  bind_primary_device();
  std::lock_guard<std::mutex> swap_lk(swap_mu_);
  std::lock_guard<std::mutex> exec_lk(exec_mu_);
  auto it = backends_.find(canonical);
  if (it == backends_.end() || !it->second) return false;
  auto* le = it->second->loop_ext();
  if (!le || !le->supports_loop_breath()) return false;
  le->set_loop_breath(spec);
  return it->second->is_loaded();
}

CoordinatorStatus VRAMCoordinator::status() const {
  CoordinatorStatus st;
  {
    std::lock_guard<std::mutex> sl(state_mu_);
    st.active_model = active_key_;
    st.swapping = swapping_;
    st.active_operation = active_op_;
    st.last_swap = last_swap_;
    st.last_watcher_event = last_watcher_;
  }
  HardwareInventory hw_snap;
  {
    std::lock_guard<std::mutex> hlk(hw_mu_);
    hw_snap = hw_;
  }
  refresh_vram_free(hw_snap);
  st.hardware = std::move(hw_snap);

  // Non-blocking status: only poll live backend telemetry when neither swap_mu_ nor exec_mu_
  // is held (e.g., idle). During long generations or 10K MoE extractions, return cached_telemetry_
  // immediately without blocking on backend locks.
  std::unique_lock<std::mutex> swap_lk(swap_mu_, std::try_to_lock);
  std::unique_lock<std::mutex> exec_lk(exec_mu_, std::try_to_lock);
  if (swap_lk.owns_lock() && exec_lk.owns_lock() && !st.swapping) {
    std::map<std::string, TelemetrySnapshot> fresh;
    for (const auto& [k, b] : backends_) {
      if (b) fresh[k] = b->telemetry();
    }
    std::lock_guard<std::mutex> tl(telemetry_cache_mu_);
    cached_telemetry_ = fresh;
    st.model_telemetry = std::move(fresh);
  } else {
    std::lock_guard<std::mutex> tl(telemetry_cache_mu_);
    st.model_telemetry = cached_telemetry_;
    if (!exec_lk.owns_lock() && !st.active_model.empty()) {
      auto& snap = st.model_telemetry[st.active_model];
      snap.loaded = true;
      snap.busy = true;
      if (snap.state.empty() || snap.state == "idle" || snap.state == "loaded") {
        snap.state = "busy";
      }
    }
  }
  return st;
}

ModelBackend* VRAMCoordinator::find_backend(const std::string& model_key) const {
  const auto* profile = cfg_.find_model(model_key);
  const std::string canonical = profile ? profile->id : model_key;
  auto it = backends_.find(canonical);
  return it == backends_.end() ? nullptr : it->second.get();
}

std::string VRAMCoordinator::active_model_id() const {
  std::lock_guard<std::mutex> sl(state_mu_);
  return active_key_;
}

void VRAMCoordinator::set_post_load_hook(PostLoadHook hook) {
  std::lock_guard<std::mutex> sl(state_mu_);
  post_load_hook_ = std::move(hook);
}

std::optional<ProfileConfig> VRAMCoordinator::model_profile(const std::string& model_key) const {
  std::lock_guard<std::mutex> cl(cfg_mu_);
  const auto* p = cfg_.find_model(model_key);
  if (!p) return std::nullopt;
  return *p;
}

bool VRAMCoordinator::update_model_profile(const std::string& model_key,
                                           const std::function<void(ProfileConfig&)>& mutator,
                                           bool save_to_disk, bool mark_dirty_if_loaded) {
  std::string canonical;
  {
    std::lock_guard<std::mutex> cl(cfg_mu_);
    auto* p = cfg_.find_model_mut(model_key);
    if (!p) return false;
    canonical = p->id;
    mutator(*p);
    if (save_to_disk) {
      try {
        save_config(cfg_, default_config_path());
      } catch (const std::exception& ex) {
        spdlog::warn("[VRAMCoordinator] Failed saving config.yaml: {}", ex.what());
      }
    }
  }
  if (mark_dirty_if_loaded) {
    std::lock_guard<std::mutex> sl(state_mu_);
    if (active_key_ == canonical) config_dirty_[canonical] = true;
  }
  return true;
}

bool VRAMCoordinator::is_config_dirty(const std::string& model_key) const {
  const auto p = model_profile(model_key);
  const std::string canonical = p ? p->id : model_key;
  std::lock_guard<std::mutex> sl(state_mu_);
  auto it = config_dirty_.find(canonical);
  return it != config_dirty_.end() && it->second;
}

ModelBackend* VRAMCoordinator::reload_model(const std::string& model_key,
                                            const std::string& reason) {
  const auto p = model_profile(model_key);
  const std::string canonical = p ? p->id : model_key;
  if (active_model_id() == canonical) {
    unload_all(reason + ":unload");
  }
  return ensure_loaded(canonical, reason);
}

}  // namespace autobrane
