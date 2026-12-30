#pragma once

#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace autobrane {

class TapStreamer;

struct SwapEvent {
  std::string target;  // Empty means unload_all
  std::string reason;
  double duration_ms = 0.0;
  bool ok = true;
  std::string error;
  int64_t timestamp_ms = 0;
};

struct CoordinatorStatus {
  std::string active_model;
  bool swapping = false;
  std::string active_operation;
  std::optional<SwapEvent> last_swap;
  std::optional<SwapEvent> last_watcher_event;
  HardwareInventory hardware;
  std::map<std::string, TelemetrySnapshot> model_telemetry;
};

// Owns the single global VRAM swap mutex across all registered model backends, replacing vram-swap-proxy.
class VRAMCoordinator {
 public:
  VRAMCoordinator(AutobraneConfig cfg, HardwareInventory hw);
  ~VRAMCoordinator();
  VRAMCoordinator(const VRAMCoordinator&) = delete;
  VRAMCoordinator& operator=(const VRAMCoordinator&) = delete;

  // Register an instantiated backend (used by daemon startup and unit tests).
  void register_backend(const std::string& model_key, std::unique_ptr<ModelBackend> backend);

  // Start/stop the async latest-intent swap worker (used by HermesSwitchWatcher).
  void start();
  void stop();

  // Synchronously guarantees `model_key` is loaded and all other backends hold 0 B VRAM.
  // Returns raw pointer valid while caller holds no conflicting unload (or use with_loaded_model).
  ModelBackend* ensure_loaded(const std::string& model_key, const std::string& reason = "request");

  // Unloads `model_key` if currently loaded and immediately reloads it using the latest ProfileConfig.
  ModelBackend* reload_model(const std::string& model_key,
                             const std::string& reason = "config_reload");

  // Unloads whichever backend currently holds VRAM (guaranteed 0 B on primary + optional sidecar GPU).
  void unload_all(const std::string& reason = "manual");

  // Cancels any in-flight generation on the currently active backend.
  void cancel_active_generation();

  // Enqueues a coalesced background swap intent (target = nullopt => unload_all).
  void submit_intent(std::optional<std::string> target, const std::string& reason);

  enum class TryLoadedStatus { Ok, NotLoaded, Busy };

  // Executes `fn(ModelBackend&)` ONLY if `model_key` is already loaded in VRAM (never swaps!).
  // When `wait_lock` is false, returns Busy immediately if another inference/build holds exec_mu_.
  template <typename Fn>
  TryLoadedStatus try_with_loaded_model(const std::string& model_key, bool wait_lock, Fn&& fn) {
    std::string canonical = model_key;
    if (const auto* mc = cfg_.find_model(model_key)) canonical = mc->id;
    ModelBackend* b = find_backend(canonical);
    if (!b || !b->is_loaded() || active_model_id() != canonical) {
      return TryLoadedStatus::NotLoaded;
    }
    std::unique_lock<std::mutex> exec_lk(exec_mu_, std::defer_lock);
    if (wait_lock) {
      exec_lk.lock();
    } else if (!exec_lk.try_lock()) {
      return TryLoadedStatus::Busy;
    }
    if (!b->is_loaded() || active_model_id() != canonical) {
      return TryLoadedStatus::NotLoaded;
    }
    bind_primary_device();
    fn(*b);
    return TryLoadedStatus::Ok;
  }

  // Executes `fn(ModelBackend&)` while holding active-request tracking and ensuring `model_key` is loaded.
  template <typename Fn>
  auto with_model(const std::string& model_key, const std::string& reason, Fn&& fn) {
    std::string canonical = model_key;
    if (const auto prof = model_profile(model_key)) canonical = prof->id;
    for (int attempt = 0; attempt < 3; ++attempt) {
      bind_primary_device();
      ModelBackend* b = ensure_loaded(model_key, reason);
      std::unique_lock<std::mutex> exec_lk(exec_mu_);
      if (!b || !b->is_loaded() || active_model_id() != canonical) {
        exec_lk.unlock();
        continue;
      }
      bind_primary_device();
      active_cancel_.store(false);
      return fn(*b, active_cancel_);
    }
    throw std::runtime_error("Model '" + model_key + "' was concurrently unloaded before execution");
  }

  // Serializes LoopExtension::set_loop_passes under swap_mu_ + exec_mu_ and re-attaches coordinator hooks.
  bool apply_loop_passes(const std::string& model_key, int passes);
  // Serializes LoopExtension::set_loop_breath under swap_mu_ + exec_mu_.
  bool apply_loop_breath(const std::string& model_key, const LoopBreathSpec& spec);

  // Ensures the calling HTTP/worker thread is bound to the discovered primary CUDA device.
  void bind_primary_device() const;

  // Resolve a Hermes or HTTP (base_url, provider, model) tuple to a registered model key (or nullopt if cloud).
  [[nodiscard]] std::optional<std::string> resolve_backend(const std::string& base_url,
                                                           const std::string& provider,
                                                           const std::string& model) const;

  // Manage armed sculpt locks ported from the Xenobrane tab (persisted even while a model is unloaded).
  void set_armed_sculpt_locks(const std::string& model_key, std::vector<SculptLockSpec> locks,
                              bool apply_if_loaded = true);
  [[nodiscard]] std::vector<SculptLockSpec> armed_sculpt_locks(const std::string& model_key) const;

  // Manage armed Control-Brane dynamical operator per model (persisted across model swaps).
  void set_armed_control_brane(const std::string& model_key, ControlBraneSpec spec,
                               bool apply_if_loaded = true);
  [[nodiscard]] ControlBraneSpec armed_control_brane(const std::string& model_key) const;

  // Non-disruptive read-only status (never triggers swaps or GPU loads).
  [[nodiscard]] CoordinatorStatus status() const;
  [[nodiscard]] const AutobraneConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::optional<ProfileConfig> model_profile(const std::string& model_key) const;
  bool update_model_profile(const std::string& model_key,
                            const std::function<void(ProfileConfig&)>& mutator,
                            bool save_to_disk = true, bool mark_dirty_if_loaded = true);
  [[nodiscard]] bool is_config_dirty(const std::string& model_key) const;
  [[nodiscard]] const HardwareInventory& hardware() const noexcept { return hw_; }
  [[nodiscard]] ModelBackend* find_backend(const std::string& model_key) const;
  [[nodiscard]] std::string active_model_id() const;

  void set_tap_streamer(TapStreamer* ts) { tap_streamer_ = ts; }

  using PostLoadHook = std::function<void(const std::string& model_key, ModelBackend& backend)>;
  void set_post_load_hook(PostLoadHook hook);

 private:
  void intent_worker_loop();
  void verify_zero_vram_after_unload();

  AutobraneConfig cfg_;
  mutable std::mutex cfg_mu_;
  mutable std::mutex hw_mu_;
  mutable HardwareInventory hw_;
  TapStreamer* tap_streamer_ = nullptr;
  PostLoadHook post_load_hook_;

  mutable std::mutex swap_mu_;
  mutable std::mutex exec_mu_;
  mutable std::mutex state_mu_;
  mutable std::mutex telemetry_cache_mu_;
  mutable std::map<std::string, TelemetrySnapshot> cached_telemetry_;
  std::atomic<bool> active_cancel_{false};

  std::map<std::string, std::unique_ptr<ModelBackend>> backends_;
  std::map<std::string, std::vector<SculptLockSpec>> armed_locks_;
  std::map<std::string, ControlBraneSpec> armed_control_branes_;
  std::map<std::string, bool> config_dirty_;
  std::string active_key_;
  bool swapping_ = false;
  std::string active_op_;
  std::optional<SwapEvent> last_swap_;
  std::optional<SwapEvent> last_watcher_;

  // Coalesced latest-intent worker state
  std::mutex intent_mu_;
  std::condition_variable intent_cv_;
  bool stop_worker_ = false;
  uint64_t intent_gen_ = 0;
  bool has_pending_intent_ = false;
  std::optional<std::string> pending_target_;
  std::string pending_reason_;
  std::thread intent_thread_;
};

}  // namespace autobrane
