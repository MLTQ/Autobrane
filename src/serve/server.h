#pragma once

#include "autobrane/config.h"
#include "autobrane/decision_api.h"
#include "core/tap_stream.h"
#include "interp/space_builder.h"
#include "serve/causal_lens_service.h"
#include "serve/concept_library_service.h"
#include "serve/emotion_service.h"
#include "serve/hermes_watcher.h"
#include "serve/live_hub.h"
#include "serve/loom_service.h"
#include "serve/steering_store.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"
#include "setup/setup_manager.h"

#include <httplib.h>

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace autobrane {

class AutobraneServer {
 public:
  AutobraneServer(AutobraneConfig cfg, HardwareInventory hw);
  ~AutobraneServer();
  AutobraneServer(const AutobraneServer&) = delete;
  AutobraneServer& operator=(const AutobraneServer&) = delete;

  VRAMCoordinator& coordinator() noexcept { return coord_; }
  XenobraneService& xenobrane() noexcept { return xeno_; }
  ConceptLibraryService& concept_library() noexcept { return concepts_; }
  CausalLensService& causal_lens() noexcept { return causal_lens_; }
  LoomService& loom() noexcept { return loom_; }
  EmotionService& emotions() noexcept { return emotion_service_; }
  SetupManager& setup_manager() noexcept { return setup_; }

  // Starts master listener (:8010), optional legacy per-model port listeners, and Hermes watcher.
  void start();
  void stop();
  void wait();

  void push_log(const std::string& line);

 private:
  void register_routes(httplib::Server& svr, const std::string& pinned_model_key);
  std::string resolve_target_model(const httplib::Request& req, const nlohmann::json& body,
                                   const std::string& pinned_model_key) const;
  bool is_auto_load_allowed(const nlohmann::json& body) const;
  decision_api::AutoThinkConfig auto_think_config_snapshot() const;
  struct DynTempConfig {
    bool enabled = false;               // When true: overrides incoming API temperature settings
    float temperature = 0.70f;          // Answer high-entropy ceiling (T_max)
    float thinking_temperature = 0.90f; // <think> high-entropy ceiling (T_think)
    float dyn_temp_min = 0.15f;         // Low-entropy floor (T_min)
    float dyn_temp_h_lo = 0.15f;        // Low-entropy threshold (nats)
    float dyn_temp_h_hi = 1.80f;        // High-entropy saturation (nats)
    float dyn_temp_v_damp = 0.20f;      // Varentropy heavy-tail damping
    bool dyn_temp_answer_only = false;  // Keep <think> warm; apply cooling only in answer
    bool thermal_kick = false;          // Smooth repetition-pressure ramp inside <think>
  };
  DynTempConfig dyn_temp_config_snapshot() const;
  static nlohmann::json dyn_temp_config_to_json(const DynTempConfig& c);
  static void apply_dyn_temp_config_patch(DynTempConfig& c, const nlohmann::json& j);
  void load_dyn_temp_state();
  void save_dyn_temp_state_locked() const;
  void apply_sampling_from_request(const nlohmann::json& body, SamplingParams& sp) const;
  nlohmann::json server_config_json() const;
  nlohmann::json model_config_json(const std::string& model_key) const;
  double apply_steering_if_loaded(const std::string& model_key);

  AutobraneConfig cfg_;
  HardwareInventory hw_;
  TapStreamer tap_streamer_;
  VRAMCoordinator coord_;
  HermesSwitchWatcher hermes_;
  XenobraneService xeno_;
  ConceptLibraryService concepts_;
  CausalLensService causal_lens_;
  LoomService loom_;
  SetupManager setup_;
  LiveOutputHub live_hub_;
  SteeringStore steering_store_;
  EmotionService emotion_service_;

  mutable std::mutex srv_cfg_mu_;
  std::atomic<bool> start_unloaded_{true};
  std::atomic<bool> auto_load_{true};
  decision_api::AutoThinkConfig auto_think_cfg_;
  DynTempConfig dyn_temp_cfg_;
  nlohmann::json last_auto_think_json_;
  decision_api::PmiNullCache pmi_cache_;
  std::atomic<std::uint64_t> decision_req_counter_{0};

  mutable std::mutex aux_mu_;
  std::map<std::string, LexotomySpec> lexotomy_by_model_;
  std::map<std::string, double> last_steering_apply_ms_;

  struct SpaceBuildJob {
    std::string job_id;
    std::string model_key;
    std::string state;  // "running" | "done" | "error"
    double progress = 0.0;
    std::string stage;
    std::filesystem::path output_path;
    uint32_t vocab_size = 0;
    uint32_t num_regions = 0;
    double elapsed_ms = 0.0;
    std::string error;
    std::atomic<bool> cancel{false};
  };
  mutable std::mutex space_job_mu_;
  std::vector<std::shared_ptr<SpaceBuildJob>> space_jobs_;
  std::vector<std::thread> space_job_threads_;
  std::atomic<uint64_t> space_job_seq_{0};

  struct Listener {
    int port = 0;
    std::string pinned_model;
    std::unique_ptr<httplib::Server> server;
    std::thread thread;
  };
  std::vector<Listener> listeners_;
  std::atomic<bool> running_{false};

  mutable std::mutex log_mu_;
  std::deque<std::string> log_ring_;
};

}  // namespace autobrane
