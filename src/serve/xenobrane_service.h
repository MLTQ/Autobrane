#pragma once

#include "autobrane/xenobrane.h"
#include "interp/xenobrane_engine.h"
#include "serve/vram_coordinator.h"

#include <atomic>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace autobrane {

struct TapWpkBasis;

struct XenobraneBuildJobStatus {
  std::string job_id;
  std::string bundle_id;
  std::string state = "pending";  // "pending" | "extracting" | "aligning" | "done" | "error"
  double progress = 0.0;
  std::string stage;
  std::filesystem::path output_path;
  std::string error;
};

struct XenobraneBundleSummary {
  std::string bundle_id;
  std::string name;
  std::string probe_bank_name;
  std::filesystem::path path;
  uint32_t concept_count = 0;
  uint32_t k_dim = 0;
  float mean_layout_fidelity = 0.0f;
  float mean_layout_fidelity_wide = 0.0f;
  std::string brane_kind = "static_anchor";
  float mean_mating_honesty = -1.0f;
  float mean_anti_echo_lift = 0.0f;
  float mean_sheaf_gluing = 0.0f;
  float mean_op_xeno_alignment = 0.0f;
  std::vector<std::string> member_ids;
  std::vector<std::string> member_names;
  std::vector<std::string> member_themes;
  std::vector<float> member_variance_captured;
  std::vector<float> member_effective_rank;
  std::vector<float> member_mating_honesty;
  std::vector<float> mnn25_matrix;
  std::vector<float> cka_matrix;
};

struct AutobranePackBuildReq {
  std::string model_id;
  std::filesystem::path probe_json;
  int max_concepts = 10000;
  int k_dim = 0;  // 0 = auto (256 if >= 5000 concepts else 64), else explicit in [8, 1024]
  std::filesystem::path output_path;
  bool reuse_cached_npz = true;
};

struct AutobraneBuildJobStatus {
  std::string job_id;
  std::string model_id;
  std::string state = "pending";  // "pending" | "extracting" | "fitting" | "done" | "error"
  double progress = 0.0;
  std::string stage;
  int concept_count = 0;
  std::filesystem::path output_path;
  std::string error;
};

// Orchestrates true multi-model Xenobrane building, single-model Autobrane XBRN v1 pack building,
// cached multi-model query flights, and cross-model sculpt pin porting back to target model tabs.
class XenobraneService {
 public:
  XenobraneService(VRAMCoordinator& coord, std::filesystem::path xenobrane_dir,
                   std::filesystem::path probe_dir);
  ~XenobraneService();

  // Lists available XBRN v2 bundles on disk.
  std::vector<XenobraneBundleSummary> list_bundles() const;
  std::shared_ptr<const XbrnV2Bundle> load_bundle(const std::string& bundle_id);

  // Starts an async native C++/cuSOLVER multi-model Xenobrane build job.
  std::string start_build(const XenobraneBuildReq& req);
  XenobraneBuildJobStatus build_status(const std::string& job_id) const;
  std::vector<XenobraneBuildJobStatus> list_build_jobs() const;

  // Starts an async native C++/cuSOLVER single-model Autobrane XBRN v1 pack build job.
  std::string start_autobrane_build(const AutobranePackBuildReq& req);
  std::vector<AutobraneBuildJobStatus> list_autobrane_build_jobs() const;

  // Runs a query across 1..7 models sequentially (auto-swapping VRAM + caching per-model flights),
  // optionally generating each model's response and projecting activations into both the shared
  // Xenobrane space and each model's distinct Autobrane XBRN v1 pack.
  MultiModelFlightResult run_query_flight(const MultiModelFlightReq& req);

  // Async multi-model flight job with live per-model streaming output, incremental traces, and cancel.
  std::string start_flight_job(const MultiModelFlightReq& req);
  std::optional<MultiModelFlightJobStatus> flight_job_status(const std::string& job_id) const;
  std::optional<MultiModelFlightJobStatus> latest_flight_job_status() const;
  std::optional<ModelFlightTrace> flight_job_trace(const std::string& job_id,
                                                   const std::string& model_id) const;
  bool cancel_flight_job(const std::string& job_id);

  // Lifts shared Xenobrane concept pins through each target model's W_PK^+ and arms/applies them
  // on the target model tab(s) via VRAMCoordinator.
  PortPinsResult port_pins(const PortPinsReq& req);

  // Resolves a pre-transposed single-depth W_PK basis for live IXPK telemetry emission
  // from available XBRN v2 bundles or single-model XBRN v1 packs (returns nullptr if none found).
  std::shared_ptr<const TapWpkBasis> resolve_wpk_basis(const std::string& model_key,
                                                       const ModelInfo& mi);

 private:
  struct BuildJob {
    XenobraneBuildJobStatus status;
    std::atomic<bool> cancel{false};
    std::thread worker;
  };
  struct AutobraneJob {
    AutobraneBuildJobStatus status;
    std::atomic<bool> cancel{false};
    std::thread worker;
  };
  struct FlightJob {
    MultiModelFlightJobStatus status;
    std::map<std::string, ModelFlightTrace> traces;
    std::atomic<bool> cancel{false};
    std::thread worker;
  };
  struct CachedV1Pack {
    std::filesystem::file_time_type mtime{};
    std::shared_ptr<const XbrnV1Pack> pack;
  };

  std::shared_ptr<const XbrnV2Bundle> try_load_bundle(const std::string& bundle_id);
  std::pair<std::filesystem::path, std::shared_ptr<const XbrnV1Pack>> load_v1_pack_for_model(
      const std::string& model_id, const std::string& bundle_id);
  ModelFlightTrace run_single_model_flight(
      const MultiModelFlightReq& req, const std::string& model_id,
      const std::shared_ptr<const XbrnV2Bundle>& bundle, std::atomic<bool>* cancel_flag,
      const std::function<void(const ModelFlightModelProgress&)>& on_progress);

  VRAMCoordinator& coord_;
  std::filesystem::path xeno_dir_;
  std::filesystem::path probe_dir_;

  mutable std::mutex mu_;
  std::map<std::string, std::shared_ptr<const XbrnV2Bundle>> bundle_cache_;
  std::map<std::string, CachedV1Pack> v1_pack_cache_;
  std::map<std::string, ModelFlightTrace> flight_cache_;
  std::map<std::string, std::unique_ptr<BuildJob>> jobs_;
  std::map<std::string, std::unique_ptr<AutobraneJob>> autobrane_jobs_;
  std::map<std::string, std::unique_ptr<FlightJob>> flight_jobs_;
  std::string latest_flight_job_id_;
  uint64_t next_job_id_ = 1;
};

}  // namespace autobrane
