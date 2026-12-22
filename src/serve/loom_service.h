#pragma once

#include "autobrane/loom.h"
#include "interp/nonverbal_engine.h"
#include "interp/xenobrane_engine.h"
#include "serve/concept_library_service.h"
#include "serve/live_hub.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace autobrane {

// Stratified Activation Ribbon + Activation-Guided Mechinterp Loom Service.
// Computes sparse 4-lane activation ribbons (Surface Rivals, Calibrated R-Lens / Autobrane
// Mid-to-Final Vetos, S-R Lookahead + Living Library Atoms, Non-Verbal Energy Split + Brane
// Horizon) and executes controlled counterfactual tree forks (SurfaceToken, Knockout, Rescue)
// with automatic matched-norm orthogonal RandomControl siblings and atomic JSON persistence
// under `data_dir / "loom" / <session_id>.json`.
class LoomService {
 public:
  static constexpr std::size_t kMaxVerbalCacheEntries = 2048;

  LoomService(VRAMCoordinator& coord, XenobraneService& xeno, ConceptLibraryService& concepts,
              std::filesystem::path data_dir, LiveOutputHub* live_hub = nullptr);

  // Creates a new Loom session, optionally generates continuation tokens from `req.prompt`,
  // computes the root Stratified Activation Ribbon, and atomically persists to disk.
  LoomAnalyzeResult analyze_session(const LoomAnalyzeReq& req);

  // Forks a counterfactual branch (SurfaceToken, Knockout, Rescue, RandomControl, Inject, or Edit)
  // from any existing node & token position in the session tree. Automatically generates a
  // matched-norm orthogonal RandomControl sibling for Knockout/Rescue when
  // `req.include_random_control` is true, computes exact NLL shift (`kl_delta`,
  // `control_kl_delta`, `causal_ratio`), optionally analyzes the new child's Stratified Activation
  // Ribbon, and persists atomically.
  LoomForkResult fork_branch(const LoomForkReq& req);

  // Continues an active Loom branch with a genuine multi-turn user follow-up message (chat mode
  // reconstructs full OpenAI messages along the root -> parent lineage; raw mode appends the turn).
  LoomForkResult continue_follow_up(const LoomFollowUpReq& req);

  // Samples `count` (1..6) independent stochastic continuations with distinct seeds from any node
  // & token position (or end of parent when `fork_pos < 0`).
  LoomRolloutResult rollout_branches(const LoomRolloutReq& req);

  // Toggles `bookmarked` on a node and atomically persists the updated session.
  std::optional<LoomSession> toggle_bookmark(const std::string& session_id,
                                             const std::string& node_id);

  // Extracts the full multi-depth cortical activation flight for the single root -> node_id
  // lineage chain so the Autobrane 3D flight viewer can replay how the chain evolved.
  LoomToAutobraneResult export_chain_to_autobrane(const LoomToAutobraneReq& req);

  // Thread-safe session & tree management (never trigger GPU model swaps).
  std::vector<LoomSessionSummary> list_sessions(const std::string& model_id = "") const;
  std::optional<LoomSession> get_session(const std::string& session_id) const;
  bool prune_node(const std::string& session_id, const std::string& node_id);
  bool delete_session(const std::string& session_id);
  void reload_from_disk();

  // JSON serialization helpers matching Studio UI & Autobrane REST schema.
  static nlohmann::json chip_to_json(const LoomChip& chip);
  static nlohmann::json column_to_json(const LoomTokenColumn& col);
  static nlohmann::json node_to_json(const LoomNode& node, bool include_ribbon = true);
  static nlohmann::json session_to_json(const LoomSession& session, bool include_ribbons = true);
  static nlohmann::json session_summary_to_json(const LoomSession& session);
  static nlohmann::json session_summary_to_json(const LoomSessionSummary& summary);
  static nlohmann::json analyze_result_to_json(const LoomAnalyzeResult& res);
  static nlohmann::json fork_result_to_json(const LoomForkResult& res);
  static nlohmann::json rollout_result_to_json(const LoomRolloutResult& res);
  static nlohmann::json to_autobrane_meta_json(const LoomToAutobraneResult& res);

 private:
  struct BraneHandle {
    std::shared_ptr<const XbrnV2Bundle> bundle;
    const XenobraneMemberModel* member = nullptr;
  };

  struct VerbalLruCache {
    using Entry = std::pair<std::string, std::vector<float>>;
    std::list<Entry> lru;
    std::unordered_map<std::string, std::list<Entry>::iterator> index;

    bool get(const std::string& key, std::vector<float>& out);
    void put(const std::string& key, std::vector<float> vec, std::size_t cap);
    void clear();
  };

  BraneHandle find_best_brane(const std::string& model_id,
                              const std::string& preferred_bundle_id);

  void analyze_text_on_backend(ModelBackend& backend, const std::string& model_id,
                               const std::string& full_text, const LoomAnalyzeReq& opts,
                               LoomNode& node, std::atomic<bool>& cancel);

  std::vector<float> resolve_intervention_direction(ModelBackend& backend,
                                                    const std::string& model_id, int hidden_dim,
                                                    int mid_late_layer,
                                                    const std::string& target_atom_id,
                                                    const std::string& target_label,
                                                    const std::string& preferred_bundle_id,
                                                    std::string& resolved_label_out,
                                                    std::atomic<bool>& cancel);

  static std::string sanitize_id(const std::string& raw);
  static std::string utc_now_iso8601();
  static LoomSessionSummary make_summary(const LoomSession& session);
  static std::string next_node_id(const LoomSession& session);

  std::string next_session_id_locked();
  std::filesystem::path session_path(const std::string& session_id) const;
  void save_session_atomic_locked(const LoomSession& session) const;

  VRAMCoordinator& coord_;
  XenobraneService& xeno_;
  ConceptLibraryService& concepts_;
  std::filesystem::path data_dir_;
  LiveOutputHub* live_hub_ = nullptr;

  mutable std::mutex mu_;
  std::map<std::string, LoomSession> sessions_;
  std::map<std::string, LoomAnalyzeReq> session_opts_;
  VerbalLruCache verbal_cache_;
  uint64_t next_session_seq_ = 1;
};

}  // namespace autobrane
