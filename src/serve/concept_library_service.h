#pragma once

#include "autobrane/concept_library.h"
#include "interp/nonverbal_engine.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace autobrane {

// Persistent Living Concept Library & Non-Verbal Remainder / Xeno-Representation (xi) Service.
// Stores per-model state atomically under `data_dir / "concepts" / <model_id>/`:
//   library.json, atoms.f32, pool.json, pool.f32.
class ConceptLibraryService {
 public:
  static constexpr int kMaxExemplarsPerAtom = 32;
  static constexpr int kMaxSilentControlsPerAtom = 32;
  static constexpr std::size_t kMaxPoolSize = 4096;
  static constexpr std::size_t kMaxVerbalCacheEntries = 4096;

  ConceptLibraryService(VRAMCoordinator& coord, XenobraneService& xeno,
                        std::filesystem::path data_dir);

  // Decomposes each token of `req.prompt` at the selected mid-late tap layer into
  // verbal (NNLS) / privileged sink / known library atoms / unexplained remainder.
  // Optionally appends high-unexplained vectors to the persistent Uncharted Pool and updates
  // existing atoms' exemplars & silent controls.
  DecomposeResult decompose_prompt(const DecomposeReq& req);

  // Harvests recurring cohesive full-H unit concept atoms from the model's Uncharted Pool
  // using GPU/CPU spherical clustering, populates exemplars & silent controls, and persists.
  HarvestResult harvest_candidates(const HarvestReq& req);

  // Runs the Lens autointerp + held-out binary Yes/No AUROC + shuffled-label control protocol
  // to classify atoms into Verified / Xeno (xi-candidate) / Candidate, and persists.
  AutointerpResult run_autointerp_falsify(const AutointerpReq& req);

  // Causal knockout verification: compares unsteered baseline vs directional ablation of atom
  // direction vs matched-norm deterministic orthogonal random control across branch_steer & eval_nll.
  KnockoutVerifyResult verify_knockout(const KnockoutVerifyReq& req);

  // Projects an atom's full-H unit direction through a Xenobrane v2 bundle member's W_PK
  // (supporting arbitrary bundle k_dim) to measure out_of_brane_ratio, nearest consensus concepts,
  // and cross-model resonance in every other member's aligned coordinates.
  ProjectAtomXenobraneResult project_to_xenobrane(const ProjectAtomXenobraneReq& req);

  // Read/write management helpers (thread-safe, never trigger GPU model swaps).
  ConceptLibrarySummary summary(const std::string& model_id);
  std::vector<ConceptAtom> list_atoms(const std::string& model_id,
                                      std::optional<ConceptStatus> filter_status = std::nullopt,
                                      bool include_directions = false);
  std::optional<ConceptAtom> get_atom(const std::string& model_id, const std::string& atom_id,
                                      bool include_direction = true);
  std::string upsert_atom(const std::string& model_id, ConceptAtom atom);
  bool update_atom_label(const std::string& model_id, const std::string& atom_id,
                         const std::string& label,
                         std::optional<ConceptStatus> status = std::nullopt);
  bool delete_atom(const std::string& model_id, const std::string& atom_id);
  void clear_pool(const std::string& model_id);
  void reload_from_disk(const std::string& model_id);

  // JSON serialization helpers for HTTP endpoints and inspection.
  static nlohmann::json atom_to_json(const ConceptAtom& atom, bool include_direction = false);
  static nlohmann::json summary_to_json(const ConceptLibrarySummary& s);
  static nlohmann::json decompose_to_json(const DecomposeResult& r);
  static nlohmann::json harvest_to_json(const HarvestResult& r);
  static nlohmann::json autointerp_to_json(const AutointerpResult& r);
  static nlohmann::json knockout_to_json(const KnockoutVerifyResult& r);
  static nlohmann::json xenobrane_project_to_json(const ProjectAtomXenobraneResult& r);

 private:
  struct PoolEntry {
    ConceptExemplar exemplar;
    float unexplained_share = 0.0f;
    float norm = 0.0f;
  };

  struct VerbalLruCache {
    using Entry = std::pair<std::string, std::vector<float>>;
    std::list<Entry> lru;
    std::unordered_map<std::string, std::list<Entry>::iterator> index;

    bool get(const std::string& key, std::vector<float>& out);
    void put(const std::string& key, std::vector<float> vec, std::size_t cap);
    void clear();
  };

  struct ModelLibraryState {
    std::string model_id;
    int hidden_dim = 0;
    uint64_t next_atom_seq = 1;
    int total_tokens_observed = 0;
    uint64_t rem_coord_count = 0;
    std::vector<double> rem_coord_sq_sum;  // [hidden_dim]
    std::vector<PrivilegedDimInfo> privileged_dims;
    std::vector<ConceptAtom> atoms;

    // Persistent Uncharted Pool rolling ring buffer (capped at kMaxPoolSize)
    std::vector<PoolEntry> pool_meta;
    std::vector<float> pool_vectors;  // [pool_meta.size() * hidden_dim]

    // In-memory per-model LRU cache of (layer, token_text) -> unit residual vector [H]
    VerbalLruCache verbal_cache;
    bool loaded_from_disk = false;
  };

  static std::string sanitize_model_id(const std::string& model_id);
  std::filesystem::path model_dir(const std::string& model_id) const;

  ModelLibraryState& ensure_loaded_locked(const std::string& model_id);
  void load_state_from_disk_locked(const std::string& model_id, ModelLibraryState& st);
  void save_library_atomic_locked(const ModelLibraryState& st) const;
  void save_pool_atomic_locked(const ModelLibraryState& st) const;

  static std::string format_atom_id(uint64_t seq);
  static std::string format_excerpt(const ConceptExemplar& ex);
  static std::string sanitize_description(const std::string& raw);

  VRAMCoordinator& coord_;
  XenobraneService& xeno_;
  std::filesystem::path data_dir_;

  mutable std::mutex mu_;
  std::map<std::string, ModelLibraryState> libs_;
};

}  // namespace autobrane
