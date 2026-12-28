#pragma once

#include "autobrane/causal_lens.h"
#include "serve/concept_library_service.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <nlohmann/json.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace autobrane {

// Unified Mechanistic Causal Lens Service:
//   1. Swap / Interchange Activation Patching with orthogonal 256D Brane vs. OOB (h⊥) decomposition
//   2. Logit Race exact telescoping linear residual-ledger margin walk with Brane/OOB/ξ attribution
//   3. Thought Chain concept-to-concept causal graph (verbal + ξ atoms, analytic geometry subtraction,
//      matched-norm random-direction controls, and 2.5D Autobrane causal-arc coordinates)
//   4. Space View C ξ-Atom elevation points (cosine distance above the 2D UMAP vocabulary floor)
//   5. Full Layer x Token Jacobian Readout Grid (R-Lens J_l transport), exact pinned-token ranks,
//      and per-cell conceptual attractions ("Reads from earlier positions" + J-lens `carries:`)
class CausalLensService {
 public:
  CausalLensService(VRAMCoordinator& coord, XenobraneService& xeno,
                    ConceptLibraryService& concepts);

  SwapPatchResult run_swap(const SwapPatchReq& req);
  SwapCellInspectResult inspect_swap_cell(const SwapCellInspectReq& req);
  LogitRaceResult run_logit_race(const LogitRaceReq& req);
  ThoughtChainResult run_thought_chain(const ThoughtChainReq& req);
  SpaceAtomsResult compute_space_atoms(const std::string& model_id, int max_atoms = 128);

  JacobianGridResult run_jacobian_grid(const JacobianGridReq& req);
  JacobianRankResult compute_jacobian_ranks(const JacobianRankReq& req);
  JacobianCellReadsResult compute_jacobian_cell_reads(const JacobianCellReadsReq& req);
  JacobianTokenizeResult tokenize_pin_text(const std::string& model_id, const std::string& text);

  // JSON serialization helpers for REST API & Studio UI
  static nlohmann::json swap_result_to_json(const SwapPatchResult& res);
  static nlohmann::json swap_inspect_to_json(const SwapCellInspectResult& res);
  static nlohmann::json logit_race_to_json(const LogitRaceResult& res);
  static nlohmann::json thought_chain_to_json(const ThoughtChainResult& res);
  static nlohmann::json space_atoms_to_json(const SpaceAtomsResult& res);
  static nlohmann::json jacobian_grid_to_json(const JacobianGridResult& res);
  static nlohmann::json jacobian_rank_to_json(const JacobianRankResult& res);
  static nlohmann::json jacobian_cell_reads_to_json(const JacobianCellReadsResult& res);
  static nlohmann::json jacobian_tokenize_to_json(const JacobianTokenizeResult& res);

 private:
  struct BraneHandle {
    std::shared_ptr<const XbrnV2Bundle> bundle;
    const XenobraneMemberModel* member = nullptr;
  };

  struct JacobianGridCache {
    uint64_t run_id = 0;
    std::string model_id;
    std::string lens_used;
    bool hub_strip = true;
    int total_model_layers = 0;
    int hidden_dim = 0;
    std::vector<int> layers;
    std::vector<int32_t> token_ids;
    std::vector<std::string> token_texts;
    // [total_model_layers, T, H] raw residuals (with total_model_layers-1 = final_mix)
    std::vector<float> raw_all_layers;
    // [layers.size(), T, H] Jacobian-transported (or direct) vectors ready for lm_head
    std::vector<float> transported_grid;
    std::unordered_map<std::string, JacobianCellReadsResult> cell_reads_cache;
  };

  BraneHandle find_best_brane(const std::string& model_id,
                              const std::string& preferred_bundle_id) const;

  VRAMCoordinator& coord_;
  XenobraneService& xeno_;
  ConceptLibraryService& concepts_;
  mutable std::mutex jgrid_mu_;
  uint64_t next_jgrid_run_id_ = 1;
  std::unordered_map<std::string, std::shared_ptr<JacobianGridCache>> jgrid_cache_;
};

}  // namespace autobrane
