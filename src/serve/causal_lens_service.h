#pragma once

#include "autobrane/causal_lens.h"
#include "serve/concept_library_service.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <nlohmann/json.hpp>

#include <memory>
#include <string>

namespace autobrane {

// Unified Mechanistic Causal Lens Service:
//   1. Swap / Interchange Activation Patching with orthogonal 256D Brane vs. OOB (h⊥) decomposition
//   2. Logit Race exact telescoping linear residual-ledger margin walk with Brane/OOB/ξ attribution
//   3. Thought Chain concept-to-concept causal graph (verbal + ξ atoms, analytic geometry subtraction,
//      matched-norm random-direction controls, and 2.5D Autobrane causal-arc coordinates)
//   4. Space View C ξ-Atom elevation points (cosine distance above the 2D UMAP vocabulary floor)
class CausalLensService {
 public:
  CausalLensService(VRAMCoordinator& coord, XenobraneService& xeno,
                    ConceptLibraryService& concepts);

  SwapPatchResult run_swap(const SwapPatchReq& req);
  SwapCellInspectResult inspect_swap_cell(const SwapCellInspectReq& req);
  LogitRaceResult run_logit_race(const LogitRaceReq& req);
  ThoughtChainResult run_thought_chain(const ThoughtChainReq& req);
  SpaceAtomsResult compute_space_atoms(const std::string& model_id, int max_atoms = 128);

  // JSON serialization helpers for REST API & Studio UI
  static nlohmann::json swap_result_to_json(const SwapPatchResult& res);
  static nlohmann::json swap_inspect_to_json(const SwapCellInspectResult& res);
  static nlohmann::json logit_race_to_json(const LogitRaceResult& res);
  static nlohmann::json thought_chain_to_json(const ThoughtChainResult& res);
  static nlohmann::json space_atoms_to_json(const SpaceAtomsResult& res);

 private:
  struct BraneHandle {
    std::shared_ptr<const XbrnV2Bundle> bundle;
    const XenobraneMemberModel* member = nullptr;
  };

  BraneHandle find_best_brane(const std::string& model_id,
                              const std::string& preferred_bundle_id) const;

  VRAMCoordinator& coord_;
  XenobraneService& xeno_;
  ConceptLibraryService& concepts_;
};

}  // namespace autobrane
