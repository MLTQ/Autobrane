#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace autobrane {

// Lifecycle state of a discovered non-verbal concept atom in the Living Concept Library.
enum class ConceptStatus : uint8_t {
  Candidate = 0,
  Verified = 1,
  Xeno = 2,
  Machinery = 3,
};

inline std::string concept_status_to_string(ConceptStatus status) {
  switch (status) {
    case ConceptStatus::Candidate: return "candidate";
    case ConceptStatus::Verified:  return "verified";
    case ConceptStatus::Xeno:      return "xeno";
    case ConceptStatus::Machinery: return "machinery";
  }
  return "candidate";
}

inline ConceptStatus concept_status_from_string(const std::string& s) {
  if (s == "verified")  return ConceptStatus::Verified;
  if (s == "xeno")      return ConceptStatus::Xeno;
  if (s == "machinery") return ConceptStatus::Machinery;
  return ConceptStatus::Candidate;
}

// A single firing or silent-control token context captured from a model forward pass.
struct ConceptExemplar {
  std::string prompt;
  std::string left_ctx;
  std::string marked_token;
  std::string right_ctx;
  int token_pos = 0;
  int layer = 0;
  float activation = 0.0f;
};

// A detected privileged / sink coordinate in the non-verbal remainder (e.g., massive outlier dim).
struct PrivilegedDimInfo {
  int dim = 0;
  float energy_share = 0.0f;   // E_d / sum(E)
  float median_ratio = 0.0f;   // E_d / median(E)
};

// Cross-model resonance of an atom's Xenobrane projection against another member family.
struct XenoModelResonance {
  std::string model_id;
  std::string display_name;
  std::string top_concept;
  float max_cosine = 0.0f;
};

// Full-dimensional (R^H) discovered non-verbal concept atom with falsification & causal evidence.
struct ConceptAtom {
  std::string atom_id;                      // e.g., "xi_0001"
  std::string model_id;
  int hidden_dim = 0;
  std::vector<float> direction;             // Full native R^H unit vector (zero 64D bottleneck)
  ConceptStatus status = ConceptStatus::Candidate;
  std::string label;                        // Generated <=12-word description, or empty if unlabeled
  std::string describer_model;
  int peak_layer = 0;
  int firing_count = 0;
  float firing_freq = 0.0f;
  float mean_unexplained_energy = 0.0f;

  // Held-out autointerp + shuffled-label control falsification metrics
  float heldout_auroc = -1.0f;
  float shuffled_control_auroc = -1.0f;
  int n_eval_pos = 0;
  int n_eval_neg = 0;

  // Causal knockout verification metrics (directional ablation vs matched-norm orthogonal control)
  bool causal_verified = false;
  float causal_kl_delta = 0.0f;
  float control_kl_delta = 0.0f;
  float causal_ratio = 0.0f;

  // Xenobrane projection & out-of-brane remainder ratio
  float out_of_brane_ratio = -1.0f;
  std::string last_xenobrane_bundle;
  std::vector<std::string> nearest_xeno_concepts;

  // Context evidence (each capped at 32)
  std::vector<ConceptExemplar> exemplars;        // Strongest firing contexts
  std::vector<ConceptExemplar> silent_controls;  // Matched-layer non-firing contexts
};

// Per-token non-verbal remainder energy decomposition at a tapped residual layer.
struct RemainderDecompPoint {
  int pos = 0;
  std::string token;
  int layer = 0;
  float verbal_share = 0.0f;
  float sink_share = 0.0f;
  float known_atom_share = 0.0f;
  float unexplained_share = 0.0f;
  std::vector<std::pair<std::string, float>> top_atoms;
};

// ── Service Request & Result Types ────────────────────────────────────────────────────────────────

struct DecomposeReq {
  std::string model_id;
  std::string prompt;
  int layer = -1;                      // -1 => model's mid-late default tap layer
  int top_k_verbal = 24;               // Number of top logit-lens verbal directions for NNLS
  int max_positions = 64;              // Trailing token positions to decompose
  bool harvest_to_pool = true;         // Append high-unexplained remainders into Uncharted Pool
  float harvest_min_unexplained = 0.25f;
};

struct DecomposeResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string prompt;
  int layer = 0;
  int hidden_dim = 0;
  std::vector<RemainderDecompPoint> points;
  float mean_verbal_share = 0.0f;
  float mean_sink_share = 0.0f;
  float mean_known_atom_share = 0.0f;
  float mean_unexplained_share = 0.0f;
  std::vector<PrivilegedDimInfo> privileged_dims;
  int pool_appended = 0;
  int pool_size = 0;
  double elapsed_ms = 0.0;
};

struct HarvestReq {
  std::string model_id;
  int max_new_atoms = 16;
  int min_cluster_size = 4;
  float min_cohesion_cos = 0.45f;
  float merge_cos_thresh = 0.80f;
  float machinery_freq_thresh = 0.15f;
  bool clear_matched_from_pool = false;
};

struct HarvestResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  int pool_analyzed = 0;
  int new_atoms_added = 0;
  int machinery_flagged = 0;
  int total_atoms = 0;
  std::vector<std::string> new_atom_ids;
  double elapsed_ms = 0.0;
};

struct AutointerpReq {
  std::string model_id;
  std::string describer_model;         // Optional override; empty => self-describe with model_id
  std::vector<std::string> atom_ids;   // Empty => unlabeled/unscored non-Machinery atoms
  int max_atoms = 16;
  int n_describe = 12;
  int n_pos = 8;
  int n_neg = 8;
  bool force_relabel = false;
};

struct AutointerpItemResult {
  std::string atom_id;
  std::string label;
  ConceptStatus status = ConceptStatus::Candidate;
  float heldout_auroc = -1.0f;
  float shuffled_control_auroc = -1.0f;
  int n_eval_pos = 0;
  int n_eval_neg = 0;
  bool skipped = false;
  std::string note;
};

struct AutointerpResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string describer_model;
  int processed = 0;
  int verified_count = 0;
  int xeno_count = 0;
  int candidate_count = 0;
  std::vector<AutointerpItemResult> items;
  double elapsed_ms = 0.0;
};

struct KnockoutVerifyReq {
  std::string model_id;
  std::string atom_id;
  std::string prompt;
  int pos = -1;                        // -1 => branch at end of prompt
  int max_tokens = 24;
  float strength = 1.0f;
  int layer_half_window = 2;           // Layers [max(0, peak_layer - hw), peak_layer + hw]
};

struct KnockoutVerifyResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string atom_id;
  int branch_pos = 0;
  int layer_start = 0;
  int layer_end = 0;
  std::string baseline_text;
  std::string ablated_text;
  std::string control_text;
  float baseline_nll = 0.0f;
  float ablated_nll = 0.0f;
  float control_nll = 0.0f;
  float token_divergence_ablated = 0.0f;
  float token_divergence_control = 0.0f;
  float causal_kl_delta = 0.0f;
  float control_kl_delta = 0.0f;
  float causal_ratio = 0.0f;
  bool causal_verified = false;
  double elapsed_ms = 0.0;
};

struct ProjectAtomXenobraneReq {
  std::string model_id;
  std::string atom_id;
  std::string bundle_id;
  int top_k_concepts = 10;
};

struct ProjectAtomXenobraneResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string atom_id;
  std::string bundle_id;
  int k_dim = 0;
  int tap_index = 0;
  float in_brane_norm = 0.0f;
  float out_of_brane_ratio = 0.0f;
  std::vector<float> z_proj;  // [k_dim] unit vector in shared Xenobrane space
  std::vector<std::pair<std::string, float>> nearest_concepts;
  std::vector<XenoModelResonance> cross_model_resonance;
  double elapsed_ms = 0.0;
};

struct ConceptLibrarySummary {
  std::string model_id;
  int hidden_dim = 0;
  int total_atoms = 0;
  int candidate_count = 0;
  int verified_count = 0;
  int xeno_count = 0;
  int machinery_count = 0;
  int causal_verified_count = 0;
  int pool_size = 0;
  int total_tokens_observed = 0;
  std::vector<PrivilegedDimInfo> privileged_dims;
  float mean_heldout_auroc = -1.0f;
  float mean_shuffled_auroc = -1.0f;
};

}  // namespace autobrane
