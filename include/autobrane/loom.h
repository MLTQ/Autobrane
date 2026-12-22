#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace autobrane {

// Operation that produced a node in the Activation-Guided Mechinterp Loom tree.
enum class LoomForkOp : uint8_t {
  Root = 0,
  SurfaceToken = 1,
  Knockout = 2,
  Rescue = 3,
  RandomControl = 4,
};

inline std::string loom_fork_op_to_string(LoomForkOp op) {
  switch (op) {
    case LoomForkOp::Root:          return "root";
    case LoomForkOp::SurfaceToken:  return "surface_token";
    case LoomForkOp::Knockout:      return "knockout";
    case LoomForkOp::Rescue:        return "rescue";
    case LoomForkOp::RandomControl: return "random_control";
  }
  return "root";
}

inline LoomForkOp loom_fork_op_from_string(const std::string& s) {
  if (s == "surface_token")  return LoomForkOp::SurfaceToken;
  if (s == "knockout")       return LoomForkOp::Knockout;
  if (s == "rescue")         return LoomForkOp::Rescue;
  if (s == "random_control") return LoomForkOp::RandomControl;
  return LoomForkOp::Root;
}

// Sparse chip rendered inside Lane 1 (Surface Rivals), Lane 2 (Vetoed / Suppressed),
// or Lane 3 (Latent / Non-Verbal) of a Stratified Activation Ribbon token column.
struct LoomChip {
  std::string label;
  int32_t token_id = -1;
  std::string atom_id;
  float score = 0.0f;       // Rival prob, suppression delta (peak - final), S - R delta, or atom cosine
  float detail_val = 0.0f;  // Peak prob, mid cosine, S-lens prob, or atom activation magnitude
  std::string source;       // "lm_head" | "r_lens_veto" | "autobrane_veto" | "s_minus_r" | "living_verified" | "living_xeno"
  int peak_layer = -1;
  std::vector<std::string> merged_variants;
};

// One token position in the 4-lane Stratified Activation Ribbon.
struct LoomTokenColumn {
  int pos = 0;
  int32_t token_id = -1;
  std::string token_text;
  float entropy = 0.0f;
  float prob = 0.0f;
  float perplexity = 1.0f;
  float bifurcation_score = 0.0f;
  bool is_bifurcation = false;

  // Lane 1 (Surface Rivals): SPARSE — only clusters with prob > rival_prob_thresh (0.05), max 3, variants merged.
  std::vector<LoomChip> surface_rivals;
  // Lane 2 (Vetoed / Suppressed): SPARSE — genuine mid-stack suppressions clearing threshold, max 3.
  std::vector<LoomChip> vetoed_items;
  // Lane 3 (Latent / Non-Verbal): SPARSE — S - R lookahead + active Living Library verified/xeno atoms, max 3.
  std::vector<LoomChip> latent_items;

  // Lane 4 (Non-Verbal Energy Split + Brane Horizon).
  float verbal_share = 0.0f;
  float sink_share = 0.0f;
  float known_atom_share = 0.0f;
  float unexplained_share = 0.0f;
  float out_of_brane_ratio = -1.0f;  // -1 if no brane pack available
};

// A single trajectory node (baseline root, counterfactual fork, or matched orthogonal control sibling).
struct LoomNode {
  std::string node_id;
  std::string parent_id;
  std::string control_sibling_id;
  int fork_pos = -1;
  LoomForkOp op = LoomForkOp::Root;
  std::string intervention_label;
  std::string target_chip_label;
  std::string target_atom_id;
  int32_t forced_token_id = -1;
  int layer_start = 0;
  int layer_end = -1;
  float strength = 1.0f;
  std::string prompt_prefix;
  std::string text;
  float mean_perplexity = 0.0f;
  float kl_delta = 0.0f;
  float control_kl_delta = 0.0f;
  float causal_ratio = 0.0f;
  bool causal_clears_control = false;
  std::string lane2_calibration;
  std::string lane3_calibration;
  bool has_rs_lens = false;
  int brane_k_dim = 0;
  std::vector<LoomTokenColumn> ribbon;
};

// Persistent Loom exploration session containing the full counterfactual trajectory tree.
struct LoomSession {
  std::string session_id;
  std::string model_id;
  std::string root_prompt;
  std::string prompt_mode = "chat";  // "chat" (instruct template) | "raw" (base completion)
  std::string created_at;
  std::vector<LoomNode> nodes;
};

// Lightweight listing summary for a persisted Loom session.
struct LoomSessionSummary {
  std::string session_id;
  std::string model_id;
  std::string root_prompt;
  std::string prompt_mode = "chat";
  std::string created_at;
  int node_count = 0;
  bool has_rs_lens = false;
  int brane_k_dim = 0;
};

// Request to create and analyze a new Loom session root trajectory.
struct LoomAnalyzeReq {
  std::string model_id;
  std::string prompt;
  std::string prompt_mode = "chat";  // "chat" (instruct template) | "raw" (base completion)
  int generate_tokens = 32;
  float temperature = 0.0f;
  int max_positions = 64;
  int max_rs_positions = 10;
  float rival_prob_thresh = 0.05f;
  float veto_delta_thresh = 0.12f;
  std::string bundle_id;
};

// Result of creating and analyzing a new Loom session.
struct LoomAnalyzeResult {
  bool ok = true;
  std::string error;
  LoomSession session;
  double elapsed_ms = 0.0;
};

// Request to fork a controlled counterfactual branch from any node & token position in a Loom tree.
struct LoomForkReq {
  std::string session_id;
  std::string parent_node_id;
  int fork_pos = -1;
  LoomForkOp op = LoomForkOp::Knockout;
  std::string target_label;
  std::string target_atom_id;
  int32_t forced_token_id = -1;
  float strength = 1.0f;
  int layer_start = -1;
  int layer_end = -1;
  int max_tokens = 32;
  float temperature = 0.0f;
  bool include_random_control = true;
  bool ablate_winner_on_rescue = false;
  bool analyze_child = true;
};

// Result of forking a branch (plus optional matched-norm orthogonal random control sibling).
struct LoomForkResult {
  bool ok = true;
  std::string error;
  std::string session_id;
  LoomNode node;
  bool has_control_sibling = false;
  LoomNode control_node;
  LoomSession session;
  double elapsed_ms = 0.0;
};

}  // namespace autobrane
