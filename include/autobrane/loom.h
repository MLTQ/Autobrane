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
  FollowUp = 5,
  Rollout = 6,
  Inject = 7,
  Edit = 8,
};

inline std::string loom_fork_op_to_string(LoomForkOp op) {
  switch (op) {
    case LoomForkOp::Root:          return "root";
    case LoomForkOp::SurfaceToken:  return "surface_token";
    case LoomForkOp::Knockout:      return "knockout";
    case LoomForkOp::Rescue:        return "rescue";
    case LoomForkOp::RandomControl: return "random_control";
    case LoomForkOp::FollowUp:      return "follow_up";
    case LoomForkOp::Rollout:       return "rollout";
    case LoomForkOp::Inject:        return "inject";
    case LoomForkOp::Edit:          return "edit";
  }
  return "root";
}

inline LoomForkOp loom_fork_op_from_string(const std::string& s) {
  if (s == "surface_token")  return LoomForkOp::SurfaceToken;
  if (s == "knockout")       return LoomForkOp::Knockout;
  if (s == "rescue")         return LoomForkOp::Rescue;
  if (s == "random_control") return LoomForkOp::RandomControl;
  if (s == "follow_up")      return LoomForkOp::FollowUp;
  if (s == "rollout")        return LoomForkOp::Rollout;
  if (s == "inject")         return LoomForkOp::Inject;
  if (s == "edit")           return LoomForkOp::Edit;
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
  std::string user_turn;      // Clean user message text for Root and FollowUp nodes
  std::string injected_text;  // User-injected splice or edited text for Inject / Edit nodes
  std::string text;
  std::string reasoning;      // Captured thinking/reasoning trace if any (kept separate from text)
  int generated_start_pos = 0;  // First token pos in ribbon belonging to newly emitted output
  bool bookmarked = false;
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
  int generate_tokens = 48;
  float temperature = 0.0f;
  int max_positions = 160;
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
  std::string injected_text;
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

// Request to sample N distinct stochastic continuation rollouts from a node & token position.
struct LoomRolloutReq {
  std::string session_id;
  std::string parent_node_id;
  int fork_pos = -1;
  int count = 3;
  int max_tokens = 48;
  float temperature = 0.85f;
  float top_p = 0.95f;
  bool analyze_children = true;
};

// Result of sampling N independent rollout branches.
struct LoomRolloutResult {
  bool ok = true;
  std::string error;
  std::string session_id;
  std::vector<LoomNode> nodes;
  LoomSession session;
  double elapsed_ms = 0.0;
};

// Request to continue a Loom branch with a genuine multi-turn user follow-up message.
struct LoomFollowUpReq {
  std::string session_id;
  std::string parent_node_id;
  std::string user_message;
  int max_tokens = 48;
  float temperature = 0.7f;
  bool analyze_child = true;
};

// One lineage step along a single root -> target DAG chain exported to the Autobrane 3D flight viewer.
struct LoomAutobraneSegment {
  std::string node_id;
  LoomForkOp op = LoomForkOp::Root;
  std::string label;
  std::string user_turn;
  int start_pos = 0;   // Inclusive 0-based token index in the exported chain flight
  int end_pos = 0;     // Inclusive end token index (< start_pos if overwritten by an earlier child fork)
  int fork_pos = -1;
  float mean_perplexity = 0.0f;
};

// Request to extract the full multi-depth cortical flight of a single DAG lineage chain (root -> node_id).
struct LoomToAutobraneReq {
  std::string session_id;
  std::string node_id;
  int max_tokens = 2048;
};

// Multi-depth BF16 cortical flight payload for a single Loom DAG chain, ready for AutobraneFlightItem.
struct LoomToAutobraneResult {
  bool ok = true;
  std::string error;
  std::string session_id;
  std::string node_id;
  std::string model_id;
  std::string chain_summary;
  int num_tokens = 0;
  int num_taps = 0;
  int hidden_dim = 0;
  std::vector<int> layer_indices;
  std::vector<std::string> layer_labels;
  std::vector<int32_t> token_ids;
  std::vector<std::string> token_texts;
  std::vector<uint8_t> in_thinking;
  std::vector<LoomAutobraneSegment> segments;
  std::vector<uint16_t> taps_bf16;  // Flat [num_tokens, num_taps, hidden_dim] BF16
  double elapsed_ms = 0.0;
};

}  // namespace autobrane
