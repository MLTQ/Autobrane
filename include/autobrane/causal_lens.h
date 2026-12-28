#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace autobrane {

// ── 1. Swap / Interchange Activation Patching (with 256D Brane vs. OOB Causal Split) ──────────────

struct SwapPatchReq {
  std::string model_id;
  std::string donor_prompt;       // Prompt A (answer a)
  std::string receiver_prompt;    // Prompt B (answer b)
  std::string direction = "donor_to_receiver";  // "donor_to_receiver" (carry) | "receiver_to_donor" (break)
  std::string subspace_mode = "full";           // "full" | "brane_only" | "oob_only"
  int layer_stride = 0;           // 0 = auto (~10-14 sampled layers including 0 and L-1)
  int max_positions = 32;
  int32_t target_a_id = -1;       // Optional override for answer A token ID (-1 = argmax of donor)
  int32_t target_b_id = -1;       // Optional override for answer B token ID (-1 = argmax of receiver)
  std::string bundle_id;
};

struct SwapCell {
  int layer = 0;
  int pos = 0;
  float recovery = 0.0f;          // Share of logit(a)-logit(b) gap carried/broken (final cell ~ 1.0)
  float patched_gap = 0.0f;       // Patched logit(a) - logit(b)
  float brane_energy_frac = -1.0f;// ||Δh_brane||^2 / ||Δh||^2 in [0..1] (-1 if no brane pack)
  float delta_norm = 0.0f;        // ||h_donor - h_recv||_2
  std::string donor_top_tok;
  std::string receiver_top_tok;
  std::string top_brane_gain;     // Concept whose brane projection rose most (donor - recv)
  std::string top_brane_drop;     // Concept whose brane projection fell most
  bool skipped_identical = false; // Pre-diff token position (guaranteed 0)
};

struct SwapPatchResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string direction;
  std::string subspace_mode;
  bool aligned_exact = true;
  bool has_brane = false;
  int brane_k_dim = 0;
  int first_diff_pos = 0;
  int32_t target_a_id = -1;
  int32_t target_b_id = -1;
  std::string target_a_text;
  std::string target_b_text;
  float baseline_gap_a = 0.0f;    // logit_A(a) - logit_A(b)
  float baseline_gap_b = 0.0f;    // logit_B(a) - logit_B(b)
  float final_cell_recovery = 0.0f;
  std::vector<int> layers;
  std::vector<std::string> donor_tokens;
  std::vector<std::string> receiver_tokens;
  std::vector<SwapCell> cells;
  double elapsed_ms = 0.0;
};

struct SwapCellInspectReq {
  std::string model_id;
  std::string donor_prompt;
  std::string receiver_prompt;
  std::string direction = "donor_to_receiver";
  std::string subspace_mode = "full";
  int layer = 0;
  int pos = 0;
  int max_positions = 32;
  int top_k = 8;
  bool arm_sculpt_pin = false;    // Optional: drop the causal diff Δh directly as a Sculpt Pin
  float pin_strength = 1.0f;
  std::string bundle_id;
};

struct SwapBraneConceptDelta {
  int concept_id = -1;
  std::string name;
  float delta_cos = 0.0f;
  float lon = 0.0f;
  float lat = 0.0f;
};

struct SwapCellInspectResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  int layer = 0;
  int pos = 0;
  std::string subspace_mode;
  float recovery = 0.0f;
  float brane_energy_frac = -1.0f;
  int brane_k_dim = 0;
  std::vector<std::pair<std::string, float>> top_patched_tokens;   // (token_text, prob)
  std::vector<std::pair<std::string, float>> top_baseline_tokens;  // (token_text, prob)
  std::vector<SwapBraneConceptDelta> top_risen_concepts;
  std::vector<SwapBraneConceptDelta> top_fallen_concepts;
  std::vector<float> diff_unit_vec;  // Unit [H] causal diff vector Δh / ||Δh||
  bool pin_armed = false;
  std::string pin_label;
  double elapsed_ms = 0.0;
};

// ── 2. Logit Race (Exact Telescoping Residual-Ledger Margin Walk + Brane/OOB/ξ Split) ─────────────

struct LogitRaceReq {
  std::string model_id;
  std::string prompt;
  std::string prompt_mode = "raw";  // "raw" | "chat"
  int token_pos = -1;               // -1 = final token
  std::vector<int32_t> candidate_ids;  // Optional up to 3 candidate token IDs
  std::string bundle_id;
};

struct LogitRaceLayerStep {
  int layer = 0;
  std::string label;                // "Emb+L0", "L1", ...
  float delta_logits[3] = {0.0f, 0.0f, 0.0f};
  float cum_logits[3] = {0.0f, 0.0f, 0.0f};
  float delta_margin_r1 = 0.0f;     // Δ(logit[0] - logit[1])
  float delta_margin_r2 = 0.0f;     // Δ(logit[0] - logit[2])
  float cum_margin_r1 = 0.0f;
  float cum_margin_r2 = 0.0f;
  // Orthogonal 256D Brane vs. OOB (h⊥) decomposition of this layer's margin shift
  float brane_margin_r1 = 0.0f;
  float brane_margin_r2 = 0.0f;
  float oob_margin_r1 = 0.0f;
  float oob_margin_r2 = 0.0f;
  float brane_energy_frac = -1.0f;
  // Top aligned 256D Brane concept & verified ξ atom for this layer write
  std::string top_brane_concept;
  float top_brane_cos = 0.0f;
  std::string top_xi_atom_id;
  std::string top_xi_label;
  float xi_margin_r1 = 0.0f;
  float xi_margin_r2 = 0.0f;
  float write_norm = 0.0f;
};

struct LogitRaceResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  int token_pos = 0;
  std::string token_text;
  std::vector<std::string> prompt_tokens;
  int32_t candidate_ids[3] = {-1, -1, -1};
  std::string candidate_texts[3];
  float actual_final_logits[3] = {0.0f, 0.0f, 0.0f};
  float actual_final_probs[3] = {0.0f, 0.0f, 0.0f};
  float exactness_error = 0.0f;     // max_k |sum(delta_logits) - actual_final_logits|
  bool has_brane = false;
  int brane_k_dim = 0;
  std::vector<LogitRaceLayerStep> steps;
  double elapsed_ms = 0.0;
};

// ── 3. Thought Chain (Causal Concept-to-Concept Graph: Verbal + ξ Atoms + Brane Coordinates) ──────

struct ThoughtChainReq {
  std::string model_id;
  std::string prompt;
  std::string prompt_mode = "raw";
  int max_thoughts = 8;             // Intermediate thoughts (2..14) + final output node
  bool include_xi_atoms = true;
  int32_t target_token_id = -1;     // -1 = argmax final prediction
  std::string bundle_id;
};

struct ThoughtNode {
  std::string id;                   // "t0", "t1", ..., "out"
  int pos = 0;
  std::string kind;                 // "verbal" | "xi_atom" | "output"
  std::string label;                // e.g. "Italy · Italian" or "ξ004: function_words"
  std::string atom_id;              // Non-empty for xi_atom nodes
  std::vector<int32_t> token_ids;   // Merged cluster token IDs (cos >= 0.45)
  std::vector<std::string> token_texts;
  int peak_layer = 0;
  float peak_score = 0.0f;
  float total_mass = 0.0f;
  float specificity = 0.0f;
  std::vector<float> layer_curve;   // Baseline probability/activation across capture_layers
  // Exact 2.5D Autobrane coordinates so verified causal edges overlay directly on 3D Autobrane!
  bool has_brane_pos = false;
  float brane_lon = 0.0f;
  float brane_lat = 0.0f;
  std::string brane_top_concept;
  float output_delta_logp = 0.0f;   // logp_ko(target) - logp_base(target)
  float ctrl_delta_logp = 0.0f;     // Matched-norm random control logp delta
  bool clears_output_ctrl = false;
  float pre_pos_max_drift = 0.0f;   // Causal masking sanity check (< pos_u must be ~0)
};

struct ThoughtEdge {
  std::string src_id;
  std::string dst_id;
  float causal_effect = 0.0f;       // (M_w^geo - M_w^ko) / M_w (+ supports, - inhibits)
  float raw_drop = 0.0f;            // (M_w - M_w^ko) / M_w before geometry subtraction
  float geometry_drop = 0.0f;       // Analytical same-position geometric overlap share
  float control_effect = 0.0f;      // Matched-norm random control share
  bool clears_control = false;      // |causal_effect| >= 0.08 && >= 2x |control_effect|
  std::vector<float> dst_curve_after_ko;  // Redraw curve when hovering src_id to lesion it!
};

struct ThoughtChainResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string knockout_mode;        // "stream_multi_layer" | "peak_layer"
  bool has_brane = false;
  int brane_k_dim = 0;
  int32_t target_token_id = -1;
  std::string target_token_text;
  float target_base_prob = 0.0f;
  std::vector<int> capture_layers;
  std::vector<std::string> prompt_tokens;
  std::vector<ThoughtNode> nodes;
  std::vector<ThoughtEdge> edges;
  double elapsed_ms = 0.0;
};

// ── 4. Space View C (ξ Non-Verbal Atom Elevation over 2D Vocabulary Floor) ────────────────────────

struct SpaceAtomPoint {
  std::string atom_id;
  std::string label;
  std::string status;               // "verified" | "xeno" | "candidate" | "machinery"
  float auroc = 0.0f;
  float elevation = 0.5f;           // 1.0 - max_word_cos in [0..1] (cosine distance to nearest word)
  float max_word_cos = 0.5f;
  int layer = 0;
  std::vector<int32_t> nearest_token_ids;
  std::vector<std::string> nearest_token_texts;
  std::vector<float> nearest_weights;
};

struct SpaceAtomsResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::vector<SpaceAtomPoint> atoms;
  double elapsed_ms = 0.0;
};

// ── 5. Full Layer x Token Jacobian Readout Grid & Conceptual Attractions ───────────────────────────

struct JacobianGridTokenProb {
  int32_t id = 0;
  std::string text;
  float prob = 0.0f;
  float logit = 0.0f;
};

struct JacobianGridCell {
  int layer = 0;
  int pos = 0;
  float entropy = 0.0f;
  std::vector<JacobianGridTokenProb> top_k;
};

struct JacobianGridReq {
  std::string model_id;
  std::string prompt;
  std::string lens = "jacobian";    // "jacobian" (J_l R-pack) | "logit" (direct h_l)
  int top_k = 10;
  int generate_tokens = 0;          // Optional greedy continuation (0..32)
  bool hub_strip = true;
  int max_positions = 48;
  int layer_stride = 1;             // 1 => every layer (0..L-1)
};

struct JacobianGridResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  std::string lens_requested;       // "jacobian" | "logit"
  std::string lens_used;            // "jacobian_r_pack" | "logit_direct"
  bool has_jacobian_pack = false;
  bool hub_strip = true;
  uint64_t run_id = 0;
  int n_prompt = 0;                 // Boundary between prompt and greedy continuation
  std::string continuation;
  std::vector<int32_t> token_ids;
  std::vector<std::string> token_texts;
  std::vector<int> layers;
  std::vector<std::string> layer_labels;
  std::vector<std::string> depth_bands;
  std::vector<JacobianGridCell> cells;  // [layers.size() * token_ids.size()], row-major (li * T + t)
  double gen_ms = 0.0;
  double elapsed_ms = 0.0;
};

struct JacobianRankReq {
  std::string model_id;
  int32_t token_id = -1;
};

struct JacobianRankResult {
  bool ok = true;
  std::string error;
  int32_t token_id = -1;
  std::string token_text;
  int num_layers = 0;
  int num_pos = 0;
  std::vector<int32_t> ranks;       // [num_layers * num_pos] 1-based rank
  std::vector<float> probs;         // [num_layers * num_pos]
  double elapsed_ms = 0.0;
};

struct JacobianCellReadSource {
  int pos = 0;
  std::string token_text;
  bool is_self = false;
  float share = 0.0f;               // [0..1] share of incoming norm sum
  float norm = 0.0f;                // ||Δ_s||_2
  std::vector<std::string> carries; // Top J-lens decoded tokens carried from this source
};

struct JacobianCellReadsReq {
  std::string model_id;
  int layer = 0;
  int pos = 0;
  std::string scope = "layer";      // "layer" (single-layer l-1->l) | "cumulative" (L0->l)
  int max_sources = 20;
};

struct JacobianCellReadsResult {
  bool ok = true;
  std::string error;
  std::string model_id;
  int layer = 0;
  int pos = 0;
  std::string pos_text;
  std::string scope;
  std::string method;               // "causal_ablation" | "residual_fallback" | "input_embedding"
  std::string depth_band;
  float write_strength = 0.0f;      // ||h_l - h_{l-1}|| / ||h_{l-1}||
  float self_share = 0.0f;
  std::vector<JacobianCellReadSource> sources;
  double elapsed_ms = 0.0;
};

struct JacobianTokenizeResult {
  bool ok = true;
  std::string error;
  struct Candidate {
    int32_t id = -1;
    std::string text;
    int n_pieces = 1;
  };
  std::vector<Candidate> candidates;
};

}  // namespace autobrane
