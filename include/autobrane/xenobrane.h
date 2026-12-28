#pragma once

#include "autobrane/mechinterp.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace autobrane {

struct ConceptMeta {
  int id = 0;
  std::string name;
  std::string full_name;
  std::string prompt;
  int domain_id = 0;
  bool is_xeno = false;
  // Optional 3-role operational fiber prompts (define / edit / generate).
  // When present, Plato's Key W_PK is fit on operational fibers (edit+generate)
  // rather than static declarative anchors, and label-free Mating Honesty is computed.
  std::vector<std::string> define_prompts;
  std::vector<std::string> edit_prompts;
  std::vector<std::string> generate_prompts;

  bool has_operational_roles() const {
    return !define_prompts.empty() || !edit_prompts.empty() || !generate_prompts.empty();
  }
};

struct DomainMeta {
  std::string name;
  std::string color_hex;
  float lon = 0.0f;
  float lat = 0.0f;
};

// Single-model Autobrane pack (backward-compatible with XBRN v1 binary files)
struct XbrnV1Pack {
  uint32_t version = 1;
  uint32_t concept_count = 0;
  uint32_t k_dim = 64;
  uint32_t num_taps = 0;
  uint32_t hidden_dim = 0;
  uint32_t flags = 0;               // bit 0 = live fit
  std::string fam_tag;
  std::string mode;
  std::vector<int32_t> tap_blocks;
  std::vector<std::string> tap_labels;
  std::vector<float> probe_cos;
  std::vector<float> lon;           // [C]
  std::vector<float> lat;           // [C]
  std::vector<float> canopy_h;      // [C]
  std::vector<float> u_xeno;        // [C * K]
  std::vector<float> mu_x;          // [nTaps * H]
  std::vector<float> w_pk;          // [nTaps * H * K]
  std::vector<float> mu_t;          // [nTaps * K]
  std::vector<DomainMeta> domains;
  std::vector<ConceptMeta> concepts;
  std::vector<float> layout_fidelity;       // [C] exact 15-NN overlap in [0, 1]
  std::vector<float> layout_fidelity_wide;  // [C] 150-NN overlap in [0, 1]
  float mean_layout_fidelity = 0.0f;
  float mean_layout_fidelity_wide = 0.0f;
  float variance_captured = 0.0f;
  float effective_rank = 0.0f;
  // Optional Sheafbrane / Operational Mating Honesty diagnostics (XBRN v1 backward-compatible JSON metadata)
  std::string brane_kind = "static_anchor"; // "static_anchor" | "operational_sheaf"
  std::vector<float> mating_honesty;        // [C] composite label-free Mating Honesty in [0, 1]
  std::vector<float> anti_echo_lift;        // [C] 1 - cos(define_cen, op_cen) in [0, 2]
  std::vector<float> sheaf_gluing;          // [C] cos(sheaf_pred_op, op) in [-1, 1]
  std::vector<float> op_xeno_alignment;     // [C] LOFO operational peer alignment in [-1, 1]
  std::vector<float> rel_tri_invariance;    // [C] within-domain relational triangle invariance in [-1, 1]
  std::vector<float> sheaf_ghost_lon;       // [C] Sheaf-predicted ghost longitude in [-1, 1]
  std::vector<float> sheaf_ghost_lat;       // [C] Sheaf-predicted ghost latitude in [-1, 1]
  float mean_mating_honesty = -1.0f;        // < 0 means not present (legacy static pack)
  float mean_anti_echo_lift = 0.0f;
  float mean_sheaf_gluing = 0.0f;
  float mean_op_xeno_alignment = 0.0f;
};

// Per-model alignment record stored inside a multi-model XBRN v2 Xenobrane bundle
struct XenobraneMemberModel {
  std::string model_id;             // Registry key ("qwen4", "nemochonk", "cascade", etc.)
  std::string display_name;
  std::string theme_hex;            // Runner signature accent color
  int hidden_dim = 0;
  int num_taps = 0;
  int optimal_tap_index = 0;
  float lofo_mnn25 = 0.0f;
  float consensus_cka = 0.0f;
  float variance_captured = 0.0f;   // Exact fraction of centered-unit variance in top-K PCs
  float effective_rank = 0.0f;      // Spectral entropy eRank = exp(-sum(p log p)) of covariance
  std::vector<int32_t> tap_blocks;
  std::vector<std::string> tap_labels;
  std::vector<float> probe_cos;     // [nTaps]
  std::vector<float> mu_x;          // [nTaps * H]
  std::vector<float> w_pk;          // [nTaps * H * K]
  std::vector<float> w_pk_pinv;     // [nTaps * K * H] ridge pseudoinverse (lambda = 1e-3)
  std::vector<float> mu_t;          // [nTaps * K]
  std::vector<float> u_aligned;     // [C * K] aligned model concept coordinates in shared Xenobrane space
  // Per-model operational Sheafbrane Mating Honesty diagnostics (populated for operational probe banks)
  std::vector<float> mating_honesty;        // [C] in [0, 1]
  std::vector<float> anti_echo_lift;        // [C] in [0, 2]
  std::vector<float> sheaf_gluing;          // [C] in [-1, 1]
  std::vector<float> op_xeno_alignment;     // [C] in [-1, 1]
  std::vector<float> rel_tri_invariance;    // [C] in [-1, 1]
  std::vector<float> sheaf_ghost_lon;       // [C] in [-1, 1]
  std::vector<float> sheaf_ghost_lat;       // [C] in [-1, 1]
  float mean_mating_honesty = -1.0f;
  float mean_anti_echo_lift = 0.0f;
  float mean_sheaf_gluing = 0.0f;
  float mean_op_xeno_alignment = 0.0f;
};

// Multi-model Generalized Orthogonal Procrustes Xenobrane bundle ("XBRN" v2)
struct XbrnV2Bundle {
  uint32_t version = 2;
  std::string bundle_id;
  std::string name;
  std::string probe_bank_name;
  uint32_t concept_count = 0;
  uint32_t k_dim = 64;
  std::vector<DomainMeta> domains;
  std::vector<ConceptMeta> concepts;
  std::vector<float> lon;           // [C]
  std::vector<float> lat;           // [C]
  std::vector<float> canopy_h;      // [C]
  std::vector<float> u_xeno;        // [C * K] canonical Procrustes consensus
  std::vector<float> layout_fidelity;       // [C] exact 15-NN overlap in [0, 1]
  std::vector<float> layout_fidelity_wide;  // [C] 150-NN overlap in [0, 1]
  float mean_layout_fidelity = 0.0f;
  float mean_layout_fidelity_wide = 0.0f;
  std::string brane_kind = "static_anchor"; // "static_anchor" | "operational_sheaf"
  std::vector<float> mating_honesty;        // [C] consensus Mating Honesty in [0, 1]
  std::vector<float> anti_echo_lift;        // [C] consensus Anti-Echo Lift
  std::vector<float> sheaf_gluing;          // [C] consensus Sheaf Gluing
  std::vector<float> op_xeno_alignment;     // [C] consensus Op-Xeno Alignment
  std::vector<float> rel_tri_invariance;    // [C] consensus Relational Triangle Invariance
  std::vector<float> sheaf_ghost_lon;       // [C] consensus Sheaf-predicted ghost longitude
  std::vector<float> sheaf_ghost_lat;       // [C] consensus Sheaf-predicted ghost latitude
  float mean_mating_honesty = -1.0f;        // < 0 means not present (legacy static bundle)
  float mean_anti_echo_lift = 0.0f;
  float mean_sheaf_gluing = 0.0f;
  float mean_op_xeno_alignment = 0.0f;
  std::vector<XenobraneMemberModel> members;
  std::vector<float> mnn25_matrix;  // [M * M] pairwise Mutual-25NN
  std::vector<float> cka_matrix;    // [M * M] pairwise Linear CKA
};

struct XenobraneBuildReq {
  std::string bundle_name;
  std::filesystem::path probe_json;
  std::vector<std::string> model_ids;
  int k_dim = 0;                    // 0 = auto (256 if >= 5000 concepts else 64), else [8, 1024]
  int max_concepts = 0;             // 0 = all in probe bank
  int procrustes_iters = 10;
  bool reuse_cached_npz = true;
  bool also_export_v1_packs = true;
};

struct MultiModelFlightReq {
  std::string bundle_id;
  std::string prompt;
  std::vector<std::string> model_ids;
  bool use_cache = true;
  bool generate_output = true;
  int max_tokens = 256;
  float temperature = 0.7f;
  std::optional<bool> enable_thinking;
};

struct ModelFlightTrace {
  std::string model_id;
  std::string display_name;
  std::string theme_hex;
  int num_tokens = 0;
  int num_taps = 0;
  std::vector<std::string> tap_labels;
  std::vector<std::string> token_texts;
  std::vector<float> z_proj;              // [num_tokens * num_taps * K] projected into shared Xenobrane space
  std::vector<float> top_concept_scores;  // Summary resonance per token/depth
  std::vector<float> out_of_brane_ratios; // [num_tokens * num_taps]
  float mean_out_of_brane = -1.0f;
  bool has_xenobrane = false;

  // Generated response & telemetry for this prompt
  std::string output_text;
  std::string reasoning_text;
  std::string finish_reason;
  int prompt_tokens = 0;
  int trace_prompt_tokens = 0;            // Token index in token_texts where generated response starts
  int generated_tokens = 0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  double elapsed_ms = 0.0;
  std::string error;

  // Distinct per-model Autobrane projection (projected through this model's own XbrnV1Pack)
  bool has_autobrane = false;
  std::string autobrane_pack_path;
  std::string autobrane_fam_tag;
  std::string autobrane_mode;
  int autobrane_concept_count = 0;
  int autobrane_k_dim = 0;
  int autobrane_num_taps = 0;
  std::vector<std::string> autobrane_tap_labels;
  std::vector<float> autobrane_z_proj;       // [num_tokens * autobrane_num_taps * autobrane_k_dim]
  std::vector<float> autobrane_out_of_brane; // [num_tokens * autobrane_num_taps]
  float autobrane_mean_oob = -1.0f;
};

struct MultiModelFlightResult {
  std::string bundle_id;
  std::string prompt;
  int k_dim = 64;
  std::vector<ModelFlightTrace> traces;
};

struct ModelFlightModelProgress {
  std::string model_id;
  std::string display_name;
  std::string theme_hex;
  std::string state = "queued";  // "queued" | "loading" | "generating" | "extracting" | "done" | "error" | "cancelled"
  std::string output_text;
  std::string reasoning_text;
  std::string finish_reason;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  double elapsed_ms = 0.0;
  std::string error;
  bool has_xenobrane = false;
  bool has_autobrane = false;
  bool trace_ready = false;
  std::string autobrane_pack_path;
  int autobrane_k_dim = 0;
  int autobrane_num_taps = 0;
  float mean_out_of_brane = -1.0f;
  float autobrane_mean_oob = -1.0f;
};

struct MultiModelFlightJobStatus {
  std::string job_id;
  std::string bundle_id;
  std::string prompt;
  int k_dim = 0;
  std::string state = "pending";  // "pending" | "running" | "done" | "cancelled" | "error"
  double progress = 0.0;
  std::string stage;
  std::string active_model_id;
  std::string error;
  std::vector<ModelFlightModelProgress> models;
};

struct XenobranePin {
  int concept_id = -1;
  std::string label;
  float delta_beta = 0.0f;          // > 0 raise/excite, < 0 lower/directional ablate
  std::vector<float> custom_z64;    // Legacy alias for arbitrary k_dim shared-space direction
  std::vector<float> custom_z;      // Arbitrary k_dim shared-space direction (takes precedence if sized == k_dim)
};

struct PortPinsReq {
  std::string bundle_id;
  std::vector<XenobranePin> pins;
  std::vector<std::string> target_model_ids;
  int layer_start_override = -1;    // -1 = around target model's LOFO-optimal depth
  int layer_end_override = -1;
  bool refine_exact_on_load = false;
  bool apply_if_loaded = true;
};

struct PortPinsResult {
  bool ok = true;
  std::string error;
  struct ModelPortSummary {
    std::string model_id;
    int ported_count = 0;
    bool applied_live = false;
    std::vector<SculptLockSpec> locks;
  };
  std::vector<ModelPortSummary> targets;
};

// Native binary I/O (100% C++, zero Python)
XbrnV1Pack load_xbrn_v1(const std::filesystem::path& path);
void save_xbrn_v1(const XbrnV1Pack& pack, const std::filesystem::path& path);

XbrnV2Bundle load_xbrn_v2(const std::filesystem::path& path);
void save_xbrn_v2(const XbrnV2Bundle& bundle, const std::filesystem::path& path);

}  // namespace autobrane
