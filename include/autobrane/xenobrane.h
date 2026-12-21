#pragma once

#include "autobrane/mechinterp.h"

#include <cstdint>
#include <filesystem>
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
  std::vector<int32_t> tap_blocks;
  std::vector<std::string> tap_labels;
  std::vector<float> probe_cos;     // [nTaps]
  std::vector<float> mu_x;          // [nTaps * H]
  std::vector<float> w_pk;          // [nTaps * H * K]
  std::vector<float> w_pk_pinv;     // [nTaps * K * H] ridge pseudoinverse (lambda = 1e-3)
  std::vector<float> mu_t;          // [nTaps * K]
  std::vector<float> u_aligned;     // [C * K] aligned model concept coordinates in shared Xenobrane space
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
  std::vector<XenobraneMemberModel> members;
  std::vector<float> mnn25_matrix;  // [M * M] pairwise Mutual-25NN
  std::vector<float> cka_matrix;    // [M * M] pairwise Linear CKA
};

struct XenobraneBuildReq {
  std::string bundle_name;
  std::filesystem::path probe_json;
  std::vector<std::string> model_ids;
  int k_dim = 64;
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
};

struct ModelFlightTrace {
  std::string model_id;
  std::string display_name;
  std::string theme_hex;
  int num_tokens = 0;
  int num_taps = 0;
  std::vector<std::string> tap_labels;
  std::vector<std::string> token_texts;
  std::vector<float> z_proj;        // [num_tokens * num_taps * K] projected into shared Xenobrane space
  std::vector<float> top_concept_scores; // Summary resonance per token/depth
};

struct MultiModelFlightResult {
  std::string bundle_id;
  std::string prompt;
  int k_dim = 64;
  std::vector<ModelFlightTrace> traces;
};

struct XenobranePin {
  int concept_id = -1;
  std::string label;
  float delta_beta = 0.0f;          // > 0 raise/excite, < 0 lower/directional ablate
  std::vector<float> custom_z64;    // Optional arbitrary 64D shared-space direction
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
