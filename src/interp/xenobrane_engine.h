#pragma once

#include "autobrane/xenobrane.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace autobrane {

struct ModelConceptActivations {
  std::string model_id;
  std::string display_name;
  std::string theme_hex;
  int hidden_dim = 0;
  std::vector<int32_t> tap_blocks;
  std::vector<std::string> tap_labels;
  // [num_taps, concept_count, hidden_dim] row-major FP32.
  // For multi-role operational probe banks, holds the pooled operational centroid (edit+generate);
  // for legacy static banks, holds the single-prompt anchor activations.
  std::vector<float> h_layers;
  // Optional 3-role operational fibers [num_taps, concept_count, hidden_dim] row-major FP32
  std::vector<float> h_define_layers;
  std::vector<float> h_edit_layers;
  std::vector<float> h_generate_layers;

  bool has_operational_fibers() const {
    return !h_define_layers.empty() && (!h_edit_layers.empty() || !h_generate_layers.empty());
  }
};

struct PlatosKeyFit {
  std::vector<float> mu_x;      // [H]
  std::vector<float> w_pk;      // [H * K] row-major
  std::vector<float> w_pk_pinv; // [K * H] row-major ridge pseudoinverse (lambda = 1e-3)
  std::vector<float> mu_t;      // [K]
  float mean_cos = 0.0f;
};

struct BraneProjection {
  std::vector<float> z_unit;
  float out_of_brane_ratio = 0.0f;
  float brane_explained_var = 0.0f;
};

// Native C++/CUDA/cuBLAS/cuSOLVER Xenobrane mathematics (zero Python).
class XenobraneMath {
 public:
  explicit XenobraneMath(int device_id = 0);

  // Resolves k_dim: 0 -> auto (256 if concept_count >= 5000 else 64), explicit > 0 clamped to [8, 1024],
  // and bounded by max(1, concept_count - 1).
  static int resolve_k_dim(int requested_k, int concept_count);

  // Computes row-unit-normalized, centered, re-normalized embeddings U [N, D] (FP64).
  static std::vector<double> centered_unit_rows(const float* h_f32, int N, int D);
  static std::vector<double> centered_unit_rows_f64(const double* h_f64, int N, int D);

  // Top-K principal components Z [N, K] (Frobenius-normalized to sqrt(N)) using GPU cuBLAS + cuSOLVER.
  // Optionally captures exact fraction of centered-unit variance in top-K PCs and covariance effective rank.
  std::vector<double> top_k_pcs(const float* h_f32, int N, int D, int K,
                                float* out_variance_captured = nullptr,
                                float* out_effective_rank = nullptr) const;

  // Dual-Gram Linear CKA between U1 [N, D1] and U2 [N, D2] on GPU.
  double linear_cka(const double* u1, int N, int D1, const double* u2, int D2) const;

  // Mutual k-Nearest Neighbors overlap (default k=25) between unit-row U1 and U2.
  double mutual_knn(const double* u1, int N, int D1, const double* u2, int D2, int k = 25) const;

  // Exact Orthogonal Procrustes R [K, K] minimizing ||A R - B||_F via cuSOLVER SVD.
  std::vector<double> orthogonal_procrustes(const double* A, const double* B, int N, int K) const;

  // Iterative Generalized Orthogonal Procrustes consensus across M families Z_m [N, K].
  void generalized_procrustes(const std::vector<std::vector<double>>& z_list, int N, int K,
                              int n_iters, std::vector<double>& out_consensus,
                              std::vector<std::vector<double>>& out_aligned) const;

  // Closed-form Plato's Key linear operator H_src [N, H] -> Z_tgt [N, K] + ridge pseudoinverse W_PK^+.
  PlatosKeyFit fit_platos_key(const float* h_src, int N, int H, const double* z_tgt, int K,
                              double ridge_lambda = 1e-3) const;

  // Tangent-plane spherical whitening from K-D consensus U_xeno -> (lon, lat, canopy_h).
  static void compute_spherical_map(const float* u_xeno, int C, int K, std::vector<float>& out_lon,
                                    std::vector<float>& out_lat, std::vector<float>& out_canopy);

  // GPU-accelerated per-point k-NN (strict) and 10*k-NN (wide) spherical layout fidelity in [0, 1].
  void compute_layout_fidelity(const float* u_xeno, int C, int K, const float* lon,
                               const float* lat, std::vector<float>& out_fid,
                               std::vector<float>& out_fid_wide, int k_nn = 15) const;

  // Computes label-free per-concept and per-member Operational Sheafbrane Mating Honesty
  // (Anti-Echo Lift, Within-Domain Relational Triangle Invariance, Sheaf Gluing Consistency,
  // LOFO Operational Xenobrane Alignment, and Spherical Sheaf-Predicted Ghost coordinates).
  static void compute_sheaf_mating_honesty(const std::vector<ConceptMeta>& concepts,
                                           const std::vector<ModelConceptActivations>& models,
                                           const std::vector<int>& opt_idx,
                                           XbrnV2Bundle& bundle);

  // Full native multi-model Xenobrane consensus builder (2-pass LOFO + Procrustes + W_PK + W_PK^+).
  XbrnV2Bundle build_consensus(const std::string& bundle_id, const std::string& name,
                               const std::string& probe_bank_name,
                               const std::vector<DomainMeta>& domains,
                               const std::vector<ConceptMeta>& concepts,
                               const std::vector<ModelConceptActivations>& models,
                               int k_dim = 0, int procrustes_iters = 10,
                               std::function<void(double, const std::string&)> progress = nullptr) const;

  // Extracts a single-model XBRN v1 Autobrane pack from an XBRN v2 bundle member.
  static XbrnV1Pack extract_v1_pack(const XbrnV2Bundle& bundle, int member_index);

  // Projects a single residual vector h [H] through member's Plato's Key at depth `d`
  // -> unit z [K], exact orthogonal out-of-brane energy ratio, and explained variance fraction.
  static BraneProjection project_residual_full(const XenobraneMemberModel& member, int depth_idx,
                                               const float* h_f32, int K);

  // Projects a single residual vector h [H] through a single-model XBRN v1 Autobrane pack at depth `d`.
  static BraneProjection project_residual_full(const XbrnV1Pack& pack, int depth_idx,
                                               const float* h_f32);

  // Projects a single residual vector h [H] through member's Plato's Key at depth `d` -> unit z [K].
  static std::vector<float> project_residual(const XenobraneMemberModel& member, int depth_idx,
                                             const float* h_f32, int K);

  // Lifts a shared Xenobrane pin into a target model's H-dimensional unit SculptLockSpec via W_PK^+.
  static SculptLockSpec lift_pin_to_model(const XbrnV2Bundle& bundle,
                                          const XenobraneMemberModel& member,
                                          const XenobranePin& pin,
                                          int layer_start_override = -1,
                                          int layer_end_override = -1,
                                          bool refine_exact_on_load = false);

 private:
  int device_id_ = 0;
};

// Loads probe banks (full_human_knowledge_1000.json, full_human_knowledge_10000.json, xenosystem_1000_concepts.json).
void load_probe_bank_json(const std::filesystem::path& path, int max_concepts,
                          std::vector<DomainMeta>& out_domains,
                          std::vector<ConceptMeta>& out_concepts);

}  // namespace autobrane
