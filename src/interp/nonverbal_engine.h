#pragma once

#include "autobrane/concept_library.h"

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace autobrane {

struct NnlsResult {
  std::vector<float> coeffs;     // [K] non-negative verbal coefficients c >= 0
  std::vector<float> verbal;     // [H] A^T c
  std::vector<float> remainder;  // [H] z - verbal
};

struct PrivilegedDimsResult {
  std::vector<PrivilegedDimInfo> dims;  // Sorted by energy_share descending
  std::vector<int> indices;             // Sorted ascending dim indices
  double median_energy = 0.0;
  double total_energy = 0.0;
};

struct VectorDecompResult {
  float verbal_share = 0.0f;
  float sink_share = 0.0f;
  float known_atom_share = 0.0f;
  float unexplained_share = 0.0f;
  std::vector<float> verbal;          // [H]
  std::vector<float> r0_after_verbal; // [H] remainder before sink zeroing
  std::vector<float> r1_after_sink;   // [H] remainder after sink zeroing
  std::vector<float> r_unexplained;   // [H] residual unexplained by known atoms
  std::vector<std::pair<std::string, float>> top_atoms;      // (atom_id, activation)
  std::vector<std::pair<int, float>> top_atom_indices;       // (lib_idx, activation)
};

struct HarvestConfig {
  int max_new_atoms = 16;
  int min_cluster_size = 4;
  float min_cohesion_cos = 0.45f;
  float seed_cos_thresh = 0.45f;
  float merge_cos_thresh = 0.80f;
  int kmeans_iters = 5;
  float fire_cos_thresh = 0.35f;
  float machinery_freq_thresh = 0.15f;
  float machinery_specificity_thresh = 0.35f;
  int device_id = 0;  // < 0 forces CPU path
};

struct HarvestedAtomCandidate {
  std::vector<float> direction;  // Unit vector [H]
  ConceptStatus status = ConceptStatus::Candidate;
  int cluster_size = 0;
  int firing_count = 0;
  float firing_freq = 0.0f;
  float intra_cluster_cos = 0.0f;
  float context_specificity = 1.0f;
  float mean_unexplained_energy = 0.0f;
  std::vector<std::pair<int, float>> member_activations;  // (pool_idx, activation) sorted desc
  std::vector<int> silent_indices;                        // pool_idx with cos < 0.10
};

// Native C++20/CUDA Non-Verbal Remainder Decomposition & Online Spherical Atom Discovery Engine.
// Ported from the Lens research methodology with zero Python and zero 64D bottleneck.
class NonverbalEngine {
 public:
  // Active-set NNLS solver matching Lens/scripts/train_atoms.py:
  //   min_{c >= 0} ||z - A^T c||_2^2
  // via iterative normal equations G = A A^T, b = A z with ridge = ridge_rel * mean(diag(G)).
  // `A` is row-major [K, H] (unit or unnormalized).
  static NnlsResult nnls_verbal_projection(std::span<const float> z, const float* A, int K, int H,
                                           int max_iters = 10, float ridge_rel = 1e-4f);

  // GPU-accelerated batched active-set NNLS over N vectors `Z [N, H]` and bases `A_batch [N, K, H]`.
  static std::vector<NnlsResult> nnls_verbal_projection_batch(const float* Z, const float* A_batch,
                                                              int N, int K, int H,
                                                              int max_iters = 10,
                                                              float ridge_rel = 1e-4f,
                                                              int device_id = 0);

  // Automatic privileged / sink coordinate detector over remainder batch `R [N, H]`.
  // Computes E_d = (1/N) sum_i R_{i,d}^2 and flags dims with:
  //   E_d > median_thresh * median(E)  AND  E_d / sum(E) > min_energy_share.
  static PrivilegedDimsResult detect_privileged_dims(const float* R, int N, int H,
                                                     float median_thresh = 12.0f,
                                                     float min_energy_share = 0.015f,
                                                     int device_id = 0);

  // Same privileged coordinate detector directly from pre-accumulated per-coordinate energy E [H].
  static PrivilegedDimsResult detect_privileged_dims_from_energy(const double* coord_energy, int H,
                                                                 float median_thresh = 12.0f,
                                                                 float min_energy_share = 0.015f);

  // Exact 4-way energy split of z [H] into verbal / sink / known_atoms / unexplained:
  //   1. verbal = nnls(A, z), r0 = z - verbal
  //   2. zero priv_dims in r0 -> sink_share, leaving r1
  //   3. greedy non-negative orthogonal matching pursuit on lib_dirs [M, H] (up to max_active_atoms
  //      with cos > min_atom_cos) -> known_atom_share, top_atoms, r_unexplained.
  static VectorDecompResult decompose_vector(std::span<const float> z, const float* A, int K,
                                             std::span<const int> priv_dims,
                                             const float* lib_dirs, int M,
                                             const std::vector<std::string>& lib_atom_ids = {},
                                             int max_active_atoms = 8,
                                             float min_atom_cos = 0.20f);

  // Completes steps 2 & 3 of decompose_vector when NNLS (verbal, r0) was already computed.
  static VectorDecompResult finish_decompose_from_r0(
      std::span<const float> z, std::span<const float> verbal, std::span<const float> r0,
      std::span<const int> priv_dims, const float* lib_dirs, int M,
      const std::vector<std::string>& lib_atom_ids = {}, int max_active_atoms = 8,
      float min_atom_cos = 0.20f);

  // Online spherical atom harvester over pooled unexplained remainder vectors `R_pool [N, H]`.
  // Uses GPU/CPU cosine matrix + greedy spherical seeding + residual peeling + spherical k-means
  // refinement. Automatically flags broad low-specificity directions (>15% pool tokens) as Machinery.
  static std::vector<HarvestedAtomCandidate> harvest_atoms_from_pool(
      const float* R_pool, int N, int H, const float* existing_dirs, int M,
      const HarvestConfig& cfg = {}, std::span<const int> prompt_ids = {});

  // Exact Mann-Whitney U / AUROC in [0, 1] (with 0.5 credit for ties).
  static float compute_auroc(std::span<const float> pos_margins,
                             std::span<const float> neg_margins);

  // Research-grade autointerp falsification status classifier:
  //   Verified  iff heldout_auroc >= 0.78 && (heldout_auroc - shuffled_control_auroc) >= 0.18
  //   Xeno      iff firing_count >= 6 && heldout_auroc < 0.62
  //   Candidate otherwise.
  static ConceptStatus classify_autointerp_status(int firing_count, float heldout_auroc,
                                                  float shuffled_control_auroc);

  // Builds a deterministic matched-norm random vector orthogonal to `direction`.
  static std::vector<float> make_matched_orthogonal_control(std::span<const float> direction,
                                                            uint64_t seed);
};

}  // namespace autobrane
