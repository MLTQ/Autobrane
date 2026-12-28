#pragma once

#include "autobrane/backend.h"
#include "autobrane/mechinterp.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace autobrane {

struct BasinDedupResult {
  int num_positions = 0;
  int num_basins = 0;
  int hidden_dim = 0;
  std::vector<int> pos_to_basin;         // [N] -> basin index in [0..M-1]
  std::vector<int> basin_first_pos;      // [M] representative source position index
  std::vector<float> basin_vectors;      // [M * H] unit-normalized FP32 basin representatives
  std::vector<float> basin_saliency;     // [M] 1 - cos(rep_m, batch_centroid)
};

struct ContrastiveRowTopK {
  float entropy = 0.0f;
  float max_adj_logit = 0.0f;
  float logsumexp = 0.0f;
  std::vector<int32_t> token_ids;
  std::vector<float> probs;
  std::vector<float> raw_logits;
  std::vector<float> adj_logits;
};

// Native C++20 / CUDA / AVX2 SIMD Super-SelfIE Engine.
// Hyper-fast multi-position concept extraction directly from brane coordinates or raw residuals
// with zero dependency on static 10K concept dictionaries.
class SuperSelfIEEngine {
 public:
  // SIMD/GPU batch lift of N brane coordinates z_coords [N, K] through W_PK^+ [K, H] into unit
  // H-dimensional residual vectors [N, H]:
  //   h_i = normalize( (1 - ctx_blend) * normalize(mu_x + (z_i - mu_t) @ W_PK^+) + ctx_blend * ctx )
  static std::vector<float> lift_brane_coords_simd(
      const float* z_coords, int N, int K, int H,
      const float* mu_t, const float* w_pk_pinv, const float* mu_x,
      const float* ctx_residual = nullptr, float ctx_blend = 0.0f,
      int device_id = 0);

  // SIMD L2-normalization, optional batch-centroid mean peeling, and pairwise cosine basin
  // deduplication collapsing N positions into M <= N unique semantic basins.
  static BasinDedupResult deduplicate_basins(
      const float* residuals, int N, int H,
      float dedup_cos_thresh = 0.94f,
      bool subtract_batch_mean = false,
      float mean_peel_weight = 0.65f);

  // GPU-accelerated (CUDA block-per-row warp reduction + AVX2 CPU fallback) contrastive
  // hub-stripping and parallel top-K extraction across an [M, V] logit matrix:
  //   adj[m, v] = logits[m, v] - alpha * mean_m(logits[m, v])
  static std::vector<ContrastiveRowTopK> extract_contrastive_topk(
      const float* logits, int M, int V,
      float contrastive_alpha = 0.70f,
      int raw_k = 32,
      int device_id = 0);

  // Cleans, filters, and merges lexical surface variants (case / leading space) into crisp
  // human-readable concept tokens and a concise label.
  static void build_concept_readout(
      const ContrastiveRowTopK& row,
      const std::function<std::string(int32_t)>& decode_token,
      int top_k,
      std::string& out_label,
      float& out_confidence,
      std::vector<SuperSelfIEToken>& out_tokens);

  // Full end-to-end SIMD Super-SelfIE execution against any loaded ModelBackend.
  // Works universally across all 8 Autobrane model families (single batched lm_head GEMM +
  // contrastive hub-stripping + optional single-lock prefix-cached Patchscopes verbalization).
  static SuperSelfIEResult run(ModelBackend& backend, const SuperSelfIEReq& req, int device_id = 0);
};

}  // namespace autobrane
