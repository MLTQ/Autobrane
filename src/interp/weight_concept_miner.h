#pragma once

#include "autobrane/backend.h"
#include "autobrane/xenobrane.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace autobrane {

struct WeightMineConfig {
  std::filesystem::path model_dir;
  std::filesystem::path output_path;
  std::string model_id;
  std::string display_name;
  int target_concepts = 8192;          // Target unique native concepts in [512, 24576]
  int k_dim = 256;                     // Principal subspace dimension
  int num_domains = 16;                // Emergent spherical k-means domains
  int device_id = 0;                   // Primary CUDA GPU index
  float dedup_cos_thresh = 0.78f;      // Max cosine between accepted native directions
  float layer_frac_start = 0.18f;      // Skip raw input embedding / early syntax layers
  float layer_frac_end = 0.90f;        // Skip final pure-unembedding layers
  bool include_shared_mlp = true;      // Dense mlp.down_proj or MoE shared_expert.down_proj
  bool include_moe_routers = true;     // MoE mlp.gate.weight topic receptor rows
  bool include_moe_experts = true;     // Sample salient MoE specialist down_proj columns (BF16/NVFP4)
  int max_raw_candidates = 60000;      // Cap raw mined pool before GPU cosine dedup
  float contrastive_alpha = 0.72f;     // Super-SelfIE contrastive hub-stripping strength
  float xi_confidence_thresh = 0.16f;  // Below this => tagged as Native Non-Verbal ξ
};

struct MinedWeightDirection {
  int layer = 0;
  int unit_idx = 0;
  std::string source_kind;  // "shared_mlp" | "dense_mlp" | "moe_router" | "moe_expert"
  float raw_norm = 0.0f;
  float saliency = 0.0f;
};

struct WeightMineResult {
  bool ok = false;
  std::string error;
  std::filesystem::path output_path;
  int raw_candidates = 0;
  int unique_concepts = 0;
  int hidden_xi_count = 0;
  int verbal_count = 0;
  int num_domains = 0;
  int k_dim = 0;
  int hidden_dim = 0;
  float mean_layout_fidelity = 0.0f;
  float variance_captured = 0.0f;
  float effective_rank = 0.0f;
  double mine_ms = 0.0;
  double dedup_ms = 0.0;
  double label_ms = 0.0;
  double pack_ms = 0.0;
  double total_ms = 0.0;
  std::vector<std::string> sample_labels;
  std::vector<std::string> domain_names;
};

using WeightMineProgressCb = std::function<void(double progress, const std::string& stage)>;

// Stage 1 Native Exhaustive Concept Extractor:
// Mines model-native concept directions directly from checkpoint MLP/MoE weights (BF16/FP16/FP32/NVFP4),
// deduplicates them via GPU cuBLAS cosine clustering, auto-labels all concepts via batched GPU
// SuperSelfIE (tagging low-vocab weight concepts as Native Non-Verbal ξ), and emits a drop-in
// XBRN v1 Autobrane pack with zero dependency on external 10K Wikipedia lists.
class WeightConceptMiner {
 public:
  // Mines raw residual-stream write/read directions from safetensors shards in `cfg.model_dir`.
  // Returns unit-normalized FP32 matrix [N_raw * hidden_dim] and per-direction metadata.
  static void extract_raw_weight_directions(
      const WeightMineConfig& cfg,
      int expected_hidden_dim,
      int num_layers,
      std::vector<float>& out_vectors,
      std::vector<MinedWeightDirection>& out_meta,
      int& out_hidden_dim,
      WeightMineProgressCb progress = nullptr);

  // GPU cuBLAS chunked cosine deduplication selecting up to `target_concepts` maximally distinct
  // directions sorted by saliency.
  static std::vector<int> deduplicate_directions_gpu(
      const float* vectors_nh,
      const std::vector<MinedWeightDirection>& meta,
      int N, int H,
      int target_concepts,
      float dedup_cos_thresh,
      int device_id);

  // Full end-to-end zero-corpus weight mining -> SuperSelfIE auto-labeling -> XBRN v1 pack build.
  static WeightMineResult mine_and_build_pack(
      ModelBackend& backend,
      const WeightMineConfig& cfg,
      WeightMineProgressCb progress = nullptr);
};

}  // namespace autobrane
