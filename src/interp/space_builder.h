#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace autobrane {

struct SpaceBuildConfig {
  std::filesystem::path model_dir;
  std::filesystem::path output_path;
  std::string space_name;      // e.g. "unit(lm_head.weight) -> PCA64 -> UMAP (cosine)"
  int device_id = -1;          // -1 = auto (GPU if >= 512 MiB free on SM>=80, else multi-core CPU)
  int pca_dim = 64;            // Principal subspace dimension (capped at min(V-1, H))
  int k_nn = 30;               // Exact nearest neighbors stored per token (30 for SSPC v1)
  int num_regions = 64;        // Spherical k-means semantic regions
  int umap_epochs = 120;       // SGD manifold optimization epochs
  uint32_t seed = 42;
};

struct SpaceBuildStats {
  uint32_t vocab_size = 0;
  uint32_t hidden_dim = 0;
  uint32_t pca_dim = 0;
  uint32_t num_regions = 0;
  std::string source_tensor;
  bool used_gpu = false;
  double elapsed_ms = 0.0;
  std::filesystem::path output_path;
};

using SpaceProgressCb = std::function<void(double progress, const std::string& stage)>;

// Builds an SSPC v1 binary vocabulary space pack directly from a checkpoint directory
// (safetensors BF16/FP16/FP32 or groupwise INT4 lm_head/embed_tokens + tokenizer.json / tekken.json).
SpaceBuildStats build_space_pack(const SpaceBuildConfig& cfg,
                                 SpaceProgressCb progress = nullptr,
                                 std::atomic<bool>* cancel = nullptr);

// Builds an SSPC v1 binary vocabulary space pack from an in-memory FP32 matrix W [V * H] and token strings.
// Useful for unit tests and custom embedding projections.
SpaceBuildStats build_space_pack_from_matrix(const std::vector<float>& weights_vh,
                                             uint32_t vocab_size, uint32_t hidden_dim,
                                             const std::vector<std::string>& tokens,
                                             const SpaceBuildConfig& cfg,
                                             SpaceProgressCb progress = nullptr,
                                             std::atomic<bool>* cancel = nullptr);

}  // namespace autobrane
