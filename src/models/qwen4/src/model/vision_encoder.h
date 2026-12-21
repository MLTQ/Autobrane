// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#pragma once

// Native CUDA Qwen4-VL ViT vision encoder (model.visual.*):
//   - Dynamically detects ViT depth (e.g. 27 blocks in Qwen4-VL, or fewer in synthetic tests)
//     and output projection width (e.g. 2048 for 35B-A3B, 4096 for 27B, or synthetic H)
//   - Single contiguous BF16 GPU weight allocation + lazy scratch buffer
//   - Encodes [grid_h * grid_w, 1536] BF16 patches -> [(grid_h/2)*(grid_w/2), out_hidden] BF16
//   - 64 MiB GPU LRU embedding cache keyed by (content_hash, grid_h, grid_w)

#include "core/arena.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace qwunner::model {

struct VisionBlockWeights {
  const __nv_bfloat16* norm1_w = nullptr;  // [1152]
  const __nv_bfloat16* norm1_b = nullptr;  // [1152]
  const __nv_bfloat16* qkv_w = nullptr;    // [3456, 1152]
  const __nv_bfloat16* qkv_b = nullptr;    // [3456]
  const __nv_bfloat16* proj_w = nullptr;   // [1152, 1152]
  const __nv_bfloat16* proj_b = nullptr;   // [1152]
  const __nv_bfloat16* norm2_w = nullptr;  // [1152]
  const __nv_bfloat16* norm2_b = nullptr;  // [1152]
  const __nv_bfloat16* fc1_w = nullptr;    // [4304, 1152]
  const __nv_bfloat16* fc1_b = nullptr;    // [4304]
  const __nv_bfloat16* fc2_w = nullptr;    // [1152, 4304]
  const __nv_bfloat16* fc2_b = nullptr;    // [1152]
};

class VisionEncoder {
 public:
  // Loads model.visual.* BF16 weights from `sf` if present; returns nullptr for text-only
  // checkpoints. `out_hidden` is the language model's hidden size (e.g. 2048 or 4096).
  static std::unique_ptr<VisionEncoder> try_load(const SafetensorsModel& sf,
                                                 std::int32_t out_hidden, cudaStream_t stream);

  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  // Encodes one image's host BF16 patches [grid_h * grid_w, 1536] into device BF16
  // embeddings [(grid_h/2) * (grid_w/2), out_hidden] at `out_dev`. When `content_hash != 0`,
  // caches the resulting embeddings in a bounded 64 MiB GPU LRU cache.
  void encode_image(const std::uint16_t* patches_bf16_host, std::int32_t grid_h,
                    std::int32_t grid_w, __nv_bfloat16* out_dev, cudaStream_t stream,
                    std::uint64_t content_hash = 0);

  [[nodiscard]] std::int32_t depth() const noexcept {
    return static_cast<std::int32_t>(blocks_.size());
  }
  [[nodiscard]] std::int32_t out_hidden() const noexcept { return out_hidden_; }
  [[nodiscard]] std::size_t vram_bytes() const noexcept { return weights_buf_.bytes; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_buf_.bytes; }

 private:
  VisionEncoder() = default;
  void ensure_scratch(std::int32_t max_patches);

  std::int32_t out_hidden_ = 2048;
  DeviceBuffer weights_buf_;
  const __nv_bfloat16* patch_proj_w_ = nullptr;   // [1152, 1536]
  const __nv_bfloat16* patch_proj_b_ = nullptr;   // [1152]
  const __nv_bfloat16* pos_embed_w_ = nullptr;    // [2304, 1152]
  std::vector<VisionBlockWeights> blocks_;
  const __nv_bfloat16* merger_norm_w_ = nullptr;  // [1152]
  const __nv_bfloat16* merger_norm_b_ = nullptr;  // [1152]
  const __nv_bfloat16* merger_fc1_w_ = nullptr;   // [4608, 4608]
  const __nv_bfloat16* merger_fc1_b_ = nullptr;   // [4608]
  const __nv_bfloat16* merger_fc2_w_ = nullptr;   // [out_hidden, 4608]
  const __nv_bfloat16* merger_fc2_b_ = nullptr;   // [out_hidden]

  kernels::VisionCublas cublas_;
  DeviceBuffer cublas_ws_;
  DeviceBuffer scratch_buf_;
  std::int32_t scratch_cap_patches_ = 0;

  __nv_bfloat16* ws_patches_ = nullptr;  // [N, 1536]
  __nv_bfloat16* ws_x_ = nullptr;        // [N, 1152]
  __nv_bfloat16* ws_norm_ = nullptr;     // [N, 1152]
  __nv_bfloat16* ws_qkv_ = nullptr;      // [N, 4304] (aliases qkv [N, 3456], mlp_fc1, merger_fc1)
  __nv_bfloat16* ws_q_ = nullptr;        // [16, N, 72]
  __nv_bfloat16* ws_k_ = nullptr;        // [16, N, 72]
  __nv_bfloat16* ws_v_ = nullptr;        // [16, N, 72]
  __nv_bfloat16* ws_tmp_ = nullptr;      // [N, 1152]

  struct EmbedCacheKey {
    std::uint64_t hash = 0;
    std::int32_t grid_h = 0;
    std::int32_t grid_w = 0;
    bool operator==(const EmbedCacheKey& o) const noexcept {
      return hash == o.hash && grid_h == o.grid_h && grid_w == o.grid_w;
    }
  };
  struct EmbedCacheKeyHash {
    std::size_t operator()(const EmbedCacheKey& k) const noexcept {
      return static_cast<std::size_t>(k.hash ^ (std::uint64_t(k.grid_h) << 32) ^
                                      std::uint64_t(k.grid_w));
    }
  };
  struct EmbedCacheEntry {
    EmbedCacheKey key;
    DeviceBuffer buf;
  };
  static constexpr std::size_t kEmbedCacheMaxBytes = 64ULL << 20;
  static constexpr std::size_t kEmbedCacheMaxEntries = 16;
  std::list<EmbedCacheEntry> embed_lru_;
  std::unordered_map<EmbedCacheKey, std::list<EmbedCacheEntry>::iterator, EmbedCacheKeyHash>
      embed_index_;
  std::size_t embed_cache_bytes_ = 0;
};

}  // namespace qwunner::model
