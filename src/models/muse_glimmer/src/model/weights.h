#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

#include "kernels/quant/quant.h"
#include "kernels/quant/w4a8_mma.h"
#include "mask/config.h"

namespace mask {

struct TextLayerWeights {
  const __nv_bfloat16* input_layernorm = nullptr;
  const __nv_bfloat16* post_attention_layernorm = nullptr;
  const __nv_bfloat16* pre_feedforward_layernorm = nullptr;
  const __nv_bfloat16* post_feedforward_layernorm = nullptr;

  // Legacy per-projection views (populated for NVFP4 / BF16 checkpoints)
  kernels::QuantMatrixView q_proj;
  kernels::QuantMatrixView k_proj;
  kernels::QuantMatrixView v_proj;
  kernels::QuantMatrixView gate_proj;  // Attention per-head sigmoid output gate
  kernels::QuantMatrixView o_proj;

  kernels::QuantMatrixView mlp_gate_proj;
  kernels::QuantMatrixView mlp_up_proj;
  kernels::QuantMatrixView mlp_down_proj;

  // Fused 16x256 MMA-tiled weights (populated for INT4 FRAC_Q4_256 checkpoints at load time!)
  kernels::PackedQ4MmaMatrix qkvg_mma;  // Stacked [q_proj, k_proj, v_proj, gate_proj] (4 -> 1 launch)
  kernels::PackedQ4MmaMatrix o_mma;
  kernels::PackedQ4MmaMatrix gu_mma;    // Stacked [mlp_gate_proj, mlp_up_proj] (2 -> 1 launch)
  kernels::PackedQ4MmaMatrix down_mma;
};

struct VisionLayerWeights {
  const __nv_bfloat16* norm1_w = nullptr;
  const __nv_bfloat16* norm1_b = nullptr;
  const __nv_bfloat16* norm2_w = nullptr;
  const __nv_bfloat16* norm2_b = nullptr;

  kernels::QuantMatrixView q_proj;
  kernels::QuantMatrixView k_proj;
  kernels::QuantMatrixView v_proj;
  kernels::QuantMatrixView proj;

  kernels::QuantMatrixView fc1;
  kernels::QuantMatrixView fc2;
};

struct VisionWeights {
  bool loaded = false;
  kernels::QuantMatrixView patch_embedding;
  const __nv_bfloat16* position_embedding_table = nullptr;  // [1024, 1536]
  const __nv_bfloat16* ln_pre_w = nullptr;
  const __nv_bfloat16* ln_pre_b = nullptr;
  const __nv_bfloat16* ln_post_w = nullptr;
  const __nv_bfloat16* ln_post_b = nullptr;
  std::vector<VisionLayerWeights> layers;  // 50 layers

  kernels::QuantMatrixView adapter_fc1;    // [4096, 6144]
  kernels::QuantMatrixView adapter_fc2;    // [4096, 4096]
  kernels::QuantMatrixView projection;     // [6656, 4096]
};

struct DFlash2LayerWeights {
  const __nv_bfloat16* input_layernorm = nullptr;
  const __nv_bfloat16* post_attention_layernorm = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;

  const __nv_bfloat16* attn_conv_base = nullptr;  // [2, 2, H]
  kernels::QuantMatrixView attn_conv_proj;        // [1664, H] BF16
  const __nv_bfloat16* mlp_conv_base = nullptr;   // [2, 2, H]
  kernels::QuantMatrixView mlp_conv_proj;         // [1664, H] BF16

  // Legacy per-projection views (non-W4A8 fallback)
  kernels::QuantMatrixView q_proj;
  kernels::QuantMatrixView k_proj;
  kernels::QuantMatrixView v_proj;
  kernels::QuantMatrixView o_proj;

  kernels::QuantMatrixView mlp_gate_proj;
  kernels::QuantMatrixView mlp_up_proj;
  kernels::QuantMatrixView mlp_down_proj;

  // Fused 16x256 MMA-tiled weights (W4A16/W4A8 fast path; q_mma + kv_mma eliminates duplicate kv_all!)
  kernels::PackedQ4MmaMatrix q_mma;     // [q_proj]
  kernels::PackedQ4MmaMatrix kv_mma;    // Stacked [k_proj, v_proj] (shared for ctx + noise joint_kv!)
  kernels::PackedQ4MmaMatrix o_mma;
  kernels::PackedQ4MmaMatrix gu_mma;    // Stacked [mlp_gate_proj, mlp_up_proj] (paired SwiGLU!)
  kernels::PackedQ4MmaMatrix down_mma;
};

struct DFlash2Weights {
  bool loaded = false;
  bool w4a8_packed = false;
  kernels::QuantMatrixView fc;              // [H, num_captures * H]
  kernels::PackedQ4MmaMatrix fc_mma;

  const __nv_bfloat16* hidden_norm = nullptr;
  const __nv_bfloat16* final_norm = nullptr;
  std::vector<DFlash2LayerWeights> layers;  // 5 layers

  kernels::QuantMatrixView selector_hidden_proj;  // [256, H] BF16
  const __nv_bfloat16* pred_codebook = nullptr;   // [V, 256] BF16
  const __nv_bfloat16* succ_codebook = nullptr;   // [V, 256] BF16
};

// Owns all GPU & optional pinned-CPU weight allocations for Muse Glimmer 1.5.
class ModelWeights {
 public:
  ModelWeights() = default;
  ~ModelWeights();

  ModelWeights(const ModelWeights&) = delete;
  ModelWeights& operator=(const ModelWeights&) = delete;

  void load(const CheckpointManifest& manifest, bool embed_on_cpu, bool load_vision,
            bool load_assistant, int device_id);
  void release();

  bool embed_on_cpu() const noexcept { return embed_on_cpu_; }
  bool embed_gpu_accessible() const noexcept { return !embed_on_cpu_ || embed_dev_mapped_; }
  bool w4a8_packed() const noexcept { return w4a8_packed_; }
  const kernels::QuantMatrixView& embed_tokens() const noexcept { return embed_tokens_; }
  const kernels::QuantMatrixView& embed_tokens_gpu() const noexcept {
    return embed_dev_mapped_ ? embed_tokens_dev_ : embed_tokens_;
  }
  const kernels::QuantMatrixView& lm_head() const noexcept { return lm_head_; }
  const kernels::PackedQ4MmaMatrix& lm_head_mma() const noexcept { return lm_head_mma_; }
  const __nv_bfloat16* final_norm() const noexcept { return final_norm_; }
  const std::vector<TextLayerWeights>& layers() const noexcept { return layers_; }
  const VisionWeights& vision() const noexcept { return vision_; }
  const DFlash2Weights& dflash2() const noexcept { return dflash2_; }

  std::size_t gpu_bytes() const noexcept { return gpu_bytes_; }
  std::size_t host_bytes() const noexcept { return host_bytes_; }

 private:
  void* alloc_gpu(std::size_t bytes);
  void* alloc_host(std::size_t bytes);

  int device_id_ = 0;
  bool embed_on_cpu_ = true;
  bool embed_dev_mapped_ = false;
  bool w4a8_packed_ = false;
  std::vector<void*> gpu_allocs_;
  std::vector<void*> host_allocs_;
  std::size_t gpu_bytes_ = 0;
  std::size_t host_bytes_ = 0;

  kernels::QuantMatrixView embed_tokens_;
  kernels::QuantMatrixView embed_tokens_dev_;
  kernels::QuantMatrixView lm_head_;
  kernels::PackedQ4MmaMatrix lm_head_mma_;
  const __nv_bfloat16* final_norm_ = nullptr;
  std::vector<TextLayerWeights> layers_;
  VisionWeights vision_;
  DFlash2Weights dflash2_;
};

}  // namespace mask
