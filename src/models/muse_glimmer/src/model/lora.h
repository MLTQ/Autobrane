#pragma once

// Runtime PEFT LoRA adapter engine for Meta Muse Glimmer 1.5 (Mask).
//   - Applies exact FP32-accumulated BF16 low-rank deltas (B @ (A @ x)) on top of W4A8 MMA
//     (INT4_FRAC_Q4) or legacy BF16/NVFP4 attention projections without re-quantizing weights.
//   - Fixed-address device scale pointer (`d_scale_`) makes decode/verify/single-graph rounds
//     100% CUDA-graph safe: live scale changes (e.g. 0.0x base <-> 1.0x Thinkingless) require
//     zero graph recapture and zero base-weight reloads.
//   - Zero GPU launches on layers without an adapter (and zero when unloaded).

#include "kernels/quant/w4a8_mma.h"
#include "mask/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mask {

struct LoraInfo {
  bool loaded = false;
  bool active = false;  // loaded && |scale| > 1e-6
  std::string path;
  std::string name;
  std::string base_model;
  std::string mode = "runtime";
  std::string dtype = "bf16";
  int rank = 0;
  float alpha = 0.0f;
  float peft_scaling = 1.0f;
  float scale = 1.0f;
  int num_attn_adapters = 0;
  int num_moe_adapters = 0;
  std::size_t vram_bytes = 0;
  double load_ms = 0.0;
  bool live_scale_supported = true;
  std::string error;
};

struct LoraPair {
  const __nv_bfloat16* A = nullptr;  // [rank, in_dim] row-major on GPU
  const __nv_bfloat16* B = nullptr;  // [out_dim, rank] row-major on GPU
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float peft_scale = 1.0f;

  bool valid() const noexcept {
    return A != nullptr && B != nullptr && rank > 0 && in_dim > 0 && out_dim > 0;
  }
};

struct LayerLora {
  LoraPair q_proj;
  LoraPair k_proj;
  LoraPair v_proj;
  LoraPair gate_proj;
  LoraPair o_proj;

  bool has_qkvg() const noexcept {
    return q_proj.valid() || k_proj.valid() || v_proj.valid() || gate_proj.valid();
  }
  bool has_o() const noexcept { return o_proj.valid(); }
};

class MaskLoraRuntime {
 public:
  MaskLoraRuntime(const TextConfig& tc, const std::filesystem::path& path, float scale,
                  int max_tok, cudaStream_t stream);
  ~MaskLoraRuntime();

  MaskLoraRuntime(const MaskLoraRuntime&) = delete;
  MaskLoraRuntime& operator=(const MaskLoraRuntime&) = delete;

  // Live scale update on `stream` (1-thread kernel write to fixed `d_scale_`; zero graph recapture).
  void set_scale(float scale, cudaStream_t stream);
  float scale() const noexcept { return info_.scale; }
  bool is_active() const noexcept { return info_.active; }
  const LoraInfo& info() const noexcept { return info_; }
  const LayerLora& layer(int l) const noexcept { return layers_[static_cast<std::size_t>(l)]; }
  bool valid_layer(int l) const noexcept {
    return l >= 0 && static_cast<std::size_t>(l) < layers_.size();
  }

  // W4A8 / W4A16 MMA path hooks: read fragment-ordered ActQuantBufs directly and accumulate into
  // segment 0 of split-K FP32 output buffers (exact for any split >= 1).
  void apply_qkvg_from_act(int layer_idx, const kernels::ActQuantBufs& act, bool act16, int T,
                           float* y_qkvg, int out_row_stride, int q_dim, int kv_dim,
                           cudaStream_t stream);
  void apply_o_from_act(int layer_idx, const kernels::ActQuantBufs& act, bool act16, int T,
                        float* y_o, int out_row_stride, cudaStream_t stream);

  // Legacy BF16 path hooks (NVFP4 / BF16 checkpoints): accumulate into BF16 outputs.
  void apply_pair_bf16(const LoraPair& pair, const __nv_bfloat16* x, int T,
                       __nv_bfloat16* y, cudaStream_t stream);

  // Expose raw device pointers for unit testing / diagnostics.
  const float* device_scale_ptr() const noexcept { return d_scale_; }

 private:
  void apply_pair_from_act(const LoraPair& pair, const kernels::ActQuantBufs& act, bool act16,
                           int T, float* out, int out_row_stride, int out_col_offset,
                           cudaStream_t stream);

  LoraInfo info_;
  std::vector<LayerLora> layers_;
  std::vector<void*> allocs_;
  float* d_scale_ = nullptr;
  float* d_tmp_ = nullptr;  // [max_tok, max_rank] FP32 scratch
  int max_tok_ = 0;
  int max_rank_ = 0;
  int device_id_ = -1;
};

}  // namespace mask
