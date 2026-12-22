// Inkling-2 PEFT LoRA adapter engine: supports both
//   1. Unmerged runtime FP8/BF16 LoRA side-branch (exact deltas, live scale slider without graph recapture,
//      hot-swap without reloading base weights), and
//   2. Load-time GPU merge into dense (BF16/FP8) and routed MoE experts (NVFP4/MXFP8) with 0 B extra steady VRAM.
#pragma once

#include "kernels/prefill/prefill.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ingine::model {

enum class LoraMode : int {
  Runtime = 0,
  Merge = 1,
};

enum class LoraStorage : int {
  Auto = 0,  // Dense & shared MoE tensors in BF16; per-expert MoE tensors in per-row FP8 E4M3
  FP8 = 1,   // All runtime LoRA tensors in per-row FP8 E4M3
  BF16 = 2,  // All runtime LoRA tensors in BF16
};

struct LoraControl {
  std::filesystem::path path;  // Directory with adapter_config.json + adapter_model.safetensors, or .safetensors file
  float scale = 1.0f;          // User multiplier on top of PEFT alpha/r (0.0 => base model bypass)
  LoraMode mode = LoraMode::Runtime;
  LoraStorage storage = LoraStorage::Auto;
};

struct LoraInfo {
  bool loaded = false;
  bool active = false;  // loaded && |scale| > 1e-6
  std::string path;
  std::string name;
  std::string base_model;
  LoraMode mode = LoraMode::Runtime;
  LoraStorage storage = LoraStorage::Auto;
  int rank = 0;
  float alpha = 0.0f;
  float peft_scaling = 1.0f;
  float scale = 1.0f;
  int num_attn_adapters = 0;
  int num_moe_adapters = 0;
  std::size_t vram_bytes = 0;
  double load_ms = 0.0;
  bool live_scale_supported = false;
  std::string error;
};

struct LoraMatView {
  const void* data = nullptr;    // BF16 or FP8_E4M3FN [experts, rows, cols]
  const float* scale = nullptr;  // FP32 [experts * rows] when FP8, nullptr when BF16
  int experts = 0;
  int rows = 0;
  int cols = 0;

  bool fp8() const noexcept { return scale != nullptr; }
  bool valid() const noexcept { return data != nullptr && experts > 0 && rows > 0 && cols > 0; }
};

struct LoraPair {
  LoraMatView A;  // [Ea, rank, K]
  LoraMatView B;  // [Eb, N, rank]
  int rank = 0;
  float peft_scale = 1.0f;

  bool valid() const noexcept { return A.valid() && B.valid() && rank > 0; }
};

struct LayerLora {
  std::array<LoraPair, NUM_SEGS> proj{};
  bool has_any_proj = false;
  LoraPair wo;
  LoraPair router;
  LoraPair w1;  // MoE gate (interleaved even rows 2*i of w13)
  LoraPair w3;  // MoE up   (interleaved odd  rows 2*i+1 of w13)
  LoraPair w2;  // MoE down

  bool has_moe_up() const noexcept { return w1.valid() || w3.valid(); }
  bool has_moe_down() const noexcept { return w2.valid(); }
};

// Runtime unmerged LoRA state attached to State::lora (all decode buffers fixed-address -> CUDA-graph safe).
class LoraRuntime {
 public:
  LoraRuntime(const LoraControl& ctrl, cudaStream_t stream);
  ~LoraRuntime();
  LoraRuntime(const LoraRuntime&) = delete;
  LoraRuntime& operator=(const LoraRuntime&) = delete;

  // Live scale update (<0.05 ms GPU 4-byte copy; zero CUDA-graph recapture required).
  void set_scale(float scale, cudaStream_t stream);
  float scale() const noexcept { return info_.scale; }
  bool is_active() const noexcept { return info_.loaded && std::abs(info_.scale) > 1e-6f; }
  const LoraInfo& info() const noexcept { return info_; }
  const LayerLora& layer(int l) const noexcept { return layers_[l]; }
  int max_rank() const noexcept { return max_rank_; }

  // ---- Decode hooks (CUDA-graph capturable: zero allocs, zero host syncs; reads live *d_user_scale on device)
  void apply_proj_decode(int l, const __nv_bfloat16* xin, int M, bool full, bool msgs, float* proj_out, int R,
                         cudaStream_t stream) const;
  // Returns fixed device buffer float[M, H] (written with 0.f when *d_user_scale == 0), or nullptr if wo unadapted.
  const float* compute_wo_decode(int l, const __nv_bfloat16* attn_out, int M, cudaStream_t stream) const;
  // Returns fixed device buffer float[M, 128] or nullptr if router unadapted.
  const float* compute_router_decode(int l, const __nv_bfloat16* xm, int M, cudaStream_t stream) const;
  // Returns fixed device buffer float[M, 8, 2 * INTER] (interleaved gate, up) or nullptr if w1/w3 unadapted.
  const float* compute_moe_up_decode(int l, const __nv_bfloat16* xm, const int* idx, int M,
                                     cudaStream_t stream) const;
  // Returns fixed device buffer float[M, H] (routing-weighted sum of w2 LoRA) or nullptr if w2 unadapted.
  const float* compute_moe_down_decode(int l, const __nv_bfloat16* act, const int* idx, const float* wts, int M,
                                       cudaStream_t stream) const;

  // ---- Prefill hooks (non-captured; fast-exits on host if !is_active())
  void apply_proj_prefill(int l, const __nv_bfloat16* xin, int T, bool full, bool msgs, __nv_bfloat16* proj_out, int R,
                          cudaStream_t stream);
  void apply_wo_prefill(int l, const __nv_bfloat16* attn_out, int T, __nv_bfloat16* wo_out, cudaStream_t stream);
  void apply_router_prefill(int l, const __nv_bfloat16* xm, int T, float* router_logits, cudaStream_t stream);
  // Returns fp16 [T * 8, 2 * INTER] interleaved (gate, up) per sorted pair, or nullptr if inactive/unadapted.
  const __half* compute_moe_up_prefill(int l, const __nv_bfloat16* xm, int T, const kernels::prefill::MoeWork& work,
                                       cudaStream_t stream);
  // Adds routing-weighted w2 LoRA delta directly into moe_sum [T, H] BF16 (before static_conv).
  void apply_moe_down_prefill(int l, const __nv_bfloat16* act, int T, const kernels::prefill::MoeWork& work,
                              const int* idx, const float* wts, __nv_bfloat16* moe_sum, cudaStream_t stream);

 private:
  void ensure_prefill_scratch(int T, cudaStream_t stream);

  LoraInfo info_;
  std::array<LayerLora, LAYERS> layers_{};
  int max_rank_ = 0;

  std::vector<DeviceBuffer> weight_storage_;
  DeviceBuffer d_user_scale_;  // float[1]

  // Fixed decode scratch (max M = 8)
  DeviceBuffer dec_z1_;        // float[8 * TOP_K * max_rank]
  DeviceBuffer dec_z2_;        // float[8 * TOP_K * max_rank]
  DeviceBuffer dec_zbar_;      // float[8 * max_rank]
  DeviceBuffer dec_wo_delta_;  // float[8 * HIDDEN]
  DeviceBuffer dec_rt_delta_;  // float[8 * EXPERTS]
  DeviceBuffer dec_up_delta_;  // float[8 * TOP_K * 2 * INTER]
  DeviceBuffer dec_dn_delta_;  // float[8 * HIDDEN]

  // Lazy prefill scratch (grown to max seen T)
  int pref_cap_T_ = 0;
  DeviceBuffer pref_z1_;       // float[T * TOP_K * max_rank]
  DeviceBuffer pref_z2_;       // float[T * TOP_K * max_rank]
  DeviceBuffer pref_zbar_;     // float[T * max_rank]
  DeviceBuffer pref_up_delta_; // half[T * TOP_K * 2 * INTER]
};

// Load-time GPU merge: merges PEFT LoRA directly into Weights (dense BF16/FP8 + routed experts NVFP4/MXFP8).
// Leaves 0 B extra steady-state VRAM and 0% runtime overhead.
LoraInfo apply_lora_merge(Weights& weights, const LoraControl& ctrl, cudaStream_t stream);

}  // namespace ingine::model
