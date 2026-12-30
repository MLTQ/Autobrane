// Qwen4 / Qwunner PEFT LoRA adapter engine: supports both
//   1. Unmerged runtime BF16/FP8 LoRA side-branch (exact deltas, live scale slider with zero
//      CUDA-graph recapture, hot-swap without reloading base weights), and
//   2. Load-time GPU merge into dense/attention/shared-expert projections (BF16 / FP8_ROW / NVFP4)
//      with 0 B extra steady-state VRAM and 0% runtime overhead.
#pragma once

#include "core/arena.h"
#include "qwunner/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qwunner::model {

struct Weights;

enum class LoraMode : int {
  Runtime = 0,
  Merge = 1,
};

enum class LoraStorage : int {
  Auto = 0,  // Dense & shared-expert tensors in BF16 (small & exact)
  FP8 = 1,   // All runtime LoRA tensors in per-row FP8 E4M3 + FP32 row scale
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
  const void* data = nullptr;    // BF16 or FP8_E4M3FN [rows, cols]
  const float* scale = nullptr;  // FP32 [rows] when FP8, nullptr when BF16
  int rows = 0;
  int cols = 0;

  [[nodiscard]] bool fp8() const noexcept { return scale != nullptr; }
  [[nodiscard]] bool valid() const noexcept { return data != nullptr && rows > 0 && cols > 0; }
};

struct LoraPair {
  LoraMatView A;  // [rank, K]
  LoraMatView B;  // [N, rank]
  int rank = 0;
  float peft_scale = 1.0f;

  [[nodiscard]] bool valid() const noexcept { return A.valid() && B.valid() && rank > 0; }
};

struct LayerLora {
  // GDN (linear_attn)
  LoraPair gdn_in_qkv;
  LoraPair gdn_in_z;
  LoraPair gdn_in_a;
  LoraPair gdn_in_b;
  LoraPair gdn_out_proj;

  // QSA (self_attn)
  LoraPair qsa_q;
  LoraPair qsa_k;
  LoraPair qsa_v;
  LoraPair qsa_o;
  LoraPair qsa_idx_qk;

  // MoE router + shared expert
  LoraPair moe_router;
  LoraPair shared_gate;
  LoraPair shared_up;
  LoraPair shared_down;
  LoraPair shared_expert_gate;

  // Dense SwiGLU MLP (for hybrid or dense Qwen4 variants)
  LoraPair dense_gate;
  LoraPair dense_up;
  LoraPair dense_down;

  [[nodiscard]] bool has_gdn_qkvz() const noexcept { return gdn_in_qkv.valid() || gdn_in_z.valid(); }
  [[nodiscard]] bool has_gdn_ab() const noexcept { return gdn_in_a.valid() || gdn_in_b.valid(); }
  [[nodiscard]] bool has_qsa_qkv() const noexcept { return qsa_q.valid() || qsa_k.valid() || qsa_v.valid(); }
  [[nodiscard]] bool has_shared_gate_up() const noexcept { return shared_gate.valid() || shared_up.valid(); }
  [[nodiscard]] bool has_dense_gate_up() const noexcept { return dense_gate.valid() || dense_up.valid(); }
};

// Runtime unmerged LoRA state attached to ForwardWorkspace::lora.
// All decode buffers (T <= 8) are fixed-address -> 100% CUDA-graph safe.
// Two independent scratch slots (main & aux) allow zero-race execution on overlapped aux_stream.
class LoraRuntime {
 public:
  LoraRuntime(const ModelConfig& cfg, const LoraControl& ctrl, std::int32_t max_T,
              cudaStream_t stream);
  ~LoraRuntime() = default;
  LoraRuntime(const LoraRuntime&) = delete;
  LoraRuntime& operator=(const LoraRuntime&) = delete;

  // Live scale update (<0.05 ms GPU 4-byte copy; zero CUDA-graph recapture required).
  void set_scale(float scale, cudaStream_t stream);
  [[nodiscard]] float scale() const noexcept { return info_.scale; }
  [[nodiscard]] bool is_active() const noexcept {
    return info_.loaded && std::fabs(info_.scale) > 1e-6f;
  }
  [[nodiscard]] const LoraInfo& info() const noexcept { return info_; }
  [[nodiscard]] const LayerLora& layer(int l) const noexcept { return layers_[static_cast<std::size_t>(l)]; }
  [[nodiscard]] bool valid_layer(int l) const noexcept {
    return l >= 0 && static_cast<std::size_t>(l) < layers_.size();
  }
  [[nodiscard]] int max_rank() const noexcept { return max_rank_; }

  // ---- Per-projection runtime delta hooks (CUDA-graph capturable for T <= 8) ----
  void apply_gdn_qkvz(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* qkvz, int conv_ch,
                      int qkvz_rows, bool use_aux, cudaStream_t stream);
  void apply_gdn_ab(int l, const __nv_bfloat16* x, int T, float* ab, int v_heads, bool use_aux,
                    cudaStream_t stream);
  void apply_gdn_out(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* attn_y, int hidden,
                     bool use_aux, cudaStream_t stream);

  void apply_qsa_qkv(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* qkv, int q_rows,
                     int kv_dim, int qkv_rows, bool use_aux, cudaStream_t stream);
  void apply_qsa_o(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* attn_y, int hidden,
                   bool use_aux, cudaStream_t stream);
  void apply_qsa_idx_qk(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* idx_qk, int idx_rows,
                        bool use_aux, cudaStream_t stream);

  void apply_moe_router(int l, const __nv_bfloat16* x, int T, float* logits, int num_experts,
                        bool use_aux, cudaStream_t stream);
  void apply_shared_gate_up(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* gate_up,
                            int shared_inter, bool use_aux, cudaStream_t stream);
  void apply_shared_down(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* shared_out,
                         int hidden, bool use_aux, cudaStream_t stream);
  void apply_shared_expert_gate(int l, const __nv_bfloat16* x, int T, float* gate_l, bool use_aux,
                                cudaStream_t stream);

  void apply_dense_gate_up(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* gate_up,
                           int dense_inter, bool use_aux, cudaStream_t stream);
  void apply_dense_down(int l, const __nv_bfloat16* x, int T, float* ffn_y, int hidden,
                        bool use_aux, cudaStream_t stream);

 private:
  void ensure_prefill_scratch(int T);
  void apply_pair(const LoraPair& pair, const __nv_bfloat16* x, int T, void* out, int ld,
                  int col_off, bool out_f32, bool use_aux, cudaStream_t stream);

  LoraInfo info_;
  std::vector<LayerLora> layers_;
  int max_rank_ = 0;

  std::vector<DeviceBuffer> weight_storage_;
  DeviceBuffer d_user_scale_;  // float[1]

  // Fixed decode scratch (T <= 8, fixed address -> CUDA-graph safe)
  DeviceBuffer dec_z_main_;  // float[8 * max_rank]
  DeviceBuffer dec_z_aux_;   // float[8 * max_rank]

  // Prefill scratch (T > 8, pre-allocated for max_T and grown lazily if needed)
  int pref_cap_T_ = 0;
  DeviceBuffer pref_z_main_;  // float[pref_cap_T * max_rank]
  DeviceBuffer pref_z_aux_;   // float[pref_cap_T * max_rank]
};

// Load-time GPU merge: merges PEFT LoRA directly into Weights (dense BF16 / FP8_ROW / NVFP4_G16).
// Leaves 0 B extra steady-state VRAM and 0% runtime overhead.
LoraInfo apply_lora_merge(Weights& weights, const LoraControl& ctrl, cudaStream_t stream);

}  // namespace qwunner::model
