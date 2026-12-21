// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#pragma once

// Device-resident weights and metadata for a pre-folded recurrent-depth loop adapter
// (`loop_adapter_mlx.safetensors` + `loop_adapter_mlx.json`, supporting both Open-Channel v4
// `mlx/default_t{2,3}` and `sushi/default_t{2,3}` zero-LoRA sidecars, generalized to dynamic
// ModelConfig shapes).

#include "core/arena.h"
#include "kernels/dense/dense.h"
#include "qwunner/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace qwunner::model {

struct LoopAdapterConfig {
  std::int32_t num_passes = 1;    // total core passes T (1 = disabled, 2 or 3 typical)
  std::int32_t core_start = 12;   // inclusive
  std::int32_t core_end = 28;     // exclusive
  std::int32_t hc_count = 4;
  std::int32_t hidden_size = 2048;
  std::int32_t entry_rank = 128;
  std::int32_t mixer_rank = 128;
  bool mul_ref_rms = false;       // true: s_hat_mode == "mul_ref_rms", false: "rms_match"
  bool delta_rms_match = true;
  bool sushi_compat = false;
  bool mixer_from_core_exit = true;
  float loop_cd_omega = 0.0f;
  bool loop_cd_ref_first = true;  // true: "first" (s_0), false: "prev" (s_{T-2})
  bool loop_cd_rms_global = false;
  std::vector<std::int32_t> mixer_layers;
};

struct LoopEntryPassWeights {
  const float* gs_tanh = nullptr;  // FP32 [SH]
  const float* gm_eff = nullptr;   // FP32 [SH] (already tanh'd when delta_rms_match)
};

struct LoopMixerPassWeights {
  const float* gamma_eff = nullptr;           // FP32 [SH]
  const float* one_plus_dkappa_eff = nullptr; // FP32 [SH]
};

struct LoopMixerLayerWeights {
  std::int32_t layer_idx = -1;
  const float* norm_1p = nullptr;   // FP32 [SH] (1.0f + norm.weight)
  kernels::LinearWeight mix_a;      // BF16 [R, SH] (transposed from mix_a_t [SH, R])
  kernels::LinearWeight mix_b;      // BF16 [SH, R] (transposed from mix_b_t [R, SH])
  std::vector<LoopMixerPassWeights> passes;  // length = num_passes - 1
};

struct LoopLoadOptions {
  std::int32_t depth_override = 0;  // 0 => sidecar default, 1 => disable, >=2 => override
  std::optional<float> cd_omega_override;
  std::optional<bool> cd_ref_first_override;
};

class LoopAdapterWeights {
 public:
  static LoopAdapterWeights load(const std::filesystem::path& loop_dir, const ModelConfig& cfg,
                                 cudaStream_t stream, const LoopLoadOptions& opt = {});

  LoopAdapterWeights() = default;
  LoopAdapterWeights(LoopAdapterWeights&&) noexcept = default;
  LoopAdapterWeights& operator=(LoopAdapterWeights&&) noexcept = default;

  [[nodiscard]] bool loaded() const noexcept {
    return entry_a_.data != nullptr && cfg_.num_passes >= 2;
  }
  [[nodiscard]] const LoopAdapterConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::int32_t num_passes() const noexcept { return loaded() ? cfg_.num_passes : 1; }
  [[nodiscard]] std::int32_t core_start() const noexcept { return cfg_.core_start; }
  [[nodiscard]] std::int32_t core_end() const noexcept { return cfg_.core_end; }

  [[nodiscard]] const float* entry_norm_s_1p() const noexcept { return entry_norm_s_1p_; }
  [[nodiscard]] const float* entry_norm_a_1p() const noexcept { return entry_norm_a_1p_; }
  [[nodiscard]] const kernels::LinearWeight& entry_a() const noexcept { return entry_a_; }
  [[nodiscard]] const kernels::LinearWeight& entry_b() const noexcept { return entry_b_; }
  [[nodiscard]] const LoopEntryPassWeights& entry_pass(std::int32_t pass_idx) const {
    return entry_passes_.at(static_cast<std::size_t>(pass_idx - 1));
  }

  [[nodiscard]] const LoopMixerLayerWeights* mixer_for_layer(
      std::int32_t layer_idx) const noexcept {
    if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= mixer_slot_.size()) return nullptr;
    const std::int32_t idx = mixer_slot_[static_cast<std::size_t>(layer_idx)];
    return idx >= 0 ? &mixers_[static_cast<std::size_t>(idx)] : nullptr;
  }

  [[nodiscard]] std::size_t vram_bytes() const noexcept { return dev_.bytes; }
  [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_read_; }

 private:
  LoopAdapterConfig cfg_;
  DeviceBuffer dev_;
  const float* entry_norm_s_1p_ = nullptr;
  const float* entry_norm_a_1p_ = nullptr;
  kernels::LinearWeight entry_a_;
  kernels::LinearWeight entry_b_;
  std::vector<LoopEntryPassWeights> entry_passes_;
  std::vector<LoopMixerLayerWeights> mixers_;
  std::vector<std::int32_t> mixer_slot_;
  std::uint64_t bytes_read_ = 0;
};

}  // namespace qwunner::model
