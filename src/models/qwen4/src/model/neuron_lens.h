#pragma once

// Zero-VRAM mmap R-Lens & S-Lens transport pack (`stdlogits/neuron-lens` style) for Qwunner.
// Supports loading fitted `.safetensors` packs containing:
//   - r_lens      [L, H, H] BF16 or F16  (layer L mixed residual / write -> penultimate pre-lm_head)
//   - s_lens      [L, H, H] BF16 or F16  (centered token embedding -> layer L mixed residual)
//   - res_scale   [L, H]    F32          (optional per-coordinate residual std for metric conversion)
//   - r_hub       [L, H]    F32          (optional unit hub direction in R-lens output space)
//   - s_hub       [L, H]    F32          (optional unit hub direction in S-lens embedding space)
//   - embed_mean  [H]       F32          (optional mean token embedding)
//   - final_rms   [1]       F32          (optional target penultimate RMS scale before lm_head)

#include "core/safetensors.h"
#include "qwunner/generator.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace qwunner::model {

class RSLensPack {
 public:
  RSLensPack() = default;

  // Opens and validates a `.safetensors` R/S-lens pack via zero-copy mmap.
  void load(const std::filesystem::path& path, std::int32_t expected_layers,
            std::int32_t expected_hidden);
  void unload();

  [[nodiscard]] bool loaded() const noexcept { return file_ != nullptr; }
  [[nodiscard]] bool has_r() const noexcept { return r_tensor_ != nullptr; }
  [[nodiscard]] bool has_s() const noexcept { return s_tensor_ != nullptr; }
  [[nodiscard]] std::int32_t layers() const noexcept { return layers_; }
  [[nodiscard]] std::int32_t hidden() const noexcept { return hidden_; }
  [[nodiscard]] float final_rms() const noexcept { return final_rms_; }

  [[nodiscard]] NeuronLensStatus status(bool enabled) const;

  // R-lens: y = J_L * x (with optional hub direction projection and RMS matching to `target_rms`).
  // If no R-lens is loaded, copies `x` directly (identity / direct logit lens fallback).
  void apply_r(std::int32_t layer, std::span<const float> x, std::span<float> out,
               bool hub_strip, float target_rms) const;

  // S-lens: q = K_L^T * x (optionally applying residual metric `res_scale^2` and hub stripping).
  // Output `q` is unit-normalized in embedding space for dot-product scoring against `embed_tokens`.
  // If no S-lens is loaded, returns normalized `x` (direct embedding similarity fallback).
  void apply_s(std::int32_t layer, std::span<const float> x, std::span<float> out,
               bool hub_strip, bool apply_metric = false) const;

  // Scalar baseline `dot(q, embed_mean)` so centered S-lens scores are `dot(q, W_E[v]) - bias`.
  [[nodiscard]] float embed_mean_dot(std::span<const float> q) const noexcept;

  // Depth band classification matching `neuron-lens` (§8): sensory / association / workspace / motor.
  [[nodiscard]] static std::string depth_band(std::int32_t layer, std::int32_t num_layers);

  // Computes sample skewness of a logit vector (Gurnee et al. 2024 / neuron-lens §5):
  // positive => prediction unit, strongly negative => suppression / entropy unit.
  [[nodiscard]] static float vocab_skew(std::span<const float> logits) noexcept;

 private:
  std::unique_ptr<SafetensorsFile> file_;
  const SafetensorsTensor* r_tensor_ = nullptr;
  const SafetensorsTensor* s_tensor_ = nullptr;
  bool r_is_f16_ = false;
  bool s_is_f16_ = false;

  std::int32_t layers_ = 0;
  std::int32_t hidden_ = 0;
  std::int32_t n_docs_ = 0;
  float split_half_r_ = 0.0f;
  float split_half_s_ = 0.0f;
  float final_rms_ = 1.0f;
  std::string method_;
  std::string path_str_;

  std::vector<float> res_scale_;   // [L, H]
  std::vector<float> r_hub_;       // [L, H]
  std::vector<float> s_hub_;       // [L, H]
  std::vector<float> embed_mean_;  // [H]
};

}  // namespace qwunner::model
