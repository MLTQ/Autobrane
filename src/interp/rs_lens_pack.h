#pragma once

#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace autobrane {

// Zero-VRAM mmap R-Lens & S-Lens linear transport pack (`rs_lens.safetensors`).
class RSLensPack {
 public:
  RSLensPack() = default;

  void load(const std::filesystem::path& path, int32_t expected_layers, int32_t expected_hidden);
  void unload();

  [[nodiscard]] bool loaded() const noexcept { return file_ != nullptr; }
  [[nodiscard]] bool has_r() const noexcept { return r_tensor_ != nullptr; }
  [[nodiscard]] bool has_s() const noexcept { return s_tensor_ != nullptr; }
  [[nodiscard]] int32_t layers() const noexcept { return layers_; }
  [[nodiscard]] int32_t hidden() const noexcept { return hidden_; }
  [[nodiscard]] float final_rms() const noexcept { return final_rms_; }

  void apply_r(int32_t layer, std::span<const float> x, std::span<float> out, bool hub_strip,
               float target_rms) const;
  void apply_r_batch(int32_t layer, std::span<const float> x_flat, int32_t count,
                     std::span<float> out_flat, bool hub_strip, float target_rms) const;
  void apply_s(int32_t layer, std::span<const float> x, std::span<float> out, bool hub_strip,
               bool apply_metric = false) const;
  [[nodiscard]] float embed_mean_dot(std::span<const float> q) const noexcept;

  [[nodiscard]] static std::string depth_band(int32_t layer, int32_t num_layers);
  [[nodiscard]] static float vocab_skew(std::span<const float> logits) noexcept;

 private:
  std::unique_ptr<SafetensorsFile> file_;
  const SafetensorsTensor* r_tensor_ = nullptr;
  const SafetensorsTensor* s_tensor_ = nullptr;
  bool r_is_f16_ = false;
  bool s_is_f16_ = false;
  int32_t layers_ = 0;
  int32_t hidden_ = 0;
  float final_rms_ = 1.0f;
  std::vector<float> res_scale_;
  std::vector<float> r_hub_;
  std::vector<float> s_hub_;
  std::vector<float> embed_mean_;
};

}  // namespace autobrane
