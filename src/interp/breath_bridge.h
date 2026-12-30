#pragma once

#include "autobrane/mechinterp.h"

#include <filesystem>
#include <string>
#include <vector>

namespace autobrane {

struct BreathBridgeData {
  int rank = 0;
  int hidden_dim = 0;
  int n_tokens = 0;
  float raw_cos_e2_b1 = 0.0f;
  float aligned_cos_e2_b1 = 0.0f;
  float phase_angle_deg = 0.0f;
  std::string lora_tag;           // e.g. "base" or sanitized LoRA tag
  std::vector<float> mu_e;        // [H]
  std::vector<float> mu_b;        // [H]
  std::vector<float> V;           // [R, H] row-major orthonormal basis
  std::vector<float> Q_proc;      // [R, R] row-major orthogonal Procrustes matrix

  [[nodiscard]] bool valid() const noexcept {
    return rank > 0 && hidden_dim > 0 &&
           static_cast<int>(mu_e.size()) == hidden_dim &&
           static_cast<int>(mu_b.size()) == hidden_dim &&
           static_cast<int>(V.size()) == rank * hidden_dim &&
           static_cast<int>(Q_proc.size()) == rank * rank;
  }
};

// Materializes a LoopBreathSpec's A = V and B_T = (Q_proc - alpha_id * I_R)^T @ V
// so alpha_id can be adjusted live without recalibrating or re-reading disk.
void materialize_breath_spec(const BreathBridgeData& br, float alpha_id, LoopBreathSpec& dst);

// Native C++20 .npz I/O — wire-compatible with scripts/inkling_bench_part1_calibrate_and_mc.py.
BreathBridgeData load_breath_bridge_npz(const std::filesystem::path& path);
void save_breath_bridge_npz(const BreathBridgeData& br, const std::filesystem::path& path);

// Fits a closed-form rank-R Orthogonal Procrustes bridge mapping unit-normalized E[2] -> B1
// on GPU via cuBLAS + cuSOLVER (zero Python, ~100 ms compute once activations are extracted).
// `interleaved_b1_e2` has shape [n_tokens, 2, hidden_dim] row-major (slot 0 = B1, slot 1 = E[2]).
BreathBridgeData fit_breath_bridge_procrustes_gpu(int device_id,
                                                  const float* interleaved_b1_e2,
                                                  int n_tokens,
                                                  int hidden_dim,
                                                  int rank = 256,
                                                  const std::string& lora_tag = "");

// Built-in diverse multi-domain calibration bank (~30 self-contained prompts spanning
// math, algorithms, formal logic, systems/JSON/SQL logs, and technical prose; zero test leakage).
std::vector<std::string> default_breath_calibration_prompts();

// Sanitizes a LoRA name/scale into a clean filename tag ("base" when inactive).
std::string make_breath_lora_tag(const std::string& lora_name, bool lora_active, float lora_scale);

}  // namespace autobrane
