#pragma once

#include "autobrane/backend.h"
#include "autobrane/xenobrane.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace autobrane {

struct SaePackBuildConfig {
  std::filesystem::path decoder_f32_path;       // Raw FP32 [num_features, hidden_dim] unit-norm SAE W_dec
  std::filesystem::path feature_meta_json_path; // Optional JSON array of per-feature stats & top activating tokens
  std::filesystem::path calib_layers_bf16_path; // Optional raw BF16 [calib_count, calib_num_taps, hidden_dim]
  std::filesystem::path output_path;            // Destination XBRN v1 .bin pack path
  std::string model_id;
  std::string display_name;
  int num_features = 0;
  int hidden_dim = 0;
  int sae_layer = -1;
  int sae_topk = 32;
  float sae_fvu = 0.0f;
  float sae_dead_frac = 0.0f;
  int calib_count = 0;
  int calib_num_taps = 0;
  int apex_tap_index = -1;
  std::vector<int> tap_blocks;                  // Optional override of tap layer indices
  int k_dim = 256;
  int num_domains = 16;
  int device_id = 0;
  float contrastive_alpha = 0.72f;
  float xi_confidence_thresh = 0.14f;
};

struct SaePackBuildResult {
  bool ok = false;
  std::string error;
  std::filesystem::path output_path;
  int num_features = 0;
  int verbal_count = 0;
  int hidden_xi_count = 0;
  int num_domains = 0;
  int k_dim = 0;
  int hidden_dim = 0;
  int num_taps = 0;
  bool multi_layer_aligned = false;
  float mean_layout_fidelity = 0.0f;
  float variance_captured = 0.0f;
  float effective_rank = 0.0f;
  std::vector<float> probe_cos;
  double label_ms = 0.0;
  double pack_ms = 0.0;
  double total_ms = 0.0;
  std::vector<std::string> domain_names;
  std::vector<std::string> sample_labels;
};

using SaePackProgressCb = std::function<void(double progress, const std::string& stage)>;

// Stage 2 Native Top-K SAE Pack Builder:
// Takes a trained Top-K/AuxK SAE decoder dictionary W_dec [M, H] (plus empirical per-feature
// activation statistics & optional multi-layer paired calibration residuals), runs batched GPU
// SuperSelfIE dual-grounded auto-labeling (flagging low-vocab active SAE features as Native ξ),
// computes exact 256D PCA + spherical map + emergent domains + per-tap Plato's Key operators,
// and emits a drop-in XBRN v1 Autobrane pack for Studio (3D, Map, Layers, Concept, 3D Mapper-Reeb).
class SaePackBuilder {
 public:
  // Optional callback invoked right after GPU SuperSelfIE auto-labeling finishes and before
  // cuSOLVER PCA / multi-layer Plato's Key fitting begins (e.g. to unload huge models if VRAM < 2 GiB).
  static SaePackBuildResult build_pack(ModelBackend& backend,
                                       const SaePackBuildConfig& cfg,
                                       SaePackProgressCb progress = nullptr,
                                       std::function<void()> before_math_cb = nullptr);
};

}  // namespace autobrane
