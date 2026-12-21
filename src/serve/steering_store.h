#pragma once

#include "autobrane/mechinterp.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace autobrane {

struct SteeringRecord {
  std::string slug;
  std::string label;
  std::string opposite;
  std::string description;
  double snr = 0.0;
  float strength = 0.0f;
  int layer_start = 0;
  int layer_end = -1;
  uint32_t stream_mask = 0xFFFFFFFFu;
  bool rms_distributed = true;
  bool directional_ablate = false;
  std::vector<float> direction;  // Unit-RMS residual vector [H]
  std::vector<std::pair<int, float>> top_channels;
  std::filesystem::path source_path;
};

// Thread-safe persistent per-model steering vector bank (reads native JSON & Squidling JSON+safetensors).
class SteeringStore {
 public:
  // Scans `dir` for *.json steering definitions and caches them for `model_key`.
  void load_model_dir(const std::string& model_key, const std::filesystem::path& dir,
                      int default_num_layers = 0);

  // Returns metadata JSON array for `model_key` (never triggers GPU model loads).
  [[nodiscard]] nlohmann::json list_json(const std::string& model_key,
                                         bool include_vectors = false) const;

  [[nodiscard]] std::size_t count(const std::string& model_key) const;
  [[nodiscard]] std::size_t active_count(const std::string& model_key) const;

  // Returns active SteeringSpec items (|strength| > 1e-4 and non-empty direction) ready for GPU apply.
  [[nodiscard]] std::vector<SteeringSpec> active_specs(const std::string& model_key) const;

  // Updates an existing slug (strength, layer_start, layer_end, stream_mask, rms_distributed, directional_ablate).
  // Returns true if found and updated.
  bool update_slug(const std::string& model_key, const std::string& slug,
                   const nlohmann::json& patch, int num_layers = 0);

  // Inserts or replaces a steering record in memory and atomically writes `<dir>/<slug>.json`.
  void upsert_and_save(const std::string& model_key, const std::filesystem::path& dir,
                       SteeringRecord rec);

  // Replaces active strengths/specs from a batch `vectors[]` array (preserving existing bank entries).
  void apply_batch(const std::string& model_key, const std::vector<SteeringSpec>& specs);

  // Sets strength = 0.0f on all vectors for `model_key`.
  void reset_model(const std::string& model_key);

  // Deletes a steering vector from memory and from disk (if its source file lives inside `dir`).
  bool delete_slug(const std::string& model_key, const std::filesystem::path& dir,
                   const std::string& slug);

  // Utility: sanitize a human label into a filesystem-safe snake_case slug.
  static std::string slugify(const std::string& label);

  // Utility: normalize a direction vector to unit RMS (sqrt(mean(v^2)) == 1) and return top-k channels.
  static void normalize_unit_rms(std::vector<float>& vec);
  static std::vector<std::pair<int, float>> compute_top_channels(const std::vector<float>& vec,
                                                                 int k = 8);

 private:
  static bool load_record_from_json(const std::filesystem::path& json_path,
                                    int default_num_layers, SteeringRecord& out);
  static bool load_direction_from_safetensors(const std::filesystem::path& st_path,
                                              std::vector<float>& out_vec);
  static nlohmann::json record_to_json(const SteeringRecord& r, bool include_vector);

  mutable std::mutex mu_;
  std::map<std::string, std::vector<SteeringRecord>> banks_;
};

}  // namespace autobrane
