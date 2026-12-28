#pragma once

#include "autobrane/mechinterp.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace autobrane {

struct LegacyRunnerInfo {
  std::string id;                // e.g. "qwunner", "lechatonfat"
  std::string display_name;      // e.g. "Qwunner", "LeChatonFat"
  std::string default_model;     // e.g. "qwen4", "nemochonk"
  std::filesystem::path vectors_dir;
  std::filesystem::path state_path;  // optional ~/.config/<runner>/affect_state.json
  uint32_t default_stream_mask = 0xFFFFFFFFu;
  bool default_rms_distributed = true;
};

struct AffectImportOptions {
  std::set<std::string> slugs;        // empty = import all
  bool overwrite = true;              // false = skip slugs already in bank
  bool include_state = true;          // merge layer_start/layer_end/stream_mask from state_path
  bool apply_strengths = false;       // if true, also apply saved strength from state_path/json
  int default_num_layers = 0;
  std::filesystem::path state_path;   // optional affect_state.json to merge
};

struct AffectImportResult {
  std::vector<std::string> imported_slugs;
  std::vector<std::string> skipped_slugs;
  std::vector<std::string> failed_items;
};

struct AffectExportOptions {
  std::set<std::string> slugs;        // empty = export all
  bool overwrite = true;              // false = skip existing files in dest_dir
  bool write_state = true;            // merge into state_path if non-empty
  bool single_file_bundle = true;     // when exporting to file_path, wrap as bundle unless 1 slug & false
  std::filesystem::path state_path;   // optional affect_state.json to update
};

struct AffectExportResult {
  std::vector<std::string> exported_slugs;
  std::vector<std::string> skipped_slugs;
  std::filesystem::path target_path;
};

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

  // Discovers known legacy model runners (Qwunner, LeChatonFat, ...) and resolves their
  // default vectors directories and affect_state.json paths.
  // `model_dirs` optionally maps model_key -> configured model_dir so repo-local runners
  // (like LeChatonFat/results/steering) are located automatically even outside ~/Code.
  static std::vector<LegacyRunnerInfo> discover_legacy_runners(
      const std::map<std::string, std::filesystem::path>& model_dirs = {});

  // Finds a single legacy runner by id or alias (case-insensitive, e.g. "qwunner", "lechatonfat", "lechaton").
  static bool find_legacy_runner(
      const std::string& runner_id, LegacyRunnerInfo& out,
      const std::map<std::string, std::filesystem::path>& model_dirs = {});

  // Previews affect records available in a directory, single JSON file, or affect bundle JSON.
  static std::vector<SteeringRecord> scan_records_from_path(
      const std::filesystem::path& source_path, int default_num_layers = 0,
      const std::filesystem::path& state_path = {}, bool include_state = true,
      bool apply_strengths = false);

  // Parses affect records from an inline JSON object (single affect or bundle) or JSON array.
  static std::vector<SteeringRecord> parse_records_from_json(
      const nlohmann::json& j, int default_num_layers = 0,
      const std::filesystem::path& source_hint = {});

  // Imports records from a directory, single JSON file, or bundle JSON into `model_key`
  // and persists each imported affect into `dest_dir` (Autobrane's steering_dir for `model_key`).
  AffectImportResult import_from_path(const std::string& model_key,
                                      const std::filesystem::path& dest_dir,
                                      const std::filesystem::path& source_path,
                                      const AffectImportOptions& opts = {});

  // Imports already-parsed records into `model_key` and persists them to `dest_dir`.
  AffectImportResult import_records(const std::string& model_key,
                                    const std::filesystem::path& dest_dir,
                                    std::vector<SteeringRecord> records,
                                    const AffectImportOptions& opts = {});

  // Exports affects from `model_key` into a directory as runner-compatible `<slug>.json` files
  // and optionally merges their dial state into `opts.state_path` (affect_state.json).
  AffectExportResult export_to_dir(const std::string& model_key,
                                   const std::filesystem::path& dest_dir,
                                   const AffectExportOptions& opts = {}) const;

  // Exports affects from `model_key` to a single portable JSON file (bundle or single affect).
  AffectExportResult export_to_file(const std::string& model_key,
                                    const std::filesystem::path& file_path,
                                    const AffectExportOptions& opts = {}) const;

  // Builds a portable `autobrane.affect_bundle.v1` JSON object for `model_key`.
  [[nodiscard]] nlohmann::json export_bundle_json(const std::string& model_key,
                                                  const std::set<std::string>& slugs = {}) const;

  // Utility: sanitize a human label into a filesystem-safe snake_case slug.
  static std::string slugify(const std::string& label);

  // Utility: normalize a direction vector to unit RMS (sqrt(mean(v^2)) == 1) and return top-k channels.
  static void normalize_unit_rms(std::vector<float>& vec);
  static std::vector<std::pair<int, float>> compute_top_channels(const std::vector<float>& vec,
                                                                 int k = 8);

 private:
  static bool parse_single_record_json(const nlohmann::json& j,
                                       const std::filesystem::path& source_path,
                                       int default_num_layers, SteeringRecord& out);
  static bool load_record_from_json(const std::filesystem::path& json_path,
                                    int default_num_layers, SteeringRecord& out);
  static bool load_direction_from_safetensors(const std::filesystem::path& st_path,
                                              std::vector<float>& out_vec);
  static nlohmann::json record_to_json(const SteeringRecord& r, bool include_vector);
  static nlohmann::json record_to_disk_json(const SteeringRecord& r, bool preserve_strength);
  static void apply_state_overlay(std::vector<SteeringRecord>& recs,
                                  const std::filesystem::path& state_path,
                                  bool apply_strengths);
  static void merge_state_file(const std::filesystem::path& state_path,
                               const std::vector<SteeringRecord>& recs);
  static bool write_json_atomic(const std::filesystem::path& path, const nlohmann::json& j,
                                int indent = 2);

  mutable std::mutex mu_;
  std::map<std::string, std::vector<SteeringRecord>> banks_;
};

}  // namespace autobrane
