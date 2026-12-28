#include "serve/steering_store.h"
#include "core/safetensors.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace autobrane {

namespace {

using json = nlohmann::json;

inline float bf16_to_f32(uint16_t bits) noexcept {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(float));
  return f;
}

std::vector<float> read_tensor_as_f32(const SafetensorsTensor& t) {
  const std::size_t n = static_cast<std::size_t>(std::max<int64_t>(0, t.numel()));
  std::vector<float> out(n, 0.0f);
  if (n == 0 || !t.ptr) return out;
  if (t.dtype == "F32") {
    std::memcpy(out.data(), t.ptr, n * sizeof(float));
  } else if (t.dtype == "BF16") {
    const auto* src = reinterpret_cast<const uint16_t*>(t.ptr);
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
  } else if (t.dtype == "F16") {
    const auto* src = reinterpret_cast<const uint16_t*>(t.ptr);
    for (std::size_t i = 0; i < n; ++i) out[i] = f16_to_f32(src[i]);
  }
  return out;
}

}  // namespace

std::string SteeringStore::slugify(const std::string& label) {
  std::string out;
  out.reserve(label.size());
  bool last_us = false;
  for (unsigned char c : label) {
    if (std::isalnum(c)) {
      out.push_back(static_cast<char>(std::tolower(c)));
      last_us = false;
    } else if (!out.empty() && !last_us) {
      out.push_back('_');
      last_us = true;
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  if (out.empty()) out = "affect";
  if (out.size() > 48) out.resize(48);
  return out;
}

void SteeringStore::normalize_unit_rms(std::vector<float>& vec) {
  if (vec.empty()) return;
  double sum_sq = 0.0;
  for (float v : vec) sum_sq += static_cast<double>(v) * static_cast<double>(v);
  const double rms = std::sqrt(sum_sq / static_cast<double>(vec.size()));
  if (rms > 1e-12) {
    const float inv = static_cast<float>(1.0 / rms);
    for (float& v : vec) v *= inv;
  }
}

std::vector<std::pair<int, float>> SteeringStore::compute_top_channels(const std::vector<float>& vec,
                                                                       int k) {
  if (vec.empty() || k <= 0) return {};
  const std::size_t n = vec.size();
  const std::size_t top_k = std::min<std::size_t>(static_cast<std::size_t>(k), n);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(top_k), idx.end(),
                    [&](int a, int b) { return std::abs(vec[a]) > std::abs(vec[b]); });
  std::vector<std::pair<int, float>> out;
  out.reserve(top_k);
  for (std::size_t i = 0; i < top_k; ++i) {
    out.emplace_back(idx[i], vec[idx[i]]);
  }
  return out;
}

bool SteeringStore::load_direction_from_safetensors(const std::filesystem::path& st_path,
                                                    std::vector<float>& out_vec) {
  if (st_path.empty() || !std::filesystem::exists(st_path)) return false;
  try {
    auto sf = SafetensorsFile::open(st_path);
    const auto* bias = sf.find("steer.bias");
    if (!bias) bias = sf.find("vector");
    if (!bias) bias = sf.find("direction");
    if (!bias && !sf.tensors().empty()) bias = &sf.tensors().begin()->second;
    if (!bias) return false;

    const auto vals = read_tensor_as_f32(*bias);
    if (vals.empty()) return false;

    if (bias->shape.size() == 1) {
      out_vec = vals;
    } else if (bias->shape.size() == 2) {
      const int64_t rows = bias->shape[0];
      const int64_t cols = bias->shape[1];
      if (rows <= 0 || cols <= 0) return false;
      std::vector<float> weights(static_cast<std::size_t>(rows), 1.0f);
      if (const auto* vw = sf.find("steer.visit_weight")) {
        auto wv = read_tensor_as_f32(*vw);
        if (static_cast<int64_t>(wv.size()) == rows) weights = std::move(wv);
      }
      out_vec.assign(static_cast<std::size_t>(cols), 0.0f);
      double wsum = 0.0;
      for (int64_t r = 0; r < rows; ++r) {
        const double w = std::max(0.0, static_cast<double>(weights[static_cast<std::size_t>(r)]));
        if (w <= 0.0) continue;
        wsum += w;
        const float* row_ptr = vals.data() + static_cast<std::size_t>(r * cols);
        for (int64_t c = 0; c < cols; ++c) {
          out_vec[static_cast<std::size_t>(c)] += static_cast<float>(w * row_ptr[c]);
        }
      }
      if (wsum > 1e-12) {
        const float inv = static_cast<float>(1.0 / wsum);
        for (float& v : out_vec) v *= inv;
      }
    } else {
      return false;
    }
    normalize_unit_rms(out_vec);
    return !out_vec.empty();
  } catch (const std::exception& ex) {
    spdlog::warn("[SteeringStore] Failed reading safetensors {}: {}", st_path.string(), ex.what());
    return false;
  }
}

bool SteeringStore::parse_single_record_json(const nlohmann::json& j,
                                             const std::filesystem::path& source_path,
                                             int default_num_layers, SteeringRecord& out) {
  if (!j.is_object()) return false;

  out = SteeringRecord{};
  out.source_path = source_path;
  const std::string fallback_slug =
      !source_path.empty() ? source_path.stem().string() : "affect";
  out.slug = j.value("slug", fallback_slug);
  if (out.slug.empty()) out.slug = slugify(j.value("label", fallback_slug));
  out.label = j.value("label", out.slug);
  out.opposite = j.value("opposite", "");
  out.description = j.value("description", "");
  out.snr = j.value("snr", 0.0);
  if (out.snr == 0.0 && j.contains("top_neurons") && j["top_neurons"].is_array() &&
      !j["top_neurons"].empty() && j["top_neurons"][0].is_object()) {
    out.snr = std::abs(j["top_neurons"][0].value("cohen_d", 0.0));
  }
  out.strength = j.value("strength", 0.0f);
  const int def_start = default_num_layers > 0 ? std::max(0, (default_num_layers * 35) / 100) : 0;
  const int def_end =
      default_num_layers > 0 ? std::max(def_start, (default_num_layers * 75) / 100) : -1;
  out.layer_start = j.value("layer_start", def_start);
  out.layer_end = j.value("layer_end", def_end);
  out.stream_mask = j.value("stream_mask", 0xFFFFFFFFu);
  out.rms_distributed = j.value("rms_distributed", true);
  out.directional_ablate = j.value("directional_ablate", false);

  if (j.contains("vector") && j["vector"].is_array() && !j["vector"].empty()) {
    out.direction = j["vector"].get<std::vector<float>>();
  } else if (j.contains("direction") && j["direction"].is_array() && !j["direction"].empty()) {
    out.direction = j["direction"].get<std::vector<float>>();
  } else if (j.contains("safetensors_path") && j["safetensors_path"].is_string()) {
    std::filesystem::path st_path = j["safetensors_path"].get<std::string>();
    if (!std::filesystem::exists(st_path) && !source_path.empty()) {
      st_path = source_path.parent_path() / (out.slug + ".safetensors");
    }
    load_direction_from_safetensors(st_path, out.direction);
  }

  if (out.direction.empty()) return false;
  out.top_channels = compute_top_channels(out.direction, 8);
  return true;
}

bool SteeringStore::load_record_from_json(const std::filesystem::path& json_path,
                                          int default_num_layers, SteeringRecord& out) {
  try {
    std::ifstream ifs(json_path);
    if (!ifs) return false;
    const json j = json::parse(ifs);
    return parse_single_record_json(j, json_path, default_num_layers, out);
  } catch (const std::exception& ex) {
    spdlog::warn("[SteeringStore] Skipping malformed steering file {}: {}", json_path.string(),
                 ex.what());
    return false;
  }
}

void SteeringStore::load_model_dir(const std::string& model_key, const std::filesystem::path& dir,
                                   int default_num_layers) {
  std::vector<SteeringRecord> loaded;
  if (!dir.empty() && std::filesystem::exists(dir) && std::filesystem::is_directory(dir)) {
    std::vector<std::filesystem::path> files;
    for (const auto& ent : std::filesystem::directory_iterator(dir)) {
      if (ent.is_regular_file() && ent.path().extension() == ".json") {
        files.push_back(ent.path());
      }
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
      SteeringRecord rec;
      if (load_record_from_json(f, default_num_layers, rec)) {
        loaded.push_back(std::move(rec));
      }
    }
  }

  std::lock_guard<std::mutex> lk(mu_);
  // Preserve live strengths if reloading over an existing in-memory bank
  auto prev_it = banks_.find(model_key);
  if (prev_it != banks_.end()) {
    std::map<std::string, float> prev_strengths;
    for (const auto& r : prev_it->second) prev_strengths[r.slug] = r.strength;
    for (auto& r : loaded) {
      auto sit = prev_strengths.find(r.slug);
      if (sit != prev_strengths.end()) r.strength = sit->second;
    }
  }
  banks_[model_key] = std::move(loaded);
  if (!banks_[model_key].empty()) {
    spdlog::info("[SteeringStore] Loaded {} steering vector(s) for '{}' from {}",
                 banks_[model_key].size(), model_key, dir.string());
  }
}

nlohmann::json SteeringStore::record_to_json(const SteeringRecord& r, bool include_vector) {
  json tc = json::array();
  for (const auto& [ch, val] : r.top_channels) {
    tc.push_back({{"channel", ch}, {"value", val}});
  }
  json obj = {
      {"slug", r.slug},
      {"label", r.label},
      {"opposite", r.opposite},
      {"description", r.description},
      {"snr", r.snr},
      {"strength", r.strength},
      {"layer_start", r.layer_start},
      {"layer_end", r.layer_end},
      {"stream_mask", r.stream_mask},
      {"rms_distributed", r.rms_distributed},
      {"directional_ablate", r.directional_ablate},
      {"hidden_dim", r.direction.size()},
      {"top_channels", std::move(tc)},
      {"source_path", r.source_path.string()},
  };
  if (include_vector) obj["vector"] = r.direction;
  return obj;
}

nlohmann::json SteeringStore::list_json(const std::string& model_key, bool include_vectors) const {
  std::lock_guard<std::mutex> lk(mu_);
  json arr = json::array();
  auto it = banks_.find(model_key);
  if (it == banks_.end()) return arr;
  for (const auto& r : it->second) {
    arr.push_back(record_to_json(r, include_vectors));
  }
  return arr;
}

std::size_t SteeringStore::count(const std::string& model_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = banks_.find(model_key);
  return it == banks_.end() ? 0 : it->second.size();
}

std::size_t SteeringStore::active_count(const std::string& model_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = banks_.find(model_key);
  if (it == banks_.end()) return 0;
  std::size_t n = 0;
  for (const auto& r : it->second) {
    if (std::abs(r.strength) > 1e-4f && !r.direction.empty()) ++n;
  }
  return n;
}

std::vector<SteeringSpec> SteeringStore::active_specs(const std::string& model_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<SteeringSpec> out;
  auto it = banks_.find(model_key);
  if (it == banks_.end()) return out;
  for (const auto& r : it->second) {
    if (std::abs(r.strength) <= 1e-4f || r.direction.empty()) continue;
    SteeringSpec s;
    s.slug = r.slug;
    s.label = r.label;
    s.direction = r.direction;
    s.strength = r.strength;
    s.layer_start = r.layer_start;
    s.layer_end = r.layer_end;
    s.rms_distributed = r.rms_distributed;
    s.directional_ablate = r.directional_ablate;
    s.stream_mask = r.stream_mask;
    out.push_back(std::move(s));
  }
  return out;
}

bool SteeringStore::update_slug(const std::string& model_key, const std::string& slug,
                                const nlohmann::json& patch, int num_layers) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = banks_.find(model_key);
  if (it == banks_.end()) return false;
  for (auto& r : it->second) {
    if (r.slug != slug) continue;
    if (patch.contains("strength") && patch["strength"].is_number()) {
      r.strength = std::clamp(patch["strength"].get<float>(), -8.0f, 8.0f);
    }
    if (patch.contains("layer_start") && patch["layer_start"].is_number_integer()) {
      r.layer_start = std::max(0, patch["layer_start"].get<int>());
      if (num_layers > 0) r.layer_start = std::min(r.layer_start, num_layers - 1);
    }
    if (patch.contains("layer_end") && patch["layer_end"].is_number_integer()) {
      r.layer_end = patch["layer_end"].get<int>();
      if (num_layers > 0 && r.layer_end >= 0) r.layer_end = std::min(r.layer_end, num_layers - 1);
    }
    if (r.layer_end >= 0 && r.layer_end < r.layer_start) {
      r.layer_end = r.layer_start;
    }
    if (patch.contains("stream_mask") && patch["stream_mask"].is_number_unsigned()) {
      r.stream_mask = patch["stream_mask"].get<uint32_t>();
    } else if (patch.contains("stream_mask") && patch["stream_mask"].is_number_integer()) {
      r.stream_mask = static_cast<uint32_t>(std::max(1, patch["stream_mask"].get<int>()));
    }
    if (patch.contains("rms_distributed") && patch["rms_distributed"].is_boolean()) {
      r.rms_distributed = patch["rms_distributed"].get<bool>();
    }
    if (patch.contains("directional_ablate") && patch["directional_ablate"].is_boolean()) {
      r.directional_ablate = patch["directional_ablate"].get<bool>();
    }
    return true;
  }
  return false;
}

void SteeringStore::upsert_and_save(const std::string& model_key, const std::filesystem::path& dir,
                                    SteeringRecord rec) {
  if (rec.slug.empty()) rec.slug = slugify(rec.label);
  if (rec.label.empty()) rec.label = rec.slug;
  if (!rec.direction.empty()) {
    rec.top_channels = compute_top_channels(rec.direction, 8);
  }

  if (!dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto out_path = dir / (rec.slug + ".json");
    const auto tmp_path = dir / (rec.slug + ".json.tmp");
    rec.source_path = out_path;

    json j = {
        {"slug", rec.slug},
        {"label", rec.label},
        {"opposite", rec.opposite},
        {"description", rec.description},
        {"snr", rec.snr},
        {"strength", 0.0},  // persist neutral strength so cold boot starts clean unless user dials it
        {"layer_start", rec.layer_start},
        {"layer_end", rec.layer_end},
        {"stream_mask", rec.stream_mask},
        {"rms_distributed", rec.rms_distributed},
        {"directional_ablate", rec.directional_ablate},
        {"vector", rec.direction},
    };
    {
      std::ofstream ofs(tmp_path);
      if (ofs) {
        ofs << j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
        ofs.flush();
      }
    }
    std::filesystem::rename(tmp_path, out_path, ec);
  }

  std::lock_guard<std::mutex> lk(mu_);
  auto& vec = banks_[model_key];
  for (auto& existing : vec) {
    if (existing.slug == rec.slug) {
      existing = std::move(rec);
      return;
    }
  }
  vec.push_back(std::move(rec));
}

void SteeringStore::apply_batch(const std::string& model_key,
                                const std::vector<SteeringSpec>& specs) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& vec = banks_[model_key];
  for (auto& existing : vec) existing.strength = 0.0f;
  for (const auto& sp : specs) {
    bool matched = false;
    for (auto& existing : vec) {
      if (existing.slug == sp.slug) {
        existing.strength = sp.strength;
        existing.layer_start = sp.layer_start;
        existing.layer_end = sp.layer_end;
        existing.rms_distributed = sp.rms_distributed;
        existing.directional_ablate = sp.directional_ablate;
        existing.stream_mask = sp.stream_mask;
        if (!sp.direction.empty()) {
          existing.direction = sp.direction;
          existing.top_channels = compute_top_channels(existing.direction, 8);
        }
        matched = true;
        break;
      }
    }
    if (!matched && !sp.direction.empty()) {
      SteeringRecord rec;
      rec.slug = sp.slug.empty() ? slugify(sp.label) : sp.slug;
      rec.label = sp.label.empty() ? rec.slug : sp.label;
      rec.strength = sp.strength;
      rec.layer_start = sp.layer_start;
      rec.layer_end = sp.layer_end;
      rec.rms_distributed = sp.rms_distributed;
      rec.directional_ablate = sp.directional_ablate;
      rec.stream_mask = sp.stream_mask;
      rec.direction = sp.direction;
      rec.top_channels = compute_top_channels(rec.direction, 8);
      vec.push_back(std::move(rec));
    }
  }
}

void SteeringStore::reset_model(const std::string& model_key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = banks_.find(model_key);
  if (it == banks_.end()) return;
  for (auto& r : it->second) r.strength = 0.0f;
}

bool SteeringStore::delete_slug(const std::string& model_key, const std::filesystem::path& dir,
                                const std::string& slug) {
  std::filesystem::path to_remove;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = banks_.find(model_key);
    if (it == banks_.end()) return false;
    auto& vec = it->second;
    auto rit = std::find_if(vec.begin(), vec.end(),
                            [&](const SteeringRecord& r) { return r.slug == slug; });
    if (rit == vec.end()) return false;
    to_remove = rit->source_path;
    vec.erase(rit);
  }
  if (!to_remove.empty() && !dir.empty()) {
    std::error_code ec;
    const auto canon_dir = std::filesystem::weakly_canonical(dir, ec);
    const auto canon_file = std::filesystem::weakly_canonical(to_remove, ec);
    if (!ec && canon_file.parent_path() == canon_dir) {
      std::filesystem::remove(canon_file, ec);
      const auto st_pair = canon_dir / (slug + ".safetensors");
      if (std::filesystem::exists(st_pair, ec)) std::filesystem::remove(st_pair, ec);
    }
  }
  return true;
}

namespace {

std::filesystem::path home_dir() {
  if (const char* h = std::getenv("HOME"); h && *h) return std::filesystem::path(h);
  return std::filesystem::path("/tmp");
}

std::filesystem::path xdg_data_home() {
  if (const char* d = std::getenv("XDG_DATA_HOME"); d && *d) return std::filesystem::path(d);
  return home_dir() / ".local" / "share";
}

std::filesystem::path xdg_config_home() {
  if (const char* c = std::getenv("XDG_CONFIG_HOME"); c && *c) return std::filesystem::path(c);
  return home_dir() / ".config";
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string utc_iso8601_now() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_utc{};
  gmtime_r(&tt, &tm_utc);
  std::ostringstream oss;
  oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

std::filesystem::path infer_repo_steering_dir(const std::filesystem::path& model_dir,
                                              const std::filesystem::path& fallback_dir) {
  if (!model_dir.empty()) {
    std::filesystem::path cur = model_dir;
    for (int depth = 0; depth < 4 && !cur.empty(); ++depth) {
      const auto cand = cur / "results" / "steering";
      if (std::filesystem::exists(cand) && std::filesystem::is_directory(cand)) {
        return cand;
      }
      if (cur == cur.parent_path()) break;
      cur = cur.parent_path();
    }
    // Even if results/steering does not exist yet, if model_dir is `<repo>/models/<ckpt>`,
    // prefer `<repo>/results/steering` so export can create it cleanly in the runner repo.
    const auto parent = model_dir.parent_path();
    if (parent.filename() == "models" && !parent.parent_path().empty()) {
      return parent.parent_path() / "results" / "steering";
    }
  }
  return fallback_dir;
}

}  // namespace

nlohmann::json SteeringStore::record_to_disk_json(const SteeringRecord& r,
                                                  bool preserve_strength) {
  return json{
      {"slug", r.slug},
      {"label", r.label},
      {"opposite", r.opposite},
      {"description", r.description},
      {"snr", r.snr},
      {"strength", preserve_strength ? static_cast<double>(r.strength) : 0.0},
      {"layer_start", r.layer_start},
      {"layer_end", r.layer_end},
      {"stream_mask", r.stream_mask},
      {"rms_distributed", r.rms_distributed},
      {"directional_ablate", r.directional_ablate},
      {"vector", r.direction},
  };
}

bool SteeringStore::write_json_atomic(const std::filesystem::path& path, const nlohmann::json& j,
                                      int indent) {
  if (path.empty()) return false;
  std::error_code ec;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  auto tmp_path = path;
  tmp_path += ".tmp";
  {
    std::ofstream ofs(tmp_path);
    if (!ofs) return false;
    ofs << j.dump(indent, ' ', false, nlohmann::json::error_handler_t::replace);
    ofs.flush();
    if (!ofs.good()) return false;
  }
  std::filesystem::rename(tmp_path, path, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  return true;
}

std::vector<LegacyRunnerInfo> SteeringStore::discover_legacy_runners(
    const std::map<std::string, std::filesystem::path>& model_dirs) {
  std::vector<LegacyRunnerInfo> out;

  // 1. Qwunner (Qwen 4 standalone runner)
  {
    LegacyRunnerInfo r;
    r.id = "qwunner";
    r.display_name = "Qwunner";
    r.default_model = "qwen4";
    r.vectors_dir = xdg_data_home() / "qwunner" / "vectors";
    r.state_path = xdg_config_home() / "qwunner" / "affect_state.json";
    r.default_stream_mask = 15u;  // 4-stream GR
    r.default_rms_distributed = false;
    out.push_back(std::move(r));
  }

  // 2. LeChatonFat (Mistral NemoChonk standalone runner)
  {
    LegacyRunnerInfo r;
    r.id = "lechatonfat";
    r.display_name = "LeChatonFat";
    r.default_model = "nemochonk";
    std::filesystem::path nemo_model_dir;
    if (auto it = model_dirs.find("nemochonk"); it != model_dirs.end()) {
      nemo_model_dir = it->second;
    }
    r.vectors_dir = infer_repo_steering_dir(
        nemo_model_dir, home_dir() / "Code" / "LeChatonFat" / "results" / "steering");
    r.state_path = xdg_config_home() / "lechaton" / "affect_state.json";
    r.default_stream_mask = 7u;  // 3-stream Wide Residual
    r.default_rms_distributed = true;
    out.push_back(std::move(r));
  }

  return out;
}

bool SteeringStore::find_legacy_runner(
    const std::string& runner_id, LegacyRunnerInfo& out,
    const std::map<std::string, std::filesystem::path>& model_dirs) {
  const std::string key = to_lower_ascii(runner_id);
  const auto runners = discover_legacy_runners(model_dirs);
  for (const auto& r : runners) {
    if (r.id == key) {
      out = r;
      return true;
    }
    if (r.id == "lechatonfat" &&
        (key == "lechaton" || key == "le-chaton-fat" || key == "le_chaton_fat")) {
      out = r;
      return true;
    }
  }
  return false;
}

void SteeringStore::apply_state_overlay(std::vector<SteeringRecord>& recs,
                                        const std::filesystem::path& state_path,
                                        bool apply_strengths) {
  if (state_path.empty() || !std::filesystem::exists(state_path)) return;
  try {
    std::ifstream ifs(state_path);
    if (!ifs) return;
    const json state = json::parse(ifs);
    if (!state.is_object()) return;
    for (auto& r : recs) {
      auto it = state.find(r.slug);
      if (it == state.end() || !it->is_object()) continue;
      const json& st = *it;
      if (st.contains("layer_start") && st["layer_start"].is_number_integer()) {
        r.layer_start = std::max(0, st["layer_start"].get<int>());
      }
      if (st.contains("layer_end") && st["layer_end"].is_number_integer()) {
        r.layer_end = st["layer_end"].get<int>();
      }
      if (st.contains("stream_mask") && st["stream_mask"].is_number_unsigned()) {
        r.stream_mask = st["stream_mask"].get<uint32_t>();
      } else if (st.contains("stream_mask") && st["stream_mask"].is_number_integer()) {
        r.stream_mask = static_cast<uint32_t>(std::max(1, st["stream_mask"].get<int>()));
      }
      if (apply_strengths && st.contains("strength") && st["strength"].is_number()) {
        r.strength = std::clamp(st["strength"].get<float>(), -8.0f, 8.0f);
      }
    }
  } catch (const std::exception& ex) {
    spdlog::warn("[SteeringStore] Could not parse state file {}: {}", state_path.string(),
                 ex.what());
  }
}

void SteeringStore::merge_state_file(const std::filesystem::path& state_path,
                                     const std::vector<SteeringRecord>& recs) {
  if (state_path.empty() || recs.empty()) return;
  json state = json::object();
  if (std::filesystem::exists(state_path)) {
    try {
      std::ifstream ifs(state_path);
      if (ifs) {
        json existing = json::parse(ifs);
        if (existing.is_object()) state = std::move(existing);
      }
    } catch (...) {
    }
  }
  for (const auto& r : recs) {
    state[r.slug] = {
        {"layer_start", r.layer_start},
        {"layer_end", r.layer_end},
        {"stream_mask", r.stream_mask},
        {"strength", r.strength},
    };
  }
  write_json_atomic(state_path, state, 4);
}

std::vector<SteeringRecord> SteeringStore::parse_records_from_json(
    const nlohmann::json& j, int default_num_layers, const std::filesystem::path& source_hint) {
  std::vector<SteeringRecord> out;
  if (j.is_array()) {
    for (const auto& item : j) {
      SteeringRecord rec;
      if (parse_single_record_json(item, source_hint, default_num_layers, rec)) {
        out.push_back(std::move(rec));
      }
    }
  } else if (j.is_object()) {
    if (j.contains("vectors") && j["vectors"].is_array()) {
      for (const auto& item : j["vectors"]) {
        SteeringRecord rec;
        if (parse_single_record_json(item, source_hint, default_num_layers, rec)) {
          out.push_back(std::move(rec));
        }
      }
    } else {
      SteeringRecord rec;
      if (parse_single_record_json(j, source_hint, default_num_layers, rec)) {
        out.push_back(std::move(rec));
      }
    }
  }
  return out;
}

std::vector<SteeringRecord> SteeringStore::scan_records_from_path(
    const std::filesystem::path& source_path, int default_num_layers,
    const std::filesystem::path& state_path, bool include_state, bool apply_strengths) {
  std::vector<SteeringRecord> out;
  if (source_path.empty() || !std::filesystem::exists(source_path)) return out;

  if (std::filesystem::is_directory(source_path)) {
    std::vector<std::filesystem::path> files;
    for (const auto& ent : std::filesystem::directory_iterator(source_path)) {
      if (ent.is_regular_file() && ent.path().extension() == ".json") {
        files.push_back(ent.path());
      }
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
      try {
        std::ifstream ifs(f);
        if (!ifs) continue;
        const json j = json::parse(ifs);
        auto recs = parse_records_from_json(j, default_num_layers, f);
        for (auto& r : recs) out.push_back(std::move(r));
      } catch (const std::exception& ex) {
        spdlog::warn("[SteeringStore] Skipping malformed affect file {}: {}", f.string(),
                     ex.what());
      }
    }
  } else if (std::filesystem::is_regular_file(source_path)) {
    try {
      std::ifstream ifs(source_path);
      if (ifs) {
        const json j = json::parse(ifs);
        out = parse_records_from_json(j, default_num_layers, source_path);
      }
    } catch (const std::exception& ex) {
      spdlog::warn("[SteeringStore] Failed reading affect file {}: {}", source_path.string(),
                   ex.what());
    }
  }

  if (include_state && !state_path.empty()) {
    apply_state_overlay(out, state_path, apply_strengths);
  }
  if (!apply_strengths) {
    for (auto& r : out) r.strength = 0.0f;
  }
  return out;
}

AffectImportResult SteeringStore::import_records(const std::string& model_key,
                                                 const std::filesystem::path& dest_dir,
                                                 std::vector<SteeringRecord> records,
                                                 const AffectImportOptions& opts) {
  AffectImportResult res;

  std::set<std::string> existing_slugs;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = banks_.find(model_key); it != banks_.end()) {
      for (const auto& r : it->second) existing_slugs.insert(r.slug);
    }
  }

  for (auto& rec : records) {
    if (rec.slug.empty()) rec.slug = slugify(rec.label);
    if (rec.label.empty()) rec.label = rec.slug;
    if (rec.direction.empty()) {
      res.failed_items.push_back(rec.slug);
      continue;
    }
    if (!opts.slugs.empty() && opts.slugs.count(rec.slug) == 0) {
      continue;
    }
    if (!opts.overwrite && existing_slugs.count(rec.slug) > 0) {
      res.skipped_slugs.push_back(rec.slug);
      continue;
    }

    if (!opts.apply_strengths) {
      rec.strength = 0.0f;
    }
    rec.top_channels = compute_top_channels(rec.direction, 8);

    if (!dest_dir.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(dest_dir, ec);
      const auto out_path = dest_dir / (rec.slug + ".json");
      // Always persist neutral strength on disk for clean cold boot
      if (!write_json_atomic(out_path, record_to_disk_json(rec, /*preserve_strength=*/false), 2)) {
        res.failed_items.push_back(rec.slug);
        continue;
      }
      rec.source_path = out_path;
    }

    const std::string slug_copy = rec.slug;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& vec = banks_[model_key];
      bool replaced = false;
      for (auto& existing : vec) {
        if (existing.slug == slug_copy) {
          existing = std::move(rec);
          replaced = true;
          break;
        }
      }
      if (!replaced) vec.push_back(std::move(rec));
    }
    existing_slugs.insert(slug_copy);
    res.imported_slugs.push_back(slug_copy);
  }

  if (!res.imported_slugs.empty()) {
    spdlog::info("[SteeringStore] Imported {} affect(s) into '{}' (skipped {}, failed {})",
                 res.imported_slugs.size(), model_key, res.skipped_slugs.size(),
                 res.failed_items.size());
  }
  return res;
}

AffectImportResult SteeringStore::import_from_path(const std::string& model_key,
                                                   const std::filesystem::path& dest_dir,
                                                   const std::filesystem::path& source_path,
                                                   const AffectImportOptions& opts) {
  auto recs = scan_records_from_path(source_path, opts.default_num_layers, opts.state_path,
                                     opts.include_state, opts.apply_strengths);
  return import_records(model_key, dest_dir, std::move(recs), opts);
}

AffectExportResult SteeringStore::export_to_dir(const std::string& model_key,
                                                const std::filesystem::path& dest_dir,
                                                const AffectExportOptions& opts) const {
  AffectExportResult res;
  res.target_path = dest_dir;
  if (dest_dir.empty()) return res;

  std::vector<SteeringRecord> selected;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = banks_.find(model_key);
    if (it == banks_.end()) return res;
    for (const auto& r : it->second) {
      if (!opts.slugs.empty() && opts.slugs.count(r.slug) == 0) continue;
      if (r.direction.empty()) continue;
      selected.push_back(r);
    }
  }

  std::error_code ec;
  std::filesystem::create_directories(dest_dir, ec);

  std::vector<SteeringRecord> actually_exported;
  for (const auto& r : selected) {
    const auto out_path = dest_dir / (r.slug + ".json");
    if (!opts.overwrite && std::filesystem::exists(out_path)) {
      res.skipped_slugs.push_back(r.slug);
      continue;
    }
    // Old runners (Qwunner, LeChatonFat) boot neutral from vector JSON and read strengths from affect_state.json
    if (write_json_atomic(out_path, record_to_disk_json(r, /*preserve_strength=*/false), 2)) {
      res.exported_slugs.push_back(r.slug);
      actually_exported.push_back(r);
    }
  }

  if (opts.write_state && !opts.state_path.empty() && !actually_exported.empty()) {
    merge_state_file(opts.state_path, actually_exported);
  }

  if (!res.exported_slugs.empty()) {
    spdlog::info("[SteeringStore] Exported {} affect(s) from '{}' to {} (skipped {})",
                 res.exported_slugs.size(), model_key, dest_dir.string(),
                 res.skipped_slugs.size());
  }
  return res;
}

nlohmann::json SteeringStore::export_bundle_json(const std::string& model_key,
                                                 const std::set<std::string>& slugs) const {
  json arr = json::array();
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = banks_.find(model_key); it != banks_.end()) {
      for (const auto& r : it->second) {
        if (!slugs.empty() && slugs.count(r.slug) == 0) continue;
        if (r.direction.empty()) continue;
        arr.push_back(record_to_disk_json(r, /*preserve_strength=*/true));
      }
    }
  }
  return json{
      {"format", "autobrane.affect_bundle.v1"},
      {"model", model_key},
      {"exported_at", utc_iso8601_now()},
      {"count", arr.size()},
      {"vectors", std::move(arr)},
  };
}

AffectExportResult SteeringStore::export_to_file(const std::string& model_key,
                                                 const std::filesystem::path& file_path,
                                                 const AffectExportOptions& opts) const {
  AffectExportResult res;
  res.target_path = file_path;
  if (file_path.empty()) return res;

  if (!opts.overwrite && std::filesystem::exists(file_path)) {
    return res;
  }

  std::vector<SteeringRecord> selected;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = banks_.find(model_key);
    if (it == banks_.end()) return res;
    for (const auto& r : it->second) {
      if (!opts.slugs.empty() && opts.slugs.count(r.slug) == 0) continue;
      if (r.direction.empty()) continue;
      selected.push_back(r);
    }
  }

  json payload;
  if (!opts.single_file_bundle && selected.size() == 1) {
    payload = record_to_disk_json(selected[0], /*preserve_strength=*/true);
  } else {
    json arr = json::array();
    for (const auto& r : selected) {
      arr.push_back(record_to_disk_json(r, /*preserve_strength=*/true));
    }
    payload = {
        {"format", "autobrane.affect_bundle.v1"},
        {"model", model_key},
        {"exported_at", utc_iso8601_now()},
        {"count", arr.size()},
        {"vectors", std::move(arr)},
    };
  }

  if (write_json_atomic(file_path, payload, 2)) {
    for (const auto& r : selected) res.exported_slugs.push_back(r.slug);
  }
  return res;
}

}  // namespace autobrane
