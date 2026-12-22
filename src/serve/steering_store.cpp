#include "serve/steering_store.h"
#include "core/safetensors.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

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

bool SteeringStore::load_record_from_json(const std::filesystem::path& json_path,
                                          int default_num_layers, SteeringRecord& out) {
  try {
    std::ifstream ifs(json_path);
    if (!ifs) return false;
    const json j = json::parse(ifs);
    if (!j.is_object()) return false;

    out = SteeringRecord{};
    out.source_path = json_path;
    out.slug = j.value("slug", json_path.stem().string());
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
    const int def_end = default_num_layers > 0 ? std::max(def_start, (default_num_layers * 75) / 100) : -1;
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
      if (!std::filesystem::exists(st_path)) {
        st_path = json_path.parent_path() / (out.slug + ".safetensors");
      }
      load_direction_from_safetensors(st_path, out.direction);
    }

    if (out.direction.empty()) return false;
    out.top_channels = compute_top_channels(out.direction, 8);
    return true;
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

}  // namespace autobrane
