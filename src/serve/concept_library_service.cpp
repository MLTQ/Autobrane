#include "serve/concept_library_service.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace autobrane {

namespace {

using json = nlohmann::json;

uint64_t fnv1a_64(const std::string& s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

double dot_f32(const float* a, const float* b, int n) noexcept {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return acc;
}

double norm_sq_f32(const float* a, int n) noexcept {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    const double v = std::isfinite(a[i]) ? static_cast<double>(a[i]) : 0.0;
    acc += v * v;
  }
  return acc;
}

bool normalize_unit(std::vector<float>& v) noexcept {
  const double n2 = norm_sq_f32(v.data(), static_cast<int>(v.size()));
  if (n2 <= 1e-24) {
    std::fill(v.begin(), v.end(), 0.0f);
    return false;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(n2));
  for (float& x : v) x = std::isfinite(x) ? (x * inv) : 0.0f;
  return true;
}

void write_bytes_atomic(const std::filesystem::path& path, const void* data, std::size_t bytes) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  auto tmp = path;
  tmp += ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open temp file for writing: " + tmp.string());
    if (bytes > 0 && data != nullptr) {
      ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    ofs.flush();
    if (!ofs.good()) throw std::runtime_error("Failed flushing temp file: " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
}

void write_json_atomic(const std::filesystem::path& path, const json& j) {
  const std::string s = j.dump(2, ' ', false, json::error_handler_t::replace);
  write_bytes_atomic(path, s.data(), s.size());
}

json exemplar_to_json(const ConceptExemplar& ex) {
  return json{
      {"prompt", ex.prompt},
      {"left_ctx", ex.left_ctx},
      {"marked_token", ex.marked_token},
      {"right_ctx", ex.right_ctx},
      {"token_pos", ex.token_pos},
      {"layer", ex.layer},
      {"activation", ex.activation},
  };
}

ConceptExemplar exemplar_from_json(const json& j) {
  ConceptExemplar ex;
  ex.prompt = j.value("prompt", "");
  ex.left_ctx = j.value("left_ctx", "");
  ex.marked_token = j.value("marked_token", "");
  ex.right_ctx = j.value("right_ctx", "");
  ex.token_pos = j.value("token_pos", 0);
  ex.layer = j.value("layer", 0);
  ex.activation = j.value("activation", 0.0f);
  return ex;
}

json priv_to_json(const PrivilegedDimInfo& p) {
  return json{
      {"dim", p.dim},
      {"energy_share", p.energy_share},
      {"median_ratio", p.median_ratio},
  };
}

PrivilegedDimInfo priv_from_json(const json& j) {
  PrivilegedDimInfo p;
  p.dim = j.value("dim", 0);
  p.energy_share = j.value("energy_share", 0.0f);
  p.median_ratio = j.value("median_ratio", 0.0f);
  return p;
}

void upsert_exemplar_capped(std::vector<ConceptExemplar>& dst, const ConceptExemplar& ex,
                            int max_keep) {
  for (auto& existing : dst) {
    if (existing.prompt == ex.prompt && existing.token_pos == ex.token_pos) {
      if (ex.activation > existing.activation) existing = ex;
      std::sort(dst.begin(), dst.end(),
                [](const ConceptExemplar& a, const ConceptExemplar& b) {
                  return a.activation > b.activation;
                });
      return;
    }
  }
  dst.push_back(ex);
  std::sort(dst.begin(), dst.end(),
            [](const ConceptExemplar& a, const ConceptExemplar& b) {
              return a.activation > b.activation;
            });
  if (static_cast<int>(dst.size()) > max_keep) dst.resize(static_cast<std::size_t>(max_keep));
}

void upsert_silent_capped(std::vector<ConceptExemplar>& dst, const ConceptExemplar& ex,
                          int preferred_layer, int max_keep) {
  for (const auto& existing : dst) {
    if (existing.prompt == ex.prompt && existing.token_pos == ex.token_pos) return;
  }
  if (static_cast<int>(dst.size()) < max_keep) {
    dst.push_back(ex);
    return;
  }
  // Prefer replacing a non-matching-layer silent control when incoming matches preferred_layer.
  if (ex.layer == preferred_layer) {
    for (auto& existing : dst) {
      if (existing.layer != preferred_layer) {
        existing = ex;
        return;
      }
    }
  }
  // Otherwise roll oldest entry out.
  dst.erase(dst.begin());
  dst.push_back(ex);
}

float compute_token_divergence(const std::vector<int32_t>& a_ids, const std::string& a_txt,
                               const std::vector<int32_t>& b_ids, const std::string& b_txt) {
  if (!a_ids.empty() || !b_ids.empty()) {
    const std::size_t max_len = std::max(a_ids.size(), b_ids.size());
    if (max_len == 0) return 0.0f;
    const std::size_t min_len = std::min(a_ids.size(), b_ids.size());
    std::size_t pos_match = 0;
    for (std::size_t i = 0; i < min_len; ++i) {
      if (a_ids[i] == b_ids[i]) ++pos_match;
    }
    const float pos_div = 1.0f - static_cast<float>(pos_match) / static_cast<float>(max_len);

    std::unordered_set<int32_t> sa(a_ids.begin(), a_ids.end());
    std::unordered_set<int32_t> sb(b_ids.begin(), b_ids.end());
    std::size_t inter = 0;
    for (int32_t x : sa) {
      if (sb.count(x)) ++inter;
    }
    const std::size_t uni = sa.size() + sb.size() - inter;
    const float jac_div = (uni > 0) ? (1.0f - static_cast<float>(inter) / static_cast<float>(uni))
                                    : 0.0f;
    return 0.65f * pos_div + 0.35f * jac_div;
  }

  if (a_txt == b_txt) return 0.0f;
  const std::size_t max_c = std::max(a_txt.size(), b_txt.size());
  if (max_c == 0) return 0.0f;
  const std::size_t min_c = std::min(a_txt.size(), b_txt.size());
  std::size_t same = 0;
  for (std::size_t i = 0; i < min_c; ++i) {
    if (a_txt[i] == b_txt[i]) ++same;
  }
  return 1.0f - static_cast<float>(same) / static_cast<float>(max_c);
}

}  // namespace

// ── VerbalLruCache ────────────────────────────────────────────────────────────────────────────────

bool ConceptLibraryService::VerbalLruCache::get(const std::string& key, std::vector<float>& out) {
  auto it = index.find(key);
  if (it == index.end()) return false;
  lru.splice(lru.begin(), lru, it->second);
  out = it->second->second;
  return true;
}

void ConceptLibraryService::VerbalLruCache::put(const std::string& key, std::vector<float> vec,
                                                std::size_t cap) {
  auto it = index.find(key);
  if (it != index.end()) {
    it->second->second = std::move(vec);
    lru.splice(lru.begin(), lru, it->second);
    return;
  }
  lru.emplace_front(key, std::move(vec));
  index[key] = lru.begin();
  while (lru.size() > cap) {
    const auto& back_key = lru.back().first;
    index.erase(back_key);
    lru.pop_back();
  }
}

void ConceptLibraryService::VerbalLruCache::clear() {
  lru.clear();
  index.clear();
}

// ── ConceptLibraryService lifecycle & persistence ─────────────────────────────────────────────────

ConceptLibraryService::ConceptLibraryService(VRAMCoordinator& coord, XenobraneService& xeno,
                                             std::filesystem::path data_dir)
    : coord_(coord), xeno_(xeno), data_dir_(std::move(data_dir)) {
  std::error_code ec;
  std::filesystem::create_directories(data_dir_ / "concepts", ec);
}

std::string ConceptLibraryService::sanitize_model_id(const std::string& model_id) {
  std::string out;
  out.reserve(model_id.size());
  for (unsigned char c : model_id) {
    if (std::isalnum(c) || c == '-' || c == '_') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? "default" : out;
}

std::filesystem::path ConceptLibraryService::model_dir(const std::string& model_id) const {
  return data_dir_ / "concepts" / sanitize_model_id(model_id);
}

std::string ConceptLibraryService::format_atom_id(uint64_t seq) {
  std::ostringstream oss;
  oss << "xi_" << std::setw(4) << std::setfill('0') << seq;
  return oss.str();
}

std::string ConceptLibraryService::format_excerpt(const ConceptExemplar& ex) {
  auto clean = [](const std::string& s, bool spaces_around_nl) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
      if (c == '\n') {
        out += spaces_around_nl ? " ⏎ " : "⏎";
      } else if (c == '\r') {
        continue;
      } else {
        out.push_back(c);
      }
    }
    return out;
  };
  return clean(ex.left_ctx, true) + "[[" + clean(ex.marked_token, false) + "]]" +
         clean(ex.right_ctx, true);
}

std::string ConceptLibraryService::sanitize_description(const std::string& raw) {
  // Extract first non-empty line, strip quotes/leading bullets, and cap to <= 12 words.
  std::istringstream lines(raw);
  std::string line;
  std::string picked;
  while (std::getline(lines, line)) {
    std::size_t a = 0;
    while (a < line.size() && std::isspace(static_cast<unsigned char>(line[a]))) ++a;
    std::size_t b = line.size();
    while (b > a && std::isspace(static_cast<unsigned char>(line[b - 1]))) --b;
    if (b > a) {
      picked = line.substr(a, b - a);
      break;
    }
  }
  while (!picked.empty() &&
         (picked.front() == '"' || picked.front() == '\'' || picked.front() == '-' ||
          picked.front() == '*')) {
    picked.erase(picked.begin());
    while (!picked.empty() && std::isspace(static_cast<unsigned char>(picked.front()))) {
      picked.erase(picked.begin());
    }
  }
  while (!picked.empty() && (picked.back() == '"' || picked.back() == '\'')) {
    picked.pop_back();
  }

  std::istringstream ws(picked);
  std::string word;
  std::string clipped;
  int wc = 0;
  while (ws >> word) {
    if (wc >= 12) break;
    if (!clipped.empty()) clipped.push_back(' ');
    clipped += word;
    ++wc;
  }
  return clipped;
}

ConceptLibraryService::ModelLibraryState& ConceptLibraryService::ensure_loaded_locked(
    const std::string& model_id) {
  auto it = libs_.find(model_id);
  if (it != libs_.end() && it->second.loaded_from_disk) return it->second;
  auto& st = libs_[model_id];
  st.model_id = model_id;
  load_state_from_disk_locked(model_id, st);
  st.loaded_from_disk = true;
  return st;
}

void ConceptLibraryService::load_state_from_disk_locked(const std::string& model_id,
                                                        ModelLibraryState& st) {
  const auto dir = model_dir(model_id);
  const auto lib_json = dir / "library.json";
  const auto atoms_bin = dir / "atoms.f32";
  const auto pool_json = dir / "pool.json";
  const auto pool_bin = dir / "pool.f32";

  if (std::filesystem::exists(lib_json)) {
    try {
      std::ifstream ifs(lib_json);
      const json j = json::parse(ifs);
      st.hidden_dim = j.value("hidden_dim", 0);
      st.next_atom_seq = j.value("next_atom_seq", uint64_t{1});
      st.total_tokens_observed = j.value("total_tokens_observed", 0);
      st.rem_coord_count = j.value("rem_coord_count", uint64_t{0});
      if (j.contains("rem_coord_sq_sum") && j["rem_coord_sq_sum"].is_array()) {
        st.rem_coord_sq_sum = j["rem_coord_sq_sum"].get<std::vector<double>>();
      }
      st.privileged_dims.clear();
      if (j.contains("privileged_dims") && j["privileged_dims"].is_array()) {
        for (const auto& pj : j["privileged_dims"]) st.privileged_dims.push_back(priv_from_json(pj));
      }
      st.atoms.clear();
      if (j.contains("atoms") && j["atoms"].is_array()) {
        for (const auto& aj : j["atoms"]) {
          ConceptAtom a;
          a.atom_id = aj.value("atom_id", "");
          a.model_id = aj.value("model_id", model_id);
          a.hidden_dim = aj.value("hidden_dim", st.hidden_dim);
          a.status = concept_status_from_string(aj.value("status", "candidate"));
          a.label = aj.value("label", "");
          a.describer_model = aj.value("describer_model", "");
          a.peak_layer = aj.value("peak_layer", 0);
          a.firing_count = aj.value("firing_count", 0);
          a.firing_freq = aj.value("firing_freq", 0.0f);
          a.mean_unexplained_energy = aj.value("mean_unexplained_energy", 0.0f);
          a.heldout_auroc = aj.value("heldout_auroc", -1.0f);
          a.shuffled_control_auroc = aj.value("shuffled_control_auroc", -1.0f);
          a.n_eval_pos = aj.value("n_eval_pos", 0);
          a.n_eval_neg = aj.value("n_eval_neg", 0);
          a.causal_verified = aj.value("causal_verified", false);
          a.causal_kl_delta = aj.value("causal_kl_delta", 0.0f);
          a.control_kl_delta = aj.value("control_kl_delta", 0.0f);
          a.causal_ratio = aj.value("causal_ratio", 0.0f);
          a.out_of_brane_ratio = aj.value("out_of_brane_ratio", -1.0f);
          a.last_xenobrane_bundle = aj.value("last_xenobrane_bundle", "");
          if (aj.contains("nearest_xeno_concepts") && aj["nearest_xeno_concepts"].is_array()) {
            a.nearest_xeno_concepts = aj["nearest_xeno_concepts"].get<std::vector<std::string>>();
          }
          if (aj.contains("exemplars") && aj["exemplars"].is_array()) {
            for (const auto& ej : aj["exemplars"]) a.exemplars.push_back(exemplar_from_json(ej));
          }
          if (aj.contains("silent_controls") && aj["silent_controls"].is_array()) {
            for (const auto& sj : aj["silent_controls"]) {
              a.silent_controls.push_back(exemplar_from_json(sj));
            }
          }
          st.atoms.push_back(std::move(a));
        }
      }

      // Load raw binary FP32 directions from atoms.f32
      if (!st.atoms.empty() && st.hidden_dim > 0 && std::filesystem::exists(atoms_bin)) {
        const std::size_t expected_floats =
            st.atoms.size() * static_cast<std::size_t>(st.hidden_dim);
        std::ifstream bfs(atoms_bin, std::ios::binary);
        std::vector<float> flat(expected_floats, 0.0f);
        bfs.read(reinterpret_cast<char*>(flat.data()),
                 static_cast<std::streamsize>(expected_floats * sizeof(float)));
        if (static_cast<std::size_t>(bfs.gcount()) == expected_floats * sizeof(float)) {
          for (std::size_t i = 0; i < st.atoms.size(); ++i) {
            st.atoms[i].direction.assign(
                flat.begin() + static_cast<std::ptrdiff_t>(i * st.hidden_dim),
                flat.begin() + static_cast<std::ptrdiff_t>((i + 1) * st.hidden_dim));
          }
        } else {
          spdlog::warn("[ConceptLibraryService] atoms.f32 size mismatch for '{}', ignoring binary",
                       model_id);
        }
      }
    } catch (const std::exception& ex) {
      spdlog::warn("[ConceptLibraryService] Failed loading library.json for '{}': {}", model_id,
                   ex.what());
    }
  }

  if (std::filesystem::exists(pool_json)) {
    try {
      std::ifstream ifs(pool_json);
      const json j = json::parse(ifs);
      const int pool_h = j.value("hidden_dim", st.hidden_dim);
      if (st.hidden_dim <= 0 && pool_h > 0) st.hidden_dim = pool_h;
      st.pool_meta.clear();
      if (j.contains("entries") && j["entries"].is_array()) {
        for (const auto& ej : j["entries"]) {
          PoolEntry pe;
          pe.exemplar = exemplar_from_json(ej);
          pe.unexplained_share = ej.value("unexplained_share", 0.0f);
          pe.norm = ej.value("norm", 0.0f);
          st.pool_meta.push_back(std::move(pe));
        }
      }
      st.pool_vectors.clear();
      if (!st.pool_meta.empty() && st.hidden_dim > 0 && std::filesystem::exists(pool_bin)) {
        const std::size_t expected_floats =
            st.pool_meta.size() * static_cast<std::size_t>(st.hidden_dim);
        std::ifstream bfs(pool_bin, std::ios::binary);
        st.pool_vectors.resize(expected_floats);
        bfs.read(reinterpret_cast<char*>(st.pool_vectors.data()),
                 static_cast<std::streamsize>(expected_floats * sizeof(float)));
        if (static_cast<std::size_t>(bfs.gcount()) != expected_floats * sizeof(float)) {
          st.pool_meta.clear();
          st.pool_vectors.clear();
        }
      } else {
        st.pool_meta.clear();
      }
    } catch (const std::exception& ex) {
      spdlog::warn("[ConceptLibraryService] Failed loading pool.json for '{}': {}", model_id,
                   ex.what());
      st.pool_meta.clear();
      st.pool_vectors.clear();
    }
  }
}

void ConceptLibraryService::save_library_atomic_locked(const ModelLibraryState& st) const {
  const auto dir = model_dir(st.model_id);
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);

  json atoms_arr = json::array();
  std::vector<float> flat_dirs;
  if (st.hidden_dim > 0) {
    flat_dirs.resize(st.atoms.size() * static_cast<std::size_t>(st.hidden_dim), 0.0f);
  }
  for (std::size_t i = 0; i < st.atoms.size(); ++i) {
    const auto& a = st.atoms[i];
    atoms_arr.push_back(atom_to_json(a, /*include_direction=*/false));
    if (st.hidden_dim > 0 && static_cast<int>(a.direction.size()) == st.hidden_dim) {
      std::copy(a.direction.begin(), a.direction.end(),
                flat_dirs.begin() + static_cast<std::ptrdiff_t>(i * st.hidden_dim));
    }
  }

  json priv_arr = json::array();
  for (const auto& p : st.privileged_dims) priv_arr.push_back(priv_to_json(p));

  json root = {
      {"version", 1},
      {"model_id", st.model_id},
      {"hidden_dim", st.hidden_dim},
      {"next_atom_seq", st.next_atom_seq},
      {"total_tokens_observed", st.total_tokens_observed},
      {"rem_coord_count", st.rem_coord_count},
      {"rem_coord_sq_sum", st.rem_coord_sq_sum},
      {"privileged_dims", std::move(priv_arr)},
      {"atoms", std::move(atoms_arr)},
  };

  // Write binary directions first so library.json always references a valid atoms.f32 on crash.
  write_bytes_atomic(dir / "atoms.f32", flat_dirs.data(), flat_dirs.size() * sizeof(float));
  write_json_atomic(dir / "library.json", root);
}

void ConceptLibraryService::save_pool_atomic_locked(const ModelLibraryState& st) const {
  const auto dir = model_dir(st.model_id);
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);

  json entries = json::array();
  for (const auto& pe : st.pool_meta) {
    json ej = exemplar_to_json(pe.exemplar);
    ej["unexplained_share"] = pe.unexplained_share;
    ej["norm"] = pe.norm;
    entries.push_back(std::move(ej));
  }
  json root = {
      {"version", 1},
      {"model_id", st.model_id},
      {"hidden_dim", st.hidden_dim},
      {"max_pool_size", kMaxPoolSize},
      {"entries", std::move(entries)},
  };

  write_bytes_atomic(dir / "pool.f32", st.pool_vectors.data(),
                     st.pool_vectors.size() * sizeof(float));
  write_json_atomic(dir / "pool.json", root);
}

// ── 1. Decompose Prompt ───────────────────────────────────────────────────────────────────────────

DecomposeResult ConceptLibraryService::decompose_prompt(const DecomposeReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  DecomposeResult res;
  res.model_id = req.model_id;
  res.prompt = req.prompt;

  if (req.model_id.empty()) {
    res.ok = false;
    res.error = "model_id is required";
    return res;
  }
  if (req.prompt.empty()) {
    res.ok = false;
    res.error = "prompt is empty";
    return res;
  }

  try {
    ResidualBatch rb;
    LogitLensResult ll;
    int tap_layer = 0;
    std::unordered_map<std::string, std::vector<float>> token_vecs;

    coord_.with_model(req.model_id, "concept_decompose", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      if (req.layer >= 0) {
        tap_layer = (mi.num_layers > 0) ? std::clamp(req.layer, 0, mi.num_layers - 1) : req.layer;
      } else if (!mi.default_tap_layers.empty()) {
        const std::size_t idx = (mi.default_tap_layers.size() * 2) / 3;
        tap_layer = mi.default_tap_layers[std::min(idx, mi.default_tap_layers.size() - 1)];
      } else {
        tap_layer = std::max(0, (mi.num_layers * 7) / 10);
      }

      ResidualExtractReq er;
      er.prompts = {req.prompt};
      er.layers = {tap_layer};
      er.pool = "all_tokens";
      er.readout = "final";
      er.cancel = &cancel;
      rb = b.extract_residuals(er);
      if (!rb.layer_indices.empty()) tap_layer = rb.layer_indices[0];

      LogitLensReq lr;
      lr.prompt.raw_text = req.prompt;
      lr.layers = {tap_layer};
      lr.top_k = std::clamp(req.top_k_verbal, 1, 64);
      lr.max_positions = std::clamp(req.max_positions, 1, std::max(1, rb.num_items));
      ll = b.run_logit_lens(lr);

      // Collect unique top-K verbal token texts across logit-lens cells.
      std::vector<std::string> unique_toks;
      std::unordered_set<std::string> seen_toks;
      for (const auto& cell : ll.cells) {
        for (const auto& tp : cell.top_k) {
          if (!tp.text.empty() && seen_toks.insert(tp.text).second) {
            unique_toks.push_back(tp.text);
          }
        }
      }

      // Check per-model LRU verbal token direction cache.
      std::vector<std::string> unseen_toks;
      const std::string key_prefix = std::to_string(tap_layer) + "\x1f";
      {
        std::lock_guard<std::mutex> lk(mu_);
        auto& st = ensure_loaded_locked(req.model_id);
        for (const auto& tok : unique_toks) {
          std::vector<float> cached;
          if (st.verbal_cache.get(key_prefix + tok, cached) &&
              static_cast<int>(cached.size()) == rb.hidden_dim) {
            token_vecs.emplace(tok, std::move(cached));
          } else {
            unseen_toks.push_back(tok);
          }
        }
      }

      // Universally extract residual directions for any unseen top-K verbal tokens in one batch.
      if (!unseen_toks.empty() && rb.hidden_dim > 0) {
        ResidualExtractReq ver;
        ver.prompts = unseen_toks;
        ver.layers = {tap_layer};
        ver.pool = "last";
        ver.readout = "final";
        ver.cancel = &cancel;
        const ResidualBatch vrb = b.extract_residuals(ver);
        const int vh = vrb.hidden_dim;
        const int vl = std::max(1, vrb.num_layers);
        const int n_got = std::min<int>(vrb.num_items, static_cast<int>(unseen_toks.size()));
        if (vh == rb.hidden_dim && n_got > 0) {
          std::lock_guard<std::mutex> lk(mu_);
          auto& st = ensure_loaded_locked(req.model_id);
          for (int i = 0; i < n_got; ++i) {
            const float* ptr = vrb.data.data() + static_cast<std::size_t>(i) * vl * vh;
            std::vector<float> dir(ptr, ptr + vh);
            if (normalize_unit(dir)) {
              st.verbal_cache.put(key_prefix + unseen_toks[static_cast<std::size_t>(i)], dir,
                                  kMaxVerbalCacheEntries);
              token_vecs.emplace(unseen_toks[static_cast<std::size_t>(i)], std::move(dir));
            }
          }
        }
      }
      return 0;
    });

    const int H = rb.hidden_dim;
    const int T = rb.num_items;
    const int num_layers = std::max(1, rb.num_layers);
    if (H <= 0 || T <= 0 || static_cast<int>(rb.data.size()) < T * num_layers * H) {
      res.ok = false;
      res.error = "Backend returned empty residuals for prompt";
      return res;
    }

    res.layer = tap_layer;
    res.hidden_dim = H;

    // Index logit-lens cells by token position (preferring exact tap_layer match).
    std::unordered_map<int, const LogitLensCell*> cell_by_pos;
    for (const auto& cell : ll.cells) {
      auto it = cell_by_pos.find(cell.pos);
      if (it == cell_by_pos.end() || cell.layer == tap_layer) {
        cell_by_pos[cell.pos] = &cell;
      }
    }

    const int max_pos = std::clamp(req.max_positions, 1, T);
    const int pos_start = std::max(0, T - max_pos);
    const int n_pos = T - pos_start;

    // Pass 1: Active-set NNLS verbal projection per token.
    std::vector<NnlsResult> nnls_list(static_cast<std::size_t>(n_pos));
    for (int pi = 0; pi < n_pos; ++pi) {
      const int t = pos_start + pi;
      const float* z_ptr = rb.data.data() + static_cast<std::size_t>(t) * num_layers * H;
      const std::span<const float> z_span(z_ptr, static_cast<std::size_t>(H));

      std::vector<float> A_flat;
      int K = 0;
      auto cit = cell_by_pos.find(t);
      if (cit == cell_by_pos.end()) cit = cell_by_pos.find(pi);
      if (cit != cell_by_pos.end()) {
        A_flat.reserve(cit->second->top_k.size() * static_cast<std::size_t>(H));
        std::unordered_set<std::string> used_toks;
        for (const auto& tp : cit->second->top_k) {
          if (!used_toks.insert(tp.text).second) continue;
          auto vit = token_vecs.find(tp.text);
          if (vit != token_vecs.end() && static_cast<int>(vit->second.size()) == H) {
            A_flat.insert(A_flat.end(), vit->second.begin(), vit->second.end());
            ++K;
          }
        }
      }
      nnls_list[static_cast<std::size_t>(pi)] =
          NonverbalEngine::nnls_verbal_projection(z_span, A_flat.data(), K, H, 10, 1e-4f);
    }

    // Pass 2: Under lock, update incremental privileged-dim statistics, finish 4-way split,
    // update existing atom exemplars/silent controls, and append high-unexplained tokens to pool.
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& st = ensure_loaded_locked(req.model_id);
      if (st.hidden_dim <= 0) st.hidden_dim = H;
      if (static_cast<int>(st.rem_coord_sq_sum.size()) != H) {
        st.rem_coord_sq_sum.assign(static_cast<std::size_t>(H), 0.0);
        st.rem_coord_count = 0;
      }

      for (int pi = 0; pi < n_pos; ++pi) {
        const auto& r0 = nnls_list[static_cast<std::size_t>(pi)].remainder;
        for (int d = 0; d < H; ++d) {
          const double v = static_cast<double>(r0[static_cast<std::size_t>(d)]);
          if (std::isfinite(v)) st.rem_coord_sq_sum[static_cast<std::size_t>(d)] += v * v;
        }
        st.rem_coord_count += 1;
      }
      st.total_tokens_observed += n_pos;

      if (st.rem_coord_count >= 4) {
        std::vector<double> mean_e(static_cast<std::size_t>(H), 0.0);
        const double inv_cnt = 1.0 / static_cast<double>(st.rem_coord_count);
        for (int d = 0; d < H; ++d) {
          mean_e[static_cast<std::size_t>(d)] = st.rem_coord_sq_sum[static_cast<std::size_t>(d)] * inv_cnt;
        }
        const auto pdet = NonverbalEngine::detect_privileged_dims_from_energy(mean_e.data(), H);
        st.privileged_dims = pdet.dims;
      }

      std::vector<int> priv_indices;
      priv_indices.reserve(st.privileged_dims.size());
      for (const auto& pd : st.privileged_dims) priv_indices.push_back(pd.dim);

      // Build flat matrix of existing library directions matching H.
      std::vector<float> lib_dirs;
      std::vector<std::string> lib_ids;
      std::vector<std::size_t> lib_atom_map;
      lib_dirs.reserve(st.atoms.size() * static_cast<std::size_t>(H));
      for (std::size_t ai = 0; ai < st.atoms.size(); ++ai) {
        if (static_cast<int>(st.atoms[ai].direction.size()) != H) continue;
        lib_dirs.insert(lib_dirs.end(), st.atoms[ai].direction.begin(), st.atoms[ai].direction.end());
        lib_ids.push_back(st.atoms[ai].atom_id);
        lib_atom_map.push_back(ai);
      }
      const int M = static_cast<int>(lib_ids.size());

      auto token_text_at = [&](int idx) -> std::string {
        if (idx >= 0 && idx < static_cast<int>(rb.token_texts.size())) {
          return rb.token_texts[static_cast<std::size_t>(idx)];
        }
        if (idx >= pos_start && (idx - pos_start) < static_cast<int>(ll.prompt_token_texts.size())) {
          return ll.prompt_token_texts[static_cast<std::size_t>(idx - pos_start)];
        }
        return "#" + std::to_string(idx);
      };

      auto build_exemplar = [&](int t, float act) -> ConceptExemplar {
        ConceptExemplar ex;
        ex.prompt = req.prompt;
        ex.token_pos = t;
        ex.layer = tap_layer;
        ex.activation = act;
        const int left_begin = std::max(0, t - 20);
        for (int k = left_begin; k < t; ++k) ex.left_ctx += token_text_at(k);
        ex.marked_token = token_text_at(t);
        const int right_end = std::min(T, t + 6);
        for (int k = t + 1; k < right_end; ++k) ex.right_ctx += token_text_at(k);
        return ex;
      };

      res.points.reserve(static_cast<std::size_t>(n_pos));
      double sum_v = 0.0, sum_s = 0.0, sum_k = 0.0, sum_u = 0.0;
      bool library_dirty = false;
      bool pool_dirty = false;

      for (int pi = 0; pi < n_pos; ++pi) {
        const int t = pos_start + pi;
        const float* z_ptr = rb.data.data() + static_cast<std::size_t>(t) * num_layers * H;
        const std::span<const float> z_span(z_ptr, static_cast<std::size_t>(H));
        const auto& nnls = nnls_list[static_cast<std::size_t>(pi)];

        const auto dec = NonverbalEngine::finish_decompose_from_r0(
            z_span, nnls.verbal, nnls.remainder, priv_indices, lib_dirs.data(), M, lib_ids, 8,
            0.20f);

        RemainderDecompPoint pt;
        pt.pos = t;
        pt.token = token_text_at(t);
        pt.layer = tap_layer;
        pt.verbal_share = dec.verbal_share;
        pt.sink_share = dec.sink_share;
        pt.known_atom_share = dec.known_atom_share;
        pt.unexplained_share = dec.unexplained_share;
        pt.top_atoms = dec.top_atoms;
        res.points.push_back(std::move(pt));

        sum_v += dec.verbal_share;
        sum_s += dec.sink_share;
        sum_k += dec.known_atom_share;
        sum_u += dec.unexplained_share;

        if (req.harvest_to_pool) {
          // Update existing atoms' firing stats, exemplars, and matched-layer silent controls.
          const double r1_n2 = norm_sq_f32(dec.r1_after_sink.data(), H);
          const double r1_norm = std::sqrt(r1_n2);
          if (M > 0 && r1_norm > 1e-6) {
            std::unordered_map<int, float> top_act_map;
            for (const auto& [m_idx, act] : dec.top_atom_indices) top_act_map[m_idx] = act;

            for (int m = 0; m < M; ++m) {
              auto& atom = st.atoms[lib_atom_map[static_cast<std::size_t>(m)]];
              const double proj =
                  dot_f32(dec.r1_after_sink.data(), atom.direction.data(), H);
              const double cos_v = proj / r1_norm;
              auto tit = top_act_map.find(m);
              if (tit != top_act_map.end() || cos_v >= 0.35) {
                const float act = (tit != top_act_map.end()) ? tit->second : static_cast<float>(proj);
                atom.firing_count += 1;
                atom.firing_freq = static_cast<float>(atom.firing_count) /
                                   static_cast<float>(std::max(1, st.total_tokens_observed));
                upsert_exemplar_capped(atom.exemplars, build_exemplar(t, act), kMaxExemplarsPerAtom);
                library_dirty = true;
              } else if (cos_v < 0.10) {
                if (atom.peak_layer == tap_layer ||
                    static_cast<int>(atom.silent_controls.size()) < kMaxSilentControlsPerAtom / 2) {
                  upsert_silent_capped(atom.silent_controls, build_exemplar(t, 0.0f),
                                       atom.peak_layer, kMaxSilentControlsPerAtom);
                  library_dirty = true;
                }
              }
            }
          }

          // Append high-unexplained remainder vector to Uncharted Pool ring buffer.
          const double ru_n2 = norm_sq_f32(dec.r_unexplained.data(), H);
          if (dec.unexplained_share >= req.harvest_min_unexplained && ru_n2 > 1e-12 &&
              st.hidden_dim == H) {
            const float ru_norm = static_cast<float>(std::sqrt(ru_n2));
            PoolEntry pe;
            pe.exemplar = build_exemplar(t, ru_norm);
            pe.unexplained_share = dec.unexplained_share;
            pe.norm = ru_norm;
            st.pool_meta.push_back(std::move(pe));
            st.pool_vectors.insert(st.pool_vectors.end(), dec.r_unexplained.begin(),
                                   dec.r_unexplained.end());
            res.pool_appended += 1;
            pool_dirty = true;
          }
        }
      }

      // Enforce rolling ring-buffer cap on Uncharted Pool.
      if (st.pool_meta.size() > kMaxPoolSize) {
        const std::size_t drop = st.pool_meta.size() - kMaxPoolSize;
        st.pool_meta.erase(st.pool_meta.begin(),
                           st.pool_meta.begin() + static_cast<std::ptrdiff_t>(drop));
        st.pool_vectors.erase(
            st.pool_vectors.begin(),
            st.pool_vectors.begin() + static_cast<std::ptrdiff_t>(drop * static_cast<std::size_t>(H)));
      }

      const double inv_p = 1.0 / static_cast<double>(std::max(1, n_pos));
      res.mean_verbal_share = static_cast<float>(sum_v * inv_p);
      res.mean_sink_share = static_cast<float>(sum_s * inv_p);
      res.mean_known_atom_share = static_cast<float>(sum_k * inv_p);
      res.mean_unexplained_share = static_cast<float>(sum_u * inv_p);
      res.privileged_dims = st.privileged_dims;
      res.pool_size = static_cast<int>(st.pool_meta.size());

      if (library_dirty || req.harvest_to_pool) save_library_atomic_locked(st);
      if (pool_dirty) save_pool_atomic_locked(st);
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 2. Harvest Candidates ─────────────────────────────────────────────────────────────────────────

HarvestResult ConceptLibraryService::harvest_candidates(const HarvestReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  HarvestResult res;
  res.model_id = req.model_id;

  if (req.model_id.empty()) {
    res.ok = false;
    res.error = "model_id is required";
    return res;
  }

  try {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = ensure_loaded_locked(req.model_id);
    const int N = static_cast<int>(st.pool_meta.size());
    const int H = st.hidden_dim;
    res.pool_analyzed = N;
    res.total_atoms = static_cast<int>(st.atoms.size());

    if (N < std::max(2, req.min_cluster_size) || H <= 0 ||
        static_cast<int>(st.pool_vectors.size()) < N * H) {
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    // Existing atom directions for distinctness checks.
    std::vector<float> existing_dirs;
    int M = 0;
    existing_dirs.reserve(st.atoms.size() * static_cast<std::size_t>(H));
    for (const auto& a : st.atoms) {
      if (static_cast<int>(a.direction.size()) != H) continue;
      existing_dirs.insert(existing_dirs.end(), a.direction.begin(), a.direction.end());
      ++M;
    }

    // Assign integer prompt IDs for context-specificity calculation.
    std::unordered_map<std::string, int> prompt_to_id;
    std::vector<int> prompt_ids(static_cast<std::size_t>(N), 0);
    for (int i = 0; i < N; ++i) {
      const auto& p = st.pool_meta[static_cast<std::size_t>(i)].exemplar.prompt;
      auto [it, inserted] = prompt_to_id.emplace(p, static_cast<int>(prompt_to_id.size()));
      prompt_ids[static_cast<std::size_t>(i)] = it->second;
    }

    HarvestConfig cfg;
    cfg.max_new_atoms = std::max(1, req.max_new_atoms);
    cfg.min_cluster_size = std::max(2, req.min_cluster_size);
    cfg.min_cohesion_cos = req.min_cohesion_cos;
    cfg.seed_cos_thresh = req.min_cohesion_cos;
    cfg.merge_cos_thresh = req.merge_cos_thresh;
    cfg.machinery_freq_thresh = req.machinery_freq_thresh;
    cfg.device_id = coord_.hardware().has_primary_gpu() ? coord_.hardware().primary_device : -1;

    const auto harvested = NonverbalEngine::harvest_atoms_from_pool(
        st.pool_vectors.data(), N, H, existing_dirs.data(), M, cfg, prompt_ids);

    std::vector<std::vector<float>> newly_added_dirs;
    for (const auto& hc : harvested) {
      ConceptAtom atom;
      atom.atom_id = format_atom_id(st.next_atom_seq++);
      atom.model_id = req.model_id;
      atom.hidden_dim = H;
      atom.direction = hc.direction;
      atom.status = hc.status;
      atom.firing_count = hc.firing_count;
      atom.firing_freq = hc.firing_freq;
      atom.mean_unexplained_energy = hc.mean_unexplained_energy;

      // Activation-weighted modal peak_layer from firing exemplars.
      std::unordered_map<int, double> layer_weight;
      for (const auto& [pidx, act] : hc.member_activations) {
        if (pidx < 0 || pidx >= N) continue;
        const auto& pe = st.pool_meta[static_cast<std::size_t>(pidx)];
        layer_weight[pe.exemplar.layer] += static_cast<double>(std::max(act, 1e-4f));
        ConceptExemplar ex = pe.exemplar;
        ex.activation = act;
        upsert_exemplar_capped(atom.exemplars, ex, kMaxExemplarsPerAtom);
      }
      int best_layer = 0;
      double best_lw = -1.0;
      for (const auto& [l, w] : layer_weight) {
        if (w > best_lw) {
          best_lw = w;
          best_layer = l;
        }
      }
      atom.peak_layer = best_layer;

      // Populate matched-layer silent controls (prefer exact peak_layer first, then others).
      for (int pass = 0; pass < 2; ++pass) {
        for (int sidx : hc.silent_indices) {
          if (static_cast<int>(atom.silent_controls.size()) >= kMaxSilentControlsPerAtom) break;
          if (sidx < 0 || sidx >= N) continue;
          const auto& ex = st.pool_meta[static_cast<std::size_t>(sidx)].exemplar;
          if (pass == 0 && ex.layer != atom.peak_layer) continue;
          if (pass == 1 && ex.layer == atom.peak_layer) continue;
          upsert_silent_capped(atom.silent_controls, ex, atom.peak_layer, kMaxSilentControlsPerAtom);
        }
      }

      if (atom.status == ConceptStatus::Machinery) res.machinery_flagged += 1;
      res.new_atom_ids.push_back(atom.atom_id);
      newly_added_dirs.push_back(atom.direction);
      st.atoms.push_back(std::move(atom));
      res.new_atoms_added += 1;
    }

    // Optionally prune pool entries explained by newly harvested atoms.
    if (req.clear_matched_from_pool && !newly_added_dirs.empty()) {
      std::vector<PoolEntry> kept_meta;
      std::vector<float> kept_vecs;
      kept_meta.reserve(st.pool_meta.size());
      kept_vecs.reserve(st.pool_vectors.size());
      for (int i = 0; i < N; ++i) {
        const float* v = st.pool_vectors.data() + static_cast<std::size_t>(i) * H;
        const double vn = std::sqrt(norm_sq_f32(v, H));
        bool matched = false;
        if (vn > 1e-8) {
          for (const auto& nd : newly_added_dirs) {
            if (dot_f32(v, nd.data(), H) / vn >= static_cast<double>(req.min_cohesion_cos)) {
              matched = true;
              break;
            }
          }
        }
        if (!matched) {
          kept_meta.push_back(st.pool_meta[static_cast<std::size_t>(i)]);
          kept_vecs.insert(kept_vecs.end(), v, v + H);
        }
      }
      st.pool_meta = std::move(kept_meta);
      st.pool_vectors = std::move(kept_vecs);
      save_pool_atomic_locked(st);
    }

    if (res.new_atoms_added > 0) save_library_atomic_locked(st);
    res.total_atoms = static_cast<int>(st.atoms.size());
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 3. Autointerp + Held-Out AUROC + Shuffled-Label Control Falsification ─────────────────────────

AutointerpResult ConceptLibraryService::run_autointerp_falsify(const AutointerpReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  AutointerpResult res;
  res.model_id = req.model_id;
  const std::string describer_id =
      req.describer_model.empty() ? req.model_id : req.describer_model;
  res.describer_model = describer_id;

  if (req.model_id.empty()) {
    res.ok = false;
    res.error = "model_id is required";
    return res;
  }

  struct TargetWork {
    std::string atom_id;
    int firing_count = 0;
    std::vector<std::string> describe_excerpts;
    std::vector<std::string> heldout_pos;
    std::vector<std::string> heldout_neg;
    std::string generated_desc;
    bool skip = false;
    std::string skip_note;
  };

  std::vector<TargetWork> works;
  std::vector<std::string> known_descriptions;

  // Snapshot target atoms and existing descriptions without holding mu_ during GPU inference.
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = ensure_loaded_locked(req.model_id);

    for (const auto& a : st.atoms) {
      if (!a.label.empty()) known_descriptions.push_back(a.label);
    }

    std::unordered_set<std::string> explicit_ids(req.atom_ids.begin(), req.atom_ids.end());
    const int n_desc_req = std::clamp(req.n_describe, 2, 24);
    const int n_pos_req = std::clamp(req.n_pos, 1, 24);
    const int n_neg_req = std::clamp(req.n_neg, 1, 24);

    for (const auto& a : st.atoms) {
      if (static_cast<int>(works.size()) >= std::max(1, req.max_atoms)) break;
      if (!explicit_ids.empty()) {
        if (!explicit_ids.count(a.atom_id)) continue;
      } else {
        if (a.status == ConceptStatus::Machinery) continue;
        if (!req.force_relabel && a.heldout_auroc >= 0.0f && !a.label.empty()) continue;
      }

      TargetWork tw;
      tw.atom_id = a.atom_id;
      tw.firing_count = a.firing_count;

      // Deduplicate firing excerpts preserving strongest-first order.
      std::vector<std::string> unique_pos;
      std::unordered_set<std::string> pos_set;
      for (const auto& ex : a.exemplars) {
        const std::string fmt = format_excerpt(ex);
        if (!fmt.empty() && pos_set.insert(fmt).second) unique_pos.push_back(fmt);
      }

      std::vector<std::string> unique_neg;
      std::unordered_set<std::string> neg_set;
      for (const auto& ex : a.silent_controls) {
        const std::string fmt = format_excerpt(ex);
        if (!fmt.empty() && !pos_set.count(fmt) && neg_set.insert(fmt).second) {
          unique_neg.push_back(fmt);
        }
      }

      const int E = static_cast<int>(unique_pos.size());
      if (E < 2 || unique_neg.empty()) {
        tw.skip = true;
        tw.skip_note = "Insufficient firing exemplars or silent controls for held-out scoring";
      } else {
        int n_desc = 0;
        if (E >= n_desc_req + n_pos_req) {
          n_desc = n_desc_req;
        } else {
          n_desc = std::max(1, std::min(n_desc_req, (E * 3) / 5));
          if (n_desc >= E) n_desc = E - 1;
        }
        const int n_held = std::min(n_pos_req, E - n_desc);
        tw.describe_excerpts.assign(unique_pos.begin(), unique_pos.begin() + n_desc);
        tw.heldout_pos.assign(unique_pos.begin() + n_desc, unique_pos.begin() + n_desc + n_held);
        const int n_neg = std::min(n_neg_req, static_cast<int>(unique_neg.size()));
        tw.heldout_neg.assign(unique_neg.begin(), unique_neg.begin() + n_neg);
      }
      works.push_back(std::move(tw));
    }
  }

  if (works.empty()) {
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  try {
    std::vector<AutointerpItemResult> results(works.size());

    coord_.with_model(describer_id, "concept_autointerp", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      // Phase 1: Deterministic <=12-word description generation for every target atom.
      for (std::size_t idx = 0; idx < works.size(); ++idx) {
        auto& tw = works[idx];
        auto& item = results[idx];
        item.atom_id = tw.atom_id;
        if (tw.skip) {
          item.skipped = true;
          item.note = tw.skip_note;
          continue;
        }

        std::ostringstream oss;
        oss << "Below are excerpts from text. In each one, a single token is marked like [[this]]. "
            << "A hidden feature inside a language model responds strongly to the marked token, "
            << "in its context.\n\n";
        for (std::size_t i = 0; i < tw.describe_excerpts.size(); ++i) {
          oss << (i + 1) << ". " << tw.describe_excerpts[i] << "\n";
        }
        oss << "\nIn at most 12 words, describe what the marked tokens have in common: "
            << "their meaning, their grammatical role, or the situation around them. "
            << "Reply with the description only.";
        const std::string msg = oss.str();

        Prompt p;
        p.raw_text = msg;
        p.messages_json = json::array({json{{"role", "user"}, {"content", msg}}})
                              .dump(-1, ' ', false, json::error_handler_t::replace);
        p.enable_thinking = false;

        GenerateParams gp;
        gp.max_new_tokens = 32;
        gp.think_budget = 0;
        gp.sampling.temperature = 0.0f;
        gp.sampling.top_k = 1;
        gp.stream_taps = false;
        gp.stop_strings = {"\n"};

        const GenerateStats gs = b.generate(p, gp, nullptr, cancel);
        tw.generated_desc = sanitize_description(gs.full_text);
        if (tw.generated_desc.empty()) {
          tw.generated_desc = "unclassified contextual feature";
        }
        item.label = tw.generated_desc;
        known_descriptions.push_back(tw.generated_desc);
      }

      // Resolve binary Yes / No choice token IDs once via encode_plain_text.
      std::vector<int32_t> yes_tok;
      std::vector<int32_t> no_tok;
      {
        const auto y = b.encode_plain_text("Yes");
        const auto n = b.encode_plain_text("No");
        if (!y.empty()) yes_tok.push_back(y.front());
        if (!n.empty()) no_tok.push_back(n.front());
      }

      auto score_margin = [&](const std::string& desc, const std::string& excerpt) -> float {
        const std::string jmsg =
            "A hidden feature of a language model is described as: \"" + desc +
            "\"\n\nExcerpt: " + excerpt +
            "\n\nDoes this description fit the marked token [[...]] in this excerpt? Answer Yes or No.";
        DecisionRequest dr;
        dr.prompt.raw_text = jmsg;
        dr.prompt.messages_json = json::array({json{{"role", "user"}, {"content", jmsg}}})
                                      .dump(-1, ' ', false, json::error_handler_t::replace);
        dr.prompt.enable_thinking = false;
        dr.choices = {DecisionChoice{"Yes", yes_tok}, DecisionChoice{"No", no_tok}};
        dr.return_entropy = false;

        const DecisionResult dr_res = b.eval_decisions(dr);
        if (dr_res.logprobs.size() >= 2) {
          return static_cast<float>(dr_res.logprobs[0] - dr_res.logprobs[1]);
        }
        if (dr_res.probs.size() >= 2) {
          return static_cast<float>(std::log(std::max(dr_res.probs[0], 1e-12)) -
                                    std::log(std::max(dr_res.probs[1], 1e-12)));
        }
        return 0.0f;
      };

      // Deduplicated description pool for shuffled-label control.
      std::vector<std::string> unique_descs;
      std::unordered_set<std::string> dset;
      for (const auto& d : known_descriptions) {
        if (!d.empty() && dset.insert(d).second) unique_descs.push_back(d);
      }

      constexpr const char* kFallbackDistractorA =
          "closing punctuation at the end of a numbered list";
      constexpr const char* kFallbackDistractorB =
          "chemical formulas inside parenthetical molecular citations";

      // Phase 2: Held-out positive/negative AUROC + exact Shuffled-Label Control on same contexts.
      for (std::size_t idx = 0; idx < works.size(); ++idx) {
        const auto& tw = works[idx];
        auto& item = results[idx];
        if (tw.skip) continue;

        std::vector<float> pos_margins;
        std::vector<float> neg_margins;
        pos_margins.reserve(tw.heldout_pos.size());
        neg_margins.reserve(tw.heldout_neg.size());
        for (const auto& ctx : tw.heldout_pos) {
          pos_margins.push_back(score_margin(tw.generated_desc, ctx));
        }
        for (const auto& ctx : tw.heldout_neg) {
          neg_margins.push_back(score_margin(tw.generated_desc, ctx));
        }

        // Pick a deterministic mismatched description from another atom (or fallback distractor).
        std::vector<std::string> other_descs;
        for (const auto& d : unique_descs) {
          if (d != tw.generated_desc) other_descs.push_back(d);
        }
        std::string shuffled_desc;
        if (!other_descs.empty()) {
          const std::size_t pick =
              static_cast<std::size_t>(fnv1a_64(tw.atom_id) % other_descs.size());
          shuffled_desc = other_descs[pick];
        } else {
          shuffled_desc = (tw.generated_desc == kFallbackDistractorA) ? kFallbackDistractorB
                                                                      : kFallbackDistractorA;
        }

        std::vector<float> shuf_pos;
        std::vector<float> shuf_neg;
        shuf_pos.reserve(tw.heldout_pos.size());
        shuf_neg.reserve(tw.heldout_neg.size());
        for (const auto& ctx : tw.heldout_pos) {
          shuf_pos.push_back(score_margin(shuffled_desc, ctx));
        }
        for (const auto& ctx : tw.heldout_neg) {
          shuf_neg.push_back(score_margin(shuffled_desc, ctx));
        }

        item.n_eval_pos = static_cast<int>(pos_margins.size());
        item.n_eval_neg = static_cast<int>(neg_margins.size());
        item.heldout_auroc = NonverbalEngine::compute_auroc(pos_margins, neg_margins);
        item.shuffled_control_auroc = NonverbalEngine::compute_auroc(shuf_pos, shuf_neg);
        item.status = NonverbalEngine::classify_autointerp_status(
            tw.firing_count, item.heldout_auroc, item.shuffled_control_auroc);
      }
      return 0;
    });

    // Commit updated descriptions, AUROC scores, and classifications atomically.
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& st = ensure_loaded_locked(req.model_id);
      bool dirty = false;
      for (const auto& item : results) {
        if (item.skipped) continue;
        res.processed += 1;
        if (item.status == ConceptStatus::Verified) res.verified_count += 1;
        else if (item.status == ConceptStatus::Xeno) res.xeno_count += 1;
        else res.candidate_count += 1;

        for (auto& a : st.atoms) {
          if (a.atom_id != item.atom_id) continue;
          a.label = item.label;
          a.describer_model = describer_id;
          a.heldout_auroc = item.heldout_auroc;
          a.shuffled_control_auroc = item.shuffled_control_auroc;
          a.n_eval_pos = item.n_eval_pos;
          a.n_eval_neg = item.n_eval_neg;
          a.status = item.status;
          dirty = true;
          break;
        }
      }
      if (dirty) save_library_atomic_locked(st);
    }

    res.items = std::move(results);
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 4. Causal Knockout Verification ───────────────────────────────────────────────────────────────

KnockoutVerifyResult ConceptLibraryService::verify_knockout(const KnockoutVerifyReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  KnockoutVerifyResult res;
  res.model_id = req.model_id;
  res.atom_id = req.atom_id;

  if (req.model_id.empty() || req.atom_id.empty() || req.prompt.empty()) {
    res.ok = false;
    res.error = "model_id, atom_id, and prompt are required";
    return res;
  }

  std::vector<float> atom_dir;
  std::string atom_label;
  int peak_layer = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = ensure_loaded_locked(req.model_id);
    bool found = false;
    for (const auto& a : st.atoms) {
      if (a.atom_id == req.atom_id) {
        atom_dir = a.direction;
        atom_label = a.label;
        peak_layer = a.peak_layer;
        found = true;
        break;
      }
    }
    if (!found) {
      res.ok = false;
      res.error = "Atom not found: " + req.atom_id;
      return res;
    }
  }

  if (atom_dir.size() < 2) {
    res.ok = false;
    res.error = "Atom direction vector is empty or invalid";
    return res;
  }

  const uint64_t ctrl_seed = fnv1a_64(req.model_id + ":" + req.atom_id) ^ 0x9E3779B97F4A7C15ULL;
  const std::vector<float> ctrl_dir =
      NonverbalEngine::make_matched_orthogonal_control(atom_dir, ctrl_seed);

  const int half_win = std::max(0, req.layer_half_window);
  const int max_toks = std::clamp(req.max_tokens, 1, 256);
  const float strength = (req.strength > 0.0f) ? req.strength : 1.0f;

  try {
    const auto saved_locks = coord_.armed_sculpt_locks(req.model_id);

    coord_.with_model(req.model_id, "concept_knockout_verify",
                      [&](ModelBackend& b, std::atomic<bool>& cancel) {
                        const ModelInfo mi = b.info();
                        const int layer_start = std::max(0, peak_layer - half_win);
                        const int layer_end =
                            (mi.num_layers > 0)
                                ? std::clamp(peak_layer + half_win, layer_start, mi.num_layers - 1)
                                : (peak_layer + half_win);
                        res.layer_start = layer_start;
                        res.layer_end = layer_end;

                        // RAII guard guarantees armed sculpt locks are always restored cleanly.
                        struct LockRestoreGuard {
                          ModelBackend& backend;
                          std::vector<SculptLockSpec> prev;
                          ~LockRestoreGuard() {
                            try {
                              backend.set_sculpt_locks(prev);
                            } catch (...) {
                            }
                          }
                        } restore_guard{b, saved_locks};

                        b.set_sculpt_locks({});

                        // Seed backend's last_prompt_ids_ with deterministic greedy 1-token pass
                        // so branch_steer works reliably even on a freshly loaded model.
                        Prompt seed_p;
                        seed_p.raw_text = req.prompt;
                        seed_p.enable_thinking = false;
                        GenerateParams seed_gp;
                        seed_gp.max_new_tokens = 1;
                        seed_gp.think_budget = 0;
                        seed_gp.sampling.temperature = 0.0f;
                        seed_gp.sampling.top_k = 1;
                        seed_gp.stream_taps = false;
                        const GenerateStats seed_st = b.generate(seed_p, seed_gp, nullptr, cancel);

                        int bpos = req.pos;
                        if (bpos <= 0) {
                          bpos = (seed_st.prompt_tokens > 0) ? seed_st.prompt_tokens : 0;
                        } else if (seed_st.prompt_tokens > 0) {
                          bpos = std::min(bpos, seed_st.prompt_tokens);
                        }
                        res.branch_pos = bpos;

                        SculptLockSpec ablate_lock;
                        ablate_lock.id = "knockout_" + req.atom_id;
                        ablate_lock.label = atom_label.empty() ? req.atom_id : atom_label;
                        ablate_lock.direction = atom_dir;
                        ablate_lock.strength = strength;
                        ablate_lock.directional_ablate = true;
                        ablate_lock.layer_start = layer_start;
                        ablate_lock.layer_end = layer_end;
                        ablate_lock.origin = "concept_knockout";

                        SculptLockSpec ctrl_lock = ablate_lock;
                        ctrl_lock.id = "knockout_ctrl_" + req.atom_id;
                        ctrl_lock.label = "matched_orthogonal_control";
                        ctrl_lock.direction = ctrl_dir;

                        // 1. Unsteered baseline branch
                        BranchSteerReq br_base;
                        br_base.branch_pos = bpos;
                        br_base.mode = "sustained";
                        br_base.max_tokens = max_toks;
                        const BranchSteerResult out_base = b.branch_steer(br_base);

                        // 2. Directional ablation branch on atom direction
                        BranchSteerReq br_abl = br_base;
                        br_abl.pins = {ablate_lock};
                        const BranchSteerResult out_abl = b.branch_steer(br_abl);

                        // 3. Matched-norm random orthogonal control branch
                        BranchSteerReq br_ctrl = br_base;
                        br_ctrl.pins = {ctrl_lock};
                        const BranchSteerResult out_ctrl = b.branch_steer(br_ctrl);

                        res.baseline_text = out_base.text;
                        res.ablated_text = out_abl.text;
                        res.control_text = out_ctrl.text;
                        res.token_divergence_ablated = compute_token_divergence(
                            out_base.token_ids, out_base.text, out_abl.token_ids, out_abl.text);
                        res.token_divergence_control = compute_token_divergence(
                            out_base.token_ids, out_base.text, out_ctrl.token_ids, out_ctrl.text);

                        // Evaluate sequence NLL shift on baseline continuation under empty vs
                        // ablated vs control locks (cross-entropy delta approximates KL shift).
                        std::vector<int32_t> eval_seq = b.encode_plain_text(req.prompt);
                        if (!out_base.token_ids.empty()) {
                          eval_seq.insert(eval_seq.end(), out_base.token_ids.begin(),
                                          out_base.token_ids.end());
                        } else if (!out_base.text.empty()) {
                          const auto cont = b.encode_plain_text(out_base.text);
                          eval_seq.insert(eval_seq.end(), cont.begin(), cont.end());
                        }

                        double nll_delta_abl = 0.0;
                        double nll_delta_ctrl = 0.0;
                        if (eval_seq.size() >= 2) {
                          try {
                            b.set_sculpt_locks({});
                            const double nll_base = b.eval_nll(eval_seq);
                            b.set_sculpt_locks({ablate_lock});
                            const double nll_abl = b.eval_nll(eval_seq);
                            b.set_sculpt_locks({ctrl_lock});
                            const double nll_ctrl = b.eval_nll(eval_seq);
                            if (std::isfinite(nll_base) && std::isfinite(nll_abl) &&
                                std::isfinite(nll_ctrl)) {
                              res.baseline_nll = static_cast<float>(nll_base);
                              res.ablated_nll = static_cast<float>(nll_abl);
                              res.control_nll = static_cast<float>(nll_ctrl);
                              nll_delta_abl = std::fabs(nll_abl - nll_base);
                              nll_delta_ctrl = std::fabs(nll_ctrl - nll_base);
                            }
                          } catch (...) {
                          }
                        }

                        if (nll_delta_abl > 1e-6 || nll_delta_ctrl > 1e-6) {
                          res.causal_kl_delta = static_cast<float>(nll_delta_abl);
                          res.control_kl_delta = static_cast<float>(nll_delta_ctrl);
                        } else {
                          res.causal_kl_delta = res.token_divergence_ablated;
                          res.control_kl_delta = res.token_divergence_control;
                        }

                        res.causal_ratio =
                            res.causal_kl_delta / std::max(res.control_kl_delta, 1e-4f);
                        res.causal_verified =
                            (res.causal_kl_delta > 0.05f && res.causal_ratio >= 2.0f);
                        return 0;
                      });

    // Persist causal verification metrics on the atom.
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& st = ensure_loaded_locked(req.model_id);
      for (auto& a : st.atoms) {
        if (a.atom_id != req.atom_id) continue;
        a.causal_verified = res.causal_verified;
        a.causal_kl_delta = res.causal_kl_delta;
        a.control_kl_delta = res.control_kl_delta;
        a.causal_ratio = res.causal_ratio;
        save_library_atomic_locked(st);
        break;
      }
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 5. Project Atom to Xenobrane ──────────────────────────────────────────────────────────────────

ProjectAtomXenobraneResult ConceptLibraryService::project_to_xenobrane(
    const ProjectAtomXenobraneReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  ProjectAtomXenobraneResult res;
  res.model_id = req.model_id;
  res.atom_id = req.atom_id;
  res.bundle_id = req.bundle_id;

  if (req.model_id.empty() || req.atom_id.empty() || req.bundle_id.empty()) {
    res.ok = false;
    res.error = "model_id, atom_id, and bundle_id are required";
    return res;
  }

  std::vector<float> atom_dir;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = ensure_loaded_locked(req.model_id);
    bool found = false;
    for (const auto& a : st.atoms) {
      if (a.atom_id == req.atom_id) {
        atom_dir = a.direction;
        found = true;
        break;
      }
    }
    if (!found) {
      res.ok = false;
      res.error = "Atom not found: " + req.atom_id;
      return res;
    }
  }

  try {
    const auto bundle = xeno_.load_bundle(req.bundle_id);
    if (!bundle) {
      res.ok = false;
      res.error = "Failed to load Xenobrane bundle: " + req.bundle_id;
      return res;
    }

    const XenobraneMemberModel* member = nullptr;
    for (const auto& mm : bundle->members) {
      if (mm.model_id == req.model_id) {
        member = &mm;
        break;
      }
    }
    if (!member) {
      res.ok = false;
      res.error = "Model '" + req.model_id + "' not present in bundle '" + req.bundle_id + "'";
      return res;
    }

    const int H = member->hidden_dim;
    const int K = static_cast<int>(bundle->k_dim);
    if (H <= 0 || K <= 0 || static_cast<int>(atom_dir.size()) != H) {
      res.ok = false;
      res.error = "Dimension mismatch between atom direction (" +
                  std::to_string(atom_dir.size()) + ") and bundle member hidden_dim (" +
                  std::to_string(H) + ")";
      return res;
    }

    const int tap_idx = std::clamp(member->optimal_tap_index, 0, std::max(0, member->num_taps - 1));
    const std::size_t w_off = static_cast<std::size_t>(tap_idx) * static_cast<std::size_t>(H) *
                              static_cast<std::size_t>(K);
    if (member->w_pk.size() < w_off + static_cast<std::size_t>(H) * static_cast<std::size_t>(K)) {
      res.ok = false;
      res.error = "Member W_PK matrix is truncated";
      return res;
    }

    // Ensure unit norm for exact out-of-brane energy accounting.
    std::vector<float> u = atom_dir;
    if (!normalize_unit(u)) {
      res.ok = false;
      res.error = "Atom direction has zero norm";
      return res;
    }

    // Linear directional projection z_raw = u @ W_PK ([H] @ [H, K] -> [K]), dynamic K (64/256/512+).
    const float* w_pk = member->w_pk.data() + w_off;
    std::vector<float> z_raw(static_cast<std::size_t>(K), 0.0f);
    double z_n2 = 0.0;
    for (int k = 0; k < K; ++k) {
      double acc = 0.0;
      for (int i = 0; i < H; ++i) {
        acc += static_cast<double>(u[static_cast<std::size_t>(i)]) *
               static_cast<double>(w_pk[static_cast<std::size_t>(i) * K + k]);
      }
      z_raw[static_cast<std::size_t>(k)] = static_cast<float>(acc);
      z_n2 += acc * acc;
    }

    // Reconstruct in-brane component u_in via ridge pseudoinverse W_PK^+ if present, else W_PK z_raw.
    std::vector<float> u_in(static_cast<std::size_t>(H), 0.0f);
    const std::size_t pinv_off =
        static_cast<std::size_t>(tap_idx) * static_cast<std::size_t>(K) * static_cast<std::size_t>(H);
    const bool has_pinv =
        member->w_pk_pinv.size() >= pinv_off + static_cast<std::size_t>(K) * static_cast<std::size_t>(H);
    if (has_pinv) {
      const float* pinv = member->w_pk_pinv.data() + pinv_off;
      for (int i = 0; i < H; ++i) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(z_raw[static_cast<std::size_t>(k)]) *
                 static_cast<double>(pinv[static_cast<std::size_t>(k) * H + i]);
        }
        u_in[static_cast<std::size_t>(i)] = static_cast<float>(acc);
      }
    } else {
      for (int i = 0; i < H; ++i) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(w_pk[static_cast<std::size_t>(i) * K + k]) *
                 static_cast<double>(z_raw[static_cast<std::size_t>(k)]);
        }
        u_in[static_cast<std::size_t>(i)] = static_cast<float>(acc);
      }
    }

    double perp_n2 = 0.0;
    for (int i = 0; i < H; ++i) {
      const double diff =
          static_cast<double>(u[static_cast<std::size_t>(i)]) -
          static_cast<double>(u_in[static_cast<std::size_t>(i)]);
      perp_n2 += diff * diff;
    }

    res.k_dim = K;
    res.tap_index = tap_idx;
    res.in_brane_norm = static_cast<float>(std::sqrt(z_n2));
    res.out_of_brane_ratio = static_cast<float>(std::sqrt(std::clamp(perp_n2, 0.0, 1.0)));

    res.z_proj = z_raw;
    const bool z_valid = normalize_unit(res.z_proj);

    const int C = static_cast<int>(bundle->concept_count);
    const int top_k = std::clamp(req.top_k_concepts, 1, std::max(1, C));
    std::vector<std::string> nearest_names;

    if (z_valid && C > 0 && static_cast<int>(bundle->u_xeno.size()) >= C * K) {
      std::vector<std::pair<int, float>> scores;
      scores.reserve(static_cast<std::size_t>(C));
      for (int c = 0; c < C; ++c) {
        const float* row = bundle->u_xeno.data() + static_cast<std::size_t>(c) * K;
        const double rn = std::sqrt(norm_sq_f32(row, K));
        const float cos_v =
            (rn > 1e-8) ? static_cast<float>(dot_f32(res.z_proj.data(), row, K) / rn) : 0.0f;
        scores.emplace_back(c, cos_v);
      }
      const int k_use = std::min(top_k, C);
      std::partial_sort(scores.begin(), scores.begin() + k_use, scores.end(),
                        [](const auto& a, const auto& b) { return a.second > b.second; });
      res.nearest_concepts.reserve(static_cast<std::size_t>(k_use));
      nearest_names.reserve(static_cast<std::size_t>(k_use));
      for (int i = 0; i < k_use; ++i) {
        const int cid = scores[static_cast<std::size_t>(i)].first;
        const std::string cname =
            (cid < static_cast<int>(bundle->concepts.size()))
                ? bundle->concepts[static_cast<std::size_t>(cid)].name
                : ("concept_" + std::to_string(cid));
        res.nearest_concepts.emplace_back(cname, scores[static_cast<std::size_t>(i)].second);
        nearest_names.push_back(cname);
      }

      // Cross-model resonance against every other member family's u_aligned [C, K].
      for (const auto& other : bundle->members) {
        if (other.model_id == req.model_id) continue;
        if (static_cast<int>(other.u_aligned.size()) < C * K) continue;
        int best_c = 0;
        float best_cos = -2.0f;
        for (int c = 0; c < C; ++c) {
          const float* row = other.u_aligned.data() + static_cast<std::size_t>(c) * K;
          const double rn = std::sqrt(norm_sq_f32(row, K));
          const float cv =
              (rn > 1e-8) ? static_cast<float>(dot_f32(res.z_proj.data(), row, K) / rn) : 0.0f;
          if (cv > best_cos) {
            best_cos = cv;
            best_c = c;
          }
        }
        XenoModelResonance xr;
        xr.model_id = other.model_id;
        xr.display_name = other.display_name;
        xr.top_concept = (best_c < static_cast<int>(bundle->concepts.size()))
                             ? bundle->concepts[static_cast<std::size_t>(best_c)].name
                             : ("concept_" + std::to_string(best_c));
        xr.max_cosine = best_cos;
        res.cross_model_resonance.push_back(std::move(xr));
      }
    }

    // Update atom metadata and persist atomically.
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& st = ensure_loaded_locked(req.model_id);
      for (auto& a : st.atoms) {
        if (a.atom_id != req.atom_id) continue;
        a.out_of_brane_ratio = res.out_of_brane_ratio;
        a.last_xenobrane_bundle = req.bundle_id;
        a.nearest_xeno_concepts = nearest_names;
        save_library_atomic_locked(st);
        break;
      }
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── Management & Query Methods ────────────────────────────────────────────────────────────────────

ConceptLibrarySummary ConceptLibraryService::summary(const std::string& model_id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto& st = ensure_loaded_locked(model_id);

  ConceptLibrarySummary s;
  s.model_id = st.model_id;
  s.hidden_dim = st.hidden_dim;
  s.total_atoms = static_cast<int>(st.atoms.size());
  s.pool_size = static_cast<int>(st.pool_meta.size());
  s.total_tokens_observed = st.total_tokens_observed;
  s.privileged_dims = st.privileged_dims;

  double sum_auroc = 0.0;
  double sum_shuf = 0.0;
  int n_auroc = 0;
  int n_shuf = 0;
  for (const auto& a : st.atoms) {
    switch (a.status) {
      case ConceptStatus::Candidate: ++s.candidate_count; break;
      case ConceptStatus::Verified:  ++s.verified_count; break;
      case ConceptStatus::Xeno:      ++s.xeno_count; break;
      case ConceptStatus::Machinery: ++s.machinery_count; break;
    }
    if (a.causal_verified) ++s.causal_verified_count;
    if (a.heldout_auroc >= 0.0f) {
      sum_auroc += static_cast<double>(a.heldout_auroc);
      ++n_auroc;
    }
    if (a.shuffled_control_auroc >= 0.0f) {
      sum_shuf += static_cast<double>(a.shuffled_control_auroc);
      ++n_shuf;
    }
  }
  if (n_auroc > 0) s.mean_heldout_auroc = static_cast<float>(sum_auroc / n_auroc);
  if (n_shuf > 0) s.mean_shuffled_auroc = static_cast<float>(sum_shuf / n_shuf);
  return s;
}

std::vector<ConceptAtom> ConceptLibraryService::list_atoms(
    const std::string& model_id, std::optional<ConceptStatus> filter_status,
    bool include_directions) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto& st = ensure_loaded_locked(model_id);
  std::vector<ConceptAtom> out;
  out.reserve(st.atoms.size());
  for (const auto& a : st.atoms) {
    if (filter_status.has_value() && a.status != *filter_status) continue;
    ConceptAtom copy = a;
    if (!include_directions) copy.direction.clear();
    out.push_back(std::move(copy));
  }
  return out;
}

std::optional<ConceptAtom> ConceptLibraryService::get_atom(const std::string& model_id,
                                                           const std::string& atom_id,
                                                           bool include_direction) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto& st = ensure_loaded_locked(model_id);
  for (const auto& a : st.atoms) {
    if (a.atom_id == atom_id) {
      ConceptAtom copy = a;
      if (!include_direction) copy.direction.clear();
      return copy;
    }
  }
  return std::nullopt;
}

std::string ConceptLibraryService::upsert_atom(const std::string& model_id, ConceptAtom atom) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& st = ensure_loaded_locked(model_id);
  atom.model_id = model_id;
  if (!atom.direction.empty()) {
    normalize_unit(atom.direction);
    atom.hidden_dim = static_cast<int>(atom.direction.size());
    if (st.hidden_dim <= 0) st.hidden_dim = atom.hidden_dim;
  }
  if (atom.atom_id.empty()) {
    atom.atom_id = format_atom_id(st.next_atom_seq++);
  }
  if (atom.exemplars.size() > static_cast<std::size_t>(kMaxExemplarsPerAtom)) {
    atom.exemplars.resize(static_cast<std::size_t>(kMaxExemplarsPerAtom));
  }
  if (atom.silent_controls.size() > static_cast<std::size_t>(kMaxSilentControlsPerAtom)) {
    atom.silent_controls.resize(static_cast<std::size_t>(kMaxSilentControlsPerAtom));
  }

  const std::string id = atom.atom_id;
  bool replaced = false;
  for (auto& existing : st.atoms) {
    if (existing.atom_id == id) {
      existing = std::move(atom);
      replaced = true;
      break;
    }
  }
  if (!replaced) st.atoms.push_back(std::move(atom));
  save_library_atomic_locked(st);
  return id;
}

bool ConceptLibraryService::update_atom_label(const std::string& model_id,
                                              const std::string& atom_id,
                                              const std::string& label,
                                              std::optional<ConceptStatus> status) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& st = ensure_loaded_locked(model_id);
  for (auto& a : st.atoms) {
    if (a.atom_id != atom_id) continue;
    a.label = label;
    if (status.has_value()) a.status = *status;
    save_library_atomic_locked(st);
    return true;
  }
  return false;
}

bool ConceptLibraryService::delete_atom(const std::string& model_id, const std::string& atom_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& st = ensure_loaded_locked(model_id);
  auto it = std::find_if(st.atoms.begin(), st.atoms.end(),
                         [&](const ConceptAtom& a) { return a.atom_id == atom_id; });
  if (it == st.atoms.end()) return false;
  st.atoms.erase(it);
  save_library_atomic_locked(st);
  return true;
}

void ConceptLibraryService::clear_pool(const std::string& model_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& st = ensure_loaded_locked(model_id);
  st.pool_meta.clear();
  st.pool_vectors.clear();
  save_pool_atomic_locked(st);
}

void ConceptLibraryService::reload_from_disk(const std::string& model_id) {
  std::lock_guard<std::mutex> lk(mu_);
  libs_.erase(model_id);
  (void)ensure_loaded_locked(model_id);
}

// ── JSON Serializers ──────────────────────────────────────────────────────────────────────────────

nlohmann::json ConceptLibraryService::atom_to_json(const ConceptAtom& a, bool include_direction) {
  json ex_arr = json::array();
  for (const auto& ex : a.exemplars) ex_arr.push_back(exemplar_to_json(ex));
  json sil_arr = json::array();
  for (const auto& sc : a.silent_controls) sil_arr.push_back(exemplar_to_json(sc));

  json obj = {
      {"atom_id", a.atom_id},
      {"model_id", a.model_id},
      {"hidden_dim", a.hidden_dim},
      {"status", concept_status_to_string(a.status)},
      {"label", a.label},
      {"describer_model", a.describer_model},
      {"peak_layer", a.peak_layer},
      {"firing_count", a.firing_count},
      {"firing_freq", a.firing_freq},
      {"mean_unexplained_energy", a.mean_unexplained_energy},
      {"heldout_auroc", a.heldout_auroc},
      {"shuffled_control_auroc", a.shuffled_control_auroc},
      {"n_eval_pos", a.n_eval_pos},
      {"n_eval_neg", a.n_eval_neg},
      {"causal_verified", a.causal_verified},
      {"causal_kl_delta", a.causal_kl_delta},
      {"control_kl_delta", a.control_kl_delta},
      {"causal_ratio", a.causal_ratio},
      {"out_of_brane_ratio", a.out_of_brane_ratio},
      {"last_xenobrane_bundle", a.last_xenobrane_bundle},
      {"nearest_xeno_concepts", a.nearest_xeno_concepts},
      {"exemplars", std::move(ex_arr)},
      {"silent_controls", std::move(sil_arr)},
  };
  if (include_direction) obj["direction"] = a.direction;
  return obj;
}

nlohmann::json ConceptLibraryService::summary_to_json(const ConceptLibrarySummary& s) {
  json priv = json::array();
  for (const auto& p : s.privileged_dims) priv.push_back(priv_to_json(p));
  return json{
      {"model_id", s.model_id},
      {"hidden_dim", s.hidden_dim},
      {"total_atoms", s.total_atoms},
      {"candidate_count", s.candidate_count},
      {"verified_count", s.verified_count},
      {"xeno_count", s.xeno_count},
      {"machinery_count", s.machinery_count},
      {"causal_verified_count", s.causal_verified_count},
      {"pool_size", s.pool_size},
      {"total_tokens_observed", s.total_tokens_observed},
      {"privileged_dims", std::move(priv)},
      {"mean_heldout_auroc", s.mean_heldout_auroc},
      {"mean_shuffled_auroc", s.mean_shuffled_auroc},
  };
}

nlohmann::json ConceptLibraryService::decompose_to_json(const DecomposeResult& r) {
  json pts = json::array();
  for (const auto& pt : r.points) {
    json ta = json::array();
    for (const auto& [aid, act] : pt.top_atoms) {
      ta.push_back(json{{"atom_id", aid}, {"activation", act}});
    }
    pts.push_back(json{
        {"pos", pt.pos},
        {"token", pt.token},
        {"layer", pt.layer},
        {"verbal_share", pt.verbal_share},
        {"sink_share", pt.sink_share},
        {"known_atom_share", pt.known_atom_share},
        {"unexplained_share", pt.unexplained_share},
        {"top_atoms", std::move(ta)},
    });
  }
  json priv = json::array();
  for (const auto& p : r.privileged_dims) priv.push_back(priv_to_json(p));
  return json{
      {"ok", r.ok},
      {"error", r.error},
      {"model_id", r.model_id},
      {"prompt", r.prompt},
      {"layer", r.layer},
      {"hidden_dim", r.hidden_dim},
      {"points", std::move(pts)},
      {"mean_verbal_share", r.mean_verbal_share},
      {"mean_sink_share", r.mean_sink_share},
      {"mean_known_atom_share", r.mean_known_atom_share},
      {"mean_unexplained_share", r.mean_unexplained_share},
      {"privileged_dims", std::move(priv)},
      {"pool_appended", r.pool_appended},
      {"pool_size", r.pool_size},
      {"elapsed_ms", r.elapsed_ms},
  };
}

nlohmann::json ConceptLibraryService::harvest_to_json(const HarvestResult& r) {
  return json{
      {"ok", r.ok},
      {"error", r.error},
      {"model_id", r.model_id},
      {"pool_analyzed", r.pool_analyzed},
      {"new_atoms_added", r.new_atoms_added},
      {"machinery_flagged", r.machinery_flagged},
      {"total_atoms", r.total_atoms},
      {"new_atom_ids", r.new_atom_ids},
      {"elapsed_ms", r.elapsed_ms},
  };
}

nlohmann::json ConceptLibraryService::autointerp_to_json(const AutointerpResult& r) {
  json items = json::array();
  for (const auto& it : r.items) {
    items.push_back(json{
        {"atom_id", it.atom_id},
        {"label", it.label},
        {"status", concept_status_to_string(it.status)},
        {"heldout_auroc", it.heldout_auroc},
        {"shuffled_control_auroc", it.shuffled_control_auroc},
        {"n_eval_pos", it.n_eval_pos},
        {"n_eval_neg", it.n_eval_neg},
        {"skipped", it.skipped},
        {"note", it.note},
    });
  }
  return json{
      {"ok", r.ok},
      {"error", r.error},
      {"model_id", r.model_id},
      {"describer_model", r.describer_model},
      {"processed", r.processed},
      {"verified_count", r.verified_count},
      {"xeno_count", r.xeno_count},
      {"candidate_count", r.candidate_count},
      {"items", std::move(items)},
      {"elapsed_ms", r.elapsed_ms},
  };
}

nlohmann::json ConceptLibraryService::knockout_to_json(const KnockoutVerifyResult& r) {
  return json{
      {"ok", r.ok},
      {"error", r.error},
      {"model_id", r.model_id},
      {"atom_id", r.atom_id},
      {"branch_pos", r.branch_pos},
      {"layer_start", r.layer_start},
      {"layer_end", r.layer_end},
      {"baseline_text", r.baseline_text},
      {"ablated_text", r.ablated_text},
      {"control_text", r.control_text},
      {"baseline_nll", r.baseline_nll},
      {"ablated_nll", r.ablated_nll},
      {"control_nll", r.control_nll},
      {"token_divergence_ablated", r.token_divergence_ablated},
      {"token_divergence_control", r.token_divergence_control},
      {"causal_kl_delta", r.causal_kl_delta},
      {"control_kl_delta", r.control_kl_delta},
      {"causal_ratio", r.causal_ratio},
      {"causal_verified", r.causal_verified},
      {"elapsed_ms", r.elapsed_ms},
  };
}

nlohmann::json ConceptLibraryService::xenobrane_project_to_json(
    const ProjectAtomXenobraneResult& r) {
  json nc = json::array();
  for (const auto& [name, cos_v] : r.nearest_concepts) {
    nc.push_back(json{{"concept", name}, {"cosine", cos_v}});
  }
  json cmr = json::array();
  for (const auto& mr : r.cross_model_resonance) {
    cmr.push_back(json{
        {"model_id", mr.model_id},
        {"display_name", mr.display_name},
        {"top_concept", mr.top_concept},
        {"max_cosine", mr.max_cosine},
    });
  }
  return json{
      {"ok", r.ok},
      {"error", r.error},
      {"model_id", r.model_id},
      {"atom_id", r.atom_id},
      {"bundle_id", r.bundle_id},
      {"k_dim", r.k_dim},
      {"tap_index", r.tap_index},
      {"in_brane_norm", r.in_brane_norm},
      {"out_of_brane_ratio", r.out_of_brane_ratio},
      {"z_proj", r.z_proj},
      {"nearest_concepts", std::move(nc)},
      {"cross_model_resonance", std::move(cmr)},
      {"elapsed_ms", r.elapsed_ms},
  };
}

}  // namespace autobrane
