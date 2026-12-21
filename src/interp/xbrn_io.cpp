#include "autobrane/xenobrane.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace autobrane {

namespace {

template <typename T>
void read_pod(std::ifstream& ifs, T& val) {
  ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
  if (!ifs.good()) throw std::runtime_error("Unexpected EOF reading XBRN file");
}

template <typename T>
void read_vec(std::ifstream& ifs, std::vector<T>& vec, std::size_t n) {
  vec.resize(n);
  if (n > 0) {
    ifs.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (!ifs.good()) throw std::runtime_error("Unexpected EOF reading XBRN array");
  }
}

template <typename T>
void write_pod(std::ofstream& ofs, const T& val) {
  ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
void write_vec(std::ofstream& ofs, const std::vector<T>& vec) {
  if (!vec.empty()) {
    ofs.write(reinterpret_cast<const char*>(vec.data()),
              static_cast<std::streamsize>(vec.size() * sizeof(T)));
  }
}

}  // namespace

XbrnV1Pack load_xbrn_v1(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open XBRN v1 pack: " + path.string());

  char magic[4] = {};
  ifs.read(magic, 4);
  if (!ifs.good() || std::memcmp(magic, "XBRN", 4) != 0) {
    throw std::runtime_error("Invalid XBRN magic in " + path.string());
  }

  uint32_t hdr[7] = {};
  ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!ifs.good()) throw std::runtime_error("Truncated XBRN v1 header");

  XbrnV1Pack p;
  p.version = hdr[0];
  p.concept_count = hdr[1];
  p.k_dim = hdr[2];
  p.num_taps = hdr[3];
  p.hidden_dim = hdr[4];
  p.flags = hdr[5];
  const uint32_t meta_bytes = hdr[6];

  if (p.version != 1) {
    throw std::runtime_error("Expected XBRN v1, found version " + std::to_string(p.version));
  }
  if (p.num_taps == 0 || p.num_taps > 64 || p.concept_count == 0 || p.k_dim == 0 ||
      p.hidden_dim == 0) {
    throw std::runtime_error("Invalid XBRN v1 dimensions in " + path.string());
  }

  const std::size_t C = p.concept_count;
  const std::size_t K = p.k_dim;
  const std::size_t T = p.num_taps;
  const std::size_t H = p.hidden_dim;

  read_vec(ifs, p.tap_blocks, T);
  read_vec(ifs, p.probe_cos, T);
  read_vec(ifs, p.lon, C);
  read_vec(ifs, p.lat, C);
  read_vec(ifs, p.canopy_h, C);
  read_vec(ifs, p.u_xeno, C * K);
  read_vec(ifs, p.mu_x, T * H);
  read_vec(ifs, p.w_pk, T * H * K);
  read_vec(ifs, p.mu_t, T * K);

  std::string meta_str(meta_bytes, '\0');
  if (meta_bytes > 0) {
    ifs.read(meta_str.data(), static_cast<std::streamsize>(meta_bytes));
    const auto meta = nlohmann::json::parse(meta_str);
    p.fam_tag = meta.value("fam_tag", "");
    p.mode = meta.value("mode", "");
    if (meta.contains("tap_labels") && meta["tap_labels"].is_array()) {
      for (const auto& s : meta["tap_labels"]) p.tap_labels.push_back(s.get<std::string>());
    }
    if (meta.contains("domains") && meta["domains"].is_array()) {
      for (const auto& d : meta["domains"]) {
        DomainMeta dm;
        dm.name = d.value("n", "");
        dm.color_hex = d.value("c", "#94a3b8");
        dm.lon = d.value("lon", 0.0f);
        dm.lat = d.value("lat", 0.0f);
        p.domains.push_back(std::move(dm));
      }
    }
    if (meta.contains("concepts") && meta["concepts"].is_array()) {
      std::unordered_map<std::string, int> dom_by_name;
      for (int di = 0; di < static_cast<int>(p.domains.size()); ++di) {
        dom_by_name[p.domains[di].name] = di;
      }
      int cid = 0;
      for (const auto& c : meta["concepts"]) {
        ConceptMeta cm;
        cm.id = cid++;
        cm.name = c.value("n", "");
        cm.full_name = c.value("fn", cm.name);
        if (c.contains("d")) {
          if (c["d"].is_number_integer()) {
            cm.domain_id = c["d"].get<int>();
          } else if (c["d"].is_string()) {
            const auto dn = c["d"].get<std::string>();
            auto dit = dom_by_name.find(dn);
            if (dit != dom_by_name.end()) {
              cm.domain_id = dit->second;
            } else {
              cm.domain_id = static_cast<int>(p.domains.size());
              dom_by_name[dn] = cm.domain_id;
              p.domains.push_back(DomainMeta{dn, "#94a3b8", 0.0f, 0.0f});
            }
          }
        }
        if (c.contains("x")) {
          if (c["x"].is_boolean()) cm.is_xeno = c["x"].get<bool>();
          else if (c["x"].is_number_integer()) cm.is_xeno = (c["x"].get<int>() != 0);
        }
        p.concepts.push_back(std::move(cm));
      }
    }
  }
  if (p.tap_labels.size() != T) {
    p.tap_labels.clear();
    for (std::size_t i = 0; i < T; ++i) {
      p.tap_labels.push_back("L" + std::to_string(p.tap_blocks[i]));
    }
  }
  return p;
}

void save_xbrn_v1(const XbrnV1Pack& p, const std::filesystem::path& path) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());

  nlohmann::json meta;
  meta["fam_tag"] = p.fam_tag;
  meta["mode"] = p.mode;
  meta["tap_labels"] = p.tap_labels;
  meta["domains"] = nlohmann::json::array();
  for (const auto& d : p.domains) {
    meta["domains"].push_back({{"n", d.name}, {"c", d.color_hex}, {"lon", d.lon}, {"lat", d.lat}});
  }
  meta["concepts"] = nlohmann::json::array();
  for (const auto& c : p.concepts) {
    const std::string dom_name =
        (c.domain_id >= 0 && static_cast<std::size_t>(c.domain_id) < p.domains.size())
            ? p.domains[static_cast<std::size_t>(c.domain_id)].name
            : std::string("General");
    meta["concepts"].push_back(
        {{"n", c.name}, {"fn", c.full_name}, {"d", dom_name}, {"x", c.is_xeno ? 1 : 0}});
  }
  const std::string meta_str = meta.dump();

  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open XBRN v1 output: " + tmp);
    ofs.write("XBRN", 4);
    const uint32_t hdr[7] = {
        1u,
        p.concept_count,
        p.k_dim,
        p.num_taps,
        p.hidden_dim,
        p.flags,
        static_cast<uint32_t>(meta_str.size()),
    };
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    write_vec(ofs, p.tap_blocks);
    write_vec(ofs, p.probe_cos);
    write_vec(ofs, p.lon);
    write_vec(ofs, p.lat);
    write_vec(ofs, p.canopy_h);
    write_vec(ofs, p.u_xeno);
    write_vec(ofs, p.mu_x);
    write_vec(ofs, p.w_pk);
    write_vec(ofs, p.mu_t);
    ofs.write(meta_str.data(), static_cast<std::streamsize>(meta_str.size()));
    if (!ofs.good()) throw std::runtime_error("Write failure on XBRN v1: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

XbrnV2Bundle load_xbrn_v2(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open XBRN v2 bundle: " + path.string());

  char magic[4] = {};
  ifs.read(magic, 4);
  if (!ifs.good() || std::memcmp(magic, "XBRN", 4) != 0) {
    throw std::runtime_error("Invalid XBRN magic in " + path.string());
  }

  uint32_t ver = 0, C = 0, K = 0, M = 0, meta_bytes = 0;
  read_pod(ifs, ver);
  read_pod(ifs, C);
  read_pod(ifs, K);
  read_pod(ifs, M);
  read_pod(ifs, meta_bytes);
  if (ver != 2) throw std::runtime_error("Expected XBRN v2, found version " + std::to_string(ver));

  XbrnV2Bundle b;
  b.version = 2;
  b.concept_count = C;
  b.k_dim = K;

  std::string meta_str(meta_bytes, '\0');
  if (meta_bytes > 0) {
    ifs.read(meta_str.data(), static_cast<std::streamsize>(meta_bytes));
  }
  const auto meta = nlohmann::json::parse(meta_str);
  b.bundle_id = meta.value("bundle_id", path.stem().string());
  b.name = meta.value("name", b.bundle_id);
  b.probe_bank_name = meta.value("probe_bank_name", "");
  for (const auto& d : meta["domains"]) {
    b.domains.push_back(
        DomainMeta{d.value("n", ""), d.value("c", "#94a3b8"), d.value("lon", 0.0f), d.value("lat", 0.0f)});
  }
  int cid = 0;
  for (const auto& c : meta["concepts"]) {
    ConceptMeta cm;
    cm.id = cid++;
    cm.name = c.value("n", "");
    cm.full_name = c.value("fn", cm.name);
    cm.prompt = c.value("p", cm.full_name);
    cm.domain_id = c.value("d", 0);
    cm.is_xeno = c.value("x", false);
    b.concepts.push_back(std::move(cm));
  }

  read_vec(ifs, b.lon, C);
  read_vec(ifs, b.lat, C);
  read_vec(ifs, b.canopy_h, C);
  read_vec(ifs, b.u_xeno, static_cast<std::size_t>(C) * K);
  read_vec(ifs, b.mnn25_matrix, static_cast<std::size_t>(M) * M);
  read_vec(ifs, b.cka_matrix, static_cast<std::size_t>(M) * M);

  b.members.resize(M);
  const auto& m_meta = meta["members"];
  for (uint32_t i = 0; i < M; ++i) {
    auto& mm = b.members[i];
    const auto& jm = m_meta.at(i);
    mm.model_id = jm.value("model_id", "");
    mm.display_name = jm.value("display_name", mm.model_id);
    mm.theme_hex = jm.value("theme_hex", "#38bdf8");
    mm.hidden_dim = jm.value("hidden_dim", 0);
    mm.num_taps = jm.value("num_taps", 0);
    mm.optimal_tap_index = jm.value("optimal_tap_index", 0);
    mm.lofo_mnn25 = jm.value("lofo_mnn25", 0.0f);
    mm.consensus_cka = jm.value("consensus_cka", 0.0f);
    if (jm.contains("tap_labels")) {
      for (const auto& tl : jm["tap_labels"]) mm.tap_labels.push_back(tl.get<std::string>());
    }
    const std::size_t T = static_cast<std::size_t>(mm.num_taps);
    const std::size_t H = static_cast<std::size_t>(mm.hidden_dim);
    read_vec(ifs, mm.tap_blocks, T);
    read_vec(ifs, mm.probe_cos, T);
    read_vec(ifs, mm.mu_x, T * H);
    read_vec(ifs, mm.w_pk, T * H * K);
    read_vec(ifs, mm.w_pk_pinv, T * K * H);
    read_vec(ifs, mm.mu_t, T * K);
    read_vec(ifs, mm.u_aligned, static_cast<std::size_t>(C) * K);
  }
  return b;
}

void save_xbrn_v2(const XbrnV2Bundle& b, const std::filesystem::path& path) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());

  nlohmann::json meta;
  meta["bundle_id"] = b.bundle_id;
  meta["name"] = b.name;
  meta["probe_bank_name"] = b.probe_bank_name;
  meta["domains"] = nlohmann::json::array();
  for (const auto& d : b.domains) {
    meta["domains"].push_back({{"n", d.name}, {"c", d.color_hex}, {"lon", d.lon}, {"lat", d.lat}});
  }
  meta["concepts"] = nlohmann::json::array();
  for (const auto& c : b.concepts) {
    meta["concepts"].push_back({{"n", c.name}, {"fn", c.full_name}, {"p", c.prompt},
                                {"d", c.domain_id}, {"x", c.is_xeno}});
  }
  meta["members"] = nlohmann::json::array();
  for (const auto& mm : b.members) {
    meta["members"].push_back({
        {"model_id", mm.model_id},
        {"display_name", mm.display_name},
        {"theme_hex", mm.theme_hex},
        {"hidden_dim", mm.hidden_dim},
        {"num_taps", mm.num_taps},
        {"optimal_tap_index", mm.optimal_tap_index},
        {"lofo_mnn25", mm.lofo_mnn25},
        {"consensus_cka", mm.consensus_cka},
        {"tap_labels", mm.tap_labels},
    });
  }
  const std::string meta_str = meta.dump();

  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open XBRN v2 output: " + tmp);
    ofs.write("XBRN", 4);
    const uint32_t ver = 2;
    const uint32_t M = static_cast<uint32_t>(b.members.size());
    const uint32_t mlen = static_cast<uint32_t>(meta_str.size());
    write_pod(ofs, ver);
    write_pod(ofs, b.concept_count);
    write_pod(ofs, b.k_dim);
    write_pod(ofs, M);
    write_pod(ofs, mlen);
    ofs.write(meta_str.data(), static_cast<std::streamsize>(meta_str.size()));

    write_vec(ofs, b.lon);
    write_vec(ofs, b.lat);
    write_vec(ofs, b.canopy_h);
    write_vec(ofs, b.u_xeno);
    write_vec(ofs, b.mnn25_matrix);
    write_vec(ofs, b.cka_matrix);

    for (const auto& mm : b.members) {
      write_vec(ofs, mm.tap_blocks);
      write_vec(ofs, mm.probe_cos);
      write_vec(ofs, mm.mu_x);
      write_vec(ofs, mm.w_pk);
      write_vec(ofs, mm.w_pk_pinv);
      write_vec(ofs, mm.mu_t);
      write_vec(ofs, mm.u_aligned);
    }
    if (!ofs.good()) throw std::runtime_error("Write failure on XBRN v2: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

}  // namespace autobrane
