#include "autobrane/xenobrane.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace autobrane {

namespace {

std::string b64_encode(const uint8_t* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const uint32_t a = data[i];
    const uint32_t b = (i + 1 < len) ? data[i + 1] : 0;
    const uint32_t c = (i + 2 < len) ? data[i + 2] : 0;
    const uint32_t tri = (a << 16) | (b << 8) | c;
    out.push_back(kTab[(tri >> 18) & 63]);
    out.push_back(kTab[(tri >> 12) & 63]);
    out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 63] : '=');
    out.push_back((i + 2 < len) ? kTab[tri & 63] : '=');
  }
  return out;
}

std::vector<uint8_t> b64_decode(const std::string& in) {
  static constexpr int8_t kInv[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
  };
  std::vector<uint8_t> out;
  out.reserve((in.size() * 3) / 4);
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    const int d = kInv[c];
    if (d < 0) continue;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

std::string encode_u8_range_b64(const std::vector<float>& vals, float lo, float hi) {
  std::vector<uint8_t> bytes(vals.size(), 0);
  const float inv = 1.0f / std::max(hi - lo, 1e-6f);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const float clamped = std::isfinite(vals[i]) ? std::clamp(vals[i], lo, hi) : lo;
    const float u = (clamped - lo) * inv;
    bytes[i] = static_cast<uint8_t>(std::clamp<long>(std::lround(u * 255.0f), 0L, 255L));
  }
  return b64_encode(bytes.data(), bytes.size());
}

std::vector<float> decode_u8_range_b64(const std::string& b64, std::size_t expected_len,
                                       float lo, float hi) {
  const auto bytes = b64_decode(b64);
  if (expected_len > 0 && bytes.size() != expected_len) return {};
  std::vector<float> out(bytes.size());
  const float span = hi - lo;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    out[i] = lo + (static_cast<float>(bytes[i]) / 255.0f) * span;
  }
  return out;
}

std::string encode_i16_unit_b64(const std::vector<float>& vals) {
  std::vector<uint8_t> bytes(vals.size() * 2, 0);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const float clamped = std::isfinite(vals[i]) ? std::clamp(vals[i], -1.0f, 1.0f) : 0.0f;
    const int16_t q = static_cast<int16_t>(std::clamp<long>(std::lround(clamped * 32767.0f), -32767L, 32767L));
    bytes[2 * i] = static_cast<uint8_t>(q & 0xFF);
    bytes[2 * i + 1] = static_cast<uint8_t>((static_cast<uint16_t>(q) >> 8) & 0xFF);
  }
  return b64_encode(bytes.data(), bytes.size());
}

std::vector<float> decode_i16_unit_b64(const std::string& b64, std::size_t expected_len) {
  const auto bytes = b64_decode(b64);
  if (bytes.size() % 2 != 0) return {};
  const std::size_t n = bytes.size() / 2;
  if (expected_len > 0 && n != expected_len) return {};
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const uint16_t raw = static_cast<uint16_t>(bytes[2 * i]) |
                         (static_cast<uint16_t>(bytes[2 * i + 1]) << 8);
    const int16_t q = static_cast<int16_t>(raw);
    out[i] = std::clamp(static_cast<float>(q) / 32767.0f, -1.0f, 1.0f);
  }
  return out;
}

std::string encode_u8_fidelity_b64(const std::vector<float>& fid) {
  return encode_u8_range_b64(fid, 0.0f, 1.0f);
}

std::vector<float> decode_u8_fidelity_b64(const std::string& b64, std::size_t expected_len) {
  return decode_u8_range_b64(b64, expected_len, 0.0f, 1.0f);
}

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
    p.mean_layout_fidelity = meta.value("mean_layout_fidelity", 0.0f);
    p.mean_layout_fidelity_wide = meta.value("mean_layout_fidelity_wide", 0.0f);
    p.variance_captured = meta.value("variance_captured", 0.0f);
    p.effective_rank = meta.value("effective_rank", 0.0f);
    if (meta.contains("layout_fidelity_u8_b64") && meta["layout_fidelity_u8_b64"].is_string()) {
      p.layout_fidelity =
          decode_u8_fidelity_b64(meta["layout_fidelity_u8_b64"].get<std::string>(), C);
    }
    if (meta.contains("layout_fidelity_wide_u8_b64") &&
        meta["layout_fidelity_wide_u8_b64"].is_string()) {
      p.layout_fidelity_wide =
          decode_u8_fidelity_b64(meta["layout_fidelity_wide_u8_b64"].get<std::string>(), C);
    }
    p.brane_kind = meta.value("brane_kind", "static_anchor");
    p.mean_mating_honesty = meta.value("mean_mating_honesty", -1.0f);
    p.mean_anti_echo_lift = meta.value("mean_anti_echo_lift", 0.0f);
    p.mean_sheaf_gluing = meta.value("mean_sheaf_gluing", 0.0f);
    p.mean_op_xeno_alignment = meta.value("mean_op_xeno_alignment", 0.0f);
    if (meta.contains("mating_honesty_u8_b64") && meta["mating_honesty_u8_b64"].is_string()) {
      p.mating_honesty =
          decode_u8_range_b64(meta["mating_honesty_u8_b64"].get<std::string>(), C, 0.0f, 1.0f);
    }
    if (meta.contains("anti_echo_u8_b64") && meta["anti_echo_u8_b64"].is_string()) {
      p.anti_echo_lift =
          decode_u8_range_b64(meta["anti_echo_u8_b64"].get<std::string>(), C, 0.0f, 2.0f);
    }
    if (meta.contains("sheaf_gluing_u8_b64") && meta["sheaf_gluing_u8_b64"].is_string()) {
      p.sheaf_gluing =
          decode_u8_range_b64(meta["sheaf_gluing_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
    }
    if (meta.contains("op_xeno_u8_b64") && meta["op_xeno_u8_b64"].is_string()) {
      p.op_xeno_alignment =
          decode_u8_range_b64(meta["op_xeno_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
    }
    if (meta.contains("rel_tri_u8_b64") && meta["rel_tri_u8_b64"].is_string()) {
      p.rel_tri_invariance =
          decode_u8_range_b64(meta["rel_tri_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
    }
    if (meta.contains("sheaf_ghost_lon_i16_b64") && meta["sheaf_ghost_lon_i16_b64"].is_string()) {
      p.sheaf_ghost_lon =
          decode_i16_unit_b64(meta["sheaf_ghost_lon_i16_b64"].get<std::string>(), C);
    }
    if (meta.contains("sheaf_ghost_lat_i16_b64") && meta["sheaf_ghost_lat_i16_b64"].is_string()) {
      p.sheaf_ghost_lat =
          decode_i16_unit_b64(meta["sheaf_ghost_lat_i16_b64"].get<std::string>(), C);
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
  if (p.layout_fidelity.size() == static_cast<std::size_t>(p.concept_count) &&
      p.concept_count > 0) {
    meta["layout_fidelity_u8_b64"] = encode_u8_fidelity_b64(p.layout_fidelity);
  }
  if (p.layout_fidelity_wide.size() == static_cast<std::size_t>(p.concept_count) &&
      p.concept_count > 0) {
    meta["layout_fidelity_wide_u8_b64"] = encode_u8_fidelity_b64(p.layout_fidelity_wide);
  }
  meta["mean_layout_fidelity"] = p.mean_layout_fidelity;
  meta["mean_layout_fidelity_wide"] = p.mean_layout_fidelity_wide;
  meta["variance_captured"] = p.variance_captured;
  meta["effective_rank"] = p.effective_rank;
  if (!p.brane_kind.empty()) meta["brane_kind"] = p.brane_kind;
  if (p.mating_honesty.size() == static_cast<std::size_t>(p.concept_count) && p.concept_count > 0) {
    meta["mating_honesty_u8_b64"] = encode_u8_range_b64(p.mating_honesty, 0.0f, 1.0f);
    meta["mean_mating_honesty"] = p.mean_mating_honesty;
    meta["mean_anti_echo_lift"] = p.mean_anti_echo_lift;
    meta["mean_sheaf_gluing"] = p.mean_sheaf_gluing;
    meta["mean_op_xeno_alignment"] = p.mean_op_xeno_alignment;
  }
  if (p.anti_echo_lift.size() == static_cast<std::size_t>(p.concept_count) && p.concept_count > 0) {
    meta["anti_echo_u8_b64"] = encode_u8_range_b64(p.anti_echo_lift, 0.0f, 2.0f);
  }
  if (p.sheaf_gluing.size() == static_cast<std::size_t>(p.concept_count) && p.concept_count > 0) {
    meta["sheaf_gluing_u8_b64"] = encode_u8_range_b64(p.sheaf_gluing, -1.0f, 1.0f);
  }
  if (p.op_xeno_alignment.size() == static_cast<std::size_t>(p.concept_count) && p.concept_count > 0) {
    meta["op_xeno_u8_b64"] = encode_u8_range_b64(p.op_xeno_alignment, -1.0f, 1.0f);
  }
  if (p.rel_tri_invariance.size() == static_cast<std::size_t>(p.concept_count) && p.concept_count > 0) {
    meta["rel_tri_u8_b64"] = encode_u8_range_b64(p.rel_tri_invariance, -1.0f, 1.0f);
  }
  if (p.sheaf_ghost_lon.size() == static_cast<std::size_t>(p.concept_count) &&
      p.sheaf_ghost_lat.size() == static_cast<std::size_t>(p.concept_count) && p.concept_count > 0) {
    meta["sheaf_ghost_lon_i16_b64"] = encode_i16_unit_b64(p.sheaf_ghost_lon);
    meta["sheaf_ghost_lat_i16_b64"] = encode_i16_unit_b64(p.sheaf_ghost_lat);
  }
  const std::string meta_str = meta.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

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
  b.mean_layout_fidelity = meta.value("mean_layout_fidelity", 0.0f);
  b.mean_layout_fidelity_wide = meta.value("mean_layout_fidelity_wide", 0.0f);
  if (meta.contains("layout_fidelity_u8_b64") && meta["layout_fidelity_u8_b64"].is_string()) {
    b.layout_fidelity =
        decode_u8_fidelity_b64(meta["layout_fidelity_u8_b64"].get<std::string>(), C);
  }
  if (meta.contains("layout_fidelity_wide_u8_b64") &&
      meta["layout_fidelity_wide_u8_b64"].is_string()) {
    b.layout_fidelity_wide =
        decode_u8_fidelity_b64(meta["layout_fidelity_wide_u8_b64"].get<std::string>(), C);
  }
  b.brane_kind = meta.value("brane_kind", "static_anchor");
  b.mean_mating_honesty = meta.value("mean_mating_honesty", -1.0f);
  b.mean_anti_echo_lift = meta.value("mean_anti_echo_lift", 0.0f);
  b.mean_sheaf_gluing = meta.value("mean_sheaf_gluing", 0.0f);
  b.mean_op_xeno_alignment = meta.value("mean_op_xeno_alignment", 0.0f);
  if (meta.contains("mating_honesty_u8_b64") && meta["mating_honesty_u8_b64"].is_string()) {
    b.mating_honesty =
        decode_u8_range_b64(meta["mating_honesty_u8_b64"].get<std::string>(), C, 0.0f, 1.0f);
  }
  if (meta.contains("anti_echo_u8_b64") && meta["anti_echo_u8_b64"].is_string()) {
    b.anti_echo_lift =
        decode_u8_range_b64(meta["anti_echo_u8_b64"].get<std::string>(), C, 0.0f, 2.0f);
  }
  if (meta.contains("sheaf_gluing_u8_b64") && meta["sheaf_gluing_u8_b64"].is_string()) {
    b.sheaf_gluing =
        decode_u8_range_b64(meta["sheaf_gluing_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
  }
  if (meta.contains("op_xeno_u8_b64") && meta["op_xeno_u8_b64"].is_string()) {
    b.op_xeno_alignment =
        decode_u8_range_b64(meta["op_xeno_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
  }
  if (meta.contains("rel_tri_u8_b64") && meta["rel_tri_u8_b64"].is_string()) {
    b.rel_tri_invariance =
        decode_u8_range_b64(meta["rel_tri_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
  }
  if (meta.contains("sheaf_ghost_lon_i16_b64") && meta["sheaf_ghost_lon_i16_b64"].is_string()) {
    b.sheaf_ghost_lon =
        decode_i16_unit_b64(meta["sheaf_ghost_lon_i16_b64"].get<std::string>(), C);
  }
  if (meta.contains("sheaf_ghost_lat_i16_b64") && meta["sheaf_ghost_lat_i16_b64"].is_string()) {
    b.sheaf_ghost_lat =
        decode_i16_unit_b64(meta["sheaf_ghost_lat_i16_b64"].get<std::string>(), C);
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
    mm.variance_captured = jm.value("variance_captured", 0.0f);
    mm.effective_rank = jm.value("effective_rank", 0.0f);
    mm.mean_mating_honesty = jm.value("mean_mating_honesty", -1.0f);
    mm.mean_anti_echo_lift = jm.value("mean_anti_echo_lift", 0.0f);
    mm.mean_sheaf_gluing = jm.value("mean_sheaf_gluing", 0.0f);
    mm.mean_op_xeno_alignment = jm.value("mean_op_xeno_alignment", 0.0f);
    if (jm.contains("mating_honesty_u8_b64") && jm["mating_honesty_u8_b64"].is_string()) {
      mm.mating_honesty =
          decode_u8_range_b64(jm["mating_honesty_u8_b64"].get<std::string>(), C, 0.0f, 1.0f);
    }
    if (jm.contains("anti_echo_u8_b64") && jm["anti_echo_u8_b64"].is_string()) {
      mm.anti_echo_lift =
          decode_u8_range_b64(jm["anti_echo_u8_b64"].get<std::string>(), C, 0.0f, 2.0f);
    }
    if (jm.contains("sheaf_gluing_u8_b64") && jm["sheaf_gluing_u8_b64"].is_string()) {
      mm.sheaf_gluing =
          decode_u8_range_b64(jm["sheaf_gluing_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
    }
    if (jm.contains("op_xeno_u8_b64") && jm["op_xeno_u8_b64"].is_string()) {
      mm.op_xeno_alignment =
          decode_u8_range_b64(jm["op_xeno_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
    }
    if (jm.contains("rel_tri_u8_b64") && jm["rel_tri_u8_b64"].is_string()) {
      mm.rel_tri_invariance =
          decode_u8_range_b64(jm["rel_tri_u8_b64"].get<std::string>(), C, -1.0f, 1.0f);
    }
    if (jm.contains("sheaf_ghost_lon_i16_b64") && jm["sheaf_ghost_lon_i16_b64"].is_string()) {
      mm.sheaf_ghost_lon =
          decode_i16_unit_b64(jm["sheaf_ghost_lon_i16_b64"].get<std::string>(), C);
    }
    if (jm.contains("sheaf_ghost_lat_i16_b64") && jm["sheaf_ghost_lat_i16_b64"].is_string()) {
      mm.sheaf_ghost_lat =
          decode_i16_unit_b64(jm["sheaf_ghost_lat_i16_b64"].get<std::string>(), C);
    }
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
  if (b.layout_fidelity.size() == static_cast<std::size_t>(b.concept_count) &&
      b.concept_count > 0) {
    meta["layout_fidelity_u8_b64"] = encode_u8_fidelity_b64(b.layout_fidelity);
  }
  if (b.layout_fidelity_wide.size() == static_cast<std::size_t>(b.concept_count) &&
      b.concept_count > 0) {
    meta["layout_fidelity_wide_u8_b64"] = encode_u8_fidelity_b64(b.layout_fidelity_wide);
  }
  meta["mean_layout_fidelity"] = b.mean_layout_fidelity;
  meta["mean_layout_fidelity_wide"] = b.mean_layout_fidelity_wide;
  if (!b.brane_kind.empty()) meta["brane_kind"] = b.brane_kind;
  if (b.mating_honesty.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
    meta["mating_honesty_u8_b64"] = encode_u8_range_b64(b.mating_honesty, 0.0f, 1.0f);
    meta["mean_mating_honesty"] = b.mean_mating_honesty;
    meta["mean_anti_echo_lift"] = b.mean_anti_echo_lift;
    meta["mean_sheaf_gluing"] = b.mean_sheaf_gluing;
    meta["mean_op_xeno_alignment"] = b.mean_op_xeno_alignment;
  }
  if (b.anti_echo_lift.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
    meta["anti_echo_u8_b64"] = encode_u8_range_b64(b.anti_echo_lift, 0.0f, 2.0f);
  }
  if (b.sheaf_gluing.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
    meta["sheaf_gluing_u8_b64"] = encode_u8_range_b64(b.sheaf_gluing, -1.0f, 1.0f);
  }
  if (b.op_xeno_alignment.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
    meta["op_xeno_u8_b64"] = encode_u8_range_b64(b.op_xeno_alignment, -1.0f, 1.0f);
  }
  if (b.rel_tri_invariance.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
    meta["rel_tri_u8_b64"] = encode_u8_range_b64(b.rel_tri_invariance, -1.0f, 1.0f);
  }
  if (b.sheaf_ghost_lon.size() == static_cast<std::size_t>(b.concept_count) &&
      b.sheaf_ghost_lat.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
    meta["sheaf_ghost_lon_i16_b64"] = encode_i16_unit_b64(b.sheaf_ghost_lon);
    meta["sheaf_ghost_lat_i16_b64"] = encode_i16_unit_b64(b.sheaf_ghost_lat);
  }
  meta["members"] = nlohmann::json::array();
  for (const auto& mm : b.members) {
    nlohmann::json jm = {
        {"model_id", mm.model_id},
        {"display_name", mm.display_name},
        {"theme_hex", mm.theme_hex},
        {"hidden_dim", mm.hidden_dim},
        {"num_taps", mm.num_taps},
        {"optimal_tap_index", mm.optimal_tap_index},
        {"lofo_mnn25", mm.lofo_mnn25},
        {"consensus_cka", mm.consensus_cka},
        {"variance_captured", mm.variance_captured},
        {"effective_rank", mm.effective_rank},
        {"tap_labels", mm.tap_labels},
    };
    if (mm.mating_honesty.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
      jm["mating_honesty_u8_b64"] = encode_u8_range_b64(mm.mating_honesty, 0.0f, 1.0f);
      jm["mean_mating_honesty"] = mm.mean_mating_honesty;
      jm["mean_anti_echo_lift"] = mm.mean_anti_echo_lift;
      jm["mean_sheaf_gluing"] = mm.mean_sheaf_gluing;
      jm["mean_op_xeno_alignment"] = mm.mean_op_xeno_alignment;
    }
    if (mm.anti_echo_lift.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
      jm["anti_echo_u8_b64"] = encode_u8_range_b64(mm.anti_echo_lift, 0.0f, 2.0f);
    }
    if (mm.sheaf_gluing.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
      jm["sheaf_gluing_u8_b64"] = encode_u8_range_b64(mm.sheaf_gluing, -1.0f, 1.0f);
    }
    if (mm.op_xeno_alignment.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
      jm["op_xeno_u8_b64"] = encode_u8_range_b64(mm.op_xeno_alignment, -1.0f, 1.0f);
    }
    if (mm.rel_tri_invariance.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
      jm["rel_tri_u8_b64"] = encode_u8_range_b64(mm.rel_tri_invariance, -1.0f, 1.0f);
    }
    if (mm.sheaf_ghost_lon.size() == static_cast<std::size_t>(b.concept_count) &&
        mm.sheaf_ghost_lat.size() == static_cast<std::size_t>(b.concept_count) && b.concept_count > 0) {
      jm["sheaf_ghost_lon_i16_b64"] = encode_i16_unit_b64(mm.sheaf_ghost_lon);
      jm["sheaf_ghost_lat_i16_b64"] = encode_i16_unit_b64(mm.sheaf_ghost_lat);
    }
    meta["members"].push_back(std::move(jm));
  }
  const std::string meta_str = meta.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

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
