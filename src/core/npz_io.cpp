#include "core/npz_io.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace autobrane {

namespace {

uint16_t rd16(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return v;
}
uint32_t rd32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}
uint64_t rd64(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, 8);
  return v;
}
void wr16(std::vector<uint8_t>& out, uint16_t v) {
  const auto n = out.size();
  out.resize(n + 2);
  std::memcpy(out.data() + n, &v, 2);
}
void wr32(std::vector<uint8_t>& out, uint32_t v) {
  const auto n = out.size();
  out.resize(n + 4);
  std::memcpy(out.data() + n, &v, 4);
}

float fp16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

std::string strip_key_ext(std::string name) {
  if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
    name.resize(name.size() - 4);
  }
  return name;
}

}  // namespace

std::vector<float> NpyArray::to_f32() const {
  const auto n = static_cast<std::size_t>(numel());
  std::vector<float> out(n);
  if (descr == "<f4" || descr == "|f4") {
    if (raw.size() < n * 4) throw std::runtime_error("Truncated <f4 NPY buffer");
    std::memcpy(out.data(), raw.data(), n * 4);
  } else if (descr == "<f2") {
    if (raw.size() < n * 2) throw std::runtime_error("Truncated <f2 NPY buffer");
    const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
    for (std::size_t i = 0; i < n; ++i) {
      float v = fp16_to_f32(p[i]);
      out[i] = std::isfinite(v) ? v : 0.0f;
    }
  } else if (descr == "<f8") {
    if (raw.size() < n * 8) throw std::runtime_error("Truncated <f8 NPY buffer");
    const auto* p = reinterpret_cast<const double*>(raw.data());
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
  } else {
    throw std::runtime_error("Unsupported NPY dtype for to_f32: " + descr);
  }
  return out;
}

std::vector<double> NpyArray::to_f64() const {
  const auto n = static_cast<std::size_t>(numel());
  std::vector<double> out(n);
  if (descr == "<f8") {
    if (raw.size() < n * 8) throw std::runtime_error("Truncated <f8 NPY buffer");
    std::memcpy(out.data(), raw.data(), n * 8);
  } else {
    auto f32 = to_f32();
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(f32[i]);
  }
  return out;
}

std::vector<std::string> NpyArray::to_strings() const {
  const auto n = static_cast<std::size_t>(numel());
  std::vector<std::string> out;
  out.reserve(n);
  if (descr.size() >= 3 && (descr[1] == 'U' || descr[0] == 'U')) {
    const std::size_t chars = std::stoull(descr.substr(descr.find('U') + 1));
    const std::size_t stride = chars * 4;
    for (std::size_t i = 0; i < n; ++i) {
      std::string s;
      const uint8_t* row = raw.data() + i * stride;
      for (std::size_t c = 0; c < chars; ++c) {
        uint32_t cp = rd32(row + c * 4);
        if (cp == 0) break;
        if (cp < 0x80) s.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
          s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
          s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
          s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
          s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
          s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
          s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
          s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
          s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
          s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
      }
      out.push_back(std::move(s));
    }
  } else if (descr.size() >= 3 && descr.find('S') != std::string::npos) {
    const std::size_t bytes = std::stoull(descr.substr(descr.find('S') + 1));
    for (std::size_t i = 0; i < n; ++i) {
      const char* row = reinterpret_cast<const char*>(raw.data() + i * bytes);
      std::size_t len = 0;
      while (len < bytes && row[len] != '\0') ++len;
      out.emplace_back(row, len);
    }
  } else {
    throw std::runtime_error("Unsupported NPY dtype for to_strings: " + descr);
  }
  return out;
}

NpyArray NpyArray::from_f32(std::vector<int64_t> shape, const float* data) {
  NpyArray a;
  a.descr = "<f4";
  a.shape = std::move(shape);
  const auto bytes = static_cast<std::size_t>(a.numel()) * 4;
  a.raw.resize(bytes);
  if (bytes > 0) std::memcpy(a.raw.data(), data, bytes);
  return a;
}

NpyArray NpyArray::from_f64(std::vector<int64_t> shape, const double* data) {
  NpyArray a;
  a.descr = "<f8";
  a.shape = std::move(shape);
  const auto bytes = static_cast<std::size_t>(a.numel()) * 8;
  a.raw.resize(bytes);
  if (bytes > 0) std::memcpy(a.raw.data(), data, bytes);
  return a;
}

NpyArray NpyArray::from_i32(std::vector<int64_t> shape, const int32_t* data) {
  NpyArray a;
  a.descr = "<i4";
  a.shape = std::move(shape);
  const auto bytes = static_cast<std::size_t>(a.numel()) * 4;
  a.raw.resize(bytes);
  if (bytes > 0) std::memcpy(a.raw.data(), data, bytes);
  return a;
}

NpyArray NpyArray::from_strings(const std::vector<std::string>& strings) {
  std::size_t max_len = 1;
  for (const auto& s : strings) max_len = std::max(max_len, s.size());
  NpyArray a;
  a.descr = "|S" + std::to_string(max_len);
  a.shape = {static_cast<int64_t>(strings.size())};
  a.raw.assign(strings.size() * max_len, 0);
  for (std::size_t i = 0; i < strings.size(); ++i) {
    std::memcpy(a.raw.data() + i * max_len, strings[i].data(), strings[i].size());
  }
  return a;
}

NpyArray parse_npy_bytes(const uint8_t* data, std::size_t len) {
  if (len < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("Invalid NPY magic header");
  }
  const uint8_t major = data[6];
  std::size_t hdr_len = 0;
  std::size_t hdr_off = 0;
  if (major == 1) {
    hdr_len = rd16(data + 8);
    hdr_off = 10;
  } else if (major == 2 || major == 3) {
    hdr_len = rd32(data + 8);
    hdr_off = 12;
  } else {
    throw std::runtime_error("Unsupported NPY format version");
  }
  if (hdr_off + hdr_len > len) throw std::runtime_error("Truncated NPY header");

  const std::string hdr(reinterpret_cast<const char*>(data + hdr_off), hdr_len);
  NpyArray arr;

  auto extract_quoted = [&](const std::string& key) -> std::string {
    auto p = hdr.find(key);
    if (p == std::string::npos) return {};
    p = hdr.find(':', p);
    auto q1 = hdr.find_first_of("'\"", p + 1);
    if (q1 == std::string::npos) return {};
    char quote = hdr[q1];
    auto q2 = hdr.find(quote, q1 + 1);
    if (q2 == std::string::npos) return {};
    return hdr.substr(q1 + 1, q2 - q1 - 1);
  };

  arr.descr = extract_quoted("'descr'");
  if (arr.descr.empty()) arr.descr = extract_quoted("\"descr\"");
  arr.fortran_order = (hdr.find("True") != std::string::npos);

  auto sp = hdr.find("'shape'");
  if (sp == std::string::npos) sp = hdr.find("\"shape\"");
  if (sp != std::string::npos) {
    auto lp = hdr.find('(', sp);
    auto rp = hdr.find(')', lp);
    if (lp != std::string::npos && rp != std::string::npos) {
      std::string inner = hdr.substr(lp + 1, rp - lp - 1);
      std::replace(inner.begin(), inner.end(), ',', ' ');
      std::istringstream iss(inner);
      int64_t dim = 0;
      while (iss >> dim) arr.shape.push_back(dim);
    }
  }
  if (arr.shape.empty()) arr.shape.push_back(1);

  const std::size_t payload_off = hdr_off + hdr_len;
  arr.raw.assign(data + payload_off, data + len);
  return arr;
}

std::vector<uint8_t> serialize_npy_bytes(const NpyArray& arr) {
  std::ostringstream hdr;
  hdr << "{'descr': '" << arr.descr << "', 'fortran_order': "
      << (arr.fortran_order ? "True" : "False") << ", 'shape': (";
  for (std::size_t i = 0; i < arr.shape.size(); ++i) {
    hdr << arr.shape[i];
    if (arr.shape.size() == 1 || i + 1 < arr.shape.size()) hdr << ", ";
  }
  hdr << "), }";
  std::string h = hdr.str();
  while ((10 + h.size() + 1) % 64 != 0) h.push_back(' ');
  h.push_back('\n');

  std::vector<uint8_t> out;
  out.reserve(10 + h.size() + arr.raw.size());
  const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
  out.insert(out.end(), magic, magic + 6);
  out.push_back(1);
  out.push_back(0);
  wr16(out, static_cast<uint16_t>(h.size()));
  out.insert(out.end(), h.begin(), h.end());
  out.insert(out.end(), arr.raw.begin(), arr.raw.end());
  return out;
}

std::unordered_map<std::string, NpyArray> load_npz(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Failed to open NPZ file: " + path.string());
  const auto sz = static_cast<std::size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(sz);
  ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));

  // Locate End of Central Directory (EOCD)
  std::size_t eocd = std::string::npos;
  const std::size_t search_start = sz > 65557 ? (sz - 65557) : 0;
  for (std::size_t i = sz >= 22 ? sz - 22 : 0; i >= search_start; --i) {
    if (rd32(buf.data() + i) == 0x06054B50u) {
      eocd = i;
      break;
    }
    if (i == 0) break;
  }
  if (eocd == std::string::npos) {
    throw std::runtime_error("Corrupt NPZ archive (missing EOCD): " + path.string());
  }

  uint64_t cd_entries = rd16(buf.data() + eocd + 10);
  uint64_t cd_size = rd32(buf.data() + eocd + 12);
  uint64_t cd_off = rd32(buf.data() + eocd + 16);

  // Check for ZIP64 EOCD locator immediately preceding EOCD
  if ((cd_off == 0xFFFFFFFFu || cd_entries == 0xFFFFu) && eocd >= 20 &&
      rd32(buf.data() + eocd - 20) == 0x07064B50u) {
    const uint64_t z64_off = rd64(buf.data() + eocd - 12);
    if (z64_off + 56 <= sz && rd32(buf.data() + z64_off) == 0x06064B50u) {
      cd_entries = rd64(buf.data() + z64_off + 32);
      cd_size = rd64(buf.data() + z64_off + 40);
      cd_off = rd64(buf.data() + z64_off + 48);
    }
  }

  std::unordered_map<std::string, NpyArray> result;
  std::size_t pos = static_cast<std::size_t>(cd_off);
  for (uint64_t e = 0; e < cd_entries && pos + 46 <= sz; ++e) {
    if (rd32(buf.data() + pos) != 0x02014B50u) break;
    const uint16_t method = rd16(buf.data() + pos + 10);
    uint64_t comp_sz = rd32(buf.data() + pos + 20);
    uint64_t uncomp_sz = rd32(buf.data() + pos + 24);
    const uint16_t name_len = rd16(buf.data() + pos + 28);
    const uint16_t extra_len = rd16(buf.data() + pos + 30);
    const uint16_t comment_len = rd16(buf.data() + pos + 32);
    uint64_t local_off = rd32(buf.data() + pos + 42);

    const std::string fname(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);

    // Parse ZIP64 extra field if needed
    const std::size_t extra_pos = pos + 46 + name_len;
    std::size_t ep = extra_pos;
    while (ep + 4 <= extra_pos + extra_len) {
      const uint16_t eid = rd16(buf.data() + ep);
      const uint16_t esz = rd16(buf.data() + ep + 2);
      ep += 4;
      if (eid == 0x0001u) {
        std::size_t zp = ep;
        if (uncomp_sz == 0xFFFFFFFFu && zp + 8 <= ep + esz) { uncomp_sz = rd64(buf.data() + zp); zp += 8; }
        if (comp_sz == 0xFFFFFFFFu && zp + 8 <= ep + esz) { comp_sz = rd64(buf.data() + zp); zp += 8; }
        if (local_off == 0xFFFFFFFFu && zp + 8 <= ep + esz) { local_off = rd64(buf.data() + zp); zp += 8; }
      }
      ep += esz;
    }

    pos += 46 + name_len + extra_len + comment_len;

    if (local_off + 30 > sz || rd32(buf.data() + local_off) != 0x04034B50u) continue;
    const uint16_t l_name = rd16(buf.data() + local_off + 26);
    const uint16_t l_extra = rd16(buf.data() + local_off + 28);
    const std::size_t data_pos = static_cast<std::size_t>(local_off) + 30 + l_name + l_extra;
    if (data_pos + comp_sz > sz) continue;

    if (method == 0) {
      result.emplace(strip_key_ext(fname), parse_npy_bytes(buf.data() + data_pos, comp_sz));
    } else if (method == 8) {
      std::vector<uint8_t> inflated(static_cast<std::size_t>(uncomp_sz));
      z_stream zs{};
      if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
        throw std::runtime_error("zlib inflateInit2 failed");
      }
      zs.next_in = const_cast<Bytef*>(buf.data() + data_pos);
      zs.avail_in = static_cast<uInt>(comp_sz);
      zs.next_out = inflated.data();
      zs.avail_out = static_cast<uInt>(inflated.size());
      const int ret = inflate(&zs, Z_FINISH);
      inflateEnd(&zs);
      if (ret != Z_STREAM_END) {
        throw std::runtime_error("zlib inflate failed on NPZ entry: " + fname);
      }
      result.emplace(strip_key_ext(fname), parse_npy_bytes(inflated.data(), inflated.size()));
    }
  }
  return result;
}

void save_npz_atomic(const std::unordered_map<std::string, NpyArray>& arrays,
                     const std::filesystem::path& path, bool compress) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());

  struct CdRec {
    std::string fname;
    uint16_t method = 0;
    uint32_t crc = 0;
    uint32_t comp_sz = 0;
    uint32_t uncomp_sz = 0;
    uint32_t local_off = 0;
  };

  std::vector<uint8_t> zip;
  std::vector<CdRec> cds;
  std::vector<std::string> keys;
  keys.reserve(arrays.size());
  for (const auto& [k, _] : arrays) keys.push_back(k);
  std::sort(keys.begin(), keys.end());

  for (const auto& k : keys) {
    const auto npy = serialize_npy_bytes(arrays.at(k));
    const std::string fname = (k.size() > 4 && k.substr(k.size() - 4) == ".npy") ? k : (k + ".npy");
    const uint32_t crc = static_cast<uint32_t>(crc32(0L, npy.data(), static_cast<uInt>(npy.size())));

    std::vector<uint8_t> payload;
    uint16_t method = 0;
    if (compress) {
      z_stream zs{};
      if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) ==
          Z_OK) {
        payload.resize(deflateBound(&zs, static_cast<uLong>(npy.size())));
        zs.next_in = const_cast<Bytef*>(npy.data());
        zs.avail_in = static_cast<uInt>(npy.size());
        zs.next_out = payload.data();
        zs.avail_out = static_cast<uInt>(payload.size());
        if (deflate(&zs, Z_FINISH) == Z_STREAM_END) {
          payload.resize(zs.total_out);
          method = 8;
        }
        deflateEnd(&zs);
      }
    }
    const auto& body = (method == 8) ? payload : npy;

    CdRec rec;
    rec.fname = fname;
    rec.method = method;
    rec.crc = crc;
    rec.comp_sz = static_cast<uint32_t>(body.size());
    rec.uncomp_sz = static_cast<uint32_t>(npy.size());
    rec.local_off = static_cast<uint32_t>(zip.size());

    wr32(zip, 0x04034B50u);
    wr16(zip, 20);
    wr16(zip, 0);
    wr16(zip, rec.method);
    wr16(zip, 0);
    wr16(zip, 0);
    wr32(zip, rec.crc);
    wr32(zip, rec.comp_sz);
    wr32(zip, rec.uncomp_sz);
    wr16(zip, static_cast<uint16_t>(fname.size()));
    wr16(zip, 0);
    zip.insert(zip.end(), fname.begin(), fname.end());
    zip.insert(zip.end(), body.begin(), body.end());
    cds.push_back(std::move(rec));
  }

  const uint32_t cd_off = static_cast<uint32_t>(zip.size());
  for (const auto& rec : cds) {
    wr32(zip, 0x02014B50u);
    wr16(zip, 20);
    wr16(zip, 20);
    wr16(zip, 0);
    wr16(zip, rec.method);
    wr16(zip, 0);
    wr16(zip, 0);
    wr32(zip, rec.crc);
    wr32(zip, rec.comp_sz);
    wr32(zip, rec.uncomp_sz);
    wr16(zip, static_cast<uint16_t>(rec.fname.size()));
    wr16(zip, 0);
    wr16(zip, 0);
    wr16(zip, 0);
    wr16(zip, 0);
    wr32(zip, 0);
    wr32(zip, rec.local_off);
    zip.insert(zip.end(), rec.fname.begin(), rec.fname.end());
  }
  const uint32_t cd_sz = static_cast<uint32_t>(zip.size()) - cd_off;

  wr32(zip, 0x06054B50u);
  wr16(zip, 0);
  wr16(zip, 0);
  wr16(zip, static_cast<uint16_t>(cds.size()));
  wr16(zip, static_cast<uint16_t>(cds.size()));
  wr32(zip, cd_sz);
  wr32(zip, cd_off);
  wr16(zip, 0);

  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open NPZ output: " + tmp);
    ofs.write(reinterpret_cast<const char*>(zip.data()), static_cast<std::streamsize>(zip.size()));
  }
  std::filesystem::rename(tmp, path);
}

}  // namespace autobrane
