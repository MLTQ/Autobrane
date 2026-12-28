#include "interp/weight_concept_miner.h"

#include "autobrane/xenobrane.h"
#include "interp/super_selfie.h"
#include "interp/xenobrane_engine.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace autobrane {
namespace {

using json = nlohmann::json;

struct MmapShard {
  int fd = -1;
  const uint8_t* data = nullptr;
  std::size_t size = 0;
  std::size_t data_offset = 0;
  json header;

  MmapShard() = default;
  ~MmapShard() { close(); }
  MmapShard(const MmapShard&) = delete;
  MmapShard& operator=(const MmapShard&) = delete;
  MmapShard(MmapShard&& o) noexcept
      : fd(o.fd), data(o.data), size(o.size), data_offset(o.data_offset), header(std::move(o.header)) {
    o.fd = -1;
    o.data = nullptr;
    o.size = 0;
  }
  MmapShard& operator=(MmapShard&&) = delete;

  void close() {
    if (data && size > 0) munmap(const_cast<uint8_t*>(data), size);
    if (fd >= 0) ::close(fd);
    fd = -1;
    data = nullptr;
    size = 0;
  }

  bool open(const std::filesystem::path& path) {
    close();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
      close();
      return false;
    }
    size = static_cast<std::size_t>(st.st_size);
    void* ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
      close();
      return false;
    }
    data = static_cast<const uint8_t*>(ptr);
    uint64_t hlen = 0;
    std::memcpy(&hlen, data, 8);
    if (hlen == 0 || 8 + hlen > size) {
      close();
      return false;
    }
    data_offset = static_cast<std::size_t>(8 + hlen);
    header = json::parse(data + 8, data + 8 + hlen);
    return true;
  }
};

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline float fp16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

// IEEE FP8 E4M3FN -> FP32 (used for NVFP4 block-16 scales)
inline float fp8_e4m3_to_f32(uint8_t v) {
  const uint32_t sign = (v >> 7) & 1u;
  const uint32_t exp = (v >> 3) & 0xFu;
  const uint32_t mant = v & 0x7u;
  if (exp == 0 && mant == 0) return 0.0f;
  if (exp == 15 && mant == 7) return 0.0f;  // NaN guard
  float mag = 0.0f;
  if (exp == 0) {
    mag = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
  } else {
    mag = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
  }
  return sign ? -mag : mag;
}

// FP4 E2M1 lookup table (low/high nibble of NVFP4 packed U8)
inline float fp4_e2m1_to_f32(uint8_t nib) {
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };
  return kLut[nib & 0xFu];
}

std::string sanitize_utf8(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  const std::size_t n = in.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    if (c < 0x80) {
      if (c >= 0x20 && c != 0x7F) out.push_back(static_cast<char>(c));
      else if (c == '\t' || c == '\n' || c == '\r') out.push_back(' ');
      ++i;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n &&
               (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 && c >= 0xC2) {
      out.append(in, i, 2);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
               (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(in[i + 2]) & 0xC0) == 0x80) {
      out.append(in, i, 3);
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n && c <= 0xF4 &&
               (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(in[i + 2]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(in[i + 3]) & 0xC0) == 0x80) {
      out.append(in, i, 4);
      i += 4;
    } else {
      ++i;  // Drop truncated/invalid BPE byte
    }
  }
  while (!out.empty() && out.front() == ' ') out.erase(out.begin());
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

int parse_layer_index(const std::string& name) {
  auto find_after = [&](const char* prefix) -> int {
    const auto pos = name.find(prefix);
    if (pos == std::string::npos) return -1;
    std::size_t p = pos + std::strlen(prefix);
    if (p >= name.size() || !std::isdigit(static_cast<unsigned char>(name[p]))) return -1;
    int val = 0;
    while (p < name.size() && std::isdigit(static_cast<unsigned char>(name[p]))) {
      val = val * 10 + (name[p] - '0');
      ++p;
    }
    return val;
  };
  int l = find_after("layers.");
  if (l >= 0) return l;
  return find_after("blocks.");
}

int parse_expert_index(const std::string& name) {
  const auto pos = name.find("experts.");
  if (pos == std::string::npos) return -1;
  std::size_t p = pos + 8;
  if (p >= name.size() || !std::isdigit(static_cast<unsigned char>(name[p]))) return -1;
  int val = 0;
  while (p < name.size() && std::isdigit(static_cast<unsigned char>(name[p]))) {
    val = val * 10 + (name[p] - '0');
    ++p;
  }
  return val;
}

// Decode a 2D [rows, cols] BF16/FP16/FP32 safetensor into FP32
bool read_2d_float_tensor(const MmapShard& shard, const std::string& key,
                          std::vector<float>& out, int& rows, int& cols) {
  if (!shard.header.contains(key)) return false;
  const auto& info = shard.header.at(key);
  const std::string dtype = info.value("dtype", "");
  const auto& shape = info.at("shape");
  if (shape.size() != 2) return false;
  rows = shape[0].get<int>();
  cols = shape[1].get<int>();
  const auto& offs = info.at("data_offsets");
  const std::size_t b0 = offs[0].get<std::size_t>();
  const std::size_t b1 = offs[1].get<std::size_t>();
  if (shard.data_offset + b1 > shard.size) return false;
  const uint8_t* ptr = shard.data + shard.data_offset + b0;
  const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  out.resize(n);

  if (dtype == "BF16") {
    if (b1 - b0 < n * 2) return false;
    const auto* src = reinterpret_cast<const uint16_t*>(ptr);
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
    return true;
  }
  if (dtype == "F16") {
    if (b1 - b0 < n * 2) return false;
    const auto* src = reinterpret_cast<const uint16_t*>(ptr);
    for (std::size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
    return true;
  }
  if (dtype == "F32") {
    if (b1 - b0 < n * 4) return false;
    std::memcpy(out.data(), ptr, n * sizeof(float));
    return true;
  }
  return false;
}

// Decode an NVFP4 2D [rows, cols_packed] weight tensor (where cols = cols_packed * 2)
// using sibling `.weight_scale` [rows, cols/16] (F8_E4M3) and `.weight_scale_2` (F32 scalar).
bool read_2d_nvfp4_tensor(const MmapShard& shard, const std::string& weight_key,
                          std::vector<float>& out, int& rows, int& cols) {
  if (!shard.header.contains(weight_key)) return false;
  const auto& winfo = shard.header.at(weight_key);
  if (winfo.value("dtype", "") != "U8") return false;
  const auto& wshape = winfo.at("shape");
  if (wshape.size() != 2) return false;
  rows = wshape[0].get<int>();
  const int cols_packed = wshape[1].get<int>();
  cols = cols_packed * 2;

  const std::string base = weight_key.substr(0, weight_key.size() - 7);  // strip ".weight"
  const std::string scale_key = base + ".weight_scale";
  const std::string scale2_key = base + ".weight_scale_2";
  if (!shard.header.contains(scale_key)) return false;

  const auto& woffs = winfo.at("data_offsets");
  const std::size_t wb0 = woffs[0].get<std::size_t>();
  const std::size_t wb1 = woffs[1].get<std::size_t>();
  if (shard.data_offset + wb1 > shard.size) return false;
  const uint8_t* wptr = shard.data + shard.data_offset + wb0;

  const auto& sinfo = shard.header.at(scale_key);
  const auto& sshape = sinfo.at("shape");
  if (sshape.size() != 2 || sshape[0].get<int>() != rows) return false;
  const int scale_cols = sshape[1].get<int>();
  const int block_sz = std::max(1, cols / std::max(1, scale_cols));
  const auto& soffs = sinfo.at("data_offsets");
  const std::size_t sb0 = soffs[0].get<std::size_t>();
  const std::size_t sb1 = soffs[1].get<std::size_t>();
  if (shard.data_offset + sb1 > shard.size) return false;
  const uint8_t* sptr = shard.data + shard.data_offset + sb0;

  float scale2 = 1.0f;
  if (shard.header.contains(scale2_key)) {
    const auto& s2info = shard.header.at(scale2_key);
    const auto& s2offs = s2info.at("data_offsets");
    const std::size_t o0 = s2offs[0].get<std::size_t>();
    if (shard.data_offset + o0 + 4 <= shard.size && s2info.value("dtype", "") == "F32") {
      std::memcpy(&scale2, shard.data + shard.data_offset + o0, sizeof(float));
    }
  }

  out.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    const uint8_t* wr = wptr + static_cast<std::size_t>(r) * cols_packed;
    const uint8_t* sr = sptr + static_cast<std::size_t>(r) * scale_cols;
    float* dst = out.data() + static_cast<std::size_t>(r) * cols;
    for (int cp = 0; cp < cols_packed; ++cp) {
      const int c0 = cp * 2;
      const int bidx = std::min(scale_cols - 1, c0 / block_sz);
      const float sc = fp8_e4m3_to_f32(sr[bidx]) * scale2;
      const uint8_t byte = wr[cp];
      dst[c0] = fp4_e2m1_to_f32(byte & 0x0Fu) * sc;
      dst[c0 + 1] = fp4_e2m1_to_f32((byte >> 4) & 0x0Fu) * sc;
    }
  }
  return true;
}

void push_top_columns(const std::vector<float>& mat_hc, int H, int D,
                      int layer, int keep_k, float layer_weight,
                      const std::string& kind, int unit_offset,
                      std::vector<float>& out_vecs,
                      std::vector<MinedWeightDirection>& out_meta) {
  std::vector<std::pair<float, int>> norms;
  norms.reserve(static_cast<std::size_t>(D));
  for (int c = 0; c < D; ++c) {
    double sq = 0.0;
    for (int r = 0; r < H; ++r) {
      const float v = mat_hc[static_cast<std::size_t>(r) * D + c];
      sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float n = static_cast<float>(std::sqrt(sq));
    if (std::isfinite(n) && n > 1e-4f) norms.push_back({n, c});
  }
  if (norms.empty()) return;
  const int take = std::min(keep_k, static_cast<int>(norms.size()));
  if (take < static_cast<int>(norms.size())) {
    std::partial_sort(norms.begin(), norms.begin() + take, norms.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
  }
  const std::size_t old_count = out_meta.size();
  out_vecs.resize((old_count + static_cast<std::size_t>(take)) * static_cast<std::size_t>(H));
  out_meta.reserve(old_count + static_cast<std::size_t>(take));
  for (int i = 0; i < take; ++i) {
    const float n = norms[static_cast<std::size_t>(i)].first;
    const int c = norms[static_cast<std::size_t>(i)].second;
    const float inv = 1.0f / n;
    float* dst = out_vecs.data() + (old_count + static_cast<std::size_t>(i)) * static_cast<std::size_t>(H);
    for (int r = 0; r < H; ++r) {
      dst[r] = mat_hc[static_cast<std::size_t>(r) * D + c] * inv;
    }
    MinedWeightDirection m;
    m.layer = layer;
    m.unit_idx = unit_offset + c;
    m.source_kind = kind;
    m.raw_norm = n;
    m.saliency = n * layer_weight;
    out_meta.push_back(std::move(m));
  }
}

void push_all_rows(const std::vector<float>& mat_eh, int E, int H,
                   int layer, float layer_weight, const std::string& kind,
                   std::vector<float>& out_vecs,
                   std::vector<MinedWeightDirection>& out_meta) {
  for (int e = 0; e < E; ++e) {
    const float* row = mat_eh.data() + static_cast<std::size_t>(e) * H;
    double sq = 0.0;
    for (int h = 0; h < H; ++h) sq += static_cast<double>(row[h]) * static_cast<double>(row[h]);
    const float n = static_cast<float>(std::sqrt(sq));
    if (!std::isfinite(n) || n < 1e-4f) continue;
    const float inv = 1.0f / n;
    const std::size_t base = out_vecs.size();
    out_vecs.resize(base + static_cast<std::size_t>(H));
    for (int h = 0; h < H; ++h) out_vecs[base + static_cast<std::size_t>(h)] = row[h] * inv;
    MinedWeightDirection m;
    m.layer = layer;
    m.unit_idx = e;
    m.source_kind = kind;
    m.raw_norm = n;
    m.saliency = n * layer_weight * 1.35f;  // Router gates are direct semantic topic detectors!
    out_meta.push_back(std::move(m));
  }
}

}  // namespace

// ── 1. Zero-Corpus Safetensors Weight Direction Extraction ───────────────────────────────────────

void WeightConceptMiner::extract_raw_weight_directions(
    const WeightMineConfig& cfg,
    int expected_hidden_dim,
    int num_layers,
    std::vector<float>& out_vectors,
    std::vector<MinedWeightDirection>& out_meta,
    int& out_hidden_dim,
    WeightMineProgressCb progress) {
  out_vectors.clear();
  out_meta.clear();
  out_hidden_dim = expected_hidden_dim;

  if (!std::filesystem::exists(cfg.model_dir)) {
    throw std::runtime_error("Model directory does not exist: " + cfg.model_dir.string());
  }

  // Discover shard files & tensor-to-shard map
  std::map<std::string, std::filesystem::path> tensor_shard;
  std::vector<std::filesystem::path> shard_paths;
  const auto index_path = cfg.model_dir / "model.safetensors.index.json";
  if (std::filesystem::exists(index_path)) {
    std::ifstream ifs(index_path);
    json idx = json::parse(ifs);
    std::set<std::string> seen_files;
    for (auto it = idx.at("weight_map").begin(); it != idx.at("weight_map").end(); ++it) {
      const std::string fn = it.value().get<std::string>();
      const auto full = cfg.model_dir / fn;
      tensor_shard[it.key()] = full;
      if (seen_files.insert(fn).second) shard_paths.push_back(full);
    }
  } else {
    for (const auto& entry : std::filesystem::directory_iterator(cfg.model_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
        shard_paths.push_back(entry.path());
      }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
  }
  if (shard_paths.empty()) {
    throw std::runtime_error("No .safetensors shards found in " + cfg.model_dir.string());
  }

  // Memory-map all shards once (zero RAM copy!)
  std::unordered_map<std::string, MmapShard> shards;
  for (const auto& sp : shard_paths) {
    MmapShard ms;
    if (ms.open(sp)) {
      if (tensor_shard.empty()) {
        for (auto it = ms.header.begin(); it != ms.header.end(); ++it) {
          if (it.key() != "__metadata__") tensor_shard[it.key()] = sp;
        }
      }
      shards.emplace(sp.string(), std::move(ms));
    }
  }

  // Determine layer range [l_start, l_end]
  int detected_max_layer = std::max(0, num_layers - 1);
  if (detected_max_layer == 0) {
    for (const auto& kv : tensor_shard) {
      detected_max_layer = std::max(detected_max_layer, parse_layer_index(kv.first));
    }
  }
  const int L = std::max(1, detected_max_layer + 1);
  const int l_start = std::clamp(static_cast<int>(std::floor(cfg.layer_frac_start * L)), 0, L - 1);
  const int l_end = std::clamp(static_cast<int>(std::ceil(cfg.layer_frac_end * L)), l_start, L - 1);

  // Categorize candidate weight tensors inside [l_start, l_end]
  struct TensorJob {
    std::string key;
    std::string shard_key;
    int layer = 0;
    int expert = -1;
    std::string kind;  // "shared_mlp" | "dense_mlp" | "moe_router" | "moe_expert"
  };
  std::vector<TensorJob> primary_jobs;
  std::vector<TensorJob> expert_jobs;

  for (const auto& kv : tensor_shard) {
    const std::string& k = kv.first;
    if (k.find("vision") != std::string::npos || k.find("visual") != std::string::npos ||
        k.find("mtp.") != std::string::npos) {
      continue;
    }
    if (k.size() < 7 || k.substr(k.size() - 7) != ".weight") continue;
    const int layer = parse_layer_index(k);
    if (layer < l_start || layer > l_end) continue;

    if (cfg.include_moe_routers &&
        (k.find(".mlp.gate.weight") != std::string::npos || k.find(".block_sparse_moe.gate.weight") != std::string::npos)) {
      primary_jobs.push_back({k, kv.second.string(), layer, -1, "moe_router"});
    } else if (cfg.include_shared_mlp &&
               (k.find("shared_expert.down_proj.weight") != std::string::npos ||
                k.find("shared_experts.down_proj.weight") != std::string::npos)) {
      primary_jobs.push_back({k, kv.second.string(), layer, -1, "shared_mlp"});
    } else if (cfg.include_moe_experts &&
               k.find("experts.") != std::string::npos &&
               (k.find(".down_proj.weight") != std::string::npos || k.find(".w2.weight") != std::string::npos)) {
      const int exp_id = parse_expert_index(k);
      expert_jobs.push_back({k, kv.second.string(), layer, exp_id, "moe_expert"});
    } else if (cfg.include_shared_mlp &&
               k.find("experts.") == std::string::npos &&
               k.find("shared_expert") == std::string::npos &&
               (k.find(".mlp.down_proj.weight") != std::string::npos ||
                k.find(".feed_forward.w2.weight") != std::string::npos)) {
      primary_jobs.push_back({k, kv.second.string(), layer, -1, "dense_mlp"});
    }
  }

  auto layer_sal_weight = [&](int l) {
    const float u = static_cast<float>(l - l_start) / std::max(1.0f, static_cast<float>(l_end - l_start));
    // Gentle bell curve peaking in mid-to-late semantic layers (~0.55)
    return 0.75f + 0.50f * std::sin(3.14159265f * std::clamp(u, 0.0f, 1.0f));
  };

  if (progress) progress(0.05, "Mining native MLP & MoE router weight directions");

  // Phase A: Sort primary jobs sequentially by (shard, offset) for fast FUSE/NVMe I/O!
  auto job_offset = [&](const TensorJob& jb) -> std::size_t {
    auto sit = shards.find(jb.shard_key);
    if (sit == shards.end() || !sit->second.header.contains(jb.key)) return 0;
    return sit->second.header.at(jb.key).at("data_offsets")[0].get<std::size_t>();
  };
  std::sort(primary_jobs.begin(), primary_jobs.end(), [&](const TensorJob& a, const TensorJob& b) {
    if (a.shard_key != b.shard_key) return a.shard_key < b.shard_key;
    return job_offset(a) < job_offset(b);
  });

  const int dense_per_layer = std::max(512, cfg.max_raw_candidates / std::max(1, static_cast<int>(primary_jobs.size())));
  for (std::size_t ji = 0; ji < primary_jobs.size(); ++ji) {
    const auto& jb = primary_jobs[ji];
    auto sit = shards.find(jb.shard_key);
    if (sit == shards.end()) continue;
    const auto& shard = sit->second;

    std::vector<float> mat;
    int r = 0, c = 0;
    bool ok = read_2d_float_tensor(shard, jb.key, mat, r, c);
    if (!ok) ok = read_2d_nvfp4_tensor(shard, jb.key, mat, r, c);
    if (!ok) continue;

    if (jb.kind == "moe_router") {
      if (out_hidden_dim <= 0) out_hidden_dim = c;
      if (c == out_hidden_dim) {
        push_all_rows(mat, r, c, jb.layer, layer_sal_weight(jb.layer), jb.kind, out_vectors, out_meta);
      }
    } else {
      // down_proj is [H, D_ffn]
      if (out_hidden_dim <= 0) out_hidden_dim = r;
      if (r == out_hidden_dim) {
        const int keep = (jb.kind == "shared_mlp") ? c : std::min(c, dense_per_layer);
        push_top_columns(mat, r, c, jb.layer, keep, layer_sal_weight(jb.layer),
                         jb.kind, 0, out_vectors, out_meta);
      }
    }
    if (static_cast<int>(out_meta.size()) >= cfg.max_raw_candidates) break;
  }

  // Phase B: Sample salient MoE specialist experts sequentially across shards (avoids random FUSE seeks!)
  const int remaining = cfg.max_raw_candidates - static_cast<int>(out_meta.size());
  if (cfg.include_moe_experts && !expert_jobs.empty() && remaining > 512) {
    if (progress) progress(0.20, "Mining specialist MoE expert write directions");
    // Stride across (expert, layer) first to guarantee broad semantic diversity, then sort by disk offset!
    std::sort(expert_jobs.begin(), expert_jobs.end(), [](const TensorJob& a, const TensorJob& b) {
      if (a.expert != b.expert) return a.expert < b.expert;
      return a.layer < b.layer;
    });
    const int k_per_exp = 24;
    const int max_exp_jobs = std::clamp(remaining / k_per_exp, 64, 360);
    const int stride = std::max(1, static_cast<int>(expert_jobs.size()) / max_exp_jobs);
    std::vector<TensorJob> selected_experts;
    selected_experts.reserve(static_cast<std::size_t>(max_exp_jobs));
    for (std::size_t idx = 0; idx < expert_jobs.size() && static_cast<int>(selected_experts.size()) < max_exp_jobs;
         idx += static_cast<std::size_t>(stride)) {
      selected_experts.push_back(expert_jobs[idx]);
    }
    std::sort(selected_experts.begin(), selected_experts.end(), [&](const TensorJob& a, const TensorJob& b) {
      if (a.shard_key != b.shard_key) return a.shard_key < b.shard_key;
      return job_offset(a) < job_offset(b);
    });

    for (const auto& jb : selected_experts) {
      if (static_cast<int>(out_meta.size()) >= cfg.max_raw_candidates) break;
      auto sit = shards.find(jb.shard_key);
      if (sit == shards.end()) continue;
      const auto& shard = sit->second;

      std::vector<float> mat;
      int r = 0, c = 0;
      bool ok = read_2d_float_tensor(shard, jb.key, mat, r, c);
      if (!ok) ok = read_2d_nvfp4_tensor(shard, jb.key, mat, r, c);
      if (!ok) continue;
      if (out_hidden_dim <= 0) out_hidden_dim = r;
      if (r != out_hidden_dim) continue;

      push_top_columns(mat, r, c, jb.layer, k_per_exp, layer_sal_weight(jb.layer),
                       jb.kind, std::max(0, jb.expert) * 1000, out_vectors, out_meta);
    }
  }

  if (out_meta.empty() || out_hidden_dim <= 0) {
    throw std::runtime_error("Could not extract any MLP/MoE weight directions from " + cfg.model_dir.string());
  }
}

// ── 2. GPU cuBLAS Chunked Cosine Deduplication ───────────────────────────────────────────────────

std::vector<int> WeightConceptMiner::deduplicate_directions_gpu(
    const float* vectors_nh,
    const std::vector<MinedWeightDirection>& meta,
    int N, int H,
    int target_concepts,
    float dedup_cos_thresh,
    int device_id) {
  if (N <= 0 || H <= 0 || target_concepts <= 0) return {};
  const int want = std::min(N, target_concepts);

  // Order candidates by descending saliency (highest-norm mid-layer neurons & routers first!)
  std::vector<int> order(static_cast<std::size_t>(N));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return meta[static_cast<std::size_t>(a)].saliency > meta[static_cast<std::size_t>(b)].saliency;
  });

  if (N <= want) return order;

  // Bind primary CUDA GPU + cuBLAS handle
  bool use_gpu = false;
  cublasHandle_t handle = nullptr;
  if (device_id >= 0 && cudaSetDevice(device_id) == cudaSuccess) {
    if (cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS) use_gpu = true;
  }

  constexpr int kChunk = 512;
  std::vector<int> accepted;
  accepted.reserve(static_cast<std::size_t>(want));
  std::vector<float> acc_host;
  acc_host.reserve(static_cast<std::size_t>(want) * static_cast<std::size_t>(H));

  float* d_acc = nullptr;
  float* d_chunk = nullptr;
  float* d_sims = nullptr;
  if (use_gpu) {
    if (cudaMalloc(&d_acc, static_cast<std::size_t>(want) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_chunk, static_cast<std::size_t>(kChunk) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sims, static_cast<std::size_t>(kChunk) * want * sizeof(float)) != cudaSuccess) {
      if (d_acc) cudaFree(d_acc);
      if (d_chunk) cudaFree(d_chunk);
      if (d_sims) cudaFree(d_sims);
      d_acc = d_chunk = d_sims = nullptr;
      cublasDestroy(handle);
      handle = nullptr;
      use_gpu = false;
    }
  }

  std::vector<float> chunk_host(static_cast<std::size_t>(kChunk) * H);
  std::vector<float> sims_host;
  std::vector<uint8_t> taken(static_cast<std::size_t>(N), 0);

  auto run_pass = [&](float thresh) {
    for (int off = 0; off < N && static_cast<int>(accepted.size()) < want; off += kChunk) {
      std::vector<int> batch_ids;
      batch_ids.reserve(kChunk);
      for (int i = off; i < std::min(N, off + kChunk); ++i) {
        const int id = order[static_cast<std::size_t>(i)];
        if (!taken[static_cast<std::size_t>(id)]) batch_ids.push_back(id);
      }
      const int B = static_cast<int>(batch_ids.size());
      if (B == 0) continue;

      for (int b = 0; b < B; ++b) {
        std::memcpy(chunk_host.data() + static_cast<std::size_t>(b) * H,
                    vectors_nh + static_cast<std::size_t>(batch_ids[static_cast<std::size_t>(b)]) * H,
                    static_cast<std::size_t>(H) * sizeof(float));
      }

      const int A = static_cast<int>(accepted.size());
      std::vector<uint8_t> blocked(static_cast<std::size_t>(B), 0);

      if (A > 0) {
        sims_host.resize(static_cast<std::size_t>(B) * static_cast<std::size_t>(A));
        if (use_gpu) {
          cudaMemcpy(d_chunk, chunk_host.data(), static_cast<std::size_t>(B) * H * sizeof(float),
                     cudaMemcpyHostToDevice);
          // Row-major S[B, A] = Chunk[B, H] @ Acc[A, H]^T
          // In col-major: S^T[A, B] = Acc_col[H, A]^T @ Chunk_col[H, B]
          const float alpha = 1.0f, beta = 0.0f;
          cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                      A, B, H,
                      &alpha,
                      d_acc, H,
                      d_chunk, H,
                      &beta,
                      d_sims, A);
          cudaMemcpy(sims_host.data(), d_sims,
                     static_cast<std::size_t>(B) * static_cast<std::size_t>(A) * sizeof(float),
                     cudaMemcpyDeviceToHost);
        } else {
          for (int b = 0; b < B; ++b) {
            const float* vb = chunk_host.data() + static_cast<std::size_t>(b) * H;
            for (int a = 0; a < A; ++a) {
              const float* va = acc_host.data() + static_cast<std::size_t>(a) * H;
              float s = 0.0f;
              for (int h = 0; h < H; ++h) s += vb[h] * va[h];
              sims_host[static_cast<std::size_t>(b) * A + a] = s;
            }
          }
        }
        for (int b = 0; b < B; ++b) {
          const float* row = sims_host.data() + static_cast<std::size_t>(b) * A;
          for (int a = 0; a < A; ++a) {
            if (std::abs(row[a]) >= thresh) {
              blocked[static_cast<std::size_t>(b)] = 1;
              break;
            }
          }
        }
      }

      // Intra-chunk greedy check among unblocked items
      const int prev_A = static_cast<int>(accepted.size());
      std::vector<float> newly_added;
      for (int b = 0; b < B && static_cast<int>(accepted.size()) < want; ++b) {
        if (blocked[static_cast<std::size_t>(b)]) continue;
        const float* vb = chunk_host.data() + static_cast<std::size_t>(b) * H;
        bool dup = false;
        const int n_new = static_cast<int>(newly_added.size()) / H;
        for (int k = 0; k < n_new; ++k) {
          const float* vk = newly_added.data() + static_cast<std::size_t>(k) * H;
          float s = 0.0f;
          for (int h = 0; h < H; ++h) s += vb[h] * vk[h];
          if (std::abs(s) >= thresh) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
        const int id = batch_ids[static_cast<std::size_t>(b)];
        taken[static_cast<std::size_t>(id)] = 1;
        accepted.push_back(id);
        acc_host.insert(acc_host.end(), vb, vb + H);
        newly_added.insert(newly_added.end(), vb, vb + H);
      }

      if (use_gpu && !newly_added.empty()) {
        cudaMemcpy(d_acc + static_cast<std::size_t>(prev_A) * H,
                   newly_added.data(),
                   newly_added.size() * sizeof(float),
                   cudaMemcpyHostToDevice);
      }
    }
  };

  run_pass(dedup_cos_thresh);
  if (static_cast<int>(accepted.size()) < want && dedup_cos_thresh < 0.92f) {
    run_pass(std::min(0.95f, dedup_cos_thresh + 0.10f));
  }

  if (d_acc) cudaFree(d_acc);
  if (d_chunk) cudaFree(d_chunk);
  if (d_sims) cudaFree(d_sims);
  if (handle) cublasDestroy(handle);

  return accepted;
}

// ── 3. Full End-to-End Zero-Corpus Native Weight Atlas Builder ───────────────────────────────────

WeightMineResult WeightConceptMiner::mine_and_build_pack(
    ModelBackend& backend,
    const WeightMineConfig& cfg,
    WeightMineProgressCb progress) {
  WeightMineResult res;
  const auto t_total0 = std::chrono::steady_clock::now();

  try {
    const auto info = backend.info();
    const int H_expected = info.hidden_dim;
    const int num_layers = info.num_layers;
    const int dev = std::max(0, cfg.device_id);

    // Step 1: Mine raw weight directions directly from safetensors
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> raw_vecs;
    std::vector<MinedWeightDirection> raw_meta;
    int H = H_expected;
    extract_raw_weight_directions(cfg, H_expected, num_layers, raw_vecs, raw_meta, H, progress);
    const int N_raw = static_cast<int>(raw_meta.size());
    res.raw_candidates = N_raw;
    res.hidden_dim = H;
    res.mine_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[WeightConceptMiner] Stage 1/4: mined {} raw weight directions in {:.0f} ms", N_raw, res.mine_ms);

    // Step 2: GPU cuBLAS cosine deduplication -> C maximally distinct native directions
    if (progress) progress(0.32, "GPU deduplicating " + std::to_string(N_raw) + " weight directions");
    const auto t1 = std::chrono::steady_clock::now();
    const int target_c = std::clamp(cfg.target_concepts, 256, 24576);
    const auto picked = deduplicate_directions_gpu(
        raw_vecs.data(), raw_meta, N_raw, H, target_c, cfg.dedup_cos_thresh, dev);
    const int C = static_cast<int>(picked.size());
    res.unique_concepts = C;
    res.dedup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    spdlog::info("[WeightConceptMiner] Stage 2/4: GPU dedup {} -> {} unique concepts in {:.0f} ms", N_raw, C, res.dedup_ms);

    std::vector<float> H_mined(static_cast<std::size_t>(C) * static_cast<std::size_t>(H));
    std::vector<MinedWeightDirection> meta(static_cast<std::size_t>(C));
    for (int i = 0; i < C; ++i) {
      const int src = picked[static_cast<std::size_t>(i)];
      std::memcpy(H_mined.data() + static_cast<std::size_t>(i) * H,
                  raw_vecs.data() + static_cast<std::size_t>(src) * H,
                  static_cast<std::size_t>(H) * sizeof(float));
      meta[static_cast<std::size_t>(i)] = raw_meta[static_cast<std::size_t>(src)];
    }

    // Step 3: Batched GPU SuperSelfIE auto-labeling of all C mined native concepts!
    if (progress) progress(0.45, "Auto-labeling " + std::to_string(C) + " native weight concepts on GPU");
    const auto t2 = std::chrono::steady_clock::now();
    std::vector<ConceptMeta> concepts(static_cast<std::size_t>(C));
    std::vector<float> confidences(static_cast<std::size_t>(C), 0.0f);
    int hidden_xi_cnt = 0;
    int verbal_cnt = 0;

    constexpr int kLabelBatch = 256;
    for (int off = 0; off < C; off += kLabelBatch) {
      const int B = std::min(kLabelBatch, C - off);
      SuperSelfIEReq sreq;
      sreq.count = B;
      sreq.hidden_dim = H;
      sreq.mode = SuperSelfIEMode::SimdVocab;
      sreq.top_k = 4;
      sreq.contrastive_alpha = cfg.contrastive_alpha;
      sreq.dedup_cos_thresh = 0.9999f;  // 1-to-1 per mined weight direction
      sreq.subtract_batch_mean = (B >= 16);
      sreq.mean_peel_weight = 0.45f;
      sreq.residuals.assign(H_mined.begin() + static_cast<std::size_t>(off) * H,
                            H_mined.begin() + static_cast<std::size_t>(off + B) * H);

      const auto sres = SuperSelfIEEngine::run(backend, sreq, dev);
      for (int b = 0; b < B; ++b) {
        const int idx = off + b;
        const auto& dm = meta[static_cast<std::size_t>(idx)];
        ConceptMeta cm;
        cm.id = idx;
        std::string lbl;
        float conf = 0.0f;
        if (b < static_cast<int>(sres.positions.size())) {
          lbl = sanitize_utf8(sres.positions[static_cast<std::size_t>(b)].label);
          conf = sres.positions[static_cast<std::size_t>(b)].confidence;
        }
        confidences[static_cast<std::size_t>(idx)] = conf;

        const std::string tag = "L" + std::to_string(dm.layer) + " · " + dm.source_kind + " #" + std::to_string(dm.unit_idx);
        if (lbl.empty() || conf < cfg.xi_confidence_thresh) {
          cm.is_xeno = true;  // Marks native non-verbal weight-baked ξ concept!
          cm.name = lbl.empty()
                        ? ("Native ξ · L" + std::to_string(dm.layer) + " #" + std::to_string(dm.unit_idx))
                        : ("ξ[" + lbl + "] · L" + std::to_string(dm.layer));
          cm.full_name = cm.name + " (" + tag + ")";
          ++hidden_xi_cnt;
        } else {
          cm.is_xeno = false;
          cm.name = lbl;
          cm.full_name = lbl + " (" + tag + ")";
          ++verbal_cnt;
        }
        cm.prompt = tag;
        concepts[static_cast<std::size_t>(idx)] = std::move(cm);
      }
      if (progress) {
        progress(0.45 + 0.25 * (static_cast<double>(off + B) / static_cast<double>(C)),
                 "Auto-labeled " + std::to_string(off + B) + " / " + std::to_string(C) + " native concepts");
      }
    }
    res.hidden_xi_count = hidden_xi_cnt;
    res.verbal_count = verbal_cnt;
    res.label_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
    spdlog::info("[WeightConceptMiner] Stage 3/4: auto-labeled {} concepts ({} verbal, {} Native ξ) in {:.0f} ms",
                 C, verbal_cnt, hidden_xi_cnt, res.label_ms);

    // Step 4: Build K-D principal subspace, spherical map, layout fidelity, emergent domains & XBRN v1 pack
    if (progress) progress(0.72, "Fitting principal subspace, 3D spherical map & Plato's Key");
    const auto t3 = std::chrono::steady_clock::now();
    XenobraneMath math(dev);
    const int K = XenobraneMath::resolve_k_dim(cfg.k_dim, C);
    res.k_dim = K;

    float var_cap = 0.0f, eff_rank = 0.0f;
    const auto Z_f64 = math.top_k_pcs(H_mined.data(), C, H, K, &var_cap, &eff_rank);
    res.variance_captured = var_cap;
    res.effective_rank = eff_rank;

    // Row-unit-normalized U_xeno [C * K]
    std::vector<float> u_xeno(static_cast<std::size_t>(C) * static_cast<std::size_t>(K));
    for (int i = 0; i < C; ++i) {
      double sq = 0.0;
      for (int k = 0; k < K; ++k) {
        const double v = Z_f64[static_cast<std::size_t>(i) * K + k];
        sq += v * v;
      }
      const double inv = 1.0 / std::sqrt(std::max(1e-12, sq));
      for (int k = 0; k < K; ++k) {
        u_xeno[static_cast<std::size_t>(i) * K + k] =
            static_cast<float>(Z_f64[static_cast<std::size_t>(i) * K + k] * inv);
      }
    }

    std::vector<float> lon, lat, canopy_h;
    XenobraneMath::compute_spherical_map(u_xeno.data(), C, K, lon, lat, canopy_h);

    std::vector<float> fid15, fid150;
    math.compute_layout_fidelity(u_xeno.data(), C, K, lon.data(), lat.data(), fid15, fid150, 15);
    float mean_f15 = 0.0f, mean_f150 = 0.0f;
    for (float v : fid15) mean_f15 += v;
    for (float v : fid150) mean_f150 += v;
    if (!fid15.empty()) mean_f15 /= static_cast<float>(fid15.size());
    if (!fid150.empty()) mean_f150 /= static_cast<float>(fid150.size());
    res.mean_layout_fidelity = mean_f15;

    // Emergent Spherical K-Means Domains (zero Wikipedia categories!)
    const int D = std::clamp(cfg.num_domains, 4, 24);
    res.num_domains = D;
    const int k_clust = std::min(K, 32);
    std::vector<float> dom_cen(static_cast<std::size_t>(D) * k_clust, 0.0f);
    for (int d = 0; d < D; ++d) {
      const int seed_i = (d * C) / D;
      std::memcpy(dom_cen.data() + static_cast<std::size_t>(d) * k_clust,
                  u_xeno.data() + static_cast<std::size_t>(seed_i) * K,
                  static_cast<std::size_t>(k_clust) * sizeof(float));
    }
    std::vector<int> assign(static_cast<std::size_t>(C), 0);
    for (int it = 0; it < 12; ++it) {
      for (int i = 0; i < C; ++i) {
        const float* ui = u_xeno.data() + static_cast<std::size_t>(i) * K;
        int best_d = 0;
        float best_s = -2.0f;
        for (int d = 0; d < D; ++d) {
          const float* cd = dom_cen.data() + static_cast<std::size_t>(d) * k_clust;
          float s = 0.0f;
          for (int k = 0; k < k_clust; ++k) s += ui[k] * cd[k];
          if (s > best_s) { best_s = s; best_d = d; }
        }
        assign[static_cast<std::size_t>(i)] = best_d;
      }
      std::fill(dom_cen.begin(), dom_cen.end(), 0.0f);
      for (int i = 0; i < C; ++i) {
        const int d = assign[static_cast<std::size_t>(i)];
        const float* ui = u_xeno.data() + static_cast<std::size_t>(i) * K;
        float* cd = dom_cen.data() + static_cast<std::size_t>(d) * k_clust;
        for (int k = 0; k < k_clust; ++k) cd[k] += ui[k];
      }
      for (int d = 0; d < D; ++d) {
        float* cd = dom_cen.data() + static_cast<std::size_t>(d) * k_clust;
        double sq = 0.0;
        for (int k = 0; k < k_clust; ++k) sq += static_cast<double>(cd[k]) * static_cast<double>(cd[k]);
        const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(1e-12, sq)));
        for (int k = 0; k < k_clust; ++k) cd[k] *= inv;
      }
    }

    static const char* kPalette[16] = {
        "#38BDF8", "#A855F7", "#10B981", "#F59E0B",
        "#F43F5E", "#22D3EE", "#818CF8", "#34D399",
        "#FB923C", "#E879F9", "#60A5FA", "#FBBF24",
        "#2DD4BF", "#F472B6", "#A3E635", "#94A3B8"
    };
    std::vector<DomainMeta> domains(static_cast<std::size_t>(D));
    std::vector<int> dom_cnt(static_cast<std::size_t>(D), 0);
    std::vector<std::vector<std::pair<float, int>>> dom_top(static_cast<std::size_t>(D));
    for (int i = 0; i < C; ++i) {
      const int d = assign[static_cast<std::size_t>(i)];
      concepts[static_cast<std::size_t>(i)].domain_id = d;
      domains[static_cast<std::size_t>(d)].lon += lon[static_cast<std::size_t>(i)];
      domains[static_cast<std::size_t>(d)].lat += lat[static_cast<std::size_t>(i)];
      dom_cnt[static_cast<std::size_t>(d)] += 1;
      if (!concepts[static_cast<std::size_t>(i)].is_xeno) {
        dom_top[static_cast<std::size_t>(d)].push_back({confidences[static_cast<std::size_t>(i)], i});
      }
    }
    for (int d = 0; d < D; ++d) {
      domains[static_cast<std::size_t>(d)].color_hex = kPalette[d % 16];
      if (dom_cnt[static_cast<std::size_t>(d)] > 0) {
        domains[static_cast<std::size_t>(d)].lon /= static_cast<float>(dom_cnt[static_cast<std::size_t>(d)]);
        domains[static_cast<std::size_t>(d)].lat /= static_cast<float>(dom_cnt[static_cast<std::size_t>(d)]);
      }
      auto& dt = dom_top[static_cast<std::size_t>(d)];
      std::sort(dt.begin(), dt.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::string dname;
      std::set<std::string> used;
      for (const auto& pr : dt) {
        const std::string& nm = concepts[static_cast<std::size_t>(pr.second)].name;
        const std::string first_tok = nm.substr(0, nm.find(" · "));
        if (first_tok.size() >= 3 && used.insert(first_tok).second) {
          if (!dname.empty()) dname += " / ";
          dname += first_tok;
          if (used.size() >= 2) break;
        }
      }
      domains[static_cast<std::size_t>(d)].name =
          dname.empty() ? ("Native Basin " + std::to_string(d + 1)) : dname;
      res.domain_names.push_back(domains[static_cast<std::size_t>(d)].name);
    }

    // Closed-form GPU Plato's Key fit H_mined [C, H] -> Z_f64 [C, K]
    const auto pk_fit = math.fit_platos_key(H_mined.data(), C, H, Z_f64.data(), K, 1e-3);

    // Assemble complete XBRN v1 pack compatible with 3D Autobrane, 2D Map, Concept Viewer & 3D Mapper-Reeb!
    XbrnV1Pack v1;
    v1.version = 1;
    v1.concept_count = static_cast<uint32_t>(C);
    v1.k_dim = static_cast<uint32_t>(K);
    v1.hidden_dim = static_cast<uint32_t>(H);
    v1.flags = 1u;  // live fit flag
    v1.fam_tag = (cfg.display_name.empty() ? info.display_name : cfg.display_name) +
                 " · Native Weights (" + std::to_string(C) + ")";
    v1.mode = "Zero-Corpus Weight-Mined";
    v1.brane_kind = "native_weight_mined";

    v1.tap_blocks = info.default_tap_layers;
    v1.tap_labels = info.tap_labels;
    if (v1.tap_blocks.empty()) {
      v1.tap_blocks = {std::max(0, num_layers / 4), std::max(0, num_layers / 2),
                       std::max(0, (3 * num_layers) / 4), std::max(0, num_layers - 1)};
      v1.tap_labels = {"L" + std::to_string(v1.tap_blocks[0]),
                       "L" + std::to_string(v1.tap_blocks[1]),
                       "L" + std::to_string(v1.tap_blocks[2]),
                       "L" + std::to_string(v1.tap_blocks[3]) + " (Final)"};
    }
    const int n_taps = static_cast<int>(v1.tap_blocks.size());
    v1.num_taps = static_cast<uint32_t>(n_taps);
    v1.probe_cos.assign(static_cast<std::size_t>(n_taps), pk_fit.mean_cos);
    v1.mu_x.resize(static_cast<std::size_t>(n_taps) * H);
    v1.w_pk.resize(static_cast<std::size_t>(n_taps) * H * K);
    v1.mu_t.resize(static_cast<std::size_t>(n_taps) * K);
    for (int t = 0; t < n_taps; ++t) {
      std::memcpy(v1.mu_x.data() + static_cast<std::size_t>(t) * H,
                  pk_fit.mu_x.data(), static_cast<std::size_t>(H) * sizeof(float));
      std::memcpy(v1.w_pk.data() + static_cast<std::size_t>(t) * H * K,
                  pk_fit.w_pk.data(), static_cast<std::size_t>(H) * K * sizeof(float));
      std::memcpy(v1.mu_t.data() + static_cast<std::size_t>(t) * K,
                  pk_fit.mu_t.data(), static_cast<std::size_t>(K) * sizeof(float));
    }

    v1.lon = std::move(lon);
    v1.lat = std::move(lat);
    v1.canopy_h = std::move(canopy_h);
    v1.u_xeno = std::move(u_xeno);
    v1.domains = std::move(domains);
    v1.concepts = std::move(concepts);
    v1.layout_fidelity = std::move(fid15);
    v1.layout_fidelity_wide = std::move(fid150);
    v1.mean_layout_fidelity = mean_f15;
    v1.mean_layout_fidelity_wide = mean_f150;
    v1.variance_captured = var_cap;
    v1.effective_rank = eff_rank;

    if (!cfg.output_path.empty()) {
      std::filesystem::create_directories(cfg.output_path.parent_path());
      save_xbrn_v1(v1, cfg.output_path);
      res.output_path = cfg.output_path;
    }

    // Grab 16 highest-confidence sample labels for API/UI summary
    std::vector<int> best_lbl(static_cast<std::size_t>(C));
    std::iota(best_lbl.begin(), best_lbl.end(), 0);
    std::partial_sort(best_lbl.begin(), best_lbl.begin() + std::min(16, C), best_lbl.end(),
                      [&](int a, int b) { return confidences[static_cast<std::size_t>(a)] > confidences[static_cast<std::size_t>(b)]; });
    for (int i = 0; i < std::min(16, C); ++i) {
      res.sample_labels.push_back(v1.concepts[static_cast<std::size_t>(best_lbl[static_cast<std::size_t>(i)])].name);
    }

    res.pack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    res.ok = true;
    spdlog::info(
        "[WeightConceptMiner] Mined {} raw -> {} unique native concepts ({} verbal, {} Native ξ) "
        "across {} domains in {:.1f} ms (mine={:.0f} dedup={:.0f} label={:.0f} pack={:.0f}) -> {}",
        res.raw_candidates, res.unique_concepts, res.verbal_count, res.hidden_xi_count,
        res.num_domains, res.total_ms, res.mine_ms, res.dedup_ms, res.label_ms, res.pack_ms,
        res.output_path.string());
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
    spdlog::error("[WeightConceptMiner] Failed: {}", res.error);
  }
  return res;
}

}  // namespace autobrane
