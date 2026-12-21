#include "model/rs_lens.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace whalord {
namespace {

inline float bf16_to_f32(std::uint16_t bits) noexcept {
  std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float fp16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t frac = h & 0x3FFu;
  std::uint32_t u = 0;
  if (exp == 0) {
    if (frac == 0) {
      u = sign;
    } else {
      float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (frac << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::size_t numel_of(const SafetensorEntry& e) {
  std::size_t n = 1;
  for (auto d : e.shape) n *= static_cast<std::size_t>(d);
  return n;
}

void load_optional_f32(const SafetensorsFile& file, const std::string& name, std::size_t expected_n,
                       std::vector<float>& dst) {
  dst.clear();
  if (!file.has(name)) return;
  const auto& e = file.info(name);
  if (e.dtype != "F32" || numel_of(e) != expected_n) return;
  dst.resize(expected_n);
  std::memcpy(dst.data(), file.data(name), expected_n * sizeof(float));
}

void project_out_unit(std::span<float> v, const float* unit_dir) noexcept {
  if (!unit_dir) return;
  double dot = 0.0, norm2 = 0.0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    dot += static_cast<double>(v[i]) * static_cast<double>(unit_dir[i]);
    norm2 += static_cast<double>(unit_dir[i]) * static_cast<double>(unit_dir[i]);
  }
  if (norm2 < 1e-12) return;
  const float scale = static_cast<float>(dot / norm2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    v[i] -= scale * unit_dir[i];
  }
}

void rms_normalize(std::span<float> v, float target_rms) noexcept {
  if (v.empty() || target_rms <= 0.0f) return;
  double ss = 0.0;
  for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
  const double rms = std::sqrt(ss / static_cast<double>(v.size()) + 1e-12);
  const float scale = static_cast<float>(static_cast<double>(target_rms) / rms);
  for (float& x : v) x *= scale;
}

void l2_normalize(std::span<float> v) noexcept {
  if (v.empty()) return;
  double ss = 0.0;
  for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
  const double n = std::sqrt(ss + 1e-12);
  const float inv = static_cast<float>(1.0 / n);
  for (float& x : v) x *= inv;
}

}  // namespace

void RSLensPack::load(const std::filesystem::path& path, std::int32_t expected_layers,
                      std::int32_t expected_hidden) {
  auto f = std::make_unique<SafetensorsFile>(path.string());

  const bool has_rt = f->has("r_lens");
  const bool has_st = f->has("s_lens");
  if (!has_rt && !has_st) {
    throw std::runtime_error("RSLensPack: neither 'r_lens' nor 's_lens' found in " + path.string());
  }

  auto check_mat = [&](const std::string& name, const std::uint16_t*& out_ptr, bool& is_f16) {
    out_ptr = nullptr;
    if (!f->has(name)) return;
    const auto& e = f->info(name);
    if (e.shape.size() != 3 || e.shape[0] != expected_layers ||
        e.shape[1] != expected_hidden || e.shape[2] != expected_hidden) {
      throw std::runtime_error("RSLensPack: " + name + " shape mismatch");
    }
    if (e.dtype == "BF16") is_f16 = false;
    else if (e.dtype == "F16") is_f16 = true;
    else throw std::runtime_error("RSLensPack: " + name + " must be BF16 or F16, got " + e.dtype);
    out_ptr = static_cast<const std::uint16_t*>(f->data(name));
  };

  const std::uint16_t* rptr = nullptr;
  const std::uint16_t* sptr = nullptr;
  bool rf16 = false, sf16 = false;
  check_mat("r_lens", rptr, rf16);
  check_mat("s_lens", sptr, sf16);

  const std::size_t LH = static_cast<std::size_t>(expected_layers) * expected_hidden;
  load_optional_f32(*f, "res_scale", LH, res_scale_);
  load_optional_f32(*f, "r_hub", LH, r_hub_);
  load_optional_f32(*f, "s_hub", LH, s_hub_);
  load_optional_f32(*f, "embed_mean", static_cast<std::size_t>(expected_hidden), embed_mean_);

  final_rms_ = 1.0f;
  if (f->has("final_rms") && f->info("final_rms").dtype == "F32" && numel_of(f->info("final_rms")) == 1) {
    std::memcpy(&final_rms_, f->data("final_rms"), sizeof(float));
  }

  const auto& meta = f->metadata();
  auto meta_str = [&](const char* k, const std::string& def) -> std::string {
    auto it = meta.find(k);
    return it != meta.end() ? it->second : def;
  };
  auto meta_f32 = [&](const char* k, float def) -> float {
    auto it = meta.find(k);
    if (it == meta.end()) return def;
    try { return std::stof(it->second); } catch (...) { return def; }
  };
  auto meta_i32 = [&](const char* k, std::int32_t def) -> std::int32_t {
    auto it = meta.find(k);
    if (it == meta.end()) return def;
    try { return std::stoi(it->second); } catch (...) { return def; }
  };

  method_ = meta_str("method", "ridge_transport");
  n_docs_ = meta_i32("n_docs", 0);
  split_half_r_ = meta_f32("split_half_r", 0.0f);
  split_half_s_ = meta_f32("split_half_s", 0.0f);
  if (final_rms_ <= 0.0f) final_rms_ = meta_f32("final_rms", 1.0f);

  file_ = std::move(f);
  r_ptr_ = rptr;
  s_ptr_ = sptr;
  r_is_f16_ = rf16;
  s_is_f16_ = sf16;
  layers_ = expected_layers;
  hidden_ = expected_hidden;
  path_str_ = path.string();

  std::cerr << "[whalord] NeuronLens: mmap'd R/S-lens pack '" << path_str_
            << "' (method=" << method_ << ", L=" << layers_ << ", H=" << hidden_
            << ", docs=" << n_docs_ << ", final_rms=" << final_rms_ << ")\n";
}

void RSLensPack::unload() {
  file_.reset();
  r_ptr_ = nullptr;
  s_ptr_ = nullptr;
  r_is_f16_ = false;
  s_is_f16_ = false;
  layers_ = 0;
  hidden_ = 0;
  n_docs_ = 0;
  split_half_r_ = 0.0f;
  split_half_s_ = 0.0f;
  final_rms_ = 1.0f;
  method_.clear();
  path_str_.clear();
  res_scale_.clear();
  r_hub_.clear();
  s_hub_.clear();
  embed_mean_.clear();
}

NeuronLensStatus RSLensPack::status(bool enabled) const {
  NeuronLensStatus st;
  st.enabled = enabled;
  st.rs_loaded = loaded();
  st.path = path_str_;
  st.method = loaded() ? method_ : "direct_logit";
  st.layers = layers_;
  st.hidden = hidden_;
  st.n_docs = n_docs_;
  st.split_half_r = split_half_r_;
  st.split_half_s = split_half_s_;
  return st;
}

void RSLensPack::apply_r(std::int32_t layer, std::span<const float> x, std::span<float> out,
                         bool hub_strip, float target_rms) const {
  const std::size_t H = x.size();
  if (out.size() != H) throw std::invalid_argument("RSLensPack::apply_r: output size mismatch");
  if (!loaded() || !r_ptr_ || layer < 0 || layer >= layers_ ||
      static_cast<std::int32_t>(H) != hidden_) {
    std::copy(x.begin(), x.end(), out.begin());
    if (target_rms > 0.0f) rms_normalize(out, target_rms);
    return;
  }

  const std::uint16_t* base = r_ptr_ + static_cast<std::size_t>(layer) * H * H;
  if (!r_is_f16_) {
    for (std::size_t i = 0; i < H; ++i) {
      const std::uint16_t* row = base + i * H;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      std::size_t j = 0;
      for (; j + 3 < H; j += 4) {
        a0 += bf16_to_f32(row[j]) * x[j];
        a1 += bf16_to_f32(row[j + 1]) * x[j + 1];
        a2 += bf16_to_f32(row[j + 2]) * x[j + 2];
        a3 += bf16_to_f32(row[j + 3]) * x[j + 3];
      }
      float acc = (a0 + a1) + (a2 + a3);
      for (; j < H; ++j) acc += bf16_to_f32(row[j]) * x[j];
      out[i] = acc;
    }
  } else {
    for (std::size_t i = 0; i < H; ++i) {
      const std::uint16_t* row = base + i * H;
      float acc = 0.f;
      for (std::size_t j = 0; j < H; ++j) acc += fp16_to_f32(row[j]) * x[j];
      out[i] = acc;
    }
  }

  if (hub_strip && !r_hub_.empty()) {
    project_out_unit(out, r_hub_.data() + static_cast<std::size_t>(layer) * H);
  }
  if (target_rms > 0.0f) rms_normalize(out, target_rms);
}

void RSLensPack::apply_s(std::int32_t layer, std::span<const float> x, std::span<float> out,
                         bool hub_strip, bool apply_metric) const {
  const std::size_t H = x.size();
  if (out.size() != H) throw std::invalid_argument("RSLensPack::apply_s: output size mismatch");
  if (!loaded() || !s_ptr_ || layer < 0 || layer >= layers_ ||
      static_cast<std::int32_t>(H) != hidden_) {
    std::copy(x.begin(), x.end(), out.begin());
    l2_normalize(out);
    return;
  }

  std::vector<float> scaled;
  const float* xp = x.data();
  if (apply_metric && !res_scale_.empty()) {
    scaled.resize(H);
    const float* sc = res_scale_.data() + static_cast<std::size_t>(layer) * H;
    for (std::size_t i = 0; i < H; ++i) scaled[i] = x[i] * sc[i] * sc[i];
    xp = scaled.data();
  }

  const std::uint16_t* base = s_ptr_ + static_cast<std::size_t>(layer) * H * H;
  std::fill(out.begin(), out.end(), 0.0f);
  if (!s_is_f16_) {
    for (std::size_t i = 0; i < H; ++i) {
      const float xi = xp[i];
      if (xi == 0.0f) continue;
      const std::uint16_t* row = base + i * H;
      for (std::size_t j = 0; j < H; ++j) out[j] += bf16_to_f32(row[j]) * xi;
    }
  } else {
    for (std::size_t i = 0; i < H; ++i) {
      const float xi = xp[i];
      if (xi == 0.0f) continue;
      const std::uint16_t* row = base + i * H;
      for (std::size_t j = 0; j < H; ++j) out[j] += fp16_to_f32(row[j]) * xi;
    }
  }

  if (hub_strip && !s_hub_.empty()) {
    project_out_unit(out, s_hub_.data() + static_cast<std::size_t>(layer) * H);
  }
  l2_normalize(out);
}

float RSLensPack::embed_mean_dot(std::span<const float> q) const noexcept {
  if (embed_mean_.size() != q.size()) return 0.0f;
  double dot = 0.0;
  for (std::size_t i = 0; i < q.size(); ++i) {
    dot += static_cast<double>(q[i]) * static_cast<double>(embed_mean_[i]);
  }
  return static_cast<float>(dot);
}

std::string RSLensPack::depth_band(std::int32_t layer, std::int32_t num_layers) {
  if (num_layers <= 0) return "workspace";
  const double frac = static_cast<double>(layer) / static_cast<double>(num_layers);
  if (frac < 0.12) return "sensory";
  if (frac < 0.40) return "association";
  if (frac < 0.78) return "workspace";
  return "motor";
}

float RSLensPack::vocab_skew(std::span<const float> logits) noexcept {
  if (logits.size() < 4) return 0.0f;
  double sum = 0.0;
  for (float v : logits) sum += static_cast<double>(v);
  const double mean = sum / static_cast<double>(logits.size());
  double m2 = 0.0, m3 = 0.0;
  for (float v : logits) {
    const double d = static_cast<double>(v) - mean;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
  }
  const double n = static_cast<double>(logits.size());
  const double var = m2 / n;
  if (var < 1e-12) return 0.0f;
  return static_cast<float>((m3 / n) / std::pow(var, 1.5));
}

}  // namespace whalord
