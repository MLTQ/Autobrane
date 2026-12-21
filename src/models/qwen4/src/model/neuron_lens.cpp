#include "model/neuron_lens.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwunner::model {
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
      // Subnormal
      float v = static_cast<float>(frac) * (1.0f / 16777216.0f);  // 2^-24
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

void load_optional_f32(const SafetensorsFile& file, std::string_view name, std::size_t expected_n,
                       std::vector<float>& dst) {
  dst.clear();
  const auto* t = file.find(name);
  if (!t || t->dtype != "F32" || static_cast<std::size_t>(t->numel()) != expected_n) return;
  dst.resize(expected_n);
  file.read(*t, dst.data());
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
  auto f = std::make_unique<SafetensorsFile>(path);
  f->advise_random();

  const auto* rt = f->find("r_lens");
  const auto* st = f->find("s_lens");
  if (!rt && !st) {
    throw std::runtime_error("RSLensPack: neither 'r_lens' nor 's_lens' found in " +
                             path.string());
  }
  auto check_mat = [&](const SafetensorsTensor* t, const char* name, bool& is_f16) {
    if (!t) return;
    if (t->shape.size() != 3) {
      throw std::runtime_error(std::string("RSLensPack: ") + name + " must have shape [L, H, H]");
    }
    if (t->shape[0] != expected_layers || t->shape[1] != expected_hidden ||
        t->shape[2] != expected_hidden) {
      throw std::runtime_error(std::string("RSLensPack: ") + name + " shape mismatch (expected [" +
                               std::to_string(expected_layers) + "," +
                               std::to_string(expected_hidden) + "," +
                               std::to_string(expected_hidden) + "])");
    }
    if (t->dtype == "BF16") {
      is_f16 = false;
    } else if (t->dtype == "F16") {
      is_f16 = true;
    } else {
      throw std::runtime_error(std::string("RSLensPack: ") + name + " must be BF16 or F16, got " +
                               t->dtype);
    }
  };

  bool rf16 = false, sf16 = false;
  check_mat(rt, "r_lens", rf16);
  check_mat(st, "s_lens", sf16);

  const std::size_t LH = static_cast<std::size_t>(expected_layers) * expected_hidden;
  load_optional_f32(*f, "res_scale", LH, res_scale_);
  load_optional_f32(*f, "r_hub", LH, r_hub_);
  load_optional_f32(*f, "s_hub", LH, s_hub_);
  load_optional_f32(*f, "embed_mean", static_cast<std::size_t>(expected_hidden), embed_mean_);

  final_rms_ = 1.0f;
  if (const auto* fr = f->find("final_rms"); fr && fr->dtype == "F32" && fr->numel() == 1) {
    f->read(*fr, &final_rms_);
  }

  const auto& meta = f->metadata();
  auto meta_str = [&](const char* k, const std::string& def) -> std::string {
    auto it = meta.find(k);
    return it != meta.end() ? it->second : def;
  };
  auto meta_f32 = [&](const char* k, float def) -> float {
    auto it = meta.find(k);
    if (it == meta.end()) return def;
    try {
      return std::stof(it->second);
    } catch (...) {
      return def;
    }
  };
  auto meta_i32 = [&](const char* k, std::int32_t def) -> std::int32_t {
    auto it = meta.find(k);
    if (it == meta.end()) return def;
    try {
      return std::stoi(it->second);
    } catch (...) {
      return def;
    }
  };

  method_ = meta_str("method", "ridge_transport");
  n_docs_ = meta_i32("n_docs", 0);
  split_half_r_ = meta_f32("split_half_r", 0.0f);
  split_half_s_ = meta_f32("split_half_s", 0.0f);
  if (final_rms_ <= 0.0f) final_rms_ = meta_f32("final_rms", 1.0f);

  file_ = std::move(f);
  r_tensor_ = rt;
  s_tensor_ = st;
  r_is_f16_ = rf16;
  s_is_f16_ = sf16;
  layers_ = expected_layers;
  hidden_ = expected_hidden;
  path_str_ = path.string();

  spdlog::info(
      "NeuronLens: mmap'd R/S-lens pack '{}' (method={}, L={}, H={}, R={}, S={}, docs={}, "
      "split_half R={:.4f} S={:.4f}, final_rms={:.3f})",
      path_str_, method_, layers_, hidden_, has_r(), has_s(), n_docs_, split_half_r_, split_half_s_,
      final_rms_);
}

void RSLensPack::unload() {
  file_.reset();
  r_tensor_ = nullptr;
  s_tensor_ = nullptr;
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
  if (out.size() != H) {
    throw std::invalid_argument("RSLensPack::apply_r: output size mismatch");
  }
  if (!loaded() || !r_tensor_ || layer < 0 || layer >= layers_ ||
      static_cast<std::int32_t>(H) != hidden_) {
    std::copy(x.begin(), x.end(), out.begin());
    if (target_rms > 0.0f) rms_normalize(out, target_rms);
    return;
  }

  const auto* base = static_cast<const std::uint16_t*>(file_->tensor_ptr(*r_tensor_));
  std::vector<std::uint16_t> scratch;
  const std::size_t mat_elems = H * H;
  if (base != nullptr) {
    base += static_cast<std::size_t>(layer) * mat_elems;
  } else {
    scratch.resize(mat_elems);
    file_->read_range(r_tensor_->offset + static_cast<std::uint64_t>(layer) * mat_elems * 2ull,
                      static_cast<std::uint64_t>(mat_elems) * 2ull, scratch.data());
    base = scratch.data();
  }

  // Row-major matrix-vector multiply: out[i] = sum_j J_L[i, j] * x[j]
  if (!r_is_f16_) {
    for (std::size_t i = 0; i < H; ++i) {
      const std::uint16_t* row = base + i * H;
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      std::size_t j = 0;
      for (; j + 3 < H; j += 4) {
        acc0 += bf16_to_f32(row[j]) * x[j];
        acc1 += bf16_to_f32(row[j + 1]) * x[j + 1];
        acc2 += bf16_to_f32(row[j + 2]) * x[j + 2];
        acc3 += bf16_to_f32(row[j + 3]) * x[j + 3];
      }
      float acc = (acc0 + acc1) + (acc2 + acc3);
      for (; j < H; ++j) acc += bf16_to_f32(row[j]) * x[j];
      out[i] = acc;
    }
  } else {
    for (std::size_t i = 0; i < H; ++i) {
      const std::uint16_t* row = base + i * H;
      float acc = 0.0f;
      for (std::size_t j = 0; j < H; ++j) acc += fp16_to_f32(row[j]) * x[j];
      out[i] = acc;
    }
  }

  if (hub_strip && !r_hub_.empty()) {
    project_out_unit(out, r_hub_.data() + static_cast<std::size_t>(layer) * H);
  }
  if (target_rms > 0.0f) {
    rms_normalize(out, target_rms);
  }
}

void RSLensPack::apply_s(std::int32_t layer, std::span<const float> x, std::span<float> out,
                         bool hub_strip, bool apply_metric) const {
  const std::size_t H = x.size();
  if (out.size() != H) {
    throw std::invalid_argument("RSLensPack::apply_s: output size mismatch");
  }
  if (!loaded() || !s_tensor_ || layer < 0 || layer >= layers_ ||
      static_cast<std::int32_t>(H) != hidden_) {
    std::copy(x.begin(), x.end(), out.begin());
    l2_normalize(out);
    return;
  }

  // Optional residual metric scaling (neuron-lens §29: c -> s^2 * c when converting covectors).
  std::vector<float> scaled;
  const float* xp = x.data();
  if (apply_metric && !res_scale_.empty()) {
    scaled.resize(H);
    const float* sc = res_scale_.data() + static_cast<std::size_t>(layer) * H;
    for (std::size_t i = 0; i < H; ++i) {
      const float s = sc[i];
      scaled[i] = x[i] * s * s;
    }
    xp = scaled.data();
  }

  const auto* base = static_cast<const std::uint16_t*>(file_->tensor_ptr(*s_tensor_));
  std::vector<std::uint16_t> scratch;
  const std::size_t mat_elems = H * H;
  if (base != nullptr) {
    base += static_cast<std::size_t>(layer) * mat_elems;
  } else {
    scratch.resize(mat_elems);
    file_->read_range(s_tensor_->offset + static_cast<std::uint64_t>(layer) * mat_elems * 2ull,
                      static_cast<std::uint64_t>(mat_elems) * 2ull, scratch.data());
    base = scratch.data();
  }

  // Transpose matvec: out[j] = sum_i K_L[i, j] * xp[i] (sequential row scans along j!).
  std::fill(out.begin(), out.end(), 0.0f);
  if (!s_is_f16_) {
    for (std::size_t i = 0; i < H; ++i) {
      const float xi = xp[i];
      if (xi == 0.0f) continue;
      const std::uint16_t* row = base + i * H;
      for (std::size_t j = 0; j < H; ++j) {
        out[j] += bf16_to_f32(row[j]) * xi;
      }
    }
  } else {
    for (std::size_t i = 0; i < H; ++i) {
      const float xi = xp[i];
      if (xi == 0.0f) continue;
      const std::uint16_t* row = base + i * H;
      for (std::size_t j = 0; j < H; ++j) {
        out[j] += fp16_to_f32(row[j]) * xi;
      }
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
  if (frac < 0.28) return "association";
  if (frac < 0.60) return "workspace";
  return "motor";
}

float RSLensPack::vocab_skew(std::span<const float> logits) noexcept {
  if (logits.size() < 4) return 0.0f;
  // Subsample stride for blazing fast skewness over 248K vocab (stride=8 -> 31K exact samples).
  const std::size_t stride = logits.size() > 32768 ? 8 : 1;
  double mean = 0.0;
  std::size_t n = 0;
  for (std::size_t i = 0; i < logits.size(); i += stride) {
    mean += static_cast<double>(logits[i]);
    ++n;
  }
  mean /= static_cast<double>(n);
  double m2 = 0.0, m3 = 0.0;
  for (std::size_t i = 0; i < logits.size(); i += stride) {
    const double d = static_cast<double>(logits[i]) - mean;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
  }
  m2 /= static_cast<double>(n);
  m3 /= static_cast<double>(n);
  if (m2 < 1e-12) return 0.0f;
  return static_cast<float>(m3 / std::pow(m2, 1.5));
}

}  // namespace qwunner::model
