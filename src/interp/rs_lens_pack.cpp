#include "interp/rs_lens_pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace autobrane {

namespace {

float bf16_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

float fp16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return (h & 0x8000u) ? -f : f;
  }
  const uint32_t bits =
      (exp == 31) ? (sign | 0x7F800000u | (mant << 13)) : (sign | ((exp + 112u) << 23) | (mant << 13));
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

std::vector<float> read_f32_tensor(const SafetensorsTensor* t) {
  if (!t) return {};
  const auto n = static_cast<std::size_t>(t->numel());
  std::vector<float> out(n);
  if (t->dtype == "F32") {
    std::memcpy(out.data(), t->ptr, n * 4);
  } else if (t->dtype == "BF16") {
    const auto* p = reinterpret_cast<const uint16_t*>(t->ptr);
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
  } else if (t->dtype == "F16") {
    const auto* p = reinterpret_cast<const uint16_t*>(t->ptr);
    for (std::size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(p[i]);
  }
  return out;
}

}  // namespace

void RSLensPack::load(const std::filesystem::path& path, int32_t expected_layers,
                      int32_t expected_hidden) {
  unload();
  auto sf = std::make_unique<SafetensorsFile>(SafetensorsFile::open(path));
  r_tensor_ = sf->find("r_lens");
  s_tensor_ = sf->find("s_lens");
  if (!r_tensor_ && !s_tensor_) {
    throw std::runtime_error("RSLensPack missing both r_lens and s_lens: " + path.string());
  }
  const auto* ref = r_tensor_ ? r_tensor_ : s_tensor_;
  if (ref->shape.size() != 3) throw std::runtime_error("RSLensPack tensor must be 3D [L, H, H]");
  layers_ = static_cast<int32_t>(ref->shape[0]);
  hidden_ = static_cast<int32_t>(ref->shape[1]);
  if (expected_hidden > 0 && hidden_ != expected_hidden) {
    throw std::runtime_error("RSLensPack hidden_dim mismatch");
  }
  if (expected_layers > 0 && layers_ != expected_layers) {
    // Allow subset/superset tolerance only if caller passes 0
    layers_ = std::min(layers_, expected_layers);
  }
  r_is_f16_ = r_tensor_ && (r_tensor_->dtype == "F16");
  s_is_f16_ = s_tensor_ && (s_tensor_->dtype == "F16");

  res_scale_ = read_f32_tensor(sf->find("res_scale"));
  r_hub_ = read_f32_tensor(sf->find("r_hub"));
  s_hub_ = read_f32_tensor(sf->find("s_hub"));
  embed_mean_ = read_f32_tensor(sf->find("embed_mean"));
  auto fr = read_f32_tensor(sf->find("final_rms"));
  final_rms_ = fr.empty() ? 1.0f : fr[0];
  file_ = std::move(sf);
}

void RSLensPack::unload() {
  file_.reset();
  r_tensor_ = nullptr;
  s_tensor_ = nullptr;
  layers_ = 0;
  hidden_ = 0;
  res_scale_.clear();
  r_hub_.clear();
  s_hub_.clear();
  embed_mean_.clear();
}

void RSLensPack::apply_r(int32_t layer, std::span<const float> x, std::span<float> out,
                         bool hub_strip, float target_rms) const {
  const int H = static_cast<int>(x.size());
  if (!r_tensor_ || layer < 0 || layer >= layers_ || H != hidden_) {
    std::copy(x.begin(), x.end(), out.begin());
  } else {
    const auto* mat = reinterpret_cast<const uint16_t*>(r_tensor_->ptr) +
                      static_cast<std::size_t>(layer) * H * H;
    for (int r = 0; r < H; ++r) {
      double acc = 0.0;
      const uint16_t* row = mat + static_cast<std::size_t>(r) * H;
      if (r_is_f16_) {
        for (int c = 0; c < H; ++c) acc += static_cast<double>(fp16_to_f32(row[c])) * x[c];
      } else {
        for (int c = 0; c < H; ++c) acc += static_cast<double>(bf16_to_f32(row[c])) * x[c];
      }
      out[r] = static_cast<float>(acc);
    }
  }
  if (hub_strip && r_hub_.size() >= static_cast<std::size_t>(layer + 1) * H) {
    const float* hub = r_hub_.data() + static_cast<std::size_t>(layer) * H;
    double dot = 0.0;
    for (int i = 0; i < H; ++i) dot += static_cast<double>(out[i]) * hub[i];
    for (int i = 0; i < H; ++i) out[i] -= static_cast<float>(dot) * hub[i];
  }
  if (target_rms > 0.0f) {
    double s2 = 0.0;
    for (int i = 0; i < H; ++i) s2 += static_cast<double>(out[i]) * out[i];
    const float rms = static_cast<float>(std::sqrt(s2 / std::max(1, H) + 1e-8));
    const float sc = target_rms / rms;
    for (int i = 0; i < H; ++i) out[i] *= sc;
  }
}

void RSLensPack::apply_r_batch(int32_t layer, std::span<const float> x_flat, int32_t count,
                               std::span<float> out_flat, bool hub_strip,
                               float target_rms) const {
  if (count <= 0) return;
  const int H = static_cast<int>(x_flat.size() / static_cast<std::size_t>(count));
  if (H <= 0 || out_flat.size() < static_cast<std::size_t>(count) * H) return;

  if (!r_tensor_ || layer < 0 || layer >= layers_ || H != hidden_) {
    std::copy_n(x_flat.data(), static_cast<std::size_t>(count) * H, out_flat.data());
  } else {
    const auto* mat = reinterpret_cast<const uint16_t*>(r_tensor_->ptr) +
                      static_cast<std::size_t>(layer) * H * H;
    const bool is_f16 = r_is_f16_;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int n_threads = std::min<int>(static_cast<int>(hw), std::max(1, H / 128));

    auto worker = [&](int r_begin, int r_end) {
      std::vector<float> row_f32(static_cast<std::size_t>(H));
      for (int r = r_begin; r < r_end; ++r) {
        const uint16_t* row = mat + static_cast<std::size_t>(r) * H;
        if (is_f16) {
          for (int c = 0; c < H; ++c) row_f32[static_cast<std::size_t>(c)] = fp16_to_f32(row[c]);
        } else {
          for (int c = 0; c < H; ++c) row_f32[static_cast<std::size_t>(c)] = bf16_to_f32(row[c]);
        }
        const float* rf = row_f32.data();
        for (int t = 0; t < count; ++t) {
          const float* xt = x_flat.data() + static_cast<std::size_t>(t) * H;
          float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
          int c = 0;
          for (; c + 3 < H; c += 4) {
            acc0 += rf[c] * xt[c];
            acc1 += rf[c + 1] * xt[c + 1];
            acc2 += rf[c + 2] * xt[c + 2];
            acc3 += rf[c + 3] * xt[c + 3];
          }
          float acc = (acc0 + acc1) + (acc2 + acc3);
          for (; c < H; ++c) acc += rf[c] * xt[c];
          out_flat[static_cast<std::size_t>(t) * H + r] = acc;
        }
      }
    };

    if (n_threads <= 1) {
      worker(0, H);
    } else {
      std::vector<std::thread> threads;
      threads.reserve(static_cast<std::size_t>(n_threads));
      const int chunk = (H + n_threads - 1) / n_threads;
      for (int tid = 0; tid < n_threads; ++tid) {
        const int r0 = tid * chunk;
        const int r1 = std::min(H, r0 + chunk);
        if (r0 < r1) threads.emplace_back(worker, r0, r1);
      }
      for (auto& th : threads) th.join();
    }
  }

  const bool do_hub = hub_strip && (r_hub_.size() >= static_cast<std::size_t>(layer + 1) * H);
  const float* hub = do_hub ? (r_hub_.data() + static_cast<std::size_t>(layer) * H) : nullptr;

  for (int t = 0; t < count; ++t) {
    float* out = out_flat.data() + static_cast<std::size_t>(t) * H;
    if (do_hub) {
      double dot = 0.0;
      for (int i = 0; i < H; ++i) dot += static_cast<double>(out[i]) * hub[i];
      const float d = static_cast<float>(dot);
      for (int i = 0; i < H; ++i) out[i] -= d * hub[i];
    }
    if (target_rms > 0.0f) {
      double s2 = 0.0;
      for (int i = 0; i < H; ++i) s2 += static_cast<double>(out[i]) * out[i];
      const float rms = static_cast<float>(std::sqrt(s2 / std::max(1, H) + 1e-8));
      const float sc = target_rms / rms;
      for (int i = 0; i < H; ++i) out[i] *= sc;
    }
  }
}

void RSLensPack::apply_s(int32_t layer, std::span<const float> x, std::span<float> out,
                         bool hub_strip, bool apply_metric) const {
  const int H = static_cast<int>(x.size());
  std::vector<float> xv(x.begin(), x.end());
  if (apply_metric && res_scale_.size() >= static_cast<std::size_t>(layer + 1) * H) {
    const float* rs = res_scale_.data() + static_cast<std::size_t>(layer) * H;
    for (int i = 0; i < H; ++i) xv[i] *= (rs[i] * rs[i]);
  }
  if (!s_tensor_ || layer < 0 || layer >= layers_ || H != hidden_) {
    std::copy(xv.begin(), xv.end(), out.begin());
  } else {
    const auto* mat = reinterpret_cast<const uint16_t*>(s_tensor_->ptr) +
                      static_cast<std::size_t>(layer) * H * H;
    std::fill(out.begin(), out.end(), 0.0f);
    // q = K_L^T * x
    for (int r = 0; r < H; ++r) {
      const float xr = xv[r];
      const uint16_t* row = mat + static_cast<std::size_t>(r) * H;
      if (s_is_f16_) {
        for (int c = 0; c < H; ++c) out[c] += fp16_to_f32(row[c]) * xr;
      } else {
        for (int c = 0; c < H; ++c) out[c] += bf16_to_f32(row[c]) * xr;
      }
    }
  }
  if (hub_strip && s_hub_.size() >= static_cast<std::size_t>(layer + 1) * H) {
    const float* hub = s_hub_.data() + static_cast<std::size_t>(layer) * H;
    double dot = 0.0;
    for (int i = 0; i < H; ++i) dot += static_cast<double>(out[i]) * hub[i];
    for (int i = 0; i < H; ++i) out[i] -= static_cast<float>(dot) * hub[i];
  }
  double n2 = 0.0;
  for (int i = 0; i < H; ++i) n2 += static_cast<double>(out[i]) * out[i];
  const float inv = static_cast<float>(1.0 / std::max(std::sqrt(n2), 1e-8));
  for (int i = 0; i < H; ++i) out[i] *= inv;
}

float RSLensPack::embed_mean_dot(std::span<const float> q) const noexcept {
  if (embed_mean_.size() != q.size()) return 0.0f;
  double acc = 0.0;
  for (std::size_t i = 0; i < q.size(); ++i) acc += static_cast<double>(q[i]) * embed_mean_[i];
  return static_cast<float>(acc);
}

std::string RSLensPack::depth_band(int32_t layer, int32_t num_layers) {
  const float frac = num_layers > 1 ? static_cast<float>(layer) / static_cast<float>(num_layers - 1) : 0.0f;
  if (frac < 0.25f) return "sensory";
  if (frac < 0.55f) return "association";
  if (frac < 0.85f) return "workspace";
  return "motor";
}

float RSLensPack::vocab_skew(std::span<const float> logits) noexcept {
  const std::size_t n = logits.size();
  if (n < 3) return 0.0f;
  double mean = 0.0;
  for (float v : logits) mean += v;
  mean /= static_cast<double>(n);
  double m2 = 0.0, m3 = 0.0;
  for (float v : logits) {
    const double d = v - mean;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
  }
  m2 /= static_cast<double>(n);
  m3 /= static_cast<double>(n);
  const double sd = std::sqrt(std::max(m2, 1e-12));
  return static_cast<float>(m3 / (sd * sd * sd));
}

}  // namespace autobrane
