// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "model/loop_weights.h"

#include "core/device.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwunner::model {
namespace {

using nlohmann::json;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

std::filesystem::path resolve_bundle_dir(const std::filesystem::path& input,
                                         std::int32_t depth_override) {
  namespace fs = std::filesystem;
  if (fs::is_regular_file(input) && input.extension() == ".safetensors") {
    return input.parent_path();
  }
  if (fs::is_regular_file(input / "loop_adapter_mlx.safetensors") &&
      fs::is_regular_file(input / "loop_adapter_mlx.json")) {
    return input;
  }
  const std::string variant =
      depth_override >= 2 ? ("default_t" + std::to_string(depth_override)) : "default_t3";
  const std::vector<fs::path> candidates = {
      input / "mlx" / variant,
      input / "sushi" / variant,
      input / "loop",
      input / "mlx" / "default_t3",
      input / "sushi" / "default_t3",
      input / "mlx" / "default_t2",
      input / "sushi" / "default_t2",
  };
  for (const auto& c : candidates) {
    if (fs::is_regular_file(c / "loop_adapter_mlx.safetensors") &&
        fs::is_regular_file(c / "loop_adapter_mlx.json")) {
      return c;
    }
  }
  throw std::runtime_error("loop: cannot find loop_adapter_mlx.{safetensors,json} under " +
                           input.string());
}

std::vector<float> read_f32_vec(const SafetensorsFile& sf, const std::string& name,
                                std::int64_t expect_elems, std::uint64_t& bytes_read) {
  const auto& t = sf.at(name);
  if (t.numel() != expect_elems) {
    throw std::runtime_error("loop: tensor " + name + " has " + std::to_string(t.numel()) +
                             " elements, expected " + std::to_string(expect_elems));
  }
  bytes_read += t.bytes;
  std::vector<float> out(static_cast<std::size_t>(expect_elems));
  if (t.dtype == "F32") {
    sf.read(t, out.data());
  } else if (t.dtype == "BF16") {
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(expect_elems));
    sf.read(t, raw.data());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16;
      std::memcpy(&out[i], &bits, sizeof(float));
    }
  } else {
    throw std::runtime_error("loop: unsupported dtype " + t.dtype + " for " + name);
  }
  return out;
}

// Reads BF16/F32 matrix stored as [rows, cols] and transposes to [cols, rows] (N=cols, K=rows)
// for Qwunner's linear_forward (y = x @ W^T).
std::vector<std::uint16_t> read_bf16_transposed(const SafetensorsFile& sf, const std::string& name,
                                                std::int64_t rows, std::int64_t cols,
                                                std::uint64_t& bytes_read) {
  const auto& t = sf.at(name);
  if (t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols) {
    throw std::runtime_error("loop: tensor " + name + " shape mismatch (expected [" +
                             std::to_string(rows) + ", " + std::to_string(cols) + "])");
  }
  bytes_read += t.bytes;
  std::vector<std::uint16_t> src(static_cast<std::size_t>(rows * cols));
  if (t.dtype == "BF16") {
    sf.read(t, src.data());
  } else if (t.dtype == "F32") {
    std::vector<float> f32(static_cast<std::size_t>(rows * cols));
    sf.read(t, f32.data());
    for (std::size_t i = 0; i < f32.size(); ++i) {
      const __nv_bfloat16 b = __float2bfloat16(f32[i]);
      std::memcpy(&src[i], &b, sizeof(std::uint16_t));
    }
  } else {
    throw std::runtime_error("loop: unsupported dtype " + t.dtype + " for " + name);
  }
  std::vector<std::uint16_t> dst(static_cast<std::size_t>(rows * cols));
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < cols; ++c) {
      dst[static_cast<std::size_t>(c * rows + r)] = src[static_cast<std::size_t>(r * cols + c)];
    }
  }
  return dst;
}

}  // namespace

LoopAdapterWeights LoopAdapterWeights::load(const std::filesystem::path& loop_dir,
                                            const ModelConfig& model_cfg, cudaStream_t stream,
                                            const LoopLoadOptions& opt) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto bundle = resolve_bundle_dir(loop_dir, opt.depth_override);
  const auto js_path = bundle / "loop_adapter_mlx.json";
  const auto st_path = bundle / "loop_adapter_mlx.safetensors";

  std::ifstream in(js_path);
  if (!in) throw std::runtime_error("loop: cannot open " + js_path.string());
  const json meta = json::parse(in);

  LoopAdapterWeights w;
  w.mixer_slot_.assign(static_cast<std::size_t>(model_cfg.layers), -1);
  LoopAdapterConfig& c = w.cfg_;
  const std::int32_t file_pass = meta.at("num_passes").get<std::int32_t>();
  c.num_passes = opt.depth_override > 0 ? opt.depth_override : file_pass;
  c.core_start = meta.value("core_start", 12);
  c.core_end = meta.value("core_end", 28);
  c.hc_count = meta.value("hc_count", model_cfg.streams);
  c.hidden_size = meta.value("hidden_size", model_cfg.hidden);
  c.delta_rms_match = meta.value("delta_rms_match", false);
  c.sushi_compat = meta.value("sushi_compat", false);
  const std::string s_hat_mode = meta.value("s_hat_mode", std::string("rms_match"));
  if (s_hat_mode == "rms_match") c.mul_ref_rms = false;
  else if (s_hat_mode == "mul_ref_rms") c.mul_ref_rms = true;
  else throw std::runtime_error("loop: unsupported s_hat_mode: " + s_hat_mode);

  const std::string mixer_src = meta.value("mixer_source", std::string("core_exit"));
  if (mixer_src == "core_exit") c.mixer_from_core_exit = true;
  else throw std::runtime_error("loop: unsupported mixer_source (requires core_exit): " + mixer_src);

  c.loop_cd_omega = opt.cd_omega_override.has_value()
                        ? *opt.cd_omega_override
                        : meta.value("loop_cd_omega", 0.0f);
  const std::string cd_ref = meta.value("loop_cd_ref", std::string("first"));
  c.loop_cd_ref_first = opt.cd_ref_first_override.has_value()
                            ? *opt.cd_ref_first_override
                            : (cd_ref == "first");
  const std::string cd_rms = meta.value("loop_cd_rms_mode", std::string("per_stream"));
  c.loop_cd_rms_global = (cd_rms == "global");

  if (c.hc_count != model_cfg.streams || c.hidden_size != model_cfg.hidden) {
    throw std::runtime_error("loop: adapter dimensions (" + std::to_string(c.hc_count) + "x" +
                             std::to_string(c.hidden_size) + ") do not match model (" +
                             std::to_string(model_cfg.streams) + "x" +
                             std::to_string(model_cfg.hidden) + ")");
  }
  if (c.core_start < 0 || c.core_start >= c.core_end || c.core_end > model_cfg.layers) {
    throw std::runtime_error("loop: invalid core range [" + std::to_string(c.core_start) + ", " +
                             std::to_string(c.core_end) + ")");
  }
  if (c.num_passes < 1) {
    throw std::runtime_error("loop: num_passes must be >= 1");
  }
  if (c.num_passes == 1) {
    spdlog::info("qwunner: loop adapter disabled (--loop-depth 1)");
    return w;
  }
  if (c.num_passes > file_pass) {
    throw std::runtime_error("loop: requested depth " + std::to_string(c.num_passes) +
                             " exceeds sidecar num_passes=" + std::to_string(file_pass) + " in " +
                             bundle.string());
  }
  if (c.num_passes != file_pass) {
    spdlog::warn("qwunner: running loop depth {} on a sidecar pre-folded for num_passes={} ({})",
                 c.num_passes, file_pass, bundle.string());
  }

  c.mixer_layers = meta.value("mixer_layers", std::vector<std::int32_t>{});
  for (std::int32_t lid : c.mixer_layers) {
    if (lid < c.core_start || lid >= c.core_end) {
      throw std::runtime_error("loop: mixer layer " + std::to_string(lid) + " outside core [" +
                               std::to_string(c.core_start) + ", " + std::to_string(c.core_end) +
                               ")");
    }
  }

  SafetensorsFile sf(st_path);
  for (const auto& t : sf.tensors()) {
    if (t.name.find(".layers.") != std::string::npos) {
      throw std::runtime_error("loop: sidecar contains layer LoRA tensor '" + t.name +
                               "'; zero-LoRA pure-recurrence adapters are supported");
    }
  }

  const std::int64_t SH = static_cast<std::int64_t>(model_cfg.stream_hidden());
  const auto& ea_t = sf.at("workspace_entry.entry_a_t");
  if (ea_t.shape.size() != 2 || ea_t.shape[0] != 2 * SH) {
    throw std::runtime_error("loop: unexpected workspace_entry.entry_a_t shape");
  }
  c.entry_rank = static_cast<std::int32_t>(ea_t.shape[1]);

  if (!c.mixer_layers.empty()) {
    const auto& ma_t = sf.at("mixer." + std::to_string(c.mixer_layers.front()) + ".mix_a_t");
    if (ma_t.shape.size() != 2 || ma_t.shape[0] != SH) {
      throw std::runtime_error("loop: unexpected mixer mix_a_t shape");
    }
    c.mixer_rank = static_cast<std::int32_t>(ma_t.shape[1]);
  }

  struct Blob {
    std::vector<std::uint8_t> bytes;
    std::uint64_t offset = 0;
    void (*bind)(void* dev_ptr, void* target) = nullptr;
    void* target = nullptr;
  };
  std::vector<Blob> blobs;
  std::uint64_t total_dev = 0;

  auto add_f32 = [&](std::vector<float> vec, const float** dst_ptr) {
    Blob b;
    b.bytes.resize(vec.size() * sizeof(float));
    std::memcpy(b.bytes.data(), vec.data(), b.bytes.size());
    b.offset = total_dev;
    total_dev = align_up(total_dev + b.bytes.size());
    b.bind = [](void* p, void* t) { *static_cast<const float**>(t) = static_cast<const float*>(p); };
    b.target = dst_ptr;
    blobs.push_back(std::move(b));
  };
  auto add_bf16 = [&](std::vector<std::uint16_t> vec, kernels::LinearWeight* dst_w, std::int32_t n,
                      std::int32_t k) {
    dst_w->format = kernels::WeightFormat::BF16;
    dst_w->n = n;
    dst_w->k = k;
    dst_w->scales = nullptr;
    dst_w->scale2 = 1.0f;
    Blob b;
    b.bytes.resize(vec.size() * sizeof(std::uint16_t));
    std::memcpy(b.bytes.data(), vec.data(), b.bytes.size());
    b.offset = total_dev;
    total_dev = align_up(total_dev + b.bytes.size());
    b.bind = [](void* p, void* t) { static_cast<kernels::LinearWeight*>(t)->data = p; };
    b.target = dst_w;
    blobs.push_back(std::move(b));
  };

  const std::int32_t extra_passes = c.num_passes - 1;
  w.entry_passes_.resize(static_cast<std::size_t>(extra_passes));
  w.mixers_.resize(c.mixer_layers.size());

  {
    auto ns = read_f32_vec(sf, "workspace_entry.norm_s.weight", SH, w.bytes_read_);
    for (float& v : ns) v += 1.0f;
    add_f32(std::move(ns), &w.entry_norm_s_1p_);

    auto na = read_f32_vec(sf, "workspace_entry.norm_a.weight", SH, w.bytes_read_);
    for (float& v : na) v += 1.0f;
    add_f32(std::move(na), &w.entry_norm_a_1p_);

    auto ea = read_bf16_transposed(sf, "workspace_entry.entry_a_t", 2 * SH, c.entry_rank,
                                   w.bytes_read_);
    add_bf16(std::move(ea), &w.entry_a_, c.entry_rank, static_cast<std::int32_t>(2 * SH));

    auto eb = read_bf16_transposed(sf, "workspace_entry.entry_b_t", c.entry_rank, SH,
                                   w.bytes_read_);
    add_bf16(std::move(eb), &w.entry_b_, static_cast<std::int32_t>(SH), c.entry_rank);
  }

  for (std::int32_t p = 1; p < c.num_passes; ++p) {
    const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
    auto gs = read_f32_vec(sf, pfx + "gs_tanh", SH, w.bytes_read_);
    add_f32(std::move(gs), &w.entry_passes_[static_cast<std::size_t>(p - 1)].gs_tanh);

    std::vector<float> gm;
    if (c.delta_rms_match && sf.contains(pfx + "gm_tanh")) {
      gm = read_f32_vec(sf, pfx + "gm_tanh", SH, w.bytes_read_);
    } else {
      gm = read_f32_vec(sf, pfx + "gm", SH, w.bytes_read_);
      if (c.delta_rms_match && !c.sushi_compat) {
        for (float& v : gm) v = std::tanh(v);
      }
    }
    add_f32(std::move(gm), &w.entry_passes_[static_cast<std::size_t>(p - 1)].gm_eff);
  }

  for (std::size_t mi = 0; mi < c.mixer_layers.size(); ++mi) {
    const std::int32_t lid = c.mixer_layers[mi];
    w.mixer_slot_[static_cast<std::size_t>(lid)] = static_cast<std::int32_t>(mi);
    LoopMixerLayerWeights& m = w.mixers_[mi];
    m.layer_idx = lid;
    m.passes.resize(static_cast<std::size_t>(extra_passes));

    const std::string mpfx = "mixer." + std::to_string(lid) + ".";
    auto nw = read_f32_vec(sf, mpfx + "norm.weight", SH, w.bytes_read_);
    for (float& v : nw) v += 1.0f;
    add_f32(std::move(nw), &m.norm_1p);

    auto ma = read_bf16_transposed(sf, mpfx + "mix_a_t", SH, c.mixer_rank, w.bytes_read_);
    add_bf16(std::move(ma), &m.mix_a, c.mixer_rank, static_cast<std::int32_t>(SH));

    auto mb = read_bf16_transposed(sf, mpfx + "mix_b_t", c.mixer_rank, SH, w.bytes_read_);
    add_bf16(std::move(mb), &m.mix_b, static_cast<std::int32_t>(SH), c.mixer_rank);

    for (std::int32_t p = 1; p < c.num_passes; ++p) {
      const std::string ppfx =
          "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
      std::vector<float> gamma;
      if (c.delta_rms_match && sf.contains(ppfx + "gamma_tanh")) {
        gamma = read_f32_vec(sf, ppfx + "gamma_tanh", SH, w.bytes_read_);
      } else {
        gamma = read_f32_vec(sf, ppfx + "gamma", SH, w.bytes_read_);
        if (c.delta_rms_match && !c.sushi_compat) {
          for (float& v : gamma) v = std::tanh(v);
        }
      }
      add_f32(std::move(gamma), &m.passes[static_cast<std::size_t>(p - 1)].gamma_eff);

      std::vector<float> dk;
      if (c.delta_rms_match && sf.contains(ppfx + "one_plus_dkappa_tanh")) {
        dk = read_f32_vec(sf, ppfx + "one_plus_dkappa_tanh", SH, w.bytes_read_);
      } else {
        dk = read_f32_vec(sf, ppfx + "one_plus_dkappa", SH, w.bytes_read_);
        if (c.delta_rms_match && !c.sushi_compat) {
          for (float& v : dk) v = 1.0f + std::tanh(v - 1.0f);
        }
      }
      add_f32(std::move(dk), &m.passes[static_cast<std::size_t>(p - 1)].one_plus_dkappa_eff);
    }
  }

  std::vector<std::uint8_t> host_image(static_cast<std::size_t>(total_dev), 0);
  for (const auto& b : blobs) {
    std::memcpy(host_image.data() + b.offset, b.bytes.data(), b.bytes.size());
  }
  w.dev_ = DeviceBuffer(static_cast<std::size_t>(total_dev));
  CUDA_CHECK(cudaMemcpyAsync(w.dev_.p, host_image.data(), host_image.size(), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  auto* base = static_cast<std::uint8_t*>(w.dev_.p);
  for (const auto& b : blobs) {
    b.bind(base + b.offset, b.target);
  }

  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  spdlog::info(
      "qwunner: loaded pre-trained loop adapter ({}): T={} core=[{},{}), {} mixers, "
      "delta_rms_match={}, cd_omega={:.2f} ({}) ({:.1f} MiB VRAM in {:.2f}s)",
      bundle.string(), c.num_passes, c.core_start, c.core_end, c.mixer_layers.size(),
      c.delta_rms_match ? "on" : "off", c.loop_cd_omega,
      c.loop_cd_ref_first ? "first" : "prev",
      static_cast<double>(w.vram_bytes()) / double(1 << 20), secs);
  return w;
}

}  // namespace qwunner::model
