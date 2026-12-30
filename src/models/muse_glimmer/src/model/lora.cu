#include "model/lora.h"

#include "core/mask_cuda_check.h"
#include "core/mask_safetensors.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mask {
namespace {

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------- PEFT config parsing

struct ParsedPeftConfig {
  std::string base_model;
  int r = 0;
  float lora_alpha = 0.0f;
  bool use_rslora = false;
  bool from_json = false;
  std::map<std::string, int> rank_pattern;
  std::map<std::string, float> alpha_pattern;

  float scaling_for(const std::string& mod_key, int actual_r) const {
    int eff_r = actual_r > 0 ? actual_r : r;
    float eff_a = lora_alpha;
    for (const auto& [pat, val] : rank_pattern) {
      if (!pat.empty() && mod_key.find(pat) != std::string::npos && val > 0) {
        eff_r = val;
        break;
      }
    }
    for (const auto& [pat, val] : alpha_pattern) {
      if (!pat.empty() && mod_key.find(pat) != std::string::npos) {
        eff_a = val;
        break;
      }
    }
    if (eff_r <= 0) return 1.0f;
    if (!from_json && eff_a <= 0.0f) return 1.0f;
    if (eff_a <= 0.0f) eff_a = static_cast<float>(eff_r);
    return use_rslora ? (eff_a / std::sqrt(static_cast<float>(eff_r)))
                      : (eff_a / static_cast<float>(eff_r));
  }
};

fs::path find_adapter_config_json(const fs::path& path) {
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    const auto cfg = path / "adapter_config.json";
    if (fs::exists(cfg, ec)) return cfg;
  } else if (path.has_parent_path()) {
    const auto cfg = path.parent_path() / "adapter_config.json";
    if (fs::exists(cfg, ec)) return cfg;
  }
  return {};
}

ParsedPeftConfig parse_peft_config(const fs::path& path) {
  ParsedPeftConfig cfg;
  const auto cfg_path = find_adapter_config_json(path);
  if (cfg_path.empty()) return cfg;

  std::ifstream ifs(cfg_path);
  if (!ifs) return cfg;
  const auto j = nlohmann::json::parse(ifs);
  cfg.from_json = true;
  if (j.contains("base_model_name_or_path") && j["base_model_name_or_path"].is_string()) {
    cfg.base_model = j["base_model_name_or_path"].get<std::string>();
  }
  if (j.contains("r") && j["r"].is_number_integer()) cfg.r = j["r"].get<int>();
  if (j.contains("lora_alpha") && j["lora_alpha"].is_number()) {
    cfg.lora_alpha = j["lora_alpha"].get<float>();
  }
  if (j.contains("use_rslora") && j["use_rslora"].is_boolean()) {
    cfg.use_rslora = j["use_rslora"].get<bool>();
  }
  if (j.contains("rank_pattern") && j["rank_pattern"].is_object()) {
    for (const auto& [k, v] : j["rank_pattern"].items()) {
      if (v.is_number_integer()) cfg.rank_pattern[k] = v.get<int>();
    }
  }
  if (j.contains("alpha_pattern") && j["alpha_pattern"].is_object()) {
    for (const auto& [k, v] : j["alpha_pattern"].items()) {
      if (v.is_number()) cfg.alpha_pattern[k] = v.get<float>();
    }
  }
  return cfg;
}

fs::path resolve_weights_file(const fs::path& path) {
  if (path.empty()) {
    throw std::invalid_argument("MaskLoraRuntime: empty adapter path");
  }
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    throw std::runtime_error("MaskLoraRuntime: adapter path does not exist: " + path.string());
  }
  if (fs::is_regular_file(path, ec)) return path;
  if (fs::is_directory(path, ec)) {
    const auto standard = path / "adapter_model.safetensors";
    if (fs::exists(standard, ec)) return standard;
    if (fs::exists(path / "adapter_model.safetensors.index.json", ec)) {
      throw std::runtime_error(
          "MaskLoraRuntime: sharded adapter_model.safetensors.index.json is not yet supported: " +
          path.string());
    }
    std::vector<fs::path> cands;
    for (const auto& ent : fs::directory_iterator(path, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
        cands.push_back(ent.path());
      }
    }
    std::sort(cands.begin(), cands.end());
    if (!cands.empty()) return cands.front();
  }
  throw std::runtime_error("MaskLoraRuntime: no .safetensors adapter weights found in " +
                           path.string());
}

std::string_view strip_prefix(std::string_view s, std::string_view pfx) {
  if (s.size() >= pfx.size() && s.substr(0, pfx.size()) == pfx) {
    return s.substr(pfx.size());
  }
  return s;
}

bool ends_with(std::string_view s, std::string_view sfx) {
  return s.size() >= sfx.size() && s.substr(s.size() - sfx.size()) == sfx;
}

struct ParsedTensorKey {
  std::string module_key;
  int layer = -1;
  std::string proj;  // "q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"
  bool is_b = false;
};

ParsedTensorKey parse_lora_tensor_key(const std::string& raw_name) {
  std::string_view s = raw_name;
  bool is_a = false;
  bool is_b = false;
  if (ends_with(s, ".lora_A.weight") || ends_with(s, ".lora_a.weight")) {
    is_a = true;
    s.remove_suffix(14);
  } else if (ends_with(s, ".lora_B.weight") || ends_with(s, ".lora_b.weight")) {
    is_b = true;
    s.remove_suffix(14);
  } else if (ends_with(s, ".lora_A.default.weight") || ends_with(s, ".lora_a.default.weight")) {
    is_a = true;
    s.remove_suffix(22);
  } else if (ends_with(s, ".lora_B.default.weight") || ends_with(s, ".lora_b.default.weight")) {
    is_b = true;
    s.remove_suffix(22);
  }
  if (!is_a && !is_b) {
    throw std::runtime_error("MaskLoraRuntime: unrecognized LoRA tensor key '" + raw_name + "'");
  }

  ParsedTensorKey out;
  out.module_key = std::string(s);
  out.is_b = is_b;

  s = strip_prefix(s, "base_model.model.");
  s = strip_prefix(s, "model.");
  constexpr std::string_view kLayersPfx = "language_model.layers.";
  if (s.size() <= kLayersPfx.size() || s.substr(0, kLayersPfx.size()) != kLayersPfx) {
    throw std::runtime_error("MaskLoraRuntime: unsupported module target '" + raw_name +
                             "' (expected language_model.layers.<L>.self_attn.<proj>)");
  }
  s.remove_prefix(kLayersPfx.size());

  const std::size_t dot = s.find('.');
  if (dot == std::string_view::npos || dot == 0) {
    throw std::runtime_error("MaskLoraRuntime: malformed layer index in '" + raw_name + "'");
  }
  const std::string layer_str(s.substr(0, dot));
  for (char ch : layer_str) {
    if (ch < '0' || ch > '9') {
      throw std::runtime_error("MaskLoraRuntime: non-numeric layer index in '" + raw_name + "'");
    }
  }
  out.layer = std::stoi(layer_str);
  s.remove_prefix(dot + 1);

  constexpr std::string_view kAttnPfx = "self_attn.";
  if (s.size() <= kAttnPfx.size() || s.substr(0, kAttnPfx.size()) != kAttnPfx) {
    throw std::runtime_error("MaskLoraRuntime: unsupported projection '" + raw_name +
                             "' (only self_attn.{q,k,v,gate,o}_proj are supported on Muse Glimmer)");
  }
  s.remove_prefix(kAttnPfx.size());
  out.proj = std::string(s);
  if (out.proj != "q_proj" && out.proj != "k_proj" && out.proj != "v_proj" &&
      out.proj != "gate_proj" && out.proj != "o_proj") {
    throw std::runtime_error("MaskLoraRuntime: unsupported self_attn projection '" + out.proj +
                             "' in '" + raw_name + "'");
  }
  return out;
}

std::vector<__nv_bfloat16> read_tensor_as_bf16(const SafetensorsFile& sf,
                                               const SafetensorEntry& ent) {
  if (ent.shape.size() != 2 || ent.shape[0] <= 0 || ent.shape[1] <= 0) {
    throw std::runtime_error("MaskLoraRuntime: expected 2D tensor for '" + ent.name + "'");
  }
  const std::size_t numel =
      static_cast<std::size_t>(ent.shape[0]) * static_cast<std::size_t>(ent.shape[1]);
  const void* src = sf.data(ent.name);
  std::vector<__nv_bfloat16> out(numel);

  if (ent.dtype == "BF16") {
    if (ent.nbytes != numel * 2) {
      throw std::runtime_error("MaskLoraRuntime: byte size mismatch for BF16 '" + ent.name + "'");
    }
    std::memcpy(out.data(), src, ent.nbytes);
  } else if (ent.dtype == "F16") {
    if (ent.nbytes != numel * 2) {
      throw std::runtime_error("MaskLoraRuntime: byte size mismatch for F16 '" + ent.name + "'");
    }
    const auto* fp = static_cast<const __half*>(src);
    for (std::size_t i = 0; i < numel; ++i) {
      out[i] = __float2bfloat16(__half2float(fp[i]));
    }
  } else if (ent.dtype == "F32") {
    if (ent.nbytes != numel * 4) {
      throw std::runtime_error("MaskLoraRuntime: byte size mismatch for F32 '" + ent.name + "'");
    }
    const auto* fp = static_cast<const float*>(src);
    for (std::size_t i = 0; i < numel; ++i) {
      out[i] = __float2bfloat16(fp[i]);
    }
  } else {
    throw std::runtime_error("MaskLoraRuntime: unsupported dtype '" + ent.dtype + "' for '" +
                             ent.name + "' (expected BF16, F16, or F32)");
  }
  return out;
}

// ------------------------------------------------------------------------------- CUDA kernels

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__global__ void set_scalar_f32_kernel(float* dst, float val) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

// Computes tmp[t, r] = (A[r, :] . dequant(act[t, :])) for fragment-ordered ActQuantBufs.
// Grid: (rank, T), Block: 256 (8 warps).
__global__ void __launch_bounds__(256) lora_a_from_act_kernel(
    const std::int8_t* __restrict__ codes,
    const std::int8_t* __restrict__ codes_hi,
    const float* __restrict__ act_scale,
    int code_stride,
    const __nv_bfloat16* __restrict__ A,
    int in_dim,
    int rank,
    const float* __restrict__ lora_scale,
    float* __restrict__ tmp) {
  if (fabsf(*lora_scale) <= 1e-6f) return;

  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t n_groups = static_cast<std::uint32_t>(in_dim) >> 8;
  const std::uint32_t q = lane & 3u;
  const std::uint32_t lane_frag_off =
      (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;

  const std::int8_t* row_lo = codes + static_cast<std::size_t>(t) * code_stride;
  const std::int8_t* row_hi = codes_hi ? (codes_hi + static_cast<std::size_t>(t) * code_stride)
                                       : nullptr;
  const __nv_bfloat16* Arow = A + static_cast<std::size_t>(r) * in_dim;

  float acc = 0.0f;
  for (std::uint32_t g = warp; g < n_groups; g += 8u) {
    const std::uint64_t at = static_cast<std::uint64_t>(g) * 256u + lane_frag_off;
    const std::uint32_t lo0 = *reinterpret_cast<const std::uint32_t*>(row_lo + at);
    const std::uint32_t lo1 = *reinterpret_cast<const std::uint32_t*>(row_lo + at + 64u);
    const std::uint32_t hi0 = row_hi ? *reinterpret_cast<const std::uint32_t*>(row_hi + at) : 0u;
    const std::uint32_t hi1 =
        row_hi ? *reinterpret_cast<const std::uint32_t*>(row_hi + at + 64u) : 0u;
    const std::uint32_t e0 = g * 256u + lane * 8u;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      std::int32_t c0 = static_cast<std::int32_t>(static_cast<std::int8_t>((lo0 >> (8 * j)) & 0xFFu));
      std::int32_t c1 = static_cast<std::int32_t>(static_cast<std::int8_t>((lo1 >> (8 * j)) & 0xFFu));
      if (row_hi) {
        c0 += static_cast<std::int32_t>(static_cast<std::int8_t>((hi0 >> (8 * j)) & 0xFFu)) << 8;
        c1 += static_cast<std::int32_t>(static_cast<std::int8_t>((hi1 >> (8 * j)) & 0xFFu)) << 8;
      }
      acc = fmaf(static_cast<float>(c0), __bfloat162float(Arow[e0 + j]), acc);
      acc = fmaf(static_cast<float>(c1), __bfloat162float(Arow[e0 + 4u + j]), acc);
    }
  }

  acc = warp_sum_f32(acc);
  __shared__ float sm[8];
  if (lane == 0u) sm[warp] = acc;
  __syncthreads();
  if (warp == 0u) {
    float s = (lane < 8u) ? sm[lane] : 0.0f;
    s = warp_sum_f32(s);
    if (lane == 0u) tmp[static_cast<std::size_t>(t) * rank + r] = s * act_scale[t];
  }
}

// Adds (*lora_scale * peft_scale) * (B @ tmp[t, :]) into out[t * out_row_stride + out_col_offset :].
// Grid: (ceil(out_dim / 256), T), Block: 256.
__global__ void __launch_bounds__(256) lora_b_add_f32_kernel(
    const float* __restrict__ tmp,
    const __nv_bfloat16* __restrict__ B,
    int out_dim,
    int rank,
    const float* __restrict__ lora_scale,
    float peft_scale,
    float* __restrict__ out,
    int out_row_stride,
    int out_col_offset) {
  const float eff = (*lora_scale) * peft_scale;
  if (fabsf(eff) <= 1e-6f) return;

  const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (n >= out_dim) return;
  const int t = static_cast<int>(blockIdx.y);

  const __nv_bfloat16* Brow = B + static_cast<std::size_t>(n) * rank;
  const float* trow = tmp + static_cast<std::size_t>(t) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc = fmaf(__bfloat162float(Brow[r]), trow[r], acc);
  }
  out[static_cast<std::size_t>(t) * out_row_stride + out_col_offset + n] += eff * acc;
}

// Legacy BF16 kernels (for NVFP4 / BF16 checkpoints).
__global__ void __launch_bounds__(256) lora_a_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ A,
    int in_dim,
    int rank,
    const float* __restrict__ lora_scale,
    float* __restrict__ tmp) {
  if (fabsf(*lora_scale) <= 1e-6f) return;

  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const __nv_bfloat16* xrow = x + static_cast<std::size_t>(t) * in_dim;
  const __nv_bfloat16* Arow = A + static_cast<std::size_t>(r) * in_dim;

  float acc = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < in_dim; i += 256) {
    acc = fmaf(__bfloat162float(xrow[i]), __bfloat162float(Arow[i]), acc);
  }
  acc = warp_sum_f32(acc);
  __shared__ float sm[8];
  if (lane == 0u) sm[warp] = acc;
  __syncthreads();
  if (warp == 0u) {
    float s = (lane < 8u) ? sm[lane] : 0.0f;
    s = warp_sum_f32(s);
    if (lane == 0u) tmp[static_cast<std::size_t>(t) * rank + r] = s;
  }
}

__global__ void __launch_bounds__(256) lora_b_add_bf16_kernel(
    const float* __restrict__ tmp,
    const __nv_bfloat16* __restrict__ B,
    int out_dim,
    int rank,
    const float* __restrict__ lora_scale,
    float peft_scale,
    __nv_bfloat16* __restrict__ out) {
  const float eff = (*lora_scale) * peft_scale;
  if (fabsf(eff) <= 1e-6f) return;

  const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (n >= out_dim) return;
  const int t = static_cast<int>(blockIdx.y);

  const __nv_bfloat16* Brow = B + static_cast<std::size_t>(n) * rank;
  const float* trow = tmp + static_cast<std::size_t>(t) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc = fmaf(__bfloat162float(Brow[r]), trow[r], acc);
  }
  const std::size_t idx = static_cast<std::size_t>(t) * out_dim + n;
  out[idx] = __float2bfloat16(__bfloat162float(out[idx]) + eff * acc);
}

}  // namespace

// ------------------------------------------------------------------------------- MaskLoraRuntime

MaskLoraRuntime::MaskLoraRuntime(const TextConfig& tc, const fs::path& path, float scale,
                                 int max_tok, cudaStream_t stream)
    : max_tok_(std::max(1, max_tok)) {
  const auto t0 = std::chrono::steady_clock::now();
  MASK_CUDA_CHECK(cudaGetDevice(&device_id_));

  const fs::path weights_path = resolve_weights_file(path);
  const ParsedPeftConfig pcfg = parse_peft_config(path);
  SafetensorsFile sf(weights_path.string(), /*mmap_payload=*/true);

  const int H = tc.hidden_size;
  const int q_dim = tc.num_attention_heads * tc.head_dim;
  const int kv_dim = tc.num_key_value_heads * tc.head_dim;
  const int L = tc.num_hidden_layers;
  if (H % 256 != 0 || q_dim % 256 != 0) {
    throw std::runtime_error(
        "MaskLoraRuntime: expected hidden_size and q_dim to be multiples of 256");
  }

  struct RawSite {
    int layer = -1;
    std::string proj;
    std::string module_key;
    const SafetensorEntry* A = nullptr;
    const SafetensorEntry* B = nullptr;
  };
  std::map<std::string, RawSite> sites;

  for (const auto& [name, ent] : sf.entries()) {
    const ParsedTensorKey pk = parse_lora_tensor_key(name);
    if (pk.layer < 0 || pk.layer >= L) {
      throw std::runtime_error("MaskLoraRuntime: layer index " + std::to_string(pk.layer) +
                               " out of range [0, " + std::to_string(L) + ") for '" + name + "'");
    }
    auto& st = sites[pk.module_key];
    st.layer = pk.layer;
    st.proj = pk.proj;
    st.module_key = pk.module_key;
    if (pk.is_b) {
      st.B = &ent;
    } else {
      st.A = &ent;
    }
  }

  if (sites.empty()) {
    throw std::runtime_error("MaskLoraRuntime: no LoRA tensors found in " + weights_path.string());
  }

  auto expected_dims = [&](const std::string& proj) -> std::pair<int, int> {
    if (proj == "q_proj" || proj == "gate_proj") return {H, q_dim};
    if (proj == "k_proj" || proj == "v_proj") return {H, kv_dim};
    if (proj == "o_proj") return {q_dim, H};
    throw std::runtime_error("MaskLoraRuntime: unexpected projection '" + proj + "'");
  };

  layers_.assign(static_cast<std::size_t>(L), LayerLora{});
  std::size_t total_vram = 0;

  try {
    auto alloc_upload = [&](const std::vector<__nv_bfloat16>& host) -> __nv_bfloat16* {
      void* p = nullptr;
      const std::size_t bytes = host.size() * sizeof(__nv_bfloat16);
      MASK_CUDA_CHECK(cudaMalloc(&p, bytes));
      allocs_.push_back(p);
      total_vram += bytes;
      MASK_CUDA_CHECK(cudaMemcpyAsync(p, host.data(), bytes, cudaMemcpyHostToDevice, stream));
      return static_cast<__nv_bfloat16*>(p);
    };

    for (const auto& [mod_key, st] : sites) {
      if (!st.A || !st.B) {
        throw std::runtime_error("MaskLoraRuntime: incomplete A/B pair for '" + mod_key + "'");
      }
      const auto [exp_in, exp_out] = expected_dims(st.proj);
      const auto host_a = read_tensor_as_bf16(sf, *st.A);
      const auto host_b = read_tensor_as_bf16(sf, *st.B);

      const int rank_a = static_cast<int>(st.A->shape[0]);
      const int in_a = static_cast<int>(st.A->shape[1]);
      const int out_b = static_cast<int>(st.B->shape[0]);
      const int rank_b = static_cast<int>(st.B->shape[1]);
      if (rank_a <= 0 || rank_a != rank_b || in_a != exp_in || out_b != exp_out) {
        throw std::runtime_error(
            "MaskLoraRuntime: shape mismatch for '" + mod_key + "' (got A=[" +
            std::to_string(rank_a) + "," + std::to_string(in_a) + "] B=[" +
            std::to_string(out_b) + "," + std::to_string(rank_b) + "], expected in=" +
            std::to_string(exp_in) + " out=" + std::to_string(exp_out) + ")");
      }

      LoraPair pair;
      pair.A = alloc_upload(host_a);
      pair.B = alloc_upload(host_b);
      pair.rank = rank_a;
      pair.in_dim = exp_in;
      pair.out_dim = exp_out;
      pair.peft_scale = pcfg.scaling_for(mod_key, rank_a);

      max_rank_ = std::max(max_rank_, rank_a);
      if (info_.rank == 0) info_.rank = rank_a;
      if (info_.peft_scaling == 1.0f && pair.peft_scale != 1.0f) {
        info_.peft_scaling = pair.peft_scale;
      }

      auto& ll = layers_[static_cast<std::size_t>(st.layer)];
      if (st.proj == "q_proj") ll.q_proj = pair;
      else if (st.proj == "k_proj") ll.k_proj = pair;
      else if (st.proj == "v_proj") ll.v_proj = pair;
      else if (st.proj == "gate_proj") ll.gate_proj = pair;
      else if (st.proj == "o_proj") ll.o_proj = pair;
      info_.num_attn_adapters++;
    }

    if (pcfg.r > 0) info_.rank = pcfg.r;
    info_.alpha = pcfg.lora_alpha > 0.0f ? pcfg.lora_alpha : static_cast<float>(info_.rank);
    if (pcfg.from_json) info_.peft_scaling = pcfg.scaling_for("", info_.rank);

    void* sp = nullptr;
    MASK_CUDA_CHECK(cudaMalloc(&sp, sizeof(float)));
    allocs_.push_back(sp);
    d_scale_ = static_cast<float*>(sp);
    total_vram += sizeof(float);

    const std::size_t tmp_bytes =
        static_cast<std::size_t>(max_tok_) * static_cast<std::size_t>(max_rank_) * sizeof(float);
    void* tp = nullptr;
    MASK_CUDA_CHECK(cudaMalloc(&tp, tmp_bytes));
    allocs_.push_back(tp);
    d_tmp_ = static_cast<float*>(tp);
    total_vram += tmp_bytes;

    set_scalar_f32_kernel<<<1, 1, 0, stream>>>(d_scale_, scale);
    MASK_CUDA_CHECK(cudaGetLastError());
    MASK_CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (...) {
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    d_scale_ = nullptr;
    d_tmp_ = nullptr;
    throw;
  }

  info_.loaded = true;
  info_.active = (std::fabs(scale) > 1e-6f);
  info_.path = path.string();
  info_.name = fs::is_directory(path) ? path.filename().string() : path.stem().string();
  info_.base_model = pcfg.base_model;
  info_.mode = "runtime";
  info_.dtype = "bf16";
  info_.scale = scale;
  info_.num_moe_adapters = 0;
  info_.vram_bytes = total_vram;
  info_.live_scale_supported = true;
  info_.load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

MaskLoraRuntime::~MaskLoraRuntime() {
  if (device_id_ >= 0) cudaSetDevice(device_id_);
  for (void* p : allocs_) {
    if (p) cudaFree(p);
  }
  allocs_.clear();
}

void MaskLoraRuntime::set_scale(float scale, cudaStream_t stream) {
  info_.scale = scale;
  info_.active = info_.loaded && (std::fabs(scale) > 1e-6f);
  if (d_scale_) {
    set_scalar_f32_kernel<<<1, 1, 0, stream>>>(d_scale_, scale);
    MASK_CUDA_CHECK(cudaGetLastError());
  }
}

void MaskLoraRuntime::apply_pair_from_act(const LoraPair& pair, const kernels::ActQuantBufs& act,
                                          bool act16, int T, float* out, int out_row_stride,
                                          int out_col_offset, cudaStream_t stream) {
  if (!pair.valid() || T <= 0 || !out || !d_scale_ || !d_tmp_) return;
  if (T > max_tok_) {
    throw std::runtime_error("MaskLoraRuntime: T=" + std::to_string(T) +
                             " exceeds max_tok=" + std::to_string(max_tok_));
  }
  const dim3 grid_a(static_cast<unsigned int>(pair.rank), static_cast<unsigned int>(T));
  lora_a_from_act_kernel<<<grid_a, 256, 0, stream>>>(
      act.codes, act16 ? act.codes_hi : nullptr, act.scale, act.code_stride,
      pair.A, pair.in_dim, pair.rank, d_scale_, d_tmp_);
  const dim3 grid_b(static_cast<unsigned int>((pair.out_dim + 255) / 256),
                    static_cast<unsigned int>(T));
  lora_b_add_f32_kernel<<<grid_b, 256, 0, stream>>>(
      d_tmp_, pair.B, pair.out_dim, pair.rank, d_scale_, pair.peft_scale,
      out, out_row_stride, out_col_offset);
  MASK_CUDA_CHECK(cudaGetLastError());
}

void MaskLoraRuntime::apply_qkvg_from_act(int layer_idx, const kernels::ActQuantBufs& act,
                                          bool act16, int T, float* y_qkvg, int out_row_stride,
                                          int q_dim, int kv_dim, cudaStream_t stream) {
  if (!valid_layer(layer_idx)) return;
  const auto& ll = layers_[static_cast<std::size_t>(layer_idx)];
  if (!ll.has_qkvg()) return;
  apply_pair_from_act(ll.q_proj, act, act16, T, y_qkvg, out_row_stride, 0, stream);
  apply_pair_from_act(ll.k_proj, act, act16, T, y_qkvg, out_row_stride, q_dim, stream);
  apply_pair_from_act(ll.v_proj, act, act16, T, y_qkvg, out_row_stride, q_dim + kv_dim, stream);
  apply_pair_from_act(ll.gate_proj, act, act16, T, y_qkvg, out_row_stride,
                      q_dim + 2 * kv_dim, stream);
}

void MaskLoraRuntime::apply_o_from_act(int layer_idx, const kernels::ActQuantBufs& act, bool act16,
                                       int T, float* y_o, int out_row_stride,
                                       cudaStream_t stream) {
  if (!valid_layer(layer_idx)) return;
  const auto& ll = layers_[static_cast<std::size_t>(layer_idx)];
  if (!ll.has_o()) return;
  apply_pair_from_act(ll.o_proj, act, act16, T, y_o, out_row_stride, 0, stream);
}

void MaskLoraRuntime::apply_pair_bf16(const LoraPair& pair, const __nv_bfloat16* x, int T,
                                      __nv_bfloat16* y, cudaStream_t stream) {
  if (!pair.valid() || T <= 0 || !x || !y || !d_scale_ || !d_tmp_) return;
  if (T > max_tok_) {
    throw std::runtime_error("MaskLoraRuntime: T=" + std::to_string(T) +
                             " exceeds max_tok=" + std::to_string(max_tok_));
  }
  const dim3 grid_a(static_cast<unsigned int>(pair.rank), static_cast<unsigned int>(T));
  lora_a_bf16_kernel<<<grid_a, 256, 0, stream>>>(
      x, pair.A, pair.in_dim, pair.rank, d_scale_, d_tmp_);
  const dim3 grid_b(static_cast<unsigned int>((pair.out_dim + 255) / 256),
                    static_cast<unsigned int>(T));
  lora_b_add_bf16_kernel<<<grid_b, 256, 0, stream>>>(
      d_tmp_, pair.B, pair.out_dim, pair.rank, d_scale_, pair.peft_scale, y);
  MASK_CUDA_CHECK(cudaGetLastError());
}

}  // namespace mask
