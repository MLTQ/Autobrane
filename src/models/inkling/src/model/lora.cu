// Inkling-2 PEFT LoRA engine: runtime FP8/BF16 side-branch kernels + load-time GPU merge (dense + NVFP4/MXFP8 MoE).
#include "model/lora.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {
namespace {

namespace fs = std::filesystem;

#define LORA_CUBLAS_CHECK(call)                                                                          \
  do {                                                                                                   \
    cublasStatus_t st__ = (call);                                                                        \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                                                 \
      throw std::runtime_error("inkling lora cuBLAS error " + std::to_string(static_cast<int>(st__)) +   \
                               " at " + __FILE__ + ":" + std::to_string(__LINE__));                      \
    }                                                                                                    \
  } while (0)

struct CublasGuard {
  cublasHandle_t handle = nullptr;
  explicit CublasGuard(cudaStream_t stream) {
    LORA_CUBLAS_CHECK(cublasCreate(&handle));
    LORA_CUBLAS_CHECK(cublasSetStream(handle, stream));
  }
  ~CublasGuard() {
    if (handle) cublasDestroy(handle);
  }
  CublasGuard(const CublasGuard&) = delete;
  CublasGuard& operator=(const CublasGuard&) = delete;
};

// --------------------------------------------------------------------------------------- PEFT parsing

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

fs::path resolve_adapter_weights_path(const fs::path& path) {
  if (path.empty()) throw std::invalid_argument("inkling lora: empty path");
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    throw std::runtime_error("inkling lora: path does not exist: " + path.string());
  }
  if (fs::is_regular_file(path, ec)) return path;
  if (fs::is_directory(path, ec)) {
    if (fs::exists(path / "adapter_model.safetensors", ec)) return path / "adapter_model.safetensors";
    if (fs::exists(path / "adapter_model.safetensors.index.json", ec)) return path;
    std::vector<fs::path> cands;
    for (const auto& ent : fs::directory_iterator(path, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
        cands.push_back(ent.path());
      }
    }
    std::sort(cands.begin(), cands.end());
    if (!cands.empty()) return cands.front();
  }
  throw std::runtime_error("inkling lora: no adapter_model.safetensors found in " + path.string());
}

ParsedPeftConfig read_peft_config(const fs::path& path) {
  ParsedPeftConfig cfg;
  std::error_code ec;
  fs::path json_path;
  if (fs::is_directory(path, ec)) {
    json_path = path / "adapter_config.json";
  } else if (path.has_parent_path()) {
    json_path = path.parent_path() / "adapter_config.json";
  }
  if (json_path.empty() || !fs::exists(json_path, ec)) return cfg;
  std::ifstream ifs(json_path);
  if (!ifs) return cfg;
  const auto j = nlohmann::json::parse(ifs);
  cfg.from_json = true;
  if (j.contains("base_model_name_or_path") && j["base_model_name_or_path"].is_string()) {
    cfg.base_model = j["base_model_name_or_path"].get<std::string>();
  }
  if (j.contains("r") && j["r"].is_number_integer()) cfg.r = j["r"].get<int>();
  if (j.contains("lora_alpha") && j["lora_alpha"].is_number()) cfg.lora_alpha = j["lora_alpha"].get<float>();
  if (j.contains("use_rslora") && j["use_rslora"].is_boolean()) cfg.use_rslora = j["use_rslora"].get<bool>();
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

// Opens single-file or sharded PEFT adapter_model.safetensors(.index.json) into SafetensorsFile list.
struct AdapterFiles {
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  std::map<std::string, SafetensorsRef> tensors;

  static AdapterFiles open(const fs::path& weights_path) {
    AdapterFiles af;
    std::error_code ec;
    if (fs::is_regular_file(weights_path, ec)) {
      af.files.push_back(std::make_unique<SafetensorsFile>(weights_path));
      const SafetensorsFile* fp = af.files.back().get();
      for (const auto& t : fp->tensors()) {
        af.tensors[t.name] = SafetensorsRef{fp, &t};
      }
      return af;
    }
    const auto idx = weights_path / "adapter_model.safetensors.index.json";
    if (fs::exists(idx, ec)) {
      std::ifstream ifs(idx);
      const auto j = nlohmann::json::parse(ifs);
      std::map<std::string, const SafetensorsFile*> by_name;
      for (const auto& [tname, shard_val] : j.at("weight_map").items()) {
        const std::string sname = shard_val.get<std::string>();
        auto it = by_name.find(sname);
        if (it == by_name.end()) {
          af.files.push_back(std::make_unique<SafetensorsFile>(weights_path / sname));
          it = by_name.emplace(sname, af.files.back().get()).first;
        }
        af.tensors[tname] = SafetensorsRef{it->second, &it->second->at(tname)};
      }
      return af;
    }
    throw std::runtime_error("inkling lora: unsupported weights path " + weights_path.string());
  }
};

enum class TargetKind {
  None = 0,
  Proj,
  Wo,
  Router,
  MoeW1,
  MoeW3,
  MoeW2,
};

struct ParsedTensorKey {
  int layer = -1;
  TargetKind kind = TargetKind::None;
  int seg = -1;        // for TargetKind::Proj
  int expert_idx = -1; // >= 0 only for unstacked per-expert keys mlp.experts.<e>.w{1,2,3}
  bool is_B = false;   // false => lora_A, true => lora_B
  std::string mod_key; // normalized module key for PEFT rank_pattern/alpha_pattern lookup
};

bool strip_prefix(std::string_view& sv, std::string_view prefix) {
  if (sv.size() >= prefix.size() && sv.substr(0, prefix.size()) == prefix) {
    sv.remove_prefix(prefix.size());
    return true;
  }
  return false;
}

ParsedTensorKey parse_inkling_lora_key(std::string_view raw) {
  ParsedTensorKey out;
  std::string_view sv = raw;
  strip_prefix(sv, "base_model.model.");
  if (!strip_prefix(sv, "language_model.")) {
    if (!strip_prefix(sv, "model.llm.")) {
      strip_prefix(sv, "model.");
    }
  }
  if (!strip_prefix(sv, "layers.")) return out;

  const std::size_t dot = sv.find('.');
  if (dot == std::string_view::npos) return out;
  try {
    out.layer = std::stoi(std::string(sv.substr(0, dot)));
  } catch (...) {
    return out;
  }
  if (out.layer < 0 || out.layer >= LAYERS) return out;
  sv.remove_prefix(dot + 1);

  // Identify .lora_A... or .lora_B...
  std::size_t pos_a = sv.find(".lora_A");
  std::size_t pos_b = sv.find(".lora_B");
  if (pos_a == std::string_view::npos) pos_a = sv.find(".lora_a");
  if (pos_b == std::string_view::npos) pos_b = sv.find(".lora_b");
  std::size_t lora_pos = std::string_view::npos;
  if (pos_a != std::string_view::npos) {
    lora_pos = pos_a;
    out.is_B = false;
  } else if (pos_b != std::string_view::npos) {
    lora_pos = pos_b;
    out.is_B = true;
  } else {
    return out;
  }

  const std::string_view submod = sv.substr(0, lora_pos);
  out.mod_key = "layers." + std::to_string(out.layer) + "." + std::string(submod);

  if (submod == "attn.wq_du") { out.kind = TargetKind::Proj; out.seg = SEG_Q; }
  else if (submod == "attn.gate_attn") { out.kind = TargetKind::Proj; out.seg = SEG_GATE; }
  else if (submod == "attn.wr_du") { out.kind = TargetKind::Proj; out.seg = SEG_REL; }
  else if (submod == "attn.attn_sink_proj") { out.kind = TargetKind::Proj; out.seg = SEG_SINK; }
  else if (submod == "attn.wk_dv") { out.kind = TargetKind::Proj; out.seg = SEG_K; }
  else if (submod == "attn.wv_dv") { out.kind = TargetKind::Proj; out.seg = SEG_V; }
  else if (submod == "attn.k_sconv.weight_proj") { out.kind = TargetKind::Proj; out.seg = SEG_K_DYN; }
  else if (submod == "attn.v_sconv.weight_proj") { out.kind = TargetKind::Proj; out.seg = SEG_V_DYN; }
  else if (submod == "attn.wo_ud") { out.kind = TargetKind::Wo; }
  else if (submod == "mlp.gate") { out.kind = TargetKind::Router; }
  else if (submod == "mlp.experts.w1") { out.kind = TargetKind::MoeW1; }
  else if (submod == "mlp.experts.w3") { out.kind = TargetKind::MoeW3; }
  else if (submod == "mlp.experts.w2") { out.kind = TargetKind::MoeW2; }
  else if (submod.substr(0, 12) == "mlp.experts.") {
    // Support unstacked mlp.experts.<e>.w1 / w2 / w3
    std::string_view rem = submod.substr(12);
    const std::size_t d2 = rem.find('.');
    if (d2 != std::string_view::npos) {
      try {
        const int e = std::stoi(std::string(rem.substr(0, d2)));
        const std::string_view wn = rem.substr(d2 + 1);
        if (e >= 0 && e < EXPERTS) {
          out.expert_idx = e;
          if (wn == "w1" || wn == "gate_proj") out.kind = TargetKind::MoeW1;
          else if (wn == "w3" || wn == "up_proj") out.kind = TargetKind::MoeW3;
          else if (wn == "w2" || wn == "down_proj") out.kind = TargetKind::MoeW2;
        }
      } catch (...) {
      }
    }
  }
  return out;
}

// ------------------------------------------------------------------------------- GPU conversion & quant kernels

__device__ __forceinline__ float e4m3_to_f32(std::uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint8_t quant_e2m1(float x) {
  const std::uint8_t sgn = (x < 0.f) ? 8u : 0u;
  const float a = fabsf(x);
  std::uint8_t mag;
  if (a < 1.75f) {
    if (a < 0.75f) mag = (a < 0.25f) ? 0u : 1u;
    else mag = (a < 1.25f) ? 2u : 3u;
  } else {
    if (a < 3.5f) mag = (a < 2.5f) ? 4u : 5u;
    else mag = (a < 5.0f) ? 6u : 7u;
  }
  return static_cast<std::uint8_t>(sgn | mag);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// Per-row FP32 -> FP8 E4M3FN + FP32 scale = amax / 448 (1 warp per row; works for any cols >= 1).
__global__ void f32_to_fp8_rows_kernel(const float* __restrict__ src, int rows, int cols,
                                       std::uint8_t* __restrict__ q, float* __restrict__ scale) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) return;
  const float* sr = src + std::size_t(row) * cols;
  float amax = 0.f;
  for (int c = lane; c < cols; c += 32) amax = fmaxf(amax, fabsf(sr[c]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float s = amax / 448.f;
  if (lane == 0) scale[row] = s;
  std::uint8_t* qr = q + std::size_t(row) * cols;
  const float inv = s > 0.f ? (1.f / s) : 0.f;
  for (int c = lane; c < cols; c += 32) {
    qr[c] = s > 0.f ? static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(sr[c] * inv, __NV_SATFINITE, __NV_E4M3)) : 0u;
  }
}

// Adds FP32 delta [rows, cols] into BF16 dst [rows, cols] (contiguous).
__global__ void add_f32_to_bf16_kernel(const float* __restrict__ delta, __nv_bfloat16* __restrict__ dst,
                                       std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + delta[i]);
  }
}

// Adds FP32 delta [I, cols] into interleaved rows (2*r + row_off) of BF16 dst [2*I, cols].
__global__ void add_f32_to_bf16_interleaved_kernel(const float* __restrict__ delta, __nv_bfloat16* __restrict__ dst,
                                                   int I, int cols, int row_off) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(I) * cols;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / cols);
  const int c = static_cast<int>(idx - std::size_t(r) * cols);
  const std::size_t dst_idx = std::size_t(2 * r + row_off) * cols + c;
  dst[dst_idx] = __float2bfloat16_rn(__bfloat162float(dst[dst_idx]) + delta[idx]);
}

// BF16 [B, R, K] -> NVFP4 per-expert amax factor (1 block per expert).
__global__ void bf16_expert_amax_kernel(const __nv_bfloat16* __restrict__ w, int R, int K,
                                        float* __restrict__ nv_factor) {
  const int e = blockIdx.x;
  const int tid = threadIdx.x;
  const std::size_t per_e = std::size_t(R) * K;
  const __nv_bfloat16* ew = w + std::size_t(e) * per_e;
  float mx = 0.f;
  for (std::size_t i = tid; i < per_e; i += 256) {
    mx = fmaxf(mx, fabsf(__bfloat162float(ew[i])));
  }
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 8) {
    float v = sm[tid];
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
    if (tid == 0) nv_factor[e] = (v > 0.f) ? (v / (6.0f * 448.0f)) : 1.0f;
  }
}

// BF16 [B, R, K] -> NVFP4 codes u8 [B, R, K/2] + scales e4m3 [B, R, K/16].
__global__ void bf16_to_nvfp4_pack_kernel(const __nv_bfloat16* __restrict__ w, const float* __restrict__ factor,
                                          int B, int R, int K, std::uint8_t* __restrict__ nv_w,
                                          std::uint8_t* __restrict__ nv_scale) {
  const std::size_t total_blocks16 = std::size_t(B) * R * (K / 16);
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks16) return;
  const std::size_t blocks16_per_e = std::size_t(R) * (K / 16);
  const int e = static_cast<int>(idx / blocks16_per_e);
  const float fac = factor[e];
  const __nv_bfloat16* src = w + idx * 16;

  float v[16];
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = __bfloat162float(src[i]);
    bmax = fmaxf(bmax, fabsf(v[i]));
  }
  const float raw_sc = (fac > 0.f) ? fminf(448.0f, bmax / (6.0f * fac)) : 0.f;
  const __nv_fp8_storage_t sc_fp8 = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  nv_scale[idx] = static_cast<std::uint8_t>(sc_fp8);
  const float eff_sc = e4m3_to_f32(static_cast<std::uint8_t>(sc_fp8)) * fac;
  const float inv_sc = (eff_sc > 0.f) ? (1.0f / eff_sc) : 0.f;

  std::uint8_t* dst = nv_w + idx * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint8_t c0 = quant_e2m1(v[2 * i] * inv_sc);
    const std::uint8_t c1 = quant_e2m1(v[2 * i + 1] * inv_sc);
    dst[i] = static_cast<std::uint8_t>(c0 | (c1 << 4));
  }
}

// BF16 [B, R, K] -> MXFP8 codes e4m3 [B, R, K] + E8M0 block-32 scales u8 [B, R, K/32].
__global__ void bf16_to_mxfp8_pack_kernel(const __nv_bfloat16* __restrict__ w, int B, int R, int K,
                                          std::uint8_t* __restrict__ mx_w, std::uint8_t* __restrict__ mx_scale) {
  const std::size_t total_blocks32 = std::size_t(B) * R * (K / 32);
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks32) return;
  const __nv_bfloat16* src = w + idx * 32;
  float v[32];
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = __bfloat162float(src[i]);
    bmax = fmaxf(bmax, fabsf(v[i]));
  }
  std::uint8_t exp_u8 = 127u;
  float inv_sc = 1.0f;
  if (bmax > 0.f) {
    const float needed = bmax / 448.0f;
    int e = 127 + static_cast<int>(ceilf(log2f(needed)));
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    exp_u8 = static_cast<std::uint8_t>(e);
    inv_sc = exp2f(127.0f - static_cast<float>(e));
  }
  mx_scale[idx] = exp_u8;
  std::uint8_t* dst = mx_w + idx * 32;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    dst[i] = (bmax > 0.f)
                 ? static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v[i] * inv_sc, __NV_SATFINITE, __NV_E4M3))
                 : 0u;
  }
}

// ------------------------------------------------------------------------------- Runtime LoRA CUDA kernels

// Computes z[m, r] = dot(A[0, r, :], x[m, :]) for m in [0, M), r in [0, rank).
// 1 warp (32 lanes) per (m, r). Fast-exits if d_user_scale && *d_user_scale == 0.
__global__ void dense_lora_a_kernel(const __nv_bfloat16* __restrict__ x, LoraMatView A, int M,
                                    const float* __restrict__ d_user_scale, float* __restrict__ z) {
  if (d_user_scale && *d_user_scale == 0.f) return;
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int rank = A.rows;
  const int K = A.cols;
  if (warp_id >= M * rank) return;
  const int m = warp_id / rank;
  const int r = warp_id - m * rank;
  const __nv_bfloat16* xr = x + std::size_t(m) * K;

  float acc = 0.f;
  if (A.scale) {
    const std::uint8_t* ar = static_cast<const std::uint8_t*>(A.data) + std::size_t(r) * K;
    for (int c = lane; c < K; c += 32) {
      acc = fmaf(e4m3_to_f32(ar[c]), __bfloat162float(xr[c]), acc);
    }
    acc *= A.scale[r];
  } else {
    const __nv_bfloat16* ar = static_cast<const __nv_bfloat16*>(A.data) + std::size_t(r) * K;
    for (int c = lane; c < K; c += 32) {
      acc = fmaf(__bfloat162float(ar[c]), __bfloat162float(xr[c]), acc);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) z[std::size_t(m) * rank + r] = acc;
}

// Sub-warp (8 lanes per row) B-projection:
//   Mode 0: add to FP32 out[m * ld + col_off + n] with optional BF16 rounding (early-exit if scale == 0)
//   Mode 1: add to BF16 out[m * ld + col_off + n] (early-exit if scale == 0)
//   Mode 2: write FP32 out[m * ld + col_off + n] (writes 0.f when scale == 0!)
template <int MODE, bool ROUND_BF16>
__global__ void dense_lora_b_kernel(const float* __restrict__ z, LoraMatView B, int M, float peft_scale,
                                    const float* __restrict__ d_user_scale, void* __restrict__ out, int ld,
                                    int col_off) {
  const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int gl = threadIdx.x & 7;
  const int N = B.rows;
  const int rank = B.cols;
  if (gid >= M * N) return;
  const int m = gid / N;
  const int row = gid - m * N;

  const float us = d_user_scale ? *d_user_scale : 1.0f;
  if (us == 0.f) {
    if constexpr (MODE == 2) {
      if (gl == 0) static_cast<float*>(out)[std::size_t(m) * ld + col_off + row] = 0.f;
    }
    return;
  }

  const float* zm = z + std::size_t(m) * rank;
  float acc = 0.f;
  if (B.scale) {
    const std::uint8_t* br = static_cast<const std::uint8_t*>(B.data) + std::size_t(row) * rank;
    for (int k = gl; k < rank; k += 8) acc = fmaf(e4m3_to_f32(br[k]), zm[k], acc);
    acc *= B.scale[row];
  } else {
    const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B.data) + std::size_t(row) * rank;
    for (int k = gl; k < rank; k += 8) acc = fmaf(__bfloat162float(br[k]), zm[k], acc);
  }
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o, 8);

  if (gl == 0) {
    const float delta = acc * (us * peft_scale);
    const std::size_t idx = std::size_t(m) * ld + col_off + row;
    if constexpr (MODE == 0) {
      float* dst = static_cast<float*>(out);
      const float v = dst[idx] + delta;
      dst[idx] = ROUND_BF16 ? round_bf16(v) : v;
    } else if constexpr (MODE == 1) {
      __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out);
      dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + delta);
    } else {
      static_cast<float*>(out)[idx] = delta;
    }
  }
}

// Per-slot MoE A-projection for decode:
//   if X_PER_SLOT == false: x is [M, K] (token m = slot / TOP_K); else x is [M * TOP_K, K] (indexed by slot).
//   Computes z[slot, r] = dot(A[idx[slot]_or_0, r, :], x[src_row, :]).
template <bool X_PER_SLOT>
__global__ void moe_slot_lora_a_decode_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                                              LoraMatView A, int nslots, const float* __restrict__ d_user_scale,
                                              float* __restrict__ z) {
  if (d_user_scale && *d_user_scale == 0.f) return;
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int rank = A.rows;
  const int K = A.cols;
  if (warp_id >= nslots * rank) return;
  const int slot = warp_id / rank;
  const int r = warp_id - slot * rank;
  const int e = (A.experts == 1) ? 0 : idx[slot];
  const int x_row = X_PER_SLOT ? slot : (slot / TOP_K);
  const __nv_bfloat16* xr = x + std::size_t(x_row) * K;
  const std::size_t row_idx = std::size_t(e) * rank + r;

  float acc = 0.f;
  if (A.scale) {
    const std::uint8_t* ar = static_cast<const std::uint8_t*>(A.data) + row_idx * K;
    for (int c = lane; c < K; c += 32) acc = fmaf(e4m3_to_f32(ar[c]), __bfloat162float(xr[c]), acc);
    acc *= A.scale[row_idx];
  } else {
    const __nv_bfloat16* ar = static_cast<const __nv_bfloat16*>(A.data) + row_idx * K;
    for (int c = lane; c < K; c += 32) acc = fmaf(__bfloat162float(ar[c]), __bfloat162float(xr[c]), acc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) z[std::size_t(slot) * rank + r] = acc;
}

// Decode MoE up B-projection: writes interleaved (gate=w1, up=w3) into float[M * 8, 2 * INTER].
// Writes 0.f when *d_user_scale == 0.f! 8 lanes per (slot, i).
__global__ void moe_up_b_decode_kernel(const int* __restrict__ idx, int nslots,
                                       const float* __restrict__ z1, LoraMatView B1, int r1, bool z1_shared,
                                       float peft1, const float* __restrict__ z3, LoraMatView B3, int r3,
                                       bool z3_shared, float peft3, const float* __restrict__ d_user_scale,
                                       float* __restrict__ out) {
  const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int gl = threadIdx.x & 7;
  if (gid >= nslots * INTER) return;
  const int slot = gid / INTER;
  const int i = gid - slot * INTER;
  const std::size_t out_off = std::size_t(slot) * (2 * INTER) + 2 * i;

  const float us = d_user_scale ? *d_user_scale : 1.0f;
  if (us == 0.f) {
    if (gl == 0) {
      out[out_off] = 0.f;
      out[out_off + 1] = 0.f;
    }
    return;
  }

  const int m = slot / TOP_K;
  const int e = idx[slot];
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);

  float dg = 0.f;
  if (B1.data && r1 > 0) {
    const int e1 = (B1.experts == 1) ? 0 : e;
    const float* zr = z1 + std::size_t(z1_shared ? m : slot) * r1;
    const std::size_t row_idx = std::size_t(e1) * INTER + i;
    if (B1.scale) {
      const std::uint8_t* br = static_cast<const std::uint8_t*>(B1.data) + row_idx * r1;
      for (int k = gl; k < r1; k += 8) dg = fmaf(e4m3_to_f32(br[k]), zr[k], dg);
      dg *= B1.scale[row_idx];
    } else {
      const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B1.data) + row_idx * r1;
      for (int k = gl; k < r1; k += 8) dg = fmaf(__bfloat162float(br[k]), zr[k], dg);
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) dg += __shfl_xor_sync(mask, dg, o, 8);
    dg *= (us * peft1);
  }

  float du = 0.f;
  if (B3.data && r3 > 0) {
    const int e3 = (B3.experts == 1) ? 0 : e;
    const float* zr = z3 + std::size_t(z3_shared ? m : slot) * r3;
    const std::size_t row_idx = std::size_t(e3) * INTER + i;
    if (B3.scale) {
      const std::uint8_t* br = static_cast<const std::uint8_t*>(B3.data) + row_idx * r3;
      for (int k = gl; k < r3; k += 8) du = fmaf(e4m3_to_f32(br[k]), zr[k], du);
      du *= B3.scale[row_idx];
    } else {
      const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B3.data) + row_idx * r3;
      for (int k = gl; k < r3; k += 8) du = fmaf(__bfloat162float(br[k]), zr[k], du);
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) du += __shfl_xor_sync(mask, du, o, 8);
    du *= (us * peft3);
  }

  if (gl == 0) {
    out[out_off] = dg;
    out[out_off + 1] = du;
  }
}

// Weighted reduction of z2[m, 0..7, r] -> z_bar[m, r] (used when w2.B is shared across experts).
__global__ void moe_down_reduce_z_kernel(const float* __restrict__ z2, const float* __restrict__ wts, int M, int rank,
                                         const float* __restrict__ d_user_scale, float* __restrict__ z_bar) {
  if (d_user_scale && *d_user_scale == 0.f) return;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * rank) return;
  const int m = idx / rank;
  const int r = idx - m * rank;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    s = fmaf(wts[std::size_t(m) * TOP_K + k], z2[std::size_t(m * TOP_K + k) * rank + r], s);
  }
  z_bar[idx] = s;
}

// General per-expert w2.B kernel (when w2.B.experts == 128).
// MODE 0: write FP32 out[m, h] (writes 0.f when scale == 0); MODE 1: add to BF16 out[m, h].
template <int MODE>
__global__ void moe_down_b_per_expert_kernel(const float* __restrict__ z2, const int* __restrict__ idx,
                                             const float* __restrict__ wts, LoraMatView B2, int M, float peft2,
                                             const float* __restrict__ d_user_scale, void* __restrict__ out) {
  const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int gl = threadIdx.x & 7;
  const int rank = B2.cols;
  if (gid >= M * HIDDEN) return;
  const int m = gid / HIDDEN;
  const int h = gid - m * HIDDEN;
  const float us = d_user_scale ? *d_user_scale : 1.0f;
  if (us == 0.f) {
    if constexpr (MODE == 0) {
      if (gl == 0) static_cast<float*>(out)[std::size_t(m) * HIDDEN + h] = 0.f;
    }
    return;
  }

  float total = 0.f;
  for (int k = 0; k < TOP_K; ++k) {
    const int slot = m * TOP_K + k;
    const int e = (B2.experts == 1) ? 0 : idx[slot];
    const float wk = wts[slot];
    const float* zr = z2 + std::size_t(slot) * rank;
    const std::size_t row_idx = std::size_t(e) * HIDDEN + h;
    float acc = 0.f;
    if (B2.scale) {
      const std::uint8_t* br = static_cast<const std::uint8_t*>(B2.data) + row_idx * rank;
      for (int r = gl; r < rank; r += 8) acc = fmaf(e4m3_to_f32(br[r]), zr[r], acc);
      acc *= B2.scale[row_idx];
    } else {
      const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B2.data) + row_idx * rank;
      for (int r = gl; r < rank; r += 8) acc = fmaf(__bfloat162float(br[r]), zr[r], acc);
    }
    total = fmaf(wk, acc, total);
  }
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) total += __shfl_xor_sync(mask, total, o, 8);

  if (gl == 0) {
    const float delta = total * (us * peft2);
    const std::size_t off = std::size_t(m) * HIDDEN + h;
    if constexpr (MODE == 0) {
      static_cast<float*>(out)[off] = delta;
    } else {
      __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out);
      dst[off] = __float2bfloat16_rn(__bfloat162float(dst[off]) + delta);
    }
  }
}

// Prefill tiled MoE A-projection:
//   X_IS_PAIR == false (w1/w3 with Ea==128): reads x[pair_token[p], :], writes z[p, r]
//   X_IS_PAIR == true  (w2):                 reads act[p, :],           writes z[pair_dst[p], r]
template <bool X_IS_PAIR>
__global__ void moe_a_prefill_tiled_kernel(const __nv_bfloat16* __restrict__ x, kernels::prefill::MoeWork work,
                                           LoraMatView A, float* __restrict__ z) {
  const int tile_idx = blockIdx.x;
  if (tile_idx >= *work.tiles_n) return;
  const int4 tile = work.tiles[tile_idx];
  const int e = (A.experts == 1) ? 0 : tile.x;
  const int pb = tile.y;
  const int n = tile.z;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.y * (blockDim.x >> 5) + warp;
  const int rank = A.rows;
  const int K = A.cols;
  if (r >= rank) return;

  const std::size_t row_idx = std::size_t(e) * rank + r;
  const float a_sc = A.scale ? A.scale[row_idx] : 1.0f;
  const std::uint8_t* a_fp8 = A.scale ? (static_cast<const std::uint8_t*>(A.data) + row_idx * K) : nullptr;
  const __nv_bfloat16* a_bf = A.scale ? nullptr : (static_cast<const __nv_bfloat16*>(A.data) + row_idx * K);

  for (int row = 0; row < n; ++row) {
    const int p = pb + row;
    const int x_row = X_IS_PAIR ? p : work.pair_token[p];
    const int z_row = X_IS_PAIR ? work.pair_dst[p] : p;
    const __nv_bfloat16* xr = x + std::size_t(x_row) * K;
    float acc = 0.f;
    if (a_fp8) {
      for (int c = lane; c < K; c += 32) acc = fmaf(e4m3_to_f32(a_fp8[c]), __bfloat162float(xr[c]), acc);
      acc *= a_sc;
    } else {
      for (int c = lane; c < K; c += 32) acc = fmaf(__bfloat162float(a_bf[c]), __bfloat162float(xr[c]), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) z[std::size_t(z_row) * rank + r] = acc;
  }
}

// Prefill tiled MoE up B-projection: caches B1/B3 row weights in registers across the tile's `n` pairs!
// Writes __half2 (gate=w1, up=w3) at out[(pb + row) * 2 * INTER + 2 * i].
__global__ void moe_up_b_prefill_tiled_kernel(kernels::prefill::MoeWork work, const float* __restrict__ z1,
                                              LoraMatView B1, int r1, bool z1_shared, float s1,
                                              const float* __restrict__ z3, LoraMatView B3, int r3, bool z3_shared,
                                              float s3, __half* __restrict__ out) {
  const int tile_idx = blockIdx.x;
  if (tile_idx >= *work.tiles_n) return;
  const int4 tile = work.tiles[tile_idx];
  const int e = tile.x;
  const int pb = tile.y;
  const int n = tile.z;

  const int local_i = threadIdx.x >> 3;  // 0..31 (32 outputs per 256-thread block)
  const int gl = threadIdx.x & 7;
  const int i = blockIdx.y * 32 + local_i;
  if (i >= INTER) return;
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);

  constexpr int kRegCap = 16;  // caches up to rank 128 (16 floats/lane * 8 lanes) in registers!
  float w1_reg[kRegCap];
  float w3_reg[kRegCap];
  const bool cache1 = (B1.data != nullptr) && (r1 > 0) && (r1 <= 8 * kRegCap);
  const bool cache3 = (B3.data != nullptr) && (r3 > 0) && (r3 <= 8 * kRegCap);
  const int e1 = (B1.experts == 1) ? 0 : e;
  const int e3 = (B3.experts == 1) ? 0 : e;
  const std::size_t row1 = std::size_t(e1) * INTER + i;
  const std::size_t row3 = std::size_t(e3) * INTER + i;
  const float b1_sc = (B1.data && B1.scale) ? B1.scale[row1] * s1 : s1;
  const float b3_sc = (B3.data && B3.scale) ? B3.scale[row3] * s3 : s3;

  if (cache1) {
    if (B1.scale) {
      const std::uint8_t* br = static_cast<const std::uint8_t*>(B1.data) + row1 * r1;
      for (int q = 0; q * 8 + gl < r1; ++q) w1_reg[q] = e4m3_to_f32(br[q * 8 + gl]);
    } else {
      const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B1.data) + row1 * r1;
      for (int q = 0; q * 8 + gl < r1; ++q) w1_reg[q] = __bfloat162float(br[q * 8 + gl]);
    }
  }
  if (cache3) {
    if (B3.scale) {
      const std::uint8_t* br = static_cast<const std::uint8_t*>(B3.data) + row3 * r3;
      for (int q = 0; q * 8 + gl < r3; ++q) w3_reg[q] = e4m3_to_f32(br[q * 8 + gl]);
    } else {
      const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B3.data) + row3 * r3;
      for (int q = 0; q * 8 + gl < r3; ++q) w3_reg[q] = __bfloat162float(br[q * 8 + gl]);
    }
  }

  for (int row = 0; row < n; ++row) {
    const int p = pb + row;
    const int t = work.pair_token[p];

    float dg = 0.f;
    if (B1.data && r1 > 0) {
      const float* zr = z1 + std::size_t(z1_shared ? t : p) * r1;
      if (cache1) {
        for (int q = 0; q * 8 + gl < r1; ++q) dg = fmaf(w1_reg[q], zr[q * 8 + gl], dg);
      } else if (B1.scale) {
        const std::uint8_t* br = static_cast<const std::uint8_t*>(B1.data) + row1 * r1;
        for (int k = gl; k < r1; k += 8) dg = fmaf(e4m3_to_f32(br[k]), zr[k], dg);
      } else {
        const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B1.data) + row1 * r1;
        for (int k = gl; k < r1; k += 8) dg = fmaf(__bfloat162float(br[k]), zr[k], dg);
      }
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) dg += __shfl_xor_sync(mask, dg, o, 8);
      dg *= b1_sc;
    }

    float du = 0.f;
    if (B3.data && r3 > 0) {
      const float* zr = z3 + std::size_t(z3_shared ? t : p) * r3;
      if (cache3) {
        for (int q = 0; q * 8 + gl < r3; ++q) du = fmaf(w3_reg[q], zr[q * 8 + gl], du);
      } else if (B3.scale) {
        const std::uint8_t* br = static_cast<const std::uint8_t*>(B3.data) + row3 * r3;
        for (int k = gl; k < r3; k += 8) du = fmaf(e4m3_to_f32(br[k]), zr[k], du);
      } else {
        const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B3.data) + row3 * r3;
        for (int k = gl; k < r3; k += 8) du = fmaf(__bfloat162float(br[k]), zr[k], du);
      }
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) du += __shfl_xor_sync(mask, du, o, 8);
      du *= b3_sc;
    }

    if (gl == 0) {
      *reinterpret_cast<__half2*>(out + std::size_t(p) * (2 * INTER) + 2 * i) = __floats2half2_rn(dg, du);
    }
  }
}

// ------------------------------------------------------------------------------- Staging & upload helpers

struct UploadScratch {
  std::vector<std::byte> host_raw;
  DeviceBuffer dev_raw;
  DeviceBuffer dev_f32;

  float* load_to_f32(const SafetensorsRef& ref, cudaStream_t stream) {
    const std::size_t n = static_cast<std::size_t>(ref->numel());
    host_raw.resize(ref->bytes);
    ref.file->read(*ref.tensor, host_raw.data());
    if (dev_f32.bytes < n * sizeof(float)) dev_f32 = DeviceBuffer(n * sizeof(float));

    if (ref->dtype == "F32") {
      CUDA_CHECK(cudaMemcpyAsync(dev_f32.p, host_raw.data(), ref->bytes, cudaMemcpyHostToDevice, stream));
      return static_cast<float*>(dev_f32.p);
    }
    if (dev_raw.bytes < ref->bytes) dev_raw = DeviceBuffer(ref->bytes);
    CUDA_CHECK(cudaMemcpyAsync(dev_raw.p, host_raw.data(), ref->bytes, cudaMemcpyHostToDevice, stream));
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    if (ref->dtype == "BF16") {
      bf16_to_f32_kernel<<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(dev_raw.p),
                                                   static_cast<float*>(dev_f32.p), n);
    } else if (ref->dtype == "F16") {
      f16_to_f32_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(dev_raw.p),
                                                  static_cast<float*>(dev_f32.p), n);
    } else {
      throw std::runtime_error("inkling lora: unsupported tensor dtype " + ref->dtype + " for " + ref->name);
    }
    CUDA_CHECK(cudaGetLastError());
    return static_cast<float*>(dev_f32.p);
  }
};

struct RawPairRefs {
  SafetensorsRef A;
  SafetensorsRef B;
  // Optional unstacked per-expert refs (when adapter stores mlp.experts.<e>.w{1,2,3})
  std::vector<SafetensorsRef> per_expert_A;
  std::vector<SafetensorsRef> per_expert_B;
  std::string mod_key;

  bool has_stacked() const { return static_cast<bool>(A) && static_cast<bool>(B); }
  bool has_unstacked() const { return !per_expert_A.empty() && !per_expert_B.empty(); }
  bool valid() const { return has_stacked() || has_unstacked(); }
};

struct ParsedAdapterMap {
  ParsedPeftConfig cfg;
  std::array<std::array<RawPairRefs, NUM_SEGS>, LAYERS> proj;
  std::array<RawPairRefs, LAYERS> wo;
  std::array<RawPairRefs, LAYERS> router;
  std::array<RawPairRefs, LAYERS> w1;
  std::array<RawPairRefs, LAYERS> w3;
  std::array<RawPairRefs, LAYERS> w2;
};

ParsedAdapterMap collect_adapter_refs(const AdapterFiles& af, const ParsedPeftConfig& cfg) {
  ParsedAdapterMap map;
  map.cfg = cfg;
  for (const auto& [name, ref] : af.tensors) {
    const ParsedTensorKey pk = parse_inkling_lora_key(name);
    if (pk.kind == TargetKind::None || pk.layer < 0 || pk.layer >= LAYERS) continue;

    auto assign = [&](RawPairRefs& dst) {
      if (dst.mod_key.empty()) dst.mod_key = pk.mod_key;
      if (pk.expert_idx >= 0) {
        auto& vec = pk.is_B ? dst.per_expert_B : dst.per_expert_A;
        if (vec.empty()) vec.resize(EXPERTS);
        vec[pk.expert_idx] = ref;
      } else {
        if (pk.is_B) dst.B = ref;
        else dst.A = ref;
      }
    };

    switch (pk.kind) {
      case TargetKind::Proj:
        if (pk.seg >= 0 && pk.seg < NUM_SEGS) assign(map.proj[pk.layer][pk.seg]);
        break;
      case TargetKind::Wo: assign(map.wo[pk.layer]); break;
      case TargetKind::Router: assign(map.router[pk.layer]); break;
      case TargetKind::MoeW1: assign(map.w1[pk.layer]); break;
      case TargetKind::MoeW3: assign(map.w3[pk.layer]); break;
      case TargetKind::MoeW2: assign(map.w2[pk.layer]); break;
      default: break;
    }
  }
  return map;
}

// Extracts (experts, rows, cols) from a 2D [R, C] or 3D [E, R, C] safetensors shape.
void parse_shape_erc(const SafetensorsRef& ref, int& E, int& R, int& C) {
  if (ref->shape.size() == 2) {
    E = 1;
    R = static_cast<int>(ref->shape[0]);
    C = static_cast<int>(ref->shape[1]);
  } else if (ref->shape.size() == 3) {
    E = static_cast<int>(ref->shape[0]);
    R = static_cast<int>(ref->shape[1]);
    C = static_cast<int>(ref->shape[2]);
  } else {
    throw std::runtime_error("inkling lora: unexpected tensor rank " + std::to_string(ref->shape.size()) +
                             " for " + ref->name);
  }
}

LoraMatView store_lora_matrix(float* d_f32, int E, int R, int C, bool use_fp8,
                              std::vector<DeviceBuffer>& storage, std::size_t& vram_bytes, cudaStream_t stream) {
  LoraMatView v;
  v.experts = E;
  v.rows = R;
  v.cols = C;
  const int total_rows = E * R;
  const std::size_t n = std::size_t(total_rows) * C;
  if (use_fp8) {
    storage.emplace_back(n);
    void* q = storage.back().p;
    vram_bytes += storage.back().bytes;
    storage.emplace_back(std::size_t(total_rows) * sizeof(float));
    float* sc = static_cast<float*>(storage.back().p);
    vram_bytes += storage.back().bytes;
    f32_to_fp8_rows_kernel<<<(total_rows + 7) / 8, 256, 0, stream>>>(
        d_f32, total_rows, C, static_cast<std::uint8_t*>(q), sc);
    CUDA_CHECK(cudaGetLastError());
    v.data = q;
    v.scale = sc;
  } else {
    storage.emplace_back(n * sizeof(__nv_bfloat16));
    void* bf = storage.back().p;
    vram_bytes += storage.back().bytes;
    f32_to_bf16_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
        d_f32, static_cast<__nv_bfloat16*>(bf), n);
    CUDA_CHECK(cudaGetLastError());
    v.data = bf;
    v.scale = nullptr;
  }
  return v;
}

// Loads a single stacked or unstacked matrix to contiguous FP32 [E, R, C] on GPU.
float* load_raw_matrix_f32(const SafetensorsRef& stacked, const std::vector<SafetensorsRef>& unstacked,
                           int& E, int& R, int& C, UploadScratch& sc, DeviceBuffer& gather_buf,
                           cudaStream_t stream) {
  if (stacked) {
    parse_shape_erc(stacked, E, R, C);
    return sc.load_to_f32(stacked, stream);
  }
  // Unstacked per-expert [R, C] -> gather into [EXPERTS, R, C] FP32
  int e0 = 0;
  for (int i = 0; i < EXPERTS; ++i) {
    if (unstacked[i]) {
      parse_shape_erc(unstacked[i], e0, R, C);
      break;
    }
  }
  E = EXPERTS;
  const std::size_t per_e = std::size_t(R) * C;
  const std::size_t total = std::size_t(EXPERTS) * per_e;
  if (gather_buf.bytes < total * sizeof(float)) gather_buf = DeviceBuffer(total * sizeof(float));
  CUDA_CHECK(cudaMemsetAsync(gather_buf.p, 0, total * sizeof(float), stream));
  for (int e = 0; e < EXPERTS; ++e) {
    if (!unstacked[e]) continue;
    float* ef = sc.load_to_f32(unstacked[e], stream);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(gather_buf.p) + std::size_t(e) * per_e, ef,
                               per_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  return static_cast<float*>(gather_buf.p);
}

bool should_use_fp8(LoraStorage storage, int experts) {
  if (storage == LoraStorage::FP8) return true;
  if (storage == LoraStorage::BF16) return false;
  // Auto: BF16 for dense & shared (experts == 1), per-row FP8 E4M3 for per-expert MoE (experts > 1)
  return experts > 1;
}

}  // namespace

// ------------------------------------------------------------------------------- LoraRuntime implementation

LoraRuntime::LoraRuntime(const LoraControl& ctrl, cudaStream_t stream) {
  const auto t0 = std::chrono::steady_clock::now();
  const fs::path wpath = resolve_adapter_weights_path(ctrl.path);
  const ParsedPeftConfig pcfg = read_peft_config(ctrl.path);
  const AdapterFiles af = AdapterFiles::open(wpath);
  const ParsedAdapterMap amap = collect_adapter_refs(af, pcfg);

  info_.path = ctrl.path.string();
  info_.name = fs::is_directory(ctrl.path) ? ctrl.path.filename().string() : ctrl.path.stem().string();
  info_.base_model = pcfg.base_model;
  info_.mode = LoraMode::Runtime;
  info_.storage = ctrl.storage;
  info_.scale = ctrl.scale;
  info_.live_scale_supported = true;

  UploadScratch sc;
  DeviceBuffer gather_a, gather_b;
  std::size_t vram_bytes = 0;
  int detected_rank = pcfg.r;
  float detected_peft_scale = 0.0f;

  auto load_pair = [&](const RawPairRefs& raw, int exp_in, int exp_out, bool allow_multi_expert,
                       LoraPair& dst, int& counter) {
    if (!raw.valid()) return;
    int Ea = 0, Ra = 0, Ca = 0;
    int Eb = 0, Rb = 0, Cb = 0;
    float* a_f32 = load_raw_matrix_f32(raw.A, raw.per_expert_A, Ea, Ra, Ca, sc, gather_a, stream);
    // Copy A into storage before loading B (since sc.dev_f32 is shared!)
    if (Ca != exp_in || (!allow_multi_expert && Ea != 1) || (allow_multi_expert && Ea != 1 && Ea != EXPERTS)) {
      throw std::runtime_error("inkling lora: shape mismatch for " + raw.mod_key + ".lora_A (got [" +
                               std::to_string(Ea) + "," + std::to_string(Ra) + "," + std::to_string(Ca) +
                               "], expected in=" + std::to_string(exp_in) + ")");
    }
    dst.A = store_lora_matrix(a_f32, Ea, Ra, Ca, should_use_fp8(ctrl.storage, Ea), weight_storage_, vram_bytes, stream);

    float* b_f32 = load_raw_matrix_f32(raw.B, raw.per_expert_B, Eb, Rb, Cb, sc, gather_b, stream);
    if (Rb != exp_out || Cb != Ra || (!allow_multi_expert && Eb != 1) ||
        (allow_multi_expert && Eb != 1 && Eb != EXPERTS)) {
      throw std::runtime_error("inkling lora: shape mismatch for " + raw.mod_key + ".lora_B (got [" +
                               std::to_string(Eb) + "," + std::to_string(Rb) + "," + std::to_string(Cb) +
                               "], expected out=" + std::to_string(exp_out) + ", r=" + std::to_string(Ra) + ")");
    }
    dst.B = store_lora_matrix(b_f32, Eb, Rb, Cb, should_use_fp8(ctrl.storage, Eb), weight_storage_, vram_bytes, stream);
    dst.rank = Ra;
    dst.peft_scale = pcfg.scaling_for(raw.mod_key, Ra);
    max_rank_ = std::max(max_rank_, Ra);
    if (detected_rank <= 0) detected_rank = Ra;
    if (detected_peft_scale == 0.0f) detected_peft_scale = dst.peft_scale;
    ++counter;
  };

  for (int l = 0; l < LAYERS; ++l) {
    LayerLora& ll = layers_[l];
    const int nseg = num_segs(is_full_layer(l));
    for (int s = 0; s < nseg; ++s) {
      load_pair(amap.proj[l][s], HIDDEN, SEG_ROWS[s], false, ll.proj[s], info_.num_attn_adapters);
      if (ll.proj[s].valid()) ll.has_any_proj = true;
    }
    load_pair(amap.wo[l], HEADS * HEAD_DIM, HIDDEN, false, ll.wo, info_.num_attn_adapters);
    load_pair(amap.router[l], HIDDEN, EXPERTS, false, ll.router, info_.num_moe_adapters);
    load_pair(amap.w1[l], HIDDEN, INTER, true, ll.w1, info_.num_moe_adapters);
    load_pair(amap.w3[l], HIDDEN, INTER, true, ll.w3, info_.num_moe_adapters);
    load_pair(amap.w2[l], INTER, HIDDEN, true, ll.w2, info_.num_moe_adapters);
  }

  if (info_.num_attn_adapters == 0 && info_.num_moe_adapters == 0) {
    throw std::runtime_error("inkling lora: no Inkling-2 LoRA target tensors matched in " + wpath.string());
  }

  info_.rank = detected_rank;
  info_.alpha = pcfg.lora_alpha > 0.0f ? pcfg.lora_alpha : static_cast<float>(detected_rank);
  info_.peft_scaling = detected_peft_scale > 0.0f ? detected_peft_scale : 1.0f;

  // Allocate fixed decode scratch (CUDA-graph safe, < 1 MB total)
  d_user_scale_ = DeviceBuffer(sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(d_user_scale_.p, &info_.scale, sizeof(float), cudaMemcpyHostToDevice, stream));
  dec_z1_ = DeviceBuffer(std::size_t(8) * TOP_K * max_rank_ * sizeof(float));
  dec_z2_ = DeviceBuffer(std::size_t(8) * TOP_K * max_rank_ * sizeof(float));
  dec_zbar_ = DeviceBuffer(std::size_t(8) * max_rank_ * sizeof(float));
  dec_wo_delta_ = DeviceBuffer(std::size_t(8) * HIDDEN * sizeof(float));
  dec_rt_delta_ = DeviceBuffer(std::size_t(8) * EXPERTS * sizeof(float));
  dec_up_delta_ = DeviceBuffer(std::size_t(8) * TOP_K * 2 * INTER * sizeof(float));
  dec_dn_delta_ = DeviceBuffer(std::size_t(8) * HIDDEN * sizeof(float));

  vram_bytes += d_user_scale_.bytes + dec_z1_.bytes + dec_z2_.bytes + dec_zbar_.bytes +
                dec_wo_delta_.bytes + dec_rt_delta_.bytes + dec_up_delta_.bytes + dec_dn_delta_.bytes;
  CUDA_CHECK(cudaStreamSynchronize(stream));

  info_.vram_bytes = vram_bytes;
  info_.loaded = true;
  info_.active = std::abs(info_.scale) > 1e-6f;
  info_.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::fprintf(stderr,
               "[inkling] loaded runtime LoRA '%s' (r=%d, alpha=%.1f, peft=%.3f, scale=%.2f, "
               "attn=%d, moe=%d, vram=%.1f MiB, %.0f ms)\n",
               info_.name.c_str(), info_.rank, info_.alpha, info_.peft_scaling, info_.scale,
               info_.num_attn_adapters, info_.num_moe_adapters, double(info_.vram_bytes) / (1024.0 * 1024.0),
               info_.load_ms);
}

LoraRuntime::~LoraRuntime() = default;

void LoraRuntime::set_scale(float scale, cudaStream_t stream) {
  info_.scale = scale;
  info_.active = info_.loaded && std::abs(scale) > 1e-6f;
  CUDA_CHECK(cudaMemcpyAsync(d_user_scale_.p, &info_.scale, sizeof(float), cudaMemcpyHostToDevice, stream));
}

void LoraRuntime::ensure_prefill_scratch(int T, cudaStream_t stream) {
  if (T <= pref_cap_T_) return;
  if (pref_cap_T_ > 0) CUDA_CHECK(cudaStreamSynchronize(stream));
  pref_cap_T_ = T;
  pref_z1_ = DeviceBuffer(std::size_t(T) * TOP_K * max_rank_ * sizeof(float));
  pref_z2_ = DeviceBuffer(std::size_t(T) * TOP_K * max_rank_ * sizeof(float));
  pref_zbar_ = DeviceBuffer(std::size_t(T) * max_rank_ * sizeof(float));
  pref_up_delta_ = DeviceBuffer(std::size_t(T) * TOP_K * 2 * INTER * sizeof(__half));
}

// ---- Decode hooks (100% CUDA-graph capturable)

void LoraRuntime::apply_proj_decode(int l, const __nv_bfloat16* xin, int M, bool full, bool msgs, float* proj_out,
                                    int R, cudaStream_t stream) const {
  const LayerLora& ll = layers_[l];
  if (!ll.has_any_proj) return;
  const bool single = !full && !msgs;
  const int nseg = num_segs(full);
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z = static_cast<float*>(dec_z1_.p);
  const std::size_t slab = std::size_t(M) * HIDDEN;
  for (int s = 0; s < nseg; ++s) {
    const LoraPair& lp = ll.proj[s];
    if (!lp.valid()) continue;
    const __nv_bfloat16* x_in = xin + std::size_t(single ? 0 : SEG_INPUT[s]) * slab;
    dense_lora_a_kernel<<<(M * lp.rank + 7) / 8, 256, 0, stream>>>(x_in, lp.A, M, d_us, z);
    dense_lora_b_kernel<0, true><<<(M * SEG_ROWS[s] + 31) / 32, 256, 0, stream>>>(
        z, lp.B, M, lp.peft_scale, d_us, proj_out, R, SEG_BEGIN[s]);
  }
}

const float* LoraRuntime::compute_wo_decode(int l, const __nv_bfloat16* attn_out, int M, cudaStream_t stream) const {
  const LoraPair& lp = layers_[l].wo;
  if (!lp.valid()) return nullptr;
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z = static_cast<float*>(dec_z1_.p);
  float* out = static_cast<float*>(dec_wo_delta_.p);
  dense_lora_a_kernel<<<(M * lp.rank + 7) / 8, 256, 0, stream>>>(attn_out, lp.A, M, d_us, z);
  dense_lora_b_kernel<2, false><<<(M * HIDDEN + 31) / 32, 256, 0, stream>>>(
      z, lp.B, M, lp.peft_scale, d_us, out, HIDDEN, 0);
  return out;
}

const float* LoraRuntime::compute_router_decode(int l, const __nv_bfloat16* xm, int M, cudaStream_t stream) const {
  const LoraPair& lp = layers_[l].router;
  if (!lp.valid()) return nullptr;
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z = static_cast<float*>(dec_z1_.p);
  float* out = static_cast<float*>(dec_rt_delta_.p);
  dense_lora_a_kernel<<<(M * lp.rank + 7) / 8, 256, 0, stream>>>(xm, lp.A, M, d_us, z);
  dense_lora_b_kernel<2, false><<<(M * EXPERTS + 31) / 32, 256, 0, stream>>>(
      z, lp.B, M, lp.peft_scale, d_us, out, EXPERTS, 0);
  return out;
}

const float* LoraRuntime::compute_moe_up_decode(int l, const __nv_bfloat16* xm, const int* idx, int M,
                                                cudaStream_t stream) const {
  const LayerLora& ll = layers_[l];
  if (!ll.has_moe_up()) return nullptr;
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  const int nslots = M * TOP_K;
  float* z1 = static_cast<float*>(dec_z1_.p);
  float* z3 = static_cast<float*>(dec_z2_.p);
  float* out = static_cast<float*>(dec_up_delta_.p);

  const bool z1_shared = ll.w1.valid() && (ll.w1.A.experts == 1);
  if (ll.w1.valid()) {
    if (z1_shared) {
      dense_lora_a_kernel<<<(M * ll.w1.rank + 7) / 8, 256, 0, stream>>>(xm, ll.w1.A, M, d_us, z1);
    } else {
      moe_slot_lora_a_decode_kernel<false><<<(nslots * ll.w1.rank + 7) / 8, 256, 0, stream>>>(
          xm, idx, ll.w1.A, nslots, d_us, z1);
    }
  }
  const bool z3_shared = ll.w3.valid() && (ll.w3.A.experts == 1);
  if (ll.w3.valid()) {
    if (z3_shared) {
      dense_lora_a_kernel<<<(M * ll.w3.rank + 7) / 8, 256, 0, stream>>>(xm, ll.w3.A, M, d_us, z3);
    } else {
      moe_slot_lora_a_decode_kernel<false><<<(nslots * ll.w3.rank + 7) / 8, 256, 0, stream>>>(
          xm, idx, ll.w3.A, nslots, d_us, z3);
    }
  }
  moe_up_b_decode_kernel<<<(nslots * INTER + 31) / 32, 256, 0, stream>>>(
      idx, nslots, z1, ll.w1.B, ll.w1.rank, z1_shared, ll.w1.peft_scale,
      z3, ll.w3.B, ll.w3.rank, z3_shared, ll.w3.peft_scale, d_us, out);
  return out;
}

const float* LoraRuntime::compute_moe_down_decode(int l, const __nv_bfloat16* act, const int* idx, const float* wts,
                                                  int M, cudaStream_t stream) const {
  const LoraPair& lp = layers_[l].w2;
  if (!lp.valid()) return nullptr;
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  const int nslots = M * TOP_K;
  float* z2 = static_cast<float*>(dec_z1_.p);
  float* out = static_cast<float*>(dec_dn_delta_.p);

  moe_slot_lora_a_decode_kernel<true><<<(nslots * lp.rank + 7) / 8, 256, 0, stream>>>(
      act, idx, lp.A, nslots, d_us, z2);
  if (lp.B.experts == 1) {
    float* zbar = static_cast<float*>(dec_zbar_.p);
    moe_down_reduce_z_kernel<<<(M * lp.rank + 255) / 256, 256, 0, stream>>>(z2, wts, M, lp.rank, d_us, zbar);
    dense_lora_b_kernel<2, false><<<(M * HIDDEN + 31) / 32, 256, 0, stream>>>(
        zbar, lp.B, M, lp.peft_scale, d_us, out, HIDDEN, 0);
  } else {
    moe_down_b_per_expert_kernel<0><<<(M * HIDDEN + 31) / 32, 256, 0, stream>>>(
        z2, idx, wts, lp.B, M, lp.peft_scale, d_us, out);
  }
  return out;
}

// ---- Prefill hooks

void LoraRuntime::apply_proj_prefill(int l, const __nv_bfloat16* xin, int T, bool full, bool msgs,
                                     __nv_bfloat16* proj_out, int R, cudaStream_t stream) {
  if (!is_active()) return;
  const LayerLora& ll = layers_[l];
  if (!ll.has_any_proj) return;
  ensure_prefill_scratch(T, stream);
  const bool single = !full && !msgs;
  const int nseg = num_segs(full);
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z = static_cast<float*>(pref_z1_.p);
  const std::size_t slab = std::size_t(T) * HIDDEN;
  for (int s = 0; s < nseg; ++s) {
    const LoraPair& lp = ll.proj[s];
    if (!lp.valid()) continue;
    const __nv_bfloat16* x_in = xin + std::size_t(single ? 0 : SEG_INPUT[s]) * slab;
    dense_lora_a_kernel<<<(T * lp.rank + 7) / 8, 256, 0, stream>>>(x_in, lp.A, T, d_us, z);
    dense_lora_b_kernel<1, false><<<(T * SEG_ROWS[s] + 31) / 32, 256, 0, stream>>>(
        z, lp.B, T, lp.peft_scale, d_us, proj_out, R, SEG_BEGIN[s]);
  }
}

void LoraRuntime::apply_wo_prefill(int l, const __nv_bfloat16* attn_out, int T, __nv_bfloat16* wo_out,
                                   cudaStream_t stream) {
  if (!is_active()) return;
  const LoraPair& lp = layers_[l].wo;
  if (!lp.valid()) return;
  ensure_prefill_scratch(T, stream);
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z = static_cast<float*>(pref_z1_.p);
  dense_lora_a_kernel<<<(T * lp.rank + 7) / 8, 256, 0, stream>>>(attn_out, lp.A, T, d_us, z);
  dense_lora_b_kernel<1, false><<<(T * HIDDEN + 31) / 32, 256, 0, stream>>>(
      z, lp.B, T, lp.peft_scale, d_us, wo_out, HIDDEN, 0);
}

void LoraRuntime::apply_router_prefill(int l, const __nv_bfloat16* xm, int T, float* router_logits,
                                       cudaStream_t stream) {
  if (!is_active()) return;
  const LoraPair& lp = layers_[l].router;
  if (!lp.valid()) return;
  ensure_prefill_scratch(T, stream);
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z = static_cast<float*>(pref_z1_.p);
  dense_lora_a_kernel<<<(T * lp.rank + 7) / 8, 256, 0, stream>>>(xm, lp.A, T, d_us, z);
  dense_lora_b_kernel<0, false><<<(T * EXPERTS + 31) / 32, 256, 0, stream>>>(
      z, lp.B, T, lp.peft_scale, d_us, router_logits, EXPERTS, 0);
}

const __half* LoraRuntime::compute_moe_up_prefill(int l, const __nv_bfloat16* xm, int T,
                                                  const kernels::prefill::MoeWork& work, cudaStream_t stream) {
  if (!is_active()) return nullptr;
  const LayerLora& ll = layers_[l];
  if (!ll.has_moe_up()) return nullptr;
  ensure_prefill_scratch(T, stream);
  const int max_tiles = kernels::prefill::moe_max_tiles(T);
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z1 = static_cast<float*>(pref_z1_.p);
  float* z3 = static_cast<float*>(pref_z2_.p);
  __half* out = static_cast<__half*>(pref_up_delta_.p);

  const bool z1_shared = ll.w1.valid() && (ll.w1.A.experts == 1);
  if (ll.w1.valid()) {
    if (z1_shared) {
      dense_lora_a_kernel<<<(T * ll.w1.rank + 7) / 8, 256, 0, stream>>>(xm, ll.w1.A, T, d_us, z1);
    } else {
      dim3 grid(max_tiles, (ll.w1.rank + 7) / 8);
      moe_a_prefill_tiled_kernel<false><<<grid, 256, 0, stream>>>(xm, work, ll.w1.A, z1);
    }
  }
  const bool z3_shared = ll.w3.valid() && (ll.w3.A.experts == 1);
  if (ll.w3.valid()) {
    if (z3_shared) {
      dense_lora_a_kernel<<<(T * ll.w3.rank + 7) / 8, 256, 0, stream>>>(xm, ll.w3.A, T, d_us, z3);
    } else {
      dim3 grid(max_tiles, (ll.w3.rank + 7) / 8);
      moe_a_prefill_tiled_kernel<false><<<grid, 256, 0, stream>>>(xm, work, ll.w3.A, z3);
    }
  }

  dim3 bgrid(max_tiles, (INTER + 31) / 32);
  moe_up_b_prefill_tiled_kernel<<<bgrid, 256, 0, stream>>>(
      work, z1, ll.w1.B, ll.w1.rank, z1_shared, info_.scale * ll.w1.peft_scale,
      z3, ll.w3.B, ll.w3.rank, z3_shared, info_.scale * ll.w3.peft_scale, out);
  return out;
}

void LoraRuntime::apply_moe_down_prefill(int l, const __nv_bfloat16* act, int T,
                                         const kernels::prefill::MoeWork& work, const int* idx, const float* wts,
                                         __nv_bfloat16* moe_sum, cudaStream_t stream) {
  if (!is_active()) return;
  const LoraPair& lp = layers_[l].w2;
  if (!lp.valid()) return;
  ensure_prefill_scratch(T, stream);
  const int max_tiles = kernels::prefill::moe_max_tiles(T);
  const float* d_us = static_cast<const float*>(d_user_scale_.p);
  float* z2_dst = static_cast<float*>(pref_z1_.p);

  dim3 agrid(max_tiles, (lp.rank + 7) / 8);
  moe_a_prefill_tiled_kernel<true><<<agrid, 256, 0, stream>>>(act, work, lp.A, z2_dst);

  if (lp.B.experts == 1) {
    float* zbar = static_cast<float*>(pref_zbar_.p);
    moe_down_reduce_z_kernel<<<(T * lp.rank + 255) / 256, 256, 0, stream>>>(z2_dst, wts, T, lp.rank, d_us, zbar);
    dense_lora_b_kernel<1, false><<<(T * HIDDEN + 31) / 32, 256, 0, stream>>>(
        zbar, lp.B, T, lp.peft_scale, d_us, moe_sum, HIDDEN, 0);
  } else {
    moe_down_b_per_expert_kernel<1><<<(T * HIDDEN + 31) / 32, 256, 0, stream>>>(
        z2_dst, idx, wts, lp.B, T, lp.peft_scale, d_us, moe_sum);
  }
}

// ------------------------------------------------------------------------------- Load-time GPU merge

LoraInfo apply_lora_merge(Weights& weights, const LoraControl& ctrl, cudaStream_t stream) {
  const auto t0 = std::chrono::steady_clock::now();
  const fs::path wpath = resolve_adapter_weights_path(ctrl.path);
  const ParsedPeftConfig pcfg = read_peft_config(ctrl.path);
  const AdapterFiles af = AdapterFiles::open(wpath);
  const ParsedAdapterMap amap = collect_adapter_refs(af, pcfg);

  LoraInfo info;
  info.path = ctrl.path.string();
  info.name = fs::is_directory(ctrl.path) ? ctrl.path.filename().string() : ctrl.path.stem().string();
  info.base_model = pcfg.base_model;
  info.mode = LoraMode::Merge;
  info.storage = ctrl.storage;
  info.scale = ctrl.scale;
  info.live_scale_supported = false;
  info.vram_bytes = 0;

  if (std::abs(ctrl.scale) <= 1e-6f) {
    info.loaded = true;
    info.active = false;
    info.rank = pcfg.r;
    info.alpha = pcfg.lora_alpha > 0.0f ? pcfg.lora_alpha : static_cast<float>(pcfg.r);
    info.peft_scaling = pcfg.scaling_for("", pcfg.r);
    info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return info;
  }

  CublasGuard cublas(stream);
  UploadScratch sc_a, sc_b;
  DeviceBuffer gather_a, gather_b;
  DeviceBuffer d_delta;    // reusable FP32 delta [max_out, max_in]
  DeviceBuffer d_dense_bf; // reusable BF16 scratch for FP8 dense dequant/requant
  DeviceBuffer d_ex_bf;    // reusable BF16 scratch for B=8 experts
  DeviceBuffer d_all_eids(EXPERTS * sizeof(std::int32_t));
  {
    std::vector<std::int32_t> h_all_eids(EXPERTS);
    for (int i = 0; i < EXPERTS; ++i) h_all_eids[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(d_all_eids.p, h_all_eids.data(), h_all_eids.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
  }

  auto ensure_delta = [&](std::size_t elems) -> float* {
    if (d_delta.bytes < elems * sizeof(float)) d_delta = DeviceBuffer(elems * sizeof(float));
    return static_cast<float*>(d_delta.p);
  };

  // Row-major C[M, N] = alpha * B[M, r] @ A[r, N] + beta * C[M, N]
  auto gemm_ba = [&](const float* B, const float* A, float* C, int M, int N, int r, float alpha, float beta) {
    LORA_CUBLAS_CHECK(cublasSgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                  N, M, r, &alpha, A, N, B, r, &beta, C, N));
  };

  int detected_rank = pcfg.r;
  float detected_peft = 0.0f;

  for (int l = 0; l < LAYERS; ++l) {
    Layer& layer = weights.layers[l];
    const int nseg = num_segs(layer.full);

    // 1. Attention wproj (any adapted segments merged together in one dequant/requant pass if FP8)
    bool any_proj = false;
    for (int s = 0; s < nseg; ++s) {
      if (amap.proj[l][s].valid()) { any_proj = true; break; }
    }
    if (any_proj) {
      const int R = layer.wproj.rows();
      const std::size_t proj_elems = std::size_t(R) * HIDDEN;
      __nv_bfloat16* w_bf = nullptr;
      if (layer.wproj.fp8()) {
        if (d_dense_bf.bytes < proj_elems * sizeof(__nv_bfloat16)) {
          d_dense_bf = DeviceBuffer(proj_elems * sizeof(__nv_bfloat16));
        }
        w_bf = static_cast<__nv_bfloat16*>(d_dense_bf.p);
        kernels::dense::dequant_rows(layer.wproj.w.data, ptr<float>(layer.wproj.scale), R, HIDDEN, w_bf, stream);
      } else {
        w_bf = static_cast<__nv_bfloat16*>(layer.wproj.w.data);
      }
      for (int s = 0; s < nseg; ++s) {
        const RawPairRefs& raw = amap.proj[l][s];
        if (!raw.valid()) continue;
        int Ea = 0, Ra = 0, Ca = 0, Eb = 0, Rb = 0, Cb = 0;
        float* a_f = load_raw_matrix_f32(raw.A, raw.per_expert_A, Ea, Ra, Ca, sc_a, gather_a, stream);
        float* b_f = load_raw_matrix_f32(raw.B, raw.per_expert_B, Eb, Rb, Cb, sc_b, gather_b, stream);
        if (Ea != 1 || Eb != 1 || Ca != HIDDEN || Rb != SEG_ROWS[s] || Cb != Ra) {
          throw std::runtime_error("inkling lora merge: shape mismatch on " + raw.mod_key);
        }
        const float ps = pcfg.scaling_for(raw.mod_key, Ra);
        if (detected_rank <= 0) detected_rank = Ra;
        if (detected_peft == 0.0f) detected_peft = ps;
        float* dl = ensure_delta(std::size_t(SEG_ROWS[s]) * HIDDEN);
        gemm_ba(b_f, a_f, dl, SEG_ROWS[s], HIDDEN, Ra, ctrl.scale * ps, 0.0f);
        const std::size_t seg_n = std::size_t(SEG_ROWS[s]) * HIDDEN;
        add_f32_to_bf16_kernel<<<unsigned((seg_n + 255) / 256), 256, 0, stream>>>(
            dl, w_bf + std::size_t(SEG_BEGIN[s]) * HIDDEN, seg_n);
        CUDA_CHECK(cudaGetLastError());
        ++info.num_attn_adapters;
      }
      if (layer.wproj.fp8()) {
        kernels::dense::fp8_rows(w_bf, R, HIDDEN, layer.wproj.w.data, ptr<float>(layer.wproj.scale), stream);
      }
    }

    // 2. Attention wo [H, 3072]
    if (amap.wo[l].valid()) {
      const RawPairRefs& raw = amap.wo[l];
      int Ea = 0, Ra = 0, Ca = 0, Eb = 0, Rb = 0, Cb = 0;
      float* a_f = load_raw_matrix_f32(raw.A, raw.per_expert_A, Ea, Ra, Ca, sc_a, gather_a, stream);
      float* b_f = load_raw_matrix_f32(raw.B, raw.per_expert_B, Eb, Rb, Cb, sc_b, gather_b, stream);
      constexpr int kWoIn = HEADS * HEAD_DIM;
      if (Ea != 1 || Eb != 1 || Ca != kWoIn || Rb != HIDDEN || Cb != Ra) {
        throw std::runtime_error("inkling lora merge: shape mismatch on " + raw.mod_key);
      }
      const float ps = pcfg.scaling_for(raw.mod_key, Ra);
      if (detected_rank <= 0) detected_rank = Ra;
      if (detected_peft == 0.0f) detected_peft = ps;
      const std::size_t wo_n = std::size_t(HIDDEN) * kWoIn;
      __nv_bfloat16* w_bf = nullptr;
      if (layer.wo.fp8()) {
        if (d_dense_bf.bytes < wo_n * sizeof(__nv_bfloat16)) {
          d_dense_bf = DeviceBuffer(wo_n * sizeof(__nv_bfloat16));
        }
        w_bf = static_cast<__nv_bfloat16*>(d_dense_bf.p);
        kernels::dense::dequant_rows(layer.wo.w.data, ptr<float>(layer.wo.scale), HIDDEN, kWoIn, w_bf, stream);
      } else {
        w_bf = static_cast<__nv_bfloat16*>(layer.wo.w.data);
      }
      float* dl = ensure_delta(wo_n);
      gemm_ba(b_f, a_f, dl, HIDDEN, kWoIn, Ra, ctrl.scale * ps, 0.0f);
      add_f32_to_bf16_kernel<<<unsigned((wo_n + 255) / 256), 256, 0, stream>>>(dl, w_bf, wo_n);
      CUDA_CHECK(cudaGetLastError());
      if (layer.wo.fp8()) {
        kernels::dense::fp8_rows(w_bf, HIDDEN, kWoIn, layer.wo.w.data, ptr<float>(layer.wo.scale), stream);
      }
      ++info.num_attn_adapters;
    }

    // 3. Router [128, H] (optional)
    if (amap.router[l].valid()) {
      const RawPairRefs& raw = amap.router[l];
      int Ea = 0, Ra = 0, Ca = 0, Eb = 0, Rb = 0, Cb = 0;
      float* a_f = load_raw_matrix_f32(raw.A, raw.per_expert_A, Ea, Ra, Ca, sc_a, gather_a, stream);
      float* b_f = load_raw_matrix_f32(raw.B, raw.per_expert_B, Eb, Rb, Cb, sc_b, gather_b, stream);
      if (Ea != 1 || Eb != 1 || Ca != HIDDEN || Rb != EXPERTS || Cb != Ra) {
        throw std::runtime_error("inkling lora merge: shape mismatch on " + raw.mod_key);
      }
      const float ps = pcfg.scaling_for(raw.mod_key, Ra);
      gemm_ba(b_f, a_f, ptr<float>(layer.router), EXPERTS, HIDDEN, Ra, ctrl.scale * ps, 1.0f);
      const std::size_t rn = std::size_t(EXPERTS) * HIDDEN;
      f32_to_bf16_kernel<<<unsigned((rn + 255) / 256), 256, 0, stream>>>(
          ptr<float>(layer.router), static_cast<__nv_bfloat16*>(layer.router_bf16.data), rn);
      CUDA_CHECK(cudaGetLastError());
      ++info.num_moe_adapters;
    }

    // 4. MoE experts w1 + w3 -> ex.w13 (batched 8 experts at a time to cap temp VRAM < 120 MB)
    Experts& ex = layer.experts;
    const bool has_w1 = amap.w1[l].valid();
    const bool has_w3 = amap.w3[l].valid();
    const bool has_w2 = amap.w2[l].valid();
    if ((has_w1 || has_w3 || has_w2) && ex.fmt != ExpertFormat::NVFP4 && ex.fmt != ExpertFormat::MXFP8) {
      throw std::runtime_error(
          "inkling lora merge: layer " + std::to_string(l) +
          " uses codebook-quantized experts (VQ2/OQ3); use lora_mode='runtime' instead of 'merge'");
    }

    constexpr int kBatchE = 8;
    if (has_w1 || has_w3) {
      int Ea1 = 0, Ra1 = 0, Ca1 = 0, Eb1 = 0, Rb1 = 0, Cb1 = 0;
      int Ea3 = 0, Ra3 = 0, Ca3 = 0, Eb3 = 0, Rb3 = 0, Cb3 = 0;
      DeviceBuffer a1_buf, b1_buf, a3_buf, b3_buf;
      float ps1 = 1.0f, ps3 = 1.0f;
      if (has_w1) {
        float* af = load_raw_matrix_f32(amap.w1[l].A, amap.w1[l].per_expert_A, Ea1, Ra1, Ca1, sc_a, gather_a, stream);
        a1_buf = DeviceBuffer(std::size_t(Ea1) * Ra1 * Ca1 * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(a1_buf.p, af, a1_buf.bytes, cudaMemcpyDeviceToDevice, stream));
        float* bf = load_raw_matrix_f32(amap.w1[l].B, amap.w1[l].per_expert_B, Eb1, Rb1, Cb1, sc_b, gather_b, stream);
        b1_buf = DeviceBuffer(std::size_t(Eb1) * Rb1 * Cb1 * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(b1_buf.p, bf, b1_buf.bytes, cudaMemcpyDeviceToDevice, stream));
        if (Ca1 != HIDDEN || Rb1 != INTER || Cb1 != Ra1) {
          throw std::runtime_error("inkling lora merge: shape mismatch on " + amap.w1[l].mod_key);
        }
        ps1 = pcfg.scaling_for(amap.w1[l].mod_key, Ra1);
        if (detected_rank <= 0) detected_rank = Ra1;
        if (detected_peft == 0.0f) detected_peft = ps1;
        ++info.num_moe_adapters;
      }
      if (has_w3) {
        float* af = load_raw_matrix_f32(amap.w3[l].A, amap.w3[l].per_expert_A, Ea3, Ra3, Ca3, sc_a, gather_a, stream);
        a3_buf = DeviceBuffer(std::size_t(Ea3) * Ra3 * Ca3 * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(a3_buf.p, af, a3_buf.bytes, cudaMemcpyDeviceToDevice, stream));
        float* bf = load_raw_matrix_f32(amap.w3[l].B, amap.w3[l].per_expert_B, Eb3, Rb3, Cb3, sc_b, gather_b, stream);
        b3_buf = DeviceBuffer(std::size_t(Eb3) * Rb3 * Cb3 * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(b3_buf.p, bf, b3_buf.bytes, cudaMemcpyDeviceToDevice, stream));
        if (Ca3 != HIDDEN || Rb3 != INTER || Cb3 != Ra3) {
          throw std::runtime_error("inkling lora merge: shape mismatch on " + amap.w3[l].mod_key);
        }
        ps3 = pcfg.scaling_for(amap.w3[l].mod_key, Ra3);
        if (detected_rank <= 0) detected_rank = Ra3;
        if (detected_peft == 0.0f) detected_peft = ps3;
        ++info.num_moe_adapters;
      }

      const std::size_t w13_chunk_bytes = std::size_t(kBatchE) * (2 * INTER) * HIDDEN * sizeof(__nv_bfloat16);
      if (d_ex_bf.bytes < w13_chunk_bytes) d_ex_bf = DeviceBuffer(w13_chunk_bytes);
      float* dl = ensure_delta(std::size_t(INTER) * HIDDEN);

      for (int e0 = 0; e0 < EXPERTS; e0 += kBatchE) {
        const int B = std::min(kBatchE, EXPERTS - e0);
        kernels::moe::dequant_experts(ex.w13.data, ex.w13_scale.data,
                                      ex.fmt == ExpertFormat::MXFP8 ? nullptr : ptr<float>(ex.w13_factor),
                                      static_cast<const std::int32_t*>(d_all_eids.p) + e0, B, 2 * INTER, HIDDEN,
                                      static_cast<kernels::moe::Format>(static_cast<int>(ex.fmt)),
                                      static_cast<__nv_bfloat16*>(d_ex_bf.p), stream);

        for (int bi = 0; bi < B; ++bi) {
          const int e = e0 + bi;
          __nv_bfloat16* dst_e = static_cast<__nv_bfloat16*>(d_ex_bf.p) + std::size_t(bi) * (2 * INTER) * HIDDEN;
          if (has_w1) {
            const float* ae = static_cast<const float*>(a1_buf.p) +
                              std::size_t(Ea1 == 1 ? 0 : e) * Ra1 * HIDDEN;
            const float* be = static_cast<const float*>(b1_buf.p) +
                              std::size_t(Eb1 == 1 ? 0 : e) * INTER * Ra1;
            gemm_ba(be, ae, dl, INTER, HIDDEN, Ra1, ctrl.scale * ps1, 0.0f);
            add_f32_to_bf16_interleaved_kernel<<<unsigned((std::size_t(INTER) * HIDDEN + 255) / 256), 256, 0, stream>>>(
                dl, dst_e, INTER, HIDDEN, 0);
          }
          if (has_w3) {
            const float* ae = static_cast<const float*>(a3_buf.p) +
                              std::size_t(Ea3 == 1 ? 0 : e) * Ra3 * HIDDEN;
            const float* be = static_cast<const float*>(b3_buf.p) +
                              std::size_t(Eb3 == 1 ? 0 : e) * INTER * Ra3;
            gemm_ba(be, ae, dl, INTER, HIDDEN, Ra3, ctrl.scale * ps3, 0.0f);
            add_f32_to_bf16_interleaved_kernel<<<unsigned((std::size_t(INTER) * HIDDEN + 255) / 256), 256, 0, stream>>>(
                dl, dst_e, INTER, HIDDEN, 1);
          }
        }
        CUDA_CHECK(cudaGetLastError());

        if (ex.fmt == ExpertFormat::NVFP4) {
          float* fac_dst = ptr<float>(ex.w13_factor) + e0;
          bf16_expert_amax_kernel<<<B, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(d_ex_bf.p),
                                                         2 * INTER, HIDDEN, fac_dst);
          const std::size_t blocks16 = std::size_t(B) * (2 * INTER) * (HIDDEN / 16);
          std::uint8_t* w_dst = static_cast<std::uint8_t*>(ex.w13.data) +
                                std::size_t(e0) * (2 * INTER) * (HIDDEN / 2);
          std::uint8_t* s_dst = static_cast<std::uint8_t*>(ex.w13_scale.data) +
                                std::size_t(e0) * (2 * INTER) * (HIDDEN / 16);
          bf16_to_nvfp4_pack_kernel<<<unsigned((blocks16 + 255) / 256), 256, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(d_ex_bf.p), fac_dst, B, 2 * INTER, HIDDEN, w_dst, s_dst);
        } else {
          const std::size_t blocks32 = std::size_t(B) * (2 * INTER) * (HIDDEN / 32);
          std::uint8_t* w_dst = static_cast<std::uint8_t*>(ex.w13.data) +
                                std::size_t(e0) * (2 * INTER) * HIDDEN;
          std::uint8_t* s_dst = static_cast<std::uint8_t*>(ex.w13_scale.data) +
                                std::size_t(e0) * (2 * INTER) * (HIDDEN / 32);
          bf16_to_mxfp8_pack_kernel<<<unsigned((blocks32 + 255) / 256), 256, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(d_ex_bf.p), B, 2 * INTER, HIDDEN, w_dst, s_dst);
        }
        CUDA_CHECK(cudaGetLastError());
      }
    }

    // 5. MoE experts w2 -> ex.w2 [128, H, I]
    if (has_w2) {
      int Ea2 = 0, Ra2 = 0, Ca2 = 0, Eb2 = 0, Rb2 = 0, Cb2 = 0;
      float* af = load_raw_matrix_f32(amap.w2[l].A, amap.w2[l].per_expert_A, Ea2, Ra2, Ca2, sc_a, gather_a, stream);
      DeviceBuffer a2_buf(std::size_t(Ea2) * Ra2 * Ca2 * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(a2_buf.p, af, a2_buf.bytes, cudaMemcpyDeviceToDevice, stream));
      float* bf = load_raw_matrix_f32(amap.w2[l].B, amap.w2[l].per_expert_B, Eb2, Rb2, Cb2, sc_b, gather_b, stream);
      DeviceBuffer b2_buf(std::size_t(Eb2) * Rb2 * Cb2 * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(b2_buf.p, bf, b2_buf.bytes, cudaMemcpyDeviceToDevice, stream));
      if (Ca2 != INTER || Rb2 != HIDDEN || Cb2 != Ra2) {
        throw std::runtime_error("inkling lora merge: shape mismatch on " + amap.w2[l].mod_key);
      }
      const float ps2 = pcfg.scaling_for(amap.w2[l].mod_key, Ra2);
      if (detected_rank <= 0) detected_rank = Ra2;
      if (detected_peft == 0.0f) detected_peft = ps2;
      ++info.num_moe_adapters;

      const std::size_t w2_chunk_bytes = std::size_t(kBatchE) * HIDDEN * INTER * sizeof(__nv_bfloat16);
      if (d_ex_bf.bytes < w2_chunk_bytes) d_ex_bf = DeviceBuffer(w2_chunk_bytes);
      float* dl = ensure_delta(std::size_t(HIDDEN) * INTER);

      for (int e0 = 0; e0 < EXPERTS; e0 += kBatchE) {
        const int B = std::min(kBatchE, EXPERTS - e0);
        kernels::moe::dequant_experts(ex.w2.data, ex.w2_scale.data,
                                      ex.fmt == ExpertFormat::MXFP8 ? nullptr : ptr<float>(ex.w2_factor),
                                      static_cast<const std::int32_t*>(d_all_eids.p) + e0, B, HIDDEN, INTER,
                                      static_cast<kernels::moe::Format>(static_cast<int>(ex.fmt)),
                                      static_cast<__nv_bfloat16*>(d_ex_bf.p), stream);

        for (int bi = 0; bi < B; ++bi) {
          const int e = e0 + bi;
          __nv_bfloat16* dst_e = static_cast<__nv_bfloat16*>(d_ex_bf.p) + std::size_t(bi) * HIDDEN * INTER;
          const float* ae = static_cast<const float*>(a2_buf.p) +
                            std::size_t(Ea2 == 1 ? 0 : e) * Ra2 * INTER;
          const float* be = static_cast<const float*>(b2_buf.p) +
                            std::size_t(Eb2 == 1 ? 0 : e) * HIDDEN * Ra2;
          gemm_ba(be, ae, dl, HIDDEN, INTER, Ra2, ctrl.scale * ps2, 0.0f);
          const std::size_t n2 = std::size_t(HIDDEN) * INTER;
          add_f32_to_bf16_kernel<<<unsigned((n2 + 255) / 256), 256, 0, stream>>>(dl, dst_e, n2);
        }
        CUDA_CHECK(cudaGetLastError());

        if (ex.fmt == ExpertFormat::NVFP4) {
          float* fac_dst = ptr<float>(ex.w2_factor) + e0;
          bf16_expert_amax_kernel<<<B, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(d_ex_bf.p),
                                                         HIDDEN, INTER, fac_dst);
          const std::size_t blocks16 = std::size_t(B) * HIDDEN * (INTER / 16);
          std::uint8_t* w_dst = static_cast<std::uint8_t*>(ex.w2.data) +
                                std::size_t(e0) * HIDDEN * (INTER / 2);
          std::uint8_t* s_dst = static_cast<std::uint8_t*>(ex.w2_scale.data) +
                                std::size_t(e0) * HIDDEN * (INTER / 16);
          bf16_to_nvfp4_pack_kernel<<<unsigned((blocks16 + 255) / 256), 256, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(d_ex_bf.p), fac_dst, B, HIDDEN, INTER, w_dst, s_dst);
        } else {
          const std::size_t blocks32 = std::size_t(B) * HIDDEN * (INTER / 32);
          std::uint8_t* w_dst = static_cast<std::uint8_t*>(ex.w2.data) +
                                std::size_t(e0) * HIDDEN * INTER;
          std::uint8_t* s_dst = static_cast<std::uint8_t*>(ex.w2_scale.data) +
                                std::size_t(e0) * HIDDEN * (INTER / 32);
          bf16_to_mxfp8_pack_kernel<<<unsigned((blocks32 + 255) / 256), 256, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(d_ex_bf.p), B, HIDDEN, INTER, w_dst, s_dst);
        }
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (info.num_attn_adapters == 0 && info.num_moe_adapters == 0) {
    throw std::runtime_error("inkling lora merge: no Inkling-2 LoRA target tensors matched in " + wpath.string());
  }

  info.rank = detected_rank;
  info.alpha = pcfg.lora_alpha > 0.0f ? pcfg.lora_alpha : static_cast<float>(detected_rank);
  info.peft_scaling = detected_peft > 0.0f ? detected_peft : 1.0f;
  info.loaded = true;
  info.active = true;
  info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::fprintf(stderr,
               "[inkling] merged LoRA '%s' into GPU weights (r=%d, alpha=%.1f, peft=%.3f, scale=%.2f, "
               "attn=%d, moe=%d, 0 B extra VRAM, %.0f ms)\n",
               info.name.c_str(), info.rank, info.alpha, info.peft_scaling, info.scale,
               info.num_attn_adapters, info.num_moe_adapters, info.load_ms);
  return info;
}

}  // namespace ingine::model
