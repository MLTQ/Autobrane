// Qwen4 / Qwunner PEFT LoRA engine: runtime BF16/FP8 side-branch kernels + load-time GPU merge.
#include "model/lora.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"
#include "model/weights.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qwunner::model {
namespace {

namespace fs = std::filesystem;

#define QW_LORA_CUBLAS_CHECK(call)                                                                  \
  do {                                                                                              \
    cublasStatus_t st__ = (call);                                                                   \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                                            \
      throw std::runtime_error("qwunner lora cuBLAS error " + std::to_string(static_cast<int>(st__)) + \
                               " at " + __FILE__ + ":" + std::to_string(__LINE__));                 \
    }                                                                                               \
  } while (0)

struct CublasGuard {
  cublasHandle_t handle = nullptr;
  explicit CublasGuard(cudaStream_t stream) {
    QW_LORA_CUBLAS_CHECK(cublasCreate(&handle));
    QW_LORA_CUBLAS_CHECK(cublasSetStream(handle, stream));
  }
  ~CublasGuard() {
    if (handle) cublasDestroy(handle);
  }
  CublasGuard(const CublasGuard&) = delete;
  CublasGuard& operator=(const CublasGuard&) = delete;
};

// ------------------------------------------------------------------------------- PEFT config parsing

struct ParsedPeftConfig {
  std::string base_model;
  int r = 0;
  float lora_alpha = 0.0f;
  bool use_rslora = false;
  bool fan_in_fan_out = false;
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
  if (path.empty()) throw std::invalid_argument("qwunner lora: empty path");
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    throw std::runtime_error("qwunner lora: path does not exist: " + path.string());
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
  throw std::runtime_error("qwunner lora: no adapter_model.safetensors found in " + path.string());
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
  if (j.contains("lora_alpha") && j["lora_alpha"].is_number()) {
    cfg.lora_alpha = j["lora_alpha"].get<float>();
  }
  if (j.contains("use_rslora") && j["use_rslora"].is_boolean()) {
    cfg.use_rslora = j["use_rslora"].get<bool>();
  }
  if (j.contains("fan_in_fan_out") && j["fan_in_fan_out"].is_boolean()) {
    cfg.fan_in_fan_out = j["fan_in_fan_out"].get<bool>();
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
    throw std::runtime_error("qwunner lora: unsupported weights path " + weights_path.string());
  }
};

enum class TargetKind {
  None = 0,
  GdnInQkv,
  GdnInZ,
  GdnInA,
  GdnInB,
  GdnOutProj,
  QsaQ,
  QsaK,
  QsaV,
  QsaO,
  QsaIdxQk,
  MoeRouter,
  SharedGate,
  SharedUp,
  SharedDown,
  SharedExpertGate,
  DenseGate,
  DenseUp,
  DenseDown,
};

struct ParsedTensorKey {
  int layer = -1;
  TargetKind kind = TargetKind::None;
  bool is_B = false;
  std::string mod_key;
};

bool strip_prefix(std::string_view& sv, std::string_view prefix) {
  if (sv.size() >= prefix.size() && sv.substr(0, prefix.size()) == prefix) {
    sv.remove_prefix(prefix.size());
    return true;
  }
  return false;
}

ParsedTensorKey parse_qwen4_lora_key(std::string_view raw, int num_layers) {
  ParsedTensorKey out;
  std::string_view sv = raw;
  strip_prefix(sv, "base_model.model.");
  // Strip any combination of model. / language_model. / text_model. wrappers used by PEFT & HF Qwen4-VL.
  for (;;) {
    if (strip_prefix(sv, "model.")) continue;
    if (strip_prefix(sv, "language_model.")) continue;
    if (strip_prefix(sv, "text_model.")) continue;
    break;
  }
  if (!strip_prefix(sv, "layers.")) return out;

  const std::size_t dot = sv.find('.');
  if (dot == std::string_view::npos) return out;
  try {
    out.layer = std::stoi(std::string(sv.substr(0, dot)));
  } catch (...) {
    return out;
  }
  if (out.layer < 0 || out.layer >= num_layers) return out;
  sv.remove_prefix(dot + 1);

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

  if (submod == "linear_attn.in_proj_qkv") out.kind = TargetKind::GdnInQkv;
  else if (submod == "linear_attn.in_proj_z") out.kind = TargetKind::GdnInZ;
  else if (submod == "linear_attn.in_proj_a") out.kind = TargetKind::GdnInA;
  else if (submod == "linear_attn.in_proj_b") out.kind = TargetKind::GdnInB;
  else if (submod == "linear_attn.out_proj") out.kind = TargetKind::GdnOutProj;
  else if (submod == "self_attn.q_proj") out.kind = TargetKind::QsaQ;
  else if (submod == "self_attn.k_proj") out.kind = TargetKind::QsaK;
  else if (submod == "self_attn.v_proj") out.kind = TargetKind::QsaV;
  else if (submod == "self_attn.o_proj") out.kind = TargetKind::QsaO;
  else if (submod == "self_attn.indexer.index_qk_proj") out.kind = TargetKind::QsaIdxQk;
  else if (submod == "mlp.gate") out.kind = TargetKind::MoeRouter;
  else if (submod == "mlp.shared_expert.gate_proj") out.kind = TargetKind::SharedGate;
  else if (submod == "mlp.shared_expert.up_proj") out.kind = TargetKind::SharedUp;
  else if (submod == "mlp.shared_expert.down_proj") out.kind = TargetKind::SharedDown;
  else if (submod == "mlp.shared_expert_gate") out.kind = TargetKind::SharedExpertGate;
  else if (submod == "mlp.gate_proj") out.kind = TargetKind::DenseGate;
  else if (submod == "mlp.up_proj") out.kind = TargetKind::DenseUp;
  else if (submod == "mlp.down_proj") out.kind = TargetKind::DenseDown;
  return out;
}

// ------------------------------------------------------------------------------- GPU conversion kernels

__device__ __forceinline__ float e4m3_to_f32(std::uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                   std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst,
                                  std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// Per-row FP32 -> FP8 E4M3FN + FP32 scale = amax / 448 (1 warp per row).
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
    qr[c] = s > 0.f
                ? static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(sr[c] * inv, __NV_SATFINITE, __NV_E4M3))
                : 0u;
  }
}

// Adds FP32 delta [seg_n, K] into BF16 dst rows [row_off .. row_off + seg_n) of [total_n, K].
__global__ void add_f32_to_bf16_slice_kernel(const float* __restrict__ delta,
                                             __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + delta[i]);
  }
}

// ------------------------------------------------------------------------------- Runtime LoRA CUDA kernels

// Computes z[t, r] = dot(A[r, :], x[t, :]) for t in [0, T), r in [0, rank).
// 1 warp (32 lanes) per (t, r). Fast-exits on device if *d_user_scale == 0.
__global__ void dense_lora_a_kernel(const __nv_bfloat16* __restrict__ x, LoraMatView A, int T,
                                    const float* __restrict__ d_user_scale, float* __restrict__ z) {
  if (d_user_scale && *d_user_scale == 0.f) return;
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int rank = A.rows;
  const int K = A.cols;
  if (warp_id >= T * rank) return;
  const int t = warp_id / rank;
  const int r = warp_id - t * rank;
  const __nv_bfloat16* xr = x + std::size_t(t) * K;

  float acc = 0.f;
  if (A.scale) {
    const std::uint8_t* ar = static_cast<const std::uint8_t*>(A.data) + std::size_t(r) * K;
    for (int c = lane; c < K; c += 32) {
      acc = fmaf(e4m3_to_f32(ar[c]), __bfloat162float(xr[c]), acc);
    }
    acc *= A.scale[r];
  } else {
    const __nv_bfloat16* ar = static_cast<const __nv_bfloat16*>(A.data) + std::size_t(r) * K;
    if ((K & 7) == 0) {
      const int vec8 = K >> 3;
      const uint4* av = reinterpret_cast<const uint4*>(ar);
      const uint4* xv = reinterpret_cast<const uint4*>(xr);
      for (int i = lane; i < vec8; i += 32) {
        const uint4 a4 = av[i];
        const uint4 x4 = xv[i];
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&a4.x);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&a4.y);
        const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&a4.z);
        const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&a4.w);
        const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&x4.x);
        const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&x4.y);
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&x4.z);
        const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&x4.w);
        const float2 af0 = __bfloat1622float2(a0), xf0 = __bfloat1622float2(x0);
        const float2 af1 = __bfloat1622float2(a1), xf1 = __bfloat1622float2(x1);
        const float2 af2 = __bfloat1622float2(a2), xf2 = __bfloat1622float2(x2);
        const float2 af3 = __bfloat1622float2(a3), xf3 = __bfloat1622float2(x3);
        acc = fmaf(af0.x, xf0.x, acc); acc = fmaf(af0.y, xf0.y, acc);
        acc = fmaf(af1.x, xf1.x, acc); acc = fmaf(af1.y, xf1.y, acc);
        acc = fmaf(af2.x, xf2.x, acc); acc = fmaf(af2.y, xf2.y, acc);
        acc = fmaf(af3.x, xf3.x, acc); acc = fmaf(af3.y, xf3.y, acc);
      }
    } else {
      for (int c = lane; c < K; c += 32) {
        acc = fmaf(__bfloat162float(ar[c]), __bfloat162float(xr[c]), acc);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) z[std::size_t(t) * rank + r] = acc;
}

// Sub-warp (8 lanes per output element) B-projection:
// Adds (us * peft_scale) * dot(B[row, :], z[t, :]) into out[t * ld + col_off + row].
template <bool OutF32>
__global__ void dense_lora_b_add_kernel(const float* __restrict__ z, LoraMatView B, int T,
                                        float peft_scale, const float* __restrict__ d_user_scale,
                                        void* __restrict__ out, int ld, int col_off) {
  const float us = d_user_scale ? *d_user_scale : 1.0f;
  if (us == 0.f) return;

  const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int gl = threadIdx.x & 7;
  const int N = B.rows;
  const int rank = B.cols;
  if (gid >= T * N) return;
  const int t = gid / N;
  const int row = gid - t * N;

  const float* zt = z + std::size_t(t) * rank;
  float acc = 0.f;
  if (B.scale) {
    const std::uint8_t* br = static_cast<const std::uint8_t*>(B.data) + std::size_t(row) * rank;
    for (int k = gl; k < rank; k += 8) acc = fmaf(e4m3_to_f32(br[k]), zt[k], acc);
    acc *= B.scale[row];
  } else {
    const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(B.data) + std::size_t(row) * rank;
    for (int k = gl; k < rank; k += 8) acc = fmaf(__bfloat162float(br[k]), zt[k], acc);
  }
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o, 8);

  if (gl == 0) {
    const float delta = acc * (us * peft_scale);
    const std::size_t idx = std::size_t(t) * ld + col_off + row;
    if constexpr (OutF32) {
      static_cast<float*>(out)[idx] += delta;
    } else {
      __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out);
      dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + delta);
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
      CUDA_CHECK(cudaMemcpyAsync(dev_f32.p, host_raw.data(), ref->bytes, cudaMemcpyHostToDevice,
                                 stream));
      return static_cast<float*>(dev_f32.p);
    }
    if (dev_raw.bytes < ref->bytes) dev_raw = DeviceBuffer(ref->bytes);
    CUDA_CHECK(
        cudaMemcpyAsync(dev_raw.p, host_raw.data(), ref->bytes, cudaMemcpyHostToDevice, stream));
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    if (ref->dtype == "BF16") {
      bf16_to_f32_kernel<<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(dev_raw.p),
                                                   static_cast<float*>(dev_f32.p), n);
    } else if (ref->dtype == "F16") {
      f16_to_f32_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(dev_raw.p),
                                                  static_cast<float*>(dev_f32.p), n);
    } else {
      throw std::runtime_error("qwunner lora: unsupported tensor dtype " + ref->dtype + " for " +
                               ref->name);
    }
    CUDA_CHECK(cudaGetLastError());
    return static_cast<float*>(dev_f32.p);
  }
};

struct RawPairRef {
  SafetensorsRef A;
  SafetensorsRef B;
  std::string mod_key;

  [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(A) && static_cast<bool>(B); }
};

struct LayerRawRefs {
  RawPairRef gdn_in_qkv;
  RawPairRef gdn_in_z;
  RawPairRef gdn_in_a;
  RawPairRef gdn_in_b;
  RawPairRef gdn_out_proj;

  RawPairRef qsa_q;
  RawPairRef qsa_k;
  RawPairRef qsa_v;
  RawPairRef qsa_o;
  RawPairRef qsa_idx_qk;

  RawPairRef moe_router;
  RawPairRef shared_gate;
  RawPairRef shared_up;
  RawPairRef shared_down;
  RawPairRef shared_expert_gate;

  RawPairRef dense_gate;
  RawPairRef dense_up;
  RawPairRef dense_down;
};

RawPairRef& slot_for(LayerRawRefs& lr, TargetKind k) {
  switch (k) {
    case TargetKind::GdnInQkv: return lr.gdn_in_qkv;
    case TargetKind::GdnInZ: return lr.gdn_in_z;
    case TargetKind::GdnInA: return lr.gdn_in_a;
    case TargetKind::GdnInB: return lr.gdn_in_b;
    case TargetKind::GdnOutProj: return lr.gdn_out_proj;
    case TargetKind::QsaQ: return lr.qsa_q;
    case TargetKind::QsaK: return lr.qsa_k;
    case TargetKind::QsaV: return lr.qsa_v;
    case TargetKind::QsaO: return lr.qsa_o;
    case TargetKind::QsaIdxQk: return lr.qsa_idx_qk;
    case TargetKind::MoeRouter: return lr.moe_router;
    case TargetKind::SharedGate: return lr.shared_gate;
    case TargetKind::SharedUp: return lr.shared_up;
    case TargetKind::SharedDown: return lr.shared_down;
    case TargetKind::SharedExpertGate: return lr.shared_expert_gate;
    case TargetKind::DenseGate: return lr.dense_gate;
    case TargetKind::DenseUp: return lr.dense_up;
    case TargetKind::DenseDown: return lr.dense_down;
    default: throw std::logic_error("qwunner lora: invalid TargetKind");
  }
}

struct ParsedAdapterMap {
  ParsedPeftConfig cfg;
  std::vector<LayerRawRefs> layers;
  int matched_tensors = 0;
  int ignored_tensors = 0;
  std::string first_ignored_key;
};

ParsedAdapterMap parse_adapter_map(const AdapterFiles& af, const ParsedPeftConfig& cfg,
                                   int num_layers) {
  ParsedAdapterMap m;
  m.cfg = cfg;
  m.layers.resize(static_cast<std::size_t>(num_layers));
  for (const auto& [name, ref] : af.tensors) {
    const auto pk = parse_qwen4_lora_key(name, num_layers);
    if (pk.kind == TargetKind::None || pk.layer < 0 || pk.layer >= num_layers) {
      ++m.ignored_tensors;
      if (m.first_ignored_key.empty()) m.first_ignored_key = name;
      continue;
    }
    auto& slot = slot_for(m.layers[static_cast<std::size_t>(pk.layer)], pk.kind);
    if (pk.is_B) slot.B = ref;
    else slot.A = ref;
    if (slot.mod_key.empty()) slot.mod_key = pk.mod_key;
    ++m.matched_tensors;
  }
  return m;
}

void validate_pair_dims(const RawPairRef& raw, int exp_N, int exp_K, int& out_rank) {
  if (raw.A->shape.size() != 2 || raw.B->shape.size() != 2) {
    throw std::runtime_error("qwunner lora: expected 2D A/B tensors for " + raw.mod_key);
  }
  const int rA = static_cast<int>(raw.A->shape[0]);
  const int kA = static_cast<int>(raw.A->shape[1]);
  const int nB = static_cast<int>(raw.B->shape[0]);
  const int rB = static_cast<int>(raw.B->shape[1]);
  if (rA <= 0 || rA != rB) {
    throw std::runtime_error("qwunner lora: rank mismatch on " + raw.mod_key + ": A=(" +
                             std::to_string(rA) + "," + std::to_string(kA) + "), B=(" +
                             std::to_string(nB) + "," + std::to_string(rB) + ")");
  }
  if (kA != exp_K || nB != exp_N) {
    throw std::runtime_error("qwunner lora: shape mismatch on " + raw.mod_key + ": got A=(" +
                             std::to_string(rA) + "," + std::to_string(kA) + "), B=(" +
                             std::to_string(nB) + "," + std::to_string(rB) + "), expected N=" +
                             std::to_string(exp_N) + ", K=" + std::to_string(exp_K));
  }
  out_rank = rA;
}

LoraMatView upload_matrix(const SafetensorsRef& ref, int rows, int cols, bool want_fp8,
                          UploadScratch& scratch, std::vector<DeviceBuffer>& storage,
                          std::size_t& vram_bytes, cudaStream_t stream) {
  const float* d_f32 = scratch.load_to_f32(ref, stream);
  LoraMatView view;
  view.rows = rows;
  view.cols = cols;
  const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (want_fp8) {
    storage.emplace_back(n);
    auto* d_q = static_cast<std::uint8_t*>(storage.back().p);
    vram_bytes += storage.back().bytes;
    storage.emplace_back(static_cast<std::size_t>(rows) * sizeof(float));
    auto* d_sc = static_cast<float*>(storage.back().p);
    vram_bytes += storage.back().bytes;
    const unsigned warps_per_blk = 8;
    const unsigned blocks = (static_cast<unsigned>(rows) + warps_per_blk - 1) / warps_per_blk;
    f32_to_fp8_rows_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(d_f32, rows, cols, d_q, d_sc);
    CUDA_CHECK(cudaGetLastError());
    view.data = d_q;
    view.scale = d_sc;
  } else {
    storage.emplace_back(n * sizeof(__nv_bfloat16));
    auto* d_bf16 = static_cast<__nv_bfloat16*>(storage.back().p);
    vram_bytes += storage.back().bytes;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(d_f32, d_bf16, n);
    CUDA_CHECK(cudaGetLastError());
    view.data = d_bf16;
    view.scale = nullptr;
  }
  return view;
}

// ------------------------------------------------------------------------------- Merge helpers

struct MergeSegment {
  const RawPairRef* raw = nullptr;
  int row_off = 0;
  int seg_n = 0;
  bool is_attn = false;
};

struct MergeScratch {
  UploadScratch up;
  DeviceBuffer w_bf16;
  DeviceBuffer a_f32;
  DeviceBuffer b_f32;
  DeviceBuffer delta_f32;

  void ensure_bf16(std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    if (w_bf16.bytes < bytes) w_bf16 = DeviceBuffer(bytes);
  }
  void ensure_ab_delta(std::size_t a_elems, std::size_t b_elems, std::size_t d_elems) {
    if (a_f32.bytes < a_elems * sizeof(float)) a_f32 = DeviceBuffer(a_elems * sizeof(float));
    if (b_f32.bytes < b_elems * sizeof(float)) b_f32 = DeviceBuffer(b_elems * sizeof(float));
    if (delta_f32.bytes < d_elems * sizeof(float)) {
      delta_f32 = DeviceBuffer(d_elems * sizeof(float));
    }
  }
};

void merge_into_owned_linear(OwnedLinear& lin, const std::vector<MergeSegment>& segs,
                             const ParsedPeftConfig& pcfg, float user_scale, cublasHandle_t cublas,
                             MergeScratch& ms, LoraInfo& info, int& max_rank, cudaStream_t stream) {
  if (lin.view.data == nullptr || lin.view.n <= 0 || lin.view.k <= 0) return;
  bool any_valid = false;
  for (const auto& s : segs) {
    if (s.raw != nullptr && s.raw->valid()) {
      any_valid = true;
      break;
    }
  }
  if (!any_valid) return;

  const int N = lin.view.n;
  const int K = lin.view.k;
  const std::size_t total_elems = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
  ms.ensure_bf16(total_elems);
  auto* w_bf16 = static_cast<__nv_bfloat16*>(ms.w_bf16.p);

  if (lin.view.format == kernels::WeightFormat::BF16) {
    CUDA_CHECK(cudaMemcpyAsync(w_bf16, lin.view.data, total_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  } else {
    kernels::dequantize_weight_to_bf16(lin.view, w_bf16, stream);
  }

  for (const auto& seg : segs) {
    if (seg.raw == nullptr || !seg.raw->valid()) continue;
    int r = 0;
    validate_pair_dims(*seg.raw, seg.seg_n, K, r);
    const float peft_s = pcfg.scaling_for(seg.raw->mod_key, r);
    const float eff_alpha = user_scale * peft_s;
    const float zero_beta = 0.0f;

    const std::size_t a_elems = static_cast<std::size_t>(r) * K;
    const std::size_t b_elems = static_cast<std::size_t>(seg.seg_n) * r;
    const std::size_t d_elems = static_cast<std::size_t>(seg.seg_n) * K;
    ms.ensure_ab_delta(a_elems, b_elems, d_elems);

    const float* loaded_a = ms.up.load_to_f32(seg.raw->A, stream);
    CUDA_CHECK(cudaMemcpyAsync(ms.a_f32.p, loaded_a, a_elems * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    const float* loaded_b = ms.up.load_to_f32(seg.raw->B, stream);
    CUDA_CHECK(cudaMemcpyAsync(ms.b_f32.p, loaded_b, b_elems * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));

    // Row-major delta[seg_n, K] = eff_alpha * B[seg_n, r] @ A[r, K]
    // Col-major: delta^T[K, seg_n] = eff_alpha * A^T[K, r] @ B^T[r, seg_n]
    QW_LORA_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, seg.seg_n, r, &eff_alpha,
                                     static_cast<const float*>(ms.a_f32.p), K,
                                     static_cast<const float*>(ms.b_f32.p), r, &zero_beta,
                                     static_cast<float*>(ms.delta_f32.p), K));

    const unsigned grid = static_cast<unsigned>((d_elems + 255) / 256);
    add_f32_to_bf16_slice_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const float*>(ms.delta_f32.p),
        w_bf16 + static_cast<std::size_t>(seg.row_off) * K, d_elems);
    CUDA_CHECK(cudaGetLastError());

    if (info.num_attn_adapters == 0 && info.num_moe_adapters == 0) {
      info.peft_scaling = peft_s;
    }
    if (seg.is_attn) ++info.num_attn_adapters;
    else ++info.num_moe_adapters;
    if (r > max_rank) max_rank = r;
    if (info.rank == 0) info.rank = r;
  }

  // Re-pack into OwnedLinear's original storage format.
  if (lin.view.format == kernels::WeightFormat::BF16) {
    CUDA_CHECK(cudaMemcpyAsync(lin.data_buf.p, w_bf16, total_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  } else if (lin.view.format == kernels::WeightFormat::FP8_ROW) {
    kernels::quantize_bf16_to_fp8_row(w_bf16, N, K, static_cast<std::uint8_t*>(lin.data_buf.p),
                                      static_cast<float*>(lin.scale_buf.p), stream);
  } else if (lin.view.format == kernels::WeightFormat::NVFP4_G16) {
    lin.view.scale2 = kernels::quantize_bf16_to_nvfp4_g16(
        w_bf16, N, K, static_cast<std::uint8_t*>(lin.data_buf.p),
        static_cast<std::uint8_t*>(lin.scale_buf.p), stream);
  }
}

}  // namespace

// =============================================================================== LoraRuntime

LoraRuntime::LoraRuntime(const ModelConfig& cfg, const LoraControl& ctrl, std::int32_t max_T,
                         cudaStream_t stream) {
  const auto t0 = std::chrono::steady_clock::now();

  const fs::path weights_path = resolve_adapter_weights_path(ctrl.path);
  const ParsedPeftConfig pcfg = read_peft_config(ctrl.path);
  if (pcfg.fan_in_fan_out) {
    throw std::runtime_error("qwunner lora: fan_in_fan_out=true adapters are not supported yet");
  }

  const AdapterFiles af = AdapterFiles::open(weights_path);
  const ParsedAdapterMap amap = parse_adapter_map(af, pcfg, cfg.layers);
  if (amap.matched_tensors == 0) {
    throw std::runtime_error("qwunner lora: no Qwen4 LoRA tensors matched in " +
                             ctrl.path.string() +
                             (amap.first_ignored_key.empty()
                                  ? std::string{}
                                  : (" (first key: " + amap.first_ignored_key + ")")));
  }

  info_.path = ctrl.path.string();
  info_.name = fs::is_directory(ctrl.path) ? ctrl.path.filename().string()
                                           : ctrl.path.stem().string();
  info_.base_model = pcfg.base_model;
  info_.mode = LoraMode::Runtime;
  info_.storage = ctrl.storage;
  info_.rank = pcfg.r;
  info_.alpha = pcfg.lora_alpha;
  info_.scale = ctrl.scale;
  info_.live_scale_supported = true;

  const bool want_fp8 = (ctrl.storage == LoraStorage::FP8);
  layers_.resize(static_cast<std::size_t>(cfg.layers));
  UploadScratch scratch;
  std::size_t vram_bytes = 0;

  auto upload_pair = [&](const RawPairRef& raw, int exp_N, int exp_K, bool is_attn, LoraPair& dst) {
    if (!raw.valid()) return;
    int r = 0;
    validate_pair_dims(raw, exp_N, exp_K, r);
    dst.A = upload_matrix(raw.A, r, exp_K, want_fp8, scratch, weight_storage_, vram_bytes, stream);
    dst.B = upload_matrix(raw.B, exp_N, r, want_fp8, scratch, weight_storage_, vram_bytes, stream);
    dst.rank = r;
    dst.peft_scale = pcfg.scaling_for(raw.mod_key, r);
    if (r > max_rank_) max_rank_ = r;
    if (info_.rank == 0) info_.rank = r;
    if (info_.num_attn_adapters == 0 && info_.num_moe_adapters == 0) {
      info_.peft_scaling = dst.peft_scale;
    }
    if (is_attn) ++info_.num_attn_adapters;
    else ++info_.num_moe_adapters;
  };

  for (int l = 0; l < cfg.layers; ++l) {
    const auto& raw = amap.layers[static_cast<std::size_t>(l)];
    auto& dst = layers_[static_cast<std::size_t>(l)];

    if (cfg.is_qsa(l)) {
      upload_pair(raw.qsa_q, cfg.qsa_q_proj_rows(), cfg.hidden, true, dst.qsa_q);
      upload_pair(raw.qsa_k, cfg.qsa_kv_dim(), cfg.hidden, true, dst.qsa_k);
      upload_pair(raw.qsa_v, cfg.qsa_kv_dim(), cfg.hidden, true, dst.qsa_v);
      upload_pair(raw.qsa_o, cfg.hidden, cfg.qsa_heads * cfg.qsa_head_dim, true, dst.qsa_o);
      if (cfg.has_qsa_indexer()) {
        upload_pair(raw.qsa_idx_qk, cfg.indexer_rows(), cfg.hidden, true, dst.qsa_idx_qk);
      }
    } else {
      upload_pair(raw.gdn_in_qkv, cfg.gdn_conv_channels(), cfg.hidden, true, dst.gdn_in_qkv);
      upload_pair(raw.gdn_in_z, cfg.gdn_val_dim(), cfg.hidden, true, dst.gdn_in_z);
      upload_pair(raw.gdn_in_a, cfg.gdn_v_heads, cfg.hidden, true, dst.gdn_in_a);
      upload_pair(raw.gdn_in_b, cfg.gdn_v_heads, cfg.hidden, true, dst.gdn_in_b);
      upload_pair(raw.gdn_out_proj, cfg.hidden, cfg.gdn_val_dim(), true, dst.gdn_out_proj);
    }

    const bool is_moe = (static_cast<std::size_t>(l) < cfg.layer_is_moe.size())
                            ? cfg.layer_is_moe[static_cast<std::size_t>(l)]
                            : cfg.has_moe();
    if (is_moe) {
      upload_pair(raw.moe_router, cfg.num_experts, cfg.hidden, false, dst.moe_router);
      if (cfg.shared_inter > 0) {
        upload_pair(raw.shared_gate, cfg.shared_inter, cfg.hidden, false, dst.shared_gate);
        upload_pair(raw.shared_up, cfg.shared_inter, cfg.hidden, false, dst.shared_up);
        upload_pair(raw.shared_down, cfg.hidden, cfg.shared_inter, false, dst.shared_down);
        upload_pair(raw.shared_expert_gate, 1, cfg.hidden, false, dst.shared_expert_gate);
      }
    } else if (cfg.dense_inter > 0) {
      upload_pair(raw.dense_gate, cfg.dense_inter, cfg.hidden, false, dst.dense_gate);
      upload_pair(raw.dense_up, cfg.dense_inter, cfg.hidden, false, dst.dense_up);
      upload_pair(raw.dense_down, cfg.hidden, cfg.dense_inter, false, dst.dense_down);
    }
  }

  if (info_.num_attn_adapters == 0 && info_.num_moe_adapters == 0) {
    throw std::runtime_error("qwunner lora: adapter had no complete (A, B) pairs matching this Qwen4 config: " +
                             ctrl.path.string());
  }

  if (info_.alpha <= 0.0f && info_.rank > 0) {
    info_.alpha = static_cast<float>(info_.rank);
  }
  if (info_.peft_scaling <= 0.0f) info_.peft_scaling = 1.0f;

  // Allocate fixed decode scratch & device user-scale scalar.
  d_user_scale_ = DeviceBuffer(sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(d_user_scale_.p, &info_.scale, sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  vram_bytes += d_user_scale_.bytes;

  const std::size_t dec_bytes = static_cast<std::size_t>(8) * static_cast<std::size_t>(max_rank_) *
                                sizeof(float);
  dec_z_main_ = DeviceBuffer(dec_bytes);
  dec_z_aux_ = DeviceBuffer(dec_bytes);
  vram_bytes += dec_z_main_.bytes + dec_z_aux_.bytes;

  const int init_pref_T = std::max<int>(max_T, 64);
  ensure_prefill_scratch(init_pref_T);
  vram_bytes += pref_z_main_.bytes + pref_z_aux_.bytes;

  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto t1 = std::chrono::steady_clock::now();
  info_.loaded = true;
  info_.active = std::fabs(info_.scale) > 1e-6f;
  info_.vram_bytes = vram_bytes;
  info_.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  spdlog::info(
      "qwunner: loaded runtime LoRA '{}' (r={}, alpha={:.1f}, peft_scale={:.3f}, user_scale={:.2f}, "
      "dtype={}, attn={}, mlp/moe={}, vram={:.1f} MiB, ignored_keys={}) in {:.1f} ms",
      info_.name, info_.rank, info_.alpha, info_.peft_scaling, info_.scale,
      want_fp8 ? "fp8" : "bf16", info_.num_attn_adapters, info_.num_moe_adapters,
      static_cast<double>(info_.vram_bytes) / double(1ull << 20), amap.ignored_tensors,
      info_.load_ms);
}

void LoraRuntime::ensure_prefill_scratch(int T) {
  if (T <= pref_cap_T_ || max_rank_ <= 0) return;
  const std::size_t bytes = static_cast<std::size_t>(T) * static_cast<std::size_t>(max_rank_) *
                            sizeof(float);
  pref_z_main_ = DeviceBuffer(bytes);
  pref_z_aux_ = DeviceBuffer(bytes);
  pref_cap_T_ = T;
}

void LoraRuntime::set_scale(float scale, cudaStream_t stream) {
  info_.scale = scale;
  info_.active = info_.loaded && (std::fabs(scale) > 1e-6f);
  if (d_user_scale_.p != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(d_user_scale_.p, &info_.scale, sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void LoraRuntime::apply_pair(const LoraPair& pair, const __nv_bfloat16* x, int T, void* out, int ld,
                             int col_off, bool out_f32, bool use_aux, cudaStream_t stream) {
  if (!pair.valid() || T <= 0) return;
  // For prefill (T > 8, never CUDA-graph captured), skip completely on host when scale == 0.
  // For decode/verify (T <= 8, CUDA-graph captured), always launch with *d_user_scale so
  // live scale slider works with zero graph recapture.
  if (T > 8 && !is_active()) return;

  float* z = nullptr;
  if (T <= 8) {
    z = static_cast<float*>(use_aux ? dec_z_aux_.p : dec_z_main_.p);
  } else {
    ensure_prefill_scratch(T);
    z = static_cast<float*>(use_aux ? pref_z_aux_.p : pref_z_main_.p);
  }
  const float* d_us = static_cast<const float*>(d_user_scale_.p);

  const int total_warps = T * pair.rank;
  const int warps_per_blk = 8;
  const int a_blocks = (total_warps + warps_per_blk - 1) / warps_per_blk;
  dense_lora_a_kernel<<<a_blocks, warps_per_blk * 32, 0, stream>>>(x, pair.A, T, d_us, z);

  const int total_elems = T * pair.B.rows;
  const int subwarps_per_blk = 32;  // 32 * 8 = 256 threads
  const int b_blocks = (total_elems + subwarps_per_blk - 1) / subwarps_per_blk;
  if (out_f32) {
    dense_lora_b_add_kernel<true><<<b_blocks, 256, 0, stream>>>(
        z, pair.B, T, pair.peft_scale, d_us, out, ld, col_off);
  } else {
    dense_lora_b_add_kernel<false><<<b_blocks, 256, 0, stream>>>(
        z, pair.B, T, pair.peft_scale, d_us, out, ld, col_off);
  }
  CUDA_CHECK(cudaGetLastError());
}

void LoraRuntime::apply_gdn_qkvz(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* qkvz,
                                 int conv_ch, int qkvz_rows, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.gdn_in_qkv.valid()) {
    apply_pair(ll.gdn_in_qkv, x, T, qkvz, qkvz_rows, 0, false, use_aux, stream);
  }
  if (ll.gdn_in_z.valid()) {
    apply_pair(ll.gdn_in_z, x, T, qkvz, qkvz_rows, conv_ch, false, use_aux, stream);
  }
}

void LoraRuntime::apply_gdn_ab(int l, const __nv_bfloat16* x, int T, float* ab, int v_heads,
                               bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.gdn_in_a.valid()) {
    apply_pair(ll.gdn_in_a, x, T, ab, 2 * v_heads, 0, true, use_aux, stream);
  }
  if (ll.gdn_in_b.valid()) {
    apply_pair(ll.gdn_in_b, x, T, ab, 2 * v_heads, v_heads, true, use_aux, stream);
  }
}

void LoraRuntime::apply_gdn_out(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* attn_y,
                                int hidden, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.gdn_out_proj.valid()) {
    apply_pair(ll.gdn_out_proj, x, T, attn_y, hidden, 0, false, use_aux, stream);
  }
}

void LoraRuntime::apply_qsa_qkv(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* qkv, int q_rows,
                                int kv_dim, int qkv_rows, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.qsa_q.valid()) {
    apply_pair(ll.qsa_q, x, T, qkv, qkv_rows, 0, false, use_aux, stream);
  }
  if (ll.qsa_k.valid()) {
    apply_pair(ll.qsa_k, x, T, qkv, qkv_rows, q_rows, false, use_aux, stream);
  }
  if (ll.qsa_v.valid()) {
    apply_pair(ll.qsa_v, x, T, qkv, qkv_rows, q_rows + kv_dim, false, use_aux, stream);
  }
}

void LoraRuntime::apply_qsa_o(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* attn_y,
                              int hidden, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.qsa_o.valid()) {
    apply_pair(ll.qsa_o, x, T, attn_y, hidden, 0, false, use_aux, stream);
  }
}

void LoraRuntime::apply_qsa_idx_qk(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* idx_qk,
                                   int idx_rows, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.qsa_idx_qk.valid()) {
    apply_pair(ll.qsa_idx_qk, x, T, idx_qk, idx_rows, 0, false, use_aux, stream);
  }
}

void LoraRuntime::apply_moe_router(int l, const __nv_bfloat16* x, int T, float* logits,
                                   int num_experts, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.moe_router.valid()) {
    apply_pair(ll.moe_router, x, T, logits, num_experts, 0, true, use_aux, stream);
  }
}

void LoraRuntime::apply_shared_gate_up(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* gate_up,
                                       int shared_inter, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.shared_gate.valid()) {
    apply_pair(ll.shared_gate, x, T, gate_up, 2 * shared_inter, 0, false, use_aux, stream);
  }
  if (ll.shared_up.valid()) {
    apply_pair(ll.shared_up, x, T, gate_up, 2 * shared_inter, shared_inter, false, use_aux, stream);
  }
}

void LoraRuntime::apply_shared_down(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* shared_out,
                                    int hidden, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.shared_down.valid()) {
    apply_pair(ll.shared_down, x, T, shared_out, hidden, 0, false, use_aux, stream);
  }
}

void LoraRuntime::apply_shared_expert_gate(int l, const __nv_bfloat16* x, int T, float* gate_l,
                                           bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.shared_expert_gate.valid()) {
    apply_pair(ll.shared_expert_gate, x, T, gate_l, 1, 0, true, use_aux, stream);
  }
}

void LoraRuntime::apply_dense_gate_up(int l, const __nv_bfloat16* x, int T, __nv_bfloat16* gate_up,
                                      int dense_inter, bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.dense_gate.valid()) {
    apply_pair(ll.dense_gate, x, T, gate_up, 2 * dense_inter, 0, false, use_aux, stream);
  }
  if (ll.dense_up.valid()) {
    apply_pair(ll.dense_up, x, T, gate_up, 2 * dense_inter, dense_inter, false, use_aux, stream);
  }
}

void LoraRuntime::apply_dense_down(int l, const __nv_bfloat16* x, int T, float* ffn_y, int hidden,
                                   bool use_aux, cudaStream_t stream) {
  if (!valid_layer(l)) return;
  const auto& ll = layers_[static_cast<std::size_t>(l)];
  if (ll.dense_down.valid()) {
    apply_pair(ll.dense_down, x, T, ffn_y, hidden, 0, true, use_aux, stream);
  }
}

// =============================================================================== Load-time GPU merge

LoraInfo apply_lora_merge(Weights& weights, const LoraControl& ctrl, cudaStream_t stream) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto& cfg = weights.cfg;

  const fs::path weights_path = resolve_adapter_weights_path(ctrl.path);
  const ParsedPeftConfig pcfg = read_peft_config(ctrl.path);
  if (pcfg.fan_in_fan_out) {
    throw std::runtime_error("qwunner lora merge: fan_in_fan_out=true adapters are not supported yet");
  }

  const AdapterFiles af = AdapterFiles::open(weights_path);
  const ParsedAdapterMap amap = parse_adapter_map(af, pcfg, cfg.layers);
  if (amap.matched_tensors == 0) {
    throw std::runtime_error("qwunner lora merge: no Qwen4 LoRA tensors matched in " +
                             ctrl.path.string() +
                             (amap.first_ignored_key.empty()
                                  ? std::string{}
                                  : (" (first key: " + amap.first_ignored_key + ")")));
  }

  LoraInfo info;
  info.path = ctrl.path.string();
  info.name = fs::is_directory(ctrl.path) ? ctrl.path.filename().string()
                                          : ctrl.path.stem().string();
  info.base_model = pcfg.base_model;
  info.mode = LoraMode::Merge;
  info.storage = ctrl.storage;
  info.rank = pcfg.r;
  info.alpha = pcfg.lora_alpha;
  info.scale = ctrl.scale;
  info.live_scale_supported = false;

  CublasGuard cublas(stream);
  MergeScratch ms;
  int max_rank = 0;

  for (int l = 0; l < cfg.layers; ++l) {
    auto& lw = weights.layers[static_cast<std::size_t>(l)];
    const auto& raw = amap.layers[static_cast<std::size_t>(l)];

    if (lw.is_qsa) {
      merge_into_owned_linear(
          lw.qsa.qkv,
          {
              {&raw.qsa_q, 0, cfg.qsa_q_proj_rows(), true},
              {&raw.qsa_k, cfg.qsa_q_proj_rows(), cfg.qsa_kv_dim(), true},
              {&raw.qsa_v, cfg.qsa_q_proj_rows() + cfg.qsa_kv_dim(), cfg.qsa_kv_dim(), true},
          },
          pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      merge_into_owned_linear(lw.qsa.o_proj, {{&raw.qsa_o, 0, cfg.hidden, true}}, pcfg, ctrl.scale,
                              cublas.handle, ms, info, max_rank, stream);
      if (cfg.has_qsa_indexer() && lw.qsa.idx_qk_proj.view.data != nullptr) {
        merge_into_owned_linear(lw.qsa.idx_qk_proj, {{&raw.qsa_idx_qk, 0, cfg.indexer_rows(), true}},
                                pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      }
    } else {
      merge_into_owned_linear(
          lw.gdn.qkvz,
          {
              {&raw.gdn_in_qkv, 0, cfg.gdn_conv_channels(), true},
              {&raw.gdn_in_z, cfg.gdn_conv_channels(), cfg.gdn_val_dim(), true},
          },
          pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      merge_into_owned_linear(
          lw.gdn.ab,
          {
              {&raw.gdn_in_a, 0, cfg.gdn_v_heads, true},
              {&raw.gdn_in_b, cfg.gdn_v_heads, cfg.gdn_v_heads, true},
          },
          pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      merge_into_owned_linear(lw.gdn.out_proj, {{&raw.gdn_out_proj, 0, cfg.hidden, true}}, pcfg,
                              ctrl.scale, cublas.handle, ms, info, max_rank, stream);
    }

    if (lw.is_moe) {
      merge_into_owned_linear(lw.moe.router, {{&raw.moe_router, 0, cfg.num_experts, false}}, pcfg,
                              ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      if (lw.moe.has_shared && cfg.shared_inter > 0) {
        merge_into_owned_linear(
            lw.moe.shared_gate_up,
            {
                {&raw.shared_gate, 0, cfg.shared_inter, false},
                {&raw.shared_up, cfg.shared_inter, cfg.shared_inter, false},
            },
            pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
        merge_into_owned_linear(lw.moe.shared_down_proj,
                                {{&raw.shared_down, 0, cfg.hidden, false}}, pcfg, ctrl.scale,
                                cublas.handle, ms, info, max_rank, stream);
        merge_into_owned_linear(lw.moe.shared_gate, {{&raw.shared_expert_gate, 0, 1, false}}, pcfg,
                                ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      }
    } else if (cfg.dense_inter > 0) {
      merge_into_owned_linear(
          lw.dense_mlp.gate_up,
          {
              {&raw.dense_gate, 0, cfg.dense_inter, false},
              {&raw.dense_up, cfg.dense_inter, cfg.dense_inter, false},
          },
          pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
      merge_into_owned_linear(lw.dense_mlp.down_proj, {{&raw.dense_down, 0, cfg.hidden, false}},
                              pcfg, ctrl.scale, cublas.handle, ms, info, max_rank, stream);
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (info.num_attn_adapters == 0 && info.num_moe_adapters == 0) {
    throw std::runtime_error("qwunner lora merge: adapter had no complete (A, B) pairs matching this Qwen4 config: " +
                             ctrl.path.string());
  }
  if (info.alpha <= 0.0f && info.rank > 0) info.alpha = static_cast<float>(info.rank);
  if (info.peft_scaling <= 0.0f) info.peft_scaling = 1.0f;

  const auto t1 = std::chrono::steady_clock::now();
  info.loaded = true;
  info.active = std::fabs(info.scale) > 1e-6f;
  info.vram_bytes = 0;
  info.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  spdlog::info(
      "qwunner: merged LoRA '{}' into weights (r={}, alpha={:.1f}, peft_scale={:.3f}, "
      "user_scale={:.2f}, attn={}, mlp/moe={}, 0 B steady VRAM) in {:.1f} ms",
      info.name, info.rank, info.alpha, info.peft_scaling, info.scale, info.num_attn_adapters,
      info.num_moe_adapters, info.load_ms);
  return info;
}

}  // namespace qwunner::model
