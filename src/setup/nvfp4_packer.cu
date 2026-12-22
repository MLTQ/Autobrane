#include "setup/nvfp4_packer.h"
#include "core/cuda_check.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace autobrane {

namespace {

__device__ __host__ __forceinline__ float e2m1_decode(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
     -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
  };
  return kLut[nib & 0xFu];
}

__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float ax = fabsf(x);
  // Nearest-to-even midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
  uint8_t mag = 0;
  if (ax < 0.25f) mag = 0;
  else if (ax < 0.75f) mag = 1;
  else if (ax < 1.25f) mag = 2;
  else if (ax < 1.75f) mag = 3;
  else if (ax < 2.50f) mag = 4;
  else if (ax < 3.50f) mag = 5;
  else if (ax < 5.00f) mag = 6;
  else mag = 7;
  return sign | mag;
}

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t bits) {
  __nv_fp8_storage_t s = bits;
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3)));
}

__device__ __forceinline__ uint8_t f32_to_e4m3_dev(float x) {
  x = fminf(fmaxf(x, -448.0f), 448.0f);
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__global__ void reduce_amax_bf16_kernel(const __nv_bfloat16* __restrict__ in, int64_t n,
                                        float* __restrict__ out_amax) {
  __shared__ float smem[256];
  float local_max = 0.0f;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float v = fabsf(__bfloat162float(in[i]));
    if (isfinite(v) && v > local_max) local_max = v;
  }
  smem[threadIdx.x] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // Positive floats preserve order as uint32
    atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(smem[0]));
  }
}

// One thread per 16-element group along K: computes FP8 E4M3 group scale & packs 8 uint8 bytes.
__global__ void quantize_nvfp4_g16_kernel(const __nv_bfloat16* __restrict__ in,
                                          uint8_t* __restrict__ out_packed,
                                          uint8_t* __restrict__ out_scales,
                                          int M, int K, float inv_scale_2) {
  const int g_per_row = K / 16;
  const int64_t total_g = static_cast<int64_t>(M) * g_per_row;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total_g) return;

  const int row = static_cast<int>(gid / g_per_row);
  const int g = static_cast<int>(gid % g_per_row);
  const __nv_bfloat16* src = in + static_cast<int64_t>(row) * K + g * 16;

  float vals[16];
  float gmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float v = __bfloat162float(src[i]);
    if (!isfinite(v)) v = 0.0f;
    vals[i] = v;
    gmax = fmaxf(gmax, fabsf(v));
  }

  // Group scale in FP8 E4M3 relative to scale_2: actual_scale = fp8_scale * scale_2
  const float raw_s = (gmax / 6.0f) * inv_scale_2;
  const uint8_t s_fp8 = f32_to_e4m3_dev(raw_s);
  out_scales[gid] = s_fp8;

  const float eff_scale = e4m3_to_f32_dev(s_fp8) / inv_scale_2;
  const float inv_eff = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

  uint8_t* dst = out_packed + static_cast<int64_t>(row) * (K / 2) + g * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t lo = f32_to_e2m1(vals[2 * i] * inv_eff);
    const uint8_t hi = f32_to_e2m1(vals[2 * i + 1] * inv_eff);
    dst[i] = static_cast<uint8_t>((hi << 4) | (lo & 0xFu));
  }
}

float fp8_e4m3_to_f32_cpu(uint8_t bits) {
  const int sign = (bits >> 7) & 1;
  const int exp = (bits >> 3) & 0xF;
  const int mant = bits & 0x7;
  float val = 0.0f;
  if (exp == 0) {
    val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
  } else if (exp == 15 && mant == 7) {
    return 0.0f;
  } else {
    val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
  }
  return sign ? -val : val;
}

}  // namespace

void quantize_bf16_matrix_to_nvfp4_gpu(const uint16_t* h_bf16, int M, int K, int device_id,
                                       std::vector<uint8_t>& out_packed,
                                       std::vector<uint8_t>& out_scales_e4m3,
                                       float& out_scale_2) {
  if (K % 16 != 0) throw std::runtime_error("NVFP4 requires K % 16 == 0");
  AB_CUDA_CHECK(cudaSetDevice(device_id));

  const int64_t numel = static_cast<int64_t>(M) * K;
  const std::size_t in_bytes = static_cast<std::size_t>(numel) * 2;
  const std::size_t packed_bytes = static_cast<std::size_t>(M) * (K / 2);
  const std::size_t scale_bytes = static_cast<std::size_t>(M) * (K / 16);

  __nv_bfloat16* d_in = nullptr;
  uint8_t* d_packed = nullptr;
  uint8_t* d_scales = nullptr;
  float* d_amax = nullptr;

  AB_CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
  AB_CUDA_CHECK(cudaMalloc(&d_packed, packed_bytes));
  AB_CUDA_CHECK(cudaMalloc(&d_scales, scale_bytes));
  AB_CUDA_CHECK(cudaMalloc(&d_amax, sizeof(float)));

  try {
    AB_CUDA_CHECK(cudaMemcpy(d_in, h_bf16, in_bytes, cudaMemcpyHostToDevice));
    AB_CUDA_CHECK(cudaMemset(d_amax, 0, sizeof(float)));

    const int blocks_red = static_cast<int>(std::min<int64_t>(1024, (numel + 255) / 256));
    reduce_amax_bf16_kernel<<<blocks_red, 256>>>(d_in, numel, d_amax);
    AB_CUDA_CHECK(cudaGetLastError());

    float h_amax = 0.0f;
    AB_CUDA_CHECK(cudaMemcpy(&h_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost));
    out_scale_2 = (h_amax > 1e-12f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
    const float inv_scale_2 = 1.0f / out_scale_2;

    const int64_t total_g = static_cast<int64_t>(M) * (K / 16);
    const int blocks_q = static_cast<int>((total_g + 255) / 256);
    quantize_nvfp4_g16_kernel<<<blocks_q, 256>>>(d_in, d_packed, d_scales, M, K, inv_scale_2);
    AB_CUDA_CHECK(cudaGetLastError());

    out_packed.resize(packed_bytes);
    out_scales_e4m3.resize(scale_bytes);
    AB_CUDA_CHECK(cudaMemcpy(out_packed.data(), d_packed, packed_bytes, cudaMemcpyDeviceToHost));
    AB_CUDA_CHECK(cudaMemcpy(out_scales_e4m3.data(), d_scales, scale_bytes, cudaMemcpyDeviceToHost));
  } catch (...) {
    cudaFree(d_in);
    cudaFree(d_packed);
    cudaFree(d_scales);
    cudaFree(d_amax);
    throw;
  }

  cudaFree(d_in);
  cudaFree(d_packed);
  cudaFree(d_scales);
  cudaFree(d_amax);
}

std::vector<float> dequantize_nvfp4_cpu(const uint8_t* packed, const uint8_t* scales_e4m3,
                                        float scale_2, int M, int K) {
  std::vector<float> out(static_cast<std::size_t>(M) * K);
  const int g_per_row = K / 16;
  for (int r = 0; r < M; ++r) {
    for (int g = 0; g < g_per_row; ++g) {
      const float s = fp8_e4m3_to_f32_cpu(scales_e4m3[static_cast<std::size_t>(r) * g_per_row + g]) *
                      scale_2;
      const uint8_t* p = packed + static_cast<std::size_t>(r) * (K / 2) + g * 8;
      float* dst = out.data() + static_cast<std::size_t>(r) * K + g * 16;
      for (int i = 0; i < 8; ++i) {
        dst[2 * i] = e2m1_decode(p[i] & 0xFu) * s;
        dst[2 * i + 1] = e2m1_decode((p[i] >> 4) & 0xFu) * s;
      }
    }
  }
  return out;
}

Nvfp4PackStats pack_bf16_tensors_to_nvfp4(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& out_path,
    int device_id,
    const std::function<bool(const std::string&)>& tensor_predicate,
    const PackProgressCb& progress_cb,
    std::atomic<bool>& cancel) {
  auto dir = SafetensorsDir::open(model_dir);
  std::vector<std::string> targets;
  for (const auto& name : dir.tensor_names()) {
    const auto* t = dir.find(name);
    if (!t || t->dtype != "BF16" || t->shape.size() != 2) continue;
    if (t->shape[1] % 16 != 0) continue;
    if (tensor_predicate && !tensor_predicate(name)) continue;
    targets.push_back(name);
  }
  if (targets.empty()) {
    throw std::runtime_error("No matching BF16 2D routed-expert tensors found in " +
                             model_dir.string() + " (refusing to write empty NVFP4 pack)");
  }

  SafetensorsWriter writer;
  writer.set_metadata("format", "autobrane_nvfp4_g16_v1");
  writer.set_metadata("group_size", "16");

  Nvfp4PackStats stats;
  const int total = static_cast<int>(targets.size());
  for (int idx = 0; idx < total; ++idx) {
    if (cancel.load()) throw std::runtime_error("NVFP4 packing cancelled");
    const auto& name = targets[idx];
    const auto& t = dir.require(name);
    const int M = static_cast<int>(t.shape[0]);
    const int K = static_cast<int>(t.shape[1]);

    std::vector<uint8_t> packed, scales;
    float scale_2 = 1.0f;
    quantize_bf16_matrix_to_nvfp4_gpu(reinterpret_cast<const uint16_t*>(t.ptr), M, K, device_id,
                                      packed, scales, scale_2);

    // Strip trailing ".weight" if present to form standard ModelOpt NVFP4 triplet names
    std::string stem = name;
    if (stem.size() > 7 && stem.substr(stem.size() - 7) == ".weight") {
      stem.resize(stem.size() - 7);
    }
    stats.input_bytes += t.byte_size;
    stats.output_bytes += packed.size() + scales.size() + sizeof(float);
    stats.tensors_packed++;

    std::vector<uint8_t> s2_bytes(sizeof(float));
    std::memcpy(s2_bytes.data(), &scale_2, sizeof(float));

    writer.add_tensor_owned(stem + ".weight", "U8", {M, K / 2}, std::move(packed));
    writer.add_tensor_owned(stem + ".weight_scale", "F8_E4M3", {M, K / 16}, std::move(scales));
    writer.add_tensor_owned(stem + ".weight_scale_2", "F32", {1}, std::move(s2_bytes));

    if (progress_cb) progress_cb(idx + 1, total, name);
  }

  writer.write_atomic(out_path);

  // Write companion pack manifest atomically
  const auto manifest_path = out_path.parent_path() / "pack_manifest.json";
  nlohmann::json mj = {
      {"format", "autobrane_nvfp4_g16_v1"},
      {"pack_file", out_path.filename().string()},
      {"tensors_packed", stats.tensors_packed},
      {"input_bytes", stats.input_bytes},
      {"output_bytes", stats.output_bytes},
  };
  const auto tmp = manifest_path.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::trunc);
    ofs << mj.dump(2) << "\n";
  }
  std::filesystem::rename(tmp, manifest_path);
  return stats;
}

}  // namespace autobrane
