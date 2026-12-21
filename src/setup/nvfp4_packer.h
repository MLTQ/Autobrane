#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

namespace autobrane {

struct Nvfp4PackStats {
  int tensors_packed = 0;
  std::size_t input_bytes = 0;
  std::size_t output_bytes = 0;
  double mean_snr_db = 0.0;
};

using PackProgressCb = std::function<void(int done, int total, const std::string& tensor_name)>;

// Native GPU BF16 -> NVFP4 (group-16 E2M1 + FP8 E4M3 scale + FP32 scale_2) streaming quantizer.
// Matches ModelOpt/NVIDIA NVFP4 layout:
//   <name>.weight          U8 [M, K/2]  (low nibble = even col, high nibble = odd col)
//   <name>.weight_scale    F8_E4M3 [M, K/16]
//   <name>.weight_scale_2  F32 [1]      (= global_amax / (6.0 * 448.0))
// Only tensors matching `tensor_predicate` (e.g. routed MoE expert weights) are quantized into `out_path`.
Nvfp4PackStats pack_bf16_tensors_to_nvfp4(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& out_path,
    int device_id,
    const std::function<bool(const std::string&)>& tensor_predicate,
    const PackProgressCb& progress_cb,
    std::atomic<bool>& cancel);

// Direct GPU helper for unit tests & in-memory load-time quantization (BF16 [M, K] -> NVFP4).
void quantize_bf16_matrix_to_nvfp4_gpu(const uint16_t* h_bf16, int M, int K, int device_id,
                                       std::vector<uint8_t>& out_packed,
                                       std::vector<uint8_t>& out_scales_e4m3,
                                       float& out_scale_2);

// CPU reference dequantizer for NVFP4 (group-16 E2M1 + FP8 E4M3 + FP32 scale_2) for oracle testing.
std::vector<float> dequantize_nvfp4_cpu(const uint8_t* packed, const uint8_t* scales_e4m3,
                                        float scale_2, int M, int K);

}  // namespace autobrane
