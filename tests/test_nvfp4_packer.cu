#undef NDEBUG
#include "autobrane/hardware.h"
#include "core/safetensors.h"
#include "setup/nvfp4_packer.h"

#include <cuda_bf16.h>

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

using namespace autobrane;

int main() {
  const auto hw = probe_hardware();
  assert(hw.has_primary_gpu());

  const int M = 128, K = 256;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.25f);

  std::vector<float> ref(M * K);
  std::vector<uint16_t> bf16(M * K);
  for (int i = 0; i < M * K; ++i) {
    ref[i] = nd(rng);
    const __nv_bfloat16 b = __float2bfloat16(ref[i]);
    std::memcpy(&bf16[i], &b, 2);
    ref[i] = __bfloat162float(b);
  }

  std::vector<uint8_t> packed, scales;
  float scale_2 = 0.0f;
  quantize_bf16_matrix_to_nvfp4_gpu(bf16.data(), M, K, hw.primary_device, packed, scales, scale_2);
  assert(packed.size() == static_cast<std::size_t>(M * K / 2));
  assert(scales.size() == static_cast<std::size_t>(M * K / 16));
  assert(scale_2 > 0.0f);

  const auto deq = dequantize_nvfp4_cpu(packed.data(), scales.data(), scale_2, M, K);
  double sig2 = 0.0, err2 = 0.0;
  for (int i = 0; i < M * K; ++i) {
    sig2 += static_cast<double>(ref[i]) * ref[i];
    const double d = static_cast<double>(ref[i]) - deq[i];
    err2 += d * d;
  }
  const double snr_db = 10.0 * std::log10(sig2 / std::max(err2, 1e-12));
  std::cout << "[PASS] nvfp4_gpu_quant SNR = " << snr_db << " dB\n";
  assert(snr_db > 13.0);

  // Full directory pack test
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_nvfp4";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);
  {
    SafetensorsWriter w;
    w.add_tensor("backbone.layers.1.mixer.experts.0.up_proj.weight", "BF16", {M, K},
                 std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bf16.data()),
                                          bf16.size() * 2));
    w.write_atomic(tmp / "model.safetensors");
  }
  std::atomic<bool> cancel{false};
  const auto stats = pack_bf16_tensors_to_nvfp4(
      tmp, tmp / "experts_nvfp4.safetensors", hw.primary_device,
      [](const std::string& n) { return n.find(".experts.") != std::string::npos; }, nullptr, cancel);
  assert(stats.tensors_packed == 1);
  auto sf = SafetensorsFile::open(tmp / "experts_nvfp4.safetensors");
  assert(sf.find("backbone.layers.1.mixer.experts.0.up_proj.weight") != nullptr);
  assert(sf.find("backbone.layers.1.mixer.experts.0.up_proj.weight_scale") != nullptr);
  assert(sf.find("backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2") != nullptr);
  std::filesystem::remove_all(tmp);
  std::cout << "ALL NVFP4 PACKER TESTS PASSED\n";
  return 0;
}
