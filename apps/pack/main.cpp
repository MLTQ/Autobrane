#include "autobrane/hardware.h"
#include "setup/hf_downloader.h"
#include "setup/nvfp4_packer.h"

#include <atomic>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  std::string repo_id = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B";
  std::filesystem::path target_dir;
  bool download = true;
  bool pack_nvfp4 = true;
  int device_id = -1;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--repo" && i + 1 < argc) repo_id = argv[++i];
    else if (a == "--dir" && i + 1 < argc) target_dir = argv[++i];
    else if (a == "--no-download") download = false;
    else if (a == "--no-pack") pack_nvfp4 = false;
    else if (a == "--device" && i + 1 < argc) device_id = std::stoi(argv[++i]);
    else if (a == "--help" || a == "-h") {
      std::cout << "Usage: autobrane-pack --dir <out_dir> [--repo org/name] [--no-download] [--no-pack] [--device N]\n";
      return 0;
    }
  }

  if (target_dir.empty()) {
    std::cerr << "Error: --dir <out_dir> is required\n";
    return 1;
  }

  try {
    const auto hw = autobrane::probe_hardware(device_id);
    const int dev = device_id >= 0 ? device_id : hw.primary_device;
    std::atomic<bool> cancel{false};

    if (download) {
      std::cout << "[autobrane-pack] Downloading " << repo_id << " -> " << target_dir << "\n";
      autobrane::HfDownloader dl;
      dl.download_model_repo(
          repo_id, target_dir,
          [](const std::string& fn, std::size_t done, std::size_t tot) {
            const double pct = tot > 0 ? (100.0 * static_cast<double>(done) / tot) : 0.0;
            std::cout << "\r  " << fn << " : " << (done / (1024 * 1024)) << " / "
                      << (tot / (1024 * 1024)) << " MiB (" << static_cast<int>(pct) << "%)   "
                      << std::flush;
          },
          cancel);
      std::cout << "\n";
    }

    if (pack_nvfp4) {
      const auto out_pack = target_dir / "experts_nvfp4.safetensors";
      std::cout << "[autobrane-pack] Quantizing routed experts BF16 -> NVFP4 on GPU " << dev << "...\n";
      auto pred = [](const std::string& name) {
        return name.find(".experts.") != std::string::npos &&
               name.find("shared_experts") == std::string::npos &&
               name.find(".weight") != std::string::npos;
      };
      const auto stats = autobrane::pack_bf16_tensors_to_nvfp4(
          target_dir, out_pack, dev, pred,
          [](int done, int tot, const std::string&) {
            if (done == tot || done % 64 == 0) {
              std::cout << "\r  Packed " << done << " / " << tot << " expert tensors   " << std::flush;
            }
          },
          cancel);
      std::cout << "\n[autobrane-pack] Done: " << stats.tensors_packed << " tensors ("
                << (stats.input_bytes / (1024ULL * 1024ULL)) << " MiB -> "
                << (stats.output_bytes / (1024ULL * 1024ULL)) << " MiB) -> " << out_pack << "\n";
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[autobrane-pack] Error: " << ex.what() << "\n";
    return 1;
  }
}
