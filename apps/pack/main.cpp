#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/lora.h"
#include "interp/space_builder.h"
#include "setup/hf_downloader.h"
#include "setup/nvfp4_packer.h"

#include <atomic>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  std::string repo_id = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B";
  bool repo_explicit = false;
  std::filesystem::path target_dir;
  std::filesystem::path space_out;
  bool build_space = false;
  bool lora_mode = false;
  bool download = true;
  bool pack_nvfp4 = true;
  int device_id = -1;
  int umap_epochs = 120;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--repo" && i + 1 < argc) { repo_id = argv[++i]; repo_explicit = true; }
    else if (a == "--dir" && i + 1 < argc) target_dir = argv[++i];
    else if (a == "--build-space") build_space = true;
    else if (a == "--lora") { lora_mode = true; pack_nvfp4 = false; }
    else if (a == "--out" && i + 1 < argc) space_out = argv[++i];
    else if (a == "--epochs" && i + 1 < argc) umap_epochs = std::stoi(argv[++i]);
    else if (a == "--no-download") download = false;
    else if (a == "--no-pack") pack_nvfp4 = false;
    else if (a == "--device" && i + 1 < argc) device_id = std::stoi(argv[++i]);
    else if (a == "--help" || a == "-h") {
      std::cout << "Usage:\n"
                << "  autobrane-pack --dir <out_dir> [--repo org/name] [--no-download] [--no-pack] [--device N]\n"
                << "  autobrane-pack --lora --repo <org/lora-repo> [--dir <out_dir>]\n"
                << "  autobrane-pack --build-space --dir <model_dir> --out <space.bin> [--epochs 120] [--device N]\n";
      return 0;
    }
  }

  if (lora_mode && download && !repo_explicit) {
    std::cerr << "Error: --lora requires --repo <org/lora-repo> (or pass --no-download --dir <local_dir>)\n";
    return 1;
  }

  if (lora_mode && target_dir.empty()) {
    std::string slug = repo_id;
    if (const auto slash = slug.rfind('/'); slash != std::string::npos) {
      slug = slug.substr(slash + 1);
    }
    const auto cfg = autobrane::load_or_create_config();
    target_dir = (cfg.lora_dir.empty() ? (cfg.data_dir / "loras") : cfg.lora_dir) / slug;
  }

  if (target_dir.empty()) {
    std::cerr << "Error: --dir <model_dir> is required\n";
    return 1;
  }

  try {
    std::atomic<bool> cancel{false};

    if (build_space) {
      if (space_out.empty()) space_out = target_dir / "space.bin";
      autobrane::SpaceBuildConfig sc;
      sc.model_dir = target_dir;
      sc.output_path = space_out;
      sc.device_id = device_id;
      sc.umap_epochs = umap_epochs;
      std::cout << "[autobrane-pack] Building native SSPC v1 vocabulary space from " << target_dir
                << " -> " << space_out << "\n";
      const auto st = autobrane::build_space_pack(
          sc,
          [](double prog, const std::string& stage) {
            std::cout << "\r  [" << std::setw(3) << static_cast<int>(prog * 100.0) << "%] " << stage
                      << "            " << std::flush;
          },
          &cancel);
      std::cout << "\n[autobrane-pack] Space pack ready: " << st.vocab_size << " tokens (H="
                << st.hidden_dim << ", PCA=" << st.pca_dim << ", regions=" << st.num_regions
                << ", " << (st.used_gpu ? "GPU" : "CPU") << ", " << std::fixed
                << std::setprecision(1) << (st.elapsed_ms / 1000.0) << "s) -> " << st.output_path
                << "\n";
      return 0;
    }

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

    if (lora_mode) {
      const auto desc = autobrane::inspect_lora_adapter(target_dir);
      std::cout << "[autobrane-pack] LoRA ready: " << desc.name
                << " (family=" << (desc.model_family.empty() ? "unknown" : desc.model_family)
                << ", base=" << (desc.base_model.empty() ? "unspecified" : desc.base_model)
                << ", r=" << desc.rank << ", alpha=" << desc.alpha
                << ", tensors=" << desc.num_tensors
                << ", moe=" << (desc.has_moe_adapters ? "yes" : "no")
                << ", size=" << (desc.file_bytes / (1024ULL * 1024ULL)) << " MiB) -> "
                << target_dir << "\n";
      return 0;
    }

    if (pack_nvfp4) {
      const auto hw = autobrane::probe_hardware(device_id);
      const int dev = device_id >= 0 ? device_id : hw.primary_device;
      if (dev < 0) {
        throw std::runtime_error("No CUDA GPU available for NVFP4 expert packing");
      }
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
