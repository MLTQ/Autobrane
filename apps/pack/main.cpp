#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/lora.h"
#include "autobrane/xenobrane.h"
#include "core/npz_io.h"
#include "interp/space_builder.h"
#include "interp/xenobrane_engine.h"
#include "setup/hf_downloader.h"
#include "setup/nvfp4_packer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string slugify_label(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (std::isalnum(c)) out.push_back(static_cast<char>(std::tolower(c)));
    else if (c == ' ' || c == '-' || c == '_') {
      if (!out.empty() && out.back() != '_') out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out.empty() ? "strand" : out;
}

std::string strand_color_hex(int idx, const std::string& label) {
  std::string low = slugify_label(label);
  if (low == "trunk") return "#94A3B8";
  if (low == "mix" || low == "choir") return "#C084FC";
  static const char* kPal[] = {
      "#38BDF8", "#F472B6", "#FBBF24", "#34D399", "#A78BFA",
      "#FB923C", "#2DD4BF", "#F87171", "#E879F9", "#60A5FA",
      "#4ADE80", "#FACC15", "#FB7185", "#22D3EE", "#818CF8", "#A3E635",
  };
  return kPal[idx % 16];
}

}  // namespace

int main(int argc, char** argv) {
  std::string repo_id = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B";
  bool repo_explicit = false;
  std::filesystem::path target_dir;
  std::filesystem::path space_out;
  std::filesystem::path split_npz;
  std::filesystem::path probe_json;
  std::filesystem::path bundle_out;
  std::filesystem::path packs_out_dir;
  std::string bundle_id = "choir_strands_xeno";
  std::string bundle_name = "Choir Strands Xenobrane";
  std::string prefix = "choir-1.15b";
  int k_dim = 256;
  int max_concepts = 0;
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
    else if (a == "--split-strands-npz" && i + 1 < argc) split_npz = argv[++i];
    else if (a == "--probe" && i + 1 < argc) probe_json = argv[++i];
    else if (a == "--bundle-out" && i + 1 < argc) bundle_out = argv[++i];
    else if (a == "--out-dir" && i + 1 < argc) packs_out_dir = argv[++i];
    else if (a == "--bundle-id" && i + 1 < argc) bundle_id = argv[++i];
    else if (a == "--bundle-name" && i + 1 < argc) bundle_name = argv[++i];
    else if (a == "--prefix" && i + 1 < argc) prefix = argv[++i];
    else if (a == "--k-dim" && i + 1 < argc) k_dim = std::stoi(argv[++i]);
    else if (a == "--max-concepts" && i + 1 < argc) max_concepts = std::stoi(argv[++i]);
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
                << "  autobrane-pack --build-space --dir <model_dir> --out <space.bin> [--epochs 120] [--device N]\n"
                << "  autobrane-pack --split-strands-npz <cache.npz> --probe <probe.json> [--bundle-out <x.xbrn2>] [--out-dir <dir>] [--k-dim 256] [--device N]\n";
      return 0;
    }
  }

  if (!split_npz.empty()) {
    try {
      if (probe_json.empty()) {
        throw std::runtime_error("--split-strands-npz requires --probe <probe.json>");
      }
      const auto hw = autobrane::probe_hardware(device_id);
      const int dev = (device_id >= 0) ? device_id : std::max(0, hw.primary_device);
      std::cout << "[autobrane-pack] Loading cached strand NPZ: " << split_npz << " (GPU " << dev << ")\n";
      auto npz = autobrane::load_npz(split_npz);
      const auto& arr = npz.count("H_layers") ? npz.at("H_layers") : npz.at("H_depths");
      if (arr.shape.size() != 3) {
        throw std::runtime_error("Expected 3D [T, C, H] tensor in NPZ");
      }
      const int T = static_cast<int>(arr.shape[0]);
      const int C_full = static_cast<int>(arr.shape[1]);
      const int H = static_cast<int>(arr.shape[2]);
      const int C = (max_concepts > 0) ? std::min(C_full, max_concepts) : C_full;

      std::vector<std::string> labels;
      if (npz.count("layers")) labels = npz.at("layers").to_strings();
      else if (npz.count("depths")) labels = npz.at("depths").to_strings();
      while (static_cast<int>(labels.size()) < T) {
        labels.push_back("Sheet " + std::to_string(labels.size()));
      }

      std::vector<autobrane::DomainMeta> domains;
      std::vector<autobrane::ConceptMeta> concepts;
      autobrane::load_probe_bank_json(probe_json, C, domains, concepts);
      const int C_use = std::min<int>(C, static_cast<int>(concepts.size()));
      const auto full_f32 = arr.to_f32();

      std::vector<autobrane::ModelConceptActivations> members;
      members.reserve(static_cast<std::size_t>(T));
      int strand_color_idx = 0;
      for (int t = 0; t < T; ++t) {
        autobrane::ModelConceptActivations ma;
        const std::string slug = slugify_label(labels[static_cast<std::size_t>(t)]);
        ma.model_id = slugify_label(prefix) + "_" + slug;
        ma.display_name = labels[static_cast<std::size_t>(t)];
        const bool is_special = (slug == "trunk" || slug == "mix" || slug == "choir");
        ma.theme_hex = strand_color_hex(is_special ? 0 : strand_color_idx++, ma.display_name);
        ma.hidden_dim = H;
        ma.tap_blocks = {0};
        ma.tap_labels = {ma.display_name};
        ma.h_layers.resize(static_cast<std::size_t>(C_use) * H);
        std::copy_n(full_f32.data() + static_cast<std::size_t>(t) * C_full * H,
                    static_cast<std::size_t>(C_use) * H, ma.h_layers.data());
        members.push_back(std::move(ma));
      }

      const int resolved_k = autobrane::XenobraneMath::resolve_k_dim(k_dim, C_use);
      std::cout << "[autobrane-pack] Building " << T << "-peer Cross-Strand Xenobrane ("
                << C_use << " concepts, H=" << H << ", K=" << resolved_k << "D)...\n";
      autobrane::XenobraneMath math(dev);
      auto bundle = math.build_consensus(
          bundle_id, bundle_name, probe_json.filename().string(),
          domains, concepts, members, resolved_k, 10,
          [](double frac, const std::string& stg) {
            std::cout << "\r  [" << std::setw(3) << static_cast<int>(frac * 100.0) << "%] "
                      << stg << "                 " << std::flush;
          });
      std::cout << "\n";

      if (!bundle_out.empty()) {
        std::filesystem::create_directories(bundle_out.parent_path());
        autobrane::save_xbrn_v2(bundle, bundle_out);
        std::cout << "[autobrane-pack] Saved XBRN v2 bundle -> " << bundle_out << "\n";
      }

      if (!packs_out_dir.empty()) {
        std::filesystem::create_directories(packs_out_dir);
        for (int m = 0; m < static_cast<int>(bundle.members.size()); ++m) {
          auto v1 = autobrane::XenobraneMath::extract_v1_pack(bundle, m);
          v1.fam_tag = bundle.members[static_cast<std::size_t>(m)].display_name +
                       " · FHK-" + std::to_string(C_use);
          v1.mode = "Live Plato's Key";
          const std::string slug = slugify_label(bundle.members[static_cast<std::size_t>(m)].display_name);
          const auto v1_path = packs_out_dir / (prefix + "-" + slug + "-fhk-" +
                                                std::to_string(C_use) + "-" +
                                                std::to_string(resolved_k) + "d-autobrane.bin");
          autobrane::save_xbrn_v1(v1, v1_path);
        }
        std::cout << "[autobrane-pack] Saved " << bundle.members.size()
                  << " standalone per-strand XBRN v1 packs -> " << packs_out_dir << "\n";
      }

      std::cout << "\n=== Cross-Strand Geometry Summary (K=" << resolved_k
                << "D, Layout 15-NN Fid=" << std::fixed << std::setprecision(4)
                << bundle.mean_layout_fidelity << ") ===\n";
      std::cout << std::left << std::setw(14) << "Member"
                << std::right << std::setw(10) << "Cons.CKA"
                << std::setw(10) << "LOFO.MNN"
                << std::setw(10) << "VarCap"
                << std::setw(10) << "eRank" << "\n";
      for (const auto& mem : bundle.members) {
        std::cout << std::left << std::setw(14) << mem.display_name
                  << std::right << std::setw(10) << mem.consensus_cka
                  << std::setw(10) << mem.lofo_mnn25
                  << std::setw(10) << mem.variance_captured
                  << std::setw(10) << std::setprecision(1) << mem.effective_rank
                  << std::setprecision(4) << "\n";
      }

      const int M = static_cast<int>(bundle.members.size());
      std::cout << "\n=== Pairwise Linear CKA (" << M << "x" << M << ") ===\n";
      std::cout << std::left << std::setw(12) << "";
      for (int j = 0; j < M; ++j) {
        std::cout << std::right << std::setw(7) << bundle.members[j].display_name.substr(0, 6);
      }
      std::cout << "\n";
      for (int i = 0; i < M; ++i) {
        std::cout << std::left << std::setw(12) << bundle.members[i].display_name.substr(0, 11);
        for (int j = 0; j < M; ++j) {
          std::cout << std::right << std::setw(7) << std::fixed << std::setprecision(3)
                    << bundle.cka_matrix[static_cast<std::size_t>(i) * M + j];
        }
        std::cout << "\n";
      }

      std::cout << "\n=== Pairwise Mutual-25NN (" << M << "x" << M << ") ===\n";
      std::cout << std::left << std::setw(12) << "";
      for (int j = 0; j < M; ++j) {
        std::cout << std::right << std::setw(7) << bundle.members[j].display_name.substr(0, 6);
      }
      std::cout << "\n";
      for (int i = 0; i < M; ++i) {
        std::cout << std::left << std::setw(12) << bundle.members[i].display_name.substr(0, 11);
        for (int j = 0; j < M; ++j) {
          std::cout << std::right << std::setw(7) << std::fixed << std::setprecision(3)
                    << bundle.mnn25_matrix[static_cast<std::size_t>(i) * M + j];
        }
        std::cout << "\n";
      }
      return 0;
    } catch (const std::exception& ex) {
      std::cerr << "[autobrane-pack] Error: " << ex.what() << "\n";
      return 1;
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
