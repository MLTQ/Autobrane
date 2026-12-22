#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace autobrane {

struct HfRepoFile {
  std::string path;
  std::size_t size_bytes = 0;
  std::string sha256;
};

struct SetupPrepareReq {
  std::string model_key;            // e.g. "cascade"
  std::string hf_repo_id;           // e.g. "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
  std::filesystem::path target_dir; // Where weights + companion pack are stored
  bool download_from_hf = true;
  bool build_nvfp4_pack = true;     // Pack routed experts BF16 -> NVFP4 on GPU for resident execution
  bool keep_bf16_shards = true;     // Keep stock shards (false reclaims disk after packing)
  bool is_lora_adapter = false;     // True when downloading a PEFT LoRA adapter repo
  int primary_gpu = -1;
  std::string hf_token;             // Optional; falls back to HF_TOKEN env or ~/.cache/huggingface/token
  std::function<void(const std::filesystem::path&)> on_complete;  // Optional completion callback
};

struct SetupJobStatus {
  std::string job_id;
  std::string model_key;
  std::string state = "pending";    // "pending" | "downloading" | "packing" | "done" | "error" | "cancelled"
  double progress = 0.0;            // 0.0 .. 1.0
  std::string stage;
  std::size_t bytes_done = 0;
  std::size_t bytes_total = 0;
  int tensors_packed = 0;
  int tensors_total = 0;
  std::filesystem::path output_dir;
  std::filesystem::path expert_pack_path;
  std::string error;
};

}  // namespace autobrane
