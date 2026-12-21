#pragma once

#include <cstddef>
#include <string>

#include "mask/config.h"

namespace mask {

struct MemoryBudget {
  std::size_t text_weights_gpu_bytes = 0;
  std::size_t embed_bytes = 0;
  bool embed_on_cpu = true;
  std::size_t vision_weights_bytes = 0;
  bool vision_on_gpu = false;
  std::size_t assistant_weights_bytes = 0;
  bool assistant_on_gpu = false;

  std::size_t swa_kv_bytes = 0;         // Fixed 39 layers * 2048 * BF16
  std::size_t global_kv_bytes = 0;      // 13 layers * max_ctx * kv_mode
  std::size_t dflash_kv_bytes = 0;      // 5 layers * 2048 * 8 KV heads * BF16
  std::size_t scratch_workspace_bytes = 0;

  std::size_t total_gpu_bytes = 0;
  std::size_t total_host_bytes = 0;

  std::size_t max_ctx = 0;
  KvCacheMode kv_mode = KvCacheMode::Q4_GS32_ZPF16;
};

struct BudgetOptions {
  std::size_t max_ctx = 131072;
  KvCacheMode kv_mode = KvCacheMode::Q4_GS32_ZPF16;
  bool embed_on_cpu = true;
  bool load_vision = true;
  bool load_assistant = true;
};

MemoryBudget estimate_memory_budget(const CheckpointManifest& manifest, const BudgetOptions& opts);
std::string format_memory_budget(const CheckpointManifest& manifest, const MemoryBudget& b);

}  // namespace mask
