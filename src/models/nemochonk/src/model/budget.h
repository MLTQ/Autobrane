#pragma once

#include <cstddef>
#include <string>

#include "lechaton/config.h"

namespace lechaton {

struct HardwareBudget {
  std::size_t vram_total_bytes = 24ULL * 1024 * 1024 * 1024;
  std::size_t vram_display_guard_bytes = 1536ULL * 1024 * 1024;  // Preserve >= 1.5 GiB free VRAM
  std::size_t sidecar_vram_bytes = 0;                             // e.g. 8 GiB sidecar GPU
  std::size_t ram_total_bytes = 54ULL * 1024 * 1024 * 1024;
  std::size_t ram_os_guard_bytes = 10ULL * 1024 * 1024 * 1024;    // Preserve >= 10 GiB unpinned RAM
  std::size_t max_ctx = 1048576;
  bool spine_fp8 = true;     // Online quantize BF16 spine linears using checkpoint qscale_weight
  bool fp8_kv = true;        // Native 528-byte FP8 Sparse MQA KV + 132-byte FP8 indexer K
  bool embed_on_cpu = true;  // Pin 1.61 GB tok_embeddings in host RAM (0 GB VRAM)
  bool use_mtp = true;       // Load 1-layer native 3-step MTP drafter
  bool use_vision = false;   // Load 30-layer Pixtral vision encoder (~3.34 GB)
  bool kv_on_sidecar = false;
};

struct BudgetReport {
  std::size_t vram_spine_bytes = 0;
  std::size_t vram_embed_bytes = 0;
  std::size_t vram_lm_head_bytes = 0;
  std::size_t vram_gdp_state_bytes = 0;
  std::size_t vram_dsa_kv_bytes = 0;
  std::size_t vram_mtp_spine_bytes = 0;
  std::size_t vram_vision_bytes = 0;
  std::size_t vram_workspace_bytes = 0;
  std::size_t vram_l1_budget_bytes = 0;
  std::size_t l1_experts = 0;

  std::size_t sidecar_kv_bytes = 0;
  std::size_t sidecar_l1b_bytes = 0;
  std::size_t sidecar_l1b_experts = 0;

  std::size_t ram_embed_bytes = 0;
  std::size_t ram_l2_budget_bytes = 0;
  std::size_t l2_experts = 0;

  std::size_t total_routed_experts = 0;
  std::size_t expert_mxfp4_bytes = 0;
  std::size_t disk_total_bytes = 0;
  double total_cached_fraction = 0.0;
};

BudgetReport estimate_budget(const CheckpointManifest& manifest, const HardwareBudget& hw);
std::string format_budget_report(const BudgetReport& r, const CheckpointManifest& manifest,
                                 const HardwareBudget& hw);

}  // namespace lechaton
