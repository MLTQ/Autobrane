#pragma once

#include <cstddef>
#include <string>

#include "whalord/config.h"

namespace whalord {

struct HardwareBudget {
  std::size_t vram_total_bytes = 24ULL * 1024 * 1024 * 1024;
  std::size_t ram_total_bytes = 55ULL * 1024 * 1024 * 1024;
  std::size_t max_ctx = 65536;
  bool use_dspark = true;
  bool use_compact_spine = true;
  bool engram_fp4 = true;
  std::size_t hot_mxfp4_count = 512;  // Number of hottest experts promoted to pinned L1 MXFP4
};

struct BudgetReport {
  std::size_t vram_spine_bytes = 0;
  std::size_t vram_kv_bytes = 0;
  std::size_t vram_dspark_bytes = 0;
  std::size_t vram_workspace_bytes = 0;
  std::size_t vram_l1_budget_bytes = 0;
  std::size_t vram_l1_hot_mxfp4_bytes = 0;
  std::size_t vram_l1_cold_rtr_bytes = 0;
  std::size_t l1_hot_mxfp4_experts = 0;
  std::size_t l1_cold_rtr_experts = 0;

  std::size_t ram_embed_bytes = 0;
  std::size_t ram_l2_budget_bytes = 0;
  std::size_t l2_rtr_experts = 0;

  std::size_t disk_backbone_bytes = 0;
  std::size_t disk_engram_bytes = 0;
  std::size_t disk_dspark_bytes = 0;
  std::size_t disk_hot_mxfp4_overlay_bytes = 0;
  std::size_t disk_total_bytes = 0;

  double avg_rtr_expert_mb = 0.0;
  double total_cached_fraction = 0.0;
};

BudgetReport estimate_budget(const ManifestInfo& manifest, const HardwareBudget& hw);
std::string format_budget_report(const BudgetReport& r, const HardwareBudget& hw);

}  // namespace whalord
