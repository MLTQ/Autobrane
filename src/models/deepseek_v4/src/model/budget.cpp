#include "model/budget.h"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace whalord {

BudgetReport estimate_budget(const ManifestInfo& manifest, const HardwareBudget& hw) {
  BudgetReport r;
  const auto& cfg = manifest.config;
  const std::size_t total_experts =
      static_cast<std::size_t>(cfg.n_layers) * static_cast<std::size_t>(cfg.n_routed_experts);

  // 1. Spine + embed
  r.vram_spine_bytes = hw.use_compact_spine ? 4460687648ULL : 8523682936ULL;
  r.ram_embed_bytes = static_cast<std::size_t>(cfg.vocab_size) * static_cast<std::size_t>(cfg.dim) * 2ULL;

  // 2. DeepSeek-V4.1 latent KV cache (tiny! 4 compressed source layers + sliding window=128)
  // Window KV: 40 layers * 128 * 512 * 2B (BF16/FP8 padded) ~= 5.2 MB
  const std::size_t win_kv =
      static_cast<std::size_t>(cfg.n_layers) * static_cast<std::size_t>(cfg.window_size) *
      static_cast<std::size_t>(cfg.head_dim) * 2ULL;
  // Compressed KV: layers 2,8,14 have ratio=2, layer 20 has ratio=1; head_dim=512 FP8/BF16 + index_k (128)
  std::size_t comp_kv = 0;
  for (int lid : cfg.kv_source_layer_ids) {
    const int ratio = (lid < static_cast<int>(cfg.compress_ratios.size()) && cfg.compress_ratios[lid] > 0)
                          ? cfg.compress_ratios[lid]
                          : 1;
    const std::size_t slots = hw.max_ctx / static_cast<std::size_t>(ratio);
    comp_kv += slots * static_cast<std::size_t>(cfg.head_dim + cfg.index_head_dim) * 2ULL;
  }
  r.vram_kv_bytes = win_kv + comp_kv;
  r.vram_dspark_bytes = hw.use_dspark ? 4118604992ULL : 0ULL;
  r.vram_workspace_bytes = 1280ULL * 1024ULL * 1024ULL;  // activations, CUDA context, staging buffers

  const std::size_t fixed_vram = r.vram_spine_bytes + r.vram_kv_bytes + r.vram_dspark_bytes + r.vram_workspace_bytes;
  // Leave ~1 GiB safety margin for display/desktop compositor on the primary GPU.
  const std::size_t usable_vram = (hw.vram_total_bytes > (1024ULL << 20)) ? (hw.vram_total_bytes - (1024ULL << 20)) : 0;
  r.vram_l1_budget_bytes = (usable_vram > fixed_vram) ? (usable_vram - fixed_vram) : 0;

  // Compute average cold RTR expert size from manifest (or Tier 5 default 11.245 MB)
  std::size_t sum_rtr_bytes = 0;
  std::size_t count_rtr = 0;
  std::size_t manifest_mxfp4_pinned = 0;
  for (const auto& e : manifest.experts) {
    if (e.rate == WeightRate::MXFP4) {
      if (e.pin_l1()) ++manifest_mxfp4_pinned;
    } else if (e.byte_size > 0) {
      sum_rtr_bytes += e.byte_size;
      ++count_rtr;
    }
  }
  const double avg_rtr_bytes = count_rtr ? (static_cast<double>(sum_rtr_bytes) / static_cast<double>(count_rtr))
                                         : 11244544.0;
  r.avg_rtr_expert_mb = avg_rtr_bytes / 1e6;

  const std::size_t mxfp4_stride = compute_expert_layout(
      WeightRate::MXFP4, static_cast<std::size_t>(cfg.dim), static_cast<std::size_t>(cfg.moe_inter_dim)).total_bytes;

  const std::size_t desired_hot = manifest_mxfp4_pinned > 0 ? manifest_mxfp4_pinned : hw.hot_mxfp4_count;
  const std::size_t max_hot_fit = r.vram_l1_budget_bytes / mxfp4_stride;
  r.l1_hot_mxfp4_experts = std::min(desired_hot, max_hot_fit);
  r.vram_l1_hot_mxfp4_bytes = r.l1_hot_mxfp4_experts * mxfp4_stride;
  r.vram_l1_cold_rtr_bytes = r.vram_l1_budget_bytes - r.vram_l1_hot_mxfp4_bytes;
  r.l1_cold_rtr_experts = static_cast<std::size_t>(static_cast<double>(r.vram_l1_cold_rtr_bytes) / avg_rtr_bytes);

  // Host RAM: reserve ~12 GiB for OS + desktop + mmap page buffers + embed.bin
  const std::size_t ram_reserve = 12ULL * 1024 * 1024 * 1024 + r.ram_embed_bytes;
  r.ram_l2_budget_bytes = (hw.ram_total_bytes > ram_reserve) ? (hw.ram_total_bytes - ram_reserve) : 0;
  r.l2_rtr_experts = static_cast<std::size_t>(static_cast<double>(r.ram_l2_budget_bytes) / avg_rtr_bytes);

  const std::size_t cached_total = std::min(total_experts, r.l1_hot_mxfp4_experts + r.l1_cold_rtr_experts + r.l2_rtr_experts);
  r.total_cached_fraction = total_experts ? (static_cast<double>(cached_total) / static_cast<double>(total_experts)) : 0.0;

  // Disk footprint
  std::size_t expert_disk = 0;
  for (const auto& l : manifest.layers) {
    expert_disk += l.stride_bytes * static_cast<std::size_t>(cfg.n_routed_experts);
  }
  if (expert_disk == 0) expert_disk = 172716195840ULL;
  r.disk_backbone_bytes = r.vram_spine_bytes + r.ram_embed_bytes + expert_disk;
  r.disk_engram_bytes = hw.engram_fp4 ? 104451107600ULL : 202760000000ULL;
  r.disk_dspark_bytes = hw.use_dspark ? 4118604992ULL : 0ULL;
  r.disk_hot_mxfp4_overlay_bytes = r.l1_hot_mxfp4_experts * mxfp4_stride;
  r.disk_total_bytes = r.disk_backbone_bytes + r.disk_engram_bytes + r.disk_dspark_bytes + r.disk_hot_mxfp4_overlay_bytes;
  return r;
}

std::string format_budget_report(const BudgetReport& r, const HardwareBudget& hw) {
  auto gb = [](std::size_t b) { return static_cast<double>(b) / 1e9; };
  auto gib = [](std::size_t b) { return static_cast<double>(b) / static_cast<double>(1ULL << 30); };
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "=== DeepSeek-V4.1 Hot-MXFP4 + Cold-RTR Budget ===\n";
  os << "VRAM (Total " << gib(hw.vram_total_bytes) << " GiB, max_ctx=" << hw.max_ctx << "):\n";
  os << "  Dense spine (" << (hw.use_compact_spine ? "rtr4+lm6 compact" : "fp8 full") << "): " << gib(r.vram_spine_bytes) << " GiB\n";
  os << "  Latent KV + Indexer cache:      " << gib(r.vram_kv_bytes) << " GiB\n";
  os << "  DSpark 3-layer drafter (rtr2):  " << gib(r.vram_dspark_bytes) << " GiB\n";
  os << "  Activations / CUDA workspace:   " << gib(r.vram_workspace_bytes) << " GiB\n";
  os << "  L1 Expert Cache Pool:           " << gib(r.vram_l1_budget_bytes) << " GiB\n";
  os << "    ├─ Pinned Hot-MXFP4 (4.25b):  " << gib(r.vram_l1_hot_mxfp4_bytes) << " GiB (" << r.l1_hot_mxfp4_experts << " experts, NEVER evicted)\n";
  os << "    └─ Dynamic Cold-RTR LRU:      " << gib(r.vram_l1_cold_rtr_bytes) << " GiB (" << r.l1_cold_rtr_experts << " experts @ " << r.avg_rtr_expert_mb << " MB avg)\n";
  os << "Host RAM (Total " << gib(hw.ram_total_bytes) << " GiB):\n";
  os << "  Token embeddings (embed.bin):   " << gib(r.ram_embed_bytes) << " GiB (0 GiB VRAM)\n";
  os << "  L2 Pinned Warm-RTR Cache:       " << gib(r.ram_l2_budget_bytes) << " GiB (" << r.l2_rtr_experts << " experts)\n";
  os << "  Combined L1+L2 Expert Coverage: " << (r.total_cached_fraction * 100.0) << "% of all 15,360 experts\n";
  os << "Disk Footprint (Striped Dual-NVMe):\n";
  os << "  Tier 5 Backbone + embed:        " << gb(r.disk_backbone_bytes) << " GB\n";
  os << "  Engram (" << (hw.engram_fp4 ? "FP4" : "FP8") << ", 0 GB VRAM):      " << gb(r.disk_engram_bytes) << " GB\n";
  os << "  DSpark packed drafter:          " << gb(r.disk_dspark_bytes) << " GB\n";
  os << "  Hot-MXFP4 HTTP-Range overlay:   " << gb(r.disk_hot_mxfp4_overlay_bytes) << " GB (" << r.l1_hot_mxfp4_experts << " hot experts)\n";
  os << "  TOTAL DISK:                     " << gb(r.disk_total_bytes) << " GB\n";
  return os.str();
}

}  // namespace whalord
