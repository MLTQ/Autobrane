#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "whalord/config.h"

namespace whalord {

struct ExpertCacheConfig {
  int main_device_id = 0;                                           // Primary GPU (primary GPU)
  int sidecar_device_id = -1;                                       // Optional secondary GPU (sidecar GPU) for Tier 1B Remote L1
  std::size_t l1_vram_bytes = 14ULL * 1024ULL * 1024ULL * 1024ULL;  // primary GPU dynamic+pinned L1 budget
  std::size_t sidecar_l1_bytes = 0;                                 // sidecar GPU Remote L1 Cold-RTR budget (0 = disabled)
  std::size_t l2_ram_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;   // Pinned host RAM L2 budget
  std::size_t l1_staging_bytes = 640ULL * 1024ULL * 1024ULL;        // Zero-thrash L1 streaming ring (auto-scaled on tiny tests)
  int io_queue_depth = 64;
  int io_threads = 8;             // Persistent worker threads for dual-NVMe 4K-aligned O_DIRECT reads
  bool use_o_direct = true;       // 4K-aligned O_DIRECT (+60% NVMe speed on LUKS+btrfs, zero page-cache bloat)
  bool enable_l1_staging = true;  // Frequency-gated zero-thrash L1 admission (cold misses execute from staging ring)
  bool enable_cuda_l1 = true;     // Set false for CPU-only unit tests without touching GPU memory
  bool profile_hits = true;       // Record per-expert activation counts for Hot-MXFP4 promotion
};

struct ExpertCacheStats {
  std::uint64_t l1_pinned_hits = 0;
  std::uint64_t l1_lru_hits = 0;
  std::uint64_t l1_remote_hits = 0;  // Hits executed directly on secondary GPU (sidecar GPU Tier 1B!)
  std::uint64_t l2_ram_hits = 0;
  std::uint64_t l3_nvme_misses = 0;
  std::uint64_t bytes_pcie_h2d = 0;
  std::uint64_t bytes_nvme_read = 0;
  std::size_t l1_pinned_count = 0;
  std::size_t l1_lru_slots = 0;
  std::size_t l1_remote_slots = 0;
  std::size_t l2_ram_slots = 0;

  double l1_hit_rate() const noexcept {
    const std::uint64_t tot = l1_pinned_hits + l1_lru_hits + l1_remote_hits + l2_ram_hits + l3_nvme_misses;
    return tot ? static_cast<double>(l1_pinned_hits + l1_lru_hits + l1_remote_hits) / static_cast<double>(tot) : 0.0;
  }
  double l1_plus_l2_hit_rate() const noexcept {
    const std::uint64_t tot = l1_pinned_hits + l1_lru_hits + l1_remote_hits + l2_ram_hits + l3_nvme_misses;
    return tot ? static_cast<double>(l1_pinned_hits + l1_lru_hits + l1_remote_hits + l2_ram_hits) / static_cast<double>(tot) : 0.0;
  }
};

struct ExpertSlotHandle {
  const void* device_ptr = nullptr;   // Valid on GPU when enable_cuda_l1=true (else host pointer)
  const void* host_ptr = nullptr;     // Valid in L2 pinned host RAM if present
  WeightRate rate = WeightRate::Unknown;
  std::uint32_t byte_size = 0;
  int tier_source = 0;                // 0=L1_pinned, 1=L1_lru, 2=L2_ram, 3=L3_nvme
};

// Lightweight entry exported by the live activation profiler so `tools/build_hot_mxfp4_overlay.py`
// can fetch ONLY the hottest experts from `297GB` via HTTP Range requests!
struct HotExpertProfileEntry {
  std::uint16_t layer_id = 0;
  std::uint16_t expert_id = 0;
  std::uint64_t hits = 0;
};

}  // namespace whalord
