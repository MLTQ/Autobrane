#pragma once

#include "autobrane/hardware.h"
#include "core/host_memory.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace autobrane {

struct ExpertSourceRecord {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  std::filesystem::path file_path;  // Primary path (or resolved striped shard path)
  uint64_t file_offset = 0;         // Byte offset inside file_path
  uint32_t byte_size = 0;           // Payload size (<= record_stride)
};

struct TieredCacheConfig {
  int primary_device = 0;
  int sidecar_device = -1;          // Optional L1B secondary GPU (-1 = disabled)
  std::size_t record_stride = 0;    // Fixed slot stride in bytes (aligned to 4096 for O_DIRECT)
  std::size_t l1_vram_bytes = 0;    // Primary GPU L1 dynamic + pinned pool
  std::size_t l1_staging_slots = 32;// Zero-thrash staging ring on primary GPU
  std::size_t sidecar_l1_bytes = 0; // Optional L1B pool on secondary GPU
  std::size_t l2_ram_bytes = 0;     // 4 KiB-aligned pinned host RAM L2 pool
  bool use_o_direct = true;
  bool admit_on_second_hit = true;  // TinyLFU zero-thrash admission filter
  std::vector<std::filesystem::path> stripe_dirs; // Optional multi-NVMe stripe directories
};

enum class ExpertResidence : uint8_t {
  L1_Pinned = 0,
  L1_Cache = 1,
  L1_Staging = 2,
  L1B_Sidecar = 3,
};

struct ExpertSlotHandle {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  void* device_ptr = nullptr;
  int device_id = 0;
  ExpertResidence residence = ExpertResidence::L1_Staging;
  bool from_l1_hit = false;
  bool from_l2_hit = false;
};

struct TieredCacheStats {
  std::size_t l1_slots = 0;
  std::size_t l1_pinned_slots = 0;
  std::size_t l1_sidecar_slots = 0;
  std::size_t l2_slots = 0;
  std::size_t staging_slots = 0;
  uint64_t total_requests = 0;
  uint64_t l1_hits = 0;
  uint64_t l1_sidecar_hits = 0;
  uint64_t l2_hits = 0;
  uint64_t l3_nvme_reads = 0;
  uint64_t bytes_h2d = 0;
  uint64_t bytes_nvme = 0;

  [[nodiscard]] double l1_hit_rate() const noexcept {
    return total_requests ? static_cast<double>(l1_hits + l1_sidecar_hits) / total_requests : 0.0;
  }
  [[nodiscard]] double l1_plus_l2_hit_rate() const noexcept {
    return total_requests
               ? static_cast<double>(l1_hits + l1_sidecar_hits + l2_hits) / total_requests
               : 0.0;
  }
};

// Shared hardware-agnostic 3-tier MoE expert cache (L1A primary GPU + optional L1B sidecar GPU
// + L2 4 KiB-aligned pinned RAM + L3 single-path or multi-NVMe striped O_DIRECT storage).
class TieredExpertCache {
 public:
  TieredExpertCache() = default;
  ~TieredExpertCache();
  TieredExpertCache(const TieredExpertCache&) = delete;
  TieredExpertCache& operator=(const TieredExpertCache&) = delete;

  void init(const TieredCacheConfig& cfg, std::vector<ExpertSourceRecord> records);
  void release() noexcept;

  // Fetches an expert into primary GPU VRAM (or returns its L1/L1B resident handle).
  ExpertSlotHandle fetch(uint32_t layer_id, uint32_t expert_id, cudaStream_t copy_stream);

  // Pins a hot expert permanently in L1A VRAM (never evicted).
  bool pin_in_l1(uint32_t layer_id, uint32_t expert_id, cudaStream_t copy_stream);

  // Pre-warms an expert into L2 pinned host RAM from NVMe.
  bool warm_l2(uint32_t layer_id, uint32_t expert_id);

  [[nodiscard]] TieredCacheStats stats() const;
  [[nodiscard]] std::size_t primary_vram_bytes() const noexcept { return l1_alloc_bytes_; }
  [[nodiscard]] std::size_t sidecar_vram_bytes() const noexcept { return l1b_alloc_bytes_; }
  [[nodiscard]] std::size_t host_ram_bytes() const noexcept { return l2_buf_.size(); }

 private:
  static uint64_t make_key(uint32_t layer, uint32_t exp) noexcept {
    return (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(exp);
  }
  std::filesystem::path resolve_record_path(const ExpertSourceRecord& rec) const;
  void read_record_to_host(const ExpertSourceRecord& rec, void* dst_aligned);
  int open_cached_fd(const std::filesystem::path& path, bool o_direct);

  TieredCacheConfig cfg_{};
  std::size_t aligned_stride_ = 0;
  std::unordered_map<uint64_t, ExpertSourceRecord> records_;

  // GPU pools
  uint8_t* d_l1_pool_ = nullptr;
  uint8_t* d_l1_staging_ = nullptr;
  uint8_t* d_l1b_pool_ = nullptr;
  std::size_t l1_alloc_bytes_ = 0;
  std::size_t l1b_alloc_bytes_ = 0;
  std::size_t l1_total_slots_ = 0;
  std::size_t l1_pinned_used_ = 0;
  std::size_t l1b_total_slots_ = 0;
  std::size_t staging_cursor_ = 0;

  // L2 host pinned RAM pool + 4K bounce buffer for unaligned file offsets
  PinnedHostBuffer l2_buf_;
  PinnedHostBuffer io_bounce_;
  std::size_t l2_total_slots_ = 0;

  // LRU tracking & TinyLFU 2-hit admission map
  std::unordered_map<uint64_t, std::size_t> l1_pinned_map_;
  std::list<std::pair<uint64_t, std::size_t>> l1_lru_;
  std::unordered_map<uint64_t, decltype(l1_lru_)::iterator> l1_lru_map_;
  std::unordered_map<uint64_t, std::size_t> l1b_map_;
  std::list<std::pair<uint64_t, std::size_t>> l2_lru_;
  std::unordered_map<uint64_t, decltype(l2_lru_)::iterator> l2_lru_map_;
  std::unordered_map<uint64_t, uint32_t> hit_counts_;
  std::unordered_map<std::string, int> fd_cache_;

  mutable std::mutex mu_;
  TieredCacheStats stats_{};
};

}  // namespace autobrane
