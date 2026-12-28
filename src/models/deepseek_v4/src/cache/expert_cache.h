#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "cache/io_uring_store.h"
#include "whalord/cache.h"
#include "whalord/config.h"

namespace whalord {

// 2-phase overlapped acquisition plan returned by `begin_acquire_batch` and completed by
// `finish_acquire_batch`:
//   1. `begin_acquire_batch` resolves all L1 hits IMMEDIATELY (zero blocking!) AND starts
//      PCIe 4.0 x16 H2D DMAs on `copy_stream` for all L2 RAM hits right away!
//   2. Caller immediately executes shared expert + ALL `hit_indices` routed experts on GPU!
//   3. `finish_acquire_batch` runs parallel 4K-aligned O_DIRECT NVMe reads for L3 misses
//      WHILE GPU crunches L1 hits and PCIe DMAs L2 hits, then queues H2D DMAs for L3 misses!
//   4. Caller syncs `compute_stream` with `copy_stream` via a single event and runs `miss_indices`!
struct BatchAcquirePlan {
  std::vector<ExpertSlotHandle> handles;
  std::vector<std::size_t> hit_indices;          // Ready immediately on main GPU (L1 pinned or L1A LRU)
  std::vector<std::size_t> remote_hit_indices;   // Ready immediately on secondary GPU (Tier 1B sidecar GPU!)
  std::vector<std::size_t> miss_indices;         // Ready on main GPU after copy_stream completes
  std::vector<std::size_t> remote_miss_indices;  // Ready on secondary GPU after side_copy_stream completes

  struct PendingL3 {
    std::size_t out_idx;
    int key;
    int class_id;
    int l2_slot;
    std::size_t lead_bytes;
    const HybridExpertEntry* entry;
  };
  std::vector<PendingL3> pending_l3;
  std::vector<PendingL3> pending_prefetched;  // Already in-flight via lookahead NVMe prefetch!
  std::vector<DirectReadRequest> nvme_reqs;
  std::size_t staging_cursor = 0;
  bool any_h2d_queued = false;
  bool any_remote_h2d_queued = false;
};

// 3-Tier Size-Classed Zero-Thrash Hybrid Expert Cache for DeepSeek-V4.1-Flash-1214:
//   L1 (primary GPU VRAM):
//     - Pinned Hot-MXFP4 Zone: loaded at startup from Hot-MXFP4 overlay, NEVER evicted!
//     - Per-Size-Class TinyLFU Dynamic Cache (rtr2 / rtr2p5 / rtr3 / rtr3p5 exact slabs -> +38% slots!)
//     - Zero-Thrash L1 Staging Ring: cold one-hit misses execute in-place without evicting hot experts!
//   L2 (Pinned Host RAM, ~34-38 GiB via THP+cudaHostRegister):
//     - Per-Size-Class TinyLFU Warm RAM Cache (~3,400+ experts), 4 KiB-aligned for zero-copy O_DIRECT!
//   L3 (NVMe via multi-threaded 4K-aligned O_DIRECT):
//     - Parallelizes dm-crypt + NVMe reads at ~2.7 GB/s per drive with zero page-cache pollution!
class HybridExpertCache {
 public:
  HybridExpertCache(const ManifestInfo& manifest, const ExpertCacheConfig& cfg);
  ~HybridExpertCache();

  HybridExpertCache(const HybridExpertCache&) = delete;
  HybridExpertCache& operator=(const HybridExpertCache&) = delete;

  std::size_t preload_pinned_l1(cudaStream_t copy_stream = nullptr);

  // 2-phase overlapped batch acquisition (supports optional Tier 1B secondary-GPU Remote L1 co-processor!).
  void begin_acquire_batch(
      const std::vector<std::pair<int, int>>& expert_ids,
      BatchAcquirePlan& plan,
      cudaStream_t copy_stream = nullptr,
      cudaStream_t side_copy_stream = nullptr,
      bool allow_remote_l1 = true);
  void finish_acquire_batch(
      BatchAcquirePlan& plan,
      cudaStream_t copy_stream = nullptr,
      cudaStream_t side_copy_stream = nullptr);

  bool remote_l1_active() const noexcept { return r1_slab_base_ != nullptr && stats_.l1_remote_slots > 0; }
  bool remote_l1_copy_busy() const noexcept { return r1_copy_in_flight_; }

  // Lock-free async lookahead NVMe -> L2 prefetch (overlaps NVMe reads with Attention + L1 compute, 100% lossless!).
  void start_prefetch_l2_async(const std::vector<std::pair<int, int>>& expert_ids);
  void wait_prefetch_l2();

  // Convenience single-call wrapper (used by unit tests and simple callers).
  void acquire_batch(
      const std::vector<std::pair<int, int>>& expert_ids,
      std::vector<ExpertSlotHandle>& out_handles,
      cudaStream_t copy_stream = nullptr);

  std::vector<HotExpertProfileEntry> top_hot_experts(std::size_t max_count) const;
  void export_hot_profile_json(const std::string& path, std::size_t max_count = 1024) const;

  void fill_layer_residency_mask(
      int layer_id, std::uint8_t* out_mask, bool include_l2 = true, bool include_remote_l1 = true) const noexcept;

  const ExpertCacheStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept;

 private:
  struct CacheSlot {
    int key = -1;
    void* base_ptr = nullptr;      // L1: GPU ptr; L2: 4 KiB-aligned host base
    std::size_t data_offset = 0;   // L2: byte_offset & 4095 (0 for L1)
    std::uint64_t last_epoch = 0;  // Race-free protection for active batch slots
    std::list<int>::iterator lru_it;
  };

  struct SizeClassPool {
    std::size_t raw_bytes = 0;
    std::size_t l1_stride = 0;
    std::size_t l2_stride = 0;
    std::size_t expert_count = 0;

    std::size_t l1_cap = 0;
    std::uint8_t* l1_base = nullptr;
    std::vector<CacheSlot> l1_slots;
    std::list<int> l1_lru;
    std::unordered_map<int, int> l1_map;

    std::size_t r1_cap = 0;
    std::uint8_t* r1_base = nullptr;
    std::vector<CacheSlot> r1_slots;
    std::list<int> r1_lru;
    std::unordered_map<int, int> r1_map;

    std::size_t l2_cap = 0;
    std::uint8_t* l2_base = nullptr;
    std::vector<CacheSlot> l2_slots;
    std::list<int> l2_lru;
    std::unordered_map<int, int> l2_map;
  };

  int make_key(int layer_id, int expert_id) const noexcept {
    return layer_id * n_experts_per_layer_ + expert_id;
  }
  int class_for_size(std::size_t raw_bytes) const;
  void allocate_pools();
  void free_pools();
  void poll_r1_shadow_copy();
  void record_access_and_age(int key) noexcept;
  void* place_in_l1_or_stage(
      int class_id,
      int key,
      int l2_slot,
      WeightRate rate,
      std::size_t byte_size,
      const void* host_src,
      std::size_t& staging_cursor,
      cudaStream_t copy_stream,
      cudaStream_t side_copy_stream);
  int allocate_l2_slot(int class_id, int key, std::size_t lead_bytes, bool insert_map = true);

  struct InflightPrefetch {
    int key = -1;
    int class_id = 0;
    int l2_slot = 0;
    std::size_t lead_bytes = 0;
  };
  // Persistent background I/O worker thread (eliminates 40x/token std::async pthread_create/join!).
  void prefetch_worker_loop();
  std::thread prefetch_worker_;
  std::mutex prefetch_mu_;
  std::condition_variable prefetch_cv_;
  std::condition_variable prefetch_done_cv_;
  std::vector<DirectReadRequest> prefetch_reqs_;
  std::uint64_t prefetch_bytes_ = 0;
  bool prefetch_has_job_ = false;
  bool prefetch_busy_ = false;
  bool prefetch_stop_ = false;
  std::unordered_map<int, InflightPrefetch> inflight_prefetch_;

  const ManifestInfo& manifest_;
  ExpertCacheConfig cfg_;
  IoUringStore store_;
  int n_layers_ = 0;
  int n_experts_per_layer_ = 0;

  // L1 Pinned Zone (Hot-MXFP4)
  void* l1_pinned_base_ = nullptr;
  std::size_t l1_pinned_bytes_ = 0;
  std::unordered_map<int, ExpertSlotHandle> l1_pinned_map_;

  // Single contiguous GPU slab for all L1 size classes + zero-thrash staging ring
  void* l1_slab_base_ = nullptr;
  std::size_t l1_slab_bytes_ = 0;
  std::uint8_t* l1_staging_base_ = nullptr;
  std::size_t l1_staging_bytes_ = 0;

  // Single contiguous GPU slab on optional secondary GPU (sidecar GPU Tier 1B Remote L1!)
  // Populated via ZERO-STALL async background shadow copies so narrow PCIe links (e.g. x2) NEVER stall GPU 1!
  void* r1_slab_base_ = nullptr;
  std::size_t r1_slab_bytes_ = 0;
  cudaEvent_t r1_copy_ev_ = nullptr;
  bool r1_copy_in_flight_ = false;
  int r1_inflight_key_ = -1;
  int r1_inflight_class_ = -1;
  int r1_inflight_r1_slot_ = -1;
  int r1_inflight_l2_slot_ = -1;

  // Single contiguous pinned host slab for all L2 size classes
  void* l2_slab_base_ = nullptr;
  std::size_t l2_slab_bytes_ = 0;
  bool l2_used_mmap_register_ = false;

  std::vector<SizeClassPool> classes_;
  std::unordered_map<std::size_t, int> size_to_class_;

  // Aging TinyLFU frequency table + exact lifetime profiler hit counts
  std::vector<std::uint16_t> freq_;
  std::vector<std::uint64_t> hit_counts_;
  std::uint64_t total_accesses_ = 0;
  std::uint64_t batch_epoch_ = 0;
  ExpertCacheStats stats_{};
};

}  // namespace whalord
