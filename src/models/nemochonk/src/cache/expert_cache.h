#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/io_uring_store.h"
#include "lechaton/cache.h"
#include "lechaton/config.h"

namespace lechaton {

// 2-phase overlapped acquisition plan tailored to NemoChonk's Shortcut MoE:
//   Phase 1 (`begin_acquire_batch`, called BEFORE GDP/DSA mixer runs!):
//     - Resolves all L1A hits (primary GPU) & L1B hits (secondary GPU) immediately
//     - Immediately starts async PCIe 4.0 x16 H2D DMAs on `copy_stream` for all L2 RAM hits
//       (or routes cold non-promoted L2 hits to `cpu_miss_indices` when CPU offload is enabled!)
//     - Optionally spawns async O_DIRECT NVMe reads for L3 misses on a background thread
//   Phase 2 (`finish_acquire_batch`, called after mixer / shared expert):
//     - Waits for any L3 O_DIRECT NVMe reads (if not already finished behind the mixer!)
//     - Queues H2D DMAs for L3 misses onto `copy_stream`
//   Caller records one cudaEvent on `copy_stream`, waits on `compute_stream`, and runs all experts!
struct BatchAcquirePlan {
  std::vector<ExpertSlotHandle> handles;
  std::vector<std::size_t> hit_indices;          // Ready immediately on primary GPU
  std::vector<std::size_t> remote_hit_indices;   // Ready immediately on secondary GPU (L1B)
  std::vector<std::size_t> miss_indices;         // Ready on primary GPU after copy_stream completes
  std::vector<std::size_t> cpu_miss_indices;     // Cold L2 hits offloaded directly to CPU AVX2 pool
  std::vector<const void*> cpu_host_ptrs;        // Parallel to `handles`: non-null for cpu_miss_indices

  struct PendingL3 {
    std::size_t out_idx = 0;
    int key = -1;
    int l2_slot = -1;
    bool is_bounce_for_l1 = false;  // True when L1 has free slots -> bypass L2 (strictly exclusive!)
    bool allow_l1_admit = true;
    std::size_t lead_bytes = 0;
    const ExpertDiskEntry* entry = nullptr;
  };
  std::vector<PendingL3> pending_l3;
  std::vector<DirectReadRequest> nvme_reqs;
  bool async_l3_launched = false;
  std::size_t staging_cursor = 0;
  bool any_h2d_queued = false;
};

// Uniform-slab 3-tier Zero-Thrash MXFP4 Expert Cache for Mistral 5 ("NemoChonk"):
//   - Every routed expert is an exact fixed-size MXFP4 blob (3,342,336 B = 3.1875 MiB on Nano)
//   - L1A: Primary GPU VRAM (Layer-weighted TinyLFU + full-duplex swap pool + zero-thrash staging)
//   - L1B: Optional secondary GPU VRAM (remote peer pool)
//   - L2:  4 KiB-aligned Split Pinned + Pageable Host RAM (step-down pinning backoff)
//   - L3:  Stock HF consolidated-*.safetensors via 4 KiB-aligned O_DIRECT / io_uring
//   - MTP: Dedicated pinned Hot-K (or all-512) GPU slab for zero-miss Fast Partial-MTP
class Mxfp4ExpertCache {
 public:
  Mxfp4ExpertCache(const CheckpointManifest& manifest, const ExpertCacheConfig& cfg);
  ~Mxfp4ExpertCache();

  Mxfp4ExpertCache(const Mxfp4ExpertCache&) = delete;
  Mxfp4ExpertCache& operator=(const Mxfp4ExpertCache&) = delete;

  // Phase 1: called right after shortcut routing (BEFORE GDP/DSA mixer!).
  // When `max_cpu_misses > 0`, up to `max_cpu_misses` cold non-promoted L2 hits are returned in
  // `plan.cpu_miss_indices` with their host RAM pointers in `plan.cpu_host_ptrs[idx]` instead of
  // being copied over PCIe.
  void begin_acquire_batch(
      const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
      BatchAcquirePlan& plan,
      cudaStream_t copy_stream = nullptr,
      bool launch_l3_async = true,
      bool allow_remote_l1 = true,
      const std::vector<std::uint8_t>* allow_l1_admit = nullptr,
      int max_cpu_misses = 0);

  // Phase 2: joins any in-flight L3 reads and queues remaining H2D DMAs onto `copy_stream`.
  void finish_acquire_batch(BatchAcquirePlan& plan, cudaStream_t copy_stream = nullptr);

  // Convenience synchronous wrapper for tests and simple callers.
  void acquire_batch(
      const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
      std::vector<ExpertSlotHandle>& out_handles,
      cudaStream_t copy_stream = nullptr);

  // Fill a `[num_experts]` byte mask (1 if resident in L1/L1B, or L2 when include_l2=true).
  void fill_layer_residency_mask(int moe_layer_idx, std::uint8_t* out_mask,
                                 bool include_l2 = true) const noexcept;

  // Device-side L1 pointer table (`void* [n_experts_per_layer]`) for `moe_layer_idx`:
  // asynchronously flushes any modified entries (4 KiB H2D) onto `stream` and returns device ptr.
  const void* const* sync_l1_ptr_table_layer(int moe_layer_idx, cudaStream_t stream);

  // Direct residency lookups for prefill super-batch & CPU/peer coordination.
  void* l1_device_ptr(int moe_layer_idx, int expert_id) const noexcept;
  const void* l2_host_ptr(int moe_layer_idx, int expert_id,
                          bool* out_is_pinned = nullptr) const noexcept;
  double l1_resident_fraction() const noexcept;

  // Populate remote L1B lookup table (for PeerExpertPool integration).
  void register_remote_l1_expert(int moe_layer_idx, int expert_id, void* remote_dev_ptr);
  void clear_remote_l1_map() noexcept;

  // Read a batch of experts from L2 (if cached) or O_DIRECT disk into `temp_4k_buf` slots
  // (each slot >= `l2_stride()` bytes, 4 KiB aligned). Used by layer-major `prefill_super`.
  // On return, `out_host_ptrs[i]` points to the contiguous `expert_bytes()` MXFP4 blob for `eids[i]`.
  // When `skip_l2_insert` is non-null and `(*skip_l2_insert)[i] != 0`, L3 reads use `temp_4k_buf`
  // instead of consuming an L2 slot (used when the caller is admitting directly into L1A!).
  void fetch_layer_experts_host(int moe_layer_idx,
                                const std::vector<int>& eids,
                                std::uint8_t* temp_4k_buf,
                                std::size_t temp_slot_count,
                                std::vector<const void*>& out_host_ptrs,
                                const std::vector<std::uint8_t>* skip_l2_insert = nullptr);

  // Reserve an empty L1A slot during `prefill_super` (strictly exclusive with L2, layer-weighted
  // fair-share cap so early layers don't starve late layers). Returns L1A device ptr or nullptr.
  void* try_reserve_empty_l1_slot_for_prefill(
      int moe_layer_idx, int expert_id, int hit_count, int& io_layer_l1_used);

  // Record unique L1 hits served during `prefill_super` so cache stats stay accurate.
  void note_prefill_l1_hits(std::size_t count) noexcept {
    stats_.total_requests += count;
    stats_.l1_hits += count;
  }

  // Batch H2D copy helper (uses CUDA 12.8+ `cudaMemcpyBatchAsync` when available, else loop).
  void copy_experts_h2d_batch(const void* const* host_srcs,
                              void* const* dev_dsts,
                              int count,
                              cudaStream_t stream);

  // Pin `hot_count` MTP routed experts (e.g. 64 = 204 MiB, or up to 512) permanently in VRAM
  // so Fast Partial-MTP executes 100% on GPU with zero L2/L3 traffic and zero host sync.
  // Returns actual number of MTP experts pinned.
  int pin_mtp_experts(int mtp_moe_layer_idx,
                      int hot_count,
                      const std::vector<int>& preferred_eids = {},
                      cudaStream_t stream = nullptr);
  int mtp_pinned_count() const noexcept { return mtp_pinned_count_; }
  const void* const* d_mtp_ptrs() const noexcept { return d_mtp_ptrs_; }
  const std::uint8_t* d_mtp_res_mask() const noexcept { return d_mtp_res_mask_; }

  std::vector<HotExpertProfileEntry> top_hot_experts(std::size_t max_count) const;
  const ExpertCacheStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept;
  std::size_t expert_bytes() const noexcept { return expert_bytes_; }
  std::size_t l1_stride() const noexcept { return l1_stride_; }
  std::size_t l2_stride() const noexcept { return l2_stride_; }
  std::size_t staging_capacity() const noexcept { return stats_.staging_slots; }
  std::uint8_t* l1_staging_ptr(std::size_t idx) const noexcept {
    return l1_staging_ + (idx % stats_.staging_slots) * l1_stride_;
  }
  int n_experts_per_layer() const noexcept { return n_experts_per_layer_; }

  // Release tail L1 VRAM chunks (evicting any experts stored in those tail slots) so the runtime
  // can dynamically grow DSA KV caches up to 1M tokens without sacrificing short-context L1 hits.
  // Caller must synchronize compute/copy streams before invoking. Returns bytes freed.
  std::size_t shrink_l1_bytes(std::size_t min_bytes_to_free);

  // Re-allocate previously shrunk L1 VRAM chunks after KV cache shrinks on `reset_state()`,
  // leaving at least `vram_headroom_bytes` free on the primary GPU. Returns bytes restored.
  std::size_t restore_l1_chunks(std::size_t vram_headroom_bytes = 512ULL << 20);

  // Layer priority weight (Strata Zipf skew: 1.40 for layer 0 -> 0.88 for late layers).
  float layer_slot_weight(int moe_layer_idx) const noexcept;

 private:
  struct L1Chunk {
    std::uint8_t* ptr = nullptr;
    std::size_t first_slot = 0;
    std::size_t num_slots = 0;
  };

  struct Slot {
    int key = -1;
    std::uint8_t* base_ptr = nullptr;
    std::size_t data_offset = 0;  // For L2: byte_offset & 4095 (0 for L1)
    std::uint64_t last_epoch = 0;
    bool d2h_pending = false;     // For L2: true while full-duplex d2h_stream_ is writing this slot
    bool in_lru = false;          // For L1: true when slot resides in l1_lru_ (vs l1_free_/retiring)
    bool is_pinned = false;       // For L2: true when backed by CUDA-registered pinned RAM
    std::list<int>::iterator lru_it;
  };

  int make_key(int moe_layer_idx, int expert_id) const noexcept {
    return moe_layer_idx * n_experts_per_layer_ + expert_id;
  }
  int key_to_layer(int key) const noexcept {
    return (key >= 0 && n_experts_per_layer_ > 0) ? (key / n_experts_per_layer_) : 0;
  }
  void set_l1_ptr_mirror(int key, void* ptr) noexcept;
  void allocate_pools();
  void free_pools();
  void start_l3_worker();
  void stop_l3_worker();
  void submit_l3_async(const std::vector<DirectReadRequest>& reqs);
  std::size_t wait_l3_async();
  void record_access_and_age(int key) noexcept;
  void reclaim_retired_l2_slots() noexcept;
  void reclaim_completed_d2h_slots() noexcept;
  int pop_free_l2_slot(bool prefer_pinned = true);
  int allocate_l2_cache_slot(int key, std::size_t lead_bytes, bool insert_map);
  void* stage_to_l1(const void* host_src, std::size_t& staging_cursor,
                    cudaStream_t copy_stream, ExpertResidence& out_res);
  void* admit_to_free_l1_or_stage(int key, const void* host_src, std::size_t& staging_cursor,
                                  cudaStream_t copy_stream, ExpertResidence& out_res);
  void* promote_l2_to_l1_exclusive(int key, int l2_slot, std::size_t& staging_cursor,
                                   cudaStream_t copy_stream, ExpertResidence& out_res,
                                   bool& batch_queued_d2h,
                                   bool allow_cpu_fallback,
                                   bool& out_offloaded_cpu);

  const CheckpointManifest& manifest_;
  ExpertCacheConfig cfg_;
  IoUringStore store_;
  int n_moe_layers_ = 0;
  int n_experts_per_layer_ = 512;
  std::size_t expert_bytes_ = 0;
  std::size_t l1_stride_ = 0;
  std::size_t l2_stride_ = 0;
  std::size_t initial_l1_phys_slots_ = 0;
  std::size_t initial_l1_swap_cap_ = 0;

  // L1A primary GPU chunked pool + full-duplex swap pool + dedicated staging ring
  std::vector<L1Chunk> l1_chunks_;
  std::uint8_t* l1_staging_ = nullptr;
  std::size_t l1_staging_bytes_ = 0;
  std::size_t l1_cap_ = 0;
  std::size_t l1_swap_cap_ = 0;
  std::vector<Slot> l1_slots_;
  std::list<int> l1_lru_;
  std::unordered_map<int, int> l1_map_;
  std::deque<int> l1_free_;
  std::vector<int> l1_retiring_;
  std::vector<int> l2_d2h_targets_;
  cudaStream_t d2h_stream_ = nullptr;
  cudaEvent_t d2h_done_ev_ = nullptr;
  cudaEvent_t h2d_prev_ev_ = nullptr;
  bool d2h_in_flight_ = false;
  bool h2d_prev_recorded_ = false;

  // Device-side L1 pointer residency mirror (`[n_moe_layers_ * n_experts_per_layer_]`)
  void** h_l1_ptrs_ = nullptr;  // Pinned host mirror
  void** d_l1_ptrs_ = nullptr;  // GPU mirror
  std::uint64_t l1_ptrs_dirty_mask_ = 0;

  // Optional pinned MTP Hot-K (or all-512) GPU expert slab
  std::uint8_t* mtp_pinned_slab_ = nullptr;
  std::size_t mtp_pinned_slab_bytes_ = 0;
  void** d_mtp_ptrs_ = nullptr;
  std::uint8_t* d_mtp_res_mask_ = nullptr;
  int mtp_pinned_count_ = 0;
  int mtp_pinned_layer_ = -1;

  // Optional L1B secondary GPU remote map
  std::uint8_t* r1_slab_ = nullptr;
  std::size_t r1_slab_bytes_ = 0;
  std::size_t r1_cap_ = 0;
  std::vector<Slot> r1_slots_;
  std::list<int> r1_lru_;
  std::unordered_map<int, int> r1_map_;
  std::unordered_map<int, void*> external_r1_ptrs_;  // For PeerExpertPool ownership map

  // L2 split Pinned + Pageable Host RAM slabs (strictly exclusive with L1A!)
  std::uint8_t* l2_pinned_slab_ = nullptr;
  std::size_t l2_pinned_slab_bytes_ = 0;
  bool l2_pinned_used_mmap_ = false;
  std::uint8_t* l2_pageable_slab_ = nullptr;
  std::size_t l2_pageable_slab_bytes_ = 0;
  std::size_t l2_cap_ = 0;
  std::size_t l2_bounce_cap_ = 0;
  std::vector<Slot> l2_slots_;
  std::list<int> l2_lru_;
  std::unordered_map<int, int> l2_map_;
  std::deque<int> l2_free_;
  std::vector<int> l2_retiring_cur_;
  std::vector<int> l2_retiring_prev_;

  // Persistent background L3 dispatcher thread
  std::thread l3_thread_;
  std::mutex l3_mu_;
  std::condition_variable l3_cv_;
  bool l3_stop_ = false;
  bool l3_has_job_ = false;
  bool l3_job_done_ = true;
  std::vector<DirectReadRequest> l3_job_reqs_;
  std::size_t l3_job_bytes_ = 0;
  std::exception_ptr l3_job_exc_;

  // Aging TinyLFU frequency table + exact lifetime profiler hit counts
  std::vector<std::uint16_t> freq_;
  std::vector<std::uint64_t> hit_counts_;
  std::uint64_t total_accesses_ = 0;
  std::uint64_t batch_epoch_ = 0;
  ExpertCacheStats stats_{};
};

}  // namespace lechaton
