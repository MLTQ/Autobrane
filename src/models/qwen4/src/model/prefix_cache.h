#pragma once

// Host 2 MiB HugePage BLAKE3 Multi-Prefix Ring Cache + VRAM-Staged Async D2H + Opt-In Disk KV Cache
// for Qwunner (GDN + PLE + QSA/VMM/Sidecar/Slab + DFlash2).
//
// Stores 1,024-token aligned QSA KV chunks (deduplicated across branching prefixes) and full
// GDN+PLE+DFlash2 recurrent state snapshots in pinned 2 MiB HugePage host RAM, with optional
// VRAM-staged non-blocking D2H overlap and opt-in atomic LRU `.qwkv` disk persistence across restarts.

#include "core/arena.h"
#include "core/host_memory.h"
#include "model/runtime.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <unordered_map>
#include <vector>

namespace qwunner::model {

using Blake3Digest = std::array<std::uint8_t, 32>;

// Standard BLAKE3-256 cryptographic hash (single-pass, supports arbitrary input length).
Blake3Digest blake3_hash(const void* data, std::size_t len) noexcept;

struct Blake3HashFn {
  std::size_t operator()(const Blake3Digest& d) const noexcept {
    std::size_t h = 0;
    for (int i = 0; i < 8; ++i) {
      h |= static_cast<std::size_t>(d[i]) << (i * 8);
    }
    return h;
  }
};

class PrefixRingCache {
 public:
  static constexpr std::int32_t kBlockTokens = 1024;

  PrefixRingCache() = default;
  ~PrefixRingCache();

  PrefixRingCache(const PrefixRingCache&) = delete;
  PrefixRingCache& operator=(const PrefixRingCache&) = delete;

  // Initializes the pinned 2 MiB HugePage host pool (plus optional VRAM staging & async D2H stream)
  // for the given ModelState layout. No-op (leaves RAM cache disabled) if `budget_bytes` is too small.
  void init(const ModelConfig& cfg, const ModelState& state, KvFormat kv_fmt,
            std::size_t budget_bytes);

  // Enables opt-in atomic disk-backed persistent BLAKE3 KV prefix cache (`--kv-cache-dir`,
  // `--kv-cache-max-gb`). Safe to call with or without the RAM ring enabled!
  void enable_disk_cache(const std::filesystem::path& dir, std::size_t max_bytes,
                         const ModelConfig& cfg, const ModelState& state, KvFormat kv_fmt);

  bool enabled() const noexcept { return enabled_ || disk_enabled_; }
  bool ram_enabled() const noexcept { return enabled_; }
  bool disk_enabled() const noexcept { return disk_enabled_; }
  PrefixCacheStats stats() const noexcept;

  // Waits for any in-flight VRAM-staged async D2H snapshot to finish and flushes any pending
  // atomic disk write so `.qwkv` files are 100% durable on disk.
  void flush_async();

  // Computes the chained BLAKE3 block hashes for `tokens` (one digest per full 1024-token block).
  std::vector<Blake3Digest> compute_chain(std::span<const std::int32_t> tokens) const;

  // Finds the longest restorable aligned prefix strictly shorter than `prompt.size()` (so at least
  // 1 token remains for forward logits) across both RAM ring and opt-in disk cache.
  // Returns the restorable token count (multiple of kBlockTokens, or 0).
  std::int32_t lookup_longest(std::span<const std::int32_t> prompt,
                              std::vector<Blake3Digest>* out_chain = nullptr) const;

  // Captures the KV chunk(s) and recurrent snapshot at aligned boundary `pos = prefix_tokens.size()`
  // (must be a positive multiple of kBlockTokens). Uses non-blocking VRAM-staged async D2H when
  // VRAM headroom allows; schedules deferred disk persistence if disk cache is enabled.
  void capture_boundary(std::span<const std::int32_t> prefix_tokens, const ModelState& state,
                        const ModelConfig& cfg, cudaStream_t stream);

  // Restores KV chunks [0..k] + recurrent snapshot at `target_tokens` (positive multiple of
  // kBlockTokens) into `state` from RAM ring or disk cache via async PCIe DMA.
  // Calls `state.ensure_capacity(target_tokens)` for VMM safety.
  std::int32_t restore_prefix(std::span<const std::int32_t> prompt, std::int32_t target_tokens,
                              ModelState& state, const ModelConfig& cfg, cudaStream_t stream);

  void record_miss() noexcept { ++misses_; }

  // Mixes an active model variant tag (e.g. LoRA adapter path + scale) into the BLAKE3 domain seed
  // so KV prefix caches from different LoRA states never collide in RAM or on disk.
  void set_variant_tag(std::string_view tag);

 private:
  struct KvSlotMeta {
    bool valid = false;
    Blake3Digest key{};
    std::int32_t block_idx = 0;
    std::uint64_t lru = 0;
  };
  struct SnapSlotMeta {
    bool valid = false;
    Blake3Digest key{};
    std::int32_t num_blocks = 0;
    std::uint64_t lru = 0;
    std::vector<kernels::PleNgramHistory> ple_hist;
  };
  struct DiskEntry {
    std::uint64_t id = 0;
    std::filesystem::path path;
    Blake3Digest snap_key{};
    std::vector<Blake3Digest> chain_keys;
    std::int32_t num_blocks = 0;
    std::size_t file_bytes = 0;
    std::uint64_t lru = 0;
    std::vector<kernels::PleNgramHistory> ple_hist;
  };
  struct PendingDiskSave {
    bool active = false;
    std::vector<Blake3Digest> chain;
    int snap_slot = -1;
    std::vector<int> kv_slots;
    std::vector<kernels::PleNgramHistory> ple_hist;
  };

  void compute_layout_and_seed(const ModelConfig& cfg, const ModelState& state, KvFormat kv_fmt);
  int alloc_kv_slot();
  int alloc_snap_slot();
  void capture_kv_block_locked(const Blake3Digest& key, std::int32_t block_idx,
                               const ModelState& state, const ModelConfig& cfg,
                               cudaStream_t stream);
  void sync_d2h_only();
  bool persist_to_disk(const std::vector<Blake3Digest>& chain,
                       const std::vector<const std::uint8_t*>& kv_ptrs,
                       const std::uint8_t* snap_ptr,
                       const std::vector<kernels::PleNgramHistory>& ple_hist);
  std::int32_t restore_from_disk(const std::vector<Blake3Digest>& chain,
                                 std::span<const std::int32_t> prompt, std::int32_t target_tokens,
                                 ModelState& state, const ModelConfig& cfg, cudaStream_t stream);

  bool layout_ready_ = false;
  bool enabled_ = false;
  Blake3Digest base_domain_seed_{};
  Blake3Digest domain_seed_{};
  std::string variant_tag_;
  HostRegion arena_;

  std::size_t kv_slot_bytes_ = 0;
  std::size_t snap_slot_bytes_ = 0;
  std::size_t gdn_bytes_ = 0;
  std::size_t ple_conv_bytes_ = 0;
  std::size_t qsa_ephem_bytes_ = 0;
  std::size_t dflash_bytes_ = 0;

  std::uint8_t* kv_base_ = nullptr;
  std::uint8_t* snap_base_ = nullptr;
  std::vector<KvSlotMeta> kv_slots_;
  std::vector<SnapSlotMeta> snap_slots_;
  std::unordered_map<Blake3Digest, int, Blake3HashFn> kv_map_;
  std::unordered_map<Blake3Digest, int, Blake3HashFn> snap_map_;

  // VRAM-staged non-blocking async D2H capture resources.
  cudaStream_t d2h_stream_ = nullptr;
  cudaEvent_t d2h_ready_ev_ = nullptr;
  cudaEvent_t d2h_done_ev_ = nullptr;
  DeviceBuffer vram_stage_;
  bool pending_async_ = false;

  // Opt-in atomic disk-backed persistent KV cache.
  bool disk_enabled_ = false;
  std::filesystem::path disk_dir_;
  std::size_t disk_max_bytes_ = 0;
  std::size_t disk_bytes_ = 0;
  std::uint64_t next_disk_id_ = 1;
  std::vector<DiskEntry> disk_entries_;
  std::unordered_map<Blake3Digest, std::uint64_t, Blake3HashFn> disk_map_;  // snap_key -> id
  PendingDiskSave pending_disk_;

  std::uint64_t tick_ = 0;
  std::uint64_t hits_ = 0;
  std::uint64_t disk_hits_ = 0;
  std::uint64_t misses_ = 0;
  std::uint64_t captures_ = 0;
  std::uint64_t tokens_restored_ = 0;
};

}  // namespace qwunner::model
