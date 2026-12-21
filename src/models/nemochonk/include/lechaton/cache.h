#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lechaton {

struct ExpertCacheConfig {
  std::size_t l1_vram_bytes = 12ULL * 1024 * 1024 * 1024;  // Primary GPU L1 MXFP4 expert pool
  std::size_t l1_staging_slots = 32;                       // Zero-thrash staging slots (covers top-10 + spec verify)
  std::size_t l2_ram_bytes = 32ULL * 1024 * 1024 * 1024;   // Pinned host RAM L2 pool (4 KiB aligned)
  int primary_device = 0;
  int sidecar_device = -1;                                 // Optional secondary GPU (e.g. sidecar GPU)
  std::size_t sidecar_l1_bytes = 0;                        // Remote L1B bytes on secondary GPU
  bool use_o_direct = true;
  int io_queue_depth = 64;
  int io_threads = 8;
  bool admit_on_second_hit = true;                         // Zero-thrash TinyLFU admission filter
  bool layer_weighted_lfu = true;                          // Early-layer Zipf skew weights (1.40 -> 0.88)
  bool preload_l2_at_startup = false;                      // Optional sequential warm-up into L2 RAM
};

enum class ExpertResidence : std::uint8_t {
  L1_Pinned = 0,
  L1_Cache = 1,
  L1_Staging = 2,
  L1B_Remote = 3,
};

struct ExpertSlotHandle {
  int moe_layer_idx = -1;
  int expert_id = -1;
  void* device_ptr = nullptr;  // Contiguous 3,342,336 B MXFP4 record on device_id
  int device_id = 0;
  ExpertResidence residence = ExpertResidence::L1_Staging;
  bool from_l1_hit = false;
  bool from_l2_hit = false;
};

struct ExpertCacheStats {
  std::size_t l1_slots = 0;
  std::size_t l1_remote_slots = 0;
  std::size_t l2_slots = 0;
  std::size_t l2_pinned_slots = 0;
  std::size_t l2_pageable_slots = 0;
  std::size_t staging_slots = 0;
  std::size_t mtp_pinned_slots = 0;

  std::uint64_t total_requests = 0;
  std::uint64_t l1_hits = 0;
  std::uint64_t l1_remote_hits = 0;
  std::uint64_t l2_hits = 0;
  std::uint64_t l3_misses = 0;
  std::uint64_t cpu_miss_runs = 0;
  std::uint64_t prefetch_hits = 0;
  std::uint64_t bytes_h2d = 0;
  std::uint64_t bytes_nvme = 0;
};

struct HotExpertProfileEntry {
  int moe_layer_idx = 0;
  int expert_id = 0;
  std::uint64_t hits = 0;
};

}  // namespace lechaton
