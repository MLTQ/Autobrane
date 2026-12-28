#include "cache/expert_cache.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "core/cuda_check.h"

namespace whalord {

namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1) & ~(a - 1);
}

constexpr int kVictimSampleWindow = 16;
constexpr std::uint64_t kFreqAgeInterval = 8192ULL;   // ~34 decode tokens: fast topic/prefill->decode adaptation!
constexpr std::uint16_t kMaxTinyLfuFreq = 15U;        // 4-bit W-TinyLFU saturating counter (prevents prefill starvation!)

}  // namespace

HybridExpertCache::HybridExpertCache(const ManifestInfo& manifest, const ExpertCacheConfig& cfg)
    : manifest_(manifest),
      cfg_(cfg),
      store_(cfg.io_queue_depth, cfg.use_o_direct, cfg.io_threads),
      n_layers_(manifest.config.n_layers),
      n_experts_per_layer_(manifest.config.n_routed_experts),
      freq_(static_cast<std::size_t>(n_layers_) * static_cast<std::size_t>(n_experts_per_layer_), 0U),
      hit_counts_(static_cast<std::size_t>(n_layers_) * static_cast<std::size_t>(n_experts_per_layer_), 0ULL) {
  store_.open_files(manifest.backing_files);

  // Discover exact non-pinned expert size classes and total pinned Hot-MXFP4 footprint.
  std::size_t pinned_total = 0;
  for (const auto& e : manifest.experts) {
    if (e.pin_l1()) {
      pinned_total += align_up(e.byte_size, 4096);
    } else {
      auto it = size_to_class_.find(e.byte_size);
      if (it == size_to_class_.end()) {
        const int cid = static_cast<int>(classes_.size());
        size_to_class_[e.byte_size] = cid;
        SizeClassPool pool;
        pool.raw_bytes = e.byte_size;
        pool.l1_stride = align_up(e.byte_size, 4096);
        // +8 KiB slack so any 4 KiB-aligned O_DIRECT read of (offset & 4095) + byte_size fits in-place!
        pool.l2_stride = align_up(e.byte_size + 4096, 4096) + 4096;
        pool.expert_count = 1;
        classes_.push_back(std::move(pool));
      } else {
        ++classes_[it->second].expert_count;
      }
    }
  }
  if (classes_.empty()) {
    // Fallback if every expert is pinned
    SizeClassPool pool;
    pool.raw_bytes = 8866816ULL;
    pool.l1_stride = align_up(pool.raw_bytes, 4096);
    pool.l2_stride = align_up(pool.raw_bytes + 4096, 4096) + 4096;
    pool.expert_count = 1;
    size_to_class_[pool.raw_bytes] = 0;
    classes_.push_back(std::move(pool));
  }
  l1_pinned_bytes_ = pinned_total;

  allocate_pools();
  prefetch_worker_ = std::thread(&HybridExpertCache::prefetch_worker_loop, this);
}

HybridExpertCache::~HybridExpertCache() {
  wait_prefetch_l2();
  {
    std::lock_guard<std::mutex> lk(prefetch_mu_);
    prefetch_stop_ = true;
  }
  prefetch_cv_.notify_one();
  if (prefetch_worker_.joinable()) prefetch_worker_.join();
  free_pools();
}

void HybridExpertCache::prefetch_worker_loop() {
  for (;;) {
    std::vector<DirectReadRequest> local_reqs;
    {
      std::unique_lock<std::mutex> lk(prefetch_mu_);
      prefetch_cv_.wait(lk, [&] { return prefetch_has_job_ || prefetch_stop_; });
      if (prefetch_stop_ && !prefetch_has_job_) return;
      local_reqs.swap(prefetch_reqs_);
      prefetch_has_job_ = false;
      prefetch_busy_ = true;
    }
    const std::uint64_t bytes = store_.read_batch_direct(local_reqs);
    {
      std::lock_guard<std::mutex> lk(prefetch_mu_);
      prefetch_bytes_ += bytes;
      prefetch_busy_ = false;
    }
    prefetch_done_cv_.notify_one();
  }
}

int HybridExpertCache::class_for_size(std::size_t raw_bytes) const {
  auto it = size_to_class_.find(raw_bytes);
  if (it == size_to_class_.end()) {
    throw std::runtime_error("HybridExpertCache: unknown expert size class");
  }
  return it->second;
}

void HybridExpertCache::allocate_pools() {
  const std::size_t l1_rem =
      (cfg_.l1_vram_bytes > l1_pinned_bytes_) ? (cfg_.l1_vram_bytes - l1_pinned_bytes_) : 0;

  // Reserve zero-thrash L1 staging ring; always guarantee >= 128 MiB staging if L1 cache budget would be empty
  l1_staging_bytes_ = 0;
  if (cfg_.enable_l1_staging && cfg_.l1_staging_bytes > 0 && l1_rem >= cfg_.l1_staging_bytes * 2) {
    l1_staging_bytes_ = align_up(cfg_.l1_staging_bytes, 4096);
  } else if (l1_rem < (256ULL << 20)) {
    l1_staging_bytes_ = align_up(std::max<std::size_t>(128ULL << 20, cfg_.l1_staging_bytes), 4096);
  }
  const std::size_t l1_cache_budget = (l1_rem > l1_staging_bytes_) ? (l1_rem - l1_staging_bytes_) : 0;

  // Distribute L1 & L2 budgets across size classes proportionally to each class's total byte weight
  // (so every layer receives the same slot density regardless of rtr2 vs rtr3p5 rate!).
  double total_l1_weight = 0.0;
  double total_l2_weight = 0.0;
  for (const auto& c : classes_) {
    total_l1_weight += static_cast<double>(c.expert_count) * static_cast<double>(c.l1_stride);
    total_l2_weight += static_cast<double>(c.expert_count) * static_cast<double>(c.l2_stride);
  }

  const bool use_remote_l1 =
      cfg_.enable_cuda_l1 && cfg_.sidecar_device_id >= 0 &&
      cfg_.sidecar_device_id != cfg_.main_device_id && cfg_.sidecar_l1_bytes > 0;
  const std::size_t r1_budget = use_remote_l1 ? cfg_.sidecar_l1_bytes : 0ULL;

  std::size_t l1_used = 0;
  std::size_t r1_used = 0;
  std::size_t l2_used = 0;
  for (auto& c : classes_) {
    const double w1 = (static_cast<double>(c.expert_count) * static_cast<double>(c.l1_stride)) / std::max(total_l1_weight, 1.0);
    const double w2 = (static_cast<double>(c.expert_count) * static_cast<double>(c.l2_stride)) / std::max(total_l2_weight, 1.0);
    c.l1_cap = static_cast<std::size_t>(static_cast<double>(l1_cache_budget) * w1) / c.l1_stride;
    c.r1_cap = use_remote_l1 ? (static_cast<std::size_t>(static_cast<double>(r1_budget) * w1) / c.l1_stride) : 0ULL;
    c.l2_cap = static_cast<std::size_t>(static_cast<double>(cfg_.l2_ram_bytes) * w2) / c.l2_stride;
    // Guarantee at least 1 slot per active size class whenever budget permits.
    if (c.l1_cap == 0 && l1_used + c.l1_stride <= l1_cache_budget) c.l1_cap = 1;
    if (use_remote_l1 && c.r1_cap == 0 && r1_used + c.l1_stride <= r1_budget) c.r1_cap = 1;
    if (c.l2_cap == 0 && l2_used + c.l2_stride <= cfg_.l2_ram_bytes) c.l2_cap = 1;
    l1_used += c.l1_cap * c.l1_stride;
    r1_used += c.r1_cap * c.l1_stride;
    l2_used += c.l2_cap * c.l2_stride;
  }

  // Distribute any leftover budget greedily to classes (largest expert_count first) so zero VRAM/RAM is wasted.
  bool progress = true;
  while (progress) {
    progress = false;
    for (auto& c : classes_) {
      if (l1_used + c.l1_stride <= l1_cache_budget) {
        ++c.l1_cap;
        l1_used += c.l1_stride;
        progress = true;
      }
      if (use_remote_l1 && r1_used + c.l1_stride <= r1_budget) {
        ++c.r1_cap;
        r1_used += c.l1_stride;
        progress = true;
      }
      if (l2_used + c.l2_stride <= cfg_.l2_ram_bytes) {
        ++c.l2_cap;
        l2_used += c.l2_stride;
        progress = true;
      }
    }
  }

  l1_slab_bytes_ = l1_used + l1_staging_bytes_;
  r1_slab_bytes_ = r1_used;
  l2_slab_bytes_ = l2_used;

  if (cfg_.enable_cuda_l1) {
    WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.main_device_id));
    if (l1_pinned_bytes_ > 0) {
      WHALORD_CUDA_CHECK(cudaMalloc(&l1_pinned_base_, l1_pinned_bytes_));
    }
    if (l1_slab_bytes_ > 0) {
      WHALORD_CUDA_CHECK(cudaMalloc(&l1_slab_base_, l1_slab_bytes_));
    }
    if (r1_slab_bytes_ > 0) {
      WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.sidecar_device_id));
      WHALORD_CUDA_CHECK(cudaMalloc(&r1_slab_base_, r1_slab_bytes_));
      WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&r1_copy_ev_, cudaEventDisableTiming));
      WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.main_device_id));
    }
    if (l2_slab_bytes_ > 0) {
      // Fast PORTABLE pinned host allocation (DMA-accessible from BOTH primary GPU and sidecar GPU!).
      const std::size_t map_len = align_up(l2_slab_bytes_, 2ULL * 1024ULL * 1024ULL);
      void* ptr = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (ptr != MAP_FAILED) {
        ::madvise(ptr, map_len, MADV_HUGEPAGE);
        if (cudaHostRegister(ptr, l2_slab_bytes_, cudaHostRegisterPortable) == cudaSuccess) {
          l2_slab_base_ = ptr;
          l2_used_mmap_register_ = true;
        } else {
          ::munmap(ptr, map_len);
          cudaGetLastError();  // clear sticky error before fallback
        }
      }
      if (!l2_slab_base_) {
        WHALORD_CUDA_CHECK(cudaHostAlloc(&l2_slab_base_, l2_slab_bytes_, cudaHostAllocPortable));
        l2_used_mmap_register_ = false;
      }
    }
  } else {
    if (l1_pinned_bytes_ > 0) {
      l1_pinned_base_ = std::aligned_alloc(4096, l1_pinned_bytes_);
      if (!l1_pinned_base_) throw std::bad_alloc();
    }
    if (l1_slab_bytes_ > 0) {
      l1_slab_base_ = std::aligned_alloc(4096, l1_slab_bytes_);
      if (!l1_slab_base_) throw std::bad_alloc();
    }
    if (l2_slab_bytes_ > 0) {
      l2_slab_base_ = std::aligned_alloc(4096, l2_slab_bytes_);
      if (!l2_slab_base_) throw std::bad_alloc();
    }
  }

  // Partition slabs across size classes + staging ring.
  std::size_t l1_off = 0;
  std::size_t r1_off = 0;
  std::size_t l2_off = 0;
  std::size_t total_l1_slots = 0;
  std::size_t total_r1_slots = 0;
  std::size_t total_l2_slots = 0;
  for (auto& c : classes_) {
    c.l1_base = static_cast<std::uint8_t*>(l1_slab_base_) + l1_off;
    l1_off += c.l1_cap * c.l1_stride;
    c.l1_slots.resize(c.l1_cap);
    for (std::size_t i = 0; i < c.l1_cap; ++i) {
      c.l1_lru.push_back(static_cast<int>(i));
      c.l1_slots[i].base_ptr = c.l1_base + i * c.l1_stride;
      c.l1_slots[i].lru_it = std::prev(c.l1_lru.end());
    }

    if (c.r1_cap > 0 && r1_slab_base_) {
      c.r1_base = static_cast<std::uint8_t*>(r1_slab_base_) + r1_off;
      r1_off += c.r1_cap * c.l1_stride;
      c.r1_slots.resize(c.r1_cap);
      for (std::size_t i = 0; i < c.r1_cap; ++i) {
        c.r1_lru.push_back(static_cast<int>(i));
        c.r1_slots[i].base_ptr = c.r1_base + i * c.l1_stride;
        c.r1_slots[i].lru_it = std::prev(c.r1_lru.end());
      }
    }

    c.l2_base = static_cast<std::uint8_t*>(l2_slab_base_) + l2_off;
    l2_off += c.l2_cap * c.l2_stride;
    c.l2_slots.resize(c.l2_cap);
    for (std::size_t i = 0; i < c.l2_cap; ++i) {
      c.l2_lru.push_back(static_cast<int>(i));
      c.l2_slots[i].base_ptr = c.l2_base + i * c.l2_stride;
      c.l2_slots[i].lru_it = std::prev(c.l2_lru.end());
    }

    total_l1_slots += c.l1_cap;
    total_r1_slots += c.r1_cap;
    total_l2_slots += c.l2_cap;
  }
  l1_staging_base_ = (l1_staging_bytes_ > 0) ? (static_cast<std::uint8_t*>(l1_slab_base_) + l1_off) : nullptr;

  stats_.l1_lru_slots = total_l1_slots;
  stats_.l1_remote_slots = total_r1_slots;
  stats_.l2_ram_slots = total_l2_slots;
}

void HybridExpertCache::free_pools() {
  if (cfg_.enable_cuda_l1) {
    cudaSetDevice(cfg_.main_device_id);
    if (l1_pinned_base_) cudaFree(l1_pinned_base_);
    if (l1_slab_base_) cudaFree(l1_slab_base_);
    if (r1_slab_base_ || r1_copy_ev_) {
      cudaSetDevice(cfg_.sidecar_device_id);
      if (r1_copy_in_flight_ && r1_copy_ev_) {
        cudaEventSynchronize(r1_copy_ev_);
      }
      if (r1_copy_ev_) {
        cudaEventDestroy(r1_copy_ev_);
        r1_copy_ev_ = nullptr;
      }
      if (r1_slab_base_) cudaFree(r1_slab_base_);
      r1_copy_in_flight_ = false;
      r1_inflight_key_ = -1;
      r1_inflight_class_ = -1;
      r1_inflight_r1_slot_ = -1;
      r1_inflight_l2_slot_ = -1;
      cudaSetDevice(cfg_.main_device_id);
    }
    if (l2_slab_base_) {
      if (l2_used_mmap_register_) {
        cudaHostUnregister(l2_slab_base_);
        const std::size_t map_len = align_up(l2_slab_bytes_, 2ULL * 1024ULL * 1024ULL);
        ::munmap(l2_slab_base_, map_len);
      } else {
        cudaFreeHost(l2_slab_base_);
      }
    }
  } else {
    std::free(l1_pinned_base_);
    std::free(l1_slab_base_);
    std::free(l2_slab_base_);
  }
  l1_pinned_base_ = nullptr;
  l1_slab_base_ = nullptr;
  r1_slab_base_ = nullptr;
  l1_staging_base_ = nullptr;
  l2_slab_base_ = nullptr;
  l2_used_mmap_register_ = false;
}

void HybridExpertCache::record_access_and_age(int key) noexcept {
  if (key < 0 || static_cast<std::size_t>(key) >= freq_.size()) return;
  if (cfg_.profile_hits) {
    ++hit_counts_[static_cast<std::size_t>(key)];
  }
  auto& f = freq_[static_cast<std::size_t>(key)];
  if (f < kMaxTinyLfuFreq) ++f;
  if (++total_accesses_ % kFreqAgeInterval == 0) {
    for (auto& v : freq_) {
      v = static_cast<std::uint16_t>(v >> 1);
    }
  }
}

std::size_t HybridExpertCache::preload_pinned_l1(cudaStream_t copy_stream) {
  std::vector<const HybridExpertEntry*> pinned;
  for (const auto& e : manifest_.experts) {
    if (e.pin_l1()) pinned.push_back(&e);
  }
  if (pinned.empty()) return 0;

  std::size_t max_bytes = 0;
  for (const auto* e : pinned) max_bytes = std::max<std::size_t>(max_bytes, e->byte_size);
  const std::size_t stage_stride = align_up(max_bytes + 4096, 4096) + 4096;
  constexpr std::size_t kBatch = 16;

  void* stage_buf = nullptr;
  if (cfg_.enable_cuda_l1) {
    WHALORD_CUDA_CHECK(cudaHostAlloc(&stage_buf, stage_stride * kBatch, cudaHostAllocDefault));
  } else {
    stage_buf = std::aligned_alloc(4096, stage_stride * kBatch);
    if (!stage_buf) throw std::bad_alloc();
  }

  std::size_t vram_off = 0;
  for (std::size_t start = 0; start < pinned.size(); start += kBatch) {
    const std::size_t cnt = std::min(kBatch, pinned.size() - start);
    std::vector<DirectReadRequest> reqs;
    reqs.reserve(cnt);
    for (std::size_t i = 0; i < cnt; ++i) {
      const auto* e = pinned[start + i];
      reqs.push_back({e->file_id, e->byte_offset, e->byte_size,
                      static_cast<std::uint8_t*>(stage_buf) + i * stage_stride});
    }
    stats_.bytes_nvme_read += store_.read_batch_direct(reqs);

    for (std::size_t i = 0; i < cnt; ++i) {
      const auto* e = pinned[start + i];
      const std::size_t lead = static_cast<std::size_t>(e->byte_offset & 4095ULL);
      void* dst = static_cast<std::uint8_t*>(l1_pinned_base_) + vram_off;
      const void* src = static_cast<const std::uint8_t*>(stage_buf) + i * stage_stride + lead;
      if (cfg_.enable_cuda_l1) {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(dst, src, e->byte_size, cudaMemcpyHostToDevice, copy_stream));
      } else {
        std::memcpy(dst, src, e->byte_size);
      }
      stats_.bytes_pcie_h2d += e->byte_size;

      const int key = make_key(e->layer_id, e->expert_id);
      ExpertSlotHandle h;
      h.device_ptr = dst;
      h.host_ptr = nullptr;
      h.rate = e->rate;
      h.byte_size = e->byte_size;
      h.tier_source = 0;
      l1_pinned_map_.emplace(key, h);
      vram_off += align_up(e->byte_size, 4096);
    }
    if (cfg_.enable_cuda_l1) {
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    }
  }

  if (cfg_.enable_cuda_l1) cudaFreeHost(stage_buf);
  else std::free(stage_buf);

  stats_.l1_pinned_count = l1_pinned_map_.size();
  return l1_pinned_map_.size();
}

int HybridExpertCache::allocate_l2_slot(int class_id, int key, std::size_t lead_bytes, bool insert_map) {
  auto& pool = classes_[class_id];
  if (pool.l2_cap == 0) {
    throw std::runtime_error("HybridExpertCache: L2 RAM capacity must be >= 1 slot per size class");
  }

  // Sample up to kVictimSampleWindow LRU-tail entries, skipping slots active in current/reserved epoch,
  // preferring an empty slot first and otherwise the lowest-frequency warm victim (TinyLFU!).
  int best_slot = -1;
  std::uint16_t best_freq = 65535U;
  int scanned = 0;
  for (auto it = pool.l2_lru.rbegin(); it != pool.l2_lru.rend(); ++it) {
    const int s = *it;
    if (pool.l2_slots[s].last_epoch >= batch_epoch_) continue;
    if (pool.l2_slots[s].key == -2) continue;  // Reserved by in-flight async prefetch!
    if (r1_copy_in_flight_ && class_id == r1_inflight_class_ && s == r1_inflight_l2_slot_) continue;
    if (pool.l2_slots[s].key < 0) {
      best_slot = s;
      break;
    }
    const std::uint16_t vf = freq_[static_cast<std::size_t>(pool.l2_slots[s].key)];
    if (best_slot < 0 || vf < best_freq) {
      best_slot = s;
      best_freq = vf;
      if (best_freq <= 1U) break;
    }
    if (++scanned >= kVictimSampleWindow) break;
  }
  if (best_slot < 0) {
    for (auto it = pool.l2_lru.rbegin(); it != pool.l2_lru.rend(); ++it) {
      const int s = *it;
      if (pool.l2_slots[s].key != -2 &&
          !(r1_copy_in_flight_ && class_id == r1_inflight_class_ && s == r1_inflight_l2_slot_)) {
        best_slot = s;
        break;
      }
    }
  }
  if (best_slot < 0) {
    best_slot = pool.l2_lru.back();
  }

  if (pool.l2_slots[best_slot].key >= 0) {
    pool.l2_map.erase(pool.l2_slots[best_slot].key);
  }
  pool.l2_slots[best_slot].key = insert_map ? key : -2;
  pool.l2_slots[best_slot].data_offset = lead_bytes;
  pool.l2_slots[best_slot].last_epoch = batch_epoch_;
  if (insert_map) {
    pool.l2_map[key] = best_slot;
  }
  pool.l2_lru.splice(pool.l2_lru.begin(), pool.l2_lru, pool.l2_slots[best_slot].lru_it);
  return best_slot;
}

void HybridExpertCache::poll_r1_shadow_copy() {
  if (!r1_copy_in_flight_ || !r1_copy_ev_) return;
  WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.sidecar_device_id));
  const cudaError_t q = cudaEventQuery(r1_copy_ev_);
  WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.main_device_id));
  if (q == cudaErrorNotReady) return;
  if (q != cudaSuccess) {
    cudaGetLastError();
  }
  auto& pool = classes_[r1_inflight_class_];
  const int rv = r1_inflight_r1_slot_;
  const int key = r1_inflight_key_;
  // Commit into r1_map ONLY if not already promoted into primary GPU Tier 1A in the meantime!
  if (q == cudaSuccess && pool.l1_map.find(key) == pool.l1_map.end() &&
      pool.r1_map.find(key) == pool.r1_map.end()) {
    pool.r1_slots[rv].key = key;
    pool.r1_slots[rv].last_epoch = batch_epoch_;
    pool.r1_map[key] = rv;
    pool.r1_lru.splice(pool.r1_lru.begin(), pool.r1_lru, pool.r1_slots[rv].lru_it);
  } else {
    pool.r1_slots[rv].key = -1;
  }
  r1_copy_in_flight_ = false;
  r1_inflight_key_ = -1;
  r1_inflight_class_ = -1;
  r1_inflight_r1_slot_ = -1;
  r1_inflight_l2_slot_ = -1;
}

void* HybridExpertCache::place_in_l1_or_stage(
    int class_id,
    int key,
    int l2_slot,
    WeightRate rate,
    std::size_t byte_size,
    const void* host_src,
    std::size_t& staging_cursor,
    cudaStream_t copy_stream,
    cudaStream_t side_copy_stream) {
  auto& pool = classes_[class_id];

  // Duplicate key within the same batch already placed into Tier 1A?
  auto dup = pool.l1_map.find(key);
  if (dup != pool.l1_map.end()) {
    const int s = dup->second;
    pool.l1_slots[s].last_epoch = batch_epoch_;
    pool.l1_lru.splice(pool.l1_lru.begin(), pool.l1_lru, pool.l1_slots[s].lru_it);
    return pool.l1_slots[s].base_ptr;
  }

  // Pick candidate victim in class Tier 1A (primary GPU) pool (skipping slots active in current batch epoch!).
  int victim = -1;
  bool victim_empty = false;
  std::uint16_t victim_freq = 65535U;
  if (pool.l1_cap > 0) {
    int scanned = 0;
    for (auto it = pool.l1_lru.rbegin(); it != pool.l1_lru.rend(); ++it) {
      const int s = *it;
      if (pool.l1_slots[s].last_epoch == batch_epoch_) continue;
      if (pool.l1_slots[s].key < 0) {
        victim = s;
        victim_empty = true;
        break;
      }
      const std::uint16_t vf = freq_[static_cast<std::size_t>(pool.l1_slots[s].key)];
      if (victim < 0 || vf < victim_freq) {
        victim = s;
        victim_freq = vf;
        if (victim_freq == 0U) break;
      }
      if (++scanned >= kVictimSampleWindow) break;
    }
  }

  const std::uint16_t in_freq = freq_[static_cast<std::size_t>(key)];
  const std::size_t aligned_sz = align_up(byte_size, 4096);
  const bool can_stage = (l1_staging_base_ != nullptr) && (staging_cursor + aligned_sz <= l1_staging_bytes_);

  // Check if Tier 1B (sidecar GPU) is ready to accept a ZERO-STALL async background shadow promotion!
  // We NEVER block GPU 1 on GPU 0's narrow PCIe link (e.g. x2): GPU 1 always runs the current token
  // from fast PCIe 4.0 x16 staging, while side_copy_stream quietly populates Tier 1B in the background!
  poll_r1_shadow_copy();
  const bool can_try_remote =
      (!r1_copy_in_flight_) && (r1_copy_ev_ != nullptr) && (pool.r1_cap > 0) &&
      (r1_slab_base_ != nullptr) && (side_copy_stream != nullptr) &&
      (l2_slot >= 0) && is_rtr_rate(rate) &&
      (pool.r1_map.find(key) == pool.r1_map.end()) && (key != r1_inflight_key_);

  int rv = -1;
  bool rv_empty = false;
  std::uint16_t rv_freq = 65535U;
  if (can_try_remote) {
    int scanned = 0;
    for (auto it = pool.r1_lru.rbegin(); it != pool.r1_lru.rend(); ++it) {
      const int s = *it;
      if (pool.r1_slots[s].last_epoch == batch_epoch_) continue;
      if (pool.r1_slots[s].key == -2) continue;
      if (pool.r1_slots[s].key < 0) {
        rv = s;
        rv_empty = true;
        break;
      }
      const std::uint16_t vf = freq_[static_cast<std::size_t>(pool.r1_slots[s].key)];
      if (rv < 0 || vf < rv_freq) {
        rv = s;
        rv_freq = vf;
        if (rv_freq == 0U) break;
      }
      if (++scanned >= kVictimSampleWindow) break;
    }
  }

  // Admission hierarchy:
  //   1. Fill empty primary GPU Tier 1A slots first (1,008 GB/s GDDR6X)
  //   2. Once primary GPU Tier 1A is full, shadow-fill empty sidecar GPU Tier 1B slots (448 GB/s) in background
  //      while executing current token via fast primary GPU staging (ZERO PCIe x2 stall!)
  //   3. Hotter than primary GPU victim -> admit to primary GPU Tier 1A
  //   4. Otherwise if hotter than sidecar GPU victim -> shadow-promote to sidecar GPU Tier 1B + execute on primary GPU staging!
  const bool fill_1b_empty = (can_try_remote && rv >= 0 && rv_empty && !victim_empty && can_stage);
  const bool admit_1a =
      !fill_1b_empty && (victim >= 0) &&
      (victim_empty || !can_stage || (in_freq > victim_freq) || (in_freq >= 2U && in_freq == victim_freq));

  void* dst_dev = nullptr;
  if (admit_1a) {
    if (pool.l1_slots[victim].key >= 0) {
      pool.l1_map.erase(pool.l1_slots[victim].key);
    }
    pool.l1_slots[victim].key = key;
    pool.l1_slots[victim].last_epoch = batch_epoch_;
    pool.l1_map[key] = victim;
    pool.l1_lru.splice(pool.l1_lru.begin(), pool.l1_lru, pool.l1_slots[victim].lru_it);
    dst_dev = pool.l1_slots[victim].base_ptr;
  } else {
    // Queue non-blocking background shadow promotion to sidecar GPU Tier 1B ONLY when:
    //   - Tier 1B still has empty slots (`rv_empty`), OR
    //   - Incoming expert is STRICTLY much hotter (`in_freq >= rv_freq + 2`) than the sidecar GPU victim!
    // Strong hysteresis prevents useless 10 MB PCIe 3.0 x2 churn once Tier 1B is warm, keeping
    // the x2 link 99% idle for instant 20 KiB activations and 512 B INT8 KV writes!
    if (can_try_remote && rv >= 0 &&
        (rv_empty || (in_freq >= static_cast<std::uint16_t>(rv_freq + 2U)))) {
      if (pool.r1_slots[rv].key >= 0) {
        pool.r1_map.erase(pool.r1_slots[rv].key);
      }
      pool.r1_slots[rv].key = -2;  // Reserved until r1_copy_ev_ signals completion!
      pool.r1_slots[rv].last_epoch = batch_epoch_;
      r1_copy_in_flight_ = true;
      r1_inflight_key_ = key;
      r1_inflight_class_ = class_id;
      r1_inflight_r1_slot_ = rv;
      r1_inflight_l2_slot_ = l2_slot;
      WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.sidecar_device_id));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          pool.r1_slots[rv].base_ptr, host_src, byte_size, cudaMemcpyHostToDevice, side_copy_stream));
      WHALORD_CUDA_CHECK(cudaEventRecord(r1_copy_ev_, side_copy_stream));
      WHALORD_CUDA_CHECK(cudaSetDevice(cfg_.main_device_id));
      stats_.bytes_pcie_h2d += byte_size;
    }

    if (can_stage) {
      dst_dev = l1_staging_base_ + staging_cursor;
      staging_cursor += aligned_sz;
    } else if (victim >= 0) {
      if (pool.l1_slots[victim].key >= 0) pool.l1_map.erase(pool.l1_slots[victim].key);
      pool.l1_slots[victim].key = key;
      pool.l1_slots[victim].last_epoch = batch_epoch_;
      pool.l1_map[key] = victim;
      pool.l1_lru.splice(pool.l1_lru.begin(), pool.l1_lru, pool.l1_slots[victim].lru_it);
      dst_dev = pool.l1_slots[victim].base_ptr;
    } else {
      throw std::runtime_error("HybridExpertCache: no L1 cache or staging slot available");
    }
  }

  if (cfg_.enable_cuda_l1) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(dst_dev, host_src, byte_size, cudaMemcpyHostToDevice, copy_stream));
  } else {
    std::memcpy(dst_dev, host_src, byte_size);
  }
  stats_.bytes_pcie_h2d += byte_size;
  return dst_dev;
}

void HybridExpertCache::wait_prefetch_l2() {
  {
    std::unique_lock<std::mutex> lk(prefetch_mu_);
    prefetch_done_cv_.wait(lk, [&] { return !prefetch_has_job_ && !prefetch_busy_; });
    stats_.bytes_nvme_read += prefetch_bytes_;
    prefetch_bytes_ = 0;
  }
  for (const auto& [key, pf] : inflight_prefetch_) {
    auto& pool = classes_[pf.class_id];
    auto& slot = pool.l2_slots[pf.l2_slot];
    slot.key = pf.key;
    slot.data_offset = pf.lead_bytes;
    slot.last_epoch = batch_epoch_;
    pool.l2_map[pf.key] = pf.l2_slot;
    pool.l2_lru.splice(pool.l2_lru.begin(), pool.l2_lru, slot.lru_it);
  }
  inflight_prefetch_.clear();
}

void HybridExpertCache::start_prefetch_l2_async(const std::vector<std::pair<int, int>>& expert_ids) {
  wait_prefetch_l2();
  if (expert_ids.empty()) return;

  std::vector<DirectReadRequest> reqs;
  reqs.reserve(expert_ids.size());
  for (const auto& [lid, eid] : expert_ids) {
    const int key = make_key(lid, eid);
    if (l1_pinned_map_.find(key) != l1_pinned_map_.end()) continue;
    if (inflight_prefetch_.find(key) != inflight_prefetch_.end()) continue;
    const HybridExpertEntry& entry = manifest_.expert(lid, eid);
    const int cid = class_for_size(entry.byte_size);
    auto& pool = classes_[cid];
    if (pool.l2_cap == 0) continue;
    if (pool.l1_map.find(key) != pool.l1_map.end()) continue;
    if (pool.r1_map.find(key) != pool.r1_map.end()) continue;
    if (pool.l2_map.find(key) != pool.l2_map.end()) continue;

    const std::size_t lead = static_cast<std::size_t>(entry.byte_offset & 4095ULL);
    const int l2_slot = allocate_l2_slot(cid, key, lead, /*insert_map=*/false);
    inflight_prefetch_[key] = {key, cid, l2_slot, lead};
    reqs.push_back({entry.file_id, entry.byte_offset, entry.byte_size, pool.l2_slots[l2_slot].base_ptr});
  }
  if (reqs.empty()) return;

  {
    std::lock_guard<std::mutex> lk(prefetch_mu_);
    prefetch_reqs_ = std::move(reqs);
    prefetch_has_job_ = true;
  }
  prefetch_cv_.notify_one();
}

void HybridExpertCache::begin_acquire_batch(
    const std::vector<std::pair<int, int>>& expert_ids,
    BatchAcquirePlan& plan,
    cudaStream_t copy_stream,
    cudaStream_t side_copy_stream,
    bool allow_remote_l1) {
  ++batch_epoch_;
  poll_r1_shadow_copy();
  plan.handles.resize(expert_ids.size());
  plan.hit_indices.clear();
  plan.remote_hit_indices.clear();
  plan.miss_indices.clear();
  plan.remote_miss_indices.clear();
  plan.pending_l3.clear();
  plan.pending_prefetched.clear();
  plan.nvme_reqs.clear();
  plan.staging_cursor = 0;
  plan.any_h2d_queued = false;
  plan.any_remote_h2d_queued = false;

  struct PendingL2Hit {
    std::size_t out_idx;
    int key;
    int class_id;
    int l2_slot;
    const void* host_ptr;
    const HybridExpertEntry* entry;
  };
  std::vector<PendingL2Hit> l2_hits;

  // Pass 1A: Resolve ALL Tier 0 + Tier 1A (primary GPU) + Tier 1B (sidecar GPU) hits FIRST!
  for (std::size_t i = 0; i < expert_ids.size(); ++i) {
    const int lid = expert_ids[i].first;
    const int eid = expert_ids[i].second;
    const int key = make_key(lid, eid);
    record_access_and_age(key);

    // Tier 0: L1 Pinned (primary GPU Hot-MXFP4)
    auto pin_it = l1_pinned_map_.find(key);
    if (pin_it != l1_pinned_map_.end()) {
      ++stats_.l1_pinned_hits;
      plan.handles[i] = pin_it->second;
      plan.hit_indices.push_back(i);
      continue;
    }

    const HybridExpertEntry& entry = manifest_.expert(lid, eid);
    const int cid = class_for_size(entry.byte_size);
    auto& pool = classes_[cid];

    // Tier 1A: primary GPU Size-Classed Dynamic L1
    auto l1_it = pool.l1_map.find(key);
    if (l1_it != pool.l1_map.end()) {
      ++stats_.l1_lru_hits;
      const int s = l1_it->second;
      pool.l1_slots[s].last_epoch = batch_epoch_;
      pool.l1_lru.splice(pool.l1_lru.begin(), pool.l1_lru, pool.l1_slots[s].lru_it);
      plan.handles[i] = {pool.l1_slots[s].base_ptr, nullptr, entry.rate, entry.byte_size, 1};
      plan.hit_indices.push_back(i);
      continue;
    }

    // Tier 1B: sidecar GPU Remote L1 Co-Processor (active for K < 16 decode; bypassed in large-batch
    // prefill when L2 RAM has a copy so primary GPU runs at 25 GB/s + Tensor Cores without sidecar GPU stalls!).
    auto r1_it = pool.r1_map.find(key);
    if (allow_remote_l1 && r1_it != pool.r1_map.end()) {
      ++stats_.l1_remote_hits;
      const int s = r1_it->second;
      pool.r1_slots[s].last_epoch = batch_epoch_;
      pool.r1_lru.splice(pool.r1_lru.begin(), pool.r1_lru, pool.r1_slots[s].lru_it);
      plan.handles[i] = {pool.r1_slots[s].base_ptr, nullptr, entry.rate, entry.byte_size, 4};
      plan.remote_hit_indices.push_back(i);
      continue;
    }

    // Tier 2: L2 Size-Classed Pinned Host RAM
    auto l2_it = pool.l2_map.find(key);
    if (l2_it != pool.l2_map.end()) {
      ++stats_.l2_ram_hits;
      const int s = l2_it->second;
      pool.l2_slots[s].last_epoch = batch_epoch_;
      pool.l2_lru.splice(pool.l2_lru.begin(), pool.l2_lru, pool.l2_slots[s].lru_it);
      const void* host_ptr = static_cast<const std::uint8_t*>(pool.l2_slots[s].base_ptr) + pool.l2_slots[s].data_offset;
      l2_hits.push_back({i, key, cid, s, host_ptr, &entry});
      continue;
    }

    // Fallback: if allow_remote_l1==false and expert aged out of L2, still hit Tier 1B instead of L3 NVMe!
    if (!allow_remote_l1 && r1_it != pool.r1_map.end()) {
      ++stats_.l1_remote_hits;
      const int s = r1_it->second;
      pool.r1_slots[s].last_epoch = batch_epoch_;
      pool.r1_lru.splice(pool.r1_lru.begin(), pool.r1_lru, pool.r1_slots[s].lru_it);
      plan.handles[i] = {pool.r1_slots[s].base_ptr, nullptr, entry.rate, entry.byte_size, 4};
      plan.remote_hit_indices.push_back(i);
      continue;
    }

    // Tier 2.5: Already in-flight via async lookahead NVMe prefetch!
    auto pf_it = inflight_prefetch_.find(key);
    if (pf_it != inflight_prefetch_.end()) {
      ++stats_.l2_ram_hits;
      const auto& pf = pf_it->second;
      plan.pending_prefetched.push_back({i, key, pf.class_id, pf.l2_slot, pf.lead_bytes, &entry});
      continue;
    }

    // Tier 3: L3 NVMe Miss -> reserve a race-free 4K-aligned L2 slot now!
    ++stats_.l3_nvme_misses;
    const std::size_t lead = static_cast<std::size_t>(entry.byte_offset & 4095ULL);
    const int l2_slot = allocate_l2_slot(cid, key, lead, /*insert_map=*/true);
    plan.nvme_reqs.push_back({entry.file_id, entry.byte_offset, entry.byte_size, pool.l2_slots[l2_slot].base_ptr});
    plan.pending_l3.push_back({i, key, cid, l2_slot, lead, &entry});
  }

  // Pass 1B: IMMEDIATELY fire fast PCIe 4.0 x16 H2D DMAs to primary GPU (+ optional non-blocking background
  //          shadow promotion into sidecar GPU Tier 1B — ZERO stalls on GPU 0's narrow PCIe link!)
  for (const auto& h : l2_hits) {
    void* dst_dev = place_in_l1_or_stage(
        h.class_id, h.key, h.l2_slot, h.entry->rate, h.entry->byte_size, h.host_ptr,
        plan.staging_cursor, copy_stream, side_copy_stream);
    plan.handles[h.out_idx] = {dst_dev, h.host_ptr, h.entry->rate, h.entry->byte_size, 2};
    plan.miss_indices.push_back(h.out_idx);
    plan.any_h2d_queued = true;
  }
}

void HybridExpertCache::finish_acquire_batch(
    BatchAcquirePlan& plan,
    cudaStream_t copy_stream,
    cudaStream_t side_copy_stream) {
  // Always drain in-flight lookahead prefetch BEFORE issuing synchronous store_.read_batch_direct,
  // since IoUringStore::read_batch_direct uses a single shared worker generation!
  if (!plan.pending_prefetched.empty() || !plan.nvme_reqs.empty()) {
    wait_prefetch_l2();
  }
  if (!plan.nvme_reqs.empty()) {
    stats_.bytes_nvme_read += store_.read_batch_direct(plan.nvme_reqs);
  }

  auto dispatch_pending = [&](const BatchAcquirePlan::PendingL3& m, int base_tier) {
    const auto& slot = classes_[m.class_id].l2_slots[m.l2_slot];
    const void* host_ptr = static_cast<const std::uint8_t*>(slot.base_ptr) + m.lead_bytes;
    void* dst_dev = place_in_l1_or_stage(
        m.class_id, m.key, m.l2_slot, m.entry->rate, m.entry->byte_size, host_ptr,
        plan.staging_cursor, copy_stream, side_copy_stream);
    plan.handles[m.out_idx] = {dst_dev, host_ptr, m.entry->rate, m.entry->byte_size, base_tier};
    plan.miss_indices.push_back(m.out_idx);
    plan.any_h2d_queued = true;
  };
  for (const auto& m : plan.pending_prefetched) dispatch_pending(m, 2);
  for (const auto& m : plan.pending_l3) dispatch_pending(m, 3);
}

void HybridExpertCache::acquire_batch(
    const std::vector<std::pair<int, int>>& expert_ids,
    std::vector<ExpertSlotHandle>& out_handles,
    cudaStream_t copy_stream) {
  BatchAcquirePlan plan;
  begin_acquire_batch(expert_ids, plan, copy_stream);
  finish_acquire_batch(plan, copy_stream);
  out_handles = std::move(plan.handles);
}

std::vector<HotExpertProfileEntry> HybridExpertCache::top_hot_experts(std::size_t max_count) const {
  std::vector<HotExpertProfileEntry> out;
  out.reserve(hit_counts_.size());
  for (int l = 0; l < n_layers_; ++l) {
    for (int e = 0; e < n_experts_per_layer_; ++e) {
      const std::uint64_t h = hit_counts_[static_cast<std::size_t>(l) * n_experts_per_layer_ + e];
      if (h > 0) {
        out.push_back({static_cast<std::uint16_t>(l), static_cast<std::uint16_t>(e), h});
      }
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return (a.hits != b.hits) ? (a.hits > b.hits)
                              : (a.layer_id != b.layer_id ? a.layer_id < b.layer_id : a.expert_id < b.expert_id);
  });
  if (out.size() > max_count) out.resize(max_count);
  return out;
}

void HybridExpertCache::export_hot_profile_json(const std::string& path, std::size_t max_count) const {
  const auto top = top_hot_experts(max_count);
  nlohmann::json j;
  j["format"] = "whalord-hot-profile-v1";
  j["n_layers"] = n_layers_;
  j["n_routed_experts"] = n_experts_per_layer_;
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& t : top) {
    arr.push_back({{"layer", t.layer_id}, {"expert", t.expert_id}, {"hits", t.hits}});
  }
  j["experts"] = std::move(arr);
  std::ofstream ofs(path);
  if (!ofs) throw std::runtime_error("export_hot_profile_json: failed to open " + path);
  ofs << j.dump(2) << "\n";
}

void HybridExpertCache::fill_layer_residency_mask(
    int layer_id, std::uint8_t* out_mask, bool include_l2, bool include_remote_l1) const noexcept {
  for (int e = 0; e < n_experts_per_layer_; ++e) {
    const int key = make_key(layer_id, e);
    // Tier encoding: 2 = L1 VRAM (primary GPU pinned / primary GPU L1A / optional sidecar GPU L1B), 1 = L2 RAM, 0 = L3 NVMe.
    std::uint8_t tier = (l1_pinned_map_.find(key) != l1_pinned_map_.end()) ? 2u : 0u;
    if (tier == 0u) {
      const auto& entry = manifest_.expert(layer_id, e);
      auto cit = size_to_class_.find(entry.byte_size);
      if (cit != size_to_class_.end()) {
        const auto& pool = classes_[cit->second];
        if (pool.l1_map.find(key) != pool.l1_map.end() ||
            (include_remote_l1 && pool.r1_map.find(key) != pool.r1_map.end())) {
          tier = 2u;
        } else if (include_l2 &&
                   (pool.l2_map.find(key) != pool.l2_map.end() ||
                    inflight_prefetch_.find(key) != inflight_prefetch_.end())) {
          tier = 1u;
        }
      }
    }
    out_mask[e] = tier;
  }
}

void HybridExpertCache::reset_stats() noexcept {
  stats_.l1_pinned_hits = 0;
  stats_.l1_lru_hits = 0;
  stats_.l1_remote_hits = 0;
  stats_.l2_ram_hits = 0;
  stats_.l3_nvme_misses = 0;
  stats_.bytes_pcie_h2d = 0;
  stats_.bytes_nvme_read = 0;
}

}  // namespace whalord
