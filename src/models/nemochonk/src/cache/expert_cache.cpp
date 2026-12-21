#include "cache/expert_cache.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "core/lechaton_cuda_check.h"

namespace lechaton {

namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

constexpr std::size_t kL1ChunkSlots = 64;

// Strata v0.2.36 empirically measured Zipf skew priority weights for NemoChonk's 28 MoE layers:
// early layers (0..5) exhibit markedly sharper Zipf concentration and earn ~1.3-1.4x residency weight.
constexpr float kLayerSlotWeights[28] = {
    1.40f, 1.38f, 1.35f, 1.32f, 1.30f, 1.28f,
    1.15f, 1.12f, 1.10f, 1.08f, 1.05f, 1.03f,
    1.00f, 1.00f, 1.00f, 1.00f, 0.98f, 0.98f,
    0.96f, 0.96f, 0.94f, 0.94f, 0.92f, 0.92f,
    0.90f, 0.90f, 0.88f, 0.88f};

}  // namespace

float Mxfp4ExpertCache::layer_slot_weight(int moe_layer_idx) const noexcept {
  if (!cfg_.layer_weighted_lfu || moe_layer_idx < 0) return 1.0f;
  if (moe_layer_idx < 28) return kLayerSlotWeights[moe_layer_idx];
  return 1.0f;
}

Mxfp4ExpertCache::Mxfp4ExpertCache(const CheckpointManifest& manifest, const ExpertCacheConfig& cfg)
    : manifest_(manifest),
      cfg_(cfg),
      store_(cfg.io_queue_depth, cfg.use_o_direct, cfg.io_threads) {
  n_moe_layers_ = manifest.total_moe_layers_with_mtp;
  if (n_moe_layers_ <= 0) {
    n_moe_layers_ = manifest.config.num_moe_layers;
  }
  n_experts_per_layer_ = manifest.config.moe.num_experts;
  expert_bytes_ = manifest.config.moe.expert_mxfp4_bytes();
  l1_stride_ = align_up(expert_bytes_, 256ULL);
  // Extra 4096 B padding for zero-copy 4 KiB-aligned O_DIRECT leading offset
  l2_stride_ = align_up(expert_bytes_ + 4096ULL, 4096ULL);

  const std::size_t total_experts =
      static_cast<std::size_t>(n_moe_layers_) * static_cast<std::size_t>(n_experts_per_layer_);
  freq_.assign(total_experts, 0);
  hit_counts_.assign(total_experts, 0);

  if (manifest.weights_present_on_disk && !manifest.backing_files.empty()) {
    store_.open_files(manifest.backing_files);
  }
  allocate_pools();
  start_l3_worker();
}

Mxfp4ExpertCache::~Mxfp4ExpertCache() {
  stop_l3_worker();
  free_pools();
}

void Mxfp4ExpertCache::set_l1_ptr_mirror(int key, void* ptr) noexcept {
  if (!h_l1_ptrs_ || key < 0) return;
  const std::size_t total =
      static_cast<std::size_t>(n_moe_layers_) * static_cast<std::size_t>(n_experts_per_layer_);
  if (static_cast<std::size_t>(key) >= total) return;
  if (h_l1_ptrs_[key] != ptr) {
    h_l1_ptrs_[key] = ptr;
    const int layer = key_to_layer(key);
    if (layer >= 0 && layer < 64) {
      l1_ptrs_dirty_mask_ |= (1ULL << static_cast<unsigned>(layer));
    }
  }
}

void Mxfp4ExpertCache::start_l3_worker() {
  l3_stop_ = false;
  l3_has_job_ = false;
  l3_job_done_ = true;
  l3_thread_ = std::thread([this]() {
    while (true) {
      std::vector<DirectReadRequest> reqs;
      {
        std::unique_lock<std::mutex> lk(l3_mu_);
        l3_cv_.wait(lk, [this]() { return l3_stop_ || l3_has_job_; });
        if (l3_stop_) return;
        reqs = std::move(l3_job_reqs_);
        l3_has_job_ = false;
      }
      std::size_t bytes = 0;
      std::exception_ptr exc;
      try {
        bytes = store_.read_batch_direct(reqs);
      } catch (...) {
        exc = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(l3_mu_);
        l3_job_bytes_ = bytes;
        l3_job_exc_ = exc;
        l3_job_done_ = true;
      }
      l3_cv_.notify_all();
    }
  });
}

void Mxfp4ExpertCache::stop_l3_worker() {
  if (l3_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(l3_mu_);
      l3_stop_ = true;
    }
    l3_cv_.notify_all();
    l3_thread_.join();
  }
}

void Mxfp4ExpertCache::submit_l3_async(const std::vector<DirectReadRequest>& reqs) {
  {
    std::lock_guard<std::mutex> lk(l3_mu_);
    l3_job_reqs_ = reqs;
    l3_job_bytes_ = 0;
    l3_job_exc_ = nullptr;
    l3_job_done_ = false;
    l3_has_job_ = true;
  }
  l3_cv_.notify_one();
}

std::size_t Mxfp4ExpertCache::wait_l3_async() {
  std::unique_lock<std::mutex> lk(l3_mu_);
  l3_cv_.wait(lk, [this]() { return l3_job_done_; });
  if (l3_job_exc_) {
    auto ex = l3_job_exc_;
    l3_job_exc_ = nullptr;
    std::rethrow_exception(ex);
  }
  return l3_job_bytes_;
}

void Mxfp4ExpertCache::allocate_pools() {
  LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));

  const std::size_t total_experts =
      static_cast<std::size_t>(n_moe_layers_) * static_cast<std::size_t>(n_experts_per_layer_);
  const std::size_t staging_slots = std::max<std::size_t>(16, cfg_.l1_staging_slots);
  const std::size_t staging_bytes = staging_slots * l1_stride_;

  if (cfg_.l1_vram_bytes > staging_bytes) {
    const std::size_t raw_l1 = (cfg_.l1_vram_bytes - staging_bytes) / l1_stride_;
    // Reserve 32 swap slots when L1 is large enough so H2D & D2H run full-duplex on PCIe 4.0 x16!
    if (raw_l1 >= 128 && raw_l1 < total_experts) {
      l1_swap_cap_ = 32;
      l1_cap_ = std::min(total_experts, raw_l1 - l1_swap_cap_);
    } else {
      l1_swap_cap_ = 0;
      l1_cap_ = std::min(total_experts, raw_l1);
    }
  } else {
    l1_cap_ = 0;
    l1_swap_cap_ = 0;
  }
  const std::size_t total_l1_phys = l1_cap_ + l1_swap_cap_;
  initial_l1_phys_slots_ = total_l1_phys;
  initial_l1_swap_cap_ = l1_swap_cap_;

  l1_staging_bytes_ = staging_slots * l1_stride_;
  LECHATON_CUDA_CHECK(cudaMalloc(&l1_staging_, l1_staging_bytes_));

  // Device-side L1 residency pointer mirror (`[total_experts]`)
  if (total_experts > 0) {
    LECHATON_CUDA_CHECK(cudaHostAlloc(
        reinterpret_cast<void**>(&h_l1_ptrs_), total_experts * sizeof(void*),
        cudaHostAllocPortable));
    std::memset(h_l1_ptrs_, 0, total_experts * sizeof(void*));
    LECHATON_CUDA_CHECK(cudaMalloc(&d_l1_ptrs_, total_experts * sizeof(void*)));
    LECHATON_CUDA_CHECK(cudaMemset(d_l1_ptrs_, 0, total_experts * sizeof(void*)));
    l1_ptrs_dirty_mask_ = 0;
  }

  // Allocate L1A in 64-slot (~204 MiB) chunks so tail chunks can be returned to CUDA dynamically
  // if the DSA KV cache expands toward 1M tokens, and restored on reset_state().
  l1_chunks_.clear();
  l1_slots_.resize(total_l1_phys);
  for (std::size_t first = 0; first < total_l1_phys; first += kL1ChunkSlots) {
    const std::size_t n = std::min(kL1ChunkSlots, total_l1_phys - first);
    std::uint8_t* ptr = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&ptr, n * l1_stride_));
    l1_chunks_.push_back(L1Chunk{ptr, first, n});
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t i = first + j;
      l1_slots_[i].key = -1;
      l1_slots_[i].base_ptr = ptr + j * l1_stride_;
      if (i < l1_cap_) {
        l1_lru_.push_back(static_cast<int>(i));
        l1_slots_[i].lru_it = std::prev(l1_lru_.end());
        l1_slots_[i].in_lru = true;
      } else {
        l1_slots_[i].in_lru = false;
        l1_free_.push_back(static_cast<int>(i));
      }
    }
  }

  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&d2h_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_prev_ev_, cudaEventDisableTiming));
  d2h_in_flight_ = false;
  h2d_prev_recorded_ = false;

  // Optional secondary GPU L1B slab (only allocated if sidecar_l1_bytes > 0 and caller didn't
  // instead use external PeerExpertPool).
  if (cfg_.sidecar_device >= 0 && cfg_.sidecar_device != cfg_.primary_device &&
      cfg_.sidecar_l1_bytes >= l1_stride_) {
    LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.sidecar_device));
    r1_cap_ = std::min(total_experts, cfg_.sidecar_l1_bytes / l1_stride_);
    r1_slab_bytes_ = r1_cap_ * l1_stride_;
    LECHATON_CUDA_CHECK(cudaMalloc(&r1_slab_, r1_slab_bytes_));
    r1_slots_.resize(r1_cap_);
    for (std::size_t i = 0; i < r1_cap_; ++i) {
      r1_slots_[i].key = -1;
      r1_slots_[i].base_ptr = r1_slab_ + i * l1_stride_;
      r1_lru_.push_back(static_cast<int>(i));
      r1_slots_[i].lru_it = std::prev(r1_lru_.end());
    }
    LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  }

  // L2 Split Pinned + Pageable Host RAM (strictly exclusive with L1A!).
  // Step down the CUDA-pinned fraction gracefully if cudaHostRegister fails (e.g. RLIMIT_MEMLOCK),
  // backing the remainder with 4 KiB-aligned pageable RAM instead of losing all pinned DMA speed!
  const std::size_t max_l2_needed = (total_experts > l1_cap_) ? (total_experts - l1_cap_) : 0;
  l2_cap_ = std::min(max_l2_needed, cfg_.l2_ram_bytes / l2_stride_);
  l2_bounce_cap_ = 96;
  const std::size_t total_l2_phys = l2_cap_ + l2_bounce_cap_;
  std::size_t pinned_slots = 0;
  std::size_t pageable_slots = 0;
  if (total_l2_phys > 0) {
    // Try pinning full pool, then 75%, 50%, 25%, 12.5%, then bounce-only.
    const std::size_t candidates[6] = {
        total_l2_phys,
        std::max<std::size_t>(l2_bounce_cap_, (total_l2_phys * 3u) / 4u),
        std::max<std::size_t>(l2_bounce_cap_, total_l2_phys / 2u),
        std::max<std::size_t>(l2_bounce_cap_, total_l2_phys / 4u),
        std::max<std::size_t>(l2_bounce_cap_, total_l2_phys / 8u),
        l2_bounce_cap_};
    for (std::size_t cand : candidates) {
      if (cand == 0) continue;
      const std::size_t bytes = cand * l2_stride_;
      void* mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (mem == MAP_FAILED) continue;
      if (cudaHostRegister(mem, bytes, cudaHostRegisterPortable) == cudaSuccess) {
        l2_pinned_slab_ = static_cast<std::uint8_t*>(mem);
        l2_pinned_slab_bytes_ = bytes;
        l2_pinned_used_mmap_ = true;
        pinned_slots = cand;
        break;
      }
      cudaGetLastError();
      ::munmap(mem, bytes);
    }

    pageable_slots = total_l2_phys - pinned_slots;
    if (pageable_slots > 0) {
      l2_pageable_slab_bytes_ = pageable_slots * l2_stride_;
      void* p = nullptr;
      if (::posix_memalign(&p, 4096, l2_pageable_slab_bytes_) != 0 || !p) {
        // Shrink pageable overflow gracefully if system RAM is tight
        pageable_slots = 0;
        l2_pageable_slab_bytes_ = 0;
        if (pinned_slots == 0) {
          throw std::runtime_error("Mxfp4ExpertCache: failed to allocate L2 host RAM");
        }
      } else {
        l2_pageable_slab_ = static_cast<std::uint8_t*>(p);
      }
    }

    const std::size_t actual_total = pinned_slots + pageable_slots;
    l2_bounce_cap_ = std::min(l2_bounce_cap_, actual_total);
    l2_cap_ = actual_total - l2_bounce_cap_;
    l2_slots_.resize(actual_total);

    // Put bounce slots FIRST inside the pinned region (indices [0 .. l2_bounce_cap_-1]) so
    // O_DIRECT L3->L1 bypass and full-duplex D2H swaps ALWAYS hit pinned DMA memory!
    // Remaining pinned slots + pageable overflow slots form the L2 cache [l2_bounce_cap_ .. end).
    std::size_t cur = 0;
    for (std::size_t i = 0; i < pinned_slots; ++i, ++cur) {
      l2_slots_[cur].key = -1;
      l2_slots_[cur].base_ptr = l2_pinned_slab_ + i * l2_stride_;
      l2_slots_[cur].is_pinned = true;
    }
    for (std::size_t i = 0; i < pageable_slots; ++i, ++cur) {
      l2_slots_[cur].key = -1;
      l2_slots_[cur].base_ptr = l2_pageable_slab_ + i * l2_stride_;
      l2_slots_[cur].is_pinned = false;
    }
    for (std::size_t i = 0; i < actual_total; ++i) {
      if (i < l2_bounce_cap_) {
        l2_free_.push_back(static_cast<int>(i));
      } else {
        l2_lru_.push_back(static_cast<int>(i));
        l2_slots_[i].lru_it = std::prev(l2_lru_.end());
      }
    }
  }

  stats_.l1_slots = l1_cap_;
  stats_.l1_remote_slots = r1_cap_;
  stats_.l2_slots = l2_cap_;
  stats_.l2_pinned_slots = (pinned_slots > l2_bounce_cap_) ? (pinned_slots - l2_bounce_cap_) : 0;
  stats_.l2_pageable_slots = pageable_slots;
  stats_.staging_slots = staging_slots;
  stats_.mtp_pinned_slots = 0;
}

void Mxfp4ExpertCache::free_pools() {
  if (d2h_stream_) {
    cudaSetDevice(cfg_.primary_device);
    cudaStreamSynchronize(d2h_stream_);
    cudaStreamDestroy(d2h_stream_);
    d2h_stream_ = nullptr;
  }
  if (d2h_done_ev_) {
    cudaEventDestroy(d2h_done_ev_);
    d2h_done_ev_ = nullptr;
  }
  if (h2d_prev_ev_) {
    cudaEventDestroy(h2d_prev_ev_);
    h2d_prev_ev_ = nullptr;
  }
  if (h_l1_ptrs_) {
    cudaFreeHost(h_l1_ptrs_);
    h_l1_ptrs_ = nullptr;
  }
  if (d_l1_ptrs_) {
    cudaSetDevice(cfg_.primary_device);
    cudaFree(d_l1_ptrs_);
    d_l1_ptrs_ = nullptr;
  }
  if (mtp_pinned_slab_) {
    cudaSetDevice(cfg_.primary_device);
    cudaFree(mtp_pinned_slab_);
    mtp_pinned_slab_ = nullptr;
    mtp_pinned_slab_bytes_ = 0;
  }
  if (d_mtp_ptrs_) {
    cudaSetDevice(cfg_.primary_device);
    cudaFree(d_mtp_ptrs_);
    d_mtp_ptrs_ = nullptr;
  }
  if (d_mtp_res_mask_) {
    cudaSetDevice(cfg_.primary_device);
    cudaFree(d_mtp_res_mask_);
    d_mtp_res_mask_ = nullptr;
  }
  if (!l1_chunks_.empty() || l1_staging_) {
    cudaSetDevice(cfg_.primary_device);
    for (auto& c : l1_chunks_) {
      if (c.ptr) cudaFree(c.ptr);
    }
    l1_chunks_.clear();
    if (l1_staging_) {
      cudaFree(l1_staging_);
      l1_staging_ = nullptr;
      l1_staging_bytes_ = 0;
    }
  }
  if (r1_slab_) {
    cudaSetDevice(cfg_.sidecar_device);
    cudaFree(r1_slab_);
    r1_slab_ = nullptr;
    cudaSetDevice(cfg_.primary_device);
  }
  if (l2_pinned_slab_) {
    if (l2_pinned_used_mmap_) {
      cudaHostUnregister(l2_pinned_slab_);
      ::munmap(l2_pinned_slab_, l2_pinned_slab_bytes_);
    } else {
      std::free(l2_pinned_slab_);
    }
    l2_pinned_slab_ = nullptr;
    l2_pinned_slab_bytes_ = 0;
  }
  if (l2_pageable_slab_) {
    std::free(l2_pageable_slab_);
    l2_pageable_slab_ = nullptr;
    l2_pageable_slab_bytes_ = 0;
  }
}

void Mxfp4ExpertCache::record_access_and_age(int key) noexcept {
  if (key < 0 || static_cast<std::size_t>(key) >= freq_.size()) return;
  if (freq_[static_cast<std::size_t>(key)] < 65535u) {
    ++freq_[static_cast<std::size_t>(key)];
  }
  ++hit_counts_[static_cast<std::size_t>(key)];
  if ((++total_accesses_ & 65535ULL) == 0) {
    for (auto& f : freq_) f >>= 1;
  }
}

void Mxfp4ExpertCache::reclaim_retired_l2_slots() noexcept {
  for (int s : l2_retiring_prev_) {
    l2_slots_[static_cast<std::size_t>(s)].key = -1;
    l2_slots_[static_cast<std::size_t>(s)].d2h_pending = false;
    if (l2_slots_[static_cast<std::size_t>(s)].is_pinned) {
      l2_free_.push_front(s);
    } else {
      l2_free_.push_back(s);
    }
  }
  l2_retiring_prev_.clear();
  l2_retiring_prev_.swap(l2_retiring_cur_);
}

void Mxfp4ExpertCache::reclaim_completed_d2h_slots() noexcept {
  if (!d2h_in_flight_) return;
  if (cudaEventQuery(d2h_done_ev_) == cudaSuccess) {
    for (int s : l1_retiring_) {
      l1_slots_[static_cast<std::size_t>(s)].key = -1;
      l1_slots_[static_cast<std::size_t>(s)].in_lru = false;
      l1_free_.push_back(s);
    }
    l1_retiring_.clear();
    for (int ls : l2_d2h_targets_) {
      l2_slots_[static_cast<std::size_t>(ls)].d2h_pending = false;
    }
    l2_d2h_targets_.clear();
    d2h_in_flight_ = false;
  }
}

int Mxfp4ExpertCache::pop_free_l2_slot(bool prefer_pinned) {
  if (l2_free_.empty()) return -1;
  if (prefer_pinned && !l2_slots_[static_cast<std::size_t>(l2_free_.front())].is_pinned) {
    for (auto it = l2_free_.begin(); it != l2_free_.end(); ++it) {
      if (l2_slots_[static_cast<std::size_t>(*it)].is_pinned) {
        const int s = *it;
        l2_free_.erase(it);
        return s;
      }
    }
  }
  const int s = l2_free_.front();
  l2_free_.pop_front();
  return s;
}

int Mxfp4ExpertCache::allocate_l2_cache_slot(int key, std::size_t lead_bytes, bool insert_map) {
  if (l2_cap_ == 0 || l2_lru_.empty()) return -1;
  int chosen = -1;
  for (auto it = l2_lru_.rbegin(); it != l2_lru_.rend(); ++it) {
    const auto& s = l2_slots_[static_cast<std::size_t>(*it)];
    if (s.last_epoch != batch_epoch_ && !s.d2h_pending) {
      chosen = *it;
      break;
    }
  }
  if (chosen < 0) chosen = l2_lru_.back();
  auto& slot = l2_slots_[static_cast<std::size_t>(chosen)];
  if (slot.d2h_pending) {
    LECHATON_CUDA_CHECK(cudaEventSynchronize(d2h_done_ev_));
    reclaim_completed_d2h_slots();
  }
  if (slot.key >= 0) {
    l2_map_.erase(slot.key);
  }
  slot.key = key;
  slot.data_offset = lead_bytes;
  slot.last_epoch = batch_epoch_;
  slot.d2h_pending = false;
  l2_lru_.splice(l2_lru_.begin(), l2_lru_, slot.lru_it);
  if (insert_map) {
    l2_map_[key] = chosen;
  }
  return chosen;
}

void* Mxfp4ExpertCache::stage_to_l1(
    const void* host_src, std::size_t& staging_cursor,
    cudaStream_t copy_stream, ExpertResidence& out_res) {
  const std::size_t sidx = staging_cursor++ % stats_.staging_slots;
  void* dst = l1_staging_ + sidx * l1_stride_;
  out_res = ExpertResidence::L1_Staging;
  LECHATON_CUDA_CHECK(
      cudaMemcpyAsync(dst, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
  stats_.bytes_h2d += expert_bytes_;
  return dst;
}

void* Mxfp4ExpertCache::admit_to_free_l1_or_stage(
    int key, const void* host_src, std::size_t& staging_cursor,
    cudaStream_t copy_stream, ExpertResidence& out_res) {
  if (l1_cap_ > 0 && l1_map_.size() < l1_cap_) {
    const int chosen = l1_lru_.back();
    auto& slot = l1_slots_[static_cast<std::size_t>(chosen)];
    if (slot.key < 0) {
      slot.key = key;
      slot.last_epoch = batch_epoch_;
      l1_lru_.splice(l1_lru_.begin(), l1_lru_, slot.lru_it);
      l1_map_[key] = chosen;
      set_l1_ptr_mirror(key, slot.base_ptr);
      out_res = ExpertResidence::L1_Cache;
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          slot.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
      stats_.bytes_h2d += expert_bytes_;
      return slot.base_ptr;
    }
  }
  return stage_to_l1(host_src, staging_cursor, copy_stream, out_res);
}

void* Mxfp4ExpertCache::promote_l2_to_l1_exclusive(
    int key, int l2_slot_idx, std::size_t& staging_cursor,
    cudaStream_t copy_stream, ExpertResidence& out_res,
    bool& batch_queued_d2h,
    bool allow_cpu_fallback,
    bool& out_offloaded_cpu) {
  out_offloaded_cpu = false;
  auto& src_l2 = l2_slots_[static_cast<std::size_t>(l2_slot_idx)];
  const void* host_src = src_l2.base_ptr + src_l2.data_offset;

  if (l1_cap_ == 0) {
    src_l2.last_epoch = batch_epoch_;
    l2_lru_.splice(l2_lru_.begin(), l2_lru_, src_l2.lru_it);
    if (allow_cpu_fallback) {
      out_offloaded_cpu = true;
      return nullptr;
    }
    return stage_to_l1(host_src, staging_cursor, copy_stream, out_res);
  }

  // Case 1: L1 still has empty slots -> move key out of L2 into L1 and recycle L2 slot!
  if (l1_map_.size() < l1_cap_ && !l2_free_.empty()) {
    const int l1_idx = l1_lru_.back();
    auto& l1_s = l1_slots_[static_cast<std::size_t>(l1_idx)];
    if (l1_s.key < 0) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          l1_s.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
      stats_.bytes_h2d += expert_bytes_;
      l1_s.key = key;
      l1_s.last_epoch = batch_epoch_;
      l1_lru_.splice(l1_lru_.begin(), l1_lru_, l1_s.lru_it);
      l1_map_[key] = l1_idx;
      set_l1_ptr_mirror(key, l1_s.base_ptr);
      out_res = ExpertResidence::L1_Cache;

      // Remove `l2_slot_idx` from L2 cache (retire after H2D) and push a fresh free slot onto L2 LRU
      l2_map_.erase(key);
      l2_lru_.erase(src_l2.lru_it);
      src_l2.key = -1;
      l2_retiring_cur_.push_back(l2_slot_idx);
      const int fresh = pop_free_l2_slot(/*prefer_pinned=*/false);
      l2_slots_[static_cast<std::size_t>(fresh)].key = -1;
      l2_slots_[static_cast<std::size_t>(fresh)].last_epoch = 0;
      l2_slots_[static_cast<std::size_t>(fresh)].d2h_pending = false;
      l2_lru_.push_back(fresh);
      l2_slots_[static_cast<std::size_t>(fresh)].lru_it = std::prev(l2_lru_.end());
      return l1_s.base_ptr;
    }
  }

  // Case 2: L1 is full -> Layer-weighted TinyLFU exclusive swap!
  int vic_idx = -1;
  for (auto it = l1_lru_.rbegin(); it != l1_lru_.rend(); ++it) {
    if (l1_slots_[static_cast<std::size_t>(*it)].last_epoch != batch_epoch_) {
      vic_idx = *it;
      break;
    }
  }
  bool should_swap = (vic_idx >= 0 && !l2_free_.empty());
  if (should_swap && cfg_.admit_on_second_hit) {
    const float cand_score = static_cast<float>(freq_[static_cast<std::size_t>(key)]) *
                             layer_slot_weight(key_to_layer(key));
    const int vic_key = l1_slots_[static_cast<std::size_t>(vic_idx)].key;
    const float vic_score =
        (vic_key >= 0) ? (static_cast<float>(freq_[static_cast<std::size_t>(vic_key)]) *
                          layer_slot_weight(key_to_layer(vic_key)))
                       : 0.0f;
    if (cand_score <= vic_score) {
      should_swap = false;
    }
  }

  if (should_swap) {
    auto& vic_l1 = l1_slots_[static_cast<std::size_t>(vic_idx)];
    const int vic_key = vic_l1.key;
    const int dst_l2_idx = pop_free_l2_slot(/*prefer_pinned=*/true);
    auto& dst_l2 = l2_slots_[static_cast<std::size_t>(dst_l2_idx)];

    // FULL-DUPLEX PATH: pop a fresh free L1 slot so H2D (`copy_stream`) and D2H (`d2h_stream_`)
    // execute SIMULTANEOUSLY over PCIe 4.0 x16!
    if (vic_key >= 0 && !l1_free_.empty() && d2h_stream_ != nullptr) {
      const int dst_l1_idx = l1_free_.front();
      l1_free_.pop_front();
      auto& dst_l1 = l1_slots_[static_cast<std::size_t>(dst_l1_idx)];

      if (!batch_queued_d2h && h2d_prev_recorded_) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, h2d_prev_ev_, 0));
      }
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst_l1.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst_l2.base_ptr, vic_l1.base_ptr, expert_bytes_, cudaMemcpyDeviceToHost, d2h_stream_));
      stats_.bytes_h2d += expert_bytes_;
      batch_queued_d2h = true;

      // Update L2: retire `l2_slot_idx`, insert demoted `vic_key` in `dst_l2_idx` (tagged d2h_pending)
      l2_map_.erase(key);
      l2_lru_.erase(src_l2.lru_it);
      src_l2.key = -1;
      l2_retiring_cur_.push_back(l2_slot_idx);

      dst_l2.key = vic_key;
      dst_l2.data_offset = 0;
      dst_l2.last_epoch = batch_epoch_;
      dst_l2.d2h_pending = true;
      l2_d2h_targets_.push_back(dst_l2_idx);
      l2_lru_.push_front(dst_l2_idx);
      dst_l2.lru_it = l2_lru_.begin();
      l2_map_[vic_key] = dst_l2_idx;

      // Update L1: retire `vic_idx` until d2h_done_ev_, insert `dst_l1_idx` at MRU!
      l1_map_.erase(vic_key);
      set_l1_ptr_mirror(vic_key, nullptr);
      l1_lru_.erase(vic_l1.lru_it);
      vic_l1.in_lru = false;
      vic_l1.key = -1;
      l1_retiring_.push_back(vic_idx);

      dst_l1.key = key;
      dst_l1.last_epoch = batch_epoch_;
      l1_lru_.push_front(dst_l1_idx);
      dst_l1.lru_it = l1_lru_.begin();
      dst_l1.in_lru = true;
      l1_map_[key] = dst_l1_idx;
      set_l1_ptr_mirror(key, dst_l1.base_ptr);
      out_res = ExpertResidence::L1_Cache;
      return dst_l1.base_ptr;
    }

    // Fallback in-place FIFO on copy_stream
    if (vic_key >= 0) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst_l2.base_ptr, vic_l1.base_ptr, expert_bytes_, cudaMemcpyDeviceToHost, copy_stream));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        vic_l1.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
    stats_.bytes_h2d += expert_bytes_;

    l2_map_.erase(key);
    l2_lru_.erase(src_l2.lru_it);
    src_l2.key = -1;
    l2_retiring_cur_.push_back(l2_slot_idx);

    dst_l2.key = vic_key;
    dst_l2.data_offset = 0;
    dst_l2.last_epoch = batch_epoch_;
    dst_l2.d2h_pending = false;
    if (vic_key >= 0) {
      l2_lru_.push_front(dst_l2_idx);
      dst_l2.lru_it = l2_lru_.begin();
      l2_map_[vic_key] = dst_l2_idx;
    } else {
      l2_lru_.push_back(dst_l2_idx);
      dst_l2.lru_it = std::prev(l2_lru_.end());
    }

    if (vic_key >= 0) {
      l1_map_.erase(vic_key);
      set_l1_ptr_mirror(vic_key, nullptr);
    }
    vic_l1.key = key;
    vic_l1.last_epoch = batch_epoch_;
    l1_lru_.splice(l1_lru_.begin(), l1_lru_, vic_l1.lru_it);
    l1_map_[key] = vic_idx;
    set_l1_ptr_mirror(key, vic_l1.base_ptr);
    out_res = ExpertResidence::L1_Cache;
    return vic_l1.base_ptr;
  }

  // Case 3: Not hot enough to evict L1 LRU -> either offload to AVX2 CPU (zero PCIe copy!)
  // or zero-thrash stage into L1 staging ring.
  src_l2.last_epoch = batch_epoch_;
  l2_lru_.splice(l2_lru_.begin(), l2_lru_, src_l2.lru_it);
  if (allow_cpu_fallback) {
    out_offloaded_cpu = true;
    return nullptr;
  }
  return stage_to_l1(host_src, staging_cursor, copy_stream, out_res);
}

void Mxfp4ExpertCache::begin_acquire_batch(
    const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
    BatchAcquirePlan& plan,
    cudaStream_t copy_stream,
    bool launch_l3_async,
    bool allow_remote_l1,
    const std::vector<std::uint8_t>* allow_l1_admit,
    int max_cpu_misses) {
  ++batch_epoch_;
  reclaim_retired_l2_slots();
  reclaim_completed_d2h_slots();

  const std::size_t n = moe_layer_and_expert_ids.size();
  plan.handles.assign(n, ExpertSlotHandle{});
  plan.hit_indices.clear();
  plan.remote_hit_indices.clear();
  plan.miss_indices.clear();
  plan.cpu_miss_indices.clear();
  plan.cpu_host_ptrs.assign(n, nullptr);
  plan.pending_l3.clear();
  plan.nvme_reqs.clear();
  plan.async_l3_launched = false;
  plan.staging_cursor = 0;
  plan.any_h2d_queued = false;

  std::size_t planned_l1_fills = 0;
  bool batch_queued_d2h = false;
  bool copy_waited_d2h = false;
  int cpu_assigned = 0;
  int l2_gpu_queued = 0;

  for (std::size_t i = 0; i < n; ++i) {
    const int moe_l = moe_layer_and_expert_ids[i].first;
    const int eid = moe_layer_and_expert_ids[i].second;
    const int key = make_key(moe_l, eid);
    const bool admit_l1 = (!allow_l1_admit || i >= allow_l1_admit->size() || (*allow_l1_admit)[i] != 0u);
    ++stats_.total_requests;
    if (admit_l1) {
      record_access_and_age(key);
    }

    ExpertSlotHandle& h = plan.handles[i];
    h.moe_layer_idx = moe_l;
    h.expert_id = eid;

    // 1. Check L1A (Primary GPU)
    if (auto it = l1_map_.find(key); it != l1_map_.end()) {
      auto& slot = l1_slots_[static_cast<std::size_t>(it->second)];
      slot.last_epoch = batch_epoch_;
      if (admit_l1) {
        l1_lru_.splice(l1_lru_.begin(), l1_lru_, slot.lru_it);
      }
      h.device_ptr = slot.base_ptr;
      h.device_id = cfg_.primary_device;
      h.residence = ExpertResidence::L1_Cache;
      h.from_l1_hit = true;
      plan.hit_indices.push_back(i);
      ++stats_.l1_hits;
      continue;
    }

    // 2. Check L1B (Optional Secondary GPU — either internal r1_map_ or PeerExpertPool map)
    if (allow_remote_l1) {
      if (!external_r1_ptrs_.empty()) {
        if (auto it = external_r1_ptrs_.find(key); it != external_r1_ptrs_.end()) {
          h.device_ptr = it->second;
          h.device_id = cfg_.sidecar_device;
          h.residence = ExpertResidence::L1B_Remote;
          h.from_l1_hit = true;
          plan.remote_hit_indices.push_back(i);
          ++stats_.l1_remote_hits;
          continue;
        }
      } else if (r1_cap_ > 0) {
        if (auto it = r1_map_.find(key); it != r1_map_.end()) {
          auto& slot = r1_slots_[static_cast<std::size_t>(it->second)];
          slot.last_epoch = batch_epoch_;
          r1_lru_.splice(r1_lru_.begin(), r1_lru_, slot.lru_it);
          h.device_ptr = slot.base_ptr;
          h.device_id = cfg_.sidecar_device;
          h.residence = ExpertResidence::L1B_Remote;
          h.from_l1_hit = true;
          plan.remote_hit_indices.push_back(i);
          ++stats_.l1_remote_hits;
          continue;
        }
      }
    }

    // 3. Check L2 (Split Pinned + Pageable Host RAM)
    if (auto it = l2_map_.find(key); it != l2_map_.end()) {
      auto& l2_s = l2_slots_[static_cast<std::size_t>(it->second)];
      // First 2 L2 misses per layer hide completely behind the GDP/DSA mixer over PCIe 4.0 x16;
      // offload overflow cold misses (3rd+) to the parallel AVX2 CPU pool!
      const bool can_cpu = (l2_gpu_queued >= 2) && (cpu_assigned < max_cpu_misses) && !l2_s.d2h_pending;
      if (l2_s.d2h_pending && !copy_waited_d2h) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, d2h_done_ev_, 0));
        copy_waited_d2h = true;
      }
      bool offloaded_cpu = false;
      if (admit_l1) {
        h.device_ptr = promote_l2_to_l1_exclusive(
            key, it->second, plan.staging_cursor, copy_stream, h.residence,
            batch_queued_d2h, can_cpu, offloaded_cpu);
      } else if (can_cpu) {
        l2_s.last_epoch = batch_epoch_;
        offloaded_cpu = true;
      } else {
        // Speculative draft-only expert: stage cleanly into L1 staging with ZERO L1 eviction/D2H!
        l2_s.last_epoch = batch_epoch_;
        h.device_ptr = stage_to_l1(
            l2_s.base_ptr + l2_s.data_offset, plan.staging_cursor, copy_stream, h.residence);
      }

      h.from_l2_hit = true;
      ++stats_.l2_hits;
      if (offloaded_cpu) {
        h.device_ptr = nullptr;
        h.device_id = -1;
        plan.cpu_host_ptrs[i] = l2_s.base_ptr + l2_s.data_offset;
        plan.cpu_miss_indices.push_back(i);
        ++cpu_assigned;
        ++stats_.cpu_miss_runs;
      } else {
        h.device_id = cfg_.primary_device;
        plan.miss_indices.push_back(i);
        plan.any_h2d_queued = true;
        ++l2_gpu_queued;
      }
      continue;
    }

    // 4. L3 Miss (NVMe O_DIRECT read directly from stock consolidated safetensors!)
    ++stats_.l3_misses;
    if (manifest_.experts.empty()) {
      throw std::runtime_error("Mxfp4ExpertCache: L3 miss but manifest has no on-disk experts");
    }
    const ExpertDiskEntry& ent = manifest_.expert(moe_l, eid);
    const std::size_t lead = ent.is_contiguous ? static_cast<std::size_t>(ent.byte_offset & 4095ULL) : 0ULL;

    int l2_slot = -1;
    bool is_bounce = false;
    if (admit_l1 && l1_map_.size() + planned_l1_fills < l1_cap_ && !l2_free_.empty()) {
      l2_slot = pop_free_l2_slot(/*prefer_pinned=*/true);
      is_bounce = true;
      ++planned_l1_fills;
    } else if (l2_cap_ > 0) {
      l2_slot = allocate_l2_cache_slot(key, lead, /*insert_map=*/false);
      is_bounce = false;
    } else if (!l2_free_.empty()) {
      l2_slot = pop_free_l2_slot(/*prefer_pinned=*/true);
      is_bounce = true;
    }
    if (l2_slot < 0) {
      throw std::runtime_error("Mxfp4ExpertCache: out of L2/bounce slots for L3 read");
    }

    BatchAcquirePlan::PendingL3 pend;
    pend.out_idx = i;
    pend.key = key;
    pend.l2_slot = l2_slot;
    pend.is_bounce_for_l1 = is_bounce;
    pend.allow_l1_admit = admit_l1;
    pend.lead_bytes = lead;
    pend.entry = &ent;
    plan.pending_l3.push_back(pend);

    if (ent.is_contiguous) {
      DirectReadRequest req;
      req.file_id = ent.file_id;
      req.byte_offset = ent.byte_offset;
      req.byte_size = ent.byte_size;
      req.dst_4k_base = l2_slots_[static_cast<std::size_t>(l2_slot)].base_ptr;
      plan.nvme_reqs.push_back(req);
    }
  }

  if (batch_queued_d2h) {
    LECHATON_CUDA_CHECK(cudaEventRecord(d2h_done_ev_, d2h_stream_));
    d2h_in_flight_ = true;
  }
  if (plan.any_h2d_queued && plan.pending_l3.empty()) {
    LECHATON_CUDA_CHECK(cudaEventRecord(h2d_prev_ev_, copy_stream));
    h2d_prev_recorded_ = true;
  }

  if (launch_l3_async && !plan.nvme_reqs.empty()) {
    plan.async_l3_launched = true;
    submit_l3_async(plan.nvme_reqs);
  }
}

void Mxfp4ExpertCache::finish_acquire_batch(BatchAcquirePlan& plan, cudaStream_t copy_stream) {
  if (plan.pending_l3.empty()) return;

  if (plan.async_l3_launched) {
    stats_.bytes_nvme += wait_l3_async();
    plan.async_l3_launched = false;
  } else if (!plan.nvme_reqs.empty()) {
    stats_.bytes_nvme += store_.read_batch_direct(plan.nvme_reqs);
  }

  std::vector<ReadRequest> piece_reqs;
  for (const auto& pend : plan.pending_l3) {
    if (!pend.entry->is_contiguous) {
      std::uint8_t* dst = l2_slots_[static_cast<std::size_t>(pend.l2_slot)].base_ptr;
      std::size_t cur = 0;
      for (int p = 0; p < 4; ++p) {
        ReadRequest rr;
        rr.file_id = pend.entry->piece_file_id[p];
        rr.offset = pend.entry->piece_offset[p];
        rr.length = pend.entry->piece_size[p];
        rr.dst = dst + cur;
        piece_reqs.push_back(rr);
        cur += rr.length;
      }
    }
  }
  if (!piece_reqs.empty()) {
    stats_.bytes_nvme += store_.read_batch(piece_reqs);
  }

  for (const auto& pend : plan.pending_l3) {
    const void* host_src =
        l2_slots_[static_cast<std::size_t>(pend.l2_slot)].base_ptr + pend.lead_bytes;
    ExpertSlotHandle& h = plan.handles[pend.out_idx];
    if (pend.is_bounce_for_l1) {
      if (pend.allow_l1_admit) {
        h.device_ptr = admit_to_free_l1_or_stage(
            pend.key, host_src, plan.staging_cursor, copy_stream, h.residence);
      } else {
        h.device_ptr = stage_to_l1(host_src, plan.staging_cursor, copy_stream, h.residence);
      }
      l2_retiring_cur_.push_back(pend.l2_slot);
    } else {
      l2_map_[pend.key] = pend.l2_slot;
      h.device_ptr = stage_to_l1(host_src, plan.staging_cursor, copy_stream, h.residence);
    }
    h.device_id = cfg_.primary_device;
    plan.miss_indices.push_back(pend.out_idx);
    plan.any_h2d_queued = true;
  }
  plan.pending_l3.clear();
  LECHATON_CUDA_CHECK(cudaEventRecord(h2d_prev_ev_, copy_stream));
  h2d_prev_recorded_ = true;
}

void Mxfp4ExpertCache::acquire_batch(
    const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
    std::vector<ExpertSlotHandle>& out_handles,
    cudaStream_t copy_stream) {
  BatchAcquirePlan plan;
  begin_acquire_batch(moe_layer_and_expert_ids, plan, copy_stream, /*launch_l3_async=*/false);
  finish_acquire_batch(plan, copy_stream);
  out_handles = std::move(plan.handles);
}

void Mxfp4ExpertCache::fill_layer_residency_mask(int moe_layer_idx, std::uint8_t* out_mask,
                                                 bool include_l2) const noexcept {
  const int base = moe_layer_idx * n_experts_per_layer_;
  for (int e = 0; e < n_experts_per_layer_; ++e) {
    const int key = base + e;
    bool present = (l1_map_.find(key) != l1_map_.end()) ||
                   (external_r1_ptrs_.find(key) != external_r1_ptrs_.end()) ||
                   (r1_cap_ > 0 && r1_map_.find(key) != r1_map_.end()) ||
                   (include_l2 && l2_map_.find(key) != l2_map_.end());
    out_mask[e] = present ? 1u : 0u;
  }
}

const void* const* Mxfp4ExpertCache::sync_l1_ptr_table_layer(int moe_layer_idx,
                                                             cudaStream_t stream) {
  if (!d_l1_ptrs_ || !h_l1_ptrs_ || moe_layer_idx < 0 || moe_layer_idx >= n_moe_layers_) {
    return nullptr;
  }
  const std::size_t off =
      static_cast<std::size_t>(moe_layer_idx) * static_cast<std::size_t>(n_experts_per_layer_);
  if (moe_layer_idx < 64) {
    const std::uint64_t bit = 1ULL << static_cast<unsigned>(moe_layer_idx);
    if (l1_ptrs_dirty_mask_ & bit) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_l1_ptrs_ + off, h_l1_ptrs_ + off,
          static_cast<std::size_t>(n_experts_per_layer_) * sizeof(void*),
          cudaMemcpyHostToDevice, stream));
      l1_ptrs_dirty_mask_ &= ~bit;
    }
  } else {
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_l1_ptrs_ + off, h_l1_ptrs_ + off,
        static_cast<std::size_t>(n_experts_per_layer_) * sizeof(void*),
        cudaMemcpyHostToDevice, stream));
  }
  return const_cast<const void* const*>(d_l1_ptrs_ + off);
}

void* Mxfp4ExpertCache::l1_device_ptr(int moe_layer_idx, int expert_id) const noexcept {
  const int key = make_key(moe_layer_idx, expert_id);
  auto it = l1_map_.find(key);
  if (it == l1_map_.end()) return nullptr;
  return l1_slots_[static_cast<std::size_t>(it->second)].base_ptr;
}

const void* Mxfp4ExpertCache::l2_host_ptr(int moe_layer_idx, int expert_id,
                                          bool* out_is_pinned) const noexcept {
  const int key = make_key(moe_layer_idx, expert_id);
  auto it = l2_map_.find(key);
  if (it == l2_map_.end()) return nullptr;
  const auto& s = l2_slots_[static_cast<std::size_t>(it->second)];
  if (s.d2h_pending) return nullptr;
  if (out_is_pinned) *out_is_pinned = s.is_pinned;
  return s.base_ptr + s.data_offset;
}

double Mxfp4ExpertCache::l1_resident_fraction() const noexcept {
  const std::size_t total =
      static_cast<std::size_t>(std::max(1, n_moe_layers_)) *
      static_cast<std::size_t>(std::max(1, n_experts_per_layer_));
  return static_cast<double>(l1_cap_) / static_cast<double>(total);
}

void Mxfp4ExpertCache::register_remote_l1_expert(int moe_layer_idx, int expert_id,
                                                 void* remote_dev_ptr) {
  const int key = make_key(moe_layer_idx, expert_id);
  external_r1_ptrs_[key] = remote_dev_ptr;
  stats_.l1_remote_slots = external_r1_ptrs_.size();
}

void Mxfp4ExpertCache::clear_remote_l1_map() noexcept {
  external_r1_ptrs_.clear();
  stats_.l1_remote_slots = r1_cap_;
}

void* Mxfp4ExpertCache::try_reserve_empty_l1_slot_for_prefill(
    int moe_layer_idx, int expert_id, int hit_count, int& io_layer_l1_used) {
  if (l1_cap_ == 0 || l1_map_.size() >= l1_cap_) return nullptr;
  const int key = make_key(moe_layer_idx, expert_id);
  if (l1_map_.count(key) != 0 || l2_map_.count(key) != 0) return nullptr;

  const int n_main = std::max(1, manifest_.config.num_moe_layers);
  double w_sum = 0.0;
  for (int l = 0; l < n_main; ++l) w_sum += static_cast<double>(layer_slot_weight(l));
  const int layer_cap = std::max(
      1, static_cast<int>(std::floor(
             static_cast<double>(l1_cap_) * static_cast<double>(layer_slot_weight(moe_layer_idx)) /
             std::max(1.0, w_sum))));
  if (io_layer_l1_used >= layer_cap) return nullptr;

  const int chosen = l1_lru_.back();
  auto& slot = l1_slots_[static_cast<std::size_t>(chosen)];
  if (slot.key >= 0) return nullptr;

  slot.key = key;
  slot.last_epoch = batch_epoch_;
  l1_lru_.splice(l1_lru_.begin(), l1_lru_, slot.lru_it);
  l1_map_[key] = chosen;
  set_l1_ptr_mirror(key, slot.base_ptr);
  ++io_layer_l1_used;
  if (key >= 0 && static_cast<std::size_t>(key) < freq_.size()) {
    const int add = std::min(std::max(1, hit_count), 32);
    freq_[static_cast<std::size_t>(key)] =
        static_cast<std::uint16_t>(std::min<int>(65535, freq_[static_cast<std::size_t>(key)] + add));
    hit_counts_[static_cast<std::size_t>(key)] += static_cast<std::uint64_t>(std::max(1, hit_count));
  }
  return slot.base_ptr;
}

void Mxfp4ExpertCache::fetch_layer_experts_host(
    int moe_layer_idx,
    const std::vector<int>& eids,
    std::uint8_t* temp_4k_buf,
    std::size_t temp_slot_count,
    std::vector<const void*>& out_host_ptrs,
    const std::vector<std::uint8_t>* skip_l2_insert) {
  out_host_ptrs.assign(eids.size(), nullptr);
  if (eids.empty()) return;

  if (d2h_in_flight_) {
    LECHATON_CUDA_CHECK(cudaEventSynchronize(d2h_done_ev_));
    reclaim_completed_d2h_slots();
  }

  std::vector<DirectReadRequest> direct_reqs;
  std::vector<ReadRequest> piece_reqs;
  std::size_t temp_cur = 0;

  for (std::size_t i = 0; i < eids.size(); ++i) {
    const int eid = eids[i];
    const int key = make_key(moe_layer_idx, eid);
    ++stats_.total_requests;
    if (auto it = l2_map_.find(key); it != l2_map_.end()) {
      const auto& s = l2_slots_[static_cast<std::size_t>(it->second)];
      out_host_ptrs[i] = s.base_ptr + s.data_offset;
      ++stats_.l2_hits;
      continue;
    }

    if (manifest_.experts.empty()) {
      throw std::runtime_error("fetch_layer_experts_host: manifest has no on-disk experts");
    }
    ++stats_.l3_misses;
    const ExpertDiskEntry& ent = manifest_.expert(moe_layer_idx, eid);
    const std::size_t lead =
        ent.is_contiguous ? static_cast<std::size_t>(ent.byte_offset & 4095ULL) : 0ULL;

    const bool bypass_l2 =
        (skip_l2_insert != nullptr && i < skip_l2_insert->size() && (*skip_l2_insert)[i] != 0u);

    // Prefer caching into L2 (unless bypassing straight into permanent L1A!), else temp_4k_buf.
    std::uint8_t* dst_base = nullptr;
    if (!bypass_l2 && l2_cap_ > 0 && l2_map_.size() < l2_cap_) {
      const int l2_s = allocate_l2_cache_slot(key, lead, /*insert_map=*/true);
      if (l2_s >= 0) {
        dst_base = l2_slots_[static_cast<std::size_t>(l2_s)].base_ptr;
      }
    }
    if (!dst_base) {
      if (!temp_4k_buf || temp_cur >= temp_slot_count) {
        const int l2_s = allocate_l2_cache_slot(key, lead, /*insert_map=*/true);
        if (l2_s < 0) {
          throw std::runtime_error("fetch_layer_experts_host: out of host buffer slots");
        }
        dst_base = l2_slots_[static_cast<std::size_t>(l2_s)].base_ptr;
      } else {
        dst_base = temp_4k_buf + (temp_cur++) * l2_stride_;
      }
    }
    out_host_ptrs[i] = dst_base + lead;

    if (ent.is_contiguous) {
      DirectReadRequest req;
      req.file_id = ent.file_id;
      req.byte_offset = ent.byte_offset;
      req.byte_size = ent.byte_size;
      req.dst_4k_base = dst_base;
      direct_reqs.push_back(req);
    } else {
      std::size_t cur = 0;
      for (int p = 0; p < 4; ++p) {
        ReadRequest rr;
        rr.file_id = ent.piece_file_id[p];
        rr.offset = ent.piece_offset[p];
        rr.length = ent.piece_size[p];
        rr.dst = dst_base + cur;
        piece_reqs.push_back(rr);
        cur += rr.length;
      }
    }
  }

  if (!direct_reqs.empty()) {
    stats_.bytes_nvme += store_.read_batch_direct(direct_reqs);
  }
  if (!piece_reqs.empty()) {
    stats_.bytes_nvme += store_.read_batch(piece_reqs);
  }
}

void Mxfp4ExpertCache::copy_experts_h2d_batch(const void* const* host_srcs,
                                              void* const* dev_dsts,
                                              int count,
                                              cudaStream_t stream) {
  if (count <= 0) return;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (count >= 4) {
    std::vector<void*> srcs_nc(static_cast<std::size_t>(count));
    std::vector<void*> dsts_nc(static_cast<std::size_t>(count));
    std::vector<std::size_t> sizes(static_cast<std::size_t>(count), expert_bytes_);
    for (int i = 0; i < count; ++i) {
      srcs_nc[static_cast<std::size_t>(i)] = const_cast<void*>(host_srcs[i]);
      dsts_nc[static_cast<std::size_t>(i)] = dev_dsts[i];
    }
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.srcLocHint.type = cudaMemLocationTypeHost;
    attr.dstLocHint.type = cudaMemLocationTypeDevice;
    attr.dstLocHint.id = cfg_.primary_device;
    std::size_t attrs_idx = 0;
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaMemcpyBatchAsync(
        dsts_nc.data(), srcs_nc.data(), sizes.data(), static_cast<std::size_t>(count),
        &attr, &attrs_idx, 1, stream);
#else
    std::size_t fail_idx = 0;
    cudaError_t err = cudaMemcpyBatchAsync(
        dsts_nc.data(), srcs_nc.data(), sizes.data(), static_cast<std::size_t>(count),
        &attr, &attrs_idx, 1, &fail_idx, stream);
#endif
    if (err == cudaSuccess) {
      stats_.bytes_h2d += static_cast<std::uint64_t>(count) * expert_bytes_;
      return;
    }
    cudaGetLastError();  // Fall back to standard async loop if driver rejects batch attrs
  }
#endif
  for (int i = 0; i < count; ++i) {
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        dev_dsts[i], host_srcs[i], expert_bytes_, cudaMemcpyHostToDevice, stream));
  }
  stats_.bytes_h2d += static_cast<std::uint64_t>(count) * expert_bytes_;
}

int Mxfp4ExpertCache::pin_mtp_experts(int mtp_moe_layer_idx,
                                      int hot_count,
                                      const std::vector<int>& preferred_eids,
                                      cudaStream_t stream) {
  if (mtp_moe_layer_idx < 0 || mtp_moe_layer_idx >= n_moe_layers_ || hot_count <= 0) {
    return 0;
  }
  if (manifest_.experts.empty()) return 0;

  LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  // Release any prior MTP pinned slab
  if (mtp_pinned_slab_) {
    cudaFree(mtp_pinned_slab_);
    mtp_pinned_slab_ = nullptr;
    mtp_pinned_slab_bytes_ = 0;
  }
  if (d_mtp_ptrs_) {
    cudaFree(d_mtp_ptrs_);
    d_mtp_ptrs_ = nullptr;
  }
  if (d_mtp_res_mask_) {
    cudaFree(d_mtp_res_mask_);
    d_mtp_res_mask_ = nullptr;
  }
  mtp_pinned_count_ = 0;
  mtp_pinned_layer_ = mtp_moe_layer_idx;

  const int want = std::min(hot_count, n_experts_per_layer_);
  std::vector<int> chosen;
  chosen.reserve(static_cast<std::size_t>(want));
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(n_experts_per_layer_), 0);
  for (int eid : preferred_eids) {
    if (eid >= 0 && eid < n_experts_per_layer_ && !seen[static_cast<std::size_t>(eid)] &&
        static_cast<int>(chosen.size()) < want) {
      seen[static_cast<std::size_t>(eid)] = 1;
      chosen.push_back(eid);
    }
  }
  for (int eid = 0; eid < n_experts_per_layer_ && static_cast<int>(chosen.size()) < want; ++eid) {
    if (!seen[static_cast<std::size_t>(eid)]) {
      seen[static_cast<std::size_t>(eid)] = 1;
      chosen.push_back(eid);
    }
  }

  const std::size_t slab_bytes = static_cast<std::size_t>(chosen.size()) * l1_stride_;
  if (cudaMalloc(&mtp_pinned_slab_, slab_bytes) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  mtp_pinned_slab_bytes_ = slab_bytes;

  // Allocate temporary 4 KiB-aligned pinned bounce buffer for 16 experts at a time
  constexpr std::size_t kChunk = 16;
  void* h_tmp_raw = nullptr;
  const std::size_t h_tmp_bytes = kChunk * l2_stride_;
  bool h_tmp_mmap = false;
  h_tmp_raw = ::mmap(nullptr, h_tmp_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (h_tmp_raw != MAP_FAILED) {
    if (cudaHostRegister(h_tmp_raw, h_tmp_bytes, cudaHostRegisterPortable) == cudaSuccess) {
      h_tmp_mmap = true;
    } else {
      cudaGetLastError();
      ::munmap(h_tmp_raw, h_tmp_bytes);
      h_tmp_raw = nullptr;
    }
  } else {
    h_tmp_raw = nullptr;
  }
  if (!h_tmp_raw) {
    if (::posix_memalign(&h_tmp_raw, 4096, h_tmp_bytes) != 0 || !h_tmp_raw) {
      cudaFree(mtp_pinned_slab_);
      mtp_pinned_slab_ = nullptr;
      mtp_pinned_slab_bytes_ = 0;
      return 0;
    }
  }
  auto* h_tmp = static_cast<std::uint8_t*>(h_tmp_raw);

  std::vector<void*> h_ptrs(static_cast<std::size_t>(n_experts_per_layer_), nullptr);
  std::vector<std::uint8_t> h_mask(static_cast<std::size_t>(n_experts_per_layer_), 0);

  for (std::size_t off = 0; off < chosen.size(); off += kChunk) {
    const std::size_t cnt = std::min(kChunk, chosen.size() - off);
    std::vector<DirectReadRequest> direct_reqs;
    std::vector<ReadRequest> piece_reqs;
    std::vector<const void*> srcs(cnt, nullptr);
    std::vector<void*> dsts(cnt, nullptr);

    for (std::size_t j = 0; j < cnt; ++j) {
      const int eid = chosen[off + j];
      const ExpertDiskEntry& ent = manifest_.expert(mtp_moe_layer_idx, eid);
      const std::size_t lead =
          ent.is_contiguous ? static_cast<std::size_t>(ent.byte_offset & 4095ULL) : 0ULL;
      std::uint8_t* slot_buf = h_tmp + j * l2_stride_;
      if (ent.is_contiguous) {
        DirectReadRequest dr;
        dr.file_id = ent.file_id;
        dr.byte_offset = ent.byte_offset;
        dr.byte_size = ent.byte_size;
        dr.dst_4k_base = slot_buf;
        direct_reqs.push_back(dr);
      } else {
        std::size_t cur = 0;
        for (int p = 0; p < 4; ++p) {
          ReadRequest rr;
          rr.file_id = ent.piece_file_id[p];
          rr.offset = ent.piece_offset[p];
          rr.length = ent.piece_size[p];
          rr.dst = slot_buf + cur;
          piece_reqs.push_back(rr);
          cur += rr.length;
        }
      }
      srcs[j] = slot_buf + lead;
      dsts[j] = mtp_pinned_slab_ + (off + j) * l1_stride_;
      h_ptrs[static_cast<std::size_t>(eid)] = dsts[j];
      h_mask[static_cast<std::size_t>(eid)] = 1u;
    }

    if (!direct_reqs.empty()) stats_.bytes_nvme += store_.read_batch_direct(direct_reqs);
    if (!piece_reqs.empty()) stats_.bytes_nvme += store_.read_batch(piece_reqs);
    copy_experts_h2d_batch(srcs.data(), dsts.data(), static_cast<int>(cnt), stream);
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  if (h_tmp_mmap) {
    cudaHostUnregister(h_tmp_raw);
    ::munmap(h_tmp_raw, h_tmp_bytes);
  } else {
    std::free(h_tmp_raw);
  }

  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_ptrs_, static_cast<std::size_t>(n_experts_per_layer_) * sizeof(void*)));
  LECHATON_CUDA_CHECK(cudaMemcpy(
      d_mtp_ptrs_, h_ptrs.data(),
      static_cast<std::size_t>(n_experts_per_layer_) * sizeof(void*),
      cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_res_mask_, static_cast<std::size_t>(n_experts_per_layer_)));
  LECHATON_CUDA_CHECK(cudaMemcpy(
      d_mtp_res_mask_, h_mask.data(),
      static_cast<std::size_t>(n_experts_per_layer_),
      cudaMemcpyHostToDevice));

  mtp_pinned_count_ = static_cast<int>(chosen.size());
  stats_.mtp_pinned_slots = static_cast<std::size_t>(mtp_pinned_count_);
  return mtp_pinned_count_;
}

std::vector<HotExpertProfileEntry> Mxfp4ExpertCache::top_hot_experts(std::size_t max_count) const {
  std::vector<HotExpertProfileEntry> out;
  out.reserve(hit_counts_.size());
  for (std::size_t k = 0; k < hit_counts_.size(); ++k) {
    if (hit_counts_[k] == 0) continue;
    HotExpertProfileEntry e;
    e.moe_layer_idx = static_cast<int>(k / static_cast<std::size_t>(n_experts_per_layer_));
    e.expert_id = static_cast<int>(k % static_cast<std::size_t>(n_experts_per_layer_));
    e.hits = hit_counts_[k];
    out.push_back(e);
  }
  std::sort(out.begin(), out.end(),
            [](const HotExpertProfileEntry& a, const HotExpertProfileEntry& b) {
              return a.hits > b.hits;
            });
  if (out.size() > max_count) out.resize(max_count);
  return out;
}

void Mxfp4ExpertCache::reset_stats() noexcept {
  const std::size_t l1 = stats_.l1_slots;
  const std::size_t r1 = stats_.l1_remote_slots;
  const std::size_t l2 = stats_.l2_slots;
  const std::size_t l2p = stats_.l2_pinned_slots;
  const std::size_t l2pg = stats_.l2_pageable_slots;
  const std::size_t st = stats_.staging_slots;
  const std::size_t mtp = stats_.mtp_pinned_slots;
  stats_ = ExpertCacheStats{};
  stats_.l1_slots = l1;
  stats_.l1_remote_slots = r1;
  stats_.l2_slots = l2;
  stats_.l2_pinned_slots = l2p;
  stats_.l2_pageable_slots = l2pg;
  stats_.staging_slots = st;
  stats_.mtp_pinned_slots = mtp;
}

std::size_t Mxfp4ExpertCache::shrink_l1_bytes(std::size_t min_bytes_to_free) {
  if (min_bytes_to_free == 0 || l1_chunks_.size() <= 1) return 0;
  LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  if (d2h_stream_) {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
  }
  reclaim_completed_d2h_slots();
  reclaim_retired_l2_slots();
  reclaim_retired_l2_slots();

  std::size_t freed = 0;
  while (freed < min_bytes_to_free && l1_chunks_.size() > 1) {
    const L1Chunk c = l1_chunks_.back();
    l1_chunks_.pop_back();

    for (std::size_t s = c.first_slot; s < c.first_slot + c.num_slots; ++s) {
      auto& slot = l1_slots_[s];
      if (slot.key >= 0) {
        l1_map_.erase(slot.key);
        set_l1_ptr_mirror(slot.key, nullptr);
        slot.key = -1;
      }
      if (slot.in_lru) {
        l1_lru_.erase(slot.lru_it);
        slot.in_lru = false;
      }
    }

    std::deque<int> kept_free;
    for (int idx : l1_free_) {
      if (static_cast<std::size_t>(idx) < c.first_slot) {
        kept_free.push_back(idx);
      }
    }
    l1_free_.swap(kept_free);

    while (l1_free_.size() < l1_swap_cap_ && l1_lru_.size() > 1) {
      const int cold = l1_lru_.back();
      l1_lru_.pop_back();
      auto& slot = l1_slots_[static_cast<std::size_t>(cold)];
      if (slot.key >= 0) {
        l1_map_.erase(slot.key);
        set_l1_ptr_mirror(slot.key, nullptr);
        slot.key = -1;
      }
      slot.in_lru = false;
      l1_free_.push_back(cold);
    }

    l1_slots_.resize(c.first_slot);
    l1_cap_ = l1_lru_.size();
    l1_swap_cap_ = l1_free_.size();
    stats_.l1_slots = l1_cap_;

    if (c.ptr) {
      LECHATON_CUDA_CHECK(cudaFree(c.ptr));
    }
    freed += c.num_slots * l1_stride_;
  }
  return freed;
}

std::size_t Mxfp4ExpertCache::restore_l1_chunks(std::size_t vram_headroom_bytes) {
  if (l1_slots_.size() >= initial_l1_phys_slots_) return 0;
  LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  if (d2h_stream_) {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
  }
  reclaim_completed_d2h_slots();

  std::size_t restored_bytes = 0;
  while (l1_slots_.size() < initial_l1_phys_slots_) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      cudaGetLastError();
      break;
    }
    const std::size_t rem_slots = initial_l1_phys_slots_ - l1_slots_.size();
    const std::size_t n = std::min(kL1ChunkSlots, rem_slots);
    const std::size_t chunk_bytes = n * l1_stride_;
    if (free_b < vram_headroom_bytes + chunk_bytes) break;

    std::uint8_t* ptr = nullptr;
    if (cudaMalloc(&ptr, chunk_bytes) != cudaSuccess) {
      cudaGetLastError();
      break;
    }
    const std::size_t first = l1_slots_.size();
    l1_chunks_.push_back(L1Chunk{ptr, first, n});
    l1_slots_.resize(first + n);
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t idx = first + j;
      l1_slots_[idx].key = -1;
      l1_slots_[idx].base_ptr = ptr + j * l1_stride_;
      if (l1_free_.size() < initial_l1_swap_cap_) {
        l1_slots_[idx].in_lru = false;
        l1_free_.push_back(static_cast<int>(idx));
      } else {
        l1_lru_.push_back(static_cast<int>(idx));
        l1_slots_[idx].lru_it = std::prev(l1_lru_.end());
        l1_slots_[idx].in_lru = true;
      }
    }
    l1_cap_ = l1_lru_.size();
    l1_swap_cap_ = l1_free_.size();
    stats_.l1_slots = l1_cap_;
    restored_bytes += chunk_bytes;
  }
  return restored_bytes;
}

}  // namespace lechaton
