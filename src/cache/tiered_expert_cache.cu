#include "cache/tiered_expert_cache.h"
#include "core/cuda_check.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace autobrane {

TieredExpertCache::~TieredExpertCache() { release(); }

void TieredExpertCache::init(const TieredCacheConfig& cfg,
                             std::vector<ExpertSourceRecord> records) {
  release();
  cfg_ = cfg;
  if (cfg_.record_stride == 0) {
    throw std::runtime_error("TieredExpertCache requires record_stride > 0");
  }
  aligned_stride_ = (cfg_.record_stride + 4095ULL) & ~4095ULL;

  for (auto& r : records) {
    records_[make_key(r.layer_id, r.expert_id)] = std::move(r);
  }

  // Allocate primary GPU L1 + zero-thrash staging ring
  AB_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  l1_total_slots_ = cfg_.l1_vram_bytes / aligned_stride_;
  const std::size_t staging_slots = std::max<std::size_t>(1, cfg_.l1_staging_slots);
  if (l1_total_slots_ > 0) {
    const std::size_t bytes = l1_total_slots_ * aligned_stride_;
    AB_CUDA_CHECK(cudaMalloc(&d_l1_pool_, bytes));
    l1_alloc_bytes_ += bytes;
  }
  {
    const std::size_t sbytes = staging_slots * aligned_stride_;
    AB_CUDA_CHECK(cudaMalloc(&d_l1_staging_, sbytes));
    l1_alloc_bytes_ += sbytes;
  }

  // Allocate optional L1B pool on secondary GPU (only when sidecar_device >= 0 and budget > 0)
  if (cfg_.sidecar_device >= 0 && cfg_.sidecar_device != cfg_.primary_device &&
      cfg_.sidecar_l1_bytes >= aligned_stride_) {
    AB_CUDA_CHECK(cudaSetDevice(cfg_.sidecar_device));
    l1b_total_slots_ = cfg_.sidecar_l1_bytes / aligned_stride_;
    l1b_alloc_bytes_ = l1b_total_slots_ * aligned_stride_;
    AB_CUDA_CHECK(cudaMalloc(&d_l1b_pool_, l1b_alloc_bytes_));
    AB_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  }

  // Allocate L2 4 KiB-aligned pinned host RAM pool + 1 bounce slot for O_DIRECT alignment
  l2_total_slots_ = cfg_.l2_ram_bytes / aligned_stride_;
  if (l2_total_slots_ > 0) {
    l2_buf_.allocate(l2_total_slots_ * aligned_stride_, false);
  }
  io_bounce_.allocate(aligned_stride_ + 8192ULL, false);

  stats_ = TieredCacheStats{};
  stats_.l1_slots = l1_total_slots_;
  stats_.l1_sidecar_slots = l1b_total_slots_;
  stats_.l2_slots = l2_total_slots_;
  stats_.staging_slots = staging_slots;
}

void TieredExpertCache::release() noexcept {
  for (auto& [_, fd] : fd_cache_) {
    if (fd >= 0) ::close(fd);
  }
  fd_cache_.clear();

  int prev = -1;
  cudaGetDevice(&prev);
  if (d_l1_pool_ || d_l1_staging_) {
    if (cfg_.primary_device >= 0) cudaSetDevice(cfg_.primary_device);
    if (d_l1_pool_) cudaFree(d_l1_pool_);
    if (d_l1_staging_) cudaFree(d_l1_staging_);
  }
  if (d_l1b_pool_) {
    if (cfg_.sidecar_device >= 0) cudaSetDevice(cfg_.sidecar_device);
    cudaFree(d_l1b_pool_);
  }
  if (prev >= 0) cudaSetDevice(prev);

  d_l1_pool_ = nullptr;
  d_l1_staging_ = nullptr;
  d_l1b_pool_ = nullptr;
  l1_alloc_bytes_ = 0;
  l1b_alloc_bytes_ = 0;
  l1_total_slots_ = 0;
  l1_pinned_used_ = 0;
  l1b_total_slots_ = 0;
  l2_total_slots_ = 0;
  staging_cursor_ = 0;
  l2_buf_.release();
  io_bounce_.release();
  records_.clear();
  l1_pinned_map_.clear();
  l1_lru_.clear();
  l1_lru_map_.clear();
  l1b_map_.clear();
  l2_lru_.clear();
  l2_lru_map_.clear();
  hit_counts_.clear();
}

std::filesystem::path TieredExpertCache::resolve_record_path(const ExpertSourceRecord& rec) const {
  if (!cfg_.stripe_dirs.empty()) {
    // Deterministic striped lookup across user-configured NVMe directories
    const std::size_t idx = rec.layer_id % cfg_.stripe_dirs.size();
    const auto cand = cfg_.stripe_dirs[idx] / rec.file_path.filename();
    if (std::filesystem::exists(cand)) return cand;
    for (const auto& dir : cfg_.stripe_dirs) {
      const auto alt = dir / rec.file_path.filename();
      if (std::filesystem::exists(alt)) return alt;
    }
  }
  return rec.file_path;
}

int TieredExpertCache::open_cached_fd(const std::filesystem::path& path, bool o_direct) {
  const std::string key = path.string() + (o_direct ? "|D" : "|B");
  auto it = fd_cache_.find(key);
  if (it != fd_cache_.end()) return it->second;
  int flags = O_RDONLY | O_CLOEXEC;
  if (o_direct) flags |= O_DIRECT;
  int fd = ::open(path.c_str(), flags);
  if (fd < 0 && o_direct) {
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  }
  if (fd < 0) throw std::runtime_error("TieredExpertCache cannot open: " + path.string());
  fd_cache_[key] = fd;
  return fd;
}

void TieredExpertCache::read_record_to_host(const ExpertSourceRecord& rec, void* dst_aligned) {
  const auto path = resolve_record_path(rec);
  const bool offset_aligned = (rec.file_offset % 4096ULL == 0);
  const int fd = open_cached_fd(path, cfg_.use_o_direct && offset_aligned);

  const uint64_t aligned_off = rec.file_offset & ~4095ULL;
  const std::size_t lead = static_cast<std::size_t>(rec.file_offset - aligned_off);
  const std::size_t read_len = ((lead + rec.byte_size + 4095ULL) & ~4095ULL);

  if (lead == 0 && read_len <= aligned_stride_) {
    std::size_t got = 0;
    while (got < rec.byte_size) {
      const ssize_t r =
          ::pread(fd, static_cast<uint8_t*>(dst_aligned) + got, read_len - got,
                  static_cast<off_t>(aligned_off + got));
      if (r <= 0) break;
      got += static_cast<std::size_t>(r);
    }
  } else {
    uint8_t* tmp = static_cast<uint8_t*>(io_bounce_.data());
    std::size_t got = 0;
    while (got < lead + rec.byte_size) {
      const ssize_t r =
          ::pread(fd, tmp + got, read_len - got, static_cast<off_t>(aligned_off + got));
      if (r <= 0) break;
      got += static_cast<std::size_t>(r);
    }
    std::memcpy(dst_aligned, tmp + lead, rec.byte_size);
  }
  stats_.l3_nvme_reads++;
  stats_.bytes_nvme += rec.byte_size;
}

bool TieredExpertCache::warm_l2(uint32_t layer_id, uint32_t expert_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (l2_total_slots_ == 0) return false;
  const uint64_t key = make_key(layer_id, expert_id);
  if (l2_lru_map_.count(key)) return true;
  auto rit = records_.find(key);
  if (rit == records_.end()) return false;

  std::size_t slot = 0;
  if (l2_lru_.size() < l2_total_slots_) {
    slot = l2_lru_.size();
  } else {
    slot = l2_lru_.back().second;
    l2_lru_map_.erase(l2_lru_.back().first);
    l2_lru_.pop_back();
  }
  uint8_t* dst = static_cast<uint8_t*>(l2_buf_.data()) + slot * aligned_stride_;
  read_record_to_host(rit->second, dst);
  l2_lru_.emplace_front(key, slot);
  l2_lru_map_[key] = l2_lru_.begin();
  return true;
}

bool TieredExpertCache::pin_in_l1(uint32_t layer_id, uint32_t expert_id, cudaStream_t copy_stream) {
  std::lock_guard<std::mutex> lk(mu_);
  const uint64_t key = make_key(layer_id, expert_id);
  if (l1_pinned_map_.count(key)) return true;
  if (l1_pinned_used_ >= l1_total_slots_) return false;
  auto rit = records_.find(key);
  if (rit == records_.end()) return false;

  const std::size_t slot = l1_pinned_used_++;
  void* host_src = io_bounce_.data();
  auto l2_it = l2_lru_map_.find(key);
  if (l2_it != l2_lru_map_.end()) {
    host_src = static_cast<uint8_t*>(l2_buf_.data()) + l2_it->second->second * aligned_stride_;
  } else {
    read_record_to_host(rit->second, host_src);
  }
  uint8_t* d_dst = d_l1_pool_ + slot * aligned_stride_;
  AB_CUDA_CHECK(cudaMemcpyAsync(d_dst, host_src, rit->second.byte_size, cudaMemcpyHostToDevice,
                                copy_stream));
  l1_pinned_map_[key] = slot;
  stats_.l1_pinned_slots = l1_pinned_used_;
  stats_.bytes_h2d += rit->second.byte_size;
  return true;
}

ExpertSlotHandle TieredExpertCache::fetch(uint32_t layer_id, uint32_t expert_id,
                                          cudaStream_t copy_stream) {
  std::lock_guard<std::mutex> lk(mu_);
  stats_.total_requests++;
  const uint64_t key = make_key(layer_id, expert_id);
  const uint32_t hits = ++hit_counts_[key];

  // 1. L1A Pinned Hit
  if (auto it = l1_pinned_map_.find(key); it != l1_pinned_map_.end()) {
    stats_.l1_hits++;
    return ExpertSlotHandle{layer_id, expert_id, d_l1_pool_ + it->second * aligned_stride_,
                            cfg_.primary_device, ExpertResidence::L1_Pinned, true, false};
  }

  // 2. L1A Dynamic LRU Hit
  if (auto it = l1_lru_map_.find(key); it != l1_lru_map_.end()) {
    stats_.l1_hits++;
    l1_lru_.splice(l1_lru_.begin(), l1_lru_, it->second);
    return ExpertSlotHandle{layer_id, expert_id, d_l1_pool_ + it->second->second * aligned_stride_,
                            cfg_.primary_device, ExpertResidence::L1_Cache, true, false};
  }

  // 3. Optional L1B Sidecar GPU Hit
  if (auto it = l1b_map_.find(key); it != l1b_map_.end()) {
    stats_.l1_sidecar_hits++;
    return ExpertSlotHandle{layer_id, expert_id, d_l1b_pool_ + it->second * aligned_stride_,
                            cfg_.sidecar_device, ExpertResidence::L1B_Sidecar, true, false};
  }

  // Locate record
  auto rit = records_.find(key);
  if (rit == records_.end()) {
    throw std::runtime_error("TieredExpertCache missing record for L" + std::to_string(layer_id) +
                             " E" + std::to_string(expert_id));
  }
  const auto& rec = rit->second;

  // 4. L2 Pinned Host RAM Hit (or read from L3 NVMe into L2 / bounce)
  void* host_src = nullptr;
  bool from_l2 = false;
  if (auto it = l2_lru_map_.find(key); it != l2_lru_map_.end()) {
    stats_.l2_hits++;
    from_l2 = true;
    l2_lru_.splice(l2_lru_.begin(), l2_lru_, it->second);
    host_src = static_cast<uint8_t*>(l2_buf_.data()) + it->second->second * aligned_stride_;
  } else if (l2_total_slots_ > 0) {
    std::size_t l2_slot = 0;
    if (l2_lru_.size() < l2_total_slots_) {
      l2_slot = l2_lru_.size();
    } else {
      l2_slot = l2_lru_.back().second;
      l2_lru_map_.erase(l2_lru_.back().first);
      l2_lru_.pop_back();
    }
    host_src = static_cast<uint8_t*>(l2_buf_.data()) + l2_slot * aligned_stride_;
    read_record_to_host(rec, host_src);
    l2_lru_.emplace_front(key, l2_slot);
    l2_lru_map_[key] = l2_lru_.begin();
  } else {
    host_src = io_bounce_.data();
    read_record_to_host(rec, host_src);
  }

  // 5. Admit into L1A Dynamic Cache (respecting TinyLFU 2nd-hit zero-thrash filter) or Staging Ring
  const std::size_t dyn_cap = l1_total_slots_ > l1_pinned_used_ ? (l1_total_slots_ - l1_pinned_used_) : 0;
  const bool admit = dyn_cap > 0 && (!cfg_.admit_on_second_hit || hits >= 2);
  if (admit) {
    std::size_t slot = 0;
    if (l1_lru_.size() < dyn_cap) {
      slot = l1_pinned_used_ + l1_lru_.size();
    } else {
      slot = l1_lru_.back().second;
      l1_lru_map_.erase(l1_lru_.back().first);
      l1_lru_.pop_back();
    }
    uint8_t* d_dst = d_l1_pool_ + slot * aligned_stride_;
    AB_CUDA_CHECK(cudaMemcpyAsync(d_dst, host_src, rec.byte_size, cudaMemcpyHostToDevice, copy_stream));
    stats_.bytes_h2d += rec.byte_size;
    l1_lru_.emplace_front(key, slot);
    l1_lru_map_[key] = l1_lru_.begin();
    return ExpertSlotHandle{layer_id, expert_id, d_dst, cfg_.primary_device,
                            ExpertResidence::L1_Cache, false, from_l2};
  }

  const std::size_t s_slot = (staging_cursor_++) % std::max<std::size_t>(1, cfg_.l1_staging_slots);
  uint8_t* d_dst = d_l1_staging_ + s_slot * aligned_stride_;
  AB_CUDA_CHECK(cudaMemcpyAsync(d_dst, host_src, rec.byte_size, cudaMemcpyHostToDevice, copy_stream));
  stats_.bytes_h2d += rec.byte_size;
  return ExpertSlotHandle{layer_id, expert_id, d_dst, cfg_.primary_device,
                          ExpertResidence::L1_Staging, false, from_l2};
}

TieredCacheStats TieredExpertCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

}  // namespace autobrane
