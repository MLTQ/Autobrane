#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lechaton {

// Elastic CUDA Virtual Memory Management (VMM) arena for DSA KV + Indexer caches.
// Reserves contiguous virtual address space for up to `max_tokens` (e.g. 1M tokens) at zero
// physical VRAM cost, then maps 2 MiB / 4 MiB physical granules on demand as context grows
// (zero 2x reallocation copy peak, stable device pointers for all kernels) and unmaps tail
// granules back to CUDA on `shrink()` / `reset_state()`.
//
// Resolves CUDA driver VMM entry points dynamically from `libcuda.so.1` (no `-lcuda` link dep).
// If VMM is unavailable on the host/driver, `init()` returns false and the caller falls back
// cleanly to `cudaMalloc`.
class KvArena {
 public:
  KvArena() = default;
  ~KvArena();

  KvArena(const KvArena&) = delete;
  KvArena& operator=(const KvArena&) = delete;

  bool init(int device_id, std::size_t max_tokens);

  // Reserve a contiguous VA region of `max_tokens * bytes_per_token` (rounded up to granule).
  // Returns the stable device pointer (unmapped until `ensure()`), or nullptr on failure.
  void* add(std::size_t bytes_per_token);

  // Map physical VRAM so at least the first `tokens` rows of every registered region are backed.
  // Returns false if VRAM is exhausted (partially mapped regions remain valid).
  bool ensure(std::size_t tokens);

  // Unmap and release every physical granule strictly past the first `tokens` rows.
  // Returns total physical bytes freed back to the CUDA driver.
  std::size_t shrink(std::size_t tokens);

  // Unmap all granules and release all reserved virtual address ranges.
  void release_all();

  bool active() const noexcept { return gran_ != 0 && !regions_.empty(); }
  std::size_t granule() const noexcept { return gran_; }
  std::size_t max_tokens() const noexcept { return max_tokens_; }
  std::size_t mapped_bytes() const noexcept;
  std::size_t reserved_bytes() const noexcept;
  std::size_t bytes_for(std::size_t tokens) const noexcept;

 private:
  struct Chunk {
    std::uint64_t handle = 0;  // CUmemGenericAllocationHandle
    std::size_t off = 0;
    std::size_t size = 0;
  };
  struct Region {
    std::uint64_t va = 0;  // CUdeviceptr
    std::size_t bytes_per_token = 0;
    std::size_t reserved = 0;
    std::size_t mapped = 0;
    std::vector<Chunk> chunks;
  };

  std::size_t round_up(std::size_t n) const noexcept {
    return gran_ ? ((n + gran_ - 1ULL) / gran_) * gran_ : n;
  }

  int dev_ = 0;
  std::size_t max_tokens_ = 0;
  std::size_t gran_ = 0;
  std::vector<Region> regions_;
};

// Optional VMM-backed contiguous expert slab that can trim tail chunks (16 MiB granularity)
// when KV expands and re-grow them in-place on reset without fragmenting VA space.
class VmmPoolArena {
 public:
  VmmPoolArena() = default;
  ~VmmPoolArena();

  VmmPoolArena(const VmmPoolArena&) = delete;
  VmmPoolArena& operator=(const VmmPoolArena&) = delete;

  bool init(int device_id, std::size_t max_bytes, std::size_t chunk_hint = 16ULL << 20);
  std::uint8_t* base() const noexcept { return reinterpret_cast<std::uint8_t*>(va_); }
  std::size_t mapped_bytes() const noexcept { return mapped_; }
  std::size_t reserved_bytes() const noexcept { return reserved_; }
  std::size_t granule() const noexcept { return gran_; }

  std::size_t trim_to(std::size_t keep_bytes);
  std::size_t grow_to(std::size_t target_bytes);
  void release_all();

 private:
  struct Chunk {
    std::uint64_t handle = 0;
    std::size_t off = 0;
    std::size_t size = 0;
  };

  std::size_t round_up(std::size_t n) const noexcept {
    return gran_ ? ((n + gran_ - 1ULL) / gran_) * gran_ : n;
  }

  int dev_ = 0;
  std::uint64_t va_ = 0;
  std::size_t gran_ = 0;
  std::size_t chunk_ = 0;
  std::size_t reserved_ = 0;
  std::size_t mapped_ = 0;
  std::vector<Chunk> chunks_;
};

// Query whether the CUDA driver supports VMM on `device_id` (returns granularity in bytes, or 0).
std::size_t query_cuda_vmm_granularity(int device_id);

}  // namespace lechaton
