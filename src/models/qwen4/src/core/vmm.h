// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#pragma once

// CUDA Virtual Memory Management (VMM) demand-paged device memory pool.
// Reserves one stable virtual address range via `cuMemAddressReserve` and lazily commits
// 2 MiB physical VRAM chunks as context grows, loaded dynamically via
// `cudaGetDriverEntryPointByVersion` (zero `libcuda` link dependency, 100% CUDA-graph safe!).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwunner {

// One contiguous byte range inside a `VmmDemandPool` whose mapped prefix grows with token count.
// If `tokens_per_unit == 0`, the entire `[offset, offset + total_bytes)` range is mapped eagerly
// at initialization (e.g., fixed-size K4V4 sink/ring regions).
struct VmmPositionPlane {
  std::size_t offset = 0;          // byte offset from pool base VA
  std::size_t total_bytes = 0;     // full reserved bytes for max_ctx
  std::size_t bytes_per_unit = 0;  // bytes per unit (e.g., per token or per tile/block)
  std::int32_t tokens_per_unit = 1;// 0 => always fully mapped; >=1 => ceil(tokens / tokens_per_unit) units
};

class VmmDemandPool {
 public:
  static constexpr std::int32_t kDefaultInitTokens = 4096;
  static constexpr std::int32_t kDefaultGrowStep = 4096;

  // Attempts to create a VMM demand-paged pool on `device`. Returns nullptr if the driver/GPU
  // does not support VMM or VA reservation fails (callers cleanly fall back to DeviceBuffer).
  static std::unique_ptr<VmmDemandPool> try_create(
      std::size_t total_bytes, std::int32_t capacity_tokens,
      std::vector<VmmPositionPlane> planes, std::int32_t init_tokens = kDefaultInitTokens,
      std::int32_t grow_step = kDefaultGrowStep, int device = -1);

  ~VmmDemandPool();

  VmmDemandPool(const VmmDemandPool&) = delete;
  VmmDemandPool& operator=(const VmmDemandPool&) = delete;

  // Lazily commits physical 2 MiB chunks covering `[0, needed_tokens)` across all registered
  // position planes (coalesced into contiguous `cuMemCreate` runs, zero VA pointer changes!).
  void ensure_tokens(std::int32_t needed_tokens);

  [[nodiscard]] void* base() const noexcept;
  [[nodiscard]] std::size_t reserved_bytes() const noexcept;
  [[nodiscard]] std::size_t mapped_bytes() const noexcept;
  [[nodiscard]] std::size_t granularity() const noexcept;
  [[nodiscard]] std::int32_t capacity_tokens() const noexcept;
  [[nodiscard]] std::int32_t mapped_tokens() const noexcept;

 private:
  struct Impl;
  explicit VmmDemandPool(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwunner
