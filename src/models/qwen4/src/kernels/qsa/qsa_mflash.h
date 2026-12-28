#pragma once

// Pure-GPU RAM-Paged MFlashKV Engine for Qwen4-35B-A3B (1M Context, Full FP8 K8V8, ZERO NVMe Writes!).
//
// Adapts the algorithmic core of MFlashKV (3-layer-ahead L-3 prefetch, per-layer adaptive cache
// bonus, cache-only reselection at L, pure-GPU LRU, and 4 KiB FP8 4-token KV pages) to workstation
// Host RAM over PCIe Gen4x16 (~25 GB/s — 4x faster than NVMe, 15x faster than Gen3x2 sidecar,
// and ZERO SSD write wear!):
//   - Full 1M K8V8 FP8 KV Cold Store (10.08 GiB / 10L) lives in pinned/UVA-mapped Host RAM.
//   - Fixed-size GPU FP8 LRU Page Pool (e.g. 1.5-2.0 GiB across 10L = 38K-50K hot 4-tok blocks/L).
//   - 100% GPU-resident page table + CLOCK LRU + UVA uint4 gather kernel on aux_stream at L-3:
//     ZERO CPU syncs, stays inside the monolithic decode/verify CUDA Graph!

#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace qwunner::kernels {

// Exact byte size of one 4-token FP8 K8V8 block for 1 QSA layer (H_kv=2, D=256):
//   K: 4 * 2 * 256 = 2048 B, V: 4 * 2 * 256 = 2048 B, K_scale + V_scale: 4 * 2 * 4 = 32 B -> 4128 B
//   (aligned to 4160 B / 16B-coalesced for uint4 UVA transfers).
[[nodiscard]] constexpr std::size_t qsa_mflash_k8v8_block_bytes(std::int32_t kv_heads,
                                                                std::int32_t head_dim,
                                                                std::int32_t block_sz = 4) noexcept {
  const std::size_t kv_bytes = static_cast<std::size_t>(block_sz) * kv_heads * head_dim * 2ull;
  const std::size_t sc_bytes = static_cast<std::size_t>(block_sz) * kv_heads * 4ull;
  return ((kv_bytes + sc_bytes) + 63ull) & ~63ull;
}

struct MFlashLayerStats {
  std::uint64_t lookups = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  float adaptive_bonus = 0.0f;
};

class QsaRamMFlashCache {
 public:
  QsaRamMFlashCache(std::int32_t num_qsa_layers, std::int32_t kv_heads, std::int32_t head_dim,
                    std::int32_t logical_max_ctx, std::int32_t gpu_pool_blocks_per_layer,
                    std::int32_t block_sz, cudaStream_t stream);
  ~QsaRamMFlashCache();

  QsaRamMFlashCache(const QsaRamMFlashCache&) = delete;
  QsaRamMFlashCache& operator=(const QsaRamMFlashCache&) = delete;

  void reset(cudaStream_t stream);

  // Pure-GPU (100% CUDA-graph capturable!) L-3 prefetch + UVA Host-RAM gather on `aux_stream`:
  //   1. Resolves `selected_blocks[0..T*top_blocks)` against `block_to_slot[layer]`.
  //   2. Allocates GPU pool slots for any misses via pure-GPU CLOCK LRU.
  //   3. Gathers missing 4-token FP8 K8V8 blocks directly from UVA pinned Host RAM -> GPU pool!
  //   4. Updates per-layer adaptive cache bonus toward `target_misses_per_step`.
  void prefetch_blocks_gpu(std::int32_t layer, const std::int32_t* selected_blocks_dev,
                           const std::int32_t* counts_dev, std::int32_t T,
                           std::int32_t top_blocks, std::int32_t target_misses_per_step,
                           cudaStream_t aux_stream);

  // Pure-GPU write-through of a completed 4-token FP8 block from GPU pool -> pinned Host RAM
  // (runs asynchronously on `aux_stream` during prefill or every 4th decode token; zero NVMe I/O!).
  void spill_block_to_ram_gpu(std::int32_t layer, std::int32_t logical_block,
                              std::int32_t phys_slot, cudaStream_t aux_stream);

  // Device pointers for CUDA-graph-resident indexing & adaptive bonus scoring.
  [[nodiscard]] const std::int32_t* block_to_slot_dev(std::int32_t layer) const noexcept;
  [[nodiscard]] const float* adaptive_bonus_dev(std::int32_t layer) const noexcept;
  [[nodiscard]] void* gpu_pool_base(std::int32_t layer) const noexcept;
  [[nodiscard]] std::size_t block_stride_bytes() const noexcept;
  [[nodiscard]] std::size_t gpu_vram_bytes() const noexcept;
  [[nodiscard]] std::size_t host_ram_bytes() const noexcept;
  [[nodiscard]] MFlashLayerStats layer_stats(std::int32_t layer) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwunner::kernels
