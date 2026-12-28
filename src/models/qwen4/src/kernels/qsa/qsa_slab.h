#pragma once

// Single-GPU Tiered Neural-Index QSA Cold KV Manager for Qwunner (K4V4 SealKV Sink+BMS).
//
// Keeps:
//   - Lossless FP16 Attention Sink (pos < 64) & 64-slot Recent Ring 100% resident in GPU VRAM
//   - Fixed-size GPU CLOCK LRU Hot Slab of `slab_tokens` K4V4 tokens (e.g. 64K = 360 MiB / 10L)
//   - Full logical Cold KV Store of 16-token immutable K4V4 BMS tiles (8,960 B/tile/layer) in
//     demand-paged Host RAM (MAP_ANONYMOUS) or an optional sparse mmap file (`--kv-cold-dir`)
//
// Write-through on tile seal -> ZERO D2H eviction flushes!
// 100% bit-exact vs full-VRAM K4V4 Sink+BMS.

#include "kernels/qsa/qsa.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace qwunner::kernels {

struct QsaSlabStats {
  std::uint64_t tile_lookups = 0;
  std::uint64_t tile_hits = 0;
  std::uint64_t tile_misses = 0;
  std::uint64_t tiles_written_through = 0;
  std::uint64_t evictions = 0;
  double cold_fetch_ms = 0.0;
  double write_through_ms = 0.0;

  [[nodiscard]] double hit_rate() const noexcept {
    return tile_lookups > 0 ? (static_cast<double>(tile_hits) / static_cast<double>(tile_lookups))
                            : 1.0;
  }
};

// Packed byte size of one 16-token K4V4 BMS tile for a single layer.
[[nodiscard]] constexpr std::size_t qsa_k4v4_tile_bytes(std::int32_t kv_heads,
                                                        std::int32_t head_dim) noexcept {
  const std::size_t H = static_cast<std::size_t>(kv_heads);
  const std::size_t D = static_cast<std::size_t>(head_dim);
  const std::size_t bms = D / 2 + D / 8;
  // 16 tok * H * (D/2 K + 2 K_scale + D/2 V + 2 V_scale) + H * (bms K + bms V)
  return 16ull * H * (D + 4ull) + 2ull * H * bms;
}

class QsaTieredSlab {
 public:
  QsaTieredSlab(std::int32_t num_layers, std::int32_t kv_heads, std::int32_t head_dim,
                std::int32_t logical_max_ctx, std::int32_t slab_tokens,
                const std::filesystem::path& cold_dir, cudaStream_t stream);
  ~QsaTieredSlab();

  QsaTieredSlab(const QsaTieredSlab&) = delete;
  QsaTieredSlab& operator=(const QsaTieredSlab&) = delete;

  // Returns the configured QsaKvCache view for layer `layer` (with `tile_to_slot` populated).
  [[nodiscard]] QsaKvCache layer_cache_view(std::int32_t layer) const noexcept;

  [[nodiscard]] std::int32_t num_layers() const noexcept;
  [[nodiscard]] std::int32_t slab_tokens() const noexcept;
  [[nodiscard]] std::int32_t logical_max_ctx() const noexcept;
  [[nodiscard]] std::size_t gpu_vram_bytes() const noexcept;
  [[nodiscard]] std::size_t cold_backing_bytes() const noexcept;
  [[nodiscard]] QsaSlabStats stats() const noexcept;

  // Resets all GPU page tables, CLOCK state, and stats (new conversation).
  void reset(cudaStream_t stream);

  // 1. Before `qsa_kv_append(layer, pos0 .. pos0+T-1)`:
  //    Ensures every 16-token tile `[first_tile .. last_tile]` that will be sealed in this step
  //    has a physical GPU slab slot assigned in `tile_to_slot`.
  //    Returns true if one or more tiles will be sealed (and thus need `write_through_sealed`).
  bool prepare_seal_slots(std::int32_t layer, std::int32_t pos0, std::int32_t T,
                          cudaStream_t stream);

  // 2. Immediately after `qsa_kv_append(layer, pos0 .. pos0+T-1)` (only call when
  //    `prepare_seal_slots` returned true):
  //    Packs newly sealed 16-token tiles from GPU slab and writes them through to the Cold Store.
  void write_through_sealed(std::int32_t layer, std::int32_t pos0, std::int32_t T,
                            cudaStream_t stream);

  // 3. After `qsa_indexer_score_topk` and BEFORE `qsa_attention`:
  //    Detects any cold 16-token tiles referenced by `selected_dev[0..T-1]` (or dense `[64..pos]`),
  //    updates CLOCK LRU touch bits, fetches any misses from Cold Store into GPU slab via batched
  //    pinned H2D scatter, and updates `tile_to_slot_dev`.
  //    Fast-path when 0 misses: zero H2D copies, zero scatter kernels!
  void ensure_selected_resident(std::int32_t layer, const std::int32_t* selected_dev,
                                const std::int32_t* counts_dev, const std::int32_t* positions_dev,
                                std::int32_t T, std::int32_t top_blocks, std::int32_t block_sz,
                                cudaStream_t stream, std::int32_t sealed_end_pos = -1);

  // Prefix-cache compatibility helpers: copy logical aligned slice `[tok_start, tok_start+tok_count)`
  // (plus sink if `tok_start == 0`) directly from/to Cold Store + GPU sink/page table.
  void copy_logical_kv_slice(std::int32_t layer, std::int32_t tok_start, std::int32_t tok_count,
                             void* host_buf, bool to_host, cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwunner::kernels
