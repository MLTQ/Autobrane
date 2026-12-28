#pragma once

// Dynamic-dimension Qwen Sparse Attention (QSA) & Dense Full GQA CUDA kernels.
// Supports arbitrary (q_heads, kv_heads, head_dim in {64,128,256}, rotary_dim, output_gate,
// indexer_heads, indexer_dim, indexer_block, indexer_top_blocks), plus BF16 / K8V8 / K8V4 KV caches
// on both primary GPU (sm_89) and sm_120a GPU (sm_120a).

#include "qwunner/config.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

struct QsaGeom {
  std::int32_t q_heads = 16;
  std::int32_t kv_heads = 2;
  std::int32_t head_dim = 256;       // 64, 128, or 256
  std::int32_t rotary_dim = 64;      // <= head_dim, even
  float rope_theta = 1e7f;
  float rms_eps = 1e-6f;
  bool attn_output_gate = true;      // qkv has [query|gate] interleaved per head

  // Optional YaRN RoPE scaling for >1M multi-million context (rope_scale <= 1.0 => exact native RoPE).
  float rope_scale = 1.0f;
  std::int32_t yarn_orig_ctx = 1048576;
  float yarn_beta_fast = 32.0f;
  float yarn_beta_slow = 1.0f;
  float yarn_attn_factor = 1.0f;

  // Sparse indexer (top_blocks == 0 => dense causal full attention).
  std::int32_t indexer_heads = 4;
  std::int32_t indexer_head_dim = 128;
  std::int32_t indexer_block = 4;
  std::int32_t indexer_top_blocks = 512;

  [[nodiscard]] std::int32_t q_proj_rows() const noexcept {
    return q_heads * head_dim * (attn_output_gate ? 2 : 1);
  }
  [[nodiscard]] std::int32_t kv_dim() const noexcept { return kv_heads * head_dim; }
  [[nodiscard]] std::int32_t qkv_rows() const noexcept { return q_proj_rows() + 2 * kv_dim(); }
};

struct QsaIndexerOpts {
  model::IdxFormat format = model::IdxFormat::BF16;
  std::int32_t expand_window = 0;  // 0 = exact baseline; >1 expands top peaks into W-block sentence windows
  float head_bonus = 0.0f;         // 0.0 = exact baseline; >0 adds alpha * max_h(ReLU(q_h . k_b))
  bool shared_idx = false;         // false = exact per-token; true = share token-0 history across T<=8
  std::int32_t max_blocks_cap = 0; // >0 & <= 32768 => skip unreachable 2-pass/overflow kernels (-40 launches/step)
};

inline constexpr std::int32_t kQsaSinkToks = 64;
inline constexpr std::int32_t kQsaRingToks = 64;
inline constexpr std::int32_t kQsaBmsTile = 16;

struct QsaKvCache {
  model::KvFormat format = model::KvFormat::K8V4;
  std::int32_t capacity_tokens = 0;
  std::int32_t kv_heads = 0;
  std::int32_t head_dim = 0;
  void* k = nullptr;        // [cap, kv_heads, D] BF16/E4M3 or [cap, kv_heads, D/2] TQ4 or [D/4] LD2
  void* v = nullptr;        // [cap, kv_heads, D] BF16/E4M3 or [cap, kv_heads, D/2] NVFP4/TQ4 or [D/4] LD2
  void* k_scale = nullptr;  // [cap, kv_heads] __half (K8V8/K8V4/K4V4/LD2)
  void* v_scale = nullptr;  // [cap, kv_heads] __half (K8V8/K4V4/LD2) or [cap, kv_heads, D/16] E4M3 (K8V4)

  // SealKV-inspired 3-region storage for K4V4 (both anchor TQ4 and LoopDelta-2):
  //   - pos < 64: lossless rotated FP16 in sink_k / sink_v ([min(cap,64), kv_heads, D])
  //   - 64 <= pos < tail_start: 16-token Block Mean Subtraction (bms_k / bms_v) + TQ4 / LD2 residual
  //   - pos >= tail_start: lossless rotated FP16 in 64-slot ring_k / ring_v ([64, kv_heads, D])
  void* sink_k = nullptr;   // [min(cap,64), kv_heads, D] __half (rotated signed-FWHT space)
  void* sink_v = nullptr;
  void* ring_k = nullptr;   // [64, kv_heads, D] __half (rotated signed-FWHT space)
  void* ring_v = nullptr;
  void* bms_k = nullptr;    // [num_tiles, kv_heads, D/2 + D/8] (D/2 INT4 codes + D/16 __half group scales)
  void* bms_v = nullptr;

  // Optional LoopDelta-2 (2-bit closed-loop residual against pass-0 K4V4 anchor in signed-FWHT space).
  bool is_loop_delta = false;
  const void* anchor_k = nullptr;
  const void* anchor_k_scale = nullptr;
  const void* anchor_v = nullptr;
  const void* anchor_v_scale = nullptr;
  const void* anchor_bms_k = nullptr;
  const void* anchor_bms_v = nullptr;

  // Optional Tiered GPU Slab indirection for K4V4 (nullptr => direct contiguous VRAM cache, zero overhead).
  // Maps logical 16-token BMS tile `kp >> 4` -> physical slab slot in `[0, slab_slots)` (or -1 if cold).
  const std::int32_t* tile_to_slot = nullptr;
  std::int32_t logical_capacity_tokens = 0;  // full logical max_ctx when tile_to_slot != nullptr
};

inline constexpr std::int32_t kQsaIndexerScoreBatch = 8;
inline constexpr std::int32_t kQsaIndexerSeedBlocks = 32768;
inline constexpr std::int32_t kQsaIndexerMaxCand = 131072;

std::size_t qsa_kv_layer_bytes(model::KvFormat fmt, std::int32_t kv_heads, std::int32_t head_dim,
                               std::int32_t capacity_tokens, bool is_loop_delta = false);
QsaKvCache qsa_kv_cache_view(model::KvFormat fmt, std::int32_t kv_heads, std::int32_t head_dim,
                             std::int32_t capacity_tokens, void* base, bool is_loop_delta = false);

// Bytes per 4-token indexer block key record:
//   BF16: idx_dim * 2 (256 B @ D=128)
//   FP8:  idx_dim + 4 (132 B @ D=128)
//   Q4_0: idx_dim / 2 + (idx_dim / 32) * 2 (72 B @ D=128, 8B-aligned)
[[nodiscard]] inline std::size_t qsa_indexer_block_stride(std::int32_t idx_dim,
                                                          model::IdxFormat fmt) noexcept {
  switch (fmt) {
    case model::IdxFormat::FP8: return static_cast<std::size_t>(idx_dim + 4);
    case model::IdxFormat::Q4_0:
      return static_cast<std::size_t>(idx_dim / 2) + static_cast<std::size_t>((idx_dim + 31) / 32) * 2ull;
    case model::IdxFormat::Auto:
    case model::IdxFormat::BF16:
    default: return static_cast<std::size_t>(idx_dim) * 2ull;
  }
}

[[nodiscard]] inline std::size_t qsa_indexer_block_bytes(std::int32_t max_blocks,
                                                         std::int32_t idx_dim,
                                                         model::IdxFormat fmt) noexcept {
  return static_cast<std::size_t>(max_blocks) * qsa_indexer_block_stride(idx_dim, fmt);
}

[[nodiscard]] inline std::size_t qsa_indexer_block_bytes(std::int32_t max_blocks,
                                                         std::int32_t idx_dim,
                                                         bool idx_fp8) noexcept {
  return qsa_indexer_block_bytes(max_blocks, idx_dim,
                                 idx_fp8 ? model::IdxFormat::FP8 : model::IdxFormat::BF16);
}

// Fixed-size workspace bytes for the exact fused multi-token QSA indexer + 8-bit radix top-K
// (~9.0 MiB independent of max_ctx up to 32M+ tokens!).
[[nodiscard]] std::size_t qsa_indexer_workspace_bytes() noexcept;

// 1. Q/K RMSNorm + partial NeoX RoPE (with optional YaRN scaling & optional 3D mRoPE).
// qkv: BF16 [T, qkv_rows]. q_out: BF16 [T, q_heads, D]. k_out: BF16 [T, kv_heads, D].
void qsa_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const std::int32_t* positions, std::int32_t T, const QsaGeom& geom,
                      __nv_bfloat16* q_out, __nv_bfloat16* k_out, cudaStream_t stream,
                      const std::int32_t* mrope_pos = nullptr, std::int32_t mrope_ld = 0,
                      const std::int32_t* rope_delta_dev = nullptr);

// 2. Append K (from k_out [T, kv_heads, D]) and V (from qkv at v_offset, stride qkv_ld) into KV cache.
// For K8V8 / K8V4 / K4V4, applies normalized Sylvester FWHT before quantization on sm_75, sm_89, sm_120a.
void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v_base,
                   std::int32_t v_ld, const std::int32_t* positions, std::int32_t T,
                   cudaStream_t stream);

// 2b. Fused Q/K RMSNorm + RoPE + KV-cache append in one launch (eliminates k_scratch round-trip).
// Uses 1 warp/CTA for decode (T <= 8) and 8 warps/CTA for prefill (T > 8) on BF16 / K8V8 / K8V4.
// For K4V4 (Sink+BMS+Slab), cleanly delegates to qsa_qk_norm_rope + qsa_kv_append using k_scratch.
void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm,
                                const std::int32_t* positions, std::int32_t T, const QsaGeom& geom,
                                __nv_bfloat16* q_out, __nv_bfloat16* k_scratch, cudaStream_t stream,
                                const std::int32_t* mrope_pos = nullptr, std::int32_t mrope_ld = 0,
                                const std::int32_t* rope_delta_dev = nullptr);

// 3. QSA Indexer prepare: normalizes + RoPEs indexer queries q_idx [T, idx_heads, idx_dim] and
// updates 16-slot raw-key ring + 4-token block-averaged keys (`block_keys`: BF16, FP8, or Q4_0).
void qsa_indexer_prepare(const __nv_bfloat16* idx_qk, const std::int32_t* positions, std::int32_t T,
                         const float* q_norm, const float* k_norm, const QsaGeom& geom,
                         __nv_bfloat16* ring, void* block_keys, __nv_bfloat16* q_idx,
                         cudaStream_t stream, model::IdxFormat idx_fmt,
                         const std::int32_t* mrope_pos = nullptr, std::int32_t mrope_ld = 0,
                         const std::int32_t* rope_delta_dev = nullptr);

inline void qsa_indexer_prepare(const __nv_bfloat16* idx_qk, const std::int32_t* positions,
                                std::int32_t T, const float* q_norm, const float* k_norm,
                                const QsaGeom& geom, __nv_bfloat16* ring, void* block_keys,
                                __nv_bfloat16* q_idx, cudaStream_t stream, bool idx_fp8 = false) {
  qsa_indexer_prepare(idx_qk, positions, T, q_norm, k_norm, geom, ring, block_keys, q_idx, stream,
                      idx_fp8 ? model::IdxFormat::FP8 : model::IdxFormat::BF16);
}

// 4. Exact fused multi-token QSA Indexer + Radix Top-K (+ optional EXPAND / head_bonus / shared_idx).
// Uses a constant ~9.0 MiB `workspace` (allocated with `qsa_indexer_workspace_bytes()`) for ANY max_ctx!
// 100% CUDA-Graph safe and 100% mathematically exact vs brute-force top-K when expand_window==0 & !shared_idx.
void qsa_indexer_score_topk(const __nv_bfloat16* q_idx, const void* block_keys,
                            const std::int32_t* positions, std::int32_t T, const QsaGeom& geom,
                            void* workspace, std::int32_t* selected, std::int32_t* counts,
                            cudaStream_t stream, const QsaIndexerOpts& opts);

// Split-K count & workspace size for wave-balanced Tensor-Core QSA decode attention (T <= 16).
[[nodiscard]] std::int32_t qsa_attention_splits(std::int32_t T) noexcept;
[[nodiscard]] std::size_t qsa_attention_workspace_bytes(std::int32_t max_tokens,
                                                        std::int32_t q_heads,
                                                        std::int32_t head_dim) noexcept;

// 5. Sparse / Dense QSA attention with optional sigmoid(gate) output gating.
// Reads `selected` [T, top_blocks] & `counts` [T] when `selected != nullptr && geom.indexer_top_blocks > 0`,
// otherwise attends densely over [0 .. positions[t]].
// Uses wave-balanced split-K Tensor-Core decode (when workspace provided), 4-query dense & 2-query
// sparse pair K8V8/K8V4 TC prefill (with native sm_89+ FP8 MMA for QK^T), and preserves exact
// K4V4 Sink+BMS+LoopDelta2+TieredSlab & arbitrary head_dim {64, 128, 256} support.
// Output: BF16 [T, q_heads * head_dim].
void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t T, const QsaGeom& geom,
                   __nv_bfloat16* out, cudaStream_t stream, void* workspace = nullptr,
                   std::size_t workspace_bytes = 0, std::int32_t first_pos = -1,
                   std::int32_t sealed_end_pos = -1);

// Bytes required for one packed KV slice `[tok_start, tok_start + tok_count)` of a single QSA layer
// (plus optional `idx_block_keys` when `idx_block > 0 && idx_dim > 0`, and K4V4 FP16 sink when `tok_start == 0`).
// Requires `tok_start` and `tok_count` aligned to `kQsaBmsTile` (16) and `idx_block` (4).
std::size_t qsa_kv_slice_bytes(const QsaKvCache& cache, std::int32_t tok_start,
                               std::int32_t tok_count, std::int32_t idx_block,
                               std::int32_t idx_dim, model::IdxFormat idx_fmt) noexcept;

inline std::size_t qsa_kv_slice_bytes(const QsaKvCache& cache, std::int32_t tok_start,
                                      std::int32_t tok_count, std::int32_t idx_block,
                                      std::int32_t idx_dim, bool idx_fp8) noexcept {
  return qsa_kv_slice_bytes(cache, tok_start, tok_count, idx_block, idx_dim,
                            idx_fp8 ? model::IdxFormat::FP8 : model::IdxFormat::BF16);
}

// Copies a packed KV+indexer slice D2H (`to_host=true`) or H2D (`to_host=false`) asynchronously.
void qsa_copy_kv_slice(const QsaKvCache& cache, void* idx_block_keys, std::int32_t tok_start,
                       std::int32_t tok_count, std::int32_t idx_block, std::int32_t idx_dim,
                       model::IdxFormat idx_fmt, void* host_buf, bool to_host, cudaStream_t stream);

inline void qsa_copy_kv_slice(const QsaKvCache& cache, void* idx_block_keys, std::int32_t tok_start,
                              std::int32_t tok_count, std::int32_t idx_block, std::int32_t idx_dim,
                              bool idx_fp8, void* host_buf, bool to_host, cudaStream_t stream) {
  qsa_copy_kv_slice(cache, idx_block_keys, tok_start, tok_count, idx_block, idx_dim,
                    idx_fp8 ? model::IdxFormat::FP8 : model::IdxFormat::BF16, host_buf, to_host,
                    stream);
}

// Bytes required for ephemeral boundary rings of one QSA layer (K4V4 64-slot FP16 ring + 16-slot idx_ring).
std::size_t qsa_ephemeral_bytes(const QsaKvCache& cache, std::int32_t idx_dim) noexcept;

// Copies ephemeral boundary rings D2H (`to_host=true`) or H2D (`to_host=false`) asynchronously.
void qsa_copy_ephemeral(const QsaKvCache& cache, void* idx_ring, std::int32_t idx_dim,
                        void* host_buf, bool to_host, cudaStream_t stream);

}  // namespace qwunner::kernels
