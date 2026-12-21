#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace whalord::kernels {

// Exact RMSNorm matching DeepSeek-V4.1 (norm_eps = 1e-20 in FP32).
void launch_rmsnorm_f32(
    const float* x,       // [B, D]
    const float* weight,  // [D] FP32
    float* y,             // [B, D]
    int B,
    int D,
    float eps = 1e-20f,
    cudaStream_t stream = nullptr);

void launch_rmsnorm_bf16w_f32(
    const float* x,              // [B, D]
    const __nv_bfloat16* weight, // [D] BF16 (as stored in compact.safetensors)
    float* y,                    // [B, D]
    int B,
    int D,
    float eps = 1e-20f,
    cudaStream_t stream = nullptr);

// Precompute YaRN rotary inverse frequencies [rope_dim / 2] in FP64 (256 bytes total for any context up to 1M+!).
std::vector<double> precompute_yarn_inv_freq_host(
    int rope_dim,
    int original_seq_len,
    float rope_theta,
    float rope_factor,
    float beta_fast,
    float beta_slow);

// Precompute YaRN rotary frequencies [max_seq_len, rope_dim] as interleaved (cos, sin) floats (kept for unit tests).
std::vector<float> precompute_yarn_rope_host(
    int rope_dim,
    int max_seq_len,
    int original_seq_len,
    float rope_theta,
    float rope_factor,
    float beta_fast,
    float beta_slow);

// On-the-fly single-position YaRN RoPE using 256-byte FP64 `inv_freq` table (0 B scaling VRAM at 1M context!).
void launch_apply_rope_tail_yarn_pos_f32(
    float* x,                // [n_heads, head_dim]
    const double* inv_freq,  // [rope_dim / 2] FP64
    int pos,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse = false,
    cudaStream_t stream = nullptr);

// Round-to-nearest-even FP32 -> BF16 (stored as uint16_t; works identically on sm_75 Turing and sm_89 Ada!).
void launch_cast_f32_to_bf16_u16(
    const float* src,
    std::uint16_t* dst,
    int N,
    cudaStream_t stream = nullptr);

// Gather `n_rows` BF16 rows of width `cols` via `idxs[0..n_rows-1]` (or contiguous 0..n_rows-1 if idxs == nullptr).
void launch_gather_bf16_rows(
    const std::uint16_t* src_table,
    const int* idxs,
    int n_rows,
    int cols,
    std::uint16_t* dst_contig,
    cudaStream_t stream = nullptr);

// Per-row symmetric INT8 quantization (1.98x smaller than BF16 -> 1.62 GiB for full 1M context on sidecar GPU!).
void launch_quant_row_f32_to_i8(
    const float* src,
    std::int8_t* dst_i8,
    float* dst_scale,
    int cols,
    cudaStream_t stream = nullptr);

// Vectorized 128-bit gather of `n_rows` INT8 rows + per-row FP32 scales (`idxs == nullptr` => contiguous 0..n_rows-1).
void launch_gather_i8_rows(
    const std::int8_t* src_i8,
    const float* src_sc,
    const int* idxs,
    int n_rows,
    int cols,
    std::int8_t* dst_i8,
    float* dst_sc,
    cudaStream_t stream = nullptr);

// Apply interleaved RoPE (or inverse RoPE when inverse=true) in-place to the trailing `rope_dim`
// channels of `x [B, n_heads, head_dim]`.
void launch_apply_rope_tail_f32(
    float* x,              // [B, n_heads, head_dim]
    const float* cos_sin,  // [max_seq_len, rope_dim]
    const int* positions,  // [B]
    int B,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse = false,
    cudaStream_t stream = nullptr);

// Single-position RoPE convenience wrapper (no device positions array needed for decode step!).
void launch_apply_rope_tail_pos_f32(
    float* x,              // [n_heads, head_dim]
    const float* cos_sin,  // [max_seq_len, rope_dim]
    int pos,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse = false,
    cudaStream_t stream = nullptr);

// Exact DeepSeek-V4.1 Latent Sparse Attention (single decode token, 64 heads, head_dim=512):
//   Attends over `win_len` entries in `window_kv [win_cap, 512]` (valid slots 0..win_len-1)
//   PLUS `comp_topk_len` entries gathered via `comp_idxs[0..comp_topk_len-1]` from `compress_kv [comp_cap, 512]`,
//   including exact learnable `attn_sink[n_heads]` denominator term!
void launch_sparse_attn_decode_f32(
    const float* q,                // [n_heads, head_dim]
    const float* window_kv,        // [win_cap, head_dim] (ring buffer; slots 0..win_len-1 active)
    int win_len,                   // min(pos + 1, window_size)
    const float* compress_kv,      // [comp_cap, head_dim] (nullptr if compress_ratio == 0)
    const int* comp_idxs,          // [comp_topk_len] indices into compress_kv (-1 ignored)
    int comp_topk_len,             // number of compressed indices (<= 512)
    const float* attn_sink,        // [n_heads]
    float* out,                    // [n_heads, head_dim]
    int n_heads,
    int head_dim,
    float softmax_scale,
    cudaStream_t stream = nullptr);

// BF16-compressed variant of DeepSeek-V4.1 Latent Sparse Attention (2x smaller KV & 2x higher BW;
// if `comp_idxs == nullptr`, reads `compress_kv_bf16` contiguously for indices 0..comp_topk_len-1!).
void launch_sparse_attn_decode_bf16comp_f32(
    const float* q,
    const float* window_kv,
    int win_len,
    const std::uint16_t* compress_kv_bf16,
    const int* comp_idxs,
    int comp_topk_len,
    const float* attn_sink,
    float* out,
    int n_heads,
    int head_dim,
    float softmax_scale,
    cudaStream_t stream = nullptr);

// INT8-compressed variant of DeepSeek-V4.1 Latent Sparse Attention (4x smaller than FP32, 2x smaller than BF16;
// fits full 1M KV in 1.62 GiB on sidecar GPU alongside the 4.12 GiB DSpark speculative drafter!).
void launch_sparse_attn_decode_i8comp_f32(
    const float* q,
    const float* window_kv,
    int win_len,
    const std::int8_t* compress_kv_i8,
    const float* compress_kv_sc,
    const int* comp_idxs,
    int comp_topk_len,
    const float* attn_sink,
    float* out,
    int n_heads,
    int head_dim,
    float softmax_scale,
    cudaStream_t stream = nullptr);

// Exact DeepSeek-V4.1 Indexer scoring over `compress_len` FP32 compressed keys:
void launch_indexer_score_f32(
    const float* q_idx,              // [index_n_heads, index_head_dim] (32 x 128)
    const float* index_k,            // [compress_len, index_head_dim]  (T x 128)
    const float* weights,            // [index_n_heads] (already scaled by (128*32)^-0.5)
    const std::uint8_t* candidates,  // [compress_len] optional bool mask (nullptr if unused)
    float* scores_out,               // [compress_len]
    int compress_len,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream = nullptr);

// BF16 Indexer scoring over `compress_len` compressed keys (runs on both primary GPU sm_89 and sidecar GPU sm_75!).
void launch_indexer_score_bf16k_f32(
    const float* q_idx,
    const std::uint16_t* index_k_bf16,
    const float* weights,
    const std::uint8_t* candidates,
    float* scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream = nullptr);

// INT8 Indexer scoring over `compress_len` compressed keys (sm_75 & sm_89 native, 2x faster BW than BF16!).
void launch_indexer_score_i8k_f32(
    const float* q_idx,
    const std::int8_t* index_k_i8,
    const float* index_k_sc,
    const float* weights,
    const std::uint8_t* candidates,
    float* scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream = nullptr);

// Select top-k indices (sorted ascending) from `scores[0..compress_len-1]`, plus optional
// candidate block mask generation at `candidate_source_layer_id` (L20).
// Returns the exact count of valid (>= 0) selected indices in `topk_idxs_out`.
int launch_indexer_select_topk_f32(
    const float* scores,             // [compress_len]
    int compress_len,
    int topk,                        // <= 512
    bool emit_candidates,
    int candidate_topk_blocks,
    int candidate_block_size,
    std::uint8_t* candidates_out,    // [compress_len] (written if emit_candidates)
    int* topk_idxs_out,              // [min(topk, compress_len)] sorted ascending
    cudaStream_t stream = nullptr);

// Bit-packed candidate mask byte stride (1 bit/token, 4-byte aligned -> 8x smaller VRAM!).
inline constexpr std::size_t cand_bitset_bytes(std::size_t n_tokens) noexcept {
  return ((n_tokens + 31ULL) >> 5) * 4ULL;
}

// Batched INT8 Indexer scoring for `B` consecutive tokens (`pos = start_pos0 + b`,
// `comp_len(b) = (start_pos0 + b + 1) / compress_ratio`) with bit-packed candidate masks.
// Loads each compressed key row ONCE into registers and scores all `B` tokens (up to 32x less BW!).
void launch_indexer_score_batch_i8k_bitcand_f32(
    const float* q_idx_batch,          // [B, index_n_heads, index_head_dim]
    const std::int8_t* index_k_i8,     // [max_comp_len, index_head_dim]
    const float* index_k_sc,           // [max_comp_len]
    const float* weights_batch,        // [B, index_n_heads]
    const std::uint8_t* cand_bits,     // [B, cand_stride_bytes] bit-packed (nullptr if unused)
    std::size_t cand_stride_bytes,
    float* scores_batch,               // [B, score_stride]
    std::size_t score_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream = nullptr);

// Multi-SM coalesced, zero-atomic batched top-k (+ optional bit-packed candidate block mask at L20).
// Launches `B` thread blocks concurrently across SMs (`<<<B, 256>>>`) instead of `B` serial `<<<1, 256>>>`!
void launch_indexer_select_topk_batch_bitcand_f32(
    const float* scores_batch,         // [B, score_stride]
    std::size_t score_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int topk,                          // <= 512
    bool emit_candidates,
    int candidate_topk_blocks,
    int candidate_block_size,          // 8 in DeepSeek-V4.1 (exact 1 byte/block!)
    std::uint8_t* cand_bits_out,       // [B, cand_stride_bytes] (written if emit_candidates)
    std::size_t cand_stride_bytes,
    int* topk_idxs_batch_out,          // [B, topk] sorted ascending, -1 padded
    cudaStream_t stream = nullptr);

// Softmax-pooled 2-token compressor step (for compress_ratio == 2 on L02, L08, L14):
//   out[d] = (kv0[d] * w0 + kv1[d] * w1) where [w0, w1] = softmax([s0[d], s1[d]]).
void launch_compressor_pool2_f32(
    const float* kv0,
    const float* kv1,
    const float* s0,
    const float* s1,
    float* out,
    int head_dim,
    cudaStream_t stream = nullptr);

// Batched on-the-fly YaRN RoPE for B consecutive tokens (`pos = start_pos + b * pos_stride`) in 1 launch!
void launch_apply_rope_tail_yarn_batch_f32(
    float* x,                // [B, n_heads, head_dim]
    const double* inv_freq,  // [rope_dim / 2] FP64
    int start_pos,
    int pos_stride,          // 1 for normal tokens, `compress_ratio` for compressed latents
    int B,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse = false,
    cudaStream_t stream = nullptr);

// Batched per-row symmetric INT8 quantization for B rows in 1 launch (`<<<B, 128>>>`).
void launch_quant_rows_f32_to_i8(
    const float* src,        // [B, cols]
    std::int8_t* dst_i8,     // [B, cols]
    float* dst_scale,        // [B]
    int B,
    int cols,
    cudaStream_t stream = nullptr);

// Batched softmax-pooled 2-token compressor for `n_prod` completed pairs in 1 launch!
void launch_compressor_pool2_batch_f32(
    const float* prev_kv0,   // [head_dim] carried over from previous chunk when first_odd_b == 0
    const float* prev_s0,    // [head_dim] carried over from previous chunk when first_odd_b == 0
    const float* raw_kv,     // [K, head_dim]
    const float* raw_s,      // [K, head_dim]
    float* out_latents,      // [n_prod, head_dim]
    int first_odd_b,         // 0 if start_pos is odd, 1 if start_pos is even
    int n_prod,
    int head_dim,
    cudaStream_t stream = nullptr);

// Update sliding-window ring buffer with the last `min(B, window_size)` rows of `kv_batch` in 1 launch!
void launch_update_window_kv_batch_f32(
    float* window_kv,        // [window_size, head_dim]
    const float* kv_batch,   // [B, head_dim]
    int start_pos,
    int B,
    int window_size,
    int head_dim,
    cudaStream_t stream = nullptr);

// Batched multi-SM causal sliding-window + INT8 sparse attention for head_dim == 512 (`<<<dim3(n_heads, B), 512>>>`):
//   Eliminates `K=512` serial 64-block decode launches -> saturates all 128 SMs of primary GPU at 100% occupancy!
void launch_sparse_attn_batch_i8comp_512_f32(
    const float* q_batch,            // [B, n_heads, 512]
    const float* window_kv_prev,     // [window_size, 512] pre-batch ring buffer (read-only)
    const float* kv_batch,           // [B, 512] current batch RoPE'd window KVs (read-only)
    int start_pos,
    int B,
    int window_size,
    const std::int8_t* comp_kv_i8,   // shared table OR [B, index_topk, 512] if gathered_per_token
    const float* comp_kv_sc,         // shared scales OR [B, index_topk] if gathered_per_token
    const int* comp_idxs_batch,      // [B, index_topk] (nullptr when gathered_per_token or no comp)
    int comp_ratio,                  // 0, 1, or 2
    int index_topk,                  // 512
    bool gathered_per_token,         // true for batched_sidecar_ctx, false for shared table
    const float* attn_sink,          // [n_heads]
    float* out_batch,                // [B, n_heads, 512]
    int n_heads,
    float softmax_scale,
    cudaStream_t stream = nullptr);

}  // namespace whalord::kernels
