#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lechaton::kernels {

// Exact 528-byte native Mistral FP8 Sparse MQA KV cache row:
//   [0..256)    K in FP8 E4M3FN
//   [256..512)  V in FP8 E4M3FN
//   [512..528)  4 x float32 power-of-two scales (K[0..127], K[128..255], V[0..127], V[128..255])
static constexpr int kDsaFp8KvRowBytes = 528;

// Exact 132-byte native Mistral FP8 Indexer K cache row:
//   [0..128)    K_idx in FP8 E4M3FN (after LayerNorm(k, k_norm.w, k_norm.b, 1e-6))
//   [128..132)  1 x float32 power-of-two scale
static constexpr int kDsaFp8IdxRowBytes = 132;

// Quantize and write `T` tokens of K [T, row_stride] and V [T, row_stride] into FP8 KV cache.
// `row_stride == 0` defaults to packed 256 (pass `q_sz + 2*kv_sz = 4608` to read directly from fused QKV!).
void launch_dsa_kv_write_fp8_f32(
    const float* k, const float* v, std::uint8_t* kv_cache_fp8,
    int start_pos, int T, float scale_floor = 0.0f, cudaStream_t stream = nullptr,
    int row_stride = 0);

// Write `T` tokens of K and V into BF16 KV cache `[max_ctx, 512]` starting at `start_pos`.
void launch_dsa_kv_write_bf16_f32(
    const float* k, const float* v, __nv_bfloat16* kv_cache_bf16,
    int start_pos, int T, cudaStream_t stream = nullptr, int row_stride = 0);

// Fused LayerNorm + FP8 quant + write into 132-byte indexer K cache starting at `start_pos`.
void launch_dsa_indexer_k_write_fp8_f32(
    const float* k_raw,
    const __nv_bfloat16* k_norm_w,
    const __nv_bfloat16* k_norm_b,
    std::uint8_t* idx_k_cache_fp8,
    int start_pos, int T, int idx_head_dim, float norm_eps, float amax_floor = 1e-10f,
    cudaStream_t stream = nullptr, int row_stride = 0);

// Single-token Lightning Indexer scoring over `[0, causal_len)`
void launch_dsa_indexer_score_fp8_f32(
    const float* q_idx,                  // [n_idx_heads, idx_head_dim]
    const float* weights_proj,           // [n_idx_heads]
    const std::uint8_t* idx_k_cache_fp8, // [max_ctx, 132]
    float* scores_out,                   // [causal_len]
    int causal_len, int n_idx_heads, int idx_head_dim,
    cudaStream_t stream = nullptr);

// Batched Tensor Core Lightning Indexer scoring (sm_80+ 64x64 BF16 mma.sync + portable fallback)
// for `T` query tokens at `pos_start .. pos_start + T - 1`:
//   - `w_idx` can be strided (`w_row_stride = 0` => packed `n_idx_heads`, or `132` from fused `d_idx_kw_`)
//   - Writes causal scores `[T, score_stride]` FP32!
void launch_dsa_indexer_score_fp8_batch_f32(
    const float* q_idx,                  // [T, n_idx_heads, idx_head_dim]
    const float* weights_proj,           // [T, w_row_stride]
    const std::uint8_t* idx_k_cache_fp8, // [max_ctx, 132]
    float* scores_out,                   // [T, score_stride]
    int pos_start, int T, int score_stride, int n_idx_heads, int idx_head_dim,
    cudaStream_t stream = nullptr, int w_row_stride = 0);

// Deterministic 11+11+10-bit radix Top-K selector (ascending index order, lowest-index tie-breaking,
// vectorized float4 loads, in-SMEM candidate cache <= 1024, min==max short-circuit).
void launch_dsa_select_topk_f32(
    const float* scores, int* topk_indices, int causal_len, int topk,
    cudaStream_t stream = nullptr);

// Batched deterministic 11+11+10-bit radix Top-K across `T` query rows `[T, score_stride] -> [T, topk]`.
void launch_dsa_select_topk_batch_f32(
    const float* scores, int score_stride, int* topk_indices,
    int pos_start, int T, int topk, cudaStream_t stream = nullptr);

// Legacy split helpers (kept for backward compatibility)
void launch_dsa_split_qkv_batch_f32(
    const float* qkv_fused, float* q_out, float* k_out, float* v_out,
    int T, int q_sz, int kv_sz, cudaStream_t stream = nullptr);

void launch_dsa_split_idx_kw_batch_f32(
    const float* kw_fused, float* k_out, float* w_out,
    int T, int idx_hd, int idx_h, cudaStream_t stream = nullptr);

// Single-token 16-head NoPE Sparse MQA attention over `k_count` selected KV positions
void launch_dsa_sparse_mqa_attn_f32(
    const float* q,                      // [n_heads, head_dim]
    const void* kv_cache,                // [max_ctx, 528] uint8 if fp8_kv else [max_ctx, 512] bf16
    const int* topk_indices,             // [k_count] or nullptr for dense [0..k_count-1]
    float* out,                          // [n_heads, head_dim]
    int n_heads, int head_dim, int k_count, bool fp8_kv,
    cudaStream_t stream = nullptr);

// Batched Whole-Row Prefill MQA (sm_80+ 4-warp D-split BF16 Tensor Core + portable fallback):
//   - Reads `q` directly from strided `[T, q_row_stride]` (e.g. `4608` from fused QKV!)
//   - `sparse_idx == nullptr` => causal dense `[0 .. pos_start + t]`; otherwise `[T, topk]`
//   - Writes `out [T, 16 * 256]` FP32!
void launch_dsa_mqa_prefill_batch_f32(
    const float* q,
    const void* kv_cache,
    const int* sparse_idx,               // [T, topk] or nullptr for causal dense
    float* out,                          // [T, n_heads * head_dim]
    int pos_start, int T, int n_heads, int head_dim, int topk, bool fp8_kv,
    cudaStream_t stream = nullptr, int q_row_stride = 0);

}  // namespace lechaton::kernels
