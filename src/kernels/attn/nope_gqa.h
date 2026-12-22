#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace autobrane::kernels {

// Appends K, V [T, n_kv_heads, head_dim] into either BF16 or FP8_E4M3 paged KV cache at [pos0, pos0+T).
void nope_kv_append_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int T, int pos0, int max_ctx, int n_kv_heads, int head_dim,
    cudaStream_t stream);

void nope_kv_append_fp8(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* k_cache_fp8,
    uint8_t* v_cache_fp8,
    float* k_scales,       // [max_ctx, n_kv_heads]
    float* v_scales,       // [max_ctx, n_kv_heads]
    int T, int pos0, int max_ctx, int n_kv_heads, int head_dim,
    cudaStream_t stream);

// Causal Global NoPE GQA Attention (online softmax, FP32 accumulation):
//   q [T, n_q_heads, head_dim] -> o [T, n_q_heads, head_dim]
void nope_gqa_attn_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    int T, int pos0, int max_ctx, int n_q_heads, int n_kv_heads, int head_dim,
    cudaStream_t stream);

void nope_gqa_attn_fp8(
    const __nv_bfloat16* q,
    const uint8_t* k_cache_fp8,
    const uint8_t* v_cache_fp8,
    const float* k_scales,
    const float* v_scales,
    __nv_bfloat16* out,
    int T, int pos0, int max_ctx, int n_q_heads, int n_kv_heads, int head_dim,
    cudaStream_t stream);

}  // namespace autobrane::kernels
