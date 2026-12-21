#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "whalord/codec.h"

namespace whalord::kernels {

// DeepSeek-V4.1 Router (`Gate`):
//   scores = sqrt(softplus((x @ gate_weight^T) / gate_temp))
//   selection_scores = scores + bias + sticky_bias * resident_mask
//   topk_idx = topk(selection_scores, topk)
//   weights = scores[topk_idx] / (sum + 1e-20) * route_scale
// Note: `sticky_bias == 0.0f` (stock mode) is 100% mathematically bit-exact to DeepSeek-V4.1!
void launch_deepseek_router_f32(
    const float* x,                  // [B, D]
    const float* gate_weight,        // [E, D] float32 (or converted from BF16)
    const float* bias,               // [E]
    const std::uint8_t* resident,    // [E] optional L1/L2 residency flags (nullptr for stock mode)
    int* topk_indices,               // [B, topk]
    float* topk_weights,             // [B, topk]
    int B,
    int D,
    int E,
    int topk,
    float gate_temp = 1.0f,
    float route_scale = 1.5f,
    bool norm_topk_prob = true,
    float sticky_bias = 0.0f,
    cudaStream_t stream = nullptr);

void launch_deepseek_router_bf16w_f32(
    const float* x,                  // [B, D]
    const __nv_bfloat16* gate_weight,// [E, D] BF16 (as stored in compact.safetensors)
    const float* bias,               // [E]
    const std::uint8_t* resident,    // [E] optional L1/L2 residency flags
    int* topk_indices,               // [B, topk]
    float* topk_weights,             // [B, topk]
    int B,
    int D,
    int E,
    int topk,
    float gate_temp = 1.0f,
    float route_scale = 1.5f,
    bool norm_topk_prob = true,
    float sticky_bias = 0.0f,
    cudaStream_t stream = nullptr,
    float l3_miss_gate = 0.0f,
    int max_l3_per_token = -1,
    float k0_miss_guard = 0.62f);

// Clamped SwiGLU matching DeepSeek-V4.1 `Expert.forward`:
//   up   = clamp(up,   -swiglu_limit, +swiglu_limit)
//   gate = min(gate,   +swiglu_limit)
//   out  = silu(gate) * up * weight_scale
void launch_clamped_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int N,
    float swiglu_limit = 10.0f,
    float weight_scale = 1.0f,
    cudaStream_t stream = nullptr);

// Accumulate y_dst[i] += y_src[i] (used to combine routed experts + shared expert).
void launch_vec_add_f32(
    float* y_dst,
    const float* y_src,
    int N,
    cudaStream_t stream = nullptr);

// Hybrid Expert FFN forward for a SINGLE activated expert on a single token (decode path):
//   - If `rate == WeightRate::MXFP4`: runs native sm_89 PRMT MXFP4 GEMV directly on unrotated `x`!
//   - If `is_rtr_rate(rate)`: runs `x_rot_dim` -> RTR w1/w3 -> clamped SwiGLU -> Paley-RHT(inter) -> RTR w2!
// Notice how `x_rot_dim` is rotated ONCE per layer and shared across all Cold-RTR experts AND the shared expert,
// while Hot-MXFP4 experts skip the input rotation completely!
struct HybridExpertWorkspace {
  float* gate_buf = nullptr;      // [inter_dim]
  float* up_buf = nullptr;        // [inter_dim]
  float* act_buf = nullptr;       // [inter_dim]
  float* act_rot_buf = nullptr;   // [inter_dim]
  float* out_buf = nullptr;       // [dim]
};

struct RtrCodebookTable {
  const float* cb_rtr2 = nullptr;
  const float* cb_rtr2p5 = nullptr;
  const float* cb_rtr3 = nullptr;
  const float* cb_rtr3p5 = nullptr;
  const float* cb_rtr4 = nullptr;
  const float* paley_inter = nullptr;       // [72, 72] for K=2304
  const float* sign_scale_inter = nullptr;  // [2304]
};

void launch_hybrid_expert_ffn_decode(
    WeightRate rate,
    const void* expert_blob_dev,
    const float* x_raw,             // [dim] unrotated (for MXFP4)
    const float* x_rot_dim,         // [dim] pre-rotated with Paley-RHT(dim) (for RTR)
    const RtrCodebookTable& cbs,
    const HybridExpertWorkspace& ws,
    float* y_accum,                 // [dim] accumulated output (+= expert(x) * route_weight)
    int dim,
    int inter_dim,
    float route_weight,
    float swiglu_limit = 10.0f,
    cudaStream_t stream = nullptr);

// Batched multi-token expert FFN: reads Cold-RTR weights ONCE for up to 6 tokens sharing the same expert!
void launch_hybrid_expert_ffn_batch(
    WeightRate rate,
    const void* expert_blob_dev,
    const float* x_raw_base,        // [K, dim]
    const float* x_rot_base,        // [K, dim]
    const RtrCodebookTable& cbs,
    const HybridExpertWorkspace& ws,// ws.act_buf & ws.act_rot_buf sized for [>=6, inter_dim]
    float* y_accum_base,            // [K, dim]
    int dim,
    int inter_dim,
    const int* tok_indices,
    const float* route_weights,
    int count,
    float swiglu_limit = 10.0f,
    cudaStream_t stream = nullptr);

// Reusable FP16 Tensor Core scratch (~54 MiB total on main GPU) for high-throughput cuBLAS prefill.
// Accelerates BOTH Cold-RTR / Hot-MXFP4 MoE experts (count >= 6) AND dense RTR4 projections (K >= 8)
// from ~18-20 tok/s scalar decode loops to 120-180+ tok/s FP16 Tensor Core GEMMs (FP32 accum)!
struct TensorCoreWorkspace {
  void* cublas_handle = nullptr;   // cublasHandle_t (opaque to non-cuBLAS callers)
  __half* w_fp16 = nullptr;        // [w_fp16_elems] (~45 MiB = 2 * 2304 * 5120 halfs)
  std::size_t w_fp16_elems = 0;
  __half* x_fp16 = nullptr;        // [kMaxBatch, max(dim, 8192)] (~8.0 MiB)
  std::size_t x_fp16_elems = 0;
  float* gu_f32 = nullptr;         // [kMaxBatch, 2 * inter_dim] (~9.0 MiB)
  float* act_f32 = nullptr;        // [kMaxBatch, inter_dim] (~4.5 MiB)
  float* act_rot_f32 = nullptr;    // [kMaxBatch, inter_dim] (~4.5 MiB)
  float* out_f32 = nullptr;        // [kMaxBatch, dim] (~10.0 MiB)
};

// Tensor Core MoE expert FFN (supports BOTH MXFP4 & Cold-RTR for 1..128 tokens in 2 cuBLAS GEMMs!).
void launch_hybrid_expert_ffn_tc(
    WeightRate rate,
    const void* expert_blob_dev,
    const float* x_raw_base,
    const float* x_rot_base,
    const RtrCodebookTable& cbs,
    const TensorCoreWorkspace& tc,
    float* y_accum_base,
    int dim,
    int inter_dim,
    const int* tok_indices,
    const float* route_weights,
    int count,
    float swiglu_limit = 10.0f,
    cudaStream_t stream = nullptr);

// Tensor Core RTR4 Shared Expert FFN for contiguous B tokens (writes y_out [B, dim], overwrites).
void launch_shared_expert_ffn_tc(
    const std::uint32_t* w1_codes,
    const __half* w1_scales,
    const std::uint32_t* w3_codes,
    const __half* w3_scales,
    const std::uint32_t* w2_codes,
    const __half* w2_scales,
    const RtrCodebookTable& cbs,
    const TensorCoreWorkspace& tc,
    const float* x_rot,             // [B, dim]
    float* y_out,                   // [B, dim]
    int B,
    int dim,
    int inter_dim,
    float swiglu_limit = 10.0f,
    cudaStream_t stream = nullptr);

// Tensor Core tiled RTR GEMM: y [B, M] = x_rot [B, K] @ W[M, K]^T (automatically tiles M into tc.w_fp16!).
void launch_rtr_gemm_tc(
    WeightRate rate,
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const TensorCoreWorkspace& tc,
    const float* x_rot,             // [B, K]
    float* y,                       // [B, M]
    int B,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Tensor Core grouped RTR4 GEMM for wo_a (G groups of [M, K], L2-resident per group!).
void launch_rtr4_grouped_gemm_tc(
    const std::uint32_t* codes,
    const __half* scales,
    const float* codebook,
    const TensorCoreWorkspace& tc,
    const float* x_base,            // [B, G * K]
    float* y_base,                  // [B, G * M]
    int B,
    int G,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Tensor Core tiled Block-32 FP8-E4M3 + UE8M0 GEMM: y[B, M] = x[B, K] @ dequant(W_fp8[M, K])^T.
// Eliminates 512x serial GEMV loops in Engram wkv ([25600, 6144]) and Indexer wq_b ([4096, 1280])!
void launch_fp8_block32_gemm_tc(
    const std::uint8_t* weight_fp8,
    const std::uint8_t* scales_ue8m0,
    const TensorCoreWorkspace& tc,
    const float* x,                 // [B, K]
    float* y,                       // [B, M]
    int B,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Tensor Core tiled BF16 GEMM: y[B, M] = alpha * (x[B, K] @ W_bf16[M, K]^T).
// Accelerates Compressor wkv/wgate, Indexer wk, and Indexer weights_proj (with fused alpha scaling)!
void launch_bf16_gemm_tc(
    const __nv_bfloat16* weight_bf16,
    const TensorCoreWorkspace& tc,
    const float* x,                 // [B, K]
    float* y,                       // [B, M]
    int B,
    int M,
    int K,
    float alpha = 1.0f,
    cudaStream_t stream = nullptr);

// Tensor Core tiled INT8 Indexer scoring for B consecutive tokens (reuses tc.w_fp16 & tc.x_fp16 -> 0 extra VRAM!).
// Converts INT8 keys losslessly to FP16, runs cuBLAS FP16 Tensor Core GEMM with FP32 accumulation,
// then runs a coalesced ReLU + head-weight + per-key-scale reduction (30-80x faster than scalar FP32)!
void launch_indexer_score_batch_i8k_bitcand_tc(
    const float* q_idx_batch,          // [B, index_n_heads, index_head_dim]
    const std::int8_t* index_k_i8,     // [max_comp_len, index_head_dim]
    const float* index_k_sc,           // [max_comp_len]
    const float* weights_batch,        // [B, index_n_heads]
    const std::uint8_t* cand_bits,     // [B, cand_stride_bytes] bit-packed (nullptr if unused)
    std::size_t cand_stride_bytes,
    float* scores_batch,               // [B, score_stride]
    std::size_t score_stride,
    const TensorCoreWorkspace& tc,
    int B,
    int start_pos0,
    int compress_ratio,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream = nullptr);

}  // namespace whalord::kernels
