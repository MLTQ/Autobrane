#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lechaton::kernels {

// Descriptor for zero-history speculative GDP verify (read-only) & single-launch 32-layer commit!
// Saves ~110-230 MiB VRAM by storing only tiny `[TB, 18528]` BF16 projection inputs instead of
// full `[TB, 24, 64, 128]` FP32 SSM + `[TB, 3, 16896]` conv snapshots!
struct GdpCommitDesc {
  __nv_bfloat16* ver_fused = nullptr;  // [kMaxBatch, 18528] BF16: [Q(3072)|K(9216)|V(4608)|G(1536)|D(24)|B(72)]
  float* conv_state = nullptr;         // [3, 16896] FP32
  const __nv_bfloat16* conv_w = nullptr;   // [16896, 4] BF16
  const __nv_bfloat16* A_log = nullptr;    // [24] BF16
  const __nv_bfloat16* dt_bias = nullptr;  // [24] BF16
  float* ssm = nullptr;                // [24, 64, 128] FP32
};

// Causal depthwise Conv1D (k=4, no bias) + SiLU over mixed_qkv `[T, row_stride]` (row_stride=0 => conv_dim),
// updating rolling `conv_state [k-1, conv_dim]` (FP32) in place.
void launch_gdp_conv1d_silu_f32(
    float* mixed_qkv,                // [T, row_stride] in/out
    float* conv_state,               // [k-1, conv_dim] in/out
    const __nv_bfloat16* conv_w,     // [conv_dim, k]
    int T, int conv_dim, int k,
    cudaStream_t stream = nullptr,
    float* conv_state_snaps = nullptr,
    int row_stride = 0);

// Legacy helper (kept for compatibility; strided kernels eliminate the need to call this!)
void launch_gdp_split_proj_batch_f32(
    const float* qkv_gate_fused,
    const float* decay_beta_fused,
    float* qkv_out,
    float* gate_out,
    float* decay_out,
    float* beta_out,
    int T, int conv_dim, int out_dim, int n_v_heads, int num_householder,
    cudaStream_t stream = nullptr);

// Gated DeltaProduct (GDP) recurrence for `T` tokens and `num_householder` updates per token.
// Supports strided fused buffers (`qkv_row_stride`, `db_row_stride` = 0 => packed).
void launch_gdp_recurrence_f32(
    const float* mixed_qkv,          // [T, qkv_row_stride] containing [q | k | v | ...]
    const float* decay_logits,       // [T, db_row_stride] (or [T, n_heads])
    const float* beta_logits,        // [T, db_row_stride] offset by n_heads (or [T, n_heads*P])
    const __nv_bfloat16* A_log,      // [n_heads]
    const __nv_bfloat16* dt_bias,    // [n_heads]
    float* ssm_state,                // [n_heads, v_dim, k_dim]
    float* out,                      // [T, n_heads * v_dim]
    int T, int n_heads, int k_dim, int v_dim, int num_householder,
    bool has_decay_lower_bound, float decay_lower_bound,
    cudaStream_t stream = nullptr,
    float* ssm_state_snaps = nullptr,
    int qkv_row_stride = 0,
    int db_row_stride = 0);

// Mamba2-style output gate (`norm_before_gate = false`, `group_size = v_dim`, `activation = silu`).
// Supports strided fused `gate` buffer (`gate_row_stride` = 0 => packed out_dim).
void launch_gdp_mamba2_o_norm_f32(
    const float* o,
    const float* gate,
    const __nv_bfloat16* o_norm_weight,
    float* out,
    int T, int n_heads, int v_dim, float eps,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0);

// Fast fused GDP prefill for Nano geometry (n_heads=24, k_dim=128, v_dim=64, P=3, k=4):
//   - In-place tiled conv1d+SiLU directly on strided `qkv_gate [T, 18432]`
//   - Gram-coupled B=8 token (24 Householder step) chunk scan `k_gdp_scan_prompt`
//   - Strided Mamba2 gated RMSNorm reading gate directly from `qkv_gate + 16896`
void launch_gdp_prefill_fused_f32(
    float* qkv_gate,                 // [T, 18432] FP32 in/out (first 16896 conv1d+SiLU in-place)
    const float* decay_beta,         // [T, 96] FP32 ([decay(24) | beta(72)])
    float* conv_state,               // [3, 16896] FP32 in/out
    const __nv_bfloat16* conv_w,     // [16896, 4] BF16
    const __nv_bfloat16* A_log,      // [24] BF16
    const __nv_bfloat16* dt_bias,    // [24] BF16
    float* ssm_state,                // [24, 64, 128] FP32 in/out
    const __nv_bfloat16* o_norm_w,   // [1536] BF16
    float* out_o,                    // [T, 1536] FP32 scratch
    float* out_onorm,                // [T, 1536] FP32 output
    int T, bool has_lower_bound, float decay_lower_bound, float eps,
    cudaStream_t stream = nullptr);

// Zero-history speculative verify (read-only GDP!) for Nano geometry (24x64x128, P=3, k=4):
// Packs `[T, 18432]` + `[T, 96]` into `desc.ver_fused [T, 18528]` BF16, computes read-only GDP
// outputs + Mamba2 o-norm WITHOUT mutating `conv_state` or `ssm`!
void launch_gdp_verify_ro_f32(
    const float* qkv_gate,           // [T, 18432] FP32
    const float* decay_beta,         // [T, 96] FP32
    const GdpCommitDesc& desc,
    const __nv_bfloat16* o_norm_w,   // [1536] BF16
    float* out_o,                    // [T, 1536] FP32 scratch
    float* out_onorm,                // [T, 1536] FP32 output
    int T, bool has_lower_bound, float decay_lower_bound, float eps,
    cudaStream_t stream = nullptr);

// Single-launch multi-layer commit: advances `conv_state` and `ssm` across ALL `n_layers` GDP
// layers by `n_commit` accepted tokens in ONE CUDA kernel launch!
void launch_gdp_commit_all_f32(
    const GdpCommitDesc* d_descs,
    int n_layers, int n_commit,
    bool has_lower_bound, float decay_lower_bound,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
