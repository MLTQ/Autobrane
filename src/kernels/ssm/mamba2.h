#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace autobrane::kernels {

struct Mamba2Params {
  int num_heads = 64;          // mamba_num_heads
  int head_dim = 64;           // mamba_head_dim (intermediate = 4096)
  int state_size = 128;        // ssm_state_size (N)
  int n_groups = 8;            // n_groups (8 heads/group)
  int conv_kernel = 4;         // causal depthwise conv kernel width
  float time_step_floor = 1e-4f;
  float norm_eps = 1e-5f;
};

// Causal depthwise Conv1D (k=4, bias optional) + SiLU over `xBC` [T, conv_dim] extracted from
// `in_proj_out` [T, proj_dim = inter + conv_dim + num_heads].
// Updates persistent `conv_state` [conv_dim, conv_kernel] in-place!
void mamba2_conv1d_silu_bf16(
    const __nv_bfloat16* in_proj_out,  // [T, inter + conv_dim + num_heads]
    const __nv_bfloat16* conv_weight,  // [conv_dim, conv_kernel]
    const __nv_bfloat16* conv_bias,    // [conv_dim] or nullptr
    float* conv_state,                 // [conv_dim, conv_kernel] FP32 ring/shift state
    __nv_bfloat16* xbc_out,            // [T, conv_dim] BF16 output
    int T, int inter_dim, int conv_dim, int num_heads, int conv_kernel,
    cudaStream_t stream);

// Selective State Space recurrence (exact Nemotron-H Mamba-2 SSD equations) + grouped MambaRMSNormGated.
// Processes T tokens sequentially per (head, head_dim) lane in parallel across all 64*64 = 4096 lanes,
// updating FP32 `ssm_state` [num_heads, head_dim, state_size] in-place and producing BF16 `y_out` [T, inter_dim].
void mamba2_ssd_and_gated_norm_bf16(
    const __nv_bfloat16* in_proj_out,  // [T, inter + conv_dim + num_heads] (reads z and dt)
    const __nv_bfloat16* xbc_act,      // [T, conv_dim] (post-conv1d+SiLU x, B, C)
    const float* A_log,                // [num_heads] FP32
    const float* D_skip,               // [num_heads] FP32
    const float* dt_bias,              // [num_heads] FP32
    const __nv_bfloat16* norm_weight,  // [inter_dim] BF16 (grouped MambaRMSNormGated)
    float* ssm_state,                  // [num_heads, head_dim, state_size] FP32
    __nv_bfloat16* y_out,              // [T, inter_dim] BF16
    int T, const Mamba2Params& p, cudaStream_t stream);

}  // namespace autobrane::kernels
