#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lechaton::kernels {

// Initialize wide residual streams `[T, num_streams, H]` by repeating `[T, H]` token embeddings.
void launch_wide_resid_init_f32(
    const float* embed, float* streams, int T, int H, int num_streams,
    cudaStream_t stream = nullptr);

// Fused float4-vectorized 3-stream Wide Residual step (mirrors Strata's `k_wide_step_v4`):
//   - Optional Write: `streams[s] = streams[s] * ret[s] + (update + extra_update) * w[s]`
//   - Optional Read 0 + RMSNorm -> `out0`
//   - Optional Read 1 + RMSNorm -> `out1`
// Cuts wide-residual kernel launches and DRAM reads of `streams` in half across all 40 blocks!
void launch_wide_resid_step_f32(
    float* streams,
    const float* update,                 // nullable (skip write when null)
    const float* extra_update,           // nullable
    const __nv_bfloat16* write_logit,    // nullable when update == nullptr
    const __nv_bfloat16* retention_logit,// nullable when update == nullptr
    float max_forget,
    const __nv_bfloat16* read_logit0,    // nullable (skip read0 when null)
    const __nv_bfloat16* norm_weight0,
    float* out0,
    const __nv_bfloat16* read_logit1,    // nullable (skip read1 when null)
    const __nv_bfloat16* norm_weight1,
    float* out1,
    int T, int H, int num_streams, float eps,
    cudaStream_t stream = nullptr);

// Read from `num_streams` wide residual streams + apply RMSNorm:
//   mix = sum_s sigmoid(read_logit[s]) * streams[t, s, :]
//   out = RMSNorm(mix, norm_weight, eps)
void launch_wide_resid_read_rmsnorm_f32(
    const float* streams,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_weight,
    float* out,
    int T, int H, int num_streams, float eps,
    cudaStream_t stream = nullptr);

// Fused dual read + RMSNorm for Shortcut MoE blocks (reads both mixer input and shortcut input in
// one pass over the wide residual streams!).
void launch_wide_resid_dual_read_rmsnorm_f32(
    const float* streams,
    const __nv_bfloat16* read_logit1,
    const __nv_bfloat16* norm_weight1,
    float* out1,
    const __nv_bfloat16* read_logit2,
    const __nv_bfloat16* norm_weight2,
    float* out2,
    int T, int H, int num_streams, float eps,
    cudaStream_t stream = nullptr);

// Write sublayer update (+ optional extra_update) into wide residual streams in-place:
//   write[s]     = 2.0f * sigmoid(write_logit[s])
//   retention[s] = 1.0f - max_forget * sigmoid(-retention_logit[s])
//   streams[s]   = streams[s] * retention[s] + (update + extra_update) * write[s]
void launch_wide_resid_write_f32(
    float* streams,
    const float* update,
    const float* extra_update,  // nullptr if none
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    int T, int H, int num_streams, float max_forget,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
