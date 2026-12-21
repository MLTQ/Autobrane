// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#pragma once

// CUDA kernels for recurrent-depth HyperConnection layer looping
// (Open-Channel v4 `HCWorkspaceEntry`, `HCCrossPassMixer`, and `LoopCD-Hidden`).
//
// Generalized over arbitrary `(hidden, streams)` so it works identically on Qwen4-35B-A3B
// (4 x 2048), Qwen4-27B (1 x 4096), and synthetic test topologies!
// All launches are 100% CUDA-graph capturable (no allocations, no stream syncs).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwunner::kernels {

// WorkspaceEntry front half:
//   ns = rms_norm_1p(s_prev, norm_s_1p)         [T][streams][hidden]
//   na = rms_norm_1p(anchor, norm_a_1p)         [T][streams][hidden]
//   cat_bf16[t] = [bf16(ns[t]) | bf16(na[t])]   [T][2 * streams * hidden]
//   s_hat = mul_ref_rms ? ns * rms(anchor) : rms_match(ns, anchor)
//   mixed_f32 = anchor + gs_tanh * (s_hat - anchor)
void loop_workspace_entry_prep(const float* anchor, const float* s_prev,
                               const float* norm_s_1p, const float* norm_a_1p,
                               const float* gs_tanh, bool mul_ref_rms, std::int32_t tokens,
                               std::int32_t hidden, std::int32_t streams, float rms_eps,
                               __nv_bfloat16* cat_bf16, float* mixed_f32, cudaStream_t stream);

// WorkspaceEntry back half:
//   d = delta_rms_match ? rms_match(delta_bf16, anchor) : float(delta_bf16)
//   x_out = mixed_f32 + gm_eff * d   (x_out may alias mixed_f32)
void loop_workspace_entry_finish(const float* anchor, const float* mixed_f32,
                                 const __nv_bfloat16* delta_bf16, const float* gm_eff,
                                 bool delta_rms_match, std::int32_t tokens, std::int32_t hidden,
                                 std::int32_t streams, float rms_eps, float* x_out,
                                 cudaStream_t stream);

// CrossPassMixer front half:
//   u_bf16 = bf16(rms_norm_1p(m_source, norm_1p))   [T][streams * hidden]
void loop_mixer_norm(const float* m_source, const float* norm_1p, std::int32_t tokens,
                     std::int32_t hidden, std::int32_t streams, float rms_eps,
                     __nv_bfloat16* u_bf16, cudaStream_t stream);

// CrossPassMixer back half (in-place on x_inout):
//   d = delta_rms_match ? rms_match(delta_bf16, x_inout) : float(delta_bf16)
//   x_inout = one_plus_dkappa_eff * x_inout + gamma_eff * d
void loop_mixer_finish(float* x_inout, const __nv_bfloat16* delta_bf16,
                       const float* one_plus_dkappa_eff, const float* gamma_eff,
                       bool delta_rms_match, std::int32_t tokens, std::int32_t hidden,
                       std::int32_t streams, float rms_eps, cudaStream_t stream);

// Optional inference-time LoopCD-Hidden extrapolation (in-place on s_final_inout):
//   raw = s_final + omega * (s_final - s_ref)
//   s_final = rms_match(raw, s_final)   (per-stream [streams][hidden] or global [streams * hidden])
void loop_cd_hidden(float* s_final_inout, const float* s_ref, float omega, bool global_rms,
                    std::int32_t tokens, std::int32_t hidden, std::int32_t streams, float rms_eps,
                    cudaStream_t stream);

}  // namespace qwunner::kernels
