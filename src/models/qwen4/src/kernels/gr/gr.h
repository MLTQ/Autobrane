#pragma once

// Dynamic-dimension Gated Residual Hyper-Connections (hc_count = 4, any hidden_size & hc_lowrank)
// plus standard single-stream residual fallback (hc_count = 1).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwunner::kernels {

// Per-stream RMSNorm + optional block_inject gate:
//   X:       FP32 [T, streams, H]
//   hc_norm: FP32 [streams, H] (effective multiplier, 1+w already applied)
//   inject:  optional BF16 [streams, streams*H] (nullptr for final mixer or streams==1)
//   Xn_out:  BF16 [T, streams, H]
//   inj_out: optional FP32 [T, streams] = 2 * sigmoid(0.25 * inject @ Xn)
void gr_norm(const float* X, const float* hc_norm, const __nv_bfloat16* inject, std::int32_t T,
             std::int32_t hidden, std::int32_t streams, float rms_eps, __nv_bfloat16* Xn_out,
             float* inj_out, cudaStream_t stream);

// r[t, i] = bf16(silu(0.25 * down_out[t, i])) in place or into dst (FP32 -> BF16).
void gr_silu_quarter(const float* down_f32, std::int32_t T, std::int32_t lowrank,
                     __nv_bfloat16* r_out, cudaStream_t stream);

// Combines the `streams` normalized streams using per-channel up-projection logits:
//   up_logits: FP32 [T, streams, H] (exact HuggingFace input_mix_weight_up layout!)
//   Xn:        BF16 [T, streams, H]
//   mix_out:   BF16 [T, H] = bf16((1/streams) * sum_s sigmoid(up_logits[t, s, d]) * Xn[t, s, d])
void gr_mix(const float* up_logits, const __nv_bfloat16* Xn, std::int32_t T, std::int32_t hidden,
            std::int32_t streams, __nv_bfloat16* mix_out, cudaStream_t stream);

// Residual write-back:
//   streams > 1: X[t, s, d] += inj[t, s] * y[t, d]
//   streams == 1: X[t, 0, d] += y[t, d]
void gr_write(float* X, const float* inj, const void* y, bool y_f32, std::int32_t T,
              std::int32_t hidden, std::int32_t streams, cudaStream_t stream);

// Fused residual write-back + next sublayer per-stream RMSNorm + optional block_inject gate.
// Safely allows `prev_inj == inj_out` (all reads of `prev_inj` finish before `inj_out` is written).
void gr_write_and_norm(float* X, const float* prev_inj, const void* prev_y, bool prev_y_f32,
                       const float* hc_norm, const __nv_bfloat16* inject, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, float rms_eps,
                       __nv_bfloat16* Xn_out, float* inj_out, cudaStream_t stream);

// Fused residual write-back + CUDA-graph-hot-swappable live steering hook.
// When `scale_dev == nullptr || *scale_dev == 0.0f`, performs a single-pass vectorized write-back
// with zero steering overhead.
void gr_write_steer(float* X, const float* inj, const void* y, bool y_f32,
                    const float* steer_vec, const float* scale_dev, std::int32_t T,
                    std::int32_t hidden, std::int32_t streams, cudaStream_t stream);

// Captures the last token's stream-averaged residual [H] as BF16 into `tap_out` (for ITAP
// telemetry / Logit Lens) and optionally writes per-stream RMS [streams] into `stream_rms_out`.
void gr_capture_tap(const float* X, std::int32_t T, std::int32_t hidden, std::int32_t streams,
                    __nv_bfloat16* tap_out, float* stream_rms_out, cudaStream_t stream);

// Captures stream-averaged residuals [T, H] as BF16 for ALL `T` tokens into `mix_out`
// (used by on-demand R/S-lens trajectory extraction; never called on the hot decode path).
void gr_capture_all_tokens_mix(const float* X, std::int32_t T, std::int32_t hidden,
                               std::int32_t streams, __nv_bfloat16* mix_out, cudaStream_t stream);

// CUDA-graph-capturable live steering hook: reads `*scale_dev` on GPU;
//   0.0f => no-op
//  >0.0f => norm-preserving spherical: X' = X + r0 * steer_vec, then renorm to r0
//  <0.0f => Off Policy RMS-matched additive: X += r0 * steer_vec (exact (alpha/|L|)*rms*sqrt(H)*v)
void gr_apply_steering(float* X, const float* steer_vec, const float* scale_dev, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, cudaStream_t stream);

// Single-token per-stream RMS-matched residual patch for Localized Patchscopes / SelfIE peak decoding.
// Matches each of the `streams` residual streams' live RMS norm so patching causes zero norm shock.
void gr_patch_rms_matched(float* X, const float* unit_vec, std::int32_t tok_slot, std::int32_t T,
                          std::int32_t hidden, std::int32_t streams, float scale, float blend,
                          cudaStream_t stream);

// Single-token exact additive perturbation across all GR streams: X[tok_slot, s, d] += scale * delta_vec[d].
// Used by live GPU central finite-difference Jacobian JVP evaluation.
void gr_patch_additive(float* X, const float* delta_vec, std::int32_t tok_slot, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, float scale,
                       cudaStream_t stream);

// Single-token positive directional ablation across all GR streams:
//   dot = <X[tok_slot, s], unit_vec>; if (dot > 0) X[tok_slot, s] -= scale * dot * unit_vec
// Used by position-scoped Thought Chain causal stream knockouts.
void gr_patch_ablate_slot(float* X, const float* unit_vec, std::int32_t tok_slot, std::int32_t T,
                          std::int32_t hidden, std::int32_t streams, float scale,
                          cudaStream_t stream);

// CUDA-graph-capturable per-token, per-stream orthogonal directional ablation hook:
//   *layer_mask_dev == 0 => instant no-op (0% overhead when inactive)
//   Otherwise, for each bit k set in *layer_mask_dev and stream s enabled in ablate_smasks[k]:
//     dot = <X[t, s], u_k>; if (dot > 0) X[t, s] -= ablate_betas[k] * dot * u_k
//   ablate_vecs: FP32 [max_dirs, hidden], unit-L2 normalized (||u_k||_2 == 1).
void gr_ablate_dirs(float* X, const float* ablate_vecs, const float* ablate_betas,
                    const std::uint32_t* ablate_smasks, const std::uint32_t* layer_mask_dev,
                    std::int32_t T, std::int32_t hidden, std::int32_t streams,
                    std::int32_t max_dirs, cudaStream_t stream);

// Parameter count for one learnable/ES loop-bridge transition (S streams, H hidden, R rank):
//   alpha_stream[S] + stream_mix[S*S] + w_down[R, 2*H] + w_up[R, S*H]
[[nodiscard]] constexpr std::int64_t gr_loop_gate_param_count(std::int32_t streams,
                                                              std::int32_t hidden,
                                                              std::int32_t rank) noexcept {
  return static_cast<std::int64_t>(streams) + static_cast<std::int64_t>(streams) * streams +
         static_cast<std::int64_t>(rank) * (2 * hidden + streams * hidden);
}

// CUDA-graph-capturable recurrent middle-block loop bridge:
//   X_entry: FP32 [T, streams, hidden] (saved before loop pass 0)
//   X_exit:  FP32 [T, streams, hidden] (current residual after loop_end; updated in-place to X_next!)
//   beta_dev:       FP32 [1] scalar fallback beta when `gate_active_dev == 0`
//   gate_active_dev: int32 [1] (0 => damped RMS-matched blend with *beta_dev; 1 => full ES bridge gate)
//   gate_params:    optional FP32 [gr_loop_gate_param_count(streams, hidden, rank)]
//   gate_z_ws:      optional FP32 [T, rank] scratch
void gr_loop_bridge(const float* X_entry, float* X_exit_inout, const float* beta_dev,
                    const std::int32_t* gate_active_dev, const float* gate_params, float* gate_z_ws,
                    std::int32_t T, std::int32_t hidden, std::int32_t streams, std::int32_t rank,
                    cudaStream_t stream);

// CUDA-graph-capturable state-dependent Control-Brane dynamical operator on FP32 [T, streams, hidden].
void gr_apply_control_brane(float* X, std::int32_t T, std::int32_t hidden, std::int32_t streams,
                            std::int32_t rank, bool nonlinear, const float* d_mu, const float* d_A,
                            const float* d_c, const float* d_B_T, const float* d_bias,
                            const float* d_gate_w, float gate_b, const float* d_global_scale,
                            float layer_scale, float max_rms_ratio, cudaStream_t stream);

}  // namespace qwunner::kernels
