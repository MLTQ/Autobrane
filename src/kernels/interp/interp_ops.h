#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace autobrane::kernels {

// Standard RMSNorm: out = (x / sqrt(mean(x^2) + eps)) * weight
void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                  int T, int H, float eps, cudaStream_t stream);

// Residual add: x[i] += delta[i]
void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* delta, int64_t n, cudaStream_t stream);

// Additive or RMS-matched residual steering on BF16 [T, H]:
//   if rms_matched: h[t] += (strength * RMS(h[t])) * unit_dir
//   else:           h[t] += strength * unit_dir
void steer_resid_bf16(__nv_bfloat16* h, const float* d_unit_dir, float strength,
                      bool rms_matched, int T, int H, cudaStream_t stream);

// Orthogonal directional ablation (removes positive projection along unit-L2 vector u):
//   proj = max(0, dot(h[t], u));  h[t] -= beta * proj * u
void ablate_resid_dir_bf16(__nv_bfloat16* h, const float* d_unit_dir, float beta,
                           int T, int H, cudaStream_t stream);

// Single-token RMS-matched SelfIE residual patch at `tok_slot`:
//   h[tok_slot] = (1 - blend) * h[tok_slot] + blend * (scale * RMS(h[tok_slot])) * d_unit_vec
void patch_resid_rms_matched_bf16(__nv_bfloat16* h, int tok_slot, const float* d_unit_vec,
                                  float scale, float blend, int H, cudaStream_t stream);

// Single-token central finite-difference JVP perturbation:
//   h[tok_slot] += eps_signed * d_dir
void jvp_perturb_bf16(__nv_bfloat16* h, int tok_slot, const float* d_dir,
                      float eps_signed, int H, cudaStream_t stream);

// Applies sparse W_U Lexotomy logit biases on FP32 logits [V]
void apply_lexotomy_f32(float* d_logits, const int32_t* d_tok_ids, const float* d_biases,
                        int count, int V, cudaStream_t stream);

// State-dependent Control-Brane operator on BF16 [T, H]:
//   r_h = RMS(h), h_hat = (h - mu) / r_h, u = c + A @ h_hat, u' = silu(u) if nonlinear,
//   g = sigmoid(dot(gate_w, h_hat) + gate_b) if gate_w != nullptr else 1.0,
//   delta = bias + B_T^T @ u', h += (eff_scale * g * r_h * clamp) * delta.
void control_brane_apply_bf16(__nv_bfloat16* h, int T, int H, int rank, bool nonlinear,
                              const float* d_mu, const float* d_A, const float* d_c,
                              const float* d_B_T, const float* d_bias, const float* d_gate_w,
                              float gate_b, float scale, float max_rms_ratio,
                              cudaStream_t stream);

// CUDA-graph-safe FP32 multi-stream variant on [T, streams, H] (reads *d_global_scale on device):
void control_brane_apply_f32(float* X, int T, int streams, int H, int rank, bool nonlinear,
                             const float* d_mu, const float* d_A, const float* d_c,
                             const float* d_B_T, const float* d_bias, const float* d_gate_w,
                             float gate_b, const float* d_global_scale, float layer_scale,
                             float max_rms_ratio, cudaStream_t stream);

}  // namespace autobrane::kernels
