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

}  // namespace autobrane::kernels
