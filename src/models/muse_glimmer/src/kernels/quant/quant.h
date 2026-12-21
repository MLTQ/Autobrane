#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mask::kernels {

enum class WeightFormat : std::uint8_t {
  BF16 = 0,
  FRAC_Q4_256 = 1,     // U8 [N, K/2], F16 scale [N, K/256], F16 offset [N, K/256]: (u4 + offset) * scale
  NVFP4_16 = 2,        // U8 [N, K/2], U8 (FP8 E4M3FN) scale [N, K/16], F32 scale_2 (scalar): e2m1 * scale * scale_2
  INT4_AFFINE_32 = 3,  // U8 [N, K/2], F16 scale [N, K/32], F16 min [N, K/32]: u4 * scale + min
  INT8_SYM_32 = 4,     // I8 [N, K],   F16 scale [N, K/32]: i8 * scale
  MXFP8_32 = 5,        // U8 [N, K],   U8 (UE8M0) scale_inv [N, K/32]: fp8 * ue8m0
};

struct QuantMatrixView {
  WeightFormat format = WeightFormat::BF16;
  int N = 0;  // out_features (rows)
  int K = 0;  // in_features (cols)

  const void* weight = nullptr;      // BF16 / U8 packed / I8 / FP8
  const void* scale = nullptr;       // F16 / FP8 / UE8M0
  const void* offset = nullptr;      // F16 (weight_offset or weight_min)
  float global_scale = 1.0f;         // weight_scale_2 for NVFP4
  const __nv_bfloat16* bias = nullptr;
};

// Scratch workspace for tiled dequant-to-BF16 cuBLAS GEMM during prefill / large-M batches.
struct QuantWorkspace {
  __nv_bfloat16* dequant_buf = nullptr;
  std::size_t dequant_elems = 0;  // capacity in BF16 elements (e.g., 16M = 32 MiB)
};

// Unified linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias).
// - Uses custom warp-vectorized W4A16/W8A16 GEMV kernels for M <= 16 (decode + DFlash2 verify).
// - Uses tiled dequant + cuBLAS BF16 Tensor Core GEMM for M > 16 (prefill + vision).
// - If int8_act_sim is true, dynamically quantizes each input token row to symmetric INT8
//   (matching Meta's QAT INT4w/INT8a recipe).
void linear_forward(cublasHandle_t cublas, const QuantMatrixView& W,
                    const __nv_bfloat16* X, __nv_bfloat16* Y, int M,
                    const QuantWorkspace* ws, cudaStream_t stream,
                    bool int8_act_sim = false, bool accumulate = false);

// Variant writing FP32 output (used for LM head logits & DFlash2 candidate top-k).
void linear_forward_f32(cublasHandle_t cublas, const QuantMatrixView& W,
                        const __nv_bfloat16* X, float* Y, int M,
                        const QuantWorkspace* ws, cudaStream_t stream,
                        bool int8_act_sim = false);

// Dequantize a row slice [row0 .. row0 + n_rows) of W into BF16 [n_rows, K].
void dequant_rows_to_bf16(const QuantMatrixView& W, int row0, int n_rows,
                          __nv_bfloat16* out_bf16, cudaStream_t stream);

// Embedding gather from GPU QuantMatrixView (FRAC_Q4_256 / NVFP4_16 / BF16) with optional
// weightless RMSNorm (true for Muse Glimmer target, false for DFlash2).
void embed_gather_gpu(const QuantMatrixView& emb, const std::int32_t* token_ids_dev,
                      __nv_bfloat16* out_bf16, int T, bool apply_weightless_rmsnorm,
                      float rms_eps, cudaStream_t stream);

// Host-side single-row dequantization from CPU-pinned/mmap quantized embed_tokens
// (zero VRAM for 202K embedding table when embed_on_cpu is enabled).
void embed_gather_host_row(const QuantMatrixView& host_emb, std::int32_t token_id,
                           __nv_bfloat16* out_row_host, bool apply_weightless_rmsnorm,
                           float rms_eps);

// Dynamic per-token symmetric INT8 quantization simulation in-place (optional QAT exactness).
void quant_dequant_int8_per_token(__nv_bfloat16* x, int M, int K, cudaStream_t stream);

// Norms:
//   - weightless: x / sqrt(mean(x^2) + eps)
//   - centered (Muse Glimmer decoder layers): x / sqrt(mean(x^2) + eps) * (1 + w)
//   - standard (Muse Glimmer final norm & DFlash2): x / sqrt(mean(x^2) + eps) * w
void rmsnorm_weightless(const __nv_bfloat16* x, __nv_bfloat16* y, int T, int H, float eps,
                        cudaStream_t stream);
void rmsnorm_centered(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                      int T, int H, float eps, cudaStream_t stream);
void rmsnorm_standard(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                      int T, int H, float eps, cudaStream_t stream);

// Fused post-norm + residual add: resid += rmsnorm_centered(delta, w, post_eps).
void post_norm_residual_add(__nv_bfloat16* resid, const __nv_bfloat16* delta,
                            const __nv_bfloat16* w, int T, int H, float post_eps,
                            cudaStream_t stream);

// Plain residual add: dst += src
void residual_add(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n, cudaStream_t stream);

// SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                std::size_t n, cudaStream_t stream);

// Attention output sigmoid gate: attn_out[i] *= sigmoid(gate[i])
void sigmoid_gate_mul_inplace(__nv_bfloat16* attn_out, const __nv_bfloat16* gate,
                              std::size_t n, cudaStream_t stream);

// Final logit scaling + tanh softcap: y = softcap * tanh(y * output_mult / softcap)
void logit_scale_softcap_inplace(float* logits, std::size_t n, float output_mult,
                                 float softcap, cudaStream_t stream);

// Live Affect Lab steering injection: h[t, :] += scale * vec[:] (optionally scaled by rms(h))
void steering_add_inplace(__nv_bfloat16* h, const float* unit_vec, int T, int H,
                          float strength, bool rms_distributed, cudaStream_t stream);

// Xenobrane directional ablation (negative sculpt pins):
// For each active bit k in layer_mask with unit-L2 vector u_k and factor beta_k > 0:
//   dot = <h[t], u_k>;  if (dot > 0) h[t] -= beta_k * dot * u_k
// Leaves unrelated thoughts (dot <= 0) 100% untouched.
void ablate_resid_dirs_f32(float* h, const float* ablate_vecs, const float* ablate_betas,
                           std::uint32_t layer_mask, int n_ablate, int T, int H,
                           cudaStream_t stream);
void ablate_resid_dirs_bf16(__nv_bfloat16* h, const float* ablate_vecs, const float* ablate_betas,
                            std::uint32_t layer_mask, int n_ablate, int T, int H,
                            cudaStream_t stream);

// Patchscopes / SelfIE single-token RMS-matched residual injection:
//   h[tok_slot] = (1 - blend) * h[tok_slot] + blend * (unit_vec * rms(h[tok_slot]) * scale)
void patch_resid_rms_matched_f32(float* h, const float* unit_vec, int tok_slot, int H,
                                 float scale, float blend, cudaStream_t stream);
void patch_resid_rms_matched_bf16(__nv_bfloat16* h, const float* unit_vec, int tok_slot, int H,
                                  float scale, float blend, cudaStream_t stream);

// Exact additive single-token residual perturbation for central finite-difference Jacobian JVP:
//   h[tok_slot] += scale * delta_vec
void patch_resid_additive_f32(float* h, const float* delta_vec, int tok_slot, int H,
                              float scale, cudaStream_t stream);
void patch_resid_additive_bf16(__nv_bfloat16* h, const float* delta_vec, int tok_slot, int H,
                               float scale, cudaStream_t stream);

}  // namespace mask::kernels
