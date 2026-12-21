#pragma once

// Dynamic-dimension Gated DeltaNet (GDN) CUDA kernels for the Qwen4 family.
// Features:
//   - Vectorized shift-register prefill conv1d (4 ch/thread) + bf16x2 decode/record conv1d
//   - Chunkwise parallel 64-token WY Tensor-Core GDN prefill (m16n8k16 MMA + FP32 state S)
//   - Fused gating + deferred in-register/SMEM GDN replay fold for zero-round-trip spec verify
//   - 2-warp vectorized decode gdn_out_norm.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

struct GdnGeom {
  std::int32_t qk_heads = 16;
  std::int32_t v_heads = 32;
  std::int32_t head_dim = 128;
  std::int32_t conv_width = 4;

  [[nodiscard]] std::int32_t key_dim() const noexcept { return qk_heads * head_dim; }
  [[nodiscard]] std::int32_t val_dim() const noexcept { return v_heads * head_dim; }
  [[nodiscard]] std::int32_t conv_channels() const noexcept { return 2 * key_dim() + val_dim(); }
  [[nodiscard]] std::int32_t conv_history() const noexcept { return conv_width - 1; }
};

// Device-resident deferred speculative verify fold descriptor (double-banked replay).
struct alignas(8) GdnPendingFold {
  std::int32_t commit = 0;  // 0 = none; 1..8 = number of tokens in `bank` to fold before next step
  std::int32_t bank = 0;    // 0 or 1
};

// Causal depthwise conv1d (width=4) + SiLU over `qkv` [T, conv_channels] (with row stride `qkv_ld`).
// `conv_w` is FP32 [conv_channels, 4] (tap 3 multiplies current token).
// `conv_state` is BF16 [3, conv_channels] (oldest first); updated in place when `commit_state` is true.
// When `qkv_replay_base != nullptr`, writes compact raw inputs BF16 [2][max_replay_T][C] for replay.
// When `pending != nullptr`, folds any deferred commit from `pending->bank` in-register before
// reading new inputs and writes new records to `pending->bank ^ 1` (zero inter-CTA race!).
void gdn_conv_silu(const __nv_bfloat16* qkv, std::int32_t qkv_ld, const float* conv_w,
                   __nv_bfloat16* conv_state, __nv_bfloat16* conv_out, const GdnGeom& g,
                   std::int32_t T, bool commit_state, cudaStream_t stream,
                   __nv_bfloat16* qkv_replay_base = nullptr,
                   std::int32_t max_replay_T = 8,
                   const GdnPendingFold* pending = nullptr);

// GDN gating: ab FP32 [T, 2 * v_heads] (a | b) -> g_out, beta_out FP32 [T, v_heads].
//   g[t, h]    = -exp(A_log[h]) * softplus(a[t, h] + dt_bias[h])
//   beta[t, h] = sigmoid(b[t, h])
void gdn_gating(const float* ab, const float* A_log, const float* dt_bias, float* g_out,
                float* beta_out, std::int32_t v_heads, std::int32_t T, cudaStream_t stream);

// Workspace bytes required for chunkwise parallel WY Tensor-Core GDN prefill (`T >= 64`).
[[nodiscard]] std::size_t gdn_prefill_workspace_bytes(const GdnGeom& geom,
                                                      std::int32_t tokens) noexcept;

// Chunkwise parallel WY Tensor-Core GDN prefill over T tokens (64-token chunks, 1024-token
// L2-resident macro-stripes, exact FP32 forward substitution, BF16 m16n8k16 MMA, exact direct
// per-token FP32 recurrence for the <64-token tail). Falls back gracefully to direct recurrence
// if workspace is too small or head ratio is unsupported.
void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta, float* state,
                 __nv_bfloat16* core_out, const GdnGeom& geom, std::int32_t T, float eps,
                 void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// Direct Gated DeltaNet delta-rule recurrence over T consecutive tokens (supports pre-computed g/beta).
void gdn_recurrent(const __nv_bfloat16* conv_out, const float* g, const float* beta, float* state,
                   __nv_bfloat16* core_out, const GdnGeom& geom, std::int32_t T, float eps,
                   bool commit_state, cudaStream_t stream);

// Fused decode/verify-record GDN recurrence (T <= 8):
//   - Fuses gating (ab, A_log, dt_bias -> g, beta) in-kernel (eliminating separate gdn_gating launch)
//   - 4 rows/warp + 6-shuffle pairwise row-sum + L2 256B streaming state loads
//   - Supports deferred in-register/SMEM pending replay fold (`pending != nullptr`): folds committed
//     tokens from `pending->bank` into `state` before running the current step and writes new
//     verify records into `pending->bank ^ 1` (double-banked [2][max_replay_T]).
void gdn_recurrent_fused(const __nv_bfloat16* conv_out, const float* ab, const float* A_log,
                         const float* dt_bias, float* state, __nv_bfloat16* core_out,
                         const GdnGeom& geom, std::int32_t T, float eps, bool commit_state,
                         __nv_bfloat16* replay_conv_base, float* replay_g_base,
                         float* replay_beta_base, std::int32_t max_replay_T,
                         const GdnPendingFold* pending, cudaStream_t stream);

// Batched speculative-verify commit / deferred flush across ALL `num_layers` GDN layers:
// replays the exact `committed` (1..max_replay_T) accepted tokens from `bank` (0 or 1) into each
// layer's committed `conv` and `recurrent` states.
void gdn_replay_commit_all(float* const* rec_ptrs, __nv_bfloat16* const* conv_ptrs,
                           const __nv_bfloat16* replay_qkv, const __nv_bfloat16* replay_conv_out,
                           const float* replay_g, const float* replay_beta,
                           std::int32_t num_layers, std::int32_t max_replay_T, const GdnGeom& geom,
                           std::int32_t committed, float eps, cudaStream_t stream,
                           std::int32_t bank = 0, std::int32_t num_banks = 1);

// GDN output RMSNorm + sigmoid(z) gate (2-warp vectorized decode, 4-warp prefill):
void gdn_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                  const float* w, __nv_bfloat16* out, const GdnGeom& geom, std::int32_t T,
                  float eps, cudaStream_t stream);

}  // namespace qwunner::kernels
