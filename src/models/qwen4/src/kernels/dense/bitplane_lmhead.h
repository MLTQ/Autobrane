#pragma once

// Exact 2-Stage Bit-Plane Q8_0 LM Head for Qwunner (sm_80 / sm_89 / sm_120a).
//
// Splits load-time group-32 symmetric Q8_0 weights (q in [-119, +119] = 16*q_hi + q_lo, ~7x more
// accurate than FP8_ROW!) into:
//   - Stage 1 plane: `hi4` [N, K/2] + `d` [N, K/32] + Cauchy-Schwarz bounds `rho_lo/rho_hi` [N, K/256]
//     (~1.76x less DRAM traffic than FP8_ROW, ~3.5x less than BF16!)
//   - Stage 2 plane: `lo4` [N, K/2], read ONLY for rows surviving `s_hi + err >= max_lb - margin`!
//
// - 100% CUDA-Graph safe (fixed grid launches, zero allocations or host syncs).
// - Every row within `margin` (default 16.0f -> p >= 1e-7 @ T=1, 1e-11 @ T=0.65) gets 100% exact
//   FP32 Q8_0 logits; deep-tail pruned rows retain their Stage-1 hi4 estimate so full-vocab
//   Entropy-Varentropy (`dyn_temp_stats_f32`) and `full_logsumexp` remain accurate!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

inline constexpr std::int32_t kBpMaxTokens = 8;
inline constexpr std::int32_t kBpMaxSurv = 16384;

struct BitPlaneLmHeadView {
  const std::uint8_t* hi4 = nullptr;    // [N, K/2] packed u_hi = q_hi + 8
  const std::uint8_t* lo4 = nullptr;    // [N, K/2] packed u_lo = q_lo + 8
  const __half* d = nullptr;            // [N, K/32] group-32 FP16 scale
  const __half* rho_lo = nullptr;       // [N, K/256] Cauchy-Schwarz L2 norm of d * q_lo
  const __half* rho_hi = nullptr;       // [N, K/256] Cauchy-Schwarz L2 norm of d * 16 * q_hi
  std::int32_t n = 0;                   // vocab size (e.g. 248320)
  std::int32_t k = 0;                   // hidden size (multiple of 256, e.g. 2048)
};

// Total GPU bytes needed to store BitPlaneLmHeadView weights (single contiguous allocation).
[[nodiscard]] std::size_t bitplane_lmhead_weight_bytes(std::int32_t n, std::int32_t k) noexcept;

// Builds a non-owning BitPlaneLmHeadView over a single contiguous GPU buffer of size
// `bitplane_lmhead_weight_bytes(n, k)`.
[[nodiscard]] BitPlaneLmHeadView bitplane_lmhead_view(std::int32_t n, std::int32_t k,
                                                      void* base) noexcept;

// Load-time GPU quantization: BF16 [N, K] -> BitPlaneLmHeadView (hi4, lo4, d, rho_lo, rho_hi).
void quantize_bf16_to_bitplane_q8(const __nv_bfloat16* src_bf16, const BitPlaneLmHeadView& dst,
                                  cudaStream_t stream);

// Fixed scratch workspace bytes needed by `bitplane_lmhead_forward` for up to `kBpMaxTokens` (8).
[[nodiscard]] std::size_t bitplane_lmhead_workspace_bytes(std::int32_t n, std::int32_t k) noexcept;

// Runs exact 2-stage bit-plane Q8_0 LM head for 1 <= T <= 8:
//   x: BF16 [T, K] -> logits_out: FP32 [T, N].
// `margin` (default 16.0f): every row whose upper bound is within `margin` of the guaranteed
// max lower bound is evaluated at exact full Q8_0 precision.
void bitplane_lmhead_forward(const __nv_bfloat16* x, std::int32_t T,
                             const BitPlaneLmHeadView& w, float* logits_out, void* workspace,
                             cudaStream_t stream, float margin = 16.0f);

// Exact single-row / subset scorer (e.g. for DFlash2 supplement or full exact dequant reference).
void bitplane_lmhead_forward_exact_all(const __nv_bfloat16* x, std::int32_t T,
                                       const BitPlaneLmHeadView& w, float* logits_out,
                                       cudaStream_t stream);

// Exact Q8_0 scorer for DFlash2's <=512 supplement token IDs (100% CUDA-Graph safe).
void bitplane_lmhead_score_supplement(const __nv_bfloat16* x, std::int32_t rows,
                                      const BitPlaneLmHeadView& w, const std::int32_t* supp_ids,
                                      const std::int32_t* supp_count_dev, float* supp_logits,
                                      cudaStream_t stream);

}  // namespace qwunner::kernels
