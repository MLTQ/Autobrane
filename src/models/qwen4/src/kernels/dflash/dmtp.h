// Adapted from satellitedown/qwengine v2.1 (Apache-2.0) for Qwunner (sm_89 / sm_120a / sm_75+).
#pragma once

// CUDA kernels for the native DMTP drafter (Piggy12/Qwen4-35B-A3B-dmtp, arXiv 2611.37561):
// native MTP proposes T1, then a 5-layer hyper-connection DFlash2 block (D = 256, partial RoPE 64,
// output gate, non-causal; layers 0..3 sliding window 2048, layer 4 full context in BF16 or E4M3 FP8)
// drafts slots 2..7 in parallel. All launchers are 100% CUDA-graph capturable.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

inline constexpr std::int32_t kDmtpHidden      = 2048;
inline constexpr std::int32_t kDmtpLayers      = 5;
inline constexpr std::int32_t kDmtpTaps        = 5;
inline constexpr std::int32_t kDmtpQHeads      = 16;
inline constexpr std::int32_t kDmtpKvHeads     = 2;
inline constexpr std::int32_t kDmtpHeadDim     = 256;
inline constexpr std::int32_t kDmtpRotaryDim   = 64;
inline constexpr std::int32_t kDmtpQDim        = kDmtpQHeads * kDmtpHeadDim;      // 4096
inline constexpr std::int32_t kDmtpKvDim       = kDmtpKvHeads * kDmtpHeadDim;     // 512
inline constexpr std::int32_t kDmtpQkvgRows    = 2 * kDmtpQDim + 2 * kDmtpKvDim;  // 9216
inline constexpr std::int32_t kDmtpInter       = 512;
inline constexpr std::int32_t kDmtpBlock       = 8;
inline constexpr std::int32_t kDmtpScored      = 6;       // block rows 1..6 propose slots 2..7
inline constexpr std::int32_t kDmtpMaskBase    = 248280;  // slot s >= 2 holds mask_base + s - 1
inline constexpr std::int32_t kDmtpRing        = 2048;    // sliding layers: lookback 2048
inline constexpr std::int32_t kDmtpSwaSplits   = 64;
inline constexpr std::int32_t kDmtpFullSplits  = 170;     // 2 CTAs/SM x 2 KV heads on high-SM GPUs
inline constexpr std::int32_t kDmtpSplitStride = kDmtpHeadDim + 4;  // o[256], m, l, pad (16B aligned)
inline constexpr float kDmtpMlpClip            = 1000.0f;

// FP32 split-K partials workspace for the largest split count (kDmtpFullSplits).
[[nodiscard]] constexpr std::size_t dmtp_attn_workspace_bytes() noexcept {
  return std::size_t(kDmtpBlock) * kDmtpQHeads * kDmtpFullSplits * kDmtpSplitStride * sizeof(float);
}

// Captures `T - row_offset` rows of `mix` [T, hidden] into tap `slot` of `feat_out` [*, num_taps, hidden].
void dmtp_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                      std::int32_t slot, std::int32_t num_taps, std::int32_t hidden,
                      __nv_bfloat16* feat_out, cudaStream_t stream);

// Context K/V write from `kv_raw` BF16 [T - min_row, 1024] (K[2][256] | V[2][256]) into the cache
// [slots][2][256] at slot = pos & cache_mask:
//   K = rope(bf16(k * rsqrt(mean k^2 + eps) * k_norm)), k_norm FP32 (1 + w) [256].
// Prefill (`pos0_dev == nullptr`): position `pos0_host + t`.
// Verify: position `*pos0_dev + t`, only rows `t < *valid_count_dev`.
// When `fp8_scales != nullptr`, stores E4M3 bytes (k_cache / v_cache reinterpreted as uint8)
// with FP32 scales [slots][4] = (k0, k1, v0, v1), scale = amax / 448 per (token, head).
void dmtp_ctx_kv_write(const __nv_bfloat16* kv_raw, const float* k_norm,
                       const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                       std::int32_t T, std::int32_t min_row, std::int32_t pos0_host,
                       std::int32_t cache_mask, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                       cudaStream_t stream, float* fp8_scales = nullptr);

// Greedy T1 selection from MTP top-16 (`vals`/`ids` descending): writes `*t1_out = ids[0]`
// and optional top-16 softmax confidence `p_max` to `*conf_out`.
void dmtp_t1_select_greedy(const float* topk_vals, const std::int32_t* topk_ids,
                           std::int32_t* t1_out, float* conf_out, cudaStream_t stream);

// Block embedding into `streams` FP32 hyper-connection streams `S` [8, streams, hidden]:
// row s gets embed[id_s] where id = [*anchor, *t1, mask_base+1 .. mask_base+6];
// row 1 adds BF16 T1 conditioner `delta` [hidden] (rounded to BF16 before broadcast).
void dmtp_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                      const std::int32_t* t1_dev, const __nv_bfloat16* delta, float* S,
                      cudaStream_t stream, std::int32_t hidden = kDmtpHidden,
                      std::int32_t streams = 4, std::int32_t mask_base = kDmtpMaskBase);

// Side-0 causal depth-2 grouped conv (`groups = hidden / 16`, `proj_out` [B, 4 * groups],
// `base_kernel` [4, hidden]). Supports standard H=2048 and dynamic multiples of 16.
void dmtp_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                       const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                       cudaStream_t stream, std::int32_t hidden = kDmtpHidden);

// From `qkvg` BF16 [B, 9216] = q [16][256] | gate [4096] | k [2][256] | v [2][256]:
// Q/K zero-centered head norm (FP32 1 + w [256]) + partial NeoX RoPE (64) at *frontier + t, V split.
void dmtp_qk_norm_rope(const __nv_bfloat16* qkvg, const float* q_norm, const float* k_norm,
                       const std::int32_t* frontier_dev, std::int32_t B, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream);

// Non-causal GQA split-K Tensor-Core attention (16 Q / 2 KV heads, D=256) with fused sigmoid
// output gate from `qkvg + 4096` (row stride 9216). Supports both BF16 (`cache_scales == nullptr`)
// and E4M3 FP8 (`cache_scales != nullptr`) context caches; automatically falls back to CUDA-core
// reference on sm_75.
void dmtp_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                    const __nv_bfloat16* v_block, const __nv_bfloat16* k_cache,
                    const __nv_bfloat16* v_cache, const std::int32_t* frontier_dev, std::int32_t B,
                    std::int32_t lookback, std::int32_t cache_mask, std::int32_t splits,
                    const __nv_bfloat16* qkvg, __nv_bfloat16* attn_out, float* split_ws,
                    cudaStream_t stream, const float* cache_scales = nullptr);

// CUDA-core FP32 online-softmax reference implementation (oracle for dmtp_attention; also supports
// FP8 context caches via `cache_scales`).
void dmtp_attention_reference(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                              const __nv_bfloat16* v_block, const __nv_bfloat16* k_cache,
                              const __nv_bfloat16* v_cache, const std::int32_t* frontier_dev,
                              std::int32_t B, std::int32_t lookback, std::int32_t cache_mask,
                              std::int32_t splits, const __nv_bfloat16* qkvg,
                              __nv_bfloat16* attn_out, float* split_ws, cudaStream_t stream,
                              const float* cache_scales = nullptr);

// Side-1 grouped conv of `sub_out` BF16 [B, hidden] + BF16 round + clamp to +-clip (clip <= 0: none)
// + hyper-connection stream combine `S[t][s][d] += a[t][d] * inj[t][s]`.
void dmtp_conv_finish_combine(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                              const __nv_bfloat16* base_kernel, const float* inj, float clip,
                              std::int32_t B, float* S, cudaStream_t stream,
                              std::int32_t hidden = kDmtpHidden, std::int32_t streams = 4);

}  // namespace qwunner::kernels
