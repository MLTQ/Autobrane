// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner (sm_89 / sm_120a / sm_75+ compatible).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

inline constexpr std::int32_t kDflashHidden        = 2048;
inline constexpr std::int32_t kDflashLayers        = 5;
inline constexpr std::int32_t kDflashNumTaps       = 5;
inline constexpr std::int32_t kDflashQHeads        = 16;
inline constexpr std::int32_t kDflashKvHeads       = 2;
inline constexpr std::int32_t kDflashHeadDim       = 128;
inline constexpr std::int32_t kDflashKvDim         = kDflashKvHeads * kDflashHeadDim;  // 256
inline constexpr std::int32_t kDflashBlockSize     = 8;
inline constexpr std::int32_t kDflashDraftSlots    = kDflashBlockSize - 1;             // 7
inline constexpr std::int32_t kDflashConvGroups    = 128;  // 2048 / 16
inline constexpr std::int32_t kDflashSelectorRank  = 256;
inline constexpr std::int32_t kDflashSelectorTopK  = 16;
inline constexpr std::int32_t kDflashRingCapacity  = 2048;
inline constexpr std::int32_t kDflashAttnSplits    = 32;
inline constexpr std::int32_t kDflashAttnSplitStride = kDflashHeadDim + 4;  // 132 (16B aligned)
inline constexpr std::int32_t kDflashTopkTiles     = 64;
inline constexpr std::int32_t kDflashMaxSupplement = 512;

[[nodiscard]] constexpr std::size_t dflash_attn_workspace_bytes() noexcept {
  return std::size_t(kDflashBlockSize) * kDflashQHeads * kDflashAttnSplits *
         kDflashAttnSplitStride * sizeof(float);
}

[[nodiscard]] constexpr std::size_t dflash_topk_workspace_bytes() noexcept {
  return std::size_t(kDflashDraftSlots) * kDflashTopkTiles * kDflashSelectorTopK *
         sizeof(unsigned long long);
}

struct DFlashKvWriteAllTargets {
  const __nv_bfloat16* k_norm_w[kDflashLayers];
  __nv_bfloat16* k_ring[kDflashLayers];
  __nv_bfloat16* v_ring[kDflashLayers];
};

void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream);

void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream);

void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream);

// Single-launch fused 5-layer context KV ring write (constant-index select avoids 152B stack spill).
// `kv_raw_all`: BF16 [5, stride_rows, 512]; writes `T` rows starting at `pos0_dev ? *pos0_dev : pos0_host`.
void dflash_context_kv_write_all(const __nv_bfloat16* kv_raw_all,
                                 const DFlashKvWriteAllTargets& targets, std::int32_t T,
                                 std::int32_t stride_rows, std::int32_t pos0_host,
                                 std::int32_t ring_cap, float eps, cudaStream_t stream,
                                 const std::int32_t* pos0_dev = nullptr,
                                 const std::int32_t* valid_count_dev = nullptr);

void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        cudaStream_t stream);

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream);

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream);

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream);

void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream);

void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const float* lm_scales_f32,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream);

void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream);

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   unsigned long long* tile_ws, float* out_vals, std::int32_t* out_ids,
                   cudaStream_t stream, const float* supp_logits = nullptr,
                   const std::int32_t* supp_ids = nullptr,
                   const std::int32_t* supp_count_dev = nullptr,
                   const std::int32_t* id_map = nullptr);

// 16-warp prefetched candidate selector walk (optional `conf_out` [slots] receives greedy top-16
// softmax confidence p_max for confidence-adaptive verify width trimming).
void dflash_select_candidates_greedy(const float* topk_vals, const std::int32_t* topk_ids,
                                     const float* g_proj, const __nv_bfloat16* pred_cb,
                                     const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                                     std::int32_t slots, std::int32_t* drafts_out,
                                     cudaStream_t stream, float* conf_out = nullptr);

// Load-time BF16 -> per-row-scale2 NVFP4 (E2M1 + block-16 E4M3 scales) quantization for DFlash2.
// When `interleave_half` is true, rows 2*j and 2*j+1 pack gate[j] and up[j] for fused SwiGLU.
void dflash_quantize_bf16_to_nvfp4(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                   bool interleave_half, std::uint8_t* codes,
                                   std::uint8_t* scales, float* row_scale2, cudaStream_t stream);

// Register-direct NVFP4 B=8 Tensor-Core DFlash2 MLP (fused interleaved gate|up + SwiGLU + down_proj).
// Supports standard `inter=6144` as well as dynamic multiples of 512 (e.g. 512, 1024, 2048, 4096).
void dflash_mlp_nvfp4(const __nv_bfloat16* x, const std::uint8_t* gu_codes,
                      const std::uint8_t* gu_scales, const float* gu_s2,
                      const std::uint8_t* dn_codes, const std::uint8_t* dn_scales,
                      const float* dn_s2, std::int32_t inter, __nv_bfloat16* mid_h,
                      __nv_bfloat16* out, cudaStream_t stream);

// Register-direct NVFP4 B=8 Tensor-Core DFlash2 linear [8, 2048] -> [8, n] BF16 (e.g. o_proj).
void dflash_linear_nvfp4_b8(const __nv_bfloat16* x, const std::uint8_t* codes,
                            const std::uint8_t* scales, const float* row_scale2, std::int32_t n,
                            __nv_bfloat16* out, cudaStream_t stream);

}  // namespace qwunner::kernels
