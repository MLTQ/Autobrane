#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "kernels/quant/w4a8_mma.h"

namespace mask::kernels {

// DFlash2 dynamic grouped K-tap depthwise convolution across one block of `block_size` tokens.
void dflash2_grouped_conv(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* proj_coeff,
    const __nv_bfloat16* base_kernel,
    __nv_bfloat16* out,
    int block_size, int H, int taps, int group_size, int side,
    cudaStream_t stream);

// Apply weighted RMSNorm (k_norm) + NEOX RoPE to committed context K, and store K, V into
// the DFlash2 layer's sliding-window ring buffer at positions [pos0 .. pos0 + T).
void dflash2_store_ctx_kv(
    __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int pos0, int n_kv_heads, int sliding_window,
    float rms_eps, float rope_theta, cudaStream_t stream);

// Apply weighted RMSNorm (q_norm, k_norm) + NEOX RoPE to the active draft block's Q and K
// at positions [pos0 .. pos0 + block_size).
void dflash2_qk_norm_rope(
    __nv_bfloat16* Q, __nv_bfloat16* K,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    int block_size, int pos0, int n_q_heads, int n_kv_heads,
    float rms_eps, float rope_theta, cudaStream_t stream);

// Bidirectional DFlash2 block attention (legacy BF16 API).
void dflash2_block_attention(
    const __nv_bfloat16* Q_blk,
    const __nv_bfloat16* K_blk,
    const __nv_bfloat16* V_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* Out_blk,
    int block_size, int pos0, int n_q_heads, int n_kv_heads,
    int sliding_window, cudaStream_t stream);

// Fast Tensor-Core BF16 GEMV for DFlash2 conv_proj [1664, 6656] and selector_hidden [256, 6656]:
//   out_f32[t, r] = sum_{k=0}^{K-1} W_bf16[r, k] * x_f32[t, k],  n_tok <= 16, K % 16 == 0.
// Uses native BF16 m16n8k16 + __ldcg streaming weight loads on sm_80+, FP16 MMA on sm_75.
void dflash2_gemv_bf16(
    const __nv_bfloat16* W_bf16,
    const float* x_f32,
    float* out_f32,
    int n_rows, int K, int n_tok,
    cudaStream_t stream);

// Fast 1024-thread Two-Stage Bucket Top-K (exact tie-breaking to lower token ID).
void dflash2_init_topk_smem(int vocab_size, int top_k);

void dflash2_topk_logits(
    const float* logits, int num_slots, int vocab_size, int top_k,
    std::int32_t* out_ids, float* out_vals, cudaStream_t stream,
    float logit_scale = 1.0f, float softcap = 0.0f);

// Score DFlash2 CandidateSelector transition lattice on GPU (BF16 gate overload).
void dflash2_score_lattice(
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const __nv_bfloat16* gate,
    const std::int32_t* cand_ids,
    const float* unary_logits,
    std::int32_t anchor_token_id,
    int num_slots, int top_k, int rank,
    float* out_scores, cudaStream_t stream);

// CUDA-graph-safe CandidateSelector lattice scorer (FP32 gate, reads anchor from StepState::tok[0]).
void dflash2_score_lattice_from_step(
    const StepState* step_dev,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const float* gate_f32,
    const std::int32_t* cand_ids,
    const float* unary_logits,
    int num_slots, int top_k, int rank,
    float* out_scores, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// NEW #4: GPU-Side Single-Graph Speculative Round Kernels (Zero Mid-Round CPU Syncs!)
//   1. `spec_round_prepare_dflash_gpu`: populates `df_ctx_step` & `df_blk_step` from SpecRoundState
//   2. `dflash2_build_tree_gpu`: best-first 16-node Draft-Lattice Tree builder (or linear chain)
//      directly on GPU (< 5 us!), populating `target_step` + `target_tree` (incl. `anc_mask`!)
//   3. `spec_round_verify_tree_gpu`: walks accepted tree path against `target_step->out_tok`,
//      populates `target_tree->keep[] / n_keep` and updates `SpecRoundState` for D2H!
// ---------------------------------------------------------------------------------------------

void spec_round_prepare_dflash_gpu(
    const SpecRoundState* round_dev,
    StepState* df_ctx_step_dev,
    StepState* df_blk_step_dev,
    int block_size,
    cudaStream_t stream);

void dflash2_build_tree_gpu(
    const SpecRoundState* round_dev,
    const std::int32_t* cand_ids,   // [num_slots * top_k]
    const float* lattice_scores,    // [num_slots * top_k * top_k]
    int num_slots, int top_k,
    StepState* target_step_dev,
    TreeState* target_tree_dev,
    cudaStream_t stream);

void spec_round_verify_tree_gpu(
    SpecRoundState* round_dev,
    const StepState* target_step_dev,
    TreeState* target_tree_dev,
    cudaStream_t stream);

struct DFlash2WalkResult {
  std::vector<std::int32_t> draft_tokens;  // [num_slots] (15 drafted tokens after anchor)
  std::vector<std::int32_t> cand_ids;      // [num_slots * top_k]
  std::vector<float> q_probs;              // [num_slots * top_k]
  std::vector<float> lattice_scores;       // [num_slots * top_k * top_k] (for draft_tree)
};

DFlash2WalkResult dflash2_walk_lattice_host(
    const std::int32_t* cand_ids,
    const float* lattice_scores,
    int num_slots, int top_k,
    float temperature, bool greedy, std::mt19937_64& rng);

struct DFlash2TreeResult {
  std::vector<std::int32_t> tokens;
  std::vector<std::uint8_t> parent;
  bool is_chain = false;
};

DFlash2TreeResult dflash2_build_draft_tree_host(
    const std::int32_t* cand_ids,
    const float* lattice_scores,
    int num_slots, int top_k, int budget);

struct SuffixLookupResult {
  std::vector<std::int32_t> tokens;
  int matched_len = 0;
};

SuffixLookupResult lookup_continuation_host(
    const std::int32_t* text, std::size_t len, int min_match, int max_return);

}  // namespace mask::kernels
