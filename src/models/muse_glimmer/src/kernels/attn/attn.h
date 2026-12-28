#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/quant/w4a8_mma.h"
#include "mask/config.h"

namespace mask::kernels {

// Packed per-head KV storage layout for global full-attention layers:
//   - BF16:           256 bytes/head  (128 x BF16)
//   - FP8:            136 bytes/head  (128 x FP8-E4M3 + 4 x FP16 scales per 32 dims)
//   - Q4_GS32_ZPF16:   80 bytes/head  (64 B packed u4 + 4 x FP16 scales + 4 x FP16 offsets per 32 dims)
//                     Exact match to Muse Glimmer 1.5 INT4 QAT global KV cache!
constexpr std::size_t kKvHeadBytesBF16 = 256;
constexpr std::size_t kKvHeadBytesFP8 = 136;
constexpr std::size_t kKvHeadBytesQ4 = 80;

inline std::size_t kv_head_bytes(KvCacheMode mode, bool is_sliding = false) noexcept {
  if (is_sliding || mode == KvCacheMode::BF16) return kKvHeadBytesBF16;
  return (mode == KvCacheMode::Q4_GS32_ZPF16) ? kKvHeadBytesQ4 : kKvHeadBytesFP8;
}

inline std::size_t kv_bytes_per_token_layer(KvCacheMode mode, int n_kv_heads) noexcept {
  return static_cast<std::size_t>(n_kv_heads) * 2ULL * kv_head_bytes(mode, false);  // K + V
}

// Floats per slice in the 16-row split-KV partial buffer (16 rows x 128 dims + 16 m + 16 l).
constexpr int kAttnPartStride = 16 * 128 + 32;  // 2080 floats

// Compact per-(token, head, slice) partial record for Multi-Query Shared-KV FlashAttention!
// 130 floats = 520 B per (tok, q_head, slice).
struct alignas(16) AttnMqPartial {
  float peak;
  float mass;
  float pad0;
  float pad1;
  float y[128];
};
constexpr std::size_t kAttnMqPartialFloats = sizeof(AttnMqPartial) / sizeof(float);  // 132 floats

struct KvLayerView {
  KvCacheMode mode = KvCacheMode::BF16;
  bool is_sliding = false;
  int capacity = 0;        // sliding_window + headroom for SWA, or elastic global kv_cap
  void* k_buf = nullptr;
  void* v_buf = nullptr;
  // Optional per-layer node/block KV buffers in the exact same per-head byte layout as k_buf/v_buf.
  // Used for target draft-tree passes (kMaxTreeNodes slots) and DFlash2 active blocks (16 slots).
  void* node_k = nullptr;
  void* node_v = nullptr;
};

// Pre-configure opt-in dynamic shared memory for short-context parallel_slab attention (sm_80+).
void muse_attn_init_smem_attributes();

// ---------------------------------------------------------------------------------------------
// Legacy / BF16-buffer API (kept for NVFP4/BF16 checkpoints, unit oracles, and benchmarks;
// muse_attention_forward automatically routes M>=8 to Multi-Query Shared-KV FlashAttention!).
// ---------------------------------------------------------------------------------------------

void muse_qk_norm_rope_store_kv(
    __nv_bfloat16* Q, __nv_bfloat16* K, const __nv_bfloat16* V,
    const KvLayerView& kv,
    int T, int pos0, int n_q_heads, int n_kv_heads, int head_dim,
    float rms_eps, float qk_scale_factor, float rope_theta,
    cudaStream_t stream);

void muse_attention_forward(
    const __nv_bfloat16* Q, const KvLayerView& kv, __nv_bfloat16* Out,
    int T, int pos0, int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// High-throughput W4A8 + CUDA-Graph-Ready Attention API
//   - M=1..7: 16:1 GQA Shared-KV Split-KV Tensor-Core FlashDecoding
//   - M>=8 (verify, tree-verify, prefill): Multi-Query Shared-KV FlashAttention (4..8x less KV BW,
//     native BF16 2-part MMA on sm_80+, FP16 MMA on sm_75, anc_mask tree support, parallel_slab!)
//   - Prefill Q4/FP8 -> BF16 one-shot KV expansion (`muse_kv_expand_to_bf16`)
//   - Fused Split-KV Merge + Sigmoid Output Gate + Fragment-Order INT8/INT16 Activation Quant!
// ---------------------------------------------------------------------------------------------

void muse_kv_store_from_y(
    const StepState* step_dev,
    const float* y, std::size_t y_seg_stride, int y_seg, int y_stride,
    int k_off, int v_off,
    const __nv_bfloat16* k_norm_w,  // nullptr = weightless FP32->BF16 (Muse Glimmer target)
    const float* rope_freq,         // [64] NEOX inv frequencies, or nullptr for NoPE
    const KvLayerView& kv,
    int n_tok, int n_kv_heads, float rms_eps,
    const TreeState* tree_dev, bool write_to_node_buf,
    cudaStream_t stream,
    bool dynamic_ntok_guard = false);  // When true, skips t >= step_dev->n_tok (for single-graph ctx!)

// One-shot expansion of global Q4_GS32_ZPF16 or FP8 KV cache [0..n_total_tokens) -> BF16 scratch
// for wide prefill (M >= 64) so all 16-row query tiles stream contiguous BF16 via cp.async!
void muse_kv_expand_to_bf16(
    const KvLayerView& kv,
    const StepState* step_dev,  // If non-null, expands [0 .. step_dev->pos0 + n_new_tok)
    int static_total_tokens,    // Used when step_dev == nullptr
    int n_new_tok,              // Added to step_dev->pos0 when step_dev != nullptr
    int n_kv_heads,
    __nv_bfloat16* dst_k_bf16,
    __nv_bfloat16* dst_v_bf16,
    cudaStream_t stream);

struct AttnSplitKvArgs {
  const StepState* step_dev = nullptr;  // If non-null, reads pos0 dynamically (graph-safe)
  int pos0_static = 0;                  // Used only when step_dev == nullptr

  // Query input: either FP32 split-K `y` (with inline Q-norm + qk_scale + RoPE) OR pre-normed BF16 `q_bf16`.
  const float* y = nullptr;
  std::size_t y_seg_stride = 0;
  int y_seg = 1;
  int y_stride = 0;
  int q_off = 0;
  int gate_off = -1;                    // >= 0 fuses sigmoid(gate) from `y` in merge kernel!
  const __nv_bfloat16* q_bf16 = nullptr;

  const __nv_bfloat16* q_norm_w = nullptr;  // nullptr = weightless FP32->BF16 (target), else weighted (DFlash2)
  const float* rope_freq = nullptr;         // [64] or nullptr for NoPE
  float rms_eps = 1e-5f;
  float qk_scale_factor = 1.0f;             // 3.87f for target, 1.0f for DFlash2

  KvLayerView kv{};
  // Optional pre-expanded BF16 KV view for wide global prefill (takes precedence over Q4/FP8 kv_buf!).
  __nv_bfloat16* expanded_k_bf16 = nullptr;
  __nv_bfloat16* expanded_v_bf16 = nullptr;

  float* part_buf = nullptr;                // Split-KV partial scratch buffer
  float* out_f32 = nullptr;                 // [n_tok, n_q_heads * 128] FP32 (optional if quant_out set!)
  __nv_bfloat16* out_bf16 = nullptr;        // [n_tok, n_q_heads * 128] BF16

  // Optional fused activation quantization directly in the attention merge+gate kernel!
  // Eliminates a separate mask_vec_kernel(q_dim) launch + 16*4096*4 B DRAM round-trip per layer!
  const ActQuantBufs* quant_out = nullptr;
  bool quant_act16 = false;

  int n_tok = 0;
  int n_q_heads = 32;
  int n_kv_heads = 2;
  int sliding_window = 0;                   // 0 = full global attention, >0 = sliding window
  int causal = 1;                           // 1 = causal (target), 0 = bidirectional block (DFlash2)
  int tpc = 1;                              // tokens per CTA for legacy GQA16 path (1 target, 4 DFlash2)
  int n_slice = 8;                          // split-KV slices (deterministic merge order!)

  const TreeState* tree_dev = nullptr;      // Non-null for target draft-tree pass (uses anc_mask!)
  bool use_node_block_kv = false;           // True for DFlash2: keys >= pos0 come from kv.node_k/node_v
};

void muse_attn_gqa16_splitkv(const AttnSplitKvArgs& args, cudaStream_t stream);

// Commit the accepted path of a target draft-tree pass (`keep[0..n_keep-1]`) from
// `kv.node_k/node_v` into `kv.k_buf/v_buf` at positions `pos0 + j` (bit-exact across BF16/FP8/Q4!).
void muse_tree_commit_kv(
    const StepState* step_dev, const TreeState* tree_dev,
    const KvLayerView& kv, int n_kv_heads, cudaStream_t stream);

struct TreeCommitLayerDesc {
  const std::uint8_t* node_k;
  const std::uint8_t* node_v;
  std::uint8_t* kv_k;
  std::uint8_t* kv_v;
  std::uint32_t capacity;
  std::uint32_t head_bytes;
  std::uint32_t is_sliding;
  std::uint32_t pad;
};

// Batched single-launch commit across all `n_layers` (replaces 52 sequential 2-CTA launches!).
void muse_tree_commit_kv_batch(
    const StepState* step_dev, const TreeState* tree_dev,
    const TreeCommitLayerDesc* descs_dev, int n_layers, int n_kv_heads,
    cudaStream_t stream);

// Selective Attention v2 adapters for Muse's 13 global NoPE layers:
// 1) Extract weightless RMS-normed Q, K and raw V in BF16 from split-K W4A8 `y`.
void muse_extract_qkv_from_y(
    const float* y, std::size_t y_seg_stride, int y_seg, int y_stride,
    int q_off, int k_off, int v_off,
    int n_tok, int n_q_heads, int n_kv_heads, float rms_eps,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    cudaStream_t stream);

// 2) Apply weightless RMSNorm in-place to BF16 Q & K (for legacy BF16 target path with Selective KV).
void muse_qk_norm_inplace_bf16(
    __nv_bfloat16* q, __nv_bfloat16* k,
    int n_tok, int n_q_heads, int n_kv_heads, float rms_eps,
    cudaStream_t stream);

// 3) Apply sigmoid output gate from split-K `y` to BF16 attention output and quantize into `act_`.
void muse_gate_quant_from_bf16(
    const __nv_bfloat16* attn_bf16,
    const float* y, std::size_t y_seg_stride, int y_seg, int y_stride, int gate_off,
    const ActQuantBufs* quant_out, bool quant_act16,
    int n_tok, int n_q_heads, cudaStream_t stream);

}  // namespace mask::kernels
