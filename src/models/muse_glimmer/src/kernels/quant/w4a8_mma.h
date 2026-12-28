#pragma once

// Native W4A8 / W4A16 Tensor-Core GEMM/GEMV for Muse Glimmer FRAC_Q4_256 weights,
// load-time GPU 16x256 MMA tile repacker, CTA-local zero-scratch narrow GEMM,
// M=1 dp4a vector GEMV, cooperative/paired fused Gate+Up+SwiGLU->INT8 quant,
// fused LM-head argmax/top-16 epilogue, joint DFlash2 context+noise K/V GEMM,
// fused 1024-thread vector kernel, and device-side StepState / TreeState / SpecRoundState.
//
// Compatible across sm_75 (Turing m8n8k16 / m16n8k8), sm_80/86/89 (Ampere/Ada m16n8k32,
// BF16 m16n8k16, cp.async, redux.sync), and sm_120a (Blackwell).
// Architecture inspired by itsthecsguy/loopy (MIT OR Apache-2.0) and alesha-pro/Strata (MIT).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/quant/quant.h"

namespace mask::kernels {

// 16 rows x 256 cols MMA tile: 2048 B fragment nibbles + 128 B (scale, c) float pairs.
constexpr std::size_t kMmaTileBytes = 2176;
constexpr int kMaxGraphTok = 256;
constexpr int kMaxTreeNodes = 64;
constexpr int kMaxTreeDepth = 16;
constexpr int kMaxSplitK = 8;
constexpr int kMaxStopTokens = 8;

// Device-side per-step indirection state (updated via small H2D copy or GPU round kernel).
struct alignas(16) StepState {
  std::uint32_t pos0;
  std::uint32_t n_tok;
  std::int32_t tok[kMaxGraphTok];
  std::int32_t out_tok[kMaxGraphTok];
  float out_val[kMaxGraphTok];
};

// Device-side draft-tree topology & commit state (updated on host or GPU inside round graph).
struct alignas(16) TreeState {
  std::uint32_t n_keep;
  std::uint32_t keep[kMaxTreeDepth];
  std::uint8_t depth[kMaxTreeNodes];
  std::uint8_t parent[kMaxTreeNodes];
  std::uint8_t anc[kMaxTreeNodes][kMaxTreeDepth];
  std::uint64_t anc_mask[kMaxTreeNodes];  // Bit j == 1 iff node j is an ancestor of node i (incl. self)
};

// Device/host round state for single-graph full speculative rounds (zero mid-round CPU syncs!).
struct alignas(16) SpecRoundState {
  std::uint32_t pos;                  // Current committed target sequence position
  std::uint32_t committed;            // Committed target taps from previous round (0..16)
  std::int32_t anchor;                // Current anchor token ID
  std::int32_t remaining;             // Remaining token budget (max_new_tokens - generated)
  std::int32_t mask_token_id;         // DFlash2 MASK token ID (e.g., 201818)
  std::int32_t num_stop;              // Active stop tokens in stop_tok[]
  std::int32_t stop_tok[kMaxStopTokens];
  std::uint32_t tree_budget;          // 0 = linear chain (15), >0 = best-first tree budget (<= 15)
  std::uint32_t stopped;              // Set to 1 when stop token or budget reached
  std::uint32_t emitted_count;        // Number of target tokens emitted this round (1..16)
  std::uint32_t accepted_count;       // Number of draft tokens accepted this round (0..15)
  std::uint32_t was_tree;             // 1 if branching tree was used, 0 if chain
  std::int32_t emitted_ids[16];       // Target tokens emitted this round
  std::int32_t committed_inputs[16];  // Input tokens committed to KV (for host cached_tokens_ sync)
};

// Compact LM-head top-K / argmax hit record emitted by fused GEMM epilogue.
struct alignas(8) HeadHit {
  float score;
  std::int32_t id;
};

// Packed 16x256 MMA-tiled FRAC_Q4_256 weight matrix (supports stacked fused projections like
// QKVG, GU, DFlash2 KV, and DFlash2 Q).
struct PackedQ4MmaMatrix {
  const std::uint8_t* tiles = nullptr;
  int rows = 0;           // N (multiple of 16)
  int cols = 0;           // K (multiple of 256)
  int n_rt = 0;           // rows / 16
  int n_groups = 0;       // cols / 256
  int split = 1;          // global split-K factor (1 = no global scratch!)
  int local_k_warps = 1;  // CTA-internal K-parallel warps when split == 1 (1, 4, or 8)

  bool valid() const noexcept { return tiles != nullptr && rows > 0 && cols > 0; }

  static std::size_t bytes_for(int rows, int cols) noexcept {
    return static_cast<std::size_t>(rows / 16) * static_cast<std::size_t>(cols / 256) *
           kMmaTileBytes;
  }
};

// Fragment-ordered quantized activation buffers shared across matmuls in a pass.
struct ActQuantBufs {
  std::int8_t* codes = nullptr;     // [max_tok, code_stride] low plane (or int8)
  std::int8_t* codes_hi = nullptr;  // [max_tok, code_stride] high plane (when act16=true)
  float* scale = nullptr;           // [max_tok]
  std::int32_t* gsum = nullptr;     // [max_tok, gsum_stride] sum of quantized codes per 256 cols
  int code_stride = 0;
  int gsum_stride = 0;
};

// Query the current CUDA device's maximum opt-in dynamic shared memory per block (bytes).
std::size_t w4a8_device_max_optin_smem();

// Query whether cooperative SwiGLU->INT8 quant fits resident for `ffn_cols` on the current GPU.
bool w4a8_can_coop_swiglu(int ffn_cols);

// Pre-configure dynamic shared memory opt-in attributes before CUDA graph capture.
void w4a8_init_smem_attributes(int max_vec_k);

// Repack `part_rows` rows of raw GPU FRAC_Q4_256 tensors into `dst_tiles` (which holds a
// `[total_rows, cols]` packed MMA matrix) starting at `dst_row_offset`.
// `total_rows % 16 == 0` and `cols % 256 == 0`.
void repack_frac_q4_rows_to_mma_tiles(
    const std::uint8_t* weight_packed,
    const __half* weight_scale,
    const __half* weight_offset,
    int part_rows, int cols,
    std::uint8_t* dst_tiles,
    int total_rows, int dst_row_offset,
    cudaStream_t stream);

// Launch W4A8 (act16=false) or W4A16 (act16=true) Tensor-Core GEMM/GEMV:
//   out[seg][tok][row] = (W_seg . codes[tok_off + tok]) * scale[tok_off + tok]
// Automatically dispatches:
//   - M == 1, !act16, split == 1: fast coalesced dp4a vector GEMV (zero M=2..8 waste!)
//   - M <= 16, split == 1, local_k_warps > 1: CTA-local K-parallelism (zero split-K DRAM scratch!)
//   - M > 16, !act16: overlapping cp.async shared-memory tiled GEMM (NOCT=8/16, bit-exact)
void w4a8_gemm(
    const PackedQ4MmaMatrix& m,
    const ActQuantBufs& act,
    int tok_off, int n_tok,
    float* out, std::size_t out_seg_stride,
    bool act16, cudaStream_t stream);

// Fast W4->BF16 Tensor-Core MMA GEMM (Strata turbo16 lop3 2-op affine dequant on sm_80+):
//   out[tok][row] = sum_k dequant(W[row, k]) * x_f32[tok, k]  (n_tok <= 16, split == 1).
// Eliminates 2-plane INT16 activation quantization on DFlash2 when running on Ampere/Ada/Blackwell!
// Returns false on sm_75 (caller falls back to 2-plane W4A16 MMA).
bool w4a16_bf16_turbo_supported();
void w4a16_bf16_turbo_gemm(
    const PackedQ4MmaMatrix& m,
    const float* x_f32, int x_stride,
    int tok_off, int n_tok,
    float* out_f32, int out_stride,
    cudaStream_t stream);

// Joint K/V GEMM for DFlash2: loads each 16x256 weight tile of `kv_mma` ONCE and projects
// BOTH `ctx` (`n_ctx <= 16`) AND `noise` (`n_noise <= 16`) in the same inner loop!
// Cuts DFlash2 K/V weight bandwidth in half (and removes duplicate kv_all_mma VRAM).
void w4a8_gemm_joint_kv(
    const PackedQ4MmaMatrix& kv_mma,
    const ActQuantBufs& ctx_act, int n_ctx,
    const ActQuantBufs& noise_act, int n_noise,
    float* out_ctx, float* out_noise,
    bool act16, cudaStream_t stream);

// Fused Gate+Up -> SwiGLU -> INT8/INT16 Activation Quantization on stacked `gu_mma` (`[2*FFN, K]`).
// - For M <= 16, !act16, when cooperative launch fits (`FFN / 256 <= max_coop_ctas`):
//   runs a SINGLE cooperative kernel holding SwiGLU results in registers across one grid sync,
//   quantizing directly into `dst_act` with ZERO intermediate DRAM writes/reads and ZERO atomics!
// - Otherwise (e.g. M > 16 prefill or act16): runs paired-epilogue `gate+up -> silu(gate)*up`
//   into `tmp_swiglu` (`[n_tok, FFN]`, 2x-4x less DRAM than stacked GU!) + `mask_vec_launch` quant.
void w4a8_gu_swiglu_quant(
    const PackedQ4MmaMatrix& gu_mma,
    const ActQuantBufs& src_act,
    int tok_off, int n_tok,
    const ActQuantBufs& dst_act,
    float* peaks_buf,        // [16 * (FFN / 256)] scratch for cooperative peaks
    float* tmp_swiglu_f32,   // [n_tok * FFN] fallback scratch when non-cooperative
    float* vec_wide_buf,     // optional wide fallback for mask_vec_kernel
    bool act16, cudaStream_t stream);

// Fused LM-Head GEMM + Argmax (`K_out == 1`) -> StepState::out_tok / out_val.
// Eliminates writing and re-reading 12.9 MiB of FP32 logits per speculative verify!
// `hit_pool` must hold at least `2 * n_tok * ceil(vocab_size / 256)` HeadHit entries (~320 KiB).
void w4a8_lm_head_argmax(
    const PackedQ4MmaMatrix& head_mma,
    const ActQuantBufs& act,
    int tok_off, int n_tok,
    int vocab_size,
    float logit_scale, float softcap,
    HeadHit* hit_pool,
    StepState* step_dev,
    bool act16, cudaStream_t stream);

// Fused LM-Head GEMM + Exact FP32 Top-16 (`K_out == 16`) -> `out_ids[n_tok, 16]` + `out_vals[n_tok, 16]`.
// Eliminates writing and re-reading 12.1 MiB of FP32 logits per DFlash2 draft!
// `hit_pool` must hold at least `2 * n_tok * ceil(vocab_size / 256) * 16` HeadHit entries (~3.1 MiB).
void w4a8_lm_head_top16(
    const PackedQ4MmaMatrix& head_mma,
    const ActQuantBufs& act,
    int tok_off, int n_tok,
    int vocab_size,
    float logit_scale, float softcap,
    HeadHit* hit_pool,
    std::int32_t* out_ids, float* out_vals,
    bool act16, cudaStream_t stream);

// Arguments for the fused 1024-thread per-token vector kernel:
//   1) Optional split-K reduction of `raw` (or DFlash2 grouped conv over `raw`)
//   2) mode == 0: v = res + (post_gamma ? rms_norm(r, post_eps) * post_w : r) + optional steering
//      mode == 1: v = silu(raw_gate) * raw_up  (SwiGLU on stacked GU output)
//   3) Optional writes: x_out (FP32), tap_out (FP32), live_tap_bf16 (BF16 for token n_tok-1)
//   4) Optional pre-norm: h = gamma ? rms_norm(v, eps) * pre_w : v -> optional h_out (FP32)
//   5) Optional fragment-order INT8 / 2-plane INT16 activation quantization + per-256 gsum
struct VecKernelArgs {
  const float* res = nullptr;                 // [n_tok, k] or null
  const float* raw = nullptr;                 // [raw_seg, .., raw_stride] or null
  const __nv_bfloat16* post_gamma = nullptr;  // [k] or null
  const __nv_bfloat16* gamma = nullptr;       // [k] or null
  const float* conv_dyn = nullptr;            // [n_tok, 2 * conv_kernel * conv_groups] or null
  const __nv_bfloat16* conv_base = nullptr;   // [2, conv_kernel, k] or null
  const float* steer_vec = nullptr;           // [k] optional live steering unit vector
  float* x_out = nullptr;                     // [n_tok, k] or null
  float* tap_out = nullptr;                   // [n_tok, tap_stride] offset to tap slot, or null
  __nv_bfloat16* live_tap_bf16 = nullptr;     // [k] writes last token (n_tok - 1) as BF16, or null
  float* h_out = nullptr;                     // [n_tok, k] or null
  std::int8_t* codes = nullptr;               // [n_tok, code_stride] or null (skips quant)
  std::int8_t* codes_hi = nullptr;            // [n_tok, code_stride] (when act16 != 0)
  float* scale = nullptr;                     // [n_tok]
  std::int32_t* gsum = nullptr;               // [n_tok, gsum_stride]
  std::int32_t* zero_gsum = nullptr;          // optional [n_tok, zero_gsum_stride] buffer zeroed for next op
  float* wide = nullptr;                      // [n_tok, k] fallback buffer when k > smem limit
  std::uint64_t raw_seg_stride = 0;
  std::uint32_t raw_seg = 1;
  std::uint32_t raw_stride = 0;
  std::uint32_t k = 0;
  std::uint32_t n_tok = 0;
  std::uint32_t mode = 0;           // 0 = norm/res/conv, 1 = SwiGLU
  std::uint32_t act16 = 0;          // 0 = int8, 1 = 2-plane int16
  std::uint32_t post_centered = 0;  // 1 = (1 + post_gamma), 0 = post_gamma
  std::uint32_t pre_centered = 0;   // 1 = (1 + gamma), 0 = gamma
  std::uint32_t tap_stride = 0;
  std::uint32_t code_stride = 0;
  std::uint32_t gsum_stride = 0;
  std::uint32_t zero_gsum_count = 0;
  std::uint32_t zero_gsum_stride = 0;
  std::uint32_t conv_kernel = 0;
  std::uint32_t conv_groups = 0;
  std::uint32_t conv_gs = 0;
  std::uint32_t conv_side = 0;
  std::uint32_t steer_rms_dist = 0;
  float steer_strength = 0.0f;
  float eps = 1e-5f;
  float post_eps = 1e-5f;
};

void mask_vec_launch(const VecKernelArgs& args, int n_tok, cudaStream_t stream);

// GPU embedding gather from FRAC_Q4_256 reading token IDs from StepState::tok[0..n_tok-1]
// (100% CUDA-graph captureable), writing FP32 [n_tok, H] with optional weightless RMSNorm.
void embed_gather_f32_from_step(
    const QuantMatrixView& emb, const StepState* step_dev,
    float* out_f32, int n_tok, bool apply_weightless_rmsnorm,
    float rms_eps, cudaStream_t stream);

// Host single-row embedding gather from CPU-resident FRAC_Q4_256 -> FP32 [H] (optional weightless RMSNorm).
void embed_gather_host_row_f32(
    const QuantMatrixView& host_emb, std::int32_t token_id,
    float* out_row_host, bool apply_weightless_rmsnorm, float rms_eps);

// 1024-thread/token GPU greedy argmax on raw FP32 LM-head logits -> StepState::out_tok / out_val.
// Ties break to the lower token ID. Applies logit_scale and optional softcap to out_val.
void argmax_logits_to_step(
    const float* raw_logits, StepState* step_dev,
    int n_tok, int vocab_size, int y_stride,
    float logit_scale, float softcap, cudaStream_t stream);

// Compact FP32 rows [node][stride] along accepted tree path: row keep[j] -> row j (in-place).
void tree_compact_f32_rows(
    const TreeState* tree_dev, float* rows, int stride, cudaStream_t stream);

// Small conversion helpers between BF16 and FP32 buffers.
void convert_bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);
void convert_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);

}  // namespace mask::kernels
