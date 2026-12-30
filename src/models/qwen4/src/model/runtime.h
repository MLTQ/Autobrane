#pragma once

// Qwunner runtime state, fused forward pass (prefill + CUDA-graph T=1 decode), native MTP
// speculative decoding, and optional sidecar GPU QSA Split-Attention Sidecar.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/vmm.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dmtp.h"
#include "kernels/gdn/gdn.h"
#include "kernels/loop/loop_ops.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/qsa_slab.h"
#include "kernels/sidecar/sidecar.h"
#include "kernels/vision/vision.h"
#include "model/lora.h"
#include "model/speculation.h"
#include "model/weights.h"
#include "qwunner/generator.h"
#include "text/prompt_lookup.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace qwunner::model {

struct GdnLayerState {
  DeviceBuffer recurrent;  // FP32 [v_heads, 128, 128]
  DeviceBuffer conv;       // BF16 [3, conv_channels]
};

struct QsaLayerState {
  DeviceBuffer kv_buf;
  kernels::QsaKvCache kv;
  DeviceBuffer idx_ring;        // BF16 [16, idx_dim]
  DeviceBuffer idx_block_keys;  // BF16/FP8/Q4_0 [max_blocks, idx_dim] (when !kv_vmm)
  void* idx_block_keys_ptr = nullptr;  // points to idx_block_keys.p OR into ModelState::kv_vmm
};

struct PleLayerState {
  DeviceBuffer conv_state;  // BF16 [history, streams * H]
  kernels::PleNgramHistory history;
};

struct GdnPleSnapshot {
  std::vector<DeviceBuffer> gdn_rec;
  std::vector<DeviceBuffer> gdn_conv;
  std::vector<DeviceBuffer> ple_conv;
  std::vector<kernels::PleNgramHistory> ple_hist;
};

struct CachedVisionSpan {
  std::int32_t token_offset = 0;
  std::int32_t token_count = 0;
  std::uint64_t content_hash = 0;
  bool operator==(const CachedVisionSpan& o) const noexcept {
    return token_offset == o.token_offset && token_count == o.token_count &&
           content_hash == o.content_hash;
  }
};

struct ModelState {
  std::int32_t max_ctx = 0;
  std::int32_t pos = 0;
  std::int32_t rope_delta = 0;
  std::vector<std::int32_t> cached_tokens;
  std::vector<CachedVisionSpan> cached_vision_images;
  std::int32_t loop_passes = 1;
  std::int32_t loop_start = -1;
  std::int32_t loop_end = -1;
  KvFormat kv_format = KvFormat::K8V4;
  IdxFormat idx_format = IdxFormat::BF16;
  kernels::QsaIndexerOpts idx_opts;
  float rope_scale = 1.0f;
  std::int32_t yarn_orig_ctx = 1048576;
  std::vector<std::int32_t> gdn_slot;  // [layers * loop_passes] -> index in `gdn` (-1 if QSA)
  std::vector<std::int32_t> qsa_slot;  // [layers * loop_passes] -> index in `qsa`/sidecar (-1 if GDN)
  std::vector<GdnLayerState> gdn;
  // Double-banked speculative-verify GDN replay buffers across all `gdn.size()` slots (~15 MiB total
  // vs ~491 MiB for 8-slot state snapshots) + 8-byte device pending-fold descriptor for zero-round-trip
  // deferred in-register GDN folding across consecutive speculative verify / decode steps!
  static constexpr std::int32_t kGdnMaxReplayT = 8;
  static constexpr std::int32_t kGdnReplayBanks = 2;
  DeviceBuffer gdn_rec_ptrs;       // float* [n_gdn]
  DeviceBuffer gdn_conv_ptrs;      // __nv_bfloat16* [n_gdn]
  DeviceBuffer gdn_replay_qkv;     // BF16 [n_gdn, 2, 8, conv_channels]
  DeviceBuffer gdn_replay_conv_out;// BF16 [n_gdn, 2, 8, conv_channels]
  DeviceBuffer gdn_replay_g;       // FP32 [n_gdn, 2, 8, v_heads]
  DeviceBuffer gdn_replay_beta;    // FP32 [n_gdn, 2, 8, v_heads]
  DeviceBuffer gdn_pending_dev;    // GdnPendingFold [1]
  kernels::GdnPendingFold gdn_pending{};
  std::vector<QsaLayerState> qsa;
  std::vector<PleLayerState> ple;
  QsaLayerState mtp_qsa;  // KV cache for native MTP layer (when loaded)
  // DFlash2 10 MiB sliding-window KV ring (5 layers x 2048 x 256 x BF16 for K & V).
  std::vector<DeviceBuffer> dflash_k_ring;
  std::vector<DeviceBuffer> dflash_v_ring;
  // DMTP context KV caches: layers 0..(num_layers-2) are 2048-slot BF16 rings;
  // layer (num_layers-1) is full-context [max_ctx, 512] BF16 or E4M3 FP8 (+ FP32 [max_ctx, 4] scales),
  // lazily VMM-backed inside `kv_vmm` when enabled!
  bool dmtp_fp8 = false;
  std::vector<DeviceBuffer> dmtp_k_ring;
  std::vector<DeviceBuffer> dmtp_v_ring;
  DeviceBuffer dmtp_full_k_buf;
  DeviceBuffer dmtp_full_v_buf;
  DeviceBuffer dmtp_full_scales_buf;
  __nv_bfloat16* dmtp_full_k_ptr = nullptr;
  __nv_bfloat16* dmtp_full_v_ptr = nullptr;
  float* dmtp_full_scales_ptr = nullptr;
  [[nodiscard]] bool has_dmtp_state() const noexcept { return dmtp_full_k_ptr != nullptr; }
  [[nodiscard]] __nv_bfloat16* dmtp_k(int l) const noexcept {
    return (l < static_cast<int>(dmtp_k_ring.size()))
               ? static_cast<__nv_bfloat16*>(dmtp_k_ring[static_cast<std::size_t>(l)].p)
               : dmtp_full_k_ptr;
  }
  [[nodiscard]] __nv_bfloat16* dmtp_v(int l) const noexcept {
    return (l < static_cast<int>(dmtp_v_ring.size()))
               ? static_cast<__nv_bfloat16*>(dmtp_v_ring[static_cast<std::size_t>(l)].p)
               : dmtp_full_v_ptr;
  }
  std::unique_ptr<VmmDemandPool> kv_vmm;
  std::unique_ptr<kernels::sidecar::QsaSidecar> sidecar;
  std::unique_ptr<kernels::QsaTieredSlab> slab;

  void ensure_capacity(std::int32_t needed_tokens);

  static ModelState allocate(const Weights& w, std::int32_t max_ctx, std::int32_t max_chunk,
                             KvFormat kv_fmt, bool enable_sidecar, int primary_dev,
                             cudaStream_t stream, std::int32_t loop_passes = 1,
                             std::int32_t loop_start = -1, std::int32_t loop_end = -1,
                             const kernels::QsaIndexerOpts& idx_opts = {},
                             float rope_scale = 0.0f, std::int32_t yarn_orig_ctx = 0,
                             std::int32_t kv_slab_tokens = 0,
                             const std::filesystem::path& kv_cold_dir = {},
                             bool enable_vmm = true, bool dmtp_fp8_in = true,
                             int sidecar_dev_override = -1);
  void reset(const ModelConfig& cfg, cudaStream_t stream);
  void commit_gdn_replay(const ModelConfig& cfg, std::int32_t committed, cudaStream_t stream);
  void clear_gdn_pending(cudaStream_t stream);
  void flush_gdn_pending(const ModelConfig& cfg, cudaStream_t stream);
  GdnPleSnapshot snapshot_recurrent(cudaStream_t stream) const;
  void restore_recurrent(const GdnPleSnapshot& snap, cudaStream_t stream);
};

struct AuxStreamCtx {
  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  cudaEvent_t fork_ev = nullptr;
  cudaEvent_t join_ev = nullptr;
  [[nodiscard]] bool valid() const noexcept {
    return stream != nullptr && cublas != nullptr && fork_ev != nullptr && join_ev != nullptr;
  }
};

// Non-owning device buffer slice carved from `ForwardWorkspace::phase_arena` (same `.p`/`.bytes`
// interface as `DeviceBuffer` so mutually exclusive phases alias cleanly with zero call-site churn).
struct DeviceView {
  void* p = nullptr;
  std::size_t bytes = 0;
};

struct ForwardWorkspace {
  std::int32_t max_T = 0;
  std::int32_t max_blocks = 0;
  DeviceBuffer phase_arena;    // Single aliased arena shared across GR / PLE / GDN / QSA / FFN / DFlash2 body!
  DeviceBuffer tokens_dev;     // int32 [max_T]
  DeviceBuffer positions_dev;  // int32 [max_T]
  DeviceBuffer rope_delta_dev;        // int32 [1] post-vision 3D mRoPE scalar delta (0 for text-only, CUDA-graph safe!)
  std::int32_t rope_delta_synced = 0; // host mirror of *rope_delta_dev for lazy zero-overhead sync
  DeviceBuffer mrope_pos_dev;         // int32 [3 * (max_T + 1)] chunk 3D mRoPE coords (+ cross-chunk blk_start)
  DeviceBuffer vision_chunk_pos_dev;  // int32 [max_T] chunk-local indices of vision tokens
  DeviceBuffer vision_embed_buf;      // BF16 [total_vision_tokens, H] lazily grown per multimodal prompt
  // Transient per-prefill-chunk vision/mRoPE pointers (always nullptr/0 during CUDA graph decode/verify!).
  const std::int32_t* active_mrope_pos = nullptr;
  std::int32_t active_mrope_ld = 0;
  const __nv_bfloat16* active_vision_embeds = nullptr;
  const std::int32_t* active_vision_chunk_pos = nullptr;
  std::int32_t active_vision_count = 0;
  DeviceBuffer X;              // FP32 [max_T, streams, H]
  DeviceBuffer X_last_save;    // FP32 [1, streams, H] saved for MTP drafting
  DeviceBuffer Xn;             // BF16 [max_T, streams, H]
  DeviceBuffer gr_inj;         // FP32 [max_T, streams]
  DeviceView gr_down_f32;      // Phase 0: FP32 [max_T, gr_lowrank]
  DeviceView gr_r;             // Phase 0: BF16 [max_T, gr_lowrank]
  DeviceView gr_up_f32;        // Phase 0: FP32 [max_T, streams, H]
  DeviceBuffer mix;            // BF16 [max_T, H]

  // Phase 2: Fused GDN scratch (aliased inside phase_arena).
  DeviceView gdn_qkvz;         // BF16 [max_T, conv_channels + val_dim]
  DeviceView gdn_ab;           // FP32 [max_T, 2 * v_heads]
  DeviceView gdn_g;            // FP32 [max_T, v_heads]
  DeviceView gdn_beta;         // FP32 [max_T, v_heads]
  DeviceView gdn_conv_out;     // BF16 [max_T, conv_channels]
  DeviceView gdn_core;         // BF16 [max_T, val_dim]
  DeviceView gdn_normed;       // BF16 [max_T, val_dim]

  // Phase 3: Fused QSA scratch (aliased inside phase_arena; idx_scores & qsa_attn_ws sub-overlaid).
  DeviceView qsa_qkv;          // BF16 [max_T, qkv_rows]
  DeviceView qsa_q;            // BF16 [max_T, q_heads, head_dim]
  DeviceView qsa_k;            // BF16 [max_T, kv_heads, head_dim]
  DeviceView qsa_attn_out;     // BF16 [max_T, q_heads * head_dim]
  DeviceView qsa_attn_ws;      // FP32 split-K Tensor-Core decode partials (m, l, O)
  DeviceView idx_qk;           // BF16 [max_T, idx_rows]
  DeviceView idx_q;            // BF16 [max_T, idx_heads, idx_dim]
  DeviceView idx_scores;       // FP32 [max_T, max_blocks]
  DeviceView idx_selected;     // int32 [max_T, top_blocks]
  DeviceView idx_counts;       // int32 [max_T]

  // Phase 4: FFN (MoE or Dense) scratch (aliased inside phase_arena; attn_y & ffn_y stay dedicated).
  DeviceBuffer attn_y;         // BF16 [max_T, H]
  DeviceBuffer ffn_y;          // FP32 [max_T, H]
  DeviceView moe_logits;       // FP32 [max_T, num_experts]
  DeviceView moe_idx;          // int32 [max_T, top_k]
  DeviceView moe_wts;          // FP32 [max_T, top_k]
  DeviceView moe_act;          // BF16 [max_T, top_k, moe_inter]
  // CUDA-graph-capturable T=2..8 MoE expert deduplication scratch.
  DeviceView moe_dedup_num;       // int32 [1]
  DeviceView moe_dedup_experts;   // int32 [8 * top_k]
  DeviceView moe_dedup_mask;      // uint8 [8 * top_k]
  DeviceView moe_dedup_slots;     // uint8 [8 * top_k * 8]
  DeviceView moe_dedup_partials;  // FP32 [8 * top_k * H]
  kernels::MoeDedupView moe_dedup;
  DeviceView mlp_gate_up;      // BF16 [max_T, 2 * max(dense_inter, shared_inter)]
  DeviceView mlp_act;          // BF16 [max_T, max(dense_inter, shared_inter)]
  DeviceView shared_gate_l;    // FP32 [max_T]
  DeviceView shared_out;       // BF16 [max_T, H]

  // Phase 1: PLE scratch (ple_E/K/V/sig aliased in phase_arena; ple_c stays dedicated for deferred verify!).
  DeviceView ple_E;                // BF16 [max_T, ple_dim]
  DeviceView ple_K;                // BF16 [max_T, streams, H]
  DeviceView ple_V;                // BF16 [max_T, H]
  DeviceBuffer ple_c;              // BF16 [max_T, streams, H] (persists until verify commit!)
  DeviceView ple_sig;              // FP32 [max_T, streams]
  MappedHostBuffer ple_mapped_staging;  // uint8/bf16 [max_T, ple_dim] UVA device-mapped
  MappedHostBuffer ple_ready_flag;      // uint32 [1] UVA async Layer-0 overlap doorbell
  MappedHostBuffer ctrl_pinned;         // Pinned staging: [tokens[max_T] | pos[max_T] | seq[1] | rope_delta[1]]
  DeviceBuffer ple_expected_seq;        // uint32 [1] expected sequence number for GPU acquire-spin
  std::uint32_t ple_seq_counter = 0;
  std::vector<std::uint32_t> ple_row_ids;
  bool has_ablation_active = false;
  bool has_lex_active = false;

  // MTP scratch.
  DeviceBuffer mtp_emb;       // BF16 [1, H]
  DeviceBuffer mtp_enorm;     // BF16 [1, H]
  DeviceBuffer mtp_hnorm;     // BF16 [1, streams * H]
  DeviceBuffer mtp_eproj;     // BF16 [1, H]
  DeviceBuffer mtp_hproj;     // BF16 [1, streams * H]
  DeviceBuffer mtp_X;         // FP32 [1, streams, H]

  // DFlash2 block-diffusion drafter scratch: context buffers stay dedicated (live across forward_body),
  // while draft-block body buffers (Phase 5) alias inside `phase_arena`!
  std::int32_t dflash_max_ctx_rows = 0;
  DeviceBuffer dflash_feat;         // BF16 [max_ctx_rows, 5 * 2048]
  DeviceBuffer dflash_ctx;          // BF16 [max_ctx_rows, 2048]
  DeviceBuffer dflash_ctx_kv;       // BF16 [max_ctx_rows, 512]
  DeviceBuffer dflash_ctx_kv_all;   // BF16 [5, max_ctx_rows, 512] (aux_stream overlap + 1-launch write)
  DeviceView dflash_x;              // Phase 5: BF16 [8, 2048]
  DeviceView dflash_n;              // Phase 5: BF16 [8, 2048]
  DeviceView dflash_conv_proj;      // Phase 5: BF16 [8, 512]
  DeviceView dflash_conv_in;        // Phase 5: BF16 [8, 2048]
  DeviceView dflash_qkv;            // Phase 5: BF16 [8, 2560]
  DeviceView dflash_q;              // Phase 5: BF16 [8, 2048]
  DeviceView dflash_k;              // Phase 5: BF16 [8, 256]
  DeviceView dflash_v;              // Phase 5: BF16 [8, 256]
  DeviceView dflash_attn_out;       // Phase 5: BF16 [8, 2048]
  DeviceView dflash_sub_out;        // Phase 5: BF16 [8, 2048]
  DeviceView dflash_mlp_gate_up;    // Phase 5: BF16 [8, 2 * inter]
  DeviceView dflash_mlp_act;        // Phase 5: BF16 [8, inter]
  DeviceView dflash_attn_ws;        // Phase 5: FP32 split-K attention partials
  DeviceView dflash_g;              // Phase 5: FP32 [7, 256]
  DeviceView dflash_topk_ws;        // Phase 5: uint64 [7, 64, 16]
  DeviceView dflash_topk_vals;      // Phase 5: FP32 [7, 16]
  DeviceView dflash_topk_ids;       // Phase 5: int32 [7, 16]
  DeviceBuffer dflash_drafts_out;   // int32 [7]
  DeviceBuffer dflash_conf_out;     // FP32 [7] greedy softmax p_max confidence for width trim
  DeviceBuffer dflash_anchor_dev;   // int32 [1]
  DeviceBuffer dflash_frontier_dev; // int32 [1]
  DeviceBuffer dflash_supp_ids;     // int32 [512]
  DeviceBuffer dflash_supp_count;   // int32 [1]
  DeviceView dflash_supp_logits;    // Phase 5: FP32 [7, 512]

  // DMTP drafter scratch (aliased inside `phase_arena`: Phase 5b after GR Phase 0, Phase 6 for ctx!).
  DeviceView dmtp_ctx_n;            // Phase 6: BF16 [max_T, H]
  DeviceView dmtp_ctx_kv;           // Phase 6: BF16 [max_T, 1024]
  DeviceView dmtp_S;                // Phase 5b: FP32 [8, streams, H]
  DeviceView dmtp_qkvg;             // Phase 5b: BF16 [8, 9216]
  DeviceView dmtp_q;                // Phase 5b: BF16 [8, 4096]
  DeviceView dmtp_k;                // Phase 5b: BF16 [8, 512]
  DeviceView dmtp_v;                // Phase 5b: BF16 [8, 512]
  DeviceView dmtp_attn;             // Phase 5b: BF16 [8, 4096]
  DeviceView dmtp_attn_ws;          // Phase 5b: FP32 split-K attention partials
  DeviceView dmtp_gate_up;          // Phase 5b: BF16 [8, 2 * inter]
  DeviceView dmtp_mlp_h;            // Phase 5b: BF16 [8, inter]
  DeviceView dmtp_cond_n;           // Phase 5b: BF16 [H]
  DeviceView dmtp_cond_r;           // Phase 5b: BF16 [256]
  DeviceView dmtp_cond_delta;       // Phase 5b: BF16 [H]
  DeviceBuffer dmtp_mtp_h;          // Dedicated: BF16 [H] (saved MTP hidden for DMTP T1 + conditioner)

  // Head & cuBLAS prefill dequant scratch.
  DeviceBuffer logits;             // FP32 [max_verify, vocab] (at least [8, vocab])
  DeviceBuffer bp_ws;              // Exact 2-stage bit-plane Q8_0 lm_head scratch (when eligible)
  DeviceBuffer argmax_out;         // int32 [8]
  DeviceBuffer accepted_out;       // int32 [8]
  DeviceBuffer eff_temp_out;       // float [8] live GPU effective temperature per slot
  DeviceBuffer logit_stats_out;    // float [8, 4] {H, top1_prob, top2_margin, V} per slot
  DeviceBuffer sampler_scratch;    // GPU Entropy-Varentropy reduction partials (~32 KiB)
  DeviceBuffer sampler_specs;      // RowThermalSpec [8]
  DeviceBuffer sampler_drafts;     // int32 [8]
  DeviceBuffer sampler_recent;     // int32 [1024]
  DeviceBuffer sampler_batch;      // int32 [8]
  DeviceBuffer dequant_ws;         // BF16 prefill dequant scratch
  DeviceBuffer aux_dequant_ws;     // BF16 dedicated aux_stream dequant scratch (4 MiB)

  // Phase 3 control plane: live ITAP 4-depth taps, CUDA-graph-safe steering, & Lexotomy bias.
  static constexpr std::int32_t kNumTaps = 4;
  static constexpr std::int32_t kMaxLexRules = 4096;
  static constexpr std::int32_t kMaxAblate = 16;
  std::int32_t tap_layers[kNumTaps] = {0, 0, 0, 0};
  DeviceBuffer taps_bf16;       // BF16 [4, H] stream-averaged taps for ITAP telemetry
  DeviceBuffer xeno_taps_bf16;  // BF16 [L, H] full-model stream-averaged taps for IXEN cortical stack
  bool capture_xeno_all = false;
  DeviceBuffer tap_X_f32;       // FP32 [4, streams, H] full 4-stream taps for Logit Lens
  DeviceBuffer tap_stream_rms;  // FP32 [4, streams] per-stream RMS at each tap depth
  DeviceBuffer steer_vec_dev;   // FP32 [L, streams, H] combined live steering per layer
  DeviceBuffer steer_scale_dev; // FP32 [L] 1.0f where spherical, -1.0f where additive, 0.0f neutral
  // CUDA-graph-safe per-token orthogonal directional ablation tables (negative Xenobrane sculpt pins)
  DeviceBuffer ablate_vecs_dev;       // FP32 [kMaxAblate, H] unit-L2 normalized directions
  DeviceBuffer ablate_betas_dev;      // FP32 [kMaxAblate] ablation strength beta_k
  DeviceBuffer ablate_smasks_dev;     // uint32 [kMaxAblate] active GR stream bitmasks
  DeviceBuffer ablate_layer_mask_dev; // uint32 [L] per-layer bitmask of active slots (0 = no-op)
  // State-dependent Control-Brane dynamical operator (CUDA-graph safe via cb_global_scale_dev).
  struct ControlBraneLayerGpu {
    std::int32_t layer = -1;
    std::int32_t rank = 0;
    bool nonlinear = false;
    float layer_scale = 1.0f;
    float max_rms_ratio = 0.25f;
    float gate_b = 0.0f;
    DeviceBuffer mu;
    DeviceBuffer A;
    DeviceBuffer c;
    DeviceBuffer B_T;
    DeviceBuffer bias;
    DeviceBuffer gate_w;
  };
  DeviceBuffer cb_global_scale_dev;   // FP32 [1] global gain (0.0f = bypass)
  std::vector<ControlBraneLayerGpu> cb_layers;
  DeviceBuffer lex_ids_dev;     // int32 [kMaxLexRules]
  DeviceBuffer lex_biases_dev;  // FP32 [kMaxLexRules]
  DeviceBuffer lex_count_dev;   // int32 [1]
  bool capture_lens_X = false;  // when true, also copy full [streams, H] into tap_X_f32
  std::int32_t extract_layer = -1;
  DeviceBuffer extract_buf;     // BF16 [H] optional single-layer residual capture for fp_solve
  bool capture_all_layers = false;
  DeviceBuffer all_layers_X;    // FP32 [L, streams, H] all-layer residual capture (for K-Vector!)

  // Localized Patchscopes / SelfIE single-token RMS-matched residual patch hook
  // (inactive / nullptr during normal decode and CUDA graph capture).
  struct ResidualPatch {
    std::int32_t block_idx = -2;        // -2 = inactive; -1 = post-embed; 0..L-1 = post-layer
    std::int32_t block_end = -2;        // Inclusive end layer (-2 => same as block_idx)
    std::int32_t tok_slot = 0;          // token index in [0..T-1]
    const float* d_unit_vec = nullptr;  // [H] FP32 vector on GPU
    float scale = 1.0f;                 // scale multiplier (RMS-matched gain, additive eps, or ablation beta)
    float blend = 1.0f;                 // 1.0 = full replace; <1.0 = linear blend
    bool additive = false;              // true => exact additive perturbation X += scale * vec
    bool directional_ablate = false;    // true => project out positive dot(X[slot], vec) * scale * vec
  };
  ResidualPatch active_patch{};
  DeviceBuffer patch_vec_dev;           // FP32 [H] unit-RMS Patchscopes/SelfIE injection vector

  // On-demand Neuron Lens & R/S-lens trajectory capture (ALWAYS off during decode / CUDA graphs!).
  struct NeuronLayerCapture {
    std::int32_t layer = -1;
    bool is_qsa = false;
    bool is_moe = false;
    bool has_shared = false;
    std::vector<std::uint16_t> attn_act_bf16;
    std::vector<std::int32_t> moe_idx;
    std::vector<float> moe_wts;
    std::vector<std::uint16_t> moe_act_bf16;
    std::vector<std::uint16_t> mlp_act_bf16;
    float shared_gate_logit = 0.0f;
  };
  bool capture_neurons = false;
  std::int32_t capture_neuron_layer = -1;  // -1 => all 4 tap depths; >=0 => single layer
  std::vector<NeuronLayerCapture> neuron_captures;
  __nv_bfloat16* traj_layer_mix_dev = nullptr;  // transient [L, traj_stride_T, H] BF16
  std::int32_t traj_stride_T = 0;

  // Recurrent middle-block loop scratch & CUDA-graph-safe live bridge parameters.
  std::int32_t loop_gate_rank = 32;
  std::int64_t loop_gate_stride = 0;
  DeviceBuffer X_loop_entry;          // FP32 [max_T, streams, H] (anchor for ES bridge & loop adapter)
  DeviceBuffer loop_s_prev;           // FP32 [max_T, streams, H] (prior core pass exit for loop adapter)
  DeviceBuffer loop_s_ref;            // FP32 [max_T, streams, H] (pass-0 exit for LoopCD-Hidden ref=first)
  DeviceView loop_cat;                // Phase 7: BF16 [max_T, 2 * streams * H] (aliased in phase_arena!)
  DeviceView loop_mid;                // Phase 7: BF16 [max_T, max(entry_rank, mixer_rank)]
  DeviceView loop_delta;              // Phase 7: BF16 [max_T, streams * H]
  DeviceBuffer loop_beta_dev;         // FP32 [1]
  DeviceBuffer loop_gate_active_dev;  // int32 [1]
  DeviceBuffer loop_gate_params;      // FP32 [(loop_passes - 1) * loop_gate_stride]
  DeviceBuffer loop_gate_z;           // FP32 [max_T, loop_gate_rank]
  DeviceBuffer loop_moe_idx_p0;       // int32 [L, top_k] pass-0 expert routing snapshot
  DeviceBuffer loop_moe_idx_p1;       // int32 [L, top_k] pass-1 expert routing snapshot

  // Non-owning pointer to active runtime PEFT LoRA side-branch (nullptr when unloaded or merge mode).
  LoraRuntime* lora = nullptr;

  static ForwardWorkspace allocate(const ModelConfig& cfg, std::int32_t max_T, std::int32_t max_ctx,
                                   const DFlashWeights* dflash = nullptr,
                                   std::int32_t loop_passes = 1, std::int32_t loop_gate_rank = 32,
                                   const DmtpWeights* dmtp = nullptr,
                                   const LoopAdapterWeights* loop_adapter = nullptr);
};

// Prepares host inputs (tokens, positions, and optional PLE rows) into device buffers before running
// either `forward_body` directly or replaying a captured CUDA decode graph.
// When `async_ple == true` and `T <= 16`, dispatches the persistent 16-thread PLE gather in the
// background so it overlaps behind CUDA graph launch + Layer 0; caller MUST invoke
// `finish_step_inputs(w)` immediately after launching GPU work!
void prepare_step_inputs(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                         const std::int32_t* host_tokens, std::int32_t T, std::int32_t pos0,
                         cudaStream_t stream, bool async_ple = false);

// Helps finish and joins any in-flight async PLE gather launched by `prepare_step_inputs(..., true)`.
void finish_step_inputs(const Weights& w);

// Pure GPU body of a forward step (100% CUDA-graph capturable when `is_decode_graph == true`!).
// When `all_token_logits` is true, computes logits for all `T` tokens into `ws.logits [T, vocab]`
// (used by MTP speculative verification); otherwise computes only the last token into `ws.logits [0]`.
void forward_body(const Weights& w, ModelState& state, ForwardWorkspace& ws, std::int32_t T,
                  std::int32_t pos0_hint, bool is_decode_graph, bool all_token_logits,
                  cublasHandle_t cublas, cudaStream_t stream, const AuxStreamCtx* aux = nullptr);

// Convenience wrapper: prepare_step_inputs + forward_body.
void forward_step(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                  const std::int32_t* host_tokens, std::int32_t T, std::int32_t pos0,
                  cublasHandle_t cublas, cudaStream_t stream, const AuxStreamCtx* aux = nullptr);

// Runs one native MTP step given `prev_X` [1, streams, H] and `next_token` at `pos`, writing
// draft logits into `ws.logits` and returning the greedy next draft token id.
std::int32_t mtp_draft_one(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                           const float* prev_X_dev, std::int32_t next_token, std::int32_t pos,
                           cublasHandle_t cublas, cudaStream_t stream);

}  // namespace qwunner::model
