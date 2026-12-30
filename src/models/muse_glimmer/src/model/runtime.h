#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels/attn/attn.h"
#include "kernels/attn/selective_attn.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "kernels/quant/quant.h"
#include "kernels/quant/w4a8_mma.h"
#include "mask/config.h"
#include "model/lora.h"
#include "model/tap_stream.h"
#include "model/weights.h"
#include "text/image_processor.h"

namespace mask {

// Live residual steering vector for Affect Lab & Xenobrane Sculpting (0% overhead when inactive).
struct SteeringSpec {
  std::string slug;
  std::string label;
  std::string opposite = "Opposite";
  std::string description;
  float snr = 0.0f;
  float strength = 0.0f;
  int layer_start = 18;  // 0..51
  int layer_end = 36;
  bool rms_distributed = false;
  bool directional_ablate = false;  // When true: strip positive projection along unit-L2 vector via ablate_beta
  float ablate_beta = 0.0f;         // Orthogonal projection removal factor (0 = derive from -strength)
  std::vector<float> vector;        // [H=6656] unit-RMS direction (re-normalized to unit-L2 for ablation)
};

// Single-token RMS-matched (SelfIE) or exact additive (Jacobian JVP) residual injection.
struct ResidualPatch {
  int block_idx = 10;                  // Inject right AFTER this layer (-1 = right after embed, before layer 0)
  int tok_slot = 0;                    // Token index [0..T-1]
  const float* d_unit_vec = nullptr;   // [H=6656] FP32 vector on GPU
  float scale = 1.0f;                  // RMS multiplier (additive=false) or exact eps (additive=true)
  float blend = 1.0f;                  // 1.0 = full replace; <1.0 = linear blend (ignored if additive=true)
  bool additive = false;               // When true: h[tok_slot] += scale * d_unit_vec
};

// Optional external tap sink (used by Autobrane to bridge shared autobrane::TapStreamer without header coupling).
struct ExternalTapSink {
  std::function<bool()> has_listener;
  std::function<void(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                     std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                     std::uint16_t spec_width, std::uint32_t meta_packed)>
      emit_device;
  std::function<void(TapPhase phase, std::int32_t pos, std::span<const std::int32_t> tokens)>
      emit_tokens;
  std::function<void(TapPhase phase, std::int32_t token_id, std::int32_t pos,
                     float entropy_nats, float top1_prob, float top2_margin,
                     float varentropy, float eff_temp, float selected_prob,
                     std::uint32_t flags)>
      emit_logits;
  std::function<void(std::int32_t pos)> emit_idle;

  explicit operator bool() const noexcept { return static_cast<bool>(emit_device); }
};

struct PeakDecodeResult {
  std::vector<std::int32_t> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool reused_prefix = false;
};

// Counterfactual branch-and-steer options for Xenobrane concept sculpting:
// Prefills tokens [0..N-2] cleanly under `base_specs` (optionally suppressing duplicate prefill ITAP),
// injects `branch_specs` at the paused branch token N-1, and either holds (`impulse_only=false`)
// or releases (`impulse_only=true`) them for the forked continuation.
struct BranchSteerOptions {
  std::vector<SteeringSpec> base_specs;
  std::vector<SteeringSpec> branch_specs;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
};

enum class TapPoolMode {
  Last,       // Single last token
  Mean,       // All-token mean-pool across all T tokens
  MeanNoBos,  // All-token mean-pool skipping token 0 (BOS) when T > 1
};

struct RuntimeOptions {
  int device_id = -1;  // -1 = auto-select GPU with largest free VRAM
  std::size_t max_ctx = 131072;
  KvCacheMode kv_mode = KvCacheMode::Q4_GS32_ZPF16;
  bool selective_cold_on_host = false;  // Auto-set for SELECTIVE_Q3 when max_ctx >= 262144
  int selective_j = 64;
  int selective_p = 32;
  int selective_eta = 1;
  bool selective_cert = false;
  bool embed_on_cpu = true;
  bool load_vision = true;
  bool load_assistant = true;
  bool use_dflash2 = true;
  bool int8_act_sim = false;

  // High-throughput W4A8 / Graph / Tree / Lookup engine options (all enabled by default!)
  bool use_cuda_graphs = true;
  bool use_draft_tree = true;
  int tree_nodes = 15;
  bool use_copy_lookup = true;
  int lookup_max = 112;
  int lookup_min_match = 3;
  int lookup_strong_match = 12;
  int lookup_strong_level = 3;
  int lookup_ramp = 2;
  bool target_act16 = false;   // false = W4A8 int8 (Meta INT4w/INT8a QAT); true = 2-plane int16
  bool drafter_act16 = true;   // true = 2-plane int16 (matches DFlash2 FP16 activations)

  std::string tap_socket;        // Optional AF_UNIX SOCK_DGRAM path for ITAP/ITOK
  std::vector<int> tap_layers;   // Default 8-layer full-model cortical stack: {5,12,18,25,31,38,44,51}
};

struct GenerateStats {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int dflash_drafted = 0;
  int dflash_accepted = 0;
  int dflash_steps = 0;
  int lookup_drafted = 0;
  int lookup_accepted = 0;
  int tree_steps = 0;
  std::vector<std::int32_t> generated_ids;
};

struct DecisionQuestionTokens {
  std::vector<std::int32_t> suffix_tokens;
  std::vector<std::vector<std::int32_t>> option_token_ids;
};

struct DecisionQuestionResult {
  std::vector<float> option_logits;
  double full_logsumexp = 0.0;
  int suffix_tokens = 0;
};

struct DecisionBatchResult {
  std::vector<DecisionQuestionResult> questions;
  int prefix_tokens = 0;
  int reused_prefix_tokens = 0;
  double prefix_ms = 0.0;
  double questions_ms = 0.0;
  bool cancelled = false;
};

// Full C++20/CUDA inference engine for Meta Muse Glimmer 1.5 (30B dense multimodal):
//   - Direct stock safetensors (INT4 fractional_q4 W4A8 MMA / NVFP4 / BF16) — zero offline conversion
//   - 52-layer iRoPE Gated Attention (16:1 GQA Shared-KV Split-KV Tensor Core, Q4/FP8/BF16 1M KV)
//   - Native DFlash2 block-16 drafter with Draft-Lattice Tree Verification + Adaptive Copy Lookup
//   - CUDA Graph capture & replay with device-side StepState / TreeState indirection
//   - Full ViT-G/14 (50-layer) Perception Vision Encoder
//   - Mechanistic interpretability (4-depth ITAP/ITOK, Xenobrane taps, trajectories, live steering)
class MaskRuntime {
 public:
  MaskRuntime(const CheckpointManifest& manifest, const RuntimeOptions& opts);
  ~MaskRuntime();

  MaskRuntime(const MaskRuntime&) = delete;
  MaskRuntime& operator=(const MaskRuntime&) = delete;

  void reset_state();
  int seq_len() const noexcept { return seq_len_; }
  std::size_t kv_capacity() const noexcept { return global_kv_cap_; }
  std::size_t max_ctx() const noexcept { return opts_.max_ctx; }
  KvCacheMode kv_mode() const noexcept { return opts_.kv_mode; }
  int device_id() const noexcept { return device_id_; }
  bool has_vision() const noexcept { return weights_.vision().loaded; }
  bool has_dflash2() const noexcept { return weights_.dflash2().loaded && opts_.use_dflash2; }
  bool is_w4a8_fast() const noexcept { return weights_.w4a8_packed(); }
  const ModelConfig& config() const noexcept { return manifest_.config; }
  const ModelWeights& weights() const noexcept { return weights_; }
  const std::vector<int>& tap_layers() const noexcept { return tap_layers_; }
  float last_token_logprob() const noexcept { return last_token_logprob_; }
  bool has_last_token_logprob() const noexcept { return has_last_token_logprob_; }

  // Encode a preprocessed image via the 50-layer ViT-G/14 + adapter + projection + perception_emb_norm.
  std::vector<std::uint16_t> encode_image(const text::ProcessedImage& img);

  // Prefill prompt tokens (with optional pre-encoded image embeddings matching `<|patch|>` tokens).
  void prefill_tokens(const std::vector<std::int32_t>& tokens,
                      const std::vector<std::vector<std::uint16_t>>& image_embeds = {},
                      const std::atomic<bool>* cancel_flag = nullptr);

  // Generate tokens via callback `on_token(token_id, in_thinking_hint) -> continue`.
  // Automatically uses W4A8 MMA + CUDA graphs + DFlash2 + Draft Tree + Copy Lookup when enabled.
  GenerateStats generate_stream(
      const std::vector<std::int32_t>& prompt_tokens,
      const std::vector<std::vector<std::uint16_t>>& image_embeds,
      int max_new_tokens,
      const kernels::SamplingParams& sampling,
      const std::vector<std::int32_t>& stop_tokens,
      const std::function<bool(std::int32_t token_id, bool& in_thinking)>& on_token,
      const std::atomic<bool>* cancel_flag = nullptr,
      const BranchSteerOptions* branch_steer = nullptr);

  // Patchscopes / SelfIE live residual peak concept decoder:
  // Injects `residual_vec` [H=6656] (RMS-matched) at `placeholder_id` after `inject_block`
  // inside a cached few-shot prefix, then greedily decodes `max_new_tokens` concept tokens.
  PeakDecodeResult decode_patchscope(
      const std::vector<std::int32_t>& prefix_ids,
      std::int32_t placeholder_id,
      const std::vector<std::int32_t>& suffix_ids,
      const std::vector<float>& residual_vec,
      int inject_block = 10,
      int max_new_tokens = 10,
      float patch_scale = 1.0f,
      float patch_blend = 1.0f,
      std::int32_t eos_id = 200001,
      std::int32_t eot_id = 200009,
      std::int32_t newline_id = -1);

  // Zero-output-token calibrated decision scoring with shared-prefix KV reuse.
  DecisionBatchResult eval_decisions(const std::vector<std::int32_t>& prefix_tokens,
                                     const std::vector<DecisionQuestionTokens>& questions,
                                     const std::atomic<bool>* cancel_flag = nullptr);

  // Extract pooled FP32 residual activations [blocks.size(), H] for /v1/xenobrane/extract.
  std::vector<std::vector<float>> extract_taps(const std::vector<std::int32_t>& tokens,
                                               const std::vector<int>& blocks,
                                               TapPoolMode pool);

  // Extract full [layers.size(), T, H] BF16 trajectory for /v1/state/extract_trajectory.
  std::vector<std::uint16_t> extract_trajectory(const std::vector<std::int32_t>& tokens,
                                                const std::vector<int>& layers);

  // Extract contrastive unit-RMS steering direction & SNR from positive vs negative prompts.
  SteeringSpec extract_steering_contrast(const std::vector<std::vector<std::int32_t>>& pos_prompts,
                                         const std::vector<std::vector<std::int32_t>>& neg_prompts,
                                         int layer_idx, const std::string& slug,
                                         const std::string& label);

  // Live Affect Lab steering controls (thread-safe across requests).
  void set_steering(const std::vector<SteeringSpec>& specs);
  std::vector<SteeringSpec> get_steering() const;
  void clear_steering();

  // Lexotomy per-token logit biases (zero overhead when empty).
  void set_lexotomy(const std::vector<std::int32_t>& token_ids, const std::vector<float>& biases);

  // Runtime PEFT LoRA controls (CUDA-graph safe scale updates; zero overhead when unloaded).
  LoraInfo set_lora(const std::filesystem::path& path, float scale);
  LoraInfo set_lora_scale(float scale);
  LoraInfo clear_lora();
  LoraInfo lora_info() const;

  // Per-request speculative decoding toggle.
  void set_use_dflash2(bool enabled) noexcept { opts_.use_dflash2 = enabled; }

  // Attach/detach external tap streamer callbacks (e.g. Autobrane shared TapStreamer).
  void set_external_tap_sink(ExternalTapSink sink) { ext_tap_sink_ = std::move(sink); }

  // Exact teacher-forced mean NLL (nats/token) over `tokens[0..N-1]`.
  double eval_nll(const std::vector<std::int32_t>& tokens);

  // Project FP32 residual vectors [n_vecs, H] through optional final_norm + lm_head (+ optional softcap).
  std::vector<float> project_residuals_to_logits(const float* h_f32, int n_vecs,
                                                 bool apply_final_norm = true,
                                                 bool apply_softcap = true);

  // Run forward pass with an exact additive perturbation `eps * delta_vec` injected at `tok_pos`
  // after `inject_after_layer` (-1 = after embed), capturing all-position FP32 residuals at
  // `dst_layer` and/or final logits at `tok_pos` (or last token if `logits_at_last` is true).
  void extract_perturbed_layer(const std::vector<std::int32_t>& tokens,
                               int inject_after_layer, int dst_layer, int tok_pos,
                               const std::vector<float>& delta_vec, float eps,
                               bool capture_dst_all_pos, bool capture_last_logits,
                               std::vector<float>* out_dst_all_f32,
                               std::vector<float>* out_logits_f32);

  // Last recorded telemetry helpers
  bool has_active_lexotomy() const noexcept { return !lexotomy_biases_.empty(); }
  int active_steering_count() const noexcept;

 private:
  enum class HeadMode : std::uint8_t { None = 0, Last = 1, All = 2 };

  void allocate_workspace_and_kv();
  void free_workspace_and_kv();
  void destroy_graph_caches();
  void ensure_global_kv_capacity(std::size_t needed_tokens);
  void ensure_kv_expand_buffers(std::size_t needed_tokens);

  // SWA + DFlash2 ring-buffer prefix-cache snapshot / restore (Strata multi-turn history pages!)
  void snapshot_ring_window(int from_pos, int to_pos, bool include_dflash);
  bool restore_ring_window(int target_pos, bool need_dflash);

  kernels::KvLayerView make_target_kv_view(int layer_idx) const;

  // Legacy BF16 embedding & forward helpers (used for NVFP4 / BF16 checkpoints)
  void build_input_embeddings(const std::int32_t* tokens, int T,
                              const std::uint16_t* const* patch_embeds_per_pos,
                              __nv_bfloat16* out_dev, bool apply_embed_norm);
  void forward_target_legacy(const __nv_bfloat16* inputs_dev, int T, int pos0,
                             bool compute_logits, int logit_offset,
                             bool capture_dflash_ctx,
                             int stop_after_layer = -1,
                             const std::vector<int>* tap_capture_layers = nullptr,
                             std::vector<std::vector<std::uint16_t>>* tap_out_bf16 = nullptr,
                             bool emit_live_taps = false,
                             const ResidualPatch* patch = nullptr);

  // Fast W4A8 + CUDA-Graph target forward & draft-tree helpers
  void prepare_w4a8_embeddings(const std::int32_t* tokens, int T,
                               const std::uint16_t* const* patch_embeds_per_pos,
                               bool apply_embed_norm, bool& embed_in_graph,
                               float* dst_f32, kernels::StepState& h_step,
                               kernels::StepState* d_step);
  void record_target_w4a8_ops(int T, HeadMode head_mode, bool tree, bool want_argmax,
                              bool capture_dflash_ctx, bool embed_in_graph,
                              int attn_n_slice, bool use_kv_expand, int kv_expand_total,
                              int stop_after_layer,
                              const std::vector<int>* tap_capture_layers,
                              std::vector<std::vector<std::uint16_t>>* tap_out_bf16,
                              bool emit_live_taps,
                              const ResidualPatch* patch = nullptr);
  void forward_target_w4a8(const std::int32_t* tokens, int T, int pos0,
                           const std::uint16_t* const* patch_embeds_per_pos,
                           HeadMode head_mode, bool want_argmax, bool capture_dflash_ctx,
                           std::int32_t* out_argmax_tok = nullptr,
                           int stop_after_layer = -1,
                           const std::vector<int>* tap_capture_layers = nullptr,
                           std::vector<std::vector<std::uint16_t>>* tap_out_bf16 = nullptr,
                           bool emit_live_taps = false,
                           const ResidualPatch* patch = nullptr,
                           bool skip_logit_d2h = false);
  void forward_target_tree_w4a8(const std::int32_t* tokens, const std::uint8_t* parent, int T,
                                int pos0, std::int32_t* out_argmax_tok, bool emit_live_taps);
  void commit_target_tree_w4a8(const std::uint32_t* keep, int n_keep);
  void refresh_tree_commit_descs();

  // Single-Graph Full Speculative Round (append ctx + joint-KV DFlash2 + GPU tree + target verify + commit!)
  void record_single_graph_spec_round(int attn_n_slice, bool emit_live_taps);
  void launch_single_graph_spec_round(int ctx_bucket, bool emit_live_taps);

  // Unified target dispatch for prefill / eval_decisions / extract_* / Patchscopes
  void forward_target_tokens(const std::int32_t* tokens, int T, int pos0,
                             const std::uint16_t* const* patch_embeds_per_pos,
                             bool compute_logits, int logit_offset,
                             bool capture_dflash_ctx,
                             int stop_after_layer = -1,
                             const std::vector<int>* tap_capture_layers = nullptr,
                             std::vector<std::vector<std::uint16_t>>* tap_out_bf16 = nullptr,
                             bool emit_live_taps = false,
                             const ResidualPatch* patch = nullptr);

  // DFlash2 helpers (dispatches W4A8/Graph fast path or legacy path)
  void dflash2_inject_context(int T, int pos0);
  kernels::DFlash2WalkResult dflash2_draft_block(std::int32_t anchor_token, int pos0,
                                                 float temperature, bool greedy,
                                                 std::mt19937_64& rng);

  CheckpointManifest manifest_;
  RuntimeOptions opts_;
  int device_id_ = 0;
  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;

  ModelWeights weights_;
  std::unique_ptr<TapStreamer> tap_streamer_;
  std::vector<int> tap_layers_;

  int seq_len_ = 0;
  int saved_prompt_len_ = 0;  // Prompt positions snapshotted into ring_pages_
  std::vector<std::int32_t> cached_tokens_;

  // Host-RAM 2048-token pages of SWA + DFlash2 KV rings for lossless multi-turn prefix reuse!
  struct RingPage {
    std::vector<std::uint8_t> swa_kv;  // [2048 rows] across 39 SWA layers (K + V)
    std::vector<std::uint8_t> df_kv;   // [2048 rows] across 5 DFlash2 layers (K + V)
    bool has_df = false;
  };
  std::vector<RingPage> ring_pages_;

  // Sliding-window KV (39 layers x (sliding_window + 256) x BF16)
  int swa_cap_ = 2304;
  std::vector<void*> swa_k_;
  std::vector<void*> swa_v_;

  // Global full-attention KV (13 layers x global_kv_cap_ x opts_.kv_mode)
  std::size_t global_kv_cap_ = 0;
  std::vector<void*> global_k_;
  std::vector<void*> global_v_;
  // Selective Attention v2 global KV caches (used when opts_.kv_mode == KvCacheMode::SELECTIVE_Q3)
  std::vector<autobrane::kernels::SelectiveKvCache> global_selective_kv_;
  __nv_bfloat16* d_sel_q_ = nullptr;
  __nv_bfloat16* d_sel_k_ = nullptr;
  __nv_bfloat16* d_sel_v_ = nullptr;
  __nv_bfloat16* d_sel_out_ = nullptr;

  // Optional lazy BF16 expansion scratch for wide global Q4/FP8 prefill (up to 32K tokens)
  std::size_t kv_expand_cap_ = 0;
  __nv_bfloat16* d_kv_expand_k_ = nullptr;
  __nv_bfloat16* d_kv_expand_v_ = nullptr;

  // Draft-tree temporary node KV buffers (52 layers x kMaxTreeNodes x layer head format)
  std::vector<void*> node_k_;
  std::vector<void*> node_v_;
  kernels::TreeCommitLayerDesc* d_tree_commit_descs_ = nullptr;
  kernels::GpuRowTopK* d_gpu_topk_ = nullptr;
  kernels::GpuRowTopK* h_gpu_topk_ = nullptr;  // Pinned host staging [max_head_tok_]

  // DFlash2 5-layer sliding-window KV cache (2048 x 8 KV heads x 128 BF16) + active block KV
  std::vector<__nv_bfloat16*> df_k_cache_;
  std::vector<__nv_bfloat16*> df_v_cache_;
  __nv_bfloat16* d_df_blk_k_ = nullptr;
  __nv_bfloat16* d_df_blk_v_ = nullptr;

  // Reusable workspace dimensions
  int max_chunk_ = 256;
  int max_head_tok_ = 16;
  kernels::QuantWorkspace qws_{};

  // Legacy BF16 buffers (only allocated when !w4a8_packed_ or needed by extract/live_taps)
  __nv_bfloat16* d_h_ = nullptr;
  __nv_bfloat16* d_norm_ = nullptr;
  __nv_bfloat16* d_q_ = nullptr;
  __nv_bfloat16* d_k_ = nullptr;
  __nv_bfloat16* d_v_ = nullptr;
  __nv_bfloat16* d_attn_gate_ = nullptr;
  __nv_bfloat16* d_attn_out_ = nullptr;
  __nv_bfloat16* d_delta_ = nullptr;
  __nv_bfloat16* d_mlp_gate_ = nullptr;
  __nv_bfloat16* d_mlp_up_ = nullptr;
  __nv_bfloat16* d_live_taps_ = nullptr;
  std::int32_t* d_tok_ids_ = nullptr;
  float* d_logits_ = nullptr;
  std::vector<float> h_logits_;
  std::vector<__nv_bfloat16> h_embed_staging_;

  // W4A8 + Graph target buffers
  kernels::StepState* d_step_ = nullptr;
  kernels::StepState h_step_{};
  kernels::TreeState* d_tree_ = nullptr;
  kernels::TreeState h_tree_{};
  kernels::SpecRoundState* d_round_state_ = nullptr;
  kernels::SpecRoundState* h_round_state_ = nullptr;  // Pinned host copy for single-graph D2H!
  float* d_rope_freq_ = nullptr;
  kernels::ActQuantBufs act_{};
  std::int32_t* d_ffn_gsum_ = nullptr;  // Separate [max_chunk_, FFN/256] gsum for 128-SM 1-sync coop SwiGLU
  float* d_vec_wide_ = nullptr;
  float* d_x_ = nullptr;
  float* d_f_ = nullptr;
  float* d_hidden_f32_ = nullptr;
  float* d_attn_out_f32_ = nullptr;
  float* d_attn_part_ = nullptr;
  float* d_y_qkvg_ = nullptr;
  float* d_y_o_ = nullptr;
  float* d_y_gu_ = nullptr;
  float* d_y_dn_ = nullptr;
  float* d_y_head_ = nullptr;
  float* d_swiglu_peaks_ = nullptr;
  kernels::HeadHit* d_head_pool_ = nullptr;
  float* d_taps_f32_ = nullptr;
  float* h_embed_f32_ = nullptr;  // Pinned host staging [max_chunk_, H]
  std::vector<float> h_mask_embed_f32_;  // Cached un-normed MASK token embedding for DFlash2!

  // DFlash2 scratch buffers (shared legacy + W4A8)
  __nv_bfloat16* d_df_capture_ = nullptr;
  __nv_bfloat16* d_df_ctx_ = nullptr;
  __nv_bfloat16* d_df_h_ = nullptr;
  __nv_bfloat16* d_df_conv_ = nullptr;
  __nv_bfloat16* d_df_conv_proj_ = nullptr;
  __nv_bfloat16* d_df_gate_ = nullptr;
  std::int32_t* d_df_cand_ids_ = nullptr;
  float* d_df_unary_ = nullptr;
  float* d_df_lattice_ = nullptr;

  // W4A8 DFlash2 buffers
  kernels::StepState* d_df_step_ = nullptr;
  kernels::StepState h_df_step_{};
  kernels::StepState* d_df_ctx_step_ = nullptr;
  float* d_df_rope_freq_ = nullptr;
  kernels::ActQuantBufs df_act_{};
  kernels::ActQuantBufs df_ctx_act_{};  // Separate quantized ctx buffer for joint_kv!
  float* d_df_wide_ = nullptr;
  float* d_df_x_ = nullptr;
  float* d_df_f_ = nullptr;
  float* d_df_hbuf_a_ = nullptr;
  float* d_df_hbuf_b_ = nullptr;
  float* d_df_hidden_ = nullptr;
  float* d_df_dyn_a_ = nullptr;
  float* d_df_dyn_f_ = nullptr;
  float* d_df_attn_out_ = nullptr;
  float* d_df_attn_part_ = nullptr;
  float* d_df_y_fc_ = nullptr;
  float* d_df_y_q_ = nullptr;
  float* d_df_y_ctx_kv_ = nullptr;
  float* d_df_y_blk_kv_ = nullptr;
  float* d_df_y_o_ = nullptr;
  float* d_df_y_gu_ = nullptr;
  float* d_df_y_dn_ = nullptr;
  float* d_df_gate_f32_ = nullptr;

  // Captured CUDA graphs
  std::unordered_map<std::uint64_t, cudaGraphExec_t> target_graphs_;
  std::unordered_map<std::uint64_t, cudaGraphExec_t> dflash_graphs_;
  std::unordered_map<std::uint64_t, cudaGraphExec_t> round_graphs_;

  // Active steering specs + GPU vector copies + directional ablation + Patchscopes/SelfIE
  static constexpr int kMaxAblate = 16;
  std::vector<SteeringSpec> steering_specs_;
  std::vector<float*> d_steering_vecs_;
  float* d_ablate_vecs_ = nullptr;        // [kMaxAblate * H] FP32 unit-L2 directions
  float* d_ablate_betas_ = nullptr;       // [kMaxAblate] FP32 projection factors (>0)
  std::vector<std::uint32_t> ablate_layer_mask_;
  int active_ablate_count_ = 0;
  float* d_patch_vec_ = nullptr;          // [H] FP32 unit-RMS Patchscopes/SelfIE or JVP injection vector
  bool suppress_taps_ = false;            // Suppress live ITAP/ITOK during internal SelfIE / branch prefill
  bool suspend_steering_ = false;         // Suppress steering/ablation during internal SelfIE probes
  bool selfie_prefix_cached_ = false;     // True when cached_tokens_ holds a clean un-steered SelfIE prefix

  // Active runtime PEFT LoRA side-branch (nullptr when unloaded)
  std::unique_ptr<MaskLoraRuntime> lora_;

  // External Autobrane tap sink & sparse Lexotomy logit biases
  ExternalTapSink ext_tap_sink_;
  std::vector<std::pair<std::int32_t, float>> lexotomy_biases_;
  float last_token_logprob_ = 0.0f;
  bool has_last_token_logprob_ = false;

  bool taps_have_listener() const noexcept;
  void taps_emit_device(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                        std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                        std::uint16_t spec_width, std::uint32_t meta_packed) noexcept;
  void taps_emit_tokens(TapPhase phase, std::int32_t pos,
                        std::span<const std::int32_t> tokens) noexcept;
  void taps_emit_logits_from_host(TapPhase phase, std::int32_t token_id, std::int32_t pos,
                                  const float* logits, int vocab_size, float eff_temp,
                                  bool in_thinking) noexcept;
  void taps_emit_idle(std::int32_t pos) noexcept;
  void apply_lexotomy_host(float* logits_row, int vocab_size) const noexcept;
};

}  // namespace mask
