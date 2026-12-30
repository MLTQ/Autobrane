#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "cache/cpu_expert_avx2.h"
#include "cache/expert_cache.h"
#include "cache/kv_arena.h"
#include "cache/peer_pool.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/head/mtp_fast.h"
#include "kernels/moe/moe_grouped_i8.h"
#include "lechaton/config.h"
#include "model/spec_policy.h"
#include "model/spine_weights.h"
#include "model/tap_stream.h"

namespace lechaton {

// Live 3-Stream Wide Residual steering vector for Affect Lab (0% overhead when inactive!)
struct SteeringSpec {
  std::string slug;
  std::string label;
  std::string opposite = "Opposite";
  std::string description;
  float snr = 0.0f;
  float strength = 0.0f;
  int layer_start = 16;          // 0..39 (40 fused blocks)
  int layer_end = 28;
  std::uint32_t stream_mask = 0x7u;  // 3-stream Wide Residual bitmask (S0=1, S1=2, S2=4)
  bool rms_distributed = false;
  bool directional_ablate = false;   // When true: strip positive projection along unit-L2 vector via ablate_beta
  float ablate_beta = 0.0f;          // Orthogonal projection removal factor (0 = derive from -strength)
  std::vector<float> vector;         // [H] (3072) unit-RMS direction (or unit-L2 when directional_ablate)
};

enum class TapPoolMode {
  Last,        // Single last token (legacy default when omitted)
  Mean,        // All-token mean-pool across all T tokens (matches DeepSeek/Qwen4/LFM3/Braid)
  MeanNoBos,   // All-token mean-pool skipping token 0 (BOS) when T > 1
};

enum class TapReadoutMode {
  Final,        // sigmoid(wide_readout_logit) — matches live ITAP taps
  NextBlock,    // Next block's attention reader weights (wide_readout_logit at final block)
  MeanStreams,  // Uniform 1/num_res average across the 3 wide residual streams
};

struct RuntimeOptions {
  int primary_device = -1;   // -1 = auto-select largest VRAM GPU
  int sidecar_device = -1;   // Optional peer GPU for L1B spin-mailbox routed experts (e.g. sidecar GPU)
  std::size_t max_ctx = 1048576;
  bool spine_fp8 = true;     // Online MXFP8 1x32 spine weights
  bool spine_int8 = false;   // Online S8_K INT8 1x64 spine weights (dp4a decode + m16n8k32 TC prefill)
  bool gdp_fp8 = false;      // Optional: online-quantize GDP wqkv_gate & wo (-1.7 GiB VRAM)
  bool lm_head_fp8 = false;  // Optional: online-quantize LM head (-0.73 GiB VRAM, 2x faster!)
  bool fp8_kv = true;
  bool embed_on_cpu = true;
  bool use_mtp = true;
  bool spec_mtp = true;      // Lossless Fast Partial-MTP + SuffixDrafter + Spec2 speculative decode
  int mtp_steps = 5;         // Max speculative draft depth (1..6; Spec2 adapts per step!)
  int mtp_hot_experts = -1;  // Pinned Hot-K MTP experts (-1 = auto: 512 on >=20GiB else 64, 0 = shared)
  int mtp_window = 8192;     // Bounded power-of-2 symmetric-INT8 NoPE MQA ring (4 MiB @ 8K)
  int cpu_experts_mode = -1; // -1 = auto (calibrated vs PCIe + L1 fraction < 0.35), 0 = off, 1 = on
  bool fast_prefill = true;  // Layer-major multi-chunk TC prefill (`prefill_super`) for N >= 16
  int prefill_chunk = 256;   // Chunk size C inside prefill_super (auto-clamped to VRAM)
  bool use_o_direct = true;
  int io_threads = 8;
  float sticky_bias = 0.0f;  // Optional cache-aware routing nudge (0.0 = 100% exact stock routing)
  std::string tap_socket;    // Optional AF_UNIX SOCK_DGRAM path for ITAP/ITOK live telemetry
  std::vector<int> tap_blocks;  // Optional live ITAP block indices (empty => 8-layer full-model default)
  std::size_t vram_guard_bytes = 1536ULL * 1024 * 1024;   // Keep >= 1.5 GiB display VRAM free
  std::size_t ram_guard_bytes = 10ULL * 1024 * 1024 * 1024;  // Keep >= 10 GiB host RAM free
  std::size_t l1_vram_override_bytes = 0;  // 0 = auto from cudaMemGetInfo - guard
  std::size_t l2_ram_override_bytes = 0;   // 0 = auto from /proc/meminfo - guard
};

struct GenerateStats {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int mtp_drafted = 0;
  int mtp_accepted = 0;
  int look_drafted = 0;
  int look_accepted = 0;
  int spec_cycles = 0;
  ExpertCacheStats cache_stats{};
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

// Single-token RMS-matched (SelfIE) or exact readout-calibrated additive (Jacobian JVP)
// 3-stream Wide Residual injection.
struct ResidualPatch {
  int block_idx = 2;                 // Inject right AFTER this block (-1 = right after embed init, before block 0)
  int tok_slot = 0;                  // Token index in TB [0..TB-1]
  const float* d_unit_vec = nullptr; // [H] FP32 vector on GPU
  float scale = 1.0f;                // Scale multiplier relative to stream RMS (additive=false) or exact eps (additive=true)
  float blend = 1.0f;                // 1.0 = full replace; <1.0 = linear blend (ignored when additive=true)
  bool additive = false;             // When true: streams[tok_slot, s, :] += (scale / sum_w) * d_unit_vec
};

// Optional external tap sink (bridges shared autobrane::TapStreamer without header coupling).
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

// Counterfactual branch-and-steer hook for live Xenobrane concept sculpting:
struct BranchSteerOptions {
  std::vector<SteeringSpec> base_specs;
  std::vector<SteeringSpec> branch_specs;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
};

// Full C++20/CUDA inference engine for Mistral 5 ("NemoChonk"):
//   - 3-stream Wide Residual (fused write+read+RMSNorm) + 32 GDP (Gram-coupled B=8 prefill,
//     zero-history read-only verify + single-launch commit) + 8 DSA Sparse MQA (TC prefill +
//     3-pass radix top-K + CUDA VMM elastic KV) + 28 Shortcut Latent MoE (dp4a X16 decode,
//     m16n8k32 INT8 TC grouped prefill, dual-stream overlap, optional AVX2 CPU & L1B peer GPU)
//   - Fast Partial-MTP (Hot-64 pinned experts + 2-bit L2-resident proxy draft head + bounded
//     symmetric-INT8 NoPE MQA ring + ping-pong CUDA graphs + adaptive Spec2 & SuffixDrafter)
class NemoChonkRuntime {
 public:
  NemoChonkRuntime(const CheckpointManifest& manifest, const RuntimeOptions& opts);
  ~NemoChonkRuntime();

  NemoChonkRuntime(const NemoChonkRuntime&) = delete;
  NemoChonkRuntime& operator=(const NemoChonkRuntime&) = delete;

  void reset_state();
  int seq_len() const noexcept { return seq_len_; }
  std::size_t kv_capacity() const noexcept { return kv_cap_; }
  const ModelConfig& config() const noexcept { return manifest_.config; }
  const SpineWeights& spine() const noexcept { return spine_; }
  const Mxfp4ExpertCache& cache() const noexcept { return *cache_; }
  bool peer_active() const noexcept { return peer_pool_.active(); }
  int peer_loaded_experts() const noexcept { return peer_pool_.loaded_experts(); }
  std::size_t peer_vram_bytes() const noexcept { return peer_pool_.peer_vram_bytes(); }
  int primary_device() const noexcept { return opts_.primary_device; }
  bool vmm_kv_active() const noexcept { return kv_arena_.active(); }
  bool cpu_offload_active() const noexcept { return cpu_offload_enabled_; }
  bool spec_mtp_enabled() const noexcept { return opts_.spec_mtp; }
  void set_spec_mtp(bool enabled) noexcept { opts_.spec_mtp = enabled; }
  float last_token_logprob() const noexcept { return last_token_logprob_; }
  bool has_last_token_logprob() const noexcept { return has_last_token_logprob_; }

  // Lexotomy per-token logit biases (zero overhead when empty).
  void set_lexotomy(const std::vector<std::int32_t>& token_ids, const std::vector<float>& biases);

  // Attach/detach external tap streamer callbacks (e.g. Autobrane shared TapStreamer).
  void set_external_tap_sink(ExternalTapSink sink) { ext_tap_sink_ = std::move(sink); }

  // Exact teacher-forced mean NLL (nats/token) over `tokens[0..N-1]`.
  double eval_nll(const std::vector<std::int32_t>& tokens);

  // Project FP32 residual vectors [n_vecs, H] through optional final_norm + lm_head -> [n_vecs, V] FP32.
  std::vector<float> project_residuals_to_logits(const float* h_f32, int n_vecs,
                                                 bool apply_final_norm = true);

  // Run forward pass with exact readout-calibrated additive perturbation `eps * delta_vec` at `tok_pos`
  // after `inject_after_block` (-1 = after embed init), capturing all-position FP32 residuals at
  // `dst_block` and/or final logits at the last token.
  void extract_perturbed_block(const std::vector<std::int32_t>& tokens,
                               int inject_after_block, int dst_block, int tok_pos,
                               const std::vector<float>& delta_vec, float eps,
                               bool capture_dst_all_pos, bool capture_last_logits,
                               std::vector<float>* out_dst_all_f32,
                               std::vector<float>* out_logits_f32);

  // Forward a single token at `seq_len_`, advancing state by 1.
  void forward_one_token(
      std::int32_t token_id, float* host_logits_out, std::int32_t* host_argmax_out = nullptr);

  // Forward a batch of TB in [1..8] tokens at `seq_len_ .. seq_len_ + TB - 1`.
  struct BatchTapCapture {
    const std::vector<int>* blocks = nullptr;  // Requested block indices (each 0..num_blocks-1)
    TapReadoutMode readout = TapReadoutMode::Final;
    int stop_after_block = -1;                 // Early-exit block loop after this block (-1 = all)
    float* accum_buf = nullptr;                // Accumulation mode: sums [tok_start, tok_end) into [L, H] FP32
    int tok_start = 0;
    int tok_end = 0;
    __nv_bfloat16* traj_buf = nullptr;         // Trajectory mode: writes all TB tokens into [L, T_total, H] BF16
    int traj_base_pos = 0;
    int traj_total_tokens = 0;
  };

  void forward_batch_tokens(
      const std::int32_t* token_ids, int TB,
      float* host_logits_out, std::int32_t* host_argmax_out,
      bool verify_ro_gdp = false, bool last_token_logits_only = false,
      int capture_extract_block = -1, bool capture_extract_all_taps = false,
      const BatchTapCapture* tap_cap = nullptr,
      const ResidualPatch* patch = nullptr);

  // Prefill a prompt of `prompt_ids`, populating logits for the last token.
  void prefill(const std::vector<std::int32_t>& prompt_ids, float* host_last_logits);

  // Live Affect Lab 3-stream Wide Residual steering (hot-swapped in <0.1 ms, 0% overhead when off)
  void set_steering(const std::vector<SteeringSpec>& specs);
  int active_steering_count() const noexcept { return active_steering_count_; }

  std::vector<float> extract_residual(
      const std::vector<std::int32_t>& prompt_ids, int block_idx,
      TapPoolMode pool = TapPoolMode::Last, TapReadoutMode readout = TapReadoutMode::Final);

  std::vector<float> extract_taps(
      const std::vector<std::int32_t>& prompt_ids,
      const std::vector<int>& blocks,
      TapPoolMode pool = TapPoolMode::Mean,
      TapReadoutMode readout = TapReadoutMode::Final);

  const std::vector<int>& tap_blocks() const noexcept { return tap_blocks_; }

  std::vector<float> extract_taps_last_token(const std::vector<std::int32_t>& prompt_ids);

  std::vector<std::uint16_t> extract_trajectory_bf16(
      const std::vector<std::int32_t>& prompt_ids,
      const std::vector<int>& blocks,
      TapReadoutMode readout = TapReadoutMode::Final);

  DecisionBatchResult score_decision_batch(
      const std::vector<std::int32_t>& prefix_tokens,
      const std::vector<DecisionQuestionTokens>& questions,
      bool reuse_prefix = true,
      const std::function<bool(int, int)>& on_progress = nullptr);

  PeakDecodeResult decode_patchscope(
      const std::vector<std::int32_t>& prefix_ids,
      std::int32_t placeholder_id,
      const std::vector<std::int32_t>& suffix_ids,
      const std::vector<float>& residual_vec,
      int inject_block = 2,
      int max_new_tokens = 10,
      float patch_scale = 1.0f,
      float patch_blend = 1.0f,
      std::int32_t eos_id = 2,
      std::int32_t newline_id = -1,
      std::int32_t think_open_id = -1);

  std::vector<std::int32_t> generate(
      const std::vector<std::int32_t>& prompt_ids,
      int max_new_tokens,
      const kernels::SamplingParams& sampling,
      std::int32_t eos_id,
      const std::function<bool(std::int32_t)>& on_token,
      GenerateStats* out_stats = nullptr,
      const std::function<void(int, int)>& on_prefill = nullptr,
      const BranchSteerOptions* branch_steer = nullptr);

 private:
  static constexpr int kMaxBatch = 8;

  void allocate_state_and_scratch();
  void free_state_and_scratch();
  void ensure_kv_capacity(std::size_t needed_tokens);
  void commit_gdp_verified(int n_commit);
  void save_decision_prefix_snap();
  void restore_decision_prefix_snap();
  void init_fast_mtp_proxy();
  void destroy_mtp_graphs();
  void calibrate_cpu_offload();

  void embed_tokens_to_gpu(const std::int32_t* token_ids, int TB, float* d_dst_h,
                           cudaStream_t stream = nullptr);
  void run_gdp_block_batch(const BlockWeights& bw, const float* d_x_attn, float* d_out,
                           int TB, bool verify_ro);
  void run_dsa_block_batch(const DsaLayerWeights& dsa, int dsa_slot, int base_pos, int TB,
                           const float* d_x_attn, float* d_out);

  // Layer-major multi-chunk fast prefill (`N >= 16`)
  void prefill_super(const std::int32_t* token_ids, int N,
                     float* host_last_logits, std::int32_t* host_last_argmax,
                     bool prime_mtp_ring,
                     const std::function<void(int, int)>& on_prefill = nullptr);

  // Fast Partial-MTP helpers (bounded INT8 NoPE MQA ring + 2-bit proxy head + ping-pong graphs)
  kernels::MtpLmHeadView make_mtp_lm_view() const noexcept;
  void mtp_reset_ring(int pos0 = 0);
  void mtp_begin_request(const std::int32_t* prompt, int n);
  void mtp_note_tokens(const std::int32_t* toks, int n);
  void mtp_flush_ctx();
  void mtp_kv_only(const std::int32_t* tok, const float* d_hidden, int N,
                   bool save_last_anchor = false);
  void mtp_step_graph_body(const float* h_in, float* h_out, bool reuse_row);
  kernels::MtpProxyResult mtp_draft_step(const std::int32_t* tok_or_null, int cell_pos,
                                         int step_kind);
  // Fallback batched MTP path when Hot-K pinning / 2-bit proxy is inactive (e.g. non-3072 tests)
  void run_mtp_batch_fallback(const std::int32_t* token_ids, const float* d_prev_h, int TB,
                              int mtp_base_pos, float* d_out_h,
                              std::int32_t* host_argmax_out, bool need_last_logits);

  CheckpointManifest manifest_;
  RuntimeOptions opts_;
  SpineWeights spine_;
  std::unique_ptr<Mxfp4ExpertCache> cache_;
  std::unique_ptr<CpuMxfp4ExpertPool> cpu_pool_;
  PeerExpertPool peer_pool_;
  KvArena kv_arena_;

  bool cpu_offload_enabled_ = false;
  double cpu_us_per_expert_ = 0.0;
  double pcie_us_per_expert_ = 0.0;

  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t aux_stream_ = nullptr;   // Dual-stream Shortcut-MoE + S8_K GEMV + MTP parallel branch
  cudaStream_t copy_stream_ = nullptr;
  cudaStream_t cpu_d2h_stream_ = nullptr;  // Dedicated tiny 3 KiB latent D2H for CPU offload (zero H2D stall!)
  cudaEvent_t copy_done_ev_ = nullptr;
  cudaEvent_t route_ready_ev_ = nullptr;
  cudaEvent_t meta_done_ev_ = nullptr;
  cudaEvent_t down_done_ev_ = nullptr;
  cudaEvent_t aux_done_ev_ = nullptr;
  cudaEvent_t mtp_fork_ev_ = nullptr;
  cudaEvent_t mtp_join_ev_ = nullptr;

  int seq_len_ = 0;

  // Recurrent GDP states (32 layers) + zero-history verify-input buffers (~9 MiB total vs 242 MiB!)
  std::vector<float*> d_gdp_ssm_;
  std::vector<float*> d_gdp_conv_;
  std::vector<__nv_bfloat16*> d_gdp_ver_fused_;  // [kMaxBatch, 18528] BF16 per GDP layer
  kernels::GdpCommitDesc* d_gdp_commit_descs_ = nullptr;

  // DSA Sparse MQA KV caches (8 backbone layers; backed by KvArena VMM when available, else cudaMalloc)
  std::size_t kv_cap_ = 0;
  std::size_t initial_kv_cap_ = 0;
  std::vector<void*> d_dsa_kv_;
  std::vector<std::uint8_t*> d_dsa_idx_k_;

  // Fast Partial-MTP bounded power-of-2 symmetric-INT8 NoPE MQA ring (~4 MiB @ W=8192!)
  int mtp_w_ = 8192;
  int mtp_pos_ = 0;
  int mtp_pos_lo_ = 0;
  int mtp_topk_ = 6;
  bool mtp_anchor_ready_ = false;
  bool mtp_proxy_ready_ = false;
  bool mtp_graphs_on_ = true;
  std::int8_t* d_mtp_kc_i8_ = nullptr;
  std::int8_t* d_mtp_vc_i8_ = nullptr;
  float* d_mtp_ks_f32_ = nullptr;
  float* d_mtp_vs_f32_ = nullptr;
  kernels::MtpRingMeta* d_mtp_ring_meta_ = nullptr;
  kernels::MtpRingMeta* h_mtp_ring_meta_ = nullptr;
  float* d_mtp_split_o_ = nullptr;
  float* d_mtp_split_ml_ = nullptr;

  // 2-Bit L2-Resident Proxy Draft Head (16,384 Base + 512 Dynamic Context Ring = 15.47 MiB)
  std::vector<std::uint8_t> mtp_in_sub_;
  std::vector<std::int32_t> mtp_ctx_ids_;
  int mtp_ctx_prompt_used_ = 0;
  int mtp_ctx_reply_cursor_ = 0;
  std::vector<std::int32_t> mtp_pend_rows_;
  std::vector<std::int32_t> mtp_pend_toks_;
  std::int32_t* d_mtp_dvocab_ = nullptr;
  uint4* d_mtp_proxy_codes_ = nullptr;
  __half2* d_mtp_proxy_scales_ = nullptr;
  kernels::MtpActBlk32* d_mtp_proxy_act_ = nullptr;
  float* d_mtp_proxy_tm_ = nullptr;
  float* d_mtp_proxy_tz_ = nullptr;
  float* d_mtp_proxy_cval_ = nullptr;
  std::int32_t* d_mtp_proxy_crow_ = nullptr;
  std::int32_t* d_mtp_ctx_rows_ = nullptr;
  std::int32_t* d_mtp_ctx_toks_ = nullptr;
  std::int32_t* h_mtp_ctx_rows_ = nullptr;
  std::int32_t* h_mtp_ctx_toks_ = nullptr;
  kernels::MtpProxyResult* d_mtp_proxy_out_ = nullptr;
  kernels::MtpProxyResult* h_mtp_proxy_out_ = nullptr;

  // Ping-pong CUDA Graph handles for Fast Partial-MTP steps 0, reuse, chain_ab, chain_ba
  cudaGraphExec_t g_mtp_step0_ = nullptr;
  cudaGraphExec_t g_mtp_reuse_ = nullptr;
  cudaGraphExec_t g_mtp_chain_ab_ = nullptr;
  cudaGraphExec_t g_mtp_chain_ba_ = nullptr;

  // Reusable GPU activation scratch buffers (sized for kMaxBatch = 8)
  float* d_embed_ = nullptr;
  float* d_streams_ = nullptr;
  float* d_x_attn_ = nullptr;
  float* d_x_shortcut_ = nullptr;
  float* d_x_ffn_ = nullptr;
  float* d_mixer_out_ = nullptr;
  float* d_shared_out_ = nullptr;
  float* d_routed_out_ = nullptr;
  float* d_ffn_mid_ = nullptr;
  float* d_routed_in_ = nullptr;
  float* d_routed_lat_ = nullptr;
  float* d_routed_norm_ = nullptr;
  float* d_exp_act_ = nullptr;
  float* d_exp_partial_ = nullptr;
  float* d_router_logits_ = nullptr;
  int* d_topk_ids_ = nullptr;
  float* d_topk_weights_ = nullptr;
  std::uint8_t* d_res_mask_ = nullptr;

  // GDP & DSA fused strided scratch (zero split buffers!)
  float* d_gdp_qkv_gate_ = nullptr;
  float* d_gdp_decay_beta_ = nullptr;
  float* d_gdp_o_ = nullptr;
  float* d_gdp_onorm_ = nullptr;

  float* d_dsa_qkv_ = nullptr;
  float* d_dsa_o_ = nullptr;
  float* d_idx_qin_ = nullptr;
  float* d_idx_q_ = nullptr;
  float* d_idx_kw_ = nullptr;
  float* d_idx_scores_ = nullptr;
  int* d_idx_topk_ = nullptr;

  // Output & MTP scratch
  float* d_final_h_ = nullptr;
  float* d_last_h_ = nullptr;
  float* d_logits_ = nullptr;
  std::int32_t* d_argmax_id_ = nullptr;
  float* d_mtp_u0_ = nullptr;
  float* d_mtp_u0_e_ = nullptr;
  float* d_mtp_u1_ = nullptr;
  float* d_mtp_out_ = nullptr;
  float* d_mtp_out_b_ = nullptr;
  float* d_mtp_u0_anchor_ = nullptr;
  float* d_mtp_x_attn_anchor_ = nullptr;
  float* d_mtp_cat_ = nullptr;

  // Pinned host scratch for router D2H, embed H2D, greedy argmax D2H, & CPU expert offload
  float* h_embed_tmp_ = nullptr;
  int* h_topk_ids_ = nullptr;
  float* h_topk_weights_ = nullptr;
  std::int32_t* h_argmax_id_ = nullptr;
  float* h_cpu_latent_ = nullptr;     // [kMaxBatch * 768]
  float* h_cpu_partial_ = nullptr;    // [kMaxBatch * top_k * 768]
  std::vector<std::uint8_t> h_res_mask_;

  // Persistent Spec2 renewal-reward policy (carries calibrated cost & acceptance stats across turns!)
  Spec2Policy spec2_;

  // Live ITAP/ITOK telemetry & Xenobrane tap capture
  std::unique_ptr<TapStreamer> tap_streamer_;
  __nv_bfloat16* d_tap_buf_ = nullptr;
  float* d_extract_buf_ = nullptr;
  std::size_t extract_buf_slots_ = 0;
  std::vector<int> tap_blocks_ = {4, 9, 14, 19, 24, 29, 34, 39};

  // Live Affect Lab 3-stream Wide Residual steering + Directional Ablation
  static constexpr int kMaxAblate = 16;
  float* d_steer_table_ = nullptr;
  float* d_ablate_vecs_ = nullptr;
  float* d_ablate_betas_ = nullptr;
  std::uint32_t* d_ablate_smasks_ = nullptr;
  float* d_patch_vec_ = nullptr;
  bool suppress_taps_ = false;
  std::vector<std::uint8_t> steer_block_active_;
  std::vector<std::uint32_t> ablate_block_mask_;
  int active_ablate_count_ = 0;
  bool has_active_steering_ = false;
  int active_steering_count_ = 0;

  // Shared-prefix snapshot state (host RAM GDP snapshots — 0 B extra GPU VRAM!)
  std::vector<std::int32_t> prefix_snap_tokens_;
  std::vector<float> prefix_snap_logits_;
  bool prefix_snap_valid_ = false;
  bool prefix_snap_mtp_primed_ = false;
  std::vector<std::vector<float>> h_gdp_ssm_snap_;
  std::vector<std::vector<float>> h_gdp_conv_snap_;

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

}  // namespace lechaton
