#pragma once

// Public CUDA-free Generator interface for Qwunner.

#include "qwunner/config.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwunner::model {

struct Sampling {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 0.95f;
  std::int32_t top_k = 20;   // 0 => disabled
  std::optional<std::uint64_t> seed;
  float repetition_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  std::int32_t penalty_window = 512;
  // Asymmetric Phase-Aware & Entropy-Varentropy Dynamic Temperature (100% GPU & spec-lossless).
  float thinking_temperature = -1.0f;  // <0 => disabled (use `temperature` in all phases)
  bool dyn_temp = false;               // enable fused GPU Entropy-Varentropy dynamic temp
  bool dyn_temp_answer_only = false;   // keep <think> uniformly warm; cool only in output
  float dyn_temp_min = 0.15f;          // low-entropy floor temperature
  float dyn_temp_h_lo = 0.15f;         // low-entropy threshold (nats)
  float dyn_temp_h_hi = 1.80f;         // high-entropy saturation (nats)
  float dyn_temp_v_damp = 0.20f;       // varentropy heavy-tail damping
  bool thermal_kick = false;           // smooth repetition-pressure ramp inside <think>
  float think_anneal = 0.0f;           // optional </think> convergence annealing [0..1]
  std::int32_t open_think_id = 248068; // Qwen4 <think> token id (resolved from tokenizer)
  std::int32_t close_think_id = 248069;// Qwen4 </think> token id (resolved from tokenizer)
  std::int32_t max_think_tokens = -1;  // -1 => unlimited; >0 => smooth wrap-up + graceful </think> close
  // Opt-in FLy entropy-gated relaxed speculative verification (0.0 => strictly exact/lossless!).
  float spec_relaxed_tau = 0.0f;       // >0 (e.g. 0.5): logit-gap / exp(tau) boost on high-entropy positions
  float spec_relaxed_entropy = 0.6f;   // entropy threshold (nats) above which relaxed verify activates
  std::span<const std::int32_t> forced;  // teacher-forced test replay
};

struct RuntimeOptions {
  std::filesystem::path model_dir;
  std::filesystem::path experts_quant;  // optional VQ2/OQ3 compressed MoE pack (.safetensors)
  std::filesystem::path dflash_dir;     // optional DFlash2 (or auto-detected DMTP) drafter dir
  std::filesystem::path dmtp_dir;       // optional explicit DMTP (MTP T1 + 5-layer HC DFlash2) drafter dir
  bool dmtp_fp8 = true;                 // store DMTP layer-4 full-context KV as E4M3 FP8 + per-head scales
  std::filesystem::path draft_vocab_path;  // optional 32K control-token draft-vocab.bin (int32[32768])
  std::filesystem::path ple_dir;        // optional PLE n-gram shard override dir/file (e.g. BF16 PLE)
  std::int32_t max_ctx = 65536;  // <=0 => auto-size from free VRAM + VMM demand paging
  std::int32_t prefill_chunk = 1024;
  bool dense_fp8 = true;       // row-quantize BF16 dense projections to FP8-E4M3 on load
  bool bitplane_lmhead = true; // exact 2-stage bit-plane Q8_0 lm_head (faster + ~4.6x cleaner than FP8!)
  bool embed_cpu = true;       // pin embed_tokens in zero-copy host RAM (saves ~1 GB VRAM)
  bool mtp = false;            // enable native MTP speculative decoding when checkpoint includes MTP
  std::int32_t mtp_drafts = 3; // draft tokens per speculative round (1..4)
  bool mtp_fp4 = true;         // quantize BF16 MTP experts to NVFP4 on load (1.61 GB -> 0.45 GB)
  std::string spec_mode = "auto";  // "auto" | "dflash" | "mtp" | "lookup" | "none"
  bool dflash_use_draft_head = true;  // use L2-resident 32K draft head + 512-tok supplement
  bool dflash_fp4 = true;             // quantize DFlash2 MLP & o_proj to per-row-scale2 NVFP4 on load
  int dflash_host_codebooks = -1;     // -1 = auto (VRAM if ample headroom, else pinned host RAM), 1 = force host, 0 = force VRAM
  bool suffix_cache = true;           // 64K-token cross-request suffix ring cache in PromptLookup
  int primary_device = -1;            // -1 => auto-select primary GPU; >=0 => explicit CUDA device
  int sidecar_device = -1;            // -1 => auto-select sidecar GPU when kv_sidecar=true; >=0 => explicit
  bool kv_sidecar = false;            // offload QSA KV caches to optional secondary CUDA GPU
  bool kv_vmm = true;          // CUDA VMM demand-paged KV cache (lazy 2 MiB chunk mapping, CUDA-graph safe)
  bool use_cuda_graph = true;  // capture and replay CUDA graphs for T=1..8 decode/verify
  bool ple_mmap = true;        // stream PLE n-gram rows via mmap/RAM (0 GB VRAM)
  bool ple_int4 = false;       // opt-in resident INT4 PLE host store (72 B/row, ~10.7 GiB RAM, 0 page faults)
  int ple_prewarm = -1;        // idle-only background PLE page-cache prewarm (-1=auto, 0=off, 1=force)
  double prefix_cache_gb = 4.0;// Host 2 MiB HugePage BLAKE3 multi-prefix ring cache (0 => off)
  std::filesystem::path kv_cache_dir;  // opt-in disk-backed persistent BLAKE3 KV prefix cache directory
  double kv_cache_max_gb = 32.0;       // LRU disk KV prefix cache budget in GiB (when kv_cache_dir is set)
  KvFormat kv_format = KvFormat::K8V4;
  IdxFormat idx_format = IdxFormat::Auto;  // Auto: BF16/FP8 <=1M, Q4_0 >1M (72 B/blk!)
  // Multi-million context YaRN RoPE & QSA retrieval options (all neutral by default!).
  float rope_scale = 0.0f;            // <=0 => auto (1.0 if max_ctx<=max_pos, else max_ctx/max_pos)
  std::int32_t yarn_orig_ctx = 0;     // <=0 => cfg.max_positions (1,048,576 for Qwen4)
  std::int32_t qsa_expand = 0;        // 0 = exact baseline; e.g. 12 = 48-tok contiguous sentence windows
  float qsa_head_bonus = 0.0f;        // 0.0 = exact baseline; >0 adds peak-head diversity bonus
  bool qsa_shared_idx = false;        // false = exact per-token; true = share token-0 history on T<=8
  std::int32_t kv_slab_tokens = 0;    // >0 => single-GPU LRU hot slab + host RAM cold KV (zero NVMe writes)
  std::filesystem::path kv_cold_dir;  // optional directory for sparse mmap cold KV backing file
  std::filesystem::path index_weights_path;  // optional MFlashKV distilled qwen4-index.safetensors (65 MiB)
  bool mflash_lookahead = false;      // optional L-3 lookahead prefetch + cache-only reselection at L
  std::string tap_socket;      // optional Squidling-compatible ITAP/ITOK AF_UNIX SOCK_DGRAM socket

  // Recurrent middle-block layer looping (per-pass isolated GDN & QSA states + optional ES bridge gate).
  std::int32_t loop_passes = 1;       // 1 = normal unlooped model; 2..4 = recurrent passes over [loop_start..loop_end]
  std::int32_t loop_start = -1;       // inclusive (-1 => auto 40% depth, 4-layer aligned)
  std::int32_t loop_end = -1;         // inclusive (-1 => auto 80% depth - 1, 4-layer aligned)
  float loop_beta = 0.0f;             // zero-shot damped RMS-matched blend when no gate is loaded
  std::int32_t loop_gate_rank = 32;   // bottleneck rank R for zero-init ES-evolvable loop-bridge gate
  std::filesystem::path loop_gate_path;  // optional .safetensors / raw f32 loop-bridge gate weights

  // Pre-trained Looped-Qwen4 bridge adapter (`loop_adapter_mlx.{safetensors,json}`):
  // Open-Channel v4 HCWorkspaceEntry + HCCrossPassMixer + optional LoopCD-Hidden extrapolation.
  std::filesystem::path loop_dir;             // optional pre-trained loop adapter dir/file
  std::int32_t loop_depth = 0;                // 0 => sidecar default; 1 => disable; 2..4 => override
  std::optional<float> loop_cd_omega;         // optional LoopCD-Hidden extrapolation omega override
  std::optional<bool> loop_cd_ref_first;      // optional LoopCD-Hidden ref override (true=first, false=prev)

  // Neuron Lens (R-lens / S-lens + live MLP/MoE/GDN/QSA neuron & attention-neuron probes).
  // Completely bypassed with zero decode overhead & zero extra VRAM when disabled.
  bool neuron_lens = false;
  std::filesystem::path rs_lens_path;  // optional fitted R/S-lens pack (.safetensors)

  // Vision (native Qwen4-VL ViT encoder + 3D interleaved mRoPE).
  bool enable_vision = true;

  // Lifecycle: defer GPU allocation and weight loading until Generator::load() is called (0 B VRAM).
  bool start_unloaded = false;

  // Optional PEFT LoRA adapter (runtime side-branch or load-time GPU merge).
  std::filesystem::path lora_path;
  float lora_scale = 1.0f;
  std::string lora_mode = "runtime";   // "runtime" | "merge"
  std::string lora_dtype = "auto";     // "auto" | "fp8" | "bf16"
};

struct LoraLoadRequest {
  std::filesystem::path path;  // Empty => unload / clear runtime LoRA
  float scale = 1.0f;
  std::string mode = "runtime";  // "runtime" | "merge"
  std::string dtype = "auto";    // "auto" | "fp8" | "bf16"
};

struct LoraStateInfo {
  bool loaded = false;
  bool active = false;
  std::string path;
  std::string name;
  std::string base_model;
  std::string mode = "runtime";
  std::string dtype = "auto";
  int rank = 0;
  float alpha = 0.0f;
  float peft_scaling = 1.0f;
  float scale = 1.0f;
  int num_attn_adapters = 0;
  int num_moe_adapters = 0;
  std::size_t vram_bytes = 0;
  double load_ms = 0.0;
  bool live_scale_supported = false;
  std::string error;
};

struct VisionImageInput {
  const std::uint16_t* patches_bf16 = nullptr;  // [grid_h * grid_w, 1536] raw BF16 bits
  std::int32_t grid_h = 0;                      // patch rows (even)
  std::int32_t grid_w = 0;                      // patch cols (even)
  std::int32_t token_offset = 0;                // index of first <|image_pad|> in prompt
  std::int32_t token_count = 0;                 // (grid_h / 2) * (grid_w / 2)
  std::uint64_t content_hash = 0;               // FNV-1a hash of encoded image bytes
};

struct VisionPrompt {
  std::span<const VisionImageInput> images;
  std::span<const std::int32_t> mrope_t;        // [prompt.size()]
  std::span<const std::int32_t> mrope_h;        // [prompt.size()]
  std::span<const std::int32_t> mrope_w;        // [prompt.size()]
  std::int32_t mrope_delta = 0;                 // final_max_plus1 - prompt.size()
};

struct GenerateStats {
  std::int32_t prompt_tokens = 0;
  std::int32_t reused_tokens = 0;
  std::int32_t ring_restored_tokens = 0;
  std::int32_t generated_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  std::int32_t spec_rounds = 0;
  std::int32_t spec_accepted = 0;
  std::int32_t lookup_rounds = 0;
  std::int32_t lookup_accepted = 0;
};

struct PrefixCacheStats {
  bool enabled = false;
  std::size_t capacity_bytes = 0;
  std::int32_t block_tokens = 1024;
  std::int32_t kv_chunks_used = 0;
  std::int32_t kv_chunks_cap = 0;
  std::int32_t snapshots_used = 0;
  std::int32_t snapshots_cap = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t captures = 0;
  std::uint64_t tokens_restored = 0;
  std::size_t disk_entries = 0;
  std::size_t disk_bytes = 0;
  std::uint64_t disk_hits = 0;
};

struct SteeringSpec {
  std::string slug;
  std::string label;
  std::string opposite;
  std::string description;
  float snr = 0.0f;
  float strength = 0.0f;           // signed alpha gain (0 = neutral)
  std::int32_t layer_start = 0;    // inclusive
  std::int32_t layer_end = -1;     // inclusive (-1 => layers - 1)
  std::uint32_t stream_mask = 0xFu;// bitmask over Qwen4's 4 GR streams (bit s => stream s)
  bool rms_distributed = false;    // Off Policy K-Vector mode: exact (alpha/|L|)*rms_l*sqrt(H)*v_l additive
  // Optional per-token, per-stream orthogonal directional ablation (used by negative Xenobrane
  // sculpt pins): if <stream_s, u> > 0, stream_s -= ablate_beta * <stream_s, u> * u.
  // Can be paired with calibrated negative additive steering (`strength < 0`) in one logical spec.
  bool directional_ablate = false;
  float ablate_beta = 0.0f;
  std::vector<float> vector;       // length H, streams*H, layers*H, or layers*streams*H
};

// Counterfactual branch-steering descriptor for `POST /v1/xenobrane/branch_steer`:
// Prefills `prompt[0 .. N-2]` under `base_specs` (with prefill ITAP/IXEN taps suppressed so the
// desktop keeps its existing prefix ribbon intact), switches to `branch_specs` at the exact
// paused token `prompt[N-1]`, releases back to `base_specs` after that token if `impulse_only`,
// and restores `base_specs` via RAII on exit.
struct BranchSteerOptions {
  std::vector<SteeringSpec> base_specs;
  std::vector<SteeringSpec> branch_specs;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
};

struct LoopStats {
  std::int32_t loop_passes = 1;
  std::int32_t loop_start = -1;
  std::int32_t loop_end = -1;
  float loop_beta = 0.0f;
  bool has_gate = false;
  bool has_adapter = false;
  float loop_cd_omega = 0.0f;
  std::int32_t gate_rank = 32;
  std::int32_t gate_params_per_pass = 0;
  double expert_reroute_rate = 0.0;  // fraction of top-k experts in pass 1 that differ from pass 0
};

struct LexotomyRule {
  std::int32_t token_id = -1;
  float bias = 0.0f;  // negative => suppress W_U mouth, positive => boost
};

enum class LensMode : std::uint8_t {
  Logit = 0,
  RLens = 1,
  SLens = 2,
};

struct NeuronLensStatus {
  bool enabled = false;
  bool rs_loaded = false;
  std::string path;
  std::string method;
  std::int32_t layers = 0;
  std::int32_t hidden = 0;
  std::int32_t n_docs = 0;
  float split_half_r = 0.0f;
  float split_half_s = 0.0f;
};

struct ControlBraneLayer {
  std::int32_t layer = 0;
  std::int32_t rank = 0;
  bool nonlinear = false;
  bool has_gate = false;
  float layer_scale = 1.0f;
  float max_rms_ratio = 0.25f;
  float gate_b = 0.0f;
  std::vector<float> mu;
  std::vector<float> A;
  std::vector<float> c;
  std::vector<float> B_T;
  std::vector<float> bias;
  std::vector<float> gate_w;
};

struct ControlBraneConfig {
  float scale = 0.0f;
  std::vector<ControlBraneLayer> layers;
};

struct LensTokenProb {
  std::int32_t token_id = -1;
  float prob = 0.0f;
  float logit = 0.0f;
};

struct NeuronUnitReport {
  std::int32_t layer = 0;
  std::string kind;          // "gdn_attn" | "qsa_attn" | "moe_expert" | "shared_mlp" | "dense_mlp"
  std::string unit_id;       // e.g. "L19 a412 +" or "L29 e47 n182 -" or "L9 s n804 +"
  std::string depth_band;    // "sensory" | "association" | "workspace" | "motor"
  std::int32_t expert = -1;  // >= 0 for MoE routed expert
  std::int32_t index = 0;    // neuron or attention channel index
  std::int32_t pole = 1;     // +1 or -1
  float activation = 0.0f;   // signed pre-write activation
  float router_weight = 1.0f;// routing weight (MoE) or shared gate sigmoid
  float write_norm = 0.0f;   // ||W_down[:, n]|| or ||W_o[:, c]||
  float effect_size = 0.0f;  // |activation| * router_weight * write_norm
  float vocab_skew = 0.0f;   // write_R logit skewness (>0 prediction, <0 suppression/entropy)
  std::vector<LensTokenProb> write_r;  // top-k R-lens write readout (what it makes model say)
  std::vector<LensTokenProb> write_s;  // top-k S-lens footprint readout (which input tokens it imitates)
};

struct VectorDecodeResult {
  std::int32_t layer = 0;
  bool used_rs_lens = false;
  bool hub_stripped = false;
  std::vector<LensTokenProb> r_pos;  // +v through R-lens
  std::vector<LensTokenProb> r_neg;  // -v through R-lens
  std::vector<LensTokenProb> s_pos;  // +v through S-lens
  std::vector<LensTokenProb> s_neg;  // -v through S-lens
};

struct TrajectoryResult {
  std::int32_t tokens = 0;
  std::int32_t layers = 0;
  std::int32_t hidden = 0;
  std::vector<std::uint16_t> layer_mix_bf16;  // [layers, tokens, hidden] BF16 stream-averaged residuals
  std::vector<std::uint16_t> final_mix_bf16;  // [tokens, hidden] BF16 post-final_mixer pre-lm_head
  std::vector<std::uint16_t> embed_bf16;      // [tokens, hidden] BF16 input token embeddings
};

struct LensDepthReport {
  std::int32_t layer = 0;
  float rms = 0.0f;
  float entropy = 0.0f;
  float kl_to_final = 0.0f;
  std::vector<float> stream_rms;        // [streams] (Qwen4 4-stream GR anatomy!)
  std::vector<LensTokenProb> topk;      // primary lens readout (Logit, R-Lens, or S-Lens)
  std::vector<LensTokenProb> r_topk;    // R-Lens readout (for dual R vs S comparison)
  std::vector<LensTokenProb> s_topk;    // S-Lens footprint readout (for dual R vs S comparison)
};

struct LensProbeResult {
  std::int32_t prompt_tokens = 0;
  std::string lens_mode = "logit";
  bool neuron_lens_enabled = false;
  bool used_rs_lens = false;
  bool hub_stripped = false;
  std::int32_t neuron_layer = -1;
  std::vector<LensDepthReport> depths;  // 4 depth checkpoints (L/4-1, L/2-1, 3L/4-1, L-1)
  std::vector<NeuronUnitReport> units;  // top firing MLP/MoE neurons & GDN/QSA attention neurons
};

struct DecisionQuestionTokens {
  std::vector<std::int32_t> suffix_tokens;
  std::vector<std::vector<std::int32_t>> option_token_ids;
};

struct DecisionQuestionLogits {
  std::vector<float> option_logits;  // exact logsumexp over each option's token-id surface variants
  float full_logsumexp = 0.0f;       // exact logsumexp over the full vocabulary (for valid_mass)
};

struct DecisionBatchResult {
  std::int32_t prefix_tokens = 0;
  std::int32_t reused_prefix_tokens = 0;
  std::int32_t question_tokens = 0;
  double prefix_ms = 0.0;
  double questions_ms = 0.0;
  std::vector<DecisionQuestionLogits> questions;
};

struct PeakDecodeResult {
  std::vector<std::int32_t> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool reused_prefix = false;
};

struct ExternalTapSink {
  std::function<void(const void* taps_dev, void* stream, std::uint16_t phase,
                     std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                     std::uint16_t spec_width, std::uint32_t meta_packed)>
      emit_device_bf16;
  std::function<void(const void* xeno_dev, std::int32_t num_layers, void* stream,
                     std::uint16_t phase, std::int32_t token_id, std::int32_t pos,
                     std::uint16_t spec_accepted, std::uint16_t spec_width,
                     std::uint32_t meta_packed)>
      emit_xeno_device_bf16;
  std::function<void(std::uint16_t phase, std::int32_t pos,
                     std::span<const std::int32_t> tokens)>
      emit_tokens;
  std::function<void(std::uint16_t phase, std::int32_t token_id, std::int32_t pos,
                     float entropy_nats, float top1_prob, float top2_margin,
                     float varentropy, float eff_temp, float selected_prob,
                     std::uint32_t flags)>
      emit_logits;
  std::function<void(std::int32_t pos)> emit_idle;
  std::function<void(bool)> set_suppressed;
  std::function<bool()> is_suppressed;
};

struct RuntimeTelemetry {
  std::size_t primary_vram_used_bytes = 0;
  std::size_t sidecar_vram_used_bytes = 0;
  std::int32_t kv_used_tokens = 0;
  std::int32_t kv_max_tokens = 0;
  float effective_temp = 0.0f;
};

struct PerturbedEvalResult {
  std::vector<float> dst_residuals;  // [H] or [T, H] FP32 stream-averaged residual at dst_layer
  std::vector<float> logits;         // [V] FP32 logits at tok_slot (when want_logits == true)
};

class Generator {
 public:
  virtual ~Generator() = default;
  virtual std::string model_id() const = 0;
  virtual const ModelConfig& config() const = 0;
  virtual std::int32_t max_model_len() const = 0;

  // On-demand GPU lifecycle (matches Squidling's Generator contract).
  // When unloaded, 100% of GPU VRAM (0 MiB) is returned to the CUDA driver via cudaDeviceReset().
  virtual bool is_loaded() const { return true; }
  virtual void load() {}
  virtual void unload() {}

  virtual GenerateStats generate(std::span<const std::int32_t> prompt,
                                 std::int32_t max_new_tokens,
                                 const Sampling& sampling,
                                 std::span<const std::int32_t> stop_ids,
                                 const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                                 const BranchSteerOptions* branch_steer = nullptr) = 0;

  virtual bool has_vision() const { return false; }
  virtual GenerateStats generate_multimodal(
      std::span<const std::int32_t> prompt,
      const VisionPrompt& vision,
      std::int32_t max_new_tokens,
      const Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
    if (vision.images.empty()) {
      return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens);
    }
    throw std::runtime_error("vision encoder weights are not loaded in this generator");
  }

  // Live CUDA-graph-safe Phase 3 control-plane hooks:
  virtual void set_steering(std::span<const SteeringSpec> specs) = 0;
  virtual void set_control_brane(const ControlBraneConfig& /*cfg*/) {}
  virtual void set_lexotomy(std::span<const LexotomyRule> rules) = 0;
  virtual LensProbeResult probe_lens(std::span<const std::int32_t> prompt,
                                     std::int32_t top_k = 8) = 0;
  // Extended Neuron Lens probe supporting Logit / R-Lens / S-Lens modes, hub suppression,
  // and live firing MLP/MoE neuron & GDN/QSA attention-neuron capture.
  virtual LensProbeResult probe_lens_ex(std::span<const std::int32_t> prompt,
                                        std::int32_t top_k = 8,
                                        LensMode mode = LensMode::Logit,
                                        bool hub_strip = true,
                                        bool include_neurons = false,
                                        std::int32_t neuron_layer = -1,
                                        std::int32_t max_units_per_depth = 6) = 0;
  // Runtime hot-toggle & R/S-lens pack management (zero decode overhead when disabled).
  virtual void set_neuron_lens_enabled(bool enabled) = 0;
  virtual NeuronLensStatus load_rs_lens(const std::filesystem::path& path) = 0;
  virtual void unload_rs_lens() = 0;
  virtual NeuronLensStatus neuron_lens_status() const = 0;
  // Decode an arbitrary direction (e.g. steering vector) through R-lens & S-lens at `layer`.
  virtual VectorDecodeResult decode_vector_rs(std::span<const float> vec,
                                              std::int32_t layer,
                                              std::int32_t top_k = 8,
                                              bool hub_strip = true) = 0;
  // Single-pass all-token trajectory extraction for fitting R-lens & S-lens matrices.
  virtual TrajectoryResult extract_trajectory(std::span<const std::int32_t> prompt) = 0;
  // Extracts stream-averaged residual [H] at `layer` for the final token of `prompt` (for fp_solve!).
  virtual std::vector<float> extract_residual(std::span<const std::int32_t> prompt,
                                              std::int32_t layer) = 0;
  // Extracts full [layers, streams, H] FP32 residuals at the final token of `prompt` in ONE pass!
  virtual std::vector<float> extract_all_residuals(std::span<const std::int32_t> prompt) = 0;
  // Computes exact mean cross-entropy NLL over `tokens[start_pos .. end)` (for loop probes & ES!).
  virtual double score_sequence_nll(std::span<const std::int32_t> tokens,
                                    std::int32_t start_pos) = 0;
  // Zero-output-token shared-prefix decision scorer: prefills `prefix_tokens` once, snapshots
  // recurrent + ephemeral QSA state, and scores all `questions` from the shared KV prefix.
  virtual DecisionBatchResult score_decision_batch(
      std::span<const std::int32_t> prefix_tokens,
      const std::vector<DecisionQuestionTokens>& questions,
      bool reuse_prefix = true) = 0;

  // Localized Patchscopes / SelfIE live residual peak decoder:
  // Injects `residual_vec` [H] (unit-RMS matched per GR stream) at `placeholder_id` after
  // `inject_block` (-1 = post-embed, 0..L-1 = post-layer) inside a prefix-cached few-shot prompt,
  // then greedily decodes up to `max_new_tokens` concept tokens. Temporarily disables steering,
  // lexotomy, and live ITAP/IXEN emission, and cleanly restores the cached prefix state.
  virtual PeakDecodeResult decode_patchscope(
      std::span<const std::int32_t> prefix_ids,
      std::int32_t placeholder_id,
      std::span<const std::int32_t> suffix_ids,
      std::span<const float> residual_vec,
      std::int32_t inject_block = 1,
      std::int32_t max_new_tokens = 8,
      float patch_scale = 1.0f,
      float patch_blend = 1.0f,
      std::span<const std::int32_t> stop_ids = {},
      std::int32_t newline_id = -1,
      std::int32_t think_open_id = -1) = 0;

  // Live CUDA-graph-safe recurrent loop controls (hot-swappable for ES evolution!).
  virtual void set_loop_beta(float beta) = 0;
  virtual void set_loop_gate(std::int32_t pass_idx, std::span<const float> params) = 0;
  virtual void clear_loop_gate() = 0;
  virtual LoopStats loop_stats() const = 0;
  virtual PrefixCacheStats prefix_cache_stats() const { return {}; }

  // Live PEFT LoRA adapter management (runtime hot-swap + live scale slider without graph recapture).
  virtual LoraStateInfo set_lora(const LoraLoadRequest& /*req*/) {
    throw std::runtime_error("LoRA not supported by this generator");
  }
  virtual LoraStateInfo set_lora_scale(float /*scale*/) {
    throw std::runtime_error("LoRA not supported by this generator");
  }
  virtual LoraStateInfo clear_lora() { return {}; }
  virtual LoraStateInfo get_lora() const { return {}; }

  // Autobrane integration hooks (external TapStreamer forwarding, telemetry, GPU lm_head/JVP).
  virtual void set_external_tap_sink(const ExternalTapSink* sink) { (void)sink; }
  virtual RuntimeTelemetry runtime_telemetry() const { return {}; }
  virtual std::vector<float> project_lm_head_f32(std::span<const float> vecs_f32,
                                                 std::int32_t count) {
    (void)vecs_f32;
    (void)count;
    return {};
  }
  virtual std::vector<LensTokenProb> project_embed_topk_f32(std::span<const float> vec_f32,
                                                            std::int32_t top_k = 8) {
    (void)vec_f32;
    (void)top_k;
    return {};
  }
  virtual PerturbedEvalResult eval_perturbed(std::span<const std::int32_t> prompt,
                                             std::int32_t src_layer, std::int32_t dst_layer,
                                             std::int32_t tok_slot,
                                             std::span<const float> delta_vec, float scale,
                                             bool all_positions, bool want_logits) {
    (void)prompt;
    (void)src_layer;
    (void)dst_layer;
    (void)tok_slot;
    (void)delta_vec;
    (void)scale;
    (void)all_positions;
    (void)want_logits;
    return {};
  }
  virtual PerturbedEvalResult eval_patched_trajectory(
      std::span<const std::int32_t> prompt, std::int32_t patch_layer_start,
      std::int32_t patch_layer_end, std::int32_t tok_slot, std::span<const float> delta_vec,
      float scale, bool directional_ablate, std::span<const std::int32_t> capture_layers,
      bool want_logits, std::int32_t logits_pos) {
    (void)prompt;
    (void)patch_layer_start;
    (void)patch_layer_end;
    (void)tok_slot;
    (void)delta_vec;
    (void)scale;
    (void)directional_ablate;
    (void)capture_layers;
    (void)want_logits;
    (void)logits_pos;
    return {};
  }
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options);

}  // namespace qwunner::model
