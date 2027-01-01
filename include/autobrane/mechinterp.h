#pragma once

#include "autobrane/lora.h"
#include "autobrane/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace autobrane {

struct SteeringSpec {
  std::string slug;
  std::string label;
  std::vector<float> direction;   // Unit vector [H]
  float strength = 0.0f;
  int layer_start = 0;
  int layer_end = -1;             // -1 = final layer
  bool rms_distributed = true;
  bool directional_ablate = false;
  uint32_t stream_mask = 0xFFFFFFFFu; // For multi-stream HC/WR models
};

struct SculptLockSpec {
  std::string id;
  std::string label;
  int concept_id = -1;
  std::vector<float> direction;   // Unit vector [H]
  float strength = 0.0f;          // Magnitude (>= 0)
  bool directional_ablate = false; // true when lowered/negative in Autobrane/Xenobrane
  int layer_start = 0;
  int layer_end = -1;
  std::string origin;             // "local" or "xenobrane:<bundle>"
  bool pending_exact_refine = false;
};

// State-dependent dynamical control field operating inside the 256D Plato's Key / Xenobrane subspace:
//   r_h   = RMS(h),   h_hat = (h - mu) / r_h
//   u     = c + A @ h_hat                   (rank R <= 64; A = M1 @ W_PK^T)
//   u'    = silu(u) if nonlinear else u
//   g     = sigmoid(dot(gate_w, h_hat) + gate_b) if has_gate else 1.0
//   delta = bias + B_T^T @ u'               (B_T is [R, H] row-major; B = W_PK^+ @ M2)
//   h    += (scale * layer_scale * g * r_h * min(1, max_rms_ratio / (RMS(delta) + eps))) * delta
struct ControlBraneLayerSpec {
  int layer = 0;
  int hidden_dim = 0;
  int rank = 0;                    // 0..64 (0 = bias-only static pin for strict A/B)
  bool nonlinear = false;          // false = Linear Brane-LoRA; true = SiLU vector field
  bool has_gate = false;           // true = scalar sigmoid state gate g(h_hat)
  float layer_scale = 1.0f;        // Per-layer multiplier
  float max_rms_ratio = 0.25f;     // Hard RMS-relative perturbation clamp
  std::vector<float> mu;           // Optional [H] centering mean
  std::vector<float> A;            // [rank * H] row-major down-projection
  std::vector<float> c;            // Optional [rank] bottleneck bias
  std::vector<float> B_T;          // [rank * H] row-major transposed up-projection
  std::vector<float> bias;         // Optional [H] residual bias
  std::vector<float> gate_w;       // Optional [H] state-gate weights
  float gate_b = 0.0f;             // Scalar state-gate bias
};

struct ControlBraneSpec {
  std::string name;
  std::string source;
  std::string mode;                // "linear" | "gated_field" | "static_pin"
  float scale = 1.0f;              // Global live gain (0.0 => instant bypass)
  std::vector<ControlBraneLayerSpec> layers;
};

struct BranchSteerReq {
  int branch_pos = 0;
  std::string mode = "sustained"; // "sustained" | "impulse"
  int max_tokens = 256;
  std::vector<SculptLockSpec> pins;
};

struct BranchSteerResult {
  int branch_pos = 0;
  std::vector<int32_t> token_ids;
  std::string text;
  std::string reasoning;
  std::vector<float> taps_flat;   // [T_branch, num_taps, H]
  int num_taps = 0;
  int hidden_dim = 0;
};

struct LexotomySpec {
  std::vector<int32_t> token_ids;
  std::vector<float> biases;
};

struct ResidualExtractReq {
  std::vector<std::string> prompts;
  std::vector<int> layers;        // Empty => backend default tap layers
  std::string pool = "mean";      // "mean" | "last" | "all_tokens"
  std::string readout = "final";  // "final" | "layer_mix"
  ProgressCb progress_cb;         // Optional live progress callback (0..1, stage text)
  const std::atomic<bool>* cancel = nullptr;  // Optional cooperative cancellation flag
};

struct ResidualBatch {
  int num_items = 0;              // Prompts (or total tokens when pool == "all_tokens")
  int num_layers = 0;
  int hidden_dim = 0;
  std::vector<int> layer_indices;
  std::vector<std::string> layer_labels;
  std::vector<int> item_token_counts;
  std::vector<int32_t> token_ids;
  std::vector<std::string> token_texts;
  std::vector<float> data;        // [num_items, num_layers, hidden_dim] FP32
};

struct SelfIEReq {
  std::vector<float> residual;    // [H]
  int inject_layer = -1;          // -1 = backend default (~20% depth)
  int max_tokens = 8;
  bool wait_lock = false;
  std::string prefix_override;    // Optional custom SelfIE/Patchscopes prefix before placeholder
  std::string suffix_override;    // Optional custom SelfIE/Patchscopes suffix after placeholder
};

struct SelfIEResult {
  std::string verbalization;
  std::vector<int32_t> token_ids;
  double latency_ms = 0.0;
};

// ── SIMD Super-SelfIE (Hyper-Fast Batched Multi-Position Concept Extraction) ─────────────────────

enum class SuperSelfIEMode : uint8_t {
  SimdVocab  = 0,  // 1-GEMM batched lm_head + contrastive hub-stripping + GPU/AVX2 top-K (~1-5ms)
  Hybrid     = 1,  // Instant SIMD vocab for ALL N positions + Patchscopes phrases on top salient basins
  Patchscope = 2,  // Full prefix-cached Patchscopes verbalization on all deduplicated basins
};

struct SuperSelfIEReq {
  std::vector<float> residuals;      // [count * hidden_dim] row-major FP32
  int count = 0;                     // Number of brane positions N
  int hidden_dim = 0;                // Model hidden dimension H
  SuperSelfIEMode mode = SuperSelfIEMode::SimdVocab;
  int top_k = 6;                     // Clean merged concept tokens per position
  int max_tokens = 8;                // Max tokens per Patchscope phrase (Hybrid / Patchscope)
  int inject_layer = -1;             // -1 = backend default
  int patchscope_limit = 8;          // Max salient basins to verbalize in Hybrid mode
  float contrastive_alpha = 0.70f;   // Batch-mean logit hub-stripping strength [0..1]
  float dedup_cos_thresh = 0.94f;    // Pairwise cosine basin deduplication threshold
  bool subtract_batch_mean = false;  // Peel shared batch centroid from residuals before projection
  float mean_peel_weight = 0.65f;    // Strength of optional residual mean peeling
  bool wait_lock = false;
};

struct SuperSelfIEToken {
  int32_t token_id = 0;
  std::string text;
  float prob = 0.0f;
  float logit = 0.0f;
  float contrastive_logit = 0.0f;
};

struct SuperSelfIEPositionResult {
  int index = 0;
  int basin_id = 0;
  std::string label;             // Best concept label (Patchscope phrase if available, else SIMD label)
  std::string simd_label;        // Instant atlas-free SIMD vocab concept label
  std::string patchscope_label;  // Optional Patchscope verbalization for this basin
  float confidence = 0.0f;       // Top merged token probability mass
  float entropy = 0.0f;          // Shannon entropy (nats) of contrastive distribution
  float peak_logit = 0.0f;       // Peak contrastive logit
  float saliency = 0.0f;         // 1 - cos(rep, batch_centroid)
  std::vector<SuperSelfIEToken> top_tokens;
};

struct SuperSelfIEResult {
  std::vector<SuperSelfIEPositionResult> positions;
  int unique_basins = 0;
  int patchscope_decoded = 0;
  std::string method;            // "simd_contrastive_lm_head" | "hybrid_simd_patchscope" | "simd_patchscope"
  double prep_ms = 0.0;
  double gemm_ms = 0.0;
  double simd_ms = 0.0;
  double patchscope_ms = 0.0;
  double total_ms = 0.0;
  double positions_per_sec = 0.0;
};

// ── Universal Logit Lens ──────────────────────────────────────────────────────────────────────────

struct LogitLensReq {
  Prompt prompt;
  std::vector<int> layers;        // Empty => all layers (or backend-selected dense stride)
  int top_k = 8;
  std::vector<int32_t> track_tokens; // Optional token IDs to track probability & rank across depth
  int max_positions = 64;         // Trailing positions to keep full matrix for
};

struct LogitLensTokenProb {
  int32_t token_id = 0;
  std::string text;
  float prob = 0.0f;
  float logit = 0.0f;
};

struct LogitLensCell {
  int layer = 0;
  int pos = 0;
  float entropy = 0.0f;
  float kl_to_final = 0.0f;
  std::vector<LogitLensTokenProb> top_k;
  std::vector<float> tracked_probs;
  std::vector<int> tracked_ranks;
};

struct LogitLensResult {
  std::vector<int> layers;
  std::vector<std::string> layer_labels;
  std::vector<int32_t> prompt_token_ids;
  std::vector<std::string> prompt_token_texts;
  std::vector<LogitLensCell> cells; // [positions * layers]
  double elapsed_ms = 0.0;
};

// ── Universal Jacobian Lens (Live GPU Directional JVP + Fitted R/S-Lens) ──────────────────────────

enum class JacobianMode : uint8_t {
  LayerSpectrum = 0,     // Top-r singular values, Lyapunov exponents, RankMe, decoded singular modes
  TokenCausal   = 1,     // [T_out, T_in] causal sensitivity ||d h_{L2,t2} / d h_{L1,t1}||_2
  ConceptLogit  = 2,     // d logits / d beta_k along steering/concept directions
  RSLensCompare = 3,     // Fitted R-Lens (J_L * x) vs S-Lens (K_L^T * x) linear transport
};

struct JacobianLensReq {
  Prompt prompt;
  JacobianMode mode = JacobianMode::LayerSpectrum;
  int src_layer = 0;
  int dst_layer = -1;             // -1 = final layer
  int token_pos = -1;             // -1 = last prompt token
  int rank = 8;                   // Number of singular modes / JVP probes (4..16)
  int top_k = 8;                  // Decoded vocab tokens per singular mode
  float eps_scale = 1e-3f;        // Central finite-difference scale relative to RMS(h)
  std::vector<SteeringSpec> probe_directions; // Used in ConceptLogit mode
  bool hub_strip = true;          // Used in RSLensCompare mode
};

struct JacobianSingularMode {
  int index = 0;
  float sigma = 0.0f;             // Singular value
  float lyapunov = 0.0f;          // log(sigma) / max(1, dst - src)
  std::vector<LogitLensTokenProb> input_vocab;   // Right singular vector v_i via lm_head
  std::vector<LogitLensTokenProb> output_vocab;  // Left singular vector u_i via lm_head
  std::vector<float> right_vec;   // Optional [H] for Autobrane W_PK concept projection
  std::vector<float> left_vec;    // Optional [H] for Autobrane W_PK concept projection
};

struct JacobianLensResult {
  JacobianMode mode = JacobianMode::LayerSpectrum;
  int src_layer = 0;
  int dst_layer = 0;
  int token_pos = 0;
  float rank_me = 0.0f;           // Effective rank exp(H(sigma^2 / sum sigma^2))
  float frobenius_est = 0.0f;
  float max_contraction = 0.0f;
  std::vector<JacobianSingularMode> modes;

  // TokenCausal matrix [num_pos, num_pos] lower-triangular flattened
  int causal_dim = 0;
  std::vector<std::string> token_texts;
  std::vector<float> causal_matrix;

  // ConceptLogit sensitivities
  struct ConceptSensitivity {
    std::string label;
    float logit_l2_norm = 0.0f;
    std::vector<LogitLensTokenProb> top_promoted;
    std::vector<LogitLensTokenProb> top_suppressed;
  };
  std::vector<ConceptSensitivity> concept_sensitivities;

  // RSLensCompare payload
  bool has_rs_pack = false;
  float vocab_skew = 0.0f;
  std::string depth_band;
  std::vector<LogitLensTokenProb> r_lens_top;
  std::vector<LogitLensTokenProb> s_lens_top;

  double elapsed_ms = 0.0;
};

// ── Universal Patched Forward (Swap / Interchange Patching & Thought Chain Causal Knockouts) ─────

struct PatchedForwardReq {
  std::vector<int32_t> token_ids;
  int patch_layer = -1;              // First layer to patch (-1 = clean unperturbed forward)
  int patch_layer_end = -1;          // Inclusive end layer (-1 => same as patch_layer)
  int patch_pos = -1;                // Token slot [0..T-1]
  std::vector<float> delta_vec;      // [H]: additive delta OR unit direction if directional_ablate
  float scale = 1.0f;                // Multiplier for delta_vec (or ablation beta when directional_ablate)
  bool directional_ablate = false;   // If true, project out positive dot(x, delta_vec) * scale * delta_vec
  std::vector<int> capture_layers;   // Layers to capture across all T tokens [K_cap, T, H]
  bool return_logits = false;        // Return exact [V] final logits at `logits_pos`
  int logits_pos = -1;               // Token position for logits (-1 => last token T - 1)
};

struct PatchedForwardResult {
  bool supported = false;
  bool used_multi_layer_stream = false;  // True when [patch_layer..patch_layer_end] was applied per layer
  int hidden_dim = 0;
  int vocab_size = 0;
  int num_tokens = 0;
  std::vector<int> captured_layers;
  std::vector<float> captured_residuals;  // [captured_layers.size(), num_tokens, hidden_dim] FP32
  std::vector<float> logits;              // [vocab_size] at logits_pos if return_logits
};

// ── Optional Backend Extensions ───────────────────────────────────────────────────────────────────

struct LoopBreathSpec {
  int breath_len = 0;            // 0 = disabled (stock continuous loop); 3 = Macro-Breath 3-pass cycles
  float beta = 0.0f;             // Bridge mix weight in [0, 1]
  int mode = 0;                  // 0 = Halpern (anchor to B1_0); 1 = Mann (chain from previous B1)
  int rank = 0;                  // 0 = pure RMS-matched sphere blend; 1..256 = low-rank affine/OT transport
  float alpha_id = 1.0f;         // Identity skip weight in affine/OT transport
  bool has_gate = false;
  float gate_b = 0.0f;
  std::string bridge_path;       // Optional saved .npz Procrustes bridge file path
  std::string bridge_lora_tag;   // Calibration LoRA tag ("base" or "lora_<name>_s<scale>")
  std::vector<float> mu_in;      // [H]
  std::vector<float> mu_out;     // [H]
  std::vector<float> A;          // [rank * H]
  std::vector<float> B_T;        // [rank * H]
  std::vector<float> gate_w;     // [H]
};

class LoopExtension {
 public:
  virtual ~LoopExtension() = default;
  virtual int loop_passes() const = 0;
  virtual std::vector<int> supported_loop_passes() const = 0;
  virtual void set_loop_passes(int passes) = 0;
  virtual bool supports_loop_breath() const { return false; }
  virtual LoopBreathSpec loop_breath() const { return {}; }
  virtual void set_loop_breath(const LoopBreathSpec& /*spec*/) {}
};

struct ChoirControlState {
  bool strand_cut = false;
  bool strand_delta_off = false;
  std::vector<std::vector<float>> hear;
  std::vector<int> value_off;
  std::vector<int> present;
  std::vector<float> mix;
  int loop_passes = 0;
  std::string loop_mode;
  float v7 = 0.0f, vrep = 0.0f, vmargin = 0.0f, veos = 0.0f;
};

class ChoirExtension {
 public:
  virtual ~ChoirExtension() = default;
  virtual std::string state_json() const = 0;
  virtual std::string set_control_json(const std::string& patch_json) = 0;
  virtual std::string run_weave_json(const std::string& req_json) = 0;
  virtual std::string run_selves_json(const std::string& req_json) = 0;
  virtual std::string run_lesion_json(const std::string& req_json) = 0;
  virtual std::string list_checkpoints_json() const = 0;
  virtual std::string switch_checkpoint_json(const std::string& rev) = 0;
};

class LoraExtension {
 public:
  virtual ~LoraExtension() = default;
  virtual LoraStatus lora_status() const = 0;
  virtual LoraStatus set_lora(const LoraLoadSpec& spec) = 0;
  virtual LoraStatus set_lora_scale(float scale) = 0;
  virtual LoraStatus clear_lora() = 0;
};

}  // namespace autobrane
