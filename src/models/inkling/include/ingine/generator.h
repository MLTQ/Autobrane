// The token generator interface the server drives (mirror of engine.Engine.generate). CUDA-free so the
// scheduler, the HTTP layer and their tests build without the model; ingine_model implements make_generator.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {

struct Sampling {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 1.0f;
  int top_k = 0;  // 0 => disabled
  std::optional<uint64_t> seed;
  // Standard anti-repetition penalties (1.0 / 0.0 / 0.0 => disabled, 0% overhead on fast path).
  float repetition_penalty = 1.0f;  // (0, 2.0]; >1 penalizes repeated tokens
  float frequency_penalty = 0.0f;   // [-2.0, 2.0]; subtracts frequency_penalty * count
  float presence_penalty = 0.0f;    // [-2.0, 2.0]; subtracts presence_penalty if token appeared
  int penalty_window = 512;         // trailing generated tokens considered (1..1024)
  // DRY (Don't Repeat Yourself) sequence-continuation penalty (0 => off unless repeat_guard engages).
  float dry_multiplier = 0.0f;      // [0, 10.0]
  float dry_base = 1.75f;           // [1.0, 4.0]
  int dry_allowed_length = 2;       // >= 1
  int dry_penalty_last_n = 512;     // >= 0
  // Automatic repetition-loop guard: watches for contiguous cycles, escapes with DRY + cycle-token bans,
  // and hard-stops if a degenerate cycle still persists (automatically off during forced replay).
  bool repeat_guard = true;
  // Phase-aware temperature & live GPU Entropy-Varentropy dynamic thermal controller:
  //   thinking_temperature >= 0: temperature inside <|content_thinking|> (200008), cooling to `temperature`
  //                              after <|content_text|> (200004). Negative => disabled (uses `temperature`).
  //   dyn_temp: per-token GPU controller adapting T in [dyn_temp_min, phase_temp] from exact logit Shannon
  //             entropy H and varentropy V (100% CUDA-Graph & --spec-tree lossless).
  //   thermal_kick: smooth repetition-pressure thermal ramp inside thinking (breaks ruts before loops lock in).
  float thinking_temperature = -1.0f;
  bool dyn_temp = false;
  bool dyn_temp_answer_only = false;  // keep <think> uniformly warm; apply Entropy-Varentropy cooling only in answer
  float dyn_temp_min = 0.20f;
  float dyn_temp_h_lo = 0.15f;
  float dyn_temp_h_hi = 2.50f;
  float dyn_temp_v_damp = 0.20f;
  bool thermal_kick = false;
  // Continuous thinking-budget cap (-1 = unlimited; >0 = gracefully emit think_close_ids when cap is reached).
  int max_think_tokens = -1;
  std::vector<int32_t> think_close_ids;
  // Teacher-forced replay (test/benchmark only; empty = off): generate() emits exactly these tokens
  // (max_new_tokens is capped at their count), running its real loop along them: plain decoding samples as
  // usual and then takes the forced token; speculative decoding accepts a draft iff it equals the forced token
  // and continues with the forced token after the accepted run. Fills GenerateStats::spec_trace.
  std::span<const int32_t> forced;
};

// The token whose embedding an image token replaces (<|unused_200054|>, the chat template's image placeholder).
inline constexpr std::int32_t IMAGE_PLACEHOLDER_ID = 200054;
// Placeholder token for mid-layer latent bus injections (<|unused_200055|>).
inline constexpr std::int32_t LATENT_PLACEHOLDER_ID = 200055;

// Where along a layer a mid-layer latent patch is scattered or captured.
// For Inkling-2-Mini (6 pre-loop layers L0..5, recurrent loop L6..17):
//   - (layer=5, PostLayer) is the B1 block state entering L6 across all loop passes and read by L7..23 + head.
//   - (layer=5, PreLayer)  is the residual state entering L5 (also populates L5's full-attention KV cache).
enum class PatchPoint : std::int32_t {
  PreLayer = 0,
  PostLayer = 1,
};

// One mid-layer latent injection spanning `count` consecutive placeholder tokens starting at `pos`.
// `bf16` holds `count * 2304` raw bfloat16 values in row-major [count, 2304] order.
struct PromptPatch {
  int pos = 0;
  int count = 0;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  std::shared_ptr<const std::vector<std::uint16_t>> bf16;
};

// Deterministic FNV-1a content hash & negative token id for a PromptPatch slot (for KV prefix caching).
inline std::uint64_t hash_prompt_patch(const PromptPatch& patch) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(0x4C35425553504154ull);
  mix(static_cast<std::uint64_t>(patch.layer));
  mix(static_cast<std::uint64_t>(patch.point));
  mix(static_cast<std::uint64_t>(patch.count));
  if (patch.bf16) {
    for (std::uint16_t b : *patch.bf16) mix(b);
  }
  return h;
}

inline std::int32_t latent_patch_token_id(std::uint64_t hash, int slot_index) {
  std::uint64_t h = hash ^ (std::uint64_t(slot_index) * 0x9e3779b97f4a7c15ull) ^ 0x517cc1b727220a95ull;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  const std::uint32_t mag = static_cast<std::uint32_t>(h & 0x7ffffffeu) | 1u;
  return -static_cast<std::int32_t>(mag);
}

// One image of a prompt. The chat template marks an image with one placeholder token; the prompt holds
// tokens() ids in its place, one per 40x40-pixel tile in raster order, whose embeddings the vision tower
// computes from the pixels. These ids are negative (never a vocabulary id) and a function of the image
// content and the tile index (image::token_id), so prompts compare equal exactly when their images do.
struct PromptImage {
  int pos = 0;                                           // prompt position of the image's first token
  int height = 0, width = 0;                             // pixels
  std::shared_ptr<const std::vector<std::uint8_t>> rgb;  // [height, width, 3]
  [[nodiscard]] int rows() const { return (height + 39) / 40; }
  [[nodiscard]] int cols() const { return (width + 39) / 40; }
  [[nodiscard]] int tokens() const { return rows() * cols(); }
};

// A prompt: token ids, images, and mid-layer latent patches, each in position order without overlap.
struct Prompt {
  std::span<const std::int32_t> ids;
  std::span<const PromptImage> images = {};
  std::span<const PromptPatch> patches = {};
};

// How the prompt reused the state of earlier requests (reused_tokens were not prefilled again).
enum class Reuse {
  None,        // empty state, the whole prompt prefilled
  Extend,      // the prompt extends the tokens in the state (previous prompt + processed generated tokens)
  Checkpoint,  // restored the checkpoint taken after the previous prompt's prefill (a prefix of this prompt)
  Parked,      // restored a parked conversation's checkpoint (a prefix of this prompt; RuntimeOptions::park_mb)
};
inline const char* to_string(Reuse reuse) {
  switch (reuse) {
    case Reuse::Extend: return "extend";
    case Reuse::Checkpoint: return "checkpoint";
    case Reuse::Parked: return "parked";
    default: return "none";
  }
}

// One speculative round of a forced replay: verify width, accepted drafts, the drafts that would have been
// accepted had all 7 been verified, and GPU time of the round's verify (+ acceptance) and of its draft.
struct SpecRoundRecord {
  int width = 0, accepted = 0, accepted_all = 0;
  float verify_ms = 0, draft_ms = 0;
};

struct GenerateStats {
  int prompt_tokens = 0, reused_tokens = 0, generated_tokens = 0;
  Reuse reuse = Reuse::None;
  double prefill_seconds = 0, decode_seconds = 0;
  int spec_rounds = 0, spec_accepted = 0;
  std::vector<SpecRoundRecord> spec_trace;  // forced replay only
  // Images: tokens of the prompt's images, how many images the vision tower encoded for this request (those
  // not inside the reused prefix) and its time (part of prefill_seconds).
  int image_tokens = 0, images_encoded = 0;
  double vision_seconds = 0;
};

struct RuntimeOptions {
  int primary_device = -1;                    // explicit primary CUDA device id (-1 = auto)
  int sidecar_device = -1;                    // explicit secondary CUDA device id (-1 = auto)
  std::filesystem::path model_dir, ablation;  // empty ablation: original model
  std::filesystem::path es_weights;           // optional ES evolved weights overlay (.safetensors)
  int loop_passes = 3;                        // mid-stack loop passes for L6..17 (3 default, 4 or 5 for deeper thinking)
  int max_ctx = 65536;
  // Tokens per prefill chunk. 3072 (the largest the sliding attention takes) reads a long prompt 6-10% faster
  // than 2048 for 0.38 GB more scratch; 1024 saves ~0.75 GB of primary GPU scratch.
  int prefill_chunk = 3072;
  // Max global ring slots for the DSpark speculative drafter (<= 65536; 8192 saves ~0.24 GB with zero target loss).
  int draft_ctx = 65536;
  bool dense_fp8 = true, kv_fp8 = false, kv_tq4 = false, kv_loopdelta = false, kv_sidecar = false, kv_field = false,
       spec = false, spec_tree = false;
  // Fixed-memory Semantic Gravity Field (--kv-field) configuration:
  //   field_wells:        merged gist wells per KV head per full visit (default 2048)
  //   field_anchor:       exact leading anchor tokens never merged or evicted (default 64)
  //   field_recall_slots: Tier 2 Orbital Recall KV pool slots per turn (default 512; 0 disables Tier 2)
  int field_wells = 2048;
  int field_anchor = 64;
  int field_recall_slots = 512;
  // Keep embed.weight (0.93 GB BF16) in pinned CPU RAM via zero-copy PCIe reads (bit-exact, <2 us/step).
  bool embed_cpu = false;
  // Requantize up to N of the 4 MXFP8 MoE layers (L20..23) to NVFP4 on load (0 = off, 3 = L20..22, 4 = L20..23).
  int experts_fp4 = 0;
  // Optional compressed MoE expert pack (.safetensors with VQ2/OQ3/NVFP4 per-layer expert overrides + codebooks).
  std::filesystem::path experts_quant;
  float spec_threshold = 0.8f;
  // Conversation parking: device memory (MiB) for the checkpoints of conversations displaced by another
  // one, least recently used evicted, all released when a device allocation fails; 0 disables; negative:
  // min(3072, free memory after start-up - 4096), at least 0.
  int park_mb = -1;
  // Image input: load the vision tower (636 MB of the checkpoint, resident) and accept prompts with images.
  bool vision = false;
  // Opt-in AF_UNIX SOCK_DGRAM socket path to stream live residual taps per step; empty = off.
  std::string tap_socket;
  // When true (with tap_socket), stream all 8 full-attention loop visits (V5,V11,V17,V23,V29,V35,V41,D3_final)
  // in ITAP v1 (num_taps = 8) for the 3D Xenobrane Cortical Brane Stack; false keeps legacy 4-tap ITAP.
  bool tap_all_visits = false;
  // Optional initial affect/concept steering vector (.safetensors) & signed strength.
  std::filesystem::path steering;
  float steering_strength = 0.0f;
  // Optional initial L5 Modality Bus Ridge adapter (.safetensors) and frozen Whisper encoder (.safetensors).
  std::filesystem::path audio_adapter;
  std::filesystem::path audio_encoder;
  // Optional Stranded Multi-Filament Euler Crown-Tori overlay (.safetensors created by squidling-crown).
  std::filesystem::path crown_tori;
  // Optional PEFT LoRA adapter (directory with adapter_config.json + adapter_model.safetensors, or .safetensors file).
  std::filesystem::path lora_path;
  float lora_scale = 1.0f;           // Multiplier on top of PEFT alpha/r (0.0 => base model bypass)
  std::string lora_mode = "runtime"; // "runtime" (FP8/BF16 side-branch + live scale) | "merge" (0 B steady VRAM)
  std::string lora_dtype = "auto";   // "auto" (BF16 dense + FP8 MoE) | "fp8" | "bf16"
  // Start unloaded (0 B GPU VRAM allocated until Generator::load() is called).
  bool start_unloaded = false;
};

struct SteeringLayerSpec {
  std::string path;           // .safetensors with steer.bias [V, H] and/or steer.cohen_d [V, H]
  float strength = 0.0f;      // signed multiplier (-3.0 .. +3.0); 0 = off
  std::string mode = "both";  // "both" | "bias" | "neurons"
  int top_k = 512;            // top-K |cohen_d| neurons per concept when mode uses sparse neurons
  int visit_min = 0;          // inclusive visit range filter
  int visit_max = 71;         // inclusive visit range filter
};

struct SteeringConfig {
  std::vector<SteeringLayerSpec> layers;
};

// Interactive Xenobrane Concept Sculpting / Global Excitation & Orthogonal Ablation Pin.
// Composes cleanly with Affect Lab `SteeringConfig` without clobbering it.
struct SculptPinSpec {
  std::string id;
  std::string label;
  float strength = 0.0f;            // calibrated raw additive strength across [visit_start, visit_end]
  float ui_strength = 0.0f;         // raw UI slider value [-2.5 .. +2.5]
  int visit_start = 18;             // inclusive visit index [0..num_visits-1] (~40%-70% depth)
  int visit_end = 35;               // inclusive visit index [0..num_visits-1]
  bool rms_distributed = true;      // divide additive strength by sqrt(n_visits)
  bool directional_ablate = false;  // when true: strip positive projection along unit-L2 vector via ablate_beta
  float ablate_beta = 0.0f;         // orthogonal projection removal factor (>0)
  std::vector<float> vector;        // [H] unit-RMS direction (re-normalized to unit-L2 for ablation)
};

// Counterfactual branch-and-steer options:
// Prefills tokens [0..N-2] cleanly under base steering (Affect Lab + locked sculpt pins) with
// `suppress_prefill_taps` active so desktop preserves original tokens 0..t, switches to
// `base + branch_pins` at the exact paused token N-1, then either holds them (`impulse_only=false`)
// or releases back to base steering immediately (`impulse_only=true`).
struct BranchSteerOptions {
  std::vector<SculptPinSpec> branch_pins;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
  std::vector<std::int32_t> divider_tokens;  // optional ITOK divider pushed before forked decode tokens
};

// Live zero-restart Vocab Surgery ("Lexotomy") on W_U (unembed, "Mouth") and W_E (embed, "Ears").
// Supports multiplicative 1-row/2-row CoT compute control, tail-lexicon scaling, W_U row-grafting,
// W_E semantic aliasing / unused-slot implants, and asymmetric language firewalls (< 1 ms, reversible).
struct LexotomyOp {
  std::string kind;               // "wu_scale" | "wu_graft" | "we_scale" | "we_blend"
  std::string label;              // optional human-readable tag (e.g. "De-Slopify", "US->UK")
  std::vector<std::int32_t> ids;  // target token ids for wu_scale / we_scale
  std::int32_t src = -1;          // source token id for wu_graft / we_blend
  std::int32_t dst = -1;          // destination token id for wu_graft / we_blend
  float alpha = 1.0f;             // scale multiplier (wu_scale/we_scale), dst gain (wu_graft), blend weight (we_blend)
  float beta = 0.0f;              // residual source scale for wu_graft (0 = exact substitution)
};

struct LexotomyConfig {
  float cot_alpha = 1.0f;        // 1-Row CoT exit knob on W_U[200010] (<|end_message|>): 0.6 Deep .. 3.2 Turbo
  float cot_think_blend = 0.0f;  // 2-Row Dual-Interface knob: W_E[200008] <- (1-b)*W_E[200008] + b*W_E[200004]
  std::vector<LexotomyOp> ops;
};

struct LexotomyStats {
  int wu_rows_modified = 0;
  int we_rows_modified = 0;
  double apply_ms = 0.0;
  bool pending = false;
};

// --------------------------------------------------------------------------------------- L5 Modality Bus

struct BusAdapterInfo {
  bool loaded = false;
  bool encoder_loaded = false;
  std::string adapter_path;
  std::string encoder_path;
  std::string encoder_kind;  // e.g. "whisper"
  std::string label;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  int d_in = 0;
  int d_out = 2304;
  float ridge_alpha = 0.0f;
  int n_train = 0;
  float val_cos = 0.0f;
  float val_r2 = 0.0f;
  double load_ms = 0.0;
  std::string error;
};

struct BusCaptureRequest {
  std::vector<std::int32_t> prompt_ids;
  std::vector<PromptPatch> patches;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  std::vector<int> positions;           // empty => capture all prompt positions
  std::vector<std::int32_t> logit_ids;  // optional token ids whose next-token logits to return
};

struct BusCaptureResult {
  bool ok = false;
  std::string error;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int rows = 0;
  int hidden = 2304;
  std::vector<std::uint16_t> bf16;      // [rows * hidden]
  std::vector<float> logit_values;      // matching request.logit_ids
  std::vector<std::int32_t> top_ids;    // top-8 next-token ids
  std::vector<float> top_logits;        // top-8 next-token logits
  double capture_ms = 0.0;
};

struct BusOracleProbe {
  std::string name;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  double oracle_margin = 0.0;
  double patched_margin = 0.0;
  double null_margin = 0.0;
  double recovery = 0.0;  // (patched - null) / (oracle - null)
  double flip_acc = 0.0;  // fraction of symmetric pairs correctly flipped
};

struct BusOracleResult {
  bool ok = false;
  std::string error;
  int n_pairs = 0;
  double elapsed_ms = 0.0;
  std::vector<BusOracleProbe> probes;
};

struct BusFitSample {
  std::string text;
  std::vector<std::int32_t> prompt_ids;  // tokenized text prompt; target span is [span_begin, span_end)
  int span_begin = 0;
  int span_end = 0;
  std::string audio_path;                // optional WAV path
  std::vector<float> pcm16k;             // optional in-memory 16kHz mono PCM [-1, 1]
};

struct BusFitRequest {
  std::string encoder_path;
  std::string out_path;
  std::string label;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  float ridge_alpha = 0.0f;  // <= 0 => automatic GCV / validation grid search
  bool auto_load = true;
  std::vector<BusFitSample> samples;
};

struct BusFitResult {
  bool ok = false;
  std::string error;
  std::string adapter_path;
  std::string encoder_path;
  std::string label;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  int n_train = 0;
  int n_val = 0;
  float ridge_alpha = 0.0f;
  float val_cos = 0.0f;
  float val_r2 = 0.0f;
  double encode_ms = 0.0;
  double capture_ms = 0.0;
  double solve_ms = 0.0;
  double total_ms = 0.0;
};

struct BusAudioEncodeResult {
  bool ok = false;
  std::string error;
  PromptPatch patch;
  int chunks = 1;
  bool placebo = false;
  double duration_sec = 0.0;
  double encode_ms = 0.0;
  float l5_rms = 0.0f;
};

struct CrownToriControl {
  bool enabled = true;
  int passes = 6;
  bool cut_links = false;
  bool mix_auto = true;
  std::array<float, 4> mix = {0.25f, 0.25f, 0.25f, 0.25f};
  std::array<float, 16> hear = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  std::array<int, 4> value_off = {0, 0, 0, 0};
  std::string path;  // optional hot-load path
};

struct CrownToriStatus {
  bool loaded = false;
  bool enabled = false;
  int passes = 6;
  std::string mode = "post-l23";  // "post-l23" or "deep-l18"
  std::string path;
  std::array<std::string, 4> aliases = {"Analyst", "Builder", "Critic", "Synthesizer"};
  std::array<float, 4> last_merge_w = {0.25f, 0.25f, 0.25f, 0.25f};
  std::array<float, 20> last_link_mass{};
  float expert_overlap = 1.0f;
  std::array<std::array<int, 8>, 4> expert_top_ids{};
  CrownToriControl control;
  std::string error;
};

struct LoraLoadRequest {
  std::filesystem::path path;
  float scale = 1.0f;
  std::string mode = "runtime";   // "runtime" | "merge"
  std::string dtype = "auto";     // "auto" | "fp8" | "bf16"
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

struct DecisionQuestionTokens {
  std::vector<std::int32_t> suffix_tokens;
  std::vector<std::vector<std::int32_t>> option_token_ids;
};

struct DecisionQuestionLogits {
  std::vector<float> option_logits;
  float full_logsumexp = 0.0f;
};

struct DecisionBatchResult {
  std::int32_t prefix_tokens = 0;
  std::int32_t reused_prefix_tokens = 0;
  std::int32_t question_tokens = 0;
  int loop_passes = 0;
  double prefix_ms = 0.0;
  double questions_ms = 0.0;
  std::vector<DecisionQuestionLogits> questions;
};

struct TrajectoryResult {
  int num_taps = 0;
  int tokens = 0;
  int hidden = 2304;
  int loop_passes = 3;
  std::vector<std::string> tap_names;
  std::vector<std::uint16_t> bf16;  // [num_taps, tokens, hidden] row-major BF16 (when as_fp32 == false)
  std::vector<float> fp32;          // [num_taps, tokens, hidden] row-major FP32 (when as_fp32 == true)
};

// Macro-Breath re-entry bridge configuration for multi-cycle looped inference (e.g. 2x3 = 6 or 3x3 = 9 passes).
// When breath_len == 0 (default), Inkling runs stock continuous looping with zero overhead.
// When breath_len > 0 (typically 3), every p % breath_len == 0 (p > 0) starts a fresh un-gated p0 cycle:
//   - Fresh TQ4 KV anchors and local_p = p % breath_len ablation rows.
//   - E[p - 1] is transported via optional rank-R Bures-Wasserstein / affine operator on the unit sphere and
//     RMS-matched blended with B1_0 (Halpern, mode=0) or previous B1 (Mann, mode=1) at strength `beta`.
//   - beta == 0.0 reproduces stock single-breath (P = breath_len) output bit-for-bit.
struct LoopBreathConfig {
  int breath_len = 0;            // 0 = disabled (stock continuous loop); 1..MAX_PASSES = cycle length (3 canonical)
  float beta = 0.0f;             // Bridge mix weight in [0, 1]
  int mode = 0;                  // 0 = Halpern (anchor to original B1_0); 1 = Mann (chain from previous breath's B1)
  int rank = 0;                  // 0 = pure RMS-matched sphere blend; 1..256 = low-rank affine/OT transport
  float alpha_id = 1.0f;         // Identity skip coefficient in u_ot = alpha_id * (u_e - mu_in) + mu_out + B_T^T (A (u_e - mu_in))
  bool has_gate = false;         // Optional sigmoid state gate g = sigmoid(<gate_w, u_e - mu_in> + gate_b)
  float gate_b = 0.0f;
  std::vector<float> mu_in;      // [H] optional centering mean of unit-normalized E[p-1]
  std::vector<float> mu_out;     // [H] optional target mean of unit-normalized B1
  std::vector<float> A;          // [rank * H] row-major down-projection
  std::vector<float> B_T;        // [rank * H] row-major transposed up-projection
  std::vector<float> gate_w;     // [H] optional gate vector
};

// Patchscopes / SelfIE live residual peak concept decode result.
struct PeakDecodeResult {
  std::vector<std::int32_t> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int inject_block = 5;
  bool reused_prefix = false;
};

struct ExternalTapSink {
  std::function<void(std::span<const std::uint16_t> taps_bf16, std::int32_t num_taps,
                     std::int32_t hidden_dim, std::uint16_t phase, std::int32_t token_id,
                     std::int32_t pos, std::uint16_t spec_accepted, std::uint16_t spec_width,
                     std::uint32_t meta_packed)>
      emit_host_bf16;
  std::function<void(std::uint16_t phase, std::int32_t pos,
                     std::span<const std::int32_t> tokens)>
      emit_tokens;
  std::function<void(std::uint16_t phase, std::int32_t token_id, std::int32_t pos,
                     float entropy_nats, float top1_prob, float top2_margin,
                     float varentropy, float eff_temp, float selected_prob,
                     std::uint32_t flags)>
      emit_logits;
  std::function<void(std::int32_t pos)> emit_idle;

  explicit operator bool() const noexcept { return static_cast<bool>(emit_host_bf16); }
};

class Generator {
 public:
  virtual ~Generator() = default;
  virtual std::string model_id() const = 0;  // "inkling-2-mini-abliterated" with an ablation, else "inkling-2-mini"
  virtual int max_model_len() const = 0;     // = max_ctx
  // One request at a time. Emits sampled tokens in order through on_tokens (a speculative round emits several);
  // stops after a token in stop_ids, after max_new_tokens, or when on_tokens returns false (cancel).
  // Throws std::invalid_argument when the prompt does not fit max_ctx (reserve as engine.py does).
  virtual GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;
  // The same for a prompt with images and/or mid-layer latent patches.
  virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    if (!prompt.images.empty()) throw std::invalid_argument("this generator does not take images");
    if (!prompt.patches.empty()) throw std::invalid_argument("this generator does not take latent patches");
    return generate(prompt.ids, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  virtual bool supports_images() const { return false; }
  virtual bool supports_bus() const { return false; }
  // Hot-swap live affect/concept steering vectors & sparse neuron gains (<0.1ms GPU upload, zero restart).
  virtual void set_steering(const SteeringConfig& cfg) { (void)cfg; }
  virtual SteeringConfig get_steering() const { return {}; }
  // Hot-swap persistent Xenobrane concept sculpt locks (composes cleanly with Affect Lab steering!).
  virtual void set_sculpt_locks(const std::vector<SculptPinSpec>& pins) { (void)pins; }
  virtual std::vector<SculptPinSpec> get_sculpt_locks() const { return {}; }
  // Counterfactual branch-and-steer generation from an exact paused token position.
  virtual GenerateStats generate_branch(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                        std::span<const int32_t> stop_ids, const BranchSteerOptions& branch_opts,
                                        const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    (void)branch_opts;
    return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  // Hot-swap live Vocab Surgery ("Lexotomy") on W_U and W_E (<1ms, 100% reversible, CUDA-graph safe).
  virtual LexotomyStats set_lexotomy(const LexotomyConfig& cfg) { (void)cfg; return {}; }
  virtual LexotomyConfig get_lexotomy() const { return {}; }
  virtual LexotomyStats get_lexotomy_stats() const { return {}; }
  // L5 Modality Bus: adapter hot-swap, native audio encoding, layer activation capture, and closed-form Ridge fitting.
  virtual BusAdapterInfo set_bus_adapter(const std::string& adapter_path, const std::string& encoder_path = {}) {
    (void)adapter_path;
    (void)encoder_path;
    BusAdapterInfo info;
    info.error = "modality bus not supported by this generator";
    return info;
  }
  virtual BusAdapterInfo get_bus_adapter() const { return {}; }
  virtual BusAudioEncodeResult encode_bus_audio(std::span<const float> pcm16k, int chunks = 1, bool placebo = false) {
    (void)pcm16k;
    (void)chunks;
    (void)placebo;
    BusAudioEncodeResult r;
    r.error = "modality bus not supported by this generator";
    return r;
  }
  virtual BusAudioEncodeResult encode_bus_audio_bytes(std::span<const std::uint8_t> bytes, std::string_view format,
                                                      int chunks = 1, bool placebo = false) {
    (void)bytes;
    (void)format;
    (void)chunks;
    (void)placebo;
    BusAudioEncodeResult r;
    r.error = "modality bus not supported by this generator";
    return r;
  }
  virtual std::vector<std::uint8_t> make_bus_test_wav(std::string_view preset) const {
    (void)preset;
    return {};
  }
  virtual std::string default_bus_encoder_path() const { return {}; }
  virtual std::vector<std::pair<std::string, std::vector<float>>> make_bus_builtin_corpus(int seed = 42) const {
    (void)seed;
    return {};
  }
  virtual BusCaptureResult capture_bus(const BusCaptureRequest& req) {
    (void)req;
    BusCaptureResult r;
    r.error = "modality bus capture not supported by this generator";
    return r;
  }
  virtual BusFitResult fit_bus_adapter(const BusFitRequest& req) {
    (void)req;
    BusFitResult r;
    r.error = "modality bus fitting not supported by this generator";
    return r;
  }
  // Hot-swap live Stranded Multi-Filament Euler Crown-Tori controls (<0.05ms GPU update for mix/hear/cut/enabled).
  virtual CrownToriStatus get_crown_tori() const { return {}; }
  virtual CrownToriStatus set_crown_tori(const CrownToriControl& ctrl) {
    (void)ctrl;
    CrownToriStatus s;
    s.error = "crown tori not supported by this generator";
    return s;
  }
  // Hot-swap runtime PEFT LoRA adapters and live scale slider (<0.05ms scale update, ~0.5-1.5s hot-swap).
  virtual LoraStateInfo get_lora() const { return {}; }
  virtual LoraStateInfo set_lora(const LoraLoadRequest& req) {
    (void)req;
    LoraStateInfo s;
    s.error = "lora not supported by this generator";
    return s;
  }
  virtual LoraStateInfo set_lora_scale(float scale) {
    (void)scale;
    LoraStateInfo s;
    s.error = "lora not supported by this generator";
    return s;
  }
  virtual LoraStateInfo clear_lora() { return {}; }
  // GPU residency lifecycle (serialized with generate() by Scheduler; default: always resident).
  virtual bool is_loaded() const { return true; }
  virtual void load() {}
  virtual void unload() {}
  // Zero-output-token shared-prefix decision scorer (supports text + Vision images + L5 audio patches!).
  virtual DecisionBatchResult score_decision_batch(
      const Prompt& prefix,
      const std::vector<DecisionQuestionTokens>& questions,
      bool reuse_prefix = true) {
    (void)prefix;
    (void)questions;
    (void)reuse_prefix;
    throw std::runtime_error("score_decision_batch not supported by this generator");
  }
  // Raw all-token residual trajectory extraction across model depths (no chat template, no decode).
  // `visits`: empty => canonical 4 taps [D0_L5, D1_L11p1, D2_L17p(P-1), D3_final];
  //           non-empty => explicit visit indices in [0, num_visits) or -1 for D3_final.
  // Returns [num_taps, T, H] in BF16 (default) or FP32 (`as_fp32 == true`).
  virtual TrajectoryResult extract_trajectory(std::span<const std::int32_t> prompt_ids,
                                              std::span<const int> visits = {},
                                              bool as_fp32 = false,
                                              bool apply_steering = false) {
    (void)prompt_ids;
    (void)visits;
    (void)as_fp32;
    (void)apply_steering;
    throw std::runtime_error("extract_trajectory not supported by this generator");
  }
  virtual int hidden_dim() const { return 2304; }
  virtual int loop_passes() const { return 3; }
  virtual void set_loop_passes(int passes) { (void)passes; }
  virtual LoopBreathConfig loop_breath() const { return {}; }
  virtual void set_loop_breath(const LoopBreathConfig& cfg) { (void)cfg; }
  virtual int primary_device_id() const { return -1; }
  virtual int sidecar_device_id() const { return -1; }
  virtual int kv_used_tokens() const { return 0; }
  virtual void set_tap_socket(const std::string& path, bool all_visits = false) {
    (void)path;
    (void)all_visits;
  }
  virtual void set_external_tap_sink(const ExternalTapSink* sink, bool all_visits = false) {
    (void)sink;
    (void)all_visits;
  }
  virtual void set_logit_biases(std::span<const std::int32_t> token_ids, std::span<const float> biases) {
    (void)token_ids;
    (void)biases;
  }
  virtual double eval_nll(std::span<const std::int32_t> tokens) {
    (void)tokens;
    throw std::runtime_error("eval_nll not supported by this generator");
  }
  virtual std::vector<float> project_residuals_to_logits(std::span<const float> residuals_f32, int num_rows) {
    (void)residuals_f32;
    (void)num_rows;
    throw std::runtime_error("project_residuals_to_logits not supported by this generator");
  }
  // Exact GPU forward pass with optional additive perturbation `hid[tok_pos] += scale * delta_vec` at `src_visit`.
  // Captures `dst_visit` residual at `tok_pos` (dst_visit == -1 captures post-final-norm residual), optionally all
  // positions at `dst_visit` (`out_all_dst` [T * H]), and optionally last-token logits (`out_logits` [UNPADDED_VOCAB]).
  virtual std::vector<float> eval_perturbed_layer(std::span<const std::int32_t> ids, int src_visit, int dst_visit,
                                                  int tok_pos, std::span<const float> delta_vec, float scale,
                                                  std::vector<float>* out_all_dst = nullptr,
                                                  std::vector<float>* out_logits = nullptr) {
    (void)ids;
    (void)src_visit;
    (void)dst_visit;
    (void)tok_pos;
    (void)delta_vec;
    (void)scale;
    (void)out_all_dst;
    (void)out_logits;
    throw std::runtime_error("eval_perturbed_layer not supported by this generator");
  }
  // Localized Patchscopes / SelfIE: injects a unit-RMS residual vector at `inject_block` (-1 post-embed,
  // 0..num_visits-1 post-visit) on `placeholder_id` inside a cached few-shot prefix, then greedily decodes
  // a short concept label without emitting ITAP/ITOK taps or applying steering.
  virtual PeakDecodeResult decode_patchscope(std::span<const std::int32_t> prefix_ids,
                                             std::int32_t placeholder_id,
                                             std::span<const std::int32_t> suffix_ids,
                                             std::span<const float> residual_vec,
                                             int inject_block,
                                             int max_new_tokens,
                                             float patch_scale,
                                             float patch_blend,
                                             std::span<const std::int32_t> stop_ids,
                                             std::int32_t newline_id = -1,
                                             std::int32_t think_open_id = -1) {
    (void)prefix_ids;
    (void)placeholder_id;
    (void)suffix_ids;
    (void)residual_vec;
    (void)inject_block;
    (void)max_new_tokens;
    (void)patch_scale;
    (void)patch_blend;
    (void)stop_ids;
    (void)newline_id;
    (void)think_open_id;
    throw std::runtime_error("decode_patchscope not supported by this generator");
  }
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options);  // the model (ingine_model)

}  // namespace ingine::model
