#pragma once

// Public interpretability & control-plane data structures for Whalord
// (100% schema-compatible with Qwunner/Squidling Desktop Lens Lab, Affect Lab, Lexotomy, and Space Eval).

#include <cstdint>
#include <string>
#include <vector>

namespace whalord {

struct SamplingParams {
  float temperature = 0.7f;             // 0 => greedy
  float top_p = 0.95f;
  std::int32_t top_k = 40;              // 0 => disabled
  std::uint64_t seed = 42;
  float repetition_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  std::int32_t penalty_window = 512;

  // Asymmetric Phase-Aware & Entropy-Varentropy Dynamic Temperature
  float thinking_temperature = -1.0f;   // < 0 => disabled (use `temperature` in all phases)
  bool dyn_temp = false;
  bool dyn_temp_answer_only = false;
  float dyn_temp_min = 0.15f;
  float dyn_temp_h_lo = 0.15f;
  float dyn_temp_h_hi = 1.80f;
  float dyn_temp_v_damp = 0.20f;
  bool thermal_kick = false;
  float think_anneal = 0.0f;
  std::int32_t open_think_id = 128821;  // DeepSeek-V4.1 <think>
  std::int32_t close_think_id = 128822; // DeepSeek-V4.1 </think>
};

enum class TapPoolMode : std::uint8_t {
  Last = 0,
  Mean = 1,
  MeanNoBos = 2,
};

struct SteeringSpec {
  std::string slug;
  std::string label;
  std::string opposite;
  std::string description;
  float snr = 0.0f;
  float strength = 0.0f;                // signed alpha gain (0 = neutral)
  std::int32_t layer_start = 0;         // inclusive
  std::int32_t layer_end = -1;          // inclusive (-1 => n_layers - 1)
  std::uint32_t stream_mask = 0xFu;     // bitmask over DeepSeek-V4.1's 4 Sinkhorn HC streams!
  bool rms_distributed = false;
  bool rms_matched = false;             // when true: scale additive delta by each HC stream's live coordinate RMS
  bool ablate = false;                  // legacy Affect Lab two-sided orthogonalize (h -= a*(u^T h)*u)
  bool directional_ablate = false;      // Xenobrane one-sided orthogonal ablation (dot > 0 -> h -= beta * dot * u)
  float ablate_beta = 0.0f;             // Orthogonal projection removal factor (>0; pairs with additive repulsion!)
  std::vector<float> vector;            // length H, 4*H, L*H, or L*4*H
};

struct LexotomyRule {
  std::int32_t token_id = -1;
  float bias = 0.0f;                    // negative => suppress, positive => boost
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

struct LensTokenProb {
  std::int32_t token_id = -1;
  float prob = 0.0f;
  float logit = 0.0f;
};

struct NeuronUnitReport {
  std::int32_t layer = 0;
  std::string kind;          // "moe_expert" | "shared_mlp" | "attn_hc"
  std::string unit_id;       // e.g. "L19 e47 n182 +" or "L29 s n804 +"
  std::string depth_band;    // "sensory" | "association" | "workspace" | "motor"
  std::int32_t expert = -1;  // >= 0 for MoE routed expert
  std::int32_t index = 0;    // neuron index
  std::int32_t pole = 1;     // +1 or -1
  float activation = 0.0f;   // signed SwiGLU / sublayer activation
  float router_weight = 1.0f;// routing weight (MoE) or 1.0 (shared)
  float write_norm = 0.0f;   // ||w2[:, n]|| or expert delta norm
  float effect_size = 0.0f;  // |activation| * router_weight * write_norm
  float vocab_skew = 0.0f;   // write_R logit skewness
  std::vector<LensTokenProb> write_r;
  std::vector<LensTokenProb> write_s;
};

struct VectorDecodeResult {
  std::int32_t layer = 0;
  bool used_rs_lens = false;
  bool hub_stripped = false;
  std::vector<LensTokenProb> r_pos;
  std::vector<LensTokenProb> r_neg;
  std::vector<LensTokenProb> s_pos;
  std::vector<LensTokenProb> s_neg;
};

struct TrajectoryResult {
  std::int32_t tokens = 0;
  std::int32_t layers = 0;
  std::int32_t hidden = 0;
  std::vector<std::uint16_t> layer_mix_bf16;  // [layers, tokens, hidden]
  std::vector<std::uint16_t> final_mix_bf16;  // [tokens, hidden]
  std::vector<std::uint16_t> embed_bf16;      // [tokens, hidden]
};

struct LensDepthReport {
  std::int32_t layer = 0;
  float rms = 0.0f;
  float entropy = 0.0f;
  float kl_to_final = 0.0f;
  std::vector<float> stream_rms;        // [4] DeepSeek-V4.1 4-stream Sinkhorn HC anatomy!
  std::vector<LensTokenProb> topk;
  std::vector<LensTokenProb> r_topk;
  std::vector<LensTokenProb> s_topk;
};

struct LensProbeResult {
  std::int32_t prompt_tokens = 0;
  std::string lens_mode = "logit";
  bool neuron_lens_enabled = false;
  bool used_rs_lens = false;
  bool hub_stripped = false;
  std::int32_t neuron_layer = -1;
  std::vector<LensDepthReport> depths;  // 4 depth checkpoints (L9, L19, L29, L39)
  std::vector<NeuronUnitReport> units;  // top firing MoE experts & shared-MLP neurons
};

}  // namespace whalord
