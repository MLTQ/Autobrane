#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace lechaton {

enum class MixerType : std::uint8_t {
  GDP = 0,        // 'M': Gated DeltaProduct linear attention
  SparseMQA = 1,  // '*': DSA Sparse MQA full attention (NoPE)
};

enum class FfnType : std::uint8_t {
  None = 0,   // Mixer-only block
  Dense = 1,  // '-': Clamped Squared-ReLU dense FFN
  MoE = 2,    // 'E': Shortcut Latent MoE (MXFP4 routed + shared expert)
};

enum class RouterBiasSpace : std::uint8_t {
  Score = 0,  // keys = sigmoid(logits) + bias
  Logit = 1,  // keys = logits + bias
};

struct BlockSpec {
  int block_idx = 0;       // 0..39 for Nano
  int mixer_sublayer = 0;  // Sublayer index in checkpoint ("layers.<N>.*") for mixer
  int ffn_sublayer = -1;   // Sublayer index in checkpoint for FFN (-1 if None; equals mixer_sublayer for shortcut MoE)
  MixerType mixer = MixerType::GDP;
  FfnType ffn = FfnType::None;
  bool use_sparse = false;
  bool has_indexer = false;
  int gdp_idx = -1;  // 0..num_gdp_layers-1
  int dsa_idx = -1;  // 0..num_dsa_layers-1
  int moe_idx = -1;  // 0..num_moe_layers-1
};

struct GdpConfig {
  int n_qk_heads = 24;
  int n_v_heads = 24;
  int qk_head_dim = 128;
  int v_head_dim = 64;
  int conv_kernel_size = 4;
  int num_householder = 3;
  std::string output_gate = "mamba2";
  std::string decay_activation = "softplus";
  std::optional<float> decay_lower_bound;

  int q_dim() const noexcept { return n_qk_heads * qk_head_dim; }
  int k_dim() const noexcept { return n_qk_heads * num_householder * qk_head_dim; }
  int v_dim() const noexcept { return n_v_heads * num_householder * v_head_dim; }
  int conv_dim() const noexcept { return q_dim() + k_dim() + v_dim(); }
  int out_dim() const noexcept { return n_v_heads * v_head_dim; }
};

struct DsaConfig {
  bool enabled = true;
  int topk = 2048;
  int n_heads = 4;
  int head_dim = 128;
  int rope_head_dim = 0;
  bool match_nope = true;
  bool ssmax_scaling = false;
  float norm_eps = 1e-6f;
  bool fp8_indexer = true;
  bool fp8_kv_cache = true;
  float fp8_kv_cache_scale_floor = 0.0f;
  float fp8_indexer_q_amax_floor = 1e-10f;
  float fp8_indexer_k_amax_floor = 1e-10f;
  std::vector<std::string> sharing;  // per-sublayer: "off", "full", "shared"
};

struct MoeConfig {
  int num_experts = 512;
  int num_experts_per_tok = 10;
  int num_expert_groups = 1;
  int num_expert_groups_per_tok = 1;
  float routed_scale = 3.16f;
  int expert_hidden_dim = 4096;
  int num_shared_experts = 1;
  int expert_latent_dim = 768;
  bool expert_latent_rms_norm = true;
  bool shortcut_moe_pos1 = true;
  std::string experts_fake_quant = "mxfp4";
  std::string renorm_strategy = "NORMALIZED_SIGMOID";
  bool use_load_balancing_bias = true;
  RouterBiasSpace router_bias_space = RouterBiasSpace::Score;

  // Per-expert MXFP4 byte layout (exact contiguous order in stock HF safetensors!):
  //   w1.weight [expert_hidden_dim, expert_latent_dim/2] + w1.weight_scale [expert_hidden_dim, expert_latent_dim/32]
  // + w2.weight [expert_latent_dim, expert_hidden_dim/2] + w2.weight_scale [expert_latent_dim, expert_hidden_dim/32]
  std::size_t w1_weight_bytes() const noexcept {
    return static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(expert_latent_dim / 2);
  }
  std::size_t w1_scale_bytes() const noexcept {
    return static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(expert_latent_dim / 32);
  }
  std::size_t w2_weight_bytes() const noexcept {
    return static_cast<std::size_t>(expert_latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  }
  std::size_t w2_scale_bytes() const noexcept {
    return static_cast<std::size_t>(expert_latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 32);
  }
  std::size_t expert_mxfp4_bytes() const noexcept {
    return w1_weight_bytes() + w1_scale_bytes() + w2_weight_bytes() + w2_scale_bytes();
  }
  std::size_t w1_scale_offset() const noexcept { return w1_weight_bytes(); }
  std::size_t w2_weight_offset() const noexcept { return w1_weight_bytes() + w1_scale_bytes(); }
  std::size_t w2_scale_offset() const noexcept { return w1_weight_bytes() + w1_scale_bytes() + w2_weight_bytes(); }
};

struct WideResidualConfig {
  int num_residuals = 3;
  bool wide_embedding = false;
  float write_init_scale = 0.01f;
  float retention_init = 0.999f;
  float max_forget = 0.1f;
};

struct VisionConfig {
  bool enabled = false;
  int image_token_id = 10;
  int image_break_token_id = 12;
  int image_end_token_id = 13;
  int intermediate_size = 6144;
  int num_hidden_layers = 30;
  int num_attention_heads = 16;
  int spatial_merge_size = 2;
  int hidden_size = 2048;
  int num_channels = 3;
  int image_size = 1540;
  int max_image_size = 1540;
  int patch_size = 14;
  float rope_theta = 10000.0f;
  bool add_pre_mm_projector_layer_norm = true;
  bool adapter_bias = false;
  bool projector_gelu_tanh_approximate = true;
};

struct MtpConfig {
  bool enabled = false;
  int n_layers = 1;
  int depth = 3;
  std::string norm_strategy = "megatron";
  bool is_moe = true;
  bool shortcut_moe = true;
  DsaConfig dsa;
};

struct QuantConfig {
  bool has_mxfp8_scales = false;
  int block_size_out = 1;
  int block_size_in = 32;
  bool use_ue8m0_for_qscales = true;
  bool quantize_attn_projections = true;
  bool quantize_indexer_q_projection = true;
  bool packed_mxfp4_routed_experts = true;
};

struct ModelConfig {
  int dim = 3072;
  int n_sublayers = 72;
  int head_dim = 256;
  int hidden_dim = 12288;
  int n_heads = 16;
  int n_kv_heads = 1;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;
  int vocab_size = 262144;
  bool tied_embeddings = false;
  int max_position_embeddings = 1048576;
  bool is_nope = true;
  bool residual_in_fp32 = false;
  bool unemb_logits_in_fp32 = true;
  std::string hybrid_layer_pattern;
  std::string ffn_type = "squared_relu";
  float squared_relu_tanh_clamp_scale = 16.0f;

  GdpConfig gdp;
  DsaConfig dsa;
  MoeConfig moe;
  WideResidualConfig wide_residual;
  VisionConfig vision;
  MtpConfig mtp;
  QuantConfig quant;

  std::vector<BlockSpec> blocks;
  int num_gdp_layers = 0;
  int num_dsa_layers = 0;
  int num_moe_layers = 0;
  int num_dense_ffn_layers = 0;

  static ModelConfig load_from_params_json(const std::string& path);
  static ModelConfig from_json_string(const std::string& json_str);
  static ModelConfig nemo_chonk_nano_default();
};

// Describes one routed MXFP4 expert's exact location on disk inside a safetensors shard (or packed bin).
struct ExpertDiskEntry {
  int moe_layer_idx = 0;  // 0..num_moe_layers-1 for backbone, num_moe_layers for MTP layer 0
  int expert_id = 0;
  std::uint16_t file_id = 0;
  std::uint64_t byte_offset = 0;  // Exact file offset (header + payload + tensor_start)
  std::size_t byte_size = 0;      // 3,342,336 B for Nano MXFP4
  bool is_contiguous = true;      // True if w1.w | w1.s | w2.w | w2.s are back-to-back (100% in stock Nano!)
  // Fallback offsets if ever non-contiguous in a custom checkpoint:
  std::uint16_t piece_file_id[4] = {0, 0, 0, 0};
  std::uint64_t piece_offset[4] = {0, 0, 0, 0};
  std::size_t piece_size[4] = {0, 0, 0, 0};
};

struct TensorLocation {
  std::uint16_t file_id = 0;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t file_offset = 0;  // Absolute byte offset in backing file
  std::size_t nbytes = 0;
};

struct CheckpointManifest {
  std::string model_dir;
  ModelConfig config;

  // Backing files (index matches ExpertDiskEntry::file_id and TensorLocation::file_id).
  std::vector<std::string> backing_files;
  std::vector<bool> backing_files_exist;
  std::size_t total_checkpoint_bytes = 0;
  bool weights_present_on_disk = false;

  // Full tensor directory (populated from safetensors headers when present, or index metadata).
  std::unordered_map<std::string, TensorLocation> tensors;

  // Routed MXFP4 experts indexed as [moe_layer_idx * num_experts + expert_id].
  // Includes backbone MoE layers [0..num_moe_layers-1] and optional MTP layer [num_moe_layers].
  int total_moe_layers_with_mtp = 0;
  std::vector<ExpertDiskEntry> experts;

  // Category size breakdown (exact bytes from headers or analytic estimate when only index is present).
  std::size_t routed_experts_bytes = 0;
  std::size_t mtp_experts_bytes = 0;
  std::size_t spine_gdp_bytes = 0;
  std::size_t spine_dsa_bytes = 0;
  std::size_t spine_shared_bytes = 0;
  std::size_t spine_dense_ffn_bytes = 0;
  std::size_t spine_misc_bytes = 0;
  std::size_t embed_bytes = 0;
  std::size_t lm_head_bytes = 0;
  std::size_t vision_bytes = 0;
  std::size_t mtp_spine_bytes = 0;

  const ExpertDiskEntry& expert(int moe_layer_idx, int expert_id) const {
    return experts[static_cast<std::size_t>(moe_layer_idx) * static_cast<std::size_t>(config.moe.num_experts) +
                   static_cast<std::size_t>(expert_id)];
  }
};

CheckpointManifest load_checkpoint_manifest(const std::string& model_dir);

}  // namespace lechaton
