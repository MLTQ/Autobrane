#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mask {

enum class CheckpointFormat : std::uint8_t {
  BF16 = 0,
  INT4_FRAC_Q4 = 1,  // Muse-Glimmer-1.5-30B-INT4: fractional_q4 gs=256 (text) + int4_affine/int8_sym gs=32 (vision)
  NVFP4 = 2,         // Muse-Glimmer-1.5-30B-NVFP4: ModelOpt NVFP4 gs=16 (text + vis fc1) + MXFP8 (vis attn/fc2)
};

inline const char* checkpoint_format_name(CheckpointFormat f) noexcept {
  switch (f) {
    case CheckpointFormat::BF16: return "bf16";
    case CheckpointFormat::INT4_FRAC_Q4: return "int4_fractional_q4";
    case CheckpointFormat::NVFP4: return "nvfp4";
  }
  return "unknown";
}

enum class KvCacheMode : std::uint8_t {
  BF16 = 0,          // BF16 on all 52 layers (13.3 KiB/tok global)
  FP8 = 1,           // FP8-E4M3 per-head-block scales on 13 global layers, BF16 on 39 SWA layers (6.9 KiB/tok global)
  Q4_GS32_ZPF16 = 2, // QAT-native fractional_q4 gs=32 on 13 global layers, BF16 on 39 SWA layers (3.7 KiB/tok global -> 1M in 3.88 GiB!)
  SELECTIVE_Q3 = 3,  // Selective Attention v2 (dyadic tree + Q4 router + Q3 cold KV + residual centroids) on 13 global NoPE layers
};

inline const char* kv_cache_mode_name(KvCacheMode m) noexcept {
  switch (m) {
    case KvCacheMode::BF16: return "bf16";
    case KvCacheMode::FP8: return "fp8";
    case KvCacheMode::Q4_GS32_ZPF16: return "q4_gs32_zpf16";
    case KvCacheMode::SELECTIVE_Q3: return "selective";
  }
  return "unknown";
}

struct VisionConfig {
  bool enabled = true;
  std::int32_t hidden_size = 1536;
  std::int32_t intermediate_size = 8960;
  std::int32_t num_hidden_layers = 50;
  std::int32_t num_attention_heads = 16;
  std::int32_t head_dim = 96;
  std::int32_t patch_size = 14;
  std::int32_t patch_temporal = 2;
  std::int32_t merge_size = 2;
  std::int32_t pos_emb_height = 32;
  std::int32_t pos_emb_width = 32;
  std::int32_t max_image_tokens = 4096;
  std::int32_t out_hidden_size = 6144;
  std::int32_t projector_hidden_size = 4096;
  float layer_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  std::vector<bool> layer_is_full;  // true = full_attention, false = window_attention
};

struct TextConfig {
  std::int32_t vocab_size = 202048;
  std::int32_t hidden_size = 6656;
  std::int32_t intermediate_size = 19968;
  std::int32_t num_hidden_layers = 52;
  std::int32_t num_attention_heads = 32;
  std::int32_t num_key_value_heads = 2;
  std::int32_t head_dim = 128;
  std::int32_t sliding_window = 2048;
  std::int32_t max_position_embeddings = 1048576;

  float rms_norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float qk_scale_factor = 3.87f;
  float output_multiplier = 0.19611613513818404f;  // 1 / sqrt(26)
  float final_logit_softcapping = 20.0f;
  float rope_theta = 500000.0f;

  std::int32_t bos_token_id = 200000;
  std::int32_t eos_token_id = 200001;
  std::int32_t eom_token_id = 200007;
  std::int32_t eot_token_id = 200008;
  std::int32_t pad_token_id = 200018;
  std::int32_t image_start_token_id = 200080;
  std::int32_t image_end_token_id = 200081;
  std::int32_t video_start_token_id = 200082;
  std::int32_t video_end_token_id = 200083;
  std::int32_t video_sep_token_id = 200087;
  std::int32_t video_token_id = 200091;
  std::int32_t image_token_id = 200092;

  bool tie_word_embeddings = false;
  std::vector<bool> layer_is_full;     // true = full_attention (NoPE), false = sliding_attention (RoPE)
  std::vector<float> layer_rope_theta; // 0.0 on full_attention layers, 500000.0 on sliding layers

  // Generation defaults (from generation_config.json)
  float default_temperature = 1.0f;
  float default_top_p = 0.95f;
  std::int32_t default_top_k = 64;

  int num_global_layers() const noexcept {
    int n = 0;
    for (bool f : layer_is_full) n += f ? 1 : 0;
    return n;
  }
  int num_sliding_layers() const noexcept {
    return num_hidden_layers - num_global_layers();
  }
};

struct DFlash2Config {
  bool present = false;
  CheckpointFormat format = CheckpointFormat::INT4_FRAC_Q4;
  std::int32_t hidden_size = 6656;
  std::int32_t intermediate_size = 19968;
  std::int32_t num_hidden_layers = 5;
  std::int32_t num_attention_heads = 32;
  std::int32_t num_key_value_heads = 8;
  std::int32_t head_dim = 128;
  std::int32_t sliding_window = 2048;
  std::int32_t vocab_size = 202048;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 500000.0f;

  std::int32_t block_size = 16;
  std::int32_t mask_token_id = 201818;
  std::vector<std::int32_t> target_layer_ids = {1, 13, 25, 37, 49};
  std::int32_t conv_kernel_size = 2;
  std::int32_t conv_group_size = 16;
  std::int32_t selector_rank = 256;
  std::int32_t selector_top_k = 16;
};

struct ModelConfig {
  std::string model_name = "Muse-Glimmer-1.5-30B";
  std::string model_type = "muse_glimmer";
  CheckpointFormat format = CheckpointFormat::INT4_FRAC_Q4;
  TextConfig text;
  VisionConfig vision;
  DFlash2Config dflash2;

  // Derived mapping: layer_idx -> global KV index [0..12] or sliding KV index [0..38]
  std::vector<int> global_kv_index;
  std::vector<int> sliding_kv_index;
};

struct ShardTensorLocation {
  int shard_idx = -1;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::size_t file_offset = 0;
  std::size_t nbytes = 0;
};

struct CheckpointManifest {
  std::string model_dir;
  std::string assistant_dir;
  std::string tokenizer_path;
  std::string chat_template_path;
  ModelConfig config;

  std::vector<std::string> shard_paths;
  std::vector<std::size_t> shard_sizes;
  std::unordered_map<std::string, ShardTensorLocation> tensors;
  std::size_t total_text_bytes = 0;
  std::size_t total_vision_bytes = 0;
  std::size_t total_embed_bytes = 0;
  std::size_t total_lm_head_bytes = 0;

  // Optional DFlash2 assistant checkpoint
  std::vector<std::string> assistant_shard_paths;
  std::unordered_map<std::string, ShardTensorLocation> assistant_tensors;
  std::size_t total_assistant_bytes = 0;

  bool has_vision_weights = false;
  bool has_assistant_weights = false;
};

// Parse config.json, generation_config.json, processor_config.json, quant configs,
// and inspect safetensors headers (no mmap / GPU allocation).
// If assistant_dir is empty, automatically checks sibling `*-assistant` directory if present.
CheckpointManifest load_checkpoint_manifest(const std::string& model_dir,
                                            const std::string& assistant_dir = "");

// Parse a standalone Muse Glimmer config.json (for unit tests and synthetic benchmarks).
ModelConfig parse_model_config_json(const std::string& json_text);

}  // namespace mask
