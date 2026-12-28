#pragma once

// Dynamic Qwen4-family model configuration parsed directly from HuggingFace checkpoints
// (config.json, generation_config.json, optional hf_quant_config.json).
//
// Zero compile-time lock-in to a single model size: supports Qwen4-35B-A3B (MoE + 4-stream GR +
// GDN/QSA + PLE + MTP), upcoming Qwen4-27B (dense or MoE, 1-stream or 4-stream residual, optional
// PLE/indexer/MTP), Qwen3.8-Flash-Next, and synthetic test models.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qwunner::model {

enum class LayerAttnKind : std::uint8_t {
  LinearGdn = 0,  // Gated DeltaNet linear recurrent attention
  FullQsa = 1,    // Qwen Sparse Attention (or dense GQA when indexer_budget == 0)
};

enum class KvFormat : std::uint8_t {
  BF16 = 0,  // Exact BF16 K and V
  K8V8 = 1,  // Hadamard-rotated FP8-E4M3 K and V with per-head FP16 scale
  K8V4 = 2,  // Hadamard-rotated FP8-E4M3 K + NVFP4 group-16 V (QSA native compression)
  K4V4 = 3,  // TurboQuant-4 signed-FWHT 4-bit Lloyd-Max K & V + FP8 indexer (+ LoopDelta-2 on loop passes)
};

inline const char* to_string(KvFormat fmt) {
  switch (fmt) {
    case KvFormat::BF16: return "bf16";
    case KvFormat::K8V8: return "k8v8";
    case KvFormat::K8V4: return "k8v4";
    case KvFormat::K4V4: return "k4v4";
  }
  return "unknown";
}

enum class IdxFormat : std::uint8_t {
  Auto = 0,  // BF16 for non-K4V4, FP8 for K4V4 (<= 1M), Q4_0 for > 1M context
  BF16 = 1,  // 256 B/block (idx_dim * 2)
  FP8 = 2,   // 132 B/block (idx_dim + 4: FP8-E4M3 + FP16 scale)
  Q4_0 = 3,  // 72 B/block  (group-32 symmetric INT4 + FP16 scales; 180 MiB / 1M ctx across 10L)
};

inline const char* to_string(IdxFormat fmt) {
  switch (fmt) {
    case IdxFormat::Auto: return "auto";
    case IdxFormat::BF16: return "bf16";
    case IdxFormat::FP8: return "fp8";
    case IdxFormat::Q4_0: return "q4";
  }
  return "unknown";
}

inline IdxFormat resolve_idx_format(IdxFormat requested, KvFormat kv_fmt, std::int32_t max_ctx) noexcept {
  if (requested != IdxFormat::Auto) return requested;
  // Keep FP8 at 512K..1M (only 330 MiB across 10L!) so 1M retrieval has zero Q4_0 recall loss.
  if (max_ctx > 1048576) return IdxFormat::Q4_0;
  if (max_ctx >= 524288 || kv_fmt == KvFormat::K4V4) return IdxFormat::FP8;
  return IdxFormat::BF16;
}

struct SamplingDefaults {
  float temperature = 1.0f;
  float top_p = 0.95f;
  std::int32_t top_k = 20;
};

struct VisionConfig {
  bool present = false;
  std::int32_t depth = 0;
  std::int32_t hidden_size = 0;
  std::int32_t intermediate_size = 0;
  std::int32_t num_heads = 0;
  std::int32_t out_hidden_size = 0;
  std::int32_t patch_size = 16;
  std::int32_t spatial_merge_size = 2;
  std::int32_t temporal_patch_size = 2;
  std::int32_t in_channels = 3;
};

struct QuantSummary {
  bool experts_nvfp4 = false;
  bool dense_nvfp4 = false;
  bool ple_fp8 = false;
  std::int32_t nvfp4_group_size = 16;
  std::string quant_algo;  // e.g. "MIXED_PRECISION", "NVFP4", "FP8", ""
};

struct ModelConfig {
  std::string model_type;        // e.g. "qwen4_moe", "qwen4"
  std::string architecture;      // e.g. "Qwen4MoeForConditionalGeneration"
  bool tie_word_embeddings = false;

  // Core text dimensions (all runtime).
  std::int32_t hidden = 0;
  std::int32_t streams = 1;       // hc_count (4 for Gated Residual Hyper-Connections; 1 for plain residual)
  std::int32_t gr_lowrank = 0;    // hc_lowrank (e.g. 256, 320; 0 when streams == 1)
  std::int32_t layers = 0;
  std::int32_t vocab = 0;
  float rms_eps = 1e-6f;
  std::int32_t max_positions = 1048576;
  std::vector<LayerAttnKind> layer_types;

  // Gated DeltaNet (linear_attention layers).
  std::int32_t gdn_qk_heads = 0;
  std::int32_t gdn_v_heads = 0;
  std::int32_t gdn_key_head_dim = 128;
  std::int32_t gdn_val_head_dim = 128;
  std::int32_t gdn_conv_width = 4;

  // Qwen Sparse Attention / Full GQA (full_attention layers).
  std::int32_t qsa_heads = 0;
  std::int32_t qsa_kv_heads = 0;
  std::int32_t qsa_head_dim = 256;
  std::int32_t rotary_dim = 64;     // qsa_head_dim * partial_rotary_factor
  float rope_theta = 1e7f;
  bool attn_output_gate = true;     // output_gate_type == "sigmoid" (q_proj outputs [query|gate])
  bool qkv_bias = false;            // attention_bias

  // QSA block indexer (indexer_budget == 0 => dense full attention).
  std::int32_t indexer_heads = 0;
  std::int32_t indexer_kv_heads = 1;
  std::int32_t indexer_head_dim = 128;
  std::int32_t indexer_block = 4;       // indexer_compress_ratio
  std::int32_t indexer_budget = 0;      // 2048 => 512 top blocks; 0 => dense attention

  // FFN: either Sparse MoE (num_experts > 0) or Dense SwiGLU MLP (num_experts == 0).
  std::int32_t num_experts = 0;
  std::int32_t top_k = 0;
  bool norm_topk_prob = true;
  std::int32_t moe_inter = 0;
  std::int32_t shared_inter = 0;        // 0 => no shared expert
  std::int32_t dense_inter = 0;         // intermediate_size for dense MLP layers
  std::vector<bool> layer_is_moe;       // per-layer: MoE vs Dense SwiGLU (supports hybrid dense+MoE!)

  // Optional Per-Layer N-gram Embedding (PLE / Engram).
  std::vector<std::int32_t> ple_layers;  // 0-based decoder layer indices (e.g. {1} for ple_layer_ids=[2])
  std::int32_t ple_embed_dim = 0;
  std::int32_t ple_conv_taps = 4;
  std::int32_t ple_conv_dilation = 3;
  std::int32_t ngram_size = 3;
  std::int32_t heads_per_ngram = 8;
  std::int32_t split_ngram_parts = 128;
  std::int64_t ngram_vocab_size_base = 0;

  // Optional native MTP / NextN speculative head.
  std::int32_t mtp_layers = 0;
  float mtp_rope_theta = 1e7f;

  // Optional multimodal vision tower.
  VisionConfig vision;

  // Quantization summary (from config.json / hf_quant_config.json).
  QuantSummary quant;

  // Tokenizer / generation defaults.
  std::int32_t bos_token_id = 248044;
  std::vector<std::int32_t> eos_token_ids;
  std::int32_t pad_token_id = 248044;
  SamplingDefaults sampling;

  // Derived convenience helpers.
  [[nodiscard]] bool has_gr() const noexcept { return streams > 1; }
  [[nodiscard]] bool has_moe() const noexcept { return num_experts > 0; }
  [[nodiscard]] bool has_ple() const noexcept { return !ple_layers.empty(); }
  [[nodiscard]] bool has_qsa_indexer() const noexcept { return indexer_budget > 0 && indexer_heads > 0; }
  [[nodiscard]] bool is_qsa(std::int32_t l) const noexcept { return layer_types[std::size_t(l)] == LayerAttnKind::FullQsa; }
  [[nodiscard]] bool is_gdn(std::int32_t l) const noexcept { return layer_types[std::size_t(l)] == LayerAttnKind::LinearGdn; }
  [[nodiscard]] bool is_ple_layer(std::int32_t l) const noexcept {
    for (auto pl : ple_layers) {
      if (pl == l) return true;
    }
    return false;
  }

  [[nodiscard]] std::int32_t num_gdn_layers() const noexcept;
  [[nodiscard]] std::int32_t num_qsa_layers() const noexcept;
  [[nodiscard]] std::int32_t gdn_index(std::int32_t layer) const noexcept;
  [[nodiscard]] std::int32_t qsa_index(std::int32_t layer) const noexcept;

  [[nodiscard]] std::int32_t stream_hidden() const noexcept { return streams * hidden; }
  [[nodiscard]] std::int32_t gdn_key_dim() const noexcept { return gdn_qk_heads * gdn_key_head_dim; }
  [[nodiscard]] std::int32_t gdn_val_dim() const noexcept { return gdn_v_heads * gdn_val_head_dim; }
  [[nodiscard]] std::int32_t gdn_conv_channels() const noexcept { return 2 * gdn_key_dim() + gdn_val_dim(); }
  [[nodiscard]] std::int32_t gdn_qkvz_rows() const noexcept { return gdn_conv_channels() + gdn_val_dim(); }
  [[nodiscard]] std::int32_t qsa_q_proj_rows() const noexcept {
    return qsa_heads * qsa_head_dim * (attn_output_gate ? 2 : 1);
  }
  [[nodiscard]] std::int32_t qsa_kv_dim() const noexcept { return qsa_kv_heads * qsa_head_dim; }
  [[nodiscard]] std::int32_t qsa_qkv_rows() const noexcept { return qsa_q_proj_rows() + 2 * qsa_kv_dim(); }
  [[nodiscard]] std::int32_t indexer_rows() const noexcept {
    return (indexer_heads + indexer_kv_heads) * indexer_head_dim;
  }
  [[nodiscard]] std::int32_t indexer_top_blocks() const noexcept {
    return (indexer_budget > 0 && indexer_block > 0) ? (indexer_budget / indexer_block) : 0;
  }
  [[nodiscard]] std::int32_t ple_total_heads() const noexcept {
    return (ngram_size >= 2) ? (ngram_size - 1) * heads_per_ngram : 0;
  }
  [[nodiscard]] std::int32_t ple_head_dim() const noexcept {
    const auto nh = ple_total_heads();
    return (nh > 0) ? (ple_embed_dim / nh) : 0;
  }

  // Validates internal consistency and kernel preconditions (throws std::runtime_error on mismatch).
  void validate() const;

  // Loads from a HuggingFace model directory containing config.json (plus optional generation_config.json
  // and hf_quant_config.json).
  static ModelConfig load_dir(const std::filesystem::path& model_dir);
  static ModelConfig from_json_str(const std::string& config_json,
                                   const std::string& generation_json = "",
                                   const std::string& hf_quant_json = "");
};

struct MemoryEstimateOptions {
  std::int32_t max_ctx = 65536;
  std::int32_t kv_slab_tokens = 0;  // >0 => single-GPU tiered K4V4 LRU slab backed by host/mmap cold KV
  bool dense_fp8 = true;
  bool embed_cpu = true;
  bool mtp_fp4 = true;
  bool enable_mtp = true;
  bool enable_vision = false;
  bool kv_sidecar = false;
  KvFormat kv_format = KvFormat::K8V4;
  IdxFormat idx_format = IdxFormat::Auto;
  float expert_bpw_override = 0.0f;  // 0 = checkpoint native (4.5 NVFP4 / 16 BF16); e.g. 3.5 OQ3, 2.8 VQ2/OQ3
};

struct MemoryEstimate {
  std::uint64_t experts_bytes = 0;
  std::uint64_t dense_attn_bytes = 0;
  std::uint64_t dense_ffn_bytes = 0;
  std::uint64_t embed_gpu_bytes = 0;
  std::uint64_t lm_head_bytes = 0;
  std::uint64_t mtp_bytes = 0;
  std::uint64_t vision_bytes = 0;
  std::uint64_t gdn_state_bytes = 0;
  std::uint64_t qsa_kv_bytes = 0;
  std::uint64_t qsa_indexer_bytes = 0;
  std::uint64_t qsa_cold_kv_bytes = 0;
  std::uint64_t workspace_bytes = 0;
  std::uint64_t host_ple_bytes = 0;
  std::uint64_t host_embed_bytes = 0;

  [[nodiscard]] std::uint64_t primary_gpu_bytes(bool kv_sidecar) const noexcept {
    const std::uint64_t kv = kv_sidecar ? 0 : (qsa_kv_bytes + qsa_indexer_bytes);
    return experts_bytes + dense_attn_bytes + dense_ffn_bytes + embed_gpu_bytes + lm_head_bytes +
           mtp_bytes + vision_bytes + gdn_state_bytes + kv + workspace_bytes;
  }
  [[nodiscard]] std::uint64_t sidecar_gpu_bytes(bool kv_sidecar) const noexcept {
    return kv_sidecar ? (qsa_kv_bytes + qsa_indexer_bytes) : 0;
  }
  [[nodiscard]] std::uint64_t total_host_ram_bytes() const noexcept {
    return host_ple_bytes + host_embed_bytes + qsa_cold_kv_bytes;
  }
};

MemoryEstimate estimate_memory(const ModelConfig& cfg, const MemoryEstimateOptions& opt);

}  // namespace qwunner::model
