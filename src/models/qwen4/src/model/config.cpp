#include "qwunner/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace qwunner::model {
namespace {

using json = nlohmann::json;

std::string read_file_str(const std::filesystem::path& p) {
  std::ifstream in(p);
  if (!in) throw std::runtime_error("config: cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

template <class T>
T get_req(const json& j, const char* key) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) {
    throw std::runtime_error(std::string("config: missing required key '") + key + "'");
  }
  try {
    return it->get<T>();
  } catch (const json::exception& e) {
    throw std::runtime_error(std::string("config: invalid '") + key + "': " + e.what());
  }
}

template <class T>
T get_opt(const json& j, const char* key, T fallback) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) return fallback;
  try {
    return it->get<T>();
  } catch (const json::exception& e) {
    throw std::runtime_error(std::string("config: invalid '") + key + "': " + e.what());
  }
}

void parse_quant(const json& q, QuantSummary& out) {
  if (!q.is_object()) return;
  if (q.contains("quantization") && q["quantization"].is_object()) {
    parse_quant(q["quantization"], out);
    return;
  }
  if (q.contains("quant_algo") && q["quant_algo"].is_string()) {
    out.quant_algo = q["quant_algo"].get<std::string>();
  }
  if (q.contains("quantized_layers") && q["quantized_layers"].is_object()) {
    for (auto it = q["quantized_layers"].begin(); it != q["quantized_layers"].end(); ++it) {
      const std::string& name = it.key();
      const auto& val = it.value();
      const std::string algo = val.is_object() ? get_opt<std::string>(val, "quant_algo", "") : "";
      if (algo == "NVFP4") {
        if (name.find("experts") != std::string::npos) out.experts_nvfp4 = true;
        else out.dense_nvfp4 = true;
        if (val.is_object() && val.contains("group_size")) {
          out.nvfp4_group_size = val["group_size"].get<std::int32_t>();
        }
      } else if (algo == "FP8") {
        if (name.find("ple") != std::string::npos || name.find("ngram") != std::string::npos) {
          out.ple_fp8 = true;
        }
      }
    }
  }
  if (q.contains("config_groups") && q["config_groups"].is_object()) {
    for (auto it = q["config_groups"].begin(); it != q["config_groups"].end(); ++it) {
      const auto& grp = it.value();
      if (!grp.is_object()) continue;
      if (grp.contains("weights") && grp["weights"].is_object()) {
        const auto& w = grp["weights"];
        const int bits = get_opt<int>(w, "num_bits", 0);
        const std::string ty = get_opt<std::string>(w, "type", "");
        if (bits == 4 && ty == "float") {
          out.nvfp4_group_size = get_opt<int>(w, "group_size", 16);
          if (grp.contains("targets") && grp["targets"].is_array()) {
            for (const auto& t : grp["targets"]) {
              const std::string s = t.is_string() ? t.get<std::string>() : "";
              if (s.find("experts") != std::string::npos) out.experts_nvfp4 = true;
              else if (!s.empty()) out.dense_nvfp4 = true;
            }
          }
        }
      }
    }
  }
}

}  // namespace

std::int32_t ModelConfig::num_gdn_layers() const noexcept {
  std::int32_t n = 0;
  for (auto k : layer_types) if (k == LayerAttnKind::LinearGdn) ++n;
  return n;
}

std::int32_t ModelConfig::num_qsa_layers() const noexcept {
  std::int32_t n = 0;
  for (auto k : layer_types) if (k == LayerAttnKind::FullQsa) ++n;
  return n;
}

std::int32_t ModelConfig::gdn_index(std::int32_t layer) const noexcept {
  std::int32_t idx = 0;
  for (std::int32_t i = 0; i < layer; ++i) {
    if (layer_types[std::size_t(i)] == LayerAttnKind::LinearGdn) ++idx;
  }
  return idx;
}

std::int32_t ModelConfig::qsa_index(std::int32_t layer) const noexcept {
  std::int32_t idx = 0;
  for (std::int32_t i = 0; i < layer; ++i) {
    if (layer_types[std::size_t(i)] == LayerAttnKind::FullQsa) ++idx;
  }
  return idx;
}

void ModelConfig::validate() const {
  if (hidden <= 0 || hidden % 64 != 0) {
    throw std::runtime_error("config: hidden_size must be a positive multiple of 64, got " +
                             std::to_string(hidden));
  }
  if (streams != 1 && streams != 4) {
    throw std::runtime_error("config: hc_count must be 1 or 4, got " + std::to_string(streams));
  }
  if (streams > 1 && gr_lowrank <= 0) {
    throw std::runtime_error("config: hc_lowrank must be > 0 when hc_count > 1");
  }
  if (layers <= 0 || static_cast<std::int32_t>(layer_types.size()) != layers) {
    throw std::runtime_error("config: layer_types size mismatch");
  }
  if (static_cast<std::int32_t>(layer_is_moe.size()) != layers) {
    throw std::runtime_error("config: layer_is_moe size mismatch");
  }
  if (vocab <= 0) throw std::runtime_error("config: vocab_size must be > 0");
  if (num_gdn_layers() > 0) {
    if (gdn_qk_heads <= 0 || gdn_v_heads <= 0 || gdn_v_heads % gdn_qk_heads != 0) {
      throw std::runtime_error("config: gdn_v_heads must be a positive multiple of gdn_qk_heads");
    }
    if (gdn_key_head_dim != 128 || gdn_val_head_dim != 128) {
      throw std::runtime_error("config: GDN head_dim must be 128");
    }
    if (gdn_conv_width != 4) {
      throw std::runtime_error("config: GDN conv_width must be 4");
    }
  }
  if (num_qsa_layers() > 0) {
    if (qsa_heads <= 0 || qsa_kv_heads <= 0 || qsa_heads % qsa_kv_heads != 0) {
      throw std::runtime_error("config: qsa_heads must be a positive multiple of qsa_kv_heads");
    }
    if (qsa_head_dim != 64 && qsa_head_dim != 128 && qsa_head_dim != 256) {
      throw std::runtime_error("config: qsa_head_dim must be 64, 128, or 256");
    }
    if (rotary_dim <= 0 || rotary_dim > qsa_head_dim || rotary_dim % 2 != 0) {
      throw std::runtime_error("config: invalid rotary_dim " + std::to_string(rotary_dim));
    }
  }
  for (int l = 0; l < layers; ++l) {
    if (layer_is_moe[std::size_t(l)]) {
      if (num_experts <= 0 || top_k <= 0 || top_k > num_experts || moe_inter <= 0) {
        throw std::runtime_error("config: invalid MoE dimensions on layer " + std::to_string(l));
      }
    } else if (dense_inter <= 0) {
      throw std::runtime_error("config: dense MLP layer " + std::to_string(l) +
                               " requires positive intermediate_size");
    }
  }
  for (auto pl : ple_layers) {
    if (pl < 0 || pl >= layers) {
      throw std::runtime_error("config: PLE layer index out of range: " + std::to_string(pl));
    }
  }
}

ModelConfig ModelConfig::from_json_str(const std::string& config_json,
                                       const std::string& generation_json,
                                       const std::string& hf_quant_json) {
  const json root = json::parse(config_json);
  const json& tc = (root.contains("text_config") && root["text_config"].is_object())
                       ? root["text_config"]
                       : root;

  ModelConfig cfg;
  cfg.model_type = get_opt<std::string>(root, "model_type", get_opt<std::string>(tc, "model_type", "qwen4"));
  if (root.contains("architectures") && root["architectures"].is_array() && !root["architectures"].empty()) {
    cfg.architecture = root["architectures"][0].get<std::string>();
  }
  cfg.tie_word_embeddings =
      get_opt<bool>(tc, "tie_word_embeddings", get_opt<bool>(root, "tie_word_embeddings", false));

  cfg.hidden = get_req<std::int32_t>(tc, "hidden_size");
  cfg.streams = get_opt<std::int32_t>(tc, "hc_count", 1);
  cfg.gr_lowrank = get_opt<std::int32_t>(tc, "hc_lowrank", 0);
  cfg.layers = get_req<std::int32_t>(tc, "num_hidden_layers");
  cfg.vocab = get_req<std::int32_t>(tc, "vocab_size");
  cfg.rms_eps = get_opt<float>(tc, "rms_norm_eps", 1e-6f);
  cfg.max_positions = get_opt<std::int32_t>(tc, "max_position_embeddings", 1048576);

  // Layer types: explicit array or interval fallback.
  cfg.layer_types.resize(std::size_t(cfg.layers), LayerAttnKind::FullQsa);
  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    const auto types = tc["layer_types"].get<std::vector<std::string>>();
    if (static_cast<std::int32_t>(types.size()) != cfg.layers) {
      throw std::runtime_error("config: layer_types length does not match num_hidden_layers");
    }
    for (int l = 0; l < cfg.layers; ++l) {
      if (types[std::size_t(l)] == "linear_attention") {
        cfg.layer_types[std::size_t(l)] = LayerAttnKind::LinearGdn;
      } else if (types[std::size_t(l)] == "full_attention") {
        cfg.layer_types[std::size_t(l)] = LayerAttnKind::FullQsa;
      } else {
        throw std::runtime_error("config: unknown layer_type '" + types[std::size_t(l)] + "'");
      }
    }
  } else {
    const int interval = get_opt<int>(tc, "full_attention_interval", 0);
    for (int l = 0; l < cfg.layers; ++l) {
      if (interval > 1 && ((l + 1) % interval != 0)) {
        cfg.layer_types[std::size_t(l)] = LayerAttnKind::LinearGdn;
      } else {
        cfg.layer_types[std::size_t(l)] = LayerAttnKind::FullQsa;
      }
    }
  }

  // GDN parameters.
  cfg.gdn_qk_heads = get_opt<std::int32_t>(tc, "linear_num_key_heads", 0);
  cfg.gdn_v_heads = get_opt<std::int32_t>(tc, "linear_num_value_heads", 0);
  cfg.gdn_key_head_dim = get_opt<std::int32_t>(tc, "linear_key_head_dim", 128);
  cfg.gdn_val_head_dim = get_opt<std::int32_t>(tc, "linear_value_head_dim", 128);
  cfg.gdn_conv_width = get_opt<std::int32_t>(tc, "linear_conv_kernel_dim", 4);

  // QSA / Full attention parameters.
  cfg.qsa_heads = get_opt<std::int32_t>(tc, "num_attention_heads", 0);
  cfg.qsa_kv_heads = get_opt<std::int32_t>(tc, "num_key_value_heads", cfg.qsa_heads);
  cfg.qsa_head_dim = get_opt<std::int32_t>(tc, "head_dim",
                                           cfg.qsa_heads > 0 ? (cfg.hidden / cfg.qsa_heads) : 128);
  const json& rope = (tc.contains("rope_parameters") && tc["rope_parameters"].is_object())
                         ? tc["rope_parameters"]
                         : tc;
  cfg.rope_theta = get_opt<float>(rope, "rope_theta", get_opt<float>(tc, "rope_theta", 1e7f));
  const double partial =
      get_opt<double>(rope, "partial_rotary_factor", get_opt<double>(tc, "partial_rotary_factor", 1.0));
  cfg.rotary_dim = static_cast<std::int32_t>(std::lround(partial * cfg.qsa_head_dim));
  const std::string gate_type = get_opt<std::string>(tc, "output_gate_type", "sigmoid");
  cfg.attn_output_gate = (gate_type == "sigmoid");
  cfg.qkv_bias = get_opt<bool>(tc, "attention_bias", false);

  // QSA indexer (0 => dense attention).
  cfg.indexer_heads = get_opt<std::int32_t>(tc, "indexer_n_heads", 0);
  cfg.indexer_kv_heads = get_opt<std::int32_t>(tc, "indexer_kv_heads", 1);
  cfg.indexer_head_dim = get_opt<std::int32_t>(tc, "indexer_head_dim", 128);
  cfg.indexer_block = get_opt<std::int32_t>(tc, "indexer_compress_ratio", 4);
  cfg.indexer_budget = get_opt<std::int32_t>(tc, "indexer_budget", 0);

  // MoE vs Dense MLP (supports pure MoE, pure Dense like Qwen4-27B, or mixed decoder_sparse_step).
  cfg.num_experts = get_opt<std::int32_t>(tc, "num_experts", get_opt<std::int32_t>(tc, "n_routed_experts", 0));
  cfg.top_k = get_opt<std::int32_t>(tc, "num_experts_per_tok", 0);
  cfg.norm_topk_prob = get_opt<bool>(tc, "norm_topk_prob", true);
  cfg.moe_inter = get_opt<std::int32_t>(tc, "moe_intermediate_size", 0);
  cfg.shared_inter = get_opt<std::int32_t>(tc, "shared_expert_intermediate_size", 0);
  cfg.dense_inter = get_opt<std::int32_t>(tc, "intermediate_size", 0);

  std::vector<int> mlp_only;
  if (tc.contains("mlp_only_layers") && tc["mlp_only_layers"].is_array()) {
    mlp_only = tc["mlp_only_layers"].get<std::vector<int>>();
  }
  const int sparse_step = get_opt<int>(tc, "decoder_sparse_step", 1);
  cfg.layer_is_moe.resize(std::size_t(cfg.layers), false);
  for (int l = 0; l < cfg.layers; ++l) {
    const bool forced_dense = std::find(mlp_only.begin(), mlp_only.end(), l) != mlp_only.end();
    const bool sparse_here = cfg.num_experts > 0 && !forced_dense && ((l + 1) % sparse_step == 0);
    cfg.layer_is_moe[std::size_t(l)] = sparse_here;
  }

  // PLE (n-gram embedding) — config.json ple_layer_ids is 1-indexed in Qwen4 / Flash-Next.
  if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
    for (const auto& id_val : tc["ple_layer_ids"]) {
      const int id = id_val.get<int>();
      cfg.ple_layers.push_back(id > 0 ? id - 1 : id);
    }
  }
  cfg.ple_embed_dim = get_opt<std::int32_t>(tc, "ple_embed_dim", cfg.hidden);
  cfg.ple_conv_taps = get_opt<std::int32_t>(tc, "ple_conv_kernel_size", 4);
  cfg.ple_conv_dilation = get_opt<std::int32_t>(tc, "ple_conv_dilation", 3);
  cfg.ngram_size = get_opt<std::int32_t>(tc, "ngram_size", 3);
  cfg.heads_per_ngram = get_opt<std::int32_t>(tc, "heads_per_ngram", 8);
  cfg.split_ngram_parts = get_opt<std::int32_t>(tc, "split_ngram_parts", 128);
  cfg.ngram_vocab_size_base = get_opt<std::int64_t>(tc, "ngram_vocab_size_base", 0);

  // MTP.
  cfg.mtp_layers = get_opt<std::int32_t>(tc, "mtp_num_hidden_layers", 0);
  cfg.mtp_rope_theta = cfg.rope_theta;
  if (tc.contains("mtp") && tc["mtp"].is_object()) {
    const auto& m = tc["mtp"];
    if (cfg.mtp_layers == 0) cfg.mtp_layers = get_opt<std::int32_t>(m, "num_hidden_layers", 0);
    cfg.mtp_rope_theta = get_opt<float>(m, "rope_theta", cfg.rope_theta);
  }

  // Vision tower.
  if (root.contains("vision_config") && root["vision_config"].is_object()) {
    const auto& vc = root["vision_config"];
    cfg.vision.present = true;
    cfg.vision.depth = get_opt<std::int32_t>(vc, "depth", 0);
    cfg.vision.hidden_size = get_opt<std::int32_t>(vc, "hidden_size", 0);
    cfg.vision.intermediate_size = get_opt<std::int32_t>(vc, "intermediate_size", 0);
    cfg.vision.num_heads = get_opt<std::int32_t>(vc, "num_heads", 0);
    cfg.vision.out_hidden_size = get_opt<std::int32_t>(vc, "out_hidden_size", cfg.hidden);
    cfg.vision.patch_size = get_opt<std::int32_t>(vc, "patch_size", 16);
    cfg.vision.spatial_merge_size = get_opt<std::int32_t>(vc, "spatial_merge_size", 2);
    cfg.vision.temporal_patch_size = get_opt<std::int32_t>(vc, "temporal_patch_size", 2);
    cfg.vision.in_channels = get_opt<std::int32_t>(vc, "in_channels", 3);
  }

  // Quantization metadata.
  if (root.contains("quantization_config")) parse_quant(root["quantization_config"], cfg.quant);
  if (!hf_quant_json.empty()) parse_quant(json::parse(hf_quant_json), cfg.quant);

  // BOS / EOS / sampling defaults.
  cfg.bos_token_id = get_opt<std::int32_t>(tc, "bos_token_id", 248044);
  if (!generation_json.empty()) {
    const json g = json::parse(generation_json);
    if (g.contains("eos_token_id")) {
      if (g["eos_token_id"].is_array()) {
        cfg.eos_token_ids = g["eos_token_id"].get<std::vector<std::int32_t>>();
      } else if (g["eos_token_id"].is_number_integer()) {
        cfg.eos_token_ids = {g["eos_token_id"].get<std::int32_t>()};
      }
    }
    cfg.pad_token_id = get_opt<std::int32_t>(g, "pad_token_id", cfg.bos_token_id);
    cfg.sampling.temperature = get_opt<float>(g, "temperature", 1.0f);
    cfg.sampling.top_p = get_opt<float>(g, "top_p", 0.95f);
    cfg.sampling.top_k = get_opt<std::int32_t>(g, "top_k", 20);
  }
  if (cfg.eos_token_ids.empty()) {
    cfg.eos_token_ids = {get_opt<std::int32_t>(tc, "eos_token_id", 248044)};
  }

  cfg.validate();
  return cfg;
}

ModelConfig ModelConfig::load_dir(const std::filesystem::path& model_dir) {
  const std::string cfg_str = read_file_str(model_dir / "config.json");
  std::string gen_str;
  if (std::filesystem::exists(model_dir / "generation_config.json")) {
    gen_str = read_file_str(model_dir / "generation_config.json");
  }
  std::string quant_str;
  if (std::filesystem::exists(model_dir / "hf_quant_config.json")) {
    quant_str = read_file_str(model_dir / "hf_quant_config.json");
  }
  return from_json_str(cfg_str, gen_str, quant_str);
}

MemoryEstimate estimate_memory(const ModelConfig& cfg, const MemoryEstimateOptions& opt) {
  MemoryEstimate est;
  const double dense_b = opt.dense_fp8 ? 1.02 : 2.0;  // FP8 + scales vs BF16
  const double expert_b =
      opt.expert_bpw_override > 0.0f
          ? double(opt.expert_bpw_override) / 8.0
          : (cfg.quant.experts_nvfp4 ? 0.5625 : (cfg.quant.dense_nvfp4 ? 0.5625 : 2.0));
  const double dense_ffn_b = cfg.quant.dense_nvfp4 ? 0.5625 : dense_b;

  // Embeddings & LM head.
  const std::uint64_t embed_b = std::uint64_t(cfg.vocab) * std::uint64_t(cfg.hidden) * 2ull;
  if (opt.embed_cpu) est.host_embed_bytes = embed_b;
  else est.embed_gpu_bytes = embed_b;

  if (!cfg.tie_word_embeddings) {
    est.lm_head_bytes = static_cast<std::uint64_t>(double(cfg.vocab) * double(cfg.hidden) * dense_b);
  }

  // Per-layer weights.
  for (int l = 0; l < cfg.layers; ++l) {
    // Hyper-connections (2 per layer): down [R, S*H], up [S*H, R], inject [S, S*H].
    if (cfg.has_gr()) {
      const std::uint64_t gr_elems =
          2ull * (std::uint64_t(cfg.gr_lowrank) * cfg.stream_hidden() +
                  std::uint64_t(cfg.stream_hidden()) * cfg.gr_lowrank +
                  std::uint64_t(cfg.streams) * cfg.stream_hidden());
      est.dense_attn_bytes += static_cast<std::uint64_t>(double(gr_elems) * dense_b);
    }

    // Attention / GDN projections.
    if (cfg.is_gdn(l)) {
      const std::uint64_t elems =
          std::uint64_t(cfg.gdn_qkvz_rows()) * cfg.hidden +
          std::uint64_t(2 * cfg.gdn_v_heads) * cfg.hidden +
          std::uint64_t(cfg.hidden) * cfg.gdn_val_dim();
      est.dense_attn_bytes += static_cast<std::uint64_t>(double(elems) * dense_b);
    } else {
      const std::uint64_t elems =
          std::uint64_t(cfg.qsa_qkv_rows()) * cfg.hidden +
          std::uint64_t(cfg.hidden) * (cfg.qsa_heads * cfg.qsa_head_dim) +
          std::uint64_t(cfg.indexer_rows()) * cfg.hidden;
      est.dense_attn_bytes += static_cast<std::uint64_t>(double(elems) * dense_b);
    }

    // FFN: MoE vs Dense.
    if (cfg.layer_is_moe[std::size_t(l)]) {
      const std::uint64_t routed =
          std::uint64_t(cfg.num_experts) * 3ull * std::uint64_t(cfg.hidden) * cfg.moe_inter;
      est.experts_bytes += static_cast<std::uint64_t>(double(routed) * expert_b);
      if (cfg.shared_inter > 0) {
        const std::uint64_t shared = 3ull * std::uint64_t(cfg.hidden) * cfg.shared_inter;
        est.dense_ffn_bytes += static_cast<std::uint64_t>(double(shared) * dense_b);
      }
      // Router BF16.
      est.dense_ffn_bytes += std::uint64_t(cfg.num_experts + 1) * cfg.hidden * 2ull;
    } else {
      const std::uint64_t dense = 3ull * std::uint64_t(cfg.hidden) * cfg.dense_inter;
      est.dense_ffn_bytes += static_cast<std::uint64_t>(double(dense) * dense_ffn_b);
    }
  }

  // PLE projections (GPU) + n-gram table (Host RAM / mmap).
  if (cfg.has_ple()) {
    const std::uint64_t ple_proj =
        std::uint64_t(cfg.ple_layers.size()) *
        (std::uint64_t(cfg.stream_hidden()) * cfg.ple_embed_dim +
         std::uint64_t(cfg.hidden) * cfg.ple_embed_dim);
    est.dense_attn_bytes += static_cast<std::uint64_t>(double(ple_proj) * dense_b);
    const std::uint64_t rows =
        std::uint64_t(cfg.ngram_vocab_size_base) * std::uint64_t(cfg.ple_total_heads());
    const std::uint64_t ple_b = cfg.quant.ple_fp8 ? 1ull : 2ull;
    est.host_ple_bytes =
        std::uint64_t(cfg.ple_layers.size()) * rows * std::uint64_t(cfg.ple_head_dim()) * ple_b;
  }

  // MTP.
  if (opt.enable_mtp && cfg.mtp_layers > 0) {
    const double mtp_exp_b = opt.mtp_fp4 ? 0.5625 : 2.0;
    const std::uint64_t per_mtp_ffn =
        cfg.has_moe()
            ? static_cast<std::uint64_t>(double(std::uint64_t(cfg.num_experts) * 3ull *
                                                cfg.hidden * cfg.moe_inter) *
                                         mtp_exp_b)
            : static_cast<std::uint64_t>(double(3ull * cfg.hidden * cfg.dense_inter) * dense_ffn_b);
    const std::uint64_t per_mtp_attn =
        static_cast<std::uint64_t>(double(std::uint64_t(cfg.qsa_qkv_rows()) * cfg.hidden +
                                          std::uint64_t(cfg.hidden) * (cfg.qsa_heads * cfg.qsa_head_dim)) *
                                   dense_b);
    est.mtp_bytes = std::uint64_t(cfg.mtp_layers) * (per_mtp_ffn + per_mtp_attn);
  }

  // Vision tower.
  if (opt.enable_vision && cfg.vision.present) {
    const auto& v = cfg.vision;
    const std::uint64_t per_blk =
        4ull * v.hidden_size * v.hidden_size + 2ull * v.hidden_size * v.intermediate_size;
    est.vision_bytes = std::uint64_t(v.depth) * per_blk * 2ull;
  }

  // GDN fixed recurrent + conv state (FP32 state + BF16 conv history).
  const std::uint64_t n_gdn = std::uint64_t(cfg.num_gdn_layers());
  est.gdn_state_bytes =
      n_gdn * (std::uint64_t(cfg.gdn_v_heads) * cfg.gdn_key_head_dim * cfg.gdn_val_head_dim * 4ull +
               std::uint64_t(cfg.gdn_conv_width - 1) * cfg.gdn_conv_channels() * 2ull);

  // QSA KV cache + block indexer cache.
  const std::uint64_t n_qsa = std::uint64_t(cfg.num_qsa_layers()) +
                              (opt.enable_mtp ? std::uint64_t(cfg.mtp_layers) : 0ull);
  std::uint64_t bytes_per_kv_head_tok = 0;
  switch (opt.kv_format) {
    case KvFormat::BF16: bytes_per_kv_head_tok = std::uint64_t(cfg.qsa_head_dim) * 4ull; break;
    case KvFormat::K8V8: bytes_per_kv_head_tok = std::uint64_t(cfg.qsa_head_dim) * 2ull + 4ull; break;
    case KvFormat::K8V4:
      bytes_per_kv_head_tok =
          std::uint64_t(cfg.qsa_head_dim) + 2ull + std::uint64_t(cfg.qsa_head_dim) / 2ull +
          std::uint64_t(cfg.qsa_head_dim) / 16ull;
      break;
    case KvFormat::K4V4:
      // TQ4 (D + 4 B/head/tok) + 16-tok INT4 BMS table ((D/2 + D/8) * 2 / 16 = 20 B/head/tok @ D=256).
      bytes_per_kv_head_tok =
          std::uint64_t(cfg.qsa_head_dim) + 4ull +
          (2ull * (std::uint64_t(cfg.qsa_head_dim) / 2ull + std::uint64_t(cfg.qsa_head_dim) / 8ull)) / 16ull;
      break;
  }
  const std::uint64_t sink_ring_bytes =
      (opt.kv_format == KvFormat::K4V4)
          ? n_qsa * 128ull * std::uint64_t(cfg.qsa_kv_heads) * std::uint64_t(cfg.qsa_head_dim) * 4ull
          : 0ull;
  const std::uint64_t full_kv_bytes =
      n_qsa * std::uint64_t(opt.max_ctx) * std::uint64_t(cfg.qsa_kv_heads) * bytes_per_kv_head_tok +
      sink_ring_bytes;
  if (opt.kv_slab_tokens > 0 && opt.kv_slab_tokens < opt.max_ctx &&
      (opt.kv_format == KvFormat::K4V4 || opt.kv_format == KvFormat::K8V8 ||
       opt.kv_format == KvFormat::K8V4)) {
    est.qsa_kv_bytes = n_qsa * std::uint64_t(opt.kv_slab_tokens) * std::uint64_t(cfg.qsa_kv_heads) *
                           bytes_per_kv_head_tok +
                       sink_ring_bytes + (38ull << 20);
    est.qsa_cold_kv_bytes = full_kv_bytes;
  } else {
    est.qsa_kv_bytes = full_kv_bytes;
    est.qsa_cold_kv_bytes = 0;
  }
  if (cfg.has_qsa_indexer()) {
    const std::uint64_t blocks = (std::uint64_t(opt.max_ctx) + cfg.indexer_block - 1) / cfg.indexer_block;
    const IdxFormat ifmt = resolve_idx_format(opt.idx_format, opt.kv_format, opt.max_ctx);
    std::uint64_t blk_bytes = std::uint64_t(cfg.indexer_head_dim) * 2ull;
    if (ifmt == IdxFormat::FP8) {
      blk_bytes = std::uint64_t(cfg.indexer_head_dim + 4);
    } else if (ifmt == IdxFormat::Q4_0) {
      blk_bytes = std::uint64_t(cfg.indexer_head_dim / 2) +
                  std::uint64_t((cfg.indexer_head_dim + 31) / 32) * 2ull;
    }
    est.qsa_indexer_bytes = n_qsa * blocks * blk_bytes;
  }

  // Activations / prefill scratch (~384 MiB at 1024-token prefill chunks).
  est.workspace_bytes = 384ull << 20;
  return est;
}

}  // namespace qwunner::model
