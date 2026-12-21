#include "mask/config.h"

#include "core/mask_safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace mask {
namespace {

std::string read_text_file(const fs::path& p) {
  std::ifstream ifs(p);
  if (!ifs) {
    throw std::runtime_error("Failed to open file: " + p.string());
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

CheckpointFormat detect_quant_format(const nlohmann::json& j, const fs::path& dir) {
  if (j.contains("quantization_config") && j["quantization_config"].is_object()) {
    const auto& qc = j["quantization_config"];
    const std::string method = qc.value("quant_method", "");
    if (method == "fractional_q4") return CheckpointFormat::INT4_FRAC_Q4;
    if (method == "modelopt" || method == "nvfp4") return CheckpointFormat::NVFP4;
  }
  if (!dir.empty()) {
    if (fs::exists(dir / "packed_quant_config.json")) return CheckpointFormat::INT4_FRAC_Q4;
    if (fs::exists(dir / "hf_quant_config.json")) return CheckpointFormat::NVFP4;
  }
  return CheckpointFormat::BF16;
}

void build_kv_indices(ModelConfig& cfg) {
  const int L = cfg.text.num_hidden_layers;
  if (static_cast<int>(cfg.text.layer_is_full.size()) != L) {
    cfg.text.layer_is_full.resize(L, false);
    for (int l = 0; l < L; ++l) {
      cfg.text.layer_is_full[l] = ((l + 1) % 4 == 0);
    }
  }
  if (static_cast<int>(cfg.text.layer_rope_theta.size()) != L) {
    cfg.text.layer_rope_theta.resize(L, 0.0f);
    for (int l = 0; l < L; ++l) {
      cfg.text.layer_rope_theta[l] = cfg.text.layer_is_full[l] ? 0.0f : cfg.text.rope_theta;
    }
  }
  cfg.global_kv_index.assign(L, -1);
  cfg.sliding_kv_index.assign(L, -1);
  int g = 0, s = 0;
  for (int l = 0; l < L; ++l) {
    if (cfg.text.layer_is_full[l]) {
      cfg.global_kv_index[l] = g++;
    } else {
      cfg.sliding_kv_index[l] = s++;
    }
  }
}

void parse_dflash2_config(const nlohmann::json& j, const fs::path& dir, DFlash2Config& dc) {
  dc.present = true;
  dc.format = detect_quant_format(j, dir);
  dc.hidden_size = j.value("hidden_size", dc.hidden_size);
  dc.intermediate_size = j.value("intermediate_size", dc.intermediate_size);
  dc.num_hidden_layers = j.value("num_hidden_layers", dc.num_hidden_layers);
  dc.num_attention_heads = j.value("num_attention_heads", dc.num_attention_heads);
  dc.num_key_value_heads = j.value("num_key_value_heads", dc.num_key_value_heads);
  dc.head_dim = j.value("head_dim", dc.head_dim);
  dc.sliding_window = j.value("sliding_window", dc.sliding_window);
  dc.vocab_size = j.value("vocab_size", dc.vocab_size);
  dc.rms_norm_eps = j.value("rms_norm_eps", dc.rms_norm_eps);
  if (j.contains("rope_parameters") && j["rope_parameters"].is_object()) {
    dc.rope_theta = j["rope_parameters"].value("rope_theta", dc.rope_theta);
  } else {
    dc.rope_theta = j.value("rope_theta", dc.rope_theta);
  }
  if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
    const auto& df = j["dflash_config"];
    dc.block_size = df.value("block_size", dc.block_size);
    dc.mask_token_id = df.value("mask_token_id", dc.mask_token_id);
    if (df.contains("target_layer_ids") && df["target_layer_ids"].is_array()) {
      dc.target_layer_ids = df["target_layer_ids"].get<std::vector<std::int32_t>>();
    }
    dc.conv_kernel_size = df.value("conv_kernel_size", dc.conv_kernel_size);
    dc.conv_group_size = df.value("conv_group_size", dc.conv_group_size);
    dc.selector_rank = df.value("selector_rank", dc.selector_rank);
    dc.selector_top_k = df.value("selector_top_k", dc.selector_top_k);
  }
}

std::vector<std::string> discover_shards(const fs::path& dir) {
  std::vector<std::string> shards;
  const fs::path idx = dir / "model.safetensors.index.json";
  if (fs::exists(idx)) {
    const auto j = nlohmann::json::parse(read_text_file(idx));
    if (j.contains("weight_map") && j["weight_map"].is_object()) {
      std::set<std::string> uniq;
      for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
        if (it.value().is_string()) {
          uniq.insert(it.value().get<std::string>());
        }
      }
      for (const auto& s : uniq) {
        const fs::path p = dir / s;
        if (fs::exists(p)) {
          shards.push_back(p.string());
        }
      }
    }
  }
  if (shards.empty() && fs::exists(dir / "model.safetensors")) {
    shards.push_back((dir / "model.safetensors").string());
  }
  if (shards.empty()) {
    for (const auto& ent : fs::directory_iterator(dir)) {
      if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
        shards.push_back(ent.path().string());
      }
    }
    std::sort(shards.begin(), shards.end());
  }
  return shards;
}

}  // namespace

ModelConfig parse_model_config_json(const std::string& json_text) {
  const auto j = nlohmann::json::parse(json_text);
  ModelConfig cfg;
  cfg.model_type = j.value("model_type", "muse_glimmer");
  cfg.format = detect_quant_format(j, {});

  const nlohmann::json& tj = j.contains("text_config") ? j["text_config"] : j;
  cfg.text.vocab_size = tj.value("vocab_size", cfg.text.vocab_size);
  cfg.text.hidden_size = tj.value("hidden_size", cfg.text.hidden_size);
  cfg.text.intermediate_size = tj.value("intermediate_size", cfg.text.intermediate_size);
  cfg.text.num_hidden_layers = tj.value("num_hidden_layers", cfg.text.num_hidden_layers);
  cfg.text.num_attention_heads = tj.value("num_attention_heads", cfg.text.num_attention_heads);
  cfg.text.num_key_value_heads = tj.value("num_key_value_heads", cfg.text.num_key_value_heads);
  cfg.text.head_dim = tj.value("head_dim", cfg.text.head_dim);
  cfg.text.sliding_window = tj.value("sliding_window", cfg.text.sliding_window);
  cfg.text.max_position_embeddings = tj.value("max_position_embeddings", cfg.text.max_position_embeddings);
  cfg.text.rms_norm_eps = tj.value("rms_norm_eps", cfg.text.rms_norm_eps);
  cfg.text.post_norm_eps = tj.value("post_norm_eps", cfg.text.post_norm_eps);
  cfg.text.qk_scale_factor = tj.value("qk_scale_factor", cfg.text.qk_scale_factor);
  cfg.text.output_multiplier = tj.value("output_multiplier", cfg.text.output_multiplier);
  cfg.text.final_logit_softcapping = tj.value("final_logit_softcapping", cfg.text.final_logit_softcapping);
  cfg.text.tie_word_embeddings = tj.value("tie_word_embeddings", false);

  cfg.text.bos_token_id = tj.value("bos_token_id", cfg.text.bos_token_id);
  if (tj.contains("eos_token_id")) {
    if (tj["eos_token_id"].is_array() && !tj["eos_token_id"].empty()) {
      cfg.text.eos_token_id = tj["eos_token_id"][0].get<std::int32_t>();
      if (tj["eos_token_id"].size() > 1) {
        cfg.text.eot_token_id = tj["eos_token_id"][1].get<std::int32_t>();
      }
    } else if (tj["eos_token_id"].is_number_integer()) {
      cfg.text.eos_token_id = tj["eos_token_id"].get<std::int32_t>();
    }
  }
  cfg.text.pad_token_id = tj.value("pad_token_id", cfg.text.pad_token_id);
  cfg.text.image_token_id = j.value("image_token_id", cfg.text.image_token_id);
  cfg.text.video_token_id = j.value("video_token_id", cfg.text.video_token_id);

  if (tj.contains("rope_parameters") && tj["rope_parameters"].is_object()) {
    cfg.text.rope_theta = tj["rope_parameters"].value("rope_theta", cfg.text.rope_theta);
  } else {
    cfg.text.rope_theta = tj.value("rope_theta", cfg.text.rope_theta);
  }

  if (tj.contains("layer_types") && tj["layer_types"].is_array()) {
    cfg.text.layer_is_full.clear();
    for (const auto& lt : tj["layer_types"]) {
      cfg.text.layer_is_full.push_back(lt.get<std::string>() == "full_attention");
    }
  }
  if (tj.contains("layer_rope_theta") && tj["layer_rope_theta"].is_array()) {
    cfg.text.layer_rope_theta.clear();
    for (const auto& th : tj["layer_rope_theta"]) {
      cfg.text.layer_rope_theta.push_back(th.get<float>());
    }
  }

  if (j.contains("vision_config") && j["vision_config"].is_object()) {
    const auto& vj = j["vision_config"];
    cfg.vision.enabled = true;
    cfg.vision.hidden_size = vj.value("hidden_size", cfg.vision.hidden_size);
    cfg.vision.intermediate_size = vj.value("intermediate_size", cfg.vision.intermediate_size);
    cfg.vision.num_hidden_layers = vj.value("num_hidden_layers", cfg.vision.num_hidden_layers);
    cfg.vision.num_attention_heads = vj.value("num_attention_heads", cfg.vision.num_attention_heads);
    cfg.vision.head_dim = cfg.vision.hidden_size / std::max(1, cfg.vision.num_attention_heads);
    cfg.vision.patch_size = vj.value("patch_size", cfg.vision.patch_size);
    cfg.vision.patch_temporal = vj.value("patch_temporal", cfg.vision.patch_temporal);
    cfg.vision.merge_size = vj.value("merge_size", cfg.vision.merge_size);
    cfg.vision.pos_emb_height = vj.value("pos_emb_height", cfg.vision.pos_emb_height);
    cfg.vision.pos_emb_width = vj.value("pos_emb_width", cfg.vision.pos_emb_width);
    cfg.vision.layer_norm_eps = vj.value("layer_norm_eps", cfg.vision.layer_norm_eps);
    cfg.vision.out_hidden_size = j.value("out_hidden_size", cfg.vision.out_hidden_size);
    cfg.vision.projector_hidden_size = j.value("projector_hidden_size", cfg.vision.projector_hidden_size);
    if (vj.contains("rope_parameters") && vj["rope_parameters"].is_object()) {
      cfg.vision.rope_theta = vj["rope_parameters"].value("rope_theta", cfg.vision.rope_theta);
    }
    if (vj.contains("layer_types") && vj["layer_types"].is_array()) {
      cfg.vision.layer_is_full.clear();
      for (const auto& lt : vj["layer_types"]) {
        cfg.vision.layer_is_full.push_back(lt.get<std::string>() == "full_attention");
      }
    }
  } else {
    cfg.vision.enabled = false;
  }

  if (cfg.vision.enabled && static_cast<int>(cfg.vision.layer_is_full.size()) != cfg.vision.num_hidden_layers) {
    cfg.vision.layer_is_full.assign(cfg.vision.num_hidden_layers, false);
    for (int l = 0; l < cfg.vision.num_hidden_layers; ++l) {
      cfg.vision.layer_is_full[l] = ((l + 1) % 4 == 0) || (l == cfg.vision.num_hidden_layers - 1);
    }
  }

  build_kv_indices(cfg);
  return cfg;
}

CheckpointManifest load_checkpoint_manifest(const std::string& model_dir_str,
                                            const std::string& assistant_dir_str) {
  const fs::path dir(model_dir_str);
  if (!fs::exists(dir / "config.json")) {
    throw std::runtime_error("Missing config.json in model directory: " + model_dir_str);
  }

  CheckpointManifest m;
  m.model_dir = dir.string();
  const std::string cfg_text = read_text_file(dir / "config.json");
  m.config = parse_model_config_json(cfg_text);
  m.config.model_name = dir.filename().string();
  if (m.config.model_name.empty()) m.config.model_name = "Muse-Glimmer-1.5-30B";

  const auto cfg_j = nlohmann::json::parse(cfg_text);
  m.config.format = detect_quant_format(cfg_j, dir);

  // generation_config.json (optional)
  if (fs::exists(dir / "generation_config.json")) {
    const auto gj = nlohmann::json::parse(read_text_file(dir / "generation_config.json"));
    m.config.text.default_temperature = gj.value("temperature", m.config.text.default_temperature);
    m.config.text.default_top_p = gj.value("top_p", m.config.text.default_top_p);
    m.config.text.default_top_k = gj.value("top_k", m.config.text.default_top_k);
    if (gj.contains("eos_token_id") && gj["eos_token_id"].is_array() && gj["eos_token_id"].size() >= 2) {
      m.config.text.eos_token_id = gj["eos_token_id"][0].get<std::int32_t>();
      m.config.text.eot_token_id = gj["eos_token_id"][1].get<std::int32_t>();
    }
  }

  // processor_config.json (optional)
  if (fs::exists(dir / "processor_config.json")) {
    const auto pj = nlohmann::json::parse(read_text_file(dir / "processor_config.json"));
    if (pj.contains("image_processor") && pj["image_processor"].is_object()) {
      const auto& ip = pj["image_processor"];
      m.config.vision.max_image_tokens = ip.value("max_image_tokens", m.config.vision.max_image_tokens);
      m.config.vision.patch_size = ip.value("patch_size", m.config.vision.patch_size);
      m.config.vision.merge_size = ip.value("merge_size", m.config.vision.merge_size);
      m.config.vision.patch_temporal = ip.value("temporal_patch_size", m.config.vision.patch_temporal);
    }
  }

  if (fs::exists(dir / "tokenizer.json")) {
    m.tokenizer_path = (dir / "tokenizer.json").string();
  }
  if (fs::exists(dir / "chat_template.jinja")) {
    m.chat_template_path = (dir / "chat_template.jinja").string();
  }

  // Inspect safetensors shards (headers only — zero mmap).
  m.shard_paths = discover_shards(dir);
  m.shard_sizes.reserve(m.shard_paths.size());
  bool saw_frac_q4 = false;
  bool saw_nvfp4 = false;
  for (int si = 0; si < static_cast<int>(m.shard_paths.size()); ++si) {
    SafetensorsFile sf(m.shard_paths[si], /*mmap_payload=*/false);
    m.shard_sizes.push_back(sf.file_size());
    for (const auto& [name, entry] : sf.entries()) {
      ShardTensorLocation loc;
      loc.shard_idx = si;
      loc.dtype = entry.dtype;
      loc.shape = entry.shape;
      loc.file_offset = entry.file_offset;
      loc.nbytes = entry.nbytes;
      m.tensors.emplace(name, std::move(loc));

      if (name.find("vision_") != std::string::npos) {
        m.total_vision_bytes += entry.nbytes;
        m.has_vision_weights = true;
      } else {
        m.total_text_bytes += entry.nbytes;
        if (name.find("embed_tokens") != std::string::npos) {
          m.total_embed_bytes += entry.nbytes;
        } else if (name.find("lm_head") != std::string::npos) {
          m.total_lm_head_bytes += entry.nbytes;
        }
        if (name.ends_with(".weight_offset") || name.ends_with(".weight_packed")) {
          saw_frac_q4 = true;
        } else if (name.ends_with(".weight_scale_2")) {
          saw_nvfp4 = true;
        }
      }
    }
  }
  if (saw_frac_q4) {
    m.config.format = CheckpointFormat::INT4_FRAC_Q4;
  } else if (saw_nvfp4) {
    m.config.format = CheckpointFormat::NVFP4;
  }

  // Optional DFlash2 assistant discovery: explicit path or sibling `<model_dir>-assistant`
  fs::path adir;
  if (!assistant_dir_str.empty()) {
    adir = fs::path(assistant_dir_str);
  } else {
    const fs::path cand = fs::path(dir.string() + "-assistant");
    if (fs::exists(cand / "config.json")) {
      adir = cand;
    }
  }
  if (!adir.empty() && fs::exists(adir / "config.json")) {
    m.assistant_dir = adir.string();
    const auto aj = nlohmann::json::parse(read_text_file(adir / "config.json"));
    parse_dflash2_config(aj, adir, m.config.dflash2);
    m.assistant_shard_paths = discover_shards(adir);
    bool asst_frac_q4 = false;
    bool asst_nvfp4 = false;
    for (int si = 0; si < static_cast<int>(m.assistant_shard_paths.size()); ++si) {
      SafetensorsFile sf(m.assistant_shard_paths[si], /*mmap_payload=*/false);
      for (const auto& [name, entry] : sf.entries()) {
        ShardTensorLocation loc;
        loc.shard_idx = si;
        loc.dtype = entry.dtype;
        loc.shape = entry.shape;
        loc.file_offset = entry.file_offset;
        loc.nbytes = entry.nbytes;
        m.assistant_tensors.emplace(name, std::move(loc));
        m.total_assistant_bytes += entry.nbytes;
        m.has_assistant_weights = true;
        if (name.ends_with(".weight_offset") || name.ends_with(".weight_packed")) {
          asst_frac_q4 = true;
        } else if (name.ends_with(".weight_scale_2")) {
          asst_nvfp4 = true;
        }
      }
    }
    if (asst_frac_q4) m.config.dflash2.format = CheckpointFormat::INT4_FRAC_Q4;
    else if (asst_nvfp4) m.config.dflash2.format = CheckpointFormat::NVFP4;
    else m.config.dflash2.format = CheckpointFormat::BF16;
  }

  return m;
}

}  // namespace mask
