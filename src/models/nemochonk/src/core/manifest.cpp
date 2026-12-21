#include "lechaton/config.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "core/lechaton_safetensors.h"

namespace fs = std::filesystem;

namespace lechaton {

namespace {

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    // trim whitespace
    std::size_t a = item.find_first_not_of(" \t\r\n");
    std::size_t b = item.find_last_not_of(" \t\r\n");
    if (a == std::string::npos) {
      out.emplace_back();
    } else {
      out.push_back(item.substr(a, b - a + 1));
    }
  }
  return out;
}

void build_blocks_from_pattern(ModelConfig& cfg) {
  cfg.blocks.clear();
  cfg.num_gdp_layers = 0;
  cfg.num_dsa_layers = 0;
  cfg.num_moe_layers = 0;
  cfg.num_dense_ffn_layers = 0;

  const std::string& pat = cfg.hybrid_layer_pattern;
  if (pat.empty()) {
    throw std::runtime_error("ModelConfig: hybrid_layer_pattern is empty");
  }
  if (static_cast<int>(pat.size()) != cfg.n_sublayers) {
    throw std::runtime_error("ModelConfig: hybrid_layer_pattern length (" + std::to_string(pat.size()) +
                             ") != n_layers (" + std::to_string(cfg.n_sublayers) + ")");
  }

  for (int i = 0; i < static_cast<int>(pat.size()); ++i) {
    const char ch = pat[static_cast<std::size_t>(i)];
    if (ch == 'M' || ch == '*') {
      BlockSpec blk;
      blk.block_idx = static_cast<int>(cfg.blocks.size());
      blk.mixer_sublayer = i;
      blk.ffn_sublayer = -1;
      blk.mixer = (ch == 'M') ? MixerType::GDP : MixerType::SparseMQA;
      blk.ffn = FfnType::None;
      if (blk.mixer == MixerType::GDP) {
        blk.gdp_idx = cfg.num_gdp_layers++;
      } else {
        blk.dsa_idx = cfg.num_dsa_layers++;
        if (cfg.dsa.enabled && cfg.dsa.topk > 0) {
          if (!cfg.dsa.sharing.empty()) {
            const std::string& mode =
                cfg.dsa.sharing[static_cast<std::size_t>(i) % cfg.dsa.sharing.size()];
            blk.use_sparse = (mode == "full" || mode == "shared");
            blk.has_indexer = (mode == "full");
          } else {
            blk.use_sparse = true;
            blk.has_indexer = true;
          }
        }
      }
      cfg.blocks.push_back(blk);
    } else if (ch == '-' || ch == 'E') {
      if (cfg.blocks.empty() || cfg.blocks.back().ffn != FfnType::None) {
        throw std::runtime_error("ModelConfig: invalid hybrid_layer_pattern near index " +
                                 std::to_string(i));
      }
      auto& blk = cfg.blocks.back();
      if (ch == '-') {
        blk.ffn = FfnType::Dense;
        blk.ffn_sublayer = i;  // Dense FFNs live at their own sublayer index ("layers.1.ffn.ffn.*")
        cfg.num_dense_ffn_layers++;
      } else {
        blk.ffn = FfnType::MoE;
        // In Mistral consolidated checkpoints with shortcut_moe_pos1, MoE tensors live under the
        // paired mixer sublayer index (reconciled dynamically against manifest if ever placed at i).
        blk.ffn_sublayer = blk.mixer_sublayer;
        blk.moe_idx = cfg.num_moe_layers++;
      }
    } else {
      throw std::runtime_error(std::string("ModelConfig: unknown symbol '") + ch +
                               "' in hybrid_layer_pattern");
    }
  }
}

void estimate_analytic_sizes(CheckpointManifest& m) {
  const auto& c = m.config;
  const std::size_t H = static_cast<std::size_t>(c.dim);
  const std::size_t V = static_cast<std::size_t>(c.vocab_size);
  const std::size_t E = static_cast<std::size_t>(c.moe.num_experts);
  const std::size_t bf16 = 2;

  m.embed_bytes = V * H * bf16;
  m.lm_head_bytes = c.tied_embeddings ? 0 : (V * H * bf16);

  // Per GDP layer: wq(H*q_dim) + wk(H*k_dim) + wv(H*v_dim) + wo_gate(H*out_dim) + wo(out_dim*H)
  // + w_decay(n_v*H) + w_beta(n_v*P*H) + conv1d(conv_dim*k) + norms
  const std::size_t gdp_per_layer =
      (H * (c.gdp.q_dim() + c.gdp.k_dim() + c.gdp.v_dim() + c.gdp.out_dim() + c.gdp.out_dim() +
            c.gdp.n_v_heads + c.gdp.n_v_heads * c.gdp.num_householder) +
       static_cast<std::size_t>(c.gdp.conv_dim()) * static_cast<std::size_t>(c.gdp.conv_kernel_size)) *
      bf16;
  m.spine_gdp_bytes = gdp_per_layer * static_cast<std::size_t>(c.num_gdp_layers);

  // Per DSA layer: wq(n_h*hd*H) + wk(n_kv*hd*H) + wv(n_kv*hd*H) + wo(H*n_h*hd) + indexer
  const std::size_t q_sz = static_cast<std::size_t>(c.n_heads) * static_cast<std::size_t>(c.head_dim);
  const std::size_t kv_sz = static_cast<std::size_t>(c.n_kv_heads) * static_cast<std::size_t>(c.head_dim);
  const std::size_t idx_q = static_cast<std::size_t>(c.dsa.n_heads) * static_cast<std::size_t>(c.dsa.head_dim);
  const std::size_t idx_k = static_cast<std::size_t>(c.dsa.head_dim);
  const std::size_t dsa_per_layer =
      (H * (q_sz + 2 * kv_sz + q_sz + idx_q + idx_k + static_cast<std::size_t>(c.dsa.n_heads))) * bf16 +
      ((q_sz + 2 * kv_sz + idx_q) * (H / 32) + H * (q_sz / 32)) * 4;
  m.spine_dsa_bytes = dsa_per_layer * static_cast<std::size_t>(c.num_dsa_layers);

  // Shared experts: 2 * H * (expert_hidden_dim * num_shared) BF16 + qscales
  const std::size_t sh_inter =
      static_cast<std::size_t>(c.moe.expert_hidden_dim) * static_cast<std::size_t>(c.moe.num_shared_experts);
  const std::size_t sh_per_layer =
      (2 * H * sh_inter) * bf16 + (sh_inter * (H / 32) + H * (sh_inter / 32)) * 4;
  m.spine_shared_bytes = sh_per_layer * static_cast<std::size_t>(c.num_moe_layers);

  // Dense FFNs
  const std::size_t dense_inter = static_cast<std::size_t>(c.hidden_dim);
  const std::size_t dense_per_layer =
      (2 * H * dense_inter) * bf16 + (dense_inter * (H / 32) + H * (dense_inter / 32)) * 4;
  m.spine_dense_ffn_bytes = dense_per_layer * static_cast<std::size_t>(c.num_dense_ffn_layers);

  // Routers + latent down/up projs + norms
  const std::size_t L = static_cast<std::size_t>(c.moe.expert_latent_dim);
  m.spine_misc_bytes = static_cast<std::size_t>(c.num_moe_layers) *
                       ((E * H + 2 * H * L) * bf16 + E * 4);

  m.routed_experts_bytes =
      static_cast<std::size_t>(c.num_moe_layers) * E * c.moe.expert_mxfp4_bytes();

  if (c.mtp.enabled) {
    m.mtp_experts_bytes = static_cast<std::size_t>(c.mtp.n_layers) * E * c.moe.expert_mxfp4_bytes();
    m.mtp_spine_bytes =
        (H * 2 * H) * bf16 + (H * (2 * H / 32)) * 4 + dsa_per_layer + sh_per_layer +
        (E * H + 2 * H * L) * bf16;
  }

  if (c.vision.enabled) {
    const std::size_t VH = static_cast<std::size_t>(c.vision.hidden_size);
    const std::size_t VI = static_cast<std::size_t>(c.vision.intermediate_size);
    m.vision_bytes =
        static_cast<std::size_t>(c.vision.num_hidden_layers) * (4 * VH * VH + 3 * VH * VI) * bf16 +
        (VH * VH * 4 + H * VH + H * H) * bf16;
  }

  m.total_checkpoint_bytes = m.embed_bytes + m.lm_head_bytes + m.spine_gdp_bytes + m.spine_dsa_bytes +
                             m.spine_shared_bytes + m.spine_dense_ffn_bytes + m.spine_misc_bytes +
                             m.routed_experts_bytes + m.mtp_experts_bytes + m.mtp_spine_bytes +
                             m.vision_bytes;
}

}  // namespace

ModelConfig ModelConfig::from_json_string(const std::string& json_str) {
  const auto j = nlohmann::json::parse(json_str);
  ModelConfig c;

  c.dim = j.value("dim", 3072);
  c.n_sublayers = j.value("n_layers", 72);
  c.head_dim = j.value("head_dim", 256);
  c.hidden_dim = j.value("hidden_dim", 12288);
  c.n_heads = j.value("n_heads", 16);
  c.n_kv_heads = j.value("n_kv_heads", 1);
  c.rope_theta = j.value("rope_theta", 10000.0f);
  c.norm_eps = j.value("norm_eps", 1e-5f);
  c.vocab_size = j.value("vocab_size", 262144);
  c.tied_embeddings = j.value("tied_embeddings", false);
  c.max_position_embeddings = j.value("max_position_embeddings", j.value("max_seq_len", 1048576));
  if (j.contains("nope") && j["nope"].is_string()) {
    c.is_nope = (j["nope"].get<std::string>() == "nope");
  }
  c.residual_in_fp32 = j.value("residual_in_fp32", false);
  c.unemb_logits_in_fp32 = j.value("unemb_logits_in_fp32", true);
  c.hybrid_layer_pattern = j.at("hybrid_layer_pattern").get<std::string>();
  c.ffn_type = j.value("ffn_type", std::string("squared_relu"));
  c.squared_relu_tanh_clamp_scale = j.value("squared_relu_tanh_clamp_scale", 16.0f);

  if (j.contains("gdp") && j["gdp"].is_object()) {
    const auto& g = j["gdp"];
    c.gdp.n_qk_heads = g.value("n_qk_heads", 24);
    c.gdp.n_v_heads = g.value("n_v_heads", 24);
    c.gdp.qk_head_dim = g.value("qk_head_dim", 128);
    c.gdp.v_head_dim = g.value("v_head_dim", 64);
    c.gdp.conv_kernel_size = g.value("conv_kernel_size", 4);
    c.gdp.num_householder = g.value("num_householder", 3);
    c.gdp.output_gate = g.value("output_gate", std::string("mamba2"));
    if (g.contains("decay") && g["decay"].is_object()) {
      const auto& d = g["decay"];
      c.gdp.decay_activation = d.value("activation", std::string("softplus"));
      if (d.contains("lower_bound") && !d["lower_bound"].is_null()) {
        c.gdp.decay_lower_bound = d["lower_bound"].get<float>();
      }
    }
  }

  if (j.contains("dsa") && j["dsa"].is_object()) {
    const auto& d = j["dsa"];
    c.dsa.enabled = true;
    c.dsa.topk = d.value("topk", 2048);
    c.dsa.n_heads = d.value("n_heads", 4);
    c.dsa.head_dim = d.value("head_dim", 128);
    c.dsa.rope_head_dim = d.value("rope_head_dim", 0);
    c.dsa.match_nope = d.value("match_nope", true);
    c.dsa.ssmax_scaling = d.value("ssmax_scaling", false);
    c.dsa.norm_eps = d.value("norm_eps", 1e-6f);
    c.dsa.fp8_indexer = d.value("fp8_indexer", true);
    c.dsa.fp8_kv_cache = d.value("fp8_kv_cache", true);
    if (d.contains("fp8_kv_cache_scale_floor") && !d["fp8_kv_cache_scale_floor"].is_null()) {
      c.dsa.fp8_kv_cache_scale_floor = d["fp8_kv_cache_scale_floor"].get<float>();
    }
    if (d.contains("fp8_indexer_q_amax_floor") && !d["fp8_indexer_q_amax_floor"].is_null()) {
      c.dsa.fp8_indexer_q_amax_floor = d["fp8_indexer_q_amax_floor"].get<float>();
    }
    if (d.contains("fp8_indexer_k_amax_floor") && !d["fp8_indexer_k_amax_floor"].is_null()) {
      c.dsa.fp8_indexer_k_amax_floor = d["fp8_indexer_k_amax_floor"].get<float>();
    }
    if (d.contains("sharing") && d["sharing"].is_string()) {
      c.dsa.sharing = split_csv(d["sharing"].get<std::string>());
    }
  } else {
    c.dsa.enabled = false;
  }

  if (j.contains("moe") && j["moe"].is_object()) {
    const auto& m = j["moe"];
    c.moe.num_experts = m.value("num_experts", 512);
    c.moe.num_experts_per_tok = m.value("num_experts_per_tok", 10);
    c.moe.num_expert_groups = m.value("num_expert_groups", 1);
    c.moe.num_expert_groups_per_tok = m.value("num_expert_groups_per_tok", 1);
    c.moe.routed_scale = m.value("routed_scale", 3.16f);
    c.moe.expert_hidden_dim = m.value("expert_hidden_dim", 4096);
    c.moe.num_shared_experts = m.value("num_shared_experts", 1);
    c.moe.expert_latent_dim = m.value("expert_latent_dim", 768);
    c.moe.expert_latent_rms_norm = m.value("expert_latent_rms_norm", true);
    c.moe.shortcut_moe_pos1 = m.value("shortcut_moe_pos1", true);
    c.moe.experts_fake_quant = m.value("experts_fake_quant", std::string("mxfp4"));
    c.moe.renorm_strategy = m.value("renorm_strategy", std::string("NORMALIZED_SIGMOID"));
    c.moe.use_load_balancing_bias = m.value("use_load_balancing_bias", true);
    const std::string bs = m.value("router_bias_space", std::string("score"));
    c.moe.router_bias_space = (bs == "logit") ? RouterBiasSpace::Logit : RouterBiasSpace::Score;
  }

  if (j.contains("residual") && j["residual"].is_object() &&
      j["residual"].contains("wide_residual") && j["residual"]["wide_residual"].is_object()) {
    const auto& w = j["residual"]["wide_residual"];
    c.wide_residual.num_residuals = w.value("num_residuals", 3);
    c.wide_residual.wide_embedding = w.value("wide_embedding", false);
    c.wide_residual.write_init_scale = w.value("write_init_scale", 0.01f);
    if (w.contains("retention") && w["retention"].is_object()) {
      c.wide_residual.retention_init = w["retention"].value("init", 0.999f);
      c.wide_residual.max_forget = w["retention"].value("max_forget", 0.1f);
    }
  }

  if (j.contains("vision_encoder") && j["vision_encoder"].is_object()) {
    const auto& v = j["vision_encoder"];
    c.vision.enabled = true;
    c.vision.image_token_id = v.value("image_token_id", 10);
    c.vision.image_break_token_id = v.value("image_break_token_id", 12);
    c.vision.image_end_token_id = v.value("image_end_token_id", 13);
    c.vision.intermediate_size = v.value("intermediate_size", 6144);
    c.vision.num_hidden_layers = v.value("num_hidden_layers", 30);
    c.vision.num_attention_heads = v.value("num_attention_heads", 16);
    c.vision.spatial_merge_size = v.value("spatial_merge_size", 2);
    c.vision.hidden_size = v.value("hidden_size", 2048);
    c.vision.num_channels = v.value("num_channels", 3);
    c.vision.image_size = v.value("image_size", 1540);
    c.vision.max_image_size = v.value("max_image_size", 1540);
    c.vision.patch_size = v.value("patch_size", 14);
    c.vision.rope_theta = v.value("rope_theta", 10000.0f);
    c.vision.add_pre_mm_projector_layer_norm = v.value("add_pre_mm_projector_layer_norm", true);
    c.vision.adapter_bias = v.value("adapter_bias", false);
    c.vision.projector_gelu_tanh_approximate = v.value("projector_gelu_tanh_approximate", true);
  }

  if (j.contains("mtp") && j["mtp"].is_object()) {
    const auto& mtp = j["mtp"];
    c.mtp.enabled = true;
    c.mtp.n_layers = mtp.value("n_layers", 1);
    c.mtp.depth = mtp.value("depth", 3);
    c.mtp.norm_strategy = mtp.value("norm_strategy", std::string("megatron"));
    c.mtp.is_moe = mtp.value("is_moe", true);
    c.mtp.shortcut_moe = mtp.value("shortcut_moe", true);
    if (mtp.contains("dsa") && mtp["dsa"].is_object()) {
      const auto& md = mtp["dsa"];
      c.mtp.dsa.enabled = true;
      c.mtp.dsa.topk = md.value("topk", 2048);
      c.mtp.dsa.n_heads = md.value("n_heads", 4);
      c.mtp.dsa.head_dim = md.value("head_dim", 128);
      c.mtp.dsa.norm_eps = md.value("norm_eps", 1e-6f);
      c.mtp.dsa.fp8_indexer = md.value("fp8_indexer", true);
      c.mtp.dsa.fp8_kv_cache = md.value("fp8_kv_cache", false);
    }
  }

  if (j.contains("quantization") && j["quantization"].is_object()) {
    const auto& q = j["quantization"];
    c.quant.has_mxfp8_scales = (q.value("qformat_weight", std::string("")) == "fp8_e4m3");
    c.quant.block_size_out = q.value("block_size_out", 1);
    c.quant.block_size_in = q.value("block_size_in", 32);
    c.quant.use_ue8m0_for_qscales = q.value("use_ue8m0_for_qscales", true);
    c.quant.quantize_attn_projections = q.value("quantize_attn_projections", true);
    c.quant.quantize_indexer_q_projection = q.value("quantize_indexer_q_projection", true);
  }
  if (j.contains("converted") && j["converted"].is_object()) {
    c.quant.packed_mxfp4_routed_experts =
        j["converted"].value("PackMxfp4RoutedExperts", true);
  }

  build_blocks_from_pattern(c);
  return c;
}

ModelConfig ModelConfig::load_from_params_json(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("ModelConfig: cannot open " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return from_json_string(oss.str());
}

ModelConfig ModelConfig::nemo_chonk_nano_default() {
  ModelConfig c;
  c.dim = 3072;
  c.n_sublayers = 72;
  c.head_dim = 256;
  c.hidden_dim = 12288;
  c.n_heads = 16;
  c.n_kv_heads = 1;
  c.norm_eps = 1e-5f;
  c.vocab_size = 262144;
  c.max_position_embeddings = 1048576;
  c.hybrid_layer_pattern =
      "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
  c.dsa.sharing.assign(72, "off");
  for (int l : {5, 12, 21, 30, 39, 48, 57, 64}) {
    c.dsa.sharing[static_cast<std::size_t>(l)] = "full";
  }
  c.vision.enabled = true;
  c.mtp.enabled = true;
  c.quant.has_mxfp8_scales = true;
  build_blocks_from_pattern(c);
  return c;
}

CheckpointManifest load_checkpoint_manifest(const std::string& model_dir) {
  CheckpointManifest m;
  m.model_dir = model_dir;

  const fs::path dir(model_dir);
  const fs::path params_path = dir / "params.json";
  if (!fs::exists(params_path)) {
    throw std::runtime_error("load_checkpoint_manifest: missing " + params_path.string());
  }
  m.config = ModelConfig::load_from_params_json(params_path.string());

  // Discover safetensors shard filenames from index (or directory scan).
  std::set<std::string> shard_names;
  const fs::path idx_path = dir / "consolidated.safetensors.index.json";
  std::size_t index_total_size = 0;
  if (fs::exists(idx_path)) {
    std::ifstream ifs(idx_path);
    const auto j = nlohmann::json::parse(ifs);
    if (j.contains("metadata") && j["metadata"].contains("total_size")) {
      index_total_size = j["metadata"]["total_size"].get<std::size_t>();
    }
    if (j.contains("weight_map") && j["weight_map"].is_object()) {
      for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
        shard_names.insert(it.value().get<std::string>());
      }
    }
  } else {
    for (const auto& entry : fs::directory_iterator(dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
        shard_names.insert(entry.path().filename().string());
      }
    }
  }

  std::unordered_map<std::string, std::uint16_t> shard_to_id;
  bool all_exist = !shard_names.empty();
  for (const auto& name : shard_names) {
    const std::uint16_t fid = static_cast<std::uint16_t>(m.backing_files.size());
    shard_to_id[name] = fid;
    const fs::path full = dir / name;
    m.backing_files.push_back(full.string());
    const bool ex = fs::exists(full);
    m.backing_files_exist.push_back(ex);
    if (!ex) all_exist = false;
  }
  m.weights_present_on_disk = all_exist;

  if (!all_exist) {
    estimate_analytic_sizes(m);
    if (index_total_size > 0) {
      m.total_checkpoint_bytes = index_total_size;
    }
    return m;
  }

  // Parse headers of all safetensors shards (header-only, zero payload mmap!).
  for (std::uint16_t fid = 0; fid < static_cast<std::uint16_t>(m.backing_files.size()); ++fid) {
    SafetensorsFile sf(m.backing_files[fid], /*mmap_payload=*/false);
    for (const auto& [tname, te] : sf.entries()) {
      TensorLocation loc;
      loc.file_id = fid;
      loc.dtype = te.dtype;
      loc.shape = te.shape;
      loc.file_offset = te.file_offset;
      loc.nbytes = te.nbytes;
      m.total_checkpoint_bytes += te.nbytes;

      // Exact category accounting
      if (tname.rfind("vision_encoder.", 0) == 0 || tname.rfind("vision_language_adapter.", 0) == 0 ||
          tname.rfind("patch_merger.", 0) == 0 || tname.rfind("pre_mm_projector_norm.", 0) == 0) {
        m.vision_bytes += te.nbytes;
      } else if (tname == "tok_embeddings.weight") {
        m.embed_bytes += te.nbytes;
      } else if (tname == "output.weight") {
        m.lm_head_bytes += te.nbytes;
      } else if (tname.rfind("mtp_", 0) == 0) {
        if (tname.find(".experts.") != std::string::npos) {
          m.mtp_experts_bytes += te.nbytes;
        } else {
          m.mtp_spine_bytes += te.nbytes;
        }
      } else if (tname.find(".experts.") != std::string::npos) {
        m.routed_experts_bytes += te.nbytes;
      } else if (tname.find(".shared_experts.") != std::string::npos) {
        m.spine_shared_bytes += te.nbytes;
      } else if (tname.find(".ffn.") != std::string::npos) {
        m.spine_dense_ffn_bytes += te.nbytes;
      } else if (tname.find(".attention.") != std::string::npos) {
        if (tname.find(".indexer.") != std::string::npos ||
            tname.find(".qscale_weight") != std::string::npos) {
          m.spine_dsa_bytes += te.nbytes;
        } else {
          // Refine GDP vs DSA below by sublayer index
          m.spine_gdp_bytes += te.nbytes;
        }
      } else {
        m.spine_misc_bytes += te.nbytes;
      }

      m.tensors.emplace(tname, std::move(loc));
    }
  }

  // Re-bucket attention weights precisely by mixer type (GDP vs DSA).
  m.spine_gdp_bytes = 0;
  m.spine_dsa_bytes = 0;
  for (const auto& blk : m.config.blocks) {
    const std::string pfx = "layers." + std::to_string(blk.mixer_sublayer) + ".attention.";
    for (const auto& [tname, loc] : m.tensors) {
      if (tname.rfind(pfx, 0) == 0) {
        if (blk.mixer == MixerType::GDP) {
          m.spine_gdp_bytes += loc.nbytes;
        } else {
          m.spine_dsa_bytes += loc.nbytes;
        }
      }
    }
  }

  // Reconcile MoE sublayer index (mixer_sublayer vs mixer_sublayer+1) and index all MXFP4 experts!
  const int E = m.config.moe.num_experts;
  const bool has_mtp_moe =
      m.config.mtp.enabled && m.config.mtp.is_moe &&
      m.tensors.find("mtp_layers.0.experts.0.w1.weight") != m.tensors.end();
  m.total_moe_layers_with_mtp = m.config.num_moe_layers + (has_mtp_moe ? 1 : 0);
  m.experts.resize(static_cast<std::size_t>(m.total_moe_layers_with_mtp) * static_cast<std::size_t>(E));

  auto populate_moe_layer = [&](int moe_idx, const std::string& layer_prefix) {
    static constexpr const char* kParts[4] = {
        "w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"};
    for (int e = 0; e < E; ++e) {
      ExpertDiskEntry ent;
      ent.moe_layer_idx = moe_idx;
      ent.expert_id = e;
      std::size_t total_sz = 0;
      for (int p = 0; p < 4; ++p) {
        const std::string tname = layer_prefix + ".experts." + std::to_string(e) + "." + kParts[p];
        auto it = m.tensors.find(tname);
        if (it == m.tensors.end()) {
          throw std::runtime_error("load_checkpoint_manifest: missing expert tensor " + tname);
        }
        ent.piece_file_id[p] = it->second.file_id;
        ent.piece_offset[p] = it->second.file_offset;
        ent.piece_size[p] = it->second.nbytes;
        total_sz += it->second.nbytes;
      }
      ent.file_id = ent.piece_file_id[0];
      ent.byte_offset = ent.piece_offset[0];
      ent.byte_size = total_sz;
      ent.is_contiguous =
          (ent.piece_file_id[0] == ent.piece_file_id[1] &&
           ent.piece_file_id[0] == ent.piece_file_id[2] &&
           ent.piece_file_id[0] == ent.piece_file_id[3] &&
           ent.piece_offset[0] + ent.piece_size[0] == ent.piece_offset[1] &&
           ent.piece_offset[1] + ent.piece_size[1] == ent.piece_offset[2] &&
           ent.piece_offset[2] + ent.piece_size[2] == ent.piece_offset[3]);
      m.experts[static_cast<std::size_t>(moe_idx) * static_cast<std::size_t>(E) +
                static_cast<std::size_t>(e)] = ent;
    }
  };

  for (auto& blk : m.config.blocks) {
    if (blk.ffn != FfnType::MoE) continue;
    std::string pfx = "layers." + std::to_string(blk.ffn_sublayer);
    if (m.tensors.find(pfx + ".experts.0.w1.weight") == m.tensors.end()) {
      // Fallback check at mixer_sublayer + 1
      std::string alt = "layers." + std::to_string(blk.mixer_sublayer + 1);
      if (m.tensors.find(alt + ".experts.0.w1.weight") != m.tensors.end()) {
        blk.ffn_sublayer = blk.mixer_sublayer + 1;
        pfx = alt;
      }
    }
    populate_moe_layer(blk.moe_idx, pfx);
  }
  if (has_mtp_moe) {
    populate_moe_layer(m.config.num_moe_layers, "mtp_layers.0");
  }

  return m;
}

}  // namespace lechaton
