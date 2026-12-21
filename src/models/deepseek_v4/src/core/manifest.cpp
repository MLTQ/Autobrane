#include "core/manifest.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace whalord {

namespace {

std::string resolve_across_dirs(
    const std::string& rel_path,
    const std::string& root_dir,
    const std::vector<std::string>& extra_dirs) {
  if (rel_path.empty()) return "";
  fs::path p(rel_path);
  if (p.is_absolute()) return rel_path;
  fs::path candidate = fs::path(root_dir) / p;
  if (fs::exists(candidate)) return candidate.string();
  for (const auto& d : extra_dirs) {
    fs::path alt = fs::path(d) / p;
    if (fs::exists(alt)) return alt.string();
    // Also check flat basename inside extra stripe dir (e.g. /run/media/m/Gold/whalord/layer_01.bin)
    fs::path alt_flat = fs::path(d) / p.filename();
    if (fs::exists(alt_flat)) return alt_flat.string();
  }
  // Return default expected path even if not downloaded yet (useful for whalord-inspect).
  return candidate.string();
}

template <typename T>
T get_or(const nlohmann::json& j, const char* key, T fallback) {
  auto it = j.find(key);
  if (it == j.end() || it->is_null()) return fallback;
  return it->get<T>();
}

}  // namespace

ManifestInfo load_manifest(
    const std::string& model_dir,
    const std::vector<std::string>& extra_search_dirs,
    const std::string& hot_overlay_json,
    std::size_t max_hot_entries) {
  fs::path mpath = fs::path(model_dir);
  if (fs::is_directory(mpath)) {
    mpath /= "manifest.json";
  }
  std::ifstream ifs(mpath);
  if (!ifs) {
    throw std::runtime_error("load_manifest: cannot open " + mpath.string());
  }
  nlohmann::json j = nlohmann::json::parse(ifs);

  ManifestInfo out;
  out.root_dir = mpath.parent_path().string();
  out.format = get_or<std::string>(j, "format", "deepseek-v41-lamq-v1");
  out.tier = get_or<std::string>(j, "tier", "pure_lru");
  out.name = get_or<std::string>(j, "name", "");

  if (j.contains("config")) {
    const auto& c = j.at("config");
    auto& cfg = out.config;
    cfg.dim = get_or<int>(c, "dim", cfg.dim);
    cfg.vocab_size = get_or<int>(c, "vocab_size", cfg.vocab_size);
    cfg.moe_inter_dim = get_or<int>(c, "moe_inter_dim", cfg.moe_inter_dim);
    cfg.n_layers = get_or<int>(c, "n_layers", cfg.n_layers);
    cfg.n_heads = get_or<int>(c, "n_heads", cfg.n_heads);
    cfg.head_dim = get_or<int>(c, "head_dim", cfg.head_dim);
    cfg.qk_rope_head_dim = get_or<int>(c, "qk_rope_head_dim", cfg.qk_rope_head_dim);
    cfg.q_lora_rank = get_or<int>(c, "q_lora_rank", cfg.q_lora_rank);
    cfg.o_lora_rank = get_or<int>(c, "o_lora_rank", cfg.o_lora_rank);
    cfg.o_groups = get_or<int>(c, "o_groups", cfg.o_groups);
    cfg.norm_eps = get_or<double>(c, "norm_eps", cfg.norm_eps);
    cfg.n_routed_experts = get_or<int>(c, "n_routed_experts", cfg.n_routed_experts);
    cfg.n_shared_experts = get_or<int>(c, "n_shared_experts", cfg.n_shared_experts);
    cfg.n_activated_experts = get_or<int>(c, "n_activated_experts", cfg.n_activated_experts);
    cfg.norm_topk_prob = get_or<bool>(c, "norm_topk_prob", cfg.norm_topk_prob);
    cfg.gate_temp = get_or<float>(c, "gate_temp", cfg.gate_temp);
    cfg.route_scale = get_or<float>(c, "route_scale", cfg.route_scale);
    cfg.swiglu_limit = get_or<float>(c, "swiglu_limit", cfg.swiglu_limit);
    cfg.window_size = get_or<int>(c, "window_size", cfg.window_size);
    if (c.contains("compress_ratios") && c.at("compress_ratios").is_array()) {
      cfg.compress_ratios = c.at("compress_ratios").get<std::vector<int>>();
    }
    if (c.contains("kv_source_layer_ids")) {
      cfg.kv_source_layer_ids = c.at("kv_source_layer_ids").get<std::vector<int>>();
    }
    if (c.contains("index_source_layer_ids")) {
      cfg.index_source_layer_ids = c.at("index_source_layer_ids").get<std::vector<int>>();
    }
    cfg.candidate_source_layer_id = get_or<int>(c, "candidate_source_layer_id", cfg.candidate_source_layer_id);
    cfg.candidate_topk_blocks = get_or<int>(c, "candidate_topk_blocks", cfg.candidate_topk_blocks);
    cfg.candidate_block_size = get_or<int>(c, "candidate_block_size", cfg.candidate_block_size);
    cfg.index_n_heads = get_or<int>(c, "index_n_heads", cfg.index_n_heads);
    cfg.index_head_dim = get_or<int>(c, "index_head_dim", cfg.index_head_dim);
    cfg.index_topk = get_or<int>(c, "index_topk", cfg.index_topk);
    cfg.rope_theta = get_or<float>(c, "rope_theta", cfg.rope_theta);
    cfg.compress_rope_theta = get_or<float>(c, "compress_rope_theta", cfg.compress_rope_theta);
    cfg.original_seq_len = get_or<int>(c, "original_seq_len", cfg.original_seq_len);
    cfg.rope_factor = get_or<float>(c, "rope_factor", cfg.rope_factor);
    cfg.hc_mult = get_or<int>(c, "hc_mult", cfg.hc_mult);
    cfg.hc_sinkhorn_iters = get_or<int>(c, "hc_sinkhorn_iters", cfg.hc_sinkhorn_iters);
    cfg.hc_eps = get_or<float>(c, "hc_eps", cfg.hc_eps);
    if (c.contains("engram_layer_ids")) {
      cfg.engram_layer_ids = c.at("engram_layer_ids").get<std::vector<int>>();
    }
    if (c.contains("engram_num_embeddings")) {
      cfg.engram_num_embeddings = c.at("engram_num_embeddings").get<std::vector<std::uint64_t>>();
    }
    cfg.engram_max_ngram_size = get_or<int>(c, "engram_max_ngram_size", cfg.engram_max_ngram_size);
    cfg.engram_vocab_size = get_or<int>(c, "engram_vocab_size", cfg.engram_vocab_size);
    cfg.engram_n_heads = get_or<int>(c, "engram_n_heads", cfg.engram_n_heads);
    cfg.engram_head_dim = get_or<int>(c, "engram_head_dim", cfg.engram_head_dim);
    cfg.engram_pad_id = get_or<int>(c, "engram_pad_id", cfg.engram_pad_id);
    cfg.engram_compressed_vocab_size = get_or<int>(c, "engram_compressed_vocab_size", cfg.engram_compressed_vocab_size);
    cfg.n_mtp_layers = get_or<int>(c, "n_mtp_layers", cfg.n_mtp_layers);
    cfg.dspark_block_size = get_or<int>(c, "dspark_block_size", cfg.dspark_block_size);
    cfg.dspark_n_routed_experts = get_or<int>(c, "dspark_n_routed_experts", cfg.dspark_n_routed_experts);
    cfg.dspark_n_activated_experts = get_or<int>(c, "dspark_n_activated_experts", cfg.dspark_n_activated_experts);
  }
  out.config.ensure_defaults();

  out.spine_path = resolve_across_dirs(get_or<std::string>(j, "spine", "spine.safetensors"), out.root_dir, extra_search_dirs);
  out.compact_path = resolve_across_dirs(get_or<std::string>(j, "frozen_spine", ""), out.root_dir, extra_search_dirs);
  out.embed_path = resolve_across_dirs(get_or<std::string>(j, "embed_path", "embed.bin"), out.root_dir, extra_search_dirs);
  out.engram_format = get_or<std::string>(j, "engram_format", "fp4");
  const std::string engram_repo = get_or<std::string>(j, "engram_repo", "");
  if (!engram_repo.empty()) {
    // Engram sits either inside root_dir or as a sibling folder next to root_dir.
    fs::path sibling = fs::path(out.root_dir).parent_path() / engram_repo;
    if (fs::exists(sibling)) {
      out.engram_dir = sibling.string();
    } else {
      out.engram_dir = resolve_across_dirs(engram_repo, out.root_dir, extra_search_dirs);
    }
  }
  out.dspark_path = resolve_across_dirs(get_or<std::string>(j, "dspark_path", ""), out.root_dir, extra_search_dirs);

  const int n_layers = out.config.n_layers;
  const int n_experts = out.config.n_routed_experts;
  out.layers.resize(static_cast<std::size_t>(n_layers));
  out.experts.resize(static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts));

  std::unordered_map<std::string, std::uint16_t> file_ids;
  auto intern_file = [&](const std::string& p) -> std::uint16_t {
    auto it = file_ids.find(p);
    if (it != file_ids.end()) return it->second;
    const auto id = static_cast<std::uint16_t>(out.backing_files.size());
    out.backing_files.push_back(p);
    file_ids.emplace(p, id);
    return id;
  };

  if (j.contains("layers")) {
    for (const auto& lj : j.at("layers")) {
      const int lid = lj.at("layer_id").get<int>();
      if (lid < 0 || lid >= n_layers) continue;
      LayerManifestEntry le;
      le.layer_id = lid;
      le.rate = parse_weight_rate(lj.at("rate").get<std::string>());
      if (lj.contains("single")) {
        const auto& sj = lj.at("single");
        le.rel_path = sj.at("path").get<std::string>();
        le.stride_bytes = sj.at("stride").get<std::size_t>();
        le.seed = get_or<int>(sj, "seed", 0);
      }
      le.resolved_path = resolve_across_dirs(le.rel_path, out.root_dir, extra_search_dirs);
      out.layers[lid] = le;

      const std::uint16_t fid = intern_file(le.resolved_path);
      // Optional non-destructive dual-NVMe odd-expert striping: if `experts/layer_XX.odd.bin`
      // exists in any `--stripe-dir` (or root_dir), route odd experts (e % 2 == 1) to the second NVMe!
      const std::string odd_rel = "experts/layer_" +
          (lid < 10 ? std::string("0") : std::string("")) + std::to_string(lid) + ".odd.bin";
      const std::string odd_path = resolve_across_dirs(odd_rel, out.root_dir, extra_search_dirs);
      std::uint16_t odd_fid = fid;
      std::size_t odd_stride = 0;
      if (fs::exists(odd_path)) {
        const std::size_t odd_count = static_cast<std::size_t>(n_experts / 2);
        const std::size_t aligned_s = (le.stride_bytes + 4095ULL) & ~4095ULL;
        const std::uint64_t fsz = fs::file_size(odd_path);
        if (fsz >= odd_count * aligned_s) {
          odd_fid = intern_file(odd_path);
          odd_stride = aligned_s;
        } else if (fsz >= odd_count * le.stride_bytes) {
          odd_fid = intern_file(odd_path);
          odd_stride = le.stride_bytes;
        }
      }

      for (int e = 0; e < n_experts; ++e) {
        HybridExpertEntry& he = out.expert(lid, e);
        he.layer_id = static_cast<std::uint16_t>(lid);
        he.expert_id = static_cast<std::uint16_t>(e);
        he.rate = le.rate;
        if (odd_stride > 0 && (e & 1)) {
          he.file_id = odd_fid;
          he.byte_offset = static_cast<std::uint64_t>(e >> 1) * static_cast<std::uint64_t>(odd_stride);
        } else {
          he.file_id = fid;
          he.byte_offset = static_cast<std::uint64_t>(e) * static_cast<std::uint64_t>(le.stride_bytes);
        }
        he.byte_size = static_cast<std::uint32_t>(le.stride_bytes);
        he.flags = 0;
        he.align_pad = 0;
      }
    }
  }

  if (!hot_overlay_json.empty()) {
    apply_hot_mxfp4_overlay(out, hot_overlay_json, max_hot_entries);
  }
  return out;
}

std::size_t apply_hot_mxfp4_overlay(
    ManifestInfo& manifest,
    const std::string& overlay_json_path_in,
    std::size_t max_hot_entries) {
  fs::path op(overlay_json_path_in);
  if (fs::is_directory(op)) {
    if (fs::exists(op / "hot_mxfp4_overlay.json")) op /= "hot_mxfp4_overlay.json";
    else if (fs::exists(op / "overlay.json")) op /= "overlay.json";
  }
  const std::string overlay_json_path = op.string();
  std::ifstream ifs(overlay_json_path);
  if (!ifs) {
    throw std::runtime_error("apply_hot_mxfp4_overlay: cannot open " + overlay_json_path);
  }
  nlohmann::json j = nlohmann::json::parse(ifs);
  const std::string data_file = j.at("data_file").get<std::string>();
  fs::path data_path(data_file);
  if (!data_path.is_absolute()) {
    data_path = fs::path(overlay_json_path).parent_path() / data_path;
  }
  const auto fid = static_cast<std::uint16_t>(manifest.backing_files.size());
  manifest.backing_files.push_back(data_path.string());
  manifest.hot_overlay_path = overlay_json_path;

  const auto default_layout = compute_expert_layout(
      WeightRate::MXFP4,
      static_cast<std::size_t>(manifest.config.dim),
      static_cast<std::size_t>(manifest.config.moe_inter_dim));
  const std::uint64_t stride = get_or<std::uint64_t>(j, "aligned_stride_bytes",
      get_or<std::uint64_t>(j, "stride_bytes", default_layout.total_bytes));
  const std::uint32_t payload_size = static_cast<std::uint32_t>(
      get_or<std::uint64_t>(j, "stride_bytes", default_layout.total_bytes));

  std::size_t promoted = 0;
  for (const auto& ej : j.at("entries")) {
    if (max_hot_entries > 0 && promoted >= max_hot_entries) break;
    const int lid = ej.at("layer").get<int>();
    const int eid = ej.at("expert").get<int>();
    const std::uint64_t slot = ej.at("slot").get<std::uint64_t>();
    const bool pin = get_or<bool>(ej, "pin_l1", true);
    if (lid < 0 || lid >= manifest.config.n_layers || eid < 0 || eid >= manifest.config.n_routed_experts) {
      continue;
    }
    HybridExpertEntry& he = manifest.expert(lid, eid);
    he.rate = WeightRate::MXFP4;
    he.file_id = fid;
    he.byte_offset = slot * stride;
    he.byte_size = payload_size;
    he.align_pad = 0;
    he.set_pin_l1(pin);
    ++promoted;
  }
  return promoted;
}

}  // namespace whalord
