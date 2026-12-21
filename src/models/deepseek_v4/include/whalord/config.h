#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "whalord/codec.h"

namespace whalord {

struct DeepSeekV41Config {
  int dim = 5120;
  int vocab_size = 129280;
  int moe_inter_dim = 2304;
  int n_layers = 40;
  int n_heads = 64;
  int head_dim = 512;
  int qk_rope_head_dim = 64;
  int q_lora_rank = 1280;
  int o_lora_rank = 1024;
  int o_groups = 8;
  double norm_eps = 1e-20;

  // MoE
  int n_routed_experts = 384;
  int n_shared_experts = 1;
  int n_activated_experts = 6;
  bool norm_topk_prob = true;
  float gate_temp = 1.0f;
  float route_scale = 1.5f;
  float swiglu_limit = 10.0f;

  // Sparse latent KV + 2-level indexer
  int window_size = 128;
  std::vector<int> compress_ratios;
  std::vector<int> kv_source_layer_ids = {2, 8, 14, 20};
  std::vector<int> index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
  int candidate_source_layer_id = 20;
  int candidate_topk_blocks = 2048;
  int candidate_block_size = 8;
  int index_n_heads = 32;
  int index_head_dim = 128;
  int index_topk = 512;

  // RoPE + YaRN
  float rope_theta = 10000.0f;
  float compress_rope_theta = 160000.0f;
  int original_seq_len = 65536;
  float rope_factor = 16.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;

  // 4-stream Hyper-Connections
  int hc_mult = 4;
  int hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  // Engram conditional memory (disk-streamed, 0 GB VRAM)
  std::vector<int> engram_layer_ids = {1, 14};
  std::vector<std::uint64_t> engram_num_embeddings = {384006168ULL, 384016682ULL};
  int engram_max_ngram_size = 4;
  int engram_vocab_size = 16000000;
  int engram_n_heads = 8;
  int engram_head_dim = 256;
  int engram_pad_id = 2;
  int engram_compressed_vocab_size = 99092;

  // DSpark 3-layer block-5 speculative drafter
  int n_mtp_layers = 3;
  int dspark_block_size = 5;
  std::vector<int> dspark_target_layer_ids = {37, 38, 39};
  int dspark_noise_token_id = 128799;
  int dspark_markov_rank = 256;
  int dspark_n_routed_experts = 128;
  int dspark_n_activated_experts = 3;

  // Populates default DeepSeek-V4.1-Flash-1214 compress_ratios if empty.
  void ensure_defaults() {
    if (compress_ratios.empty()) {
      compress_ratios.assign(static_cast<std::size_t>(n_layers + n_mtp_layers), 0);
      for (int i = 2; i < 20 && i < n_layers; ++i) compress_ratios[i] = 2;
      for (int i = 20; i < n_layers; ++i) compress_ratios[i] = 1;
    }
  }
};

// Descriptor for a single routed expert (layer_id, expert_id) in Whalord's Hybrid Expert Table.
// Supports mixing Hot-MXFP4 (from an overlay file) and Cold-RTR (from striped layer_XX.bin files)
// at individual expert granularity!
struct HybridExpertEntry {
  std::uint16_t layer_id = 0;
  std::uint16_t expert_id = 0;
  WeightRate rate = WeightRate::Unknown;
  std::uint16_t file_id = 0;       // Index into MultiDriveStore file table
  std::uint8_t flags = 0;          // bit 0: pin_l1 (never evict from primary GPU VRAM)
  std::uint8_t reserved = 0;
  std::uint64_t byte_offset = 0;   // Byte offset inside file_id (4 KiB aligned when O_DIRECT overlay)
  std::uint32_t byte_size = 0;     // Exact expert record size in bytes
  std::uint32_t align_pad = 0;     // Leading bytes to skip if byte_offset was rounded down for O_DIRECT

  bool pin_l1() const noexcept { return (flags & 1u) != 0u; }
  void set_pin_l1(bool v) noexcept {
    if (v) flags |= 1u;
    else flags &= static_cast<std::uint8_t>(~1u);
  }
};

struct LayerManifestEntry {
  int layer_id = 0;
  WeightRate rate = WeightRate::Unknown;
  std::string rel_path;         // e.g. "experts/layer_00.bin"
  std::string resolved_path;    // Resolved across striped search directories
  std::size_t stride_bytes = 0;
  int seed = 0;
};

struct ManifestInfo {
  std::string format;           // "deepseek-v41-lamq-v1"
  std::string tier;             // "pure_lru", "single_rate", "mxfp4"
  std::string name;
  std::string root_dir;
  std::string spine_path;       // spine.safetensors
  std::string compact_path;     // compact.safetensors (optional)
  std::string embed_path;       // embed.bin
  std::string engram_dir;       // engram-fp4 or engram-fp8 directory
  std::string engram_format = "fp4";
  std::string dspark_path;      // dspark_rtr2.safetensors (optional)
  std::string hot_overlay_path; // Optional Whalord Hot-MXFP4 overlay JSON/bin

  DeepSeekV41Config config;
  std::vector<LayerManifestEntry> layers;

  // Flat [n_layers * n_routed_experts] hybrid dispatch table (supports per-expert MXFP4 promotion).
  std::vector<std::string> backing_files;
  std::vector<HybridExpertEntry> experts;

  const HybridExpertEntry& expert(int layer_id, int expert_id) const {
    return experts[static_cast<std::size_t>(layer_id) * static_cast<std::size_t>(config.n_routed_experts) +
                   static_cast<std::size_t>(expert_id)];
  }
  HybridExpertEntry& expert(int layer_id, int expert_id) {
    return experts[static_cast<std::size_t>(layer_id) * static_cast<std::size_t>(config.n_routed_experts) +
                   static_cast<std::size_t>(expert_id)];
  }
};

}  // namespace whalord
