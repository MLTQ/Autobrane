#include "model/spine_weights.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "core/cuda_check.h"
#include "core/safetensors.h"

namespace whalord {

namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1) & ~(a - 1);
}

inline float bf16_bits_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

}  // namespace

SpineWeights::~SpineWeights() { release(); }

void SpineWeights::release() {
  if (gpu_slab_) {
    cudaFree(gpu_slab_);
    gpu_slab_ = nullptr;
    gpu_slab_bytes_ = 0;
  }
  if (embed_mmap_) {
    ::munmap(embed_mmap_, embed_bytes_);
    embed_mmap_ = nullptr;
    embed_bytes_ = 0;
  }
  if (embed_fd_ >= 0) {
    ::close(embed_fd_);
    embed_fd_ = -1;
  }
  layers.clear();
}

void SpineWeights::load(const ManifestInfo& manifest) {
  release();
  dim_ = manifest.config.dim;
  vocab_size_ = manifest.config.vocab_size;

  SafetensorsFile spine_st(manifest.spine_path);
  SafetensorsFile compact_st;
  const bool has_compact = !manifest.compact_path.empty();
  if (has_compact) {
    compact_st = SafetensorsFile(manifest.compact_path);
  }

  // Merge tensor catalog: spine.safetensors overrides compact.safetensors (distilled scales/norms!).
  struct SourceRef {
    const SafetensorsFile* file = nullptr;
    std::string name;
    std::size_t nbytes = 0;
    std::size_t gpu_offset = 0;
  };
  std::vector<SourceRef> uploads;
  std::unordered_map<std::string, std::size_t> name_to_idx;

  auto register_file = [&](const SafetensorsFile& sf, bool override_existing) {
    for (const auto& [name, entry] : sf.entries()) {
      if (name == "engram_token_map") continue;  // CPU-only table
      auto it = name_to_idx.find(name);
      if (it == name_to_idx.end()) {
        name_to_idx[name] = uploads.size();
        uploads.push_back({&sf, name, entry.nbytes, 0});
      } else if (override_existing) {
        uploads[it->second] = {&sf, name, entry.nbytes, 0};
      }
    }
  };

  if (has_compact) register_file(compact_st, false);
  register_file(spine_st, true);  // Spine wins on any duplicate key!

  std::size_t total_gpu = 0;
  for (auto& u : uploads) {
    u.gpu_offset = total_gpu;
    total_gpu = align_up(total_gpu + u.nbytes, 256);
  }

  WHALORD_CUDA_CHECK(cudaMalloc(&gpu_slab_, total_gpu));
  gpu_slab_bytes_ = total_gpu;

  // Upload all tensors into the single GPU slab.
  for (const auto& u : uploads) {
    void* dst = static_cast<std::uint8_t*>(gpu_slab_) + u.gpu_offset;
    WHALORD_CUDA_CHECK(cudaMemcpy(dst, u.file->data(u.name), u.nbytes, cudaMemcpyHostToDevice));
  }

  auto get_ptr = [&](const std::string& name, bool required = true) -> const void* {
    auto it = name_to_idx.find(name);
    if (it == name_to_idx.end()) {
      if (required) throw std::runtime_error("SpineWeights: missing required tensor " + name);
      return nullptr;
    }
    return static_cast<const std::uint8_t*>(gpu_slab_) + uploads[it->second].gpu_offset;
  };

  auto get_rtr = [&](const std::string& prefix, int M, int K) -> RtrMatrixRef {
    RtrMatrixRef r;
    r.codes = static_cast<const std::uint32_t*>(get_ptr(prefix + ".codes"));
    r.scales = static_cast<const __half*>(get_ptr(prefix + ".scales"));
    r.M = M;
    r.K = K;
    return r;
  };

  // Codebooks & Paley-RHT
  rtr_cbs_.cb_rtr2 = static_cast<const float*>(get_ptr("codebooks.rtr2", false));
  rtr_cbs_.cb_rtr2p5 = static_cast<const float*>(get_ptr("codebooks.rtr2p5", false));
  rtr_cbs_.cb_rtr3 = static_cast<const float*>(get_ptr("codebooks.rtr3", false));
  rtr_cbs_.cb_rtr3p5 = static_cast<const float*>(get_ptr("codebooks.rtr3p5", false));
  rtr_cbs_.cb_rtr4 = static_cast<const float*>(get_ptr("codebooks.rtr4"));
  cb_lm6 = static_cast<const float*>(get_ptr("codebooks.lm6"));

  paley_1280 = static_cast<const float*>(get_ptr("codebooks.paley.1280"));
  paley_2304 = static_cast<const float*>(get_ptr("codebooks.paley.2304"));
  paley_4096 = static_cast<const float*>(get_ptr("codebooks.paley.4096"));
  paley_5120 = static_cast<const float*>(get_ptr("codebooks.paley.5120"));
  paley_8192 = static_cast<const float*>(get_ptr("codebooks.paley.8192"));
  if (spine_st.has("codebooks.paley.4096")) {
    paley0_4096 = *static_cast<const float*>(spine_st.data("codebooks.paley.4096"));
  }
  if (spine_st.has("codebooks.paley.8192")) {
    paley0_8192 = *static_cast<const float*>(spine_st.data("codebooks.paley.8192"));
  }

  sign_1280 = static_cast<const float*>(get_ptr("codebooks.sign_scale.1280.0"));
  sign_2304 = static_cast<const float*>(get_ptr("codebooks.sign_scale.2304.0"));
  sign_4096 = static_cast<const float*>(get_ptr("codebooks.sign_scale.4096.0"));
  sign_5120 = static_cast<const float*>(get_ptr("codebooks.sign_scale.5120.0"));
  sign_8192 = static_cast<const float*>(get_ptr("codebooks.sign_scale.8192.0"));

  rtr_cbs_.paley_inter = paley_2304;
  rtr_cbs_.sign_scale_inter = sign_2304;

  // Engram compressed token map (CPU-resident)
  std::vector<std::int32_t> tmap(static_cast<std::size_t>(vocab_size_), 0);
  if (spine_st.has("engram_token_map")) {
    std::memcpy(tmap.data(), spine_st.data("engram_token_map"), tmap.size() * sizeof(std::int32_t));
  }
  engram_hash_ = kernels::EngramHashTable::build_deepseek_v41(manifest.config, std::move(tmap));

  // Final norm + LM6 output head
  final_norm = static_cast<const __nv_bfloat16*>(get_ptr("norm.weight"));
  head_codes = static_cast<const std::uint8_t*>(get_ptr("head.codes"));
  head_scales = static_cast<const __half*>(get_ptr("head.scales"));

  // Per-layer weights
  const auto& cfg = manifest.config;
  layers.resize(static_cast<std::size_t>(cfg.n_layers));
  for (int lid = 0; lid < cfg.n_layers; ++lid) {
    auto& lw = layers[lid];
    const std::string p = "layers." + std::to_string(lid) + ".";

    lw.attn_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn_norm.weight"));
    lw.ffn_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "ffn_norm.weight"));
    lw.q_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.q_norm.weight"));
    lw.kv_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.kv_norm.weight"));
    lw.attn_sink = static_cast<const float*>(get_ptr(p + "attn.attn_sink"));

    lw.wq_a = get_rtr(p + "attn.wq_a", cfg.q_lora_rank, cfg.dim);
    lw.wq_b = get_rtr(p + "attn.wq_b", cfg.n_heads * cfg.head_dim, cfg.q_lora_rank);
    lw.wkv = get_rtr(p + "attn.wkv", cfg.head_dim, cfg.dim);
    lw.wo_a = get_rtr(p + "attn.wo_a", cfg.o_groups * cfg.o_lora_rank, (cfg.n_heads * cfg.head_dim) / cfg.o_groups);
    lw.wo_b = get_rtr(p + "attn.wo_b", cfg.dim, cfg.o_groups * cfg.o_lora_rank);

    lw.shared_w1 = get_rtr(p + "ffn.shared_experts.w1", cfg.moe_inter_dim, cfg.dim);
    lw.shared_w2 = get_rtr(p + "ffn.shared_experts.w2", cfg.dim, cfg.moe_inter_dim);
    lw.shared_w3 = get_rtr(p + "ffn.shared_experts.w3", cfg.moe_inter_dim, cfg.dim);

    lw.gate_weight = static_cast<const __nv_bfloat16*>(get_ptr(p + "ffn.gate.weight"));
    lw.gate_bias = static_cast<const float*>(get_ptr(p + "ffn.gate.bias"));

    lw.hc_attn_fn = static_cast<const float*>(get_ptr(p + "hc_attn_fn"));
    lw.hc_attn_base = static_cast<const float*>(get_ptr(p + "hc_attn_base"));
    lw.hc_attn_scale = static_cast<const float*>(get_ptr(p + "hc_attn_scale"));
    lw.hc_ffn_fn = static_cast<const float*>(get_ptr(p + "hc_ffn_fn"));
    lw.hc_ffn_base = static_cast<const float*>(get_ptr(p + "hc_ffn_base"));
    lw.hc_ffn_scale = static_cast<const float*>(get_ptr(p + "hc_ffn_scale"));

    lw.compress_ratio = (lid < static_cast<int>(cfg.compress_ratios.size())) ? cfg.compress_ratios[lid] : 0;
    if (std::find(cfg.kv_source_layer_ids.begin(), cfg.kv_source_layer_ids.end(), lid) !=
        cfg.kv_source_layer_ids.end()) {
      lw.has_compressor = true;
      lw.comp_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.compressor.norm.weight"));
      lw.comp_wkv = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.compressor.wkv.weight"));
      if (lw.compress_ratio > 1) {
        lw.comp_wgate = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.compressor.wgate.weight"));
      }
    }

    if (std::find(cfg.index_source_layer_ids.begin(), cfg.index_source_layer_ids.end(), lid) !=
        cfg.index_source_layer_ids.end()) {
      lw.has_indexer = true;
      lw.idx_wq_b.weight = static_cast<const std::uint8_t*>(get_ptr(p + "attn.indexer.wq_b.weight"));
      lw.idx_wq_b.scale = static_cast<const std::uint8_t*>(get_ptr(p + "attn.indexer.wq_b.scale"));
      lw.idx_wq_b.M = cfg.index_n_heads * cfg.index_head_dim;
      lw.idx_wq_b.K = cfg.q_lora_rank;
      lw.idx_weights_proj = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.indexer.weights_proj.weight"));
      if (lw.has_compressor) {
        lw.indexer_owns_k = true;
        lw.idx_wk = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.indexer.wk.weight"));
        lw.idx_k_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.indexer.k_norm.weight"));
      }
    }

    for (std::size_t ei = 0; ei < cfg.engram_layer_ids.size(); ++ei) {
      if (cfg.engram_layer_ids[ei] == lid) {
        lw.has_engram = true;
        lw.engram_layer_idx = static_cast<int>(ei);
        lw.engram_q_weight = static_cast<const __nv_bfloat16*>(get_ptr(p + "engram.q_weight"));
        lw.engram_k_weight = static_cast<const __nv_bfloat16*>(get_ptr(p + "engram.k_weight"));
        lw.engram_wkv.weight = static_cast<const std::uint8_t*>(get_ptr(p + "engram.wkv.weight"));
        lw.engram_wkv.scale = static_cast<const std::uint8_t*>(get_ptr(p + "engram.wkv.scale"));
        lw.engram_wkv.M = (cfg.hc_mult + 1) * cfg.dim;
        lw.engram_wkv.K = kernels::EngramHashTable::kHashCols * cfg.engram_head_dim;
      }
    }
  }

  // Host-mmap embed.bin (1.32 GB BF16, 0 bytes VRAM!)
  embed_fd_ = ::open(manifest.embed_path.c_str(), O_RDONLY);
  if (embed_fd_ < 0) {
    throw std::runtime_error("SpineWeights: failed to open embed.bin at " + manifest.embed_path);
  }
  struct stat st {};
  if (::fstat(embed_fd_, &st) != 0) {
    release();
    throw std::runtime_error("SpineWeights: failed to stat " + manifest.embed_path);
  }
  embed_bytes_ = static_cast<std::size_t>(st.st_size);
  embed_mmap_ = ::mmap(nullptr, embed_bytes_, PROT_READ, MAP_PRIVATE, embed_fd_, 0);
  if (embed_mmap_ == MAP_FAILED) {
    embed_mmap_ = nullptr;
    release();
    throw std::runtime_error("SpineWeights: mmap failed for " + manifest.embed_path);
  }
}

void SpineWeights::lookup_embed_f32(int token_id, float* dst_f32) const {
  if (!embed_mmap_ || token_id < 0 || token_id >= vocab_size_) {
    std::memset(dst_f32, 0, static_cast<std::size_t>(dim_) * sizeof(float));
    return;
  }
  const auto* row = reinterpret_cast<const std::uint16_t*>(embed_mmap_) +
                    static_cast<std::size_t>(token_id) * static_cast<std::size_t>(dim_);
  for (int d = 0; d < dim_; ++d) {
    dst_f32[d] = bf16_bits_to_f32(row[d]);
  }
}

}  // namespace whalord
