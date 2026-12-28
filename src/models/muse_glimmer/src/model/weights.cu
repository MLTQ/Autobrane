#include "model/weights.h"

#include "core/mask_cuda_check.h"
#include "core/mask_safetensors.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace mask {
namespace {

class ShardPool {
 public:
  explicit ShardPool(const std::vector<std::string>& paths) {
    files_.reserve(paths.size());
    for (const auto& p : paths) {
      files_.push_back(std::make_unique<SafetensorsFile>(p, /*mmap_payload=*/true));
    }
  }

  bool find(const std::string& name, const SafetensorsFile*& out_file,
            const SafetensorEntry*& out_entry) const {
    for (const auto& sf : files_) {
      if (sf->has(name)) {
        out_file = sf.get();
        out_entry = &sf->info(name);
        return true;
      }
    }
    return false;
  }

  const void* get_data(const std::string& name, const SafetensorEntry*& out_entry) const {
    const SafetensorsFile* sf = nullptr;
    if (!find(name, sf, out_entry)) {
      throw std::runtime_error("ModelWeights: missing tensor '" + name + "'");
    }
    return sf->data(name);
  }

 private:
  std::vector<std::unique_ptr<SafetensorsFile>> files_;
};

int env_split_or(const char* name, int fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return fallback;
  const int parsed = std::atoi(v);
  return (parsed > 0) ? parsed : fallback;
}

// Reusable bounded-VRAM GPU staging buffer for load-time FRAC_Q4_256 -> 16x256 MMA tile repacking.
struct RepackStaging {
  static constexpr std::size_t kMaxPackedBytes = 16ULL * 1024 * 1024;  // 16 MiB peak staging!
  static constexpr std::size_t kMaxMetaBytes = 2ULL * 1024 * 1024;     // 2 MiB for scales/offsets
  std::uint8_t* d_wp = nullptr;
  __half* d_ws = nullptr;
  __half* d_wo = nullptr;
  cudaStream_t stream = nullptr;

  RepackStaging() {
    MASK_CUDA_CHECK(cudaMalloc(&d_wp, kMaxPackedBytes));
    MASK_CUDA_CHECK(cudaMalloc(&d_ws, kMaxMetaBytes));
    MASK_CUDA_CHECK(cudaMalloc(&d_wo, kMaxMetaBytes));
    MASK_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~RepackStaging() {
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
    if (d_wp) cudaFree(d_wp);
    if (d_ws) cudaFree(d_ws);
    if (d_wo) cudaFree(d_wo);
  }
};

}  // namespace

ModelWeights::~ModelWeights() { release(); }

void* ModelWeights::alloc_gpu(std::size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  MASK_CUDA_CHECK(cudaMalloc(&ptr, bytes));
  gpu_allocs_.push_back(ptr);
  gpu_bytes_ += bytes;
  return ptr;
}

void* ModelWeights::alloc_host(std::size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  // Allocate as UVA device-mapped pinned memory so GPU embed gather kernels can read rows
  // zero-copy over PCIe (~2 us for 16 rows, 0 B VRAM!), unlocking single-graph spec rounds!
  MASK_CUDA_CHECK(cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped));
  host_allocs_.push_back(ptr);
  host_bytes_ += bytes;
  return ptr;
}

void ModelWeights::release() {
  if (!gpu_allocs_.empty()) {
    cudaSetDevice(device_id_);
    for (void* p : gpu_allocs_) cudaFree(p);
    gpu_allocs_.clear();
  }
  for (void* p : host_allocs_) cudaFreeHost(p);
  host_allocs_.clear();
  gpu_bytes_ = 0;
  host_bytes_ = 0;
  embed_dev_mapped_ = false;
  w4a8_packed_ = false;
  layers_.clear();
  vision_ = VisionWeights{};
  dflash2_ = DFlash2Weights{};
  final_norm_ = nullptr;
  embed_tokens_ = {};
  embed_tokens_dev_ = {};
  lm_head_ = {};
  lm_head_mma_ = {};
}

void ModelWeights::load(const CheckpointManifest& manifest, bool embed_on_cpu, bool load_vision,
                        bool load_assistant, int device_id) {
  release();
  device_id_ = device_id;
  embed_on_cpu_ = embed_on_cpu;
  MASK_CUDA_CHECK(cudaSetDevice(device_id_));

  auto upload_blob = [&](const void* src, std::size_t nbytes, bool on_cpu) -> const void* {
    if (on_cpu) {
      void* dst = alloc_host(nbytes);
      std::memcpy(dst, src, nbytes);
      return dst;
    }
    void* dst = alloc_gpu(nbytes);
    MASK_CUDA_CHECK(cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice));
    return dst;
  };

  auto load_bf16 = [&](const ShardPool& pool, const std::string& name, bool optional = false)
      -> const __nv_bfloat16* {
    const SafetensorsFile* sf = nullptr;
    const SafetensorEntry* ent = nullptr;
    if (!pool.find(name, sf, ent)) {
      if (optional) return nullptr;
      throw std::runtime_error("ModelWeights: missing BF16 tensor '" + name + "'");
    }
    if (ent->dtype == "BF16") {
      return static_cast<const __nv_bfloat16*>(upload_blob(sf->data(name), ent->nbytes, false));
    }
    if (ent->dtype == "F32") {
      const std::size_t n = ent->nbytes / 4;
      std::vector<__nv_bfloat16> tmp(n);
      const float* src = static_cast<const float*>(sf->data(name));
      for (std::size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(src[i]);
      return static_cast<const __nv_bfloat16*>(upload_blob(tmp.data(), n * 2, false));
    }
    throw std::runtime_error("ModelWeights: unexpected dtype '" + ent->dtype + "' for '" + name + "'");
  };

  auto is_frac_q4 = [&](const ShardPool& pool, const std::string& prefix) -> bool {
    const SafetensorsFile* sf = nullptr;
    const SafetensorEntry* ent = nullptr;
    return pool.find(prefix + ".weight_packed", sf, ent) &&
           pool.find(prefix + ".weight_offset", sf, ent);
  };

  auto load_quant_matrix = [&](const ShardPool& pool, const std::string& prefix,
                               bool on_cpu = false) -> kernels::QuantMatrixView {
    kernels::QuantMatrixView q{};
    const SafetensorsFile* sf = nullptr;
    const SafetensorEntry* ent = nullptr;

    if (!on_cpu) {
      q.bias = load_bf16(pool, prefix + ".bias", /*optional=*/true);
    }

    // 1. FRAC_Q4_256
    if (is_frac_q4(pool, prefix)) {
      const SafetensorEntry* ep = nullptr;
      const SafetensorEntry* es = nullptr;
      const SafetensorEntry* eo = nullptr;
      const void* dp = pool.get_data(prefix + ".weight_packed", ep);
      const void* ds = pool.get_data(prefix + ".weight_scale", es);
      const void* doff = pool.get_data(prefix + ".weight_offset", eo);
      q.format = kernels::WeightFormat::FRAC_Q4_256;
      q.N = static_cast<int>(ep->shape.at(0));
      q.K = static_cast<int>(ep->shape.at(1) * 2);
      q.weight = upload_blob(dp, ep->nbytes, on_cpu);
      q.scale = upload_blob(ds, es->nbytes, on_cpu);
      q.offset = upload_blob(doff, eo->nbytes, on_cpu);
      return q;
    }

    // 2. INT4_AFFINE_32 (vision PTQ)
    if (pool.find(prefix + ".weight_packed", sf, ent) &&
        pool.find(prefix + ".weight_min", sf, ent)) {
      const SafetensorEntry* ep = nullptr;
      const SafetensorEntry* es = nullptr;
      const SafetensorEntry* em = nullptr;
      const void* dp = pool.get_data(prefix + ".weight_packed", ep);
      const void* ds = pool.get_data(prefix + ".weight_scale", es);
      const void* dm = pool.get_data(prefix + ".weight_min", em);
      q.format = kernels::WeightFormat::INT4_AFFINE_32;
      q.N = static_cast<int>(ep->shape.at(0));
      q.K = static_cast<int>(ep->shape.at(1) * 2);
      q.weight = upload_blob(dp, ep->nbytes, on_cpu);
      q.scale = upload_blob(ds, es->nbytes, on_cpu);
      q.offset = upload_blob(dm, em->nbytes, on_cpu);
      return q;
    }

    // 3. NVFP4_16
    if (pool.find(prefix + ".weight_scale_2", sf, ent)) {
      const SafetensorEntry* ew = nullptr;
      const SafetensorEntry* es = nullptr;
      const SafetensorEntry* es2 = nullptr;
      const void* dw = pool.get_data(prefix + ".weight", ew);
      const void* ds = pool.get_data(prefix + ".weight_scale", es);
      const void* ds2 = pool.get_data(prefix + ".weight_scale_2", es2);
      q.format = kernels::WeightFormat::NVFP4_16;
      q.N = static_cast<int>(ew->shape.at(0));
      q.K = static_cast<int>(ew->shape.at(1) * 2);
      q.weight = upload_blob(dw, ew->nbytes, on_cpu);
      q.scale = upload_blob(ds, es->nbytes, on_cpu);
      float sc2 = 1.0f;
      if (es2->dtype == "F32") std::memcpy(&sc2, ds2, sizeof(float));
      else if (es2->dtype == "BF16") {
        __nv_bfloat16 b;
        std::memcpy(&b, ds2, 2);
        sc2 = __bfloat162float(b);
      }
      q.global_scale = sc2;
      return q;
    }

    // 4. MXFP8_32
    if (pool.find(prefix + ".weight_scale_inv", sf, ent)) {
      const SafetensorEntry* ew = nullptr;
      const SafetensorEntry* es = nullptr;
      const void* dw = pool.get_data(prefix + ".weight", ew);
      const void* ds = pool.get_data(prefix + ".weight_scale_inv", es);
      q.format = kernels::WeightFormat::MXFP8_32;
      q.N = static_cast<int>(ew->shape.at(0));
      q.K = static_cast<int>(ew->shape.at(1));
      q.weight = upload_blob(dw, ew->nbytes, on_cpu);
      q.scale = upload_blob(ds, es->nbytes, on_cpu);
      return q;
    }

    // 5. INT8_SYM_32
    if (pool.find(prefix + ".weight", sf, ent) && ent->dtype == "I8") {
      const SafetensorEntry* ew = nullptr;
      const SafetensorEntry* es = nullptr;
      const void* dw = pool.get_data(prefix + ".weight", ew);
      const void* ds = pool.get_data(prefix + ".weight_scale", es);
      q.format = kernels::WeightFormat::INT8_SYM_32;
      q.N = static_cast<int>(ew->shape.at(0));
      q.K = static_cast<int>(ew->shape.at(1));
      q.weight = upload_blob(dw, ew->nbytes, on_cpu);
      q.scale = upload_blob(ds, es->nbytes, on_cpu);
      return q;
    }

    // 6. Standard BF16
    const SafetensorEntry* ew = nullptr;
    const void* dw = pool.get_data(prefix + ".weight", ew);
    q.format = kernels::WeightFormat::BF16;
    q.N = static_cast<int>(ew->shape.at(0));
    q.K = static_cast<int>(ew->shape.at(1));
    q.weight = upload_blob(dw, ew->nbytes, on_cpu);
    return q;
  };

  // Load main model shards
  ShardPool main_pool(manifest.shard_paths);
  const auto& tc = manifest.config.text;

  // Check if text backbone is FRAC_Q4_256 with MMA-aligned shapes (Muse-Glimmer-1.5-30B-INT4).
  const bool pack_w4a8 =
      (manifest.config.format == CheckpointFormat::INT4_FRAC_Q4) &&
      is_frac_q4(main_pool, "lm_head") &&
      is_frac_q4(main_pool, "model.language_model.layers.0.self_attn.q_proj") &&
      (tc.hidden_size % 256 == 0) && (tc.intermediate_size % 256 == 0) &&
      ((tc.num_attention_heads * tc.head_dim) % 256 == 0) &&
      (tc.vocab_size % 16 == 0);

  std::unique_ptr<RepackStaging> staging;
  if (pack_w4a8) {
    staging = std::make_unique<RepackStaging>();
  }

  auto pack_stacked_mma = [&](const ShardPool& pool, const std::vector<std::string>& prefixes,
                              int split, int local_k_warps = 1) -> kernels::PackedQ4MmaMatrix {
    int total_rows = 0;
    int K = 0;
    struct Part {
      const std::uint8_t* wp;
      const __half* ws;
      const __half* wo;
      int rows;
    };
    std::vector<Part> parts;
    parts.reserve(prefixes.size());
    for (const auto& pfx : prefixes) {
      const SafetensorEntry *ep = nullptr, *es = nullptr, *eo = nullptr;
      const void* dp = pool.get_data(pfx + ".weight_packed", ep);
      const void* ds = pool.get_data(pfx + ".weight_scale", es);
      const void* doff = pool.get_data(pfx + ".weight_offset", eo);
      const int rows = static_cast<int>(ep->shape.at(0));
      const int cols = static_cast<int>(ep->shape.at(1) * 2);
      if (K == 0) K = cols;
      else if (K != cols) {
        throw std::runtime_error("ModelWeights: mismatched K while stacking MMA matrix " + pfx);
      }
      parts.push_back(Part{static_cast<const std::uint8_t*>(dp),
                           static_cast<const __half*>(ds),
                           static_cast<const __half*>(doff), rows});
      total_rows += rows;
    }
    if (total_rows <= 0 || (total_rows % 16) != 0 || K <= 0 || (K % 256) != 0) {
      throw std::runtime_error("ModelWeights: unaligned MMA matrix shape [" +
                               std::to_string(total_rows) + ", " + std::to_string(K) + "]");
    }

    const std::size_t tile_bytes = kernels::PackedQ4MmaMatrix::bytes_for(total_rows, K);
    auto* dst_tiles = static_cast<std::uint8_t*>(alloc_gpu(tile_bytes));
    const std::size_t row_wp_bytes = static_cast<std::size_t>(K / 2);
    const std::size_t row_meta_bytes = static_cast<std::size_t>(K / 256) * sizeof(__half);
    const int max_rows_wp = static_cast<int>(RepackStaging::kMaxPackedBytes / row_wp_bytes);
    const int max_rows_meta = static_cast<int>(RepackStaging::kMaxMetaBytes / row_meta_bytes);
    const int max_chunk_rows = std::max(16, std::min(max_rows_wp, max_rows_meta));

    int dst_row = 0;
    for (const auto& pt : parts) {
      for (int r0 = 0; r0 < pt.rows; r0 += max_chunk_rows) {
        const int cur = std::min(max_chunk_rows, pt.rows - r0);
        MASK_CUDA_CHECK(cudaMemcpyAsync(
            staging->d_wp, pt.wp + static_cast<std::size_t>(r0) * row_wp_bytes,
            static_cast<std::size_t>(cur) * row_wp_bytes, cudaMemcpyHostToDevice, staging->stream));
        MASK_CUDA_CHECK(cudaMemcpyAsync(
            staging->d_ws, pt.ws + static_cast<std::size_t>(r0) * (K / 256),
            static_cast<std::size_t>(cur) * row_meta_bytes, cudaMemcpyHostToDevice, staging->stream));
        MASK_CUDA_CHECK(cudaMemcpyAsync(
            staging->d_wo, pt.wo + static_cast<std::size_t>(r0) * (K / 256),
            static_cast<std::size_t>(cur) * row_meta_bytes, cudaMemcpyHostToDevice, staging->stream));
        kernels::repack_frac_q4_rows_to_mma_tiles(
            staging->d_wp, staging->d_ws, staging->d_wo, cur, K,
            dst_tiles, total_rows, dst_row + r0, staging->stream);
        MASK_CUDA_CHECK(cudaStreamSynchronize(staging->stream));
      }
      dst_row += pt.rows;
    }

    kernels::PackedQ4MmaMatrix m{};
    m.tiles = dst_tiles;
    m.rows = total_rows;
    m.cols = K;
    m.n_rt = total_rows / 16;
    m.n_groups = K / 256;
    m.split = std::clamp(split, 1, std::min(m.n_groups, kernels::kMaxSplitK));
    m.local_k_warps = local_k_warps;
    return m;
  };

  embed_tokens_ = load_quant_matrix(main_pool, "model.language_model.embed_tokens", embed_on_cpu_);
  embed_dev_mapped_ = false;
  embed_tokens_dev_ = embed_tokens_;
  if (embed_on_cpu_ && embed_tokens_.format == kernels::WeightFormat::FRAC_Q4_256 &&
      embed_tokens_.weight != nullptr && embed_tokens_.scale != nullptr &&
      embed_tokens_.offset != nullptr) {
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device_id_) == cudaSuccess &&
        can_map != 0) {
      void *dw = nullptr, *ds = nullptr, *dof = nullptr;
      if (cudaHostGetDevicePointer(&dw, const_cast<void*>(embed_tokens_.weight), 0) == cudaSuccess &&
          cudaHostGetDevicePointer(&ds, const_cast<void*>(embed_tokens_.scale), 0) == cudaSuccess &&
          cudaHostGetDevicePointer(&dof, const_cast<void*>(embed_tokens_.offset), 0) == cudaSuccess) {
        embed_tokens_dev_.weight = dw;
        embed_tokens_dev_.scale = ds;
        embed_tokens_dev_.offset = dof;
        embed_dev_mapped_ = true;
      }
    }
  }
  final_norm_ = load_bf16(main_pool, "model.language_model.norm.weight");

  if (pack_w4a8) {
    w4a8_packed_ = true;
    // CTA-local K-parallelism (split=1, local_k_warps=4..8) avoids 176 MB/round split-K partial traffic!
    const int sp_qkvg = env_split_or("MASK_SPLIT_QKVG", 1);
    const int sp_o = env_split_or("MASK_SPLIT_O", 1);
    const int sp_gu = env_split_or("MASK_SPLIT_GU", 1);
    const int sp_dn = env_split_or("MASK_SPLIT_DOWN", 1);
    const int sp_head = env_split_or("MASK_SPLIT_HEAD", 1);

    lm_head_mma_ = pack_stacked_mma(main_pool, {"lm_head"}, sp_head, 1);
    layers_.resize(tc.num_hidden_layers);
    for (int l = 0; l < tc.num_hidden_layers; ++l) {
      const std::string pfx = "model.language_model.layers." + std::to_string(l);
      auto& lw = layers_[l];
      lw.input_layernorm = load_bf16(main_pool, pfx + ".input_layernorm.weight");
      lw.post_attention_layernorm = load_bf16(main_pool, pfx + ".post_attention_layernorm.weight");
      lw.pre_feedforward_layernorm = load_bf16(main_pool, pfx + ".pre_feedforward_layernorm.weight");
      lw.post_feedforward_layernorm = load_bf16(main_pool, pfx + ".post_feedforward_layernorm.weight");

      lw.qkvg_mma = pack_stacked_mma(
          main_pool,
          {pfx + ".self_attn.q_proj", pfx + ".self_attn.k_proj",
           pfx + ".self_attn.v_proj", pfx + ".self_attn.gate_proj"},
          sp_qkvg, /*local_k_warps=*/(sp_qkvg >= 4 ? 2 : 4));
      lw.o_mma = pack_stacked_mma(
          main_pool, {pfx + ".self_attn.o_proj"}, sp_o, /*local_k_warps=*/(sp_o >= 4 ? 2 : 4));
      lw.gu_mma = pack_stacked_mma(
          main_pool, {pfx + ".mlp.gate_proj", pfx + ".mlp.up_proj"}, sp_gu, /*local_k_warps=*/1);
      lw.down_mma = pack_stacked_mma(
          main_pool, {pfx + ".mlp.down_proj"}, sp_dn, /*local_k_warps=*/(sp_dn >= 4 ? 2 : 8));
    }
  } else {
    w4a8_packed_ = false;
    lm_head_ = load_quant_matrix(main_pool, "lm_head", /*on_cpu=*/false);
    layers_.resize(tc.num_hidden_layers);
    for (int l = 0; l < tc.num_hidden_layers; ++l) {
      const std::string pfx = "model.language_model.layers." + std::to_string(l);
      auto& lw = layers_[l];
      lw.input_layernorm = load_bf16(main_pool, pfx + ".input_layernorm.weight");
      lw.post_attention_layernorm = load_bf16(main_pool, pfx + ".post_attention_layernorm.weight");
      lw.pre_feedforward_layernorm = load_bf16(main_pool, pfx + ".pre_feedforward_layernorm.weight");
      lw.post_feedforward_layernorm = load_bf16(main_pool, pfx + ".post_feedforward_layernorm.weight");

      lw.q_proj = load_quant_matrix(main_pool, pfx + ".self_attn.q_proj");
      lw.k_proj = load_quant_matrix(main_pool, pfx + ".self_attn.k_proj");
      lw.v_proj = load_quant_matrix(main_pool, pfx + ".self_attn.v_proj");
      lw.gate_proj = load_quant_matrix(main_pool, pfx + ".self_attn.gate_proj");
      lw.o_proj = load_quant_matrix(main_pool, pfx + ".self_attn.o_proj");

      lw.mlp_gate_proj = load_quant_matrix(main_pool, pfx + ".mlp.gate_proj");
      lw.mlp_up_proj = load_quant_matrix(main_pool, pfx + ".mlp.up_proj");
      lw.mlp_down_proj = load_quant_matrix(main_pool, pfx + ".mlp.down_proj");
    }
  }

  // Optional ViT-G/14 Vision Encoder
  if (load_vision && manifest.has_vision_weights && manifest.config.vision.enabled) {
    const auto& vc = manifest.config.vision;
    vision_.patch_embedding = load_quant_matrix(main_pool, "model.vision_tower.patch_embedder.patch_embedding");
    vision_.position_embedding_table =
        load_bf16(main_pool, "model.vision_tower.patch_embedder.position_embedding_table.weight");
    vision_.ln_pre_w = load_bf16(main_pool, "model.vision_tower.ln_pre.weight");
    vision_.ln_pre_b = load_bf16(main_pool, "model.vision_tower.ln_pre.bias");
    vision_.ln_post_w = load_bf16(main_pool, "model.vision_tower.ln_post.weight");
    vision_.ln_post_b = load_bf16(main_pool, "model.vision_tower.ln_post.bias");

    vision_.layers.resize(vc.num_hidden_layers);
    for (int l = 0; l < vc.num_hidden_layers; ++l) {
      const std::string pfx = "model.vision_tower.layers." + std::to_string(l);
      auto& vl = vision_.layers[l];
      vl.norm1_w = load_bf16(main_pool, pfx + ".norm1.weight");
      vl.norm1_b = load_bf16(main_pool, pfx + ".norm1.bias");
      vl.norm2_w = load_bf16(main_pool, pfx + ".norm2.weight");
      vl.norm2_b = load_bf16(main_pool, pfx + ".norm2.bias");
      vl.q_proj = load_quant_matrix(main_pool, pfx + ".attn.q_proj");
      vl.k_proj = load_quant_matrix(main_pool, pfx + ".attn.k_proj");
      vl.v_proj = load_quant_matrix(main_pool, pfx + ".attn.v_proj");
      vl.proj = load_quant_matrix(main_pool, pfx + ".attn.proj");
      vl.fc1 = load_quant_matrix(main_pool, pfx + ".mlp.fc1");
      vl.fc2 = load_quant_matrix(main_pool, pfx + ".mlp.fc2");
    }

    vision_.adapter_fc1 = load_quant_matrix(main_pool, "model.vision_adapter.fc1");
    vision_.adapter_fc2 = load_quant_matrix(main_pool, "model.vision_adapter.fc2");
    vision_.projection = load_quant_matrix(main_pool, "model.vision_projection");
    vision_.loaded = true;
  }

  // Optional DFlash2 Assistant Drafter
  if (load_assistant && manifest.has_assistant_weights && manifest.config.dflash2.present) {
    ShardPool asst_pool(manifest.assistant_shard_paths);
    const auto& dc = manifest.config.dflash2;
    const bool df_pack = pack_w4a8 && is_frac_q4(asst_pool, "fc") &&
                         is_frac_q4(asst_pool, "layers.0.self_attn.q_proj");

    dflash2_.hidden_norm = load_bf16(asst_pool, "hidden_norm.weight");
    dflash2_.final_norm = load_bf16(asst_pool, "norm.weight");
    dflash2_.selector_hidden_proj = load_quant_matrix(asst_pool, "candidate_selector.hidden_projection");
    dflash2_.pred_codebook = load_bf16(asst_pool, "candidate_selector.predecessor_codebook");
    dflash2_.succ_codebook = load_bf16(asst_pool, "candidate_selector.successor_codebook");

    dflash2_.layers.resize(dc.num_hidden_layers);
    if (df_pack) {
      dflash2_.w4a8_packed = true;
      dflash2_.fc_mma = pack_stacked_mma(asst_pool, {"fc"}, /*split=*/1, /*local_k_warps=*/8);

      for (int l = 0; l < dc.num_hidden_layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l);
        auto& dl = dflash2_.layers[l];
        dl.input_layernorm = load_bf16(asst_pool, pfx + ".input_layernorm.weight");
        dl.post_attention_layernorm = load_bf16(asst_pool, pfx + ".post_attention_layernorm.weight");
        dl.q_norm = load_bf16(asst_pool, pfx + ".self_attn.q_norm.weight");
        dl.k_norm = load_bf16(asst_pool, pfx + ".self_attn.k_norm.weight");

        dl.attn_conv_base = load_bf16(asst_pool, pfx + ".attention_conv.base_kernel");
        dl.attn_conv_proj = load_quant_matrix(asst_pool, pfx + ".attention_conv.kernel_projection");
        dl.mlp_conv_base = load_bf16(asst_pool, pfx + ".mlp_conv.base_kernel");
        dl.mlp_conv_proj = load_quant_matrix(asst_pool, pfx + ".mlp_conv.kernel_projection");

        // Separate q_mma + kv_mma eliminates the 34 MiB duplicate kv_all_mma AND enables
        // Strata's joint_kv (loading k_proj/v_proj ONCE for both context and noise rows!).
        dl.q_mma = pack_stacked_mma(asst_pool, {pfx + ".self_attn.q_proj"}, 1, /*local_k_warps=*/4);
        dl.kv_mma = pack_stacked_mma(
            asst_pool, {pfx + ".self_attn.k_proj", pfx + ".self_attn.v_proj"}, 1, /*local_k_warps=*/4);
        dl.o_mma = pack_stacked_mma(asst_pool, {pfx + ".self_attn.o_proj"}, 1, /*local_k_warps=*/4);
        dl.gu_mma = pack_stacked_mma(
            asst_pool, {pfx + ".mlp.gate_proj", pfx + ".mlp.up_proj"}, 1, /*local_k_warps=*/1);
        dl.down_mma = pack_stacked_mma(asst_pool, {pfx + ".mlp.down_proj"}, 1, /*local_k_warps=*/8);
      }
    } else {
      dflash2_.w4a8_packed = false;
      dflash2_.fc = load_quant_matrix(asst_pool, "fc");
      for (int l = 0; l < dc.num_hidden_layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l);
        auto& dl = dflash2_.layers[l];
        dl.input_layernorm = load_bf16(asst_pool, pfx + ".input_layernorm.weight");
        dl.post_attention_layernorm = load_bf16(asst_pool, pfx + ".post_attention_layernorm.weight");
        dl.q_norm = load_bf16(asst_pool, pfx + ".self_attn.q_norm.weight");
        dl.k_norm = load_bf16(asst_pool, pfx + ".self_attn.k_norm.weight");

        dl.attn_conv_base = load_bf16(asst_pool, pfx + ".attention_conv.base_kernel");
        dl.attn_conv_proj = load_quant_matrix(asst_pool, pfx + ".attention_conv.kernel_projection");
        dl.mlp_conv_base = load_bf16(asst_pool, pfx + ".mlp_conv.base_kernel");
        dl.mlp_conv_proj = load_quant_matrix(asst_pool, pfx + ".mlp_conv.kernel_projection");

        dl.q_proj = load_quant_matrix(asst_pool, pfx + ".self_attn.q_proj");
        dl.k_proj = load_quant_matrix(asst_pool, pfx + ".self_attn.k_proj");
        dl.v_proj = load_quant_matrix(asst_pool, pfx + ".self_attn.v_proj");
        dl.o_proj = load_quant_matrix(asst_pool, pfx + ".self_attn.o_proj");

        dl.mlp_gate_proj = load_quant_matrix(asst_pool, pfx + ".mlp.gate_proj");
        dl.mlp_up_proj = load_quant_matrix(asst_pool, pfx + ".mlp.up_proj");
        dl.mlp_down_proj = load_quant_matrix(asst_pool, pfx + ".mlp.down_proj");
      }
    }
    dflash2_.loaded = true;
  }
}

}  // namespace mask
