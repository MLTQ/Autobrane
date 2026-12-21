// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "model/vision_encoder.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwunner::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

struct TensorPlan {
  std::string name;
  std::int64_t expected_elems = 0;
  std::size_t offset = 0;
  const __nv_bfloat16** dst_ptr = nullptr;
};

}  // namespace

std::unique_ptr<VisionEncoder> VisionEncoder::try_load(const SafetensorsModel& sf,
                                                       std::int32_t out_hidden,
                                                       cudaStream_t stream) {
  if (!sf.contains("model.visual.patch_embed.proj.weight")) {
    return nullptr;
  }
  const auto t0 = std::chrono::steady_clock::now();

  std::int32_t depth = 0;
  while (sf.contains("model.visual.blocks." + std::to_string(depth) + ".norm1.weight")) {
    ++depth;
  }
  if (depth <= 0) {
    throw std::runtime_error("vision: model.visual.patch_embed found but zero visual blocks present");
  }
  if (out_hidden <= 0) {
    const auto fc2_b = sf.at("model.visual.merger.linear_fc2.bias");
    out_hidden = static_cast<std::int32_t>(fc2_b->numel());
  }

  std::unique_ptr<VisionEncoder> enc(new VisionEncoder());
  enc->out_hidden_ = out_hidden;
  enc->blocks_.resize(static_cast<std::size_t>(depth));

  std::vector<TensorPlan> plan;
  plan.reserve(static_cast<std::size_t>(depth) * 12 + 12);
  std::size_t cur = 0;

  auto add = [&](std::string name, std::int64_t elems, const __nv_bfloat16** dst) {
    const std::size_t off = align_up(cur);
    cur = off + static_cast<std::size_t>(elems) * sizeof(__nv_bfloat16);
    plan.push_back(TensorPlan{std::move(name), elems, off, dst});
  };

  using namespace kernels;
  add("model.visual.patch_embed.proj.weight", std::int64_t(kVisionHidden) * kVisionPatchDim,
      &enc->patch_proj_w_);
  add("model.visual.patch_embed.proj.bias", kVisionHidden, &enc->patch_proj_b_);
  add("model.visual.pos_embed.weight", std::int64_t(kVisionPosEmbed) * kVisionHidden,
      &enc->pos_embed_w_);

  for (std::int32_t i = 0; i < depth; ++i) {
    const std::string pfx = "model.visual.blocks." + std::to_string(i) + ".";
    auto& b = enc->blocks_[static_cast<std::size_t>(i)];
    add(pfx + "norm1.weight", kVisionHidden, &b.norm1_w);
    add(pfx + "norm1.bias", kVisionHidden, &b.norm1_b);
    add(pfx + "attn.qkv.weight", std::int64_t(kVisionQkvRows) * kVisionHidden, &b.qkv_w);
    add(pfx + "attn.qkv.bias", kVisionQkvRows, &b.qkv_b);
    add(pfx + "attn.proj.weight", std::int64_t(kVisionHidden) * kVisionHidden, &b.proj_w);
    add(pfx + "attn.proj.bias", kVisionHidden, &b.proj_b);
    add(pfx + "norm2.weight", kVisionHidden, &b.norm2_w);
    add(pfx + "norm2.bias", kVisionHidden, &b.norm2_b);
    add(pfx + "mlp.linear_fc1.weight", std::int64_t(kVisionInter) * kVisionHidden, &b.fc1_w);
    add(pfx + "mlp.linear_fc1.bias", kVisionInter, &b.fc1_b);
    add(pfx + "mlp.linear_fc2.weight", std::int64_t(kVisionHidden) * kVisionInter, &b.fc2_w);
    add(pfx + "mlp.linear_fc2.bias", kVisionHidden, &b.fc2_b);
  }

  add("model.visual.merger.norm.weight", kVisionHidden, &enc->merger_norm_w_);
  add("model.visual.merger.norm.bias", kVisionHidden, &enc->merger_norm_b_);
  add("model.visual.merger.linear_fc1.weight", std::int64_t(kVisionMergerDim) * kVisionMergerDim,
      &enc->merger_fc1_w_);
  add("model.visual.merger.linear_fc1.bias", kVisionMergerDim, &enc->merger_fc1_b_);
  add("model.visual.merger.linear_fc2.weight", std::int64_t(out_hidden) * kVisionMergerDim,
      &enc->merger_fc2_w_);
  add("model.visual.merger.linear_fc2.bias", out_hidden, &enc->merger_fc2_b_);

  const std::size_t total_bytes = align_up(cur);
  enc->weights_buf_ = DeviceBuffer(total_bytes);
  auto* dev_base = static_cast<unsigned char*>(enc->weights_buf_.p);

  std::vector<unsigned char> host_stage(total_bytes, 0);
  for (const auto& item : plan) {
    const auto ref = sf.at(item.name);
    if (ref->dtype != "BF16") {
      throw std::runtime_error("vision: expected BF16 for " + item.name + ", got " + ref->dtype);
    }
    if (ref->numel() != item.expected_elems) {
      throw std::runtime_error("vision: shape mismatch for " + item.name + ": expected " +
                               std::to_string(item.expected_elems) + " elems, got " +
                               std::to_string(ref->numel()));
    }
    ref.file->read(*ref.tensor, host_stage.data() + item.offset);
    *item.dst_ptr = reinterpret_cast<const __nv_bfloat16*>(dev_base + item.offset);
  }

  CUDA_CHECK(cudaMemcpyAsync(dev_base, host_stage.data(), total_bytes, cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  enc->cublas_ws_ = DeviceBuffer(kernels::kVisionCublasWorkspaceBytes);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  spdlog::info("Vision encoder loaded ({} blocks, out_hidden={}, {} tensors, {:.1f} MiB BF16) in {:.2f} s",
               depth, out_hidden, plan.size(), static_cast<double>(total_bytes) / double(1 << 20),
               secs);
  return enc;
}

void VisionEncoder::ensure_scratch(std::int32_t max_patches) {
  if (max_patches <= scratch_cap_patches_) return;
  const std::int32_t cap = std::max<std::int32_t>(max_patches, 4096);
  const auto bytes_bf16 = [](std::int64_t elems) -> std::size_t {
    return align_up(static_cast<std::size_t>(elems) * sizeof(__nv_bfloat16));
  };

  using namespace kernels;
  const std::size_t sz_patches = bytes_bf16(std::int64_t(cap) * kVisionPatchDim);
  const std::size_t sz_x = bytes_bf16(std::int64_t(cap) * kVisionHidden);
  const std::size_t sz_norm = bytes_bf16(std::int64_t(cap) * kVisionHidden);
  const std::size_t sz_wide = bytes_bf16(std::int64_t(cap) * kVisionInter);
  const std::size_t sz_qkv_one = bytes_bf16(std::int64_t(cap) * kVisionHidden);
  const std::size_t sz_tmp = bytes_bf16(std::int64_t(cap) * kVisionHidden);

  std::size_t off = 0;
  const std::size_t off_patches = off; off += sz_patches;
  const std::size_t off_x = off;       off += sz_x;
  const std::size_t off_norm = off;    off += sz_norm;
  const std::size_t off_wide = off;    off += sz_wide;
  const std::size_t off_q = off;       off += sz_qkv_one;
  const std::size_t off_k = off;       off += sz_qkv_one;
  const std::size_t off_v = off;       off += sz_qkv_one;
  const std::size_t off_tmp = off;     off += sz_tmp;

  scratch_buf_ = DeviceBuffer(off);
  scratch_cap_patches_ = cap;
  auto* base = static_cast<unsigned char*>(scratch_buf_.p);
  ws_patches_ = reinterpret_cast<__nv_bfloat16*>(base + off_patches);
  ws_x_ = reinterpret_cast<__nv_bfloat16*>(base + off_x);
  ws_norm_ = reinterpret_cast<__nv_bfloat16*>(base + off_norm);
  ws_qkv_ = reinterpret_cast<__nv_bfloat16*>(base + off_wide);
  ws_q_ = reinterpret_cast<__nv_bfloat16*>(base + off_q);
  ws_k_ = reinterpret_cast<__nv_bfloat16*>(base + off_k);
  ws_v_ = reinterpret_cast<__nv_bfloat16*>(base + off_v);
  ws_tmp_ = reinterpret_cast<__nv_bfloat16*>(base + off_tmp);
}

void VisionEncoder::encode_image(const std::uint16_t* patches_bf16_host, std::int32_t grid_h,
                                 std::int32_t grid_w, __nv_bfloat16* out_dev, cudaStream_t stream,
                                 std::uint64_t content_hash) {
  using namespace kernels;
  if (grid_h <= 0 || grid_w <= 0 || (grid_h % kVisionSpatialMerge) != 0 ||
      (grid_w % kVisionSpatialMerge) != 0) {
    throw std::invalid_argument("vision: grid_h and grid_w must be positive multiples of 2");
  }
  const std::int32_t n = grid_h * grid_w;
  const std::int32_t n_tokens = n / kVisionMergeUnit;
  const std::size_t out_bytes =
      static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(out_hidden_) *
      sizeof(__nv_bfloat16);

  if (content_hash != 0) {
    const EmbedCacheKey key{content_hash, grid_h, grid_w};
    auto it = embed_index_.find(key);
    if (it != embed_index_.end()) {
      embed_lru_.splice(embed_lru_.begin(), embed_lru_, it->second);
      CUDA_CHECK(cudaMemcpyAsync(out_dev, it->second->buf.p, out_bytes, cudaMemcpyDeviceToDevice,
                                 stream));
      return;
    }
  }

  ensure_scratch(n);

  const std::size_t patch_bytes =
      static_cast<std::size_t>(n) * kVisionPatchDim * sizeof(__nv_bfloat16);
  CUDA_CHECK(
      cudaMemcpyAsync(ws_patches_, patches_bf16_host, patch_bytes, cudaMemcpyHostToDevice, stream));
  const bool patch_bias_fused =
      cublas_.gemm_bf16(ws_patches_, patch_proj_w_, ws_x_, n, kVisionHidden, kVisionPatchDim,
                        cublas_ws_.p, cublas_ws_.bytes, stream, patch_proj_b_,
                        VisionGemmEpilogue::Bias);
  vision_pos_embed_add(ws_x_, patch_bias_fused ? nullptr : patch_proj_b_, pos_embed_w_, grid_h,
                       grid_w, stream);
  vision_layernorm(ws_x_, blocks_[0].norm1_w, blocks_[0].norm1_b, ws_norm_, n, stream);

  const std::int32_t depth = static_cast<std::int32_t>(blocks_.size());
  for (std::int32_t l = 0; l < depth; ++l) {
    const auto& b = blocks_[static_cast<std::size_t>(l)];

    const bool qkv_bias_fused =
        cublas_.gemm_bf16(ws_norm_, b.qkv_w, ws_qkv_, n, kVisionQkvRows, kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream, b.qkv_b,
                          VisionGemmEpilogue::Bias);
    vision_qkv_rope_split(ws_qkv_, qkv_bias_fused ? nullptr : b.qkv_b, ws_q_, ws_k_, ws_v_, grid_h,
                          grid_w, stream);
    vision_flash_attention_bf16(ws_q_, ws_k_, ws_v_, ws_norm_, n, stream);
    const bool proj_bias_fused =
        cublas_.gemm_bf16(ws_norm_, b.proj_w, ws_tmp_, n, kVisionHidden, kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream, b.proj_b,
                          VisionGemmEpilogue::Bias);
    vision_residual_add_layernorm(ws_x_, ws_tmp_, proj_bias_fused ? nullptr : b.proj_b, b.norm2_w,
                                  b.norm2_b, ws_norm_, n, stream);

    const bool fc1_fused =
        cublas_.gemm_bf16(ws_norm_, b.fc1_w, ws_qkv_, n, kVisionInter, kVisionHidden, cublas_ws_.p,
                          cublas_ws_.bytes, stream, b.fc1_b, VisionGemmEpilogue::GeluTanhBias);
    if (!fc1_fused) {
      vision_bias_gelu(ws_qkv_, b.fc1_b, ws_qkv_, n, kVisionInter, /*tanh_approx=*/true, stream);
    }
    const bool fc2_bias_fused =
        cublas_.gemm_bf16(ws_qkv_, b.fc2_w, ws_tmp_, n, kVisionHidden, kVisionInter, cublas_ws_.p,
                          cublas_ws_.bytes, stream, b.fc2_b, VisionGemmEpilogue::Bias);
    const bool last_block = (l + 1 == depth);
    const __nv_bfloat16* next_nw =
        last_block ? merger_norm_w_ : blocks_[static_cast<std::size_t>(l + 1)].norm1_w;
    const __nv_bfloat16* next_nb =
        last_block ? merger_norm_b_ : blocks_[static_cast<std::size_t>(l + 1)].norm1_b;
    vision_residual_add_layernorm(ws_x_, ws_tmp_, fc2_bias_fused ? nullptr : b.fc2_b, next_nw,
                                  next_nb, ws_norm_, n, stream);
  }

  cublas_.gemm_bf16(ws_norm_, merger_fc1_w_, ws_qkv_, n_tokens, kVisionMergerDim, kVisionMergerDim,
                    cublas_ws_.p, cublas_ws_.bytes, stream);
  vision_bias_gelu(ws_qkv_, merger_fc1_b_, ws_qkv_, n_tokens, kVisionMergerDim,
                   /*tanh_approx=*/false, stream);
  const bool fc2_m_fused =
      cublas_.gemm_bf16(ws_qkv_, merger_fc2_w_, out_dev, n_tokens, out_hidden_, kVisionMergerDim,
                        cublas_ws_.p, cublas_ws_.bytes, stream, merger_fc2_b_,
                        VisionGemmEpilogue::Bias);
  if (!fc2_m_fused) {
    vision_bias_add(out_dev, merger_fc2_b_, out_dev, n_tokens, out_hidden_, stream);
  }

  if (content_hash != 0 && out_bytes <= kEmbedCacheMaxBytes) {
    while ((!embed_lru_.empty() && embed_cache_bytes_ + out_bytes > kEmbedCacheMaxBytes) ||
           embed_lru_.size() >= kEmbedCacheMaxEntries) {
      embed_cache_bytes_ -= embed_lru_.back().buf.bytes;
      embed_index_.erase(embed_lru_.back().key);
      embed_lru_.pop_back();
    }
    const EmbedCacheKey key{content_hash, grid_h, grid_w};
    DeviceBuffer cached(out_bytes);
    CUDA_CHECK(cudaMemcpyAsync(cached.p, out_dev, out_bytes, cudaMemcpyDeviceToDevice, stream));
    embed_cache_bytes_ += out_bytes;
    embed_lru_.push_front(EmbedCacheEntry{key, std::move(cached)});
    embed_index_[key] = embed_lru_.begin();
  }
}

}  // namespace qwunner::model
