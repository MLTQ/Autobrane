#include "model/spine_weights.h"

#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "core/lechaton_cuda_check.h"
#include "core/lechaton_safetensors.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/trunk_gemm.h"

namespace lechaton {

namespace {

class ShardPool {
 public:
  explicit ShardPool(const CheckpointManifest& m) : manifest_(m) {
    shards_.resize(m.backing_files.size());
  }

  const SafetensorsFile& shard(std::uint16_t fid) {
    if (!shards_[fid]) {
      shards_[fid] = std::make_unique<SafetensorsFile>(manifest_.backing_files[fid], true);
    }
    return *shards_[fid];
  }

  bool has(const std::string& name) const {
    return manifest_.tensors.find(name) != manifest_.tensors.end();
  }

  const void* ptr(const std::string& name, SafetensorEntry* out_info = nullptr) {
    auto it = manifest_.tensors.find(name);
    if (it == manifest_.tensors.end()) {
      throw std::runtime_error("SpineWeights: missing tensor '" + name + "'");
    }
    const auto& sf = shard(it->second.file_id);
    if (out_info) *out_info = sf.info(name);
    return sf.data(name);
  }

 private:
  const CheckpointManifest& manifest_;
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
};

// Split a `[M, 2*H]` BF16 matrix on device into two contiguous `[M, H]` BF16 halves (W_e and W_h).
__global__ void split_bf16_cols_kernel(
    const __nv_bfloat16* __restrict__ full,
    __nv_bfloat16* __restrict__ left,
    __nv_bfloat16* __restrict__ right,
    int M, int H) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(H);
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<std::size_t>(H));
  const int c = static_cast<int>(idx - static_cast<std::size_t>(r) * static_cast<std::size_t>(H));
  const __nv_bfloat16* row = full + static_cast<std::size_t>(r) * static_cast<std::size_t>(2 * H);
  left[idx] = row[c];
  right[idx] = row[H + c];
}

}  // namespace

SpineWeights::~SpineWeights() { release(); }

void SpineWeights::release() {
  if (!gpu_allocs_.empty()) {
    cudaSetDevice(device_id_);
    for (void* p : gpu_allocs_) {
      if (p) cudaFree(p);
    }
    gpu_allocs_.clear();
  }
  if (host_embed_alloc_) {
    cudaFreeHost(host_embed_alloc_);
    host_embed_alloc_ = nullptr;
  }
  tok_embeddings_ = nullptr;
  wide_readout_logit_ = nullptr;
  final_norm_ = nullptr;
  lm_head_ = LinearWeight{};
  blocks_.clear();
  mtp_ = MtpWeights{};
  vram_bytes_ = 0;
  host_ram_bytes_ = 0;
  loaded_ = false;
}

void SpineWeights::load(const CheckpointManifest& manifest, const SpineLoadOptions& opts) {
  release();
  if (!manifest.weights_present_on_disk) {
    throw std::runtime_error(
        "SpineWeights::load: safetensors weight shards are not present in " + manifest.model_dir);
  }

  device_id_ = opts.device_id;
  embed_on_cpu_ = opts.embed_on_cpu;
  cfg_ = manifest.config;
  LECHATON_CUDA_CHECK(cudaSetDevice(device_id_));

  ShardPool pool(manifest);

  auto alloc_gpu = [&](std::size_t bytes) -> void* {
    void* p = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&p, bytes));
    gpu_allocs_.push_back(p);
    vram_bytes_ += bytes;
    return p;
  };

  auto upload_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
    SafetensorEntry info;
    const void* src = pool.ptr(name, &info);
    auto* dst = static_cast<__nv_bfloat16*>(alloc_gpu(info.nbytes));
    LECHATON_CUDA_CHECK(cudaMemcpy(dst, src, info.nbytes, cudaMemcpyHostToDevice));
    return dst;
  };

  auto upload_f32 = [&](const std::string& name) -> float* {
    SafetensorEntry info;
    const void* src = pool.ptr(name, &info);
    auto* dst = static_cast<float*>(alloc_gpu(info.nbytes));
    LECHATON_CUDA_CHECK(cudaMemcpy(dst, src, info.nbytes, cudaMemcpyHostToDevice));
    return dst;
  };

  // Scratch buffers for online BF16 -> S8_K / MXFP8 quantization on GPU
  void* tmp_bf16 = nullptr;
  std::size_t tmp_bf16_cap = 0;
  void* tmp_sc = nullptr;
  std::size_t tmp_sc_cap = 0;

  auto quantize_from_dev_bf16 = [&](const __nv_bfloat16* src_bf16, const float* sc_dev,
                                    int M, int K, bool want_s8k, bool want_fp8) -> LinearWeight {
    LinearWeight lw;
    lw.M = M;
    lw.K = K;
    if (want_s8k && (K % 128 == 0)) {
      lw.is_s8k = true;
      lw.i8 = static_cast<std::int8_t*>(
          alloc_gpu(static_cast<std::size_t>(M) * static_cast<std::size_t>(K)));
      lw.i8_scale = static_cast<float*>(
          alloc_gpu(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 64) * sizeof(float)));
      kernels::launch_quantize_bf16_to_s8k_1x64(src_bf16, lw.i8, lw.i8_scale, M, K, nullptr);
      LECHATON_CUDA_CHECK(cudaDeviceSynchronize());
    } else if (want_fp8 && (K % 32 == 0)) {
      lw.is_mxfp8 = true;
      lw.fp8 = static_cast<std::uint8_t*>(
          alloc_gpu(static_cast<std::size_t>(M) * static_cast<std::size_t>(K)));
      lw.scale = static_cast<std::uint8_t*>(
          alloc_gpu(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32)));
      kernels::launch_quantize_bf16_to_mxfp8_1x32(src_bf16, sc_dev, lw.fp8, lw.scale, M, K, nullptr);
      LECHATON_CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      const std::size_t bytes = static_cast<std::size_t>(M) * static_cast<std::size_t>(K) * sizeof(__nv_bfloat16);
      lw.bf16 = static_cast<__nv_bfloat16*>(alloc_gpu(bytes));
      LECHATON_CUDA_CHECK(cudaMemcpy(lw.bf16, src_bf16, bytes, cudaMemcpyDeviceToDevice));
    }
    return lw;
  };

  auto upload_linear = [&](const std::string& base_name, bool allow_quant,
                           bool force_quant = false) -> LinearWeight {
    SafetensorEntry winfo;
    const std::string wname = base_name + ".weight";
    const std::string sname = base_name + ".qscale_weight";
    const void* wsrc = pool.ptr(wname, &winfo);
    if (winfo.shape.size() != 2) {
      throw std::runtime_error("SpineWeights: expected 2D weight for " + wname);
    }
    const int M = static_cast<int>(winfo.shape[0]);
    const int K = static_cast<int>(winfo.shape[1]);

    const bool has_sc = pool.has(sname);
    const bool do_s8k =
        opts.spine_int8 && (K % 128 == 0) &&
        ((allow_quant && has_sc) || force_quant);
    const bool do_fp8 =
        !do_s8k && (K % 32 == 0) &&
        ((allow_quant && opts.spine_fp8 && has_sc) || force_quant);
    if (do_s8k || do_fp8) {
      if (winfo.nbytes > tmp_bf16_cap) {
        if (tmp_bf16) cudaFree(tmp_bf16);
        LECHATON_CUDA_CHECK(cudaMalloc(&tmp_bf16, winfo.nbytes));
        tmp_bf16_cap = winfo.nbytes;
      }
      LECHATON_CUDA_CHECK(cudaMemcpy(tmp_bf16, wsrc, winfo.nbytes, cudaMemcpyHostToDevice));

      const float* sc_dev = nullptr;
      if (do_fp8 && has_sc) {
        SafetensorEntry sinfo;
        const void* ssrc = pool.ptr(sname, &sinfo);
        if (sinfo.nbytes > tmp_sc_cap) {
          if (tmp_sc) cudaFree(tmp_sc);
          LECHATON_CUDA_CHECK(cudaMalloc(&tmp_sc, sinfo.nbytes));
          tmp_sc_cap = sinfo.nbytes;
        }
        LECHATON_CUDA_CHECK(cudaMemcpy(tmp_sc, ssrc, sinfo.nbytes, cudaMemcpyHostToDevice));
        sc_dev = static_cast<const float*>(tmp_sc);
      }
      return quantize_from_dev_bf16(
          static_cast<const __nv_bfloat16*>(tmp_bf16), sc_dev, M, K, do_s8k, do_fp8);
    }

    LinearWeight lw;
    lw.M = M;
    lw.K = K;
    lw.bf16 = static_cast<__nv_bfloat16*>(alloc_gpu(winfo.nbytes));
    LECHATON_CUDA_CHECK(cudaMemcpy(lw.bf16, wsrc, winfo.nbytes, cudaMemcpyHostToDevice));
    return lw;
  };

  // Fuse multiple row-stacked linear weights sharing the same input K into one contiguous GPU matrix!
  auto upload_stacked_linear = [&](const std::vector<std::string>& base_names, bool allow_quant,
                                   bool auto_quant_no_scale = false) -> LinearWeight {
    std::vector<SafetensorEntry> winfos(base_names.size());
    std::vector<const void*> wsrcs(base_names.size());
    int total_M = 0;
    int K = -1;
    std::size_t total_wbytes = 0;
    bool all_have_sc = true;
    for (std::size_t i = 0; i < base_names.size(); ++i) {
      wsrcs[i] = pool.ptr(base_names[i] + ".weight", &winfos[i]);
      if (winfos[i].shape.size() != 2) {
        throw std::runtime_error("SpineWeights: expected 2D weight for " + base_names[i]);
      }
      const int mi = static_cast<int>(winfos[i].shape[0]);
      const int ki = static_cast<int>(winfos[i].shape[1]);
      if (K < 0) K = ki;
      else if (K != ki) throw std::runtime_error("SpineWeights: K mismatch in stacked linear");
      total_M += mi;
      total_wbytes += winfos[i].nbytes;
      if (!pool.has(base_names[i] + ".qscale_weight")) all_have_sc = false;
    }

    const bool do_s8k =
        opts.spine_int8 && (K % 128 == 0) &&
        ((allow_quant && all_have_sc) || (auto_quant_no_scale && opts.gdp_fp8));
    const bool do_fp8 =
        !do_s8k && (K % 32 == 0) &&
        ((allow_quant && opts.spine_fp8 && all_have_sc) || (auto_quant_no_scale && opts.gdp_fp8));

    if (do_s8k || do_fp8) {
      if (total_wbytes > tmp_bf16_cap) {
        if (tmp_bf16) cudaFree(tmp_bf16);
        LECHATON_CUDA_CHECK(cudaMalloc(&tmp_bf16, total_wbytes));
        tmp_bf16_cap = total_wbytes;
      }
      std::size_t woff = 0;
      for (std::size_t i = 0; i < base_names.size(); ++i) {
        LECHATON_CUDA_CHECK(cudaMemcpy(
            static_cast<std::uint8_t*>(tmp_bf16) + woff, wsrcs[i], winfos[i].nbytes,
            cudaMemcpyHostToDevice));
        woff += winfos[i].nbytes;
      }

      const float* sc_dev = nullptr;
      if (do_fp8 && all_have_sc) {
        const std::size_t total_sc_bytes =
            static_cast<std::size_t>(total_M) * static_cast<std::size_t>(K / 32) * sizeof(float);
        if (total_sc_bytes > tmp_sc_cap) {
          if (tmp_sc) cudaFree(tmp_sc);
          LECHATON_CUDA_CHECK(cudaMalloc(&tmp_sc, total_sc_bytes));
          tmp_sc_cap = total_sc_bytes;
        }
        std::size_t soff = 0;
        for (std::size_t i = 0; i < base_names.size(); ++i) {
          SafetensorEntry sinfo;
          const void* ssrc = pool.ptr(base_names[i] + ".qscale_weight", &sinfo);
          LECHATON_CUDA_CHECK(cudaMemcpy(
              static_cast<std::uint8_t*>(tmp_sc) + soff, ssrc, sinfo.nbytes,
              cudaMemcpyHostToDevice));
          soff += sinfo.nbytes;
        }
        sc_dev = static_cast<const float*>(tmp_sc);
      }
      return quantize_from_dev_bf16(
          static_cast<const __nv_bfloat16*>(tmp_bf16), sc_dev, total_M, K, do_s8k, do_fp8);
    }

    LinearWeight lw;
    lw.M = total_M;
    lw.K = K;
    auto* dst = static_cast<std::uint8_t*>(alloc_gpu(total_wbytes));
    std::size_t woff = 0;
    for (std::size_t i = 0; i < base_names.size(); ++i) {
      LECHATON_CUDA_CHECK(cudaMemcpy(dst + woff, wsrcs[i], winfos[i].nbytes, cudaMemcpyHostToDevice));
      woff += winfos[i].nbytes;
    }
    lw.bf16 = reinterpret_cast<__nv_bfloat16*>(dst);
    return lw;
  };

  auto load_dsa = [&](const std::string& pfx, bool has_indexer, DsaLayerWeights& d) {
    d.wqkv = upload_stacked_linear(
        {pfx + ".attention.wq", pfx + ".attention.wk", pfx + ".attention.wv"}, true);
    d.wo = upload_linear(pfx + ".attention.wo", true);
    d.has_indexer = has_indexer;
    if (has_indexer) {
      d.indexer.q_input_norm_w = upload_bf16(pfx + ".attention.indexer.q_input_norm.weight");
      d.indexer.q_input_norm_b = upload_bf16(pfx + ".attention.indexer.q_input_norm.bias");
      d.indexer.wq_b = upload_linear(pfx + ".attention.indexer.wq_b", true);
      d.indexer.wk_weights = upload_stacked_linear(
          {pfx + ".attention.indexer.wk", pfx + ".attention.indexer.weights_proj"}, false);
      d.indexer.k_norm_w = upload_bf16(pfx + ".attention.indexer.k_norm.weight");
      d.indexer.k_norm_b = upload_bf16(pfx + ".attention.indexer.k_norm.bias");
    }
  };

  auto load_moe_spine = [&](const std::string& pfx, bool has_wide_shortcut, MoeSpineWeights& m) {
    if (has_wide_shortcut) {
      m.shortcut_read_logit = upload_bf16(pfx + ".shortcut_moe_reader.read_logit");
    }
    m.shortcut_pre_norm = upload_bf16(pfx + ".shortcut_moe_pre_norm.weight");
    m.gate = upload_linear(pfx + ".gate", false);  // Router always BF16 -> FP32
    if (pool.has(pfx + ".router_biases")) {
      m.router_biases = upload_f32(pfx + ".router_biases");
    }
    m.routed_down_proj = upload_linear(pfx + ".routed_expert_down_proj", false);
    m.routed_norm = upload_bf16(pfx + ".routed_expert_norm.weight");
    m.routed_up_proj = upload_linear(pfx + ".routed_expert_up_proj", false);
    m.shared_w1 = upload_linear(pfx + ".shared_experts.w1", true);
    m.shared_w2 = upload_linear(pfx + ".shared_experts.w2", true);
  };

  // 1. Token embeddings (host pinned RAM or GPU VRAM)
  {
    SafetensorEntry einfo;
    const void* esrc = pool.ptr("tok_embeddings.weight", &einfo);
    if (opts.embed_on_cpu) {
      LECHATON_CUDA_CHECK(cudaMallocHost(&host_embed_alloc_, einfo.nbytes));
      std::memcpy(host_embed_alloc_, esrc, einfo.nbytes);
      tok_embeddings_ = static_cast<__nv_bfloat16*>(host_embed_alloc_);
      host_ram_bytes_ += einfo.nbytes;
    } else {
      tok_embeddings_ = static_cast<__nv_bfloat16*>(alloc_gpu(einfo.nbytes));
      LECHATON_CUDA_CHECK(cudaMemcpy(tok_embeddings_, esrc, einfo.nbytes, cudaMemcpyHostToDevice));
    }
  }

  // 2. Top-level readout, final norm, and LM head
  wide_readout_logit_ = upload_bf16("wide_residual_readout.read_logit");
  final_norm_ = upload_bf16("norm.weight");
  if (cfg_.tied_embeddings && !opts.embed_on_cpu && !opts.lm_head_fp8) {
    lm_head_.M = cfg_.vocab_size;
    lm_head_.K = cfg_.dim;
    lm_head_.is_mxfp8 = false;
    lm_head_.is_s8k = false;
    lm_head_.bf16 = tok_embeddings_;
  } else {
    lm_head_ = upload_linear("output", /*allow_quant=*/false, /*force_quant=*/opts.lm_head_fp8);
  }

  // 3. All 40 fused decoder blocks
  blocks_.resize(cfg_.blocks.size());
  for (std::size_t b = 0; b < cfg_.blocks.size(); ++b) {
    auto& bw = blocks_[b];
    bw.spec = cfg_.blocks[b];
    const std::string mpfx = "layers." + std::to_string(bw.spec.mixer_sublayer);

    bw.attn_norm = upload_bf16(mpfx + ".attention_norm.weight");
    bw.attn_conn.read_logit = upload_bf16(mpfx + ".attention_connection.reader.read_logit");
    bw.attn_conn.write_logit = upload_bf16(mpfx + ".attention_connection.writer.write_logit");
    bw.attn_conn.retention_logit =
        upload_bf16(mpfx + ".attention_connection.writer.discount.retention_logit");

    if (bw.spec.mixer == MixerType::GDP) {
      bw.gdp.wqkv_gate = upload_stacked_linear(
          {mpfx + ".attention.wq", mpfx + ".attention.wk",
           mpfx + ".attention.wv", mpfx + ".attention.wo_gate"},
          false, /*auto_quant_no_scale=*/true);
      bw.gdp.wo = upload_linear(mpfx + ".attention.wo", false, /*force_quant=*/opts.gdp_fp8);
      bw.gdp.w_decay_beta = upload_stacked_linear(
          {mpfx + ".attention.w_decay", mpfx + ".attention.w_beta"}, false, false);
      bw.gdp.A_log = upload_bf16(mpfx + ".attention.decay.A_log");
      bw.gdp.dt_bias = upload_bf16(mpfx + ".attention.decay.dt_bias");
      bw.gdp.o_norm = upload_bf16(mpfx + ".attention.o_norm.weight");

      // Stack [q_conv1d | k_conv1d | v_conv1d] contiguously into one `[conv_dim, k]` tensor
      SafetensorEntry qc, kc, vc;
      const void* qptr = pool.ptr(mpfx + ".attention.q_conv1d.weight", &qc);
      const void* kptr = pool.ptr(mpfx + ".attention.k_conv1d.weight", &kc);
      const void* vptr = pool.ptr(mpfx + ".attention.v_conv1d.weight", &vc);
      const std::size_t cbytes = qc.nbytes + kc.nbytes + vc.nbytes;
      auto* dst = static_cast<std::uint8_t*>(alloc_gpu(cbytes));
      LECHATON_CUDA_CHECK(cudaMemcpy(dst, qptr, qc.nbytes, cudaMemcpyHostToDevice));
      LECHATON_CUDA_CHECK(cudaMemcpy(dst + qc.nbytes, kptr, kc.nbytes, cudaMemcpyHostToDevice));
      LECHATON_CUDA_CHECK(cudaMemcpy(dst + qc.nbytes + kc.nbytes, vptr, vc.nbytes, cudaMemcpyHostToDevice));
      bw.gdp.conv_w = reinterpret_cast<__nv_bfloat16*>(dst);
    } else {
      load_dsa(mpfx, bw.spec.has_indexer, bw.dsa);
    }

    if (bw.spec.ffn != FfnType::None) {
      const std::string fpfx = "layers." + std::to_string(bw.spec.ffn_sublayer);
      bw.ffn_norm = upload_bf16(fpfx + ".ffn_norm.weight");
      bw.ffn_conn.read_logit = upload_bf16(fpfx + ".ffn_connection.reader.read_logit");
      bw.ffn_conn.write_logit = upload_bf16(fpfx + ".ffn_connection.writer.write_logit");
      bw.ffn_conn.retention_logit =
          upload_bf16(fpfx + ".ffn_connection.writer.discount.retention_logit");

      if (bw.spec.ffn == FfnType::Dense) {
        bw.dense_ffn.w1 = upload_linear(fpfx + ".ffn.ffn.w1", true);
        bw.dense_ffn.w2 = upload_linear(fpfx + ".ffn.ffn.w2", true);
      } else {
        load_moe_spine(fpfx, /*has_wide_shortcut=*/true, bw.moe);
      }
    }
  }

  // 4. Optional MTP speculative drafter spine (split W_e/W_h + optional indexer-free Fast Partial-MTP!)
  if (opts.load_mtp && cfg_.mtp.enabled && pool.has("mtp_linear.weight")) {
    mtp_.loaded = true;
    mtp_.norm_e = upload_bf16("mtp_norm_e.weight");
    mtp_.norm_h = upload_bf16("mtp_norm_h.weight");

    // Split `mtp_linear [H, 2*H]` into W_e [H, H] + W_h [H, H] on load (zero extra steady VRAM!)
    {
      SafetensorEntry linfo;
      const void* lsrc = pool.ptr("mtp_linear.weight", &linfo);
      const int M = static_cast<int>(linfo.shape[0]);
      const int K2 = static_cast<int>(linfo.shape[1]);
      if (K2 == 2 * cfg_.dim) {
        const int H = cfg_.dim;
        if (linfo.nbytes > tmp_bf16_cap) {
          if (tmp_bf16) cudaFree(tmp_bf16);
          LECHATON_CUDA_CHECK(cudaMalloc(&tmp_bf16, linfo.nbytes));
          tmp_bf16_cap = linfo.nbytes;
        }
        LECHATON_CUDA_CHECK(cudaMemcpy(tmp_bf16, lsrc, linfo.nbytes, cudaMemcpyHostToDevice));
        __nv_bfloat16 *d_left = nullptr, *d_right = nullptr;
        const std::size_t half_bytes = static_cast<std::size_t>(M) * H * sizeof(__nv_bfloat16);
        LECHATON_CUDA_CHECK(cudaMalloc(&d_left, half_bytes));
        LECHATON_CUDA_CHECK(cudaMalloc(&d_right, half_bytes));
        const std::size_t total = static_cast<std::size_t>(M) * H;
        split_bf16_cols_kernel<<<static_cast<int>((total + 255) / 256), 256>>>(
            static_cast<const __nv_bfloat16*>(tmp_bf16), d_left, d_right, M, H);
        LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

        const bool want_s8k = opts.spine_int8 && (H % 128 == 0);
        const bool want_fp8 = !want_s8k && opts.spine_fp8 && (H % 32 == 0);
        mtp_.mtp_lin_e = quantize_from_dev_bf16(d_left, nullptr, M, H, want_s8k, want_fp8);
        mtp_.mtp_lin_h = quantize_from_dev_bf16(d_right, nullptr, M, H, want_s8k, want_fp8);
        mtp_.linear_split = true;
        cudaFree(d_left);
        cudaFree(d_right);
      } else {
        mtp_.mtp_linear = upload_linear("mtp_linear", true);
        mtp_.linear_split = false;
      }
    }

    mtp_.attn_norm = upload_bf16("mtp_layers.0.attention_norm.weight");
    load_dsa("mtp_layers.0", /*has_indexer=*/!opts.mtp_indexer_free, mtp_.dsa);
    mtp_.ffn_norm = upload_bf16("mtp_layers.0.ffn_norm.weight");
    load_moe_spine("mtp_layers.0", /*has_wide_shortcut=*/false, mtp_.moe);
    mtp_.final_norm = upload_bf16("mtp_norm.weight");
  }

  if (tmp_bf16) cudaFree(tmp_bf16);
  if (tmp_sc) cudaFree(tmp_sc);
  loaded_ = true;
}

void launch_linear_weight_f32(
    const LinearWeight& w, const float* x, float* y, int T, cudaStream_t stream,
    bool act_relu2, float clamp_scale) {
  if (w.is_s8k) {
    kernels::launch_s8k_linear_f32(w.i8, w.i8_scale, x, y, T, w.M, w.K, stream, act_relu2, clamp_scale);
  } else if (w.is_mxfp8) {
    kernels::launch_mxfp8_linear_fast_f32(w.fp8, w.scale, x, y, T, w.M, w.K, stream, act_relu2, clamp_scale);
  } else {
    kernels::launch_bf16_linear_fast_f32(w.bf16, x, y, T, w.M, w.K, stream, act_relu2, clamp_scale);
  }
}

}  // namespace lechaton
