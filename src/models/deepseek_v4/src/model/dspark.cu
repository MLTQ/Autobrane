#include "model/dspark.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "core/cuda_check.h"
#include "core/safetensors.h"
#include "kernels/attn/attn.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/paley_rht.cuh"
#include "kernels/common/rtr.cuh"
#include "kernels/hc/hc.h"

namespace whalord {

namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1) & ~(a - 1);
}

__global__ void expand_draft_streams_kernel(
    const float* __restrict__ tok_emb,
    const float* __restrict__ noise_emb,
    float* __restrict__ h_out,
    int B,
    int D) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || d >= D) return;
  const float v = (b == 0) ? tok_emb[d] : noise_emb[d];
  float* dst = h_out + static_cast<std::size_t>(b) * 4ULL * static_cast<std::size_t>(D);
  dst[0 * D + d] = v;
  dst[1 * D + d] = v;
  dst[2 * D + d] = v;
  dst[3 * D + d] = v;
}

__global__ void copy_bf16_row_ptr_to_f32_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int* __restrict__ row_idx_ptr,
    float* __restrict__ dst,
    int K) {
  const int row_idx = *row_idx_ptr;
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < K) {
    dst[i] = __bfloat162float(table[static_cast<std::size_t>(row_idx) * static_cast<std::size_t>(K) + i]);
  }
}

constexpr int kArgmaxBlocks = 64;

__global__ void add_and_argmax_stage1_f32_kernel(
    float* __restrict__ logits,
    const float* __restrict__ bias,
    int N,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx) {
  __shared__ float sm_val[256];
  __shared__ int sm_idx[256];
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;
  float best_v = -1e38f;
  int best_i = 0;
  for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < N; i += stride) {
    const float v = logits[i] + bias[i];
    logits[i] = v;
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  sm_val[tid] = best_v;
  sm_idx[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm_val[tid + s];
      const int oi = sm_idx[tid + s];
      if (ov > sm_val[tid] || (ov == sm_val[tid] && oi < sm_idx[tid])) {
        sm_val[tid] = ov;
        sm_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    blk_val[blockIdx.x] = sm_val[0];
    blk_idx[blockIdx.x] = sm_idx[0];
  }
}

__global__ void add_and_argmax_stage2_f32_kernel(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_idx,
    int n_blocks,
    int* __restrict__ out_argmax) {
  __shared__ float sm_val[64];
  __shared__ int sm_idx[64];
  const int tid = static_cast<int>(threadIdx.x);
  sm_val[tid] = (tid < n_blocks) ? blk_val[tid] : -1e38f;
  sm_idx[tid] = (tid < n_blocks) ? blk_idx[tid] : 0;
  __syncthreads();
  for (int s = 32; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm_val[tid + s];
      const int oi = sm_idx[tid + s];
      if (ov > sm_val[tid] || (ov == sm_val[tid] && oi < sm_idx[tid])) {
        sm_val[tid] = ov;
        sm_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_argmax = sm_idx[0];
}

__global__ void confidence_sigmoid_f32_kernel(
    const __nv_bfloat16* __restrict__ proj_w,  // [dim + rank]
    const float* __restrict__ x_hidden,        // [dim]
    const float* __restrict__ markov_emb,      // [rank]
    int dim,
    int rank,
    float* __restrict__ out_prob) {
  __shared__ float sm[256];
  const int tid = static_cast<int>(threadIdx.x);
  float acc = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    acc = fmaf(__bfloat162float(proj_w[i]), x_hidden[i], acc);
  }
  for (int i = tid; i < rank; i += 256) {
    acc = fmaf(__bfloat162float(proj_w[dim + i]), markov_emb[i], acc);
  }
  sm[tid] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    *out_prob = 1.0f / (1.0f + expf(-sm[0]));
  }
}

}  // namespace

DSparkDrafter::~DSparkDrafter() { release(); }

void DSparkDrafter::release() {
  if (gpu_slab_ || own_stream_ || d_own_head_codes_ || h_bounce_main_hidden_) {
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(device_id_);
    free_scratch();
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_own_inv_freq_window_);
    cf(d_own_head_codes_);
    cf(d_own_head_scales_);
    cf(d_own_cb_lm6_);
    cf(d_own_sign_5120_);
    cf(d_own_paley_5120_);
    cf(d_bounce_main_hidden_);
    if (h_bounce_main_hidden_) {
      cudaFreeHost(h_bounce_main_hidden_);
      h_bounce_main_hidden_ = nullptr;
    }
    if (own_stream_) {
      cudaStreamDestroy(own_stream_);
      own_stream_ = nullptr;
    }
    if (gpu_slab_) {
      cudaFree(gpu_slab_);
      gpu_slab_ = nullptr;
      gpu_slab_bytes_ = 0;
    }
    cudaSetDevice(prev_dev);
  }
}

void DSparkDrafter::load(
    const std::string& dspark_rtr2_path,
    const DeepSeekV41Config& cfg,
    int device_id,
    const double* h_inv_freq_window,
    std::size_t inv_freq_count) {
  release();
  cfg_ = cfg;
  device_id_ = device_id;
  int prev_dev = 0;
  WHALORD_CUDA_CHECK(cudaGetDevice(&prev_dev));
  WHALORD_CUDA_CHECK(cudaSetDevice(device_id_));
  WHALORD_CUDA_CHECK(cudaStreamCreateWithFlags(&own_stream_, cudaStreamNonBlocking));
  if (h_inv_freq_window && inv_freq_count > 0) {
    WHALORD_CUDA_CHECK(cudaMalloc(&d_own_inv_freq_window_, inv_freq_count * sizeof(double)));
    WHALORD_CUDA_CHECK(cudaMemcpy(
        d_own_inv_freq_window_, h_inv_freq_window, inv_freq_count * sizeof(double), cudaMemcpyHostToDevice));
  }
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_bounce_main_hidden_, 3ULL * cfg_.dim * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_bounce_main_hidden_, 3ULL * cfg_.dim * sizeof(float)));

  SafetensorsFile st(dspark_rtr2_path);

  struct Upload {
    std::string name;
    std::size_t nbytes = 0;
    std::size_t gpu_off = 0;
  };
  std::vector<Upload> uploads;
  std::unordered_map<std::string, std::size_t> idx_map;
  uploads.reserve(st.entries().size());
  std::size_t total = 0;
  for (const auto& [name, entry] : st.entries()) {
    idx_map[name] = uploads.size();
    uploads.push_back({name, entry.nbytes, total});
    total = align_up(total + entry.nbytes, 256);
  }

  WHALORD_CUDA_CHECK(cudaMalloc(&gpu_slab_, total));
  gpu_slab_bytes_ = total;
  for (const auto& u : uploads) {
    WHALORD_CUDA_CHECK(cudaMemcpy(
        static_cast<std::uint8_t*>(gpu_slab_) + u.gpu_off,
        st.data(u.name), u.nbytes, cudaMemcpyHostToDevice));
  }

  auto get_ptr = [&](const std::string& name) -> const void* {
    auto it = idx_map.find(name);
    if (it == idx_map.end()) throw std::runtime_error("DSparkDrafter: missing tensor " + name);
    return static_cast<const std::uint8_t*>(gpu_slab_) + uploads[it->second].gpu_off;
  };
  auto get_fp8 = [&](const std::string& prefix, int M, int K) -> Fp8MatrixRef {
    return {static_cast<const std::uint8_t*>(get_ptr(prefix + ".weight")),
            static_cast<const std::uint8_t*>(get_ptr(prefix + ".scale")), M, K};
  };
  auto get_rtr = [&](const std::string& prefix, int M, int K) -> RtrMatrixRef {
    return {static_cast<const std::uint32_t*>(get_ptr(prefix + ".codes")),
            static_cast<const __half*>(get_ptr(prefix + ".scales")), M, K};
  };

  cb_rtr2_ = static_cast<const float*>(get_ptr("codebooks.rtr2"));
  paley_5120_ = static_cast<const float*>(get_ptr("codebooks.paley.5120"));
  paley_2304_ = static_cast<const float*>(get_ptr("codebooks.paley.2304"));
  sign_5120_ = static_cast<const float*>(get_ptr("codebooks.sign_scale.5120.0"));
  sign_2304_ = static_cast<const float*>(get_ptr("codebooks.sign_scale.2304.0"));

  main_proj_ = get_fp8("mtp.0.main_proj", cfg_.dim, cfg_.dim * 3);
  main_norm_ = static_cast<const __nv_bfloat16*>(get_ptr("mtp.0.main_norm.weight"));
  final_norm_ = static_cast<const __nv_bfloat16*>(get_ptr("mtp.2.norm.weight"));
  markov_embed_ = static_cast<const __nv_bfloat16*>(get_ptr("mtp.2.markov_head.embed.weight"));
  markov_head_ = static_cast<const __nv_bfloat16*>(get_ptr("mtp.2.markov_head.head.weight"));
  if (idx_map.count("mtp.2.confidence_head.proj.weight")) {
    confidence_proj_ = static_cast<const __nv_bfloat16*>(get_ptr("mtp.2.confidence_head.proj.weight"));
  } else {
    confidence_proj_ = nullptr;
  }

  for (int s = 0; s < 3; ++s) {
    auto& lw = layers_[s];
    const std::string p = "mtp." + std::to_string(s) + ".";
    lw.attn_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn_norm.weight"));
    lw.ffn_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "ffn_norm.weight"));
    lw.q_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.q_norm.weight"));
    lw.kv_norm = static_cast<const __nv_bfloat16*>(get_ptr(p + "attn.kv_norm.weight"));
    lw.attn_sink = static_cast<const float*>(get_ptr(p + "attn.attn_sink"));

    lw.wq_a = get_fp8(p + "attn.wq_a", cfg_.q_lora_rank, cfg_.dim);
    lw.wq_b = get_fp8(p + "attn.wq_b", cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank);
    lw.wkv = get_fp8(p + "attn.wkv", cfg_.head_dim, cfg_.dim);
    lw.wo_a = get_fp8(p + "attn.wo_a", cfg_.o_groups * cfg_.o_lora_rank, (cfg_.n_heads * cfg_.head_dim) / cfg_.o_groups);
    lw.wo_b = get_fp8(p + "attn.wo_b", cfg_.dim, cfg_.o_groups * cfg_.o_lora_rank);

    lw.shared_w1 = get_fp8(p + "ffn.shared_experts.w1", cfg_.moe_inter_dim, cfg_.dim);
    lw.shared_w2 = get_fp8(p + "ffn.shared_experts.w2", cfg_.dim, cfg_.moe_inter_dim);
    lw.shared_w3 = get_fp8(p + "ffn.shared_experts.w3", cfg_.moe_inter_dim, cfg_.dim);
    lw.gate_weight = static_cast<const __nv_bfloat16*>(get_ptr(p + "ffn.gate.weight"));
    lw.gate_bias = static_cast<const float*>(get_ptr(p + "ffn.gate.bias"));
    lw.experts.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts));
    for (int e = 0; e < cfg_.dspark_n_routed_experts; ++e) {
      const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
      lw.experts[e].w1 = get_rtr(ep + "w1", cfg_.moe_inter_dim, cfg_.dim);
      lw.experts[e].w2 = get_rtr(ep + "w2", cfg_.dim, cfg_.moe_inter_dim);
      lw.experts[e].w3 = get_rtr(ep + "w3", cfg_.moe_inter_dim, cfg_.dim);
    }

    lw.hc_attn_fn = static_cast<const float*>(get_ptr(p + "hc_attn_fn"));
    lw.hc_attn_base = static_cast<const float*>(get_ptr(p + "hc_attn_base"));
    lw.hc_attn_scale = static_cast<const float*>(get_ptr(p + "hc_attn_scale"));
    lw.hc_ffn_fn = static_cast<const float*>(get_ptr(p + "hc_ffn_fn"));
    lw.hc_ffn_base = static_cast<const float*>(get_ptr(p + "hc_ffn_base"));
    lw.hc_ffn_scale = static_cast<const float*>(get_ptr(p + "hc_ffn_scale"));
  }

  allocate_scratch();
  WHALORD_CUDA_CHECK(cudaSetDevice(prev_dev));
}

void DSparkDrafter::bind_cross_gpu_head(
    const std::uint8_t* d_head_codes_main, std::size_t head_codes_bytes,
    const __half* d_head_scales_main, std::size_t head_scales_bytes,
    const float* d_cb_lm6_main, std::size_t cb_lm6_bytes,
    const float* d_sign_5120_main,
    const float* d_paley_5120_main,
    int main_device_id) {
  if (!loaded() || device_id_ == main_device_id) return;
  int prev_dev = 0;
  WHALORD_CUDA_CHECK(cudaGetDevice(&prev_dev));

  auto copy_cross = [&](const void* src_main, void** dst_own, std::size_t nbytes) {
    std::vector<std::uint8_t> tmp(nbytes);
    WHALORD_CUDA_CHECK(cudaSetDevice(main_device_id));
    WHALORD_CUDA_CHECK(cudaMemcpy(tmp.data(), src_main, nbytes, cudaMemcpyDeviceToHost));
    WHALORD_CUDA_CHECK(cudaSetDevice(device_id_));
    WHALORD_CUDA_CHECK(cudaMalloc(dst_own, nbytes));
    WHALORD_CUDA_CHECK(cudaMemcpy(*dst_own, tmp.data(), nbytes, cudaMemcpyHostToDevice));
  };

  copy_cross(d_head_codes_main, reinterpret_cast<void**>(&d_own_head_codes_), head_codes_bytes);
  copy_cross(d_head_scales_main, reinterpret_cast<void**>(&d_own_head_scales_), head_scales_bytes);
  copy_cross(d_cb_lm6_main, reinterpret_cast<void**>(&d_own_cb_lm6_), cb_lm6_bytes);
  copy_cross(d_sign_5120_main, reinterpret_cast<void**>(&d_own_sign_5120_), static_cast<std::size_t>(cfg_.dim) * sizeof(float));
  copy_cross(d_paley_5120_main, reinterpret_cast<void**>(&d_own_paley_5120_), 20ULL * 20ULL * sizeof(float));
  WHALORD_CUDA_CHECK(cudaSetDevice(prev_dev));
}

void DSparkDrafter::allocate_scratch() {
  const std::size_t B = static_cast<std::size_t>(cfg_.dspark_block_size);  // 5
  const std::size_t D = static_cast<std::size_t>(cfg_.dim);
  const std::size_t I = static_cast<std::size_t>(cfg_.moe_inter_dim);
  const std::size_t W = static_cast<std::size_t>(cfg_.window_size);
  const std::size_t HD = static_cast<std::size_t>(cfg_.head_dim);

  WHALORD_CUDA_CHECK(cudaMalloc(&d_window_kv_, 3 * W * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_kv_concat_, (W + B) * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_main_x_, D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_main_kv_, HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_h_, B * 4 * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_h_res_, B * 4 * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_pre_mix_, B * 4 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_next_pre_, B * 4 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_post_mix_, B * 4 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_comb_mix_, B * 16 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_, B * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_norm_, B * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_rot_5120_, B * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_qr_, B * static_cast<std::size_t>(cfg_.q_lora_rank) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_q_, B * static_cast<std::size_t>(cfg_.n_heads) * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_attn_o_, B * static_cast<std::size_t>(cfg_.n_heads) * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_wo_a_out_, B * static_cast<std::size_t>(cfg_.o_groups * cfg_.o_lora_rank) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_sub_out_, B * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_act_buf_, I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_act_rot_, I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_logits_, B * static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_markov_emb_, static_cast<std::size_t>(cfg_.dspark_markov_rank) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_markov_bias_, static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_topk_idx_, B * static_cast<std::size_t>(cfg_.dspark_n_activated_experts) * sizeof(int)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_topk_w_, B * static_cast<std::size_t>(cfg_.dspark_n_activated_experts) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_topk_idx_, B * static_cast<std::size_t>(cfg_.dspark_n_activated_experts) * sizeof(int), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_topk_w_, B * static_cast<std::size_t>(cfg_.dspark_n_activated_experts) * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_embed_tok_, D * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_embed_noise_, D * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_argmax_out_, sizeof(int)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_conf_out_, sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_id_pre_, B * 4 * sizeof(float)));
  std::vector<float> id_pre_init(B * 4, 0.0f);
  for (std::size_t b = 0; b < B; ++b) id_pre_init[b * 4] = 1.0f;
  WHALORD_CUDA_CHECK(cudaMemcpy(d_id_pre_, id_pre_init.data(), B * 4 * sizeof(float), cudaMemcpyHostToDevice));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_draft_toks_, (B + 1) * sizeof(int)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_draft_confs_, B * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_argmax_blk_v_, kArgmaxBlocks * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_argmax_blk_i_, kArgmaxBlocks * sizeof(int)));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_draft_toks_, (B + 1) * sizeof(int), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_draft_confs_, B * sizeof(float), cudaHostAllocDefault));
}

void DSparkDrafter::free_scratch() {
  auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
  cf(d_window_kv_); cf(d_kv_concat_); cf(d_main_x_); cf(d_main_kv_);
  cf(d_h_); cf(d_h_res_); cf(d_pre_mix_); cf(d_next_pre_); cf(d_post_mix_); cf(d_comb_mix_);
  cf(d_x_); cf(d_x_norm_); cf(d_x_rot_5120_); cf(d_qr_); cf(d_q_); cf(d_attn_o_);
  cf(d_wo_a_out_); cf(d_sub_out_); cf(d_act_buf_); cf(d_act_rot_);
  cf(d_logits_); cf(d_markov_emb_); cf(d_markov_bias_);
  cf(d_topk_idx_); cf(d_topk_w_); ch(h_topk_idx_); ch(h_topk_w_);
  ch(h_embed_tok_); ch(h_embed_noise_); cf(d_argmax_out_); cf(d_conf_out_);
  cf(d_id_pre_); cf(d_draft_toks_); cf(d_draft_confs_);
  cf(d_argmax_blk_v_); cf(d_argmax_blk_i_);
  ch(h_draft_toks_); ch(h_draft_confs_);
}

void DSparkDrafter::reset_sequence(cudaStream_t stream) {
  if (!d_window_kv_) return;
  int prev_dev = 0;
  WHALORD_CUDA_CHECK(cudaGetDevice(&prev_dev));
  if (prev_dev != device_id_) {
    WHALORD_CUDA_CHECK(cudaSetDevice(device_id_));
    WHALORD_CUDA_CHECK(cudaMemsetAsync(
        d_window_kv_, 0, 3ULL * cfg_.window_size * cfg_.head_dim * sizeof(float), own_stream_));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(own_stream_));
    WHALORD_CUDA_CHECK(cudaSetDevice(prev_dev));
  } else {
    WHALORD_CUDA_CHECK(cudaMemsetAsync(
        d_window_kv_, 0, 3ULL * cfg_.window_size * cfg_.head_dim * sizeof(float), stream));
  }
}

void DSparkDrafter::seed_main_kv(
    const float* main_hidden_on_main_gpu,
    const double* d_inv_freq_window_main,
    int pos,
    int main_device_id,
    cudaStream_t main_stream) {
  if (!loaded()) return;
  const bool cross = (device_id_ != main_device_id);
  const float* src_hidden = main_hidden_on_main_gpu;
  const double* inv_freq_ptr = d_inv_freq_window_main;
  cudaStream_t stream = main_stream;
  if (cross) {
    const std::size_t nbytes = 3ULL * cfg_.dim * sizeof(float);
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_bounce_main_hidden_, main_hidden_on_main_gpu, nbytes, cudaMemcpyDeviceToHost, main_stream));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(main_stream));
    WHALORD_CUDA_CHECK(cudaSetDevice(device_id_));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_bounce_main_hidden_, h_bounce_main_hidden_, nbytes, cudaMemcpyHostToDevice, own_stream_));
    src_hidden = d_bounce_main_hidden_;
    inv_freq_ptr = d_own_inv_freq_window_;
    stream = own_stream_;
  }

  kernels::launch_fp8_block32_gemv_f32(
      main_proj_.weight, main_proj_.scale, src_hidden, d_main_x_, main_proj_.M, main_proj_.K, stream);
  kernels::launch_rmsnorm_bf16w_f32(d_main_x_, main_norm_, d_main_x_, 1, cfg_.dim, static_cast<float>(cfg_.norm_eps), stream);

  const int slot = pos % cfg_.window_size;
  for (int s = 0; s < 3; ++s) {
    const auto& lw = layers_[s];
    kernels::launch_fp8_block32_gemv_f32(lw.wkv.weight, lw.wkv.scale, d_main_x_, d_main_kv_, lw.wkv.M, lw.wkv.K, stream);
    kernels::launch_rmsnorm_bf16w_f32(d_main_kv_, lw.kv_norm, d_main_kv_, 1, cfg_.head_dim, static_cast<float>(cfg_.norm_eps), stream);
    kernels::launch_apply_rope_tail_yarn_pos_f32(d_main_kv_, inv_freq_ptr, pos, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream);
    float* dst = d_window_kv_ + (static_cast<std::size_t>(s) * cfg_.window_size + slot) * cfg_.head_dim;
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        dst, d_main_kv_, static_cast<std::size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  if (cross) {
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(own_stream_));
    WHALORD_CUDA_CHECK(cudaSetDevice(main_device_id));
  }
}

DSparkDraftResult DSparkDrafter::draft_block(
    int input_token,
    const float* main_hidden_on_main_gpu,
    const double* d_inv_freq_window_main,
    const SpineWeights& spine,
    int pos,
    int main_device_id,
    cudaStream_t main_stream) {
  const bool cross = (device_id_ != main_device_id);
  const float* src_hidden = main_hidden_on_main_gpu;
  const double* inv_freq_ptr = d_inv_freq_window_main;
  cudaStream_t stream = main_stream;
  if (cross) {
    const std::size_t nbytes = 3ULL * cfg_.dim * sizeof(float);
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_bounce_main_hidden_, main_hidden_on_main_gpu, nbytes, cudaMemcpyDeviceToHost, main_stream));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(main_stream));
    WHALORD_CUDA_CHECK(cudaSetDevice(device_id_));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_bounce_main_hidden_, h_bounce_main_hidden_, nbytes, cudaMemcpyHostToDevice, own_stream_));
    src_hidden = d_bounce_main_hidden_;
    inv_freq_ptr = d_own_inv_freq_window_;
    stream = own_stream_;
  }
  const int B = cfg_.dspark_block_size;  // 5
  const int D = cfg_.dim;
  const int HD = cfg_.head_dim;
  const int K_ACT = cfg_.dspark_n_activated_experts;  // 3
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  // 1. Project main_hidden [15360] -> main_x [5120] and build draft embeddings [tok, noise, noise, noise, noise].
  kernels::launch_fp8_block32_gemv_f32(
      main_proj_.weight, main_proj_.scale, src_hidden, d_main_x_, main_proj_.M, main_proj_.K, stream);
  kernels::launch_rmsnorm_bf16w_f32(d_main_x_, main_norm_, d_main_x_, 1, D, static_cast<float>(cfg_.norm_eps), stream);

  spine.lookup_embed_f32(input_token, h_embed_tok_);
  spine.lookup_embed_f32(cfg_.dspark_noise_token_id, h_embed_noise_);
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_x_, h_embed_tok_, static_cast<std::size_t>(D) * sizeof(float), cudaMemcpyHostToDevice, stream));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_x_ + D, h_embed_noise_, static_cast<std::size_t>(D) * sizeof(float), cudaMemcpyHostToDevice, stream));
  expand_draft_streams_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(d_x_, d_x_ + D, d_h_, B, D);

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_pre_mix_, d_id_pre_, static_cast<std::size_t>(B) * 4 * sizeof(float), cudaMemcpyDeviceToDevice, stream));

  const int win_slot = pos % cfg_.window_size;
  const int win_len = std::min(pos + 1, cfg_.window_size);
  const int group_in = (cfg_.n_heads * HD) / cfg_.o_groups;  // 4096
  const int group_out = cfg_.o_lora_rank;                    // 1024

  // 2. Run 3 DSpark layers across all B=5 draft tokens.
  for (int s = 0; s < 3; ++s) {
    const auto& lw = layers_[s];

    // --- Attention sub-block ---
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_h_res_, d_h_, static_cast<std::size_t>(B) * 4 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    kernels::launch_hc_mixes_and_sinkhorn_f32(
        d_h_, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
        d_next_pre_, d_post_mix_, d_comb_mix_, B, D, cfg_.hc_sinkhorn_iters, cfg_.hc_eps,
        static_cast<float>(cfg_.norm_eps), stream);
    kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, B, D, stream);
    kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.attn_norm, d_x_norm_, B, D, static_cast<float>(cfg_.norm_eps), stream);

    // Update this layer's window KV ring with main_x at `pos`.
    kernels::launch_fp8_block32_gemv_f32(lw.wkv.weight, lw.wkv.scale, d_main_x_, d_main_kv_, lw.wkv.M, lw.wkv.K, stream);
    kernels::launch_rmsnorm_bf16w_f32(d_main_kv_, lw.kv_norm, d_main_kv_, 1, HD, static_cast<float>(cfg_.norm_eps), stream);
    kernels::launch_apply_rope_tail_yarn_pos_f32(d_main_kv_, inv_freq_ptr, pos, 1, HD, cfg_.qk_rope_head_dim, false, stream);
    float* win_cache = d_window_kv_ + static_cast<std::size_t>(s) * cfg_.window_size * HD;
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        win_cache + static_cast<std::size_t>(win_slot) * HD, d_main_kv_,
        static_cast<std::size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    // Concatenate [win_cache[0..win_len-1], draft_kv[0..B-1]] into d_kv_concat_[0..win_len+B-1]
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_kv_concat_, win_cache, static_cast<std::size_t>(win_len) * HD * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    for (int b = 0; b < B; ++b) {
      const int dpos = pos + 1 + b;
      const float* xb = d_x_norm_ + static_cast<std::size_t>(b) * D;
      float* qrb = d_qr_ + static_cast<std::size_t>(b) * cfg_.q_lora_rank;
      float* qb = d_q_ + static_cast<std::size_t>(b) * cfg_.n_heads * HD;
      float* kvb = d_kv_concat_ + static_cast<std::size_t>(win_len + b) * HD;

      kernels::launch_fp8_block32_gemv_f32(lw.wq_a.weight, lw.wq_a.scale, xb, qrb, lw.wq_a.M, lw.wq_a.K, stream);
      kernels::launch_rmsnorm_bf16w_f32(qrb, lw.q_norm, qrb, 1, cfg_.q_lora_rank, static_cast<float>(cfg_.norm_eps), stream);
      kernels::launch_fp8_block32_gemv_f32(lw.wq_b.weight, lw.wq_b.scale, qrb, qb, lw.wq_b.M, lw.wq_b.K, stream);
      kernels::launch_apply_rope_tail_yarn_pos_f32(qb, inv_freq_ptr, dpos, cfg_.n_heads, HD, cfg_.qk_rope_head_dim, false, stream);

      kernels::launch_fp8_block32_gemv_f32(lw.wkv.weight, lw.wkv.scale, xb, kvb, lw.wkv.M, lw.wkv.K, stream);
      kernels::launch_rmsnorm_bf16w_f32(kvb, lw.kv_norm, kvb, 1, HD, static_cast<float>(cfg_.norm_eps), stream);
      kernels::launch_apply_rope_tail_yarn_pos_f32(kvb, inv_freq_ptr, dpos, 1, HD, cfg_.qk_rope_head_dim, false, stream);
    }

    // Bidirectional sparse attention over [win_len + B] KV slots -> inverse RoPE -> grouped FP8 wo_a -> wo_b
    for (int b = 0; b < B; ++b) {
      const int dpos = pos + 1 + b;
      const float* qb = d_q_ + static_cast<std::size_t>(b) * cfg_.n_heads * HD;
      float* ob = d_attn_o_ + static_cast<std::size_t>(b) * cfg_.n_heads * HD;
      float* woa_b = d_wo_a_out_ + static_cast<std::size_t>(b) * cfg_.o_groups * group_out;
      float* sub_b = d_sub_out_ + static_cast<std::size_t>(b) * D;

      kernels::launch_sparse_attn_decode_f32(
          qb, d_kv_concat_, win_len + B, nullptr, nullptr, 0,
          lw.attn_sink, ob, cfg_.n_heads, HD, softmax_scale, stream);
      kernels::launch_apply_rope_tail_yarn_pos_f32(ob, inv_freq_ptr, dpos, cfg_.n_heads, HD, cfg_.qk_rope_head_dim, true, stream);

      for (int g = 0; g < cfg_.o_groups; ++g) {
        const std::size_t w_off = static_cast<std::size_t>(g) * group_out * group_in;
        const std::size_t s_off = static_cast<std::size_t>(g) * (group_out / 32) * (group_in / 32);
        kernels::launch_fp8_block32_gemv_f32(
            lw.wo_a.weight + w_off, lw.wo_a.scale + s_off,
            ob + static_cast<std::size_t>(g) * group_in,
            woa_b + static_cast<std::size_t>(g) * group_out,
            group_out, group_in, stream);
      }
      kernels::launch_fp8_block32_gemv_f32(lw.wo_b.weight, lw.wo_b.scale, woa_b, sub_b, lw.wo_b.M, lw.wo_b.K, stream);
    }

    kernels::launch_hc_post_f32(d_sub_out_, d_h_res_, d_post_mix_, d_comb_mix_, d_h_, B, D, stream);
    std::swap(d_pre_mix_, d_next_pre_);

    // --- MoE FFN sub-block (128 rtr2 experts, top-3, resident in VRAM!) ---
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_h_res_, d_h_, static_cast<std::size_t>(B) * 4 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    kernels::launch_hc_mixes_and_sinkhorn_f32(
        d_h_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
        d_next_pre_, d_post_mix_, d_comb_mix_, B, D, cfg_.hc_sinkhorn_iters, cfg_.hc_eps,
        static_cast<float>(cfg_.norm_eps), stream);
    kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, B, D, stream);
    kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.ffn_norm, d_x_norm_, B, D, static_cast<float>(cfg_.norm_eps), stream);

    kernels::launch_deepseek_router_bf16w_f32(
        d_x_norm_, lw.gate_weight, lw.gate_bias, nullptr,
        d_topk_idx_, d_topk_w_, B, D, cfg_.dspark_n_routed_experts, K_ACT,
        cfg_.gate_temp, cfg_.route_scale, cfg_.norm_topk_prob, 0.0f, stream);
    kernels::launch_paley_rht_in(d_x_norm_, sign_5120_, paley_5120_, d_x_rot_5120_, B, D, 1.0f, stream);
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_topk_idx_, d_topk_idx_, static_cast<std::size_t>(B * K_ACT) * sizeof(int), cudaMemcpyDeviceToHost, stream));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_topk_w_, d_topk_w_, static_cast<std::size_t>(B * K_ACT) * sizeof(float), cudaMemcpyDeviceToHost, stream));

    // Resident FP8 block-32 shared expert initializes d_sub_out_ for all B=5 draft tokens!
    for (int b = 0; b < B; ++b) {
      kernels::launch_fp8_block32_gate_up_swiglu_f32(
          lw.shared_w1.weight, lw.shared_w1.scale, lw.shared_w3.weight, lw.shared_w3.scale,
          d_x_norm_ + static_cast<std::size_t>(b) * D, d_act_buf_,
          cfg_.moe_inter_dim, D, cfg_.swiglu_limit, stream);
      kernels::launch_fp8_block32_gemv_f32(
          lw.shared_w2.weight, lw.shared_w2.scale, d_act_buf_,
          d_sub_out_ + static_cast<std::size_t>(b) * D, D, cfg_.moe_inter_dim, stream);
    }
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int b = 0; b < B; ++b) {
      const float* xrot_b = d_x_rot_5120_ + static_cast<std::size_t>(b) * D;
      float* sub_b = d_sub_out_ + static_cast<std::size_t>(b) * D;
      for (int k = 0; k < K_ACT; ++k) {
        const int eid = h_topk_idx_[b * K_ACT + k];
        const float rw = h_topk_w_[b * K_ACT + k];
        const auto& exp = lw.experts[eid];
        kernels::launch_rtr_gate_up_swiglu_f32(
            WeightRate::RTR2, exp.w1.codes, exp.w1.scales, exp.w3.codes, exp.w3.scales,
            cb_rtr2_, xrot_b, d_act_buf_, cfg_.moe_inter_dim, D, cfg_.swiglu_limit, rw, stream);
        kernels::launch_paley_rht_in(d_act_buf_, sign_2304_, paley_2304_, d_act_rot_, 1, cfg_.moe_inter_dim, 1.0f, stream);
        kernels::launch_rtr_gemv_add_f32(
            WeightRate::RTR2, exp.w2.codes, exp.w2.scales, cb_rtr2_, d_act_rot_, sub_b, D, cfg_.moe_inter_dim, stream);
      }
    }

    kernels::launch_hc_post_f32(d_sub_out_, d_h_res_, d_post_mix_, d_comb_mix_, d_h_, B, D, stream);
    std::swap(d_pre_mix_, d_next_pre_);
  }

  // 3. Stage-2 head + Sequential Markov refinement + Confidence head for all 5 draft tokens!
  const float* s5120 = cross ? d_own_sign_5120_ : spine.sign_5120;
  const float* p5120 = cross ? d_own_paley_5120_ : spine.paley_5120;
  const std::uint8_t* hcodes = cross ? d_own_head_codes_ : spine.head_codes;
  const __half* hscales = cross ? d_own_head_scales_ : spine.head_scales;
  const float* hcb = cross ? d_own_cb_lm6_ : spine.cb_lm6;

  kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, B, D, stream);
  kernels::launch_rmsnorm_bf16w_f32(d_x_, final_norm_, d_x_norm_, B, D, static_cast<float>(cfg_.norm_eps), stream);
  kernels::launch_paley_rht_in(d_x_norm_, s5120, p5120, d_x_rot_5120_, B, D, 1.0f, stream);

  // Single batched LM6 GEMM reads the 500 MB head weights ONCE across all B=5 draft tokens (5x faster!).
  kernels::launch_lm6_gemm_batch_f32(
      hcodes, hscales, hcb, d_x_rot_5120_, d_logits_, B, cfg_.vocab_size, D, stream);

  // Run all B=5 sequential Markov + 64-SM argmax + confidence steps 100% asynchronously on GPU
  // (ZERO mid-loop CPU-GPU syncs; 1 pinned 40-byte D2H sync at the end!).
  h_draft_toks_[0] = input_token;
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_draft_toks_, h_draft_toks_, sizeof(int), cudaMemcpyHostToDevice, stream));
  for (int i = 0; i < B; ++i) {
    copy_bf16_row_ptr_to_f32_kernel<<<1, 256, 0, stream>>>(
        markov_embed_, d_draft_toks_ + i, d_markov_emb_, cfg_.dspark_markov_rank);
    kernels::launch_bf16_gemv_f32(
        markov_head_, d_markov_emb_, d_markov_bias_, cfg_.vocab_size, cfg_.dspark_markov_rank, stream);
    add_and_argmax_stage1_f32_kernel<<<kArgmaxBlocks, 256, 0, stream>>>(
        d_logits_ + static_cast<std::size_t>(i) * cfg_.vocab_size, d_markov_bias_, cfg_.vocab_size,
        d_argmax_blk_v_, d_argmax_blk_i_);
    add_and_argmax_stage2_f32_kernel<<<1, kArgmaxBlocks, 0, stream>>>(
        d_argmax_blk_v_, d_argmax_blk_i_, kArgmaxBlocks, d_draft_toks_ + i + 1);
    if (confidence_proj_) {
      confidence_sigmoid_f32_kernel<<<1, 256, 0, stream>>>(
          confidence_proj_, d_x_ + static_cast<std::size_t>(i) * D, d_markov_emb_,
          D, cfg_.dspark_markov_rank, d_draft_confs_ + i);
    }
  }

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_draft_toks_ + 1, d_draft_toks_ + 1, static_cast<std::size_t>(B) * sizeof(int),
      cudaMemcpyDeviceToHost, stream));
  if (confidence_proj_) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_draft_confs_, d_draft_confs_, static_cast<std::size_t>(B) * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
  }
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(stream));

  DSparkDraftResult res;
  res.tokens.assign(h_draft_toks_ + 1, h_draft_toks_ + 1 + B);
  if (confidence_proj_) {
    res.confidence.assign(h_draft_confs_, h_draft_confs_ + B);
  } else {
    res.confidence.assign(static_cast<std::size_t>(B), 1.0f);
  }
  if (cross) {
    WHALORD_CUDA_CHECK(cudaSetDevice(main_device_id));
  }
  return res;
}

}  // namespace whalord
