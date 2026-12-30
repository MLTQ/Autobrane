#include "model/runtime.h"

#include "core/mask_cuda_check.h"
#include "kernels/dflash/dflash.h"
#include "kernels/vision/vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace mask {
namespace {

constexpr int kTargetSwaAttnSlices = 4;
constexpr int kDFlashAttnSlices = 4;
constexpr int kLookupSteps[4] = {0, 16, 48, 112};
constexpr int kRingPageSize = 2048;
constexpr int kMaxRingPages = 16;  // Up to 32K prompt/history tokens snapshotted in host RAM

struct AttnBucket {
  int bucket_id;
  int global_slices;
};

// Context-bucketed attention split counts: keep partial-buffer traffic tiny at short context
// (and preserve parallel_slab at bucket 0) while scaling splits cleanly at long context.
AttnBucket select_attn_bucket(int end_pos, int n_tok) {
  if (n_tok >= 128 && end_pos <= 32768) {
    return {0, 1};
  }
  int b = 0;
  int s = 2;
  if (end_pos <= 512) {
    b = 0;
    s = 2;
  } else if (end_pos <= 2048) {
    b = 1;
    s = 4;
  } else if (end_pos <= 8192) {
    b = 2;
    s = 8;
  } else if (end_pos <= 32768) {
    b = 3;
    s = 16;
  } else {
    b = 4;
    s = 32;
  }
  if (n_tok > 128 && s > 4) {
    b = 1;
    s = 4;
  } else if (n_tok > 16 && s > 8) {
    b = 2;
    s = 8;
  }
  return {b, s};
}

int select_best_gpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    throw std::runtime_error("MaskRuntime: no CUDA GPU available");
  }
  int best = 0;
  std::size_t best_free = 0;
  for (int i = 0; i < count; ++i) {
    if (cudaSetDevice(i) != cudaSuccess) continue;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      if (free_b > best_free) {
        best_free = free_b;
        best = i;
      }
    }
  }
  return best;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct ScopedGpu {
  std::vector<void*> ptrs;
  ~ScopedGpu() {
    for (void* p : ptrs) cudaFree(p);
  }
  template <typename T>
  T* alloc(std::size_t count) {
    void* p = nullptr;
    MASK_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    ptrs.push_back(p);
    return static_cast<T*>(p);
  }
};

__global__ void add_steer_f32_extra_kernel(float* __restrict__ h, const float* __restrict__ vec,
                                           int H, float strength, bool rms_dist) {
  extern __shared__ float sm[];
  const int t = static_cast<int>(blockIdx.x);
  float* row = h + static_cast<std::size_t>(t) * H;
  float eff = strength;
  if (rms_dist) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += row[i] * row[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
      float tot = 0.0f;
      for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
      sm[0] = sqrtf(tot / static_cast<float>(H) + 1e-12f);
    }
    __syncthreads();
    eff *= sm[0];
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    row[i] += eff * vec[i];
  }
}

template <typename Fn>
void run_or_replay_graph(cudaStream_t stream, bool use_graph,
                         std::unordered_map<std::uint64_t, cudaGraphExec_t>& cache,
                         std::uint64_t key, Fn&& record_fn) {
  if (!use_graph) {
    record_fn();
    return;
  }
  auto it = cache.find(key);
  if (it == cache.end()) {
    cudaGraph_t graph = nullptr;
    MASK_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      record_fn();
    } catch (...) {
      cudaStreamEndCapture(stream, &graph);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
    MASK_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (inst != cudaSuccess) {
      throw std::runtime_error(std::string("MaskRuntime: cudaGraphInstantiate failed: ") +
                               cudaGetErrorString(inst));
    }
    it = cache.emplace(key, exec).first;
  }
  MASK_CUDA_CHECK(cudaGraphLaunch(it->second, stream));
}

}  // namespace

MaskRuntime::MaskRuntime(const CheckpointManifest& manifest, const RuntimeOptions& opts)
    : manifest_(manifest), opts_(opts) {
  device_id_ = (opts_.device_id >= 0) ? opts_.device_id : select_best_gpu();
  MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  MASK_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  MASK_CUBLAS_CHECK(cublasCreate(&cublas_));
  MASK_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

  const int L = manifest_.config.text.num_hidden_layers;
  tap_layers_.clear();
  if (!opts_.tap_layers.empty()) {
    for (int b : opts_.tap_layers) {
      const int cb = std::clamp(b, 0, std::max(0, L - 1));
      if (std::find(tap_layers_.begin(), tap_layers_.end(), cb) == tap_layers_.end()) {
        tap_layers_.push_back(cb);
      }
    }
    std::sort(tap_layers_.begin(), tap_layers_.end());
    if (static_cast<int>(tap_layers_.size()) > L) tap_layers_.resize(static_cast<std::size_t>(L));
  }
  if (tap_layers_.empty()) {
    if (L >= 8) {
      // Full-model 8-layer cortical stack (for 52 layers: 5,12,18,25,31,38,44,51 — exact quartile superset of 12,25,38,51!)
      for (int k = 1; k <= 8; ++k) {
        tap_layers_.push_back(std::max(0, (k * L) / 8 - 1));
      }
    } else if (L >= 4) {
      tap_layers_ = {std::max(0, L / 4 - 1), std::max(0, L / 2 - 1),
                     std::max(0, (3 * L) / 4 - 1), L - 1};
    } else if (L > 0) {
      tap_layers_ = {L - 1};
    }
  }
  ablate_layer_mask_.assign(static_cast<std::size_t>(std::max(1, L)), 0u);

  weights_.load(manifest_, opts_.embed_on_cpu, opts_.load_vision,
                opts_.load_assistant && opts_.use_dflash2, device_id_);
  allocate_workspace_and_kv();

  if (!opts_.tap_socket.empty() && !tap_layers_.empty()) {
    tap_streamer_ = std::make_unique<TapStreamer>(
        opts_.tap_socket, manifest_.config.text.hidden_size,
        static_cast<std::int32_t>(tap_layers_.size()));
  }
}

MaskRuntime::~MaskRuntime() {
  clear_steering();
  free_workspace_and_kv();
  weights_.release();
  if (cublas_) cublasDestroy(cublas_);
  if (stream_) cudaStreamDestroy(stream_);
}

void MaskRuntime::destroy_graph_caches() {
  for (auto& kv : target_graphs_) {
    if (kv.second) cudaGraphExecDestroy(kv.second);
  }
  target_graphs_.clear();
  for (auto& kv : dflash_graphs_) {
    if (kv.second) cudaGraphExecDestroy(kv.second);
  }
  dflash_graphs_.clear();
  for (auto& kv : round_graphs_) {
    if (kv.second) cudaGraphExecDestroy(kv.second);
  }
  round_graphs_.clear();
}

void MaskRuntime::allocate_workspace_and_kv() {
  const auto& tc = manifest_.config.text;
  const auto& dc = manifest_.config.dflash2;
  const int H = tc.hidden_size;
  const int FFN = tc.intermediate_size;
  const int q_dim = tc.num_attention_heads * tc.head_dim;
  const int max_kv_heads = std::max(tc.num_key_value_heads, dc.num_key_value_heads);
  const int kv_dim = max_kv_heads * tc.head_dim;

  // Opt #8: Wide 256-token prefill chunks with compact 16-token logit buffer (saves ~86 MiB!)
  max_chunk_ = 256;
  max_head_tok_ = 16;

  // Tiled dequantization scratch: needed for vision ViT-G/14 or legacy non-W4A8 checkpoints
  if (!weights_.w4a8_packed() || weights_.vision().loaded) {
    qws_.dequant_elems = 16ULL * 1024 * 1024;
    MASK_CUDA_CHECK(cudaMalloc(&qws_.dequant_buf, qws_.dequant_elems * sizeof(__nv_bfloat16)));
  }

  // Live ITAP buffer (always tiny: 4 * 6656 * 2 = 53 KB)
  MASK_CUDA_CHECK(cudaMalloc(&d_live_taps_, tap_layers_.size() * H * 2));

  // Sliding-window KV (39 layers x (sliding_window + 256) x 2 KV heads x 128 BF16)
  swa_cap_ = tc.sliding_window + std::max(256, std::max(max_chunk_, dc.block_size));
  const int n_swa = tc.num_sliding_layers();
  const std::size_t swa_bytes = static_cast<std::size_t>(swa_cap_) *
                                tc.num_key_value_heads * tc.head_dim * 2ULL;
  swa_k_.assign(n_swa, nullptr);
  swa_v_.assign(n_swa, nullptr);
  for (int i = 0; i < n_swa; ++i) {
    MASK_CUDA_CHECK(cudaMalloc(&swa_k_[i], swa_bytes));
    MASK_CUDA_CHECK(cudaMalloc(&swa_v_[i], swa_bytes));
  }

  // Selective Attention v2 on global layers uses dynamic dyadic tree routing (linear verify intact)
  if (opts_.kv_mode == KvCacheMode::SELECTIVE_Q3) {
    opts_.use_cuda_graphs = false;
    opts_.use_draft_tree = false;
    MASK_CUDA_CHECK(cudaMalloc(&d_sel_q_, static_cast<std::size_t>(max_chunk_) * q_dim * sizeof(__nv_bfloat16)));
    MASK_CUDA_CHECK(cudaMalloc(&d_sel_k_, static_cast<std::size_t>(max_chunk_) * kv_dim * sizeof(__nv_bfloat16)));
    MASK_CUDA_CHECK(cudaMalloc(&d_sel_v_, static_cast<std::size_t>(max_chunk_) * kv_dim * sizeof(__nv_bfloat16)));
    MASK_CUDA_CHECK(cudaMalloc(&d_sel_out_, static_cast<std::size_t>(max_chunk_) * q_dim * sizeof(__nv_bfloat16)));
  }

  // Elastic Global KV cache: start at min(max_ctx, 32768)
  const std::size_t init_cap = std::min<std::size_t>(opts_.max_ctx, 32768ULL);
  ensure_global_kv_capacity(std::max<std::size_t>(init_cap, 2048ULL));

  if (weights_.w4a8_packed()) {
    // Pre-configure opt-in dynamic shared memory BEFORE any CUDA graph capture!
    const int kmax = std::max({H, q_dim, FFN});
    kernels::w4a8_init_smem_attributes(kmax);
    kernels::muse_attn_init_smem_attributes();
    if (weights_.dflash2().loaded) {
      kernels::dflash2_init_topk_smem(tc.vocab_size, dc.selector_top_k);
    }

    // RoPE inv frequencies [head_dim / 2 = 64]
    std::vector<float> freq(tc.head_dim / 2);
    for (int i = 0; i < tc.head_dim / 2; ++i) {
      freq[i] = std::pow(tc.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(tc.head_dim));
    }
    MASK_CUDA_CHECK(cudaMalloc(&d_rope_freq_, freq.size() * sizeof(float)));
    MASK_CUDA_CHECK(cudaMemcpy(d_rope_freq_, freq.data(), freq.size() * sizeof(float), cudaMemcpyHostToDevice));

    MASK_CUDA_CHECK(cudaMalloc(&d_step_, sizeof(kernels::StepState)));
    MASK_CUDA_CHECK(cudaMalloc(&d_tree_, sizeof(kernels::TreeState)));
    MASK_CUDA_CHECK(cudaMalloc(&d_round_state_, sizeof(kernels::SpecRoundState)));
    MASK_CUDA_CHECK(cudaHostAlloc(&h_round_state_, sizeof(kernels::SpecRoundState), cudaHostAllocDefault));
    std::memset(h_round_state_, 0, sizeof(kernels::SpecRoundState));
    MASK_CUDA_CHECK(cudaHostAlloc(&h_embed_f32_, static_cast<std::size_t>(max_chunk_) * H * sizeof(float),
                                  cudaHostAllocDefault));

    act_.code_stride = kmax;
    act_.gsum_stride = kmax / 256;
    MASK_CUDA_CHECK(cudaMalloc(&act_.codes, static_cast<std::size_t>(max_chunk_) * kmax));
    if (opts_.target_act16) {
      MASK_CUDA_CHECK(cudaMalloc(&act_.codes_hi, static_cast<std::size_t>(max_chunk_) * kmax));
    }
    MASK_CUDA_CHECK(cudaMalloc(&act_.scale, static_cast<std::size_t>(max_chunk_) * sizeof(float)));
    MASK_CUDA_CHECK(cudaMalloc(&act_.gsum, static_cast<std::size_t>(max_chunk_) * act_.gsum_stride * sizeof(std::int32_t)));
    MASK_CUDA_CHECK(cudaMalloc(&d_ffn_gsum_, static_cast<std::size_t>(max_chunk_) * act_.gsum_stride * sizeof(std::int32_t)));

    // Wide fallback buffer for mask_vec_kernel only when kmax exceeds device opt-in smem (e.g. sm_75)
    if ((32u + static_cast<std::size_t>(kmax)) * sizeof(float) > kernels::w4a8_device_max_optin_smem()) {
      MASK_CUDA_CHECK(cudaMalloc(&d_vec_wide_, static_cast<std::size_t>(max_chunk_) * kmax * sizeof(float)));
    }

    MASK_CUDA_CHECK(cudaMalloc(&d_x_, static_cast<std::size_t>(max_chunk_) * H * sizeof(float)));
    MASK_CUDA_CHECK(cudaMalloc(&d_f_, static_cast<std::size_t>(max_chunk_) * H * sizeof(float)));
    MASK_CUDA_CHECK(cudaMalloc(&d_hidden_f32_, static_cast<std::size_t>(max_chunk_) * H * sizeof(float)));
    // d_attn_out_f32_ is no longer needed: attention merge+gate+quant writes directly to act_!

    // Sized for both M<=16 @ 32 slices and M=256 @ 4 slices / M=128 @ 8 slices (~16.5 MiB)
    const std::size_t attn_part_floats = std::max({
        static_cast<std::size_t>(max_chunk_) * tc.num_attention_heads * 4ULL * kernels::kAttnMqPartialFloats,
        16ULL * tc.num_attention_heads * 32ULL * kernels::kAttnMqPartialFloats,
        static_cast<std::size_t>(max_chunk_) * tc.num_key_value_heads * 4ULL * kernels::kAttnPartStride,
        16ULL * tc.num_key_value_heads * 32ULL * kernels::kAttnPartStride,
    });
    MASK_CUDA_CHECK(cudaMalloc(&d_attn_part_, attn_part_floats * sizeof(float)));

    int s_qkvg = 1, s_o = 1, s_dn = 1;
    for (const auto& l : weights_.layers()) {
      s_qkvg = std::max(s_qkvg, l.qkvg_mma.split);
      s_o = std::max(s_o, l.o_mma.split);
      s_dn = std::max(s_dn, l.down_mma.split);
    }
    const int qkvg_rows = 2 * q_dim + 2 * (tc.num_key_value_heads * tc.head_dim);
    MASK_CUDA_CHECK(cudaMalloc(&d_y_qkvg_, static_cast<std::size_t>(s_qkvg) * max_chunk_ * qkvg_rows * sizeof(float)));
    MASK_CUDA_CHECK(cudaMalloc(&d_y_o_, static_cast<std::size_t>(s_o) * max_chunk_ * H * sizeof(float)));
    // Paired SwiGLU epilogue writes [max_chunk_, FFN] (half of stacked GU, zero global split-K!)
    MASK_CUDA_CHECK(cudaMalloc(&d_y_gu_, static_cast<std::size_t>(max_chunk_) * FFN * sizeof(float)));
    MASK_CUDA_CHECK(cudaMalloc(&d_y_dn_, static_cast<std::size_t>(s_dn) * max_chunk_ * H * sizeof(float)));
    MASK_CUDA_CHECK(cudaMalloc(&d_y_head_, static_cast<std::size_t>(max_head_tok_) * tc.vocab_size * sizeof(float)));

    const int max_ffn = std::max(FFN, dc.intermediate_size);
    // Sized for per-row-tile SwiGLU peaks (16 row-tiles per 256-col output group!)
    MASK_CUDA_CHECK(cudaMalloc(&d_swiglu_peaks_, 16ULL * 16ULL * ((max_ffn + 255) / 256) * sizeof(float)));
    const std::size_t head_ctas = static_cast<std::size_t>((tc.vocab_size + 255) / 256);
    MASK_CUDA_CHECK(cudaMalloc(&d_head_pool_, 2ULL * 16ULL * head_ctas * 16ULL * sizeof(kernels::HeadHit)));

    // Small BF16 staging buffer for offline trajectory/tap extraction
    MASK_CUDA_CHECK(cudaMalloc(&d_h_, static_cast<std::size_t>(max_chunk_) * H * 2));

    // Host logits buffer (sized for block_size=16 stochastic verify or single-token prefill/decisions)
    const int host_logit_rows = std::max(max_head_tok_, dc.block_size);
    h_logits_.resize(static_cast<std::size_t>(host_logit_rows) * tc.vocab_size);
    MASK_CUDA_CHECK(cudaMalloc(&d_gpu_topk_, static_cast<std::size_t>(host_logit_rows) * sizeof(kernels::GpuRowTopK)));
    MASK_CUDA_CHECK(cudaHostAlloc(&h_gpu_topk_, static_cast<std::size_t>(host_logit_rows) * sizeof(kernels::GpuRowTopK),
                                  cudaHostAllocDefault));

    // Per-layer Draft-Tree temporary node KV buffers (exact same byte layout as layer KV!)
    node_k_.assign(tc.num_hidden_layers, nullptr);
    node_v_.assign(tc.num_hidden_layers, nullptr);
    for (int l = 0; l < tc.num_hidden_layers; ++l) {
      const bool is_full = tc.layer_is_full[l];
      const std::size_t hb = kernels::kv_head_bytes(is_full ? opts_.kv_mode : KvCacheMode::BF16, !is_full);
      const std::size_t nb = static_cast<std::size_t>(kernels::kMaxTreeNodes) * tc.num_key_value_heads * hb;
      MASK_CUDA_CHECK(cudaMalloc(&node_k_[l], nb));
      MASK_CUDA_CHECK(cudaMalloc(&node_v_[l], nb));
    }
    MASK_CUDA_CHECK(cudaMalloc(&d_tree_commit_descs_,
                               static_cast<std::size_t>(tc.num_hidden_layers) *
                                   sizeof(kernels::TreeCommitLayerDesc)));
    refresh_tree_commit_descs();

    // DFlash2 W4A8/W4A16 workspace
    if (weights_.dflash2().loaded) {
      const auto& dw = weights_.dflash2();
      const int n_cap = static_cast<int>(dc.target_layer_ids.size());
      const int B = dc.block_size;
      const int df_q_dim = dc.num_attention_heads * dc.head_dim;
      const int df_kv_dim = dc.num_key_value_heads * dc.head_dim;
      const int n_groups = dc.hidden_size / dc.conv_group_size;
      const int proj_dim = 2 * dc.conv_kernel_size * n_groups;

      const std::size_t taps_bytes = static_cast<std::size_t>(max_chunk_) * n_cap * H * sizeof(float);
      MASK_CUDA_CHECK(cudaMalloc(&d_taps_f32_, taps_bytes));
      // Zero-initialize so round-0 single-graph context FC produces clean finite zeros!
      MASK_CUDA_CHECK(cudaMemset(d_taps_f32_, 0, taps_bytes));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_step_, sizeof(kernels::StepState)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_ctx_step_, sizeof(kernels::StepState)));

      std::vector<float> df_freq(dc.head_dim / 2);
      for (int i = 0; i < dc.head_dim / 2; ++i) {
        df_freq[i] = std::pow(dc.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(dc.head_dim));
      }
      MASK_CUDA_CHECK(cudaMalloc(&d_df_rope_freq_, df_freq.size() * sizeof(float)));
      MASK_CUDA_CHECK(cudaMemcpy(d_df_rope_freq_, df_freq.data(), df_freq.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));

      // Cache host un-normed MASK token embedding so embed_on_cpu only dequantizes anchor (1 row vs 16)!
      if (weights_.embed_on_cpu()) {
        h_mask_embed_f32_.resize(H);
        kernels::embed_gather_host_row_f32(weights_.embed_tokens(), dc.mask_token_id,
                                           h_mask_embed_f32_.data(), /*apply_weightless_rmsnorm=*/false,
                                           dc.rms_norm_eps);
      }

      const int df_kmax = std::max({n_cap * H, df_q_dim, dc.intermediate_size});
      df_act_.code_stride = df_kmax;
      df_act_.gsum_stride = df_kmax / 256;
      MASK_CUDA_CHECK(cudaMalloc(&df_act_.codes, static_cast<std::size_t>(max_chunk_) * df_kmax));
      if (opts_.drafter_act16) {
        MASK_CUDA_CHECK(cudaMalloc(&df_act_.codes_hi, static_cast<std::size_t>(max_chunk_) * df_kmax));
      }
      MASK_CUDA_CHECK(cudaMalloc(&df_act_.scale, static_cast<std::size_t>(max_chunk_) * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&df_act_.gsum, static_cast<std::size_t>(max_chunk_) * df_act_.gsum_stride * sizeof(std::int32_t)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_wide_, static_cast<std::size_t>(max_chunk_) * df_kmax * sizeof(float)));

      // Separate compact quantized context activation buffer for joint_kv (16 rows x H)
      df_ctx_act_.code_stride = H;
      df_ctx_act_.gsum_stride = H / 256;
      MASK_CUDA_CHECK(cudaMalloc(&df_ctx_act_.codes, static_cast<std::size_t>(B) * H));
      if (opts_.drafter_act16) {
        MASK_CUDA_CHECK(cudaMalloc(&df_ctx_act_.codes_hi, static_cast<std::size_t>(B) * H));
      }
      MASK_CUDA_CHECK(cudaMalloc(&df_ctx_act_.scale, static_cast<std::size_t>(B) * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&df_ctx_act_.gsum, static_cast<std::size_t>(B) * df_ctx_act_.gsum_stride * sizeof(std::int32_t)));

      MASK_CUDA_CHECK(cudaMalloc(&d_df_x_, static_cast<std::size_t>(B) * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_f_, static_cast<std::size_t>(B) * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_hbuf_a_, static_cast<std::size_t>(B) * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_hbuf_b_, static_cast<std::size_t>(B) * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_hidden_, static_cast<std::size_t>(B) * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_dyn_a_, static_cast<std::size_t>(B) * proj_dim * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_dyn_f_, static_cast<std::size_t>(B) * proj_dim * sizeof(float)));
      // d_df_attn_out_ is no longer needed: attention merge+quant writes directly to df_act_!

      const int df_tpc = 16 / (dc.num_attention_heads / dc.num_key_value_heads);  // 4
      const int df_ntg = (B + df_tpc - 1) / df_tpc;
      const std::size_t df_part_floats = std::max(
          static_cast<std::size_t>(df_ntg) * dc.num_key_value_heads * kDFlashAttnSlices * kernels::kAttnPartStride,
          static_cast<std::size_t>(B) * dc.num_attention_heads * kDFlashAttnSlices * kernels::kAttnMqPartialFloats);
      MASK_CUDA_CHECK(cudaMalloc(&d_df_attn_part_, df_part_floats * sizeof(float)));

      int ds_q = 1, ds_kv = 1, ds_o = 1, ds_dn = 1;
      for (const auto& dl : dw.layers) {
        ds_q = std::max(ds_q, dl.q_mma.split);
        ds_kv = std::max(ds_kv, dl.kv_mma.split);
        ds_o = std::max(ds_o, dl.o_mma.split);
        ds_dn = std::max(ds_dn, dl.down_mma.split);
      }
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_fc_, static_cast<std::size_t>(dw.fc_mma.split) * max_chunk_ * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_q_, static_cast<std::size_t>(ds_q) * B * df_q_dim * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_ctx_kv_, static_cast<std::size_t>(ds_kv) * max_chunk_ * (2 * df_kv_dim) * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_blk_kv_, static_cast<std::size_t>(ds_kv) * B * (2 * df_kv_dim) * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_o_, static_cast<std::size_t>(ds_o) * B * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_gu_, static_cast<std::size_t>(B) * dc.intermediate_size * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_y_dn_, static_cast<std::size_t>(ds_dn) * B * H * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_gate_f32_, static_cast<std::size_t>(B) * dc.selector_rank * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_cand_ids_, static_cast<std::size_t>(B) * dc.selector_top_k * sizeof(std::int32_t)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_unary_, static_cast<std::size_t>(B) * dc.selector_top_k * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_lattice_,
                                 static_cast<std::size_t>(B) * dc.selector_top_k * dc.selector_top_k * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_blk_k_, static_cast<std::size_t>(B) * df_kv_dim * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_blk_v_, static_cast<std::size_t>(B) * df_kv_dim * 2));

      const std::size_t df_kv_bytes =
          static_cast<std::size_t>(dc.sliding_window) * dc.num_key_value_heads * dc.head_dim * 2ULL;
      df_k_cache_.assign(dc.num_hidden_layers, nullptr);
      df_v_cache_.assign(dc.num_hidden_layers, nullptr);
      for (int l = 0; l < dc.num_hidden_layers; ++l) {
        MASK_CUDA_CHECK(cudaMalloc(&df_k_cache_[l], df_kv_bytes));
        MASK_CUDA_CHECK(cudaMalloc(&df_v_cache_[l], df_kv_bytes));
      }
    }
  } else {
    // Legacy BF16 scratch buffers for NVFP4 / BF16 checkpoints
    MASK_CUDA_CHECK(cudaMalloc(&d_h_, static_cast<std::size_t>(max_chunk_) * H * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_norm_, static_cast<std::size_t>(max_chunk_) * H * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_q_, static_cast<std::size_t>(max_chunk_) * q_dim * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_k_, static_cast<std::size_t>(max_chunk_) * kv_dim * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_v_, static_cast<std::size_t>(max_chunk_) * kv_dim * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_attn_gate_, static_cast<std::size_t>(max_chunk_) * q_dim * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_attn_out_, static_cast<std::size_t>(max_chunk_) * q_dim * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_delta_, static_cast<std::size_t>(max_chunk_) * H * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_mlp_gate_, static_cast<std::size_t>(max_chunk_) * FFN * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_mlp_up_, static_cast<std::size_t>(max_chunk_) * FFN * 2));
    MASK_CUDA_CHECK(cudaMalloc(&d_tok_ids_, static_cast<std::size_t>(max_chunk_) * sizeof(std::int32_t)));

    const int max_logit_rows = std::max(16, manifest_.config.dflash2.block_size);
    MASK_CUDA_CHECK(cudaMalloc(&d_logits_, static_cast<std::size_t>(max_logit_rows) * tc.vocab_size * sizeof(float)));
    h_logits_.resize(static_cast<std::size_t>(max_logit_rows) * tc.vocab_size);
    h_embed_staging_.resize(static_cast<std::size_t>(max_chunk_) * H);

    if (weights_.dflash2().loaded) {
      const auto& dc = manifest_.config.dflash2;
      const int n_cap = static_cast<int>(dc.target_layer_ids.size());
      const int B = dc.block_size;
      const int n_groups = dc.hidden_size / dc.conv_group_size;
      const int proj_dim = 2 * dc.conv_kernel_size * n_groups;

      MASK_CUDA_CHECK(cudaMalloc(&d_df_capture_, static_cast<std::size_t>(max_chunk_) * n_cap * H * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_ctx_, static_cast<std::size_t>(max_chunk_) * H * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_h_, static_cast<std::size_t>(B) * H * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_conv_, static_cast<std::size_t>(B) * H * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_conv_proj_, static_cast<std::size_t>(B) * proj_dim * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_gate_, static_cast<std::size_t>(B) * dc.selector_rank * 2));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_cand_ids_, static_cast<std::size_t>(B) * dc.selector_top_k * sizeof(std::int32_t)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_unary_, static_cast<std::size_t>(B) * dc.selector_top_k * sizeof(float)));
      MASK_CUDA_CHECK(cudaMalloc(&d_df_lattice_,
                                 static_cast<std::size_t>(B) * dc.selector_top_k * dc.selector_top_k * sizeof(float)));

      const std::size_t df_kv_bytes =
          static_cast<std::size_t>(dc.sliding_window) * dc.num_key_value_heads * dc.head_dim * 2ULL;
      df_k_cache_.assign(dc.num_hidden_layers, nullptr);
      df_v_cache_.assign(dc.num_hidden_layers, nullptr);
      for (int l = 0; l < dc.num_hidden_layers; ++l) {
        MASK_CUDA_CHECK(cudaMalloc(&df_k_cache_[l], df_kv_bytes));
        MASK_CUDA_CHECK(cudaMalloc(&df_v_cache_[l], df_kv_bytes));
      }
    }
  }
}

void MaskRuntime::free_workspace_and_kv() {
  cudaSetDevice(device_id_);
  if (stream_) cudaStreamSynchronize(stream_);
  destroy_graph_caches();

  auto freep = [](auto*& p) {
    if (p) {
      cudaFree(p);
      p = nullptr;
    }
  };
  freep(qws_.dequant_buf);
  freep(d_h_);
  freep(d_norm_);
  freep(d_q_);
  freep(d_k_);
  freep(d_v_);
  freep(d_attn_gate_);
  freep(d_attn_out_);
  freep(d_delta_);
  freep(d_mlp_gate_);
  freep(d_mlp_up_);
  freep(d_live_taps_);
  freep(d_tok_ids_);
  freep(d_logits_);

  freep(d_step_);
  freep(d_tree_);
  freep(d_round_state_);
  if (h_round_state_) {
    cudaFreeHost(h_round_state_);
    h_round_state_ = nullptr;
  }
  freep(d_rope_freq_);
  freep(act_.codes);
  freep(act_.codes_hi);
  freep(act_.scale);
  freep(act_.gsum);
  freep(d_ffn_gsum_);
  freep(d_vec_wide_);
  freep(d_x_);
  freep(d_f_);
  freep(d_hidden_f32_);
  freep(d_attn_out_f32_);
  freep(d_attn_part_);
  freep(d_y_qkvg_);
  freep(d_y_o_);
  freep(d_y_gu_);
  freep(d_y_dn_);
  freep(d_y_head_);
  freep(d_swiglu_peaks_);
  freep(d_head_pool_);
  freep(d_taps_f32_);
  freep(d_kv_expand_k_);
  freep(d_kv_expand_v_);
  kv_expand_cap_ = 0;
  if (h_embed_f32_) {
    cudaFreeHost(h_embed_f32_);
    h_embed_f32_ = nullptr;
  }

  freep(d_df_capture_);
  freep(d_df_ctx_);
  freep(d_df_h_);
  freep(d_df_conv_);
  freep(d_df_conv_proj_);
  freep(d_df_gate_);
  freep(d_df_cand_ids_);
  freep(d_df_unary_);
  freep(d_df_lattice_);

  freep(d_df_step_);
  freep(d_df_ctx_step_);
  freep(d_df_rope_freq_);
  freep(df_act_.codes);
  freep(df_act_.codes_hi);
  freep(df_act_.scale);
  freep(df_act_.gsum);
  freep(df_ctx_act_.codes);
  freep(df_ctx_act_.codes_hi);
  freep(df_ctx_act_.scale);
  freep(df_ctx_act_.gsum);
  freep(d_df_wide_);
  freep(d_df_x_);
  freep(d_df_f_);
  freep(d_df_hbuf_a_);
  freep(d_df_hbuf_b_);
  freep(d_df_hidden_);
  freep(d_df_dyn_a_);
  freep(d_df_dyn_f_);
  freep(d_df_attn_out_);
  freep(d_df_attn_part_);
  freep(d_df_y_fc_);
  freep(d_df_y_q_);
  freep(d_df_y_ctx_kv_);
  freep(d_df_y_blk_kv_);
  freep(d_df_y_o_);
  freep(d_df_y_gu_);
  freep(d_df_y_dn_);
  freep(d_df_gate_f32_);
  freep(d_df_blk_k_);
  freep(d_df_blk_v_);
  freep(d_ablate_vecs_);
  freep(d_ablate_betas_);
  freep(d_patch_vec_);
  freep(d_tree_commit_descs_);
  freep(d_gpu_topk_);
  if (h_gpu_topk_) {
    cudaFreeHost(h_gpu_topk_);
    h_gpu_topk_ = nullptr;
  }

  for (void* p : swa_k_) cudaFree(p);
  for (void* p : swa_v_) cudaFree(p);
  swa_k_.clear();
  swa_v_.clear();
  for (void* p : global_k_) cudaFree(p);
  for (void* p : global_v_) cudaFree(p);
  global_k_.clear();
  global_v_.clear();
  global_selective_kv_.clear();
  freep(d_sel_q_);
  freep(d_sel_k_);
  freep(d_sel_v_);
  freep(d_sel_out_);
  global_kv_cap_ = 0;
  for (void* p : node_k_) cudaFree(p);
  for (void* p : node_v_) cudaFree(p);
  node_k_.clear();
  node_v_.clear();
  for (auto* p : df_k_cache_) cudaFree(p);
  for (auto* p : df_v_cache_) cudaFree(p);
  df_k_cache_.clear();
  df_v_cache_.clear();
}

void MaskRuntime::ensure_global_kv_capacity(std::size_t needed_tokens) {
  if (needed_tokens <= global_kv_cap_) return;
  if (needed_tokens > opts_.max_ctx) {
    throw std::runtime_error("MaskRuntime: sequence length " + std::to_string(needed_tokens) +
                             " exceeds configured max_ctx=" + std::to_string(opts_.max_ctx));
  }

  const auto& tc = manifest_.config.text;
  const int n_global = tc.num_global_layers();
  if (opts_.kv_mode == KvCacheMode::SELECTIVE_Q3) {
    if (global_selective_kv_.empty()) {
      autobrane::kernels::SelectiveAttnConfig sc;
      sc.n_q_heads = tc.num_attention_heads;
      sc.n_kv_heads = tc.num_key_value_heads;
      sc.head_dim = tc.head_dim;
      sc.max_ctx = static_cast<int>(opts_.max_ctx);
      sc.initial_ctx = static_cast<int>(std::min<std::size_t>(opts_.max_ctx, std::max<std::size_t>(needed_tokens, 8192ULL)));
      sc.rope_theta = 0.0f;  // Muse Glimmer global layers are NoPE
      sc.attn_scale = tc.qk_scale_factor / std::sqrt(static_cast<float>(tc.head_dim));
      sc.J = opts_.selective_j;
      sc.P = opts_.selective_p;
      sc.eta = opts_.selective_eta;
      sc.cold_on_host = opts_.selective_cold_on_host;
      sc.compute_cert = opts_.selective_cert;
      global_selective_kv_.resize(static_cast<std::size_t>(n_global));
      for (int i = 0; i < n_global; ++i) {
        global_selective_kv_[static_cast<std::size_t>(i)].init(sc, device_id_);
      }
    }
    for (auto& skv : global_selective_kv_) {
      skv.ensure_capacity(static_cast<int>(needed_tokens), stream_);
    }
    global_kv_cap_ = global_selective_kv_.empty()
                         ? needed_tokens
                         : static_cast<std::size_t>(global_selective_kv_[0].capacity_tokens());
    return;
  }

  std::size_t new_cap = (global_kv_cap_ == 0) ? needed_tokens : global_kv_cap_;
  while (new_cap < needed_tokens) {
    new_cap = std::min<std::size_t>(opts_.max_ctx, new_cap * 2ULL);
  }

  // Reallocating global_k_/global_v_ invalidates captured target & round CUDA graphs!
  if (!target_graphs_.empty() || !round_graphs_.empty()) {
    MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (auto& kv : target_graphs_) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    target_graphs_.clear();
    for (auto& kv : round_graphs_) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    round_graphs_.clear();
  }

  const std::size_t bytes_per_tok_side =
      kernels::kv_bytes_per_token_layer(opts_.kv_mode, tc.num_key_value_heads) / 2ULL;
  const std::size_t old_used_bytes = static_cast<std::size_t>(seq_len_) * bytes_per_tok_side;
  const std::size_t new_bytes = new_cap * bytes_per_tok_side;

  if (global_k_.empty()) {
    global_k_.assign(n_global, nullptr);
    global_v_.assign(n_global, nullptr);
  }
  for (int i = 0; i < n_global; ++i) {
    void* nk = nullptr;
    void* nv = nullptr;
    MASK_CUDA_CHECK(cudaMalloc(&nk, new_bytes));
    MASK_CUDA_CHECK(cudaMalloc(&nv, new_bytes));
    if (global_k_[i] && old_used_bytes > 0) {
      MASK_CUDA_CHECK(cudaMemcpyAsync(nk, global_k_[i], old_used_bytes, cudaMemcpyDeviceToDevice, stream_));
      MASK_CUDA_CHECK(cudaMemcpyAsync(nv, global_v_[i], old_used_bytes, cudaMemcpyDeviceToDevice, stream_));
    }
    if (global_k_[i]) {
      MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      cudaFree(global_k_[i]);
      cudaFree(global_v_[i]);
    }
    global_k_[i] = nk;
    global_v_[i] = nv;
  }
  global_kv_cap_ = new_cap;
  refresh_tree_commit_descs();
}

void MaskRuntime::refresh_tree_commit_descs() {
  if (!d_tree_commit_descs_ || node_k_.empty()) return;
  const auto& tc = manifest_.config.text;
  std::vector<kernels::TreeCommitLayerDesc> h_descs(tc.num_hidden_layers);
  for (int l = 0; l < tc.num_hidden_layers; ++l) {
    const auto kv = make_target_kv_view(l);
    h_descs[l].node_k = static_cast<const std::uint8_t*>(kv.node_k);
    h_descs[l].node_v = static_cast<const std::uint8_t*>(kv.node_v);
    h_descs[l].kv_k = static_cast<std::uint8_t*>(kv.k_buf);
    h_descs[l].kv_v = static_cast<std::uint8_t*>(kv.v_buf);
    h_descs[l].capacity = static_cast<std::uint32_t>(kv.capacity);
    h_descs[l].head_bytes = static_cast<std::uint32_t>(kernels::kv_head_bytes(kv.mode, kv.is_sliding));
    h_descs[l].is_sliding = kv.is_sliding ? 1u : 0u;
    h_descs[l].pad = 0u;
  }
  MASK_CUDA_CHECK(cudaMemcpyAsync(
      d_tree_commit_descs_, h_descs.data(),
      h_descs.size() * sizeof(kernels::TreeCommitLayerDesc), cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MaskRuntime::ensure_kv_expand_buffers(std::size_t needed_tokens) {
  if (needed_tokens <= kv_expand_cap_) return;
  const std::size_t max_expand = 32768ULL;
  if (needed_tokens > max_expand) return;
  std::size_t new_cap = (kv_expand_cap_ == 0) ? 4096ULL : kv_expand_cap_;
  while (new_cap < needed_tokens) new_cap = std::min<std::size_t>(max_expand, new_cap * 2ULL);

  if (!target_graphs_.empty()) {
    MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (auto& kv : target_graphs_) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    target_graphs_.clear();
  }
  if (d_kv_expand_k_) {
    cudaFree(d_kv_expand_k_);
    d_kv_expand_k_ = nullptr;
  }
  if (d_kv_expand_v_) {
    cudaFree(d_kv_expand_v_);
    d_kv_expand_v_ = nullptr;
  }
  const auto& tc = manifest_.config.text;
  const std::size_t bytes = new_cap * static_cast<std::size_t>(tc.num_key_value_heads) *
                            static_cast<std::size_t>(tc.head_dim) * 2ULL;
  MASK_CUDA_CHECK(cudaMalloc(&d_kv_expand_k_, bytes));
  MASK_CUDA_CHECK(cudaMalloc(&d_kv_expand_v_, bytes));
  kv_expand_cap_ = new_cap;
}

void MaskRuntime::snapshot_ring_window(int from_pos, int to_pos, bool include_dflash) {
  const int max_saved = kMaxRingPages * kRingPageSize;
  const int p0 = std::max(0, from_pos);
  const int p1 = std::min(to_pos, max_saved);
  if (p0 >= p1) return;

  const auto& tc = manifest_.config.text;
  const auto& dc = manifest_.config.dflash2;
  const int n_swa = tc.num_sliding_layers();
  const std::size_t swa_row_b = static_cast<std::size_t>(tc.num_key_value_heads) * tc.head_dim * 2ULL;
  const std::size_t swa_layer_page_b = static_cast<std::size_t>(kRingPageSize) * swa_row_b;

  const bool do_df = include_dflash && !df_k_cache_.empty();
  const int n_df = dc.num_hidden_layers;
  const std::size_t df_row_b = static_cast<std::size_t>(dc.num_key_value_heads) * dc.head_dim * 2ULL;
  const std::size_t df_layer_page_b = static_cast<std::size_t>(kRingPageSize) * df_row_b;

  const int last_page = (p1 - 1) / kRingPageSize;
  if (static_cast<int>(ring_pages_.size()) <= last_page) {
    ring_pages_.resize(static_cast<std::size_t>(last_page + 1));
  }

  for (int pos = p0; pos < p1;) {
    const int pg = pos / kRingPageSize;
    const int off = pos % kRingPageSize;
    const int take = std::min(p1 - pos, kRingPageSize - off);
    auto& page = ring_pages_[pg];
    if (page.swa_kv.empty()) {
      page.swa_kv.resize(static_cast<std::size_t>(n_swa) * 2ULL * swa_layer_page_b);
    }

    // Copy SWA ring rows [pos .. pos + take) splitting at swa_cap_ wrap boundary
    int rem = take;
    int cur = pos;
    int dst_off = off;
    while (rem > 0) {
      const int slot = cur % swa_cap_;
      const int n = std::min(rem, swa_cap_ - slot);
      for (int i = 0; i < n_swa; ++i) {
        std::uint8_t* dk = page.swa_kv.data() + (static_cast<std::size_t>(i) * 2ULL) * swa_layer_page_b +
                           static_cast<std::size_t>(dst_off) * swa_row_b;
        std::uint8_t* dv = page.swa_kv.data() + (static_cast<std::size_t>(i) * 2ULL + 1ULL) * swa_layer_page_b +
                           static_cast<std::size_t>(dst_off) * swa_row_b;
        const std::uint8_t* sk = static_cast<const std::uint8_t*>(swa_k_[i]) +
                                 static_cast<std::size_t>(slot) * swa_row_b;
        const std::uint8_t* sv = static_cast<const std::uint8_t*>(swa_v_[i]) +
                                 static_cast<std::size_t>(slot) * swa_row_b;
        MASK_CUDA_CHECK(cudaMemcpyAsync(dk, sk, static_cast<std::size_t>(n) * swa_row_b,
                                        cudaMemcpyDeviceToHost, stream_));
        MASK_CUDA_CHECK(cudaMemcpyAsync(dv, sv, static_cast<std::size_t>(n) * swa_row_b,
                                        cudaMemcpyDeviceToHost, stream_));
      }
      cur += n;
      dst_off += n;
      rem -= n;
    }

    if (do_df) {
      if (page.df_kv.empty()) {
        page.df_kv.resize(static_cast<std::size_t>(n_df) * 2ULL * df_layer_page_b);
      }
      const int df_cap = dc.sliding_window;
      int drem = take;
      int dcur = pos;
      int ddst = off;
      while (drem > 0) {
        const int slot = dcur % df_cap;
        const int n = std::min(drem, df_cap - slot);
        for (int i = 0; i < n_df; ++i) {
          std::uint8_t* dk = page.df_kv.data() + (static_cast<std::size_t>(i) * 2ULL) * df_layer_page_b +
                             static_cast<std::size_t>(ddst) * df_row_b;
          std::uint8_t* dv = page.df_kv.data() + (static_cast<std::size_t>(i) * 2ULL + 1ULL) * df_layer_page_b +
                             static_cast<std::size_t>(ddst) * df_row_b;
          const std::uint8_t* sk = reinterpret_cast<const std::uint8_t*>(df_k_cache_[i]) +
                                   static_cast<std::size_t>(slot) * df_row_b;
          const std::uint8_t* sv = reinterpret_cast<const std::uint8_t*>(df_v_cache_[i]) +
                                   static_cast<std::size_t>(slot) * df_row_b;
          MASK_CUDA_CHECK(cudaMemcpyAsync(dk, sk, static_cast<std::size_t>(n) * df_row_b,
                                          cudaMemcpyDeviceToHost, stream_));
          MASK_CUDA_CHECK(cudaMemcpyAsync(dv, sv, static_cast<std::size_t>(n) * df_row_b,
                                          cudaMemcpyDeviceToHost, stream_));
        }
        dcur += n;
        ddst += n;
        drem -= n;
      }
      if (off == 0) page.has_df = true;
    } else {
      page.has_df = false;
    }
    pos += take;
  }
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  saved_prompt_len_ = std::max(saved_prompt_len_, p1);
}

bool MaskRuntime::restore_ring_window(int target_pos, bool need_dflash) {
  if (target_pos <= 0) return true;
  const auto& tc = manifest_.config.text;
  const auto& dc = manifest_.config.dflash2;
  const int swa_min = std::max(0, target_pos - tc.sliding_window);
  const int df_min = std::max(0, target_pos - dc.sliding_window);

  // Fast path: if GPU rings have NOT wrapped over [swa_min..target_pos-1] (or [df_min..target_pos-1]),
  // zero copies are needed!
  const bool swa_intact = (seq_len_ - swa_min) <= swa_cap_;
  const bool df_intact = !need_dflash || df_k_cache_.empty() ||
                         ((seq_len_ - df_min) <= dc.sliding_window);
  if (swa_intact && df_intact) return true;

  // Need to restore overwritten ring rows from host-RAM RingPages!
  if (target_pos > saved_prompt_len_) return false;
  const int need_start = need_dflash ? std::min(swa_min, df_min) : swa_min;
  const int p_first = need_start / kRingPageSize;
  const int p_last = (target_pos - 1) / kRingPageSize;
  if (p_last >= static_cast<int>(ring_pages_.size())) return false;
  for (int pg = p_first; pg <= p_last; ++pg) {
    if (ring_pages_[pg].swa_kv.empty()) return false;
    if (need_dflash && !df_k_cache_.empty() && !ring_pages_[pg].has_df) return false;
  }

  const int n_swa = tc.num_sliding_layers();
  const std::size_t swa_row_b = static_cast<std::size_t>(tc.num_key_value_heads) * tc.head_dim * 2ULL;
  const std::size_t swa_layer_page_b = static_cast<std::size_t>(kRingPageSize) * swa_row_b;

  if (!swa_intact) {
    for (int pos = swa_min; pos < target_pos;) {
      const int pg = pos / kRingPageSize;
      const int off = pos % kRingPageSize;
      const int take = std::min(target_pos - pos, kRingPageSize - off);
      const auto& page = ring_pages_[pg];
      int rem = take;
      int cur = pos;
      int src_off = off;
      while (rem > 0) {
        const int slot = cur % swa_cap_;
        const int n = std::min(rem, swa_cap_ - slot);
        for (int i = 0; i < n_swa; ++i) {
          const std::uint8_t* sk = page.swa_kv.data() + (static_cast<std::size_t>(i) * 2ULL) * swa_layer_page_b +
                                   static_cast<std::size_t>(src_off) * swa_row_b;
          const std::uint8_t* sv = page.swa_kv.data() + (static_cast<std::size_t>(i) * 2ULL + 1ULL) * swa_layer_page_b +
                                   static_cast<std::size_t>(src_off) * swa_row_b;
          std::uint8_t* dk = static_cast<std::uint8_t*>(swa_k_[i]) + static_cast<std::size_t>(slot) * swa_row_b;
          std::uint8_t* dv = static_cast<std::uint8_t*>(swa_v_[i]) + static_cast<std::size_t>(slot) * swa_row_b;
          MASK_CUDA_CHECK(cudaMemcpyAsync(dk, sk, static_cast<std::size_t>(n) * swa_row_b,
                                          cudaMemcpyHostToDevice, stream_));
          MASK_CUDA_CHECK(cudaMemcpyAsync(dv, sv, static_cast<std::size_t>(n) * swa_row_b,
                                          cudaMemcpyHostToDevice, stream_));
        }
        cur += n;
        src_off += n;
        rem -= n;
      }
      pos += take;
    }
  }

  if (!df_intact && need_dflash && !df_k_cache_.empty()) {
    const int n_df = dc.num_hidden_layers;
    const int df_cap = dc.sliding_window;
    const std::size_t df_row_b = static_cast<std::size_t>(dc.num_key_value_heads) * dc.head_dim * 2ULL;
    const std::size_t df_layer_page_b = static_cast<std::size_t>(kRingPageSize) * df_row_b;
    for (int pos = df_min; pos < target_pos;) {
      const int pg = pos / kRingPageSize;
      const int off = pos % kRingPageSize;
      const int take = std::min(target_pos - pos, kRingPageSize - off);
      const auto& page = ring_pages_[pg];
      int rem = take;
      int cur = pos;
      int src_off = off;
      while (rem > 0) {
        const int slot = cur % df_cap;
        const int n = std::min(rem, df_cap - slot);
        for (int i = 0; i < n_df; ++i) {
          const std::uint8_t* sk = page.df_kv.data() + (static_cast<std::size_t>(i) * 2ULL) * df_layer_page_b +
                                   static_cast<std::size_t>(src_off) * df_row_b;
          const std::uint8_t* sv = page.df_kv.data() + (static_cast<std::size_t>(i) * 2ULL + 1ULL) * df_layer_page_b +
                                   static_cast<std::size_t>(src_off) * df_row_b;
          std::uint8_t* dk = reinterpret_cast<std::uint8_t*>(df_k_cache_[i]) + static_cast<std::size_t>(slot) * df_row_b;
          std::uint8_t* dv = reinterpret_cast<std::uint8_t*>(df_v_cache_[i]) + static_cast<std::size_t>(slot) * df_row_b;
          MASK_CUDA_CHECK(cudaMemcpyAsync(dk, sk, static_cast<std::size_t>(n) * df_row_b,
                                          cudaMemcpyHostToDevice, stream_));
          MASK_CUDA_CHECK(cudaMemcpyAsync(dv, sv, static_cast<std::size_t>(n) * df_row_b,
                                          cudaMemcpyHostToDevice, stream_));
        }
        cur += n;
        src_off += n;
        rem -= n;
      }
      pos += take;
    }
  }

  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return true;
}

kernels::KvLayerView MaskRuntime::make_target_kv_view(int l) const {
  const auto& cfg = manifest_.config;
  const auto& tc = cfg.text;
  kernels::KvLayerView kv{};
  const bool is_full = tc.layer_is_full[l];
  if (is_full) {
    const int gidx = cfg.global_kv_index[l];
    kv.mode = opts_.kv_mode;
    kv.is_sliding = false;
    kv.capacity = static_cast<int>(global_kv_cap_);
    kv.k_buf = (static_cast<std::size_t>(gidx) < global_k_.size()) ? global_k_[gidx] : nullptr;
    kv.v_buf = (static_cast<std::size_t>(gidx) < global_v_.size()) ? global_v_[gidx] : nullptr;
  } else {
    const int sidx = cfg.sliding_kv_index[l];
    kv.mode = KvCacheMode::BF16;
    kv.is_sliding = true;
    kv.capacity = swa_cap_;
    kv.k_buf = swa_k_[sidx];
    kv.v_buf = swa_v_[sidx];
  }
  if (static_cast<std::size_t>(l) < node_k_.size()) {
    kv.node_k = node_k_[l];
    kv.node_v = node_v_[l];
  }
  return kv;
}

void MaskRuntime::reset_state() {
  seq_len_ = 0;
  saved_prompt_len_ = 0;
  cached_tokens_.clear();
  ring_pages_.clear();
  selfie_prefix_cached_ = false;
  for (auto& skv : global_selective_kv_) {
    skv.reset(stream_);
  }
}

LoraInfo MaskRuntime::set_lora(const std::filesystem::path& path, float scale) {
  if (device_id_ >= 0) MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  if (path.empty()) return clear_lora();
  auto next = std::make_unique<MaskLoraRuntime>(
      manifest_.config.text, path, scale, max_chunk_, stream_);
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  destroy_graph_caches();
  reset_state();
  lora_ = std::move(next);
  return lora_->info();
}

LoraInfo MaskRuntime::set_lora_scale(float scale) {
  if (!lora_) return LoraInfo{};
  if (device_id_ >= 0) MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  const bool changed = std::fabs(scale - lora_->scale()) > 1e-6f;
  lora_->set_scale(scale, stream_);
  if (changed) reset_state();
  return lora_->info();
}

LoraInfo MaskRuntime::clear_lora() {
  if (device_id_ >= 0) MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  destroy_graph_caches();
  reset_state();
  lora_.reset();
  return LoraInfo{};
}

LoraInfo MaskRuntime::lora_info() const {
  return lora_ ? lora_->info() : LoraInfo{};
}

void MaskRuntime::set_steering(const std::vector<SteeringSpec>& specs) {
  clear_steering();
  steering_specs_ = specs;
  d_steering_vecs_.assign(specs.size(), nullptr);
  const int H = manifest_.config.text.hidden_size;
  const int L = manifest_.config.text.num_hidden_layers;
  ablate_layer_mask_.assign(static_cast<std::size_t>(std::max(1, L)), 0u);
  active_ablate_count_ = 0;

  std::vector<float> ablate_vecs;
  std::vector<float> ablate_betas;

  MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto& sp = specs[i];
    if (static_cast<int>(sp.vector.size()) != H) continue;
    const int l0 = std::clamp(sp.layer_start, 0, std::max(0, L - 1));
    const int l1 = std::clamp(sp.layer_end, l0, std::max(0, L - 1));

    if (sp.directional_ablate && (sp.ablate_beta > 0.0f || sp.strength < 0.0f) &&
        active_ablate_count_ < kMaxAblate) {
      double sq = 0.0;
      for (int j = 0; j < H; ++j) {
        const double v = static_cast<double>(sp.vector[static_cast<std::size_t>(j)]);
        sq += v * v;
      }
      if (sq > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        const int idx = active_ablate_count_++;
        ablate_vecs.reserve(static_cast<std::size_t>(active_ablate_count_) * H);
        for (int j = 0; j < H; ++j) {
          ablate_vecs.push_back(sp.vector[static_cast<std::size_t>(j)] * inv);
        }
        const float beta = (sp.ablate_beta > 0.0f) ? sp.ablate_beta : (-sp.strength);
        ablate_betas.push_back(std::clamp(beta, 0.05f, 1.85f));
        for (int l = l0; l <= l1; ++l) {
          ablate_layer_mask_[static_cast<std::size_t>(l)] |= (1u << idx);
        }
      }
      // If ablate_beta was NOT explicitly paired with additive repulsion, skip additive vector
      if (sp.ablate_beta <= 0.0f) continue;
    }

    if (std::fabs(sp.strength) >= 1e-5f) {
      float* dp = nullptr;
      MASK_CUDA_CHECK(cudaMalloc(&dp, static_cast<std::size_t>(H) * sizeof(float)));
      MASK_CUDA_CHECK(cudaMemcpy(dp, sp.vector.data(), static_cast<std::size_t>(H) * sizeof(float),
                                 cudaMemcpyHostToDevice));
      d_steering_vecs_[i] = dp;
    }
  }

  if (active_ablate_count_ > 0) {
    if (!d_ablate_vecs_) {
      MASK_CUDA_CHECK(cudaMalloc(&d_ablate_vecs_, static_cast<std::size_t>(kMaxAblate) * H * sizeof(float)));
    }
    if (!d_ablate_betas_) {
      MASK_CUDA_CHECK(cudaMalloc(&d_ablate_betas_, static_cast<std::size_t>(kMaxAblate) * sizeof(float)));
    }
    MASK_CUDA_CHECK(cudaMemcpyAsync(d_ablate_vecs_, ablate_vecs.data(),
                                    ablate_vecs.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_));
    MASK_CUDA_CHECK(cudaMemcpyAsync(d_ablate_betas_, ablate_betas.data(),
                                    ablate_betas.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_));
    MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }
  // Steering change invalidates cached KV prefix for future prompts
  cached_tokens_.clear();
  saved_prompt_len_ = 0;
  selfie_prefix_cached_ = false;
}

std::vector<SteeringSpec> MaskRuntime::get_steering() const { return steering_specs_; }

void MaskRuntime::clear_steering() {
  for (float* p : d_steering_vecs_) {
    if (p) cudaFree(p);
  }
  d_steering_vecs_.clear();
  steering_specs_.clear();
  active_ablate_count_ = 0;
  std::fill(ablate_layer_mask_.begin(), ablate_layer_mask_.end(), 0u);
  cached_tokens_.clear();
  saved_prompt_len_ = 0;
  selfie_prefix_cached_ = false;
}

std::vector<std::uint16_t> MaskRuntime::encode_image(const text::ProcessedImage& img) {
  if (!weights_.vision().loaded) {
    throw std::runtime_error("MaskRuntime: vision weights not loaded");
  }
  const auto& vw = weights_.vision();
  const auto& vc = manifest_.config.vision;
  const int N = img.num_patches;
  const int D = vc.hidden_size;
  const int FFN = vc.intermediate_size;
  const int H_text = manifest_.config.text.hidden_size;
  const int N_merged = img.num_merged_tokens;

  ScopedGpu buf;
  auto* d_pix = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * img.patch_dim);
  auto* d_h = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_h2 = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_norm = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_q = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_k = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_v = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_attn = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * D);
  auto* d_mlp = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N) * FFN);

  auto* d_pos_idx = buf.alloc<std::int32_t>(img.pos_interp_idx.size());
  auto* d_pos_wt = buf.alloc<float>(img.pos_interp_wt.size());
  auto* d_win_idx = buf.alloc<std::int32_t>(img.window_index.size());
  auto* d_rev_idx = buf.alloc<std::int32_t>(img.reverse_window_index.size());
  auto* d_cu_win = buf.alloc<std::int32_t>(img.cu_window_seqlens.size());
  auto* d_cu_full = buf.alloc<std::int32_t>(img.cu_full_seqlens.size());
  auto* d_pos_wh = buf.alloc<std::int32_t>(img.window_pos_ids_wh.size());
  auto* d_shuf_idx = buf.alloc<std::int32_t>(img.pixel_shuffle_index.size());

  MASK_CUDA_CHECK(cudaMemcpyAsync(d_pix, img.pixel_values_bf16.data(),
                                  img.pixel_values_bf16.size() * 2, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_pos_idx, img.pos_interp_idx.data(),
                                  img.pos_interp_idx.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_pos_wt, img.pos_interp_wt.data(),
                                  img.pos_interp_wt.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_win_idx, img.window_index.data(),
                                  img.window_index.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_rev_idx, img.reverse_window_index.data(),
                                  img.reverse_window_index.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_cu_win, img.cu_window_seqlens.data(),
                                  img.cu_window_seqlens.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_cu_full, img.cu_full_seqlens.data(),
                                  img.cu_full_seqlens.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_pos_wh, img.window_pos_ids_wh.data(),
                                  img.window_pos_ids_wh.size() * 4, cudaMemcpyHostToDevice, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_shuf_idx, img.pixel_shuffle_index.data(),
                                  img.pixel_shuffle_index.size() * 4, cudaMemcpyHostToDevice, stream_));

  kernels::linear_forward(cublas_, vw.patch_embedding, d_pix, d_h, N, &qws_, stream_);
  kernels::vision_pos_emb_add_inplace(d_h, vw.position_embedding_table, d_pos_idx, d_pos_wt, N, D, stream_);
  kernels::layernorm_bf16(d_h, vw.ln_pre_w, vw.ln_pre_b, d_norm, N, D, vc.layer_norm_eps, stream_);
  kernels::vision_gather_rows(d_norm, d_win_idx, d_h, N, D, stream_);

  const int n_win_segs = static_cast<int>(img.cu_window_seqlens.size()) - 1;
  for (int l = 0; l < vc.num_hidden_layers; ++l) {
    const auto& vl = vw.layers[l];
    const bool is_full = vc.layer_is_full[l];

    kernels::layernorm_bf16(d_h, vl.norm1_w, vl.norm1_b, d_norm, N, D, vc.layer_norm_eps, stream_);
    kernels::linear_forward(cublas_, vl.q_proj, d_norm, d_q, N, &qws_, stream_);
    kernels::linear_forward(cublas_, vl.k_proj, d_norm, d_k, N, &qws_, stream_);
    kernels::linear_forward(cublas_, vl.v_proj, d_norm, d_v, N, &qws_, stream_);
    kernels::vision_axial_rope_2d_inplace(d_q, d_k, d_pos_wh, N, vc.num_attention_heads, vc.head_dim,
                                          vc.rope_theta, stream_);
    kernels::vision_varlen_sdpa(d_q, d_k, d_v, d_attn, is_full ? d_cu_full : d_cu_win,
                                is_full ? 1 : n_win_segs, N, vc.num_attention_heads, vc.head_dim, stream_);
    kernels::linear_forward(cublas_, vl.proj, d_attn, d_h2, N, &qws_, stream_);
    kernels::residual_add(d_h, d_h2, static_cast<std::size_t>(N) * D, stream_);

    kernels::layernorm_bf16(d_h, vl.norm2_w, vl.norm2_b, d_norm, N, D, vc.layer_norm_eps, stream_);
    kernels::linear_forward(cublas_, vl.fc1, d_norm, d_mlp, N, &qws_, stream_);
    kernels::gelu_exact_inplace(d_mlp, static_cast<std::size_t>(N) * FFN, stream_);
    kernels::linear_forward(cublas_, vl.fc2, d_mlp, d_h2, N, &qws_, stream_);
    kernels::residual_add(d_h, d_h2, static_cast<std::size_t>(N) * D, stream_);
  }

  kernels::vision_gather_rows(d_h, d_rev_idx, d_h2, N, D, stream_);
  kernels::layernorm_bf16(d_h2, vw.ln_post_w, vw.ln_post_b, d_norm, N, D, vc.layer_norm_eps, stream_);

  auto* d_shuf = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N_merged) * vc.out_hidden_size);
  auto* d_ad1 = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N_merged) * vc.projector_hidden_size);
  auto* d_ad2 = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N_merged) * vc.projector_hidden_size);
  auto* d_proj = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N_merged) * H_text);
  auto* d_out = buf.alloc<__nv_bfloat16>(static_cast<std::size_t>(N_merged) * H_text);

  kernels::vision_pixel_shuffle_2x2(d_norm, d_shuf_idx, d_shuf, N_merged, D, stream_);
  kernels::linear_forward(cublas_, vw.adapter_fc1, d_shuf, d_ad1, N_merged, &qws_, stream_);
  kernels::gelu_exact_inplace(d_ad1, static_cast<std::size_t>(N_merged) * vc.projector_hidden_size, stream_);
  kernels::linear_forward(cublas_, vw.adapter_fc2, d_ad1, d_ad2, N_merged, &qws_, stream_);
  kernels::gelu_exact_inplace(d_ad2, static_cast<std::size_t>(N_merged) * vc.projector_hidden_size, stream_);
  kernels::linear_forward(cublas_, vw.projection, d_ad2, d_proj, N_merged, &qws_, stream_);
  kernels::rmsnorm_weightless(d_proj, d_out, N_merged, H_text, manifest_.config.text.rms_norm_eps, stream_);

  std::vector<std::uint16_t> host_out(static_cast<std::size_t>(N_merged) * H_text);
  MASK_CUDA_CHECK(cudaMemcpyAsync(host_out.data(), d_out, host_out.size() * 2,
                                  cudaMemcpyDeviceToHost, stream_));
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return host_out;
}

// ---------------------------------------------------------------------------------------------
// Fast W4A8 + CUDA-Graph Target Forward & Draft-Tree Verification
// ---------------------------------------------------------------------------------------------

void MaskRuntime::prepare_w4a8_embeddings(
    const std::int32_t* tokens, int T,
    const std::uint16_t* const* patch_embeds_per_pos,
    bool apply_embed_norm, bool& embed_in_graph,
    float* dst_f32, kernels::StepState& h_step, kernels::StepState* d_step) {
  const int H = manifest_.config.text.hidden_size;
  const float eps = manifest_.config.text.rms_norm_eps;
  const bool has_patches = (patch_embeds_per_pos != nullptr);
  embed_in_graph = (weights_.embed_gpu_accessible() && !has_patches);

  std::memcpy(h_step.tok, tokens, static_cast<std::size_t>(T) * sizeof(std::int32_t));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_step, &h_step, offsetof(kernels::StepState, out_tok),
                                  cudaMemcpyHostToDevice, stream_));

  if (!embed_in_graph) {
    if (!weights_.embed_gpu_accessible()) {
      for (int t = 0; t < T; ++t) {
        float* dst = h_embed_f32_ + static_cast<std::size_t>(t) * H;
        if (has_patches && patch_embeds_per_pos[t]) {
          const auto* src = patch_embeds_per_pos[t];
          for (int i = 0; i < H; ++i) {
            __nv_bfloat16 b;
            std::memcpy(&b, &src[i], 2);
            dst[i] = __bfloat162float(b);
          }
        } else if (!apply_embed_norm && !h_mask_embed_f32_.empty() &&
                   tokens[t] == manifest_.config.dflash2.mask_token_id) {
          // Fast cached copy for DFlash2 MASK slots (skips 15/16 host dequants!)
          std::memcpy(dst, h_mask_embed_f32_.data(), static_cast<std::size_t>(H) * sizeof(float));
        } else {
          kernels::embed_gather_host_row_f32(weights_.embed_tokens(), tokens[t], dst,
                                             apply_embed_norm, eps);
        }
      }
      MASK_CUDA_CHECK(cudaMemcpyAsync(dst_f32, h_embed_f32_,
                                      static_cast<std::size_t>(T) * H * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
    } else {
      // GPU / UVA-mapped embed + multimodal patch overwrite
      kernels::embed_gather_f32_from_step(weights_.embed_tokens_gpu(), d_step, dst_f32, T,
                                          apply_embed_norm, eps, stream_);
      for (int t = 0; t < T; ++t) {
        if (patch_embeds_per_pos[t]) {
          float* dst = h_embed_f32_;
          const auto* src = patch_embeds_per_pos[t];
          for (int i = 0; i < H; ++i) {
            __nv_bfloat16 b;
            std::memcpy(&b, &src[i], 2);
            dst[i] = __bfloat162float(b);
          }
          MASK_CUDA_CHECK(cudaMemcpyAsync(dst_f32 + static_cast<std::size_t>(t) * H, dst,
                                          static_cast<std::size_t>(H) * sizeof(float),
                                          cudaMemcpyHostToDevice, stream_));
        }
      }
    }
  }
}

void MaskRuntime::record_target_w4a8_ops(
    int T, HeadMode head_mode, bool tree, bool want_argmax,
    bool capture_dflash_ctx, bool embed_in_graph,
    int attn_n_slice, bool use_kv_expand, int kv_expand_total,
    int stop_after_layer,
    const std::vector<int>* tap_capture_layers,
    std::vector<std::vector<std::uint16_t>>* tap_out_bf16,
    bool emit_live_taps,
    const ResidualPatch* patch) {
  const auto& cfg = manifest_.config;
  const auto& tc = cfg.text;
  const int H = tc.hidden_size;
  const int q_dim = tc.num_attention_heads * tc.head_dim;
  const int kv_dim = tc.num_key_value_heads * tc.head_dim;
  const int L = tc.num_hidden_layers;
  const int last_layer = (stop_after_layer >= 0 && stop_after_layer < L) ? stop_after_layer : (L - 1);
  const auto& df_tids = cfg.dflash2.target_layer_ids;
  const int n_df_caps = static_cast<int>(df_tids.size());
  const bool a16 = opts_.target_act16;
  const std::size_t mt = static_cast<std::size_t>(max_chunk_);
  const bool live_taps_active = emit_live_taps && !suppress_taps_ && d_live_taps_ != nullptr;

  if (embed_in_graph) {
    kernels::embed_gather_f32_from_step(weights_.embed_tokens_gpu(), d_step_, d_x_, T,
                                        /*apply_weightless_rmsnorm=*/true, tc.rms_norm_eps, stream_);
  }

  // Optional Patchscopes / SelfIE or Jacobian JVP injection right after embedding (block_idx == -1)
  if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == -1 &&
      patch->tok_slot >= 0 && patch->tok_slot < T) {
    if (patch->additive) {
      kernels::patch_resid_additive_f32(d_x_, patch->d_unit_vec, patch->tok_slot, H,
                                        patch->scale, stream_);
    } else {
      kernels::patch_resid_rms_matched_f32(d_x_, patch->d_unit_vec, patch->tok_slot, H,
                                           patch->scale, patch->blend, stream_);
    }
  }

  auto make_vec = [&](int k) {
    kernels::VecKernelArgs a{};
    a.k = static_cast<std::uint32_t>(k);
    a.codes = act_.codes;
    a.codes_hi = act_.codes_hi;
    a.scale = act_.scale;
    a.gsum = act_.gsum;
    a.code_stride = static_cast<std::uint32_t>(act_.code_stride);
    a.gsum_stride = static_cast<std::uint32_t>(act_.gsum_stride);
    a.act16 = a16 ? 1u : 0u;
    a.eps = tc.rms_norm_eps;
    a.post_eps = tc.post_norm_eps;
    a.raw_seg = 1u;
    a.wide = d_vec_wide_;
    return a;
  };

  auto per_layer_steer_scale = [&](const SteeringSpec& sp) -> float {
    const int l0 = std::clamp(sp.layer_start, 0, L - 1);
    const int l1 = std::clamp(sp.layer_end, l0, L - 1);
    const int n_layers = std::max(1, l1 - l0 + 1);
    return sp.rms_distributed
               ? (sp.strength / std::sqrt(static_cast<float>(n_layers)))
               : (sp.strength / static_cast<float>(n_layers));
  };

  for (int il = 0; il <= last_layer + 1; ++il) {
    kernels::VecKernelArgs v = make_vec(H);
    std::vector<std::size_t> extra_steers;
    bool need_ablate = false;
    bool need_patch = false;

    if (il == 0) {
      v.res = d_x_;
    } else {
      const int prev_l = il - 1;
      const auto& pl = weights_.layers()[prev_l];
      v.res = d_f_;
      v.raw = d_y_dn_;
      v.raw_seg = static_cast<std::uint32_t>(pl.down_mma.split);
      v.raw_seg_stride = mt * static_cast<std::size_t>(pl.down_mma.rows);
      v.raw_stride = static_cast<std::uint32_t>(pl.down_mma.rows);
      v.post_gamma = pl.post_feedforward_layernorm;
      v.post_centered = 1u;
      v.x_out = d_x_;

      // Optional live Affect Lab / Xenobrane Sculpt additive steering on finished layer prev_l
      if (!suspend_steering_) {
        for (std::size_t si = 0; si < steering_specs_.size(); ++si) {
          const auto& sp = steering_specs_[si];
          if (d_steering_vecs_[si] && std::fabs(sp.strength) >= 1e-5f &&
              prev_l >= sp.layer_start && prev_l <= sp.layer_end) {
            if (v.steer_vec == nullptr) {
              v.steer_vec = d_steering_vecs_[si];
              v.steer_strength = per_layer_steer_scale(sp);
              v.steer_rms_dist = sp.rms_distributed ? 1u : 0u;
            } else {
              extra_steers.push_back(si);
            }
          }
        }
        need_ablate = (active_ablate_count_ > 0 &&
                       prev_l < static_cast<int>(ablate_layer_mask_.size()) &&
                       ablate_layer_mask_[static_cast<std::size_t>(prev_l)] != 0u);
      }

      need_patch = (patch != nullptr && patch->d_unit_vec != nullptr &&
                    patch->block_idx == prev_l &&
                    patch->tok_slot >= 0 && patch->tok_slot < T);

      // Optional DFlash2 5-layer tap capture (after layer prev_l)
      if (capture_dflash_ctx && d_taps_f32_) {
        for (int ci = 0; ci < n_df_caps; ++ci) {
          if (df_tids[ci] == prev_l) {
            v.tap_out = d_taps_f32_ + static_cast<std::size_t>(ci) * H;
            v.tap_stride = static_cast<std::uint32_t>(n_df_caps * H);
            break;
          }
        }
      }

      // Optional live multi-depth ITAP tap capture (last token as BF16)
      if (live_taps_active) {
        for (std::size_t ti = 0; ti < tap_layers_.size(); ++ti) {
          if (tap_layers_[ti] == prev_l) {
            v.live_tap_bf16 = d_live_taps_ + ti * H;
            break;
          }
        }
      }
    }

    const bool is_end = (il == last_layer + 1);
    if (is_end) {
      if (last_layer == L - 1 && head_mode != HeadMode::None) {
        // Final norm is STANDARD RMSNorm (x * w, NOT centered!)
        v.gamma = weights_.final_norm();
        v.pre_centered = 0u;
        v.h_out = d_hidden_f32_;
      } else {
        v.codes = nullptr;
      }
    } else {
      v.gamma = weights_.layers()[il].input_layernorm;
      v.pre_centered = 1u;
    }

    if (!extra_steers.empty() || need_ablate || need_patch) {
      // Split residual finish from post-edit taps + pre-norm + quant so extra steers,
      // directional ablation, and Patchscopes patch happen cleanly on d_x_ BEFORE taps & next norm!
      const __nv_bfloat16* saved_gamma = v.gamma;
      const std::uint32_t saved_pc = v.pre_centered;
      float* saved_hout = v.h_out;
      std::int8_t* saved_codes = v.codes;
      float* saved_tap_out = v.tap_out;
      const std::uint32_t saved_tap_stride = v.tap_stride;
      __nv_bfloat16* saved_live_tap = v.live_tap_bf16;
      v.gamma = nullptr;
      v.h_out = nullptr;
      v.codes = nullptr;
      v.tap_out = nullptr;
      v.live_tap_bf16 = nullptr;
      kernels::mask_vec_launch(v, T, stream_);

      if (need_patch) {
        if (patch->additive) {
          kernels::patch_resid_additive_f32(d_x_, patch->d_unit_vec, patch->tok_slot, H,
                                            patch->scale, stream_);
        } else {
          kernels::patch_resid_rms_matched_f32(d_x_, patch->d_unit_vec, patch->tok_slot, H,
                                               patch->scale, patch->blend, stream_);
        }
      }
      for (std::size_t si : extra_steers) {
        const auto& sp = steering_specs_[si];
        add_steer_f32_extra_kernel<<<static_cast<unsigned int>(T), 256, 32 * sizeof(float), stream_>>>(
            d_x_, d_steering_vecs_[si], H, per_layer_steer_scale(sp), sp.rms_distributed);
      }
      if (need_ablate) {
        kernels::ablate_resid_dirs_f32(
            d_x_, d_ablate_vecs_, d_ablate_betas_,
            ablate_layer_mask_[static_cast<std::size_t>(il - 1)],
            active_ablate_count_, T, H, stream_);
      }
      if (saved_gamma != nullptr || saved_codes != nullptr ||
          saved_tap_out != nullptr || saved_live_tap != nullptr) {
        kernels::VecKernelArgs v2 = make_vec(H);
        v2.res = d_x_;
        v2.gamma = saved_gamma;
        v2.pre_centered = saved_pc;
        v2.h_out = saved_hout;
        v2.codes = saved_codes;
        v2.tap_out = saved_tap_out;
        v2.tap_stride = saved_tap_stride;
        v2.live_tap_bf16 = saved_live_tap;
        kernels::mask_vec_launch(v2, T, stream_);
      }
    } else {
      kernels::mask_vec_launch(v, T, stream_);
    }

    // Optional offline Xenobrane / trajectory capture after layer (il - 1)
    if (il > 0 && tap_capture_layers && tap_out_bf16) {
      for (std::size_t ti = 0; ti < tap_capture_layers->size(); ++ti) {
        if ((*tap_capture_layers)[ti] == il - 1) {
          kernels::convert_f32_to_bf16(d_x_, d_h_, static_cast<std::size_t>(T) * H, stream_);
          auto& dst = (*tap_out_bf16)[ti];
          const std::size_t old_sz = dst.size();
          dst.resize(old_sz + static_cast<std::size_t>(T) * H);
          MASK_CUDA_CHECK(cudaMemcpyAsync(dst.data() + old_sz, d_h_,
                                          static_cast<std::size_t>(T) * H * 2,
                                          cudaMemcpyDeviceToHost, stream_));
        }
      }
    }

    if (is_end) break;

    const auto& l = weights_.layers()[il];
    const bool is_full = tc.layer_is_full[il];
    const auto kv = make_target_kv_view(il);

    // 1. Fused QKVG W4A8 MMA projection (4 -> 1 launch, CTA-local zero-scratch / dp4a / cp.async!)
    const std::size_t qkvg_seg_stride = mt * static_cast<std::size_t>(l.qkvg_mma.rows);
    kernels::w4a8_gemm(l.qkvg_mma, act_, 0, T, d_y_qkvg_, qkvg_seg_stride, a16, stream_);
    if (lora_ && lora_->valid_layer(il)) {
      lora_->apply_qkvg_from_act(il, act_, a16, T, d_y_qkvg_, l.qkvg_mma.rows,
                                 q_dim, kv_dim, stream_);
    }

    if (is_full && opts_.kv_mode == KvCacheMode::SELECTIVE_Q3) {
      const int gidx = cfg.global_kv_index[il];
      kernels::muse_extract_qkv_from_y(
          d_y_qkvg_, qkvg_seg_stride, l.qkvg_mma.split, l.qkvg_mma.rows,
          0, q_dim, q_dim + kv_dim,
          T, tc.num_attention_heads, tc.num_key_value_heads, tc.rms_norm_eps,
          d_sel_q_, d_sel_k_, d_sel_v_, stream_);
      global_selective_kv_[static_cast<std::size_t>(gidx)].append_and_attend(
          d_sel_q_, d_sel_k_, d_sel_v_, d_sel_out_, T, static_cast<int>(h_step_.pos0), stream_);
      kernels::muse_gate_quant_from_bf16(
          d_sel_out_, d_y_qkvg_, qkvg_seg_stride, l.qkvg_mma.split, l.qkvg_mma.rows,
          q_dim + 2 * kv_dim, &act_, a16, T, tc.num_attention_heads, stream_);
    } else {
      // 2. Weightless K-norm + optional NEOX RoPE + KV cache store (or tree node store!)
      kernels::muse_kv_store_from_y(
          d_step_, d_y_qkvg_, qkvg_seg_stride, l.qkvg_mma.split, l.qkvg_mma.rows,
          q_dim, q_dim + kv_dim, /*k_norm_w=*/nullptr, is_full ? nullptr : d_rope_freq_,
          kv, T, tc.num_key_value_heads, tc.rms_norm_eps,
          tree ? d_tree_ : nullptr, /*write_to_node_buf=*/false, stream_);

      // 2b. Optional one-shot Q4/FP8 -> BF16 global KV expansion for wide prefill (Opt #1)
      const bool expand_here = use_kv_expand && is_full && (kv.mode != KvCacheMode::BF16) &&
                               d_kv_expand_k_ != nullptr && d_kv_expand_v_ != nullptr;
      if (expand_here) {
        kernels::muse_kv_expand_to_bf16(
            kv, d_step_, kv_expand_total, T, tc.num_key_value_heads,
            d_kv_expand_k_, d_kv_expand_v_, stream_);
      }

      // 3. Multi-Query Shared-KV FlashAttention (M>=8) / 16:1 GQA FlashDecoding (M<=7)
      //    + Fused Sigmoid Output Gate + Fragment-Order INT8/INT16 Quant directly into `act_` (Opt #1 & #6)!
      kernels::AttnSplitKvArgs at{};
      at.step_dev = d_step_;
      at.y = d_y_qkvg_;
      at.y_seg_stride = qkvg_seg_stride;
      at.y_seg = l.qkvg_mma.split;
      at.y_stride = l.qkvg_mma.rows;
      at.q_off = 0;
      at.gate_off = q_dim + 2 * kv_dim;
      at.q_norm_w = nullptr;
      at.rope_freq = is_full ? nullptr : d_rope_freq_;
      at.rms_eps = tc.rms_norm_eps;
      at.qk_scale_factor = tc.qk_scale_factor;
      at.kv = kv;
      if (expand_here) {
        at.expanded_k_bf16 = d_kv_expand_k_;
        at.expanded_v_bf16 = d_kv_expand_v_;
      }
      at.part_buf = d_attn_part_;
      at.out_f32 = nullptr;
      at.quant_out = &act_;
      at.quant_act16 = a16;
      at.n_tok = T;
      at.n_q_heads = tc.num_attention_heads;
      at.n_kv_heads = tc.num_key_value_heads;
      at.sliding_window = is_full ? 0 : tc.sliding_window;
      at.causal = 1;
      at.tpc = 1;
      at.n_slice = is_full ? attn_n_slice : std::min(attn_n_slice, kTargetSwaAttnSlices);
      at.tree_dev = tree ? d_tree_ : nullptr;
      kernels::muse_attn_gqa16_splitkv(at, stream_);
    }

    // 4. O projection (input already quantized in `act_`!)
    kernels::w4a8_gemm(l.o_mma, act_, 0, T, d_y_o_, mt * static_cast<std::size_t>(l.o_mma.rows),
                       a16, stream_);
    if (lora_ && lora_->valid_layer(il)) {
      lora_->apply_o_from_act(il, act_, a16, T, d_y_o_, l.o_mma.rows, stream_);
    }

    // 5. Fused post_attention_layernorm + residual + pre_feedforward_layernorm + quant
    kernels::VecKernelArgs vf = make_vec(H);
    vf.res = d_x_;
    vf.raw = d_y_o_;
    vf.raw_seg = static_cast<std::uint32_t>(l.o_mma.split);
    vf.raw_seg_stride = mt * static_cast<std::size_t>(l.o_mma.rows);
    vf.raw_stride = static_cast<std::uint32_t>(l.o_mma.rows);
    vf.post_gamma = l.post_attention_layernorm;
    vf.post_centered = 1u;
    vf.x_out = d_f_;
    vf.gamma = l.pre_feedforward_layernorm;
    vf.pre_centered = 1u;
    if (!a16 && T <= 16 && d_ffn_gsum_ != nullptr) {
      vf.zero_gsum = d_ffn_gsum_;
      vf.zero_gsum_count = static_cast<std::uint32_t>(l.gu_mma.rows / 512);
      vf.zero_gsum_stride = static_cast<std::uint32_t>(act_.gsum_stride);
    }
    kernels::mask_vec_launch(vf, T, stream_);

    // 6. Fused Gate+Up -> SwiGLU -> INT8/INT16 Quant (128-SM 1-sync zero-DRAM coop!) -> Down
    kernels::ActQuantBufs ffn_act = act_;
    if (!a16 && T <= 16 && d_ffn_gsum_ != nullptr) {
      ffn_act.gsum = d_ffn_gsum_;
    }
    kernels::w4a8_gu_swiglu_quant(l.gu_mma, act_, 0, T, ffn_act,
                                  d_swiglu_peaks_, d_y_gu_, d_vec_wide_, a16, stream_);
    kernels::w4a8_gemm(l.down_mma, ffn_act, 0, T, d_y_dn_,
                       mt * static_cast<std::size_t>(l.down_mma.rows), a16, stream_);
  }

  // 7. LM Head: Fused Argmax epilogue (Opt #3, zero logit DRAM!) or full logits for stochastic/decisions
  if (head_mode != HeadMode::None && last_layer == L - 1) {
    const int off = (head_mode == HeadMode::Last) ? (T - 1) : 0;
    const int hn = (head_mode == HeadMode::Last) ? 1 : T;
    const auto& hm = weights_.lm_head_mma();
    if (want_argmax) {
      kernels::w4a8_lm_head_argmax(hm, act_, off, hn, tc.vocab_size,
                                   tc.output_multiplier, tc.final_logit_softcapping,
                                   d_head_pool_, d_step_, a16, stream_);
    } else {
      if (hn > max_head_tok_) {
        throw std::invalid_argument("MaskRuntime: full-logit head request exceeds max_head_tok_=" +
                                    std::to_string(max_head_tok_));
      }
      kernels::w4a8_gemm(hm, act_, off, hn, d_y_head_,
                         static_cast<std::size_t>(max_head_tok_) * hm.rows, a16, stream_);
      kernels::logit_scale_softcap_inplace(
          d_y_head_, static_cast<std::size_t>(hn) * tc.vocab_size,
          tc.output_multiplier, tc.final_logit_softcapping, stream_);
    }
  }
}

void MaskRuntime::forward_target_w4a8(
    const std::int32_t* tokens, int T, int pos0,
    const std::uint16_t* const* patch_embeds_per_pos,
    HeadMode head_mode, bool want_argmax, bool capture_dflash_ctx,
    std::int32_t* out_argmax_tok,
    int stop_after_layer,
    const std::vector<int>* tap_capture_layers,
    std::vector<std::vector<std::uint16_t>>* tap_out_bf16,
    bool emit_live_taps,
    const ResidualPatch* patch,
    bool skip_logit_d2h) {
  const auto& tc = manifest_.config.text;
  const int end_pos = pos0 + T;
  ensure_global_kv_capacity(static_cast<std::size_t>(end_pos));

  const bool use_kv_expand = (opts_.kv_mode != KvCacheMode::BF16) &&
                             (opts_.kv_mode != KvCacheMode::SELECTIVE_Q3) &&
                             (T >= 64) && (end_pos <= 32768);
  if (use_kv_expand) {
    ensure_kv_expand_buffers(static_cast<std::size_t>(end_pos));
  }
  const AttnBucket ab = select_attn_bucket(end_pos, T);

  h_step_.pos0 = static_cast<std::uint32_t>(pos0);
  h_step_.n_tok = static_cast<std::uint32_t>(T);
  bool embed_in_graph = false;
  prepare_w4a8_embeddings(tokens, T, patch_embeds_per_pos, /*apply_embed_norm=*/true,
                          embed_in_graph, d_x_, h_step_, d_step_);

  const bool live_taps = emit_live_taps && !suppress_taps_;
  const bool steering_live = !suspend_steering_ && (!steering_specs_.empty() || active_ablate_count_ > 0);
  const bool canonical_graph_shape =
      (T == 1 || T == manifest_.config.dflash2.block_size || T == max_chunk_);
  const bool can_graph = opts_.use_cuda_graphs && canonical_graph_shape &&
                         stop_after_layer < 0 && tap_capture_layers == nullptr &&
                         !steering_live && patch == nullptr;
  const std::uint64_t gkey =
      static_cast<std::uint64_t>(T) |
      (static_cast<std::uint64_t>(head_mode) << 16) |
      (static_cast<std::uint64_t>(ab.bucket_id) << 20) |
      (static_cast<std::uint64_t>(want_argmax ? 1 : 0) << 25) |
      (static_cast<std::uint64_t>(capture_dflash_ctx ? 1 : 0) << 26) |
      (static_cast<std::uint64_t>(embed_in_graph ? 1 : 0) << 27) |
      (static_cast<std::uint64_t>(use_kv_expand ? 1 : 0) << 28) |
      (static_cast<std::uint64_t>(live_taps ? 1 : 0) << 29);

  const int kv_expand_bound = use_kv_expand ? static_cast<int>(kv_expand_cap_) : 0;
  run_or_replay_graph(stream_, can_graph, target_graphs_, gkey, [&] {
    record_target_w4a8_ops(T, head_mode, /*tree=*/false, want_argmax, capture_dflash_ctx,
                           embed_in_graph, ab.global_slices, use_kv_expand, kv_expand_bound,
                           stop_after_layer, tap_capture_layers, tap_out_bf16, live_taps, patch);
  });

  seq_len_ = end_pos;

  if (head_mode != HeadMode::None && (stop_after_layer < 0 || stop_after_layer == tc.num_hidden_layers - 1)) {
    const int hn = (head_mode == HeadMode::Last) ? 1 : T;
    if (want_argmax) {
      MASK_CUDA_CHECK(cudaMemcpyAsync(h_step_.out_tok, d_step_->out_tok,
                                      static_cast<std::size_t>(hn) * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
      MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
      if (out_argmax_tok) {
        std::memcpy(out_argmax_tok, h_step_.out_tok, static_cast<std::size_t>(hn) * sizeof(std::int32_t));
      }
      return;
    } else if (!skip_logit_d2h) {
      const std::size_t need = static_cast<std::size_t>(hn) * tc.vocab_size;
      if (h_logits_.size() < need) h_logits_.resize(need);
      MASK_CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_y_head_, need * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
    } else {
      return;
    }
  }
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MaskRuntime::forward_target_tree_w4a8(
    const std::int32_t* tokens, const std::uint8_t* parent, int T,
    int pos0, std::int32_t* out_argmax_tok, bool emit_live_taps) {
  int max_depth = 0;
  h_tree_.depth[0] = 0;
  h_tree_.parent[0] = 0;
  h_tree_.anc[0][0] = 0;
  h_tree_.anc_mask[0] = 1ull;
  for (int i = 1; i < T; ++i) {
    const int p = parent[i];
    h_tree_.depth[i] = static_cast<std::uint8_t>(h_tree_.depth[p] + 1);
    h_tree_.parent[i] = static_cast<std::uint8_t>(p);
    std::memcpy(h_tree_.anc[i], h_tree_.anc[p], h_tree_.depth[i]);
    h_tree_.anc[i][h_tree_.depth[i]] = static_cast<std::uint8_t>(i);
    h_tree_.anc_mask[i] = h_tree_.anc_mask[p] | (1ull << i);
    if (h_tree_.depth[i] > max_depth) max_depth = h_tree_.depth[i];
  }
  const int end_pos = pos0 + max_depth + 1;
  ensure_global_kv_capacity(static_cast<std::size_t>(end_pos));
  const AttnBucket ab = select_attn_bucket(pos0 + T, T);

  h_step_.pos0 = static_cast<std::uint32_t>(pos0);
  h_step_.n_tok = static_cast<std::uint32_t>(T);
  bool embed_in_graph = false;
  prepare_w4a8_embeddings(tokens, T, nullptr, /*apply_embed_norm=*/true,
                          embed_in_graph, d_x_, h_step_, d_step_);
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_tree_, &h_tree_, sizeof(kernels::TreeState),
                                  cudaMemcpyHostToDevice, stream_));

  const bool steering_live = !suspend_steering_ && (!steering_specs_.empty() || active_ablate_count_ > 0);
  const bool can_graph = opts_.use_cuda_graphs && !steering_live;
  const std::uint64_t gkey =
      static_cast<std::uint64_t>(T) |
      (static_cast<std::uint64_t>(HeadMode::All) << 16) |
      (static_cast<std::uint64_t>(ab.bucket_id) << 20) |
      (1ULL << 24) |  // tree bit
      (1ULL << 25) |  // want_argmax
      (1ULL << 26) |  // capture_dflash_ctx
      (static_cast<std::uint64_t>(embed_in_graph ? 1 : 0) << 27) |
      (static_cast<std::uint64_t>(emit_live_taps ? 1 : 0) << 29);

  run_or_replay_graph(stream_, can_graph, target_graphs_, gkey, [&] {
    record_target_w4a8_ops(T, HeadMode::All, /*tree=*/true, /*want_argmax=*/true,
                           /*capture_dflash_ctx=*/true, embed_in_graph,
                           ab.global_slices, /*use_kv_expand=*/false, /*kv_expand_total=*/0,
                           -1, nullptr, nullptr, emit_live_taps);
  });

  MASK_CUDA_CHECK(cudaMemcpyAsync(h_step_.out_tok, d_step_->out_tok,
                                  static_cast<std::size_t>(T) * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost, stream_));
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  std::memcpy(out_argmax_tok, h_step_.out_tok, static_cast<std::size_t>(T) * sizeof(std::int32_t));
}

void MaskRuntime::commit_target_tree_w4a8(const std::uint32_t* keep, int n_keep) {
  const auto& cfg = manifest_.config;
  const auto& tc = cfg.text;
  h_tree_.n_keep = static_cast<std::uint32_t>(n_keep);
  std::memcpy(h_tree_.keep, keep, static_cast<std::size_t>(n_keep) * sizeof(std::uint32_t));
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_tree_, &h_tree_, offsetof(kernels::TreeState, depth),
                                  cudaMemcpyHostToDevice, stream_));

  const std::uint64_t gkey = 1ULL << 40;
  run_or_replay_graph(stream_, opts_.use_cuda_graphs, target_graphs_, gkey, [&] {
    if (d_tree_commit_descs_ != nullptr) {
      kernels::muse_tree_commit_kv_batch(d_step_, d_tree_, d_tree_commit_descs_,
                                         tc.num_hidden_layers, tc.num_key_value_heads, stream_);
    } else {
      for (int l = 0; l < tc.num_hidden_layers; ++l) {
        kernels::muse_tree_commit_kv(d_step_, d_tree_, make_target_kv_view(l),
                                     tc.num_key_value_heads, stream_);
      }
    }
    if (d_taps_f32_ != nullptr) {
      const int n_cap = static_cast<int>(cfg.dflash2.target_layer_ids.size());
      kernels::tree_compact_f32_rows(d_tree_, d_taps_f32_, n_cap * tc.hidden_size, stream_);
    }
  });
  seq_len_ += n_keep;
}

// ---------------------------------------------------------------------------------------------
// Opt #4: Single-Graph Full Speculative Round (ZERO Mid-Round CPU Syncs!)
//   1. spec_round_prepare_dflash_gpu -> sets df_ctx_step & df_blk_step from SpecRoundState
//   2. DFlash2 context FC + hidden_norm -> df_ctx_act_ (guarded by dynamic committed count)
//   3. 5-layer DFlash2 draft using joint_kv (loads kv_mma ONCE for ctx + noise!), fused attn
//      merge+quant, cooperative/paired SwiGLU, fused LM-head Top-16, selector lattice
//   4. dflash2_build_tree_gpu -> best-first 16-node Draft-Lattice Tree on GPU (< 5 us!)
//   5. 52-layer Target Tree Verify + Fused LM-Head Argmax
//   6. spec_round_verify_tree_gpu + 1-launch batched KV commit + tap compact + 160-byte D2H!
// ---------------------------------------------------------------------------------------------

void MaskRuntime::record_single_graph_spec_round(int attn_n_slice, bool emit_live_taps) {
  const auto& tc = manifest_.config.text;
  const auto& dc = manifest_.config.dflash2;
  const auto& dw = weights_.dflash2();
  const int H = dc.hidden_size;
  const int B = dc.block_size;        // 16
  const int num_slots = B - 1;        // 15
  const int n_cap = static_cast<int>(dc.target_layer_ids.size());
  const int df_kv_dim = dc.num_key_value_heads * dc.head_dim;
  const int n_groups = H / dc.conv_group_size;
  const int proj_dim = 2 * dc.conv_kernel_size * n_groups;
  const int df_tpc = 16 / (dc.num_attention_heads / dc.num_key_value_heads);  // 4
  const bool a16 = opts_.drafter_act16;
  const std::size_t bsz = static_cast<std::size_t>(B);
  const std::size_t mt = static_cast<std::size_t>(max_chunk_);

  const int tree_budget = (opts_.use_draft_tree && opts_.tree_nodes > 0)
                              ? std::min(opts_.tree_nodes, num_slots)
                              : 0;
  const int T_target = 1 + ((tree_budget > 0) ? tree_budget : num_slots);

  auto make_df_vec = [&](int k, const kernels::ActQuantBufs& dst_act) {
    kernels::VecKernelArgs a{};
    a.k = static_cast<std::uint32_t>(k);
    a.codes = dst_act.codes;
    a.codes_hi = a16 ? dst_act.codes_hi : nullptr;
    a.scale = dst_act.scale;
    a.gsum = dst_act.gsum;
    a.code_stride = static_cast<std::uint32_t>(dst_act.code_stride);
    a.gsum_stride = static_cast<std::uint32_t>(dst_act.gsum_stride);
    a.act16 = a16 ? 1u : 0u;
    a.eps = dc.rms_norm_eps;
    a.post_eps = dc.rms_norm_eps;
    a.raw_seg = 1u;
    a.wide = d_df_wide_;
    return a;
  };
  auto set_conv = [&](kernels::VecKernelArgs& a, const float* dyn,
                      const __nv_bfloat16* base, int side) {
    a.conv_dyn = dyn;
    a.conv_base = base;
    a.conv_kernel = static_cast<std::uint32_t>(dc.conv_kernel_size);
    a.conv_groups = static_cast<std::uint32_t>(n_groups);
    a.conv_gs = static_cast<std::uint32_t>(dc.conv_group_size);
    a.conv_side = static_cast<std::uint32_t>(side);
  };

  // 1. Prepare df_ctx_step & df_blk_step from SpecRoundState on GPU
  kernels::spec_round_prepare_dflash_gpu(d_round_state_, d_df_ctx_step_, d_df_step_, B, stream_);

  // 2. Project up to B committed target taps -> df_ctx_act_ (written via dynamic_ntok_guard below)
  {
    kernels::VecKernelArgs v = make_df_vec(n_cap * H, df_act_);
    v.res = d_taps_f32_;
    kernels::mask_vec_launch(v, B, stream_);
    kernels::w4a8_gemm(dw.fc_mma, df_act_, 0, B, d_df_y_fc_, mt * dw.fc_mma.rows, a16, stream_);

    kernels::VecKernelArgs g = make_df_vec(H, df_ctx_act_);
    g.raw = d_df_y_fc_;
    g.raw_seg = static_cast<std::uint32_t>(dw.fc_mma.split);
    g.raw_seg_stride = mt * dw.fc_mma.rows;
    g.raw_stride = static_cast<std::uint32_t>(dw.fc_mma.rows);
    g.gamma = dw.hidden_norm;
    g.pre_centered = 0u;
    kernels::mask_vec_launch(g, B, stream_);
  }

  // 3. DFlash2 active block embedding gather (GPU or UVA-mapped) + initial input_layernorm
  kernels::embed_gather_f32_from_step(weights_.embed_tokens_gpu(), d_df_step_, d_df_x_, B,
                                      /*apply_weightless_rmsnorm=*/false, dc.rms_norm_eps, stream_);
  {
    kernels::VecKernelArgs h0 = make_df_vec(H, df_act_);
    h0.codes = nullptr;
    h0.res = d_df_x_;
    h0.gamma = dw.layers[0].input_layernorm;
    h0.pre_centered = 0u;
    h0.h_out = d_df_hbuf_a_;
    kernels::mask_vec_launch(h0, B, stream_);
  }

  // 4. 5-layer DFlash2 forward with Joint-KV shared context+noise weight reads!
  for (int l = 0; l < dc.num_hidden_layers; ++l) {
    const auto& dl = dw.layers[l];

    kernels::dflash2_gemv_bf16(
        static_cast<const __nv_bfloat16*>(dl.attn_conv_proj.weight),
        d_df_hbuf_a_, d_df_dyn_a_, proj_dim, H, B, stream_);
    kernels::VecKernelArgs ci = make_df_vec(H, df_act_);
    ci.raw = d_df_hbuf_a_;
    ci.raw_stride = static_cast<std::uint32_t>(H);
    set_conv(ci, d_df_dyn_a_, dl.attn_conv_base, 0);
    kernels::mask_vec_launch(ci, B, stream_);

    // Q projection + Joint K/V projection (loads kv_mma tiles ONCE for BOTH ctx and noise!)
    const std::size_t q_seg_stride = bsz * static_cast<std::size_t>(dl.q_mma.rows);
    kernels::w4a8_gemm(dl.q_mma, df_act_, 0, B, d_df_y_q_, q_seg_stride, a16, stream_);
    kernels::w4a8_gemm_joint_kv(dl.kv_mma, df_ctx_act_, B, df_act_, B,
                                d_df_y_ctx_kv_, d_df_y_blk_kv_, a16, stream_);

    kernels::KvLayerView df_kv{};
    df_kv.mode = KvCacheMode::BF16;
    df_kv.is_sliding = true;
    df_kv.capacity = dc.sliding_window;
    df_kv.k_buf = df_k_cache_[l];
    df_kv.v_buf = df_v_cache_[l];
    df_kv.node_k = d_df_blk_k_;
    df_kv.node_v = d_df_blk_v_;

    // Store committed context K/V (guarded by d_df_ctx_step_->n_tok == rs->committed)
    kernels::muse_kv_store_from_y(
        d_df_ctx_step_, d_df_y_ctx_kv_, bsz * static_cast<std::size_t>(dl.kv_mma.rows),
        1, dl.kv_mma.rows, 0, df_kv_dim, dl.k_norm, d_df_rope_freq_,
        df_kv, B, dc.num_key_value_heads, dc.rms_norm_eps,
        nullptr, /*write_to_node_buf=*/false, stream_, /*dynamic_ntok_guard=*/true);

    // Store active draft block K/V into node buffer
    kernels::muse_kv_store_from_y(
        d_df_step_, d_df_y_blk_kv_, bsz * static_cast<std::size_t>(dl.kv_mma.rows),
        1, dl.kv_mma.rows, 0, df_kv_dim, dl.k_norm, d_df_rope_freq_,
        df_kv, B, dc.num_key_value_heads, dc.rms_norm_eps,
        nullptr, /*write_to_node_buf=*/true, stream_, /*dynamic_ntok_guard=*/false);

    // Bidirectional 4:1 GQA Multi-Query Attention + fused quant directly into df_act_!
    kernels::AttnSplitKvArgs at{};
    at.step_dev = d_df_step_;
    at.y = d_df_y_q_;
    at.y_seg_stride = q_seg_stride;
    at.y_seg = dl.q_mma.split;
    at.y_stride = dl.q_mma.rows;
    at.q_off = 0;
    at.gate_off = -1;
    at.q_norm_w = dl.q_norm;
    at.rope_freq = d_df_rope_freq_;
    at.rms_eps = dc.rms_norm_eps;
    at.qk_scale_factor = 1.0f;
    at.kv = df_kv;
    at.part_buf = d_df_attn_part_;
    at.out_f32 = nullptr;
    at.quant_out = &df_act_;
    at.quant_act16 = a16;
    at.n_tok = B;
    at.n_q_heads = dc.num_attention_heads;
    at.n_kv_heads = dc.num_key_value_heads;
    at.sliding_window = dc.sliding_window;
    at.causal = 0;
    at.tpc = df_tpc;
    at.n_slice = std::min(attn_n_slice, kDFlashAttnSlices);
    at.use_node_block_kv = true;
    kernels::muse_attn_gqa16_splitkv(at, stream_);

    kernels::w4a8_gemm(dl.o_mma, df_act_, 0, B, d_df_y_o_, bsz * dl.o_mma.rows, a16, stream_);

    kernels::VecKernelArgs co = make_df_vec(H, df_act_);
    co.codes = nullptr;
    co.res = d_df_x_;
    co.raw = d_df_y_o_;
    co.raw_seg = static_cast<std::uint32_t>(dl.o_mma.split);
    co.raw_seg_stride = bsz * dl.o_mma.rows;
    co.raw_stride = static_cast<std::uint32_t>(dl.o_mma.rows);
    set_conv(co, d_df_dyn_a_, dl.attn_conv_base, 1);
    co.x_out = d_df_f_;
    co.gamma = dl.post_attention_layernorm;
    co.pre_centered = 0u;
    co.h_out = d_df_hbuf_b_;
    kernels::mask_vec_launch(co, B, stream_);

    kernels::dflash2_gemv_bf16(
        static_cast<const __nv_bfloat16*>(dl.mlp_conv_proj.weight),
        d_df_hbuf_b_, d_df_dyn_f_, proj_dim, H, B, stream_);
    kernels::VecKernelArgs fi = make_df_vec(H, df_act_);
    fi.raw = d_df_hbuf_b_;
    fi.raw_stride = static_cast<std::uint32_t>(H);
    set_conv(fi, d_df_dyn_f_, dl.mlp_conv_base, 0);
    if (!a16 && d_ffn_gsum_ != nullptr) {
      fi.zero_gsum = d_ffn_gsum_;
      fi.zero_gsum_count = static_cast<std::uint32_t>(dl.gu_mma.rows / 512);
      fi.zero_gsum_stride = static_cast<std::uint32_t>(df_act_.gsum_stride);
    }
    kernels::mask_vec_launch(fi, B, stream_);

    kernels::ActQuantBufs df_ffn_act = df_act_;
    if (!a16 && d_ffn_gsum_ != nullptr) df_ffn_act.gsum = d_ffn_gsum_;
    kernels::w4a8_gu_swiglu_quant(dl.gu_mma, df_act_, 0, B, df_ffn_act,
                                  d_swiglu_peaks_, d_df_y_gu_, d_df_wide_, a16, stream_);
    kernels::w4a8_gemm(dl.down_mma, df_ffn_act, 0, B, d_df_y_dn_, bsz * dl.down_mma.rows, a16, stream_);

    const bool is_last = (l + 1 == dc.num_hidden_layers);
    kernels::VecKernelArgs fo = make_df_vec(H, df_act_);
    fo.res = d_df_f_;
    fo.raw = d_df_y_dn_;
    fo.raw_seg = static_cast<std::uint32_t>(dl.down_mma.split);
    fo.raw_seg_stride = bsz * dl.down_mma.rows;
    fo.raw_stride = static_cast<std::uint32_t>(dl.down_mma.rows);
    set_conv(fo, d_df_dyn_f_, dl.mlp_conv_base, 1);
    fo.x_out = d_df_x_;
    fo.pre_centered = 0u;
    if (is_last) {
      fo.gamma = dw.final_norm;
      fo.h_out = d_df_hidden_;
    } else {
      fo.codes = nullptr;
      fo.gamma = dw.layers[l + 1].input_layernorm;
      fo.h_out = d_df_hbuf_a_;
    }
    kernels::mask_vec_launch(fo, B, stream_);
  }

  // 5. Fused LM-Head Top-16 (zero 12 MiB logit round-trip!) + Selector Lattice + GPU Tree Builder
  kernels::w4a8_lm_head_top16(weights_.lm_head_mma(), df_act_, 1, num_slots, dc.vocab_size,
                              1.0f, 0.0f, d_head_pool_, d_df_cand_ids_, d_df_unary_, a16, stream_);
  kernels::dflash2_gemv_bf16(
      static_cast<const __nv_bfloat16*>(dw.selector_hidden_proj.weight),
      d_df_hidden_ + H, d_df_gate_f32_, dc.selector_rank, H, num_slots, stream_);
  kernels::dflash2_score_lattice_from_step(
      d_df_step_, dw.pred_codebook, dw.succ_codebook, d_df_gate_f32_,
      d_df_cand_ids_, d_df_unary_, num_slots, dc.selector_top_k, dc.selector_rank,
      d_df_lattice_, stream_);
  kernels::dflash2_build_tree_gpu(
      d_round_state_, d_df_cand_ids_, d_df_lattice_, num_slots, dc.selector_top_k,
      d_step_, d_tree_, stream_);

  // 6. 52-layer Target Tree Verify + Fused LM-Head Argmax
  record_target_w4a8_ops(T_target, HeadMode::All, /*tree=*/true, /*want_argmax=*/true,
                         /*capture_dflash_ctx=*/true, /*embed_in_graph=*/true,
                         attn_n_slice, /*use_kv_expand=*/false, /*kv_expand_total=*/0,
                         -1, nullptr, nullptr, emit_live_taps);

  // 7. GPU Tree Verify + 1-launch Batched 52-layer KV Commit + Tap Compaction + 160-byte D2H!
  kernels::spec_round_verify_tree_gpu(d_round_state_, d_step_, d_tree_, stream_);
  if (d_tree_commit_descs_ != nullptr) {
    kernels::muse_tree_commit_kv_batch(d_step_, d_tree_, d_tree_commit_descs_,
                                       tc.num_hidden_layers, tc.num_key_value_heads, stream_);
  } else {
    for (int l = 0; l < tc.num_hidden_layers; ++l) {
      kernels::muse_tree_commit_kv(d_step_, d_tree_, make_target_kv_view(l),
                                   tc.num_key_value_heads, stream_);
    }
  }
  kernels::tree_compact_f32_rows(d_tree_, d_taps_f32_, n_cap * tc.hidden_size, stream_);
  MASK_CUDA_CHECK(cudaMemcpyAsync(h_round_state_, d_round_state_, sizeof(kernels::SpecRoundState),
                                  cudaMemcpyDeviceToHost, stream_));
}

void MaskRuntime::launch_single_graph_spec_round(int ctx_bucket, bool emit_live_taps) {
  const int num_slots = manifest_.config.dflash2.block_size - 1;
  const int tree_budget = (opts_.use_draft_tree && opts_.tree_nodes > 0)
                              ? std::min(opts_.tree_nodes, num_slots)
                              : 0;
  const int T_target = 1 + ((tree_budget > 0) ? tree_budget : num_slots);
  static constexpr int kBucketSlices[5] = {2, 4, 8, 16, 32};
  const int b = std::clamp(ctx_bucket, 0, 4);
  const int attn_n_slice = kBucketSlices[b];

  const std::uint64_t gkey =
      static_cast<std::uint64_t>(b) | (static_cast<std::uint64_t>(T_target) << 8) |
      (static_cast<std::uint64_t>(emit_live_taps ? 1 : 0) << 16);
  run_or_replay_graph(stream_, opts_.use_cuda_graphs, round_graphs_, gkey, [&] {
    record_single_graph_spec_round(attn_n_slice, emit_live_taps);
  });
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// ---------------------------------------------------------------------------------------------
// Legacy BF16 Path (NVFP4 / BF16 checkpoints)
// ---------------------------------------------------------------------------------------------

void MaskRuntime::build_input_embeddings(const std::int32_t* tokens, int T,
                                         const std::uint16_t* const* patch_embeds_per_pos,
                                         __nv_bfloat16* out_dev, bool apply_embed_norm) {
  const int H = manifest_.config.text.hidden_size;
  const float eps = manifest_.config.text.rms_norm_eps;
  if (weights_.embed_on_cpu()) {
    for (int t = 0; t < T; ++t) {
      __nv_bfloat16* dst = h_embed_staging_.data() + static_cast<std::size_t>(t) * H;
      if (patch_embeds_per_pos && patch_embeds_per_pos[t]) {
        std::memcpy(dst, patch_embeds_per_pos[t], static_cast<std::size_t>(H) * 2);
      } else {
        kernels::embed_gather_host_row(weights_.embed_tokens(), tokens[t], dst, apply_embed_norm, eps);
      }
    }
    MASK_CUDA_CHECK(cudaMemcpyAsync(out_dev, h_embed_staging_.data(),
                                    static_cast<std::size_t>(T) * H * 2,
                                    cudaMemcpyHostToDevice, stream_));
  } else {
    MASK_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tokens, static_cast<std::size_t>(T) * 4,
                                    cudaMemcpyHostToDevice, stream_));
    kernels::embed_gather_gpu(weights_.embed_tokens(), d_tok_ids_, out_dev, T, apply_embed_norm, eps, stream_);
    if (patch_embeds_per_pos) {
      for (int t = 0; t < T; ++t) {
        if (patch_embeds_per_pos[t]) {
          MASK_CUDA_CHECK(cudaMemcpyAsync(out_dev + static_cast<std::size_t>(t) * H,
                                          patch_embeds_per_pos[t], static_cast<std::size_t>(H) * 2,
                                          cudaMemcpyHostToDevice, stream_));
        }
      }
    }
  }
}

void MaskRuntime::forward_target_legacy(
    const __nv_bfloat16* inputs_dev, int T, int pos0,
    bool compute_logits, int logit_offset,
    bool capture_dflash_ctx,
    int stop_after_layer,
    const std::vector<int>* tap_capture_layers,
    std::vector<std::vector<std::uint16_t>>* tap_out_bf16,
    bool emit_live_taps,
    const ResidualPatch* patch) {
  const auto& cfg = manifest_.config;
  const auto& tc = cfg.text;
  const int H = tc.hidden_size;
  const int FFN = tc.intermediate_size;
  const int q_dim = tc.num_attention_heads * tc.head_dim;
  const int L = tc.num_hidden_layers;
  const int last_layer = (stop_after_layer >= 0 && stop_after_layer < L) ? stop_after_layer : (L - 1);
  const bool live_taps_active = emit_live_taps && !suppress_taps_ && d_live_taps_ != nullptr;

  ensure_global_kv_capacity(static_cast<std::size_t>(pos0 + T));
  if (inputs_dev != d_h_) {
    MASK_CUDA_CHECK(cudaMemcpyAsync(d_h_, inputs_dev, static_cast<std::size_t>(T) * H * 2,
                                    cudaMemcpyDeviceToDevice, stream_));
  }
  if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == -1 &&
      patch->tok_slot >= 0 && patch->tok_slot < T) {
    if (patch->additive) {
      kernels::patch_resid_additive_bf16(d_h_, patch->d_unit_vec, patch->tok_slot, H,
                                         patch->scale, stream_);
    } else {
      kernels::patch_resid_rms_matched_bf16(d_h_, patch->d_unit_vec, patch->tok_slot, H,
                                            patch->scale, patch->blend, stream_);
    }
  }

  const auto& df_tids = cfg.dflash2.target_layer_ids;
  const int n_df_caps = static_cast<int>(df_tids.size());

  for (int l = 0; l <= last_layer; ++l) {
    const auto& lw = weights_.layers()[l];

    kernels::rmsnorm_centered(d_h_, lw.input_layernorm, d_norm_, T, H, tc.rms_norm_eps, stream_);
    if (opts_.int8_act_sim) kernels::quant_dequant_int8_per_token(d_norm_, T, H, stream_);

    kernels::linear_forward(cublas_, lw.q_proj, d_norm_, d_q_, T, &qws_, stream_);
    kernels::linear_forward(cublas_, lw.k_proj, d_norm_, d_k_, T, &qws_, stream_);
    kernels::linear_forward(cublas_, lw.v_proj, d_norm_, d_v_, T, &qws_, stream_);
    kernels::linear_forward(cublas_, lw.gate_proj, d_norm_, d_attn_gate_, T, &qws_, stream_);
    if (lora_ && lora_->valid_layer(l)) {
      const auto& ll = lora_->layer(l);
      lora_->apply_pair_bf16(ll.q_proj, d_norm_, T, d_q_, stream_);
      lora_->apply_pair_bf16(ll.k_proj, d_norm_, T, d_k_, stream_);
      lora_->apply_pair_bf16(ll.v_proj, d_norm_, T, d_v_, stream_);
      lora_->apply_pair_bf16(ll.gate_proj, d_norm_, T, d_attn_gate_, stream_);
    }

    if (tc.layer_is_full[l] && opts_.kv_mode == KvCacheMode::SELECTIVE_Q3) {
      const int gidx = cfg.global_kv_index[l];
      kernels::muse_qk_norm_inplace_bf16(
          d_q_, d_k_, T, tc.num_attention_heads, tc.num_key_value_heads, tc.rms_norm_eps, stream_);
      global_selective_kv_[static_cast<std::size_t>(gidx)].append_and_attend(
          d_q_, d_k_, d_v_, d_attn_out_, T, pos0, stream_);
    } else {
      const auto kv = make_target_kv_view(l);
      kernels::muse_qk_norm_rope_store_kv(
          d_q_, d_k_, d_v_, kv, T, pos0, tc.num_attention_heads, tc.num_key_value_heads,
          tc.head_dim, tc.rms_norm_eps, tc.qk_scale_factor, tc.layer_rope_theta[l], stream_);
      kernels::muse_attention_forward(
          d_q_, kv, d_attn_out_, T, pos0, tc.num_attention_heads, tc.num_key_value_heads,
          tc.head_dim, tc.sliding_window, stream_);
    }

    kernels::sigmoid_gate_mul_inplace(d_attn_out_, d_attn_gate_, static_cast<std::size_t>(T) * q_dim, stream_);
    if (opts_.int8_act_sim) kernels::quant_dequant_int8_per_token(d_attn_out_, T, q_dim, stream_);
    kernels::linear_forward(cublas_, lw.o_proj, d_attn_out_, d_delta_, T, &qws_, stream_);
    if (lora_ && lora_->valid_layer(l)) {
      lora_->apply_pair_bf16(lora_->layer(l).o_proj, d_attn_out_, T, d_delta_, stream_);
    }
    kernels::post_norm_residual_add(d_h_, d_delta_, lw.post_attention_layernorm, T, H, tc.post_norm_eps, stream_);

    kernels::rmsnorm_centered(d_h_, lw.pre_feedforward_layernorm, d_norm_, T, H, tc.rms_norm_eps, stream_);
    if (opts_.int8_act_sim) kernels::quant_dequant_int8_per_token(d_norm_, T, H, stream_);
    kernels::linear_forward(cublas_, lw.mlp_gate_proj, d_norm_, d_mlp_gate_, T, &qws_, stream_);
    kernels::linear_forward(cublas_, lw.mlp_up_proj, d_norm_, d_mlp_up_, T, &qws_, stream_);
    kernels::swiglu_mul(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, static_cast<std::size_t>(T) * FFN, stream_);
    if (opts_.int8_act_sim) kernels::quant_dequant_int8_per_token(d_mlp_gate_, T, FFN, stream_);
    kernels::linear_forward(cublas_, lw.mlp_down_proj, d_mlp_gate_, d_delta_, T, &qws_, stream_);
    kernels::post_norm_residual_add(d_h_, d_delta_, lw.post_feedforward_layernorm, T, H, tc.post_norm_eps, stream_);

    if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == l &&
        patch->tok_slot >= 0 && patch->tok_slot < T) {
      if (patch->additive) {
        kernels::patch_resid_additive_bf16(d_h_, patch->d_unit_vec, patch->tok_slot, H,
                                           patch->scale, stream_);
      } else {
        kernels::patch_resid_rms_matched_bf16(d_h_, patch->d_unit_vec, patch->tok_slot, H,
                                              patch->scale, patch->blend, stream_);
      }
    }

    if (!suspend_steering_) {
      for (std::size_t si = 0; si < steering_specs_.size(); ++si) {
        const auto& sp = steering_specs_[si];
        if (d_steering_vecs_[si] && std::fabs(sp.strength) >= 1e-5f &&
            l >= sp.layer_start && l <= sp.layer_end) {
          const int l0 = std::clamp(sp.layer_start, 0, L - 1);
          const int l1 = std::clamp(sp.layer_end, l0, L - 1);
          const int n_layers = std::max(1, l1 - l0 + 1);
          const float eff_str = sp.rms_distributed
                                    ? (sp.strength / std::sqrt(static_cast<float>(n_layers)))
                                    : (sp.strength / static_cast<float>(n_layers));
          kernels::steering_add_inplace(d_h_, d_steering_vecs_[si], T, H, eff_str,
                                        sp.rms_distributed, stream_);
        }
      }
      if (active_ablate_count_ > 0 && l < static_cast<int>(ablate_layer_mask_.size()) &&
          ablate_layer_mask_[static_cast<std::size_t>(l)] != 0u) {
        kernels::ablate_resid_dirs_bf16(
            d_h_, d_ablate_vecs_, d_ablate_betas_,
            ablate_layer_mask_[static_cast<std::size_t>(l)],
            active_ablate_count_, T, H, stream_);
      }
    }

    if (capture_dflash_ctx && d_df_capture_) {
      for (int ci = 0; ci < n_df_caps; ++ci) {
        if (df_tids[ci] == l) {
          MASK_CUDA_CHECK(cudaMemcpy2DAsync(
              d_df_capture_ + static_cast<std::size_t>(ci) * H,
              static_cast<std::size_t>(n_df_caps) * H * 2,
              d_h_, static_cast<std::size_t>(H) * 2,
              static_cast<std::size_t>(H) * 2, static_cast<std::size_t>(T),
              cudaMemcpyDeviceToDevice, stream_));
        }
      }
    }

    if (live_taps_active) {
      for (std::size_t ti = 0; ti < tap_layers_.size(); ++ti) {
        if (tap_layers_[ti] == l) {
          MASK_CUDA_CHECK(cudaMemcpyAsync(
              d_live_taps_ + ti * H, d_h_ + static_cast<std::size_t>(T - 1) * H,
              static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice, stream_));
        }
      }
    }

    if (tap_capture_layers && tap_out_bf16) {
      for (std::size_t ti = 0; ti < tap_capture_layers->size(); ++ti) {
        if ((*tap_capture_layers)[ti] == l) {
          auto& dst = (*tap_out_bf16)[ti];
          const std::size_t old_sz = dst.size();
          dst.resize(old_sz + static_cast<std::size_t>(T) * H);
          MASK_CUDA_CHECK(cudaMemcpyAsync(dst.data() + old_sz, d_h_,
                                          static_cast<std::size_t>(T) * H * 2,
                                          cudaMemcpyDeviceToHost, stream_));
        }
      }
    }
  }

  seq_len_ = pos0 + T;

  if (compute_logits && last_layer == L - 1) {
    const int n_rows = T - logit_offset;
    const __nv_bfloat16* h_slice = d_h_ + static_cast<std::size_t>(logit_offset) * H;
    kernels::rmsnorm_standard(h_slice, weights_.final_norm(), d_norm_, n_rows, H, tc.rms_norm_eps, stream_);
    if (opts_.int8_act_sim) kernels::quant_dequant_int8_per_token(d_norm_, n_rows, H, stream_);
    kernels::linear_forward_f32(cublas_, weights_.lm_head(), d_norm_, d_logits_, n_rows, &qws_, stream_);
    kernels::logit_scale_softcap_inplace(d_logits_, static_cast<std::size_t>(n_rows) * tc.vocab_size,
                                         tc.output_multiplier, tc.final_logit_softcapping, stream_);
    MASK_CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_,
                                    static_cast<std::size_t>(n_rows) * tc.vocab_size * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_));
  }
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MaskRuntime::forward_target_tokens(
    const std::int32_t* tokens, int T, int pos0,
    const std::uint16_t* const* patch_embeds_per_pos,
    bool compute_logits, int logit_offset,
    bool capture_dflash_ctx,
    int stop_after_layer,
    const std::vector<int>* tap_capture_layers,
    std::vector<std::vector<std::uint16_t>>* tap_out_bf16,
    bool emit_live_taps,
    const ResidualPatch* patch) {
  if (weights_.w4a8_packed()) {
    HeadMode hm = HeadMode::None;
    if (compute_logits) hm = (logit_offset == T - 1) ? HeadMode::Last : HeadMode::All;
    forward_target_w4a8(tokens, T, pos0, patch_embeds_per_pos, hm, /*want_argmax=*/false,
                        capture_dflash_ctx, nullptr, stop_after_layer, tap_capture_layers,
                        tap_out_bf16, emit_live_taps, patch);
  } else {
    build_input_embeddings(tokens, T, patch_embeds_per_pos, d_h_, /*apply_embed_norm=*/true);
    forward_target_legacy(d_h_, T, pos0, compute_logits, logit_offset, capture_dflash_ctx,
                          stop_after_layer, tap_capture_layers, tap_out_bf16, emit_live_taps, patch);
  }
}

// ---------------------------------------------------------------------------------------------
// DFlash2 Inject & Draft (W4A16/W4A8 CUDA-Graphed Fast Path + Legacy Fallback)
// ---------------------------------------------------------------------------------------------

void MaskRuntime::dflash2_inject_context(int T, int pos0) {
  if (!weights_.dflash2().loaded || T <= 0) return;
  const auto& dw = weights_.dflash2();
  const auto& dc = manifest_.config.dflash2;
  const int H = dc.hidden_size;

  if (dw.w4a8_packed) {
    const int n_cap = static_cast<int>(dc.target_layer_ids.size());
    const int df_kv_dim = dc.num_key_value_heads * dc.head_dim;
    const std::size_t mt = static_cast<std::size_t>(max_chunk_);
    const bool a16 = opts_.drafter_act16;

    h_df_step_.pos0 = static_cast<std::uint32_t>(pos0);
    h_df_step_.n_tok = static_cast<std::uint32_t>(T);
    MASK_CUDA_CHECK(cudaMemcpyAsync(d_df_step_, &h_df_step_, 2 * sizeof(std::uint32_t),
                                    cudaMemcpyHostToDevice, stream_));

    auto make_df_vec = [&](int k) {
      kernels::VecKernelArgs a{};
      a.k = static_cast<std::uint32_t>(k);
      a.codes = df_act_.codes;
      a.codes_hi = df_act_.codes_hi;
      a.scale = df_act_.scale;
      a.gsum = df_act_.gsum;
      a.code_stride = static_cast<std::uint32_t>(df_act_.code_stride);
      a.gsum_stride = static_cast<std::uint32_t>(df_act_.gsum_stride);
      a.act16 = a16 ? 1u : 0u;
      a.eps = dc.rms_norm_eps;
      a.post_eps = dc.rms_norm_eps;
      a.raw_seg = 1u;
      a.wide = d_df_wide_;
      return a;
    };

    const bool can_df_graph =
        opts_.use_cuda_graphs && (T == 1 || T == dc.block_size || T == max_chunk_);
    const std::uint64_t gkey = static_cast<std::uint64_t>(T);
    run_or_replay_graph(stream_, can_df_graph, dflash_graphs_, gkey, [&] {
      kernels::VecKernelArgs v = make_df_vec(n_cap * H);
      v.res = d_taps_f32_;
      kernels::mask_vec_launch(v, T, stream_);
      kernels::w4a8_gemm(dw.fc_mma, df_act_, 0, T, d_df_y_fc_, mt * dw.fc_mma.rows, a16, stream_);

      kernels::VecKernelArgs g = make_df_vec(H);
      g.raw = d_df_y_fc_;
      g.raw_seg = static_cast<std::uint32_t>(dw.fc_mma.split);
      g.raw_seg_stride = mt * dw.fc_mma.rows;
      g.raw_stride = static_cast<std::uint32_t>(dw.fc_mma.rows);
      g.gamma = dw.hidden_norm;
      g.pre_centered = 0u;
      kernels::mask_vec_launch(g, T, stream_);

      // Opt #7: Reuse per-layer stacked kv_mma (eliminates duplicate 34 MiB kv_all_mma!)
      for (int l = 0; l < dc.num_hidden_layers; ++l) {
        const auto& dl = dw.layers[l];
        const std::size_t kv_seg_stride = mt * static_cast<std::size_t>(dl.kv_mma.rows);
        kernels::w4a8_gemm(dl.kv_mma, df_act_, 0, T, d_df_y_ctx_kv_, kv_seg_stride, a16, stream_);

        kernels::KvLayerView df_kv{};
        df_kv.mode = KvCacheMode::BF16;
        df_kv.is_sliding = true;
        df_kv.capacity = dc.sliding_window;
        df_kv.k_buf = df_k_cache_[l];
        df_kv.v_buf = df_v_cache_[l];
        kernels::muse_kv_store_from_y(
            d_df_step_, d_df_y_ctx_kv_, kv_seg_stride, dl.kv_mma.split, dl.kv_mma.rows,
            0, df_kv_dim, dl.k_norm, d_df_rope_freq_, df_kv, T, dc.num_key_value_heads,
            dc.rms_norm_eps, nullptr, /*write_to_node_buf=*/false, stream_);
      }
    });
    return;
  }

  // Legacy path
  kernels::linear_forward(cublas_, dw.fc, d_df_capture_, d_df_ctx_, T, &qws_, stream_);
  kernels::rmsnorm_standard(d_df_ctx_, dw.hidden_norm, d_df_ctx_, T, H, dc.rms_norm_eps, stream_);
  for (int l = 0; l < dc.num_hidden_layers; ++l) {
    const auto& dl = dw.layers[l];
    kernels::linear_forward(cublas_, dl.k_proj, d_df_ctx_, d_k_, T, &qws_, stream_);
    kernels::linear_forward(cublas_, dl.v_proj, d_df_ctx_, d_v_, T, &qws_, stream_);
    kernels::dflash2_store_ctx_kv(d_k_, d_v_, dl.k_norm, df_k_cache_[l], df_v_cache_[l],
                                  T, pos0, dc.num_key_value_heads, dc.sliding_window,
                                  dc.rms_norm_eps, dc.rope_theta, stream_);
  }
}

kernels::DFlash2WalkResult MaskRuntime::dflash2_draft_block(
    std::int32_t anchor_token, int pos0, float temperature, bool greedy, std::mt19937_64& rng) {
  const auto& dw = weights_.dflash2();
  const auto& dc = manifest_.config.dflash2;
  const int B = dc.block_size;        // 16
  const int num_slots = B - 1;        // 15
  const int H = dc.hidden_size;       // 6656
  const int FFN = dc.intermediate_size;

  std::vector<std::int32_t> blk_tokens(B, dc.mask_token_id);
  blk_tokens[0] = anchor_token;

  if (dw.w4a8_packed) {
    const int df_kv_dim = dc.num_key_value_heads * dc.head_dim;
    const int n_groups = H / dc.conv_group_size;
    const int proj_dim = 2 * dc.conv_kernel_size * n_groups;
    const int df_tpc = 16 / (dc.num_attention_heads / dc.num_key_value_heads);  // 4
    const bool a16 = opts_.drafter_act16;
    const std::size_t bsz = static_cast<std::size_t>(B);

    h_df_step_.pos0 = static_cast<std::uint32_t>(pos0);
    h_df_step_.n_tok = static_cast<std::uint32_t>(B);
    bool embed_in_graph = false;
    prepare_w4a8_embeddings(blk_tokens.data(), B, nullptr, /*apply_embed_norm=*/false,
                            embed_in_graph, d_df_x_, h_df_step_, d_df_step_);

    auto make_df_vec = [&](int k) {
      kernels::VecKernelArgs a{};
      a.k = static_cast<std::uint32_t>(k);
      a.codes = df_act_.codes;
      a.codes_hi = df_act_.codes_hi;
      a.scale = df_act_.scale;
      a.gsum = df_act_.gsum;
      a.code_stride = static_cast<std::uint32_t>(df_act_.code_stride);
      a.gsum_stride = static_cast<std::uint32_t>(df_act_.gsum_stride);
      a.act16 = a16 ? 1u : 0u;
      a.eps = dc.rms_norm_eps;
      a.post_eps = dc.rms_norm_eps;
      a.raw_seg = 1u;
      a.wide = d_df_wide_;
      return a;
    };
    auto set_conv = [&](kernels::VecKernelArgs& a, const float* dyn,
                        const __nv_bfloat16* base, int side) {
      a.conv_dyn = dyn;
      a.conv_base = base;
      a.conv_kernel = static_cast<std::uint32_t>(dc.conv_kernel_size);
      a.conv_groups = static_cast<std::uint32_t>(n_groups);
      a.conv_gs = static_cast<std::uint32_t>(dc.conv_group_size);
      a.conv_side = static_cast<std::uint32_t>(side);
    };

    const std::uint64_t gkey = (1ULL << 32) | static_cast<std::uint64_t>(B) |
                               (static_cast<std::uint64_t>(embed_in_graph ? 1 : 0) << 40);
    run_or_replay_graph(stream_, opts_.use_cuda_graphs, dflash_graphs_, gkey, [&] {
      if (embed_in_graph) {
        kernels::embed_gather_f32_from_step(weights_.embed_tokens_gpu(), d_df_step_, d_df_x_, B,
                                            /*apply_weightless_rmsnorm=*/false, dc.rms_norm_eps, stream_);
      }

      kernels::VecKernelArgs h0 = make_df_vec(H);
      h0.codes = nullptr;
      h0.res = d_df_x_;
      h0.gamma = dw.layers[0].input_layernorm;
      h0.pre_centered = 0u;
      h0.h_out = d_df_hbuf_a_;
      kernels::mask_vec_launch(h0, B, stream_);

      for (int l = 0; l < dc.num_hidden_layers; ++l) {
        const auto& dl = dw.layers[l];

        // Attention conv prepare + separate Q and shared KV projections (Opt #7)
        kernels::dflash2_gemv_bf16(
            static_cast<const __nv_bfloat16*>(dl.attn_conv_proj.weight),
            d_df_hbuf_a_, d_df_dyn_a_, proj_dim, H, B, stream_);
        kernels::VecKernelArgs ci = make_df_vec(H);
        ci.raw = d_df_hbuf_a_;
        ci.raw_stride = static_cast<std::uint32_t>(H);
        set_conv(ci, d_df_dyn_a_, dl.attn_conv_base, 0);
        kernels::mask_vec_launch(ci, B, stream_);

        const std::size_t q_seg_stride = bsz * static_cast<std::size_t>(dl.q_mma.rows);
        const std::size_t kv_seg_stride = bsz * static_cast<std::size_t>(dl.kv_mma.rows);
        kernels::w4a8_gemm(dl.q_mma, df_act_, 0, B, d_df_y_q_, q_seg_stride, a16, stream_);
        kernels::w4a8_gemm(dl.kv_mma, df_act_, 0, B, d_df_y_blk_kv_, kv_seg_stride, a16, stream_);

        // Store active block K/V into node buffer + bidirectional 4:1 GQA Multi-Query attention + fused quant!
        kernels::KvLayerView df_kv{};
        df_kv.mode = KvCacheMode::BF16;
        df_kv.is_sliding = true;
        df_kv.capacity = dc.sliding_window;
        df_kv.k_buf = df_k_cache_[l];
        df_kv.v_buf = df_v_cache_[l];
        df_kv.node_k = d_df_blk_k_;
        df_kv.node_v = d_df_blk_v_;

        kernels::muse_kv_store_from_y(
            d_df_step_, d_df_y_blk_kv_, kv_seg_stride, dl.kv_mma.split, dl.kv_mma.rows,
            0, df_kv_dim, dl.k_norm, d_df_rope_freq_,
            df_kv, B, dc.num_key_value_heads, dc.rms_norm_eps,
            nullptr, /*write_to_node_buf=*/true, stream_);

        kernels::AttnSplitKvArgs at{};
        at.step_dev = d_df_step_;
        at.y = d_df_y_q_;
        at.y_seg_stride = q_seg_stride;
        at.y_seg = dl.q_mma.split;
        at.y_stride = dl.q_mma.rows;
        at.q_off = 0;
        at.gate_off = -1;
        at.q_norm_w = dl.q_norm;
        at.rope_freq = d_df_rope_freq_;
        at.rms_eps = dc.rms_norm_eps;
        at.qk_scale_factor = 1.0f;
        at.kv = df_kv;
        at.part_buf = d_df_attn_part_;
        at.out_f32 = nullptr;
        at.quant_out = &df_act_;
        at.quant_act16 = a16;
        at.n_tok = B;
        at.n_q_heads = dc.num_attention_heads;
        at.n_kv_heads = dc.num_key_value_heads;
        at.sliding_window = dc.sliding_window;
        at.causal = 0;
        at.tpc = df_tpc;
        at.n_slice = kDFlashAttnSlices;
        at.use_node_block_kv = true;
        kernels::muse_attn_gqa16_splitkv(at, stream_);

        // O projection + fused attn_conv finish + residual + post_attention_layernorm
        kernels::w4a8_gemm(dl.o_mma, df_act_, 0, B, d_df_y_o_, bsz * dl.o_mma.rows, a16, stream_);

        kernels::VecKernelArgs co = make_df_vec(H);
        co.codes = nullptr;
        co.res = d_df_x_;
        co.raw = d_df_y_o_;
        co.raw_seg = static_cast<std::uint32_t>(dl.o_mma.split);
        co.raw_seg_stride = bsz * dl.o_mma.rows;
        co.raw_stride = static_cast<std::uint32_t>(dl.o_mma.rows);
        set_conv(co, d_df_dyn_a_, dl.attn_conv_base, 1);
        co.x_out = d_df_f_;
        co.gamma = dl.post_attention_layernorm;
        co.pre_centered = 0u;
        co.h_out = d_df_hbuf_b_;
        kernels::mask_vec_launch(co, B, stream_);

        // MLP conv prepare + fused Gate+Up->SwiGLU->Quant (Opt #2) + Down
        kernels::dflash2_gemv_bf16(
            static_cast<const __nv_bfloat16*>(dl.mlp_conv_proj.weight),
            d_df_hbuf_b_, d_df_dyn_f_, proj_dim, H, B, stream_);
        kernels::VecKernelArgs fi = make_df_vec(H);
        fi.raw = d_df_hbuf_b_;
        fi.raw_stride = static_cast<std::uint32_t>(H);
        set_conv(fi, d_df_dyn_f_, dl.mlp_conv_base, 0);
        if (!a16 && d_ffn_gsum_ != nullptr) {
          fi.zero_gsum = d_ffn_gsum_;
          fi.zero_gsum_count = static_cast<std::uint32_t>(dl.gu_mma.rows / 512);
          fi.zero_gsum_stride = static_cast<std::uint32_t>(df_act_.gsum_stride);
        }
        kernels::mask_vec_launch(fi, B, stream_);

        kernels::ActQuantBufs df_ffn_act = df_act_;
        if (!a16 && d_ffn_gsum_ != nullptr) df_ffn_act.gsum = d_ffn_gsum_;
        kernels::w4a8_gu_swiglu_quant(dl.gu_mma, df_act_, 0, B, df_ffn_act,
                                      d_swiglu_peaks_, d_df_y_gu_, d_df_wide_, a16, stream_);
        kernels::w4a8_gemm(dl.down_mma, df_ffn_act, 0, B, d_df_y_dn_, bsz * dl.down_mma.rows, a16, stream_);

        // Fused mlp_conv finish + residual + next layer norm (or final norm + quant for LM head!)
        const bool is_last = (l + 1 == dc.num_hidden_layers);
        kernels::VecKernelArgs fo = make_df_vec(H);
        fo.res = d_df_f_;
        fo.raw = d_df_y_dn_;
        fo.raw_seg = static_cast<std::uint32_t>(dl.down_mma.split);
        fo.raw_seg_stride = bsz * dl.down_mma.rows;
        fo.raw_stride = static_cast<std::uint32_t>(dl.down_mma.rows);
        set_conv(fo, d_df_dyn_f_, dl.mlp_conv_base, 1);
        fo.x_out = d_df_x_;
        fo.pre_centered = 0u;
        if (is_last) {
          fo.gamma = dw.final_norm;
          fo.h_out = d_df_hidden_;
        } else {
          fo.codes = nullptr;
          fo.gamma = dw.layers[l + 1].input_layernorm;
          fo.h_out = d_df_hbuf_a_;
        }
        kernels::mask_vec_launch(fo, B, stream_);
      }

      // Opt #3: Fused LM-Head Top-16 on slots [1..B-1] (eliminates 12.1 MiB logit round-trip!)
      kernels::w4a8_lm_head_top16(weights_.lm_head_mma(), df_act_, 1, num_slots, dc.vocab_size,
                                  1.0f, 0.0f, d_head_pool_, d_df_cand_ids_, d_df_unary_, a16, stream_);
      kernels::dflash2_gemv_bf16(
          static_cast<const __nv_bfloat16*>(dw.selector_hidden_proj.weight),
          d_df_hidden_ + H, d_df_gate_f32_, dc.selector_rank, H, num_slots, stream_);
      kernels::dflash2_score_lattice_from_step(
          d_df_step_, dw.pred_codebook, dw.succ_codebook, d_df_gate_f32_,
          d_df_cand_ids_, d_df_unary_, num_slots, dc.selector_top_k, dc.selector_rank,
          d_df_lattice_, stream_);
    });

    std::vector<std::int32_t> h_cands(static_cast<std::size_t>(num_slots) * dc.selector_top_k);
    std::vector<float> h_lattice(static_cast<std::size_t>(num_slots) * dc.selector_top_k * dc.selector_top_k);
    MASK_CUDA_CHECK(cudaMemcpyAsync(h_cands.data(), d_df_cand_ids_, h_cands.size() * 4,
                                    cudaMemcpyDeviceToHost, stream_));
    MASK_CUDA_CHECK(cudaMemcpyAsync(h_lattice.data(), d_df_lattice_, h_lattice.size() * 4,
                                    cudaMemcpyDeviceToHost, stream_));
    MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    return kernels::dflash2_walk_lattice_host(h_cands.data(), h_lattice.data(), num_slots,
                                              dc.selector_top_k, temperature, greedy, rng);
  }

  // Legacy BF16 DFlash2 path
  build_input_embeddings(blk_tokens.data(), B, nullptr, d_df_h_, /*apply_embed_norm=*/false);
  for (int l = 0; l < dc.num_hidden_layers; ++l) {
    const auto& dl = dw.layers[l];
    kernels::rmsnorm_standard(d_df_h_, dl.input_layernorm, d_norm_, B, H, dc.rms_norm_eps, stream_);
    kernels::linear_forward(cublas_, dl.attn_conv_proj, d_norm_, d_df_conv_proj_, B, &qws_, stream_);
    kernels::dflash2_grouped_conv(d_norm_, d_df_conv_proj_, dl.attn_conv_base, d_df_conv_,
                                  B, H, dc.conv_kernel_size, dc.conv_group_size, 0, stream_);
    kernels::linear_forward(cublas_, dl.q_proj, d_df_conv_, d_q_, B, &qws_, stream_);
    kernels::linear_forward(cublas_, dl.k_proj, d_df_conv_, d_k_, B, &qws_, stream_);
    kernels::linear_forward(cublas_, dl.v_proj, d_df_conv_, d_v_, B, &qws_, stream_);
    kernels::dflash2_qk_norm_rope(d_q_, d_k_, dl.q_norm, dl.k_norm, B, pos0,
                                  dc.num_attention_heads, dc.num_key_value_heads,
                                  dc.rms_norm_eps, dc.rope_theta, stream_);
    kernels::dflash2_block_attention(d_q_, d_k_, d_v_, df_k_cache_[l], df_v_cache_[l],
                                     d_attn_out_, B, pos0, dc.num_attention_heads,
                                     dc.num_key_value_heads, dc.sliding_window, stream_);
    kernels::linear_forward(cublas_, dl.o_proj, d_attn_out_, d_delta_, B, &qws_, stream_);
    kernels::dflash2_grouped_conv(d_delta_, d_df_conv_proj_, dl.attn_conv_base, d_df_conv_,
                                  B, H, dc.conv_kernel_size, dc.conv_group_size, 1, stream_);
    kernels::residual_add(d_df_h_, d_df_conv_, static_cast<std::size_t>(B) * H, stream_);

    kernels::rmsnorm_standard(d_df_h_, dl.post_attention_layernorm, d_norm_, B, H, dc.rms_norm_eps, stream_);
    kernels::linear_forward(cublas_, dl.mlp_conv_proj, d_norm_, d_df_conv_proj_, B, &qws_, stream_);
    kernels::dflash2_grouped_conv(d_norm_, d_df_conv_proj_, dl.mlp_conv_base, d_df_conv_,
                                  B, H, dc.conv_kernel_size, dc.conv_group_size, 0, stream_);
    kernels::linear_forward(cublas_, dl.mlp_gate_proj, d_df_conv_, d_mlp_gate_, B, &qws_, stream_);
    kernels::linear_forward(cublas_, dl.mlp_up_proj, d_df_conv_, d_mlp_up_, B, &qws_, stream_);
    kernels::swiglu_mul(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, static_cast<std::size_t>(B) * FFN, stream_);
    kernels::linear_forward(cublas_, dl.mlp_down_proj, d_mlp_gate_, d_delta_, B, &qws_, stream_);
    kernels::dflash2_grouped_conv(d_delta_, d_df_conv_proj_, dl.mlp_conv_base, d_df_conv_,
                                  B, H, dc.conv_kernel_size, dc.conv_group_size, 1, stream_);
    kernels::residual_add(d_df_h_, d_df_conv_, static_cast<std::size_t>(B) * H, stream_);
  }

  const __nv_bfloat16* slots_in = d_df_h_ + H;
  kernels::rmsnorm_standard(slots_in, dw.final_norm, d_norm_, num_slots, H, dc.rms_norm_eps, stream_);
  kernels::linear_forward_f32(cublas_, weights_.lm_head(), d_norm_, d_logits_, num_slots, &qws_, stream_);
  kernels::dflash2_topk_logits(d_logits_, num_slots, dc.vocab_size, dc.selector_top_k,
                               d_df_cand_ids_, d_df_unary_, stream_);
  kernels::linear_forward(cublas_, dw.selector_hidden_proj, d_norm_, d_df_gate_, num_slots, &qws_, stream_);
  kernels::dflash2_score_lattice(dw.pred_codebook, dw.succ_codebook, d_df_gate_,
                                 d_df_cand_ids_, d_df_unary_, anchor_token,
                                 num_slots, dc.selector_top_k, dc.selector_rank,
                                 d_df_lattice_, stream_);

  std::vector<std::int32_t> h_cands(static_cast<std::size_t>(num_slots) * dc.selector_top_k);
  std::vector<float> h_lattice(static_cast<std::size_t>(num_slots) * dc.selector_top_k * dc.selector_top_k);
  MASK_CUDA_CHECK(cudaMemcpyAsync(h_cands.data(), d_df_cand_ids_, h_cands.size() * 4,
                                  cudaMemcpyDeviceToHost, stream_));
  MASK_CUDA_CHECK(cudaMemcpyAsync(h_lattice.data(), d_df_lattice_, h_lattice.size() * 4,
                                  cudaMemcpyDeviceToHost, stream_));
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return kernels::dflash2_walk_lattice_host(h_cands.data(), h_lattice.data(), num_slots,
                                            dc.selector_top_k, temperature, greedy, rng);
}

// ---------------------------------------------------------------------------------------------
// High-level Prefill, Speculative/Tree/Lookup Generation, Decisions, & MechInterp
// ---------------------------------------------------------------------------------------------

void MaskRuntime::prefill_tokens(const std::vector<std::int32_t>& tokens,
                                 const std::vector<std::vector<std::uint16_t>>& image_embeds,
                                 const std::atomic<bool>* cancel_flag) {
  if (tokens.empty()) return;
  const int H = manifest_.config.text.hidden_size;
  const std::int32_t patch_id = manifest_.config.text.image_token_id;
  const std::int32_t video_id = manifest_.config.text.video_token_id;

  std::vector<const std::uint16_t*> patch_ptrs(tokens.size(), nullptr);
  if (!image_embeds.empty()) {
    std::size_t img_i = 0;
    std::size_t row_i = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i] == patch_id || tokens[i] == video_id) {
        while (img_i < image_embeds.size() && row_i * H >= image_embeds[img_i].size()) {
          ++img_i;
          row_i = 0;
        }
        if (img_i < image_embeds.size()) {
          patch_ptrs[i] = image_embeds[img_i].data() + row_i * H;
          ++row_i;
        }
      }
    }
  }

  const bool use_df = has_dflash2();
  const bool steering_active = !suspend_steering_ && (!steering_specs_.empty() || active_ablate_count_ > 0);
  int reuse = 0;
  if (image_embeds.empty() && !cached_tokens_.empty() && !(selfie_prefix_cached_ && steering_active)) {
    const int limit = std::min(static_cast<int>(tokens.size()) - 1,
                               std::min(seq_len_, static_cast<int>(cached_tokens_.size())));
    while (reuse < limit && cached_tokens_[reuse] == tokens[reuse]) ++reuse;
  }
  selfie_prefix_cached_ = false;
  if (reuse > 0 && !restore_ring_window(reuse, use_df)) {
    reuse = 0;
  }
  if (reuse == 0) {
    reset_state();
  } else {
    seq_len_ = reuse;
    saved_prompt_len_ = std::min(saved_prompt_len_, reuse);
    cached_tokens_.resize(reuse);
  }

  const int total = static_cast<int>(tokens.size());
  const int df_sw = manifest_.config.dflash2.sliding_window;
  const bool do_taps = !suppress_taps_ && taps_have_listener();
  for (int pos = reuse; pos < total; pos += max_chunk_) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return;
    const int chunk = std::min(max_chunk_, total - pos);
    const bool is_last = (pos + chunk == total);
    // Opt #7: Prefill Draft-Context Skip — only capture/inject DFlash2 context for the final sliding window!
    const bool need_df_chunk = use_df && (pos + chunk > total - df_sw);
    forward_target_tokens(tokens.data() + pos, chunk, pos,
                          image_embeds.empty() ? nullptr : (patch_ptrs.data() + pos),
                          /*compute_logits=*/is_last, /*logit_offset=*/chunk - 1,
                          /*capture_dflash_ctx=*/need_df_chunk, -1, nullptr, nullptr,
                          /*emit_live_taps=*/is_last && do_taps);
    if (need_df_chunk) dflash2_inject_context(chunk, pos);
    // Opt #8: Snapshot SWA (+ DFlash2) ring rows to host RAM for lossless multi-turn prefix reuse!
    snapshot_ring_window(pos, pos + chunk, need_df_chunk);
    if (do_taps) {
      taps_emit_tokens(TapPhase::Prefill, pos,
                       std::span<const std::int32_t>(tokens.data() + pos, chunk));
      if (is_last) {
        taps_emit_device(d_live_taps_, stream_, TapPhase::Prefill,
                         tokens.back(), pos + chunk - 1, 0, 0,
                         pack_tap_meta(0.0f, false, 0.0f));
      }
    }
  }
  cached_tokens_ = tokens;
}

PeakDecodeResult MaskRuntime::decode_patchscope(
    const std::vector<std::int32_t>& prefix_ids,
    std::int32_t placeholder_id,
    const std::vector<std::int32_t>& suffix_ids,
    const std::vector<float>& residual_vec,
    int inject_block,
    int max_new_tokens,
    float patch_scale,
    float patch_blend,
    std::int32_t eos_id,
    std::int32_t eot_id,
    std::int32_t newline_id) {
  PeakDecodeResult res{};
  const auto& tc = manifest_.config.text;
  const int H = tc.hidden_size;
  const int V = tc.vocab_size;
  const int L = tc.num_hidden_layers;
  if (static_cast<int>(residual_vec.size()) != H || prefix_ids.empty() || max_new_tokens <= 0) {
    return res;
  }

  MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  if (!d_patch_vec_) {
    MASK_CUDA_CHECK(cudaMalloc(&d_patch_vec_, static_cast<std::size_t>(H) * sizeof(float)));
  }

  // Normalize residual vector to unit-RMS so per-token RMS matching never causes norm shock
  std::vector<float> unit_v(static_cast<std::size_t>(H), 0.0f);
  double sq = 0.0;
  for (int i = 0; i < H; ++i) {
    const float val = std::isfinite(residual_vec[static_cast<std::size_t>(i)])
                          ? residual_vec[static_cast<std::size_t>(i)]
                          : 0.0f;
    unit_v[static_cast<std::size_t>(i)] = val;
    sq += static_cast<double>(val) * static_cast<double>(val);
  }
  const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + 1e-8f);
  for (int i = 0; i < H; ++i) unit_v[static_cast<std::size_t>(i)] *= inv_rms;
  MASK_CUDA_CHECK(cudaMemcpyAsync(d_patch_vec_, unit_v.data(),
                                  static_cast<std::size_t>(H) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream_));

  // RAII guard: suspend live steering/ablation & suppress live ITAP taps during internal SelfIE probe
  struct ProbeGuard {
    bool& susp;
    bool& sup_tap;
    bool prev_susp;
    bool prev_tap;
    ProbeGuard(bool& s, bool& t) : susp(s), sup_tap(t), prev_susp(s), prev_tap(t) {
      susp = true;
      sup_tap = true;
    }
    ~ProbeGuard() {
      susp = prev_susp;
      sup_tap = prev_tap;
    }
  } guard(suspend_steering_, suppress_taps_);

  const int P = static_cast<int>(prefix_ids.size());
  const int S = static_cast<int>(suffix_ids.size());
  ensure_global_kv_capacity(static_cast<std::size_t>(P + 1 + S + max_new_tokens + 4));

  const auto tp0 = std::chrono::steady_clock::now();
  const bool exact_hit = selfie_prefix_cached_ && cached_tokens_ == prefix_ids &&
                         seq_len_ >= P && restore_ring_window(P, /*need_dflash=*/false);
  if (exact_hit) {
    seq_len_ = P;
    res.reused_prefix = true;
  } else {
    reset_state();
    for (int pos = 0; pos < P; pos += max_chunk_) {
      const int chunk = std::min(max_chunk_, P - pos);
      forward_target_tokens(prefix_ids.data() + pos, chunk, pos, nullptr,
                            /*compute_logits=*/false, 0, /*capture_dflash_ctx=*/false);
      snapshot_ring_window(pos, pos + chunk, /*include_dflash=*/false);
    }
    cached_tokens_ = prefix_ids;
    selfie_prefix_cached_ = true;
    res.reused_prefix = false;
  }
  res.prefill_ms = elapsed_ms(tp0);

  const auto td0 = std::chrono::steady_clock::now();
  ResidualPatch patch{};
  patch.block_idx = std::clamp(inject_block, -1, L - 1);
  patch.tok_slot = 0;
  patch.d_unit_vec = d_patch_vec_;
  patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
  patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);

  auto run_step = [&](const std::int32_t* toks, int n, bool need_next,
                      const ResidualPatch* p) -> std::int32_t {
    const int pos0 = seq_len_;
    std::int32_t arg = eos_id;
    if (weights_.w4a8_packed()) {
      forward_target_w4a8(toks, n, pos0, nullptr,
                          need_next ? HeadMode::Last : HeadMode::None,
                          /*want_argmax=*/need_next, /*capture_dflash_ctx=*/false,
                          need_next ? &arg : nullptr, -1, nullptr, nullptr, false, p);
    } else {
      forward_target_tokens(toks, n, pos0, nullptr, need_next, n - 1, false,
                            -1, nullptr, nullptr, false, p);
      if (need_next) {
        int best = 0;
        float best_v = h_logits_[0];
        for (int v = 1; v < V; ++v) {
          if (h_logits_[static_cast<std::size_t>(v)] > best_v) {
            best_v = h_logits_[static_cast<std::size_t>(v)];
            best = v;
          }
        }
        arg = best;
      }
    }
    return arg;
  };

  // 1. Run patched placeholder token
  std::int32_t next_tok = run_step(&placeholder_id, 1, /*need_next=*/(S == 0), &patch);

  // 2. Run suffix tokens after the patched token
  for (int spos = 0; spos < S; spos += max_chunk_) {
    const int chunk = std::min(max_chunk_, S - spos);
    const bool is_last = (spos + chunk == S);
    const std::int32_t tok = run_step(suffix_ids.data() + spos, chunk, is_last, nullptr);
    if (is_last) next_tok = tok;
  }

  // 3. Greedy short concept phrase decode (stops on EOS, EOT, or newline after first token)
  res.token_ids.reserve(static_cast<std::size_t>(max_new_tokens));
  for (int step = 0; step < max_new_tokens; ++step) {
    if (next_tok == eos_id || (eot_id >= 0 && next_tok == eot_id) ||
        (newline_id >= 0 && next_tok == newline_id && !res.token_ids.empty())) {
      break;
    }
    res.token_ids.push_back(next_tok);
    if (step + 1 >= max_new_tokens) break;
    next_tok = run_step(&next_tok, 1, /*need_next=*/true, nullptr);
  }

  // Restore cached SelfIE prefix state so the next hover decode hits prefix cache in <1 ms!
  restore_ring_window(P, /*need_dflash=*/false);
  seq_len_ = P;
  res.decode_ms = elapsed_ms(td0);
  return res;
}

GenerateStats MaskRuntime::generate_stream(
    const std::vector<std::int32_t>& prompt_tokens,
    const std::vector<std::vector<std::uint16_t>>& image_embeds,
    int max_new_tokens,
    const kernels::SamplingParams& sampling,
    const std::vector<std::int32_t>& stop_tokens,
    const std::function<bool(std::int32_t token_id, bool& in_thinking)>& on_token,
    const std::atomic<bool>* cancel_flag,
    const BranchSteerOptions* branch_steer) {
  GenerateStats stats;
  stats.prompt_tokens = static_cast<int>(prompt_tokens.size());
  if (prompt_tokens.empty() || max_new_tokens <= 0) return stats;

  struct BranchSteerGuard {
    MaskRuntime* rt = nullptr;
    const BranchSteerOptions* opts = nullptr;
    bool prev_suppress = false;
    ~BranchSteerGuard() {
      if (rt) {
        rt->suppress_taps_ = prev_suppress;
        if (opts) rt->set_steering(opts->base_specs);
      }
    }
  } branch_guard{branch_steer ? this : nullptr, branch_steer, suppress_taps_};

  const bool use_df = has_dflash2();
  const auto t_pre0 = std::chrono::steady_clock::now();
  if (branch_steer != nullptr) {
    // Counterfactual branch-and-steer:
    // 1) Prefill [0..N-2] cleanly under original `base_specs` (suppressing prefill taps if requested)
    set_steering(branch_steer->base_specs);
    reset_state();
    suppress_taps_ = branch_steer->suppress_prefill_taps;
    const int N = static_cast<int>(prompt_tokens.size());
    const int pre_end = std::max(0, N - 1);
    const int df_sw = manifest_.config.dflash2.sliding_window;
    for (int pos = 0; pos < pre_end; pos += max_chunk_) {
      if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return stats;
      const int chunk = std::min(max_chunk_, pre_end - pos);
      const bool need_df_chunk = use_df && (pos + chunk > N - df_sw);
      forward_target_tokens(prompt_tokens.data() + pos, chunk, pos, nullptr,
                            /*compute_logits=*/false, 0,
                            /*capture_dflash_ctx=*/need_df_chunk, -1, nullptr, nullptr,
                            /*emit_live_taps=*/false);
      if (need_df_chunk) dflash2_inject_context(chunk, pos);
      snapshot_ring_window(pos, pos + chunk, need_df_chunk);
    }
    // 2) Install sculpted `branch_specs` at the exact paused branch token `N - 1` (preserving KV [0..N-2]!)
    suppress_taps_ = false;
    set_steering(branch_steer->branch_specs);
    forward_target_tokens(prompt_tokens.data() + (N - 1), 1, N - 1, nullptr,
                          /*compute_logits=*/true, /*logit_offset=*/0,
                          /*capture_dflash_ctx=*/use_df, -1, nullptr, nullptr,
                          /*emit_live_taps=*/false);
    if (use_df) dflash2_inject_context(1, N - 1);
    snapshot_ring_window(N - 1, N, use_df);
    cached_tokens_ = prompt_tokens;
    // 3) In impulse-only mode, release branch steering immediately after token N-1!
    if (branch_steer->impulse_only) {
      set_steering(branch_steer->base_specs);
      cached_tokens_ = prompt_tokens;
    }
  } else {
    prefill_tokens(prompt_tokens, image_embeds, cancel_flag);
  }
  stats.prefill_ms = elapsed_ms(t_pre0);
  if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return stats;

  const int V = manifest_.config.text.vocab_size;
  std::mt19937_64 rng(sampling.seed);
  std::vector<std::int32_t> recent = prompt_tokens;
  if (recent.size() > 512) recent.erase(recent.begin(), recent.end() - 512);

  auto is_stop = [&](std::int32_t id) {
    return std::find(stop_tokens.begin(), stop_tokens.end(), id) != stop_tokens.end();
  };

  const auto t_dec0 = std::chrono::steady_clock::now();
  bool in_thinking = false;

  apply_lexotomy_host(h_logits_.data(), V);
  auto first = kernels::sample_token_host(h_logits_.data(), V, sampling, recent, rng);
  last_token_logprob_ = first.logprob;
  has_last_token_logprob_ = true;
  std::int32_t cur_tok = first.token_id;
  stats.generated_tokens++;
  stats.generated_ids.push_back(cur_tok);
  recent.push_back(cur_tok);
  if (recent.size() > 512) recent.erase(recent.begin());

  if (taps_have_listener()) {
    taps_emit_tokens(TapPhase::Decode, seq_len_, std::span<const std::int32_t>(&cur_tok, 1));
  }
  if (!on_token(cur_tok, in_thinking) || is_stop(cur_tok) || stats.generated_tokens >= max_new_tokens) {
    stats.decode_ms = elapsed_ms(t_dec0);
    taps_emit_idle(seq_len_);
    return stats;
  }

  const int df_block = manifest_.config.dflash2.block_size;     // 16
  const int df_n_draft = df_block - 1;                          // 15
  const int df_top_k = manifest_.config.dflash2.selector_top_k; // 16
  const bool greedy = (sampling.temperature <= 1e-6f);
  const bool pure_greedy = greedy && (sampling.repetition_penalty == 1.0f) &&
                           (sampling.frequency_penalty == 0.0f) &&
                           (sampling.presence_penalty == 0.0f) &&
                           lexotomy_biases_.empty();

  const int lookup_max =
      opts_.use_copy_lookup ? std::min(opts_.lookup_max, std::max(0, max_chunk_ - df_block)) : 0;
  int lookup_level = 0;
  std::vector<std::int32_t> lookup_buf;
  std::vector<std::int32_t> verify_toks;
  std::vector<std::int32_t> argmax_out(max_chunk_);

  // Opt #4: Zero-sync Single-Graph Full Speculative Rounds (works even with embed_cpu=true via UVA & live taps!)
  const bool steering_live = !suspend_steering_ && (!steering_specs_.empty() || active_ablate_count_ > 0);
  const bool can_single_graph_base =
      use_df && pure_greedy && weights_.w4a8_packed() && weights_.embed_gpu_accessible() &&
      opts_.use_cuda_graphs && !steering_live &&
      opts_.tree_nodes <= df_n_draft;
  const int gen_start_pos = seq_len_;
  bool round_state_seeded = false;
  int pending_df_ctx = 0;
  auto flush_pending_df_ctx = [&]() {
    if (pending_df_ctx > 0) {
      dflash2_inject_context(pending_df_ctx, seq_len_ - pending_df_ctx);
      pending_df_ctx = 0;
    }
  };

  while (stats.generated_tokens < max_new_tokens) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) break;
    if (static_cast<std::size_t>(seq_len_ + df_block + 2) >= opts_.max_ctx) break;

    const bool want_taps = !suppress_taps_ && taps_have_listener();

    if (can_single_graph_base && (max_new_tokens - stats.generated_tokens) >= 2 &&
        (lookup_max == 0 || lookup_level == 0)) {
      ensure_global_kv_capacity(static_cast<std::size_t>(seq_len_ + df_block));
      const int tree_budget = (opts_.use_draft_tree && opts_.tree_nodes > 0)
                                  ? std::min(opts_.tree_nodes, df_n_draft)
                                  : 0;
      if (!round_state_seeded) {
        std::memset(h_round_state_, 0, sizeof(kernels::SpecRoundState));
        h_round_state_->pos = static_cast<std::uint32_t>(seq_len_);
        h_round_state_->committed = static_cast<std::uint32_t>(pending_df_ctx);
        h_round_state_->anchor = cur_tok;
        h_round_state_->remaining = max_new_tokens - stats.generated_tokens;
        h_round_state_->mask_token_id = manifest_.config.dflash2.mask_token_id;
        h_round_state_->num_stop =
            std::min(static_cast<int>(stop_tokens.size()), kernels::kMaxStopTokens);
        for (int si = 0; si < h_round_state_->num_stop; ++si) {
          h_round_state_->stop_tok[si] = stop_tokens[si];
        }
        h_round_state_->tree_budget = static_cast<std::uint32_t>(tree_budget);
        MASK_CUDA_CHECK(cudaMemcpyAsync(d_round_state_, h_round_state_,
                                        sizeof(kernels::SpecRoundState),
                                        cudaMemcpyHostToDevice, stream_));
        round_state_seeded = true;
      }

      const int round_pos0 = seq_len_;
      const int ctx_bucket = select_attn_bucket(seq_len_ + df_block, df_block).bucket_id;
      launch_single_graph_spec_round(ctx_bucket, want_taps);

      const int emitted = static_cast<int>(h_round_state_->emitted_count);
      const int accepted = static_cast<int>(h_round_state_->accepted_count);
      const int committed = static_cast<int>(h_round_state_->committed);
      seq_len_ = static_cast<int>(h_round_state_->pos);
      pending_df_ctx = committed;
      for (int i = 0; i < committed; ++i) {
        cached_tokens_.push_back(h_round_state_->committed_inputs[i]);
      }

      stats.dflash_drafted += (tree_budget > 0) ? tree_budget : df_n_draft;
      stats.dflash_accepted += accepted;
      stats.dflash_steps++;
      if (h_round_state_->was_tree != 0u) stats.tree_steps++;

      bool stopped = false;
      int actual_emitted = 0;
      for (int j = 0; j < emitted; ++j) {
        const std::int32_t g = h_round_state_->emitted_ids[j];
        stats.generated_tokens++;
        stats.generated_ids.push_back(g);
        recent.push_back(g);
        if (recent.size() > 512) recent.erase(recent.begin());
        cur_tok = g;
        actual_emitted++;
        if (!on_token(g, in_thinking) || is_stop(g) || stats.generated_tokens >= max_new_tokens) {
          stopped = true;
          break;
        }
      }
      if (want_taps && actual_emitted > 0) {
        const float acc_pct = 100.0f * static_cast<float>(stats.dflash_accepted) /
                              static_cast<float>(std::max(1, stats.dflash_drafted));
        taps_emit_tokens(TapPhase::Decode, round_pos0 + 1,
                         std::span<const std::int32_t>(h_round_state_->emitted_ids, actual_emitted));
        taps_emit_device(d_live_taps_, stream_, TapPhase::Decode, cur_tok, seq_len_,
                         static_cast<std::uint16_t>(accepted),
                         static_cast<std::uint16_t>((tree_budget > 0) ? tree_budget : df_n_draft),
                         pack_tap_meta(0.0f, in_thinking, acc_pct));
      }
      if (h_round_state_->stopped != 0u || stopped) break;
      if (lookup_max > 0 && accepted >= df_n_draft) {
        lookup_level = 1;
      }
      continue;
    }

    flush_pending_df_ctx();
    round_state_seeded = false;

    if (use_df && (max_new_tokens - stats.generated_tokens) >= 2) {
      const int pos0 = seq_len_;
      const int rem_new = max_new_tokens - stats.generated_tokens;
      auto walk = dflash2_draft_block(cur_tok, pos0, sampling.temperature, greedy, rng);
      const int n_block = std::min(static_cast<int>(walk.draft_tokens.size()), rem_new - 1);
      std::vector<std::int32_t> draft(walk.draft_tokens.begin(), walk.draft_tokens.begin() + n_block);

      if (pure_greedy && weights_.w4a8_packed()) {
        // 1) Adaptive Suffix Copy-Lookup extension (up to 112 extra tokens -> 128-token pass!)
        const int room_ctx = static_cast<int>(opts_.max_ctx) - (pos0 + 1 + n_block);
        const int room_gen = rem_new - 1 - n_block;
        const int room = std::max(0, std::min(room_ctx, room_gen));
        if (lookup_max > 0 && room > 0 && n_block == df_n_draft &&
            (lookup_level > 0 || opts_.lookup_strong_match > 0)) {
          lookup_buf.clear();
          lookup_buf.reserve(cached_tokens_.size() + 1 + draft.size());
          lookup_buf.insert(lookup_buf.end(), cached_tokens_.begin(), cached_tokens_.end());
          lookup_buf.push_back(cur_tok);
          lookup_buf.insert(lookup_buf.end(), draft.begin(), draft.end());

          const int strong_lvl = std::clamp(opts_.lookup_strong_level, 0, 3);
          const int upper = std::min({kLookupSteps[std::max(lookup_level, strong_lvl)], lookup_max, room});
          auto lr = kernels::lookup_continuation_host(lookup_buf.data(), lookup_buf.size(),
                                                      opts_.lookup_min_match, upper);
          const int eff_lvl = (opts_.lookup_strong_match > 0 && lr.matched_len >= opts_.lookup_strong_match)
                                  ? std::max(lookup_level, strong_lvl)
                                  : lookup_level;
          const int take = std::min({static_cast<int>(lr.tokens.size()), kLookupSteps[eff_lvl], lookup_max, room});
          if (take > 0) {
            draft.insert(draft.end(), lr.tokens.begin(), lr.tokens.begin() + take);
            stats.lookup_drafted += take;
          }
        }

        // 2) Draft-Lattice Tree Verification when no copy lookup triggered!
        bool use_tree = opts_.use_draft_tree && opts_.tree_nodes > 0 &&
                        static_cast<int>(draft.size()) == n_block &&
                        !walk.lattice_scores.empty() &&
                        static_cast<std::size_t>(pos0 + 1 + n_block) <= opts_.max_ctx;
        kernels::DFlash2TreeResult tree_res;
        if (use_tree) {
          tree_res = kernels::dflash2_build_draft_tree_host(
              walk.cand_ids.data(), walk.lattice_scores.data(), n_block, df_top_k,
              std::min(opts_.tree_nodes, n_block));
          if (tree_res.is_chain || tree_res.tokens.empty()) {
            if (tree_res.is_chain) draft = tree_res.tokens;
            use_tree = false;
          }
        }

        int accepted = 0;
        int emitted = 0;
        bool stopped = false;

        if (use_tree) {
          verify_toks.clear();
          verify_toks.push_back(cur_tok);
          verify_toks.insert(verify_toks.end(), tree_res.tokens.begin(), tree_res.tokens.end());
          std::vector<std::uint8_t> tree_parent;
          tree_parent.reserve(verify_toks.size());
          tree_parent.push_back(0);
          tree_parent.insert(tree_parent.end(), tree_res.parent.begin(), tree_res.parent.end());

          forward_target_tree_w4a8(verify_toks.data(), tree_parent.data(),
                                   static_cast<int>(verify_toks.size()), pos0,
                                   argmax_out.data(), want_taps);

          std::vector<std::uint32_t> keep;
          keep.reserve(df_block);
          keep.push_back(0u);
          int cur_node = 0;
          while (true) {
            const std::int32_t g = argmax_out[cur_node];
            stats.generated_tokens++;
            stats.generated_ids.push_back(g);
            emitted++;
            recent.push_back(g);
            if (recent.size() > 512) recent.erase(recent.begin());
            if (want_taps) {
              taps_emit_tokens(TapPhase::Decode, pos0 + emitted,
                               std::span<const std::int32_t>(&g, 1));
            }
            cur_tok = g;
            if (!on_token(g, in_thinking) || is_stop(g) || stats.generated_tokens >= max_new_tokens) {
              stopped = true;
              break;
            }
            int child = -1;
            for (int i = 1; i < static_cast<int>(verify_toks.size()); ++i) {
              if (tree_parent[i] == cur_node && verify_toks[i] == g) {
                child = i;
                break;
              }
            }
            if (child >= 0) {
              cur_node = child;
              keep.push_back(static_cast<std::uint32_t>(child));
              accepted++;
            } else {
              break;
            }
          }

          commit_target_tree_w4a8(keep.data(), static_cast<int>(keep.size()));
          for (std::uint32_t idx : keep) cached_tokens_.push_back(verify_toks[idx]);
          dflash2_inject_context(static_cast<int>(keep.size()), pos0);

          stats.dflash_drafted += static_cast<int>(tree_res.tokens.size());
          stats.dflash_accepted += accepted;
          stats.dflash_steps++;
          stats.tree_steps++;
          lookup_level = std::max(0, lookup_level - 1);
        } else {
          verify_toks.clear();
          verify_toks.push_back(cur_tok);
          verify_toks.insert(verify_toks.end(), draft.begin(), draft.end());

          forward_target_w4a8(verify_toks.data(), static_cast<int>(verify_toks.size()), pos0,
                              nullptr, HeadMode::All, /*want_argmax=*/true,
                              /*capture_dflash_ctx=*/true, argmax_out.data(),
                              -1, nullptr, nullptr, want_taps);

          for (int j = 0; j < static_cast<int>(verify_toks.size()); ++j) {
            const std::int32_t g = argmax_out[j];
            stats.generated_tokens++;
            stats.generated_ids.push_back(g);
            emitted++;
            recent.push_back(g);
            if (recent.size() > 512) recent.erase(recent.begin());
            if (want_taps) {
              taps_emit_tokens(TapPhase::Decode, pos0 + emitted,
                               std::span<const std::int32_t>(&g, 1));
            }
            cur_tok = g;
            const bool hit = (j < static_cast<int>(draft.size()) && g == draft[j]);
            if (hit) accepted++;
            if (!on_token(g, in_thinking) || is_stop(g) || stats.generated_tokens >= max_new_tokens) {
              stopped = true;
              break;
            }
            if (!hit) break;
          }

          seq_len_ = pos0 + emitted;
          for (int i = 0; i < emitted; ++i) cached_tokens_.push_back(verify_toks[i]);
          dflash2_inject_context(emitted, pos0);

          const int n_more = static_cast<int>(draft.size()) - n_block;
          const int more_hits = std::max(0, accepted - n_block);
          stats.dflash_drafted += static_cast<int>(draft.size());
          stats.dflash_accepted += accepted;
          stats.lookup_accepted += more_hits;
          stats.dflash_steps++;

          // Adaptive lookup level schedule (matching loopy)
          if (n_block < df_n_draft || accepted < n_block) {
            lookup_level = std::max(0, lookup_level - 1);
          } else if (n_more == 0) {
            lookup_level = std::max(1, lookup_level);
          } else if (more_hits == n_more) {
            int used = 3;
            for (int lv = 0; lv < 4; ++lv) {
              if (kLookupSteps[lv] >= n_more) { used = lv; break; }
            }
            lookup_level = std::min(3, std::max(used, lookup_level) + std::max(1, opts_.lookup_ramp));
          } else if (more_hits < n_more / 2) {
            lookup_level = std::max(1, lookup_level - 1);
          }
        }

        if (want_taps) {
          const float acc_pct = 100.0f * static_cast<float>(stats.dflash_accepted) /
                                static_cast<float>(std::max(1, stats.dflash_drafted));
          taps_emit_device(d_live_taps_, stream_, TapPhase::Decode, cur_tok, seq_len_,
                           static_cast<std::uint16_t>(accepted),
                           static_cast<std::uint16_t>(draft.size()),
                           pack_tap_meta(0.0f, in_thinking, acc_pct));
        }
        if (stopped) break;
      } else {
        // Stochastic (or non-W4A8 / lexotomy) lossless block-16 speculative verify
        verify_toks.clear();
        verify_toks.push_back(cur_tok);
        verify_toks.insert(verify_toks.end(), draft.begin(), draft.end());
        const int n_ver = static_cast<int>(verify_toks.size());

        const bool use_gpu_topk =
            weights_.w4a8_packed() && lexotomy_biases_.empty() &&
            d_gpu_topk_ != nullptr && h_gpu_topk_ != nullptr &&
            sampling.temperature > 1e-6f &&
            sampling.top_k > 0 && sampling.top_k <= kernels::kMaxGpuTopK &&
            sampling.repetition_penalty == 1.0f &&
            sampling.presence_penalty == 0.0f &&
            sampling.frequency_penalty == 0.0f;

        kernels::SpecVerifyResult ver;
        bool gpu_ok = false;
        if (use_gpu_topk) {
          forward_target_w4a8(verify_toks.data(), n_ver, pos0, nullptr,
                              HeadMode::All, /*want_argmax=*/false, /*capture_dflash_ctx=*/true,
                              nullptr, -1, nullptr, nullptr, want_taps, nullptr,
                              /*skip_logit_d2h=*/true);
          kernels::gpu_extract_topk_stats_batch(
              d_y_head_, n_ver, V, 1.0f / sampling.temperature, sampling.top_k,
              d_gpu_topk_, stream_);
          MASK_CUDA_CHECK(cudaMemcpyAsync(
              h_gpu_topk_, d_gpu_topk_,
              static_cast<std::size_t>(n_ver) * sizeof(kernels::GpuRowTopK),
              cudaMemcpyDeviceToHost, stream_));
          MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
          gpu_ok = true;
          for (int r = 0; r < n_ver; ++r) {
            if (h_gpu_topk_[r].overflow != 0) {
              gpu_ok = false;
              break;
            }
          }
          if (gpu_ok) {
            ver = kernels::verify_dflash2_from_topk_host(
                h_gpu_topk_, n_block, draft.data(),
                walk.cand_ids.data(), walk.q_probs.data(), df_top_k, sampling, rng);
          } else {
            const std::size_t need = static_cast<std::size_t>(n_ver) * V;
            if (h_logits_.size() < need) h_logits_.resize(need);
            MASK_CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_y_head_, need * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream_));
            MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
          }
        } else {
          forward_target_tokens(verify_toks.data(), n_ver, pos0,
                                nullptr, /*compute_logits=*/true, /*logit_offset=*/0,
                                /*capture_dflash_ctx=*/true, -1, nullptr, nullptr, want_taps);
        }

        if (!gpu_ok) {
          if (!lexotomy_biases_.empty()) {
            for (int row_i = 0; row_i < n_ver; ++row_i) {
              apply_lexotomy_host(h_logits_.data() + static_cast<std::size_t>(row_i) * V, V);
            }
          }
          ver = kernels::verify_dflash2_host(
              h_logits_.data(), n_block, V, draft.data(),
              walk.cand_ids.data(), walk.q_probs.data(), df_top_k, sampling, recent, rng);
        }

        const int committed_inputs = 1 + ver.accepted_count;
        seq_len_ = pos0 + committed_inputs;
        for (int i = 0; i < committed_inputs; ++i) cached_tokens_.push_back(verify_toks[i]);
        dflash2_inject_context(committed_inputs, pos0);

        stats.dflash_drafted += n_block;
        stats.dflash_accepted += ver.accepted_count;
        stats.dflash_steps++;

        const float acc_pct = 100.0f * static_cast<float>(stats.dflash_accepted) /
                              static_cast<float>(std::max(1, stats.dflash_drafted));

        bool stopped = false;
        for (std::size_t i = 0; i < ver.tokens.size(); ++i) {
          const std::int32_t emitted = ver.tokens[i];
          stats.generated_tokens++;
          stats.generated_ids.push_back(emitted);
          recent.push_back(emitted);
          if (recent.size() > 512) recent.erase(recent.begin());
          if (want_taps) {
            taps_emit_tokens(TapPhase::Decode, pos0 + static_cast<int>(i) + 1,
                             std::span<const std::int32_t>(&emitted, 1));
          }
          cur_tok = emitted;
          if (!on_token(emitted, in_thinking) || is_stop(emitted) ||
              stats.generated_tokens >= max_new_tokens) {
            stopped = true;
            break;
          }
        }
        if (want_taps) {
          taps_emit_device(d_live_taps_, stream_, TapPhase::Decode, cur_tok, seq_len_,
                           static_cast<std::uint16_t>(ver.accepted_count),
                           static_cast<std::uint16_t>(n_block),
                           pack_tap_meta(sampling.temperature, in_thinking, acc_pct));
        }
        if (stopped) break;
      }
    } else {
      // Standard 1-token autoregressive decode step
      const int pos0 = seq_len_;
      std::int32_t next_tok = 0;
      float eff_temp = sampling.temperature;

      if (pure_greedy && weights_.w4a8_packed()) {
        forward_target_w4a8(&cur_tok, 1, pos0, nullptr, HeadMode::All, /*want_argmax=*/true,
                            /*capture_dflash_ctx=*/use_df, &next_tok, -1, nullptr, nullptr, want_taps);
        eff_temp = 0.0f;
        has_last_token_logprob_ = false;
      } else {
        forward_target_tokens(&cur_tok, 1, pos0, nullptr, /*compute_logits=*/true,
                              /*logit_offset=*/0, /*capture_dflash_ctx=*/use_df,
                              -1, nullptr, nullptr, want_taps);
        apply_lexotomy_host(h_logits_.data(), V);
        auto samp = kernels::sample_token_host(h_logits_.data(), V, sampling, recent, rng);
        next_tok = samp.token_id;
        eff_temp = samp.eff_temp;
        last_token_logprob_ = samp.logprob;
        has_last_token_logprob_ = true;
      }
      cached_tokens_.push_back(cur_tok);
      if (use_df) dflash2_inject_context(1, pos0);

      cur_tok = next_tok;
      stats.generated_tokens++;
      stats.generated_ids.push_back(cur_tok);
      recent.push_back(cur_tok);
      if (recent.size() > 512) recent.erase(recent.begin());

      if (want_taps) {
        taps_emit_tokens(TapPhase::Decode, seq_len_, std::span<const std::int32_t>(&cur_tok, 1));
        taps_emit_device(d_live_taps_, stream_, TapPhase::Decode, cur_tok, seq_len_,
                         0, 0, pack_tap_meta(eff_temp, in_thinking, 0.0f));
        if (!(pure_greedy && weights_.w4a8_packed())) {
          taps_emit_logits_from_host(TapPhase::Decode, cur_tok, seq_len_, h_logits_.data(), V,
                                     eff_temp, in_thinking);
        }
      }
      if (!on_token(cur_tok, in_thinking) || is_stop(cur_tok)) break;
    }
  }

  stats.decode_ms = elapsed_ms(t_dec0);
  flush_pending_df_ctx();
  if (seq_len_ > gen_start_pos) {
    snapshot_ring_window(gen_start_pos, seq_len_, use_df);
  }
  taps_emit_idle(seq_len_);
  return stats;
}

DecisionBatchResult MaskRuntime::eval_decisions(
    const std::vector<std::int32_t>& prefix_tokens,
    const std::vector<DecisionQuestionTokens>& questions,
    const std::atomic<bool>* cancel_flag) {
  DecisionBatchResult out;
  out.prefix_tokens = static_cast<int>(prefix_tokens.size());
  const int V = manifest_.config.text.vocab_size;

  const auto t0 = std::chrono::steady_clock::now();
  const bool steering_active = !suspend_steering_ && (!steering_specs_.empty() || active_ablate_count_ > 0);
  int reuse = 0;
  if (!cached_tokens_.empty() && !(selfie_prefix_cached_ && steering_active)) {
    const int limit = std::min(static_cast<int>(prefix_tokens.size()),
                               std::min(seq_len_, static_cast<int>(cached_tokens_.size())));
    while (reuse < limit && cached_tokens_[reuse] == prefix_tokens[reuse]) ++reuse;
  }
  selfie_prefix_cached_ = false;
  if (reuse > 0 && !restore_ring_window(reuse, /*need_dflash=*/false)) {
    reuse = 0;
  }
  out.reused_prefix_tokens = reuse;

  if (reuse == 0) {
    reset_state();
  } else {
    seq_len_ = reuse;
    saved_prompt_len_ = std::min(saved_prompt_len_, reuse);
    cached_tokens_.resize(reuse);
  }

  for (int pos = reuse; pos < static_cast<int>(prefix_tokens.size()); pos += max_chunk_) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      out.cancelled = true;
      return out;
    }
    const int chunk = std::min(max_chunk_, static_cast<int>(prefix_tokens.size()) - pos);
    const bool is_last = (pos + chunk == static_cast<int>(prefix_tokens.size()));
    forward_target_tokens(prefix_tokens.data() + pos, chunk, pos, nullptr,
                          /*compute_logits=*/is_last && questions.empty(),
                          chunk - 1, /*capture_dflash_ctx=*/false);
    snapshot_ring_window(pos, pos + chunk, /*include_dflash=*/false);
  }
  cached_tokens_ = prefix_tokens;
  const int base_pos = seq_len_;
  out.prefix_ms = elapsed_ms(t0);

  const auto tq0 = std::chrono::steady_clock::now();
  out.questions.resize(questions.size());
  for (std::size_t qi = 0; qi < questions.size(); ++qi) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      out.cancelled = true;
      break;
    }
    const auto& q = questions[qi];
    // Restore SWA ring if a previous question's long suffix wrapped past swa_cap_!
    if (qi > 0 && base_pos > 0) {
      restore_ring_window(base_pos, /*need_dflash=*/false);
    }
    seq_len_ = base_pos;
    if (!q.suffix_tokens.empty()) {
      for (int off = 0; off < static_cast<int>(q.suffix_tokens.size()); off += max_chunk_) {
        const int chunk = std::min(max_chunk_, static_cast<int>(q.suffix_tokens.size()) - off);
        const bool is_last = (off + chunk == static_cast<int>(q.suffix_tokens.size()));
        forward_target_tokens(q.suffix_tokens.data() + off, chunk, base_pos + off, nullptr,
                              /*compute_logits=*/is_last, chunk - 1, false);
      }
    } else if (base_pos > 0) {
      const std::int32_t last_tok = prefix_tokens.back();
      forward_target_tokens(&last_tok, 1, base_pos - 1, nullptr, /*compute_logits=*/true, 0, false);
    }

    auto& qr = out.questions[qi];
    qr.suffix_tokens = static_cast<int>(q.suffix_tokens.size());
    float max_l = h_logits_[0];
    for (int i = 1; i < V; ++i) max_l = std::max(max_l, h_logits_[i]);
    double sum_e = 0.0;
    for (int i = 0; i < V; ++i) sum_e += std::exp(static_cast<double>(h_logits_[i] - max_l));
    qr.full_logsumexp = static_cast<double>(max_l) + std::log(std::max(sum_e, 1e-30));

    qr.option_logits.resize(q.option_token_ids.size(), -1e9f);
    for (std::size_t oi = 0; oi < q.option_token_ids.size(); ++oi) {
      double opt_max = -1e30;
      for (std::int32_t tid : q.option_token_ids[oi]) {
        if (tid >= 0 && tid < V) opt_max = std::max(opt_max, static_cast<double>(h_logits_[tid]));
      }
      double opt_sum = 0.0;
      for (std::int32_t tid : q.option_token_ids[oi]) {
        if (tid >= 0 && tid < V) opt_sum += std::exp(static_cast<double>(h_logits_[tid]) - opt_max);
      }
      qr.option_logits[oi] = (opt_sum > 0.0) ? static_cast<float>(opt_max + std::log(opt_sum)) : -1e9f;
    }
  }
  seq_len_ = base_pos;
  if (!questions.empty()) cached_tokens_.clear();
  out.questions_ms = elapsed_ms(tq0);
  return out;
}

std::vector<std::vector<float>> MaskRuntime::extract_taps(
    const std::vector<std::int32_t>& tokens,
    const std::vector<int>& blocks,
    TapPoolMode pool) {
  if (tokens.empty() || blocks.empty()) return {};
  const int H = manifest_.config.text.hidden_size;
  const int L = manifest_.config.text.num_hidden_layers;
  int max_blk = 0;
  for (int b : blocks) {
    if (b < 0 || b >= L) throw std::invalid_argument("Block index out of range");
    max_blk = std::max(max_blk, b);
  }

  reset_state();
  std::vector<std::vector<std::uint16_t>> raw(blocks.size());
  for (int pos = 0; pos < static_cast<int>(tokens.size()); pos += max_chunk_) {
    const int chunk = std::min(max_chunk_, static_cast<int>(tokens.size()) - pos);
    forward_target_tokens(tokens.data() + pos, chunk, pos, nullptr, /*compute_logits=*/false, 0,
                          false, /*stop_after_layer=*/max_blk, &blocks, &raw, false);
  }
  reset_state();

  const int T = static_cast<int>(tokens.size());
  std::vector<std::vector<float>> out(blocks.size(), std::vector<float>(H, 0.0f));
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const auto& src = raw[bi];
    auto& dst = out[bi];
    if (pool == TapPoolMode::Last) {
      const std::size_t off = static_cast<std::size_t>(T - 1) * H;
      for (int h = 0; h < H; ++h) {
        __nv_bfloat16 b;
        std::memcpy(&b, &src[off + h], 2);
        dst[h] = __bfloat162float(b);
      }
    } else {
      const int t0 = (pool == TapPoolMode::MeanNoBos && T > 1) ? 1 : 0;
      const int cnt = std::max(1, T - t0);
      for (int t = t0; t < T; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * H;
        for (int h = 0; h < H; ++h) {
          __nv_bfloat16 b;
          std::memcpy(&b, &src[off + h], 2);
          dst[h] += __bfloat162float(b);
        }
      }
      const float inv = 1.0f / static_cast<float>(cnt);
      for (int h = 0; h < H; ++h) dst[h] *= inv;
    }
  }
  return out;
}

std::vector<std::uint16_t> MaskRuntime::extract_trajectory(
    const std::vector<std::int32_t>& tokens,
    const std::vector<int>& layers) {
  if (tokens.empty() || layers.empty()) return {};
  const int H = manifest_.config.text.hidden_size;
  const int L = manifest_.config.text.num_hidden_layers;
  int max_l = 0;
  for (int l : layers) {
    if (l < 0 || l >= L) throw std::invalid_argument("Layer index out of range");
    max_l = std::max(max_l, l);
  }

  reset_state();
  std::vector<std::vector<std::uint16_t>> raw(layers.size());
  for (int pos = 0; pos < static_cast<int>(tokens.size()); pos += max_chunk_) {
    const int chunk = std::min(max_chunk_, static_cast<int>(tokens.size()) - pos);
    forward_target_tokens(tokens.data() + pos, chunk, pos, nullptr, /*compute_logits=*/false, 0,
                          false, /*stop_after_layer=*/max_l, &layers, &raw, false);
  }
  reset_state();

  std::vector<std::uint16_t> out;
  out.reserve(layers.size() * tokens.size() * H);
  for (const auto& r : raw) out.insert(out.end(), r.begin(), r.end());
  return out;
}

SteeringSpec MaskRuntime::extract_steering_contrast(
    const std::vector<std::vector<std::int32_t>>& pos_prompts,
    const std::vector<std::vector<std::int32_t>>& neg_prompts,
    int layer_idx, const std::string& slug, const std::string& label) {
  const int H = manifest_.config.text.hidden_size;
  std::vector<double> mean_pos(H, 0.0), mean_neg(H, 0.0);
  std::vector<std::vector<float>> pos_vecs, neg_vecs;

  for (const auto& p : pos_prompts) {
    auto v = extract_taps(p, {layer_idx}, TapPoolMode::Last);
    if (!v.empty()) {
      for (int h = 0; h < H; ++h) mean_pos[h] += v[0][h];
      pos_vecs.push_back(std::move(v[0]));
    }
  }
  for (const auto& n : neg_prompts) {
    auto v = extract_taps(n, {layer_idx}, TapPoolMode::Last);
    if (!v.empty()) {
      for (int h = 0; h < H; ++h) mean_neg[h] += v[0][h];
      neg_vecs.push_back(std::move(v[0]));
    }
  }

  SteeringSpec spec;
  spec.slug = slug;
  spec.label = label;
  spec.layer_start = std::max(0, layer_idx - 4);
  spec.layer_end = std::min(manifest_.config.text.num_hidden_layers - 1, layer_idx + 4);
  spec.vector.assign(H, 0.0f);
  if (pos_vecs.empty() || neg_vecs.empty()) return spec;

  for (int h = 0; h < H; ++h) {
    mean_pos[h] /= static_cast<double>(pos_vecs.size());
    mean_neg[h] /= static_cast<double>(neg_vecs.size());
  }

  double ss = 0.0;
  for (int h = 0; h < H; ++h) {
    const double d = mean_pos[h] - mean_neg[h];
    spec.vector[h] = static_cast<float>(d);
    ss += d * d;
  }
  const double rms = std::sqrt(ss / static_cast<double>(H) + 1e-12);
  for (int h = 0; h < H; ++h) spec.vector[h] = static_cast<float>(spec.vector[h] / rms);

  auto proj = [&](const std::vector<float>& v) {
    double s = 0.0;
    for (int h = 0; h < H; ++h) s += static_cast<double>(v[h]) * spec.vector[h];
    return s / static_cast<double>(H);
  };
  double mp = 0.0, mn = 0.0;
  for (const auto& v : pos_vecs) mp += proj(v);
  for (const auto& v : neg_vecs) mn += proj(v);
  mp /= static_cast<double>(pos_vecs.size());
  mn /= static_cast<double>(neg_vecs.size());
  double var = 0.0;
  for (const auto& v : pos_vecs) { double d = proj(v) - mp; var += d * d; }
  for (const auto& v : neg_vecs) { double d = proj(v) - mn; var += d * d; }
  const double denom = std::sqrt(var / static_cast<double>(pos_vecs.size() + neg_vecs.size()) + 1e-12);
  spec.snr = static_cast<float>(std::fabs(mp - mn) / denom);
  return spec;
}

bool MaskRuntime::taps_have_listener() const noexcept {
  if (ext_tap_sink_) {
    return ext_tap_sink_.has_listener ? ext_tap_sink_.has_listener() : true;
  }
  return tap_streamer_ && tap_streamer_->has_listener();
}

void MaskRuntime::taps_emit_device(const void* taps_dev, cudaStream_t producer_stream,
                                   TapPhase phase, std::int32_t token_id, std::int32_t pos,
                                   std::uint16_t spec_accepted, std::uint16_t spec_width,
                                   std::uint32_t meta_packed) noexcept {
  if (ext_tap_sink_) {
    if (ext_tap_sink_.emit_device) {
      ext_tap_sink_.emit_device(taps_dev, producer_stream, phase, token_id, pos,
                                spec_accepted, spec_width, meta_packed);
    }
    return;
  }
  if (tap_streamer_) {
    tap_streamer_->emit_device(taps_dev, producer_stream, phase, token_id, pos,
                               spec_accepted, spec_width, meta_packed);
  }
}

void MaskRuntime::taps_emit_tokens(TapPhase phase, std::int32_t pos,
                                   std::span<const std::int32_t> tokens) noexcept {
  if (ext_tap_sink_) {
    if (ext_tap_sink_.emit_tokens) ext_tap_sink_.emit_tokens(phase, pos, tokens);
    return;
  }
  if (tap_streamer_) tap_streamer_->emit_tokens(phase, pos, tokens);
}

void MaskRuntime::taps_emit_logits_from_host(TapPhase phase, std::int32_t token_id,
                                             std::int32_t pos, const float* logits, int vocab_size,
                                             float eff_temp, bool in_thinking) noexcept {
  if (suppress_taps_ || !ext_tap_sink_ || !ext_tap_sink_.emit_logits || !logits || vocab_size <= 0) {
    return;
  }
  double m1 = -std::numeric_limits<double>::infinity();
  double m2 = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < vocab_size; ++i) {
    const double v = static_cast<double>(logits[i]);
    if (!std::isfinite(v)) continue;
    if (v > m1) { m2 = m1; m1 = v; }
    else if (v > m2) { m2 = v; }
  }
  if (!std::isfinite(m1)) return;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int i = 0; i < vocab_size; ++i) {
    const double v = static_cast<double>(logits[i]);
    if (!std::isfinite(v)) continue;
    const double d = v - m1;
    if (d < -40.0) continue;
    const double e = std::exp(d);
    s0 += e;
    s1 += e * d;
    s2 += e * d * d;
  }
  if (!(s0 > 0.0)) return;
  const double inv_s0 = 1.0 / s0;
  const double mu_d = s1 * inv_s0;
  const float H = static_cast<float>(std::max(0.0, std::log(s0) - mu_d));
  const float Vent = static_cast<float>(std::max(0.0, s2 * inv_s0 - mu_d * mu_d));
  const float p1 = static_cast<float>(std::clamp(inv_s0, 0.0, 1.0));
  const float p2 = std::isfinite(m2)
                       ? static_cast<float>(std::clamp(std::exp(m2 - m1) * inv_s0, 0.0, 1.0))
                       : 0.0f;
  const float margin = std::clamp(p1 - p2, 0.0f, 1.0f);
  std::uint32_t flags = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 6) |
                        (in_thinking ? (1u << 5) : 0u);
  float sel_p = std::numeric_limits<float>::quiet_NaN();
  if (token_id >= 0 && token_id < vocab_size && std::isfinite(logits[token_id])) {
    const double ds = static_cast<double>(logits[token_id]) - m1;
    sel_p = static_cast<float>((ds < -60.0) ? 0.0 : std::clamp(std::exp(ds) * inv_s0, 0.0, 1.0));
    flags |= (1u << 4);
  }
  ext_tap_sink_.emit_logits(phase, token_id, pos, H, p1, margin, Vent, eff_temp, sel_p, flags);
}

void MaskRuntime::taps_emit_idle(std::int32_t pos) noexcept {
  if (ext_tap_sink_) {
    if (ext_tap_sink_.emit_idle) ext_tap_sink_.emit_idle(pos);
    return;
  }
  if (tap_streamer_) tap_streamer_->emit_idle(pos);
}

void MaskRuntime::set_lexotomy(const std::vector<std::int32_t>& token_ids,
                               const std::vector<float>& biases) {
  lexotomy_biases_.clear();
  const std::size_t n = std::min(token_ids.size(), biases.size());
  lexotomy_biases_.reserve(n);
  const int V = manifest_.config.text.vocab_size;
  for (std::size_t i = 0; i < n; ++i) {
    if (token_ids[i] >= 0 && token_ids[i] < V && std::isfinite(biases[i]) && biases[i] != 0.0f) {
      lexotomy_biases_.emplace_back(token_ids[i], biases[i]);
    }
  }
}

void MaskRuntime::apply_lexotomy_host(float* logits_row, int vocab_size) const noexcept {
  if (!logits_row || lexotomy_biases_.empty()) return;
  for (const auto& [tid, bias] : lexotomy_biases_) {
    if (tid >= 0 && tid < vocab_size) {
      logits_row[tid] += bias;
    }
  }
}

int MaskRuntime::active_steering_count() const noexcept {
  int cnt = active_ablate_count_;
  for (std::size_t i = 0; i < steering_specs_.size(); ++i) {
    if (i < d_steering_vecs_.size() && d_steering_vecs_[i] != nullptr &&
        std::fabs(steering_specs_[i].strength) >= 1e-5f) {
      ++cnt;
    }
  }
  return cnt;
}

double MaskRuntime::eval_nll(const std::vector<std::int32_t>& tokens) {
  const int N = static_cast<int>(tokens.size());
  if (N < 2) return 0.0;
  const int V = manifest_.config.text.vocab_size;

  struct TapGuard {
    bool& flag;
    bool prev;
    explicit TapGuard(bool& f) : flag(f), prev(f) { flag = true; }
    ~TapGuard() { flag = prev; }
  } guard(suppress_taps_);

  reset_state();
  double total_nll = 0.0;
  const int n_pred = N - 1;
  for (int pos = 0; pos < n_pred; pos += max_head_tok_) {
    const int chunk = std::min(max_head_tok_, n_pred - pos);
    forward_target_tokens(tokens.data() + pos, chunk, pos, nullptr,
                          /*compute_logits=*/true, /*logit_offset=*/0,
                          /*capture_dflash_ctx=*/false);
    for (int i = 0; i < chunk; ++i) {
      const std::int32_t target = tokens[pos + i + 1];
      if (target < 0 || target >= V) continue;
      const float* row = h_logits_.data() + static_cast<std::size_t>(i) * V;
      float mx = row[0];
      for (int v = 1; v < V; ++v) {
        if (row[v] > mx) mx = row[v];
      }
      double sum_e = 0.0;
      for (int v = 0; v < V; ++v) {
        sum_e += std::exp(static_cast<double>(row[v] - mx));
      }
      const double lse = static_cast<double>(mx) + std::log(std::max(sum_e, 1e-30));
      total_nll += (lse - static_cast<double>(row[target]));
    }
  }
  reset_state();
  return total_nll / static_cast<double>(n_pred);
}

std::vector<float> MaskRuntime::project_residuals_to_logits(const float* h_f32, int n_vecs,
                                                            bool apply_final_norm,
                                                            bool apply_softcap) {
  const auto& tc = manifest_.config.text;
  const int H = tc.hidden_size;
  const int V = tc.vocab_size;
  if (!h_f32 || n_vecs <= 0) return {};

  MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  std::vector<float> out(static_cast<std::size_t>(n_vecs) * V, 0.0f);
  const float softcap = apply_softcap ? tc.final_logit_softcapping : 0.0f;

  for (int off = 0; off < n_vecs; off += max_head_tok_) {
    const int chunk = std::min(max_head_tok_, n_vecs - off);
    if (weights_.w4a8_packed()) {
      MASK_CUDA_CHECK(cudaMemcpyAsync(d_x_, h_f32 + static_cast<std::size_t>(off) * H,
                                      static_cast<std::size_t>(chunk) * H * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
      kernels::VecKernelArgs v{};
      v.k = static_cast<std::uint32_t>(H);
      v.res = d_x_;
      v.gamma = apply_final_norm ? weights_.final_norm() : nullptr;
      v.pre_centered = 0u;
      v.codes = act_.codes;
      v.codes_hi = act_.codes_hi;
      v.scale = act_.scale;
      v.gsum = act_.gsum;
      v.code_stride = static_cast<std::uint32_t>(act_.code_stride);
      v.gsum_stride = static_cast<std::uint32_t>(act_.gsum_stride);
      v.act16 = opts_.target_act16 ? 1u : 0u;
      v.eps = tc.rms_norm_eps;
      v.post_eps = tc.post_norm_eps;
      v.raw_seg = 1u;
      v.wide = d_vec_wide_;
      kernels::mask_vec_launch(v, chunk, stream_);

      const auto& hm = weights_.lm_head_mma();
      kernels::w4a8_gemm(hm, act_, 0, chunk, d_y_head_,
                         static_cast<std::size_t>(max_head_tok_) * hm.rows,
                         opts_.target_act16, stream_);
      if (hm.rows == V) {
        kernels::logit_scale_softcap_inplace(d_y_head_, static_cast<std::size_t>(chunk) * V,
                                             tc.output_multiplier, softcap, stream_);
        MASK_CUDA_CHECK(cudaMemcpyAsync(out.data() + static_cast<std::size_t>(off) * V, d_y_head_,
                                        static_cast<std::size_t>(chunk) * V * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream_));
      } else {
        for (int r = 0; r < chunk; ++r) {
          float* row_dev = d_y_head_ + static_cast<std::size_t>(r) * hm.rows;
          kernels::logit_scale_softcap_inplace(row_dev, static_cast<std::size_t>(V),
                                               tc.output_multiplier, softcap, stream_);
          MASK_CUDA_CHECK(cudaMemcpyAsync(out.data() + static_cast<std::size_t>(off + r) * V,
                                          row_dev, static_cast<std::size_t>(V) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
      }
    } else {
      const std::size_t nh = static_cast<std::size_t>(chunk) * H;
      if (h_embed_staging_.size() < nh) h_embed_staging_.resize(nh);
      for (std::size_t i = 0; i < nh; ++i) {
        h_embed_staging_[i] = __float2bfloat16_rn(h_f32[static_cast<std::size_t>(off) * H + i]);
      }
      MASK_CUDA_CHECK(cudaMemcpyAsync(d_h_, h_embed_staging_.data(), nh * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream_));
      const __nv_bfloat16* head_in = d_h_;
      if (apply_final_norm) {
        kernels::rmsnorm_standard(d_h_, weights_.final_norm(), d_norm_, chunk, H,
                                  tc.rms_norm_eps, stream_);
        head_in = d_norm_;
      }
      kernels::linear_forward_f32(cublas_, weights_.lm_head(), head_in, d_logits_, chunk,
                                  &qws_, stream_);
      kernels::logit_scale_softcap_inplace(d_logits_, static_cast<std::size_t>(chunk) * V,
                                           tc.output_multiplier, softcap, stream_);
      MASK_CUDA_CHECK(cudaMemcpyAsync(out.data() + static_cast<std::size_t>(off) * V, d_logits_,
                                      static_cast<std::size_t>(chunk) * V * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
    }
  }
  MASK_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return out;
}

void MaskRuntime::extract_perturbed_layer(
    const std::vector<std::int32_t>& tokens,
    int inject_after_layer, int dst_layer, int tok_pos,
    const std::vector<float>& delta_vec, float eps,
    bool capture_dst_all_pos, bool capture_last_logits,
    std::vector<float>* out_dst_all_f32,
    std::vector<float>* out_logits_f32) {
  if (tokens.empty()) return;
  const auto& tc = manifest_.config.text;
  const int H = tc.hidden_size;
  const int L = tc.num_hidden_layers;
  const int V = tc.vocab_size;
  const int T = static_cast<int>(tokens.size());

  MASK_CUDA_CHECK(cudaSetDevice(device_id_));
  bool use_patch = (!delta_vec.empty() && static_cast<int>(delta_vec.size()) == H &&
                    tok_pos >= 0 && tok_pos < T && eps != 0.0f);
  if (use_patch) {
    if (!d_patch_vec_) {
      MASK_CUDA_CHECK(cudaMalloc(&d_patch_vec_, static_cast<std::size_t>(H) * sizeof(float)));
    }
    MASK_CUDA_CHECK(cudaMemcpyAsync(d_patch_vec_, delta_vec.data(),
                                    static_cast<std::size_t>(H) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_));
  }

  struct TapGuard {
    bool& sup;
    bool prev;
    explicit TapGuard(bool& s) : sup(s), prev(s) { sup = true; }
    ~TapGuard() { sup = prev; }
  } guard(suppress_taps_);

  const int clamped_dst = std::clamp(dst_layer, 0, L - 1);
  const int stop_l = capture_last_logits ? -1 : clamped_dst;
  std::vector<int> cap_layers;
  std::vector<std::vector<std::uint16_t>> cap_bf16;
  if (capture_dst_all_pos) {
    cap_layers.push_back(clamped_dst);
    cap_bf16.resize(1);
  }

  reset_state();
  for (int pos = 0; pos < T; pos += max_chunk_) {
    const int chunk = std::min(max_chunk_, T - pos);
    const bool is_last = (pos + chunk == T);
    ResidualPatch p{};
    const ResidualPatch* pp = nullptr;
    if (use_patch && tok_pos >= pos && tok_pos < pos + chunk) {
      p.block_idx = std::clamp(inject_after_layer, -1, L - 1);
      p.tok_slot = tok_pos - pos;
      p.d_unit_vec = d_patch_vec_;
      p.scale = eps;
      p.blend = 1.0f;
      p.additive = true;
      pp = &p;
    }
    forward_target_tokens(tokens.data() + pos, chunk, pos, nullptr,
                          /*compute_logits=*/capture_last_logits && is_last,
                          /*logit_offset=*/chunk - 1,
                          /*capture_dflash_ctx=*/false,
                          /*stop_after_layer=*/stop_l,
                          capture_dst_all_pos ? &cap_layers : nullptr,
                          capture_dst_all_pos ? &cap_bf16 : nullptr,
                          /*emit_live_taps=*/false, pp);
  }

  if (capture_dst_all_pos && out_dst_all_f32) {
    const auto& raw = cap_bf16[0];
    out_dst_all_f32->resize(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      __nv_bfloat16 b;
      std::memcpy(&b, &raw[i], 2);
      (*out_dst_all_f32)[i] = __bfloat162float(b);
    }
  }
  if (capture_last_logits && out_logits_f32) {
    out_logits_f32->assign(h_logits_.begin(), h_logits_.begin() + V);
  }
  reset_state();
}

}  // namespace mask
