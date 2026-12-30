#include "model/runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unistd.h>

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include "kernels/attn/attn.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/paley_rht.cuh"
#include "kernels/common/rtr.cuh"
#include "kernels/hc/hc.h"

namespace whalord {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t fnv1a64_update(std::uint64_t h, const void* data, std::size_t n) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<std::uint8_t>(p[i]);
    h *= kFnvPrime;
  }
  return h;
}

float effective_yarn_rope_factor(const DeepSeekV41Config& cfg, std::size_t max_ctx) noexcept {
  float factor = cfg.rope_factor;
  if (cfg.original_seq_len > 0) {
    const std::size_t native_span =
        static_cast<std::size_t>(cfg.original_seq_len) *
        static_cast<std::size_t>(std::max(1.0f, cfg.rope_factor));
    if (max_ctx > native_span) {
      factor = std::ceil(static_cast<float>(max_ctx) / static_cast<float>(cfg.original_seq_len));
    }
  }
  return factor;
}

template <typename T>
std::uint64_t fnv1a64_val(std::uint64_t h, const T& v) noexcept {
  return fnv1a64_update(h, &v, sizeof(T));
}

struct WhkvHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t n_layers;
  std::uint32_t window_size;
  std::uint32_t head_dim;
  std::uint32_t index_head_dim;
  std::uint32_t n_kv_sources;
  std::uint32_t n_tokens;
  std::uint32_t reserved;
  std::uint64_t model_hash;
  std::uint64_t steer_hash;
  std::uint64_t tokens_hash;
  std::uint32_t ratios[4];
  std::uint32_t n_rows[4];
};
static_assert(sizeof(WhkvHeader) == 96, "WhkvHeader must be 96 bytes");

std::string hex16(std::uint64_t v) {
  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0') << v;
  return oss.str();
}

std::uint64_t whkv_expected_file_bytes(const WhkvHeader& hdr) noexcept {
  std::uint64_t total = sizeof(WhkvHeader);
  total += static_cast<std::uint64_t>(hdr.n_tokens) * sizeof(std::int32_t);  // tokens
  total += static_cast<std::uint64_t>(hdr.n_tokens) * sizeof(std::int32_t);  // engram_history
  total += static_cast<std::uint64_t>(hdr.n_layers) * hdr.window_size * hdr.head_dim * sizeof(float);
  total += 4ULL * 2ULL * hdr.head_dim * sizeof(float);  // comp_state_kv
  total += 4ULL * 2ULL * hdr.head_dim * sizeof(float);  // comp_state_sc
  for (std::uint32_t s = 0; s < hdr.n_kv_sources && s < 4; ++s) {
    const std::uint64_t nr = hdr.n_rows[s];
    total += nr * hdr.head_dim * sizeof(std::int8_t);
    total += nr * sizeof(float);
    total += nr * hdr.index_head_dim * sizeof(std::int8_t);
    total += nr * sizeof(float);
  }
  return total;
}

__global__ void repeat_4_streams_batch_kernel(
    const float* __restrict__ src,  // [K, D]
    float* __restrict__ dst,        // [K, 4, D]
    int K,
    int D) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= K || d >= D) return;
  const float v = src[static_cast<std::size_t>(b) * D + d];
  float* out = dst + static_cast<std::size_t>(b) * 4ULL * D;
  out[0 * D + d] = v;
  out[1 * D + d] = v;
  out[2 * D + d] = v;
  out[3 * D + d] = v;
}

__global__ void mean_4_streams_batch_kernel(
    const float* __restrict__ h,   // [K, 4, D]
    float* __restrict__ dst,       // [K, 3 * D]
    int slot_012,                  // 0, 1, or 2
    int K,
    int D) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= K || d >= D) return;
  const float* hb = h + static_cast<std::size_t>(b) * 4ULL * D;
  const float m = 0.25f * (hb[0 * D + d] + hb[1 * D + d] + hb[2 * D + d] + hb[3 * D + d]);
  dst[static_cast<std::size_t>(b) * 3ULL * D + static_cast<std::size_t>(slot_012) * D + d] = m;
}

__global__ void mean_4_streams_to_f32_kernel(
    const float* __restrict__ h,   // [K, 4, D]
    float* __restrict__ dst,       // [K, D]
    int K,
    int D) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= K || d >= D) return;
  const float* hb = h + static_cast<std::size_t>(b) * 4ULL * D;
  dst[static_cast<std::size_t>(b) * D + d] =
      0.25f * (hb[0 * D + d] + hb[1 * D + d] + hb[2 * D + d] + hb[3 * D + d]);
}

__global__ void cast_bf16_to_f32_kernel(
    const std::uint16_t* __restrict__ src,
    float* __restrict__ dst,
    std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (i < n) {
    __nv_bfloat16 b;
    std::memcpy(&b, src + i, sizeof(b));
    dst[i] = __bfloat162float(b);
  }
}

__global__ void cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    std::uint16_t* __restrict__ dst,
    std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (i < n) {
    const __nv_bfloat16 b = __float2bfloat16(src[i]);
    std::memcpy(dst + i, &b, sizeof(b));
  }
}

std::size_t read_host_mem_available_bytes() noexcept {
  std::ifstream ifs("/proc/meminfo");
  std::string key;
  std::size_t kb = 0;
  std::string unit;
  while (ifs >> key >> kb >> unit) {
    if (key == "MemAvailable:") return kb * 1024ULL;
  }
  return 8ULL * 1024ULL * 1024ULL * 1024ULL;
}

__global__ void scale_vec_inplace_kernel(float* __restrict__ x, float s, int N) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < N) x[i] *= s;
}

__global__ void copy_vec_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int N) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int n4 = N >> 2;
  if (i < n4) {
    reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
  }
}

__global__ void fill_iota_and_cand_bitcand_kernel(
    int* __restrict__ topk_out, std::uint8_t* __restrict__ cand_bits_out, int N) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < N) {
    topk_out[i] = i;
  }
  if (cand_bits_out) {
    const int n_bytes = (N + 7) >> 3;
    if (i < n_bytes) {
      std::uint8_t byte = 0xFFu;
      if ((i + 1) * 8 > N) {
        byte = static_cast<std::uint8_t>((1u << (N - i * 8)) - 1u);
      }
      cand_bits_out[i] = byte;
    }
  }
}

__global__ void add_steering_4stream_kernel(
    float* __restrict__ h,           // [K, 4, D]
    const float* __restrict__ delta, // [4, D]
    int K,
    int D) {
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int n4 = 4 * D;
  if (b >= K || idx >= n4) return;
  h[static_cast<std::size_t>(b) * n4 + idx] += delta[idx];
}

// Per-token, per-stream live RMS-matched additive steering for DeepSeek-V4.1's 4-stream HC residual:
// Computes each stream's live coordinate RMS and adds `rms * delta[s, :]`, making steering strength
// invariant across DeepSeek-V4.1's L19->L24 residual norm phase transition!
__global__ void add_steering_rms_matched_4stream_kernel(
    float* __restrict__ h,           // [K, 4, D]
    const float* __restrict__ delta, // [4, D]
    int K,
    int D) {
  const int s = static_cast<int>(blockIdx.x);  // 0..3
  const int b = static_cast<int>(blockIdx.y);  // 0..K-1
  if (b >= K || s >= 4) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* hs = h + (static_cast<std::size_t>(b) * 4ULL + static_cast<std::size_t>(s)) * static_cast<std::size_t>(D);
  const float* ds = delta + static_cast<std::size_t>(s) * static_cast<std::size_t>(D);

  float sq = 0.0f;
  if ((D & 3) == 0) {
    const float4* h4 = reinterpret_cast<const float4*>(hs);
    const int d4 = D >> 2;
    for (int i = tid; i < d4; i += 256) {
      const float4 hv = h4[i];
      sq = fmaf(hv.x, hv.x, sq);
      sq = fmaf(hv.y, hv.y, sq);
      sq = fmaf(hv.z, hv.z, sq);
      sq = fmaf(hv.w, hv.w, sq);
    }
  } else {
    for (int i = tid; i < D; i += 256) sq = fmaf(hs[i], hs[i], sq);
  }

  __shared__ float sm[8];
  __shared__ float sm_rms;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  if (lane == 0) sm[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    sm_rms = sqrtf(tot / static_cast<float>(D) + 1e-6f);
  }
  __syncthreads();
  const float rms = sm_rms;
  // Never perturb DeepSeek-V4.1's BOS attention sink (CoordRMS ~77-160 vs 0.13-1.2 on content tokens)
  if (rms > 10.0f) return;

  if ((D & 3) == 0) {
    float4* h4 = reinterpret_cast<float4*>(hs);
    const float4* d4p = reinterpret_cast<const float4*>(ds);
    const int d4 = D >> 2;
    for (int i = tid; i < d4; i += 256) {
      float4 hv = h4[i];
      const float4 dv = d4p[i];
      hv.x = fmaf(rms, dv.x, hv.x);
      hv.y = fmaf(rms, dv.y, hv.y);
      hv.z = fmaf(rms, dv.z, hv.z);
      hv.w = fmaf(rms, dv.w, hv.w);
      h4[i] = hv;
    }
  } else {
    for (int i = tid; i < D; i += 256) hs[i] = fmaf(rms, ds[i], hs[i]);
  }
}

// Single-block per-stream RMS-matched 4-stream HC residual patch for Patchscopes / SelfIE decoding.
// Matches each of the 4 Hyper-Connection streams' live RMS norm so patching never causes norm shock.
__global__ void patch_4stream_rms_matched_f32_kernel(
    float* __restrict__ h,               // [K, 4, D]
    const float* __restrict__ unit_vec,  // [D] unit-RMS FP32 vector
    int tok_slot, int D, int num_streams, float scale, float blend) {
  __shared__ float smem[256];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t tok_base =
      static_cast<std::size_t>(tok_slot) * static_cast<std::size_t>(num_streams) * static_cast<std::size_t>(D);
  for (int s = 0; s < num_streams; ++s) {
    float* st = h + tok_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(D);
    float local_sq = 0.0f;
    for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
      const float v = st[i];
      local_sq += v * v;
    }
    smem[tid] = local_sq;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float rms = sqrtf(smem[0] / static_cast<float>(D) + 1e-6f);
    const float gain = rms * scale;
    const float keep = 1.0f - blend;
    for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
      st[i] = keep * st[i] + blend * (unit_vec[i] * gain);
    }
    __syncthreads();
  }
}

__global__ void patch_4stream_additive_f32_kernel(
    float* __restrict__ h,                // [K, 4, D]
    const float* __restrict__ delta_vec,  // [D] FP32 direction
    int tok_slot, int D, int num_streams, float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t tok_base =
      static_cast<std::size_t>(tok_slot) * static_cast<std::size_t>(num_streams) * static_cast<std::size_t>(D);
  for (int s = 0; s < num_streams; ++s) {
    float* st = h + tok_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(D);
    for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
      st[i] = fmaf(scale, delta_vec[i], st[i]);
    }
  }
}

__global__ void capture_tap_mean4_bf16_kernel(
    const float* __restrict__ h_last_4d,  // [4, D]
    std::uint16_t* __restrict__ dst_bf16, // [D]
    int D) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  const float m = 0.25f * (h_last_4d[0 * D + d] + h_last_4d[1 * D + d] +
                           h_last_4d[2 * D + d] + h_last_4d[3 * D + d]);
  const __nv_bfloat16 bf = __float2bfloat16(m);
  dst_bf16[d] = *reinterpret_cast<const std::uint16_t*>(&bf);
}

__global__ void capture_tap_vec_bf16_kernel(
    const float* __restrict__ x_last_d,   // [D]
    std::uint16_t* __restrict__ dst_bf16, // [D]
    int D) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  const __nv_bfloat16 bf = __float2bfloat16(x_last_d[d]);
  dst_bf16[d] = *reinterpret_cast<const std::uint16_t*>(&bf);
}

inline std::uint16_t host_f32_to_bf16(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const std::uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>((u + round_bias) >> 16);
}

inline float host_bf16_to_f32(std::uint16_t b) noexcept {
  std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

int kv_source_slot(const DeepSeekV41Config& cfg, int lid) {
  for (std::size_t i = 0; i < cfg.kv_source_layer_ids.size(); ++i) {
    if (cfg.kv_source_layer_ids[i] == lid) return static_cast<int>(i);
  }
  return -1;
}

// Compute filtered probability distribution p(x) for lossless T>0 sampling & rejection verification.
// Fast 1-pass threshold pre-filter avoids O(V log V) sort of 129,280 logits (~0.25 ms vs ~10 ms!).
void compute_filtered_probs(
    const float* logits,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    std::vector<int>& out_ids,
    std::vector<double>& out_probs) {
  const float eff_t = std::max(temperature, 1e-5f);
  const float inv_t = 1.0f / eff_t;
  const int k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;

  float raw_mx = -1e38f;
  for (int i = 0; i < vocab_size; ++i) {
    if (logits[i] > raw_mx) raw_mx = logits[i];
  }
  // Keep only tokens within 16 nats of max (prob >= 1.1e-7 * p_max); almost always < 300 tokens!
  const float cutoff = raw_mx - 16.0f * eff_t;
  out_ids.clear();
  out_ids.reserve(512);
  for (int i = 0; i < vocab_size; ++i) {
    if (logits[i] >= cutoff) out_ids.push_back(i);
  }
  if (out_ids.empty()) {
    out_ids.resize(static_cast<std::size_t>(vocab_size));
    std::iota(out_ids.begin(), out_ids.end(), 0);
  }
  const std::size_t keep_k = std::min<std::size_t>(static_cast<std::size_t>(k), out_ids.size());
  if (keep_k < out_ids.size()) {
    std::partial_sort(out_ids.begin(), out_ids.begin() + static_cast<std::ptrdiff_t>(keep_k), out_ids.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    out_ids.resize(keep_k);
  } else {
    std::sort(out_ids.begin(), out_ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
  }
  const float mx = logits[out_ids[0]] * inv_t;
  out_probs.resize(out_ids.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < out_ids.size(); ++i) {
    out_probs[i] = std::exp(static_cast<double>(logits[out_ids[i]] * inv_t - mx));
    sum += out_probs[i];
  }
  double cum = 0.0;
  std::size_t keep = out_ids.size();
  for (std::size_t i = 0; i < out_ids.size(); ++i) {
    out_probs[i] /= sum;
    cum += out_probs[i];
    if (cum >= static_cast<double>(top_p)) {
      keep = i + 1;
      break;
    }
  }
  out_ids.resize(keep);
  out_probs.resize(keep);
  const double inv_cum = 1.0 / std::max(cum, 1e-30);
  for (double& p : out_probs) p *= inv_cum;
}

}  // namespace

DeepSeekV41Runtime::DeepSeekV41Runtime(const ManifestInfo& manifest, const RuntimeOptions& opts)
    : manifest_(manifest),
      opts_(opts),
      device_selector_(opts.device_id),
      compute_stream_(cudaStreamNonBlocking),
      copy_stream_(cudaStreamNonBlocking),
      copy_done_ev_(cudaEventDisableTiming),
      staging_free_ev_(cudaEventDisableTiming) {
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));

  // 1. Load compact dense spine (~4.46 GB VRAM) + mmap embed.bin (0 GB VRAM).
  spine_.load(manifest_);

  // 2. Allocate KV/activation state + RoPE tables on main GPU first.
  allocate_state();

  // 3. Optionally load 3-layer DSpark block-5 drafter (4.12 GB VRAM) on main GPU OR dedicated second GPU!
  if (opts_.enable_dspark) {
    std::string dp = opts_.dspark_path;
    if (dp.empty()) {
      const auto cand = std::filesystem::path(manifest_.root_dir) / "dspark" / "dspark_rtr2.safetensors";
      if (std::filesystem::exists(cand)) dp = cand.string();
    }
    if (!dp.empty() && std::filesystem::exists(dp)) {
      const int ddev = (opts_.dspark_device_id >= 0) ? opts_.dspark_device_id : opts_.device_id;
      const auto& cfg = manifest_.config;
      if (ddev != opts_.device_id) {
        auto h_inv_freq_win = kernels::precompute_yarn_inv_freq_host(
            cfg.qk_rope_head_dim, 0, cfg.rope_theta, 1.0f, cfg.beta_fast, cfg.beta_slow);
        dspark_.load(dp, cfg, ddev, h_inv_freq_win.data(), h_inv_freq_win.size());
        const std::size_t head_codes_bytes =
            static_cast<std::size_t>(cfg.vocab_size) * static_cast<std::size_t>((cfg.dim >> 2) * 3);
        const std::size_t head_scales_bytes = static_cast<std::size_t>(cfg.vocab_size) * sizeof(__half);
        dspark_.bind_cross_gpu_head(
            spine_.head_codes, head_codes_bytes,
            spine_.head_scales, head_scales_bytes,
            spine_.cb_lm6, 64ULL * sizeof(float),
            spine_.sign_5120, spine_.paley_5120, opts_.device_id);
      } else {
        dspark_.load(dp, cfg, ddev);
      }
      WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    }
  }

  // 3B. Optional Tier 1B Remote L1 Expert Co-Processor on secondary GPU (e.g. sidecar GPU!)
  if (opts_.enable_sidecar_l1) {
    init_sidecar_l1();
  }

  // 4. Initialize 3-tier Size-Classed Zero-Thrash Hybrid Expert Cache with automatic OS/desktop safety clamps!
  ExpertCacheConfig ccfg;
  ccfg.main_device_id = opts_.device_id;
  ccfg.sidecar_device_id = side_l1_active_ ? side_l1_dev_ : -1;
  ccfg.sidecar_l1_bytes = side_l1_active_ ? side_l1_bytes_ : 0ULL;
  ccfg.l1_vram_bytes = opts_.l1_vram_bytes;
  ccfg.l2_ram_bytes = opts_.l2_ram_bytes;
  // Tighter L1 staging ring for single-token decode (192 MiB = ~17 misses/layer) vs spec (448 MiB),
  // reclaiming +450 MiB (~43 permanent L1 slots!) for non-spec decode!
  ccfg.l1_staging_bytes = opts_.enable_dspark ? (448ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);

  // Guard 1: Pack primary GPU VRAM tightly (leave 512 MiB compositor safety headroom).
  {
    std::size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
      constexpr std::size_t kDesktopVramReserve = 512ULL * 1024ULL * 1024ULL;  // 512 MiB
      const std::size_t max_safe_l1 = (free_vram > kDesktopVramReserve)
          ? (free_vram - kDesktopVramReserve)
          : (256ULL * 1024ULL * 1024ULL);
      if (ccfg.l1_vram_bytes > max_safe_l1) {
        std::cerr << "[whalord] Safety clamp: L1 VRAM "
                  << (static_cast<double>(ccfg.l1_vram_bytes) / static_cast<double>(1ULL << 30)) << " GiB -> "
                  << (static_cast<double>(max_safe_l1) / static_cast<double>(1ULL << 30))
                  << " GiB (free=" << (static_cast<double>(free_vram) / static_cast<double>(1ULL << 30))
                  << " GiB, preserving 0.5 GiB compositor headroom)\n";
        ccfg.l1_vram_bytes = max_safe_l1;
      }
    }
  }

  // Guard 2: Maximize L2 pinned host RAM (up to MemAvailable - 4 GiB or 78% of MemTotal)
  // to keep as many warm experts in RAM as possible and minimize NVMe reads!
  {
    std::ifstream mf("/proc/meminfo");
    std::size_t mem_avail_kb = 0, mem_total_kb = 0;
    std::string line;
    while (std::getline(mf, line)) {
      std::istringstream iss(line);
      std::string key;
      std::size_t val = 0;
      if (iss >> key >> val) {
        if (key == "MemAvailable:") mem_avail_kb = val;
        else if (key == "MemTotal:") mem_total_kb = val;
      }
    }
    if (mem_avail_kb > 0) {
      const std::size_t avail_bytes = mem_avail_kb * 1024ULL;
      const std::size_t total_bytes = mem_total_kb * 1024ULL;
      constexpr std::size_t kHostRamReserve = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB unpinned OS reserve
      std::size_t max_safe_l2 = (avail_bytes > kHostRamReserve) ? (avail_bytes - kHostRamReserve) : 0ULL;
      if (total_bytes > 0) {
        const std::size_t total_cap = static_cast<std::size_t>(static_cast<double>(total_bytes) * 0.78);
        max_safe_l2 = std::min(max_safe_l2, total_cap);
      }
      if (ccfg.l2_ram_bytes > max_safe_l2) {
        std::cerr << "[whalord] Safety clamp: L2 pinned RAM "
                  << (static_cast<double>(ccfg.l2_ram_bytes) / static_cast<double>(1ULL << 30)) << " GiB -> "
                  << (static_cast<double>(max_safe_l2) / static_cast<double>(1ULL << 30))
                  << " GiB (MemAvailable=" << (static_cast<double>(avail_bytes) / static_cast<double>(1ULL << 30))
                  << " GiB, preserving 4 GiB OS/desktop headroom)\n";
        ccfg.l2_ram_bytes = max_safe_l2;
      }
    }
  }

  ccfg.enable_cuda_l1 = true;
  ccfg.profile_hits = opts_.profile_hot_experts;
  cache_ = std::make_unique<HybridExpertCache>(manifest_, ccfg);
  cache_->preload_pinned_l1(copy_stream_);

  // 5. Open FP4 Engram tables (0 GB VRAM!) if present and enabled.
  if (opts_.enable_engram) {
    std::string ed = manifest_.engram_dir;
    if (ed.empty() || !std::filesystem::exists(std::filesystem::path(ed) / "layer_1_weight.bin")) {
      const auto alt = std::filesystem::path(manifest_.root_dir).parent_path() /
                       "DeepSeek-V4.1-Flash-1214-LookAtMyQuant-engram-fp4";
      if (std::filesystem::exists(alt / "layer_1_weight.bin")) ed = alt.string();
    }
    if (!ed.empty() && std::filesystem::exists(std::filesystem::path(ed) / "layer_1_weight.bin")) {
      engram_store_.open(ed);
    }
  }

  // 6. Initialize optional live AF_UNIX ITAP/ITOK telemetry streamer & R/S-lens pack.
  if (!opts_.tap_socket.empty()) {
    tap_streamer_ = std::make_unique<TapStreamer>(opts_.tap_socket, manifest_.config.dim, num_live_taps_);
  }
  neuron_lens_enabled_ = opts_.neuron_lens;
  if (!opts_.rs_lens_path.empty() && std::filesystem::exists(opts_.rs_lens_path)) {
    try {
      rs_lens_.load(opts_.rs_lens_path, manifest_.config.n_layers, manifest_.config.dim);
      neuron_lens_enabled_ = true;
    } catch (...) {
      // Non-fatal: server stays healthy in direct logit mode
    }
  }

  // Compute model geometry + weight-tier fingerprint for persistent .whkv disk KV prefix cache!
  {
    const auto& cfg = manifest_.config;
    std::uint64_t mh = kFnvOffset;
    mh = fnv1a64_update(mh, manifest_.name.data(), manifest_.name.size());
    mh = fnv1a64_val(mh, cfg.n_layers);
    mh = fnv1a64_val(mh, cfg.dim);
    mh = fnv1a64_val(mh, cfg.head_dim);
    mh = fnv1a64_val(mh, cfg.index_head_dim);
    mh = fnv1a64_val(mh, cfg.window_size);
    mh = fnv1a64_val(mh, cfg.vocab_size);
    const std::uint8_t eng = opts_.enable_engram ? 1u : 0u;
    mh = fnv1a64_val(mh, eng);
    for (int lid : cfg.kv_source_layer_ids) mh = fnv1a64_val(mh, lid);
    for (int r : cfg.compress_ratios) mh = fnv1a64_val(mh, r);
    // Keep <= 1M .whkv caches 100% compatible; separate 2M/4M caches when dynamic YaRN scales rope_factor!
    const float eff_rf = effective_yarn_rope_factor(cfg, opts_.max_ctx);
    if (eff_rf != cfg.rope_factor) {
      mh = fnv1a64_val(mh, eff_rf);
    }
    model_hash_ = mh;
    steer_hash_ = 0;
  }

  reset_sequence();
}

DeepSeekV41Runtime::~DeepSeekV41Runtime() { free_state(); }

std::size_t DeepSeekV41Runtime::estimate_kv_vram_bytes(std::size_t cap_tokens) const noexcept {
  const auto& cfg = manifest_.config;
  std::size_t total = 0;
  for (std::size_t s = 0; s < cfg.kv_source_layer_ids.size() && s < 4; ++s) {
    const int lid = cfg.kv_source_layer_ids[s];
    const int ratio = std::max(1, cfg.compress_ratios[lid]);
    const std::size_t cap = (cap_tokens + static_cast<std::size_t>(ratio) - 1) / static_cast<std::size_t>(ratio);
    total += cap * (static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t) + sizeof(float));
    total += cap * (static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t) + sizeof(float));
  }
  total += static_cast<std::size_t>(kMaxBatch) * kernels::cand_bitset_bytes(cap_tokens);
  total += std::max<std::size_t>(cap_tokens, 4194304ULL) * sizeof(float);
  total += static_cast<std::size_t>(kMaxBatch) * static_cast<std::size_t>(cfg.index_topk) * sizeof(int);
  if (kv_sidecar_active_) {
    const std::size_t kmax = static_cast<std::size_t>(kMaxBatch);
    const std::size_t gather_slots = 2ULL * static_cast<std::size_t>(kSideGatherChunk) *
                                     static_cast<std::size_t>(cfg.index_topk);
    total += kmax * static_cast<std::size_t>(cfg.index_n_heads) * static_cast<std::size_t>(cfg.index_head_dim) * sizeof(float);
    total += kmax * static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float);
    total += gather_slots * (static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t) + sizeof(float));
  }
  return total;
}

std::size_t DeepSeekV41Runtime::kv_vram_bytes() const noexcept {
  return estimate_kv_vram_bytes(kv_cap_tokens_);
}

void DeepSeekV41Runtime::init_sidecar_l1() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) return;

  int cand = kv_sidecar_active_ ? kv_dev_ : opts_.kv_device_id;
  if (cand < 0 || cand >= dev_count || cand == opts_.device_id) {
    cand = -1;
    for (int d = 0; d < dev_count; ++d) {
      if (d != opts_.device_id) {
        cand = d;
        break;
      }
    }
  }
  if (cand < 0 || cand == opts_.device_id) return;

  // Query live free VRAM on secondary GPU and reserve full future INT8 KV growth (up to max_ctx!) + 640 MiB margin.
  WHALORD_CUDA_CHECK(cudaSetDevice(cand));
  std::size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
    cudaSetDevice(opts_.device_id);
    return;
  }
  const std::size_t cur_kv = (kv_sidecar_active_ && cand == kv_dev_) ? kv_vram_bytes() : 0ULL;
  const std::size_t max_kv = (kv_sidecar_active_ && cand == kv_dev_) ? estimate_kv_vram_bytes(opts_.max_ctx) : 0ULL;
  const std::size_t future_kv_growth = (max_kv > cur_kv) ? (max_kv - cur_kv) : 0ULL;
  constexpr std::size_t kSidecarSafetyReserve = 640ULL * 1024ULL * 1024ULL;
  const std::size_t total_reserve = future_kv_growth + kSidecarSafetyReserve;
  if (free_vram <= total_reserve + (256ULL * 1024ULL * 1024ULL)) {
    std::cerr << "[whalord] Sidecar L1 disabled on GPU " << cand
              << " (free=" << (static_cast<double>(free_vram) / static_cast<double>(1ULL << 30))
              << " GiB, reserved for max_ctx KV+headroom="
              << (static_cast<double>(total_reserve) / static_cast<double>(1ULL << 30)) << " GiB)\n";
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    return;
  }

  std::size_t max_safe = (free_vram - total_reserve) & ~((16ULL << 20) - 1ULL);
  std::size_t target = (opts_.sidecar_l1_bytes > 0) ? opts_.sidecar_l1_bytes : max_safe;
  if (target > max_safe) {
    std::cerr << "[whalord] Safety clamp: Sidecar L1 GPU " << cand << " "
              << (static_cast<double>(target) / static_cast<double>(1ULL << 30)) << " GiB -> "
              << (static_cast<double>(max_safe) / static_cast<double>(1ULL << 30))
              << " GiB (preserving " << (static_cast<double>(future_kv_growth) / static_cast<double>(1ULL << 30))
              << " GiB for " << opts_.max_ctx << "-tok INT8 KV + 0.625 GiB margin)\n";
    target = max_safe;
  }

  const auto& cfg = manifest_.config;
  const std::size_t KSIDE = static_cast<std::size_t>(kMaxSideL1Batch);
  const std::size_t KSPEC = static_cast<std::size_t>(kMaxSpecBatch);
  const std::size_t D = static_cast<std::size_t>(cfg.dim);
  const std::size_t I = static_cast<std::size_t>(cfg.moe_inter_dim);

  // Mirror tiny Cold-RTR codebooks (5 x 16 KiB) + Paley-2304 (20.25 KiB) + sign_2304 (9 KiB) = 109.25 KiB onto sidecar!
  const auto& main_cbs = spine_.rtr_codebooks();
  constexpr std::size_t kCbBytes = 4096ULL * sizeof(float);
  const std::size_t kPaleyInterBytes = 72ULL * 72ULL * sizeof(float);
  const std::size_t kSignInterBytes = I * sizeof(float);
  const std::size_t slab_bytes = 5ULL * kCbBytes + kPaleyInterBytes + kSignInterBytes + 2048ULL;
  std::vector<std::uint8_t> h_cb_buf(slab_bytes, 0);

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  auto copy_from_main = [&](const float* src, std::size_t off, std::size_t nbytes) -> bool {
    if (!src) return false;
    WHALORD_CUDA_CHECK(cudaMemcpy(h_cb_buf.data() + off, src, nbytes, cudaMemcpyDeviceToHost));
    return true;
  };
  const std::size_t off_r2 = 0;
  const std::size_t off_r2p5 = off_r2 + kCbBytes;
  const std::size_t off_r3 = off_r2p5 + kCbBytes;
  const std::size_t off_r3p5 = off_r3 + kCbBytes;
  const std::size_t off_r4 = off_r3p5 + kCbBytes;
  const std::size_t off_paley = off_r4 + kCbBytes;
  const std::size_t off_sign = off_paley + kPaleyInterBytes;
  const bool has_r2 = copy_from_main(main_cbs.cb_rtr2, off_r2, kCbBytes);
  const bool has_r2p5 = copy_from_main(main_cbs.cb_rtr2p5, off_r2p5, kCbBytes);
  const bool has_r3 = copy_from_main(main_cbs.cb_rtr3, off_r3, kCbBytes);
  const bool has_r3p5 = copy_from_main(main_cbs.cb_rtr3p5, off_r3p5, kCbBytes);
  const bool has_r4 = copy_from_main(main_cbs.cb_rtr4, off_r4, kCbBytes);
  const bool has_paley = copy_from_main(main_cbs.paley_inter, off_paley, kPaleyInterBytes);
  const bool has_sign = copy_from_main(main_cbs.sign_scale_inter, off_sign, kSignInterBytes);

  // Allocate main-GPU receive buffer + portable+mapped pinned bounce buffers (sized for K < 16 decode batches!).
  WHALORD_CUDA_CHECK(cudaMalloc(&d_remote_out_main_, KSIDE * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_x_rot_bounce_, KSIDE * D * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_sub_out_bounce_, KSIDE * D * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));

  // Allocate sidecar streams, event, mirrored codebooks, and workspace on secondary GPU!
  WHALORD_CUDA_CHECK(cudaSetDevice(cand));
  WHALORD_CUDA_CHECK(cudaHostGetDevicePointer(&d_x_rot_mapped_side_, h_x_rot_bounce_, 0));
  WHALORD_CUDA_CHECK(cudaHostGetDevicePointer(&d_sub_out_mapped_side_, h_sub_out_bounce_, 0));
  WHALORD_CUDA_CHECK(cudaStreamCreateWithFlags(&side_compute_stream_, cudaStreamNonBlocking));
  WHALORD_CUDA_CHECK(cudaStreamCreateWithFlags(&side_copy_stream_, cudaStreamNonBlocking));
  WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&side_copy_done_ev_, cudaEventDisableTiming));
  WHALORD_CUDA_CHECK(cudaMalloc(&side_cb_slab_, slab_bytes));
  WHALORD_CUDA_CHECK(cudaMemcpy(side_cb_slab_, h_cb_buf.data(), slab_bytes, cudaMemcpyHostToDevice));

  auto* sb = static_cast<std::uint8_t*>(side_cb_slab_);
  side_rtr_cbs_.cb_rtr2 = has_r2 ? reinterpret_cast<const float*>(sb + off_r2) : nullptr;
  side_rtr_cbs_.cb_rtr2p5 = has_r2p5 ? reinterpret_cast<const float*>(sb + off_r2p5) : nullptr;
  side_rtr_cbs_.cb_rtr3 = has_r3 ? reinterpret_cast<const float*>(sb + off_r3) : nullptr;
  side_rtr_cbs_.cb_rtr3p5 = has_r3p5 ? reinterpret_cast<const float*>(sb + off_r3p5) : nullptr;
  side_rtr_cbs_.cb_rtr4 = has_r4 ? reinterpret_cast<const float*>(sb + off_r4) : nullptr;
  side_rtr_cbs_.paley_inter = has_paley ? reinterpret_cast<const float*>(sb + off_paley) : nullptr;
  side_rtr_cbs_.sign_scale_inter = has_sign ? reinterpret_cast<const float*>(sb + off_sign) : nullptr;

  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_rot_side_, KSIDE * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_sub_out_side_, KSIDE * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&side_moe_ws_.act_buf, KSPEC * I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&side_moe_ws_.act_rot_buf, KSPEC * I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&side_moe_ws_.out_buf, D * sizeof(float)));

  side_l1_dev_ = cand;
  side_l1_bytes_ = target;
  side_l1_active_ = true;

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
}

void DeepSeekV41Runtime::ensure_kv_capacity(std::size_t needed_tokens) {
  if (needed_tokens <= kv_cap_tokens_) return;
  if (needed_tokens > opts_.max_ctx) {
    throw std::runtime_error(
        "Context length (" + std::to_string(needed_tokens) +
        " tokens) exceeded max_ctx (" + std::to_string(opts_.max_ctx) + ")");
  }
  const auto& cfg = manifest_.config;
  const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);
  const std::size_t IHD = static_cast<std::size_t>(cfg.index_head_dim);
  const std::size_t KMAX = static_cast<std::size_t>(kMaxBatch);

  std::size_t new_cap = (kv_cap_tokens_ == 0) ? std::min<std::size_t>(opts_.max_ctx, 8192ULL) : kv_cap_tokens_;
  if (new_cap == 0) new_cap = std::min<std::size_t>(opts_.max_ctx, 256ULL);
  while (new_cap < needed_tokens) {
    const std::size_t doubled = new_cap * 2ULL;
    new_cap = (doubled > opts_.max_ctx || doubled < new_cap) ? opts_.max_ctx : doubled;
  }

  // Synchronize streams before moving/reallocating KV pools so no prior async ops reference old pointers.
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  if (kv_sidecar_active_) {
    WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
    if (kv_stream_) WHALORD_CUDA_CHECK(cudaStreamSynchronize(kv_stream_));
    for (int r = 0; r < kKvWriteRing; ++r) kv_ring_in_flight_[r] = false;
  }

  const std::size_t old_cap_tokens = kv_cap_tokens_;
  // Free intra-forward scratch FIRST (written at L20, read at L24..L36) to save 256-512 MiB peak VRAM
  // when doubling 2M -> 4M on 8 GiB sidecars like sidecar GPU!
  if (d_candidates_) {
    WHALORD_CUDA_CHECK(cudaFree(d_candidates_));
    d_candidates_ = nullptr;
  }
  if (d_idx_scores_) {
    WHALORD_CUDA_CHECK(cudaFree(d_idx_scores_));
    d_idx_scores_ = nullptr;
  }

  // OOM-safe grow helper: uses fast D2D copy when VRAM has headroom, and automatically falls back
  // to temporary host-RAM staging if old+new briefly exceeds an 8 GiB sidecar during 2M -> 4M growth!
  auto realloc_grow = [&](auto*& ptr, std::size_t old_bytes, std::size_t new_bytes) {
    using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
    ElemT* fresh = nullptr;
    cudaError_t err = cudaMalloc(&fresh, new_bytes);
    if (err == cudaSuccess) {
      if (ptr && old_bytes > 0) {
        WHALORD_CUDA_CHECK(cudaMemcpy(fresh, ptr, old_bytes, cudaMemcpyDeviceToDevice));
        WHALORD_CUDA_CHECK(cudaFree(ptr));
      }
      ptr = fresh;
      return;
    }
    if (err == cudaErrorMemoryAllocation && ptr && old_bytes > 0) {
      (void)cudaGetLastError();
      std::vector<std::uint8_t> host_stage(old_bytes);
      WHALORD_CUDA_CHECK(cudaMemcpy(host_stage.data(), ptr, old_bytes, cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaFree(ptr));
      ptr = nullptr;
      WHALORD_CUDA_CHECK(cudaMalloc(&fresh, new_bytes));
      WHALORD_CUDA_CHECK(cudaMemcpy(fresh, host_stage.data(), old_bytes, cudaMemcpyHostToDevice));
      ptr = fresh;
      return;
    }
    WHALORD_CUDA_CHECK(err);
  };

  // Reallocate one pool at a time (per-row symmetric INT8: 1.62 GiB @ 1M, 3.24 GiB @ 2M, 6.48 GiB @ 4M on sidecar GPU!).
  for (std::size_t s = 0; s < cfg.kv_source_layer_ids.size() && s < 4; ++s) {
    const int lid = cfg.kv_source_layer_ids[s];
    const int ratio = std::max(1, cfg.compress_ratios[lid]);
    const std::size_t old_slots = old_cap_tokens
        ? ((old_cap_tokens + static_cast<std::size_t>(ratio) - 1) / static_cast<std::size_t>(ratio))
        : 0ULL;
    const std::size_t new_slots = (new_cap + static_cast<std::size_t>(ratio) - 1) / static_cast<std::size_t>(ratio);

    realloc_grow(d_compress_kv_[s], old_slots * HD * sizeof(std::int8_t), new_slots * HD * sizeof(std::int8_t));
    realloc_grow(d_compress_kv_sc_[s], old_slots * sizeof(float), new_slots * sizeof(float));
    realloc_grow(d_index_k_[s], old_slots * IHD * sizeof(std::int8_t), new_slots * IHD * sizeof(std::int8_t));
    realloc_grow(d_index_k_sc_[s], old_slots * sizeof(float), new_slots * sizeof(float));
  }

  cand_stride_bytes_ = kernels::cand_bitset_bytes(new_cap);
  idx_scores_cap_ = std::max<std::size_t>(new_cap, 4194304ULL);  // 16 MiB batched multi-SM score scratch!
  WHALORD_CUDA_CHECK(cudaMalloc(&d_candidates_, KMAX * cand_stride_bytes_));
  WHALORD_CUDA_CHECK(cudaMemset(d_candidates_, 0, KMAX * cand_stride_bytes_));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_scores_, idx_scores_cap_ * sizeof(float)));

  kv_cap_tokens_ = new_cap;
  if (kv_sidecar_active_) {
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  }
}

void DeepSeekV41Runtime::allocate_state() {
  const auto& cfg = manifest_.config;
  const std::size_t KMAX = static_cast<std::size_t>(kMaxBatch);
  const std::size_t KSPEC = static_cast<std::size_t>(kMaxSpecBatch);
  const std::size_t D = static_cast<std::size_t>(cfg.dim);
  const std::size_t I = static_cast<std::size_t>(cfg.moe_inter_dim);
  const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);

  // Resolve secondary KV sidecar GPU (e.g. sidecar GPU 8 GB) if enabled & available.
  kv_dev_ = opts_.device_id;
  if (opts_.kv_sidecar) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 1) {
      int cand = opts_.kv_device_id;
      if (cand < 0 || cand >= dev_count) {
        for (int d = 0; d < dev_count; ++d) {
          if (d != opts_.device_id) {
            cand = d;
            break;
          }
        }
      }
      if (cand >= 0 && cand < dev_count && cand != opts_.device_id) {
        kv_dev_ = cand;
      }
    }
  }
  kv_sidecar_active_ = (kv_dev_ != opts_.device_id);

  // Zero-stall CUDA timing events: opt-in via AUTOBRANE_PROFILE_STAGES=1 (saves 283 CUDA calls/step when off!).
  {
    const char* env_prof = std::getenv("AUTOBRANE_PROFILE_STAGES");
    profile_stages_ = (env_prof && env_prof[0] != '\0' && env_prof[0] != '0');
  }
  if (profile_stages_) {
    stage_events_.resize(static_cast<std::size_t>(cfg.n_layers) * 5ULL + 2ULL, nullptr);
    for (auto& ev : stage_events_) {
      WHALORD_CUDA_CHECK(cudaEventCreate(&ev));
    }
  }

  // On-the-fly FP64 YaRN RoPE inverse frequencies (256 bytes each for 1M..4M+ context!)
  // Stock rope_factor (16 -> 1M) is kept bit-exact for <= 1M; dynamically extends via YaRN for 2M/4M+!
  const float eff_rope_factor = effective_yarn_rope_factor(cfg, opts_.max_ctx);
  if (eff_rope_factor != cfg.rope_factor) {
    std::cerr << "[whalord] Dynamic YaRN extension: max_ctx=" << opts_.max_ctx
              << " (original_seq_len=" << cfg.original_seq_len
              << ") -> rope_factor " << cfg.rope_factor << " -> " << eff_rope_factor << "\n";
  }
  auto h_inv_win = kernels::precompute_yarn_inv_freq_host(
      cfg.qk_rope_head_dim, 0, cfg.rope_theta, 1.0f, cfg.beta_fast, cfg.beta_slow);
  auto h_inv_cmp = kernels::precompute_yarn_inv_freq_host(
      cfg.qk_rope_head_dim, cfg.original_seq_len, cfg.compress_rope_theta,
      eff_rope_factor, cfg.beta_fast, cfg.beta_slow);
  WHALORD_CUDA_CHECK(cudaMalloc(&d_inv_freq_window_, h_inv_win.size() * sizeof(double)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_inv_freq_compress_, h_inv_cmp.size() * sizeof(double)));
  WHALORD_CUDA_CHECK(cudaMemcpy(
      d_inv_freq_window_, h_inv_win.data(), h_inv_win.size() * sizeof(double), cudaMemcpyHostToDevice));
  WHALORD_CUDA_CHECK(cudaMemcpy(
      d_inv_freq_compress_, h_inv_cmp.data(), h_inv_cmp.size() * sizeof(double), cudaMemcpyHostToDevice));

  // Sliding-window KV + compressor partial states + rollback snapshots on main GPU
  WHALORD_CUDA_CHECK(cudaMalloc(&d_window_kv_, static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_window_kv_snap_, static_cast<std::size_t>(cfg.n_layers) * KSPEC * HD * sizeof(float)));
  for (std::size_t s = 0; s < cfg.kv_source_layer_ids.size() && s < 4; ++s) {
    WHALORD_CUDA_CHECK(cudaMalloc(&d_comp_state_kv_[s], 2ULL * HD * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_comp_state_sc_[s], 2ULL * HD * sizeof(float)));
  }
  WHALORD_CUDA_CHECK(cudaMalloc(&d_comp_snap_kv_, KSPEC * 4ULL * 2ULL * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_comp_snap_sc_, KSPEC * 4ULL * 2ULL * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaHostAlloc(
      &h_kv_ckpt_window_, static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * HD * sizeof(float),
      cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_kv_ckpt_comp_kv_, 4ULL * 2ULL * HD * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_kv_ckpt_comp_sc_, 4ULL * 2ULL * HD * sizeof(float), cudaHostAllocDefault));

  // Optional secondary-GPU sidecar staging, 32K hot on-primary GPU KV+Indexer mirror (~45 MiB -> ZERO sidecar GPU syncs <= 32K!),
  // & 4-deep async write ring so GPU 0's 1M-token sidecar stays 100% bit-exact in the background!
  if (kv_sidecar_active_) {
    WHALORD_CUDA_CHECK(cudaMalloc(&d_kv_row_i8_, HD * sizeof(std::int8_t)));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_row_i8_, static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t)));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_row_sc_main_, sizeof(float)));
    main_kv_mirror_tokens_ = std::min<std::size_t>(std::max<std::size_t>(opts_.max_ctx, 1ULL), kMainKvMirrorMaxTokens);
    for (std::size_t s = 0; s < cfg.kv_source_layer_ids.size() && s < 4; ++s) {
      const int lid = cfg.kv_source_layer_ids[s];
      const int ratio = std::max(1, cfg.compress_ratios[lid]);
      const std::size_t mslots = std::max<std::size_t>(
          static_cast<std::size_t>(cfg.index_topk),
          (main_kv_mirror_tokens_ + static_cast<std::size_t>(ratio) - 1) / static_cast<std::size_t>(ratio));
      main_kv_mirror_slots_[s] = mslots;
      WHALORD_CUDA_CHECK(cudaMalloc(&d_short_comp_kv_main_[s], mslots * HD * sizeof(std::int8_t)));
      WHALORD_CUDA_CHECK(cudaMalloc(&d_short_comp_kv_sc_main_[s], mslots * sizeof(float)));
      WHALORD_CUDA_CHECK(cudaMalloc(
          &d_short_idx_k_main_[s], mslots * static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t)));
      WHALORD_CUDA_CHECK(cudaMalloc(&d_short_idx_k_sc_main_[s], mslots * sizeof(float)));
    }
    mirror_cand_stride_bytes_ = kernels::cand_bitset_bytes(main_kv_mirror_tokens_);
    mirror_idx_scores_cap_ = std::max<std::size_t>(main_kv_mirror_tokens_, 1048576ULL);  // 4 MiB: 32 tokens @ 32K!
    WHALORD_CUDA_CHECK(cudaMalloc(&d_mirror_candidates_, KMAX * mirror_cand_stride_bytes_));
    WHALORD_CUDA_CHECK(cudaMemset(d_mirror_candidates_, 0, KMAX * mirror_cand_stride_bytes_));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_mirror_idx_scores_, mirror_idx_scores_cap_ * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_mirror_idx_topk_, KMAX * static_cast<std::size_t>(cfg.index_topk) * sizeof(int)));
    WHALORD_CUDA_CHECK(cudaMalloc(
        &d_gathered_kv_main_, KMAX * static_cast<std::size_t>(cfg.index_topk) * HD * sizeof(std::int8_t)));
    WHALORD_CUDA_CHECK(cudaMalloc(
        &d_gathered_kv_sc_main_, KMAX * static_cast<std::size_t>(cfg.index_topk) * sizeof(float)));
    for (int i = 0; i < 2; ++i) {
      WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&main_gather_done_ev_[i], cudaEventDisableTiming));
    }
    const std::size_t gather_slots = 2ULL * static_cast<std::size_t>(kSideGatherChunk) *
                                     static_cast<std::size_t>(cfg.index_topk);
    WHALORD_CUDA_CHECK(cudaHostAlloc(
        &h_kv_bounce_, gather_slots * HD * sizeof(std::int8_t), cudaHostAllocPortable));
    WHALORD_CUDA_CHECK(cudaHostAlloc(
        &h_kv_sc_bounce_, gather_slots * sizeof(float), cudaHostAllocPortable));
    WHALORD_CUDA_CHECK(cudaHostAlloc(
        &h_idx_q_bounce_, KMAX * static_cast<std::size_t>(cfg.index_n_heads) * cfg.index_head_dim * sizeof(float),
        cudaHostAllocPortable));
    WHALORD_CUDA_CHECK(cudaHostAlloc(
        &h_idx_w_bounce_, KMAX * static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float),
        cudaHostAllocPortable));
    for (int r = 0; r < kKvWriteRing; ++r) {
      WHALORD_CUDA_CHECK(cudaHostAlloc(
          &h_comp_kv_wr_[r], 4ULL * KMAX * HD * sizeof(std::int8_t), cudaHostAllocPortable));
      WHALORD_CUDA_CHECK(cudaHostAlloc(
          &h_comp_kv_sc_wr_[r], 4ULL * KMAX * sizeof(float), cudaHostAllocPortable));
      WHALORD_CUDA_CHECK(cudaHostAlloc(
          &h_idx_k_wr_[r], 4ULL * KMAX * static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t), cudaHostAllocPortable));
      WHALORD_CUDA_CHECK(cudaHostAlloc(
          &h_idx_k_sc_wr_[r], 4ULL * KMAX * sizeof(float), cudaHostAllocPortable));
      for (int s = 0; s < 4; ++s) {
        WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&kv_d2h_ready_ev_[r][s], cudaEventDisableTiming));
      }
      kv_ring_in_flight_[r] = false;
    }

    WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
    WHALORD_CUDA_CHECK(cudaStreamCreateWithFlags(&kv_stream_, cudaStreamNonBlocking));
    for (int r = 0; r < kKvWriteRing; ++r) {
      WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&kv_h2d_done_ev_[r], cudaEventDisableTiming));
    }
    for (int i = 0; i < 2; ++i) {
      WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&kv_gather_ready_ev_[i], cudaEventDisableTiming));
    }
    WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_topk_, KMAX * static_cast<std::size_t>(cfg.index_topk) * sizeof(int)));
    WHALORD_CUDA_CHECK(cudaMalloc(
        &d_idx_q_side_, KMAX * static_cast<std::size_t>(cfg.index_n_heads) * cfg.index_head_dim * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaMalloc(
        &d_idx_w_side_, KMAX * static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_gathered_kv_side_, gather_slots * HD * sizeof(std::int8_t)));
    WHALORD_CUDA_CHECK(cudaMalloc(&d_gathered_kv_sc_side_, gather_slots * sizeof(float)));
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  } else {
    WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_topk_, KMAX * static_cast<std::size_t>(cfg.index_topk) * sizeof(int)));
  }

  // Batched indexer query buffers on main GPU (used by BOTH 32K mirror, single-GPU, and >32K sidecar!)
  WHALORD_CUDA_CHECK(cudaMalloc(
      &d_idx_q_batch_, KMAX * static_cast<std::size_t>(cfg.index_n_heads) * cfg.index_head_dim * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(
      &d_idx_w_batch_, KMAX * static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float)));

  // Lazy initial INT8 compressed KV allocation on kv_dev_ (8K tokens = 13 MiB; grows dynamically up to 1M = 1.62 GiB!)
  ensure_kv_capacity(std::min<std::size_t>(std::max<std::size_t>(opts_.max_ctx, 1ULL), 8192ULL));

  // Batched activations
  WHALORD_CUDA_CHECK(cudaMalloc(&d_h_, KMAX * 4 * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_h_res_, KMAX * 4 * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_pre_mix_, KMAX * 4 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_next_pre_mix_, KMAX * 4 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_post_mix_, KMAX * 4 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_comb_mix_, KMAX * 16 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_, KMAX * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_norm_, KMAX * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_x_rot_5120_, KMAX * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_sub_out_, KMAX * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_main_hiddens_, KMAX * 3 * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_last_main_hidden_, 3 * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_logits_, KSPEC * static_cast<std::size_t>(cfg.vocab_size) * sizeof(float)));

  // Batched attention scratch (sized for KMAX so wq_a, wq_b, wkv, grouped wo_a, wo_b read weights ONCE!)
  WHALORD_CUDA_CHECK(cudaMalloc(&d_qr_, KMAX * static_cast<std::size_t>(cfg.q_lora_rank) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_qr_rot_1280_, KMAX * static_cast<std::size_t>(cfg.q_lora_rank) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_q_, KMAX * static_cast<std::size_t>(cfg.n_heads) * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_kv_, KMAX * HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_comp_latent_, HD * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_q_, static_cast<std::size_t>(cfg.index_n_heads) * cfg.index_head_dim * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_w_, static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_idx_k_new_, static_cast<std::size_t>(cfg.index_head_dim) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_attn_o_, KMAX * static_cast<std::size_t>(cfg.n_heads) * HD * sizeof(float)));
  // Alias d_wo_a_rot_ to d_q_ (both [KMAX, n_heads, HD] f32; d_q_ is dead before Step 4 wo_a runs -> saves 64 MiB VRAM!).
  d_wo_a_rot_ = d_q_;
  WHALORD_CUDA_CHECK(cudaMalloc(&d_wo_a_out_, KMAX * static_cast<std::size_t>(cfg.o_groups * cfg.o_lora_rank) * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_wo_b_rot_, KMAX * static_cast<std::size_t>(cfg.o_groups * cfg.o_lora_rank) * sizeof(float)));

  // Engram staging (2 slots: engram_idx 0=L1 and 1=L14 for async prefetch!)
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_engram_w_, 2ULL * KMAX * 24 * 128, cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_engram_s_, 2ULL * KMAX * 24 * 8, cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_engram_w_, KMAX * 24 * 128));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_engram_s_, KMAX * 24 * 8));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_engram_f32_, KMAX * 24 * 256 * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_engram_kv_, 5 * D * sizeof(float)));

  // MoE buffers
  const std::size_t k_act = static_cast<std::size_t>(cfg.n_activated_experts);
  WHALORD_CUDA_CHECK(cudaMalloc(&d_topk_idx_, KMAX * k_act * sizeof(int)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_topk_w_, KMAX * k_act * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_topk_idx_, KMAX * k_act * sizeof(int), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_topk_w_, KMAX * k_act * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_resident_, static_cast<std::size_t>(cfg.n_routed_experts), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_resident_, static_cast<std::size_t>(cfg.n_routed_experts)));
  WHALORD_CUDA_CHECK(cudaHostAlloc(&h_embed_batch_, KMAX * D * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaHostAlloc(
      &h_logits_pinned_, KSPEC * static_cast<std::size_t>(cfg.vocab_size) * sizeof(float), cudaHostAllocDefault));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_id_pre_, KMAX * 4ULL * sizeof(float)));
  {
    std::vector<float> id_pre_init(KMAX * 4ULL, 0.0f);
    for (std::size_t t = 0; t < KMAX; ++t) id_pre_init[t * 4ULL] = 1.0f;
    WHALORD_CUDA_CHECK(cudaMemcpy(
        d_id_pre_, id_pre_init.data(), id_pre_init.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  if (!engram_worker_.joinable()) {
    engram_worker_stop_ = false;
    engram_worker_ = std::thread(&DeepSeekV41Runtime::engram_worker_loop, this);
  }

  WHALORD_CUDA_CHECK(cudaMalloc(&moe_ws_.gate_buf, I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&moe_ws_.up_buf, I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&moe_ws_.act_buf, KSPEC * I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&moe_ws_.act_rot_buf, KSPEC * I * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMalloc(&moe_ws_.out_buf, D * sizeof(float)));

  // Reusable FP16 Tensor Core prefill scratch (~54 MiB total on main GPU -> 120-180+ tok/s prefill!).
  {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
      cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
      tc_ws_.cublas_handle = reinterpret_cast<void*>(h);
      tc_ws_.w_fp16_elems = 2ULL * I * D;  // 45.0 MiB: fits [w1; w3] in 1 shot and tiles wq_b/wo_b/wo_a!
      WHALORD_CUDA_CHECK(cudaMalloc(&tc_ws_.w_fp16, tc_ws_.w_fp16_elems * sizeof(__half)));
      const std::size_t max_in_k = std::max<std::size_t>(D, static_cast<std::size_t>(cfg.o_groups * cfg.o_lora_rank));
      tc_ws_.x_fp16_elems = KMAX * max_in_k;
      WHALORD_CUDA_CHECK(cudaMalloc(&tc_ws_.x_fp16, tc_ws_.x_fp16_elems * sizeof(__half)));
      WHALORD_CUDA_CHECK(cudaMalloc(&tc_ws_.gu_f32, KMAX * 2ULL * I * sizeof(float)));
      WHALORD_CUDA_CHECK(cudaMalloc(&tc_ws_.act_f32, KMAX * I * sizeof(float)));
      WHALORD_CUDA_CHECK(cudaMalloc(&tc_ws_.act_rot_f32, KMAX * I * sizeof(float)));
      WHALORD_CUDA_CHECK(cudaMalloc(&tc_ws_.out_f32, KMAX * D * sizeof(float)));
    }
  }

  // Live multi-depth tap buffer (default 8 taps = 80 KiB: L4,L9,L14,L19,L24,L29,L34,Final)
  // & 4-stream HC steering delta buffer (3.28 MiB)
  num_live_taps_ = std::clamp(opts_.tap_count, 4, std::max(4, cfg.n_layers));
  live_tap_layers_.clear();
  live_tap_layers_.reserve(static_cast<std::size_t>(num_live_taps_ - 1));
  for (int d = 0; d < num_live_taps_ - 1; ++d) {
    const int tap_l = std::clamp(((d + 1) * cfg.n_layers) / num_live_taps_ - 1, 0, cfg.n_layers - 1);
    live_tap_layers_.push_back(tap_l);
  }
  WHALORD_CUDA_CHECK(cudaMalloc(&d_tap_buf_, static_cast<std::size_t>(num_live_taps_) * D * sizeof(std::uint16_t)));
  WHALORD_CUDA_CHECK(cudaMalloc(&d_steer_delta_, static_cast<std::size_t>(cfg.n_layers) * 4ULL * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMemset(d_steer_delta_, 0, static_cast<std::size_t>(cfg.n_layers) * 4ULL * D * sizeof(float)));
  steer_layer_active_.assign(static_cast<std::size_t>(cfg.n_layers), 0);
  WHALORD_CUDA_CHECK(cudaMalloc(&d_steer_rms_delta_, static_cast<std::size_t>(cfg.n_layers) * 4ULL * D * sizeof(float)));
  WHALORD_CUDA_CHECK(cudaMemset(d_steer_rms_delta_, 0, static_cast<std::size_t>(cfg.n_layers) * 4ULL * D * sizeof(float)));
  steer_rms_layer_active_.assign(static_cast<std::size_t>(cfg.n_layers), 0);
  steer_rms_any_active_ = false;
  ablate_layer_ops_.assign(static_cast<std::size_t>(cfg.n_layers), {});
  ablate_any_active_ = false;
}

void DeepSeekV41Runtime::clear_ablation_ops() {
  if (!ablate_any_active_ && ablate_layer_ops_.empty()) return;
  cudaSetDevice(opts_.device_id);
  if (compute_stream_) cudaStreamSynchronize(compute_stream_);
  for (auto& ops : ablate_layer_ops_) {
    for (auto& op : ops) {
      if (op.d_u_hat) {
        cudaFree(op.d_u_hat);
        op.d_u_hat = nullptr;
      }
    }
    ops.clear();
  }
  ablate_any_active_ = false;
}

void DeepSeekV41Runtime::engram_worker_loop() {
  for (;;) {
    std::vector<std::uint64_t> ids;
    int eidx = -1, K = 0;
    std::uint8_t* hw = nullptr;
    std::uint8_t* hs = nullptr;
    {
      std::unique_lock<std::mutex> lk(engram_mu_);
      engram_cv_.wait(lk, [&] { return engram_job_ready_ || engram_worker_stop_; });
      if (engram_worker_stop_ && !engram_job_ready_) return;
      ids.swap(engram_job_ids_);
      eidx = engram_job_eidx_;
      K = engram_job_K_;
      hw = engram_job_hw_;
      hs = engram_job_hs_;
      engram_job_ready_ = false;
      engram_job_busy_ = true;
    }
    engram_store_.fetch_batch_rows(eidx, ids.data(), K, hw, hs);
    {
      std::lock_guard<std::mutex> lk(engram_mu_);
      engram_job_busy_ = false;
    }
    engram_done_cv_.notify_one();
  }
}

void DeepSeekV41Runtime::start_engram_prefetch_async(int engram_idx, int start_pos, int K) {
  wait_engram_prefetch(engram_idx);
  const std::size_t n_ids = static_cast<std::size_t>(K) * 24ULL;
  std::vector<std::uint64_t> row_ids(n_ids);
  for (int t = 0; t < K; ++t) {
    spine_.engram_hash().hash_position(
        engram_idx, engram_history_.data(), static_cast<std::size_t>(start_pos + t),
        row_ids.data() + static_cast<std::size_t>(t) * 24ULL);
  }
  const std::size_t w_stride = static_cast<std::size_t>(kMaxBatch) * 24ULL * 128ULL;
  const std::size_t s_stride = static_cast<std::size_t>(kMaxBatch) * 24ULL * 8ULL;
  {
    std::lock_guard<std::mutex> lk(engram_mu_);
    engram_job_ids_ = std::move(row_ids);
    engram_job_eidx_ = engram_idx;
    engram_job_K_ = K;
    engram_job_hw_ = h_engram_w_ + static_cast<std::size_t>(engram_idx) * w_stride;
    engram_job_hs_ = h_engram_s_ + static_cast<std::size_t>(engram_idx) * s_stride;
    engram_job_ready_ = true;
  }
  engram_prefetched_[engram_idx] = true;
  engram_cv_.notify_one();
}

void DeepSeekV41Runtime::wait_engram_prefetch(int engram_idx) {
  if (!engram_prefetched_[engram_idx]) return;
  {
    std::unique_lock<std::mutex> lk(engram_mu_);
    engram_done_cv_.wait(lk, [&] { return !engram_job_ready_ && !engram_job_busy_; });
  }
  engram_prefetched_[engram_idx] = false;
}

void DeepSeekV41Runtime::free_state() {
  for (int i = 0; i < 2; ++i) wait_engram_prefetch(i);
  if (engram_worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(engram_mu_);
      engram_worker_stop_ = true;
    }
    engram_cv_.notify_one();
    engram_worker_.join();
  }
  cudaSetDevice(opts_.device_id);
  for (auto& ev : stage_events_) {
    if (ev) {
      cudaEventDestroy(ev);
      ev = nullptr;
    }
  }
  stage_events_.clear();
  auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
  cf(d_inv_freq_window_); cf(d_inv_freq_compress_); cf(d_window_kv_); cf(d_window_kv_snap_);
  for (int i = 0; i < 4; ++i) {
    cf(d_comp_state_kv_[i]); cf(d_comp_state_sc_[i]);
  }
  cf(d_comp_snap_kv_); cf(d_comp_snap_sc_);
  ch(h_kv_ckpt_window_); ch(h_kv_ckpt_comp_kv_); ch(h_kv_ckpt_comp_sc_);
  clear_kv_checkpoint();
  if (kv_sidecar_active_) {
    cudaSetDevice(kv_dev_);
    if (kv_stream_) cudaStreamSynchronize(kv_stream_);
    cudaSetDevice(opts_.device_id);
  }
  cf(d_kv_row_i8_); cf(d_idx_row_i8_); cf(d_row_sc_main_);
  for (int i = 0; i < 4; ++i) {
    cf(d_short_comp_kv_main_[i]); cf(d_short_comp_kv_sc_main_[i]);
    cf(d_short_idx_k_main_[i]); cf(d_short_idx_k_sc_main_[i]);
    main_kv_mirror_slots_[i] = 0;
  }
  main_kv_mirror_tokens_ = 0;
  mirror_cand_stride_bytes_ = 0;
  mirror_idx_scores_cap_ = 0;
  cf(d_mirror_candidates_); cf(d_mirror_idx_scores_); cf(d_mirror_idx_topk_);
  cf(d_gathered_kv_main_); cf(d_gathered_kv_sc_main_);
  cf(d_idx_q_batch_); cf(d_idx_w_batch_);
  for (int i = 0; i < 2; ++i) {
    if (main_gather_done_ev_[i]) { cudaEventDestroy(main_gather_done_ev_[i]); main_gather_done_ev_[i] = nullptr; }
  }
  ch(h_kv_bounce_); ch(h_kv_sc_bounce_); ch(h_idx_q_bounce_); ch(h_idx_w_bounce_);
  for (int r = 0; r < kKvWriteRing; ++r) {
    ch(h_comp_kv_wr_[r]); ch(h_comp_kv_sc_wr_[r]); ch(h_idx_k_wr_[r]); ch(h_idx_k_sc_wr_[r]);
    for (int s = 0; s < 4; ++s) {
      if (kv_d2h_ready_ev_[r][s]) { cudaEventDestroy(kv_d2h_ready_ev_[r][s]); kv_d2h_ready_ev_[r][s] = nullptr; }
    }
    kv_ring_in_flight_[r] = false;
  }
  cf(d_h_); cf(d_h_res_); cf(d_pre_mix_); cf(d_next_pre_mix_); cf(d_post_mix_); cf(d_comb_mix_);
  cf(d_x_); cf(d_x_norm_); cf(d_x_rot_5120_); cf(d_sub_out_);
  cf(d_main_hiddens_); cf(d_last_main_hidden_); cf(d_logits_);
  cf(d_qr_); cf(d_qr_rot_1280_); cf(d_q_); cf(d_kv_); cf(d_comp_latent_);
  cf(d_idx_q_); cf(d_idx_w_); cf(d_idx_k_new_);
  cf(d_attn_o_); d_wo_a_rot_ = nullptr; cf(d_wo_a_out_); cf(d_wo_b_rot_);
  ch(h_engram_w_); ch(h_engram_s_); cf(d_engram_w_); cf(d_engram_s_); cf(d_engram_f32_); cf(d_engram_kv_);
  cf(d_topk_idx_); cf(d_topk_w_); ch(h_topk_idx_); ch(h_topk_w_);
  ch(h_resident_); cf(d_resident_); ch(h_embed_batch_); ch(h_logits_pinned_); cf(d_id_pre_);
  cf(moe_ws_.gate_buf); cf(moe_ws_.up_buf); cf(moe_ws_.act_buf); cf(moe_ws_.act_rot_buf); cf(moe_ws_.out_buf);
  cf(tc_ws_.w_fp16); cf(tc_ws_.x_fp16); cf(tc_ws_.gu_f32);
  cf(tc_ws_.act_f32); cf(tc_ws_.act_rot_f32); cf(tc_ws_.out_f32);
  tc_ws_.w_fp16_elems = 0;
  tc_ws_.x_fp16_elems = 0;
  if (tc_ws_.cublas_handle) {
    cublasDestroy(reinterpret_cast<cublasHandle_t>(tc_ws_.cublas_handle));
    tc_ws_.cublas_handle = nullptr;
  }
  cf(d_tap_buf_); cf(d_steer_delta_); cf(d_steer_rms_delta_); cf(d_patch_vec_);
  patch_prefix_cache_.clear();
  clear_ablation_ops();
  cf(d_remote_out_main_); ch(h_x_rot_bounce_); ch(h_sub_out_bounce_);

  // Free Tier 1B Remote L1 Co-Processor resources on secondary GPU.
  if (side_l1_dev_ >= 0) {
    cudaSetDevice(side_l1_dev_);
    if (side_compute_stream_) cudaStreamSynchronize(side_compute_stream_);
    if (side_copy_stream_) cudaStreamSynchronize(side_copy_stream_);
    cf(side_cb_slab_);
    cf(d_x_rot_side_); cf(d_sub_out_side_);
    cf(side_moe_ws_.act_buf); cf(side_moe_ws_.act_rot_buf); cf(side_moe_ws_.out_buf);
    if (side_copy_done_ev_) { cudaEventDestroy(side_copy_done_ev_); side_copy_done_ev_ = nullptr; }
    if (side_compute_stream_) { cudaStreamDestroy(side_compute_stream_); side_compute_stream_ = nullptr; }
    if (side_copy_stream_) { cudaStreamDestroy(side_copy_stream_); side_copy_stream_ = nullptr; }
    side_l1_active_ = false;
    side_l1_dev_ = -1;
    side_l1_bytes_ = 0;
    d_x_rot_mapped_side_ = nullptr;
    d_sub_out_mapped_side_ = nullptr;
  }

  // Free KV pools & sidecar buffers on kv_dev_ (main GPU or secondary sidecar GPU).
  cudaSetDevice(kv_dev_);
  for (int i = 0; i < 4; ++i) {
    cf(d_compress_kv_[i]); cf(d_compress_kv_sc_[i]);
    cf(d_index_k_[i]); cf(d_index_k_sc_[i]);
  }
  cf(d_candidates_); cf(d_idx_scores_); cf(d_idx_topk_);
  cf(d_idx_q_side_); cf(d_idx_w_side_); cf(d_gathered_kv_side_); cf(d_gathered_kv_sc_side_);
  for (int i = 0; i < 2; ++i) {
    if (kv_gather_ready_ev_[i]) { cudaEventDestroy(kv_gather_ready_ev_[i]); kv_gather_ready_ev_[i] = nullptr; }
  }
  for (int r = 0; r < kKvWriteRing; ++r) {
    if (kv_h2d_done_ev_[r]) { cudaEventDestroy(kv_h2d_done_ev_[r]); kv_h2d_done_ev_[r] = nullptr; }
  }
  if (kv_stream_) {
    cudaStreamDestroy(kv_stream_);
    kv_stream_ = nullptr;
  }
  kv_cap_tokens_ = 0;
  cand_stride_bytes_ = 0;
  idx_scores_cap_ = 0;
  cudaSetDevice(opts_.device_id);
}

void DeepSeekV41Runtime::reset_sequence() {
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  clear_kv_checkpoint();
  engram_history_.clear();
  engram_history_.reserve(std::min<std::size_t>(opts_.max_ctx, 16384ULL));
  active_comp_kv_slot_ = -1;
  std::fill(std::begin(active_comp_topk_len_), std::end(active_comp_topk_len_), 0);
  have_dspark_hidden_ = false;
  const auto& cfg = manifest_.config;
  WHALORD_CUDA_CHECK(cudaMemsetAsync(
      d_window_kv_, 0, static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * cfg.head_dim * sizeof(float),
      compute_stream_));
  if (dspark_.loaded()) dspark_.reset_sequence(compute_stream_);
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  if (kv_sidecar_active_) {
    WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
    if (kv_stream_) WHALORD_CUDA_CHECK(cudaStreamSynchronize(kv_stream_));
    for (int r = 0; r < kKvWriteRing; ++r) kv_ring_in_flight_[r] = false;
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  }
}

void DeepSeekV41Runtime::run_engram_batch(int lid, int engram_idx, int start_pos, int K) {
  if (!engram_store_.is_open()) return;
  const auto t0 = Clock::now();
  const auto& lw = spine_.layers[lid];
  const auto& cfg = manifest_.config;

  const std::size_t w_stride = static_cast<std::size_t>(kMaxBatch) * 24ULL * 128ULL;
  const std::size_t s_stride = static_cast<std::size_t>(kMaxBatch) * 24ULL * 8ULL;
  std::uint8_t* hw = h_engram_w_ + static_cast<std::size_t>(engram_idx) * w_stride;
  std::uint8_t* hs = h_engram_s_ + static_cast<std::size_t>(engram_idx) * s_stride;

  if (engram_prefetched_[engram_idx]) {
    wait_engram_prefetch(engram_idx);
  } else {
    std::vector<std::uint64_t> row_ids(static_cast<std::size_t>(K) * 24ULL);
    for (int t = 0; t < K; ++t) {
      spine_.engram_hash().hash_position(
          engram_idx, engram_history_.data(), static_cast<std::size_t>(start_pos + t),
          row_ids.data() + static_cast<std::size_t>(t) * 24ULL);
    }
    engram_store_.fetch_batch_rows(engram_idx, row_ids.data(), K, hw, hs);
  }

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_engram_w_, hw, static_cast<std::size_t>(K) * 24 * 128, cudaMemcpyHostToDevice, compute_stream_));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_engram_s_, hs, static_cast<std::size_t>(K) * 24 * 8, cudaMemcpyHostToDevice, compute_stream_));
  kernels::launch_engram_fp4_dequant_f32(d_engram_w_, d_engram_s_, d_engram_f32_, K * 24, compute_stream_);

  // Tensor Core batched Engram projection (reads 157 MB engram_wkv ONCE instead of K=512 times -> ~150x faster!)
  // Reuses idle `d_attn_o_` ([kMaxBatch, 32768] > [kMaxBatch, 25600]) with ZERO extra VRAM!
  if (K >= 8 && tc_ws_.cublas_handle != nullptr &&
      lw.engram_wkv.M == 5 * cfg.dim &&
      static_cast<std::size_t>(lw.engram_wkv.M) <=
          static_cast<std::size_t>(cfg.n_heads) * static_cast<std::size_t>(cfg.head_dim)) {
    kernels::launch_fp8_block32_gemm_tc(
        lw.engram_wkv.weight, lw.engram_wkv.scale, tc_ws_,
        d_engram_f32_, d_attn_o_, K, lw.engram_wkv.M, lw.engram_wkv.K, compute_stream_);
    kernels::launch_engram_gate_add_batch_f32(
        d_h_, d_attn_o_, lw.engram_wkv.M,
        lw.engram_q_weight, lw.engram_k_weight, K, cfg.dim,
        static_cast<float>(cfg.norm_eps), 1e-6f, compute_stream_);
  } else {
    for (int t = 0; t < K; ++t) {
      kernels::launch_fp8_block32_gemv_f32(
          lw.engram_wkv.weight, lw.engram_wkv.scale,
          d_engram_f32_ + static_cast<std::size_t>(t) * 24 * 256,
          d_engram_kv_, lw.engram_wkv.M, lw.engram_wkv.K, compute_stream_);
      kernels::launch_engram_gate_add_f32(
          d_h_ + static_cast<std::size_t>(t) * 4ULL * cfg.dim,
          d_engram_kv_, lw.engram_q_weight, lw.engram_k_weight, cfg.dim,
          static_cast<float>(cfg.norm_eps), 1e-6f, compute_stream_);
    }
  }
  last_timings_.engram_ms += elapsed_ms(t0);
}

void DeepSeekV41Runtime::run_attention_batch(
    int lid, int start_pos, int K, bool skip_sidecar_kv_mirror) {
  const auto& cfg = manifest_.config;
  const auto& lw = spine_.layers[lid];
  const double* inv_freq = (lw.compress_ratio > 0) ? d_inv_freq_compress_ : d_inv_freq_window_;
  const float* cb4 = spine_.rtr_codebooks().cb_rtr4;
  const std::size_t q_stride = static_cast<std::size_t>(cfg.n_heads) * static_cast<std::size_t>(cfg.head_dim);
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  float* win_cache = d_window_kv_ + static_cast<std::size_t>(lid) * cfg.window_size * cfg.head_dim;

  // 1. BATCHED Q & sliding-window KV projections (cuBLAS FP16 Tensor Cores for K >= 8, fused RTR GEMV for K < 8!)
  const bool use_tc_attn = (K >= 8 && tc_ws_.cublas_handle != nullptr);
  if (use_tc_attn) {
    kernels::launch_rtr_gemm_tc(
        WeightRate::RTR4, lw.wq_a.codes, lw.wq_a.scales, cb4, tc_ws_, d_x_rot_5120_, d_qr_, K, lw.wq_a.M, lw.wq_a.K, compute_stream_);
    kernels::launch_rmsnorm_bf16w_f32(d_qr_, lw.q_norm, d_qr_, K, cfg.q_lora_rank, static_cast<float>(cfg.norm_eps), compute_stream_);
    kernels::launch_paley_rht_in(d_qr_, spine_.sign_1280, spine_.paley_1280, d_qr_rot_1280_, K, cfg.q_lora_rank, 1.0f, compute_stream_);
    kernels::launch_rtr_gemm_tc(
        WeightRate::RTR4, lw.wq_b.codes, lw.wq_b.scales, cb4, tc_ws_, d_qr_rot_1280_, d_q_, K, lw.wq_b.M, lw.wq_b.K, compute_stream_);

    kernels::launch_rtr_gemm_tc(
        WeightRate::RTR4, lw.wkv.codes, lw.wkv.scales, cb4, tc_ws_, d_x_rot_5120_, d_kv_, K, lw.wkv.M, lw.wkv.K, compute_stream_);
    kernels::launch_rmsnorm_bf16w_f32(d_kv_, lw.kv_norm, d_kv_, K, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
  } else {
    kernels::launch_rtr_gemm_batch_f32<false>(
        WeightRate::RTR4, lw.wq_a.codes, lw.wq_a.scales, cb4, d_x_rot_5120_, d_qr_, K, lw.wq_a.M, lw.wq_a.K, compute_stream_);
    kernels::launch_rmsnorm_bf16w_f32(d_qr_, lw.q_norm, d_qr_, K, cfg.q_lora_rank, static_cast<float>(cfg.norm_eps), compute_stream_);
    kernels::launch_paley_rht_in(d_qr_, spine_.sign_1280, spine_.paley_1280, d_qr_rot_1280_, K, cfg.q_lora_rank, 1.0f, compute_stream_);
    kernels::launch_rtr_gemm_batch_f32<false>(
        WeightRate::RTR4, lw.wq_b.codes, lw.wq_b.scales, cb4, d_qr_rot_1280_, d_q_, K, lw.wq_b.M, lw.wq_b.K, compute_stream_);

    kernels::launch_rtr_gemm_batch_f32<false>(
        WeightRate::RTR4, lw.wkv.codes, lw.wkv.scales, cb4, d_x_rot_5120_, d_kv_, K, lw.wkv.M, lw.wkv.K, compute_stream_);
    kernels::launch_rmsnorm_bf16w_f32(d_kv_, lw.kv_norm, d_kv_, K, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
  }

  // 2. Causal per-token RoPE + Window/Compressed INT8 KV + Indexer/Sidecar + Sparse Attention + Inverse RoPE
  // - <= 32,768 tokens (`fast_mirror_ctx`): 100% on GPU 1's hot INT8 KV+Indexer mirror (ZERO GPU 0 syncs!)
  //   while asynchronously updating GPU 0's 1M..4M+ sidecar via the 4-deep write ring!
  // - > 32,768 tokens (`batched_sidecar_ctx`): ZERO-CPU-SYNC pipelined GPU 1 <-> GPU 0 path!
  //   Phase A (GPU 1): batched RoPE + compressors + indexer queries -> 1 bulk D2H + GPU event.
  //   Phase B (GPU 0): GPU event wait -> bulk H2D KV writes -> batched indexer + 2x32-token ping-pong gather.
  //   Phase C (GPU 1): overlapped per-32-token causal window update + sparse attention + inverse RoPE!
  const bool fast_mirror_ctx =
      kv_sidecar_active_ && lw.compress_ratio > 0 &&
      (static_cast<std::size_t>(start_pos + K) <= main_kv_mirror_tokens_);
  const bool batched_sidecar_ctx =
      kv_sidecar_active_ && !fast_mirror_ctx && lw.compress_ratio > 0;
  const int wr_ring = kv_write_ring_idx_;
  struct PendingKvWr {
    int write_idx;
    int ring_slot;
  };
  PendingKvWr pending_idx_wr[kMaxBatch];
  PendingKvWr pending_comp_wr[kMaxBatch];
  int n_pending_idx_wr = 0;
  int n_pending_comp_wr = 0;
  int pending_kvs = -1;

  if (batched_sidecar_ctx) {
    const int ratio = lw.compress_ratio;
    const int kvs = kv_source_slot(cfg, lid);
    const std::size_t idx_q_elems =
        static_cast<std::size_t>(cfg.index_n_heads) * static_cast<std::size_t>(cfg.index_head_dim);
    const float w_scale =
        1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim) * static_cast<float>(cfg.index_n_heads));
    bool need_idx_score = false;

    // Phase A (GPU 1, compute_stream_, 0 CPU syncs):
    // Tensor Core batched RoPE + compressor + bulk D2H + batched indexer Q/W when K >= 8!
    const bool use_batched_phase_a =
        (K >= 8 && tc_ws_.cublas_handle != nullptr && ratio <= 2 &&
         cfg.head_dim == 512 && cfg.window_size + cfg.index_topk <= 1024);
    if (use_batched_phase_a) {
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_q_, inv_freq, start_pos, 1, K, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_kv_, inv_freq, start_pos, 1, K, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);

      if (lw.has_compressor && kvs >= 0) {
        active_comp_kv_slot_ = kvs;
        float* d_latents = tc_ws_.act_rot_f32;
        int n_prod = 0;
        int first_write_idx = 0;
        int first_rope_pos = 0;
        if (ratio == 1) {
          n_prod = K;
          first_write_idx = start_pos;
          first_rope_pos = start_pos;
          kernels::launch_bf16_gemm_tc(
              lw.comp_wkv, tc_ws_, d_x_norm_, d_latents, K, cfg.head_dim, cfg.dim, 1.0f, compute_stream_);
          kernels::launch_rmsnorm_bf16w_f32(
              d_latents, lw.comp_norm, d_latents, K, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
        } else {
          kernels::launch_bf16_gemm_tc(
              lw.comp_wkv, tc_ws_, d_x_norm_, tc_ws_.out_f32, K, cfg.head_dim, cfg.dim, 1.0f, compute_stream_);
          kernels::launch_bf16_gemm_tc(
              lw.comp_wgate, tc_ws_, d_x_norm_, tc_ws_.gu_f32, K, cfg.head_dim, cfg.dim, 1.0f, compute_stream_);
          const int first_odd_b = (start_pos & 1) ? 0 : 1;
          n_prod = (first_odd_b < K) ? ((K - 1 - first_odd_b) / 2 + 1) : 0;
          first_write_idx = (start_pos + first_odd_b) / 2;
          first_rope_pos = start_pos + first_odd_b - 1;
          if (n_prod > 0) {
            kernels::launch_compressor_pool2_batch_f32(
                d_comp_state_kv_[kvs], d_comp_state_sc_[kvs],
                tc_ws_.out_f32, tc_ws_.gu_f32, d_latents,
                first_odd_b, n_prod, cfg.head_dim, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(
                d_latents, lw.comp_norm, d_latents, n_prod, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
          }
          for (int b = std::max(0, K - 2); b < K; ++b) {
            const int sub = (start_pos + b) % ratio;
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_state_kv_[kvs] + static_cast<std::size_t>(sub) * cfg.head_dim,
                tc_ws_.out_f32 + static_cast<std::size_t>(b) * cfg.head_dim,
                static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_state_sc_[kvs] + static_cast<std::size_t>(sub) * cfg.head_dim,
                tc_ws_.gu_f32 + static_cast<std::size_t>(b) * cfg.head_dim,
                static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          }
        }

        if (n_prod > 0) {
          const std::size_t base_slot = static_cast<std::size_t>(kvs) * kMaxBatch;
          if (lw.has_indexer && lw.indexer_owns_k) {
            kernels::launch_bf16_gemm_tc(
                lw.idx_wk, tc_ws_, d_latents, tc_ws_.act_f32,
                n_prod, cfg.index_head_dim, cfg.head_dim, 1.0f, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(
                tc_ws_.act_f32, lw.idx_k_norm, tc_ws_.act_f32,
                n_prod, cfg.index_head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
            kernels::launch_apply_rope_tail_yarn_batch_f32(
                tc_ws_.act_f32, d_inv_freq_compress_, first_rope_pos, ratio,
                n_prod, 1, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
            const bool all_in_mirror =
                (static_cast<std::size_t>(first_write_idx + n_prod) <= main_kv_mirror_slots_[kvs]);
            std::int8_t* q_rows = all_in_mirror
                                      ? (d_short_idx_k_main_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.index_head_dim)
                                      : d_gathered_kv_main_;
            float* q_scs = all_in_mirror
                               ? (d_short_idx_k_sc_main_[kvs] + static_cast<std::size_t>(first_write_idx))
                               : d_gathered_kv_sc_main_;
            kernels::launch_quant_rows_f32_to_i8(tc_ws_.act_f32, q_rows, q_scs, n_prod, cfg.index_head_dim, compute_stream_);
            if (!all_in_mirror && static_cast<std::size_t>(first_write_idx) < main_kv_mirror_slots_[kvs]) {
              const std::size_t in_m = main_kv_mirror_slots_[kvs] - static_cast<std::size_t>(first_write_idx);
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  d_short_idx_k_main_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.index_head_dim,
                  q_rows, in_m * cfg.index_head_dim * sizeof(std::int8_t), cudaMemcpyDeviceToDevice, compute_stream_));
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  d_short_idx_k_sc_main_[kvs] + static_cast<std::size_t>(first_write_idx),
                  q_scs, in_m * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            }
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                h_idx_k_wr_[wr_ring] + base_slot * cfg.index_head_dim,
                q_rows, static_cast<std::size_t>(n_prod) * cfg.index_head_dim * sizeof(std::int8_t),
                cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                h_idx_k_sc_wr_[wr_ring] + base_slot,
                q_scs, static_cast<std::size_t>(n_prod) * sizeof(float),
                cudaMemcpyDeviceToHost, compute_stream_));
            for (int p = 0; p < n_prod; ++p) pending_idx_wr[p] = {first_write_idx + p, p};
            n_pending_idx_wr = n_prod;
            pending_kvs = kvs;
          }

          kernels::launch_apply_rope_tail_yarn_batch_f32(
              d_latents, d_inv_freq_compress_, first_rope_pos, ratio,
              n_prod, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
          const bool all_in_mirror =
              (static_cast<std::size_t>(first_write_idx + n_prod) <= main_kv_mirror_slots_[kvs]);
          std::int8_t* kv_rows = all_in_mirror
                                     ? (d_short_comp_kv_main_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.head_dim)
                                     : d_gathered_kv_main_;
          float* kv_scs = all_in_mirror
                              ? (d_short_comp_kv_sc_main_[kvs] + static_cast<std::size_t>(first_write_idx))
                              : d_gathered_kv_sc_main_;
          kernels::launch_quant_rows_f32_to_i8(d_latents, kv_rows, kv_scs, n_prod, cfg.head_dim, compute_stream_);
          if (!all_in_mirror && static_cast<std::size_t>(first_write_idx) < main_kv_mirror_slots_[kvs]) {
            const std::size_t in_m = main_kv_mirror_slots_[kvs] - static_cast<std::size_t>(first_write_idx);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_short_comp_kv_main_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.head_dim,
                kv_rows, in_m * cfg.head_dim * sizeof(std::int8_t), cudaMemcpyDeviceToDevice, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_short_comp_kv_sc_main_[kvs] + static_cast<std::size_t>(first_write_idx),
                kv_scs, in_m * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          }
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              h_comp_kv_wr_[wr_ring] + base_slot * cfg.head_dim,
              kv_rows, static_cast<std::size_t>(n_prod) * cfg.head_dim * sizeof(std::int8_t),
              cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              h_comp_kv_sc_wr_[wr_ring] + base_slot,
              kv_scs, static_cast<std::size_t>(n_prod) * sizeof(float),
              cudaMemcpyDeviceToHost, compute_stream_));
          for (int p = 0; p < n_prod; ++p) pending_comp_wr[p] = {first_write_idx + p, p};
          n_pending_comp_wr = n_prod;
          pending_kvs = kvs;
        }
      }

      if (lw.has_indexer && active_comp_kv_slot_ >= 0) {
        int first_idx_b = K;
        for (int b = 0; b < K; ++b) {
          const int comp_len = (start_pos + b + 1) / ratio;
          active_comp_topk_len_[b] = (comp_len > 0) ? std::min(comp_len, cfg.index_topk) : 0;
          if (comp_len > cfg.index_topk && first_idx_b == K) first_idx_b = b;
        }
        const int n_idx = K - first_idx_b;
        if (n_idx > 0) {
          float* q_dst = d_idx_q_batch_ + static_cast<std::size_t>(first_idx_b) * idx_q_elems;
          float* w_dst = d_idx_w_batch_ + static_cast<std::size_t>(first_idx_b) * static_cast<std::size_t>(cfg.index_n_heads);
          kernels::launch_fp8_block32_gemm_tc(
              lw.idx_wq_b.weight, lw.idx_wq_b.scale, tc_ws_,
              d_qr_ + static_cast<std::size_t>(first_idx_b) * cfg.q_lora_rank,
              q_dst, n_idx, lw.idx_wq_b.M, lw.idx_wq_b.K, compute_stream_);
          kernels::launch_apply_rope_tail_yarn_batch_f32(
              q_dst, d_inv_freq_compress_, start_pos + first_idx_b, 1,
              n_idx, cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
          kernels::launch_bf16_gemm_tc(
              lw.idx_weights_proj, tc_ws_,
              d_x_norm_ + static_cast<std::size_t>(first_idx_b) * cfg.dim,
              w_dst, n_idx, cfg.index_n_heads, cfg.dim, w_scale, compute_stream_);
          need_idx_score = true;
        }
      }
    } else {
      for (int batch_slot = 0; batch_slot < K; ++batch_slot) {
        const int pos = start_pos + batch_slot;
        const float* x_norm_t = d_x_norm_ + static_cast<std::size_t>(batch_slot) * cfg.dim;
        const float* qr_t = d_qr_ + static_cast<std::size_t>(batch_slot) * cfg.q_lora_rank;
        float* q_t = d_q_ + static_cast<std::size_t>(batch_slot) * q_stride;
        float* kv_t = d_kv_ + static_cast<std::size_t>(batch_slot) * cfg.head_dim;

        kernels::launch_apply_rope_tail_yarn_pos_f32(
            q_t, inv_freq, pos, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_pos_f32(
            kv_t, inv_freq, pos, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);

        bool produced_latent = false;
        if (lw.has_compressor && kvs >= 0) {
          active_comp_kv_slot_ = kvs;
          if (ratio == 1) {
            kernels::launch_bf16_gemv_f32(lw.comp_wkv, x_norm_t, d_comp_latent_, cfg.head_dim, cfg.dim, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(
                d_comp_latent_, lw.comp_norm, d_comp_latent_, 1, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
            produced_latent = true;
          } else {
            const int sub = pos % ratio;
            kernels::launch_bf16_gemv_f32(
                lw.comp_wkv, x_norm_t, d_comp_state_kv_[kvs] + sub * cfg.head_dim, cfg.head_dim, cfg.dim, compute_stream_);
            kernels::launch_bf16_gemv_f32(
                lw.comp_wgate, x_norm_t, d_comp_state_sc_[kvs] + sub * cfg.head_dim, cfg.head_dim, cfg.dim, compute_stream_);
            if ((pos + 1) % ratio == 0) {
              kernels::launch_compressor_pool2_f32(
                  d_comp_state_kv_[kvs], d_comp_state_kv_[kvs] + cfg.head_dim,
                  d_comp_state_sc_[kvs], d_comp_state_sc_[kvs] + cfg.head_dim,
                  d_comp_latent_, cfg.head_dim, compute_stream_);
              kernels::launch_rmsnorm_bf16w_f32(
                  d_comp_latent_, lw.comp_norm, d_comp_latent_, 1, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
              produced_latent = true;
            }
          }
          if (batch_slot < kMaxSpecBatch) {
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_snap_kv_ + (static_cast<std::size_t>(batch_slot) * 4 + kvs) * 2ULL * cfg.head_dim,
                d_comp_state_kv_[kvs], 2ULL * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_snap_sc_ + (static_cast<std::size_t>(batch_slot) * 4 + kvs) * 2ULL * cfg.head_dim,
                d_comp_state_sc_[kvs], 2ULL * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          }

          // Indexer K MUST be projected from un-RoPE'd d_comp_latent_ before compressor RoPE!
          if (lw.has_indexer && lw.indexer_owns_k && produced_latent) {
            const int write_idx = pos / ratio;
            const int rope_pos = pos + 1 - ratio;
            const std::size_t nbytes = static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t);
            kernels::launch_bf16_gemv_f32(
                lw.idx_wk, d_comp_latent_, d_idx_k_new_, cfg.index_head_dim, cfg.head_dim, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(
                d_idx_k_new_, lw.idx_k_norm, d_idx_k_new_, 1, cfg.index_head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
            kernels::launch_apply_rope_tail_yarn_pos_f32(
                d_idx_k_new_, d_inv_freq_compress_, rope_pos, 1, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
            const bool in_mirror = (static_cast<std::size_t>(write_idx) < main_kv_mirror_slots_[kvs]);
            std::int8_t* q_row = in_mirror
                                     ? (d_short_idx_k_main_[kvs] + static_cast<std::size_t>(write_idx) * cfg.index_head_dim)
                                     : d_idx_row_i8_;
            float* q_sc = in_mirror
                              ? (d_short_idx_k_sc_main_[kvs] + static_cast<std::size_t>(write_idx))
                              : d_row_sc_main_;
            kernels::launch_quant_row_f32_to_i8(d_idx_k_new_, q_row, q_sc, cfg.index_head_dim, compute_stream_);
            const int rslot = n_pending_idx_wr;
            const std::size_t slot_idx = static_cast<std::size_t>(kvs) * kMaxBatch + static_cast<std::size_t>(rslot);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                h_idx_k_wr_[wr_ring] + slot_idx * cfg.index_head_dim, q_row, nbytes,
                cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                h_idx_k_sc_wr_[wr_ring] + slot_idx, q_sc, sizeof(float),
                cudaMemcpyDeviceToHost, compute_stream_));
            pending_idx_wr[n_pending_idx_wr++] = {write_idx, rslot};
            pending_kvs = kvs;
          }

          if (produced_latent) {
            const int write_idx = pos / ratio;
            const int rope_pos = pos + 1 - ratio;
            const std::size_t nbytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t);
            kernels::launch_apply_rope_tail_yarn_pos_f32(
                d_comp_latent_, d_inv_freq_compress_, rope_pos, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
            const bool in_mirror = (static_cast<std::size_t>(write_idx) < main_kv_mirror_slots_[kvs]);
            std::int8_t* q_row = in_mirror
                                     ? (d_short_comp_kv_main_[kvs] + static_cast<std::size_t>(write_idx) * cfg.head_dim)
                                     : d_kv_row_i8_;
            float* q_sc = in_mirror
                              ? (d_short_comp_kv_sc_main_[kvs] + static_cast<std::size_t>(write_idx))
                              : d_row_sc_main_;
            kernels::launch_quant_row_f32_to_i8(d_comp_latent_, q_row, q_sc, cfg.head_dim, compute_stream_);
            const int rslot = n_pending_comp_wr;
            const std::size_t slot_idx = static_cast<std::size_t>(kvs) * kMaxBatch + static_cast<std::size_t>(rslot);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                h_comp_kv_wr_[wr_ring] + slot_idx * cfg.head_dim, q_row, nbytes,
                cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                h_comp_kv_sc_wr_[wr_ring] + slot_idx, q_sc, sizeof(float),
                cudaMemcpyDeviceToHost, compute_stream_));
            pending_comp_wr[n_pending_comp_wr++] = {write_idx, rslot};
            pending_kvs = kvs;
          }
        }

        if (lw.has_indexer && active_comp_kv_slot_ >= 0) {
          const int comp_len = (pos + 1) / ratio;
          if (comp_len > 0) {
            active_comp_topk_len_[batch_slot] = std::min(comp_len, cfg.index_topk);
            if (comp_len > cfg.index_topk) {
              float* q_dst = d_idx_q_batch_ + static_cast<std::size_t>(batch_slot) * idx_q_elems;
              float* w_dst = d_idx_w_batch_ + static_cast<std::size_t>(batch_slot) * static_cast<std::size_t>(cfg.index_n_heads);
              kernels::launch_fp8_block32_gemv_f32(
                  lw.idx_wq_b.weight, lw.idx_wq_b.scale, qr_t, q_dst, lw.idx_wq_b.M, lw.idx_wq_b.K, compute_stream_);
              kernels::launch_apply_rope_tail_yarn_pos_f32(
                  q_dst, d_inv_freq_compress_, pos, cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
              kernels::launch_bf16_gemv_f32(
                  lw.idx_weights_proj, x_norm_t, w_dst, cfg.index_n_heads, cfg.dim, compute_stream_);
              scale_vec_inplace_kernel<<<1, 64, 0, compute_stream_>>>(w_dst, w_scale, cfg.index_n_heads);
              need_idx_score = true;
            }
          } else {
            active_comp_topk_len_[batch_slot] = 0;
          }
        }
      }
    }

    // Helper for Phase C (GPU 1, compute_stream_): multi-SM batched causal sliding-window + INT8 sparse attn + inv-RoPE!
    auto run_phase_c_range = [&](int b0, int b1) {
      const int bn = b1 - b0;
      if (bn <= 0) return;
      if (bn >= 2 && cfg.head_dim == 512 && cfg.window_size + cfg.index_topk <= 1024) {
        const std::int8_t* g_kv =
            (active_comp_kv_slot_ >= 0)
                ? (d_gathered_kv_main_ + static_cast<std::size_t>(b0) * static_cast<std::size_t>(cfg.index_topk) * cfg.head_dim)
                : nullptr;
        const float* g_sc =
            (active_comp_kv_slot_ >= 0)
                ? (d_gathered_kv_sc_main_ + static_cast<std::size_t>(b0) * static_cast<std::size_t>(cfg.index_topk))
                : nullptr;
        kernels::launch_sparse_attn_batch_i8comp_512_f32(
            d_q_ + static_cast<std::size_t>(b0) * q_stride,
            win_cache,
            d_kv_ + static_cast<std::size_t>(b0) * cfg.head_dim,
            start_pos + b0, bn, cfg.window_size,
            g_kv, g_sc, nullptr,
            (active_comp_kv_slot_ >= 0) ? ratio : 0, cfg.index_topk,
            /*gathered_per_token=*/true,
            lw.attn_sink,
            d_attn_o_ + static_cast<std::size_t>(b0) * q_stride,
            cfg.n_heads, softmax_scale, compute_stream_);
        kernels::launch_update_window_kv_batch_f32(
            win_cache, d_kv_ + static_cast<std::size_t>(b0) * cfg.head_dim,
            start_pos + b0, bn, cfg.window_size, cfg.head_dim, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_batch_f32(
            d_attn_o_ + static_cast<std::size_t>(b0) * q_stride, inv_freq,
            start_pos + b0, 1, bn, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, true, compute_stream_);
        return;
      }
      for (int b = b0; b < b1; ++b) {
        const int pos = start_pos + b;
        float* q_t = d_q_ + static_cast<std::size_t>(b) * q_stride;
        float* kv_t = d_kv_ + static_cast<std::size_t>(b) * cfg.head_dim;
        float* attn_o_t = d_attn_o_ + static_cast<std::size_t>(b) * q_stride;

        const int win_slot = pos % cfg.window_size;
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            win_cache + static_cast<std::size_t>(win_slot) * cfg.head_dim, kv_t,
            static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        const int win_len = std::min(pos + 1, cfg.window_size);

        const int comp_topk = (active_comp_kv_slot_ >= 0) ? active_comp_topk_len_[b] : 0;
        const std::int8_t* comp_kv_ptr =
            (comp_topk > 0)
                ? (d_gathered_kv_main_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk) * cfg.head_dim)
                : nullptr;
        const float* comp_kv_sc_ptr =
            (comp_topk > 0)
                ? (d_gathered_kv_sc_main_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk))
                : nullptr;

        kernels::launch_sparse_attn_decode_i8comp_f32(
            q_t, win_cache, win_len, comp_kv_ptr, comp_kv_sc_ptr, nullptr, comp_topk,
            lw.attn_sink, attn_o_t, cfg.n_heads, cfg.head_dim, softmax_scale, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_pos_f32(
            attn_o_t, inv_freq, pos, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, true, compute_stream_);
      }
    };

    // Phase B (GPU 0, kv_stream_, 0 CPU syncs) + overlapped Phase C (GPU 1, compute_stream_):
    // ONLY at the 8 compressor/indexer layers; intermediate layers reuse d_gathered_kv_main_ with 0 GPU 0 traffic!
    if (lw.has_compressor || lw.has_indexer) {
      if (need_idx_score) {
        const std::size_t q_bytes = static_cast<std::size_t>(K) * idx_q_elems * sizeof(float);
        const std::size_t w_bytes = static_cast<std::size_t>(K) * static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float);
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            h_idx_q_bounce_, d_idx_q_batch_, q_bytes, cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            h_idx_w_bounce_, d_idx_w_batch_, w_bytes, cudaMemcpyDeviceToHost, compute_stream_));
      }
      const int ev_slot = (active_comp_kv_slot_ >= 0) ? active_comp_kv_slot_ : 0;
      WHALORD_CUDA_CHECK(cudaEventRecord(kv_d2h_ready_ev_[wr_ring][ev_slot], compute_stream_));

      WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
      int cur_dev = kv_dev_;
      WHALORD_CUDA_CHECK(cudaStreamWaitEvent(kv_stream_, kv_d2h_ready_ev_[wr_ring][ev_slot], 0));

      // Upload all newly compressed Indexer K & KV rows first (100% causally bit-exact because write_idx is
      // strictly increasing and token b only scores/attends over [0, comp_len(b)) <= write_idx(b') for all b' > b!).
      if (n_pending_idx_wr > 0 && pending_kvs >= 0) {
        bool contig = true;
        const int base_w = pending_idx_wr[0].write_idx;
        for (int i = 1; i < n_pending_idx_wr; ++i) {
          if (pending_idx_wr[i].write_idx != base_w + i) { contig = false; break; }
        }
        const std::size_t base_slot = static_cast<std::size_t>(pending_kvs) * kMaxBatch;
        if (contig) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_index_k_[pending_kvs] + static_cast<std::size_t>(base_w) * cfg.index_head_dim,
              h_idx_k_wr_[wr_ring] + base_slot * cfg.index_head_dim,
              static_cast<std::size_t>(n_pending_idx_wr) * cfg.index_head_dim * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, kv_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_index_k_sc_[pending_kvs] + static_cast<std::size_t>(base_w),
              h_idx_k_sc_wr_[wr_ring] + base_slot,
              static_cast<std::size_t>(n_pending_idx_wr) * sizeof(float),
              cudaMemcpyHostToDevice, kv_stream_));
        } else {
          const std::size_t idx_bytes = static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t);
          for (int i = 0; i < n_pending_idx_wr; ++i) {
            const int widx = pending_idx_wr[i].write_idx;
            const std::size_t sidx = base_slot + static_cast<std::size_t>(pending_idx_wr[i].ring_slot);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_index_k_[pending_kvs] + static_cast<std::size_t>(widx) * cfg.index_head_dim,
                h_idx_k_wr_[wr_ring] + sidx * cfg.index_head_dim, idx_bytes, cudaMemcpyHostToDevice, kv_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_index_k_sc_[pending_kvs] + static_cast<std::size_t>(widx),
                h_idx_k_sc_wr_[wr_ring] + sidx, sizeof(float), cudaMemcpyHostToDevice, kv_stream_));
          }
        }
        kv_async_writes_this_step_ = true;
      }
      if (n_pending_comp_wr > 0 && pending_kvs >= 0) {
        bool contig = true;
        const int base_w = pending_comp_wr[0].write_idx;
        for (int i = 1; i < n_pending_comp_wr; ++i) {
          if (pending_comp_wr[i].write_idx != base_w + i) { contig = false; break; }
        }
        const std::size_t base_slot = static_cast<std::size_t>(pending_kvs) * kMaxBatch;
        if (contig) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_compress_kv_[pending_kvs] + static_cast<std::size_t>(base_w) * cfg.head_dim,
              h_comp_kv_wr_[wr_ring] + base_slot * cfg.head_dim,
              static_cast<std::size_t>(n_pending_comp_wr) * cfg.head_dim * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, kv_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_compress_kv_sc_[pending_kvs] + static_cast<std::size_t>(base_w),
              h_comp_kv_sc_wr_[wr_ring] + base_slot,
              static_cast<std::size_t>(n_pending_comp_wr) * sizeof(float),
              cudaMemcpyHostToDevice, kv_stream_));
        } else {
          const std::size_t kv_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t);
          for (int i = 0; i < n_pending_comp_wr; ++i) {
            const int widx = pending_comp_wr[i].write_idx;
            const std::size_t sidx = base_slot + static_cast<std::size_t>(pending_comp_wr[i].ring_slot);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_compress_kv_[pending_kvs] + static_cast<std::size_t>(widx) * cfg.head_dim,
                h_comp_kv_wr_[wr_ring] + sidx * cfg.head_dim, kv_bytes, cudaMemcpyHostToDevice, kv_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_compress_kv_sc_[pending_kvs] + static_cast<std::size_t>(widx),
                h_comp_kv_sc_wr_[wr_ring] + sidx, sizeof(float), cudaMemcpyHostToDevice, kv_stream_));
          }
        }
        kv_async_writes_this_step_ = true;
      }

      // Upload batched indexer queries ONCE (if needed), then pipeline score + top-k + gather per 32-token chunk!
      if (lw.has_indexer && active_comp_kv_slot_ >= 0 && need_idx_score) {
        const std::size_t q_bytes = static_cast<std::size_t>(K) * idx_q_elems * sizeof(float);
        const std::size_t w_bytes = static_cast<std::size_t>(K) * static_cast<std::size_t>(cfg.index_n_heads) * sizeof(float);
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_idx_q_side_, h_idx_q_bounce_, q_bytes, cudaMemcpyHostToDevice, kv_stream_));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_idx_w_side_, h_idx_w_bounce_, w_bytes, cudaMemcpyHostToDevice, kv_stream_));
      }

      // Multi-SM chunk-pipelined indexer + 2x32-token ping-pong async gather on GPU 0
      // overlapped directly with GPU 1 H2D + Phase C Sparse Attention (0 CPU syncs)!
      const bool is_cand_src = (lid == cfg.candidate_source_layer_id);
      const bool uses_cand = (cfg.candidate_source_layer_id >= 0 && lid > cfg.candidate_source_layer_id);
      bool slot_used[2] = {false, false};
      bool any_gathered = false;
      for (int g0 = 0; g0 < K; g0 += kSideGatherChunk) {
        const int g1 = std::min(K, g0 + kSideGatherChunk);
        const int gn = g1 - g0;
        const int slot = (g0 / kSideGatherChunk) & 1;

        // Score & top-k this 32-token chunk across ALL 40 SMs of GPU 0 immediately (overlaps with GPU 1's prev chunk!).
        if (lw.has_indexer && active_comp_kv_slot_ >= 0) {
          if (cur_dev != kv_dev_) {
            WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
            cur_dev = kv_dev_;
          }
          int b = g0;
          while (b < g1) {
            const int comp_len = (start_pos + b + 1) / ratio;
            if (comp_len <= 0) { ++b; continue; }
            if (comp_len <= cfg.index_topk) {
              std::uint8_t* cand_slot = d_candidates_ + static_cast<std::size_t>(b) * cand_stride_bytes_;
              int* topk_slot = d_idx_topk_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk);
              fill_iota_and_cand_bitcand_kernel<<<(comp_len + 255) / 256, 256, 0, kv_stream_>>>(
                  topk_slot, is_cand_src ? cand_slot : nullptr, comp_len);
              ++b;
              continue;
            }
            const int max_comp_end = (start_pos + g1) / ratio;
            const std::size_t score_stride = static_cast<std::size_t>(std::max(1, max_comp_end));
            const int sb = std::min(g1 - b, std::max(1, static_cast<int>(idx_scores_cap_ / score_stride)));
            kernels::launch_indexer_score_batch_i8k_bitcand_f32(
                d_idx_q_side_ + static_cast<std::size_t>(b) * idx_q_elems,
                d_index_k_[active_comp_kv_slot_], d_index_k_sc_[active_comp_kv_slot_],
                d_idx_w_side_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_n_heads),
                uses_cand ? (d_candidates_ + static_cast<std::size_t>(b) * cand_stride_bytes_) : nullptr,
                cand_stride_bytes_,
                d_idx_scores_, score_stride,
                sb, start_pos + b, ratio, cfg.index_n_heads, cfg.index_head_dim, kv_stream_);
            kernels::launch_indexer_select_topk_batch_bitcand_f32(
                d_idx_scores_, score_stride,
                sb, start_pos + b, ratio, cfg.index_topk,
                is_cand_src, cfg.candidate_topk_blocks, cfg.candidate_block_size,
                is_cand_src ? (d_candidates_ + static_cast<std::size_t>(b) * cand_stride_bytes_) : nullptr,
                cand_stride_bytes_,
                d_idx_topk_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk), kv_stream_);
            b += sb;
          }
        }

        bool any_nonzero = false;
        if (active_comp_kv_slot_ >= 0) {
          for (int b = g0; b < g1; ++b) {
            if (active_comp_topk_len_[b] > 0) { any_nonzero = true; break; }
          }
        }
        if (any_nonzero) {
          if (cur_dev != kv_dev_) {
            WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
            cur_dev = kv_dev_;
          }
          if (slot_used[slot]) {
            WHALORD_CUDA_CHECK(cudaStreamWaitEvent(kv_stream_, main_gather_done_ev_[slot], 0));
          }
          const std::size_t slot_base =
              static_cast<std::size_t>(slot) * static_cast<std::size_t>(kSideGatherChunk) *
              static_cast<std::size_t>(cfg.index_topk);
          for (int b = g0; b < g1; ++b) {
            const int ct = active_comp_topk_len_[b];
            if (ct <= 0) continue;
            const std::size_t row_off =
                slot_base + static_cast<std::size_t>(b - g0) * static_cast<std::size_t>(cfg.index_topk);
            const int* topk_slot = d_idx_topk_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk);
            kernels::launch_gather_i8_rows(
                d_compress_kv_[active_comp_kv_slot_], d_compress_kv_sc_[active_comp_kv_slot_],
                topk_slot, ct, cfg.head_dim,
                d_gathered_kv_side_ + row_off * cfg.head_dim,
                d_gathered_kv_sc_side_ + row_off, kv_stream_);
          }
          const std::size_t chunk_rows = (gn == 1)
              ? static_cast<std::size_t>(active_comp_topk_len_[g0])
              : (static_cast<std::size_t>(gn) * static_cast<std::size_t>(cfg.index_topk));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              h_kv_bounce_ + slot_base * cfg.head_dim,
              d_gathered_kv_side_ + slot_base * cfg.head_dim,
              chunk_rows * cfg.head_dim * sizeof(std::int8_t), cudaMemcpyDeviceToHost, kv_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              h_kv_sc_bounce_ + slot_base,
              d_gathered_kv_sc_side_ + slot_base,
              chunk_rows * sizeof(float), cudaMemcpyDeviceToHost, kv_stream_));
          WHALORD_CUDA_CHECK(cudaEventRecord(kv_gather_ready_ev_[slot], kv_stream_));

          WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
          cur_dev = opts_.device_id;
          WHALORD_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, kv_gather_ready_ev_[slot], 0));
          const std::size_t main_base = static_cast<std::size_t>(g0) * static_cast<std::size_t>(cfg.index_topk);
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_gathered_kv_main_ + main_base * cfg.head_dim,
              h_kv_bounce_ + slot_base * cfg.head_dim,
              chunk_rows * cfg.head_dim * sizeof(std::int8_t), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_gathered_kv_sc_main_ + main_base,
              h_kv_sc_bounce_ + slot_base,
              chunk_rows * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaEventRecord(main_gather_done_ev_[slot], compute_stream_));
          slot_used[slot] = true;
          any_gathered = true;
        } else if (cur_dev != opts_.device_id) {
          WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
          cur_dev = opts_.device_id;
        }
        // Immediately launch GPU 1 Sparse Attention + Inverse RoPE for [g0, g1) while GPU 0 scores+gathers the next chunk!
        run_phase_c_range(g0, g1);
      }

      if (!any_gathered) {
        if (cur_dev != kv_dev_) {
          WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
          cur_dev = kv_dev_;
        }
        WHALORD_CUDA_CHECK(cudaEventRecord(kv_gather_ready_ev_[0], kv_stream_));
        WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
        cur_dev = opts_.device_id;
        WHALORD_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, kv_gather_ready_ev_[0], 0));
      }
      if (cur_dev != opts_.device_id) {
        WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
      }
    } else {
      run_phase_c_range(0, K);
    }
  } else if (lw.compress_ratio == 0) {
    // Sliding-window-only layers (L0, L1, L37..L39): batched multi-SM causal RoPE -> sparse attn -> inv RoPE!
    if (K >= 2 && cfg.head_dim == 512 && cfg.window_size <= 1024) {
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_q_, inv_freq, start_pos, 1, K, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_kv_, inv_freq, start_pos, 1, K, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
      kernels::launch_sparse_attn_batch_i8comp_512_f32(
          d_q_, win_cache, d_kv_, start_pos, K, cfg.window_size,
          nullptr, nullptr, nullptr, 0, 0, false,
          lw.attn_sink, d_attn_o_, cfg.n_heads, softmax_scale, compute_stream_);
      kernels::launch_update_window_kv_batch_f32(
          win_cache, d_kv_, start_pos, K, cfg.window_size, cfg.head_dim, compute_stream_);
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_attn_o_, inv_freq, start_pos, 1, K, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, true, compute_stream_);
    } else {
      for (int batch_slot = 0; batch_slot < K; ++batch_slot) {
        const int pos = start_pos + batch_slot;
        float* q_t = d_q_ + static_cast<std::size_t>(batch_slot) * q_stride;
        float* kv_t = d_kv_ + static_cast<std::size_t>(batch_slot) * cfg.head_dim;
        float* attn_o_t = d_attn_o_ + static_cast<std::size_t>(batch_slot) * q_stride;

        kernels::launch_apply_rope_tail_yarn_pos_f32(q_t, inv_freq, pos, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_pos_f32(kv_t, inv_freq, pos, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);

        const int win_slot = pos % cfg.window_size;
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            win_cache + static_cast<std::size_t>(win_slot) * cfg.head_dim, kv_t,
            static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        const int win_len = std::min(pos + 1, cfg.window_size);

        kernels::launch_sparse_attn_decode_i8comp_f32(
            q_t, win_cache, win_len, nullptr, nullptr, nullptr, 0,
            lw.attn_sink, attn_o_t, cfg.n_heads, cfg.head_dim, softmax_scale, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_pos_f32(
            attn_o_t, inv_freq, pos, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, true, compute_stream_);
      }
    }
  } else {
    // On-main-GPU compressed attention (`fast_mirror_ctx` <= 32K OR single-GPU mode):
    // Phase A: Tensor Core batched RoPE + compressor + quantized KV/IdxK + bulk D2H + batched indexer Q/W ->
    // Phase B: Tensor Core batched INT8 indexer scoring + multi-SM coalesced top-k (bit-packed candidates) ->
    // Phase C: Multi-SM batched causal window + INT8 sparse attention + inv-RoPE + async write-ring flush!
    const int ratio = lw.compress_ratio;
    const int kvs = kv_source_slot(cfg, lid);
    const std::size_t idx_q_elems =
        static_cast<std::size_t>(cfg.index_n_heads) * static_cast<std::size_t>(cfg.index_head_dim);
    const float w_scale =
        1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim) * static_cast<float>(cfg.index_n_heads));

    const bool use_batched_phase_a =
        (K >= 8 && tc_ws_.cublas_handle != nullptr && ratio <= 2 &&
         cfg.head_dim == 512 && cfg.window_size + cfg.index_topk <= 1024);
    if (use_batched_phase_a) {
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_q_, inv_freq, start_pos, 1, K, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_kv_, inv_freq, start_pos, 1, K, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);

      if (lw.has_compressor && kvs >= 0) {
        active_comp_kv_slot_ = kvs;
        float* d_latents = tc_ws_.act_rot_f32;
        int n_prod = 0;
        int first_write_idx = 0;
        int first_rope_pos = 0;
        if (ratio == 1) {
          n_prod = K;
          first_write_idx = start_pos;
          first_rope_pos = start_pos;
          kernels::launch_bf16_gemm_tc(
              lw.comp_wkv, tc_ws_, d_x_norm_, d_latents, K, cfg.head_dim, cfg.dim, 1.0f, compute_stream_);
          kernels::launch_rmsnorm_bf16w_f32(
              d_latents, lw.comp_norm, d_latents, K, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
        } else {
          kernels::launch_bf16_gemm_tc(
              lw.comp_wkv, tc_ws_, d_x_norm_, tc_ws_.out_f32, K, cfg.head_dim, cfg.dim, 1.0f, compute_stream_);
          kernels::launch_bf16_gemm_tc(
              lw.comp_wgate, tc_ws_, d_x_norm_, tc_ws_.gu_f32, K, cfg.head_dim, cfg.dim, 1.0f, compute_stream_);
          const int first_odd_b = (start_pos & 1) ? 0 : 1;
          n_prod = (first_odd_b < K) ? ((K - 1 - first_odd_b) / 2 + 1) : 0;
          first_write_idx = (start_pos + first_odd_b) / 2;
          first_rope_pos = start_pos + first_odd_b - 1;
          if (n_prod > 0) {
            kernels::launch_compressor_pool2_batch_f32(
                d_comp_state_kv_[kvs], d_comp_state_sc_[kvs],
                tc_ws_.out_f32, tc_ws_.gu_f32, d_latents,
                first_odd_b, n_prod, cfg.head_dim, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(
                d_latents, lw.comp_norm, d_latents, n_prod, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
          }
          for (int b = std::max(0, K - 2); b < K; ++b) {
            const int sub = (start_pos + b) % ratio;
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_state_kv_[kvs] + static_cast<std::size_t>(sub) * cfg.head_dim,
                tc_ws_.out_f32 + static_cast<std::size_t>(b) * cfg.head_dim,
                static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_state_sc_[kvs] + static_cast<std::size_t>(sub) * cfg.head_dim,
                tc_ws_.gu_f32 + static_cast<std::size_t>(b) * cfg.head_dim,
                static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          }
        }

        if (n_prod > 0) {
          const std::size_t base_slot = static_cast<std::size_t>(kvs) * kMaxBatch;
          if (lw.has_indexer && lw.indexer_owns_k) {
            kernels::launch_bf16_gemm_tc(
                lw.idx_wk, tc_ws_, d_latents, tc_ws_.act_f32,
                n_prod, cfg.index_head_dim, cfg.head_dim, 1.0f, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(
                tc_ws_.act_f32, lw.idx_k_norm, tc_ws_.act_f32,
                n_prod, cfg.index_head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
            kernels::launch_apply_rope_tail_yarn_batch_f32(
                tc_ws_.act_f32, d_inv_freq_compress_, first_rope_pos, ratio,
                n_prod, 1, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
            if (!kv_sidecar_active_) {
              kernels::launch_quant_rows_f32_to_i8(
                  tc_ws_.act_f32,
                  d_index_k_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.index_head_dim,
                  d_index_k_sc_[kvs] + static_cast<std::size_t>(first_write_idx),
                  n_prod, cfg.index_head_dim, compute_stream_);
            } else {
              std::int8_t* m_rows = d_short_idx_k_main_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.index_head_dim;
              float* m_scs = d_short_idx_k_sc_main_[kvs] + static_cast<std::size_t>(first_write_idx);
              kernels::launch_quant_rows_f32_to_i8(tc_ws_.act_f32, m_rows, m_scs, n_prod, cfg.index_head_dim, compute_stream_);
              if (!skip_sidecar_kv_mirror) {
                WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                    h_idx_k_wr_[wr_ring] + base_slot * cfg.index_head_dim,
                    m_rows, static_cast<std::size_t>(n_prod) * cfg.index_head_dim * sizeof(std::int8_t),
                    cudaMemcpyDeviceToHost, compute_stream_));
                WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                    h_idx_k_sc_wr_[wr_ring] + base_slot,
                    m_scs, static_cast<std::size_t>(n_prod) * sizeof(float),
                    cudaMemcpyDeviceToHost, compute_stream_));
                for (int p = 0; p < n_prod; ++p) pending_idx_wr[p] = {first_write_idx + p, p};
                n_pending_idx_wr = n_prod;
                pending_kvs = kvs;
              }
            }
          }

          kernels::launch_apply_rope_tail_yarn_batch_f32(
              d_latents, d_inv_freq_compress_, first_rope_pos, ratio,
              n_prod, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
          if (!kv_sidecar_active_) {
            kernels::launch_quant_rows_f32_to_i8(
                d_latents,
                d_compress_kv_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.head_dim,
                d_compress_kv_sc_[kvs] + static_cast<std::size_t>(first_write_idx),
                n_prod, cfg.head_dim, compute_stream_);
          } else {
            std::int8_t* m_rows = d_short_comp_kv_main_[kvs] + static_cast<std::size_t>(first_write_idx) * cfg.head_dim;
            float* m_scs = d_short_comp_kv_sc_main_[kvs] + static_cast<std::size_t>(first_write_idx);
            kernels::launch_quant_rows_f32_to_i8(d_latents, m_rows, m_scs, n_prod, cfg.head_dim, compute_stream_);
            if (!skip_sidecar_kv_mirror) {
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  h_comp_kv_wr_[wr_ring] + base_slot * cfg.head_dim,
                  m_rows, static_cast<std::size_t>(n_prod) * cfg.head_dim * sizeof(std::int8_t),
                  cudaMemcpyDeviceToHost, compute_stream_));
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  h_comp_kv_sc_wr_[wr_ring] + base_slot,
                  m_scs, static_cast<std::size_t>(n_prod) * sizeof(float),
                  cudaMemcpyDeviceToHost, compute_stream_));
              for (int p = 0; p < n_prod; ++p) pending_comp_wr[p] = {first_write_idx + p, p};
              n_pending_comp_wr = n_prod;
              pending_kvs = kvs;
            }
          }
        }
      }

      if (lw.has_indexer && active_comp_kv_slot_ >= 0) {
        int first_idx_b = K;
        for (int b = 0; b < K; ++b) {
          const int comp_len = (start_pos + b + 1) / ratio;
          active_comp_topk_len_[b] = (comp_len > 0) ? std::min(comp_len, cfg.index_topk) : 0;
          if (comp_len > cfg.index_topk && first_idx_b == K) first_idx_b = b;
        }
        const int n_idx = K - first_idx_b;
        if (n_idx > 0) {
          float* q_dst = d_idx_q_batch_ + static_cast<std::size_t>(first_idx_b) * idx_q_elems;
          float* w_dst = d_idx_w_batch_ + static_cast<std::size_t>(first_idx_b) * static_cast<std::size_t>(cfg.index_n_heads);
          kernels::launch_fp8_block32_gemm_tc(
              lw.idx_wq_b.weight, lw.idx_wq_b.scale, tc_ws_,
              d_qr_ + static_cast<std::size_t>(first_idx_b) * cfg.q_lora_rank,
              q_dst, n_idx, lw.idx_wq_b.M, lw.idx_wq_b.K, compute_stream_);
          kernels::launch_apply_rope_tail_yarn_batch_f32(
              q_dst, d_inv_freq_compress_, start_pos + first_idx_b, 1,
              n_idx, cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
          kernels::launch_bf16_gemm_tc(
              lw.idx_weights_proj, tc_ws_,
              d_x_norm_ + static_cast<std::size_t>(first_idx_b) * cfg.dim,
              w_dst, n_idx, cfg.index_n_heads, cfg.dim, w_scale, compute_stream_);
        }
      }
    } else {
      for (int batch_slot = 0; batch_slot < K; ++batch_slot) {
        const int pos = start_pos + batch_slot;
        const float* x_norm_t = d_x_norm_ + static_cast<std::size_t>(batch_slot) * cfg.dim;
        const float* qr_t = d_qr_ + static_cast<std::size_t>(batch_slot) * cfg.q_lora_rank;
        float* q_t = d_q_ + static_cast<std::size_t>(batch_slot) * q_stride;
        float* kv_t = d_kv_ + static_cast<std::size_t>(batch_slot) * cfg.head_dim;

        kernels::launch_apply_rope_tail_yarn_pos_f32(q_t, inv_freq, pos, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_pos_f32(kv_t, inv_freq, pos, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);

        bool produced_latent = false;
        if (lw.has_compressor && kvs >= 0) {
          active_comp_kv_slot_ = kvs;
          if (ratio == 1) {
            kernels::launch_bf16_gemv_f32(lw.comp_wkv, x_norm_t, d_comp_latent_, cfg.head_dim, cfg.dim, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(d_comp_latent_, lw.comp_norm, d_comp_latent_, 1, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
            produced_latent = true;
          } else {
            const int sub = pos % ratio;
            kernels::launch_bf16_gemv_f32(lw.comp_wkv, x_norm_t, d_comp_state_kv_[kvs] + sub * cfg.head_dim, cfg.head_dim, cfg.dim, compute_stream_);
            kernels::launch_bf16_gemv_f32(lw.comp_wgate, x_norm_t, d_comp_state_sc_[kvs] + sub * cfg.head_dim, cfg.head_dim, cfg.dim, compute_stream_);
            if ((pos + 1) % ratio == 0) {
              kernels::launch_compressor_pool2_f32(
                  d_comp_state_kv_[kvs], d_comp_state_kv_[kvs] + cfg.head_dim,
                  d_comp_state_sc_[kvs], d_comp_state_sc_[kvs] + cfg.head_dim,
                  d_comp_latent_, cfg.head_dim, compute_stream_);
              kernels::launch_rmsnorm_bf16w_f32(d_comp_latent_, lw.comp_norm, d_comp_latent_, 1, cfg.head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
              produced_latent = true;
            }
          }
          if (batch_slot < kMaxSpecBatch) {
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_snap_kv_ + (static_cast<std::size_t>(batch_slot) * 4 + kvs) * 2ULL * cfg.head_dim,
                d_comp_state_kv_[kvs], 2ULL * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_comp_snap_sc_ + (static_cast<std::size_t>(batch_slot) * 4 + kvs) * 2ULL * cfg.head_dim,
                d_comp_state_sc_[kvs], 2ULL * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          }

          if (lw.has_indexer && lw.indexer_owns_k && produced_latent) {
            const int write_idx = pos / ratio;
            const int rope_pos = pos + 1 - ratio;
            kernels::launch_bf16_gemv_f32(lw.idx_wk, d_comp_latent_, d_idx_k_new_, cfg.index_head_dim, cfg.head_dim, compute_stream_);
            kernels::launch_rmsnorm_bf16w_f32(d_idx_k_new_, lw.idx_k_norm, d_idx_k_new_, 1, cfg.index_head_dim, static_cast<float>(cfg.norm_eps), compute_stream_);
            kernels::launch_apply_rope_tail_yarn_pos_f32(d_idx_k_new_, d_inv_freq_compress_, rope_pos, 1, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
            if (!kv_sidecar_active_) {
              kernels::launch_quant_row_f32_to_i8(
                  d_idx_k_new_,
                  d_index_k_[kvs] + static_cast<std::size_t>(write_idx) * cfg.index_head_dim,
                  d_index_k_sc_[kvs] + static_cast<std::size_t>(write_idx),
                  cfg.index_head_dim, compute_stream_);
            } else {
              const std::size_t nbytes = static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t);
              std::int8_t* m_row = d_short_idx_k_main_[kvs] + static_cast<std::size_t>(write_idx) * cfg.index_head_dim;
              float* m_sc = d_short_idx_k_sc_main_[kvs] + static_cast<std::size_t>(write_idx);
              const int rslot = n_pending_idx_wr;
              const std::size_t slot_idx = static_cast<std::size_t>(kvs) * kMaxBatch + static_cast<std::size_t>(rslot);
              kernels::launch_quant_row_f32_to_i8(d_idx_k_new_, m_row, m_sc, cfg.index_head_dim, compute_stream_);
              if (!skip_sidecar_kv_mirror) {
                WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                    h_idx_k_wr_[wr_ring] + slot_idx * cfg.index_head_dim,
                    m_row, nbytes, cudaMemcpyDeviceToHost, compute_stream_));
                WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                    h_idx_k_sc_wr_[wr_ring] + slot_idx,
                    m_sc, sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
                pending_idx_wr[n_pending_idx_wr++] = {write_idx, rslot};
                pending_kvs = kvs;
              }
            }
          }

          if (produced_latent) {
            const int write_idx = pos / ratio;
            const int rope_pos = pos + 1 - ratio;
            kernels::launch_apply_rope_tail_yarn_pos_f32(
                d_comp_latent_, d_inv_freq_compress_, rope_pos, 1, cfg.head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
            if (!kv_sidecar_active_) {
              kernels::launch_quant_row_f32_to_i8(
                  d_comp_latent_,
                  d_compress_kv_[kvs] + static_cast<std::size_t>(write_idx) * cfg.head_dim,
                  d_compress_kv_sc_[kvs] + static_cast<std::size_t>(write_idx),
                  cfg.head_dim, compute_stream_);
            } else {
              const std::size_t nbytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t);
              std::int8_t* m_row = d_short_comp_kv_main_[kvs] + static_cast<std::size_t>(write_idx) * cfg.head_dim;
              float* m_sc = d_short_comp_kv_sc_main_[kvs] + static_cast<std::size_t>(write_idx);
              const int rslot = n_pending_comp_wr;
              const std::size_t slot_idx = static_cast<std::size_t>(kvs) * kMaxBatch + static_cast<std::size_t>(rslot);
              kernels::launch_quant_row_f32_to_i8(d_comp_latent_, m_row, m_sc, cfg.head_dim, compute_stream_);
              if (!skip_sidecar_kv_mirror) {
                WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                    h_comp_kv_wr_[wr_ring] + slot_idx * cfg.head_dim,
                    m_row, nbytes, cudaMemcpyDeviceToHost, compute_stream_));
                WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                    h_comp_kv_sc_wr_[wr_ring] + slot_idx,
                    m_sc, sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
                pending_comp_wr[n_pending_comp_wr++] = {write_idx, rslot};
                pending_kvs = kvs;
              }
            }
          }
        }

        if (lw.has_indexer && active_comp_kv_slot_ >= 0) {
          const int comp_len = (pos + 1) / ratio;
          if (comp_len > 0) {
            active_comp_topk_len_[batch_slot] = std::min(comp_len, cfg.index_topk);
            if (comp_len > cfg.index_topk) {
              float* q_dst = d_idx_q_batch_ + static_cast<std::size_t>(batch_slot) * idx_q_elems;
              float* w_dst = d_idx_w_batch_ + static_cast<std::size_t>(batch_slot) * static_cast<std::size_t>(cfg.index_n_heads);
              kernels::launch_fp8_block32_gemv_f32(
                  lw.idx_wq_b.weight, lw.idx_wq_b.scale, qr_t, q_dst, lw.idx_wq_b.M, lw.idx_wq_b.K, compute_stream_);
              kernels::launch_apply_rope_tail_yarn_pos_f32(
                  q_dst, d_inv_freq_compress_, pos, cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, false, compute_stream_);
              kernels::launch_bf16_gemv_f32(
                  lw.idx_weights_proj, x_norm_t, w_dst, cfg.index_n_heads, cfg.dim, compute_stream_);
              scale_vec_inplace_kernel<<<1, 64, 0, compute_stream_>>>(w_dst, w_scale, cfg.index_n_heads);
            }
          } else {
            active_comp_topk_len_[batch_slot] = 0;
          }
        }
      }
    }

    // Phase B (on main GPU): Tensor Core batched INT8 indexer scoring + multi-SM coalesced top-k (bit-packed candidates!)
    if (lw.has_indexer && active_comp_kv_slot_ >= 0) {
      const bool is_cand_src = (lid == cfg.candidate_source_layer_id);
      const bool uses_cand = (cfg.candidate_source_layer_id >= 0 && lid > cfg.candidate_source_layer_id);
      const std::int8_t* idx_k = fast_mirror_ctx ? d_short_idx_k_main_[active_comp_kv_slot_] : d_index_k_[active_comp_kv_slot_];
      const float* idx_k_sc = fast_mirror_ctx ? d_short_idx_k_sc_main_[active_comp_kv_slot_] : d_index_k_sc_[active_comp_kv_slot_];
      std::uint8_t* cand_base = fast_mirror_ctx ? d_mirror_candidates_ : d_candidates_;
      const std::size_t cand_stride = fast_mirror_ctx ? mirror_cand_stride_bytes_ : cand_stride_bytes_;
      float* scores_buf = fast_mirror_ctx ? d_mirror_idx_scores_ : d_idx_scores_;
      const std::size_t scores_cap = fast_mirror_ctx ? mirror_idx_scores_cap_ : idx_scores_cap_;
      int* topk_base = fast_mirror_ctx ? d_mirror_idx_topk_ : d_idx_topk_;

      int b = 0;
      while (b < K) {
        const int comp_len = (start_pos + b + 1) / ratio;
        if (comp_len <= 0) { ++b; continue; }
        if (comp_len <= cfg.index_topk) {
          std::uint8_t* cand_slot = cand_base + static_cast<std::size_t>(b) * cand_stride;
          int* topk_slot = topk_base + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk);
          fill_iota_and_cand_bitcand_kernel<<<(comp_len + 255) / 256, 256, 0, compute_stream_>>>(
              topk_slot, is_cand_src ? cand_slot : nullptr, comp_len);
          ++b;
          continue;
        }
        const int b_end = std::min(K, b + kSideGatherChunk);
        const int max_comp_end = (start_pos + b_end) / ratio;
        const std::size_t score_stride = static_cast<std::size_t>(std::max(1, max_comp_end));
        const int sb = std::min(b_end - b, std::max(1, static_cast<int>(scores_cap / score_stride)));
        const bool use_tc_idx =
            (tc_ws_.cublas_handle != nullptr && sb >= 4 &&
             (!uses_cand || max_comp_end <= 65536));
        if (use_tc_idx) {
          kernels::launch_indexer_score_batch_i8k_bitcand_tc(
              d_idx_q_batch_ + static_cast<std::size_t>(b) * idx_q_elems,
              idx_k, idx_k_sc,
              d_idx_w_batch_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_n_heads),
              uses_cand ? (cand_base + static_cast<std::size_t>(b) * cand_stride) : nullptr,
              cand_stride,
              scores_buf, score_stride,
              tc_ws_,
              sb, start_pos + b, ratio, cfg.index_n_heads, cfg.index_head_dim, compute_stream_);
        } else {
          kernels::launch_indexer_score_batch_i8k_bitcand_f32(
              d_idx_q_batch_ + static_cast<std::size_t>(b) * idx_q_elems,
              idx_k, idx_k_sc,
              d_idx_w_batch_ + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_n_heads),
              uses_cand ? (cand_base + static_cast<std::size_t>(b) * cand_stride) : nullptr,
              cand_stride,
              scores_buf, score_stride,
              sb, start_pos + b, ratio, cfg.index_n_heads, cfg.index_head_dim, compute_stream_);
        }
        kernels::launch_indexer_select_topk_batch_bitcand_f32(
            scores_buf, score_stride,
            sb, start_pos + b, ratio, cfg.index_topk,
            is_cand_src, cfg.candidate_topk_blocks, cfg.candidate_block_size,
            is_cand_src ? (cand_base + static_cast<std::size_t>(b) * cand_stride) : nullptr,
            cand_stride,
            topk_base + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.index_topk), compute_stream_);
        b += sb;
      }
    }

    // Phase C (on main GPU): Multi-SM batched causal window + INT8 sparse attention + inverse RoPE!
    int* topk_base = fast_mirror_ctx ? d_mirror_idx_topk_ : d_idx_topk_;
    if (K >= 2 && cfg.head_dim == 512 && cfg.window_size + cfg.index_topk <= 1024) {
      const std::int8_t* comp_kv_ptr = nullptr;
      const float* comp_kv_sc_ptr = nullptr;
      if (active_comp_kv_slot_ >= 0) {
        comp_kv_ptr = kv_sidecar_active_ ? d_short_comp_kv_main_[active_comp_kv_slot_]
                                         : d_compress_kv_[active_comp_kv_slot_];
        comp_kv_sc_ptr = kv_sidecar_active_ ? d_short_comp_kv_sc_main_[active_comp_kv_slot_]
                                            : d_compress_kv_sc_[active_comp_kv_slot_];
      }
      kernels::launch_sparse_attn_batch_i8comp_512_f32(
          d_q_, win_cache, d_kv_, start_pos, K, cfg.window_size,
          comp_kv_ptr, comp_kv_sc_ptr, topk_base,
          (active_comp_kv_slot_ >= 0) ? ratio : 0, cfg.index_topk,
          /*gathered_per_token=*/false,
          lw.attn_sink, d_attn_o_, cfg.n_heads, softmax_scale, compute_stream_);
      kernels::launch_update_window_kv_batch_f32(
          win_cache, d_kv_, start_pos, K, cfg.window_size, cfg.head_dim, compute_stream_);
      kernels::launch_apply_rope_tail_yarn_batch_f32(
          d_attn_o_, inv_freq, start_pos, 1, K, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, true, compute_stream_);
    } else {
      for (int batch_slot = 0; batch_slot < K; ++batch_slot) {
        const int pos = start_pos + batch_slot;
        const int comp_len = (pos + 1) / ratio;
        float* q_t = d_q_ + static_cast<std::size_t>(batch_slot) * q_stride;
        float* kv_t = d_kv_ + static_cast<std::size_t>(batch_slot) * cfg.head_dim;
        float* attn_o_t = d_attn_o_ + static_cast<std::size_t>(batch_slot) * q_stride;

        const int win_slot = pos % cfg.window_size;
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            win_cache + static_cast<std::size_t>(win_slot) * cfg.head_dim, kv_t,
            static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        const int win_len = std::min(pos + 1, cfg.window_size);

        const int comp_topk = (active_comp_kv_slot_ >= 0) ? active_comp_topk_len_[batch_slot] : 0;
        const std::int8_t* comp_kv_ptr = nullptr;
        const float* comp_kv_sc_ptr = nullptr;
        const int* comp_idxs_ptr = nullptr;
        if (comp_topk > 0) {
          const int* topk_slot = topk_base + static_cast<std::size_t>(batch_slot) * static_cast<std::size_t>(cfg.index_topk);
          if (!kv_sidecar_active_) {
            comp_kv_ptr = d_compress_kv_[active_comp_kv_slot_];
            comp_kv_sc_ptr = d_compress_kv_sc_[active_comp_kv_slot_];
            comp_idxs_ptr = (comp_len <= cfg.index_topk) ? nullptr : topk_slot;
          } else {
            comp_kv_ptr = d_short_comp_kv_main_[active_comp_kv_slot_];
            comp_kv_sc_ptr = d_short_comp_kv_sc_main_[active_comp_kv_slot_];
            comp_idxs_ptr = (comp_len <= cfg.index_topk) ? nullptr : topk_slot;
          }
        }

        kernels::launch_sparse_attn_decode_i8comp_f32(
            q_t, win_cache, win_len, comp_kv_ptr, comp_kv_sc_ptr, comp_idxs_ptr, comp_topk,
            lw.attn_sink, attn_o_t, cfg.n_heads, cfg.head_dim, softmax_scale, compute_stream_);
        kernels::launch_apply_rope_tail_yarn_pos_f32(
            attn_o_t, inv_freq, pos, cfg.n_heads, cfg.head_dim, cfg.qk_rope_head_dim, true, compute_stream_);
      }
    }

    // Flush queued short-context INT8 KV / Indexer K rows to sidecar GPU asynchronously (ZERO GPU 1 stalls!)
    // so the full 1M..4M+ sidecar KV stays 100% bit-exact for seamless transition past 32K tokens!
    if ((n_pending_idx_wr > 0 || n_pending_comp_wr > 0) && pending_kvs >= 0) {
      WHALORD_CUDA_CHECK(cudaEventRecord(kv_d2h_ready_ev_[wr_ring][pending_kvs], compute_stream_));
      WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
      WHALORD_CUDA_CHECK(cudaStreamWaitEvent(kv_stream_, kv_d2h_ready_ev_[wr_ring][pending_kvs], 0));
      const std::size_t base_slot = static_cast<std::size_t>(pending_kvs) * kMaxBatch;
      if (n_pending_idx_wr > 0) {
        bool contig = true;
        const int base_w = pending_idx_wr[0].write_idx;
        for (int i = 1; i < n_pending_idx_wr; ++i) {
          if (pending_idx_wr[i].write_idx != base_w + i) { contig = false; break; }
        }
        if (contig) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_index_k_[pending_kvs] + static_cast<std::size_t>(base_w) * cfg.index_head_dim,
              h_idx_k_wr_[wr_ring] + base_slot * cfg.index_head_dim,
              static_cast<std::size_t>(n_pending_idx_wr) * cfg.index_head_dim * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, kv_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_index_k_sc_[pending_kvs] + static_cast<std::size_t>(base_w),
              h_idx_k_sc_wr_[wr_ring] + base_slot,
              static_cast<std::size_t>(n_pending_idx_wr) * sizeof(float),
              cudaMemcpyHostToDevice, kv_stream_));
        } else {
          const std::size_t idx_bytes = static_cast<std::size_t>(cfg.index_head_dim) * sizeof(std::int8_t);
          for (int i = 0; i < n_pending_idx_wr; ++i) {
            const int widx = pending_idx_wr[i].write_idx;
            const std::size_t slot_idx = base_slot + static_cast<std::size_t>(pending_idx_wr[i].ring_slot);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_index_k_[pending_kvs] + static_cast<std::size_t>(widx) * cfg.index_head_dim,
                h_idx_k_wr_[wr_ring] + slot_idx * cfg.index_head_dim, idx_bytes, cudaMemcpyHostToDevice, kv_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_index_k_sc_[pending_kvs] + static_cast<std::size_t>(widx),
                h_idx_k_sc_wr_[wr_ring] + slot_idx, sizeof(float), cudaMemcpyHostToDevice, kv_stream_));
          }
        }
      }
      if (n_pending_comp_wr > 0) {
        bool contig = true;
        const int base_w = pending_comp_wr[0].write_idx;
        for (int i = 1; i < n_pending_comp_wr; ++i) {
          if (pending_comp_wr[i].write_idx != base_w + i) { contig = false; break; }
        }
        if (contig) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_compress_kv_[pending_kvs] + static_cast<std::size_t>(base_w) * cfg.head_dim,
              h_comp_kv_wr_[wr_ring] + base_slot * cfg.head_dim,
              static_cast<std::size_t>(n_pending_comp_wr) * cfg.head_dim * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, kv_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_compress_kv_sc_[pending_kvs] + static_cast<std::size_t>(base_w),
              h_comp_kv_sc_wr_[wr_ring] + base_slot,
              static_cast<std::size_t>(n_pending_comp_wr) * sizeof(float),
              cudaMemcpyHostToDevice, kv_stream_));
        } else {
          const std::size_t kv_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t);
          for (int i = 0; i < n_pending_comp_wr; ++i) {
            const int widx = pending_comp_wr[i].write_idx;
            const std::size_t slot_idx = base_slot + static_cast<std::size_t>(pending_comp_wr[i].ring_slot);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_compress_kv_[pending_kvs] + static_cast<std::size_t>(widx) * cfg.head_dim,
                h_comp_kv_wr_[wr_ring] + slot_idx * cfg.head_dim, kv_bytes, cudaMemcpyHostToDevice, kv_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_compress_kv_sc_[pending_kvs] + static_cast<std::size_t>(widx),
                h_comp_kv_sc_wr_[wr_ring] + slot_idx, sizeof(float), cudaMemcpyHostToDevice, kv_stream_));
          }
        }
      }
      WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
      kv_async_writes_this_step_ = true;
    }
  }

  // 4. FUSED GROUPED BATCHED wo_a -> wo_b (cuBLAS FP16 Tensor Cores for K >= 8, fused RTR4 for K < 8!)
  const int group_in = (cfg.n_heads * cfg.head_dim) / cfg.o_groups;
  const int group_out = cfg.o_lora_rank;
  kernels::launch_paley_rht_in(
      d_attn_o_, spine_.sign_4096, spine_.paley_4096, d_wo_a_rot_,
      K * cfg.o_groups, group_in, spine_.paley0_4096, compute_stream_);
  if (use_tc_attn) {
    kernels::launch_rtr4_grouped_gemm_tc(
        lw.wo_a.codes, lw.wo_a.scales, cb4, tc_ws_, d_wo_a_rot_, d_wo_a_out_,
        K, cfg.o_groups, group_out, group_in, compute_stream_);
    kernels::launch_paley_rht_in(
        d_wo_a_out_, spine_.sign_8192, spine_.paley_8192, d_wo_b_rot_,
        K, cfg.o_groups * group_out, spine_.paley0_8192, compute_stream_);
    kernels::launch_rtr_gemm_tc(
        WeightRate::RTR4, lw.wo_b.codes, lw.wo_b.scales, cb4, tc_ws_, d_wo_b_rot_, d_sub_out_,
        K, lw.wo_b.M, lw.wo_b.K, compute_stream_);
  } else {
    kernels::launch_rtr4_grouped_gemm_f32(
        lw.wo_a.codes, lw.wo_a.scales, cb4, d_wo_a_rot_, d_wo_a_out_,
        K, cfg.o_groups, group_out, group_in, compute_stream_);
    kernels::launch_paley_rht_in(
        d_wo_a_out_, spine_.sign_8192, spine_.paley_8192, d_wo_b_rot_,
        K, cfg.o_groups * group_out, spine_.paley0_8192, compute_stream_);
    kernels::launch_rtr_gemm_batch_f32<false>(
        WeightRate::RTR4, lw.wo_b.codes, lw.wo_b.scales, cb4, d_wo_b_rot_, d_sub_out_,
        K, lw.wo_b.M, lw.wo_b.K, compute_stream_);
  }
}

void DeepSeekV41Runtime::run_moe_batch(int lid, int K, L3BudgetMode budget_mode) {
  const auto& cfg = manifest_.config;
  const auto& lw = spine_.layers[lid];
  const float* cb4 = spine_.rtr_codebooks().cb_rtr4;
  const int K_ACT = cfg.n_activated_experts;

  // 1. Batched Router (all K tokens in 1 launch!) + optional sticky residency / L3-miss tail gate / max-L3 budget
  const auto tr0 = Clock::now();
  // Honor user's L3 budget (0-NVME TURBO / L3 <= 1 / GATE 12%) during BOTH decode AND prefill
  // (never during exact interpretability / NLL probes!). During prefill on a cold layer whose
  // L1+L2 working set hasn't warmed up yet, allow at most 1 L3 miss/token (prioritizing #1 strong
  // experts) so L2 warms cleanly on chunks 1-2 instead of starving cold layers or thrashing 30+ GB/chunk.
  const bool active_budget = (!probe_state_ && budget_mode != L3BudgetMode::Exact);
  const bool want_l3_budget =
      (active_budget && (opts_.l3_miss_gate > 0.0f || opts_.max_l3_per_layer >= 0));
  const bool need_res = (opts_.sticky_router_bias > 0.0f || want_l3_budget);

  const bool use_side_l1 = side_l1_active_ && (K < 16);
  float eff_l3_gate = 0.0f;
  int eff_max_l3 = -1;
  float eff_k0_guard = 0.62f;
  int warm_l3_layer_cap = -1;  // Caps unique new L3 loads/layer during large-batch cold warm-up (0 L2 thrash!).
  const std::uint8_t* res_dev = nullptr;
  if (need_res) {
    // During large-batch prefill (use_side_l1==false), exclude Tier 1B-only experts on GPU 0 from the
    // residency mask so 0-NVME TURBO routes exclusively to primary GPU L1A + L2 RAM (ZERO sidecar GPU stalls!).
    cache_->fill_layer_residency_mask(lid, h_resident_, true, use_side_l1);
    if (want_l3_budget) {
      if (opts_.max_l3_per_layer >= 0) {
        int n_res = 0;
        for (int e = 0; e < cfg.n_routed_experts; ++e) n_res += (h_resident_[e] != 0);
        const auto& cs = cache_->stats();
        const std::size_t total_slots =
            cs.l1_pinned_count + cs.l1_lru_slots + (use_side_l1 ? cs.l1_remote_slots : 0ULL) + cs.l2_ram_slots;
        const int per_layer_cap = static_cast<int>(total_slots / std::max<std::size_t>(1, cfg.n_layers));
        const int warm_floor = std::clamp(per_layer_cap / 2, 16, 48);
        if (n_res >= warm_floor) {
          eff_max_l3 = opts_.max_l3_per_layer;
          eff_l3_gate = opts_.l3_miss_gate;
          eff_k0_guard = (budget_mode == L3BudgetMode::Prefill && opts_.max_l3_per_layer == 0) ? 0.0f : 0.62f;
        } else if (budget_mode == L3BudgetMode::Decode) {
          // Cold-start decode warm-up guard: never starve a cold layer (~10 pinned experts) with max_l3=0!
          // Allow up to 2 L3 misses/layer until L1+L2 warms to `warm_floor` (~44-48 experts/layer), then drop to 0-NVMe!
          eff_max_l3 = std::max(opts_.max_l3_per_layer, 2);
          eff_l3_gate = std::max(opts_.l3_miss_gate, 0.12f);
          eff_k0_guard = 0.62f;
        } else {
          eff_max_l3 = std::max(opts_.max_l3_per_layer, 1);
          eff_l3_gate = std::max(opts_.l3_miss_gate, 0.14f);
          eff_k0_guard = 0.62f;
          // With K=512 prefill chunks, uncapped 1 miss/token would load ~350 experts/layer (14,000 total),
          // wiping the ~2,550-slot global L2 RAM every single chunk! Cap to the exact `warm_floor - n_res`
          // hottest missing experts so Chunk 1 warms all 40 layers into L2 ONCE (~15 GB) with 0 evictions!
          if (opts_.max_l3_per_layer == 0) {
            warm_l3_layer_cap = std::max(1, warm_floor - n_res);
          }
        }
      } else {
        eff_l3_gate = opts_.l3_miss_gate;
        eff_max_l3 = -1;
        eff_k0_guard = 0.62f;
      }
    }
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_resident_, h_resident_, static_cast<std::size_t>(cfg.n_routed_experts),
        cudaMemcpyHostToDevice, compute_stream_));
    res_dev = d_resident_;
  }

  kernels::launch_deepseek_router_bf16w_f32(
      d_x_norm_, lw.gate_weight, lw.gate_bias, res_dev,
      d_topk_idx_, d_topk_w_, K, cfg.dim, cfg.n_routed_experts, K_ACT,
      cfg.gate_temp, cfg.route_scale, cfg.norm_topk_prob, opts_.sticky_router_bias, compute_stream_,
      eff_l3_gate, eff_max_l3, eff_k0_guard);
  kernels::launch_paley_rht_in(d_x_norm_, spine_.sign_5120, spine_.paley_5120, d_x_rot_5120_, K, cfg.dim, 1.0f, compute_stream_);
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_topk_idx_, d_topk_idx_, static_cast<std::size_t>(K * K_ACT) * sizeof(int), cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_topk_w_, d_topk_w_, static_cast<std::size_t>(K * K_ACT) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
  const std::size_t vec_bytes = static_cast<std::size_t>(K) * static_cast<std::size_t>(cfg.dim) * sizeof(float);
  bool side_x_bounce_ready = false;
  if (use_side_l1) {
    // Piggyback the tiny 20 KiB rotated activation onto the ALREADY-required router sync (~1.5 us, zero extra syncs!).
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_x_rot_bounce_, d_x_rot_5120_, vec_bytes, cudaMemcpyDeviceToHost, compute_stream_));
    side_x_bounce_ready = true;
  }
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  last_timings_.router_ms += elapsed_ms(tr0);

  // 2. Deduplicate unique experts across all K tokens and map each unique expert to its (t, rw) uses
  //    (grouping by unique expert keeps each 11 MB weight hot in primary GPU's 72 MB L2 cache across tokens!).
  const auto tf0 = Clock::now();
  std::vector<std::pair<int, int>> unique_experts;
  std::vector<std::vector<std::pair<int, float>>> unique_uses;
  unique_experts.reserve(static_cast<std::size_t>(K * K_ACT));
  unique_uses.reserve(static_cast<std::size_t>(K * K_ACT));
  // O(1) stack lookup table eliminates 40x/token std::unordered_map heap allocations (n_routed_experts == 384).
  constexpr int kFastEidCap = 512;
  std::int16_t fast_eid_map[kFastEidCap];
  const bool use_fast_map = (cfg.n_routed_experts <= kFastEidCap);
  if (use_fast_map) {
    std::memset(fast_eid_map, -1, static_cast<std::size_t>(cfg.n_routed_experts) * sizeof(std::int16_t));
  }
  std::unordered_map<int, std::size_t> eid_to_unique_fallback;
  for (int t = 0; t < K; ++t) {
    for (int k = 0; k < K_ACT; ++k) {
      const int eid = h_topk_idx_[t * K_ACT + k];
      const float rw = h_topk_w_[t * K_ACT + k];
      if (eid < 0 || rw == 0.0f) continue;  // Cleanly dropped weak L3 miss!
      if (use_fast_map && eid < cfg.n_routed_experts) {
        const std::int16_t existing = fast_eid_map[eid];
        if (existing < 0) {
          const std::size_t u = unique_experts.size();
          fast_eid_map[eid] = static_cast<std::int16_t>(u);
          unique_experts.emplace_back(lid, eid);
          unique_uses.push_back({{t, rw}});
        } else {
          unique_uses[static_cast<std::size_t>(existing)].emplace_back(t, rw);
        }
      } else {
        auto it = eid_to_unique_fallback.find(eid);
        if (it == eid_to_unique_fallback.end()) {
          const std::size_t u = unique_experts.size();
          eid_to_unique_fallback[eid] = u;
          unique_experts.emplace_back(lid, eid);
          unique_uses.push_back({{t, rw}});
        } else {
          unique_uses[it->second].emplace_back(t, rw);
        }
      }
    }
  }

  // Enforce per-layer cold-start prefill L3 budget so Chunk 1 warms ONLY the top `warm_l3_layer_cap`
  // highest-weight experts per layer into L2 RAM (0 cross-layer L2 evictions -> 0 GB NVMe from Chunk 2 on!).
  if (warm_l3_layer_cap >= 0 && res_dev != nullptr) {
    struct UnresCand {
      std::size_t u_idx;
      float total_rw;
    };
    std::vector<UnresCand> unres;
    unres.reserve(unique_experts.size());
    for (std::size_t u = 0; u < unique_experts.size(); ++u) {
      const int eid = unique_experts[u].second;
      if (eid >= 0 && eid < cfg.n_routed_experts && h_resident_[eid] == 0) {
        float sum_rw = 0.0f;
        for (const auto& [t, rw] : unique_uses[u]) sum_rw += rw;
        unres.push_back({u, sum_rw});
      }
    }
    if (unres.size() > static_cast<std::size_t>(warm_l3_layer_cap)) {
      const std::size_t keep_n = static_cast<std::size_t>(warm_l3_layer_cap);
      std::partial_sort(
          unres.begin(), unres.begin() + static_cast<std::ptrdiff_t>(keep_n), unres.end(),
          [](const UnresCand& a, const UnresCand& b) { return a.total_rw > b.total_rw; });
      std::vector<std::uint8_t> keep_u(unique_experts.size(), 1u);
      for (std::size_t i = keep_n; i < unres.size(); ++i) keep_u[unres[i].u_idx] = 0u;
      std::size_t w = 0;
      for (std::size_t u = 0; u < unique_experts.size(); ++u) {
        if (!keep_u[u]) continue;
        if (w != u) {
          unique_experts[w] = unique_experts[u];
          unique_uses[w] = std::move(unique_uses[u]);
        }
        ++w;
      }
      unique_experts.resize(w);
      unique_uses.resize(w);
    }
  }

  // Optional Neuron/Expert Lens capture check (0% overhead when not probing!).
  bool capture_neurons_here = false;
  if (probe_state_ && probe_state_->capture_neurons && K == 1) {
    if (probe_state_->target_layer >= 0) {
      capture_neurons_here = (lid == probe_state_->target_layer);
    } else {
      for (int tl : probe_state_->tap_layers) {
        if (lid == tl) capture_neurons_here = true;
      }
    }
  }

  auto record_unit = [&](const std::string& kind, int expert_id, float rw,
                         const float* d_act, const float* d_write_vec, cudaStream_t st) {
    std::vector<float> h_act(static_cast<std::size_t>(cfg.moe_inter_dim));
    std::vector<float> h_vec(static_cast<std::size_t>(cfg.dim));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_act.data(), d_act, h_act.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, st));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_vec.data(), d_write_vec, h_vec.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, st));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(st));
    int best_n = 0;
    float best_val = 0.0f;
    for (int i = 0; i < cfg.moe_inter_dim; ++i) {
      if (std::abs(h_act[i]) > std::abs(best_val)) {
        best_val = h_act[i];
        best_n = i;
      }
    }
    double ss = 0.0;
    for (float v : h_vec) ss += static_cast<double>(v) * static_cast<double>(v);
    const float wnorm = static_cast<float>(std::sqrt(ss));
    CapturedNeuronRaw raw;
    raw.layer = lid;
    raw.kind = kind;
    raw.expert = expert_id;
    raw.top_neuron = best_n;
    raw.pole = (best_val >= 0.0f) ? 1 : -1;
    raw.activation = (rw > 1e-6f) ? (best_val / rw) : best_val;
    raw.router_weight = rw;
    raw.write_norm = wnorm;
    raw.effect_size = wnorm;
    raw.write_vec = std::move(h_vec);
    probe_state_->neurons.push_back(std::move(raw));
  };

  // 2A. Immediately launch BATCHED shared expert for all K tokens on compute_stream_ (reads shared weights ONCE for K<=6!)
  if (capture_neurons_here) {
    kernels::launch_rtr_gate_up_swiglu_f32(
        WeightRate::RTR4, lw.shared_w1.codes, lw.shared_w1.scales, lw.shared_w3.codes, lw.shared_w3.scales,
        cb4, d_x_rot_5120_, moe_ws_.act_buf, cfg.moe_inter_dim, cfg.dim, cfg.swiglu_limit, 1.0f, compute_stream_);
    kernels::launch_paley_rht_in(moe_ws_.act_buf, spine_.sign_2304, spine_.paley_2304, moe_ws_.act_rot_buf, 1, cfg.moe_inter_dim, 1.0f, compute_stream_);
    kernels::launch_rtr_gemv_f32(
        WeightRate::RTR4, lw.shared_w2.codes, lw.shared_w2.scales, cb4, moe_ws_.act_rot_buf,
        d_sub_out_, cfg.dim, cfg.moe_inter_dim, compute_stream_);
    record_unit("shared_mlp", -1, 1.0f, moe_ws_.act_buf, d_sub_out_, compute_stream_);
  } else if (K >= 6 && tc_ws_.cublas_handle != nullptr) {
    kernels::launch_shared_expert_ffn_tc(
        lw.shared_w1.codes, lw.shared_w1.scales,
        lw.shared_w3.codes, lw.shared_w3.scales,
        lw.shared_w2.codes, lw.shared_w2.scales,
        spine_.rtr_codebooks(), tc_ws_,
        d_x_rot_5120_, d_sub_out_, K, cfg.dim, cfg.moe_inter_dim, cfg.swiglu_limit, compute_stream_);
  } else {
    for (int t0 = 0; t0 < K; t0 += 6) {
      const int tb = std::min(6, K - t0);
      kernels::RtrBatchSlice6 sl_up, sl_dn;
      sl_up.count = tb;
      sl_dn.count = tb;
      for (int b = 0; b < tb; ++b) {
        sl_up.in_idx[b] = t0 + b;
        sl_up.out_idx[b] = b;
        sl_up.rw[b] = 1.0f;
        sl_dn.in_idx[b] = b;
        sl_dn.out_idx[b] = t0 + b;
      }
      kernels::launch_rtr_gate_up_swiglu_slice_f32(
          WeightRate::RTR4, lw.shared_w1.codes, lw.shared_w1.scales, lw.shared_w3.codes, lw.shared_w3.scales,
          cb4, d_x_rot_5120_, moe_ws_.act_buf, cfg.moe_inter_dim, cfg.dim, cfg.swiglu_limit, sl_up, compute_stream_);
      kernels::launch_paley_rht_in(
          moe_ws_.act_buf, spine_.sign_2304, spine_.paley_2304, moe_ws_.act_rot_buf, tb, cfg.moe_inter_dim, 1.0f, compute_stream_);
      kernels::launch_rtr_gemm_slice_f32<false>(
          WeightRate::RTR4, lw.shared_w2.codes, lw.shared_w2.scales, cb4, moe_ws_.act_rot_buf,
          d_sub_out_, cfg.dim, cfg.moe_inter_dim, sl_dn, compute_stream_);
    }
  }

  auto run_routed_uses = [&](const auto& h, int eid, const std::vector<std::pair<int, float>>& uses) {
    if (capture_neurons_here || uses.size() == 1) {
      for (const auto& [t, rw] : uses) {
        const float* xraw_t = d_x_norm_ + static_cast<std::size_t>(t) * cfg.dim;
        const float* xrot_t = d_x_rot_5120_ + static_cast<std::size_t>(t) * cfg.dim;
        float* sub_t = d_sub_out_ + static_cast<std::size_t>(t) * cfg.dim;
        if (capture_neurons_here && t == 0) {
          WHALORD_CUDA_CHECK(cudaMemsetAsync(moe_ws_.out_buf, 0, static_cast<std::size_t>(cfg.dim) * sizeof(float), compute_stream_));
          kernels::launch_hybrid_expert_ffn_decode(
              h.rate, h.device_ptr, xraw_t, xrot_t,
              spine_.rtr_codebooks(), moe_ws_, moe_ws_.out_buf,
              cfg.dim, cfg.moe_inter_dim, rw, cfg.swiglu_limit, compute_stream_);
          kernels::launch_vec_add_f32(sub_t, moe_ws_.out_buf, cfg.dim, compute_stream_);
          record_unit("moe_expert", eid, rw, moe_ws_.act_buf, moe_ws_.out_buf, compute_stream_);
        } else {
          kernels::launch_hybrid_expert_ffn_decode(
              h.rate, h.device_ptr, xraw_t, xrot_t,
              spine_.rtr_codebooks(), moe_ws_, sub_t,
              cfg.dim, cfg.moe_inter_dim, rw, cfg.swiglu_limit, compute_stream_);
        }
      }
    } else {
      int toks[kMaxBatch];
      float rws[kMaxBatch];
      const int cnt = static_cast<int>(uses.size());
      for (int i = 0; i < cnt; ++i) {
        toks[i] = uses[i].first;
        rws[i] = uses[i].second;
      }
      if (cnt >= 6 && tc_ws_.cublas_handle != nullptr) {
        kernels::launch_hybrid_expert_ffn_tc(
            h.rate, h.device_ptr, d_x_norm_, d_x_rot_5120_,
            spine_.rtr_codebooks(), tc_ws_, d_sub_out_,
            cfg.dim, cfg.moe_inter_dim, toks, rws, cnt, cfg.swiglu_limit, compute_stream_);
      } else {
        kernels::launch_hybrid_expert_ffn_batch(
            h.rate, h.device_ptr, d_x_norm_, d_x_rot_5120_,
            spine_.rtr_codebooks(), moe_ws_, d_sub_out_,
            cfg.dim, cfg.moe_inter_dim, toks, rws, cnt, cfg.swiglu_limit, compute_stream_);
      }
    }
  };

  auto run_routed_uses_side = [&](const auto& h, int eid, const std::vector<std::pair<int, float>>& uses) {
    if (capture_neurons_here || uses.size() == 1) {
      for (const auto& [t, rw] : uses) {
        const float* xrot_t = d_x_rot_side_ + static_cast<std::size_t>(t) * cfg.dim;
        float* sub_t = d_sub_out_side_ + static_cast<std::size_t>(t) * cfg.dim;
        if (capture_neurons_here && t == 0) {
          WHALORD_CUDA_CHECK(cudaMemsetAsync(side_moe_ws_.out_buf, 0, static_cast<std::size_t>(cfg.dim) * sizeof(float), side_compute_stream_));
          kernels::launch_hybrid_expert_ffn_decode(
              h.rate, h.device_ptr, nullptr, xrot_t,
              side_rtr_cbs_, side_moe_ws_, side_moe_ws_.out_buf,
              cfg.dim, cfg.moe_inter_dim, rw, cfg.swiglu_limit, side_compute_stream_);
          kernels::launch_vec_add_f32(sub_t, side_moe_ws_.out_buf, cfg.dim, side_compute_stream_);
          record_unit("moe_expert", eid, rw, side_moe_ws_.act_buf, side_moe_ws_.out_buf, side_compute_stream_);
        } else {
          kernels::launch_hybrid_expert_ffn_decode(
              h.rate, h.device_ptr, nullptr, xrot_t,
              side_rtr_cbs_, side_moe_ws_, sub_t,
              cfg.dim, cfg.moe_inter_dim, rw, cfg.swiglu_limit, side_compute_stream_);
        }
      }
    } else {
      int toks[kMaxBatch];
      float rws[kMaxBatch];
      const int cnt = static_cast<int>(uses.size());
      for (int i = 0; i < cnt; ++i) {
        toks[i] = uses[i].first;
        rws[i] = uses[i].second;
      }
      kernels::launch_hybrid_expert_ffn_batch(
          h.rate, h.device_ptr, nullptr, d_x_rot_side_,
          side_rtr_cbs_, side_moe_ws_, d_sub_out_side_,
          cfg.dim, cfg.moe_inter_dim, toks, rws, cnt, cfg.swiglu_limit, side_compute_stream_);
    }
  };

  bool side_x_uploaded = false;
  bool side_work_launched = false;
  bool side_d2h_queued = false;
  const int n_vec_elems = K * cfg.dim;
  const int n_vec4_blocks = ((n_vec_elems >> 2) + 255) / 256;
  auto ensure_side_ready = [&]() {
    if (!side_x_bounce_ready) {
      WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_x_rot_bounce_, d_x_rot_5120_, vec_bytes, cudaMemcpyDeviceToHost, compute_stream_));
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      side_x_bounce_ready = true;
    }
    WHALORD_CUDA_CHECK(cudaSetDevice(side_l1_dev_));
    if (!side_x_uploaded) {
      if (cache_->remote_l1_copy_busy()) {
        // Bypass GPU 0's busy H2D Copy Engine via zero-copy mapped load when a background shadow copy is in flight.
        copy_vec_f32_kernel<<<n_vec4_blocks, 256, 0, side_compute_stream_>>>(
            d_x_rot_side_, d_x_rot_mapped_side_, n_vec_elems);
      } else {
        // Fast single 20 KiB burst DMA (~12 us) when GPU 0's H2D Copy Engine is idle!
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_x_rot_side_, h_x_rot_bounce_, vec_bytes, cudaMemcpyHostToDevice, side_compute_stream_));
      }
      WHALORD_CUDA_CHECK(cudaMemsetAsync(d_sub_out_side_, 0, vec_bytes, side_compute_stream_));
      side_x_uploaded = true;
    }
  };
  cudaStream_t eff_side_copy = use_side_l1 ? side_copy_stream_ : nullptr;

  // Process unique experts in safe sub-batches (<= 32 experts/slice for 256 MiB staging ring, always 1 slice for K=1 decode!)
  // Uses zero-host-sync CUDA event handoff (`staging_free_ev_`) so `copy_stream_` & `compute_stream_` stay
  // 100% pipelined without host stalls, and GPU 0 (`side_compute_stream_`) runs asynchronously across ALL slices!
  constexpr std::size_t kMaxUniqueSlice = 32;
  for (std::size_t slice_start = 0; slice_start < unique_experts.size(); slice_start += kMaxUniqueSlice) {
    if (slice_start > 0) {
      // GPU-side event dependency only (ZERO host cudaStreamSynchronize & ZERO sidecar GPU inter-slice stall!):
      // copy_stream_ waits for previous slice's kernels to finish reading staging ring before overwriting it.
      WHALORD_CUDA_CHECK(cudaEventRecord(staging_free_ev_, compute_stream_));
      WHALORD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, staging_free_ev_, 0));
    }
    const std::size_t slice_end = std::min(slice_start + kMaxUniqueSlice, unique_experts.size());
    std::vector<std::pair<int, int>> slice_ids(
        unique_experts.begin() + static_cast<std::ptrdiff_t>(slice_start),
        unique_experts.begin() + static_cast<std::ptrdiff_t>(slice_end));

    // Phase A (zero blocking!): resolve ALL Tier 0 + Tier 1A (primary GPU) + Tier 1B (sidecar GPU) hits
    // AND kick off parallel L2 RAM -> GPU 1 / GPU 0 H2D DMAs!
    cache_->begin_acquire_batch(slice_ids, acquire_plan_, copy_stream_, eff_side_copy, use_side_l1);

    // Immediately fire Tier 1B Remote L1 hits on secondary GPU (no sync -> runs in true parallel with GPU 1!)
    if (!acquire_plan_.remote_hit_indices.empty()) {
      ensure_side_ready();
      for (std::size_t lu : acquire_plan_.remote_hit_indices) {
        run_routed_uses_side(acquire_plan_.handles[lu], slice_ids[lu].second, unique_uses[slice_start + lu]);
      }
      side_work_launched = true;
      WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    }

    // Immediately launch ALL Tier 0 + Tier 1A hits on main GPU
    // WHILE GPU 0 crunches Tier 1B hits, PCIe DMAs L2 hits, AND CPU prepares O_DIRECT NVMe reads!
    for (std::size_t lu : acquire_plan_.hit_indices) {
      run_routed_uses(acquire_plan_.handles[lu], slice_ids[lu].second, unique_uses[slice_start + lu]);
    }

    // Phase B: Run parallel 4K-aligned O_DIRECT NVMe reads for L3 misses (overlapping with BOTH GPUs!)
    cache_->finish_acquire_batch(acquire_plan_, copy_stream_, eff_side_copy);

    // Fire Tier 1B newly promoted experts on secondary GPU (and overlap 20 KiB D2H return on final slice!)
    if (!acquire_plan_.remote_miss_indices.empty()) {
      ensure_side_ready();
      if (acquire_plan_.any_remote_h2d_queued) {
        WHALORD_CUDA_CHECK(cudaEventRecord(side_copy_done_ev_, side_copy_stream_));
        WHALORD_CUDA_CHECK(cudaStreamWaitEvent(side_compute_stream_, side_copy_done_ev_, 0));
      }
      for (std::size_t lu : acquire_plan_.remote_miss_indices) {
        run_routed_uses_side(acquire_plan_.handles[lu], slice_ids[lu].second, unique_uses[slice_start + lu]);
      }
      side_work_launched = true;
      if (slice_end == unique_experts.size()) {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            h_sub_out_bounce_, d_sub_out_side_, vec_bytes, cudaMemcpyDeviceToHost, side_compute_stream_));
        side_d2h_queued = true;
      }
      WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    } else if (side_work_launched && slice_end == unique_experts.size()) {
      WHALORD_CUDA_CHECK(cudaSetDevice(side_l1_dev_));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_sub_out_bounce_, d_sub_out_side_, vec_bytes, cudaMemcpyDeviceToHost, side_compute_stream_));
      side_d2h_queued = true;
      WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    }

    // Phase C: Execute remaining (L2/L3 miss) routed experts on main GPU!
    if (acquire_plan_.any_h2d_queued) {
      WHALORD_CUDA_CHECK(cudaEventRecord(copy_done_ev_, copy_stream_));
      WHALORD_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, copy_done_ev_, 0));
    }
    for (std::size_t lu : acquire_plan_.miss_indices) {
      run_routed_uses(acquire_plan_.handles[lu], slice_ids[lu].second, unique_uses[slice_start + lu]);
    }
  }

  // Merge GPU 0's 20 KiB accumulated FFN output back into GPU 1's `d_sub_out_` (100% bit-exact FP32 sum!).
  if (side_work_launched) {
    WHALORD_CUDA_CHECK(cudaSetDevice(side_l1_dev_));
    if (!side_d2h_queued) {
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_sub_out_bounce_, d_sub_out_side_, vec_bytes, cudaMemcpyDeviceToHost, side_compute_stream_));
    }
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(side_compute_stream_));
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_remote_out_main_, h_sub_out_bounce_, vec_bytes, cudaMemcpyHostToDevice, compute_stream_));
    kernels::launch_vec_add_f32(d_sub_out_, d_remote_out_main_, K * cfg.dim, compute_stream_);
  }
  last_timings_.expert_fetch_ms += elapsed_ms(tf0);
}

void DeepSeekV41Runtime::forward_batch_layers(
    const int* token_ids, int start_pos, int K, LogitsMode logits_mode, L3BudgetMode budget_mode,
    const ResidualPatch* patch) {
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  ensure_kv_capacity(static_cast<std::size_t>(start_pos + K));
  if (kv_sidecar_active_) {
    kv_write_ring_idx_ = (kv_write_ring_idx_ + 1) % kKvWriteRing;
    if (kv_ring_in_flight_[kv_write_ring_idx_]) {
      WHALORD_CUDA_CHECK(cudaEventSynchronize(kv_h2d_done_ev_[kv_write_ring_idx_]));
      kv_ring_in_flight_[kv_write_ring_idx_] = false;
    }
    kv_async_writes_this_step_ = false;
  }
  const auto& cfg = manifest_.config;
  const int D = cfg.dim;

  // Record compressed tokens for Engram 2..4-gram hashing & lookup embeddings on host.
  const auto& tmap = spine_.engram_hash().token_map;
  if (static_cast<std::size_t>(start_pos + K) > engram_history_.size()) {
    engram_history_.resize(static_cast<std::size_t>(start_pos + K), 0);
  }
  for (int t = 0; t < K; ++t) {
    const int tid = token_ids[t];
    engram_history_[static_cast<std::size_t>(start_pos + t)] =
        (tid >= 0 && static_cast<std::size_t>(tid) < tmap.size()) ? tmap[tid] : 0;
    spine_.lookup_embed_f32(tid, h_embed_batch_ + static_cast<std::size_t>(t) * D);
  }

  // Kick off async background prefetch of Layer 1's Engram FP4 rows right BEFORE Layer 0 runs
  // (completely hides Layer 1's ~4-6 ms random NVMe latency behind Layer 0 compute!).
  // Layer 14's Engram prefetch is launched right after Layer 1 consumes its rows!
  if (engram_store_.is_open()) {
    auto launch_prefetch = [&](int eidx) {
      start_engram_prefetch_async(eidx, start_pos, K);
    };
    launch_prefetch(0);
  }

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_x_, h_embed_batch_, static_cast<std::size_t>(K) * D * sizeof(float),
      cudaMemcpyHostToDevice, compute_stream_));
  repeat_4_streams_batch_kernel<<<dim3((D + 255) / 256, K), 256, 0, compute_stream_>>>(d_x_, d_h_, K, D);
  if (patch && patch->d_unit_vec && patch->block_idx == -1 &&
      patch->tok_slot >= 0 && patch->tok_slot < K) {
    if (patch->additive) {
      patch_4stream_additive_f32_kernel<<<1, 256, 0, compute_stream_>>>(
          d_h_, patch->d_unit_vec, patch->tok_slot, D, cfg.hc_mult, patch->scale);
    } else {
      patch_4stream_rms_matched_f32_kernel<<<1, 256, 0, compute_stream_>>>(
          d_h_, patch->d_unit_vec, patch->tok_slot, D, cfg.hc_mult, patch->scale, patch->blend);
    }
  }

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_pre_mix_, d_id_pre_, static_cast<std::size_t>(K) * 4 * sizeof(float),
      cudaMemcpyDeviceToDevice, compute_stream_));

  for (int lid = 0; lid < cfg.n_layers; ++lid) {
    const auto& lw = spine_.layers[lid];
    const std::size_t ev_base = static_cast<std::size_t>(lid) * 5ULL;
    if (lw.has_engram) {
      run_engram_batch(lid, lw.engram_layer_idx, start_pos, K);
      // Right after Layer 1 finishes consuming engram 0, kick off async prefetch of Layer 14's engram 1!
      const bool need_engram1 = (!probe_state_ || probe_state_->stop_after_layer < 0 ||
                                 probe_state_->stop_after_layer >= 14);
      if (lw.engram_layer_idx == 0 && engram_store_.is_open() && need_engram1) {
        start_engram_prefetch_async(1, start_pos, K);
      }
    }

    // Capture mean(h_streams) right before layers 37, 38, 39 for DSpark!
    for (int ti = 0; ti < static_cast<int>(cfg.dspark_target_layer_ids.size()) && ti < 3; ++ti) {
      if (cfg.dspark_target_layer_ids[ti] == lid) {
        mean_4_streams_batch_kernel<<<dim3((D + 255) / 256, K), 256, 0, compute_stream_>>>(
            d_h_, d_main_hiddens_, ti, K, D);
      }
    }

    // Attention sub-block (ping-pong d_h_ <-> d_h_res_ eliminates 80x 80 KiB D2D copies/tok!)
    if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_base + 0], compute_stream_));
    kernels::launch_hc_mixes_and_sinkhorn_f32(
        d_h_, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
        d_next_pre_mix_, d_post_mix_, d_comb_mix_, K, D,
        cfg.hc_sinkhorn_iters, cfg.hc_eps, static_cast<float>(cfg.norm_eps), compute_stream_);
    kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, K, D, compute_stream_);

    // 100% Lossless Pre-Attention Async Lookahead NVMe Prefetch:
    // Predict Layer `lid`'s MoE experts from pre-attention `d_x_` BEFORE Attention runs (~85-92% exact hit!),
    // overlapping O_DIRECT NVMe reads with ALL of Attention + HC/Norm/Router/Shared/L1-hits!
    if (opts_.enable_lookahead && K <= kMaxSpecBatch &&
        !(budget_mode != L3BudgetMode::Exact && opts_.max_l3_per_layer == 0) && !probe_state_) {
      const int K_ACT = cfg.n_activated_experts;
      kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.ffn_norm, d_x_norm_, K, D, static_cast<float>(cfg.norm_eps), compute_stream_);
      kernels::launch_deepseek_router_bf16w_f32(
          d_x_norm_, lw.gate_weight, lw.gate_bias, nullptr,
          d_topk_idx_, d_topk_w_, K, D, cfg.n_routed_experts, K_ACT,
          cfg.gate_temp, cfg.route_scale, cfg.norm_topk_prob, 0.0f, compute_stream_);
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_topk_idx_, d_topk_idx_, static_cast<std::size_t>(K * K_ACT) * sizeof(int),
          cudaMemcpyDeviceToHost, compute_stream_));
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      std::vector<std::pair<int, int>> pred;
      pred.reserve(static_cast<std::size_t>(K * K_ACT));
      for (int i = 0; i < K * K_ACT; ++i) pred.emplace_back(lid, h_topk_idx_[i]);
      cache_->start_prefetch_l2_async(pred);
    }

    kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.attn_norm, d_x_norm_, K, D, static_cast<float>(cfg.norm_eps), compute_stream_);
    kernels::launch_paley_rht_in(d_x_norm_, spine_.sign_5120, spine_.paley_5120, d_x_rot_5120_, K, D, 1.0f, compute_stream_);
    run_attention_batch(lid, start_pos, K);
    if (probe_state_ && probe_state_->capture_neurons && K == 1) {
      bool cap_here = (probe_state_->target_layer >= 0) ? (lid == probe_state_->target_layer) : false;
      if (probe_state_->target_layer < 0) {
        for (int tl : probe_state_->tap_layers) {
          if (lid == tl) cap_here = true;
        }
      }
      if (cap_here) {
        std::vector<float> h_vec(static_cast<std::size_t>(D));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_vec.data(), d_sub_out_, h_vec.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        int best_c = 0;
        float best_val = 0.0f;
        double ss = 0.0;
        for (int i = 0; i < D; ++i) {
          ss += static_cast<double>(h_vec[i]) * static_cast<double>(h_vec[i]);
          if (std::abs(h_vec[i]) > std::abs(best_val)) {
            best_val = h_vec[i];
            best_c = i;
          }
        }
        CapturedNeuronRaw raw;
        raw.layer = lid;
        raw.kind = "attn_hc";
        raw.expert = -1;
        raw.top_neuron = best_c;
        raw.pole = (best_val >= 0.0f) ? 1 : -1;
        raw.activation = best_val;
        raw.router_weight = 1.0f;
        raw.write_norm = static_cast<float>(std::sqrt(ss));
        raw.effect_size = raw.write_norm;
        raw.write_vec = std::move(h_vec);
        probe_state_->neurons.push_back(std::move(raw));
      }
    }
    kernels::launch_hc_post_f32(d_sub_out_, d_h_, d_post_mix_, d_comb_mix_, d_h_res_, K, D, compute_stream_);
    std::swap(d_h_, d_h_res_);
    std::swap(d_pre_mix_, d_next_pre_mix_);
    if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_base + 1], compute_stream_));

    // MoE FFN sub-block (ping-pong d_h_ <-> d_h_res_ with ZERO D2D copy!)
    kernels::launch_hc_mixes_and_sinkhorn_f32(
        d_h_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
        d_next_pre_mix_, d_post_mix_, d_comb_mix_, K, D,
        cfg.hc_sinkhorn_iters, cfg.hc_eps, static_cast<float>(cfg.norm_eps), compute_stream_);
    kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, K, D, compute_stream_);
    kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.ffn_norm, d_x_norm_, K, D, static_cast<float>(cfg.norm_eps), compute_stream_);
    if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_base + 2], compute_stream_));
    run_moe_batch(lid, K, budget_mode);
    if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_base + 3], compute_stream_));
    kernels::launch_hc_post_f32(d_sub_out_, d_h_, d_post_mix_, d_comb_mix_, d_h_res_, K, D, compute_stream_);
    std::swap(d_h_, d_h_res_);
    std::swap(d_pre_mix_, d_next_pre_mix_);

    // Optional Patchscopes / SelfIE / JVP single-token residual injection (0% overhead when null!)
    if (patch && patch->d_unit_vec && patch->block_idx == lid &&
        patch->tok_slot >= 0 && patch->tok_slot < K) {
      if (patch->additive) {
        patch_4stream_additive_f32_kernel<<<1, 256, 0, compute_stream_>>>(
            d_h_, patch->d_unit_vec, patch->tok_slot, D, cfg.hc_mult, patch->scale);
      } else {
        patch_4stream_rms_matched_f32_kernel<<<1, 256, 0, compute_stream_>>>(
            d_h_, patch->d_unit_vec, patch->tok_slot, D, cfg.hc_mult, patch->scale, patch->blend);
      }
    }

    // Live 4-stream HC Directional Orthogonalization (Abliteration & One-Sided Xenobrane Ablation)
    // + Additive Steering (fixed & per-stream RMS-matched, 0% overhead when off!)
    if (ablate_any_active_) {
      const auto& ops = ablate_layer_ops_[static_cast<std::size_t>(lid)];
      for (const auto& op : ops) {
        kernels::launch_hc_ablate_4stream_f32(
            d_h_, op.d_u_hat, op.alphas[0], op.alphas[1], op.alphas[2], op.alphas[3],
            K, D, compute_stream_, op.positive_only);
      }
    }
    if (steer_any_active_ && steer_layer_active_[static_cast<std::size_t>(lid)]) {
      add_steering_4stream_kernel<<<dim3((4 * D + 255) / 256, K), 256, 0, compute_stream_>>>(
          d_h_, d_steer_delta_ + static_cast<std::size_t>(lid) * 4ULL * D, K, D);
    }
    if (steer_rms_any_active_ && steer_rms_layer_active_[static_cast<std::size_t>(lid)]) {
      add_steering_rms_matched_4stream_kernel<<<dim3(4, K), 256, 0, compute_stream_>>>(
          d_h_, d_steer_rms_delta_ + static_cast<std::size_t>(lid) * 4ULL * D, K, D);
    }

    // Live multi-depth tap capture for TapScopeItem & Xenobrane (default 8 taps: L4,L9,L14,L19,L24,L29,L34 + Final)
    if (any_tap_enabled() && !probe_state_ && !suppress_taps_) {
      for (int d = 0; d < static_cast<int>(live_tap_layers_.size()); ++d) {
        if (lid == live_tap_layers_[static_cast<std::size_t>(d)]) {
          capture_tap_mean4_bf16_kernel<<<(D + 255) / 256, 256, 0, compute_stream_>>>(
              d_h_ + static_cast<std::size_t>(K - 1) * 4ULL * D,
              d_tap_buf_ + static_cast<std::size_t>(d) * D, D);
        }
      }
    }

    // Optional probe / residual / trajectory capture (0% overhead during normal generation!)
    if (probe_state_ && probe_state_->active) {
      if (probe_state_->capture_trajectory && probe_state_->traj_out) {
        std::vector<float> h_all(static_cast<std::size_t>(K) * 4ULL * D);
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_all.data(), d_h_, h_all.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        auto& dst = probe_state_->traj_out->layer_mix_bf16;
        const std::size_t T_tot = static_cast<std::size_t>(probe_state_->traj_total_tokens);
        for (int t = 0; t < K; ++t) {
          const float* hb = h_all.data() + static_cast<std::size_t>(t) * 4ULL * D;
          std::uint16_t* row = dst.data() + (static_cast<std::size_t>(lid) * T_tot +
                                             static_cast<std::size_t>(probe_state_->traj_tokens_offset + t)) * D;
          for (int i = 0; i < D; ++i) {
            const float m = 0.25f * (hb[0 * D + i] + hb[1 * D + i] + hb[2 * D + i] + hb[3 * D + i]);
            row[i] = host_f32_to_bf16(m);
          }
        }
      }
      if (probe_state_->capture_all_layers) {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            probe_state_->all_layers_h4.data() + static_cast<std::size_t>(lid) * 4ULL * D,
            d_h_ + static_cast<std::size_t>(K - 1) * 4ULL * D,
            4ULL * D * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      }
      if (probe_state_->target_layer == lid && !probe_state_->capture_neurons &&
          !probe_state_->capture_all_layers && !probe_state_->capture_trajectory) {
        std::vector<float> h4(4ULL * D);
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            h4.data(), d_h_ + static_cast<std::size_t>(K - 1) * 4ULL * D,
            4ULL * D * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        probe_state_->single_layer_mix.resize(static_cast<std::size_t>(D));
        for (int i = 0; i < D; ++i) {
          probe_state_->single_layer_mix[i] = 0.25f * (h4[0 * D + i] + h4[1 * D + i] + h4[2 * D + i] + h4[3 * D + i]);
        }
      }
      if (probe_state_->tap_blocks && probe_state_->tap_accum &&
          probe_state_->tap_tok_end > probe_state_->tap_tok_start) {
        bool match_any = false;
        for (int b : *probe_state_->tap_blocks) {
          if (b == lid) { match_any = true; break; }
        }
        if (match_any) {
          std::vector<float> h_all(static_cast<std::size_t>(K) * 4ULL * D);
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_all.data(), d_h_, h_all.size() * sizeof(float),
                                             cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
          const int t0 = std::clamp(probe_state_->tap_tok_start, 0, K);
          const int t1 = std::clamp(probe_state_->tap_tok_end, t0, K);
          for (std::size_t si = 0; si < probe_state_->tap_blocks->size(); ++si) {
            if ((*probe_state_->tap_blocks)[si] != lid) continue;
            double* dst = probe_state_->tap_accum->data() + si * static_cast<std::size_t>(D);
            for (int t = t0; t < t1; ++t) {
              const float* hb = h_all.data() + static_cast<std::size_t>(t) * 4ULL * D;
              for (int i = 0; i < D; ++i) {
                const float m = 0.25f * (hb[0 * D + i] + hb[1 * D + i] + hb[2 * D + i] + hb[3 * D + i]);
                dst[i] += std::isfinite(m) ? static_cast<double>(m) : 0.0;
              }
            }
          }
        }
      }
      if (!probe_state_->tap_blocks) {
        for (int d = 0; d < 4; ++d) {
          if (lid == probe_state_->tap_layers[d] && !probe_state_->capture_all_layers &&
              !probe_state_->capture_trajectory && probe_state_->single_layer_mix.empty()) {
            probe_state_->depth_h4[d].resize(4ULL * D);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                probe_state_->depth_h4[d].data(),
                d_h_ + static_cast<std::size_t>(K - 1) * 4ULL * D,
                4ULL * D * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            probe_state_->depth_mix[d].resize(static_cast<std::size_t>(D));
            const float* h4 = probe_state_->depth_h4[d].data();
            for (int i = 0; i < D; ++i) {
              probe_state_->depth_mix[d][i] = 0.25f * (h4[0 * D + i] + h4[1 * D + i] + h4[2 * D + i] + h4[3 * D + i]);
            }
          }
        }
      }
    }

    if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_base + 4], compute_stream_));
    if (probe_state_ && probe_state_->active && probe_state_->stop_after_layer >= 0 &&
        lid >= probe_state_->stop_after_layer) {
      break;
    }
  }

  const bool early_exited =
      (probe_state_ && probe_state_->active && probe_state_->stop_after_layer >= 0 &&
       probe_state_->stop_after_layer < cfg.n_layers - 1);
  if (early_exited) {
    for (int i = 0; i < 2; ++i) wait_engram_prefetch(i);
  }
  const std::size_t ev_head = static_cast<std::size_t>(cfg.n_layers) * 5ULL;
  if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_head + 0], compute_stream_));
  const bool need_final_hc = !early_exited && (
                             (logits_mode != LogitsMode::None) ||
                             (any_tap_enabled() && !probe_state_ && !suppress_taps_) ||
                             (probe_state_ && probe_state_->active && !probe_state_->tap_blocks));
  if (need_final_hc) {
    kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, K, D, compute_stream_);
    if (any_tap_enabled() && !probe_state_ && !suppress_taps_) {
      capture_tap_vec_bf16_kernel<<<(D + 255) / 256, 256, 0, compute_stream_>>>(
          d_x_ + static_cast<std::size_t>(K - 1) * D,
          d_tap_buf_ + static_cast<std::size_t>(num_live_taps_ - 1) * D, D);
    }
    if (probe_state_ && probe_state_->active) {
      if (probe_state_->capture_trajectory && probe_state_->traj_out) {
        std::vector<float> h_fin(static_cast<std::size_t>(K) * D);
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_fin.data(), d_x_, h_fin.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        for (int t = 0; t < K; ++t) {
          std::uint16_t* row = probe_state_->traj_out->final_mix_bf16.data() +
                               static_cast<std::size_t>(probe_state_->traj_tokens_offset + t) * D;
          for (int i = 0; i < D; ++i) row[i] = host_f32_to_bf16(h_fin[static_cast<std::size_t>(t) * D + i]);
        }
      } else {
        probe_state_->final_mix.resize(static_cast<std::size_t>(D));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            probe_state_->final_mix.data(), d_x_ + static_cast<std::size_t>(K - 1) * D,
            static_cast<std::size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      }
    }
  }
  if (logits_mode != LogitsMode::None) {
    kernels::launch_rmsnorm_bf16w_f32(d_x_, spine_.final_norm, d_x_norm_, K, D, static_cast<float>(cfg.norm_eps), compute_stream_);
    kernels::launch_paley_rht_in(d_x_norm_, spine_.sign_5120, spine_.paley_5120, d_x_rot_5120_, K, D, 1.0f, compute_stream_);
    if (logits_mode == LogitsMode::LastOnly) {
      kernels::launch_lm6_gemv_f32(
          spine_.head_codes, spine_.head_scales, spine_.cb_lm6,
          d_x_rot_5120_ + static_cast<std::size_t>(K - 1) * D,
          d_logits_, cfg.vocab_size, D, compute_stream_);
    } else {
      kernels::launch_lm6_gemm_batch_f32(
          spine_.head_codes, spine_.head_scales, spine_.cb_lm6,
          d_x_rot_5120_, d_logits_, K, cfg.vocab_size, D, compute_stream_);
    }
  }
  if (profile_stages_) WHALORD_CUDA_CHECK(cudaEventRecord(stage_events_[ev_head + 1], compute_stream_));
  if (kv_sidecar_active_ && kv_async_writes_this_step_) {
    WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
    WHALORD_CUDA_CHECK(cudaEventRecord(kv_h2d_done_ev_[kv_write_ring_idx_], kv_stream_));
    kv_ring_in_flight_[kv_write_ring_idx_] = true;
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  }
}

int DeepSeekV41Runtime::prefill_prompt(
    const std::vector<int>& token_ids,
    float temperature,
    float top_p,
    int top_k,
    std::uint64_t rng_seed,
    int chunk_size) {
  if (token_ids.empty()) return 0;
  const int N = static_cast<int>(token_ids.size());
  const int C = std::clamp(chunk_size, 1, kMaxBatch);
  const auto& cfg = manifest_.config;

  int pos = 0;
  while (pos < N) {
    const int K = std::min(C, N - pos);
    const bool is_last_chunk = (pos + K == N);
    forward_batch_layers(
        token_ids.data() + pos, pos, K,
        is_last_chunk ? LogitsMode::LastOnly : LogitsMode::None,
        L3BudgetMode::Prefill);

    if (dspark_.loaded()) {
      // DSpark's KV cache is a ring of size `cfg.window_size`: any position < (N - 1 - window_size)
      // is guaranteed to be overwritten before decode begins, so skip dead early-prompt seeding!
      const int seed_start = std::max(0, (N - 1) - cfg.window_size);
      const int seed_cnt = is_last_chunk ? (K - 1) : K;
      for (int t = 0; t < seed_cnt; ++t) {
        if (pos + t < seed_start) continue;
        dspark_.seed_main_kv(
            d_main_hiddens_ + static_cast<std::size_t>(t) * 3ULL * cfg.dim,
            d_inv_freq_window_, pos + t, opts_.device_id, compute_stream_);
      }
      if (is_last_chunk) {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_last_main_hidden_,
            d_main_hiddens_ + static_cast<std::size_t>(K - 1) * 3ULL * cfg.dim,
            3ULL * cfg.dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        have_dspark_hidden_ = true;
      }
    }
    pos += K;
  }

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_logits_pinned_, d_logits_, static_cast<std::size_t>(cfg.vocab_size) * sizeof(float),
      cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  return sample_logits_host(
      h_logits_pinned_, temperature, top_p, top_k,
      rng_seed + static_cast<std::uint64_t>(N - 1) * 0x9E3779B97F4A7C15ULL);
}

int DeepSeekV41Runtime::sample_logits_host(
    const float* logits, float temperature, float top_p, int top_k, std::uint64_t seed) const {
  const int V = manifest_.config.vocab_size;
  if (temperature <= 1e-5f) {
    return static_cast<int>(std::distance(logits, std::max_element(logits, logits + V)));
  }
  std::vector<int> ids;
  std::vector<double> probs;
  compute_filtered_probs(logits, V, temperature, top_p, top_k, ids, probs);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const double r = u(rng);
  double acc = 0.0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    acc += probs[i];
    if (acc >= r) return ids[i];
  }
  return ids.back();
}

int DeepSeekV41Runtime::forward_and_sample(
    int token_id,
    int pos,
    bool compute_logits,
    float temperature,
    float top_p,
    int top_k,
    std::uint64_t rng_seed) {
  const auto t_all = Clock::now();
  last_timings_ = {};

  forward_batch_layers(
      &token_id, pos, 1,
      compute_logits ? LogitsMode::All : LogitsMode::None,
      compute_logits ? L3BudgetMode::Decode : L3BudgetMode::Prefill);

  // Keep DSpark's sliding-window KV synced during prefill & standard decode!
  if (dspark_.loaded()) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_last_main_hidden_, d_main_hiddens_, 3ULL * manifest_.config.dim * sizeof(float),
        cudaMemcpyDeviceToDevice, compute_stream_));
    if (!compute_logits) {
      // Prefill token: seed DSpark KV cache immediately!
      dspark_.seed_main_kv(d_last_main_hidden_, d_inv_freq_window_, pos, opts_.device_id, compute_stream_);
    }
    have_dspark_hidden_ = true;
  }

  int next_token = 0;
  if (compute_logits) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_logits_pinned_, d_logits_,
        static_cast<std::size_t>(manifest_.config.vocab_size) * sizeof(float),
        cudaMemcpyDeviceToHost, compute_stream_));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    next_token = sample_logits_host(
        h_logits_pinned_, temperature, top_p, top_k,
        rng_seed + static_cast<std::uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
  } else {
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  }

  // Collect exact zero-stall GPU stage timings from CUDA events only when profiling is enabled.
  if (profile_stages_) {
    const int n_layers = manifest_.config.n_layers;
    for (int lid = 0; lid < n_layers; ++lid) {
      float ms_attn = 0.0f, ms_moe = 0.0f;
      const std::size_t b = static_cast<std::size_t>(lid) * 5ULL;
      cudaEventElapsedTime(&ms_attn, stage_events_[b + 0], stage_events_[b + 1]);
      cudaEventElapsedTime(&ms_moe, stage_events_[b + 2], stage_events_[b + 3]);
      last_timings_.attn_ms += ms_attn;
      last_timings_.expert_compute_ms += ms_moe;
    }
    float ms_head = 0.0f;
    const std::size_t eh = static_cast<std::size_t>(n_layers) * 5ULL;
    cudaEventElapsedTime(&ms_head, stage_events_[eh + 0], stage_events_[eh + 1]);
    last_timings_.head_ms = ms_head;
  }
  last_timings_.total_ms = elapsed_ms(t_all);
  return next_token;
}

std::vector<int> DeepSeekV41Runtime::speculative_decode_step(
    int cur_token,
    int start_pos,
    float temperature,
    float top_p,
    int top_k,
    std::uint64_t rng_seed) {
  if (!dspark_.loaded() || !have_dspark_hidden_ || start_pos < 1) {
    return {forward_and_sample(cur_token, start_pos, true, temperature, top_p, top_k, rng_seed)};
  }

  const auto t_all = Clock::now();
  last_timings_ = {};
  const auto& cfg = manifest_.config;
  const int B_max = std::clamp(opts_.dspark_max_draft, 1, cfg.dspark_block_size);

  // 1. Draft 5 tokens + per-token confidence scores with DSpark!
  const auto td0 = Clock::now();
  const auto draft_res = dspark_.draft_block(
      cur_token, d_last_main_hidden_, d_inv_freq_window_, spine_, start_pos - 1, opts_.device_id, compute_stream_);
  last_timings_.dspark_ms = elapsed_ms(td0);

  // Confidence-gated dynamic draft pruning: stop verifying tail drafts below `dspark_min_conf`
  // so we never waste streaming MoE bandwidth on doomed tail positions!
  int B = B_max;
  if (opts_.dspark_min_conf > 0.0f) {
    B = 1;  // always verify at least 1 draft when DSpark is active
    for (int i = 1; i < B_max; ++i) {
      if (draft_res.confidence[i] >= opts_.dspark_min_conf) {
        B = i + 1;
      } else {
        break;
      }
    }
  }
  const int K = 1 + B;
  const auto& drafts = draft_res.tokens;

  // 2. Snapshot the K sliding-window slots that verification will overwrite (exact rollback!).
  for (int lid = 0; lid < cfg.n_layers; ++lid) {
    const float* win_cache = d_window_kv_ + static_cast<std::size_t>(lid) * cfg.window_size * cfg.head_dim;
    float* snap = d_window_kv_snap_ + static_cast<std::size_t>(lid) * kMaxSpecBatch * cfg.head_dim;
    for (int t = 0; t < K; ++t) {
      const int slot = (start_pos + t) % cfg.window_size;
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          snap + static_cast<std::size_t>(t) * cfg.head_dim,
          win_cache + static_cast<std::size_t>(slot) * cfg.head_dim,
          static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
    }
  }

  // 3. Run deduplicated K-token verify batch through all 40 layers!
  int batch_tokens[kMaxSpecBatch];
  batch_tokens[0] = cur_token;
  for (int i = 0; i < B; ++i) batch_tokens[1 + i] = drafts[i];
  forward_batch_layers(batch_tokens, start_pos, K, LogitsMode::All, L3BudgetMode::Decode);

  // 4. Download K * vocab_size logits via pinned host DMA (0 page-faults!) and run exact verification!
  const int V = cfg.vocab_size;
  float* h_logits_ptr = h_logits_pinned_;
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_logits_ptr, d_logits_, static_cast<std::size_t>(K) * V * sizeof(float),
      cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  if (!lexotomy_rules_.empty()) {
    for (int i = 0; i < K; ++i) apply_lexotomy_host(h_logits_ptr + static_cast<std::size_t>(i) * V);
  }

  std::vector<int> accepted;
  accepted.reserve(static_cast<std::size_t>(K));
  int accepted_drafts = 0;

  for (int i = 0; i < B; ++i) {
    const float* li = h_logits_ptr + static_cast<std::size_t>(i) * V;
    const int d_tok = drafts[i];
    const std::uint64_t seed = rng_seed + static_cast<std::uint64_t>(start_pos + i) * 0x9E3779B97F4A7C15ULL;
    if (temperature <= 1e-5f) {
      const int target_tok = static_cast<int>(std::distance(li, std::max_element(li, li + V)));
      accepted.push_back(target_tok);
      if (target_tok == d_tok) {
        ++accepted_drafts;
      } else {
        break;
      }
    } else {
      // 100% lossless point-mass rejection sampling (exact target distribution p_i)!
      std::vector<int> ids;
      std::vector<double> probs;
      compute_filtered_probs(li, V, temperature, top_p, top_k, ids, probs);
      double p_draft = 0.0;
      std::size_t draft_pos = ids.size();
      for (std::size_t j = 0; j < ids.size(); ++j) {
        if (ids[j] == d_tok) {
          p_draft = probs[j];
          draft_pos = j;
          break;
        }
      }
      std::mt19937_64 rng(seed);
      std::uniform_real_distribution<double> u(0.0, 1.0);
      if (u(rng) < p_draft) {
        accepted.push_back(d_tok);
        ++accepted_drafts;
      } else {
        // Sample from residual p(x != d_tok) / (1 - p(d_tok))
        const double rem = std::max(1.0 - p_draft, 1e-30);
        const double r = u(rng) * rem;
        double acc = 0.0;
        int picked = ids[0];
        for (std::size_t j = 0; j < ids.size(); ++j) {
          if (j == draft_pos) continue;
          acc += probs[j];
          if (acc >= r) {
            picked = ids[j];
            break;
          }
        }
        accepted.push_back(picked);
        break;
      }
    }
  }

  // If ALL 5 drafts were accepted, emit the 6th bonus token from logits[5]!
  if (accepted_drafts == B) {
    const float* l5 = h_logits_ptr + static_cast<std::size_t>(B) * V;
    accepted.push_back(sample_logits_host(
        l5, temperature, top_p, top_k,
        rng_seed + static_cast<std::uint64_t>(start_pos + B) * 0x9E3779B97F4A7C15ULL));
  }

  const int num_valid_inputs = 1 + accepted_drafts;  // batch indices 0 .. accepted_drafts were valid!

  // 5. Exact rollback of rejected KV ring slots + compressor partial states + Engram history!
  if (num_valid_inputs < K) {
    for (int lid = 0; lid < cfg.n_layers; ++lid) {
      float* win_cache = d_window_kv_ + static_cast<std::size_t>(lid) * cfg.window_size * cfg.head_dim;
      const float* snap = d_window_kv_snap_ + static_cast<std::size_t>(lid) * kMaxSpecBatch * cfg.head_dim;
      for (int t = num_valid_inputs; t < K; ++t) {
        const int slot = (start_pos + t) % cfg.window_size;
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            win_cache + static_cast<std::size_t>(slot) * cfg.head_dim,
            snap + static_cast<std::size_t>(t) * cfg.head_dim,
            static_cast<std::size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
      }
    }
    const int last_valid = num_valid_inputs - 1;
    for (int s = 0; s < 4; ++s) {
      if (!d_comp_state_kv_[s]) continue;
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_kv_[s],
          d_comp_snap_kv_ + (static_cast<std::size_t>(last_valid) * 4 + s) * 2ULL * cfg.head_dim,
          2ULL * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_sc_[s],
          d_comp_snap_sc_ + (static_cast<std::size_t>(last_valid) * 4 + s) * 2ULL * cfg.head_dim,
          2ULL * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
    }
  }
  engram_history_.resize(static_cast<std::size_t>(start_pos + num_valid_inputs));

  // 6. Seed DSpark main KV for intermediate accepted positions 0 .. num_valid_inputs - 2,
  //    and save main_hidden[num_valid_inputs - 1] for the NEXT draft_block!
  for (int t = 0; t + 1 < num_valid_inputs; ++t) {
    dspark_.seed_main_kv(
        d_main_hiddens_ + static_cast<std::size_t>(t) * 3ULL * cfg.dim,
        d_inv_freq_window_, start_pos + t, opts_.device_id, compute_stream_);
  }
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_last_main_hidden_,
      d_main_hiddens_ + static_cast<std::size_t>(num_valid_inputs - 1) * 3ULL * cfg.dim,
      3ULL * cfg.dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  // Collect exact zero-stall GPU stage timings from CUDA events only when profiling is enabled.
  if (profile_stages_) {
    for (int lid = 0; lid < cfg.n_layers; ++lid) {
      float ms_attn = 0.0f, ms_moe = 0.0f;
      const std::size_t b = static_cast<std::size_t>(lid) * 5ULL;
      cudaEventElapsedTime(&ms_attn, stage_events_[b + 0], stage_events_[b + 1]);
      cudaEventElapsedTime(&ms_moe, stage_events_[b + 2], stage_events_[b + 3]);
      last_timings_.attn_ms += ms_attn;
      last_timings_.expert_compute_ms += ms_moe;
    }
    float ms_head = 0.0f;
    const std::size_t eh = static_cast<std::size_t>(cfg.n_layers) * 5ULL;
    cudaEventElapsedTime(&ms_head, stage_events_[eh + 0], stage_events_[eh + 1]);
    last_timings_.head_ms = ms_head;
  }

  ++spec_stats_.verify_steps;
  spec_stats_.drafted_tokens += static_cast<std::uint64_t>(B);
  spec_stats_.accepted_drafts += static_cast<std::uint64_t>(accepted_drafts);
  spec_stats_.emitted_tokens += accepted.size();
  last_timings_.total_ms = elapsed_ms(t_all);

  if (any_tap_enabled() && !suppress_taps_ && !accepted.empty()) {
    const int end_pos = start_pos + static_cast<int>(accepted.size());
    emit_tap_device_internal(
        TapPhase::Decode, accepted.back(), end_pos,
        static_cast<std::uint16_t>(accepted_drafts), static_cast<std::uint16_t>(B), 0);
    std::vector<std::int32_t> tids(accepted.begin(), accepted.end());
    emit_tap_tokens_internal(TapPhase::Decode, end_pos, tids);
  }
  return accepted;
}

// ── Live Interpretability, Steering, Lexotomy, R/S-Lens & Dynamic Temperature ────────────────────

void DeepSeekV41Runtime::apply_lexotomy_host(float* logits) const {
  if (lexotomy_rules_.empty()) return;
  const int V = manifest_.config.vocab_size;
  for (const auto& r : lexotomy_rules_) {
    if (r.token_id >= 0 && r.token_id < V) {
      logits[r.token_id] += r.bias;
    }
  }
}

void DeepSeekV41Runtime::set_lexotomy(const std::vector<LexotomyRule>& rules) {
  lexotomy_rules_ = rules;
}

void DeepSeekV41Runtime::set_steering(const std::vector<SteeringSpec>& specs) {
  clear_kv_checkpoint();
  const auto& cfg = manifest_.config;
  const int L = cfg.n_layers;
  const int S = cfg.hc_mult;  // 4
  const int D = cfg.dim;      // 5120

  std::vector<float> h_delta(static_cast<std::size_t>(L) * S * D, 0.0f);
  std::vector<float> h_rms_delta(static_cast<std::size_t>(L) * S * D, 0.0f);
  steer_layer_active_.assign(static_cast<std::size_t>(L), 0);
  steer_any_active_ = false;
  steer_rms_layer_active_.assign(static_cast<std::size_t>(L), 0);
  steer_rms_any_active_ = false;
  clear_ablation_ops();
  if (static_cast<int>(ablate_layer_ops_.size()) != L) {
    ablate_layer_ops_.assign(static_cast<std::size_t>(L), {});
  }

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  for (const auto& sp : specs) {
    const bool has_ablate_beta = sp.directional_ablate && (sp.ablate_beta > 1e-5f || sp.strength < -1e-5f);
    if ((std::abs(sp.strength) < 1e-6f && !has_ablate_beta) || sp.vector.empty()) continue;
    const int l0 = std::clamp(sp.layer_start, 0, L - 1);
    const int l1 = std::clamp((sp.layer_end < 0) ? (L - 1) : sp.layer_end, l0, L - 1);
    const std::size_t n = sp.vector.size();
    const std::uint32_t smask = (sp.stream_mask == 0u) ? 0xFu : sp.stream_mask;

    auto resolve_src = [&](int ly, int s) -> const float* {
      if (n == static_cast<std::size_t>(D)) {
        return sp.vector.data();
      } else if (n == static_cast<std::size_t>(S * D)) {
        return sp.vector.data() + static_cast<std::size_t>(s) * D;
      } else if (n == static_cast<std::size_t>(L * D)) {
        return sp.vector.data() + static_cast<std::size_t>(ly) * D;
      } else if (n == static_cast<std::size_t>(L * S * D)) {
        return sp.vector.data() + (static_cast<std::size_t>(ly) * S + static_cast<std::size_t>(s)) * D;
      }
      return nullptr;
    };

    auto register_ablation = [&](float alpha_val, bool positive_only) {
      std::vector<float> h_u(static_cast<std::size_t>(S) * D, 0.0f);
      for (int ly = l0; ly <= l1; ++ly) {
        std::fill(h_u.begin(), h_u.end(), 0.0f);
        AblateOp op{};
        op.positive_only = positive_only;
        bool any_stream = false;
        for (int s = 0; s < S && s < 4; ++s) {
          if (((smask >> s) & 1u) == 0u) continue;
          const float* src = resolve_src(ly, s);
          if (!src) continue;
          double ss = 0.0;
          for (int i = 0; i < D; ++i) ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
          const double l2 = std::sqrt(ss);
          if (l2 < 1e-12) continue;
          const float inv = static_cast<float>(1.0 / l2);
          float* dst = h_u.data() + static_cast<std::size_t>(s) * D;
          for (int i = 0; i < D; ++i) dst[i] = src[i] * inv;
          op.alphas[s] = alpha_val;
          any_stream = true;
        }
        if (any_stream) {
          WHALORD_CUDA_CHECK(cudaMalloc(&op.d_u_hat, static_cast<std::size_t>(S) * D * sizeof(float)));
          WHALORD_CUDA_CHECK(cudaMemcpy(
              op.d_u_hat, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice));
          ablate_layer_ops_[static_cast<std::size_t>(ly)].push_back(op);
          ablate_any_active_ = true;
        }
      }
    };

    if (sp.ablate) {
      // Legacy Affect Lab two-sided orthogonalization: h_s <- h_s - alpha * (u_hat^T h_s) * u_hat
      register_ablation(sp.strength, /*positive_only=*/false);
      continue;
    }

    if (has_ablate_beta) {
      // Xenobrane one-sided directional ablation: if (<h_s, u> > 0) h_s -= beta * <h_s, u> * u
      const float beta = (sp.ablate_beta > 0.0f) ? sp.ablate_beta : (-sp.strength);
      register_ablation(std::clamp(beta, 0.05f, 1.85f), /*positive_only=*/true);
      // If ablate_beta was NOT explicitly paired with additive repulsion, skip additive delta
      if (sp.ablate_beta <= 0.0f || std::abs(sp.strength) < 1e-6f) continue;
    }

    const int n_layers_span = std::max(1, l1 - l0 + 1);
    const float alpha = sp.rms_distributed
                            ? (sp.strength / std::sqrt(static_cast<float>(n_layers_span)))
                            : sp.strength;
    auto& target_buf = sp.rms_matched ? h_rms_delta : h_delta;
    auto& target_flags = sp.rms_matched ? steer_rms_layer_active_ : steer_layer_active_;
    bool& target_any = sp.rms_matched ? steer_rms_any_active_ : steer_any_active_;

    for (int ly = l0; ly <= l1; ++ly) {
      bool touched = false;
      for (int s = 0; s < S; ++s) {
        if (((smask >> s) & 1u) == 0u) continue;
        const float* src = resolve_src(ly, s);
        if (!src) continue;
        float* dst = target_buf.data() + (static_cast<std::size_t>(ly) * S + static_cast<std::size_t>(s)) * D;
        for (int i = 0; i < D; ++i) dst[i] += alpha * src[i];
        touched = true;
      }
      if (touched) {
        target_flags[static_cast<std::size_t>(ly)] = 1;
        target_any = true;
      }
    }
  }

  if (!steer_any_active_ && !steer_rms_any_active_ && !ablate_any_active_) {
    steer_hash_ = 0;
  } else {
    std::uint64_t sh = kFnvOffset;
    for (const auto& sp : specs) {
      const bool has_ablate_beta = sp.directional_ablate && (sp.ablate_beta > 1e-5f || sp.strength < -1e-5f);
      if ((std::abs(sp.strength) < 1e-6f && !has_ablate_beta) || sp.vector.empty()) continue;
      sh = fnv1a64_val(sh, sp.layer_start);
      sh = fnv1a64_val(sh, sp.layer_end);
      sh = fnv1a64_val(sh, sp.stream_mask);
      sh = fnv1a64_val(sh, sp.strength);
      sh = fnv1a64_val(sh, sp.ablate_beta);
      const std::uint8_t flags = (sp.ablate ? 1u : 0u) |
                                 (sp.rms_distributed ? 2u : 0u) |
                                 (sp.directional_ablate ? 4u : 0u) |
                                 (sp.rms_matched ? 8u : 0u);
      sh = fnv1a64_val(sh, flags);
      sh = fnv1a64_update(sh, sp.vector.data(), sp.vector.size() * sizeof(float));
    }
    steer_hash_ = (sh == 0) ? 1ULL : sh;
  }

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_steer_delta_, h_delta.data(), h_delta.size() * sizeof(float),
      cudaMemcpyHostToDevice, compute_stream_));
  if (steer_rms_any_active_) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_steer_rms_delta_, h_rms_delta.data(), h_rms_delta.size() * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
  }
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

NeuronLensStatus DeepSeekV41Runtime::load_rs_lens(const std::string& path) {
  if (path.empty()) {
    rs_lens_.unload();
    return rs_lens_.status(neuron_lens_enabled_);
  }
  rs_lens_.load(path, manifest_.config.n_layers, manifest_.config.dim);
  neuron_lens_enabled_ = true;
  return rs_lens_.status(neuron_lens_enabled_);
}

void DeepSeekV41Runtime::unload_rs_lens() {
  rs_lens_.unload();
}

void DeepSeekV41Runtime::set_external_tap_sink(const ExternalTapSink* sink) {
  if (sink) {
    ext_tap_sink_ = *sink;
    has_ext_tap_sink_ = true;
  } else {
    ext_tap_sink_ = {};
    has_ext_tap_sink_ = false;
  }
}

void DeepSeekV41Runtime::emit_tap_device_internal(
    TapPhase phase, int token_id, int pos, std::uint16_t spec_accepted,
    std::uint16_t spec_width, std::uint32_t meta_packed) noexcept {
  if (suppress_taps_) return;
  if (tap_streamer_ && tap_streamer_->enabled()) {
    tap_streamer_->emit_device(
        d_tap_buf_, compute_stream_, phase, token_id, pos, spec_accepted, spec_width, meta_packed);
  }
  if (has_ext_tap_sink_ && ext_tap_sink_.emit_device_bf16) {
    ext_tap_sink_.emit_device_bf16(
        d_tap_buf_, static_cast<void*>(static_cast<cudaStream_t>(compute_stream_)),
        static_cast<std::uint16_t>(phase), token_id, pos, spec_accepted, spec_width, meta_packed);
  }
}

void DeepSeekV41Runtime::emit_tap_logits_from_host(
    TapPhase phase, int token_id, int pos, const std::vector<float>& logits,
    float eff_temp, bool in_thinking) noexcept {
  if (suppress_taps_ || !has_ext_tap_sink_ || !ext_tap_sink_.emit_logits || logits.empty()) return;
  const int V = static_cast<int>(logits.size());
  double m1 = -std::numeric_limits<double>::infinity();
  double m2 = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < V; ++i) {
    const double v = static_cast<double>(logits[static_cast<std::size_t>(i)]);
    if (!std::isfinite(v)) continue;
    if (v > m1) {
      m2 = m1;
      m1 = v;
    } else if (v > m2) {
      m2 = v;
    }
  }
  if (!std::isfinite(m1)) return;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int i = 0; i < V; ++i) {
    const double v = static_cast<double>(logits[static_cast<std::size_t>(i)]);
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
  if (token_id >= 0 && token_id < V) {
    const double vs = static_cast<double>(logits[static_cast<std::size_t>(token_id)]);
    if (std::isfinite(vs)) {
      const double ds = vs - m1;
      sel_p = static_cast<float>((ds < -60.0) ? 0.0 : std::clamp(std::exp(ds) * inv_s0, 0.0, 1.0));
      flags |= (1u << 4);
    }
  }
  ext_tap_sink_.emit_logits(static_cast<std::uint16_t>(phase), token_id, pos, H, p1, margin, Vent,
                            eff_temp, sel_p, flags);
}

void DeepSeekV41Runtime::emit_tap_tokens_internal(
    TapPhase phase, int pos, std::span<const std::int32_t> tokens) noexcept {
  if (suppress_taps_) return;
  if (tap_streamer_ && tap_streamer_->enabled()) {
    tap_streamer_->emit_tokens(phase, pos, tokens);
  }
  if (has_ext_tap_sink_ && ext_tap_sink_.emit_tokens) {
    ext_tap_sink_.emit_tokens(static_cast<std::uint16_t>(phase), pos, tokens);
  }
}

void DeepSeekV41Runtime::emit_tap_idle_internal(int pos) noexcept {
  if (suppress_taps_) return;
  if (tap_streamer_ && tap_streamer_->enabled()) {
    tap_streamer_->emit_idle(pos);
  }
  if (has_ext_tap_sink_ && ext_tap_sink_.emit_idle) {
    ext_tap_sink_.emit_idle(pos);
  }
}

void DeepSeekV41Runtime::emit_tap_tokens(TapPhase phase, int pos, const std::vector<int>& tokens) {
  if (any_tap_enabled() && !suppress_taps_) {
    std::vector<std::int32_t> t32(tokens.begin(), tokens.end());
    emit_tap_tokens_internal(phase, pos, t32);
  }
}

void DeepSeekV41Runtime::emit_tap_idle(int pos) {
  if (any_tap_enabled() && !suppress_taps_) {
    emit_tap_idle_internal(pos);
  }
}

int DeepSeekV41Runtime::sample_logits_advanced(
    std::vector<float>& logits,
    const SamplingParams& sp,
    const std::vector<int>& recent_tokens,
    bool in_thinking,
    int think_tokens,
    std::uint64_t seed,
    float* out_eff_temp,
    float* out_rep_boost) const {
  const int V = manifest_.config.vocab_size;
  apply_lexotomy_host(logits.data());

  // Repetition / frequency / presence penalties over recent window.
  float rep_boost = 0.0f;
  if (!recent_tokens.empty() &&
      (sp.repetition_penalty > 1.0001f || sp.frequency_penalty != 0.0f ||
       sp.presence_penalty != 0.0f || sp.thermal_kick)) {
    const int win = std::max(1, sp.penalty_window);
    const std::size_t start = (recent_tokens.size() > static_cast<std::size_t>(win))
                                  ? (recent_tokens.size() - static_cast<std::size_t>(win))
                                  : 0;
    std::unordered_map<int, int> counts;
    counts.reserve(recent_tokens.size() - start);
    for (std::size_t i = start; i < recent_tokens.size(); ++i) {
      counts[recent_tokens[i]]++;
    }
    if (sp.thermal_kick && in_thinking && recent_tokens.size() >= 16) {
      // Detect short-window repetition pressure (unique fraction over last 32 tokens)
      const std::size_t w32 = std::min<std::size_t>(recent_tokens.size(), 32);
      std::unordered_map<int, int> c32;
      for (std::size_t i = recent_tokens.size() - w32; i < recent_tokens.size(); ++i) {
        c32[recent_tokens[i]]++;
      }
      const float uniq_frac = static_cast<float>(c32.size()) / static_cast<float>(w32);
      if (uniq_frac < 0.55f) {
        rep_boost = std::clamp((0.55f - uniq_frac) * 1.4f, 0.0f, 0.55f);
      }
    }
    for (const auto& [tid, cnt] : counts) {
      if (tid < 0 || tid >= V) continue;
      if (sp.repetition_penalty > 1.0001f) {
        logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / sp.repetition_penalty)
                                           : (logits[tid] * sp.repetition_penalty);
      }
      if (sp.frequency_penalty != 0.0f) logits[tid] -= sp.frequency_penalty * static_cast<float>(cnt);
      if (sp.presence_penalty != 0.0f) logits[tid] -= sp.presence_penalty;
    }
  }

  float base_t = sp.temperature;
  if (sp.thinking_temperature >= 0.0f && in_thinking) {
    base_t = sp.thinking_temperature;
    if (sp.think_anneal > 0.001f && think_tokens > 0) {
      const float frac = std::clamp(static_cast<float>(think_tokens) / 512.0f, 0.0f, 1.0f);
      base_t = base_t * (1.0f - sp.think_anneal * 0.35f * frac);
    }
  }
  float eff_t = base_t;

  // Entropy-Varentropy Dynamic Temperature (1-pass cutoff scan over 129,280 logits: < 0.2 ms!)
  if (sp.dyn_temp && base_t > 1e-4f && (!sp.dyn_temp_answer_only || !in_thinking)) {
    float mx = -1e38f;
    for (int i = 0; i < V; ++i) {
      if (logits[i] > mx) mx = logits[i];
    }
    const float cutoff = mx - 16.0f;
    std::vector<int> idx;
    idx.reserve(512);
    for (int i = 0; i < V; ++i) {
      if (logits[i] >= cutoff) idx.push_back(i);
    }
    const int k_ent = std::min<int>(static_cast<int>(idx.size()), 256);
    if (static_cast<int>(idx.size()) > k_ent) {
      std::partial_sort(idx.begin(), idx.begin() + k_ent, idx.end(),
                        [&](int a, int b) { return logits[a] > logits[b]; });
    }
    double sum_e = 0.0;
    std::vector<double> probs(static_cast<std::size_t>(k_ent));
    for (int i = 0; i < k_ent; ++i) {
      probs[i] = std::exp(static_cast<double>(logits[idx[i]] - mx));
      sum_e += probs[i];
    }
    const double inv_s = 1.0 / std::max(sum_e, 1e-30);
    double H = 0.0;
    for (int i = 0; i < k_ent; ++i) {
      probs[i] *= inv_s;
      if (probs[i] > 1e-12) H -= probs[i] * std::log(probs[i]);
    }
    double V_ent = 0.0;
    for (int i = 0; i < k_ent; ++i) {
      if (probs[i] > 1e-12) {
        const double d = -std::log(probs[i]) - H;
        V_ent += probs[i] * d * d;
      }
    }
    const float span = std::max(1e-4f, sp.dyn_temp_h_hi - sp.dyn_temp_h_lo);
    const float se = std::clamp((static_cast<float>(H) - sp.dyn_temp_h_lo) / span, 0.0f, 1.0f);
    const float t_lo = std::min(std::max(0.05f, sp.dyn_temp_min), base_t);
    eff_t = t_lo + (base_t - t_lo) * se;
    if (sp.dyn_temp_v_damp > 0.0f && V_ent > 1.0) {
      eff_t *= 1.0f / (1.0f + sp.dyn_temp_v_damp * std::min(2.0f, static_cast<float>(std::sqrt(V_ent) - 1.0)));
    }
  }
  eff_t = std::max(0.0f, eff_t + rep_boost);
  if (out_eff_temp) *out_eff_temp = eff_t;
  if (out_rep_boost) *out_rep_boost = rep_boost;

  return sample_logits_host(logits.data(), eff_t, sp.top_p, sp.top_k, seed);
}

int DeepSeekV41Runtime::prefill_prompt_ex(
    const std::vector<int>& token_ids,
    const SamplingParams& sp,
    bool in_thinking,
    int chunk_size,
    float* out_eff_temp,
    float* out_rep_boost) {
  if (token_ids.empty()) return 0;
  const int N = static_cast<int>(token_ids.size());
  const int C = std::clamp(chunk_size, 1, kMaxBatch);
  const auto& cfg = manifest_.config;

  int pos = 0;
  while (pos < N) {
    const int K = std::min(C, N - pos);
    const bool is_last_chunk = (pos + K == N);
    forward_batch_layers(
        token_ids.data() + pos, pos, K,
        is_last_chunk ? LogitsMode::LastOnly : LogitsMode::None,
        L3BudgetMode::Prefill);
    if (dspark_.loaded()) {
      const int seed_start = std::max(0, (N - 1) - cfg.window_size);
      const int seed_cnt = is_last_chunk ? (K - 1) : K;
      for (int t = 0; t < seed_cnt; ++t) {
        if (pos + t < seed_start) continue;
        dspark_.seed_main_kv(
            d_main_hiddens_ + static_cast<std::size_t>(t) * 3ULL * cfg.dim,
            d_inv_freq_window_, pos + t, opts_.device_id, compute_stream_);
      }
      if (is_last_chunk) {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_last_main_hidden_,
            d_main_hiddens_ + static_cast<std::size_t>(K - 1) * 3ULL * cfg.dim,
            3ULL * cfg.dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        have_dspark_hidden_ = true;
      }
    }
    if (any_tap_enabled() && !suppress_taps_) {
      emit_tap_device_internal(
          TapPhase::Prefill, token_ids[pos + K - 1], pos + K - 1, 0,
          static_cast<std::uint16_t>(K), static_cast<std::uint32_t>(N));
    }
    pos += K;
  }

  std::vector<float> h_logits(static_cast<std::size_t>(cfg.vocab_size));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_logits.data(), d_logits_, h_logits.size() * sizeof(float),
      cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  float eff_t = sp.temperature;
  float rep_b = 0.0f;
  const int next_tok = sample_logits_advanced(
      h_logits, sp, token_ids, in_thinking, 0,
      sp.seed + static_cast<std::uint64_t>(N - 1) * 0x9E3779B97F4A7C15ULL,
      &eff_t, &rep_b);
  if (out_eff_temp) *out_eff_temp = eff_t;
  if (out_rep_boost) *out_rep_boost = rep_b;
  if (any_tap_enabled() && !suppress_taps_) {
    const std::uint32_t therm = pack_tap_thermal(eff_t, in_thinking, rep_b);
    emit_tap_device_internal(TapPhase::Decode, next_tok, N, 0, 0, therm);
    emit_tap_logits_from_host(TapPhase::Decode, next_tok, N, h_logits, eff_t, in_thinking);
    const std::int32_t tid32 = next_tok;
    emit_tap_tokens_internal(TapPhase::Decode, N, std::span<const std::int32_t>(&tid32, 1));
  }
  return next_tok;
}

int DeepSeekV41Runtime::prefill_prompt_branch_ex(
    const std::vector<int>& token_ids,
    const SamplingParams& sp,
    bool in_thinking,
    const BranchSteerOptions& bopts,
    int chunk_size,
    float* out_eff_temp,
    float* out_rep_boost) {
  if (token_ids.empty()) return 0;
  const int N = static_cast<int>(token_ids.size());
  const int C = std::clamp(chunk_size, 1, kMaxBatch);
  const auto& cfg = manifest_.config;

  reset_sequence();
  ensure_kv_capacity(static_cast<std::size_t>(N + 64));

  // 1. Prefill tokens [0..N-2] cleanly under original `base_specs` (suppressing prefill ITAP taps
  //    so the desktop viewer keeps the original prefix intact for its Ghost Fork Ribbon!).
  set_steering(bopts.base_specs);
  suppress_taps_ = bopts.suppress_prefill_taps;
  int pos = 0;
  const int pre_end = std::max(0, N - 1);
  while (pos < pre_end) {
    const int K = std::min(C, pre_end - pos);
    forward_batch_layers(
        token_ids.data() + pos, pos, K, LogitsMode::None, L3BudgetMode::Prefill);
    if (dspark_.loaded()) {
      for (int t = 0; t < K; ++t) {
        dspark_.seed_main_kv(
            d_main_hiddens_ + static_cast<std::size_t>(t) * 3ULL * cfg.dim,
            d_inv_freq_window_, pos + t, opts_.device_id, compute_stream_);
      }
    }
    pos += K;
  }

  // 2. Apply sculpted `branch_specs` at the exact paused branch token `N - 1` (live GPU KV cache stays intact!)
  suppress_taps_ = false;
  set_steering(bopts.branch_specs);
  forward_batch_layers(
      token_ids.data() + (N - 1), N - 1, 1, LogitsMode::LastOnly, L3BudgetMode::Decode);
  if (dspark_.loaded()) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_last_main_hidden_, d_main_hiddens_, 3ULL * cfg.dim * sizeof(float),
        cudaMemcpyDeviceToDevice, compute_stream_));
    have_dspark_hidden_ = true;
  }

  std::vector<float> h_logits(static_cast<std::size_t>(cfg.vocab_size));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_logits.data(), d_logits_, h_logits.size() * sizeof(float),
      cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  float eff_t = sp.temperature;
  float rep_b = 0.0f;
  const int next_tok = sample_logits_advanced(
      h_logits, sp, token_ids, in_thinking, 0,
      sp.seed + static_cast<std::uint64_t>(N - 1) * 0x9E3779B97F4A7C15ULL,
      &eff_t, &rep_b);
  if (out_eff_temp) *out_eff_temp = eff_t;
  if (out_rep_boost) *out_rep_boost = rep_b;

  // Emit first forked token at sequence index `N` (= branch_pos + 1 > m_lastIngestedPos)
  if (any_tap_enabled() && !suppress_taps_) {
    const std::uint32_t therm = pack_tap_thermal(eff_t, in_thinking, rep_b);
    emit_tap_device_internal(TapPhase::Decode, next_tok, N, 0, 0, therm);
    emit_tap_logits_from_host(TapPhase::Decode, next_tok, N, h_logits, eff_t, in_thinking);
    const std::int32_t tid32 = next_tok;
    emit_tap_tokens_internal(TapPhase::Decode, N, std::span<const std::int32_t>(&tid32, 1));
  }

  // 3. In impulse-only mode, release sculpted pins immediately after the branch token!
  if (bopts.impulse_only) {
    set_steering(bopts.base_specs);
  }
  return next_tok;
}

void DeepSeekV41Runtime::flush_sidecar_kv_ring() {
  if (!kv_sidecar_active_) return;
  for (int r = 0; r < kKvWriteRing; ++r) {
    if (kv_ring_in_flight_[r]) {
      WHALORD_CUDA_CHECK(cudaEventSynchronize(kv_h2d_done_ev_[r]));
      kv_ring_in_flight_[r] = false;
    }
  }
}

void DeepSeekV41Runtime::save_kv_checkpoint_locked(const int* tokens, std::size_t len, bool pinned) {
  if (dspark_.loaded() || len == 0 || !tokens) return;
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  const auto& cfg = manifest_.config;
  const std::size_t win_elems =
      static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * cfg.head_dim;
  const std::size_t win_bytes = win_elems * sizeof(float);
  const std::size_t comp_slot_elems = 2ULL * cfg.head_dim;
  const std::size_t comp_slot_bytes = comp_slot_elems * sizeof(float);

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_kv_ckpt_window_, d_window_kv_, win_bytes, cudaMemcpyDeviceToHost, compute_stream_));
  for (std::size_t s = 0; s < cfg.kv_source_layer_ids.size() && s < 4; ++s) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_kv_ckpt_comp_kv_ + s * comp_slot_elems, d_comp_state_kv_[s],
        comp_slot_bytes, cudaMemcpyDeviceToHost, compute_stream_));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_kv_ckpt_comp_sc_ + s * comp_slot_elems, d_comp_state_sc_[s],
        comp_slot_bytes, cudaMemcpyDeviceToHost, compute_stream_));
  }
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  flush_sidecar_kv_ring();

  // Preserve pinned flag if replacing an existing checkpoint at the exact same length;
  // drop any stale checkpoints at >= len so kv_ckpts_ stays strictly ascending in length.
  bool eff_pinned = pinned;
  while (!kv_ckpts_.empty() && kv_ckpts_.back().tokens.size() >= len) {
    if (kv_ckpts_.back().tokens.size() == len) eff_pinned = eff_pinned || kv_ckpts_.back().pinned;
    kv_ckpts_.pop_back();
  }

  // Enforce checkpoint stack cap (~84 MiB max host RAM), preserving pinned prefix checkpoints!
  while (kv_ckpts_.size() >= kMaxKvCheckpoints) {
    std::size_t victim = kv_ckpts_.size();
    for (std::size_t i = 0; i < kv_ckpts_.size(); ++i) {
      if (!kv_ckpts_[i].pinned) {
        victim = i;
        break;
      }
    }
    if (victim == kv_ckpts_.size()) victim = 0;
    kv_ckpts_.erase(kv_ckpts_.begin() + static_cast<std::ptrdiff_t>(victim));
  }

  KvCheckpoint ckpt;
  ckpt.tokens.assign(tokens, tokens + len);
  ckpt.engram = engram_history_;
  ckpt.engram.resize(len, 0);
  ckpt.window_kv.assign(h_kv_ckpt_window_, h_kv_ckpt_window_ + win_elems);
  ckpt.comp_state_kv.assign(h_kv_ckpt_comp_kv_, h_kv_ckpt_comp_kv_ + 4ULL * comp_slot_elems);
  ckpt.comp_state_sc.assign(h_kv_ckpt_comp_sc_, h_kv_ckpt_comp_sc_ + 4ULL * comp_slot_elems);
  ckpt.pinned = eff_pinned;
  kv_ckpts_.push_back(std::move(ckpt));
}

std::size_t DeepSeekV41Runtime::find_best_kv_checkpoint(
    const std::vector<int>& token_ids, std::size_t max_len) const noexcept {
  if (dspark_.loaded() || kv_ckpts_.empty() || max_len == 0) return static_cast<std::size_t>(-1);
  const std::size_t cap = std::min(max_len, token_ids.size());
  std::size_t best_idx = static_cast<std::size_t>(-1);
  std::size_t best_len = 0;
  for (std::size_t i = 0; i < kv_ckpts_.size(); ++i) {
    const auto& c = kv_ckpts_[i];
    const std::size_t clen = c.tokens.size();
    if (clen == 0 || clen > cap || clen <= best_len) continue;
    if (std::equal(c.tokens.begin(), c.tokens.end(), token_ids.begin())) {
      best_len = clen;
      best_idx = i;
    }
  }
  return best_idx;
}

void DeepSeekV41Runtime::restore_kv_checkpoint_at(std::size_t idx) {
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  flush_sidecar_kv_ring();
  const auto& cfg = manifest_.config;
  const auto& ckpt = kv_ckpts_.at(idx);
  const std::size_t win_bytes = ckpt.window_kv.size() * sizeof(float);
  const std::size_t comp_slot_elems = 2ULL * cfg.head_dim;
  const std::size_t comp_slot_bytes = comp_slot_elems * sizeof(float);

  std::memcpy(h_kv_ckpt_window_, ckpt.window_kv.data(), win_bytes);
  std::memcpy(h_kv_ckpt_comp_kv_, ckpt.comp_state_kv.data(), ckpt.comp_state_kv.size() * sizeof(float));
  std::memcpy(h_kv_ckpt_comp_sc_, ckpt.comp_state_sc.data(), ckpt.comp_state_sc.size() * sizeof(float));

  engram_history_ = ckpt.engram;
  active_comp_kv_slot_ = -1;
  std::fill(std::begin(active_comp_topk_len_), std::end(active_comp_topk_len_), 0);
  have_dspark_hidden_ = false;

  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_window_kv_, h_kv_ckpt_window_, win_bytes, cudaMemcpyHostToDevice, compute_stream_));
  for (std::size_t s = 0; s < cfg.kv_source_layer_ids.size() && s < 4; ++s) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_comp_state_kv_[s], h_kv_ckpt_comp_kv_ + s * comp_slot_elems,
        comp_slot_bytes, cudaMemcpyHostToDevice, compute_stream_));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_comp_state_sc_[s], h_kv_ckpt_comp_sc_ + s * comp_slot_elems,
        comp_slot_bytes, cudaMemcpyHostToDevice, compute_stream_));
  }
  // Upcoming tokens at pos >= ckpt.tokens.size() will overwrite compressed KV rows >= pos/ratio,
  // so invalidate all deeper checkpoints while keeping idx (and earlier pinned prefixes) valid!
  kv_ckpts_.resize(idx + 1);
}

void DeepSeekV41Runtime::save_kv_checkpoint_after_decode(
    const std::vector<int>& full_tokens, std::size_t kv_len) {
  if (dspark_.loaded() || kv_len == 0 || kv_len > full_tokens.size()) return;
  if (!kv_ckpts_.empty() && kv_ckpts_.back().tokens.size() >= kv_len) return;
  save_kv_checkpoint_locked(full_tokens.data(), kv_len, /*pinned=*/false);
}

bool DeepSeekV41Runtime::export_deepest_kv_checkpoint_ram(
    KvRamStash& out, std::size_t max_bytes) {
  out.clear();
  if (dspark_.loaded() || kv_ckpts_.empty() || max_bytes == 0) return false;
  const auto t0 = Clock::now();
  const auto& cfg = manifest_.config;
  const std::size_t n_src = std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL);
  const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);
  const std::size_t IHD = static_cast<std::size_t>(cfg.index_head_dim);

  // Pick the deepest checkpoint in kv_ckpts_ whose full host snapshot fits within max_bytes.
  std::size_t chosen = kv_ckpts_.size();
  std::size_t chosen_len = 0;
  std::size_t chosen_bytes = 0;
  for (std::size_t i = 0; i < kv_ckpts_.size(); ++i) {
    const auto& c = kv_ckpts_[i];
    const std::size_t len = c.tokens.size();
    if (len == 0 || len <= chosen_len || len > kv_cap_tokens_) continue;
    std::size_t est = len * sizeof(int) + c.engram.size() * sizeof(std::int32_t) +
                      c.window_kv.size() * sizeof(float) +
                      c.comp_state_kv.size() * sizeof(float) +
                      c.comp_state_sc.size() * sizeof(float);
    for (std::size_t s = 0; s < n_src; ++s) {
      const int lid = cfg.kv_source_layer_ids[s];
      const std::size_t ratio = static_cast<std::size_t>(std::max(1, cfg.compress_ratios[lid]));
      const std::size_t nr = len / ratio;
      est += nr * (HD * sizeof(std::int8_t) + sizeof(float) + IHD * sizeof(std::int8_t) + sizeof(float));
    }
    if (est <= max_bytes) {
      chosen = i;
      chosen_len = len;
      chosen_bytes = est;
    }
  }
  if (chosen == kv_ckpts_.size()) return false;

  try {
    const auto& ckpt = kv_ckpts_[chosen];
    const std::size_t len = ckpt.tokens.size();
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    flush_sidecar_kv_ring();
    if (kv_sidecar_active_) {
      WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
      if (kv_stream_) WHALORD_CUDA_CHECK(cudaStreamSynchronize(kv_stream_));
    }

    out.model_hash = model_hash_;
    out.steer_hash = steer_hash_;
    out.tokens = ckpt.tokens;
    out.engram = ckpt.engram;
    out.window_kv = ckpt.window_kv;
    out.comp_state_kv = ckpt.comp_state_kv;
    out.comp_state_sc = ckpt.comp_state_sc;
    for (std::size_t s = 0; s < n_src; ++s) {
      const int lid = cfg.kv_source_layer_ids[s];
      const std::size_t ratio = static_cast<std::size_t>(std::max(1, cfg.compress_ratios[lid]));
      const std::size_t nr = len / ratio;
      out.n_rows[s] = nr;
      if (nr == 0) continue;
      out.comp_kv[s].resize(nr * HD);
      out.comp_kv_sc[s].resize(nr);
      out.index_k[s].resize(nr * IHD);
      out.index_k_sc[s].resize(nr);
      WHALORD_CUDA_CHECK(cudaMemcpy(
          out.comp_kv[s].data(), d_compress_kv_[s], nr * HD * sizeof(std::int8_t), cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaMemcpy(
          out.comp_kv_sc[s].data(), d_compress_kv_sc_[s], nr * sizeof(float), cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaMemcpy(
          out.index_k[s].data(), d_index_k_[s], nr * IHD * sizeof(std::int8_t), cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaMemcpy(
          out.index_k_sc[s].data(), d_index_k_sc_[s], nr * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (kv_sidecar_active_) WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));

    const double ms = elapsed_ms(t0);
    std::cerr << "[whalord-kv] Stashed RAM KV checkpoint: " << len << " tokens ("
              << std::fixed << std::setprecision(1) << (static_cast<double>(chosen_bytes) / (1024.0 * 1024.0))
              << " MiB, 0 NVMe writes) in " << ms << " ms\n";
    return true;
  } catch (const std::exception& e) {
    if (kv_sidecar_active_) cudaSetDevice(opts_.device_id);
    out.clear();
    std::cerr << "[whalord-kv] WARNING: RAM KV stash export failed: " << e.what() << "\n";
    return false;
  }
}

bool DeepSeekV41Runtime::import_kv_checkpoint_ram(
    const KvRamStash& in, std::size_t* out_loaded_tokens) {
  if (out_loaded_tokens) *out_loaded_tokens = 0;
  if (in.empty() || dspark_.loaded()) return false;
  const auto t0 = Clock::now();

  try {
    const auto& cfg = manifest_.config;
    const std::size_t n_src = std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL);
    const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t IHD = static_cast<std::size_t>(cfg.index_head_dim);
    const std::size_t win_elems = static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * HD;
    const std::size_t comp_slot_elems = 2ULL * HD;
    const std::size_t len = in.tokens.size();

    if (in.model_hash != model_hash_ || in.steer_hash != steer_hash_ ||
        len == 0 || len >= opts_.max_ctx ||
        in.engram.size() != len ||
        in.window_kv.size() != win_elems ||
        in.comp_state_kv.size() != 4ULL * comp_slot_elems ||
        in.comp_state_sc.size() != 4ULL * comp_slot_elems) {
      return false;
    }
    for (std::size_t s = 0; s < n_src; ++s) {
      const int lid = cfg.kv_source_layer_ids[s];
      const std::size_t ratio = static_cast<std::size_t>(std::max(1, cfg.compress_ratios[lid]));
      const std::size_t nr = len / ratio;
      if (in.n_rows[s] != nr ||
          in.comp_kv[s].size() != nr * HD ||
          in.comp_kv_sc[s].size() != nr ||
          in.index_k[s].size() != nr * IHD ||
          in.index_k_sc[s].size() != nr) {
        return false;
      }
    }

    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    flush_sidecar_kv_ring();
    ensure_kv_capacity(len + 1);
    kv_ckpts_.clear();
    engram_history_ = in.engram;
    active_comp_kv_slot_ = -1;
    std::fill(std::begin(active_comp_topk_len_), std::end(active_comp_topk_len_), 0);
    have_dspark_hidden_ = false;

    std::memcpy(h_kv_ckpt_window_, in.window_kv.data(), win_elems * sizeof(float));
    std::memcpy(h_kv_ckpt_comp_kv_, in.comp_state_kv.data(), 4ULL * comp_slot_elems * sizeof(float));
    std::memcpy(h_kv_ckpt_comp_sc_, in.comp_state_sc.data(), 4ULL * comp_slot_elems * sizeof(float));

    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_window_kv_, h_kv_ckpt_window_, win_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
    for (std::size_t s = 0; s < n_src; ++s) {
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_kv_[s], h_kv_ckpt_comp_kv_ + s * comp_slot_elems,
          comp_slot_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_sc_[s], h_kv_ckpt_comp_sc_ + s * comp_slot_elems,
          comp_slot_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
    }

    for (std::size_t s = 0; s < n_src; ++s) {
      const std::size_t nr = in.n_rows[s];
      if (nr == 0) continue;
      if (kv_sidecar_active_) {
        WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_compress_kv_[s], in.comp_kv[s].data(), nr * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_compress_kv_sc_[s], in.comp_kv_sc[s].data(), nr * sizeof(float), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_index_k_[s], in.index_k[s].data(), nr * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_index_k_sc_[s], in.index_k_sc[s].data(), nr * sizeof(float), cudaMemcpyHostToDevice));
        // Preserve main GPU's 32K hot KV+Indexer mirror invariant too!
        WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
        const std::size_t m_rows = std::min<std::size_t>(nr, main_kv_mirror_slots_[s]);
        if (m_rows > 0) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_comp_kv_main_[s], in.comp_kv[s].data(), m_rows * HD * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_comp_kv_sc_main_[s], in.comp_kv_sc[s].data(), m_rows * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_idx_k_main_[s], in.index_k[s].data(), m_rows * IHD * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_idx_k_sc_main_[s], in.index_k_sc[s].data(), m_rows * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
        }
      } else {
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_compress_kv_[s], in.comp_kv[s].data(), nr * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_compress_kv_sc_[s], in.comp_kv_sc[s].data(), nr * sizeof(float), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_index_k_[s], in.index_k[s].data(), nr * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_index_k_sc_[s], in.index_k_sc[s].data(), nr * sizeof(float), cudaMemcpyHostToDevice));
      }
    }
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

    KvCheckpoint ckpt;
    ckpt.tokens = in.tokens;
    ckpt.engram = in.engram;
    ckpt.window_kv = in.window_kv;
    ckpt.comp_state_kv = in.comp_state_kv;
    ckpt.comp_state_sc = in.comp_state_sc;
    ckpt.pinned = false;
    kv_ckpts_.push_back(std::move(ckpt));

    const double ms = elapsed_ms(t0);
    std::cerr << "[whalord-kv] RAM KV stash HIT: restored " << len << " tokens ("
              << std::fixed << std::setprecision(1) << (static_cast<double>(in.approx_bytes()) / (1024.0 * 1024.0))
              << " MiB, 0 NVMe writes) in " << ms << " ms\n";
    if (out_loaded_tokens) *out_loaded_tokens = len;
    return true;
  } catch (const std::exception& e) {
    if (kv_sidecar_active_) cudaSetDevice(opts_.device_id);
    std::cerr << "[whalord-kv] WARNING: RAM KV stash import failed: " << e.what() << "\n";
    return false;
  }
}

void DeepSeekV41Runtime::prune_disk_kv_cache_locked() {
  if (opts_.kv_cache_dir.empty() || opts_.kv_cache_max_bytes == 0) return;
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(opts_.kv_cache_dir, ec)) return;

  struct FileRec {
    fs::path path;
    std::uint64_t bytes;
    fs::file_time_type mtime;
  };
  std::vector<FileRec> files;
  std::uint64_t total = 0;
  for (const auto& entry : fs::directory_iterator(opts_.kv_cache_dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    if (entry.path().extension() != ".whkv") continue;
    const auto sz = entry.file_size(ec);
    const auto mt = entry.last_write_time(ec);
    if (ec) {
      ec.clear();
      continue;
    }
    total += sz;
    files.push_back({entry.path(), sz, mt});
  }
  if (total <= opts_.kv_cache_max_bytes) return;
  std::sort(files.begin(), files.end(), [](const FileRec& a, const FileRec& b) { return a.mtime < b.mtime; });
  for (const auto& f : files) {
    if (total <= opts_.kv_cache_max_bytes) break;
    if (fs::remove(f.path, ec)) {
      total = (total > f.bytes) ? (total - f.bytes) : 0;
    }
  }
}

bool DeepSeekV41Runtime::save_kv_prefix_to_disk_locked(
    const int* tokens,
    std::size_t len,
    std::string* out_path,
    std::uint64_t* out_bytes) {
  if (opts_.kv_cache_dir.empty() || dspark_.loaded() || !tokens || len == 0) return false;
  namespace fs = std::filesystem;
  const auto t0 = Clock::now();

  try {
    std::error_code ec;
    fs::create_directories(opts_.kv_cache_dir, ec);
    if (ec) return false;

    const auto& cfg = manifest_.config;
    const std::size_t n_src = std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL);
    const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t IHD = static_cast<std::size_t>(cfg.index_head_dim);
    const std::size_t win_elems = static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * HD;
    const std::size_t comp_slot_elems = 2ULL * HD;

    WhkvHeader hdr{};
    std::memcpy(hdr.magic, "WHALKV01", 8);
    hdr.version = 1;
    hdr.n_layers = static_cast<std::uint32_t>(cfg.n_layers);
    hdr.window_size = static_cast<std::uint32_t>(cfg.window_size);
    hdr.head_dim = static_cast<std::uint32_t>(cfg.head_dim);
    hdr.index_head_dim = static_cast<std::uint32_t>(cfg.index_head_dim);
    hdr.n_kv_sources = static_cast<std::uint32_t>(n_src);
    hdr.n_tokens = static_cast<std::uint32_t>(len);
    hdr.model_hash = model_hash_;
    hdr.steer_hash = steer_hash_;
    hdr.tokens_hash = fnv1a64_update(kFnvOffset, tokens, len * sizeof(int));
    for (std::size_t s = 0; s < n_src; ++s) {
      const int lid = cfg.kv_source_layer_ids[s];
      const std::uint32_t ratio = static_cast<std::uint32_t>(std::max(1, cfg.compress_ratios[lid]));
      hdr.ratios[s] = ratio;
      hdr.n_rows[s] = static_cast<std::uint32_t>(len / ratio);
    }

    const std::string fname =
        "kv_" + hex16(hdr.model_hash) + "_" + hex16(hdr.steer_hash) + "_" +
        hex16(hdr.tokens_hash) + "_" + std::to_string(len) + ".whkv";
    const fs::path final_path = fs::path(opts_.kv_cache_dir) / fname;
    const std::uint64_t expected_sz = whkv_expected_file_bytes(hdr);

    // Skip redundant write if exact cache file already exists with exact expected size!
    if (fs::exists(final_path, ec) && fs::file_size(final_path, ec) == expected_sz) {
      fs::last_write_time(final_path, fs::file_time_type::clock::now(), ec);
      if (out_path) *out_path = final_path.string();
      if (out_bytes) *out_bytes = expected_sz;
      return true;
    }

    // Pull window KV + compressor states from main GPU.
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_kv_ckpt_window_, d_window_kv_, win_elems * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
    for (std::size_t s = 0; s < n_src; ++s) {
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_kv_ckpt_comp_kv_ + s * comp_slot_elems, d_comp_state_kv_[s],
          comp_slot_elems * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_kv_ckpt_comp_sc_ + s * comp_slot_elems, d_comp_state_sc_[s],
          comp_slot_elems * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
    }
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    flush_sidecar_kv_ring();
    if (kv_sidecar_active_) {
      WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
      if (kv_stream_) WHALORD_CUDA_CHECK(cudaStreamSynchronize(kv_stream_));
    }

    const fs::path tmp_path = final_path.string() + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      if (kv_sidecar_active_) WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
      return false;
    }

    std::vector<std::int32_t> tok32(len);
    for (std::size_t i = 0; i < len; ++i) tok32[i] = static_cast<std::int32_t>(tokens[i]);
    std::vector<std::int32_t> eng32 = engram_history_;
    eng32.resize(len, 0);

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tok32.data()), static_cast<std::streamsize>(len * sizeof(std::int32_t)));
    ofs.write(reinterpret_cast<const char*>(eng32.data()), static_cast<std::streamsize>(len * sizeof(std::int32_t)));
    ofs.write(reinterpret_cast<const char*>(h_kv_ckpt_window_), static_cast<std::streamsize>(win_elems * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(h_kv_ckpt_comp_kv_), static_cast<std::streamsize>(4ULL * comp_slot_elems * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(h_kv_ckpt_comp_sc_), static_cast<std::streamsize>(4ULL * comp_slot_elems * sizeof(float)));

    std::vector<std::int8_t> h_kv;
    std::vector<float> h_kv_sc;
    std::vector<std::int8_t> h_ik;
    std::vector<float> h_ik_sc;
    for (std::size_t s = 0; s < n_src; ++s) {
      const std::size_t nr = hdr.n_rows[s];
      if (nr == 0) continue;
      h_kv.resize(nr * HD);
      h_kv_sc.resize(nr);
      h_ik.resize(nr * IHD);
      h_ik_sc.resize(nr);
      WHALORD_CUDA_CHECK(cudaMemcpy(h_kv.data(), d_compress_kv_[s], nr * HD * sizeof(std::int8_t), cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaMemcpy(h_kv_sc.data(), d_compress_kv_sc_[s], nr * sizeof(float), cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaMemcpy(h_ik.data(), d_index_k_[s], nr * IHD * sizeof(std::int8_t), cudaMemcpyDeviceToHost));
      WHALORD_CUDA_CHECK(cudaMemcpy(h_ik_sc.data(), d_index_k_sc_[s], nr * sizeof(float), cudaMemcpyDeviceToHost));
      ofs.write(reinterpret_cast<const char*>(h_kv.data()), static_cast<std::streamsize>(nr * HD * sizeof(std::int8_t)));
      ofs.write(reinterpret_cast<const char*>(h_kv_sc.data()), static_cast<std::streamsize>(nr * sizeof(float)));
      ofs.write(reinterpret_cast<const char*>(h_ik.data()), static_cast<std::streamsize>(nr * IHD * sizeof(std::int8_t)));
      ofs.write(reinterpret_cast<const char*>(h_ik_sc.data()), static_cast<std::streamsize>(nr * sizeof(float)));
    }
    if (kv_sidecar_active_) WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));

    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
      fs::remove(tmp_path, ec);
      return false;
    }
    fs::rename(tmp_path, final_path, ec);
    if (ec) {
      fs::remove(tmp_path, ec);
      return false;
    }
    prune_disk_kv_cache_locked();

    const double ms = elapsed_ms(t0);
    std::cerr << "[whalord-kv] Saved disk KV prefix cache: " << len << " tokens ("
              << std::fixed << std::setprecision(1) << (static_cast<double>(expected_sz) / (1024.0 * 1024.0))
              << " MiB) in " << ms << " ms -> " << final_path.filename().string() << "\n";
    if (out_path) *out_path = final_path.string();
    if (out_bytes) *out_bytes = expected_sz;
    return true;
  } catch (const std::exception& e) {
    if (kv_sidecar_active_) cudaSetDevice(opts_.device_id);
    std::cerr << "[whalord-kv] WARNING: disk KV save failed: " << e.what() << "\n";
    return false;
  }
}

std::string DeepSeekV41Runtime::find_best_disk_kv_prefix(
    const std::vector<int>& token_ids,
    std::size_t max_len,
    std::size_t* out_matched_len) const {
  if (out_matched_len) *out_matched_len = 0;
  if (opts_.kv_cache_dir.empty() || dspark_.loaded() || max_len == 0 || token_ids.empty()) return "";

  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(opts_.kv_cache_dir, ec)) return "";

  const auto& cfg = manifest_.config;
  const std::uint32_t n_src = static_cast<std::uint32_t>(std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL));
  const std::size_t cap = std::min<std::size_t>({max_len, token_ids.size(), opts_.max_ctx > 0 ? opts_.max_ctx - 1 : 0});

  std::string best_path;
  std::size_t best_len = 0;
  std::vector<std::int32_t> file_toks;

  for (const auto& entry : fs::directory_iterator(opts_.kv_cache_dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    if (entry.path().extension() != ".whkv") continue;
    const auto fsz = entry.file_size(ec);
    if (ec || fsz < sizeof(WhkvHeader)) {
      ec.clear();
      continue;
    }

    std::ifstream ifs(entry.path(), std::ios::binary);
    if (!ifs) continue;
    WhkvHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) continue;

    if (std::memcmp(hdr.magic, "WHALKV01", 8) != 0 || hdr.version != 1) continue;
    if (hdr.n_layers != static_cast<std::uint32_t>(cfg.n_layers) ||
        hdr.window_size != static_cast<std::uint32_t>(cfg.window_size) ||
        hdr.head_dim != static_cast<std::uint32_t>(cfg.head_dim) ||
        hdr.index_head_dim != static_cast<std::uint32_t>(cfg.index_head_dim) ||
        hdr.n_kv_sources != n_src) {
      continue;
    }
    if (hdr.model_hash != model_hash_ || hdr.steer_hash != steer_hash_) continue;
    if (hdr.n_tokens == 0 || hdr.n_tokens > cap || hdr.n_tokens <= best_len) continue;
    if (fsz != whkv_expected_file_bytes(hdr)) continue;

    // Fast 8-byte hash check before reading the token vector (avoids unnecessary reads on mismatches!).
    const std::uint64_t req_hash = fnv1a64_update(kFnvOffset, token_ids.data(), hdr.n_tokens * sizeof(int));
    if (req_hash != hdr.tokens_hash) continue;

    // Exact token-by-token verification (zero hash-collision risk!).
    file_toks.resize(hdr.n_tokens);
    ifs.read(reinterpret_cast<char*>(file_toks.data()), static_cast<std::streamsize>(hdr.n_tokens * sizeof(std::int32_t)));
    if (!ifs) continue;
    bool exact = true;
    for (std::uint32_t i = 0; i < hdr.n_tokens; ++i) {
      if (file_toks[i] != token_ids[i]) {
        exact = false;
        break;
      }
    }
    if (exact) {
      best_len = hdr.n_tokens;
      best_path = entry.path().string();
    }
  }

  if (out_matched_len) *out_matched_len = best_len;
  return best_path;
}

bool DeepSeekV41Runtime::load_kv_prefix_from_disk_locked(
    const std::string& path,
    std::size_t* out_loaded_tokens) {
  if (out_loaded_tokens) *out_loaded_tokens = 0;
  if (path.empty() || dspark_.loaded()) return false;
  namespace fs = std::filesystem;
  const auto t0 = Clock::now();

  try {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    WhkvHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "WHALKV01", 8) != 0 || hdr.version != 1) return false;

    const auto& cfg = manifest_.config;
    const std::size_t n_src = std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL);
    const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t IHD = static_cast<std::size_t>(cfg.index_head_dim);
    const std::size_t win_elems = static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * HD;
    const std::size_t comp_slot_elems = 2ULL * HD;

    if (hdr.n_layers != static_cast<std::uint32_t>(cfg.n_layers) ||
        hdr.window_size != static_cast<std::uint32_t>(cfg.window_size) ||
        hdr.head_dim != static_cast<std::uint32_t>(cfg.head_dim) ||
        hdr.index_head_dim != static_cast<std::uint32_t>(cfg.index_head_dim) ||
        hdr.n_kv_sources != static_cast<std::uint32_t>(n_src) ||
        hdr.model_hash != model_hash_ || hdr.steer_hash != steer_hash_ ||
        hdr.n_tokens == 0 || hdr.n_tokens >= opts_.max_ctx) {
      return false;
    }

    const std::size_t len = hdr.n_tokens;
    std::vector<std::int32_t> tok32(len);
    std::vector<std::int32_t> eng32(len);
    ifs.read(reinterpret_cast<char*>(tok32.data()), static_cast<std::streamsize>(len * sizeof(std::int32_t)));
    ifs.read(reinterpret_cast<char*>(eng32.data()), static_cast<std::streamsize>(len * sizeof(std::int32_t)));
    ifs.read(reinterpret_cast<char*>(h_kv_ckpt_window_), static_cast<std::streamsize>(win_elems * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(h_kv_ckpt_comp_kv_), static_cast<std::streamsize>(4ULL * comp_slot_elems * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(h_kv_ckpt_comp_sc_), static_cast<std::streamsize>(4ULL * comp_slot_elems * sizeof(float)));
    if (!ifs) return false;

    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    flush_sidecar_kv_ring();
    ensure_kv_capacity(len + 1);
    kv_ckpts_.clear();
    engram_history_ = eng32;
    active_comp_kv_slot_ = -1;
    std::fill(std::begin(active_comp_topk_len_), std::end(active_comp_topk_len_), 0);
    have_dspark_hidden_ = false;

    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_window_kv_, h_kv_ckpt_window_, win_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
    for (std::size_t s = 0; s < n_src; ++s) {
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_kv_[s], h_kv_ckpt_comp_kv_ + s * comp_slot_elems,
          comp_slot_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_sc_[s], h_kv_ckpt_comp_sc_ + s * comp_slot_elems,
          comp_slot_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
    }

    std::vector<std::int8_t> h_kv;
    std::vector<float> h_kv_sc;
    std::vector<std::int8_t> h_ik;
    std::vector<float> h_ik_sc;
    for (std::size_t s = 0; s < n_src; ++s) {
      const std::size_t nr = hdr.n_rows[s];
      if (nr == 0) continue;
      h_kv.resize(nr * HD);
      h_kv_sc.resize(nr);
      h_ik.resize(nr * IHD);
      h_ik_sc.resize(nr);
      ifs.read(reinterpret_cast<char*>(h_kv.data()), static_cast<std::streamsize>(nr * HD * sizeof(std::int8_t)));
      ifs.read(reinterpret_cast<char*>(h_kv_sc.data()), static_cast<std::streamsize>(nr * sizeof(float)));
      ifs.read(reinterpret_cast<char*>(h_ik.data()), static_cast<std::streamsize>(nr * IHD * sizeof(std::int8_t)));
      ifs.read(reinterpret_cast<char*>(h_ik_sc.data()), static_cast<std::streamsize>(nr * sizeof(float)));
      if (!ifs) return false;

      if (kv_sidecar_active_) {
        WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_compress_kv_[s], h_kv.data(), nr * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_compress_kv_sc_[s], h_kv_sc.data(), nr * sizeof(float), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_index_k_[s], h_ik.data(), nr * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_index_k_sc_[s], h_ik_sc.data(), nr * sizeof(float), cudaMemcpyHostToDevice));
        // Preserve main GPU's 32K hot KV+Indexer mirror invariant too!
        WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
        const std::size_t m_rows = std::min<std::size_t>(nr, main_kv_mirror_slots_[s]);
        if (m_rows > 0) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_comp_kv_main_[s], h_kv.data(), m_rows * HD * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_comp_kv_sc_main_[s], h_kv_sc.data(), m_rows * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_idx_k_main_[s], h_ik.data(), m_rows * IHD * sizeof(std::int8_t),
              cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_idx_k_sc_main_[s], h_ik_sc.data(), m_rows * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
        }
      } else {
        WHALORD_CUDA_CHECK(cudaMemcpy(d_compress_kv_[s], h_kv.data(), nr * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_compress_kv_sc_[s], h_kv_sc.data(), nr * sizeof(float), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_index_k_[s], h_ik.data(), nr * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(d_index_k_sc_[s], h_ik_sc.data(), nr * sizeof(float), cudaMemcpyHostToDevice));
      }
    }
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

    // Also register as a pinned in-RAM checkpoint so subsequent turns restore in ~1 ms without disk I/O!
    KvCheckpoint ckpt;
    ckpt.tokens.resize(len);
    for (std::size_t i = 0; i < len; ++i) ckpt.tokens[i] = static_cast<int>(tok32[i]);
    ckpt.engram = std::move(eng32);
    ckpt.window_kv.assign(h_kv_ckpt_window_, h_kv_ckpt_window_ + win_elems);
    ckpt.comp_state_kv.assign(h_kv_ckpt_comp_kv_, h_kv_ckpt_comp_kv_ + 4ULL * comp_slot_elems);
    ckpt.comp_state_sc.assign(h_kv_ckpt_comp_sc_, h_kv_ckpt_comp_sc_ + 4ULL * comp_slot_elems);
    ckpt.pinned = true;
    kv_ckpts_.push_back(std::move(ckpt));

    std::error_code ec;
    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);

    const double ms = elapsed_ms(t0);
    std::cerr << "[whalord-kv] DISK KV prefix cache HIT: restored " << len << " tokens in "
              << std::fixed << std::setprecision(1) << ms << " ms from "
              << fs::path(path).filename().string() << "\n";
    if (out_loaded_tokens) *out_loaded_tokens = len;
    return true;
  } catch (const std::exception& e) {
    if (kv_sidecar_active_) cudaSetDevice(opts_.device_id);
    std::cerr << "[whalord-kv] WARNING: disk KV load failed: " << e.what() << "\n";
    return false;
  }
}

std::vector<DeepSeekV41Runtime::DiskKvEntryInfo> DeepSeekV41Runtime::list_disk_kv_caches() const {
  std::vector<DiskKvEntryInfo> out;
  if (opts_.kv_cache_dir.empty()) return out;
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(opts_.kv_cache_dir, ec)) return out;
  const auto& cfg = manifest_.config;
  const std::uint32_t n_src = static_cast<std::uint32_t>(std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL));
  for (const auto& entry : fs::directory_iterator(opts_.kv_cache_dir, ec)) {
    if (!entry.is_regular_file(ec) || entry.path().extension() != ".whkv") continue;
    const auto fsz = entry.file_size(ec);
    std::ifstream ifs(entry.path(), std::ios::binary);
    WhkvHeader hdr{};
    if (!ifs || !ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
    if (std::memcmp(hdr.magic, "WHALKV01", 8) != 0) continue;
    DiskKvEntryInfo info;
    info.filename = entry.path().filename().string();
    info.n_tokens = hdr.n_tokens;
    info.file_bytes = fsz;
    info.steer_hash = hdr.steer_hash;
    info.compatible = (hdr.version == 1 &&
                       hdr.n_layers == static_cast<std::uint32_t>(cfg.n_layers) &&
                       hdr.head_dim == static_cast<std::uint32_t>(cfg.head_dim) &&
                       hdr.n_kv_sources == n_src &&
                       hdr.model_hash == model_hash_ &&
                       hdr.steer_hash == steer_hash_ &&
                       fsz == whkv_expected_file_bytes(hdr));
    out.push_back(std::move(info));
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.n_tokens > b.n_tokens; });
  return out;
}

std::size_t DeepSeekV41Runtime::clear_disk_kv_caches() {
  clear_kv_checkpoint();
  if (opts_.kv_cache_dir.empty()) return 0;
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(opts_.kv_cache_dir, ec)) return 0;
  std::size_t removed = 0;
  for (const auto& entry : fs::directory_iterator(opts_.kv_cache_dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const auto ext = entry.path().extension();
    if (ext == ".whkv" || entry.path().filename().string().find(".whkv.tmp.") != std::string::npos) {
      if (fs::remove(entry.path(), ec)) ++removed;
    }
  }
  return removed;
}

std::size_t DeepSeekV41Runtime::prebuild_kv_prefix_to_disk(
    const std::vector<int>& token_ids,
    int chunk_size,
    std::size_t* out_reused_tokens,
    std::string* out_saved_path,
    std::uint64_t* out_saved_bytes,
    const std::function<bool(int pos, int total)>& on_chunk) {
  if (out_reused_tokens) *out_reused_tokens = 0;
  if (token_ids.empty() || dspark_.loaded()) return 0;

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  const int N = static_cast<int>(token_ids.size());
  const int C = std::clamp(chunk_size, 1, kMaxBatch);

  std::size_t ram_len = 0;
  const std::size_t best_ram = find_best_kv_checkpoint(token_ids, token_ids.size());
  if (best_ram != static_cast<std::size_t>(-1)) ram_len = kv_ckpts_[best_ram].tokens.size();

  std::size_t disk_len = 0;
  const std::string best_disk = find_best_disk_kv_prefix(token_ids, token_ids.size(), &disk_len);

  std::size_t reuse = 0;
  if (disk_len > ram_len && load_kv_prefix_from_disk_locked(best_disk, &reuse)) {
    // Loaded deepest prefix straight from NVMe!
  } else if (ram_len > 0) {
    reuse = ram_len;
    restore_kv_checkpoint_at(best_ram);
  } else {
    reset_sequence();
  }
  if (out_reused_tokens) *out_reused_tokens = reuse;

  int pos = static_cast<int>(reuse);
  bool saved_8k = (pos >= 8192);
  while (pos < N) {
    int next_end = std::min(pos + C, N);
    if (!saved_8k && N >= 9000 && pos < 8192 && next_end > 8192) next_end = 8192;
    const int K = next_end - pos;
    forward_batch_layers(
        token_ids.data() + pos, pos, K, LogitsMode::None, L3BudgetMode::Prefill);
    if (any_tap_enabled()) {
      emit_tap_device_internal(
          TapPhase::Prefill, token_ids[pos + K - 1], pos + K - 1, 0,
          static_cast<std::uint16_t>(K), static_cast<std::uint32_t>(N));
    }
    pos += K;
    if (!saved_8k && pos == 8192) {
      save_kv_checkpoint_locked(token_ids.data(), 8192, /*pinned=*/false);
      (void)save_kv_prefix_to_disk_locked(token_ids.data(), 8192);
      saved_8k = true;
    }
    if (on_chunk && !on_chunk(pos, N)) {
      return 0;
    }
  }

  save_kv_checkpoint_locked(token_ids.data(), static_cast<std::size_t>(N), /*pinned=*/true);
  (void)save_kv_prefix_to_disk_locked(
      token_ids.data(), static_cast<std::size_t>(N), out_saved_path, out_saved_bytes);
  return static_cast<std::size_t>(N);
}

int DeepSeekV41Runtime::prefill_prompt_cached_ex(
    const std::vector<int>& token_ids,
    std::size_t checkpoint_len,
    const SamplingParams& sp,
    bool in_thinking,
    int chunk_size,
    float* out_eff_temp,
    float* out_rep_boost,
    std::size_t* out_reused_tokens,
    std::size_t pinned_prefix_len,
    const std::function<bool(int pos, int total)>& on_chunk) {
  if (out_reused_tokens) *out_reused_tokens = 0;
  if (token_ids.empty()) return 0;

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  const auto& cfg = manifest_.config;
  const int N = static_cast<int>(token_ids.size());
  const int C = std::clamp(chunk_size, 1, kMaxBatch);

  // Find the deepest bit-exact KV prefix across BOTH in-RAM checkpoints (~1 ms) AND persistent
  // NVMe `.whkv` disk caches (~25 ms for 23K tokens!), strictly < N so final token computes logits!
  std::size_t ram_len = 0;
  const std::size_t best_ram = find_best_kv_checkpoint(token_ids, token_ids.size() - 1);
  if (best_ram != static_cast<std::size_t>(-1)) ram_len = kv_ckpts_[best_ram].tokens.size();

  std::size_t disk_len = 0;
  const std::string best_disk = find_best_disk_kv_prefix(token_ids, token_ids.size() - 1, &disk_len);

  std::size_t reuse = 0;
  if (disk_len > ram_len && load_kv_prefix_from_disk_locked(best_disk, &reuse)) {
    if (out_reused_tokens) *out_reused_tokens = reuse;
  } else if (ram_len > 0) {
    reuse = ram_len;
    restore_kv_checkpoint_at(best_ram);
    if (out_reused_tokens) *out_reused_tokens = reuse;
  } else {
    reset_sequence();
  }

  // Build ordered checkpoint cutpoints in (reuse, N - 1]:
  //   - Geometric static-prefix ladder (4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K) strictly inside
  //     `pin_cut`, plus the pinned System+Tools prefix boundary itself (all auto-persisted ONCE to disk
  //     so prompt mutations at ANY depth salvage 50-99% of the static prefix, with zero per-turn NVMe writes!).
  //   - Periodic 2048-token mid-prefill boundaries (in-RAM only, for long prompt recovery / branching)
  //   - Turn-end checkpoint (`checkpoint_len`, in-RAM only, right before assistant generation header)
  const int ckpt_cut = static_cast<int>(std::min<std::size_t>(
      checkpoint_len, token_ids.size() - 1));
  const int pin_cut = static_cast<int>(std::min<std::size_t>(
      pinned_prefix_len, token_ids.size() - 1));

  struct CutSpec {
    int pos;
    bool pin;
    bool persist_disk;
  };
  std::vector<CutSpec> cuts;
  if (!dspark_.loaded()) {
    auto add_cut = [&](int c, bool pin, bool persist) {
      if (c <= static_cast<int>(reuse) || c >= N) return;
      for (auto& existing : cuts) {
        if (existing.pos == c) {
          existing.pin = existing.pin || pin;
          existing.persist_disk = existing.persist_disk || persist;
          return;
        }
      }
      cuts.push_back({c, pin, persist});
    };
    const auto static_cuts = compute_static_disk_kv_cuts(static_cast<int>(reuse), pin_cut);
    for (int sc : static_cuts) {
      add_cut(sc, sc == pin_cut, true);
    }
    if (pin_cut > static_cast<int>(reuse) && pin_cut < 512) {
      add_cut(pin_cut, true, false);
    }
    if (ckpt_cut > static_cast<int>(reuse)) {
      add_cut(ckpt_cut, false, false);
    }
    constexpr int kStride = 2048;
    const int first_stride = ((static_cast<int>(reuse) / kStride) + 1) * kStride;
    for (int s = first_stride; s < ckpt_cut; s += kStride) {
      if (pin_cut > 0 && std::abs(s - pin_cut) < 256) continue;
      if (std::abs(s - ckpt_cut) < 256) continue;
      add_cut(s, false, false);
    }
    std::sort(cuts.begin(), cuts.end(), [](const CutSpec& a, const CutSpec& b) { return a.pos < b.pos; });
  }

  bool aborted = false;
  auto run_range = [&](int start_p, int end_p, bool emit_logits_at_end) -> bool {
    int pos = start_p;
    while (pos < end_p) {
      const int K = std::min(C, end_p - pos);
      const bool is_last = emit_logits_at_end && (pos + K == end_p);
      forward_batch_layers(
          token_ids.data() + pos, pos, K,
          is_last ? LogitsMode::LastOnly : LogitsMode::None,
          L3BudgetMode::Prefill);
      if (dspark_.loaded()) {
        const int seed_cnt = is_last ? (K - 1) : K;
        for (int t = 0; t < seed_cnt; ++t) {
          dspark_.seed_main_kv(
              d_main_hiddens_ + static_cast<std::size_t>(t) * 3ULL * cfg.dim,
              d_inv_freq_window_, pos + t, opts_.device_id, compute_stream_);
        }
        if (is_last) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_last_main_hidden_,
              d_main_hiddens_ + static_cast<std::size_t>(K - 1) * 3ULL * cfg.dim,
              3ULL * cfg.dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          have_dspark_hidden_ = true;
        }
      }
      if (any_tap_enabled() && !suppress_taps_) {
        emit_tap_device_internal(
            TapPhase::Prefill, token_ids[pos + K - 1], pos + K - 1, 0,
            static_cast<std::uint16_t>(K), static_cast<std::uint32_t>(N));
      }
      pos += K;
      if (on_chunk && !on_chunk(pos, N)) {
        aborted = true;
        return false;
      }
    }
    return true;
  };

  int cursor = static_cast<int>(reuse);
  for (const auto& cut : cuts) {
    if (cut.pos <= cursor) continue;
    if (!run_range(cursor, cut.pos, false)) return -1;
    save_kv_checkpoint_locked(token_ids.data(), static_cast<std::size_t>(cut.pos), cut.pin);
    if (cut.persist_disk && !opts_.kv_cache_dir.empty()) {
      (void)save_kv_prefix_to_disk_locked(token_ids.data(), static_cast<std::size_t>(cut.pos));
    }
    cursor = cut.pos;
  }

  if (!run_range(cursor, N, true) || aborted) return -1;

  std::vector<float> h_logits(static_cast<std::size_t>(cfg.vocab_size));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_logits.data(), d_logits_, h_logits.size() * sizeof(float),
      cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  float eff_t = sp.temperature;
  float rep_b = 0.0f;
  const int next_tok = sample_logits_advanced(
      h_logits, sp, token_ids, in_thinking, 0,
      sp.seed + static_cast<std::uint64_t>(N - 1) * 0x9E3779B97F4A7C15ULL,
      &eff_t, &rep_b);
  if (out_eff_temp) *out_eff_temp = eff_t;
  if (out_rep_boost) *out_rep_boost = rep_b;
  if (any_tap_enabled() && !suppress_taps_) {
    const std::uint32_t therm = pack_tap_thermal(eff_t, in_thinking, rep_b);
    emit_tap_device_internal(TapPhase::Decode, next_tok, N, 0, 0, therm);
    emit_tap_logits_from_host(TapPhase::Decode, next_tok, N, h_logits, eff_t, in_thinking);
    const std::int32_t tid32 = next_tok;
    emit_tap_tokens_internal(TapPhase::Decode, N, std::span<const std::int32_t>(&tid32, 1));
  }
  return next_tok;
}

int DeepSeekV41Runtime::decode_step_ex(
    int token_id,
    int pos,
    const SamplingParams& sp,
    const std::vector<int>& recent_tokens,
    bool in_thinking,
    int think_tokens,
    float* out_eff_temp,
    float* out_rep_boost) {
  const auto t_all = Clock::now();
  last_timings_ = {};

  forward_batch_layers(&token_id, pos, 1, LogitsMode::All, L3BudgetMode::Decode);

  if (dspark_.loaded()) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_last_main_hidden_, d_main_hiddens_, 3ULL * manifest_.config.dim * sizeof(float),
        cudaMemcpyDeviceToDevice, compute_stream_));
    have_dspark_hidden_ = true;
  }

  std::vector<float> h_logits(static_cast<std::size_t>(manifest_.config.vocab_size));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      h_logits.data(), d_logits_, h_logits.size() * sizeof(float),
      cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  float eff_t = sp.temperature;
  float rep_b = 0.0f;
  const int next_tok = sample_logits_advanced(
      h_logits, sp, recent_tokens, in_thinking, think_tokens,
      sp.seed + static_cast<std::uint64_t>(pos) * 0x9E3779B97F4A7C15ULL,
      &eff_t, &rep_b);
  if (out_eff_temp) *out_eff_temp = eff_t;
  if (out_rep_boost) *out_rep_boost = rep_b;

  if (any_tap_enabled() && !suppress_taps_) {
    const std::uint32_t therm = pack_tap_thermal(eff_t, in_thinking, rep_b);
    emit_tap_device_internal(TapPhase::Decode, next_tok, pos + 1, 0, 0, therm);
    emit_tap_logits_from_host(TapPhase::Decode, next_tok, pos + 1, h_logits, eff_t, in_thinking);
    const std::int32_t tid32 = next_tok;
    emit_tap_tokens_internal(TapPhase::Decode, pos + 1, std::span<const std::int32_t>(&tid32, 1));
  }

  if (profile_stages_) {
    const int n_layers = manifest_.config.n_layers;
    for (int lid = 0; lid < n_layers; ++lid) {
      float ms_attn = 0.0f, ms_moe = 0.0f;
      const std::size_t b = static_cast<std::size_t>(lid) * 5ULL;
      cudaEventElapsedTime(&ms_attn, stage_events_[b + 0], stage_events_[b + 1]);
      cudaEventElapsedTime(&ms_moe, stage_events_[b + 2], stage_events_[b + 3]);
      last_timings_.attn_ms += ms_attn;
      last_timings_.expert_compute_ms += ms_moe;
    }
    float ms_head = 0.0f;
    const std::size_t eh = static_cast<std::size_t>(n_layers) * 5ULL;
    cudaEventElapsedTime(&ms_head, stage_events_[eh + 0], stage_events_[eh + 1]);
    last_timings_.head_ms = ms_head;
  }
  last_timings_.total_ms = elapsed_ms(t_all);
  return next_tok;
}

void DeepSeekV41Runtime::project_vec_to_logits_gpu(const float* x_host, std::vector<float>& logits_out) {
  const auto& cfg = manifest_.config;
  const int D = cfg.dim;
  const int V = cfg.vocab_size;
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_x_, x_host, static_cast<std::size_t>(D) * sizeof(float),
                                     cudaMemcpyHostToDevice, compute_stream_));
  kernels::launch_rmsnorm_bf16w_f32(d_x_, spine_.final_norm, d_x_norm_, 1, D,
                                    static_cast<float>(cfg.norm_eps), compute_stream_);
  kernels::launch_paley_rht_in(d_x_norm_, spine_.sign_5120, spine_.paley_5120,
                               d_x_rot_5120_, 1, D, 1.0f, compute_stream_);
  kernels::launch_lm6_gemv_f32(spine_.head_codes, spine_.head_scales, spine_.cb_lm6,
                               d_x_rot_5120_, d_logits_, V, D, compute_stream_);
  logits_out.resize(static_cast<std::size_t>(V));
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(logits_out.data(), d_logits_, static_cast<std::size_t>(V) * sizeof(float),
                                     cudaMemcpyDeviceToHost, compute_stream_));
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

std::vector<LensTokenProb> DeepSeekV41Runtime::topk_probs_from_logits(
    const std::vector<float>& logits, int top_k, float* out_entropy) const {
  const int V = static_cast<int>(logits.size());
  const int k = std::clamp(top_k, 1, std::min(V, 64));
  const int k_ent = std::min(V, 512);
  std::vector<int> idx(static_cast<std::size_t>(V));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k_ent, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  const float mx = logits[idx[0]];
  double sum_e = 0.0;
  for (int i = 0; i < V; ++i) sum_e += std::exp(static_cast<double>(logits[i] - mx));
  const double inv_s = 1.0 / std::max(sum_e, 1e-30);
  if (out_entropy) {
    double H = 0.0;
    for (int i = 0; i < k_ent; ++i) {
      const double p = std::exp(static_cast<double>(logits[idx[i]] - mx)) * inv_s;
      if (p > 1e-12) H -= p * std::log(p);
    }
    *out_entropy = static_cast<float>(H);
  }
  std::vector<LensTokenProb> out;
  out.reserve(static_cast<std::size_t>(k));
  for (int i = 0; i < k; ++i) {
    const int tid = idx[i];
    const double p = std::exp(static_cast<double>(logits[tid] - mx)) * inv_s;
    out.push_back(LensTokenProb{tid, static_cast<float>(p), logits[tid]});
  }
  return out;
}

std::vector<LensTokenProb> DeepSeekV41Runtime::score_embed_s_lens(
    const float* q_host, float mean_dot, int top_k) const {
  const std::uint16_t* emb = spine_.embed_bf16_ptr();
  const int V = spine_.embed_vocab_size();
  const int D = spine_.embed_dim();
  if (!emb || V <= 0 || D <= 0) return {};

  std::vector<float> scores(static_cast<std::size_t>(V), 0.0f);
  const int n_threads = std::min(12, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(n_threads));
  const int chunk = (V + n_threads - 1) / n_threads;
  for (int t = 0; t < n_threads; ++t) {
    const int v0 = t * chunk;
    const int v1 = std::min(V, v0 + chunk);
    if (v0 >= v1) break;
    pool.emplace_back([&, v0, v1]() {
      for (int v = v0; v < v1; ++v) {
        const std::uint16_t* row = emb + static_cast<std::size_t>(v) * D;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int i = 0;
        for (; i + 3 < D; i += 4) {
          a0 += host_bf16_to_f32(row[i]) * q_host[i];
          a1 += host_bf16_to_f32(row[i + 1]) * q_host[i + 1];
          a2 += host_bf16_to_f32(row[i + 2]) * q_host[i + 2];
          a3 += host_bf16_to_f32(row[i + 3]) * q_host[i + 3];
        }
        float acc = (a0 + a1) + (a2 + a3);
        for (; i < D; ++i) acc += host_bf16_to_f32(row[i]) * q_host[i];
        scores[static_cast<std::size_t>(v)] = acc - mean_dot;
      }
    });
  }
  for (auto& th : pool) th.join();

  return topk_probs_from_logits(scores, top_k, nullptr);
}

LensProbeResult DeepSeekV41Runtime::probe_lens_ex(
    const std::vector<int>& prompt,
    int top_k,
    LensMode mode,
    bool hub_strip,
    bool include_neurons,
    int neuron_layer,
    int max_units_per_depth) {
  LensProbeResult res;
  res.prompt_tokens = static_cast<int>(prompt.size());
  res.lens_mode = (mode == LensMode::RLens) ? "r_lens" : (mode == LensMode::SLens ? "s_lens" : "logit");
  res.neuron_lens_enabled = neuron_lens_enabled_;
  res.used_rs_lens = rs_lens_.loaded() && (mode != LensMode::Logit || include_neurons);
  res.hub_stripped = hub_strip;
  res.neuron_layer = neuron_layer;
  if (prompt.empty()) return res;

  const auto& cfg = manifest_.config;
  const int L = cfg.n_layers;
  const int D = cfg.dim;

  reset_sequence();
  const int N = static_cast<int>(prompt.size());
  // Prefill tokens 0 .. N-2 in chunks without probe overhead
  int pos = 0;
  while (pos < N - 1) {
    const int K = std::min(16, (N - 1) - pos);
    forward_batch_layers(prompt.data() + pos, pos, K, LogitsMode::None);
    pos += K;
  }

  ProbeCaptureState cap;
  cap.active = true;
  cap.capture_neurons = include_neurons;
  cap.target_layer = neuron_layer;
  for (int d = 0; d < 4; ++d) {
    cap.tap_layers[d] = std::clamp(((d + 1) * L) / 4 - 1, 0, L - 1);
  }
  probe_state_ = &cap;
  const int last_tok = prompt.back();
  forward_batch_layers(&last_tok, N - 1, 1, LogitsMode::LastOnly);
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  probe_state_ = nullptr;

  // Final logits (exact D3 Logit-Lens baseline for KL_to_final!)
  std::vector<float> final_logits(static_cast<std::size_t>(cfg.vocab_size));
  WHALORD_CUDA_CHECK(cudaMemcpy(final_logits.data(), d_logits_,
                                final_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const float fin_max = *std::max_element(final_logits.begin(), final_logits.end());
  double fin_sum = 0.0;
  for (float v : final_logits) fin_sum += std::exp(static_cast<double>(v - fin_max));
  const double fin_logZ = std::log(std::max(fin_sum, 1e-30)) + fin_max;

  const float target_rms = rs_lens_.loaded() ? rs_lens_.final_rms() : 1.0f;
  res.depths.reserve(4);
  for (int d = 0; d < 4; ++d) {
    LensDepthReport rep;
    rep.layer = cap.tap_layers[d];
    rep.stream_rms.resize(4, 0.0f);
    double tot_ss = 0.0;
    if (cap.depth_h4[d].size() == static_cast<std::size_t>(4 * D)) {
      for (int s = 0; s < 4; ++s) {
        double ss = 0.0;
        const float* hs = cap.depth_h4[d].data() + static_cast<std::size_t>(s) * D;
        for (int i = 0; i < D; ++i) ss += static_cast<double>(hs[i]) * static_cast<double>(hs[i]);
        rep.stream_rms[s] = static_cast<float>(std::sqrt(ss / D));
        tot_ss += ss;
      }
      rep.rms = static_cast<float>(std::sqrt(tot_ss / (4.0 * D)));
    }

    const std::vector<float>& vec_in = (d == 3 && !cap.final_mix.empty()) ? cap.final_mix : cap.depth_mix[d];
    std::vector<float> logits_direct;
    if (d == 3) {
      logits_direct = final_logits;
    } else {
      project_vec_to_logits_gpu(vec_in.data(), logits_direct);
    }

    std::vector<float> logits_r;
    if (rs_lens_.loaded() && rs_lens_.has_r()) {
      std::vector<float> r_vec(static_cast<std::size_t>(D));
      rs_lens_.apply_r(rep.layer, cap.depth_mix[d], r_vec, hub_strip, target_rms);
      project_vec_to_logits_gpu(r_vec.data(), logits_r);
    } else {
      logits_r = logits_direct;
    }

    std::vector<float> s_vec(static_cast<std::size_t>(D));
    rs_lens_.apply_s(rep.layer, cap.depth_mix[d], s_vec, hub_strip, false);
    const float mean_dot = rs_lens_.embed_mean_dot(s_vec);
    rep.s_topk = score_embed_s_lens(s_vec.data(), mean_dot, top_k);
    rep.r_topk = topk_probs_from_logits(logits_r, top_k, nullptr);

    const std::vector<float>& active_logits = (mode == LensMode::RLens) ? logits_r : logits_direct;
    if (mode == LensMode::SLens) {
      rep.topk = rep.s_topk;
      float ent = 0.0f;
      (void)topk_probs_from_logits(logits_r, 1, &ent);
      rep.entropy = ent;
    } else {
      rep.topk = topk_probs_from_logits(active_logits, top_k, &rep.entropy);
    }

    // KL(p_final || p_depth) over top-512 final tokens
    const float d_max = *std::max_element(active_logits.begin(), active_logits.end());
    double d_sum = 0.0;
    for (float v : active_logits) d_sum += std::exp(static_cast<double>(v - d_max));
    const double d_logZ = std::log(std::max(d_sum, 1e-30)) + d_max;
    double kl = 0.0;
    for (int i = 0; i < cfg.vocab_size; ++i) {
      const double log_pf = static_cast<double>(final_logits[i]) - fin_logZ;
      const double pf = std::exp(log_pf);
      if (pf > 1e-7) {
        const double log_pd = static_cast<double>(active_logits[i]) - d_logZ;
        kl += pf * (log_pf - log_pd);
      }
    }
    rep.kl_to_final = static_cast<float>(std::max(0.0, kl));
    res.depths.push_back(std::move(rep));
  }

  // Decode captured MoE experts, Shared MLP, and Attention HC units via R-Lens & S-Lens!
  if (include_neurons && !cap.neurons.empty()) {
    // Group by layer and keep top `max_units_per_depth` by effect_size
    std::unordered_map<int, std::vector<std::size_t>> by_layer;
    for (std::size_t i = 0; i < cap.neurons.size(); ++i) {
      by_layer[cap.neurons[i].layer].push_back(i);
    }
    std::vector<int> layer_order;
    for (const auto& [ly, _] : by_layer) layer_order.push_back(ly);
    std::sort(layer_order.begin(), layer_order.end());

    const int k_unit = std::min(top_k, 6);
    for (int ly : layer_order) {
      auto& idxs = by_layer[ly];
      std::sort(idxs.begin(), idxs.end(), [&](std::size_t a, std::size_t b) {
        return cap.neurons[a].effect_size > cap.neurons[b].effect_size;
      });
      if (static_cast<int>(idxs.size()) > max_units_per_depth) {
        idxs.resize(static_cast<std::size_t>(max_units_per_depth));
      }
      for (std::size_t idx : idxs) {
        const auto& raw = cap.neurons[idx];
        NeuronUnitReport u;
        u.layer = raw.layer;
        u.kind = raw.kind;
        u.depth_band = RSLensPack::depth_band(raw.layer, L);
        u.expert = raw.expert;
        u.index = raw.top_neuron;
        u.pole = raw.pole;
        u.activation = raw.activation;
        u.router_weight = raw.router_weight;
        u.write_norm = raw.write_norm;
        u.effect_size = raw.effect_size;
        const std::string pstr = (raw.pole >= 0) ? "+" : "-";
        if (raw.kind == "moe_expert") {
          u.unit_id = "L" + std::to_string(raw.layer) + " e" + std::to_string(raw.expert) +
                      " n" + std::to_string(raw.top_neuron) + " " + pstr;
        } else if (raw.kind == "shared_mlp") {
          u.unit_id = "L" + std::to_string(raw.layer) + " s n" + std::to_string(raw.top_neuron) + " " + pstr;
        } else {
          u.unit_id = "L" + std::to_string(raw.layer) + " a" + std::to_string(raw.top_neuron) + " " + pstr;
        }

        std::vector<float> r_vec(static_cast<std::size_t>(D));
        rs_lens_.apply_r(raw.layer, raw.write_vec, r_vec, hub_strip, target_rms);
        std::vector<float> logits_u;
        project_vec_to_logits_gpu(r_vec.data(), logits_u);
        u.vocab_skew = RSLensPack::vocab_skew(logits_u);
        u.write_r = topk_probs_from_logits(logits_u, k_unit, nullptr);

        std::vector<float> s_vec(static_cast<std::size_t>(D));
        rs_lens_.apply_s(raw.layer, raw.write_vec, s_vec, hub_strip, false);
        u.write_s = score_embed_s_lens(s_vec.data(), rs_lens_.embed_mean_dot(s_vec), k_unit);
        res.units.push_back(std::move(u));
      }
    }
  }
  return res;
}

VectorDecodeResult DeepSeekV41Runtime::decode_vector_rs(
    const std::vector<float>& vec, int layer, int top_k, bool hub_strip) {
  VectorDecodeResult out;
  const auto& cfg = manifest_.config;
  const int D = cfg.dim;
  out.layer = std::clamp(layer, 0, cfg.n_layers - 1);
  out.used_rs_lens = rs_lens_.loaded();
  out.hub_stripped = hub_strip;
  if (static_cast<int>(vec.size()) != D) return out;

  std::vector<float> neg(static_cast<std::size_t>(D));
  for (int i = 0; i < D; ++i) neg[i] = -vec[i];

  const float target_rms = rs_lens_.loaded() ? rs_lens_.final_rms() : 1.0f;
  std::vector<float> r_pos_v(static_cast<std::size_t>(D)), r_neg_v(static_cast<std::size_t>(D));
  rs_lens_.apply_r(out.layer, vec, r_pos_v, hub_strip, target_rms);
  rs_lens_.apply_r(out.layer, neg, r_neg_v, hub_strip, target_rms);

  std::vector<float> l_pos, l_neg;
  project_vec_to_logits_gpu(r_pos_v.data(), l_pos);
  project_vec_to_logits_gpu(r_neg_v.data(), l_neg);
  out.r_pos = topk_probs_from_logits(l_pos, top_k, nullptr);
  out.r_neg = topk_probs_from_logits(l_neg, top_k, nullptr);

  std::vector<float> s_pos_v(static_cast<std::size_t>(D)), s_neg_v(static_cast<std::size_t>(D));
  rs_lens_.apply_s(out.layer, vec, s_pos_v, hub_strip, false);
  rs_lens_.apply_s(out.layer, neg, s_neg_v, hub_strip, false);
  out.s_pos = score_embed_s_lens(s_pos_v.data(), rs_lens_.embed_mean_dot(s_pos_v), top_k);
  out.s_neg = score_embed_s_lens(s_neg_v.data(), rs_lens_.embed_mean_dot(s_neg_v), top_k);
  return out;
}

std::vector<float> DeepSeekV41Runtime::extract_residual(const std::vector<int>& prompt, int layer) {
  const auto& cfg = manifest_.config;
  if (prompt.empty()) return std::vector<float>(static_cast<std::size_t>(cfg.dim), 0.0f);
  struct ExtractGuard {
    bool& s1; bool& s2; bool& ab; bool& st;
    bool p1, p2, pa, pt;
    ExtractGuard(bool& a, bool& b, bool& c, bool& d)
        : s1(a), s2(b), ab(c), st(d), p1(a), p2(b), pa(c), pt(d) {
      s1 = false; s2 = false; ab = false; st = true;
    }
    ~ExtractGuard() { s1 = p1; s2 = p2; ab = pa; st = pt; }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_);
  reset_sequence();
  const int N = static_cast<int>(prompt.size());
  int pos = 0;
  while (pos < N - 1) {
    const int K = std::min(16, (N - 1) - pos);
    forward_batch_layers(prompt.data() + pos, pos, K, LogitsMode::None);
    pos += K;
  }
  ProbeCaptureState cap;
  cap.active = true;
  cap.target_layer = std::clamp(layer, 0, cfg.n_layers - 1);
  probe_state_ = &cap;
  const int last_tok = prompt.back();
  forward_batch_layers(&last_tok, N - 1, 1, LogitsMode::None);
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  probe_state_ = nullptr;
  return cap.single_layer_mix;
}

std::vector<float> DeepSeekV41Runtime::extract_all_residuals(const std::vector<int>& prompt) {
  const auto& cfg = manifest_.config;
  const std::size_t total = static_cast<std::size_t>(cfg.n_layers) * 4ULL * cfg.dim;
  if (prompt.empty()) return std::vector<float>(total, 0.0f);
  struct ExtractGuard {
    bool& s1; bool& s2; bool& ab; bool& st;
    bool p1, p2, pa, pt;
    ExtractGuard(bool& a, bool& b, bool& c, bool& d)
        : s1(a), s2(b), ab(c), st(d), p1(a), p2(b), pa(c), pt(d) {
      s1 = false; s2 = false; ab = false; st = true;
    }
    ~ExtractGuard() { s1 = p1; s2 = p2; ab = pa; st = pt; }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_);
  reset_sequence();
  const int N = static_cast<int>(prompt.size());
  int pos = 0;
  while (pos < N - 1) {
    const int K = std::min(16, (N - 1) - pos);
    forward_batch_layers(prompt.data() + pos, pos, K, LogitsMode::None);
    pos += K;
  }
  ProbeCaptureState cap;
  cap.active = true;
  cap.capture_all_layers = true;
  cap.all_layers_h4.resize(total, 0.0f);
  probe_state_ = &cap;
  const int last_tok = prompt.back();
  forward_batch_layers(&last_tok, N - 1, 1, LogitsMode::None);
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  probe_state_ = nullptr;
  return cap.all_layers_h4;
}

TrajectoryResult DeepSeekV41Runtime::extract_trajectory(const std::vector<int>& prompt) {
  TrajectoryResult out;
  const auto& cfg = manifest_.config;
  const int T = static_cast<int>(prompt.size());
  const int L = cfg.n_layers;
  const int D = cfg.dim;
  out.tokens = T;
  out.layers = L;
  out.hidden = D;
  if (T <= 0) return out;

  struct ExtractGuard {
    bool& s1; bool& s2; bool& ab; bool& st;
    bool p1, p2, pa, pt;
    ExtractGuard(bool& a, bool& b, bool& c, bool& d)
        : s1(a), s2(b), ab(c), st(d), p1(a), p2(b), pa(c), pt(d) {
      s1 = false; s2 = false; ab = false; st = true;
    }
    ~ExtractGuard() { s1 = p1; s2 = p2; ab = pa; st = pt; }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_);

  out.layer_mix_bf16.resize(static_cast<std::size_t>(L) * T * D, 0);
  out.final_mix_bf16.resize(static_cast<std::size_t>(T) * D, 0);
  out.embed_bf16.resize(static_cast<std::size_t>(T) * D, 0);

  // Fill raw token embeddings directly from mmap'd embed.bin
  const std::uint16_t* emb = spine_.embed_bf16_ptr();
  if (emb) {
    for (int t = 0; t < T; ++t) {
      const int tid = std::clamp(prompt[t], 0, cfg.vocab_size - 1);
      std::memcpy(out.embed_bf16.data() + static_cast<std::size_t>(t) * D,
                  emb + static_cast<std::size_t>(tid) * D,
                  static_cast<std::size_t>(D) * sizeof(std::uint16_t));
    }
  }

  reset_sequence();
  ProbeCaptureState cap;
  cap.active = true;
  cap.capture_trajectory = true;
  cap.traj_total_tokens = T;
  cap.traj_out = &out;
  probe_state_ = &cap;

  int pos = 0;
  while (pos < T) {
    const int K = std::min(16, T - pos);
    cap.traj_tokens_offset = pos;
    forward_batch_layers(prompt.data() + pos, pos, K, LogitsMode::None);
    pos += K;
  }
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  probe_state_ = nullptr;
  return out;
}

std::vector<float> DeepSeekV41Runtime::extract_taps(
    const std::vector<int>& prompt,
    const std::vector<int>& blocks,
    TapPoolMode pool,
    bool fast_cache) {
  const auto& cfg = manifest_.config;
  const int L = cfg.n_layers;
  const int D = cfg.dim;
  if (blocks.empty()) return {};
  const std::size_t n_slots = blocks.size();
  if (prompt.empty()) return std::vector<float>(n_slots * static_cast<std::size_t>(D), 0.0f);

  std::vector<int> clamped(n_slots);
  int max_block = 0;
  for (std::size_t i = 0; i < n_slots; ++i) {
    clamped[i] = std::clamp(blocks[i], 0, L - 1);
    max_block = std::max(max_block, clamped[i]);
  }

  // Suspend ALL steering, ablation, and live ITAP taps so extracted directions are pure baseline!
  struct ExtractGuard {
    bool& s1; bool& s2; bool& ab; bool& st;
    bool p1, p2, pa, pt;
    ExtractGuard(bool& a, bool& b, bool& c, bool& d)
        : s1(a), s2(b), ab(c), st(d), p1(a), p2(b), pa(c), pt(d) {
      s1 = false; s2 = false; ab = false; st = true;
    }
    ~ExtractGuard() { s1 = p1; s2 = p2; ab = pa; st = pt; }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_);

  reset_sequence();
  const int N = static_cast<int>(prompt.size());
  ensure_kv_capacity(static_cast<std::size_t>(N + 4));

  std::vector<double> accum(n_slots * static_cast<std::size_t>(D), 0.0);
  ProbeCaptureState cap;
  cap.active = true;
  cap.stop_after_layer = max_block;
  cap.tap_blocks = &clamped;
  cap.tap_accum = &accum;
  probe_state_ = &cap;

  const bool skip_first_bos = (pool == TapPoolMode::MeanNoBos && N > 1);
  int pooled_count = 0;
  int pos = 0;
  while (pos < N) {
    const int K = std::min(16, N - pos);
    const bool is_last = (pos + K == N);
    if (pool == TapPoolMode::Last) {
      cap.tap_tok_start = is_last ? (K - 1) : K;
      cap.tap_tok_end = K;
    } else {
      cap.tap_tok_start = (skip_first_bos && pos == 0) ? 1 : 0;
      cap.tap_tok_end = K;
    }
    if (cap.tap_tok_end > cap.tap_tok_start) {
      pooled_count += (cap.tap_tok_end - cap.tap_tok_start);
    }
    forward_batch_layers(
        prompt.data() + pos, pos, K, LogitsMode::None,
        fast_cache ? L3BudgetMode::Decode : L3BudgetMode::Prefill);
    pos += K;
  }
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  probe_state_ = nullptr;

  std::vector<float> out(n_slots * static_cast<std::size_t>(D), 0.0f);
  const double inv = (pooled_count > 1) ? (1.0 / static_cast<double>(pooled_count)) : 1.0;
  for (std::size_t i = 0; i < accum.size(); ++i) {
    out[i] = static_cast<float>(accum[i] * inv);
  }
  return out;
}

std::vector<float> DeepSeekV41Runtime::extract_taps_layer_major(
    const std::vector<std::vector<int>>& prompts,
    const std::vector<int>& blocks,
    TapPoolMode pool,
    bool final_readout_last_layer,
    const std::function<void(double, const std::string&)>& progress_cb,
    const std::atomic<bool>* cancel) {
  const auto& cfg = manifest_.config;
  const int L = cfg.n_layers;
  const int D = cfg.dim;
  const int E = cfg.n_routed_experts;
  const int K_ACT = cfg.n_activated_experts;
  const std::size_t N_prompts = prompts.size();
  const std::size_t n_slots = blocks.size();
  if (N_prompts == 0 || n_slots == 0) return {};

  std::vector<int> clamped(n_slots);
  int max_block = 0;
  for (std::size_t i = 0; i < n_slots; ++i) {
    clamped[i] = std::clamp(blocks[i], 0, L - 1);
    max_block = std::max(max_block, clamped[i]);
  }

  std::vector<float> out(N_prompts * n_slots * static_cast<std::size_t>(D), 0.0f);

  // Separate prompts that fit in a single attention pass (1..kMaxBatch) from rare long outliers.
  std::vector<std::size_t> short_idx;
  std::vector<std::size_t> long_idx;
  short_idx.reserve(N_prompts);
  for (std::size_t i = 0; i < N_prompts; ++i) {
    const std::size_t sz = prompts[i].size();
    if (sz == 0) continue;
    if (sz <= static_cast<std::size_t>(kMaxBatch)) short_idx.push_back(i);
    else long_idx.push_back(i);
  }

  // Suspend steering, ablation, and live ITAP taps so extracted representations are pure baseline.
  struct ExtractGuard {
    bool& s1; bool& s2; bool& ab; bool& st;
    bool p1, p2, pa, pt;
    ExtractGuard(bool& a, bool& b, bool& c, bool& d)
        : s1(a), s2(b), ab(c), st(d), p1(a), p2(b), pa(c), pt(d) {
      s1 = false; s2 = false; ab = false; st = true;
    }
    ~ExtractGuard() { s1 = p1; s2 = p2; ab = pa; st = pt; }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_);

  // RAII holder for temporary GPU + pinned-host staging buffers and clean exit on error/cancel.
  struct StagingBuffers {
    DeepSeekV41Runtime* rt = nullptr;
    int main_dev = 0;
    std::uint16_t* d_stage_bf16 = nullptr;    // [kMaxBatch, 4, D]
    std::uint16_t* d_stage_x_bf16 = nullptr;  // [kMaxBatch, D]
    std::uint16_t* h_stage_bf16 = nullptr;    // [kMaxBatch, 4, D] pinned
    std::uint16_t* h_stage_x_bf16 = nullptr;  // [kMaxBatch, D] pinned
    float* h_stage_f32 = nullptr;             // [kMaxBatch, D] pinned
    void* d_remote_blob = nullptr;
    void* h_remote_blob = nullptr;
    std::size_t remote_blob_cap = 0;

    ~StagingBuffers() {
      if (rt && rt->cache_) {
        try { rt->cache_->wait_prefetch_l2(); } catch (...) {}
      }
      cudaSetDevice(main_dev);
      if (d_stage_bf16) cudaFree(d_stage_bf16);
      if (d_stage_x_bf16) cudaFree(d_stage_x_bf16);
      if (d_remote_blob) cudaFree(d_remote_blob);
      if (h_stage_bf16) cudaFreeHost(h_stage_bf16);
      if (h_stage_x_bf16) cudaFreeHost(h_stage_x_bf16);
      if (h_stage_f32) cudaFreeHost(h_stage_f32);
      if (h_remote_blob) cudaFreeHost(h_remote_blob);
      if (rt) {
        try { rt->reset_sequence(); } catch (...) {}
      }
    }

    void ensure_remote_blob(std::size_t bytes) {
      if (bytes <= remote_blob_cap) return;
      cudaSetDevice(main_dev);
      if (d_remote_blob) { cudaFree(d_remote_blob); d_remote_blob = nullptr; }
      if (h_remote_blob) { cudaFreeHost(h_remote_blob); h_remote_blob = nullptr; }
      remote_blob_cap = (bytes + 4095ULL) & ~4095ULL;
      WHALORD_CUDA_CHECK(cudaMalloc(&d_remote_blob, remote_blob_cap));
      WHALORD_CUDA_CHECK(cudaHostAlloc(&h_remote_blob, remote_blob_cap, cudaHostAllocPortable));
    }
  };

  if (!short_idx.empty()) {
    WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    reset_sequence();
    ensure_kv_capacity(static_cast<std::size_t>(kMaxBatch + 16));

    StagingBuffers stg;
    stg.rt = this;
    stg.main_dev = opts_.device_id;
    const std::size_t h4_elems_max = static_cast<std::size_t>(kMaxBatch) * 4ULL * static_cast<std::size_t>(D);
    const std::size_t x_elems_max = static_cast<std::size_t>(kMaxBatch) * static_cast<std::size_t>(D);
    WHALORD_CUDA_CHECK(cudaMalloc(&stg.d_stage_bf16, h4_elems_max * sizeof(std::uint16_t)));
    WHALORD_CUDA_CHECK(cudaMalloc(&stg.d_stage_x_bf16, x_elems_max * sizeof(std::uint16_t)));
    WHALORD_CUDA_CHECK(cudaHostAlloc(&stg.h_stage_bf16, h4_elems_max * sizeof(std::uint16_t), cudaHostAllocDefault));
    WHALORD_CUDA_CHECK(cudaHostAlloc(&stg.h_stage_x_bf16, x_elems_max * sizeof(std::uint16_t), cudaHostAllocDefault));
    WHALORD_CUDA_CHECK(cudaHostAlloc(&stg.h_stage_f32, x_elems_max * sizeof(float), cudaHostAllocDefault));

    // Dynamically size super-batch to stay well inside available host RAM (zero swap / OOM).
    // Per token: h_states_bf16 (4*D*2) + h_x_norm_bf16 (D*2) + h_sub_out_f32 (D*4) + ~2 KiB metadata.
    const std::size_t bytes_per_tok = static_cast<std::size_t>(D) * 14ULL + 2048ULL;
    const std::size_t avail = read_host_mem_available_bytes();
    const std::size_t ram_budget = std::clamp<std::size_t>(
        (avail * 45ULL) / 100ULL, 512ULL << 20, 8ULL << 30);
    const std::size_t max_sb_tokens = std::clamp<std::size_t>(
        ram_budget / std::max<std::size_t>(1ULL, bytes_per_tok), 4096ULL, 114688ULL);

    // Partition short_idx into super-batches <= max_sb_tokens.
    std::vector<std::pair<std::size_t, std::size_t>> super_batches;
    {
      std::size_t s0 = 0;
      while (s0 < short_idx.size()) {
        std::size_t s1 = s0;
        std::size_t toks = 0;
        while (s1 < short_idx.size()) {
          const std::size_t tlen = prompts[short_idx[s1]].size();
          if (s1 > s0 && toks + tlen > max_sb_tokens) break;
          toks += tlen;
          ++s1;
        }
        super_batches.emplace_back(s0, s1);
        s0 = s1;
      }
    }

    const int num_sb = static_cast<int>(super_batches.size());
    const int layers_to_run = max_block + 1;
    const float* cb4 = spine_.rtr_codebooks().cb_rtr4;
    const std::uint16_t* emb_bf16 = spine_.embed_bf16_ptr();
    const auto& tmap = spine_.engram_hash().token_map;

    std::cerr << "[whalord-extract] Layer-major batched extraction: " << short_idx.size()
              << " prompts across " << num_sb << " super-batch(es) (max_sb_tokens=" << max_sb_tokens
              << ", layers=0.." << max_block << ")\n";

    for (int sbi = 0; sbi < num_sb; ++sbi) {
      if (cancel && cancel->load()) throw std::runtime_error("Extraction cancelled");
      const std::size_t sb_begin = super_batches[sbi].first;
      const std::size_t sb_end = super_batches[sbi].second;
      const std::size_t P_sb = sb_end - sb_begin;

      std::vector<std::size_t> p_off(P_sb);
      std::vector<int> p_len(P_sb);
      std::size_t T_sb = 0;
      for (std::size_t p = 0; p < P_sb; ++p) {
        p_off[p] = T_sb;
        p_len[p] = static_cast<int>(prompts[short_idx[sb_begin + p]].size());
        T_sb += static_cast<std::size_t>(p_len[p]);
      }

      std::vector<std::uint32_t> tok_prompt(T_sb);
      std::vector<std::uint16_t> tok_pos_in_p(T_sb);
      std::vector<std::vector<std::int32_t>> engram_hist(P_sb);

      // Compact host buffers for this super-batch.
      std::vector<std::uint16_t> h_states_bf16(T_sb * 4ULL * static_cast<std::size_t>(D), 0);
      std::vector<std::uint16_t> h_x_norm_bf16(T_sb * static_cast<std::size_t>(D), 0);
      std::vector<float> h_sub_out_f32(T_sb * static_cast<std::size_t>(D), 0.0f);
      std::vector<float> h_pre_mix(T_sb * 4ULL, 0.0f);
      std::vector<float> h_next_pre_mix(T_sb * 4ULL, 0.0f);
      std::vector<float> h_post_mix(T_sb * 4ULL, 0.0f);
      std::vector<float> h_comb_mix(T_sb * 16ULL, 0.0f);

      // Per-prompt FP64 tap accumulators [P_sb, n_slots, D] + pooled token counts.
      std::vector<double> tap_accum(P_sb * n_slots * static_cast<std::size_t>(D), 0.0);
      std::vector<int> p_tok_start(P_sb, 0);
      std::vector<int> p_tok_end(P_sb, 0);
      std::vector<int> p_pool_cnt(P_sb, 1);

      for (std::size_t p = 0; p < P_sb; ++p) {
        const auto& ids = prompts[short_idx[sb_begin + p]];
        const int Tp = p_len[p];
        engram_hist[p].resize(static_cast<std::size_t>(Tp), 0);
        if (pool == TapPoolMode::Last) {
          p_tok_start[p] = Tp - 1;
          p_tok_end[p] = Tp;
        } else if (pool == TapPoolMode::MeanNoBos && Tp > 1) {
          p_tok_start[p] = 1;
          p_tok_end[p] = Tp;
        } else {
          p_tok_start[p] = 0;
          p_tok_end[p] = Tp;
        }
        p_pool_cnt[p] = std::max(1, p_tok_end[p] - p_tok_start[p]);

        for (int t = 0; t < Tp; ++t) {
          const std::size_t gt = p_off[p] + static_cast<std::size_t>(t);
          tok_prompt[gt] = static_cast<std::uint32_t>(p);
          tok_pos_in_p[gt] = static_cast<std::uint16_t>(t);
          const int tid = ids[static_cast<std::size_t>(t)];
          engram_hist[p][static_cast<std::size_t>(t)] =
              (tid >= 0 && static_cast<std::size_t>(tid) < tmap.size()) ? tmap[tid] : 0;
          h_pre_mix[gt * 4ULL] = 1.0f;

          if (emb_bf16 && tid >= 0 && tid < cfg.vocab_size) {
            const std::uint16_t* src_row = emb_bf16 + static_cast<std::size_t>(tid) * static_cast<std::size_t>(D);
            std::uint16_t* dst4 = h_states_bf16.data() + gt * 4ULL * static_cast<std::size_t>(D);
            for (int s = 0; s < 4; ++s) {
              std::memcpy(dst4 + static_cast<std::size_t>(s) * static_cast<std::size_t>(D),
                          src_row, static_cast<std::size_t>(D) * sizeof(std::uint16_t));
            }
          }
        }
      }

      // Cross-layer compressed KV storage (only the active kv_source slot is live at a time: ~20 MB!).
      active_comp_kv_slot_ = -1;
      int comp_ratio_active = 0;
      std::vector<std::size_t> comp_off(P_sb, 0);
      std::vector<std::int8_t> h_comp_kv_i8;
      std::vector<float> h_comp_kv_sc;

      // Per-expert routed token buckets reused across all layers.
      std::vector<std::vector<std::pair<int, float>>> expert_buckets(static_cast<std::size_t>(E));
      const std::size_t est_per_e = std::max<std::size_t>(16ULL, (T_sb * static_cast<std::size_t>(K_ACT)) / std::max(1, E) + 32ULL);
      for (auto& b : expert_buckets) b.reserve(est_per_e);

      const auto t_sb0 = Clock::now();
      for (int lid = 0; lid <= max_block; ++lid) {
        if (cancel && cancel->load()) throw std::runtime_error("Extraction cancelled");
        const auto& lw = spine_.layers[lid];

        // ── Phase 0: Batched Engram injection (Layers 1 and 14 only) ────────────────────────────
        if (lw.has_engram && engram_store_.is_open()) {
          const int eidx = lw.engram_layer_idx;
          const std::size_t w_stride = static_cast<std::size_t>(kMaxBatch) * 24ULL * 128ULL;
          const std::size_t s_stride = static_cast<std::size_t>(kMaxBatch) * 24ULL * 8ULL;
          std::uint8_t* hw = h_engram_w_ + static_cast<std::size_t>(eidx) * w_stride;
          std::uint8_t* hs = h_engram_s_ + static_cast<std::size_t>(eidx) * s_stride;
          std::vector<std::uint64_t> row_ids(static_cast<std::size_t>(kMaxBatch) * 24ULL);

          for (std::size_t t0 = 0; t0 < T_sb; t0 += static_cast<std::size_t>(kMaxBatch)) {
            const int K = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(kMaxBatch), T_sb - t0));
            for (int b = 0; b < K; ++b) {
              const std::size_t gt = t0 + static_cast<std::size_t>(b);
              const std::uint32_t pi = tok_prompt[gt];
              spine_.engram_hash().hash_position(
                  eidx, engram_hist[pi].data(), static_cast<std::size_t>(tok_pos_in_p[gt]),
                  row_ids.data() + static_cast<std::size_t>(b) * 24ULL);
            }
            engram_store_.fetch_batch_rows(eidx, row_ids.data(), K, hw, hs);

            const std::size_t n_h4 = static_cast<std::size_t>(K) * 4ULL * static_cast<std::size_t>(D);
            std::memcpy(stg.h_stage_bf16,
                        h_states_bf16.data() + t0 * 4ULL * static_cast<std::size_t>(D),
                        n_h4 * sizeof(std::uint16_t));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                stg.d_stage_bf16, stg.h_stage_bf16, n_h4 * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice, compute_stream_));
            cast_bf16_to_f32_kernel<<<static_cast<unsigned int>((n_h4 + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
                stg.d_stage_bf16, d_h_, n_h4);

            WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_engram_w_, hw, static_cast<std::size_t>(K) * 24ULL * 128ULL, cudaMemcpyHostToDevice, compute_stream_));
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_engram_s_, hs, static_cast<std::size_t>(K) * 24ULL * 8ULL, cudaMemcpyHostToDevice, compute_stream_));
            kernels::launch_engram_fp4_dequant_f32(d_engram_w_, d_engram_s_, d_engram_f32_, K * 24, compute_stream_);
            if (K >= 8 && tc_ws_.cublas_handle != nullptr &&
                lw.engram_wkv.M == 5 * D &&
                static_cast<std::size_t>(lw.engram_wkv.M) <=
                    static_cast<std::size_t>(cfg.n_heads) * static_cast<std::size_t>(cfg.head_dim)) {
              kernels::launch_fp8_block32_gemm_tc(
                  lw.engram_wkv.weight, lw.engram_wkv.scale, tc_ws_,
                  d_engram_f32_, d_attn_o_, K, lw.engram_wkv.M, lw.engram_wkv.K, compute_stream_);
              kernels::launch_engram_gate_add_batch_f32(
                  d_h_, d_attn_o_, lw.engram_wkv.M,
                  lw.engram_q_weight, lw.engram_k_weight, K, D,
                  static_cast<float>(cfg.norm_eps), 1e-6f, compute_stream_);
            } else {
              for (int b = 0; b < K; ++b) {
                kernels::launch_fp8_block32_gemv_f32(
                    lw.engram_wkv.weight, lw.engram_wkv.scale,
                    d_engram_f32_ + static_cast<std::size_t>(b) * 24ULL * 256ULL,
                    d_engram_kv_, lw.engram_wkv.M, lw.engram_wkv.K, compute_stream_);
                kernels::launch_engram_gate_add_f32(
                    d_h_ + static_cast<std::size_t>(b) * 4ULL * static_cast<std::size_t>(D),
                    d_engram_kv_, lw.engram_q_weight, lw.engram_k_weight, D,
                    static_cast<float>(cfg.norm_eps), 1e-6f, compute_stream_);
              }
            }
            cast_f32_to_bf16_kernel<<<static_cast<unsigned int>((n_h4 + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
                d_h_, stg.d_stage_bf16, n_h4);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                stg.h_stage_bf16, stg.d_stage_bf16, n_h4 * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            std::memcpy(h_states_bf16.data() + t0 * 4ULL * static_cast<std::size_t>(D),
                        stg.h_stage_bf16, n_h4 * sizeof(std::uint16_t));
          }
        }

        // ── Phase 1: Per-Prompt Attention + HC + FFN Norm + Shared Expert + Exact Router ────────
        if (lw.compress_ratio == 0) {
          active_comp_kv_slot_ = -1;
          comp_ratio_active = 0;
        } else if (lw.has_compressor) {
          const int kvs = kv_source_slot(cfg, lid);
          active_comp_kv_slot_ = kvs;
          comp_ratio_active = lw.compress_ratio;
          std::size_t total_comp_rows = 0;
          for (std::size_t p = 0; p < P_sb; ++p) {
            comp_off[p] = total_comp_rows;
            total_comp_rows += static_cast<std::size_t>(p_len[p] / std::max(1, comp_ratio_active));
          }
          h_comp_kv_i8.resize(total_comp_rows * static_cast<std::size_t>(cfg.head_dim));
          h_comp_kv_sc.resize(total_comp_rows);
        }

        for (auto& b : expert_buckets) b.clear();

        for (std::size_t p = 0; p < P_sb; ++p) {
          const int K = p_len[p];
          const std::size_t t_base = p_off[p];
          const std::size_t n_h4 = static_cast<std::size_t>(K) * 4ULL * static_cast<std::size_t>(D);
          const std::size_t n_x = static_cast<std::size_t>(K) * static_cast<std::size_t>(D);

          std::memcpy(stg.h_stage_bf16,
                      h_states_bf16.data() + t_base * 4ULL * static_cast<std::size_t>(D),
                      n_h4 * sizeof(std::uint16_t));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              stg.d_stage_bf16, stg.h_stage_bf16, n_h4 * sizeof(std::uint16_t),
              cudaMemcpyHostToDevice, compute_stream_));
          cast_bf16_to_f32_kernel<<<static_cast<unsigned int>((n_h4 + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
              stg.d_stage_bf16, d_h_, n_h4);
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_pre_mix_, h_pre_mix.data() + t_base * 4ULL,
              static_cast<std::size_t>(K) * 4ULL * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));

          // Restore prompt p's compressed KV rows when this layer attends to an earlier compressor.
          if (lw.compress_ratio > 0 && !lw.has_compressor && active_comp_kv_slot_ >= 0) {
            const int n_prod = K / std::max(1, comp_ratio_active);
            if (n_prod > 0) {
              std::int8_t* dst_i8 = kv_sidecar_active_ ? d_short_comp_kv_main_[active_comp_kv_slot_]
                                                       : d_compress_kv_[active_comp_kv_slot_];
              float* dst_sc = kv_sidecar_active_ ? d_short_comp_kv_sc_main_[active_comp_kv_slot_]
                                                 : d_compress_kv_sc_[active_comp_kv_slot_];
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  dst_i8,
                  h_comp_kv_i8.data() + comp_off[p] * static_cast<std::size_t>(cfg.head_dim),
                  static_cast<std::size_t>(n_prod) * static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t),
                  cudaMemcpyHostToDevice, compute_stream_));
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  dst_sc,
                  h_comp_kv_sc.data() + comp_off[p],
                  static_cast<std::size_t>(n_prod) * sizeof(float),
                  cudaMemcpyHostToDevice, compute_stream_));
            }
            for (int b = 0; b < K; ++b) {
              active_comp_topk_len_[b] = std::min((b + 1) / lw.compress_ratio, cfg.index_topk);
            }
          }

          // Attention sub-block
          kernels::launch_hc_mixes_and_sinkhorn_f32(
              d_h_, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
              d_next_pre_mix_, d_post_mix_, d_comb_mix_, K, D,
              cfg.hc_sinkhorn_iters, cfg.hc_eps, static_cast<float>(cfg.norm_eps), compute_stream_);
          kernels::launch_hc_pre_f32(d_h_, d_pre_mix_, d_x_, K, D, compute_stream_);
          kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.attn_norm, d_x_norm_, K, D, static_cast<float>(cfg.norm_eps), compute_stream_);
          kernels::launch_paley_rht_in(d_x_norm_, spine_.sign_5120, spine_.paley_5120, d_x_rot_5120_, K, D, 1.0f, compute_stream_);
          run_attention_batch(lid, /*start_pos=*/0, K, /*skip_sidecar_kv_mirror=*/true);

          if (lw.has_compressor && active_comp_kv_slot_ >= 0) {
            const int n_prod = K / std::max(1, comp_ratio_active);
            if (n_prod > 0) {
              const std::int8_t* src_i8 = kv_sidecar_active_ ? d_short_comp_kv_main_[active_comp_kv_slot_]
                                                             : d_compress_kv_[active_comp_kv_slot_];
              const float* src_sc = kv_sidecar_active_ ? d_short_comp_kv_sc_main_[active_comp_kv_slot_]
                                                       : d_compress_kv_sc_[active_comp_kv_slot_];
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  h_comp_kv_i8.data() + comp_off[p] * static_cast<std::size_t>(cfg.head_dim),
                  src_i8,
                  static_cast<std::size_t>(n_prod) * static_cast<std::size_t>(cfg.head_dim) * sizeof(std::int8_t),
                  cudaMemcpyDeviceToHost, compute_stream_));
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                  h_comp_kv_sc.data() + comp_off[p],
                  src_sc,
                  static_cast<std::size_t>(n_prod) * sizeof(float),
                  cudaMemcpyDeviceToHost, compute_stream_));
            }
          }

          kernels::launch_hc_post_f32(d_sub_out_, d_h_, d_post_mix_, d_comb_mix_, d_h_res_, K, D, compute_stream_);

          // Pre-MoE HC + FFN Norm + Exact Router + Shared Expert (while d_h_res_ is hot in VRAM!)
          kernels::launch_hc_mixes_and_sinkhorn_f32(
              d_h_res_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
              d_pre_mix_, d_post_mix_, d_comb_mix_, K, D,
              cfg.hc_sinkhorn_iters, cfg.hc_eps, static_cast<float>(cfg.norm_eps), compute_stream_);
          kernels::launch_hc_pre_f32(d_h_res_, d_next_pre_mix_, d_x_, K, D, compute_stream_);
          kernels::launch_rmsnorm_bf16w_f32(d_x_, lw.ffn_norm, d_x_norm_, K, D, static_cast<float>(cfg.norm_eps), compute_stream_);
          kernels::launch_paley_rht_in(d_x_norm_, spine_.sign_5120, spine_.paley_5120, d_x_rot_5120_, K, D, 1.0f, compute_stream_);

          // Exact stock router (zero sticky bias / zero L3 dropping).
          kernels::launch_deepseek_router_bf16w_f32(
              d_x_norm_, lw.gate_weight, lw.gate_bias, nullptr,
              d_topk_idx_, d_topk_w_, K, D, E, K_ACT,
              cfg.gate_temp, cfg.route_scale, cfg.norm_topk_prob, 0.0f, compute_stream_,
              0.0f, -1, 0.62f);

          // Shared expert -> d_sub_out_
          if (K >= 6 && tc_ws_.cublas_handle != nullptr) {
            kernels::launch_shared_expert_ffn_tc(
                lw.shared_w1.codes, lw.shared_w1.scales,
                lw.shared_w3.codes, lw.shared_w3.scales,
                lw.shared_w2.codes, lw.shared_w2.scales,
                spine_.rtr_codebooks(), tc_ws_,
                d_x_rot_5120_, d_sub_out_, K, D, cfg.moe_inter_dim, cfg.swiglu_limit, compute_stream_);
          } else {
            for (int b0 = 0; b0 < K; b0 += 6) {
              const int tb = std::min(6, K - b0);
              kernels::RtrBatchSlice6 sl_up, sl_dn;
              sl_up.count = tb;
              sl_dn.count = tb;
              for (int b = 0; b < tb; ++b) {
                sl_up.in_idx[b] = b0 + b;
                sl_up.out_idx[b] = b;
                sl_up.rw[b] = 1.0f;
                sl_dn.in_idx[b] = b;
                sl_dn.out_idx[b] = b0 + b;
              }
              kernels::launch_rtr_gate_up_swiglu_slice_f32(
                  WeightRate::RTR4, lw.shared_w1.codes, lw.shared_w1.scales, lw.shared_w3.codes, lw.shared_w3.scales,
                  cb4, d_x_rot_5120_, moe_ws_.act_buf, cfg.moe_inter_dim, D, cfg.swiglu_limit, sl_up, compute_stream_);
              kernels::launch_paley_rht_in(
                  moe_ws_.act_buf, spine_.sign_2304, spine_.paley_2304, moe_ws_.act_rot_buf, tb, cfg.moe_inter_dim, 1.0f, compute_stream_);
              kernels::launch_rtr_gemm_slice_f32<false>(
                  WeightRate::RTR4, lw.shared_w2.codes, lw.shared_w2.scales, cb4, moe_ws_.act_rot_buf,
                  d_sub_out_, D, cfg.moe_inter_dim, sl_dn, compute_stream_);
            }
          }

          // Cast & D2H post-attn h, normalized MoE input, shared expert output, HC mixes, and router decisions.
          cast_f32_to_bf16_kernel<<<static_cast<unsigned int>((n_h4 + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
              d_h_res_, stg.d_stage_bf16, n_h4);
          cast_f32_to_bf16_kernel<<<static_cast<unsigned int>((n_x + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
              d_x_norm_, stg.d_stage_x_bf16, n_x);
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.h_stage_bf16, stg.d_stage_bf16, n_h4 * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.h_stage_x_bf16, stg.d_stage_x_bf16, n_x * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.h_stage_f32, d_sub_out_, n_x * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_next_pre_mix.data() + t_base * 4ULL, d_pre_mix_, static_cast<std::size_t>(K) * 4ULL * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_post_mix.data() + t_base * 4ULL, d_post_mix_, static_cast<std::size_t>(K) * 4ULL * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_comb_mix.data() + t_base * 16ULL, d_comb_mix_, static_cast<std::size_t>(K) * 16ULL * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_topk_idx_, d_topk_idx_, static_cast<std::size_t>(K * K_ACT) * sizeof(int), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(h_topk_w_, d_topk_w_, static_cast<std::size_t>(K * K_ACT) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
          WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

          std::memcpy(h_states_bf16.data() + t_base * 4ULL * static_cast<std::size_t>(D), stg.h_stage_bf16, n_h4 * sizeof(std::uint16_t));
          std::memcpy(h_x_norm_bf16.data() + t_base * static_cast<std::size_t>(D), stg.h_stage_x_bf16, n_x * sizeof(std::uint16_t));
          std::memcpy(h_sub_out_f32.data() + t_base * static_cast<std::size_t>(D), stg.h_stage_f32, n_x * sizeof(float));

          for (int b = 0; b < K; ++b) {
            const int gtok = static_cast<int>(t_base + static_cast<std::size_t>(b));
            for (int k = 0; k < K_ACT; ++k) {
              const int eid = h_topk_idx_[b * K_ACT + k];
              const float rw = h_topk_w_[b * K_ACT + k];
              if (eid >= 0 && eid < E && rw != 0.0f) {
                expert_buckets[static_cast<std::size_t>(eid)].emplace_back(gtok, rw);
              }
            }
          }
        }

        // ── Phase 2: Layer-Major Batched Routed MoE (Each Active Expert Streamed ONCE!) ─────────
        cache_->fill_layer_residency_mask(lid, h_resident_, /*include_l2=*/true, /*include_remote_l1=*/false);
        std::vector<int> active_e;
        active_e.reserve(static_cast<std::size_t>(E));
        for (int e = 0; e < E; ++e) {
          if (!expert_buckets[static_cast<std::size_t>(e)].empty()) active_e.push_back(e);
        }
        // Cache-optimal order: Tier 2 (L1) -> Tier 1 (L2) -> Tier 0 (L3 NVMe in sequential file offset order).
        std::sort(active_e.begin(), active_e.end(), [&](int a, int b) {
          const std::uint8_t ta = h_resident_[a];
          const std::uint8_t tb = h_resident_[b];
          if (ta != tb) return ta > tb;
          if (ta == 0) {
            const auto& ea = manifest_.expert(lid, a);
            const auto& eb = manifest_.expert(lid, b);
            if (ea.file_id != eb.file_id) return ea.file_id < eb.file_id;
            return ea.byte_offset < eb.byte_offset;
          }
          return a < b;
        });

        auto run_expert_on_tokens = [&](WeightRate rate, const void* dev_ptr,
                                        const std::vector<std::pair<int, float>>& uses) {
          constexpr int kTokChunk = 128;
          int toks[kTokChunk];
          float rws[kTokChunk];
          const bool need_rht = is_rtr_rate(rate);
          for (std::size_t off = 0; off < uses.size(); off += static_cast<std::size_t>(kTokChunk)) {
            const int cnt = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(kTokChunk), uses.size() - off));
            for (int i = 0; i < cnt; ++i) {
              const int gtok = uses[off + static_cast<std::size_t>(i)].first;
              std::memcpy(stg.h_stage_x_bf16 + static_cast<std::size_t>(i) * static_cast<std::size_t>(D),
                          h_x_norm_bf16.data() + static_cast<std::size_t>(gtok) * static_cast<std::size_t>(D),
                          static_cast<std::size_t>(D) * sizeof(std::uint16_t));
              toks[i] = i;
              rws[i] = uses[off + static_cast<std::size_t>(i)].second;
            }
            const std::size_t n_x = static_cast<std::size_t>(cnt) * static_cast<std::size_t>(D);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                stg.d_stage_x_bf16, stg.h_stage_x_bf16, n_x * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice, compute_stream_));
            cast_bf16_to_f32_kernel<<<static_cast<unsigned int>((n_x + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
                stg.d_stage_x_bf16, d_x_norm_, n_x);
            if (need_rht) {
              kernels::launch_paley_rht_in(
                  d_x_norm_, spine_.sign_5120, spine_.paley_5120, d_x_rot_5120_, cnt, D, 1.0f, compute_stream_);
            }
            WHALORD_CUDA_CHECK(cudaMemsetAsync(d_sub_out_, 0, n_x * sizeof(float), compute_stream_));

            if (cnt == 1) {
              kernels::launch_hybrid_expert_ffn_decode(
                  rate, dev_ptr, d_x_norm_, d_x_rot_5120_,
                  spine_.rtr_codebooks(), moe_ws_, d_sub_out_,
                  D, cfg.moe_inter_dim, rws[0], cfg.swiglu_limit, compute_stream_);
            } else if (cnt >= 6 && tc_ws_.cublas_handle != nullptr) {
              kernels::launch_hybrid_expert_ffn_tc(
                  rate, dev_ptr, d_x_norm_, d_x_rot_5120_,
                  spine_.rtr_codebooks(), tc_ws_, d_sub_out_,
                  D, cfg.moe_inter_dim, toks, rws, cnt, cfg.swiglu_limit, compute_stream_);
            } else {
              kernels::launch_hybrid_expert_ffn_batch(
                  rate, dev_ptr, d_x_norm_, d_x_rot_5120_,
                  spine_.rtr_codebooks(), moe_ws_, d_sub_out_,
                  D, cfg.moe_inter_dim, toks, rws, cnt, cfg.swiglu_limit, compute_stream_);
            }

            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                stg.h_stage_f32, d_sub_out_, n_x * sizeof(float),
                cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

            for (int i = 0; i < cnt; ++i) {
              const int gtok = uses[off + static_cast<std::size_t>(i)].first;
              float* __restrict__ dst = h_sub_out_f32.data() + static_cast<std::size_t>(gtok) * static_cast<std::size_t>(D);
              const float* __restrict__ src = stg.h_stage_f32 + static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
              for (int d = 0; d < D; ++d) dst[d] += src[d];
            }
          }
        };

        constexpr std::size_t kSlice = 16;
        const bool can_prefetch_next = (cache_->stats().l2_ram_slots >= 256);
        for (std::size_t s0 = 0; s0 < active_e.size(); s0 += kSlice) {
          if (cancel && cancel->load()) throw std::runtime_error("Extraction cancelled");
          if (s0 > 0) {
            WHALORD_CUDA_CHECK(cudaEventRecord(staging_free_ev_, compute_stream_));
            WHALORD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, staging_free_ev_, 0));
          }
          const std::size_t s1 = std::min(s0 + kSlice, active_e.size());
          std::vector<std::pair<int, int>> slice_ids;
          slice_ids.reserve(s1 - s0);
          for (std::size_t i = s0; i < s1; ++i) slice_ids.emplace_back(lid, active_e[i]);

          cache_->begin_acquire_batch(slice_ids, acquire_plan_, copy_stream_, nullptr, /*allow_remote_l1=*/false);

          // Immediately execute L1-resident experts on primary GPU while L2 DMAs / NVMe reads prepare!
          for (std::size_t lu : acquire_plan_.hit_indices) {
            const auto& h = acquire_plan_.handles[lu];
            run_expert_on_tokens(h.rate, h.device_ptr, expert_buckets[static_cast<std::size_t>(slice_ids[lu].second)]);
          }

          cache_->finish_acquire_batch(acquire_plan_, copy_stream_, nullptr);

          // Overlap async NVMe prefetch of NEXT slice with GPU Tensor Core GEMMs on current slice!
          if (can_prefetch_next && s1 < active_e.size()) {
            const std::size_t n1 = std::min(s1 + kSlice, active_e.size());
            std::vector<std::pair<int, int>> next_ids;
            next_ids.reserve(n1 - s1);
            for (std::size_t i = s1; i < n1; ++i) next_ids.emplace_back(lid, active_e[i]);
            cache_->start_prefetch_l2_async(next_ids);
          }

          if (acquire_plan_.any_h2d_queued) {
            WHALORD_CUDA_CHECK(cudaEventRecord(copy_done_ev_, copy_stream_));
            WHALORD_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, copy_done_ev_, 0));
          }
          for (std::size_t lu : acquire_plan_.miss_indices) {
            const auto& h = acquire_plan_.handles[lu];
            run_expert_on_tokens(h.rate, h.device_ptr, expert_buckets[static_cast<std::size_t>(slice_ids[lu].second)]);
          }

          // Tier 1B fallback (only if an expert aged out of L2 while still sitting on sidecar GPU):
          // bounce blob once to primary GPU so all tokens still execute on primary GPU Tensor Cores!
          if (!acquire_plan_.remote_hit_indices.empty() && side_l1_active_) {
            for (std::size_t lu : acquire_plan_.remote_hit_indices) {
              const auto& h = acquire_plan_.handles[lu];
              stg.ensure_remote_blob(h.byte_size);
              WHALORD_CUDA_CHECK(cudaSetDevice(side_l1_dev_));
              WHALORD_CUDA_CHECK(cudaMemcpy(stg.h_remote_blob, h.device_ptr, h.byte_size, cudaMemcpyDeviceToHost));
              WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
              WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.d_remote_blob, stg.h_remote_blob, h.byte_size,
                                                 cudaMemcpyHostToDevice, compute_stream_));
              run_expert_on_tokens(h.rate, stg.d_remote_blob,
                                   expert_buckets[static_cast<std::size_t>(slice_ids[lu].second)]);
            }
          }
        }
        if (can_prefetch_next) cache_->wait_prefetch_l2();

        // ── Phase 3: Post-MoE HC Residual Combine + Optional Tap Capture ────────────────────────
        bool need_layer_mix_tap = false;
        bool need_final_tap = false;
        for (std::size_t si = 0; si < n_slots; ++si) {
          if (clamped[si] != lid) continue;
          if (lid == L - 1 && final_readout_last_layer) need_final_tap = true;
          else need_layer_mix_tap = true;
        }

        for (std::size_t t0 = 0; t0 < T_sb; t0 += static_cast<std::size_t>(kMaxBatch)) {
          const int K = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(kMaxBatch), T_sb - t0));
          const std::size_t n_h4 = static_cast<std::size_t>(K) * 4ULL * static_cast<std::size_t>(D);
          const std::size_t n_x = static_cast<std::size_t>(K) * static_cast<std::size_t>(D);

          std::memcpy(stg.h_stage_bf16,
                      h_states_bf16.data() + t0 * 4ULL * static_cast<std::size_t>(D),
                      n_h4 * sizeof(std::uint16_t));
          std::memcpy(stg.h_stage_f32,
                      h_sub_out_f32.data() + t0 * static_cast<std::size_t>(D),
                      n_x * sizeof(float));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.d_stage_bf16, stg.h_stage_bf16, n_h4 * sizeof(std::uint16_t), cudaMemcpyHostToDevice, compute_stream_));
          cast_bf16_to_f32_kernel<<<static_cast<unsigned int>((n_h4 + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
              stg.d_stage_bf16, d_h_, n_h4);
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_sub_out_, stg.h_stage_f32, n_x * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_post_mix_, h_post_mix.data() + t0 * 4ULL, static_cast<std::size_t>(K) * 4ULL * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(d_comb_mix_, h_comb_mix.data() + t0 * 16ULL, static_cast<std::size_t>(K) * 16ULL * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));

          kernels::launch_hc_post_f32(d_sub_out_, d_h_, d_post_mix_, d_comb_mix_, d_h_res_, K, D, compute_stream_);

          if (lid < max_block) {
            cast_f32_to_bf16_kernel<<<static_cast<unsigned int>((n_h4 + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
                d_h_res_, stg.d_stage_bf16, n_h4);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.h_stage_bf16, stg.d_stage_bf16, n_h4 * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, compute_stream_));
          }
          if (need_layer_mix_tap) {
            mean_4_streams_to_f32_kernel<<<dim3((D + 255) / 256, K), 256, 0, compute_stream_>>>(
                d_h_res_, d_x_, K, D);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.h_stage_f32, d_x_, n_x * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
          }
          WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

          if (lid < max_block) {
            std::memcpy(h_states_bf16.data() + t0 * 4ULL * static_cast<std::size_t>(D),
                        stg.h_stage_bf16, n_h4 * sizeof(std::uint16_t));
          }
          if (need_layer_mix_tap) {
            for (int b = 0; b < K; ++b) {
              const std::size_t gt = t0 + static_cast<std::size_t>(b);
              const std::size_t pi = tok_prompt[gt];
              const int pos = tok_pos_in_p[gt];
              if (pos < p_tok_start[pi] || pos >= p_tok_end[pi]) continue;
              const float* row = stg.h_stage_f32 + static_cast<std::size_t>(b) * static_cast<std::size_t>(D);
              for (std::size_t si = 0; si < n_slots; ++si) {
                if (clamped[si] != lid || (lid == L - 1 && final_readout_last_layer)) continue;
                double* dst = tap_accum.data() + (pi * n_slots + si) * static_cast<std::size_t>(D);
                for (int d = 0; d < D; ++d) {
                  if (std::isfinite(row[d])) dst[d] += static_cast<double>(row[d]);
                }
              }
            }
          }
          if (need_final_tap) {
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(
                d_pre_mix_, h_next_pre_mix.data() + t0 * 4ULL,
                static_cast<std::size_t>(K) * 4ULL * sizeof(float),
                cudaMemcpyHostToDevice, compute_stream_));
            kernels::launch_hc_pre_f32(d_h_res_, d_pre_mix_, d_x_, K, D, compute_stream_);
            WHALORD_CUDA_CHECK(cudaMemcpyAsync(stg.h_stage_f32, d_x_, n_x * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
            WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            for (int b = 0; b < K; ++b) {
              const std::size_t gt = t0 + static_cast<std::size_t>(b);
              const std::size_t pi = tok_prompt[gt];
              const int pos = tok_pos_in_p[gt];
              if (pos < p_tok_start[pi] || pos >= p_tok_end[pi]) continue;
              const float* row = stg.h_stage_f32 + static_cast<std::size_t>(b) * static_cast<std::size_t>(D);
              for (std::size_t si = 0; si < n_slots; ++si) {
                if (clamped[si] != lid) continue;
                double* dst = tap_accum.data() + (pi * n_slots + si) * static_cast<std::size_t>(D);
                for (int d = 0; d < D; ++d) {
                  if (std::isfinite(row[d])) dst[d] += static_cast<double>(row[d]);
                }
              }
            }
          }
        }
        h_pre_mix.swap(h_next_pre_mix);

        if (progress_cb) {
          const double done_steps = static_cast<double>(sbi * layers_to_run + (lid + 1));
          const double total_steps = static_cast<double>(num_sb * layers_to_run + static_cast<int>(long_idx.size()));
          std::string msg = "Layer " + std::to_string(lid + 1) + "/" + std::to_string(layers_to_run);
          if (num_sb > 1) {
            msg += " · batch " + std::to_string(sbi + 1) + "/" + std::to_string(num_sb);
          }
          msg += " (" + std::to_string(P_sb) + " concepts batched)";
          progress_cb(std::clamp(done_steps / std::max(1.0, total_steps), 0.0, 1.0), msg);
        }
      }

      const double sb_sec = elapsed_ms(t_sb0) / 1000.0;
      std::cerr << "[whalord-extract] Super-batch " << (sbi + 1) << "/" << num_sb
                << " (" << P_sb << " prompts, " << T_sb << " tokens) completed in "
                << std::fixed << std::setprecision(1) << sb_sec << " s\n";

      // Finalize pooled FP32 output for this super-batch.
      for (std::size_t p = 0; p < P_sb; ++p) {
        const std::size_t orig = short_idx[sb_begin + p];
        const double inv = 1.0 / static_cast<double>(p_pool_cnt[p]);
        for (std::size_t si = 0; si < n_slots; ++si) {
          const double* src = tap_accum.data() + (p * n_slots + si) * static_cast<std::size_t>(D);
          float* dst = out.data() + (orig * n_slots + si) * static_cast<std::size_t>(D);
          for (int d = 0; d < D; ++d) dst[d] = static_cast<float>(src[d] * inv);
        }
      }
    }
  }

  // Fallback for any rare prompts longer than kMaxBatch (512 tokens).
  for (std::size_t li = 0; li < long_idx.size(); ++li) {
    if (cancel && cancel->load()) throw std::runtime_error("Extraction cancelled");
    const std::size_t orig = long_idx[li];
    const auto& ids = prompts[orig];
    const bool need_fin = final_readout_last_layer &&
                          (std::find(clamped.begin(), clamped.end(), L - 1) != clamped.end());
    if (!need_fin) {
      const auto flat = extract_taps(ids, clamped, pool, /*fast_cache=*/false);
      std::copy(flat.begin(), flat.end(), out.begin() + orig * n_slots * static_cast<std::size_t>(D));
    } else {
      const auto traj = extract_trajectory(ids);
      const int T = std::max(1, traj.tokens);
      const int t0 = (pool == TapPoolMode::Last) ? (T - 1) : ((pool == TapPoolMode::MeanNoBos && T > 1) ? 1 : 0);
      const int cnt = std::max(1, T - t0);
      const double inv = 1.0 / static_cast<double>(cnt);
      for (std::size_t si = 0; si < n_slots; ++si) {
        const int bl = clamped[si];
        const std::uint16_t* base = (bl == L - 1)
                                        ? traj.final_mix_bf16.data()
                                        : (traj.layer_mix_bf16.data() + static_cast<std::size_t>(bl) * T * D);
        float* dst = out.data() + (orig * n_slots + si) * static_cast<std::size_t>(D);
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int t = t0; t < T; ++t) {
            const std::uint32_t u = static_cast<std::uint32_t>(base[static_cast<std::size_t>(t) * D + d]) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            if (std::isfinite(v)) acc += static_cast<double>(v);
          }
          dst[d] = static_cast<float>(acc * inv);
        }
      }
    }
  }

  return out;
}

double DeepSeekV41Runtime::score_sequence_nll(const std::vector<int>& tokens, int start_pos) {
  const int T = static_cast<int>(tokens.size());
  if (T < 2) return 0.0;
  const int s0 = std::clamp(start_pos, 1, T - 1);
  const auto& cfg = manifest_.config;
  const int V = cfg.vocab_size;

  reset_sequence();
  // Prefill up to s0 - 1 without logits
  int pos = 0;
  while (pos < s0 - 1) {
    const int K = std::min(16, (s0 - 1) - pos);
    forward_batch_layers(tokens.data() + pos, pos, K, LogitsMode::None);
    pos += K;
  }

  double nll_sum = 0.0;
  int count = 0;
  std::vector<float> h_logits(static_cast<std::size_t>(kMaxSpecBatch) * V);
  while (pos < T - 1) {
    const int K = std::min(kMaxSpecBatch, (T - 1) - pos);
    forward_batch_layers(tokens.data() + pos, pos, K, LogitsMode::All);
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_logits.data(), d_logits_, static_cast<std::size_t>(K) * V * sizeof(float),
        cudaMemcpyDeviceToHost, compute_stream_));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    for (int t = 0; t < K; ++t) {
      const int target = tokens[pos + t + 1];
      if (target < 0 || target >= V) continue;
      const float* row = h_logits.data() + static_cast<std::size_t>(t) * V;
      const float mx = *std::max_element(row, row + V);
      double se = 0.0;
      for (int v = 0; v < V; ++v) se += std::exp(static_cast<double>(row[v] - mx));
      const double log_p = static_cast<double>(row[target] - mx) - std::log(std::max(se, 1e-30));
      nll_sum += -log_p;
      ++count;
    }
    pos += K;
  }
  return count > 0 ? (nll_sum / static_cast<double>(count)) : 0.0;
}

DecisionBatchResult DeepSeekV41Runtime::score_decision_batch(
    const std::vector<int>& prefix_tokens,
    const std::vector<DecisionQuestionTokens>& questions,
    bool reuse_prefix,
    int chunk_size,
    std::size_t pinned_prefix_len,
    const std::function<bool(int pos, int total)>& on_chunk) {
  if (questions.empty()) {
    throw std::invalid_argument("score_decision_batch: questions must not be empty");
  }
  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  const auto& cfg = manifest_.config;
  const int V = cfg.vocab_size;
  const int P = static_cast<int>(prefix_tokens.size());
  const int C = std::clamp(chunk_size, 1, kMaxBatch);

  for (std::size_t i = 0; i < questions.size(); ++i) {
    const int total_len = P + static_cast<int>(questions[i].suffix_tokens.size());
    if (total_len < 1) {
      throw std::invalid_argument("score_decision_batch: empty prompt for question " +
                                  std::to_string(i));
    }
    if (static_cast<std::size_t>(total_len) > opts_.max_ctx) {
      throw std::invalid_argument("score_decision_batch: question " + std::to_string(i) +
                                  " exceeds max_ctx (" + std::to_string(total_len) + " > " +
                                  std::to_string(opts_.max_ctx) + ")");
    }
  }

  auto extract_logits = [&](const float* lg,
                            const std::vector<std::vector<int>>& opt_ids) -> DecisionQuestionLogits {
    DecisionQuestionLogits out;
    float mx = lg[0];
    for (int v = 1; v < V; ++v) {
      if (lg[v] > mx) mx = lg[v];
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) {
      sum += std::exp(static_cast<double>(lg[v] - mx));
    }
    out.full_logsumexp =
        static_cast<float>(static_cast<double>(mx) + std::log(std::max(sum, 1e-300)));
    out.option_logits.resize(opt_ids.size(), -1e30f);
    for (std::size_t k = 0; k < opt_ids.size(); ++k) {
      double omx = -std::numeric_limits<double>::infinity();
      for (int tid : opt_ids[k]) {
        if (tid >= 0 && tid < V) omx = std::max(omx, static_cast<double>(lg[tid]));
      }
      if (std::isfinite(omx)) {
        double osum = 0.0;
        for (int tid : opt_ids[k]) {
          if (tid >= 0 && tid < V) osum += std::exp(static_cast<double>(lg[tid]) - omx);
        }
        out.option_logits[k] = static_cast<float>(omx + std::log(std::max(osum, 1e-300)));
      }
    }
    return out;
  };

  DecisionBatchResult res;
  res.prefix_tokens = P;
  res.questions.resize(questions.size());
  std::vector<float> h_logits(static_cast<std::size_t>(V));

  auto run_seq = [&](const int* data, int start_p, int count, bool emit_logits, int tap_total) -> bool {
    int off = 0;
    while (off < count) {
      if (on_chunk && !on_chunk(start_p + off, tap_total)) {
        res.cancelled = true;
        return false;
      }
      const int K = std::min(C, count - off);
      const bool is_last = emit_logits && (off + K == count);
      forward_batch_layers(data + off, start_p + off, K,
                           is_last ? LogitsMode::LastOnly : LogitsMode::None,
                           L3BudgetMode::Prefill);
      off += K;
      if (any_tap_enabled() && !emit_logits) {
        emit_tap_device_internal(
            TapPhase::Prefill, data[off - 1], start_p + off - 1, 0,
            static_cast<std::uint16_t>(K), static_cast<std::uint32_t>(tap_total));
      }
      if (on_chunk && !on_chunk(start_p + off, tap_total)) {
        res.cancelled = true;
        return false;
      }
    }
    return true;
  };

  // Align prefix checkpoint to compress_ratio=2 so every compressed latent KV row [0..P_snap/2)
  // on L02..L19 (and [0..P_snap) on L20..L39) is finalized and never touched by suffixes at >= P_snap.
  const int P_snap = (reuse_prefix && P >= 2) ? ((P / 2) * 2) : 0;

  if (P_snap > 0) {
    const auto tp0 = Clock::now();
    // Check BOTH in-RAM checkpoints (~1 ms) AND persistent NVMe `.whkv` disk caches (~25 ms)!
    std::size_t ram_len = 0;
    const std::size_t best_ram = find_best_kv_checkpoint(prefix_tokens, static_cast<std::size_t>(P_snap));
    if (best_ram != static_cast<std::size_t>(-1)) ram_len = kv_ckpts_[best_ram].tokens.size();

    std::size_t disk_len = 0;
    const std::string best_disk =
        find_best_disk_kv_prefix(prefix_tokens, static_cast<std::size_t>(P_snap), &disk_len);

    int reuse = 0;
    std::size_t disk_reused = 0;
    if (disk_len > ram_len && load_kv_prefix_from_disk_locked(best_disk, &disk_reused)) {
      reuse = static_cast<int>(disk_reused);
    } else if (ram_len > 0) {
      reuse = static_cast<int>(ram_len);
      restore_kv_checkpoint_at(best_ram);
    } else {
      reset_sequence();
    }
    res.reused_prefix_tokens = reuse;

    if (reuse < P_snap) {
      // Preserve geometric static-prefix ladder (4K, 8K, 16K, 32K, 64K, ..., pin_cut) on disk ONCE
      // if crossing them during prefix prefill, plus periodic 4096-token in-RAM checkpoints (0 NVMe writes!)
      // so mid-prefill cancel/unload preserves work.
      int cur_p = reuse;
      const int pin_cut = static_cast<int>(std::min<std::size_t>(
          pinned_prefix_len, static_cast<std::size_t>(P_snap)));
      if (!dspark_.loaded()) {
        const auto static_cuts = compute_static_disk_kv_cuts(cur_p, pin_cut);
        for (int sc : static_cuts) {
          if (sc <= cur_p || sc > P_snap) continue;
          if (!run_seq(prefix_tokens.data() + cur_p, cur_p, sc - cur_p, /*emit_logits=*/false, P)) {
            res.prefix_ms = elapsed_ms(tp0);
            return res;
          }
          save_kv_checkpoint_locked(prefix_tokens.data(), static_cast<std::size_t>(sc), /*pinned=*/(sc == pin_cut));
          (void)save_kv_prefix_to_disk_locked(prefix_tokens.data(), static_cast<std::size_t>(sc));
          cur_p = sc;
        }
      }
      while (cur_p < P_snap) {
        constexpr int kRamStride = 4096;
        int next_p = ((cur_p / kRamStride) + 1) * kRamStride;
        if (next_p >= P_snap || (P_snap - next_p) < 512) next_p = P_snap;
        if (!run_seq(prefix_tokens.data() + cur_p, cur_p, next_p - cur_p, /*emit_logits=*/false, P)) {
          res.prefix_ms = elapsed_ms(tp0);
          return res;
        }
        save_kv_checkpoint_locked(prefix_tokens.data(), static_cast<std::size_t>(next_p), /*pinned=*/false);
        cur_p = next_p;
      }
    } else {
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    }
    const std::size_t p_snap_idx = find_best_kv_checkpoint(prefix_tokens, static_cast<std::size_t>(P_snap));
    res.prefix_ms = elapsed_ms(tp0);

    const auto tq0 = Clock::now();
    std::vector<int> tail;
    const int prefix_rem = P - P_snap;
    for (std::size_t i = 0; i < questions.size(); ++i) {
      if (i > 0 && p_snap_idx != static_cast<std::size_t>(-1)) restore_kv_checkpoint_at(p_snap_idx);
      const auto& suf = questions[i].suffix_tokens;
      tail.clear();
      tail.reserve(static_cast<std::size_t>(prefix_rem) + suf.size());
      if (prefix_rem > 0) {
        tail.insert(tail.end(), prefix_tokens.begin() + P_snap, prefix_tokens.end());
      }
      tail.insert(tail.end(), suf.begin(), suf.end());
      if (tail.empty()) {
        throw std::invalid_argument("score_decision_batch: question " + std::to_string(i) +
                                    " has empty suffix");
      }
      if (!run_seq(tail.data(), P_snap, static_cast<int>(tail.size()), /*emit_logits=*/true,
                   P_snap + static_cast<int>(tail.size()))) {
        if (p_snap_idx != static_cast<std::size_t>(-1)) restore_kv_checkpoint_at(p_snap_idx);
        WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        res.questions_ms = elapsed_ms(tq0);
        return res;
      }
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_logits.data(), d_logits_, static_cast<std::size_t>(V) * sizeof(float),
          cudaMemcpyDeviceToHost, compute_stream_));
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      res.questions[i] = extract_logits(h_logits.data(), questions[i].option_token_ids);
      res.question_tokens += static_cast<int>(suf.size());
    }
    res.questions_ms = elapsed_ms(tq0);

    // Leave KV state cleanly restored at `P_snap` so follow-up `/v1/decisions` or `/v1/chat/completions`
    // calls on this prefix get a ~1 ms KV prefix hit!
    if (p_snap_idx != static_cast<std::size_t>(-1)) restore_kv_checkpoint_at(p_snap_idx);
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    if (dspark_.loaded()) clear_kv_checkpoint();
  } else {
    const auto tq0 = Clock::now();
    std::vector<int> full;
    for (std::size_t i = 0; i < questions.size(); ++i) {
      reset_sequence();
      full.clear();
      full.reserve(static_cast<std::size_t>(P) + questions[i].suffix_tokens.size());
      full.insert(full.end(), prefix_tokens.begin(), prefix_tokens.end());
      full.insert(full.end(), questions[i].suffix_tokens.begin(),
                  questions[i].suffix_tokens.end());
      if (!run_seq(full.data(), 0, static_cast<int>(full.size()), /*emit_logits=*/true,
                   static_cast<int>(full.size()))) {
        res.questions_ms = elapsed_ms(tq0);
        flush_sidecar_kv_ring();
        clear_kv_checkpoint();
        reset_sequence();
        return res;
      }
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_logits.data(), d_logits_, static_cast<std::size_t>(V) * sizeof(float),
          cudaMemcpyDeviceToHost, compute_stream_));
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      res.questions[i] = extract_logits(h_logits.data(), questions[i].option_token_ids);
      res.question_tokens += static_cast<int>(questions[i].suffix_tokens.size());
    }
    res.questions_ms = elapsed_ms(tq0);
    flush_sidecar_kv_ring();
    clear_kv_checkpoint();
    reset_sequence();
  }

  return res;
}

PeakDecodeResult DeepSeekV41Runtime::decode_patchscope(
    const std::vector<int>& prefix_ids,
    int placeholder_id,
    const std::vector<int>& suffix_ids,
    const std::vector<float>& residual_vec,
    int inject_block,
    int max_new_tokens,
    float patch_scale,
    float patch_blend,
    int eos_id,
    int newline_id,
    int think_open_id,
    int eot_id) {
  PeakDecodeResult res{};
  const auto& cfg = manifest_.config;
  const int D = cfg.dim;
  const int V = cfg.vocab_size;
  if (static_cast<int>(residual_vec.size()) != D || prefix_ids.empty() || max_new_tokens <= 0) {
    return res;
  }

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  if (!d_patch_vec_) {
    WHALORD_CUDA_CHECK(cudaMalloc(&d_patch_vec_, static_cast<std::size_t>(D) * sizeof(float)));
  }

  // Normalize residual vector to exact unit-RMS so per-stream RMS matching stays exact.
  std::vector<float> unit_v(static_cast<std::size_t>(D), 0.0f);
  double sq = 0.0;
  for (int i = 0; i < D; ++i) {
    const float v = std::isfinite(residual_vec[static_cast<std::size_t>(i)])
                        ? residual_vec[static_cast<std::size_t>(i)]
                        : 0.0f;
    unit_v[static_cast<std::size_t>(i)] = v;
    sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float rms = std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + 1e-8f);
  const float inv_rms = 1.0f / rms;
  for (int i = 0; i < D; ++i) unit_v[static_cast<std::size_t>(i)] *= inv_rms;
  WHALORD_CUDA_CHECK(cudaMemcpyAsync(
      d_patch_vec_, unit_v.data(), static_cast<std::size_t>(D) * sizeof(float),
      cudaMemcpyHostToDevice, compute_stream_));

  // RAII guard: suppress live ITAP/ITOK taps, Affect Lab steering, RMS-matched steering, and ablation during probes.
  struct ProbeGuard {
    bool& steer;
    bool& steer_rms;
    bool& ablate;
    bool& sup_tap;
    bool prev_steer;
    bool prev_steer_rms;
    bool prev_ablate;
    bool prev_tap;
    ProbeGuard(bool& s, bool& sr, bool& a, bool& t)
        : steer(s), steer_rms(sr), ablate(a), sup_tap(t),
          prev_steer(s), prev_steer_rms(sr), prev_ablate(a), prev_tap(t) {
      steer = false;
      steer_rms = false;
      ablate = false;
      sup_tap = true;
    }
    ~ProbeGuard() {
      steer = prev_steer;
      steer_rms = prev_steer_rms;
      ablate = prev_ablate;
      sup_tap = prev_tap;
    }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_);

  const int P = static_cast<int>(prefix_ids.size());
  const int S = static_cast<int>(suffix_ids.size());
  const int P_snap = (P >= 2) ? ((P / 2) * 2) : 0;
  const int rem = P - P_snap;  // 0 or 1
  const std::size_t total_needed =
      static_cast<std::size_t>(P + 1 + S + max_new_tokens + 4);
  const std::size_t n_src = std::min<std::size_t>(cfg.kv_source_layer_ids.size(), 4ULL);
  const std::size_t HD = static_cast<std::size_t>(cfg.head_dim);
  const std::size_t IHD = static_cast<std::size_t>(cfg.index_head_dim);
  const std::size_t win_elems = static_cast<std::size_t>(cfg.n_layers) * cfg.window_size * HD;
  const std::size_t comp_slot_elems = 2ULL * HD;

  const auto tp0 = Clock::now();
  const bool exact_hit =
      (P_snap > 0) &&
      !patch_prefix_cache_.empty() &&
      patch_prefix_cache_.model_hash == model_hash_ &&
      static_cast<int>(patch_prefix_cache_.tokens.size()) == P_snap &&
      std::equal(patch_prefix_cache_.tokens.begin(), patch_prefix_cache_.tokens.end(), prefix_ids.begin());

  if (exact_hit) {
    flush_sidecar_kv_ring();
    ensure_kv_capacity(total_needed);
    kv_ckpts_.clear();
    engram_history_ = patch_prefix_cache_.engram;
    active_comp_kv_slot_ = -1;
    std::fill(std::begin(active_comp_topk_len_), std::end(active_comp_topk_len_), 0);
    have_dspark_hidden_ = false;

    std::memcpy(h_kv_ckpt_window_, patch_prefix_cache_.window_kv.data(), win_elems * sizeof(float));
    std::memcpy(h_kv_ckpt_comp_kv_, patch_prefix_cache_.comp_state_kv.data(), 4ULL * comp_slot_elems * sizeof(float));
    std::memcpy(h_kv_ckpt_comp_sc_, patch_prefix_cache_.comp_state_sc.data(), 4ULL * comp_slot_elems * sizeof(float));
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_window_kv_, h_kv_ckpt_window_, win_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
    for (std::size_t s = 0; s < n_src; ++s) {
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_kv_[s], h_kv_ckpt_comp_kv_ + s * comp_slot_elems,
          comp_slot_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          d_comp_state_sc_[s], h_kv_ckpt_comp_sc_ + s * comp_slot_elems,
          comp_slot_elems * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
    }
    for (std::size_t s = 0; s < n_src; ++s) {
      const std::size_t nr = patch_prefix_cache_.n_rows[s];
      if (nr == 0) continue;
      if (kv_sidecar_active_) {
        WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_compress_kv_[s], patch_prefix_cache_.comp_kv[s].data(),
            nr * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_compress_kv_sc_[s], patch_prefix_cache_.comp_kv_sc[s].data(),
            nr * sizeof(float), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_index_k_[s], patch_prefix_cache_.index_k[s].data(),
            nr * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            d_index_k_sc_[s], patch_prefix_cache_.index_k_sc[s].data(),
            nr * sizeof(float), cudaMemcpyHostToDevice));
        WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
        const std::size_t m_rows = std::min<std::size_t>(nr, main_kv_mirror_slots_[s]);
        if (m_rows > 0) {
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_comp_kv_main_[s], patch_prefix_cache_.comp_kv[s].data(),
              m_rows * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_comp_kv_sc_main_[s], patch_prefix_cache_.comp_kv_sc[s].data(),
              m_rows * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_idx_k_main_[s], patch_prefix_cache_.index_k[s].data(),
              m_rows * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice, compute_stream_));
          WHALORD_CUDA_CHECK(cudaMemcpyAsync(
              d_short_idx_k_sc_main_[s], patch_prefix_cache_.index_k_sc[s].data(),
              m_rows * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
        }
      } else {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_compress_kv_[s], patch_prefix_cache_.comp_kv[s].data(),
            nr * HD * sizeof(std::int8_t), cudaMemcpyHostToDevice, compute_stream_));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_compress_kv_sc_[s], patch_prefix_cache_.comp_kv_sc[s].data(),
            nr * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_index_k_[s], patch_prefix_cache_.index_k[s].data(),
            nr * IHD * sizeof(std::int8_t), cudaMemcpyHostToDevice, compute_stream_));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            d_index_k_sc_[s], patch_prefix_cache_.index_k_sc[s].data(),
            nr * sizeof(float), cudaMemcpyHostToDevice, compute_stream_));
      }
    }
    res.reused_prefix = true;
  } else {
    reset_sequence();
    ensure_kv_capacity(total_needed);
    if (P_snap > 0) {
      int pos = 0;
      while (pos < P_snap) {
        const int K = std::min(kMaxBatch, P_snap - pos);
        forward_batch_layers(
            prefix_ids.data() + pos, pos, K, LogitsMode::None, L3BudgetMode::Prefill);
        pos += K;
      }
      WHALORD_CUDA_CHECK(cudaMemcpyAsync(
          h_kv_ckpt_window_, d_window_kv_, win_elems * sizeof(float),
          cudaMemcpyDeviceToHost, compute_stream_));
      for (std::size_t s = 0; s < n_src; ++s) {
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            h_kv_ckpt_comp_kv_ + s * comp_slot_elems, d_comp_state_kv_[s],
            comp_slot_elems * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
        WHALORD_CUDA_CHECK(cudaMemcpyAsync(
            h_kv_ckpt_comp_sc_ + s * comp_slot_elems, d_comp_state_sc_[s],
            comp_slot_elems * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
      }
      WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      flush_sidecar_kv_ring();
      if (kv_sidecar_active_) {
        WHALORD_CUDA_CHECK(cudaSetDevice(kv_dev_));
        if (kv_stream_) WHALORD_CUDA_CHECK(cudaStreamSynchronize(kv_stream_));
      }

      patch_prefix_cache_.clear();
      patch_prefix_cache_.model_hash = model_hash_;
      patch_prefix_cache_.tokens.assign(prefix_ids.begin(), prefix_ids.begin() + P_snap);
      patch_prefix_cache_.engram = engram_history_;
      patch_prefix_cache_.engram.resize(static_cast<std::size_t>(P_snap), 0);
      patch_prefix_cache_.window_kv.assign(h_kv_ckpt_window_, h_kv_ckpt_window_ + win_elems);
      patch_prefix_cache_.comp_state_kv.assign(h_kv_ckpt_comp_kv_, h_kv_ckpt_comp_kv_ + 4ULL * comp_slot_elems);
      patch_prefix_cache_.comp_state_sc.assign(h_kv_ckpt_comp_sc_, h_kv_ckpt_comp_sc_ + 4ULL * comp_slot_elems);
      for (std::size_t s = 0; s < n_src; ++s) {
        const int lid = cfg.kv_source_layer_ids[s];
        const std::size_t ratio = static_cast<std::size_t>(std::max(1, cfg.compress_ratios[lid]));
        const std::size_t nr = static_cast<std::size_t>(P_snap) / ratio;
        patch_prefix_cache_.n_rows[s] = nr;
        if (nr == 0) continue;
        patch_prefix_cache_.comp_kv[s].resize(nr * HD);
        patch_prefix_cache_.comp_kv_sc[s].resize(nr);
        patch_prefix_cache_.index_k[s].resize(nr * IHD);
        patch_prefix_cache_.index_k_sc[s].resize(nr);
        WHALORD_CUDA_CHECK(cudaMemcpy(
            patch_prefix_cache_.comp_kv[s].data(), d_compress_kv_[s],
            nr * HD * sizeof(std::int8_t), cudaMemcpyDeviceToHost));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            patch_prefix_cache_.comp_kv_sc[s].data(), d_compress_kv_sc_[s],
            nr * sizeof(float), cudaMemcpyDeviceToHost));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            patch_prefix_cache_.index_k[s].data(), d_index_k_[s],
            nr * IHD * sizeof(std::int8_t), cudaMemcpyDeviceToHost));
        WHALORD_CUDA_CHECK(cudaMemcpy(
            patch_prefix_cache_.index_k_sc[s].data(), d_index_k_sc_[s],
            nr * sizeof(float), cudaMemcpyDeviceToHost));
      }
      if (kv_sidecar_active_) WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    }
    res.reused_prefix = false;
  }
  res.prefill_ms = elapsed_ms(tp0);

  const auto td0 = Clock::now();
  ResidualPatch patch{};
  patch.block_idx = std::clamp(inject_block, -1, cfg.n_layers - 1);
  patch.tok_slot = rem;
  patch.d_unit_vec = d_patch_vec_;
  patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
  patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);

  std::vector<float> h_logits(static_cast<std::size_t>(V));
  const bool ban_think = (think_open_id >= 0 && think_open_id < V);
  auto pick_greedy = [&]() -> int {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        h_logits.data(), d_logits_, static_cast<std::size_t>(V) * sizeof(float),
        cudaMemcpyDeviceToHost, compute_stream_));
    WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    if (ban_think) h_logits[static_cast<std::size_t>(think_open_id)] = -1e30f;
    int best = 0;
    float best_v = h_logits[0];
    for (int v = 1; v < V; ++v) {
      if (h_logits[static_cast<std::size_t>(v)] > best_v) {
        best_v = h_logits[static_cast<std::size_t>(v)];
        best = v;
      }
    }
    return best;
  };

  // 1. Run any odd prefix tail token (rem in {0,1}) + patched placeholder token together
  int cur_pos = P_snap;
  int ph_batch[2] = {};
  if (rem > 0) {
    ph_batch[0] = prefix_ids[static_cast<std::size_t>(P_snap)];
    ph_batch[1] = placeholder_id;
  } else {
    ph_batch[0] = placeholder_id;
  }
  const int K_ph = rem + 1;
  forward_batch_layers(
      ph_batch, cur_pos, K_ph,
      (S == 0) ? LogitsMode::LastOnly : LogitsMode::None,
      L3BudgetMode::Decode, &patch);
  cur_pos += K_ph;

  // 2. Run suffix tokens after the patched token
  int spos = 0;
  while (spos < S) {
    const int K = std::min(kMaxBatch, S - spos);
    const bool is_last = (spos + K == S);
    forward_batch_layers(
        suffix_ids.data() + spos, cur_pos, K,
        is_last ? LogitsMode::LastOnly : LogitsMode::None,
        L3BudgetMode::Decode);
    cur_pos += K;
    spos += K;
  }

  // 3. Greedy short concept phrase decode (stops on EOS, EOT, or newline once non-empty)
  int next_tok = pick_greedy();
  res.token_ids.reserve(static_cast<std::size_t>(max_new_tokens));
  for (int step = 0; step < max_new_tokens; ++step) {
    if (next_tok == eos_id ||
        (eot_id >= 0 && next_tok == eot_id) ||
        (newline_id >= 0 && next_tok == newline_id && !res.token_ids.empty())) {
      break;
    }
    res.token_ids.push_back(next_tok);
    if (step + 1 >= max_new_tokens) break;
    forward_batch_layers(&next_tok, cur_pos, 1, LogitsMode::LastOnly, L3BudgetMode::Decode);
    cur_pos += 1;
    next_tok = pick_greedy();
  }

  flush_sidecar_kv_ring();
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  res.decode_ms = elapsed_ms(td0);
  return res;
}

std::size_t DeepSeekV41Runtime::primary_vram_used_bytes() const {
  int prev = -1;
  (void)cudaGetDevice(&prev);
  std::size_t used = 0;
  if (cudaSetDevice(opts_.device_id) == cudaSuccess) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
      used = total_b - free_b;
    }
  }
  if (prev >= 0) (void)cudaSetDevice(prev);
  return used;
}

std::size_t DeepSeekV41Runtime::sidecar_vram_used_bytes() const {
  std::size_t total = 0;
  if (kv_sidecar_active_) total += kv_vram_bytes();
  if (side_l1_active_) total += side_l1_bytes_;
  return total;
}

PerturbedEvalResult DeepSeekV41Runtime::eval_perturbed(
    const std::vector<int>& prompt, int src_layer, int dst_layer, int tok_slot,
    const std::vector<float>& delta_vec, float scale, bool all_positions, bool want_logits) {
  PerturbedEvalResult out;
  if (prompt.empty()) return out;
  const auto& cfg = manifest_.config;
  const int L = cfg.n_layers;
  const int D = cfg.dim;
  const int T = std::min<int>(static_cast<int>(prompt.size()), kMaxBatch);
  const int slot = std::clamp(tok_slot, 0, T - 1);
  const int src_l = std::clamp(src_layer, -1, L - 1);
  const bool want_final_mix = (dst_layer < 0 || dst_layer >= L);
  const int dst_l = want_final_mix ? (L - 1) : dst_layer;

  struct EvalGuard {
    bool& s1; bool& s2; bool& ab; bool& st;
    ProbeCaptureState*& ps;
    bool p1, p2, pa, pt;
    EvalGuard(bool& a, bool& b, bool& c, bool& d, ProbeCaptureState*& p)
        : s1(a), s2(b), ab(c), st(d), ps(p), p1(a), p2(b), pa(c), pt(d) {
      s1 = false; s2 = false; ab = false; st = true;
    }
    ~EvalGuard() { s1 = p1; s2 = p2; ab = pa; st = pt; ps = nullptr; }
  } guard(steer_any_active_, steer_rms_any_active_, ablate_any_active_, suppress_taps_, probe_state_);

  WHALORD_CUDA_CHECK(cudaSetDevice(opts_.device_id));
  reset_sequence();
  ensure_kv_capacity(static_cast<std::size_t>(T + 16));

  ResidualPatch patch{};
  const ResidualPatch* patch_ptr = nullptr;
  if (!delta_vec.empty() && static_cast<int>(delta_vec.size()) == D && scale != 0.0f) {
    WHALORD_CUDA_CHECK(cudaMemcpyAsync(
        d_patch_vec_, delta_vec.data(), static_cast<std::size_t>(D) * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
    patch.block_idx = src_l;
    patch.tok_slot = slot;
    patch.d_unit_vec = d_patch_vec_;
    patch.scale = scale;
    patch.blend = 1.0f;
    patch.additive = true;
    patch_ptr = &patch;
  }

  TrajectoryResult traj;
  traj.tokens = T;
  traj.layers = L;
  traj.hidden = D;
  traj.layer_mix_bf16.resize(static_cast<std::size_t>(L) * T * D, 0);
  traj.final_mix_bf16.resize(static_cast<std::size_t>(T) * D, 0);

  ProbeCaptureState cap;
  cap.active = true;
  cap.capture_trajectory = true;
  cap.traj_tokens_offset = 0;
  cap.traj_total_tokens = T;
  cap.traj_out = &traj;
  if (!want_logits && !want_final_mix) cap.stop_after_layer = dst_l;
  probe_state_ = &cap;

  forward_batch_layers(prompt.data(), 0, T, LogitsMode::None, L3BudgetMode::Exact, patch_ptr);
  WHALORD_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  probe_state_ = nullptr;

  auto bf16_to_f = [](std::uint16_t b) noexcept -> float {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  };

  const std::uint16_t* src_base =
      want_final_mix ? traj.final_mix_bf16.data()
                     : (traj.layer_mix_bf16.data() + static_cast<std::size_t>(dst_l) * T * D);
  if (all_positions) {
    out.dst_residuals.resize(static_cast<std::size_t>(T) * D);
    for (int t = 0; t < T; ++t) {
      const std::uint16_t* row = src_base + static_cast<std::size_t>(t) * D;
      for (int i = 0; i < D; ++i) {
        out.dst_residuals[static_cast<std::size_t>(t) * D + i] = bf16_to_f(row[i]);
      }
    }
  } else {
    out.dst_residuals.resize(static_cast<std::size_t>(D));
    const std::uint16_t* row = src_base + static_cast<std::size_t>(slot) * D;
    for (int i = 0; i < D; ++i) {
      out.dst_residuals[static_cast<std::size_t>(i)] = bf16_to_f(row[i]);
    }
  }

  if (want_logits) {
    std::vector<float> fin(static_cast<std::size_t>(D));
    const std::uint16_t* frow = traj.final_mix_bf16.data() + static_cast<std::size_t>(slot) * D;
    for (int i = 0; i < D; ++i) fin[static_cast<std::size_t>(i)] = bf16_to_f(frow[i]);
    project_vec_to_logits_gpu(fin.data(), out.logits);
  }

  reset_sequence();
  return out;
}

}  // namespace whalord
