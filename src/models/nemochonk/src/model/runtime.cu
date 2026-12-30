#include "model/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "core/lechaton_cuda_check.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/trunk_gemm.h"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/mtp_fast.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_grouped_i8.h"
#include "kernels/resid/wide_residual.h"

namespace lechaton {

namespace {

std::size_t query_host_available_ram_bytes() {
  std::ifstream ifs("/proc/meminfo");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      std::size_t kb = 0;
      iss >> kb;
      return kb * 1024ULL;
    }
  }
  return 32ULL * 1024 * 1024 * 1024;
}

__global__ void gather_embed_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ row, float* __restrict__ out, int H) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i < H) out[i] = __bfloat162float(row[i]);
}

__global__ void pack_mtp_cat_f32_kernel(
    const float* __restrict__ e_norm, const float* __restrict__ h_norm,
    float* __restrict__ out_cat, int H) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= 2 * H) return;
  const float val = (i < H)
                        ? e_norm[static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + i]
                        : h_norm[static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + (i - H)];
  out_cat[static_cast<std::size_t>(tok) * static_cast<std::size_t>(2 * H) + i] = val;
}

__global__ void capture_wide_resid_tap_bf16_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    __nv_bfloat16* __restrict__ tap_buf,  // [TB, num_taps, H]
    int tap_idx, int num_taps, int H, int num_res) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float sum = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    const float lg = __bfloat162float(readout_logit[s]);
    const float w = 1.0f / (1.0f + expf(-lg));
    sum += w * streams[base + static_cast<std::size_t>(s) * H + i];
  }
  const std::size_t dst_off =
      (static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_taps) +
       static_cast<std::size_t>(tap_idx)) * H + i;
  tap_buf[dst_off] = __float2bfloat16_rn(sum);
}

__global__ void capture_wide_resid_extract_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    float* __restrict__ extract_buf,
    int tok, int slot, int H, int num_res) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float sum = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    const float lg = __bfloat162float(readout_logit[s]);
    const float w = 1.0f / (1.0f + expf(-lg));
    sum += w * streams[base + static_cast<std::size_t>(s) * H + i];
  }
  extract_buf[static_cast<std::size_t>(slot) * H + i] = sum;
}

__global__ void accumulate_wide_resid_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    float* __restrict__ accum_buf,
    int tok_start, int tok_end, int slot, int H, int num_res) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float w_arr[8];
  const int ns = (num_res < 8) ? num_res : 8;
  if (readout_logit != nullptr) {
    for (int s = 0; s < ns; ++s) {
      const float lg = __bfloat162float(readout_logit[s]);
      w_arr[s] = 1.0f / (1.0f + expf(-lg));
    }
  } else {
    const float inv = 1.0f / static_cast<float>(ns);
    for (int s = 0; s < ns; ++s) w_arr[s] = inv;
  }
  float acc = 0.0f;
  for (int tok = tok_start; tok < tok_end; ++tok) {
    const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
    float sum = 0.0f;
    for (int s = 0; s < ns; ++s) {
      sum += w_arr[s] * streams[base + static_cast<std::size_t>(s) * H + i];
    }
    acc += sum;
  }
  accum_buf[static_cast<std::size_t>(slot) * H + i] += acc;
}

__global__ void capture_wide_resid_traj_bf16_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    __nv_bfloat16* __restrict__ traj_buf,
    int slot, int base_pos, int T_total, int H, int num_res) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float sum = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  if (readout_logit != nullptr) {
    for (int s = 0; s < num_res; ++s) {
      const float lg = __bfloat162float(readout_logit[s]);
      const float w = 1.0f / (1.0f + expf(-lg));
      sum += w * streams[base + static_cast<std::size_t>(s) * H + i];
    }
  } else {
    const float inv = 1.0f / static_cast<float>(num_res);
    for (int s = 0; s < num_res; ++s) {
      sum += inv * streams[base + static_cast<std::size_t>(s) * H + i];
    }
  }
  const std::size_t dst_off =
      (static_cast<std::size_t>(slot) * static_cast<std::size_t>(T_total) +
       static_cast<std::size_t>(base_pos + tok)) * static_cast<std::size_t>(H) +
      static_cast<std::size_t>(i);
  traj_buf[dst_off] = __float2bfloat16_rn(sum);
}

__global__ void add_wide_resid_steering_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ block_delta,
    int H, int num_res) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    streams[base + static_cast<std::size_t>(s) * H + i] +=
        block_delta[static_cast<std::size_t>(s) * H + i];
  }
}

__global__ void ablate_wide_resid_dirs_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ ablate_vecs,
    const float* __restrict__ ablate_betas,
    const std::uint32_t* __restrict__ ablate_smasks,
    std::uint32_t block_mask,
    int n_ablate, int H, int num_res) {
  __shared__ float smem[256];
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t tok_base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int k = 0; k < n_ablate; ++k) {
    if (((block_mask >> k) & 1u) == 0u) continue;
    const float* u = ablate_vecs + static_cast<std::size_t>(k) * H;
    const float beta = ablate_betas[k];
    const std::uint32_t smask = ablate_smasks[k];
    for (int s = 0; s < num_res; ++s) {
      if (((smask >> s) & 1u) == 0u) continue;
      float* st = streams + tok_base + static_cast<std::size_t>(s) * H;
      float local_dot = 0.0f;
      for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
        local_dot += st[i] * u[i];
      }
      smem[tid] = local_dot;
      __syncthreads();
      for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
      }
      const float dot = smem[0];
      if (dot > 0.0f) {
        const float sub = beta * dot;
        for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
          st[i] -= sub * u[i];
        }
      }
      __syncthreads();
    }
  }
}

__global__ void patch_wide_resid_rms_matched_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ unit_vec,
    int tok_slot, int H, int num_res, float scale, float blend) {
  __shared__ float smem[256];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t tok_base =
      static_cast<std::size_t>(tok_slot) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    float* st = streams + tok_base + static_cast<std::size_t>(s) * H;
    float local_sq = 0.0f;
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      const float v = st[i];
      local_sq += v * v;
    }
    smem[tid] = local_sq;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float rms = sqrtf(smem[0] / static_cast<float>(H) + 1e-6f);
    const float gain = rms * scale;
    const float keep = 1.0f - blend;
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      st[i] = keep * st[i] + blend * (unit_vec[i] * gain);
    }
    __syncthreads();
  }
}

__global__ void patch_wide_resid_additive_f32_kernel(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    const float* __restrict__ delta_vec,
    int tok_slot, int H, int num_res, float eps) {
  float sum_w = 0.0f;
  if (readout_logit != nullptr) {
    for (int s = 0; s < num_res; ++s) {
      const float lg = __bfloat162float(readout_logit[s]);
      sum_w += 1.0f / (1.0f + expf(-lg));
    }
  } else {
    sum_w = static_cast<float>(num_res);
  }
  const float eff = eps / fmaxf(sum_w, 1e-4f);
  const std::size_t tok_base =
      static_cast<std::size_t>(tok_slot) * static_cast<std::size_t>(num_res) * H;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float dv = eff * delta_vec[i];
    for (int s = 0; s < num_res; ++s) {
      streams[tok_base + static_cast<std::size_t>(s) * H + i] += dv;
    }
  }
}

// Fused multi-expert dispatcher for BOTH TB=1 and TB=2..8:
//   - Packs ALL single-token experts across TB tokens into ONE dp4a MultiExpertBatch launch!
//   - Packs ALL shared count=2..8 experts into ONE dp4a MultiIndexedBatch launch per count!
void dispatch_fused_moe_experts(
    const std::vector<std::size_t>& indices,
    int TB,
    const BatchAcquirePlan& plan,
    const float* h_topk_weights,
    const std::vector<kernels::IndexedExpertRun>& unique_runs,
    const float* d_routed_in,
    float* d_exp_act,
    float* d_exp_partial,
    int latent_dim,
    int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream) {
  if (indices.empty()) return;
  if (TB == 1) {
    kernels::MultiExpertBatch mb{};
    mb.count = static_cast<int>(indices.size());
    for (int i = 0; i < mb.count; ++i) {
      const std::size_t idx = indices[static_cast<std::size_t>(i)];
      mb.ptrs[i] = plan.handles[idx].device_ptr;
      mb.weights[i] = h_topk_weights[idx];
      mb.tok_ids[i] = 0;
      mb.out_slots[i] = static_cast<int>(idx);
    }
    kernels::launch_moe_mxfp4_multi_expert_partial_f32(
        mb, d_routed_in, d_exp_act, d_exp_partial,
        latent_dim, expert_hidden_dim, clamp_scale, stream);
    return;
  }

  kernels::MultiExpertBatch mb1{};
  kernels::MultiIndexedBatch mb_shared[7]{};  // index 0->tb=2 .. 6->tb=8
  for (int si = 0; si < 7; ++si) mb_shared[si].tb = si + 2;

  for (std::size_t idx : indices) {
    const auto& r = unique_runs[idx];
    const void* ptr = plan.handles[idx].device_ptr;
    if (r.count == 1) {
      const int p = mb1.count++;
      mb1.ptrs[p] = ptr;
      mb1.weights[p] = r.weights[0];
      mb1.tok_ids[p] = r.tok_ids[0];
      mb1.out_slots[p] = r.out_slots[0];
    } else if (r.count >= 2 && r.count <= 8) {
      auto& sb = mb_shared[r.count - 2];
      const int p = sb.num_experts++;
      sb.ptrs[p] = ptr;
      for (int t = 0; t < r.count; ++t) {
        sb.tok_ids[p][t] = r.tok_ids[t];
        sb.out_slots[p][t] = r.out_slots[t];
        sb.weights[p][t] = r.weights[t];
      }
    }
  }

  if (mb1.count > 0) {
    kernels::launch_moe_mxfp4_multi_expert_partial_f32(
        mb1, d_routed_in, d_exp_act, d_exp_partial,
        latent_dim, expert_hidden_dim, clamp_scale, stream);
  }
  for (int si = 0; si < 7; ++si) {
    if (mb_shared[si].num_experts > 0) {
      kernels::launch_moe_mxfp4_multi_indexed_batch_f32(
          mb_shared[si], d_routed_in, d_exp_act, d_exp_partial,
          latent_dim, expert_hidden_dim, clamp_scale, stream);
    }
  }
}

int round_pow2_clamped(int v, int lo, int hi) {
  v = std::clamp(v, lo, hi);
  int p = lo;
  while ((p << 1) <= v) p <<= 1;
  return p;
}

}  // namespace

NemoChonkRuntime::NemoChonkRuntime(const CheckpointManifest& manifest, const RuntimeOptions& opts)
    : manifest_(manifest), opts_(opts) {
  if (opts_.primary_device < 0) {
    int ndev = 0;
    LECHATON_CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev <= 0) throw std::runtime_error("NemoChonkRuntime: no CUDA devices found");
    std::size_t best_mem = 0;
    int best_dev = 0;
    for (int d = 0; d < ndev; ++d) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.totalGlobalMem > best_mem) {
        best_mem = prop.totalGlobalMem;
        best_dev = d;
      }
    }
    opts_.primary_device = best_dev;
  }
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&cpu_d2h_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&route_ready_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&meta_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&down_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&aux_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&mtp_fork_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&mtp_join_ev_, cudaEventDisableTiming));

  // Wire dual-stream support for S8_K decode GEMV
  kernels::trunk_set_second_stream(aux_stream_);

  // 1. Load spine weights (BF16, online MXFP8 1x32, or online S8_K 1x64 + split W_e/W_h)
  SpineLoadOptions sopt;
  sopt.device_id = opts_.primary_device;
  sopt.spine_fp8 = opts_.spine_fp8 && !opts_.spine_int8;
  sopt.spine_int8 = opts_.spine_int8;
  sopt.gdp_fp8 = opts_.gdp_fp8;
  sopt.lm_head_fp8 = opts_.lm_head_fp8;
  sopt.embed_on_cpu = opts_.embed_on_cpu;
  sopt.load_mtp = opts_.use_mtp;
  sopt.mtp_indexer_free = (opts_.mtp_window > 0);
  spine_.load(manifest_, sopt);

  // 2. Allocate recurrent GDP states, zero-history verify buffers, VMM elastic DSA KV,
  //    bounded INT8 MTP KV ring, 2-bit proxy draft head, and scratch!
  allocate_state_and_scratch();

  // 3. Auto-size strictly exclusive L1A VRAM + L2 Host RAM expert pools!
  //    Auto-select all-512 MTP experts on >=20 GiB cards (for +36% MTP acceptance -> 100+ tok/s!),
  //    falling back to router-bias-ranked Hot-64 on <=16 GiB cards to protect main L1A pool.
  std::size_t free_vram = 0, total_vram = 0;
  LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

  const int n_exp_mtp = manifest_.config.moe.num_experts;
  int resolved_mtp_hot = opts_.mtp_hot_experts;
  if (resolved_mtp_hot < 0) {
    resolved_mtp_hot =
        (total_vram >= (20ULL << 30) && free_vram >= (12ULL << 30)) ? n_exp_mtp : 64;
  }
  const bool want_pin_mtp =
      opts_.use_mtp && opts_.spec_mtp && spine_.mtp().loaded && resolved_mtp_hot > 0 &&
      manifest_.weights_present_on_disk && !manifest_.experts.empty();
  const std::size_t exp_stride =
      (manifest_.config.moe.expert_mxfp4_bytes() + 255ULL) & ~255ULL;
  const std::size_t mtp_pin_reserve =
      want_pin_mtp
          ? (static_cast<std::size_t>(std::min(resolved_mtp_hot, n_exp_mtp)) * exp_stride +
             (32ULL << 20))
          : 0ULL;

  ExpertCacheConfig ccfg;
  ccfg.primary_device = opts_.primary_device;
  // PeerExpertPool manages sidecar GPU VRAM directly via spin-mailbox (no redundant r1_slab_)
  ccfg.sidecar_device = -1;
  ccfg.use_o_direct = opts_.use_o_direct;
  ccfg.io_threads = opts_.io_threads;
  ccfg.l1_staging_slots = 80;  // Covers worst-case TB=8 (80 unique experts) + 2x32 prefill halves!
  ccfg.layer_weighted_lfu = true;

  if (opts_.l1_vram_override_bytes > 0) {
    ccfg.l1_vram_bytes = opts_.l1_vram_override_bytes;
  } else {
    const std::size_t guard = opts_.vram_guard_bytes + mtp_pin_reserve;
    ccfg.l1_vram_bytes = (free_vram > guard) ? (free_vram - guard) : (512ULL << 20);
  }

  if (opts_.l2_ram_override_bytes > 0) {
    ccfg.l2_ram_bytes = opts_.l2_ram_override_bytes;
  } else {
    const std::size_t avail_ram = query_host_available_ram_bytes();
    ccfg.l2_ram_bytes =
        (avail_ram > opts_.ram_guard_bytes) ? (avail_ram - opts_.ram_guard_bytes) : (4ULL << 30);
  }

  cache_ = std::make_unique<Mxfp4ExpertCache>(manifest_, ccfg);

  // 4. Pin Hot-K (auto: 512 on >=20 GiB, router-bias-ranked 64 on <=16 GiB) MTP experts in VRAM!
  if (want_pin_mtp) {
    std::vector<int> preferred_eids;
    if (resolved_mtp_hot < n_exp_mtp && spine_.mtp().moe.router_biases != nullptr) {
      std::vector<float> h_rb(static_cast<std::size_t>(n_exp_mtp), 0.0f);
      LECHATON_CUDA_CHECK(cudaMemcpy(
          h_rb.data(), spine_.mtp().moe.router_biases,
          static_cast<std::size_t>(n_exp_mtp) * sizeof(float), cudaMemcpyDeviceToHost));
      preferred_eids.resize(static_cast<std::size_t>(n_exp_mtp));
      for (int e = 0; e < n_exp_mtp; ++e) preferred_eids[static_cast<std::size_t>(e)] = e;
      std::stable_sort(preferred_eids.begin(), preferred_eids.end(), [&](int a, int b) {
        return h_rb[static_cast<std::size_t>(a)] > h_rb[static_cast<std::size_t>(b)];
      });
    }
    const int pinned = cache_->pin_mtp_experts(
        manifest_.config.num_moe_layers, resolved_mtp_hot, preferred_eids, copy_stream_);
    if (pinned > 0) {
      mtp_topk_ = (pinned >= n_exp_mtp)
                      ? manifest_.config.moe.num_experts_per_tok
                      : std::min(6, manifest_.config.moe.num_experts_per_tok);
    }
  }

  // 5. Optional L1B Secondary Peer GPU Expert Pool (e.g. sidecar GPU via spin-mailbox!)
  if (opts_.sidecar_device >= 0 && opts_.sidecar_device != opts_.primary_device) {
    peer_pool_.init(manifest_, *cache_, opts_.primary_device, opts_.sidecar_device);
  }

  // 6. Initialize 2-bit L2-resident proxy draft head on GPU directly from target lm_head!
  if (opts_.use_mtp && spine_.mtp().loaded) {
    init_fast_mtp_proxy();
  }

  // 7. Startup calibration for AVX2 ReLU^2-sparse CPU miss fallback!
  if (opts_.cpu_experts_mode != 0 && manifest_.config.moe.expert_latent_dim == 768 &&
      manifest_.config.moe.expert_hidden_dim == 4096) {
    cpu_pool_ = std::make_unique<CpuMxfp4ExpertPool>(0);
    calibrate_cpu_offload();
  }

  // 8. Configure Spec2 policy defaults
  spec2_.cfg.max_t = std::clamp(opts_.mtp_steps + 1, 2, kMaxBatch);
  spec2_.cfg.mtp_max_depth = std::clamp(opts_.mtp_steps, 1, kMaxBatch - 1);
  spec2_.cfg.use_mtp = opts_.spec_mtp && spine_.mtp().loaded;
  spec2_.cfg.use_look = opts_.spec_mtp;

  const int nb = static_cast<int>(spine_.blocks().size());
  tap_blocks_.clear();
  if (!opts_.tap_blocks.empty()) {
    for (int b : opts_.tap_blocks) {
      const int cb = std::clamp(b, 0, std::max(0, nb - 1));
      if (std::find(tap_blocks_.begin(), tap_blocks_.end(), cb) == tap_blocks_.end()) {
        tap_blocks_.push_back(cb);
      }
    }
    std::sort(tap_blocks_.begin(), tap_blocks_.end());
    if (tap_blocks_.size() > 40) tap_blocks_.resize(40);
  }
  if (tap_blocks_.empty()) {
    if (nb >= 8) {
      for (int k = 1; k <= 8; ++k) {
        tap_blocks_.push_back(std::max(0, (k * nb) / 8 - 1));
      }
    } else if (nb >= 4) {
      tap_blocks_ = {std::max(0, nb / 4 - 1), std::max(0, nb / 2 - 1),
                     std::max(0, (3 * nb) / 4 - 1), nb - 1};
    } else if (nb > 0) {
      tap_blocks_ = {nb - 1};
    }
  }
  steer_block_active_.assign(static_cast<std::size_t>(std::max(1, nb)), 0);
  ablate_block_mask_.assign(static_cast<std::size_t>(std::max(1, nb)), 0u);
  if (!opts_.tap_socket.empty() && !tap_blocks_.empty()) {
    tap_streamer_ = std::make_unique<TapStreamer>(
        opts_.tap_socket, manifest_.config.dim, static_cast<std::int32_t>(tap_blocks_.size()));
  }
  reset_state();
}

NemoChonkRuntime::~NemoChonkRuntime() {
  tap_streamer_.reset();
  destroy_mtp_graphs();
  cpu_pool_.reset();
  cache_.reset();
  free_state_and_scratch();
  spine_.release();
  kernels::trunk_set_second_stream(nullptr);
  if (mtp_join_ev_) cudaEventDestroy(mtp_join_ev_);
  if (mtp_fork_ev_) cudaEventDestroy(mtp_fork_ev_);
  if (aux_done_ev_) cudaEventDestroy(aux_done_ev_);
  if (down_done_ev_) cudaEventDestroy(down_done_ev_);
  if (meta_done_ev_) cudaEventDestroy(meta_done_ev_);
  if (route_ready_ev_) cudaEventDestroy(route_ready_ev_);
  if (copy_done_ev_) cudaEventDestroy(copy_done_ev_);
  if (cpu_d2h_stream_) cudaStreamDestroy(cpu_d2h_stream_);
  if (copy_stream_) cudaStreamDestroy(copy_stream_);
  if (aux_stream_) cudaStreamDestroy(aux_stream_);
  if (compute_stream_) cudaStreamDestroy(compute_stream_);
}

void NemoChonkRuntime::calibrate_cpu_offload() {
  if (!cpu_pool_) {
    cpu_offload_enabled_ = false;
    return;
  }
  if (opts_.cpu_experts_mode == 0) {
    cpu_offload_enabled_ = false;
    return;
  }
  if (opts_.cpu_experts_mode > 0) {
    cpu_offload_enabled_ = true;
    return;
  }
  // Auto-calibration (mirrors Strata's `cpu_off_pool_frac = 0.35` on primary GPU):
  // When L1 holds >= 35% of experts on fast PCIe 4.0 x16, H2D copy beats CPU execution (~140 us
  // PCIe vs ~500 us AVX2). Measure both on a 3.19 MiB synthetic buffer and enable CPU miss compute
  // automatically if CPU is competitive OR L1 resident fraction drops below 35%!
  const std::size_t exp_b = manifest_.config.moe.expert_mxfp4_bytes();
  std::vector<std::uint8_t> dummy(exp_b, 0x22u);
  cpu_us_per_expert_ = cpu_pool_->benchmark_us_per_expert(dummy.data(), 4);

  // Quick PCIe H2D timing using pinned host bounce + staging slot 0
  void* h_pin = nullptr;
  if (cudaHostAlloc(&h_pin, exp_b, cudaHostAllocPortable) == cudaSuccess) {
    std::memcpy(h_pin, dummy.data(), exp_b);
    void* d_dst = cache_->l1_staging_ptr(0);
    cudaMemcpyAsync(d_dst, h_pin, exp_b, cudaMemcpyHostToDevice, copy_stream_);
    cudaStreamSynchronize(copy_stream_);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) {
      cudaMemcpyAsync(d_dst, h_pin, exp_b, cudaMemcpyHostToDevice, copy_stream_);
    }
    cudaStreamSynchronize(copy_stream_);
    const auto t1 = std::chrono::steady_clock::now();
    pcie_us_per_expert_ =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / 4.0;
    cudaFreeHost(h_pin);
  } else {
    cudaGetLastError();
    pcie_us_per_expert_ = 200.0;
  }

  const double l1_frac = cache_ ? cache_->l1_resident_fraction() : 0.0;
  // Enable CPU cold-miss offload when CPU is faster than 1.5x PCIe OR when L1 shrinks < 35% and
  // CPU is faster than 3.0x PCIe (overlaps behind GPU mixer/L1 hits!)
  cpu_offload_enabled_ =
      (cpu_us_per_expert_ <= pcie_us_per_expert_ * 1.5) ||
      (l1_frac < 0.35 && cpu_us_per_expert_ <= pcie_us_per_expert_ * 3.0);
}

void NemoChonkRuntime::destroy_mtp_graphs() {
  auto dg = [](cudaGraphExec_t& g) {
    if (g) {
      cudaGraphExecDestroy(g);
      g = nullptr;
    }
  };
  dg(g_mtp_step0_);
  dg(g_mtp_reuse_);
  dg(g_mtp_chain_ab_);
  dg(g_mtp_chain_ba_);
}

void NemoChonkRuntime::allocate_state_and_scratch() {
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int num_res = c.wide_residual.num_residuals;
  const int topk = c.moe.num_experts_per_tok;

  auto malloc_f32 = [](std::size_t n) -> float* {
    float* p = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
  };

  // 1. GDP recurrent states + compact zero-history verify buffers (~9 MiB total vs 242 MiB!)
  d_gdp_ssm_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  d_gdp_conv_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  d_gdp_ver_fused_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  const std::size_t ver_row_elems =
      static_cast<std::size_t>(c.gdp.conv_dim() + c.gdp.out_dim() +
                               c.gdp.n_v_heads * (1 + c.gdp.num_householder));

  std::vector<kernels::GdpCommitDesc> cdescs;
  cdescs.reserve(static_cast<std::size_t>(c.num_gdp_layers));
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    d_gdp_ssm_[i] = malloc_f32(ssm_elems);
    d_gdp_conv_[i] = malloc_f32(conv_elems);
    if (opts_.spec_mtp) {
      LECHATON_CUDA_CHECK(cudaMalloc(
          &d_gdp_ver_fused_[i],
          static_cast<std::size_t>(kMaxBatch) * ver_row_elems * sizeof(__nv_bfloat16)));
    }
  }
  if (opts_.spec_mtp && c.num_gdp_layers > 0) {
    for (const auto& bw : spine_.blocks()) {
      if (bw.spec.mixer != MixerType::GDP) continue;
      const int g = bw.spec.gdp_idx;
      kernels::GdpCommitDesc d{};
      d.ver_fused = d_gdp_ver_fused_[g];
      d.conv_state = d_gdp_conv_[g];
      d.conv_w = bw.gdp.conv_w;
      d.A_log = bw.gdp.A_log;
      d.dt_bias = bw.gdp.dt_bias;
      d.ssm = d_gdp_ssm_[g];
      cdescs.push_back(d);
    }
    LECHATON_CUDA_CHECK(cudaMalloc(
        &d_gdp_commit_descs_, cdescs.size() * sizeof(kernels::GdpCommitDesc)));
    LECHATON_CUDA_CHECK(cudaMemcpy(
        d_gdp_commit_descs_, cdescs.data(), cdescs.size() * sizeof(kernels::GdpCommitDesc),
        cudaMemcpyHostToDevice));
  }

  // 2. Elastic DSA KV + Indexer K caches (CUDA VMM `KvArena` when available, else `cudaMalloc`)!
  const std::size_t kv_row_bytes =
      opts_.fp8_kv ? static_cast<std::size_t>(kernels::kDsaFp8KvRowBytes)
                   : static_cast<std::size_t>(2 * c.head_dim * sizeof(__nv_bfloat16));
  const std::size_t idx_row_bytes = static_cast<std::size_t>(kernels::kDsaFp8IdxRowBytes);
  d_dsa_kv_.resize(static_cast<std::size_t>(c.num_dsa_layers), nullptr);
  d_dsa_idx_k_.resize(static_cast<std::size_t>(c.num_dsa_layers), nullptr);

  initial_kv_cap_ = std::min<std::size_t>(std::max<std::size_t>(opts_.max_ctx, 1ULL), 8192ULL);
  if (c.num_dsa_layers > 0 && kv_arena_.init(opts_.primary_device, std::max<std::size_t>(opts_.max_ctx, 1ULL))) {
    bool ok = true;
    for (int i = 0; i < c.num_dsa_layers; ++i) {
      d_dsa_kv_[i] = kv_arena_.add(kv_row_bytes);
      d_dsa_idx_k_[i] = static_cast<std::uint8_t*>(kv_arena_.add(idx_row_bytes));
      if (!d_dsa_kv_[i] || !d_dsa_idx_k_[i]) ok = false;
    }
    d_idx_scores_ = static_cast<float*>(kv_arena_.add(sizeof(float)));
    if (!d_idx_scores_) ok = false;
    if (ok && kv_arena_.ensure(initial_kv_cap_)) {
      kv_cap_ = initial_kv_cap_;
    } else {
      kv_arena_.release_all();
      std::fill(d_dsa_kv_.begin(), d_dsa_kv_.end(), nullptr);
      std::fill(d_dsa_idx_k_.begin(), d_dsa_idx_k_.end(), nullptr);
      d_idx_scores_ = nullptr;
    }
  }
  if (!kv_arena_.active()) {
    kv_cap_ = std::min<std::size_t>(std::max<std::size_t>(opts_.max_ctx, 1ULL), 16384ULL);
    initial_kv_cap_ = kv_cap_;
    for (int i = 0; i < c.num_dsa_layers; ++i) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_dsa_kv_[i], kv_cap_ * kv_row_bytes));
      LECHATON_CUDA_CHECK(cudaMalloc(&d_dsa_idx_k_[i], kv_cap_ * idx_row_bytes));
    }
    d_idx_scores_ = malloc_f32(kv_cap_);
  }

  // 3. Fast Partial-MTP bounded power-of-2 symmetric-INT8 NoPE MQA ring (~4.06 MiB @ W=8192!)
  if (spine_.mtp().loaded) {
    mtp_w_ = round_pow2_clamped(opts_.mtp_window > 0 ? opts_.mtp_window : 8192, 1024, 32768);
    const std::size_t hd = static_cast<std::size_t>(c.head_dim);
    LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_kc_i8_, static_cast<std::size_t>(mtp_w_) * hd));
    LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_vc_i8_, static_cast<std::size_t>(mtp_w_) * hd));
    d_mtp_ks_f32_ = malloc_f32(static_cast<std::size_t>(mtp_w_));
    d_mtp_vs_f32_ = malloc_f32(static_cast<std::size_t>(mtp_w_));
    LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_ring_meta_, sizeof(kernels::MtpRingMeta)));
    LECHATON_CUDA_CHECK(cudaMallocHost(&h_mtp_ring_meta_, sizeof(kernels::MtpRingMeta)));
    // Split-KV scratch for up to 32 splits x 16 heads x 256 dims x kMaxBatch
    d_mtp_split_o_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * 32ULL * c.n_heads * hd);
    d_mtp_split_ml_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * 32ULL * c.n_heads * 2ULL);
    d_mtp_u0_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
    d_mtp_u0_e_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
    d_mtp_u1_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
    d_mtp_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
    d_mtp_out_b_ = malloc_f32(H);
    d_mtp_u0_anchor_ = malloc_f32(H);
    d_mtp_x_attn_anchor_ = malloc_f32(H);
    if (!spine_.mtp().linear_split) {
      d_mtp_cat_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * 2 * H);
    }
  }

  // 4. Activation scratch (sized for kMaxBatch = 8, zero redundant split buffers!)
  d_embed_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_streams_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * num_res * H);
  d_x_attn_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_x_shortcut_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_x_ffn_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_mixer_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_shared_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_routed_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  const int ffn_max = std::max(c.hidden_dim, c.moe.expert_hidden_dim * c.moe.num_shared_experts);
  d_ffn_mid_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * ffn_max);
  d_routed_in_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim);
  d_routed_lat_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim);
  d_routed_norm_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim);
  d_exp_act_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * topk * c.moe.expert_hidden_dim);
  d_exp_partial_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * topk * c.moe.expert_latent_dim);
  d_router_logits_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.num_experts);
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_topk_ids_, static_cast<std::size_t>(kMaxBatch) * topk * sizeof(int)));
  d_topk_weights_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * topk);
  LECHATON_CUDA_CHECK(cudaMalloc(&d_res_mask_, c.moe.num_experts));

  // GDP strided fused scratch
  d_gdp_qkv_gate_ =
      malloc_f32(static_cast<std::size_t>(kMaxBatch) * (c.gdp.conv_dim() + c.gdp.out_dim()));
  d_gdp_decay_beta_ =
      malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.n_v_heads * (1 + c.gdp.num_householder));
  d_gdp_o_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.out_dim());
  d_gdp_onorm_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.out_dim());

  // DSA strided fused scratch
  d_dsa_qkv_ =
      malloc_f32(static_cast<std::size_t>(kMaxBatch) * (c.n_heads + 2 * c.n_kv_heads) * c.head_dim);
  d_dsa_o_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.n_heads * c.head_dim);
  d_idx_qin_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_idx_q_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.dsa.n_heads * c.dsa.head_dim);
  d_idx_kw_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * (c.dsa.head_dim + c.dsa.n_heads));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_idx_topk_, c.dsa.topk * sizeof(int)));

  // Output scratch
  d_final_h_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_last_h_ = malloc_f32(H);
  d_logits_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.vocab_size);
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_argmax_id_, static_cast<std::size_t>(kMaxBatch) * sizeof(std::int32_t)));

  // Pinned host scratch
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_embed_tmp_, static_cast<std::size_t>(kMaxBatch) * H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_topk_ids_, static_cast<std::size_t>(kMaxBatch) * topk * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_topk_weights_, static_cast<std::size_t>(kMaxBatch) * topk * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_argmax_id_, static_cast<std::size_t>(kMaxBatch) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_cpu_latent_, static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_cpu_partial_,
      static_cast<std::size_t>(kMaxBatch) * topk * c.moe.expert_latent_dim * sizeof(float)));
  h_res_mask_.assign(static_cast<std::size_t>(c.moe.num_experts), 0);

  // Live multi-depth tap & multi-block FP32 extraction scratch
  const std::size_t live_tap_slots =
      std::max<std::size_t>(4ULL, std::max<std::size_t>(tap_blocks_.size(), spine_.blocks().size()));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_tap_buf_,
      static_cast<std::size_t>(kMaxBatch) * live_tap_slots * static_cast<std::size_t>(H) *
          sizeof(__nv_bfloat16)));
  extract_buf_slots_ = std::max<std::size_t>(4ULL, spine_.blocks().size());
  d_extract_buf_ = malloc_f32(extract_buf_slots_ * static_cast<std::size_t>(H));
}

void NemoChonkRuntime::init_fast_mtp_proxy() {
  const auto& c = manifest_.config;
  if (c.dim != 3072 || c.vocab_size <= 0) {
    mtp_proxy_ready_ = false;
    return;
  }
  const int V = c.vocab_size;
  const int n_base = std::min(kernels::kMtpProxyBase, V);

  mtp_in_sub_.assign(static_cast<std::size_t>(V), 0u);
  mtp_ctx_ids_.assign(static_cast<std::size_t>(kernels::kMtpProxyCtx), -1);
  std::vector<std::int32_t> base_toks(static_cast<std::size_t>(kernels::kMtpProxyBase), -1);
  // Tekken assigns tokens 0..1023 (control/tool/bytes) + 1024..16383 in BPE merge frequency order!
  for (int i = 0; i < n_base; ++i) {
    base_toks[static_cast<std::size_t>(i)] = i;
    mtp_in_sub_[static_cast<std::size_t>(i)] = 1u;
  }

  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_dvocab_, static_cast<std::size_t>(kernels::kMtpProxyRows) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_proxy_codes_,
      static_cast<std::size_t>(kernels::kMtpProxyTiles) * 48ULL * 32ULL * sizeof(uint4)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_proxy_scales_,
      static_cast<std::size_t>(kernels::kMtpProxyTiles) * 48ULL * 32ULL * sizeof(__half2)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_proxy_act_, 96ULL * sizeof(kernels::MtpActBlk32)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_proxy_tm_, static_cast<std::size_t>(kernels::kMtpProxyTiles) * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_proxy_tz_, static_cast<std::size_t>(kernels::kMtpProxyTiles) * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_proxy_cval_, static_cast<std::size_t>(kernels::kMtpProxyTiles) * 4ULL * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_proxy_crow_,
      static_cast<std::size_t>(kernels::kMtpProxyTiles) * 4ULL * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_ctx_rows_, static_cast<std::size_t>(kernels::kMtpProxyCtx) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_mtp_ctx_toks_, static_cast<std::size_t>(kernels::kMtpProxyCtx) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_mtp_ctx_rows_, static_cast<std::size_t>(kernels::kMtpProxyCtx) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMallocHost(
      &h_mtp_ctx_toks_, static_cast<std::size_t>(kernels::kMtpProxyCtx) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_proxy_out_, sizeof(kernels::MtpProxyResult)));
  LECHATON_CUDA_CHECK(cudaMallocHost(&h_mtp_proxy_out_, sizeof(kernels::MtpProxyResult)));

  // Mark dynamic context slots unused (-1) and pack 16,384 base rows straight from lm_head on GPU!
  LECHATON_CUDA_CHECK(cudaMemsetAsync(
      d_mtp_dvocab_ + kernels::kMtpProxyBase, 0xFF,
      static_cast<std::size_t>(kernels::kMtpProxyCtx) * sizeof(std::int32_t), compute_stream_));
  std::int32_t* d_base_toks = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_base_toks, static_cast<std::size_t>(kernels::kMtpProxyBase) * sizeof(std::int32_t)));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      d_base_toks, base_toks.data(),
      static_cast<std::size_t>(kernels::kMtpProxyBase) * sizeof(std::int32_t),
      cudaMemcpyHostToDevice, compute_stream_));
  kernels::launch_mtp_proxy_pack_rows(
      make_mtp_lm_view(), nullptr, d_base_toks, kernels::kMtpProxyBase,
      d_mtp_dvocab_, d_mtp_proxy_codes_, d_mtp_proxy_scales_, compute_stream_);
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  LECHATON_CUDA_CHECK(cudaFree(d_base_toks));
  mtp_proxy_ready_ = true;
}

kernels::MtpLmHeadView NemoChonkRuntime::make_mtp_lm_view() const noexcept {
  const auto& lm = spine_.lm_head();
  kernels::MtpLmHeadView v{};
  if (lm.is_s8k) {
    v.fmt = kernels::MtpLmHeadFmt::S8_K;
    v.i8 = lm.i8;
    v.i8_scale = lm.i8_scale;
  } else if (lm.is_mxfp8) {
    v.fmt = kernels::MtpLmHeadFmt::MXFP8;
    v.fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(lm.fp8);
    v.fp8_scale = lm.scale;
  } else {
    v.fmt = kernels::MtpLmHeadFmt::BF16;
    v.bf = lm.bf16;
  }
  return v;
}

void NemoChonkRuntime::free_state_and_scratch() {
  cudaSetDevice(opts_.primary_device);
  auto cf = [](auto*& p) {
    if (p) {
      cudaFree(p);
      p = nullptr;
    }
  };
  for (auto*& p : d_gdp_ssm_) cf(p);
  for (auto*& p : d_gdp_conv_) cf(p);
  for (auto*& p : d_gdp_ver_fused_) cf(p);
  cf(d_gdp_commit_descs_);

  if (kv_arena_.active()) {
    kv_arena_.release_all();
    d_dsa_kv_.clear();
    d_dsa_idx_k_.clear();
    d_idx_scores_ = nullptr;
  } else {
    for (auto*& p : d_dsa_kv_) cf(p);
    for (auto*& p : d_dsa_idx_k_) cf(p);
    cf(d_idx_scores_);
  }
  kv_cap_ = 0;

  cf(d_mtp_kc_i8_);
  cf(d_mtp_vc_i8_);
  cf(d_mtp_ks_f32_);
  cf(d_mtp_vs_f32_);
  cf(d_mtp_ring_meta_);
  cf(d_mtp_split_o_);
  cf(d_mtp_split_ml_);
  cf(d_mtp_dvocab_);
  cf(d_mtp_proxy_codes_);
  cf(d_mtp_proxy_scales_);
  cf(d_mtp_proxy_act_);
  cf(d_mtp_proxy_tm_);
  cf(d_mtp_proxy_tz_);
  cf(d_mtp_proxy_cval_);
  cf(d_mtp_proxy_crow_);
  cf(d_mtp_ctx_rows_);
  cf(d_mtp_ctx_toks_);
  cf(d_mtp_proxy_out_);

  cf(d_embed_);
  cf(d_streams_);
  cf(d_x_attn_);
  cf(d_x_shortcut_);
  cf(d_x_ffn_);
  cf(d_mixer_out_);
  cf(d_shared_out_);
  cf(d_routed_out_);
  cf(d_ffn_mid_);
  cf(d_routed_in_);
  cf(d_routed_lat_);
  cf(d_routed_norm_);
  cf(d_exp_act_);
  cf(d_exp_partial_);
  cf(d_router_logits_);
  cf(d_topk_ids_);
  cf(d_topk_weights_);
  cf(d_res_mask_);

  cf(d_gdp_qkv_gate_);
  cf(d_gdp_decay_beta_);
  cf(d_gdp_o_);
  cf(d_gdp_onorm_);

  cf(d_dsa_qkv_);
  cf(d_dsa_o_);
  cf(d_idx_qin_);
  cf(d_idx_q_);
  cf(d_idx_kw_);
  cf(d_idx_topk_);

  cf(d_final_h_);
  cf(d_last_h_);
  cf(d_logits_);
  cf(d_argmax_id_);
  cf(d_mtp_u0_);
  cf(d_mtp_u0_e_);
  cf(d_mtp_u1_);
  cf(d_mtp_out_);
  cf(d_mtp_out_b_);
  cf(d_mtp_u0_anchor_);
  cf(d_mtp_x_attn_anchor_);
  cf(d_mtp_cat_);
  cf(d_tap_buf_);
  cf(d_extract_buf_);
  extract_buf_slots_ = 0;
  cf(d_steer_table_);
  cf(d_ablate_vecs_);
  cf(d_ablate_betas_);
  cf(d_ablate_smasks_);
  cf(d_patch_vec_);

  auto cfh = [](auto*& p) {
    if (p) {
      cudaFreeHost(p);
      p = nullptr;
    }
  };
  cfh(h_mtp_ring_meta_);
  cfh(h_mtp_ctx_rows_);
  cfh(h_mtp_ctx_toks_);
  cfh(h_mtp_proxy_out_);
  cfh(h_embed_tmp_);
  cfh(h_topk_ids_);
  cfh(h_topk_weights_);
  cfh(h_argmax_id_);
  cfh(h_cpu_latent_);
  cfh(h_cpu_partial_);
}

void NemoChonkRuntime::ensure_kv_capacity(std::size_t needed_tokens) {
  if (needed_tokens <= kv_cap_) return;
  if (needed_tokens > opts_.max_ctx) {
    throw std::runtime_error("NemoChonkRuntime: max_ctx exceeded");
  }
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(aux_stream_));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));

  if (kv_arena_.active()) {
    const std::size_t need_bytes = kv_arena_.bytes_for(needed_tokens);
    const std::size_t cur_bytes = kv_arena_.mapped_bytes();
    const std::size_t delta = (need_bytes > cur_bytes) ? (need_bytes - cur_bytes) : 0;
    if (delta > 0) {
      std::size_t free_vram = 0, total_vram = 0;
      LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
      const std::size_t target_free = delta + (128ULL << 20);
      if (free_vram < target_free && cache_) {
        cache_->shrink_l1_bytes(target_free - free_vram);
      }
    }
    if (!kv_arena_.ensure(needed_tokens)) {
      // Retry once after aggressively shrinking L1
      if (cache_) cache_->shrink_l1_bytes(delta + (256ULL << 20));
      if (!kv_arena_.ensure(needed_tokens)) {
        throw std::runtime_error("NemoChonkRuntime: VMM elastic KV OOM");
      }
    }
    const std::size_t old_cap = kv_cap_;
    kv_cap_ = needed_tokens;
    if (needed_tokens > old_cap + 4096) {
      std::cerr << "[lechaton] VMM elastic KV grew: " << old_cap << " -> " << kv_cap_
                << " tok (" << (kv_arena_.mapped_bytes() / (1024.0 * 1024.0))
                << " MiB mapped, L1 slots=" << (cache_ ? cache_->stats().l1_slots : 0) << ")\n";
    }
    return;
  }

  // Fallback cudaMalloc reallocation path when VMM is unavailable
  std::size_t new_cap = std::max<std::size_t>(1ULL, kv_cap_);
  while (new_cap < needed_tokens) {
    new_cap = (new_cap <= opts_.max_ctx / 2) ? (new_cap * 2) : opts_.max_ctx;
  }
  if (new_cap > opts_.max_ctx) new_cap = opts_.max_ctx;

  const auto& c = manifest_.config;
  const std::size_t kv_row_bytes =
      opts_.fp8_kv ? static_cast<std::size_t>(kernels::kDsaFp8KvRowBytes)
                   : static_cast<std::size_t>(2 * c.head_dim * sizeof(__nv_bfloat16));
  const std::size_t idx_row_bytes = static_cast<std::size_t>(kernels::kDsaFp8IdxRowBytes);
  const std::size_t net_growth =
      (new_cap - kv_cap_) * (d_dsa_kv_.size() * (kv_row_bytes + idx_row_bytes) + sizeof(float));
  const std::size_t target_free = net_growth + new_cap * kv_row_bytes + (128ULL << 20);

  std::size_t free_vram = 0, total_vram = 0;
  LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  if (free_vram < target_free && cache_) {
    cache_->shrink_l1_bytes(target_free - free_vram);
  }

  const std::size_t live_rows =
      std::min(kv_cap_, static_cast<std::size_t>(seq_len_ + kMaxBatch));
  auto grow_buf = [&](void*& ptr, std::size_t row_bytes, bool copy_live) {
    if (!ptr) return;
    void* next = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&next, new_cap * row_bytes));
    if (copy_live && live_rows > 0) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          next, ptr, live_rows * row_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
      LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    }
    LECHATON_CUDA_CHECK(cudaFree(ptr));
    ptr = next;
  };
  {
    void* p = d_idx_scores_;
    grow_buf(p, sizeof(float), false);
    d_idx_scores_ = static_cast<float*>(p);
  }
  for (std::size_t i = 0; i < d_dsa_kv_.size(); ++i) {
    grow_buf(d_dsa_kv_[i], kv_row_bytes, true);
    void* p = d_dsa_idx_k_[i];
    grow_buf(p, idx_row_bytes, true);
    d_dsa_idx_k_[i] = static_cast<std::uint8_t*>(p);
  }
  kv_cap_ = new_cap;
}

void NemoChonkRuntime::reset_state() {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const auto& c = manifest_.config;
  const std::size_t ssm_bytes =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim * sizeof(float);
  const std::size_t conv_bytes =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim() * sizeof(float);
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    LECHATON_CUDA_CHECK(cudaMemsetAsync(d_gdp_ssm_[i], 0, ssm_bytes, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemsetAsync(d_gdp_conv_[i], 0, conv_bytes, compute_stream_));
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(aux_stream_));

  // Unmap elastic VMM tail KV granules & restore any shrunk L1 expert chunks!
  if (kv_arena_.active() && kv_cap_ > initial_kv_cap_) {
    kv_arena_.shrink(initial_kv_cap_);
    kv_cap_ = initial_kv_cap_;
    if (cache_) {
      cache_->restore_l1_chunks(opts_.vram_guard_bytes);
    }
  }
  mtp_reset_ring(0);
  seq_len_ = 0;
  prefix_snap_valid_ = false;
  prefix_snap_mtp_primed_ = false;
  prefix_snap_tokens_.clear();
}

void NemoChonkRuntime::commit_gdp_verified(int n_commit) {
  if (n_commit <= 0 || !d_gdp_commit_descs_) return;
  const auto& c = manifest_.config;
  kernels::launch_gdp_commit_all_f32(
      d_gdp_commit_descs_, c.num_gdp_layers, n_commit,
      c.gdp.decay_lower_bound.has_value(),
      c.gdp.decay_lower_bound.value_or(-1e30f),
      compute_stream_);
}

void NemoChonkRuntime::save_decision_prefix_snap() {
  const auto& c = manifest_.config;
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  const std::size_t ssm_bytes = ssm_elems * sizeof(float);
  const std::size_t conv_bytes = conv_elems * sizeof(float);
  h_gdp_ssm_snap_.resize(static_cast<std::size_t>(c.num_gdp_layers));
  h_gdp_conv_snap_.resize(static_cast<std::size_t>(c.num_gdp_layers));
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    h_gdp_ssm_snap_[i].resize(ssm_elems);
    h_gdp_conv_snap_[i].resize(conv_elems);
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        h_gdp_ssm_snap_[i].data(), d_gdp_ssm_[i], ssm_bytes,
        cudaMemcpyDeviceToHost, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        h_gdp_conv_snap_[i].data(), d_gdp_conv_[i], conv_bytes,
        cudaMemcpyDeviceToHost, compute_stream_));
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

void NemoChonkRuntime::restore_decision_prefix_snap() {
  const auto& c = manifest_.config;
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  const std::size_t ssm_bytes = ssm_elems * sizeof(float);
  const std::size_t conv_bytes = conv_elems * sizeof(float);
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_gdp_ssm_[i], h_gdp_ssm_snap_[i].data(), ssm_bytes,
        cudaMemcpyHostToDevice, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_gdp_conv_[i], h_gdp_conv_snap_[i].data(), conv_bytes,
        cudaMemcpyHostToDevice, compute_stream_));
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

void NemoChonkRuntime::embed_tokens_to_gpu(
    const std::int32_t* token_ids, int TB, float* d_dst_h, cudaStream_t stream) {
  if (!stream) stream = compute_stream_;
  const int H = manifest_.config.dim;
  if (spine_.embed_on_cpu()) {
    const int cap = kMaxBatch;
    for (int off = 0; off < TB; off += cap) {
      const int n = std::min(cap, TB - off);
      if (off > 0) LECHATON_CUDA_CHECK(cudaStreamSynchronize(stream));
      for (int t = 0; t < n; ++t) {
        std::int32_t tid = token_ids[off + t];
        if (tid < 0 || tid >= manifest_.config.vocab_size) tid = 0;
        const __nv_bfloat16* row =
            spine_.tok_embeddings() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(H);
        const auto* raw = reinterpret_cast<const std::uint16_t*>(row);
        float* dst_row = h_embed_tmp_ + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
        for (int i = 0; i < H; ++i) {
          const std::uint32_t u = static_cast<std::uint32_t>(raw[i]) << 16;
          float f = 0.0f;
          std::memcpy(&f, &u, sizeof(float));
          dst_row[i] = f;
        }
      }
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_dst_h + static_cast<std::size_t>(off) * H, h_embed_tmp_,
          static_cast<std::size_t>(n) * static_cast<std::size_t>(H) * sizeof(float),
          cudaMemcpyHostToDevice, stream));
    }
  } else {
    for (int t = 0; t < TB; ++t) {
      std::int32_t tid = token_ids[t];
      if (tid < 0 || tid >= manifest_.config.vocab_size) tid = 0;
      const __nv_bfloat16* row =
          spine_.tok_embeddings() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(H);
      gather_embed_bf16_to_f32_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
          row, d_dst_h + static_cast<std::size_t>(t) * H, H);
    }
  }
}

void NemoChonkRuntime::run_gdp_block_batch(
    const BlockWeights& bw, const float* d_x_attn, float* d_out, int TB, bool verify_ro) {
  const auto& c = manifest_.config;
  const int conv_dim = c.gdp.conv_dim();
  const int out_dim = c.gdp.out_dim();
  const int qg_stride = conv_dim + out_dim;
  const int db_stride = c.gdp.n_v_heads * (1 + c.gdp.num_householder);

  launch_linear_weight_f32(bw.gdp.wqkv_gate, d_x_attn, d_gdp_qkv_gate_, TB, compute_stream_);
  launch_linear_weight_f32(bw.gdp.w_decay_beta, d_x_attn, d_gdp_decay_beta_, TB, compute_stream_);

  const bool nano_geom = (c.gdp.n_v_heads == 24 && c.gdp.qk_head_dim == 128 &&
                          c.gdp.v_head_dim == 64 && c.gdp.num_householder == 3 &&
                          c.gdp.conv_kernel_size == 4);

  if (verify_ro && nano_geom && d_gdp_ver_fused_[bw.spec.gdp_idx] != nullptr) {
    // Zero-history read-only verify: leaves d_gdp_ssm_/d_gdp_conv_ untouched and packs compact BF16!
    kernels::GdpCommitDesc desc{};
    desc.ver_fused = d_gdp_ver_fused_[bw.spec.gdp_idx];
    desc.conv_state = d_gdp_conv_[bw.spec.gdp_idx];
    desc.conv_w = bw.gdp.conv_w;
    desc.A_log = bw.gdp.A_log;
    desc.dt_bias = bw.gdp.dt_bias;
    desc.ssm = d_gdp_ssm_[bw.spec.gdp_idx];
    kernels::launch_gdp_verify_ro_f32(
        d_gdp_qkv_gate_, d_gdp_decay_beta_, desc, bw.gdp.o_norm,
        d_gdp_o_, d_gdp_onorm_, TB,
        c.gdp.decay_lower_bound.has_value(),
        c.gdp.decay_lower_bound.value_or(-1e30f),
        c.norm_eps, compute_stream_);
  } else {
    // Strided in-place conv1d + recurrence + o-norm directly on fused buffers (ZERO split kernel!)
    kernels::launch_gdp_conv1d_silu_f32(
        d_gdp_qkv_gate_, d_gdp_conv_[bw.spec.gdp_idx], bw.gdp.conv_w,
        TB, conv_dim, c.gdp.conv_kernel_size, compute_stream_, nullptr, qg_stride);

    kernels::launch_gdp_recurrence_f32(
        d_gdp_qkv_gate_,
        d_gdp_decay_beta_,
        d_gdp_decay_beta_ + c.gdp.n_v_heads,
        bw.gdp.A_log, bw.gdp.dt_bias,
        d_gdp_ssm_[bw.spec.gdp_idx], d_gdp_o_,
        TB, c.gdp.n_v_heads, c.gdp.qk_head_dim, c.gdp.v_head_dim, c.gdp.num_householder,
        c.gdp.decay_lower_bound.has_value(),
        c.gdp.decay_lower_bound.value_or(-1e30f), compute_stream_, nullptr,
        qg_stride, db_stride);

    kernels::launch_gdp_mamba2_o_norm_f32(
        d_gdp_o_, d_gdp_qkv_gate_ + conv_dim, bw.gdp.o_norm, d_gdp_onorm_,
        TB, c.gdp.n_v_heads, c.gdp.v_head_dim, c.norm_eps, compute_stream_, qg_stride);
  }

  launch_linear_weight_f32(bw.gdp.wo, d_gdp_onorm_, d_out, TB, compute_stream_);
}

void NemoChonkRuntime::run_dsa_block_batch(
    const DsaLayerWeights& dsa, int dsa_slot, int base_pos, int TB,
    const float* d_x_attn, float* d_out) {
  const auto& c = manifest_.config;
  const auto& dcfg = c.dsa;
  void* kv_buf = d_dsa_kv_[dsa_slot];
  std::uint8_t* idx_k_buf = d_dsa_idx_k_[dsa_slot];

  const int q_sz = c.n_heads * c.head_dim;
  const int kv_sz = c.n_kv_heads * c.head_dim;
  const int qkv_stride = q_sz + 2 * kv_sz;

  // Fused QKV projection (zero split kernel: all consumers read strided d_dsa_qkv_ directly!)
  launch_linear_weight_f32(dsa.wqkv, d_x_attn, d_dsa_qkv_, TB, compute_stream_);

  if (opts_.fp8_kv) {
    kernels::launch_dsa_kv_write_fp8_f32(
        d_dsa_qkv_ + q_sz, d_dsa_qkv_ + q_sz + kv_sz,
        static_cast<std::uint8_t*>(kv_buf), base_pos, TB,
        c.dsa.fp8_kv_cache_scale_floor, compute_stream_, qkv_stride);
  } else {
    kernels::launch_dsa_kv_write_bf16_f32(
        d_dsa_qkv_ + q_sz, d_dsa_qkv_ + q_sz + kv_sz,
        static_cast<__nv_bfloat16*>(kv_buf), base_pos, TB, compute_stream_, qkv_stride);
  }

  const bool any_sparse = (base_pos + TB > dcfg.topk);
  const int kw_stride = dcfg.head_dim + dcfg.n_heads;
  if (dsa.has_indexer) {
    launch_linear_weight_f32(dsa.indexer.wk_weights, d_x_attn, d_idx_kw_, TB, compute_stream_);
    kernels::launch_dsa_indexer_k_write_fp8_f32(
        d_idx_kw_, dsa.indexer.k_norm_w, dsa.indexer.k_norm_b, idx_k_buf,
        base_pos, TB, dcfg.head_dim, dcfg.norm_eps, c.dsa.fp8_indexer_k_amax_floor,
        compute_stream_, kw_stride);

    if (any_sparse) {
      kernels::launch_layernorm_f32(
          d_x_attn, dsa.indexer.q_input_norm_w, dsa.indexer.q_input_norm_b, d_idx_qin_,
          TB, c.dim, dcfg.norm_eps, compute_stream_);
      launch_linear_weight_f32(dsa.indexer.wq_b, d_idx_qin_, d_idx_q_, TB, compute_stream_);
    }
  }

  for (int t = 0; t < TB; ++t) {
    const int causal_len = base_pos + t + 1;
    const int* topk_ptr = nullptr;
    int k_count = causal_len;
    if (causal_len > dcfg.topk) {
      if (dsa.has_indexer) {
        kernels::launch_dsa_indexer_score_fp8_f32(
            d_idx_q_ + static_cast<std::size_t>(t) * dcfg.n_heads * dcfg.head_dim,
            d_idx_kw_ + static_cast<std::size_t>(t) * kw_stride + dcfg.head_dim,
            idx_k_buf, d_idx_scores_, causal_len, dcfg.n_heads, dcfg.head_dim, compute_stream_);
        kernels::launch_dsa_select_topk_f32(
            d_idx_scores_, d_idx_topk_, causal_len, dcfg.topk, compute_stream_);
      }
      topk_ptr = d_idx_topk_;
      k_count = dcfg.topk;
    }
    kernels::launch_dsa_sparse_mqa_attn_f32(
        d_dsa_qkv_ + static_cast<std::size_t>(t) * qkv_stride,
        kv_buf, topk_ptr,
        d_dsa_o_ + static_cast<std::size_t>(t) * q_sz,
        c.n_heads, c.head_dim, k_count, opts_.fp8_kv, compute_stream_);
  }

  launch_linear_weight_f32(dsa.wo, d_dsa_o_, d_out, TB, compute_stream_);
}

// ── Fast Partial-MTP (Bounded INT8 NoPE Ring + 2-Bit Proxy Head + Ping-Pong CUDA Graphs) ──────
void NemoChonkRuntime::mtp_reset_ring(int pos0) {
  mtp_pos_ = pos0;
  mtp_pos_lo_ = pos0;
  mtp_anchor_ready_ = false;
}

void NemoChonkRuntime::mtp_begin_request(const std::int32_t* prompt, int n) {
  if (!mtp_proxy_ready_) return;
  const int V = manifest_.config.vocab_size;
  for (int i = 0; i < kernels::kMtpProxyCtx; ++i) {
    const int prev = mtp_ctx_ids_[static_cast<std::size_t>(i)];
    if (prev >= 0 && prev < V) {
      mtp_in_sub_[static_cast<std::size_t>(prev)] = 0u;
    }
    mtp_ctx_ids_[static_cast<std::size_t>(i)] = -1;
  }
  mtp_ctx_prompt_used_ = 0;
  mtp_ctx_reply_cursor_ = 0;
  mtp_pend_rows_.clear();
  mtp_pend_toks_.clear();
  LECHATON_CUDA_CHECK(cudaMemsetAsync(
      d_mtp_dvocab_ + kernels::kMtpProxyBase, 0xFF,
      static_cast<std::size_t>(kernels::kMtpProxyCtx) * sizeof(std::int32_t), compute_stream_));
  for (int i = n - 1; i >= 0 && mtp_ctx_prompt_used_ < kernels::kMtpProxyPrompt; --i) {
    const int tok = prompt[i];
    if (tok < 0 || tok >= V || mtp_in_sub_[static_cast<std::size_t>(tok)] != 0u) continue;
    const int slot = mtp_ctx_prompt_used_++;
    mtp_in_sub_[static_cast<std::size_t>(tok)] = 2u;
    mtp_ctx_ids_[static_cast<std::size_t>(slot)] = tok;
    mtp_pend_rows_.push_back(kernels::kMtpProxyBase + slot);
    mtp_pend_toks_.push_back(tok);
  }
  mtp_flush_ctx();
}

void NemoChonkRuntime::mtp_note_tokens(const std::int32_t* toks, int n) {
  if (!mtp_proxy_ready_) return;
  const int V = manifest_.config.vocab_size;
  constexpr int kReplyCap = kernels::kMtpProxyCtx - kernels::kMtpProxyPrompt;  // 128
  for (int i = 0; i < n; ++i) {
    const int tok = toks[i];
    if (tok < 0 || tok >= V || mtp_in_sub_[static_cast<std::size_t>(tok)] != 0u) continue;
    const int slot = kernels::kMtpProxyPrompt + (mtp_ctx_reply_cursor_++ & (kReplyCap - 1));
    const int old = mtp_ctx_ids_[static_cast<std::size_t>(slot)];
    if (old >= 0 && old < V) mtp_in_sub_[static_cast<std::size_t>(old)] = 0u;
    mtp_in_sub_[static_cast<std::size_t>(tok)] = 2u;
    mtp_ctx_ids_[static_cast<std::size_t>(slot)] = tok;
    mtp_pend_rows_.push_back(kernels::kMtpProxyBase + slot);
    mtp_pend_toks_.push_back(tok);
  }
}

void NemoChonkRuntime::mtp_flush_ctx() {
  if (!mtp_proxy_ready_ || mtp_pend_rows_.empty()) return;
  const int n = static_cast<int>(
      std::min<std::size_t>(mtp_pend_rows_.size(), static_cast<std::size_t>(kernels::kMtpProxyCtx)));
  std::memcpy(h_mtp_ctx_rows_, mtp_pend_rows_.data(), static_cast<std::size_t>(n) * sizeof(std::int32_t));
  std::memcpy(h_mtp_ctx_toks_, mtp_pend_toks_.data(), static_cast<std::size_t>(n) * sizeof(std::int32_t));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      d_mtp_ctx_rows_, h_mtp_ctx_rows_, static_cast<std::size_t>(n) * sizeof(std::int32_t),
      cudaMemcpyHostToDevice, compute_stream_));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      d_mtp_ctx_toks_, h_mtp_ctx_toks_, static_cast<std::size_t>(n) * sizeof(std::int32_t),
      cudaMemcpyHostToDevice, compute_stream_));
  kernels::launch_mtp_proxy_pack_rows(
      make_mtp_lm_view(), d_mtp_ctx_rows_, d_mtp_ctx_toks_, n,
      d_mtp_dvocab_, d_mtp_proxy_codes_, d_mtp_proxy_scales_, compute_stream_);
  mtp_pend_rows_.clear();
  mtp_pend_toks_.clear();
}

// K/V-only batched catch-up into bounded INT8 NoPE MQA ring (skips attention, shared, & routed!).
void NemoChonkRuntime::mtp_kv_only(
    const std::int32_t* tok, const float* d_hidden, int N, bool save_last_anchor) {
  if (N <= 0 || !spine_.mtp().loaded) return;
  const auto& c = manifest_.config;
  const auto& mtp = spine_.mtp();
  const int H = c.dim;
  const int q_sz = c.n_heads * c.head_dim;
  const int kv_sz = c.n_kv_heads * c.head_dim;
  const int qkv_stride = q_sz + 2 * kv_sz;

  for (int off = 0; off < N; off += kMaxBatch) {
    const int n = std::min(kMaxBatch, N - off);
    embed_tokens_to_gpu(tok + off, n, d_embed_, compute_stream_);
    kernels::launch_rmsnorm_f32(d_embed_, mtp.norm_e, d_x_attn_, n, H, c.norm_eps, compute_stream_);
    kernels::launch_rmsnorm_f32(
        d_hidden + static_cast<std::size_t>(off) * H, mtp.norm_h, d_x_ffn_,
        n, H, c.norm_eps, compute_stream_);
    if (mtp.linear_split) {
      launch_linear_weight_f32(mtp.mtp_lin_e, d_x_attn_, d_mtp_u0_e_, n, compute_stream_);
      launch_linear_weight_f32(mtp.mtp_lin_h, d_x_ffn_, d_mtp_u0_, n, compute_stream_);
      kernels::launch_vec_add_f32(
          d_mtp_u0_, d_mtp_u0_e_, d_mtp_u0_, static_cast<std::size_t>(n) * H, compute_stream_);
    } else {
      const dim3 cat_grid((2 * H + 255) / 256, n);
      pack_mtp_cat_f32_kernel<<<cat_grid, 256, 0, compute_stream_>>>(d_x_attn_, d_x_ffn_, d_mtp_cat_, H);
      launch_linear_weight_f32(mtp.mtp_linear, d_mtp_cat_, d_mtp_u0_, n, compute_stream_);
    }
    kernels::launch_rmsnorm_f32(d_mtp_u0_, mtp.attn_norm, d_x_attn_, n, H, c.norm_eps, compute_stream_);
    launch_linear_weight_f32(mtp.dsa.wqkv, d_x_attn_, d_dsa_qkv_, n, compute_stream_);
    kernels::launch_mtp_kv_ring_append_i8_f32(
        d_dsa_qkv_ + q_sz, d_dsa_qkv_ + q_sz + kv_sz,
        d_mtp_kc_i8_, d_mtp_vc_i8_, d_mtp_ks_f32_, d_mtp_vs_f32_,
        nullptr, mtp_pos_, n, mtp_w_, compute_stream_, qkv_stride);
    mtp_pos_ += n;
    mtp_pos_lo_ = std::max(mtp_pos_lo_, mtp_pos_ - mtp_w_);
    if (save_last_anchor && (off + n == N)) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_mtp_u0_anchor_, d_mtp_u0_ + static_cast<std::size_t>(n - 1) * H,
          static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_mtp_x_attn_anchor_, d_x_attn_ + static_cast<std::size_t>(n - 1) * H,
          static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
      mtp_anchor_ready_ = true;
    }
  }
  if (!save_last_anchor) mtp_anchor_ready_ = false;
}

// Single-row (N=1) CUDA-Graph-capturable Fast Partial-MTP body:
//   - Split W_e / W_h + dual-stream ShortcutMoE (compute_stream_ runs INT8 MQA ring + Shared,
//     aux_stream_ runs pinned Hot-64 MXFP4 Routed Experts with ZERO host sync!)
//   - Fused 3-way residual + RMSNorm + 2-bit L2-resident proxy draft head + top-64 exact rescore!
void NemoChonkRuntime::mtp_step_graph_body(const float* h_in, float* h_out, bool reuse_row) {
  const auto& c = manifest_.config;
  const auto& mtp = spine_.mtp();
  const int H = c.dim;
  const int q_sz = c.n_heads * c.head_dim;
  const int kv_sz = c.n_kv_heads * c.head_dim;
  const int qkv_stride = q_sz + 2 * kv_sz;
  const float clamp = c.squared_relu_tanh_clamp_scale;

  // Avoid dual-stream S8_K contention with our explicit MTP dual-stream fork!
  kernels::trunk_set_second_stream(nullptr);

  if (!reuse_row) {
    kernels::launch_rmsnorm_f32(d_embed_, mtp.norm_e, d_x_attn_, 1, H, c.norm_eps, compute_stream_);
    kernels::launch_rmsnorm_f32(h_in, mtp.norm_h, d_x_ffn_, 1, H, c.norm_eps, compute_stream_);
    if (mtp.linear_split) {
      launch_linear_weight_f32(mtp.mtp_lin_e, d_x_attn_, d_mtp_u0_e_, 1, compute_stream_);
      launch_linear_weight_f32(mtp.mtp_lin_h, d_x_ffn_, d_mtp_u0_, 1, compute_stream_);
      kernels::launch_vec_add_f32(d_mtp_u0_, d_mtp_u0_e_, d_mtp_u0_, H, compute_stream_);
    } else {
      pack_mtp_cat_f32_kernel<<<(2 * H + 255) / 256, 256, 0, compute_stream_>>>(
          d_x_attn_, d_x_ffn_, d_mtp_cat_, H);
      launch_linear_weight_f32(mtp.mtp_linear, d_mtp_cat_, d_mtp_u0_, 1, compute_stream_);
    }
  }

  const float* u0_ptr = reuse_row ? d_mtp_u0_anchor_ : d_mtp_u0_;
  const float* x_attn_ptr = reuse_row ? d_mtp_x_attn_anchor_ : d_x_attn_;

  // Fork aux_stream_ for pinned Hot-64/512 MXFP4 routed experts (pure BF16 + dp4a, zero host sync!)
  LECHATON_CUDA_CHECK(cudaEventRecord(mtp_fork_ev_, compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamWaitEvent(aux_stream_, mtp_fork_ev_, 0));
  kernels::launch_rmsnorm_f32(
      u0_ptr, mtp.moe.shortcut_pre_norm, d_x_shortcut_, 1, H, c.norm_eps, aux_stream_);
  launch_linear_weight_f32(mtp.moe.gate, d_x_shortcut_, d_router_logits_, 1, aux_stream_);
  kernels::launch_moe_mtp_router_topk_f32(
      d_router_logits_, mtp.moe.router_biases, cache_->d_mtp_res_mask(),
      d_topk_ids_, d_topk_weights_, 1, c.moe.num_experts, mtp_topk_,
      c.moe.routed_scale, c.moe.router_bias_space, /*router_mode=*/0, aux_stream_);
  launch_linear_weight_f32(mtp.moe.routed_down_proj, d_x_shortcut_, d_routed_in_, 1, aux_stream_);
  kernels::launch_moe_mxfp4_table_dp4a_f32(
      cache_->d_mtp_ptrs(), d_topk_ids_, d_topk_weights_,
      d_routed_in_, d_exp_act_, d_exp_partial_,
      1, mtp_topk_, clamp, aux_stream_, /*use_x16=*/true);
  kernels::launch_moe_reduce_latent_f32(
      d_exp_partial_, d_routed_lat_, 1, mtp_topk_, c.moe.expert_latent_dim, aux_stream_);
  kernels::launch_rmsnorm_f32(
      d_routed_lat_, mtp.moe.routed_norm, d_routed_norm_, 1,
      c.moe.expert_latent_dim, c.norm_eps, aux_stream_);
  launch_linear_weight_f32(mtp.moe.routed_up_proj, d_routed_norm_, d_routed_out_, 1, aux_stream_);
  LECHATON_CUDA_CHECK(cudaEventRecord(mtp_join_ev_, aux_stream_));

  // Main compute_stream_: INT8 NoPE MQA ring + shared expert (runs IN PARALLEL with routed!)
  if (!reuse_row) {
    kernels::launch_rmsnorm_f32(u0_ptr, mtp.attn_norm, d_x_attn_, 1, H, c.norm_eps, compute_stream_);
  }
  launch_linear_weight_f32(mtp.dsa.wqkv, x_attn_ptr, d_dsa_qkv_, 1, compute_stream_);
  if (!reuse_row) {
    kernels::launch_mtp_kv_ring_append_i8_f32(
        d_dsa_qkv_ + q_sz, d_dsa_qkv_ + q_sz + kv_sz,
        d_mtp_kc_i8_, d_mtp_vc_i8_, d_mtp_ks_f32_, d_mtp_vs_f32_,
        d_mtp_ring_meta_, 0, 1, mtp_w_, compute_stream_, qkv_stride);
  }
  kernels::launch_mtp_mqa_ring_i8_f32(
      d_dsa_qkv_, d_mtp_kc_i8_, d_mtp_vc_i8_, d_mtp_ks_f32_, d_mtp_vs_f32_,
      d_mtp_ring_meta_, 0, 0, 1, mtp_w_, /*n_splits=*/16,
      d_mtp_split_o_, d_mtp_split_ml_, d_dsa_o_, compute_stream_, qkv_stride);
  launch_linear_weight_f32(mtp.dsa.wo, d_dsa_o_, d_mixer_out_, 1, compute_stream_);
  kernels::launch_vec_add_f32(u0_ptr, d_mixer_out_, d_mtp_u1_, H, compute_stream_);
  kernels::launch_rmsnorm_f32(d_mtp_u1_, mtp.ffn_norm, d_x_ffn_, 1, H, c.norm_eps, compute_stream_);
  launch_linear_weight_f32(mtp.moe.shared_w1, d_x_ffn_, d_ffn_mid_, 1, compute_stream_);
  launch_linear_weight_f32(
      mtp.moe.shared_w2, d_ffn_mid_, d_shared_out_, 1, compute_stream_,
      /*act_relu2=*/true, clamp);

  // Join aux_stream_ -> fused 3-way residual + norm_out -> 2-bit proxy draft head + top-64 exact rescore!
  LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, mtp_join_ev_, 0));
  kernels::launch_mtp_res3_rmsnorm_f32(
      d_mtp_u1_, d_shared_out_, d_routed_out_, mtp.final_norm, h_out,
      1, H, c.norm_eps, compute_stream_);
  kernels::launch_mtp_proxy_head_f32(
      h_out, make_mtp_lm_view(), d_mtp_dvocab_, d_mtp_proxy_codes_, d_mtp_proxy_scales_,
      kernels::kMtpProxyTiles, d_mtp_proxy_act_, d_mtp_proxy_tm_, d_mtp_proxy_tz_,
      d_mtp_proxy_cval_, d_mtp_proxy_crow_, d_mtp_proxy_out_, compute_stream_);

  kernels::trunk_set_second_stream(aux_stream_);
}

kernels::MtpProxyResult NemoChonkRuntime::mtp_draft_step(
    const std::int32_t* tok_or_null, int cell_pos, int step_kind) {
  mtp_flush_ctx();
  const bool reuse_row = (step_kind == 1);
  const bool ab = (step_kind >= 2 && (step_kind & 1) == 0);
  const bool ba = (step_kind >= 3 && (step_kind & 1) == 1);
  const float* h_in = (step_kind == 0) ? d_last_h_ : (ab ? d_mtp_out_ : (ba ? d_mtp_out_b_ : nullptr));
  float* h_out = ab ? d_mtp_out_b_ : d_mtp_out_;
  cudaGraphExec_t* ge = (step_kind == 0) ? &g_mtp_step0_
                      : (step_kind == 1) ? &g_mtp_reuse_
                      : ab               ? &g_mtp_chain_ab_
                                         : &g_mtp_chain_ba_;

  if (!reuse_row) {
    embed_tokens_to_gpu(tok_or_null, 1, d_embed_, compute_stream_);
    mtp_pos_lo_ = std::max(mtp_pos_lo_, cell_pos + 1 - mtp_w_);
  }
  h_mtp_ring_meta_->pos = cell_pos;
  h_mtp_ring_meta_->pos_lo = mtp_pos_lo_;
  h_mtp_ring_meta_->n_tiles = kernels::kMtpProxyTiles;
  h_mtp_ring_meta_->pad = 0;
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      d_mtp_ring_meta_, h_mtp_ring_meta_, sizeof(kernels::MtpRingMeta),
      cudaMemcpyHostToDevice, compute_stream_));

  if (mtp_graphs_on_) {
    if (!*ge) {
      // Warm up any lazy internal buffers once before graph capture
      mtp_step_graph_body(h_in, h_out, reuse_row);
      LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

      cudaGraph_t g = nullptr;
      if (cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        mtp_step_graph_body(h_in, h_out, reuse_row);
        if (cudaStreamEndCapture(compute_stream_, &g) == cudaSuccess && g != nullptr) {
          if (cudaGraphInstantiate(ge, g, 0) != cudaSuccess) {
            cudaGetLastError();
            *ge = nullptr;
            mtp_graphs_on_ = false;
          }
          cudaGraphDestroy(g);
        } else {
          cudaGetLastError();
          mtp_graphs_on_ = false;
        }
      } else {
        cudaGetLastError();
        mtp_graphs_on_ = false;
      }
      // Note: warmup already executed the body and wrote d_mtp_proxy_out_!
    } else {
      LECHATON_CUDA_CHECK(cudaGraphLaunch(*ge, compute_stream_));
    }
  } else {
    mtp_step_graph_body(h_in, h_out, reuse_row);
  }

  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      h_mtp_proxy_out_, d_mtp_proxy_out_, sizeof(kernels::MtpProxyResult),
      cudaMemcpyDeviceToHost, compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  return *h_mtp_proxy_out_;
}

void NemoChonkRuntime::run_mtp_batch_fallback(
    const std::int32_t* token_ids, const float* d_prev_h, int TB,
    int mtp_base_pos, float* d_out_h,
    std::int32_t* host_argmax_out, bool need_last_logits) {
  const auto& c = manifest_.config;
  const auto& mtp = spine_.mtp();
  const int H = c.dim;
  const int topk = c.moe.num_experts_per_tok;
  const float clamp = c.squared_relu_tanh_clamp_scale;
  const int q_sz = c.n_heads * c.head_dim;
  const int kv_sz = c.n_kv_heads * c.head_dim;
  const int qkv_stride = q_sz + 2 * kv_sz;

  embed_tokens_to_gpu(token_ids, TB, d_embed_, compute_stream_);
  kernels::launch_rmsnorm_f32(d_embed_, mtp.norm_e, d_x_attn_, TB, H, c.norm_eps, compute_stream_);
  kernels::launch_rmsnorm_f32(d_prev_h, mtp.norm_h, d_x_ffn_, TB, H, c.norm_eps, compute_stream_);
  if (mtp.linear_split) {
    launch_linear_weight_f32(mtp.mtp_lin_e, d_x_attn_, d_mtp_u0_e_, TB, compute_stream_);
    launch_linear_weight_f32(mtp.mtp_lin_h, d_x_ffn_, d_mtp_u0_, TB, compute_stream_);
    kernels::launch_vec_add_f32(
        d_mtp_u0_, d_mtp_u0_e_, d_mtp_u0_, static_cast<std::size_t>(TB) * H, compute_stream_);
  } else {
    const dim3 cat_grid((2 * H + 255) / 256, TB);
    pack_mtp_cat_f32_kernel<<<cat_grid, 256, 0, compute_stream_>>>(d_x_attn_, d_x_ffn_, d_mtp_cat_, H);
    launch_linear_weight_f32(mtp.mtp_linear, d_mtp_cat_, d_mtp_u0_, TB, compute_stream_);
  }

  kernels::launch_rmsnorm_f32(d_mtp_u0_, mtp.attn_norm, d_x_attn_, TB, H, c.norm_eps, compute_stream_);
  kernels::launch_rmsnorm_f32(
      d_mtp_u0_, mtp.moe.shortcut_pre_norm, d_x_shortcut_, TB, H, c.norm_eps, compute_stream_);

  launch_linear_weight_f32(mtp.moe.gate, d_x_shortcut_, d_router_logits_, TB, compute_stream_);
  kernels::launch_moe_sigmoid_bias_topk_f32(
      d_router_logits_, mtp.moe.router_biases, nullptr,
      d_topk_ids_, d_topk_weights_, TB, c.moe.num_experts, topk,
      c.moe.routed_scale, c.moe.router_bias_space, 0.0f, compute_stream_);
  LECHATON_CUDA_CHECK(cudaEventRecord(route_ready_ev_, compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, route_ready_ev_, 0));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      h_topk_ids_, d_topk_ids_, static_cast<std::size_t>(TB * topk) * sizeof(int),
      cudaMemcpyDeviceToHost, copy_stream_));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      h_topk_weights_, d_topk_weights_, static_cast<std::size_t>(TB * topk) * sizeof(float),
      cudaMemcpyDeviceToHost, copy_stream_));
  LECHATON_CUDA_CHECK(cudaEventRecord(meta_done_ev_, copy_stream_));

  launch_linear_weight_f32(mtp.moe.routed_down_proj, d_x_shortcut_, d_routed_in_, TB, compute_stream_);
  launch_linear_weight_f32(mtp.dsa.wqkv, d_x_attn_, d_dsa_qkv_, TB, compute_stream_);
  kernels::launch_mtp_kv_ring_append_i8_f32(
      d_dsa_qkv_ + q_sz, d_dsa_qkv_ + q_sz + kv_sz,
      d_mtp_kc_i8_, d_mtp_vc_i8_, d_mtp_ks_f32_, d_mtp_vs_f32_,
      nullptr, mtp_base_pos, TB, mtp_w_, compute_stream_, qkv_stride);
  const int kv_len = std::max(1, std::min(mtp_w_, (mtp_base_pos + TB) - mtp_pos_lo_));
  const int n_splits = (kv_len <= 128) ? 1 : std::min(32, (kv_len + 63) / 64);
  kernels::launch_mtp_mqa_ring_i8_f32(
      d_dsa_qkv_, d_mtp_kc_i8_, d_mtp_vc_i8_, d_mtp_ks_f32_, d_mtp_vs_f32_,
      nullptr, mtp_base_pos, mtp_pos_lo_, TB, mtp_w_, n_splits,
      d_mtp_split_o_, d_mtp_split_ml_, d_dsa_o_, compute_stream_, qkv_stride);
  launch_linear_weight_f32(mtp.dsa.wo, d_dsa_o_, d_mixer_out_, TB, compute_stream_);
  kernels::launch_vec_add_f32(
      d_mtp_u0_, d_mixer_out_, d_mtp_u1_, static_cast<std::size_t>(TB) * H, compute_stream_);
  kernels::launch_rmsnorm_f32(d_mtp_u1_, mtp.ffn_norm, d_x_ffn_, TB, H, c.norm_eps, compute_stream_);
  launch_linear_weight_f32(mtp.moe.shared_w1, d_x_ffn_, d_ffn_mid_, TB, compute_stream_);
  launch_linear_weight_f32(
      mtp.moe.shared_w2, d_ffn_mid_, d_shared_out_, TB, compute_stream_,
      /*act_relu2=*/true, clamp);

  LECHATON_CUDA_CHECK(cudaEventSynchronize(meta_done_ev_));

  std::vector<std::pair<int, int>> unique_req;
  std::vector<kernels::IndexedExpertRun> unique_runs;
  const int mtp_moe_idx = c.num_moe_layers;
  if (TB == 1) {
    for (int k = 0; k < topk; ++k) unique_req.emplace_back(mtp_moe_idx, h_topk_ids_[k]);
  } else {
    for (int t = 0; t < TB; ++t) {
      for (int k = 0; k < topk; ++k) {
        const int flat = t * topk + k;
        const int eid = h_topk_ids_[flat];
        const float w = h_topk_weights_[flat];
        int found = -1;
        for (int u = 0; u < static_cast<int>(unique_req.size()); ++u) {
          if (unique_req[static_cast<std::size_t>(u)].second == eid) { found = u; break; }
        }
        if (found < 0) {
          unique_req.emplace_back(mtp_moe_idx, eid);
          kernels::IndexedExpertRun r{};
          r.count = 1; r.tok_ids[0] = t; r.out_slots[0] = flat; r.weights[0] = w;
          unique_runs.push_back(r);
        } else {
          auto& r = unique_runs[static_cast<std::size_t>(found)];
          const int ci = r.count++;
          r.tok_ids[ci] = t; r.out_slots[ci] = flat; r.weights[ci] = w;
        }
      }
    }
  }
  BatchAcquirePlan plan;
  cache_->begin_acquire_batch(unique_req, plan, copy_stream_, true, /*allow_remote_l1=*/false);
  dispatch_fused_moe_experts(
      plan.hit_indices, TB, plan, h_topk_weights_, unique_runs,
      d_routed_in_, d_exp_act_, d_exp_partial_,
      c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);
  cache_->finish_acquire_batch(plan, copy_stream_);
  if (plan.any_h2d_queued) {
    LECHATON_CUDA_CHECK(cudaEventRecord(copy_done_ev_, copy_stream_));
    LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, copy_done_ev_, 0));
  }
  dispatch_fused_moe_experts(
      plan.miss_indices, TB, plan, h_topk_weights_, unique_runs,
      d_routed_in_, d_exp_act_, d_exp_partial_,
      c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);

  kernels::launch_moe_reduce_latent_f32(
      d_exp_partial_, d_routed_lat_, TB, topk, c.moe.expert_latent_dim, compute_stream_);
  kernels::launch_rmsnorm_f32(
      d_routed_lat_, mtp.moe.routed_norm, d_routed_norm_, TB,
      c.moe.expert_latent_dim, c.norm_eps, compute_stream_);
  launch_linear_weight_f32(mtp.moe.routed_up_proj, d_routed_norm_, d_routed_out_, TB, compute_stream_);
  kernels::launch_mtp_res3_rmsnorm_f32(
      d_mtp_u1_, d_shared_out_, d_routed_out_, mtp.final_norm, d_out_h,
      TB, H, c.norm_eps, compute_stream_);

  if (need_last_logits && host_argmax_out != nullptr) {
    const float* last_h = d_out_h + static_cast<std::size_t>(TB - 1) * H;
    launch_linear_weight_f32(spine_.lm_head(), last_h, d_logits_, 1, compute_stream_);
    kernels::launch_argmax_f32(d_logits_, d_argmax_id_, c.vocab_size, compute_stream_);
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        h_argmax_id_, d_argmax_id_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    *host_argmax_out = *h_argmax_id_;
  }
}

void NemoChonkRuntime::set_steering(const std::vector<SteeringSpec>& specs) {
  const auto& c = manifest_.config;
  const int nb = static_cast<int>(spine_.blocks().size());
  const int num_res = c.wide_residual.num_residuals;
  const int H = c.dim;

  std::vector<float> table(static_cast<std::size_t>(nb) * num_res * H, 0.0f);
  steer_block_active_.assign(static_cast<std::size_t>(nb), 0);
  ablate_block_mask_.assign(static_cast<std::size_t>(nb), 0u);
  std::vector<float> ablate_vecs;
  std::vector<float> ablate_betas;
  std::vector<std::uint32_t> ablate_smasks;

  active_steering_count_ = 0;
  active_ablate_count_ = 0;
  bool any_add = false;

  for (const auto& sp : specs) {
    if (std::abs(sp.strength) < 1e-5f || static_cast<int>(sp.vector.size()) != H) continue;
    const int l0 = std::clamp(sp.layer_start, 0, nb - 1);
    const int l1 = std::clamp(sp.layer_end, l0, nb - 1);
    const std::uint32_t mask = (sp.stream_mask == 0u) ? ((1u << num_res) - 1u) : sp.stream_mask;
    ++active_steering_count_;

    if (sp.directional_ablate && (sp.ablate_beta > 0.0f || sp.strength < 0.0f) &&
        active_ablate_count_ < kMaxAblate) {
      double sq = 0.0;
      for (int i = 0; i < H; ++i) {
        const double v = static_cast<double>(sp.vector[static_cast<std::size_t>(i)]);
        sq += v * v;
      }
      if (sq > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        const int idx = active_ablate_count_++;
        ablate_vecs.reserve(static_cast<std::size_t>(active_ablate_count_) * H);
        for (int i = 0; i < H; ++i) {
          ablate_vecs.push_back(sp.vector[static_cast<std::size_t>(i)] * inv);
        }
        const float beta = (sp.ablate_beta > 0.0f) ? sp.ablate_beta : (-sp.strength);
        ablate_betas.push_back(std::clamp(beta, 0.05f, 1.85f));
        ablate_smasks.push_back(mask);
        for (int b = l0; b <= l1; ++b) {
          ablate_block_mask_[static_cast<std::size_t>(b)] |= (1u << idx);
        }
      }
      if (sp.ablate_beta <= 0.0f) continue;
    }

    const int n_layers = std::max(1, l1 - l0 + 1);
    const float per_layer_scale = sp.rms_distributed
                                      ? (sp.strength / std::sqrt(static_cast<float>(n_layers)))
                                      : (sp.strength / static_cast<float>(n_layers));
    any_add = true;
    for (int b = l0; b <= l1; ++b) {
      steer_block_active_[static_cast<std::size_t>(b)] = 1;
      for (int s = 0; s < num_res; ++s) {
        if (((mask >> s) & 1u) == 0u) continue;
        float* dst = table.data() +
                     (static_cast<std::size_t>(b) * num_res + static_cast<std::size_t>(s)) * H;
        for (int i = 0; i < H; ++i) {
          dst[i] += sp.vector[static_cast<std::size_t>(i)] * per_layer_scale;
        }
      }
    }
  }

  has_active_steering_ = any_add || (active_ablate_count_ > 0);
  prefix_snap_valid_ = false;
  prefix_snap_mtp_primed_ = false;
  if (any_add || active_ablate_count_ > 0) {
    LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  }
  if (any_add) {
    const std::size_t bytes = table.size() * sizeof(float);
    if (!d_steer_table_) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_steer_table_, bytes));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_steer_table_, table.data(), bytes, cudaMemcpyHostToDevice, compute_stream_));
  }
  if (active_ablate_count_ > 0) {
    if (!d_ablate_vecs_) {
      LECHATON_CUDA_CHECK(cudaMalloc(
          &d_ablate_vecs_, static_cast<std::size_t>(kMaxAblate) * H * sizeof(float)));
    }
    if (!d_ablate_betas_) {
      LECHATON_CUDA_CHECK(cudaMalloc(
          &d_ablate_betas_, static_cast<std::size_t>(kMaxAblate) * sizeof(float)));
    }
    if (!d_ablate_smasks_) {
      LECHATON_CUDA_CHECK(cudaMalloc(
          &d_ablate_smasks_, static_cast<std::size_t>(kMaxAblate) * sizeof(std::uint32_t)));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_ablate_vecs_, ablate_vecs.data(), ablate_vecs.size() * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_ablate_betas_, ablate_betas.data(), ablate_betas.size() * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_ablate_smasks_, ablate_smasks.data(), ablate_smasks.size() * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice, compute_stream_));
  }
  if (any_add || active_ablate_count_ > 0) {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  }
}

std::vector<float> NemoChonkRuntime::extract_residual(
    const std::vector<std::int32_t>& prompt_ids, int block_idx,
    TapPoolMode pool, TapReadoutMode readout) {
  const int nb = static_cast<int>(spine_.blocks().size());
  const int target_b = std::clamp(block_idx, 0, nb - 1);
  return extract_taps(prompt_ids, {target_b}, pool, readout);
}

std::vector<float> NemoChonkRuntime::extract_taps(
    const std::vector<std::int32_t>& prompt_ids,
    const std::vector<int>& blocks,
    TapPoolMode pool,
    TapReadoutMode readout) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const int H = manifest_.config.dim;
  const int nb = static_cast<int>(spine_.blocks().size());
  if (blocks.empty()) return {};
  const std::size_t n_slots = blocks.size();
  if (prompt_ids.empty()) return std::vector<float>(n_slots * static_cast<std::size_t>(H), 0.0f);

  std::vector<int> clamped(n_slots);
  int max_block = 0;
  for (std::size_t i = 0; i < n_slots; ++i) {
    clamped[i] = std::clamp(blocks[i], 0, nb - 1);
    max_block = std::max(max_block, clamped[i]);
  }

  if (n_slots > extract_buf_slots_) {
    if (d_extract_buf_) {
      LECHATON_CUDA_CHECK(cudaFree(d_extract_buf_));
      d_extract_buf_ = nullptr;
    }
    LECHATON_CUDA_CHECK(cudaMalloc(
        &d_extract_buf_, n_slots * static_cast<std::size_t>(H) * sizeof(float)));
    extract_buf_slots_ = n_slots;
  }

  struct SteerGuard {
    bool& flag;
    bool saved;
    ~SteerGuard() { flag = saved; }
  } steer_guard{has_active_steering_, has_active_steering_};
  has_active_steering_ = false;
  reset_state();
  ensure_kv_capacity(prompt_ids.size());
  LECHATON_CUDA_CHECK(cudaMemsetAsync(
      d_extract_buf_, 0, n_slots * static_cast<std::size_t>(H) * sizeof(float), compute_stream_));

  const int N = static_cast<int>(prompt_ids.size());
  const bool skip_first_bos = (pool == TapPoolMode::MeanNoBos && N > 1);
  int pooled_count = 0;

  int pos = 0;
  while (pos < N) {
    const int tb = std::min(kMaxBatch, N - pos);
    const bool is_last = (pos + tb == N);

    BatchTapCapture cap;
    cap.blocks = &clamped;
    cap.readout = readout;
    cap.stop_after_block = max_block;
    cap.accum_buf = d_extract_buf_;
    if (pool == TapPoolMode::Last) {
      cap.tok_start = is_last ? (tb - 1) : tb;
      cap.tok_end = tb;
    } else {
      cap.tok_start = (skip_first_bos && pos == 0) ? 1 : 0;
      cap.tok_end = tb;
    }
    if (cap.tok_end > cap.tok_start) {
      pooled_count += (cap.tok_end - cap.tok_start);
    }

    forward_batch_tokens(
        prompt_ids.data() + pos, tb, nullptr, nullptr,
        /*verify_ro_gdp=*/false, /*last_token_logits_only=*/true,
        /*capture_extract_block=*/-1, /*capture_extract_all_taps=*/false,
        &cap);
    pos += tb;
  }

  std::vector<float> out(n_slots * static_cast<std::size_t>(H), 0.0f);
  LECHATON_CUDA_CHECK(cudaMemcpy(
      out.data(), d_extract_buf_, n_slots * static_cast<std::size_t>(H) * sizeof(float),
      cudaMemcpyDeviceToHost));
  if (pooled_count > 1) {
    const float inv = 1.0f / static_cast<float>(pooled_count);
    for (float& v : out) v *= inv;
  }
  return out;
}

std::vector<float> NemoChonkRuntime::extract_taps_last_token(
    const std::vector<std::int32_t>& prompt_ids) {
  return extract_taps(prompt_ids, tap_blocks_, TapPoolMode::Last, TapReadoutMode::Final);
}

std::vector<std::uint16_t> NemoChonkRuntime::extract_trajectory_bf16(
    const std::vector<std::int32_t>& prompt_ids,
    const std::vector<int>& blocks,
    TapReadoutMode readout) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const int H = manifest_.config.dim;
  const int nb = static_cast<int>(spine_.blocks().size());
  if (blocks.empty() || prompt_ids.empty()) return {};

  const std::size_t n_slots = blocks.size();
  const int N = static_cast<int>(prompt_ids.size());
  std::vector<int> clamped(n_slots);
  int max_block = 0;
  for (std::size_t i = 0; i < n_slots; ++i) {
    clamped[i] = std::clamp(blocks[i], 0, nb - 1);
    max_block = std::max(max_block, clamped[i]);
  }

  const std::size_t total_elems = n_slots * static_cast<std::size_t>(N) * static_cast<std::size_t>(H);
  struct DeviceBufGuard {
    __nv_bfloat16* ptr = nullptr;
    ~DeviceBufGuard() {
      if (ptr) cudaFree(ptr);
    }
  } traj_guard;
  LECHATON_CUDA_CHECK(cudaMalloc(&traj_guard.ptr, total_elems * sizeof(__nv_bfloat16)));

  struct SteerGuard {
    bool& flag;
    bool saved;
    ~SteerGuard() { flag = saved; }
  } steer_guard{has_active_steering_, has_active_steering_};
  has_active_steering_ = false;
  reset_state();
  ensure_kv_capacity(prompt_ids.size());

  int pos = 0;
  while (pos < N) {
    const int tb = std::min(kMaxBatch, N - pos);
    BatchTapCapture cap;
    cap.blocks = &clamped;
    cap.readout = readout;
    cap.stop_after_block = max_block;
    cap.traj_buf = traj_guard.ptr;
    cap.traj_base_pos = pos;
    cap.traj_total_tokens = N;

    forward_batch_tokens(
        prompt_ids.data() + pos, tb, nullptr, nullptr,
        /*verify_ro_gdp=*/false, /*last_token_logits_only=*/true,
        /*capture_extract_block=*/-1, /*capture_extract_all_taps=*/false,
        &cap);
    pos += tb;
  }

  std::vector<std::uint16_t> out(total_elems, 0);
  LECHATON_CUDA_CHECK(cudaMemcpy(
      out.data(), traj_guard.ptr, total_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  return out;
}

// ── Decode / Speculative Verify / Telemetry Forward (TB = 1..8) ───────────────────────────────
void NemoChonkRuntime::forward_batch_tokens(
    const std::int32_t* token_ids, int TB,
    float* host_logits_out, std::int32_t* host_argmax_out,
    bool verify_ro_gdp, bool last_token_logits_only,
    int capture_extract_block, bool capture_extract_all_taps,
    const BatchTapCapture* tap_cap,
    const ResidualPatch* patch) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  if (TB <= 0 || TB > kMaxBatch) {
    throw std::runtime_error("NemoChonkRuntime::forward_batch_tokens: TB must be in 1..8");
  }
  if (static_cast<std::size_t>(seq_len_ + TB) > opts_.max_ctx) {
    throw std::runtime_error("NemoChonkRuntime: max_ctx exceeded");
  }
  ensure_kv_capacity(static_cast<std::size_t>(seq_len_ + TB));

  const auto& c = manifest_.config;
  const int H = c.dim;
  const int num_res = c.wide_residual.num_residuals;
  const float max_forget = c.wide_residual.max_forget;
  const float clamp = c.squared_relu_tanh_clamp_scale;
  const int topk = c.moe.num_experts_per_tok;
  const int base_pos = seq_len_;
  const bool allow_r1 = peer_pool_.active();
  const bool capture_live_taps = (!suppress_taps_ && taps_have_listener());
  const int max_cpu_misses = (cpu_offload_enabled_ && cpu_pool_ && TB <= 2) ? 4 : 0;

  // 1. Embed TB tokens and broadcast across 3 wide residual streams
  embed_tokens_to_gpu(token_ids, TB, d_embed_, compute_stream_);
  kernels::launch_wide_resid_init_f32(d_embed_, d_streams_, TB, H, num_res, compute_stream_);
  if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == -1 &&
      patch->tok_slot >= 0 && patch->tok_slot < TB) {
    if (patch->additive) {
      patch_wide_resid_additive_f32_kernel<<<1, 256, 0, compute_stream_>>>(
          d_streams_, spine_.wide_readout_logit(), patch->d_unit_vec,
          patch->tok_slot, H, num_res, patch->scale);
    } else {
      patch_wide_resid_rms_matched_f32_kernel<<<1, 256, 0, compute_stream_>>>(
          d_streams_, patch->d_unit_vec, patch->tok_slot, H, num_res, patch->scale, patch->blend);
    }
  }

  std::vector<std::pair<int, int>> unique_req;
  unique_req.reserve(static_cast<std::size_t>(TB * topk));
  std::vector<kernels::IndexedExpertRun> unique_runs;
  unique_runs.reserve(static_cast<std::size_t>(TB * topk));
  BatchAcquirePlan plan;

  const auto& all_blocks = spine_.blocks();
  const int n_blocks = static_cast<int>(all_blocks.size());
  bool next_reads_done = false;

  for (int b_idx = 0; b_idx < n_blocks; ++b_idx) {
    const auto& bw = all_blocks[static_cast<std::size_t>(b_idx)];
    const bool is_moe = (bw.spec.ffn == FfnType::MoE);

    // Check if any post-block hook fires after THIS block (prevents fusing boundary write+read)
    bool block_has_hook =
        (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == b_idx) ||
        (has_active_steering_ && steer_block_active_[static_cast<std::size_t>(b_idx)]) ||
        (has_active_steering_ && active_ablate_count_ > 0 &&
         b_idx < static_cast<int>(ablate_block_mask_.size()) &&
         ablate_block_mask_[static_cast<std::size_t>(b_idx)] != 0u) ||
        (capture_extract_block == b_idx) ||
        (tap_cap != nullptr && tap_cap->blocks != nullptr);
    if (!block_has_hook && (capture_live_taps || capture_extract_all_taps)) {
      for (int tb_i : tap_blocks_) {
        if (tb_i == b_idx) { block_has_hook = true; break; }
      }
    }
    const bool can_fuse_next_read = !block_has_hook && (b_idx + 1 < n_blocks);

    if (is_moe) {
      if (!next_reads_done) {
        kernels::launch_wide_resid_dual_read_rmsnorm_f32(
            d_streams_,
            bw.attn_conn.read_logit, bw.attn_norm, d_x_attn_,
            bw.moe.shortcut_read_logit, bw.moe.shortcut_pre_norm, d_x_shortcut_,
            TB, H, num_res, c.norm_eps, compute_stream_);
      }
      next_reads_done = false;

      // Shortcut routing on pre-mixer x_shortcut
      launch_linear_weight_f32(bw.moe.gate, d_x_shortcut_, d_router_logits_, TB, compute_stream_);
      const std::uint8_t* res_mask_ptr = nullptr;
      if (opts_.sticky_bias != 0.0f) {
        cache_->fill_layer_residency_mask(bw.spec.moe_idx, h_res_mask_.data(), /*include_l2=*/true);
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_res_mask_, h_res_mask_.data(), h_res_mask_.size(),
            cudaMemcpyHostToDevice, compute_stream_));
        res_mask_ptr = d_res_mask_;
      }
      kernels::launch_moe_sigmoid_bias_topk_f32(
          d_router_logits_, bw.moe.router_biases, res_mask_ptr,
          d_topk_ids_, d_topk_weights_, TB, c.moe.num_experts, topk,
          c.moe.routed_scale, c.moe.router_bias_space, opts_.sticky_bias, compute_stream_);

      // Copy tiny router metadata on copy_stream_ while compute_stream_ NEVER stalls!
      LECHATON_CUDA_CHECK(cudaEventRecord(route_ready_ev_, compute_stream_));
      LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, route_ready_ev_, 0));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_topk_ids_, d_topk_ids_, static_cast<std::size_t>(TB * topk) * sizeof(int),
          cudaMemcpyDeviceToHost, copy_stream_));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_topk_weights_, d_topk_weights_, static_cast<std::size_t>(TB * topk) * sizeof(float),
          cudaMemcpyDeviceToHost, copy_stream_));
      LECHATON_CUDA_CHECK(cudaEventRecord(meta_done_ev_, copy_stream_));

      // Compute routed_down_proj -> signal down_done_ev_ -> optionally launch L1B peer GPU!
      launch_linear_weight_f32(bw.moe.routed_down_proj, d_x_shortcut_, d_routed_in_, TB, compute_stream_);
      LECHATON_CUDA_CHECK(cudaEventRecord(down_done_ev_, compute_stream_));
      if (allow_r1) {
        peer_pool_.dispatch_layer(
            bw.spec.moe_idx, TB, topk, d_topk_ids_, d_topk_weights_, d_routed_in_,
            clamp, compute_stream_);
      }

      // Immediately enqueue Mixer + FUSED attn_write/ffn_read + shared_experts (fused relu2!)
      // Temporarily disable S8_K dual-stream split while aux_stream_ runs concurrent L1A hits!
      kernels::trunk_set_second_stream(nullptr);
      if (bw.spec.mixer == MixerType::GDP) {
        run_gdp_block_batch(bw, d_x_attn_, d_mixer_out_, TB, verify_ro_gdp);
      } else {
        run_dsa_block_batch(bw.dsa, bw.spec.dsa_idx, base_pos, TB, d_x_attn_, d_mixer_out_);
      }
      kernels::launch_wide_resid_step_f32(
          d_streams_, d_mixer_out_, nullptr,
          bw.attn_conn.write_logit, bw.attn_conn.retention_logit, max_forget,
          bw.ffn_conn.read_logit, bw.ffn_norm, d_x_ffn_,
          nullptr, nullptr, nullptr,
          TB, H, num_res, c.norm_eps, compute_stream_);
      launch_linear_weight_f32(bw.moe.shared_w1, d_x_ffn_, d_ffn_mid_, TB, compute_stream_);
      launch_linear_weight_f32(
          bw.moe.shared_w2, d_ffn_mid_, d_shared_out_, TB, compute_stream_,
          /*act_relu2=*/true, clamp);

      // Wait ONLY for tiny router metadata while GPU runs mixer + shared_experts!
      LECHATON_CUDA_CHECK(cudaEventSynchronize(meta_done_ev_));

      unique_req.clear();
      unique_runs.clear();
      if (TB == 1) {
        for (int k = 0; k < topk; ++k) {
          unique_req.emplace_back(bw.spec.moe_idx, h_topk_ids_[k]);
        }
      } else {
        for (int t = 0; t < TB; ++t) {
          for (int k = 0; k < topk; ++k) {
            const int flat = t * topk + k;
            const int eid = h_topk_ids_[flat];
            const float w = h_topk_weights_[flat];
            int found = -1;
            for (int u = 0; u < static_cast<int>(unique_req.size()); ++u) {
              if (unique_req[static_cast<std::size_t>(u)].second == eid) {
                found = u;
                break;
              }
            }
            if (found < 0) {
              unique_req.emplace_back(bw.spec.moe_idx, eid);
              kernels::IndexedExpertRun r{};
              r.count = 1;
              r.tok_ids[0] = t;
              r.out_slots[0] = flat;
              r.weights[0] = w;
              unique_runs.push_back(r);
            } else {
              auto& r = unique_runs[static_cast<std::size_t>(found)];
              const int ci = r.count++;
              r.tok_ids[ci] = t;
              r.out_slots[ci] = flat;
              r.weights[ci] = w;
            }
          }
        }
      }

      std::vector<std::uint8_t> allow_admit;
      const std::vector<std::uint8_t>* allow_admit_ptr = nullptr;
      if (TB > 2 && verify_ro_gdp) {
        allow_admit.resize(unique_req.size());
        for (std::size_t u = 0; u < unique_req.size(); ++u) {
          allow_admit[u] = (unique_runs[u].tok_ids[0] <= 1) ? 1u : 0u;
        }
        allow_admit_ptr = &allow_admit;
      }

      cache_->begin_acquire_batch(
          unique_req, plan, copy_stream_, /*launch_l3_async=*/true, allow_r1,
          allow_admit_ptr, max_cpu_misses);

      // DUAL-STREAM `shortcut_overlap`: launch ALL L1A hits on `aux_stream_` CONCURRENTLY with
      // GDP/DSA mixer + shared expert on `compute_stream_` AND H2D/NVMe on `copy_stream_`!
      bool launched_aux_hits = false;
      if (!plan.hit_indices.empty()) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(aux_stream_, down_done_ev_, 0));
        dispatch_fused_moe_experts(
            plan.hit_indices, TB, plan, h_topk_weights_, unique_runs,
            d_routed_in_, d_exp_act_, d_exp_partial_,
            c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, aux_stream_);
        LECHATON_CUDA_CHECK(cudaEventRecord(aux_done_ev_, aux_stream_));
        launched_aux_hits = true;
      }

      // Optional AVX2 ReLU^2-sparse CPU offload for cold non-promoted L2 misses (runs IN PARALLEL!)
      std::vector<CpuExpertJob> cpu_jobs;
      std::vector<int> cpu_out_slots;
      if (!plan.cpu_miss_indices.empty() && cpu_pool_) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(cpu_d2h_stream_, down_done_ev_, 0));
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            h_cpu_latent_, d_routed_in_,
            static_cast<std::size_t>(TB) * c.moe.expert_latent_dim * sizeof(float),
            cudaMemcpyDeviceToHost, cpu_d2h_stream_));
        LECHATON_CUDA_CHECK(cudaStreamSynchronize(cpu_d2h_stream_));

        for (std::size_t idx : plan.cpu_miss_indices) {
          const auto* blob = static_cast<const std::uint8_t*>(plan.cpu_host_ptrs[idx]);
          if (TB == 1) {
            const int slot = static_cast<int>(idx);
            cpu_out_slots.push_back(slot);
            cpu_jobs.push_back(CpuExpertJob{
                blob, h_cpu_latent_,
                h_cpu_partial_ + static_cast<std::size_t>(slot) * c.moe.expert_latent_dim,
                h_topk_weights_[idx], clamp});
          } else {
            const auto& r = unique_runs[idx];
            for (int ci = 0; ci < r.count; ++ci) {
              const int slot = r.out_slots[ci];
              cpu_out_slots.push_back(slot);
              cpu_jobs.push_back(CpuExpertJob{
                  blob,
                  h_cpu_latent_ + static_cast<std::size_t>(r.tok_ids[ci]) * c.moe.expert_latent_dim,
                  h_cpu_partial_ + static_cast<std::size_t>(slot) * c.moe.expert_latent_dim,
                  r.weights[ci], clamp});
            }
          }
        }
        if (!cpu_jobs.empty()) {
          cpu_pool_->submit(cpu_jobs.data(), static_cast<int>(cpu_jobs.size()));
        }
      }

      // Join L3 NVMe reads and queue H2D for remaining GPU misses
      cache_->finish_acquire_batch(plan, copy_stream_);
      if (plan.any_h2d_queued) {
        LECHATON_CUDA_CHECK(cudaEventRecord(copy_done_ev_, copy_stream_));
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, copy_done_ev_, 0));
      }
      if (launched_aux_hits) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, aux_done_ev_, 0));
      }
      kernels::trunk_set_second_stream(aux_stream_);

      // Run remaining GPU miss experts (reuse d_exp_act_ safely now that aux_done_ev_ completed!)
      dispatch_fused_moe_experts(
          plan.miss_indices, TB, plan, h_topk_weights_, unique_runs,
          d_routed_in_, d_exp_act_, d_exp_partial_,
          c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);

      // Finish AVX2 CPU misses and upload tiny `[768]` partial rows into their canonical slots
      if (!cpu_jobs.empty()) {
        cpu_pool_->wait();
        for (int slot : cpu_out_slots) {
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              d_exp_partial_ + static_cast<std::size_t>(slot) * c.moe.expert_latent_dim,
              h_cpu_partial_ + static_cast<std::size_t>(slot) * c.moe.expert_latent_dim,
              static_cast<std::size_t>(c.moe.expert_latent_dim) * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
        }
      }

      // Merge L1B Peer GPU rows into their canonical slots in d_exp_partial_!
      if (allow_r1) {
        peer_pool_.finish_layer(
            bw.spec.moe_idx, TB, topk, d_topk_ids_, d_exp_partial_, compute_stream_);
      }

      kernels::launch_moe_reduce_latent_f32(
          d_exp_partial_, d_routed_lat_, TB, topk, c.moe.expert_latent_dim, compute_stream_);
      kernels::launch_rmsnorm_f32(
          d_routed_lat_, bw.moe.routed_norm, d_routed_norm_, TB,
          c.moe.expert_latent_dim, c.norm_eps, compute_stream_);
      launch_linear_weight_f32(
          bw.moe.routed_up_proj, d_routed_norm_, d_routed_out_, TB, compute_stream_);

      if (can_fuse_next_read) {
        const auto& nbw = all_blocks[static_cast<std::size_t>(b_idx + 1)];
        const bool next_is_moe = (nbw.spec.ffn == FfnType::MoE);
        kernels::launch_wide_resid_step_f32(
            d_streams_, d_routed_out_, d_shared_out_,
            bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, max_forget,
            nbw.attn_conn.read_logit, nbw.attn_norm, d_x_attn_,
            next_is_moe ? nbw.moe.shortcut_read_logit : nullptr,
            next_is_moe ? nbw.moe.shortcut_pre_norm : nullptr,
            next_is_moe ? d_x_shortcut_ : nullptr,
            TB, H, num_res, c.norm_eps, compute_stream_);
        next_reads_done = true;
      } else {
        kernels::launch_wide_resid_write_f32(
            d_streams_, d_routed_out_, d_shared_out_,
            bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
            TB, H, num_res, max_forget, compute_stream_);
      }
    } else {
      // Non-MoE block (mixer only or mixer + Dense FFN)
      if (!next_reads_done) {
        kernels::launch_wide_resid_read_rmsnorm_f32(
            d_streams_, bw.attn_conn.read_logit, bw.attn_norm, d_x_attn_,
            TB, H, num_res, c.norm_eps, compute_stream_);
      }
      next_reads_done = false;

      if (bw.spec.mixer == MixerType::GDP) {
        run_gdp_block_batch(bw, d_x_attn_, d_mixer_out_, TB, verify_ro_gdp);
      } else {
        run_dsa_block_batch(bw.dsa, bw.spec.dsa_idx, base_pos, TB, d_x_attn_, d_mixer_out_);
      }

      if (bw.spec.ffn == FfnType::Dense) {
        kernels::launch_wide_resid_step_f32(
            d_streams_, d_mixer_out_, nullptr,
            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, max_forget,
            bw.ffn_conn.read_logit, bw.ffn_norm, d_x_ffn_,
            nullptr, nullptr, nullptr,
            TB, H, num_res, c.norm_eps, compute_stream_);
        launch_linear_weight_f32(bw.dense_ffn.w1, d_x_ffn_, d_ffn_mid_, TB, compute_stream_);
        launch_linear_weight_f32(
            bw.dense_ffn.w2, d_ffn_mid_, d_shared_out_, TB, compute_stream_,
            /*act_relu2=*/true, clamp);
        if (can_fuse_next_read) {
          const auto& nbw = all_blocks[static_cast<std::size_t>(b_idx + 1)];
          const bool next_is_moe = (nbw.spec.ffn == FfnType::MoE);
          kernels::launch_wide_resid_step_f32(
              d_streams_, d_shared_out_, nullptr,
              bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, max_forget,
              nbw.attn_conn.read_logit, nbw.attn_norm, d_x_attn_,
              next_is_moe ? nbw.moe.shortcut_read_logit : nullptr,
              next_is_moe ? nbw.moe.shortcut_pre_norm : nullptr,
              next_is_moe ? d_x_shortcut_ : nullptr,
              TB, H, num_res, c.norm_eps, compute_stream_);
          next_reads_done = true;
        } else {
          kernels::launch_wide_resid_write_f32(
              d_streams_, d_shared_out_, nullptr,
              bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
              TB, H, num_res, max_forget, compute_stream_);
        }
      } else {
        if (can_fuse_next_read) {
          const auto& nbw = all_blocks[static_cast<std::size_t>(b_idx + 1)];
          const bool next_is_moe = (nbw.spec.ffn == FfnType::MoE);
          kernels::launch_wide_resid_step_f32(
              d_streams_, d_mixer_out_, nullptr,
              bw.attn_conn.write_logit, bw.attn_conn.retention_logit, max_forget,
              nbw.attn_conn.read_logit, nbw.attn_norm, d_x_attn_,
              next_is_moe ? nbw.moe.shortcut_read_logit : nullptr,
              next_is_moe ? nbw.moe.shortcut_pre_norm : nullptr,
              next_is_moe ? d_x_shortcut_ : nullptr,
              TB, H, num_res, c.norm_eps, compute_stream_);
          next_reads_done = true;
        } else {
          kernels::launch_wide_resid_write_f32(
              d_streams_, d_mixer_out_, nullptr,
              bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
              TB, H, num_res, max_forget, compute_stream_);
        }
      }
    }

    // Post-block hooks (Patchscopes / JVP, Affect Lab steering/ablation, live ITAP, tap extraction)
    if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == b_idx &&
        patch->tok_slot >= 0 && patch->tok_slot < TB) {
      if (patch->additive) {
        patch_wide_resid_additive_f32_kernel<<<1, 256, 0, compute_stream_>>>(
            d_streams_, spine_.wide_readout_logit(), patch->d_unit_vec,
            patch->tok_slot, H, num_res, patch->scale);
      } else {
        patch_wide_resid_rms_matched_f32_kernel<<<1, 256, 0, compute_stream_>>>(
            d_streams_, patch->d_unit_vec, patch->tok_slot, H, num_res, patch->scale, patch->blend);
      }
    }
    if (has_active_steering_ && steer_block_active_[static_cast<std::size_t>(b_idx)]) {
      const dim3 sgrid((H + 255) / 256, TB);
      const float* blk_delta =
          d_steer_table_ + static_cast<std::size_t>(b_idx) * static_cast<std::size_t>(num_res) * H;
      add_wide_resid_steering_f32_kernel<<<sgrid, 256, 0, compute_stream_>>>(
          d_streams_, blk_delta, H, num_res);
    }
    if (has_active_steering_ && active_ablate_count_ > 0 &&
        b_idx < static_cast<int>(ablate_block_mask_.size()) &&
        ablate_block_mask_[static_cast<std::size_t>(b_idx)] != 0u) {
      ablate_wide_resid_dirs_f32_kernel<<<TB, 256, 0, compute_stream_>>>(
          d_streams_, d_ablate_vecs_, d_ablate_betas_, d_ablate_smasks_,
          ablate_block_mask_[static_cast<std::size_t>(b_idx)],
          active_ablate_count_, H, num_res);
    }
    if (capture_extract_block == b_idx) {
      capture_wide_resid_extract_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
          d_streams_, spine_.wide_readout_logit(), d_extract_buf_, TB - 1, 0, H, num_res);
    }
    if (capture_live_taps || capture_extract_all_taps) {
      const int n_live = static_cast<int>(tap_blocks_.size());
      for (int ti = 0; ti < n_live; ++ti) {
        if (b_idx == tap_blocks_[static_cast<std::size_t>(ti)]) {
          if (capture_live_taps) {
            const dim3 tgrid((H + 255) / 256, TB);
            capture_wide_resid_tap_bf16_kernel<<<tgrid, 256, 0, compute_stream_>>>(
                d_streams_, spine_.wide_readout_logit(), d_tap_buf_, ti, n_live, H, num_res);
          }
          if (capture_extract_all_taps && static_cast<std::size_t>(ti) < extract_buf_slots_) {
            capture_wide_resid_extract_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
                d_streams_, spine_.wide_readout_logit(), d_extract_buf_, TB - 1, ti, H, num_res);
          }
          break;
        }
      }
    }
    if (tap_cap != nullptr && tap_cap->blocks != nullptr) {
      const auto& req_blocks = *tap_cap->blocks;
      const __nv_bfloat16* readout_ptr = nullptr;
      if (tap_cap->readout == TapReadoutMode::Final) {
        readout_ptr = spine_.wide_readout_logit();
      } else if (tap_cap->readout == TapReadoutMode::NextBlock) {
        readout_ptr = (b_idx + 1 < n_blocks)
                          ? all_blocks[static_cast<std::size_t>(b_idx + 1)].attn_conn.read_logit
                          : spine_.wide_readout_logit();
      }
      for (std::size_t ti = 0; ti < req_blocks.size(); ++ti) {
        if (b_idx == req_blocks[ti]) {
          if (tap_cap->accum_buf != nullptr && tap_cap->tok_end > tap_cap->tok_start) {
            accumulate_wide_resid_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
                d_streams_, readout_ptr, tap_cap->accum_buf,
                tap_cap->tok_start, tap_cap->tok_end, static_cast<int>(ti), H, num_res);
          }
          if (tap_cap->traj_buf != nullptr && tap_cap->traj_total_tokens > 0) {
            const dim3 tgrid((H + 255) / 256, TB);
            capture_wide_resid_traj_bf16_kernel<<<tgrid, 256, 0, compute_stream_>>>(
                d_streams_, readout_ptr, tap_cap->traj_buf,
                static_cast<int>(ti), tap_cap->traj_base_pos, tap_cap->traj_total_tokens, H, num_res);
          }
        }
      }
      if (tap_cap->stop_after_block >= 0 && b_idx == tap_cap->stop_after_block) {
        break;
      }
    }
  }

  // Final wide-residual readout + RMSNorm + optional LM head / GPU argmax
  const bool need_logits = (host_logits_out != nullptr) || (host_argmax_out != nullptr);
  const bool need_final_h =
      need_logits || (tap_cap == nullptr && opts_.spec_mtp && spine_.mtp().loaded);
  if (need_final_h) {
    kernels::launch_wide_resid_read_rmsnorm_f32(
        d_streams_, spine_.wide_readout_logit(), spine_.final_norm(), d_final_h_,
        TB, H, num_res, c.norm_eps, compute_stream_);
  }
  if (need_logits) {
    const int lm_t = last_token_logits_only ? 1 : TB;
    const float* lm_in =
        last_token_logits_only ? (d_final_h_ + static_cast<std::size_t>(TB - 1) * H) : d_final_h_;
    launch_linear_weight_f32(spine_.lm_head(), lm_in, d_logits_, lm_t, compute_stream_);
    if (host_logits_out != nullptr) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          host_logits_out, d_logits_,
          static_cast<std::size_t>(lm_t) * static_cast<std::size_t>(c.vocab_size) * sizeof(float),
          cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (host_argmax_out != nullptr) {
      for (int t = 0; t < lm_t; ++t) {
        kernels::launch_argmax_f32(
            d_logits_ + static_cast<std::size_t>(t) * c.vocab_size,
            d_argmax_id_ + t, c.vocab_size, compute_stream_);
      }
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_argmax_id_, d_argmax_id_, static_cast<std::size_t>(lm_t) * sizeof(std::int32_t),
          cudaMemcpyDeviceToHost, compute_stream_));
    }
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    if (host_argmax_out != nullptr) {
      for (int t = 0; t < lm_t; ++t) host_argmax_out[t] = h_argmax_id_[t];
    }
  } else {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  }
  seq_len_ += TB;
}

void NemoChonkRuntime::forward_one_token(
    std::int32_t token_id, float* host_logits_out, std::int32_t* host_argmax_out) {
  forward_batch_tokens(&token_id, 1, host_logits_out, host_argmax_out, false, false);
}

// ── Layer-Major Multi-Chunk Fast Prefill (`prefill_super`) ────────────────────────────────────
// Runs Tensor Core trunk GEMM + Gram-coupled B=8 GDP scan + 4-warp TC DSA indexer & MQA +
// m16n8k32 INT8 TC grouped MXFP4 experts, copying each off-card expert ONCE per super-batch!
void NemoChonkRuntime::prefill_super(
    const std::int32_t* token_ids, int N,
    float* host_last_logits, std::int32_t* host_last_argmax,
    bool prime_mtp_ring,
    const std::function<void(int, int)>& on_prefill) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  if (N <= 0) return;
  ensure_kv_capacity(static_cast<std::size_t>(seq_len_ + N));

  const auto& c = manifest_.config;
  const int H = c.dim;
  const int num_res = c.wide_residual.num_residuals;
  const float max_forget = c.wide_residual.max_forget;
  const float clamp = c.squared_relu_tanh_clamp_scale;
  const int topk = c.moe.num_experts_per_tok;
  const int n_exp = c.moe.num_experts;
  const int q_sz = c.n_heads * c.head_dim;
  const int kv_sz = c.n_kv_heads * c.head_dim;
  const int qkv_stride = q_sz + 2 * kv_sz;
  const int conv_dim = c.gdp.conv_dim();
  const int out_dim = c.gdp.out_dim();
  const int qg_stride = conv_dim + out_dim;
  const int db_stride = c.gdp.n_v_heads * (1 + c.gdp.num_householder);
  const int kw_stride = c.dsa.head_dim + c.dsa.n_heads;
  const int ffn_max = std::max(c.hidden_dim, c.moe.expert_hidden_dim * c.moe.num_shared_experts);
  const bool nano_gdp = (c.gdp.n_v_heads == 24 && c.gdp.qk_head_dim == 128 &&
                         c.gdp.v_head_dim == 64 && c.gdp.num_householder == 3 &&
                         c.gdp.conv_kernel_size == 4);

  // Choose chunk size C and super-batch window M_cap conservatively to stay inside free VRAM!
  std::size_t free_vram = 0, total_vram = 0;
  LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  int C = std::clamp(opts_.prefill_chunk, 64, 512);
  if (free_vram < (1024ULL << 20)) C = std::min(C, 128);
  C = std::min(C, N);
  int M_cap = std::min(N, (free_vram >= (1536ULL << 20)) ? 2048 : 1024);
  M_cap = std::max(M_cap, C);

  // RAII temporary prefill workspace (released cleanly on exit so 0 VRAM is kept during decode!)
  struct PrefillArena {
    float* d_streams = nullptr;    // [M_cap, 3, H]
    int* d_ids = nullptr;          // [M_cap, topk]
    float* d_wts = nullptr;        // [M_cap, topk]
    float* d_latent = nullptr;     // [M_cap, 768]
    float* d_zacc = nullptr;       // [M_cap, 768]
    float* d_x0 = nullptr;         // [C, H]
    float* d_x1 = nullptr;         // [C, H]
    float* d_out0 = nullptr;       // [C, H]
    float* d_out1 = nullptr;       // [C, H]
    float* d_ffn_mid = nullptr;    // [C, ffn_max]
    float* d_router = nullptr;     // [C, 512]
    float* d_gdp_qg = nullptr;     // [C, 18432]
    float* d_gdp_db = nullptr;     // [C, 96]
    float* d_gdp_o = nullptr;      // [C, 1536]
    float* d_gdp_on = nullptr;     // [C, 1536]
    float* d_dsa_qkv = nullptr;    // [C, 4608]
    float* d_dsa_o = nullptr;      // [C, 4096]
    float* d_idx_qin = nullptr;    // [C, H]
    float* d_idx_q = nullptr;      // [C, idx_h * idx_hd]
    float* d_idx_kw = nullptr;     // [C, idx_hd + idx_h]
    int* d_idx_topk = nullptr;     // [C, dsa.topk]
    float* d_idx_scores = nullptr; // [C, max_score_stride]
    int score_stride = 0;
    void** d_stg_tab[2] = {nullptr, nullptr};
    cudaEvent_t ev_cp[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp[2] = {nullptr, nullptr};
    std::uint8_t* h_bounce[2] = {nullptr, nullptr};
    bool h_bounce_pinned[2] = {false, false};
    std::size_t h_bounce_slots = 0;
    kernels::GroupedExpertScratch grp_scratch;

    ~PrefillArena() {
      auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      cf(d_streams); cf(d_ids); cf(d_wts); cf(d_latent); cf(d_zacc);
      cf(d_x0); cf(d_x1); cf(d_out0); cf(d_out1); cf(d_ffn_mid); cf(d_router);
      cf(d_gdp_qg); cf(d_gdp_db); cf(d_gdp_o); cf(d_gdp_on);
      cf(d_dsa_qkv); cf(d_dsa_o); cf(d_idx_qin); cf(d_idx_q); cf(d_idx_kw);
      cf(d_idx_topk); cf(d_idx_scores);
      cf(d_stg_tab[0]); cf(d_stg_tab[1]);
      if (ev_cp[0]) cudaEventDestroy(ev_cp[0]);
      if (ev_cp[1]) cudaEventDestroy(ev_cp[1]);
      if (ev_comp[0]) cudaEventDestroy(ev_comp[0]);
      if (ev_comp[1]) cudaEventDestroy(ev_comp[1]);
      for (int h = 0; h < 2; ++h) {
        if (h_bounce[h]) {
          if (h_bounce_pinned[h]) cudaFreeHost(h_bounce[h]);
          else std::free(h_bounce[h]);
          h_bounce[h] = nullptr;
        }
      }
      grp_scratch.release();
    }
  } pp;

  auto pmalloc = [](auto*& p, std::size_t n) {
    LECHATON_CUDA_CHECK(cudaMalloc(&p, n * sizeof(*p)));
  };
  pmalloc(pp.d_streams, static_cast<std::size_t>(M_cap) * num_res * H);
  pmalloc(pp.d_ids, static_cast<std::size_t>(M_cap) * topk);
  pmalloc(pp.d_wts, static_cast<std::size_t>(M_cap) * topk);
  pmalloc(pp.d_latent, static_cast<std::size_t>(M_cap) * c.moe.expert_latent_dim);
  pmalloc(pp.d_zacc, static_cast<std::size_t>(M_cap) * c.moe.expert_latent_dim);
  pmalloc(pp.d_x0, static_cast<std::size_t>(C) * H);
  pmalloc(pp.d_x1, static_cast<std::size_t>(C) * H);
  pmalloc(pp.d_out0, static_cast<std::size_t>(C) * H);
  pmalloc(pp.d_out1, static_cast<std::size_t>(C) * H);
  pmalloc(pp.d_ffn_mid, static_cast<std::size_t>(C) * ffn_max);
  pmalloc(pp.d_router, static_cast<std::size_t>(C) * n_exp);
  pmalloc(pp.d_gdp_qg, static_cast<std::size_t>(C) * qg_stride);
  pmalloc(pp.d_gdp_db, static_cast<std::size_t>(C) * db_stride);
  pmalloc(pp.d_gdp_o, static_cast<std::size_t>(C) * out_dim);
  pmalloc(pp.d_gdp_on, static_cast<std::size_t>(C) * out_dim);
  pmalloc(pp.d_dsa_qkv, static_cast<std::size_t>(C) * qkv_stride);
  pmalloc(pp.d_dsa_o, static_cast<std::size_t>(C) * q_sz);
  pmalloc(pp.d_idx_qin, static_cast<std::size_t>(C) * H);
  pmalloc(pp.d_idx_q, static_cast<std::size_t>(C) * c.dsa.n_heads * c.dsa.head_dim);
  pmalloc(pp.d_idx_kw, static_cast<std::size_t>(C) * kw_stride);
  pmalloc(pp.d_idx_topk, static_cast<std::size_t>(C) * c.dsa.topk);
  pmalloc(pp.d_stg_tab[0], static_cast<std::size_t>(n_exp));
  pmalloc(pp.d_stg_tab[1], static_cast<std::size_t>(n_exp));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&pp.ev_cp[0], cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&pp.ev_cp[1], cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&pp.ev_comp[0], cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&pp.ev_comp[1], cudaEventDisableTiming));

  const int half_stg = std::max(1, static_cast<int>(cache_->staging_capacity() / 2));
  pp.h_bounce_slots = static_cast<std::size_t>(half_stg);
  const std::size_t bounce_bytes = pp.h_bounce_slots * cache_->l2_stride();
  for (int h = 0; h < 2; ++h) {
    void* hb_raw = nullptr;
    if (cudaHostAlloc(&hb_raw, bounce_bytes, cudaHostAllocDefault) == cudaSuccess && hb_raw) {
      pp.h_bounce[h] = static_cast<std::uint8_t*>(hb_raw);
      pp.h_bounce_pinned[h] = true;
    } else {
      cudaGetLastError();
      if (::posix_memalign(&hb_raw, 4096, bounce_bytes) == 0 && hb_raw) {
        pp.h_bounce[h] = static_cast<std::uint8_t*>(hb_raw);
        pp.h_bounce_pinned[h] = false;
      }
    }
  }
  pp.grp_scratch.ensure(C, topk, /*use_x16=*/true);

  std::vector<int> h_ids_super(static_cast<std::size_t>(M_cap) * topk);
  std::vector<int> exp_counts(static_cast<std::size_t>(n_exp));
  std::vector<void*> h_stg_ptrs(static_cast<std::size_t>(n_exp));
  const auto& all_blocks = spine_.blocks();
  const int n_blocks = static_cast<int>(all_blocks.size());

  auto run_dsa_chunk = [&](const DsaLayerWeights& dsa, int dsa_slot, int pos_c, int Tc,
                           const float* d_x_in, float* d_x_out) {
    void* kv_buf = d_dsa_kv_[dsa_slot];
    std::uint8_t* idx_k_buf = d_dsa_idx_k_[dsa_slot];

    launch_linear_weight_f32(dsa.wqkv, d_x_in, pp.d_dsa_qkv, Tc, compute_stream_);
    if (opts_.fp8_kv) {
      kernels::launch_dsa_kv_write_fp8_f32(
          pp.d_dsa_qkv + q_sz, pp.d_dsa_qkv + q_sz + kv_sz,
          static_cast<std::uint8_t*>(kv_buf), pos_c, Tc,
          c.dsa.fp8_kv_cache_scale_floor, compute_stream_, qkv_stride);
    } else {
      kernels::launch_dsa_kv_write_bf16_f32(
          pp.d_dsa_qkv + q_sz, pp.d_dsa_qkv + q_sz + kv_sz,
          static_cast<__nv_bfloat16*>(kv_buf), pos_c, Tc, compute_stream_, qkv_stride);
    }

    const int dense_n = std::clamp(c.dsa.topk - pos_c, 0, Tc);
    const int sparse_n = Tc - dense_n;
    if (dsa.has_indexer) {
      launch_linear_weight_f32(dsa.indexer.wk_weights, d_x_in, pp.d_idx_kw, Tc, compute_stream_);
      kernels::launch_dsa_indexer_k_write_fp8_f32(
          pp.d_idx_kw, dsa.indexer.k_norm_w, dsa.indexer.k_norm_b, idx_k_buf,
          pos_c, Tc, c.dsa.head_dim, c.dsa.norm_eps, c.dsa.fp8_indexer_k_amax_floor,
          compute_stream_, kw_stride);
    }

    // 1) Causal dense rows [0 .. dense_n) -> 4-warp BF16 Tensor Core MQA!
    if (dense_n > 0) {
      kernels::launch_dsa_mqa_prefill_batch_f32(
          pp.d_dsa_qkv, kv_buf, nullptr, pp.d_dsa_o,
          pos_c, dense_n, c.n_heads, c.head_dim, c.dsa.topk, opts_.fp8_kv,
          compute_stream_, qkv_stride);
    }

    // 2) Sparse rows [dense_n .. Tc) -> 64x64 TC indexer + 3-pass radix top-K + 4-warp TC MQA!
    if (sparse_n > 0) {
      const int sp_pos = pos_c + dense_n;
      const int need_stride = sp_pos + sparse_n;
      if (need_stride > pp.score_stride) {
        if (pp.d_idx_scores) cudaFree(pp.d_idx_scores);
        pp.score_stride = need_stride;
        LECHATON_CUDA_CHECK(cudaMalloc(
            &pp.d_idx_scores, static_cast<std::size_t>(C) * pp.score_stride * sizeof(float)));
      }
      if (dsa.has_indexer) {
        kernels::launch_layernorm_f32(
            d_x_in + static_cast<std::size_t>(dense_n) * H,
            dsa.indexer.q_input_norm_w, dsa.indexer.q_input_norm_b, pp.d_idx_qin,
            sparse_n, H, c.dsa.norm_eps, compute_stream_);
        launch_linear_weight_f32(dsa.indexer.wq_b, pp.d_idx_qin, pp.d_idx_q, sparse_n, compute_stream_);
        kernels::launch_dsa_indexer_score_fp8_batch_f32(
            pp.d_idx_q,
            pp.d_idx_kw + static_cast<std::size_t>(dense_n) * kw_stride + c.dsa.head_dim,
            idx_k_buf, pp.d_idx_scores, sp_pos, sparse_n, pp.score_stride,
            c.dsa.n_heads, c.dsa.head_dim, compute_stream_, kw_stride);
        kernels::launch_dsa_select_topk_batch_f32(
            pp.d_idx_scores, pp.score_stride, pp.d_idx_topk,
            sp_pos, sparse_n, c.dsa.topk, compute_stream_);
      }
      kernels::launch_dsa_mqa_prefill_batch_f32(
          pp.d_dsa_qkv + static_cast<std::size_t>(dense_n) * qkv_stride,
          kv_buf, pp.d_idx_topk,
          pp.d_dsa_o + static_cast<std::size_t>(dense_n) * q_sz,
          sp_pos, sparse_n, c.n_heads, c.head_dim, c.dsa.topk, opts_.fp8_kv,
          compute_stream_, qkv_stride);
    }

    launch_linear_weight_f32(dsa.wo, pp.d_dsa_o, d_x_out, Tc, compute_stream_);
  };

  auto run_gdp_chunk = [&](const BlockWeights& bw, int Tc, const float* d_x_in, float* d_x_out) {
    launch_linear_weight_f32(bw.gdp.wqkv_gate, d_x_in, pp.d_gdp_qg, Tc, compute_stream_);
    launch_linear_weight_f32(bw.gdp.w_decay_beta, d_x_in, pp.d_gdp_db, Tc, compute_stream_);
    if (nano_gdp) {
      kernels::launch_gdp_prefill_fused_f32(
          pp.d_gdp_qg, pp.d_gdp_db, d_gdp_conv_[bw.spec.gdp_idx], bw.gdp.conv_w,
          bw.gdp.A_log, bw.gdp.dt_bias, d_gdp_ssm_[bw.spec.gdp_idx], bw.gdp.o_norm,
          pp.d_gdp_o, pp.d_gdp_on, Tc,
          c.gdp.decay_lower_bound.has_value(),
          c.gdp.decay_lower_bound.value_or(-1e30f), c.norm_eps, compute_stream_);
    } else {
      kernels::launch_gdp_conv1d_silu_f32(
          pp.d_gdp_qg, d_gdp_conv_[bw.spec.gdp_idx], bw.gdp.conv_w,
          Tc, conv_dim, c.gdp.conv_kernel_size, compute_stream_, nullptr, qg_stride);
      kernels::launch_gdp_recurrence_f32(
          pp.d_gdp_qg, pp.d_gdp_db, pp.d_gdp_db + c.gdp.n_v_heads,
          bw.gdp.A_log, bw.gdp.dt_bias, d_gdp_ssm_[bw.spec.gdp_idx], pp.d_gdp_o,
          Tc, c.gdp.n_v_heads, c.gdp.qk_head_dim, c.gdp.v_head_dim, c.gdp.num_householder,
          c.gdp.decay_lower_bound.has_value(),
          c.gdp.decay_lower_bound.value_or(-1e30f), compute_stream_, nullptr,
          qg_stride, db_stride);
      kernels::launch_gdp_mamba2_o_norm_f32(
          pp.d_gdp_o, pp.d_gdp_qg + conv_dim, bw.gdp.o_norm, pp.d_gdp_on,
          Tc, c.gdp.n_v_heads, c.gdp.v_head_dim, c.norm_eps, compute_stream_, qg_stride);
    }
    launch_linear_weight_f32(bw.gdp.wo, pp.d_gdp_on, d_x_out, Tc, compute_stream_);
  };

  // Process prompt in super-batches of up to M_cap (2048) tokens!
  for (int sup_off = 0; sup_off < N; sup_off += M_cap) {
    const int M = std::min(M_cap, N - sup_off);
    const int S = (M + C - 1) / C;
    const bool is_last_super = (sup_off + M == N);
    const int base_pos = seq_len_;

    // Step 0: Embed all M tokens into pp.d_streams [M, 3, H]
    for (int ci = 0; ci < S; ++ci) {
      const int off = ci * C;
      const int Tc = std::min(C, M - off);
      embed_tokens_to_gpu(token_ids + sup_off + off, Tc, pp.d_x0, compute_stream_);
      kernels::launch_wide_resid_init_f32(
          pp.d_x0, pp.d_streams + static_cast<std::size_t>(off) * num_res * H,
          Tc, H, num_res, compute_stream_);
    }

    // Step 1: Layer-major execution across all 40 blocks!
    for (int b_idx = 0; b_idx < n_blocks; ++b_idx) {
      const auto& bw = all_blocks[static_cast<std::size_t>(b_idx)];
      const bool is_moe = (bw.spec.ffn == FfnType::MoE);

      if (!is_moe) {
        for (int ci = 0; ci < S; ++ci) {
          const int off = ci * C;
          const int Tc = std::min(C, M - off);
          float* st_c = pp.d_streams + static_cast<std::size_t>(off) * num_res * H;

          kernels::launch_wide_resid_read_rmsnorm_f32(
              st_c, bw.attn_conn.read_logit, bw.attn_norm, pp.d_x0,
              Tc, H, num_res, c.norm_eps, compute_stream_);
          if (bw.spec.mixer == MixerType::GDP) {
            run_gdp_chunk(bw, Tc, pp.d_x0, pp.d_out0);
          } else {
            run_dsa_chunk(bw.dsa, bw.spec.dsa_idx, base_pos + off, Tc, pp.d_x0, pp.d_out0);
          }

          if (bw.spec.ffn == FfnType::Dense) {
            kernels::launch_wide_resid_step_f32(
                st_c, pp.d_out0, nullptr,
                bw.attn_conn.write_logit, bw.attn_conn.retention_logit, max_forget,
                bw.ffn_conn.read_logit, bw.ffn_norm, pp.d_x0,
                nullptr, nullptr, nullptr, Tc, H, num_res, c.norm_eps, compute_stream_);
            launch_linear_weight_f32(bw.dense_ffn.w1, pp.d_x0, pp.d_ffn_mid, Tc, compute_stream_);
            launch_linear_weight_f32(
                bw.dense_ffn.w2, pp.d_ffn_mid, pp.d_out0, Tc, compute_stream_,
                /*act_relu2=*/true, clamp);
            kernels::launch_wide_resid_write_f32(
                st_c, pp.d_out0, nullptr,
                bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
                Tc, H, num_res, max_forget, compute_stream_);
          } else {
            kernels::launch_wide_resid_write_f32(
                st_c, pp.d_out0, nullptr,
                bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
                Tc, H, num_res, max_forget, compute_stream_);
          }
        }
      } else {
        // B1: Router + Down-proj + Mixer for all S chunks in exact sequential order
        for (int ci = 0; ci < S; ++ci) {
          const int off = ci * C;
          const int Tc = std::min(C, M - off);
          float* st_c = pp.d_streams + static_cast<std::size_t>(off) * num_res * H;

          kernels::launch_wide_resid_dual_read_rmsnorm_f32(
              st_c,
              bw.attn_conn.read_logit, bw.attn_norm, pp.d_x0,
              bw.moe.shortcut_read_logit, bw.moe.shortcut_pre_norm, pp.d_x1,
              Tc, H, num_res, c.norm_eps, compute_stream_);
          launch_linear_weight_f32(bw.moe.gate, pp.d_x1, pp.d_router, Tc, compute_stream_);
          kernels::launch_moe_sigmoid_bias_topk_f32(
              pp.d_router, bw.moe.router_biases, nullptr,
              pp.d_ids + static_cast<std::size_t>(off) * topk,
              pp.d_wts + static_cast<std::size_t>(off) * topk,
              Tc, n_exp, topk, c.moe.routed_scale, c.moe.router_bias_space, 0.0f, compute_stream_);
          launch_linear_weight_f32(
              bw.moe.routed_down_proj, pp.d_x1,
              pp.d_latent + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
              Tc, compute_stream_);

          if (bw.spec.mixer == MixerType::GDP) {
            run_gdp_chunk(bw, Tc, pp.d_x0, pp.d_out0);
          } else {
            run_dsa_chunk(bw.dsa, bw.spec.dsa_idx, base_pos + off, Tc, pp.d_x0, pp.d_out0);
          }
          kernels::launch_wide_resid_write_f32(
              st_c, pp.d_out0, nullptr,
              bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
              Tc, H, num_res, max_forget, compute_stream_);
        }

        // Pull router IDs for the super-batch while GPU runs ALL L1-resident grouped experts!
        LECHATON_CUDA_CHECK(cudaEventRecord(route_ready_ev_, compute_stream_));
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, route_ready_ev_, 0));
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            h_ids_super.data(), pp.d_ids,
            static_cast<std::size_t>(M) * topk * sizeof(int),
            cudaMemcpyDeviceToHost, copy_stream_));
        LECHATON_CUDA_CHECK(cudaEventRecord(meta_done_ev_, copy_stream_));

        // B2a: Run ALL L1-resident experts across ALL S chunks using m16n8k32 INT8 TC grouped kernels!
        const void* const* d_l1_tab =
            cache_->sync_l1_ptr_table_layer(bw.spec.moe_idx, compute_stream_);
        for (int ci = 0; ci < S; ++ci) {
          const int off = ci * C;
          const int Tc = std::min(C, M - off);
          kernels::launch_moe_mxfp4_grouped_i8_f32(
              d_l1_tab,
              pp.d_ids + static_cast<std::size_t>(off) * topk,
              pp.d_wts + static_cast<std::size_t>(off) * topk,
              pp.d_latent + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
              pp.d_zacc + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
              /*zero_accum=*/true, Tc, topk, clamp, pp.grp_scratch, /*use_x16=*/true,
              compute_stream_);
        }

        // B2b: Collect off-card experts hit by this super-batch, sort by frequency descending so
        // the hottest prompt experts stream directly into empty permanent L1A slots at 0 extra PCIe cost!
        LECHATON_CUDA_CHECK(cudaEventSynchronize(meta_done_ev_));
        std::fill(exp_counts.begin(), exp_counts.end(), 0);
        for (int i = 0; i < M * topk; ++i) {
          const int eid = h_ids_super[static_cast<std::size_t>(i)];
          if (eid >= 0 && eid < n_exp) ++exp_counts[static_cast<std::size_t>(eid)];
        }
        int layer_l1_used = 0;
        std::size_t layer_l1_hits = 0;
        std::vector<int> off_card_eids;
        off_card_eids.reserve(static_cast<std::size_t>(n_exp));
        for (int eid = 0; eid < n_exp; ++eid) {
          const bool in_l1 = (cache_->l1_device_ptr(bw.spec.moe_idx, eid) != nullptr);
          if (in_l1) ++layer_l1_used;
          if (exp_counts[static_cast<std::size_t>(eid)] > 0) {
            if (in_l1) ++layer_l1_hits;
            else off_card_eids.push_back(eid);
          }
        }
        if (layer_l1_hits > 0) cache_->note_prefill_l1_hits(layer_l1_hits);
        std::sort(off_card_eids.begin(), off_card_eids.end(), [&](int a, int b) {
          const int ca = exp_counts[static_cast<std::size_t>(a)];
          const int cb = exp_counts[static_cast<std::size_t>(b)];
          return (ca != cb) ? (ca > cb) : (a < b);
        });

        const int n_off = static_cast<int>(off_card_eids.size());
        const int n_grp = (n_off + half_stg - 1) / half_stg;
        std::vector<const void*> host_ptrs;
        std::vector<void*> dev_dsts;
        std::vector<std::uint8_t> skip_l2;
        for (int gi = 0; gi < n_grp; ++gi) {
          const int h = gi & 1;
          const int g0 = gi * half_stg;
          const int gn = std::min(half_stg, n_off - g0);
          std::vector<int> grp_eids(off_card_eids.begin() + g0, off_card_eids.begin() + g0 + gn);

          if (gi >= 2) {
            LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, pp.ev_comp[h], 0));
            // Wait before overwriting host bounce buffer on CPU if any L3 read uses it
            LECHATON_CUDA_CHECK(cudaEventSynchronize(pp.ev_cp[h]));
          }

          // Reserve empty permanent L1A slots for the hottest non-L2 experts (strict exclusivity!)
          std::fill(h_stg_ptrs.begin(), h_stg_ptrs.end(), nullptr);
          dev_dsts.resize(static_cast<std::size_t>(gn));
          skip_l2.assign(static_cast<std::size_t>(gn), 0u);
          for (int j = 0; j < gn; ++j) {
            const int eid = grp_eids[static_cast<std::size_t>(j)];
            void* perm_l1 = cache_->try_reserve_empty_l1_slot_for_prefill(
                bw.spec.moe_idx, eid, exp_counts[static_cast<std::size_t>(eid)], layer_l1_used);
            void* dst = perm_l1 ? perm_l1
                                : cache_->l1_staging_ptr(static_cast<std::size_t>(h * half_stg + j));
            if (perm_l1) skip_l2[static_cast<std::size_t>(j)] = 1u;
            dev_dsts[static_cast<std::size_t>(j)] = dst;
            h_stg_ptrs[static_cast<std::size_t>(eid)] = dst;
          }

          cache_->fetch_layer_experts_host(
              bw.spec.moe_idx, grp_eids, pp.h_bounce[h], pp.h_bounce_slots, host_ptrs, &skip_l2);

          cache_->copy_experts_h2d_batch(host_ptrs.data(), dev_dsts.data(), gn, copy_stream_);
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              pp.d_stg_tab[h], h_stg_ptrs.data(),
              static_cast<std::size_t>(n_exp) * sizeof(void*),
              cudaMemcpyHostToDevice, copy_stream_));
          LECHATON_CUDA_CHECK(cudaEventRecord(pp.ev_cp[h], copy_stream_));

          LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, pp.ev_cp[h], 0));
          for (int ci = 0; ci < S; ++ci) {
            const int off = ci * C;
            const int Tc = std::min(C, M - off);
            kernels::launch_moe_mxfp4_grouped_i8_f32(
                const_cast<const void* const*>(pp.d_stg_tab[h]),
                pp.d_ids + static_cast<std::size_t>(off) * topk,
                pp.d_wts + static_cast<std::size_t>(off) * topk,
                pp.d_latent + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
                pp.d_zacc + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
                /*zero_accum=*/false, Tc, topk, clamp, pp.grp_scratch, /*use_x16=*/true,
                compute_stream_);
          }
          LECHATON_CUDA_CHECK(cudaEventRecord(pp.ev_comp[h], compute_stream_));
        }

        // B3: Latent RMSNorm + up_proj + shared expert + wide write for all S chunks!
        for (int ci = 0; ci < S; ++ci) {
          const int off = ci * C;
          const int Tc = std::min(C, M - off);
          float* st_c = pp.d_streams + static_cast<std::size_t>(off) * num_res * H;

          kernels::launch_rmsnorm_f32(
              pp.d_zacc + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
              bw.moe.routed_norm,
              pp.d_latent + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
              Tc, c.moe.expert_latent_dim, c.norm_eps, compute_stream_);
          launch_linear_weight_f32(
              bw.moe.routed_up_proj,
              pp.d_latent + static_cast<std::size_t>(off) * c.moe.expert_latent_dim,
              pp.d_out0, Tc, compute_stream_);

          kernels::launch_wide_resid_read_rmsnorm_f32(
              st_c, bw.ffn_conn.read_logit, bw.ffn_norm, pp.d_x0,
              Tc, H, num_res, c.norm_eps, compute_stream_);
          launch_linear_weight_f32(bw.moe.shared_w1, pp.d_x0, pp.d_ffn_mid, Tc, compute_stream_);
          launch_linear_weight_f32(
              bw.moe.shared_w2, pp.d_ffn_mid, pp.d_out1, Tc, compute_stream_,
              /*act_relu2=*/true, clamp);
          kernels::launch_wide_resid_write_f32(
              st_c, pp.d_out0, pp.d_out1,
              bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
              Tc, H, num_res, max_forget, compute_stream_);
        }
      }
      if (on_prefill) {
        const int approx_done = sup_off + ((b_idx + 1) * M) / n_blocks;
        on_prefill(approx_done, N);
      }
    }

    // Tail-only MTP K/V ring priming (only last `mtp_w_` prompt tokens!)
    if (prime_mtp_ring && spine_.mtp().loaded) {
      const int total_end = base_pos + M;
      const int first_cell = std::max(0, (base_pos - sup_off + N - 1) - mtp_w_);
      const int run_beg = std::max(base_pos, first_cell);
      const int run_end = std::min(total_end, base_pos - sup_off + N - 1);
      if (run_beg < run_end) {
        if (mtp_pos_ < run_beg) {
          mtp_pos_ = run_beg;
          mtp_pos_lo_ = std::max(mtp_pos_lo_, run_beg);
        }
        for (int p = run_beg; p < run_end; p += C) {
          const int cnt = std::min(C, run_end - p);
          const int local_off = p - base_pos;
          kernels::launch_wide_resid_read_rmsnorm_f32(
              pp.d_streams + static_cast<std::size_t>(local_off) * num_res * H,
              spine_.wide_readout_logit(), spine_.final_norm(), pp.d_x0,
              cnt, H, num_res, c.norm_eps, compute_stream_);
          mtp_kv_only(token_ids + (p - (base_pos - sup_off)) + 1, pp.d_x0, cnt, false);
        }
      }
    }

    // Final token hidden state + optional logits/argmax on the very last super-batch!
    if (is_last_super) {
      kernels::launch_wide_resid_read_rmsnorm_f32(
          pp.d_streams + static_cast<std::size_t>(M - 1) * num_res * H,
          spine_.wide_readout_logit(), spine_.final_norm(), d_last_h_,
          1, H, num_res, c.norm_eps, compute_stream_);
      if (host_last_logits != nullptr || host_last_argmax != nullptr) {
        launch_linear_weight_f32(spine_.lm_head(), d_last_h_, d_logits_, 1, compute_stream_);
        if (host_last_logits != nullptr) {
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              host_last_logits, d_logits_,
              static_cast<std::size_t>(c.vocab_size) * sizeof(float),
              cudaMemcpyDeviceToHost, compute_stream_));
        }
        if (host_last_argmax != nullptr) {
          kernels::launch_argmax_f32(d_logits_, d_argmax_id_, c.vocab_size, compute_stream_);
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              h_argmax_id_, d_argmax_id_, sizeof(std::int32_t),
              cudaMemcpyDeviceToHost, compute_stream_));
        }
      }
    }
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    if (is_last_super && host_last_argmax != nullptr) {
      *host_last_argmax = *h_argmax_id_;
    }
    seq_len_ += M;
  }
}

void NemoChonkRuntime::prefill(
    const std::vector<std::int32_t>& prompt_ids, float* host_last_logits) {
  if (prompt_ids.empty()) return;
  const int N = static_cast<int>(prompt_ids.size());
  const bool prime_mtp = (opts_.spec_mtp && spine_.mtp().loaded);
  if (opts_.fast_prefill && N >= 16 && !has_active_steering_) {
    prefill_super(prompt_ids.data(), N, host_last_logits, nullptr, prime_mtp);
    return;
  }
  ensure_kv_capacity(static_cast<std::size_t>(seq_len_) + prompt_ids.size());
  const int H = manifest_.config.dim;
  int pos = 0;
  while (pos < N) {
    const int tb = std::min(kMaxBatch, N - pos);
    const bool is_last_batch = (pos + tb == N);
    forward_batch_tokens(
        prompt_ids.data() + pos, tb,
        is_last_batch ? host_last_logits : nullptr,
        nullptr, false, true);
    if (prime_mtp) {
      const int mtp_n = std::min(tb, N - 1 - pos);
      if (mtp_n > 0) {
        mtp_kv_only(prompt_ids.data() + pos + 1, d_final_h_, mtp_n, false);
      }
      if (is_last_batch) {
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_last_h_, d_final_h_ + static_cast<std::size_t>(tb - 1) * H,
            static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      }
    }
    pos += tb;
  }
}

DecisionBatchResult NemoChonkRuntime::score_decision_batch(
    const std::vector<std::int32_t>& prefix_tokens,
    const std::vector<DecisionQuestionTokens>& questions,
    bool reuse_prefix,
    const std::function<bool(int, int)>& on_progress) {
  DecisionBatchResult res;
  res.prefix_tokens = static_cast<int>(prefix_tokens.size());
  res.questions.resize(questions.size());
  if (prefix_tokens.empty()) {
    throw std::invalid_argument("score_decision_batch: prefix_tokens must be non-empty");
  }
  std::size_t max_suffix = 0;
  for (const auto& q : questions) {
    max_suffix = std::max(max_suffix, q.suffix_tokens.size());
  }
  if (prefix_tokens.size() + max_suffix > opts_.max_ctx) {
    throw std::invalid_argument("score_decision_batch: prompt exceeds max_ctx");
  }

  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const int P = static_cast<int>(prefix_tokens.size());
  const bool prime_mtp = (opts_.spec_mtp && spine_.mtp().loaded);

  auto score_logits = [&](const float* logits_ptr, const DecisionQuestionTokens& q) {
    DecisionQuestionResult qr;
    qr.suffix_tokens = static_cast<int>(q.suffix_tokens.size());
    float max_all = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) {
      if (logits_ptr[v] > max_all) max_all = logits_ptr[v];
    }
    double sum_all = 0.0;
    for (int v = 0; v < V; ++v) {
      sum_all += std::exp(static_cast<double>(logits_ptr[v] - max_all));
    }
    qr.full_logsumexp = static_cast<double>(max_all) + std::log(std::max(sum_all, 1e-300));

    qr.option_logits.reserve(q.option_token_ids.size());
    for (const auto& ids : q.option_token_ids) {
      if (ids.empty()) {
        qr.option_logits.push_back(-std::numeric_limits<float>::infinity());
        continue;
      }
      if (ids.size() == 1) {
        const std::int32_t tid = ids[0];
        qr.option_logits.push_back(
            (tid >= 0 && tid < V) ? logits_ptr[tid] : -std::numeric_limits<float>::infinity());
        continue;
      }
      float m = -std::numeric_limits<float>::infinity();
      for (std::int32_t tid : ids) {
        if (tid >= 0 && tid < V && logits_ptr[tid] > m) m = logits_ptr[tid];
      }
      if (!std::isfinite(m)) {
        qr.option_logits.push_back(-std::numeric_limits<float>::infinity());
        continue;
      }
      double s = 0.0;
      for (std::int32_t tid : ids) {
        if (tid >= 0 && tid < V) s += std::exp(static_cast<double>(logits_ptr[tid] - m));
      }
      qr.option_logits.push_back(
          static_cast<float>(static_cast<double>(m) + std::log(std::max(s, 1e-300))));
    }
    return qr;
  };

  const auto tp0 = std::chrono::steady_clock::now();
  if (!reuse_prefix) {
    res.reused_prefix_tokens = 0;
    res.prefix_ms = 0.0;
    const auto tq0 = std::chrono::steady_clock::now();
    std::vector<float> q_logits(static_cast<std::size_t>(V));
    std::vector<std::int32_t> full;
    for (std::size_t qi = 0; qi < questions.size(); ++qi) {
      const auto& q = questions[qi];
      full.clear();
      full.reserve(prefix_tokens.size() + q.suffix_tokens.size());
      full.insert(full.end(), prefix_tokens.begin(), prefix_tokens.end());
      full.insert(full.end(), q.suffix_tokens.begin(), q.suffix_tokens.end());
      reset_state();
      ensure_kv_capacity(full.size());
      const int F = static_cast<int>(full.size());
      int fpos = 0;
      while (fpos < F) {
        const int tb = std::min(kMaxBatch, F - fpos);
        const bool is_last = (fpos + tb == F);
        forward_batch_tokens(
            full.data() + fpos, tb, is_last ? q_logits.data() : nullptr, nullptr, false, true);
        fpos += tb;
        if (on_progress && !on_progress(fpos, F)) {
          res.cancelled = true;
          return res;
        }
      }
      res.questions[qi] = score_logits(q_logits.data(), q);
    }
    const auto tq1 = std::chrono::steady_clock::now();
    res.questions_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count();
    return res;
  }

  const bool exact_hit =
      prefix_snap_valid_ && seq_len_ == P &&
      prefix_snap_tokens_ == prefix_tokens &&
      static_cast<int>(prefix_snap_logits_.size()) == V &&
      (!prime_mtp || prefix_snap_mtp_primed_);

  if (exact_hit) {
    ensure_kv_capacity(static_cast<std::size_t>(P) + max_suffix);
    res.reused_prefix_tokens = P;
  } else {
    reset_state();
    ensure_kv_capacity(static_cast<std::size_t>(P) + max_suffix);
    prefix_snap_logits_.resize(static_cast<std::size_t>(V));
    if (opts_.fast_prefill && P >= 16 && !has_active_steering_ && !on_progress) {
      prefill_super(prefix_tokens.data(), P, prefix_snap_logits_.data(), nullptr, prime_mtp);
    } else {
      int pos = 0;
      while (pos < P) {
        const int tb = std::min(kMaxBatch, P - pos);
        const bool is_last = (pos + tb == P);
        forward_batch_tokens(
            prefix_tokens.data() + pos, tb,
            is_last ? prefix_snap_logits_.data() : nullptr, nullptr, false, true);
        if (prime_mtp) {
          const int mtp_n = std::min(tb, P - 1 - pos);
          if (mtp_n > 0) mtp_kv_only(prefix_tokens.data() + pos + 1, d_final_h_, mtp_n, false);
          if (is_last) {
            LECHATON_CUDA_CHECK(cudaMemcpyAsync(
                d_last_h_, d_final_h_ + static_cast<std::size_t>(tb - 1) * H,
                static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
          }
        }
        pos += tb;
        if (on_progress && !on_progress(pos, P)) {
          res.cancelled = true;
          return res;
        }
      }
    }
    save_decision_prefix_snap();
    prefix_snap_tokens_ = prefix_tokens;
    prefix_snap_valid_ = true;
    prefix_snap_mtp_primed_ = prime_mtp;
    res.reused_prefix_tokens = 0;
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefix_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  const auto tq0 = std::chrono::steady_clock::now();
  std::vector<float> q_logits(static_cast<std::size_t>(V));
  bool dirty_state = false;
  for (std::size_t qi = 0; qi < questions.size(); ++qi) {
    const auto& q = questions[qi];
    if (q.suffix_tokens.empty()) {
      res.questions[qi] = score_logits(prefix_snap_logits_.data(), q);
      continue;
    }
    if (dirty_state) {
      restore_decision_prefix_snap();
      seq_len_ = P;
      dirty_state = false;
    }
    const int S = static_cast<int>(q.suffix_tokens.size());
    int spos = 0;
    while (spos < S) {
      const int tb = std::min(kMaxBatch, S - spos);
      const bool is_last = (spos + tb == S);
      forward_batch_tokens(
          q.suffix_tokens.data() + spos, tb, is_last ? q_logits.data() : nullptr, nullptr, false, true);
      spos += tb;
      dirty_state = true;
      if (on_progress && !on_progress(P + spos, P + S)) {
        restore_decision_prefix_snap();
        seq_len_ = P;
        res.cancelled = true;
        return res;
      }
    }
    res.questions[qi] = score_logits(q_logits.data(), q);
  }

  if (dirty_state) {
    restore_decision_prefix_snap();
    seq_len_ = P;
  }
  const auto tq1 = std::chrono::steady_clock::now();
  res.questions_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count();
  return res;
}

PeakDecodeResult NemoChonkRuntime::decode_patchscope(
    const std::vector<std::int32_t>& prefix_ids,
    std::int32_t placeholder_id,
    const std::vector<std::int32_t>& suffix_ids,
    const std::vector<float>& residual_vec,
    int inject_block,
    int max_new_tokens,
    float patch_scale,
    float patch_blend,
    std::int32_t eos_id,
    std::int32_t newline_id,
    std::int32_t think_open_id) {
  PeakDecodeResult res{};
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const int nb = static_cast<int>(spine_.blocks().size());
  if (static_cast<int>(residual_vec.size()) != H || prefix_ids.empty() || max_new_tokens <= 0) {
    return res;
  }

  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  if (!d_patch_vec_) {
    LECHATON_CUDA_CHECK(cudaMalloc(&d_patch_vec_, static_cast<std::size_t>(H) * sizeof(float)));
  }

  std::vector<float> unit_v(static_cast<std::size_t>(H), 0.0f);
  double sq = 0.0;
  for (int i = 0; i < H; ++i) {
    const float v = std::isfinite(residual_vec[static_cast<std::size_t>(i)])
                        ? residual_vec[static_cast<std::size_t>(i)]
                        : 0.0f;
    unit_v[static_cast<std::size_t>(i)] = v;
    sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float rms = std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + 1e-8f);
  const float inv_rms = 1.0f / rms;
  for (int i = 0; i < H; ++i) unit_v[static_cast<std::size_t>(i)] *= inv_rms;
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      d_patch_vec_, unit_v.data(), static_cast<std::size_t>(H) * sizeof(float),
      cudaMemcpyHostToDevice, compute_stream_));

  struct ProbeGuard {
    bool& steer;
    bool& sup_tap;
    bool prev_steer;
    bool prev_tap;
    ProbeGuard(bool& s, bool& t) : steer(s), sup_tap(t), prev_steer(s), prev_tap(t) {
      steer = false;
      sup_tap = true;
    }
    ~ProbeGuard() {
      steer = prev_steer;
      sup_tap = prev_tap;
    }
  } guard(has_active_steering_, suppress_taps_);

  const int P = static_cast<int>(prefix_ids.size());
  const int S = static_cast<int>(suffix_ids.size());
  const std::size_t total_needed =
      static_cast<std::size_t>(P + 1 + S + max_new_tokens + 4);

  const auto tp0 = std::chrono::steady_clock::now();
  const bool exact_hit =
      prefix_snap_valid_ && seq_len_ == P && prefix_snap_tokens_ == prefix_ids;
  if (exact_hit) {
    ensure_kv_capacity(total_needed);
    res.reused_prefix = true;
  } else {
    reset_state();
    ensure_kv_capacity(total_needed);
    int pos = 0;
    while (pos < P) {
      const int tb = std::min(kMaxBatch, P - pos);
      forward_batch_tokens(prefix_ids.data() + pos, tb, nullptr, nullptr, false, true);
      pos += tb;
    }
    save_decision_prefix_snap();
    prefix_snap_tokens_ = prefix_ids;
    prefix_snap_logits_.clear();
    prefix_snap_valid_ = true;
    prefix_snap_mtp_primed_ = false;
    res.reused_prefix = false;
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  const auto td0 = std::chrono::steady_clock::now();
  ResidualPatch patch{};
  patch.block_idx = std::clamp(inject_block, -1, nb - 1);
  patch.tok_slot = 0;
  patch.d_unit_vec = d_patch_vec_;
  patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
  patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);

  const bool ban_think = (think_open_id >= 0 && think_open_id < V);
  std::vector<float> logits(ban_think ? static_cast<std::size_t>(V) : 0);
  auto pick_greedy = [&](std::int32_t gpu_argmax) -> std::int32_t {
    if (!ban_think) return gpu_argmax;
    logits[static_cast<std::size_t>(think_open_id)] = -1e30f;
    int best = 0;
    float best_v = logits[0];
    for (int v = 1; v < V; ++v) {
      if (logits[static_cast<std::size_t>(v)] > best_v) {
        best_v = logits[static_cast<std::size_t>(v)];
        best = v;
      }
    }
    return best;
  };

  std::int32_t next_tok = eos_id;
  forward_batch_tokens(
      &placeholder_id, 1,
      (S == 0 && ban_think) ? logits.data() : nullptr,
      (S == 0 && !ban_think) ? &next_tok : nullptr,
      false, true, -1, false, nullptr, &patch);
  if (S == 0 && ban_think) next_tok = pick_greedy(next_tok);

  int spos = 0;
  while (spos < S) {
    const int tb = std::min(kMaxBatch, S - spos);
    const bool is_last = (spos + tb == S);
    forward_batch_tokens(
        suffix_ids.data() + spos, tb,
        (is_last && ban_think) ? logits.data() : nullptr,
        (is_last && !ban_think) ? &next_tok : nullptr,
        false, true);
    spos += tb;
  }
  if (S > 0 && ban_think) next_tok = pick_greedy(next_tok);

  res.token_ids.reserve(static_cast<std::size_t>(max_new_tokens));
  for (int step = 0; step < max_new_tokens; ++step) {
    if (next_tok == eos_id || (newline_id >= 0 && next_tok == newline_id && !res.token_ids.empty())) {
      break;
    }
    res.token_ids.push_back(next_tok);
    if (step + 1 >= max_new_tokens) break;
    std::int32_t arg = eos_id;
    forward_batch_tokens(
        &next_tok, 1,
        ban_think ? logits.data() : nullptr,
        ban_think ? nullptr : &arg,
        false, true);
    next_tok = pick_greedy(arg);
  }

  restore_decision_prefix_snap();
  seq_len_ = P;
  const auto td1 = std::chrono::steady_clock::now();
  res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  return res;
}

std::vector<std::int32_t> NemoChonkRuntime::generate(
    const std::vector<std::int32_t>& prompt_ids,
    int max_new_tokens,
    const kernels::SamplingParams& sampling,
    std::int32_t eos_id,
    const std::function<bool(std::int32_t)>& on_token,
    GenerateStats* out_stats,
    const std::function<void(int, int)>& on_prefill,
    const BranchSteerOptions* branch_steer) {
  if (prompt_ids.empty() || max_new_tokens <= 0) return {};
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));

  struct BranchSteerGuard {
    NemoChonkRuntime* rt = nullptr;
    const BranchSteerOptions* opts = nullptr;
    bool prev_suppress = false;
    ~BranchSteerGuard() {
      if (rt) {
        rt->suppress_taps_ = prev_suppress;
        if (opts) rt->set_steering(opts->base_specs);
      }
    }
  } branch_guard{branch_steer ? this : nullptr, branch_steer, suppress_taps_};

  const bool suppress_prefill_taps = (branch_steer != nullptr && branch_steer->suppress_prefill_taps);
  if (branch_steer != nullptr) {
    set_steering(branch_steer->base_specs);
  }

  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const bool greedy = (sampling.temperature <= 0.0f);
  const bool ban_think_open =
      (sampling.max_think_tokens == 0 && sampling.think_open_id >= 0 && sampling.think_open_id < V);
  const bool use_gpu_argmax = greedy && !ban_think_open && lexotomy_biases_.empty();
  const bool can_zero_hist_gdp =
      (d_gdp_commit_descs_ != nullptr) &&
      (c.gdp.n_v_heads == 24 && c.gdp.qk_head_dim == 128 && c.gdp.v_head_dim == 64 &&
       c.gdp.num_householder == 3 && c.gdp.conv_kernel_size == 4);
  const bool have_fast_mtp =
      opts_.spec_mtp && spine_.mtp().loaded && mtp_proxy_ready_ &&
      cache_->mtp_pinned_count() > 0;
  const bool use_spec =
      opts_.spec_mtp && opts_.mtp_steps > 0 && max_new_tokens > 1 && can_zero_hist_gdp &&
      (have_fast_mtp || spine_.mtp().loaded);

  std::vector<float> logits(
      use_gpu_argmax ? 0 : static_cast<std::size_t>(use_spec ? kMaxBatch : 1) * static_cast<std::size_t>(V));
  std::mt19937_64 rng(sampling.seed);

  auto mask_logits_if_needed = [&](float* row) {
    if (ban_think_open) row[sampling.think_open_id] = -1e30f;
    apply_lexotomy_host(row, V);
  };

  // Check if a hot decision/auto-think prefix snapshot matches `prompt_ids[0..P-1]`
  int start_pos = 0;
  const int N = static_cast<int>(prompt_ids.size());
  const int P_snap = static_cast<int>(prefix_snap_tokens_.size());
  const bool reuse_hot_prefix =
      (branch_steer == nullptr) &&
      prefix_snap_valid_ && P_snap > 0 && P_snap <= N && seq_len_ == P_snap &&
      std::equal(prefix_snap_tokens_.begin(), prefix_snap_tokens_.end(), prompt_ids.begin()) &&
      (!use_spec || prefix_snap_mtp_primed_);
  if (reuse_hot_prefix) {
    prefix_snap_valid_ = false;
    prefix_snap_mtp_primed_ = false;
    start_pos = P_snap;
    ensure_kv_capacity(prompt_ids.size());
  } else {
    reset_state();
    ensure_kv_capacity(prompt_ids.size());
  }
  cache_->reset_stats();

  bool in_thinking = sampling.start_in_thinking;
  int think_tokens = 0;
  auto update_think = [&](std::int32_t tid) {
    if (tid == sampling.think_open_id) {
      in_thinking = true;
    } else if (tid == sampling.think_close_id) {
      in_thinking = false;
    } else if (in_thinking) {
      ++think_tokens;
    }
  };
  auto emit_tap_slot = [&](int slot, TapPhase phase, std::int32_t tok_id, int pos,
                           std::uint16_t spec_acc, std::uint16_t spec_w) {
    if (suppress_taps_ || !taps_have_listener()) return;
    const auto& cs = cache_->stats();
    const double tot = std::max<double>(1.0, static_cast<double>(cs.total_requests));
    const float l1_pct = static_cast<float>(100.0 * cs.l1_hits / tot);
    const __nv_bfloat16* ptr =
        d_tap_buf_ + static_cast<std::size_t>(slot) * tap_blocks_.size() * static_cast<std::size_t>(H);
    taps_emit_device(
        ptr, compute_stream_, phase, tok_id, pos, spec_acc, spec_w,
        pack_tap_meta(sampling.temperature, in_thinking, l1_pct));
  };

  const bool live_taps_on = (!suppress_prefill_taps && !suppress_taps_ && taps_have_listener());
  if (live_taps_on) {
    taps_emit_tokens(TapPhase::Prefill, 0, prompt_ids);
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::int32_t first_tok = 0;
  int last_tb = 1;
  {
    if (start_pos == N) {
      if (on_prefill) on_prefill(N, N);
      if (use_gpu_argmax) {
        int best = 0;
        float best_v = prefix_snap_logits_[0];
        for (int v = 1; v < V; ++v) {
          if (prefix_snap_logits_[static_cast<std::size_t>(v)] > best_v) {
            best_v = prefix_snap_logits_[static_cast<std::size_t>(v)];
            best = v;
          }
        }
        first_tok = best;
      } else {
        std::copy(prefix_snap_logits_.begin(), prefix_snap_logits_.end(), logits.begin());
        mask_logits_if_needed(logits.data());
        first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
      }
    } else {
      if (use_spec && start_pos > 0) {
        mtp_kv_only(prompt_ids.data() + start_pos, d_last_h_, 1, false);
      }
      const int rem_p = N - start_pos;
      const bool can_fast_pp =
          opts_.fast_prefill && rem_p >= 16 && !has_active_steering_ &&
          branch_steer == nullptr && !live_taps_on;
      if (can_fast_pp) {
        prefill_super(
            prompt_ids.data() + start_pos, rem_p,
            use_gpu_argmax ? nullptr : logits.data(),
            use_gpu_argmax ? &first_tok : nullptr,
            use_spec, on_prefill);
        if (!use_gpu_argmax) {
          mask_logits_if_needed(logits.data());
          first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
      } else if (branch_steer != nullptr) {
        suppress_taps_ = suppress_prefill_taps;
        int pos = start_pos;
        const int pre_end = std::max(start_pos, N - 1);
        while (pos < pre_end) {
          const int tb = std::min(kMaxBatch, pre_end - pos);
          forward_batch_tokens(prompt_ids.data() + pos, tb, nullptr, nullptr, false, true);
          if (use_spec) {
            const int mtp_n = std::min(tb, N - 1 - pos);
            if (mtp_n > 0) mtp_kv_only(prompt_ids.data() + pos + 1, d_final_h_, mtp_n, false);
          }
          pos += tb;
          if (on_prefill) on_prefill(pos, N);
        }
        suppress_taps_ = false;
        set_steering(branch_steer->branch_specs);
        last_tb = 1;
        forward_batch_tokens(
            prompt_ids.data() + (N - 1), 1,
            use_gpu_argmax ? nullptr : logits.data(),
            use_gpu_argmax ? &first_tok : nullptr,
            false, true);
        if (use_spec) {
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              d_last_h_, d_final_h_,
              static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        }
        if (on_prefill) on_prefill(N, N);
        if (!use_gpu_argmax) {
          mask_logits_if_needed(logits.data());
          first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
        if (branch_steer->impulse_only) {
          set_steering(branch_steer->base_specs);
        }
      } else {
        int pos = start_pos;
        while (pos < N) {
          const int tb = std::min(kMaxBatch, N - pos);
          last_tb = tb;
          const bool is_last_batch = (pos + tb == N);
          forward_batch_tokens(
              prompt_ids.data() + pos, tb,
              (!use_gpu_argmax && is_last_batch) ? logits.data() : nullptr,
              (use_gpu_argmax && is_last_batch) ? &first_tok : nullptr,
              false, true);
          if (!suppress_taps_ && taps_have_listener()) {
            emit_tap_slot(tb - 1, TapPhase::Prefill,
                          prompt_ids[static_cast<std::size_t>(pos + tb - 1)],
                          pos + tb - 1, 0, 0);
          }
          if (use_spec) {
            const int mtp_n = std::min(tb, N - 1 - pos);
            if (mtp_n > 0) mtp_kv_only(prompt_ids.data() + pos + 1, d_final_h_, mtp_n, false);
            if (is_last_batch) {
              LECHATON_CUDA_CHECK(cudaMemcpyAsync(
                  d_last_h_, d_final_h_ + static_cast<std::size_t>(tb - 1) * H,
                  static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
              LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            }
          }
          pos += tb;
          if (on_prefill) on_prefill(pos, N);
        }
        if (!use_gpu_argmax) {
          mask_logits_if_needed(logits.data());
          first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();

  std::vector<std::int32_t> generated;
  generated.reserve(static_cast<std::size_t>(max_new_tokens));

  int mtp_drafted = 0;
  int mtp_accepted = 0;
  int look_drafted = 0;
  int look_accepted = 0;
  int spec_cycles = 0;

  generated.push_back(first_tok);
  update_think(first_tok);
  if (!suppress_taps_ && taps_have_listener()) {
    const std::int32_t one[1] = {first_tok};
    taps_emit_tokens(TapPhase::Decode, seq_len_, one);
    emit_tap_slot(last_tb - 1, TapPhase::Decode, first_tok, seq_len_, 0, 1);
    if (!use_gpu_argmax && !logits.empty()) {
      taps_emit_logits_from_host(TapPhase::Decode, first_tok, seq_len_, logits.data(), V,
                                 sampling.temperature, in_thinking);
    }
  }
  bool stop = (on_token && !on_token(first_tok)) || (first_tok == eos_id);
  std::int32_t tok_cur = first_tok;

  if (!use_spec) {
    while (!stop && static_cast<int>(generated.size()) < max_new_tokens) {
      const int cur_pos = seq_len_;
      if (sampling.max_think_tokens > 0 && in_thinking && think_tokens >= sampling.max_think_tokens &&
          sampling.think_close_id >= 0) {
        forward_batch_tokens(&tok_cur, 1, nullptr, nullptr, false, false);
        tok_cur = sampling.think_close_id;
      } else if (use_gpu_argmax) {
        forward_batch_tokens(&tok_cur, 1, nullptr, &tok_cur, false, false);
        has_last_token_logprob_ = false;
      } else {
        forward_batch_tokens(&tok_cur, 1, logits.data(), nullptr, false, false);
        mask_logits_if_needed(logits.data());
        const auto sr = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng);
        tok_cur = sr.token_id;
        last_token_logprob_ = (sr.prob > 1e-12f) ? std::log(sr.prob) : -20.0f;
        has_last_token_logprob_ = true;
      }
      generated.push_back(tok_cur);
      update_think(tok_cur);
      if (!suppress_taps_ && taps_have_listener()) {
        const std::int32_t one[1] = {tok_cur};
        taps_emit_tokens(TapPhase::Decode, cur_pos + 1, one);
        emit_tap_slot(0, TapPhase::Decode, tok_cur, cur_pos + 1, 0, 1);
        if (!use_gpu_argmax && !logits.empty()) {
          taps_emit_logits_from_host(TapPhase::Decode, tok_cur, cur_pos + 1, logits.data(), V,
                                     sampling.temperature, in_thinking);
        }
      }
      if ((on_token && !on_token(tok_cur)) || tok_cur == eos_id) break;
    }
  } else {
    // ── FAST PARTIAL-MTP + SUFFIXDRAFTER + ADAPTIVE SPEC2 LOSSLESS SPECULATIVE LOOP ──────────
    spec2_.cfg.max_t = std::clamp(opts_.mtp_steps + 1, 2, kMaxBatch);
    spec2_.cfg.mtp_max_depth = std::clamp(opts_.mtp_steps, 1, kMaxBatch - 1);
    spec2_.cfg.use_mtp = have_fast_mtp || spine_.mtp().loaded;
    spec2_.begin(prompt_ids, first_tok);
    if (have_fast_mtp) {
      mtp_begin_request(prompt_ids.data(), N);
      mtp_note_tokens(&first_tok, 1);
    }

    std::vector<std::int32_t> chain;
    std::vector<float> probs;

    while (!stop && static_cast<int>(generated.size()) < max_new_tokens) {
      if (sampling.max_think_tokens > 0 && in_thinking && think_tokens >= sampling.max_think_tokens &&
          sampling.think_close_id >= 0) {
        const int cur_pos = seq_len_;
        if (mtp_anchor_ready_) {
          mtp_anchor_ready_ = false;
        } else {
          mtp_kv_only(&tok_cur, d_last_h_, 1, false);
        }
        forward_batch_tokens(&tok_cur, 1, nullptr, nullptr, false, false);
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_last_h_, d_final_h_, static_cast<std::size_t>(H) * sizeof(float),
            cudaMemcpyDeviceToDevice, compute_stream_));
        LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

        tok_cur = sampling.think_close_id;
        generated.push_back(tok_cur);
        update_think(tok_cur);
        spec2_.commit_tokens({tok_cur});
        if (have_fast_mtp) mtp_note_tokens(&tok_cur, 1);
        if (!suppress_taps_ && taps_have_listener()) {
          const std::int32_t one[1] = {tok_cur};
          taps_emit_tokens(TapPhase::Decode, cur_pos + 1, one);
          emit_tap_slot(0, TapPhase::Decode, tok_cur, cur_pos + 1, 0, 1);
        }
        if ((on_token && !on_token(tok_cur)) || tok_cur == eos_id) break;
        continue;
      }

      const int rem_toks = max_new_tokens - static_cast<int>(generated.size());
      const int ctx_room = static_cast<int>(opts_.max_ctx) - seq_len_ - 1;
      const int budget = std::min(rem_toks, ctx_room + 1);
      if (budget <= 1) {
        const int cur_pos = seq_len_;
        if (use_gpu_argmax) {
          forward_batch_tokens(&tok_cur, 1, nullptr, &tok_cur, false, false);
        } else {
          forward_batch_tokens(&tok_cur, 1, logits.data(), nullptr, false, false);
          mask_logits_if_needed(logits.data());
          tok_cur = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
        generated.push_back(tok_cur);
        update_think(tok_cur);
        if (!suppress_taps_ && taps_have_listener()) {
          const std::int32_t one[1] = {tok_cur};
          taps_emit_tokens(TapPhase::Decode, cur_pos + 1, one);
          emit_tap_slot(0, TapPhase::Decode, tok_cur, cur_pos + 1, 0, 1);
        }
        if (on_token) on_token(tok_cur);
        break;
      }

      ++spec_cycles;
      ++spec2_.cycles;
      ++spec2_.tick;
      chain.clear();
      probs.clear();

      int src = 0;  // 0=plain, 1=look, 2=mtp
      int look_bin_idx = 0;
      spec2_.last_mtp_len = 0;
      bool mtp_cell_done = false;

      const bool calibrating = (spec2_.cn[1] < 2 && spec2_.cycles <= 3);
      Spec2Policy::LookCandidate c_look;
      if (!calibrating) {
        c_look = spec2_.propose_lookup(budget);
      }

      const bool look_strong =
          c_look.valid &&
          (!have_fast_mtp ||
           (c_look.match_len >= 6 && static_cast<int>(c_look.toks.size()) >= 3 &&
            c_look.rate >= spec2_.plain_rate() * 1.45) ||
           (c_look.match_len >= 8 && static_cast<int>(c_look.toks.size()) >= 4));

      if (look_strong) {
        chain = c_look.toks;
        src = 1;
        look_bin_idx = c_look.bin;
      } else if (have_fast_mtp && !calibrating) {
        ++spec2_.since_mtp;
        if (spec2_.mtp_rate_ratio >= spec2_.cfg.mtp_gate ||
            spec2_.since_mtp >= spec2_.cfg.mtp_probe_every) {
          spec2_.since_mtp = 0;
          const auto td0 = std::chrono::steady_clock::now();
          kernels::MtpProxyResult pr1;
          if (mtp_anchor_ready_) {
            pr1 = mtp_draft_step(nullptr, mtp_pos_ - 1, /*step_kind=*/1);
            mtp_anchor_ready_ = false;
          } else {
            const int p0 = mtp_pos_;
            pr1 = mtp_draft_step(&tok_cur, p0, /*step_kind=*/0);
            mtp_pos_ = p0 + 1;
          }
          mtp_cell_done = true;

          std::vector<std::int32_t> ch{pr1.tok};
          std::vector<float> pr{pr1.prob};
          const int max_d = std::max(
              1, std::min({spec2_.cfg.mtp_max_depth, spec2_.cfg.max_t - 1, budget - 1, 6}));
          double run_cur = spec2_.mp_q(0, Spec2Policy::prob_bin(pr1.prob));
          double E_cur = 1.0 + run_cur;

          for (int d = 1; d < max_d; ++d) {
            if (ch.back() == eos_id || pr.back() < spec2_.cfg.dcut) break;
            const double spent_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0)
                    .count();
            if (!spec2_.should_chain_next_mtp(d, E_cur, run_cur, spent_ms)) break;
            const auto ts = std::chrono::steady_clock::now();
            const std::int32_t prev_tok = ch.back();
            const auto pr_next = mtp_draft_step(&prev_tok, mtp_pos_ + (d - 1), d + 1);
            const double step_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts)
                    .count();
            spec2_.mtp_step_ms = 0.8 * spec2_.mtp_step_ms + 0.2 * step_ms;
            ch.push_back(pr_next.tok);
            pr.push_back(pr_next.prob);
            run_cur *= spec2_.mp_q(d, Spec2Policy::prob_bin(pr_next.prob));
            E_cur += run_cur;
          }

          const double draft_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0)
                  .count();
          spec2_.mtp_draft_ms = 0.8 * spec2_.mtp_draft_ms + 0.2 * draft_ms;
          const int mtp_len = static_cast<int>(ch.size());

          // Free SuffixDrafter tail extension if a confident MTP chain re-enters prompt/history!
          if (spec2_.cfg.use_look && mtp_len >= 2 &&
              mtp_len < std::min(spec2_.cfg.max_t - 1, budget - 1) && ch.back() != eos_id) {
            double joint = 1.0;
            for (int i = 0; i < mtp_len; ++i) {
              joint *= spec2_.mp_q(i, Spec2Policy::prob_bin(pr[static_cast<std::size_t>(i)]));
            }
            if (joint >= 0.45) {
              std::int32_t ext[8];
              int ext_L = 0;
              const int room = std::min(spec2_.cfg.max_t - 1, budget - 1) - mtp_len;
              const int ext_n = spec2_.look.propose_after(spec2_.H, ch.data(), mtp_len, room, ext, ext_L);
              if (ext_n > 0 && ext_L >= 5) {
                const int lb = Spec2Policy::look_bin(ext_L);
                const float q_ext = static_cast<float>(
                    Spec2Policy::bin_q(spec2_.lb[lb], Spec2Policy::look_prior(lb), 4.0));
                for (int j = 0; j < ext_n; ++j) {
                  ch.push_back(ext[j]);
                  pr.push_back(q_ext);
                }
              }
            }
          }

          double best_rate = 0.0;
          const int k_best = spec2_.select_mtp_k(ch, pr, mtp_len, draft_ms, best_rate);
          if (c_look.valid && c_look.rate > best_rate &&
              c_look.rate > spec2_.plain_rate() * (1.0 + spec2_.cfg.margin)) {
            chain = c_look.toks;
            src = 1;
            look_bin_idx = c_look.bin;
          } else if (k_best > 0) {
            chain.assign(ch.begin(), ch.begin() + k_best);
            src = 2;
            spec2_.last_mtp_len = std::min(k_best, mtp_len);
          }
        }
      } else if (!have_fast_mtp && spine_.mtp().loaded && !calibrating) {
        // Fallback single-step MTP when Hot-K pinning / proxy head is inactive
        std::int32_t d0 = 0;
        run_mtp_batch_fallback(&tok_cur, d_last_h_, 1, mtp_pos_, d_mtp_out_, &d0, true);
        ++mtp_pos_;
        mtp_pos_lo_ = std::max(mtp_pos_lo_, mtp_pos_ - mtp_w_);
        mtp_cell_done = true;
        chain.push_back(d0);
        src = 2;
        spec2_.last_mtp_len = 1;
        spec2_.last_b[0] = 3;
      } else if (c_look.valid) {
        chain = c_look.toks;
        src = 1;
        look_bin_idx = c_look.bin;
      }

      // Keep MTP K/V ring synchronized even if MTP didn't draft on this cycle!
      if (spine_.mtp().loaded && !mtp_cell_done) {
        if (mtp_anchor_ready_) {
          mtp_anchor_ready_ = false;
        } else {
          mtp_kv_only(&tok_cur, d_last_h_, 1, false);
        }
      }

      if (static_cast<int>(chain.size()) > budget - 1) {
        chain.resize(static_cast<std::size_t>(std::max(0, budget - 1)));
      }
      const int K = static_cast<int>(chain.size());
      const int TB = K + 1;
      const int base_pos = seq_len_;
      ensure_kv_capacity(static_cast<std::size_t>(base_pos + TB));

      std::int32_t verify_in[kMaxBatch];
      verify_in[0] = tok_cur;
      for (int k = 0; k < K; ++k) verify_in[k + 1] = chain[static_cast<std::size_t>(k)];

      // Target verification forward: read-only GDP verify when K > 0 (zero-history!)
      const auto tv0 = std::chrono::steady_clock::now();
      std::int32_t verify_argmax[kMaxBatch]{};
      forward_batch_tokens(
          verify_in, TB,
          use_gpu_argmax ? nullptr : logits.data(),
          use_gpu_argmax ? verify_argmax : nullptr,
          /*verify_ro_gdp=*/(K > 0),
          /*last_token_logits_only=*/false);

      // Lossless verification (bit-exact greedy OR point-mass rejection sampling for T > 0!)
      std::vector<std::int32_t> accepted;
      if (use_gpu_argmax) {
        accepted.reserve(static_cast<std::size_t>(TB));
        bool all_ok = true;
        for (int k = 0; k < K; ++k) {
          if (verify_argmax[k] == chain[static_cast<std::size_t>(k)]) {
            accepted.push_back(chain[static_cast<std::size_t>(k)]);
          } else {
            accepted.push_back(verify_argmax[k]);
            all_ok = false;
            break;
          }
        }
        if (all_ok) accepted.push_back(verify_argmax[K]);
      } else {
        if (ban_think_open || !lexotomy_biases_.empty()) {
          for (int t = 0; t < TB; ++t) {
            mask_logits_if_needed(logits.data() + static_cast<std::size_t>(t) * V);
          }
        }
        accepted = kernels::verify_speculative_lossless_f32(
            chain.data(), nullptr, logits.data(), K, V, sampling, rng);
      }

      const int m = static_cast<int>(accepted.size());  // in [1 .. K+1]
      int keep_m = 0;
      std::vector<std::int32_t> committed;
      committed.reserve(static_cast<std::size_t>(m));
      for (int i = 0; i < m; ++i) {
        const std::int32_t emitted = accepted[static_cast<std::size_t>(i)];
        generated.push_back(emitted);
        committed.push_back(emitted);
        update_think(emitted);
        ++keep_m;
        if (!suppress_taps_ && taps_have_listener()) {
          const std::int32_t one[1] = {emitted};
          taps_emit_tokens(TapPhase::Decode, base_pos + i + 1, one);
          emit_tap_slot(i, TapPhase::Decode, emitted, base_pos + i + 1,
                        static_cast<std::uint16_t>(m - 1), static_cast<std::uint16_t>(TB));
        }
        if ((on_token && !on_token(emitted)) || emitted == eos_id ||
            static_cast<int>(generated.size()) >= max_new_tokens) {
          stop = true;
          break;
        }
        if (sampling.max_think_tokens > 0 && in_thinking && think_tokens >= sampling.max_think_tokens &&
            sampling.think_close_id >= 0) {
          break;
        }
      }

      // Single-launch multi-layer commit for all 32 GDP layers (ONLY when K > 0!)
      if (K > 0) {
        commit_gdp_verified(keep_m);
      }
      seq_len_ = base_pos + keep_m;

      const double verify_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
      const int n_acc = std::max(0, keep_m - 1);
      spec2_.record_cycle(src, look_bin_idx, K, n_acc, keep_m, verify_ms);
      if (src == 1) {
        look_drafted += K;
        look_accepted += n_acc;
      } else if (src == 2) {
        mtp_drafted += K;
        mtp_accepted += n_acc;
      }
      spec2_.commit_tokens(committed);
      if (have_fast_mtp && !committed.empty()) {
        mtp_note_tokens(committed.data(), static_cast<int>(committed.size()));
      }
      if (stop) break;

      tok_cur = committed.back();
      // Copy target hidden state of last accepted row -> d_last_h_, and batch K/V catch-up
      // with anchor reuse so the next Pass 1 skips W_e/W_h/wk/wv completely!
      if (spine_.mtp().loaded) {
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_last_h_, d_final_h_ + static_cast<std::size_t>(n_acc) * H,
            static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        if (n_acc > 0 && !stop && static_cast<int>(generated.size()) < max_new_tokens) {
          mtp_kv_only(committed.data(), d_final_h_, keep_m, /*save_last_anchor=*/have_fast_mtp);
        } else {
          mtp_anchor_ready_ = false;
        }
      }
    }
  }

  const auto t2 = std::chrono::steady_clock::now();
  if (!suppress_taps_ && taps_have_listener()) {
    taps_emit_idle(seq_len_);
  }

  if (out_stats) {
    out_stats->prompt_tokens = static_cast<int>(prompt_ids.size());
    out_stats->generated_tokens = static_cast<int>(generated.size());
    out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_stats->decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out_stats->mtp_drafted = mtp_drafted;
    out_stats->mtp_accepted = mtp_accepted;
    out_stats->look_drafted = look_drafted;
    out_stats->look_accepted = look_accepted;
    out_stats->spec_cycles = spec_cycles;
    out_stats->cache_stats = cache_->stats();
  }
  return generated;
}

bool NemoChonkRuntime::taps_have_listener() const noexcept {
  if (ext_tap_sink_) {
    return ext_tap_sink_.has_listener ? ext_tap_sink_.has_listener() : true;
  }
  return tap_streamer_ && tap_streamer_->has_listener();
}

void NemoChonkRuntime::taps_emit_device(const void* taps_dev, cudaStream_t producer_stream,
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

void NemoChonkRuntime::taps_emit_tokens(TapPhase phase, std::int32_t pos,
                                        std::span<const std::int32_t> tokens) noexcept {
  if (ext_tap_sink_) {
    if (ext_tap_sink_.emit_tokens) ext_tap_sink_.emit_tokens(phase, pos, tokens);
    return;
  }
  if (tap_streamer_) tap_streamer_->emit_tokens(phase, pos, tokens);
}

void NemoChonkRuntime::taps_emit_logits_from_host(TapPhase phase, std::int32_t token_id,
                                                  std::int32_t pos, const float* logits,
                                                  int vocab_size, float eff_temp,
                                                  bool in_thinking) noexcept {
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

void NemoChonkRuntime::taps_emit_idle(std::int32_t pos) noexcept {
  if (ext_tap_sink_) {
    if (ext_tap_sink_.emit_idle) ext_tap_sink_.emit_idle(pos);
    return;
  }
  if (tap_streamer_) tap_streamer_->emit_idle(pos);
}

void NemoChonkRuntime::set_lexotomy(const std::vector<std::int32_t>& token_ids,
                                    const std::vector<float>& biases) {
  lexotomy_biases_.clear();
  const std::size_t n = std::min(token_ids.size(), biases.size());
  lexotomy_biases_.reserve(n);
  const int V = manifest_.config.vocab_size;
  for (std::size_t i = 0; i < n; ++i) {
    if (token_ids[i] >= 0 && token_ids[i] < V && std::isfinite(biases[i]) && biases[i] != 0.0f) {
      lexotomy_biases_.emplace_back(token_ids[i], biases[i]);
    }
  }
}

void NemoChonkRuntime::apply_lexotomy_host(float* logits_row, int vocab_size) const noexcept {
  if (!logits_row || lexotomy_biases_.empty()) return;
  for (const auto& [tid, bias] : lexotomy_biases_) {
    if (tid >= 0 && tid < vocab_size) {
      logits_row[tid] += bias;
    }
  }
}

double NemoChonkRuntime::eval_nll(const std::vector<std::int32_t>& tokens) {
  const int N = static_cast<int>(tokens.size());
  if (N < 2) return 0.0;
  const int V = manifest_.config.vocab_size;

  struct TapGuard {
    bool& sup;
    bool prev;
    explicit TapGuard(bool& s) : sup(s), prev(s) { sup = true; }
    ~TapGuard() { sup = prev; }
  } guard(suppress_taps_);

  reset_state();
  ensure_kv_capacity(static_cast<std::size_t>(N));

  std::vector<float> logits(static_cast<std::size_t>(kMaxBatch) * V);
  double total_nll = 0.0;
  const int n_pred = N - 1;
  for (int pos = 0; pos < n_pred; pos += kMaxBatch) {
    const int tb = std::min(kMaxBatch, n_pred - pos);
    forward_batch_tokens(tokens.data() + pos, tb, logits.data(), nullptr,
                         /*verify_ro_gdp=*/false, /*last_token_logits_only=*/false);
    for (int i = 0; i < tb; ++i) {
      const std::int32_t target = tokens[static_cast<std::size_t>(pos + i + 1)];
      if (target < 0 || target >= V) continue;
      const float* row = logits.data() + static_cast<std::size_t>(i) * V;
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

std::vector<float> NemoChonkRuntime::project_residuals_to_logits(const float* h_f32, int n_vecs,
                                                                 bool apply_final_norm) {
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  if (!h_f32 || n_vecs <= 0) return {};

  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  std::vector<float> out(static_cast<std::size_t>(n_vecs) * V, 0.0f);
  for (int off = 0; off < n_vecs; off += kMaxBatch) {
    const int tb = std::min(kMaxBatch, n_vecs - off);
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_embed_, h_f32 + static_cast<std::size_t>(off) * H,
        static_cast<std::size_t>(tb) * H * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
    const float* head_in = d_embed_;
    if (apply_final_norm) {
      kernels::launch_rmsnorm_f32(d_embed_, spine_.final_norm(), d_final_h_,
                                  tb, H, c.norm_eps, compute_stream_);
      head_in = d_final_h_;
    }
    launch_linear_weight_f32(spine_.lm_head(), head_in, d_logits_, tb, compute_stream_);
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        out.data() + static_cast<std::size_t>(off) * V, d_logits_,
        static_cast<std::size_t>(tb) * V * sizeof(float),
        cudaMemcpyDeviceToHost, compute_stream_));
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  return out;
}

void NemoChonkRuntime::extract_perturbed_block(
    const std::vector<std::int32_t>& tokens,
    int inject_after_block, int dst_block, int tok_pos,
    const std::vector<float>& delta_vec, float eps,
    bool capture_dst_all_pos, bool capture_last_logits,
    std::vector<float>* out_dst_all_f32,
    std::vector<float>* out_logits_f32) {
  if (tokens.empty()) return;
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const int nb = static_cast<int>(spine_.blocks().size());
  const int T = static_cast<int>(tokens.size());

  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const bool use_patch = (!delta_vec.empty() && static_cast<int>(delta_vec.size()) == H &&
                          tok_pos >= 0 && tok_pos < T && eps != 0.0f);
  if (use_patch) {
    if (!d_patch_vec_) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_patch_vec_, static_cast<std::size_t>(H) * sizeof(float)));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_patch_vec_, delta_vec.data(), static_cast<std::size_t>(H) * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
  }

  struct TapGuard {
    bool& sup;
    bool prev;
    explicit TapGuard(bool& s) : sup(s), prev(s) { sup = true; }
    ~TapGuard() { sup = prev; }
  } guard(suppress_taps_);

  const int clamped_dst = std::clamp(dst_block, 0, nb - 1);
  std::vector<int> cap_blocks = {clamped_dst};

  struct TrajBufGuard {
    __nv_bfloat16* ptr = nullptr;
    ~TrajBufGuard() {
      if (ptr) cudaFree(ptr);
    }
  } traj_guard;

  const std::size_t traj_elems = static_cast<std::size_t>(T) * H;
  if (capture_dst_all_pos) {
    LECHATON_CUDA_CHECK(cudaMalloc(&traj_guard.ptr, traj_elems * sizeof(__nv_bfloat16)));
  }

  std::vector<float> logits_buf(capture_last_logits ? static_cast<std::size_t>(V) : 0);

  reset_state();
  ensure_kv_capacity(static_cast<std::size_t>(T));
  for (int pos = 0; pos < T; pos += kMaxBatch) {
    const int tb = std::min(kMaxBatch, T - pos);
    const bool is_last = (pos + tb == T);

    BatchTapCapture cap{};
    const BatchTapCapture* cap_ptr = nullptr;
    if (capture_dst_all_pos) {
      cap.blocks = &cap_blocks;
      cap.readout = TapReadoutMode::Final;
      cap.stop_after_block = capture_last_logits ? -1 : clamped_dst;
      cap.traj_buf = traj_guard.ptr;
      cap.traj_base_pos = pos;
      cap.traj_total_tokens = T;
      cap_ptr = &cap;
    }

    ResidualPatch p{};
    const ResidualPatch* pp = nullptr;
    if (use_patch && tok_pos >= pos && tok_pos < pos + tb) {
      p.block_idx = std::clamp(inject_after_block, -1, nb - 1);
      p.tok_slot = tok_pos - pos;
      p.d_unit_vec = d_patch_vec_;
      p.scale = eps;
      p.blend = 1.0f;
      p.additive = true;
      pp = &p;
    }

    forward_batch_tokens(
        tokens.data() + pos, tb,
        (capture_last_logits && is_last) ? logits_buf.data() : nullptr,
        nullptr, /*verify_ro_gdp=*/false, /*last_token_logits_only=*/true,
        /*capture_extract_block=*/-1, /*capture_extract_all_taps=*/false,
        cap_ptr, pp);
  }

  if (capture_dst_all_pos && out_dst_all_f32) {
    std::vector<std::uint16_t> host_bf16(traj_elems, 0);
    LECHATON_CUDA_CHECK(cudaMemcpy(
        host_bf16.data(), traj_guard.ptr, traj_elems * sizeof(std::uint16_t),
        cudaMemcpyDeviceToHost));
    out_dst_all_f32->resize(traj_elems);
    for (std::size_t i = 0; i < traj_elems; ++i) {
      const std::uint32_t u = static_cast<std::uint32_t>(host_bf16[i]) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(float));
      (*out_dst_all_f32)[i] = f;
    }
  }
  if (capture_last_logits && out_logits_f32) {
    *out_logits_f32 = std::move(logits_buf);
  }
  reset_state();
}

}  // namespace lechaton
