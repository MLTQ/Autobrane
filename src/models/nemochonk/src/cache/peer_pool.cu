#include "cache/peer_pool.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

#include "cache/io_uring_store.h"
#include "core/lechaton_cuda_check.h"
#include "kernels/moe/moe.h"

namespace lechaton {

namespace {

constexpr int kPeerMaxT = 8;
constexpr int kPeerMaxTopk = 10;

struct alignas(128) PeerMailbox {
  std::uint32_t in_flag;
  std::uint32_t pad0[31];
  std::uint32_t out_flag;
  std::uint32_t pad1[31];
  int ids[kPeerMaxT * kPeerMaxTopk];
  float wts[kPeerMaxT * kPeerMaxTopk];
  float lat[kPeerMaxT * 768];
  float partial[kPeerMaxT * kPeerMaxTopk * 768];
};

__device__ __forceinline__ std::uint32_t peer_ld_acq(const std::uint32_t* p) {
  std::uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence_system();
#else
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ void peer_st_rel(std::uint32_t* p, std::uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

// Primary GPU: publish ids, weights, and latent into pinned mapped mailbox, then signal `in_flag`.
__global__ void __launch_bounds__(256) k_peer_send(
    PeerMailbox* mb,
    const std::uint32_t* seq,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    const float* __restrict__ lat,
    int TB, int topk) {
  const int n_pairs = TB * topk;
  const int n_lat = TB * 768;
  volatile int* mi = mb->ids;
  volatile float* mw = mb->wts;
  volatile float* ml = mb->lat;
  for (int i = static_cast<int>(threadIdx.x); i < n_pairs; i += 256) {
    mi[i] = ids[i];
    mw[i] = wts[i];
  }
  for (int i = static_cast<int>(threadIdx.x); i < n_lat; i += 256) {
    ml[i] = lat[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    peer_st_rel(&mb->in_flag, *seq + 1u);
  }
}

// Peer GPU: wait for `in_flag`, copy ids, weights, and latent into peer VRAM.
__global__ void __launch_bounds__(256) k_peer_recv(
    PeerMailbox* mb,
    const std::uint32_t* seq,
    int* __restrict__ ids,
    float* __restrict__ wts,
    float* __restrict__ lat,
    int TB, int topk) {
  if (threadIdx.x == 0) {
    const std::uint32_t want = *seq + 1u;
    while (peer_ld_acq(&mb->in_flag) < want) {}
    __threadfence_system();
  }
  __syncthreads();
  const int n_pairs = TB * topk;
  const int n_lat = TB * 768;
  const volatile int* mi = mb->ids;
  const volatile float* mw = mb->wts;
  const volatile float* ml = mb->lat;
  for (int i = static_cast<int>(threadIdx.x); i < n_pairs; i += 256) {
    ids[i] = mi[i];
    wts[i] = mw[i];
  }
  for (int i = static_cast<int>(threadIdx.x); i < n_lat; i += 256) {
    lat[i] = ml[i];
  }
}

// Peer GPU: publish ONLY peer-owned partial rows into mailbox, signal `out_flag`, bump peer seq.
__global__ void __launch_bounds__(256) k_peer_store(
    PeerMailbox* mb,
    std::uint32_t* seq,
    const void* const* __restrict__ peer_ptrs_layer,
    const int* __restrict__ ids,
    const float* __restrict__ partial,
    int TB, int topk) {
  const int n_pairs = TB * topk;
  volatile float* mp = mb->partial;
  for (int p = 0; p < n_pairs; ++p) {
    const int e = ids[p];
    if (e < 0 || e >= 512 || peer_ptrs_layer[e] == nullptr) continue;
    for (int j = static_cast<int>(threadIdx.x); j < 768; j += 256) {
      mp[static_cast<std::size_t>(p) * 768 + j] = partial[static_cast<std::size_t>(p) * 768 + j];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const std::uint32_t w = *seq + 1u;
    peer_st_rel(&mb->out_flag, w);
    *seq = w;
  }
}

// Primary GPU: wait for `out_flag`, copy peer-owned rows into `d_exp_partial`, bump primary seq.
__global__ void __launch_bounds__(256) k_peer_merge_partial(
    PeerMailbox* mb,
    std::uint32_t* seq,
    const std::uint8_t* __restrict__ own_mask_layer,
    const int* __restrict__ ids,
    float* __restrict__ exp_partial,
    int TB, int topk) {
  if (threadIdx.x == 0) {
    const std::uint32_t want = *seq + 1u;
    while (peer_ld_acq(&mb->out_flag) < want) {}
    __threadfence_system();
  }
  __syncthreads();
  const int n_pairs = TB * topk;
  const volatile float* mp = mb->partial;
  for (int p = 0; p < n_pairs; ++p) {
    const int e = ids[p];
    if (e < 0 || e >= 512 || own_mask_layer[e] == 0u) continue;
    for (int j = static_cast<int>(threadIdx.x); j < 768; j += 256) {
      exp_partial[static_cast<std::size_t>(p) * 768 + j] =
          mp[static_cast<std::size_t>(p) * 768 + j];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *seq = *seq + 1u;
  }
}

constexpr std::size_t align_up_256(std::size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

}  // namespace

PeerExpertPool::~PeerExpertPool() { release(); }

void PeerExpertPool::release() {
  if (!active_) return;
  if (peer_dev_ >= 0) {
    cudaSetDevice(peer_dev_);
    if (peer_stream_) {
      cudaStreamSynchronize(peer_stream_);
      cudaStreamDestroy(peer_stream_);
      peer_stream_ = nullptr;
    }
    auto cf = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    cf(d_peer_slab_);
    cf(d_peer_ptrs_);
    cf(d_peer_ids_);
    cf(d_peer_wts_);
    cf(d_peer_lat_);
    cf(d_peer_act_);
    cf(d_peer_partial_);
    cf(d_peer_seq_);
  }
  cudaSetDevice(primary_dev_);
  if (d_own_mask_) {
    cudaFree(d_own_mask_);
    d_own_mask_ = nullptr;
  }
  if (d_prim_seq_) {
    cudaFree(d_prim_seq_);
    d_prim_seq_ = nullptr;
  }
  if (h_mailbox_) {
    cudaFreeHost(h_mailbox_);
    h_mailbox_ = nullptr;
  }
  active_ = false;
  loaded_experts_ = 0;
  slab_bytes_ = 0;
}

int PeerExpertPool::init(const CheckpointManifest& manifest,
                         Mxfp4ExpertCache& cache,
                         int primary_dev,
                         int peer_dev,
                         std::size_t max_peer_bytes,
                         std::size_t peer_headroom_bytes) {
  release();
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || peer_dev < 0 || peer_dev >= ndev ||
      peer_dev == primary_dev) {
    cudaGetLastError();
    return 0;
  }
  if (!manifest.weights_present_on_disk || manifest.experts.empty()) return 0;

  primary_dev_ = primary_dev;
  peer_dev_ = peer_dev;
  n_moe_layers_ = manifest.config.num_moe_layers;
  n_experts_per_layer_ = manifest.config.moe.num_experts;
  expert_bytes_ = manifest.config.moe.expert_mxfp4_bytes();
  slab_stride_ = align_up_256(expert_bytes_);
  if (n_moe_layers_ <= 0 || n_experts_per_layer_ <= 0 || expert_bytes_ == 0) return 0;

  // Probe free VRAM on peer GPU after initializing its CUDA context
  LECHATON_CUDA_CHECK(cudaSetDevice(peer_dev_));
  LECHATON_CUDA_CHECK(cudaFree(0));
  std::size_t free_b = 0, total_b = 0;
  LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  // Reserve headroom + ~20 MiB peer scratch
  const std::size_t reserve = peer_headroom_bytes + (32ULL << 20);
  if (free_b <= reserve + slab_stride_) {
    LECHATON_CUDA_CHECK(cudaSetDevice(primary_dev_));
    return 0;
  }
  std::size_t budget = free_b - reserve;
  if (max_peer_bytes > 0) budget = std::min(budget, max_peer_bytes);

  const std::size_t total_main_experts =
      static_cast<std::size_t>(n_moe_layers_) * static_cast<std::size_t>(n_experts_per_layer_);
  const std::size_t cap = std::min(total_main_experts, budget / slab_stride_);
  if (cap == 0) {
    LECHATON_CUDA_CHECK(cudaSetDevice(primary_dev_));
    return 0;
  }

  // Allocate peer workspace + slab
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&peer_stream_, cudaStreamNonBlocking));
  slab_bytes_ = cap * slab_stride_;
  if (cudaMalloc(&d_peer_slab_, slab_bytes_) != cudaSuccess) {
    cudaGetLastError();
    cudaStreamDestroy(peer_stream_);
    peer_stream_ = nullptr;
    LECHATON_CUDA_CHECK(cudaSetDevice(primary_dev_));
    return 0;
  }
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_ptrs_, total_main_experts * sizeof(void*)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_ids_, kPeerMaxT * kPeerMaxTopk * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_wts_, kPeerMaxT * kPeerMaxTopk * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_lat_, kPeerMaxT * 768ULL * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_act_, kPeerMaxT * kPeerMaxTopk * 4096ULL * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_partial_, kPeerMaxT * kPeerMaxTopk * 768ULL * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_peer_seq_, sizeof(std::uint32_t)));
  LECHATON_CUDA_CHECK(cudaMemset(d_peer_seq_, 0, sizeof(std::uint32_t)));

  // Allocate primary side ownership mask + sequence counter + mapped pinned mailbox
  LECHATON_CUDA_CHECK(cudaSetDevice(primary_dev_));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_own_mask_, total_main_experts));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_prim_seq_, sizeof(std::uint32_t)));
  LECHATON_CUDA_CHECK(cudaMemset(d_prim_seq_, 0, sizeof(std::uint32_t)));
  LECHATON_CUDA_CHECK(cudaHostAlloc(
      &h_mailbox_, sizeof(PeerMailbox), cudaHostAllocPortable | cudaHostAllocMapped));
  std::memset(h_mailbox_, 0, sizeof(PeerMailbox));

  // Distribute peer capacity evenly across all 28 MoE layers (weighted slightly toward early layers
  // via `cache.layer_slot_weight`)!
  std::vector<double> lw(static_cast<std::size_t>(n_moe_layers_), 1.0);
  double wsum = 0.0;
  for (int l = 0; l < n_moe_layers_; ++l) {
    lw[static_cast<std::size_t>(l)] = static_cast<double>(cache.layer_slot_weight(l));
    wsum += lw[static_cast<std::size_t>(l)];
  }
  std::vector<int> per_layer(static_cast<std::size_t>(n_moe_layers_), 0);
  std::size_t assigned = 0;
  for (int l = 0; l < n_moe_layers_; ++l) {
    const int n = std::min(
        n_experts_per_layer_,
        static_cast<int>(static_cast<double>(cap) * lw[static_cast<std::size_t>(l)] / wsum));
    per_layer[static_cast<std::size_t>(l)] = n;
    assigned += static_cast<std::size_t>(n);
  }
  for (int l = 0; l < n_moe_layers_ && assigned < cap; ++l) {
    if (per_layer[static_cast<std::size_t>(l)] < n_experts_per_layer_) {
      ++per_layer[static_cast<std::size_t>(l)];
      ++assigned;
    }
  }

  // Stream chosen experts from disk into peer VRAM in parallel 16-expert batches
  std::vector<std::pair<int, int>> chosen;
  chosen.reserve(assigned);
  for (int l = 0; l < n_moe_layers_; ++l) {
    for (int e = 0; e < per_layer[static_cast<std::size_t>(l)]; ++e) {
      chosen.emplace_back(l, e);
    }
  }

  IoUringStore reader(32, /*use_o_direct=*/true, /*num_threads=*/6);
  reader.open_files(manifest.backing_files);

  constexpr std::size_t kChunk = 16;
  const std::size_t l2_stride = cache.l2_stride();
  const std::size_t tmp_bytes = kChunk * l2_stride;
  void* tmp_raw = nullptr;
  if (::posix_memalign(&tmp_raw, 4096, tmp_bytes) != 0 || !tmp_raw) {
    release();
    return 0;
  }
  auto* tmp_buf = static_cast<std::uint8_t*>(tmp_raw);

  std::vector<void*> h_peer_ptrs(total_main_experts, nullptr);
  std::vector<std::uint8_t> h_own_mask(total_main_experts, 0u);

  LECHATON_CUDA_CHECK(cudaSetDevice(peer_dev_));
  for (std::size_t off = 0; off < chosen.size(); off += kChunk) {
    const std::size_t cnt = std::min(kChunk, chosen.size() - off);
    std::vector<DirectReadRequest> dreqs;
    std::vector<ReadRequest> preqs;
    std::vector<const void*> srcs(cnt, nullptr);

    for (std::size_t j = 0; j < cnt; ++j) {
      const int l = chosen[off + j].first;
      const int e = chosen[off + j].second;
      const ExpertDiskEntry& ent = manifest.expert(l, e);
      const std::size_t lead =
          ent.is_contiguous ? static_cast<std::size_t>(ent.byte_offset & 4095ULL) : 0ULL;
      std::uint8_t* slot_buf = tmp_buf + j * l2_stride;
      if (ent.is_contiguous) {
        DirectReadRequest dr;
        dr.file_id = ent.file_id;
        dr.byte_offset = ent.byte_offset;
        dr.byte_size = ent.byte_size;
        dr.dst_4k_base = slot_buf;
        dreqs.push_back(dr);
      } else {
        std::size_t cur = 0;
        for (int p = 0; p < 4; ++p) {
          ReadRequest rr;
          rr.file_id = ent.piece_file_id[p];
          rr.offset = ent.piece_offset[p];
          rr.length = ent.piece_size[p];
          rr.dst = slot_buf + cur;
          preqs.push_back(rr);
          cur += rr.length;
        }
      }
      srcs[j] = slot_buf + lead;
    }

    if (!dreqs.empty()) reader.read_batch_direct(dreqs);
    if (!preqs.empty()) reader.read_batch(preqs);

    for (std::size_t j = 0; j < cnt; ++j) {
      const int l = chosen[off + j].first;
      const int e = chosen[off + j].second;
      const std::size_t key =
          static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts_per_layer_) +
          static_cast<std::size_t>(e);
      void* dst = d_peer_slab_ + (off + j) * slab_stride_;
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst, srcs[j], expert_bytes_, cudaMemcpyHostToDevice, peer_stream_));
      h_peer_ptrs[key] = dst;
      h_own_mask[key] = 1u;
      cache.register_remote_l1_expert(l, e, dst);
    }
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(peer_stream_));
  }
  std::free(tmp_raw);

  LECHATON_CUDA_CHECK(cudaMemcpy(
      d_peer_ptrs_, h_peer_ptrs.data(), total_main_experts * sizeof(void*), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaSetDevice(primary_dev_));
  LECHATON_CUDA_CHECK(cudaMemcpy(
      d_own_mask_, h_own_mask.data(), total_main_experts, cudaMemcpyHostToDevice));

  loaded_experts_ = static_cast<int>(chosen.size());
  active_ = true;
  std::cerr << "[lechaton] Peer L1B GPU " << peer_dev_ << " initialized: "
            << loaded_experts_ << " MXFP4 experts ("
            << (static_cast<double>(slab_bytes_) / (1024.0 * 1024.0 * 1024.0))
            << " GiB VRAM, pinned spin-mailbox active)\n";
  return loaded_experts_;
}

void PeerExpertPool::dispatch_layer(int moe_layer_idx,
                                    int TB,
                                    int topk,
                                    const int* d_topk_ids_primary,
                                    const float* d_topk_weights_primary,
                                    const float* d_latent_primary,
                                    float clamp_scale,
                                    cudaStream_t primary_stream) {
  if (!active_ || TB <= 0 || TB > kPeerMaxT || topk <= 0 || topk > kPeerMaxTopk ||
      moe_layer_idx < 0 || moe_layer_idx >= n_moe_layers_) {
    return;
  }
  PeerMailbox* mb0 = nullptr;
  LECHATON_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mb0), h_mailbox_, 0));
  k_peer_send<<<1, 256, 0, primary_stream>>>(
      mb0, d_prim_seq_, d_topk_ids_primary, d_topk_weights_primary, d_latent_primary, TB, topk);

  // Enqueue peer-side receive -> dp4a MXFP4 -> store asynchronously on peer_stream_!
  LECHATON_CUDA_CHECK(cudaSetDevice(peer_dev_));
  PeerMailbox* mb1 = nullptr;
  LECHATON_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mb1), h_mailbox_, 0));
  k_peer_recv<<<1, 256, 0, peer_stream_>>>(
      mb1, d_peer_seq_, d_peer_ids_, d_peer_wts_, d_peer_lat_, TB, topk);

  const void* const* peer_layer_ptrs =
      const_cast<const void* const*>(d_peer_ptrs_) +
      static_cast<std::size_t>(moe_layer_idx) * static_cast<std::size_t>(n_experts_per_layer_);
  kernels::launch_moe_mxfp4_table_dp4a_f32(
      peer_layer_ptrs, d_peer_ids_, d_peer_wts_, d_peer_lat_, d_peer_act_, d_peer_partial_,
      TB, topk, clamp_scale, peer_stream_, /*use_x16=*/true);

  k_peer_store<<<1, 256, 0, peer_stream_>>>(
      mb1, d_peer_seq_, peer_layer_ptrs, d_peer_ids_, d_peer_partial_, TB, topk);
  LECHATON_CUDA_CHECK(cudaSetDevice(primary_dev_));
}

void PeerExpertPool::finish_layer(int moe_layer_idx,
                                  int TB,
                                  int topk,
                                  const int* d_topk_ids_primary,
                                  float* d_exp_partial_primary,
                                  cudaStream_t primary_stream) {
  if (!active_ || TB <= 0 || TB > kPeerMaxT || topk <= 0 || topk > kPeerMaxTopk ||
      moe_layer_idx < 0 || moe_layer_idx >= n_moe_layers_) {
    return;
  }
  PeerMailbox* mb0 = nullptr;
  LECHATON_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mb0), h_mailbox_, 0));
  const std::uint8_t* own_layer =
      d_own_mask_ +
      static_cast<std::size_t>(moe_layer_idx) * static_cast<std::size_t>(n_experts_per_layer_);
  k_peer_merge_partial<<<1, 256, 0, primary_stream>>>(
      mb0, d_prim_seq_, own_layer, d_topk_ids_primary, d_exp_partial_primary, TB, topk);
}

}  // namespace lechaton
