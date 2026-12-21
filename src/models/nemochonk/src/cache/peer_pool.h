#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cache/expert_cache.h"
#include "lechaton/config.h"

namespace lechaton {

// Two-GPU Shortcut-MoE Peer Expert Pool (L1B, e.g. sidecar GPU alongside primary GPU).
// Adapted from Strata v0.2.36 `ncx_peer.cu` (MIT) for stock contiguous MXFP4 experts:
//
// - Hosts a disjoint subset of routed MXFP4 experts permanently in the peer GPU's VRAM.
// - Registers owned experts into `Mxfp4ExpertCache` so the primary GPU never copies them from L2/L3.
// - During Shortcut MoE (`TB <= 8` decode / speculative verify):
//     1. Primary GPU writes `[TB * topk]` router IDs + `[TB, 768]` latent (~3-24 KiB) to a
//        pinned mapped host-RAM spin-mailbox (`ld.acquire.sys` / `st.release.sys` — works across
//        sm_89 + sm_75 with NO NVLink / P2P required!).
//     2. Peer GPU immediately executes all peer-owned MXFP4 experts via `dp4a` IN PARALLEL with
//        the primary GPU's GDP/DSA mixer, shared expert, and L1A/L2 experts!
//     3. Primary GPU merges ONLY the peer-owned partial outputs into `d_exp_partial [TB * topk, 768]`
//        right before `launch_moe_reduce_latent_f32`, producing bit-identical combination order!
class PeerExpertPool {
 public:
  PeerExpertPool() = default;
  ~PeerExpertPool();

  PeerExpertPool(const PeerExpertPool&) = delete;
  PeerExpertPool& operator=(const PeerExpertPool&) = delete;

  // Initialize peer GPU pool, preload up to `max_peer_bytes` (auto-clamped to free peer VRAM
  // minus `peer_headroom_bytes`) of stock MXFP4 experts across main MoE layers, and register
  // them with `cache` so L1A/L2 stay strictly disjoint.
  // Returns number of experts loaded onto the peer GPU (0 if unavailable or insufficient VRAM).
  int init(const CheckpointManifest& manifest,
           Mxfp4ExpertCache& cache,
           int primary_dev,
           int peer_dev,
           std::size_t max_peer_bytes = 0,
           std::size_t peer_headroom_bytes = 640ULL << 20);

  bool active() const noexcept { return active_; }
  int peer_device() const noexcept { return peer_dev_; }
  int loaded_experts() const noexcept { return loaded_experts_; }
  std::size_t peer_vram_bytes() const noexcept { return slab_bytes_; }

  // Phase 1 (called right after shortcut routing + down_proj on primary GPU, BEFORE mixer!):
  // Sends `[TB * topk]` IDs + `[TB, 768]` latent to peer and kicks off peer dp4a MXFP4 kernels.
  void dispatch_layer(int moe_layer_idx,
                      int TB,
                      int topk,
                      const int* d_topk_ids_primary,
                      const float* d_topk_weights_primary,
                      const float* d_latent_primary,
                      float clamp_scale,
                      cudaStream_t primary_stream);

  // Phase 2 (called on primary GPU right before `launch_moe_reduce_latent_f32`):
  // Waits for peer rows in the pinned mailbox and writes peer-owned slots into `d_exp_partial`.
  void finish_layer(int moe_layer_idx,
                    int TB,
                    int topk,
                    const int* d_topk_ids_primary,
                    float* d_exp_partial_primary,
                    cudaStream_t primary_stream);

 private:
  void release();

  bool active_ = false;
  int primary_dev_ = 0;
  int peer_dev_ = -1;
  int n_moe_layers_ = 0;
  int n_experts_per_layer_ = 512;
  int loaded_experts_ = 0;
  std::size_t expert_bytes_ = 0;
  std::size_t slab_stride_ = 0;
  std::size_t slab_bytes_ = 0;

  // Peer GPU allocations
  cudaStream_t peer_stream_ = nullptr;
  std::uint8_t* d_peer_slab_ = nullptr;
  void** d_peer_ptrs_ = nullptr;        // [n_moe_layers * 512] on peer GPU
  int* d_peer_ids_ = nullptr;           // [8 * 10]
  float* d_peer_wts_ = nullptr;         // [8 * 10]
  float* d_peer_lat_ = nullptr;         // [8 * 768]
  float* d_peer_act_ = nullptr;         // [8 * 10 * 4096]
  float* d_peer_partial_ = nullptr;     // [8 * 10 * 768]
  std::uint32_t* d_peer_seq_ = nullptr; // [1]

  // Primary GPU allocations
  std::uint8_t* d_own_mask_ = nullptr;  // [n_moe_layers * 512] on primary GPU (1 = peer owns)
  std::uint32_t* d_prim_seq_ = nullptr; // [1]

  // Shared mapped pinned host-RAM spin-mailbox (visible to both primary and peer GPUs!)
  void* h_mailbox_ = nullptr;
};

}  // namespace lechaton
