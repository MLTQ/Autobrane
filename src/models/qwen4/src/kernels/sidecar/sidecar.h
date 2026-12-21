#pragma once

// Multi-GPU Split-Attention QSA Sidecar for Qwunner (primary GPU primary + sidecar GPU / sm_75+ sidecar).
//
// Hosts ALL QSA KV caches (BF16 / K8V8 / K8V4) + block indexer states 100% on the secondary GPU,
// leaving 0 bytes of QSA KV cache on the primary GPU and unlocking 256K-1M context windows over
// consumer PCIe (no P2P required).
//
// Decode bridge: single-kernel zero-copy PCIe .sys-scope atomic doorbell — 100% CUDA-graph safe!

#include "kernels/qsa/qsa.h"
#include "qwunner/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwunner::kernels::sidecar {

// Picks the highest-compute-capability GPU as primary (e.g. primary GPU sm_89) and returns its device id.
int select_primary_device();

// Picks the best secondary GPU != primary_dev, or returns -1 if none exists.
int find_sidecar_device(int primary_dev);

struct SidecarLayerNorms {
  const float* idx_q_norm = nullptr;  // primary-GPU FP32 [idx_dim] (copied to sidecar on init)
  const float* idx_k_norm = nullptr;  // primary-GPU FP32 [idx_dim]
  int anchor_layer = -1;              // pass-0 sidecar layer index for LoopDelta-2 on K4V4 (-1 => anchor)
};

class QsaSidecar {
 public:
  QsaSidecar(int primary_dev, int sidecar_dev, int num_qsa_layers, int max_ctx, int max_chunk,
             model::KvFormat kv_fmt, const QsaGeom& geom,
             const std::vector<SidecarLayerNorms>& layer_norms, cudaStream_t primary_stream,
             const QsaIndexerOpts& idx_opts = {});
  ~QsaSidecar();

  QsaSidecar(const QsaSidecar&) = delete;
  QsaSidecar& operator=(const QsaSidecar&) = delete;

  int primary_device() const noexcept;
  int sidecar_device() const noexcept;
  std::size_t sidecar_vram_bytes() const noexcept;

  // CUDA-graph capturable T=1..8 decode/verify step for QSA layer `qsa_idx` via zero-copy PCIe doorbell.
  // Reads q [T, q_heads, D], k [T, kv_heads, D], v from qkv [T, qkv_rows] (plus gate if gated),
  // optional idx_qk [T, idx_rows], and device pos [T]; writes out [T, q_heads * D] on primary GPU.
  void decode_step(int qsa_idx, const __nv_bfloat16* q, const __nv_bfloat16* k,
                   const __nv_bfloat16* qkv, const __nv_bfloat16* idx_qk,
                   const std::int32_t* pos_dev, int T, __nv_bfloat16* out,
                   cudaStream_t primary_stream);

  // Synchronous prefill chunk (T >= 1) for QSA layer `qsa_idx` on the sidecar GPU.
  void prefill_step(int qsa_idx, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* qkv, const __nv_bfloat16* idx_qk,
                    const std::int32_t* pos_dev, int T, int pos0, __nv_bfloat16* out,
                    cudaStream_t primary_stream);

  // Prefix-cache DMA helpers (call only while sidecar worker is idle / primary stream synced).
  int num_layers() const noexcept;
  std::size_t kv_slice_bytes_all(int tok_start, int tok_count) const noexcept;
  void copy_kv_slice_all(int tok_start, int tok_count, void* host_buf, bool to_host);
  std::size_t ephemeral_bytes_all() const noexcept;
  void copy_ephemeral_all(void* host_buf, bool to_host);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwunner::kernels::sidecar
