// Split-Attention Multi-GPU Sidecar (primary GPU primary + sidecar GPU / sm_75+ KV coprocessor).
//
// Hosts all 8 full-attention KV caches (in TQ4 = 8.25 KiB/tok or LoopDelta-TQ = 6.375 KiB/tok) on a
// secondary GPU, freeing 100% of full-attention KV VRAM on the primary GPU and enabling 512K-1,000,000+
// token context windows even alongside desktop VRAM usage.
//
// Decode bridge:
//   Uses a single-kernel zero-copy PCIe atomic doorbell (no cudaLaunchHostFunc, 100% compatible with
//   CUDA Graphs and cudaGraphCondTypeSwitch speculative decoding!). Per full visit, ships only tiny
//   rotated Q / rel / new K,V (~21 KiB at M=1) through mapped pinned RAM to a dedicated sidecar worker
//   thread pinned to the secondary GPU, runs FlashAttention locally in secondary VRAM (~376 GB/s), and
//   returns only the 12 KiB inverse-rotated output O.
//
// Prefill bridge:
//   Streams chunk K/V/Q/rel16/sink to the secondary GPU, quantizes K/V directly into secondary VRAM
//   (TQ4 or closed-loop LD2 against the pass-0 anchor), and runs Turing/Ada WMMA FP16->FP32 FlashAttention.
#pragma once

#include "kernels/common/tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ingine::kernels::sidecar {

// Ensures the active CUDA device is the highest-compute-capability GPU (e.g. primary GPU sm_89) when
// running with multiple GPUs, regardless of CUDA_DEVICE_ORDER. Returns the chosen primary device id.
int select_primary_device();

struct DecodeArgs {
  const float* proj = nullptr;       // [M, 8664] FP32 on primary GPU
  int M = 1;                         // 1..8
  int full_visit = 0;                // 0..7
  const float* q_scale = nullptr;    // [24, 128] FP32 on primary GPU
  const float* r_scale = nullptr;    // [24, 16] FP32 on primary GPU
  const float* k_conv = nullptr;     // [4, 1024] FP32 on primary GPU
  const float* v_conv = nullptr;     // [4, 1024] FP32 on primary GPU
  float* conv_k_state = nullptr;     // [3, 1024] FP32 on primary GPU (updated in place)
  float* conv_v_state = nullptr;     // [3, 1024] FP32 on primary GPU (updated in place)
  const std::int64_t* pos = nullptr; // [1] int64 on primary GPU
  __nv_bfloat16* out = nullptr;      // [M, 24, 128] BF16 on primary GPU
  const kernels::TreePlan* tree = nullptr;  // optional tree mask/depth/conv plan for M > 1
};

struct PrefillArgs {
  int full_visit = 0;                // 0..7
  int pos0 = 0;                      // starting token position
  int T = 0;                         // chunk length (<= max_prefill_chunk)
  const __nv_bfloat16* proj = nullptr; // [T, ld] BF16 on primary GPU (for sink & gate)
  int ld = 8664;
  const __nv_bfloat16* q = nullptr;     // [T, 24, 128] BF16 on primary GPU
  const __nv_bfloat16* rel16 = nullptr; // [T, 24, 16] BF16 on primary GPU
  const __nv_bfloat16* k = nullptr;     // [T, 8, 128] BF16 on primary GPU (post-conv clipped)
  const __nv_bfloat16* v = nullptr;     // [T, 8, 128] BF16 on primary GPU (post-conv rms-normed)
  __nv_bfloat16* out = nullptr;         // [T, 24, 128] BF16 on primary GPU
};

class Sidecar {
 public:
  // Allocates full-attention KV caches on the best secondary GPU != primary_dev.
  // Supports dynamic mid-stack loop passes (e.g. 8 full visits for 3-pass, 10 for 4-pass, 12 for 5-pass).
  // rel_proj_primary[fi] points to [16, 1024] FP32 rel_proj weights on primary_dev; full_anchor[fi] is the
  // LoopDelta-TQ anchor full-visit index (-1 for 4-bit TQ4 anchors, >=0 for 2-bit LD2 delta visits).
  Sidecar(int primary_dev, int max_ctx, int max_prefill_chunk, bool use_loopdelta,
          const std::vector<const float*>& rel_proj_primary, const std::vector<int>& full_anchor,
          cudaStream_t primary_stream, int sidecar_dev = -1);
  // Convenience overload for standard 3-pass (8 full visits).
  Sidecar(int primary_dev, int max_ctx, int max_prefill_chunk, bool use_loopdelta,
          const std::array<const float*, 8>& rel_proj_primary, cudaStream_t primary_stream, int sidecar_dev = -1);
  ~Sidecar();

  Sidecar(const Sidecar&) = delete;
  Sidecar& operator=(const Sidecar&) = delete;

  int primary_device() const;
  int sidecar_device() const;
  int max_ctx() const;
  bool use_loopdelta() const;
  std::size_t kv_bytes_total() const;
  std::size_t full_rows_bytes(int n) const;

  // CUDA-graph capturable full-attention decode step (single kernel + PCIe atomic doorbell).
  void decode(const DecodeArgs& args, cudaStream_t primary_stream);

  // CUDA-graph capturable tree path compaction across all full-attention KV caches on the sidecar GPU.
  void compact_tree(const std::int64_t* pos, const kernels::TreeAcceptResult* res, cudaStream_t primary_stream);

  // Synchronous full-attention prefill chunk on the sidecar GPU.
  void prefill(const PrefillArgs& args, cudaStream_t primary_stream);

  // Save/restore the first `n` rows of all 8 full-attention K/V caches to/from host or device memory.
  void save_full_rows(void* dst, int n, cudaStream_t primary_stream);
  void restore_full_rows(const void* src, int n, cudaStream_t primary_stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ingine::kernels::sidecar
