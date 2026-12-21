#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "kernels/engram/engram.h"
#include "kernels/moe/moe.h"
#include "whalord/config.h"

namespace whalord {

struct RtrMatrixRef {
  const std::uint32_t* codes = nullptr;
  const __half* scales = nullptr;
  int M = 0;
  int K = 0;
};

struct Fp8MatrixRef {
  const std::uint8_t* weight = nullptr;
  const std::uint8_t* scale = nullptr;
  int M = 0;
  int K = 0;
};

struct LayerSpineWeights {
  const __nv_bfloat16* attn_norm = nullptr;
  const __nv_bfloat16* ffn_norm = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* kv_norm = nullptr;
  const float* attn_sink = nullptr;  // [64]

  // Compact rtr4 dense projections
  RtrMatrixRef wq_a;       // [1280, 5120]
  RtrMatrixRef wq_b;       // [32768, 1280]
  RtrMatrixRef wkv;        // [512, 5120]
  RtrMatrixRef wo_a;       // [8192, 4096] (8 block-diagonal groups of [1024, 4096])
  RtrMatrixRef wo_b;       // [5120, 8192]
  RtrMatrixRef shared_w1;  // [2304, 5120]
  RtrMatrixRef shared_w2;  // [5120, 2304]
  RtrMatrixRef shared_w3;  // [2304, 5120]

  // Router (BF16 weight + FP32 bias)
  const __nv_bfloat16* gate_weight = nullptr;  // [384, 5120]
  const float* gate_bias = nullptr;            // [384]

  // 4-stream Hyper-Connections (FP32)
  const float* hc_attn_fn = nullptr;     // [24, 20480]
  const float* hc_attn_base = nullptr;   // [24]
  const float* hc_attn_scale = nullptr;  // [3]
  const float* hc_ffn_fn = nullptr;      // [24, 20480]
  const float* hc_ffn_base = nullptr;    // [24]
  const float* hc_ffn_scale = nullptr;   // [3]

  // Optional Compressor (kv_source_layer_ids: 2, 8, 14, 20)
  bool has_compressor = false;
  int compress_ratio = 0;
  const __nv_bfloat16* comp_norm = nullptr;   // [512]
  const __nv_bfloat16* comp_wkv = nullptr;    // [512, 5120]
  const __nv_bfloat16* comp_wgate = nullptr;  // [512, 5120] (only when compress_ratio > 1)

  // Optional Indexer (index_source_layer_ids: 2, 8, 14, 20, 24, 28, 32, 36)
  bool has_indexer = false;
  bool indexer_owns_k = false;
  Fp8MatrixRef idx_wq_b;                        // [4096, 1280]
  const __nv_bfloat16* idx_weights_proj = nullptr;  // [32, 5120]
  const __nv_bfloat16* idx_wk = nullptr;        // [128, 512]
  const __nv_bfloat16* idx_k_norm = nullptr;    // [128]

  // Optional Engram (layers 1 and 14)
  bool has_engram = false;
  int engram_layer_idx = -1;
  const __nv_bfloat16* engram_q_weight = nullptr;  // [4, 5120]
  const __nv_bfloat16* engram_k_weight = nullptr;  // [4, 5120]
  Fp8MatrixRef engram_wkv;                         // [25600, 6144]
};

// Resident dense spine (~4.46 GB on primary GPU) + zero-VRAM mmap'd host `embed.bin` (1.32 GB).
class SpineWeights {
 public:
  SpineWeights() = default;
  ~SpineWeights();

  SpineWeights(const SpineWeights&) = delete;
  SpineWeights& operator=(const SpineWeights&) = delete;

  void load(const ManifestInfo& manifest);
  void release();

  // Looks up token embedding row `token_id` from host mmap'd `embed.bin` (BF16 -> FP32 [dim]).
  void lookup_embed_f32(int token_id, float* dst_f32) const;
  // Direct read-only pointer to mmap'd host `embed.bin` ([vocab_size, dim] BF16) for fast S-Lens scans.
  const std::uint16_t* embed_bf16_ptr() const noexcept {
    return static_cast<const std::uint16_t*>(embed_mmap_);
  }
  int embed_vocab_size() const noexcept { return vocab_size_; }
  int embed_dim() const noexcept { return dim_; }

  std::size_t vram_bytes() const noexcept { return gpu_slab_bytes_; }
  const kernels::RtrCodebookTable& rtr_codebooks() const noexcept { return rtr_cbs_; }
  const kernels::EngramHashTable& engram_hash() const noexcept { return engram_hash_; }

  // Codebooks & Paley-RHT tables on GPU
  const float* cb_lm6 = nullptr;
  const float* paley_1280 = nullptr;
  const float* paley_2304 = nullptr;
  const float* paley_4096 = nullptr;
  const float* paley_5120 = nullptr;
  const float* paley_8192 = nullptr;
  float paley0_4096 = 1.0f;
  float paley0_8192 = 1.0f;
  const float* sign_1280 = nullptr;
  const float* sign_2304 = nullptr;
  const float* sign_4096 = nullptr;
  const float* sign_5120 = nullptr;
  const float* sign_8192 = nullptr;

  // Final norm + LM6 output head
  const __nv_bfloat16* final_norm = nullptr;  // [5120]
  const std::uint8_t* head_codes = nullptr;   // [129280, 3840]
  const __half* head_scales = nullptr;        // [129280]

  std::vector<LayerSpineWeights> layers;

 private:
  int dim_ = 5120;
  int vocab_size_ = 129280;
  void* gpu_slab_ = nullptr;
  std::size_t gpu_slab_bytes_ = 0;

  // Host mmap for embed.bin (0 bytes VRAM)
  int embed_fd_ = -1;
  void* embed_mmap_ = nullptr;
  std::size_t embed_bytes_ = 0;

  kernels::RtrCodebookTable rtr_cbs_{};
  kernels::EngramHashTable engram_hash_{};
};

}  // namespace whalord
