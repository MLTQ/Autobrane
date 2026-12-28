#pragma once

// Dynamic-dimension Sparse MoE kernels (router + NVFP4 / BF16 / VQ2 / OQ3 routed experts).
// Supports arbitrary (num_experts <= 1024, top_k <= 16, hidden, inter) on sm_89 and sm_120a.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

enum class MoeFormat : std::uint8_t {
  NVFP4_G16 = 0,  // 4.50 bpw: packed uint8 E2M1x2 [E,N,K/2] + E4M3 [E,N,K/16] + f32 [E]
  BF16 = 1,       // 16.0 bpw: bf16 [E,N,K]
  VQ2 = 2,        // 2.50 bpw: uint8 4-dim codebook idx [E,N,K/4] + E4M3 [E,N,K/16] + f32 [E]
  OQ3 = 3,        // 3.50 bpw: packed 3-bit [E,N,3*K/8] + E4M3 [E,N,K/16] + f32 [E]
};

// Uploads custom global VQ2 [256, 4] or OQ3 [8] codebooks to GPU constant memory.
void moe_set_vq2_codebook(const float* h_cb_256x4);
void moe_set_oq3_codebook(const float* h_cb_8);

struct MoeExpertsView {
  MoeFormat format = MoeFormat::NVFP4_G16;
  std::int32_t num_experts = 0;
  std::int32_t hidden = 0;
  std::int32_t inter = 0;

  const void* gate_w = nullptr;
  const void* gate_s = nullptr;
  const float* gate_s2 = nullptr;

  const void* up_w = nullptr;
  const void* up_s = nullptr;
  const float* up_s2 = nullptr;

  const void* down_w = nullptr;
  const void* down_s = nullptr;
  const float* down_s2 = nullptr;
};

// Softmax top-K router:
//   logits: FP32 [T, logits_stride] (first `num_experts` columns are router logits)
void moe_route_softmax(const float* logits, std::int32_t logits_stride, std::int32_t T,
                       std::int32_t num_experts, std::int32_t top_k, bool norm_topk_prob,
                       std::int32_t* idx_out, float* wts_out, cudaStream_t stream);

// Routed expert gate/up + SwiGLU:
//   x: BF16 [T, hidden], idx: int32 [T, top_k] -> act_out: BF16 [T, top_k, inter].
void moe_up_swiglu(const __nv_bfloat16* x, const std::int32_t* idx, const MoeExpertsView& experts,
                   std::int32_t T, std::int32_t top_k, __nv_bfloat16* act_out, cudaStream_t stream);

// Routed expert down-projection + weighted sum (optionally fuses gated shared_expert_add when
// `shared_out != nullptr && shared_gate_l != nullptr`):
//   act: BF16 [T, top_k, inter], idx: int32 [T, top_k], wts: float32 [T, top_k] -> out: FP32 [T, hidden].
void moe_down_combine(const __nv_bfloat16* act, const std::int32_t* idx, const float* wts,
                      const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                      float* out, cudaStream_t stream,
                      const __nv_bfloat16* shared_out = nullptr,
                      const float* shared_gate_l = nullptr,
                      std::int32_t shared_gate_stride = 1);

// Pre-allocated workspace for CUDA-graph-capturable T=2..8 MoE expert deduplication.
// Each unique expert activated across tokens 0..T-1 is loaded from VRAM ONCE instead of up to T times!
struct MoeDedupView {
  std::int32_t* num_unique = nullptr;     // int32 [1]
  std::int32_t* unique_expert = nullptr;  // int32 [max_slots] (max_slots = 8 * top_k <= 128)
  std::uint8_t* token_mask = nullptr;     // uint8 [max_slots] bit t set iff token t routes to expert u
  std::uint8_t* slot_for_tok = nullptr;   // uint8 [max_slots * 8] k-index in [0, top_k) for (u, t)
  float* down_partials = nullptr;         // FP32 [8 * top_k * hidden] for bit-exact k-ordered reduce
};

// Builds unique expert map for 2 <= T <= 8 (100% CUDA-graph capturable, < 2 us).
void moe_dedup_build(const std::int32_t* idx, std::int32_t T, std::int32_t top_k,
                     const MoeDedupView& dedup, cudaStream_t stream);

// Deduplicated gate/up + SwiGLU for 2 <= T <= 8 (each unique expert weight read ONCE from VRAM!).
void moe_up_swiglu_dedup(const __nv_bfloat16* x, const MoeDedupView& dedup,
                         const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                         __nv_bfloat16* act_out, cudaStream_t stream);

// Deduplicated down-projection + bit-exact k-ordered weighted sum for 2 <= T <= 8.
void moe_down_combine_dedup(const __nv_bfloat16* act, const float* wts, const MoeDedupView& dedup,
                            const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                            float* out, cudaStream_t stream);

// High-throughput grouped-expert prefill for T > 8: sorts token-expert assignments by expert,
// dequantizes each active expert ONCE into `workspace` (zero extra VRAM), runs cuBLAS BF16 Tensor
// Core GEMMs, fused SwiGLU, and deterministic k-ordered scatter-reduce.
void moe_forward_prefill(const __nv_bfloat16* x, const std::int32_t* idx, const float* wts,
                         const MoeExpertsView& experts, std::int32_t T, std::int32_t top_k,
                         float* out, cublasHandle_t cublas, void* workspace,
                         std::size_t workspace_bytes, cudaStream_t stream);

}  // namespace qwunner::kernels
