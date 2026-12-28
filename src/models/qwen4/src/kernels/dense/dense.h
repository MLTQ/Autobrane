#pragma once

// Dynamic-dimension dense linear (BF16 / FP8-row / NVFP4-g16), RMSNorm, SwiGLU,
// embed gather (GPU or zero-copy pinned CPU), and load-time quantizers.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwunner::kernels {

enum class WeightFormat : std::uint8_t {
  BF16 = 0,
  FP8_ROW = 1,    // codes: uint8 E4M3 [N, K], scales: float32 [N]
  NVFP4_G16 = 2,  // codes: uint8 E2M1x2 [N, K/2], scales: uint8 E4M3 [N, K/16], scale2: float32 scalar
};

struct LinearWeight {
  WeightFormat format = WeightFormat::BF16;
  const void* data = nullptr;      // BF16 [N,K], uint8 [N,K], or uint8 [N,K/2]
  const void* scales = nullptr;    // nullptr (BF16), float* [N] (FP8_ROW), uint8* [N,K/16] (NVFP4)
  float scale2 = 1.0f;             // tensor-level weight_scale_2 (NVFP4)
  std::int32_t n = 0;              // out features
  std::int32_t k = 0;              // in features
};

// Workspace bytes needed by linear_forward for prefill dequantization (0 for BF16).
std::size_t linear_dequant_workspace_bytes(std::int32_t max_n, std::int32_t max_k);

// General linear projection: out = x @ W^T.
// x: BF16 [T, K]. out: BF16 [T, N] if out_f32 == false, else FP32 [T, N].
// Uses streaming warp-per-row GEMV for small T <= 8 and cuBLAS BF16 GEMM for T > 8.
void linear_forward(const __nv_bfloat16* x, std::int32_t T, const LinearWeight& w, void* out,
                    bool out_f32, cublasHandle_t cublas, void* dequant_ws,
                    std::size_t dequant_ws_bytes, cudaStream_t stream);

// Fused GR down-projection + silu(0.25 * y) -> BF16 [T, lowrank] (eliminates gr_silu_quarter launch
// + gr_down_f32 round-trip and fills all SMs via 4-warp K-split for T <= 8).
void linear_gr_down_silu_quarter(const __nv_bfloat16* Xn, std::int32_t T, const LinearWeight& w_down,
                                 float* down_f32_ws, __nv_bfloat16* r_out, cublasHandle_t cublas,
                                 void* dequant_ws, std::size_t dequant_ws_bytes,
                                 cudaStream_t stream);

// Fused GR up-projection + sigmoid-weighted stream mix -> BF16 [T, hidden] (eliminates gr_mix launch
// + gr_up_f32 round-trip and uses 8B uint2 loads so all 32 warp lanes stay active when K=256).
void linear_gr_up_mix(const __nv_bfloat16* r, const __nv_bfloat16* Xn, std::int32_t T,
                      std::int32_t hidden, std::int32_t streams, const LinearWeight& w_up,
                      float* up_f32_ws, __nv_bfloat16* mix_out, cublasHandle_t cublas,
                      void* dequant_ws, std::size_t dequant_ws_bytes, cudaStream_t stream);

// Fused gate_up projection [2*inter, K] + SwiGLU -> BF16 [T, inter] (eliminates swiglu_packed launch
// + mlp_gate_up round-trip and halves activation reads for T <= 8).
void linear_gate_up_swiglu(const __nv_bfloat16* x, std::int32_t T, std::int32_t inter,
                           const LinearWeight& w_gate_up, __nv_bfloat16* gate_up_ws,
                           __nv_bfloat16* act_out, cublasHandle_t cublas, void* dequant_ws,
                           std::size_t dequant_ws_bytes, cudaStream_t stream);

// Load-time GPU row-wise FP8-E4M3 quantization: W_bf16 [N, K] -> (codes uint8 [N, K], scales f32 [N]).
void quantize_bf16_to_fp8_row(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                              std::uint8_t* codes_out, float* scales_out, cudaStream_t stream);

// Load-time GPU NVFP4 group-16 quantization: W_bf16 [N, K] (K % 16 == 0) ->
// (codes uint8 [N, K/2], block_scales uint8 E4M3 [N, K/16], scalar scale2 on host).
float quantize_bf16_to_nvfp4_g16(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 cudaStream_t stream);

// Dequantize FP8_ROW or NVFP4_G16 weight into BF16 [N, K].
void dequantize_weight_to_bf16(const LinearWeight& w, __nv_bfloat16* dst, cudaStream_t stream);

// Embedding lookup into residual stream X (FP32 [T, streams, H]) and optional BF16 copy emb [T, H].
// Works identically whether `embed_table` is in GPU VRAM or cudaHostAllocMapped pinned RAM!
void embed_gather(const __nv_bfloat16* embed_table, const std::int32_t* tokens, std::int32_t T,
                  std::int32_t hidden, std::int32_t streams, std::int32_t vocab, float* X_out,
                  __nv_bfloat16* emb_out, cudaStream_t stream);

// Standard RMSNorm: out[t, d] = bf16(x[t, d] * rsqrt(mean(x^2) + eps) * weight[d]).
// `x_f32` selects FP32 vs BF16 input; `weight` is FP32 [H] (effective multiplier, 1+w already applied if needed).
void rmsnorm(const void* x, bool x_f32, const float* weight, std::int32_t T, std::int32_t hidden,
             float eps, __nv_bfloat16* out, cudaStream_t stream);

// SwiGLU activation: out[t, i] = bf16(silu(gate[t, i]) * up[t, i]).
void swiglu_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, std::int32_t T,
                  std::int32_t inter, __nv_bfloat16* out, cudaStream_t stream);

// SwiGLU activation from a single fused gate_up projection [T, 2 * inter] where each row is
// [gate[0..inter), up[0..inter)].
void swiglu_packed(const __nv_bfloat16* gate_up, std::int32_t T, std::int32_t inter,
                   __nv_bfloat16* out, cudaStream_t stream);

// Elementwise residual add: dst[i] += src[i] (dst FP32, src BF16 or FP32).
void residual_add(float* dst, const void* src, bool src_f32, std::int64_t n, cudaStream_t stream);

// Gated shared-expert accumulate: dst[t, d] += sigmoid(gate_logit[t * gate_stride]) * shared[t, d].
void shared_expert_add(float* dst, const __nv_bfloat16* shared, const float* gate_logit,
                       std::int32_t gate_stride, std::int32_t T, std::int32_t hidden,
                       cudaStream_t stream);

// MTP stream merge: X_out[t, s, d] = float(bf16(h_proj[t, s, d] + e_proj[t, d])).
void mtp_merge_streams(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj, std::int32_t T,
                       std::int32_t hidden, std::int32_t streams, float* X_out,
                       cudaStream_t stream);

}  // namespace qwunner::kernels
