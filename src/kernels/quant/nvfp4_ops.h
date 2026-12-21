#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace autobrane::kernels {

// NVFP4 (group-16 E2M1 + FP8 E4M3 scale + FP32 scale_2) linear ops:
//   - M == 1..4: register-specialized warp-per-row GEMV
//   - M > 4: fast on-GPU dequantize to BF16 scratch + cuBLAS BF16 Tensor Core GEMM
void nvfp4_linear_bf16(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,         // [T, K] BF16
    const uint8_t* w_packed,        // [N, K/2] U8 E2M1 nibbles
    const uint8_t* w_scales_e4m3,   // [N, K/16] F8_E4M3
    float scale_2,                  // Per-tensor scale_2
    __nv_bfloat16* y,               // [T, N] BF16
    int T, int N, int K,
    __nv_bfloat16* deq_scratch,     // Optional [N, K] scratch for T > 4
    cudaStream_t stream);

// BF16 linear projection Y [T, N] = X [T, K] @ W [N, K]^T via cuBLAS Tensor Cores (FP32 accumulate).
void bf16_linear(cublasHandle_t cublas, const __nv_bfloat16* x, const __nv_bfloat16* w,
                 __nv_bfloat16* y, int T, int N, int K, cudaStream_t stream,
                 bool accumulate = false);

// Non-gated ReLU² activation: out[i] = max(in[i], 0)^2 (used by Nemotron Cascade 3 MoE & Shared MLP).
void relu2_bf16(__nv_bfloat16* x, int64_t n, cudaStream_t stream);

// NemotronHTopkRouter: FP32 router logits -> sigmoid -> + e_score_correction_bias -> Top-K ->
// norm_topk_prob -> * routed_scaling_factor.
void nemotron_moe_route_f32(
    const __nv_bfloat16* x,         // [T, H]
    const float* gate_weight,       // [E, H] FP32
    const float* score_bias,        // [E] FP32 (e_score_correction_bias)
    int32_t* out_topk_ids,          // [T, top_k]
    float* out_topk_weights,        // [T, top_k]
    int T, int H, int E, int top_k, bool norm_topk_prob, float routed_scaling_factor,
    cudaStream_t stream);

// Weighted expert output accumulation: dst[t, h] += weight * src[h]
void weighted_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, float weight, int n,
                       cudaStream_t stream);

}  // namespace autobrane::kernels
