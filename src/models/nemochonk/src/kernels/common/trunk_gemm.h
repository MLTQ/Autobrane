#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lechaton::kernels {

// Online BF16 [M, K] -> S8_K (INT8 [M, K] + per-64 FP32 scale [M, K/64]).
// Zero offline conversion; 1.0625 B/param; ~0.3% rel_rms (much tighter than FP8 E4M3!).
void launch_quantize_bf16_to_s8k_1x64(
    const __nv_bfloat16* w_bf16,
    std::int8_t* w_i8,
    float* scales_f32,
    int M, int K,
    cudaStream_t stream = nullptr);

// Initialize / resize per-device trunk workspaces (cuBLAS handle, dual-stream dp4a planes,
// INT8 TC prefill activation buffers, BF16 prefill scratch). Safe to call multiple times.
void trunk_init_workspaces(int max_pp_rows, int max_k, cudaStream_t second_stream = nullptr);
void trunk_set_second_stream(cudaStream_t second_stream);
void trunk_release_workspaces();

// Unified S8_K linear dispatch `[T, K] FP32 -> [T, M] FP32`:
//   - T in [1..8]:  exact MT=1,2,3,4,5,6,8 dp4a GEMV (X16 activation planes + 0x4B400000 zero-I2F)
//   - T >= 9:       m16n8k32 INT8 Tensor Core GEMM (3-stage cp.async, kGrpM=8 L2 swizzle)
// Supports fused `clamped_relu2` activation prologue (`act_relu2 = true`) to eliminate standalone relu2!
void launch_s8k_linear_f32(
    const std::int8_t* w_i8,
    const float* scales_f32,
    const float* x,
    float* y,
    int T, int M, int K,
    cudaStream_t stream = nullptr,
    bool act_relu2 = false,
    float clamp_scale = 16.0f,
    bool pp_x16 = false);

// Unified BF16 linear dispatch `[T, K] FP32 -> [T, M] FP32`:
//   - T in [1..8]:  vectorized uint4 small-T GEMV (optional fused clamped_relu2)
//   - T >= 9:       cuBLAS BF16 Tensor Core GEMM (CUBLAS_COMPUTE_32F)
void launch_bf16_linear_fast_f32(
    const __nv_bfloat16* weight,
    const float* x,
    float* y,
    int T, int M, int K,
    cudaStream_t stream = nullptr,
    bool act_relu2 = false,
    float clamp_scale = 16.0f);

// Unified MXFP8 1x32 linear dispatch `[T, K] FP32 -> [T, M] FP32`:
//   - T in [1..8]:  coalesced 512B-warp MXFP8 small-T GEMV (optional fused clamped_relu2)
//   - T >= 9:       tiled MXFP8->BF16 dequant + cuBLAS BF16 Tensor Core GEMM
void launch_mxfp8_linear_fast_f32(
    const std::uint8_t* weight_fp8,
    const std::uint8_t* scales_ue8m0,
    const float* x,
    float* y,
    int T, int M, int K,
    cudaStream_t stream = nullptr,
    bool act_relu2 = false,
    float clamp_scale = 16.0f);

}  // namespace lechaton::kernels
