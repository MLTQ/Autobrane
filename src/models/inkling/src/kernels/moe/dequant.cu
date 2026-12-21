// Routed-expert decode to BF16 (ported from engine/csrc/prefill/dequant.cu; kernel bodies unchanged).
//
// A prefill that multiplies many tokens per expert can decode the selected experts' matrices once into a
// BF16 scratch buffer and run grouped GEMMs on it. Decoding follows the checkpoint semantics exactly
// (FP32 product, one BF16 rounding), matching model.decode_experts:
//   NVFP4: value = e2m1(code) * e4m3(block scale per 16) * factor[expert]
//   MXFP8: value = e4m3(code) * 2^(e8m0 per 32 - 127)
// One thread decodes one scale block (16 or 32 values) and writes it with 16-byte stores.
#include "kernels/moe/moe.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <stdexcept>

namespace ingine::kernels::moe {
namespace {

__constant__ float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
__constant__ float4 kVQ2_f4[256];
__constant__ float kOQ3_f[8] = {-1.0f, -0.618f, -0.353f, -0.114f, 0.114f, 0.353f, 0.618f, 1.0f};

__global__ void dequant_nvfp4(const uint8_t* __restrict__ codes, const __nv_fp8_e4m3* __restrict__ scales,
                              const float* __restrict__ factor, const int32_t* __restrict__ experts,
                              __nv_bfloat16* __restrict__ out, int64_t blocks_per_expert, int64_t total) {
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total) return;
    int64_t slot = b / blocks_per_expert, within = b % blocks_per_expert;
    int64_t e = experts[slot];
    int64_t src = e * blocks_per_expert + within;
    // the reference forms e2m1 * block_scale, then multiplies by the expert factor (both FP32)
    const float scale = float(scales[src]), f = factor[e];
    uint2 c = *reinterpret_cast<const uint2*>(codes + src * 8);
    uint32_t w[2] = {c.x, c.y};
    __align__(16) __nv_bfloat16 v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t byte = (w[i / 4] >> (8 * (i % 4))) & 0xFF;
        v[2 * i] = __float2bfloat16((kE2M1[byte & 0xF] * scale) * f);
        v[2 * i + 1] = __float2bfloat16((kE2M1[byte >> 4] * scale) * f);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<uint4*>(v)[0];
    dst[1] = reinterpret_cast<uint4*>(v)[1];
}

__global__ void dequant_mxfp8(const __nv_fp8_e4m3* __restrict__ codes, const uint8_t* __restrict__ scales,
                              const int32_t* __restrict__ experts, __nv_bfloat16* __restrict__ out,
                              int64_t blocks_per_expert, int64_t total) {
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total) return;
    int64_t slot = b / blocks_per_expert, within = b % blocks_per_expert;
    int64_t src = experts[slot] * blocks_per_expert + within;
    float s = exp2f(float(scales[src]) - 127.f);
    const uint4* c = reinterpret_cast<const uint4*>(codes + src * 32);
    uint4* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint4 raw = c[q];
        const __nv_fp8_e4m3* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        __align__(16) __nv_bfloat16 v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __float2bfloat16(float(f[i]) * s);
        dst[2 * q] = reinterpret_cast<uint4*>(v)[0];
        dst[2 * q + 1] = reinterpret_cast<uint4*>(v)[1];
    }
}

__global__ void dequant_vq2(const uint8_t* __restrict__ codes, const __nv_fp8_e4m3* __restrict__ scales,
                            const float* __restrict__ factor, const int32_t* __restrict__ experts,
                            __nv_bfloat16* __restrict__ out, int64_t blocks_per_expert, int64_t total) {
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total) return;
    int64_t slot = b / blocks_per_expert, within = b % blocks_per_expert;
    int64_t e = experts[slot];
    int64_t src = e * blocks_per_expert + within;
    const float sf = float(scales[src]) * factor[e];
    const uint32_t w4 = *reinterpret_cast<const uint32_t*>(codes + src * 4);
    __align__(16) __nv_bfloat16 v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 q = kVQ2_f4[(w4 >> (8 * i)) & 0xFFu];
        v[4 * i + 0] = __float2bfloat16(q.x * sf);
        v[4 * i + 1] = __float2bfloat16(q.y * sf);
        v[4 * i + 2] = __float2bfloat16(q.z * sf);
        v[4 * i + 3] = __float2bfloat16(q.w * sf);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<uint4*>(v)[0];
    dst[1] = reinterpret_cast<uint4*>(v)[1];
}

__global__ void dequant_oq3(const uint8_t* __restrict__ codes, const __nv_fp8_e4m3* __restrict__ scales,
                            const float* __restrict__ factor, const int32_t* __restrict__ experts,
                            __nv_bfloat16* __restrict__ out, int64_t blocks_per_expert, int64_t total) {
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total) return;
    int64_t slot = b / blocks_per_expert, within = b % blocks_per_expert;
    int64_t e = experts[slot];
    int64_t src = e * blocks_per_expert + within;
    const float f = factor[e];
    const float sf0 = float(scales[src * 2 + 0]) * f;
    const float sf1 = float(scales[src * 2 + 1]) * f;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(codes + src * 12);
    const uint32_t lo0 = p[0], lo1 = p[1], hi = p[2];
    uint4* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
    __align__(16) __nv_bfloat16 v0[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t q = ((lo0 >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
        v0[i] = __float2bfloat16(kOQ3_f[q] * sf0);
    }
    dst[0] = reinterpret_cast<uint4*>(v0)[0];
    dst[1] = reinterpret_cast<uint4*>(v0)[1];
    __align__(16) __nv_bfloat16 v1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t q = ((lo1 >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
        v1[i] = __float2bfloat16(kOQ3_f[q] * sf1);
    }
    dst[2] = reinterpret_cast<uint4*>(v1)[0];
    dst[3] = reinterpret_cast<uint4*>(v1)[1];
}

}  // namespace

namespace detail {
void set_dequant_vq2_codebook(const float* h_cb_256x4) {
    CUDA_CHECK(cudaMemcpyToSymbol(kVQ2_f4, h_cb_256x4, 256 * sizeof(float4)));
}
void set_dequant_oq3_codebook(const float* h_cb_8) {
    CUDA_CHECK(cudaMemcpyToSymbol(kOQ3_f, h_cb_8, 8 * sizeof(float)));
}
}  // namespace detail

// codes [128, R, C/2] u8 (NVFP4), [128, R, C] fp8 (MXFP8), [128, R, C/4] u8 (VQ2), or [128, R, C*3/8] u8 (OQ3);
// experts int32 [n]; out bf16 [n, R, C].
void dequant_experts(const void* codes, const void* scales, const float* factor, const std::int32_t* experts, int n,
                     int rows, int cols, Format fmt, __nv_bfloat16* out, cudaStream_t stream) {
    const int blk = (fmt == Format::MXFP8 || fmt == Format::OQ3) ? 32 : 16;
    const bool needs_factor = fmt != Format::MXFP8;
    if (n < 0 || rows <= 0 || cols % blk != 0 || (needs_factor && !factor))
        throw std::invalid_argument("moe: dequant_experts: bad arguments");
    if (n == 0) return;
    int64_t per_expert_blocks = int64_t(rows) * (cols / blk);
    int64_t total = n * per_expert_blocks;
    int threads = 256;
    int64_t grid = (total + threads - 1) / threads;
    switch (fmt) {
        case Format::NVFP4:
            dequant_nvfp4<<<grid, threads, 0, stream>>>(
                static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor, experts, out,
                per_expert_blocks, total);
            break;
        case Format::MXFP8:
            dequant_mxfp8<<<grid, threads, 0, stream>>>(
                static_cast<const __nv_fp8_e4m3*>(codes), static_cast<const uint8_t*>(scales), experts, out,
                per_expert_blocks, total);
            break;
        case Format::VQ2:
            dequant_vq2<<<grid, threads, 0, stream>>>(
                static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor, experts, out,
                per_expert_blocks, total);
            break;
        case Format::OQ3:
            dequant_oq3<<<grid, threads, 0, stream>>>(
                static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor, experts, out,
                per_expert_blocks, total);
            break;
        default:
            throw std::invalid_argument("moe: dequant_experts: unknown format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::moe
