// TurboQuant 4-bit (TQ4) KV cache compression for Inkling-2-Mini (head_dim = 128, KV_HEADS = 8).
//
// Format (self-contained 16-byte-aligned token row, 528 bytes per token per K or V cache):
//   bytes [0, 512):   8 heads x 64 bytes of packed 4-bit Lloyd-Max codes in signed-FWHT space
//                     (low nibble = even dim, high nibble = odd dim; bit 3 = sign, bits 2..0 = magnitude 0..7)
//   bytes [512, 528): 8 heads x 2 bytes of FP16 RMS scale s = ||x||_2 / sqrt(128)
//
// Total KV footprint across all 8 full-attention visits (K + V):
//   8 * 2 * 528 = 8,448 bytes = 8.25 KiB / token (2.06 GiB at 256K context, 3.09 GiB at 384K).
//
// Orthogonal rotation math:
//   Let R = H * D where H is the normalized 128x128 Walsh-Hadamard matrix (H = H^T = H^{-1}) and
//   D = diag(+-1) is a fixed deterministic Rademacher sign pattern.
//   Keys and Values are stored already rotated: K_q = Quant(R * K), V_q = Quant(R * V).
//   During attention:
//     - Query is rotated ONCE before the key loop: Q' = R * Q.
//     - Dot products run directly in rotated space: Q' . K_q ~= (R Q) . (R K) = Q . K.
//     - Value accumulation runs directly in rotated space: O' = sum_j p_j V_{q,j}.
//     - Output is inverse-rotated ONCE after accumulation: O = R^T O' = D * (H * O').
//   Zero transforms run inside the long-context inner loop.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ingine::kernels::tq4 {

inline constexpr int kHeadDim = 128;
inline constexpr int kKvHeads = 8;
inline constexpr int kHeadCodeBytes = kHeadDim / 2;               // 64 bytes per head
inline constexpr int kScaleOffset = kKvHeads * kHeadCodeBytes;    // 512 bytes into token row
inline constexpr int kRowBytes = kScaleOffset + kKvHeads * 2;     // 528 bytes per token (33 * 16)
inline constexpr float kInvSqrt128 = 0.08838834764831845f;        // 1 / sqrt(128)

// Deterministic 128-bit Rademacher sign mask (bit d = 1 means multiply dim d by -1).
inline constexpr std::uint32_t kSignMask[4] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xbf58476du, 0x1ce4e5b9u,
};

// Exact Lloyd-Max optimal 4-bit centroids for a coordinate z = sqrt(128) * y_i of a uniform unit
// vector on S^127 (PDF proportional to (1 - z^2 / 128)^62.5; MSE = 0.009315, SNR = 20.31 dB).
// Sign-magnitude encoding: code = (neg ? 8 : 0) | mag_idx.
inline constexpr float kCentroids[16] = {
     0.1277366f,  0.3859967f,  0.6530482f,  0.9364059f,
     1.2470153f,  1.6035745f,  2.0451937f,  2.6882259f,
    -0.1277366f, -0.3859967f, -0.6530482f, -0.9364059f,
    -1.2470153f, -1.6035745f, -2.0451937f, -2.6882259f,
};

// Midpoint decision thresholds for |z| between adjacent positive centroids.
inline constexpr float kBounds[7] = {
    0.2568666f, 0.5195224f, 0.7947270f, 1.0917106f,
    1.4252949f, 1.8243841f, 2.3667098f,
};

#ifdef __CUDACC__

__device__ __forceinline__ float apply_sign(float x, int d) {
    constexpr std::uint32_t kMask[4] = {0x9e3779b9u, 0x7f4a7c15u, 0xbf58476du, 0x1ce4e5b9u};
    const std::uint32_t bit = ((kMask[d >> 5] >> (d & 31)) & 1u) << 31;
    return __uint_as_float(__float_as_uint(x) ^ bit);
}

// Load this lane's centroid into a single register ONCE before loops (lanes 0..15 and 16..31 each hold
// all 16 centroids). Lookup inside hot loops is then a single 1-cycle SHFL.IDX with zero memory traffic.
__device__ __forceinline__ float load_lut(int lane) {
    switch (lane & 15) {
        case  0: return  0.1277366f;
        case  1: return  0.3859967f;
        case  2: return  0.6530482f;
        case  3: return  0.9364059f;
        case  4: return  1.2470153f;
        case  5: return  1.6035745f;
        case  6: return  2.0451937f;
        case  7: return  2.6882259f;
        case  8: return -0.1277366f;
        case  9: return -0.3859967f;
        case 10: return -0.6530482f;
        case 11: return -0.9364059f;
        case 12: return -1.2470153f;
        case 13: return -1.6035745f;
        case 14: return -2.0451937f;
        default: return -2.6882259f;
    }
}

__device__ __forceinline__ float centroid(float lut, std::uint32_t code) {
    return __shfl_sync(0xffffffffu, lut, static_cast<int>(code), 16);
}

__device__ __forceinline__ std::uint32_t quant_code(float z) {
    const std::uint32_t neg = (z < 0.f) ? 8u : 0u;
    const float a = fabsf(z);
    std::uint32_t idx;
    if (a < 1.0917106f) {
        if (a < 0.5195224f) idx = (a < 0.2568666f) ? 0u : 1u;
        else idx = (a < 0.7947270f) ? 2u : 3u;
    } else {
        if (a < 1.8243841f) idx = (a < 1.4252949f) ? 4u : 5u;
        else idx = (a < 2.3667098f) ? 6u : 7u;
    }
    return neg | idx;
}

// ---- 128-dim FWHT across 32 lanes (4 consecutive dims per lane: 4*lane .. 4*lane+3) ----

__device__ __forceinline__ void fwht128_warp32_raw(float (&v)[4], int lane) {
    // Stage 0: stride 1
    {
        float a0 = v[0] + v[1], b0 = v[0] - v[1];
        float a1 = v[2] + v[3], b1 = v[2] - v[3];
        v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
    }
    // Stage 1: stride 2
    {
        float a0 = v[0] + v[2], b0 = v[0] - v[2];
        float a1 = v[1] + v[3], b1 = v[1] - v[3];
        v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
    }
    // Stages 2..6: strides 4, 8, 16, 32, 64 -> lane xor 1, 2, 4, 8, 16
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], s);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] *= kInvSqrt128;
}

__device__ __forceinline__ void fwht128_warp32_fwd(float (&v)[4], int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = apply_sign(v[e], lane * 4 + e);
    fwht128_warp32_raw(v, lane);
}

__device__ __forceinline__ void fwht128_warp32_inv(float (&v)[4], int lane) {
    fwht128_warp32_raw(v, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = apply_sign(v[e], lane * 4 + e);
}

// ---- 128-dim FWHT across 16 lanes (8 consecutive dims per lane: 8*c .. 8*c+7, c = lane & 15) ----

__device__ __forceinline__ void fwht128_lane16_raw(float (&v)[8], int c) {
    // Stage 0: stride 1
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i] + v[i + 1], b = v[i] - v[i + 1];
        v[i] = a; v[i + 1] = b;
    }
    // Stage 1: stride 2
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i] + v[i + 2], b0 = v[i] - v[i + 2];
        const float a1 = v[i + 1] + v[i + 3], b1 = v[i + 1] - v[i + 3];
        v[i] = a0; v[i + 2] = b0; v[i + 1] = a1; v[i + 3] = b1;
    }
    // Stage 2: stride 4
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i] + v[i + 4], b = v[i] - v[i + 4];
        v[i] = a; v[i + 4] = b;
    }
    // Stages 3..6: strides 8, 16, 32, 64 -> lane xor 1, 2, 4, 8 (stays within each 16-lane half-warp)
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        const bool hi = (c & s) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], s);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= kInvSqrt128;
}

__device__ __forceinline__ void fwht128_lane16_fwd(float (&v)[8], int c) {
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = apply_sign(v[e], c * 8 + e);
    fwht128_lane16_raw(v, c);
}

__device__ __forceinline__ void fwht128_lane16_inv(float (&v)[8], int c) {
    fwht128_lane16_raw(v, c);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = apply_sign(v[e], c * 8 + e);
}

// ---- Quantize & Pack (32 lanes x 4 floats -> 64 bytes codes + 1 FP16 scale) ----
// Input `v` is the unrotated vector (4 dims per lane). On exit `v` holds the dequantized rotated
// vector (exact values that the cache will reconstruct), `codes_64` receives the 64 packed code bytes
// for this head, and `*scale_out` receives the FP16 RMS scale.
__device__ __forceinline__ void quant_store_warp32(float (&v)[4], int lane, std::uint8_t* codes_64,
                                                   __half* scale_out) {
    fwht128_warp32_fwd(v, lane);
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rms = sqrtf(ss * (1.f / float(kHeadDim)));
    const __half hsc = __float2half_rn(rms);
    const float sc = __half2float(hsc);
    const float inv_sc = sc > 0.f ? __fdividef(1.f, sc) : 0.f;
    const float lut = load_lut(lane);
    std::uint32_t c[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        c[e] = quant_code(v[e] * inv_sc);
        v[e] = centroid(lut, c[e]) * sc;
    }
    const std::uint16_t packed = static_cast<std::uint16_t>(c[0] | (c[1] << 4) | (c[2] << 8) | (c[3] << 12));
    reinterpret_cast<std::uint16_t*>(codes_64)[lane] = packed;
    if (lane == 0) *scale_out = hsc;
}

// ---- Unpack 8 nibbles (one uint32_t) -> 8 unit-scale floats (multiply by scale outside dot product!) ----
__device__ __forceinline__ void unpack8_unit(std::uint32_t code32, float lut, float (&f)[8]) {
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] = centroid(lut, (code32 >> (4 * e)) & 0xfu);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// ---- Unpack 8 nibbles * scale -> 8 BF16 (uint4) ----
__device__ __forceinline__ uint4 unpack8_bf16(std::uint32_t code32, float lut, float sc) {
    float f[8];
    unpack8_unit(code32, lut, f);
    uint4 o;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0] * sc, f[1] * sc);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2] * sc, f[3] * sc);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4] * sc, f[5] * sc);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6] * sc, f[7] * sc);
    o.x = *reinterpret_cast<const std::uint32_t*>(&b0);
    o.y = *reinterpret_cast<const std::uint32_t*>(&b1);
    o.z = *reinterpret_cast<const std::uint32_t*>(&b2);
    o.w = *reinterpret_cast<const std::uint32_t*>(&b3);
    return o;
}
#endif

// ---- Unpack 8 nibbles * scale -> 8 FP16 (uint4) ----
__device__ __forceinline__ uint4 unpack8_half(std::uint32_t code32, float lut, float sc) {
    float f[8];
    unpack8_unit(code32, lut, f);
    uint4 o;
    const __half2 h0 = __floats2half2_rn(f[0] * sc, f[1] * sc);
    const __half2 h1 = __floats2half2_rn(f[2] * sc, f[3] * sc);
    const __half2 h2 = __floats2half2_rn(f[4] * sc, f[5] * sc);
    const __half2 h3 = __floats2half2_rn(f[6] * sc, f[7] * sc);
    o.x = *reinterpret_cast<const std::uint32_t*>(&h0);
    o.y = *reinterpret_cast<const std::uint32_t*>(&h1);
    o.z = *reinterpret_cast<const std::uint32_t*>(&h2);
    o.w = *reinterpret_cast<const std::uint32_t*>(&h3);
    return o;
}

#endif  // __CUDACC__

// ---- Host reference helpers (exact match for unit-test FP64 oracles) ----
inline float host_sign(int d) { return ((kSignMask[d >> 5] >> (d & 31)) & 1u) ? -1.f : 1.f; }

inline void host_fwht128_raw(double x[kHeadDim]) {
    for (int step = 1; step < kHeadDim; step <<= 1) {
        for (int i = 0; i < kHeadDim; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const double a = x[i + j], b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(double(kHeadDim));
    for (int i = 0; i < kHeadDim; ++i) x[i] *= s;
}

inline void host_rotate_fwd(const double in[kHeadDim], double out[kHeadDim]) {
    for (int i = 0; i < kHeadDim; ++i) out[i] = in[i] * double(host_sign(i));
    host_fwht128_raw(out);
}

inline void host_rotate_inv(const double in[kHeadDim], double out[kHeadDim]) {
    for (int i = 0; i < kHeadDim; ++i) out[i] = in[i];
    host_fwht128_raw(out);
    for (int i = 0; i < kHeadDim; ++i) out[i] *= double(host_sign(i));
}

inline std::uint8_t host_quant_code(double z) {
    const std::uint8_t neg = (z < 0.0) ? 8u : 0u;
    const double a = std::fabs(z);
    std::uint8_t idx = 7;
    for (std::uint8_t k = 0; k < 7; ++k) {
        if (a < double(kBounds[k])) { idx = k; break; }
    }
    return static_cast<std::uint8_t>(neg | idx);
}

// Encode one 128-dim vector into 64 packed code bytes + FP16 scale, and return the reconstructed
// original-space vector in `recon_orig` (for exact FP64 oracle comparisons).
inline void host_encode_head(const double in[kHeadDim], std::uint8_t codes_64[kHeadCodeBytes],
                             __half* scale_out, double recon_orig[kHeadDim]) {
    double rot[kHeadDim];
    host_rotate_fwd(in, rot);
    double ss = 0.0;
    for (int i = 0; i < kHeadDim; ++i) ss += rot[i] * rot[i];
    const float rms = static_cast<float>(std::sqrt(ss / double(kHeadDim)));
    const __half hsc = __float2half_rn(rms);
    *scale_out = hsc;
    const double sc = double(__half2float(hsc));
    const double inv_sc = sc > 0.0 ? 1.0 / sc : 0.0;
    double qrot[kHeadDim];
    for (int i = 0; i < kHeadDim; i += 2) {
        const std::uint8_t c0 = host_quant_code(rot[i] * inv_sc);
        const std::uint8_t c1 = host_quant_code(rot[i + 1] * inv_sc);
        codes_64[i / 2] = static_cast<std::uint8_t>(c0 | (c1 << 4));
        qrot[i] = double(kCentroids[c0]) * sc;
        qrot[i + 1] = double(kCentroids[c1]) * sc;
    }
    if (recon_orig) host_rotate_inv(qrot, recon_orig);
}

inline void host_decode_head(const std::uint8_t codes_64[kHeadCodeBytes], __half scale_in,
                             double out_orig[kHeadDim]) {
    const double sc = double(__half2float(scale_in));
    double qrot[kHeadDim];
    for (int i = 0; i < kHeadDim; i += 2) {
        const std::uint8_t b = codes_64[i / 2];
        qrot[i] = double(kCentroids[b & 0xfu]) * sc;
        qrot[i + 1] = double(kCentroids[b >> 4]) * sc;
    }
    host_rotate_inv(qrot, out_orig);
}

}  // namespace ingine::kernels::tq4
