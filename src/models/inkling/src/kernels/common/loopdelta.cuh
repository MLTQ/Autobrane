// LoopDelta-TQ (LD2): Closed-loop 2-bit rotated residual KV cache compression for looped transformers.
//
// In Inkling-2-Mini, full-attention layers 11 and 17 are looped 3 times (6 of the 8 full-attention KV caches).
// Measured cross-pass cosine similarity on real activations is +0.86 to +0.94 (+6.0 to +9.2 dB prediction gain).
// Anchor visits (fi = 0, 1, 2, 7: layers 5, 11-p0, 17-p0, 23) use 4-bit TurboQuant (tq4.cuh, 528 B/token).
// Delta visits  (fi = 3, 4, 5, 6: layers 11-p1, 17-p1, 11-p2, 17-p2) predict from their pass-0 anchor in
// signed-FWHT space and store a closed-loop 2-bit Lloyd-Max residual:
//
//   y_hat_p = alpha * y_hat_anchor + delta_scale * ld2_centroid(code_2bit)
//
// Format (self-contained 16-byte-aligned token row, 288 bytes per token per K or V cache):
//   bytes [0, 256):   8 heads x 32 bytes of packed 2-bit Lloyd-Max codes (4 dims/byte, low bits = lower dim)
//                     encoding: bit 1 = sign (1 = neg), bit 0 = magnitude (0 -> 0.4524353, 1 -> 1.5051565)
//   bytes [256, 288): 8 heads x 4 bytes of __half2(alpha, delta_scale)
//
// Total KV footprint across all 8 full-attention visits (K + V):
//   4 * 2 * 528 + 4 * 2 * 288 = 6,528 bytes = 6.375 KiB / token
//   (1.59 GiB at 256K, 3.19 GiB at 512K, 6.08 GiB at 1,000,000 tokens).
#pragma once

#include "kernels/common/tq4.cuh"

#include <cmath>
#include <cstdint>

namespace ingine::kernels::ld2 {

inline constexpr int kHeadDim = tq4::kHeadDim;                   // 128
inline constexpr int kKvHeads = tq4::kKvHeads;                   // 8
inline constexpr int kHeadCodeBytes = kHeadDim / 4;              // 32 bytes per head
inline constexpr int kMetaOffset = kKvHeads * kHeadCodeBytes;    // 256 bytes into token row
inline constexpr int kRowBytes = kMetaOffset + kKvHeads * 4;     // 288 bytes per token (18 * 16)

// Exact Lloyd-Max optimal 2-bit centroids for d=128 unit-sphere coordinates (MSE=0.1160, SNR=9.36 dB).
// Combined with +6.0..+9.2 dB cross-pass prediction gain -> 15.3..18.5 dB effective Key SNR!
inline constexpr float kMag0 = 0.4524353f;
inline constexpr float kMag1 = 1.5051565f;
inline constexpr float kBound = 0.9787959f;

inline constexpr float kCentroids[4] = {
     kMag0,  kMag1,
    -kMag0, -kMag1,
};

#ifdef __CUDACC__

// Zero-memory, zero-shuffle 2-bit centroid decode (2 ALU instructions).
__device__ __forceinline__ float centroid(std::uint32_t code) {
    const float m = (code & 1u) ? kMag1 : kMag0;
    return __uint_as_float(__float_as_uint(m) ^ ((code & 2u) << 30));
}

__device__ __forceinline__ std::uint32_t quant_code(float z) {
    const std::uint32_t neg = (z < 0.f) ? 2u : 0u;
    const std::uint32_t hi = (fabsf(z) >= kBound) ? 1u : 0u;
    return neg | hi;
}

// Closed-loop quantize & store (32 lanes x 4 floats):
//   Input `v` is the unrotated current-pass vector (4 dims/lane).
//   Reads the already-quantized anchor TQ4 vector from `anchor_codes_64` + `*anchor_scale_ptr`
//   so anchor quantization error is cancelled inside the residual!
//   On exit `v` holds the exact reconstructed rotated vector that the cache produces.
__device__ __forceinline__ void quant_store_warp32(float (&v)[4], int lane, const std::uint8_t* anchor_codes_64,
                                                   const __half* anchor_scale_ptr, std::uint8_t* codes_32,
                                                   __half2* meta_out) {
    tq4::fwht128_warp32_fwd(v, lane);
    const float lut = tq4::load_lut(lane);
    const float s0 = __half2float(*anchor_scale_ptr);
    const std::uint16_t a_packed = reinterpret_cast<const std::uint16_t*>(anchor_codes_64)[lane];
    float a[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = tq4::centroid(lut, (a_packed >> (4 * e)) & 0xfu) * s0;

    float dot = v[0] * a[0] + v[1] * a[1] + v[2] * a[2] + v[3] * a[3];
    float na = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, o);
        na += __shfl_xor_sync(0xffffffffu, na, o);
    }
    const float alpha_raw = na > 1e-12f ? fminf(4.f, fmaxf(-4.f, dot / na)) : 0.f;
    const __half h_alpha = __float2half_rn(alpha_raw);
    const float af = __half2float(h_alpha);

    float r[4];
    float sr = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        r[e] = v[e] - af * a[e];
        sr += r[e] * r[e];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sr += __shfl_xor_sync(0xffffffffu, sr, o);
    const float rms = sqrtf(sr * (1.f / float(kHeadDim)));
    const __half h_sc = __float2half_rn(rms);
    const float sc = __half2float(h_sc);
    const float inv_sc = sc > 0.f ? __fdividef(1.f, sc) : 0.f;

    std::uint32_t c[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        c[e] = quant_code(r[e] * inv_sc);
        v[e] = fmaf(sc, centroid(c[e]), af * a[e]);
    }
    codes_32[lane] = static_cast<std::uint8_t>(c[0] | (c[1] << 2) | (c[2] << 4) | (c[3] << 6));
    if (lane == 0) *meta_out = __halves2half2(h_alpha, h_sc);
}

// Unpack 8 dims of LoopDelta-TQ2 from anchor uint32 (8x4-bit) + delta uint16 (8x2-bit) -> 8 floats.
__device__ __forceinline__ void unpack8_f32(std::uint32_t a_code32, float a_eff_scale, std::uint16_t d_code16,
                                            float d_scale, float tq4_lut, float (&f)[8]) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float av = tq4::centroid(tq4_lut, (a_code32 >> (4 * e)) & 0xfu);
        const float dv = centroid((d_code16 >> (2 * e)) & 0x3u);
        f[e] = fmaf(a_eff_scale, av, d_scale * dv);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 unpack8_bf16(std::uint32_t a_code32, float a_eff_scale, std::uint16_t d_code16,
                                              float d_scale, float tq4_lut) {
    float f[8];
    unpack8_f32(a_code32, a_eff_scale, d_code16, d_scale, tq4_lut, f);
    uint4 o;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
    o.x = *reinterpret_cast<const std::uint32_t*>(&b0);
    o.y = *reinterpret_cast<const std::uint32_t*>(&b1);
    o.z = *reinterpret_cast<const std::uint32_t*>(&b2);
    o.w = *reinterpret_cast<const std::uint32_t*>(&b3);
    return o;
}
#endif

__device__ __forceinline__ uint4 unpack8_half(std::uint32_t a_code32, float a_eff_scale, std::uint16_t d_code16,
                                              float d_scale, float tq4_lut) {
    float f[8];
    unpack8_f32(a_code32, a_eff_scale, d_code16, d_scale, tq4_lut, f);
    uint4 o;
    const __half2 h0 = __floats2half2_rn(f[0], f[1]);
    const __half2 h1 = __floats2half2_rn(f[2], f[3]);
    const __half2 h2 = __floats2half2_rn(f[4], f[5]);
    const __half2 h3 = __floats2half2_rn(f[6], f[7]);
    o.x = *reinterpret_cast<const std::uint32_t*>(&h0);
    o.y = *reinterpret_cast<const std::uint32_t*>(&h1);
    o.z = *reinterpret_cast<const std::uint32_t*>(&h2);
    o.w = *reinterpret_cast<const std::uint32_t*>(&h3);
    return o;
}

#endif  // __CUDACC__

// ---- Host reference helpers (for FP64 oracle unit tests) ----
inline std::uint8_t host_quant_code(double z) {
    const std::uint8_t neg = (z < 0.0) ? 2u : 0u;
    const std::uint8_t hi = (std::fabs(z) >= double(kBound)) ? 1u : 0u;
    return static_cast<std::uint8_t>(neg | hi);
}

inline void host_encode_head(const double in[kHeadDim], const std::uint8_t anchor_codes_64[tq4::kHeadCodeBytes],
                             __half anchor_scale, std::uint8_t codes_32[kHeadCodeBytes], __half2* meta_out,
                             double recon_orig[kHeadDim]) {
    double rot[kHeadDim];
    tq4::host_rotate_fwd(in, rot);
    const double s0 = double(__half2float(anchor_scale));
    double a[kHeadDim];
    double dot = 0.0, na = 0.0;
    for (int i = 0; i < kHeadDim; i += 2) {
        const std::uint8_t b = anchor_codes_64[i / 2];
        a[i] = double(tq4::kCentroids[b & 0xfu]) * s0;
        a[i + 1] = double(tq4::kCentroids[b >> 4]) * s0;
        dot += rot[i] * a[i] + rot[i + 1] * a[i + 1];
        na += a[i] * a[i] + a[i + 1] * a[i + 1];
    }
    const float alpha_raw = na > 1e-12 ? float(std::max(-4.0, std::min(4.0, dot / na))) : 0.f;
    const __half h_alpha = __float2half_rn(alpha_raw);
    const double af = double(__half2float(h_alpha));

    double r[kHeadDim], sr = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        r[i] = rot[i] - af * a[i];
        sr += r[i] * r[i];
    }
    const __half h_sc = __float2half_rn(float(std::sqrt(sr / double(kHeadDim))));
    const double sc = double(__half2float(h_sc));
    const double inv_sc = sc > 0.0 ? 1.0 / sc : 0.0;
    *meta_out = __halves2half2(h_alpha, h_sc);

    double qrot[kHeadDim];
    for (int i = 0; i < kHeadDim; i += 4) {
        std::uint8_t packed = 0;
        for (int e = 0; e < 4; ++e) {
            const std::uint8_t c = host_quant_code(r[i + e] * inv_sc);
            packed |= static_cast<std::uint8_t>(c << (2 * e));
            qrot[i + e] = af * a[i + e] + sc * double(kCentroids[c]);
        }
        codes_32[i / 4] = packed;
    }
    if (recon_orig) tq4::host_rotate_inv(qrot, recon_orig);
}

inline void host_decode_head(const std::uint8_t anchor_codes_64[tq4::kHeadCodeBytes], __half anchor_scale,
                             const std::uint8_t codes_32[kHeadCodeBytes], __half2 meta, double out_orig[kHeadDim]) {
    const double s0 = double(__half2float(anchor_scale));
    const float2 m = __half22float2(meta);
    const double a_eff = double(m.x) * s0;
    const double sc = double(m.y);
    double qrot[kHeadDim];
    for (int i = 0; i < kHeadDim; i += 4) {
        const std::uint8_t db = codes_32[i / 4];
        for (int e = 0; e < 4; ++e) {
            const std::uint8_t ab = anchor_codes_64[(i + e) / 2];
            const std::uint8_t ac = ((i + e) & 1) ? (ab >> 4) : (ab & 0xfu);
            const std::uint8_t dc = (db >> (2 * e)) & 0x3u;
            qrot[i + e] = a_eff * double(tq4::kCentroids[ac]) + sc * double(kCentroids[dc]);
        }
    }
    tq4::host_rotate_inv(qrot, out_orig);
}

}  // namespace ingine::kernels::ld2
