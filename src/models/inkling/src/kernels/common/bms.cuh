// SealKV-inspired 16-Token Block Mean Subtraction (BMS) + Protected Sink & Recent Window codec
// for Squidling's rotated FWHT KV caches (TQ4 and LoopDelta-TQ / LD2, head_dim = 128, KV_HEADS = 8).
//
// Reference insight (arXiv:2612.02036, SealKV):
//   1. Orthogonal FWHT rotation R = H * D spreads coordinate outliers but preserves the norm of
//      per-channel offsets shared across neighboring tokens (||mu * R||_2 = ||mu||_2).
//   2. Subtracting one shared INT4 per-channel mean record per completed 16-token block in rotated
//      space removes that shared offset (~0.31 bits/elem overhead) so 4-bit TQ4 and 2-bit LD2 spend
//      their entire dynamic range on token-specific residuals.
//   3. Protecting the first kSinkToks (64) tokens and the trailing unsealed window (up to kRecentToks
//      = 64 ring slots) in exact rotated FP16 eliminates attention-sink amplification and decouples
//      block sealing from the newest (and speculatively verified / tree-compacted) tokens.
//
// Closed-loop reconstruction in rotated FWHT space (tile j = pos >> 4, sub = pos & 15):
//   - TQ4 + BMS (anchor visits):
//       y_hat_anchor(t) = mu_hat_anchor(j) + s_anchor(t) * tq4_centroid(code4(t))
//   - LD2 + BMS (looped delta visits, closed-loop over reconstructed anchor + delta BMS):
//       y_hat_delta(t)  = alpha(t) * y_hat_anchor(t) + mu_hat_delta(j) + s_delta(t) * ld2_centroid(code2(t))
//
// Mean record layout (80 bytes, 16-byte aligned, appended to each 16-token head-major tile):
//   bytes [0, 64):  128 channels x 4-bit offset-binary codes u_d in [0, 15]
//                   (low nibble = even dim, high nibble = odd dim; u = 8 encodes exact zero)
//   bytes [64, 66): 1 x FP16 scale m = max_d(|mu_d|) / 7.0; mu_hat_d = m * (float(u_d) - 8.0)
//   bytes [66, 80): 14 bytes zero padding (keeps tile sizes 16-byte aligned: TQ4=1136 B, LD2=656 B)
#pragma once

#include "kernels/common/loopdelta.cuh"
#include "kernels/common/tq4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ingine::kernels::bms {

inline constexpr int kHeadDim = tq4::kHeadDim;        // 128
inline constexpr int kKvHeads = tq4::kKvHeads;        // 8
inline constexpr int kBlockToks = 16;                 // 16-token mean-sharing block (matches sidecar tiles)
inline constexpr int kSinkTiles = 4;                  // first 4 tiles (64 tokens) protected in rotated FP16
inline constexpr int kSinkToks = kSinkTiles * kBlockToks;   // 64
inline constexpr int kRecentToks = 64;                // power-of-2 rotated-FP16 staging ring (slot = pos & 63)
inline constexpr int kRecentMask = kRecentToks - 1;   // 63

inline constexpr std::size_t kMeanCodeBytes = kHeadDim / 2;   // 64 B
inline constexpr std::size_t kMeanScaleOff = kMeanCodeBytes;  // 64
inline constexpr std::size_t kMeanRecordBytes = 80;           // 64 + 2 + 14 pad (16-byte aligned)

// 16-token head-major sealed tile layouts (16-byte aligned):
inline constexpr std::size_t kTq4TileCodes = kBlockToks * tq4::kHeadCodeBytes;  // 1024 B
inline constexpr std::size_t kTq4TileScales = kBlockToks * sizeof(__half);      //   32 B
inline constexpr std::size_t kTq4TileMeanOff = kTq4TileCodes + kTq4TileScales;  // 1056 B
inline constexpr std::size_t kTq4TileBytes = kTq4TileMeanOff + kMeanRecordBytes; // 1136 B

inline constexpr std::size_t kLd2TileCodes = kBlockToks * ld2::kHeadCodeBytes;  //  512 B
inline constexpr std::size_t kLd2TileMeta = kBlockToks * sizeof(__half2);       //   64 B
inline constexpr std::size_t kLd2TileMeanOff = kLd2TileCodes + kLd2TileMeta;    //  576 B
inline constexpr std::size_t kLd2TileBytes = kLd2TileMeanOff + kMeanRecordBytes; //  656 B

// Number of sealed tiles (indices [kSinkTiles, sealed_tile_end)) guaranteed complete for committed length `len`.
inline constexpr int sealed_tile_end_for(int committed_len) {
  return (committed_len >= kSinkToks + kBlockToks) ? (committed_len >> 4) : kSinkTiles;
}

#ifdef __CUDACC__

__device__ __forceinline__ std::uint32_t quant_mean_nibble(float mu, float inv_m) {
  const int q = __float2int_rn(mu * inv_m) + 8;
  return static_cast<std::uint32_t>(max(0, min(15, q)));
}

__device__ __forceinline__ float decode_mean_nibble(std::uint32_t u, float m) {
  return static_cast<float>(static_cast<int>(u) - 8) * m;
}

__device__ __forceinline__ void unpack8_mean(std::uint32_t code32, float m, float (&mu)[8]) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    mu[e] = decode_mean_nibble((code32 >> (4 * e)) & 0xfu, m);
  }
}

// Quantize a 128-dim block mean held across 32 lanes (4 dims/lane) into 64 B INT4 codes + 1 FP16 scale.
// On exit, `mu[0..3]` holds the exact reconstructed quantized mean `mu_hat[0..3]` so residual coding
// absorbs any mean quantization error (closed-loop BMS).
__device__ __forceinline__ void quant_store_mean_warp32(float (&mu)[4], int lane, std::uint8_t* codes_64,
                                                        __half* scale_out) {
  float amax = fmaxf(fmaxf(fabsf(mu[0]), fabsf(mu[1])), fmaxf(fabsf(mu[2]), fabsf(mu[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const __half hm = __float2half_rn(amax * (1.f / 7.f));
  const float m = __half2float(hm);
  const float inv_m = m > 0.f ? __fdividef(1.f, m) : 0.f;
  std::uint32_t u[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    u[e] = m > 0.f ? quant_mean_nibble(mu[e], inv_m) : 8u;
    mu[e] = decode_mean_nibble(u[e], m);
  }
  const std::uint16_t packed = static_cast<std::uint16_t>(u[0] | (u[1] << 4) | (u[2] << 8) | (u[3] << 12));
  reinterpret_cast<std::uint16_t*>(codes_64)[lane] = packed;
  if (lane == 0) *scale_out = hm;
}

// Quantize an ALREADY-ROTATED, mean-subtracted residual vector `v[4]` (32 lanes x 4 floats) using 4-bit TQ4.
// On exit, `v[0..3]` holds the reconstructed residual `s * centroid(code)`.
__device__ __forceinline__ void tq4_quant_store_residual_warp32(float (&v)[4], int lane, std::uint8_t* codes_64,
                                                                __half* scale_out) {
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rms = sqrtf(ss * (1.f / float(kHeadDim)));
  const __half hsc = __float2half_rn(rms);
  const float sc = __half2float(hsc);
  const float inv_sc = sc > 0.f ? __fdividef(1.f, sc) : 0.f;
  const float lut = tq4::load_lut(lane);
  std::uint32_t c[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    c[e] = tq4::quant_code(v[e] * inv_sc);
    v[e] = tq4::centroid(lut, c[e]) * sc;
  }
  const std::uint16_t packed = static_cast<std::uint16_t>(c[0] | (c[1] << 4) | (c[2] << 8) | (c[3] << 12));
  reinterpret_cast<std::uint16_t*>(codes_64)[lane] = packed;
  if (lane == 0) *scale_out = hsc;
}

// Unpack 8 dims of TQ4 + BMS -> 8 floats: f[e] = sc * tq4_centroid(code4) + m * (mean_u - 8).
__device__ __forceinline__ void unpack8_tq4_bms_f32(std::uint32_t code32, float sc, std::uint32_t mean32, float m,
                                                    float tq4_lut, float (&f)[8]) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float tv = tq4::centroid(tq4_lut, (code32 >> (4 * e)) & 0xfu);
    const float mu = decode_mean_nibble((mean32 >> (4 * e)) & 0xfu, m);
    f[e] = fmaf(sc, tv, mu);
  }
}

// Unpack 8 dims of TQ4 + BMS -> 8 FP16 (uint4).
__device__ __forceinline__ uint4 unpack8_tq4_bms_half(std::uint32_t code32, float sc, std::uint32_t mean32, float m,
                                                      float tq4_lut) {
  float f[8];
  unpack8_tq4_bms_f32(code32, sc, mean32, m, tq4_lut, f);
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

// Unpack 8 dims of LD2 + BMS -> 8 floats:
//   a[e] = a_sc * tq4_centroid(a_code) + a_mu[e]
//   f[e] = alpha * a[e] + d_sc * ld2_centroid(d_code) + d_mu[e]
//        = (alpha * a_sc) * tq4_centroid(a_code) + d_sc * ld2_centroid(d_code) + (alpha * a_mu[e] + d_mu[e])
__device__ __forceinline__ void unpack8_ld2_bms_f32(std::uint32_t a_code32, float a_sc, std::uint32_t a_mean32,
                                                    float a_m, std::uint16_t d_code16, float alpha, float d_sc,
                                                    std::uint32_t d_mean32, float d_m, float tq4_lut, float (&f)[8]) {
  const float a_eff = alpha * a_sc;
  const float am_eff = alpha * a_m;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float av = tq4::centroid(tq4_lut, (a_code32 >> (4 * e)) & 0xfu);
    const float dv = ld2::centroid((d_code16 >> (2 * e)) & 0x3u);
    const float amu = decode_mean_nibble((a_mean32 >> (4 * e)) & 0xfu, am_eff);
    const float dmu = decode_mean_nibble((d_mean32 >> (4 * e)) & 0xfu, d_m);
    f[e] = fmaf(a_eff, av, fmaf(d_sc, dv, amu + dmu));
  }
}

// Unpack 8 dims of LD2 + BMS -> 8 FP16 (uint4).
__device__ __forceinline__ uint4 unpack8_ld2_bms_half(std::uint32_t a_code32, float a_sc, std::uint32_t a_mean32,
                                                      float a_m, std::uint16_t d_code16, float alpha, float d_sc,
                                                      std::uint32_t d_mean32, float d_m, float tq4_lut) {
  float f[8];
  unpack8_ld2_bms_f32(a_code32, a_sc, a_mean32, a_m, d_code16, alpha, d_sc, d_mean32, d_m, tq4_lut, f);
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

// ---- Host FP64 reference helpers (for oracle verification) ----

inline void host_quant_mean_block(const double in_rot[kBlockToks][kHeadDim], std::uint8_t codes_64[kMeanCodeBytes],
                                  __half* scale_out, double mu_hat[kHeadDim]) {
  double mu[kHeadDim] = {};
  double amax = 0.0;
  for (int d = 0; d < kHeadDim; ++d) {
    double s = 0.0;
    for (int t = 0; t < kBlockToks; ++t) s += in_rot[t][d];
    mu[d] = s / double(kBlockToks);
    amax = std::max(amax, std::fabs(mu[d]));
  }
  const __half hm = __float2half_rn(float(amax / 7.0));
  const double m = double(__half2float(hm));
  const double inv_m = m > 0.0 ? 1.0 / m : 0.0;
  *scale_out = hm;
  for (int d = 0; d < kHeadDim; d += 2) {
    const auto q = [&](double x) -> std::uint8_t {
      if (m <= 0.0) return 8u;
      const int v = static_cast<int>(std::nearbyint(x * inv_m)) + 8;
      return static_cast<std::uint8_t>(std::max(0, std::min(15, v)));
    };
    const std::uint8_t u0 = q(mu[d]);
    const std::uint8_t u1 = q(mu[d + 1]);
    codes_64[d / 2] = static_cast<std::uint8_t>(u0 | (u1 << 4));
    mu_hat[d] = (double(int(u0) - 8)) * m;
    mu_hat[d + 1] = (double(int(u1) - 8)) * m;
  }
}

inline void host_encode_tq4_bms_tile(const double in_rot[kBlockToks][kHeadDim], std::uint8_t tile_out[kTq4TileBytes],
                                     double recon_rot[kBlockToks][kHeadDim]) {
  std::fill(tile_out, tile_out + kTq4TileBytes, std::uint8_t(0));
  __half hm{};
  double mu_hat[kHeadDim];
  host_quant_mean_block(in_rot, tile_out + kTq4TileMeanOff, &hm, mu_hat);
  std::memcpy(tile_out + kTq4TileMeanOff + kMeanScaleOff, &hm, sizeof(__half));

  for (int t = 0; t < kBlockToks; ++t) {
    double r[kHeadDim], ss = 0.0;
    for (int d = 0; d < kHeadDim; ++d) {
      r[d] = in_rot[t][d] - mu_hat[d];
      ss += r[d] * r[d];
    }
    const __half hsc = __float2half_rn(float(std::sqrt(ss / double(kHeadDim))));
    const double sc = double(__half2float(hsc));
    const double inv_sc = sc > 0.0 ? 1.0 / sc : 0.0;
    std::memcpy(tile_out + kTq4TileCodes + std::size_t(t) * sizeof(__half), &hsc, sizeof(__half));
    std::uint8_t* crow = tile_out + std::size_t(t) * tq4::kHeadCodeBytes;
    for (int d = 0; d < kHeadDim; d += 2) {
      const std::uint8_t c0 = tq4::host_quant_code(r[d] * inv_sc);
      const std::uint8_t c1 = tq4::host_quant_code(r[d + 1] * inv_sc);
      crow[d / 2] = static_cast<std::uint8_t>(c0 | (c1 << 4));
      if (recon_rot) {
        recon_rot[t][d] = mu_hat[d] + sc * double(tq4::kCentroids[c0]);
        recon_rot[t][d + 1] = mu_hat[d + 1] + sc * double(tq4::kCentroids[c1]);
      }
    }
  }
}

inline void host_decode_tq4_bms_tile(const std::uint8_t tile[kTq4TileBytes], double recon_rot[kBlockToks][kHeadDim]) {
  __half hm{};
  std::memcpy(&hm, tile + kTq4TileMeanOff + kMeanScaleOff, sizeof(__half));
  const double m = double(__half2float(hm));
  double mu_hat[kHeadDim];
  for (int d = 0; d < kHeadDim; d += 2) {
    const std::uint8_t b = tile[kTq4TileMeanOff + d / 2];
    mu_hat[d] = double(int(b & 0xfu) - 8) * m;
    mu_hat[d + 1] = double(int(b >> 4) - 8) * m;
  }
  for (int t = 0; t < kBlockToks; ++t) {
    __half hsc{};
    std::memcpy(&hsc, tile + kTq4TileCodes + std::size_t(t) * sizeof(__half), sizeof(__half));
    const double sc = double(__half2float(hsc));
    const std::uint8_t* crow = tile + std::size_t(t) * tq4::kHeadCodeBytes;
    for (int d = 0; d < kHeadDim; d += 2) {
      const std::uint8_t b = crow[d / 2];
      recon_rot[t][d] = mu_hat[d] + sc * double(tq4::kCentroids[b & 0xfu]);
      recon_rot[t][d + 1] = mu_hat[d + 1] + sc * double(tq4::kCentroids[b >> 4]);
    }
  }
}

inline void host_encode_ld2_bms_tile(const double in_rot[kBlockToks][kHeadDim],
                                     const std::uint8_t anchor_tile[kTq4TileBytes],
                                     std::uint8_t tile_out[kLd2TileBytes], double recon_rot[kBlockToks][kHeadDim]) {
  std::fill(tile_out, tile_out + kLd2TileBytes, std::uint8_t(0));
  double anchor_rot[kBlockToks][kHeadDim];
  host_decode_tq4_bms_tile(anchor_tile, anchor_rot);

  double r_all[kBlockToks][kHeadDim];
  __half alphas[kBlockToks];
  for (int t = 0; t < kBlockToks; ++t) {
    double dot = 0.0, na = 0.0;
    for (int d = 0; d < kHeadDim; ++d) {
      dot += in_rot[t][d] * anchor_rot[t][d];
      na += anchor_rot[t][d] * anchor_rot[t][d];
    }
    const float alpha_raw = na > 1e-12 ? float(std::max(-4.0, std::min(4.0, dot / na))) : 0.f;
    alphas[t] = __float2half_rn(alpha_raw);
    const double af = double(__half2float(alphas[t]));
    for (int d = 0; d < kHeadDim; ++d) r_all[t][d] = in_rot[t][d] - af * anchor_rot[t][d];
  }

  __half hm{};
  double dmu_hat[kHeadDim];
  host_quant_mean_block(r_all, tile_out + kLd2TileMeanOff, &hm, dmu_hat);
  std::memcpy(tile_out + kLd2TileMeanOff + kMeanScaleOff, &hm, sizeof(__half));

  for (int t = 0; t < kBlockToks; ++t) {
    const double af = double(__half2float(alphas[t]));
    double e[kHeadDim], sr = 0.0;
    for (int d = 0; d < kHeadDim; ++d) {
      e[d] = r_all[t][d] - dmu_hat[d];
      sr += e[d] * e[d];
    }
    const __half hsc = __float2half_rn(float(std::sqrt(sr / double(kHeadDim))));
    const double sc = double(__half2float(hsc));
    const double inv_sc = sc > 0.0 ? 1.0 / sc : 0.0;
    const __half2 meta = __halves2half2(alphas[t], hsc);
    std::memcpy(tile_out + kLd2TileCodes + std::size_t(t) * sizeof(__half2), &meta, sizeof(__half2));
    std::uint8_t* crow = tile_out + std::size_t(t) * ld2::kHeadCodeBytes;
    for (int d = 0; d < kHeadDim; d += 4) {
      std::uint8_t packed = 0;
      for (int q = 0; q < 4; ++q) {
        const std::uint8_t c = ld2::host_quant_code(e[d + q] * inv_sc);
        packed |= static_cast<std::uint8_t>(c << (2 * q));
        if (recon_rot) {
          recon_rot[t][d + q] = af * anchor_rot[t][d + q] + dmu_hat[d + q] + sc * double(ld2::kCentroids[c]);
        }
      }
      crow[d / 4] = packed;
    }
  }
}

inline void host_decode_ld2_bms_tile(const std::uint8_t anchor_tile[kTq4TileBytes],
                                     const std::uint8_t delta_tile[kLd2TileBytes],
                                     double recon_rot[kBlockToks][kHeadDim]) {
  double anchor_rot[kBlockToks][kHeadDim];
  host_decode_tq4_bms_tile(anchor_tile, anchor_rot);
  __half hm{};
  std::memcpy(&hm, delta_tile + kLd2TileMeanOff + kMeanScaleOff, sizeof(__half));
  const double m = double(__half2float(hm));
  double dmu_hat[kHeadDim];
  for (int d = 0; d < kHeadDim; d += 2) {
    const std::uint8_t b = delta_tile[kLd2TileMeanOff + d / 2];
    dmu_hat[d] = double(int(b & 0xfu) - 8) * m;
    dmu_hat[d + 1] = double(int(b >> 4) - 8) * m;
  }
  for (int t = 0; t < kBlockToks; ++t) {
    __half2 meta{};
    std::memcpy(&meta, delta_tile + kLd2TileCodes + std::size_t(t) * sizeof(__half2), sizeof(__half2));
    const float2 mf = __half22float2(meta);
    const double af = double(mf.x), sc = double(mf.y);
    const std::uint8_t* crow = delta_tile + std::size_t(t) * ld2::kHeadCodeBytes;
    for (int d = 0; d < kHeadDim; d += 4) {
      const std::uint8_t db = crow[d / 4];
      for (int q = 0; q < 4; ++q) {
        const std::uint8_t dc = (db >> (2 * q)) & 0x3u;
        recon_rot[t][d + q] = af * anchor_rot[t][d + q] + dmu_hat[d + q] + sc * double(ld2::kCentroids[dc]);
      }
    }
  }
}

}  // namespace ingine::kernels::bms
