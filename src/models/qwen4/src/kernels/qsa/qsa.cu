#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4.cuh"
#include "kernels/qsa/qsa_tc_attn.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace qwunner::kernels {
namespace {

int current_device_sm_qsa() {
  static std::array<std::atomic<int>, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  if (dev >= 0 && dev < 16) {
    const int v = cached[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return 0;
  }
  const int sm = maj * 10 + min;
  if (dev >= 0 && dev < 16) cached[static_cast<std::size_t>(dev)].store(sm, std::memory_order_relaxed);
  return sm;
}

__device__ __forceinline__ std::int32_t qsa_rope_pos(
    std::int32_t seq_pos, int token, int pair_idx, const std::int32_t* __restrict__ mrope_pos,
    std::int32_t mrope_ld, std::int32_t rope_delta) {
  if (mrope_pos != nullptr) {
    const int axis = pair_idx % 3;
    return mrope_pos[static_cast<std::int64_t>(axis) * mrope_ld + token];
  }
  return seq_pos + rope_delta;
}

inline std::size_t align256(std::size_t n) { return (n + 255ull) & ~255ull; }

struct YarnParams {
  float scale = 1.0f;
  float orig_ctx = 1048576.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;
  float mscale = 1.0f;
};

__host__ __device__ __forceinline__ YarnParams make_yarn_params(const QsaGeom& g) {
  YarnParams y;
  y.scale = g.rope_scale;
  y.orig_ctx = static_cast<float>(g.yarn_orig_ctx > 0 ? g.yarn_orig_ctx : 1048576);
  y.beta_fast = g.yarn_beta_fast;
  y.beta_slow = g.yarn_beta_slow;
  if (g.rope_scale > 1.0f) {
    y.mscale = (0.1f * logf(g.rope_scale) + 1.0f) * g.yarn_attn_factor;
  } else {
    y.mscale = 1.0f;
  }
  return y;
}

__device__ __forceinline__ void apply_neox_rope_pair(float& a, float& b, int pair_idx, int rot_dim,
                                                     int pos, float theta, YarnParams yarn) {
  // Compute RoPE frequency & phase angle in FP64 so multi-million token positions (1M..32M+)
  // never suffer FP32 phase drift (1e-7 * 3.5e6 = 0.35 rad error in FP32 vs <1e-10 rad in FP64!).
  const double d_theta = static_cast<double>(theta);
  double inv_freq =
      pow(d_theta, -2.0 * static_cast<double>(pair_idx) / static_cast<double>(rot_dim));
  double mscale = 1.0;
  if (yarn.scale > 1.0f) {
    constexpr double kTwoPi = 6.28318530717958647692;
    const double inv_2log_theta = 1.0 / (2.0 * log(d_theta));
    double low = floor(static_cast<double>(rot_dim) *
                       log(static_cast<double>(yarn.orig_ctx) /
                           (static_cast<double>(yarn.beta_fast) * kTwoPi)) *
                       inv_2log_theta);
    double high = ceil(static_cast<double>(rot_dim) *
                       log(static_cast<double>(yarn.orig_ctx) /
                           (static_cast<double>(yarn.beta_slow) * kTwoPi)) *
                       inv_2log_theta);
    if (low < 0.0) low = 0.0;
    const double max_pair = static_cast<double>((rot_dim >> 1) - 1);
    if (high > max_pair) high = max_pair;
    if (high <= low) high = low + 0.001;
    double ramp = (static_cast<double>(pair_idx) - low) / (high - low);
    ramp = fmin(fmax(ramp, 0.0), 1.0);
    inv_freq = inv_freq * ((1.0 - ramp) + ramp / static_cast<double>(yarn.scale));
    mscale = static_cast<double>(yarn.mscale);
  }
  const double ang = static_cast<double>(pos) * inv_freq;
  double sd, cd;
  sincos(ang, &sd, &cd);
  const float c = static_cast<float>(cd * mscale);
  const float s = static_cast<float>(sd * mscale);
  const float na = a * c - b * s;
  const float nb = b * c + a * s;
  a = na;
  b = nb;
}

// 1 warp per (token, head) for Q and K RMSNorm + partial NeoX RoPE (YaRN + optional 3D mRoPE).
template <int D>
__global__ void qsa_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                                        const float* __restrict__ q_norm,
                                        const float* __restrict__ k_norm,
                                        const std::int32_t* __restrict__ positions, int T,
                                        int q_heads, int kv_heads, int rot_dim, float theta,
                                        YarnParams yarn, float eps, bool gated,
                                        const std::int32_t* __restrict__ mrope_pos,
                                        std::int32_t mrope_ld,
                                        const std::int32_t* __restrict__ rope_delta_dev,
                                        __nv_bfloat16* __restrict__ q_out,
                                        __nv_bfloat16* __restrict__ k_out) {
  constexpr int kPerLane = D / 32;  // 2, 4, or 8
  const int lane = threadIdx.x & 31;
  const int total_h = q_heads + kv_heads;
  const int idx = static_cast<int>(blockIdx.x);
  const int t = idx / total_h;
  const int h_all = idx - t * total_h;
  if (t >= T) return;

  const bool is_k = (h_all >= q_heads);
  const int h = is_k ? (h_all - q_heads) : h_all;
  const int q_proj_rows = q_heads * D * (gated ? 2 : 1);
  const int qkv_rows = q_proj_rows + 2 * kv_heads * D;

  const __nv_bfloat16* src =
      is_k ? (qkv + static_cast<std::int64_t>(t) * qkv_rows + q_proj_rows + h * D)
           : (qkv + static_cast<std::int64_t>(t) * qkv_rows + h * D * (gated ? 2 : 1));
  const float* nw = is_k ? k_norm : q_norm;
  __nv_bfloat16* dst = is_k ? (k_out + (static_cast<std::int64_t>(t) * kv_heads + h) * D)
                            : (q_out + (static_cast<std::int64_t>(t) * q_heads + h) * D);

  __shared__ float buf[D];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    const float v = __bfloat162float(src[d]);
    buf[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    buf[d] = round_bf16_f(buf[d] * inv * nw[d]);
  }
  __syncwarp();

  const int pos = positions[t];
  const int rope_delta = (rope_delta_dev != nullptr) ? *rope_delta_dev : 0;
  const int half_rot = rot_dim >> 1;
  for (int p = lane; p < half_rot; p += 32) {
    float a = buf[p];
    float b = buf[p + half_rot];
    const int rpos = qsa_rope_pos(pos, t, p, mrope_pos, mrope_ld, rope_delta);
    apply_neox_rope_pair(a, b, p, rot_dim, rpos, theta, yarn);
    buf[p] = a;
    buf[p + half_rot] = b;
  }
  __syncwarp();

#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    dst[d] = __float2bfloat16_rn(buf[d]);
  }
}

template <int D>
__device__ __forceinline__ void fwht_dispatch(float (&v)[D / 32]) {
  if constexpr (D == 256) fwht_warp_256(v);
  else if constexpr (D == 128) fwht_warp_128(v);
  else fwht_warp_64(v);
}

// Deterministic 256-bit Rademacher sign pattern for signed-FWHT (R = H * D, R^T = D * H).
__device__ __forceinline__ float apply_rademacher_sign(float x, int d) {
  constexpr std::uint32_t kMask[8] = {
      0x9e3779b9u, 0x7f4a7c15u, 0xbf58476du, 0x1ce4e5b9u,
      0x94d049bbu, 0x6c62272eu, 0x517cc1b7u, 0xd1b54a35u,
  };
  const std::uint32_t bit = ((kMask[(d >> 5) & 7] >> (d & 31)) & 1u) << 31;
  return __uint_as_float(__float_as_uint(x) ^ bit);
}

// Exact Lloyd-Max optimal 4-bit Gaussian centroids (sign-magnitude: bit 3 = sign, bits 2..0 = mag 0..7).
__device__ __forceinline__ float tq4_lane_centroid(int lane) {
  constexpr float kC[16] = {
       0.1277366f,  0.3859967f,  0.6530482f,  0.9364059f,
       1.2470153f,  1.6035745f,  2.0451937f,  2.6882259f,
      -0.1277366f, -0.3859967f, -0.6530482f, -0.9364059f,
      -1.2470153f, -1.6035745f, -2.0451937f, -2.6882259f,
  };
  return kC[lane & 15];
}

__device__ __forceinline__ std::uint8_t tq4_quantize(float z) {
  const float a = fabsf(z);
  const int mag = (a > 0.2568666f) + (a > 0.5195224f) + (a > 0.7947270f) + (a > 1.0917106f) +
                  (a > 1.4252949f) + (a > 1.8243841f) + (a > 2.3667098f);
  return static_cast<std::uint8_t>((z < 0.f ? 8 : 0) | mag);
}

__device__ __forceinline__ float tq4_lookup(float my_c, int code) {
  return __shfl_sync(0xffffffffu, my_c, code & 15);
}

// Exact 2-bit standard-normal Lloyd-Max residual codebook (sign-magnitude: bit 1 = sign, bit 0 = mag).
__device__ __forceinline__ std::uint8_t ld2_quantize(float z) {
  return static_cast<std::uint8_t>((z < 0.f ? 2 : 0) | (fabsf(z) > 0.981599f ? 1 : 0));
}

__device__ __forceinline__ float ld2_dequantize(int code) {
  const float mag = (code & 1) ? 1.510418f : 0.452780f;
  return (code & 2) ? -mag : mag;
}

template <int D>
__device__ __forceinline__ void tq4_store_vec(const float (&v)[D / 32], std::int64_t slot, int lane,
                                              void* codes_base, void* scales_base) {
  constexpr int kPerLane = D / 32;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) ss = fmaf(v[i], v[i], ss);
  const float rms = sqrtf(warp_sum(ss) / static_cast<float>(D));
  const __half s_h = __float2half_rn(rms > 0.f ? rms : 1.0f);
  const float s = __half2float(s_h);
  const float inv = (rms > 0.f && s > 0.f) ? (1.0f / s) : 0.f;
  if (lane == 0) static_cast<__half*>(scales_base)[slot] = (rms > 0.f) ? s_h : __float2half_rn(0.f);

  auto* dst = static_cast<std::uint8_t*>(codes_base) + slot * (D / 2) + lane * (kPerLane / 2);
#pragma unroll
  for (int i = 0; i < kPerLane; i += 2) {
    const std::uint8_t lo = tq4_quantize(v[i] * inv);
    const std::uint8_t hi = tq4_quantize(v[i + 1] * inv);
    dst[i >> 1] = static_cast<std::uint8_t>(lo | (hi << 4));
  }
}

template <int D>
__device__ __forceinline__ void ld2_store_residual(const float (&v)[D / 32], std::int64_t slot,
                                                   int lane, float my_tq4_c,
                                                   const void* anchor_codes,
                                                   const void* anchor_scales, void* res_codes,
                                                   void* res_scales) {
  constexpr int kPerLane = D / 32;
  const float as = __half2float(static_cast<const __half*>(anchor_scales)[slot]);
  const auto* aptr =
      static_cast<const std::uint8_t*>(anchor_codes) + slot * (D / 2) + lane * (kPerLane / 2);
  float r[kPerLane];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; i += 2) {
    const std::uint8_t b = aptr[i >> 1];
    r[i] = v[i] - as * tq4_lookup(my_tq4_c, b & 0x0Fu);
    r[i + 1] = v[i + 1] - as * tq4_lookup(my_tq4_c, b >> 4);
    ss = fmaf(r[i], r[i], ss);
    ss = fmaf(r[i + 1], r[i + 1], ss);
  }
  const float rms = sqrtf(warp_sum(ss) / static_cast<float>(D));
  const __half rs_h = __float2half_rn(rms);
  const float rs = __half2float(rs_h);
  const float inv = (rs > 0.f) ? (1.0f / rs) : 0.f;
  if (lane == 0) static_cast<__half*>(res_scales)[slot] = rs_h;

  auto* rdst = static_cast<std::uint8_t*>(res_codes) + slot * (D / 4);
  if constexpr (kPerLane >= 4) {
#pragma unroll
    for (int i = 0; i < kPerLane; i += 4) {
      const std::uint8_t c0 = ld2_quantize(r[i + 0] * inv);
      const std::uint8_t c1 = ld2_quantize(r[i + 1] * inv);
      const std::uint8_t c2 = ld2_quantize(r[i + 2] * inv);
      const std::uint8_t c3 = ld2_quantize(r[i + 3] * inv);
      rdst[(lane * kPerLane + i) >> 2] =
          static_cast<std::uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
  } else {
    // D=64 (kPerLane=2): pair adjacent even/odd lanes via warp shuffle into 1 byte.
    const unsigned int pair = static_cast<unsigned int>(ld2_quantize(r[0] * inv)) |
                              (static_cast<unsigned int>(ld2_quantize(r[1] * inv)) << 2);
    const unsigned int mate = __shfl_xor_sync(0xffffffffu, pair, 1);
    if ((lane & 1) == 0) {
      rdst[lane >> 1] = static_cast<std::uint8_t>(pair | (mate << 4));
    }
  }
}

// ---------------------------------------------------------------------------
// SealKV-inspired 16-token Block Mean Subtraction (BMS) + FP16 Sink/Ring helpers for K4V4
// ---------------------------------------------------------------------------

constexpr std::size_t qsa_bms_rec_bytes(int head_dim) noexcept {
  return static_cast<std::size_t>(head_dim / 2 + head_dim / 8);  // D/2 INT4 codes + D/16 __half scales
}

template <int D>
__device__ __forceinline__ void bms_encode_and_decode(const float (&mu)[D / 32],
                                                      float (&hat_mu)[D / 32],
                                                      std::int64_t tile_slot, int lane,
                                                      void* bms_base) {
  constexpr int kPerLane = D / 32;
  constexpr int kLanesPerGrp = 16 / kPerLane;  // 2 (D=256), 4 (D=128), 8 (D=64)
  constexpr int kRecBytes = D / 2 + D / 8;

  float gmax = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) gmax = fmaxf(gmax, fabsf(mu[i]));
  if constexpr (kLanesPerGrp >= 2) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
  if constexpr (kLanesPerGrp >= 4) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
  if constexpr (kLanesPerGrp >= 8) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));

  const __half gs_h = __float2half_rn(gmax > 0.f ? (gmax / 7.5f) : 0.f);
  const float gs = __half2float(gs_h);
  const float inv_gs = (gs > 0.f) ? (1.0f / gs) : 0.f;

  auto* rec = static_cast<std::uint8_t*>(bms_base) + tile_slot * kRecBytes;
  auto* codes = rec;
  auto* scales = reinterpret_cast<__half*>(rec + (D / 2));
  if ((lane & (kLanesPerGrp - 1)) == 0) {
    scales[lane / kLanesPerGrp] = gs_h;
  }
  auto* cdst = codes + lane * (kPerLane / 2);
#pragma unroll
  for (int i = 0; i < kPerLane; i += 2) {
    const int q0 = __float2int_rn(fminf(fmaxf(mu[i] * inv_gs + 7.5f, 0.f), 15.f));
    const int q1 = __float2int_rn(fminf(fmaxf(mu[i + 1] * inv_gs + 7.5f, 0.f), 15.f));
    cdst[i >> 1] = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    hat_mu[i] = (static_cast<float>(q0) - 7.5f) * gs;
    hat_mu[i + 1] = (static_cast<float>(q1) - 7.5f) * gs;
  }
}

template <int D>
__device__ __forceinline__ void bms_load(float (&hat_mu)[D / 32], std::int64_t tile_slot, int lane,
                                         const void* bms_base) {
  constexpr int kPerLane = D / 32;
  constexpr int kLanesPerGrp = 16 / kPerLane;
  constexpr int kRecBytes = D / 2 + D / 8;

  const auto* rec = static_cast<const std::uint8_t*>(bms_base) + tile_slot * kRecBytes;
  const auto* csrc = rec + lane * (kPerLane / 2);
  const auto* scales = reinterpret_cast<const __half*>(rec + (D / 2));
  const float gs = __half2float(scales[lane / kLanesPerGrp]);
#pragma unroll
  for (int i = 0; i < kPerLane; i += 2) {
    const std::uint8_t b = csrc[i >> 1];
    hat_mu[i] = (static_cast<float>(b & 0x0F) - 7.5f) * gs;
    hat_mu[i + 1] = (static_cast<float>(b >> 4) - 7.5f) * gs;
  }
}

template <int D>
__device__ __forceinline__ void ld2_store_vec(const float (&r)[D / 32], std::int64_t slot, int lane,
                                              void* res_codes, void* res_scales) {
  constexpr int kPerLane = D / 32;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) ss = fmaf(r[i], r[i], ss);
  const float rms = sqrtf(warp_sum(ss) / static_cast<float>(D));
  const __half rs_h = __float2half_rn(rms);
  const float rs = __half2float(rs_h);
  const float inv = (rs > 0.f) ? (1.0f / rs) : 0.f;
  if (lane == 0) static_cast<__half*>(res_scales)[slot] = rs_h;

  auto* rdst = static_cast<std::uint8_t*>(res_codes) + slot * (D / 4);
  if constexpr (kPerLane >= 4) {
#pragma unroll
    for (int i = 0; i < kPerLane; i += 4) {
      const std::uint8_t c0 = ld2_quantize(r[i + 0] * inv);
      const std::uint8_t c1 = ld2_quantize(r[i + 1] * inv);
      const std::uint8_t c2 = ld2_quantize(r[i + 2] * inv);
      const std::uint8_t c3 = ld2_quantize(r[i + 3] * inv);
      rdst[(lane * kPerLane + i) >> 2] =
          static_cast<std::uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
  } else {
    const unsigned int pair = static_cast<unsigned int>(ld2_quantize(r[0] * inv)) |
                              (static_cast<unsigned int>(ld2_quantize(r[1] * inv)) << 2);
    const unsigned int mate = __shfl_xor_sync(0xffffffffu, pair, 1);
    if ((lane & 1) == 0) {
      rdst[lane >> 1] = static_cast<std::uint8_t>(pair | (mate << 4));
    }
  }
}

template <int D>
__device__ __forceinline__ void load_tq4_reconstructed(float (&out)[D / 32], std::int64_t slot,
                                                       int lane, float my_c, const void* codes,
                                                       const void* scales,
                                                       const float (&bms_mu)[D / 32]) {
  constexpr int kPerLane = D / 32;
  const float s = __half2float(static_cast<const __half*>(scales)[slot]);
  const auto* ptr =
      static_cast<const std::uint8_t*>(codes) + slot * (D / 2) + lane * (kPerLane / 2);
#pragma unroll
  for (int i = 0; i < kPerLane; i += 2) {
    const std::uint8_t b = ptr[i >> 1];
    out[i] = bms_mu[i] + s * tq4_lookup(my_c, b & 0x0Fu);
    out[i + 1] = bms_mu[i + 1] + s * tq4_lookup(my_c, b >> 4);
  }
}

// Seals 16 rotated FP16 K/V vectors (from either ring or SMEM buffer) into BMS + TQ4/LD2.
template <int D, bool FromRing>
__device__ __forceinline__ void seal_k4v4_tile_impl(const QsaKvCache& cache, int tile_id, int kh,
                                                    int lane, const __half* smem_k,
                                                    const __half* smem_v) {
  constexpr int kPerLane = D / 32;
  const int p_base = tile_id * kQsaBmsTile;
  const int phys_tile = (cache.tile_to_slot != nullptr) ? cache.tile_to_slot[tile_id] : tile_id;
  if (phys_tile < 0) return;
  const int phys_base = phys_tile * kQsaBmsTile;
  const std::int64_t tile_slot = static_cast<std::int64_t>(phys_tile) * cache.kv_heads + kh;
  const bool ld2 = (cache.is_loop_delta && cache.anchor_k != nullptr && cache.anchor_v != nullptr);
  const float my_c = ld2 ? tq4_lane_centroid(lane) : 0.f;

  float anc_mu_k[kPerLane], anc_mu_v[kPerLane];
  if (ld2) {
    bms_load<D>(anc_mu_k, tile_slot, lane, cache.anchor_bms_k);
    bms_load<D>(anc_mu_v, tile_slot, lane, cache.anchor_bms_v);
  }

  auto load_rot_j = [&](int j, float (&kv)[kPerLane], float (&vv)[kPerLane]) {
    if constexpr (FromRing) {
      const int rpos = (p_base + j) & (kQsaRingToks - 1);
      const std::int64_t rslot = static_cast<std::int64_t>(rpos) * cache.kv_heads + kh;
      const auto* rk = static_cast<const __half*>(cache.ring_k) + rslot * D + lane * kPerLane;
      const auto* rv = static_cast<const __half*>(cache.ring_v) + rslot * D + lane * kPerLane;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        kv[i] = __half2float(rk[i]);
        vv[i] = __half2float(rv[i]);
      }
    } else {
      const auto* rk = smem_k + static_cast<std::int64_t>(j) * D + lane * kPerLane;
      const auto* rv = smem_v + static_cast<std::int64_t>(j) * D + lane * kPerLane;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        kv[i] = __half2float(rk[i]);
        vv[i] = __half2float(rv[i]);
      }
    }
  };

  float mu_k[kPerLane], mu_v[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    mu_k[i] = 0.f;
    mu_v[i] = 0.f;
  }

  for (int j = 0; j < kQsaBmsTile; ++j) {
    float kv[kPerLane], vv[kPerLane];
    load_rot_j(j, kv, vv);
    if (ld2) {
      const std::int64_t slot = static_cast<std::int64_t>(phys_base + j) * cache.kv_heads + kh;
      float ak[kPerLane], av[kPerLane];
      load_tq4_reconstructed<D>(ak, slot, lane, my_c, cache.anchor_k, cache.anchor_k_scale, anc_mu_k);
      load_tq4_reconstructed<D>(av, slot, lane, my_c, cache.anchor_v, cache.anchor_v_scale, anc_mu_v);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        mu_k[i] += kv[i] - ak[i];
        mu_v[i] += vv[i] - av[i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        mu_k[i] += kv[i];
        mu_v[i] += vv[i];
      }
    }
  }
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    mu_k[i] *= (1.0f / static_cast<float>(kQsaBmsTile));
    mu_v[i] *= (1.0f / static_cast<float>(kQsaBmsTile));
  }

  float hat_mu_k[kPerLane], hat_mu_v[kPerLane];
  bms_encode_and_decode<D>(mu_k, hat_mu_k, tile_slot, lane, cache.bms_k);
  bms_encode_and_decode<D>(mu_v, hat_mu_v, tile_slot, lane, cache.bms_v);

  for (int j = 0; j < kQsaBmsTile; ++j) {
    const std::int64_t slot = static_cast<std::int64_t>(phys_base + j) * cache.kv_heads + kh;
    float kv[kPerLane], vv[kPerLane];
    load_rot_j(j, kv, vv);
    if (ld2) {
      float ak[kPerLane], av[kPerLane];
      load_tq4_reconstructed<D>(ak, slot, lane, my_c, cache.anchor_k, cache.anchor_k_scale, anc_mu_k);
      load_tq4_reconstructed<D>(av, slot, lane, my_c, cache.anchor_v, cache.anchor_v_scale, anc_mu_v);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        kv[i] = (kv[i] - ak[i]) - hat_mu_k[i];
        vv[i] = (vv[i] - av[i]) - hat_mu_v[i];
      }
      ld2_store_vec<D>(kv, slot, lane, cache.k, cache.k_scale);
      ld2_store_vec<D>(vv, slot, lane, cache.v, cache.v_scale);
    } else {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        kv[i] -= hat_mu_k[i];
        vv[i] -= hat_mu_v[i];
      }
      tq4_store_vec<D>(kv, slot, lane, cache.k, cache.k_scale);
      tq4_store_vec<D>(vv, slot, lane, cache.v, cache.v_scale);
    }
  }
}

__device__ __forceinline__ int qsa_logical_cap(const QsaKvCache& c) {
  return (c.logical_capacity_tokens > 0) ? c.logical_capacity_tokens : c.capacity_tokens;
}

// Decode / Verify (T <= 16) Stage 1: rotate K & V into FP16 sink (pos < 64) and FP16 64-slot ring.
template <int D>
__global__ void qsa_k4v4_stage_kernel(QsaKvCache cache, const __nv_bfloat16* __restrict__ k_in,
                                      const __nv_bfloat16* __restrict__ v_base, int v_ld,
                                      const std::int32_t* __restrict__ positions, int T) {
  constexpr int kPerLane = D / 32;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int t = idx / cache.kv_heads;
  const int kh = idx - t * cache.kv_heads;
  if (t >= T) return;

  const int pos = positions[t];
  if (pos < 0 || pos >= qsa_logical_cap(cache)) return;

  const __nv_bfloat16* k_src = k_in + (static_cast<std::int64_t>(t) * cache.kv_heads + kh) * D;
  const __nv_bfloat16* v_src = v_base + static_cast<std::int64_t>(t) * v_ld + kh * D;
  float kv[kPerLane], vv[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    kv[i] = apply_rademacher_sign(__bfloat162float(k_src[d]), d);
    vv[i] = apply_rademacher_sign(__bfloat162float(v_src[d]), d);
  }
  fwht_dispatch<D>(kv);
  fwht_dispatch<D>(vv);

  if (pos < kQsaSinkToks) {
    const std::int64_t sslot = static_cast<std::int64_t>(pos) * cache.kv_heads + kh;
    auto* sk = static_cast<__half*>(cache.sink_k) + sslot * D + lane * kPerLane;
    auto* sv = static_cast<__half*>(cache.sink_v) + sslot * D + lane * kPerLane;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      sk[i] = __float2half_rn(kv[i]);
      sv[i] = __float2half_rn(vv[i]);
    }
  } else {
    const int rpos = pos & (kQsaRingToks - 1);
    const std::int64_t rslot = static_cast<std::int64_t>(rpos) * cache.kv_heads + kh;
    auto* rk = static_cast<__half*>(cache.ring_k) + rslot * D + lane * kPerLane;
    auto* rv = static_cast<__half*>(cache.ring_v) + rslot * D + lane * kPerLane;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      rk[i] = __float2half_rn(kv[i]);
      rv[i] = __float2half_rn(vv[i]);
    }
  }
}

// Decode / Verify (T <= 16) Stage 2: CUDA-graph-safe on-device tile sealing (at most 2 tiles).
template <int D>
__global__ void qsa_k4v4_seal_decode_kernel(QsaKvCache cache,
                                            const std::int32_t* __restrict__ positions, int T) {
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int local_tile = idx / cache.kv_heads;
  const int kh = idx - local_tile * cache.kv_heads;

  const int p0 = positions[0];
  const int p_end = positions[T - 1];
  const int first_tile = max(kQsaSinkToks / kQsaBmsTile, p0 >> 4);
  const int last_tile = ((p_end + 1) >> 4) - 1;
  const int tile_id = first_tile + local_tile;
  if (tile_id > last_tile || tile_id * kQsaBmsTile + kQsaBmsTile > qsa_logical_cap(cache)) return;

  seal_k4v4_tile_impl<D, true>(cache, tile_id, kh, lane, nullptr, nullptr);
}

// Prefill (T > 16) Stage P1: write sink tokens (pos < 64) and leading partial-tile tokens to ring.
template <int D>
__global__ void qsa_k4v4_prefill_sink_lead_kernel(QsaKvCache cache,
                                                  const __nv_bfloat16* __restrict__ k_in,
                                                  const __nv_bfloat16* __restrict__ v_base,
                                                  int v_ld,
                                                  const std::int32_t* __restrict__ positions,
                                                  int T) {
  constexpr int kPerLane = D / 32;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int t = idx / cache.kv_heads;
  const int kh = idx - t * cache.kv_heads;
  if (t >= T) return;

  const int p0 = positions[0];
  const int p_end = positions[T - 1];
  const int tail_start = (p_end + 1) & ~(kQsaBmsTile - 1);
  const int pos = positions[t];
  if (pos < 0 || pos >= qsa_logical_cap(cache)) return;

  const bool is_sink = (pos < kQsaSinkToks);
  const int lead_tile = p0 >> 4;
  const bool has_lead_complete =
      (p0 >= kQsaSinkToks) && ((p0 & (kQsaBmsTile - 1)) != 0) &&
      ((lead_tile + 1) * kQsaBmsTile <= tail_start);
  const bool is_lead = has_lead_complete && (pos < (lead_tile + 1) * kQsaBmsTile);
  if (!is_sink && !is_lead) return;

  const __nv_bfloat16* k_src = k_in + (static_cast<std::int64_t>(t) * cache.kv_heads + kh) * D;
  const __nv_bfloat16* v_src = v_base + static_cast<std::int64_t>(t) * v_ld + kh * D;
  float kv[kPerLane], vv[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    kv[i] = apply_rademacher_sign(__bfloat162float(k_src[d]), d);
    vv[i] = apply_rademacher_sign(__bfloat162float(v_src[d]), d);
  }
  fwht_dispatch<D>(kv);
  fwht_dispatch<D>(vv);

  if (is_sink) {
    const std::int64_t sslot = static_cast<std::int64_t>(pos) * cache.kv_heads + kh;
    auto* sk = static_cast<__half*>(cache.sink_k) + sslot * D + lane * kPerLane;
    auto* sv = static_cast<__half*>(cache.sink_v) + sslot * D + lane * kPerLane;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      sk[i] = __float2half_rn(kv[i]);
      sv[i] = __float2half_rn(vv[i]);
    }
  } else {
    const int rpos = pos & (kQsaRingToks - 1);
    const std::int64_t rslot = static_cast<std::int64_t>(rpos) * cache.kv_heads + kh;
    auto* rk = static_cast<__half*>(cache.ring_k) + rslot * D + lane * kPerLane;
    auto* rv = static_cast<__half*>(cache.ring_v) + rslot * D + lane * kPerLane;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      rk[i] = __float2half_rn(kv[i]);
      rv[i] = __float2half_rn(vv[i]);
    }
  }
}

// Prefill (T > 16) Stage P2: seal the leading partial tile from ring before tail scatter.
template <int D>
__global__ void qsa_k4v4_prefill_seal_lead_kernel(QsaKvCache cache,
                                                  const std::int32_t* __restrict__ positions,
                                                  int T) {
  const int lane = threadIdx.x & 31;
  const int kh = static_cast<int>(blockIdx.x);
  if (kh >= cache.kv_heads) return;

  const int p0 = positions[0];
  const int p_end = positions[T - 1];
  const int tail_start = (p_end + 1) & ~(kQsaBmsTile - 1);
  const int lead_tile = p0 >> 4;
  if (p0 < kQsaSinkToks || (p0 & (kQsaBmsTile - 1)) == 0) return;
  if ((lead_tile + 1) * kQsaBmsTile > tail_start ||
      (lead_tile + 1) * kQsaBmsTile > qsa_logical_cap(cache)) {
    return;
  }
  seal_k4v4_tile_impl<D, true>(cache, lead_tile, kh, lane, nullptr, nullptr);
}

// Prefill (T > 16) Stage P3: seal all complete full tiles contained in this chunk directly via SMEM.
template <int D>
__global__ void qsa_k4v4_prefill_seal_full_kernel(QsaKvCache cache,
                                                  const __nv_bfloat16* __restrict__ k_in,
                                                  const __nv_bfloat16* __restrict__ v_base,
                                                  int v_ld,
                                                  const std::int32_t* __restrict__ positions,
                                                  int T) {
  constexpr int kPerLane = D / 32;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int local_tile = idx / cache.kv_heads;
  const int kh = idx - local_tile * cache.kv_heads;

  const int p0 = positions[0];
  const int p_end = positions[T - 1];
  const int tail_start = (p_end + 1) & ~(kQsaBmsTile - 1);
  const int first_full = max(kQsaSinkToks / kQsaBmsTile, (p0 + kQsaBmsTile - 1) >> 4);
  const int tile_id = first_full + local_tile;
  const int p_base = tile_id * kQsaBmsTile;
  if (p_base + kQsaBmsTile > tail_start || p_base + kQsaBmsTile > qsa_logical_cap(cache)) return;

  const int t_base = p_base - p0;
  if (t_base < 0 || t_base + kQsaBmsTile > T) return;

  __shared__ __half smem_k[kQsaBmsTile * D];
  __shared__ __half smem_v[kQsaBmsTile * D];

  for (int j = 0; j < kQsaBmsTile; ++j) {
    const int t = t_base + j;
    const __nv_bfloat16* k_src = k_in + (static_cast<std::int64_t>(t) * cache.kv_heads + kh) * D;
    const __nv_bfloat16* v_src = v_base + static_cast<std::int64_t>(t) * v_ld + kh * D;
    float kv[kPerLane], vv[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane * kPerLane + i;
      kv[i] = apply_rademacher_sign(__bfloat162float(k_src[d]), d);
      vv[i] = apply_rademacher_sign(__bfloat162float(v_src[d]), d);
    }
    fwht_dispatch<D>(kv);
    fwht_dispatch<D>(vv);
    auto* sk = smem_k + static_cast<std::int64_t>(j) * D + lane * kPerLane;
    auto* sv = smem_v + static_cast<std::int64_t>(j) * D + lane * kPerLane;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      sk[i] = __float2half_rn(kv[i]);
      sv[i] = __float2half_rn(vv[i]);
    }
  }
  __syncwarp();
  seal_k4v4_tile_impl<D, false>(cache, tile_id, kh, lane, smem_k, smem_v);
}

// Prefill (T > 16) Stage P4: scatter ONLY the final unsealed tail (<16 tokens) into ring.
template <int D>
__global__ void qsa_k4v4_prefill_tail_kernel(QsaKvCache cache,
                                             const __nv_bfloat16* __restrict__ k_in,
                                             const __nv_bfloat16* __restrict__ v_base, int v_ld,
                                             const std::int32_t* __restrict__ positions, int T) {
  constexpr int kPerLane = D / 32;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int j = idx / cache.kv_heads;
  const int kh = idx - j * cache.kv_heads;

  const int p0 = positions[0];
  const int p_end = positions[T - 1];
  const int tail_start = max(kQsaSinkToks, (p_end + 1) & ~(kQsaBmsTile - 1));
  const int pos = tail_start + j;
  if (pos > p_end || pos < p0 || pos >= qsa_logical_cap(cache)) return;
  const int t = pos - p0;
  if (t < 0 || t >= T) return;

  const __nv_bfloat16* k_src = k_in + (static_cast<std::int64_t>(t) * cache.kv_heads + kh) * D;
  const __nv_bfloat16* v_src = v_base + static_cast<std::int64_t>(t) * v_ld + kh * D;
  float kv[kPerLane], vv[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    kv[i] = apply_rademacher_sign(__bfloat162float(k_src[d]), d);
    vv[i] = apply_rademacher_sign(__bfloat162float(v_src[d]), d);
  }
  fwht_dispatch<D>(kv);
  fwht_dispatch<D>(vv);

  const int rpos = pos & (kQsaRingToks - 1);
  const std::int64_t rslot = static_cast<std::int64_t>(rpos) * cache.kv_heads + kh;
  auto* rk = static_cast<__half*>(cache.ring_k) + rslot * D + lane * kPerLane;
  auto* rv = static_cast<__half*>(cache.ring_v) + rslot * D + lane * kPerLane;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    rk[i] = __float2half_rn(kv[i]);
    rv[i] = __float2half_rn(vv[i]);
  }
}

// 1 warp per (token, kv_head): appends K and V into BF16, K8V8, K8V4, or K4V4 (+ LoopDelta-2) cache.
template <int D, model::KvFormat Fmt>
__global__ void qsa_kv_append_kernel(QsaKvCache cache, const __nv_bfloat16* __restrict__ k_in,
                                     const __nv_bfloat16* __restrict__ v_base, int v_ld,
                                     const std::int32_t* __restrict__ positions, int T) {
  constexpr int kPerLane = D / 32;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int t = idx / cache.kv_heads;
  const int kh = idx - t * cache.kv_heads;
  if (t >= T) return;

  const int pos = positions[t];
  if (pos < 0 || pos >= qsa_logical_cap(cache)) return;

  const __nv_bfloat16* k_src = k_in + (static_cast<std::int64_t>(t) * cache.kv_heads + kh) * D;
  const __nv_bfloat16* v_src = v_base + static_cast<std::int64_t>(t) * v_ld + kh * D;
  const std::int64_t slot = static_cast<std::int64_t>(pos) * cache.kv_heads + kh;

  if constexpr (Fmt == model::KvFormat::BF16) {
    auto* k_dst = static_cast<__nv_bfloat16*>(cache.k) + slot * D;
    auto* v_dst = static_cast<__nv_bfloat16*>(cache.v) + slot * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane * kPerLane + i;
      k_dst[d] = k_src[d];
      v_dst[d] = v_src[d];
    }
  } else if constexpr (Fmt == model::KvFormat::K4V4) {
    // TurboQuant-4 signed-FWHT 4-bit K & V (or LoopDelta-2 2-bit closed-loop residual on loop passes).
    float kv[kPerLane], vv[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane * kPerLane + i;
      kv[i] = apply_rademacher_sign(__bfloat162float(k_src[d]), d);
      vv[i] = apply_rademacher_sign(__bfloat162float(v_src[d]), d);
    }
    fwht_dispatch<D>(kv);
    fwht_dispatch<D>(vv);
    if (cache.is_loop_delta && cache.anchor_k != nullptr && cache.anchor_v != nullptr) {
      const float my_c = tq4_lane_centroid(lane);
      ld2_store_residual<D>(kv, slot, lane, my_c, cache.anchor_k, cache.anchor_k_scale, cache.k,
                            cache.k_scale);
      ld2_store_residual<D>(vv, slot, lane, my_c, cache.anchor_v, cache.anchor_v_scale, cache.v,
                            cache.v_scale);
    } else {
      tq4_store_vec<D>(kv, slot, lane, cache.k, cache.k_scale);
      tq4_store_vec<D>(vv, slot, lane, cache.v, cache.v_scale);
    }
  } else {

  // K: FWHT + FP8-E4M3 per-head scaled.
  float kv[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) kv[i] = __bfloat162float(k_src[lane * kPerLane + i]);
  fwht_dispatch<D>(kv);

  float kmax = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) kmax = fmaxf(kmax, fabsf(kv[i]));
  kmax = warp_max(kmax);
  const __half ks_h = __float2half_rn(kmax > 0.f ? (kmax / 448.0f) : 1.0f);
  const float ks = __half2float(ks_h);
  const float kinv = (ks > 0.f) ? (1.0f / ks) : 0.f;
  if (lane == 0) static_cast<__half*>(cache.k_scale)[slot] = ks_h;
  auto* k_dst = static_cast<std::uint8_t*>(cache.k) + slot * D;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    k_dst[lane * kPerLane + i] = float_to_fp8_e4m3(fminf(fmaxf(kv[i] * kinv, -448.0f), 448.0f));
  }

  // V: FWHT + either FP8-E4M3 (K8V8) or NVFP4 group-16 (K8V4).
  float vv[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) vv[i] = __bfloat162float(v_src[lane * kPerLane + i]);
  fwht_dispatch<D>(vv);

  if constexpr (Fmt == model::KvFormat::K8V8) {
    float vmax = 0.f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) vmax = fmaxf(vmax, fabsf(vv[i]));
    vmax = warp_max(vmax);
    const __half vs_h = __float2half_rn(vmax > 0.f ? (vmax / 448.0f) : 1.0f);
    const float vs = __half2float(vs_h);
    const float vinv = (vs > 0.f) ? (1.0f / vs) : 0.f;
    if (lane == 0) static_cast<__half*>(cache.v_scale)[slot] = vs_h;
    auto* v_dst = static_cast<std::uint8_t*>(cache.v) + slot * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      v_dst[lane * kPerLane + i] = float_to_fp8_e4m3(fminf(fmaxf(vv[i] * vinv, -448.0f), 448.0f));
    }
  } else {
    // K8V4: group-16 NVFP4 (works cleanly for D=256 (2 lanes/group), D=128 (4 lanes/group), D=64 (8 lanes/group)).
    __shared__ float vbuf[D];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) vbuf[lane * kPerLane + i] = vv[i];
    __syncwarp();
    constexpr int kGroups = D / 16;
    auto* v_dst = static_cast<std::uint8_t*>(cache.v) + slot * (D / 2);
    auto* vs_dst = static_cast<std::uint8_t*>(cache.v_scale) + slot * kGroups;
    if (lane < kGroups) {
      const float* gptr = vbuf + lane * 16;
      float gmax = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) gmax = fmaxf(gmax, fabsf(gptr[i]));
      const std::uint8_t s_fp8 = float_to_fp8_e4m3(fminf(gmax / 6.0f, 448.0f));
      vs_dst[lane] = s_fp8;
      const float eff_s = fp8_e4m3_to_float(s_fp8);
      const float inv = (eff_s > 0.f) ? (1.0f / eff_s) : 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v_dst[lane * 8 + i] = nvfp4_pack_f2_byte(gptr[2 * i] * inv, gptr[2 * i + 1] * inv);
      }
    }
  }
  }  // else (non-BF16)
}

// Fused Q/K RMSNorm + RoPE + KV-cache append for BF16 / K8V8 / K8V4 in one launch!
// Eliminates global k_scratch round-trip and saves 1 kernel launch per QSA layer.
// Uses Warps=1 for decode (T <= 8, max SM spread) and Warps=8 for prefill (T > 8, 8x fewer CTAs).
template <int D, model::KvFormat Fmt, int Warps>
__global__ __launch_bounds__(Warps * 32, Warps == 1 ? 8 : 4) void qsa_qk_norm_rope_kv_append_kernel(
    QsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, const std::int32_t* __restrict__ positions, int T,
    int q_heads, int kv_heads, int rot_dim, float theta, YarnParams yarn, float eps, bool gated,
    const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, __nv_bfloat16* __restrict__ q_out) {
  constexpr int kPerLane = D / 32;
  __shared__ float s_buf[Warps][D];

  const int warp = (Warps == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int units_per_tok = q_heads + 2 * kv_heads;
  const int unit = (Warps == 1) ? static_cast<int>(blockIdx.x)
                                : (static_cast<int>(blockIdx.x) * Warps + warp);
  if (unit >= T * units_per_tok) return;

  const int t = unit / units_per_tok;
  const int sub = unit - t * units_per_tok;
  const int q_proj_rows = q_heads * D * (gated ? 2 : 1);
  const int qkv_rows = q_proj_rows + 2 * kv_heads * D;
  const int pos = positions[t];

  // V heads: directly quantize / copy V from qkv into cache.v (no norm or RoPE).
  if (sub >= q_heads + kv_heads) {
    if (pos < 0 || pos >= qsa_logical_cap(cache)) return;
    const int kh = sub - (q_heads + kv_heads);
    const std::int64_t slot = static_cast<std::int64_t>(pos) * kv_heads + kh;
    const __nv_bfloat16* v_src =
        qkv + static_cast<std::int64_t>(t) * qkv_rows + q_proj_rows + (kv_heads + kh) * D;
    if constexpr (Fmt == model::KvFormat::BF16) {
      auto* v_dst = static_cast<__nv_bfloat16*>(cache.v) + slot * D;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const int d = lane * kPerLane + i;
        v_dst[d] = v_src[d];
      }
    } else {
      float vv[kPerLane];
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) vv[i] = __bfloat162float(v_src[lane * kPerLane + i]);
      fwht_dispatch<D>(vv);
      if constexpr (Fmt == model::KvFormat::K8V8) {
        float vmax = 0.f;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) vmax = fmaxf(vmax, fabsf(vv[i]));
        vmax = warp_max(vmax);
        const __half vs_h = __float2half_rn(vmax > 0.f ? (vmax / 448.0f) : 1.0f);
        const float vs = __half2float(vs_h);
        const float vinv = (vs > 0.f) ? (1.0f / vs) : 0.f;
        if (lane == 0) static_cast<__half*>(cache.v_scale)[slot] = vs_h;
        auto* v_dst = static_cast<std::uint8_t*>(cache.v) + slot * D;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
          v_dst[lane * kPerLane + i] =
              float_to_fp8_e4m3(fminf(fmaxf(vv[i] * vinv, -448.0f), 448.0f));
        }
      } else {
        // K8V4 NVFP4 group-16 V
        float* vbuf = s_buf[warp];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) vbuf[lane * kPerLane + i] = vv[i];
        __syncwarp();
        constexpr int kGroups = D / 16;
        auto* v_dst = static_cast<std::uint8_t*>(cache.v) + slot * (D / 2);
        auto* vs_dst = static_cast<std::uint8_t*>(cache.v_scale) + slot * kGroups;
        if (lane < kGroups) {
          const float* gptr = vbuf + lane * 16;
          float gmax = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) gmax = fmaxf(gmax, fabsf(gptr[i]));
          const std::uint8_t s_fp8 = float_to_fp8_e4m3(fminf(gmax / 6.0f, 448.0f));
          vs_dst[lane] = s_fp8;
          const float eff_s = fp8_e4m3_to_float(s_fp8);
          const float inv = (eff_s > 0.f) ? (1.0f / eff_s) : 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v_dst[lane * 8 + i] = nvfp4_pack_f2_byte(gptr[2 * i] * inv, gptr[2 * i + 1] * inv);
          }
        }
      }
    }
    return;
  }

  // Q or K head: RMSNorm + partial NeoX RoPE (YaRN + optional 3D mRoPE).
  const bool is_k = (sub >= q_heads);
  const int h = is_k ? (sub - q_heads) : sub;
  const __nv_bfloat16* src =
      is_k ? (qkv + static_cast<std::int64_t>(t) * qkv_rows + q_proj_rows + h * D)
           : (qkv + static_cast<std::int64_t>(t) * qkv_rows + h * D * (gated ? 2 : 1));
  const float* nw = is_k ? k_norm : q_norm;
  float* buf = s_buf[warp];

  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    const float v = __bfloat162float(src[d]);
    buf[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    buf[d] = round_bf16_f(buf[d] * inv * nw[d]);
  }
  __syncwarp();

  const int rope_delta = (rope_delta_dev != nullptr) ? *rope_delta_dev : 0;
  const int half_rot = rot_dim >> 1;
  for (int p = lane; p < half_rot; p += 32) {
    float a = buf[p];
    float b = buf[p + half_rot];
    const int rpos = qsa_rope_pos(pos, t, p, mrope_pos, mrope_ld, rope_delta);
    apply_neox_rope_pair(a, b, p, rot_dim, rpos, theta, yarn);
    buf[p] = a;
    buf[p + half_rot] = b;
  }
  __syncwarp();

  if (!is_k) {
    __nv_bfloat16* dst = q_out + (static_cast<std::int64_t>(t) * q_heads + h) * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane * kPerLane + i;
      dst[d] = __float2bfloat16_rn(buf[d]);
    }
    return;
  }

  // K head: directly append rotated/quantized K into KV cache (zero k_scratch round-trip!).
  if (pos < 0 || pos >= qsa_logical_cap(cache)) return;
  const std::int64_t slot = static_cast<std::int64_t>(pos) * kv_heads + h;
  if constexpr (Fmt == model::KvFormat::BF16) {
    auto* k_dst = static_cast<__nv_bfloat16*>(cache.k) + slot * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane * kPerLane + i;
      k_dst[d] = __float2bfloat16_rn(buf[d]);
    }
  } else {
    float kv[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) kv[i] = round_bf16_f(buf[lane * kPerLane + i]);
    fwht_dispatch<D>(kv);
    float kmax = 0.f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) kmax = fmaxf(kmax, fabsf(kv[i]));
    kmax = warp_max(kmax);
    const __half ks_h = __float2half_rn(kmax > 0.f ? (kmax / 448.0f) : 1.0f);
    const float ks = __half2float(ks_h);
    const float kinv = (ks > 0.f) ? (1.0f / ks) : 0.f;
    if (lane == 0) static_cast<__half*>(cache.k_scale)[slot] = ks_h;
    auto* k_dst = static_cast<std::uint8_t*>(cache.k) + slot * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      k_dst[lane * kPerLane + i] =
          float_to_fp8_e4m3(fminf(fmaxf(kv[i] * kinv, -448.0f), 448.0f));
    }
  }
}

// =================================================================================================
// Parallel Indexer Prepare (8 warps/CTA): SingleCta for T <= 16 (zero extra ring launch),
// Multi-CTA + 256-thread ring update for T > 16 (~100x faster prefill prepare!).
// =================================================================================================

constexpr int kIdxPrepWarps = 8;

template <model::IdxFormat Fmt>
__device__ __forceinline__ void idx_prepare_one_row(
    int row, const __nv_bfloat16* __restrict__ idx_qk, std::int32_t p0, int T, int idx_heads,
    int idx_dim, int block_sz, int rot_dim, float theta, YarnParams yarn, float eps,
    const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld, std::int32_t rope_delta,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ ring, void* __restrict__ block_keys,
    __nv_bfloat16* __restrict__ q_idx, float* buf, int lane) {
  const int query_rows = T * idx_heads;
  const int idx_rows = (idx_heads + 1) * idx_dim;
  const int half_rot = rot_dim >> 1;

  if (row < query_rows) {
    const int t = row / idx_heads;
    const int h = row - t * idx_heads;
    const __nv_bfloat16* src = idx_qk + static_cast<std::int64_t>(t) * idx_rows + h * idx_dim;
    __nv_bfloat16* dst = q_idx + static_cast<std::int64_t>(row) * idx_dim;
    float ss = 0.f;
    for (int d = lane; d < idx_dim; d += 32) {
      const float v = __bfloat162float(src[d]);
      buf[d] = v;
      ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(idx_dim) + eps);
    for (int d = lane; d < idx_dim; d += 32) {
      buf[d] = round_bf16_f(buf[d] * inv * q_norm[d]);
    }
    __syncwarp();
    const int pos = p0 + t;
    for (int p = lane; p < half_rot; p += 32) {
      float a = buf[p], b = buf[p + half_rot];
      const int rpos = qsa_rope_pos(pos, t, p, mrope_pos, mrope_ld, rope_delta);
      apply_neox_rope_pair(a, b, p, rot_dim, rpos, theta, yarn);
      buf[p] = a;
      buf[p + half_rot] = b;
    }
    __syncwarp();
    for (int d = lane; d < idx_dim; d += 32) dst[d] = __float2bfloat16_rn(buf[d]);
    return;
  }

  const int b = (p0 / block_sz) + (row - query_rows);
  const int block_end = (p0 + T) / block_sz;
  if (b >= block_end) return;
  const int blk_p0 = b * block_sz;
  const int k_off = idx_heads * idx_dim;

  float ss = 0.f;
  for (int d = lane; d < idx_dim; d += 32) {
    float sum = 0.f;
    for (int j = 0; j < block_sz; ++j) {
      const int pos = blk_p0 + j;
      const __nv_bfloat16* raw =
          (pos >= p0) ? (idx_qk + static_cast<std::int64_t>(pos - p0) * idx_rows + k_off)
                      : (ring + (pos & 15) * idx_dim);
      sum += __bfloat162float(raw[d]);
    }
    const float avg = round_bf16_f(sum / static_cast<float>(block_sz));
    buf[d] = avg;
    ss = fmaf(avg, avg, ss);
  }
  ss = warp_sum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(idx_dim) + eps);
  for (int d = lane; d < idx_dim; d += 32) {
    buf[d] = round_bf16_f(buf[d] * inv * k_norm[d]);
  }
  __syncwarp();
  const int blk_mrope_idx = (blk_p0 >= p0) ? (blk_p0 - p0) : T;
  for (int i = lane; i < half_rot; i += 32) {
    float a = buf[i], bv = buf[i + half_rot];
    const int rpos = qsa_rope_pos(blk_p0, blk_mrope_idx, i, mrope_pos, mrope_ld, rope_delta);
    apply_neox_rope_pair(a, bv, i, rot_dim, rpos, theta, yarn);
    buf[i] = a;
    buf[i + half_rot] = bv;
  }
  __syncwarp();

  if constexpr (Fmt == model::IdxFormat::Q4_0) {
    const int n_groups = idx_dim >> 5;
    const std::size_t stride =
        static_cast<std::size_t>(idx_dim >> 1) + static_cast<std::size_t>(n_groups) * 2ull;
    auto* rec = static_cast<std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * stride;
    auto* scales = reinterpret_cast<__half*>(rec + (idx_dim >> 1));
    for (int g = 0; g < n_groups; ++g) {
      const float v = buf[g * 32 + lane];
      const float gmax = warp_max(fabsf(v));
      const __half s_h = __float2half_rn(gmax > 0.f ? (gmax / 7.0f) : 0.0f);
      const float s = __half2float(s_h);
      const float ginv = (gmax > 0.f && s > 0.f) ? (1.0f / s) : 0.0f;
      int q = static_cast<int>(rintf(v * ginv));
      q = max(-7, min(7, q)) + 8;
      const int q_hi = __shfl_xor_sync(0xffffffffu, q, 1);
      if ((lane & 1) == 0) {
        rec[g * 16 + (lane >> 1)] = static_cast<std::uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
      }
      if (lane == 0) scales[g] = s_h;
    }
  } else if constexpr (Fmt == model::IdxFormat::FP8) {
    float bmax = 0.f;
    for (int d = lane; d < idx_dim; d += 32) bmax = fmaxf(bmax, fabsf(buf[d]));
    bmax = warp_max(bmax);
    const __half bs_h = __float2half_rn(bmax > 0.f ? (bmax / 448.0f) : 1.0f);
    const float bs = __half2float(bs_h);
    const float binv = (bmax > 0.f && bs > 0.f) ? (1.0f / bs) : 0.f;
    auto* rec = static_cast<std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * (idx_dim + 4);
    for (int d = lane; d < idx_dim; d += 32) {
      rec[d] = float_to_fp8_e4m3(fminf(fmaxf(buf[d] * binv, -448.0f), 448.0f));
    }
    if (lane == 0) {
      *reinterpret_cast<__half*>(rec + idx_dim) = (bmax > 0.f) ? bs_h : __float2half_rn(0.f);
    }
  } else {
    auto* bdst = static_cast<__nv_bfloat16*>(block_keys) + static_cast<std::int64_t>(b) * idx_dim;
    for (int d = lane; d < idx_dim; d += 32) bdst[d] = __float2bfloat16_rn(buf[d]);
  }
}

__device__ __forceinline__ void idx_ring_update_impl(const __nv_bfloat16* __restrict__ idx_qk,
                                                     std::int32_t p0, int T, int idx_heads,
                                                     int idx_dim, __nv_bfloat16* __restrict__ ring,
                                                     int tid, int threads) {
  const int first = max(0, T - 16);
  const int idx_rows = (idx_heads + 1) * idx_dim;
  const int k_off = idx_heads * idx_dim;
  const int total = (T - first) * idx_dim;
  for (int u = tid; u < total; u += threads) {
    const int tok = first + (u / idx_dim);
    const int d = u - (tok - first) * idx_dim;
    ring[((p0 + tok) & 15) * idx_dim + d] = idx_qk[static_cast<std::int64_t>(tok) * idx_rows + k_off + d];
  }
}

template <model::IdxFormat Fmt, bool SingleCta>
__global__ __launch_bounds__(kIdxPrepWarps * 32) void indexer_prepare_parallel_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, const std::int32_t* __restrict__ positions, int T,
    int idx_heads, int idx_dim, int block_sz, int rot_dim, float theta, YarnParams yarn, float eps,
    const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, __nv_bfloat16* __restrict__ ring,
    void* __restrict__ block_keys, __nv_bfloat16* __restrict__ q_idx) {
  __shared__ float s_buf[kIdxPrepWarps][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::int32_t p0 = positions[0];
  const std::int32_t rope_delta = (rope_delta_dev != nullptr) ? *rope_delta_dev : 0;
  const int rows = T * idx_heads + ((p0 + T) / block_sz - p0 / block_sz);
  if constexpr (SingleCta) {
    for (int r = warp; r < rows; r += kIdxPrepWarps) {
      idx_prepare_one_row<Fmt>(r, idx_qk, p0, T, idx_heads, idx_dim, block_sz, rot_dim, theta, yarn,
                               eps, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                               block_keys, q_idx, s_buf[warp], lane);
    }
    __syncthreads();
    idx_ring_update_impl(idx_qk, p0, T, idx_heads, idx_dim, ring, tid, kIdxPrepWarps * 32);
  } else {
    const int r = static_cast<int>(blockIdx.x) * kIdxPrepWarps + warp;
    if (r < rows) {
      idx_prepare_one_row<Fmt>(r, idx_qk, p0, T, idx_heads, idx_dim, block_sz, rot_dim, theta, yarn,
                               eps, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                               block_keys, q_idx, s_buf[warp], lane);
    }
  }
}

__global__ __launch_bounds__(256) void indexer_ring_update_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, const std::int32_t* __restrict__ positions, int T,
    int idx_heads, int idx_dim, __nv_bfloat16* __restrict__ ring) {
  idx_ring_update_impl(idx_qk, positions[0], T, idx_heads, idx_dim, ring,
                       static_cast<int>(threadIdx.x), 256);
}

// =================================================================================================
// Exact Fused Multi-Token QSA Indexer + 8-Bit Radix Top-K (+ Optional EXPAND / Head Bonus / Shared)
// =================================================================================================
// - Fixed ~9.0 MiB workspace regardless of max_ctx (4K..32M+ tokens!).
// - Fixed 256-CTA persistent grid-stride scan: 100% CUDA-Graph safe & <2 us at short context.
// - Shares block_keys DRAM loads across all T<=8 verify/prefill tokens (up to 8x less bandwidth!).
// - 4-pass 8-bit MSB radix top-K (zero single-thread scans, bit-exact IEEE-754 + lowest-id ties!).

struct IdxWsLayout {
  float* seed_scores;       // [8, kQsaIndexerSeedBlocks]  (1.0 MiB)
  std::int32_t* cand_idx;   // [8, kQsaIndexerMaxCand]     (4.0 MiB)
  float* cand_val;          // [8, kQsaIndexerMaxCand]     (4.0 MiB)
  float* thresh;            // [8]
  unsigned int* cand_cnt;   // [8]
  unsigned int* overflow;   // [8]
};

inline IdxWsLayout parse_idx_ws(void* base) noexcept {
  auto* p = static_cast<std::uint8_t*>(base);
  IdxWsLayout ws{};
  ws.seed_scores = reinterpret_cast<float*>(p);
  p += align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * kQsaIndexerSeedBlocks * sizeof(float));
  ws.cand_idx = reinterpret_cast<std::int32_t*>(p);
  p += align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * kQsaIndexerMaxCand * sizeof(std::int32_t));
  ws.cand_val = reinterpret_cast<float*>(p);
  p += align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * kQsaIndexerMaxCand * sizeof(float));
  ws.thresh = reinterpret_cast<float*>(p);
  p += align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * sizeof(float));
  ws.cand_cnt = reinterpret_cast<unsigned int*>(p);
  p += align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * sizeof(unsigned int));
  ws.overflow = reinterpret_cast<unsigned int*>(p);
  return ws;
}

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
  if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f to +0.0f
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(std::uint32_t o) {
  const std::uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

// Maps sample idx in [0, kQsaIndexerSeedBlocks) -> strictly distinct block b in [0, nb_hi).
// Requires nb_hi > kQsaIndexerSeedBlocks. Covers 4K head + 12K recent tail + 16K uniform middle.
__device__ __forceinline__ int seed_block_id(int idx, int nb_hi) {
  constexpr int kHead = 4096;
  constexpr int kTail = 12288;
  constexpr int kMid = kQsaIndexerSeedBlocks - kHead - kTail;  // 16384
  if (idx < kHead) return idx;
  if (idx < kHead + kTail) return (nb_hi - kTail) + (idx - kHead);
  const int mid_span = nb_hi - kHead - kTail;
  return kHead + static_cast<int>((static_cast<std::int64_t>(idx - (kHead + kTail)) * mid_span) / kMid);
}

// Ultra-fast __dp4a (INT8xINT4) Q4_0 indexer scan for idx_dim == 128:
// - 4 threads per block (1 thread per 32-elem group -> 8 blocks per warp, 2 shuffles instead of 4!)
// - Quantizes q_idx[0..T_eff-1, 0..H-1, 0..127] ONCE per CTA into 4 KiB SMEM (int8 even/odd pairs)
// - Unpacks Q4_0 nibbles with 2 bitwise ops + 8 __dp4a instructions per (token, head) -> 330 TOPS on primary GPU!
// - Works on sm_75, sm_89, and sm_120a (100% CUDA-Graph safe, 72 B/blk zero-padding alignment!).
template <int ScanMode, int FixedT>
__global__ void __launch_bounds__(256)
    indexer_scan_q4_dp4a_kernel(const __nv_bfloat16* __restrict__ q_idx,
                                const void* __restrict__ block_keys,
                                const std::int32_t* __restrict__ positions, int T_eff, int idx_heads,
                                int block_sz, int top_blocks, float head_bonus, IdxWsLayout ws) {
  __shared__ int s_nb[kQsaIndexerScoreBatch];
  __shared__ float s_thresh[kQsaIndexerScoreBatch];
  __shared__ unsigned int s_ovf[kQsaIndexerScoreBatch];
  __shared__ int s_nb_hi;
  __shared__ int s_any_active;

  const int tid = static_cast<int>(threadIdx.x);
  const int Tn = (FixedT > 0) ? FixedT : T_eff;
  if (tid == 0) {
    int hi = 0;
    int any_ovf = 0;
    for (int t = 0; t < Tn; ++t) {
      const int nb = (positions[t] + 1) / block_sz;
      s_nb[t] = nb;
      if (nb > hi) hi = nb;
      if constexpr (ScanMode == 1 || ScanMode == 2) s_thresh[t] = ws.thresh[t];
      if constexpr (ScanMode == 2) {
        const unsigned int o = ws.overflow[t];
        s_ovf[t] = o;
        if (o) any_ovf = 1;
      }
    }
    s_nb_hi = hi;
    if constexpr (ScanMode == 0) s_any_active = (hi > top_blocks) ? 1 : 0;
    else if constexpr (ScanMode == 1) s_any_active = (hi > kQsaIndexerSeedBlocks) ? 1 : 0;
    else s_any_active = (hi > kQsaIndexerSeedBlocks && any_ovf) ? 1 : 0;
  }
  __syncthreads();
  if (!s_any_active) return;

  // Quantize q_idx [Tn, H<=4, 4 groups x 32] into SMEM packed int8 even/odd words + group scale & bias.
  // Layout indexed by [g][t][h] so all 4 group lanes hit distinct banks!
  constexpr int kMaxH = 4;
  constexpr int kMaxT = (FixedT > 0) ? FixedT : kQsaIndexerScoreBatch;
  __shared__ int s_qe[4][kMaxT][kMaxH][4];
  __shared__ int s_qo[4][kMaxT][kMaxH][4];
  __shared__ float s_qs[4][kMaxT][kMaxH];
  __shared__ int s_qb[4][kMaxT][kMaxH];

  const int total_thg = Tn * idx_heads * 4;
  for (int idx = tid; idx < total_thg; idx += 256) {
    const int g = idx & 3;
    const int th = idx >> 2;
    const int h = th % idx_heads;
    const int t = th / idx_heads;
    const __nv_bfloat16* qp = q_idx + ((t * idx_heads + h) * 128 + g * 32);
    float qv[32];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      qv[i] = __bfloat162float(qp[i]);
      amax = fmaxf(amax, fabsf(qv[i]));
    }
    const float sc = (amax > 0.f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
    s_qs[g][t][h] = sc;
    int sum_q = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      std::uint32_t pe = 0u, po = 0u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int qe = max(-127, min(127, static_cast<int>(rintf(qv[j * 8 + k * 2] * inv))));
        const int qo = max(-127, min(127, static_cast<int>(rintf(qv[j * 8 + k * 2 + 1] * inv))));
        sum_q += qe + qo;
        pe |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qe))) << (k * 8));
        po |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qo))) << (k * 8));
      }
      s_qe[g][t][h][j] = static_cast<int>(pe);
      s_qo[g][t][h][j] = static_cast<int>(po);
    }
    s_qb[g][t][h] = sum_q * 8;
  }
  __syncthreads();

  const int nb_hi = s_nb_hi;
  const bool is_seeded_p1 = (ScanMode == 0 && nb_hi > kQsaIndexerSeedBlocks);
  const int n_work = is_seeded_p1 ? kQsaIndexerSeedBlocks : nb_hi;
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane & 3;               // group 0..3 within 128-dim block
  const int blk_in_warp = lane >> 2;    // 0..7 -> 8 blocks per warp!
  const unsigned mask4 = 0xFu << (blk_in_warp * 4);
  const std::uint64_t pol = l2_evict_first_policy();
  constexpr std::size_t kStride = 72;   // 64B nibbles + 8B scales (8B-aligned!)

  // Cache thresholds & nb in registers for zero SMEM reads in emit!
  int r_nb[kMaxT];
  float r_th[kMaxT];
  unsigned int r_ovf[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (t < Tn) {
      r_nb[t] = s_nb[t];
      if constexpr (ScanMode == 1 || ScanMode == 2) r_th[t] = s_thresh[t];
      if constexpr (ScanMode == 2) r_ovf[t] = s_ovf[t];
    }
  }

  const int step = static_cast<int>(gridDim.x) * 64;  // 8 warps * 8 blocks/warp
  const int start_base = (static_cast<int>(blockIdx.x) * 8 + warp) * 8;
  for (int wi_base = start_base; wi_base < n_work; wi_base += step) {
    const int wi = wi_base + blk_in_warp;
    const bool valid_w = (wi < n_work);
    const int b = valid_w ? (is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi) : 0;
    const auto* rec =
        static_cast<const std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * kStride;
    // 2 aligned uint2 loads = 16 bytes = 32 nibbles for group g (100% 8B-aligned on 72B records!).
    const uint2 u0 = ldg_stream_u2(rec + g * 16, pol);
    const uint2 u1 = ldg_stream_u2(rec + g * 16 + 8, pol);
    const float k_sc = __half2float(reinterpret_cast<const __half*>(rec + 64)[g]);
    const int ke0 = static_cast<int>(u0.x & 0x0F0F0F0Fu);
    const int ko0 = static_cast<int>((u0.x >> 4) & 0x0F0F0F0Fu);
    const int ke1 = static_cast<int>(u0.y & 0x0F0F0F0Fu);
    const int ko1 = static_cast<int>((u0.y >> 4) & 0x0F0F0F0Fu);
    const int ke2 = static_cast<int>(u1.x & 0x0F0F0F0Fu);
    const int ko2 = static_cast<int>((u1.x >> 4) & 0x0F0F0F0Fu);
    const int ke3 = static_cast<int>(u1.y & 0x0F0F0F0Fu);
    const int ko3 = static_cast<int>((u1.y >> 4) & 0x0F0F0F0Fu);

#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (FixedT == 0 && t >= Tn) break;
      float total = 0.f, max_h = 0.f;
#pragma unroll
      for (int h = 0; h < kMaxH; ++h) {
        if (h >= idx_heads) break;
        int acc = 0;
        acc = __dp4a(s_qe[g][t][h][0], ke0, acc);
        acc = __dp4a(s_qo[g][t][h][0], ko0, acc);
        acc = __dp4a(s_qe[g][t][h][1], ke1, acc);
        acc = __dp4a(s_qo[g][t][h][1], ko1, acc);
        acc = __dp4a(s_qe[g][t][h][2], ke2, acc);
        acc = __dp4a(s_qo[g][t][h][2], ko2, acc);
        acc = __dp4a(s_qe[g][t][h][3], ke3, acc);
        acc = __dp4a(s_qo[g][t][h][3], ko3, acc);
        float dot = static_cast<float>(acc - s_qb[g][t][h]) * (s_qs[g][t][h] * k_sc);
        dot += __shfl_xor_sync(mask4, dot, 2);
        dot += __shfl_xor_sync(mask4, dot, 1);
        const float v = fmaxf(dot, 0.f);
        total += v;
        max_h = fmaxf(max_h, v);
      }
      if (g == 0 && valid_w) {
        const float score = (total + head_bonus * max_h) * kInvSqrt128;
        if constexpr (ScanMode == 0) {
          if (is_seeded_p1) {
            ws.seed_scores[static_cast<std::size_t>(t) * kQsaIndexerSeedBlocks + wi] =
                (b < r_nb[t]) ? score : -1e30f;
          } else if (b < r_nb[t]) {
            ws.seed_scores[static_cast<std::size_t>(t) * kQsaIndexerSeedBlocks + b] = score;
          }
        } else {
          if constexpr (ScanMode == 2) {
            if (!r_ovf[t]) continue;
          }
          if (b < r_nb[t] && r_nb[t] > top_blocks) {
            const float th = r_th[t];
            if ((th > 0.0f) ? (score >= th) : (score > 0.0f)) {
              const unsigned int slot = atomicAdd(&ws.cand_cnt[t], 1u);
              if (slot < static_cast<unsigned int>(kQsaIndexerMaxCand)) {
                ws.cand_idx[static_cast<std::size_t>(t) * kQsaIndexerMaxCand + slot] = b;
                ws.cand_val[static_cast<std::size_t>(t) * kQsaIndexerMaxCand + slot] = score;
              } else {
                ws.overflow[t] = 1u;
              }
            }
          }
        }
      }
    }
  }
}

// Helper: compute exact scores for all T_eff tokens on one block key `b` loaded ONCE into registers!
// Specialized for Q4_0 (half-warp = 16 lanes/block, 2 blocks/warp when idx_dim == 128),
// FP8 (warp = 32 lanes/block, coalesced 128B load), and BF16 (warp = 32 lanes/block, 256B load).
template <model::IdxFormat Fmt, int ScanMode>
__global__ void __launch_bounds__(256)
    indexer_scan_kernel(const __nv_bfloat16* __restrict__ q_idx,
                        const void* __restrict__ block_keys,
                        const std::int32_t* __restrict__ positions, int T_eff, int idx_heads,
                        int idx_dim, int block_sz, int top_blocks, float head_bonus,
                        IdxWsLayout ws) {
  // ScanMode: 0 = Pass 1 (direct if nb_hi <= SeedBlocks, else seed sample),
  //           1 = Pass 2 (full filter scan when nb_hi > SeedBlocks),
  //           2 = Pass 2b (overflow rescue re-scan ONLY for tokens with ws.overflow[t] != 0).
  __shared__ int s_nb[kQsaIndexerScoreBatch];
  __shared__ float s_thresh[kQsaIndexerScoreBatch];
  __shared__ unsigned int s_ovf[kQsaIndexerScoreBatch];
  __shared__ int s_nb_hi;
  __shared__ int s_any_active;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    int hi = 0;
    int any_ovf = 0;
    for (int t = 0; t < T_eff; ++t) {
      const int nb = (positions[t] + 1) / block_sz;
      s_nb[t] = nb;
      if (nb > hi) hi = nb;
      if constexpr (ScanMode == 1 || ScanMode == 2) {
        s_thresh[t] = ws.thresh[t];
      }
      if constexpr (ScanMode == 2) {
        const unsigned int o = ws.overflow[t];
        s_ovf[t] = o;
        if (o) any_ovf = 1;
      }
    }
    s_nb_hi = hi;
    if constexpr (ScanMode == 0) {
      s_any_active = (hi > top_blocks) ? 1 : 0;
    } else if constexpr (ScanMode == 1) {
      s_any_active = (hi > kQsaIndexerSeedBlocks) ? 1 : 0;
    } else {
      s_any_active = (hi > kQsaIndexerSeedBlocks && any_ovf) ? 1 : 0;
    }
  }
  __syncthreads();
  if (!s_any_active) return;

  const int nb_hi = s_nb_hi;
  const bool is_seeded_p1 = (ScanMode == 0 && nb_hi > kQsaIndexerSeedBlocks);
  const int n_work = is_seeded_p1 ? kQsaIndexerSeedBlocks : nb_hi;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_dim));

  // Cache q_idx [T_eff, idx_heads, idx_dim] in shared memory (16 KiB for T<=8, H=4, D=128).
  constexpr int kMaxSmemQ = kQsaIndexerScoreBatch * 512;  // 4096 floats = 16 KiB
  __shared__ float s_q[kMaxSmemQ];
  const int q_per_tok = idx_heads * idx_dim;
  const bool use_smem_q = (q_per_tok <= 512 && T_eff <= kQsaIndexerScoreBatch);
  if (use_smem_q) {
    const int total_q = T_eff * q_per_tok;
    for (int i = tid; i < total_q; i += blockDim.x) {
      s_q[i] = __bfloat162float(q_idx[i]);
    }
    __syncthreads();
  }

  auto load_q = [&](int t, int h, int d) -> float {
    const int off = (t * idx_heads + h) * idx_dim + d;
    return use_smem_q ? s_q[off] : __bfloat162float(q_idx[off]);
  };

  auto emit_score = [&](int t, int work_idx, int b, float score) {
    if constexpr (ScanMode == 0) {
      if (is_seeded_p1) {
        ws.seed_scores[static_cast<std::size_t>(t) * kQsaIndexerSeedBlocks + work_idx] =
            (b < s_nb[t]) ? score : -1e30f;
      } else if (b < s_nb[t]) {
        ws.seed_scores[static_cast<std::size_t>(t) * kQsaIndexerSeedBlocks + b] = score;
      }
    } else {
      if constexpr (ScanMode == 2) {
        if (!s_ovf[t]) return;
      }
      if (b >= s_nb[t] || s_nb[t] <= top_blocks) return;
      const float th = s_thresh[t];
      const bool pass = (th > 0.0f) ? (score >= th) : (score > 0.0f);
      if (pass) {
        const unsigned int slot = atomicAdd(&ws.cand_cnt[t], 1u);
        if (slot < static_cast<unsigned int>(kQsaIndexerMaxCand)) {
          ws.cand_idx[static_cast<std::size_t>(t) * kQsaIndexerMaxCand + slot] = b;
          ws.cand_val[static_cast<std::size_t>(t) * kQsaIndexerMaxCand + slot] = score;
        } else {
          ws.overflow[t] = 1u;
        }
      }
    }
  };

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::uint64_t pol = l2_evict_first_policy();

  if constexpr (Fmt == model::IdxFormat::Q4_0) {
    const int n_groups = idx_dim >> 5;
    const std::size_t stride =
        static_cast<std::size_t>(idx_dim >> 1) + static_cast<std::size_t>(n_groups) * 2ull;
    if (idx_dim == 128) {
      // Ultra-fast 16-lane half-warp per block (2 blocks per warp, 100% coalesced 72B records!).
      const int sub = lane & 15;
      const int blk_in_warp = lane >> 4;
      const unsigned mask16 = blk_in_warp ? 0xFFFF0000u : 0x0000FFFFu;
      const int group = sub >> 2;
      const int d0 = sub * 8;
      const int step = static_cast<int>(gridDim.x) * 16;  // 8 warps * 2 blocks/warp
      const int start_base = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
      for (int wi_base = start_base; wi_base < n_work; wi_base += step) {
        const int wi = wi_base + blk_in_warp;
        const bool valid_w = (wi < n_work);
        const int b = valid_w ? (is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi) : 0;
        const auto* rec =
            static_cast<const std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * stride;
        const std::uint32_t w = ldg_stream_u32(rec + sub * 4, pol);
        const float sc =
            __half2float(reinterpret_cast<const __half*>(rec + 64)[group]);
        float kv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kv[i] = static_cast<float>(static_cast<int>((w >> (i * 4)) & 0xFu) - 8) * sc;
        }
        for (int t = 0; t < T_eff; ++t) {
          float total = 0.f, max_h = 0.f;
          for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(load_q(t, h, d0 + i), kv[i], dot);
            dot += __shfl_xor_sync(mask16, dot, 8);
            dot += __shfl_xor_sync(mask16, dot, 4);
            dot += __shfl_xor_sync(mask16, dot, 2);
            dot += __shfl_xor_sync(mask16, dot, 1);
            const float v = fmaxf(dot, 0.f);
            total += v;
            max_h = fmaxf(max_h, v);
          }
          if (sub == 0 && valid_w) {
            emit_score(t, wi, b, (total + head_bonus * max_h) * inv_sqrt_d);
          }
        }
      }
    } else {
      // General Q4_0 path for arbitrary multiple-of-32 idx_dim.
      const int step = static_cast<int>(gridDim.x) * 8;
      const int start = static_cast<int>(blockIdx.x) * 8 + warp;
      for (int wi = start; wi < n_work; wi += step) {
        const int b = is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi;
        const auto* rec =
            static_cast<const std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * stride;
        const auto* scales = reinterpret_cast<const __half*>(rec + (idx_dim >> 1));
        for (int t = 0; t < T_eff; ++t) {
          float total = 0.f, max_h = 0.f;
          for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.f;
            for (int d = lane; d < idx_dim; d += 32) {
              const std::uint8_t byte = rec[d >> 1];
              const int nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
              const float kv = static_cast<float>(nib - 8) * __half2float(scales[d >> 5]);
              dot = fmaf(load_q(t, h, d), kv, dot);
            }
            const float v = fmaxf(warp_sum(dot), 0.f);
            total += v;
            max_h = fmaxf(max_h, v);
          }
          if (lane == 0) emit_score(t, wi, b, (total + head_bonus * max_h) * inv_sqrt_d);
        }
      }
    }
  } else if constexpr (Fmt == model::IdxFormat::FP8) {
    const std::size_t stride = static_cast<std::size_t>(idx_dim + 4);
    const int step = static_cast<int>(gridDim.x) * 8;
    const int start = static_cast<int>(blockIdx.x) * 8 + warp;
    if (idx_dim == 128) {
      // Coalesced 128-byte cache-line load per warp (4 FP8 bytes/lane), reused across all T_eff tokens!
      for (int wi = start; wi < n_work; wi += step) {
        const int b = is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi;
        const auto* rec =
            static_cast<const std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * stride;
        const std::uint32_t w = ldg_stream_u32(rec + lane * 4, pol);
        const float bscale = __half2float(*reinterpret_cast<const __half*>(rec + 128));
        const float2 k0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(w & 0xFFFFu));
        const float2 k1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(w >> 16));
        const int d0 = lane * 4;
        for (int t = 0; t < T_eff; ++t) {
          float total = 0.f, max_h = 0.f;
          for (int h = 0; h < idx_heads; ++h) {
            float dot = fmaf(load_q(t, h, d0 + 0), k0.x, 0.f);
            dot = fmaf(load_q(t, h, d0 + 1), k0.y, dot);
            dot = fmaf(load_q(t, h, d0 + 2), k1.x, dot);
            dot = fmaf(load_q(t, h, d0 + 3), k1.y, dot);
            const float v = fmaxf(warp_sum(dot) * bscale, 0.f);
            total += v;
            max_h = fmaxf(max_h, v);
          }
          if (lane == 0) emit_score(t, wi, b, (total + head_bonus * max_h) * inv_sqrt_d);
        }
      }
    } else {
      for (int wi = start; wi < n_work; wi += step) {
        const int b = is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi;
        const auto* rec =
            static_cast<const std::uint8_t*>(block_keys) + static_cast<std::int64_t>(b) * stride;
        const float bscale = __half2float(*reinterpret_cast<const __half*>(rec + idx_dim));
        for (int t = 0; t < T_eff; ++t) {
          float total = 0.f, max_h = 0.f;
          for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.f;
            for (int d = lane; d < idx_dim; d += 32) {
              dot = fmaf(load_q(t, h, d), fp8_e4m3_to_float(rec[d]), dot);
            }
            const float v = fmaxf(warp_sum(dot) * bscale, 0.f);
            total += v;
            max_h = fmaxf(max_h, v);
          }
          if (lane == 0) emit_score(t, wi, b, (total + head_bonus * max_h) * inv_sqrt_d);
        }
      }
    }
  } else {
    // BF16 block keys: coalesced uint2 (4 BF16 = 8B/lane = 256B/warp) reused across all T_eff tokens!
    const int step = static_cast<int>(gridDim.x) * 8;
    const int start = static_cast<int>(blockIdx.x) * 8 + warp;
    if (idx_dim == 128) {
      for (int wi = start; wi < n_work; wi += step) {
        const int b = is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi;
        const auto* kb =
            static_cast<const __nv_bfloat16*>(block_keys) + static_cast<std::int64_t>(b) * 128;
        const uint2 w = ldg_stream_u2(kb + lane * 4, pol);
        const float2 k0 = bf16x2_to_float2(w.x);
        const float2 k1 = bf16x2_to_float2(w.y);
        const int d0 = lane * 4;
        for (int t = 0; t < T_eff; ++t) {
          float total = 0.f, max_h = 0.f;
          for (int h = 0; h < idx_heads; ++h) {
            float dot = fmaf(load_q(t, h, d0 + 0), k0.x, 0.f);
            dot = fmaf(load_q(t, h, d0 + 1), k0.y, dot);
            dot = fmaf(load_q(t, h, d0 + 2), k1.x, dot);
            dot = fmaf(load_q(t, h, d0 + 3), k1.y, dot);
            const float v = fmaxf(warp_sum(dot), 0.f);
            total += v;
            max_h = fmaxf(max_h, v);
          }
          if (lane == 0) emit_score(t, wi, b, (total + head_bonus * max_h) * inv_sqrt_d);
        }
      }
    } else {
      for (int wi = start; wi < n_work; wi += step) {
        const int b = is_seeded_p1 ? seed_block_id(wi, nb_hi) : wi;
        const auto* kb =
            static_cast<const __nv_bfloat16*>(block_keys) + static_cast<std::int64_t>(b) * idx_dim;
        for (int t = 0; t < T_eff; ++t) {
          float total = 0.f, max_h = 0.f;
          for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.f;
            for (int d = lane; d < idx_dim; d += 32) {
              dot = fmaf(load_q(t, h, d), __bfloat162float(kb[d]), dot);
            }
            const float v = fmaxf(warp_sum(dot), 0.f);
            total += v;
            max_h = fmaxf(max_h, v);
          }
          if (lane == 0) emit_score(t, wi, b, (total + head_bonus * max_h) * inv_sqrt_d);
        }
      }
    }
  }
}

// 8-warp Tensor-Core BF16 decode/batch indexer scorer (idx_dim=128, idx_heads=4, T<=8, sm_80+).
// Splits each 64-block tile across all 8 warps (8 blocks/warp) with double-buffered cp.async!
template <int kM16Tiles>
__global__ __launch_bounds__(256, 2) void indexer_score_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, int T_eff, int block_sz, int top_blocks,
    IdxWsLayout ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  constexpr int kTileBlocks = 64;
  constexpr int kStride = 128 + 8;  // 136 halves = 272 B (bank-conflict-free ldmatrix)
  __shared__ __align__(16) __nv_bfloat16 tiles[2][kTileBlocks * kStride];
  __shared__ int s_nb[kQsaIndexerScoreBatch];
  __shared__ int s_nb_hi;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) {
    int hi = 0;
    for (int t = 0; t < T_eff; ++t) {
      const int nb = (positions[t] + 1) / block_sz;
      s_nb[t] = nb;
      if (nb > hi) hi = nb;
    }
    s_nb_hi = hi;
  }
  __syncthreads();
  const int nb_hi = s_nb_hi;
  if (nb_hi <= top_blocks) return;

  const bool is_seeded = (nb_hi > kQsaIndexerSeedBlocks);
  const int n_work = is_seeded ? kQsaIndexerSeedBlocks : nb_hi;
  const int total_tiles = (n_work + kTileBlocks - 1) / kTileBlocks;
  const int tiles_per_cta = (total_tiles + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
  const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
  const int tile_last = min(tile_first + tiles_per_cta, total_tiles);
  if (tile_first >= tile_last) return;

  const int g = lane >> 2;
  const int c = lane & 3;
  unsigned a[kM16Tiles][8][4];
#pragma unroll
  for (int m = 0; m < kM16Tiles; ++m) {
    const int row0 = m * 16 + g;
    const int row1 = row0 + 8;
    const bool ok0 = row0 < T_eff * 4;
    const bool ok1 = row1 < T_eff * 4;
    const auto* q0 =
        reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(ok0 ? row0 : 0) * 128);
    const auto* q1 =
        reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(ok1 ? row1 : 0) * 128);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int col = ks * 8 + c;
      a[m][ks][0] = ok0 ? q0[col] : 0u;
      a[m][ks][1] = ok1 ? q1[col] : 0u;
      a[m][ks][2] = ok0 ? q0[col + 4] : 0u;
      a[m][ks][3] = ok1 ? q1[col + 4] : 0u;
    }
  }

  auto load_tile = [&](__nv_bfloat16* dst, int tile_id) {
    const int wi_base = tile_id * kTileBlocks;
    constexpr int kChunks = kTileBlocks * (128 / 8);  // 1024 chunks of 16B = 4 per thread
#pragma unroll
    for (int i = 0; i < kChunks / 256; ++i) {
      const int chunk = tid + i * 256;
      const int row = chunk >> 4;
      const int col = (chunk & 15) * 8;
      const int wi = wi_base + row;
      const bool ok = (wi < n_work);
      const int blk = ok ? (is_seeded ? seed_block_id(wi, nb_hi) : wi) : 0;
      cp_async16_z<CpCache::cg>(dst + row * kStride + col,
                                block_keys + static_cast<std::int64_t>(blk) * 128 + col,
                                ok ? 16 : 0);
    }
  };

  load_tile(tiles[0], tile_first);
  cp_commit();
  const int key_row = warp * 8 + (lane & 7);
  const int b_col0 = (lane >> 3) * 8;
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  for (int tile = tile_first; tile < tile_last; ++tile) {
    const int stage = (tile - tile_first) & 1;
    if (tile + 1 < tile_last) load_tile(tiles[stage ^ 1], tile + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();

    const __nv_bfloat16* tbuf = tiles[stage];
    float acc[kM16Tiles][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ks += 2) {
      unsigned b0, b1, b2, b3;
      ldmatrix_x4(b0, b1, b2, b3, smem_addr(tbuf + key_row * kStride + ks * 16 + b_col0));
#pragma unroll
      for (int m = 0; m < kM16Tiles; ++m) {
        mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks][0], a[m][ks][1], a[m][ks][2],
                 a[m][ks][3], b0, b1);
        mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks + 1][0], a[m][ks + 1][1],
                 a[m][ks + 1][2], a[m][ks + 1][3], b2, b3);
      }
    }

    const int wi0 = tile * kTileBlocks + warp * 8 + 2 * c;
    const int wi1 = wi0 + 1;
    const bool in0 = wi0 < n_work;
    const bool in1 = wi1 < n_work;
    const int b0_id = (in0 && is_seeded) ? seed_block_id(wi0, nb_hi) : wi0;
    const int b1_id = (in1 && is_seeded) ? seed_block_id(wi1, nb_hi) : wi1;

#pragma unroll
    for (int m = 0; m < kM16Tiles; ++m) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = fmaxf(acc[m][i], 0.f);
        v[i] += __shfl_xor_sync(0xffffffffu, v[i], 4);
        v[i] += __shfl_xor_sync(0xffffffffu, v[i], 8);
        v[i] *= kInvSqrt128;
      }
      if ((lane & 12) == 0 && in0) {
        const int t0 = m * 4 + (lane >> 4);
        const int t1 = t0 + 2;
        if (t0 < T_eff) {
          float* dst = ws.seed_scores + static_cast<std::size_t>(t0) * kQsaIndexerSeedBlocks + wi0;
          const int nbt = s_nb[t0];
          const float s0 = (b0_id < nbt) ? v[0] : -1e30f;
          const float s1 = (b1_id < nbt) ? v[1] : -1e30f;
          if (is_seeded || b0_id < nbt) dst[0] = s0;
          if (in1 && (is_seeded || b1_id < nbt)) dst[1] = s1;
        }
        if (t1 < T_eff) {
          float* dst = ws.seed_scores + static_cast<std::size_t>(t1) * kQsaIndexerSeedBlocks + wi0;
          const int nbt = s_nb[t1];
          const float s0 = (b0_id < nbt) ? v[2] : -1e30f;
          const float s1 = (b1_id < nbt) ? v[3] : -1e30f;
          if (is_seeded || b0_id < nbt) dst[0] = s0;
          if (in1 && (is_seeded || b1_id < nbt)) dst[1] = s1;
        }
      }
    }
    __syncthreads();
  }
#endif
}

// 4-pass 8-bit MSB-first exact radix K-th largest value over `vals[0..N)` (256 threads).
// Uses warp-coalesced __match_any_sync histogram atomics for minimal SMEM contention!
__device__ std::uint32_t radix_kth_largest_u32(const float* __restrict__ vals, int N, int K,
                                               std::uint32_t* s_hist, std::uint32_t* s_prefix_out,
                                               int* s_rem_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  if (tid == 0) {
    *s_prefix_out = 0u;
    *s_rem_out = K;
  }
  __syncthreads();

  std::uint32_t mask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    const std::uint32_t prefix = *s_prefix_out;
    s_hist[tid] = 0u;
    __syncthreads();
    const int n_round = (N + 255) & ~255;
    for (int base = 0; base < n_round; base += 256) {
      const int i = base + tid;
      const bool ok = (i < N);
      const std::uint32_t o = ok ? float_to_ordered_u32(vals[i]) : 0u;
      const bool match = ok && ((o & mask) == prefix);
      const unsigned active = __ballot_sync(0xffffffffu, match);
      if (match) {
        const int digit = static_cast<int>((o >> shift) & 0xFFu);
        const unsigned peers = __match_any_sync(active, digit);
        if ((__ffs(peers) - 1) == lane) atomicAdd(&s_hist[digit], static_cast<std::uint32_t>(__popc(peers)));
      }
    }
    __syncthreads();
    if (tid == 0) {
      int rem = *s_rem_out;
      int sum = 0;
      std::uint32_t chosen = 0u;
      for (int bucket = 255; bucket >= 0; --bucket) {
        const int c = static_cast<int>(s_hist[bucket]);
        if (sum + c >= rem) {
          rem -= sum;
          chosen = static_cast<std::uint32_t>(bucket);
          break;
        }
        sum += c;
      }
      *s_prefix_out = prefix | (chosen << shift);
      *s_rem_out = rem;
    }
    __syncthreads();
    mask |= (0xFFu << shift);
  }
  return *s_prefix_out;
}

// 4-pass 8-bit MSB-first exact radix K-th SMALLEST block ID among tie elements
// (where float_to_ordered_u32(vals[i]) == target_u32).
__device__ std::int32_t radix_kth_smallest_tie_id(const float* __restrict__ vals,
                                                  const std::int32_t* __restrict__ idxs, int N,
                                                  std::uint32_t target_u32, int K_ties,
                                                  std::uint32_t* s_hist,
                                                  std::uint32_t* s_prefix_out, int* s_rem_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  if (tid == 0) {
    *s_prefix_out = 0u;
    *s_rem_out = K_ties;
  }
  __syncthreads();

  std::uint32_t mask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    const std::uint32_t prefix = *s_prefix_out;
    s_hist[tid] = 0u;
    __syncthreads();
    const int n_round = (N + 255) & ~255;
    for (int base = 0; base < n_round; base += 256) {
      const int i = base + tid;
      const bool ok = (i < N) && (float_to_ordered_u32(vals[i]) == target_u32);
      const std::uint32_t id = ok ? static_cast<std::uint32_t>(idxs ? idxs[i] : i) : 0u;
      const bool match = ok && ((id & mask) == prefix);
      const unsigned active = __ballot_sync(0xffffffffu, match);
      if (match) {
        const int digit = static_cast<int>((id >> shift) & 0xFFu);
        const unsigned peers = __match_any_sync(active, digit);
        if ((__ffs(peers) - 1) == lane) atomicAdd(&s_hist[digit], static_cast<std::uint32_t>(__popc(peers)));
      }
    }
    __syncthreads();
    if (tid == 0) {
      int rem = *s_rem_out;
      int sum = 0;
      std::uint32_t chosen = 255u;
      for (int bucket = 0; bucket < 256; ++bucket) {
        const int c = static_cast<int>(s_hist[bucket]);
        if (sum + c >= rem) {
          rem -= sum;
          chosen = static_cast<std::uint32_t>(bucket);
          break;
        }
        sum += c;
      }
      *s_prefix_out = prefix | (chosen << shift);
      *s_rem_out = rem;
    }
    __syncthreads();
    mask |= (0xFFu << shift);
  }
  return static_cast<std::int32_t>(*s_prefix_out);
}

// Pass 1b (and overflow tighten): extracts exact K-th threshold from seed (or overflowed cand_val).
template <bool OverflowTighten>
__global__ void __launch_bounds__(256, 2)
    indexer_thresh_kernel(const std::int32_t* __restrict__ positions, int T_eff, int block_sz,
                          int top_blocks, IdxWsLayout ws) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T_eff) return;

  __shared__ int s_nb_hi;
  __shared__ std::uint32_t s_hist[256];
  __shared__ std::uint32_t s_prefix;
  __shared__ int s_rem;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    int hi = 0;
    for (int i = 0; i < T_eff; ++i) {
      const int nb = (positions[i] + 1) / block_sz;
      if (nb > hi) hi = nb;
    }
    s_nb_hi = hi;
  }
  __syncthreads();
  if (s_nb_hi <= kQsaIndexerSeedBlocks) return;

  const int nb_t = (positions[t] + 1) / block_sz;
  if (nb_t <= top_blocks) {
    if (tid == 0 && !OverflowTighten) {
      ws.thresh[t] = 0.0f;
      ws.cand_cnt[t] = 0u;
      ws.overflow[t] = 0u;
    }
    return;
  }

  if constexpr (OverflowTighten) {
    if (!ws.overflow[t]) return;
    const float* vals = ws.cand_val + static_cast<std::size_t>(t) * kQsaIndexerMaxCand;
    const std::uint32_t kth_u =
        radix_kth_largest_u32(vals, kQsaIndexerMaxCand, top_blocks, s_hist, &s_prefix, &s_rem);
    if (tid == 0) {
      const float th2 = fmaxf(0.0f, ordered_u32_to_float(kth_u));
      ws.thresh[t] = fmaxf(ws.thresh[t], th2);
      ws.cand_cnt[t] = 0u;
    }
  } else {
    const float* vals = ws.seed_scores + static_cast<std::size_t>(t) * kQsaIndexerSeedBlocks;
    const std::uint32_t kth_u =
        radix_kth_largest_u32(vals, kQsaIndexerSeedBlocks, top_blocks, s_hist, &s_prefix, &s_rem);
    if (tid == 0) {
      ws.thresh[t] = fmaxf(0.0f, ordered_u32_to_float(kth_u));
      ws.cand_cnt[t] = 0u;
      ws.overflow[t] = 0u;
    }
  }
}

// Parallel bitonic sort of (s_col, s_val) descending by (s_val, -s_col) in shared memory.
__device__ void bitonic_sort_desc_smem(std::int32_t* s_col, float* s_val, int n_pad) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int size = 2; size <= n_pad; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int idx = tid; idx < (n_pad >> 1); idx += 256) {
        const int pos = 2 * idx - (idx & (stride - 1));
        const int partner = pos ^ stride;
        const bool dir_desc = ((pos & size) == 0);
        const float va = s_val[pos];
        const float vb = s_val[partner];
        const int ca = s_col[pos];
        const int cb = s_col[partner];
        const bool a_better = (va > vb) || (va == vb && (ca >= 0 && (cb < 0 || ca < cb)));
        if (dir_desc ? !a_better : a_better) {
          s_val[pos] = vb;
          s_col[pos] = cb;
          s_val[partner] = va;
          s_col[partner] = ca;
        }
      }
      __syncthreads();
    }
  }
}

// Parallel bitonic sort of s_col ascending in shared memory.
__device__ void bitonic_sort_asc_ids_smem(std::int32_t* s_col, int n_pad) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int size = 2; size <= n_pad; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int idx = tid; idx < (n_pad >> 1); idx += 256) {
        const int pos = 2 * idx - (idx & (stride - 1));
        const int partner = pos ^ stride;
        const bool dir_asc = ((pos & size) == 0);
        const int ca = s_col[pos];
        const int cb = s_col[partner];
        if (dir_asc ? (ca > cb) : (ca < cb)) {
          s_col[pos] = cb;
          s_col[partner] = ca;
        }
      }
      __syncthreads();
    }
  }
}

// Pass 3: Exact parallel 1-CTA radix top-K (2 CTAs/SM!) with fused 12-bit MSB SMEM fast path
// for nb <= 4096 (single float4 DRAM pass + order-preserving warp emit!) + optional EXPAND / shared_idx.
__global__ void __launch_bounds__(256, 2)
    indexer_finalize_topk_kernel(const std::int32_t* __restrict__ positions, int T_batch,
                                 int T_eff, int block_sz, int top_blocks, int expand_win,
                                 IdxWsLayout ws, std::int32_t* __restrict__ selected,
                                 std::int32_t* __restrict__ counts) {
  constexpr int kMaxTopK = 1024;
  constexpr int kFastNb = 4096;
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T_eff) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int s_nb_hi;
  __shared__ std::uint32_t s_hist[256];
  __shared__ std::uint32_t s_prefix;
  __shared__ int s_rem;
  __shared__ unsigned int s_out_cnt;
  __shared__ int s_digit[3];
  __shared__ int s_warp_gt[8];
  __shared__ int s_warp_eq[8];
  __shared__ std::uint32_t s_keys[kFastNb];  // 16 KiB
  __shared__ union {
    int hist12[kFastNb];  // 16 KiB (disjoint from out buffers!)
    struct {
      std::int32_t col[kMaxTopK];
      float val[kMaxTopK];
      std::int32_t exp[kMaxTopK];
      std::int32_t win_start[kMaxTopK];
    } out;
  } u;
  auto* s_col = u.out.col;
  auto* s_val = u.out.val;
  auto* s_exp = u.out.exp;
  auto* s_win_start = u.out.win_start;

  if (tid == 0) {
    int hi = 0;
    for (int i = 0; i < T_eff; ++i) {
      const int nb = (positions[i] + 1) / block_sz;
      if (nb > hi) hi = nb;
    }
    s_nb_hi = hi;
  }
  __syncthreads();

  const int nb_t = (positions[t] + 1) / block_sz;
  const bool shared_bcast = (T_eff == 1 && T_batch > 1);
  const bool need_desc_sort = (expand_win >= 2) || shared_bcast;
  std::int32_t* sel = selected + static_cast<std::int64_t>(t) * top_blocks;

  // Dense fast path (<= top_blocks complete blocks).
  if (nb_t <= top_blocks) {
    if (tid == 0) counts[t] = nb_t;
    for (int i = tid; i < nb_t; i += 256) sel[i] = i;
    if (shared_bcast) {
      for (int tt = 1; tt < T_batch; ++tt) {
        const int nbt = (positions[tt] + 1) / block_sz;
        const int cnt = min(nbt, top_blocks);
        const int base = (nbt > top_blocks) ? (nbt - top_blocks) : 0;
        std::int32_t* sel_tt = selected + static_cast<std::int64_t>(tt) * top_blocks;
        if (tid == 0) counts[tt] = cnt;
        for (int i = tid; i < cnt; i += 256) sel_tt[i] = base + i;
      }
    }
    return;
  }

  const bool direct_mode = (s_nb_hi <= kQsaIndexerSeedBlocks);
  const float* vals =
      direct_mode ? (ws.seed_scores + static_cast<std::size_t>(t) * kQsaIndexerSeedBlocks)
                  : (ws.cand_val + static_cast<std::size_t>(t) * kQsaIndexerMaxCand);
  const std::int32_t* idxs =
      direct_mode ? nullptr : (ws.cand_idx + static_cast<std::size_t>(t) * kQsaIndexerMaxCand);
  const int N = direct_mode ? nb_t
                            : min(static_cast<int>(ws.cand_cnt[t]), kQsaIndexerMaxCand);

  int n_pad = 1;
  while (n_pad < top_blocks) n_pad <<= 1;
  if (n_pad > kMaxTopK) n_pad = kMaxTopK;

  // Fused 12-bit MSB SMEM direct fast path when all scores fit in SMEM (nb_t <= 4096)!
  // Single vectorized float4 DRAM pass + 12-bit + at most two 10-bit SMEM passes + warp-scan emit!
  if (direct_mode && nb_t <= kFastNb && top_blocks <= kMaxTopK) {
    int* hist12 = u.hist12;
#pragma unroll
    for (int i = tid; i < 4096; i += 256) hist12[i] = 0;
    __syncthreads();

    const int vectors = (nb_t + 3) / 4;
    for (int vbase = 0; vbase < vectors; vbase += 256) {
      const int vi = vbase + tid;
      const float4 v =
          (vi < vectors) ? load_vec<float4>(vals + 4 * vi) : make_float4(0.f, 0.f, 0.f, 0.f);
      const int i0 = 4 * vi;
      const std::uint32_t ks[4] = {
          (i0 + 0 < nb_t) ? float_to_ordered_u32(v.x) : 0u,
          (i0 + 1 < nb_t) ? float_to_ordered_u32(v.y) : 0u,
          (i0 + 2 < nb_t) ? float_to_ordered_u32(v.z) : 0u,
          (i0 + 3 < nb_t) ? float_to_ordered_u32(v.w) : 0u,
      };
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool ok = (i0 + e) < nb_t;
        if (ok) s_keys[i0 + e] = ks[e];
        const unsigned active = __ballot_sync(0xffffffffu, ok);
        if (ok) {
          const int bin = static_cast<int>(ks[e] >> 20);
          const unsigned peers = __match_any_sync(active, bin);
          if ((__ffs(peers) - 1) == lane) atomicAdd(&hist12[bin], __popc(peers));
        }
      }
    }
    __syncthreads();

    // 8-warp descending scan over 4096 bins (16 bins/thread).
    std::uint32_t r_prefix = 0u, r_mask = 0xfff00000u;
    int r_want = top_blocks, r_bucket = 0;
    {
      int h[16];
      int local = 0;
#pragma unroll
      for (int b = 0; b < 16; ++b) {
        h[b] = hist12[4095 - (tid * 16 + b)];
        local += h[b];
      }
      int inclusive = local;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, inclusive, off);
        if (lane >= off) inclusive += prev;
      }
      if (lane == 31) s_warp_gt[warp] = inclusive;
      __syncthreads();
      int greater = inclusive - local;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < warp) greater += s_warp_gt[w];
      }
#pragma unroll
      for (int b = 0; b < 16; ++b) {
        if (greater < r_want && greater + h[b] >= r_want) {
          s_digit[0] = 4095 - (tid * 16 + b);
          s_digit[1] = greater;
          s_digit[2] = h[b];
        }
        greater += h[b];
      }
      for (int i = tid; i < 1024; i += 256) hist12[i] = 0;
      __syncthreads();
      r_want -= s_digit[1];
      r_bucket = s_digit[2];
      r_prefix = static_cast<std::uint32_t>(s_digit[0]) << 20;
    }

    // At most two 10-bit refinement passes in SMEM (12 + 10 + 10 = 32 bits exact!).
    if (r_bucket != r_want) {
      for (int shift = 10; shift >= 0; shift -= 10) {
        const int n_round = (nb_t + 255) & ~255;
        for (int base = 0; base < n_round; base += 256) {
          const int i = base + tid;
          const std::uint32_t k = (i < nb_t) ? s_keys[i] : 0u;
          const bool match = (i < nb_t) && ((k & r_mask) == r_prefix);
          const unsigned active = __ballot_sync(0xffffffffu, match);
          if (match) {
            const int bin = static_cast<int>((k >> shift) & 1023u);
            const unsigned peers = __match_any_sync(active, bin);
            if ((__ffs(peers) - 1) == lane) atomicAdd(&hist12[bin], __popc(peers));
          }
        }
        __syncthreads();
        int h[4];
        int local = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          h[b] = hist12[1023 - (tid * 4 + b)];
          local += h[b];
        }
        int inclusive = local;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int prev = __shfl_up_sync(0xffffffffu, inclusive, off);
          if (lane >= off) inclusive += prev;
        }
        if (lane == 31) s_warp_gt[warp] = inclusive;
        __syncthreads();
        int greater = inclusive - local;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          if (w < warp) greater += s_warp_gt[w];
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (greater < r_want && greater + h[b] >= r_want) {
            s_digit[0] = 1023 - (tid * 4 + b);
            s_digit[1] = greater;
            s_digit[2] = h[b];
          }
          greater += h[b];
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) hist12[1023 - (tid * 4 + b)] = 0;
        __syncthreads();
        r_want -= s_digit[1];
        r_bucket = s_digit[2];
        r_prefix |= static_cast<std::uint32_t>(s_digit[0]) << shift;
        r_mask |= 1023u << shift;
        if (r_bucket == r_want) break;
      }
    }

    // Order-preserving 8-warp segment scan over s_keys[0..nb_t): emits strictly ascending IDs!
    const int segment = (((nb_t + 7) / 8) + 31) & ~31;
    const int begin = warp * segment;
    const int end = min(nb_t, begin + segment);
    unsigned gt_mask = 0u, eq_mask = 0u;
    int gt = 0, eq = 0;
    for (int step = 0, base = begin; base < end; ++step, base += 32) {
      const int i = base + lane;
      const std::uint32_t k = (i < end) ? (s_keys[i] & r_mask) : 0u;
      const bool is_gt = (i < end) && (k > r_prefix);
      const bool is_eq = (i < end) && (k == r_prefix);
      if (is_gt) gt_mask |= (1u << step);
      if (is_eq) eq_mask |= (1u << step);
      gt += __popc(__ballot_sync(0xffffffffu, is_gt));
      eq += __popc(__ballot_sync(0xffffffffu, is_eq));
    }
    if (lane == 0) {
      s_warp_gt[warp] = gt;
      s_warp_eq[warp] = eq;
    }
    __syncthreads();
    int eq_rank = 0, slot = 0;
    for (int w = 0; w < warp; ++w) {
      slot += s_warp_gt[w] + min(s_warp_eq[w], max(0, r_want - eq_rank));
      eq_rank += s_warp_eq[w];
    }
    const unsigned lower_lanes = (1u << lane) - 1u;
    if (!need_desc_sort) {
      if (tid == 0) counts[t] = top_blocks;
      for (int step = 0, base = begin; base < end; ++step, base += 32) {
        const int i = base + lane;
        const bool is_gt = ((gt_mask >> step) & 1u) != 0u;
        const bool is_eq = ((eq_mask >> step) & 1u) != 0u;
        const unsigned eq_bits = __ballot_sync(0xffffffffu, is_eq);
        const bool take = is_gt || (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r_want);
        const unsigned bits = __ballot_sync(0xffffffffu, take);
        if (take) sel[slot + __popc(bits & lower_lanes)] = i;
        slot += __popc(bits);
        eq_rank += __popc(eq_bits);
      }
      return;
    }
    // Need EXPAND or shared_bcast: materialize into s_col / s_val (hist12 is now dead!).
    for (int step = 0, base = begin; base < end; ++step, base += 32) {
      const int i = base + lane;
      const bool is_gt = ((gt_mask >> step) & 1u) != 0u;
      const bool is_eq = ((eq_mask >> step) & 1u) != 0u;
      const unsigned eq_bits = __ballot_sync(0xffffffffu, is_eq);
      const bool take = is_gt || (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r_want);
      const unsigned bits = __ballot_sync(0xffffffffu, take);
      if (take) {
        const int dst = slot + __popc(bits & lower_lanes);
        s_col[dst] = i;
        s_val[dst] = ordered_u32_to_float(s_keys[i]);
      }
      slot += __popc(bits);
      eq_rank += __popc(eq_bits);
    }
    __syncthreads();
  } else if (N <= top_blocks) {
    // Only possible in seeded mode when fewer than top_blocks blocks had score > 0 (remaining are 0.0).
    for (int i = tid; i < n_pad; i += 256) {
      if (i < N) {
        const std::int32_t c = idxs ? idxs[i] : i;
        s_col[i] = c;
        s_val[i] = vals[i];
        s_exp[i] = c;
      } else {
        s_col[i] = -1;
        s_val[i] = -1e30f;
        s_exp[i] = 0x7fffffff;
      }
    }
    __syncthreads();
    if (N < top_blocks) {
      bitonic_sort_asc_ids_smem(s_exp, n_pad);
      if (tid == 0) {
        int have = N;
        int p_idx = 0;
        for (int b = 0; b < nb_t && have < top_blocks; ++b) {
          while (p_idx < N && s_exp[p_idx] < b) ++p_idx;
          if (p_idx < N && s_exp[p_idx] == b) continue;
          s_col[have] = b;
          s_val[have] = 0.0f;
          ++have;
        }
      }
      __syncthreads();
    }
  } else {
    const std::uint32_t kth_u =
        radix_kth_largest_u32(vals, N, top_blocks, s_hist, &s_prefix, &s_rem);
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += 256) {
      if (float_to_ordered_u32(vals[i]) > kth_u) {
        const unsigned int slot = atomicAdd(&s_out_cnt, 1u);
        if (slot < static_cast<unsigned int>(top_blocks)) {
          s_col[slot] = idxs ? idxs[i] : i;
          s_val[slot] = vals[i];
        }
      }
    }
    __syncthreads();

    const int strict_cnt = min(static_cast<int>(s_out_cnt), top_blocks);
    const int ties_needed = top_blocks - strict_cnt;
    if (ties_needed > 0) {
      const std::int32_t tie_id_thresh = radix_kth_smallest_tie_id(
          vals, idxs, N, kth_u, ties_needed, s_hist, &s_prefix, &s_rem);
      for (int i = tid; i < N; i += 256) {
        if (float_to_ordered_u32(vals[i]) == kth_u) {
          const std::int32_t b = idxs ? idxs[i] : i;
          if (b <= tie_id_thresh) {
            const unsigned int slot = atomicAdd(&s_out_cnt, 1u);
            if (slot < static_cast<unsigned int>(top_blocks)) {
              s_col[slot] = b;
              s_val[slot] = vals[i];
            }
          }
        }
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < n_pad; i += 256) {
    if (i >= top_blocks) {
      s_col[i] = -1;
      s_val[i] = -1e30f;
    }
  }
  __syncthreads();

  // Optional 10-us Bitonic Global-Hit Contiguous Window Expansion (EXPAND=W) &/or shared_idx prep.
  if (need_desc_sort) {
    bitonic_sort_desc_smem(s_col, s_val, n_pad);
  }

  if (expand_win >= 2 && expand_win <= 32) {
    const int W = expand_win;
    const int lead = (W >= 4) ? 1 : 0;
    const int max_wins = (top_blocks + W - 1) / W;
    if (tid == 0) {
      int nw = 0;
      for (int i = 0; i < top_blocks && nw < max_wins; ++i) {
        const int p = s_col[i];
        if (p < 0 || s_val[i] <= -1e29f) break;
        int w0 = p - lead;
        if (w0 < 0) w0 = 0;
        if (w0 + W > nb_t) w0 = max(0, nb_t - W);
        bool overlap = false;
        for (int w = 0; w < nw; ++w) {
          if (w0 < s_win_start[w] + W && s_win_start[w] < w0 + W) {
            overlap = true;
            break;
          }
        }
        if (!overlap) s_win_start[nw++] = w0;
      }
      int out_n = 0;
      for (int w = 0; w < nw && out_n < top_blocks; ++w) {
        for (int j = 0; j < W && out_n < top_blocks; ++j) {
          s_exp[out_n++] = s_win_start[w] + j;
        }
      }
      // If fewer than top_blocks slots filled, backfill non-overlapping top singletons.
      for (int i = 0; i < top_blocks && out_n < top_blocks; ++i) {
        const int c = s_col[i];
        if (c < 0) continue;
        bool covered = false;
        for (int w = 0; w < nw; ++w) {
          if (c >= s_win_start[w] && c < s_win_start[w] + W) {
            covered = true;
            break;
          }
        }
        if (!covered) s_exp[out_n++] = c;
      }
    }
    __syncthreads();
    for (int i = tid; i < top_blocks; i += 256) s_col[i] = s_exp[i];
    __syncthreads();
  }

  // Keep a copy of descending-ranked (or expanded) blocks before ascending sort if shared_bcast.
  if (shared_bcast) {
    for (int i = tid; i < top_blocks; i += 256) s_exp[i] = s_col[i];
    __syncthreads();
  }

  // Final ascending sort for token t (optimal 16-token BMS tile locality + strict ascending invariant).
  for (int i = tid; i < n_pad; i += 256) {
    if (i >= top_blocks) s_col[i] = 0x7fffffff;
  }
  __syncthreads();
  bitonic_sort_asc_ids_smem(s_col, n_pad);

  if (tid == 0) counts[t] = top_blocks;
  for (int i = tid; i < top_blocks; i += 256) sel[i] = s_col[i];

  // Shared-index broadcast for tokens 1..T_batch-1: preserves exact causal newly-completed blocks!
  // Since newly completed blocks nb_t..nbt-1 are strictly larger than every block in s_col[0..K-1],
  // we simply drop the `delta` (<=2) lowest-ranked block IDs from sorted s_col and append nb_t..nbt-1
  // in O(K) with zero extra bitonic sorts!
  if (shared_bcast) {
    const int drop0 = (top_blocks >= 1) ? s_exp[top_blocks - 1] : -1;
    const int drop1 = (top_blocks >= 2) ? s_exp[top_blocks - 2] : -1;
    for (int tt = 1; tt < T_batch; ++tt) {
      const int nbt = (positions[tt] + 1) / block_sz;
      const int delta = max(0, nbt - nb_t);
      std::int32_t* sel_tt = selected + static_cast<std::int64_t>(tt) * top_blocks;
      if (tid == 0) counts[tt] = top_blocks;
      if (delta == 0) {
        for (int i = tid; i < top_blocks; i += 256) sel_tt[i] = s_col[i];
      } else if (delta <= 2) {
        // Thread 0 does an O(K) compact in shared memory (~0.5 us!) since delta <= 2 for T <= 8!
        if (tid == 0) {
          int out_i = 0;
          for (int i = 0; i < top_blocks; ++i) {
            const int v = s_col[i];
            if (v == drop0 || (delta == 2 && v == drop1)) continue;
            sel_tt[out_i++] = v;
          }
          for (int d = 0; d < delta && out_i < top_blocks; ++d) {
            sel_tt[out_i++] = nb_t + d;
          }
        }
        __syncthreads();
      } else {
        for (int i = tid; i < n_pad; i += 256) {
          if (i < top_blocks - delta) s_col[i] = s_exp[i];
          else if (i < top_blocks) s_col[i] = nb_t + (i - (top_blocks - delta));
          else s_col[i] = 0x7fffffff;
        }
        __syncthreads();
        bitonic_sort_asc_ids_smem(s_col, n_pad);
        for (int i = tid; i < top_blocks; i += 256) sel_tt[i] = s_col[i];
        __syncthreads();
      }
    }
  }
}

// Sparse / Dense QSA attention: 1 warp per (token, q_head).
// For K8V8, K8V4, and K4V4, rotates Q ONCE via FWHT before the key loop, computes Q.K and P.V directly
// in Hadamard space, and inverse-rotates O ONCE at the end!
// When `Paged == false` (default), generates zero-overhead direct-addressing code.
// When `Paged == true` (K4V4 tiered GPU slab), maps logical tile (kp >> 4) -> physical slab slot once per 16 tokens!
template <int D, model::KvFormat Fmt, bool Paged = false>
__global__ void qsa_attention_kernel(QsaKvCache cache, const __nv_bfloat16* __restrict__ q_in,
                                     const __nv_bfloat16* __restrict__ qkv,
                                     const std::int32_t* __restrict__ positions,
                                     const std::int32_t* __restrict__ selected,
                                     const std::int32_t* __restrict__ counts, int T, int q_heads,
                                     int kv_heads, int block_sz, int top_blocks, bool gated,
                                     __nv_bfloat16* __restrict__ out) {
  constexpr int kPerLane = D / 32;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x);
  const int t = idx / q_heads;
  const int qh = idx - t * q_heads;
  if (t >= T) return;

  const int kh = qh / (q_heads / kv_heads);
  const int pos = positions[t];
  const float scale = rsqrtf(static_cast<float>(D));

  // Load Q[t, qh, :] into warp registers.
  const __nv_bfloat16* q_ptr = q_in + (static_cast<std::int64_t>(t) * q_heads + qh) * D;
  float qv[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane * kPerLane + i;
    float val = __bfloat162float(q_ptr[d]);
    if constexpr (Fmt == model::KvFormat::K4V4) val = apply_rademacher_sign(val, d);
    qv[i] = val;
  }
  if constexpr (Fmt != model::KvFormat::BF16) {
    fwht_dispatch<D>(qv);
  }

  const float my_tq4_c = (Fmt == model::KvFormat::K4V4) ? tq4_lane_centroid(lane) : 0.f;
  const int tail_start = (Fmt == model::KvFormat::K4V4)
                             ? ((positions[T - 1] + 1) & ~(kQsaBmsTile - 1))
                             : 0;
  int cached_bms_tile = -1;
  int cached_phys_tile = -1;
  float cached_bms_k[kPerLane];
  float cached_bms_v[kPerLane];
  float cached_q_dot_mu = 0.f;

  float acc[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) acc[i] = 0.f;
  float m_max = -1e30f;
  float l_sum = 0.f;

  auto attend_pos = [&](int kp) {
    std::int64_t slot = static_cast<std::int64_t>(kp) * kv_heads + kh;
    float dot = 0.f;
    if constexpr (Fmt == model::KvFormat::BF16) {
      const auto* kptr = static_cast<const __nv_bfloat16*>(cache.k) + slot * D + lane * kPerLane;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) dot = fmaf(qv[i], __bfloat162float(kptr[i]), dot);
      dot = warp_sum(dot) * scale;
    } else if constexpr (Fmt == model::KvFormat::K4V4) {
      if (kp < kQsaSinkToks) {
        const auto* kptr = static_cast<const __half*>(cache.sink_k) + slot * D + lane * kPerLane;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) dot = fmaf(qv[i], __half2float(kptr[i]), dot);
        dot = warp_sum(dot) * scale;
      } else if (kp >= tail_start) {
        const std::int64_t rslot =
            static_cast<std::int64_t>(kp & (kQsaRingToks - 1)) * kv_heads + kh;
        const auto* kptr = static_cast<const __half*>(cache.ring_k) + rslot * D + lane * kPerLane;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) dot = fmaf(qv[i], __half2float(kptr[i]), dot);
        dot = warp_sum(dot) * scale;
      } else {
        const int tile = kp >> 4;
        if (tile != cached_bms_tile) {
          const int phys_tile = Paged ? cache.tile_to_slot[tile] : tile;
          cached_phys_tile = phys_tile;
          cached_bms_tile = tile;
          if constexpr (Paged) {
            if (phys_tile < 0) return;
          }
          const std::int64_t tslot = static_cast<std::int64_t>(phys_tile) * kv_heads + kh;
          bms_load<D>(cached_bms_k, tslot, lane, cache.bms_k);
          bms_load<D>(cached_bms_v, tslot, lane, cache.bms_v);
          if (cache.is_loop_delta && cache.anchor_bms_k != nullptr && cache.anchor_bms_v != nullptr) {
            float akm[kPerLane], avm[kPerLane];
            bms_load<D>(akm, tslot, lane, cache.anchor_bms_k);
            bms_load<D>(avm, tslot, lane, cache.anchor_bms_v);
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
              cached_bms_k[i] += akm[i];
              cached_bms_v[i] += avm[i];
            }
          }
          float qm = 0.f;
#pragma unroll
          for (int i = 0; i < kPerLane; ++i) qm = fmaf(qv[i], cached_bms_k[i], qm);
          cached_q_dot_mu = warp_sum(qm);
        }
        if constexpr (Paged) {
          if (cached_phys_tile < 0) return;
          slot = static_cast<std::int64_t>((cached_phys_tile << 4) | (kp & 15)) * kv_heads + kh;
        }
        if (cache.is_loop_delta && cache.anchor_k != nullptr) {
          const float as = __half2float(static_cast<const __half*>(cache.anchor_k_scale)[slot]);
          const float rs = __half2float(static_cast<const __half*>(cache.k_scale)[slot]);
          const auto* aptr = static_cast<const std::uint8_t*>(cache.anchor_k) + slot * (D / 2) +
                             lane * (kPerLane / 2);
          const auto* rptr = static_cast<const std::uint8_t*>(cache.k) + slot * (D / 4);
          const int d0 = lane * kPerLane;
#pragma unroll
          for (int i = 0; i < kPerLane; i += 2) {
            const std::uint8_t ab = aptr[i >> 1];
            const int di0 = d0 + i;
            const std::uint8_t rb = rptr[di0 >> 2];
            const int sh0 = (di0 & 3) * 2;
            const float k0 = as * tq4_lookup(my_tq4_c, ab & 0x0Fu) + rs * ld2_dequantize((rb >> sh0) & 3);
            const float k1 = as * tq4_lookup(my_tq4_c, ab >> 4) + rs * ld2_dequantize((rb >> (sh0 + 2)) & 3);
            dot = fmaf(qv[i], k0, dot);
            dot = fmaf(qv[i + 1], k1, dot);
          }
          dot = (cached_q_dot_mu + warp_sum(dot)) * scale;
        } else {
          const float ks = __half2float(static_cast<const __half*>(cache.k_scale)[slot]);
          const auto* kptr =
              static_cast<const std::uint8_t*>(cache.k) + slot * (D / 2) + lane * (kPerLane / 2);
#pragma unroll
          for (int i = 0; i < kPerLane; i += 2) {
            const std::uint8_t b = kptr[i >> 1];
            dot = fmaf(qv[i], tq4_lookup(my_tq4_c, b & 0x0Fu), dot);
            dot = fmaf(qv[i + 1], tq4_lookup(my_tq4_c, b >> 4), dot);
          }
          dot = (cached_q_dot_mu + ks * warp_sum(dot)) * scale;
        }
      }
    } else {
      const auto* kptr = static_cast<const std::uint8_t*>(cache.k) + slot * D + lane * kPerLane;
      const float ks = __half2float(static_cast<const __half*>(cache.k_scale)[slot]);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) dot = fmaf(qv[i], fp8_e4m3_to_float(kptr[i]), dot);
      dot = warp_sum(dot) * (ks * scale);
    }

    const float new_m = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_m);
    const float p = expf(dot - new_m);
    l_sum = l_sum * alpha + p;
    m_max = new_m;

    if constexpr (Fmt == model::KvFormat::BF16) {
      const auto* vptr = static_cast<const __nv_bfloat16*>(cache.v) + slot * D + lane * kPerLane;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) acc[i] = acc[i] * alpha + p * __bfloat162float(vptr[i]);
    } else if constexpr (Fmt == model::KvFormat::K8V8) {
      const auto* vptr = static_cast<const std::uint8_t*>(cache.v) + slot * D + lane * kPerLane;
      const float vs = __half2float(static_cast<const __half*>(cache.v_scale)[slot]);
      const float ps = p * vs;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) acc[i] = acc[i] * alpha + ps * fp8_e4m3_to_float(vptr[i]);
    } else if constexpr (Fmt == model::KvFormat::K4V4) {
      if (kp < kQsaSinkToks) {
        const auto* vptr = static_cast<const __half*>(cache.sink_v) + slot * D + lane * kPerLane;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) acc[i] = acc[i] * alpha + p * __half2float(vptr[i]);
      } else if (kp >= tail_start) {
        const std::int64_t rslot =
            static_cast<std::int64_t>(kp & (kQsaRingToks - 1)) * kv_heads + kh;
        const auto* vptr = static_cast<const __half*>(cache.ring_v) + rslot * D + lane * kPerLane;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) acc[i] = acc[i] * alpha + p * __half2float(vptr[i]);
      } else if (cache.is_loop_delta && cache.anchor_v != nullptr) {
        const float as = __half2float(static_cast<const __half*>(cache.anchor_v_scale)[slot]);
        const float rs = __half2float(static_cast<const __half*>(cache.v_scale)[slot]);
        const auto* aptr = static_cast<const std::uint8_t*>(cache.anchor_v) + slot * (D / 2) +
                           lane * (kPerLane / 2);
        const auto* rptr = static_cast<const std::uint8_t*>(cache.v) + slot * (D / 4);
        const int d0 = lane * kPerLane;
#pragma unroll
        for (int i = 0; i < kPerLane; i += 2) {
          const std::uint8_t ab = aptr[i >> 1];
          const int di0 = d0 + i;
          const std::uint8_t rb = rptr[di0 >> 2];
          const int sh0 = (di0 & 3) * 2;
          const float v0 = cached_bms_v[i] + as * tq4_lookup(my_tq4_c, ab & 0x0Fu) +
                           rs * ld2_dequantize((rb >> sh0) & 3);
          const float v1 = cached_bms_v[i + 1] + as * tq4_lookup(my_tq4_c, ab >> 4) +
                           rs * ld2_dequantize((rb >> (sh0 + 2)) & 3);
          acc[i] = acc[i] * alpha + p * v0;
          acc[i + 1] = acc[i + 1] * alpha + p * v1;
        }
      } else {
        const float vs = __half2float(static_cast<const __half*>(cache.v_scale)[slot]);
        const auto* vptr =
            static_cast<const std::uint8_t*>(cache.v) + slot * (D / 2) + lane * (kPerLane / 2);
#pragma unroll
        for (int i = 0; i < kPerLane; i += 2) {
          const std::uint8_t b = vptr[i >> 1];
          acc[i] = acc[i] * alpha + p * (cached_bms_v[i] + vs * tq4_lookup(my_tq4_c, b & 0x0Fu));
          acc[i + 1] =
              acc[i + 1] * alpha + p * (cached_bms_v[i + 1] + vs * tq4_lookup(my_tq4_c, b >> 4));
        }
      }
    } else {
      // K8V4: NVFP4 group-16 V.
      const auto* vptr = static_cast<const std::uint8_t*>(cache.v) + slot * (D / 2);
      const auto* vsptr = static_cast<const std::uint8_t*>(cache.v_scale) + slot * (D / 16);
      const int d0 = lane * kPerLane;
#pragma unroll
      for (int i = 0; i < kPerLane; i += 2) {
        const int d = d0 + i;
        const float gs = fp8_e4m3_to_float(vsptr[d >> 4]);
        const float2 vf = nvfp4_unpack_byte_f2(vptr[d >> 1]);
        acc[i] = acc[i] * alpha + (p * gs) * vf.x;
        acc[i + 1] = acc[i + 1] * alpha + (p * gs) * vf.y;
      }
    }
  };

  const int nb = (block_sz > 0) ? ((pos + 1) / block_sz) : 0;
  const bool use_sparse = (selected != nullptr && counts != nullptr && top_blocks > 0 && nb > top_blocks);
  if (!use_sparse) {
    for (int kp = 0; kp <= pos; ++kp) attend_pos(kp);
  } else {
    const int n_sel = counts[t];
    const std::int32_t* sel = selected + static_cast<std::int64_t>(t) * top_blocks;
    for (int i = 0; i < n_sel; ++i) {
      const int b0 = sel[i] * block_sz;
      for (int j = 0; j < block_sz; ++j) attend_pos(b0 + j);
    }
    for (int kp = nb * block_sz; kp <= pos; ++kp) attend_pos(kp);
  }

  const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) acc[i] *= inv_l;

  if constexpr (Fmt != model::KvFormat::BF16) {
    fwht_dispatch<D>(acc);
    if constexpr (Fmt == model::KvFormat::K4V4) {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        acc[i] = apply_rademacher_sign(acc[i], lane * kPerLane + i);
      }
    }
  }

  // Optional sigmoid(gate) output gating (from qkv interleaved [query | gate] per head).
  __nv_bfloat16* dst = out + (static_cast<std::int64_t>(t) * q_heads + qh) * D;
  if (gated && qkv != nullptr) {
    const int q_proj_rows = q_heads * D * 2;
    const int qkv_rows = q_proj_rows + 2 * kv_heads * D;
    const __nv_bfloat16* gptr =
        qkv + static_cast<std::int64_t>(t) * qkv_rows + qh * (2 * D) + D + lane * kPerLane;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      dst[lane * kPerLane + i] =
          __float2bfloat16_rn(round_bf16_f(acc[i]) * sigmoid_f(__bfloat162float(gptr[i])));
    }
  } else {
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      dst[lane * kPerLane + i] = __float2bfloat16_rn(acc[i]);
    }
  }
}

template <int D>
void launch_kv_append_d(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        int v_ld, const std::int32_t* pos, int T, cudaStream_t s) {
  const int blocks = T * cache.kv_heads;
  if (cache.format == model::KvFormat::BF16) {
    qsa_kv_append_kernel<D, model::KvFormat::BF16><<<blocks, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
  } else if (cache.format == model::KvFormat::K8V8) {
    qsa_kv_append_kernel<D, model::KvFormat::K8V8><<<blocks, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
  } else if (cache.format == model::KvFormat::K4V4) {
    if (T <= kQsaBmsTile) {
      qsa_k4v4_stage_kernel<D><<<blocks, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
      qsa_k4v4_seal_decode_kernel<D><<<2 * cache.kv_heads, 32, 0, s>>>(cache, pos, T);
    } else {
      qsa_k4v4_prefill_sink_lead_kernel<D><<<blocks, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
      qsa_k4v4_prefill_seal_lead_kernel<D><<<cache.kv_heads, 32, 0, s>>>(cache, pos, T);
      const int max_full_tiles = (T + kQsaBmsTile - 1) / kQsaBmsTile;
      qsa_k4v4_prefill_seal_full_kernel<D>
          <<<max_full_tiles * cache.kv_heads, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
      qsa_k4v4_prefill_tail_kernel<D>
          <<<kQsaBmsTile * cache.kv_heads, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
    }
  } else {
    qsa_kv_append_kernel<D, model::KvFormat::K8V4><<<blocks, 32, 0, s>>>(cache, k, v, v_ld, pos, T);
  }
}

template <int D>
void launch_attn_d(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const std::int32_t* pos, const std::int32_t* sel, const std::int32_t* cnt, int T,
                   const QsaGeom& g, __nv_bfloat16* out, cudaStream_t s) {
  const int blocks = T * g.q_heads;
  if (cache.format == model::KvFormat::BF16) {
    qsa_attention_kernel<D, model::KvFormat::BF16><<<blocks, 32, 0, s>>>(
        cache, q, qkv, pos, sel, cnt, T, g.q_heads, g.kv_heads, g.indexer_block,
        g.indexer_top_blocks, g.attn_output_gate, out);
  } else if (cache.format == model::KvFormat::K8V8) {
    qsa_attention_kernel<D, model::KvFormat::K8V8><<<blocks, 32, 0, s>>>(
        cache, q, qkv, pos, sel, cnt, T, g.q_heads, g.kv_heads, g.indexer_block,
        g.indexer_top_blocks, g.attn_output_gate, out);
  } else if (cache.format == model::KvFormat::K4V4) {
    if (cache.tile_to_slot != nullptr) {
      qsa_attention_kernel<D, model::KvFormat::K4V4, true><<<blocks, 32, 0, s>>>(
          cache, q, qkv, pos, sel, cnt, T, g.q_heads, g.kv_heads, g.indexer_block,
          g.indexer_top_blocks, g.attn_output_gate, out);
    } else {
      qsa_attention_kernel<D, model::KvFormat::K4V4, false><<<blocks, 32, 0, s>>>(
          cache, q, qkv, pos, sel, cnt, T, g.q_heads, g.kv_heads, g.indexer_block,
          g.indexer_top_blocks, g.attn_output_gate, out);
    }
  } else {
    qsa_attention_kernel<D, model::KvFormat::K8V4><<<blocks, 32, 0, s>>>(
        cache, q, qkv, pos, sel, cnt, T, g.q_heads, g.kv_heads, g.indexer_block,
        g.indexer_top_blocks, g.attn_output_gate, out);
  }
}

}  // namespace

std::size_t qsa_kv_layer_bytes(model::KvFormat fmt, std::int32_t kv_heads, std::int32_t head_dim,
                               std::int32_t capacity_tokens, bool is_loop_delta) {
  const std::size_t slots = static_cast<std::size_t>(capacity_tokens) * kv_heads;
  if (fmt == model::KvFormat::BF16) {
    return align256(slots * head_dim * 2) + align256(slots * head_dim * 2);
  }
  if (fmt == model::KvFormat::K8V8) {
    return align256(slots * head_dim) + align256(slots * 2) + align256(slots * head_dim) +
           align256(slots * 2);
  }
  if (fmt == model::KvFormat::K4V4) {
    const std::size_t code_b = is_loop_delta ? (slots * (head_dim / 4)) : (slots * (head_dim / 2));
    const std::size_t sink_slots = static_cast<std::size_t>(std::min(capacity_tokens, kQsaSinkToks)) * kv_heads;
    const std::size_t ring_slots = static_cast<std::size_t>(kQsaRingToks) * kv_heads;
    const std::size_t num_tiles = static_cast<std::size_t>((capacity_tokens + kQsaBmsTile - 1) / kQsaBmsTile);
    const std::size_t bms_b = num_tiles * kv_heads * qsa_bms_rec_bytes(head_dim);
    return align256(code_b) + align256(slots * 2) + align256(code_b) + align256(slots * 2) +
           align256(sink_slots * head_dim * 2) + align256(sink_slots * head_dim * 2) +
           align256(ring_slots * head_dim * 2) + align256(ring_slots * head_dim * 2) +
           align256(bms_b) + align256(bms_b);
  }
  return align256(slots * head_dim) + align256(slots * 2) + align256(slots * (head_dim / 2)) +
         align256(slots * (head_dim / 16));
}

QsaKvCache qsa_kv_cache_view(model::KvFormat fmt, std::int32_t kv_heads, std::int32_t head_dim,
                             std::int32_t capacity_tokens, void* base, bool is_loop_delta) {
  QsaKvCache c;
  c.format = fmt;
  c.capacity_tokens = capacity_tokens;
  c.kv_heads = kv_heads;
  c.head_dim = head_dim;
  c.is_loop_delta = (fmt == model::KvFormat::K4V4 && is_loop_delta);
  auto* p = static_cast<std::uint8_t*>(base);
  const std::size_t slots = static_cast<std::size_t>(capacity_tokens) * kv_heads;
  if (fmt == model::KvFormat::BF16) {
    c.k = p;
    p += align256(slots * head_dim * 2);
    c.v = p;
  } else if (fmt == model::KvFormat::K8V8) {
    c.k = p; p += align256(slots * head_dim);
    c.k_scale = p; p += align256(slots * 2);
    c.v = p; p += align256(slots * head_dim);
    c.v_scale = p;
  } else if (fmt == model::KvFormat::K4V4) {
    const std::size_t code_b = c.is_loop_delta ? (slots * (head_dim / 4)) : (slots * (head_dim / 2));
    const std::size_t sink_slots = static_cast<std::size_t>(std::min(capacity_tokens, kQsaSinkToks)) * kv_heads;
    const std::size_t ring_slots = static_cast<std::size_t>(kQsaRingToks) * kv_heads;
    const std::size_t num_tiles = static_cast<std::size_t>((capacity_tokens + kQsaBmsTile - 1) / kQsaBmsTile);
    const std::size_t bms_b = num_tiles * kv_heads * qsa_bms_rec_bytes(head_dim);
    c.k = p; p += align256(code_b);
    c.k_scale = p; p += align256(slots * 2);
    c.v = p; p += align256(code_b);
    c.v_scale = p; p += align256(slots * 2);
    c.sink_k = p; p += align256(sink_slots * head_dim * 2);
    c.sink_v = p; p += align256(sink_slots * head_dim * 2);
    c.ring_k = p; p += align256(ring_slots * head_dim * 2);
    c.ring_v = p; p += align256(ring_slots * head_dim * 2);
    c.bms_k = p; p += align256(bms_b);
    c.bms_v = p;
  } else {
    c.k = p; p += align256(slots * head_dim);
    c.k_scale = p; p += align256(slots * 2);
    c.v = p; p += align256(slots * (head_dim / 2));
    c.v_scale = p;
  }
  return c;
}

std::size_t qsa_indexer_workspace_bytes() noexcept {
  return align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * kQsaIndexerSeedBlocks *
                  sizeof(float)) +
         align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * kQsaIndexerMaxCand *
                  sizeof(std::int32_t)) +
         align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * kQsaIndexerMaxCand *
                  sizeof(float)) +
         align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * sizeof(float)) +
         align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * sizeof(unsigned int)) +
         align256(static_cast<std::size_t>(kQsaIndexerScoreBatch) * sizeof(unsigned int));
}

void qsa_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const std::int32_t* positions, std::int32_t T, const QsaGeom& geom,
                      __nv_bfloat16* q_out, __nv_bfloat16* k_out, cudaStream_t stream,
                      const std::int32_t* mrope_pos, std::int32_t mrope_ld,
                      const std::int32_t* rope_delta_dev) {
  if (T <= 0) return;
  const int blocks = T * (geom.q_heads + geom.kv_heads);
  const YarnParams yarn = make_yarn_params(geom);
  if (geom.head_dim == 256) {
    qsa_qk_norm_rope_kernel<256><<<blocks, 32, 0, stream>>>(
        qkv, q_norm, k_norm, positions, T, geom.q_heads, geom.kv_heads, geom.rotary_dim,
        geom.rope_theta, yarn, geom.rms_eps, geom.attn_output_gate, mrope_pos, mrope_ld,
        rope_delta_dev, q_out, k_out);
  } else if (geom.head_dim == 128) {
    qsa_qk_norm_rope_kernel<128><<<blocks, 32, 0, stream>>>(
        qkv, q_norm, k_norm, positions, T, geom.q_heads, geom.kv_heads, geom.rotary_dim,
        geom.rope_theta, yarn, geom.rms_eps, geom.attn_output_gate, mrope_pos, mrope_ld,
        rope_delta_dev, q_out, k_out);
  } else if (geom.head_dim == 64) {
    qsa_qk_norm_rope_kernel<64><<<blocks, 32, 0, stream>>>(
        qkv, q_norm, k_norm, positions, T, geom.q_heads, geom.kv_heads, geom.rotary_dim,
        geom.rope_theta, yarn, geom.rms_eps, geom.attn_output_gate, mrope_pos, mrope_ld,
        rope_delta_dev, q_out, k_out);
  } else {
    throw std::invalid_argument("qsa_qk_norm_rope: unsupported head_dim");
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v_base,
                   std::int32_t v_ld, const std::int32_t* positions, std::int32_t T,
                   cudaStream_t stream) {
  if (T <= 0) return;
  if (cache.head_dim == 256) launch_kv_append_d<256>(cache, k, v_base, v_ld, positions, T, stream);
  else if (cache.head_dim == 128) launch_kv_append_d<128>(cache, k, v_base, v_ld, positions, T, stream);
  else if (cache.head_dim == 64) launch_kv_append_d<64>(cache, k, v_base, v_ld, positions, T, stream);
  else throw std::invalid_argument("qsa_kv_append: unsupported head_dim");
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

namespace {

template <int D, model::KvFormat Fmt>
void launch_qk_norm_rope_kv_append_df(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                      const float* q_norm, const float* k_norm,
                                      const std::int32_t* positions, std::int32_t T,
                                      const QsaGeom& geom, YarnParams yarn,
                                      const std::int32_t* mrope_pos, std::int32_t mrope_ld,
                                      const std::int32_t* rope_delta_dev, __nv_bfloat16* q_out,
                                      cudaStream_t stream) {
  const int units = T * (geom.q_heads + 2 * geom.kv_heads);
  if (T <= 8) {
    qsa_qk_norm_rope_kv_append_kernel<D, Fmt, 1><<<units, 32, 0, stream>>>(
        cache, qkv, q_norm, k_norm, positions, T, geom.q_heads, geom.kv_heads, geom.rotary_dim,
        geom.rope_theta, yarn, geom.rms_eps, geom.attn_output_gate, mrope_pos, mrope_ld,
        rope_delta_dev, q_out);
  } else {
    const int blocks = (units + 7) / 8;
    qsa_qk_norm_rope_kv_append_kernel<D, Fmt, 8><<<blocks, 256, 0, stream>>>(
        cache, qkv, q_norm, k_norm, positions, T, geom.q_heads, geom.kv_heads, geom.rotary_dim,
        geom.rope_theta, yarn, geom.rms_eps, geom.attn_output_gate, mrope_pos, mrope_ld,
        rope_delta_dev, q_out);
  }
}

template <int D>
void launch_qk_norm_rope_kv_append_d(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                     const float* q_norm, const float* k_norm,
                                     const std::int32_t* positions, std::int32_t T,
                                     const QsaGeom& geom, YarnParams yarn,
                                     const std::int32_t* mrope_pos, std::int32_t mrope_ld,
                                     const std::int32_t* rope_delta_dev, __nv_bfloat16* q_out,
                                     cudaStream_t stream) {
  if (cache.format == model::KvFormat::BF16) {
    launch_qk_norm_rope_kv_append_df<D, model::KvFormat::BF16>(
        cache, qkv, q_norm, k_norm, positions, T, geom, yarn, mrope_pos, mrope_ld, rope_delta_dev,
        q_out, stream);
  } else if (cache.format == model::KvFormat::K8V8) {
    launch_qk_norm_rope_kv_append_df<D, model::KvFormat::K8V8>(
        cache, qkv, q_norm, k_norm, positions, T, geom, yarn, mrope_pos, mrope_ld, rope_delta_dev,
        q_out, stream);
  } else {
    launch_qk_norm_rope_kv_append_df<D, model::KvFormat::K8V4>(
        cache, qkv, q_norm, k_norm, positions, T, geom, yarn, mrope_pos, mrope_ld, rope_delta_dev,
        q_out, stream);
  }
}

template <model::IdxFormat Fmt>
void launch_idx_prep(const __nv_bfloat16* idx_qk, const std::int32_t* positions, std::int32_t T,
                     const float* q_norm, const float* k_norm, const QsaGeom& geom,
                     YarnParams yarn, const std::int32_t* mrope_pos, std::int32_t mrope_ld,
                     const std::int32_t* rope_delta_dev, __nv_bfloat16* ring, void* block_keys,
                     __nv_bfloat16* q_idx, cudaStream_t stream) {
  if (T <= 16) {
    indexer_prepare_parallel_kernel<Fmt, true><<<1, kIdxPrepWarps * 32, 0, stream>>>(
        idx_qk, positions, T, geom.indexer_heads, geom.indexer_head_dim, geom.indexer_block,
        geom.rotary_dim, geom.rope_theta, yarn, geom.rms_eps, mrope_pos, mrope_ld, rope_delta_dev,
        q_norm, k_norm, ring, block_keys, q_idx);
  } else {
    const int max_blks = (T + geom.indexer_block - 1) / geom.indexer_block;
    const int max_rows = T * geom.indexer_heads + max_blks;
    const int ctas = (max_rows + kIdxPrepWarps - 1) / kIdxPrepWarps;
    indexer_prepare_parallel_kernel<Fmt, false><<<ctas, kIdxPrepWarps * 32, 0, stream>>>(
        idx_qk, positions, T, geom.indexer_heads, geom.indexer_head_dim, geom.indexer_block,
        geom.rotary_dim, geom.rope_theta, yarn, geom.rms_eps, mrope_pos, mrope_ld, rope_delta_dev,
        q_norm, k_norm, ring, block_keys, q_idx);
    indexer_ring_update_kernel<<<1, 256, 0, stream>>>(idx_qk, positions, T, geom.indexer_heads,
                                                      geom.indexer_head_dim, ring);
  }
}

}  // namespace

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm,
                                const std::int32_t* positions, std::int32_t T, const QsaGeom& geom,
                                __nv_bfloat16* q_out, __nv_bfloat16* k_scratch, cudaStream_t stream,
                                const std::int32_t* mrope_pos, std::int32_t mrope_ld,
                                const std::int32_t* rope_delta_dev) {
  if (T <= 0) return;
  if (cache.format == model::KvFormat::K4V4 || cache.tile_to_slot != nullptr) {
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, T, geom, q_out, k_scratch, stream, mrope_pos,
                     mrope_ld, rope_delta_dev);
    qsa_kv_append(cache, k_scratch, qkv + geom.q_proj_rows() + geom.kv_dim(), geom.qkv_rows(),
                  positions, T, stream);
    return;
  }
  const YarnParams yarn = make_yarn_params(geom);
  if (geom.head_dim == 256) {
    launch_qk_norm_rope_kv_append_d<256>(cache, qkv, q_norm, k_norm, positions, T, geom, yarn,
                                         mrope_pos, mrope_ld, rope_delta_dev, q_out, stream);
  } else if (geom.head_dim == 128) {
    launch_qk_norm_rope_kv_append_d<128>(cache, qkv, q_norm, k_norm, positions, T, geom, yarn,
                                         mrope_pos, mrope_ld, rope_delta_dev, q_out, stream);
  } else if (geom.head_dim == 64) {
    launch_qk_norm_rope_kv_append_d<64>(cache, qkv, q_norm, k_norm, positions, T, geom, yarn,
                                        mrope_pos, mrope_ld, rope_delta_dev, q_out, stream);
  } else {
    throw std::invalid_argument("qsa_qk_norm_rope_kv_append: unsupported head_dim");
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_prepare(const __nv_bfloat16* idx_qk, const std::int32_t* positions, std::int32_t T,
                         const float* q_norm, const float* k_norm, const QsaGeom& geom,
                         __nv_bfloat16* ring, void* block_keys, __nv_bfloat16* q_idx,
                         cudaStream_t stream, model::IdxFormat idx_fmt,
                         const std::int32_t* mrope_pos, std::int32_t mrope_ld,
                         const std::int32_t* rope_delta_dev) {
  if (T <= 0 || geom.indexer_heads <= 0) return;
  if (geom.indexer_head_dim > 256) {
    throw std::invalid_argument("qsa_indexer_prepare: indexer_head_dim > 256 not supported");
  }
  const YarnParams yarn = make_yarn_params(geom);
  if (idx_fmt == model::IdxFormat::Q4_0) {
    launch_idx_prep<model::IdxFormat::Q4_0>(idx_qk, positions, T, q_norm, k_norm, geom, yarn,
                                            mrope_pos, mrope_ld, rope_delta_dev, ring, block_keys,
                                            q_idx, stream);
  } else if (idx_fmt == model::IdxFormat::FP8) {
    launch_idx_prep<model::IdxFormat::FP8>(idx_qk, positions, T, q_norm, k_norm, geom, yarn,
                                           mrope_pos, mrope_ld, rope_delta_dev, ring, block_keys,
                                           q_idx, stream);
  } else {
    launch_idx_prep<model::IdxFormat::BF16>(idx_qk, positions, T, q_norm, k_norm, geom, yarn,
                                            mrope_pos, mrope_ld, rope_delta_dev, ring, block_keys,
                                            q_idx, stream);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

namespace {

template <model::IdxFormat Fmt, int ScanMode>
void dispatch_idx_scan(const __nv_bfloat16* q_sub, const void* block_keys,
                       const std::int32_t* pos_sub, int n_eff, const QsaGeom& geom,
                       const QsaIndexerOpts& opts, IdxWsLayout ws, cudaStream_t stream) {
  constexpr int kScanCtas = 512;
  if constexpr (Fmt == model::IdxFormat::BF16 && ScanMode == 0) {
    if (geom.indexer_head_dim == 128 && geom.indexer_heads == 4 && opts.head_bonus == 0.0f &&
        n_eff >= 1 && n_eff <= 8 && current_device_sm_qsa() >= 80) {
      constexpr int kTcCtas = 128;
      if (n_eff <= 4) {
        indexer_score_tc_bf16_kernel<1><<<kTcCtas, 256, 0, stream>>>(
            q_sub, static_cast<const __nv_bfloat16*>(block_keys), pos_sub, n_eff,
            geom.indexer_block, geom.indexer_top_blocks, ws);
      } else {
        indexer_score_tc_bf16_kernel<2><<<kTcCtas, 256, 0, stream>>>(
            q_sub, static_cast<const __nv_bfloat16*>(block_keys), pos_sub, n_eff,
            geom.indexer_block, geom.indexer_top_blocks, ws);
      }
      return;
    }
  }
  if constexpr (Fmt == model::IdxFormat::Q4_0) {
    if (geom.indexer_head_dim == 128 && geom.indexer_heads <= 4) {
      if (n_eff == 1) {
        indexer_scan_q4_dp4a_kernel<ScanMode, 1><<<kScanCtas, 256, 0, stream>>>(
            q_sub, block_keys, pos_sub, n_eff, geom.indexer_heads, geom.indexer_block,
            geom.indexer_top_blocks, opts.head_bonus, ws);
      } else if (n_eff == 8) {
        indexer_scan_q4_dp4a_kernel<ScanMode, 8><<<kScanCtas, 256, 0, stream>>>(
            q_sub, block_keys, pos_sub, n_eff, geom.indexer_heads, geom.indexer_block,
            geom.indexer_top_blocks, opts.head_bonus, ws);
      } else {
        indexer_scan_q4_dp4a_kernel<ScanMode, 0><<<kScanCtas, 256, 0, stream>>>(
            q_sub, block_keys, pos_sub, n_eff, geom.indexer_heads, geom.indexer_block,
            geom.indexer_top_blocks, opts.head_bonus, ws);
      }
      return;
    }
  }
  indexer_scan_kernel<Fmt, ScanMode><<<kScanCtas, 256, 0, stream>>>(
      q_sub, block_keys, pos_sub, n_eff, geom.indexer_heads, geom.indexer_head_dim,
      geom.indexer_block, geom.indexer_top_blocks, opts.head_bonus, ws);
}

template <model::IdxFormat Fmt>
void launch_indexer_batch(const __nv_bfloat16* q_sub, const void* block_keys,
                          const std::int32_t* pos_sub, int n, int n_eff, const QsaGeom& geom,
                          const QsaIndexerOpts& opts, IdxWsLayout ws, std::int32_t* sel_sub,
                          std::int32_t* cnt_sub, cudaStream_t stream) {
  // Pass 1: Direct score if nb_hi <= 32768, else 32K strided seed sample.
  dispatch_idx_scan<Fmt, 0>(q_sub, block_keys, pos_sub, n_eff, geom, opts, ws, stream);
  const bool short_ctx =
      (opts.max_blocks_cap > 0 && opts.max_blocks_cap <= kQsaIndexerSeedBlocks);
  if (!short_ctx) {
    // Pass 1b: Exact K-th seed threshold (only reachable when max_ctx > 131,072).
    indexer_thresh_kernel<false><<<n_eff, 256, 0, stream>>>(
        pos_sub, n_eff, geom.indexer_block, geom.indexer_top_blocks, ws);
    // Pass 2: Full fused filter scan.
    dispatch_idx_scan<Fmt, 1>(q_sub, block_keys, pos_sub, n_eff, geom, opts, ws, stream);
    // Pass 2b: Exact overflow rescue (only if >131K candidates beat seed threshold).
    indexer_thresh_kernel<true><<<n_eff, 256, 0, stream>>>(
        pos_sub, n_eff, geom.indexer_block, geom.indexer_top_blocks, ws);
    dispatch_idx_scan<Fmt, 2>(q_sub, block_keys, pos_sub, n_eff, geom, opts, ws, stream);
  }
  // Pass 3: Exact parallel 8-bit radix top-K + 12-bit SMEM fast path + optional EXPAND / shared_idx.
  indexer_finalize_topk_kernel<<<n_eff, 256, 0, stream>>>(
      pos_sub, n, n_eff, geom.indexer_block, geom.indexer_top_blocks, opts.expand_window, ws,
      sel_sub, cnt_sub);
}

}  // namespace

void qsa_indexer_score_topk(const __nv_bfloat16* q_idx, const void* block_keys,
                            const std::int32_t* positions, std::int32_t T, const QsaGeom& geom,
                            void* workspace, std::int32_t* selected, std::int32_t* counts,
                            cudaStream_t stream, const QsaIndexerOpts& opts) {
  if (T <= 0 || geom.indexer_top_blocks <= 0) return;
  const IdxWsLayout ws = parse_idx_ws(workspace);
  const bool use_shared = opts.shared_idx && (T > 1 && T <= kQsaIndexerScoreBatch);
  for (std::int32_t t0 = 0; t0 < T; t0 += kQsaIndexerScoreBatch) {
    const std::int32_t n = std::min(kQsaIndexerScoreBatch, T - t0);
    const std::int32_t n_eff = use_shared ? 1 : n;
    const __nv_bfloat16* q_sub =
        q_idx + static_cast<std::int64_t>(t0) * geom.indexer_heads * geom.indexer_head_dim;
    const std::int32_t* pos_sub = positions + t0;
    std::int32_t* sel_sub = selected + static_cast<std::int64_t>(t0) * geom.indexer_top_blocks;
    std::int32_t* cnt_sub = counts + t0;
    if (opts.format == model::IdxFormat::Q4_0) {
      launch_indexer_batch<model::IdxFormat::Q4_0>(q_sub, block_keys, pos_sub, n, n_eff, geom, opts,
                                                   ws, sel_sub, cnt_sub, stream);
    } else if (opts.format == model::IdxFormat::FP8) {
      launch_indexer_batch<model::IdxFormat::FP8>(q_sub, block_keys, pos_sub, n, n_eff, geom, opts,
                                                  ws, sel_sub, cnt_sub, stream);
    } else {
      launch_indexer_batch<model::IdxFormat::BF16>(q_sub, block_keys, pos_sub, n, n_eff, geom, opts,
                                                   ws, sel_sub, cnt_sub, stream);
    }
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t T, const QsaGeom& geom,
                   __nv_bfloat16* out, cudaStream_t stream, void* workspace,
                   std::size_t workspace_bytes, std::int32_t first_pos,
                   std::int32_t sealed_end_pos) {
  if (T <= 0) return;
  if (detail::try_launch_qsa_attention_tc(cache, q, qkv, positions, selected, counts, T, geom, out,
                                          stream, workspace, workspace_bytes, first_pos,
                                          sealed_end_pos)) {
    return;
  }
  if (geom.head_dim == 256) {
    launch_attn_d<256>(cache, q, qkv, positions, selected, counts, T, geom, out, stream);
  } else if (geom.head_dim == 128) {
    launch_attn_d<128>(cache, q, qkv, positions, selected, counts, T, geom, out, stream);
  } else if (geom.head_dim == 64) {
    launch_attn_d<64>(cache, q, qkv, positions, selected, counts, T, geom, out, stream);
  } else {
    throw std::invalid_argument("qsa_attention: unsupported head_dim");
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_kv_slice_bytes(const QsaKvCache& cache, std::int32_t tok_start,
                               std::int32_t tok_count, std::int32_t idx_block,
                               std::int32_t idx_dim, model::IdxFormat idx_fmt) noexcept {
  const std::size_t slots = static_cast<std::size_t>(tok_count) * cache.kv_heads;
  const std::size_t D = static_cast<std::size_t>(cache.head_dim);
  std::size_t bytes = 0;
  if (cache.format == model::KvFormat::BF16) {
    bytes += slots * D * 2;  // k
    bytes += slots * D * 2;  // v
  } else if (cache.format == model::KvFormat::K8V8) {
    bytes += slots * D;      // k
    bytes += slots * 2;      // k_scale
    bytes += slots * D;      // v
    bytes += slots * 2;      // v_scale
  } else if (cache.format == model::KvFormat::K4V4) {
    const std::size_t code_b = cache.is_loop_delta ? (slots * (D / 4)) : (slots * (D / 2));
    const std::size_t tiles = static_cast<std::size_t>(tok_count / kQsaBmsTile);
    const std::size_t bms_b = tiles * cache.kv_heads * qsa_bms_rec_bytes(cache.head_dim);
    bytes += code_b + slots * 2 + code_b + slots * 2 + bms_b + bms_b;
    if (tok_start == 0) {
      const std::size_t sink_slots =
          static_cast<std::size_t>(std::min(cache.capacity_tokens, kQsaSinkToks)) * cache.kv_heads;
      bytes += sink_slots * D * 2 * 2;  // sink_k + sink_v
    }
  } else {
    // K8V4
    bytes += slots * D;         // k
    bytes += slots * 2;         // k_scale
    bytes += slots * (D / 2);   // v
    bytes += slots * (D / 16);  // v_scale
  }
  if (idx_block > 0 && idx_dim > 0) {
    const std::int32_t blks = tok_count / idx_block;
    bytes += qsa_indexer_block_bytes(blks, idx_dim, idx_fmt);
  }
  return bytes;
}

void qsa_copy_kv_slice(const QsaKvCache& cache, void* idx_block_keys, std::int32_t tok_start,
                       std::int32_t tok_count, std::int32_t idx_block, std::int32_t idx_dim,
                       model::IdxFormat idx_fmt, void* host_buf, bool to_host, cudaStream_t stream) {
  auto* hp = static_cast<std::uint8_t*>(host_buf);
  const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  auto xfer = [&](void* dev_ptr, std::size_t off, std::size_t n) {
    if (n == 0) return;
    auto* dp = static_cast<std::uint8_t*>(dev_ptr) + off;
    if (to_host) {
      QWUNNER_CUDA_CHECK(cudaMemcpyAsync(hp, dp, n, kind, stream));
    } else {
      QWUNNER_CUDA_CHECK(cudaMemcpyAsync(dp, hp, n, kind, stream));
    }
    hp += n;
  };

  const std::size_t s0 = static_cast<std::size_t>(tok_start) * cache.kv_heads;
  const std::size_t sn = static_cast<std::size_t>(tok_count) * cache.kv_heads;
  const std::size_t D = static_cast<std::size_t>(cache.head_dim);

  if (cache.format == model::KvFormat::BF16) {
    xfer(cache.k, s0 * D * 2, sn * D * 2);
    xfer(cache.v, s0 * D * 2, sn * D * 2);
  } else if (cache.format == model::KvFormat::K8V8) {
    xfer(cache.k, s0 * D, sn * D);
    xfer(cache.k_scale, s0 * 2, sn * 2);
    xfer(cache.v, s0 * D, sn * D);
    xfer(cache.v_scale, s0 * 2, sn * 2);
  } else if (cache.format == model::KvFormat::K4V4) {
    const std::size_t cs = cache.is_loop_delta ? (D / 4) : (D / 2);
    xfer(cache.k, s0 * cs, sn * cs);
    xfer(cache.k_scale, s0 * 2, sn * 2);
    xfer(cache.v, s0 * cs, sn * cs);
    xfer(cache.v_scale, s0 * 2, sn * 2);
    const std::size_t t0 = static_cast<std::size_t>(tok_start / kQsaBmsTile);
    const std::size_t tn = static_cast<std::size_t>(tok_count / kQsaBmsTile);
    const std::size_t rec = qsa_bms_rec_bytes(cache.head_dim);
    xfer(cache.bms_k, t0 * cache.kv_heads * rec, tn * cache.kv_heads * rec);
    xfer(cache.bms_v, t0 * cache.kv_heads * rec, tn * cache.kv_heads * rec);
    if (tok_start == 0) {
      const std::size_t sink_b =
          static_cast<std::size_t>(std::min(cache.capacity_tokens, kQsaSinkToks)) *
          cache.kv_heads * D * 2;
      xfer(cache.sink_k, 0, sink_b);
      xfer(cache.sink_v, 0, sink_b);
    }
  } else {
    xfer(cache.k, s0 * D, sn * D);
    xfer(cache.k_scale, s0 * 2, sn * 2);
    xfer(cache.v, s0 * (D / 2), sn * (D / 2));
    xfer(cache.v_scale, s0 * (D / 16), sn * (D / 16));
  }

  if (idx_block_keys != nullptr && idx_block > 0 && idx_dim > 0) {
    const std::size_t per_blk = qsa_indexer_block_stride(idx_dim, idx_fmt);
    const std::size_t b0 = static_cast<std::size_t>(tok_start / idx_block);
    const std::size_t bn = static_cast<std::size_t>(tok_count / idx_block);
    xfer(idx_block_keys, b0 * per_blk, bn * per_blk);
  }
}

std::size_t qsa_ephemeral_bytes(const QsaKvCache& cache, std::int32_t idx_dim) noexcept {
  std::size_t bytes = 0;
  if (cache.format == model::KvFormat::K4V4) {
    const std::size_t ring_b = static_cast<std::size_t>(kQsaRingToks) * cache.kv_heads *
                               static_cast<std::size_t>(cache.head_dim) * 2;
    bytes += ring_b * 2;  // ring_k + ring_v
  }
  if (idx_dim > 0) {
    bytes += 16ull * static_cast<std::size_t>(idx_dim) * 2;  // idx_ring BF16 [16, idx_dim]
  }
  return bytes;
}

void qsa_copy_ephemeral(const QsaKvCache& cache, void* idx_ring, std::int32_t idx_dim,
                        void* host_buf, bool to_host, cudaStream_t stream) {
  auto* hp = static_cast<std::uint8_t*>(host_buf);
  const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  auto xfer = [&](void* dev_ptr, std::size_t n) {
    if (dev_ptr == nullptr || n == 0) return;
    if (to_host) {
      QWUNNER_CUDA_CHECK(cudaMemcpyAsync(hp, dev_ptr, n, kind, stream));
    } else {
      QWUNNER_CUDA_CHECK(cudaMemcpyAsync(dev_ptr, hp, n, kind, stream));
    }
    hp += n;
  };
  if (cache.format == model::KvFormat::K4V4) {
    const std::size_t ring_b = static_cast<std::size_t>(kQsaRingToks) * cache.kv_heads *
                               static_cast<std::size_t>(cache.head_dim) * 2;
    xfer(cache.ring_k, ring_b);
    xfer(cache.ring_v, ring_b);
  }
  if (idx_ring != nullptr && idx_dim > 0) {
    xfer(idx_ring, 16ull * static_cast<std::size_t>(idx_dim) * 2);
  }
}

}  // namespace qwunner::kernels
