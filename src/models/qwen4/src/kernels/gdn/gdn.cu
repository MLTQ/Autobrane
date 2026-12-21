// Gated DeltaNet (GDN) CUDA kernels for Qwunner (sm_89 / sm_120a).
// Chunked WY prefill, vectorized conv1d, and fused deferred-fold recurrence adapted from
// satellitedown/qwengine (Apache-2.0) and generalized to Qwunner's dynamic GdnGeom.

#include "kernels/gdn/gdn.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qwunner::kernels {
namespace {

constexpr int kWarpSize = 32;
constexpr int kStateDim = 128;
constexpr int kDvPerWarp = 4;
constexpr int kNumWarps = 4;
constexpr int kBlockDv = kNumWarps * kDvPerWarp;  // 16
constexpr int kQkPerLane = kStateDim / kWarpSize;  // 4
constexpr int kStateTiles = kStateDim / kBlockDv;  // 8
constexpr float kOutputScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr int kMaxStagedT = 8;

static_assert(kStateDim == 128 && kQkPerLane == 4 && kStateTiles == 8);

inline bool is_aligned(const void* p, std::uintptr_t a) noexcept {
  return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

inline std::size_t align256(std::size_t x) noexcept { return (x + 255ull) & ~255ull; }

// ============================================================================
// Common GDN Device Helpers (bit-exact across decode, verify, replay, prefill)
// ============================================================================

struct RawQkLane {
  float v[kQkPerLane];
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
  const uint2 pack = load_vec<uint2>(base + dqk_base);
  const float2 lo = bf16x2_to_float2(pack.x);
  const float2 hi = bf16x2_to_float2(pack.y);
  RawQkLane out;
  out.v[0] = lo.x;
  out.v[1] = lo.y;
  out.v[2] = hi.x;
  out.v[3] = hi.y;
  return out;
}

__device__ __forceinline__ float lane_sumsq(const float (&v)[kQkPerLane]) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kQkPerLane; ++i) s = fmaf(v[i], v[i], s);
  return s;
}

__device__ __forceinline__ float head_l2_scale(float lane_partial, float eps, int lane) {
  const float sum = warp_sum(lane_partial);
  const float inv = (lane == 0) ? rsqrtf(sum + eps) : 0.f;
  return __shfl_sync(0xffffffffu, inv, 0);
}

__device__ __forceinline__ void row_partials(const float (&state)[kDvPerWarp][kQkPerLane],
                                             const float (&vec)[kQkPerLane],
                                             float (&partial)[kDvPerWarp]) {
#pragma unroll
  for (int r = 0; r < kDvPerWarp; ++r) {
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) acc = fmaf(state[r][c], vec[c], acc);
    partial[r] = acc;
  }
}

// 6-shuffle pairwise tree sum of 4 rows across a 32-lane warp (vs 20 shuffles for 4x warp_sum).
// Lanes 8*r .. 8*r+7 receive the exact sum of row r.
__device__ __forceinline__ float gdn_row_sums(const float (&partial)[kDvPerWarp], int lane) {
  const bool upper16 = (lane & 16) != 0;
  const float pair0 = (upper16 ? partial[2] : partial[0]) +
                      __shfl_xor_sync(0xffffffffu, upper16 ? partial[0] : partial[2], 16);
  const float pair1 = (upper16 ? partial[3] : partial[1]) +
                      __shfl_xor_sync(0xffffffffu, upper16 ? partial[1] : partial[3], 16);
  const bool upper8 = (lane & 8) != 0;
  float sum = (upper8 ? pair1 : pair0) + __shfl_xor_sync(0xffffffffu, upper8 ? pair0 : pair1, 8);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  return sum;
}

__device__ __forceinline__ float gdn_delta(float beta, float value, float alpha, float proj) {
  return beta * fmaf(-alpha, proj, value);
}

__device__ __forceinline__ float gdn_update(float alpha, float st, float delta, float key) {
  return fmaf(delta, key, alpha * st);
}

__device__ __forceinline__ void load_state_tile_cg(float (&state)[kDvPerWarp][kQkPerLane],
                                                   const float* head_base, std::uint32_t dv_base,
                                                   std::uint32_t dqk_base) {
#pragma unroll
  for (int r = 0; r < kDvPerWarp; ++r) {
    const float4 v =
        ld_f4_cg_256B(head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base);
    state[r][0] = v.x;
    state[r][1] = v.y;
    state[r][2] = v.z;
    state[r][3] = v.w;
  }
}

__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 float* head_base, std::uint32_t dv_base,
                                                 std::uint32_t dqk_base) {
#pragma unroll
  for (int r = 0; r < kDvPerWarp; ++r) {
    store_vec(head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base,
              make_float4(state[r][0], state[r][1], state[r][2], state[r][3]));
  }
}

__device__ __forceinline__ float conv4_silu(float4 w, __nv_bfloat16 x0, __nv_bfloat16 x1,
                                            __nv_bfloat16 x2, __nv_bfloat16 x3) {
  float acc = w.x * __bfloat162float(x0);
  acc = fmaf(w.y, __bfloat162float(x1), acc);
  acc = fmaf(w.z, __bfloat162float(x2), acc);
  acc = fmaf(w.w, __bfloat162float(x3), acc);
  return silu_f(acc);
}

__device__ __forceinline__ __nv_bfloat162 conv4_silu_pair(float4 w0, float4 w1,
                                                          __nv_bfloat162 x0, __nv_bfloat162 x1,
                                                          __nv_bfloat162 x2, __nv_bfloat162 x3) {
  const float2 f0 = __bfloat1622float2(x0);
  const float2 f1 = __bfloat1622float2(x1);
  const float2 f2 = __bfloat1622float2(x2);
  const float2 f3 = __bfloat1622float2(x3);
  float a0 = w0.x * f0.x;
  a0 = fmaf(w0.y, f1.x, a0);
  a0 = fmaf(w0.z, f2.x, a0);
  a0 = fmaf(w0.w, f3.x, a0);
  float a1 = w1.x * f0.y;
  a1 = fmaf(w1.y, f1.y, a1);
  a1 = fmaf(w1.z, f2.y, a1);
  a1 = fmaf(w1.w, f3.y, a1);
  return __floats2bfloat162_rn(silu_f(a0), silu_f(a1));
}

// ============================================================================
// 1. Causal Depthwise Conv1D + SiLU (Vectorized Prefill & Deferred-Fold Decode)
// ============================================================================

__device__ __forceinline__ void load_conv_history2(
    __nv_bfloat162& s0, __nv_bfloat162& s1, __nv_bfloat162& s2,
    const __nv_bfloat16* __restrict__ history, const __nv_bfloat16* __restrict__ qkv_replay_base,
    std::int64_t C, std::int32_t max_replay_T, std::int64_t c2, const GdnPendingFold& pf) {
  if (pf.commit <= 0 || qkv_replay_base == nullptr) {
    s0 = ld_bf162_cg(history + c2);
    s1 = ld_bf162_cg(history + C + c2);
    s2 = ld_bf162_cg(history + 2 * C + c2);
    return;
  }
  const __nv_bfloat16* rec =
      qkv_replay_base + static_cast<std::int64_t>(pf.bank) * max_replay_T * C + c2;
  const auto tap = [&](std::int32_t t) { return ld_bf162_cg(rec + static_cast<std::int64_t>(t) * C); };
  if (pf.commit == 1) {
    s0 = ld_bf162_cg(history + C + c2);
    s1 = ld_bf162_cg(history + 2 * C + c2);
    s2 = tap(0);
  } else if (pf.commit == 2) {
    s0 = ld_bf162_cg(history + 2 * C + c2);
    s1 = tap(0);
    s2 = tap(1);
  } else {
    s0 = tap(pf.commit - 3);
    s1 = tap(pf.commit - 2);
    s2 = tap(pf.commit - 1);
  }
}

// Vectorized 2-channel/thread conv1d for decode (T=1) & verify-record (T<=8) with deferred fold.
// When `commit_state == false && pending != nullptr`, folds pending conv history into `conv_state`
// and writes new conv_out + qkv_replay into bank = (pf.commit > 0 ? pf.bank ^ 1 : 0).
template <bool CommitState>
__global__ void __launch_bounds__(128)
    gdn_conv_vec2_kernel(const __nv_bfloat16* __restrict__ qkv, std::int64_t qkv_ld,
                         const float* __restrict__ conv_w, __nv_bfloat16* __restrict__ conv_state,
                         __nv_bfloat16* __restrict__ conv_out_base, std::int64_t C, int T,
                         __nv_bfloat16* __restrict__ qkv_replay_base, int max_replay_T,
                         const GdnPendingFold* __restrict__ pending) {
  const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t c2 = 2 * p;
  if (c2 >= C) return;

  const float4 w0 = load_vec<float4>(conv_w + c2 * 4);
  const float4 w1 = load_vec<float4>(conv_w + (c2 + 1) * 4);

  GdnPendingFold pf{0, 0};
  if (pending != nullptr) pf = *pending;

  __nv_bfloat162 s0, s1, s2;
  load_conv_history2(s0, s1, s2, conv_state, qkv_replay_base, C, max_replay_T, c2, pf);

  std::int32_t write_bank = 0;
  if constexpr (!CommitState) {
    if (pf.commit > 0) {
      store_vec(conv_state + c2, s0);
      store_vec(conv_state + C + c2, s1);
      store_vec(conv_state + 2 * C + c2, s2);
      write_bank = pf.bank ^ 1;
    }
  }

  __nv_bfloat16* out_dst =
      (!CommitState && pending != nullptr)
          ? (conv_out_base + static_cast<std::int64_t>(write_bank) * max_replay_T * C + c2)
          : (conv_out_base + c2);
  __nv_bfloat16* rec_dst =
      qkv_replay_base
          ? (qkv_replay_base + static_cast<std::int64_t>(write_bank) * max_replay_T * C + c2)
          : nullptr;

  for (int t = 0; t < T; ++t) {
    const __nv_bfloat162 x3 = load_vec<__nv_bfloat162>(qkv + static_cast<std::int64_t>(t) * qkv_ld + c2);
    if (rec_dst) store_vec(rec_dst + static_cast<std::int64_t>(t) * C, x3);
    store_vec(out_dst + static_cast<std::int64_t>(t) * C, conv4_silu_pair(w0, w1, s0, s1, s2, x3));
    s0 = s1;
    s1 = s2;
    s2 = x3;
  }

  if constexpr (CommitState) {
    store_vec(conv_state + c2, s0);
    store_vec(conv_state + C + c2, s1);
    store_vec(conv_state + 2 * C + c2, s2);
  }
}

// Vectorized 4-channel shift-register prefill conv1d (loads weights once per 32-token tile).
template <int TokTile>
__global__ void __launch_bounds__(256)
    gdn_conv_prefill_vec4_kernel(const __nv_bfloat16* __restrict__ qkv, std::int64_t qkv_ld,
                                 const float* __restrict__ conv_w,
                                 const __nv_bfloat16* __restrict__ state_in,
                                 __nv_bfloat16* __restrict__ conv_out, std::int64_t C, int T) {
  const std::int64_t c0 = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  const int t0 = static_cast<int>(blockIdx.y) * TokTile;
  if (c0 >= C || t0 >= T) return;
  const int t_end = (t0 + TokTile < T) ? (t0 + TokTile) : T;

  const float4 w0 = load_vec<float4>(conv_w + (c0 + 0) * 4);
  const float4 w1 = load_vec<float4>(conv_w + (c0 + 1) * 4);
  const float4 w2 = load_vec<float4>(conv_w + (c0 + 2) * 4);
  const float4 w3 = load_vec<float4>(conv_w + (c0 + 3) * 4);

  auto load4 = [&](int pos) {
    const __nv_bfloat16* src =
        (pos < 0) ? (state_in + static_cast<std::int64_t>(pos + 3) * C + c0)
                  : (qkv + static_cast<std::int64_t>(pos) * qkv_ld + c0);
    return load_vec<uint2>(src);
  };
  auto lo_bf = [](std::uint32_t u) { return __ushort_as_bfloat16(static_cast<std::uint16_t>(u)); };
  auto hi_bf = [](std::uint32_t u) { return __ushort_as_bfloat16(static_cast<std::uint16_t>(u >> 16)); };

  const std::uint64_t pol = l2_evict_first_policy();
  uint2 s0 = load4(t0 - 3);
  uint2 s1 = load4(t0 - 2);
  uint2 s2 = load4(t0 - 1);

  for (int t = t0; t < t_end; ++t) {
    const uint2 x3 = ldg_stream_u2(qkv + static_cast<std::int64_t>(t) * qkv_ld + c0, pol);
    const float r0 = conv4_silu(w0, lo_bf(s0.x), lo_bf(s1.x), lo_bf(s2.x), lo_bf(x3.x));
    const float r1 = conv4_silu(w1, hi_bf(s0.x), hi_bf(s1.x), hi_bf(s2.x), hi_bf(x3.x));
    const float r2 = conv4_silu(w2, lo_bf(s0.y), lo_bf(s1.y), lo_bf(s2.y), lo_bf(x3.y));
    const float r3 = conv4_silu(w3, hi_bf(s0.y), hi_bf(s1.y), hi_bf(s2.y), hi_bf(x3.y));
    const uint2 packed = make_uint2(pack_bf16x2(r0, r1), pack_bf16x2(r2, r3));
    store_vec(conv_out + static_cast<std::int64_t>(t) * C + c0, packed);
    s0 = s1;
    s1 = s2;
    s2 = x3;
  }
}

__global__ void gdn_conv_prefill_state_kernel(const __nv_bfloat16* __restrict__ qkv,
                                              std::int64_t qkv_ld,
                                              __nv_bfloat16* __restrict__ conv_state,
                                              std::int64_t C, int T) {
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const __nv_bfloat16 old[3] = {conv_state[c], conv_state[C + c], conv_state[2 * C + c]};
  for (int s = 0; s < 3; ++s) {
    const int pos = T - 3 + s;
    conv_state[s * C + c] =
        (pos < 0) ? old[pos + 3] : qkv[static_cast<std::int64_t>(pos) * qkv_ld + c];
  }
}

// Generic scalar fallback (unaligned or odd C).
__global__ void gdn_conv_silu_scalar_kernel(const __nv_bfloat16* __restrict__ qkv,
                                            std::int64_t qkv_ld, const float* __restrict__ conv_w,
                                            __nv_bfloat16* __restrict__ conv_state,
                                            __nv_bfloat16* __restrict__ conv_out, std::int64_t C,
                                            int T, bool commit_state,
                                            __nv_bfloat16* __restrict__ qkv_replay_out) {
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const float4 w = load_vec<float4>(conv_w + c * 4);
  float h0 = __bfloat162float(conv_state[0 * C + c]);
  float h1 = __bfloat162float(conv_state[1 * C + c]);
  float h2 = __bfloat162float(conv_state[2 * C + c]);
  for (int t = 0; t < T; ++t) {
    const __nv_bfloat16 x_bf = qkv[static_cast<std::int64_t>(t) * qkv_ld + c];
    if (qkv_replay_out) qkv_replay_out[static_cast<std::int64_t>(t) * C + c] = x_bf;
    const float x = __bfloat162float(x_bf);
    float acc = w.x * h0;
    acc = fmaf(w.y, h1, acc);
    acc = fmaf(w.z, h2, acc);
    acc = fmaf(w.w, x, acc);
    conv_out[static_cast<std::int64_t>(t) * C + c] = __float2bfloat16_rn(silu_f(acc));
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
  if (commit_state) {
    conv_state[0 * C + c] = __float2bfloat16_rn(h0);
    conv_state[1 * C + c] = __float2bfloat16_rn(h1);
    conv_state[2 * C + c] = __float2bfloat16_rn(h2);
  }
}

// ============================================================================
// 2. Gating Kernel (used during prefill; fused in-kernel during decode/verify)
// ============================================================================

__global__ void gdn_gating_kernel(const float* __restrict__ ab, const float* __restrict__ A_log,
                                  const float* __restrict__ dt_bias, float* __restrict__ g_out,
                                  float* __restrict__ beta_out, int v_heads, int T) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(T) * v_heads;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / v_heads);
  const int h = static_cast<int>(idx - static_cast<std::int64_t>(t) * v_heads);
  const float a = ab[static_cast<std::int64_t>(t) * (2 * v_heads) + h];
  const float b = ab[static_cast<std::int64_t>(t) * (2 * v_heads) + v_heads + h];
  g_out[idx] = -expf(A_log[h]) * softplus_f(a + dt_bias[h]);
  beta_out[idx] = sigmoid_f(b);
}

// ============================================================================
// 3. Direct Per-Token Recurrence (4 rows/warp, 6-shuffle pairwise sum)
// ============================================================================

__global__ void __launch_bounds__(kWarpSize * kNumWarps, 2)
    gdn_direct_kernel(const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
                      const float* __restrict__ beta, float* __restrict__ state,
                      __nv_bfloat16* __restrict__ core_out, int qk_heads, int v_heads, int T,
                      float eps, bool commit_state) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const std::uint32_t vh = static_cast<std::uint32_t>(blockIdx.x);
  const std::uint32_t qkh = vh / static_cast<std::uint32_t>(v_heads / qk_heads);
  const std::uint32_t dv_base = static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
  const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
  const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;
  const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

  const std::int64_t key_dim = static_cast<std::int64_t>(qk_heads) * kStateDim;
  const std::int64_t val_dim = static_cast<std::int64_t>(v_heads) * kStateDim;
  const std::int64_t conv_c = 2 * key_dim + val_dim;

  __align__(16) float st[kDvPerWarp][kQkPerLane];
  load_state_tile_cg(st, state + head_off, dv_base, dqk_base);

  for (int t = 0; t < T; ++t) {
    const __nv_bfloat16* row = conv_out + static_cast<std::int64_t>(t) * conv_c;
    const RawQkLane k_lane = load_raw_qk_lane(row + key_dim + static_cast<std::int64_t>(qkh) * kStateDim, dqk_base);
    const float k_sc = head_l2_scale(lane_sumsq(k_lane.v), eps, lane);
    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) key[c] = k_lane.v[c] * k_sc;

    const std::int64_t gidx = static_cast<std::int64_t>(t) * v_heads + vh;
    const float alpha = expf(g[gidx]);
    const float bt = beta[gidx];
    const float v_r = __bfloat162float(row[2 * key_dim + static_cast<std::int64_t>(vh) * kStateDim + dv_base + owned_row]);

    float partial[kDvPerWarp];
    row_partials(st, key, partial);
    const float owned_delta = gdn_delta(bt, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
      const float delta = __shfl_sync(0xffffffffu, owned_delta, r * 8);
#pragma unroll
      for (int c = 0; c < kQkPerLane; ++c) st[r][c] = gdn_update(alpha, st[r][c], delta, key[c]);
    }

    const RawQkLane q_lane = load_raw_qk_lane(row + static_cast<std::int64_t>(qkh) * kStateDim, dqk_base);
    const float q_sc = head_l2_scale(lane_sumsq(q_lane.v), eps, lane);
    float query[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) query[c] = q_lane.v[c] * q_sc;
    row_partials(st, query, partial);
    const float attn_val = gdn_row_sums(partial, lane);
    if ((lane & 7) == 0) {
      core_out[static_cast<std::int64_t>(t) * val_dim + static_cast<std::int64_t>(vh) * kStateDim +
               dv_base + owned_row] = __float2bfloat16_rn(attn_val * kOutputScale);
    }
  }
  if (commit_state) store_state_tile(st, state + head_off, dv_base, dqk_base);
}

// ============================================================================
// 4. Chunkwise Parallel WY Tensor-Core GDN Prefill (64-token chunks, m16n8k16)
// ============================================================================

constexpr int kBT = 64;
constexpr int kD = 128;
constexpr int kPadD = kD + 8;       // 136 bf16 = 272 B (conflict-free ldmatrix)
constexpr int kPadA = kBT + 8;      // 72 bf16 = 144 B
constexpr int kVTile = 32;          // 32 V rows per scan CTA
constexpr int kPadV = kVTile + 8;   // 40 bf16 = 80 B
constexpr int kPrefillThreads = 256;
constexpr int kMaxStripeChunks = 16;

struct ChunkBuffers {
  __nv_bfloat16* qn;   // [C][qk_heads][64][128]
  __nv_bfloat16* kn;   // [C][qk_heads][64][128]
  __nv_bfloat16* U;    // [C][v_heads][64][128]
  __nv_bfloat16* W;    // [C][v_heads][64][128]
  __nv_bfloat16* aqk;  // [C][v_heads][64][64]
  float* eg;           // [C][v_heads][64]
  float* ekd;          // [C][v_heads][64]
  float* dlast;        // [C][v_heads]
};

struct PrefillPlan {
  std::size_t off_qn = 0, off_kn = 0, off_U = 0, off_W = 0, off_aqk = 0;
  std::size_t off_eg = 0, off_ekd = 0, off_dlast = 0, total = 0;
};

PrefillPlan build_prefill_plan(const GdnGeom& g, int chunks) noexcept {
  PrefillPlan p{};
  if (chunks <= 0) return p;
  const std::size_t c = static_cast<std::size_t>(chunks);
  const std::size_t qkh = static_cast<std::size_t>(g.qk_heads);
  const std::size_t vh = static_cast<std::size_t>(g.v_heads);
  std::size_t cur = 0;
  auto alloc = [&](std::size_t bytes) {
    const std::size_t off = cur;
    cur = align256(cur + bytes);
    return off;
  };
  p.off_qn = alloc(c * qkh * kBT * kD * sizeof(__nv_bfloat16));
  p.off_kn = alloc(c * qkh * kBT * kD * sizeof(__nv_bfloat16));
  p.off_U = alloc(c * vh * kBT * kD * sizeof(__nv_bfloat16));
  p.off_W = alloc(c * vh * kBT * kD * sizeof(__nv_bfloat16));
  p.off_aqk = alloc(c * vh * kBT * kBT * sizeof(__nv_bfloat16));
  p.off_eg = alloc(c * vh * kBT * sizeof(float));
  p.off_ekd = alloc(c * vh * kBT * sizeof(float));
  p.off_dlast = alloc(c * vh * sizeof(float));
  p.total = cur;
  return p;
}

template <int QkGroup>
struct PrepareSmem {
  static constexpr int kKsBytes = kBT * kPadD * sizeof(__nv_bfloat16);   // 17408 B
  static constexpr int kQsBytes = kBT * kPadD * sizeof(__nv_bfloat16);   // 17408 B (>= 64*64*4)
  static constexpr int kKkLowElems = kBT * (kBT - 1) / 2;                // 2016
  static constexpr int kKkLowBytes = kKkLowElems * sizeof(float);        // 8064 B
  static constexpr int kOffKs = 0;
  static constexpr int kOffQs = kOffKs + kKsBytes;
  static constexpr int kOffKkLow = kOffQs + kQsBytes;
  static constexpr int kOffG = kOffKkLow + kKkLowBytes;
  static constexpr int kOffBt = kOffG + QkGroup * kBT * sizeof(float);
  static constexpr int kOffBtEg = kOffBt + QkGroup * kBT * sizeof(float);
  static constexpr int kTotalBytes = kOffBtEg + QkGroup * kBT * sizeof(float);
};

__device__ __forceinline__ int tri_idx(int r, int j) { return ((r * (r - 1)) >> 1) + j; }

template <int QkGroup>
__global__ void __launch_bounds__(kPrefillThreads, 2)
    chunk_prepare_kernel(const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkBuffers ws, int qk_heads,
                         int v_heads, float eps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  using Smem = PrepareSmem<QkGroup>;
  auto* const Ks = reinterpret_cast<__nv_bfloat16*>(smem_raw + Smem::kOffKs);
  auto* const Qs = reinterpret_cast<__nv_bfloat16*>(smem_raw + Smem::kOffQs);
  auto* const L = reinterpret_cast<float*>(smem_raw + Smem::kOffQs);
  auto* const KkLow = reinterpret_cast<float*>(smem_raw + Smem::kOffKkLow);
  auto* const G_all = reinterpret_cast<float*>(smem_raw + Smem::kOffG);
  auto* const Bt_all = reinterpret_cast<float*>(smem_raw + Smem::kOffBt);
  auto* const BE_all = reinterpret_cast<float*>(smem_raw + Smem::kOffBtEg);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunk = static_cast<int>(blockIdx.x);
  const int qh = static_cast<int>(blockIdx.y);
  const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

  const std::int64_t key_dim = static_cast<std::int64_t>(qk_heads) * kD;
  const std::int64_t val_dim = static_cast<std::int64_t>(v_heads) * kD;
  const std::int64_t conv_c = 2 * key_dim + val_dim;

  __nv_bfloat16* const kn_dst =
      ws.kn + (static_cast<std::int64_t>(chunk) * qk_heads + qh) * (kBT * kD);
  __nv_bfloat16* const qn_dst =
      ws.qn + (static_cast<std::int64_t>(chunk) * qk_heads + qh) * (kBT * kD);

  const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
  for (int row = warp; row < 2 * kBT; row += 8) {
    const bool is_q = row >= kBT;
    const int r = is_q ? (row - kBT) : row;
    const std::int64_t off = (t0 + r) * conv_c + (is_q ? 0 : key_dim) + static_cast<std::int64_t>(qh) * kD;
    const RawQkLane raw = load_raw_qk_lane(conv_out + off, d);
    const float sc = head_l2_scale(lane_sumsq(raw.v), eps, lane);
    const uint2 packed = make_uint2(pack_bf16x2(raw.v[0] * sc, raw.v[1] * sc),
                                    pack_bf16x2(raw.v[2] * sc, raw.v[3] * sc));
    store_vec((is_q ? Qs : Ks) + r * kPadD + d, packed);
    store_vec((is_q ? qn_dst : kn_dst) + r * kD + d, packed);
  }

  // Parallel prefix sums of G, Bt, BtEg for all QkGroup value heads sharing `qh`.
  for (int idx = tid; idx < QkGroup * kBT; idx += kPrefillThreads) {
    const int gh = idx / kBT;
    const int tt = idx - gh * kBT;
    const int h = qh * QkGroup + gh;
    Bt_all[idx] = beta[(t0 + tt) * v_heads + h];
    float gv = g[(t0 + tt) * v_heads + h];
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, gv, off);
      if (lane >= off) gv += prev;
    }
    G_all[idx] = gv;
  }
  __syncthreads();
  for (int idx = tid; idx < QkGroup * kBT; idx += kPrefillThreads) {
    const int gh = idx / kBT;
    const int tt = idx - gh * kBT;
    if (tt >= 32) G_all[idx] += G_all[gh * kBT + 31];
  }
  __syncthreads();
  for (int idx = tid; idx < QkGroup * kBT; idx += kPrefillThreads) {
    const int gh = idx / kBT;
    const int tt = idx - gh * kBT;
    const int h = qh * QkGroup + gh;
    const std::int64_t ch = static_cast<std::int64_t>(chunk) * v_heads + h;
    const float gv = G_all[idx];
    const float glast = G_all[gh * kBT + (kBT - 1)];
    const float eg = expf(gv);
    BE_all[idx] = Bt_all[idx] * eg;
    ws.eg[ch * kBT + tt] = eg;
    ws.ekd[ch * kBT + tt] = expf(glast - gv);
    if (tt == 0) ws.dlast[ch] = expf(glast);
  }

  // K K^T and Q K^T via BF16 m16n8k16 MMA (FP32 accumulate), shared across QkGroup value heads.
  {
    const int wt = warp >> 1;
    const int wc = warp & 1;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    float kk[4][4] = {};
    float qk[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int a_row = wt * 16 + (lane & 15);
      const int a_col = ks * 16 + (lane >> 4) * 8;
      unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
      ldmatrix_x4(ak0, ak1, ak2, ak3, smem_addr(Ks + a_row * kPadD + a_col));
      ldmatrix_x4(aq0, aq1, aq2, aq3, smem_addr(Qs + a_row * kPadD + a_col));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
        const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
        unsigned b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, smem_addr(Ks + b_row * kPadD + b_col));
        mma_bf16(kk[2 * np][0], kk[2 * np][1], kk[2 * np][2], kk[2 * np][3], ak0, ak1, ak2, ak3, b0, b1);
        mma_bf16(kk[2 * np + 1][0], kk[2 * np + 1][1], kk[2 * np + 1][2], kk[2 * np + 1][3], ak0, ak1, ak2, ak3, b2, b3);
        mma_bf16(qk[2 * np][0], qk[2 * np][1], qk[2 * np][2], qk[2 * np][3], aq0, aq1, aq2, aq3, b0, b1);
        mma_bf16(qk[2 * np + 1][0], qk[2 * np + 1][1], qk[2 * np + 1][2], qk[2 * np + 1][3], aq0, aq1, aq2, aq3, b2, b3);
      }
    }
    __syncthreads();  // Qs is now free and aliased by L.

    const int r0 = wt * 16 + mg;
    const int r1 = r0 + 8;
    if constexpr (QkGroup > 1) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int j0 = wc * 32 + nt * 8 + 2 * mc;
        const int j1 = j0 + 1;
        if (r0 > j0) KkLow[tri_idx(r0, j0)] = kk[nt][0];
        if (r0 > j1) KkLow[tri_idx(r0, j1)] = kk[nt][1];
        if (r1 > j0) KkLow[tri_idx(r1, j0)] = kk[nt][2];
        if (r1 > j1) KkLow[tri_idx(r1, j1)] = kk[nt][3];
      }
    }
#pragma unroll
    for (int gh = 0; gh < QkGroup; ++gh) {
      const int h = qh * QkGroup + gh;
      const std::int64_t ch = static_cast<std::int64_t>(chunk) * v_heads + h;
      const float* const G = G_all + gh * kBT;
      const float* const Bt = Bt_all + gh * kBT;
      __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kBT * kBT);
      const float gr0 = G[r0], gr1 = G[r1];
      const float br0 = Bt[r0], br1 = Bt[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int j0 = wc * 32 + nt * 8 + 2 * mc;
        const int j1 = j0 + 1;
        const float gj0 = G[j0], gj1 = G[j1];
        const float d00 = (r0 >= j0) ? expf(gr0 - gj0) : 0.f;
        const float d01 = (r0 >= j1) ? expf(gr0 - gj1) : 0.f;
        const float d10 = (r1 >= j0) ? expf(gr1 - gj0) : 0.f;
        const float d11 = (r1 >= j1) ? expf(gr1 - gj1) : 0.f;
        if (gh == 0) {
          store_vec(L + r0 * kBT + j0,
                    make_float2((r0 > j0) ? (br0 * kk[nt][0] * d00) : 0.f,
                                (r0 > j1) ? (br0 * kk[nt][1] * d01) : 0.f));
          store_vec(L + r1 * kBT + j0,
                    make_float2((r1 > j0) ? (br1 * kk[nt][2] * d10) : 0.f,
                                (r1 > j1) ? (br1 * kk[nt][3] * d11) : 0.f));
        }
        store_vec(aqk_dst + r0 * kBT + j0,
                  pack_bf16x2((r0 >= j0) ? (qk[nt][0] * d00) : 0.f,
                              (r0 >= j1) ? (qk[nt][1] * d01) : 0.f));
        store_vec(aqk_dst + r1 * kBT + j0,
                  pack_bf16x2((r1 >= j0) ? (qk[nt][2] * d10) : 0.f,
                              (r1 >= j1) ? (qk[nt][3] * d11) : 0.f));
      }
    }
  }
  __syncthreads();

  const __nv_bfloat16* const v_base = conv_out + 2 * key_dim;
  const bool is_u = tid < kD;
  const int col = tid & (kD - 1);

  for (int gh = 0; gh < QkGroup; ++gh) {
    const int h = qh * QkGroup + gh;
    const std::int64_t ch = static_cast<std::int64_t>(chunk) * v_heads + h;
    const float* const G = G_all + gh * kBT;
    const float* const Bt = Bt_all + gh * kBT;
    const float* const BE = BE_all + gh * kBT;

    if (gh > 0) {
      for (int idx = tid; idx < kBT * kBT; idx += kPrefillThreads) {
        const int r = idx >> 6;
        const int j = idx & 63;
        L[idx] = (r > j) ? (Bt[r] * KkLow[tri_idx(r, j)] * expf(G[r] - G[j])) : 0.f;
      }
      __syncthreads();
    }

    const __nv_bfloat16* const vcol =
        v_base + t0 * conv_c + static_cast<std::int64_t>(h) * kD + col;
    __nv_bfloat16* const dst = (is_u ? ws.U : ws.W) + ch * (kBT * kD) + col;
    float x[kBT - 1];
#pragma unroll
    for (int i = 0; i < kBT; ++i) {
      float rhs = is_u ? (Bt[i] * __bfloat162float(vcol[static_cast<std::int64_t>(i) * conv_c]))
                       : (BE[i] * __bfloat162float(Ks[i * kPadD + col]));
#pragma unroll
      for (int j = 0; j < i; ++j) rhs = fmaf(-L[i * kBT + j], x[j], rhs);
      if (i < kBT - 1) x[i] = rhs;
      dst[i * kD] = __float2bfloat16_rn(rhs);
    }
    if (gh + 1 < QkGroup) __syncthreads();
  }
}

struct ScanSmem {
  static constexpr int kSBytes = kVTile * kPadD * sizeof(__nv_bfloat16);    // 8704 B
  static constexpr int kBufBytes = kBT * kPadD * sizeof(__nv_bfloat16);     // 17408 B
  static constexpr int kABytes = kBT * kPadA * sizeof(__nv_bfloat16);       // 9216 B
  static constexpr int kVnBytes = kBT * kPadV * sizeof(__nv_bfloat16);      // 5120 B
  static constexpr int kOffS = 0;
  static constexpr int kOffBuf0 = kOffS + kSBytes;
  static constexpr int kOffBuf1 = kOffBuf0 + kBufBytes;
  static constexpr int kOffA = kOffBuf1 + kBufBytes;
  static constexpr int kOffVn = kOffA + kABytes;
  static constexpr int kOffVnDec = kOffVn + kVnBytes;
  static constexpr int kOffEg = kOffVnDec + kVnBytes;
  static constexpr int kOffEkd = kOffEg + kBT * sizeof(float);
  static constexpr int kTotalBytes = kOffEkd + kBT * sizeof(float);         // 63488 B
};

__device__ __forceinline__ void cp_tile_64x128(__nv_bfloat16* dst,
                                               const __nv_bfloat16* __restrict__ src, int tid) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * kPrefillThreads;
    const int r = idx >> 4;
    const int c8 = (idx & 15) << 3;
    cp_async<16, CpCache::ca>(dst + r * kPadD + c8, src + r * kD + c8);
  }
}

__device__ __forceinline__ void cp_tile_64x64(__nv_bfloat16* dst,
                                              const __nv_bfloat16* __restrict__ src, int tid) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * kPrefillThreads;
    const int r = idx >> 3;
    const int c8 = (idx & 7) << 3;
    cp_async<16, CpCache::ca>(dst + r * kPadA + c8, src + r * kBT + c8);
  }
}

__global__ void __launch_bounds__(kPrefillThreads, 1)
    chunk_scan_kernel(const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                      ChunkBuffers ws, int chunks, int qk_heads, int v_heads) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* const S_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffS);
  auto* const buf0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf0);
  auto* const buf1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf1);
  auto* const A_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffA);
  auto* const Vn = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVn);
  auto* const Vn_dec = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVnDec);
  auto* const eg = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEg);
  auto* const ekd = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEkd);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mg = lane >> 2;
  const int mc = lane & 3;
  const int h = static_cast<int>(blockIdx.x);
  const int qk_group = v_heads / qk_heads;
  const int qh = h / qk_group;
  const int v0 = static_cast<int>(blockIdx.y) * kVTile;
  const std::int64_t val_dim = static_cast<std::int64_t>(v_heads) * kD;
  const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

  const int wv = warp >> 2;
  const int wk = warp & 3;
  const int wt = warp >> 1;
  const int wvp = warp & 1;

  float s_reg[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int sr0 = wv * 16 + mg;
    const int sr1 = sr0 + 8;
    const int sc = wk * 32 + nt * 8 + 2 * mc;
    const float2 v_lo = load_vec<float2>(state_in + state_base + sr0 * kD + sc);
    const float2 v_hi = load_vec<float2>(state_in + state_base + sr1 * kD + sc);
    s_reg[nt][0] = v_lo.x;
    s_reg[nt][1] = v_lo.y;
    s_reg[nt][2] = v_hi.x;
    s_reg[nt][3] = v_hi.y;
  }

  cp_tile_64x128(buf0, ws.W + static_cast<std::int64_t>(h) * (kBT * kD), tid);
  cp_commit();

  const int tr0 = wt * 16 + mg;
  const int tr1 = tr0 + 8;

  for (int chunk = 0; chunk < chunks; ++chunk) {
    const std::int64_t ch = static_cast<std::int64_t>(chunk) * v_heads + h;
    const std::int64_t cqh = static_cast<std::int64_t>(chunk) * qk_heads + qh;
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int sr0 = wv * 16 + mg;
      const int sr1 = sr0 + 8;
      const int sc = wk * 32 + nt * 8 + 2 * mc;
      store_vec(S_bf16 + sr0 * kPadD + sc, pack_bf16x2(s_reg[nt][0], s_reg[nt][1]));
      store_vec(S_bf16 + sr1 * kPadD + sc, pack_bf16x2(s_reg[nt][2], s_reg[nt][3]));
    }
    if (tid < kBT) {
      eg[tid] = ws.eg[ch * kBT + tid];
      ekd[tid] = ws.ekd[ch * kBT + tid];
    }

    cp_tile_64x128(buf1, ws.qn + cqh * (kBT * kD), tid);
    cp_tile_64x64(A_bf16, ws.aqk + ch * (kBT * kBT), tid);
    cp_commit();

    cp_wait<1>();
    __syncthreads();

    const float dl = ws.dlast[ch];
    {
      const __nv_bfloat16* const u_base = ws.U + ch * (kBT * kD) + v0;
      std::uint32_t u0_bits[2], u1_bits[2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vc = wvp * 16 + nt * 8 + 2 * mc;
        u0_bits[nt] = load_vec<std::uint32_t>(u_base + tr0 * kD + vc);
        u1_bits[nt] = load_vec<std::uint32_t>(u_base + tr1 * kD + vc);
      }
      float acc[2][4] = {};
      const int a_row = wt * 16 + (lane & 15);
      const int a_col0 = (lane >> 4) * 8;
      const int b_row = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
      const int b_col0 = ((lane >> 3) & 1) * 8;
      unsigned a[2][4], b[2][4];
      ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], smem_addr(buf0 + a_row * kPadD + a_col0));
      ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], smem_addr(S_bf16 + b_row * kPadD + b_col0));
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kD / 16) {
          const int nxt = cur ^ 1;
          ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                      smem_addr(buf0 + a_row * kPadD + (ks + 1) * 16 + a_col0));
          ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                      smem_addr(S_bf16 + b_row * kPadD + (ks + 1) * 16 + b_col0));
        }
        mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[cur][0], a[cur][1], a[cur][2],
                 a[cur][3], b[cur][0], b[cur][1]);
        mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[cur][0], a[cur][1], a[cur][2],
                 a[cur][3], b[cur][2], b[cur][3]);
      }
      const float kd0 = ekd[tr0];
      const float kd1 = ekd[tr1];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vc = wvp * 16 + nt * 8 + 2 * mc;
        const float2 u0 = bf16x2_to_float2(u0_bits[nt]);
        const float2 u1 = bf16x2_to_float2(u1_bits[nt]);
        const float vn00 = u0.x - acc[nt][0];
        const float vn01 = u0.y - acc[nt][1];
        const float vn10 = u1.x - acc[nt][2];
        const float vn11 = u1.y - acc[nt][3];
        store_vec(Vn + tr0 * kPadV + vc, pack_bf16x2(vn00, vn01));
        store_vec(Vn + tr1 * kPadV + vc, pack_bf16x2(vn10, vn11));
        store_vec(Vn_dec + tr0 * kPadV + vc, pack_bf16x2(vn00 * kd0, vn01 * kd0));
        store_vec(Vn_dec + tr1 * kPadV + vc, pack_bf16x2(vn10 * kd1, vn11 * kd1));
      }
    }
    cp_wait<0>();
    __syncthreads();

    cp_tile_64x128(buf0, ws.kn + cqh * (kBT * kD), tid);
    cp_commit();

    {
      float o[2][4] = {};
      const int a_row = wt * 16 + (lane & 15);
      const int a_col0 = (lane >> 4) * 8;
      const int b_row = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
      const int b_col0 = ((lane >> 3) & 1) * 8;
      unsigned a[2][4], b[2][4];
      ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], smem_addr(buf1 + a_row * kPadD + a_col0));
      ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], smem_addr(S_bf16 + b_row * kPadD + b_col0));
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kD / 16) {
          const int nxt = cur ^ 1;
          ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                      smem_addr(buf1 + a_row * kPadD + (ks + 1) * 16 + a_col0));
          ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                      smem_addr(S_bf16 + b_row * kPadD + (ks + 1) * 16 + b_col0));
        }
        mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a[cur][0], a[cur][1], a[cur][2], a[cur][3],
                 b[cur][0], b[cur][1]);
        mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a[cur][0], a[cur][1], a[cur][2], a[cur][3],
                 b[cur][2], b[cur][3]);
      }
      const float eg0 = eg[tr0];
      const float eg1 = eg[tr1];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        o[nt][0] *= eg0;
        o[nt][1] *= eg0;
        o[nt][2] *= eg1;
        o[nt][3] *= eg1;
      }
      for (int ks = 0; ks <= wt; ++ks) {
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, smem_addr(A_bf16 + a_row * kPadA + ks * 16 + a_col0));
        ldmatrix_x4_t(b0, b1, b2, b3,
                      smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadV +
                                wvp * 16 + a_col0));
        mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
        mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
      }
      const std::int64_t h_col = static_cast<std::int64_t>(h) * kD + v0;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vc = wvp * 16 + nt * 8 + 2 * mc;
        store_vec(out + (t0 + tr0) * val_dim + h_col + vc,
                  pack_bf16x2(o[nt][0] * kOutputScale, o[nt][1] * kOutputScale));
        store_vec(out + (t0 + tr1) * val_dim + h_col + vc,
                  pack_bf16x2(o[nt][2] * kOutputScale, o[nt][3] * kOutputScale));
      }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_reg[nt][0] *= dl;
      s_reg[nt][1] *= dl;
      s_reg[nt][2] *= dl;
      s_reg[nt][3] *= dl;
    }

    cp_wait<0>();
    __syncthreads();

    {
      const int vn_r0 = (lane & 7) + ((lane >> 4) << 3);
      const int vn_c = wv * 16 + ((lane >> 3) & 1) * 8;
      const int k_r0 = (lane & 7) + (((lane >> 3) & 1) << 3);
      const int k_c0 = wk * 32 + (lane >> 4) * 8;
#pragma unroll
      for (int ks = 0; ks < kBT / 16; ++ks) {
        unsigned a0, a1, a2, a3, b0, b1, b2, b3, bn0, bn1, bn2, bn3;
        ldmatrix_x4_t(a0, a1, a2, a3, smem_addr(Vn_dec + (ks * 16 + vn_r0) * kPadV + vn_c));
        ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(buf0 + (ks * 16 + k_r0) * kPadD + k_c0));
        ldmatrix_x4_t(bn0, bn1, bn2, bn3, smem_addr(buf0 + (ks * 16 + k_r0) * kPadD + k_c0 + 16));
        mma_bf16(s_reg[0][0], s_reg[0][1], s_reg[0][2], s_reg[0][3], a0, a1, a2, a3, b0, b1);
        mma_bf16(s_reg[1][0], s_reg[1][1], s_reg[1][2], s_reg[1][3], a0, a1, a2, a3, b2, b3);
        mma_bf16(s_reg[2][0], s_reg[2][1], s_reg[2][2], s_reg[2][3], a0, a1, a2, a3, bn0, bn1);
        mma_bf16(s_reg[3][0], s_reg[3][1], s_reg[3][2], s_reg[3][3], a0, a1, a2, a3, bn2, bn3);
      }
    }
    __syncthreads();
    if (chunk + 1 < chunks) {
      const std::int64_t next_ch = static_cast<std::int64_t>(chunk + 1) * v_heads + h;
      cp_tile_64x128(buf0, ws.W + next_ch * (kBT * kD), tid);
      cp_commit();
    }
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int sr0 = wv * 16 + mg;
    const int sr1 = sr0 + 8;
    const int sc = wk * 32 + nt * 8 + 2 * mc;
    store_vec(state_out + state_base + sr0 * kD + sc, make_float2(s_reg[nt][0], s_reg[nt][1]));
    store_vec(state_out + state_base + sr1 * kD + sc, make_float2(s_reg[nt][2], s_reg[nt][3]));
  }
}

std::once_flag g_scan_smem_once;

// ============================================================================
// 5. Fused Gating + Deferred In-Register/SMEM GDN Decode & Verify Record
// ============================================================================

template <bool CommitState>
__global__ void __launch_bounds__(kWarpSize * kNumWarps, 4)
    gdn_recurrent_fused_kernel(const __nv_bfloat16* __restrict__ conv_out_base,
                               const float* __restrict__ ab, const float* __restrict__ A_log,
                               const float* __restrict__ dt_bias, float* __restrict__ state,
                               __nv_bfloat16* __restrict__ core_out, int qk_heads, int v_heads,
                               int T, float eps, __nv_bfloat16* __restrict__ replay_conv_base,
                               float* __restrict__ replay_g_base,
                               float* __restrict__ replay_beta_base, int max_replay_T,
                               const GdnPendingFold* __restrict__ pending) {
  constexpr int kThreads = kWarpSize * kNumWarps;
  constexpr int kPacksPerCol = kStateDim / 8;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int thread = warp * kWarpSize + lane;
  const std::uint32_t vh = static_cast<std::uint32_t>(blockIdx.x);
  const std::int32_t state_tile = static_cast<std::int32_t>(blockIdx.z);
  const std::uint32_t qkh = vh / static_cast<std::uint32_t>(v_heads / qk_heads);
  const std::uint32_t tile_dv = static_cast<std::uint32_t>(state_tile * kBlockDv);
  const std::uint32_t dv_base = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
  const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
  const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;

  const std::int64_t key_dim = static_cast<std::int64_t>(qk_heads) * kStateDim;
  const std::int64_t val_dim = static_cast<std::int64_t>(v_heads) * kStateDim;
  const std::int64_t conv_c = 2 * key_dim + val_dim;

  const float a_log_val = A_log[vh];
  const float dt_bias_val = dt_bias[vh];

  __shared__ __align__(16) __nv_bfloat16 key_raw[kMaxStagedT][kStateDim];
  __shared__ __align__(16) __nv_bfloat16 query_raw[kMaxStagedT][kStateDim];
  __shared__ __align__(16) __nv_bfloat16 value_raw[kMaxStagedT][kBlockDv];
  __shared__ float key_scale[kMaxStagedT];
  __shared__ float query_scale[kMaxStagedT];
  __shared__ float decay_s[kMaxStagedT];
  __shared__ float beta_s[kMaxStagedT];

  GdnPendingFold pf{0, 0};
  if (pending != nullptr) pf = *pending;

  __align__(16) float st[kDvPerWarp][kQkPerLane];
  std::int32_t write_bank = 0;

  if (pf.commit > 0 && replay_conv_base != nullptr && replay_g_base != nullptr &&
      replay_beta_base != nullptr) {
    const int n_pend = (pf.commit <= kMaxStagedT) ? pf.commit : kMaxStagedT;
    const __nv_bfloat16* p_conv =
        replay_conv_base + static_cast<std::int64_t>(pf.bank) * max_replay_T * conv_c;
    const float* p_g =
        replay_g_base + static_cast<std::int64_t>(pf.bank) * max_replay_T * v_heads;
    const float* p_beta =
        replay_beta_base + static_cast<std::int64_t>(pf.bank) * max_replay_T * v_heads;

    for (int task = thread; task < n_pend * kPacksPerCol; task += kThreads) {
      const int tk = task / kPacksPerCol;
      const int pk = task - tk * kPacksPerCol;
      cp_async<16>(&key_raw[tk][pk * 8],
                   p_conv + static_cast<std::int64_t>(tk) * conv_c + key_dim +
                       static_cast<std::int64_t>(qkh) * kStateDim + pk * 8);
    }
    for (int task = thread; task < n_pend * (kBlockDv / 8); task += kThreads) {
      const int tk = task / (kBlockDv / 8);
      const int pk = task - tk * (kBlockDv / 8);
      cp_async<16>(&value_raw[tk][pk * 8],
                   p_conv + static_cast<std::int64_t>(tk) * conv_c + 2 * key_dim +
                       static_cast<std::int64_t>(vh) * kStateDim + tile_dv + pk * 8);
    }
    if (thread < n_pend) {
      decay_s[thread] = expf(p_g[static_cast<std::int64_t>(thread) * v_heads + vh]);
      beta_s[thread] = p_beta[static_cast<std::int64_t>(thread) * v_heads + vh];
    }
    cp_commit();
    load_state_tile_cg(st, state + head_off, dv_base, dqk_base);
    cp_wait<0>();
    __syncthreads();

    for (int tk = warp; tk < n_pend; tk += kNumWarps) {
      const RawQkLane kl = load_raw_qk_lane(key_raw[tk], dqk_base);
      const float ks = head_l2_scale(lane_sumsq(kl.v), eps, lane);
      if (lane == 0) key_scale[tk] = ks;
    }
    __syncthreads();

    const int local_dv = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
#pragma unroll 1
    for (int tk = 0; tk < n_pend; ++tk) {
      const RawQkLane kl = load_raw_qk_lane(key_raw[tk], dqk_base);
      const float ks = key_scale[tk];
      float key[kQkPerLane];
#pragma unroll
      for (int c = 0; c < kQkPerLane; ++c) key[c] = kl.v[c] * ks;
      const float alpha = decay_s[tk];
      const float bt = beta_s[tk];
      const float v_r = __bfloat162float(value_raw[tk][local_dv + owned_row]);
      float partial[kDvPerWarp];
      row_partials(st, key, partial);
      const float owned_delta = gdn_delta(bt, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
      for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(0xffffffffu, owned_delta, r * 8);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) st[r][c] = gdn_update(alpha, st[r][c], delta, key[c]);
      }
    }
    if constexpr (!CommitState) {
      store_state_tile(st, state + head_off, dv_base, dqk_base);
      write_bank = pf.bank ^ 1;
    }
    __syncthreads();
  } else {
    load_state_tile_cg(st, state + head_off, dv_base, dqk_base);
  }

  const __nv_bfloat16* cur_conv =
      (!CommitState && pending != nullptr && replay_conv_base != nullptr)
          ? (replay_conv_base + static_cast<std::int64_t>(write_bank) * max_replay_T * conv_c)
          : conv_out_base;

  // Stage current T tokens into SMEM and compute fused g, beta from `ab`.
  for (int task = thread; task < T * kPacksPerCol; task += kThreads) {
    const int tk = task / kPacksPerCol;
    const int pk = task - tk * kPacksPerCol;
    cp_async<16>(&query_raw[tk][pk * 8],
                 cur_conv + static_cast<std::int64_t>(tk) * conv_c +
                     static_cast<std::int64_t>(qkh) * kStateDim + pk * 8);
    cp_async<16>(&key_raw[tk][pk * 8],
                 cur_conv + static_cast<std::int64_t>(tk) * conv_c + key_dim +
                     static_cast<std::int64_t>(qkh) * kStateDim + pk * 8);
  }
  for (int task = thread; task < T * (kBlockDv / 8); task += kThreads) {
    const int tk = task / (kBlockDv / 8);
    const int pk = task - tk * (kBlockDv / 8);
    cp_async<16>(&value_raw[tk][pk * 8],
                 cur_conv + static_cast<std::int64_t>(tk) * conv_c + 2 * key_dim +
                     static_cast<std::int64_t>(vh) * kStateDim + tile_dv + pk * 8);
  }
  cp_commit();
  if (thread < T) {
    const float a_val = ab[static_cast<std::int64_t>(thread) * (2 * v_heads) + vh];
    const float b_val = ab[static_cast<std::int64_t>(thread) * (2 * v_heads) + v_heads + vh];
    const float g_val = -expf(a_log_val) * softplus_f(a_val + dt_bias_val);
    const float bt_val = sigmoid_f(b_val);
    decay_s[thread] = expf(g_val);
    beta_s[thread] = bt_val;
    if constexpr (!CommitState) {
      if (state_tile == 0 && replay_g_base != nullptr && replay_beta_base != nullptr) {
        const std::int64_t idx =
            (static_cast<std::int64_t>(write_bank) * max_replay_T + thread) * v_heads + vh;
        replay_g_base[idx] = g_val;
        replay_beta_base[idx] = bt_val;
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  for (int tk = warp; tk < T; tk += kNumWarps) {
    const RawQkLane kl = load_raw_qk_lane(key_raw[tk], dqk_base);
    const float ks = head_l2_scale(lane_sumsq(kl.v), eps, lane);
    const RawQkLane ql = load_raw_qk_lane(query_raw[tk], dqk_base);
    const float qs = head_l2_scale(lane_sumsq(ql.v), eps, lane);
    if (lane == 0) {
      key_scale[tk] = ks;
      query_scale[tk] = qs;
    }
  }
  __syncthreads();

  const int local_dv = warp * kDvPerWarp;
  const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
#pragma unroll 1
  for (int tk = 0; tk < T; ++tk) {
    const RawQkLane kl = load_raw_qk_lane(key_raw[tk], dqk_base);
    const float ks = key_scale[tk];
    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) key[c] = kl.v[c] * ks;
    const float alpha = decay_s[tk];
    const float bt = beta_s[tk];
    const float v_r = __bfloat162float(value_raw[tk][local_dv + owned_row]);

    float partial[kDvPerWarp];
    row_partials(st, key, partial);
    const float owned_delta = gdn_delta(bt, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
      const float delta = __shfl_sync(0xffffffffu, owned_delta, r * 8);
#pragma unroll
      for (int c = 0; c < kQkPerLane; ++c) st[r][c] = gdn_update(alpha, st[r][c], delta, key[c]);
    }

    const RawQkLane ql = load_raw_qk_lane(query_raw[tk], dqk_base);
    const float qs = query_scale[tk];
    float query[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) query[c] = ql.v[c] * qs;
    row_partials(st, query, partial);
    const float attn_val = gdn_row_sums(partial, lane);
    if ((lane & 7) == 0) {
      core_out[static_cast<std::int64_t>(tk) * val_dim + static_cast<std::int64_t>(vh) * kStateDim +
               dv_base + owned_row] = __float2bfloat16_rn(attn_val * kOutputScale);
    }
  }

  if constexpr (CommitState) {
    store_state_tile(st, state + head_off, dv_base, dqk_base);
  }
}

// ============================================================================
// 6. Batched Replay Commit / Deferred Flush Across All GDN Layers
// ============================================================================

__global__ void gdn_conv_commit_all_kernel(__nv_bfloat16* const* __restrict__ conv_ptrs,
                                           const __nv_bfloat16* __restrict__ replay_qkv,
                                           std::int64_t C, int max_replay_T, int committed,
                                           int bank, int num_banks) {
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int l = static_cast<int>(blockIdx.y);
  if (c >= C) return;
  __nv_bfloat16* conv_state = conv_ptrs[l];
  const __nv_bfloat16* src =
      replay_qkv +
      (static_cast<std::int64_t>(l) * num_banks + bank) * max_replay_T * C + c;
  __nv_bfloat16 h0 = conv_state[0 * C + c];
  __nv_bfloat16 h1 = conv_state[1 * C + c];
  __nv_bfloat16 h2 = conv_state[2 * C + c];
  for (int t = 0; t < committed; ++t) {
    h0 = h1;
    h1 = h2;
    h2 = src[static_cast<std::int64_t>(t) * C];
  }
  conv_state[0 * C + c] = h0;
  conv_state[1 * C + c] = h1;
  conv_state[2 * C + c] = h2;
}

__global__ void __launch_bounds__(kWarpSize * kNumWarps, 4)
    gdn_recurrent_commit_all_kernel(float* const* __restrict__ rec_ptrs,
                                    const __nv_bfloat16* __restrict__ replay_conv_out,
                                    const float* __restrict__ replay_g,
                                    const float* __restrict__ replay_beta, int qk_heads,
                                    int v_heads, int max_replay_T, int committed, float eps,
                                    int bank, int num_banks) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int l = static_cast<int>(blockIdx.z);
  const std::uint32_t vh = static_cast<std::uint32_t>(blockIdx.y);
  const std::uint32_t state_tile = static_cast<std::uint32_t>(blockIdx.x);
  const std::uint32_t dv_base = state_tile * kBlockDv + static_cast<std::uint32_t>(warp * kDvPerWarp);
  const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
  const std::uint32_t qkh = vh / static_cast<std::uint32_t>(v_heads / qk_heads);
  const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

  const std::int64_t key_dim = static_cast<std::int64_t>(qk_heads) * kStateDim;
  const std::int64_t val_dim = static_cast<std::int64_t>(v_heads) * kStateDim;
  const std::int64_t conv_c = 2 * key_dim + val_dim;

  float* head_ptr = rec_ptrs[l] + static_cast<std::int64_t>(vh) * kStateDim * kStateDim;
  __align__(16) float st[kDvPerWarp][kQkPerLane];
  load_state_tile_cg(st, head_ptr, dv_base, dqk_base);

  const std::int64_t lb = static_cast<std::int64_t>(l) * num_banks + bank;
  const __nv_bfloat16* layer_conv = replay_conv_out + lb * max_replay_T * conv_c;
  const float* layer_g = replay_g + lb * max_replay_T * v_heads;
  const float* layer_beta = replay_beta + lb * max_replay_T * v_heads;

  for (int t = 0; t < committed; ++t) {
    const __nv_bfloat16* row = layer_conv + static_cast<std::int64_t>(t) * conv_c;
    const RawQkLane kl =
        load_raw_qk_lane(row + key_dim + static_cast<std::int64_t>(qkh) * kStateDim, dqk_base);
    const float ks = head_l2_scale(lane_sumsq(kl.v), eps, lane);
    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) key[c] = kl.v[c] * ks;
    const float alpha = expf(layer_g[static_cast<std::int64_t>(t) * v_heads + vh]);
    const float bt = layer_beta[static_cast<std::int64_t>(t) * v_heads + vh];
    const float v_r = __bfloat162float(
        row[2 * key_dim + static_cast<std::int64_t>(vh) * kStateDim + dv_base + owned_row]);
    float partial[kDvPerWarp];
    row_partials(st, key, partial);
    const float owned_delta = gdn_delta(bt, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
      const float delta = __shfl_sync(0xffffffffu, owned_delta, r * 8);
#pragma unroll
      for (int c = 0; c < kQkPerLane; ++c) st[r][c] = gdn_update(alpha, st[r][c], delta, key[c]);
    }
  }
  store_state_tile(st, head_ptr, dv_base, dqk_base);
}

// ============================================================================
// 7. Vectorized GDN Output RMSNorm + SiLU/Sigmoid Gate (2-warp decode / 4-warp prefill)
// ============================================================================

template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
    gdn_out_norm_kernel(const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ z,
                        std::int64_t z_ld, const float* __restrict__ w,
                        __nv_bfloat16* __restrict__ out, int v_heads, std::int64_t rows,
                        float eps) {
  const int lane = threadIdx.x & 31;
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * Warps + (threadIdx.x >> 5);
  if (row >= rows) return;
  const std::int64_t t = row / v_heads;
  const std::int64_t h = row - t * v_heads;
  const int d = lane * 4;
  const std::int64_t val_dim = static_cast<std::int64_t>(v_heads) * 128;

  const uint2 cp = load_vec<uint2>(core + t * val_dim + h * 128 + d);
  const uint2 zp = load_vec<uint2>(z + t * z_ld + h * 128 + d);
  const float4 wt = load_vec<float4>(w + d);

  const float2 c01 = bf16x2_to_float2(cp.x);
  const float2 c23 = bf16x2_to_float2(cp.y);
  const float2 z01 = bf16x2_to_float2(zp.x);
  const float2 z23 = bf16x2_to_float2(zp.y);

  const float ss = warp_sum(c01.x * c01.x + c01.y * c01.y + c23.x * c23.x + c23.y * c23.y);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

  const uint2 packed = make_uint2(
      pack_bf16x2(round_bf16_f(c01.x * inv) * wt.x * sigmoid_f(z01.x),
                  round_bf16_f(c01.y * inv) * wt.y * sigmoid_f(z01.y)),
      pack_bf16x2(round_bf16_f(c23.x * inv) * wt.z * sigmoid_f(z23.x),
                  round_bf16_f(c23.y * inv) * wt.w * sigmoid_f(z23.y)));
  store_vec(out + t * val_dim + h * 128 + d, packed);
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void gdn_conv_silu(const __nv_bfloat16* qkv, std::int32_t qkv_ld, const float* conv_w,
                   __nv_bfloat16* conv_state, __nv_bfloat16* conv_out, const GdnGeom& g,
                   std::int32_t T, bool commit_state, cudaStream_t stream,
                   __nv_bfloat16* qkv_replay_base, std::int32_t max_replay_T,
                   const GdnPendingFold* pending) {
  if (T <= 0) return;
  const std::int64_t C = g.conv_channels();

  // Fast vectorized shift-register prefill path (T >= 16, no pending deferred fold).
  if (T >= 16 && commit_state && pending == nullptr && qkv_replay_base == nullptr &&
      (C & 3) == 0 && (qkv_ld & 3) == 0 && is_aligned(qkv, 8) && is_aligned(conv_state, 8) &&
      is_aligned(conv_out, 8)) {
    constexpr int kTokTile = 32;
    const unsigned gx = static_cast<unsigned>(((C / 4) + 255) / 256);
    const unsigned gy = static_cast<unsigned>((T + kTokTile - 1) / kTokTile);
    gdn_conv_prefill_vec4_kernel<kTokTile><<<dim3(gx, gy), 256, 0, stream>>>(
        qkv, qkv_ld, conv_w, conv_state, conv_out, C, T);
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    gdn_conv_prefill_state_kernel<<<static_cast<unsigned>((C + 255) / 256), 256, 0, stream>>>(
        qkv, qkv_ld, conv_state, C, T);
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }

  // Fast vectorized bf16x2 decode / verify-record path (supports deferred pending conv fold!).
  if ((C & 1) == 0 && (qkv_ld & 1) == 0 && is_aligned(qkv, 4) && is_aligned(conv_state, 4) &&
      is_aligned(conv_out, 4)) {
    const unsigned blocks = static_cast<unsigned>(((C / 2) + 127) / 128);
    if (commit_state) {
      gdn_conv_vec2_kernel<true><<<blocks, 128, 0, stream>>>(
          qkv, qkv_ld, conv_w, conv_state, conv_out, C, T, qkv_replay_base, max_replay_T, pending);
    } else {
      gdn_conv_vec2_kernel<false><<<blocks, 128, 0, stream>>>(
          qkv, qkv_ld, conv_w, conv_state, conv_out, C, T, qkv_replay_base, max_replay_T, pending);
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());
    return;
  }

  gdn_conv_silu_scalar_kernel<<<static_cast<unsigned>((C + 255) / 256), 256, 0, stream>>>(
      qkv, qkv_ld, conv_w, conv_state, conv_out, C, T, commit_state, qkv_replay_base);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gdn_gating(const float* ab, const float* A_log, const float* dt_bias, float* g_out,
                float* beta_out, std::int32_t v_heads, std::int32_t T, cudaStream_t stream) {
  const std::int64_t n = static_cast<std::int64_t>(T) * v_heads;
  if (n <= 0) return;
  gdn_gating_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
      ab, A_log, dt_bias, g_out, beta_out, v_heads, T);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

std::size_t gdn_prefill_workspace_bytes(const GdnGeom& geom, std::int32_t tokens) noexcept {
  if (tokens < kBT || geom.head_dim != kD || geom.qk_heads <= 0 || geom.v_heads <= 0) return 0;
  const int chunks = std::min(tokens / kBT, kMaxStripeChunks);
  return build_prefill_plan(geom, chunks).total;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta, float* state,
                 __nv_bfloat16* core_out, const GdnGeom& geom, std::int32_t T, float eps,
                 void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  if (T <= 0) return;
  if (geom.head_dim != kD) throw std::invalid_argument("gdn_prefill: head_dim must be 128");
  const int qk_group = (geom.qk_heads > 0 && (geom.v_heads % geom.qk_heads) == 0)
                           ? (geom.v_heads / geom.qk_heads)
                           : 0;
  const bool ratio_ok = (qk_group == 1 || qk_group == 2 || qk_group == 4);
  const int full = (T / kBT) * kBT;

  // Pick largest stripe chunk count (1..16) that fits in caller workspace!
  int stripe_chunks = 0;
  if (full > 0 && ratio_ok && workspace != nullptr && is_aligned(conv_out, 16) &&
      is_aligned(state, 16) && is_aligned(core_out, 16)) {
    const int max_c = std::min(full / kBT, kMaxStripeChunks);
    for (int c = max_c; c >= 1; --c) {
      if (build_prefill_plan(geom, c).total <= workspace_bytes) {
        stripe_chunks = c;
        break;
      }
    }
  }

  if (stripe_chunks == 0) {
    gdn_recurrent(conv_out, g, beta, state, core_out, geom, T, eps, /*commit_state=*/true, stream);
    return;
  }

  const PrefillPlan plan = build_prefill_plan(geom, stripe_chunks);
  auto* base = static_cast<std::uint8_t*>(workspace);
  ChunkBuffers ws{};
  ws.qn = reinterpret_cast<__nv_bfloat16*>(base + plan.off_qn);
  ws.kn = reinterpret_cast<__nv_bfloat16*>(base + plan.off_kn);
  ws.U = reinterpret_cast<__nv_bfloat16*>(base + plan.off_U);
  ws.W = reinterpret_cast<__nv_bfloat16*>(base + plan.off_W);
  ws.aqk = reinterpret_cast<__nv_bfloat16*>(base + plan.off_aqk);
  ws.eg = reinterpret_cast<float*>(base + plan.off_eg);
  ws.ekd = reinterpret_cast<float*>(base + plan.off_ekd);
  ws.dlast = reinterpret_cast<float*>(base + plan.off_dlast);

  std::call_once(g_scan_smem_once, [] {
    if constexpr (ScanSmem::kTotalBytes > 48 * 1024) {
      QWUNNER_CUDA_CHECK(cudaFuncSetAttribute(
          chunk_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ScanSmem::kTotalBytes));
    }
  });

  const std::int64_t conv_c = geom.conv_channels();
  const std::int64_t val_dim = geom.val_dim();
  const int stripe_toks = stripe_chunks * kBT;

  for (int off = 0; off < full; off += stripe_toks) {
    const int cur_toks = std::min(stripe_toks, full - off);
    const int cur_chunks = cur_toks / kBT;
    const __nv_bfloat16* c_ptr = conv_out + static_cast<std::int64_t>(off) * conv_c;
    const float* g_ptr = g + static_cast<std::int64_t>(off) * geom.v_heads;
    const float* b_ptr = beta + static_cast<std::int64_t>(off) * geom.v_heads;
    const dim3 prep_grid(static_cast<unsigned>(cur_chunks), static_cast<unsigned>(geom.qk_heads));
    if (qk_group == 1) {
      chunk_prepare_kernel<1><<<prep_grid, kPrefillThreads, PrepareSmem<1>::kTotalBytes, stream>>>(
          c_ptr, g_ptr, b_ptr, ws, geom.qk_heads, geom.v_heads, eps);
    } else if (qk_group == 2) {
      chunk_prepare_kernel<2><<<prep_grid, kPrefillThreads, PrepareSmem<2>::kTotalBytes, stream>>>(
          c_ptr, g_ptr, b_ptr, ws, geom.qk_heads, geom.v_heads, eps);
    } else {
      chunk_prepare_kernel<4><<<prep_grid, kPrefillThreads, PrepareSmem<4>::kTotalBytes, stream>>>(
          c_ptr, g_ptr, b_ptr, ws, geom.qk_heads, geom.v_heads, eps);
    }
    QWUNNER_CUDA_CHECK(cudaGetLastError());

    chunk_scan_kernel<<<dim3(static_cast<unsigned>(geom.v_heads), kD / kVTile), kPrefillThreads,
                        ScanSmem::kTotalBytes, stream>>>(
        state, state, core_out + static_cast<std::int64_t>(off) * val_dim, ws, cur_chunks,
        geom.qk_heads, geom.v_heads);
    QWUNNER_CUDA_CHECK(cudaGetLastError());
  }

  const int tail = T - full;
  if (tail > 0) {
    gdn_direct_kernel<<<dim3(static_cast<unsigned>(geom.v_heads), 1, kStateTiles),
                        dim3(kWarpSize, kNumWarps), 0, stream>>>(
        conv_out + static_cast<std::int64_t>(full) * conv_c,
        g + static_cast<std::int64_t>(full) * geom.v_heads,
        beta + static_cast<std::int64_t>(full) * geom.v_heads, state,
        core_out + static_cast<std::int64_t>(full) * val_dim, geom.qk_heads, geom.v_heads, tail,
        eps, /*commit_state=*/true);
    QWUNNER_CUDA_CHECK(cudaGetLastError());
  }
}

void gdn_recurrent(const __nv_bfloat16* conv_out, const float* g, const float* beta, float* state,
                   __nv_bfloat16* core_out, const GdnGeom& geom, std::int32_t T, float eps,
                   bool commit_state, cudaStream_t stream) {
  if (T <= 0) return;
  if (geom.head_dim != kD) throw std::invalid_argument("gdn_recurrent: head_dim must be 128");
  const dim3 grid(static_cast<unsigned>(geom.v_heads), 1, kStateTiles);
  gdn_direct_kernel<<<grid, dim3(kWarpSize, kNumWarps), 0, stream>>>(
      conv_out, g, beta, state, core_out, geom.qk_heads, geom.v_heads, T, eps, commit_state);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gdn_recurrent_fused(const __nv_bfloat16* conv_out, const float* ab, const float* A_log,
                         const float* dt_bias, float* state, __nv_bfloat16* core_out,
                         const GdnGeom& geom, std::int32_t T, float eps, bool commit_state,
                         __nv_bfloat16* replay_conv_base, float* replay_g_base,
                         float* replay_beta_base, std::int32_t max_replay_T,
                         const GdnPendingFold* pending, cudaStream_t stream) {
  if (T <= 0) return;
  if (geom.head_dim != kD) throw std::invalid_argument("gdn_recurrent_fused: head_dim must be 128");
  if (T > kMaxStagedT) throw std::invalid_argument("gdn_recurrent_fused: T must be <= 8");
  const dim3 grid(static_cast<unsigned>(geom.v_heads), 1, kStateTiles);
  if (commit_state) {
    gdn_recurrent_fused_kernel<true><<<grid, dim3(kWarpSize, kNumWarps), 0, stream>>>(
        conv_out, ab, A_log, dt_bias, state, core_out, geom.qk_heads, geom.v_heads, T, eps,
        replay_conv_base, replay_g_base, replay_beta_base, max_replay_T, pending);
  } else {
    gdn_recurrent_fused_kernel<false><<<grid, dim3(kWarpSize, kNumWarps), 0, stream>>>(
        conv_out, ab, A_log, dt_bias, state, core_out, geom.qk_heads, geom.v_heads, T, eps,
        replay_conv_base, replay_g_base, replay_beta_base, max_replay_T, pending);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gdn_replay_commit_all(float* const* rec_ptrs, __nv_bfloat16* const* conv_ptrs,
                           const __nv_bfloat16* replay_qkv, const __nv_bfloat16* replay_conv_out,
                           const float* replay_g, const float* replay_beta,
                           std::int32_t num_layers, std::int32_t max_replay_T, const GdnGeom& geom,
                           std::int32_t committed, float eps, cudaStream_t stream,
                           std::int32_t bank, std::int32_t num_banks) {
  if (num_layers <= 0 || committed <= 0) return;
  if (geom.head_dim != kD) throw std::invalid_argument("gdn_replay_commit_all: head_dim must be 128");
  const std::int64_t C = geom.conv_channels();
  const dim3 conv_grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(num_layers));
  gdn_conv_commit_all_kernel<<<conv_grid, 256, 0, stream>>>(
      conv_ptrs, replay_qkv, C, max_replay_T, committed, bank, num_banks);
  QWUNNER_CUDA_CHECK(cudaGetLastError());

  const dim3 rec_grid(kStateTiles, static_cast<unsigned>(geom.v_heads),
                      static_cast<unsigned>(num_layers));
  gdn_recurrent_commit_all_kernel<<<rec_grid, dim3(kWarpSize, kNumWarps), 0, stream>>>(
      rec_ptrs, replay_conv_out, replay_g, replay_beta, geom.qk_heads, geom.v_heads, max_replay_T,
      committed, eps, bank, num_banks);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void gdn_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                  const float* w, __nv_bfloat16* out, const GdnGeom& geom, std::int32_t T,
                  float eps, cudaStream_t stream) {
  if (T <= 0) return;
  const std::int64_t rows = static_cast<std::int64_t>(T) * geom.v_heads;
  if (T <= 8) {
    constexpr int kW = 2;
    gdn_out_norm_kernel<kW><<<static_cast<unsigned>((rows + kW - 1) / kW), kW * 32, 0, stream>>>(
        core, z, z_ld, w, out, geom.v_heads, rows, eps);
  } else {
    constexpr int kW = 4;
    gdn_out_norm_kernel<kW><<<static_cast<unsigned>((rows + kW - 1) / kW), kW * 32, 0, stream>>>(
        core, z, z_ld, w, out, geom.v_heads, rows, eps);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwunner::kernels
