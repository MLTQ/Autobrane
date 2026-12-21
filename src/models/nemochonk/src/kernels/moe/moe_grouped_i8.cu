#include "kernels/moe/moe_grouped_i8.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/lechaton_cuda_check.h"
#include "kernels/common/mxfp4.cuh"

namespace lechaton::kernels {

namespace {

constexpr int kGrpPairs = 16;   // Up to 16 pairs per work item (2 x n=8 MMA tiles)
constexpr int kI8Xs1 = 768 + 32;
constexpr int kI8Xs2 = 1024 + 32;

__device__ __forceinline__ void mma_s8_m16n8k32_mx(
    int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Counting-sort active pairs `(t, k)` whose `d_exp_ptrs[eid] != nullptr` into <=16-pair work items.
__global__ void __launch_bounds__(256) k_group_pairs_mx(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ ids,
    int np,
    int* __restrict__ order,
    int* __restrict__ wl_e,
    int* __restrict__ wl_s,
    int* __restrict__ wl_c,
    int* __restrict__ ng_out) {
  __shared__ int cnt[512], start[512], fill[512], gstart[512];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < 512; e += 256) {
    cnt[e] = 0;
    fill[e] = 0;
  }
  __syncthreads();
  for (int i = tid; i < np; i += 256) {
    const int e = ids[i];
    if (e >= 0 && e < 512 && d_exp_ptrs[e] != nullptr) {
      atomicAdd(&cnt[e], 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, g = 0;
    for (int e = 0; e < 512; ++e) {
      start[e] = s;
      s += cnt[e];
      gstart[e] = g;
      g += (cnt[e] + kGrpPairs - 1) / kGrpPairs;
    }
    *ng_out = g;
  }
  __syncthreads();
  for (int i = tid; i < np; i += 256) {
    const int e = ids[i];
    if (e >= 0 && e < 512 && d_exp_ptrs[e] != nullptr) {
      order[start[e] + atomicAdd(&fill[e], 1)] = i;
    }
  }
  for (int e = tid; e < 512; e += 256) {
    const int c = cnt[e];
    for (int k = 0; k * kGrpPairs < c; ++k) {
      const int g = gstart[e] + k;
      wl_e[g] = e;
      wl_s[g] = start[e] + k * kGrpPairs;
      wl_c[g] = min(kGrpPairs, c - k * kGrpPairs);
    }
  }
}

// Quantize FP32 latent `[T, 768]` once per token into 6 blocks of 128 (`hi` + optional `lo` planes).
// Grid: T, Block: 192 (6 warps x 32 lanes).
template <bool X16>
__global__ void __launch_bounds__(192) k_zq_f32_mx(
    const float* __restrict__ z,
    std::int8_t* __restrict__ zq,
    float* __restrict__ zs) {
  const int tok = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float4 zv = *reinterpret_cast<const float4*>(
      z + static_cast<std::size_t>(tok) * 768 + warp * 128 + lane * 4);
  float v[4] = {zv.x, zv.y, zv.z, zv.w};
  float sc;
  std::uint32_t wh, wl;
  quant128_warp<X16>(v, sc, wh, wl);
  std::int8_t* o = zq + static_cast<std::size_t>(tok) * (X16 ? 1536 : 768);
  *reinterpret_cast<std::uint32_t*>(o + warp * 128 + lane * 4) = wh;
  if constexpr (X16) {
    *reinterpret_cast<std::uint32_t*>(o + 768 + warp * 128 + lane * 4) = wl;
  }
  if (lane == 0) zs[static_cast<std::size_t>(tok) * 8 + warp] = sc;
}

// One 256-weight superblock (8 MXFP4 32-weight blocks) of rows `row0` and `row0 + 8` against NT=2
// n-tiles (up to 16 token pairs) of staged INT8 activations using `m16n8k32` Tensor Cores.
template <bool X16, int NT>
__device__ __forceinline__ void i8_sb_mx(
    const std::uint8_t* __restrict__ w_q,
    const std::uint8_t* __restrict__ w_s,
    int K, int row0, int sbi, int g, int t,
    const std::int8_t* xh, const std::int8_t* xl, int xs, int kloc,
    const float* xsc, int sblk, int ntl,
    float (&acc)[NT][4]) {
  const std::size_t q_row_b = static_cast<std::size_t>(K >> 1);
  const std::size_t s_row_b = static_cast<std::size_t>(K >> 5);
  const std::uint8_t* qa_base = w_q + static_cast<std::size_t>(row0) * q_row_b + sbi * 128;
  const std::uint8_t* qb_base = w_q + static_cast<std::size_t>(row0 + 8) * q_row_b + sbi * 128;
  const std::uint8_t* sa_base = w_s + static_cast<std::size_t>(row0) * s_row_b + sbi * 8;
  const std::uint8_t* sb_base = w_s + static_cast<std::size_t>(row0 + 8) * s_row_b + sbi * 8;

  std::uint32_t qa[8], qb[8];
  std::uint8_t ea[8], eb[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    qa[r] = *reinterpret_cast<const std::uint32_t*>(qa_base + r * 16 + t * 4);
    qb[r] = *reinterpret_cast<const std::uint32_t*>(qb_base + r * 16 + t * 4);
    ea[r] = sa_base[r];
    eb[r] = sb_base[r];
  }

  float blk[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) blk[n][j] = 0.0f;
  }

#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const std::uint32_t wa0 = static_cast<std::uint32_t>(mx4_i8(qa[r]));
    const std::uint32_t wa1 = static_cast<std::uint32_t>(mx4_i8(qa[r] >> 16));
    const std::uint32_t wb0 = static_cast<std::uint32_t>(mx4_i8(qb[r]));
    const std::uint32_t wb1 = static_cast<std::uint32_t>(mx4_i8(qb[r] >> 16));
    const float fa = ue8m0_half_to_f32(ea[r]);
    const float fb = ue8m0_half_to_f32(eb[r]);

#pragma unroll
    for (int n = 0; n < NT; ++n) {
      if (n < ntl) {
        const int off = (n * 8 + g) * xs + kloc + 32 * r + 8 * t;
        int ch[4] = {0, 0, 0, 0};
        const int2 bh = *reinterpret_cast<const int2*>(xh + off);
        mma_s8_m16n8k32_mx(ch, wa0, wb0, wa1, wb1, static_cast<std::uint32_t>(bh.x),
                           static_cast<std::uint32_t>(bh.y));
        if constexpr (X16) {
          int cl[4] = {0, 0, 0, 0};
          const int2 bl = *reinterpret_cast<const int2*>(xl + off);
          mma_s8_m16n8k32_mx(cl, wa0, wb0, wa1, wb1, static_cast<std::uint32_t>(bl.x),
                             static_cast<std::uint32_t>(bl.y));
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float fv = fmaf(i2f_fast(ch[j]), 256.0f, i2f_fast(cl[j]));
            blk[n][j] = fmaf(fv, (j < 2) ? fa : fb, blk[n][j]);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            blk[n][j] = fmaf(i2f_fast(ch[j]), (j < 2) ? fa : fb, blk[n][j]);
          }
        }
      }
    }

    if ((r & 3) == 3) {
      const int b = sblk + (r >> 2);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (n < ntl) {
          const float s0 = xsc[(n * 8 + 2 * t) * 8 + b];
          const float s1 = xsc[(n * 8 + 2 * t + 1) * 8 + b];
          acc[n][0] = fmaf(blk[n][0], s0, acc[n][0]);
          acc[n][1] = fmaf(blk[n][1], s1, acc[n][1]);
          acc[n][2] = fmaf(blk[n][2], s0, acc[n][2]);
          acc[n][3] = fmaf(blk[n][3], s1, acc[n][3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) blk[n][j] = 0.0f;
      }
    }
  }
}

// Grouped INT8 TC W1 (768 -> 4096) with fused `clamped_relu2` + `quant128` epilogue!
// Grid: 32 * max_items, Block: 256 (8 warps x 16 rows = 128 rows/CTA).
template <bool X16, int NT>
__global__ void __launch_bounds__(256) k_i8_w1_mx(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ order,
    const int* __restrict__ wl_e,
    const int* __restrict__ wl_s,
    const int* __restrict__ wl_c,
    const int* __restrict__ ng,
    const std::int8_t* __restrict__ zq,
    const float* __restrict__ zs,
    int topk, float clamp_scale, float inv_clamp_scale,
    std::int8_t* __restrict__ aq,
    float* __restrict__ asc) {
  constexpr int kPlane = (8 * NT) * kI8Xs1;
  const int rtile = static_cast<int>(blockIdx.x) & 31;
  const int it = static_cast<int>(blockIdx.x) >> 5;
  if (it >= *ng) return;

  const auto* blob = static_cast<const std::uint8_t*>(d_exp_ptrs[wl_e[it]]);
  if (!blob) return;

  extern __shared__ __align__(16) std::int8_t sm1[];
  std::int8_t* xh = sm1;
  std::int8_t* xl = sm1 + (X16 ? kPlane : 0);
  float* xsc = reinterpret_cast<float*>(sm1 + (X16 ? 2 : 1) * kPlane);

  const int cnt = wl_c[it];
  const int s0 = wl_s[it];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  for (int i = tid; i < (8 * NT) * 48; i += 256) {
    const int q = i / 48;
    const int c16 = i - q * 48;
    uint4 vh = make_uint4(0, 0, 0, 0);
    uint4 vl = vh;
    if (q < cnt) {
      const int tok = order[s0 + q] / topk;
      const std::int8_t* zp = zq + static_cast<std::size_t>(tok) * (X16 ? 1536 : 768) + c16 * 16;
      vh = *reinterpret_cast<const uint4*>(zp);
      if constexpr (X16) vl = *reinterpret_cast<const uint4*>(zp + 768);
    }
    *reinterpret_cast<uint4*>(xh + q * kI8Xs1 + c16 * 16) = vh;
    if constexpr (X16) *reinterpret_cast<uint4*>(xl + q * kI8Xs1 + c16 * 16) = vl;
  }
  for (int i = tid; i < (8 * NT) * 8; i += 256) {
    const int q = i >> 3;
    const int j = i & 7;
    xsc[q * 8 + j] = (q < cnt) ? zs[static_cast<std::size_t>(order[s0 + q] / topk) * 8 + j] : 1.0f;
  }
  __syncthreads();

  const std::uint8_t* w1_q = blob;
  const std::uint8_t* w1_s = blob + 4096ULL * 384ULL;
  const int row0 = rtile * 128 + warp * 16 + g;
  const int ntl = (cnt + 7) >> 3;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;
  }

#pragma unroll 1
  for (int sbi = 0; sbi < 3; ++sbi) {
    i8_sb_mx<X16, NT>(w1_q, w1_s, 768, row0, sbi, g, t, xh, xl, kI8Xs1, sbi * 256,
                      xsc, sbi * 2, ntl, acc);
  }

  // Fused epilogue: transpose 8 tokens x 128 rows in sm1, clamped_relu2 + quant128 -> aq, asc
  float* sh = reinterpret_cast<float*>(sm1);  // [8][128] = 4096 B
  const int rA = warp * 16 + g;
  const int rB = rA + 8;
#pragma unroll 1
  for (int n = 0; n < NT; ++n) {
    if (n * 8 >= cnt) break;
    __syncthreads();
    sh[(2 * t + 0) * 128 + rA] = acc[n][0];
    sh[(2 * t + 1) * 128 + rA] = acc[n][1];
    sh[(2 * t + 0) * 128 + rB] = acc[n][2];
    sh[(2 * t + 1) * 128 + rB] = acc[n][3];
    __syncthreads();
    const int q = n * 8 + warp;
    if (q < cnt) {
      const int p = order[s0 + q];
      const float4 hv = *reinterpret_cast<const float4*>(sh + warp * 128 + lane * 4);
      float v[4] = {
          clamped_relu2_val(hv.x, clamp_scale, inv_clamp_scale),
          clamped_relu2_val(hv.y, clamp_scale, inv_clamp_scale),
          clamped_relu2_val(hv.z, clamp_scale, inv_clamp_scale),
          clamped_relu2_val(hv.w, clamp_scale, inv_clamp_scale)};
      float sc;
      std::uint32_t wh, wl;
      quant128_warp<X16>(v, sc, wh, wl);
      std::int8_t* ap = aq + static_cast<std::size_t>(p) * (X16 ? 8192 : 4096);
      *reinterpret_cast<std::uint32_t*>(ap + rtile * 128 + lane * 4) = wh;
      if constexpr (X16) {
        *reinterpret_cast<std::uint32_t*>(ap + 4096 + rtile * 128 + lane * 4) = wl;
      }
      if (lane == 0) asc[static_cast<std::size_t>(p) * 32 + rtile] = sc;
    }
  }
}

// Grouped INT8 TC W2 (4096 -> 768), staged in 1024-wide K tiles.
// Grid: 6 * max_items, Block: 256 (8 warps x 16 rows = 128 rows/CTA).
template <bool X16, int NT>
__global__ void __launch_bounds__(256) k_i8_w2_mx(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ order,
    const int* __restrict__ wl_e,
    const int* __restrict__ wl_s,
    const int* __restrict__ wl_c,
    const int* __restrict__ ng,
    const std::int8_t* __restrict__ aq,
    const float* __restrict__ asc,
    float* __restrict__ y) {
  constexpr int kPlane = (8 * NT) * kI8Xs2;
  const int it = static_cast<int>(blockIdx.x) / 6;
  const int rtile = static_cast<int>(blockIdx.x) - it * 6;
  if (it >= *ng) return;

  const auto* blob = static_cast<const std::uint8_t*>(d_exp_ptrs[wl_e[it]]);
  if (!blob) return;
  const std::uint8_t* w2_q = blob + (4096ULL * 384ULL + 4096ULL * 24ULL);
  const std::uint8_t* w2_s = w2_q + 768ULL * 2048ULL;

  extern __shared__ __align__(16) std::int8_t sm2[];
  std::int8_t* xh = sm2;
  std::int8_t* xl = sm2 + (X16 ? kPlane : 0);
  float* xsc = reinterpret_cast<float*>(sm2 + (X16 ? 2 : 1) * kPlane);

  const int cnt = wl_c[it];
  const int s0 = wl_s[it];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = rtile * 128 + warp * 16 + g;
  const int ntl = (cnt + 7) >> 3;

  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;
  }

#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    __syncthreads();
    for (int i = tid; i < (8 * NT) * 64; i += 256) {
      const int q = i >> 6;
      const int c16 = i & 63;
      uint4 vh = make_uint4(0, 0, 0, 0);
      uint4 vl = vh;
      if (q < cnt) {
        const std::int8_t* ap =
            aq + static_cast<std::size_t>(order[s0 + q]) * (X16 ? 8192 : 4096) + kt * 1024 + c16 * 16;
        vh = *reinterpret_cast<const uint4*>(ap);
        if constexpr (X16) vl = *reinterpret_cast<const uint4*>(ap + 4096);
      }
      *reinterpret_cast<uint4*>(xh + q * kI8Xs2 + c16 * 16) = vh;
      if constexpr (X16) *reinterpret_cast<uint4*>(xl + q * kI8Xs2 + c16 * 16) = vl;
    }
    for (int i = tid; i < (8 * NT) * 8; i += 256) {
      const int q = i >> 3;
      const int j = i & 7;
      xsc[q * 8 + j] =
          (q < cnt) ? asc[static_cast<std::size_t>(order[s0 + q]) * 32 + kt * 8 + j] : 1.0f;
    }
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      i8_sb_mx<X16, NT>(w2_q, w2_s, 4096, row0, kt * 4 + s, g, t, xh, xl, kI8Xs2, s * 256,
                        xsc, s * 2, ntl, acc);
    }
  }

#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int q = n * 8 + 2 * t + (j & 1);
      if (q < cnt) {
        y[static_cast<std::size_t>(order[s0 + q]) * 768 + row0 + (j >> 1) * 8] = acc[n][j];
      }
    }
  }
}

// sm_75 fallback: dp4a per-pair W1/W2 reading the same `d_exp_ptrs` table (zero m16n8k32).
template <bool X16>
__global__ void __launch_bounds__(256) k_dp4a_w1_pair_fallback(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ ids,
    const std::int8_t* __restrict__ zq,
    const float* __restrict__ zs,
    int topk, float clamp_scale, float inv_clamp_scale,
    std::int8_t* __restrict__ aq,
    float* __restrict__ asc) {
  const int p = static_cast<int>(blockIdx.y);
  const int e = ids[p];
  const auto* blob = (e >= 0 && e < 512) ? static_cast<const std::uint8_t*>(d_exp_ptrs[e]) : nullptr;
  if (!blob) return;

  const int chunk = static_cast<int>(blockIdx.x);  // 0..31
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = p / topk;

  __shared__ __align__(16) std::int8_t xq[768];
  __shared__ __align__(16) std::int8_t xr[X16 ? 768 : 16];
  __shared__ float xsc[6];
  __shared__ float hs[128];

  const std::int8_t* zp = zq + static_cast<std::size_t>(tok) * (X16 ? 1536 : 768);
  for (int i = tid; i < 48; i += 256) {
    *reinterpret_cast<uint4*>(xq + i * 16) = *reinterpret_cast<const uint4*>(zp + i * 16);
    if constexpr (X16) {
      *reinterpret_cast<uint4*>(xr + i * 16) = *reinterpret_cast<const uint4*>(zp + 768 + i * 16);
    }
  }
  if (tid < 6) xsc[tid] = zs[static_cast<std::size_t>(tok) * 8 + tid];
  __syncthreads();

  int2 xh[3], xlo[3];
  float xl[3];
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    xh[it] = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
    if constexpr (X16) xlo[it] = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
    else xlo[it] = make_int2(0, 0);
    xl[it] = xsc[it * 2 + (lane >> 4)];
  }
  const std::uint8_t* wb = blob;
  const std::uint8_t* sb = blob + 4096ULL * 384ULL;
  for (int g = 0; g < 4; ++g) {
    std::uint32_t wv[4][3], ev[4][3];
    mxfp4_w1_load4_768(wb, sb, chunk * 128 + warp * 16 + g * 4, lane, wv, ev);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = 0.0f;
#pragma unroll
      for (int it = 0; it < 3; ++it) a = fmaf(mx4_dp4a_8<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
      const float sum = warp_sum_xor(a);
      if (lane == 0) hs[warp * 16 + g * 4 + j] = sum;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {
        clamped_relu2_val(hv.x, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.y, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.z, clamp_scale, inv_clamp_scale),
        clamped_relu2_val(hv.w, clamp_scale, inv_clamp_scale)};
    float sc;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, sc, wh, wl);
    std::int8_t* ap = aq + static_cast<std::size_t>(p) * (X16 ? 8192 : 4096);
    *reinterpret_cast<std::uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
    if (lane == 0) asc[static_cast<std::size_t>(p) * 32 + chunk] = sc;
  }
}

template <bool X16>
__global__ void __launch_bounds__(256) k_dp4a_w2_pair_fallback(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ ids,
    const std::int8_t* __restrict__ aq,
    const float* __restrict__ asc,
    float* __restrict__ y) {
  const int p = static_cast<int>(blockIdx.y);
  const int e = ids[p];
  const auto* blob = (e >= 0 && e < 512) ? static_cast<const std::uint8_t*>(d_exp_ptrs[e]) : nullptr;
  if (!blob) return;

  constexpr int kRW = 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.x) * (8 * kRW) + warp * kRW;

  __shared__ __align__(16) std::int8_t xq[4096];
  __shared__ __align__(16) std::int8_t xr[X16 ? 4096 : 16];
  __shared__ float xsc[32];

  const std::int8_t* ap = aq + static_cast<std::size_t>(p) * (X16 ? 8192 : 4096);
  *reinterpret_cast<uint4*>(xq + tid * 16) = *reinterpret_cast<const uint4*>(ap + tid * 16);
  if constexpr (X16) {
    *reinterpret_cast<uint4*>(xr + tid * 16) = *reinterpret_cast<const uint4*>(ap + 4096 + tid * 16);
  }
  if (tid < 32) xsc[tid] = asc[static_cast<std::size_t>(p) * 32 + tid];
  __syncthreads();

  const std::uint8_t* wb = blob + (4096ULL * 384ULL + 4096ULL * 24ULL);
  const std::uint8_t* sb = wb + 768ULL * 2048ULL;
  std::uint32_t wa[kRW][8], ea[kRW][8];
  float acc[kRW] = {0.0f, 0.0f};
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 0, wa, ea);
  mxfp4_w2_mul_half_4096<kRW, X16>(0, lane, xq, xr, xsc, wa, ea, acc);
  mxfp4_w2_load_half_4096<kRW>(wb, sb, r0, lane, 8, wa, ea);
  mxfp4_w2_mul_half_4096<kRW, X16>(8, lane, xq, xr, xsc, wa, ea, acc);
#pragma unroll
  for (int j = 0; j < kRW; ++j) {
    const float sum = warp_sum_xor(acc[j]);
    if (lane == 0) y[static_cast<std::size_t>(p) * 768 + r0 + j] = sum;
  }
}

// Weighted combine across `topk` experts for each token (only adds pairs whose `d_exp_ptrs[eid] != nullptr`).
__global__ void __launch_bounds__(256) k_expert_combine_accum_f32(
    const void* const* __restrict__ d_exp_ptrs,
    const int* __restrict__ ids,
    const float* __restrict__ y,
    const float* __restrict__ wts,
    int topk,
    float* __restrict__ z_accum,
    int zero_first) {
  const int t = static_cast<int>(blockIdx.x);
  for (int j = static_cast<int>(threadIdx.x); j < 768; j += 256) {
    float acc = zero_first ? 0.0f : z_accum[static_cast<std::size_t>(t) * 768 + j];
    for (int k = 0; k < topk; ++k) {
      const std::size_t p = static_cast<std::size_t>(t) * topk + k;
      const int e = ids[p];
      if (e >= 0 && e < 512 && d_exp_ptrs[e] != nullptr) {
        acc = fmaf(y[p * 768 + j], wts[p], acc);
      }
    }
    z_accum[static_cast<std::size_t>(t) * 768 + j] = acc;
  }
}

bool device_has_sm80_i8_tc() {
  int dev = 0;
  cudaGetDevice(&dev);
  static int s_major[16] = {};
  if (dev >= 0 && dev < 16) {
    if (s_major[dev] == 0) {
      int maj = 0;
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
      s_major[dev] = std::max(1, maj);
    }
    return s_major[dev] >= 8;
  }
  int maj = 0;
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  return maj >= 8;
}

}  // namespace

void GroupedExpertScratch::ensure(int max_tokens, int topk, bool use_x16) {
  const int need_t = std::max(1, max_tokens);
  const int need_p = need_t * std::max(1, topk);
  const int need_i = std::min(need_p, 512) + need_p / kGrpPairs + 4;
  if (need_t <= cap_tokens && need_p <= cap_pairs && need_i <= cap_items) return;

  release();
  cap_tokens = need_t;
  cap_pairs = need_p;
  cap_items = need_i;

  LECHATON_CUDA_CHECK(cudaMalloc(&d_order, static_cast<std::size_t>(cap_pairs) * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_wl_e, static_cast<std::size_t>(cap_items) * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_wl_s, static_cast<std::size_t>(cap_items) * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_wl_c, static_cast<std::size_t>(cap_items) * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_ng, sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_zq, static_cast<std::size_t>(cap_tokens) * 1536ULL));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_zs, static_cast<std::size_t>(cap_tokens) * 8ULL * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_aq, static_cast<std::size_t>(cap_pairs) * 8192ULL));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_asc, static_cast<std::size_t>(cap_pairs) * 32ULL * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(cap_pairs) * 768ULL * sizeof(float)));
  (void)use_x16;
}

void GroupedExpertScratch::release() {
  auto cf = [](auto*& p) {
    if (p) {
      cudaFree(p);
      p = nullptr;
    }
  };
  cf(d_order);
  cf(d_wl_e);
  cf(d_wl_s);
  cf(d_wl_c);
  cf(d_ng);
  cf(d_zq);
  cf(d_zs);
  cf(d_aq);
  cf(d_asc);
  cf(d_y);
  cap_tokens = 0;
  cap_pairs = 0;
  cap_items = 0;
}

void launch_moe_mxfp4_grouped_i8_f32(
    const void* const* d_exp_ptrs,
    const int* d_topk_ids,
    const float* d_topk_weights,
    const float* d_latent,
    float* d_z_accum,
    bool zero_accum,
    int T, int topk,
    float clamp_scale,
    GroupedExpertScratch& scratch,
    bool use_x16,
    cudaStream_t stream) {
  if (T <= 0 || topk <= 0) return;
  const int np = T * topk;
  scratch.ensure(T, topk, use_x16);

  const float inv_clamp = 1.0f / clamp_scale;
  if (use_x16) {
    k_zq_f32_mx<true><<<T, 192, 0, stream>>>(d_latent, scratch.d_zq, scratch.d_zs);
  } else {
    k_zq_f32_mx<false><<<T, 192, 0, stream>>>(d_latent, scratch.d_zq, scratch.d_zs);
  }

  if (device_has_sm80_i8_tc()) {
    k_group_pairs_mx<<<1, 256, 0, stream>>>(
        d_exp_ptrs, d_topk_ids, np,
        scratch.d_order, scratch.d_wl_e, scratch.d_wl_s, scratch.d_wl_c, scratch.d_ng);
    const int max_items = std::min(np, 512) + np / kGrpPairs + 1;
    if (use_x16) {
      constexpr std::size_t kSmem1 = 2ULL * 16ULL * kI8Xs1 + 16ULL * 8ULL * sizeof(float);
      constexpr std::size_t kSmem2 = 2ULL * 16ULL * kI8Xs2 + 16ULL * 8ULL * sizeof(float);
      k_i8_w1_mx<true, 2><<<32 * max_items, 256, kSmem1, stream>>>(
          d_exp_ptrs, scratch.d_order, scratch.d_wl_e, scratch.d_wl_s, scratch.d_wl_c,
          scratch.d_ng, scratch.d_zq, scratch.d_zs, topk, clamp_scale, inv_clamp,
          scratch.d_aq, scratch.d_asc);
      k_i8_w2_mx<true, 2><<<6 * max_items, 256, kSmem2, stream>>>(
          d_exp_ptrs, scratch.d_order, scratch.d_wl_e, scratch.d_wl_s, scratch.d_wl_c,
          scratch.d_ng, scratch.d_aq, scratch.d_asc, scratch.d_y);
    } else {
      constexpr std::size_t kSmem1 = 1ULL * 16ULL * kI8Xs1 + 16ULL * 8ULL * sizeof(float);
      constexpr std::size_t kSmem2 = 1ULL * 16ULL * kI8Xs2 + 16ULL * 8ULL * sizeof(float);
      k_i8_w1_mx<false, 2><<<32 * max_items, 256, kSmem1, stream>>>(
          d_exp_ptrs, scratch.d_order, scratch.d_wl_e, scratch.d_wl_s, scratch.d_wl_c,
          scratch.d_ng, scratch.d_zq, scratch.d_zs, topk, clamp_scale, inv_clamp,
          scratch.d_aq, scratch.d_asc);
      k_i8_w2_mx<false, 2><<<6 * max_items, 256, kSmem2, stream>>>(
          d_exp_ptrs, scratch.d_order, scratch.d_wl_e, scratch.d_wl_s, scratch.d_wl_c,
          scratch.d_ng, scratch.d_aq, scratch.d_asc, scratch.d_y);
    }
  } else {
    if (use_x16) {
      k_dp4a_w1_pair_fallback<true><<<dim3(32, np), 256, 0, stream>>>(
          d_exp_ptrs, d_topk_ids, scratch.d_zq, scratch.d_zs, topk, clamp_scale, inv_clamp,
          scratch.d_aq, scratch.d_asc);
      k_dp4a_w2_pair_fallback<true><<<dim3(48, np), 256, 0, stream>>>(
          d_exp_ptrs, d_topk_ids, scratch.d_aq, scratch.d_asc, scratch.d_y);
    } else {
      k_dp4a_w1_pair_fallback<false><<<dim3(32, np), 256, 0, stream>>>(
          d_exp_ptrs, d_topk_ids, scratch.d_zq, scratch.d_zs, topk, clamp_scale, inv_clamp,
          scratch.d_aq, scratch.d_asc);
      k_dp4a_w2_pair_fallback<false><<<dim3(48, np), 256, 0, stream>>>(
          d_exp_ptrs, d_topk_ids, scratch.d_aq, scratch.d_asc, scratch.d_y);
    }
  }

  k_expert_combine_accum_f32<<<T, 256, 0, stream>>>(
      d_exp_ptrs, d_topk_ids, scratch.d_y, d_topk_weights, topk, d_z_accum,
      zero_accum ? 1 : 0);
}

}  // namespace lechaton::kernels
