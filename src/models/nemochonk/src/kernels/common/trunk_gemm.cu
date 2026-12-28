#include "kernels/common/trunk_gemm.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

#include "core/lechaton_cuda_check.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/mxfp4.cuh"

namespace lechaton::kernels {

namespace {

// ── Online BF16 -> S8_K (INT8 1x64 + FP32 scale) quantization ───────────────────────────────
__global__ void __launch_bounds__(256) quantize_bf16_to_s8k_1x64_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    std::int8_t* __restrict__ w_i8,
    float* __restrict__ scales_f32,
    int M, int K) {
  const int nblk = K >> 6;  // 64 elements per block
  const std::size_t blk_id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(nblk);
  if (blk_id >= total) return;

  const std::size_t base = blk_id << 6;
  float vals[64];
  float amax = 0.0f;
#pragma unroll 4
  for (int i = 0; i < 64; ++i) {
    const float v = __bfloat162float(w_bf16[base + i]);
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  scales_f32[blk_id] = sc;
#pragma unroll 4
  for (int i = 0; i < 64; ++i) {
    int q = __float2int_rn(vals[i] * inv);
    q = max(-127, min(127, q));
    w_i8[base + i] = static_cast<std::int8_t>(q);
  }
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// ── Decode dp4a Trunk GEMV (T = 1..8): k_dm_prep + k_gemv_q8dg / k_gemv_q8dg_gen ────────────
template <bool ACT, bool X16>
__global__ void __launch_bounds__(32) k_dm_prep_f32(
    const float* __restrict__ x, int K, float clamp_scale, float inv_clamp,
    std::int8_t* __restrict__ xh, std::int8_t* __restrict__ xl, float* __restrict__ xsc) {
  const int ch = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const float4 xv = *reinterpret_cast<const float4*>(
      x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K) + ch * 128 + lane * 4);
  float v[4] = {xv.x, xv.y, xv.z, xv.w};
  if constexpr (ACT) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = clamped_relu2_val(v[i], clamp_scale, inv_clamp);
  }
  float s;
  std::uint32_t wh, wl;
  quant128_warp<X16>(v, s, wh, wl);
  const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(K) + ch * 128 + lane * 4;
  *reinterpret_cast<std::uint32_t*>(xh + off) = wh;
  if constexpr (X16) *reinterpret_cast<std::uint32_t*>(xl + off) = wl;
  if (lane == 0) xsc[m * (K >> 7) + ch] = s;
}

template <int KT, int MT, bool X16>
__global__ void __launch_bounds__(256) k_gemv_q8dg_f32(
    const std::int8_t* __restrict__ q,
    const float* __restrict__ sc,
    const std::int8_t* __restrict__ xh,
    const std::int8_t* __restrict__ xl,
    const float* __restrict__ xsc,
    int M, int N, float* __restrict__ y) {
  constexpr int K = KT;
  constexpr int NC = K / 512;
  constexpr int NCH = K / 128;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const std::int8_t* qr = q + static_cast<std::size_t>(row) * K;
  const float* sr = sc + static_cast<std::size_t>(row) * (K >> 6);
  uint4 qq[NC];
  float e[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int base = c * 512 + lane * 16;
    qq[c] = ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
    e[c] = sr[base >> 6];
  }

  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int base = c * 512 + lane * 16;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m < M) {
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + static_cast<std::size_t>(m) * K + base);
        int sh = __dp4a(static_cast<int>(qq[c].x), static_cast<int>(h4.x), 0x4B400000);
        sh = __dp4a(static_cast<int>(qq[c].y), static_cast<int>(h4.y), sh);
        sh = __dp4a(static_cast<int>(qq[c].z), static_cast<int>(h4.z), sh);
        sh = __dp4a(static_cast<int>(qq[c].w), static_cast<int>(h4.w), sh);
        float fv = __uint_as_float(static_cast<std::uint32_t>(sh)) - 12582912.0f;
        if constexpr (X16) {
          const uint4 l4 = *reinterpret_cast<const uint4*>(xl + static_cast<std::size_t>(m) * K + base);
          int sl = __dp4a(static_cast<int>(qq[c].x), static_cast<int>(l4.x), 0x4B400000);
          sl = __dp4a(static_cast<int>(qq[c].y), static_cast<int>(l4.y), sl);
          sl = __dp4a(static_cast<int>(qq[c].z), static_cast<int>(l4.z), sl);
          sl = __dp4a(static_cast<int>(qq[c].w), static_cast<int>(l4.w), sl);
          fv = fmaf(fv, 256.0f, __uint_as_float(static_cast<std::uint32_t>(sl)) - 12582912.0f);
        }
        acc[m] = fmaf(e[c] * xsc[m * NCH + (base >> 7)], fv, acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float a = warp_sum_xor(acc[m]);
    if (lane == 0 && m < M) y[static_cast<std::size_t>(m) * N + row] = a;
  }
}

template <int MT, bool X16>
__global__ void __launch_bounds__(256) k_gemv_q8dg_gen_f32(
    const std::int8_t* __restrict__ q,
    const float* __restrict__ sc,
    const std::int8_t* __restrict__ xh,
    const std::int8_t* __restrict__ xl,
    const float* __restrict__ xsc,
    int M, int N, int K, float* __restrict__ y) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int NC = K >> 9;
  const int NCH = K >> 7;
  const std::int8_t* qr = q + static_cast<std::size_t>(row) * K;
  const float* sr = sc + static_cast<std::size_t>(row) * (K >> 6);

  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

  for (int c = 0; c < NC; ++c) {
    const int base = c * 512 + lane * 16;
    const uint4 qq = ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
    const float ec = sr[base >> 6];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m < M) {
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + static_cast<std::size_t>(m) * K + base);
        int sh = __dp4a(static_cast<int>(qq.x), static_cast<int>(h4.x), 0x4B400000);
        sh = __dp4a(static_cast<int>(qq.y), static_cast<int>(h4.y), sh);
        sh = __dp4a(static_cast<int>(qq.z), static_cast<int>(h4.z), sh);
        sh = __dp4a(static_cast<int>(qq.w), static_cast<int>(h4.w), sh);
        float fv = __uint_as_float(static_cast<std::uint32_t>(sh)) - 12582912.0f;
        if constexpr (X16) {
          const uint4 l4 = *reinterpret_cast<const uint4*>(xl + static_cast<std::size_t>(m) * K + base);
          int sl = __dp4a(static_cast<int>(qq.x), static_cast<int>(l4.x), 0x4B400000);
          sl = __dp4a(static_cast<int>(qq.y), static_cast<int>(l4.y), sl);
          sl = __dp4a(static_cast<int>(qq.z), static_cast<int>(l4.z), sl);
          sl = __dp4a(static_cast<int>(qq.w), static_cast<int>(l4.w), sl);
          fv = fmaf(fv, 256.0f, __uint_as_float(static_cast<std::uint32_t>(sl)) - 12582912.0f);
        }
        acc[m] = fmaf(ec * xsc[m * NCH + (base >> 7)], fv, acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float a = warp_sum_xor(acc[m]);
    if (lane == 0 && m < M) y[static_cast<std::size_t>(m) * N + row] = a;
  }
}

// ── Prefill m16n8k32 INT8 Tensor Core GEMM (adapted from Strata ncx_pp_trunk.cuh, MIT) ──────
__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(std::uint32_t dst, const void* src, bool pred) {
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4(std::uint32_t dst, const void* src, bool pred) {
  const int sz = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void cp16(std::uint32_t dst, const void* src, bool pred) {
  uint4 v = make_uint4(0, 0, 0, 0);
  if (pred) v = *reinterpret_cast<const uint4*>(src);
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp4(std::uint32_t dst, const void* src, bool pred) {
  const unsigned v = pred ? *reinterpret_cast<const unsigned*>(src) : 0u;
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(dst), "r"(v) : "memory");
}
__device__ __forceinline__ void cp_commit() {}
template <int N>
__device__ __forceinline__ void cp_wait() {}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm_x4(std::uint32_t addr, std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mma8_s8(int& d0, int& d1, std::uint32_t a, std::uint32_t b) {
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  mma8_s8(d[0], d[1], a[0], b0);
  mma8_s8(d[0], d[1], a[2], b1);
  mma8_s8(d[2], d[3], a[1], b0);
  mma8_s8(d[2], d[3], a[3], b1);
}
#endif
#endif

constexpr int kPpBm = 128, kPpBn = 128, kPpThreads = 256, kPpTile = 128 * 64, kPpGrpM = 8;

template <bool X16>
__device__ __forceinline__ float pp_i2f(int v) {
  if constexpr (X16) return static_cast<float>(v);
  else return i2f_fast(v);
}

template <bool X16, bool ACT>
__global__ void __launch_bounds__(256) k_pp_xq_f32(
    const float* __restrict__ x, int M, int K, float cs, float inv_cs,
    std::int8_t* __restrict__ ah, std::int8_t* __restrict__ al, float* __restrict__ xs) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long nch = K >> 7;
  const long long total = static_cast<long long>(M) * nch;
  for (long long it = static_cast<long long>(blockIdx.x) * 8 + (threadIdx.x >> 5);
       it < total; it += static_cast<long long>(gridDim.x) * 8) {
    const long long m = it / nch;
    const long long ch = it - m * nch;
    const std::size_t off = static_cast<std::size_t>(m) * K + static_cast<std::size_t>(ch) * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + off);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    if constexpr (ACT) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = clamped_relu2_val(v[i], cs, inv_cs);
    }
    float s;
    std::uint32_t wh, wl;
    quant128_warp<X16>(v, s, wh, wl);
    *reinterpret_cast<std::uint32_t*>(ah + off) = wh;
    if constexpr (X16) *reinterpret_cast<std::uint32_t*>(al + off) = wl;
    if (lane == 0) xs[it] = s;
  }
}

struct standard_ptxas_opt {};
struct cutlass_ptxas_opt {};
template <bool Enable>
struct ptxas_opt_tag {
  using type = standard_ptxas_opt;
};
template <>
struct ptxas_opt_tag<true> {
  using type = cutlass_ptxas_opt;
};

// Measured on sm_89: <false, 3> gains +7.1%, while <true, 3> regresses -1.6%; opt-in only for <false, 3>.
template <bool X16, int PP_STAGES,
          typename PtxasTag = typename ptxas_opt_tag<(!X16 && PP_STAGES == 3)>::type>
__global__ void __launch_bounds__(kPpThreads, 1) k_pp_gemm_f32(
    const std::int8_t* __restrict__ ah, const std::int8_t* __restrict__ al,
    const float* __restrict__ xs, const std::int8_t* __restrict__ wq,
    const float* __restrict__ wsc, int M, int N, int K, float* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int NA = X16 ? 2 : 1;
  constexpr int STAGE_BYTES = (NA + 1) * kPpTile + 2 * 128 * 4;
  extern __shared__ __align__(128) std::uint8_t pp_smem[];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  const int num_m = (M + kPpBm - 1) / kPpBm;
  const int num_n = (N + kPpBn - 1) / kPpBn;
  const int grp_sz = kPpGrpM * num_n;
  const int grp_id = static_cast<int>(blockIdx.x) / grp_sz;
  const int first_m = grp_id * kPpGrpM;
  const int cur_m = min(kPpGrpM, num_m - first_m);
  const int in_grp = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
  const int bm = first_m + (in_grp % cur_m);
  const int bn = in_grp / cur_m;
  const int m0 = bm * kPpBm, n0 = bn * kPpBn;
  const int KB = K >> 6, ldsx = K >> 7;
  const std::uint32_t sbase0 = smem_u32(pp_smem);

  auto load_stage = [&](int s, int kb) {
    const std::uint32_t sb = sbase0 + s * STAGE_BYTES;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * kPpThreads, row = idx >> 2, c = idx & 3;
      const std::uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
      const int gm = m0 + row;
      const bool okm = gm < M;
      const std::size_t ao = static_cast<std::size_t>(okm ? gm : 0) * K + static_cast<std::size_t>(kb) * 64 + c * 16;
      cp16(sb + so, ah + ao, okm);
      if constexpr (X16) cp16(sb + kPpTile + so, al + ao, okm);
      const int gn = n0 + row;
      const bool okn = gn < N;
      cp16(sb + NA * kPpTile + so, wq + static_cast<std::size_t>(okn ? gn : 0) * K + static_cast<std::size_t>(kb) * 64 + c * 16, okn);
    }
    const std::uint32_t sc_base = sb + (NA + 1) * kPpTile;
    if (tid < 128) {
      const int gm = m0 + tid;
      const bool ok = gm < M;
      cp4(sc_base + tid * 4, xs + static_cast<std::size_t>(ok ? gm : 0) * ldsx + (kb >> 1), ok);
    } else {
      const int r = tid - 128, gn = n0 + r;
      const bool ok = gn < N;
      cp4(sc_base + 512 + r * 4, wsc + static_cast<std::size_t>(ok ? gn : 0) * KB + kb, ok);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
  for (int s = 0; s < PP_STAGES - 1; ++s) {
    if (s < KB) load_stage(s, s);
    cp_commit();
  }

  const int lr = lane & 7, lmi = lane >> 3;
  for (int kb = 0; kb < KB; ++kb) {
    cp_wait<PP_STAGES - 2>();
    __syncthreads();
    {
      const int nk = kb + PP_STAGES - 1;
      if (nk < KB) load_stage(nk % PP_STAGES, nk);
      cp_commit();
    }
    const std::uint32_t sb = sbase0 + (kb % PP_STAGES) * STAGE_BYTES;
    const float* sxs = reinterpret_cast<const float*>(pp_smem + (kb % PP_STAGES) * STAGE_BYTES + (NA + 1) * kPpTile);
    const float* sws = sxs + 128;

    int t[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

    std::uint32_t b[2][4][2];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
        const int c = ks * 2 + (lmi & 1);
        const std::uint32_t addr = sb + NA * kPpTile + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
        ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
      }
#pragma unroll
    for (int p = 0; p < NA; ++p) {
      if (p == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::uint32_t a[4];
          const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
          const int c = ks * 2 + (lmi >> 1);
          ldsm_x4(sb + p * kPpTile + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
#pragma unroll
          for (int j = 0; j < 4; ++j) mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
        }
    }
    float swc[4][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = wn * 32 + j * 8 + 2 * t4;
      swc[j][0] = sws[c];
      swc[j][1] = sws[c + 1];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = wm * 64 + i * 16 + g;
      const float s0 = sxs[r], s1 = sxs[r + 8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[i][j][0] = fmaf(pp_i2f<X16>(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
        acc[i][j][1] = fmaf(pp_i2f<X16>(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
        acc[i][j][2] = fmaf(pp_i2f<X16>(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
        acc[i][j][3] = fmaf(pp_i2f<X16>(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
      }
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = m0 + wm * 64 + i * 16 + g + h * 8;
        if (row < M && col < N) {
          float* dst = y + static_cast<std::size_t>(row) * N + col;
          dst[0] = acc[i][j][2 * h];
          if (col + 1 < N) dst[1] = acc[i][j][2 * h + 1];
        }
      }
    }
#endif
}

// ── BF16 / MXFP8 small-T GEMV (TB = 1..8) with optional fused clamped_relu2 ─────────────────
template <int TB, int WARPS_PER_BLOCK, bool ACT>
__global__ void bf16_gemm_small_t_act_f32_kernel(
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K, bool cache_x, float clamp_scale, float inv_clamp) {
  extern __shared__ float sm_x[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  if (cache_x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sm4 = reinterpret_cast<float4*>(sm_x);
    const int total_f4 = (TB * K) >> 2;
    for (int i = tid; i < total_f4; i += kThreads) {
      float4 v = x4[i];
      if constexpr (ACT) {
        v.x = clamped_relu2_val(v.x, clamp_scale, inv_clamp);
        v.y = clamped_relu2_val(v.y, clamp_scale, inv_clamp);
        v.z = clamped_relu2_val(v.z, clamp_scale, inv_clamp);
        v.w = clamped_relu2_val(v.w, clamp_scale, inv_clamp);
      }
      sm4[i] = v;
    }
    __syncthreads();
  }

  const float* xp = cache_x ? sm_x : x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  float acc[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  const uint4* w8 = reinterpret_cast<const uint4*>(
      weight + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const int groups8 = K >> 3;
  for (int g = lane; g < groups8; g += 32) {
    const uint4 packed = w8[g];
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const float4* xf = reinterpret_cast<const float4*>(xp + t * K + (g << 3));
      float4 x01 = xf[0];
      float4 x23 = xf[1];
      if constexpr (ACT) {
        if (!cache_x) {
          x01.x = clamped_relu2_val(x01.x, clamp_scale, inv_clamp);
          x01.y = clamped_relu2_val(x01.y, clamp_scale, inv_clamp);
          x01.z = clamped_relu2_val(x01.z, clamp_scale, inv_clamp);
          x01.w = clamped_relu2_val(x01.w, clamp_scale, inv_clamp);
          x23.x = clamped_relu2_val(x23.x, clamp_scale, inv_clamp);
          x23.y = clamped_relu2_val(x23.y, clamp_scale, inv_clamp);
          x23.z = clamped_relu2_val(x23.z, clamp_scale, inv_clamp);
          x23.w = clamped_relu2_val(x23.w, clamp_scale, inv_clamp);
        }
      }
      acc[t] = fmaf(w0.x, x01.x, acc[t]);
      acc[t] = fmaf(w0.y, x01.y, acc[t]);
      acc[t] = fmaf(w1.x, x01.z, acc[t]);
      acc[t] = fmaf(w1.y, x01.w, acc[t]);
      acc[t] = fmaf(w2.x, x23.x, acc[t]);
      acc[t] = fmaf(w2.y, x23.y, acc[t]);
      acc[t] = fmaf(w3.x, x23.z, acc[t]);
      acc[t] = fmaf(w3.y, x23.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float a = warp_sum_xor(acc[t]);
    if (lane == 0) y[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] = a;
  }
}

template <int TB, int WARPS_PER_BLOCK, bool ACT>
__global__ void mxfp8_1x32_gemm_small_t_act_f32_kernel(
    const std::uint8_t* __restrict__ weight_fp8,
    const std::uint8_t* __restrict__ scales_ue8m0,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K, bool cache_x, float clamp_scale, float inv_clamp) {
  extern __shared__ float sm_x[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  if (cache_x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sm4 = reinterpret_cast<float4*>(sm_x);
    const int total_f4 = (TB * K) >> 2;
    for (int i = tid; i < total_f4; i += kThreads) {
      float4 v = x4[i];
      if constexpr (ACT) {
        v.x = clamped_relu2_val(v.x, clamp_scale, inv_clamp);
        v.y = clamped_relu2_val(v.y, clamp_scale, inv_clamp);
        v.z = clamped_relu2_val(v.z, clamp_scale, inv_clamp);
        v.w = clamped_relu2_val(v.w, clamp_scale, inv_clamp);
      }
      sm4[i] = v;
    }
    __syncthreads();
  }

  const float* xp = cache_x ? sm_x : x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const int k_blocks = K >> 5;
  const int k_half_blocks = K >> 4;
  const uint4* w_row4 = reinterpret_cast<const uint4*>(
      weight_fp8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
  const std::uint8_t* s_row =
      scales_ue8m0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_blocks);

  float acc[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  for (int hb = lane; hb < k_half_blocks; hb += 32) {
    const uint4 p = w_row4[hb];
    const float sc = ue8m0_to_f32(s_row[hb >> 1]);
    const std::uint32_t words[4] = {p.x, p.y, p.z, p.w};

    float2 w_lo[4], w_hi[4];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      w_lo[wi] = fp8x2_e4m3_to_f32x2(static_cast<std::uint16_t>(u & 0xFFFFu));
      w_hi[wi] = fp8x2_e4m3_to_f32x2(static_cast<std::uint16_t>((u >> 16) & 0xFFFFu));
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const float4* xb4 = reinterpret_cast<const float4*>(xp + t * K + (hb << 4));
      float bacc = 0.0f;
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        float4 xv = xb4[wi];
        if constexpr (ACT) {
          if (!cache_x) {
            xv.x = clamped_relu2_val(xv.x, clamp_scale, inv_clamp);
            xv.y = clamped_relu2_val(xv.y, clamp_scale, inv_clamp);
            xv.z = clamped_relu2_val(xv.z, clamp_scale, inv_clamp);
            xv.w = clamped_relu2_val(xv.w, clamp_scale, inv_clamp);
          }
        }
        bacc = fmaf(w_lo[wi].x, xv.x, bacc);
        bacc = fmaf(w_lo[wi].y, xv.y, bacc);
        bacc = fmaf(w_hi[wi].x, xv.z, bacc);
        bacc = fmaf(w_hi[wi].y, xv.w, bacc);
      }
      acc[t] = fmaf(bacc, sc, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float a = warp_sum_xor(acc[t]);
    if (lane == 0) y[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] = a;
  }
}

// ── Conversion helpers for cuBLAS BF16 Tensor Core prefill ──────────────────────────────────
template <bool ACT>
__global__ void __launch_bounds__(256) f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    std::size_t n, float cs, float inv_cs) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n) return;
  float v = src[i];
  if constexpr (ACT) v = clamped_relu2_val(v, cs, inv_cs);
  dst[i] = __float2bfloat16_rn(v);
}

__global__ void __launch_bounds__(256) dequant_mxfp8_rows_to_bf16_kernel(
    const std::uint8_t* __restrict__ w_fp8,
    const std::uint8_t* __restrict__ scales_ue8m0,
    __nv_bfloat16* __restrict__ w_bf16,
    int row0, int rows, int K) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  const std::size_t total_pairs = static_cast<std::size_t>(rows) * static_cast<std::size_t>(K >> 1);
  if (idx >= total_pairs) return;
  const int k2 = K >> 1;
  const int r = static_cast<int>(idx / k2);
  const int c2 = static_cast<int>(idx - static_cast<std::size_t>(r) * k2);
  const std::size_t gr = static_cast<std::size_t>(row0 + r);
  const float sc = ue8m0_to_f32(scales_ue8m0[gr * (K >> 5) + (c2 >> 4)]);
  const std::uint16_t raw2 = reinterpret_cast<const std::uint16_t*>(w_fp8 + gr * K)[c2];
  const float2 f2 = fp8x2_e4m3_to_f32x2(raw2);
  __nv_bfloat162 o;
  o.x = __float2bfloat16_rn(f2.x * sc);
  o.y = __float2bfloat16_rn(f2.y * sc);
  reinterpret_cast<__nv_bfloat162*>(w_bf16)[idx] = o;
}

// ── Per-device workspace state ──────────────────────────────────────────────────────────────
struct TrunkWorkspace {
  bool ready = false;
  int dev = -1;
  int major = 0;
  int minor = 0;
  cublasHandle_t cublas = nullptr;
  cudaStream_t second_stream = nullptr;

  // Dual-stream dp4a decode activation planes (up to 8 rows x 12288 cols = ~200 KiB each)
  struct DmSlot {
    std::int8_t* xh = nullptr;
    std::int8_t* xl = nullptr;
    float* xsc = nullptr;
    std::size_t cap_elems = 0;
  } dm[2];

  // Prefill INT8 TC activation planes
  std::int8_t* pp_ah = nullptr;
  std::int8_t* pp_al = nullptr;
  float* pp_xs = nullptr;
  std::size_t pp_rows = 0;
  std::size_t pp_k = 0;

  // Prefill BF16 activation & tiled MXFP8->BF16 weight scratch (for cuBLAS BF16 TC GEMM)
  __nv_bfloat16* x_bf16 = nullptr;
  std::size_t x_bf16_elems = 0;
  __nv_bfloat16* w_tile_bf16 = nullptr;
  std::size_t w_tile_elems = 0;
};

TrunkWorkspace g_ws;

void ensure_ws_ready(int need_pp_rows, int need_k) {
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  if (g_ws.ready && g_ws.dev != cur_dev) {
    trunk_release_workspaces();
  }
  if (!g_ws.ready) {
    g_ws.dev = cur_dev;
    cudaDeviceGetAttribute(&g_ws.major, cudaDevAttrComputeCapabilityMajor, cur_dev);
    cudaDeviceGetAttribute(&g_ws.minor, cudaDevAttrComputeCapabilityMinor, cur_dev);
    cublasCreate(&g_ws.cublas);
    cublasSetMathMode(g_ws.cublas, CUBLAS_DEFAULT_MATH);
    const std::size_t dm_elems = 8ULL * 12288ULL;
    for (int s = 0; s < 2; ++s) {
      LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.dm[s].xh, dm_elems));
      LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.dm[s].xl, dm_elems));
      LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.dm[s].xsc, (dm_elems / 128) * sizeof(float)));
      g_ws.dm[s].cap_elems = dm_elems;
    }
    g_ws.ready = true;
  }
  const std::size_t req_rows = static_cast<std::size_t>(std::max(128, need_pp_rows));
  const std::size_t req_k = static_cast<std::size_t>(std::max(4096, need_k));
  if (g_ws.pp_rows < req_rows || g_ws.pp_k < req_k) {
    const std::size_t nr = std::max(g_ws.pp_rows, req_rows);
    const std::size_t nk = std::max(g_ws.pp_k, req_k);
    if (g_ws.pp_ah) cudaFree(g_ws.pp_ah);
    if (g_ws.pp_al) cudaFree(g_ws.pp_al);
    if (g_ws.pp_xs) cudaFree(g_ws.pp_xs);
    const std::size_t tot = nr * nk;
    LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.pp_ah, tot));
    LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.pp_al, tot));
    LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.pp_xs, (tot / 128) * sizeof(float)));
    g_ws.pp_rows = nr;
    g_ws.pp_k = nk;
  }
}

void ensure_x_bf16(std::size_t elems) {
  if (g_ws.x_bf16_elems >= elems) return;
  if (g_ws.x_bf16) cudaFree(g_ws.x_bf16);
  LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.x_bf16, elems * sizeof(__nv_bfloat16)));
  g_ws.x_bf16_elems = elems;
}

void ensure_w_tile_bf16(std::size_t elems) {
  if (g_ws.w_tile_elems >= elems) return;
  if (g_ws.w_tile_bf16) cudaFree(g_ws.w_tile_bf16);
  LECHATON_CUDA_CHECK(cudaMalloc(&g_ws.w_tile_bf16, elems * sizeof(__nv_bfloat16)));
  g_ws.w_tile_elems = elems;
}

template <int KT>
void launch_s8k_dg_k(
    const std::int8_t* w_i8, const float* scales, const float* x, float* y,
    int T, int M, bool act_relu2, float clamp_scale, cudaStream_t stream) {
  auto& slot = (stream != nullptr && stream == g_ws.second_stream) ? g_ws.dm[1] : g_ws.dm[0];
  const float inv_c = 1.0f / clamp_scale;
  if (act_relu2) {
    k_dm_prep_f32<true, true><<<dim3(KT / 128, T), 32, 0, stream>>>(
        x, KT, clamp_scale, inv_c, slot.xh, slot.xl, slot.xsc);
  } else {
    k_dm_prep_f32<false, true><<<dim3(KT / 128, T), 32, 0, stream>>>(
        x, KT, clamp_scale, inv_c, slot.xh, slot.xl, slot.xsc);
  }
  const dim3 grid((M + 7) / 8);
  switch (T) {
    case 1: k_gemv_q8dg_f32<KT, 1, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
    case 2: k_gemv_q8dg_f32<KT, 2, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
    case 3: k_gemv_q8dg_f32<KT, 3, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
    case 4: k_gemv_q8dg_f32<KT, 4, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
    case 5: k_gemv_q8dg_f32<KT, 5, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
    case 6: k_gemv_q8dg_f32<KT, 6, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
    default: k_gemv_q8dg_f32<KT, 8, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, y); break;
  }
}

void launch_s8k_dg_gen(
    const std::int8_t* w_i8, const float* scales, const float* x, float* y,
    int T, int M, int K, bool act_relu2, float clamp_scale, cudaStream_t stream) {
  auto& slot = (stream != nullptr && stream == g_ws.second_stream) ? g_ws.dm[1] : g_ws.dm[0];
  const float inv_c = 1.0f / clamp_scale;
  if (act_relu2) {
    k_dm_prep_f32<true, true><<<dim3(K / 128, T), 32, 0, stream>>>(
        x, K, clamp_scale, inv_c, slot.xh, slot.xl, slot.xsc);
  } else {
    k_dm_prep_f32<false, true><<<dim3(K / 128, T), 32, 0, stream>>>(
        x, K, clamp_scale, inv_c, slot.xh, slot.xl, slot.xsc);
  }
  const dim3 grid((M + 7) / 8);
  switch (T) {
    case 1: k_gemv_q8dg_gen_f32<1, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
    case 2: k_gemv_q8dg_gen_f32<2, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
    case 3: k_gemv_q8dg_gen_f32<3, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
    case 4: k_gemv_q8dg_gen_f32<4, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
    case 5: k_gemv_q8dg_gen_f32<5, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
    case 6: k_gemv_q8dg_gen_f32<6, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
    default: k_gemv_q8dg_gen_f32<8, true><<<grid, 256, 0, stream>>>(w_i8, scales, slot.xh, slot.xl, slot.xsc, T, M, K, y); break;
  }
}

template <bool X16, int NS>
void launch_pp_gemm_ns(
    const std::int8_t* w_i8, const float* scales, int T, int M, int K, float* y, cudaStream_t stream) {
  constexpr int NA = X16 ? 2 : 1;
  constexpr int SMEM = NS * ((NA + 1) * kPpTile + 2 * 128 * 4);
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(k_pp_gemm_f32<X16, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr_set = true;
  }
  const int nblk = ((T + 127) / 128) * ((M + 127) / 128);
  k_pp_gemm_f32<X16, NS><<<nblk, kPpThreads, SMEM, stream>>>(
      g_ws.pp_ah, g_ws.pp_al, g_ws.pp_xs, w_i8, scales, T, M, K, y);
}

void cublas_bf16_gemm_f32(
    const __nv_bfloat16* w_bf16,  // [M, K] row-major
    const __nv_bfloat16* x_bf16,  // [T, K] row-major
    float* y_f32,                 // [T, M] row-major (ld = M)
    int T, int M, int K, int ldy,
    cudaStream_t stream) {
  // Row-major Y[T, M] = X[T, K] @ W[M, K]^T
  // <=> Col-major Y^T[M, T] = W[K, M]^T @ X[K, T]  (cuBLAS: opA=T on W [K, M], opB=N on X [K, T])
  cublasSetStream(g_ws.cublas, stream);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      g_ws.cublas,
      CUBLAS_OP_T, CUBLAS_OP_N,
      M, T, K,
      &alpha,
      w_bf16, CUDA_R_16BF, K,
      x_bf16, CUDA_R_16BF, K,
      &beta,
      y_f32, CUDA_R_32F, ldy,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cublasGemmEx BF16 TC failed with status " + std::to_string(static_cast<int>(st)));
  }
}

}  // namespace

void launch_quantize_bf16_to_s8k_1x64(
    const __nv_bfloat16* w_bf16, std::int8_t* w_i8, float* scales_f32,
    int M, int K, cudaStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(K >> 6);
  const int grid = static_cast<int>((total + 255) / 256);
  quantize_bf16_to_s8k_1x64_kernel<<<grid, 256, 0, stream>>>(w_bf16, w_i8, scales_f32, M, K);
}

void trunk_init_workspaces(int max_pp_rows, int max_k, cudaStream_t second_stream) {
  ensure_ws_ready(max_pp_rows, max_k);
  if (second_stream != nullptr) g_ws.second_stream = second_stream;
}

void trunk_set_second_stream(cudaStream_t second_stream) {
  g_ws.second_stream = second_stream;
}

void trunk_release_workspaces() {
  if (!g_ws.ready) return;
  if (g_ws.dev >= 0) cudaSetDevice(g_ws.dev);
  if (g_ws.cublas) { cublasDestroy(g_ws.cublas); g_ws.cublas = nullptr; }
  for (int s = 0; s < 2; ++s) {
    if (g_ws.dm[s].xh) { cudaFree(g_ws.dm[s].xh); g_ws.dm[s].xh = nullptr; }
    if (g_ws.dm[s].xl) { cudaFree(g_ws.dm[s].xl); g_ws.dm[s].xl = nullptr; }
    if (g_ws.dm[s].xsc) { cudaFree(g_ws.dm[s].xsc); g_ws.dm[s].xsc = nullptr; }
    g_ws.dm[s].cap_elems = 0;
  }
  if (g_ws.pp_ah) { cudaFree(g_ws.pp_ah); g_ws.pp_ah = nullptr; }
  if (g_ws.pp_al) { cudaFree(g_ws.pp_al); g_ws.pp_al = nullptr; }
  if (g_ws.pp_xs) { cudaFree(g_ws.pp_xs); g_ws.pp_xs = nullptr; }
  g_ws.pp_rows = g_ws.pp_k = 0;
  if (g_ws.x_bf16) { cudaFree(g_ws.x_bf16); g_ws.x_bf16 = nullptr; g_ws.x_bf16_elems = 0; }
  if (g_ws.w_tile_bf16) { cudaFree(g_ws.w_tile_bf16); g_ws.w_tile_bf16 = nullptr; g_ws.w_tile_elems = 0; }
  g_ws.second_stream = nullptr;
  g_ws.ready = false;
  g_ws.dev = -1;
}

void launch_s8k_linear_f32(
    const std::int8_t* w_i8, const float* scales_f32,
    const float* x, float* y, int T, int M, int K,
    cudaStream_t stream, bool act_relu2, float clamp_scale, bool pp_x16) {
  if (T <= 0 || M <= 0 || K <= 0) return;
  if (T <= 8) {
    ensure_ws_ready(128, std::max(K, 4096));
    switch (K) {
      case 1536: launch_s8k_dg_k<1536>(w_i8, scales_f32, x, y, T, M, act_relu2, clamp_scale, stream); return;
      case 3072: launch_s8k_dg_k<3072>(w_i8, scales_f32, x, y, T, M, act_relu2, clamp_scale, stream); return;
      case 4096: launch_s8k_dg_k<4096>(w_i8, scales_f32, x, y, T, M, act_relu2, clamp_scale, stream); return;
      case 6144: launch_s8k_dg_k<6144>(w_i8, scales_f32, x, y, T, M, act_relu2, clamp_scale, stream); return;
      default: launch_s8k_dg_gen(w_i8, scales_f32, x, y, T, M, K, act_relu2, clamp_scale, stream); return;
    }
  }

  // Prefill T >= 9: m16n8k32 INT8 Tensor Core GEMM (zero weight dequant scratch!)
  const int tile_t = std::min(T, 1024);
  ensure_ws_ready(tile_t, K);
  const float inv_c = 1.0f / clamp_scale;
  const int step = static_cast<int>(std::max<std::size_t>(128, g_ws.pp_rows));
  for (int t0 = 0; t0 < T; t0 += step) {
    const int tc = std::min(step, T - t0);
    const float* xt = x + static_cast<std::size_t>(t0) * K;
    float* yt = y + static_cast<std::size_t>(t0) * M;
    const long long items = static_cast<long long>(tc) * (K >> 7);
    const unsigned blocks = static_cast<unsigned>(std::min<long long>((items + 7) / 8, 1 << 20));
    if (pp_x16) {
      if (act_relu2) k_pp_xq_f32<true, true><<<blocks, 256, 0, stream>>>(xt, tc, K, clamp_scale, inv_c, g_ws.pp_ah, g_ws.pp_al, g_ws.pp_xs);
      else k_pp_xq_f32<true, false><<<blocks, 256, 0, stream>>>(xt, tc, K, clamp_scale, inv_c, g_ws.pp_ah, g_ws.pp_al, g_ws.pp_xs);
      if (g_ws.major >= 8) launch_pp_gemm_ns<true, 3>(w_i8, scales_f32, tc, M, K, yt, stream);
      else launch_pp_gemm_ns<true, 2>(w_i8, scales_f32, tc, M, K, yt, stream);
    } else {
      if (act_relu2) k_pp_xq_f32<false, true><<<blocks, 256, 0, stream>>>(xt, tc, K, clamp_scale, inv_c, g_ws.pp_ah, g_ws.pp_al, g_ws.pp_xs);
      else k_pp_xq_f32<false, false><<<blocks, 256, 0, stream>>>(xt, tc, K, clamp_scale, inv_c, g_ws.pp_ah, g_ws.pp_al, g_ws.pp_xs);
      if (g_ws.major >= 8) launch_pp_gemm_ns<false, 3>(w_i8, scales_f32, tc, M, K, yt, stream);
      else launch_pp_gemm_ns<false, 2>(w_i8, scales_f32, tc, M, K, yt, stream);
    }
  }
}

void launch_bf16_linear_fast_f32(
    const __nv_bfloat16* weight, const float* x, float* y,
    int T, int M, int K, cudaStream_t stream, bool act_relu2, float clamp_scale) {
  if (T <= 0 || M <= 0 || K <= 0) return;
  const float inv_c = 1.0f / clamp_scale;
  if (T >= 9) {
    ensure_ws_ready(128, std::max(K, 4096));
    const std::size_t x_elems = static_cast<std::size_t>(T) * K;
    ensure_x_bf16(x_elems);
    const int grid = static_cast<int>((x_elems + 255) / 256);
    if (act_relu2) f32_to_bf16_kernel<true><<<grid, 256, 0, stream>>>(x, g_ws.x_bf16, x_elems, clamp_scale, inv_c);
    else f32_to_bf16_kernel<false><<<grid, 256, 0, stream>>>(x, g_ws.x_bf16, x_elems, clamp_scale, inv_c);
    cublas_bf16_gemm_f32(weight, g_ws.x_bf16, y, T, M, K, M, stream);
    return;
  }

  auto dispatch = [&](auto warps_tag, auto act_tag) {
    constexpr int kWarps = decltype(warps_tag)::value;
    constexpr bool kAct = decltype(act_tag)::value;
    const int blocks = (M + kWarps - 1) / kWarps;
    auto run_tb = [&](auto tb_tag, const float* xt, float* yt) {
      constexpr int kTB = decltype(tb_tag)::value;
      const bool cache_x = (kTB * K <= 12288);
      const std::size_t smem = cache_x ? (static_cast<std::size_t>(kTB * K) * sizeof(float)) : 0ULL;
      bf16_gemm_small_t_act_f32_kernel<kTB, kWarps, kAct><<<blocks, kWarps * 32, smem, stream>>>(
          weight, xt, yt, M, K, cache_x, clamp_scale, inv_c);
    };
    switch (T) {
      case 1: run_tb(std::integral_constant<int, 1>{}, x, y); break;
      case 2: run_tb(std::integral_constant<int, 2>{}, x, y); break;
      case 3: run_tb(std::integral_constant<int, 3>{}, x, y); break;
      case 4: run_tb(std::integral_constant<int, 4>{}, x, y); break;
      case 5: run_tb(std::integral_constant<int, 5>{}, x, y); break;
      case 6: run_tb(std::integral_constant<int, 6>{}, x, y); break;
      case 7:
        run_tb(std::integral_constant<int, 4>{}, x, y);
        run_tb(std::integral_constant<int, 3>{}, x + 4ULL * K, y + 4ULL * M);
        break;
      default:
        run_tb(std::integral_constant<int, 4>{}, x, y);
        run_tb(std::integral_constant<int, 4>{}, x + 4ULL * K, y + 4ULL * M);
        break;
    }
  };
  if (M >= 2048) {
    if (act_relu2) dispatch(std::integral_constant<int, 8>{}, std::true_type{});
    else dispatch(std::integral_constant<int, 8>{}, std::false_type{});
  } else {
    if (act_relu2) dispatch(std::integral_constant<int, 4>{}, std::true_type{});
    else dispatch(std::integral_constant<int, 4>{}, std::false_type{});
  }
}

void launch_mxfp8_linear_fast_f32(
    const std::uint8_t* weight_fp8, const std::uint8_t* scales_ue8m0,
    const float* x, float* y, int T, int M, int K,
    cudaStream_t stream, bool act_relu2, float clamp_scale) {
  if (T <= 0 || M <= 0 || K <= 0) return;
  const float inv_c = 1.0f / clamp_scale;
  if (T >= 9) {
    // Tiled MXFP8 -> BF16 dequant + cuBLAS BF16 Tensor Core GEMM (bounds tile scratch to ~64 MiB!)
    ensure_ws_ready(128, std::max(K, 4096));
    const std::size_t x_elems = static_cast<std::size_t>(T) * K;
    ensure_x_bf16(x_elems);
    const int xg = static_cast<int>((x_elems + 255) / 256);
    if (act_relu2) f32_to_bf16_kernel<true><<<xg, 256, 0, stream>>>(x, g_ws.x_bf16, x_elems, clamp_scale, inv_c);
    else f32_to_bf16_kernel<false><<<xg, 256, 0, stream>>>(x, g_ws.x_bf16, x_elems, clamp_scale, inv_c);

    // Tile along M so weight dequant scratch never exceeds ~32M BF16 elements (64 MiB)
    const int max_tile_m = std::max(256, static_cast<int>((32ULL * 1024ULL * 1024ULL) / static_cast<std::size_t>(K)));
    const int tile_m = std::min(M, max_tile_m);
    ensure_w_tile_bf16(static_cast<std::size_t>(tile_m) * K);

    for (int m0 = 0; m0 < M; m0 += tile_m) {
      const int mc = std::min(tile_m, M - m0);
      const std::size_t pairs = static_cast<std::size_t>(mc) * static_cast<std::size_t>(K >> 1);
      dequant_mxfp8_rows_to_bf16_kernel<<<static_cast<int>((pairs + 255) / 256), 256, 0, stream>>>(
          weight_fp8, scales_ue8m0, g_ws.w_tile_bf16, m0, mc, K);
      cublas_bf16_gemm_f32(g_ws.w_tile_bf16, g_ws.x_bf16, y + m0, T, mc, K, M, stream);
    }
    return;
  }

  auto dispatch = [&](auto warps_tag, auto act_tag) {
    constexpr int kWarps = decltype(warps_tag)::value;
    constexpr bool kAct = decltype(act_tag)::value;
    const int blocks = (M + kWarps - 1) / kWarps;
    auto run_tb = [&](auto tb_tag, const float* xt, float* yt) {
      constexpr int kTB = decltype(tb_tag)::value;
      const bool cache_x = (kTB * K <= 12288);
      const std::size_t smem = cache_x ? (static_cast<std::size_t>(kTB * K) * sizeof(float)) : 0ULL;
      mxfp8_1x32_gemm_small_t_act_f32_kernel<kTB, kWarps, kAct><<<blocks, kWarps * 32, smem, stream>>>(
          weight_fp8, scales_ue8m0, xt, yt, M, K, cache_x, clamp_scale, inv_c);
    };
    switch (T) {
      case 1: run_tb(std::integral_constant<int, 1>{}, x, y); break;
      case 2: run_tb(std::integral_constant<int, 2>{}, x, y); break;
      case 3: run_tb(std::integral_constant<int, 3>{}, x, y); break;
      case 4: run_tb(std::integral_constant<int, 4>{}, x, y); break;
      case 5: run_tb(std::integral_constant<int, 5>{}, x, y); break;
      case 6: run_tb(std::integral_constant<int, 6>{}, x, y); break;
      case 7:
        run_tb(std::integral_constant<int, 4>{}, x, y);
        run_tb(std::integral_constant<int, 3>{}, x + 4ULL * K, y + 4ULL * M);
        break;
      default:
        run_tb(std::integral_constant<int, 4>{}, x, y);
        run_tb(std::integral_constant<int, 4>{}, x + 4ULL * K, y + 4ULL * M);
        break;
    }
  };
  if (M >= 2048) {
    if (act_relu2) dispatch(std::integral_constant<int, 8>{}, std::true_type{});
    else dispatch(std::integral_constant<int, 8>{}, std::false_type{});
  } else {
    if (act_relu2) dispatch(std::integral_constant<int, 4>{}, std::true_type{});
    else dispatch(std::integral_constant<int, 4>{}, std::false_type{});
  }
}

}  // namespace lechaton::kernels
