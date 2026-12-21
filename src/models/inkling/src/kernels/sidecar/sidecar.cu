// Split-Attention Multi-GPU Sidecar implementation (compiled for sm_75 + primary arch).
//
// Performance architecture:
//   1. SealKV-style 3-region 16-token head-major tiled KV layout ([HKV=8][num_tiles][tile_bytes]):
//      - Protected Sink [0, 64): exact rotated FP16 (4 tiles = 64 tokens, 2 MiB across 8 visits).
//      - Recent Window Ring [sealed_end, L): exact rotated FP16 (64-row ring, decouples sealing from decode & spec!).
//      - Sealed Middle [64, sealed_end): 16-token INT4 Block Mean Subtraction (BMS) + TQ4 / LoopDelta-TQ!
//        * TQ4+BMS tile (16 tok x 1 head): 1024 B codes + 32 B FP16 scales + 80 B INT4 BMS mean = 1136 B.
//        * LD2+BMS tile (16 tok x 1 head):  512 B codes + 64 B __half2 metas + 80 B INT4 BMS mean = 656 B.
//   2. Decode: Single-kernel zero-copy PCIe atomic doorbell (100% CUDA Graph & cudaGraphCondTypeSwitch safe) +
//      U=2 double-buffered tiled FlashAttention on the sidecar GPU.
//   3. Prefill: Register-resident Turing/Ada PTX mma.sync.aligned.m16n8k8 FlashAttention-2 (Q, S, P, O all in
//      registers; only 12.5 KiB shared memory -> 3-4x higher SM occupancy on sm_75!).
#include "kernels/sidecar/sidecar.h"

#include "core/device.h"
#include "kernels/common/bms.cuh"
#include "kernels/common/loopdelta.cuh"
#include "kernels/common/tq4.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SIDECAR_CPU_PAUSE() _mm_pause()
#else
#define SIDECAR_CPU_PAUSE() ((void)0)
#endif

namespace ingine::kernels::sidecar {
namespace {

constexpr int HQ = 24;
constexpr int HKV = 8;
constexpr int GQA = HQ / HKV;  // 3
constexpr int D = 128;
constexpr int KV_DIM = HKV * D;  // 1024
constexpr int DREL = 16;
constexpr int EXT = 1024;
constexpr int MAX_M = 8;
constexpr int MAX_SPLITS = 64;

// 16-token head-major sealed tile sizes with INT4 Block Mean Subtraction (BMS) + Protected Sink & Recent Ring
constexpr int kTileToks = bms::kBlockToks;                    // 16
constexpr int kSinkTiles = bms::kSinkTiles;                   // 4 (first 64 tokens in rotated FP16)
constexpr int kSinkToks = bms::kSinkToks;                     // 64
constexpr int kRecentToks = bms::kRecentToks;                 // 64 (power-of-2 rotated FP16 ring)
constexpr int kRecentMask = bms::kRecentMask;                 // 63
constexpr std::size_t kTq4TileCodes = bms::kTq4TileCodes;     // 1024 B
constexpr std::size_t kTq4TileMeanOff = bms::kTq4TileMeanOff; // 1056 B
constexpr std::size_t kTq4TileBytes = bms::kTq4TileBytes;     // 1136 B
constexpr std::size_t kLd2TileCodes = bms::kLd2TileCodes;     //  512 B
constexpr std::size_t kLd2TileMeanOff = bms::kLd2TileMeanOff; //  576 B
constexpr std::size_t kLd2TileBytes = bms::kLd2TileBytes;     //  656 B
constexpr std::size_t kSinkVisitHalfBytes = std::size_t(HKV) * kSinkToks * D * sizeof(__half);      // 128 KiB
constexpr std::size_t kRingVisitHalfBytes = std::size_t(HKV) * kRecentToks * D * sizeof(__half);    // 128 KiB

constexpr int R_FULL = 8664;
constexpr int OFF_Q = 0;
constexpr int OFF_GATE = 3072;
constexpr int OFF_REL = 6144;
constexpr int OFF_SINK = 6528;
constexpr int OFF_K = 6552;
constexpr int OFF_V = 7576;
constexpr int OFF_KDYN = 8600;
constexpr int OFF_VDYN = 8632;

constexpr float CLIP_QK = 22.627416997969522f;
constexpr float CLIP_REL = 8.0f;
constexpr float INV_3 = 1.f / 3.f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float QSCALE = 0.08838834764831845f * LOG2E;  // (1 / sqrt(128)) * log2(e)
constexpr float NEG_INIT = -1e30f;

constexpr std::array<int, 8> kDefaultFullAnchor3Pass = {-1, -1, -1, 1, 2, 1, 2, -1};

// ---- Architecture-neutral BF16 / PTX helpers (work identically on sm_75, sm_89, sm_120) ----

__device__ __forceinline__ std::uint16_t float_to_bf16_bits(float x) {
  std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ __forceinline__ float bf16r_soft(float x) { return bf16_bits_to_float(float_to_bf16_bits(x)); }

__device__ __forceinline__ float clip_factor(float ss, float t) {
  const float norm = ss > 0.f ? ss * rsqrtf(ss) : 0.f;
  return fminf(1.f, __fdividef(t, norm + 1e-6f));
}

__device__ __forceinline__ float wsum(float x) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

__device__ __forceinline__ float hsum16(float x) {
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

__device__ __forceinline__ long long ld_s64(const long long* ptr) {
  long long v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys(std::uint32_t* ptr, std::uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* ptr) {
  std::uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float half_bits_to_float(std::uint16_t raw) {
  return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float2 half2_bits_to_float2(std::uint32_t raw) {
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

__device__ __forceinline__ std::uint32_t pack_half2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// Native Turing/Ampere/Ada/Blackwell Tensor Core MMA: D[16x8] += A[16x8] * B[8x8] (f16 -> f32).
__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(b0));
}

// ---- Shared PCIe mapped pinned staging structs (coherent between primary GPU, CPU worker, and sidecar GPU) ----

struct alignas(64) DecodeMailbox {
  std::uint32_t req_seq;
  std::uint32_t done_seq;
  std::int32_t visit;
  std::int32_t M;
  std::int64_t pos0;
  std::int32_t status;
  std::int32_t pad;
  std::uint64_t tree_depths;  // 8 x uint8 depth (or path[0..7] when visit == -2)
  std::uint64_t tree_masks;   // 8 x uint8 ancestor bitmask (0 = linear)
};

struct alignas(64) DecodePayloadIn {
  float q_rot[MAX_M * HQ * D];       // 96 KiB max (12 KiB at M=1)
  float rel[MAX_M * HQ * DREL];      // 12 KiB max (1.5 KiB at M=1)
  float sink[MAX_M * HQ];            // 768 B max  (96 B at M=1)
  float kv_new[2 * MAX_M * KV_DIM];  // 64 KiB max (8 KiB at M=1)
};

struct alignas(64) DecodePayloadOut {
  float o[MAX_M * HQ * D];  // 96 KiB max (12 KiB at M=1)
};

// ============================================================================================
// PRIMARY GPU (primary GPU) KERNELS
// ============================================================================================

template <int M>
__global__ void sidecar_decode_bridge_kernel(const float* __restrict__ proj, const float* __restrict__ q_scale,
                                             const float* __restrict__ r_scale, const float* __restrict__ k_conv,
                                             const float* __restrict__ v_conv, float* __restrict__ conv_k_state,
                                             float* __restrict__ conv_v_state, const long long* __restrict__ pos_ptr,
                                             std::uint16_t* __restrict__ out_bf16, int full_visit,
                                             const kernels::TreePlan* __restrict__ tree,
                                             DecodeMailbox* __restrict__ mb, DecodePayloadIn* __restrict__ in_buf,
                                             const DecodePayloadOut* __restrict__ out_buf) {
  constexpr int NT = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = lane >> 4;
  const int c = lane & 15;

  __shared__ float sm_kv[M][KV_DIM];
  __shared__ long long s_p0;
  if (tid == 0) s_p0 = ld_s64(pos_ptr);
  __syncthreads();
  const int p0 = static_cast<int>(s_p0);

  auto tau_of = [&](int m) -> float {
    const int dm = (M > 1 && tree) ? int(tree->depth[m]) : m;
    return 1.f + 0.1f * logf(fmaxf(float(p0 + dm + 1) / 8192.f, 1.f));
  };

  // 1. Q prep + FWHT forward rotation -> in_buf->q_rot[m, h, d]
  for (int row = warp; row < M * HQ; row += NT / 32) {
    const int m = row / HQ;
    const int h = row % HQ;
    const float tau = tau_of(m);
    const float4 a = reinterpret_cast<const float4*>(proj + std::size_t(m) * R_FULL + OFF_Q + h * D)[lane];
    const float4 s = reinterpret_cast<const float4*>(q_scale + h * D)[lane];
    float x[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    const float f = clip_factor(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), CLIP_QK);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] = bf16r_soft(bf16r_soft(x[e] * f) * tau);
    tq4::fwht128_warp32_fwd(x, lane);
    reinterpret_cast<float4*>(in_buf->q_rot + std::size_t(row) * D)[lane] = make_float4(x[0], x[1], x[2], x[3]);
  }

  // 2. Rel prep -> in_buf->rel[m, h, 0..15]
  for (int row = warp * 2 + half; row < M * HQ; row += (NT / 32) * 2) {
    const int m = row / HQ;
    const int h = row % HQ;
    const float r = proj[std::size_t(m) * R_FULL + OFF_REL + h * DREL + c] * r_scale[h * DREL + c];
    const float y = bf16r_soft(bf16r_soft(r * clip_factor(hsum16(r * r), CLIP_REL)) * tau_of(m));
    in_buf->rel[row * DREL + c] = y;
  }

  // 3. Sink copy -> in_buf->sink[m, h]
  if (tid < M * HQ) {
    const int m = tid / HQ;
    const int h = tid % HQ;
    in_buf->sink[tid] = proj[std::size_t(m) * R_FULL + OFF_SINK + h];
  }

  // 4. Dynamic K & V conv + clip/rms_norm -> in_buf->kv_new[kv, m, ch], updating conv_*_state
  for (int kv = 0; kv < 2; ++kv) {
    const float* wt = kv ? v_conv : k_conv;
    float* st = kv ? conv_v_state : conv_k_state;
    const int off = kv ? OFF_V : OFF_K;
    const int dyn_off = kv ? OFF_VDYN : OFF_KDYN;
    for (int ch = tid; ch < KV_DIM; ch += NT) {
      const int g = ch >> 7;
      float e[3 + M];
#pragma unroll
      for (int j = 0; j < 3; ++j) e[j] = st[j * KV_DIM + ch];
#pragma unroll
      for (int m = 0; m < M; ++m) e[3 + m] = proj[std::size_t(m) * R_FULL + off + ch];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float e0 = e[m], e1 = e[m + 1], e2 = e[m + 2];
        if constexpr (M > 1) {
          if (tree) {
            e0 = kernels::pick_reg(e, int(tree->conv_src[m][0]));
            e1 = kernels::pick_reg(e, int(tree->conv_src[m][1]));
            e2 = kernels::pick_reg(e, int(tree->conv_src[m][2]));
          }
        }
        const float taps[4] = {e0, e1, e2, e[m + 3]};
        float o = 0.f;
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) {
          const float w = __fadd_rn(wt[lag * KV_DIM + ch], proj[std::size_t(m) * R_FULL + dyn_off + g * 4 + lag]);
          o = __fadd_rn(o, __fmul_rn(w, taps[3 - lag]));
        }
        sm_kv[m][ch] = bf16r_soft(__fmul_rn(__fadd_rn(o, e[m + 3]), INV_3));
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) st[i * KV_DIM + ch] = e[M + i];
    }
    __syncthreads();
    for (int mh = warp; mh < M * HKV; mh += NT / 32) {
      const int m = mh / HKV;
      const int g = mh % HKV;
      const float4 x = reinterpret_cast<const float4*>(&sm_kv[m][g * D])[lane];
      const float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      const float f = (kv == 0) ? clip_factor(ss, CLIP_QK) : rsqrtf(ss / float(D) + 1e-6f);
      float y[4] = {bf16r_soft(x.x * f), bf16r_soft(x.y * f), bf16r_soft(x.z * f), bf16r_soft(x.w * f)};
      reinterpret_cast<float4*>(in_buf->kv_new + (std::size_t(kv * M + m) * KV_DIM + g * D))[lane] =
          make_float4(y[0], y[1], y[2], y[3]);
    }
    __syncthreads();
  }

  // 5. Flush PCIe writes and ring atomic doorbell
  __threadfence_system();
  if (tid == 0) {
    const std::uint32_t seq = mb->req_seq + 1u;
    mb->visit = full_visit;
    mb->M = M;
    mb->pos0 = s_p0;
    std::uint64_t dp = 0, mp = 0;
    if constexpr (M > 1) {
      if (tree) {
        for (int k = 0; k < M; ++k) {
          dp |= (std::uint64_t(std::uint8_t(tree->depth[k])) << (8 * k));
          mp |= (std::uint64_t(tree->anc_mask[k]) << (8 * k));
        }
      }
    }
    mb->tree_depths = dp;
    mb->tree_masks = mp;
    __threadfence_system();
    st_release_sys(&mb->req_seq, seq);
    while (ld_acquire_sys(&mb->done_seq) != seq) {
      __nanosleep(500);
    }
  }
  __syncthreads();

  // 6. Epilogue: read O_orig from mapped host memory, apply sigmoid(gate), write BF16 attn_out
  const int total = M * HQ * D;
  for (int idx = tid; idx < total; idx += NT) {
    const int m = idx / (HQ * D);
    const int rem = idx - m * (HQ * D);
    const float o = bf16r_soft(out_buf->o[idx]);
    const float g = proj[std::size_t(m) * R_FULL + OFF_GATE + rem];
    const float gate = __fdividef(1.f, 1.f + __expf(-g));
    out_bf16[idx] = float_to_bf16_bits(o * gate);
  }
}

__global__ void sidecar_compact_bridge_kernel(const long long* __restrict__ pos_ptr,
                                              const kernels::TreeAcceptResult* __restrict__ res,
                                              DecodeMailbox* __restrict__ mb) {
  if (threadIdx.x != 0) return;
  const int acc = res->accepted;
  if (acc <= 0) return;
  bool need = false;
  std::uint64_t path_packed = 0;
  for (int d = 0; d <= acc && d < MAX_M; ++d) {
    const int nd = res->path[d];
    if (nd != d) need = true;
    path_packed |= (std::uint64_t(std::uint8_t(nd)) << (8 * d));
  }
  if (!need) return;
  const std::uint32_t seq = mb->req_seq + 1u;
  mb->visit = -2;
  mb->M = acc;
  mb->pos0 = ld_s64(pos_ptr);
  mb->tree_depths = path_packed;
  mb->tree_masks = 0;
  __threadfence_system();
  st_release_sys(&mb->req_seq, seq);
  while (ld_acquire_sys(&mb->done_seq) != seq) {
    __nanosleep(500);
  }
}

// Compact accepted speculative tree path inside the rotated-FP16 Sink & Recent Window Ring.
// Every newly verified token p0 + 1 .. p0 + acc is guaranteed >= sealed_end, so it lives in sink/ring.
__global__ void sidecar_compact_kv_kernel(int p0, int acc, std::uint64_t path_packed, __half* __restrict__ k_sink,
                                          __half* __restrict__ v_sink, __half* __restrict__ k_ring,
                                          __half* __restrict__ v_ring) {
  // Grid: (2 * HKV), Block: 64. Each (kv, head) compacts d = 1..acc sequentially (path[d] >= d -> in-place safe!).
  const int kv = blockIdx.x / HKV;
  const int g = blockIdx.x % HKV;
  const int tid = threadIdx.x;  // 0..63 -> 2 __halfs (4 B) per thread = 128 __halfs per row!
  __half* sink_head = (kv ? v_sink : k_sink) + std::size_t(g) * kSinkToks * D;
  __half* ring_head = (kv ? v_ring : k_ring) + std::size_t(g) * kRecentToks * D;

  for (int d = 1; d <= acc; ++d) {
    const int src_m = int((path_packed >> (8 * d)) & 0xffu);
    if (src_m == d) continue;
    const int src_row = p0 + src_m;
    const int dst_row = p0 + d;
    const __half* src = (src_row < kSinkToks) ? (sink_head + std::size_t(src_row) * D)
                                              : (ring_head + std::size_t(src_row & kRecentMask) * D);
    __half* dst = (dst_row < kSinkToks) ? (sink_head + std::size_t(dst_row) * D)
                                        : (ring_head + std::size_t(dst_row & kRecentMask) * D);
    reinterpret_cast<std::uint32_t*>(dst)[tid] = reinterpret_cast<const std::uint32_t*>(src)[tid];
    __syncthreads();
  }
}

__global__ void sidecar_extract_sink_kernel(const std::uint16_t* __restrict__ proj_bf16, int ld, int T,
                                            float* __restrict__ sink_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * HQ) {
    const int t = idx / HQ;
    const int h = idx % HQ;
    sink_out[idx] = bf16_bits_to_float(proj_bf16[std::size_t(t) * ld + OFF_SINK + h]);
  }
}

__global__ void sidecar_prefill_gate_kernel(const std::uint16_t* __restrict__ o_bf16,
                                            const std::uint16_t* __restrict__ proj_bf16, int ld, int T,
                                            std::uint16_t* __restrict__ out_bf16) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * HQ * D;
  if (idx < total) {
    const int t = idx / (HQ * D);
    const int rem = idx - t * (HQ * D);
    const float o = bf16_bits_to_float(o_bf16[idx]);
    const float g = bf16_bits_to_float(proj_bf16[std::size_t(t) * ld + OFF_GATE + rem]);
    const float gate = __fdividef(1.f, 1.f + __expf(-g));
    out_bf16[idx] = float_to_bf16_bits(o * gate);
  }
}

// ============================================================================================
// SIDECAR GPU (sidecar GPU, sm_75+) KERNELS — 16-TOKEN HEAD-MAJOR TILED KV
// ============================================================================================

// Rotate M newly decoded K & V rows into exact rotated FP16 in Sink (< 64) or Recent Ring (>= 64).
// Sealing into 16-token BMS tiles runs separately once each 16-token block is fully committed!
// Grid: (2 * M), Block: 256 (8 warps = 8 KV heads).
__global__ void sidecar_append_kv_kernel(const float* __restrict__ kv_new, int p0, int M, __half* __restrict__ k_sink,
                                         __half* __restrict__ v_sink, __half* __restrict__ k_ring,
                                         __half* __restrict__ v_ring) {
  const int kv = blockIdx.x / M;
  const int m = blockIdx.x % M;
  const int g = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = p0 + m;

  const float4 x = reinterpret_cast<const float4*>(kv_new + (std::size_t(kv * M + m) * KV_DIM + g * D))[lane];
  float v[4] = {x.x, x.y, x.z, x.w};
  tq4::fwht128_warp32_fwd(v, lane);

  __half* dst_row = (row < kSinkToks)
                        ? ((kv ? v_sink : k_sink) + (std::size_t(g) * kSinkToks + row) * D)
                        : ((kv ? v_ring : k_ring) + (std::size_t(g) * kRecentToks + (row & kRecentMask)) * D);
  __half2* dst2 = reinterpret_cast<__half2*>(dst_row) + lane * 2;
  dst2[0] = __floats2half2_rn(v[0], v[1]);
  dst2[1] = __floats2half2_rn(v[2], v[3]);
}

// Seal `n_tiles` completed 16-token blocks starting at `tile0` with 16-token INT4 Block Mean Subtraction (BMS)
// + TQ4 (anchor visits) or closed-loop LD2 + BMS (delta visits).
//   FROM_RING == true:  reads rotated FP16 rows from k_ring/v_ring (indexed by row & 63).
//   FROM_RING == false: reads rotated FP16 rows from chunk_k_rot/chunk_v_rot (at offset row - pos0).
// Grid: (2 * n_tiles, HKV), Block: 256 (8 warps; warp w owns 2 tokens: sub0 = 2*w, sub1 = 2*w + 1).
template <bool IS_LD2, bool FROM_RING>
__global__ void sidecar_seal_tiles_kernel(const __half* __restrict__ src_k, const __half* __restrict__ src_v, int pos0,
                                          int tile0, int n_tiles, int num_tiles, std::uint8_t* __restrict__ k_cache,
                                          std::uint8_t* __restrict__ v_cache,
                                          const std::uint8_t* __restrict__ k_anchor,
                                          const std::uint8_t* __restrict__ v_anchor) {
  __shared__ float sm[8][D];  // 4 KiB staging for 16-token per-channel block mean reduction

  const int kv = blockIdx.x / n_tiles;
  const int tile = tile0 + (blockIdx.x % n_tiles);
  const int g = blockIdx.y;
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub0 = w * 2;
  const int sub1 = sub0 + 1;
  const int row0 = (tile << 4) + sub0;
  const int row1 = (tile << 4) + sub1;

  const __half* src_base = kv ? src_v : src_k;
  auto load_row4 = [&](int row, float (&v)[4]) {
    const __half* rp = FROM_RING
                           ? (src_base + (std::size_t(g) * kRecentToks + (row & kRecentMask)) * D)
                           : (src_base + (std::size_t(row - pos0) * KV_DIM + g * D));
    const uint2 u = reinterpret_cast<const uint2*>(rp)[lane];
    const float2 f0 = half2_bits_to_float2(u.x);
    const float2 f1 = half2_bits_to_float2(u.y);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
  };

  float v0[4], v1[4];
  load_row4(row0, v0);
  load_row4(row1, v1);

  std::uint8_t* dst_base = kv ? v_cache : k_cache;

  if constexpr (!IS_LD2) {
    // 1. Compute exact FP32 16-token block mean across 8 warps
#pragma unroll
    for (int e = 0; e < 4; ++e) sm[w][lane * 4 + e] = v0[e] + v1[e];
    __syncthreads();

    std::uint8_t* dtile = dst_base + (std::size_t(g) * num_tiles + tile) * kTq4TileBytes;
    if (w == 0) {
      float mu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ww = 0; ww < 8; ++ww) {
#pragma unroll
        for (int e = 0; e < 4; ++e) mu[e] += sm[ww][lane * 4 + e];
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) mu[e] *= (1.f / 16.f);
      bms::quant_store_mean_warp32(mu, lane, dtile + kTq4TileMeanOff,
                                   reinterpret_cast<__half*>(dtile + kTq4TileMeanOff + bms::kMeanScaleOff));
      if (lane < 7) reinterpret_cast<std::uint16_t*>(dtile + kTq4TileMeanOff + 66)[lane] = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) sm[0][lane * 4 + e] = mu[e];
    }
    __syncthreads();

    // 2. Subtract quantized block mean (closed-loop) & quantize 16 residuals with 4-bit TQ4
    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      mu_hat[e] = sm[0][lane * 4 + e];
      v0[e] -= mu_hat[e];
      v1[e] -= mu_hat[e];
    }
    bms::tq4_quant_store_residual_warp32(v0, lane, dtile + sub0 * tq4::kHeadCodeBytes,
                                         reinterpret_cast<__half*>(dtile + kTq4TileCodes) + sub0);
    bms::tq4_quant_store_residual_warp32(v1, lane, dtile + sub1 * tq4::kHeadCodeBytes,
                                         reinterpret_cast<__half*>(dtile + kTq4TileCodes) + sub1);
  } else {
    // Closed-loop LD2 + BMS over BMS-reconstructed TQ4 anchor!
    const std::uint8_t* atile = (kv ? v_anchor : k_anchor) + (std::size_t(g) * num_tiles + tile) * kTq4TileBytes;
    std::uint8_t* dtile = dst_base + (std::size_t(g) * num_tiles + tile) * kLd2TileBytes;
    const float lut = tq4::load_lut(lane);

    // Reconstruct anchor block mean
    const std::uint16_t a_mu_packed = reinterpret_cast<const std::uint16_t*>(atile + kTq4TileMeanOff)[lane];
    const float a_m =
        half_bits_to_float(__ldg(reinterpret_cast<const std::uint16_t*>(atile + kTq4TileMeanOff + bms::kMeanScaleOff)));
    float a_mu[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) a_mu[e] = bms::decode_mean_nibble((a_mu_packed >> (4 * e)) & 0xfu, a_m);

    auto compute_alpha_res = [&](int sub, const float (&v)[4], __half& h_alpha, float (&r)[4]) {
      const float s0 = half_bits_to_float(__ldg(reinterpret_cast<const std::uint16_t*>(atile + kTq4TileCodes) + sub));
      const std::uint16_t a_packed = reinterpret_cast<const std::uint16_t*>(atile + sub * tq4::kHeadCodeBytes)[lane];
      float a[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) a[e] = fmaf(s0, tq4::centroid(lut, (a_packed >> (4 * e)) & 0xfu), a_mu[e]);
      const float dot = wsum(v[0] * a[0] + v[1] * a[1] + v[2] * a[2] + v[3] * a[3]);
      const float na = wsum(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
      const float alpha_raw = na > 1e-12f ? fminf(4.f, fmaxf(-4.f, dot / na)) : 0.f;
      h_alpha = __float2half_rn(alpha_raw);
      const float af = __half2float(h_alpha);
#pragma unroll
      for (int e = 0; e < 4; ++e) r[e] = v[e] - af * a[e];
    };

    __half h_alpha0{}, h_alpha1{};
    float r0[4], r1[4];
    compute_alpha_res(sub0, v0, h_alpha0, r0);
    compute_alpha_res(sub1, v1, h_alpha1, r1);

    // Compute 16-token block mean of anchor-subtracted residuals across 8 warps
#pragma unroll
    for (int e = 0; e < 4; ++e) sm[w][lane * 4 + e] = r0[e] + r1[e];
    __syncthreads();

    if (w == 0) {
      float dmu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ww = 0; ww < 8; ++ww) {
#pragma unroll
        for (int e = 0; e < 4; ++e) dmu[e] += sm[ww][lane * 4 + e];
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) dmu[e] *= (1.f / 16.f);
      bms::quant_store_mean_warp32(dmu, lane, dtile + kLd2TileMeanOff,
                                   reinterpret_cast<__half*>(dtile + kLd2TileMeanOff + bms::kMeanScaleOff));
      if (lane < 7) reinterpret_cast<std::uint16_t*>(dtile + kLd2TileMeanOff + 66)[lane] = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) sm[0][lane * 4 + e] = dmu[e];
    }
    __syncthreads();

    auto quant_store_ld2 = [&](int sub, __half h_alpha, float (&r)[4]) {
      float sr = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        r[e] -= sm[0][lane * 4 + e];
        sr += r[e] * r[e];
      }
      sr = wsum(sr);
      const __half h_sc = __float2half_rn(sqrtf(sr * (1.f / float(D))));
      const float sc = __half2float(h_sc);
      const float inv_sc = sc > 0.f ? __fdividef(1.f, sc) : 0.f;
      std::uint32_t c[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) c[e] = ld2::quant_code(r[e] * inv_sc);
      (dtile + sub * ld2::kHeadCodeBytes)[lane] =
          static_cast<std::uint8_t>(c[0] | (c[1] << 2) | (c[2] << 4) | (c[3] << 6));
      if (lane == 0) reinterpret_cast<__half2*>(dtile + kLd2TileCodes)[sub] = __halves2half2(h_alpha, h_sc);
    };

    quant_store_ld2(sub0, h_alpha0, r0);
    quant_store_ld2(sub1, h_alpha1, r1);
  }
}

// Split-K Decode FlashAttention over 3-region 16-token head-major tiled KV:
//   [0, kSinkToks): exact rotated FP16 sink
//   [kSinkToks, sealed_tile_end * 16): 16-token INT4 BMS + TQ4/LD2 sealed tiles
//   [sealed_tile_end * 16, L): exact rotated FP16 recent ring
// Grid: (num_splits, HKV=8, (M + M_SLICE - 1) / M_SLICE), Block: 256 (16 half-warps = 1 full 16-token tile!).
template <bool IS_LD2, int M_SLICE>
__global__ void __launch_bounds__(256, M_SLICE <= 2 ? 2 : 1)
sidecar_decode_attn_kernel(const float* __restrict__ q_rot, const float* __restrict__ rel,
                           const float* __restrict__ rel_proj, const std::uint8_t* __restrict__ k_cache,
                           const std::uint8_t* __restrict__ v_cache, const std::uint8_t* __restrict__ k_anchor,
                           const std::uint8_t* __restrict__ v_anchor, const __half* __restrict__ k_sink,
                           const __half* __restrict__ v_sink, const __half* __restrict__ k_ring,
                           const __half* __restrict__ v_ring, int sealed_tile_end, int p0, int M, int num_tiles,
                           int num_splits, float* __restrict__ part) {
  constexpr int R_MAX = M_SLICE * GQA;
  const int split = blockIdx.x;
  const int g = blockIdx.y;
  const int m0 = blockIdx.z * M_SLICE;
  const int m_cnt = min(M_SLICE, M - m0);
  const int L = p0 + M;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hw = tid >> 4;  // 0..15 (token index inside 16-token tile!)
  const int c = lane & 15;  // 0..15 (8 dims per thread)

  __shared__ float s_q[R_MAX][D];
  __shared__ float s_rel[R_MAX][DREL];
  __shared__ float s_red_o[8][D];
  __shared__ float2 s_red_ml[8];

  for (int idx = tid; idx < m_cnt * GQA * D; idx += 256) {
    const int r = idx / D;
    const int d = idx - r * D;
    const int m = m0 + r / GQA;
    const int h = g * GQA + r % GQA;
    s_q[r][d] = q_rot[(std::size_t(m) * HQ + h) * D + d] * QSCALE;
  }
  for (int idx = tid; idx < m_cnt * GQA * DREL; idx += 256) {
    const int r = idx / DREL;
    const int d = idx - r * DREL;
    const int m = m0 + r / GQA;
    const int h = g * GQA + r % GQA;
    s_rel[r][d] = rel[(std::size_t(m) * HQ + h) * DREL + d];
  }
  __syncthreads();

  float qv[R_MAX][8];
  float relv[R_MAX];
  float mrun[R_MAX], lrun[R_MAX], acc[R_MAX][8];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    mrun[r] = NEG_INIT;
    lrun[r] = 0.f;
    relv[r] = (r < m_cnt * GQA) ? s_rel[r][c] : 0.f;
    const float4 a0 =
        (r < m_cnt * GQA) ? reinterpret_cast<const float4*>(&s_q[r][c * 8])[0] : make_float4(0, 0, 0, 0);
    const float4 a1 =
        (r < m_cnt * GQA) ? reinterpret_cast<const float4*>(&s_q[r][c * 8 + 4])[0] : make_float4(0, 0, 0, 0);
    qv[r][0] = a0.x; qv[r][1] = a0.y; qv[r][2] = a0.z; qv[r][3] = a0.w;
    qv[r][4] = a1.x; qv[r][5] = a1.y; qv[r][6] = a1.z; qv[r][7] = a1.w;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[r][e] = 0.f;
  }

  const float tq4_lut = tq4::load_lut(lane);
  const int active_tiles = (L + kTileToks - 1) / kTileToks;
  const int tiles_per_split = (active_tiles + num_splits - 1) / num_splits;
  const int t_begin = split * tiles_per_split;
  const int t_end = min(active_tiles, t_begin + tiles_per_split);

  const std::uint8_t* k_anc_head = (IS_LD2 ? k_anchor : k_cache) + std::size_t(g) * num_tiles * kTq4TileBytes;
  const std::uint8_t* v_anc_head = (IS_LD2 ? v_anchor : v_cache) + std::size_t(g) * num_tiles * kTq4TileBytes;
  const std::uint8_t* k_ld2_head = IS_LD2 ? (k_cache + std::size_t(g) * num_tiles * kLd2TileBytes) : nullptr;
  const std::uint8_t* v_ld2_head = IS_LD2 ? (v_cache + std::size_t(g) * num_tiles * kLd2TileBytes) : nullptr;
  const __half* k_sink_head = k_sink + std::size_t(g) * kSinkToks * D;
  const __half* v_sink_head = v_sink + std::size_t(g) * kSinkToks * D;
  const __half* k_ring_head = k_ring + std::size_t(g) * kRecentToks * D;
  const __half* v_ring_head = v_ring + std::size_t(g) * kRecentToks * D;

  struct RawKey {
    int j;
    bool valid;
    bool is_fp16;
    uint4 fk, fv;
    std::uint32_t ak, av;
    std::uint16_t ask, asv;
    std::uint32_t amk, amv;
    std::uint16_t amsk, amsv;
    std::uint16_t dk, dv;
    std::uint32_t mk, mv;
    std::uint32_t dmk, dmv;
    std::uint16_t dmsk, dmsv;
  };

  // Every thread reads 100% contiguous memory inside the 16-token tile:
  //   - Sink (< 64) or Recent Ring (>= sealed_tile_end): 16 B uint4 exact rotated FP16!
  //   - Sealed Middle: contiguous codes + shared 32 B scales + broadcast 64 B INT4 BMS mean!
  auto fetch_tile = [&](int tile) -> RawKey {
    RawKey rk{};
    rk.j = (tile << 4) + hw;
    rk.valid = (rk.j < L);
    if (tile < kSinkTiles || tile >= sealed_tile_end) {
      rk.is_fp16 = true;
      if (rk.valid) {
        const __half* kp = (tile < kSinkTiles) ? (k_sink_head + std::size_t(rk.j) * D)
                                               : (k_ring_head + std::size_t(rk.j & kRecentMask) * D);
        const __half* vp = (tile < kSinkTiles) ? (v_sink_head + std::size_t(rk.j) * D)
                                               : (v_ring_head + std::size_t(rk.j & kRecentMask) * D);
        rk.fk = __ldg(reinterpret_cast<const uint4*>(kp) + c);
        rk.fv = __ldg(reinterpret_cast<const uint4*>(vp) + c);
      }
      return rk;
    }
    rk.is_fp16 = false;
    const std::uint8_t* kat = k_anc_head + std::size_t(tile) * kTq4TileBytes;
    const std::uint8_t* vat = v_anc_head + std::size_t(tile) * kTq4TileBytes;
    rk.ak = __ldg(reinterpret_cast<const std::uint32_t*>(kat) + tid);
    rk.ask = __ldg(reinterpret_cast<const std::uint16_t*>(kat + kTq4TileCodes) + hw);
    rk.amk = __ldg(reinterpret_cast<const std::uint32_t*>(kat + kTq4TileMeanOff) + c);
    rk.amsk = __ldg(reinterpret_cast<const std::uint16_t*>(kat + kTq4TileMeanOff + bms::kMeanScaleOff));
    rk.av = __ldg(reinterpret_cast<const std::uint32_t*>(vat) + tid);
    rk.asv = __ldg(reinterpret_cast<const std::uint16_t*>(vat + kTq4TileCodes) + hw);
    rk.amv = __ldg(reinterpret_cast<const std::uint32_t*>(vat + kTq4TileMeanOff) + c);
    rk.amsv = __ldg(reinterpret_cast<const std::uint16_t*>(vat + kTq4TileMeanOff + bms::kMeanScaleOff));
    if constexpr (IS_LD2) {
      const std::uint8_t* kdt = k_ld2_head + std::size_t(tile) * kLd2TileBytes;
      const std::uint8_t* vdt = v_ld2_head + std::size_t(tile) * kLd2TileBytes;
      rk.dk = __ldg(reinterpret_cast<const std::uint16_t*>(kdt) + tid);
      rk.mk = __ldg(reinterpret_cast<const std::uint32_t*>(kdt + kLd2TileCodes) + hw);
      rk.dmk = __ldg(reinterpret_cast<const std::uint32_t*>(kdt + kLd2TileMeanOff) + c);
      rk.dmsk = __ldg(reinterpret_cast<const std::uint16_t*>(kdt + kLd2TileMeanOff + bms::kMeanScaleOff));
      rk.dv = __ldg(reinterpret_cast<const std::uint16_t*>(vdt) + tid);
      rk.mv = __ldg(reinterpret_cast<const std::uint32_t*>(vdt + kLd2TileCodes) + hw);
      rk.dmv = __ldg(reinterpret_cast<const std::uint32_t*>(vdt + kLd2TileMeanOff) + c);
      rk.dmsv = __ldg(reinterpret_cast<const std::uint16_t*>(vdt + kLd2TileMeanOff + bms::kMeanScaleOff));
    }
    return rk;
  };

  auto unpack_fp16x8 = [](uint4 u, float (&f)[8]) {
    const float2 p0 = half2_bits_to_float2(u.x);
    const float2 p1 = half2_bits_to_float2(u.y);
    const float2 p2 = half2_bits_to_float2(u.z);
    const float2 p3 = half2_bits_to_float2(u.w);
    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
  };

  auto consume_tile = [&](const RawKey& rk) {
    float kf[8];
    if (rk.is_fp16) {
      unpack_fp16x8(rk.fk, kf);
    } else if constexpr (IS_LD2) {
      const float2 km = half2_bits_to_float2(rk.mk);
      bms::unpack8_ld2_bms_f32(rk.ak, half_bits_to_float(rk.ask), rk.amk, half_bits_to_float(rk.amsk), rk.dk, km.x,
                               km.y, rk.dmk, half_bits_to_float(rk.dmsk), tq4_lut, kf);
    } else {
      bms::unpack8_tq4_bms_f32(rk.ak, half_bits_to_float(rk.ask), rk.amk, half_bits_to_float(rk.amsk), tq4_lut, kf);
    }

    float sc[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) dot = fmaf(qv[r][e], kf[e], dot);
      sc[r] = hsum16(dot);
    }

#pragma unroll
    for (int ms = 0; ms < M_SLICE; ++ms) {
      const int dist = (p0 + m0 + ms) - rk.j;
      const bool ok = rk.valid && (ms < m_cnt) && (dist >= 0);
      const bool need_rel = ok && (dist < EXT);
      if (__any_sync(0xffffffffu, need_rel)) {
        const float rp = need_rel ? __ldg(rel_proj + c * EXT + dist) : 0.f;
#pragma unroll
        for (int i = 0; i < GQA; ++i) {
          const float bias = hsum16(relv[ms * GQA + i] * rp);
          if (need_rel) sc[ms * GQA + i] = fmaf(bf16r_soft(bias), LOG2E, sc[ms * GQA + i]);
        }
      }
#pragma unroll
      for (int i = 0; i < GQA; ++i) {
        if (!ok) sc[ms * GQA + i] = -INFINITY;
      }
    }

    float vf[8];
    if (rk.is_fp16) {
      unpack_fp16x8(rk.fv, vf);
    } else if constexpr (IS_LD2) {
      const float2 vm = rk.valid ? half2_bits_to_float2(rk.mv) : make_float2(0.f, 0.f);
      const float asv = rk.valid ? half_bits_to_float(rk.asv) : 0.f;
      const float amsv = rk.valid ? half_bits_to_float(rk.amsv) : 0.f;
      const float dmsv = rk.valid ? half_bits_to_float(rk.dmsv) : 0.f;
      bms::unpack8_ld2_bms_f32(rk.valid ? rk.av : 0u, asv, rk.valid ? rk.amv : 0u, amsv,
                               rk.valid ? rk.dv : std::uint16_t(0), vm.x, vm.y, rk.valid ? rk.dmv : 0u, dmsv, tq4_lut,
                               vf);
    } else {
      const float asv = rk.valid ? half_bits_to_float(rk.asv) : 0.f;
      const float amsv = rk.valid ? half_bits_to_float(rk.amsv) : 0.f;
      bms::unpack8_tq4_bms_f32(rk.valid ? rk.av : 0u, asv, rk.valid ? rk.amv : 0u, amsv, tq4_lut, vf);
    }

#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      const float mx = fmaxf(mrun[r], sc[r]);
      const float alpha = exp2f(mrun[r] - mx);
      const float p = exp2f(sc[r] - mx);
      mrun[r] = mx;
      lrun[r] = lrun[r] * alpha + p;
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[r][e] = fmaf(p, vf[e], acc[r][e] * alpha);
    }
  };

  if (t_begin < t_end) {
    RawKey cur = fetch_tile(t_begin);
    for (int tile = t_begin; tile < t_end; ++tile) {
      RawKey nxt;
      if (tile + 1 < t_end) nxt = fetch_tile(tile + 1);
      consume_tile(cur);
      if (tile + 1 < t_end) cur = nxt;
    }
  }

  // Block reduction across 16 half-warps
  constexpr int PSTR = D + 4;  // 132 floats = 528 B (16-byte aligned for float4 loads)
  for (int r = 0; r < m_cnt * GQA; ++r) {
    const float mo = __shfl_xor_sync(0xffffffffu, mrun[r], 16);
    const float lo = __shfl_xor_sync(0xffffffffu, lrun[r], 16);
    const float mx = fmaxf(mrun[r], mo);
    const float f1 = exp2f(mrun[r] - mx);
    const float f2 = exp2f(mo - mx);
    const float l_merged = lrun[r] * f1 + lo * f2;
    float o_merged[8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
      o_merged[e] = acc[r][e] * f1 + __shfl_xor_sync(0xffffffffu, acc[r][e], 16) * f2;

    if ((lane >> 4) == 0) {
      reinterpret_cast<float4*>(&s_red_o[warp][c * 8])[0] =
          make_float4(o_merged[0], o_merged[1], o_merged[2], o_merged[3]);
      reinterpret_cast<float4*>(&s_red_o[warp][c * 8 + 4])[0] =
          make_float4(o_merged[4], o_merged[5], o_merged[6], o_merged[7]);
      if (c == 0) s_red_ml[warp] = make_float2(mx, l_merged);
    }
    __syncthreads();

    if (tid < D) {
      float bmx = NEG_INIT;
#pragma unroll
      for (int w = 0; w < 8; ++w) bmx = fmaxf(bmx, s_red_ml[w].x);
      float bl = 0.f;
      float bo = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float fw = exp2f(s_red_ml[w].x - bmx);
        bl += s_red_ml[w].y * fw;
        bo += s_red_o[w][tid] * fw;
      }
      const int m = m0 + r / GQA;
      const int h = g * GQA + r % GQA;
      float* dst = part + (std::size_t(split) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
      dst[tid] = bo;
      if (tid == 0) {
        dst[D] = bmx;
        dst[D + 1] = bl;
      }
    }
    __syncthreads();
  }
}

// Shared 3-region tile decoder for Turing/Ada Tensor Core kernels (both M=2..8 decode & prefill):
// Decodes 32 rotated FP16 rows (2 x 16-token tiles) into s_KV[32][KV_STRIDE].
// Each thread owns (k_idx = tid >> 2, c4 = tid & 3) -> 32 dims (4 x uint4 = 64 bytes of __half).
// Warps 0..1 process tile_off=0 and warps 2..3 process tile_off=1 -> 100% warp-uniform region branching!
template <bool IS_LD2>
__device__ __forceinline__ void decode_kv32_to_smem(__half* dst_row_c4, int tile, int sub, int c4, int sealed_tile_end,
                                                    const std::uint8_t* anc_head, const std::uint8_t* ld2_head,
                                                    const __half* sink_head, const __half* ring_head, float tq4_lut) {
  if (tile < kSinkTiles) {
    const int row = (tile << 4) + sub;
    const uint4* src = reinterpret_cast<const uint4*>(sink_head + std::size_t(row) * D + c4 * 32);
    uint4* dst = reinterpret_cast<uint4*>(dst_row_c4);
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
  } else if (tile >= sealed_tile_end) {
    const int row = (tile << 4) + sub;
    const uint4* src = reinterpret_cast<const uint4*>(ring_head + std::size_t(row & kRecentMask) * D + c4 * 32);
    uint4* dst = reinterpret_cast<uint4*>(dst_row_c4);
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
  } else {
    const std::uint8_t* atile = anc_head + std::size_t(tile) * kTq4TileBytes;
    const uint4 ac = *reinterpret_cast<const uint4*>(atile + sub * tq4::kHeadCodeBytes + c4 * 16);
    const float sc0 = half_bits_to_float(__ldg(reinterpret_cast<const std::uint16_t*>(atile + kTq4TileCodes) + sub));
    const uint4 amc = *reinterpret_cast<const uint4*>(atile + kTq4TileMeanOff + c4 * 16);
    const float am0 =
        half_bits_to_float(__ldg(reinterpret_cast<const std::uint16_t*>(atile + kTq4TileMeanOff + bms::kMeanScaleOff)));
    const std::uint32_t aw[4] = {ac.x, ac.y, ac.z, ac.w};
    const std::uint32_t amw[4] = {amc.x, amc.y, amc.z, amc.w};
    if constexpr (IS_LD2) {
      const std::uint8_t* dtile = ld2_head + std::size_t(tile) * kLd2TileBytes;
      const uint2 dc = *reinterpret_cast<const uint2*>(dtile + sub * ld2::kHeadCodeBytes + c4 * 8);
      const float2 dm =
          half2_bits_to_float2(__ldg(reinterpret_cast<const std::uint32_t*>(dtile + kLd2TileCodes) + sub));
      const uint4 dmc = *reinterpret_cast<const uint4*>(dtile + kLd2TileMeanOff + c4 * 16);
      const float dm0 = half_bits_to_float(
          __ldg(reinterpret_cast<const std::uint16_t*>(dtile + kLd2TileMeanOff + bms::kMeanScaleOff)));
      const std::uint16_t dw[4] = {std::uint16_t(dc.x & 0xffffu), std::uint16_t(dc.x >> 16),
                                   std::uint16_t(dc.y & 0xffffu), std::uint16_t(dc.y >> 16)};
      const std::uint32_t dmw[4] = {dmc.x, dmc.y, dmc.z, dmc.w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
        reinterpret_cast<uint4*>(dst_row_c4)[q] =
            bms::unpack8_ld2_bms_half(aw[q], sc0, amw[q], am0, dw[q], dm.x, dm.y, dmw[q], dm0, tq4_lut);
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        reinterpret_cast<uint4*>(dst_row_c4)[q] = bms::unpack8_tq4_bms_half(aw[q], sc0, amw[q], am0, tq4_lut);
    }
  }
}

// Turing/Ada Tensor Core Split-K Decode FlashAttention for M = 2..8 (speculative verify widths!).
// Reuses the exact register-resident mma.sync.aligned.m16n8k8 pipeline from prefill so M = 2, 4, 8
// scan the 16-token tiled KV cache ONCE per split (~3.5x faster than scalar FMA at M=4!).
// Grid: (num_splits, HKV=8), Block: 128 threads (4 warps).
//   TWO_ROW_GROUPS == false (M = 2..5, <= 15 rows): all 4 warps share rows 0..15, each owns 8 of 32 keys.
//   TWO_ROW_GROUPS == true  (M = 6..8, 18..24 rows): warps 0..1 own rows 0..15, warps 2..3 own rows 16..23 (16 keys/warp).
template <bool IS_LD2, bool TWO_ROW_GROUPS>
__global__ void __launch_bounds__(128, 3)
sidecar_decode_attn_tc_kernel(const float* __restrict__ q_rot, const float* __restrict__ rel,
                              const float* __restrict__ rel_proj, const std::uint8_t* __restrict__ k_cache,
                              const std::uint8_t* __restrict__ v_cache, const std::uint8_t* __restrict__ k_anchor,
                              const std::uint8_t* __restrict__ v_anchor, const __half* __restrict__ k_sink,
                              const __half* __restrict__ v_sink, const __half* __restrict__ k_ring,
                              const __half* __restrict__ v_ring, int sealed_tile_end, int p0, int M, int num_tiles,
                              int num_splits, std::uint64_t tree_depths, std::uint64_t tree_masks,
                              float* __restrict__ part) {
  constexpr int BK = 32;
  constexpr int KV_STRIDE = 136;
  constexpr int N_NT = TWO_ROW_GROUPS ? 2 : 1;  // 8-key tiles per warp (2=16 keys or 1=8 keys)
  constexpr int W_PER_RG = TWO_ROW_GROUPS ? 2 : 4;

  __shared__ __align__(16) __half s_KV[BK][KV_STRIDE];  // 8,704 B
  __shared__ __align__(16) float s_rel[32][DREL];       // 2,048 B
  __shared__ __align__(16) float2 s_rml[4][2];          // 64 B for warp reduction

  const int split = blockIdx.x;
  const int g = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lg = lane >> 2;  // 0..7
  const int lt = lane & 3;   // 0..3
  const int L = p0 + M;
  const int rows = M * GQA;

  // Load rel[m, h, 0..15] for this KV head's rows into s_rel[0..rows-1]
  for (int idx = tid; idx < rows * DREL; idx += 128) {
    const int r = idx / DREL;
    const int d = idx - r * DREL;
    const int m = r / GQA;
    const int h = g * GQA + r % GQA;
    s_rel[r][d] = rel[(std::size_t(m) * HQ + h) * DREL + d];
  }
  __syncthreads();

  const int rg = TWO_ROW_GROUPS ? (warp >> 1) : 0;      // row group 0 (rows 0..15) or 1 (rows 16..31)
  const int kw = TWO_ROW_GROUPS ? (warp & 1) : warp;    // key sub-warp inside row group
  const int r0 = rg * 16 + lg;
  const int r1 = r0 + 8;
  const int m0_r = min(r0, rows - 1) / GQA, h0_r = g * GQA + min(r0, rows - 1) % GQA;
  const int m1_r = min(r1, rows - 1) / GQA, h1_r = g * GQA + min(r1, rows - 1) % GQA;
  const bool use_tree = (tree_masks != 0ull);
  const int qpos0 = p0 + (use_tree ? int((tree_depths >> (8 * m0_r)) & 0xffu) : m0_r);
  const int qpos1 = p0 + (use_tree ? int((tree_depths >> (8 * m1_r)) & 0xffu) : m1_r);
  const std::uint32_t mask0 = use_tree ? std::uint32_t((tree_masks >> (8 * m0_r)) & 0xffu) : 0xffu;
  const std::uint32_t mask1 = use_tree ? std::uint32_t((tree_masks >> (8 * m1_r)) & 0xffu) : 0xffu;

  // Load Q_rot (FP32 -> FP16) into MMA A-fragments q_reg[16][2]
  std::uint32_t q_reg[D / 8][2];
  const float* qp0 = q_rot + (std::size_t(m0_r) * HQ + h0_r) * D;
  const float* qp1 = q_rot + (std::size_t(m1_r) * HQ + h1_r) * D;
#pragma unroll
  for (int ks = 0; ks < D / 8; ++ks) {
    const int d0 = ks * 8 + lt * 2;
    q_reg[ks][0] = pack_half2(qp0[d0], qp0[d0 + 1]);
    q_reg[ks][1] = pack_half2(qp1[d0], qp1[d0 + 1]);
  }

  float o_reg[D / 8][4];
#pragma unroll
  for (int dd = 0; dd < D / 8; ++dd) o_reg[dd][0] = o_reg[dd][1] = o_reg[dd][2] = o_reg[dd][3] = 0.f;
  float m_row0 = NEG_INIT, m_row1 = NEG_INIT;
  float l_row0 = 0.f, l_row1 = 0.f;

  const float tq4_lut = tq4::load_lut(lane);
  const std::uint8_t* k_anc_head = (IS_LD2 ? k_anchor : k_cache) + std::size_t(g) * num_tiles * kTq4TileBytes;
  const std::uint8_t* v_anc_head = (IS_LD2 ? v_anchor : v_cache) + std::size_t(g) * num_tiles * kTq4TileBytes;
  const std::uint8_t* k_ld2_head = IS_LD2 ? (k_cache + std::size_t(g) * num_tiles * kLd2TileBytes) : nullptr;
  const std::uint8_t* v_ld2_head = IS_LD2 ? (v_cache + std::size_t(g) * num_tiles * kLd2TileBytes) : nullptr;
  const __half* k_sink_head = k_sink + std::size_t(g) * kSinkToks * D;
  const __half* v_sink_head = v_sink + std::size_t(g) * kSinkToks * D;
  const __half* k_ring_head = k_ring + std::size_t(g) * kRecentToks * D;
  const __half* v_ring_head = v_ring + std::size_t(g) * kRecentToks * D;

  // Split in pairs of 16-token tiles (32 keys per iteration)
  const int active_pairs = (L + BK - 1) / BK;
  const int pairs_per_split = (active_pairs + num_splits - 1) / num_splits;
  const int p_begin = split * pairs_per_split;
  const int p_end = min(active_pairs, p_begin + pairs_per_split);

  const int k_idx = tid >> 2;       // 0..31
  const int c4 = tid & 3;           // 0..3
  const int tile_off = k_idx >> 4;  // 0 or 1
  const int sub = k_idx & 15;       // 0..15

  for (int pair = p_begin; pair < p_end; ++pair) {
    const int j0 = pair * BK;
    const int tile = min(pair * 2 + tile_off, num_tiles - 1);

    // 1. Decode 32 keys of K (Sink / Recent Ring / Sealed BMS) into s_KV[32][136]
    decode_kv32_to_smem<IS_LD2>(&s_KV[k_idx][c4 * 32], tile, sub, c4, sealed_tile_end, k_anc_head, k_ld2_head,
                                k_sink_head, k_ring_head, tq4_lut);
    __syncthreads();

    // 2. S = Q * K^T for this sub-warp's 8 (or 16) keys
    float s_reg[N_NT][4];
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) s_reg[nt][0] = s_reg[nt][1] = s_reg[nt][2] = s_reg[nt][3] = 0.f;
    const int key_base = kw * N_NT * 8;
#pragma unroll
    for (int ks = 0; ks < D / 8; ++ks) {
#pragma unroll
      for (int nt = 0; nt < N_NT; ++nt) {
        const std::uint32_t kb =
            *reinterpret_cast<const std::uint32_t*>(&s_KV[key_base + nt * 8 + lg][ks * 8 + lt * 2]);
        mma_m16n8k8(s_reg[nt], q_reg[ks][0], q_reg[ks][1], kb);
      }
    }

    // 3. Softmax + causal mask + relative bias in registers
    const bool maybe_rel = ((p0 + M - 1) - j0) < (EXT + BK);
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
      const int jk0 = j0 + key_base + nt * 8 + lt * 2;
      const int jk1 = jk0 + 1;
      const int kp0 = (use_tree && jk0 >= p0 && jk0 < L) ? (p0 + int((tree_depths >> (8 * (jk0 - p0))) & 0xffu)) : jk0;
      const int kp1 = (use_tree && jk1 >= p0 && jk1 < L) ? (p0 + int((tree_depths >> (8 * (jk1 - p0))) & 0xffu)) : jk1;

      const int d00 = qpos0 - kp0, d01 = qpos0 - kp1;
      const bool ok00 = (r0 < rows) && (jk0 < L) && (d00 >= 0) &&
                        (!use_tree || jk0 < p0 || (((mask0 >> (jk0 - p0)) & 1u) != 0u));
      const bool ok01 = (r0 < rows) && (jk1 < L) && (d01 >= 0) &&
                        (!use_tree || jk1 < p0 || (((mask0 >> (jk1 - p0)) & 1u) != 0u));
      float v00 = ok00 ? s_reg[nt][0] * QSCALE : -INFINITY;
      float v01 = ok01 ? s_reg[nt][1] * QSCALE : -INFINITY;
      if (maybe_rel) {
        if (ok00 && d00 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[r0][k], __ldg(rel_proj + k * EXT + d00), b);
          v00 = fmaf(bf16r_soft(b), LOG2E, v00);
        }
        if (ok01 && d01 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[r0][k], __ldg(rel_proj + k * EXT + d01), b);
          v01 = fmaf(bf16r_soft(b), LOG2E, v01);
        }
      }
      s_reg[nt][0] = v00;
      s_reg[nt][1] = v01;
      mx0 = fmaxf(mx0, fmaxf(v00, v01));

      const int d10 = qpos1 - kp0, d11 = qpos1 - kp1;
      const bool ok10 = (r1 < rows) && (jk0 < L) && (d10 >= 0) &&
                        (!use_tree || jk0 < p0 || (((mask1 >> (jk0 - p0)) & 1u) != 0u));
      const bool ok11 = (r1 < rows) && (jk1 < L) && (d11 >= 0) &&
                        (!use_tree || jk1 < p0 || (((mask1 >> (jk1 - p0)) & 1u) != 0u));
      float v10 = ok10 ? s_reg[nt][2] * QSCALE : -INFINITY;
      float v11 = ok11 ? s_reg[nt][3] * QSCALE : -INFINITY;
      if (maybe_rel) {
        if (ok10 && d10 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[r1][k], __ldg(rel_proj + k * EXT + d10), b);
          v10 = fmaf(bf16r_soft(b), LOG2E, v10);
        }
        if (ok11 && d11 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[r1][k], __ldg(rel_proj + k * EXT + d11), b);
          v11 = fmaf(bf16r_soft(b), LOG2E, v11);
        }
      }
      s_reg[nt][2] = v10;
      s_reg[nt][3] = v11;
      mx1 = fmaxf(mx1, fmaxf(v10, v11));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float new_m0 = fmaxf(m_row0, mx0);
    const float new_m1 = fmaxf(m_row1, mx1);
    const float sc0 = exp2f(m_row0 - new_m0);
    const float sc1 = exp2f(m_row1 - new_m1);
#pragma unroll
    for (int dd = 0; dd < D / 8; ++dd) {
      o_reg[dd][0] *= sc0;
      o_reg[dd][1] *= sc0;
      o_reg[dd][2] *= sc1;
      o_reg[dd][3] *= sc1;
    }

    float sum0 = 0.f, sum1 = 0.f;
    std::uint32_t p_reg[N_NT][2];
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
      const float p00 = (s_reg[nt][0] > -INFINITY) ? exp2f(s_reg[nt][0] - new_m0) : 0.f;
      const float p01 = (s_reg[nt][1] > -INFINITY) ? exp2f(s_reg[nt][1] - new_m0) : 0.f;
      const float p10 = (s_reg[nt][2] > -INFINITY) ? exp2f(s_reg[nt][2] - new_m1) : 0.f;
      const float p11 = (s_reg[nt][3] > -INFINITY) ? exp2f(s_reg[nt][3] - new_m1) : 0.f;
      sum0 += p00 + p01;
      sum1 += p10 + p11;
      p_reg[nt][0] = pack_half2(p00, p01);
      p_reg[nt][1] = pack_half2(p10, p11);
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l_row0 = l_row0 * sc0 + sum0;
    l_row1 = l_row1 * sc1 + sum1;
    m_row0 = new_m0;
    m_row1 = new_m1;

    __syncthreads();

    // 4. Decode 32 keys of V (Sink / Recent Ring / Sealed BMS) into s_KV[32][136]
    decode_kv32_to_smem<IS_LD2>(&s_KV[k_idx][c4 * 32], tile, sub, c4, sealed_tile_end, v_anc_head, v_ld2_head,
                                v_sink_head, v_ring_head, tq4_lut);
    __syncthreads();

    // 5. O += P * V directly into o_reg[16][4]
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
      const int k0 = key_base + nt * 8 + lt * 2;
      const int k1 = k0 + 1;
#pragma unroll
      for (int dd = 0; dd < D / 8; ++dd) {
        const int col = dd * 8 + lg;
        const __half2 v2 = __halves2half2(s_KV[k0][col], s_KV[k1][col]);
        mma_m16n8k8(o_reg[dd], p_reg[nt][0], p_reg[nt][1], *reinterpret_cast<const std::uint32_t*>(&v2));
      }
    }
    __syncthreads();
  }

  // 6. Merge the W_PER_RG key sub-warps per row group using s_KV as staging (4 warps x 2 rows x 128 floats = 4 KiB)
  constexpr int PSTR = D + 4;
  float* s_ep = reinterpret_cast<float*>(&s_KV[0][0]);  // [4][2][128]
  for (int gr = 0; gr < 8; ++gr) {
    if (lg == gr) {
#pragma unroll
      for (int dd = 0; dd < D / 8; ++dd) {
        s_ep[(warp * 2 + 0) * D + dd * 8 + lt * 2 + 0] = o_reg[dd][0];
        s_ep[(warp * 2 + 0) * D + dd * 8 + lt * 2 + 1] = o_reg[dd][1];
        s_ep[(warp * 2 + 1) * D + dd * 8 + lt * 2 + 0] = o_reg[dd][2];
        s_ep[(warp * 2 + 1) * D + dd * 8 + lt * 2 + 1] = o_reg[dd][3];
      }
      if (lt == 0) {
        s_rml[warp][0] = make_float2(m_row0, l_row0);
        s_rml[warp][1] = make_float2(m_row1, l_row1);
      }
    }
    __syncthreads();

    // Reduce across sub-warps of each row group (tid = 0..127 covers all 128 dims!)
    constexpr int NUM_RG = TWO_ROW_GROUPS ? 2 : 1;
    for (int rgi = 0; rgi < NUM_RG; ++rgi) {
      const int w0 = rgi * W_PER_RG;
      for (int half_r = 0; half_r < 2; ++half_r) {
        const int r = rgi * 16 + half_r * 8 + gr;
        if (r >= rows) continue;
        float bmx = NEG_INIT;
#pragma unroll
        for (int k = 0; k < W_PER_RG; ++k) bmx = fmaxf(bmx, s_rml[w0 + k][half_r].x);
        float bl = 0.f;
        float bo = 0.f;
#pragma unroll
        for (int k = 0; k < W_PER_RG; ++k) {
          const float fw = exp2f(s_rml[w0 + k][half_r].x - bmx);
          bl += s_rml[w0 + k][half_r].y * fw;
          bo += s_ep[((w0 + k) * 2 + half_r) * D + tid] * fw;
        }
        const int m = r / GQA;
        const int h = g * GQA + r % GQA;
        float* dst = part + (std::size_t(split) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
        dst[tid] = bo;
        if (tid == 0) {
          dst[D] = bmx;
          dst[D + 1] = bl;
        }
      }
    }
    __syncthreads();
  }
}

// Merge split-K partials, fold attention sink, normalize, inverse-FWHT -> dev_out[m, h, d].
__global__ void sidecar_decode_reduce_kernel(const float* __restrict__ part, const float* __restrict__ sink, int M,
                                             int num_splits, float* __restrict__ out) {
  constexpr int PSTR = D + 4;
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;

  float mx = sink[m * HQ + h] * LOG2E;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float* p = part + (std::size_t(sp) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
    mx = fmaxf(mx, p[D]);
  }
  float l = exp2f(sink[m * HQ + h] * LOG2E - mx);
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int sp = 0; sp < num_splits; ++sp) {
    const float* p = part + (std::size_t(sp) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
    const float f = exp2f(p[D] - mx);
    l += p[D + 1] * f;
    const float4 a = reinterpret_cast<const float4*>(p)[lane];
    v[0] += a.x * f;
    v[1] += a.y * f;
    v[2] += a.z * f;
    v[3] += a.w * f;
  }
  const float inv_l = l > 0.f ? __fdividef(1.f, l) : 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) v[e] *= inv_l;

  tq4::fwht128_warp32_inv(v, lane);
  reinterpret_cast<float4*>(out + (std::size_t(m) * HQ + h) * D)[lane] = make_float4(v[0], v[1], v[2], v[3]);
}

// ---- Prefill kernels on sidecar GPU (sm_75+) ----

// Rotate T prefill K/V rows (BF16) via signed FWHT -> FP16 into `k_rot`/`v_rot` staging,
// and scatter Sink rows (< 64) and leading partial-tile rows (< lead_ring_end) into `k_sink`/`k_ring`.
// Trailing unsealed rows (>= tail_ring_start) are copied AFTER any leading partial tile is sealed so
// ring wrap-around (period 64) can never clobber an unsealed leading tile!
// Grid: (2 * T), Block: 256 (8 warps = 8 KV heads).
__global__ void sidecar_prefill_rot_kv_kernel(const std::uint16_t* __restrict__ k_bf16,
                                              const std::uint16_t* __restrict__ v_bf16, int pos0, int T,
                                              int lead_ring_end, __half* __restrict__ k_rot,
                                              __half* __restrict__ v_rot, __half* __restrict__ k_sink,
                                              __half* __restrict__ v_sink, __half* __restrict__ k_ring,
                                              __half* __restrict__ v_ring) {
  const int kv = blockIdx.x / T;
  const int t = blockIdx.x % T;
  const int g = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = pos0 + t;

  const std::uint16_t* src = (kv ? v_bf16 : k_bf16) + (std::size_t(t) * KV_DIM + g * D) + lane * 4;
  float v[4] = {bf16_bits_to_float(src[0]), bf16_bits_to_float(src[1]), bf16_bits_to_float(src[2]),
                bf16_bits_to_float(src[3])};
  tq4::fwht128_warp32_fwd(v, lane);

  const __half2 h0 = __floats2half2_rn(v[0], v[1]);
  const __half2 h1 = __floats2half2_rn(v[2], v[3]);

  __half2* rot_dst = reinterpret_cast<__half2*>((kv ? v_rot : k_rot) + (std::size_t(t) * KV_DIM + g * D)) + lane * 2;
  rot_dst[0] = h0;
  rot_dst[1] = h1;

  if (row < kSinkToks) {
    __half2* sink_dst = reinterpret_cast<__half2*>((kv ? v_sink : k_sink) + (std::size_t(g) * kSinkToks + row) * D) +
                        lane * 2;
    sink_dst[0] = h0;
    sink_dst[1] = h1;
  } else if (row < lead_ring_end) {
    __half2* ring_dst =
        reinterpret_cast<__half2*>((kv ? v_ring : k_ring) + (std::size_t(g) * kRecentToks + (row & kRecentMask)) * D) +
        lane * 2;
    ring_dst[0] = h0;
    ring_dst[1] = h1;
  }
}

// Copy the <= 15 trailing unsealed rotated-FP16 rows [tail_start, pos0 + T) from `k_rot`/`v_rot` into `k_ring`/`v_ring`.
// Grid: (2 * n_tail), Block: 256 (8 warps = 8 KV heads).
__global__ void sidecar_prefill_scatter_tail_kernel(const __half* __restrict__ k_rot, const __half* __restrict__ v_rot,
                                                    int pos0, int tail_start, int n_tail, __half* __restrict__ k_ring,
                                                    __half* __restrict__ v_ring) {
  const int kv = blockIdx.x / n_tail;
  const int i = blockIdx.x % n_tail;
  const int g = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = tail_start + i;
  const int t = row - pos0;

  const uint2 u = reinterpret_cast<const uint2*>((kv ? v_rot : k_rot) + (std::size_t(t) * KV_DIM + g * D))[lane];
  reinterpret_cast<uint2*>((kv ? v_ring : k_ring) + (std::size_t(g) * kRecentToks + (row & kRecentMask)) * D)[lane] = u;
}

__global__ void sidecar_prefill_rot_q_kernel(const std::uint16_t* __restrict__ q_bf16, int T,
                                             __half* __restrict__ q_rot_f16) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= T * HQ) return;
  const std::uint16_t* src = q_bf16 + std::size_t(row) * D + lane * 4;
  float v[4] = {bf16_bits_to_float(src[0]), bf16_bits_to_float(src[1]), bf16_bits_to_float(src[2]),
                bf16_bits_to_float(src[3])};
  tq4::fwht128_warp32_fwd(v, lane);
  __half2* dst = reinterpret_cast<__half2*>(q_rot_f16 + std::size_t(row) * D) + lane * 2;
  dst[0] = __floats2half2_rn(v[0], v[1]);
  dst[1] = __floats2half2_rn(v[2], v[3]);
}

// Register-resident FlashAttention-2 Prefill using native PTX mma.sync.aligned.m16n8k8 (sm_75+).
// Block: 128 threads (4 warps x 16 rows = BR=64 query rows), BK=32 keys/tile (2 consecutive 16-token tiles!).
// Q, S, P, O stay 100% in registers! Shared memory is ONLY 12.5 KiB -> 3-4x higher occupancy on Turing!
constexpr int PF_BR = 64;
constexpr int PF_BK = 32;
constexpr int PF_KV_STRIDE = 136;

template <bool IS_LD2>
__global__ void __launch_bounds__(128, 3)
sidecar_prefill_attn_kernel(const __half* __restrict__ q_rot, const std::uint16_t* __restrict__ rel16,
                            const float* __restrict__ rel_proj, const float* __restrict__ sink,
                            const std::uint8_t* __restrict__ k_cache, const std::uint8_t* __restrict__ v_cache,
                            const std::uint8_t* __restrict__ k_anchor, const std::uint8_t* __restrict__ v_anchor,
                            const __half* __restrict__ k_sink, const __half* __restrict__ v_sink,
                            const __half* __restrict__ k_ring, const __half* __restrict__ v_ring, int sealed_tile_end,
                            int pos0, int T, int num_tiles, std::uint16_t* __restrict__ out_bf16) {
  // Only 12.8 KiB static shared memory (zero cudaFuncSetAttribute needed, 3-4 blocks/SM on sm_75!)
  __shared__ __align__(16) __half s_KV[PF_BK][PF_KV_STRIDE];  // 8,704 B (K during QK^T, V during PV, epilogue staging)
  __shared__ __align__(16) float s_rel[PF_BR][DREL];          // 4,096 B

  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;    // 0..3
  const int lane = tid & 31;    // 0..31
  const int lg = lane >> 2;     // 0..7 (MMA row group)
  const int lt = lane & 3;      // 0..3 (MMA k/n pair)
  const int g = blockIdx.y;     // 0..7 (KV head)
  const int rows = GQA * T;
  const int R0 = blockIdx.x * PF_BR;
  const int L = pos0 + T;
  const int qmax = pos0 + min(R0 + PF_BR - 1, rows - 1) / GQA;

  // Load rel16 for this block's 64 rows into s_rel[64][16]
  for (int idx = tid; idx < PF_BR * DREL; idx += 128) {
    const int r = idx / DREL;
    const int d = idx - r * DREL;
    const int R = min(R0 + r, rows - 1);
    const int t = R / GQA;
    const int h = g * GQA + R % GQA;
    s_rel[r][d] = bf16_bits_to_float(rel16[(std::size_t(t) * HQ + h) * DREL + d]);
  }
  __syncthreads();

  // Load this thread's 2 rows of Q directly into registers: q_reg[16][2] (32 regs)
  const int row0_l = warp * 16 + lg;
  const int row1_l = row0_l + 8;
  const int R_0 = min(R0 + row0_l, rows - 1);
  const int R_1 = min(R0 + row1_l, rows - 1);
  const int qpos0 = pos0 + R_0 / GQA;
  const int qpos1 = pos0 + R_1 / GQA;
  const __half* qp0 = q_rot + (std::size_t(R_0 / GQA) * HQ + g * GQA + R_0 % GQA) * D;
  const __half* qp1 = q_rot + (std::size_t(R_1 / GQA) * HQ + g * GQA + R_1 % GQA) * D;

  std::uint32_t q_reg[D / 8][2];
#pragma unroll
  for (int ks = 0; ks < D / 8; ++ks) {
    q_reg[ks][0] = *reinterpret_cast<const std::uint32_t*>(qp0 + ks * 8 + lt * 2);
    q_reg[ks][1] = *reinterpret_cast<const std::uint32_t*>(qp1 + ks * 8 + lt * 2);
  }

  // Output accumulator O[16][4] (64 regs) + softmax state for 2 rows
  float o_reg[D / 8][4];
#pragma unroll
  for (int dd = 0; dd < D / 8; ++dd) o_reg[dd][0] = o_reg[dd][1] = o_reg[dd][2] = o_reg[dd][3] = 0.f;
  float m_row0 = NEG_INIT, m_row1 = NEG_INIT;
  float l_row0 = 0.f, l_row1 = 0.f;

  const float tq4_lut = tq4::load_lut(lane);
  const std::uint8_t* k_anc_head = (IS_LD2 ? k_anchor : k_cache) + std::size_t(g) * num_tiles * kTq4TileBytes;
  const std::uint8_t* v_anc_head = (IS_LD2 ? v_anchor : v_cache) + std::size_t(g) * num_tiles * kTq4TileBytes;
  const std::uint8_t* k_ld2_head = IS_LD2 ? (k_cache + std::size_t(g) * num_tiles * kLd2TileBytes) : nullptr;
  const std::uint8_t* v_ld2_head = IS_LD2 ? (v_cache + std::size_t(g) * num_tiles * kLd2TileBytes) : nullptr;
  const __half* k_sink_head = k_sink + std::size_t(g) * kSinkToks * D;
  const __half* v_sink_head = v_sink + std::size_t(g) * kSinkToks * D;
  const __half* k_ring_head = k_ring + std::size_t(g) * kRecentToks * D;
  const __half* v_ring_head = v_ring + std::size_t(g) * kRecentToks * D;

  const int j_limit = min(qmax + 1, L);
  const int k_idx = tid >> 2;  // 0..31 (key inside BK=32 tile)
  const int c4 = tid & 3;      // 0..3  (32 dims = 4 x 8 dims)
  const int tile_off = k_idx >> 4;  // 0 or 1 (which of the two 16-token tiles)
  const int sub = k_idx & 15;       // 0..15

  for (int j0 = 0; j0 < j_limit; j0 += PF_BK) {
    const int base_tile = j0 >> 4;
    const int tile = min(base_tile + tile_off, num_tiles - 1);

    // 1. Decode 32 keys of K (Sink / Recent Ring / Sealed BMS) into s_KV[32][136]
    decode_kv32_to_smem<IS_LD2>(&s_KV[k_idx][c4 * 32], tile, sub, c4, sealed_tile_end, k_anc_head, k_ld2_head,
                                k_sink_head, k_ring_head, tq4_lut);
    __syncthreads();

    // 2. S[16x32] = Q[16x128] * K^T[128x32] ENTIRELY IN REGISTERS (4 m16n8 tiles x 16 k-steps)
    float s_reg[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s_reg[nt][0] = s_reg[nt][1] = s_reg[nt][2] = s_reg[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < D / 8; ++ks) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const std::uint32_t kb = *reinterpret_cast<const std::uint32_t*>(&s_KV[nt * 8 + lg][ks * 8 + lt * 2]);
        mma_m16n8k8(s_reg[nt], q_reg[ks][0], q_reg[ks][1], kb);
      }
    }

    // 3. Online softmax + causal mask + relative bias ENTIRELY IN REGISTERS!
    const bool maybe_rel = (qmax - j0) < (EXT + PF_BK);
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int jk0 = j0 + nt * 8 + lt * 2;
      const int jk1 = jk0 + 1;
      // Row 0 (qpos0)
      const int d00 = qpos0 - jk0, d01 = qpos0 - jk1;
      const bool ok00 = (jk0 < L) && (d00 >= 0);
      const bool ok01 = (jk1 < L) && (d01 >= 0);
      float v00 = ok00 ? s_reg[nt][0] * QSCALE : -INFINITY;
      float v01 = ok01 ? s_reg[nt][1] * QSCALE : -INFINITY;
      if (maybe_rel) {
        if (ok00 && d00 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[row0_l][k], __ldg(rel_proj + k * EXT + d00), b);
          v00 = fmaf(bf16r_soft(b), LOG2E, v00);
        }
        if (ok01 && d01 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[row0_l][k], __ldg(rel_proj + k * EXT + d01), b);
          v01 = fmaf(bf16r_soft(b), LOG2E, v01);
        }
      }
      s_reg[nt][0] = v00;
      s_reg[nt][1] = v01;
      mx0 = fmaxf(mx0, fmaxf(v00, v01));

      // Row 1 (qpos1)
      const int d10 = qpos1 - jk0, d11 = qpos1 - jk1;
      const bool ok10 = (jk0 < L) && (d10 >= 0);
      const bool ok11 = (jk1 < L) && (d11 >= 0);
      float v10 = ok10 ? s_reg[nt][2] * QSCALE : -INFINITY;
      float v11 = ok11 ? s_reg[nt][3] * QSCALE : -INFINITY;
      if (maybe_rel) {
        if (ok10 && d10 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[row1_l][k], __ldg(rel_proj + k * EXT + d10), b);
          v10 = fmaf(bf16r_soft(b), LOG2E, v10);
        }
        if (ok11 && d11 < EXT) {
          float b = 0.f;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(s_rel[row1_l][k], __ldg(rel_proj + k * EXT + d11), b);
          v11 = fmaf(bf16r_soft(b), LOG2E, v11);
        }
      }
      s_reg[nt][2] = v10;
      s_reg[nt][3] = v11;
      mx1 = fmaxf(mx1, fmaxf(v10, v11));
    }
    // 4-lane horizontal max across lt = 0..3 (covers all 32 keys!)
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float new_m0 = fmaxf(m_row0, mx0);
    const float new_m1 = fmaxf(m_row1, mx1);
    const float sc0 = exp2f(m_row0 - new_m0);
    const float sc1 = exp2f(m_row1 - new_m1);

    // Rescale O directly in registers
#pragma unroll
    for (int dd = 0; dd < D / 8; ++dd) {
      o_reg[dd][0] *= sc0;
      o_reg[dd][1] *= sc0;
      o_reg[dd][2] *= sc1;
      o_reg[dd][3] *= sc1;
    }

    // Compute P = exp2(S - new_m) and pack directly into MMA A-fragments p_reg[4][2] (ZERO smem!)
    float sum0 = 0.f, sum1 = 0.f;
    std::uint32_t p_reg[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float p00 = (s_reg[nt][0] > -INFINITY) ? exp2f(s_reg[nt][0] - new_m0) : 0.f;
      const float p01 = (s_reg[nt][1] > -INFINITY) ? exp2f(s_reg[nt][1] - new_m0) : 0.f;
      const float p10 = (s_reg[nt][2] > -INFINITY) ? exp2f(s_reg[nt][2] - new_m1) : 0.f;
      const float p11 = (s_reg[nt][3] > -INFINITY) ? exp2f(s_reg[nt][3] - new_m1) : 0.f;
      sum0 += p00 + p01;
      sum1 += p10 + p11;
      p_reg[nt][0] = pack_half2(p00, p01);
      p_reg[nt][1] = pack_half2(p10, p11);
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l_row0 = l_row0 * sc0 + sum0;
    l_row1 = l_row1 * sc1 + sum1;
    m_row0 = new_m0;
    m_row1 = new_m1;

    __syncthreads();  // all warps finished reading s_KV (K) before loading V

    // 4. Decode 32 keys of V (Sink / Recent Ring / Sealed BMS) into s_KV[32][136]
    decode_kv32_to_smem<IS_LD2>(&s_KV[k_idx][c4 * 32], tile, sub, c4, sealed_tile_end, v_anc_head, v_ld2_head,
                                v_sink_head, v_ring_head, tq4_lut);
    __syncthreads();

    // 5. O[16x128] += P[16x32] * V[32x128] directly into o_reg[16][4]!
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int k0 = nt * 8 + lt * 2;
      const int k1 = k0 + 1;
#pragma unroll
      for (int dd = 0; dd < D / 8; ++dd) {
        const int col = dd * 8 + lg;
        const __half2 v2 = __halves2half2(s_KV[k0][col], s_KV[k1][col]);
        mma_m16n8k8(o_reg[dd], p_reg[nt][0], p_reg[nt][1], *reinterpret_cast<const std::uint32_t*>(&v2));
      }
    }
    __syncthreads();
  }

  // 6. Epilogue: fold sink, normalize, stage 2 rows/warp into s_KV (8.5 KiB >= 4*2*128*4=4 KiB),
  //    run warp-uniform inverse-FWHT, write raw BF16 to out_bf16[t, h, d].
  const float sk0 = sink[std::size_t(R_0 / GQA) * HQ + g * GQA + R_0 % GQA] * LOG2E;
  const float mxf0 = fmaxf(m_row0, sk0);
  const float wo0 = exp2f(m_row0 - mxf0);
  const float den0 = l_row0 * wo0 + exp2f(sk0 - mxf0);
  const float inv0 = den0 > 0.f ? __fdividef(wo0, den0) : 0.f;

  const float sk1 = sink[std::size_t(R_1 / GQA) * HQ + g * GQA + R_1 % GQA] * LOG2E;
  const float mxf1 = fmaxf(m_row1, sk1);
  const float wo1 = exp2f(m_row1 - mxf1);
  const float den1 = l_row1 * wo1 + exp2f(sk1 - mxf1);
  const float inv1 = den1 > 0.f ? __fdividef(wo1, den1) : 0.f;

  float* s_ep = reinterpret_cast<float*>(&s_KV[0][0]) + warp * 2 * D;
  for (int gr = 0; gr < 8; ++gr) {
    if (lg == gr) {
#pragma unroll
      for (int dd = 0; dd < D / 8; ++dd) {
        s_ep[dd * 8 + lt * 2 + 0] = o_reg[dd][0] * inv0;
        s_ep[dd * 8 + lt * 2 + 1] = o_reg[dd][1] * inv0;
        s_ep[D + dd * 8 + lt * 2 + 0] = o_reg[dd][2] * inv1;
        s_ep[D + dd * 8 + lt * 2 + 1] = o_reg[dd][3] * inv1;
      }
    }
    __syncwarp();
    // Row 0 of pair
    {
      const float4 a = reinterpret_cast<const float4*>(s_ep)[lane];
      float v[4] = {a.x, a.y, a.z, a.w};
      tq4::fwht128_warp32_inv(v, lane);
      const int R = R0 + warp * 16 + gr;
      if (R < rows) {
        std::uint16_t* dst = out_bf16 + (std::size_t(R / GQA) * HQ + g * GQA + R % GQA) * D + lane * 4;
        dst[0] = float_to_bf16_bits(v[0]);
        dst[1] = float_to_bf16_bits(v[1]);
        dst[2] = float_to_bf16_bits(v[2]);
        dst[3] = float_to_bf16_bits(v[3]);
      }
    }
    // Row 1 of pair
    {
      const float4 a = reinterpret_cast<const float4*>(s_ep + D)[lane];
      float v[4] = {a.x, a.y, a.z, a.w};
      tq4::fwht128_warp32_inv(v, lane);
      const int R = R0 + warp * 16 + gr + 8;
      if (R < rows) {
        std::uint16_t* dst = out_bf16 + (std::size_t(R / GQA) * HQ + g * GQA + R % GQA) * D + lane * 4;
        dst[0] = float_to_bf16_bits(v[0]);
        dst[1] = float_to_bf16_bits(v[1]);
        dst[2] = float_to_bf16_bits(v[2]);
        dst[3] = float_to_bf16_bits(v[3]);
      }
    }
    __syncwarp();
  }
}

// ============================================================================================
// SIDECAR HOST RUNTIME + DEDICATED WORKER THREAD
// ============================================================================================

struct ScopedDevice {
  int prev = 0;
  explicit ScopedDevice(int dev) {
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != dev) CUDA_CHECK(cudaSetDevice(dev));
  }
  ~ScopedDevice() {
    if (prev >= 0) cudaSetDevice(prev);
  }
};

struct PrefillJob {
  int full_visit = 0;
  int pos0 = 0;
  int T = 0;
};

struct RowsTransferJob {
  bool is_save = false;
  void* host_ptr = nullptr;
  int n = 0;
};

}  // namespace

int select_primary_device() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count <= 0) throw std::runtime_error("no CUDA devices found");
  int best = 0;
  int best_cc = -1;
  std::size_t best_mem = 0;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, i));
    const int cc = p.major * 10 + p.minor;
    if (cc > best_cc || (cc == best_cc && p.totalGlobalMem > best_mem)) {
      best = i;
      best_cc = cc;
      best_mem = p.totalGlobalMem;
    }
  }
  CUDA_CHECK(cudaSetDevice(best));
  return best;
}

struct Sidecar::Impl {
  int primary_dev = 0;
  int sidecar_dev = -1;
  int max_ctx = 0;
  int num_tiles = 0;
  int max_chunk = 0;
  bool use_loopdelta = false;
  int num_full = 8;

  std::vector<int> full_anchor;
  std::vector<std::size_t> full_off;
  std::vector<std::size_t> tile_bytes;
  std::vector<int> sealed_tile_end;
  std::size_t total_kv_half_bytes = 0;

  // Sidecar GPU resources
  cudaStream_t sc_stream = nullptr;
  std::uint8_t* k_full = nullptr;
  std::uint8_t* v_full = nullptr;
  __half* k_sink = nullptr;
  __half* v_sink = nullptr;
  __half* k_ring = nullptr;
  __half* v_ring = nullptr;
  float* rel_proj = nullptr;
  DecodePayloadIn* dev_in = nullptr;
  DecodePayloadOut* dev_out = nullptr;
  float* dec_part = nullptr;

  std::uint16_t* pf_q_in = nullptr;
  __half* pf_q_rot = nullptr;
  std::uint16_t* pf_k_in = nullptr;
  std::uint16_t* pf_v_in = nullptr;
  __half* pf_k_rot = nullptr;
  __half* pf_v_rot = nullptr;
  std::uint16_t* pf_rel16_in = nullptr;
  float* pf_sink_in = nullptr;

  __half* k_sink_v(int fi) const { return k_sink + std::size_t(fi) * HKV * kSinkToks * D; }
  __half* v_sink_v(int fi) const { return v_sink + std::size_t(fi) * HKV * kSinkToks * D; }
  __half* k_ring_v(int fi) const { return k_ring + std::size_t(fi) * HKV * kRecentToks * D; }
  __half* v_ring_v(int fi) const { return v_ring + std::size_t(fi) * HKV * kRecentToks * D; }

  float* pri_pf_sink = nullptr;
  std::uint16_t* pri_pf_out = nullptr;

  DecodeMailbox* mb = nullptr;
  DecodePayloadIn* host_in = nullptr;
  DecodePayloadOut* host_out = nullptr;

  std::uint16_t* h_pf_q = nullptr;
  std::uint16_t* h_pf_k = nullptr;
  std::uint16_t* h_pf_v = nullptr;
  std::uint16_t* h_pf_rel16 = nullptr;
  float* h_pf_sink = nullptr;

  std::atomic<bool> stop{false};
  std::atomic<int> ctrl_cmd{0};
  std::atomic<int> ctrl_status{0};
  PrefillJob pf_job{};
  RowsTransferJob rows_job{};
  std::thread worker;

  Impl(int pri_dev, int ctx, int chunk, bool ld2, const std::vector<const float*>& rel_proj_pri,
       const std::vector<int>& anchors, cudaStream_t pri_stream, int explicit_sc_dev)
      : primary_dev(pri_dev),
        max_ctx(ctx),
        num_tiles((ctx + kTileToks - 1) / kTileToks),
        max_chunk(std::max(chunk, 1)),
        use_loopdelta(ld2),
        num_full(int(rel_proj_pri.size())),
        full_anchor(anchors),
        full_off(rel_proj_pri.size(), 0),
        tile_bytes(rel_proj_pri.size(), 0),
        sealed_tile_end(rel_proj_pri.size(), kSinkTiles) {
    if (num_full <= 0 || int(full_anchor.size()) != num_full) {
      throw std::invalid_argument("Sidecar: rel_proj_pri and full_anchor must be non-empty and same size");
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 2) {
      throw std::runtime_error("--kv-sidecar requires at least 2 CUDA GPUs (found " + std::to_string(count) + ")");
    }
    std::size_t best_free = 0;
    if (explicit_sc_dev >= 0 && explicit_sc_dev < count && explicit_sc_dev != primary_dev) {
      sidecar_dev = explicit_sc_dev;
      ScopedDevice sd(sidecar_dev);
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) best_free = free_b;
    } else {
      for (int i = 0; i < count; ++i) {
        if (i == primary_dev) continue;
        ScopedDevice sd(i);
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > best_free) {
          best_free = free_b;
          sidecar_dev = i;
        }
      }
    }
    if (sidecar_dev < 0) throw std::runtime_error("--kv-sidecar: no usable secondary GPU found");

    total_kv_half_bytes = 0;
    for (int fi = 0; fi < num_full; ++fi) {
      full_off[fi] = total_kv_half_bytes;
      tile_bytes[fi] = (use_loopdelta && full_anchor[fi] >= 0) ? kLd2TileBytes : kTq4TileBytes;
      total_kv_half_bytes += std::size_t(HKV) * std::size_t(num_tiles) * tile_bytes[fi];
    }

    cudaDeviceProp p_pri{}, p_sc{};
    CUDA_CHECK(cudaGetDeviceProperties(&p_pri, primary_dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p_sc, sidecar_dev));
    const std::size_t sink_ring_total = std::size_t(num_full) * (kSinkVisitHalfBytes + kRingVisitHalfBytes);
    std::fprintf(stderr,
                 "[sidecar] primary=GPU%d (%s, sm_%d%d) | sidecar=GPU%d (%s, sm_%d%d, %.2f GiB free) | "
                 "kv=%s+BMS (16-tok sealed + %d-tok FP16 sink, %d full visits) | max_ctx=%d (%.2f GiB KV on sidecar, "
                 "0.00 GiB on primary)\n",
                 primary_dev, p_pri.name, p_pri.major, p_pri.minor, sidecar_dev, p_sc.name, p_sc.major, p_sc.minor,
                 double(best_free) / (1024.0 * 1024.0 * 1024.0), use_loopdelta ? "LoopDelta-TQ" : "TQ4", kSinkToks,
                 num_full, max_ctx, double(2 * (total_kv_half_bytes + sink_ring_total)) / (1024.0 * 1024.0 * 1024.0));

    const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaHostAlloc(&mb, sizeof(DecodeMailbox), flags));
    CUDA_CHECK(cudaHostAlloc(&host_in, sizeof(DecodePayloadIn), flags));
    CUDA_CHECK(cudaHostAlloc(&host_out, sizeof(DecodePayloadOut), flags));
    std::memset(mb, 0, sizeof(DecodeMailbox));

    CUDA_CHECK(cudaHostAlloc(&h_pf_q, std::size_t(max_chunk) * HQ * D * sizeof(std::uint16_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_k, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_v, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_rel16, std::size_t(max_chunk) * HQ * DREL * sizeof(std::uint16_t),
                             cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_sink, std::size_t(max_chunk) * HQ * sizeof(float), cudaHostAllocPortable));

    {
      ScopedDevice sd(primary_dev);
      CUDA_CHECK(cudaMalloc(&pri_pf_sink, std::size_t(max_chunk) * HQ * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&pri_pf_out, std::size_t(max_chunk) * HQ * D * sizeof(std::uint16_t)));
    }

    std::vector<float> h_rel_proj(std::size_t(num_full) * DREL * EXT);
    {
      ScopedDevice sd(primary_dev);
      for (int fi = 0; fi < num_full; ++fi) {
        CUDA_CHECK(cudaMemcpyAsync(h_rel_proj.data() + std::size_t(fi) * DREL * EXT, rel_proj_pri[fi],
                                   std::size_t(DREL) * EXT * sizeof(float), cudaMemcpyDeviceToHost, pri_stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(pri_stream));
    }

    {
      ScopedDevice sd(sidecar_dev);
      CUDA_CHECK(cudaStreamCreateWithFlags(&sc_stream, cudaStreamNonBlocking));
      CUDA_CHECK(cudaMalloc(&k_full, total_kv_half_bytes));
      CUDA_CHECK(cudaMalloc(&v_full, total_kv_half_bytes));
      CUDA_CHECK(cudaMemsetAsync(k_full, 0, total_kv_half_bytes, sc_stream));
      CUDA_CHECK(cudaMemsetAsync(v_full, 0, total_kv_half_bytes, sc_stream));

      const std::size_t sink_bytes = std::size_t(num_full) * kSinkVisitHalfBytes;
      const std::size_t ring_bytes = std::size_t(num_full) * kRingVisitHalfBytes;
      CUDA_CHECK(cudaMalloc(&k_sink, sink_bytes));
      CUDA_CHECK(cudaMalloc(&v_sink, sink_bytes));
      CUDA_CHECK(cudaMalloc(&k_ring, ring_bytes));
      CUDA_CHECK(cudaMalloc(&v_ring, ring_bytes));
      CUDA_CHECK(cudaMemsetAsync(k_sink, 0, sink_bytes, sc_stream));
      CUDA_CHECK(cudaMemsetAsync(v_sink, 0, sink_bytes, sc_stream));
      CUDA_CHECK(cudaMemsetAsync(k_ring, 0, ring_bytes, sc_stream));
      CUDA_CHECK(cudaMemsetAsync(v_ring, 0, ring_bytes, sc_stream));

      CUDA_CHECK(cudaMalloc(&rel_proj, h_rel_proj.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpyAsync(rel_proj, h_rel_proj.data(), h_rel_proj.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, sc_stream));

      CUDA_CHECK(cudaMalloc(&dev_in, sizeof(DecodePayloadIn)));
      CUDA_CHECK(cudaMalloc(&dev_out, sizeof(DecodePayloadOut)));
      CUDA_CHECK(cudaMalloc(&dec_part, std::size_t(MAX_SPLITS) * MAX_M * HQ * (D + 4) * sizeof(float)));

      CUDA_CHECK(cudaMalloc(&pf_q_in, std::size_t(max_chunk) * HQ * D * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_q_rot, std::size_t(max_chunk) * HQ * D * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&pf_k_in, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_v_in, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_k_rot, std::size_t(max_chunk) * KV_DIM * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&pf_v_rot, std::size_t(max_chunk) * KV_DIM * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&pf_rel16_in, std::size_t(max_chunk) * HQ * DREL * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_sink_in, std::size_t(max_chunk) * HQ * sizeof(float)));
      CUDA_CHECK(cudaStreamSynchronize(sc_stream));
    }

    worker = std::thread([this] { worker_loop(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_release);
    if (worker.joinable()) worker.join();

    if (sidecar_dev >= 0) {
      ScopedDevice sd(sidecar_dev);
      if (sc_stream) cudaStreamDestroy(sc_stream);
      cudaFree(k_full);
      cudaFree(v_full);
      cudaFree(k_sink);
      cudaFree(v_sink);
      cudaFree(k_ring);
      cudaFree(v_ring);
      cudaFree(rel_proj);
      cudaFree(dev_in);
      cudaFree(dev_out);
      cudaFree(dec_part);
      cudaFree(pf_q_in);
      cudaFree(pf_q_rot);
      cudaFree(pf_k_in);
      cudaFree(pf_v_in);
      cudaFree(pf_k_rot);
      cudaFree(pf_v_rot);
      cudaFree(pf_rel16_in);
      cudaFree(pf_sink_in);
    }
    {
      ScopedDevice sd(primary_dev);
      cudaFree(pri_pf_sink);
      cudaFree(pri_pf_out);
    }
    cudaFreeHost(mb);
    cudaFreeHost(host_in);
    cudaFreeHost(host_out);
    cudaFreeHost(h_pf_q);
    cudaFreeHost(h_pf_k);
    cudaFreeHost(h_pf_v);
    cudaFreeHost(h_pf_rel16);
    cudaFreeHost(h_pf_sink);
  }

  cudaError_t run_decode_on_sidecar(int fi, int M, int p0, std::uint64_t tree_depths, std::uint64_t tree_masks) {
    const int anc = use_loopdelta ? full_anchor[fi] : -1;
    const bool is_ld2 = (anc >= 0);

    cudaError_t err = cudaSuccess;
    const std::size_t q_bytes = std::size_t(M) * HQ * D * sizeof(float);
    const std::size_t rel_bytes = std::size_t(M) * HQ * DREL * sizeof(float);
    const std::size_t sink_bytes = std::size_t(M) * HQ * sizeof(float);
    const std::size_t kv_bytes = std::size_t(2 * M) * KV_DIM * sizeof(float);
    if ((err = cudaMemcpyAsync(dev_in->q_rot, host_in->q_rot, q_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(dev_in->rel, host_in->rel, rel_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(dev_in->sink, host_in->sink, sink_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(dev_in->kv_new, host_in->kv_new, kv_bytes, cudaMemcpyHostToDevice, sc_stream)))
      return err;

    std::uint8_t* kc = k_full + full_off[fi];
    std::uint8_t* vc = v_full + full_off[fi];
    const std::uint8_t* akc = is_ld2 ? (k_full + full_off[anc]) : nullptr;
    const std::uint8_t* avc = is_ld2 ? (v_full + full_off[anc]) : nullptr;
    __half* ks = k_sink_v(fi);
    __half* vs = v_sink_v(fi);
    __half* kr = k_ring_v(fi);
    __half* vr = v_ring_v(fi);

    // Online sealing: whenever p0 crosses a 16-token tile boundary beyond kSinkToks, seal the newly completed
    // committed tile(s) from the rotated-FP16 recent ring into the BMS-compressed tile store!
    const int want_seal = bms::sealed_tile_end_for(p0);
    if (want_seal < sealed_tile_end[fi]) {
      sealed_tile_end[fi] = want_seal;
    } else if (want_seal > sealed_tile_end[fi]) {
      const int delta = want_seal - sealed_tile_end[fi];
      if (delta <= (kRecentToks / kTileToks)) {
        if (is_ld2) {
          sidecar_seal_tiles_kernel<true, true><<<dim3(2 * delta, HKV), 256, 0, sc_stream>>>(
              kr, vr, 0, sealed_tile_end[fi], delta, num_tiles, kc, vc, akc, avc);
        } else {
          sidecar_seal_tiles_kernel<false, true><<<dim3(2 * delta, HKV), 256, 0, sc_stream>>>(
              kr, vr, 0, sealed_tile_end[fi], delta, num_tiles, kc, vc, nullptr, nullptr);
        }
      }
      sealed_tile_end[fi] = want_seal;
    }

    sidecar_append_kv_kernel<<<2 * M, 256, 0, sc_stream>>>(dev_in->kv_new, p0, M, ks, vs, kr, vr);

    const int L = p0 + M;
    const int active_tiles = (L + kTileToks - 1) / kTileToks;
    const int num_splits = (M == 1)
                               ? std::max(1, std::min(MAX_SPLITS, (active_tiles + 15) / 16))
                               : std::max(1, std::min(MAX_SPLITS, ((L + 31) / 32 + 7) / 8));
    const float* rp = rel_proj + std::size_t(fi) * DREL * EXT;
    const int seal_end = sealed_tile_end[fi];

    auto launch_attn = [&](auto ld2_tag) {
      constexpr bool LD = decltype(ld2_tag)::value;
      if (M == 1) {
        sidecar_decode_attn_kernel<LD, 1><<<dim3(num_splits, HKV, 1), 256, 0, sc_stream>>>(
            dev_in->q_rot, dev_in->rel, rp, kc, vc, akc, avc, ks, vs, kr, vr, seal_end, p0, M, num_tiles, num_splits,
            dec_part);
      } else if (M <= 5) {
        sidecar_decode_attn_tc_kernel<LD, false><<<dim3(num_splits, HKV), 128, 0, sc_stream>>>(
            dev_in->q_rot, dev_in->rel, rp, kc, vc, akc, avc, ks, vs, kr, vr, seal_end, p0, M, num_tiles, num_splits,
            tree_depths, tree_masks, dec_part);
      } else {
        sidecar_decode_attn_tc_kernel<LD, true><<<dim3(num_splits, HKV), 128, 0, sc_stream>>>(
            dev_in->q_rot, dev_in->rel, rp, kc, vc, akc, avc, ks, vs, kr, vr, seal_end, p0, M, num_tiles, num_splits,
            tree_depths, tree_masks, dec_part);
      }
    };
    if (is_ld2) launch_attn(std::true_type{});
    else launch_attn(std::false_type{});

    sidecar_decode_reduce_kernel<<<dim3(HQ, M), 32, 0, sc_stream>>>(dec_part, dev_in->sink, M, num_splits, dev_out->o);
    if ((err = cudaMemcpyAsync(host_out->o, dev_out->o, q_bytes, cudaMemcpyDeviceToHost, sc_stream))) return err;
    return cudaStreamSynchronize(sc_stream);
  }

  cudaError_t run_prefill_on_sidecar(const PrefillJob& job) {
    const int fi = job.full_visit;
    const int pos0 = job.pos0;
    const int T = job.T;
    const int anc = use_loopdelta ? full_anchor[fi] : -1;
    const bool is_ld2 = (anc >= 0);

    cudaError_t err = cudaSuccess;
    const std::size_t q_bytes = std::size_t(T) * HQ * D * sizeof(std::uint16_t);
    const std::size_t kv_bytes = std::size_t(T) * KV_DIM * sizeof(std::uint16_t);
    const std::size_t rel_bytes = std::size_t(T) * HQ * DREL * sizeof(std::uint16_t);
    const std::size_t sink_bytes = std::size_t(T) * HQ * sizeof(float);

    if ((err = cudaMemcpyAsync(pf_q_in, h_pf_q, q_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_k_in, h_pf_k, kv_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_v_in, h_pf_v, kv_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_rel16_in, h_pf_rel16, rel_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_sink_in, h_pf_sink, sink_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;

    std::uint8_t* kc = k_full + full_off[fi];
    std::uint8_t* vc = v_full + full_off[fi];
    const std::uint8_t* akc = is_ld2 ? (k_full + full_off[anc]) : nullptr;
    const std::uint8_t* avc = is_ld2 ? (v_full + full_off[anc]) : nullptr;
    __half* ks = k_sink_v(fi);
    __half* vs = v_sink_v(fi);
    __half* kr = k_ring_v(fi);
    __half* vr = v_ring_v(fi);

    const int L = pos0 + T;
    const int seal_end = bms::sealed_tile_end_for(L);
    const int lead_ring_end = (pos0 >= kSinkToks && (pos0 & 15) != 0) ? ((pos0 + 15) & ~15) : 0;
    const int tail_ring_start = std::max({pos0, kSinkToks, seal_end * kTileToks});

    sidecar_prefill_rot_kv_kernel<<<2 * T, 256, 0, sc_stream>>>(pf_k_in, pf_v_in, pos0, T, lead_ring_end, pf_k_rot,
                                                                pf_v_rot, ks, vs, kr, vr);

    // Seal leading partial tile completed by this chunk (reads all 16 rows from ring before tail scatter!)
    if (lead_ring_end > 0 && (pos0 >> 4) < seal_end) {
      const int t_lead = pos0 >> 4;
      if (is_ld2) {
        sidecar_seal_tiles_kernel<true, true><<<dim3(2, HKV), 256, 0, sc_stream>>>(
            kr, vr, 0, t_lead, 1, num_tiles, kc, vc, akc, avc);
      } else {
        sidecar_seal_tiles_kernel<false, true><<<dim3(2, HKV), 256, 0, sc_stream>>>(
            kr, vr, 0, t_lead, 1, num_tiles, kc, vc, nullptr, nullptr);
      }
    }

    // Scatter trailing unsealed rows [tail_ring_start, L) into recent ring AFTER leading tile is sealed
    const int n_tail = L - tail_ring_start;
    if (n_tail > 0) {
      sidecar_prefill_scatter_tail_kernel<<<2 * n_tail, 256, 0, sc_stream>>>(pf_k_rot, pf_v_rot, pos0, tail_ring_start,
                                                                             n_tail, kr, vr);
    }

    // Seal all complete 16-token tiles wholly contained in [pos0, L) directly from rotated chunk staging
    const int first_chunk_tile = std::max(kSinkTiles, (pos0 + 15) >> 4);
    const int n_chunk_tiles = seal_end - first_chunk_tile;
    if (n_chunk_tiles > 0) {
      if (is_ld2) {
        sidecar_seal_tiles_kernel<true, false><<<dim3(2 * n_chunk_tiles, HKV), 256, 0, sc_stream>>>(
            pf_k_rot, pf_v_rot, pos0, first_chunk_tile, n_chunk_tiles, num_tiles, kc, vc, akc, avc);
      } else {
        sidecar_seal_tiles_kernel<false, false><<<dim3(2 * n_chunk_tiles, HKV), 256, 0, sc_stream>>>(
            pf_k_rot, pf_v_rot, pos0, first_chunk_tile, n_chunk_tiles, num_tiles, kc, vc, nullptr, nullptr);
      }
    }
    sealed_tile_end[fi] = seal_end;

    sidecar_prefill_rot_q_kernel<<<(T * HQ + 7) / 8, 256, 0, sc_stream>>>(pf_q_in, T, pf_q_rot);

    const float* rp = rel_proj + std::size_t(fi) * DREL * EXT;
    const dim3 grid((GQA * T + PF_BR - 1) / PF_BR, HKV);
    if (is_ld2) {
      sidecar_prefill_attn_kernel<true><<<grid, 128, 0, sc_stream>>>(
          pf_q_rot, pf_rel16_in, rp, pf_sink_in, kc, vc, akc, avc, ks, vs, kr, vr, seal_end, pos0, T, num_tiles,
          pf_q_in);
    } else {
      sidecar_prefill_attn_kernel<false><<<grid, 128, 0, sc_stream>>>(
          pf_q_rot, pf_rel16_in, rp, pf_sink_in, kc, vc, nullptr, nullptr, ks, vs, kr, vr, seal_end, pos0, T,
          num_tiles, pf_q_in);
    }

    if ((err = cudaMemcpyAsync(h_pf_q, pf_q_in, q_bytes, cudaMemcpyDeviceToHost, sc_stream))) return err;
    return cudaStreamSynchronize(sc_stream);
  }

  std::size_t calc_full_rows_bytes(int n) const {
    if (n <= 0) return 0;
    const int seal_end = bms::sealed_tile_end_for(n);
    const int n_seal = std::max(0, seal_end - kSinkTiles);
    const int n_sink = std::min(n, kSinkToks);
    const bool has_ring = (n > kSinkToks);
    std::size_t sealed_half = 0;
    for (int fi = 0; fi < num_full; ++fi) {
      sealed_half += std::size_t(HKV) * std::size_t(n_seal) * tile_bytes[fi];
    }
    const std::size_t sink_half = std::size_t(num_full) * HKV * std::size_t(n_sink) * D * sizeof(__half);
    const std::size_t ring_half = has_ring ? (std::size_t(num_full) * kRingVisitHalfBytes) : 0;
    return 2 * (sealed_half + sink_half + ring_half);
  }

  cudaError_t run_rows_transfer(const RowsTransferJob& job) {
    if (job.n <= 0) {
      if (!job.is_save) std::fill(sealed_tile_end.begin(), sealed_tile_end.end(), kSinkTiles);
      return cudaSuccess;
    }
    const int seal_end = bms::sealed_tile_end_for(job.n);
    const int n_seal = std::max(0, seal_end - kSinkTiles);
    const int n_sink = std::min(job.n, kSinkToks);
    const bool has_ring = (job.n > kSinkToks);
    char* p = static_cast<char*>(job.host_ptr);
    cudaError_t err = cudaSuccess;

    if (n_seal > 0) {
      for (std::uint8_t* base : {k_full, v_full}) {
        for (int fi = 0; fi < num_full; ++fi) {
          const std::size_t head_stride = std::size_t(num_tiles) * tile_bytes[fi];
          const std::size_t off0 = std::size_t(kSinkTiles) * tile_bytes[fi];
          const std::size_t w = std::size_t(n_seal) * tile_bytes[fi];
          for (int g = 0; g < HKV; ++g) {
            std::uint8_t* dev_p = base + full_off[fi] + std::size_t(g) * head_stride + off0;
            if (job.is_save) err = cudaMemcpyAsync(p, dev_p, w, cudaMemcpyDefault, sc_stream);
            else err = cudaMemcpyAsync(dev_p, p, w, cudaMemcpyDefault, sc_stream);
            if (err != cudaSuccess) return err;
            p += w;
          }
        }
      }
    }
    if (n_sink > 0) {
      const std::size_t w = std::size_t(n_sink) * D * sizeof(__half);
      for (__half* base : {k_sink, v_sink}) {
        for (int fi = 0; fi < num_full; ++fi) {
          for (int g = 0; g < HKV; ++g) {
            __half* dev_p = base + (std::size_t(fi) * HKV + g) * kSinkToks * D;
            if (job.is_save) err = cudaMemcpyAsync(p, dev_p, w, cudaMemcpyDefault, sc_stream);
            else err = cudaMemcpyAsync(dev_p, p, w, cudaMemcpyDefault, sc_stream);
            if (err != cudaSuccess) return err;
            p += w;
          }
        }
      }
    }
    if (has_ring) {
      const std::size_t w = std::size_t(num_full) * kRingVisitHalfBytes;
      for (__half* base : {k_ring, v_ring}) {
        if (job.is_save) err = cudaMemcpyAsync(p, base, w, cudaMemcpyDefault, sc_stream);
        else err = cudaMemcpyAsync(base, p, w, cudaMemcpyDefault, sc_stream);
        if (err != cudaSuccess) return err;
        p += w;
      }
    }
    if (!job.is_save) std::fill(sealed_tile_end.begin(), sealed_tile_end.end(), seal_end);
    return cudaStreamSynchronize(sc_stream);
  }

  cudaError_t run_compact_tree_on_sidecar(int p0, int acc, std::uint64_t path_packed) {
    for (int fi = 0; fi < num_full; ++fi) {
      sidecar_compact_kv_kernel<<<2 * HKV, 64, 0, sc_stream>>>(p0, acc, path_packed, k_sink_v(fi), v_sink_v(fi),
                                                               k_ring_v(fi), v_ring_v(fi));
    }
    return cudaStreamSynchronize(sc_stream);
  }

  void worker_loop() {
    cudaSetDevice(sidecar_dev);
    std::uint32_t last_seq = 0;
    int idle_spins = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const std::uint32_t req = __atomic_load_n(&mb->req_seq, __ATOMIC_ACQUIRE);
      if (req != last_seq) {
        idle_spins = 0;
        const int fi = mb->visit;
        const int M = mb->M;
        const int p0 = static_cast<int>(mb->pos0);
        const std::uint64_t td = mb->tree_depths;
        const std::uint64_t tm = mb->tree_masks;
        const cudaError_t err =
            (fi == -2) ? run_compact_tree_on_sidecar(p0, M, td) : run_decode_on_sidecar(fi, M, p0, td, tm);
        mb->status = static_cast<std::int32_t>(err);
        last_seq = req;
        __atomic_store_n(&mb->done_seq, req, __ATOMIC_RELEASE);
        continue;
      }
      const int cmd = ctrl_cmd.load(std::memory_order_acquire);
      if (cmd != 0) {
        idle_spins = 0;
        cudaError_t err = cudaSuccess;
        if (cmd == 1) err = run_prefill_on_sidecar(pf_job);
        else if (cmd == 2) err = run_rows_transfer(rows_job);
        ctrl_status.store(static_cast<int>(err), std::memory_order_release);
        ctrl_cmd.store(0, std::memory_order_release);
        continue;
      }
      if (idle_spins < 20000) {
        ++idle_spins;
        SIDECAR_CPU_PAUSE();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
  }
};

Sidecar::Sidecar(int primary_dev, int max_ctx, int max_prefill_chunk, bool use_loopdelta,
                 const std::vector<const float*>& rel_proj_primary, const std::vector<int>& full_anchor,
                 cudaStream_t primary_stream, int sidecar_dev)
    : impl_(std::make_unique<Impl>(primary_dev, max_ctx, max_prefill_chunk, use_loopdelta, rel_proj_primary,
                                   full_anchor, primary_stream, sidecar_dev)) {}

Sidecar::Sidecar(int primary_dev, int max_ctx, int max_prefill_chunk, bool use_loopdelta,
                 const std::array<const float*, 8>& rel_proj_primary, cudaStream_t primary_stream, int sidecar_dev)
    : Sidecar(primary_dev, max_ctx, max_prefill_chunk, use_loopdelta,
              std::vector<const float*>(rel_proj_primary.begin(), rel_proj_primary.end()),
              std::vector<int>(kDefaultFullAnchor3Pass.begin(), kDefaultFullAnchor3Pass.end()), primary_stream,
              sidecar_dev) {}

Sidecar::~Sidecar() = default;

int Sidecar::primary_device() const { return impl_->primary_dev; }
int Sidecar::sidecar_device() const { return impl_->sidecar_dev; }
int Sidecar::max_ctx() const { return impl_->max_ctx; }
bool Sidecar::use_loopdelta() const { return impl_->use_loopdelta; }
std::size_t Sidecar::kv_bytes_total() const {
  return 2 * (impl_->total_kv_half_bytes + std::size_t(impl_->num_full) * (kSinkVisitHalfBytes + kRingVisitHalfBytes));
}
std::size_t Sidecar::full_rows_bytes(int n) const { return impl_->calc_full_rows_bytes(n); }

void Sidecar::decode(const DecodeArgs& a, cudaStream_t primary_stream) {
  auto* out_u16 = reinterpret_cast<std::uint16_t*>(a.out);
  const auto* pos_ll = reinterpret_cast<const long long*>(a.pos);
  auto launch = [&](auto m_tag) {
    constexpr int M = decltype(m_tag)::value;
    sidecar_decode_bridge_kernel<M><<<1, 256, 0, primary_stream>>>(
        a.proj, a.q_scale, a.r_scale, a.k_conv, a.v_conv, a.conv_k_state, a.conv_v_state, pos_ll, out_u16,
        a.full_visit, a.tree, impl_->mb, impl_->host_in, impl_->host_out);
  };
  switch (a.M) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: throw std::invalid_argument("Sidecar::decode: M must be in 1..8");
  }
  CUDA_CHECK(cudaGetLastError());
}

void Sidecar::compact_tree(const std::int64_t* pos, const kernels::TreeAcceptResult* res,
                           cudaStream_t primary_stream) {
  const auto* pos_ll = reinterpret_cast<const long long*>(pos);
  sidecar_compact_bridge_kernel<<<1, 1, 0, primary_stream>>>(pos_ll, res, impl_->mb);
  CUDA_CHECK(cudaGetLastError());
}

void Sidecar::prefill(const PrefillArgs& a, cudaStream_t primary_stream) {
  if (a.T <= 0) return;
  if (a.T > impl_->max_chunk) {
    throw std::invalid_argument("Sidecar::prefill: T exceeds max_prefill_chunk");
  }
  const int T = a.T;
  const auto* proj_u16 = reinterpret_cast<const std::uint16_t*>(a.proj);
  const int sink_n = T * HQ;
  sidecar_extract_sink_kernel<<<(sink_n + 255) / 256, 256, 0, primary_stream>>>(proj_u16, a.ld, T, impl_->pri_pf_sink);

  const std::size_t q_bytes = std::size_t(T) * HQ * D * sizeof(std::uint16_t);
  const std::size_t kv_bytes = std::size_t(T) * KV_DIM * sizeof(std::uint16_t);
  const std::size_t rel_bytes = std::size_t(T) * HQ * DREL * sizeof(std::uint16_t);
  const std::size_t sink_bytes = std::size_t(T) * HQ * sizeof(float);

  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_q, a.q, q_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_k, a.k, kv_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_v, a.v, kv_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_rel16, a.rel16, rel_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_sink, impl_->pri_pf_sink, sink_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));

  impl_->pf_job = PrefillJob{a.full_visit, a.pos0, T};
  impl_->ctrl_cmd.store(1, std::memory_order_release);
  while (impl_->ctrl_cmd.load(std::memory_order_acquire) != 0) SIDECAR_CPU_PAUSE();
  const int st = impl_->ctrl_status.load(std::memory_order_acquire);
  if (st != 0) CUDA_CHECK(static_cast<cudaError_t>(st));

  CUDA_CHECK(cudaMemcpyAsync(impl_->pri_pf_out, impl_->h_pf_q, q_bytes, cudaMemcpyHostToDevice, primary_stream));
  const int total = T * HQ * D;
  sidecar_prefill_gate_kernel<<<(total + 255) / 256, 256, 0, primary_stream>>>(
      impl_->pri_pf_out, proj_u16, a.ld, T, reinterpret_cast<std::uint16_t*>(a.out));
  CUDA_CHECK(cudaGetLastError());
}

void Sidecar::save_full_rows(void* dst, int n, cudaStream_t primary_stream) {
  if (n <= 0) return;
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));
  impl_->rows_job = RowsTransferJob{true, dst, n};
  impl_->ctrl_cmd.store(2, std::memory_order_release);
  while (impl_->ctrl_cmd.load(std::memory_order_acquire) != 0) SIDECAR_CPU_PAUSE();
  const int st = impl_->ctrl_status.load(std::memory_order_acquire);
  if (st != 0) CUDA_CHECK(static_cast<cudaError_t>(st));
}

void Sidecar::restore_full_rows(const void* src, int n, cudaStream_t primary_stream) {
  if (n <= 0) return;
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));
  impl_->rows_job = RowsTransferJob{false, const_cast<void*>(src), n};
  impl_->ctrl_cmd.store(2, std::memory_order_release);
  while (impl_->ctrl_cmd.load(std::memory_order_acquire) != 0) SIDECAR_CPU_PAUSE();
  const int st = impl_->ctrl_status.load(std::memory_order_acquire);
  if (st != 0) CUDA_CHECK(static_cast<cudaError_t>(st));
}

}  // namespace ingine::kernels::sidecar
