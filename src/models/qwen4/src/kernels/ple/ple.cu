// Adapted from satellitedown/qwengine (Apache-2.0) + Qwunner dynamic-dimension PLE kernels.
#include "kernels/ple/ple.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwunner::kernels {
namespace {

constexpr int kPleThreads = 256;
constexpr int kPleWarps = kPleThreads / 32;

struct Fp8E4M3HostLuts {
  std::array<float, 256> fval{};
  std::array<float, 128> inv_step{};

  Fp8E4M3HostLuts() {
    for (int b = 0; b < 256; ++b) {
      const int sign = (b >> 7) & 1;
      const int exp = (b >> 3) & 0xF;
      const int man = b & 0x7;
      float v = 0.0f;
      if (exp == 15 && man == 7) {
        v = 0.0f;  // OCP E4M3 NaN -> 0
      } else if (exp == 0) {
        v = std::ldexp(static_cast<float>(man), -9);
      } else {
        v = std::ldexp(static_cast<float>(8 + man), exp - 10);
      }
      fval[static_cast<std::size_t>(b)] = sign ? -v : v;
    }
    inv_step[0] = 0.0f;
    for (int a = 1; a < 127; ++a) {
      inv_step[static_cast<std::size_t>(a)] = 7.5f / fval[static_cast<std::size_t>(a)];
    }
    inv_step[127] = 0.0f;
  }
};

const Fp8E4M3HostLuts& fp8_host_luts() {
  static const Fp8E4M3HostLuts kLuts;
  return kLuts;
}

__device__ __forceinline__ uint2 load_relaxed_sys_u2(const void* p) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ std::uint32_t load_relaxed_sys_u32(const void* p) {
  std::uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ std::uint8_t load_relaxed_sys_u8(const void* p) {
  std::uint32_t v;
  asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ std::uint32_t load_acquire_sys_u32(const void* p) {
  std::uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void wait_ple_ready(const std::uint32_t* ready_flag,
                                               const std::uint32_t* expected_seq) {
  if (ready_flag == nullptr || expected_seq == nullptr) return;
  if (threadIdx.x == 0) {
    const std::uint32_t want = *expected_seq;
    while (static_cast<std::int32_t>(load_acquire_sys_u32(ready_flag) - want) < 0) {
      __nanosleep(64);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void stg_stream_u4(void* p, uint4 v, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
  (void)pol;
  *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ float ple_block_sum(float v, float* smem) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < kPleWarps; ++w) s += smem[w];
  __syncthreads();
  return s;
}

__device__ __forceinline__ void ple_block_sum2(float& v0, float& v1, float* red0, float* red1) {
  warp_sum2(v0, v1);
  if ((threadIdx.x & 31) == 0) {
    red0[threadIdx.x >> 5] = v0;
    red1[threadIdx.x >> 5] = v1;
  }
  __syncthreads();
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int w = 0; w < kPleWarps; ++w) {
    s0 += red0[w];
    s1 += red1[w];
  }
  __syncthreads();
  v0 = s0;
  v1 = s1;
}

// Vectorized 8-element FP8-E4M3 -> BF16 dequantization (1 CTA per token, async-ready spinwait).
__global__ void __launch_bounds__(kPleThreads)
    ple_dequant_fp8_vec8_kernel(const std::uint8_t* __restrict__ raw, float scale, int ple_dim,
                                __nv_bfloat16* __restrict__ out,
                                const std::uint32_t* __restrict__ ready_flag,
                                const std::uint32_t* __restrict__ expected_seq) {
  wait_ple_ready(ready_flag, expected_seq);
  const int t = static_cast<int>(blockIdx.x);
  const int chunks = ple_dim >> 3;
  const std::uint8_t* src_tok = raw + static_cast<std::int64_t>(t) * ple_dim;
  __nv_bfloat16* dst_tok = out + static_cast<std::int64_t>(t) * ple_dim;
  for (int c = static_cast<int>(threadIdx.x); c < chunks; c += blockDim.x) {
    const uint2 q = load_relaxed_sys_u2(src_tok + static_cast<std::int64_t>(c) * 8);
    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 tmp[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 f0 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(words[i] & 0xFFFFu));
      const float2 f1 = fp8x2_e4m3_to_float2(static_cast<std::uint16_t>(words[i] >> 16));
      tmp[4 * i + 0] = __float2bfloat16_rn(f0.x * scale);
      tmp[4 * i + 1] = __float2bfloat16_rn(f0.y * scale);
      tmp[4 * i + 2] = __float2bfloat16_rn(f1.x * scale);
      tmp[4 * i + 3] = __float2bfloat16_rn(f1.y * scale);
    }
    *reinterpret_cast<uint4*>(dst_tok + static_cast<std::int64_t>(c) * 8) =
        *reinterpret_cast<const uint4*>(tmp);
  }
}

__global__ void ple_dequant_fp8_scalar_kernel(const std::uint8_t* __restrict__ raw, float scale,
                                              std::int64_t n, __nv_bfloat16* __restrict__ out,
                                              const std::uint32_t* __restrict__ ready_flag,
                                              const std::uint32_t* __restrict__ expected_seq) {
  wait_ple_ready(ready_flag, expected_seq);
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2bfloat16_rn(fp8_e4m3_to_float(load_relaxed_sys_u8(raw + i)) * scale);
}

// Resident INT4 mid-tread PLE dequantization: 1 CTA per token, 8 elements per work item.
// Each head row stores `head_dim/2` packed nibble bytes + `head_dim/16` unsigned E4M3 group-16 scales.
__global__ void __launch_bounds__(kPleThreads)
    ple_dequant_int4_kernel(const std::uint8_t* __restrict__ rows, float scale_div_7_5,
                            int total_heads, int head_dim, __nv_bfloat16* __restrict__ out,
                            const std::uint32_t* __restrict__ ready_flag,
                            const std::uint32_t* __restrict__ expected_seq) {
  wait_ple_ready(ready_flag, expected_seq);
  const int t = static_cast<int>(blockIdx.x);
  const int row_bytes = (head_dim >> 1) + (head_dim >> 4);
  const int tok_raw_bytes = total_heads * row_bytes;
  const int tok_elems = total_heads * head_dim;
  const int subs_per_head = head_dim >> 3;  // 8 elements (4 packed bytes) per work item
  const int total_subs = total_heads * subs_per_head;
  const std::uint8_t* tok_src = rows + static_cast<std::int64_t>(t) * tok_raw_bytes;
  __nv_bfloat16* tok_dst = out + static_cast<std::int64_t>(t) * tok_elems;

  for (int idx = static_cast<int>(threadIdx.x); idx < total_subs; idx += blockDim.x) {
    const int head = idx / subs_per_head;
    const int sub = idx - head * subs_per_head;
    const std::uint8_t* hrow = tok_src + static_cast<std::int64_t>(head) * row_bytes;
    const std::uint32_t packed = load_relaxed_sys_u32(hrow + sub * 4);
    const std::uint8_t sb = load_relaxed_sys_u8(hrow + (head_dim >> 1) + (sub >> 1));
    const float sc = fp8_e4m3_to_float(sb) * scale_div_7_5;

    __align__(16) __nv_bfloat16 tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int u = static_cast<int>((packed >> (4 * i)) & 0xFu);
      tmp[i] = __float2bfloat16_rn((static_cast<float>(u) - 7.5f) * sc);
    }
    *reinterpret_cast<uint4*>(tok_dst + static_cast<std::int64_t>(idx) * 8) =
        *reinterpret_cast<const uint4*>(tmp);
  }
}

__global__ void ple_copy_bf16_vec_kernel(const uint4* __restrict__ raw, std::int64_t n_vec,
                                         uint4* __restrict__ out,
                                         const std::uint32_t* __restrict__ ready_flag,
                                         const std::uint32_t* __restrict__ expected_seq) {
  wait_ple_ready(ready_flag, expected_seq);
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec) return;
  const uint4* src = raw + i;
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  out[i] = v;
}

__global__ void ple_copy_bf16_kernel(const __nv_bfloat16* __restrict__ raw, std::int64_t n,
                                     __nv_bfloat16* __restrict__ out,
                                     const std::uint32_t* __restrict__ ready_flag,
                                     const std::uint32_t* __restrict__ expected_seq) {
  wait_ple_ready(ready_flag, expected_seq);
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = raw[i];
}

// Phase 1: 1 block per (stream s, token t) computes gate sig[t, s] and normalized c_scratch[t, s, :].
// Uses dual-register `ple_block_sum2` to cut block barriers by 1/3.
__global__ void __launch_bounds__(kPleThreads)
    ple_gate_kernel(const float* __restrict__ X, const __nv_bfloat16* __restrict__ K,
                    const __nv_bfloat16* __restrict__ V, PleMixWeights w,
                    __nv_bfloat16* __restrict__ c_scratch, float* __restrict__ sig_scratch,
                    int hidden, int streams, float eps) {
  __shared__ float smem0[kPleWarps];
  __shared__ float smem1[kPleWarps];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const std::int64_t stream_hidden = static_cast<std::int64_t>(streams) * hidden;
  const std::int64_t group =
      static_cast<std::int64_t>(t) * stream_hidden + static_cast<std::int64_t>(s) * hidden;
  const float* nk = w.norm_key + static_cast<std::int64_t>(s) * hidden;
  const float* nq = w.norm_query + static_cast<std::int64_t>(s) * hidden;
  const float* nc = w.norm_conv + static_cast<std::int64_t>(s) * hidden;

  float sk = 0.f, sx = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kPleThreads) {
    const float kv = __bfloat162float(K[group + d]);
    const float xv = X[group + d];
    sk = fmaf(kv, kv, sk);
    sx = fmaf(xv, xv, sx);
  }
  ple_block_sum2(sk, sx, smem0, smem1);
  const float rk = rsqrtf(sk / static_cast<float>(hidden) + eps);
  const float rx = rsqrtf(sx / static_cast<float>(hidden) + eps);

  float dot = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kPleThreads) {
    const float kn = round_bf16_f(__bfloat162float(K[group + d]) * rk * nk[d]);
    const float qn = round_bf16_f(X[group + d] * rx * nq[d]);
    dot = fmaf(kn, qn, dot);
  }
  dot = ple_block_sum(dot, smem0);

  float g = dot * rsqrtf(static_cast<float>(hidden));
  g = (g == 0.f) ? 0.f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
  const float sig = sigmoid_f(g);

  const __nv_bfloat16* vt = V + static_cast<std::int64_t>(t) * hidden;
  float sg = 0.f;
  for (int d = threadIdx.x; d < hidden; d += kPleThreads) {
    const float gv = round_bf16_f(sig * __bfloat162float(vt[d]));
    sg = fmaf(gv, gv, sg);
  }
  sg = ple_block_sum(sg, smem0);
  const float rc = rsqrtf(sg / static_cast<float>(hidden) + eps);
  for (int d = threadIdx.x; d < hidden; d += kPleThreads) {
    const float gv = round_bf16_f(sig * __bfloat162float(vt[d]));
    c_scratch[group + d] = __float2bfloat16_rn(gv * rc * nc[d]);
  }
  if (threadIdx.x == 0) sig_scratch[static_cast<std::int64_t>(t) * streams + s] = sig;
}

__device__ __forceinline__ void bf16x4_to_f4(const uint2& packed, float (&out)[4]) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
  const float2 f0 = __bfloat1622float2(pairs[0]);
  const float2 f1 = __bfloat1622float2(pairs[1]);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

// Phase 2 fast path: coalesced float4 X load/store (512 B/warp) + uint2 V/c_scratch loads +
// L2 evict-first streaming on prefill (T > 16) so `c_scratch` stays hot in L2!
// Valid when `hidden % 4 == 0` and `taps == 4`.
template <bool Streaming>
__global__ void __launch_bounds__(kPleThreads)
    ple_conv_vec4_kernel(float* __restrict__ X, const __nv_bfloat16* __restrict__ V,
                         const float* __restrict__ conv_w,
                         const __nv_bfloat16* __restrict__ conv_state,
                         const __nv_bfloat16* __restrict__ c_scratch,
                         const float* __restrict__ sig_scratch, int T, int hidden, int streams,
                         int dilation) {
  const int stream_hidden = streams * hidden;
  const int quads_per_tok = stream_hidden >> 2;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * quads_per_tok) return;
  const int t = static_cast<int>(idx / quads_per_tok);
  const int quad = static_cast<int>(idx - static_cast<std::int64_t>(t) * quads_per_tok);
  const int ch0 = quad << 2;
  const int s = ch0 / hidden;
  const int d0 = ch0 - s * hidden;
  const int history = 3 * dilation;

  const float sig = sig_scratch[static_cast<std::int64_t>(t) * streams + s];
  const std::uint64_t pol = Streaming ? l2_evict_first_policy() : 0ull;
  const void* v_ptr = V + static_cast<std::int64_t>(t) * hidden + d0;
  const uint2 v_raw = Streaming ? ldg_stream_u2(v_ptr, pol) : *reinterpret_cast<const uint2*>(v_ptr);
  float v[4];
  bf16x4_to_f4(v_raw, v);

  float taps_v[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int p = t - history + j * dilation;
    const __nv_bfloat16* src =
        (p >= 0) ? (c_scratch + static_cast<std::int64_t>(p) * stream_hidden)
                 : (conv_state + static_cast<std::int64_t>(history + p) * stream_hidden);
    bf16x4_to_f4(*reinterpret_cast<const uint2*>(src + ch0), taps_v[j]);
  }

  float* x_ptr = X + static_cast<std::int64_t>(t) * stream_hidden + ch0;
  float4 xv;
  if constexpr (Streaming) {
    const uint4 raw = ldg_stream_u4(x_ptr, pol);
    xv = *reinterpret_cast<const float4*>(&raw);
  } else {
    xv = *reinterpret_cast<const float4*>(x_ptr);
  }
  float x[4] = {xv.x, xv.y, xv.z, xv.w};

  const float4* wv = reinterpret_cast<const float4*>(conv_w) + ch0;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float4 wt = wv[e];
    float acc = 0.f;
    acc = fmaf(wt.x, taps_v[0][e], acc);
    acc = fmaf(wt.y, taps_v[1][e], acc);
    acc = fmaf(wt.z, taps_v[2][e], acc);
    acc = fmaf(wt.w, taps_v[3][e], acc);
    const float gv = round_bf16_f(sig * v[e]);
    x[e] += gv + silu_f(acc);
  }

  const float4 out_v = make_float4(x[0], x[1], x[2], x[3]);
  if constexpr (Streaming) {
    stg_stream_u4(x_ptr, *reinterpret_cast<const uint4*>(&out_v), pol);
  } else {
    *reinterpret_cast<float4*>(x_ptr) = out_v;
  }
}

// Phase 2 dynamic scalar fallback for exotic hidden/taps shapes.
__global__ void ple_conv_scalar_kernel(float* __restrict__ X, const __nv_bfloat16* __restrict__ V,
                                       const float* __restrict__ conv_w,
                                       const __nv_bfloat16* __restrict__ conv_state,
                                       const __nv_bfloat16* __restrict__ c_scratch,
                                       const float* __restrict__ sig_scratch, int T, int hidden,
                                       int streams, int taps, int dilation) {
  const std::int64_t stream_hidden = static_cast<std::int64_t>(streams) * hidden;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * stream_hidden) return;
  const int t = static_cast<int>(idx / stream_hidden);
  const int ch = static_cast<int>(idx - static_cast<std::int64_t>(t) * stream_hidden);
  const int s = ch / hidden;
  const int d = ch - s * hidden;

  const int history = (taps - 1) * dilation;
  const float sig = sig_scratch[static_cast<std::int64_t>(t) * streams + s];
  const float gv = round_bf16_f(sig * __bfloat162float(V[static_cast<std::int64_t>(t) * hidden + d]));

  float acc = 0.f;
  const float* cw = conv_w + static_cast<std::int64_t>(ch) * taps;
  for (int j = 0; j < taps; ++j) {
    const int p = t - history + j * dilation;
    const __nv_bfloat16 val =
        (p >= 0) ? c_scratch[static_cast<std::int64_t>(p) * stream_hidden + ch]
                 : conv_state[static_cast<std::int64_t>(history + p) * stream_hidden + ch];
    acc = fmaf(cw[j], __bfloat162float(val), acc);
  }
  X[idx] += gv + silu_f(acc);
}

// Phase 3 vectorized: shift conv_state in place by T committed rows (8 BF16 elements / thread).
__global__ void ple_commit_state_vec8_kernel(__nv_bfloat16* __restrict__ conv_state,
                                             const __nv_bfloat16* __restrict__ c_scratch, int T,
                                             int stream_hidden, int history) {
  const int chunk = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int chunks = stream_hidden >> 3;
  if (chunk >= chunks) return;
  const int ch0 = chunk << 3;
  for (int i = 0; i < history; ++i) {
    const int j = T + i;
    const uint4 val =
        (j < history)
            ? *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>(j) * stream_hidden + ch0)
            : *reinterpret_cast<const uint4*>(c_scratch + static_cast<std::int64_t>(j - history) * stream_hidden + ch0);
    *reinterpret_cast<uint4*>(conv_state + static_cast<std::int64_t>(i) * stream_hidden + ch0) = val;
  }
}

__global__ void ple_commit_state_scalar_kernel(__nv_bfloat16* __restrict__ conv_state,
                                               const __nv_bfloat16* __restrict__ c_scratch, int T,
                                               int stream_hidden, int history) {
  const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch >= stream_hidden) return;
  for (int i = 0; i < history; ++i) {
    const int j = T + i;
    const __nv_bfloat16 v =
        (j < history) ? conv_state[static_cast<std::int64_t>(j) * stream_hidden + ch]
                      : c_scratch[static_cast<std::int64_t>(j - history) * stream_hidden + ch];
    conv_state[static_cast<std::int64_t>(i) * stream_hidden + ch] = v;
  }
}

}  // namespace

void ple_quantize_row_fp8_to_int4(const std::uint8_t* src_fp8, std::int32_t head_dim,
                                  std::uint8_t* dst_int4) noexcept {
  const auto& luts = fp8_host_luts();
  const int groups = head_dim >> 4;
  std::uint8_t* scales = dst_int4 + (head_dim >> 1);
  for (int g = 0; g < groups; ++g) {
    const std::uint8_t* s = src_fp8 + g * 16;
    std::uint8_t amax_u7 = 0;
    for (int j = 0; j < 16; ++j) {
      const std::uint8_t u = s[j] & 0x7Fu;
      if (u != 0x7Fu && u > amax_u7) amax_u7 = u;
    }
    scales[g] = amax_u7;
    const float inv = luts.inv_step[amax_u7];
    std::uint8_t* d = dst_int4 + g * 8;
    if (amax_u7 == 0) {
      std::memset(d, 0x88, 8);
      continue;
    }
    for (int j = 0; j < 8; ++j) {
      int q0 = static_cast<int>(std::floor(luts.fval[s[2 * j + 0]] * inv));
      int q1 = static_cast<int>(std::floor(luts.fval[s[2 * j + 1]] * inv));
      q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
      q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
      d[j] = static_cast<std::uint8_t>((q0 + 8) | ((q1 + 8) << 4));
    }
  }
}

PleNgramHistory PleNgramHistory::advanced(const std::int32_t* tokens, std::int32_t n) const noexcept {
  PleNgramHistory h = *this;
  if (n >= 2) {
    h.prev2 = tokens[n - 2];
    h.prev1 = tokens[n - 1];
  } else if (n == 1) {
    h.prev2 = h.prev1;
    h.prev1 = tokens[0];
  }
  return h;
}

void ple_compute_row_ids(const PleNgramParams& p, const std::int32_t* tokens, std::int32_t T,
                         const PleNgramHistory& history, std::uint32_t* out_rows) {
  const std::int64_t eos = p.eos_token;
  const int nh_per = p.heads_per_ngram;
  const int nh_tot = (p.ngram_size - 1) * nh_per;
  std::int64_t x1 = history.prev1, x2 = history.prev2;
  for (int t = 0; t < T; ++t) {
    const std::int64_t x0 = tokens[t];
    const std::int64_t h2 = (x1 == eos) ? eos : x2;
    const std::uint64_t mixed2 =
        static_cast<std::uint64_t>(x0 * p.multipliers[0]) ^ static_cast<std::uint64_t>(x1 * p.multipliers[1]);
    const std::uint64_t mixed3 = mixed2 ^ static_cast<std::uint64_t>(h2 * p.multipliers[2]);
    std::uint32_t* o = out_rows + static_cast<std::size_t>(t) * nh_tot;
    for (int h = 0; h < nh_per; ++h) {
      o[h] = static_cast<std::uint32_t>(mixed2 % static_cast<std::uint64_t>(p.head_sizes[h]) +
                                        static_cast<std::uint64_t>(p.head_offsets[h]));
    }
    if (p.ngram_size >= 3) {
      for (int h = nh_per; h < nh_tot; ++h) {
        o[h] = static_cast<std::uint32_t>(mixed3 % static_cast<std::uint64_t>(p.head_sizes[h]) +
                                          static_cast<std::uint64_t>(p.head_offsets[h]));
      }
    }
    x2 = x1;
    x1 = x0;
  }
}

void ple_dequant_fp8(const std::uint8_t* raw_fp8, float scale, std::int32_t T,
                     std::int32_t ple_dim, __nv_bfloat16* out_bf16, cudaStream_t stream,
                     const std::uint32_t* ready_flag, const std::uint32_t* expected_seq) {
  const std::int64_t n = static_cast<std::int64_t>(T) * ple_dim;
  if (n <= 0) return;
  const bool vec8 = ((ple_dim & 7) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(raw_fp8) & 7u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u);
  if (vec8) {
    ple_dequant_fp8_vec8_kernel<<<static_cast<unsigned int>(T), kPleThreads, 0, stream>>>(
        raw_fp8, scale, ple_dim, out_bf16, ready_flag, expected_seq);
  } else {
    ple_dequant_fp8_scalar_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        raw_fp8, scale, n, out_bf16, ready_flag, expected_seq);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void ple_dequant_int4(const std::uint8_t* raw_int4, float scale, std::int32_t T,
                      std::int32_t total_heads, std::int32_t head_dim, __nv_bfloat16* out_bf16,
                      cudaStream_t stream, const std::uint32_t* ready_flag,
                      const std::uint32_t* expected_seq) {
  if (T <= 0 || total_heads <= 0 || head_dim <= 0) return;
  if ((head_dim & 15) != 0) {
    throw std::invalid_argument("ple_dequant_int4: head_dim must be a multiple of 16");
  }
  ple_dequant_int4_kernel<<<static_cast<unsigned int>(T), kPleThreads, 0, stream>>>(
      raw_int4, scale * (1.0f / 7.5f), total_heads, head_dim, out_bf16, ready_flag, expected_seq);
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void ple_copy_bf16(const __nv_bfloat16* raw_bf16, std::int32_t T, std::int32_t ple_dim,
                   __nv_bfloat16* out_bf16, cudaStream_t stream,
                   const std::uint32_t* ready_flag, const std::uint32_t* expected_seq) {
  const std::int64_t n = static_cast<std::int64_t>(T) * ple_dim;
  if (n <= 0) return;
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(raw_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u) &&
                         ((n & 7) == 0);
  if (aligned16) {
    const std::int64_t n_vec = n >> 3;
    ple_copy_bf16_vec_kernel<<<static_cast<int>((n_vec + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(raw_bf16), n_vec, reinterpret_cast<uint4*>(out_bf16),
        ready_flag, expected_seq);
  } else {
    ple_copy_bf16_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        raw_bf16, n, out_bf16, ready_flag, expected_seq);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_scratch, float* sig_scratch,
             std::int32_t T, std::int32_t hidden, std::int32_t streams, std::int32_t conv_taps,
             std::int32_t conv_dilation, float rms_eps, bool commit_state, cudaStream_t stream) {
  if (T <= 0) return;
  const dim3 gate_grid(streams, T);
  ple_gate_kernel<<<gate_grid, kPleThreads, 0, stream>>>(X, K, V, w, c_scratch, sig_scratch, hidden,
                                                         streams, rms_eps);
  const std::int64_t stream_hidden = static_cast<std::int64_t>(streams) * hidden;
  const bool vec4_ok = ((hidden & 3) == 0) && (conv_taps == 4) &&
                       ((reinterpret_cast<std::uintptr_t>(X) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(V) & 7u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(w.conv_w) & 15u) == 0u);
  if (vec4_ok) {
    const std::int64_t total_quads = static_cast<std::int64_t>(T) * (stream_hidden >> 2);
    const int blocks = static_cast<int>((total_quads + kPleThreads - 1) / kPleThreads);
    if (T > 16) {
      ple_conv_vec4_kernel<true><<<blocks, kPleThreads, 0, stream>>>(
          X, V, w.conv_w, conv_state, c_scratch, sig_scratch, T, hidden, streams, conv_dilation);
    } else {
      ple_conv_vec4_kernel<false><<<blocks, kPleThreads, 0, stream>>>(
          X, V, w.conv_w, conv_state, c_scratch, sig_scratch, T, hidden, streams, conv_dilation);
    }
  } else {
    const std::int64_t total = static_cast<std::int64_t>(T) * stream_hidden;
    ple_conv_scalar_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        X, V, w.conv_w, conv_state, c_scratch, sig_scratch, T, hidden, streams, conv_taps,
        conv_dilation);
  }
  if (commit_state) {
    ple_commit_state(conv_state, c_scratch, T, hidden, streams, conv_taps, conv_dilation, stream);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

void ple_commit_state(__nv_bfloat16* conv_state, const __nv_bfloat16* c_scratch, std::int32_t T,
                      std::int32_t hidden, std::int32_t streams, std::int32_t conv_taps,
                      std::int32_t conv_dilation, cudaStream_t stream) {
  if (T <= 0) return;
  const std::int64_t stream_hidden = static_cast<std::int64_t>(streams) * hidden;
  const int history = (conv_taps - 1) * conv_dilation;
  if (((stream_hidden & 7) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(conv_state) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(c_scratch) & 15u) == 0u)) {
    const int chunks = static_cast<int>(stream_hidden >> 3);
    ple_commit_state_vec8_kernel<<<(chunks + 127) / 128, 128, 0, stream>>>(
        conv_state, c_scratch, T, static_cast<int>(stream_hidden), history);
  } else {
    ple_commit_state_scalar_kernel<<<static_cast<int>((stream_hidden + 255) / 256), 256, 0, stream>>>(
        conv_state, c_scratch, T, static_cast<int>(stream_hidden), history);
  }
  QWUNNER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwunner::kernels
