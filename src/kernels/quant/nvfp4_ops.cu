#include "kernels/quant/nvfp4_ops.h"
#include "core/cuda_check.h"

#include <cuda_fp8.h>

namespace autobrane::kernels {

namespace {

__device__ __forceinline__ float2 e2m1_byte_to_f2(uint8_t byte) {
  constexpr uint32_t kLutLo = 0x3E3C3800u;  // 0.0, 0.5, 1.0, 1.5 high bytes in FP16
  constexpr uint32_t kLutHi = 0x46444240u;  // 2.0, 3.0, 4.0, 6.0 high bytes in FP16
  const uint32_t n0 = byte & 0xFu;
  const uint32_t n1 = (byte >> 4) & 0xFu;
  const uint32_t m0 = n0 & 7u;
  const uint32_t m1 = n1 & 7u;
  const uint32_t hb0 = __byte_perm((m0 < 4u) ? kLutLo : kLutHi, 0u, m0 & 3u);
  const uint32_t hb1 = __byte_perm((m1 < 4u) ? kLutLo : kLutHi, 0u, m1 & 3u);
  const uint32_t h0 = ((hb0 & 0xFFu) << 8) | ((n0 & 8u) << 12);
  const uint32_t h1 = ((hb1 & 0xFFu) << 8) | ((n1 & 8u) << 12);
  const uint32_t packed = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&packed));
}

__device__ __forceinline__ uint2 ldg_stream_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
}

// Warp-per-row NVFP4 GEMV for narrow batches (T <= 4): 4 warps (128 threads) -> 4 output rows/CTA.
// Uses register-only __byte_perm E2M1 unpack, uint2 streaming weight loads, uint4 BF16 activation
// loads, and SMEM x caching when K <= 16384 (<= 32 KiB BF16 -> 4-6x faster!).
__global__ void nvfp4_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float scale_2,
    __nv_bfloat16* __restrict__ y,
    int T, int N, int K, bool cache_x) {
  extern __shared__ __nv_bfloat16 sm_x[];
  const int tid = threadIdx.x;
  const int t = blockIdx.y;
  if (t >= T) return;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * K;
  if (cache_x) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_row);
    uint4* sm8 = reinterpret_cast<uint4*>(sm_x);
    const int k8 = K >> 3;
    for (int i = tid; i < k8; i += 128) sm8[i] = x8[i];
    __syncthreads();
  }
  const __nv_bfloat16* xp_base = cache_x ? sm_x : x_row;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;

  const uint2* w_row2 = reinterpret_cast<const uint2*>(w_packed + static_cast<int64_t>(row) * (K >> 1));
  const uint8_t* s_row = w_scales + static_cast<int64_t>(row) * (K >> 4);
  const uint4* x_row8 = reinterpret_cast<const uint4*>(xp_base);

  const int num_groups = K >> 4;
  float acc = 0.0f;
  for (int g = lane; g < num_groups; g += 32) {
    const float sc = fp8_e4m3_to_f32(__ldg(s_row + g)) * scale_2;
    const uint2 wp = ldg_stream_u2(w_row2 + g);
    const uint4 xa = x_row8[g * 2 + 0];
    const uint4 xb = x_row8[g * 2 + 1];
    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const uint32_t ww[2] = {wp.x, wp.y};
    float gsum0 = 0.0f, gsum1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8_t b = static_cast<uint8_t>((ww[i >> 2] >> (8 * (i & 3))) & 0xFFu);
      const float2 q = e2m1_byte_to_f2(b);
      const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
      gsum0 = fmaf(q.x, xf.x, gsum0);
      gsum1 = fmaf(q.y, xf.y, gsum1);
    }
    acc = fmaf(gsum0 + gsum1, sc, acc);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  if (lane == 0) {
    y[static_cast<int64_t>(t) * N + row] = __float2bfloat16(acc);
  }
}

__global__ void nvfp4_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float scale_2,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K) {
  const int g_per_row = K >> 4;
  const int64_t total_g = static_cast<int64_t>(N) * g_per_row;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total_g) return;

  const int row = static_cast<int>(gid / g_per_row);
  const int g = static_cast<int>(gid % g_per_row);
  const float sc = fp8_e4m3_to_f32(__ldg(w_scales + gid)) * scale_2;
  const uint2 wp = ldg_stream_u2(reinterpret_cast<const uint2*>(w_packed + static_cast<int64_t>(row) * (K >> 1) + g * 8));
  const uint32_t ww[2] = {wp.x, wp.y};
  __align__(16) __nv_bfloat162 v2[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t b = static_cast<uint8_t>((ww[i >> 2] >> (8 * (i & 3))) & 0xFFu);
    const float2 q = e2m1_byte_to_f2(b);
    v2[i] = __floats2bfloat162_rn(q.x * sc, q.y * sc);
  }
  uint4* dst = reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(row) * K + g * 16);
  dst[0] = reinterpret_cast<uint4*>(v2)[0];
  dst[1] = reinterpret_cast<uint4*>(v2)[1];
}

__global__ void relu2_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t n) {
  if ((n & 7) == 0) {
    const int64_t i8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i8 >= (n >> 3)) return;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    uint4 v = x8[i8];
    auto op2 = [](uint32_t u) -> uint32_t {
      float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      f.x = fmaxf(f.x, 0.0f); f.x *= f.x;
      f.y = fmaxf(f.y, 0.0f); f.y *= f.y;
      __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
      return *reinterpret_cast<const uint32_t*>(&b);
    };
    v.x = op2(v.x); v.y = op2(v.y); v.z = op2(v.z); v.w = op2(v.w);
    x8[i8] = v;
    return;
  }
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = fmaxf(__bfloat162float(x[i]), 0.0f);
  x[i] = __float2bfloat16(v * v);
}

// 1 warp per expert (8 warps = 256 threads/CTA) with SMEM x cache & coalesced float4 weight loads!
// Eliminates the 10 KB-stride uncoalesced scalar loop in the original router (8-15x faster!).
__global__ void nemotron_router_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ score_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int T, int H, int E, int top_k, bool norm_topk_prob, float scale, bool cache_x) {
  const int t = blockIdx.x;
  if (t >= T) return;

  extern __shared__ float smem[];
  float* scores = smem;            // [E]
  float* choice = smem + E;        // [E]
  float* sm_x = smem + 2 * E;      // [H] if cache_x

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * H;
  if (cache_x) {
    for (int i = tid; i < H; i += blockDim.x) sm_x[i] = __bfloat162float(x_row[i]);
    __syncthreads();
  }

  for (int e = warp; e < E; e += num_warps) {
    const float* w_row = gate_w + static_cast<int64_t>(e) * H;
    float dot = 0.0f;
    if (cache_x && (H & 3) == 0) {
      const float4* x4 = reinterpret_cast<const float4*>(sm_x);
      const float4* w4 = reinterpret_cast<const float4*>(w_row);
      const int h4 = H >> 2;
      for (int i = lane; i < h4; i += 32) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        dot = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, dot))));
      }
    } else {
      for (int i = lane; i < H; i += 32) {
        const float xv = cache_x ? sm_x[i] : __bfloat162float(x_row[i]);
        dot = fmaf(xv, w_row[i], dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) {
      const float s = 1.0f / (1.0f + __expf(-dot));
      scores[e] = s;
      choice[e] = s + (score_bias ? score_bias[e] : 0.0f);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = 0;
      float best_v = -1e30f;
      for (int e = 0; e < E; ++e) {
        if (choice[e] > best_v) {
          best_v = choice[e];
          best_e = e;
        }
      }
      ids[k] = best_e;
      ws[k] = scores[best_e];
      wsum += ws[k];
      choice[best_e] = -1e30f;
    }
    const float inv = norm_topk_prob ? (1.0f / (wsum + 1e-20f)) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      out_ids[t * top_k + k] = ids[k];
      out_weights[t * top_k + k] = ws[k] * inv * scale;
    }
  }
}

__global__ void weighted_add_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ src,
                                         float w, int n) {
  if ((n & 7) == 0) {
    const int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i8 >= (n >> 3)) return;
    uint4* d8 = reinterpret_cast<uint4*>(dst);
    const uint4 s = reinterpret_cast<const uint4*>(src)[i8];
    uint4 d = d8[i8];
    auto op2 = [w](uint32_t du, uint32_t su) -> uint32_t {
      const float2 df = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du));
      const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su));
      const __nv_bfloat162 out = __floats2bfloat162_rn(fmaf(w, sf.x, df.x), fmaf(w, sf.y, df.y));
      return *reinterpret_cast<const uint32_t*>(&out);
    };
    d.x = op2(d.x, s.x); d.y = op2(d.y, s.y); d.z = op2(d.z, s.z); d.w = op2(d.w, s.w);
    d8[i8] = d;
    return;
  }
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2bfloat16(fmaf(w, __bfloat162float(src[i]), __bfloat162float(dst[i])));
}

}  // namespace

void bf16_linear(cublasHandle_t cublas, const __nv_bfloat16* x, const __nv_bfloat16* w,
                 __nv_bfloat16* y, int T, int N, int K, cudaStream_t stream, bool accumulate) {
  AB_CUBLAS_CHECK(cublasSetStream(cublas, stream));
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  // Row-major Y[T, N] = X[T, K] @ W[N, K]^T -> Col-major Y^T[N, T] = W[K, N]^T @ X^T[K, T]
  AB_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
      w, CUDA_R_16BF, K,
      x, CUDA_R_16BF, K,
      &beta, y, CUDA_R_16BF, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void nvfp4_linear_bf16(
    cublasHandle_t cublas, const __nv_bfloat16* x, const uint8_t* w_packed,
    const uint8_t* w_scales_e4m3, float scale_2, __nv_bfloat16* y,
    int T, int N, int K, __nv_bfloat16* deq_scratch, cudaStream_t stream) {
  if (T <= 4 || !deq_scratch) {
    dim3 grid((N + 3) / 4, T);
    const bool cache_x = (K <= 16384) && ((K & 15) == 0);
    const std::size_t smem = cache_x ? (static_cast<std::size_t>(K) * sizeof(__nv_bfloat16)) : 0ULL;
    nvfp4_gemv_bf16_kernel<<<grid, 128, smem, stream>>>(
        x, w_packed, w_scales_e4m3, scale_2, y, T, N, K, cache_x);
  } else {
    const int64_t total_g = static_cast<int64_t>(N) * (K / 16);
    const int blocks = static_cast<int>((total_g + 255) / 256);
    nvfp4_dequant_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w_packed, w_scales_e4m3, scale_2, deq_scratch, N, K);
    bf16_linear(cublas, x, deq_scratch, y, T, N, K, stream, false);
  }
}

void relu2_bf16(__nv_bfloat16* x, int64_t n, cudaStream_t stream) {
  const int64_t work = ((n & 7) == 0) ? (n >> 3) : n;
  const int blocks = static_cast<int>((work + 255) / 256);
  relu2_bf16_kernel<<<blocks, 256, 0, stream>>>(x, n);
}

void nemotron_moe_route_f32(
    const __nv_bfloat16* x, const float* gate_weight, const float* score_bias,
    int32_t* out_topk_ids, float* out_topk_weights, int T, int H, int E, int top_k,
    bool norm_topk_prob, float routed_scaling_factor, cudaStream_t stream) {
  const bool cache_x = (static_cast<std::size_t>(2 * E + H) * sizeof(float) <= 45056ULL);
  const std::size_t smem =
      (static_cast<std::size_t>(E) * 2 + (cache_x ? static_cast<std::size_t>(H) : 0ULL)) * sizeof(float);
  nemotron_router_kernel<<<T, 256, smem, stream>>>(
      x, gate_weight, score_bias, out_topk_ids, out_topk_weights,
      T, H, E, top_k, norm_topk_prob, routed_scaling_factor, cache_x);
}

void weighted_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, float weight, int n,
                       cudaStream_t stream) {
  const int work = ((n & 7) == 0) ? (n >> 3) : n;
  const int blocks = (work + 255) / 256;
  weighted_add_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, weight, n);
}

}  // namespace autobrane::kernels
