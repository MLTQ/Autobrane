#include "kernels/attn/attn.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "core/cuda_check.h"

namespace whalord::kernels {

namespace {

template <typename WeightT>
__device__ __forceinline__ float load_weight_f32(const WeightT* w, int i);

template <>
__device__ __forceinline__ float load_weight_f32<float>(const float* w, int i) {
  return w[i];
}

template <>
__device__ __forceinline__ float load_weight_f32<__nv_bfloat16>(const __nv_bfloat16* w, int i) {
  return __bfloat162float(w[i]);
}

template <typename WeightT>
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const WeightT* __restrict__ weight,
    float* __restrict__ y,
    int B,
    int D,
    float eps) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<std::size_t>(b) * static_cast<std::size_t>(D);
  float* yr = y + static_cast<std::size_t>(b) * static_cast<std::size_t>(D);

  float sq = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  __shared__ float sm[8];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  if (lane == 0) sm[warp] = sq;
  __syncthreads();

  __shared__ float sm_rsq;
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += sm[w];
    sm_rsq = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float rsq = sm_rsq;

  for (int i = tid; i < D; i += 256) {
    yr[i] = xr[i] * rsq * load_weight_f32(weight, i);
  }
}

__global__ void apply_rope_tail_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int* __restrict__ positions,
    int single_pos,
    int B,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse) {
  const int half = rope_dim >> 1;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int total = B * n_heads * half;
  if (idx >= total) return;

  const int j = idx % half;
  const int rem = idx / half;
  const int h = rem % n_heads;
  const int b = rem / n_heads;

  const int pos = positions ? positions[b] : single_pos;
  const float c = cos_sin[static_cast<std::size_t>(pos) * rope_dim + 2 * j];
  const float s_raw = cos_sin[static_cast<std::size_t>(pos) * rope_dim + 2 * j + 1];
  const float s = inverse ? -s_raw : s_raw;

  float* ptr = x + (static_cast<std::size_t>(b) * n_heads + h) * head_dim + (head_dim - rope_dim);
  const float x0 = ptr[2 * j];
  const float x1 = ptr[2 * j + 1];
  ptr[2 * j] = x0 * c - x1 * s;
  ptr[2 * j + 1] = x0 * s + x1 * c;
}

__device__ __forceinline__ float bf16_u16_to_f32(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_u16(float f) {
  const std::uint32_t u = __float_as_uint(f);
  const std::uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>((u + round_bias) >> 16);
}

// Computes the `half = rope_dim/2` FP64 sincos pairs ONCE per position into SMEM (64x fewer
// 1/64-rate FP64 sincos calls on RTX 4090!) and rotates all `n_heads` using coalesced float2 I/O.
__global__ void apply_rope_tail_yarn_pos_f32_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    int pos,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse) {
  const int half = rope_dim >> 1;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float2 sm_cs[128];
  if (half <= 128) {
    if (tid < half) {
      const double ang = static_cast<double>(pos) * inv_freq[tid];
      double sd = 0.0, cd = 0.0;
      sincos(ang, &sd, &cd);
      sm_cs[tid] = make_float2(static_cast<float>(cd), inverse ? static_cast<float>(-sd) : static_cast<float>(sd));
    }
    __syncthreads();
    const int total = n_heads * half;
    const int tail_off = head_dim - rope_dim;
    for (int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid; idx < total;
         idx += static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) {
      const int j = idx % half;
      const int h = idx / half;
      const float2 cs = sm_cs[j];
      float2* ptr2 = reinterpret_cast<float2*>(x + static_cast<std::size_t>(h) * head_dim + tail_off);
      const float2 xv = ptr2[j];
      ptr2[j] = make_float2(xv.x * cs.x - xv.y * cs.y, xv.x * cs.y + xv.y * cs.x);
    }
    return;
  }
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
  const int total = n_heads * half;
  if (idx >= total) return;
  const int j = idx % half;
  const int h = idx / half;
  const double ang = static_cast<double>(pos) * inv_freq[j];
  double sd = 0.0, cd = 0.0;
  sincos(ang, &sd, &cd);
  const float c = static_cast<float>(cd);
  const float s = inverse ? static_cast<float>(-sd) : static_cast<float>(sd);
  float2* ptr2 = reinterpret_cast<float2*>(x + static_cast<std::size_t>(h) * head_dim + (head_dim - rope_dim));
  const float2 xv = ptr2[j];
  ptr2[j] = make_float2(xv.x * c - xv.y * s, xv.x * s + xv.y * c);
}

__global__ void cast_f32_to_bf16_u16_kernel(
    const float* __restrict__ src,
    std::uint16_t* __restrict__ dst,
    int N) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < N) dst[i] = f32_to_bf16_u16(src[i]);
}

__global__ void gather_bf16_rows_kernel(
    const std::uint16_t* __restrict__ src_table,
    const int* __restrict__ idxs,
    int n_rows,
    int cols,
    std::uint16_t* __restrict__ dst_contig) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_rows) return;
  const int src_row = idxs ? idxs[r] : r;
  std::uint16_t* dst = dst_contig + static_cast<std::size_t>(r) * cols;
  if (src_row < 0) {
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
      dst[c] = 0;
    }
    return;
  }
  const std::uint16_t* src = src_table + static_cast<std::size_t>(src_row) * cols;
  // Vectorized 64-bit copy (4 BF16s per thread) when cols is multiple of 4 (head_dim=512).
  if ((cols & 3) == 0) {
    const uint2* s4 = reinterpret_cast<const uint2*>(src);
    uint2* d4 = reinterpret_cast<uint2*>(dst);
    const int c4 = cols >> 2;
    for (int i = static_cast<int>(threadIdx.x); i < c4; i += static_cast<int>(blockDim.x)) {
      d4[i] = s4[i];
    }
  } else {
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
      dst[c] = src[c];
    }
  }
}

__global__ void sparse_attn_decode_bf16comp_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ window_kv,
    int win_len,
    const std::uint16_t* __restrict__ compress_kv_bf16,
    const int* __restrict__ comp_idxs,
    int comp_topk_len,
    const float* __restrict__ attn_sink,
    float* __restrict__ out,
    int n_heads,
    int head_dim,
    float softmax_scale) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm_q[512];
  __shared__ float sm_scores[1024];

  const float* qh = q + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  for (int d = tid; d < head_dim; d += 256) sm_q[d] = qh[d];
  __syncthreads();

  const int total_kv = win_len + comp_topk_len;
  const float4* q4 = reinterpret_cast<const float4*>(sm_q);
  const int d4 = head_dim >> 2;

  for (int t = warp; t < total_kv; t += 8) {
    float dot = 0.0f;
    if (t < win_len) {
      const float4* k4 = reinterpret_cast<const float4*>(
          window_kv + static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim));
      for (int i = lane; i < d4; i += 32) {
        const float4 qv = q4[i], kv = k4[i];
        dot = fmaf(qv.x, kv.x, dot);
        dot = fmaf(qv.y, kv.y, dot);
        dot = fmaf(qv.z, kv.z, dot);
        dot = fmaf(qv.w, kv.w, dot);
      }
    } else {
      const int cid = comp_idxs ? comp_idxs[t - win_len] : (t - win_len);
      if (cid < 0 || !compress_kv_bf16) {
        if (lane == 0) sm_scores[t] = -1e38f;
        continue;
      }
      const uint2* k4 = reinterpret_cast<const uint2*>(
          compress_kv_bf16 + static_cast<std::size_t>(cid) * static_cast<std::size_t>(head_dim));
      for (int i = lane; i < d4; i += 32) {
        const float4 qv = q4[i];
        const uint2 pk = k4[i];
        dot = fmaf(qv.x, bf16_u16_to_f32(static_cast<std::uint16_t>(pk.x & 0xFFFFu)), dot);
        dot = fmaf(qv.y, bf16_u16_to_f32(static_cast<std::uint16_t>(pk.x >> 16)), dot);
        dot = fmaf(qv.z, bf16_u16_to_f32(static_cast<std::uint16_t>(pk.y & 0xFFFFu)), dot);
        dot = fmaf(qv.w, bf16_u16_to_f32(static_cast<std::uint16_t>(pk.y >> 16)), dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) sm_scores[t] = dot * softmax_scale;
  }
  __syncthreads();

  __shared__ float sm_inv_sum;
  if (tid == 0) {
    float mx = -1e30f;
    for (int t = 0; t < total_kv; ++t) {
      if (sm_scores[t] > -1e35f && sm_scores[t] > mx) mx = sm_scores[t];
    }
    float sum_exp = expf(attn_sink[h] - mx);
    for (int t = 0; t < total_kv; ++t) {
      if (sm_scores[t] > -1e35f) {
        const float e = expf(sm_scores[t] - mx);
        sm_scores[t] = e;
        sum_exp += e;
      } else {
        sm_scores[t] = 0.0f;
      }
    }
    sm_inv_sum = 1.0f / sum_exp;
  }
  __syncthreads();

  const float inv_sum = sm_inv_sum;
  const int d0 = tid;
  const int d1 = tid + 256;
  float o0 = 0.0f, o1 = 0.0f;
  for (int t = 0; t < total_kv; ++t) {
    const float w = sm_scores[t];
    if (w == 0.0f) continue;
    if (t < win_len) {
      const float* kv_row = window_kv + static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
      if (d0 < head_dim) o0 = fmaf(w, kv_row[d0], o0);
      if (d1 < head_dim) o1 = fmaf(w, kv_row[d1], o1);
    } else {
      const int cid = comp_idxs ? comp_idxs[t - win_len] : (t - win_len);
      const std::uint16_t* kv_row =
          compress_kv_bf16 + static_cast<std::size_t>(cid) * static_cast<std::size_t>(head_dim);
      if (d0 < head_dim) o0 = fmaf(w, bf16_u16_to_f32(kv_row[d0]), o0);
      if (d1 < head_dim) o1 = fmaf(w, bf16_u16_to_f32(kv_row[d1]), o1);
    }
  }

  float* oh = out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  if (d0 < head_dim) oh[d0] = o0 * inv_sum;
  if (d1 < head_dim) oh[d1] = o1 * inv_sum;
}

template <int WARPS_PER_BLOCK = 4>
__global__ void indexer_score_bf16k_f32_kernel(
    const float* __restrict__ q_idx,
    const std::uint16_t* __restrict__ index_k_bf16,
    const float* __restrict__ weights,
    const std::uint8_t* __restrict__ candidates,
    float* __restrict__ scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int t = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (t >= compress_len) return;

  if (candidates && candidates[t] == 0) {
    if (lane == 0) scores_out[t] = -1e38f;
    return;
  }

  const std::uint16_t* kt = index_k_bf16 + static_cast<std::size_t>(t) * static_cast<std::size_t>(index_head_dim);
  float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    if (d < index_head_dim) kreg[j] = bf16_u16_to_f32(kt[d]);
  }

  float total_score = 0.0f;
  for (int h = 0; h < index_n_heads; ++h) {
    const float* qh = q_idx + static_cast<std::size_t>(h) * static_cast<std::size_t>(index_head_dim);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + j * 32;
      if (d < index_head_dim) dot = fmaf(qh[d], kreg[j], dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0 && dot > 0.0f) {
      total_score = fmaf(dot, weights[h], total_score);
    }
  }
  if (lane == 0) scores_out[t] = total_score;
}

// ── Per-Row Symmetric INT8 KV & Indexer Kernels (1.62 GiB for full 1M context on sidecar GPU!) ───────
__global__ void quant_row_f32_to_i8_kernel(
    const float* __restrict__ src,
    std::int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int cols) {
  __shared__ float sm[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float mx = 0.0f;
  for (int i = tid; i < cols; i += 128) {
    mx = fmaxf(mx, fabsf(src[i]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  __shared__ float sm_inv;
  if (tid == 0) {
    float gmx = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float sc = (gmx > 1e-12f) ? (gmx / 127.0f) : 1.0f;
    *dst_scale = sc;
    sm_inv = (gmx > 1e-12f) ? (127.0f / gmx) : 0.0f;
  }
  __syncthreads();
  const float inv = sm_inv;
  for (int i = tid; i < cols; i += 128) {
    const int q = __float2int_rn(fminf(fmaxf(src[i] * inv, -127.0f), 127.0f));
    dst_i8[i] = static_cast<std::int8_t>(q);
  }
}

__global__ void gather_i8_rows_kernel(
    const std::int8_t* __restrict__ src_i8,
    const float* __restrict__ src_sc,
    const int* __restrict__ idxs,
    int n_rows,
    int cols,
    std::int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_rows) return;
  const int src_row = idxs ? idxs[r] : r;
  std::int8_t* dst = dst_i8 + static_cast<std::size_t>(r) * cols;
  if (src_row < 0) {
    if (threadIdx.x == 0) dst_sc[r] = -1.0f;  // negative scale sentinel -> masked -1e38f in sparse attention!
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) dst[c] = 0;
    return;
  }
  if (threadIdx.x == 0) dst_sc[r] = src_sc[src_row];
  const std::int8_t* src = src_i8 + static_cast<std::size_t>(src_row) * cols;
  if ((cols & 15) == 0) {
    const int4* s16 = reinterpret_cast<const int4*>(src);
    int4* d16 = reinterpret_cast<int4*>(dst);
    const int c16 = cols >> 4;
    for (int i = static_cast<int>(threadIdx.x); i < c16; i += static_cast<int>(blockDim.x)) {
      d16[i] = s16[i];
    }
  } else {
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) dst[c] = src[c];
  }
}

// High-throughput 16-warp (512-thread) Flash-style INT8-compressed sparse decode attention for head_dim == 512:
// - Pass 1: 16 warps split total_kv (<= 40 rows/warp), 128-bit int4 coalesced INT8 loads!
// - Pass 2: 512-thread parallel block softmax + pre-baked inv_sum * compress_kv_sc[cid]
// - Pass 3: 16 warps split total_kv with 16 register accumulators/lane (ZERO serial 640-iter chain!)
// - Total smem = 26 KiB -> 100% occupancy on BOTH primary GPU (sm_89) and sidecar GPU (sm_75)!
__global__ void sparse_attn_decode_i8comp_512_kernel(
    const float* __restrict__ q,
    const float* __restrict__ window_kv,
    int win_len,
    const std::int8_t* __restrict__ compress_kv_i8,
    const float* __restrict__ compress_kv_sc,
    const int* __restrict__ comp_idxs,
    int comp_topk_len,
    const float* __restrict__ attn_sink,
    float* __restrict__ out,
    int n_heads,
    float softmax_scale) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..511
  const int warp = tid >> 5;                      // 0..15
  const int lane = tid & 31;                      // 0..31

  __shared__ alignas(16) float sm_q[512];
  __shared__ float sm_scores[1024];
  __shared__ int sm_cid[1024];
  __shared__ alignas(16) float sm_out[8][512];
  __shared__ float sm_red[16];
  __shared__ float sm_mx;
  __shared__ float sm_inv_sum;

  const float* qh = q + static_cast<std::size_t>(h) * 512ULL;
  sm_q[tid] = qh[tid];
  __syncthreads();

  const int total_kv = win_len + comp_topk_len;
  const float4* q4_lane = reinterpret_cast<const float4*>(sm_q) + lane * 4;
  const float4 q0 = q4_lane[0];
  const float4 q1 = q4_lane[1];
  const float4 q2 = q4_lane[2];
  const float4 q3 = q4_lane[3];

  // Pass 1A: 16 warps score FP32 sliding window KV
  for (int t = warp; t < win_len; t += 16) {
    const float4* k4 = reinterpret_cast<const float4*>(window_kv + static_cast<std::size_t>(t) * 512ULL) + lane * 4;
    const float4 k0 = k4[0], k1 = k4[1], k2 = k4[2], k3 = k4[3];
    float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
    dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
    dot = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q2.z, k2.z, fmaf(q2.w, k2.w, dot))));
    dot = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, fmaf(q3.z, k3.z, fmaf(q3.w, k3.w, dot))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) sm_scores[t] = dot * softmax_scale;
  }

  // Pass 1B: 16 warps score INT8 compressed KV using 128-bit int4 coalesced loads (16 int8s/lane!)
  for (int t = win_len + warp; t < total_kv; t += 16) {
    const int cid = comp_idxs ? comp_idxs[t - win_len] : (t - win_len);
    if (cid < 0 || !compress_kv_i8 || compress_kv_sc[cid] < 0.0f) {
      if (lane == 0) {
        sm_scores[t] = -1e38f;
        sm_cid[t] = -1;
      }
      continue;
    }
    const int4 pk = reinterpret_cast<const int4*>(compress_kv_i8 + static_cast<std::size_t>(cid) * 512ULL)[lane];
    const char4 c0 = *reinterpret_cast<const char4*>(&pk.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&pk.y);
    const char4 c2 = *reinterpret_cast<const char4*>(&pk.z);
    const char4 c3 = *reinterpret_cast<const char4*>(&pk.w);
    float dot = fmaf(q0.x, static_cast<float>(c0.x), fmaf(q0.y, static_cast<float>(c0.y),
                fmaf(q0.z, static_cast<float>(c0.z), q0.w * static_cast<float>(c0.w))));
    dot = fmaf(q1.x, static_cast<float>(c1.x), fmaf(q1.y, static_cast<float>(c1.y),
          fmaf(q1.z, static_cast<float>(c1.z), fmaf(q1.w, static_cast<float>(c1.w), dot))));
    dot = fmaf(q2.x, static_cast<float>(c2.x), fmaf(q2.y, static_cast<float>(c2.y),
          fmaf(q2.z, static_cast<float>(c2.z), fmaf(q2.w, static_cast<float>(c2.w), dot))));
    dot = fmaf(q3.x, static_cast<float>(c3.x), fmaf(q3.y, static_cast<float>(c3.y),
          fmaf(q3.z, static_cast<float>(c3.z), fmaf(q3.w, static_cast<float>(c3.w), dot))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) {
      sm_scores[t] = dot * compress_kv_sc[cid] * softmax_scale;
      sm_cid[t] = cid;
    }
  }
  __syncthreads();

  // Pass 2: 512-thread parallel numerically stable softmax with learnable attn_sink[h]
  float lmx = -1e30f;
  for (int t = tid; t < total_kv; t += 512) {
    const float sc = sm_scores[t];
    if (sc > -1e35f && sc > lmx) lmx = sc;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lmx = fmaxf(lmx, __shfl_down_sync(0xffffffffu, lmx, off));
  if (lane == 0) sm_red[warp] = lmx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 16) ? sm_red[lane] : -1e30f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) sm_mx = v;
  }
  __syncthreads();

  const float mx = sm_mx;
  float lsum = 0.0f;
  for (int t = tid; t < total_kv; t += 512) {
    const float sc = sm_scores[t];
    if (sc > -1e35f) {
      const float e = expf(sc - mx);
      sm_scores[t] = e;
      lsum += e;
    } else {
      sm_scores[t] = 0.0f;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
  if (lane == 0) sm_red[warp] = lsum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 16) ? sm_red[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sm_inv_sum = 1.0f / (v + expf(attn_sink[h] - mx));
  }
  __syncthreads();

  const float inv_sum = sm_inv_sum;
  for (int t = tid; t < total_kv; t += 512) {
    const float e = sm_scores[t];
    if (e != 0.0f) {
      float w = e * inv_sum;
      if (t >= win_len) w *= compress_kv_sc[sm_cid[t]];
      sm_scores[t] = w;
    }
  }
  __syncthreads();

  // Pass 3: 16 warps split total_kv, each lane accumulates 16 output dims in registers!
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  for (int t = warp; t < win_len; t += 16) {
    const float w = sm_scores[t];
    if (w == 0.0f) continue;
    const float4* k4 = reinterpret_cast<const float4*>(window_kv + static_cast<std::size_t>(t) * 512ULL) + lane * 4;
    const float4 v0 = k4[0], v1 = k4[1], v2 = k4[2], v3 = k4[3];
    a0 = fmaf(w, v0.x, a0); a1 = fmaf(w, v0.y, a1); a2 = fmaf(w, v0.z, a2); a3 = fmaf(w, v0.w, a3);
    a4 = fmaf(w, v1.x, a4); a5 = fmaf(w, v1.y, a5); a6 = fmaf(w, v1.z, a6); a7 = fmaf(w, v1.w, a7);
    a8 = fmaf(w, v2.x, a8); a9 = fmaf(w, v2.y, a9); a10 = fmaf(w, v2.z, a10); a11 = fmaf(w, v2.w, a11);
    a12 = fmaf(w, v3.x, a12); a13 = fmaf(w, v3.y, a13); a14 = fmaf(w, v3.z, a14); a15 = fmaf(w, v3.w, a15);
  }

  for (int t = win_len + warp; t < total_kv; t += 16) {
    const float ws = sm_scores[t];
    if (ws == 0.0f) continue;
    const int cid = sm_cid[t];
    const int4 pk = reinterpret_cast<const int4*>(compress_kv_i8 + static_cast<std::size_t>(cid) * 512ULL)[lane];
    const char4 c0 = *reinterpret_cast<const char4*>(&pk.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&pk.y);
    const char4 c2 = *reinterpret_cast<const char4*>(&pk.z);
    const char4 c3 = *reinterpret_cast<const char4*>(&pk.w);
    a0 = fmaf(ws, static_cast<float>(c0.x), a0); a1 = fmaf(ws, static_cast<float>(c0.y), a1);
    a2 = fmaf(ws, static_cast<float>(c0.z), a2); a3 = fmaf(ws, static_cast<float>(c0.w), a3);
    a4 = fmaf(ws, static_cast<float>(c1.x), a4); a5 = fmaf(ws, static_cast<float>(c1.y), a5);
    a6 = fmaf(ws, static_cast<float>(c1.z), a6); a7 = fmaf(ws, static_cast<float>(c1.w), a7);
    a8 = fmaf(ws, static_cast<float>(c2.x), a8); a9 = fmaf(ws, static_cast<float>(c2.y), a9);
    a10 = fmaf(ws, static_cast<float>(c2.z), a10); a11 = fmaf(ws, static_cast<float>(c2.w), a11);
    a12 = fmaf(ws, static_cast<float>(c3.x), a12); a13 = fmaf(ws, static_cast<float>(c3.y), a13);
    a14 = fmaf(ws, static_cast<float>(c3.z), a14); a15 = fmaf(ws, static_cast<float>(c3.w), a15);
  }

  // Two-step 16->8->1 warp reduction into sm_out[8][512]
  if (warp < 8) {
    float4* dst4 = reinterpret_cast<float4*>(&sm_out[warp][lane * 16]);
    dst4[0] = make_float4(a0, a1, a2, a3);
    dst4[1] = make_float4(a4, a5, a6, a7);
    dst4[2] = make_float4(a8, a9, a10, a11);
    dst4[3] = make_float4(a12, a13, a14, a15);
  }
  __syncthreads();
  if (warp >= 8) {
    float4* dst4 = reinterpret_cast<float4*>(&sm_out[warp - 8][lane * 16]);
    float4 d0 = dst4[0], d1 = dst4[1], d2 = dst4[2], d3 = dst4[3];
    dst4[0] = make_float4(d0.x + a0, d0.y + a1, d0.z + a2, d0.w + a3);
    dst4[1] = make_float4(d1.x + a4, d1.y + a5, d1.z + a6, d1.w + a7);
    dst4[2] = make_float4(d2.x + a8, d2.y + a9, d2.z + a10, d2.w + a11);
    dst4[3] = make_float4(d3.x + a12, d3.y + a13, d3.z + a14, d3.w + a15);
  }
  __syncthreads();

  float* oh = out + static_cast<std::size_t>(h) * 512ULL;
  oh[tid] = (sm_out[0][tid] + sm_out[1][tid]) + (sm_out[2][tid] + sm_out[3][tid]) +
            (sm_out[4][tid] + sm_out[5][tid]) + (sm_out[6][tid] + sm_out[7][tid]);
}

__global__ void sparse_attn_decode_i8comp_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ window_kv,
    int win_len,
    const std::int8_t* __restrict__ compress_kv_i8,
    const float* __restrict__ compress_kv_sc,
    const int* __restrict__ comp_idxs,
    int comp_topk_len,
    const float* __restrict__ attn_sink,
    float* __restrict__ out,
    int n_heads,
    int head_dim,
    float softmax_scale) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm_q[512];
  __shared__ float sm_scores[1024];

  const float* qh = q + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  for (int d = tid; d < head_dim; d += 256) sm_q[d] = qh[d];
  __syncthreads();

  const int total_kv = win_len + comp_topk_len;
  const float4* q4 = reinterpret_cast<const float4*>(sm_q);
  const int d4 = head_dim >> 2;

  for (int t = warp; t < total_kv; t += 8) {
    float dot = 0.0f;
    float rscale = 1.0f;
    if (t < win_len) {
      const float4* k4 = reinterpret_cast<const float4*>(
          window_kv + static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim));
      for (int i = lane; i < d4; i += 32) {
        const float4 qv = q4[i], kv = k4[i];
        dot = fmaf(qv.x, kv.x, dot);
        dot = fmaf(qv.y, kv.y, dot);
        dot = fmaf(qv.z, kv.z, dot);
        dot = fmaf(qv.w, kv.w, dot);
      }
    } else {
      const int cid = comp_idxs ? comp_idxs[t - win_len] : (t - win_len);
      if (cid < 0 || !compress_kv_i8 || compress_kv_sc[cid] < 0.0f) {
        if (lane == 0) sm_scores[t] = -1e38f;
        continue;
      }
      rscale = compress_kv_sc[cid];
      const char4* k4 = reinterpret_cast<const char4*>(
          compress_kv_i8 + static_cast<std::size_t>(cid) * static_cast<std::size_t>(head_dim));
      for (int i = lane; i < d4; i += 32) {
        const float4 qv = q4[i];
        const char4 pk = k4[i];
        dot = fmaf(qv.x, static_cast<float>(pk.x), dot);
        dot = fmaf(qv.y, static_cast<float>(pk.y), dot);
        dot = fmaf(qv.z, static_cast<float>(pk.z), dot);
        dot = fmaf(qv.w, static_cast<float>(pk.w), dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) sm_scores[t] = dot * rscale * softmax_scale;
  }
  __syncthreads();

  __shared__ float sm_inv_sum;
  if (tid == 0) {
    float mx = -1e30f;
    for (int t = 0; t < total_kv; ++t) {
      if (sm_scores[t] > -1e35f && sm_scores[t] > mx) mx = sm_scores[t];
    }
    float sum_exp = expf(attn_sink[h] - mx);
    for (int t = 0; t < total_kv; ++t) {
      if (sm_scores[t] > -1e35f) {
        const float e = expf(sm_scores[t] - mx);
        sm_scores[t] = e;
        sum_exp += e;
      } else {
        sm_scores[t] = 0.0f;
      }
    }
    sm_inv_sum = 1.0f / sum_exp;
  }
  __syncthreads();

  const float inv_sum = sm_inv_sum;
  const int d0 = tid;
  const int d1 = tid + 256;
  float o0 = 0.0f, o1 = 0.0f;
  for (int t = 0; t < total_kv; ++t) {
    const float w = sm_scores[t];
    if (w == 0.0f) continue;
    if (t < win_len) {
      const float* kv_row = window_kv + static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
      if (d0 < head_dim) o0 = fmaf(w, kv_row[d0], o0);
      if (d1 < head_dim) o1 = fmaf(w, kv_row[d1], o1);
    } else {
      const int cid = comp_idxs ? comp_idxs[t - win_len] : (t - win_len);
      const float ws = w * compress_kv_sc[cid];
      const std::int8_t* kv_row =
          compress_kv_i8 + static_cast<std::size_t>(cid) * static_cast<std::size_t>(head_dim);
      if (d0 < head_dim) o0 = fmaf(ws, static_cast<float>(kv_row[d0]), o0);
      if (d1 < head_dim) o1 = fmaf(ws, static_cast<float>(kv_row[d1]), o1);
    }
  }

  float* oh = out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  if (d0 < head_dim) oh[d0] = o0 * inv_sum;
  if (d1 < head_dim) oh[d1] = o1 * inv_sum;
}

template <int WARPS_PER_BLOCK = 4>
__global__ void indexer_score_i8k_f32_kernel(
    const float* __restrict__ q_idx,
    const std::int8_t* __restrict__ index_k_i8,
    const float* __restrict__ index_k_sc,
    const float* __restrict__ weights,
    const std::uint8_t* __restrict__ candidates,
    float* __restrict__ scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int t = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (t >= compress_len) return;

  if (candidates && candidates[t] == 0) {
    if (lane == 0) scores_out[t] = -1e38f;
    return;
  }

  const float sc = index_k_sc[t];
  const std::int8_t* kt = index_k_i8 + static_cast<std::size_t>(t) * static_cast<std::size_t>(index_head_dim);
  float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    if (d < index_head_dim) kreg[j] = static_cast<float>(kt[d]) * sc;
  }

  float total_score = 0.0f;
  for (int h = 0; h < index_n_heads; ++h) {
    const float* qh = q_idx + static_cast<std::size_t>(h) * static_cast<std::size_t>(index_head_dim);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + j * 32;
      if (d < index_head_dim) dot = fmaf(qh[d], kreg[j], dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0 && dot > 0.0f) {
      total_score = fmaf(dot, weights[h], total_score);
    }
  }
  if (lane == 0) scores_out[t] = total_score;
}

// High-throughput DeepSeek-V4.1 latent sparse decode attention: 1 CTA (256 threads = 8 warps) per head.
// Pass 1: all 8 warps score 8 KV slots in parallel (ZERO __syncthreads() inside the loop!).
// Pass 2: numerically stable softmax with learnable attn_sink[h].
// Pass 3: coalesced weighted value accumulation across head_dim=512 (2 dims/thread).
__global__ void sparse_attn_decode_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ window_kv,
    int win_len,
    const float* __restrict__ compress_kv,
    const int* __restrict__ comp_idxs,
    int comp_topk_len,
    const float* __restrict__ attn_sink,
    float* __restrict__ out,
    int n_heads,
    int head_dim,
    float softmax_scale) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm_q[512];
  __shared__ float sm_scores[1024];

  const float* qh = q + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  for (int d = tid; d < head_dim; d += 256) sm_q[d] = qh[d];
  __syncthreads();

  const int total_kv = win_len + comp_topk_len;

  // Pass 1: 8 warps score 8 KV tokens concurrently with ZERO barriers inside the loop!
  for (int t = warp; t < total_kv; t += 8) {
    const float* kv_row = nullptr;
    if (t < win_len) {
      kv_row = window_kv + static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
    } else {
      const int cid = comp_idxs[t - win_len];
      if (cid >= 0 && compress_kv) {
        kv_row = compress_kv + static_cast<std::size_t>(cid) * static_cast<std::size_t>(head_dim);
      }
    }
    if (!kv_row) {
      if (lane == 0) sm_scores[t] = -1e38f;
      continue;
    }
    float dot = 0.0f;
    // head_dim=512 -> 16 floats/lane (4 x float4 coalesced!)
    const float4* q4 = reinterpret_cast<const float4*>(sm_q);
    const float4* k4 = reinterpret_cast<const float4*>(kv_row);
    const int d4 = head_dim >> 2;
    for (int i = lane; i < d4; i += 32) {
      const float4 qv = q4[i], kv = k4[i];
      dot = fmaf(qv.x, kv.x, dot);
      dot = fmaf(qv.y, kv.y, dot);
      dot = fmaf(qv.z, kv.z, dot);
      dot = fmaf(qv.w, kv.w, dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) sm_scores[t] = dot * softmax_scale;
  }
  __syncthreads();

  // Pass 2: Numerically stable softmax with DeepSeek-V4.1 learnable attn_sink[h].
  __shared__ float sm_inv_sum;
  if (tid == 0) {
    float mx = -1e30f;
    for (int t = 0; t < total_kv; ++t) {
      if (sm_scores[t] > -1e35f && sm_scores[t] > mx) mx = sm_scores[t];
    }
    float sum_exp = expf(attn_sink[h] - mx);
    for (int t = 0; t < total_kv; ++t) {
      if (sm_scores[t] > -1e35f) {
        const float e = expf(sm_scores[t] - mx);
        sm_scores[t] = e;
        sum_exp += e;
      } else {
        sm_scores[t] = 0.0f;
      }
    }
    sm_inv_sum = 1.0f / sum_exp;
  }
  __syncthreads();

  // Pass 3: Weighted value accumulation (V == KV in DeepSeek-V4.1 latent attention!).
  const float inv_sum = sm_inv_sum;
  const int d0 = tid;
  const int d1 = tid + 256;
  float o0 = 0.0f, o1 = 0.0f;
  for (int t = 0; t < total_kv; ++t) {
    const float w = sm_scores[t];
    if (w == 0.0f) continue;
    const float* kv_row = (t < win_len)
                              ? (window_kv + static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim))
                              : (compress_kv + static_cast<std::size_t>(comp_idxs[t - win_len]) * static_cast<std::size_t>(head_dim));
    if (d0 < head_dim) o0 = fmaf(w, kv_row[d0], o0);
    if (d1 < head_dim) o1 = fmaf(w, kv_row[d1], o1);
  }

  float* oh = out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  if (d0 < head_dim) oh[d0] = o0 * inv_sum;
  if (d1 < head_dim) oh[d1] = o1 * inv_sum;
}

// 1 warp per compressed position t in [0, compress_len), 4 warps/CTA.
template <int WARPS_PER_BLOCK = 4>
__global__ void indexer_score_f32_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ index_k,
    const float* __restrict__ weights,
    const std::uint8_t* __restrict__ candidates,
    float* __restrict__ scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int t = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (t >= compress_len) return;

  if (candidates && candidates[t] == 0) {
    if (lane == 0) scores_out[t] = -1e38f;
    return;
  }

  const float* kt = index_k + static_cast<std::size_t>(t) * static_cast<std::size_t>(index_head_dim);
  // Load kt[0..127] into 4 registers per lane (index_head_dim == 128).
  float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    if (d < index_head_dim) kreg[j] = kt[d];
  }

  float total_score = 0.0f;
  for (int h = 0; h < index_n_heads; ++h) {
    const float* qh = q_idx + static_cast<std::size_t>(h) * static_cast<std::size_t>(index_head_dim);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + j * 32;
      if (d < index_head_dim) dot = fmaf(qh[d], kreg[j], dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0 && dot > 0.0f) {
      total_score = fmaf(dot, weights[h], total_score);
    }
  }
  if (lane == 0) scores_out[t] = total_score;
}

__global__ void compressor_pool2_f32_kernel(
    const float* __restrict__ kv0,
    const float* __restrict__ kv1,
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    float* __restrict__ out,
    int head_dim) {
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (d >= head_dim) return;
  const float a = s0[d], b = s1[d];
  const float mx = fmaxf(a, b);
  const float ea = expf(a - mx);
  const float eb = expf(b - mx);
  const float inv = 1.0f / (ea + eb);
  out[d] = (kv0[d] * ea + kv1[d] * eb) * inv;
}

__device__ __forceinline__ std::uint32_t float_to_sortable_u32(float f) {
  const std::uint32_t u = __float_as_uint(f);
  const std::uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ int block_excl_scan_256(int val, int* sm_warp_sums, int& total_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int x = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += n;
  }
  if (lane == 31) sm_warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int wv = (lane < 8) ? sm_warp_sums[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, wv, off);
      if (lane >= off) wv += n;
    }
    if (lane < 8) sm_warp_sums[lane] = wv;
  }
  __syncthreads();
  total_out = sm_warp_sums[7];
  const int warp_base = (warp > 0) ? sm_warp_sums[warp - 1] : 0;
  return warp_base + (x - val);
}

// Zero-sync 100% on-GPU exact top-k selector using 8-pass 4-bit radix threshold selection!
// Emits top-k active indices in strictly ascending index order (with deterministic lowest-index
// tie-breaking) and pads any unused slots with -1. Eliminates 256-1,024 CPU sync stalls/chunk!
__global__ void indexer_select_topk_gpu_kernel(
    const float* __restrict__ scores,
    int compress_len,
    int topk,
    int* __restrict__ topk_idxs_out) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = 256;
  const int k_cap = (topk < compress_len) ? topk : compress_len;

  __shared__ int sm_hist[16];
  __shared__ int sm_warp[8];
  __shared__ std::uint32_t sm_prefix;
  __shared__ int sm_rem_k;
  __shared__ int sm_active_total;

  // Partition [0, compress_len) into 256 contiguous chunks so Pass B writes indices in exact ascending order!
  const int chunk = (compress_len + kThreads - 1) / kThreads;
  const int t0 = tid * chunk;
  const int t1 = (t0 + chunk < compress_len) ? (t0 + chunk) : compress_len;

  int my_act = 0;
  for (int t = t0; t < t1; ++t) {
    if (scores[t] > -1e35f) ++my_act;
  }
  int tot_act = 0;
  const int my_act_off = block_excl_scan_256(my_act, sm_warp, tot_act);
  if (tid == 0) sm_active_total = tot_act;
  __syncthreads();
  tot_act = sm_active_total;

  if (tot_act <= k_cap) {
    // All active entries fit directly in topk -> emit in ascending order and pad with -1!
    int dst = my_act_off;
    for (int t = t0; t < t1; ++t) {
      if (scores[t] > -1e35f) topk_idxs_out[dst++] = t;
    }
    for (int i = tot_act + tid; i < k_cap; i += kThreads) topk_idxs_out[i] = -1;
    return;
  }

  // Exact 8-pass 4-bit radix select for the k_cap-th largest active score (MSB -> LSB).
  if (tid == 0) {
    sm_prefix = 0u;
    sm_rem_k = k_cap;
  }
  __syncthreads();

  for (int pass = 0; pass < 8; ++pass) {
    const int shift = 28 - pass * 4;
    const std::uint32_t prefix = sm_prefix;
    const std::uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 4));

    if (tid < 16) sm_hist[tid] = 0;
    __syncthreads();

    int lh[16];
#pragma unroll
    for (int b = 0; b < 16; ++b) lh[b] = 0;

    for (int t = tid; t < compress_len; t += kThreads) {
      const float v = scores[t];
      if (v <= -1e35f) continue;
      const std::uint32_t key = float_to_sortable_u32(v);
      if ((key & prefix_mask) == prefix) {
        ++lh[(key >> shift) & 15u];
      }
    }
#pragma unroll
    for (int b = 0; b < 16; ++b) {
      if (lh[b]) atomicAdd(&sm_hist[b], lh[b]);
    }
    __syncthreads();

    if (tid == 0) {
      int rem = sm_rem_k;
      std::uint32_t chosen = 0u;
      for (int b = 15; b >= 0; --b) {
        const int cnt = sm_hist[b];
        if (rem > cnt) {
          rem -= cnt;
        } else {
          chosen = static_cast<std::uint32_t>(b);
          break;
        }
      }
      sm_rem_k = rem;
      sm_prefix = prefix | (chosen << shift);
    }
    __syncthreads();
  }

  const std::uint32_t thresh = sm_prefix;

  // Count strictly-greater and equal-to-threshold entries per contiguous chunk.
  int my_gt = 0;
  int my_eq = 0;
  for (int t = t0; t < t1; ++t) {
    const float v = scores[t];
    if (v <= -1e35f) continue;
    const std::uint32_t key = float_to_sortable_u32(v);
    if (key > thresh) ++my_gt;
    else if (key == thresh) ++my_eq;
  }

  int tot_gt = 0;
  int tot_eq = 0;
  (void)block_excl_scan_256(my_gt, sm_warp, tot_gt);
  const int my_eq_off = block_excl_scan_256(my_eq, sm_warp, tot_eq);
  const int ties_allowed = (k_cap > tot_gt) ? (k_cap - tot_gt) : 0;
  int my_eq_take = ties_allowed - my_eq_off;
  if (my_eq_take < 0) my_eq_take = 0;
  if (my_eq_take > my_eq) my_eq_take = my_eq;

  int tot_emit = 0;
  int dst = block_excl_scan_256(my_gt + my_eq_take, sm_warp, tot_emit);

  int eq_left = my_eq_take;
  for (int t = t0; t < t1; ++t) {
    const float v = scores[t];
    if (v <= -1e35f) continue;
    const std::uint32_t key = float_to_sortable_u32(v);
    if (key > thresh) {
      topk_idxs_out[dst++] = t;
    } else if (key == thresh && eq_left > 0) {
      topk_idxs_out[dst++] = t;
      --eq_left;
    }
  }
  for (int i = tot_emit + tid; i < k_cap; i += kThreads) topk_idxs_out[i] = -1;
}

__global__ void indexer_block_max_kernel(
    const float* __restrict__ scores,
    float* __restrict__ blk_scores,
    int compress_len,
    int block_size,
    int num_blocks) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= num_blocks) return;
  if (b == num_blocks - 1) {
    if (threadIdx.x == 0) blk_scores[b] = 1e38f;
    return;
  }
  const int s = b * block_size;
  const int e = (s + block_size < compress_len) ? (s + block_size) : compress_len;
  float mx = -1e38f;
  for (int t = s + static_cast<int>(threadIdx.x); t < e; t += static_cast<int>(blockDim.x)) {
    const float v = scores[t];
    if (v > mx) mx = v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
  __shared__ float sm[4];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (static_cast<int>(blockDim.x) + 31) >> 5;
    float gmx = sm[0];
    for (int w = 1; w < nw; ++w) gmx = fmaxf(gmx, sm[w]);
    blk_scores[b] = gmx;
  }
}

__global__ void indexer_mark_candidate_blocks_gpu_kernel(
    const float* __restrict__ blk_scores,
    int num_blocks,
    int keep_b,
    int block_size,
    int compress_len,
    std::uint8_t* __restrict__ candidates_out) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = 256;

  __shared__ int sm_hist[16];
  __shared__ int sm_warp[8];
  __shared__ std::uint32_t sm_prefix;
  __shared__ int sm_rem_k;

  if (tid == 0) {
    sm_prefix = 0u;
    sm_rem_k = keep_b;
  }
  __syncthreads();

  for (int pass = 0; pass < 8; ++pass) {
    const int shift = 28 - pass * 4;
    const std::uint32_t prefix = sm_prefix;
    const std::uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 4));
    if (tid < 16) sm_hist[tid] = 0;
    __syncthreads();

    int lh[16];
#pragma unroll
    for (int b = 0; b < 16; ++b) lh[b] = 0;

    for (int b = tid; b < num_blocks; b += kThreads) {
      const float v = blk_scores[b];
      if (v <= -1e35f) continue;
      const std::uint32_t key = float_to_sortable_u32(v);
      if ((key & prefix_mask) == prefix) ++lh[(key >> shift) & 15u];
    }
#pragma unroll
    for (int b = 0; b < 16; ++b) {
      if (lh[b]) atomicAdd(&sm_hist[b], lh[b]);
    }
    __syncthreads();

    if (tid == 0) {
      int rem = sm_rem_k;
      std::uint32_t chosen = 0u;
      for (int b = 15; b >= 0; --b) {
        const int cnt = sm_hist[b];
        if (rem > cnt) {
          rem -= cnt;
        } else {
          chosen = static_cast<std::uint32_t>(b);
          break;
        }
      }
      sm_rem_k = rem;
      sm_prefix = prefix | (chosen << shift);
    }
    __syncthreads();
  }

  const std::uint32_t thresh = sm_prefix;
  const int chunk = (num_blocks + kThreads - 1) / kThreads;
  const int b0 = tid * chunk;
  const int b1 = (b0 + chunk < num_blocks) ? (b0 + chunk) : num_blocks;

  int my_gt = 0, my_eq = 0;
  for (int b = b0; b < b1; ++b) {
    const float v = blk_scores[b];
    if (v <= -1e35f) continue;
    const std::uint32_t key = float_to_sortable_u32(v);
    if (key > thresh) ++my_gt;
    else if (key == thresh) ++my_eq;
  }
  int tot_gt = 0, tot_eq = 0;
  (void)block_excl_scan_256(my_gt, sm_warp, tot_gt);
  const int my_eq_off = block_excl_scan_256(my_eq, sm_warp, tot_eq);
  const int ties_allowed = (keep_b > tot_gt) ? (keep_b - tot_gt) : 0;
  int eq_left = ties_allowed - my_eq_off;
  if (eq_left < 0) eq_left = 0;
  if (eq_left > my_eq) eq_left = my_eq;

  for (int b = b0; b < b1; ++b) {
    const float v = blk_scores[b];
    bool keep = false;
    if (v > -1e35f) {
      const std::uint32_t key = float_to_sortable_u32(v);
      if (key > thresh) {
        keep = true;
      } else if (key == thresh && eq_left > 0) {
        keep = true;
        --eq_left;
      }
    }
    const int s = b * block_size;
    const int e = (s + block_size < compress_len) ? (s + block_size) : compress_len;
    const std::uint8_t flag = keep ? 1u : 0u;
    for (int t = s; t < e; ++t) candidates_out[t] = flag;
  }
}

struct IndexerBlockScratch {
  float* d_blk_scores = nullptr;
  std::size_t cap = 0;
  int dev_id = -1;
  std::uint64_t epoch = 0;
  ~IndexerBlockScratch() {
    if (dev_id >= 0 && epoch == ::whalord::cuda_context_epoch() && d_blk_scores) {
      int prev = 0;
      cudaGetDevice(&prev);
      cudaSetDevice(dev_id);
      cudaFree(d_blk_scores);
      cudaSetDevice(prev);
    }
  }
  void ensure(std::size_t n, int dev) {
    const std::uint64_t cur_epoch = ::whalord::cuda_context_epoch();
    if (epoch != cur_epoch) {
      d_blk_scores = nullptr;
      cap = 0;
      dev_id = -1;
      epoch = cur_epoch;
    }
    if (n <= cap && dev == dev_id) return;
    if (d_blk_scores) cudaFree(d_blk_scores);
    dev_id = dev;
    cap = (n > 2048) ? n : 2048;
    WHALORD_CUDA_CHECK(cudaMalloc(&d_blk_scores, cap * sizeof(float)));
  }
};

IndexerBlockScratch& indexer_block_scratch(int dev) {
  thread_local IndexerBlockScratch s[16];
  return s[dev & 15];
}

// ── Multi-SM Coalesced, Zero-Atomic Batched INT8 Indexer + Bit-Packed Candidates (8x less VRAM!) ─
template <int WARPS_PER_BLOCK = 4>
__global__ void indexer_score_batch_i8k_bitcand_f32_kernel(
    const float* __restrict__ q_idx_batch,
    const std::int8_t* __restrict__ index_k_i8,
    const float* __restrict__ index_k_sc,
    const float* __restrict__ weights_batch,
    const std::uint8_t* __restrict__ cand_bits,
    std::size_t cand_stride_bytes,
    float* __restrict__ scores_batch,
    std::size_t score_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int index_n_heads,
    int index_head_dim,
    int max_comp_len) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int t = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (t >= max_comp_len) return;

  const std::size_t byte_off = static_cast<std::size_t>(t >> 3);
  const std::uint8_t bit_mask = static_cast<std::uint8_t>(1u << (t & 7));

  if (cand_bits) {
    bool any_act = false;
    for (int b = 0; b < B; ++b) {
      const int clen = (start_pos0 + b + 1) / compress_ratio;
      if (t >= clen) continue;
      if (cand_bits[static_cast<std::size_t>(b) * cand_stride_bytes + byte_off] & bit_mask) {
        any_act = true;
      } else if (lane == 0) {
        scores_batch[static_cast<std::size_t>(b) * score_stride + t] = -1e38f;
      }
    }
    if (!any_act) return;
  }

  // Load compressed INT8 key row ONCE into registers and reuse across all active tokens b in [0, B)!
  const float sc = index_k_sc[t];
  const std::int8_t* kt = index_k_i8 + static_cast<std::size_t>(t) * static_cast<std::size_t>(index_head_dim);
  float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    if (d < index_head_dim) kreg[j] = static_cast<float>(kt[d]) * sc;
  }

  const std::size_t q_stride = static_cast<std::size_t>(index_n_heads) * static_cast<std::size_t>(index_head_dim);
  for (int b = 0; b < B; ++b) {
    const int clen = (start_pos0 + b + 1) / compress_ratio;
    if (t >= clen) continue;
    if (cand_bits && !(cand_bits[static_cast<std::size_t>(b) * cand_stride_bytes + byte_off] & bit_mask)) {
      continue;
    }
    const float* qb = q_idx_batch + static_cast<std::size_t>(b) * q_stride;
    const float* wb = weights_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(index_n_heads);
    float total_score = 0.0f;
    for (int h = 0; h < index_n_heads; ++h) {
      const float* qh = qb + static_cast<std::size_t>(h) * static_cast<std::size_t>(index_head_dim);
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = lane + j * 32;
        if (d < index_head_dim) dot = fmaf(qh[d], kreg[j], dot);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
      if (lane == 0 && dot > 0.0f) {
        total_score = fmaf(dot, wb[h], total_score);
      }
    }
    if (lane == 0) scores_batch[static_cast<std::size_t>(b) * score_stride + t] = total_score;
  }
}

__global__ void fill_cand_bits_all_ones_batch_kernel(
    std::uint8_t* __restrict__ cand_bits_out,
    std::size_t cand_stride_bytes,
    int B,
    int start_pos0,
    int compress_ratio) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;
  const int comp_len = (start_pos0 + b + 1) / compress_ratio;
  const int n_bytes = (comp_len + 7) >> 3;
  const int bi = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (bi >= n_bytes) return;
  std::uint8_t byte = 0xFFu;
  if ((bi + 1) * 8 > comp_len) {
    byte = static_cast<std::uint8_t>((1u << (comp_len - bi * 8)) - 1u);
  }
  cand_bits_out[static_cast<std::size_t>(b) * cand_stride_bytes + bi] = byte;
}

__global__ void indexer_block_max_batch_kernel(
    const float* __restrict__ scores_batch,
    std::size_t score_stride,
    float* __restrict__ blk_scores_batch,
    std::size_t blk_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int block_size) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;
  const int comp_len = (start_pos0 + b + 1) / compress_ratio;
  const int num_blocks = (comp_len + block_size - 1) / block_size;
  const int blk = static_cast<int>(blockIdx.x);
  if (blk >= num_blocks) return;

  float* blk_out = blk_scores_batch + static_cast<std::size_t>(b) * blk_stride;
  if (blk == num_blocks - 1) {
    if (threadIdx.x == 0) blk_out[blk] = 1e38f;
    return;
  }
  const float* scores = scores_batch + static_cast<std::size_t>(b) * score_stride;
  const int s = blk * block_size;
  const int e = (s + block_size < comp_len) ? (s + block_size) : comp_len;
  float mx = -1e38f;
  for (int t = s + static_cast<int>(threadIdx.x); t < e; t += static_cast<int>(blockDim.x)) {
    const float v = scores[t];
    if (v > mx) mx = v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
  __shared__ float sm[4];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (static_cast<int>(blockDim.x) + 31) >> 5;
    float gmx = sm[0];
    for (int w = 1; w < nw; ++w) gmx = fmaxf(gmx, sm[w]);
    blk_out[blk] = gmx;
  }
}

__global__ void indexer_mark_candidate_blocks_batch_bitcand_kernel(
    const float* __restrict__ blk_scores_batch,
    std::size_t blk_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int keep_b,
    int block_size,
    std::uint8_t* __restrict__ cand_bits_out,
    std::size_t cand_stride_bytes) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int comp_len = (start_pos0 + b + 1) / compress_ratio;
  if (comp_len <= 0) return;
  const int num_blocks = (comp_len + block_size - 1) / block_size;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kThreads = 256;

  std::uint8_t* cand_out = cand_bits_out + static_cast<std::size_t>(b) * cand_stride_bytes;
  const int n_bytes = (comp_len + 7) >> 3;
  if (num_blocks <= keep_b) {
    for (int bi = tid; bi < n_bytes; bi += kThreads) {
      std::uint8_t byte = 0xFFu;
      if ((bi + 1) * 8 > comp_len) byte = static_cast<std::uint8_t>((1u << (comp_len - bi * 8)) - 1u);
      cand_out[bi] = byte;
    }
    return;
  }

  const float* blk_scores = blk_scores_batch + static_cast<std::size_t>(b) * blk_stride;

  __shared__ int sm_warp_hist[8][17];
  __shared__ int sm_hist[16];
  __shared__ int sm_warp[8];
  __shared__ std::uint32_t sm_prefix;
  __shared__ int sm_rem_k;

  if (tid == 0) {
    sm_prefix = 0u;
    sm_rem_k = keep_b;
  }
  __syncthreads();

  for (int pass = 0; pass < 8; ++pass) {
    const int shift = 28 - pass * 4;
    const std::uint32_t prefix = sm_prefix;
    const std::uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 4));

    int lh[16];
#pragma unroll
    for (int bin = 0; bin < 16; ++bin) lh[bin] = 0;

    for (int blk = tid; blk < num_blocks; blk += kThreads) {
      const float v = blk_scores[blk];
      if (v <= -1e35f) continue;
      const std::uint32_t key = float_to_sortable_u32(v);
      if ((key & prefix_mask) == prefix) ++lh[(key >> shift) & 15u];
    }
#pragma unroll
    for (int bin = 0; bin < 16; ++bin) {
      int v = lh[bin];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sm_warp_hist[warp][bin] = v;
    }
    __syncthreads();
    if (tid < 16) {
      int s = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += sm_warp_hist[w][tid];
      sm_hist[tid] = s;
    }
    __syncthreads();

    if (tid == 0) {
      int rem = sm_rem_k;
      std::uint32_t chosen = 0u;
      for (int bin = 15; bin >= 0; --bin) {
        const int cnt = sm_hist[bin];
        if (rem > cnt) {
          rem -= cnt;
        } else {
          chosen = static_cast<std::uint32_t>(bin);
          break;
        }
      }
      sm_rem_k = rem;
      sm_prefix = prefix | (chosen << shift);
    }
    __syncthreads();
  }

  const std::uint32_t thresh = sm_prefix;

  // Coalesced count of strictly-greater blocks to know exact tie quota.
  int my_gt = 0;
  for (int blk = tid; blk < num_blocks; blk += kThreads) {
    const float v = blk_scores[blk];
    if (v > -1e35f && float_to_sortable_u32(v) > thresh) ++my_gt;
  }
  int tot_gt = 0;
  (void)block_excl_scan_256(my_gt, sm_warp, tot_gt);
  int eq_remaining = (keep_b > tot_gt) ? (keep_b - tot_gt) : 0;

  if ((block_size & 7) != 0) {
    // Non-multiple-of-8 fallback: zero bytes first, then atomicOr bits into 4-byte aligned words.
    for (int bi = tid; bi < n_bytes; bi += kThreads) cand_out[bi] = 0u;
    __syncthreads();
  }

  for (int base = 0; base < num_blocks; base += kThreads) {
    const int blk = base + tid;
    bool is_gt = false;
    bool is_eq = false;
    if (blk < num_blocks) {
      const float v = blk_scores[blk];
      if (v > -1e35f) {
        const std::uint32_t key = float_to_sortable_u32(v);
        is_gt = (key > thresh);
        is_eq = (key == thresh);
      }
    }
    int tile_eq = 0;
    const int eq_off = block_excl_scan_256(is_eq ? 1 : 0, sm_warp, tile_eq);
    const bool keep = (blk < num_blocks) && (is_gt || (is_eq && eq_off < eq_remaining));
    eq_remaining = (eq_remaining > tile_eq) ? (eq_remaining - tile_eq) : 0;

    if (blk < num_blocks) {
      if (block_size == 8) {
        std::uint8_t byte = keep ? 0xFFu : 0x00u;
        if (keep && (blk + 1) * 8 > comp_len) {
          byte = static_cast<std::uint8_t>((1u << (comp_len - blk * 8)) - 1u);
        }
        cand_out[blk] = byte;
      } else if ((block_size & 7) == 0) {
        const int bpb = block_size >> 3;
        const int b_start = blk * bpb;
        for (int j = 0; j < bpb; ++j) {
          const int bi = b_start + j;
          if (bi >= n_bytes) break;
          std::uint8_t byte = keep ? 0xFFu : 0x00u;
          if (keep && (bi + 1) * 8 > comp_len) {
            byte = static_cast<std::uint8_t>((1u << (comp_len - bi * 8)) - 1u);
          }
          cand_out[bi] = byte;
        }
      } else if (keep) {
        auto* words = reinterpret_cast<unsigned int*>(cand_out);
        const int s = blk * block_size;
        const int e = (s + block_size < comp_len) ? (s + block_size) : comp_len;
        for (int t = s; t < e; ++t) {
          atomicOr(&words[t >> 5], 1u << (t & 31));
        }
      }
    }
  }
}

__global__ void indexer_select_topk_batch_gpu_kernel(
    const float* __restrict__ scores_batch,
    std::size_t score_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int topk,
    int* __restrict__ topk_idxs_batch_out) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int comp_len = (start_pos0 + b + 1) / compress_ratio;
  if (comp_len <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kThreads = 256;
  const int k_cap = (topk < comp_len) ? topk : comp_len;

  const float* scores = scores_batch + static_cast<std::size_t>(b) * score_stride;
  int* topk_out = topk_idxs_batch_out + static_cast<std::size_t>(b) * static_cast<std::size_t>(topk);

  __shared__ int sm_warp_hist[8][17];
  __shared__ int sm_hist[16];
  __shared__ int sm_warp[8];
  __shared__ std::uint32_t sm_prefix;
  __shared__ int sm_rem_k;

  // Coalesced active count
  int my_act = 0;
  for (int t = tid; t < comp_len; t += kThreads) {
    if (scores[t] > -1e35f) ++my_act;
  }
  int tot_act = 0;
  (void)block_excl_scan_256(my_act, sm_warp, tot_act);

  if (tot_act <= k_cap) {
    int out_base = 0;
    for (int base = 0; base < comp_len; base += kThreads) {
      const int t = base + tid;
      const int act = (t < comp_len && scores[t] > -1e35f) ? 1 : 0;
      int tile_tot = 0;
      const int off = block_excl_scan_256(act, sm_warp, tile_tot);
      if (act) topk_out[out_base + off] = t;
      out_base += tile_tot;
    }
    for (int i = out_base + tid; i < k_cap; i += kThreads) topk_out[i] = -1;
    return;
  }

  // Zero-atomic coalesced 8-pass 4-bit radix threshold selection!
  if (tid == 0) {
    sm_prefix = 0u;
    sm_rem_k = k_cap;
  }
  __syncthreads();

  for (int pass = 0; pass < 8; ++pass) {
    const int shift = 28 - pass * 4;
    const std::uint32_t prefix = sm_prefix;
    const std::uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 4));

    int lh[16];
#pragma unroll
    for (int bin = 0; bin < 16; ++bin) lh[bin] = 0;

    for (int t = tid; t < comp_len; t += kThreads) {
      const float v = scores[t];
      if (v <= -1e35f) continue;
      const std::uint32_t key = float_to_sortable_u32(v);
      if ((key & prefix_mask) == prefix) ++lh[(key >> shift) & 15u];
    }
#pragma unroll
    for (int bin = 0; bin < 16; ++bin) {
      int v = lh[bin];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sm_warp_hist[warp][bin] = v;
    }
    __syncthreads();
    if (tid < 16) {
      int s = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += sm_warp_hist[w][tid];
      sm_hist[tid] = s;
    }
    __syncthreads();

    if (tid == 0) {
      int rem = sm_rem_k;
      std::uint32_t chosen = 0u;
      for (int bin = 15; bin >= 0; --bin) {
        const int cnt = sm_hist[bin];
        if (rem > cnt) {
          rem -= cnt;
        } else {
          chosen = static_cast<std::uint32_t>(bin);
          break;
        }
      }
      sm_rem_k = rem;
      sm_prefix = prefix | (chosen << shift);
    }
    __syncthreads();
  }

  const std::uint32_t thresh = sm_prefix;

  // Coalesced strictly-greater count for exact lowest-index tie-breaking
  int my_gt = 0;
  for (int t = tid; t < comp_len; t += kThreads) {
    const float v = scores[t];
    if (v > -1e35f && float_to_sortable_u32(v) > thresh) ++my_gt;
  }
  int tot_gt = 0;
  (void)block_excl_scan_256(my_gt, sm_warp, tot_gt);
  int eq_remaining = (k_cap > tot_gt) ? (k_cap - tot_gt) : 0;

  // Coalesced tiled ascending emit (strictly ascending index order, lowest-index ties!)
  int out_base = 0;
  for (int base = 0; base < comp_len; base += kThreads) {
    const int t = base + tid;
    bool is_gt = false;
    bool is_eq = false;
    if (t < comp_len) {
      const float v = scores[t];
      if (v > -1e35f) {
        const std::uint32_t key = float_to_sortable_u32(v);
        is_gt = (key > thresh);
        is_eq = (key == thresh);
      }
    }
    int tile_eq = 0;
    const int eq_off = block_excl_scan_256(is_eq ? 1 : 0, sm_warp, tile_eq);
    const bool take = (t < comp_len) && (is_gt || (is_eq && eq_off < eq_remaining));
    eq_remaining = (eq_remaining > tile_eq) ? (eq_remaining - tile_eq) : 0;

    int tile_take = 0;
    const int out_off = block_excl_scan_256(take ? 1 : 0, sm_warp, tile_take);
    if (take) topk_out[out_base + out_off] = t;
    out_base += tile_take;
  }
  for (int i = out_base + tid; i < k_cap; i += kThreads) topk_out[i] = -1;
}

}  // namespace

void launch_rmsnorm_f32(
    const float* x, const float* weight, float* y, int B, int D, float eps, cudaStream_t stream) {
  rmsnorm_kernel<float><<<B, 256, 0, stream>>>(x, weight, y, B, D, eps);
}

void launch_rmsnorm_bf16w_f32(
    const float* x, const __nv_bfloat16* weight, float* y, int B, int D, float eps, cudaStream_t stream) {
  rmsnorm_kernel<__nv_bfloat16><<<B, 256, 0, stream>>>(x, weight, y, B, D, eps);
}

std::vector<double> precompute_yarn_inv_freq_host(
    int rope_dim,
    int original_seq_len,
    float rope_theta,
    float rope_factor,
    float beta_fast,
    float beta_slow) {
  const int half = rope_dim / 2;
  std::vector<double> inv_freq(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    inv_freq[i] = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * i) / static_cast<double>(rope_dim));
  }
  if (original_seq_len > 0) {
    constexpr double kPi = 3.14159265358979323846;
    auto find_correction_dim = [&](double num_rot) {
      return (rope_dim * std::log(static_cast<double>(original_seq_len) / (num_rot * 2.0 * kPi))) /
             (2.0 * std::log(static_cast<double>(rope_theta)));
    };
    const double low = std::max(std::floor(find_correction_dim(beta_fast)), 0.0);
    const double high = std::min(std::ceil(find_correction_dim(beta_slow)), static_cast<double>(rope_dim - 1));
    const double span = std::max(high - low, 1e-3);
    for (int i = 0; i < half; ++i) {
      const double smooth = 1.0 - std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
      inv_freq[i] = inv_freq[i] / static_cast<double>(rope_factor) * (1.0 - smooth) + inv_freq[i] * smooth;
    }
  }
  return inv_freq;
}

std::vector<float> precompute_yarn_rope_host(
    int rope_dim,
    int max_seq_len,
    int original_seq_len,
    float rope_theta,
    float rope_factor,
    float beta_fast,
    float beta_slow) {
  const int half = rope_dim / 2;
  const auto inv_freq = precompute_yarn_inv_freq_host(
      rope_dim, original_seq_len, rope_theta, rope_factor, beta_fast, beta_slow);
  std::vector<float> out(static_cast<std::size_t>(max_seq_len) * static_cast<std::size_t>(rope_dim));
  for (int pos = 0; pos < max_seq_len; ++pos) {
    for (int i = 0; i < half; ++i) {
      const double ang = static_cast<double>(pos) * inv_freq[i];
      out[static_cast<std::size_t>(pos) * rope_dim + 2 * i] = static_cast<float>(std::cos(ang));
      out[static_cast<std::size_t>(pos) * rope_dim + 2 * i + 1] = static_cast<float>(std::sin(ang));
    }
  }
  return out;
}

void launch_apply_rope_tail_yarn_pos_f32(
    float* x,
    const double* inv_freq,
    int pos,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    cudaStream_t stream) {
  const int half = rope_dim >> 1;
  const int total = n_heads * half;
  if (total <= 0) return;
  const int blocks = (half <= 128) ? 1 : ((total + 255) / 256);
  apply_rope_tail_yarn_pos_f32_kernel<<<blocks, 256, 0, stream>>>(
      x, inv_freq, pos, n_heads, head_dim, rope_dim, inverse);
}

void launch_cast_f32_to_bf16_u16(
    const float* src,
    std::uint16_t* dst,
    int N,
    cudaStream_t stream) {
  if (N <= 0) return;
  cast_f32_to_bf16_u16_kernel<<<(N + 255) / 256, 256, 0, stream>>>(src, dst, N);
}

void launch_gather_bf16_rows(
    const std::uint16_t* src_table,
    const int* idxs,
    int n_rows,
    int cols,
    std::uint16_t* dst_contig,
    cudaStream_t stream) {
  if (n_rows <= 0 || cols <= 0) return;
  gather_bf16_rows_kernel<<<n_rows, 128, 0, stream>>>(src_table, idxs, n_rows, cols, dst_contig);
}

void launch_quant_row_f32_to_i8(
    const float* src,
    std::int8_t* dst_i8,
    float* dst_scale,
    int cols,
    cudaStream_t stream) {
  if (cols <= 0) return;
  quant_row_f32_to_i8_kernel<<<1, 128, 0, stream>>>(src, dst_i8, dst_scale, cols);
}

void launch_gather_i8_rows(
    const std::int8_t* src_i8,
    const float* src_sc,
    const int* idxs,
    int n_rows,
    int cols,
    std::int8_t* dst_i8,
    float* dst_sc,
    cudaStream_t stream) {
  if (n_rows <= 0 || cols <= 0) return;
  gather_i8_rows_kernel<<<n_rows, 128, 0, stream>>>(src_i8, src_sc, idxs, n_rows, cols, dst_i8, dst_sc);
}

void launch_apply_rope_tail_f32(
    float* x,
    const float* cos_sin,
    const int* positions,
    int B,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    cudaStream_t stream) {
  const int total = B * n_heads * (rope_dim / 2);
  apply_rope_tail_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      x, cos_sin, positions, 0, B, n_heads, head_dim, rope_dim, inverse);
}

void launch_apply_rope_tail_pos_f32(
    float* x,
    const float* cos_sin,
    int pos,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    cudaStream_t stream) {
  const int total = n_heads * (rope_dim / 2);
  apply_rope_tail_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      x, cos_sin, nullptr, pos, 1, n_heads, head_dim, rope_dim, inverse);
}

void launch_sparse_attn_decode_f32(
    const float* q,
    const float* window_kv,
    int win_len,
    const float* compress_kv,
    const int* comp_idxs,
    int comp_topk_len,
    const float* attn_sink,
    float* out,
    int n_heads,
    int head_dim,
    float softmax_scale,
    cudaStream_t stream) {
  sparse_attn_decode_f32_kernel<<<n_heads, 256, 0, stream>>>(
      q, window_kv, win_len, compress_kv, comp_idxs, comp_topk_len, attn_sink, out,
      n_heads, head_dim, softmax_scale);
}

void launch_sparse_attn_decode_bf16comp_f32(
    const float* q,
    const float* window_kv,
    int win_len,
    const std::uint16_t* compress_kv_bf16,
    const int* comp_idxs,
    int comp_topk_len,
    const float* attn_sink,
    float* out,
    int n_heads,
    int head_dim,
    float softmax_scale,
    cudaStream_t stream) {
  sparse_attn_decode_bf16comp_f32_kernel<<<n_heads, 256, 0, stream>>>(
      q, window_kv, win_len, compress_kv_bf16, comp_idxs, comp_topk_len, attn_sink, out,
      n_heads, head_dim, softmax_scale);
}

void launch_sparse_attn_decode_i8comp_f32(
    const float* q,
    const float* window_kv,
    int win_len,
    const std::int8_t* compress_kv_i8,
    const float* compress_kv_sc,
    const int* comp_idxs,
    int comp_topk_len,
    const float* attn_sink,
    float* out,
    int n_heads,
    int head_dim,
    float softmax_scale,
    cudaStream_t stream) {
  if (head_dim == 512 && (win_len + comp_topk_len) <= 1024) {
    sparse_attn_decode_i8comp_512_kernel<<<n_heads, 512, 0, stream>>>(
        q, window_kv, win_len, compress_kv_i8, compress_kv_sc, comp_idxs, comp_topk_len, attn_sink, out,
        n_heads, softmax_scale);
  } else {
    sparse_attn_decode_i8comp_f32_kernel<<<n_heads, 256, 0, stream>>>(
        q, window_kv, win_len, compress_kv_i8, compress_kv_sc, comp_idxs, comp_topk_len, attn_sink, out,
        n_heads, head_dim, softmax_scale);
  }
}

void launch_indexer_score_f32(
    const float* q_idx,
    const float* index_k,
    const float* weights,
    const std::uint8_t* candidates,
    float* scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream) {
  if (compress_len <= 0) return;
  constexpr int kWarps = 4;
  indexer_score_f32_kernel<kWarps><<<(compress_len + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
      q_idx, index_k, weights, candidates, scores_out, compress_len, index_n_heads, index_head_dim);
}

void launch_indexer_score_bf16k_f32(
    const float* q_idx,
    const std::uint16_t* index_k_bf16,
    const float* weights,
    const std::uint8_t* candidates,
    float* scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream) {
  if (compress_len <= 0) return;
  constexpr int kWarps = 4;
  indexer_score_bf16k_f32_kernel<kWarps><<<(compress_len + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
      q_idx, index_k_bf16, weights, candidates, scores_out, compress_len, index_n_heads, index_head_dim);
}

void launch_indexer_score_i8k_f32(
    const float* q_idx,
    const std::int8_t* index_k_i8,
    const float* index_k_sc,
    const float* weights,
    const std::uint8_t* candidates,
    float* scores_out,
    int compress_len,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream) {
  if (compress_len <= 0) return;
  constexpr int kWarps = 4;
  indexer_score_i8k_f32_kernel<kWarps><<<(compress_len + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
      q_idx, index_k_i8, index_k_sc, weights, candidates, scores_out, compress_len, index_n_heads, index_head_dim);
}

int launch_indexer_select_topk_f32(
    const float* scores,
    int compress_len,
    int topk,
    bool emit_candidates,
    int candidate_topk_blocks,
    int candidate_block_size,
    std::uint8_t* candidates_out,
    int* topk_idxs_out,
    cudaStream_t stream) {
  if (compress_len <= 0) return 0;

  if (emit_candidates && candidates_out && candidate_block_size > 0) {
    const int num_blocks = (compress_len + candidate_block_size - 1) / candidate_block_size;
    if (num_blocks <= candidate_topk_blocks) {
      // Every block fits within candidate budget (<= 65K ctx for 512x64 blocks): 2 us async memset!
      WHALORD_CUDA_CHECK(cudaMemsetAsync(
          candidates_out, 1, static_cast<std::size_t>(compress_len), stream));
    } else {
      int dev = 0;
      WHALORD_CUDA_CHECK(cudaGetDevice(&dev));
      auto& sc = indexer_block_scratch(dev);
      sc.ensure(static_cast<std::size_t>(num_blocks), dev);
      const int blk_threads = (candidate_block_size <= 64) ? 64 : 128;
      indexer_block_max_kernel<<<num_blocks, blk_threads, 0, stream>>>(
          scores, sc.d_blk_scores, compress_len, candidate_block_size, num_blocks);
      indexer_mark_candidate_blocks_gpu_kernel<<<1, 256, 0, stream>>>(
          sc.d_blk_scores, num_blocks, candidate_topk_blocks, candidate_block_size, compress_len, candidates_out);
    }
  }

  const int k = std::min(topk, compress_len);
  indexer_select_topk_gpu_kernel<<<1, 256, 0, stream>>>(scores, compress_len, k, topk_idxs_out);
  return k;
}

void launch_indexer_score_batch_i8k_bitcand_f32(
    const float* q_idx_batch,
    const std::int8_t* index_k_i8,
    const float* index_k_sc,
    const float* weights_batch,
    const std::uint8_t* cand_bits,
    std::size_t cand_stride_bytes,
    float* scores_batch,
    std::size_t score_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int index_n_heads,
    int index_head_dim,
    cudaStream_t stream) {
  if (B <= 0 || compress_ratio <= 0) return;
  const int max_comp_len = (start_pos0 + B) / compress_ratio;
  if (max_comp_len <= 0) return;
  constexpr int kWarps = 4;
  indexer_score_batch_i8k_bitcand_f32_kernel<kWarps><<<(max_comp_len + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
      q_idx_batch, index_k_i8, index_k_sc, weights_batch, cand_bits, cand_stride_bytes,
      scores_batch, score_stride, B, start_pos0, compress_ratio, index_n_heads, index_head_dim, max_comp_len);
}

void launch_indexer_select_topk_batch_bitcand_f32(
    const float* scores_batch,
    std::size_t score_stride,
    int B,
    int start_pos0,
    int compress_ratio,
    int topk,
    bool emit_candidates,
    int candidate_topk_blocks,
    int candidate_block_size,
    std::uint8_t* cand_bits_out,
    std::size_t cand_stride_bytes,
    int* topk_idxs_batch_out,
    cudaStream_t stream) {
  if (B <= 0 || compress_ratio <= 0) return;
  const int max_comp_len = (start_pos0 + B) / compress_ratio;
  if (max_comp_len <= 0) return;

  if (emit_candidates && cand_bits_out && candidate_block_size > 0) {
    const int max_num_blocks = (max_comp_len + candidate_block_size - 1) / candidate_block_size;
    if (max_num_blocks <= candidate_topk_blocks) {
      const int max_bytes = (max_comp_len + 7) >> 3;
      if (max_bytes > 0) {
        fill_cand_bits_all_ones_batch_kernel<<<dim3((max_bytes + 255) / 256, B), 256, 0, stream>>>(
            cand_bits_out, cand_stride_bytes, B, start_pos0, compress_ratio);
      }
    } else {
      int dev = 0;
      WHALORD_CUDA_CHECK(cudaGetDevice(&dev));
      const std::size_t blk_stride = static_cast<std::size_t>(max_num_blocks);
      auto& sc = indexer_block_scratch(dev);
      sc.ensure(static_cast<std::size_t>(B) * blk_stride, dev);
      const int blk_threads = (candidate_block_size <= 64) ? 64 : 128;
      indexer_block_max_batch_kernel<<<dim3(max_num_blocks, B), blk_threads, 0, stream>>>(
          scores_batch, score_stride, sc.d_blk_scores, blk_stride, B, start_pos0, compress_ratio, candidate_block_size);
      indexer_mark_candidate_blocks_batch_bitcand_kernel<<<B, 256, 0, stream>>>(
          sc.d_blk_scores, blk_stride, B, start_pos0, compress_ratio, candidate_topk_blocks, candidate_block_size,
          cand_bits_out, cand_stride_bytes);
    }
  }

  indexer_select_topk_batch_gpu_kernel<<<B, 256, 0, stream>>>(
      scores_batch, score_stride, B, start_pos0, compress_ratio, topk, topk_idxs_batch_out);
}

void launch_compressor_pool2_f32(
    const float* kv0,
    const float* kv1,
    const float* s0,
    const float* s1,
    float* out,
    int head_dim,
    cudaStream_t stream) {
  compressor_pool2_f32_kernel<<<(head_dim + 255) / 256, 256, 0, stream>>>(kv0, kv1, s0, s1, out, head_dim);
}

namespace {

// 1 CTA per token b (when half <= 128): computes 32 FP64 sincos ONCE per token into SMEM
// (64x fewer FP64 sincos calls across 64 heads!) then rotates all heads with float2 I/O.
__global__ void apply_rope_tail_yarn_batch_f32_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    int start_pos,
    int pos_stride,
    int B,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse) {
  const int half = rope_dim >> 1;
  const int tid = static_cast<int>(threadIdx.x);
  if (half <= 128) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    __shared__ float2 sm_cs[128];
    if (tid < half) {
      const int pos = start_pos + b * pos_stride;
      const double ang = static_cast<double>(pos) * inv_freq[tid];
      double sd = 0.0, cd = 0.0;
      sincos(ang, &sd, &cd);
      sm_cs[tid] = make_float2(static_cast<float>(cd), inverse ? static_cast<float>(-sd) : static_cast<float>(sd));
    }
    __syncthreads();
    const int per_tok = n_heads * half;
    const int tail_off = head_dim - rope_dim;
    float* xb = x + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim) +
                static_cast<std::size_t>(tail_off);
    for (int idx = tid; idx < per_tok; idx += static_cast<int>(blockDim.x)) {
      const int j = idx % half;
      const int h = idx / half;
      const float2 cs = sm_cs[j];
      float2* ptr2 = reinterpret_cast<float2*>(xb + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim));
      const float2 xv = ptr2[j];
      ptr2[j] = make_float2(xv.x * cs.x - xv.y * cs.y, xv.x * cs.y + xv.y * cs.x);
    }
    return;
  }

  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(tid);
  const std::size_t total =
      static_cast<std::size_t>(B) * static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(half);
  if (idx >= total) return;

  const int j = static_cast<int>(idx % static_cast<std::size_t>(half));
  const std::size_t rem = idx / static_cast<std::size_t>(half);
  const int h = static_cast<int>(rem % static_cast<std::size_t>(n_heads));
  const int b = static_cast<int>(rem / static_cast<std::size_t>(n_heads));

  const int pos = start_pos + b * pos_stride;
  const double ang = static_cast<double>(pos) * inv_freq[j];
  double sd = 0.0, cd = 0.0;
  sincos(ang, &sd, &cd);
  const float c = static_cast<float>(cd);
  const float s = inverse ? static_cast<float>(-sd) : static_cast<float>(sd);

  float2* ptr2 = reinterpret_cast<float2*>(
      x + (static_cast<std::size_t>(b) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) *
              static_cast<std::size_t>(head_dim) +
      static_cast<std::size_t>(head_dim - rope_dim));
  const float2 xv = ptr2[j];
  ptr2[j] = make_float2(xv.x * c - xv.y * s, xv.x * s + xv.y * c);
}

__global__ void quant_rows_f32_to_i8_kernel(
    const float* __restrict__ src,
    std::int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int B,
    int cols) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const float* sr = src + static_cast<std::size_t>(b) * static_cast<std::size_t>(cols);
  std::int8_t* dr = dst_i8 + static_cast<std::size_t>(b) * static_cast<std::size_t>(cols);

  __shared__ float sm[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float mx = 0.0f;
  for (int i = tid; i < cols; i += 128) {
    mx = fmaxf(mx, fabsf(sr[i]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  __shared__ float sm_inv;
  if (tid == 0) {
    const float gmx = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    dst_scale[b] = (gmx > 1e-12f) ? (gmx / 127.0f) : 1.0f;
    sm_inv = (gmx > 1e-12f) ? (127.0f / gmx) : 0.0f;
  }
  __syncthreads();
  const float inv = sm_inv;
  for (int i = tid; i < cols; i += 128) {
    const int q = __float2int_rn(fminf(fmaxf(sr[i] * inv, -127.0f), 127.0f));
    dr[i] = static_cast<std::int8_t>(q);
  }
}

__global__ void compressor_pool2_batch_f32_kernel(
    const float* __restrict__ prev_kv0,
    const float* __restrict__ prev_s0,
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_s,
    float* __restrict__ out_latents,
    int first_odd_b,
    int n_prod,
    int head_dim) {
  const int p = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (p >= n_prod || d >= head_dim) return;
  const int b1 = first_odd_b + 2 * p;
  const float* kv0 = (b1 == 0) ? prev_kv0 : (raw_kv + static_cast<std::size_t>(b1 - 1) * static_cast<std::size_t>(head_dim));
  const float* s0 = (b1 == 0) ? prev_s0 : (raw_s + static_cast<std::size_t>(b1 - 1) * static_cast<std::size_t>(head_dim));
  const float* kv1 = raw_kv + static_cast<std::size_t>(b1) * static_cast<std::size_t>(head_dim);
  const float* s1 = raw_s + static_cast<std::size_t>(b1) * static_cast<std::size_t>(head_dim);
  const float a = s0[d];
  const float b = s1[d];
  const float mx = fmaxf(a, b);
  const float ea = expf(a - mx);
  const float eb = expf(b - mx);
  const float inv = 1.0f / (ea + eb);
  out_latents[static_cast<std::size_t>(p) * static_cast<std::size_t>(head_dim) + d] =
      (kv0[d] * ea + kv1[d] * eb) * inv;
}

__global__ void update_window_kv_batch_f32_kernel(
    float* __restrict__ window_kv,
    const float* __restrict__ kv_batch,
    int start_pos,
    int b_start,
    int n_copy,
    int window_size,
    int head_dim) {
  const int i = static_cast<int>(blockIdx.y);
  if (i >= n_copy) return;
  const int b = b_start + i;
  const int slot = (start_pos + b) % window_size;
  const float* src = kv_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(head_dim);
  float* dst = window_kv + static_cast<std::size_t>(slot) * static_cast<std::size_t>(head_dim);
  if ((head_dim & 3) == 0) {
    const int d4 = head_dim >> 2;
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c < d4) reinterpret_cast<float4*>(dst)[c] = reinterpret_cast<const float4*>(src)[c];
  } else {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c < head_dim) dst[c] = src[c];
  }
}

__global__ void sparse_attn_batch_i8comp_512_kernel(
    const float* __restrict__ q_batch,
    const float* __restrict__ window_kv_prev,
    const float* __restrict__ kv_batch,
    int start_pos,
    int B,
    int window_size,
    const std::int8_t* __restrict__ comp_kv_i8,
    const float* __restrict__ comp_kv_sc,
    const int* __restrict__ comp_idxs_batch,
    int comp_ratio,
    int index_topk,
    bool gathered_per_token,
    const float* __restrict__ attn_sink,
    float* __restrict__ out_batch,
    int n_heads,
    float softmax_scale) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (h >= n_heads || b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..511
  const int warp = tid >> 5;                      // 0..15
  const int lane = tid & 31;                      // 0..31

  const int pos = start_pos + b;
  const int win_lo = (pos + 1 > window_size) ? (pos + 1 - window_size) : 0;
  const int win_len = pos - win_lo + 1;
  const int comp_len = (comp_ratio > 0 && comp_kv_i8 != nullptr) ? ((pos + 1) / comp_ratio) : 0;
  const int comp_topk_len = (comp_len < index_topk) ? comp_len : index_topk;
  const int total_kv = win_len + comp_topk_len;

  const std::int8_t* comp_kv_b = comp_kv_i8;
  const float* comp_sc_b = comp_kv_sc;
  const int* comp_idxs_b = nullptr;
  if (comp_topk_len > 0) {
    if (gathered_per_token) {
      const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(index_topk);
      comp_kv_b = comp_kv_i8 + row_off * 512ULL;
      comp_sc_b = comp_kv_sc + row_off;
    } else if (comp_len > index_topk && comp_idxs_batch != nullptr) {
      comp_idxs_b = comp_idxs_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(index_topk);
    }
  }

  __shared__ alignas(16) float sm_q[512];
  __shared__ float sm_scores[1024];
  __shared__ int sm_cid[1024];
  __shared__ alignas(16) float sm_out[8][512];
  __shared__ float sm_red[16];
  __shared__ float sm_mx;
  __shared__ float sm_inv_sum;

  const std::size_t q_off =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * 512ULL;
  sm_q[tid] = q_batch[q_off + tid];
  __syncthreads();

  const float4* q4_lane = reinterpret_cast<const float4*>(sm_q) + lane * 4;
  const float4 q0 = q4_lane[0];
  const float4 q1 = q4_lane[1];
  const float4 q2 = q4_lane[2];
  const float4 q3 = q4_lane[3];

  // Pass 1A: 16 warps score exact causal FP32 sliding-window keys [win_lo .. pos]
  for (int t = warp; t < win_len; t += 16) {
    const int p = win_lo + t;
    const float* wrow = (p < start_pos)
                            ? (window_kv_prev + static_cast<std::size_t>(p % window_size) * 512ULL)
                            : (kv_batch + static_cast<std::size_t>(p - start_pos) * 512ULL);
    const float4* k4 = reinterpret_cast<const float4*>(wrow) + lane * 4;
    const float4 k0 = k4[0], k1 = k4[1], k2 = k4[2], k3 = k4[3];
    float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
    dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
    dot = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q2.z, k2.z, fmaf(q2.w, k2.w, dot))));
    dot = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, fmaf(q3.z, k3.z, fmaf(q3.w, k3.w, dot))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) sm_scores[t] = dot * softmax_scale;
  }

  // Pass 1B: 16 warps score INT8 compressed KV using 128-bit int4 coalesced loads
  for (int t = win_len + warp; t < total_kv; t += 16) {
    const int cid = comp_idxs_b ? comp_idxs_b[t - win_len] : (t - win_len);
    if (cid < 0 || !comp_kv_b || comp_sc_b[cid] < 0.0f) {
      if (lane == 0) {
        sm_scores[t] = -1e38f;
        sm_cid[t] = -1;
      }
      continue;
    }
    const int4 pk = reinterpret_cast<const int4*>(comp_kv_b + static_cast<std::size_t>(cid) * 512ULL)[lane];
    const char4 c0 = *reinterpret_cast<const char4*>(&pk.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&pk.y);
    const char4 c2 = *reinterpret_cast<const char4*>(&pk.z);
    const char4 c3 = *reinterpret_cast<const char4*>(&pk.w);
    float dot = fmaf(q0.x, static_cast<float>(c0.x), fmaf(q0.y, static_cast<float>(c0.y),
                fmaf(q0.z, static_cast<float>(c0.z), q0.w * static_cast<float>(c0.w))));
    dot = fmaf(q1.x, static_cast<float>(c1.x), fmaf(q1.y, static_cast<float>(c1.y),
          fmaf(q1.z, static_cast<float>(c1.z), fmaf(q1.w, static_cast<float>(c1.w), dot))));
    dot = fmaf(q2.x, static_cast<float>(c2.x), fmaf(q2.y, static_cast<float>(c2.y),
          fmaf(q2.z, static_cast<float>(c2.z), fmaf(q2.w, static_cast<float>(c2.w), dot))));
    dot = fmaf(q3.x, static_cast<float>(c3.x), fmaf(q3.y, static_cast<float>(c3.y),
          fmaf(q3.z, static_cast<float>(c3.z), fmaf(q3.w, static_cast<float>(c3.w), dot))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) {
      sm_scores[t] = dot * comp_sc_b[cid] * softmax_scale;
      sm_cid[t] = cid;
    }
  }
  __syncthreads();

  // Pass 2: 512-thread parallel numerically stable softmax with learnable attn_sink[h]
  float lmx = -1e30f;
  for (int t = tid; t < total_kv; t += 512) {
    const float sc = sm_scores[t];
    if (sc > -1e35f && sc > lmx) lmx = sc;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lmx = fmaxf(lmx, __shfl_down_sync(0xffffffffu, lmx, off));
  if (lane == 0) sm_red[warp] = lmx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 16) ? sm_red[lane] : -1e30f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) sm_mx = v;
  }
  __syncthreads();

  const float mx = sm_mx;
  float lsum = 0.0f;
  for (int t = tid; t < total_kv; t += 512) {
    const float sc = sm_scores[t];
    if (sc > -1e35f) {
      const float e = expf(sc - mx);
      sm_scores[t] = e;
      lsum += e;
    } else {
      sm_scores[t] = 0.0f;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
  if (lane == 0) sm_red[warp] = lsum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 16) ? sm_red[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sm_inv_sum = 1.0f / (v + expf(attn_sink[h] - mx));
  }
  __syncthreads();

  const float inv_sum = sm_inv_sum;
  for (int t = tid; t < total_kv; t += 512) {
    const float e = sm_scores[t];
    if (e != 0.0f) {
      float w = e * inv_sum;
      if (t >= win_len) w *= comp_sc_b[sm_cid[t]];
      sm_scores[t] = w;
    }
  }
  __syncthreads();

  // Pass 3: 16 warps accumulate 16 output dims/lane in registers
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  for (int t = warp; t < win_len; t += 16) {
    const float w = sm_scores[t];
    if (w == 0.0f) continue;
    const int p = win_lo + t;
    const float* wrow = (p < start_pos)
                            ? (window_kv_prev + static_cast<std::size_t>(p % window_size) * 512ULL)
                            : (kv_batch + static_cast<std::size_t>(p - start_pos) * 512ULL);
    const float4* k4 = reinterpret_cast<const float4*>(wrow) + lane * 4;
    const float4 v0 = k4[0], v1 = k4[1], v2 = k4[2], v3 = k4[3];
    a0 = fmaf(w, v0.x, a0); a1 = fmaf(w, v0.y, a1); a2 = fmaf(w, v0.z, a2); a3 = fmaf(w, v0.w, a3);
    a4 = fmaf(w, v1.x, a4); a5 = fmaf(w, v1.y, a5); a6 = fmaf(w, v1.z, a6); a7 = fmaf(w, v1.w, a7);
    a8 = fmaf(w, v2.x, a8); a9 = fmaf(w, v2.y, a9); a10 = fmaf(w, v2.z, a10); a11 = fmaf(w, v2.w, a11);
    a12 = fmaf(w, v3.x, a12); a13 = fmaf(w, v3.y, a13); a14 = fmaf(w, v3.z, a14); a15 = fmaf(w, v3.w, a15);
  }

  for (int t = win_len + warp; t < total_kv; t += 16) {
    const float ws = sm_scores[t];
    if (ws == 0.0f) continue;
    const int cid = sm_cid[t];
    const int4 pk = reinterpret_cast<const int4*>(comp_kv_b + static_cast<std::size_t>(cid) * 512ULL)[lane];
    const char4 c0 = *reinterpret_cast<const char4*>(&pk.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&pk.y);
    const char4 c2 = *reinterpret_cast<const char4*>(&pk.z);
    const char4 c3 = *reinterpret_cast<const char4*>(&pk.w);
    a0 = fmaf(ws, static_cast<float>(c0.x), a0); a1 = fmaf(ws, static_cast<float>(c0.y), a1);
    a2 = fmaf(ws, static_cast<float>(c0.z), a2); a3 = fmaf(ws, static_cast<float>(c0.w), a3);
    a4 = fmaf(ws, static_cast<float>(c1.x), a4); a5 = fmaf(ws, static_cast<float>(c1.y), a5);
    a6 = fmaf(ws, static_cast<float>(c1.z), a6); a7 = fmaf(ws, static_cast<float>(c1.w), a7);
    a8 = fmaf(ws, static_cast<float>(c2.x), a8); a9 = fmaf(ws, static_cast<float>(c2.y), a9);
    a10 = fmaf(ws, static_cast<float>(c2.z), a10); a11 = fmaf(ws, static_cast<float>(c2.w), a11);
    a12 = fmaf(ws, static_cast<float>(c3.x), a12); a13 = fmaf(ws, static_cast<float>(c3.y), a13);
    a14 = fmaf(ws, static_cast<float>(c3.z), a14); a15 = fmaf(ws, static_cast<float>(c3.w), a15);
  }

  if (warp < 8) {
    float4* dst4 = reinterpret_cast<float4*>(&sm_out[warp][lane * 16]);
    dst4[0] = make_float4(a0, a1, a2, a3);
    dst4[1] = make_float4(a4, a5, a6, a7);
    dst4[2] = make_float4(a8, a9, a10, a11);
    dst4[3] = make_float4(a12, a13, a14, a15);
  }
  __syncthreads();
  if (warp >= 8) {
    float4* dst4 = reinterpret_cast<float4*>(&sm_out[warp - 8][lane * 16]);
    float4 d0 = dst4[0], d1 = dst4[1], d2 = dst4[2], d3 = dst4[3];
    dst4[0] = make_float4(d0.x + a0, d0.y + a1, d0.z + a2, d0.w + a3);
    dst4[1] = make_float4(d1.x + a4, d1.y + a5, d1.z + a6, d1.w + a7);
    dst4[2] = make_float4(d2.x + a8, d2.y + a9, d2.z + a10, d2.w + a11);
    dst4[3] = make_float4(d3.x + a12, d3.y + a13, d3.z + a14, d3.w + a15);
  }
  __syncthreads();

  out_batch[q_off + tid] =
      (sm_out[0][tid] + sm_out[1][tid]) + (sm_out[2][tid] + sm_out[3][tid]) +
      (sm_out[4][tid] + sm_out[5][tid]) + (sm_out[6][tid] + sm_out[7][tid]);
}

}  // namespace

void launch_apply_rope_tail_yarn_batch_f32(
    float* x,
    const double* inv_freq,
    int start_pos,
    int pos_stride,
    int B,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    cudaStream_t stream) {
  if (B <= 0 || n_heads <= 0 || rope_dim <= 0) return;
  const int half = rope_dim >> 1;
  const unsigned int blocks =
      (half <= 128)
          ? static_cast<unsigned int>(B)
          : static_cast<unsigned int>(
                (static_cast<std::size_t>(B) * static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(half) +
                 255ULL) /
                256ULL);
  apply_rope_tail_yarn_batch_f32_kernel<<<blocks, 256, 0, stream>>>(
      x, inv_freq, start_pos, pos_stride, B, n_heads, head_dim, rope_dim, inverse);
}

void launch_quant_rows_f32_to_i8(
    const float* src,
    std::int8_t* dst_i8,
    float* dst_scale,
    int B,
    int cols,
    cudaStream_t stream) {
  if (B <= 0 || cols <= 0) return;
  quant_rows_f32_to_i8_kernel<<<B, 128, 0, stream>>>(src, dst_i8, dst_scale, B, cols);
}

void launch_compressor_pool2_batch_f32(
    const float* prev_kv0,
    const float* prev_s0,
    const float* raw_kv,
    const float* raw_s,
    float* out_latents,
    int first_odd_b,
    int n_prod,
    int head_dim,
    cudaStream_t stream) {
  if (n_prod <= 0 || head_dim <= 0) return;
  compressor_pool2_batch_f32_kernel<<<dim3((head_dim + 255) / 256, n_prod), 256, 0, stream>>>(
      prev_kv0, prev_s0, raw_kv, raw_s, out_latents, first_odd_b, n_prod, head_dim);
}

void launch_update_window_kv_batch_f32(
    float* window_kv,
    const float* kv_batch,
    int start_pos,
    int B,
    int window_size,
    int head_dim,
    cudaStream_t stream) {
  if (B <= 0 || window_size <= 0 || head_dim <= 0) return;
  const int n_copy = (B < window_size) ? B : window_size;
  const int b_start = B - n_copy;
  const int n_work = ((head_dim & 3) == 0) ? (head_dim >> 2) : head_dim;
  update_window_kv_batch_f32_kernel<<<dim3((n_work + 255) / 256, n_copy), 256, 0, stream>>>(
      window_kv, kv_batch, start_pos, b_start, n_copy, window_size, head_dim);
}

void launch_sparse_attn_batch_i8comp_512_f32(
    const float* q_batch,
    const float* window_kv_prev,
    const float* kv_batch,
    int start_pos,
    int B,
    int window_size,
    const std::int8_t* comp_kv_i8,
    const float* comp_kv_sc,
    const int* comp_idxs_batch,
    int comp_ratio,
    int index_topk,
    bool gathered_per_token,
    const float* attn_sink,
    float* out_batch,
    int n_heads,
    float softmax_scale,
    cudaStream_t stream) {
  if (B <= 0 || n_heads <= 0) return;
  sparse_attn_batch_i8comp_512_kernel<<<dim3(n_heads, B), 512, 0, stream>>>(
      q_batch, window_kv_prev, kv_batch, start_pos, B, window_size,
      comp_kv_i8, comp_kv_sc, comp_idxs_batch, comp_ratio, index_topk, gathered_per_token,
      attn_sink, out_batch, n_heads, softmax_scale);
}

}  // namespace whalord::kernels
