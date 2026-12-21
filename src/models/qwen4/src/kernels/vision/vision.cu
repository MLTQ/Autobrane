// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "kernels/vision/vision.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace qwunner::kernels {
namespace {

constexpr unsigned kFullWarpMask = 0xffffffffu;

inline std::int32_t div_up_i32(std::int32_t a, std::int32_t b) noexcept {
  return (a + b - 1) / b;
}

void cublas_check(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("vision cuBLASLt ") + what + " failed: " +
                             std::to_string(static_cast<int>(st)));
  }
}

constexpr int kVisHidden = kVisionHidden;      // 1152
constexpr int kVisHeads = kVisionHeads;        // 16
constexpr int kVisHeadDim = kVisionHeadDim;    // 72
constexpr int kVisQkvRows = kVisionQkvRows;    // 3456
constexpr int kVisGridSide = kVisionGridSide;  // 48

// ---------------------------------------------------------------------------------------------
// 1. Patch bias + bilinearly interpolated 48x48 pos_embed (align_corners=True) in 2x2 merge order.
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_pos_embed_add_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ patch_bias,
    const __nv_bfloat16* __restrict__ pos_embed, std::int32_t grid_h, std::int32_t grid_w) {
  const std::int32_t p = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n = grid_h * grid_w;
  if (p >= n) return;

  const std::int32_t merged_w = grid_w >> 1;
  const std::int32_t block_id = p >> 2;
  const std::int32_t sub = p & 3;
  const std::int32_t mh = block_id / merged_w;
  const std::int32_t mw = block_id - mh * merged_w;
  const std::int32_t row = (mh << 1) + (sub >> 1);
  const std::int32_t col = (mw << 1) + (sub & 1);

  const float h_idx =
      grid_h > 1 ? static_cast<float>(row) * static_cast<float>(kVisGridSide - 1) /
                       static_cast<float>(grid_h - 1)
                 : 0.0f;
  const float w_idx =
      grid_w > 1 ? static_cast<float>(col) * static_cast<float>(kVisGridSide - 1) /
                       static_cast<float>(grid_w - 1)
                 : 0.0f;

  const std::int32_t h0 = min(static_cast<std::int32_t>(floorf(h_idx)), kVisGridSide - 1);
  const std::int32_t w0 = min(static_cast<std::int32_t>(floorf(w_idx)), kVisGridSide - 1);
  const std::int32_t h1 = min(h0 + 1, kVisGridSide - 1);
  const std::int32_t w1 = min(w0 + 1, kVisGridSide - 1);
  const float dh = h_idx - static_cast<float>(h0);
  const float dw = w_idx - static_cast<float>(w0);

  const float w11 = dh * dw;
  const float w10 = dh - w11;
  const float w01 = dw - w11;
  const float w00 = 1.0f - dh - w01;

  const __nv_bfloat16* e00 =
      pos_embed + static_cast<std::int64_t>(h0 * kVisGridSide + w0) * kVisHidden;
  const __nv_bfloat16* e01 =
      pos_embed + static_cast<std::int64_t>(h0 * kVisGridSide + w1) * kVisHidden;
  const __nv_bfloat16* e10 =
      pos_embed + static_cast<std::int64_t>(h1 * kVisGridSide + w0) * kVisHidden;
  const __nv_bfloat16* e11 =
      pos_embed + static_cast<std::int64_t>(h1 * kVisGridSide + w1) * kVisHidden;
  __nv_bfloat16* row_x = x + static_cast<std::int64_t>(p) * kVisHidden;

  // 1152 = 144 x 8 BF16 (uint4 vectorized loads/stores).
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kVisHidden / 8) {
    const uint4 v00 = reinterpret_cast<const uint4*>(e00)[tid];
    const uint4 v01 = reinterpret_cast<const uint4*>(e01)[tid];
    const uint4 v10 = reinterpret_cast<const uint4*>(e10)[tid];
    const uint4 v11 = reinterpret_cast<const uint4*>(e11)[tid];
    const uint4 vx = reinterpret_cast<const uint4*>(row_x)[tid];
    const uint4 vb = patch_bias ? reinterpret_cast<const uint4*>(patch_bias)[tid] : uint4{};
    const auto* b00 = reinterpret_cast<const __nv_bfloat16*>(&v00);
    const auto* b01 = reinterpret_cast<const __nv_bfloat16*>(&v01);
    const auto* b10 = reinterpret_cast<const __nv_bfloat16*>(&v10);
    const auto* b11 = reinterpret_cast<const __nv_bfloat16*>(&v11);
    const auto* bx = reinterpret_cast<const __nv_bfloat16*>(&vx);
    const auto* bb = reinterpret_cast<const __nv_bfloat16*>(&vb);
    uint4 vout;
    auto* bout = reinterpret_cast<__nv_bfloat16*>(&vout);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float pe = w00 * __bfloat162float(b00[i]) + w01 * __bfloat162float(b01[i]) +
                       w10 * __bfloat162float(b10[i]) + w11 * __bfloat162float(b11[i]);
      const float pe_bf16 = __bfloat162float(__float2bfloat16_rn(pe));
      const float px = patch_bias
                           ? __bfloat162float(__float2bfloat16_rn(
                                 __bfloat162float(bx[i]) + __bfloat162float(bb[i])))
                           : __bfloat162float(bx[i]);
      bout[i] = __float2bfloat16_rn(px + pe_bf16);
    }
    reinterpret_cast<uint4*>(row_x)[tid] = vout;
  }
}

// ---------------------------------------------------------------------------------------------
// 2. Vectorized LayerNorm(1152, eps=1e-6) + Fused Residual-Add + LayerNorm (160 threads = 5 warps,
//    lanes 0..143 each own 8 contiguous BF16 = 1 uint4 -> 144 * 8 = 1152).
// ---------------------------------------------------------------------------------------------
constexpr int kLnVecs = kVisHidden / 8;  // 144
constexpr int kLnThreads = 160;          // 5 warps (>= 144)

__device__ __forceinline__ float block_sum_5warps(float v, float* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = lane < 5 ? smem[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) smem[0] = s;
  }
  __syncthreads();
  return smem[0];
}

__global__ __launch_bounds__(kLnThreads) void vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out, std::int32_t rows) {
  const std::int32_t r = static_cast<std::int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float smem[8];

  float vals[8];
  float sum = 0.0f;
  if (tid < kLnVecs) {
    const uint4 xv =
        reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(r) * kVisHidden)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[i] = __bfloat162float(xb[i]);
      sum += vals[i];
    }
  }
  const float mean = block_sum_5warps(sum, smem) * (1.0f / static_cast<float>(kVisHidden));

  float var = 0.0f;
  if (tid < kLnVecs) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float diff = vals[i] - mean;
      var += diff * diff;
    }
  }
  const float inv_std =
      rsqrtf(block_sum_5warps(var, smem) * (1.0f / static_cast<float>(kVisHidden)) +
             kVisionLayerNormEps);

  if (tid < kLnVecs) {
    const uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const uint4 bv = reinterpret_cast<const uint4*>(bias)[tid];
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    const auto* bb = reinterpret_cast<const __nv_bfloat16*>(&bv);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ob[i] = __float2bfloat16_rn((vals[i] - mean) * inv_std * __bfloat162float(wb[i]) +
                                  __bfloat162float(bb[i]));
    }
    reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(r) * kVisHidden)[tid] = ov;
  }
}

__global__ __launch_bounds__(kLnThreads) void vision_residual_add_layernorm_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ delta_bias, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ norm_b, __nv_bfloat16* __restrict__ norm_out,
    std::int32_t rows) {
  const std::int32_t r = static_cast<std::int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float smem[8];

  float vals[8];
  float sum = 0.0f;
  if (tid < kLnVecs) {
    auto* rptr = reinterpret_cast<uint4*>(residual + static_cast<std::int64_t>(r) * kVisHidden);
    const uint4 rv = rptr[tid];
    const uint4 dv =
        reinterpret_cast<const uint4*>(delta + static_cast<std::int64_t>(r) * kVisHidden)[tid];
    const uint4 dbv = delta_bias ? reinterpret_cast<const uint4*>(delta_bias)[tid] : uint4{};
    const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
    const auto* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
    const auto* dbb = reinterpret_cast<const __nv_bfloat16*>(&dbv);
    uint4 rnew;
    auto* rnb = reinterpret_cast<__nv_bfloat16*>(&rnew);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float xb = delta_bias
                           ? __bfloat162float(__float2bfloat16_rn(
                                 __bfloat162float(db[i]) + __bfloat162float(dbb[i])))
                           : __bfloat162float(db[i]);
      const __nv_bfloat16 sb = __float2bfloat16_rn(__bfloat162float(rb[i]) + xb);
      rnb[i] = sb;
      vals[i] = __bfloat162float(sb);
      sum += vals[i];
    }
    rptr[tid] = rnew;
  }
  const float mean = block_sum_5warps(sum, smem) * (1.0f / static_cast<float>(kVisHidden));

  float var = 0.0f;
  if (tid < kLnVecs) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float diff = vals[i] - mean;
      var += diff * diff;
    }
  }
  const float inv_std =
      rsqrtf(block_sum_5warps(var, smem) * (1.0f / static_cast<float>(kVisHidden)) +
             kVisionLayerNormEps);

  if (tid < kLnVecs) {
    const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[tid];
    const uint4 bv = reinterpret_cast<const uint4*>(norm_b)[tid];
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    const auto* bb = reinterpret_cast<const __nv_bfloat16*>(&bv);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ob[i] = __float2bfloat16_rn((vals[i] - mean) * inv_std * __bfloat162float(wb[i]) +
                                  __bfloat162float(bb[i]));
    }
    reinterpret_cast<uint4*>(norm_out + static_cast<std::int64_t>(r) * kVisHidden)[tid] = ov;
  }
}

// ---------------------------------------------------------------------------------------------
// 3. Fused QKV optional bias + split [N, 3, 16, 72] -> Q/K/V [16, N, 72] + 2D axial NeoX RoPE.
// ---------------------------------------------------------------------------------------------
__device__ __constant__ float kVisionInvFreq[18] = {
    1.000000000f, 0.599484250f, 0.359381366f, 0.215443469f, 0.129154967f, 0.077426368f,
    0.046415888f, 0.027825594f, 0.016681005f, 0.010000000f, 0.005994843f, 0.003593814f,
    0.002154435f, 0.001291550f, 0.000774264f, 0.000464159f, 0.000278256f, 0.000166810f,
};

__global__ __launch_bounds__(256) void vision_qkv_rope_split_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qkv_bias,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, std::int32_t grid_h, std::int32_t grid_w) {
  const std::int32_t n = grid_h * grid_w;
  const std::int32_t p = static_cast<std::int32_t>(blockIdx.x);
  if (p >= n) return;

  const std::int32_t merged_w = grid_w >> 1;
  const std::int32_t block_id = p >> 2;
  const std::int32_t sub = p & 3;
  const std::int32_t mh = block_id / merged_w;
  const std::int32_t mw = block_id - mh * merged_w;
  const float row_f = static_cast<float>((mh << 1) + (sub >> 1));
  const float col_f = static_cast<float>((mw << 1) + (sub & 1));

  __shared__ float s_cos[36];
  __shared__ float s_sin[36];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 36) {
    const float pos = tid < 18 ? row_f : col_f;
    const int f_idx = tid < 18 ? tid : tid - 18;
    const float angle = pos * kVisionInvFreq[f_idx];
    float s, c;
    sincosf(angle, &s, &c);
    s_sin[tid] = s;
    s_cos[tid] = c;
  }
  __syncthreads();

  const __nv_bfloat16* row_in = qkv + static_cast<std::int64_t>(p) * kVisQkvRows;

  constexpr int kTotalPairs = kVisHeads * (kVisHeadDim / 2);  // 576
  for (int idx = tid; idx < kTotalPairs; idx += static_cast<int>(blockDim.x)) {
    const int h = idx / 36;
    const int d = idx - h * 36;
    const int c0 = h * kVisHeadDim + d;
    const int c1 = c0 + 36;
    const float cs = s_cos[d];
    const float sn = s_sin[d];

    const std::int64_t dst_base = (static_cast<std::int64_t>(h) * n + p) * kVisHeadDim;
    const int kc0 = kVisHidden + c0;
    const int kc1 = kVisHidden + c1;
    const int vc0 = 2 * kVisHidden + c0;
    const int vc1 = 2 * kVisHidden + c1;

    if (qkv_bias != nullptr) {
      const float q0 = __bfloat162float(__float2bfloat16_rn(
          __bfloat162float(row_in[c0]) + __bfloat162float(qkv_bias[c0])));
      const float q1 = __bfloat162float(__float2bfloat16_rn(
          __bfloat162float(row_in[c1]) + __bfloat162float(qkv_bias[c1])));
      q_out[dst_base + d] = __float2bfloat16_rn(q0 * cs - q1 * sn);
      q_out[dst_base + d + 36] = __float2bfloat16_rn(q1 * cs + q0 * sn);

      const float k0 = __bfloat162float(__float2bfloat16_rn(
          __bfloat162float(row_in[kc0]) + __bfloat162float(qkv_bias[kc0])));
      const float k1 = __bfloat162float(__float2bfloat16_rn(
          __bfloat162float(row_in[kc1]) + __bfloat162float(qkv_bias[kc1])));
      k_out[dst_base + d] = __float2bfloat16_rn(k0 * cs - k1 * sn);
      k_out[dst_base + d + 36] = __float2bfloat16_rn(k1 * cs + k0 * sn);

      v_out[dst_base + d] =
          __float2bfloat16_rn(__bfloat162float(row_in[vc0]) + __bfloat162float(qkv_bias[vc0]));
      v_out[dst_base + d + 36] =
          __float2bfloat16_rn(__bfloat162float(row_in[vc1]) + __bfloat162float(qkv_bias[vc1]));
    } else {
      const float q0 = __bfloat162float(row_in[c0]);
      const float q1 = __bfloat162float(row_in[c1]);
      q_out[dst_base + d] = __float2bfloat16_rn(q0 * cs - q1 * sn);
      q_out[dst_base + d + 36] = __float2bfloat16_rn(q1 * cs + q0 * sn);

      const float k0 = __bfloat162float(row_in[kc0]);
      const float k1 = __bfloat162float(row_in[kc1]);
      k_out[dst_base + d] = __float2bfloat16_rn(k0 * cs - k1 * sn);
      k_out[dst_base + d + 36] = __float2bfloat16_rn(k1 * cs + k0 * sn);

      v_out[dst_base + d] = row_in[vc0];
      v_out[dst_base + d + 36] = row_in[vc1];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 4. Bidirectional Tiled BF16 FlashAttention (head_dim=72, m16n8k16 MMA on sm_80+, FP32 online
//    softmax; CUDA-core fallback on sm_75).
//    Input Q/K/V: [16, N, 72] BF16 -> Output O: [N, 1152] BF16 (token-major).
// ---------------------------------------------------------------------------------------------
constexpr int kFaWarps = 4;
constexpr int kFaBr = 64;        // 4 warps x 16 queries
constexpr int kFaBc = 64;        // 64 keys/values per KV tile
constexpr int kFaDPad = 80;      // 5 x 16 for m16n8k16 K-tiles (dims 72..79 zero-padded)
constexpr int kFaDBlocks = 9;    // 72 / 8 N-tiles for O output
constexpr int kFaKt = 5;         // 80 / 16 K-tiles for Q*K^T
constexpr int kFaVtStride = 72;  // 64 + 8 padding to avoid SMEM bank conflicts

__device__ __forceinline__ unsigned pack_bf162_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  unsigned u;
  memcpy(&u, &v, sizeof(u));
  return u;
}

__global__ __launch_bounds__(kFaWarps * 32) void vision_flash_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, std::int32_t N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ alignas(16) __nv_bfloat16 sK[kFaBc][kFaDPad];            // 64 x 80 x 2B = 10,240 B
  __shared__ alignas(16) __nv_bfloat16 sVt[kVisHeadDim][kFaVtStride];  // 72 x 72 x 2B = 10,368 B

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int c = lane & 3;   // 0..3
  const int head = static_cast<int>(blockIdx.y);
  const int q_block = static_cast<int>(blockIdx.x) * kFaBr;
  const int q_base = q_block + warp * 16;

  const __nv_bfloat16* Q_h = Q + static_cast<std::int64_t>(head) * N * kVisHeadDim;
  const __nv_bfloat16* K_h = K + static_cast<std::int64_t>(head) * N * kVisHeadDim;
  const __nv_bfloat16* V_h = V + static_cast<std::int64_t>(head) * N * kVisHeadDim;

  unsigned q_frag[kFaKt][4];
  const int q_row0 = q_base + g;
  const int q_row1 = q_base + g + 8;
  const bool q_ok0 = q_row0 < N;
  const bool q_ok1 = q_row1 < N;
#pragma unroll
  for (int kt = 0; kt < kFaKt; ++kt) {
    const int col0 = kt * 16 + 2 * c;
    const int col1 = col0 + 8;
    auto load_pair = [&](int row, bool ok, int col) -> unsigned {
      if (!ok || col >= kVisHeadDim) return 0u;
      const __nv_bfloat16* ptr = Q_h + static_cast<std::int64_t>(row) * kVisHeadDim + col;
      unsigned u;
      memcpy(&u, ptr, sizeof(u));
      return u;
    };
    q_frag[kt][0] = load_pair(q_row0, q_ok0, col0);
    q_frag[kt][1] = load_pair(q_row1, q_ok1, col0);
    q_frag[kt][2] = load_pair(q_row0, q_ok0, col1);
    q_frag[kt][3] = load_pair(q_row1, q_ok1, col1);
  }

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o_acc[kFaDBlocks][4];
#pragma unroll
  for (int db = 0; db < kFaDBlocks; ++db) {
    o_acc[db][0] = 0.0f;
    o_acc[db][1] = 0.0f;
    o_acc[db][2] = 0.0f;
    o_acc[db][3] = 0.0f;
  }

  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale = rsqrtf(static_cast<float>(kVisHeadDim)) * kLog2E;

  for (int j = 0; j < N; j += kFaBc) {
    constexpr int kKVVecsPerRow = kVisHeadDim / 8;  // 9
    constexpr int kKPadVecs = kFaDPad / 8;          // 10
    for (int idx = tid; idx < kFaBc * kKPadVecs; idx += kFaWarps * 32) {
      const int r = idx / kKPadVecs;
      const int v = idx - r * kKPadVecs;
      const int col = v * 8;
      const int kv = j + r;
      uint4 val{};
      if (kv < N && v < kKVVecsPerRow) {
        val = *reinterpret_cast<const uint4*>(
            K_h + static_cast<std::int64_t>(kv) * kVisHeadDim + col);
      }
      *reinterpret_cast<uint4*>(&sK[r][col]) = val;
    }
    for (int idx = tid; idx < kFaBc * kKVVecsPerRow; idx += kFaWarps * 32) {
      const int r = idx / kKVVecsPerRow;
      const int col = (idx - r * kKVVecsPerRow) * 8;
      const int kv = j + r;
      uint4 val{};
      if (kv < N) {
        val = *reinterpret_cast<const uint4*>(
            V_h + static_cast<std::int64_t>(kv) * kVisHeadDim + col);
      }
      const auto* vb = reinterpret_cast<const __nv_bfloat16*>(&val);
#pragma unroll
      for (int u = 0; u < 8; ++u) sVt[col + u][r] = vb[u];
    }
    __syncthreads();

    float S[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      S[nt][0] = 0.0f;
      S[nt][1] = 0.0f;
      S[nt][2] = 0.0f;
      S[nt][3] = 0.0f;
    }
#pragma unroll
    for (int kt = 0; kt < kFaKt; ++kt) {
      const int col0 = kt * 16 + 2 * c;
      const int col1 = col0 + 8;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int k_row = nt * 8 + g;
        unsigned b0, b1;
        memcpy(&b0, &sK[k_row][col0], sizeof(b0));
        memcpy(&b1, &sK[k_row][col1], sizeof(b1));
        mma_bf16(S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                 q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], b0, b1);
      }
    }

    float tile_m0 = -1e30f;
    float tile_m1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = j + nt * 8 + 2 * c;
      const int c1 = c0 + 1;
      S[nt][0] = (c0 < N) ? S[nt][0] * scale : -1e30f;
      S[nt][1] = (c1 < N) ? S[nt][1] * scale : -1e30f;
      S[nt][2] = (c0 < N) ? S[nt][2] * scale : -1e30f;
      S[nt][3] = (c1 < N) ? S[nt][3] * scale : -1e30f;
      tile_m0 = fmaxf(tile_m0, fmaxf(S[nt][0], S[nt][1]));
      tile_m1 = fmaxf(tile_m1, fmaxf(S[nt][2], S[nt][3]));
    }
    tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(kFullWarpMask, tile_m0, 1));
    tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(kFullWarpMask, tile_m0, 2));
    tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(kFullWarpMask, tile_m1, 1));
    tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(kFullWarpMask, tile_m1, 2));

    const float new_m0 = fmaxf(m0, tile_m0);
    const float new_m1 = fmaxf(m1, tile_m1);
    const float alpha0 = exp2f(m0 - new_m0);
    const float alpha1 = exp2f(m1 - new_m1);

#pragma unroll
    for (int db = 0; db < kFaDBlocks; ++db) {
      o_acc[db][0] *= alpha0;
      o_acc[db][1] *= alpha0;
      o_acc[db][2] *= alpha1;
      o_acc[db][3] *= alpha1;
    }
    l0 *= alpha0;
    l1 *= alpha1;
    m0 = new_m0;
    m1 = new_m1;

    float tile_l0 = 0.0f;
    float tile_l1 = 0.0f;
    unsigned p_frag[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int n0 = 2 * ks;
      const int n1 = 2 * ks + 1;
      const float p00 = exp2f(S[n0][0] - new_m0);
      const float p01 = exp2f(S[n0][1] - new_m0);
      const float p02 = exp2f(S[n0][2] - new_m1);
      const float p03 = exp2f(S[n0][3] - new_m1);
      const float p10 = exp2f(S[n1][0] - new_m0);
      const float p11 = exp2f(S[n1][1] - new_m0);
      const float p12 = exp2f(S[n1][2] - new_m1);
      const float p13 = exp2f(S[n1][3] - new_m1);
      tile_l0 += (p00 + p01) + (p10 + p11);
      tile_l1 += (p02 + p03) + (p12 + p13);
      p_frag[ks][0] = pack_bf162_u32(p00, p01);
      p_frag[ks][1] = pack_bf162_u32(p02, p03);
      p_frag[ks][2] = pack_bf162_u32(p10, p11);
      p_frag[ks][3] = pack_bf162_u32(p12, p13);
    }
    tile_l0 += __shfl_xor_sync(kFullWarpMask, tile_l0, 1);
    tile_l0 += __shfl_xor_sync(kFullWarpMask, tile_l0, 2);
    tile_l1 += __shfl_xor_sync(kFullWarpMask, tile_l1, 1);
    tile_l1 += __shfl_xor_sync(kFullWarpMask, tile_l1, 2);
    l0 += tile_l0;
    l1 += tile_l1;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k0 = ks * 16 + 2 * c;
      const int k1 = k0 + 8;
#pragma unroll
      for (int db = 0; db < kFaDBlocks; ++db) {
        const int d_row = db * 8 + g;
        unsigned b0, b1;
        memcpy(&b0, &sVt[d_row][k0], sizeof(b0));
        memcpy(&b1, &sVt[d_row][k1], sizeof(b1));
        mma_bf16(o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                 p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
  const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
  const int head_col = head * kVisHeadDim;
  if (q_ok0) {
    __nv_bfloat16* dst0 = O + static_cast<std::int64_t>(q_row0) * kVisHidden + head_col;
#pragma unroll
    for (int db = 0; db < kFaDBlocks; ++db) {
      const int col = db * 8 + 2 * c;
      const __nv_bfloat162 v =
          __floats2bfloat162_rn(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
      memcpy(dst0 + col, &v, sizeof(v));
    }
  }
  if (q_ok1) {
    __nv_bfloat16* dst1 = O + static_cast<std::int64_t>(q_row1) * kVisHidden + head_col;
#pragma unroll
    for (int db = 0; db < kFaDBlocks; ++db) {
      const int col = db * 8 + 2 * c;
      const __nv_bfloat162 v =
          __floats2bfloat162_rn(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
      memcpy(dst1 + col, &v, sizeof(v));
    }
  }
#else
  // Clean sm_75 CUDA-core FP32 online-softmax fallback (same launch geometry).
  const int tid = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int q_block = static_cast<int>(blockIdx.x) * kFaBr;
  const __nv_bfloat16* Q_h = Q + static_cast<std::int64_t>(head) * N * kVisHeadDim;
  const __nv_bfloat16* K_h = K + static_cast<std::int64_t>(head) * N * kVisHeadDim;
  const __nv_bfloat16* V_h = V + static_cast<std::int64_t>(head) * N * kVisHeadDim;
  const float scale = rsqrtf(static_cast<float>(kVisHeadDim));
  if (tid < kFaBr) {
    const int qi = q_block + tid;
    if (qi < N) {
      float qv[kVisHeadDim];
      float acc[kVisHeadDim];
      for (int d = 0; d < kVisHeadDim; ++d) {
        qv[d] = __bfloat162float(Q_h[static_cast<std::int64_t>(qi) * kVisHeadDim + d]);
        acc[d] = 0.0f;
      }
      float m = -1e30f;
      float l = 0.0f;
      for (int kv = 0; kv < N; ++kv) {
        const __nv_bfloat16* kr = K_h + static_cast<std::int64_t>(kv) * kVisHeadDim;
        const __nv_bfloat16* vr = V_h + static_cast<std::int64_t>(kv) * kVisHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kVisHeadDim; ++d) dot += qv[d] * __bfloat162float(kr[d]);
        const float s = dot * scale;
        const float nm = fmaxf(m, s);
        const float a = expf(m - nm);
        const float p = expf(s - nm);
        for (int d = 0; d < kVisHeadDim; ++d) acc[d] = acc[d] * a + p * __bfloat162float(vr[d]);
        l = l * a + p;
        m = nm;
      }
      const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
      __nv_bfloat16* dst = O + static_cast<std::int64_t>(qi) * kVisHidden + head * kVisHeadDim;
      for (int d = 0; d < kVisHeadDim; ++d) dst[d] = __float2bfloat16_rn(acc[d] * inv_l);
    }
  }
#endif
}

// ---------------------------------------------------------------------------------------------
// 5. Pointwise epilogues (bias + residual, bias + GELU tanh/erf, bias add).
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_bias_residual_add_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias, std::int64_t total, std::int32_t cols) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::int32_t c = static_cast<std::int32_t>(i % cols);
  const float xb =
      __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(bias[c])));
  residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + xb);
}

template <bool TanhApprox>
__global__ __launch_bounds__(256) void vision_bias_gelu_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, std::int64_t total, std::int32_t cols) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::int32_t c = static_cast<std::int32_t>(i % cols);
  const float v =
      __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(bias[c])));
  float y;
  if constexpr (TanhApprox) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    y = 0.5f * v * (1.0f + tanhf(inner));
  } else {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    y = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
  }
  out[i] = __float2bfloat16_rn(y);
}

__global__ __launch_bounds__(256) void vision_bias_add_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, std::int64_t total, std::int32_t cols) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::int32_t c = static_cast<std::int32_t>(i % cols);
  out[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(bias[c]));
}

// ---------------------------------------------------------------------------------------------
// 6. Scatter BF16 vision embeddings [count][hidden] into `streams` FP32 residual streams of X.
//    Vectorized uint4 path for hidden % 8 == 0 (covers 2048, 4096, 512, 256, 128, etc.).
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_embed_scatter_vec8_kernel(
    const uint4* __restrict__ embeds, const std::int32_t* __restrict__ chunk_pos,
    std::int32_t hidden, std::int32_t streams, float* __restrict__ X) {
  const int idx = static_cast<int>(blockIdx.x);
  const int t = chunk_pos[idx];
  const int n_chunks = hidden >> 3;
  for (int chunk = static_cast<int>(threadIdx.x); chunk < n_chunks;
       chunk += static_cast<int>(blockDim.x)) {
    const uint4 packed = embeds[static_cast<std::int64_t>(idx) * n_chunks + chunk];
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
    float4 lo, hi;
    float2 f = __bfloat1622float2(pairs[0]);
    lo.x = f.x;
    lo.y = f.y;
    f = __bfloat1622float2(pairs[1]);
    lo.z = f.x;
    lo.w = f.y;
    f = __bfloat1622float2(pairs[2]);
    hi.x = f.x;
    hi.y = f.y;
    f = __bfloat1622float2(pairs[3]);
    hi.z = f.x;
    hi.w = f.y;
    for (int s = 0; s < streams; ++s) {
      auto* dst = reinterpret_cast<float4*>(
          X + (static_cast<std::int64_t>(t) * streams + s) * hidden + chunk * 8);
      dst[0] = lo;
      dst[1] = hi;
    }
  }
}

__global__ __launch_bounds__(256) void vision_embed_scatter_scalar_kernel(
    const __nv_bfloat16* __restrict__ embeds, const std::int32_t* __restrict__ chunk_pos,
    std::int32_t hidden, std::int32_t streams, float* __restrict__ X) {
  const int idx = static_cast<int>(blockIdx.x);
  const int t = chunk_pos[idx];
  const __nv_bfloat16* src = embeds + static_cast<std::int64_t>(idx) * hidden;
  for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(src[d]);
    for (int s = 0; s < streams; ++s) {
      X[(static_cast<std::int64_t>(t) * streams + s) * hidden + d] = v;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// VisionCublas (cached MatmulDesc + MatrixLayouts + heuristic Algo per (m, n, k, epilogue))
// ---------------------------------------------------------------------------------------------
struct VisionCublasPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool fused = false;
};

struct VisionCublas::Impl {
  cublasLtHandle_t handle = nullptr;
  std::map<std::tuple<std::int32_t, std::int32_t, std::int32_t, std::uint8_t>, VisionCublasPlan>
      plans;
};

VisionCublas::VisionCublas() : impl_(new Impl) {
  try {
    cublas_check(cublasLtCreate(&impl_->handle), "create");
  } catch (...) {
    delete impl_;
    impl_ = nullptr;
    throw;
  }
}

VisionCublas::~VisionCublas() {
  if (impl_) {
    for (auto& [k, p] : impl_->plans) {
      if (p.a) cublasLtMatrixLayoutDestroy(p.a);
      if (p.b) cublasLtMatrixLayoutDestroy(p.b);
      if (p.d) cublasLtMatrixLayoutDestroy(p.d);
      if (p.op) cublasLtMatmulDescDestroy(p.op);
    }
    if (impl_->handle) cublasLtDestroy(impl_->handle);
    delete impl_;
  }
}

bool VisionCublas::gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                             std::int32_t m, std::int32_t n, std::int32_t k, void* workspace,
                             std::size_t workspace_bytes, cudaStream_t stream,
                             const __nv_bfloat16* bias, VisionGemmEpilogue epilogue) {
  if (m <= 0 || n <= 0 || k <= 0) return true;
  const VisionGemmEpilogue req_ep = (bias != nullptr) ? epilogue : VisionGemmEpilogue::None;
  const auto key = std::make_tuple(m, n, k, static_cast<std::uint8_t>(req_ep));
  auto it = impl_->plans.find(key);
  if (it == impl_->plans.end()) {
    VisionCublasPlan plan{};
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    try {
      cublas_check(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_16BF, k, n, k), "layout a");
      cublas_check(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_16BF, k, m, k), "layout b");
      cublas_check(cublasLtMatrixLayoutCreate(&plan.d, CUDA_R_16BF, n, m, n), "layout d");

      auto try_build = [&](VisionGemmEpilogue ep) -> bool {
        cublasLtMatmulDesc_t op = nullptr;
        cublas_check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc create");
        cublas_check(
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)),
            "transa");
        cublas_check(
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)),
            "transb");
        if (ep != VisionGemmEpilogue::None) {
          const cublasLtEpilogue_t lt_ep = (ep == VisionGemmEpilogue::GeluTanhBias)
                                               ? CUBLASLT_EPILOGUE_GELU_BIAS
                                               : CUBLASLT_EPILOGUE_BIAS;
          const cudaDataType_t bias_dt = CUDA_R_16BF;
          cublas_check(
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &lt_ep, sizeof(lt_ep)),
              "epilogue");
          cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                      &bias_dt, sizeof(bias_dt)),
                       "bias dt");
          cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                                      sizeof(bias)),
                       "bias ptr");
        }
        cublasLtMatmulPreference_t pref = nullptr;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref), "pref create");
        const std::uint64_t ws = workspace_bytes;
        cublas_check(cublasLtMatmulPreferenceSetAttribute(
                         pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)),
                     "pref ws");
        cublasLtMatmulHeuristicResult_t res{};
        int found = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            impl_->handle, op, plan.a, plan.b, plan.d, plan.d, pref, 1, &res, &found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && found > 0) {
          plan.op = op;
          plan.algo = res.algo;
          plan.fused = (ep != VisionGemmEpilogue::None);
          return true;
        }
        cublasLtMatmulDescDestroy(op);
        return false;
      };

      if (!try_build(req_ep)) {
        if (req_ep == VisionGemmEpilogue::None || !try_build(VisionGemmEpilogue::None)) {
          throw std::runtime_error("vision cuBLASLt: no algorithm for M=" + std::to_string(m) +
                                   " N=" + std::to_string(n) + " K=" + std::to_string(k));
        }
      }
      it = impl_->plans.emplace(key, plan).first;
    } catch (...) {
      if (plan.a) cublasLtMatrixLayoutDestroy(plan.a);
      if (plan.b) cublasLtMatrixLayoutDestroy(plan.b);
      if (plan.d) cublasLtMatrixLayoutDestroy(plan.d);
      if (plan.op) cublasLtMatmulDescDestroy(plan.op);
      throw;
    }
  }
  VisionCublasPlan& plan = it->second;
  if (plan.fused) {
    cublas_check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                                sizeof(bias)),
                 "bias ptr");
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublas_check(cublasLtMatmul(impl_->handle, plan.op, &alpha, w, plan.a, x, plan.b, &beta, out,
                              plan.d, out, plan.d, &plan.algo, workspace, workspace_bytes, stream),
               "matmul");
  return plan.fused || (req_ep == VisionGemmEpilogue::None);
}

// ---------------------------------------------------------------------------------------------
// Kernel Launch Wrappers
// ---------------------------------------------------------------------------------------------
void vision_pos_embed_add(__nv_bfloat16* x, const __nv_bfloat16* patch_bias,
                          const __nv_bfloat16* pos_embed, std::int32_t grid_h,
                          std::int32_t grid_w, cudaStream_t stream) {
  const std::int32_t n = grid_h * grid_w;
  if (n <= 0) return;
  vision_pos_embed_add_kernel<<<dim3(static_cast<unsigned>(n)), dim3(kLnThreads), 0, stream>>>(
      x, patch_bias, pos_embed, grid_h, grid_w);
  CUDA_CHECK(cudaGetLastError());
}

void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t rows,
                      cudaStream_t stream) {
  if (rows <= 0) return;
  vision_layernorm_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(kLnThreads), 0, stream>>>(
      x, weight, bias, out, rows);
  CUDA_CHECK(cudaGetLastError());
}

void vision_residual_add_layernorm(__nv_bfloat16* residual, const __nv_bfloat16* delta,
                                   const __nv_bfloat16* delta_bias, const __nv_bfloat16* norm_w,
                                   const __nv_bfloat16* norm_b, __nv_bfloat16* norm_out,
                                   std::int32_t rows, cudaStream_t stream) {
  if (rows <= 0) return;
  vision_residual_add_layernorm_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(kLnThreads), 0,
                                         stream>>>(residual, delta, delta_bias, norm_w, norm_b,
                                                   norm_out, rows);
  CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_rope_split(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                           __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                           std::int32_t grid_h, std::int32_t grid_w, cudaStream_t stream) {
  const std::int32_t n = grid_h * grid_w;
  if (n <= 0) return;
  vision_qkv_rope_split_kernel<<<dim3(static_cast<unsigned>(n)), dim3(256), 0, stream>>>(
      qkv, qkv_bias, q_out, k_out, v_out, grid_h, grid_w);
  CUDA_CHECK(cudaGetLastError());
}

void vision_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, __nv_bfloat16* out,
                                 std::int32_t n_patches, cudaStream_t stream) {
  if (n_patches <= 0) return;
  const dim3 grid(static_cast<unsigned>(div_up_i32(n_patches, kFaBr)),
                  static_cast<unsigned>(kVisHeads));
  vision_flash_attention_bf16_kernel<<<grid, dim3(kFaWarps * 32), 0, stream>>>(
      q, k, v, out, n_patches);
  CUDA_CHECK(cudaGetLastError());
}

void vision_bias_residual_add(__nv_bfloat16* residual, const __nv_bfloat16* x,
                              const __nv_bfloat16* bias, std::int32_t rows, std::int32_t cols,
                              cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * cols;
  if (total <= 0) return;
  vision_bias_residual_add_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0,
                                    stream>>>(residual, x, bias, total, cols);
  CUDA_CHECK(cudaGetLastError());
}

void vision_bias_gelu(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                      std::int32_t rows, std::int32_t cols, bool tanh_approx,
                      cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * cols;
  if (total <= 0) return;
  const dim3 grid(static_cast<unsigned>((total + 255) / 256));
  if (tanh_approx) {
    vision_bias_gelu_kernel<true><<<grid, dim3(256), 0, stream>>>(x, bias, out, total, cols);
  } else {
    vision_bias_gelu_kernel<false><<<grid, dim3(256), 0, stream>>>(x, bias, out, total, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void vision_bias_add(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                     std::int32_t rows, std::int32_t cols, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * cols;
  if (total <= 0) return;
  vision_bias_add_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0,
                           stream>>>(x, bias, out, total, cols);
  CUDA_CHECK(cudaGetLastError());
}

void vision_embed_scatter(const __nv_bfloat16* embeds, const std::int32_t* chunk_pos,
                          std::int32_t count, std::int32_t hidden, std::int32_t streams,
                          float* X, cudaStream_t stream) {
  if (count <= 0 || hidden <= 0 || streams <= 0) return;
  if ((hidden & 7) == 0) {
    const unsigned threads = static_cast<unsigned>(std::min<std::int32_t>(256, hidden >> 3));
    vision_embed_scatter_vec8_kernel<<<dim3(static_cast<unsigned>(count)), dim3(threads), 0,
                                       stream>>>(reinterpret_cast<const uint4*>(embeds), chunk_pos,
                                                 hidden, streams, X);
  } else {
    const unsigned threads = static_cast<unsigned>(std::min<std::int32_t>(256, hidden));
    vision_embed_scatter_scalar_kernel<<<dim3(static_cast<unsigned>(count)), dim3(threads), 0,
                                         stream>>>(embeds, chunk_pos, hidden, streams, X);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwunner::kernels
