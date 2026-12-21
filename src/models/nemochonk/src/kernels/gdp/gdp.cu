#include "kernels/gdp/gdp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "core/lechaton_cuda_check.h"

namespace lechaton::kernels {

namespace {

constexpr int kGdpFusedStride = 18528;  // Q(3072) + K(9216) + V(4608) + G(1536) + D(24) + B(72)
constexpr int kGdpQkvGateStride = 18432;
constexpr int kGdpDbStride = 96;
constexpr int kGdpQOff = 0;
constexpr int kGdpKOff = 3072;
constexpr int kGdpVOff = 12288;
constexpr int kGdpGOff = 16896;
constexpr int kGdpDOff = 18432;
constexpr int kGdpBOff = 18456;
constexpr int kGdpQkvC = 16896;
constexpr int kConvTileT = 256;

__device__ __forceinline__ float siluf(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf_gdp(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_exact(float x) {
  return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float4 ld_bf16x4(const __nv_bfloat16* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

__global__ void gdp_conv1d_silu_f32_kernel(
    float* __restrict__ mixed_qkv,
    float* __restrict__ conv_state,
    float* __restrict__ conv_state_snaps,
    const __nv_bfloat16* __restrict__ conv_w,
    int T, int conv_dim, int row_stride, int k) {
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (c >= conv_dim) return;

  float w[8];
  for (int j = 0; j < k; ++j) {
    w[j] = __bfloat162float(conv_w[static_cast<std::size_t>(c) * static_cast<std::size_t>(k) + j]);
  }
  float hist[8];
  for (int j = 0; j < k - 1; ++j) {
    hist[j] = conv_state[static_cast<std::size_t>(j) * static_cast<std::size_t>(conv_dim) + c];
  }

  const std::size_t snap_stride = static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(conv_dim);
  for (int t = 0; t < T; ++t) {
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(row_stride) + c;
    const float cur = mixed_qkv[idx];
    float acc = cur * w[k - 1];
    for (int j = 0; j < k - 1; ++j) {
      acc = fmaf(hist[j], w[j], acc);
    }
    for (int j = 0; j < k - 2; ++j) {
      hist[j] = hist[j + 1];
    }
    if (k >= 2) hist[k - 2] = cur;
    mixed_qkv[idx] = siluf(acc);
    if (conv_state_snaps != nullptr) {
      float* dst = conv_state_snaps + static_cast<std::size_t>(t) * snap_stride;
      for (int j = 0; j < k - 1; ++j) {
        dst[static_cast<std::size_t>(j) * static_cast<std::size_t>(conv_dim) + c] = hist[j];
      }
    }
  }

  for (int j = 0; j < k - 1; ++j) {
    conv_state[static_cast<std::size_t>(j) * static_cast<std::size_t>(conv_dim) + c] = hist[j];
  }
}

__global__ void gdp_split_proj_batch_f32_kernel(
    const float* __restrict__ qkv_gate_fused,
    const float* __restrict__ decay_beta_fused,
    float* __restrict__ qkv_out,
    float* __restrict__ gate_out,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int T, int conv_dim, int out_dim, int n_v_heads, int num_householder) {
  const int fused_qkvg = conv_dim + out_dim;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  const int total = T * fused_qkvg;
  if (idx < total) {
    const int t = idx / fused_qkvg;
    const int c = idx - t * fused_qkvg;
    const float v = qkv_gate_fused[idx];
    if (c < conv_dim) {
      qkv_out[static_cast<std::size_t>(t) * conv_dim + c] = v;
    } else {
      gate_out[static_cast<std::size_t>(t) * out_dim + (c - conv_dim)] = v;
    }
  }
  const int fused_db = n_v_heads * (1 + num_householder);
  if (idx < T * fused_db) {
    const int t = idx / fused_db;
    const int c = idx - t * fused_db;
    const float v = decay_beta_fused[idx];
    if (c < n_v_heads) {
      decay_out[static_cast<std::size_t>(t) * n_v_heads + c] = v;
    } else {
      beta_out[static_cast<std::size_t>(t) * (n_v_heads * num_householder) + (c - n_v_heads)] = v;
    }
  }
}

template <int K_DIM, int V_DIM>
__global__ void gdp_recurrence_reg_f32_kernel(
    const float* __restrict__ mixed_qkv,
    const float* __restrict__ decay_logits,
    const float* __restrict__ beta_logits,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_state_snaps,
    float* __restrict__ out,
    int T, int n_heads, int num_householder,
    int qkv_row_stride, int decay_row_stride, int beta_row_stride,
    bool has_lower_bound, float lower_bound) {
  constexpr int kWarps = 8;
  constexpr int kColsPerLane = K_DIM / 32;
  constexpr int kRowsPerWarp = (V_DIM + kWarps - 1) / kWarps;

  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_dim = n_heads * K_DIM;
  const int k_dim_all = n_heads * num_householder * K_DIM;

  const float a_exp = expf(__bfloat162float(A_log[h]));
  const float dt_b = __bfloat162float(dt_bias[h]);
  const float q_scale = rsqrtf(static_cast<float>(K_DIM));

  float s_reg[kRowsPerWarp][kColsPerLane];
  float* s_head = ssm_state + static_cast<std::size_t>(h) * static_cast<std::size_t>(V_DIM * K_DIM);
#pragma unroll
  for (int ri = 0; ri < kRowsPerWarp; ++ri) {
    const int r = warp * kRowsPerWarp + ri;
    if (r < V_DIM) {
      const float* s_row = s_head + static_cast<std::size_t>(r) * K_DIM + lane * kColsPerLane;
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        s_reg[ri][ci] = s_row[ci];
      }
    }
  }

  __shared__ float sm_k[K_DIM];
  __shared__ float sm_q[K_DIM];
  __shared__ float sm_v[V_DIM];

  for (int t = 0; t < T; ++t) {
    const float* tok_qkv = mixed_qkv + static_cast<std::size_t>(t) * static_cast<std::size_t>(qkv_row_stride);
    const float* q_ptr = tok_qkv + static_cast<std::size_t>(h) * K_DIM;
    const float* k_head_ptr = tok_qkv + q_dim + static_cast<std::size_t>(h) * (num_householder * K_DIM);
    const float* v_head_ptr = tok_qkv + q_dim + k_dim_all + static_cast<std::size_t>(h) * (num_householder * V_DIM);

    const float d_logit = decay_logits[static_cast<std::size_t>(t) * static_cast<std::size_t>(decay_row_stride) + h];
    float log_g = -a_exp * softplusf_exact(d_logit + dt_b);
    if (has_lower_bound && log_g < lower_bound) log_g = lower_bound;
    const float decay_fac = expf(log_g);

#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        s_reg[ri][ci] *= decay_fac;
      }
    }

    for (int p = 0; p < num_householder; ++p) {
      if (warp == 0) {
        float kv[kColsPerLane];
        float ss = 0.0f;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          const int c = lane * kColsPerLane + ci;
          kv[ci] = k_head_ptr[p * K_DIM + c];
          ss = fmaf(kv[ci], kv[ci], ss);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv_n = rsqrtf(ss + 1e-6f);
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          sm_k[lane * kColsPerLane + ci] = kv[ci] * inv_n;
        }
      } else if (warp == 1) {
        for (int r = lane; r < V_DIM; r += 32) {
          sm_v[r] = v_head_ptr[p * V_DIM + r];
        }
      }
      if (p == num_householder - 1 && warp == 2) {
        float qv[kColsPerLane];
        float ss = 0.0f;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          const int c = lane * kColsPerLane + ci;
          qv[ci] = q_ptr[c];
          ss = fmaf(qv[ci], qv[ci], ss);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv_n = rsqrtf(ss + 1e-6f) * q_scale;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          sm_q[lane * kColsPerLane + ci] = qv[ci] * inv_n;
        }
      }
      __syncthreads();

      const float b_logit =
          beta_logits[static_cast<std::size_t>(t) * static_cast<std::size_t>(beta_row_stride) +
                      h * num_householder + p];
      const float beta = 1.0f / (1.0f + expf(-b_logit));

      float k_loc[kColsPerLane];
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        k_loc[ci] = sm_k[lane * kColsPerLane + ci];
      }

#pragma unroll
      for (int ri = 0; ri < kRowsPerWarp; ++ri) {
        const int r = warp * kRowsPerWarp + ri;
        if (r < V_DIM) {
          float pred = 0.0f;
#pragma unroll
          for (int ci = 0; ci < kColsPerLane; ++ci) {
            pred = fmaf(s_reg[ri][ci], k_loc[ci], pred);
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
          const float delta = beta * (sm_v[r] - pred);
#pragma unroll
          for (int ci = 0; ci < kColsPerLane; ++ci) {
            s_reg[ri][ci] = fmaf(delta, k_loc[ci], s_reg[ri][ci]);
          }
        }
      }
      __syncthreads();
    }

    float q_loc[kColsPerLane];
#pragma unroll
    for (int ci = 0; ci < kColsPerLane; ++ci) {
      q_loc[ci] = sm_q[lane * kColsPerLane + ci];
    }
    float* out_ptr = out + (static_cast<std::size_t>(t) * n_heads + h) * V_DIM;
#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
      const int r = warp * kRowsPerWarp + ri;
      if (r < V_DIM) {
        float o_val = 0.0f;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          o_val = fmaf(s_reg[ri][ci], q_loc[ci], o_val);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o_val += __shfl_down_sync(0xffffffffu, o_val, off);
        if (lane == 0) out_ptr[r] = o_val;
      }
    }
    if (ssm_state_snaps != nullptr) {
      const std::size_t snap_state_stride =
          static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(V_DIM * K_DIM);
      float* snap_head = ssm_state_snaps + static_cast<std::size_t>(t) * snap_state_stride +
                         static_cast<std::size_t>(h) * static_cast<std::size_t>(V_DIM * K_DIM);
#pragma unroll
      for (int ri = 0; ri < kRowsPerWarp; ++ri) {
        const int r = warp * kRowsPerWarp + ri;
        if (r < V_DIM) {
          float* snap_row = snap_head + static_cast<std::size_t>(r) * K_DIM + lane * kColsPerLane;
#pragma unroll
          for (int ci = 0; ci < kColsPerLane; ++ci) {
            snap_row[ci] = s_reg[ri][ci];
          }
        }
      }
    }
  }

#pragma unroll
  for (int ri = 0; ri < kRowsPerWarp; ++ri) {
    const int r = warp * kRowsPerWarp + ri;
    if (r < V_DIM) {
      float* s_row = s_head + static_cast<std::size_t>(r) * K_DIM + lane * kColsPerLane;
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        s_row[ci] = s_reg[ri][ci];
      }
    }
  }
}

__global__ void gdp_mamba2_o_norm_f32_kernel(
    const float* __restrict__ o,
    const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ o_norm_weight,
    float* __restrict__ out,
    int n_heads, int v_dim, int gate_row_stride, float eps) {
  const int tok = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);

  const std::size_t o_base = (static_cast<std::size_t>(tok) * n_heads + h) * v_dim;
  const std::size_t g_base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(gate_row_stride) +
                             static_cast<std::size_t>(h) * v_dim;
  const int w_base = h * v_dim;

  float ss = 0.0f;
  float vals[8];
  int count = 0;
  for (int i = lane; i < v_dim; i += 32) {
    const float z = o[o_base + i] * siluf(gate[g_base + i]);
    vals[count++] = z;
    ss = fmaf(z, z, ss);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss / static_cast<float>(v_dim) + eps);

  count = 0;
  for (int i = lane; i < v_dim; i += 32) {
    out[o_base + i] = vals[count++] * inv * __bfloat162float(o_norm_weight[w_base + i]);
  }
}

// ── Prefill Phase 1+2: In-place tiled Conv1D + SiLU on strided FP32 qkv_gate [T, 18432] ────
__global__ void __launch_bounds__(256) k_gdp_save_halos_f32(
    const float* __restrict__ qkv_gate, int T, int n_tiles,
    float* __restrict__ conv_state, float* __restrict__ halo) {
  const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (c >= kGdpQkvC) return;

  const float s0 = conv_state[0ULL * kGdpQkvC + c];
  const float s1 = conv_state[1ULL * kGdpQkvC + c];
  const float s2 = conv_state[2ULL * kGdpQkvC + c];
  halo[0ULL * kGdpQkvC + c] = s0;
  halo[1ULL * kGdpQkvC + c] = s1;
  halo[2ULL * kGdpQkvC + c] = s2;

  for (int tb = 1; tb < n_tiles; ++tb) {
    const int base = tb * kConvTileT;
    halo[(static_cast<std::size_t>(tb) * 3 + 0) * kGdpQkvC + c] =
        qkv_gate[static_cast<std::size_t>(base - 3) * kGdpQkvGateStride + c];
    halo[(static_cast<std::size_t>(tb) * 3 + 1) * kGdpQkvC + c] =
        qkv_gate[static_cast<std::size_t>(base - 2) * kGdpQkvGateStride + c];
    halo[(static_cast<std::size_t>(tb) * 3 + 2) * kGdpQkvC + c] =
        qkv_gate[static_cast<std::size_t>(base - 1) * kGdpQkvGateStride + c];
  }

  if (T >= 3) {
    conv_state[0ULL * kGdpQkvC + c] = qkv_gate[static_cast<std::size_t>(T - 3) * kGdpQkvGateStride + c];
    conv_state[1ULL * kGdpQkvC + c] = qkv_gate[static_cast<std::size_t>(T - 2) * kGdpQkvGateStride + c];
    conv_state[2ULL * kGdpQkvC + c] = qkv_gate[static_cast<std::size_t>(T - 1) * kGdpQkvGateStride + c];
  } else if (T == 2) {
    conv_state[0ULL * kGdpQkvC + c] = s2;
    conv_state[1ULL * kGdpQkvC + c] = qkv_gate[0ULL * kGdpQkvGateStride + c];
    conv_state[2ULL * kGdpQkvC + c] = qkv_gate[1ULL * kGdpQkvGateStride + c];
  } else if (T == 1) {
    conv_state[0ULL * kGdpQkvC + c] = s1;
    conv_state[1ULL * kGdpQkvC + c] = s2;
    conv_state[2ULL * kGdpQkvC + c] = qkv_gate[0ULL * kGdpQkvGateStride + c];
  }
}

__global__ void __launch_bounds__(128) k_gdp_conv1d_silu_tiled_inplace_f32(
    float* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ halo,
    int T) {
  const int c = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
  if (c >= kGdpQkvC) return;
  const int tb = static_cast<int>(blockIdx.y);
  const int t0 = tb * kConvTileT;
  const int t1 = min(T, t0 + kConvTileT);

  const float4 wv = ld_bf16x4(conv_w + static_cast<std::size_t>(c) * 4);
  float s0 = halo[(static_cast<std::size_t>(tb) * 3 + 0) * kGdpQkvC + c];
  float s1 = halo[(static_cast<std::size_t>(tb) * 3 + 1) * kGdpQkvC + c];
  float s2 = halo[(static_cast<std::size_t>(tb) * 3 + 2) * kGdpQkvC + c];

  for (int t = t0; t < t1; ++t) {
    float* p = qkv_gate + static_cast<std::size_t>(t) * kGdpQkvGateStride + c;
    const float x = *p;
    const float y = fmaf(s0, wv.x, fmaf(s1, wv.y, fmaf(s2, wv.z, x * wv.w)));
    *p = siluf(y);
    s0 = s1;
    s1 = s2;
    s2 = x;
  }
}

// ── Gram-coupled B=8 token (24 Householder steps) chunk scan (from Strata ncx_gdp_prefill.cuh) ──
// Grid: dim3(24, 8) = 192 CTAs x 128 threads (4 warps x 2 dv rows = 8 dv rows/CTA), 4 CTAs/SM!
__global__ void __launch_bounds__(128, 4) k_gdp_scan_prompt_f32(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int T, bool has_lower_bound, float decay_lower_bound) {
  const int h = static_cast<int>(blockIdx.x);
  const int dv0 = static_cast<int>(blockIdx.y) * 8;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) float sK[24][128];
  __shared__ __align__(16) float sQ[8][128];
  __shared__ float sG[24][25];
  __shared__ float sAQ[8][25];
  __shared__ float sV[24][8];
  __shared__ float sSK[8][24];
  __shared__ float sSQ[8][8];
  __shared__ float sU[8][24];
  __shared__ float s_beta[24];
  __shared__ float s_gp[8];
  __shared__ float s_ge[8];
  __shared__ float s_gr[8][8];

  float4* head_state4 = reinterpret_cast<float4*>(ssm_state + static_cast<std::size_t>(h) * 64 * 128);
  float4 s0 = head_state4[static_cast<std::size_t>(dv0 + wid * 2) * 32 + lane];
  float4 s1 = head_state4[static_cast<std::size_t>(dv0 + wid * 2 + 1) * 32 + lane];

  const float neg_exp_a = -expf(__bfloat162float(A_log[h]));
  const float bias_h = __bfloat162float(dt_bias[h]);
  const float q_scale = rsqrtf(128.0f);

  for (int t0 = 0; t0 < T; t0 += 8) {
    const int tc = min(8, T - t0);
    const int mc = tc * 3;

    for (int idx = wid; idx < 32; idx += 4) {
      if (idx < 24) {
        if (idx < mc) {
          const int tl = idx / 3;
          const int u = idx - tl * 3;
          const float* row = qkv_gate + static_cast<std::size_t>(t0 + tl) * kGdpQkvGateStride;
          const float4 kv = *reinterpret_cast<const float4*>(row + kGdpKOff + (h * 3 + u) * 128 + lane * 4);
          const float ksq = wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
          const float kinv = rsqrtf(ksq + 1e-6f);
          *reinterpret_cast<float4*>(&sK[idx][lane * 4]) =
              make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
          if (lane < 8) {
            sV[idx][lane] = row[kGdpVOff + (h * 3 + u) * 64 + dv0 + lane];
          }
          if (lane == 0) {
            const float bl = decay_beta[static_cast<std::size_t>(t0 + tl) * kGdpDbStride + 24 + h * 3 + u];
            s_beta[idx] = sigmoidf_gdp(bl);
          }
        }
      } else {
        const int ql = idx - 24;
        if (ql < tc) {
          const float* row = qkv_gate + static_cast<std::size_t>(t0 + ql) * kGdpQkvGateStride;
          const float4 qv = *reinterpret_cast<const float4*>(row + kGdpQOff + h * 128 + lane * 4);
          const float qsq = wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
          const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
          *reinterpret_cast<float4*>(&sQ[ql][lane * 4]) =
              make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
        }
      }
    }
    if (tid < 8) {
      float g_val = 1.0f;
      if (tid < tc) {
        const float d_in = decay_beta[static_cast<std::size_t>(t0 + tid) * kGdpDbStride + h] + bias_h;
        float lg = neg_exp_a * softplusf_exact(d_in);
        if (has_lower_bound && lg < decay_lower_bound) lg = decay_lower_bound;
        g_val = expf(lg);
      }
      s_gp[tid] = g_val;
    }
    __syncthreads();

    if (tid < 8) {
      float f = 1.0f;
      for (int b = tid; b >= 0; --b) {
        s_gr[tid][b] = f;
        f *= s_gp[b];
      }
      s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 8) {
      const float gp_t = s_ge[tid];
      s_gp[tid] = gp_t;
      s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    for (int i = 0; i < mc; ++i) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
      const float d0 = wsum32(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
      const float d1 = wsum32(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
      if (lane == 0) {
        sSK[wid * 2 + 0][i] = d0;
        sSK[wid * 2 + 1][i] = d1;
      }
    }
    for (int q = 0; q < tc; ++q) {
      const float4 q4 = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
      const float d0 = wsum32(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
      const float d1 = wsum32(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
      if (lane == 0) {
        sSQ[wid * 2 + 0][q] = d0;
        sSQ[wid * 2 + 1][q] = d1;
      }
    }

    for (int i = 1; i < mc; ++i) {
      const float4 ki = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
      const int ti = i / 3;
      for (int j = wid; j < i; j += 4) {
        const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
        const float dot = wsum32(ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w);
        if (lane == 0) sG[i][j] = dot * s_gr[ti][j / 3];
      }
    }
    for (int q = 0; q < tc; ++q) {
      const float4 qq = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
      const int jend = 3 * (q + 1);
      for (int j = wid; j < jend; j += 4) {
        const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
        const float dot = wsum32(qq.x * kj.x + qq.y * kj.y + qq.z * kj.z + qq.w * kj.w);
        if (lane == 0) sAQ[q][j] = dot * s_gr[q][j / 3];
      }
    }
    __syncthreads();

    if (tid < 8) {
      const int r = tid;
      for (int i = 0; i < mc; ++i) {
        float acc = s_gp[i / 3] * sSK[r][i];
        for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[r][j], acc);
        sU[r][i] = s_beta[i] * (sV[i][r] - acc);
      }
      for (int q = 0; q < tc; ++q) {
        float o = s_gp[q] * sSQ[r][q];
        const int jend = 3 * (q + 1);
        for (int j = 0; j < jend; ++j) o = fmaf(sAQ[q][j], sU[r][j], o);
        out[(static_cast<std::size_t>(t0 + q) * 24 + h) * 64 + dv0 + r] = o;
      }
      for (int i = 0; i < mc; ++i) sU[r][i] *= s_ge[i / 3];
    }
    __syncthreads();

    const float g_tot = s_gp[tc - 1];
    s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
    s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
    for (int i = 0; i < mc; ++i) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
      const float w0 = sU[wid * 2 + 0][i];
      const float w1 = sU[wid * 2 + 1][i];
      s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y);
      s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
      s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y);
      s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
    }
    __syncthreads();
  }

  head_state4[static_cast<std::size_t>(dv0 + wid * 2) * 32 + lane] = s0;
  head_state4[static_cast<std::size_t>(dv0 + wid * 2 + 1) * 32 + lane] = s1;
}

// ── Zero-History Speculative Verify (Read-Only) + Single-Launch 32-Layer Commit ─────────────
__global__ void __launch_bounds__(256) k_gdp_pack_ver_fused(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ decay_beta,
    __nv_bfloat16* __restrict__ ver_fused,
    int T) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * kGdpFusedStride;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / kGdpFusedStride);
  const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * kGdpFusedStride);
  const float v = (c < kGdpQkvGateStride)
                      ? qkv_gate[static_cast<std::size_t>(t) * kGdpQkvGateStride + c]
                      : decay_beta[static_cast<std::size_t>(t) * kGdpDbStride + (c - kGdpQkvGateStride)];
  ver_fused[idx] = __float2bfloat16_rn(v);
}

__global__ void __launch_bounds__(128, 4) k_gdp_verify_ro_kernel(
    GdpCommitDesc desc, float* __restrict__ out,
    int T, bool has_lower_bound, float decay_lower_bound) {
  const int h = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int dv0 = by * 8 + wid * 2;

  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[384];
  __shared__ __align__(16) float s_v[192];

  const int qc = h * 128 + tid;
  const float4 qw = ld_bf16x4(desc.conv_w + static_cast<std::size_t>(qc) * 4);
  float qs0 = desc.conv_state[0ULL * kGdpQkvC + qc];
  float qs1 = desc.conv_state[1ULL * kGdpQkvC + qc];
  float qs2 = desc.conv_state[2ULL * kGdpQkvC + qc];

  float4 kw[3];
  float ks0[3], ks1[3], ks2[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int kc = kGdpKOff + (h * 3 + u) * 128 + tid;
    kw[u] = ld_bf16x4(desc.conv_w + static_cast<std::size_t>(kc) * 4);
    ks0[u] = desc.conv_state[0ULL * kGdpQkvC + kc];
    ks1[u] = desc.conv_state[1ULL * kGdpQkvC + kc];
    ks2[u] = desc.conv_state[2ULL * kGdpQkvC + kc];
  }

  float4 vw[3];
  float vs0[3], vs1[3], vs2[3];
  if (tid < 64) {
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int vc = kGdpVOff + (h * 3 + u) * 64 + tid;
      vw[u] = ld_bf16x4(desc.conv_w + static_cast<std::size_t>(vc) * 4);
      vs0[u] = desc.conv_state[0ULL * kGdpQkvC + vc];
      vs1[u] = desc.conv_state[1ULL * kGdpQkvC + vc];
      vs2[u] = desc.conv_state[2ULL * kGdpQkvC + vc];
    }
  }

  const float4* head_state4 = reinterpret_cast<const float4*>(desc.ssm + static_cast<std::size_t>(h) * 64 * 128);
  float4 s0 = head_state4[static_cast<std::size_t>(dv0) * 32 + lane];
  float4 s1 = head_state4[static_cast<std::size_t>(dv0 + 1) * 32 + lane];

  const float neg_exp_a = -expf(__bfloat162float(desc.A_log[h]));
  const float bias_h = __bfloat162float(desc.dt_bias[h]);
  const float q_scale = rsqrtf(128.0f);

  for (int t = 0; t < T; ++t) {
    const __nv_bfloat16* row = desc.ver_fused + static_cast<std::size_t>(t) * kGdpFusedStride;

    const float qx = __bfloat162float(row[kGdpQOff + qc]);
    const float qy = fmaf(qs0, qw.x, fmaf(qs1, qw.y, fmaf(qs2, qw.z, qx * qw.w)));
    s_q[tid] = siluf(qy);
    qs0 = qs1; qs1 = qs2; qs2 = qx;

#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int kc = kGdpKOff + (h * 3 + u) * 128 + tid;
      const float kx = __bfloat162float(row[kc]);
      const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
      s_k[u * 128 + tid] = siluf(ky);
      ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
    }
    if (tid < 64) {
#pragma unroll
      for (int u = 0; u < 3; ++u) {
        const int vc = kGdpVOff + (h * 3 + u) * 64 + tid;
        const float vx = __bfloat162float(row[vc]);
        const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
        s_v[u * 64 + tid] = siluf(vy);
        vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
      }
    }
    __syncthreads();

    const float d_in = __bfloat162float(row[kGdpDOff + h]) + bias_h;
    float lg = neg_exp_a * softplusf_exact(d_in);
    if (has_lower_bound && lg < decay_lower_bound) lg = decay_lower_bound;
    const float decay_f = expf(lg);
    s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
    s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const float4 kv = *reinterpret_cast<const float4*>(s_k + u * 128 + lane * 4);
      const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
      const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;

      const float kv0 = wsum32(s0.x * kx + s0.y * ky + s0.z * kz + s0.w * kw_);
      const float kv1 = wsum32(s1.x * kx + s1.y * ky + s1.z * kz + s1.w * kw_);
      const float beta_f = sigmoidf_gdp(__bfloat162float(row[kGdpBOff + h * 3 + u]));
      const float v0 = s_v[u * 64 + dv0];
      const float v1 = s_v[u * 64 + dv0 + 1];
      const float d0 = (v0 - kv0) * beta_f;
      const float d1 = (v1 - kv1) * beta_f;

      s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw_, s0.w);
      s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw_, s1.w);
    }

    const float4 qv = *reinterpret_cast<const float4*>(s_q + lane * 4);
    const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
    const float qx_ = qv.x * qinv, qy_ = qv.y * qinv, qz_ = qv.z * qinv, qw_ = qv.w * qinv;
    const float o0 = wsum32(s0.x * qx_ + s0.y * qy_ + s0.z * qz_ + s0.w * qw_);
    const float o1 = wsum32(s1.x * qx_ + s1.y * qy_ + s1.z * qz_ + s1.w * qw_);
    if (lane == 0) {
      float* op = out + (static_cast<std::size_t>(t) * 24 + h) * 64 + dv0;
      op[0] = o0;
      op[1] = o1;
    }
    __syncthreads();
  }
}

// Single-launch multi-layer GDP commit: grid = n_layers * 24, block = 256 (8 warps x 8 dv rows = 64 dv rows/CTA!).
__global__ void __launch_bounds__(256) k_gdp_commit_all_kernel(
    const GdpCommitDesc* __restrict__ d_descs, int n_commit,
    bool has_lower_bound, float decay_lower_bound) {
  const int bh = static_cast<int>(blockIdx.x);
  const int li = bh / 24;
  const int h = bh - li * 24;
  const GdpCommitDesc desc = d_descs[li];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int dv0 = wid * 8;

  __shared__ __align__(16) float s_k[384];
  __shared__ __align__(16) float s_v[192];

  float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f;
  float4 kw[3];
  float ks0[3], ks1[3], ks2[3];
  if (tid < 128) {
    const int qc = h * 128 + tid;
    qs0 = desc.conv_state[0ULL * kGdpQkvC + qc];
    qs1 = desc.conv_state[1ULL * kGdpQkvC + qc];
    qs2 = desc.conv_state[2ULL * kGdpQkvC + qc];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int kc = kGdpKOff + (h * 3 + u) * 128 + tid;
      kw[u] = ld_bf16x4(desc.conv_w + static_cast<std::size_t>(kc) * 4);
      ks0[u] = desc.conv_state[0ULL * kGdpQkvC + kc];
      ks1[u] = desc.conv_state[1ULL * kGdpQkvC + kc];
      ks2[u] = desc.conv_state[2ULL * kGdpQkvC + kc];
    }
  }

  float4 vw[3];
  float vs0[3], vs1[3], vs2[3];
  if (tid < 64) {
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int vc = kGdpVOff + (h * 3 + u) * 64 + tid;
      vw[u] = ld_bf16x4(desc.conv_w + static_cast<std::size_t>(vc) * 4);
      vs0[u] = desc.conv_state[0ULL * kGdpQkvC + vc];
      vs1[u] = desc.conv_state[1ULL * kGdpQkvC + vc];
      vs2[u] = desc.conv_state[2ULL * kGdpQkvC + vc];
    }
  }

  float4* head_state4 = reinterpret_cast<float4*>(desc.ssm + static_cast<std::size_t>(h) * 64 * 128);
  float4 s[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) s[r] = head_state4[static_cast<std::size_t>(dv0 + r) * 32 + lane];

  const float neg_exp_a = -expf(__bfloat162float(desc.A_log[h]));
  const float bias_h = __bfloat162float(desc.dt_bias[h]);

  for (int t = 0; t < n_commit; ++t) {
    const __nv_bfloat16* row = desc.ver_fused + static_cast<std::size_t>(t) * kGdpFusedStride;
    if (tid < 128) {
      const int qc = h * 128 + tid;
      qs0 = qs1; qs1 = qs2; qs2 = __bfloat162float(row[kGdpQOff + qc]);
#pragma unroll
      for (int u = 0; u < 3; ++u) {
        const int kc = kGdpKOff + (h * 3 + u) * 128 + tid;
        const float kx = __bfloat162float(row[kc]);
        const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
        s_k[u * 128 + tid] = siluf(ky);
        ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
      }
    }
    if (tid < 64) {
#pragma unroll
      for (int u = 0; u < 3; ++u) {
        const int vc = kGdpVOff + (h * 3 + u) * 64 + tid;
        const float vx = __bfloat162float(row[vc]);
        const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
        s_v[u * 64 + tid] = siluf(vy);
        vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
      }
    }
    __syncthreads();

    const float d_in = __bfloat162float(row[kGdpDOff + h]) + bias_h;
    float lg = neg_exp_a * softplusf_exact(d_in);
    if (has_lower_bound && lg < decay_lower_bound) lg = decay_lower_bound;
    const float decay_f = expf(lg);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f;
    }

#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const float4 kv = *reinterpret_cast<const float4*>(s_k + u * 128 + lane * 4);
      const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
      const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;
      const float beta_f = sigmoidf_gdp(__bfloat162float(row[kGdpBOff + h * 3 + u]));
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float kv_r = wsum32(s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw_);
        const float d_r = (s_v[u * 64 + dv0 + r] - kv_r) * beta_f;
        s[r].x = fmaf(d_r, kx, s[r].x); s[r].y = fmaf(d_r, ky, s[r].y);
        s[r].z = fmaf(d_r, kz, s[r].z); s[r].w = fmaf(d_r, kw_, s[r].w);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 8; ++r) head_state4[static_cast<std::size_t>(dv0 + r) * 32 + lane] = s[r];

  if (tid < 128) {
    const int qc = h * 128 + tid;
    desc.conv_state[0ULL * kGdpQkvC + qc] = qs0;
    desc.conv_state[1ULL * kGdpQkvC + qc] = qs1;
    desc.conv_state[2ULL * kGdpQkvC + qc] = qs2;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int kc = kGdpKOff + (h * 3 + u) * 128 + tid;
      desc.conv_state[0ULL * kGdpQkvC + kc] = ks0[u];
      desc.conv_state[1ULL * kGdpQkvC + kc] = ks1[u];
      desc.conv_state[2ULL * kGdpQkvC + kc] = ks2[u];
    }
  }
  if (tid < 64) {
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int vc = kGdpVOff + (h * 3 + u) * 64 + tid;
      desc.conv_state[0ULL * kGdpQkvC + vc] = vs0[u];
      desc.conv_state[1ULL * kGdpQkvC + vc] = vs1[u];
      desc.conv_state[2ULL * kGdpQkvC + vc] = vs2[u];
    }
  }
}

float* g_gdp_halo[16] = {};
std::size_t g_gdp_halo_cap[16] = {};

}  // namespace

void launch_gdp_conv1d_silu_f32(
    float* mixed_qkv, float* conv_state, const __nv_bfloat16* conv_w,
    int T, int conv_dim, int k, cudaStream_t stream, float* conv_state_snaps,
    int row_stride) {
  constexpr int kThreads = 256;
  const int stride = (row_stride > 0) ? row_stride : conv_dim;
  const int grid = (conv_dim + kThreads - 1) / kThreads;
  gdp_conv1d_silu_f32_kernel<<<grid, kThreads, 0, stream>>>(
      mixed_qkv, conv_state, conv_state_snaps, conv_w, T, conv_dim, stride, k);
}

void launch_gdp_split_proj_batch_f32(
    const float* qkv_gate_fused, const float* decay_beta_fused,
    float* qkv_out, float* gate_out, float* decay_out, float* beta_out,
    int T, int conv_dim, int out_dim, int n_v_heads, int num_householder, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const int total = T * (conv_dim + out_dim);
  const int grid = (total + kThreads - 1) / kThreads;
  gdp_split_proj_batch_f32_kernel<<<grid, kThreads, 0, stream>>>(
      qkv_gate_fused, decay_beta_fused, qkv_out, gate_out, decay_out, beta_out,
      T, conv_dim, out_dim, n_v_heads, num_householder);
}

void launch_gdp_recurrence_f32(
    const float* mixed_qkv, const float* decay_logits, const float* beta_logits,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* ssm_state, float* out,
    int T, int n_heads, int k_dim, int v_dim, int num_householder,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream,
    float* ssm_state_snaps, int qkv_row_stride, int db_row_stride) {
  const int q_dim = n_heads * k_dim;
  const int conv_dim = q_dim + n_heads * num_householder * (k_dim + v_dim);
  const int qstride = (qkv_row_stride > 0) ? qkv_row_stride : conv_dim;
  const int dstride = (db_row_stride > 0) ? db_row_stride : n_heads;
  const int bstride = (db_row_stride > 0) ? db_row_stride : (n_heads * num_householder);

  if (k_dim == 128 && v_dim == 64) {
    gdp_recurrence_reg_f32_kernel<128, 64><<<n_heads, 256, 0, stream>>>(
        mixed_qkv, decay_logits, beta_logits, A_log, dt_bias, ssm_state, ssm_state_snaps, out,
        T, n_heads, num_householder, qstride, dstride, bstride, has_decay_lower_bound, decay_lower_bound);
  } else if (k_dim == 128 && v_dim == 128) {
    gdp_recurrence_reg_f32_kernel<128, 128><<<n_heads, 256, 0, stream>>>(
        mixed_qkv, decay_logits, beta_logits, A_log, dt_bias, ssm_state, ssm_state_snaps, out,
        T, n_heads, num_householder, qstride, dstride, bstride, has_decay_lower_bound, decay_lower_bound);
  } else if (k_dim == 64 && v_dim == 64) {
    gdp_recurrence_reg_f32_kernel<64, 64><<<n_heads, 256, 0, stream>>>(
        mixed_qkv, decay_logits, beta_logits, A_log, dt_bias, ssm_state, ssm_state_snaps, out,
        T, n_heads, num_householder, qstride, dstride, bstride, has_decay_lower_bound, decay_lower_bound);
  } else {
    throw std::runtime_error("launch_gdp_recurrence_f32: unsupported (k_dim, v_dim)");
  }
}

void launch_gdp_mamba2_o_norm_f32(
    const float* o, const float* gate, const __nv_bfloat16* o_norm_weight, float* out,
    int T, int n_heads, int v_dim, float eps, cudaStream_t stream, int gate_row_stride) {
  const int gstride = (gate_row_stride > 0) ? gate_row_stride : (n_heads * v_dim);
  const dim3 grid(n_heads, T);
  gdp_mamba2_o_norm_f32_kernel<<<grid, 32, 0, stream>>>(
      o, gate, o_norm_weight, out, n_heads, v_dim, gstride, eps);
}

void launch_gdp_prefill_fused_f32(
    float* qkv_gate, const float* decay_beta, float* conv_state,
    const __nv_bfloat16* conv_w, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* ssm_state, const __nv_bfloat16* o_norm_w, float* out_o, float* out_onorm,
    int T, bool has_lower_bound, float decay_lower_bound, float eps, cudaStream_t stream) {
  if (T <= 0) return;
  int dev = 0;
  cudaGetDevice(&dev);
  dev &= 15;
  const int n_tiles = (T + kConvTileT - 1) / kConvTileT;
  const std::size_t need = static_cast<std::size_t>(n_tiles) * 3ULL * kGdpQkvC;
  if (need > g_gdp_halo_cap[dev]) {
    if (g_gdp_halo[dev]) cudaFree(g_gdp_halo[dev]);
    const std::size_t cap = std::max<std::size_t>(need, 16ULL * 3ULL * kGdpQkvC);
    LECHATON_CUDA_CHECK(cudaMalloc(&g_gdp_halo[dev], cap * sizeof(float)));
    g_gdp_halo_cap[dev] = cap;
  }
  k_gdp_save_halos_f32<<<(kGdpQkvC + 255) / 256, 256, 0, stream>>>(
      qkv_gate, T, n_tiles, conv_state, g_gdp_halo[dev]);
  k_gdp_conv1d_silu_tiled_inplace_f32<<<dim3((kGdpQkvC + 127) / 128, n_tiles), 128, 0, stream>>>(
      qkv_gate, conv_w, g_gdp_halo[dev], T);
  k_gdp_scan_prompt_f32<<<dim3(24, 8), 128, 0, stream>>>(
      qkv_gate, decay_beta, A_log, dt_bias, ssm_state, out_o,
      T, has_lower_bound, decay_lower_bound);
  launch_gdp_mamba2_o_norm_f32(
      out_o, qkv_gate + kGdpGOff, o_norm_w, out_onorm, T, 24, 64, eps, stream, kGdpQkvGateStride);
}

void launch_gdp_verify_ro_f32(
    const float* qkv_gate, const float* decay_beta, const GdpCommitDesc& desc,
    const __nv_bfloat16* o_norm_w, float* out_o, float* out_onorm,
    int T, bool has_lower_bound, float decay_lower_bound, float eps, cudaStream_t stream) {
  if (T <= 0) return;
  const std::size_t total = static_cast<std::size_t>(T) * kGdpFusedStride;
  k_gdp_pack_ver_fused<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      qkv_gate, decay_beta, desc.ver_fused, T);
  k_gdp_verify_ro_kernel<<<dim3(24, 8), 128, 0, stream>>>(
      desc, out_o, T, has_lower_bound, decay_lower_bound);
  launch_gdp_mamba2_o_norm_f32(
      out_o, qkv_gate + kGdpGOff, o_norm_w, out_onorm, T, 24, 64, eps, stream, kGdpQkvGateStride);
}

void launch_gdp_commit_all_f32(
    const GdpCommitDesc* d_descs, int n_layers, int n_commit,
    bool has_lower_bound, float decay_lower_bound, cudaStream_t stream) {
  if (n_layers <= 0 || n_commit <= 0) return;
  k_gdp_commit_all_kernel<<<n_layers * 24, 256, 0, stream>>>(
      d_descs, n_commit, has_lower_bound, decay_lower_bound);
}

}  // namespace lechaton::kernels
