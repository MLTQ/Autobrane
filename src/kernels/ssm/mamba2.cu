#include "kernels/ssm/mamba2.h"

#include <cmath>

namespace autobrane::kernels {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

// One thread per channel `c in [0, conv_dim)`: shifts the 4-tap conv_state across T tokens cleanly.
__global__ void mamba2_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ conv_bias,
    float* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ xbc_out,
    int T, int inter_dim, int conv_dim, int proj_dim, int K) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;

  // Load K weights + bias into registers
  float w[8];
  for (int k = 0; k < K; ++k) w[k] = __bfloat162float(conv_weight[c * K + k]);
  const float b = conv_bias ? __bfloat162float(conv_bias[c]) : 0.0f;

  // Load previous K-1 taps from conv_state[c, 1..K-1]
  float st[8];
  for (int k = 0; k < K; ++k) st[k] = conv_state[c * K + k];

  for (int t = 0; t < T; ++t) {
    // Shift left and insert current token's xBC channel at st[K-1]
    for (int k = 0; k < K - 1; ++k) st[k] = st[k + 1];
    st[K - 1] = __bfloat162float(in_proj_out[static_cast<int64_t>(t) * proj_dim + inter_dim + c]);

    float acc = b;
    for (int k = 0; k < K; ++k) acc += st[k] * w[k];
    xbc_out[static_cast<int64_t>(t) * conv_dim + c] = __float2bfloat16(silu_f32(acc));
  }

  for (int k = 0; k < K; ++k) conv_state[c * K + k] = st[k];
}

// Stage 1: Exact Mamba-2 Selective State Space recurrence.
// Grid: (num_heads, head_dim), Block: state_size (128 threads = 4 warps).
// Every block owns ONE (h, p) scalar lane and holds its entire 128-element state S[h, p, 0..127]
// in a single FP32 register per thread! Zero global state thrashing across all T tokens!
__global__ void mamba2_ssd_recurrence_kernel(
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ xbc_act,
    const float* __restrict__ A_log,
    const float* __restrict__ D_skip,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ y_pre_norm,  // [T, inter_dim] FP32
    int T, int num_heads, int head_dim, int state_size, int n_groups, float dt_floor) {
  const int h = blockIdx.x;
  const int p = blockIdx.y;
  const int n = threadIdx.x;
  if (h >= num_heads || p >= head_dim || n >= state_size) return;

  const int inter_dim = num_heads * head_dim;
  const int conv_dim = inter_dim + 2 * n_groups * state_size;
  const int proj_dim = inter_dim + conv_dim + num_heads;
  const int g = h / (num_heads / n_groups);
  const int hp = h * head_dim + p;

  const float neg_A = -expf(A_log[h]);
  const float d_val = D_skip[h];
  const float dt_b = dt_bias[h];

  const int64_t s_idx = (static_cast<int64_t>(h) * head_dim + p) * state_size + n;
  float s = ssm_state[s_idx];

  __shared__ float warp_sums[8];
  const int lane = n & 31;
  const int warp = n >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;

  for (int t = 0; t < T; ++t) {
    const float dt_raw = __bfloat162float(
        in_proj_out[static_cast<int64_t>(t) * proj_dim + inter_dim + conv_dim + h]);
    const float dt = fmaxf(softplus_f32(dt_raw + dt_b), dt_floor);
    const float dA = expf(dt * neg_A);

    const __nv_bfloat16* xbc_row = xbc_act + static_cast<int64_t>(t) * conv_dim;
    const float x_val = __bfloat162float(xbc_row[hp]);
    const float B_val = __bfloat162float(xbc_row[inter_dim + g * state_size + n]);
    const float C_val = __bfloat162float(xbc_row[inter_dim + n_groups * state_size + g * state_size + n]);

    s = dA * s + (dt * B_val) * x_val;
    float prod = s * C_val;

    // Warp + block reduction over state_size=128
    for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
    if (lane == 0) warp_sums[warp] = prod;
    __syncthreads();

    if (warp == 0) {
      float acc = (lane < num_warps) ? warp_sums[lane] : 0.0f;
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
      if (lane == 0) {
        y_pre_norm[static_cast<int64_t>(t) * inter_dim + hp] = acc + d_val * x_val;
      }
    }
    __syncthreads();
  }

  ssm_state[s_idx] = s;
}

// Stage 2: Grouped MambaRMSNormGated (norm_before_gate = false):
//   gated = y * silu(z);  out = RMSNorm_group(gated, eps) * weight
// Grid: (T, n_groups), Block: 256
__global__ void mamba2_gated_rmsnorm_kernel(
    const float* __restrict__ y_pre_norm,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ y_out,
    int inter_dim, int proj_dim, int n_groups, float eps) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int group_size = inter_dim / n_groups;
  const int base = g * group_size;

  const float* y_row = y_pre_norm + static_cast<int64_t>(t) * inter_dim + base;
  const __nv_bfloat16* z_row = in_proj_out + static_cast<int64_t>(t) * proj_dim + base;
  __nv_bfloat16* o_row = y_out + static_cast<int64_t>(t) * inter_dim + base;
  const __nv_bfloat16* w_row = norm_weight + base;

  // Cache gated values in registers when group_size <= 2048 (<= 8 floats/thread -> 0 SMEM, 2x fewer silu/expf!).
  __shared__ float smem[256];
  if (group_size <= 2048) {
    float g_reg[8];
    float s2 = 0.0f;
    int r = 0;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
      const float gv = y_row[i] * silu_f32(__bfloat162float(z_row[i]));
      g_reg[r++] = gv;
      s2 += gv * gv;
    }
    smem[threadIdx.x] = s2;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
      __syncthreads();
    }
    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(group_size) + eps);
    r = 0;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
      const float w = __bfloat162float(w_row[i]);
      o_row[i] = __float2bfloat16(g_reg[r++] * inv_rms * w);
    }
    return;
  }

  float s2 = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    const float gval = y_row[i] * silu_f32(__bfloat162float(z_row[i]));
    s2 += gval * gval;
  }
  smem[threadIdx.x] = s2;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(smem[0] / static_cast<float>(group_size) + eps);

  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    const float gval = y_row[i] * silu_f32(__bfloat162float(z_row[i]));
    const float w = __bfloat162float(w_row[i]);
    o_row[i] = __float2bfloat16(gval * inv_rms * w);
  }
}

struct Mamba2Scratch {
  float* d_y_pre = nullptr;
  std::size_t cap_elems = 0;
  int dev = -1;
  ~Mamba2Scratch() {
    if (d_y_pre) {
      int prev = 0;
      cudaGetDevice(&prev);
      if (dev >= 0) cudaSetDevice(dev);
      cudaFree(d_y_pre);
      cudaSetDevice(prev);
      d_y_pre = nullptr;
    }
  }
  float* ensure(std::size_t elems) {
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    if (d_y_pre && cur_dev == dev && elems <= cap_elems) return d_y_pre;
    if (d_y_pre) {
      int prev = cur_dev;
      if (dev >= 0 && dev != cur_dev) cudaSetDevice(dev);
      cudaFree(d_y_pre);
      if (dev >= 0 && dev != cur_dev) cudaSetDevice(prev);
      d_y_pre = nullptr;
    }
    cap_elems = elems < 65536 ? 65536 : elems;
    dev = cur_dev;
    cudaMalloc(&d_y_pre, cap_elems * sizeof(float));
    return d_y_pre;
  }
};

}  // namespace

void mamba2_conv1d_silu_bf16(
    const __nv_bfloat16* in_proj_out, const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* conv_bias, float* conv_state, __nv_bfloat16* xbc_out,
    int T, int inter_dim, int conv_dim, int num_heads, int conv_kernel, cudaStream_t stream) {
  const int proj_dim = inter_dim + conv_dim + num_heads;
  const int blocks = (conv_dim + 255) / 256;
  mamba2_conv1d_silu_kernel<<<blocks, 256, 0, stream>>>(
      in_proj_out, conv_weight, conv_bias, conv_state, xbc_out,
      T, inter_dim, conv_dim, proj_dim, conv_kernel);
}

void mamba2_ssd_and_gated_norm_bf16(
    const __nv_bfloat16* in_proj_out, const __nv_bfloat16* xbc_act,
    const float* A_log, const float* D_skip, const float* dt_bias,
    const __nv_bfloat16* norm_weight, float* ssm_state, __nv_bfloat16* y_out,
    int T, const Mamba2Params& p, cudaStream_t stream) {
  const int inter_dim = p.num_heads * p.head_dim;
  const int conv_dim = inter_dim + 2 * p.n_groups * p.state_size;
  const int proj_dim = inter_dim + conv_dim + p.num_heads;

  // Persistent per-thread scratch eliminates 23x/token cudaMallocAsync + cudaFreeAsync overhead!
  thread_local Mamba2Scratch scratch;
  float* d_y_pre = scratch.ensure(static_cast<std::size_t>(T) * inter_dim);

  dim3 grid_ssd(p.num_heads, p.head_dim);
  mamba2_ssd_recurrence_kernel<<<grid_ssd, p.state_size, 0, stream>>>(
      in_proj_out, xbc_act, A_log, D_skip, dt_bias, ssm_state, d_y_pre,
      T, p.num_heads, p.head_dim, p.state_size, p.n_groups, p.time_step_floor);

  dim3 grid_norm(T, p.n_groups);
  mamba2_gated_rmsnorm_kernel<<<grid_norm, 256, 0, stream>>>(
      d_y_pre, in_proj_out, norm_weight, y_out, inter_dim, proj_dim, p.n_groups, p.norm_eps);
}

}  // namespace autobrane::kernels
