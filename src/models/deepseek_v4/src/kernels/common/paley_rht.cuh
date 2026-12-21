#pragma once

// Exact single-launch CUDA kernels for LookAtMyQuant's Sylvester(q) ⊗ Paley(p) input rotation:
//   x_rot = R_in(x) = reshape((FWHT_q(reshape(x * sign_scale, [q, p])) @ paley^T), [K])
//
// Verified against live DeepSeek-V4.1-Flash-1214 spine.safetensors:
//   K = 1280 -> q =   64, p = 20
//   K = 2304 -> q =   32, p = 72
//   K = 4096 -> q = 4096, p =  1 (pure Sylvester FWHT, 16 KiB smem)
//   K = 5120 -> q =  256, p = 20
//   K = 8192 -> q = 8192, p =  1 (pure Sylvester FWHT, 32 KiB smem)

#include <cuda_runtime.h>

#include <cstdint>

namespace whalord::kernels {

#ifdef __CUDACC__

// Pure power-of-2 Sylvester FWHT with input sign_scale (handles K=4096 and K=8192 in 1 CTA/token).
// Uses coalesced float4 loads and zero-bank-conflict warp-shuffle + in-register 16-pt FWHT!
//   K=4096 ->  8 warps (256 threads), 16 elements/lane -> 16 KiB smem
//   K=8192 -> 16 warps (512 threads), 16 elements/lane -> 32 KiB smem
template <int K_DIM>
__global__ void paley_rht_pow2_kernel(
    const float* __restrict__ x,
    const float* __restrict__ sign_scale,
    float paley0,
    float* __restrict__ y,
    int batch_rows) {
  static_assert(K_DIM == 4096 || K_DIM == 8192, "Only 4096 and 8192 supported by pow2 kernel");
  constexpr int kWarps = K_DIM / 512;           // 8 for 4096, 16 for 8192
  constexpr int kThreads = kWarps * 32;         // 256 for 4096, 512 for 8192
  constexpr int kPerWarp = 512;

  __shared__ alignas(16) float sm[K_DIM];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= batch_rows) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<std::size_t>(row) * K_DIM;
  float* yr = y + static_cast<std::size_t>(row) * K_DIM;

  // 1. 100% coalesced float4 load of x * sign_scale into shared memory
  const float4* x4 = reinterpret_cast<const float4*>(xr);
  const float4* s4 = reinterpret_cast<const float4*>(sign_scale);
  float4* sm4 = reinterpret_cast<float4*>(sm);
  for (int i = tid; i < (K_DIM >> 2); i += kThreads) {
    const float4 xv = x4[i];
    const float4 sv = s4[i];
    sm4[i] = make_float4(xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w);
  }
  __syncthreads();

  // 2. Bank-conflict-free load (bank == lane) + 5-stage intra-warp + 4-stage in-register FWHT (bits 0..8)
  float reg[16];
  const int wbase = warp * kPerWarp + lane;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    reg[j] = sm[wbase + j * 32];
  }
#pragma unroll
  for (int lx = 1; lx < 32; lx <<= 1) {
    const bool hi = (lane & lx) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float other = __shfl_xor_sync(0xffffffffu, reg[j], lx);
      reg[j] = hi ? (other - reg[j]) : (reg[j] + other);
    }
  }
#pragma unroll
  for (int st = 1; st < 16; st <<= 1) {
#pragma unroll
    for (int j = 0; j < 16; j += (st << 1)) {
#pragma unroll
      for (int t = 0; t < st; ++t) {
        const float a = reg[j + t];
        const float b = reg[j + t + st];
        reg[j + t] = a + b;
        reg[j + t + st] = a - b;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    sm[wbase + j * 32] = reg[j];
  }
  __syncthreads();

  // 3. Inter-warp FWHT across the 8 or 16 warps + 100% coalesced store
  if constexpr (kWarps == 8) {
    for (int col = tid; col < kPerWarp; col += kThreads) {
      const float v0 = sm[0 * kPerWarp + col];
      const float v1 = sm[1 * kPerWarp + col];
      const float v2 = sm[2 * kPerWarp + col];
      const float v3 = sm[3 * kPerWarp + col];
      const float v4 = sm[4 * kPerWarp + col];
      const float v5 = sm[5 * kPerWarp + col];
      const float v6 = sm[6 * kPerWarp + col];
      const float v7 = sm[7 * kPerWarp + col];

      const float a0 = v0 + v1, a1 = v0 - v1;
      const float a2 = v2 + v3, a3 = v2 - v3;
      const float a4 = v4 + v5, a5 = v4 - v5;
      const float a6 = v6 + v7, a7 = v6 - v7;

      const float b0 = a0 + a2, b2 = a0 - a2;
      const float b1 = a1 + a3, b3 = a1 - a3;
      const float b4 = a4 + a6, b6 = a4 - a6;
      const float b5 = a5 + a7, b7 = a5 - a7;

      yr[0 * kPerWarp + col] = (b0 + b4) * paley0;
      yr[1 * kPerWarp + col] = (b1 + b5) * paley0;
      yr[2 * kPerWarp + col] = (b2 + b6) * paley0;
      yr[3 * kPerWarp + col] = (b3 + b7) * paley0;
      yr[4 * kPerWarp + col] = (b0 - b4) * paley0;
      yr[5 * kPerWarp + col] = (b1 - b5) * paley0;
      yr[6 * kPerWarp + col] = (b2 - b6) * paley0;
      yr[7 * kPerWarp + col] = (b3 - b7) * paley0;
    }
  } else {
    // kWarps == 16, kThreads == 512 == kPerWarp (1 column per thread, ZERO loop!)
    const int col = tid;
    float v[16];
#pragma unroll
    for (int w = 0; w < 16; ++w) v[w] = sm[w * kPerWarp + col];
#pragma unroll
    for (int st = 1; st < 16; st <<= 1) {
#pragma unroll
      for (int j = 0; j < 16; j += (st << 1)) {
#pragma unroll
        for (int t = 0; t < st; ++t) {
          const float a = v[j + t];
          const float b = v[j + t + st];
          v[j + t] = a + b;
          v[j + t + st] = a - b;
        }
      }
    }
#pragma unroll
    for (int w = 0; w < 16; ++w) yr[w * kPerWarp + col] = v[w] * paley0;
  }
}

// Warp-Shuffle Kronecker Sylvester(Q) ⊗ Paley(P) RHT kernel (1 CTA per token row, ZERO runtime `/` `%`!).
// Exact DeepSeek-V4.1 instances (all have Q multiple of 32 and P multiple of 4):
//   (Q=64,  P=20, kWarps= 8) -> K=1280  (smem =  6.7 KiB, 256 threads)
//   (Q=32,  P=72, kWarps=16) -> K=2304  (smem = 30.0 KiB, 512 threads)
//   (Q=256, P=20, kWarps=20) -> K=5120  (smem = 22.1 KiB, 640 threads -> 1 warp/column!)
template <int Q_DIM, int P_DIM, int K_WARPS>
__global__ void paley_rht_kron_kernel(
    const float* __restrict__ x,
    const float* __restrict__ sign_scale,
    const float* __restrict__ paley,
    float* __restrict__ y,
    int batch_rows) {
  static_assert((Q_DIM & 31) == 0 && (P_DIM & 3) == 0, "Q_DIM must be mult of 32 and P_DIM mult of 4");
  constexpr int K_DIM = Q_DIM * P_DIM;
  constexpr int kThreads = K_WARPS * 32;
  constexpr int Q_PER_LANE = Q_DIM / 32;
  constexpr int P4 = P_DIM >> 2;

  __shared__ alignas(16) float sm_x[K_DIM];          // [Q_DIM, P_DIM]
  __shared__ alignas(16) float sm_p[P_DIM * P_DIM];  // [P_DIM, P_DIM]

  const int row = static_cast<int>(blockIdx.x);
  if (row >= batch_rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xr = x + static_cast<std::size_t>(row) * K_DIM;
  float* yr = y + static_cast<std::size_t>(row) * K_DIM;

  // 1. 100% coalesced float4 load of x * sign_scale into sm_x and paley into sm_p
  const float4* x4 = reinterpret_cast<const float4*>(xr);
  const float4* s4 = reinterpret_cast<const float4*>(sign_scale);
  float4* sm_x4 = reinterpret_cast<float4*>(sm_x);
  for (int i = tid; i < (K_DIM >> 2); i += kThreads) {
    const float4 xv = x4[i];
    const float4 sv = s4[i];
    sm_x4[i] = make_float4(xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w);
  }
  const float4* p4 = reinterpret_cast<const float4*>(paley);
  float4* sm_p4 = reinterpret_cast<float4*>(sm_p);
  for (int i = tid; i < ((P_DIM * P_DIM) >> 2); i += kThreads) {
    sm_p4[i] = p4[i];
  }
  __syncthreads();

  // 2. Zero-barrier Warp-Shuffle + In-Register FWHT along Q_DIM for every column c in [0, P_DIM)!
  for (int c = warp; c < P_DIM; c += K_WARPS) {
    float v[Q_PER_LANE];
#pragma unroll
    for (int k = 0; k < Q_PER_LANE; ++k) {
      v[k] = sm_x[(k * 32 + lane) * P_DIM + c];
    }
    // Bits 0..4: 5-stage intra-warp butterfly (ZERO __syncthreads()!)
#pragma unroll
    for (int lx = 1; lx < 32; lx <<= 1) {
      const bool hi = (lane & lx) != 0;
#pragma unroll
      for (int k = 0; k < Q_PER_LANE; ++k) {
        const float other = __shfl_xor_sync(0xffffffffu, v[k], lx);
        v[k] = hi ? (other - v[k]) : (v[k] + other);
      }
    }
    // Upper bits (>= 5): in-register butterfly across Q_PER_LANE (1 for Q=32, 2 for Q=64, 8 for Q=256)
    if constexpr (Q_PER_LANE > 1) {
#pragma unroll
      for (int st = 1; st < Q_PER_LANE; st <<= 1) {
#pragma unroll
        for (int j = 0; j < Q_PER_LANE; j += (st << 1)) {
#pragma unroll
          for (int t = 0; t < st; ++t) {
            const float a = v[j + t];
            const float b = v[j + t + st];
            v[j + t] = a + b;
            v[j + t + st] = a - b;
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < Q_PER_LANE; ++k) {
      sm_x[(k * 32 + lane) * P_DIM + c] = v[k];
    }
  }
  __syncthreads();

  // 3. Vectorized float4 right-multiply [Q_DIM, P_DIM] @ paley^T with dual accumulators
  for (int idx = tid; idx < K_DIM; idx += kThreads) {
    const int r = idx / P_DIM;
    const int j = idx - r * P_DIM;
    const float4* sx4 = reinterpret_cast<const float4*>(sm_x + r * P_DIM);
    const float4* sp4 = reinterpret_cast<const float4*>(sm_p + j * P_DIM);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int c = 0; c < P4; ++c) {
      const float4 xv = sx4[c];
      const float4 pv = sp4[c];
      acc0 = fmaf(xv.x, pv.x, acc0);
      acc1 = fmaf(xv.y, pv.y, acc1);
      acc0 = fmaf(xv.z, pv.z, acc0);
      acc1 = fmaf(xv.w, pv.w, acc1);
    }
    yr[idx] = acc0 + acc1;
  }
}

inline void launch_paley_rht_in(
    const float* x,
    const float* sign_scale,
    const float* paley,
    float* y,
    int batch_rows,
    int K,
    float paley0_host = 1.0f,
    cudaStream_t stream = nullptr) {
  switch (K) {
    case 1280:
      paley_rht_kron_kernel<64, 20, 8><<<batch_rows, 256, 0, stream>>>(x, sign_scale, paley, y, batch_rows);
      break;
    case 2304:
      paley_rht_kron_kernel<32, 72, 16><<<batch_rows, 512, 0, stream>>>(x, sign_scale, paley, y, batch_rows);
      break;
    case 5120:
      paley_rht_kron_kernel<256, 20, 20><<<batch_rows, 640, 0, stream>>>(x, sign_scale, paley, y, batch_rows);
      break;
    case 4096:
      paley_rht_pow2_kernel<4096><<<batch_rows, 256, 0, stream>>>(x, sign_scale, paley0_host, y, batch_rows);
      break;
    case 8192:
      paley_rht_pow2_kernel<8192><<<batch_rows, 512, 0, stream>>>(x, sign_scale, paley0_host, y, batch_rows);
      break;
    default:
      break;
  }
}

#endif  // __CUDACC__

}  // namespace whalord::kernels
