#include "kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace choir {

static inline void checkCuda(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[choir-cuda] %s failed: %s\n", what, cudaGetErrorString(err));
    }
}

static inline void checkCublas(cublasStatus_t st, const char *what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[choir-cublas] %s failed: status=%d\n", what, int(st));
    }
}

// ── Host BF16 helpers ─────────────────────────────────────────────────────────

uint16_t floatToBf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return uint16_t((u + bias) >> 16);
}

float bf16ToFloat(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// ── Device lifecycle & memory ─────────────────────────────────────────────────

bool gpuInit(GpuContext &ctx, int preferredDevice, std::string *err) {
    int count = 0;
    cudaError_t ce = cudaGetDeviceCount(&count);
    if (ce != cudaSuccess || count <= 0) {
        if (err) *err = std::string("No CUDA GPU available: ") + cudaGetErrorString(ce);
        return false;
    }

    int chosen = 0;
    if (preferredDevice >= 0 && preferredDevice < count) {
        chosen = preferredDevice;
    } else {
        // Pick GPU with the most free VRAM (so busy GPUs on multi-GPU systems don't OOM)
        size_t bestFree = 0;
        for (int d = 0; d < count; ++d) {
            if (cudaSetDevice(d) != cudaSuccess) continue;
            size_t freeB = 0, totalB = 0;
            if (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess) {
                if (freeB > bestFree) {
                    bestFree = freeB;
                    chosen = d;
                }
            }
        }
    }

    ce = cudaSetDevice(chosen);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce);
        return false;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, chosen);
    ctx.deviceId = chosen;
    ctx.deviceName = prop.name;

    cudaStream_t st = nullptr;
    ce = cudaStreamCreate(&st);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaStreamCreate failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ctx.stream = st;

    cublasHandle_t handle = nullptr;
    cublasStatus_t cb = cublasCreate(&handle);
    if (cb != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasCreate failed";
        cudaStreamDestroy(st);
        ctx.stream = nullptr;
        return false;
    }
    cublasSetStream(handle, st);
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    ctx.cublas = handle;

    gpuQueryMem(ctx);
    return true;
}

void gpuShutdown(GpuContext &ctx) {
    if (ctx.deviceId >= 0) {
        cudaSetDevice(ctx.deviceId);
    }
    if (ctx.stream) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream));
    }
    if (ctx.cublas) {
        cublasDestroy(static_cast<cublasHandle_t>(ctx.cublas));
        ctx.cublas = nullptr;
    }
    if (ctx.stream) {
        cudaStreamDestroy(static_cast<cudaStream_t>(ctx.stream));
        ctx.stream = nullptr;
    }
    if (ctx.deviceId >= 0) {
        cudaDeviceSynchronize();
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, ctx.deviceId) == cudaSuccess && pool) {
            cudaMemPoolTrimTo(pool, 0);
        }
    }
}

void gpuBindDevice(int deviceId) {
    if (deviceId >= 0) {
        cudaSetDevice(deviceId);
    }
}

void gpuQueryMem(GpuContext &ctx) {
    cudaSetDevice(ctx.deviceId);
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess) {
        ctx.freeMemBytes = freeB;
        ctx.totalMemBytes = totalB;
    }
}

void *gpuAlloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void *ptr = nullptr;
    cudaError_t ce = cudaMalloc(&ptr, bytes);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[choir-cuda] cudaMalloc(%zu bytes) failed: %s\n", bytes, cudaGetErrorString(ce));
        return nullptr;
    }
    return ptr;
}

void gpuFree(void *ptr) {
    if (ptr) cudaFree(ptr);
}

void gpuMemsetZero(void *ptr, size_t bytes, void *stream) {
    if (!ptr || bytes == 0) return;
    checkCuda(cudaMemsetAsync(ptr, 0, bytes, static_cast<cudaStream_t>(stream)), "cudaMemsetAsync");
}

void gpuMemcpyH2D(void *dst, const void *src, size_t bytes, void *stream) {
    if (bytes == 0) return;
    if (stream) {
        checkCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)), "H2D");
    } else {
        checkCuda(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "H2D");
    }
}

void gpuMemcpyD2H(void *dst, const void *src, size_t bytes, void *stream) {
    if (bytes == 0) return;
    if (stream) {
        checkCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)), "D2H");
    } else {
        checkCuda(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "D2H");
    }
}

void gpuMemcpyD2D(void *dst, const void *src, size_t bytes, void *stream) {
    if (bytes == 0) return;
    checkCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)), "D2D");
}

void gpuSync(void *stream) {
    if (stream) {
        checkCuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "streamSync");
    } else {
        checkCuda(cudaDeviceSynchronize(), "devSync");
    }
}

// ── cuBLAS GEMM helpers ───────────────────────────────────────────────────────

void gpuLinearBF16(GpuContext &ctx,
                   const uint16_t *A, const uint16_t *B, uint16_t *C,
                   int M, int N, int K,
                   float alpha, float beta) {
    // Row-major: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
    // Col-major: C^T[N, M] = alpha * (B^T)^T [N, K] @ A^T[K, M] + beta * C^T[N, M]
    checkCublas(cublasGemmEx(
        static_cast<cublasHandle_t>(ctx.cublas),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gpuLinearBF16");
}

void gpuLinearBF16ToF32(GpuContext &ctx,
                        const uint16_t *A, const uint16_t *B, float *C,
                        int M, int N, int K,
                        float alpha, float beta) {
    checkCublas(cublasGemmEx(
        static_cast<cublasHandle_t>(ctx.cublas),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gpuLinearBF16ToF32");
}

void gpuGemmBF16(GpuContext &ctx,
                 bool transA, bool transB,
                 const uint16_t *A, const uint16_t *B, uint16_t *C,
                 int M, int N, int K,
                 float alpha, float beta) {
    // Row-major C[M,N] = op(A)[M,K] @ op(B)[K,N]
    // Col-major C^T[N,M] = op(B)^T[N,K] @ op(A)^T[K,M]
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldB = transB ? K : N;
    int ldA = transA ? M : K;
    checkCublas(cublasGemmEx(
        static_cast<cublasHandle_t>(ctx.cublas),
        opB, opA,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, ldB,
        A, CUDA_R_16BF, ldA,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gpuGemmBF16");
}

void gpuStridedBatchedLinearBF16(GpuContext &ctx,
                                 const uint16_t *A, long long strideA,
                                 const uint16_t *B, long long strideB,
                                 uint16_t *C, long long strideC,
                                 int M, int N, int K, int batchCount,
                                 float alpha, float beta) {
    checkCublas(cublasGemmStridedBatchedEx(
        static_cast<cublasHandle_t>(ctx.cublas),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K, strideB,
        A, CUDA_R_16BF, K, strideA,
        &beta,
        C, CUDA_R_16BF, N, strideC,
        batchCount,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gpuStridedBatchedLinearBF16");
}

void gpuStridedBatchedGemmBF16(GpuContext &ctx,
                               bool transA, bool transB,
                               const uint16_t *A, long long strideA,
                               const uint16_t *B, long long strideB,
                               uint16_t *C, long long strideC,
                               int M, int N, int K, int batchCount,
                               float alpha, float beta) {
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldB = transB ? K : N;
    int ldA = transA ? M : K;
    checkCublas(cublasGemmStridedBatchedEx(
        static_cast<cublasHandle_t>(ctx.cublas),
        opB, opA,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, ldB, strideB,
        A, CUDA_R_16BF, ldA, strideA,
        &beta,
        C, CUDA_R_16BF, N, strideC,
        batchCount,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gpuStridedBatchedGemmBF16");
}

// ── Warp & Block reduction helpers ────────────────────────────────────────────

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float blockReduceSum256(float val, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warpReduceSum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem[lane] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float blockReduceSum128(float val, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warpReduceSum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 4) ? smem[lane] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float blockReduceSumVarFwd(float val, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nWarps = (blockDim.x + 31) >> 5;
    val = warpReduceSum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float warpAllReduceSumFwd(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// ── Embedding lookup ──────────────────────────────────────────────────────────

__global__ void embedLookupKernel(const int32_t *__restrict__ ids,
                                  const __nv_bfloat16 *__restrict__ table,
                                  __nv_bfloat16 *__restrict__ out,
                                  int N_tokens, int D) {
    int tok = blockIdx.x;
    if (tok >= N_tokens) return;
    int id = ids[tok];
    const __nv_bfloat16 *src = table + size_t(id) * D;
    __nv_bfloat16 *dst = out + size_t(tok) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

void kEmbedLookupBF16(void *stream, const int32_t *ids, const uint16_t *embedTable,
                      uint16_t *out, int N_tokens, int D) {
    if (N_tokens <= 0) return;
    embedLookupKernel<<<N_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, reinterpret_cast<const __nv_bfloat16 *>(embedTable),
        reinterpret_cast<__nv_bfloat16 *>(out), N_tokens, D);
}

// ── RMSNorm ───────────────────────────────────────────────────────────────────

__global__ void rmsNormKernel(const __nv_bfloat16 *__restrict__ x,
                              const __nv_bfloat16 *__restrict__ w,
                              __nv_bfloat16 *__restrict__ out,
                              int N_rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16 *xr = x + size_t(row) * D;
    __nv_bfloat16 *orow = out + size_t(row) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    __shared__ float smem[8];
    float sumSq = blockReduceSum256(sq, smem);
    float inv = rsqrtf(sumSq / float(D) + eps);

    if (w) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(xr[d]) * inv * __bfloat162float(w[d]);
            orow[d] = __float2bfloat16(v);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(xr[d]) * inv;
            orow[d] = __float2bfloat16(v);
        }
    }
}

void kRmsNormBF16(void *stream, const uint16_t *x, const uint16_t *w,
                  uint16_t *out, int N_rows, int D, float eps) {
    if (N_rows <= 0) return;
    rmsNormKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x),
        reinterpret_cast<const __nv_bfloat16 *>(w),
        reinterpret_cast<__nv_bfloat16 *>(out),
        N_rows, D, eps);
}

// ── Fused QK-Norm + Half-Split FP32 RoPE ──────────────────────────────────────

__global__ void qkNormRopeKernel(__nv_bfloat16 *__restrict__ q,
                                 __nv_bfloat16 *__restrict__ k,
                                 const __nv_bfloat16 *__restrict__ qNormW,
                                 const __nv_bfloat16 *__restrict__ kNormW,
                                 const int32_t *__restrict__ posIds,
                                 int posOffset,
                                 int B, int S, int Hq, int Hkv, int Dh,
                                 float eps, float ropeTheta) {
    // Grid: (B * S, Hq + Hkv), Block: 128 threads (Dh = 128)
    int bs = blockIdx.x;
    int hIdx = blockIdx.y;
    int tid = threadIdx.x;
    if (bs >= B * S || tid >= Dh) return;

    int s = bs % S;
    int pos = posIds ? posIds[bs] : (posOffset + s);

    bool isQ = (hIdx < Hq);
    int h = isQ ? hIdx : (hIdx - Hq);
    int nH = isQ ? Hq : Hkv;
    __nv_bfloat16 *vec = (isQ ? q : k) + (size_t(bs) * nH + h) * Dh;
    const __nv_bfloat16 *nw = isQ ? qNormW : kNormW;

    float v = __bfloat162float(vec[tid]);
    __shared__ float smem[8];
    float sumSq = blockReduceSumVarFwd(v * v, smem);
    float inv = rsqrtf(sumSq / float(Dh) + eps);
    if (nw) v = v * inv * __bfloat162float(nw[tid]);
    else    v = v * inv;

    // Store normed value in shared memory for half-split RoPE (supports Dh <= 256)
    __shared__ float xBuf[256];
    xBuf[tid] = v;
    __syncthreads();

    int half = Dh >> 1;
    if (tid < half) {
        float invFreq = 1.0f / powf(ropeTheta, (2.0f * float(tid)) / float(Dh));
        float ang = float(pos) * invFreq;
        float c = cosf(ang);
        float sn = sinf(ang);
        float x1 = xBuf[tid];
        float x2 = xBuf[tid + half];
        vec[tid]        = __float2bfloat16(x1 * c - x2 * sn);
        vec[tid + half] = __float2bfloat16(x2 * c + x1 * sn);
    }
}

void kQkNormRopeBF16(void *stream,
                     uint16_t *q, uint16_t *k,
                     const uint16_t *qNormW, const uint16_t *kNormW,
                     const int32_t *posIds, int posOffset,
                     int B, int S, int Hq, int Hkv, int Dh,
                     float eps, float ropeTheta) {
    if (B * S <= 0) return;
    dim3 grid(B * S, Hq + Hkv);
    qkNormRopeKernel<<<grid, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(q),
        reinterpret_cast<__nv_bfloat16 *>(k),
        reinterpret_cast<const __nv_bfloat16 *>(qNormW),
        reinterpret_cast<const __nv_bfloat16 *>(kNormW),
        posIds, posOffset, B, S, Hq, Hkv, Dh, eps, ropeTheta);
}

// ── KV Cache Append ───────────────────────────────────────────────────────────

__global__ void appendKvCacheKernel(const __nv_bfloat16 *__restrict__ kIn,
                                    const __nv_bfloat16 *__restrict__ vIn,
                                    __nv_bfloat16 *__restrict__ kCache,
                                    __nv_bfloat16 *__restrict__ vCache,
                                    int posOffset, int B, int S, int Hkv, int maxSeq, int Dh) {
    // Grid: (B * S, Hkv), Block: Dh (128)
    int bs = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (bs >= B * S || h >= Hkv || d >= Dh) return;
    int b = bs / S;
    int s = bs % S;
    size_t inOff = ((size_t(b) * S + s) * Hkv + h) * Dh + d;
    size_t dstOff = ((size_t(b) * Hkv + h) * maxSeq + (posOffset + s)) * Dh + d;
    kCache[dstOff] = kIn[inOff];
    vCache[dstOff] = vIn[inOff];
}

void kAppendKvCacheBF16(void *stream,
                        const uint16_t *kIn, const uint16_t *vIn,
                        uint16_t *kCache, uint16_t *vCache,
                        int posOffset, int B, int S, int Hkv, int maxSeq, int Dh) {
    if (B * S <= 0) return;
    dim3 grid(B * S, Hkv);
    appendKvCacheKernel<<<grid, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(kIn),
        reinterpret_cast<const __nv_bfloat16 *>(vIn),
        reinterpret_cast<__nv_bfloat16 *>(kCache),
        reinterpret_cast<__nv_bfloat16 *>(vCache),
        posOffset, B, S, Hkv, maxSeq, Dh);
}

// ── Causal GQA Attention (Online Flash Softmax in FP32, works for Prefill & Decode) ─

// Warp-per-head Online Flash Softmax for Dh % 32 == 0 && Dh <= 256:
// ZERO __syncthreads() per key token (pure warp __shfl_xor_sync QK reduction -> 5-15x faster!).
template <int D_PER_LANE>
__global__ void gqaAttentionWarpKernel(const __nv_bfloat16 *__restrict__ q,
                                       const __nv_bfloat16 *__restrict__ kCache,
                                       const __nv_bfloat16 *__restrict__ vCache,
                                       __nv_bfloat16 *__restrict__ out,
                                       int B, int S, int posOffset,
                                       int Hq, int Hkv, int maxSeq, int Dh) {
    const int bs = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31
    if (bs >= B * S || hq >= Hq) return;

    const int b = bs / S;
    const int s = bs % S;
    const int kvGroup = Hq / Hkv;
    const int hkv = hq / kvGroup;
    const int maxKeyPos = posOffset + s;
    const float scale = rsqrtf(float(Dh));

    const __nv_bfloat16 *qPtr = q + ((size_t(b) * S + s) * Hq + hq) * Dh;
    float qv[D_PER_LANE];
#pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        qv[i] = __bfloat162float(qPtr[lane + i * 32]) * scale;
    }

    const __nv_bfloat16 *kBase = kCache + (size_t(b) * Hkv + hkv) * maxSeq * Dh;
    const __nv_bfloat16 *vBase = vCache + (size_t(b) * Hkv + hkv) * maxSeq * Dh;

    float mMax = -1e30f;
    float lSum = 0.0f;
    float acc[D_PER_LANE];
#pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) acc[i] = 0.0f;

    for (int t = 0; t <= maxKeyPos; ++t) {
        const __nv_bfloat16 *kt = kBase + size_t(t) * Dh;
        const __nv_bfloat16 *vt = vBase + size_t(t) * Dh;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            dot = fmaf(qv[i], __bfloat162float(kt[lane + i * 32]), dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float mNew = fmaxf(mMax, dot);
        const float expOld = __expf(mMax - mNew);
        const float p = __expf(dot - mNew);
        lSum = lSum * expOld + p;
#pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            acc[i] = fmaf(p, __bfloat162float(vt[lane + i * 32]), acc[i] * expOld);
        }
        mMax = mNew;
    }

    const float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    __nv_bfloat16 *oPtr = out + ((size_t(b) * S + s) * Hq + hq) * Dh;
#pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        oPtr[lane + i * 32] = __float2bfloat16(acc[i] * invL);
    }
}

__global__ void gqaAttentionKernel(const __nv_bfloat16 *__restrict__ q,
                                   const __nv_bfloat16 *__restrict__ kCache,
                                   const __nv_bfloat16 *__restrict__ vCache,
                                   __nv_bfloat16 *__restrict__ out,
                                   int B, int S, int posOffset,
                                   int Hq, int Hkv, int maxSeq, int Dh) {
    // Fallback for non-standard Dh
    int bs = blockIdx.x;
    int hq = blockIdx.y;
    int d = threadIdx.x;
    if (bs >= B * S || hq >= Hq || d >= Dh) return;

    int b = bs / S;
    int s = bs % S;
    int kvGroup = Hq / Hkv;
    int hkv = hq / kvGroup;
    int maxKeyPos = posOffset + s;

    float scale = rsqrtf(float(Dh));
    float qv = __bfloat162float(q[((size_t(b) * S + s) * Hq + hq) * Dh + d]) * scale;

    const __nv_bfloat16 *kBase = kCache + (size_t(b) * Hkv + hkv) * maxSeq * Dh;
    const __nv_bfloat16 *vBase = vCache + (size_t(b) * Hkv + hkv) * maxSeq * Dh;

    float mMax = -1e30f;
    float lSum = 0.0f;
    float acc = 0.0f;
    __shared__ float smem[8];

    for (int t = 0; t <= maxKeyPos; ++t) {
        float kv = __bfloat162float(kBase[size_t(t) * Dh + d]);
        float score = blockReduceSumVarFwd(qv * kv, smem);

        float mNew = fmaxf(mMax, score);
        float expOld = expf(mMax - mNew);
        float p = expf(score - mNew);
        lSum = lSum * expOld + p;
        float vv = __bfloat162float(vBase[size_t(t) * Dh + d]);
        acc = acc * expOld + p * vv;
        mMax = mNew;
    }

    float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    out[((size_t(b) * S + s) * Hq + hq) * Dh + d] = __float2bfloat16(acc * invL);
}

void kGqaAttentionBF16(void *stream,
                       const uint16_t *q,
                       const uint16_t *kCache, const uint16_t *vCache,
                       uint16_t *out,
                       int B, int S, int posOffset,
                       int Hq, int Hkv, int maxSeq, int Dh) {
    if (B * S <= 0) return;
    dim3 grid(B * S, Hq);
    auto st = static_cast<cudaStream_t>(stream);
    const auto *qb = reinterpret_cast<const __nv_bfloat16 *>(q);
    const auto *kb = reinterpret_cast<const __nv_bfloat16 *>(kCache);
    const auto *vb = reinterpret_cast<const __nv_bfloat16 *>(vCache);
    auto *ob = reinterpret_cast<__nv_bfloat16 *>(out);
    if (Dh == 64) {
        gqaAttentionWarpKernel<2><<<grid, 32, 0, st>>>(qb, kb, vb, ob, B, S, posOffset, Hq, Hkv, maxSeq, Dh);
    } else if (Dh == 128) {
        gqaAttentionWarpKernel<4><<<grid, 32, 0, st>>>(qb, kb, vb, ob, B, S, posOffset, Hq, Hkv, maxSeq, Dh);
    } else if (Dh == 256) {
        gqaAttentionWarpKernel<8><<<grid, 32, 0, st>>>(qb, kb, vb, ob, B, S, posOffset, Hq, Hkv, maxSeq, Dh);
    } else {
        gqaAttentionKernel<<<grid, Dh, 0, st>>>(qb, kb, vb, ob, B, S, posOffset, Hq, Hkv, maxSeq, Dh);
    }
}

// ── Elementwise / Residual Kernels (uint4 = 8 BF16s vectorized) ───────────────

__global__ void siluMulKernel(const __nv_bfloat16 *__restrict__ gate,
                              const __nv_bfloat16 *__restrict__ up,
                              __nv_bfloat16 *__restrict__ out, int N) {
    if ((N & 7) == 0) {
        int i8 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i8 >= (N >> 3)) return;
        const uint4 g8 = reinterpret_cast<const uint4 *>(gate)[i8];
        const uint4 u8 = reinterpret_cast<const uint4 *>(up)[i8];
        auto op2 = [](uint32_t gu, uint32_t uu) -> uint32_t {
            const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gu));
            const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uu));
            const float r0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
            const float r1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
            const __nv_bfloat162 b = __floats2bfloat162_rn(r0, r1);
            return *reinterpret_cast<const uint32_t *>(&b);
        };
        reinterpret_cast<uint4 *>(out)[i8] = make_uint4(
            op2(g8.x, u8.x), op2(g8.y, u8.y), op2(g8.z, u8.z), op2(g8.w, u8.w));
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float sg = g / (1.0f + __expf(-g));
    out[i] = __float2bfloat16(sg * u);
}

void kSiluMulBF16(void *stream, const uint16_t *gate, const uint16_t *up,
                  uint16_t *out, int N) {
    if (N <= 0) return;
    int work = ((N & 7) == 0) ? (N >> 3) : N;
    int blocks = (work + 255) / 256;
    siluMulKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(gate),
        reinterpret_cast<const __nv_bfloat16 *>(up),
        reinterpret_cast<__nv_bfloat16 *>(out), N);
}

__global__ void addInplaceKernel(__nv_bfloat16 *__restrict__ dst,
                                 const __nv_bfloat16 *__restrict__ src, int N) {
    if ((N & 7) == 0) {
        int i8 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i8 >= (N >> 3)) return;
        uint4 *d8 = reinterpret_cast<uint4 *>(dst);
        const uint4 s = reinterpret_cast<const uint4 *>(src)[i8];
        uint4 d = d8[i8];
        auto op2 = [](uint32_t du, uint32_t su) -> uint32_t {
            const float2 df = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&du));
            const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&su));
            const __nv_bfloat162 b = __floats2bfloat162_rn(df.x + sf.x, df.y + sf.y);
            return *reinterpret_cast<const uint32_t *>(&b);
        };
        d.x = op2(d.x, s.x); d.y = op2(d.y, s.y); d.z = op2(d.z, s.z); d.w = op2(d.w, s.w);
        d8[i8] = d;
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

void kAddInplaceBF16(void *stream, uint16_t *dst, const uint16_t *src, int N) {
    if (N <= 0) return;
    int work = ((N & 7) == 0) ? (N >> 3) : N;
    int blocks = (work + 255) / 256;
    addInplaceKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst),
        reinterpret_cast<const __nv_bfloat16 *>(src), N);
}

__global__ void addScaledInplaceKernel(__nv_bfloat16 *__restrict__ dst,
                                       const __nv_bfloat16 *__restrict__ src,
                                       float scale, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + scale * __bfloat162float(src[i]));
}

void kAddScaledInplaceBF16(void *stream, uint16_t *dst, const uint16_t *src, float scale, int N) {
    if (N <= 0) return;
    int blocks = (N + 255) / 256;
    addScaledInplaceKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst),
        reinterpret_cast<const __nv_bfloat16 *>(src), scale, N);
}

__global__ void addBroadcastVecKernel(__nv_bfloat16 *__restrict__ dst,
                                      const float *__restrict__ vec,
                                      int N_rows, int D, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_rows * D) return;
    int d = idx % D;
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + scale * vec[d]);
}

void kAddBroadcastVecBF16(void *stream, uint16_t *dst, const float *vecF32,
                          int N_rows, int D, float scale) {
    int N = N_rows * D;
    if (N <= 0) return;
    int blocks = (N + 255) / 256;
    addBroadcastVecKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst), vecF32, N_rows, D, scale);
}

__global__ void addPerStrandBiasKernel(__nv_bfloat16 *__restrict__ dst,
                                       const __nv_bfloat16 *__restrict__ biasBF16,
                                       const float *__restrict__ biasF32,
                                       int B_ep, int K, int S, int D, float scale) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B_ep) * K * S * D;
    if (idx >= total) return;
    int d = int(idx % D);
    size_t row = idx / (size_t(S) * D);
    int k = int(row % K);
    float b = biasF32 ? biasF32[k * D + d] : __bfloat162float(biasBF16[k * D + d]);
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + scale * b);
}

void kAddPerStrandBiasBF16(void *stream, uint16_t *dst,
                           const uint16_t *biasBF16, const float *biasF32,
                           int B_ep, int K, int S, int D, float scale) {
    size_t total = size_t(B_ep) * K * S * D;
    if (total == 0) return;
    int blocks = int((total + 255) / 256);
    addPerStrandBiasKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst),
        reinterpret_cast<const __nv_bfloat16 *>(biasBF16),
        biasF32, B_ep, K, S, D, scale);
}

// ── Block AttnRes Stack Sum & 2-Step Simplex Energy Routing ───────────────────

struct CommittedPtrs {
    const __nv_bfloat16 *p[8];
};

__global__ void sumStackKernel(CommittedPtrs committed, int nCommitted,
                               const __nv_bfloat16 *__restrict__ partial,
                               __nv_bfloat16 *__restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float acc = __bfloat162float(partial[i]);
    for (int c = 0; c < nCommitted; ++c) {
        acc += __bfloat162float(committed.p[c][i]);
    }
    out[i] = __float2bfloat16(acc);
}

void kSumStackBF16(void *stream, const uint16_t *const *committedHostPtrs, int nCommitted,
                   const uint16_t *partial, uint16_t *out, int N) {
    if (N <= 0) return;
    CommittedPtrs cp{};
    for (int c = 0; c < nCommitted && c < 8; ++c) {
        cp.p[c] = reinterpret_cast<const __nv_bfloat16 *>(committedHostPtrs[c]);
    }
    int blocks = (N + 255) / 256;
    sumStackKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        cp, nCommitted,
        reinterpret_cast<const __nv_bfloat16 *>(partial),
        reinterpret_cast<__nv_bfloat16 *>(out), N);
}

__global__ void precomputeRouteTermsKernel(const __nv_bfloat16 *__restrict__ query,
                                           const __nv_bfloat16 *__restrict__ normW,
                                           const __nv_bfloat16 *__restrict__ U,
                                           __nv_bfloat16 *__restrict__ qwOut,
                                           __nv_bfloat16 *__restrict__ wUOut,
                                           int D, int rank) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float nw = __bfloat162float(normW[d]);
    float q = __bfloat162float(query[d]);
    qwOut[d] = __float2bfloat16(q * nw);
    if (U && wUOut && rank > 0) {
        for (int r = 0; r < rank; ++r) {
            float u = __bfloat162float(U[d * rank + r]);
            wUOut[d * rank + r] = __float2bfloat16(nw * u);
        }
    }
}

void kPrecomputeRouteTermsBF16(void *stream,
                               const uint16_t *query, const uint16_t *normW,
                               const uint16_t *U,
                               uint16_t *qwOut, uint16_t *wUOut,
                               int D, int rank) {
    int blocks = (D + 255) / 256;
    precomputeRouteTermsKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(query),
        reinterpret_cast<const __nv_bfloat16 *>(normW),
        reinterpret_cast<const __nv_bfloat16 *>(U),
        reinterpret_cast<__nv_bfloat16 *>(qwOut),
        reinterpret_cast<__nv_bfloat16 *>(wUOut),
        D, rank);
}

// Exact fused Block AttnRes + 2-step Simplex Energy Routing
// 1 block per row (256 threads = 8 warps), supports up to 9 sources (8 committed + 1 partial) and rank <= 32.
__global__ void energyRouteKernel(CommittedPtrs committed, int nCommitted,
                                  const __nv_bfloat16 *__restrict__ partial,
                                  const __nv_bfloat16 *__restrict__ qw,
                                  const __nv_bfloat16 *__restrict__ wU,
                                  const __nv_bfloat16 *__restrict__ sigma,
                                  __nv_bfloat16 *__restrict__ out,
                                  int N_rows, int D, int rank, int steps, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int nSources = nCommitted + 1;
    if (nSources == 1) {
        const __nv_bfloat16 *pRow = partial + size_t(row) * D;
        __nv_bfloat16 *oRow = out + size_t(row) * D;
        for (int d = tid; d < D; d += blockDim.x) oRow[d] = pRow[d];
        return;
    }

    __shared__ float sWarpSq[8];
    __shared__ float sWarpDot[8];
    __shared__ float sWarpP[8][32];
    __shared__ float sLogits[9];
    __shared__ float sP[9][32];
    __shared__ float sAlpha[9];

    const bool useEnergy = (steps > 0 && rank > 0 && wU != nullptr && sigma != nullptr);

    for (int s = 0; s < nSources; ++s) {
        const __nv_bfloat16 *src = (s < nCommitted)
            ? (committed.p[s] + size_t(row) * D)
            : (partial + size_t(row) * D);

        float locSq = 0.0f;
        float locDot = 0.0f;
        float locP[32];
        if (useEnergy) {
            for (int r = 0; r < rank; ++r) locP[r] = 0.0f;
        }

        for (int d = tid; d < D; d += blockDim.x) {
            float v = __bfloat162float(src[d]);
            locSq += v * v;
            locDot += v * __bfloat162float(qw[d]);
            if (useEnergy) {
                const __nv_bfloat16 *wUr = wU + size_t(d) * rank;
                for (int r = 0; r < rank; ++r) {
                    locP[r] += v * __bfloat162float(wUr[r]);
                }
            }
        }

        locSq = warpReduceSum(locSq);
        locDot = warpReduceSum(locDot);
        if (lane == 0) {
            sWarpSq[wid] = locSq;
            sWarpDot[wid] = locDot;
        }
        if (useEnergy) {
            for (int r = 0; r < rank; ++r) {
                float pr = warpReduceSum(locP[r]);
                if (lane == 0) sWarpP[wid][r] = pr;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float totSq = 0.0f, totDot = 0.0f;
            for (int w = 0; w < 8; ++w) {
                totSq += sWarpSq[w];
                totDot += sWarpDot[w];
            }
            float rs = rsqrtf(totSq / float(D) + eps);
            sLogits[s] = totDot * rs;
            if (useEnergy) {
                for (int r = 0; r < rank; ++r) {
                    float tp = 0.0f;
                    for (int w = 0; w < 8; ++w) tp += sWarpP[w][r];
                    sP[s][r] = tp * rs;
                }
            }
        }
        __syncthreads();
    }

    // 2-step simplex mirror descent on thread 0 (tiny: <= 9 sources x 32 rank)
    if (tid == 0) {
        float m = sLogits[0];
        for (int s = 1; s < nSources; ++s) m = fmaxf(m, sLogits[s]);
        float sumE = 0.0f;
        for (int s = 0; s < nSources; ++s) {
            sAlpha[s] = expf(sLogits[s] - m);
            sumE += sAlpha[s];
        }
        for (int s = 0; s < nSources; ++s) sAlpha[s] /= sumE;

        if (useEnergy) {
            float sig[32];
            for (int r = 0; r < rank; ++r) sig[r] = __bfloat162float(sigma[r]);

            for (int st = 0; st < steps; ++st) {
                float c[32];
                for (int r = 0; r < rank; ++r) {
                    float cr = 0.0f;
                    for (int s = 0; s < nSources; ++s) cr += sAlpha[s] * sP[s][r];
                    c[r] = cr * sig[r];
                }
                float shifted[9];
                float sm = -1e30f;
                for (int s = 0; s < nSources; ++s) {
                    float sh = 0.0f;
                    for (int r = 0; r < rank; ++r) sh += sP[s][r] * c[r];
                    shifted[s] = sLogits[s] + sh;
                    sm = fmaxf(sm, shifted[s]);
                }
                float se = 0.0f;
                for (int s = 0; s < nSources; ++s) {
                    sAlpha[s] = expf(shifted[s] - sm);
                    se += sAlpha[s];
                }
                for (int s = 0; s < nSources; ++s) sAlpha[s] /= se;
            }
        }
    }
    __syncthreads();

    // Combine sources into out
    __nv_bfloat16 *oRow = out + size_t(row) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < nSources; ++s) {
            const __nv_bfloat16 *src = (s < nCommitted)
                ? (committed.p[s] + size_t(row) * D)
                : (partial + size_t(row) * D);
            acc += sAlpha[s] * __bfloat162float(src[d]);
        }
        oRow[d] = __float2bfloat16(acc);
    }
}

void kEnergyRouteBF16(void *stream,
                      const uint16_t *const *committedHostPtrs, int nCommitted,
                      const uint16_t *partial,
                      const uint16_t *qw,
                      const uint16_t *wU,
                      const uint16_t *sigma,
                      uint16_t *out,
                      int N_rows, int D, int rank, int steps, float eps) {
    if (N_rows <= 0) return;
    CommittedPtrs cp{};
    for (int c = 0; c < nCommitted && c < 8; ++c) {
        cp.p[c] = reinterpret_cast<const __nv_bfloat16 *>(committedHostPtrs[c]);
    }
    energyRouteKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        cp, nCommitted,
        reinterpret_cast<const __nv_bfloat16 *>(partial),
        reinterpret_cast<const __nv_bfloat16 *>(qw),
        reinterpret_cast<const __nv_bfloat16 *>(wU),
        reinterpret_cast<const __nv_bfloat16 *>(sigma),
        reinterpret_cast<__nv_bfloat16 *>(out),
        N_rows, D, rank, steps, eps);
}

// ── StrandLink Kernels ────────────────────────────────────────────────────────

__global__ void linkPrepKeyInKernel(const __nv_bfloat16 *__restrict__ hk,
                                    const __nv_bfloat16 *__restrict__ srcK,
                                    const __nv_bfloat16 *__restrict__ trunkK,
                                    const int32_t *__restrict__ ticks,
                                    __nv_bfloat16 *__restrict__ out,
                                    int BK, int K, int S, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(BK) * S * D;
    if (idx >= total) return;
    int d = int(idx % D);
    size_t rowTok = idx / D;
    int r = int(rowTok / S);
    int strand = r % K;
    float v = __bfloat162float(hk[idx]);
    if (srcK) v += __bfloat162float(srcK[strand * D + d]);
    if (trunkK && ticks[rowTok] < 0) v += __bfloat162float(trunkK[d]);
    out[idx] = __float2bfloat16(v);
}

void kLinkPrepKeyInBF16(void *stream,
                        const uint16_t *hk, const uint16_t *srcK, const uint16_t *trunkK,
                        const int32_t *ticks, uint16_t *kInOut,
                        int BK, int K, int S, int D) {
    size_t total = size_t(BK) * S * D;
    if (total == 0) return;
    int blocks = int((total + 255) / 256);
    linkPrepKeyInKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hk),
        reinterpret_cast<const __nv_bfloat16 *>(srcK),
        reinterpret_cast<const __nv_bfloat16 *>(trunkK),
        ticks, reinterpret_cast<__nv_bfloat16 *>(kInOut),
        BK, K, S, D);
}

__global__ void linkGateValuesKernel(const __nv_bfloat16 *__restrict__ x,
                                     const __nv_bfloat16 *__restrict__ gateW,
                                     const __nv_bfloat16 *__restrict__ gateB,
                                     __nv_bfloat16 *__restrict__ v,
                                     int N_rows, int D, int innerDim, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16 *xr = x + size_t(row) * D;
    __nv_bfloat16 *vr = v + size_t(row) * innerDim;

    float sq = 0.0f;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = __bfloat162float(xr[d]);
        sq += xv * xv;
        dot += xv * __bfloat162float(gateW[d]);
    }
    __shared__ float smem1[8];
    __shared__ float smem2[8];
    float sumSq = blockReduceSum256(sq, smem1);
    float sumDot = blockReduceSum256(dot, smem2);
    float inv = rsqrtf(sumSq / float(D) + eps);
    float logit = sumDot * inv + __bfloat162float(gateB[0]);
    float g = 1.0f / (1.0f + expf(-logit));

    for (int d = threadIdx.x; d < innerDim; d += blockDim.x) {
        vr[d] = __float2bfloat16(__bfloat162float(vr[d]) * g);
    }
}

void kLinkGateValuesBF16(void *stream,
                         const uint16_t *x, const uint16_t *gateW, const uint16_t *gateB,
                         uint16_t *v, int BK, int S, int D, int innerDim, float eps) {
    int N_rows = BK * S;
    if (N_rows <= 0) return;
    linkGateValuesKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x),
        reinterpret_cast<const __nv_bfloat16 *>(gateW),
        reinterpret_cast<const __nv_bfloat16 *>(gateB),
        reinterpret_cast<__nv_bfloat16 *>(v),
        N_rows, D, innerDim, eps);
}

__global__ void tickRopeKernel(__nv_bfloat16 *__restrict__ x,
                               const int32_t *__restrict__ ticks,
                               int BK, int S, int H, int Dh, float theta) {
    // Grid: (BK * S, H), Block: Dh / 2 (64)
    int rowTok = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x;
    int half = Dh >> 1;
    if (rowTok >= BK * S || h >= H || j >= half) return;

    int tk = ticks[rowTok];
    float pos = float((tk < -1 ? -1 : tk) + 1);
    float invFreq = 1.0f / powf(theta, (2.0f * float(j)) / float(Dh));
    float ang = pos * invFreq;
    float c = cosf(ang);
    float sn = sinf(ang);

    __nv_bfloat16 *vec = x + (size_t(rowTok) * H + h) * Dh;
    float x1 = __bfloat162float(vec[j]);
    float x2 = __bfloat162float(vec[j + half]);
    vec[j]        = __float2bfloat16(x1 * c - x2 * sn);
    vec[j + half] = __float2bfloat16(x2 * c + x1 * sn);
}

void kTickRopeBF16(void *stream, uint16_t *x, const int32_t *ticks,
                   int BK, int S, int H, int Dh, float theta) {
    if (BK * S <= 0) return;
    dim3 grid(BK * S, H);
    tickRopeKernel<<<grid, Dh / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(x), ticks, BK, S, H, Dh, theta);
}

__global__ void strandLinkAttendKernel(const __nv_bfloat16 *__restrict__ q,
                                       const __nv_bfloat16 *__restrict__ kCache,
                                       const __nv_bfloat16 *__restrict__ vCache,
                                       const __nv_bfloat16 *__restrict__ nullK,
                                       const int32_t *__restrict__ ticksAll,
                                       const int32_t *__restrict__ validAll,
                                       const float *__restrict__ hearMat,
                                       const float *__restrict__ valScaleMat,
                                       __nv_bfloat16 *__restrict__ out,
                                       float *__restrict__ massOut,
                                       int B_ep, int K, int S, int posOffset, int totalKvLen,
                                       int H, int maxSeq, int Dh) {
    // Grid: (B_ep * K * S, H), Block: Dh (128)
    int rowTok = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int BK = B_ep * K;
    if (rowTok >= BK * S || h >= H || d >= Dh) return;

    int r = rowTok / S;
    int s = rowTok % S;
    int ep = r / K;
    int reader = r % K;
    int qGlobalPos = posOffset + s;
    int tq = ticksAll[size_t(r) * maxSeq + qGlobalPos];

    float scale = rsqrtf(float(Dh));
    float qv = __bfloat162float(q[(size_t(rowTok) * H + h) * Dh + d]) * scale;

    __shared__ float smem[4];

    // Start online softmax with the null slot (learned key, zero value, always allowed)
    float nk = __bfloat162float(nullK[size_t(h) * Dh + d]);
    float scoreNull = blockReduceSum128(qv * nk, smem);
    float mMax = scoreNull;
    float lSum = 1.0f;
    float acc = 0.0f;

    // Attend over all K-1 partners in order off = 1..K-1
    for (int off = 1; off < K; ++off) {
        int src = (reader + off) % K;
        if (hearMat && hearMat[reader * K + src] <= 0.0f) continue;
        float vScale = valScaleMat ? valScaleMat[reader * K + src] : 1.0f;
        int srcRow = ep * K + src;

        const __nv_bfloat16 *kBase = kCache + (size_t(srcRow) * H + h) * maxSeq * Dh;
        const __nv_bfloat16 *vBase = vCache + (size_t(srcRow) * H + h) * maxSeq * Dh;
        const int32_t *tBase = ticksAll + size_t(srcRow) * maxSeq;
        const int32_t *vldBase = validAll + size_t(srcRow) * maxSeq;

        for (int kp = 0; kp < totalKvLen; ++kp) {
            if (vldBase[kp] == 0) continue;
            int tk = tBase[kp];
            if (!(tk < tq || (tk == tq && kp <= qGlobalPos))) continue;

            float kv = __bfloat162float(kBase[size_t(kp) * Dh + d]);
            float score = blockReduceSum128(qv * kv, smem);

            float mNew = fmaxf(mMax, score);
            float expOld = expf(mMax - mNew);
            float p = expf(score - mNew);
            lSum = lSum * expOld + p;
            float vv = __bfloat162float(vBase[size_t(kp) * Dh + d]) * vScale;
            acc = acc * expOld + p * vv;
            mMax = mNew;
        }
    }

    float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    out[(size_t(rowTok) * H + h) * Dh + d] = __float2bfloat16(acc * invL);

    // Optional exact per-source attention mass readout (eval only, zero extra score storage)
    if (massOut) {
        size_t mBase = ((size_t(r) * H + h) * S + s) * (K + 1);
        if (d == 0) {
            massOut[mBase + reader] = 0.0f;
            massOut[mBase + K] = expf(scoreNull - mMax) * invL;
        }
        for (int off = 1; off < K; ++off) {
            int src = (reader + off) % K;
            if (hearMat && hearMat[reader * K + src] <= 0.0f) {
                if (d == 0) massOut[mBase + src] = 0.0f;
                continue;
            }
            int srcRow = ep * K + src;
            const __nv_bfloat16 *kBase = kCache + (size_t(srcRow) * H + h) * maxSeq * Dh;
            const int32_t *tBase = ticksAll + size_t(srcRow) * maxSeq;
            const int32_t *vldBase = validAll + size_t(srcRow) * maxSeq;

            float srcMass = 0.0f;
            for (int kp = 0; kp < totalKvLen; ++kp) {
                if (vldBase[kp] == 0) continue;
                int tk = tBase[kp];
                if (!(tk < tq || (tk == tq && kp <= qGlobalPos))) continue;
                float kv = __bfloat162float(kBase[size_t(kp) * Dh + d]);
                float score = blockReduceSum128(qv * kv, smem);
                srcMass += expf(score - mMax) * invL;
            }
            if (d == 0) massOut[mBase + src] = srcMass;
        }
    }
}

void kStrandLinkAttendBF16(void *stream,
                           const uint16_t *q,
                           const uint16_t *kCache, const uint16_t *vCache,
                           const uint16_t *nullK,
                           const int32_t *ticksAll, const int32_t *validAll,
                           const float *hearMat, const float *valScaleMat,
                           uint16_t *out, float *massOut,
                           int B_ep, int K, int S, int posOffset, int totalKvLen,
                           int H, int maxSeq, int Dh) {
    if (B_ep * K * S <= 0) return;
    dim3 grid(B_ep * K * S, H);
    strandLinkAttendKernel<<<grid, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(kCache),
        reinterpret_cast<const __nv_bfloat16 *>(vCache),
        reinterpret_cast<const __nv_bfloat16 *>(nullK),
        ticksAll, validAll, hearMat, valScaleMat,
        reinterpret_cast<__nv_bfloat16 *>(out), massOut,
        B_ep, K, S, posOffset, totalKvLen, H, maxSeq, Dh);
}

// ── StrandMerge Kernels ───────────────────────────────────────────────────────

__global__ void mergePackNormKernel(const __nv_bfloat16 *__restrict__ hSum,
                                    const int32_t *__restrict__ presentIdx,
                                    __nv_bfloat16 *__restrict__ zOut,
                                    int B_ep, int K, int Kp, int S, int D, float eps) {
    // 1 block per (b, s) token (256 threads)
    int bs = blockIdx.x;
    if (bs >= B_ep * S) return;
    int b = bs / S;
    int s = bs % S;
    int totalD = Kp * D;

    float sq = 0.0f;
    for (int idx = threadIdx.x; idx < totalD; idx += blockDim.x) {
        int pk = idx / D;
        int d = idx % D;
        int k = presentIdx ? presentIdx[pk] : pk;
        float v = __bfloat162float(hSum[((size_t(b) * K + k) * S + s) * D + d]);
        sq += v * v;
    }
    __shared__ float smem[8];
    float sumSq = blockReduceSum256(sq, smem);
    float inv = rsqrtf(sumSq / float(totalD) + eps);

    __nv_bfloat16 *zr = zOut + size_t(bs) * totalD;
    for (int idx = threadIdx.x; idx < totalD; idx += blockDim.x) {
        int pk = idx / D;
        int d = idx % D;
        int k = presentIdx ? presentIdx[pk] : pk;
        float v = __bfloat162float(hSum[((size_t(b) * K + k) * S + s) * D + d]);
        zr[idx] = __float2bfloat16(v * inv);
    }
}

void kMergePackNormBF16(void *stream, const uint16_t *hSum, const int32_t *presentIdx,
                        uint16_t *zOut, int B_ep, int K, int Kp, int S, int D, float eps) {
    if (B_ep * S <= 0) return;
    mergePackNormKernel<<<B_ep * S, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hSum), presentIdx,
        reinterpret_cast<__nv_bfloat16 *>(zOut), B_ep, K, Kp, S, D, eps);
}

__global__ void siluInplaceKernel(__nv_bfloat16 *__restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
}

void kSiluInplaceBF16(void *stream, uint16_t *x, int N) {
    if (N <= 0) return;
    int blocks = (N + 255) / 256;
    siluInplaceKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(x), N);
}

__global__ void mergeSoftmaxKernel(const __nv_bfloat16 *__restrict__ logits,
                                   const int32_t *__restrict__ presentIdx,
                                   float *__restrict__ wOut,
                                   int N_tok, int K, int Kp, float smooth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_tok) return;
    const __nv_bfloat16 *lg = logits + size_t(idx) * Kp;
    float *wo = wOut + size_t(idx) * K;
    for (int k = 0; k < K; ++k) wo[k] = 0.0f;

    float m = __bfloat162float(lg[0]);
    for (int j = 1; j < Kp; ++j) m = fmaxf(m, __bfloat162float(lg[j]));
    float sumE = 0.0f;
    float tmp[32];
    for (int j = 0; j < Kp; ++j) {
        tmp[j] = expf(__bfloat162float(lg[j]) - m);
        sumE += tmp[j];
    }
    float floorTerm = smooth / float(Kp);
    for (int j = 0; j < Kp; ++j) {
        int k = presentIdx ? presentIdx[j] : j;
        wo[k] = (1.0f - smooth) * (tmp[j] / sumE) + floorTerm;
    }
}

void kMergeSoftmaxBF16ToF32(void *stream, const uint16_t *logits, const int32_t *presentIdx,
                            float *wOut, int B_ep, int S, int K, int Kp, float smooth) {
    int N_tok = B_ep * S;
    if (N_tok <= 0) return;
    int blocks = (N_tok + 127) / 128;
    mergeSoftmaxKernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(logits), presentIdx, wOut,
        N_tok, K, Kp, smooth);
}

__global__ void strandCombineKernel(const float *__restrict__ w,
                                    const __nv_bfloat16 *__restrict__ t,
                                    __nv_bfloat16 *__restrict__ out,
                                    int B_ep, int K, int S, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B_ep) * S * D;
    if (idx >= total) return;
    int d = int(idx % D);
    size_t bs = idx / D;
    int b = int(bs / S);
    int s = int(bs % S);
    const float *wr = w + bs * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float wk = wr[k];
        if (wk != 0.0f) {
            acc += wk * __bfloat162float(t[((size_t(b) * K + k) * S + s) * D + d]);
        }
    }
    out[idx] = __float2bfloat16(acc);
}

void kStrandCombineBF16(void *stream, const float *w, const uint16_t *t,
                        uint16_t *out, int B_ep, int K, int S, int D) {
    size_t total = size_t(B_ep) * S * D;
    if (total == 0) return;
    int blocks = int((total + 255) / 256);
    strandCombineKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w, reinterpret_cast<const __nv_bfloat16 *>(t),
        reinterpret_cast<__nv_bfloat16 *>(out), B_ep, K, S, D);
}


__global__ void f32ToBf16Kernel(const float *__restrict__ src, __nv_bfloat16 *__restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

void kF32ToBF16(void *stream, const float *src, uint16_t *dst, int N) {
    if (N <= 0) return;
    f32ToBf16Kernel<<<(N + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, reinterpret_cast<__nv_bfloat16 *>(dst), N);
}

__global__ void bf16ToF32Kernel(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __bfloat162float(src[i]);
}

void kBF16ToF32(void *stream, const uint16_t *src, float *dst, int N) {
    if (N <= 0) return;
    bf16ToF32Kernel<<<(N + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src), dst, N);
}


// ── Toroidal Vertical-Loop Kernels ────────────────────────────────────────────

__global__ void rmsScaleMatchKernel(const __nv_bfloat16 *__restrict__ src,
                                    const __nv_bfloat16 *__restrict__ ref,
                                    const __nv_bfloat16 *__restrict__ bridgeW,
                                    const __nv_bfloat16 *__restrict__ passEmbed,
                                    __nv_bfloat16 *__restrict__ out,
                                    int N_rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16 *sr = src + size_t(row) * D;
    const __nv_bfloat16 *rr = ref ? (ref + size_t(row) * D) : nullptr;
    __nv_bfloat16 *orow = out + size_t(row) * D;

    float sqS = 0.0f, sqR = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vs = __bfloat162float(sr[d]);
        sqS += vs * vs;
        if (rr) {
            float vr = __bfloat162float(rr[d]);
            sqR += vr * vr;
        }
    }
    __shared__ float sm1[8], sm2[8];
    float sumS = blockReduceSum256(sqS, sm1);
    float invS = rsqrtf(sumS / float(D) + eps);
    float rmsR = 1.0f;
    if (rr) {
        float sumR = blockReduceSum256(sqR, sm2);
        rmsR = sqrtf(sumR / float(D) + eps);
    }
    float gain = invS * rmsR;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(sr[d]) * gain;
        if (bridgeW) v *= __bfloat162float(bridgeW[d]);
        if (passEmbed) v += __bfloat162float(passEmbed[d]);
        orow[d] = __float2bfloat16(v);
    }
}

void kRmsScaleMatchBF16(void *stream,
                        const uint16_t *src, const uint16_t *ref,
                        const uint16_t *bridgeW, const uint16_t *passEmbed,
                        uint16_t *out, int N_rows, int D, float eps) {
    if (N_rows <= 0) return;
    rmsScaleMatchKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src),
        reinterpret_cast<const __nv_bfloat16 *>(ref),
        reinterpret_cast<const __nv_bfloat16 *>(bridgeW),
        reinterpret_cast<const __nv_bfloat16 *>(passEmbed),
        reinterpret_cast<__nv_bfloat16 *>(out), N_rows, D, eps);
}

__global__ void broadcastMergedKernel(const __nv_bfloat16 *__restrict__ merged,
                                      __nv_bfloat16 *__restrict__ out,
                                      int B_ep, int K, int S, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B_ep) * K * S * D;
    if (idx >= total) return;
    int d = int(idx % D);
    size_t tok = idx / D;
    int s = int(tok % S);
    int r = int(tok / S);
    int b = r / K;
    out[idx] = merged[(size_t(b) * S + s) * D + d];
}

void kBroadcastMergedToStrandsBF16(void *stream, const uint16_t *merged, uint16_t *out,
                                   int B_ep, int K, int S, int D) {
    size_t total = size_t(B_ep) * K * S * D;
    if (total == 0) return;
    broadcastMergedKernel<<<int((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(merged),
        reinterpret_cast<__nv_bfloat16 *>(out), B_ep, K, S, D);
}

__global__ void perStrandGateBlendKernel(__nv_bfloat16 *__restrict__ dst,
                                         const __nv_bfloat16 *__restrict__ delta,
                                         const float *__restrict__ gateF32,
                                         int B_ep, int K, int S, int D, float scale) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B_ep) * K * S * D;
    if (idx >= total) return;
    int r = int((idx / (size_t(S) * D)));
    int k = r % K;
    float g = scale * tanhf(gateF32[k]);
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + g * __bfloat162float(delta[idx]));
}

void kPerStrandGateBlendBF16(void *stream, uint16_t *dst, const uint16_t *delta,
                             const float *gateF32, int B_ep, int K, int S, int D, float scale) {
    size_t total = size_t(B_ep) * K * S * D;
    if (total == 0) return;
    perStrandGateBlendKernel<<<int((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst),
        reinterpret_cast<const __nv_bfloat16 *>(delta),
        gateF32, B_ep, K, S, D, scale);
}


// ── Toroid v2 Forward Kernels (Contractive Leaky Integrator + Phase Conditioning) ─

__global__ void addTwoKernel(const __nv_bfloat16 *__restrict__ a,
                             const __nv_bfloat16 *__restrict__ b,
                             __nv_bfloat16 *__restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

void kAddTwoBF16(void *stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int N) {
    if (N <= 0) return;
    addTwoKernel<<<(N + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(a),
        reinterpret_cast<const __nv_bfloat16 *>(b),
        reinterpret_cast<__nv_bfloat16 *>(out), N);
}

__global__ void rmsScaleMatchV2Kernel(const __nv_bfloat16 *__restrict__ src,
                                      const __nv_bfloat16 *__restrict__ ref,
                                      const __nv_bfloat16 *__restrict__ bridgeW,
                                      const __nv_bfloat16 *__restrict__ passEmbedK,
                                      const float *__restrict__ phaseVecF32,
                                      __nv_bfloat16 *__restrict__ out,
                                      int B_ep, int K, int S, int D, float eps) {
    int row = blockIdx.x;
    int totalRows = B_ep * K * S;
    if (row >= totalRows) return;
    int r = row / S;
    int k = r % K;

    const __nv_bfloat16 *sr = src + size_t(row) * D;
    const __nv_bfloat16 *rr = ref ? (ref + size_t(row) * D) : nullptr;
    __nv_bfloat16 *orow = out + size_t(row) * D;

    float sqS = 0.0f, sqR = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vs = __bfloat162float(sr[d]);
        sqS += vs * vs;
        if (rr) {
            float vr = __bfloat162float(rr[d]);
            sqR += vr * vr;
        }
    }
    __shared__ float sm1[8], sm2[8];
    float sumS = blockReduceSum256(sqS, sm1);
    float invS = rsqrtf(sumS / float(D) + eps);
    float rmsR = 1.0f;
    if (rr) {
        float sumR = blockReduceSum256(sqR, sm2);
        rmsR = sqrtf(sumR / float(D) + eps);
    }

    const __nv_bfloat16 *pe = passEmbedK ? (passEmbedK + size_t(k) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(sr[d]) * invS;
        if (bridgeW) v *= __bfloat162float(bridgeW[d]);
        if (pe) v += __bfloat162float(pe[d]);
        if (phaseVecF32) v += phaseVecF32[d];
        orow[d] = __float2bfloat16(v * rmsR);
    }
}

void kRmsScaleMatchV2BF16(void *stream,
                          const uint16_t *src, const uint16_t *ref,
                          const uint16_t *bridgeW, const uint16_t *passEmbedK,
                          const float *phaseVecF32, uint16_t *out,
                          int B_ep, int K, int S, int D, float eps) {
    int totalRows = B_ep * K * S;
    if (totalRows <= 0) return;
    rmsScaleMatchV2Kernel<<<totalRows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src),
        reinterpret_cast<const __nv_bfloat16 *>(ref),
        reinterpret_cast<const __nv_bfloat16 *>(bridgeW),
        reinterpret_cast<const __nv_bfloat16 *>(passEmbedK),
        phaseVecF32,
        reinterpret_cast<__nv_bfloat16 *>(out),
        B_ep, K, S, D, eps);
}

__global__ void leakyBlendKernel(const __nv_bfloat16 *__restrict__ hPrev,
                                 const __nv_bfloat16 *__restrict__ target,
                                 const float *__restrict__ alphaK,
                                 __nv_bfloat16 *__restrict__ hOut,
                                 int B_ep, int K, int S, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B_ep) * K * S * D;
    if (idx >= total) return;
    int r = int(idx / (size_t(S) * D));
    int k = r % K;
    float a = alphaK[k];
    float hp = __bfloat162float(hPrev[idx]);
    float tg = __bfloat162float(target[idx]);
    hOut[idx] = __float2bfloat16((1.0f - a) * hp + a * tg);
}

void kLeakyBlendBF16(void *stream, const uint16_t *hPrev, const uint16_t *target,
                     const float *alphaK_F32, uint16_t *hOut,
                     int B_ep, int K, int S, int D) {
    size_t total = size_t(B_ep) * K * S * D;
    if (total == 0) return;
    leakyBlendKernel<<<int((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hPrev),
        reinterpret_cast<const __nv_bfloat16 *>(target),
        alphaK_F32,
        reinterpret_cast<__nv_bfloat16 *>(hOut),
        B_ep, K, S, D);
}

// ── From-Scratch Native Toroid Pretraining Forward Kernels ────────────────────

template <int TILE_K, int E>
__global__ void flashGqaFwdKernel(const __nv_bfloat16 *__restrict__ q,
                                  const __nv_bfloat16 *__restrict__ k,
                                  const __nv_bfloat16 *__restrict__ v,
                                  __nv_bfloat16 *__restrict__ out,
                                  float *__restrict__ lseOut,
                                  int B, int S, int Hq, int Hkv) {
    constexpr int Dh = 32 * E;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5; // 0..3 (4 warps per block = 4 query positions)

    int qBlockStart = blockIdx.x * 4;
    int qPos = qBlockStart + wid;
    int bh = blockIdx.y;
    int b = bh / Hq;
    int hq = bh % Hq;
    int hkv = hq / (Hq / Hkv);
    bool validQ = (qPos < S);

    float scale = rsqrtf(float(Dh));
    float qReg[E];
    float acc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        acc[e] = 0.0f;
        if (validQ) {
            size_t qOff = ((size_t(b) * S + qPos) * Hq + hq) * Dh + (lane + 32 * e);
            qReg[e] = __bfloat162float(q[qOff]) * scale;
        } else {
            qReg[e] = 0.0f;
        }
    }

    float mMax = -1e30f;
    float lSum = 0.0f;

    __shared__ __nv_bfloat16 sK[TILE_K][Dh + 8];
    __shared__ __nv_bfloat16 sV[TILE_K][Dh + 8];

    int qBlockMax = min(S - 1, qBlockStart + 3);
    for (int t0 = 0; t0 <= qBlockMax; t0 += TILE_K) {
        // Cooperative coalesced tile load across all 128 threads
        for (int idx = tid; idx < TILE_K * Dh; idx += 128) {
            int j = idx / Dh;
            int d = idx % Dh;
            int t = t0 + j;
            if (t < S) {
                size_t kvOff = ((size_t(b) * S + t) * Hkv + hkv) * Dh + d;
                sK[j][d] = k[kvOff];
                sV[j][d] = v[kvOff];
            } else {
                sK[j][d] = __float2bfloat16(0.0f);
                sV[j][d] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        if (validQ) {
            int jEnd = min(TILE_K, qPos - t0 + 1);
            for (int j = 0; j < jEnd; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < E; ++e) {
                    dot += qReg[e] * __bfloat162float(sK[j][lane + 32 * e]);
                }
                float score = warpAllReduceSumFwd(dot);
                float mNew = fmaxf(mMax, score);
                float expOld = expf(mMax - mNew);
                float p = expf(score - mNew);
                lSum = lSum * expOld + p;
                #pragma unroll
                for (int e = 0; e < E; ++e) {
                    acc[e] = acc[e] * expOld + p * __bfloat162float(sV[j][lane + 32 * e]);
                }
                mMax = mNew;
            }
        }
        __syncthreads();
    }

    if (validQ) {
        float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
        size_t oBase = ((size_t(b) * S + qPos) * Hq + hq) * Dh;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            out[oBase + (lane + 32 * e)] = __float2bfloat16(acc[e] * invL);
        }
        if (lane == 0 && lseOut) {
            lseOut[(size_t(b) * S + qPos) * Hq + hq] = mMax + logf(fmaxf(lSum, 1e-30f));
        }
    }
}

void kFlashGqaFwdBF16(void *stream,
                      const uint16_t *q, const uint16_t *k, const uint16_t *v,
                      uint16_t *out, float *lseOut,
                      int B, int S, int Hq, int Hkv, int Dh) {
    if (B * S <= 0) return;
    dim3 grid((S + 3) / 4, B * Hq);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (Dh == 128) {
        flashGqaFwdKernel<16, 4><<<grid, 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k),
            reinterpret_cast<const __nv_bfloat16 *>(v),
            reinterpret_cast<__nv_bfloat16 *>(out),
            lseOut, B, S, Hq, Hkv);
    } else if (Dh == 64) {
        flashGqaFwdKernel<16, 2><<<grid, 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k),
            reinterpret_cast<const __nv_bfloat16 *>(v),
            reinterpret_cast<__nv_bfloat16 *>(out),
            lseOut, B, S, Hq, Hkv);
    } else {
        fprintf(stderr, "[choir-cuda] kFlashGqaFwdBF16 unsupported Dh=%d\n", Dh);
    }
}

__global__ void torusInjectKernel(const __nv_bfloat16 *__restrict__ hPrev,
                                  const __nv_bfloat16 *__restrict__ x0,
                                  const __nv_bfloat16 *__restrict__ betaH,
                                  const __nv_bfloat16 *__restrict__ betaX,
                                  const __nv_bfloat16 *__restrict__ bridgeW,
                                  const float *__restrict__ phaseVecF32,
                                  __nv_bfloat16 *__restrict__ out,
                                  int N_rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16 *hr = hPrev + size_t(row) * D;
    const __nv_bfloat16 *xr = x0 + size_t(row) * D;
    __nv_bfloat16 *orow = out + size_t(row) * D;

    float sqH = 0.0f, sqX = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float hv = __bfloat162float(hr[d]);
        float xv = __bfloat162float(xr[d]);
        sqH += hv * hv;
        sqX += xv * xv;
    }
    __shared__ float sm1[8], sm2[8], sm3[8];
    float rH = rsqrtf(blockReduceSum256(sqH, sm1) / float(D) + eps);
    float rX = rsqrtf(blockReduceSum256(sqX, sm2) / float(D) + eps);

    float sqM = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float bh = betaH ? __bfloat162float(betaH[d]) : 0.5f;
        float bx = betaX ? __bfloat162float(betaX[d]) : 0.5f;
        float mv = bh * (__bfloat162float(hr[d]) * rH) + bx * (__bfloat162float(xr[d]) * rX);
        sqM += mv * mv;
    }
    float rM = rsqrtf(blockReduceSum256(sqM, sm3) / float(D) + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float bh = betaH ? __bfloat162float(betaH[d]) : 0.5f;
        float bx = betaX ? __bfloat162float(betaX[d]) : 0.5f;
        float mv = bh * (__bfloat162float(hr[d]) * rH) + bx * (__bfloat162float(xr[d]) * rX);
        float wv = bridgeW ? __bfloat162float(bridgeW[d]) : 1.0f;
        float pv = phaseVecF32 ? phaseVecF32[d] : 0.0f;
        orow[d] = __float2bfloat16(mv * rM * wv + pv);
    }
}

void kTorusInjectBF16(void *stream,
                      const uint16_t *hPrev, const uint16_t *x0,
                      const uint16_t *betaH, const uint16_t *betaX,
                      const uint16_t *bridgeW, const float *phaseVecF32,
                      uint16_t *out, int N_rows, int D, float eps) {
    if (N_rows <= 0) return;
    torusInjectKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hPrev),
        reinterpret_cast<const __nv_bfloat16 *>(x0),
        reinterpret_cast<const __nv_bfloat16 *>(betaH),
        reinterpret_cast<const __nv_bfloat16 *>(betaX),
        reinterpret_cast<const __nv_bfloat16 *>(bridgeW),
        phaseVecF32,
        reinterpret_cast<__nv_bfloat16 *>(out),
        N_rows, D, eps);
}

__global__ void leakyBlendPerChanKernel(const __nv_bfloat16 *__restrict__ hPrev,
                                        const __nv_bfloat16 *__restrict__ target,
                                        const float *__restrict__ alphaD,
                                        __nv_bfloat16 *__restrict__ hOut,
                                        int N_rows, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_rows) * D;
    if (idx >= total) return;
    int d = int(idx % D);
    float a = alphaD[d];
    float hp = __bfloat162float(hPrev[idx]);
    float tg = __bfloat162float(target[idx]);
    hOut[idx] = __float2bfloat16((1.0f - a) * hp + a * tg);
}

void kLeakyBlendPerChanBF16(void *stream,
                            const uint16_t *hPrev, const uint16_t *target,
                            const float *alphaD_F32, uint16_t *hOut,
                            int N_rows, int D) {
    size_t total = size_t(N_rows) * D;
    if (total == 0) return;
    leakyBlendPerChanKernel<<<int((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hPrev),
        reinterpret_cast<const __nv_bfloat16 *>(target),
        alphaD_F32,
        reinterpret_cast<__nv_bfloat16 *>(hOut),
        N_rows, D);
}


// GPU-side Toroid v2 phase/gate preparation (zero host sync!)
__global__ void natPhasePrepKernel(const float *__restrict__ gateBaseF32,
                                   const float *__restrict__ gatePhaseF32,
                                   const __nv_bfloat16 *__restrict__ phaseProjBF16,
                                   float *__restrict__ alphaOutF32,
                                   float *__restrict__ sigOutF32,
                                   float *__restrict__ phaseVecOutF32,
                                   int D, int phaseDim, float dt, float tPhase) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float kPi = 3.14159265358979323846f;
    float logit = gateBaseF32[d];
    float pv = 0.0f;
    const float *gRow = gatePhaseF32 + size_t(d) * phaseDim;
    const __nv_bfloat16 *pRow = phaseProjBF16 + size_t(d) * phaseDim;
    int halfP = phaseDim >> 1;
    for (int m = 0; m < halfP; ++m) {
        float ang = kPi * float(m + 1) * tPhase;
        float s, c;
        sincosf(ang, &s, &c);
        logit += gRow[2 * m] * s + gRow[2 * m + 1] * c;
        pv    += __bfloat162float(pRow[2 * m]) * s + __bfloat162float(pRow[2 * m + 1]) * c;
    }
    float sig = 1.0f / (1.0f + expf(-logit));
    if (sigOutF32) sigOutF32[d] = sig;
    alphaOutF32[d] = dt * sig;
    phaseVecOutF32[d] = pv;
}

void kNatPhasePrepF32(void *stream,
                      const float *gateBaseF32, const float *gatePhaseF32,
                      const uint16_t *phaseProjBF16,
                      float *alphaOutF32, float *sigOutF32, float *phaseVecOutF32,
                      int D, int phaseDim, float dt, float tPhase) {
    if (D <= 0) return;
    int blocks = (D + 255) / 256;
    natPhasePrepKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gateBaseF32, gatePhaseF32,
        reinterpret_cast<const __nv_bfloat16 *>(phaseProjBF16),
        alphaOutF32, sigOutF32, phaseVecOutF32, D, phaseDim, dt, tPhase);
}

// ── Phase-2 Nine Greek Muses Toroid Choir Forward Kernels ─────────────────────

__global__ void museLinkMixKernel(const __nv_bfloat16 *__restrict__ M,
                                  const float *__restrict__ jSym,
                                  const float *__restrict__ jAsym,
                                  const float *__restrict__ hearMask,
                                  const float *__restrict__ gateU,
                                  __nv_bfloat16 *__restrict__ C,
                                  int B_ep, int K, int S, int R) {
    // 1 block per (b, s, k); threads cover R <= 256
    int idx = blockIdx.x;
    int k = idx % K;
    int bs = idx / K;
    int s = bs % S;
    int b = bs / S;
    if (b >= B_ep) return;

    const __nv_bfloat16 *mSelf = M + ((size_t(b) * K + k) * S + s) * R;
    const float *uRow = gateU + size_t(k) * R;

    float locDot = 0.0f;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        locDot += __bfloat162float(mSelf[r]) * uRow[r];
    }
    __shared__ float sm[8];
    float dot = blockReduceSum256(locDot, sm);
    float gamma = 1.0f / (1.0f + expf(-dot));

    __nv_bfloat16 *cOut = C + ((size_t(b) * K + k) * S + s) * R;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            if (j == k) continue;
            float js = 0.5f * (jSym[k * K + j] + jSym[j * K + k]);
            float ja = 0.5f * (jAsym[k * K + j] - jAsym[j * K + k]);
            float hm = hearMask ? hearMask[k * K + j] : 1.0f;
            float w = hm * tanhf(js + ja);
            const __nv_bfloat16 *mJ = M + ((size_t(b) * K + j) * S + s) * R;
            acc += w * __bfloat162float(mJ[r]);
        }
        cOut[r] = __float2bfloat16(gamma * acc);
    }
}

void kMuseLinkMixBF16(void *stream,
                      const uint16_t *M, const float *jSym, const float *jAsym,
                      const float *hearMask, const float *gateU,
                      uint16_t *C, int B_ep, int K, int S, int R) {
    int total = B_ep * S * K;
    if (total <= 0 || R <= 0) return;
    museLinkMixKernel<<<total, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(M), jSym, jAsym, hearMask, gateU,
        reinterpret_cast<__nv_bfloat16 *>(C), B_ep, K, S, R);
}

__global__ void museLinkMixV2Kernel(const __nv_bfloat16 *__restrict__ M,
                                    const float *__restrict__ jSym,
                                    const float *__restrict__ jAsym,
                                    const float *__restrict__ hearMask,
                                    const float *__restrict__ gateU,
                                    __nv_bfloat16 *__restrict__ C,
                                    int B_ep, int K, int S, int R) {
    // 1 block per (b, s, k); threads stride over arbitrary R (e.g. R=512)
    int idx = blockIdx.x;
    int k = idx % K;
    int bs = idx / K;
    int s = bs % S;
    int b = bs / S;
    if (b >= B_ep) return;

    const float *uRow = gateU + size_t(k) * R;
    __nv_bfloat16 *cOut = C + ((size_t(b) * K + k) * S + s) * R;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            if (j == k) continue;
            float js = 0.5f * (jSym[k * K + j] + jSym[j * K + k]);
            float ja = 0.5f * (jAsym[k * K + j] - jAsym[j * K + k]);
            float hm = hearMask ? hearMask[k * K + j] : 1.0f;
            float w = hm * (js + ja);
            const __nv_bfloat16 *mJ = M + ((size_t(b) * K + j) * S + s) * R;
            acc += w * __bfloat162float(mJ[r]);
        }
        float g = 1.0f / (1.0f + expf(-uRow[r]));
        cOut[r] = __float2bfloat16(tanhf(acc) * g);
    }
}

void kMuseLinkMixV2BF16(void *stream,
                        const uint16_t *M, const float *jSym, const float *jAsym,
                        const float *hearMask, const float *gateU,
                        uint16_t *C, int B_ep, int K, int S, int R) {
    int total = B_ep * S * K;
    if (total <= 0 || R <= 0) return;
    museLinkMixV2Kernel<<<total, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(M), jSym, jAsym, hearMask, gateU,
        reinterpret_cast<__nv_bfloat16 *>(C), B_ep, K, S, R);
}

__global__ void museMergeFwdKernel(const __nv_bfloat16 *__restrict__ hIn,
                                   const float *__restrict__ gateW,
                                   const float *__restrict__ presentMask,
                                   __nv_bfloat16 *__restrict__ hOut,
                                   float *__restrict__ wOut,
                                   int B_ep, int K, int S, int D,
                                   int soloMuse, float temp, float eps) {
    // 1 block per (b, s); 256 threads reduce over D for each k in 0..K-1 (K <= 32)
    int bs = blockIdx.x;
    int s = bs % S;
    int b = bs / S;
    if (b >= B_ep) return;

    __shared__ float sm[8];
    __shared__ float sLogits[32];
    __shared__ float sWeights[32];

    float invSqrtD = rsqrtf(float(D));
    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16 *hk = hIn + ((size_t(b) * K + k) * S + s) * D;
        const float *gk = gateW + size_t(k) * D;
        float locSq = 0.0f, locDot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(hk[d]);
            locSq += v * v;
            locDot += v * gk[d];
        }
        float sumSq = blockReduceSum256(locSq, sm);
        float sumDot = blockReduceSum256(locDot, sm);
        if (threadIdx.x == 0) {
            float invRms = rsqrtf(sumSq / float(D) + eps);
            sLogits[k] = (sumDot * invRms * invSqrtD) / fmaxf(1e-4f, temp);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (soloMuse >= 0 && soloMuse < K) {
            for (int k = 0; k < K; ++k) sWeights[k] = (k == soloMuse) ? 1.0f : 0.0f;
        } else {
            float mx = -1e30f;
            for (int k = 0; k < K; ++k) {
                if (!presentMask || presentMask[k] > 0.5f) mx = fmaxf(mx, sLogits[k]);
            }
            float denom = 0.0f;
            for (int k = 0; k < K; ++k) {
                float e = (!presentMask || presentMask[k] > 0.5f) ? expf(sLogits[k] - mx) : 0.0f;
                sWeights[k] = e;
                denom += e;
            }
            float invD = (denom > 0.0f) ? (1.0f / denom) : (1.0f / float(K));
            for (int k = 0; k < K; ++k) sWeights[k] *= invD;
        }
        if (wOut) {
            float *wo = wOut + size_t(bs) * K;
            for (int k = 0; k < K; ++k) wo[k] = sWeights[k];
        }
    }
    __syncthreads();

    __nv_bfloat16 *ho = hOut + size_t(bs) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            float w = sWeights[k];
            if (w != 0.0f) {
                const __nv_bfloat16 *hk = hIn + ((size_t(b) * K + k) * S + s) * D;
                acc += w * __bfloat162float(hk[d]);
            }
        }
        ho[d] = __float2bfloat16(acc);
    }
}

void kMuseMergeFwdBF16(void *stream,
                       const uint16_t *hIn, const float *gateW, const float *presentMask,
                       uint16_t *hOut, float *wOut,
                       int B_ep, int K, int S, int D, int soloMuse, float temp, float eps) {
    int total = B_ep * S;
    if (total <= 0 || K <= 0 || K > 32) return;
    museMergeFwdKernel<<<total, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hIn), gateW, presentMask,
        reinterpret_cast<__nv_bfloat16 *>(hOut), wOut,
        B_ep, K, S, D, soloMuse, temp, eps);
}


// ── Autobrane Mechinterp Inference Kernels (Steering, Ablation, SelfIE, JVP) ──

__global__ void addTokenDeltaKernel(__nv_bfloat16 *__restrict__ dst,
                                    const float *__restrict__ deltaF32,
                                    int B, int S, int D, int targetPos, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    if (idx >= total) return;
    int b = idx / D;
    int d = idx % D;
    size_t off = (size_t(b) * S + targetPos) * D + d;
    float v = __bfloat162float(dst[off]) + scale * deltaF32[d];
    dst[off] = __float2bfloat16(v);
}

void kAddTokenDeltaBF16(void *stream, uint16_t *dst, const float *deltaF32,
                        int B, int S, int D, int targetPos, float scale) {
    if (B <= 0 || S <= 0 || D <= 0 || targetPos < 0 || targetPos >= S || !dst || !deltaF32) return;
    int total = B * D;
    addTokenDeltaKernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst), deltaF32, B, S, D, targetPos, scale);
}

__global__ void replaceTokenRmsMatchedKernel(__nv_bfloat16 *__restrict__ dst,
                                             const float *__restrict__ vecF32,
                                             int B, int S, int D, int targetPos,
                                             float scale, bool matchRms) {
    int b = blockIdx.x;
    if (b >= B) return;
    __nv_bfloat16 *row = dst + (size_t(b) * S + targetPos) * D;

    float gain = scale;
    if (matchRms) {
        float locRow = 0.0f;
        float locVec = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float r = __bfloat162float(row[d]);
            float v = vecF32[d];
            locRow += r * r;
            locVec += v * v;
        }
        __shared__ float smem1[8];
        __shared__ float smem2[8];
        float sumRow = blockReduceSum256(locRow, smem1);
        float sumVec = blockReduceSum256(locVec, smem2);
        float rmsRow = sqrtf(sumRow / float(D) + 1e-8f);
        float rmsVec = sqrtf(sumVec / float(D) + 1e-8f);
        gain = scale * (rmsRow / rmsVec);
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        row[d] = __float2bfloat16(vecF32[d] * gain);
    }
}

void kReplaceTokenRmsMatchedBF16(void *stream, uint16_t *dst, const float *vecF32,
                                 int B, int S, int D, int targetPos, float scale,
                                 bool matchRms) {
    if (B <= 0 || S <= 0 || D <= 0 || targetPos < 0 || targetPos >= S || !dst || !vecF32) return;
    replaceTokenRmsMatchedKernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst), vecF32, B, S, D, targetPos, scale, matchRms);
}

__global__ void directionalAblateKernel(__nv_bfloat16 *__restrict__ dst,
                                        const float *__restrict__ unitDirF32,
                                        int N_rows, int D) {
    int r = blockIdx.x;
    if (r >= N_rows) return;
    __nv_bfloat16 *row = dst + size_t(r) * D;
    float locDot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        locDot += __bfloat162float(row[d]) * unitDirF32[d];
    }
    __shared__ float smem[8];
    float dot = blockReduceSum256(locDot, smem);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]) - dot * unitDirF32[d];
        row[d] = __float2bfloat16(v);
    }
}

void kDirectionalAblateBF16(void *stream, uint16_t *dst, const float *unitDirF32,
                            int N_rows, int D) {
    if (N_rows <= 0 || D <= 0 || !dst || !unitDirF32) return;
    directionalAblateKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst), unitDirF32, N_rows, D);
}

__global__ void addRmsScaledVecKernel(__nv_bfloat16 *__restrict__ dst,
                                      const float *__restrict__ vecF32,
                                      int N_rows, int D, float scale) {
    int r = blockIdx.x;
    if (r >= N_rows) return;
    __nv_bfloat16 *row = dst + size_t(r) * D;
    float locSq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        locSq += v * v;
    }
    __shared__ float smem[8];
    float sumSq = blockReduceSum256(locSq, smem);
    float coeff = scale * sqrtf(sumSq / float(D) + 1e-8f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]) + coeff * vecF32[d];
        row[d] = __float2bfloat16(v);
    }
}

void kAddRmsScaledVecBF16(void *stream, uint16_t *dst, const float *vecF32,
                          int N_rows, int D, float scale) {
    if (N_rows <= 0 || D <= 0 || !dst || !vecF32 || scale == 0.0f) return;
    addRmsScaledVecKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dst), vecF32, N_rows, D, scale);
}

} // namespace choir
