#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace braid {

// Pure C++ interface to CUDA/cuBLAS inference & mechinterp kernels.
// All BF16 device buffers are typed as uint16_t* (raw 16-bit IEEE bfloat16 representation).

struct GpuContext {
    int deviceId = 0;
    void *stream = nullptr;       // cudaStream_t
    void *cublas = nullptr;       // cublasHandle_t
    std::string deviceName;
    size_t totalMemBytes = 0;
    size_t freeMemBytes = 0;
};

// Device lifecycle & memory helpers
bool gpuInit(GpuContext &ctx, int preferredDevice = -1, std::string *err = nullptr);
void gpuShutdown(GpuContext &ctx);
void gpuBindDevice(int deviceId);
void gpuQueryMem(GpuContext &ctx);

void *gpuAlloc(size_t bytes);
void gpuFree(void *ptr);
void gpuMemsetZero(void *ptr, size_t bytes, void *stream = nullptr);
void gpuMemcpyH2D(void *dst, const void *src, size_t bytes, void *stream = nullptr);
void gpuMemcpyD2H(void *dst, const void *src, size_t bytes, void *stream = nullptr);
void gpuMemcpyD2D(void *dst, const void *src, size_t bytes, void *stream = nullptr);
void gpuSync(void *stream = nullptr);

// BF16 <-> F32 host conversion helpers
uint16_t floatToBf16(float x);
float bf16ToFloat(uint16_t h);

// ── cuBLAS GEMM helpers (row-major semantics) ─────────────────────────────────
// Linear: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
void gpuLinearBF16(GpuContext &ctx,
                   const uint16_t *A, const uint16_t *B, uint16_t *C,
                   int M, int N, int K,
                   float alpha = 1.0f, float beta = 0.0f);

// Linear with FP32 output (used for LM head logits)
void gpuLinearBF16ToF32(GpuContext &ctx,
                        const uint16_t *A, const uint16_t *B, float *C,
                        int M, int N, int K,
                        float alpha = 1.0f, float beta = 0.0f);

// General row-major BF16 GEMM: C[M, N] = alpha * op(A) @ op(B) + beta * C
void gpuGemmBF16(GpuContext &ctx,
                 bool transA, bool transB,
                 const uint16_t *A, const uint16_t *B, uint16_t *C,
                 int M, int N, int K,
                 float alpha = 1.0f, float beta = 0.0f);

// Strided batched Linear: for b in 0..batchCount-1:
//   C_b[M, N] = alpha * A_b[M, K] @ B_b[N, K]^T + beta * C_b[M, N]
void gpuStridedBatchedLinearBF16(GpuContext &ctx,
                                 const uint16_t *A, long long strideA,
                                 const uint16_t *B, long long strideB,
                                 uint16_t *C, long long strideC,
                                 int M, int N, int K, int batchCount,
                                 float alpha = 1.0f, float beta = 0.0f);

// General row-major strided batched BF16 GEMM: C_b[M, N] = alpha * op(A_b) @ op(B_b) + beta * C_b
void gpuStridedBatchedGemmBF16(GpuContext &ctx,
                               bool transA, bool transB,
                               const uint16_t *A, long long strideA,
                               const uint16_t *B, long long strideB,
                               uint16_t *C, long long strideC,
                               int M, int N, int K, int batchCount,
                               float alpha = 1.0f, float beta = 0.0f);

// ── Core Forward Kernels ──────────────────────────────────────────────────────

void kEmbedLookupBF16(void *stream, const int32_t *ids, const uint16_t *embedTable,
                      uint16_t *out, int N_tokens, int D);

// RMSNorm: out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * (w ? w[d] : 1)
void kRmsNormBF16(void *stream, const uint16_t *x, const uint16_t *w,
                  uint16_t *out, int N_rows, int D, float eps);

// Fused QK-Norm (RMSNorm over Dh=128) + Half-Split FP32 RoPE for Q[B,S,Hq,Dh] & K[B,S,Hkv,Dh]
void kQkNormRopeBF16(void *stream,
                     uint16_t *q, uint16_t *k,
                     const uint16_t *qNormW, const uint16_t *kNormW,
                     const int32_t *posIds, int posOffset,
                     int B, int S, int Hq, int Hkv, int Dh,
                     float eps, float ropeTheta);

// Append K[B,S,Hkv,Dh], V[B,S,Hkv,Dh] into cache [B, Hkv, maxSeq, Dh] at [posOffset .. posOffset+S-1]
void kAppendKvCacheBF16(void *stream,
                        const uint16_t *kIn, const uint16_t *vIn,
                        uint16_t *kCache, uint16_t *vCache,
                        int posOffset, int B, int S, int Hkv, int maxSeq, int Dh);

// Causal GQA Attention reading from KV cache [B, Hkv, maxSeq, Dh]
void kGqaAttentionBF16(void *stream,
                       const uint16_t *q,
                       const uint16_t *kCache, const uint16_t *vCache,
                       uint16_t *out,
                       int B, int S, int posOffset,
                       int Hq, int Hkv, int maxSeq, int Dh);

// SwiGLU activation: out[i] = silu(gate[i]) * up[i]
void kSiluMulBF16(void *stream, const uint16_t *gate, const uint16_t *up,
                  uint16_t *out, int N);

// Elementwise residual operations
void kAddInplaceBF16(void *stream, uint16_t *dst, const uint16_t *src, int N);
void kAddScaledInplaceBF16(void *stream, uint16_t *dst, const uint16_t *src, float scale, int N);
void kAddBroadcastVecBF16(void *stream, uint16_t *dst, const float *vecF32,
                          int N_rows, int D, float scale);

// Add per-strand bias[K, D] to dst[B*K, S, D] (for strand_embed & per-strand affect steering)
void kAddPerStrandBiasBF16(void *stream, uint16_t *dst,
                           const uint16_t *biasBF16, const float *biasF32,
                           int B_ep, int K, int S, int D, float scale);

// Sum stack of committed blocks + partial: out = sum_{c=0..nC-1} committed[c] + partial
void kSumStackBF16(void *stream, const uint16_t *const *committedHostPtrs, int nCommitted,
                   const uint16_t *partial, uint16_t *out, int N);

// Precompute qw = query * normW and wU = normW[:, None] * U (called once per routing site on load)
void kPrecomputeRouteTermsBF16(void *stream,
                               const uint16_t *query, const uint16_t *normW,
                               const uint16_t *U,
                               uint16_t *qwOut, uint16_t *wUOut,
                               int D, int rank);

// Block AttnRes + 2-step Simplex Energy Routing (exact FP32 simplex math)
void kEnergyRouteBF16(void *stream,
                      const uint16_t *const *committedHostPtrs, int nCommitted,
                      const uint16_t *partial,
                      const uint16_t *qw,      // [D]
                      const uint16_t *wU,      // [D, rank]
                      const uint16_t *sigma,   // [rank]
                      uint16_t *out,           // [N_rows, D]
                      int N_rows, int D, int rank, int steps, float eps);

// ── StrandLink Kernels ────────────────────────────────────────────────────────

void kLinkPrepKeyInBF16(void *stream,
                        const uint16_t *hk, const uint16_t *srcK, const uint16_t *trunkK,
                        const int32_t *ticks, uint16_t *kInOut,
                        int BK, int K, int S, int D);

void kLinkGateValuesBF16(void *stream,
                         const uint16_t *x, const uint16_t *gateW, const uint16_t *gateB,
                         uint16_t *v, int BK, int S, int D, int innerDim, float eps);

void kTickRopeBF16(void *stream, uint16_t *x, const int32_t *ticks,
                   int BK, int S, int H, int Dh, float theta);

void kStrandLinkAttendBF16(void *stream,
                           const uint16_t *q,
                           const uint16_t *kCache, const uint16_t *vCache,
                           const uint16_t *nullK,
                           const int32_t *ticksAll, const int32_t *validAll,
                           const float *hearMat, const float *valScaleMat,
                           uint16_t *out, float *massOut,
                           int B_ep, int K, int S, int posOffset, int totalKvLen,
                           int H, int maxSeq, int Dh);

// ── StrandMerge Kernels ───────────────────────────────────────────────────────

void kMergePackNormBF16(void *stream, const uint16_t *hSum, const int32_t *presentIdx,
                        uint16_t *zOut, int B_ep, int K, int Kp, int S, int D, float eps);

void kSiluInplaceBF16(void *stream, uint16_t *x, int N);

void kMergeSoftmaxBF16ToF32(void *stream, const uint16_t *logits, const int32_t *presentIdx,
                            float *wOut, int B_ep, int S, int K, int Kp, float smooth);

void kStrandCombineBF16(void *stream, const float *w, const uint16_t *t,
                        uint16_t *out, int B_ep, int K, int S, int D);

// Convert F32 <-> BF16 on GPU
void kF32ToBF16(void *stream, const float *src, uint16_t *dst, int N);
void kBF16ToF32(void *stream, const uint16_t *src, float *dst, int N);

// ── Toroidal Vertical-Loop Kernels (v1, v2, Native, Muses) ────────────────────

void kRmsScaleMatchBF16(void *stream,
                        const uint16_t *src, const uint16_t *ref,
                        const uint16_t *bridgeW, const uint16_t *passEmbed,
                        uint16_t *out, int N_rows, int D, float eps);

void kBroadcastMergedToStrandsBF16(void *stream, const uint16_t *merged, uint16_t *out,
                                   int B_ep, int K, int S, int D);

void kPerStrandGateBlendBF16(void *stream, uint16_t *dst, const uint16_t *delta,
                             const float *gateF32, int B_ep, int K, int S, int D,
                             float scale = 1.0f);

void kAddTwoBF16(void *stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int N);

void kRmsScaleMatchV2BF16(void *stream,
                          const uint16_t *src, const uint16_t *ref,
                          const uint16_t *bridgeW, const uint16_t *passEmbedK,
                          const float *phaseVecF32, uint16_t *out,
                          int B_ep, int K, int S, int D, float eps);

void kLeakyBlendBF16(void *stream, const uint16_t *hPrev, const uint16_t *target,
                     const float *alphaK_F32, uint16_t *hOut,
                     int B_ep, int K, int S, int D);

void kFlashGqaFwdBF16(void *stream,
                      const uint16_t *q, const uint16_t *k, const uint16_t *v,
                      uint16_t *out, float *lseOut,
                      int B, int S, int Hq, int Hkv, int Dh);

void kTorusInjectBF16(void *stream,
                      const uint16_t *hPrev, const uint16_t *x0,
                      const uint16_t *betaH, const uint16_t *betaX,
                      const uint16_t *bridgeW, const float *phaseVecF32,
                      uint16_t *out, int N_rows, int D, float eps);

void kLeakyBlendPerChanBF16(void *stream,
                            const uint16_t *hPrev, const uint16_t *target,
                            const float *alphaD_F32, uint16_t *hOut,
                            int N_rows, int D);

void kNatPhasePrepF32(void *stream,
                      const float *gateBaseF32, const float *gatePhaseF32,
                      const uint16_t *phaseProjBF16,
                      float *alphaOutF32, float *sigOutF32, float *phaseVecOutF32,
                      int D, int phaseDim, float dt, float tPhase);

// ── Phase-2 Nine Greek Muses Toroid Choir Forward Kernels ─────────────────────

void kMuseLinkMixBF16(void *stream,
                      const uint16_t *M, const float *jSym, const float *jAsym,
                      const float *hearMask, const float *gateU,
                      uint16_t *C, int B_ep, int K, int S, int R);

// Braid-1.15B MuseLink v2 exact parity:
// c[b,k,s,r] = tanh(sum_{j!=k} hearMask[k,j] * (J_sym + J_asym)[k,j] * M[b,j,s,r]) * sigmoid(gateU[k,r])
void kMuseLinkMixV2BF16(void *stream,
                        const uint16_t *M, const float *jSym, const float *jAsym,
                        const float *hearMask, const float *gateU,
                        uint16_t *C, int B_ep, int K, int S, int R);

void kMuseMergeFwdBF16(void *stream,
                       const uint16_t *hIn, const float *gateW, const float *presentMask,
                       uint16_t *hOut, float *wOut,
                       int B_ep, int K, int S, int D, int soloMuse, float temp, float eps);

// ── Autobrane Mechinterp Inference Kernels (Steering, Ablation, SelfIE, JVP) ──

// Add scale * deltaF32[d] to dst[b, targetPos, d] for every b in [0, B)
void kAddTokenDeltaBF16(void *stream, uint16_t *dst, const float *deltaF32,
                        int B, int S, int D, int targetPos, float scale);

// Replace dst[b, targetPos, :] with vecF32 normalized to match row RMS (times scale)
void kReplaceTokenRmsMatchedBF16(void *stream, uint16_t *dst, const float *vecF32,
                                 int B, int S, int D, int targetPos, float scale,
                                 bool matchRms = true);

// Orthogonal directional ablation: for each row r, x[r] -= dot(x[r], unitDir) * unitDir
void kDirectionalAblateBF16(void *stream, uint16_t *dst, const float *unitDirF32,
                            int N_rows, int D);

// RMS-distributed additive steering: for each row r, x[r, d] += scale * rms(x[r]) * vecF32[d]
void kAddRmsScaledVecBF16(void *stream, uint16_t *dst, const float *vecF32,
                          int N_rows, int D, float scale);

} // namespace braid
