#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lechaton::kernels {

// Fast Partial-MTP constants (H = 3072 on NemoChonk-Nano):
//   16,384 base tokens + 512 dynamic context ring (384 prompt + 128 reply) = 16,896 rows = 528 tiles x 32.
//   Total proxy VRAM: 528 * 48 * 32 * (16B codes + 4B scales) = 15.47 MiB (100% L2-resident on primary GPU!).
inline constexpr int kMtpProxyBase = 16384;
inline constexpr int kMtpProxyPrompt = 384;
inline constexpr int kMtpProxyCtx = 512;
inline constexpr int kMtpProxyRows = kMtpProxyBase + kMtpProxyCtx;  // 16896
inline constexpr int kMtpProxyTiles = kMtpProxyRows / 32;           // 528

struct MtpRingMeta {
  int pos = 0;      // Current cell position
  int pos_lo = 0;   // Oldest valid position in ring
  int n_tiles = kMtpProxyTiles;
  int pad = 0;
};

struct alignas(16) MtpActBlk32 {
  std::int32_t qw[8];  // 32 packed int8 activation values
  float d;             // amax / 127
  float s;             // d * sum(q_i)
};

struct MtpProxyResult {
  std::int32_t tok = 0;
  float prob = 0.0f;
  float logit = 0.0f;
  std::int32_t row = 0;
};

enum class MtpLmHeadFmt : int {
  BF16 = 0,
  MXFP8 = 1,
  S8_K = 2,
};

struct MtpLmHeadView {
  MtpLmHeadFmt fmt = MtpLmHeadFmt::BF16;
  const __nv_bfloat16* bf = nullptr;
  const __nv_fp8_e4m3* fp8 = nullptr;
  const std::uint8_t* fp8_scale = nullptr;  // UE8M0 1x32
  const std::int8_t* i8 = nullptr;
  const float* i8_scale = nullptr;          // FP32 1x64
};

// Bounded power-of-2 symmetric-INT8 NoPE KV ring append (ATT_HD = 256, 1 KV head).
// When `d_meta != nullptr`, reads `pos` from device memory (CUDA-Graph capturable!).
// `kv_row_stride` supports reading directly from fused `[N, q_sz + 2*kv_sz]` QKV output (0 split kernel!).
void launch_mtp_kv_ring_append_i8_f32(
    const float* k_f32, const float* v_f32,
    std::int8_t* kc_i8, std::int8_t* vc_i8,
    float* ks_f32, float* vs_f32,
    const MtpRingMeta* d_meta, int pos_imm, int N, int W_mtp,
    cudaStream_t stream = nullptr,
    int kv_row_stride = 256);

// Dense 16:1 NoPE INT8-KV MQA ring attention (split-KV + combine), outputting FP32 `[N, 16, 256]`.
// `q_row_stride` supports reading directly from fused `[N, q_sz + 2*kv_sz]` QKV output.
void launch_mtp_mqa_ring_i8_f32(
    const float* q_f32,
    const std::int8_t* kc_i8, const std::int8_t* vc_i8,
    const float* ks_f32, const float* vs_f32,
    const MtpRingMeta* d_meta, int pos_imm, int pos_lo_imm,
    int N, int W_mtp, int n_splits,
    float* split_o, float* split_ml, float* out_f32,
    cudaStream_t stream = nullptr,
    int q_row_stride = 4096);

// Fused 3-way residual sum + RMSNorm: `out = RMSNorm(a + b + c, w)` in FP32.
void launch_mtp_res3_rmsnorm_f32(
    const float* a, const float* b, const float* c,
    const __nv_bfloat16* w, float* out,
    int N, int H, float eps, cudaStream_t stream = nullptr);

// Pack `n_rows` vocabulary rows from target `lm_head` (BF16 / MXFP8 / S8_K) into the
// 2-bit unshrunk least-squares proxy draft head (`H = 3072`).
// If `d_rows == nullptr`, packs rows `0 .. n_rows-1`.
void launch_mtp_proxy_pack_rows(
    const MtpLmHeadView& lm,
    const std::int32_t* d_rows,
    const std::int32_t* d_toks,
    int n_rows,
    std::int32_t* d_dvocab,
    uint4* proxy_codes,
    __half2* proxy_scales,
    cudaStream_t stream = nullptr);

// Score 2-bit proxy draft head (`528` tiles = `16,896` rows) via `dp4a` and exact-rescore
// top-64 candidates against target `lm_head`, returning `{tok, prob, logit, row}` on device.
void launch_mtp_proxy_head_f32(
    const float* x_f32,
    const MtpLmHeadView& lm,
    const std::int32_t* d_dvocab,
    const uint4* proxy_codes,
    const __half2* proxy_scales,
    int n_tiles,
    MtpActBlk32* d_act_blk,
    float* d_tile_m,
    float* d_tile_z,
    float* d_cand_val,
    std::int32_t* d_cand_row,
    MtpProxyResult* d_out,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
