#pragma once

// Dynamic-dimension Per-Layer N-gram Embedding (PLE / Engram) kernels for the Qwen4 family.
// Works directly with HuggingFace's native FP8-E4M3 or BF16 128-shard n-gram embeddings (no GGUF
// conversion required), optional resident INT4 mid-tread host packing (72 B/row for head_dim=128),
// async Layer-0 overlap via GPU acquire-spin doorbell, and both 4-stream GR / 1-stream topologies.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace qwunner::kernels {

struct PleNgramParams {
  std::int32_t eos_token = 248044;
  std::int32_t heads_per_ngram = 8;
  std::int32_t ngram_size = 3;  // bigrams + trigrams => (ngram_size - 1) * heads_per_ngram heads
  std::int64_t multipliers[3] = {0, 0, 0};
  std::vector<std::int64_t> head_sizes;
  std::vector<std::int64_t> head_offsets;
};

struct PleNgramHistory {
  std::int32_t prev1 = 248044;
  std::int32_t prev2 = 248044;

  static PleNgramHistory start(std::int32_t eos) { return {eos, eos}; }
  [[nodiscard]] PleNgramHistory advanced(const std::int32_t* tokens, std::int32_t n) const noexcept;
};

// Bytes per head row in resident INT4 PLE packing: head_dim/2 packed nibbles + head_dim/16 E4M3 scales.
// For Qwen4 head_dim=128 this is 64 + 8 = 72 bytes (10.73 GiB vs 20.48 GiB FP8).
[[nodiscard]] constexpr std::int32_t ple_int4_row_bytes(std::int32_t head_dim) noexcept {
  return (head_dim / 2) + (head_dim / 16);
}

// Host encoder: quantizes one raw FP8-E4M3 PLE head row (`head_dim` bytes, multiple of 16) into
// `ple_int4_row_bytes(head_dim)` bytes of mid-tread INT4 nibbles (-7.5..+7.5) + group-16 E4M3 scales.
void ple_quantize_row_fp8_to_int4(const std::uint8_t* src_fp8, std::int32_t head_dim,
                                  std::uint8_t* dst_int4) noexcept;

// Computes exact Qwen4 hashed row ids [T, total_heads] on host.
void ple_compute_row_ids(const PleNgramParams& p, const std::int32_t* tokens, std::int32_t T,
                         const PleNgramHistory& history, std::uint32_t* out_rows);

// Dequantizes gathered FP8-E4M3 raw rows [T, ple_dim] with scalar `scale` into BF16 [T, ple_dim].
// When `ready_flag` & `expected_seq` are non-null, GPU threads spin-acquire `*ready_flag >= *expected_seq`
// before reading `raw_fp8`, allowing host worker threads to gather PLE rows overlapped behind Layer 0.
void ple_dequant_fp8(const std::uint8_t* raw_fp8, float scale, std::int32_t T,
                     std::int32_t ple_dim, __nv_bfloat16* out_bf16, cudaStream_t stream,
                     const std::uint32_t* ready_flag = nullptr,
                     const std::uint32_t* expected_seq = nullptr);

// Dequantizes gathered resident INT4 PLE rows [T, total_heads, ple_int4_row_bytes(head_dim)]
// with global `scale` into BF16 [T, total_heads * head_dim]. Supports async Layer-0 doorbell wait.
void ple_dequant_int4(const std::uint8_t* raw_int4, float scale, std::int32_t T,
                      std::int32_t total_heads, std::int32_t head_dim, __nv_bfloat16* out_bf16,
                      cudaStream_t stream, const std::uint32_t* ready_flag = nullptr,
                      const std::uint32_t* expected_seq = nullptr);

// Copies gathered BF16 raw rows [T, ple_dim] from device-mapped host staging into device BF16 [T, ple_dim].
void ple_copy_bf16(const __nv_bfloat16* raw_bf16, std::int32_t T, std::int32_t ple_dim,
                   __nv_bfloat16* out_bf16, cudaStream_t stream,
                   const std::uint32_t* ready_flag = nullptr,
                   const std::uint32_t* expected_seq = nullptr);

struct PleMixWeights {
  const float* norm_key = nullptr;    // FP32 [streams * hidden]
  const float* norm_query = nullptr;  // FP32 [streams * hidden]
  const float* norm_conv = nullptr;   // FP32 [streams * hidden]
  const float* conv_w = nullptr;      // FP32 [streams * hidden, conv_taps]
};

// Dynamic-dimension Qwen4 PLE gated dilated-conv1d mixer:
//   X:          FP32 [T, streams, hidden] (updated in place: X += gv + silu(dilated_conv(c)))
//   K:          BF16 [T, streams, hidden] (key_proj(E))
//   V:          BF16 [T, hidden]          (value_proj(E))
//   conv_state: BF16 [conv_history, streams * hidden] (conv_history = (taps - 1) * dilation = 9)
//   c_scratch:  BF16 [T, streams * hidden]
//   sig_scratch: FP32 [T, streams]
void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_scratch, float* sig_scratch,
             std::int32_t T, std::int32_t hidden, std::int32_t streams, std::int32_t conv_taps,
             std::int32_t conv_dilation, float rms_eps, bool commit_state, cudaStream_t stream);

// Shifts `conv_state` by `T` committed rows from `c_scratch` (used after deferred MTP/DFlash2 verification).
void ple_commit_state(__nv_bfloat16* conv_state, const __nv_bfloat16* c_scratch, std::int32_t T,
                      std::int32_t hidden, std::int32_t streams, std::int32_t conv_taps,
                      std::int32_t conv_dilation, cudaStream_t stream);

}  // namespace qwunner::kernels
