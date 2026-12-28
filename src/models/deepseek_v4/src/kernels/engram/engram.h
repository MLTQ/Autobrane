#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cache/io_uring_store.h"
#include "whalord/config.h"

namespace whalord::kernels {

// Exact DeepSeek-V4.1-Flash-1214 Engram n-gram hash layout (matches inference/engram.py bit-for-bit).
struct EngramHashTable {
  static constexpr int kNumLayers = 2;    // layers 1 and 14
  static constexpr int kMaxNgram = 4;     // 2-gram, 3-gram, 4-gram
  static constexpr int kNumHeads = 8;
  static constexpr int kHashCols = (kMaxNgram - 1) * kNumHeads;  // 24 rows/layer/token

  std::array<int, kNumLayers> layer_ids = {1, 14};
  std::array<std::uint64_t, kNumLayers> num_embeddings = {0, 0};
  std::array<std::array<std::uint64_t, kHashCols>, kNumLayers> primes{};
  std::array<std::array<std::uint64_t, kHashCols>, kNumLayers> offsets{};
  std::array<std::array<std::int64_t, kMaxNgram>, kNumLayers> multipliers{};

  std::vector<std::int32_t> token_map;  // [vocab_size] from spine.safetensors ("engram_token_map")
  std::int32_t pad_compressed_id = 0;

  static EngramHashTable build_deepseek_v41(const DeepSeekV41Config& cfg, std::vector<std::int32_t> token_map_in);

  void hash_position(
      int engram_layer_idx,
      const std::int32_t* compressed_history,
      std::size_t pos,
      std::uint64_t* out_row_ids_24) const noexcept;
};

// Zero-VRAM disk-streamed FP4 Engram table reader backed by `io_uring`.
// Fetches 24 weight rows (24 * 128 B = 3,072 B) + 24 scale rows (24 * 8 B = 192 B) in one batch.
class EngramFp4Store {
 public:
  EngramFp4Store() = default;
  void open(const std::string& engram_dir);
  bool is_open() const noexcept { return opened_; }

  // Reads 24 FP4 rows for `engram_layer_idx` (0=layer 1, 1=layer 14) into host buffers
  // `out_weights[24*128]` and `out_scales[24*8]`.
  void fetch_24_rows(
      int engram_layer_idx,
      const std::uint64_t* row_ids_24,
      std::uint8_t* out_weights,
      std::uint8_t* out_scales);

  // Batched variant: reads `num_tokens * 24` FP4 rows in a SINGLE high-QD io_uring batch!
  void fetch_batch_rows(
      int engram_layer_idx,
      const std::uint64_t* row_ids_flat,  // [num_tokens * 24]
      int num_tokens,
      std::uint8_t* out_weights,          // [num_tokens * 24 * 128]
      std::uint8_t* out_scales);          // [num_tokens * 24 * 8]

 private:
  // Zero-NVMe-write, purely RAM-resident direct-mapped read-through cache for read-only NVMe Engram rows.
  // 2 layers * 524,288 entries * 144 B = ~151 MB RAM. Cuts repeated common n-gram NVMe reads dramatically!
  static constexpr std::size_t kCacheSlots = 524288ULL;  // power of 2
  static constexpr std::uint64_t kEmptyTag = ~0ULL;
  struct CacheEntry {
    std::uint64_t tag = kEmptyTag;
    std::uint8_t weight[128];
    std::uint8_t scale[8];
  };
  std::array<std::vector<CacheEntry>, 2> ram_cache_;
  std::vector<ReadRequest> reqs_scratch_;
  std::vector<std::pair<std::uint64_t, int>> miss_list_scratch_;

  IoUringStore store_{256, false};
  bool opened_ = false;
};

// Dequantizes `num_rows` FP4 Engram rows (`128` B E2M1 nibbles + `8` B UE8M0 scales per 256-dim row)
// into dense float32 `[num_rows, 256]` on GPU (`num_rows = 24 -> 6144` floats).
void launch_engram_fp4_dequant_f32(
    const std::uint8_t* weight_bytes,  // [num_rows, 128]
    const std::uint8_t* scale_bytes,   // [num_rows, 8]
    float* out_f32,                    // [num_rows, 256]
    int num_rows,
    cudaStream_t stream = nullptr);

// Exact DeepSeek-V4.1 Engram gating + residual injection into the 4-stream HC state `h [4, dim]`:
//   kv = [key (4*dim) | value (dim)]  (output of fp8_block32_gemv(engram_6144, engram.wkv))
//   rstd[c] = rsqrt(mean(h[c]^2) + eps) * rsqrt(mean(key[c]^2) + eps)
//   dot[c]  = sum_d(h[c, d] * q_w[c, d] * k_w[c, d] * key[c, d]) * rstd[c] * dim^-0.5
//   gate[c] = sigmoid(copysign(sqrt(max(|dot[c]|, 1e-6)), dot[c]))
//   h[c, d] += gate[c] * value[d]
void launch_engram_gate_add_f32(
    float* h_streams,                // [4, dim] updated in-place
    const float* kv_25600,           // [5 * dim] = key[4, dim] followed by value[dim]
    const __nv_bfloat16* q_weight,   // [4, dim]
    const __nv_bfloat16* k_weight,   // [4, dim]
    int dim,
    float eps = 1e-20f,
    float clamp_val = 1e-6f,
    cudaStream_t stream = nullptr);

// Batched Engram gating + residual injection for B tokens in 1 launch (<<<dim3(4, B), 256>>>):
//   h_streams_batch: [B, 4, dim] updated in-place
//   kv_batch:        [B, kv_stride] where kv_stride >= 5 * dim
void launch_engram_gate_add_batch_f32(
    float* h_streams_batch,
    const float* kv_batch,
    int kv_stride,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    int B,
    int dim,
    float eps = 1e-20f,
    float clamp_val = 1e-6f,
    cudaStream_t stream = nullptr);

}  // namespace whalord::kernels
