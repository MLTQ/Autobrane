// Fixed-memory Semantic Gravity Field (Tier 1: GPU NoPE Ward-merged Gist Field) and
// Orbital Memory (Tier 2: token-native BM25 + 1-hop episodic store for KV rehydration)
// for Squidling (Inkling-2-Mini).
//
// Because Inkling-2-Mini uses NoPE keys with learned relative bias strictly for d < 1024,
// every token older than the 1024-token exact live tail is naturally position-free:
//   - No RoPE de-rotation or read-frame re-rotation is required.
//   - Merging occurs per KV head using exact FP32 master centroids and Ward's minimum-variance
//     key+value criterion so redundant tokens collapse while distinctive outliers survive.
//   - Mass-weighted attention uses per-well log2(mass) logit bias directly inside attn_decode
//     and prefill::attention, keeping CUDA graphs and --spec / --spec-tree 100% intact.
#pragma once

#include "core/arena.h"
#include "kernels/common/field.cuh"
#include "model/model_data.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

namespace ingine::model {

struct FieldConfig {
  int anchor_cap = 64;           // exact leading tokens never merged or evicted
  int gist_cap = 2048;           // merged gist wells per KV head per full visit
  int recall_cap = 512;          // recalled KV slots per turn (0 disables Tier 2 Orbital Recall)
  int window_keep = WINDOW;      // minimum exact recent tokens kept in live tail on absorb (>= 1024)
  int live_cap = 2048;           // total live tail capacity (>= window_keep + 256)
  int tau_cap = 1048576;         // cap effective pos+1 in log_scaling tau(p) (0 => uncapped)
  float val_weight = 0.25f;      // weight of value squared-L2 distance in Ward merge cost
  float recency_protect = 0.15f; // gentle recency multiplier protecting fresher wells
};

struct FieldStats {
  std::int64_t total_absorbed = 0;
  std::int64_t total_merges = 0;
  std::int64_t absorb_calls = 0;
  std::int64_t recall_calls = 0;
  std::int64_t recall_tokens_loaded = 0;
  double absorb_ms = 0.0;
};

struct OrbitalHit {
  int pos = 0;          // starting true token position in conversation/document history
  int len = 0;          // statement token length
  int prefix_pos = 0;   // starting true position of preceding local context for KV rehydration
  int prefix_len = 0;   // preceding context token count
  float score = 0.0f;
};

// Lightweight host-side token-native episodic statement store (Tier 2: Orbital Memory).
// Stores one flat token history plus compact 20-byte statement descriptors and an online
// inverted index for <1ms BM25 + bigram + 1-hop linked recall across millions of tokens.
class OrbitalMemory {
 public:
  OrbitalMemory() = default;

  // Optional tokenizer-derived boundary/punctuation hints (1 = sentence/line boundary, 2 = hard message boundary).
  void set_boundary_table(std::vector<std::uint8_t> flags);

  void reset();

  // Appends newly observed tokens starting at true position `pos0` and segments into statement records.
  void ingest(std::span<const std::int32_t> tokens, int pos0, int turn_id);

  // Truncates history/records back to `new_len` (used on prompt checkpoint restore).
  void truncate(int new_len);

  // Selects top non-overlapping records strictly inside [anchor_len, live_pos0) matching `query_tokens`,
  // fitting within `max_recall_tokens`, returned in chronological order.
  std::vector<OrbitalHit> select(std::span<const std::int32_t> query_tokens, int anchor_len, int live_pos0,
                                 int max_recall_tokens, int prefix_ctx = 96) const;

  const std::vector<std::int32_t>& history() const noexcept { return history_; }
  int history_len() const noexcept { return int(history_.size()); }
  std::size_t record_count() const noexcept { return records_.size(); }

 private:
  struct Record {
    int pos = 0;
    int len = 0;
    int turn_id = 0;
    std::uint64_t hash = 0;
    std::vector<std::int32_t> uniq;
  };

  bool is_soft_boundary(std::int32_t tok) const noexcept;
  bool is_hard_boundary(std::int32_t tok) const noexcept;
  void flush_span(int start, int end, int turn_id);

  std::vector<std::uint8_t> boundary_flags_;
  std::vector<std::int32_t> history_;
  std::vector<Record> records_;
  std::unordered_map<std::int32_t, std::vector<int>> inverted_;
  std::unordered_map<std::uint64_t, int> dedup_;  // statement hash -> latest record index
  int indexed_upto_ = 0;
};

// GPU Semantic Gravity Field manager attached to State when State::kv_field is true.
class KvField {
 public:
  KvField(const FieldConfig& cfg, int num_full_visits, cudaStream_t stream);
  ~KvField();
  KvField(const KvField&) = delete;
  KvField& operator=(const KvField&) = delete;

  const FieldConfig& config() const noexcept { return cfg_; }
  const kernels::FieldCtrl& ctrl_host() const noexcept { return ctrl_host_; }
  const kernels::FieldCtrl* ctrl_dev() const noexcept { return static_cast<const kernels::FieldCtrl*>(ctrl_dev_.p); }
  const float* bias_at(int fi) const noexcept {
    return static_cast<const float*>(gist_bias_.p) + std::size_t(fi) * KV_HEADS * cfg_.gist_cap;
  }
  int num_full_visits() const noexcept { return nf_; }
  int total_cap() const noexcept { return ctrl_host_.total_cap(); }
  std::size_t device_bytes() const noexcept;
  const FieldStats& stats() const noexcept { return stats_; }

  // Resets all field regions (anchor/gist/recall/live_pos0 = 0) and orbital memory.
  void reset(cudaStream_t stream);

  // Absorbs oldest tokens from the live tail so at most `keep_window` tokens remain in live tail.
  // `cur_len` is the true sequence length currently written into the live tail (must be >= live_pos0).
  // Runs entirely on GPU (FP32 master Ward merging + BF16 cache refresh + live-tail shift).
  void absorb(State& st, int cur_len, int keep_window, cudaStream_t stream);

  // Clears the recalled pool (recall_len = 0).
  void clear_recall(cudaStream_t stream);

  // Sets active recall length (0..recall_cap) after copying rehydrated K/V rows into recall_base.
  void set_recall_len(int n, cudaStream_t stream);

  // Copies `count` BF16 K/V rows starting at `src_row` from a temporary BF16 full-KV buffer
  // (layout [nf, src_cap, HKV, HEAD_DIM]) into the recalled pool at `recall_base + dst_offset`.
  void copy_to_recall_pool(State& st, const void* src_k_full, const void* src_v_full, int src_cap, int src_row,
                           int count, int dst_offset, cudaStream_t stream);

  // Host-visible checkpoint snapshot / restore of the entire fixed-size field state (for prompt checkpoints).
  std::size_t snapshot_bytes() const noexcept;
  void save_snapshot(const State& st, void* dst, cudaStream_t stream) const;
  void restore_snapshot(State& st, const void* src, cudaStream_t stream);

  // Direct test/inspection helpers (used by kernels_field FP64 oracle & Ward merge tests).
  const float* gist_mass_at(int fi) const noexcept {
    return static_cast<const float*>(gist_mass_.p) + std::size_t(fi) * KV_HEADS * cfg_.gist_cap;
  }
  const float* gist_k_f32_at(int fi) const noexcept {
    return static_cast<const float*>(gist_k_f32_.p) + std::size_t(fi) * KV_HEADS * cfg_.gist_cap * HEAD_DIM;
  }
  const float* gist_v_f32_at(int fi) const noexcept {
    return static_cast<const float*>(gist_v_f32_.p) + std::size_t(fi) * KV_HEADS * cfg_.gist_cap * HEAD_DIM;
  }

  OrbitalMemory& orbital() noexcept { return orbital_; }
  const OrbitalMemory& orbital() const noexcept { return orbital_; }

 private:
  void sync_ctrl(cudaStream_t stream);
  void merge_visit_head(int fi, int g, int gist_len, int incoming_n, int live_src_slot, int incoming_pos0,
                        int cur_len, __nv_bfloat16* k_visit, __nv_bfloat16* v_visit, cudaStream_t stream);

  FieldConfig cfg_;
  int nf_ = 0;
  int pool_cap_ = 0;
  int sort_pow2_ = 0;
  kernels::FieldCtrl ctrl_host_{};
  cublasHandle_t cublas_ = nullptr;

  DeviceBuffer ctrl_dev_;
  // FP32 master centroids & metadata for gist wells: [nf, HKV, gist_cap, ...]
  DeviceBuffer gist_k_f32_;
  DeviceBuffer gist_v_f32_;
  DeviceBuffer gist_mass_;
  DeviceBuffer gist_bias_;  // log2f(mass), read directly by attn_decode & prefill::attention
  DeviceBuffer gist_pos_;

  // Per-head merge scratch (1 head at a time => lean VRAM)
  DeviceBuffer pool_k_f32_;
  DeviceBuffer pool_v_f32_;
  DeviceBuffer pool_mass_;
  DeviceBuffer pool_pos_;
  DeviceBuffer pool_norm_;
  DeviceBuffer pool_alive_;
  DeviceBuffer dist_mat_;      // [pool_cap, pool_cap] FP32
  DeviceBuffer best_j_;        // [pool_cap] int32
  DeviceBuffer best_cost_;     // [pool_cap] float
  DeviceBuffer sort_cost_;     // [sort_pow2] float
  DeviceBuffer sort_idx_;      // [sort_pow2] int32
  DeviceBuffer parent_;        // [pool_cap] int32
  DeviceBuffer group_adds_;    // [pool_cap] int32
  DeviceBuffer head_child_;    // [pool_cap] int32
  DeviceBuffer next_child_;    // [pool_cap] int32
  DeviceBuffer alive_scan_;    // [pool_cap] int32 (compaction map)
  DeviceBuffer shift_tmp_k_;   // [window_keep, HKV, HEAD_DIM] BF16 (overlap-safe live tail shift)
  DeviceBuffer shift_tmp_v_;   // [window_keep, HKV, HEAD_DIM] BF16
  MappedHostBuffer merges_host_;  // int32 [2]: [0]=merges_this_round, [1]=total_merges_done

  OrbitalMemory orbital_;
  FieldStats stats_;
};

}  // namespace ingine::model
