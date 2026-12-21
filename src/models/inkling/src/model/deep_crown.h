// Deep-Split L18..L22 Multi-Filament Euler Crown-Tori for Squidling (Inkling-2-Mini).
//
// Lifts the 4-strand toroidal split 6 layers earlier — from post-L23 up to L18 (E[last_pass]):
//   - Wraps the 5 sliding-window attention + 128-expert NVFP4 MoE layers L18..L22 across K=4
//     individuated cognitive strands (Analyst, Builder, Critic, Synthesizer)
//   - Each strand owns its own 1024-token sliding KV cache & conv states (~84 MB/pass total),
//     per-layer 128-expert MoE router steering (bias + rank-32 LoRA), per-layer wo rank-32 LoRA,
//     per-layer private SwiGLU residual adapter (d=128), and strand identity embedding
//   - Interleaves 2 lateral StrandLink cross-talk layers (after L19 and L22) with live hear/cut/value_off
//   - Supports N=1..3 vertical Euler laps over L18..L22 with learned pass_gate[4]
//   - Fuses ONCE via StrandMerge right before L23 so full-attention 131K L23 + unembed run once!
//   - Exact lossless identity at step 0 (all output adapters/biases/gates zero-init => Base Inkling bit-for-bit)
//   - 100% CUDA-graph capturable inside Decoder::decode with <0.05 ms live control updates.
#pragma once

#include "core/arena.h"
#include "model/crown_tori.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ingine::kernels::prefill {
class Gemm;
}

namespace ingine::model {

inline constexpr int DEEP_START = 18;
inline constexpr int DEEP_END = 23;
inline constexpr int DEEP_LAYERS = DEEP_END - DEEP_START;  // 5 (L18..L22, all sliding window=1024)
inline constexpr int DEEP_K = CROWN_K;                     // 4
inline constexpr int DEEP_D = HIDDEN;                      // 2304
inline constexpr int DEEP_ATTN_DIM = HEADS * HEAD_DIM;     // 3072
inline constexpr int DEEP_EXPERTS = EXPERTS;               // 128
inline constexpr int DEEP_TOPK = TOP_K;                    // 8
inline constexpr int DEEP_ROUTER_RANK = 32;
inline constexpr int DEEP_WO_RANK = 32;
inline constexpr int DEEP_MLP_DIM = 128;                   // 5 * 128 = 640 private SwiGLU neurons/strand
inline constexpr int DEEP_LINKS = 2;                       // after L19 (li=1) and after L22 (li=4)
inline constexpr int DEEP_LINK_DIM = 512;                  // 4 heads * 128
inline constexpr int DEEP_LINK_HEADS = 4;
inline constexpr int DEEP_LINK_HD = 128;
inline constexpr int DEEP_MERGE_DIM = 256;
inline constexpr int DEEP_MAX_PASSES = 3;

// Borrowed prefill scratch from Prefiller so DeepCrown allocates zero duplicate GEMM/attn/MoE scratch.
struct DeepPrefillScratch {
  kernels::prefill::Gemm* gemm = nullptr;
  __nv_bfloat16* xin = nullptr;        // [T, H]
  __nv_bfloat16* xm = nullptr;         // [T, H]
  __nv_bfloat16* proj = nullptr;       // [T, PROJ_ROWS_SLIDING]
  __nv_bfloat16* q = nullptr;          // [T, 24, 128]
  __nv_bfloat16* rel16 = nullptr;      // [T, 24, 16]
  __nv_bfloat16* rel = nullptr;        // [T, 24, 1024]
  __nv_bfloat16* krows = nullptr;      // [kpos_rows, KV_DIM]
  __nv_bfloat16* vrows = nullptr;      // [kpos_rows, KV_DIM]
  int* kpos = nullptr;                 // [kpos_rows]
  int4* bounds = nullptr;              // [kpos_rows / 64]
  int kpos_rows = 0;
  __nv_bfloat16* attn_out = nullptr;   // [T, 3072]
  __nv_bfloat16* wo_out = nullptr;     // [T, H]
  float* router_logits = nullptr;      // [T, 128]
  float* wts = nullptr;                // [T, 8]
  int* idx = nullptr;                  // [T, 8]
  int* counts = nullptr;               // [128]
  int* tiles_n = nullptr;              // [1]
  int4* tiles = nullptr;
  int* pair_token = nullptr;           // [T * 8]
  int* pair_dst = nullptr;             // [T * 8]
  __nv_bfloat16* act = nullptr;        // [T * 8, INTER]
  __nv_bfloat16* down = nullptr;       // [T * 8, H]
  __nv_bfloat16* moe_sum = nullptr;    // [T, H]
  __nv_bfloat16* wscratch = nullptr;   // dequantized FP8 rows (if dense_fp8)
  float* y = nullptr;                  // [T, H]
};

// Device-side telemetry for DeepCrown (updated inside CUDA graph on every decode step).
struct DeepTelemetryDev {
  float merge_w[DEEP_K];
  float link_mass[DEEP_K * (DEEP_K + 1)];
  int expert_top_ids[DEEP_K * DEEP_TOPK];  // L22 top-8 NVFP4 experts recruited per strand
};

// ── Live Inference Engine for format == "squidling-deep-crown-v2" ────────────
class DeepCrown {
 public:
  explicit DeepCrown(const std::filesystem::path& safetensors_path, int max_m = 8, cudaStream_t stream = nullptr);
  ~DeepCrown();
  DeepCrown(const DeepCrown&) = delete;
  DeepCrown& operator=(const DeepCrown&) = delete;

  // Resets all per-strand sliding KV rings (ring_pos = -1) and conv states (= 0).
  void reset_state(cudaStream_t stream);

  // Snapshot / restore of ring_pos + conv states (for CUDA graph capture warmup).
  struct Snapshot {
    std::vector<DeviceBuffer> tensors;
  };
  Snapshot snapshot(cudaStream_t stream) const;
  void restore(const Snapshot& snap, cudaStream_t stream);

  // Replaces L18..L22 inside Decoder::decode (100% CUDA-graph capturable, m <= max_m).
  // Precondition: b.E[last_pass] has already been materialized from L17's write!
  // Postcondition: b.E[last_pass] holds E_merged and b.hid holds H_merged ready for L23 (with write=nullptr).
  void decode_l18_l22(const Weights& w, const Ablation& abl, Buffers& b, const std::int64_t* pos,
                      const LoopPlan& plan, void* attn_ws, std::size_t attn_ws_bytes,
                      const int* single_segments, bool pdl, cudaStream_t stream);

  // Replaces L18..L22 inside Prefiller::run for T contiguous tokens at pos0..pos0+T-1.
  // Precondition: E_last has already been materialized from L17's write!
  // Postcondition: E_last holds E_merged and hid_out holds H_merged ready for L23 (with write=nullptr).
  void prefill_l18_l22(const Weights& w, const Ablation& abl, const LoopPlan& plan,
                       const float* B0, const float* B1, const float* B2_last,
                       float* E_last, float* hid_out, int T, int pos0,
                       const DeepPrefillScratch& sc, cudaStream_t stream);

  // Updates live controls (<0.05 ms device copy). Returns true if `passes` or `enabled` changed (needs recapture).
  bool set_control(const CrownControl& ctrl, cudaStream_t stream);
  CrownControl control() const { return ctrl_; }
  int passes() const { return ctrl_.passes; }
  bool enabled() const { return ctrl_.enabled; }
  const std::string& path() const { return path_; }
  const std::array<std::string, DEEP_K>& aliases() const { return aliases_; }

  CrownTelemetry read_telemetry(cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string path_;
  std::array<std::string, DEEP_K> aliases_ = {"Analyst", "Builder", "Critic", "Synthesizer"};
  CrownControl ctrl_;
};

// ── Standalone Native CUDA Trainer for Deep-Split L18..L22 Crown-Tori ────────
struct DeepCrownChunk {
  int T = 0;                         // sequence length (<= 256)
  std::uint8_t domain = 0;           // 0..3
  std::vector<std::uint16_t> b0;     // [T * H] BF16
  std::vector<std::uint16_t> b1;     // [T * H] BF16
  std::vector<std::uint16_t> b2;     // [T * H] BF16 (B2[last_pass])
  std::vector<std::uint16_t> e_in;   // [T * H] BF16 (E[last_pass] entering L18)
  std::vector<std::int32_t> targets; // [T] next token ids in [0, UNPADDED_VOCAB)
  std::vector<std::uint8_t> mask;    // [T] 1 = compute CE loss (assistant tokens), 0 = KL-anchor only (prompt)
};

struct DeepCrownTrainConfig {
  int passes = 2;                    // 1..3 vertical Euler laps over L18..L22
  int stage1_steps_per_strand = 500;
  int stage2_steps = 900;
  float stage1_lr = 8e-4f;
  float stage2_lr = 5e-4f;
  float weight_decay = 1e-3f;
  float route_loss_w = 0.30f;        // specialist routing CE on StrandMerge
  float niche_loss_w = 0.15f;        // pairwise cosine repulsion on 128-expert routing affinities
  float rep_loss_w = 0.01f;          // pairwise cosine^2 repulsion on strand deltas
  float kl_w = 0.0f;                 // exact token-level KL(P_base || P_crown) anchor weight (e.g. 0.5 for on-policy CoT!)
  std::array<std::string, DEEP_K> aliases = {"Analyst", "Builder", "Critic", "Synthesizer"};
  std::filesystem::path output_path;
};

struct DeepCrownEvalMatrix {
  std::array<double, DEEP_K> base_ppl{};
  std::array<std::array<double, DEEP_K>, DEEP_K> solo_ppl{};
  std::array<double, DEEP_K> merged_cut_ppl{};
  std::array<double, DEEP_K> merged_live_ppl{};
  std::array<std::array<double, DEEP_K>, DEEP_K> front_share{};
  std::array<std::array<double, DEEP_K>, DEEP_K> expert_jaccard{};
  double mean_pairwise_cos = 0.0;
  double mean_expert_overlap = 1.0;
  std::array<double, DEEP_K> pass_gates{};
};

// Frozen tail of Inkling-2-Mini kept resident during Phase B (~4.0 GB VRAM total, L0..L17 unloaded!).
struct FrozenTail {
  std::array<Layer, 6> layers;  // layers[0..4] = L18..L22, layers[5] = L23
  Tensor final_query;           // fp32 [1, H]
  Tensor final_norm;            // fp32 [H]
  Dense unembed;                // [UNPADDED_VOCAB, H] BF16 or FP8
  Ablation abl;                 // ablation vectors (may be inactive)
  LoopPlan plan;                // loop plan for ablation visit mapping
  std::vector<DeviceBuffer> storage;
};

// Trains Deep-Split L18..L22 Crown-Tori through real frozen L18..L23 + 200,058-vocab softcapped head!
DeepCrownEvalMatrix train_deep_crown(const std::vector<DeepCrownChunk>& train_chunks,
                                     const std::vector<DeepCrownChunk>& val_chunks,
                                     const FrozenTail& tail,
                                     const DeepCrownTrainConfig& cfg,
                                     cudaStream_t stream,
                                     std::function<void(const std::string&)> log_cb = nullptr);

}  // namespace ingine::model
