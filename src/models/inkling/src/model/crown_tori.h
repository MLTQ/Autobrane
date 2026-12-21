// Stranded Multi-Filament Euler Crown-Tori for Squidling (Inkling-2-Mini).
//
// Sits right atop Inkling's full 24-layer looped MoE core (between final_read `xf` and frozen `unembed` head):
//   - Splits xf [M, 2304] into K=4 individuated specialist tori (Analyst, Builder, Critic, Synthesizer)
//   - Runs N vertical Euler ODE laps (dt = 1/N) per strand with private SwiGLU FFN + lateral StrandLink braiding
//   - Fuses ONCE via StrandMerge into refined xf_out [M, 2304] -> Inkling's 200,058-vocab LM head
//   - Exact lossless identity at step 0 (w_down=0, link_o=0, merge_w2=0 => xf_out == xf bit-for-bit)
//   - 100% CUDA-graph capturable inside Decoder::decode with <0.05 ms live control updates (mix/solo/hear/cut)
#pragma once

#include "core/arena.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace ingine::model {

class DeepCrown;
struct DeepPrefillScratch;

inline constexpr int CROWN_K = 4;
inline constexpr int CROWN_D = HIDDEN;       // 2304
inline constexpr int CROWN_FFN = 512;        // per-strand private SwiGLU width
inline constexpr int CROWN_LINK_DIM = 512;   // 4 heads * 128
inline constexpr int CROWN_LINK_HEADS = 4;
inline constexpr int CROWN_LINK_HD = 128;
inline constexpr int CROWN_MERGE_DIM = 256;
inline constexpr int CROWN_MAX_PASSES = 12;

struct CrownControl {
  bool enabled = true;
  int passes = 6;                             // 1..12 Euler ODE laps
  bool cut_links = false;                     // mute lateral StrandLink cross-talk
  bool mix_auto = true;                       // true = learned StrandMerge, false = manual Voice Dial
  std::array<float, CROWN_K> mix = {0.25f, 0.25f, 0.25f, 0.25f};
  std::array<float, CROWN_K * CROWN_K> hear = {
      1, 1, 1, 1,
      1, 1, 1, 1,
      1, 1, 1, 1,
      1, 1, 1, 1,
  };
  std::array<int, CROWN_K> value_off = {0, 0, 0, 0};
};

struct CrownTelemetry {
  bool loaded = false;
  bool enabled = false;
  int passes = 6;
  std::string mode = "post-l23";  // "post-l23" or "deep-l18"
  std::string path;
  std::array<std::string, CROWN_K> aliases = {"Analyst", "Builder", "Critic", "Synthesizer"};
  std::array<float, CROWN_K> last_merge_w = {0.25f, 0.25f, 0.25f, 0.25f};
  std::array<float, CROWN_K * (CROWN_K + 1)> last_link_mass{};
  float expert_overlap = 1.0f;  // mean pairwise Jaccard overlap of L22 top-8 MoE experts (deep-l18)
  std::array<std::array<int, TOP_K>, CROWN_K> expert_top_ids{};
  CrownControl control;
};

// Device-side live control block (fixed pointer -> 100% CUDA-graph safe, <0.05 ms update).
struct CrownControlDev {
  int enabled = 1;
  int cut_links = 0;
  int mix_auto = 1;
  float mix[CROWN_K] = {0.25f, 0.25f, 0.25f, 0.25f};
  float hear[CROWN_K * CROWN_K] = {1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1};
  int value_off[CROWN_K] = {0, 0, 0, 0};
};

// Device-side telemetry readout (fixed pointer -> updated inside CUDA graph on every decode step).
struct CrownTelemetryDev {
  float merge_w[CROWN_K];
  float link_mass[CROWN_K * (CROWN_K + 1)];
};

// ── Live Inference Engine (loaded via --crown-tori in ingine-serve) ──────────
class CrownTori {
 public:
  explicit CrownTori(const std::filesystem::path& safetensors_path, int max_m = 8, cudaStream_t stream = nullptr);
  ~CrownTori();
  CrownTori(const CrownTori&) = delete;
  CrownTori& operator=(const CrownTori&) = delete;

  // Applies K=4 Multi-Filament Euler Crown-Tori IN-PLACE to xf [m, 2304] BF16 (m <= max_m).
  // No-op when loaded checkpoint is deep-l18 mode (which hooks L18..L22 directly).
  void apply_inplace(__nv_bfloat16* xf, int m, cudaStream_t stream) const;

  // Deep-Split L18..L22 mode detection and hooks (active when format == "squidling-deep-crown-v2").
  bool is_deep() const;
  bool is_deep_active() const;
  DeepCrown* deep() const { return deep_.get(); }
  void reset_state(cudaStream_t stream);

  // Updates live controls (<0.05 ms device copy). Returns true if `passes` (or deep `enabled`) changed.
  bool set_control(const CrownControl& ctrl, cudaStream_t stream);
  CrownControl control() const { return ctrl_; }
  int passes() const { return ctrl_.passes; }
  const std::string& path() const { return path_; }
  const std::array<std::string, CROWN_K>& aliases() const { return aliases_; }

  // Reads latest per-token merge_w[4], link_mass[4x5], and (deep-l18) L22 expert telemetry.
  CrownTelemetry read_telemetry(cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<DeepCrown> deep_;
  std::string path_;
  std::array<std::string, CROWN_K> aliases_ = {"Analyst", "Builder", "Critic", "Synthesizer"};
  CrownControl ctrl_;
};

// ── Standalone Native CUDA Full-Backprop Two-Stage Trainer ───────────────────
struct CrownTrainSample {
  std::vector<std::uint16_t> xf_bf16;  // [N_tok * CROWN_D] BF16 post-L23 final_read states
  std::vector<std::int32_t> targets;   // [N_tok] next token ids in [0, UNPADDED_VOCAB)
  std::vector<std::uint8_t> domains;   // [N_tok] domain id in [0, CROWN_K)
};

struct CrownTrainConfig {
  int passes = 6;
  int batch_size = 32;
  int stage1_steps_per_strand = 180;
  int stage2_steps = 240;
  float stage1_lr = 1.5e-3f;
  float stage2_lr = 8e-4f;
  float weight_decay = 1e-3f;
  float route_loss_w = 0.35f;      // specialist routing supervision on StrandMerge
  float repulsion_w = 0.08f;       // pairwise cosine^2 repulsion between strand deltas
  std::array<std::string, CROWN_K> aliases = {"Analyst", "Builder", "Critic", "Synthesizer"};
  std::filesystem::path output_path;
};

struct CrownEvalMatrix {
  std::array<double, CROWN_K> base_ppl{};                      // Base Inkling (0 passes) per domain
  std::array<std::array<double, CROWN_K>, CROWN_K> solo_ppl{}; // solo_ppl[torus][domain]
  std::array<double, CROWN_K> merged_cut_ppl{};                // StrandMerge, Links CUT
  std::array<double, CROWN_K> merged_live_ppl{};               // StrandMerge, Links LIVE
  std::array<std::array<double, CROWN_K>, CROWN_K> front_share{}; // front_share[domain][torus]
  double mean_pairwise_cos = 0.0;                              // mean |cos(delta_i, delta_j)| (lower = sharper!)
};

// Trains K=4 Multi-Filament Euler Crown-Tori with FULL exact CUDA backprop through Inkling's
// frozen 200,058-vocab softcapped unembed head, saves portable .safetensors, and returns 4x4 eval matrix!
CrownEvalMatrix train_crown_tori(const CrownTrainSample& train_data,
                                 const CrownTrainSample& val_data,
                                 const Dense& frozen_unembed,  // [UNPADDED_VOCAB, 2304] BF16 or FP8
                                 const CrownTrainConfig& cfg,
                                 cudaStream_t stream,
                                 std::function<void(const std::string&)> log_cb = nullptr);

}  // namespace ingine::model
