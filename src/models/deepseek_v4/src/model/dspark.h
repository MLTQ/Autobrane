#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "kernels/moe/moe.h"
#include "model/spine_weights.h"
#include "whalord/config.h"

namespace whalord {

struct DSparkLayerWeights {
  const __nv_bfloat16* attn_norm = nullptr;
  const __nv_bfloat16* ffn_norm = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* kv_norm = nullptr;
  const float* attn_sink = nullptr;  // [64]

  // Block-32 FP8 attention projections
  Fp8MatrixRef wq_a;   // [1280, 5120]
  Fp8MatrixRef wq_b;   // [32768, 1280]
  Fp8MatrixRef wkv;    // [512, 5120]
  Fp8MatrixRef wo_a;   // [8192, 4096] (8 block-diagonal groups of [1024, 4096])
  Fp8MatrixRef wo_b;   // [5120, 8192]

  // 128 routed experts packed in rtr2 (top-3 active) + 1 FP8 block-32 shared expert!
  Fp8MatrixRef shared_w1;  // [2304, 5120]
  Fp8MatrixRef shared_w2;  // [5120, 2304]
  Fp8MatrixRef shared_w3;  // [2304, 5120]
  const __nv_bfloat16* gate_weight = nullptr;  // [128, 5120]
  const float* gate_bias = nullptr;            // [128]
  struct Rtr2Expert {
    RtrMatrixRef w1;  // [2304, 5120]
    RtrMatrixRef w2;  // [5120, 2304]
    RtrMatrixRef w3;  // [2304, 5120]
  };
  std::vector<Rtr2Expert> experts;  // [128]

  // 4-stream HC
  const float* hc_attn_fn = nullptr;
  const float* hc_attn_base = nullptr;
  const float* hc_attn_scale = nullptr;
  const float* hc_ffn_fn = nullptr;
  const float* hc_ffn_base = nullptr;
  const float* hc_ffn_scale = nullptr;
};

struct DSparkDraftResult {
  std::vector<int> tokens;       // [5] drafted tokens for pos+1 .. pos+5
  std::vector<float> confidence; // [5] sigmoid(confidence_head(x, markov_embed)) in (0, 1)
};

// Native 3-layer block-5 DSpark Speculative Drafter (`dspark_rtr2.safetensors`, 4.12 GB).
// Proposes 5 draft tokens in ~1.5-2.5 ms on primary GPU, amortizing streaming MoE fetches across
// up to 6 tokens verified in a single deduplicated high-QD io_uring pass!
class DSparkDrafter {
 public:
  DSparkDrafter() = default;
  ~DSparkDrafter();

  DSparkDrafter(const DSparkDrafter&) = delete;
  DSparkDrafter& operator=(const DSparkDrafter&) = delete;

  void load(const std::string& dspark_rtr2_path, const DeepSeekV41Config& cfg, int device_id = 0,
            const double* h_inv_freq_window = nullptr, std::size_t inv_freq_count = 0);
  void release();
  bool loaded() const noexcept { return gpu_slab_ != nullptr; }
  int device_id() const noexcept { return device_id_; }
  std::size_t vram_bytes() const noexcept { return gpu_slab_bytes_; }

  // Upload spine LM head + Paley-5120 tables onto DSpark's device when running cross-GPU!
  void bind_cross_gpu_head(
      const std::uint8_t* d_head_codes_main, std::size_t head_codes_bytes,
      const __half* d_head_scales_main, std::size_t head_scales_bytes,
      const float* d_cb_lm6_main, std::size_t cb_lm6_bytes,
      const float* d_sign_5120_main,
      const float* d_paley_5120_main,
      int main_device_id);

  void reset_sequence(cudaStream_t stream = nullptr);

  // Prefill / catch-up step: updates the 3 DSpark sliding-window KV caches from backbone
  // `d_main_hidden_15360` ([mean(h_L37), mean(h_L38), mean(h_L39)]) at position `pos`.
  // When DSpark lives on a secondary GPU, `main_hidden_on_main_gpu` is copied via 60 KB bounce buffer!
  void seed_main_kv(
      const float* main_hidden_on_main_gpu,
      const double* d_inv_freq_window_main,
      int pos,
      int main_device_id,
      cudaStream_t main_stream = nullptr);

  // Full 3-layer DSpark forward pass: updates main KV at `pos` AND drafts `block_size` (5)
  // candidate tokens for positions `pos + 1 .. pos + 5` along with per-token confidence scores!
  DSparkDraftResult draft_block(
      int input_token,
      const float* main_hidden_on_main_gpu,
      const double* d_inv_freq_window_main,
      const SpineWeights& spine,
      int pos,
      int main_device_id,
      cudaStream_t main_stream = nullptr);

 private:
  void allocate_scratch();
  void free_scratch();

  DeepSeekV41Config cfg_{};
  int device_id_ = 0;
  cudaStream_t own_stream_ = nullptr;
  void* gpu_slab_ = nullptr;
  std::size_t gpu_slab_bytes_ = 0;

  // Optional cross-GPU mirrors (only allocated when DSpark runs on a dedicated second GPU!)
  double* d_own_inv_freq_window_ = nullptr;
  std::uint8_t* d_own_head_codes_ = nullptr;
  __half* d_own_head_scales_ = nullptr;
  float* d_own_cb_lm6_ = nullptr;
  float* d_own_sign_5120_ = nullptr;
  float* d_own_paley_5120_ = nullptr;
  float* h_bounce_main_hidden_ = nullptr;  // 60 KB pinned host bounce buffer
  float* d_bounce_main_hidden_ = nullptr;  // 60 KB device copy on DSpark GPU

  // DSpark-owned rtr2 codebooks & Paley tables
  const float* cb_rtr2_ = nullptr;
  const float* paley_5120_ = nullptr;
  const float* paley_2304_ = nullptr;
  const float* sign_5120_ = nullptr;
  const float* sign_2304_ = nullptr;

  // Stage-0 input projection & Stage-2 head/Markov/Confidence
  Fp8MatrixRef main_proj_;                         // [5120, 15360]
  const __nv_bfloat16* main_norm_ = nullptr;       // [5120]
  const __nv_bfloat16* final_norm_ = nullptr;      // [5120]
  const __nv_bfloat16* markov_embed_ = nullptr;    // [129280, 256]
  const __nv_bfloat16* markov_head_ = nullptr;     // [129280, 256]
  const __nv_bfloat16* confidence_proj_ = nullptr; // [1, 5376]
  std::array<DSparkLayerWeights, 3> layers_{};

  // State & scratch buffers on GPU
  float* d_window_kv_ = nullptr;    // [3, window_size=128, 512]
  float* d_kv_concat_ = nullptr;    // [128 + 5, 512]
  float* d_main_x_ = nullptr;       // [5120]
  float* d_main_kv_ = nullptr;      // [512]
  float* d_h_ = nullptr;            // [5, 4, 5120]
  float* d_h_res_ = nullptr;        // [5, 4, 5120]
  float* d_pre_mix_ = nullptr;      // [5, 4]
  float* d_next_pre_ = nullptr;     // [5, 4]
  float* d_post_mix_ = nullptr;     // [5, 4]
  float* d_comb_mix_ = nullptr;     // [5, 16]
  float* d_x_ = nullptr;            // [5, 5120]
  float* d_x_norm_ = nullptr;       // [5, 5120]
  float* d_x_rot_5120_ = nullptr;   // [5, 5120]
  float* d_qr_ = nullptr;           // [5, 1280]
  float* d_q_ = nullptr;            // [5, 64 * 512]
  float* d_attn_o_ = nullptr;       // [5, 64 * 512]
  float* d_wo_a_out_ = nullptr;     // [5, 8192]
  float* d_sub_out_ = nullptr;      // [5, 5120]
  float* d_act_buf_ = nullptr;      // [2304]
  float* d_act_rot_ = nullptr;      // [2304]
  float* d_logits_ = nullptr;       // [5, 129280]
  float* d_markov_emb_ = nullptr;   // [256]
  float* d_markov_bias_ = nullptr;  // [129280]
  int* d_topk_idx_ = nullptr;       // [5 * 3]
  float* d_topk_w_ = nullptr;       // [5 * 3]
  int* h_topk_idx_ = nullptr;
  float* h_topk_w_ = nullptr;
  float* h_embed_tok_ = nullptr;
  float* h_embed_noise_ = nullptr;
  int* d_argmax_out_ = nullptr;
  float* d_conf_out_ = nullptr;
  // Persistent pre-uploaded identity pre-mix, async draft token/conf ring, and 2-stage argmax scratch.
  float* d_id_pre_ = nullptr;         // [B, 4]
  int* d_draft_toks_ = nullptr;       // [B + 1] (slot 0 = input_token, slots 1..B = drafted)
  float* d_draft_confs_ = nullptr;    // [B]
  float* d_argmax_blk_v_ = nullptr;   // [64]
  int* d_argmax_blk_i_ = nullptr;     // [64]
  int* h_draft_toks_ = nullptr;       // [B + 1] pinned
  float* h_draft_confs_ = nullptr;    // [B] pinned
};

}  // namespace whalord
