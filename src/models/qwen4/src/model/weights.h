#pragma once

// Direct HuggingFace safetensors weight loader for the Qwen4 family.
// Features:
//   - Fused load-time projections: QSA qkv, GDN qkvz & ab, Dense/Shared gate_up (zero step copies!)
//   - Exact PLE 128-shard FP8/BF16 host streaming + exact prime head_sizes/head_offsets tables
//   - Optional VQ2 (2.5 bpw) / OQ3 (3.5 bpw) MoE expert compression packs (--experts-quant)
//   - Optional native MTP / NextN speculative layer with load-time NVFP4 quantization (--mtp --mtp-fp4)
//   - Zero-copy hugepage pinned CPU embeddings (--embed-cpu) & FP8 dense quantization (--dense-fp8).

#include "core/arena.h"
#include "core/host_memory.h"
#include "core/safetensors.h"
#include "kernels/dense/bitplane_lmhead.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "model/loop_weights.h"
#include "model/lora.h"
#include "model/vision_encoder.h"
#include "qwunner/config.h"
#include "qwunner/generator.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwunner::model {

struct OwnedLinear {
  kernels::LinearWeight view;
  DeviceBuffer data_buf;
  DeviceBuffer scale_buf;
};

struct GrBlockWeights {
  DeviceBuffer hc_norm;   // FP32 [streams * H] (effective multiplier: 1 + w)
  DeviceBuffer inject;    // BF16 [streams, streams * H] (empty when final mixer or streams == 1)
  OwnedLinear down;       // [gr_lowrank, streams * H]
  OwnedLinear up;         // [streams * H, gr_lowrank]
};

struct GdnLayerWeights {
  OwnedLinear qkvz;         // FUSED [conv_channels + val_dim, H] = (in_proj_qkv | in_proj_z)
  OwnedLinear ab;           // FUSED [2 * v_heads, H] = (in_proj_a | in_proj_b)
  OwnedLinear out_proj;     // [H, val_dim]
  DeviceBuffer conv_w;      // FP32 [conv_channels, 4]
  DeviceBuffer A_log;       // FP32 [v_heads]
  DeviceBuffer dt_bias;     // FP32 [v_heads]
  DeviceBuffer norm_w;      // FP32 [128]
};

struct QsaLayerWeights {
  OwnedLinear qkv;          // FUSED [q_proj_rows + 2 * kv_dim, H] = (q_proj | k_proj | v_proj)
  OwnedLinear o_proj;       // [H, q_heads * head_dim]
  DeviceBuffer q_norm;      // FP32 [head_dim] (1 + w)
  DeviceBuffer k_norm;      // FP32 [head_dim] (1 + w)

  // Optional sparse indexer (empty when indexer_budget == 0).
  OwnedLinear idx_qk_proj;  // [(idx_heads + 1) * idx_dim, H]
  DeviceBuffer idx_q_norm;  // FP32 [idx_dim] (1 + w)
  DeviceBuffer idx_k_norm;  // FP32 [idx_dim] (1 + w)
};

struct MoeLayerWeights {
  OwnedLinear router;           // [num_experts, H]
  kernels::MoeExpertsView view;
  DeviceBuffer gate_w, gate_s, gate_s2;
  DeviceBuffer up_w, up_s, up_s2;
  DeviceBuffer down_w, down_s, down_s2;

  // Optional gated shared expert.
  bool has_shared = false;
  OwnedLinear shared_gate_up;    // FUSED [2 * shared_inter, H]
  OwnedLinear shared_down_proj;  // [H, shared_inter]
  OwnedLinear shared_gate;       // [1, H]
};

struct DenseMlpWeights {
  OwnedLinear gate_up;    // FUSED [2 * dense_inter, H]
  OwnedLinear down_proj;  // [H, dense_inter]
};

struct PleShardRef {
  const SafetensorsFile* file = nullptr;
  std::uint64_t offset = 0;
  std::int64_t rows = 0;
  std::int64_t cols = 0;
};

struct PleHostRuntime;

struct PleLayerWeights {
  std::int32_t layer = -1;
  bool is_fp8 = false;
  bool is_int4 = false;
  std::int32_t head_dim = 0;
  float ngram_scale = 1.0f;
  kernels::PleNgramParams ngram_params;
  std::vector<PleShardRef> shards;
  std::vector<std::int64_t> shard_row_offsets;
  std::shared_ptr<PleHostRuntime> host_runtime;

  OwnedLinear key_proj;      // [streams * H, ple_dim]
  OwnedLinear value_proj;    // [H, ple_dim]
  DeviceBuffer norm_key;     // FP32 [streams * H] (1 + w)
  DeviceBuffer norm_query;   // FP32 [streams * H] (1 + w)
  DeviceBuffer norm_conv;    // FP32 [streams * H] (1 + w)
  DeviceBuffer conv_w;       // FP32 [streams * H, conv_taps]

  [[nodiscard]] std::size_t gathered_row_bytes() const noexcept;
  void gather_rows_host(const std::uint32_t* row_ids, std::int32_t T, void* dst) const;
  void gather_rows_async_begin(const std::uint32_t* row_ids, std::int32_t T, void* dst,
                               std::uint32_t* ready_flag_host, std::uint32_t seq) const;
  void gather_rows_async_finish() const;
  void start_background_prewarm(int mode) const;
  void pause_prewarm() const noexcept;
  void resume_prewarm() const noexcept;
};

struct LayerWeights {
  bool is_qsa = false;
  bool is_moe = false;
  GrBlockWeights attn_gr;
  GrBlockWeights mlp_gr;
  GdnLayerWeights gdn;
  QsaLayerWeights qsa;
  MoeLayerWeights moe;
  DenseMlpWeights dense_mlp;
};

struct MtpWeights {
  bool loaded = false;
  DeviceBuffer pre_fc_norm_embedding;  // FP32 [H] (1 + w)
  DeviceBuffer pre_fc_norm_hidden;     // FP32 [streams * H] (1 + w)
  OwnedLinear fc_embedding;            // [H, H]
  OwnedLinear fc_hidden;               // [H, H]
  LayerWeights layer;                  // 1 QSA + MoE (or Dense) layer
  GrBlockWeights mixer;                // mtp.hyper_connection_mixer
};

struct DFlashNvfp4Weight {
  DeviceBuffer codes_buf;
  DeviceBuffer scales_buf;
  DeviceBuffer row_scale2_buf;
  const std::uint8_t* codes = nullptr;
  const std::uint8_t* scales = nullptr;
  const float* row_scale2 = nullptr;
  std::int32_t n = 0;
  std::int32_t k = 0;
};

struct DFlashLayerWeights {
  DeviceBuffer input_layernorm;           // BF16 [2048]
  DeviceBuffer post_attention_layernorm;  // BF16 [2048]
  DeviceBuffer q_norm;                    // BF16 [128]
  DeviceBuffer k_norm;                    // BF16 [128]
  DeviceBuffer attn_conv_base;            // BF16 [2, 2, 2048]
  OwnedLinear attn_conv_proj;             // [512, 2048]
  DeviceBuffer mlp_conv_base;             // BF16 [2, 2, 2048]
  OwnedLinear mlp_conv_proj;              // [512, 2048]
  OwnedLinear qkv_proj;                   // FUSED [2048 + 256 + 256, 2048]
  kernels::LinearWeight kv_proj_view;     // non-owning slice of qkv_proj rows [2048..2560)
  OwnedLinear o_proj;                     // [2048, 2048] (when !dflash_fp4)
  OwnedLinear gate_up_proj;               // FUSED [2 * inter, 2048] (when !dflash_fp4)
  OwnedLinear down_proj;                  // [2048, inter] (when !dflash_fp4)
  DFlashNvfp4Weight o_nvfp4;              // per-row-scale2 NVFP4 o_proj (when dflash_fp4)
  DFlashNvfp4Weight gate_up_nvfp4;        // interleaved NVFP4 gate|up (when dflash_fp4)
  DFlashNvfp4Weight down_nvfp4;           // per-row-scale2 NVFP4 down_proj (when dflash_fp4)
  [[nodiscard]] bool has_nvfp4() const noexcept {
    return o_nvfp4.codes != nullptr && gate_up_nvfp4.codes != nullptr && down_nvfp4.codes != nullptr;
  }
};

struct DFlashWeights {
  bool loaded = false;
  bool use_nvfp4 = false;
  bool codebooks_on_host = false;
  std::int32_t num_layers = 5;
  std::int32_t hidden = 2048;
  std::int32_t inter = 6144;
  std::int32_t sliding_window = 2048;
  std::int32_t block_size = 8;
  std::int32_t mask_token_id = 248077;
  bool is_causal = true;
  float rms_norm_eps = 1e-6f;
  std::int32_t target_layer_ids[5] = {19, 23, 27, 31, 35};

  OwnedLinear fc;                  // [2048, 10240]
  DeviceBuffer hidden_norm;        // BF16 [2048]
  DeviceBuffer norm;               // BF16 [2048]
  OwnedLinear selector_hidden;     // [256, 2048]
  DeviceBuffer pred_codebook;      // BF16 [vocab, 256] (when in VRAM)
  DeviceBuffer succ_codebook;      // BF16 [vocab, 256] (when in VRAM)
  HostRegion codebooks_host;       // zero-copy pinned host codebooks (when codebooks_on_host)
  const __nv_bfloat16* pred_codebook_ptr = nullptr;
  const __nv_bfloat16* succ_codebook_ptr = nullptr;
  std::vector<DFlashLayerWeights> layers;

  // Returns tap slot 0..4 if main decoder layer `l` is `target_layer_ids[s] + 1`, else -1.
  std::int32_t tap_slot_for_layer(std::int32_t l) const noexcept {
    if (!loaded) return -1;
    for (std::int32_t s = 0; s < 5; ++s) {
      if (target_layer_ids[s] + 1 == l) return s;
    }
    return -1;
  }
};

struct DmtpConvWeights {
  DeviceBuffer base_kernel;        // BF16 [4, H]
  OwnedLinear kernel_projection;   // [4 * (H / 16), H]
};

struct DmtpLayerWeights {
  GrBlockWeights attn_hc;
  GrBlockWeights mlp_hc;
  DmtpConvWeights attn_conv;
  DmtpConvWeights mlp_conv;
  OwnedLinear qkvg;                // [9216, H] = q[4096] | gate[4096] | k[512] | v[512]
  kernels::LinearWeight kv_view;   // non-owning [1024, H] slice over rows [8192..9216) of qkvg
  DeviceBuffer q_norm;             // FP32 [256] (1 + w)
  DeviceBuffer k_norm;             // FP32 [256] (1 + w)
  OwnedLinear o_proj;              // [H, 4096]
  OwnedLinear gate_up;             // [2 * inter, H]
  OwnedLinear down_proj;           // [H, inter]
};

struct DmtpConditionerWeights {
  DeviceBuffer norm;               // FP32 [H] (plain w, NOT zero-centered)
  OwnedLinear down;                // BF16 [256, H]
  OwnedLinear proj;                // BF16 [H, 256]
};

struct DmtpWeights {
  bool loaded = false;
  std::int32_t hidden = 0;
  std::int32_t num_layers = 0;
  std::int32_t inter = 0;
  std::int32_t block_size = 8;
  std::int32_t mask_token_id = 248280;
  std::int32_t sliding_window = 2048;
  std::int32_t selector_rank = 256;
  float rms_eps = 1e-6f;
  std::vector<std::int32_t> target_layer_ids;  // e.g. [0, 10, 20, 30, 39]

  OwnedLinear fc;                  // [H, num_taps * H]
  DeviceBuffer hidden_norm;        // FP32 [H] (1 + w)
  GrBlockWeights hc_mixer;         // no inject
  std::vector<DmtpLayerWeights> layers;
  DmtpConditionerWeights cond;
  OwnedLinear selector_hidden;     // BF16 [256, H]
  DeviceBuffer pred_codebook;      // BF16 [V, 256] (when VRAM-resident)
  DeviceBuffer succ_codebook;      // BF16 [V, 256]
  HostRegion codebooks_host;       // optional zero-copy UVA pinned host codebooks
  bool codebooks_on_host = false;
  const __nv_bfloat16* pred_codebook_ptr = nullptr;
  const __nv_bfloat16* succ_codebook_ptr = nullptr;

  static bool is_dmtp_dir(const std::filesystem::path& dir);

  [[nodiscard]] std::int32_t tap_slot_for_layer(std::int32_t l) const noexcept {
    for (std::size_t i = 0; i < target_layer_ids.size(); ++i) {
      if (target_layer_ids[i] + 1 == l) return static_cast<std::int32_t>(i);
    }
    return -1;
  }
  [[nodiscard]] bool captures_final_tap(std::int32_t num_model_layers) const noexcept {
    return !target_layer_ids.empty() && target_layer_ids.back() == num_model_layers - 1;
  }
};

struct Weights {
  ModelConfig cfg;
  std::unique_ptr<SafetensorsModel> safetensors;
  std::unique_ptr<SafetensorsModel> ple_safetensors;  // optional PLE shard override (keeps mmaps alive)

  bool embed_on_cpu = false;
  DeviceBuffer embed_gpu;
  HostRegion embed_host;
  const __nv_bfloat16* embed_dev_ptr = nullptr;

  OwnedLinear lm_head;
  DeviceBuffer lm_head_bp_buf;
  kernels::BitPlaneLmHeadView lm_head_bp;
  OwnedLinear draft_head_owned;           // L2-resident 32K FP8_ROW/BF16 copy when bitplane/shortlist
  kernels::LinearWeight draft_head_view;  // L2-resident 32K slice of lm_head!
  DeviceBuffer draft_vocab_ids_dev;       // optional int32 [draft_n] control-token shortlist map
  std::vector<std::int32_t> draft_vocab_ids_host;
  GrBlockWeights final_mixer;

  bool has_bitplane_lmhead() const noexcept { return lm_head_bp.hi4 != nullptr; }
  bool has_draft_vocab_map() const noexcept { return draft_vocab_ids_dev.p != nullptr; }

  std::vector<LayerWeights> layers;
  std::vector<PleLayerWeights> ples;
  MtpWeights mtp;
  DFlashWeights dflash;
  DmtpWeights dmtp;
  LoopAdapterWeights loop_adapter;
  LoraInfo merged_lora_info;
  std::unique_ptr<VisionEncoder> vision;

  const PleLayerWeights* find_ple(std::int32_t layer) const noexcept {
    for (const auto& p : ples) {
      if (p.layer == layer) return &p;
    }
    return nullptr;
  }

  static Weights load(const RuntimeOptions& opt, cudaStream_t stream);
};

}  // namespace qwunner::model
