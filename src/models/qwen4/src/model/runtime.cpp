#include "model/runtime.h"
#include "model/neuron_lens.h"
#include "model/prefix_cache.h"

#include "core/device.h"
#include "kernels/dense/dense.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "model/tap_stream.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_set>

namespace qwunner::model {
namespace {

using namespace qwunner::kernels;

inline void aux_fork(const AuxStreamCtx* aux, cudaStream_t main_s) {
  CUDA_CHECK(cudaEventRecord(aux->fork_ev, main_s));
  CUDA_CHECK(cudaStreamWaitEvent(aux->stream, aux->fork_ev, 0));
}

inline void aux_join(const AuxStreamCtx* aux, cudaStream_t main_s) {
  CUDA_CHECK(cudaEventRecord(aux->join_ev, aux->stream));
  CUDA_CHECK(cudaStreamWaitEvent(main_s, aux->join_ev, 0));
}

GdnGeom make_gdn_geom(const ModelConfig& c) {
  return {c.gdn_qk_heads, c.gdn_v_heads, c.gdn_key_head_dim, c.gdn_conv_width};
}

QsaGeom make_qsa_geom(const ModelConfig& c, float rope_scale = 1.0f,
                      std::int32_t yarn_orig_ctx = 0) {
  QsaGeom g;
  g.q_heads = c.qsa_heads;
  g.kv_heads = c.qsa_kv_heads;
  g.head_dim = c.qsa_head_dim;
  g.rotary_dim = c.rotary_dim;
  g.rope_theta = c.rope_theta;
  g.rms_eps = c.rms_eps;
  g.attn_output_gate = c.attn_output_gate;
  g.rope_scale = rope_scale;
  g.yarn_orig_ctx = (yarn_orig_ctx > 0) ? yarn_orig_ctx : c.max_positions;
  g.indexer_heads = c.indexer_heads;
  g.indexer_head_dim = c.indexer_head_dim;
  g.indexer_block = c.indexer_block;
  g.indexer_top_blocks = c.indexer_top_blocks();
  return g;
}

void run_gr_read_tail(const ModelConfig& cfg, const GrBlockWeights& gr, std::int32_t T,
                      ForwardWorkspace& ws, cublasHandle_t cublas, cudaStream_t stream) {
  linear_gr_down_silu_quarter(static_cast<const __nv_bfloat16*>(ws.Xn.p), T, gr.down.view,
                              static_cast<float*>(ws.gr_down_f32.p),
                              static_cast<__nv_bfloat16*>(ws.gr_r.p), cublas, ws.dequant_ws.p,
                              ws.dequant_ws.bytes, stream);
  linear_gr_up_mix(static_cast<const __nv_bfloat16*>(ws.gr_r.p),
                   static_cast<const __nv_bfloat16*>(ws.Xn.p), T, cfg.hidden, cfg.streams,
                   gr.up.view, static_cast<float*>(ws.gr_up_f32.p),
                   static_cast<__nv_bfloat16*>(ws.mix.p), cublas, ws.dequant_ws.p,
                   ws.dequant_ws.bytes, stream);
}

void run_gr_read(const ModelConfig& cfg, const GrBlockWeights& gr, const float* X, std::int32_t T,
                 bool with_inject, ForwardWorkspace& ws, cublasHandle_t cublas,
                 cudaStream_t stream) {
  if (!cfg.has_gr()) {
    rmsnorm(X, /*x_f32=*/true, static_cast<const float*>(gr.hc_norm.p), T, cfg.hidden, cfg.rms_eps,
            static_cast<__nv_bfloat16*>(ws.mix.p), stream);
    return;
  }
  gr_norm(X, static_cast<const float*>(gr.hc_norm.p),
          with_inject ? static_cast<const __nv_bfloat16*>(gr.inject.p) : nullptr, T, cfg.hidden,
          cfg.streams, cfg.rms_eps, static_cast<__nv_bfloat16*>(ws.Xn.p),
          with_inject ? static_cast<float*>(ws.gr_inj.p) : nullptr, stream);
  run_gr_read_tail(cfg, gr, T, ws, cublas, stream);
}

void run_gr_write_and_read(const ModelConfig& cfg, const GrBlockWeights& gr, float* X,
                           const void* deferred_y, bool deferred_y_f32, std::int32_t T,
                           bool with_inject, ForwardWorkspace& ws, cublasHandle_t cublas,
                           cudaStream_t stream) {
  if (deferred_y == nullptr) {
    run_gr_read(cfg, gr, static_cast<const float*>(X), T, with_inject, ws, cublas, stream);
    return;
  }
  if (!cfg.has_gr()) {
    gr_write_and_norm(X, nullptr, deferred_y, deferred_y_f32,
                      static_cast<const float*>(gr.hc_norm.p), nullptr, T, cfg.hidden, 1,
                      cfg.rms_eps, static_cast<__nv_bfloat16*>(ws.mix.p), nullptr, stream);
    return;
  }
  gr_write_and_norm(X, static_cast<const float*>(ws.gr_inj.p), deferred_y, deferred_y_f32,
                    static_cast<const float*>(gr.hc_norm.p),
                    with_inject ? static_cast<const __nv_bfloat16*>(gr.inject.p) : nullptr, T,
                    cfg.hidden, cfg.streams, cfg.rms_eps, static_cast<__nv_bfloat16*>(ws.Xn.p),
                    with_inject ? static_cast<float*>(ws.gr_inj.p) : nullptr, stream);
  run_gr_read_tail(cfg, gr, T, ws, cublas, stream);
}

void run_ffn_layer(const ModelConfig& cfg, const LayerWeights& lw, float* X_dev, std::int32_t T,
                   ForwardWorkspace& ws, cublasHandle_t cublas, cudaStream_t stream,
                   const void* deferred_attn_y = nullptr, bool deferred_attn_f32 = false,
                   const float* steer_vec = nullptr, const float* steer_scale_dev = nullptr,
                   bool capture_last_moe_act = false, const AuxStreamCtx* aux = nullptr,
                   int layer_idx = -1) {
  run_gr_write_and_read(cfg, lw.mlp_gr, X_dev, deferred_attn_y, deferred_attn_f32, T,
                        /*with_inject=*/true, ws, cublas, stream);

  LoraRuntime* lora = (ws.lora != nullptr && ws.lora->valid_layer(layer_idx)) ? ws.lora : nullptr;

  auto run_shared_expert = [&](cublasHandle_t sh_cublas, void* sh_dequant, std::size_t sh_dq_bytes,
                               bool use_aux_lora, cudaStream_t sh_stream) {
    if (lora != nullptr && lora->layer(layer_idx).has_shared_gate_up()) {
      linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.moe.shared_gate_up.view,
                     ws.mlp_gate_up.p, false, sh_cublas, sh_dequant, sh_dq_bytes, sh_stream);
      lora->apply_shared_gate_up(layer_idx, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                 static_cast<__nv_bfloat16*>(ws.mlp_gate_up.p), cfg.shared_inter,
                                 use_aux_lora, sh_stream);
      swiglu_packed(static_cast<const __nv_bfloat16*>(ws.mlp_gate_up.p), T, cfg.shared_inter,
                    static_cast<__nv_bfloat16*>(ws.mlp_act.p), sh_stream);
    } else {
      linear_gate_up_swiglu(static_cast<const __nv_bfloat16*>(ws.mix.p), T, cfg.shared_inter,
                            lw.moe.shared_gate_up.view,
                            static_cast<__nv_bfloat16*>(ws.mlp_gate_up.p),
                            static_cast<__nv_bfloat16*>(ws.mlp_act.p), sh_cublas, sh_dequant,
                            sh_dq_bytes, sh_stream);
    }
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mlp_act.p), T, lw.moe.shared_down_proj.view,
                   ws.shared_out.p, false, sh_cublas, sh_dequant, sh_dq_bytes, sh_stream);
    if (lora != nullptr) {
      lora->apply_shared_down(layer_idx, static_cast<const __nv_bfloat16*>(ws.mlp_act.p), T,
                              static_cast<__nv_bfloat16*>(ws.shared_out.p), cfg.hidden,
                              use_aux_lora, sh_stream);
    }
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.moe.shared_gate.view,
                   ws.shared_gate_l.p, true, sh_cublas, sh_dequant, sh_dq_bytes, sh_stream);
    if (lora != nullptr) {
      lora->apply_shared_expert_gate(layer_idx, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                     static_cast<float*>(ws.shared_gate_l.p), use_aux_lora,
                                     sh_stream);
    }
  };

  if (lw.is_moe) {
    const bool overlap_shared =
        (lw.moe.has_shared && aux != nullptr && aux->valid() && (T <= 8 || T > 64) &&
         ws.aux_dequant_ws.p != nullptr);
    if (overlap_shared) {
      aux_fork(aux, stream);
      run_shared_expert(aux->cublas, ws.aux_dequant_ws.p, ws.aux_dequant_ws.bytes,
                        /*use_aux_lora=*/true, aux->stream);
    }

    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.moe.router.view,
                   ws.moe_logits.p, true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    if (lora != nullptr) {
      lora->apply_moe_router(layer_idx, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                             static_cast<float*>(ws.moe_logits.p), cfg.num_experts,
                             /*use_aux_lora=*/false, stream);
    }
    moe_route_softmax(static_cast<const float*>(ws.moe_logits.p), cfg.num_experts, T,
                      cfg.num_experts, cfg.top_k, cfg.norm_topk_prob,
                      static_cast<std::int32_t*>(ws.moe_idx.p),
                      static_cast<float*>(ws.moe_wts.p), stream);
    bool shared_fused_in_down = false;
    if (T > 8 && ws.dequant_ws.p != nullptr && ws.dequant_ws.bytes >= (16ull << 20)) {
      moe_forward_prefill(static_cast<const __nv_bfloat16*>(ws.mix.p),
                          static_cast<const std::int32_t*>(ws.moe_idx.p),
                          static_cast<const float*>(ws.moe_wts.p), lw.moe.view, T, cfg.top_k,
                          static_cast<float*>(ws.ffn_y.p), cublas, ws.dequant_ws.p,
                          ws.dequant_ws.bytes, stream);
      if (capture_last_moe_act) {
        const __nv_bfloat16* mix_last =
            static_cast<const __nv_bfloat16*>(ws.mix.p) +
            static_cast<std::int64_t>(T - 1) * cfg.hidden;
        const std::int32_t* idx_last =
            static_cast<const std::int32_t*>(ws.moe_idx.p) +
            static_cast<std::int64_t>(T - 1) * cfg.top_k;
        moe_up_swiglu(mix_last, idx_last, lw.moe.view, 1, cfg.top_k,
                      static_cast<__nv_bfloat16*>(ws.moe_act.p), stream);
      }
    } else {
      // Tensor-Core m16n8k16 MoE decode with on-the-fly ballot deduplication for T=1..8
      // (supports NVFP4_G16, OQ3, VQ2, BF16; automatic SIMT fallback for exotic small shapes).
      moe_up_swiglu(static_cast<const __nv_bfloat16*>(ws.mix.p),
                    static_cast<const std::int32_t*>(ws.moe_idx.p), lw.moe.view, T, cfg.top_k,
                    static_cast<__nv_bfloat16*>(ws.moe_act.p), stream);
      if (lw.moe.has_shared) {
        if (overlap_shared) {
          aux_join(aux, stream);
        } else {
          run_shared_expert(cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                            /*use_aux_lora=*/false, stream);
        }
        moe_down_combine(static_cast<const __nv_bfloat16*>(ws.moe_act.p),
                         static_cast<const std::int32_t*>(ws.moe_idx.p),
                         static_cast<const float*>(ws.moe_wts.p), lw.moe.view, T, cfg.top_k,
                         static_cast<float*>(ws.ffn_y.p), stream,
                         static_cast<const __nv_bfloat16*>(ws.shared_out.p),
                         static_cast<const float*>(ws.shared_gate_l.p), 1);
        shared_fused_in_down = true;
      } else {
        moe_down_combine(static_cast<const __nv_bfloat16*>(ws.moe_act.p),
                         static_cast<const std::int32_t*>(ws.moe_idx.p),
                         static_cast<const float*>(ws.moe_wts.p), lw.moe.view, T, cfg.top_k,
                         static_cast<float*>(ws.ffn_y.p), stream);
      }
    }
    if (lw.moe.has_shared && !shared_fused_in_down) {
      if (overlap_shared) {
        aux_join(aux, stream);
      } else {
        run_shared_expert(cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                          /*use_aux_lora=*/false, stream);
      }
      shared_expert_add(static_cast<float*>(ws.ffn_y.p),
                        static_cast<const __nv_bfloat16*>(ws.shared_out.p),
                        static_cast<const float*>(ws.shared_gate_l.p), 1, T, cfg.hidden, stream);
    }
    gr_write_steer(X_dev, cfg.has_gr() ? static_cast<const float*>(ws.gr_inj.p) : nullptr,
                   ws.ffn_y.p, /*y_f32=*/true, steer_vec, steer_scale_dev, T, cfg.hidden,
                   cfg.streams, stream);
  } else {
    if (lora != nullptr && lora->layer(layer_idx).has_dense_gate_up()) {
      linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.dense_mlp.gate_up.view,
                     ws.mlp_gate_up.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
      lora->apply_dense_gate_up(layer_idx, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<__nv_bfloat16*>(ws.mlp_gate_up.p), cfg.dense_inter,
                                /*use_aux_lora=*/false, stream);
      swiglu_packed(static_cast<const __nv_bfloat16*>(ws.mlp_gate_up.p), T, cfg.dense_inter,
                    static_cast<__nv_bfloat16*>(ws.mlp_act.p), stream);
    } else {
      linear_gate_up_swiglu(static_cast<const __nv_bfloat16*>(ws.mix.p), T, cfg.dense_inter,
                            lw.dense_mlp.gate_up.view,
                            static_cast<__nv_bfloat16*>(ws.mlp_gate_up.p),
                            static_cast<__nv_bfloat16*>(ws.mlp_act.p), cublas, ws.dequant_ws.p,
                            ws.dequant_ws.bytes, stream);
    }
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mlp_act.p), T, lw.dense_mlp.down_proj.view,
                   ws.ffn_y.p, true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    if (lora != nullptr) {
      lora->apply_dense_down(layer_idx, static_cast<const __nv_bfloat16*>(ws.mlp_act.p), T,
                             static_cast<float*>(ws.ffn_y.p), cfg.hidden,
                             /*use_aux_lora=*/false, stream);
    }
    gr_write_steer(X_dev, cfg.has_gr() ? static_cast<const float*>(ws.gr_inj.p) : nullptr,
                   ws.ffn_y.p, /*y_f32=*/true, steer_vec, steer_scale_dev, T, cfg.hidden,
                   cfg.streams, stream);
  }
}

void run_lm_head(const Weights& w, ForwardWorkspace& ws, const __nv_bfloat16* x, std::int32_t T,
                 float* logits_out, cublasHandle_t cublas, cudaStream_t stream) {
  if (w.has_bitplane_lmhead()) {
    if (T >= 1 && T <= kBpMaxTokens && ws.bp_ws.p != nullptr) {
      bitplane_lmhead_forward(x, T, w.lm_head_bp, logits_out, ws.bp_ws.p, stream);
    } else {
      bitplane_lmhead_forward_exact_all(x, T, w.lm_head_bp, logits_out, stream);
    }
  } else {
    linear_forward(x, T, w.lm_head.view, logits_out, /*out_f32=*/true, cublas, ws.dequant_ws.p,
                   ws.dequant_ws.bytes, stream);
  }
}

bool can_use_slab_single_shot(const ModelConfig& cfg, const ModelState& state, std::int32_t T) {
  if (!state.slab || T < 1 || T > 8 || !cfg.has_qsa_indexer()) return false;
  const std::int32_t slab_slots = std::max<std::int32_t>(1, state.slab->slab_tokens() / 16);
  const std::int32_t max_tiles_per_tok = std::max<std::int32_t>(
      1, cfg.indexer_top_blocks() * std::max<std::int32_t>(1, cfg.indexer_block / 16));
  return (slab_slots >= std::min<std::int32_t>(T, 4) * max_tiles_per_tok) &&
         (static_cast<std::int64_t>(T) * max_tiles_per_tok <= 4096);
}

// Runs layer `l` up through GDN (full) OR QSA pre-KV projections (qkv + qk_norm_rope + idx_qk_proj).
// 100% pure GPU / CUDA-graph capturable!
void run_layer_pre_qsa_kv(const Weights& w, ModelState& state, ForwardWorkspace& ws, int l,
                          int pass, bool is_final_visit, std::int32_t T, const GdnGeom& gdn_g,
                          const QsaGeom& qsa_g, bool all_token_logits, cublasHandle_t cublas,
                          cudaStream_t stream, const AuxStreamCtx* aux = nullptr) {
  const auto& cfg = w.cfg;
  const auto& lw = w.layers[static_cast<std::size_t>(l)];

  // Optional PLE GPU dequant + mix (only on pass 0; stateless index lookup for graph segments).
  if (pass == 0) {
    for (std::size_t pi = 0; pi < w.ples.size(); ++pi) {
      if (w.ples[pi].layer != l) continue;
      const auto& ple = w.ples[pi];
      auto& pst = state.ple[pi];
      if (!ple.shards.empty()) {
        const auto* ready_flag = static_cast<const std::uint32_t*>(ws.ple_ready_flag.device_ptr());
        const auto* exp_seq = static_cast<const std::uint32_t*>(ws.ple_expected_seq.p);
        if (ple.is_int4) {
          ple_dequant_int4(static_cast<const std::uint8_t*>(ws.ple_mapped_staging.device_ptr()),
                           ple.ngram_scale, T, cfg.ple_total_heads(), ple.head_dim,
                           static_cast<__nv_bfloat16*>(ws.ple_E.p), stream, ready_flag, exp_seq);
        } else if (ple.is_fp8) {
          ple_dequant_fp8(static_cast<const std::uint8_t*>(ws.ple_mapped_staging.device_ptr()),
                          ple.ngram_scale, T, cfg.ple_embed_dim,
                          static_cast<__nv_bfloat16*>(ws.ple_E.p), stream, ready_flag, exp_seq);
        } else {
          ple_copy_bf16(static_cast<const __nv_bfloat16*>(ws.ple_mapped_staging.device_ptr()), T,
                        cfg.ple_embed_dim, static_cast<__nv_bfloat16*>(ws.ple_E.p), stream,
                        ready_flag, exp_seq);
        }
        linear_forward(static_cast<const __nv_bfloat16*>(ws.ple_E.p), T, ple.key_proj.view,
                       ws.ple_K.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
        linear_forward(static_cast<const __nv_bfloat16*>(ws.ple_E.p), T, ple.value_proj.view,
                       ws.ple_V.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
        PleMixWeights pmw{static_cast<const float*>(ple.norm_key.p),
                          static_cast<const float*>(ple.norm_query.p),
                          static_cast<const float*>(ple.norm_conv.p),
                          static_cast<const float*>(ple.conv_w.p)};
        ple_mix(static_cast<float*>(ws.X.p), static_cast<const __nv_bfloat16*>(ws.ple_K.p),
                static_cast<const __nv_bfloat16*>(ws.ple_V.p), pmw,
                static_cast<__nv_bfloat16*>(pst.conv_state.p),
                static_cast<__nv_bfloat16*>(ws.ple_c.p), static_cast<float*>(ws.ple_sig.p), T,
                cfg.hidden, cfg.streams, cfg.ple_conv_taps, cfg.ple_conv_dilation, cfg.rms_eps,
                /*commit_state=*/!all_token_logits, stream);
      }
      break;
    }
  }

  run_gr_read(cfg, lw.attn_gr, static_cast<float*>(ws.X.p), T, /*with_inject=*/true, ws, cublas,
              stream);

  // Optional DFlash2 / DMTP target hidden-state tap capture (final visit only!).
  if (is_final_visit && w.dflash.loaded && ws.dflash_feat.p != nullptr) {
    const std::int32_t tap_slot = w.dflash.tap_slot_for_layer(l);
    if (tap_slot >= 0) {
      const std::int32_t row_off = std::max<std::int32_t>(0, T - ws.dflash_max_ctx_rows);
      dflash_capture_tap(static_cast<const __nv_bfloat16*>(ws.mix.p), T, row_off, tap_slot,
                         static_cast<__nv_bfloat16*>(ws.dflash_feat.p), stream);
    }
  } else if (is_final_visit && w.dmtp.loaded && ws.dflash_feat.p != nullptr) {
    const std::int32_t tap_slot = w.dmtp.tap_slot_for_layer(l);
    if (tap_slot >= 0) {
      dmtp_capture_tap(static_cast<const __nv_bfloat16*>(ws.mix.p), T, 0, tap_slot,
                       static_cast<std::int32_t>(w.dmtp.target_layer_ids.size()), cfg.hidden,
                       static_cast<__nv_bfloat16*>(ws.dflash_feat.p), stream);
    }
  }

  if (!lw.is_qsa) {
    const int gi = state.gdn_slot[static_cast<std::size_t>(l) * state.loop_passes + pass];
    auto& gst = state.gdn[static_cast<std::size_t>(gi)];
    const bool use_aux = (aux != nullptr && aux->valid() && ws.aux_dequant_ws.p != nullptr);
    const bool record_replay = (all_token_logits && T <= ModelState::kGdnMaxReplayT &&
                                state.gdn_replay_conv_out.p != nullptr);
    const std::size_t C = static_cast<std::size_t>(cfg.gdn_conv_channels());
    const std::size_t V = static_cast<std::size_t>(cfg.gdn_v_heads);
    const std::size_t stride_tok =
        static_cast<std::size_t>(ModelState::kGdnReplayBanks) * ModelState::kGdnMaxReplayT;
    __nv_bfloat16* replay_conv_base =
        (state.gdn_replay_conv_out.p != nullptr)
            ? static_cast<__nv_bfloat16*>(state.gdn_replay_conv_out.p) +
                  static_cast<std::size_t>(gi) * stride_tok * C
            : nullptr;
    __nv_bfloat16* replay_qkv_base =
        (state.gdn_replay_qkv.p != nullptr)
            ? static_cast<__nv_bfloat16*>(state.gdn_replay_qkv.p) +
                  static_cast<std::size_t>(gi) * stride_tok * C
            : nullptr;
    float* replay_g_base =
        (state.gdn_replay_g.p != nullptr)
            ? static_cast<float*>(state.gdn_replay_g.p) +
                  static_cast<std::size_t>(gi) * stride_tok * V
            : nullptr;
    float* replay_beta_base =
        (state.gdn_replay_beta.p != nullptr)
            ? static_cast<float*>(state.gdn_replay_beta.p) +
                  static_cast<std::size_t>(gi) * stride_tok * V
            : nullptr;
    const auto* pending_ptr = static_cast<const GdnPendingFold*>(state.gdn_pending_dev.p);

    if (T <= ModelState::kGdnMaxReplayT) {
      // Decode / Verify (T <= 8): overlap small gdn.ab GEMV on aux_stream behind qkvz + conv_silu!
      if (use_aux) {
        aux_fork(aux, stream);
        linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.gdn.ab.view, ws.gdn_ab.p,
                       true, aux->cublas, ws.aux_dequant_ws.p, ws.aux_dequant_ws.bytes,
                       aux->stream);
        if (ws.lora != nullptr) {
          ws.lora->apply_gdn_ab(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<float*>(ws.gdn_ab.p), cfg.gdn_v_heads, true,
                                aux->stream);
        }
      }
      linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.gdn.qkvz.view, ws.gdn_qkvz.p,
                     false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
      if (ws.lora != nullptr) {
        ws.lora->apply_gdn_qkvz(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<__nv_bfloat16*>(ws.gdn_qkvz.p),
                                cfg.gdn_conv_channels(), cfg.gdn_qkvz_rows(), false, stream);
      }
      if (!use_aux) {
        linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.gdn.ab.view, ws.gdn_ab.p,
                       true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
        if (ws.lora != nullptr) {
          ws.lora->apply_gdn_ab(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<float*>(ws.gdn_ab.p), cfg.gdn_v_heads, false, stream);
        }
      }
      __nv_bfloat16* conv_out_dst =
          record_replay ? replay_conv_base : static_cast<__nv_bfloat16*>(ws.gdn_conv_out.p);
      gdn_conv_silu(static_cast<const __nv_bfloat16*>(ws.gdn_qkvz.p), cfg.gdn_qkvz_rows(),
                    static_cast<const float*>(lw.gdn.conv_w.p),
                    static_cast<__nv_bfloat16*>(gst.conv.p), conv_out_dst, gdn_g, T, !record_replay,
                    stream, replay_qkv_base, ModelState::kGdnMaxReplayT, pending_ptr);
      if (use_aux) aux_join(aux, stream);
      gdn_recurrent_fused(conv_out_dst, static_cast<const float*>(ws.gdn_ab.p),
                          static_cast<const float*>(lw.gdn.A_log.p),
                          static_cast<const float*>(lw.gdn.dt_bias.p),
                          static_cast<float*>(gst.recurrent.p),
                          static_cast<__nv_bfloat16*>(ws.gdn_core.p), gdn_g, T, cfg.rms_eps,
                          !record_replay, replay_conv_base, replay_g_base, replay_beta_base,
                          ModelState::kGdnMaxReplayT, pending_ptr, stream);
    } else {
      // Prefill path (T > 8): overlap gdn.ab + gdn_gating on aux_stream behind gdn_conv_silu (T > 64)!
      linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.gdn.qkvz.view, ws.gdn_qkvz.p,
                     false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
      if (ws.lora != nullptr) {
        ws.lora->apply_gdn_qkvz(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<__nv_bfloat16*>(ws.gdn_qkvz.p),
                                cfg.gdn_conv_channels(), cfg.gdn_qkvz_rows(), false, stream);
      }
      const bool overlap_prefill_ab = use_aux && (T > 64);
      if (overlap_prefill_ab) {
        aux_fork(aux, stream);
        linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.gdn.ab.view, ws.gdn_ab.p,
                       true, aux->cublas, ws.aux_dequant_ws.p, ws.aux_dequant_ws.bytes,
                       aux->stream);
        if (ws.lora != nullptr) {
          ws.lora->apply_gdn_ab(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<float*>(ws.gdn_ab.p), cfg.gdn_v_heads, true,
                                aux->stream);
        }
        gdn_gating(static_cast<const float*>(ws.gdn_ab.p), static_cast<const float*>(lw.gdn.A_log.p),
                   static_cast<const float*>(lw.gdn.dt_bias.p), static_cast<float*>(ws.gdn_g.p),
                   static_cast<float*>(ws.gdn_beta.p), cfg.gdn_v_heads, T, aux->stream);
      } else {
        linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.gdn.ab.view, ws.gdn_ab.p,
                       true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
        if (ws.lora != nullptr) {
          ws.lora->apply_gdn_ab(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                static_cast<float*>(ws.gdn_ab.p), cfg.gdn_v_heads, false, stream);
        }
        gdn_gating(static_cast<const float*>(ws.gdn_ab.p), static_cast<const float*>(lw.gdn.A_log.p),
                   static_cast<const float*>(lw.gdn.dt_bias.p), static_cast<float*>(ws.gdn_g.p),
                   static_cast<float*>(ws.gdn_beta.p), cfg.gdn_v_heads, T, stream);
      }
      gdn_conv_silu(static_cast<const __nv_bfloat16*>(ws.gdn_qkvz.p), cfg.gdn_qkvz_rows(),
                    static_cast<const float*>(lw.gdn.conv_w.p),
                    static_cast<__nv_bfloat16*>(gst.conv.p),
                    static_cast<__nv_bfloat16*>(ws.gdn_conv_out.p), gdn_g, T, /*commit_state=*/true,
                    stream);
      if (overlap_prefill_ab) aux_join(aux, stream);
      gdn_prefill(static_cast<const __nv_bfloat16*>(ws.gdn_conv_out.p),
                  static_cast<const float*>(ws.gdn_g.p), static_cast<const float*>(ws.gdn_beta.p),
                  static_cast<float*>(gst.recurrent.p), static_cast<__nv_bfloat16*>(ws.gdn_core.p),
                  gdn_g, T, cfg.rms_eps, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    }
    gdn_out_norm(static_cast<const __nv_bfloat16*>(ws.gdn_core.p),
                 static_cast<const __nv_bfloat16*>(ws.gdn_qkvz.p) + cfg.gdn_conv_channels(),
                 cfg.gdn_qkvz_rows(), static_cast<const float*>(lw.gdn.norm_w.p),
                 static_cast<__nv_bfloat16*>(ws.gdn_normed.p), gdn_g, T, cfg.rms_eps, stream);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.gdn_normed.p), T, lw.gdn.out_proj.view,
                   ws.attn_y.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    if (ws.lora != nullptr) {
      ws.lora->apply_gdn_out(l, static_cast<const __nv_bfloat16*>(ws.gdn_normed.p), T,
                             static_cast<__nv_bfloat16*>(ws.attn_y.p), cfg.hidden, false, stream);
    }
  } else if (state.sidecar || state.slab) {
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.qkv.view, ws.qsa_qkv.p,
                   false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    if (ws.lora != nullptr) {
      ws.lora->apply_qsa_qkv(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                             static_cast<__nv_bfloat16*>(ws.qsa_qkv.p), cfg.qsa_q_proj_rows(),
                             cfg.qsa_kv_dim(), cfg.qsa_qkv_rows(), false, stream);
    }
    qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                     static_cast<const float*>(lw.qsa.q_norm.p),
                     static_cast<const float*>(lw.qsa.k_norm.p),
                     static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                     static_cast<__nv_bfloat16*>(ws.qsa_q.p),
                     static_cast<__nv_bfloat16*>(ws.qsa_k.p), stream, ws.active_mrope_pos,
                     ws.active_mrope_ld, static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
    if (cfg.has_qsa_indexer() && lw.qsa.idx_qk_proj.view.data != nullptr) {
      linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.idx_qk_proj.view,
                     ws.idx_qk.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
      if (ws.lora != nullptr) {
        ws.lora->apply_qsa_idx_qk(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                  static_cast<__nv_bfloat16*>(ws.idx_qk.p), cfg.indexer_rows(),
                                  false, stream);
      }
    }
  }
}

// Host-assisted Tiered Slab KV append + write-through + indexer + demand-paged residency check
// (runs between segmented CUDA graphs for T <= 8, taking ~19.6 us/layer on hot slab hits!).
void run_qsa_slab_handoff(const Weights& w, ModelState& state, ForwardWorkspace& ws, int l, int qi,
                          std::int32_t T, std::int32_t pos0_hint, const QsaGeom& qsa_g,
                          cudaStream_t stream) {
  const auto& cfg = w.cfg;
  const auto& lw = w.layers[static_cast<std::size_t>(l)];
  auto& qst = state.qsa[static_cast<std::size_t>(qi)];
  const bool need_wt = state.slab->prepare_seal_slots(qi, pos0_hint, T, stream);
  qsa_kv_append(qst.kv, static_cast<const __nv_bfloat16*>(ws.qsa_k.p),
                static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p) + cfg.qsa_q_proj_rows() +
                    cfg.qsa_kv_dim(),
                cfg.qsa_qkv_rows(), static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                stream);
  if (need_wt) {
    state.slab->write_through_sealed(qi, pos0_hint, T, stream);
  }
  const std::int32_t* sel_ptr = nullptr;
  const std::int32_t* cnt_ptr = nullptr;
  if (cfg.has_qsa_indexer() && lw.qsa.idx_qk_proj.view.data != nullptr) {
    qsa_indexer_prepare(static_cast<const __nv_bfloat16*>(ws.idx_qk.p),
                        static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                        static_cast<const float*>(lw.qsa.idx_q_norm.p),
                        static_cast<const float*>(lw.qsa.idx_k_norm.p), qsa_g,
                        static_cast<__nv_bfloat16*>(qst.idx_ring.p), qst.idx_block_keys_ptr,
                        static_cast<__nv_bfloat16*>(ws.idx_q.p), stream, state.idx_format,
                        ws.active_mrope_pos, ws.active_mrope_ld,
                        static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
    qsa_indexer_score_topk(static_cast<const __nv_bfloat16*>(ws.idx_q.p), qst.idx_block_keys_ptr,
                           static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                           ws.idx_scores.p, static_cast<std::int32_t*>(ws.idx_selected.p),
                           static_cast<std::int32_t*>(ws.idx_counts.p), stream, state.idx_opts);
    sel_ptr = static_cast<const std::int32_t*>(ws.idx_selected.p);
    cnt_ptr = static_cast<const std::int32_t*>(ws.idx_counts.p);
  }
  state.slab->ensure_selected_resident(qi, sel_ptr, cnt_ptr,
                                       static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                                       cfg.indexer_top_blocks(), cfg.indexer_block, stream);
}

// Pure GPU post-KV QSA attention + o_proj (100% CUDA-graph capturable!).
void run_qsa_post_kv(const Weights& w, ModelState& state, ForwardWorkspace& ws, int l, int qi,
                     std::int32_t T, const QsaGeom& qsa_g, cublasHandle_t cublas,
                     cudaStream_t stream, std::int32_t first_pos = -1) {
  const auto& cfg = w.cfg;
  const auto& lw = w.layers[static_cast<std::size_t>(l)];
  auto& qst = state.qsa[static_cast<std::size_t>(qi)];
  const bool has_idx = (cfg.has_qsa_indexer() && lw.qsa.idx_qk_proj.view.data != nullptr);
  const std::int32_t* sel_ptr = has_idx ? static_cast<const std::int32_t*>(ws.idx_selected.p) : nullptr;
  const std::int32_t* cnt_ptr = has_idx ? static_cast<const std::int32_t*>(ws.idx_counts.p) : nullptr;
  qsa_attention(qst.kv, static_cast<const __nv_bfloat16*>(ws.qsa_q.p),
                static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                static_cast<const std::int32_t*>(ws.positions_dev.p), sel_ptr, cnt_ptr, T, qsa_g,
                static_cast<__nv_bfloat16*>(ws.qsa_attn_out.p), stream, ws.qsa_attn_ws.p,
                ws.qsa_attn_ws.bytes, first_pos);
  linear_forward(static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), T, lw.qsa.o_proj.view,
                 ws.attn_y.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  if (ws.lora != nullptr) {
    ws.lora->apply_qsa_o(l, static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), T,
                         static_cast<__nv_bfloat16*>(ws.attn_y.p), cfg.hidden, false, stream);
  }
}

// FFN + optional neuron lens capture + loop routing tracker + 4-stage depth taps (CUDA-graph safe when capture_neurons==false).
void run_layer_ffn_and_taps(const Weights& w, ModelState& state, ForwardWorkspace& ws, int l,
                            int pass, bool is_final_visit, std::int32_t T, cublasHandle_t cublas,
                            cudaStream_t stream, const AuxStreamCtx* aux = nullptr) {
  const auto& cfg = w.cfg;
  const auto& lw = w.layers[static_cast<std::size_t>(l)];

  const float* steer_vec_l =
      is_final_visit
          ? static_cast<const float*>(ws.steer_vec_dev.p) +
                static_cast<std::int64_t>(l) * cfg.stream_hidden()
          : nullptr;
  const float* steer_scale_l =
      is_final_visit ? static_cast<const float*>(ws.steer_scale_dev.p) + l : nullptr;
  bool capture_this_neuron_layer = false;
  if (ws.capture_neurons && is_final_visit) {
    if (ws.capture_neuron_layer >= 0) {
      capture_this_neuron_layer = (l == ws.capture_neuron_layer);
    } else {
      for (int d = 0; d < ForwardWorkspace::kNumTaps; ++d) {
        if (ws.tap_layers[d] == l) {
          capture_this_neuron_layer = true;
          break;
        }
      }
    }
  }
  // Capture attention activations BEFORE run_ffn_layer so Phase 4 (FFN) can safely alias
  // Phase 2/3 (GDN/QSA) inside `ws.phase_arena`!
  ForwardWorkspace::NeuronLayerCapture cap;
  if (capture_this_neuron_layer) {
    cap.layer = l;
    cap.is_qsa = lw.is_qsa;
    cap.is_moe = lw.is_moe;
    cap.has_shared = lw.is_moe && lw.moe.has_shared;
    const std::int32_t attn_dim =
        lw.is_qsa ? (cfg.qsa_heads * cfg.qsa_head_dim) : cfg.gdn_val_dim();
    const void* attn_dev = lw.is_qsa ? ws.qsa_attn_out.p : ws.gdn_normed.p;
    if (attn_dim > 0 && attn_dev != nullptr) {
      cap.attn_act_bf16.resize(static_cast<std::size_t>(attn_dim));
      CUDA_CHECK(cudaMemcpyAsync(
          cap.attn_act_bf16.data(),
          static_cast<const __nv_bfloat16*>(attn_dev) + static_cast<std::int64_t>(T - 1) * attn_dim,
          static_cast<std::size_t>(attn_dim) * 2, cudaMemcpyDeviceToHost, stream));
    }
  }

  run_ffn_layer(cfg, lw, static_cast<float*>(ws.X.p), T, ws, cublas, stream, ws.attn_y.p,
                /*deferred_attn_f32=*/false, steer_vec_l, steer_scale_l, capture_this_neuron_layer,
                aux, l);

  // CUDA-graph-capturable per-token orthogonal directional ablation (negative Xenobrane sculpt
  // pins): instant GPU no-op when ablate_layer_mask_dev[l] == 0.
  if (is_final_visit && ws.has_ablation_active && ws.ablate_layer_mask_dev.p != nullptr) {
    gr_ablate_dirs(static_cast<float*>(ws.X.p),
                   static_cast<const float*>(ws.ablate_vecs_dev.p),
                   static_cast<const float*>(ws.ablate_betas_dev.p),
                   static_cast<const std::uint32_t*>(ws.ablate_smasks_dev.p),
                   static_cast<const std::uint32_t*>(ws.ablate_layer_mask_dev.p) + l,
                   T, cfg.hidden, cfg.streams, ForwardWorkspace::kMaxAblate, stream);
  }

  // CUDA-graph-capturable state-dependent Control-Brane dynamical operator in Plato's Key space.
  if (is_final_visit && !ws.cb_layers.empty() && ws.cb_global_scale_dev.p != nullptr) {
    for (const auto& cb : ws.cb_layers) {
      if (cb.layer == l) {
        gr_apply_control_brane(static_cast<float*>(ws.X.p), T, cfg.hidden, cfg.streams, cb.rank,
                               cb.nonlinear, static_cast<const float*>(cb.mu.p),
                               static_cast<const float*>(cb.A.p),
                               static_cast<const float*>(cb.c.p),
                               static_cast<const float*>(cb.B_T.p),
                               static_cast<const float*>(cb.bias.p),
                               static_cast<const float*>(cb.gate_w.p), cb.gate_b,
                               static_cast<const float*>(ws.cb_global_scale_dev.p),
                               cb.layer_scale, cb.max_rms_ratio, stream);
      }
    }
  }

  // Optional Patchscopes / SelfIE / Swap / Thought-Chain residual patch hook
  // (ws.active_patch.d_unit_vec is always nullptr during normal decode / CUDA graph capture).
  const std::int32_t patch_end =
      (ws.active_patch.block_end >= ws.active_patch.block_idx) ? ws.active_patch.block_end
                                                               : ws.active_patch.block_idx;
  if (is_final_visit && ws.active_patch.d_unit_vec != nullptr &&
      l >= ws.active_patch.block_idx && l <= patch_end &&
      ws.active_patch.tok_slot >= 0 && ws.active_patch.tok_slot < T) {
    if (ws.active_patch.directional_ablate) {
      gr_patch_ablate_slot(static_cast<float*>(ws.X.p), ws.active_patch.d_unit_vec,
                           ws.active_patch.tok_slot, T, cfg.hidden, cfg.streams,
                           ws.active_patch.scale, stream);
    } else if (ws.active_patch.additive) {
      gr_patch_additive(static_cast<float*>(ws.X.p), ws.active_patch.d_unit_vec,
                        ws.active_patch.tok_slot, T, cfg.hidden, cfg.streams,
                        ws.active_patch.scale, stream);
    } else {
      gr_patch_rms_matched(static_cast<float*>(ws.X.p), ws.active_patch.d_unit_vec,
                           ws.active_patch.tok_slot, T, cfg.hidden, cfg.streams,
                           ws.active_patch.scale, ws.active_patch.blend, stream);
    }
  }

  if (capture_this_neuron_layer) {
    if (lw.is_moe) {
      cap.moe_idx.resize(static_cast<std::size_t>(cfg.top_k));
      cap.moe_wts.resize(static_cast<std::size_t>(cfg.top_k));
      cap.moe_act_bf16.resize(static_cast<std::size_t>(cfg.top_k) * cfg.moe_inter);
      CUDA_CHECK(cudaMemcpyAsync(
          cap.moe_idx.data(),
          static_cast<const std::int32_t*>(ws.moe_idx.p) + static_cast<std::int64_t>(T - 1) * cfg.top_k,
          static_cast<std::size_t>(cfg.top_k) * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(
          cap.moe_wts.data(),
          static_cast<const float*>(ws.moe_wts.p) + static_cast<std::int64_t>(T - 1) * cfg.top_k,
          static_cast<std::size_t>(cfg.top_k) * 4, cudaMemcpyDeviceToHost, stream));
      const std::int32_t moe_act_row =
          (T > 8 && ws.dequant_ws.p != nullptr && ws.dequant_ws.bytes >= (16ull << 20)) ? 0
                                                                                        : (T - 1);
      CUDA_CHECK(cudaMemcpyAsync(
          cap.moe_act_bf16.data(),
          static_cast<const __nv_bfloat16*>(ws.moe_act.p) +
              static_cast<std::int64_t>(moe_act_row) * cfg.top_k * cfg.moe_inter,
          cap.moe_act_bf16.size() * 2, cudaMemcpyDeviceToHost, stream));
      if (lw.moe.has_shared && cfg.shared_inter > 0) {
        cap.mlp_act_bf16.resize(static_cast<std::size_t>(cfg.shared_inter));
        CUDA_CHECK(cudaMemcpyAsync(
            cap.mlp_act_bf16.data(),
            static_cast<const __nv_bfloat16*>(ws.mlp_act.p) +
                static_cast<std::int64_t>(T - 1) * cfg.shared_inter,
            cap.mlp_act_bf16.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            &cap.shared_gate_logit, static_cast<const float*>(ws.shared_gate_l.p) + (T - 1),
            sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
    } else if (cfg.dense_inter > 0) {
      cap.mlp_act_bf16.resize(static_cast<std::size_t>(cfg.dense_inter));
      CUDA_CHECK(cudaMemcpyAsync(
          cap.mlp_act_bf16.data(),
          static_cast<const __nv_bfloat16*>(ws.mlp_act.p) +
              static_cast<std::int64_t>(T - 1) * cfg.dense_inter,
          cap.mlp_act_bf16.size() * 2, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ws.neuron_captures.push_back(std::move(cap));
  }

  if (cfg.has_moe() && state.loop_passes > 1 && l >= state.loop_start && l <= state.loop_end &&
      (pass == 0 || pass == 1) && ws.loop_moe_idx_p0.p != nullptr) {
    std::int32_t* dst =
        static_cast<std::int32_t*>(pass == 0 ? ws.loop_moe_idx_p0.p : ws.loop_moe_idx_p1.p) +
        static_cast<std::int64_t>(l) * cfg.top_k;
    const std::int32_t* src = static_cast<const std::int32_t*>(ws.moe_idx.p) +
                              static_cast<std::int64_t>(T - 1) * cfg.top_k;
    CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<std::size_t>(cfg.top_k) * 4,
                               cudaMemcpyDeviceToDevice, stream));
  }

  if (!is_final_visit) return;

  for (int d = 0; d < ForwardWorkspace::kNumTaps; ++d) {
    if (ws.tap_layers[d] == l) {
      gr_capture_tap(static_cast<const float*>(ws.X.p), T, cfg.hidden, cfg.streams,
                     static_cast<__nv_bfloat16*>(ws.taps_bf16.p) +
                         static_cast<std::int64_t>(d) * cfg.hidden,
                     static_cast<float*>(ws.tap_stream_rms.p) +
                         static_cast<std::int64_t>(d) * cfg.streams,
                     stream);
      if (ws.capture_lens_X) {
        const float* src_x = static_cast<const float*>(ws.X.p) +
                             static_cast<std::int64_t>(T - 1) * cfg.stream_hidden();
        float* dst_x = static_cast<float*>(ws.tap_X_f32.p) +
                       static_cast<std::int64_t>(d) * cfg.stream_hidden();
        CUDA_CHECK(cudaMemcpyAsync(dst_x, src_x, static_cast<std::size_t>(cfg.stream_hidden()) * 4,
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
  }
  if (ws.capture_xeno_all && ws.xeno_taps_bf16.p != nullptr) {
    gr_capture_tap(static_cast<const float*>(ws.X.p), T, cfg.hidden, cfg.streams,
                   static_cast<__nv_bfloat16*>(ws.xeno_taps_bf16.p) +
                       static_cast<std::int64_t>(l) * cfg.hidden,
                   nullptr, stream);
  }
  if (ws.extract_layer == l) {
    gr_capture_tap(static_cast<const float*>(ws.X.p), T, cfg.hidden, cfg.streams,
                   static_cast<__nv_bfloat16*>(ws.extract_buf.p), nullptr, stream);
  }
  if (ws.capture_all_layers) {
    const float* src_x = static_cast<const float*>(ws.X.p) +
                         static_cast<std::int64_t>(T - 1) * cfg.stream_hidden();
    float* dst_x = static_cast<float*>(ws.all_layers_X.p) +
                   static_cast<std::int64_t>(l) * cfg.stream_hidden();
    CUDA_CHECK(cudaMemcpyAsync(dst_x, src_x, static_cast<std::size_t>(cfg.stream_hidden()) * 4,
                               cudaMemcpyDeviceToDevice, stream));
  }
  if (ws.traj_layer_mix_dev != nullptr && ws.traj_stride_T >= T) {
    __nv_bfloat16* dst_mix = ws.traj_layer_mix_dev +
                             static_cast<std::int64_t>(l) * ws.traj_stride_T * cfg.hidden;
    gr_capture_all_tokens_mix(static_cast<const float*>(ws.X.p), T, cfg.hidden, cfg.streams,
                              dst_mix, stream);
  }
}

bool can_overlap_dflash_proj(const Weights& w, const ForwardWorkspace& ws, std::int32_t T,
                             const AuxStreamCtx* aux) noexcept {
  if (!w.dflash.loaded || ws.dflash_feat.p == nullptr || ws.dflash_ctx_kv_all.p == nullptr) {
    return false;
  }
  if (aux == nullptr || !aux->valid() || ws.aux_dequant_ws.p == nullptr) return false;
  // BF16 needs 0 workspace; FP8_ROW needs 0 workspace for T < 256 (decode / A16 MMA!).
  auto ok_fmt = [&](WeightFormat fmt) {
    return fmt == WeightFormat::BF16 || (fmt == WeightFormat::FP8_ROW && T < 256);
  };
  if (!ok_fmt(w.dflash.fc.view.format)) return false;
  for (const auto& dl : w.dflash.layers) {
    if (!ok_fmt(dl.kv_proj_view.format)) return false;
  }
  return true;
}

// Projects captured DFlash2 target taps (`ws.dflash_feat`) into `ws.dflash_ctx_kv_all`
// (`[num_layers, T_mat, 512]` BF16) without touching the sliding-window rings, so it can safely
// overlap on `aux_stream` behind `final_mixer + lm_head` even for speculative verify batches!
void dflash_project_context(const Weights& w, ForwardWorkspace& ws, std::int32_t T_captured,
                            cublasHandle_t cublas, void* deq_ws, std::size_t deq_bytes,
                            cudaStream_t stream) {
  if (!w.dflash.loaded || ws.dflash_feat.p == nullptr || ws.dflash_ctx_kv_all.p == nullptr) return;
  const auto& df = w.dflash;
  const std::int32_t T_mat = std::min(T_captured, ws.dflash_max_ctx_rows);
  if (T_mat <= 0) return;

  linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_feat.p), T_mat, df.fc.view,
                 ws.dflash_ctx.p, false, cublas, deq_ws, deq_bytes, stream);
  dflash_rmsnorm_bf16(static_cast<const __nv_bfloat16*>(ws.dflash_ctx.p),
                      static_cast<const __nv_bfloat16*>(df.hidden_norm.p), T_mat, df.rms_norm_eps,
                      static_cast<__nv_bfloat16*>(ws.dflash_ctx.p), stream);
  const std::size_t layer_elems = static_cast<std::size_t>(T_mat) * (2 * kDflashKvDim);
  auto* kv_all = static_cast<__nv_bfloat16*>(ws.dflash_ctx_kv_all.p);
  for (int l = 0; l < df.num_layers; ++l) {
    const auto& dl = df.layers[static_cast<std::size_t>(l)];
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_ctx.p), T_mat, dl.kv_proj_view,
                   kv_all + static_cast<std::size_t>(l) * layer_elems, false, cublas, deq_ws,
                   deq_bytes, stream);
  }
}

void run_forward_tail(const Weights& w, ForwardWorkspace& ws, std::int32_t T,
                      bool all_token_logits, cublasHandle_t cublas, cudaStream_t stream,
                      const AuxStreamCtx* aux = nullptr) {
  const auto& cfg = w.cfg;
  const bool overlap_df = can_overlap_dflash_proj(w, ws, T, aux);
  if (overlap_df) {
    aux_fork(aux, stream);
    dflash_project_context(w, ws, T, aux->cublas, ws.aux_dequant_ws.p, ws.aux_dequant_ws.bytes,
                           aux->stream);
  }

  const float* last_X = static_cast<const float*>(ws.X.p) +
                        static_cast<std::int64_t>(T - 1) * cfg.stream_hidden();
  CUDA_CHECK(cudaMemcpyAsync(ws.X_last_save.p, last_X,
                             static_cast<std::size_t>(cfg.stream_hidden()) * 4,
                             cudaMemcpyDeviceToDevice, stream));

  const bool dmtp_final_tap =
      (w.dmtp.loaded && w.dmtp.captures_final_tap(cfg.layers) && ws.dflash_feat.p != nullptr);
  if (all_token_logits && T > 1 && T <= 8) {
    run_gr_read(cfg, w.final_mixer, static_cast<const float*>(ws.X.p), T, false, ws, cublas, stream);
    if (dmtp_final_tap) {
      const std::int32_t nt = static_cast<std::int32_t>(w.dmtp.target_layer_ids.size());
      dmtp_capture_tap(static_cast<const __nv_bfloat16*>(ws.mix.p), T, 0, nt - 1, nt, cfg.hidden,
                       static_cast<__nv_bfloat16*>(ws.dflash_feat.p), stream);
    }
    run_lm_head(w, ws, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                static_cast<float*>(ws.logits.p), cublas, stream);
    if (ws.has_lex_active) {
      apply_logit_bias_f32(static_cast<float*>(ws.logits.p), T, cfg.vocab,
                           static_cast<const std::int32_t*>(ws.lex_ids_dev.p),
                           static_cast<const float*>(ws.lex_biases_dev.p),
                           static_cast<const std::int32_t*>(ws.lex_count_dev.p),
                           ForwardWorkspace::kMaxLexRules, stream);
    }
  } else if (dmtp_final_tap) {
    // DMTP tap 4 is the final-mixer output of ALL `T` tokens; lm_head still only runs on row T-1!
    run_gr_read(cfg, w.final_mixer, static_cast<const float*>(ws.X.p), T, false, ws, cublas, stream);
    const std::int32_t nt = static_cast<std::int32_t>(w.dmtp.target_layer_ids.size());
    dmtp_capture_tap(static_cast<const __nv_bfloat16*>(ws.mix.p), T, 0, nt - 1, nt, cfg.hidden,
                     static_cast<__nv_bfloat16*>(ws.dflash_feat.p), stream);
    const auto* last_mix =
        static_cast<const __nv_bfloat16*>(ws.mix.p) + static_cast<std::int64_t>(T - 1) * cfg.hidden;
    run_lm_head(w, ws, last_mix, 1, static_cast<float*>(ws.logits.p), cublas, stream);
    if (ws.has_lex_active) {
      apply_logit_bias_f32(static_cast<float*>(ws.logits.p), 1, cfg.vocab,
                           static_cast<const std::int32_t*>(ws.lex_ids_dev.p),
                           static_cast<const float*>(ws.lex_biases_dev.p),
                           static_cast<const std::int32_t*>(ws.lex_count_dev.p),
                           ForwardWorkspace::kMaxLexRules, stream);
    }
  } else {
    run_gr_read(cfg, w.final_mixer, last_X, 1, false, ws, cublas, stream);
    run_lm_head(w, ws, static_cast<const __nv_bfloat16*>(ws.mix.p), 1,
                static_cast<float*>(ws.logits.p), cublas, stream);
    if (ws.has_lex_active) {
      apply_logit_bias_f32(static_cast<float*>(ws.logits.p), 1, cfg.vocab,
                           static_cast<const std::int32_t*>(ws.lex_ids_dev.p),
                           static_cast<const float*>(ws.lex_biases_dev.p),
                           static_cast<const std::int32_t*>(ws.lex_count_dev.p),
                           ForwardWorkspace::kMaxLexRules, stream);
    }
  }

  if (overlap_df) {
    aux_join(aux, stream);
  }
}

// Materializes DFlash2 context KV ring for `T_commit` committed rows starting at `pos0_host`.
// When `already_projected` is true, skips the heavy `fc + 5x kv_proj` GEMMs (already overlapped on
// `aux_stream` in `run_forward_tail` for `T_captured` rows) and runs ONLY the single-launch
// 5-layer ring write for the `T_commit` committed rows — zero ring clobber on rejected spec slots!
void dflash_materialize_context(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                                std::int32_t T_commit, std::int32_t pos0_host,
                                cublasHandle_t cublas, cudaStream_t stream,
                                bool already_projected = false, std::int32_t T_captured = -1) {
  if (!w.dflash.loaded || ws.dflash_feat.p == nullptr || ws.dflash_ctx_kv_all.p == nullptr) return;
  const auto& df = w.dflash;
  if (T_captured <= 0) T_captured = T_commit;
  const std::int32_t stride_rows = std::min(T_captured, ws.dflash_max_ctx_rows);
  const std::int32_t T_mat = std::min(T_commit, stride_rows);
  if (T_mat <= 0) return;

  if (!already_projected) {
    dflash_project_context(w, ws, T_commit, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  }
  const std::int32_t eff_stride = already_projected ? stride_rows : T_mat;
  const std::int32_t pos_start = pos0_host + (T_commit - T_mat);

  if (df.num_layers == kDflashLayers) {
    DFlashKvWriteAllTargets targets{};
    for (int l = 0; l < kDflashLayers; ++l) {
      targets.k_norm_w[l] =
          static_cast<const __nv_bfloat16*>(df.layers[static_cast<std::size_t>(l)].k_norm.p);
      targets.k_ring[l] = static_cast<__nv_bfloat16*>(state.dflash_k_ring[l].p);
      targets.v_ring[l] = static_cast<__nv_bfloat16*>(state.dflash_v_ring[l].p);
    }
    dflash_context_kv_write_all(static_cast<const __nv_bfloat16*>(ws.dflash_ctx_kv_all.p), targets,
                                T_mat, eff_stride, pos_start, kDflashRingCapacity, df.rms_norm_eps,
                                stream);
  } else {
    const std::size_t layer_elems = static_cast<std::size_t>(eff_stride) * (2 * kDflashKvDim);
    const auto* kv_all = static_cast<const __nv_bfloat16*>(ws.dflash_ctx_kv_all.p);
    for (int l = 0; l < df.num_layers; ++l) {
      const auto& dl = df.layers[static_cast<std::size_t>(l)];
      dflash_context_kv_write(kv_all + static_cast<std::size_t>(l) * layer_elems,
                              static_cast<const __nv_bfloat16*>(dl.k_norm.p), T_mat, pos_start,
                              kDflashRingCapacity, df.rms_norm_eps,
                              static_cast<__nv_bfloat16*>(state.dflash_k_ring[l].p),
                              static_cast<__nv_bfloat16*>(state.dflash_v_ring[l].p), stream);
    }
  }
}

// Pure GPU body of DFlash2 7-draft parallel block-diffusion step (100% CUDA-graph capturable!).
void dflash_draft_block_body(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                             bool use_draft_head, cublasHandle_t cublas, cudaStream_t stream) {
  const auto& df = w.dflash;
  constexpr std::int32_t B = kDflashBlockSize;   // 8
  constexpr std::int32_t S = kDflashDraftSlots;  // 7

  dflash_embed_block(w.embed_dev_ptr, static_cast<const std::int32_t*>(ws.dflash_anchor_dev.p),
                     df.mask_token_id,
                     static_cast<const __nv_bfloat16*>(df.layers[0].input_layernorm.p), B,
                     df.rms_norm_eps, static_cast<__nv_bfloat16*>(ws.dflash_x.p),
                     static_cast<__nv_bfloat16*>(ws.dflash_n.p), stream);

  for (int l = 0; l < df.num_layers; ++l) {
    const auto& dl = df.layers[static_cast<std::size_t>(l)];
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), B, dl.attn_conv_proj.view,
                   ws.dflash_conv_proj.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                   stream);
    dflash_conv_prepare(static_cast<const __nv_bfloat16*>(ws.dflash_n.p),
                        static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                        static_cast<const __nv_bfloat16*>(dl.attn_conv_base.p), B,
                        static_cast<__nv_bfloat16*>(ws.dflash_conv_in.p), stream);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_conv_in.p), B, dl.qkv_proj.view,
                   ws.dflash_qkv.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dflash_qk_norm_rope(static_cast<const __nv_bfloat16*>(ws.dflash_qkv.p),
                        static_cast<const __nv_bfloat16*>(dl.q_norm.p),
                        static_cast<const __nv_bfloat16*>(dl.k_norm.p),
                        static_cast<const std::int32_t*>(ws.dflash_frontier_dev.p), B,
                        df.rms_norm_eps, static_cast<__nv_bfloat16*>(ws.dflash_q.p),
                        static_cast<__nv_bfloat16*>(ws.dflash_k.p),
                        static_cast<__nv_bfloat16*>(ws.dflash_v.p), stream);
    dflash_swa_attention(static_cast<const __nv_bfloat16*>(ws.dflash_q.p),
                         static_cast<const __nv_bfloat16*>(ws.dflash_k.p),
                         static_cast<const __nv_bfloat16*>(ws.dflash_v.p),
                         static_cast<const __nv_bfloat16*>(state.dflash_k_ring[l].p),
                         static_cast<const __nv_bfloat16*>(state.dflash_v_ring[l].p),
                         static_cast<const std::int32_t*>(ws.dflash_frontier_dev.p), B,
                         df.sliding_window, kDflashRingCapacity, df.is_causal,
                         static_cast<__nv_bfloat16*>(ws.dflash_attn_out.p),
                         static_cast<float*>(ws.dflash_attn_ws.p), stream);
    if (dl.has_nvfp4()) {
      dflash_linear_nvfp4_b8(static_cast<const __nv_bfloat16*>(ws.dflash_attn_out.p),
                             dl.o_nvfp4.codes, dl.o_nvfp4.scales, dl.o_nvfp4.row_scale2,
                             dl.o_nvfp4.n, static_cast<__nv_bfloat16*>(ws.dflash_sub_out.p),
                             stream);
    } else {
      linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_attn_out.p), B, dl.o_proj.view,
                     ws.dflash_sub_out.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                     stream);
    }
    dflash_conv_finish_add_rmsnorm(static_cast<const __nv_bfloat16*>(ws.dflash_sub_out.p),
                                   static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                                   static_cast<const __nv_bfloat16*>(dl.attn_conv_base.p),
                                   static_cast<__nv_bfloat16*>(ws.dflash_x.p),
                                   static_cast<const __nv_bfloat16*>(dl.post_attention_layernorm.p),
                                   B, 0, df.rms_norm_eps,
                                   static_cast<__nv_bfloat16*>(ws.dflash_n.p), stream);

    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), B, dl.mlp_conv_proj.view,
                   ws.dflash_conv_proj.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                   stream);
    dflash_conv_prepare(static_cast<const __nv_bfloat16*>(ws.dflash_n.p),
                        static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                        static_cast<const __nv_bfloat16*>(dl.mlp_conv_base.p), B,
                        static_cast<__nv_bfloat16*>(ws.dflash_conv_in.p), stream);
    if (dl.has_nvfp4()) {
      dflash_mlp_nvfp4(static_cast<const __nv_bfloat16*>(ws.dflash_conv_in.p),
                       dl.gate_up_nvfp4.codes, dl.gate_up_nvfp4.scales, dl.gate_up_nvfp4.row_scale2,
                       dl.down_nvfp4.codes, dl.down_nvfp4.scales, dl.down_nvfp4.row_scale2,
                       df.inter, static_cast<__nv_bfloat16*>(ws.dflash_mlp_act.p),
                       static_cast<__nv_bfloat16*>(ws.dflash_sub_out.p), stream);
    } else {
      linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_conv_in.p), B,
                     dl.gate_up_proj.view, ws.dflash_mlp_gate_up.p, false, cublas, ws.dequant_ws.p,
                     ws.dequant_ws.bytes, stream);
      swiglu_packed(static_cast<const __nv_bfloat16*>(ws.dflash_mlp_gate_up.p), B, df.inter,
                    static_cast<__nv_bfloat16*>(ws.dflash_mlp_act.p), stream);
      linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_mlp_act.p), B, dl.down_proj.view,
                     ws.dflash_sub_out.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                     stream);
    }
    const bool last_l = (l + 1 == df.num_layers);
    const __nv_bfloat16* next_norm = static_cast<const __nv_bfloat16*>(
        last_l ? df.norm.p : df.layers[static_cast<std::size_t>(l + 1)].input_layernorm.p);
    dflash_conv_finish_add_rmsnorm(static_cast<const __nv_bfloat16*>(ws.dflash_sub_out.p),
                                   static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                                   static_cast<const __nv_bfloat16*>(dl.mlp_conv_base.p),
                                   static_cast<__nv_bfloat16*>(ws.dflash_x.p), next_norm, B,
                                   last_l ? 1 : 0, df.rms_norm_eps,
                                   static_cast<__nv_bfloat16*>(ws.dflash_n.p), stream);
  }

  // Selector hidden projection [7, 256] + L2-resident 32K draft head (+ 512-tok supplement) or full lm_head.
  linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), S, df.selector_hidden.view,
                 ws.dflash_g.p, /*out_f32=*/true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                 stream);
  if (use_draft_head && w.draft_head_view.data != nullptr) {
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), S, w.draft_head_view,
                   ws.logits.p, /*out_f32=*/true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                   stream);
    if (w.has_bitplane_lmhead()) {
      bitplane_lmhead_score_supplement(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), S,
                                       w.lm_head_bp,
                                       static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                                       static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                                       static_cast<float*>(ws.dflash_supp_logits.p), stream);
    } else if (w.lm_head.view.format == WeightFormat::FP8_ROW) {
      dflash_score_supplement_fp8(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), S,
                                  static_cast<const std::uint8_t*>(w.lm_head.view.data),
                                  static_cast<const float*>(w.lm_head.view.scales),
                                  static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                                  static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                                  static_cast<float*>(ws.dflash_supp_logits.p), stream);
    } else {
      dflash_score_supplement_bf16(static_cast<const __nv_bfloat16*>(ws.dflash_n.p), S,
                                   static_cast<const __nv_bfloat16*>(w.lm_head.view.data),
                                   static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                                   static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                                   static_cast<float*>(ws.dflash_supp_logits.p), stream);
    }
    dflash_topk16(static_cast<const float*>(ws.logits.p), S, w.draft_head_view.n,
                  static_cast<unsigned long long*>(ws.dflash_topk_ws.p),
                  static_cast<float*>(ws.dflash_topk_vals.p),
                  static_cast<std::int32_t*>(ws.dflash_topk_ids.p), stream,
                  static_cast<const float*>(ws.dflash_supp_logits.p),
                  static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                  static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                  static_cast<const std::int32_t*>(w.draft_vocab_ids_dev.p));
  } else {
    run_lm_head(w, ws, static_cast<const __nv_bfloat16*>(ws.dflash_n.p), S,
                static_cast<float*>(ws.logits.p), cublas, stream);
    dflash_topk16(static_cast<const float*>(ws.logits.p), S, w.cfg.vocab,
                  static_cast<unsigned long long*>(ws.dflash_topk_ws.p),
                  static_cast<float*>(ws.dflash_topk_vals.p),
                  static_cast<std::int32_t*>(ws.dflash_topk_ids.p), stream);
  }
  dflash_select_candidates_greedy(static_cast<const float*>(ws.dflash_topk_vals.p),
                                  static_cast<const std::int32_t*>(ws.dflash_topk_ids.p),
                                  static_cast<const float*>(ws.dflash_g.p),
                                  df.pred_codebook_ptr, df.succ_codebook_ptr,
                                  static_cast<const std::int32_t*>(ws.dflash_anchor_dev.p), S,
                                  static_cast<std::int32_t*>(ws.dflash_drafts_out.p), stream,
                                  static_cast<float*>(ws.dflash_conf_out.p));
}

// Pure GPU native MTP single-token hidden step (100% CUDA-graph capturable!):
// reads token id from `ws.tokens_dev[0]` and position from `ws.positions_dev[0]`,
// writes `h_mtp` BF16 [1, H] into `ws.mix` and updated stream state into `ws.mtp_X`.
void mtp_layer_forward_single(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                              const float* prev_X_dev, cublasHandle_t cublas, cudaStream_t stream) {
  const auto& cfg = w.cfg;
  const auto& mtp = w.mtp;

  embed_gather(w.embed_dev_ptr, static_cast<const std::int32_t*>(ws.tokens_dev.p), 1, cfg.hidden,
               1, cfg.vocab, static_cast<float*>(ws.mtp_X.p),
               static_cast<__nv_bfloat16*>(ws.mtp_emb.p), stream);

  rmsnorm(ws.mtp_emb.p, /*x_f32=*/false, static_cast<const float*>(mtp.pre_fc_norm_embedding.p), 1,
          cfg.hidden, cfg.rms_eps, static_cast<__nv_bfloat16*>(ws.mtp_enorm.p), stream);
  rmsnorm(prev_X_dev, /*x_f32=*/true, static_cast<const float*>(mtp.pre_fc_norm_hidden.p), 1,
          cfg.stream_hidden(), cfg.rms_eps, static_cast<__nv_bfloat16*>(ws.mtp_hnorm.p), stream);
  linear_forward(static_cast<const __nv_bfloat16*>(ws.mtp_enorm.p), 1, mtp.fc_embedding.view,
                 ws.mtp_eproj.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  linear_forward(static_cast<const __nv_bfloat16*>(ws.mtp_hnorm.p), cfg.streams, mtp.fc_hidden.view,
                 ws.mtp_hproj.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  mtp_merge_streams(static_cast<const __nv_bfloat16*>(ws.mtp_hproj.p),
                    static_cast<const __nv_bfloat16*>(ws.mtp_eproj.p), 1, cfg.hidden, cfg.streams,
                    static_cast<float*>(ws.mtp_X.p), stream);

  const auto& ml = mtp.layer;
  QsaGeom qg = make_qsa_geom(cfg, state.rope_scale, state.yarn_orig_ctx);
  qg.rope_theta = cfg.mtp_rope_theta;

  run_gr_read(cfg, ml.attn_gr, static_cast<const float*>(ws.mtp_X.p), 1, true, ws, cublas, stream);
  linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), 1, ml.qsa.qkv.view, ws.qsa_qkv.p,
                 false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  qsa_qk_norm_rope_kv_append(state.mtp_qsa.kv, static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                             static_cast<const float*>(ml.qsa.q_norm.p),
                             static_cast<const float*>(ml.qsa.k_norm.p),
                             static_cast<const std::int32_t*>(ws.positions_dev.p), 1, qg,
                             static_cast<__nv_bfloat16*>(ws.qsa_q.p),
                             static_cast<__nv_bfloat16*>(ws.qsa_k.p), stream, nullptr, 0,
                             static_cast<const std::int32_t*>(ws.rope_delta_dev.p));

  const std::int32_t* sel_p = nullptr;
  const std::int32_t* cnt_p = nullptr;
  if (cfg.has_qsa_indexer() && ml.qsa.idx_qk_proj.view.data != nullptr) {
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), 1, ml.qsa.idx_qk_proj.view,
                   ws.idx_qk.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    qsa_indexer_prepare(static_cast<const __nv_bfloat16*>(ws.idx_qk.p),
                        static_cast<const std::int32_t*>(ws.positions_dev.p), 1,
                        static_cast<const float*>(ml.qsa.idx_q_norm.p),
                        static_cast<const float*>(ml.qsa.idx_k_norm.p), qg,
                        static_cast<__nv_bfloat16*>(state.mtp_qsa.idx_ring.p),
                        state.mtp_qsa.idx_block_keys_ptr,
                        static_cast<__nv_bfloat16*>(ws.idx_q.p), stream, state.idx_format,
                        nullptr, 0, static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
    qsa_indexer_score_topk(static_cast<const __nv_bfloat16*>(ws.idx_q.p),
                           state.mtp_qsa.idx_block_keys_ptr,
                           static_cast<const std::int32_t*>(ws.positions_dev.p), 1, qg,
                           ws.idx_scores.p, static_cast<std::int32_t*>(ws.idx_selected.p),
                           static_cast<std::int32_t*>(ws.idx_counts.p), stream, state.idx_opts);
    sel_p = static_cast<const std::int32_t*>(ws.idx_selected.p);
    cnt_p = static_cast<const std::int32_t*>(ws.idx_counts.p);
  }
  qsa_attention(state.mtp_qsa.kv, static_cast<const __nv_bfloat16*>(ws.qsa_q.p),
                static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                static_cast<const std::int32_t*>(ws.positions_dev.p), sel_p, cnt_p, 1, qg,
                static_cast<__nv_bfloat16*>(ws.qsa_attn_out.p), stream, ws.qsa_attn_ws.p,
                ws.qsa_attn_ws.bytes, -1);
  linear_forward(static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), 1, ml.qsa.o_proj.view,
                 ws.attn_y.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  gr_write(static_cast<float*>(ws.mtp_X.p),
           cfg.has_gr() ? static_cast<const float*>(ws.gr_inj.p) : nullptr, ws.attn_y.p, false, 1,
           cfg.hidden, cfg.streams, stream);

  run_ffn_layer(cfg, ml, static_cast<float*>(ws.mtp_X.p), 1, ws, cublas, stream);
  run_gr_read(cfg, mtp.mixer, static_cast<const float*>(ws.mtp_X.p), 1, false, ws, cublas, stream);
}

// Materializes DMTP context KV caches (layers 0..3 SWA-2048 BF16 rings + layer 4 full-context
// BF16 or E4M3 FP8) for `T_commit` committed rows starting at `pos0_host`.
void dmtp_materialize_context(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                              std::int32_t T_commit, std::int32_t pos0_host, cublasHandle_t cublas,
                              cudaStream_t stream, bool skip_swa = false) {
  if (!w.dmtp.loaded || ws.dflash_feat.p == nullptr || T_commit <= 0) return;
  const auto& dm = w.dmtp;
  state.ensure_capacity(pos0_host + T_commit);
  linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_feat.p), T_commit, dm.fc.view,
                 ws.dflash_ctx.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
  rmsnorm(ws.dflash_ctx.p, /*x_f32=*/false, static_cast<const float*>(dm.hidden_norm.p), T_commit,
          dm.hidden, dm.rms_eps, static_cast<__nv_bfloat16*>(ws.dmtp_ctx_n.p), stream);
  for (int l = 0; l < dm.num_layers; ++l) {
    const bool ring = (l + 1 < dm.num_layers);
    if (ring && skip_swa) continue;
    const std::int32_t row0 = ring ? std::max<std::int32_t>(0, T_commit - kDmtpRing) : 0;
    const auto* src = static_cast<const __nv_bfloat16*>(ws.dmtp_ctx_n.p) +
                      static_cast<std::size_t>(row0) * static_cast<std::size_t>(dm.hidden);
    linear_forward(src, T_commit - row0, dm.layers[static_cast<std::size_t>(l)].kv_view,
                   ws.dmtp_ctx_kv.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dmtp_ctx_kv_write(static_cast<const __nv_bfloat16*>(ws.dmtp_ctx_kv.p),
                      static_cast<const float*>(dm.layers[static_cast<std::size_t>(l)].k_norm.p),
                      /*pos0_dev=*/nullptr, /*valid_count_dev=*/nullptr, T_commit, row0, pos0_host,
                      ring ? (kDmtpRing - 1) : 0x7fffffff, state.dmtp_k(l), state.dmtp_v(l), stream,
                      ring ? nullptr : state.dmtp_full_scales_ptr);
  }
}

// Pure GPU body of native DMTP 7-draft proposer (100% CUDA-graph capturable!):
// native MTP proposes T1 + feeds the rank-256 prefix conditioner, then the 5-layer HC DFlash2
// block (4 SWA-2048 + 1 full-context FP8/BF16 layer) proposes slots 2..7 with `aux_stream` overlap!
void dmtp_draft_block_body(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                           bool use_draft_head, cublasHandle_t cublas, cudaStream_t stream,
                           const AuxStreamCtx* aux = nullptr) {
  const auto& cfg = w.cfg;
  const auto& dm = w.dmtp;
  constexpr std::int32_t B = kDmtpBlock;   // 8
  constexpr std::int32_t R = kDmtpScored;  // 6 (block rows 1..6 -> draft slots 1..6)

  // 1. Native MTP single step -> h_mtp in ws.dmtp_mtp_h [1, H].
  mtp_layer_forward_single(w, state, ws, static_cast<const float*>(ws.X_last_save.p), cublas,
                           stream);
  CUDA_CHECK(cudaMemcpyAsync(ws.dmtp_mtp_h.p, ws.mix.p,
                             static_cast<std::size_t>(dm.hidden) * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));

  const bool use_short =
      (use_draft_head && w.draft_head_view.data != nullptr && dm.hidden == kDflashHidden);
  const bool use_aux = (aux != nullptr && aux->valid());

  auto score_supplement = [&](const __nv_bfloat16* x, std::int32_t rows, cudaStream_t s) {
    if (w.has_bitplane_lmhead()) {
      bitplane_lmhead_score_supplement(x, rows, w.lm_head_bp,
                                       static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                                       static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                                       static_cast<float*>(ws.dflash_supp_logits.p), s);
    } else if (w.lm_head.view.format == WeightFormat::FP8_ROW) {
      dflash_score_supplement_fp8(x, rows, static_cast<const std::uint8_t*>(w.lm_head.view.data),
                                  static_cast<const float*>(w.lm_head.view.scales),
                                  static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                                  static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                                  static_cast<float*>(ws.dflash_supp_logits.p), s);
    } else {
      dflash_score_supplement_bf16(x, rows, static_cast<const __nv_bfloat16*>(w.lm_head.view.data),
                                   static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                                   static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                                   static_cast<float*>(ws.dflash_supp_logits.p), s);
    }
  };

  auto run_conditioner = [&](cublasHandle_t h_cb, cudaStream_t s) {
    rmsnorm(ws.dmtp_mtp_h.p, /*x_f32=*/false, static_cast<const float*>(dm.cond.norm.p), 1,
            dm.hidden, dm.rms_eps, static_cast<__nv_bfloat16*>(ws.dmtp_cond_n.p), s);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dmtp_cond_n.p), 1, dm.cond.down.view,
                   ws.dmtp_cond_r.p, false, h_cb, nullptr, 0, s);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dmtp_cond_r.p), 1, dm.cond.proj.view,
                   ws.dmtp_cond_delta.p, false, h_cb, nullptr, 0, s);
  };

  // 2. Propose T1 from h_mtp (overlapping rank-256 conditioner + supplement on aux_stream!).
  const auto* h_mtp = static_cast<const __nv_bfloat16*>(ws.dmtp_mtp_h.p);
  if (use_aux) {
    aux_fork(aux, stream);
    run_conditioner(aux->cublas, aux->stream);
    if (use_short) score_supplement(h_mtp, 1, aux->stream);
  }
  if (use_short) {
    linear_forward(h_mtp, 1, w.draft_head_view, ws.logits.p, /*out_f32=*/true, cublas,
                   ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    if (!use_aux) score_supplement(h_mtp, 1, stream);
    if (use_aux) aux_join(aux, stream);
    dflash_topk16(static_cast<const float*>(ws.logits.p), 1, w.draft_head_view.n,
                  static_cast<unsigned long long*>(ws.dflash_topk_ws.p),
                  static_cast<float*>(ws.dflash_topk_vals.p),
                  static_cast<std::int32_t*>(ws.dflash_topk_ids.p), stream,
                  static_cast<const float*>(ws.dflash_supp_logits.p),
                  static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                  static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                  static_cast<const std::int32_t*>(w.draft_vocab_ids_dev.p));
  } else {
    run_lm_head(w, ws, h_mtp, 1, static_cast<float*>(ws.logits.p), cublas, stream);
    dflash_topk16(static_cast<const float*>(ws.logits.p), 1, cfg.vocab,
                  static_cast<unsigned long long*>(ws.dflash_topk_ws.p),
                  static_cast<float*>(ws.dflash_topk_vals.p),
                  static_cast<std::int32_t*>(ws.dflash_topk_ids.p), stream);
    if (use_aux) aux_join(aux, stream);
  }
  if (!use_aux) run_conditioner(cublas, stream);
  dmtp_t1_select_greedy(static_cast<const float*>(ws.dflash_topk_vals.p),
                        static_cast<const std::int32_t*>(ws.dflash_topk_ids.p),
                        static_cast<std::int32_t*>(ws.dflash_drafts_out.p),
                        static_cast<float*>(ws.dflash_conf_out.p), stream);

  // 3. Embed 8-token DMTP block [anchor, T1 + cond_delta, mask+1 .. mask+6] into 4 FP32 streams.
  dmtp_embed_block(w.embed_dev_ptr, static_cast<const std::int32_t*>(ws.dflash_anchor_dev.p),
                   static_cast<const std::int32_t*>(ws.dflash_drafts_out.p),
                   static_cast<const __nv_bfloat16*>(ws.dmtp_cond_delta.p),
                   static_cast<float*>(ws.dmtp_S.p), stream, dm.hidden, cfg.streams,
                   dm.mask_token_id);

  // 4. 5-layer hyper-connection DFlash2 block (layers 0..3 SWA-2048, layer 4 full context!).
  for (int l = 0; l < dm.num_layers; ++l) {
    const auto& dl = dm.layers[static_cast<std::size_t>(l)];
    const bool full = (l + 1 == dm.num_layers);

    run_gr_read(cfg, dl.attn_hc, static_cast<const float*>(ws.dmtp_S.p), B, /*with_inject=*/true,
                ws, cublas, stream);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), B,
                   dl.attn_conv.kernel_projection.view, ws.dflash_conv_proj.p, false, cublas,
                   ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dmtp_conv_prepare(static_cast<const __nv_bfloat16*>(ws.mix.p),
                      static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                      static_cast<const __nv_bfloat16*>(dl.attn_conv.base_kernel.p), B,
                      static_cast<__nv_bfloat16*>(ws.dflash_conv_in.p), stream, dm.hidden);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_conv_in.p), B, dl.qkvg.view,
                   ws.dmtp_qkvg.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dmtp_qk_norm_rope(static_cast<const __nv_bfloat16*>(ws.dmtp_qkvg.p),
                      static_cast<const float*>(dl.q_norm.p),
                      static_cast<const float*>(dl.k_norm.p),
                      static_cast<const std::int32_t*>(ws.dflash_frontier_dev.p), B,
                      static_cast<__nv_bfloat16*>(ws.dmtp_q.p),
                      static_cast<__nv_bfloat16*>(ws.dmtp_k.p),
                      static_cast<__nv_bfloat16*>(ws.dmtp_v.p), stream);
    dmtp_attention(static_cast<const __nv_bfloat16*>(ws.dmtp_q.p),
                   static_cast<const __nv_bfloat16*>(ws.dmtp_k.p),
                   static_cast<const __nv_bfloat16*>(ws.dmtp_v.p), state.dmtp_k(l), state.dmtp_v(l),
                   static_cast<const std::int32_t*>(ws.dflash_frontier_dev.p), B,
                   full ? -1 : dm.sliding_window, full ? 0x7fffffff : (kDmtpRing - 1),
                   full ? kDmtpFullSplits : kDmtpSwaSplits,
                   static_cast<const __nv_bfloat16*>(ws.dmtp_qkvg.p),
                   static_cast<__nv_bfloat16*>(ws.dmtp_attn.p),
                   static_cast<float*>(ws.dmtp_attn_ws.p), stream,
                   full ? state.dmtp_full_scales_ptr : nullptr);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dmtp_attn.p), B, dl.o_proj.view,
                   ws.dflash_sub_out.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dmtp_conv_finish_combine(static_cast<const __nv_bfloat16*>(ws.dflash_sub_out.p),
                             static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                             static_cast<const __nv_bfloat16*>(dl.attn_conv.base_kernel.p),
                             static_cast<const float*>(ws.gr_inj.p), 0.0f, B,
                             static_cast<float*>(ws.dmtp_S.p), stream, dm.hidden, cfg.streams);

    run_gr_read(cfg, dl.mlp_hc, static_cast<const float*>(ws.dmtp_S.p), B, /*with_inject=*/true, ws,
                cublas, stream);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), B,
                   dl.mlp_conv.kernel_projection.view, ws.dflash_conv_proj.p, false, cublas,
                   ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dmtp_conv_prepare(static_cast<const __nv_bfloat16*>(ws.mix.p),
                      static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                      static_cast<const __nv_bfloat16*>(dl.mlp_conv.base_kernel.p), B,
                      static_cast<__nv_bfloat16*>(ws.dflash_conv_in.p), stream, dm.hidden);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dflash_conv_in.p), B, dl.gate_up.view,
                   ws.dmtp_gate_up.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    swiglu_packed(static_cast<const __nv_bfloat16*>(ws.dmtp_gate_up.p), B, dm.inter,
                  static_cast<__nv_bfloat16*>(ws.dmtp_mlp_h.p), stream);
    linear_forward(static_cast<const __nv_bfloat16*>(ws.dmtp_mlp_h.p), B, dl.down_proj.view,
                   ws.dflash_sub_out.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    dmtp_conv_finish_combine(static_cast<const __nv_bfloat16*>(ws.dflash_sub_out.p),
                             static_cast<const __nv_bfloat16*>(ws.dflash_conv_proj.p),
                             static_cast<const __nv_bfloat16*>(dl.mlp_conv.base_kernel.p),
                             static_cast<const float*>(ws.gr_inj.p), kDmtpMlpClip, B,
                             static_cast<float*>(ws.dmtp_S.p), stream, dm.hidden, cfg.streams);
  }

  // 5. Final HC mixer -> rows 1..6 propose draft slots 2..7 via selector walk starting from T1!
  run_gr_read(cfg, dm.hc_mixer, static_cast<const float*>(ws.dmtp_S.p), B, /*with_inject=*/false,
              ws, cublas, stream);
  const auto* rows = static_cast<const __nv_bfloat16*>(ws.mix.p) + dm.hidden;
  if (use_aux) {
    aux_fork(aux, stream);
    linear_forward(rows, R, dm.selector_hidden.view, ws.dflash_g.p, /*out_f32=*/true, aux->cublas,
                   nullptr, 0, aux->stream);
    if (use_short) score_supplement(rows, R, aux->stream);
  }
  if (use_short) {
    linear_forward(rows, R, w.draft_head_view, ws.logits.p, /*out_f32=*/true, cublas,
                   ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    if (!use_aux) score_supplement(rows, R, stream);
    if (use_aux) aux_join(aux, stream);
    dflash_topk16(static_cast<const float*>(ws.logits.p), R, w.draft_head_view.n,
                  static_cast<unsigned long long*>(ws.dflash_topk_ws.p),
                  static_cast<float*>(ws.dflash_topk_vals.p) + kDflashSelectorTopK,
                  static_cast<std::int32_t*>(ws.dflash_topk_ids.p) + kDflashSelectorTopK, stream,
                  static_cast<const float*>(ws.dflash_supp_logits.p),
                  static_cast<const std::int32_t*>(ws.dflash_supp_ids.p),
                  static_cast<const std::int32_t*>(ws.dflash_supp_count.p),
                  static_cast<const std::int32_t*>(w.draft_vocab_ids_dev.p));
  } else {
    run_lm_head(w, ws, rows, R, static_cast<float*>(ws.logits.p), cublas, stream);
    dflash_topk16(static_cast<const float*>(ws.logits.p), R, cfg.vocab,
                  static_cast<unsigned long long*>(ws.dflash_topk_ws.p),
                  static_cast<float*>(ws.dflash_topk_vals.p) + kDflashSelectorTopK,
                  static_cast<std::int32_t*>(ws.dflash_topk_ids.p) + kDflashSelectorTopK, stream);
    if (use_aux) aux_join(aux, stream);
  }
  if (!use_aux) {
    linear_forward(rows, R, dm.selector_hidden.view, ws.dflash_g.p, /*out_f32=*/true, cublas,
                   nullptr, 0, stream);
  }
  dflash_select_candidates_greedy(
      static_cast<const float*>(ws.dflash_topk_vals.p) + kDflashSelectorTopK,
      static_cast<const std::int32_t*>(ws.dflash_topk_ids.p) + kDflashSelectorTopK,
      static_cast<const float*>(ws.dflash_g.p), dm.pred_codebook_ptr, dm.succ_codebook_ptr,
      static_cast<const std::int32_t*>(ws.dflash_drafts_out.p), R,
      static_cast<std::int32_t*>(ws.dflash_drafts_out.p) + 1, stream,
      static_cast<float*>(ws.dflash_conf_out.p) + 1);
}

class QwunnerGenerator final : public Generator {
 public:
  explicit QwunnerGenerator(RuntimeOptions opt) : opt_(std::move(opt)) {
    if (opt_.primary_device >= 0) {
      primary_dev_ = opt_.primary_device;
      CUDA_CHECK(cudaSetDevice(primary_dev_));
    } else if (opt_.kv_sidecar) {
      primary_dev_ = sidecar::select_primary_device();
    } else {
      CUDA_CHECK(cudaGetDevice(&primary_dev_));
    }
    CUDA_CHECK(cudaStreamCreate(&stream_));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("QwunnerGenerator: cublasCreate failed");
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&aux_.stream, cudaStreamNonBlocking));
    if (cublasCreate(&aux_.cublas) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("QwunnerGenerator: aux cublasCreate failed");
    }
    if (cublasSetStream(aux_.cublas, aux_.stream) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("QwunnerGenerator: aux cublasSetStream failed");
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&aux_.fork_ev, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&aux_.join_ev, cudaEventDisableTiming));
    weights_ = Weights::load(opt_, stream_);
    QsaIndexerOpts idx_opts;
    idx_opts.format = opt_.idx_format;
    idx_opts.expand_window = opt_.qsa_expand;
    idx_opts.head_bonus = opt_.qsa_head_bonus;
    idx_opts.shared_idx = opt_.qsa_shared_idx;
    if (opt_.max_ctx > 0 && weights_.cfg.indexer_block > 0) {
      idx_opts.max_blocks_cap =
          (opt_.max_ctx + weights_.cfg.indexer_block - 1) / weights_.cfg.indexer_block;
    }
    const std::int32_t eff_loop_passes =
        weights_.loop_adapter.loaded() ? weights_.loop_adapter.num_passes() : opt_.loop_passes;
    const std::int32_t eff_loop_start =
        weights_.loop_adapter.loaded() ? weights_.loop_adapter.core_start() : opt_.loop_start;
    const std::int32_t eff_loop_end =
        weights_.loop_adapter.loaded() ? (weights_.loop_adapter.core_end() - 1) : opt_.loop_end;
    state_ = ModelState::allocate(weights_, opt_.max_ctx, opt_.prefill_chunk, opt_.kv_format,
                                  opt_.kv_sidecar, primary_dev_, stream_, eff_loop_passes,
                                  eff_loop_start, eff_loop_end, idx_opts, opt_.rope_scale,
                                  opt_.yarn_orig_ctx, opt_.kv_slab_tokens, opt_.kv_cold_dir,
                                  opt_.kv_vmm, opt_.dmtp_fp8, opt_.sidecar_device);
    opt_.max_ctx = state_.max_ctx;
    ws_ = ForwardWorkspace::allocate(weights_.cfg, opt_.prefill_chunk, opt_.max_ctx,
                                     weights_.dflash.loaded ? &weights_.dflash : nullptr,
                                     state_.loop_passes, opt_.loop_gate_rank,
                                     weights_.dmtp.loaded ? &weights_.dmtp : nullptr,
                                     weights_.loop_adapter.loaded() ? &weights_.loop_adapter : nullptr);
    if (state_.loop_passes > 1) {
      if (!weights_.loop_adapter.loaded()) {
        set_loop_beta(opt_.loop_beta);
        if (!opt_.loop_gate_path.empty()) {
          load_loop_gate_file(opt_.loop_gate_path);
        }
      }
      int qsa_total = 0;
      for (auto v : state_.qsa_slot) if (v >= 0) ++qsa_total;
      spdlog::info(
          "qwunner: recurrent looping active (mode={}, passes={}, band=L{}..L{}, beta={:.3f}, "
          "gate={}, cd_omega={:.2f}, gdn_slots={}, qsa_slots={})",
          weights_.loop_adapter.loaded() ? "pretrained-adapter" : "es-bridge", state_.loop_passes,
          state_.loop_start, state_.loop_end, loop_beta_host_, loop_has_gate_ ? "loaded" : "off",
          weights_.loop_adapter.loaded() ? weights_.loop_adapter.config().loop_cd_omega : 0.0f,
          state_.gdn.size(), qsa_total);
    }
    if (!opt_.tap_socket.empty()) {
      ws_.capture_xeno_all = true;
      taps_ = std::make_unique<TapStreamer>(opt_.tap_socket, weights_.cfg.hidden,
                                            ForwardWorkspace::kNumTaps, weights_.cfg.layers);
      spdlog::info(
          "qwunner: ITAP(4L)/IXEN({}L)/ITOK telemetry streaming to {} (taps at layers {}, {}, {}, {})",
          weights_.cfg.layers, opt_.tap_socket, ws_.tap_layers[0], ws_.tap_layers[1],
          ws_.tap_layers[2], ws_.tap_layers[3]);
    }
    if (opt_.prefix_cache_gb > 0.0) {
      const auto budget = static_cast<std::size_t>(opt_.prefix_cache_gb * double(1ull << 30));
      prefix_cache_.init(weights_.cfg, state_, state_.kv_format, budget);
    }
    if (!opt_.kv_cache_dir.empty() && opt_.kv_cache_max_gb > 0.0) {
      const auto disk_budget =
          static_cast<std::size_t>(opt_.kv_cache_max_gb * double(1ull << 30));
      prefix_cache_.enable_disk_cache(opt_.kv_cache_dir, disk_budget, weights_.cfg, state_,
                                      state_.kv_format);
    }
    if (!opt_.lora_path.empty() && opt_.lora_mode != "merge") {
      LoraControl lc;
      lc.path = opt_.lora_path;
      lc.scale = opt_.lora_scale;
      lc.mode = LoraMode::Runtime;
      lc.storage = (opt_.lora_dtype == "fp8") ? LoraStorage::FP8
                   : (opt_.lora_dtype == "bf16" ? LoraStorage::BF16 : LoraStorage::Auto);
      lora_ = std::make_unique<LoraRuntime>(weights_.cfg, lc, opt_.prefill_chunk, stream_);
      ws_.lora = lora_.get();
    }
    update_lora_prefix_tag();
    neuron_lens_enabled_ = opt_.neuron_lens || !opt_.rs_lens_path.empty();
    if (!opt_.rs_lens_path.empty()) {
      rs_lens_.load(opt_.rs_lens_path, weights_.cfg.layers, weights_.cfg.hidden);
    }
    lookup_.set_history_enabled(opt_.suffix_cache);
    if (weights_.has_draft_vocab_map()) {
      draft_vocab_set_.reserve(weights_.draft_vocab_ids_host.size() * 2);
      for (std::int32_t id : weights_.draft_vocab_ids_host) draft_vocab_set_.insert(id);
    }
    model_id_ = opt_.model_dir.filename().string();
    if (model_id_.empty()) model_id_ = weights_.cfg.model_type;
  }

  ~QwunnerGenerator() override {
    if (primary_dev_ >= 0) (void)cudaSetDevice(primary_dev_);
    if (stream_) (void)cudaStreamSynchronize(stream_);
    if (aux_.stream) (void)cudaStreamSynchronize(aux_.stream);
    prefix_cache_.flush_async();
    decode_graph_exec_.reset();
    decode_graph_def_.reset();
    dflash_graph_exec_.reset();
    dflash_graph_def_.reset();
    slab_decode_graphs_.reset();
    for (int i = 0; i < 9; ++i) {
      verify_graph_exec_[i].reset();
      verify_graph_def_[i].reset();
      slab_verify_graphs_[i].reset();
    }
    if (aux_.fork_ev) cudaEventDestroy(aux_.fork_ev);
    if (aux_.join_ev) cudaEventDestroy(aux_.join_ev);
    if (aux_.cublas) cublasDestroy(aux_.cublas);
    if (aux_.stream) cudaStreamDestroy(aux_.stream);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  int primary_device() const noexcept { return primary_dev_; }
  int sidecar_device() const noexcept { return state_.sidecar ? state_.sidecar->sidecar_device() : -1; }

  std::string model_id() const override { return model_id_; }
  const ModelConfig& config() const override { return weights_.cfg; }
  std::int32_t max_model_len() const override { return opt_.max_ctx; }
  bool has_vision() const override { return weights_.vision != nullptr; }

  struct SegmentedGraphSet {
    bool ready = false;
    std::vector<std::int32_t> qsa_layers;
    std::vector<DecodeGraphDefinition> defs;
    std::vector<DecodeGraphExecutable> execs;
    void reset() {
      for (auto& e : execs) e.reset();
      for (auto& d : defs) d.reset();
      execs.clear();
      defs.clear();
      qsa_layers.clear();
      ready = false;
    }
  };

  // Segmented CUDA Graphs for Tiered Slab mode: captures all ~95% non-handoff kernels across
  // `N_qsa + 1` CUDA Graphs and runs lightweight host slab handoffs between QSA layers!
  void run_slab_graphed(SegmentedGraphSet& sg, std::int32_t T, std::int32_t pos0,
                        bool all_token_logits) {
    const auto& cfg = weights_.cfg;
    const GdnGeom gdn_g = make_gdn_geom(cfg);
    const QsaGeom qsa_g = make_qsa_geom(cfg, state_.rope_scale, state_.yarn_orig_ctx);
    if (!sg.ready) {
      sg.qsa_layers.clear();
      for (int l = 0; l < cfg.layers; ++l) {
        if (weights_.layers[static_cast<std::size_t>(l)].is_qsa) sg.qsa_layers.push_back(l);
      }
      const std::size_t M = sg.qsa_layers.size();
      sg.defs.resize(M + 1);
      sg.execs.resize(M + 1);
      for (std::size_t s = 0; s <= M; ++s) {
        const int start_l = (s == 0) ? 0 : (sg.qsa_layers[s - 1] + 1);
        const int end_l = (s < M) ? sg.qsa_layers[s] : cfg.layers;
        sg.defs[s].capture(stream_, [&]() {
          if (s == 0) {
            embed_gather(weights_.embed_dev_ptr,
                         static_cast<const std::int32_t*>(ws_.tokens_dev.p), T, cfg.hidden,
                         cfg.streams, cfg.vocab, static_cast<float*>(ws_.X.p), nullptr, stream_);
          } else {
            const int prev_l = sg.qsa_layers[s - 1];
            const int prev_qi = state_.qsa_slot[static_cast<std::size_t>(prev_l)];
            run_qsa_post_kv(weights_, state_, ws_, prev_l, prev_qi, T, qsa_g, cublas_, stream_);
            run_layer_ffn_and_taps(weights_, state_, ws_, prev_l, 0, true, T, cublas_, stream_,
                                   &aux_);
          }
          for (int l = start_l; l < end_l; ++l) {
            run_layer_pre_qsa_kv(weights_, state_, ws_, l, 0, true, T, gdn_g, qsa_g,
                                 all_token_logits, cublas_, stream_, &aux_);
            run_layer_ffn_and_taps(weights_, state_, ws_, l, 0, true, T, cublas_, stream_, &aux_);
          }
          if (s < M) {
            run_layer_pre_qsa_kv(weights_, state_, ws_, sg.qsa_layers[s], 0, true, T, gdn_g, qsa_g,
                                 all_token_logits, cublas_, stream_, &aux_);
          } else {
            run_forward_tail(weights_, ws_, T, all_token_logits, cublas_, stream_, &aux_);
          }
        });
        sg.execs[s].instantiate(sg.defs[s]);
        sg.execs[s].upload(stream_);
      }
      sg.ready = true;
    }
    const std::size_t M = sg.qsa_layers.size();
    for (std::size_t s = 0; s < M; ++s) {
      sg.execs[s].launch(stream_);
      const int ql = sg.qsa_layers[s];
      const int qi = state_.qsa_slot[static_cast<std::size_t>(ql)];
      run_qsa_slab_handoff(weights_, state_, ws_, ql, qi, T, pos0, qsa_g, stream_);
    }
    sg.execs[M].launch(stream_);
  }

  void run_decode_one(std::int32_t token, std::int32_t pos) {
    const bool use_async_ple = !state_.slab;
    prepare_step_inputs(weights_, state_, ws_, &token, 1, pos, stream_, use_async_ple);
    if (state_.slab) {
      if (opt_.use_cuda_graph && can_use_slab_single_shot(weights_.cfg, state_, 1)) {
        run_slab_graphed(slab_decode_graphs_, 1, pos, /*all_token_logits=*/false);
      } else {
        forward_body(weights_, state_, ws_, 1, pos, /*is_decode_graph=*/false,
                     /*all_token_logits=*/false, cublas_, stream_, &aux_);
      }
      if (state_.gdn_pending.commit > 0) state_.clear_gdn_pending(stream_);
      return;
    }
    if (opt_.use_cuda_graph) {
      if (!decode_graph_exec_.ready()) {
        decode_graph_def_.capture(stream_, [&]() {
          forward_body(weights_, state_, ws_, 1, pos, /*is_decode_graph=*/true,
                       /*all_token_logits=*/false, cublas_, stream_, &aux_);
        });
        decode_graph_exec_.instantiate(decode_graph_def_);
        decode_graph_exec_.upload(stream_);
      }
      decode_graph_exec_.launch(stream_);
    } else {
      forward_body(weights_, state_, ws_, 1, pos, /*is_decode_graph=*/false,
                   /*all_token_logits=*/false, cublas_, stream_, &aux_);
    }
    finish_step_inputs(weights_);
    if (state_.gdn_pending.commit > 0) state_.clear_gdn_pending(stream_);
  }

  // CUDA-graphed speculative verify step for 2 <= T <= 8 (all-token logits + GDN snapshots)!
  void run_verify_batch(const std::int32_t* host_tokens, std::int32_t T, std::int32_t pos0) {
    const bool use_async_ple = !state_.slab;
    prepare_step_inputs(weights_, state_, ws_, host_tokens, T, pos0, stream_, use_async_ple);
    if (state_.slab) {
      if (opt_.use_cuda_graph && T >= 2 && T <= 8 &&
          can_use_slab_single_shot(weights_.cfg, state_, T)) {
        run_slab_graphed(slab_verify_graphs_[T], T, pos0, /*all_token_logits=*/true);
      } else {
        forward_body(weights_, state_, ws_, T, pos0, /*is_decode_graph=*/false,
                     /*all_token_logits=*/true, cublas_, stream_, &aux_);
      }
      return;
    }
    if (opt_.use_cuda_graph && T >= 2 && T <= 8) {
      if (!verify_graph_exec_[T].ready()) {
        verify_graph_def_[T].capture(stream_, [&]() {
          forward_body(weights_, state_, ws_, T, pos0, /*is_decode_graph=*/true,
                       /*all_token_logits=*/true, cublas_, stream_, &aux_);
        });
        verify_graph_exec_[T].instantiate(verify_graph_def_[T]);
        verify_graph_exec_[T].upload(stream_);
      }
      verify_graph_exec_[T].launch(stream_);
    } else {
      forward_body(weights_, state_, ws_, T, pos0, /*is_decode_graph=*/false,
                   /*all_token_logits=*/true, cublas_, stream_, &aux_);
    }
    finish_step_inputs(weights_);
  }

  // CUDA-graphed DFlash2 7-draft parallel block-diffusion proposer!
  void run_dflash_draft(std::int32_t anchor_tok, std::int32_t frontier_pos,
                        std::int32_t* out_7_drafts, float* out_7_confs = nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_anchor_dev.p, &anchor_tok, 4, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_frontier_dev.p, &frontier_pos, 4, cudaMemcpyHostToDevice, stream_));
    if (opt_.use_cuda_graph) {
      if (!dflash_graph_exec_.ready()) {
        dflash_graph_def_.capture(stream_, [&]() {
          dflash_draft_block_body(weights_, state_, ws_, opt_.dflash_use_draft_head, cublas_, stream_);
        });
        dflash_graph_exec_.instantiate(dflash_graph_def_);
        dflash_graph_exec_.upload(stream_);
      }
      dflash_graph_exec_.launch(stream_);
    } else {
      dflash_draft_block_body(weights_, state_, ws_, opt_.dflash_use_draft_head, cublas_, stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(out_7_drafts, ws_.dflash_drafts_out.p,
                               static_cast<std::size_t>(kDflashDraftSlots) * 4,
                               cudaMemcpyDeviceToHost, stream_));
    if (out_7_confs != nullptr && ws_.dflash_conf_out.p != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(out_7_confs, ws_.dflash_conf_out.p,
                                 static_cast<std::size_t>(kDflashDraftSlots) * 4,
                                 cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  // CUDA-graphed native DMTP 7-draft proposer (MTP T1 + 5-layer HC DFlash2 slots 2..7)!
  void run_dmtp_draft(std::int32_t anchor_tok, std::int32_t frontier_pos,
                      std::int32_t* out_7_drafts, float* out_7_confs = nullptr) {
    state_.ensure_capacity(frontier_pos + 1);
    CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_anchor_dev.p, &anchor_tok, 4, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_frontier_dev.p, &frontier_pos, 4, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ws_.tokens_dev.p, &anchor_tok, 4, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ws_.positions_dev.p, &frontier_pos, 4, cudaMemcpyHostToDevice, stream_));
    if (opt_.use_cuda_graph) {
      if (!dflash_graph_exec_.ready()) {
        dflash_graph_def_.capture(stream_, [&]() {
          dmtp_draft_block_body(weights_, state_, ws_, opt_.dflash_use_draft_head, cublas_, stream_,
                                &aux_);
        });
        dflash_graph_exec_.instantiate(dflash_graph_def_);
        dflash_graph_exec_.upload(stream_);
      }
      dflash_graph_exec_.launch(stream_);
    } else {
      dmtp_draft_block_body(weights_, state_, ws_, opt_.dflash_use_draft_head, cublas_, stream_,
                            &aux_);
    }
    CUDA_CHECK(cudaMemcpyAsync(out_7_drafts, ws_.dflash_drafts_out.p,
                               static_cast<std::size_t>(kDflashDraftSlots) * 4,
                               cudaMemcpyDeviceToHost, stream_));
    if (out_7_confs != nullptr && ws_.dflash_conf_out.p != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(out_7_confs, ws_.dflash_conf_out.p,
                                 static_cast<std::size_t>(kDflashDraftSlots) * 4,
                                 cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  // Adds any out-of-shortlist tokens to the per-sequence DFlash2/DMTP supplement table (<= 512).
  void register_dflash_supp_tokens(std::span<const std::int32_t> toks) {
    if ((!weights_.dflash.loaded && !weights_.dmtp.loaded) || !opt_.dflash_use_draft_head) return;
    const bool has_map = weights_.has_draft_vocab_map();
    const std::int32_t draft_v = weights_.draft_head_view.n;
    bool added = false;
    for (std::int32_t tok : toks) {
      if (tok < 0 || tok >= weights_.cfg.vocab) continue;
      const bool in_draft = has_map ? (draft_vocab_set_.count(tok) != 0) : (tok < draft_v);
      if (!in_draft &&
          static_cast<int>(dflash_supp_list_.size()) < kDflashMaxSupplement &&
          dflash_supp_set_.insert(tok).second) {
        dflash_supp_list_.push_back(tok);
        added = true;
      }
    }
    if (added) {
      const std::int32_t cnt = static_cast<std::int32_t>(dflash_supp_list_.size());
      CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_supp_ids.p, dflash_supp_list_.data(),
                                 static_cast<std::size_t>(cnt) * 4, cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_supp_count.p, &cnt, 4, cudaMemcpyHostToDevice, stream_));
    }
  }

  GenerateStats generate(std::span<const std::int32_t> prompt, std::int32_t max_new_tokens,
                         const Sampling& sampling, std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                         const BranchSteerOptions* branch_steer = nullptr) override {
    return generate_impl(prompt, nullptr, max_new_tokens, sampling, stop_ids, on_tokens,
                         branch_steer);
  }

  GenerateStats generate_multimodal(
      std::span<const std::int32_t> prompt, const VisionPrompt& vision,
      std::int32_t max_new_tokens, const Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate_impl(prompt, vision.images.empty() ? nullptr : &vision, max_new_tokens,
                         sampling, stop_ids, on_tokens, nullptr);
  }

  GenerateStats generate_impl(
      std::span<const std::int32_t> prompt, const VisionPrompt* vision,
      std::int32_t max_new_tokens, const Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const BranchSteerOptions* branch_steer = nullptr) {
    if (prompt.empty()) throw std::invalid_argument("generate: prompt cannot be empty");
    if (static_cast<std::int32_t>(prompt.size()) + max_new_tokens > opt_.max_ctx) {
      throw std::invalid_argument("generate: prompt + max_new_tokens exceeds max_ctx");
    }
    const bool has_vis = (vision != nullptr && !vision->images.empty());
    if (has_vis) {
      if (!weights_.vision) {
        throw std::runtime_error(
            opt_.enable_vision
                ? "vision encoder weights (model.visual.*) are not present in this checkpoint"
                : "vision is disabled (--no-vision)");
      }
      if (vision->mrope_t.size() != prompt.size() || vision->mrope_h.size() != prompt.size() ||
          vision->mrope_w.size() != prompt.size()) {
        throw std::invalid_argument("generate_multimodal: mrope coordinate length mismatch");
      }
    }

    GenerateStats stats;
    stats.prompt_tokens = static_cast<std::int32_t>(prompt.size());
    struct PlePrewarmPauseGuard {
      const Weights& w;
      explicit PlePrewarmPauseGuard(const Weights& weights) : w(weights) {
        for (const auto& p : w.ples) p.pause_prewarm();
      }
      ~PlePrewarmPauseGuard() {
        for (const auto& p : w.ples) p.resume_prewarm();
      }
    } prewarm_pause_guard(weights_);

    // RAII guard for counterfactual branch-steer: guarantees base_specs and tap suppression state
    // are restored on EVERY exit path (normal completion, client disconnect, or exception).
    struct BranchSteerGuard {
      QwunnerGenerator* gen = nullptr;
      const BranchSteerOptions* bs = nullptr;
      TapStreamer* taps = nullptr;
      bool prev_tap_sup = false;

      BranchSteerGuard(QwunnerGenerator* g, const BranchSteerOptions* b, TapStreamer* t)
          : gen(g), bs(b), taps(t), prev_tap_sup(g->is_any_tap_suppressed()) {
        if (bs != nullptr) {
          gen->set_steering(bs->base_specs);
          if (bs->suppress_prefill_taps) {
            gen->set_any_tap_suppressed(true);
          }
        }
      }
      ~BranchSteerGuard() {
        if (bs != nullptr) {
          try {
            gen->set_steering(bs->base_specs);
          } catch (...) {
          }
          gen->set_any_tap_suppressed(prev_tap_sup);
        }
      }
    } branch_guard(this, branch_steer, taps_.get());

    const bool suppress_pf_taps = (branch_steer != nullptr && branch_steer->suppress_prefill_taps);
    const bool allow_live_reuse = (branch_steer == nullptr);
    const bool allow_ring_cache =
        (branch_steer == nullptr && !has_active_steering_ && !has_active_control_brane_);

    state_.flush_gdn_pending(weights_.cfg, stream_);

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<CachedVisionSpan> prompt_vis_spans;
    std::int32_t first_vision_offset = stats.prompt_tokens;
    if (has_vis) {
      prompt_vis_spans.reserve(vision->images.size());
      for (const auto& img : vision->images) {
        prompt_vis_spans.push_back(CachedVisionSpan{img.token_offset, img.token_count, img.content_hash});
        first_vision_offset = std::min(first_vision_offset, img.token_offset);
      }
    }

    std::int32_t live_reuse = 0;
    if (allow_live_reuse && state_.cached_tokens.size() < prompt.size() &&
        !state_.cached_tokens.empty()) {
      bool match = true;
      for (std::size_t i = 0; i < state_.cached_tokens.size(); ++i) {
        if (state_.cached_tokens[i] != prompt[i]) { match = false; break; }
      }
      if (match) {
        const std::int32_t cached_len = static_cast<std::int32_t>(state_.cached_tokens.size());
        // Vision-safe live reuse: every image touching [0, cached_len) must match cached_vision_images
        // identically (same offsets, counts, content hashes) and must not straddle `cached_len`.
        std::vector<CachedVisionSpan> prefix_vis;
        for (const auto& sp : prompt_vis_spans) {
          if (sp.token_offset < cached_len) {
            if (sp.token_offset + sp.token_count > cached_len) {
              match = false;
              break;
            }
            prefix_vis.push_back(sp);
          }
        }
        if (match && prefix_vis == state_.cached_vision_images) {
          live_reuse = cached_len;
        }
      }
    }

    // Vision-safe PrefixRingCache lookup: only match text prefix strictly before the first image!
    std::int32_t ring_hit = 0;
    if (allow_ring_cache && prefix_cache_.enabled()) {
      const auto ring_probe = prompt.subspan(0, static_cast<std::size_t>(first_vision_offset));
      if (ring_probe.size() >= static_cast<std::size_t>(PrefixRingCache::kBlockTokens)) {
        ring_hit = prefix_cache_.lookup_longest(ring_probe);
      }
    }

    std::int32_t reuse = 0;
    bool restored_from_ring = false;
    if (live_reuse > 0 && live_reuse >= ring_hit) {
      reuse = live_reuse;
    } else if (ring_hit > 0) {
      lookup_.reset();
      dflash_supp_set_.clear();
      dflash_supp_list_.clear();
      if (weights_.dflash.loaded || weights_.dmtp.loaded) {
        const std::int32_t z = 0;
        CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_supp_count.p, &z, 4, cudaMemcpyHostToDevice, stream_));
      }
      reuse = prefix_cache_.restore_prefix(prompt, ring_hit, state_, weights_.cfg, stream_);
      state_.rope_delta = 0;
      state_.cached_vision_images.clear();
      restored_from_ring = (reuse > 0);
      stats.ring_restored_tokens = reuse;
    }
    if (reuse == 0) {
      if (prefix_cache_.enabled() &&
          static_cast<std::size_t>(first_vision_offset) >
              static_cast<std::size_t>(PrefixRingCache::kBlockTokens)) {
        prefix_cache_.record_miss();
      }
      state_.reset(weights_.cfg, stream_);
      lookup_.reset();
      dflash_supp_set_.clear();
      dflash_supp_list_.clear();
      if (weights_.dflash.loaded || weights_.dmtp.loaded) {
        const std::int32_t z = 0;
        CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_supp_count.p, &z, 4, cudaMemcpyHostToDevice, stream_));
      }
    }
    stats.reused_tokens = reuse;
    register_dflash_supp_tokens(restored_from_ring ? prompt
                                                   : prompt.subspan(static_cast<std::size_t>(reuse)));

    // 0b. Encode any uncached vision images via native CUDA ViT encoder (with GPU LRU cache!).
    const __nv_bfloat16* encoded_vis_embeds = nullptr;
    std::vector<std::int32_t> encoded_vis_positions;
    if (has_vis) {
      std::int64_t total_vis_toks = 0;
      for (const auto& img : vision->images) {
        if (img.token_offset + img.token_count <= reuse) continue;
        total_vis_toks += img.token_count;
      }
      if (total_vis_toks > 0) {
        const std::size_t need_bytes = static_cast<std::size_t>(total_vis_toks) *
                                       static_cast<std::size_t>(weights_.cfg.hidden) *
                                       sizeof(__nv_bfloat16);
        if (ws_.vision_embed_buf.bytes < need_bytes) {
          ws_.vision_embed_buf = DeviceBuffer(need_bytes);
        }
        auto* dev_base = static_cast<__nv_bfloat16*>(ws_.vision_embed_buf.p);
        encoded_vis_embeds = dev_base;
        encoded_vis_positions.reserve(static_cast<std::size_t>(total_vis_toks));
        std::int64_t cursor = 0;
        for (const auto& img : vision->images) {
          if (img.token_offset + img.token_count <= reuse) continue;
          weights_.vision->encode_image(img.patches_bf16, img.grid_h, img.grid_w,
                                        dev_base + cursor * weights_.cfg.hidden, stream_,
                                        img.content_hash);
          for (std::int32_t k = 0; k < img.token_count; ++k) {
            encoded_vis_positions.push_back(img.token_offset + k);
          }
          cursor += img.token_count;
        }
      }
    }

    // 1. Chunked prefill (+ BLAKE3 prefix ring imprints + DFlash2/DMTP context KV + 3D mRoPE!).
    // In branch-steer mode, prefill [0 .. prompt_tokens - 2] under base_specs, switch to
    // branch_specs on the exact paused token [prompt_tokens - 1], then release if impulse_only.
    std::vector<std::int32_t> mrope_stage_h;
    std::vector<std::int32_t> vpos_stage_h;
    const std::int32_t base_prefill_end =
        (branch_steer != nullptr) ? (stats.prompt_tokens - 1) : stats.prompt_tokens;
    for (std::int32_t p = reuse; p < base_prefill_end;) {
      std::int32_t step_end = std::min(base_prefill_end, p + opt_.prefill_chunk);
      if (allow_ring_cache && prefix_cache_.enabled() && p < first_vision_offset) {
        const std::int32_t next_b =
            ((p / PrefixRingCache::kBlockTokens) + 1) * PrefixRingCache::kBlockTokens;
        if (next_b <= first_vision_offset && next_b < step_end) {
          step_end = next_b;
        }
      }
      const std::int32_t n = step_end - p;

      // Stage 3D interleaved mRoPE coordinates + chunk-local vision embedding scatter (if multimodal).
      ws_.active_mrope_pos = nullptr;
      ws_.active_mrope_ld = 0;
      ws_.active_vision_embeds = nullptr;
      ws_.active_vision_chunk_pos = nullptr;
      ws_.active_vision_count = 0;
      if (has_vis) {
        const std::int32_t ld = n + 1;
        mrope_stage_h.resize(static_cast<std::size_t>(3 * ld));
        std::int32_t* dst_t = mrope_stage_h.data();
        std::int32_t* dst_h = dst_t + ld;
        std::int32_t* dst_w = dst_h + ld;
        std::memcpy(dst_t, vision->mrope_t.data() + p, sizeof(std::int32_t) * static_cast<std::size_t>(n));
        std::memcpy(dst_h, vision->mrope_h.data() + p, sizeof(std::int32_t) * static_cast<std::size_t>(n));
        std::memcpy(dst_w, vision->mrope_w.data() + p, sizeof(std::int32_t) * static_cast<std::size_t>(n));
        // Slot `n` holds the 3D position of the block-start token for cross-chunk QSA indexer blocks.
        const std::int32_t blk_sz = std::max<std::int32_t>(1, weights_.cfg.indexer_block);
        const std::int32_t blk_start = (p / blk_sz) * blk_sz;
        dst_t[n] = vision->mrope_t[static_cast<std::size_t>(blk_start)];
        dst_h[n] = vision->mrope_h[static_cast<std::size_t>(blk_start)];
        dst_w[n] = vision->mrope_w[static_cast<std::size_t>(blk_start)];
        CUDA_CHECK(cudaMemcpyAsync(ws_.mrope_pos_dev.p, mrope_stage_h.data(),
                                   sizeof(std::int32_t) * static_cast<std::size_t>(3 * ld),
                                   cudaMemcpyHostToDevice, stream_));
        ws_.active_mrope_pos = static_cast<const std::int32_t*>(ws_.mrope_pos_dev.p);
        ws_.active_mrope_ld = ld;

        if (encoded_vis_embeds != nullptr && !encoded_vis_positions.empty()) {
          auto lo = std::lower_bound(encoded_vis_positions.begin(), encoded_vis_positions.end(), p);
          auto hi = std::lower_bound(lo, encoded_vis_positions.end(), p + n);
          const std::int32_t vcount = static_cast<std::int32_t>(hi - lo);
          if (vcount > 0) {
            vpos_stage_h.resize(static_cast<std::size_t>(vcount));
            for (std::int32_t i = 0; i < vcount; ++i) vpos_stage_h[static_cast<std::size_t>(i)] = lo[i] - p;
            CUDA_CHECK(cudaMemcpyAsync(ws_.vision_chunk_pos_dev.p, vpos_stage_h.data(),
                                       sizeof(std::int32_t) * static_cast<std::size_t>(vcount),
                                       cudaMemcpyHostToDevice, stream_));
            const std::ptrdiff_t voff = lo - encoded_vis_positions.begin();
            ws_.active_vision_embeds =
                encoded_vis_embeds + static_cast<std::size_t>(voff) * weights_.cfg.hidden;
            ws_.active_vision_chunk_pos = static_cast<const std::int32_t*>(ws_.vision_chunk_pos_dev.p);
            ws_.active_vision_count = vcount;
          }
        }
      }

      forward_step(weights_, state_, ws_, prompt.data() + p, n, p, cublas_, stream_, &aux_);

      ws_.active_mrope_pos = nullptr;
      ws_.active_mrope_ld = 0;
      ws_.active_vision_embeds = nullptr;
      ws_.active_vision_chunk_pos = nullptr;
      ws_.active_vision_count = 0;

      if (weights_.dflash.loaded) {
        dflash_materialize_context(weights_, state_, ws_, n, p, cublas_, stream_,
                                   can_overlap_dflash_proj(weights_, ws_, n, &aux_), n);
      } else if (weights_.dmtp.loaded) {
        const bool skip_swa = (!prefix_cache_.enabled() && (step_end + kDmtpRing < stats.prompt_tokens));
        dmtp_materialize_context(weights_, state_, ws_, n, p, cublas_, stream_, skip_swa);
      }
      p = step_end;
      if (allow_ring_cache && prefix_cache_.enabled() && p <= first_vision_offset &&
          (p % PrefixRingCache::kBlockTokens) == 0) {
        prefix_cache_.capture_boundary(prompt.subspan(0, static_cast<std::size_t>(p)), state_,
                                       weights_.cfg, stream_);
      }
      if (!suppress_pf_taps && p < stats.prompt_tokens) {
        emit_tap_device(TapPhase::Prefill, prompt[static_cast<std::size_t>(p - 1)], p, 0, 0, 0);
      }
      // Signal chunk completion to streaming servers (SSE keepalive + instant disconnect abort).
      if (on_tokens && p < stats.prompt_tokens) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (!on_tokens(std::span<const std::int32_t>{})) {
          state_.reset(weights_.cfg, stream_);
          stats.prefill_seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          return stats;
        }
      }
    }

    // Counterfactual branch pivot: apply `branch_specs` right at paused token [prompt_tokens - 1]!
    if (branch_steer != nullptr) {
      const std::int32_t pivot_pos = stats.prompt_tokens - 1;
      set_steering(branch_steer->branch_specs);
      forward_step(weights_, state_, ws_, prompt.data() + pivot_pos, 1, pivot_pos, cublas_,
                   stream_, &aux_);
      if (weights_.dflash.loaded) {
        dflash_materialize_context(weights_, state_, ws_, 1, pivot_pos, cublas_, stream_,
                                   can_overlap_dflash_proj(weights_, ws_, 1, &aux_), 1);
      } else if (weights_.dmtp.loaded) {
        dmtp_materialize_context(weights_, state_, ws_, 1, pivot_pos, cublas_, stream_, false);
      }
      if (branch_steer->impulse_only) {
        set_steering(branch_steer->base_specs);
      }
      if (suppress_pf_taps) {
        // Re-enable live taps right before decode so forked tokens stream from pos = branch_pos + 1!
        set_any_tap_suppressed(branch_guard.prev_tap_sup);
      }
    }

    state_.rope_delta = has_vis ? vision->mrope_delta : 0;
    if (ws_.rope_delta_synced != state_.rope_delta) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.rope_delta_dev.p, &state_.rope_delta, sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      ws_.rope_delta_synced = state_.rope_delta;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_.cached_tokens.assign(prompt.begin(), prompt.end());
    state_.cached_vision_images = std::move(prompt_vis_spans);
    state_.pos = stats.prompt_tokens;
    const auto t1 = std::chrono::steady_clock::now();
    stats.prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
    if (!suppress_pf_taps) {
      const std::size_t tail_n = std::min<std::size_t>(prompt.size(), 64);
      emit_tap_tokens(TapPhase::Prefill, state_.pos,
                      prompt.subspan(prompt.size() - tail_n, tail_n));
      emit_tap_device(TapPhase::Prefill, prompt.back(), state_.pos, 0, 0, 0);
    }

    // 2. Decode loop (plain CUDA-Graph OR unified SpeculationController: DFlash2 / MTP / PromptLookup!).
    std::uint64_t rng = sampling.seed.value_or(0x9e3779b97f4a7c15ULL);
    auto next_rng_seed = [&]() -> std::uint64_t {
      std::uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
    };

    std::vector<std::int32_t> generated;
    generated.reserve(static_cast<std::size_t>(max_new_tokens));

    // Track <think> / </think> phase across prompt + generated tokens.
    auto update_phase = [&](bool& ph, std::int32_t tok) {
      if (sampling.open_think_id >= 0 && tok == sampling.open_think_id) ph = true;
      else if (sampling.close_think_id >= 0 && tok == sampling.close_think_id) ph = false;
    };
    bool in_thinking = false;
    for (auto pid : prompt) update_phase(in_thinking, pid);
    std::int32_t think_tokens = 0;
    auto observe_gen_tok = [&](std::int32_t tok) {
      const bool was_thinking = in_thinking;
      update_phase(in_thinking, tok);
      if (was_thinking && in_thinking) ++think_tokens;
    };

    // Smooth repetition-pressure detector inside <think> for thermal_kick (max +0.25).
    auto compute_rep_boost = [&](bool ph, const std::int32_t* extra, int extra_n) -> float {
      if (!sampling.thermal_kick || !ph) return 0.0f;
      const int g_n = static_cast<int>(generated.size());
      const int total = g_n + extra_n;
      if (total < 12) return 0.0f;
      const int win = std::min(total, 96);
      const int base = total - win;
      auto at = [&](int idx) -> std::int32_t {
        const int p = base + idx;
        return (p < g_n) ? generated[static_cast<std::size_t>(p)] : extra[p - g_n];
      };
      int max_match = 0;
      for (int n = 4; n <= 8 && n * 2 <= win; ++n) {
        int hits = 0;
        for (int s = 0; s <= win - 2 * n; ++s) {
          bool eq = true;
          for (int j = 0; j < n; ++j) {
            if (at(s + j) != at(win - n + j)) {
              eq = false;
              break;
            }
          }
          if (eq) ++hits;
        }
        if (hits > 0) max_match = std::max(max_match, n * hits);
      }
      if (max_match <= 0) return 0.0f;
      const float pressure = std::clamp((static_cast<float>(max_match) - 4.0f) / 16.0f, 0.0f, 1.0f);
      return 0.25f * pressure;
    };

    auto make_row_spec = [&](bool ph, float rep_boost) -> RowThermalSpec {
      RowThermalSpec rs;
      rs.in_thinking = ph ? 1 : 0;
      const float phase_t =
          (ph && sampling.thinking_temperature >= 0.0f) ? sampling.thinking_temperature : sampling.temperature;
      if (phase_t <= 0.0f) {
        rs.t_base = 0.0f;
        rs.t_min = 0.0f;
        rs.t_max = 0.0f;
        rs.rep_boost = 0.0f;
        rs.anneal_floor = 0.0f;
        return rs;
      }
      const float safe_t = std::max(0.05f, phase_t);
      float t_lo = sampling.dyn_temp_answer_only
                       ? (ph ? safe_t : sampling.dyn_temp_min)
                       : (ph ? sampling.dyn_temp_min : std::max(0.10f, sampling.dyn_temp_min * 0.75f));
      t_lo = std::min(std::max(0.05f, t_lo), safe_t);
      rs.t_base = safe_t;
      rs.t_min = t_lo;
      rs.t_max = std::max(t_lo, safe_t);
      rs.rep_boost = rep_boost;
      rs.anneal_floor = std::max(0.05f, sampling.temperature > 0.0f ? sampling.temperature : 0.60f);
      return rs;
    };

    DynTempConfig dyn_cfg;
    dyn_cfg.enabled = sampling.dyn_temp;
    dyn_cfg.h_lo = sampling.dyn_temp_h_lo;
    dyn_cfg.h_hi = sampling.dyn_temp_h_hi;
    dyn_cfg.v_damp = sampling.dyn_temp_v_damp;
    dyn_cfg.think_anneal = sampling.think_anneal;
    dyn_cfg.close_think_id = sampling.close_think_id;
    auto effective_dyn_cfg = [&](bool ph) -> DynTempConfig {
      DynTempConfig c = dyn_cfg;
      if (ph && sampling.max_think_tokens > 0) {
        const float start_r = 0.70f * static_cast<float>(sampling.max_think_tokens);
        const float span_r = std::max(1.0f, 0.30f * static_cast<float>(sampling.max_think_tokens));
        const float ramp = std::clamp((static_cast<float>(think_tokens) - start_r) / span_r, 0.0f, 1.0f);
        c.think_anneal = std::max(c.think_anneal, ramp);
      }
      return c;
    };

    const bool has_penalties = (sampling.repetition_penalty != 1.0f ||
                                sampling.frequency_penalty != 0.0f ||
                                sampling.presence_penalty != 0.0f);
    const bool fast_greedy = (sampling.temperature <= 0.0f && sampling.thinking_temperature <= 0.0f &&
                              !has_penalties && sampling.forced.empty() &&
                              sampling.spec_relaxed_tau <= 0.0f);

    auto is_stop_tok = [&](std::int32_t tok) {
      for (auto sid : stop_ids) if (tok == sid) return true;
      return false;
    };

    auto upload_recent_if_needed = [&]() -> int {
      if (!has_penalties || generated.empty()) return 0;
      const int win = static_cast<int>(
          std::min<std::size_t>(generated.size(), static_cast<std::size_t>(std::min(sampling.penalty_window, 1000))));
      if (win > 0) {
        CUDA_CHECK(cudaMemcpyAsync(ws_.sampler_recent.p,
                                   generated.data() + (generated.size() - static_cast<std::size_t>(win)),
                                   static_cast<std::size_t>(win) * 4, cudaMemcpyHostToDevice, stream_));
      }
      return win;
    };

    float last_eff_temp = std::max(0.0f, sampling.temperature);
    float last_rep_boost = 0.0f;
    bool last_eff_in_think = in_thinking;
    float last_logit_stats[4] = {0.f, 0.f, 0.f, 0.f};
    bool has_last_logit_stats = false;
    const auto want_logit_taps = [&]() noexcept -> bool {
      return has_ext_tap_sink_ && static_cast<bool>(ext_tap_sink_.emit_logits) && !suppress_taps_;
    };

    auto sample_from_slot = [&](int slot_idx) -> std::int32_t {
      float* l_dev = static_cast<float*>(ws_.logits.p) +
                     static_cast<std::int64_t>(slot_idx) * weights_.cfg.vocab;
      if (!sampling.forced.empty()) {
        has_last_logit_stats = false;
        const auto idx = static_cast<std::size_t>(generated.size());
        return idx < sampling.forced.size() ? sampling.forced[idx] : -1;
      }
      const bool capture_stats = want_logit_taps();
      if (fast_greedy) {
        std::int32_t tok = 0;
        argmax_f32(l_dev, weights_.cfg.vocab, static_cast<std::int32_t*>(ws_.argmax_out.p), stream_);
        if (capture_stats) {
          gpu_logit_stats_f32(l_dev, 1, weights_.cfg.vocab, ws_.sampler_scratch.p,
                              static_cast<float*>(ws_.logit_stats_out.p), stream_);
          CUDA_CHECK(cudaMemcpyAsync(last_logit_stats, ws_.logit_stats_out.p, 16,
                                     cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaMemcpyAsync(&tok, ws_.argmax_out.p, 4, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        last_eff_temp = 0.0f;
        last_rep_boost = 0.0f;
        last_eff_in_think = in_thinking;
        has_last_logit_stats = capture_stats;
        return tok;
      }
      const float rb = compute_rep_boost(in_thinking, nullptr, 0);
      const RowThermalSpec rs = make_row_spec(in_thinking, rb);
      const std::int32_t draft_none = -1;
      CUDA_CHECK(cudaMemcpyAsync(ws_.sampler_specs.p, &rs, sizeof(rs), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ws_.sampler_drafts.p, &draft_none, 4, cudaMemcpyHostToDevice, stream_));
      const int rec_n = upload_recent_if_needed();
      const DynTempConfig eff_dyn = effective_dyn_cfg(in_thinking);
      gpu_sample_or_verify_f32(
          l_dev, 1, weights_.cfg.vocab,
          static_cast<const RowThermalSpec*>(ws_.sampler_specs.p), eff_dyn,
          sampling.top_p, sampling.top_k,
          static_cast<const std::int32_t*>(ws_.sampler_recent.p), rec_n, nullptr,
          sampling.repetition_penalty, sampling.frequency_penalty, sampling.presence_penalty,
          static_cast<const std::int32_t*>(ws_.sampler_drafts.p), next_rng_seed(),
          ws_.sampler_scratch.p,
          static_cast<std::int32_t*>(ws_.argmax_out.p),
          static_cast<std::int32_t*>(ws_.accepted_out.p),
          static_cast<float*>(ws_.eff_temp_out.p), stream_,
          sampling.spec_relaxed_tau, sampling.spec_relaxed_entropy,
          capture_stats ? static_cast<float*>(ws_.logit_stats_out.p) : nullptr);
      std::int32_t tok = 0;
      float eff_t = rs.t_base;
      CUDA_CHECK(cudaMemcpyAsync(&tok, ws_.argmax_out.p, 4, cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(&eff_t, ws_.eff_temp_out.p, 4, cudaMemcpyDeviceToHost, stream_));
      if (capture_stats) {
        CUDA_CHECK(cudaMemcpyAsync(last_logit_stats, ws_.logit_stats_out.p, 16,
                                   cudaMemcpyDeviceToHost, stream_));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      last_eff_temp = eff_t;
      last_rep_boost = rb;
      last_eff_in_think = in_thinking;
      has_last_logit_stats = capture_stats;
      return tok;
    };

    SpeculationMode smode = parse_speculation_mode(opt_.spec_mode).value_or(SpeculationMode::Auto);
    const bool has_dflash = weights_.dflash.loaded;
    const bool has_dmtp = weights_.dmtp.loaded;
    const bool has_mtp =
        (!has_dflash && !has_dmtp && opt_.mtp && weights_.mtp.loaded && opt_.mtp_drafts >= 1);
    const bool allow_spec =
        (sampling.forced.empty() && max_new_tokens >= 4 && smode != SpeculationMode::None &&
         (smode == SpeculationMode::Lookup || smode == SpeculationMode::Auto ||
          (smode == SpeculationMode::DFlash && (has_dflash || has_dmtp)) ||
          (smode == SpeculationMode::Mtp && has_mtp)));

    const auto td0 = std::chrono::steady_clock::now();
    if (!allow_spec) {
      std::int32_t forced_next_tok = -1;
      for (std::int32_t step = 0; step < max_new_tokens; ++step) {
        const std::int32_t tok = (forced_next_tok >= 0) ? forced_next_tok : sample_from_slot(0);
        forced_next_tok = -1;
        if (tok < 0) break;
        generated.push_back(tok);
        observe_gen_tok(tok);
        stats.generated_tokens = static_cast<std::int32_t>(generated.size());
        const std::int32_t emit[1] = {tok};
        if (on_tokens && !on_tokens(emit)) break;
        if (is_stop_tok(tok) || step + 1 >= max_new_tokens) break;

        run_decode_one(tok, state_.pos);
        if (weights_.dflash.loaded) {
          dflash_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_,
                                     can_overlap_dflash_proj(weights_, ws_, 1, &aux_), 1);
        } else if (weights_.dmtp.loaded) {
          dmtp_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_, false);
        }
        state_.cached_tokens.push_back(tok);
        state_.pos += 1;
        register_dflash_supp_tokens(emit);
        last_eff_temp_host_ = last_eff_temp;
        emit_tap_tokens(TapPhase::Decode, state_.pos, std::span<const std::int32_t>(&tok, 1));
        emit_tap_device(TapPhase::Decode, tok, state_.pos, 0, 0,
                        pack_tap_thermal(last_eff_temp, last_eff_in_think, last_rep_boost));
        if (has_last_logit_stats) {
          emit_tap_logits(TapPhase::Decode, tok, state_.pos, last_logit_stats[0],
                          last_logit_stats[1], last_logit_stats[2], last_logit_stats[3],
                          last_eff_temp, last_eff_in_think);
        }
        if (sampling.max_think_tokens > 0 && in_thinking &&
            think_tokens >= sampling.max_think_tokens && sampling.close_think_id >= 0) {
          forced_next_tok = sampling.close_think_id;
        }
      }
    } else {
      // Unified lossless speculative decoding (greedy AND exact T>0 / dynamic-temp point-mass
      // rejection sampling!): Cost-Model SpeculationController over DFlash2 / DMTP / MTP / Lookup!
      const int max_model_k = (has_dflash || has_dmtp)
                                  ? kDflashDraftSlots
                                  : (has_mtp ? std::clamp(opt_.mtp_drafts, 1, 3) : 0);
      SpeculationController ctrl(smode, max_model_k, SpeculationController::kMaxLookupDrafts);

      std::int32_t cur_tok = sample_from_slot(0);
      while (static_cast<std::int32_t>(generated.size()) < max_new_tokens) {
        generated.push_back(cur_tok);
        observe_gen_tok(cur_tok);
        stats.generated_tokens = static_cast<std::int32_t>(generated.size());
        const std::int32_t emit1[1] = {cur_tok};
        if (on_tokens && !on_tokens(emit1)) break;
        if (is_stop_tok(cur_tok) || static_cast<std::int32_t>(generated.size()) >= max_new_tokens) break;
        register_dflash_supp_tokens(emit1);

        // Graceful thinking-budget close: commit `cur_tok` and force `</think>` as the next token,
        // then immediately resume full-speed speculative decoding for the answer!
        if (sampling.max_think_tokens > 0 && in_thinking &&
            think_tokens >= sampling.max_think_tokens && sampling.close_think_id >= 0) {
          run_decode_one(cur_tok, state_.pos);
          if (has_dflash) {
            dflash_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_,
                                       can_overlap_dflash_proj(weights_, ws_, 1, &aux_), 1);
          } else if (has_dmtp) {
            dmtp_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_, false);
          }
          state_.cached_tokens.push_back(cur_tok);
          state_.pos += 1;
          emit_tap_tokens(TapPhase::Decode, state_.pos, std::span<const std::int32_t>(&cur_tok, 1));
          emit_tap_device(TapPhase::Decode, cur_tok, state_.pos, 0, 0, 0);
          cur_tok = sampling.close_think_id;
          continue;
        }

        const int rem = max_new_tokens - static_cast<int>(generated.size());
        int max_k = std::min(7, rem - 1);
        if (sampling.max_think_tokens > 0 && in_thinking) {
          const int think_rem = std::max(0, sampling.max_think_tokens - think_tokens);
          max_k = std::min(max_k, std::max(0, think_rem - 1));
        }
        if (max_k <= 0) {
          run_decode_one(cur_tok, state_.pos);
          if (has_dflash) {
            dflash_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_,
                                       can_overlap_dflash_proj(weights_, ws_, 1, &aux_), 1);
          } else if (has_dmtp) {
            dmtp_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_, false);
          }
          state_.cached_tokens.push_back(cur_tok);
          state_.pos += 1;
          emit_tap_tokens(TapPhase::Decode, state_.pos, std::span<const std::int32_t>(&cur_tok, 1));
          emit_tap_device(TapPhase::Decode, cur_tok, state_.pos, 0, 0, 0);
          cur_tok = sample_from_slot(0);
          continue;
        }

        // 1. Query zero-VRAM Prompt Lookup (~2 us on CPU) on context ending with cur_tok!
        state_.cached_tokens.push_back(cur_tok);
        std::int32_t lookup_buf[7] = {};
        const int lookup_avail = static_cast<int>(lookup_.propose(
            state_.cached_tokens,
            std::span<std::int32_t>(lookup_buf, static_cast<std::size_t>(max_k))));
        const float lookup_prob = (lookup_avail > 0) ? std::exp(lookup_.log_probability()) : 0.0f;
        const int lookup_win = lookup_.last_window();
        state_.cached_tokens.pop_back();

        // 2. Ask cost-model controller which source & width maximizes committed tok/s.
        const int model_avail = std::min(max_model_k, max_k);
        const SpecDecision dec = ctrl.decide(model_avail, lookup_avail, lookup_prob, lookup_win);

        if (dec.source == SpecSource::None || dec.k <= 0) {
          const auto rs0 = std::chrono::steady_clock::now();
          run_decode_one(cur_tok, state_.pos);
          if (has_dflash) {
            dflash_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_,
                                       can_overlap_dflash_proj(weights_, ws_, 1, &aux_), 1);
          } else if (has_dmtp) {
            dmtp_materialize_context(weights_, state_, ws_, 1, state_.pos, cublas_, stream_, false);
          }
          const std::int32_t next_tok = sample_from_slot(0);
          const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - rs0).count();
          ctrl.record_step(1, dt);
          ctrl.record_plain_round();
          state_.cached_tokens.push_back(cur_tok);
          state_.pos += 1;
          emit_tap_tokens(TapPhase::Decode, state_.pos, std::span<const std::int32_t>(&cur_tok, 1));
          emit_tap_device(TapPhase::Decode, cur_tok, state_.pos, 0, 0, 0);
          cur_tok = next_tok;
          continue;
        }

        // 3. Build batch = [cur_tok, draft_0 .. draft_{k-1}] from chosen source!
        int n_draft = dec.k;
        std::int32_t batch[8] = {};
        batch[0] = cur_tok;
        const auto rs0 = std::chrono::steady_clock::now();
        if (dec.source == SpecSource::Lookup) {
          for (int d = 0; d < n_draft; ++d) batch[d + 1] = lookup_buf[d];
        } else if (has_dflash || has_dmtp) {
          std::int32_t df_drafts[7] = {};
          float df_confs[7] = {};
          if (has_dmtp) {
            run_dmtp_draft(cur_tok, state_.pos, df_drafts, df_confs);
          } else {
            run_dflash_draft(cur_tok, state_.pos, df_drafts, df_confs);
          }
          const bool greedy_now =
              (sampling.temperature <= 0.0f && sampling.thinking_temperature <= 0.0f);
          n_draft = ctrl.trim_dflash_width(n_draft, std::span<const float>(df_confs, 7), greedy_now);
          for (int d = 0; d < n_draft; ++d) batch[d + 1] = df_drafts[d];
        } else {
          const float* prev_x = static_cast<const float*>(ws_.X_last_save.p);
          std::int32_t d_in = cur_tok;
          for (int d = 0; d < n_draft; ++d) {
            d_in = mtp_draft_one(weights_, state_, ws_, prev_x, d_in, state_.pos + d, cublas_, stream_);
            batch[d + 1] = d_in;
            prev_x = static_cast<const float*>(ws_.mtp_X.p);
          }
        }

        // Save tiny CPU-only PLE n-gram histories before speculative verify batch.
        std::vector<PleNgramHistory> base_ple_hist;
        base_ple_hist.reserve(state_.ple.size());
        for (const auto& ps : state_.ple) base_ple_hist.push_back(ps.history);

        // 4. Verify all (n_draft + 1) tokens in ONE CUDA-graphed, MoE-deduplicated target pass!
        const int T_ver = n_draft + 1;
        run_verify_batch(batch, T_ver, state_.pos);

        std::int32_t target_toks[8] = {};
        std::int32_t acc_flags[8] = {};
        float row_eff_t[8] = {};
        float row_stats4[8 * 4] = {};
        const bool capture_spec_stats = want_logit_taps();
        RowThermalSpec row_specs[8];
        if (fast_greedy) {
          // Single-launch batched GPU argmax across all T_ver slots with ONE host sync!
          argmax_f32_batch(static_cast<const float*>(ws_.logits.p), T_ver, weights_.cfg.vocab,
                           static_cast<std::int32_t*>(ws_.argmax_out.p), stream_);
          if (capture_spec_stats) {
            gpu_logit_stats_f32(static_cast<const float*>(ws_.logits.p), T_ver, weights_.cfg.vocab,
                                ws_.sampler_scratch.p, static_cast<float*>(ws_.logit_stats_out.p),
                                stream_);
            CUDA_CHECK(cudaMemcpyAsync(row_stats4, ws_.logit_stats_out.p,
                                       static_cast<std::size_t>(T_ver) * 16,
                                       cudaMemcpyDeviceToHost, stream_));
          }
          for (int i = 0; i < T_ver; ++i) {
            row_specs[i] = RowThermalSpec{0.f, 0.f, 0.f, 0.f, 0.f, in_thinking ? 1 : 0};
          }
          CUDA_CHECK(cudaMemcpyAsync(target_toks, ws_.argmax_out.p,
                                     static_cast<std::size_t>(T_ver) * 4,
                                     cudaMemcpyDeviceToHost, stream_));
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          for (int i = 0; i < n_draft; ++i) {
            acc_flags[i] = (target_toks[i] == batch[i + 1]) ? 1 : 0;
          }
        } else {
          // Exact 100% lossless GPU point-mass rejection sampling with per-slot phase & dynamic temp!
          std::int32_t draft_ids[8];
          bool ph = in_thinking;
          for (int i = 0; i < T_ver; ++i) {
            row_specs[i] = make_row_spec(ph, compute_rep_boost(ph, batch + 1, i));
            draft_ids[i] = (i < n_draft) ? batch[i + 1] : -1;
            if (i < n_draft) update_phase(ph, batch[i + 1]);
          }
          CUDA_CHECK(cudaMemcpyAsync(ws_.sampler_specs.p, row_specs,
                                     static_cast<std::size_t>(T_ver) * sizeof(RowThermalSpec),
                                     cudaMemcpyHostToDevice, stream_));
          CUDA_CHECK(cudaMemcpyAsync(ws_.sampler_drafts.p, draft_ids,
                                     static_cast<std::size_t>(T_ver) * 4,
                                     cudaMemcpyHostToDevice, stream_));
          const int rec_n = upload_recent_if_needed();
          const std::int32_t* batch_dev = nullptr;
          if (has_penalties && n_draft > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ws_.sampler_batch.p, batch + 1,
                                       static_cast<std::size_t>(n_draft) * 4,
                                       cudaMemcpyHostToDevice, stream_));
            batch_dev = static_cast<const std::int32_t*>(ws_.sampler_batch.p);
          }
          gpu_sample_or_verify_f32(
              static_cast<float*>(ws_.logits.p), T_ver, weights_.cfg.vocab,
              static_cast<const RowThermalSpec*>(ws_.sampler_specs.p), dyn_cfg,
              sampling.top_p, sampling.top_k,
              static_cast<const std::int32_t*>(ws_.sampler_recent.p), rec_n, batch_dev,
              sampling.repetition_penalty, sampling.frequency_penalty, sampling.presence_penalty,
              static_cast<const std::int32_t*>(ws_.sampler_drafts.p), next_rng_seed(),
              ws_.sampler_scratch.p,
              static_cast<std::int32_t*>(ws_.argmax_out.p),
              static_cast<std::int32_t*>(ws_.accepted_out.p),
              static_cast<float*>(ws_.eff_temp_out.p), stream_,
              sampling.spec_relaxed_tau, sampling.spec_relaxed_entropy,
              capture_spec_stats ? static_cast<float*>(ws_.logit_stats_out.p) : nullptr);
          CUDA_CHECK(cudaMemcpyAsync(target_toks, ws_.argmax_out.p,
                                     static_cast<std::size_t>(T_ver) * 4,
                                     cudaMemcpyDeviceToHost, stream_));
          CUDA_CHECK(cudaMemcpyAsync(acc_flags, ws_.accepted_out.p,
                                     static_cast<std::size_t>(T_ver) * 4,
                                     cudaMemcpyDeviceToHost, stream_));
          CUDA_CHECK(cudaMemcpyAsync(row_eff_t, ws_.eff_temp_out.p,
                                     static_cast<std::size_t>(T_ver) * 4,
                                     cudaMemcpyDeviceToHost, stream_));
          if (capture_spec_stats) {
            CUDA_CHECK(cudaMemcpyAsync(row_stats4, ws_.logit_stats_out.p,
                                       static_cast<std::size_t>(T_ver) * 16,
                                       cudaMemcpyDeviceToHost, stream_));
          }
          CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - rs0).count();

        int accepted = 0;
        std::int32_t next_tok = 0;
        for (int i = 0; i < T_ver; ++i) {
          if (i < n_draft && acc_flags[i] != 0) {
            ++accepted;
          } else {
            next_tok = target_toks[i];
            break;
          }
        }
        const int eff_slot = std::min(accepted, T_ver - 1);
        last_eff_temp = row_eff_t[eff_slot];
        last_rep_boost = row_specs[eff_slot].rep_boost;
        last_eff_in_think = (row_specs[eff_slot].in_thinking != 0);

        // Feed online cost model & PromptLookup statistics!
        ctrl.record_step(T_ver, step_s);
        if (dec.source == SpecSource::Lookup) {
          ctrl.record_lookup_outcome(lookup_win, n_draft, accepted);
          stats.lookup_rounds += 1;
          stats.lookup_accepted += accepted;
        } else {
          ctrl.record_model_outcome(n_draft, accepted);
          stats.spec_rounds += 1;
          stats.spec_accepted += accepted;
        }
        if (lookup_avail > 0) {
          std::int32_t committed_after_anchor[8];
          for (int i = 0; i < accepted; ++i) committed_after_anchor[i] = batch[i + 1];
          committed_after_anchor[accepted] = next_tok;
          lookup_.observe(std::span<const std::int32_t>(committed_after_anchor,
                                                        static_cast<std::size_t>(accepted + 1)));
        }

        // 5. Batched lightweight GDN replay commit + PLE / X / DFlash2 context KV commit!
        const int committed = accepted + 1;
        state_.commit_gdn_replay(weights_.cfg, committed, stream_);
        for (std::size_t pi = 0; pi < state_.ple.size(); ++pi) {
          ple_commit_state(static_cast<__nv_bfloat16*>(state_.ple[pi].conv_state.p),
                           static_cast<const __nv_bfloat16*>(ws_.ple_c.p), committed,
                           weights_.cfg.hidden, weights_.cfg.streams, weights_.cfg.ple_conv_taps,
                           weights_.cfg.ple_conv_dilation, stream_);
          state_.ple[pi].history = base_ple_hist[pi].advanced(batch, committed);
        }
        if (has_dflash) {
          dflash_materialize_context(weights_, state_, ws_, committed, state_.pos, cublas_, stream_,
                                     can_overlap_dflash_proj(weights_, ws_, T_ver, &aux_), T_ver);
        } else if (has_dmtp) {
          dmtp_materialize_context(weights_, state_, ws_, committed, state_.pos, cublas_, stream_,
                                   false);
        }
        const float* acc_X = static_cast<const float*>(ws_.X.p) +
                             static_cast<std::int64_t>(accepted) * weights_.cfg.stream_hidden();
        CUDA_CHECK(cudaMemcpyAsync(ws_.X_last_save.p, acc_X,
                                   static_cast<std::size_t>(weights_.cfg.stream_hidden()) * 4,
                                   cudaMemcpyDeviceToDevice, stream_));

        for (int i = 0; i < committed; ++i) state_.cached_tokens.push_back(batch[i]);
        state_.pos += committed;
        if (accepted > 0) {
          register_dflash_supp_tokens(std::span<const std::int32_t>(batch + 1, static_cast<std::size_t>(accepted)));
        }
        last_eff_temp_host_ = last_eff_temp;
        emit_tap_tokens(TapPhase::Decode, state_.pos,
                        std::span<const std::int32_t>(batch, static_cast<std::size_t>(committed)));
        emit_tap_device(TapPhase::Decode, batch[committed - 1], state_.pos,
                        static_cast<std::uint16_t>(accepted), static_cast<std::uint16_t>(T_ver),
                        pack_tap_thermal(last_eff_temp, last_eff_in_think, last_rep_boost));
        if (capture_spec_stats) {
          emit_tap_logits(TapPhase::Decode, batch[committed - 1], state_.pos,
                          row_stats4[eff_slot * 4 + 0], row_stats4[eff_slot * 4 + 1],
                          row_stats4[eff_slot * 4 + 2], row_stats4[eff_slot * 4 + 3],
                          last_eff_temp, last_eff_in_think);
        }

        // Emit accepted draft tokens.
        bool stop_now = false;
        for (int i = 0; i < accepted; ++i) {
          const std::int32_t at = batch[i + 1];
          generated.push_back(at);
          observe_gen_tok(at);
          stats.generated_tokens = static_cast<std::int32_t>(generated.size());
          if (on_tokens && !on_tokens(std::span<const std::int32_t>(&at, 1))) { stop_now = true; break; }
          if (is_stop_tok(at) || static_cast<std::int32_t>(generated.size()) >= max_new_tokens) {
            stop_now = true;
            break;
          }
        }
        if (stop_now) break;
        cur_tok = next_tok;
      }
    }
    state_.flush_gdn_pending(weights_.cfg, stream_);
    if (prefix_cache_.enabled()) prefix_cache_.flush_async();
    if (!generated.empty()) {
      lookup_.record_output(generated);
    }
    const auto td1 = std::chrono::steady_clock::now();
    stats.decode_seconds = std::chrono::duration<double>(td1 - td0).count();
    emit_tap_idle(state_.pos);
    return stats;
  }

  void set_steering(std::span<const SteeringSpec> specs) override {
    const auto& cfg = weights_.cfg;
    const int L = cfg.layers;
    const int S = cfg.streams;
    const int H = cfg.hidden;
    const std::size_t SH = static_cast<std::size_t>(S) * H;

    std::vector<float> combined(static_cast<std::size_t>(L) * SH, 0.0f);
    std::vector<float> active(static_cast<std::size_t>(L), 0.0f);

    // Per-token orthogonal directional ablation buffers (up to kMaxAblate active unit-L2 dirs)
    std::vector<float> ablate_vecs(
        static_cast<std::size_t>(ForwardWorkspace::kMaxAblate) * H, 0.0f);
    std::vector<float> ablate_betas(static_cast<std::size_t>(ForwardWorkspace::kMaxAblate), 0.0f);
    std::vector<std::uint32_t> ablate_smasks(
        static_cast<std::size_t>(ForwardWorkspace::kMaxAblate), 0u);
    std::vector<std::uint32_t> ablate_layer_mask(static_cast<std::size_t>(L), 0u);
    int ablate_count = 0;

    for (const auto& sp : specs) {
      if (sp.vector.empty()) continue;
      const int l0 = std::clamp(sp.layer_start, 0, L - 1);
      const int l1 = std::clamp(sp.layer_end < 0 ? (L - 1) : sp.layer_end, l0, L - 1);
      const bool single_h = (sp.vector.size() == static_cast<std::size_t>(H));
      const bool full_stream = (sp.vector.size() == SH);
      const bool per_layer_h = (sp.vector.size() == static_cast<std::size_t>(L) * H);
      const bool per_layer_sh = (sp.vector.size() == static_cast<std::size_t>(L) * SH);
      if (!single_h && !full_stream && !per_layer_h && !per_layer_sh) continue;

      // 1. Optional orthogonal directional ablation slot (negative Xenobrane sculpt pins)
      if (sp.directional_ablate && sp.ablate_beta > 0.0f &&
          ablate_count < ForwardWorkspace::kMaxAblate) {
        std::vector<float> dir(static_cast<std::size_t>(H), 0.0f);
        if (single_h) {
          dir = sp.vector;
        } else if (full_stream) {
          for (int s = 0; s < S; ++s) {
            if (((sp.stream_mask >> s) & 1u) == 0u) continue;
            for (int d = 0; d < H; ++d) {
              dir[static_cast<std::size_t>(d)] += sp.vector[static_cast<std::size_t>(s) * H + d];
            }
          }
        } else if (per_layer_h) {
          for (int l = l0; l <= l1; ++l) {
            const float* src = sp.vector.data() + static_cast<std::size_t>(l) * H;
            for (int d = 0; d < H; ++d) dir[static_cast<std::size_t>(d)] += src[d];
          }
        } else {
          for (int l = l0; l <= l1; ++l) {
            const float* src = sp.vector.data() + static_cast<std::size_t>(l) * SH;
            for (int s = 0; s < S; ++s) {
              if (((sp.stream_mask >> s) & 1u) == 0u) continue;
              for (int d = 0; d < H; ++d) {
                dir[static_cast<std::size_t>(d)] += src[static_cast<std::size_t>(s) * H + d];
              }
            }
          }
        }
        double n2 = 0.0;
        for (float v : dir) {
          if (std::isfinite(v)) n2 += static_cast<double>(v) * static_cast<double>(v);
        }
        if (n2 > 1e-12) {
          const float inv_l2 = static_cast<float>(1.0 / std::sqrt(n2));
          float* dst_u = ablate_vecs.data() + static_cast<std::size_t>(ablate_count) * H;
          for (int d = 0; d < H; ++d) {
            const float v = dir[static_cast<std::size_t>(d)];
            dst_u[d] = std::isfinite(v) ? (v * inv_l2) : 0.0f;
          }
          ablate_betas[static_cast<std::size_t>(ablate_count)] = sp.ablate_beta;
          ablate_smasks[static_cast<std::size_t>(ablate_count)] = sp.stream_mask;
          const std::uint32_t bit = (1u << ablate_count);
          for (int l = l0; l <= l1; ++l) {
            ablate_layer_mask[static_cast<std::size_t>(l)] |= bit;
          }
          ++ablate_count;
        }
      }

      // 2. Additive / spherical steering (can pair with directional ablation on negative pins!)
      if (sp.strength == 0.0f) continue;

      const int n_layers = std::max(1, l1 - l0 + 1);
      // Off Policy K-Vector / Sculpt mode (`rms_distributed = true`):
      //   exact (alpha / |L|) * rms_l * sqrt(H) * v_l (unit-RMS `sp.vector` has sqrt(H)*v_unit!)
      // Default Affect Lab mode: spherical norm-preserving 0.28 / sqrt(|L|) * strength.
      const float per_layer_gain =
          sp.rms_distributed
              ? (sp.strength / static_cast<float>(n_layers))
              : ((0.28f / std::sqrt(static_cast<float>(n_layers))) * sp.strength);

      for (int l = l0; l <= l1; ++l) {
        // Negative scale flag (-1.0f) selects exact RMS-matched additive mode in gr_write_steer!
        // Preserve -1.0f if ANY rms_distributed spec touches layer `l` so Affect Lab + Sculpt compose.
        const auto li = static_cast<std::size_t>(l);
        active[li] = (active[li] < 0.0f || sp.rms_distributed) ? -1.0f : 1.0f;
        float* dst = combined.data() + li * SH;
        if (per_layer_sh) {
          const float* src = sp.vector.data() + li * SH;
          for (int s = 0; s < S; ++s) {
            if (((sp.stream_mask >> s) & 1u) == 0u) continue;
            for (int d = 0; d < H; ++d) {
              dst[static_cast<std::size_t>(s) * H + d] +=
                  per_layer_gain * src[static_cast<std::size_t>(s) * H + d];
            }
          }
        } else if (per_layer_h) {
          const float* src = sp.vector.data() + li * H;
          for (int s = 0; s < S; ++s) {
            if (((sp.stream_mask >> s) & 1u) == 0u) continue;
            for (int d = 0; d < H; ++d) {
              dst[static_cast<std::size_t>(s) * H + d] += per_layer_gain * src[d];
            }
          }
        } else if (full_stream) {
          for (int s = 0; s < S; ++s) {
            if (((sp.stream_mask >> s) & 1u) == 0u) continue;
            for (int d = 0; d < H; ++d) {
              dst[static_cast<std::size_t>(s) * H + d] +=
                  per_layer_gain * sp.vector[static_cast<std::size_t>(s) * H + d];
            }
          }
        } else {
          for (int s = 0; s < S; ++s) {
            if (((sp.stream_mask >> s) & 1u) == 0u) continue;
            for (int d = 0; d < H; ++d) {
              dst[static_cast<std::size_t>(s) * H + d] += per_layer_gain * sp.vector[d];
            }
          }
        }
      }
    }

    CUDA_CHECK(cudaMemcpyAsync(ws_.steer_vec_dev.p, combined.data(), combined.size() * 4,
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ws_.steer_scale_dev.p, active.data(), active.size() * 4,
                               cudaMemcpyHostToDevice, stream_));
    if (ablate_count > 0) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.ablate_vecs_dev.p, ablate_vecs.data(),
                                 static_cast<std::size_t>(ablate_count) * H * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ws_.ablate_betas_dev.p, ablate_betas.data(),
                                 static_cast<std::size_t>(ablate_count) * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ws_.ablate_smasks_dev.p, ablate_smasks.data(),
                                 static_cast<std::size_t>(ablate_count) * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws_.ablate_layer_mask_dev.p, ablate_layer_mask.data(),
                               ablate_layer_mask.size() * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const bool new_ablate = (ablate_count > 0);
    if (new_ablate != ws_.has_ablation_active) {
      ws_.has_ablation_active = new_ablate;
      decode_graph_exec_.reset();
      decode_graph_def_.reset();
      slab_decode_graphs_.reset();
      for (int i = 0; i < 9; ++i) {
        verify_graph_exec_[i].reset();
        verify_graph_def_[i].reset();
        slab_verify_graphs_[i].reset();
      }
    }
    bool any_active = new_ablate;
    for (float a : active) {
      if (a != 0.0f) {
        any_active = true;
        break;
      }
    }
    has_active_steering_ = any_active;
    // Invalidate live KV prefix cache so updated steering/ablation locks take effect immediately
    // on prefill even if the caller immediately re-sends the identical prompt!
    state_.cached_tokens.clear();
  }

  void set_control_brane(const ControlBraneConfig& cfg) override {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    decode_graph_exec_.reset();
    dflash_graph_exec_.reset();
    for (auto& g : verify_graph_exec_) g.reset();

    ws_.cb_layers.clear();
    const int L = weights_.cfg.layers;
    const int H = weights_.cfg.hidden;
    auto upload_buf = [&](const std::vector<float>& v) -> DeviceBuffer {
      if (v.empty()) return {};
      DeviceBuffer buf(v.size() * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(buf.p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream_));
      return buf;
    };
    for (const auto& lspec : cfg.layers) {
      if (lspec.layer < 0 || lspec.layer >= L) continue;
      if (std::fabs(lspec.layer_scale) < 1e-6f) continue;
      const int R = std::clamp<int>(lspec.rank, 0, 64);
      const bool has_ab = (R > 0 && lspec.A.size() == static_cast<std::size_t>(R) * H &&
                           lspec.B_T.size() == static_cast<std::size_t>(R) * H);
      const bool has_bias = (lspec.bias.size() == static_cast<std::size_t>(H));
      if (!has_ab && !has_bias) continue;
      ForwardWorkspace::ControlBraneLayerGpu gpu;
      gpu.layer = lspec.layer;
      gpu.rank = has_ab ? R : 0;
      gpu.nonlinear = lspec.nonlinear;
      gpu.layer_scale = lspec.layer_scale;
      gpu.max_rms_ratio = lspec.max_rms_ratio;
      gpu.gate_b = lspec.gate_b;
      if (lspec.mu.size() == static_cast<std::size_t>(H)) gpu.mu = upload_buf(lspec.mu);
      if (has_ab) {
        gpu.A = upload_buf(lspec.A);
        gpu.B_T = upload_buf(lspec.B_T);
        if (lspec.c.size() == static_cast<std::size_t>(R)) gpu.c = upload_buf(lspec.c);
      }
      if (has_bias) gpu.bias = upload_buf(lspec.bias);
      if (lspec.has_gate && lspec.gate_w.size() == static_cast<std::size_t>(H)) {
        gpu.gate_w = upload_buf(lspec.gate_w);
      }
      ws_.cb_layers.push_back(std::move(gpu));
    }
    const float gscale = ws_.cb_layers.empty() ? 0.0f : cfg.scale;
    if (ws_.cb_global_scale_dev.p != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.cb_global_scale_dev.p, &gscale, sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    has_active_control_brane_ = (!ws_.cb_layers.empty() && std::fabs(gscale) >= 1e-6f);
    state_.cached_tokens.clear();
  }

  void set_lexotomy(std::span<const LexotomyRule> rules) override {
    const std::int32_t n = static_cast<std::int32_t>(
        std::min<std::size_t>(rules.size(), static_cast<std::size_t>(ForwardWorkspace::kMaxLexRules)));
    std::vector<std::int32_t> ids(static_cast<std::size_t>(n));
    std::vector<float> biases(static_cast<std::size_t>(n));
    for (std::int32_t i = 0; i < n; ++i) {
      ids[static_cast<std::size_t>(i)] = rules[static_cast<std::size_t>(i)].token_id;
      biases[static_cast<std::size_t>(i)] = rules[static_cast<std::size_t>(i)].bias;
    }
    if (n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.lex_ids_dev.p, ids.data(), static_cast<std::size_t>(n) * 4,
                                 cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ws_.lex_biases_dev.p, biases.data(),
                                 static_cast<std::size_t>(n) * 4, cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws_.lex_count_dev.p, &n, 4, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    const bool new_lex = (n > 0);
    if (new_lex != ws_.has_lex_active) {
      ws_.has_lex_active = new_lex;
      decode_graph_exec_.reset();
      decode_graph_def_.reset();
      slab_decode_graphs_.reset();
      for (int i = 0; i < 9; ++i) {
        verify_graph_exec_[i].reset();
        verify_graph_def_[i].reset();
        slab_verify_graphs_[i].reset();
      }
    }
  }

  void set_neuron_lens_enabled(bool enabled) override {
    neuron_lens_enabled_ = enabled;
    spdlog::info("NeuronLens: {} (rs_loaded={})", enabled ? "ENABLED" : "DISABLED",
                 rs_lens_.loaded());
  }

  NeuronLensStatus load_rs_lens(const std::filesystem::path& path) override {
    rs_lens_.load(path, weights_.cfg.layers, weights_.cfg.hidden);
    neuron_lens_enabled_ = true;
    return rs_lens_.status(neuron_lens_enabled_);
  }

  void unload_rs_lens() override {
    rs_lens_.unload();
    spdlog::info("NeuronLens: R/S-lens pack unloaded (enabled={})", neuron_lens_enabled_);
  }

  NeuronLensStatus neuron_lens_status() const override {
    return rs_lens_.status(neuron_lens_enabled_);
  }

  LensProbeResult probe_lens(std::span<const std::int32_t> prompt, std::int32_t top_k) override {
    return probe_lens_ex(prompt, top_k, LensMode::Logit, /*hub_strip=*/false,
                         /*include_neurons=*/false, /*neuron_layer=*/-1, 0);
  }

  LensProbeResult probe_lens_ex(std::span<const std::int32_t> prompt, std::int32_t top_k,
                                LensMode mode, bool hub_strip, bool include_neurons,
                                std::int32_t neuron_layer,
                                std::int32_t max_units_per_depth) override {
    if (prompt.empty()) throw std::invalid_argument("probe_lens: prompt cannot be empty");
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden;
    const int V = cfg.vocab;
    const int D = ForwardWorkspace::kNumTaps;
    const int k = std::clamp(top_k, 1, std::min(32, V));

    const bool nl_active = neuron_lens_enabled_;
    const bool do_neurons = nl_active && include_neurons && max_units_per_depth > 0;
    const std::int32_t clamped_nl_layer =
        (neuron_layer >= 0) ? std::clamp(neuron_layer, 0, cfg.layers - 1) : -1;

    state_.reset(cfg, stream_);
    ws_.capture_lens_X = true;
    ws_.neuron_captures.clear();
    const std::int32_t n_tok = static_cast<std::int32_t>(prompt.size());
    for (std::int32_t p = 0; p < n_tok; p += opt_.prefill_chunk) {
      const std::int32_t n = std::min(opt_.prefill_chunk, n_tok - p);
      const bool is_last_chunk = (p + n >= n_tok);
      ws_.capture_neurons = do_neurons && is_last_chunk;
      ws_.capture_neuron_layer = clamped_nl_layer;
      forward_step(weights_, state_, ws_, prompt.data() + p, n, p, cublas_, stream_, &aux_);
    }
    ws_.capture_lens_X = false;
    ws_.capture_neurons = false;
    ws_.capture_neuron_layer = -1;
    state_.cached_tokens.assign(prompt.begin(), prompt.end());
    state_.pos = n_tok;

    // 1. Run standard final_mixer on all 4 captured tap depths (exact ground truth for Logit & D3).
    run_gr_read(cfg, weights_.final_mixer, static_cast<const float*>(ws_.tap_X_f32.p), D, false,
                ws_, cublas_, stream_);
    std::vector<std::uint16_t> final_mix_bf16(static_cast<std::size_t>(D) * H);
    CUDA_CHECK(cudaMemcpyAsync(final_mix_bf16.data(), ws_.mix.p, final_mix_bf16.size() * 2,
                               cudaMemcpyDeviceToHost, stream_));
    run_lm_head(weights_, ws_, static_cast<const __nv_bfloat16*>(ws_.mix.p), D,
                static_cast<float*>(ws_.logits.p), cublas_, stream_);

    std::vector<float> logit_lens_all(static_cast<std::size_t>(D) * V);
    std::vector<float> srms(static_cast<std::size_t>(D) * cfg.streams);
    std::vector<std::uint16_t> taps_bf16_h(static_cast<std::size_t>(D) * H);
    CUDA_CHECK(cudaMemcpyAsync(logit_lens_all.data(), ws_.logits.p, logit_lens_all.size() * 4,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(srms.data(), ws_.tap_stream_rms.p, srms.size() * 4,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(taps_bf16_h.data(), ws_.taps_bf16.p, taps_bf16_h.size() * 2,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto bf16_to_f = [](std::uint16_t b) noexcept -> float {
      const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    auto f_to_bf16 = [](float f) noexcept -> std::uint16_t {
      std::uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      const std::uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
      return static_cast<std::uint16_t>((u + r) >> 16);
    };

    // Measure live penultimate pre-lm_head RMS from D3 for exact R-lens RMS scaling!
    float d3_mix_rms = 1.0f;
    {
      double ss = 0.0;
      const std::uint16_t* row = final_mix_bf16.data() + static_cast<std::size_t>(D - 1) * H;
      for (int i = 0; i < H; ++i) {
        const double v = bf16_to_f(row[i]);
        ss += v * v;
      }
      d3_mix_rms = static_cast<float>(std::sqrt(ss / std::max(1, H) + 1e-12));
    }
    const float r_target_rms =
        (rs_lens_.loaded() && rs_lens_.final_rms() > 0.05f) ? rs_lens_.final_rms() : d3_mix_rms;

    auto compute_probs = [&](const float* lg) {
      float mx = lg[0];
      for (int i = 1; i < V; ++i) mx = std::max(mx, lg[i]);
      std::vector<float> pr(static_cast<std::size_t>(V));
      double sum = 0.0;
      for (int i = 0; i < V; ++i) {
        const float e = std::exp(lg[i] - mx);
        pr[static_cast<std::size_t>(i)] = e;
        sum += e;
      }
      const float inv = static_cast<float>(1.0 / std::max(sum, 1e-30));
      for (auto& v : pr) v *= inv;
      return pr;
    };

    auto topk_from_logits = [&](const float* lg, const std::vector<float>& pr, int kk) {
      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return pr[a] > pr[b]; });
      std::vector<LensTokenProb> out(static_cast<std::size_t>(kk));
      for (int i = 0; i < kk; ++i) {
        const int id = idx[static_cast<std::size_t>(i)];
        out[static_cast<std::size_t>(i)] = {id, pr[static_cast<std::size_t>(id)], lg[id]};
      }
      return out;
    };

    auto project_lm_batch = [&](const std::vector<float>& vecs, int M, int kk,
                                std::vector<std::vector<LensTokenProb>>& out_tk,
                                std::vector<float>* out_skew = nullptr,
                                std::vector<float>* out_ent = nullptr,
                                std::vector<float>* out_kl = nullptr,
                                const std::vector<float>* p_ref = nullptr) {
      out_tk.resize(static_cast<std::size_t>(M));
      if (out_skew) out_skew->assign(static_cast<std::size_t>(M), 0.0f);
      if (out_ent) out_ent->assign(static_cast<std::size_t>(M), 0.0f);
      if (out_kl) out_kl->assign(static_cast<std::size_t>(M), 0.0f);
      std::vector<std::uint16_t> bf16_buf(8ull * H);
      std::vector<float> lg_buf(8ull * V);
      for (int off = 0; off < M; off += 8) {
        const int b = std::min(8, M - off);
        for (int r = 0; r < b; ++r) {
          for (int i = 0; i < H; ++i) {
            bf16_buf[static_cast<std::size_t>(r) * H + i] =
                f_to_bf16(vecs[static_cast<std::size_t>(off + r) * H + i]);
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(ws_.mix.p, bf16_buf.data(),
                                   static_cast<std::size_t>(b) * H * 2, cudaMemcpyHostToDevice,
                                   stream_));
        run_lm_head(weights_, ws_, static_cast<const __nv_bfloat16*>(ws_.mix.p), b,
                    static_cast<float*>(ws_.logits.p), cublas_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(lg_buf.data(), ws_.logits.p,
                                   static_cast<std::size_t>(b) * V * 4, cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int r = 0; r < b; ++r) {
          const float* lg = lg_buf.data() + static_cast<std::size_t>(r) * V;
          const auto pr = compute_probs(lg);
          out_tk[static_cast<std::size_t>(off + r)] = topk_from_logits(lg, pr, kk);
          if (out_skew) {
            (*out_skew)[static_cast<std::size_t>(off + r)] =
                RSLensPack::vocab_skew(std::span<const float>(lg, static_cast<std::size_t>(V)));
          }
          if (out_ent || (out_kl && p_ref)) {
            double ent = 0.0, kl = 0.0;
            for (int i = 0; i < V; ++i) {
              const double pi = std::max<double>(pr[static_cast<std::size_t>(i)], 1e-12);
              ent -= pi * std::log(pi);
              if (p_ref) {
                const double pf = std::max<double>((*p_ref)[static_cast<std::size_t>(i)], 1e-12);
                kl += pf * std::log(pf / pi);
              }
            }
            if (out_ent) (*out_ent)[static_cast<std::size_t>(off + r)] = static_cast<float>(ent);
            if (out_kl && p_ref) {
              (*out_kl)[static_cast<std::size_t>(off + r)] = static_cast<float>(std::max(0.0, kl));
            }
          }
        }
      }
    };

    auto project_embed_batch = [&](const std::vector<float>& qs, int M, int kk,
                                   std::vector<std::vector<LensTokenProb>>& out_tk) {
      out_tk.resize(static_cast<std::size_t>(M));
      if (weights_.embed_dev_ptr == nullptr || M <= 0) return;
      LinearWeight emb_view;
      emb_view.format = WeightFormat::BF16;
      emb_view.data = weights_.embed_dev_ptr;
      emb_view.n = V;
      emb_view.k = H;
      std::vector<std::uint16_t> bf16_buf(8ull * H);
      std::vector<float> sc_buf(8ull * V);
      std::vector<int> idx(static_cast<std::size_t>(V));
      for (int off = 0; off < M; off += 8) {
        const int b = std::min(8, M - off);
        for (int r = 0; r < b; ++r) {
          for (int i = 0; i < H; ++i) {
            bf16_buf[static_cast<std::size_t>(r) * H + i] =
                f_to_bf16(qs[static_cast<std::size_t>(off + r) * H + i]);
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(ws_.mix.p, bf16_buf.data(),
                                   static_cast<std::size_t>(b) * H * 2, cudaMemcpyHostToDevice,
                                   stream_));
        linear_forward(static_cast<const __nv_bfloat16*>(ws_.mix.p), b, emb_view, ws_.logits.p,
                       /*out_f32=*/true, cublas_, ws_.dequant_ws.p, ws_.dequant_ws.bytes, stream_);
        CUDA_CHECK(cudaMemcpyAsync(sc_buf.data(), ws_.logits.p,
                                   static_cast<std::size_t>(b) * V * 4, cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int r = 0; r < b; ++r) {
          const float* sc = sc_buf.data() + static_cast<std::size_t>(r) * V;
          const float bias = rs_lens_.embed_mean_dot(std::span<const float>(
              qs.data() + static_cast<std::size_t>(off + r) * H, static_cast<std::size_t>(H)));
          // Subsample mean/std to convert centered footprint scores into clean z-softmax weights.
          double mean = 0.0, m2 = 0.0;
          int cnt = 0;
          for (int i = 0; i < V; i += 8) {
            mean += static_cast<double>(sc[i] - bias);
            ++cnt;
          }
          mean /= std::max(1, cnt);
          for (int i = 0; i < V; i += 8) {
            const double d = static_cast<double>(sc[i] - bias) - mean;
            m2 += d * d;
          }
          const double inv_std = 1.0 / std::sqrt(m2 / std::max(1, cnt) + 1e-8);
          std::iota(idx.begin(), idx.end(), 0);
          std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                            [&](int a, int b_id) { return sc[a] > sc[b_id]; });
          // Softmax over top-k z-scores for readable bar probabilities while keeping exact z-score in logit.
          std::vector<double> zs(static_cast<std::size_t>(kk));
          double zmax = -1e30;
          for (int i = 0; i < kk; ++i) {
            zs[static_cast<std::size_t>(i)] =
                (static_cast<double>(sc[idx[static_cast<std::size_t>(i)]] - bias) - mean) * inv_std;
            zmax = std::max(zmax, zs[static_cast<std::size_t>(i)]);
          }
          double sum = 0.0;
          for (int i = 0; i < kk; ++i) sum += std::exp(zs[static_cast<std::size_t>(i)] - zmax);
          std::vector<LensTokenProb> out(static_cast<std::size_t>(kk));
          for (int i = 0; i < kk; ++i) {
            const int id = idx[static_cast<std::size_t>(i)];
            const float p_val =
                static_cast<float>(std::exp(zs[static_cast<std::size_t>(i)] - zmax) /
                                   std::max(sum, 1e-30));
            out[static_cast<std::size_t>(i)] = {id, p_val,
                                                static_cast<float>(zs[static_cast<std::size_t>(i)])};
          }
          out_tk[static_cast<std::size_t>(off + r)] = std::move(out);
        }
      }
    };

    const auto p_final = compute_probs(logit_lens_all.data() + static_cast<std::size_t>(D - 1) * V);

    // 2. When Neuron Lens is enabled, compute BOTH R-lens and S-lens depth readouts for D0..D3!
    std::vector<std::vector<LensTokenProb>> r_depth_tk, s_depth_tk;
    std::vector<float> r_depth_ent, r_depth_kl;
    const bool use_rs = nl_active && rs_lens_.loaded();
    if (nl_active) {
      std::vector<float> r_vecs(static_cast<std::size_t>(D) * H);
      std::vector<float> s_qs(static_cast<std::size_t>(D) * H);
      std::vector<float> h_l(static_cast<std::size_t>(H));
      for (int d = 0; d < D; ++d) {
        const std::uint16_t* tap_row = taps_bf16_h.data() + static_cast<std::size_t>(d) * H;
        for (int i = 0; i < H; ++i) h_l[static_cast<std::size_t>(i)] = bf16_to_f(tap_row[i]);
        const int lay = ws_.tap_layers[d];
        if (d == D - 1) {
          // D3 R-lens uses exact post-final_mixer vector (with optional hub strip).
          const std::uint16_t* fm = final_mix_bf16.data() + static_cast<std::size_t>(d) * H;
          for (int i = 0; i < H; ++i) {
            r_vecs[static_cast<std::size_t>(d) * H + i] = bf16_to_f(fm[i]);
          }
        } else {
          rs_lens_.apply_r(lay, h_l,
                           std::span<float>(r_vecs.data() + static_cast<std::size_t>(d) * H,
                                            static_cast<std::size_t>(H)),
                           hub_strip, r_target_rms);
        }
        rs_lens_.apply_s(lay, h_l,
                         std::span<float>(s_qs.data() + static_cast<std::size_t>(d) * H,
                                          static_cast<std::size_t>(H)),
                         hub_strip, /*apply_metric=*/false);
      }
      if (use_rs) {
        project_lm_batch(r_vecs, D, k, r_depth_tk, nullptr, &r_depth_ent, &r_depth_kl, &p_final);
      }
      project_embed_batch(s_qs, D, k, s_depth_tk);
    }

    LensProbeResult res;
    res.prompt_tokens = n_tok;
    res.neuron_lens_enabled = nl_active;
    res.used_rs_lens = use_rs;
    res.hub_stripped = nl_active && hub_strip && use_rs;
    res.neuron_layer = clamped_nl_layer;
    const LensMode eff_mode = nl_active ? mode : LensMode::Logit;
    res.lens_mode = (eff_mode == LensMode::RLens)
                        ? "r_lens"
                        : ((eff_mode == LensMode::SLens) ? "s_lens" : "logit");
    res.depths.resize(static_cast<std::size_t>(D));

    for (int d = 0; d < D; ++d) {
      const float* lg = logit_lens_all.data() + static_cast<std::size_t>(d) * V;
      const auto pr = (d == D - 1) ? p_final : compute_probs(lg);
      double ent = 0.0, kl = 0.0;
      for (int i = 0; i < V; ++i) {
        const double pi = std::max<double>(pr[static_cast<std::size_t>(i)], 1e-12);
        const double pf = std::max<double>(p_final[static_cast<std::size_t>(i)], 1e-12);
        ent -= pi * std::log(pi);
        kl += pf * std::log(pf / pi);
      }
      auto logit_tk = topk_from_logits(lg, pr, k);
      auto& dr = res.depths[static_cast<std::size_t>(d)];
      dr.layer = ws_.tap_layers[d];
      dr.entropy = static_cast<float>(ent);
      dr.kl_to_final = static_cast<float>(std::max(0.0, kl));
      dr.stream_rms.assign(srms.begin() + d * cfg.streams, srms.begin() + (d + 1) * cfg.streams);
      float mean_rms = 0.f;
      for (float v : dr.stream_rms) mean_rms += v;
      dr.rms = dr.stream_rms.empty() ? 0.f : (mean_rms / static_cast<float>(dr.stream_rms.size()));

      if (nl_active) {
        dr.r_topk = (use_rs && d < static_cast<int>(r_depth_tk.size())) ? r_depth_tk[d] : logit_tk;
        if (d < static_cast<int>(s_depth_tk.size())) dr.s_topk = s_depth_tk[d];
      }
      if (eff_mode == LensMode::RLens && use_rs && d < static_cast<int>(r_depth_tk.size())) {
        dr.topk = r_depth_tk[d];
        if (d < D - 1) {
          dr.entropy = r_depth_ent[d];
          dr.kl_to_final = r_depth_kl[d];
        }
      } else if (eff_mode == LensMode::SLens && d < static_cast<int>(s_depth_tk.size())) {
        dr.topk = s_depth_tk[d];
      } else {
        dr.topk = std::move(logit_tk);
      }
    }

    // 3. Extract top-firing MLP / MoE / GDN / QSA Attention Neurons & project their exact write columns!
    if (do_neurons && !ws_.neuron_captures.empty()) {
      struct PendingUnit {
        NeuronUnitReport rep;
        std::vector<float> write_col;  // signed ±w_col [H]
      };
      std::vector<PendingUnit> pending;
      const int max_u = std::clamp(max_units_per_depth, 1, 24);
      const int k_attn = std::max(2, max_u / 3);
      const int k_shared = std::max(1, max_u / 4);
      const int k_moe = std::max(2, max_u - k_attn - k_shared);

      auto extract_linear_cols = [&](const LinearWeight& lw_proj,
                                     const std::vector<std::pair<int, int>>& col_poles)
          -> std::vector<float> {
        const int M = static_cast<int>(col_poles.size());
        if (M <= 0 || lw_proj.data == nullptr) return {};
        const int K_in = lw_proj.k;
        std::vector<std::uint16_t> onehot(static_cast<std::size_t>(M) * K_in, 0);
        const std::uint16_t pos1 = f_to_bf16(1.0f);
        const std::uint16_t neg1 = f_to_bf16(-1.0f);
        for (int m = 0; m < M; ++m) {
          const int col = col_poles[static_cast<std::size_t>(m)].first;
          if (col >= 0 && col < K_in) {
            onehot[static_cast<std::size_t>(m) * K_in + col] =
                (col_poles[static_cast<std::size_t>(m)].second >= 0) ? pos1 : neg1;
          }
        }
        DeviceBuffer x_dev(onehot.size() * 2);
        DeviceBuffer y_dev(static_cast<std::size_t>(M) * H * 4);
        CUDA_CHECK(cudaMemcpyAsync(x_dev.p, onehot.data(), onehot.size() * 2,
                                   cudaMemcpyHostToDevice, stream_));
        linear_forward(static_cast<const __nv_bfloat16*>(x_dev.p), M, lw_proj, y_dev.p,
                       /*out_f32=*/true, cublas_, ws_.dequant_ws.p, ws_.dequant_ws.bytes, stream_);
        std::vector<float> out(static_cast<std::size_t>(M) * H);
        CUDA_CHECK(cudaMemcpyAsync(out.data(), y_dev.p, out.size() * 4, cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return out;
      };

      for (const auto& cap : ws_.neuron_captures) {
        const int l = cap.layer;
        if (l < 0 || l >= cfg.layers) continue;
        const auto& lw = weights_.layers[static_cast<std::size_t>(l)];
        const std::string band = RSLensPack::depth_band(l, cfg.layers);

        // 3a. GDN / QSA Gated Attention Neurons ("L{l} a{c} +/-")
        if (!cap.attn_act_bf16.empty()) {
          const int dim = static_cast<int>(cap.attn_act_bf16.size());
          std::vector<std::pair<float, int>> scored;
          scored.reserve(static_cast<std::size_t>(dim));
          for (int c = 0; c < dim; ++c) {
            const float a = bf16_to_f(cap.attn_act_bf16[static_cast<std::size_t>(c)]);
            scored.push_back({std::abs(a), c});
          }
          const int take = std::min(k_attn, dim);
          std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
          std::vector<std::pair<int, int>> col_poles;
          col_poles.reserve(static_cast<std::size_t>(take));
          for (int i = 0; i < take; ++i) {
            const int c = scored[static_cast<std::size_t>(i)].second;
            const float a = bf16_to_f(cap.attn_act_bf16[static_cast<std::size_t>(c)]);
            col_poles.push_back({c, a >= 0.0f ? 1 : -1});
          }
          const auto& o_proj = cap.is_qsa ? lw.qsa.o_proj.view : lw.gdn.out_proj.view;
          const auto cols = extract_linear_cols(o_proj, col_poles);
          for (int i = 0; i < take; ++i) {
            const int c = col_poles[static_cast<std::size_t>(i)].first;
            const int pole = col_poles[static_cast<std::size_t>(i)].second;
            const float a = bf16_to_f(cap.attn_act_bf16[static_cast<std::size_t>(c)]);
            PendingUnit pu;
            pu.rep.layer = l;
            pu.rep.kind = cap.is_qsa ? "qsa_attn" : "gdn_attn";
            pu.rep.unit_id = "L" + std::to_string(l) + " a" + std::to_string(c) +
                             (pole >= 0 ? " +" : " −");
            pu.rep.depth_band = band;
            pu.rep.expert = -1;
            pu.rep.index = c;
            pu.rep.pole = pole;
            pu.rep.activation = a;
            pu.rep.router_weight = 1.0f;
            pu.write_col.assign(cols.begin() + static_cast<std::ptrdiff_t>(i) * H,
                                cols.begin() + static_cast<std::ptrdiff_t>(i + 1) * H);
            double n2 = 0.0;
            for (float v : pu.write_col) n2 += static_cast<double>(v) * v;
            pu.rep.write_norm = static_cast<float>(std::sqrt(n2));
            pu.rep.effect_size = std::abs(a) * pu.rep.write_norm;
            pending.push_back(std::move(pu));
          }
        }

        // 3b. MoE Routed Expert Neurons ("L{l} e{e} n{n} +/-")
        if (cap.is_moe && !cap.moe_act_bf16.empty() && !cap.moe_idx.empty()) {
          struct MoeCand {
            float score;
            int expert;
            int neuron;
            float act;
            float wt;
          };
          std::vector<MoeCand> cands;
          const int K = static_cast<int>(cap.moe_idx.size());
          const int I = cfg.moe_inter;
          cands.reserve(static_cast<std::size_t>(K) * I);
          for (int slot = 0; slot < K; ++slot) {
            const int e = cap.moe_idx[static_cast<std::size_t>(slot)];
            const float wt = cap.moe_wts[static_cast<std::size_t>(slot)];
            const std::uint16_t* row =
                cap.moe_act_bf16.data() + static_cast<std::size_t>(slot) * I;
            for (int n = 0; n < I; ++n) {
              const float a = bf16_to_f(row[static_cast<std::size_t>(n)]);
              cands.push_back({std::abs(a * wt), e, n, a, wt});
            }
          }
          const int take = std::min(k_moe, static_cast<int>(cands.size()));
          std::partial_sort(cands.begin(), cands.begin() + take, cands.end(),
                            [](const auto& a, const auto& b) { return a.score > b.score; });
          if (take > 0) {
            // Exact format-agnostic write-column extraction via 1-hot moe_down_combine (NVFP4/OQ3/VQ2/BF16)!
            std::vector<std::uint16_t> act_1hot(static_cast<std::size_t>(take) * I, 0);
            std::vector<std::int32_t> idx_1hot(static_cast<std::size_t>(take));
            std::vector<float> wts_1hot(static_cast<std::size_t>(take), 1.0f);
            const std::uint16_t pos1 = f_to_bf16(1.0f);
            const std::uint16_t neg1 = f_to_bf16(-1.0f);
            for (int i = 0; i < take; ++i) {
              idx_1hot[static_cast<std::size_t>(i)] = cands[static_cast<std::size_t>(i)].expert;
              const int n = cands[static_cast<std::size_t>(i)].neuron;
              act_1hot[static_cast<std::size_t>(i) * I + n] =
                  (cands[static_cast<std::size_t>(i)].act >= 0.0f) ? pos1 : neg1;
            }
            DeviceBuffer act_d(act_1hot.size() * 2);
            DeviceBuffer idx_d(idx_1hot.size() * 4);
            DeviceBuffer wts_d(wts_1hot.size() * 4);
            DeviceBuffer out_d(static_cast<std::size_t>(take) * H * 4);
            CUDA_CHECK(cudaMemcpyAsync(act_d.p, act_1hot.data(), act_1hot.size() * 2,
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(idx_d.p, idx_1hot.data(), idx_1hot.size() * 4,
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(wts_d.p, wts_1hot.data(), wts_1hot.size() * 4,
                                       cudaMemcpyHostToDevice, stream_));
            moe_down_combine(static_cast<const __nv_bfloat16*>(act_d.p),
                             static_cast<const std::int32_t*>(idx_d.p),
                             static_cast<const float*>(wts_d.p), lw.moe.view, take, /*top_k=*/1,
                             static_cast<float*>(out_d.p), stream_);
            std::vector<float> cols(static_cast<std::size_t>(take) * H);
            CUDA_CHECK(cudaMemcpyAsync(cols.data(), out_d.p, cols.size() * 4,
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int i = 0; i < take; ++i) {
              const auto& mc = cands[static_cast<std::size_t>(i)];
              const int pole = (mc.act >= 0.0f) ? 1 : -1;
              PendingUnit pu;
              pu.rep.layer = l;
              pu.rep.kind = "moe_expert";
              pu.rep.unit_id = "L" + std::to_string(l) + " e" + std::to_string(mc.expert) + " n" +
                               std::to_string(mc.neuron) + (pole >= 0 ? " +" : " −");
              pu.rep.depth_band = band;
              pu.rep.expert = mc.expert;
              pu.rep.index = mc.neuron;
              pu.rep.pole = pole;
              pu.rep.activation = mc.act;
              pu.rep.router_weight = mc.wt;
              pu.write_col.assign(cols.begin() + static_cast<std::ptrdiff_t>(i) * H,
                                  cols.begin() + static_cast<std::ptrdiff_t>(i + 1) * H);
              double n2 = 0.0;
              for (float v : pu.write_col) n2 += static_cast<double>(v) * v;
              pu.rep.write_norm = static_cast<float>(std::sqrt(n2));
              pu.rep.effect_size = std::abs(mc.act) * mc.wt * pu.rep.write_norm;
              pending.push_back(std::move(pu));
            }
          }
        }

        // 3c. Shared Expert or Dense MLP Neurons ("L{l} s n{n} +/-" or "L{l} n{n} +/-")
        if (!cap.mlp_act_bf16.empty()) {
          const int I = static_cast<int>(cap.mlp_act_bf16.size());
          const float sg =
              cap.has_shared ? (1.0f / (1.0f + std::exp(-cap.shared_gate_logit))) : 1.0f;
          std::vector<std::pair<float, int>> scored;
          scored.reserve(static_cast<std::size_t>(I));
          for (int n = 0; n < I; ++n) {
            const float a = bf16_to_f(cap.mlp_act_bf16[static_cast<std::size_t>(n)]);
            scored.push_back({std::abs(a), n});
          }
          const int take = std::min(cap.is_moe ? k_shared : (k_moe + k_shared), I);
          std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
          std::vector<std::pair<int, int>> col_poles;
          col_poles.reserve(static_cast<std::size_t>(take));
          for (int i = 0; i < take; ++i) {
            const int n = scored[static_cast<std::size_t>(i)].second;
            const float a = bf16_to_f(cap.mlp_act_bf16[static_cast<std::size_t>(n)]);
            col_poles.push_back({n, a >= 0.0f ? 1 : -1});
          }
          const auto& d_proj =
              cap.is_moe ? lw.moe.shared_down_proj.view : lw.dense_mlp.down_proj.view;
          const auto cols = extract_linear_cols(d_proj, col_poles);
          for (int i = 0; i < take; ++i) {
            const int n = col_poles[static_cast<std::size_t>(i)].first;
            const int pole = col_poles[static_cast<std::size_t>(i)].second;
            const float a = bf16_to_f(cap.mlp_act_bf16[static_cast<std::size_t>(n)]);
            PendingUnit pu;
            pu.rep.layer = l;
            pu.rep.kind = cap.is_moe ? "shared_mlp" : "dense_mlp";
            pu.rep.unit_id = "L" + std::to_string(l) + (cap.is_moe ? " s n" : " n") +
                             std::to_string(n) + (pole >= 0 ? " +" : " −");
            pu.rep.depth_band = band;
            pu.rep.expert = -1;
            pu.rep.index = n;
            pu.rep.pole = pole;
            pu.rep.activation = a;
            pu.rep.router_weight = sg;
            pu.write_col.assign(cols.begin() + static_cast<std::ptrdiff_t>(i) * H,
                                cols.begin() + static_cast<std::ptrdiff_t>(i + 1) * H);
            double n2 = 0.0;
            for (float v : pu.write_col) n2 += static_cast<double>(v) * v;
            pu.rep.write_norm = static_cast<float>(std::sqrt(n2));
            pu.rep.effect_size = std::abs(a) * sg * pu.rep.write_norm;
            pending.push_back(std::move(pu));
          }
        }
      }

      if (!pending.empty()) {
        const int M = static_cast<int>(pending.size());
        std::vector<float> r_vecs(static_cast<std::size_t>(M) * H);
        std::vector<float> s_qs(static_cast<std::size_t>(M) * H);
        for (int m = 0; m < M; ++m) {
          rs_lens_.apply_r(pending[static_cast<std::size_t>(m)].rep.layer,
                           pending[static_cast<std::size_t>(m)].write_col,
                           std::span<float>(r_vecs.data() + static_cast<std::size_t>(m) * H,
                                            static_cast<std::size_t>(H)),
                           hub_strip, r_target_rms);
          rs_lens_.apply_s(pending[static_cast<std::size_t>(m)].rep.layer,
                           pending[static_cast<std::size_t>(m)].write_col,
                           std::span<float>(s_qs.data() + static_cast<std::size_t>(m) * H,
                                            static_cast<std::size_t>(H)),
                           hub_strip, /*apply_metric=*/false);
        }
        std::vector<std::vector<LensTokenProb>> r_tk, s_tk;
        std::vector<float> skews;
        const int uk = std::min(5, k);
        project_lm_batch(r_vecs, M, uk, r_tk, &skews);
        project_embed_batch(s_qs, M, uk, s_tk);
        res.units.reserve(static_cast<std::size_t>(M));
        for (int m = 0; m < M; ++m) {
          auto rep = std::move(pending[static_cast<std::size_t>(m)].rep);
          rep.vocab_skew = skews[static_cast<std::size_t>(m)];
          rep.write_r = std::move(r_tk[static_cast<std::size_t>(m)]);
          if (m < static_cast<int>(s_tk.size())) {
            rep.write_s = std::move(s_tk[static_cast<std::size_t>(m)]);
          }
          res.units.push_back(std::move(rep));
        }
        std::stable_sort(res.units.begin(), res.units.end(), [](const auto& a, const auto& b) {
          if (a.layer != b.layer) return a.layer < b.layer;
          return a.effect_size > b.effect_size;
        });
      }
    }
    ws_.neuron_captures.clear();
    return res;
  }

  VectorDecodeResult decode_vector_rs(std::span<const float> vec, std::int32_t layer,
                                      std::int32_t top_k, bool hub_strip) override {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden;
    const int V = cfg.vocab;
    const int k = std::clamp(top_k, 1, std::min(32, V));
    const int l = std::clamp(layer, 0, cfg.layers - 1);
    if (static_cast<int>(vec.size()) != H) {
      throw std::invalid_argument("decode_vector_rs: vector length must equal hidden_size");
    }

    auto f_to_bf16 = [](float f) noexcept -> std::uint16_t {
      std::uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      const std::uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
      return static_cast<std::uint16_t>((u + r) >> 16);
    };

    std::vector<float> neg_vec(static_cast<std::size_t>(H));
    for (int i = 0; i < H; ++i) neg_vec[static_cast<std::size_t>(i)] = -vec[static_cast<std::size_t>(i)];

    const float target_rms =
        (rs_lens_.loaded() && rs_lens_.final_rms() > 0.05f) ? rs_lens_.final_rms() : 1.0f;

    std::vector<float> r_pair(2ull * H);
    std::vector<float> s_pair(2ull * H);
    rs_lens_.apply_r(l, vec, std::span<float>(r_pair.data(), H), hub_strip, target_rms);
    rs_lens_.apply_r(l, neg_vec, std::span<float>(r_pair.data() + H, H), hub_strip, target_rms);
    rs_lens_.apply_s(l, vec, std::span<float>(s_pair.data(), H), hub_strip, false);
    rs_lens_.apply_s(l, neg_vec, std::span<float>(s_pair.data() + H, H), hub_strip, false);

    auto run_proj = [&](const std::vector<float>& pair, const LinearWeight& w,
                        bool is_embed) -> std::pair<std::vector<LensTokenProb>, std::vector<LensTokenProb>> {
      std::vector<std::uint16_t> bf16_buf(2ull * H);
      for (std::size_t i = 0; i < 2ull * H; ++i) bf16_buf[i] = f_to_bf16(pair[i]);
      CUDA_CHECK(cudaMemcpyAsync(ws_.mix.p, bf16_buf.data(), bf16_buf.size() * 2,
                                 cudaMemcpyHostToDevice, stream_));
      if (!is_embed) {
        run_lm_head(weights_, ws_, static_cast<const __nv_bfloat16*>(ws_.mix.p), 2,
                    static_cast<float*>(ws_.logits.p), cublas_, stream_);
      } else {
        linear_forward(static_cast<const __nv_bfloat16*>(ws_.mix.p), 2, w, ws_.logits.p,
                       /*out_f32=*/true, cublas_, ws_.dequant_ws.p, ws_.dequant_ws.bytes, stream_);
      }
      std::vector<float> lg(2ull * V);
      CUDA_CHECK(cudaMemcpyAsync(lg.data(), ws_.logits.p, lg.size() * 4, cudaMemcpyDeviceToHost,
                                 stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::vector<int> idx(static_cast<std::size_t>(V));
      auto extract = [&](int r) {
        const float* row = lg.data() + static_cast<std::size_t>(r) * V;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return row[a] > row[b]; });
        float mx = row[idx[0]];
        double sum = 0.0;
        if (!is_embed) {
          for (int i = 0; i < V; ++i) sum += std::exp(static_cast<double>(row[i] - mx));
        } else {
          for (int i = 0; i < k; ++i) sum += std::exp(static_cast<double>(row[idx[i]] - mx));
        }
        std::vector<LensTokenProb> out(static_cast<std::size_t>(k));
        for (int i = 0; i < k; ++i) {
          const int id = idx[static_cast<std::size_t>(i)];
          out[static_cast<std::size_t>(i)] = {
              id, static_cast<float>(std::exp(static_cast<double>(row[id] - mx)) / std::max(sum, 1e-30)),
              row[id]};
        }
        return out;
      };
      return {extract(0), extract(1)};
    };

    VectorDecodeResult res;
    res.layer = l;
    res.used_rs_lens = rs_lens_.loaded();
    res.hub_stripped = hub_strip && rs_lens_.loaded();
    auto [rp, rn] = run_proj(r_pair, weights_.lm_head.view, false);
    res.r_pos = std::move(rp);
    res.r_neg = std::move(rn);
    if (weights_.embed_dev_ptr != nullptr) {
      LinearWeight emb_view;
      emb_view.format = WeightFormat::BF16;
      emb_view.data = weights_.embed_dev_ptr;
      emb_view.n = V;
      emb_view.k = H;
      auto [sp, sn] = run_proj(s_pair, emb_view, true);
      res.s_pos = std::move(sp);
      res.s_neg = std::move(sn);
    }
    return res;
  }

  // RAII guard: temporarily suspends BOTH additive steering and directional ablation during
  // residual/trajectory extraction so concept vectors stay uncontaminated while global locks run!
  struct SuspendSteeringGuard {
    ForwardWorkspace& ws;
    cudaStream_t stream;
    std::vector<float> saved_steer_scale;
    std::vector<std::uint32_t> saved_ablate_mask;
    float saved_cb_scale = 0.0f;

    SuspendSteeringGuard(ForwardWorkspace& workspace, int num_layers, cudaStream_t s)
        : ws(workspace),
          stream(s),
          saved_steer_scale(static_cast<std::size_t>(num_layers), 0.0f),
          saved_ablate_mask(static_cast<std::size_t>(num_layers), 0u) {
      if (ws.steer_scale_dev.p != nullptr && !saved_steer_scale.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(saved_steer_scale.data(), ws.steer_scale_dev.p,
                                   saved_steer_scale.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemsetAsync(ws.steer_scale_dev.p, 0,
                                   saved_steer_scale.size() * sizeof(float), stream));
      }
      if (ws.ablate_layer_mask_dev.p != nullptr && !saved_ablate_mask.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(saved_ablate_mask.data(), ws.ablate_layer_mask_dev.p,
                                   saved_ablate_mask.size() * sizeof(std::uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemsetAsync(ws.ablate_layer_mask_dev.p, 0,
                                   saved_ablate_mask.size() * sizeof(std::uint32_t), stream));
      }
      if (ws.cb_global_scale_dev.p != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(&saved_cb_scale, ws.cb_global_scale_dev.p, sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemsetAsync(ws.cb_global_scale_dev.p, 0, sizeof(float), stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    ~SuspendSteeringGuard() {
      if (ws.steer_scale_dev.p != nullptr && !saved_steer_scale.empty()) {
        (void)cudaMemcpyAsync(ws.steer_scale_dev.p, saved_steer_scale.data(),
                              saved_steer_scale.size() * sizeof(float), cudaMemcpyHostToDevice,
                              stream);
      }
      if (ws.ablate_layer_mask_dev.p != nullptr && !saved_ablate_mask.empty()) {
        (void)cudaMemcpyAsync(ws.ablate_layer_mask_dev.p, saved_ablate_mask.data(),
                              saved_ablate_mask.size() * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice, stream);
      }
      if (ws.cb_global_scale_dev.p != nullptr) {
        (void)cudaMemcpyAsync(ws.cb_global_scale_dev.p, &saved_cb_scale, sizeof(float),
                              cudaMemcpyHostToDevice, stream);
      }
      (void)cudaStreamSynchronize(stream);
    }
  };

  TrajectoryResult extract_trajectory(std::span<const std::int32_t> prompt) override {
    if (prompt.empty()) throw std::invalid_argument("extract_trajectory: prompt cannot be empty");
    const auto& cfg = weights_.cfg;
    const std::int32_t T = std::min<std::int32_t>(static_cast<std::int32_t>(prompt.size()),
                                                  opt_.prefill_chunk);
    const int L = cfg.layers;
    const int H = cfg.hidden;
    SuspendSteeringGuard steer_guard(ws_, L, stream_);

    state_.reset(cfg, stream_);
    DeviceBuffer traj_dev(static_cast<std::size_t>(L) * T * H * 2);
    DeviceBuffer emb_dev(static_cast<std::size_t>(T) * H * 2);
    ws_.traj_layer_mix_dev = static_cast<__nv_bfloat16*>(traj_dev.p);
    ws_.traj_stride_T = T;

    prepare_step_inputs(weights_, state_, ws_, prompt.data(), T, 0, stream_);
    // Capture exact input embeddings [T, H] BF16 before layer 0 modifies ws.X!
    embed_gather(weights_.embed_dev_ptr, static_cast<const std::int32_t*>(ws_.tokens_dev.p), T, H,
                 1, cfg.vocab, static_cast<float*>(ws_.gr_up_f32.p),
                 static_cast<__nv_bfloat16*>(emb_dev.p), stream_);
    forward_body(weights_, state_, ws_, T, 0, /*is_decode_graph=*/false, /*all_token_logits=*/false,
                 cublas_, stream_, &aux_);
    ws_.traj_layer_mix_dev = nullptr;
    ws_.traj_stride_T = 0;

    // Also compute final_mixer(X_{L-1}) for ALL T positions into ws_.mix [T, H] BF16!
    run_gr_read(cfg, weights_.final_mixer, static_cast<const float*>(ws_.X.p), T, false, ws_,
                cublas_, stream_);

    TrajectoryResult res;
    res.tokens = T;
    res.layers = L;
    res.hidden = H;
    res.layer_mix_bf16.resize(static_cast<std::size_t>(L) * T * H);
    res.final_mix_bf16.resize(static_cast<std::size_t>(T) * H);
    res.embed_bf16.resize(static_cast<std::size_t>(T) * H);
    CUDA_CHECK(cudaMemcpyAsync(res.layer_mix_bf16.data(), traj_dev.p,
                               res.layer_mix_bf16.size() * 2, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(res.final_mix_bf16.data(), ws_.mix.p,
                               res.final_mix_bf16.size() * 2, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(res.embed_bf16.data(), emb_dev.p,
                               res.embed_bf16.size() * 2, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_.cached_tokens.assign(prompt.begin(), prompt.begin() + T);
    state_.pos = T;
    return res;
  }

  std::vector<float> extract_residual(std::span<const std::int32_t> prompt,
                                      std::int32_t layer) override {
    if (prompt.empty()) throw std::invalid_argument("extract_residual: prompt cannot be empty");
    const auto& cfg = weights_.cfg;
    SuspendSteeringGuard steer_guard(ws_, cfg.layers, stream_);
    state_.reset(cfg, stream_);
    ws_.extract_layer = std::clamp(layer, 0, cfg.layers - 1);
    const std::int32_t n_tok = static_cast<std::int32_t>(prompt.size());
    for (std::int32_t p = 0; p < n_tok; p += opt_.prefill_chunk) {
      const std::int32_t n = std::min(opt_.prefill_chunk, n_tok - p);
      forward_step(weights_, state_, ws_, prompt.data() + p, n, p, cublas_, stream_, &aux_);
    }
    ws_.extract_layer = -1;
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(cfg.hidden));
    CUDA_CHECK(cudaMemcpyAsync(raw.data(), ws_.extract_buf.p, raw.size() * 2, cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::vector<float> out(static_cast<std::size_t>(cfg.hidden));
    for (int i = 0; i < cfg.hidden; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(raw[static_cast<std::size_t>(i)]) << 16;
      std::memcpy(&out[static_cast<std::size_t>(i)], &bits, 4);
    }
    return out;
  }

  std::vector<float> extract_all_residuals(std::span<const std::int32_t> prompt) override {
    if (prompt.empty()) throw std::invalid_argument("extract_all_residuals: prompt cannot be empty");
    const auto& cfg = weights_.cfg;
    SuspendSteeringGuard steer_guard(ws_, cfg.layers, stream_);
    state_.reset(cfg, stream_);
    ws_.capture_all_layers = true;
    const std::int32_t n_tok = static_cast<std::int32_t>(prompt.size());
    for (std::int32_t p = 0; p < n_tok; p += opt_.prefill_chunk) {
      const std::int32_t n = std::min(opt_.prefill_chunk, n_tok - p);
      forward_step(weights_, state_, ws_, prompt.data() + p, n, p, cublas_, stream_, &aux_);
    }
    ws_.capture_all_layers = false;
    state_.cached_tokens.assign(prompt.begin(), prompt.end());
    state_.pos = n_tok;
    const std::size_t total = static_cast<std::size_t>(cfg.layers) * cfg.stream_hidden();
    std::vector<float> out(total);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), ws_.all_layers_X.p, total * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
  }

  double score_sequence_nll(std::span<const std::int32_t> tokens,
                            std::int32_t start_pos) override {
    const auto& cfg = weights_.cfg;
    const std::int32_t N = static_cast<std::int32_t>(tokens.size());
    if (N < 2) throw std::invalid_argument("score_sequence_nll: need at least 2 tokens");
    start_pos = std::clamp(start_pos, 1, N - 1);
    if (N > opt_.max_ctx) throw std::invalid_argument("score_sequence_nll: sequence exceeds max_ctx");

    auto log_softmax_nll = [&](const float* lg, std::int32_t target_id) -> double {
      float mx = lg[0];
      for (int i = 1; i < cfg.vocab; ++i) mx = std::max(mx, lg[i]);
      double sum = 0.0;
      for (int i = 0; i < cfg.vocab; ++i) sum += std::exp(static_cast<double>(lg[i] - mx));
      return -(static_cast<double>(lg[target_id] - mx) - std::log(std::max(sum, 1e-30)));
    };

    state_.reset(cfg, stream_);
    // 1. Prefill prefix tokens[0 .. start_pos - 1] -> logits[0] predicts tokens[start_pos]!
    for (std::int32_t p = 0; p < start_pos; p += opt_.prefill_chunk) {
      const std::int32_t n = std::min(opt_.prefill_chunk, start_pos - p);
      forward_step(weights_, state_, ws_, tokens.data() + p, n, p, cublas_, stream_, &aux_);
    }

    std::vector<float> logits_h(static_cast<std::size_t>(8) * cfg.vocab);
    CUDA_CHECK(cudaMemcpyAsync(logits_h.data(), ws_.logits.p,
                               static_cast<std::size_t>(cfg.vocab) * 4, cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    double total_nll = log_softmax_nll(logits_h.data(), tokens[static_cast<std::size_t>(start_pos)]);
    int count = 1;

    // 2. Score remaining targets in fast CUDA-graphed MoE-deduplicated T<=8 verify batches!
    std::int32_t pos = start_pos;
    while (pos < N - 1) {
      const std::int32_t batch_n = std::min<std::int32_t>(8, (N - 1) - pos);
      if (batch_n == 1) {
        run_decode_one(tokens[static_cast<std::size_t>(pos)], pos);
        CUDA_CHECK(cudaMemcpyAsync(logits_h.data(), ws_.logits.p,
                                   static_cast<std::size_t>(cfg.vocab) * 4, cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        total_nll += log_softmax_nll(logits_h.data(), tokens[static_cast<std::size_t>(pos + 1)]);
        count += 1;
        pos += 1;
      } else {
        run_verify_batch(tokens.data() + pos, batch_n, pos);
        CUDA_CHECK(cudaMemcpyAsync(logits_h.data(), ws_.logits.p,
                                   static_cast<std::size_t>(batch_n) * cfg.vocab * 4,
                                   cudaMemcpyDeviceToHost, stream_));
        // Commit GDN & PLE state across `batch_n` tokens so next batch sees exact recurrent state!
        state_.commit_gdn_replay(cfg, batch_n, stream_);
        for (std::size_t pi = 0; pi < state_.ple.size(); ++pi) {
          ple_commit_state(static_cast<__nv_bfloat16*>(state_.ple[pi].conv_state.p),
                           static_cast<const __nv_bfloat16*>(ws_.ple_c.p), batch_n,
                           cfg.hidden, cfg.streams, cfg.ple_conv_taps, cfg.ple_conv_dilation,
                           stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int i = 0; i < batch_n; ++i) {
          total_nll += log_softmax_nll(logits_h.data() + static_cast<std::size_t>(i) * cfg.vocab,
                                       tokens[static_cast<std::size_t>(pos + i + 1)]);
          count += 1;
        }
        pos += batch_n;
      }
    }
    state_.reset(cfg, stream_);  // leave state clean for next generation
    return total_nll / static_cast<double>(std::max(1, count));
  }

  DecisionBatchResult score_decision_batch(std::span<const std::int32_t> prefix_tokens,
                                           const std::vector<DecisionQuestionTokens>& questions,
                                           bool reuse_prefix = true) override {
    const auto& cfg = weights_.cfg;
    if (questions.empty()) {
      throw std::invalid_argument("score_decision_batch: questions must not be empty");
    }
    const std::int32_t P = static_cast<std::int32_t>(prefix_tokens.size());
    for (std::size_t i = 0; i < questions.size(); ++i) {
      const std::int32_t total_len =
          P + static_cast<std::int32_t>(questions[i].suffix_tokens.size());
      if (total_len < 1) {
        throw std::invalid_argument("score_decision_batch: empty prompt for question " +
                                    std::to_string(i));
      }
      if (total_len > opt_.max_ctx) {
        throw std::invalid_argument("score_decision_batch: question " + std::to_string(i) +
                                    " exceeds max_ctx (" + std::to_string(total_len) + " > " +
                                    std::to_string(opt_.max_ctx) + ")");
      }
    }

    auto extract_logits = [&](const float* lg,
                              const std::vector<std::vector<std::int32_t>>& opt_ids)
        -> DecisionQuestionLogits {
      DecisionQuestionLogits out;
      float mx = lg[0];
      for (int v = 1; v < cfg.vocab; ++v) {
        if (lg[v] > mx) mx = lg[v];
      }
      double sum = 0.0;
      for (int v = 0; v < cfg.vocab; ++v) {
        sum += std::exp(static_cast<double>(lg[v] - mx));
      }
      out.full_logsumexp =
          static_cast<float>(static_cast<double>(mx) + std::log(std::max(sum, 1e-300)));
      out.option_logits.resize(opt_ids.size(), -1e30f);
      for (std::size_t k = 0; k < opt_ids.size(); ++k) {
        double omx = -std::numeric_limits<double>::infinity();
        for (std::int32_t tid : opt_ids[k]) {
          if (tid >= 0 && tid < cfg.vocab) omx = std::max(omx, static_cast<double>(lg[tid]));
        }
        if (std::isfinite(omx)) {
          double osum = 0.0;
          for (std::int32_t tid : opt_ids[k]) {
            if (tid >= 0 && tid < cfg.vocab) osum += std::exp(static_cast<double>(lg[tid]) - omx);
          }
          out.option_logits[k] = static_cast<float>(omx + std::log(std::max(osum, 1e-300)));
        }
      }
      return out;
    };

    DecisionBatchResult res;
    res.prefix_tokens = P;
    res.questions.resize(questions.size());
    std::vector<float> logits_h(static_cast<std::size_t>(cfg.vocab));

    struct PrewarmPauseGuard {
      const Weights& w;
      explicit PrewarmPauseGuard(const Weights& weights) : w(weights) {
        for (const auto& p : w.ples) p.pause_prewarm();
      }
      ~PrewarmPauseGuard() {
        for (const auto& p : w.ples) p.resume_prewarm();
      }
    } prewarm_pause_guard(weights_);

    const auto run_chunks = [&](const std::int32_t* data, std::int32_t count, std::int32_t pos0,
                                bool feed_dflash, bool capture_ring,
                                std::span<const std::int32_t> full_prefix) {
      std::int32_t off = 0;
      while (off < count) {
        const std::int32_t cur_pos = pos0 + off;
        std::int32_t step_n = std::min(opt_.prefill_chunk, count - off);
        if (capture_ring && prefix_cache_.enabled()) {
          const std::int32_t next_b =
              ((cur_pos / PrefixRingCache::kBlockTokens) + 1) * PrefixRingCache::kBlockTokens;
          if (next_b <= pos0 + count && next_b < cur_pos + step_n) {
            step_n = next_b - cur_pos;
          }
        }
        forward_step(weights_, state_, ws_, data + off, step_n, cur_pos, cublas_, stream_, &aux_);
        if (feed_dflash && weights_.dflash.loaded) {
          dflash_materialize_context(weights_, state_, ws_, step_n, cur_pos, cublas_, stream_,
                                     can_overlap_dflash_proj(weights_, ws_, step_n, &aux_), step_n);
        } else if (feed_dflash && weights_.dmtp.loaded) {
          dmtp_materialize_context(weights_, state_, ws_, step_n, cur_pos, cublas_, stream_, false);
        }
        off += step_n;
        const std::int32_t new_pos = pos0 + off;
        if (capture_ring && prefix_cache_.enabled() &&
            (new_pos % PrefixRingCache::kBlockTokens) == 0) {
          prefix_cache_.capture_boundary(
              full_prefix.subspan(0, static_cast<std::size_t>(new_pos)), state_, cfg, stream_);
        }
        if (capture_ring) {
          emit_tap_device(TapPhase::Prefill, data[static_cast<std::size_t>(off - 1)], new_pos,
                          0, 0, 0);
        }
      }
    };

    // Align checkpoint cut to 16 tokens so K4V4 16-tok BMS blocks AND QSA 4-tok indexer blocks
    // below `P_snap` are 100% finalized and never modified by suffixes starting at `pos = P_snap`.
    const std::int32_t P_snap = (reuse_prefix && P >= 16) ? ((P / 16) * 16) : 0;

    if (P_snap > 0) {
      const auto tp0 = std::chrono::steady_clock::now();

      // 1. Check live KV reuse (<= P_snap) and BLAKE3 HugePage PrefixRingCache reuse.
      std::int32_t live_reuse = 0;
      if (!state_.cached_tokens.empty() &&
          static_cast<std::int32_t>(state_.cached_tokens.size()) <= P_snap) {
        bool match = true;
        for (std::size_t i = 0; i < state_.cached_tokens.size(); ++i) {
          if (state_.cached_tokens[i] != prefix_tokens[i]) {
            match = false;
            break;
          }
        }
        if (match) live_reuse = static_cast<std::int32_t>(state_.cached_tokens.size());
      }

      std::int32_t ring_hit = 0;
      std::vector<std::int32_t> probe;
      if (prefix_cache_.enabled() && P_snap >= PrefixRingCache::kBlockTokens) {
        probe.assign(prefix_tokens.begin(), prefix_tokens.begin() + P_snap);
        probe.push_back(0);  // allow lookup_longest to match up to exact P_snap
        ring_hit = std::min(P_snap, prefix_cache_.lookup_longest(probe));
      }

      std::int32_t reuse = 0;
      bool restored_from_ring = false;
      if (live_reuse > 0 && live_reuse >= ring_hit) {
        reuse = live_reuse;
      } else if (ring_hit > 0) {
        lookup_.reset();
        dflash_supp_set_.clear();
        dflash_supp_list_.clear();
        if (weights_.dflash.loaded || weights_.dmtp.loaded) {
          const std::int32_t z = 0;
          CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_supp_count.p, &z, 4, cudaMemcpyHostToDevice, stream_));
        }
        reuse = prefix_cache_.restore_prefix(probe, ring_hit, state_, cfg, stream_);
        restored_from_ring = (reuse > 0);
      }
      if (reuse == 0) {
        state_.reset(cfg, stream_);
        lookup_.reset();
        dflash_supp_set_.clear();
        dflash_supp_list_.clear();
        if (weights_.dflash.loaded || weights_.dmtp.loaded) {
          const std::int32_t z = 0;
          CUDA_CHECK(cudaMemcpyAsync(ws_.dflash_supp_count.p, &z, 4, cudaMemcpyHostToDevice, stream_));
        }
      }
      res.reused_prefix_tokens = reuse;
      if (restored_from_ring) {
        register_dflash_supp_tokens(prefix_tokens.subspan(0, static_cast<std::size_t>(P_snap)));
      } else if (reuse < P_snap) {
        register_dflash_supp_tokens(prefix_tokens.subspan(static_cast<std::size_t>(reuse),
                                                          static_cast<std::size_t>(P_snap - reuse)));
      }

      if (reuse < P_snap) {
        run_chunks(prefix_tokens.data() + reuse, P_snap - reuse, reuse,
                   /*feed_dflash=*/true, /*capture_ring=*/true,
                   prefix_tokens.subspan(0, static_cast<std::size_t>(P_snap)));
      }

      // 2. Snapshot recurrent (GDN + PLE) and ephemeral QSA rings at `P_snap`.
      GdnPleSnapshot rec_snap = state_.snapshot_recurrent(stream_);
      const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
      std::size_t ephem_bytes = 0;
      if (state_.sidecar) {
        ephem_bytes = state_.sidecar->ephemeral_bytes_all();
      } else {
        for (const auto& qs : state_.qsa) {
          ephem_bytes += kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
        }
      }
      std::vector<std::uint8_t> qsa_ephem(ephem_bytes);
      if (ephem_bytes > 0) {
        if (state_.sidecar) {
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          state_.sidecar->copy_ephemeral_all(qsa_ephem.data(), /*to_host=*/true);
        } else {
          std::uint8_t* qp = qsa_ephem.data();
          for (const auto& qs : state_.qsa) {
            const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
            kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, qp, /*to_host=*/true,
                                        stream_);
            qp += nb;
          }
        }
      }
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      res.prefix_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

      auto restore_ephem = [&]() {
        state_.restore_recurrent(rec_snap, stream_);
        if (ephem_bytes > 0) {
          if (state_.sidecar) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            state_.sidecar->copy_ephemeral_all(qsa_ephem.data(), /*to_host=*/false);
          } else {
            std::uint8_t* qp = qsa_ephem.data();
            for (auto& qs : state_.qsa) {
              const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
              kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, qp, /*to_host=*/false,
                                          stream_);
              qp += nb;
            }
          }
        }
        state_.pos = P_snap;
      };

      // 3. Score every question independently from the shared `P_snap` prefix!
      const auto tq0 = std::chrono::steady_clock::now();
      std::vector<std::int32_t> tail;
      const std::int32_t prefix_rem = P - P_snap;
      for (std::size_t i = 0; i < questions.size(); ++i) {
        if (i > 0) restore_ephem();
        const auto& suf = questions[i].suffix_tokens;
        tail.clear();
        tail.reserve(static_cast<std::size_t>(prefix_rem) + suf.size());
        if (prefix_rem > 0) {
          tail.insert(tail.end(), prefix_tokens.begin() + P_snap, prefix_tokens.end());
        }
        tail.insert(tail.end(), suf.begin(), suf.end());
        if (tail.empty()) {
          throw std::invalid_argument("score_decision_batch: question " + std::to_string(i) +
                                      " has empty suffix");
        }
        run_chunks(tail.data(), static_cast<std::int32_t>(tail.size()), P_snap,
                   /*feed_dflash=*/false, /*capture_ring=*/false, {});
        CUDA_CHECK(cudaMemcpyAsync(logits_h.data(), ws_.logits.p,
                                   static_cast<std::size_t>(cfg.vocab) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        res.questions[i] = extract_logits(logits_h.data(), questions[i].option_token_ids);
        res.question_tokens += static_cast<std::int32_t>(suf.size());
      }
      res.questions_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();

      // 4. Leave KV/recurrent state cleanly restored at `P_snap` so immediate follow-up
      //    `/v1/decisions` OR `/v1/chat/completions` calls on this context reuse `P_snap`!
      restore_ephem();
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      state_.cached_tokens.assign(prefix_tokens.begin(), prefix_tokens.begin() + P_snap);
      state_.pos = P_snap;
    } else {
      // Uncached / short-prefix path: score each question cleanly from position 0.
      const auto tq0 = std::chrono::steady_clock::now();
      std::vector<std::int32_t> full;
      for (std::size_t i = 0; i < questions.size(); ++i) {
        state_.reset(cfg, stream_);
        full.clear();
        full.reserve(static_cast<std::size_t>(P) + questions[i].suffix_tokens.size());
        full.insert(full.end(), prefix_tokens.begin(), prefix_tokens.end());
        full.insert(full.end(), questions[i].suffix_tokens.begin(),
                    questions[i].suffix_tokens.end());
        run_chunks(full.data(), static_cast<std::int32_t>(full.size()), 0,
                   /*feed_dflash=*/false, /*capture_ring=*/false, {});
        CUDA_CHECK(cudaMemcpyAsync(logits_h.data(), ws_.logits.p,
                                   static_cast<std::size_t>(cfg.vocab) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        res.questions[i] = extract_logits(logits_h.data(), questions[i].option_token_ids);
        res.question_tokens += static_cast<std::int32_t>(questions[i].suffix_tokens.size());
      }
      res.questions_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
      state_.reset(cfg, stream_);
    }

    if (prefix_cache_.enabled()) prefix_cache_.flush_async();
    return res;
  }

  PeakDecodeResult decode_patchscope(std::span<const std::int32_t> prefix_ids,
                                     std::int32_t placeholder_id,
                                     std::span<const std::int32_t> suffix_ids,
                                     std::span<const float> residual_vec,
                                     std::int32_t inject_block = 4,
                                     std::int32_t max_new_tokens = 8,
                                     float patch_scale = 1.0f, float patch_blend = 1.0f,
                                     std::span<const std::int32_t> stop_ids = {},
                                     std::int32_t newline_id = -1,
                                     std::int32_t think_open_id = -1) override {
    PeakDecodeResult res{};
    const auto& cfg = weights_.cfg;
    const std::int32_t H = cfg.hidden;
    const std::int32_t V = cfg.vocab;
    const std::int32_t P = static_cast<std::int32_t>(prefix_ids.size());
    const std::int32_t S = static_cast<std::int32_t>(suffix_ids.size());
    if (static_cast<std::int32_t>(residual_vec.size()) != H || P <= 0 || max_new_tokens <= 0) {
      return res;
    }

    // Normalize input residual to exact unit-RMS so per-stream RMS matching causes zero norm shock.
    std::vector<float> unit_v(static_cast<std::size_t>(H), 0.0f);
    double sq = 0.0;
    for (std::int32_t i = 0; i < H; ++i) {
      const float raw = residual_vec[static_cast<std::size_t>(i)];
      const float v = std::isfinite(raw) ? raw : 0.0f;
      unit_v[static_cast<std::size_t>(i)] = v;
      sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float rms = std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + 1e-8f);
    const float inv_rms = 1.0f / rms;
    for (float& v : unit_v) v *= inv_rms;
    CUDA_CHECK(cudaMemcpyAsync(ws_.patch_vec_dev.p, unit_v.data(),
                               static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyHostToDevice,
                               stream_));

    // RAII guard: suppress live ITAP/IXEN/ITOK taps, disable steering, directional ablation, &
    // lexotomy, pause PLE prewarm, and guarantee `ws_.active_patch` is cleared on any exit path.
    struct ProbeGuard {
      const Weights& w;
      ForwardWorkspace& ws;
      TapStreamer* taps;
      bool& suppress_flag;
      cudaStream_t stream;
      bool prev_suppress = false;
      bool prev_tap_sup = false;
      std::vector<float> saved_steer_scale;
      std::vector<std::uint32_t> saved_ablate_mask;
      std::int32_t saved_lex_count = 0;

      ProbeGuard(const Weights& weights, ForwardWorkspace& workspace, TapStreamer* ts,
                 bool& sup_flag, int num_layers, cudaStream_t s)
          : w(weights),
            ws(workspace),
            taps(ts),
            suppress_flag(sup_flag),
            stream(s),
            prev_suppress(sup_flag),
            saved_steer_scale(static_cast<std::size_t>(num_layers), 0.0f),
            saved_ablate_mask(static_cast<std::size_t>(num_layers), 0u) {
        suppress_flag = true;
        if (taps) {
          prev_tap_sup = taps->suppressed();
          taps->set_suppressed(true);
        }
        for (const auto& p : w.ples) p.pause_prewarm();
        if (ws.steer_scale_dev.p != nullptr && !saved_steer_scale.empty()) {
          CUDA_CHECK(cudaMemcpyAsync(saved_steer_scale.data(), ws.steer_scale_dev.p,
                                     saved_steer_scale.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemsetAsync(ws.steer_scale_dev.p, 0,
                                     saved_steer_scale.size() * sizeof(float), stream));
        }
        if (ws.ablate_layer_mask_dev.p != nullptr && !saved_ablate_mask.empty()) {
          CUDA_CHECK(cudaMemcpyAsync(saved_ablate_mask.data(), ws.ablate_layer_mask_dev.p,
                                     saved_ablate_mask.size() * sizeof(std::uint32_t),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemsetAsync(ws.ablate_layer_mask_dev.p, 0,
                                     saved_ablate_mask.size() * sizeof(std::uint32_t), stream));
        }
        if (ws.lex_count_dev.p != nullptr) {
          CUDA_CHECK(cudaMemcpyAsync(&saved_lex_count, ws.lex_count_dev.p, sizeof(std::int32_t),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemsetAsync(ws.lex_count_dev.p, 0, sizeof(std::int32_t), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }

      ~ProbeGuard() {
        ws.active_patch = {};
        if (ws.steer_scale_dev.p != nullptr && !saved_steer_scale.empty()) {
          (void)cudaMemcpyAsync(ws.steer_scale_dev.p, saved_steer_scale.data(),
                                saved_steer_scale.size() * sizeof(float), cudaMemcpyHostToDevice,
                                stream);
        }
        if (ws.ablate_layer_mask_dev.p != nullptr && !saved_ablate_mask.empty()) {
          (void)cudaMemcpyAsync(ws.ablate_layer_mask_dev.p, saved_ablate_mask.data(),
                                saved_ablate_mask.size() * sizeof(std::uint32_t),
                                cudaMemcpyHostToDevice, stream);
        }
        if (ws.lex_count_dev.p != nullptr) {
          (void)cudaMemcpyAsync(ws.lex_count_dev.p, &saved_lex_count, sizeof(std::int32_t),
                                cudaMemcpyHostToDevice, stream);
        }
        (void)cudaStreamSynchronize(stream);
        for (const auto& p : w.ples) p.resume_prewarm();
        if (taps) taps->set_suppressed(prev_tap_sup);
        suppress_flag = prev_suppress;
      }
    } guard(weights_, ws_, taps_.get(), suppress_taps_, cfg.layers, stream_);

    const std::int32_t total_needed = P + 1 + S + max_new_tokens + 8;
    const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
    const std::int32_t P_snap = (!state_.slab && P >= 16) ? ((P / 16) * 16) : 0;
    state_.flush_gdn_pending(cfg, stream_);

    auto restore_selfie_ephem = [&]() {
      if (!selfie_snap_valid_ || P_snap <= 0) return;
      state_.restore_recurrent(selfie_rec_snap_, stream_);
      if (!selfie_qsa_ephem_.empty()) {
        if (state_.sidecar) {
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          state_.sidecar->copy_ephemeral_all(selfie_qsa_ephem_.data(), /*to_host=*/false);
        } else {
          std::uint8_t* qp = selfie_qsa_ephem_.data();
          for (auto& qs : state_.qsa) {
            const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
            kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, qp, /*to_host=*/false,
                                        stream_);
            qp += nb;
          }
        }
      }
      state_.pos = P_snap;
    };

    const auto tp0 = std::chrono::steady_clock::now();
    const bool exact_hit =
        selfie_snap_valid_ && P_snap > 0 && state_.pos == P_snap &&
        static_cast<std::int32_t>(state_.cached_tokens.size()) == P_snap &&
        static_cast<std::int32_t>(selfie_prefix_tokens_.size()) == P_snap &&
        std::equal(state_.cached_tokens.begin(), state_.cached_tokens.end(), prefix_ids.begin()) &&
        std::equal(selfie_prefix_tokens_.begin(), selfie_prefix_tokens_.end(), prefix_ids.begin());

    if (exact_hit) {
      state_.ensure_capacity(total_needed);
      res.reused_prefix = true;
    } else {
      state_.reset(cfg, stream_);
      state_.ensure_capacity(total_needed);
      if (P_snap > 0) {
        for (std::int32_t off = 0; off < P_snap; off += opt_.prefill_chunk) {
          const std::int32_t n = std::min(opt_.prefill_chunk, P_snap - off);
          forward_step(weights_, state_, ws_, prefix_ids.data() + off, n, off, cublas_, stream_,
                       &aux_);
        }
        selfie_rec_snap_ = state_.snapshot_recurrent(stream_);
        std::size_t ephem_bytes = 0;
        if (state_.sidecar) {
          ephem_bytes = state_.sidecar->ephemeral_bytes_all();
        } else {
          for (const auto& qs : state_.qsa) {
            ephem_bytes += kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
          }
        }
        selfie_qsa_ephem_.resize(ephem_bytes);
        if (ephem_bytes > 0) {
          if (state_.sidecar) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            state_.sidecar->copy_ephemeral_all(selfie_qsa_ephem_.data(), /*to_host=*/true);
          } else {
            std::uint8_t* qp = selfie_qsa_ephem_.data();
            for (const auto& qs : state_.qsa) {
              const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
              kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, qp, /*to_host=*/true,
                                          stream_);
              qp += nb;
            }
          }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        selfie_prefix_tokens_.assign(prefix_ids.begin(), prefix_ids.begin() + P_snap);
        selfie_snap_valid_ = true;
      } else {
        selfie_snap_valid_ = false;
        selfie_prefix_tokens_.clear();
      }
      res.reused_prefix = false;
    }
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    const auto td0 = std::chrono::steady_clock::now();
    // Run any uncached prefix remainder + single patched placeholder + suffix tokens.
    const std::int32_t prefix_rem = P - P_snap;
    std::vector<std::int32_t> tail;
    tail.reserve(static_cast<std::size_t>(prefix_rem) + 1 + static_cast<std::size_t>(S));
    if (prefix_rem > 0) {
      tail.insert(tail.end(), prefix_ids.begin() + P_snap, prefix_ids.end());
    }
    tail.push_back(placeholder_id);
    if (S > 0) {
      tail.insert(tail.end(), suffix_ids.begin(), suffix_ids.end());
    }

    const std::int32_t T_tail = static_cast<std::int32_t>(tail.size());
    std::int32_t cur_pos = P_snap;
    if (T_tail <= opt_.prefill_chunk) {
      ws_.active_patch.block_idx = std::clamp(inject_block, -1, cfg.layers - 1);
      ws_.active_patch.tok_slot = prefix_rem;
      ws_.active_patch.d_unit_vec = static_cast<const float*>(ws_.patch_vec_dev.p);
      ws_.active_patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
      ws_.active_patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);
      forward_step(weights_, state_, ws_, tail.data(), T_tail, cur_pos, cublas_, stream_, &aux_);
      ws_.active_patch = {};
      cur_pos += T_tail;
    } else {
      // Fallback for unusually long suffix: run prefix_rem, then patched placeholder, then suffix.
      for (std::int32_t off = 0; off < prefix_rem; off += opt_.prefill_chunk) {
        const std::int32_t n = std::min(opt_.prefill_chunk, prefix_rem - off);
        forward_step(weights_, state_, ws_, prefix_ids.data() + P_snap + off, n, cur_pos, cublas_,
                     stream_, &aux_);
        cur_pos += n;
      }
      ws_.active_patch.block_idx = std::clamp(inject_block, -1, cfg.layers - 1);
      ws_.active_patch.tok_slot = 0;
      ws_.active_patch.d_unit_vec = static_cast<const float*>(ws_.patch_vec_dev.p);
      ws_.active_patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
      ws_.active_patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);
      forward_step(weights_, state_, ws_, &placeholder_id, 1, cur_pos, cublas_, stream_, &aux_);
      ws_.active_patch = {};
      cur_pos += 1;
      for (std::int32_t off = 0; off < S; off += opt_.prefill_chunk) {
        const std::int32_t n = std::min(opt_.prefill_chunk, S - off);
        forward_step(weights_, state_, ws_, suffix_ids.data() + off, n, cur_pos, cublas_, stream_,
                     &aux_);
        cur_pos += n;
      }
    }

    // Greedy short concept phrase decode (banning thinking tags, stopping on stop_ids or newline).
    std::vector<float> logits_h(static_cast<std::size_t>(V));
    auto pick_greedy = [&]() -> std::int32_t {
      CUDA_CHECK(cudaMemcpyAsync(logits_h.data(), ws_.logits.p,
                                 static_cast<std::size_t>(V) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      if (think_open_id >= 0 && think_open_id < V) {
        logits_h[static_cast<std::size_t>(think_open_id)] = -1e30f;
      }
      std::int32_t best = 0;
      float best_v = logits_h[0];
      for (std::int32_t v = 1; v < V; ++v) {
        if (logits_h[static_cast<std::size_t>(v)] > best_v) {
          best_v = logits_h[static_cast<std::size_t>(v)];
          best = v;
        }
      }
      return best;
    };
    auto is_stop = [&](std::int32_t tok) -> bool {
      for (std::int32_t s : stop_ids) {
        if (tok == s) return true;
      }
      return false;
    };

    res.token_ids.reserve(static_cast<std::size_t>(max_new_tokens));
    std::int32_t next_tok = pick_greedy();
    for (std::int32_t step = 0; step < max_new_tokens; ++step) {
      if (is_stop(next_tok) ||
          (newline_id >= 0 && next_tok == newline_id && !res.token_ids.empty())) {
        break;
      }
      res.token_ids.push_back(next_tok);
      if (step + 1 >= max_new_tokens) break;
      run_decode_one(next_tok, cur_pos);
      ++cur_pos;
      next_tok = pick_greedy();
    }

    // Restore cached SelfIE prefix state cleanly so the next hover probe hits cache in <1 ms!
    if (selfie_snap_valid_ && P_snap > 0) {
      restore_selfie_ephem();
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      state_.cached_tokens = selfie_prefix_tokens_;
      state_.cached_vision_images.clear();
      state_.rope_delta = 0;
      state_.pos = P_snap;
    } else {
      state_.reset(cfg, stream_);
    }

    const auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return res;
  }

  void set_loop_beta(float beta) override {
    loop_beta_host_ = beta;
    if (ws_.loop_beta_dev.p != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.loop_beta_dev.p, &beta, sizeof(float), cudaMemcpyHostToDevice,
                                 stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
  }

  void set_loop_gate(std::int32_t pass_idx, std::span<const float> params) override {
    if (state_.loop_passes <= 1 || ws_.loop_gate_params.p == nullptr) {
      throw std::invalid_argument("set_loop_gate: model was not initialized with loop_passes > 1");
    }
    if (pass_idx < 0 || pass_idx >= state_.loop_passes - 1) {
      throw std::invalid_argument("set_loop_gate: pass_idx out of range");
    }
    if (static_cast<std::int64_t>(params.size()) != ws_.loop_gate_stride) {
      throw std::invalid_argument("set_loop_gate: unexpected parameter vector size");
    }
    float* dst = static_cast<float*>(ws_.loop_gate_params.p) +
                 static_cast<std::int64_t>(pass_idx) * ws_.loop_gate_stride;
    CUDA_CHECK(cudaMemcpyAsync(dst, params.data(), params.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    const std::int32_t on = 1;
    CUDA_CHECK(cudaMemcpyAsync(ws_.loop_gate_active_dev.p, &on, sizeof(on), cudaMemcpyHostToDevice,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    loop_has_gate_ = true;
  }

  void clear_loop_gate() override {
    loop_has_gate_ = false;
    if (ws_.loop_gate_active_dev.p != nullptr) {
      const std::int32_t off = 0;
      CUDA_CHECK(cudaMemcpyAsync(ws_.loop_gate_active_dev.p, &off, sizeof(off),
                                 cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
  }

  void load_loop_gate_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("load_loop_gate_file: cannot open " + path.string());
    const std::size_t bytes = static_cast<std::size_t>(in.tellg());
    const std::size_t n_trans = static_cast<std::size_t>(std::max(0, state_.loop_passes - 1));
    const std::size_t need_bytes = n_trans * static_cast<std::size_t>(ws_.loop_gate_stride) * 4;
    if (bytes < need_bytes) {
      throw std::runtime_error("load_loop_gate_file: file smaller than expected " +
                               std::to_string(need_bytes) + " bytes");
    }
    in.seekg(0, std::ios::beg);
    std::vector<float> buf(n_trans * static_cast<std::size_t>(ws_.loop_gate_stride));
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(need_bytes));
    for (std::size_t p = 0; p < n_trans; ++p) {
      set_loop_gate(static_cast<std::int32_t>(p),
                    std::span<const float>(buf.data() + p * ws_.loop_gate_stride,
                                           static_cast<std::size_t>(ws_.loop_gate_stride)));
    }
  }

  LoopStats loop_stats() const override {
    LoopStats st;
    st.loop_passes = state_.loop_passes;
    st.loop_start = state_.loop_start;
    st.loop_end = state_.loop_end;
    st.loop_beta = loop_beta_host_;
    st.has_gate = loop_has_gate_;
    st.has_adapter = weights_.loop_adapter.loaded();
    st.loop_cd_omega =
        weights_.loop_adapter.loaded() ? weights_.loop_adapter.config().loop_cd_omega : 0.0f;
    st.gate_rank = ws_.loop_gate_rank;
    st.gate_params_per_pass = static_cast<std::int32_t>(ws_.loop_gate_stride);
    if (state_.loop_passes > 1 && weights_.cfg.has_moe() && ws_.loop_moe_idx_p0.p != nullptr) {
      const int L = weights_.cfg.layers;
      const int K = weights_.cfg.top_k;
      std::vector<std::int32_t> p0(static_cast<std::size_t>(L) * K);
      std::vector<std::int32_t> p1(static_cast<std::size_t>(L) * K);
      CUDA_CHECK(cudaMemcpy(p0.data(), ws_.loop_moe_idx_p0.p, p0.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(p1.data(), ws_.loop_moe_idx_p1.p, p1.size() * 4, cudaMemcpyDeviceToHost));
      int diff = 0, total = 0;
      for (int l = state_.loop_start; l <= state_.loop_end; ++l) {
        for (int k = 0; k < K; ++k) {
          const int e1 = p1[static_cast<std::size_t>(l) * K + k];
          bool found = false;
          for (int j = 0; j < K; ++j) {
            if (p0[static_cast<std::size_t>(l) * K + j] == e1) { found = true; break; }
          }
          if (!found) ++diff;
          ++total;
        }
      }
      st.expert_reroute_rate = total > 0 ? (static_cast<double>(diff) / static_cast<double>(total)) : 0.0;
    }
    return st;
  }

  PrefixCacheStats prefix_cache_stats() const override { return prefix_cache_.stats(); }

  static LoraStateInfo to_lora_state_info(const LoraInfo& src) {
    LoraStateInfo out;
    out.loaded = src.loaded;
    out.active = src.active;
    out.path = src.path;
    out.name = src.name;
    out.base_model = src.base_model;
    out.mode = (src.mode == LoraMode::Merge) ? "merge" : "runtime";
    out.dtype = (src.storage == LoraStorage::FP8)
                    ? "fp8"
                    : (src.storage == LoraStorage::BF16 ? "bf16" : "auto");
    out.rank = src.rank;
    out.alpha = src.alpha;
    out.peft_scaling = src.peft_scaling;
    out.scale = src.scale;
    out.num_attn_adapters = src.num_attn_adapters;
    out.num_moe_adapters = src.num_moe_adapters;
    out.vram_bytes = src.vram_bytes;
    out.load_ms = src.load_ms;
    out.live_scale_supported = src.live_scale_supported;
    out.error = src.error;
    return out;
  }

  void reset_all_graphs() {
    decode_graph_exec_.reset();
    decode_graph_def_.reset();
    dflash_graph_exec_.reset();
    dflash_graph_def_.reset();
    slab_decode_graphs_.reset();
    for (int i = 0; i < 9; ++i) {
      verify_graph_exec_[i].reset();
      verify_graph_def_[i].reset();
      slab_verify_graphs_[i].reset();
    }
  }

  void update_lora_prefix_tag() {
    std::string tag;
    if (weights_.merged_lora_info.loaded && weights_.merged_lora_info.active) {
      tag = "lora:merge:" + weights_.merged_lora_info.path + ":" +
            std::to_string(weights_.merged_lora_info.scale);
    } else if (lora_ && lora_->is_active()) {
      tag = "lora:rt:" + lora_->info().path + ":" + std::to_string(lora_->scale());
    }
    prefix_cache_.set_variant_tag(tag);
  }

  LoraStateInfo set_lora(const LoraLoadRequest& req) override {
    if (req.path.empty()) {
      return clear_lora();
    }
    if (weights_.merged_lora_info.loaded) {
      throw std::runtime_error(
          "Cannot hot-swap LoRA while a merged LoRA is active; reload Qwen4 instead");
    }
    if (req.mode == "merge") {
      throw std::runtime_error("Merge mode LoRA requires reloading Qwen4 with lora_mode=merge");
    }

    const LoraStorage req_storage = (req.dtype == "fp8")
                                        ? LoraStorage::FP8
                                        : (req.dtype == "bf16" ? LoraStorage::BF16
                                                               : LoraStorage::Auto);
    // Fast path: identical adapter & storage already loaded -> live 4-byte scale update (0 recapture).
    if (lora_ && lora_->info().path == req.path.string() &&
        lora_->info().storage == req_storage) {
      return set_lora_scale(req.scale);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (aux_.stream) CUDA_CHECK(cudaStreamSynchronize(aux_.stream));

    LoraControl lc;
    lc.path = req.path;
    lc.scale = req.scale;
    lc.mode = LoraMode::Runtime;
    lc.storage = req_storage;

    // Build replacement adapter BEFORE dropping the old one so failed loads leave state intact.
    auto fresh = std::make_unique<LoraRuntime>(weights_.cfg, lc, opt_.prefill_chunk, stream_);
    reset_all_graphs();
    lora_ = std::move(fresh);
    ws_.lora = lora_.get();
    opt_.lora_path = req.path;
    opt_.lora_scale = req.scale;
    opt_.lora_mode = "runtime";
    opt_.lora_dtype = req.dtype.empty() ? "auto" : req.dtype;
    state_.cached_tokens.clear();
    update_lora_prefix_tag();
    return to_lora_state_info(lora_->info());
  }

  LoraStateInfo set_lora_scale(float scale) override {
    if (weights_.merged_lora_info.loaded) {
      throw std::runtime_error(
          "Live LoRA scale slider is unavailable in merge mode; switch to runtime mode or reload");
    }
    opt_.lora_scale = scale;
    if (!lora_) return {};
    lora_->set_scale(scale, stream_);
    state_.cached_tokens.clear();
    update_lora_prefix_tag();
    return to_lora_state_info(lora_->info());
  }

  LoraStateInfo clear_lora() override {
    if (weights_.merged_lora_info.loaded) {
      throw std::runtime_error(
          "Cannot unload a merged LoRA in place; reload Qwen4 without lora_path");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (aux_.stream) CUDA_CHECK(cudaStreamSynchronize(aux_.stream));
    if (lora_) {
      reset_all_graphs();
      ws_.lora = nullptr;
      lora_.reset();
    }
    opt_.lora_path.clear();
    state_.cached_tokens.clear();
    update_lora_prefix_tag();
    return {};
  }

  LoraStateInfo get_lora() const override {
    if (weights_.merged_lora_info.loaded) {
      return to_lora_state_info(weights_.merged_lora_info);
    }
    if (lora_) {
      return to_lora_state_info(lora_->info());
    }
    return {};
  }

  void set_external_tap_sink(const ExternalTapSink* sink) override {
    if (sink) {
      ext_tap_sink_ = *sink;
      has_ext_tap_sink_ = true;
    } else {
      ext_tap_sink_ = {};
      has_ext_tap_sink_ = false;
    }
  }

  RuntimeTelemetry runtime_telemetry() const override {
    RuntimeTelemetry t;
    t.kv_used_tokens = state_.pos;
    t.kv_max_tokens = state_.max_ctx;
    t.effective_temp = last_eff_temp_host_;
    if (primary_dev_ >= 0) {
      int prev = -1;
      (void)cudaGetDevice(&prev);
      if (cudaSetDevice(primary_dev_) == cudaSuccess) {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
          t.primary_vram_used_bytes = total_b - free_b;
        }
      }
      if (prev >= 0) (void)cudaSetDevice(prev);
    }
    if (state_.sidecar) {
      t.sidecar_vram_used_bytes = state_.sidecar->sidecar_vram_bytes();
    }
    return t;
  }

  std::vector<float> project_lm_head_f32(std::span<const float> vecs_f32,
                                         std::int32_t count) override {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden;
    const int V = cfg.vocab;
    if (count <= 0 || static_cast<std::size_t>(count) * static_cast<std::size_t>(H) > vecs_f32.size()) {
      return {};
    }
    auto f_to_bf16 = [](float f) noexcept -> std::uint16_t {
      std::uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      const std::uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
      return static_cast<std::uint16_t>((u + r) >> 16);
    };
    std::vector<float> out(static_cast<std::size_t>(count) * static_cast<std::size_t>(V));
    std::vector<std::uint16_t> bf16_buf(8ull * static_cast<std::size_t>(H));
    for (int off = 0; off < count; off += 8) {
      const int b = std::min(8, count - off);
      for (int m = 0; m < b; ++m) {
        const float* src = vecs_f32.data() + static_cast<std::size_t>(off + m) * H;
        for (int i = 0; i < H; ++i) {
          bf16_buf[static_cast<std::size_t>(m) * H + i] = f_to_bf16(src[i]);
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(ws_.mix.p, bf16_buf.data(),
                                 static_cast<std::size_t>(b) * H * 2, cudaMemcpyHostToDevice,
                                 stream_));
      run_lm_head(weights_, ws_, static_cast<const __nv_bfloat16*>(ws_.mix.p), b,
                  static_cast<float*>(ws_.logits.p), cublas_, stream_);
      CUDA_CHECK(cudaMemcpyAsync(out.data() + static_cast<std::size_t>(off) * V, ws_.logits.p,
                                 static_cast<std::size_t>(b) * V * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return out;
  }

  std::vector<LensTokenProb> project_embed_topk_f32(std::span<const float> vec_f32,
                                                    std::int32_t top_k) override {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden;
    const int V = cfg.vocab;
    if (static_cast<int>(vec_f32.size()) != H || weights_.embed_dev_ptr == nullptr) return {};
    const int k = std::clamp(top_k, 1, std::min(64, V));
    auto f_to_bf16 = [](float f) noexcept -> std::uint16_t {
      std::uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      const std::uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
      return static_cast<std::uint16_t>((u + r) >> 16);
    };
    std::vector<std::uint16_t> bf16_buf(static_cast<std::size_t>(H));
    for (int i = 0; i < H; ++i) bf16_buf[static_cast<std::size_t>(i)] = f_to_bf16(vec_f32[i]);
    CUDA_CHECK(cudaMemcpyAsync(ws_.mix.p, bf16_buf.data(), static_cast<std::size_t>(H) * 2,
                               cudaMemcpyHostToDevice, stream_));
    LinearWeight emb_view;
    emb_view.format = WeightFormat::BF16;
    emb_view.data = weights_.embed_dev_ptr;
    emb_view.n = V;
    emb_view.k = H;
    linear_forward(static_cast<const __nv_bfloat16*>(ws_.mix.p), 1, emb_view, ws_.logits.p, true,
                   cublas_, ws_.dequant_ws.p, ws_.dequant_ws.bytes, stream_);
    std::vector<float> row(static_cast<std::size_t>(V));
    CUDA_CHECK(cudaMemcpyAsync(row.data(), ws_.logits.p, static_cast<std::size_t>(V) * 4,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::vector<int> idx(static_cast<std::size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return row[a] > row[b]; });
    const float mx = row[idx[0]];
    double sum = 0.0;
    for (int i = 0; i < k; ++i) sum += std::exp(static_cast<double>(row[idx[i]] - mx));
    std::vector<LensTokenProb> out(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
      const int id = idx[static_cast<std::size_t>(i)];
      out[static_cast<std::size_t>(i)] = {
          id, static_cast<float>(std::exp(static_cast<double>(row[id] - mx)) / std::max(sum, 1e-30)),
          row[id]};
    }
    return out;
  }

  PerturbedEvalResult eval_perturbed(std::span<const std::int32_t> prompt,
                                     std::int32_t src_layer, std::int32_t dst_layer,
                                     std::int32_t tok_slot, std::span<const float> delta_vec,
                                     float scale, bool all_positions, bool want_logits) override {
    if (prompt.empty()) throw std::invalid_argument("eval_perturbed: prompt cannot be empty");
    const auto& cfg = weights_.cfg;
    const int L = cfg.layers;
    const int H = cfg.hidden;
    const int V = cfg.vocab;
    const std::int32_t T =
        std::min<std::int32_t>(static_cast<std::int32_t>(prompt.size()), opt_.prefill_chunk);
    const std::int32_t slot = std::clamp(tok_slot, 0, T - 1);
    const std::int32_t dst_l = std::clamp(dst_layer, 0, L - 1);
    const std::int32_t src_l = std::clamp(src_layer, -1, L - 1);

    SuspendSteeringGuard steer_guard(ws_, L, stream_);
    struct PatchResetGuard {
      ForwardWorkspace& ws;
      ~PatchResetGuard() {
        ws.active_patch = {};
        ws.traj_layer_mix_dev = nullptr;
        ws.traj_stride_T = 0;
      }
    } pguard{ws_};

    if (!delta_vec.empty() && static_cast<int>(delta_vec.size()) == H && scale != 0.0f) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.patch_vec_dev.p, delta_vec.data(),
                                 static_cast<std::size_t>(H) * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
      ws_.active_patch.block_idx = src_l;
      ws_.active_patch.tok_slot = slot;
      ws_.active_patch.d_unit_vec = static_cast<const float*>(ws_.patch_vec_dev.p);
      ws_.active_patch.scale = scale;
      ws_.active_patch.blend = 1.0f;
      ws_.active_patch.additive = true;
    }

    state_.reset(cfg, stream_);
    DeviceBuffer traj_dev(static_cast<std::size_t>(L) * T * H * 2);
    ws_.traj_layer_mix_dev = static_cast<__nv_bfloat16*>(traj_dev.p);
    ws_.traj_stride_T = T;

    prepare_step_inputs(weights_, state_, ws_, prompt.data(), T, 0, stream_);
    forward_body(weights_, state_, ws_, T, 0, /*is_decode_graph=*/false,
                 /*all_token_logits=*/false, cublas_, stream_, &aux_);

    PerturbedEvalResult res;
    auto bf16_to_f = [](std::uint16_t b) noexcept -> float {
      const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, 4);
      return f;
    };

    const std::size_t layer_off = static_cast<std::size_t>(dst_l) * T * H;
    if (all_positions) {
      std::vector<std::uint16_t> raw(static_cast<std::size_t>(T) * H);
      CUDA_CHECK(cudaMemcpyAsync(
          raw.data(), static_cast<const std::uint16_t*>(traj_dev.p) + layer_off,
          raw.size() * 2, cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      res.dst_residuals.resize(raw.size());
      for (std::size_t i = 0; i < raw.size(); ++i) res.dst_residuals[i] = bf16_to_f(raw[i]);
    } else {
      std::vector<std::uint16_t> raw(static_cast<std::size_t>(H));
      CUDA_CHECK(cudaMemcpyAsync(
          raw.data(),
          static_cast<const std::uint16_t*>(traj_dev.p) + layer_off +
              static_cast<std::size_t>(slot) * H,
          raw.size() * 2, cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      res.dst_residuals.resize(static_cast<std::size_t>(H));
      for (int i = 0; i < H; ++i) res.dst_residuals[i] = bf16_to_f(raw[i]);
    }

    if (want_logits) {
      // Compute exact logits at `slot` via final_mixer + lm_head.
      const float* x_slot = static_cast<const float*>(ws_.X.p) +
                            static_cast<std::size_t>(slot) * cfg.stream_hidden();
      run_gr_read(cfg, weights_.final_mixer, x_slot, 1, false, ws_, cublas_, stream_);
      run_lm_head(weights_, ws_, static_cast<const __nv_bfloat16*>(ws_.mix.p), 1,
                  static_cast<float*>(ws_.logits.p), cublas_, stream_);
      res.logits.resize(static_cast<std::size_t>(V));
      CUDA_CHECK(cudaMemcpyAsync(res.logits.data(), ws_.logits.p,
                                 static_cast<std::size_t>(V) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    state_.reset(cfg, stream_);
    return res;
  }

  PerturbedEvalResult eval_patched_trajectory(
      std::span<const std::int32_t> prompt, std::int32_t patch_layer_start,
      std::int32_t patch_layer_end, std::int32_t tok_slot, std::span<const float> delta_vec,
      float scale, bool directional_ablate, std::span<const std::int32_t> capture_layers,
      bool want_logits, std::int32_t logits_pos) override {
    if (prompt.empty()) throw std::invalid_argument("eval_patched_trajectory: prompt cannot be empty");
    const auto& cfg = weights_.cfg;
    const int L = cfg.layers;
    const int H = cfg.hidden;
    const int V = cfg.vocab;
    const std::int32_t T =
        std::min<std::int32_t>(static_cast<std::int32_t>(prompt.size()), opt_.prefill_chunk);
    const std::int32_t slot = std::clamp(tok_slot, 0, T - 1);
    const std::int32_t l_pos = (logits_pos < 0) ? (T - 1) : std::clamp(logits_pos, 0, T - 1);

    SuspendSteeringGuard steer_guard(ws_, L, stream_);
    struct PatchResetGuard {
      ForwardWorkspace& ws;
      ~PatchResetGuard() {
        ws.active_patch = {};
        ws.traj_layer_mix_dev = nullptr;
        ws.traj_stride_T = 0;
      }
    } pguard{ws_};

    if (patch_layer_start >= 0 && !delta_vec.empty() && static_cast<int>(delta_vec.size()) == H &&
        scale != 0.0f) {
      const std::int32_t ls = std::clamp(patch_layer_start, 0, L - 1);
      const std::int32_t le =
          (patch_layer_end >= ls) ? std::clamp(patch_layer_end, ls, L - 1) : ls;
      CUDA_CHECK(cudaMemcpyAsync(ws_.patch_vec_dev.p, delta_vec.data(),
                                 static_cast<std::size_t>(H) * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
      ws_.active_patch.block_idx = ls;
      ws_.active_patch.block_end = le;
      ws_.active_patch.tok_slot = slot;
      ws_.active_patch.d_unit_vec = static_cast<const float*>(ws_.patch_vec_dev.p);
      ws_.active_patch.scale = scale;
      ws_.active_patch.blend = 1.0f;
      ws_.active_patch.additive = !directional_ablate;
      ws_.active_patch.directional_ablate = directional_ablate;
    }

    state_.reset(cfg, stream_);
    DeviceBuffer traj_dev;
    if (!capture_layers.empty()) {
      traj_dev = DeviceBuffer(static_cast<std::size_t>(L) * T * H * 2);
      ws_.traj_layer_mix_dev = static_cast<__nv_bfloat16*>(traj_dev.p);
      ws_.traj_stride_T = T;
    }

    prepare_step_inputs(weights_, state_, ws_, prompt.data(), T, 0, stream_);
    forward_body(weights_, state_, ws_, T, 0, /*is_decode_graph=*/false,
                 /*all_token_logits=*/false, cublas_, stream_, &aux_);
    ws_.traj_layer_mix_dev = nullptr;
    ws_.traj_stride_T = 0;

    PerturbedEvalResult res;
    auto bf16_to_f = [](std::uint16_t b) noexcept -> float {
      const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, 4);
      return std::isfinite(f) ? f : 0.0f;
    };

    if (!capture_layers.empty()) {
      // Also compute final_mixer(X_{L-1}) so capturing layer L-1 returns exact final_mix!
      bool need_final = false;
      for (std::int32_t cl : capture_layers) {
        if (std::clamp(cl, 0, L - 1) == L - 1) need_final = true;
      }
      if (need_final) {
        run_gr_read(cfg, weights_.final_mixer, static_cast<const float*>(ws_.X.p), T, false, ws_,
                    cublas_, stream_);
      }
      res.dst_residuals.resize(capture_layers.size() * static_cast<std::size_t>(T) * H);
      std::vector<std::uint16_t> raw(static_cast<std::size_t>(T) * H);
      for (std::size_t ci = 0; ci < capture_layers.size(); ++ci) {
        const int cl = std::clamp(capture_layers[ci], 0, L - 1);
        const void* src_ptr =
            (cl == L - 1)
                ? static_cast<const void*>(ws_.mix.p)
                : static_cast<const void*>(static_cast<const std::uint16_t*>(traj_dev.p) +
                                           static_cast<std::size_t>(cl) * T * H);
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), src_ptr, raw.size() * 2, cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        float* dst = res.dst_residuals.data() + ci * static_cast<std::size_t>(T) * H;
        for (std::size_t i = 0; i < raw.size(); ++i) dst[i] = bf16_to_f(raw[i]);
      }
    }

    if (want_logits) {
      const float* x_slot = static_cast<const float*>(ws_.X.p) +
                            static_cast<std::size_t>(l_pos) * cfg.stream_hidden();
      run_gr_read(cfg, weights_.final_mixer, x_slot, 1, false, ws_, cublas_, stream_);
      run_lm_head(weights_, ws_, static_cast<const __nv_bfloat16*>(ws_.mix.p), 1,
                  static_cast<float*>(ws_.logits.p), cublas_, stream_);
      res.logits.resize(static_cast<std::size_t>(V));
      CUDA_CHECK(cudaMemcpyAsync(res.logits.data(), ws_.logits.p,
                                 static_cast<std::size_t>(V) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    state_.reset(cfg, stream_);
    return res;
  }

 private:
  bool is_any_tap_suppressed() const noexcept {
    if (taps_) return taps_->suppressed();
    if (has_ext_tap_sink_ && ext_tap_sink_.is_suppressed) return ext_tap_sink_.is_suppressed();
    return suppress_taps_;
  }
  void set_any_tap_suppressed(bool sup) noexcept {
    suppress_taps_ = sup;
    if (taps_) taps_->set_suppressed(sup);
    if (has_ext_tap_sink_ && ext_tap_sink_.set_suppressed) ext_tap_sink_.set_suppressed(sup);
  }
  void emit_tap_device(TapPhase phase, std::int32_t token_id, std::int32_t pos,
                       std::uint16_t spec_accepted, std::uint16_t spec_width,
                       std::uint32_t thermal_packed) noexcept {
    if (suppress_taps_) return;
    if (taps_) {
      taps_->emit_device(ws_.taps_bf16.p, stream_, phase, token_id, pos, spec_accepted,
                         spec_width, thermal_packed, ws_.xeno_taps_bf16.p);
    }
    if (has_ext_tap_sink_ && ext_tap_sink_.emit_device_bf16) {
      ext_tap_sink_.emit_device_bf16(ws_.taps_bf16.p, static_cast<void*>(stream_),
                                     static_cast<std::uint16_t>(phase), token_id, pos,
                                     spec_accepted, spec_width, thermal_packed);
      if (ext_tap_sink_.emit_xeno_device_bf16 && ws_.xeno_taps_bf16.p && weights_.cfg.layers > 0) {
        ext_tap_sink_.emit_xeno_device_bf16(ws_.xeno_taps_bf16.p, weights_.cfg.layers,
                                            static_cast<void*>(stream_),
                                            static_cast<std::uint16_t>(phase), token_id, pos,
                                            spec_accepted, spec_width, thermal_packed);
      }
    }
  }
  void emit_tap_logits(TapPhase phase, std::int32_t token_id, std::int32_t pos, float entropy_nats,
                       float top1_prob, float top2_margin, float varentropy, float eff_temp,
                       bool in_thinking) noexcept {
    if (suppress_taps_ || !has_ext_tap_sink_ || !ext_tap_sink_.emit_logits) return;
    const std::uint32_t flags = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 6) |
                                (in_thinking ? (1u << 5) : 0u);
    ext_tap_sink_.emit_logits(static_cast<std::uint16_t>(phase), token_id, pos, entropy_nats,
                              top1_prob, top2_margin, varentropy, eff_temp,
                              std::numeric_limits<float>::quiet_NaN(), flags);
  }
  void emit_tap_tokens(TapPhase phase, std::int32_t pos,
                       std::span<const std::int32_t> tokens) noexcept {
    if (suppress_taps_) return;
    if (taps_) taps_->emit_tokens(phase, pos, tokens);
    if (has_ext_tap_sink_ && ext_tap_sink_.emit_tokens) {
      ext_tap_sink_.emit_tokens(static_cast<std::uint16_t>(phase), pos, tokens);
    }
  }
  void emit_tap_idle(std::int32_t pos) noexcept {
    if (suppress_taps_) return;
    if (taps_) taps_->emit_idle(pos);
    if (has_ext_tap_sink_ && ext_tap_sink_.emit_idle) {
      ext_tap_sink_.emit_idle(pos);
    }
  }

  RuntimeOptions opt_;
  int primary_dev_ = 0;
  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  AuxStreamCtx aux_{};
  Weights weights_;
  ModelState state_;
  ForwardWorkspace ws_;
  std::unique_ptr<LoraRuntime> lora_;
  std::unique_ptr<TapStreamer> taps_;
  ExternalTapSink ext_tap_sink_;
  bool has_ext_tap_sink_ = false;
  float last_eff_temp_host_ = 0.0f;
  bool suppress_taps_ = false;
  bool has_active_steering_ = false;
  bool has_active_control_brane_ = false;
  PrefixRingCache prefix_cache_;
  // Cached SelfIE / Patchscopes few-shot prefix state (aligned to 16-tok K4V4/QSA boundary).
  std::vector<std::int32_t> selfie_prefix_tokens_;
  GdnPleSnapshot selfie_rec_snap_;
  std::vector<std::uint8_t> selfie_qsa_ephem_;
  bool selfie_snap_valid_ = false;
  DecodeGraphDefinition decode_graph_def_;
  DecodeGraphExecutable decode_graph_exec_;
  DecodeGraphDefinition dflash_graph_def_;
  DecodeGraphExecutable dflash_graph_exec_;
  DecodeGraphDefinition verify_graph_def_[9];
  DecodeGraphExecutable verify_graph_exec_[9];
  SegmentedGraphSet slab_decode_graphs_;
  SegmentedGraphSet slab_verify_graphs_[9];
  text::PromptLookup lookup_;
  std::unordered_set<std::int32_t> draft_vocab_set_;
  std::unordered_set<std::int32_t> dflash_supp_set_;
  std::vector<std::int32_t> dflash_supp_list_;
  float loop_beta_host_ = 0.0f;
  bool loop_has_gate_ = false;
  bool neuron_lens_enabled_ = false;
  RSLensPack rs_lens_;
  std::string model_id_;
};

class ManageableGenerator final : public Generator {
 public:
  explicit ManageableGenerator(RuntimeOptions opt)
      : opt_(std::move(opt)),
        cfg_(ModelConfig::load_dir(opt_.model_dir)),
        loop_beta_(opt_.loop_beta),
        neuron_lens_enabled_(opt_.neuron_lens || !opt_.rs_lens_path.empty()),
        rs_lens_path_(opt_.rs_lens_path) {
    cfg_.validate();
    model_id_ = opt_.model_dir.filename().string();
    if (model_id_.empty()) model_id_ = cfg_.model_type;
    if (!opt_.start_unloaded) {
      load();
    }
  }

  std::string model_id() const override { return model_id_; }
  const ModelConfig& config() const override { return cfg_; }
  std::int32_t max_model_len() const override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (inner_) return inner_->max_model_len();
    return opt_.max_ctx > 0 ? opt_.max_ctx : cfg_.max_positions;
  }
  bool has_vision() const override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    return inner_ ? inner_->has_vision() : false;
  }

  bool is_loaded() const override { return loaded_.load(std::memory_order_acquire); }

  void load() override {
    std::lock_guard<std::mutex> lc(lifecycle_mu_);
    if (loaded_.load(std::memory_order_acquire)) return;

    RuntimeOptions load_opt = opt_;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      load_opt.neuron_lens = neuron_lens_enabled_;
      load_opt.rs_lens_path = rs_lens_path_;
      if (has_loop_beta_) load_opt.loop_beta = loop_beta_;
      if (loop_gate_cleared_) load_opt.loop_gate_path.clear();
    }

    std::unique_ptr<QwunnerGenerator> fresh;
    try {
      fresh = std::make_unique<QwunnerGenerator>(load_opt);
    } catch (...) {
      // Clean up any partial CUDA context left behind by a failed load (e.g. OOM) so VRAM stays free.
      int count = 0;
      if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) (void)cudaDeviceReset();
        if (load_opt.kv_sidecar && count > 1) {
          for (int d = 0; d < count; ++d) {
            if (d != cur_dev && cudaSetDevice(d) == cudaSuccess) (void)cudaDeviceReset();
          }
        }
        qwunner::bump_cuda_device_epoch();
      }
      throw;
    }

    {
      std::unique_lock<std::shared_mutex> ilk(inner_mu_);
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      if (fresh->primary_device() >= 0) CUDA_CHECK(cudaSetDevice(fresh->primary_device()));
      if (has_steering_) fresh->set_steering(steering_specs_);
      if (has_control_brane_) fresh->set_control_brane(control_brane_cfg_);
      if (has_lexotomy_) fresh->set_lexotomy(lexotomy_rules_);
      if (has_loop_beta_) fresh->set_loop_beta(loop_beta_);
      if (loop_gate_cleared_) fresh->clear_loop_gate();
      for (const auto& [pass_idx, params] : loop_gates_) {
        fresh->set_loop_gate(pass_idx, params);
      }
      fresh->set_neuron_lens_enabled(neuron_lens_enabled_);
      if (has_ext_tap_sink_) fresh->set_external_tap_sink(&ext_tap_sink_);
      cached_nl_status_ = fresh->neuron_lens_status();
      primary_dev_ = fresh->primary_device();
      sidecar_dev_ = fresh->sidecar_device();
      inner_ = std::move(fresh);
      loaded_.store(true, std::memory_order_release);
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lc(lifecycle_mu_);
    if (!loaded_.load(std::memory_order_acquire) && !inner_) return;

    // Publish unloaded before taking unique_lock so lock-free /health probes never stall.
    loaded_.store(false, std::memory_order_release);

    int pri = -1;
    int sc = -1;
    {
      std::unique_lock<std::shared_mutex> ilk(inner_mu_);
      if (!inner_) return;
      pri = primary_dev_;
      sc = sidecar_dev_;
      primary_dev_ = -1;
      sidecar_dev_ = -1;
      if (pri >= 0) (void)cudaSetDevice(pri);
      inner_.reset();
    }

    // Tear down this process's CUDA primary context(s) so 100% of VRAM (0 MiB) is returned.
    if (pri >= 0 && cudaSetDevice(pri) == cudaSuccess) (void)cudaDeviceReset();
    if (sc >= 0 && sc != pri && cudaSetDevice(sc) == cudaSuccess) (void)cudaDeviceReset();
    qwunner::bump_cuda_device_epoch();
  }

  GenerateStats generate(std::span<const std::int32_t> prompt, std::int32_t max_new_tokens,
                         const Sampling& sampling, std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                         const BranchSteerOptions* branch_steer = nullptr) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, branch_steer);
  }

  GenerateStats generate_multimodal(
      std::span<const std::int32_t> prompt, const VisionPrompt& vision,
      std::int32_t max_new_tokens, const Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->generate_multimodal(prompt, vision, max_new_tokens, sampling, stop_ids,
                                       on_tokens);
  }

  void set_steering(std::span<const SteeringSpec> specs) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      steering_specs_.assign(specs.begin(), specs.end());
      has_steering_ = true;
    }
    if (inner_) {
      bind_primary_locked();
      inner_->set_steering(specs);
    }
  }

  void set_control_brane(const ControlBraneConfig& cfg) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      control_brane_cfg_ = cfg;
      has_control_brane_ = true;
    }
    if (inner_) {
      bind_primary_locked();
      inner_->set_control_brane(cfg);
    }
  }

  void set_lexotomy(std::span<const LexotomyRule> rules) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      lexotomy_rules_.assign(rules.begin(), rules.end());
      has_lexotomy_ = true;
    }
    if (inner_) {
      bind_primary_locked();
      inner_->set_lexotomy(rules);
    }
  }

  LensProbeResult probe_lens(std::span<const std::int32_t> prompt, std::int32_t top_k = 8) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->probe_lens(prompt, top_k);
  }

  LensProbeResult probe_lens_ex(std::span<const std::int32_t> prompt, std::int32_t top_k = 8,
                                LensMode mode = LensMode::Logit, bool hub_strip = true,
                                bool include_neurons = false, std::int32_t neuron_layer = -1,
                                std::int32_t max_units_per_depth = 6) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->probe_lens_ex(prompt, top_k, mode, hub_strip, include_neurons, neuron_layer,
                                 max_units_per_depth);
  }

  void set_neuron_lens_enabled(bool enabled) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      neuron_lens_enabled_ = enabled;
      cached_nl_status_.enabled = enabled;
    }
    if (inner_) {
      inner_->set_neuron_lens_enabled(enabled);
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      cached_nl_status_ = inner_->neuron_lens_status();
    }
  }

  NeuronLensStatus load_rs_lens(const std::filesystem::path& path) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (inner_) {
      const auto st = inner_->load_rs_lens(path);
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      rs_lens_path_ = path;
      neuron_lens_enabled_ = true;
      cached_nl_status_ = st;
      return st;
    }
    // Zero-VRAM validation when unloaded so metadata is immediate and errors surface right away.
    RSLensPack probe;
    probe.load(path, cfg_.layers, cfg_.hidden);
    const auto st = probe.status(true);
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    rs_lens_path_ = path;
    neuron_lens_enabled_ = true;
    cached_nl_status_ = st;
    return st;
  }

  void unload_rs_lens() override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      rs_lens_path_.clear();
      cached_nl_status_ = NeuronLensStatus{};
      cached_nl_status_.enabled = neuron_lens_enabled_;
    }
    if (inner_) {
      inner_->unload_rs_lens();
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      cached_nl_status_ = inner_->neuron_lens_status();
    }
  }

  NeuronLensStatus neuron_lens_status() const override {
    if (!loaded_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      NeuronLensStatus st = cached_nl_status_;
      st.enabled = neuron_lens_enabled_;
      if (st.path.empty() && !rs_lens_path_.empty()) st.path = rs_lens_path_.string();
      return st;
    }
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (inner_) return inner_->neuron_lens_status();
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    return cached_nl_status_;
  }

  VectorDecodeResult decode_vector_rs(std::span<const float> vec, std::int32_t layer,
                                      std::int32_t top_k = 8, bool hub_strip = true) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->decode_vector_rs(vec, layer, top_k, hub_strip);
  }

  TrajectoryResult extract_trajectory(std::span<const std::int32_t> prompt) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->extract_trajectory(prompt);
  }

  std::vector<float> extract_residual(std::span<const std::int32_t> prompt,
                                      std::int32_t layer) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->extract_residual(prompt, layer);
  }

  std::vector<float> extract_all_residuals(std::span<const std::int32_t> prompt) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->extract_all_residuals(prompt);
  }

  double score_sequence_nll(std::span<const std::int32_t> tokens, std::int32_t start_pos) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->score_sequence_nll(tokens, start_pos);
  }

  DecisionBatchResult score_decision_batch(std::span<const std::int32_t> prefix_tokens,
                                           const std::vector<DecisionQuestionTokens>& questions,
                                           bool reuse_prefix = true) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->score_decision_batch(prefix_tokens, questions, reuse_prefix);
  }

  PeakDecodeResult decode_patchscope(std::span<const std::int32_t> prefix_ids,
                                     std::int32_t placeholder_id,
                                     std::span<const std::int32_t> suffix_ids,
                                     std::span<const float> residual_vec,
                                     std::int32_t inject_block = 4,
                                     std::int32_t max_new_tokens = 8,
                                     float patch_scale = 1.0f, float patch_blend = 1.0f,
                                     std::span<const std::int32_t> stop_ids = {},
                                     std::int32_t newline_id = -1,
                                     std::int32_t think_open_id = -1) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->decode_patchscope(prefix_ids, placeholder_id, suffix_ids, residual_vec,
                                     inject_block, max_new_tokens, patch_scale, patch_blend,
                                     stop_ids, newline_id, think_open_id);
  }

  void set_loop_beta(float beta) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      loop_beta_ = beta;
      has_loop_beta_ = true;
    }
    if (inner_) {
      bind_primary_locked();
      inner_->set_loop_beta(beta);
    }
  }

  void set_loop_gate(std::int32_t pass_idx, std::span<const float> params) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (inner_) {
      bind_primary_locked();
      inner_->set_loop_gate(pass_idx, params);
    }
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    loop_gate_cleared_ = false;
    loop_gates_[pass_idx].assign(params.begin(), params.end());
  }

  void clear_loop_gate() override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      loop_gates_.clear();
      loop_gate_cleared_ = true;
    }
    if (inner_) {
      bind_primary_locked();
      inner_->clear_loop_gate();
    }
  }

  LoopStats loop_stats() const override {
    if (loaded_.load(std::memory_order_acquire)) {
      std::shared_lock<std::shared_mutex> ilk(inner_mu_);
      if (inner_) {
        bind_primary_locked();
        return inner_->loop_stats();
      }
    }
    LoopStats st;
    st.loop_passes = std::clamp(opt_.loop_passes, 1, 4);
    st.loop_start = opt_.loop_start;
    st.loop_end = opt_.loop_end;
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    st.loop_beta = loop_beta_;
    st.has_gate = !loop_gates_.empty() || (!loop_gate_cleared_ && !opt_.loop_gate_path.empty());
    st.gate_rank = opt_.loop_gate_rank;
    return st;
  }

  PrefixCacheStats prefix_cache_stats() const override {
    if (!loaded_.load(std::memory_order_acquire)) return {};
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    return inner_ ? inner_->prefix_cache_stats() : PrefixCacheStats{};
  }

  LoraStateInfo set_lora(const LoraLoadRequest& req) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    LoraStateInfo st;
    if (inner_) {
      bind_primary_locked();
      st = inner_->set_lora(req);
    }
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      opt_.lora_path = req.path;
      opt_.lora_scale = req.scale;
      opt_.lora_mode = req.mode.empty() ? "runtime" : req.mode;
      opt_.lora_dtype = req.dtype.empty() ? "auto" : req.dtype;
    }
    return inner_ ? st : get_lora();
  }

  LoraStateInfo set_lora_scale(float scale) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    LoraStateInfo st;
    if (inner_) {
      bind_primary_locked();
      st = inner_->set_lora_scale(scale);
    }
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      opt_.lora_scale = scale;
    }
    return inner_ ? st : get_lora();
  }

  LoraStateInfo clear_lora() override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    LoraStateInfo st;
    if (inner_) {
      bind_primary_locked();
      st = inner_->clear_lora();
    }
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      opt_.lora_path.clear();
    }
    return st;
  }

  LoraStateInfo get_lora() const override {
    if (loaded_.load(std::memory_order_acquire)) {
      std::shared_lock<std::shared_mutex> ilk(inner_mu_);
      if (inner_) return inner_->get_lora();
    }
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    LoraStateInfo s;
    s.path = opt_.lora_path.string();
    s.name = opt_.lora_path.empty() ? std::string{} : opt_.lora_path.filename().string();
    s.mode = opt_.lora_mode.empty() ? "runtime" : opt_.lora_mode;
    s.dtype = opt_.lora_dtype.empty() ? "auto" : opt_.lora_dtype;
    s.scale = opt_.lora_scale;
    s.live_scale_supported = (s.mode != "merge");
    return s;
  }

  void set_external_tap_sink(const ExternalTapSink* sink) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      if (sink) {
        ext_tap_sink_ = *sink;
        has_ext_tap_sink_ = true;
      } else {
        ext_tap_sink_ = {};
        has_ext_tap_sink_ = false;
      }
    }
    if (inner_) {
      inner_->set_external_tap_sink(sink);
    }
  }

  RuntimeTelemetry runtime_telemetry() const override {
    if (!loaded_.load(std::memory_order_acquire)) return {};
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    return inner_ ? inner_->runtime_telemetry() : RuntimeTelemetry{};
  }

  std::vector<float> project_lm_head_f32(std::span<const float> vecs_f32,
                                         std::int32_t count) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->project_lm_head_f32(vecs_f32, count);
  }

  std::vector<LensTokenProb> project_embed_topk_f32(std::span<const float> vec_f32,
                                                    std::int32_t top_k = 8) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->project_embed_topk_f32(vec_f32, top_k);
  }

  PerturbedEvalResult eval_perturbed(std::span<const std::int32_t> prompt,
                                     std::int32_t src_layer, std::int32_t dst_layer,
                                     std::int32_t tok_slot, std::span<const float> delta_vec,
                                     float scale, bool all_positions,
                                     bool want_logits) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->eval_perturbed(prompt, src_layer, dst_layer, tok_slot, delta_vec, scale,
                                  all_positions, want_logits);
  }

  PerturbedEvalResult eval_patched_trajectory(
      std::span<const std::int32_t> prompt, std::int32_t patch_layer_start,
      std::int32_t patch_layer_end, std::int32_t tok_slot, std::span<const float> delta_vec,
      float scale, bool directional_ablate, std::span<const std::int32_t> capture_layers,
      bool want_logits, std::int32_t logits_pos) override {
    std::shared_lock<std::shared_mutex> ilk(inner_mu_);
    if (!inner_) throw std::runtime_error("model is unloaded");
    bind_primary_locked();
    return inner_->eval_patched_trajectory(prompt, patch_layer_start, patch_layer_end, tok_slot,
                                           delta_vec, scale, directional_ablate, capture_layers,
                                           want_logits, logits_pos);
  }

 private:
  void bind_primary_locked() const {
    if (primary_dev_ >= 0) CUDA_CHECK(cudaSetDevice(primary_dev_));
  }

  RuntimeOptions opt_;
  ModelConfig cfg_;
  std::string model_id_;

  std::mutex lifecycle_mu_;
  mutable std::shared_mutex inner_mu_;
  std::unique_ptr<QwunnerGenerator> inner_;
  std::atomic<bool> loaded_{false};
  int primary_dev_ = -1;
  int sidecar_dev_ = -1;

  mutable std::mutex ctrl_mu_;
  std::vector<SteeringSpec> steering_specs_;
  bool has_steering_ = false;
  ControlBraneConfig control_brane_cfg_;
  bool has_control_brane_ = false;
  std::vector<LexotomyRule> lexotomy_rules_;
  bool has_lexotomy_ = false;
  float loop_beta_ = 0.0f;
  bool has_loop_beta_ = false;
  bool loop_gate_cleared_ = false;
  std::map<std::int32_t, std::vector<float>> loop_gates_;
  bool neuron_lens_enabled_ = false;
  std::filesystem::path rs_lens_path_;
  NeuronLensStatus cached_nl_status_;
  ExternalTapSink ext_tap_sink_;
  bool has_ext_tap_sink_ = false;
};

}  // namespace

void ModelState::ensure_capacity(std::int32_t needed_tokens) {
  if (kv_vmm) kv_vmm->ensure_tokens(needed_tokens);
}

ModelState ModelState::allocate(const Weights& w, std::int32_t max_ctx, std::int32_t max_chunk,
                                KvFormat kv_fmt, bool enable_sidecar, int primary_dev,
                                cudaStream_t stream, std::int32_t loop_passes,
                                std::int32_t loop_start, std::int32_t loop_end,
                                const kernels::QsaIndexerOpts& idx_opts_in,
                                float rope_scale_in, std::int32_t yarn_orig_ctx_in,
                                std::int32_t kv_slab_tokens,
                                const std::filesystem::path& kv_cold_dir,
                                bool enable_vmm, bool dmtp_fp8_in,
                                int sidecar_dev_override) {
  const auto& cfg = w.cfg;
  ModelState st;
  st.dmtp_fp8 = w.dmtp.loaded && dmtp_fp8_in;
  st.loop_passes = std::clamp(loop_passes, 1, 4);
  if (st.loop_passes > 1) {
    if (loop_start < 0 || loop_end < 0) {
      if (cfg.layers >= 16) {
        // Default: 4-layer-aligned 40%..80% depth core (e.g. L16..L31 on 40-layer Qwen4-35B-A3B).
        st.loop_start = ((cfg.layers * 4 / 10) / 4) * 4;
        st.loop_end = ((cfg.layers * 8 / 10) / 4) * 4 - 1;
      } else {
        st.loop_start = std::min(1, cfg.layers - 1);
        st.loop_end = std::max(st.loop_start, cfg.layers - 2);
      }
    } else {
      st.loop_start = std::clamp(loop_start, 0, cfg.layers - 1);
      st.loop_end = std::clamp(loop_end, st.loop_start, cfg.layers - 1);
    }
  }

  st.gdn_slot.assign(static_cast<std::size_t>(cfg.layers) * st.loop_passes, -1);
  st.qsa_slot.assign(static_cast<std::size_t>(cfg.layers) * st.loop_passes, -1);
  int n_gdn = 0, n_qsa = 0;
  std::vector<sidecar::SidecarLayerNorms> sc_norms;
  std::vector<int> qsa_anchor;  // pass-0 qsa_slot for looped visits (-1 for pass-0 anchors)
  for (int l = 0; l < cfg.layers; ++l) {
    const int visits = (st.loop_passes > 1 && l >= st.loop_start && l <= st.loop_end)
                           ? st.loop_passes
                           : 1;
    int pass0_qi = -1;
    for (int p = 0; p < visits; ++p) {
      if (!w.layers[l].is_qsa) {
        st.gdn_slot[static_cast<std::size_t>(l) * st.loop_passes + p] = n_gdn++;
      } else {
        const int qi = n_qsa++;
        if (p == 0) pass0_qi = qi;
        const int anc = (p > 0) ? pass0_qi : -1;
        st.qsa_slot[static_cast<std::size_t>(l) * st.loop_passes + p] = qi;
        qsa_anchor.push_back(anc);
        sc_norms.push_back({static_cast<const float*>(w.layers[l].qsa.idx_q_norm.p),
                            static_cast<const float*>(w.layers[l].qsa.idx_k_norm.p), anc});
      }
    }
  }

  int sc_dev = -1;
  if (enable_sidecar) {
    sc_dev = (sidecar_dev_override >= 0 && sidecar_dev_override != primary_dev)
                 ? sidecar_dev_override
                 : sidecar::find_sidecar_device(primary_dev);
  }

  // `--max-ctx auto` (`max_ctx <= 0`): compute maximum safe context length from free VRAM.
  if (max_ctx <= 0) {
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const std::int32_t max_pos = std::max<std::int32_t>(512, cfg.max_positions);
    const std::int32_t min_ctx = std::min<std::int32_t>(4096, max_pos);
    if (n_qsa == 0 || (enable_sidecar && sc_dev >= 0)) {
      max_ctx = std::min<std::int32_t>(max_pos, 65536);
    } else {
      const IdxFormat est_idx_fmt = resolve_idx_format(idx_opts_in.format, kv_fmt, 65536);
      constexpr std::int32_t kProbeTok = 4096;
      double bytes_per_tok = 0.0;
      for (int i = 0; i < n_qsa; ++i) {
        const int anc = qsa_anchor[static_cast<std::size_t>(i)];
        const bool use_ld2 = (kv_fmt == KvFormat::K4V4 && anc >= 0 && anc < i);
        bytes_per_tok +=
            static_cast<double>(qsa_kv_layer_bytes(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim,
                                                   kProbeTok, use_ld2)) /
            static_cast<double>(kProbeTok);
        if (cfg.has_qsa_indexer()) {
          bytes_per_tok += static_cast<double>(
                               qsa_indexer_block_stride(cfg.indexer_head_dim, est_idx_fmt)) /
                           static_cast<double>(std::max<std::int32_t>(1, cfg.indexer_block));
        }
      }
      if (w.mtp.loaded) {
        bytes_per_tok +=
            static_cast<double>(qsa_kv_layer_bytes(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim,
                                                   kProbeTok, false)) /
            static_cast<double>(kProbeTok);
        if (cfg.has_qsa_indexer()) {
          bytes_per_tok += static_cast<double>(
                               qsa_indexer_block_stride(cfg.indexer_head_dim, est_idx_fmt)) /
                           static_cast<double>(std::max<std::int32_t>(1, cfg.indexer_block));
        }
      }
      if (w.dmtp.loaded) {
        bytes_per_tok += st.dmtp_fp8
                             ? static_cast<double>(2 * kDmtpKvDim + 4 * sizeof(float))
                             : static_cast<double>(2 * kDmtpKvDim * sizeof(__nv_bfloat16));
      }
      // Reserve headroom for GDN states, ForwardWorkspace, CUDA graphs, and driver overhead.
      const std::size_t gdn_est =
          static_cast<std::size_t>(n_gdn) *
          (static_cast<std::size_t>(cfg.gdn_v_heads) * 128 * 128 * 4 + (1ull << 20));
      const std::size_t headroom =
          gdn_est + std::max<std::size_t>(256ull << 20,
                                          std::min<std::size_t>(1536ull << 20, free_b / 4));
      const std::size_t avail = (free_b > headroom) ? (free_b - headroom) : (64ull << 20);
      std::int64_t raw_ctx =
          (bytes_per_tok > 0.0) ? static_cast<std::int64_t>(double(avail) / bytes_per_tok)
                                : static_cast<std::int64_t>(max_pos);
      if (raw_ctx >= 4096) raw_ctx = (raw_ctx / 4096) * 4096;
      max_ctx = static_cast<std::int32_t>(
          std::clamp<std::int64_t>(raw_ctx, min_ctx, static_cast<std::int64_t>(max_pos)));
      spdlog::info(
          "qwunner: --max-ctx auto resolved to {} tokens (free VRAM {:.1f} MiB, ~{:.0f} B/tok)",
          max_ctx, double(free_b) / double(1ull << 20), bytes_per_tok);
    }
  }

  st.max_ctx = max_ctx;
  st.yarn_orig_ctx = (yarn_orig_ctx_in > 0) ? yarn_orig_ctx_in : cfg.max_positions;
  if (rope_scale_in > 0.0f) {
    st.rope_scale = rope_scale_in;
  } else if (max_ctx > st.yarn_orig_ctx && st.yarn_orig_ctx > 0) {
    st.rope_scale = static_cast<float>(max_ctx) / static_cast<float>(st.yarn_orig_ctx);
  } else {
    st.rope_scale = 1.0f;
  }

  bool use_slab = (kv_slab_tokens > 0 && kv_slab_tokens < max_ctx && !(enable_sidecar && sc_dev >= 0) &&
                   cfg.num_qsa_layers() > 0);
  if (use_slab && !cfg.has_qsa_indexer()) {
    spdlog::warn("qwunner: --kv-slab requires a QSA sparse indexer; falling back to full-VRAM KV");
    use_slab = false;
  }
  if (use_slab && st.loop_passes > 1) {
    throw std::invalid_argument("ModelState::allocate: --kv-slab currently requires --loop-passes 1");
  }
  if (use_slab && kv_fmt != KvFormat::K4V4) {
    spdlog::warn("qwunner: --kv-slab uses K4V4 SealKV BMS tiles; overriding kv={} -> k4v4",
                 to_string(kv_fmt));
    kv_fmt = KvFormat::K4V4;
  }
  st.kv_format = kv_fmt;
  st.idx_format = resolve_idx_format(idx_opts_in.format, kv_fmt, max_ctx);
  st.idx_opts = idx_opts_in;
  st.idx_opts.format = st.idx_format;
  if (st.rope_scale > 1.0f || st.idx_opts.expand_window > 0 || st.idx_opts.head_bonus > 0.0f ||
      st.idx_opts.shared_idx || st.idx_format == IdxFormat::Q4_0 || use_slab) {
    spdlog::info(
        "qwunner: QSA long-ctx config (max_ctx={}, kv={}, idx={}, rope_scale={:.2f}, yarn_orig={}, "
        "expand={}, head_bonus={:.2f}, shared_idx={}, slab_tok={})",
        max_ctx, to_string(st.kv_format), to_string(st.idx_format), st.rope_scale, st.yarn_orig_ctx,
        st.idx_opts.expand_window, st.idx_opts.head_bonus, int(st.idx_opts.shared_idx),
        use_slab ? kv_slab_tokens : 0);
  }

  st.gdn.resize(static_cast<std::size_t>(n_gdn));
  std::vector<float*> rec_ptrs_h(static_cast<std::size_t>(n_gdn));
  std::vector<__nv_bfloat16*> conv_ptrs_h(static_cast<std::size_t>(n_gdn));
  for (int i = 0; i < n_gdn; ++i) {
    const std::size_t rb = static_cast<std::size_t>(cfg.gdn_v_heads) * 128 * 128 * 4;
    const std::size_t cb = static_cast<std::size_t>(cfg.gdn_conv_width - 1) * cfg.gdn_conv_channels() * 2;
    st.gdn[i].recurrent = DeviceBuffer(rb);
    st.gdn[i].conv = DeviceBuffer(cb);
    rec_ptrs_h[static_cast<std::size_t>(i)] = static_cast<float*>(st.gdn[i].recurrent.p);
    conv_ptrs_h[static_cast<std::size_t>(i)] = static_cast<__nv_bfloat16*>(st.gdn[i].conv.p);
  }
  if (n_gdn > 0) {
    const std::size_t max_r =
        static_cast<std::size_t>(ModelState::kGdnReplayBanks) * ModelState::kGdnMaxReplayT;
    const std::size_t C = static_cast<std::size_t>(cfg.gdn_conv_channels());
    const std::size_t V = static_cast<std::size_t>(cfg.gdn_v_heads);
    st.gdn_rec_ptrs = DeviceBuffer(static_cast<std::size_t>(n_gdn) * sizeof(float*));
    st.gdn_conv_ptrs = DeviceBuffer(static_cast<std::size_t>(n_gdn) * sizeof(__nv_bfloat16*));
    CUDA_CHECK(cudaMemcpyAsync(st.gdn_rec_ptrs.p, rec_ptrs_h.data(),
                               static_cast<std::size_t>(n_gdn) * sizeof(float*),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(st.gdn_conv_ptrs.p, conv_ptrs_h.data(),
                               static_cast<std::size_t>(n_gdn) * sizeof(__nv_bfloat16*),
                               cudaMemcpyHostToDevice, stream));
    st.gdn_replay_qkv = DeviceBuffer(static_cast<std::size_t>(n_gdn) * max_r * C * 2);
    st.gdn_replay_conv_out = DeviceBuffer(static_cast<std::size_t>(n_gdn) * max_r * C * 2);
    st.gdn_replay_g = DeviceBuffer(static_cast<std::size_t>(n_gdn) * max_r * V * 4);
    st.gdn_replay_beta = DeviceBuffer(static_cast<std::size_t>(n_gdn) * max_r * V * 4);
    st.gdn_pending_dev = DeviceBuffer(sizeof(kernels::GdnPendingFold));
    st.gdn_pending = {0, 0};
    CUDA_CHECK(cudaMemsetAsync(st.gdn_pending_dev.p, 0, sizeof(kernels::GdnPendingFold), stream));
  }

  auto align256 = [](std::size_t n) -> std::size_t { return (n + 255ull) & ~255ull; };
  auto add_kv_vmm_planes = [&](std::vector<VmmPositionPlane>& planes, std::size_t base_off,
                               KvFormat fmt, std::int32_t kv_heads, std::int32_t head_dim,
                               std::int32_t cap, bool use_ld2) -> std::size_t {
    std::size_t off = base_off;
    auto push = [&](std::size_t total_b, std::size_t bpu, std::int32_t tpu) {
      planes.push_back(VmmPositionPlane{off, total_b, bpu, tpu});
      off += align256(total_b);
    };
    const std::size_t slots = static_cast<std::size_t>(cap) * kv_heads;
    if (fmt == KvFormat::BF16) {
      const std::size_t tok_b = static_cast<std::size_t>(kv_heads) * head_dim * 2;
      push(slots * head_dim * 2, tok_b, 1);
      push(slots * head_dim * 2, tok_b, 1);
    } else if (fmt == KvFormat::K8V8) {
      const std::size_t tok_k = static_cast<std::size_t>(kv_heads) * head_dim;
      const std::size_t tok_s = static_cast<std::size_t>(kv_heads) * 2;
      push(slots * head_dim, tok_k, 1);
      push(slots * 2, tok_s, 1);
      push(slots * head_dim, tok_k, 1);
      push(slots * 2, tok_s, 1);
    } else if (fmt == KvFormat::K4V4) {
      const std::size_t code_per_tok =
          static_cast<std::size_t>(kv_heads) * (use_ld2 ? (head_dim / 4) : (head_dim / 2));
      const std::size_t tok_s = static_cast<std::size_t>(kv_heads) * 2;
      const std::size_t sink_slots =
          static_cast<std::size_t>(std::min(cap, kQsaSinkToks)) * kv_heads;
      const std::size_t ring_slots = static_cast<std::size_t>(kQsaRingToks) * kv_heads;
      const std::size_t num_tiles =
          static_cast<std::size_t>((cap + kQsaBmsTile - 1) / kQsaBmsTile);
      const std::size_t bms_rec = static_cast<std::size_t>(head_dim / 2 + head_dim / 8);
      const std::size_t tile_b = static_cast<std::size_t>(kv_heads) * bms_rec;
      push(static_cast<std::size_t>(cap) * code_per_tok, code_per_tok, 1);
      push(slots * 2, tok_s, 1);
      push(static_cast<std::size_t>(cap) * code_per_tok, code_per_tok, 1);
      push(slots * 2, tok_s, 1);
      push(sink_slots * head_dim * 2, 0, 0);
      push(sink_slots * head_dim * 2, 0, 0);
      push(ring_slots * head_dim * 2, 0, 0);
      push(ring_slots * head_dim * 2, 0, 0);
      push(num_tiles * tile_b, tile_b, kQsaBmsTile);
      push(num_tiles * tile_b, tile_b, kQsaBmsTile);
    } else {
      const std::size_t tok_k = static_cast<std::size_t>(kv_heads) * head_dim;
      const std::size_t tok_ks = static_cast<std::size_t>(kv_heads) * 2;
      const std::size_t tok_v = static_cast<std::size_t>(kv_heads) * (head_dim / 2);
      const std::size_t tok_vs = static_cast<std::size_t>(kv_heads) * (head_dim / 16);
      push(slots * head_dim, tok_k, 1);
      push(slots * 2, tok_ks, 1);
      push(slots * (head_dim / 2), tok_v, 1);
      push(slots * (head_dim / 16), tok_vs, 1);
    }
    return off - base_off;
  };

  bool mtp_bound_vmm = false;
  bool dmtp_bound_vmm = false;
  if (enable_sidecar && sc_dev >= 0 && n_qsa > 0) {
    st.sidecar = std::make_unique<sidecar::QsaSidecar>(
        primary_dev, sc_dev, n_qsa, max_ctx, max_chunk, kv_fmt,
        make_qsa_geom(cfg, st.rope_scale, st.yarn_orig_ctx), sc_norms, stream, st.idx_opts);
  } else if (use_slab && n_qsa > 0) {
    st.slab = std::make_unique<QsaTieredSlab>(n_qsa, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx,
                                              kv_slab_tokens, kv_cold_dir, stream);
    st.qsa.resize(static_cast<std::size_t>(n_qsa));
    const std::int32_t max_blocks =
        cfg.has_qsa_indexer() ? ((max_ctx + cfg.indexer_block - 1) / cfg.indexer_block) : 0;
    for (int i = 0; i < n_qsa; ++i) {
      st.qsa[i].kv = st.slab->layer_cache_view(i);
      if (cfg.has_qsa_indexer()) {
        st.qsa[i].idx_ring = DeviceBuffer(16ull * cfg.indexer_head_dim * 2);
        st.qsa[i].idx_block_keys =
            DeviceBuffer(qsa_indexer_block_bytes(max_blocks, cfg.indexer_head_dim, st.idx_format));
        st.qsa[i].idx_block_keys_ptr = st.qsa[i].idx_block_keys.p;
      }
    }
    spdlog::info(
        "qwunner: Tiered QSA Slab ready ({} layers, slab={} tok [{:.1f} MiB VRAM], cold={} tok "
        "[{:.2f} GiB {}])",
        n_qsa, st.slab->slab_tokens(), double(st.slab->gpu_vram_bytes()) / double(1ull << 20),
        st.slab->logical_max_ctx(), double(st.slab->cold_backing_bytes()) / double(1ull << 30),
        kv_cold_dir.empty() ? "Host RAM lazy mmap" : kv_cold_dir.string());
  } else {
    if (enable_sidecar && sc_dev < 0) {
      spdlog::warn("qwunner: --kv-sidecar requested but no secondary sm_75+ GPU found; using primary GPU");
    }
    st.qsa.resize(static_cast<std::size_t>(n_qsa));
    const std::int32_t max_blocks =
        cfg.has_qsa_indexer() ? ((max_ctx + cfg.indexer_block - 1) / cfg.indexer_block) : 0;
    const std::size_t idx_stride =
        cfg.has_qsa_indexer() ? qsa_indexer_block_stride(cfg.indexer_head_dim, st.idx_format) : 0;
    const std::size_t idx_bytes =
        cfg.has_qsa_indexer() ? qsa_indexer_block_bytes(max_blocks, cfg.indexer_head_dim, st.idx_format) : 0;

    const char* vmm_env = std::getenv("QWUNNER_KV_VMM");
    bool try_vmm = enable_vmm && (n_qsa > 0 || w.mtp.loaded || w.dmtp.loaded) &&
                   (max_ctx > VmmDemandPool::kDefaultInitTokens);
    std::int32_t vmm_init_tok = VmmDemandPool::kDefaultInitTokens;
    std::int32_t vmm_grow_step = VmmDemandPool::kDefaultGrowStep;
    if (vmm_env != nullptr) {
      if (vmm_env[0] == '0') {
        try_vmm = false;
      } else if (vmm_env[0] == '1') {
        try_vmm = (n_qsa > 0 || w.mtp.loaded || w.dmtp.loaded);
        if (max_ctx <= VmmDemandPool::kDefaultInitTokens) {
          vmm_init_tok = std::max<std::int32_t>(1, std::min<std::int32_t>(max_ctx, 512));
          vmm_grow_step = std::max<std::int32_t>(256, std::min<std::int32_t>(max_ctx, 512));
        }
      }
    }

    if (try_vmm) {
      std::vector<VmmPositionPlane> planes;
      std::vector<std::size_t> qsa_kv_off(static_cast<std::size_t>(n_qsa), 0);
      std::vector<std::size_t> qsa_idx_off(static_cast<std::size_t>(n_qsa), 0);
      std::size_t mtp_kv_off = 0, mtp_idx_off = 0;
      std::size_t dmtp_k_off = 0, dmtp_v_off = 0, dmtp_s_off = 0;
      std::size_t pool_off = 0;

      for (int i = 0; i < n_qsa; ++i) {
        const int anc = qsa_anchor[static_cast<std::size_t>(i)];
        const bool use_ld2 = (kv_fmt == KvFormat::K4V4 && anc >= 0 && anc < i);
        pool_off = align256(pool_off);
        qsa_kv_off[static_cast<std::size_t>(i)] = pool_off;
        pool_off += add_kv_vmm_planes(planes, pool_off, kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim,
                                      max_ctx, use_ld2);
        if (cfg.has_qsa_indexer() && idx_bytes > 0) {
          pool_off = align256(pool_off);
          qsa_idx_off[static_cast<std::size_t>(i)] = pool_off;
          planes.push_back(VmmPositionPlane{pool_off, idx_bytes, idx_stride, cfg.indexer_block});
          pool_off += align256(idx_bytes);
        }
      }
      if (w.mtp.loaded) {
        pool_off = align256(pool_off);
        mtp_kv_off = pool_off;
        pool_off += add_kv_vmm_planes(planes, pool_off, kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim,
                                      max_ctx, false);
        if (cfg.has_qsa_indexer() && idx_bytes > 0) {
          pool_off = align256(pool_off);
          mtp_idx_off = pool_off;
          planes.push_back(VmmPositionPlane{pool_off, idx_bytes, idx_stride, cfg.indexer_block});
          pool_off += align256(idx_bytes);
        }
      }
      if (w.dmtp.loaded) {
        const std::size_t row_b =
            static_cast<std::size_t>(kDmtpKvDim) * (st.dmtp_fp8 ? 1ull : sizeof(__nv_bfloat16));
        const std::size_t full_b = static_cast<std::size_t>(max_ctx) * row_b;
        pool_off = align256(pool_off);
        dmtp_k_off = pool_off;
        planes.push_back(VmmPositionPlane{pool_off, full_b, row_b, 1});
        pool_off += align256(full_b);
        dmtp_v_off = pool_off;
        planes.push_back(VmmPositionPlane{pool_off, full_b, row_b, 1});
        pool_off += align256(full_b);
        if (st.dmtp_fp8) {
          const std::size_t sc_row = 4ull * sizeof(float);
          const std::size_t sc_b = static_cast<std::size_t>(max_ctx) * sc_row;
          dmtp_s_off = pool_off;
          planes.push_back(VmmPositionPlane{pool_off, sc_b, sc_row, 1});
          pool_off += align256(sc_b);
        }
      }

      st.kv_vmm = VmmDemandPool::try_create(pool_off, max_ctx, std::move(planes), vmm_init_tok,
                                            vmm_grow_step, primary_dev);
      if (st.kv_vmm) {
        auto* base = static_cast<std::uint8_t*>(st.kv_vmm->base());
        for (int i = 0; i < n_qsa; ++i) {
          const int anc = qsa_anchor[static_cast<std::size_t>(i)];
          const bool use_ld2 = (kv_fmt == KvFormat::K4V4 && anc >= 0 && anc < i);
          st.qsa[i].kv = qsa_kv_cache_view(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx,
                                           base + qsa_kv_off[static_cast<std::size_t>(i)], use_ld2);
          if (use_ld2) {
            st.qsa[i].kv.anchor_k = st.qsa[static_cast<std::size_t>(anc)].kv.k;
            st.qsa[i].kv.anchor_k_scale = st.qsa[static_cast<std::size_t>(anc)].kv.k_scale;
            st.qsa[i].kv.anchor_v = st.qsa[static_cast<std::size_t>(anc)].kv.v;
            st.qsa[i].kv.anchor_v_scale = st.qsa[static_cast<std::size_t>(anc)].kv.v_scale;
            st.qsa[i].kv.anchor_bms_k = st.qsa[static_cast<std::size_t>(anc)].kv.bms_k;
            st.qsa[i].kv.anchor_bms_v = st.qsa[static_cast<std::size_t>(anc)].kv.bms_v;
          }
          if (cfg.has_qsa_indexer()) {
            st.qsa[i].idx_ring = DeviceBuffer(16ull * cfg.indexer_head_dim * 2);
            st.qsa[i].idx_block_keys_ptr = base + qsa_idx_off[static_cast<std::size_t>(i)];
          }
        }
        if (w.mtp.loaded) {
          st.mtp_qsa.kv = qsa_kv_cache_view(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx,
                                            base + mtp_kv_off, false);
          if (cfg.has_qsa_indexer()) {
            st.mtp_qsa.idx_ring = DeviceBuffer(16ull * cfg.indexer_head_dim * 2);
            st.mtp_qsa.idx_block_keys_ptr = base + mtp_idx_off;
          }
          mtp_bound_vmm = true;
        }
        if (w.dmtp.loaded) {
          st.dmtp_full_k_ptr = reinterpret_cast<__nv_bfloat16*>(base + dmtp_k_off);
          st.dmtp_full_v_ptr = reinterpret_cast<__nv_bfloat16*>(base + dmtp_v_off);
          st.dmtp_full_scales_ptr =
              st.dmtp_fp8 ? reinterpret_cast<float*>(base + dmtp_s_off) : nullptr;
          dmtp_bound_vmm = true;
        }
        spdlog::info(
            "qwunner: VMM demand-paged KV ready ({} QSA layers{}{}, reserved {:.1f} MiB VA for {} "
            "tok, mapped {:.1f} MiB for {} tok)",
            n_qsa, mtp_bound_vmm ? " + MTP" : "", dmtp_bound_vmm ? " + DMTP" : "",
            double(st.kv_vmm->reserved_bytes()) / double(1ull << 20), max_ctx,
            double(st.kv_vmm->mapped_bytes()) / double(1ull << 20), st.kv_vmm->mapped_tokens());
      }
    }

    if (!st.kv_vmm) {
      for (int i = 0; i < n_qsa; ++i) {
        const int anc = qsa_anchor[static_cast<std::size_t>(i)];
        const bool use_ld2 = (kv_fmt == KvFormat::K4V4 && anc >= 0 && anc < i);
        const std::size_t kv_bytes =
            qsa_kv_layer_bytes(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx, use_ld2);
        st.qsa[i].kv_buf = DeviceBuffer(kv_bytes);
        st.qsa[i].kv = qsa_kv_cache_view(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx,
                                         st.qsa[i].kv_buf.p, use_ld2);
        if (use_ld2) {
          st.qsa[i].kv.anchor_k = st.qsa[static_cast<std::size_t>(anc)].kv.k;
          st.qsa[i].kv.anchor_k_scale = st.qsa[static_cast<std::size_t>(anc)].kv.k_scale;
          st.qsa[i].kv.anchor_v = st.qsa[static_cast<std::size_t>(anc)].kv.v;
          st.qsa[i].kv.anchor_v_scale = st.qsa[static_cast<std::size_t>(anc)].kv.v_scale;
          st.qsa[i].kv.anchor_bms_k = st.qsa[static_cast<std::size_t>(anc)].kv.bms_k;
          st.qsa[i].kv.anchor_bms_v = st.qsa[static_cast<std::size_t>(anc)].kv.bms_v;
        }
        if (cfg.has_qsa_indexer()) {
          st.qsa[i].idx_ring = DeviceBuffer(16ull * cfg.indexer_head_dim * 2);
          st.qsa[i].idx_block_keys = DeviceBuffer(idx_bytes);
          st.qsa[i].idx_block_keys_ptr = st.qsa[i].idx_block_keys.p;
        }
      }
    }
  }

  if (w.mtp.loaded && !mtp_bound_vmm) {
    const std::size_t kv_bytes = qsa_kv_layer_bytes(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx);
    st.mtp_qsa.kv_buf = DeviceBuffer(kv_bytes);
    st.mtp_qsa.kv = qsa_kv_cache_view(kv_fmt, cfg.qsa_kv_heads, cfg.qsa_head_dim, max_ctx,
                                      st.mtp_qsa.kv_buf.p);
    if (cfg.has_qsa_indexer()) {
      const std::int32_t max_blocks = (max_ctx + cfg.indexer_block - 1) / cfg.indexer_block;
      st.mtp_qsa.idx_ring = DeviceBuffer(16ull * cfg.indexer_head_dim * 2);
      st.mtp_qsa.idx_block_keys =
          DeviceBuffer(qsa_indexer_block_bytes(max_blocks, cfg.indexer_head_dim, st.idx_format));
      st.mtp_qsa.idx_block_keys_ptr = st.mtp_qsa.idx_block_keys.p;
    }
  }

  const std::size_t ple_hist = static_cast<std::size_t>(cfg.ple_conv_taps - 1) * cfg.ple_conv_dilation;
  st.ple.resize(cfg.ple_layers.size());
  for (auto& ps : st.ple) {
    ps.conv_state = DeviceBuffer(ple_hist * cfg.stream_hidden() * 2);
  }

  if (w.dflash.loaded) {
    const std::size_t ring_b = static_cast<std::size_t>(kDflashRingCapacity) * kDflashKvDim * 2;
    st.dflash_k_ring.resize(static_cast<std::size_t>(w.dflash.num_layers));
    st.dflash_v_ring.resize(static_cast<std::size_t>(w.dflash.num_layers));
    for (int l = 0; l < w.dflash.num_layers; ++l) {
      st.dflash_k_ring[l] = DeviceBuffer(ring_b);
      st.dflash_v_ring[l] = DeviceBuffer(ring_b);
    }
  }

  if (w.dmtp.loaded) {
    const int n_ring = std::max(0, w.dmtp.num_layers - 1);
    const std::size_t ring_b = static_cast<std::size_t>(kDmtpRing) * kDmtpKvDim * sizeof(__nv_bfloat16);
    st.dmtp_k_ring.resize(static_cast<std::size_t>(n_ring));
    st.dmtp_v_ring.resize(static_cast<std::size_t>(n_ring));
    for (int l = 0; l < n_ring; ++l) {
      st.dmtp_k_ring[l] = DeviceBuffer(ring_b);
      st.dmtp_v_ring[l] = DeviceBuffer(ring_b);
    }
    if (!dmtp_bound_vmm) {
      const std::size_t row_b =
          static_cast<std::size_t>(kDmtpKvDim) * (st.dmtp_fp8 ? 1ull : sizeof(__nv_bfloat16));
      const std::size_t full_b = static_cast<std::size_t>(max_ctx) * row_b;
      st.dmtp_full_k_buf = DeviceBuffer(full_b);
      st.dmtp_full_v_buf = DeviceBuffer(full_b);
      st.dmtp_full_k_ptr = static_cast<__nv_bfloat16*>(st.dmtp_full_k_buf.p);
      st.dmtp_full_v_ptr = static_cast<__nv_bfloat16*>(st.dmtp_full_v_buf.p);
      if (st.dmtp_fp8) {
        st.dmtp_full_scales_buf = DeviceBuffer(static_cast<std::size_t>(max_ctx) * 4ull * sizeof(float));
        st.dmtp_full_scales_ptr = static_cast<float*>(st.dmtp_full_scales_buf.p);
      }
    }
  }

  st.reset(cfg, stream);
  return st;
}

void ModelState::reset(const ModelConfig& cfg, cudaStream_t stream) {
  pos = 0;
  rope_delta = 0;
  cached_tokens.clear();
  cached_vision_images.clear();
  clear_gdn_pending(stream);
  for (auto& g : gdn) {
    CUDA_CHECK(cudaMemsetAsync(g.recurrent.p, 0, g.recurrent.bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(g.conv.p, 0, g.conv.bytes, stream));
  }
  const std::int32_t eos = cfg.eos_token_ids.empty() ? cfg.bos_token_id : cfg.eos_token_ids.back();
  for (auto& p : ple) {
    CUDA_CHECK(cudaMemsetAsync(p.conv_state.p, 0, p.conv_state.bytes, stream));
    p.history = PleNgramHistory::start(eos);
  }
  for (auto& b : dflash_k_ring) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.bytes, stream));
  for (auto& b : dflash_v_ring) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.bytes, stream));
  for (auto& b : dmtp_k_ring) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.bytes, stream));
  for (auto& b : dmtp_v_ring) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.bytes, stream));
  if (slab) slab->reset(stream);
}

void ModelState::clear_gdn_pending(cudaStream_t stream) {
  gdn_pending = {0, 0};
  if (gdn_pending_dev.p != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(gdn_pending_dev.p, &gdn_pending, sizeof(gdn_pending),
                               cudaMemcpyHostToDevice, stream));
  }
}

void ModelState::commit_gdn_replay(const ModelConfig& /*cfg*/, std::int32_t committed,
                                   cudaStream_t stream) {
  if (gdn.empty() || committed <= 0) return;
  const std::int32_t write_bank = (gdn_pending.commit > 0) ? (gdn_pending.bank ^ 1) : 0;
  gdn_pending = {committed, write_bank};
  if (gdn_pending_dev.p != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(gdn_pending_dev.p, &gdn_pending, sizeof(gdn_pending),
                               cudaMemcpyHostToDevice, stream));
  }
}

void ModelState::flush_gdn_pending(const ModelConfig& cfg, cudaStream_t stream) {
  if (gdn.empty() || gdn_pending.commit <= 0) return;
  gdn_replay_commit_all(static_cast<float* const*>(gdn_rec_ptrs.p),
                        static_cast<__nv_bfloat16* const*>(gdn_conv_ptrs.p),
                        static_cast<const __nv_bfloat16*>(gdn_replay_qkv.p),
                        static_cast<const __nv_bfloat16*>(gdn_replay_conv_out.p),
                        static_cast<const float*>(gdn_replay_g.p),
                        static_cast<const float*>(gdn_replay_beta.p),
                        static_cast<std::int32_t>(gdn.size()), kGdnMaxReplayT, make_gdn_geom(cfg),
                        gdn_pending.commit, cfg.rms_eps, stream, gdn_pending.bank,
                        kGdnReplayBanks);
  clear_gdn_pending(stream);
}

GdnPleSnapshot ModelState::snapshot_recurrent(cudaStream_t stream) const {
  GdnPleSnapshot s;
  s.gdn_rec.reserve(gdn.size());
  s.gdn_conv.reserve(gdn.size());
  for (const auto& g : gdn) {
    DeviceBuffer r(g.recurrent.bytes), c(g.conv.bytes);
    CUDA_CHECK(cudaMemcpyAsync(r.p, g.recurrent.p, r.bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(c.p, g.conv.p, c.bytes, cudaMemcpyDeviceToDevice, stream));
    s.gdn_rec.push_back(std::move(r));
    s.gdn_conv.push_back(std::move(c));
  }
  for (const auto& p : ple) {
    DeviceBuffer c(p.conv_state.bytes);
    CUDA_CHECK(cudaMemcpyAsync(c.p, p.conv_state.p, c.bytes, cudaMemcpyDeviceToDevice, stream));
    s.ple_conv.push_back(std::move(c));
    s.ple_hist.push_back(p.history);
  }
  return s;
}

void ModelState::restore_recurrent(const GdnPleSnapshot& snap, cudaStream_t stream) {
  clear_gdn_pending(stream);
  for (std::size_t i = 0; i < gdn.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(gdn[i].recurrent.p, snap.gdn_rec[i].p, gdn[i].recurrent.bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gdn[i].conv.p, snap.gdn_conv[i].p, gdn[i].conv.bytes,
                               cudaMemcpyDeviceToDevice, stream));
  }
  for (std::size_t i = 0; i < ple.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(ple[i].conv_state.p, snap.ple_conv[i].p, ple[i].conv_state.bytes,
                               cudaMemcpyDeviceToDevice, stream));
    ple[i].history = snap.ple_hist[i];
  }
}

ForwardWorkspace ForwardWorkspace::allocate(const ModelConfig& cfg, std::int32_t max_T,
                                            std::int32_t max_ctx, const DFlashWeights* dflash,
                                            std::int32_t loop_passes, std::int32_t loop_gate_rank,
                                            const DmtpWeights* dmtp,
                                            const LoopAdapterWeights* loop_adapter) {
  ForwardWorkspace ws;
  ws.max_T = max_T;
  ws.max_blocks = cfg.has_qsa_indexer() ? ((max_ctx + cfg.indexer_block - 1) / cfg.indexer_block) : 0;
  const std::size_t T = static_cast<std::size_t>(max_T);
  const std::size_t H = static_cast<std::size_t>(cfg.hidden);
  const std::size_t SH = static_cast<std::size_t>(cfg.stream_hidden());

  // Dedicated buffers (live across phases or across steps).
  ws.tokens_dev = DeviceBuffer(T * 4);
  ws.positions_dev = DeviceBuffer(T * 4);
  ws.rope_delta_dev = DeviceBuffer(sizeof(std::int32_t));
  CUDA_CHECK(cudaMemset(ws.rope_delta_dev.p, 0, sizeof(std::int32_t)));
  ws.rope_delta_synced = 0;
  ws.mrope_pos_dev = DeviceBuffer(3ull * (T + 1) * sizeof(std::int32_t));
  ws.vision_chunk_pos_dev = DeviceBuffer(T * sizeof(std::int32_t));
  ws.X = DeviceBuffer(T * SH * 4);
  ws.X_last_save = DeviceBuffer(SH * 4);
  ws.Xn = DeviceBuffer(T * SH * 2);
  ws.gr_inj = DeviceBuffer(T * cfg.streams * 4);
  ws.mix = DeviceBuffer(T * H * 2);
  ws.attn_y = DeviceBuffer(T * H * 2);
  ws.ffn_y = DeviceBuffer(T * H * 4);

  if (cfg.has_ple()) {
    ws.ple_c = DeviceBuffer(T * SH * 2);  // stays outside phase_arena for deferred verify commit!
    ws.ple_mapped_staging = MappedHostBuffer(T * cfg.ple_embed_dim * 2);
    ws.ple_ready_flag = MappedHostBuffer(sizeof(std::uint32_t));
    ws.ple_expected_seq = DeviceBuffer(sizeof(std::uint32_t));
    CUDA_CHECK(cudaMemset(ws.ple_expected_seq.p, 0, sizeof(std::uint32_t)));
    ws.ple_row_ids.resize(T * cfg.ple_total_heads());
  }

  ws.mtp_emb = DeviceBuffer(H * 2);
  ws.mtp_enorm = DeviceBuffer(H * 2);
  ws.mtp_hnorm = DeviceBuffer(SH * 2);
  ws.mtp_eproj = DeviceBuffer(H * 2);
  ws.mtp_hproj = DeviceBuffer(SH * 2);
  ws.mtp_X = DeviceBuffer(SH * 4);

  if (dflash != nullptr && dflash->loaded) {
    ws.dflash_max_ctx_rows = std::min<std::int32_t>(max_T, kDflashRingCapacity);
    const std::size_t cr = static_cast<std::size_t>(ws.dflash_max_ctx_rows);
    ws.dflash_feat = DeviceBuffer(cr * kDflashNumTaps * kDflashHidden * 2);
    ws.dflash_ctx = DeviceBuffer(cr * kDflashHidden * 2);
    ws.dflash_ctx_kv = DeviceBuffer(cr * 2 * kDflashKvDim * 2);
    ws.dflash_ctx_kv_all =
        DeviceBuffer(static_cast<std::size_t>(dflash->num_layers) * cr * 2 * kDflashKvDim * 2);
    ws.dflash_drafts_out = DeviceBuffer(kDflashDraftSlots * 4);
    ws.dflash_conf_out = DeviceBuffer(kDflashDraftSlots * 4);
    ws.dflash_anchor_dev = DeviceBuffer(4);
    ws.dflash_frontier_dev = DeviceBuffer(4);
    ws.dflash_supp_ids = DeviceBuffer(kDflashMaxSupplement * 4);
    ws.dflash_supp_count = DeviceBuffer(4);
    CUDA_CHECK(cudaMemset(ws.dflash_supp_count.p, 0, 4));
  } else if (dmtp != nullptr && dmtp->loaded) {
    ws.dflash_max_ctx_rows = max_T;
    const std::size_t cr = static_cast<std::size_t>(ws.dflash_max_ctx_rows);
    const std::size_t nt = dmtp->target_layer_ids.size();
    ws.dflash_feat = DeviceBuffer(cr * nt * H * 2);
    ws.dflash_ctx = DeviceBuffer(cr * H * 2);
    ws.dflash_drafts_out = DeviceBuffer(kDflashDraftSlots * 4);
    ws.dflash_conf_out = DeviceBuffer(kDflashDraftSlots * 4);
    ws.dflash_anchor_dev = DeviceBuffer(4);
    ws.dflash_frontier_dev = DeviceBuffer(4);
    ws.dflash_supp_ids = DeviceBuffer(kDflashMaxSupplement * 4);
    ws.dflash_supp_count = DeviceBuffer(4);
    ws.dmtp_mtp_h = DeviceBuffer(H * 2);
    CUDA_CHECK(cudaMemset(ws.dflash_supp_count.p, 0, 4));
  }

  // Single aliased Phase Arena overlaying 6 mutually exclusive scratch phases (saves ~275-350 MiB VRAM!):
  //   Phase 0: GR read (gr_down_f32, gr_r, gr_up_f32)
  //   Phase 1: PLE (ple_E, ple_K, ple_V, ple_sig)
  //   Phase 2: GDN (gdn_qkvz, gdn_ab, gdn_g, gdn_beta, gdn_conv_out, gdn_core, gdn_normed)
  //   Phase 3: QSA (qsa_qkv/q/k/attn_out, idx_*, plus sub-overlay max(idx_scores, qsa_attn_ws))
  //   Phase 4: FFN/MoE (moe_*, moe_dedup_*, mlp_gate_up, mlp_act, shared_*)
  //   Phase 5: DFlash2 draft-block body (dflash_x..dflash_supp_logits)
  struct PhaseCarver {
    std::uint8_t* base = nullptr;
    std::size_t off = 0;
    std::size_t peak = 0;
    static constexpr std::size_t align_up(std::size_t v) noexcept { return (v + 255ull) & ~255ull; }
    DeviceView take(std::size_t bytes) noexcept {
      if (bytes == 0) return {};
      const std::size_t at = off;
      off = align_up(off + bytes);
      if (off > peak) peak = off;
      return DeviceView{base ? (base + at) : nullptr, bytes};
    }
    void reset_phase() noexcept { off = 0; }
  };

  auto carve_phases = [&](std::uint8_t* base) -> std::size_t {
    PhaseCarver c{base, 0, 0};

    // Phase 0: GR read scratch
    c.reset_phase();
    if (cfg.has_gr()) {
      ws.gr_down_f32 = c.take(T * cfg.gr_lowrank * 4);
      ws.gr_r = c.take(T * cfg.gr_lowrank * 2);
      ws.gr_up_f32 = c.take(T * SH * 4);
    }
    const std::size_t p0_end = c.off;

    // Phase 1: PLE scratch
    c.reset_phase();
    if (cfg.has_ple()) {
      ws.ple_E = c.take(T * cfg.ple_embed_dim * 2);
      ws.ple_K = c.take(T * SH * 2);
      ws.ple_V = c.take(T * H * 2);
      ws.ple_sig = c.take(T * cfg.streams * 4);
    }

    // Phase 2: GDN scratch
    c.reset_phase();
    if (cfg.num_gdn_layers() > 0) {
      ws.gdn_qkvz = c.take(T * cfg.gdn_qkvz_rows() * 2);
      ws.gdn_ab = c.take(T * 2 * cfg.gdn_v_heads * 4);
      ws.gdn_g = c.take(T * cfg.gdn_v_heads * 4);
      ws.gdn_beta = c.take(T * cfg.gdn_v_heads * 4);
      ws.gdn_conv_out = c.take(T * cfg.gdn_conv_channels() * 2);
      ws.gdn_core = c.take(T * cfg.gdn_val_dim() * 2);
      ws.gdn_normed = c.take(T * cfg.gdn_val_dim() * 2);
    }

    // Phase 3: QSA scratch (idx_scores finishes before qsa_attention starts -> sub-overlaid!)
    c.reset_phase();
    if (cfg.num_qsa_layers() > 0) {
      ws.qsa_qkv = c.take(T * cfg.qsa_qkv_rows() * 2);
      ws.qsa_q = c.take(T * cfg.qsa_heads * cfg.qsa_head_dim * 2);
      ws.qsa_k = c.take(T * cfg.qsa_kv_heads * cfg.qsa_head_dim * 2);
      ws.qsa_attn_out = c.take(T * cfg.qsa_heads * cfg.qsa_head_dim * 2);
      if (cfg.has_qsa_indexer()) {
        ws.idx_qk = c.take(T * cfg.indexer_rows() * 2);
        ws.idx_q = c.take(T * cfg.indexer_heads * cfg.indexer_head_dim * 2);
        ws.idx_selected = c.take(T * cfg.indexer_top_blocks() * 4);
        ws.idx_counts = c.take(T * 4);
      }
      const std::size_t qsa_sub_base = c.off;
      const std::size_t qsa_ws_b =
          qsa_attention_workspace_bytes(max_T, cfg.qsa_heads, cfg.qsa_head_dim);
      if (qsa_ws_b > 0) ws.qsa_attn_ws = c.take(qsa_ws_b);
      if (cfg.has_qsa_indexer()) {
        c.off = qsa_sub_base;
        ws.idx_scores = c.take(qsa_indexer_workspace_bytes());
      }
    }

    // Phase 4: FFN / MoE scratch
    c.reset_phase();
    if (cfg.has_moe()) {
      ws.moe_logits = c.take(T * cfg.num_experts * 4);
      ws.moe_idx = c.take(T * cfg.top_k * 4);
      ws.moe_wts = c.take(T * cfg.top_k * 4);
      ws.moe_act = c.take(T * cfg.top_k * cfg.moe_inter * 2);
      const std::size_t max_slots = static_cast<std::size_t>(8) * cfg.top_k;
      ws.moe_dedup_num = c.take(sizeof(std::int32_t));
      ws.moe_dedup_experts = c.take(max_slots * sizeof(std::int32_t));
      ws.moe_dedup_mask = c.take(max_slots);
      ws.moe_dedup_slots = c.take(max_slots * 8);
      ws.moe_dedup_partials = c.take(max_slots * H * sizeof(float));
      ws.moe_dedup.num_unique = static_cast<std::int32_t*>(ws.moe_dedup_num.p);
      ws.moe_dedup.unique_expert = static_cast<std::int32_t*>(ws.moe_dedup_experts.p);
      ws.moe_dedup.token_mask = static_cast<std::uint8_t*>(ws.moe_dedup_mask.p);
      ws.moe_dedup.slot_for_tok = static_cast<std::uint8_t*>(ws.moe_dedup_slots.p);
      ws.moe_dedup.down_partials = static_cast<float*>(ws.moe_dedup_partials.p);
    }
    const std::size_t max_dense_i =
        static_cast<std::size_t>(std::max(cfg.dense_inter, cfg.shared_inter));
    if (max_dense_i > 0) {
      ws.mlp_gate_up = c.take(T * 2 * max_dense_i * 2);
      ws.mlp_act = c.take(T * max_dense_i * 2);
      ws.shared_gate_l = c.take(T * 4);
      ws.shared_out = c.take(T * H * 2);
    }

    // Phase 5: DFlash2 / DMTP draft-block body scratch (never concurrent with forward_body!)
    c.reset_phase();
    if (dflash != nullptr && dflash->loaded) {
      ws.dflash_x = c.take(kDflashBlockSize * kDflashHidden * 2);
      ws.dflash_n = c.take(kDflashBlockSize * kDflashHidden * 2);
      ws.dflash_conv_proj = c.take(kDflashBlockSize * 512 * 2);
      ws.dflash_conv_in = c.take(kDflashBlockSize * kDflashHidden * 2);
      ws.dflash_qkv = c.take(kDflashBlockSize * (kDflashHidden + 2 * kDflashKvDim) * 2);
      ws.dflash_q = c.take(kDflashBlockSize * kDflashHidden * 2);
      ws.dflash_k = c.take(kDflashBlockSize * kDflashKvDim * 2);
      ws.dflash_v = c.take(kDflashBlockSize * kDflashKvDim * 2);
      ws.dflash_attn_out = c.take(kDflashBlockSize * kDflashHidden * 2);
      ws.dflash_sub_out = c.take(kDflashBlockSize * kDflashHidden * 2);
      ws.dflash_mlp_gate_up = c.take(static_cast<std::size_t>(kDflashBlockSize) * 2 * dflash->inter * 2);
      ws.dflash_mlp_act = c.take(static_cast<std::size_t>(kDflashBlockSize) * dflash->inter * 2);
      ws.dflash_attn_ws = c.take(dflash_attn_workspace_bytes());
      ws.dflash_g = c.take(kDflashDraftSlots * kDflashSelectorRank * 4);
      ws.dflash_topk_ws = c.take(dflash_topk_workspace_bytes());
      ws.dflash_topk_vals = c.take(kDflashDraftSlots * kDflashSelectorTopK * 4);
      ws.dflash_topk_ids = c.take(kDflashDraftSlots * kDflashSelectorTopK * 4);
      ws.dflash_supp_logits = c.take(kDflashDraftSlots * kDflashMaxSupplement * 4);
    } else if (dmtp != nullptr && dmtp->loaded) {
      // DMTP runs `run_gr_read` (Phase 0) inside each block layer, so start Phase 5b after `p0_end`!
      c.off = p0_end;
      const std::size_t B = static_cast<std::size_t>(kDmtpBlock);
      const std::size_t conv_proj_dim = static_cast<std::size_t>(4 * (dmtp->hidden / 16));
      ws.dmtp_S = c.take(B * SH * sizeof(float));
      ws.dmtp_qkvg = c.take(B * kDmtpQkvgRows * 2);
      ws.dmtp_q = c.take(B * kDmtpQDim * 2);
      ws.dmtp_k = c.take(B * kDmtpKvDim * 2);
      ws.dmtp_v = c.take(B * kDmtpKvDim * 2);
      ws.dmtp_attn = c.take(B * kDmtpQDim * 2);
      ws.dmtp_attn_ws = c.take(dmtp_attn_workspace_bytes());
      ws.dmtp_gate_up = c.take(B * 2 * static_cast<std::size_t>(dmtp->inter) * 2);
      ws.dmtp_mlp_h = c.take(B * static_cast<std::size_t>(dmtp->inter) * 2);
      ws.dmtp_cond_n = c.take(H * 2);
      ws.dmtp_cond_r = c.take(256ull * 2);
      ws.dmtp_cond_delta = c.take(H * 2);
      ws.dflash_conv_proj = c.take(B * conv_proj_dim * 2);
      ws.dflash_conv_in = c.take(B * H * 2);
      ws.dflash_sub_out = c.take(B * H * 2);
      ws.dflash_g = c.take(kDflashDraftSlots * static_cast<std::size_t>(dmtp->selector_rank) * 4);
      ws.dflash_topk_ws = c.take(dflash_topk_workspace_bytes());
      ws.dflash_topk_vals = c.take(kDflashDraftSlots * kDflashSelectorTopK * 4);
      ws.dflash_topk_ids = c.take(kDflashDraftSlots * kDflashSelectorTopK * 4);
      ws.dflash_supp_logits = c.take(kDflashDraftSlots * kDflashMaxSupplement * 4);

      // Phase 6: DMTP context KV materialization scratch (runs only after forward_body!)
      c.reset_phase();
      ws.dmtp_ctx_n = c.take(T * H * 2);
      ws.dmtp_ctx_kv = c.take(T * 2 * kDmtpKvDim * 2);
    }
    if (loop_adapter != nullptr && loop_adapter->loaded()) {
      // Phase 7: Pre-trained loop adapter WorkspaceEntry / CrossPassMixer scratch (between layers!)
      c.reset_phase();
      const std::size_t max_r = static_cast<std::size_t>(
          std::max(loop_adapter->config().entry_rank, loop_adapter->config().mixer_rank));
      ws.loop_cat = c.take(T * (2 * SH) * 2);
      ws.loop_mid = c.take(T * max_r * 2);
      ws.loop_delta = c.take(T * SH * 2);
    }
    return c.peak;
  };

  const std::size_t phase_bytes = carve_phases(nullptr);
  if (phase_bytes > 0) {
    ws.phase_arena = DeviceBuffer(phase_bytes);
    carve_phases(static_cast<std::uint8_t*>(ws.phase_arena.p));
  }

  ws.logits = DeviceBuffer(8ull * static_cast<std::size_t>(cfg.vocab) * 4);
  if (cfg.hidden % 256 == 0 && cfg.vocab >= 4096) {
    ws.bp_ws = DeviceBuffer(bitplane_lmhead_workspace_bytes(cfg.vocab, cfg.hidden));
  }
  ws.argmax_out = DeviceBuffer(8 * 4);
  ws.accepted_out = DeviceBuffer(8 * 4);
  ws.eff_temp_out = DeviceBuffer(8 * 4);
  ws.logit_stats_out = DeviceBuffer(8 * 4 * 4);
  ws.sampler_scratch = DeviceBuffer(gpu_sampler_scratch_bytes(8));
  ws.sampler_specs = DeviceBuffer(8 * sizeof(RowThermalSpec));
  ws.sampler_drafts = DeviceBuffer(8 * 4);
  ws.sampler_recent = DeviceBuffer(1024 * 4);
  ws.sampler_batch = DeviceBuffer(8 * 4);
  ws.dequant_ws = DeviceBuffer(64ull << 20);
  ws.aux_dequant_ws = DeviceBuffer(4ull << 20);

  // Phase 3 control plane buffers (dynamic 4-stage depth taps, CUDA-graph-safe steering & Lexotomy).
  for (int d = 0; d < ForwardWorkspace::kNumTaps; ++d) {
    const int li = ((d + 1) * cfg.layers) / ForwardWorkspace::kNumTaps - 1;
    ws.tap_layers[d] = std::clamp(li, 0, std::max(0, cfg.layers - 1));
  }
  ws.taps_bf16 = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kNumTaps) * H * 2);
  ws.xeno_taps_bf16 = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * H * 2);
  ws.tap_X_f32 = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kNumTaps) * SH * 4);
  ws.tap_stream_rms = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kNumTaps) * cfg.streams * 4);
  ws.steer_vec_dev = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * SH * 4);
  ws.steer_scale_dev = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * 4);
  ws.ablate_vecs_dev = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kMaxAblate) * H * 4);
  ws.ablate_betas_dev = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kMaxAblate) * 4);
  ws.ablate_smasks_dev = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kMaxAblate) * 4);
  ws.ablate_layer_mask_dev = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * 4);
  ws.cb_global_scale_dev = DeviceBuffer(sizeof(float));
  ws.lex_ids_dev = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kMaxLexRules) * 4);
  ws.lex_biases_dev = DeviceBuffer(static_cast<std::size_t>(ForwardWorkspace::kMaxLexRules) * 4);
  ws.lex_count_dev = DeviceBuffer(4);
  ws.extract_buf = DeviceBuffer(H * 2);
  ws.all_layers_X = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * SH * 4);
  ws.patch_vec_dev = DeviceBuffer(H * sizeof(float));
  CUDA_CHECK(cudaMemset(ws.steer_scale_dev.p, 0, ws.steer_scale_dev.bytes));
  CUDA_CHECK(cudaMemset(ws.ablate_betas_dev.p, 0, ws.ablate_betas_dev.bytes));
  CUDA_CHECK(cudaMemset(ws.ablate_smasks_dev.p, 0, ws.ablate_smasks_dev.bytes));
  CUDA_CHECK(cudaMemset(ws.ablate_layer_mask_dev.p, 0, ws.ablate_layer_mask_dev.bytes));
  CUDA_CHECK(cudaMemset(ws.cb_global_scale_dev.p, 0, ws.cb_global_scale_dev.bytes));
  CUDA_CHECK(cudaMemset(ws.lex_count_dev.p, 0, ws.lex_count_dev.bytes));

  ws.loop_gate_rank = std::clamp(loop_gate_rank, 4, 64);
  ws.loop_gate_stride = gr_loop_gate_param_count(cfg.streams, cfg.hidden, ws.loop_gate_rank);
  if (loop_passes > 1) {
    ws.X_loop_entry = DeviceBuffer(T * SH * 4);
    if (loop_adapter != nullptr && loop_adapter->loaded()) {
      ws.loop_s_prev = DeviceBuffer(T * SH * 4);
      const auto& lc = loop_adapter->config();
      if (lc.loop_cd_omega != 0.0f && lc.loop_cd_ref_first && loop_passes > 2) {
        ws.loop_s_ref = DeviceBuffer(T * SH * 4);
      }
    }
    ws.loop_beta_dev = DeviceBuffer(sizeof(float));
    ws.loop_gate_active_dev = DeviceBuffer(sizeof(std::int32_t));
    ws.loop_gate_params = DeviceBuffer(
        static_cast<std::size_t>(loop_passes - 1) * static_cast<std::size_t>(ws.loop_gate_stride) *
        sizeof(float));
    ws.loop_gate_z = DeviceBuffer(T * static_cast<std::size_t>(ws.loop_gate_rank) * sizeof(float));
    CUDA_CHECK(cudaMemset(ws.loop_beta_dev.p, 0, ws.loop_beta_dev.bytes));
    CUDA_CHECK(cudaMemset(ws.loop_gate_active_dev.p, 0, ws.loop_gate_active_dev.bytes));
    CUDA_CHECK(cudaMemset(ws.loop_gate_params.p, 0, ws.loop_gate_params.bytes));
    if (cfg.has_moe()) {
      ws.loop_moe_idx_p0 = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * cfg.top_k * 4);
      ws.loop_moe_idx_p1 = DeviceBuffer(static_cast<std::size_t>(cfg.layers) * cfg.top_k * 4);
      CUDA_CHECK(cudaMemset(ws.loop_moe_idx_p0.p, 0, ws.loop_moe_idx_p0.bytes));
      CUDA_CHECK(cudaMemset(ws.loop_moe_idx_p1.p, 0, ws.loop_moe_idx_p1.bytes));
    }
  }
  ws.ctrl_pinned = MappedHostBuffer((2 * static_cast<std::size_t>(T) + 4) * sizeof(std::int32_t));
  return ws;
}

void prepare_step_inputs(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                         const std::int32_t* host_tokens, std::int32_t T, std::int32_t pos0,
                         cudaStream_t stream, bool async_ple) {
  state.ensure_capacity(pos0 + T);
  auto* pinned_i32 = static_cast<std::int32_t*>(ws.ctrl_pinned.data());
  if (ws.rope_delta_dev.p != nullptr && ws.rope_delta_synced != state.rope_delta) {
    if (pinned_i32 != nullptr) {
      pinned_i32[2 * ws.max_T + 1] = state.rope_delta;
      CUDA_CHECK(cudaMemcpyAsync(ws.rope_delta_dev.p, &pinned_i32[2 * ws.max_T + 1],
                                 sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(ws.rope_delta_dev.p, &state.rope_delta, sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
    }
    ws.rope_delta_synced = state.rope_delta;
  }
  const auto& cfg = w.cfg;
  if (pinned_i32 != nullptr && T <= ws.max_T) {
    std::int32_t* tok_h = pinned_i32;
    std::int32_t* pos_h = pinned_i32 + ws.max_T;
    std::memcpy(tok_h, host_tokens, static_cast<std::size_t>(T) * sizeof(std::int32_t));
    for (int t = 0; t < T; ++t) pos_h[t] = pos0 + t;
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens_dev.p, tok_h, static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions_dev.p, pos_h, static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
  } else {
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) pos_h[t] = pos0 + t;
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens_dev.p, host_tokens, static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions_dev.p, pos_h.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
  }

  // Gather PLE n-gram rows from mmap / resident INT4 directly into device-mapped pinned memory!
  // For decode/verify (`async_ple && T <= 16`), dispatches the persistent 16-thread work-stealing
  // pool asynchronously so it overlaps behind CUDA graph launch + Layer 0!
  if (!w.ples.empty() && ws.ple_ready_flag.data() != nullptr) {
    ws.ple_seq_counter += 1;
    const std::uint32_t seq = ws.ple_seq_counter;
    if (pinned_i32 != nullptr) {
      auto* seq_h = reinterpret_cast<std::uint32_t*>(&pinned_i32[2 * ws.max_T]);
      *seq_h = seq;
      CUDA_CHECK(cudaMemcpyAsync(ws.ple_expected_seq.p, seq_h, sizeof(seq),
                                 cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(ws.ple_expected_seq.p, &seq, sizeof(seq), cudaMemcpyHostToDevice,
                                 stream));
    }
    auto* ready_h = static_cast<std::uint32_t*>(ws.ple_ready_flag.data());
    const bool use_async = (async_ple && T <= 16 && w.ples.size() == 1 && !w.ples[0].shards.empty());
    for (std::size_t pi = 0; pi < w.ples.size(); ++pi) {
      const auto& ple = w.ples[pi];
      if (ple.shards.empty()) continue;
      auto& pst = state.ple[pi];
      const std::size_t need = static_cast<std::size_t>(T) * cfg.ple_total_heads();
      if (ws.ple_row_ids.size() < need) ws.ple_row_ids.resize(need);
      ple_compute_row_ids(ple.ngram_params, host_tokens, T, pst.history, ws.ple_row_ids.data());
      pst.history = pst.history.advanced(host_tokens, T);
      if (use_async) {
        ple.gather_rows_async_begin(ws.ple_row_ids.data(), T, ws.ple_mapped_staging.data(),
                                    ready_h, seq);
      } else {
        ple.gather_rows_host(ws.ple_row_ids.data(), T, ws.ple_mapped_staging.data());
      }
    }
    if (!use_async) {
      __atomic_store_n(ready_h, seq, __ATOMIC_RELEASE);
    }
  }
}

void finish_step_inputs(const Weights& w) {
  for (const auto& ple : w.ples) {
    ple.gather_rows_async_finish();
  }
}

void forward_body(const Weights& w, ModelState& state, ForwardWorkspace& ws, std::int32_t T,
                  std::int32_t pos0_hint, bool is_decode_graph, bool all_token_logits,
                  cublasHandle_t cublas, cudaStream_t stream, const AuxStreamCtx* aux) {
  const auto& cfg = w.cfg;
  embed_gather(w.embed_dev_ptr, static_cast<const std::int32_t*>(ws.tokens_dev.p), T, cfg.hidden,
               cfg.streams, cfg.vocab, static_cast<float*>(ws.X.p), nullptr, stream);
  if (!is_decode_graph && ws.active_vision_count > 0 && ws.active_vision_embeds != nullptr &&
      ws.active_vision_chunk_pos != nullptr) {
    vision_embed_scatter(ws.active_vision_embeds, ws.active_vision_chunk_pos,
                         ws.active_vision_count, cfg.hidden, cfg.streams,
                         static_cast<float*>(ws.X.p), stream);
  }
  if (!is_decode_graph && ws.active_patch.d_unit_vec != nullptr &&
      ws.active_patch.block_idx == -1 && ws.active_patch.tok_slot >= 0 &&
      ws.active_patch.tok_slot < T) {
    if (ws.active_patch.additive) {
      gr_patch_additive(static_cast<float*>(ws.X.p), ws.active_patch.d_unit_vec,
                        ws.active_patch.tok_slot, T, cfg.hidden, cfg.streams,
                        ws.active_patch.scale, stream);
    } else {
      gr_patch_rms_matched(static_cast<float*>(ws.X.p), ws.active_patch.d_unit_vec,
                           ws.active_patch.tok_slot, T, cfg.hidden, cfg.streams,
                           ws.active_patch.scale, ws.active_patch.blend, stream);
    }
  }

  const GdnGeom gdn_g = make_gdn_geom(cfg);
  const QsaGeom qsa_g = make_qsa_geom(cfg, state.rope_scale, state.yarn_orig_ctx);

  auto run_one_layer = [&](int l, int pass, bool is_final_visit) {
    const auto& lw = w.layers[static_cast<std::size_t>(l)];
    run_layer_pre_qsa_kv(w, state, ws, l, pass, is_final_visit, T, gdn_g, qsa_g, all_token_logits,
                         cublas, stream, aux);

    if (lw.is_qsa) {
      const int qi = state.qsa_slot[static_cast<std::size_t>(l) * state.loop_passes + pass];
      const bool has_idx = (cfg.has_qsa_indexer() && lw.qsa.idx_qk_proj.view.data != nullptr);
      const __nv_bfloat16* idx_qk_ptr =
          has_idx ? static_cast<const __nv_bfloat16*>(ws.idx_qk.p) : nullptr;

      if (state.sidecar) {
        if (T <= 8) {
          state.sidecar->decode_step(qi, static_cast<const __nv_bfloat16*>(ws.qsa_q.p),
                                     static_cast<const __nv_bfloat16*>(ws.qsa_k.p),
                                     static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p), idx_qk_ptr,
                                     static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                                     static_cast<__nv_bfloat16*>(ws.qsa_attn_out.p), stream);
        } else {
          state.sidecar->prefill_step(qi, static_cast<const __nv_bfloat16*>(ws.qsa_q.p),
                                      static_cast<const __nv_bfloat16*>(ws.qsa_k.p),
                                      static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p), idx_qk_ptr,
                                      static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                                      pos0_hint, static_cast<__nv_bfloat16*>(ws.qsa_attn_out.p),
                                      stream);
        }
        linear_forward(static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), T, lw.qsa.o_proj.view,
                       ws.attn_y.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
        if (ws.lora != nullptr) {
          ws.lora->apply_qsa_o(l, static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), T,
                               static_cast<__nv_bfloat16*>(ws.attn_y.p), cfg.hidden, false, stream);
        }
      } else if (state.slab) {
        if (can_use_slab_single_shot(cfg, state, T)) {
          run_qsa_slab_handoff(w, state, ws, l, qi, T, pos0_hint, qsa_g, stream);
          run_qsa_post_kv(w, state, ws, l, qi, T, qsa_g, cublas, stream);
        } else {
          auto& qst = state.qsa[static_cast<std::size_t>(qi)];
          const bool need_wt = state.slab->prepare_seal_slots(qi, pos0_hint, T, stream);
          qsa_kv_append(qst.kv, static_cast<const __nv_bfloat16*>(ws.qsa_k.p),
                        static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p) + cfg.qsa_q_proj_rows() +
                            cfg.qsa_kv_dim(),
                        cfg.qsa_qkv_rows(), static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                        stream);
          if (need_wt) {
            state.slab->write_through_sealed(qi, pos0_hint, T, stream);
          }
          const std::int32_t* sel_ptr = nullptr;
          const std::int32_t* cnt_ptr = nullptr;
          if (has_idx) {
            qsa_indexer_prepare(idx_qk_ptr, static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                                static_cast<const float*>(lw.qsa.idx_q_norm.p),
                                static_cast<const float*>(lw.qsa.idx_k_norm.p), qsa_g,
                                static_cast<__nv_bfloat16*>(qst.idx_ring.p), qst.idx_block_keys_ptr,
                                static_cast<__nv_bfloat16*>(ws.idx_q.p), stream, state.idx_format,
                                ws.active_mrope_pos, ws.active_mrope_ld,
                                static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
            qsa_indexer_score_topk(static_cast<const __nv_bfloat16*>(ws.idx_q.p),
                                   qst.idx_block_keys_ptr,
                                   static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                   ws.idx_scores.p, static_cast<std::int32_t*>(ws.idx_selected.p),
                                   static_cast<std::int32_t*>(ws.idx_counts.p), stream,
                                   state.idx_opts);
            sel_ptr = static_cast<const std::int32_t*>(ws.idx_selected.p);
            cnt_ptr = static_cast<const std::int32_t*>(ws.idx_counts.p);
          }
          const std::int32_t slab_slots = std::max<std::int32_t>(1, state.slab->slab_tokens() / 16);
          const std::int32_t max_tiles_per_tok =
              has_idx ? std::max<std::int32_t>(
                            1, cfg.indexer_top_blocks() *
                                   std::max<std::int32_t>(1, cfg.indexer_block / 16))
                      : slab_slots;
          const std::int32_t budget = std::max<std::int32_t>(
              max_tiles_per_tok, std::min<std::int32_t>(slab_slots / 2, 2048));
          const std::int32_t B_sub = std::clamp<std::int32_t>(budget / max_tiles_per_tok, 1, 8);
          const std::int32_t chunk_end_pos = (pos0_hint >= 0) ? (pos0_hint + T - 1) : -1;
          for (std::int32_t t0 = 0; t0 < T; t0 += B_sub) {
            const std::int32_t bt = std::min<std::int32_t>(B_sub, T - t0);
            const std::int32_t* sel_sub =
                has_idx ? (sel_ptr + static_cast<std::int64_t>(t0) * cfg.indexer_top_blocks())
                        : nullptr;
            const std::int32_t* cnt_sub = has_idx ? (cnt_ptr + t0) : nullptr;
            const std::int32_t* pos_sub =
                static_cast<const std::int32_t*>(ws.positions_dev.p) + t0;
            state.slab->ensure_selected_resident(qi, sel_sub, cnt_sub, pos_sub, bt,
                                                 cfg.indexer_top_blocks(), cfg.indexer_block,
                                                 stream, chunk_end_pos);
            qsa_attention(
                qst.kv,
                static_cast<const __nv_bfloat16*>(ws.qsa_q.p) +
                    static_cast<std::int64_t>(t0) * cfg.qsa_heads * cfg.qsa_head_dim,
                static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p) +
                    static_cast<std::int64_t>(t0) * cfg.qsa_qkv_rows(),
                pos_sub, sel_sub, cnt_sub, bt, qsa_g,
                static_cast<__nv_bfloat16*>(ws.qsa_attn_out.p) +
                    static_cast<std::int64_t>(t0) * cfg.qsa_heads * cfg.qsa_head_dim,
                stream, ws.qsa_attn_ws.p, ws.qsa_attn_ws.bytes,
                (pos0_hint >= 0) ? (pos0_hint + t0) : -1, chunk_end_pos);
          }
          linear_forward(static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), T,
                         lw.qsa.o_proj.view, ws.attn_y.p, false, cublas, ws.dequant_ws.p,
                         ws.dequant_ws.bytes, stream);
          if (ws.lora != nullptr) {
            ws.lora->apply_qsa_o(l, static_cast<const __nv_bfloat16*>(ws.qsa_attn_out.p), T,
                                 static_cast<__nv_bfloat16*>(ws.attn_y.p), cfg.hidden, false,
                                 stream);
          }
        }
      } else {
        auto& qst = state.qsa[static_cast<std::size_t>(qi)];
        const bool use_aux_idx =
            (has_idx && aux != nullptr && aux->valid() && ws.aux_dequant_ws.p != nullptr &&
             (T <= 8 || T > 64));
        if (use_aux_idx && T <= 8) {
          // Decode / Verify (T <= 8): overlap full indexer pipeline on aux_stream behind QKV + fused norm/RoPE/KV!
          aux_fork(aux, stream);
          linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.idx_qk_proj.view,
                         ws.idx_qk.p, false, aux->cublas, ws.aux_dequant_ws.p,
                         ws.aux_dequant_ws.bytes, aux->stream);
          if (ws.lora != nullptr) {
            ws.lora->apply_qsa_idx_qk(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                      static_cast<__nv_bfloat16*>(ws.idx_qk.p), cfg.indexer_rows(),
                                      true, aux->stream);
          }
          qsa_indexer_prepare(idx_qk_ptr, static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                              static_cast<const float*>(lw.qsa.idx_q_norm.p),
                              static_cast<const float*>(lw.qsa.idx_k_norm.p), qsa_g,
                              static_cast<__nv_bfloat16*>(qst.idx_ring.p), qst.idx_block_keys_ptr,
                              static_cast<__nv_bfloat16*>(ws.idx_q.p), aux->stream,
                              state.idx_format, ws.active_mrope_pos, ws.active_mrope_ld,
                              static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
          qsa_indexer_score_topk(static_cast<const __nv_bfloat16*>(ws.idx_q.p),
                                 qst.idx_block_keys_ptr,
                                 static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                 ws.idx_scores.p, static_cast<std::int32_t*>(ws.idx_selected.p),
                                 static_cast<std::int32_t*>(ws.idx_counts.p), aux->stream,
                                 state.idx_opts);
          linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.qkv.view,
                         ws.qsa_qkv.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
          if (ws.lora != nullptr) {
            ws.lora->apply_qsa_qkv(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                   static_cast<__nv_bfloat16*>(ws.qsa_qkv.p), cfg.qsa_q_proj_rows(),
                                   cfg.qsa_kv_dim(), cfg.qsa_qkv_rows(), false, stream);
          }
          qsa_qk_norm_rope_kv_append(qst.kv, static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                                     static_cast<const float*>(lw.qsa.q_norm.p),
                                     static_cast<const float*>(lw.qsa.k_norm.p),
                                     static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                     static_cast<__nv_bfloat16*>(ws.qsa_q.p),
                                     static_cast<__nv_bfloat16*>(ws.qsa_k.p), stream,
                                     ws.active_mrope_pos, ws.active_mrope_ld,
                                     static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
          aux_join(aux, stream);
        } else if (use_aux_idx && T > 64) {
          // Prefill (T > 64): run QKV GEMM first (saturates TCs), then overlap indexer on aux behind fused KV append!
          linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.qkv.view,
                         ws.qsa_qkv.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
          if (ws.lora != nullptr) {
            ws.lora->apply_qsa_qkv(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                   static_cast<__nv_bfloat16*>(ws.qsa_qkv.p), cfg.qsa_q_proj_rows(),
                                   cfg.qsa_kv_dim(), cfg.qsa_qkv_rows(), false, stream);
          }
          aux_fork(aux, stream);
          linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.idx_qk_proj.view,
                         ws.idx_qk.p, false, aux->cublas, ws.aux_dequant_ws.p,
                         ws.aux_dequant_ws.bytes, aux->stream);
          if (ws.lora != nullptr) {
            ws.lora->apply_qsa_idx_qk(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                      static_cast<__nv_bfloat16*>(ws.idx_qk.p), cfg.indexer_rows(),
                                      true, aux->stream);
          }
          qsa_indexer_prepare(idx_qk_ptr, static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                              static_cast<const float*>(lw.qsa.idx_q_norm.p),
                              static_cast<const float*>(lw.qsa.idx_k_norm.p), qsa_g,
                              static_cast<__nv_bfloat16*>(qst.idx_ring.p), qst.idx_block_keys_ptr,
                              static_cast<__nv_bfloat16*>(ws.idx_q.p), aux->stream,
                              state.idx_format, ws.active_mrope_pos, ws.active_mrope_ld,
                              static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
          qsa_indexer_score_topk(static_cast<const __nv_bfloat16*>(ws.idx_q.p),
                                 qst.idx_block_keys_ptr,
                                 static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                 ws.idx_scores.p, static_cast<std::int32_t*>(ws.idx_selected.p),
                                 static_cast<std::int32_t*>(ws.idx_counts.p), aux->stream,
                                 state.idx_opts);
          qsa_qk_norm_rope_kv_append(qst.kv, static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                                     static_cast<const float*>(lw.qsa.q_norm.p),
                                     static_cast<const float*>(lw.qsa.k_norm.p),
                                     static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                     static_cast<__nv_bfloat16*>(ws.qsa_q.p),
                                     static_cast<__nv_bfloat16*>(ws.qsa_k.p), stream,
                                     ws.active_mrope_pos, ws.active_mrope_ld,
                                     static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
          aux_join(aux, stream);
        } else {
          linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.qkv.view,
                         ws.qsa_qkv.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
          if (ws.lora != nullptr) {
            ws.lora->apply_qsa_qkv(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                   static_cast<__nv_bfloat16*>(ws.qsa_qkv.p), cfg.qsa_q_proj_rows(),
                                   cfg.qsa_kv_dim(), cfg.qsa_qkv_rows(), false, stream);
          }
          qsa_qk_norm_rope_kv_append(qst.kv, static_cast<const __nv_bfloat16*>(ws.qsa_qkv.p),
                                     static_cast<const float*>(lw.qsa.q_norm.p),
                                     static_cast<const float*>(lw.qsa.k_norm.p),
                                     static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                     static_cast<__nv_bfloat16*>(ws.qsa_q.p),
                                     static_cast<__nv_bfloat16*>(ws.qsa_k.p), stream,
                                     ws.active_mrope_pos, ws.active_mrope_ld,
                                     static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
          if (has_idx) {
            linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), T, lw.qsa.idx_qk_proj.view,
                           ws.idx_qk.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                           stream);
            if (ws.lora != nullptr) {
              ws.lora->apply_qsa_idx_qk(l, static_cast<const __nv_bfloat16*>(ws.mix.p), T,
                                        static_cast<__nv_bfloat16*>(ws.idx_qk.p),
                                        cfg.indexer_rows(), false, stream);
            }
            qsa_indexer_prepare(idx_qk_ptr, static_cast<const std::int32_t*>(ws.positions_dev.p), T,
                                static_cast<const float*>(lw.qsa.idx_q_norm.p),
                                static_cast<const float*>(lw.qsa.idx_k_norm.p), qsa_g,
                                static_cast<__nv_bfloat16*>(qst.idx_ring.p), qst.idx_block_keys_ptr,
                                static_cast<__nv_bfloat16*>(ws.idx_q.p), stream, state.idx_format,
                                ws.active_mrope_pos, ws.active_mrope_ld,
                                static_cast<const std::int32_t*>(ws.rope_delta_dev.p));
            qsa_indexer_score_topk(static_cast<const __nv_bfloat16*>(ws.idx_q.p),
                                   qst.idx_block_keys_ptr,
                                   static_cast<const std::int32_t*>(ws.positions_dev.p), T, qsa_g,
                                   ws.idx_scores.p, static_cast<std::int32_t*>(ws.idx_selected.p),
                                   static_cast<std::int32_t*>(ws.idx_counts.p), stream,
                                   state.idx_opts);
          }
        }
        const std::int32_t first_pos = (T > 8 && !is_decode_graph) ? pos0_hint : -1;
        run_qsa_post_kv(w, state, ws, l, qi, T, qsa_g, cublas, stream, first_pos);
      }
    }

    run_layer_ffn_and_taps(w, state, ws, l, pass, is_final_visit, T, cublas, stream, aux);
  };

  if (state.loop_passes <= 1) {
    for (int l = 0; l < cfg.layers; ++l) run_one_layer(l, 0, true);
  } else if (w.loop_adapter.loaded()) {
    const auto& la = w.loop_adapter;
    const auto& lc = la.config();
    const std::size_t x_bytes =
        static_cast<std::size_t>(T) * static_cast<std::size_t>(cfg.stream_hidden()) * sizeof(float);

    // 1. Prelude (layers 0 .. loop_start - 1)
    for (int l = 0; l < state.loop_start; ++l) run_one_layer(l, 0, true);

    // 2. Save anchor = Prelude exit state into X_loop_entry
    CUDA_CHECK(cudaMemcpyAsync(ws.X_loop_entry.p, ws.X.p, x_bytes, cudaMemcpyDeviceToDevice, stream));

    // 3. Core pass 0 [loop_start .. loop_end]
    for (int l = state.loop_start; l <= state.loop_end; ++l) run_one_layer(l, 0, false);
    CUDA_CHECK(cudaMemcpyAsync(ws.loop_s_prev.p, ws.X.p, x_bytes, cudaMemcpyDeviceToDevice, stream));
    if (lc.loop_cd_omega != 0.0f && lc.loop_cd_ref_first && state.loop_passes > 2) {
      CUDA_CHECK(cudaMemcpyAsync(ws.loop_s_ref.p, ws.X.p, x_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    // 4. Extra core passes p = 1 .. loop_passes - 1 with HCWorkspaceEntry + HCCrossPassMixer
    for (int pass = 1; pass < state.loop_passes; ++pass) {
      const bool final_v = (pass == state.loop_passes - 1);
      const auto& epw = la.entry_pass(pass);
      loop_workspace_entry_prep(
          static_cast<const float*>(ws.X_loop_entry.p),
          static_cast<const float*>(ws.loop_s_prev.p), la.entry_norm_s_1p(), la.entry_norm_a_1p(),
          epw.gs_tanh, lc.mul_ref_rms, T, cfg.hidden, cfg.streams, cfg.rms_eps,
          static_cast<__nv_bfloat16*>(ws.loop_cat.p), static_cast<float*>(ws.X.p), stream);
      linear_forward(static_cast<const __nv_bfloat16*>(ws.loop_cat.p), T, la.entry_a(),
                     ws.loop_mid.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
      linear_forward(static_cast<const __nv_bfloat16*>(ws.loop_mid.p), T, la.entry_b(),
                     ws.loop_delta.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
      loop_workspace_entry_finish(
          static_cast<const float*>(ws.X_loop_entry.p), static_cast<const float*>(ws.X.p),
          static_cast<const __nv_bfloat16*>(ws.loop_delta.p), epw.gm_eff, lc.delta_rms_match, T,
          cfg.hidden, cfg.streams, cfg.rms_eps, static_cast<float*>(ws.X.p), stream);

      for (int l = state.loop_start; l <= state.loop_end; ++l) {
        if (const auto* m = la.mixer_for_layer(l)) {
          const auto& mpw = m->passes.at(static_cast<std::size_t>(pass - 1));
          loop_mixer_norm(static_cast<const float*>(ws.loop_s_prev.p), m->norm_1p, T, cfg.hidden,
                          cfg.streams, cfg.rms_eps, static_cast<__nv_bfloat16*>(ws.loop_cat.p),
                          stream);
          linear_forward(static_cast<const __nv_bfloat16*>(ws.loop_cat.p), T, m->mix_a,
                         ws.loop_mid.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                         stream);
          linear_forward(static_cast<const __nv_bfloat16*>(ws.loop_mid.p), T, m->mix_b,
                         ws.loop_delta.p, false, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes,
                         stream);
          loop_mixer_finish(static_cast<float*>(ws.X.p),
                            static_cast<const __nv_bfloat16*>(ws.loop_delta.p),
                            mpw.one_plus_dkappa_eff, mpw.gamma_eff, lc.delta_rms_match, T,
                            cfg.hidden, cfg.streams, cfg.rms_eps, stream);
        }
        run_one_layer(l, pass, final_v);
      }
      if (!final_v) {
        CUDA_CHECK(cudaMemcpyAsync(ws.loop_s_prev.p, ws.X.p, x_bytes, cudaMemcpyDeviceToDevice,
                                   stream));
      }
    }

    // 5. Optional LoopCD-Hidden extrapolation right before Coda
    if (lc.loop_cd_omega != 0.0f) {
      const float* s_ref = (lc.loop_cd_ref_first && state.loop_passes > 2)
                               ? static_cast<const float*>(ws.loop_s_ref.p)
                               : static_cast<const float*>(ws.loop_s_prev.p);
      loop_cd_hidden(static_cast<float*>(ws.X.p), s_ref, lc.loop_cd_omega, lc.loop_cd_rms_global,
                     T, cfg.hidden, cfg.streams, cfg.rms_eps, stream);
    }

    // 6. Epilogue (layers loop_end + 1 .. layers - 1)
    for (int l = state.loop_end + 1; l < cfg.layers; ++l) run_one_layer(l, 0, true);
  } else {
    // Existing ES-evolvable gr_loop_bridge recurrent path (100% preserved!).
    // 1. Prelude (layers 0 .. loop_start - 1)
    for (int l = 0; l < state.loop_start; ++l) run_one_layer(l, 0, true);
    // 2. Save loop entry state X_entry [T, streams, H]
    CUDA_CHECK(cudaMemcpyAsync(ws.X_loop_entry.p, ws.X.p,
                               static_cast<std::size_t>(T) * cfg.stream_hidden() * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    // 3. Recurrent middle core (loop_passes visits over [loop_start .. loop_end])
    for (int pass = 0; pass < state.loop_passes; ++pass) {
      const bool final_v = (pass == state.loop_passes - 1);
      for (int l = state.loop_start; l <= state.loop_end; ++l) {
        run_one_layer(l, pass, final_v);
      }
      if (!final_v) {
        const float* gp = static_cast<const float*>(ws.loop_gate_params.p) +
                          static_cast<std::int64_t>(pass) * ws.loop_gate_stride;
        gr_loop_bridge(static_cast<const float*>(ws.X_loop_entry.p), static_cast<float*>(ws.X.p),
                       static_cast<const float*>(ws.loop_beta_dev.p),
                       static_cast<const std::int32_t*>(ws.loop_gate_active_dev.p), gp,
                       static_cast<float*>(ws.loop_gate_z.p), T, cfg.hidden, cfg.streams,
                       ws.loop_gate_rank, stream);
      }
    }
    // 4. Epilogue (layers loop_end + 1 .. layers - 1)
    for (int l = state.loop_end + 1; l < cfg.layers; ++l) run_one_layer(l, 0, true);
  }

  run_forward_tail(w, ws, T, all_token_logits, cublas, stream, aux);
}

void forward_step(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                  const std::int32_t* host_tokens, std::int32_t T, std::int32_t pos0,
                  cublasHandle_t cublas, cudaStream_t stream, const AuxStreamCtx* aux) {
  if (T > ModelState::kGdnMaxReplayT) {
    state.flush_gdn_pending(w.cfg, stream);
  }
  // Ensure any prior chunk's PLE kernel finished reading `ws.ple_mapped_staging` before refilling it.
  if (!w.ples.empty() && ws.ple_seq_counter > 0) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const bool use_async_ple = (!state.slab && T <= 16);
  prepare_step_inputs(w, state, ws, host_tokens, T, pos0, stream, use_async_ple);
  forward_body(w, state, ws, T, pos0, /*is_decode_graph=*/false, /*all_token_logits=*/false,
               cublas, stream, aux);
  if (use_async_ple) finish_step_inputs(w);
  if (T <= ModelState::kGdnMaxReplayT && state.gdn_pending.commit > 0) {
    state.clear_gdn_pending(stream);
  }
}

std::int32_t mtp_draft_one(const Weights& w, ModelState& state, ForwardWorkspace& ws,
                           const float* prev_X_dev, std::int32_t next_token, std::int32_t pos,
                           cublasHandle_t cublas, cudaStream_t stream) {
  state.ensure_capacity(pos + 1);
  const auto& cfg = w.cfg;
  CUDA_CHECK(cudaMemcpyAsync(ws.tokens_dev.p, &next_token, 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ws.positions_dev.p, &pos, 4, cudaMemcpyHostToDevice, stream));
  mtp_layer_forward_single(w, state, ws, prev_X_dev, cublas, stream);
  // Use the L2-resident 32K draft head for 7.6x faster MTP drafting!
  std::int32_t draft_tok = 0;
  if (w.draft_head_view.data != nullptr) {
    linear_forward(static_cast<const __nv_bfloat16*>(ws.mix.p), 1, w.draft_head_view, ws.logits.p,
                   true, cublas, ws.dequant_ws.p, ws.dequant_ws.bytes, stream);
    argmax_f32(static_cast<const float*>(ws.logits.p), w.draft_head_view.n,
               static_cast<std::int32_t*>(ws.argmax_out.p), stream);
  } else {
    run_lm_head(w, ws, static_cast<const __nv_bfloat16*>(ws.mix.p), 1,
                static_cast<float*>(ws.logits.p), cublas, stream);
    argmax_f32(static_cast<const float*>(ws.logits.p), cfg.vocab,
               static_cast<std::int32_t*>(ws.argmax_out.p), stream);
  }
  CUDA_CHECK(cudaMemcpyAsync(&draft_tok, ws.argmax_out.p, 4, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (w.draft_head_view.data != nullptr && w.has_draft_vocab_map() &&
      draft_tok >= 0 && static_cast<std::size_t>(draft_tok) < w.draft_vocab_ids_host.size()) {
    draft_tok = w.draft_vocab_ids_host[static_cast<std::size_t>(draft_tok)];
  }
  return draft_tok;
}

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<ManageableGenerator>(options);
}

}  // namespace qwunner::model
