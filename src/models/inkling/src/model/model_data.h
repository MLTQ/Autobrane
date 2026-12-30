// C++ mirrors of the Python engine's model data: weights.py (constants, visit plan, Weights/Layer/Experts),
// model.py (State, Ablation, TAP_VISITS) and fast.py (projection layout, Buffers per call width).
//
// Tensors are ingine::Tensor views over device memory. Shape convention: Tensor::ne[] lists dimensions
// innermost first (ggml order), so a Python tensor of shape [a, b, c] has ne = {c, b, a}; every field
// comment below gives the Python (row-major) shape. All tensors are contiguous unless noted.
// `rm(data, dtype, {a, b, c})` builds a view from a Python-order shape.
#pragma once

#include "core/arena.h"
#include "core/host_memory.h"
#include "core/tensor.h"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace ingine::kernels::sidecar {
class Sidecar;
}

namespace ingine::model {

class CrownTori;
class KvField;
class LoraRuntime;

// ------------------------------------------------------------------------------------ weights.py constants

inline constexpr int HIDDEN = 2304;
inline constexpr int HEADS = 24, KV_HEADS = 8, HEAD_DIM = 128;
inline constexpr int D_REL = 16, REL_EXTENT = 1024, WINDOW = 1024;
inline constexpr int INTER = 1152, EXPERTS = 128, TOP_K = 8;
inline constexpr int CONV_K = 4;
inline constexpr int LAYERS = 24, BLOCK = 6;
inline constexpr int LOOP_START = 6, LOOP_END = 18, PASSES = 3, MAX_PASSES = 18;
inline constexpr int MAX_VISITS = 6 + (LOOP_END - LOOP_START) * MAX_PASSES + 6;  // 228
inline constexpr int MAX_ABLATE = 16;  // max simultaneous directional ablation directions (CUDA-graph safe)
inline constexpr int MAX_BREATH_RANK = 256;  // max low-rank Bures-Wasserstein / affine breath bridge rank (CUDA-graph safe)
inline constexpr int MAX_FULL_VISITS = 1 + 2 * MAX_PASSES + 1;                    // 38
inline constexpr int MAX_SLIDING_VISITS = MAX_VISITS - MAX_FULL_VISITS;           // 190
inline constexpr int VOCAB = 201024, UNPADDED_VOCAB = 200058;
inline constexpr int GATE_RANK = 64;
inline constexpr float EPS = 1e-6f;
inline constexpr double QK_CLIP = 22.627416997969522, REL_CLIP = 8.0;
inline constexpr double LOG_ALPHA = 0.1, LOG_FLOOR = 8192.0;
inline constexpr float GATE_SOFTCAP = 4.0f, UP_SOFTCAP = 25.0f, LOGIT_SOFTCAP = 30.0f;
inline constexpr float ROUTE_SCALE = 8.0f;
inline constexpr float FP8_MAX = 448.0f;  // largest finite float8_e4m3fn (model.FP8_MAX)
inline constexpr int KV_DIM = KV_HEADS * HEAD_DIM;  // 1024
inline constexpr std::size_t TQ4_ROW_BYTES = std::size_t(KV_HEADS) * (HEAD_DIM / 2) + std::size_t(KV_HEADS) * 2;  // 528
inline constexpr std::size_t LD2_ROW_BYTES = std::size_t(KV_HEADS) * (HEAD_DIM / 4) + std::size_t(KV_HEADS) * 4;  // 288

inline constexpr bool is_full_layer(int l) { return l == 5 || l == 11 || l == 17 || l == 23; }
inline constexpr bool is_loop_layer(int l) { return LOOP_START <= l && l < LOOP_END; }

// --------------------------------------------------------------------------------------------- visit plan

struct Visit {
  int layer;
  int pass;  // loop pass (0 outside the loop)
};

inline constexpr int NUM_VISITS = 48;
inline constexpr int NUM_FULL_VISITS = 8;
inline constexpr int NUM_SLIDING_VISITS = NUM_VISITS - NUM_FULL_VISITS;
// LoopDelta-TQ anchor full-visit index (-1 = 4-bit TQ4 anchor; >= 0 = 2-bit delta predicted from pass-0 anchor)
inline constexpr std::array<int, NUM_FULL_VISITS> FULL_ANCHOR = {-1, -1, -1, 1, 2, 1, 2, -1};

// weights.visit_plan(): layers 0-5, layers 6-17 three times, layers 18-23
inline constexpr std::array<Visit, NUM_VISITS> VISITS = [] {
  std::array<Visit, NUM_VISITS> plan{};
  int v = 0;
  for (int l = 0; l < LOOP_START; ++l) plan[v++] = {l, 0};
  for (int p = 0; p < PASSES; ++p)
    for (int l = LOOP_START; l < LOOP_END; ++l) plan[v++] = {l, p};
  for (int l = LOOP_END; l < LAYERS; ++l) plan[v++] = {l, 0};
  return plan;
}();

// model.State.ring_index / full_index: visit -> index into the sliding rings / full caches (-1: other kind)
inline constexpr std::array<int, NUM_VISITS> RING_INDEX = [] {
  std::array<int, NUM_VISITS> r{};
  int n = 0;
  for (int v = 0; v < NUM_VISITS; ++v) r[v] = is_full_layer(VISITS[v].layer) ? -1 : n++;
  return r;
}();
inline constexpr std::array<int, NUM_VISITS> FULL_INDEX = [] {
  std::array<int, NUM_VISITS> r{};
  int n = 0;
  for (int v = 0; v < NUM_VISITS; ++v) r[v] = is_full_layer(VISITS[v].layer) ? n++ : -1;
  return r;
}();

// model.TAP_VISITS: DSpark features = the partial block entering these visits, then the final normed hidden
inline constexpr std::array<int, 3> TAP_VISITS = {5, 23, 41};
inline constexpr int NUM_TAPS = 4;
// Extra intermediate full-attention loop visits captured alongside TAP_VISITS for 8-layer Xenobrane streaming:
// combined chronologically with TAP_VISITS + D3_final => {V5_L5, V11_L11p0, V17_L17p0, V23_L11p1, V29_L17p1, V35_L11p2, V41_L17p2, D3_final}
inline constexpr std::array<int, 4> EXTRA_TAP_VISITS = {11, 17, 29, 35};
inline constexpr int NUM_EXTRA_TAPS = 4;
inline constexpr int NUM_STREAM_TAPS = NUM_TAPS + NUM_EXTRA_TAPS;

// Runtime visit plan parameterized by `loop_passes` in [3, MAX_PASSES] and optional `breath_len` (0 = stock, 3 = Macro-Breath).
struct LoopPlan {
  int num_passes = PASSES;
  int breath_len = 0;  // 0 = continuous stock loop; >0 = reset un-gated p0 + TQ4 anchors every `breath_len` passes
  int num_visits = NUM_VISITS;
  int num_full_visits = NUM_FULL_VISITS;
  int num_sliding_visits = NUM_SLIDING_VISITS;
  std::array<Visit, MAX_VISITS> visits{};
  std::array<int, MAX_VISITS> ring_index{};
  std::array<int, MAX_VISITS> full_index{};
  std::array<int, MAX_VISITS> abl_visit{};  // maps visit v -> 3-pass ablation row in [0, 48)
  std::array<int, MAX_FULL_VISITS> full_anchor{};
  std::array<int, 3> tap_visits = TAP_VISITS;
  std::array<int, NUM_EXTRA_TAPS> extra_tap_visits = EXTRA_TAP_VISITS;
};

inline LoopPlan make_loop_plan(int loop_passes, int breath_len = 0) {
  LoopPlan plan;
  plan.num_passes = loop_passes;
  plan.breath_len = breath_len;
  int v = 0, r = 0, f = 0;
  int anchor_l11 = -1;
  int anchor_l17 = -1;
  auto push = [&](int l, int p, int local_p, int abl_v) {
    plan.visits[v] = {l, p};
    plan.abl_visit[v] = abl_v;
    if (is_full_layer(l)) {
      plan.ring_index[v] = -1;
      plan.full_index[v] = f;
      if (l == 11) {
        if (local_p == 0) {
          plan.full_anchor[f] = -1;
          anchor_l11 = f;
        } else {
          plan.full_anchor[f] = anchor_l11;
        }
      } else if (l == 17) {
        if (local_p == 0) {
          plan.full_anchor[f] = -1;
          anchor_l17 = f;
        } else {
          plan.full_anchor[f] = anchor_l17;
        }
      } else {
        plan.full_anchor[f] = -1;
      }
      ++f;
    } else {
      plan.ring_index[v] = r++;
      plan.full_index[v] = -1;
    }
    ++v;
  };
  for (int l = 0; l < LOOP_START; ++l) push(l, 0, 0, l);
  for (int p = 0; p < loop_passes; ++p) {
    const int local_p = (breath_len > 0) ? (p % breath_len) : p;
    const int abl_p = local_p < PASSES ? local_p : (PASSES - 1);
    for (int l = LOOP_START; l < LOOP_END; ++l)
      push(l, p, local_p, LOOP_START + abl_p * (LOOP_END - LOOP_START) + (l - LOOP_START));
  }
  for (int l = LOOP_END; l < LAYERS; ++l) push(l, 0, 0, LOOP_START + PASSES * (LOOP_END - LOOP_START) + (l - LOOP_END));
  plan.num_visits = v;
  plan.num_full_visits = f;
  plan.num_sliding_visits = r;
  plan.tap_visits = {5, 6 + 12 + 5, 6 + (loop_passes - 1) * 12 + 11};
  plan.extra_tap_visits = {11, 17, 29, 6 + (loop_passes - 1) * 12 + 5};
  return plan;
}

// ----------------------------------------------------------------------------- fast.py projection layout

// SEG_ROWS order (KERNELS.md): q | gate | rel | sink | k | v | (full layers) k_dyn | v_dyn
enum Seg : int { SEG_Q = 0, SEG_GATE, SEG_REL, SEG_SINK, SEG_K, SEG_V, SEG_K_DYN, SEG_V_DYN, NUM_SEGS };
inline constexpr std::array<int, NUM_SEGS> SEG_ROWS = {HEADS * HEAD_DIM, HEADS * HEAD_DIM, HEADS * D_REL, HEADS,
                                                       KV_DIM,           KV_DIM,           KV_HEADS * CONV_K,
                                                       KV_HEADS * CONV_K};
inline constexpr std::array<int, NUM_SEGS> SEG_INPUT = {0, 0, 0, 0, 1, 2, 1, 2};  // xin index (q, k, v inputs)
inline constexpr std::array<int, NUM_SEGS + 1> SEG_BEGIN = [] {
  std::array<int, NUM_SEGS + 1> b{};
  for (int s = 0; s < NUM_SEGS; ++s) b[s + 1] = b[s] + SEG_ROWS[s];
  return b;
}();
inline constexpr int PROJ_ROWS_SLIDING = SEG_BEGIN[SEG_K_DYN];  // 8600
inline constexpr int PROJ_ROWS_FULL = SEG_BEGIN[NUM_SEGS];      // 8664
inline constexpr int num_segs(bool full) { return full ? NUM_SEGS : SEG_K_DYN; }
inline constexpr int proj_rows(bool full) { return full ? PROJ_ROWS_FULL : PROJ_ROWS_SLIDING; }

// --------------------------------------------------------------------------------------------- helpers

// View with a Python-order (row-major) shape.
inline Tensor rm(void* data, DType dtype, std::initializer_list<std::int32_t> python_shape) {
  std::int32_t s[4] = {1, 1, 1, 1};
  const int n = static_cast<int>(python_shape.size());
  int i = n - 1;
  for (std::int32_t d : python_shape) s[i--] = d;
  switch (n) {
    case 1: return Tensor(data, dtype, {s[0]});
    case 2: return Tensor(data, dtype, {s[0], s[1]});
    case 3: return Tensor(data, dtype, {s[0], s[1], s[2]});
    default: return Tensor(data, dtype, {s[0], s[1], s[2], s[3]});
  }
}

template <class T>
inline T* ptr(const Tensor& t) {
  return static_cast<T*>(t.data);
}

// ----------------------------------------------------------------------------------------------- weights

// A dense matrix as the decoder stores it: BF16 rows, or float8_e4m3fn rows with FP32 per-row scales
// (`scale.data != nullptr`; value = fp8 * scale, see weights.dequant / dense fp8_rows).
struct Dense {
  Tensor w;      // [rows, cols] bf16 or fp8
  Tensor scale;  // [rows] fp32, or empty (data == nullptr) for BF16
  bool fp8() const { return scale.data != nullptr; }
  int rows() const { return w.ne[1]; }
  int cols() const { return w.ne[0]; }
};

enum class ExpertFormat : int { NVFP4 = 0, MXFP8 = 1, VQ2 = 2, OQ3 = 3 };  // the moe kernels' `fmt`

// weights.Experts (checkpoint encoding; see weights.py docstring)
struct Experts {
  ExpertFormat fmt = ExpertFormat::NVFP4;
  // NVFP4: w13 u8 [128, 2304, 1152], w13_scale e4m3 [128, 2304, 144], w2 u8 [128, 2304, 576],
  //        w2_scale e4m3 [128, 2304, 72], factors fp32 [128] (amax / outer_scale_denominator)
  // MXFP8: w13 e4m3 [128, 2304, 2304], w13_scale u8 (E8M0) [128, 2304, 72], w2 e4m3 [128, 2304, 1152],
  //        w2_scale u8 [128, 2304, 36], factors empty
  // VQ2:   w13 u8 [128, 2304, 576], w13_scale e4m3 [128, 2304, 144], w2 u8 [128, 2304, 288],
  //        w2_scale e4m3 [128, 2304, 72], factors fp32 [128]
  // OQ3:   w13 u8 [128, 2304, 864], w13_scale e4m3 [128, 2304, 144], w2 u8 [128, 2304, 432],
  //        w2_scale e4m3 [128, 2304, 72], factors fp32 [128]
  Tensor w13, w13_scale, w2, w2_scale;
  Tensor w13_factor, w2_factor;
};

// weights.Layer plus the per-layer derived tensors of fast.FastDecoder (_concat_projections,
// _stack_layer_params, _fp8_dense). Absent fields have data == nullptr.
struct Layer {
  int idx = 0;
  bool full = false, loop = false;

  // norms (fp32 [H])
  Tensor q_norm, k_norm, v_norm;  // full layers
  Tensor attn_norm;               // sliding layers
  Tensor mlp_norm;

  // attention projections: one [R, H] matrix in SEG order (R = proj_rows(full)); the per-projection
  // entries are row views of it (with the matching rows of its scales when FP8)
  Dense wproj;
  Dense wq, wgate, wr, wsink, wk, wv, wk_dyn, wv_dyn;
  Dense wo;  // [H, 3072]

  Tensor q_scale;   // fp32 [24, 128]
  Tensor r_scale;   // fp32 [24, 16]
  Tensor rel_proj;  // fp32 [16, 1024]
  Tensor k_static, v_static;  // full: fp32 [4, 1024] by lag (row 0 = current token)
  Tensor k_conv, v_conv;      // sliding: fp32 [1024, 4] conv1d order (tap 3 = current token)
  Tensor attn_conv, mlp_conv;  // fp32 [H, 4]
  Tensor router;       // fp32 [128, H]
  Tensor router_bias;  // fp32 [128]
  Tensor router_bf16;  // bf16 [128, H] (exact copy of the checkpoint values)
  Tensor attn_query;   // fp32 [Q, H] (Q = 3 full, 1 sliding), layers > 0
  Tensor mlp_query;    // fp32 [1, H]

  // loop layers: message gates. Stacks the kernels take, with per-gate views into them.
  Tensor qkv_gate_down;                      // bf16 [3, 64, 2H]
  Tensor qkv_gate_forget, qkv_gate_gain;     // fp32 [3, H, 64]
  Tensor qkv_gate_forget16, qkv_gate_gain16; // bf16 [3, H, 64]
  Tensor mlp1_gate_down;                     // bf16 [1, 64, 2H] (= mlp_gate_down)
  Tensor mlp1_gate_forget, mlp1_gate_gain;   // fp32 [1, H, 64]
  Tensor mlp1_gate_forget16, mlp1_gate_gain16;
  Tensor q_gate_down, k_gate_down, v_gate_down, mlp_gate_down;          // bf16 [64, 2H] views
  Tensor q_gate_forget, k_gate_forget, v_gate_forget, mlp_gate_forget;  // fp32 [H, 64] views
  Tensor q_gate_gain, k_gate_gain, v_gate_gain, mlp_gate_gain;          // fp32 [H, 64] views

  // stacked norm weights (fast._stack_layer_params)
  Tensor attn_norm3;     // fp32 [3, H]: (q, k, v) norms, or attn_norm three times
  Tensor attn_norm_mix;  // fp32 [3, H] (full) or [1, H] (sliding)
  Tensor mlp_norm1;      // fp32 [1, H]

  Experts experts;
};

// weights.Weights (+ fast.FastDecoder.final_norm1 / head_w). Owns its device memory.
struct Weights {
  std::vector<Layer> layers;  // LAYERS
  Tensor embed;               // bf16 [VOCAB, H] (padded rows kept, as weights.load)
  Tensor embed_norm;          // fp32 [H]
  Tensor final_query;         // fp32 [1, H]
  Tensor final_norm;          // fp32 [H] (also final_norm1 = [1, H] view of the same memory)
  Dense unembed;              // [UNPADDED_VOCAB, H] bf16, or FP8 rows + scales (dense_fp8)
  Tensor message_queries;     // fp32 [12, 4, H]: q, k, v, mlp per loop layer
  std::array<ExpertFormat, LAYERS> expert_formats{};
  bool dense_fp8 = false;     // wproj (+ views), wo and unembed are FP8 rows

  std::vector<DeviceBuffer> storage;  // device allocations behind the views
  HostRegion embed_host;              // non-empty when --embed-cpu pins embed.weight in host RAM
};

// model.Ablation: per visit y <- y - w * r * max(r . y - offset, floor) on the attention / MLP writes; offset 0
// with floor -FLT_MAX is the plain projection y - w * r * (r . y), floor 0 removes only what exceeds the
// offset. With detectors a write is changed only where det . y exceeds the visit's threshold. Without an
// ablation file (Ablation.none) directions and weights are zero.
struct Ablation {
  Tensor attn_dirs;  // fp32 [96, H]: rows 0..47 unit directions, rows 48..95 detectors (zero without them)
  Tensor attn_w;     // fp32 [48, 4] rows: weight, offset, floor, detector threshold
  Tensor mlp_dirs;   // fp32 [96, H]
  Tensor mlp_w;      // fp32 [48, 4]
  bool active = false;  // loaded from a file
  bool detect = false;  // the file has detectors

  std::vector<DeviceBuffer> storage;
};

// ------------------------------------------------------------------------------------------------- state

// model.State: per-request caches.
struct State {
  LoopPlan plan = make_loop_plan(PASSES);
  int max_ctx = 0;
  int full_alloc_rows = 0;  // physical allocated rows per full visit (= max_ctx normally, or field->total_cap())
  bool kv_fp8 = false;
  bool kv_tq4 = false;
  bool kv_loopdelta = false;
  bool kv_sidecar = false;
  bool kv_field = false;
  std::shared_ptr<kernels::sidecar::Sidecar> sidecar;  // non-null when kv_sidecar=true (full KV lives on secondary GPU)
  std::shared_ptr<KvField> kv_field_state;             // non-null when kv_field=true (fixed-memory Semantic Gravity Field)
  std::array<std::size_t, MAX_FULL_VISITS> full_off{};        // byte offset of visit fi inside k_full / v_full
  std::array<std::size_t, MAX_FULL_VISITS> full_row_bytes{};  // bytes per token row for visit fi
  Tensor k_ring, v_ring;      // bf16 [40, 1024, 8, 128] (sliding visits, RING_INDEX)
  Tensor ring_pos;            // int64 [40, 1024], absolute position per slot, -1 = empty
  Tensor k_full, v_full;      // bf16, fp8 e4m3, TQ4, or LoopDelta-TQ (mixed TQ4+LD2)
  Tensor conv_k, conv_v;      // fp32 [48, 3, 1024] previous 3 key/value conv inputs (oldest first)
  Tensor conv_attn, conv_mlp; // fp32 [48, 3, H]
  // Persistent live affect/concept steering & directional ablation buffers (pointers never move -> 100% CUDA-graph safe).
  Tensor steer_bias;          // fp32 [MAX_VISITS, H]
  Tensor steer_gain;          // fp32 [MAX_VISITS, H]
  Tensor steer_flag;          // int32 [1] (0 = neutral fast-exit, 1 = active)
  Tensor ablate_vecs;         // fp32 [MAX_ABLATE, H] unit-L2 concept directions
  Tensor ablate_betas;        // fp32 [MAX_ABLATE] projection removal factors (>0)
  Tensor ablate_visit_mask;   // uint32 [MAX_VISITS] active direction bitmask per visit
  Tensor ablate_count;        // int32 [1] (0 = neutral fast-exit, 1..MAX_ABLATE = active)
  // Persistent CUDA-graph-safe Macro-Breath re-entry bridge parameters (updated in-place via cudaMemcpyAsync).
  Tensor breath_beta;         // fp32 [1] (0.0 => exact stock identity)
  Tensor breath_rank;         // int32 [1] (0..MAX_BREATH_RANK)
  Tensor breath_mode;         // int32 [1] (0 = Halpern anchor to B1_0, 1 = Mann chain from B1)
  Tensor breath_has_gate;     // int32 [1] (0 or 1)
  Tensor breath_gate_b;       // fp32 [1]
  Tensor breath_alpha_id;     // fp32 [1] (default 1.0)
  Tensor breath_mu_in;        // fp32 [H]
  Tensor breath_mu_out;       // fp32 [H]
  Tensor breath_A;            // fp32 [MAX_BREATH_RANK, H]
  Tensor breath_B_T;          // fp32 [MAX_BREATH_RANK, H]
  Tensor breath_gate_w;       // fp32 [H]
  // Optional Stranded Multi-Filament Euler Crown-Tori overlay (sits between final_read `xf` and frozen unembed head).
  std::shared_ptr<CrownTori> crown_tori;
  // Optional unmerged runtime PEFT LoRA adapter (CUDA-graph safe; live scale updated via 4-byte device copy).
  std::shared_ptr<LoraRuntime> lora;
  int length = 0;             // tokens in the context (host copy; decode steps do not advance it)

  std::vector<DeviceBuffer> storage;

  // per-visit views
  Tensor k_ring_at(int ring) const;
  Tensor v_ring_at(int ring) const;
  std::int64_t* ring_pos_at(int ring) const;
  Tensor k_full_at(int full) const;
  Tensor v_full_at(int full) const;
  float* conv_k_at(int v) const { return ptr<float>(conv_k) + std::size_t(v) * 3 * KV_DIM; }
  float* conv_v_at(int v) const { return ptr<float>(conv_v) + std::size_t(v) * 3 * KV_DIM; }
  float* conv_attn_at(int v) const { return ptr<float>(conv_attn) + std::size_t(v) * 3 * HIDDEN; }
  float* conv_mlp_at(int v) const { return ptr<float>(conv_mlp) + std::size_t(v) * 3 * HIDDEN; }
};

// ----------------------------------------------------------------------------------------------- buffers

// fast.Buffers: fixed device buffers of one call width M (one set per captured CUDA graph).
//   B0 = embedding; B1 = hidden entering layer 6 (pass 0); B2[p] = hidden entering layer 12 in pass p;
//   E[p] = hidden after layer 17 in pass p (E[2] is also the block entering layer 18).
struct Buffers {
  int m = 0;
  int num_passes = PASSES;
  Tensor token;                         // int64 [m] input token ids (read by embed)
  Tensor B0, B1, B1_0;                  // fp32 [m, H] (B1_0 preserves prelude L5 exit across Macro-Breaths)
  std::array<Tensor, MAX_PASSES> B2, E; // fp32 [m, H]
  Tensor hid, part, y, y2;          // fp32 [m, H]
  Tensor xin;                       // bf16 [3, m, H]
  Tensor mixf;                      // fp32 [3, m, H]
  Tensor msgs;                      // fp32 [4, m, H]
  Tensor xm;                        // bf16 [1, m, H]
  Tensor mixm;                      // fp32 [1, m, H]
  Tensor proj_sliding, proj_full;   // fp32 [m, 8600], [m, 8664] (fast: proj_out keyed by row count)
  Tensor attn_out;                  // bf16 [m, 3072]
  Tensor idx;                       // int32 [m, 8]
  Tensor wts;                       // fp32 [m, 8]
  Tensor act;                       // bf16 [m, 8, I]
  Tensor xf;                        // bf16 [1, m, H]
  Tensor logits;                    // fp32 [m, UNPADDED_VOCAB]
  Tensor taps;                      // bf16 [m, 4, H]: partial block entering TAP_VISITS + final normed hidden
  Tensor extra_taps;                // bf16 [m, 4, H]: extra loop visits entering EXTRA_TAP_VISITS (V11p0,V17p0,V17p1,V11pLast)
  // convolution inputs of each row per visit, for rolling back rejected rows (history = true)
  Tensor hist_attn, hist_mlp;       // fp32 [48, m, H]
  Tensor hist_k, hist_v;            // fp32 [48, m, 1024]

  std::vector<DeviceBuffer> storage;

  // fast.Buffers.blocks: completed blocks visible to layer l's attention read in pass p
  std::vector<const float*> blocks(int l, int p) const;
};

}  // namespace ingine::model
