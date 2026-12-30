// model.Model.prefill for one chunk of T tokens, wired as fast.FastDecoder.decode (block states B0, B1, B2[p],
// E[p], partial / write pairs, message mixes) with T rows instead of M:
//   embed -> per visit: [message mix] -> attention read (mix) [-> message gates] -> taps -> projections
//   (cuBLASLt over the BF16 rows, FP8 rows dequantized per visit as weights.dequant) -> attn_prep (q/rel post-
//   processing, key/value convs, cache or sliding rows) -> rel_logits -> attention (+ gate) -> wo -> attention
//   conv -> MLP read (mix) [-> gate] -> router GEMM + top-8 -> grouped experts -> combine -> MLP conv
//   -> final read (mix) -> taps -> head of the last row.
// The mixes and the embedding are ModelCore's decode kernels (per-row CTAs, any row count). Ablation of the
// attention / MLP writes happens inside the mixes that consume them, as in the decode step.
#include "model/prefill.h"
#include "model/crown_tori.h"
#include "model/deep_crown.h"
#include "model/kv_field.h"
#include "model/lora.h"
#include "model/model_kernels.h"

#include "core/device.h"
#include "ingine/generator.h"
#include "kernels/dense/dense.h"
#include "kernels/prefill/prefill.h"
#include "kernels/sidecar/sidecar.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ingine::model {
namespace pk = kernels::prefill;
namespace dense = kernels::dense;

namespace {

constexpr int H = HIDDEN;

const float* f32p(const Tensor& t) { return static_cast<const float*>(t.data); }
const __nv_bfloat16* bf16p(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }
const __nv_bfloat16* bf16p(const void* p) { return static_cast<const __nv_bfloat16*>(p); }

// fast.Buffers.blocks
std::vector<const float*> blocks_of(int l, int p, int last_pass, const float* B0, const float* B1, float* const* B2,
                                    float* const* E) {
  if (l < 1) return {};
  if (l < 7) return {B0};
  if (l < 13) return {B0, B1};
  if (l < 19) return {B0, B1, B2[l < LOOP_END ? p : last_pass]};
  return {B0, B1, B2[last_pass], E[last_pass]};
}

}  // namespace

Prefiller::Prefiller(const Weights& w, const Ablation& abl, int max_chunk, cudaStream_t stream)
    : w_(w), abl_(abl), max_chunk_(max_chunk), stream_(stream), gemm_(std::make_unique<pk::Gemm>()) {
  if (max_chunk < 1) throw std::invalid_argument("Prefiller: max_chunk must be positive");
  const int L = WINDOW + max_chunk;
  kpos_rows_ = (L + pk::kAttnKeyTile - 1) / pk::kAttnKeyTile * pk::kAttnKeyTile;
  if (kpos_rows_ / pk::kAttnKeyTile > pk::kAttnMaxTiles)
    throw std::invalid_argument("Prefiller: max_chunk above " +
                                std::to_string(pk::kAttnMaxTiles * pk::kAttnKeyTile - WINDOW));
  const std::size_t C = std::size_t(max_chunk);
  auto alloc = [&](std::size_t bytes) {
    storage_.emplace_back(bytes);
    return storage_.back().p;
  };
  auto f32 = [&](std::size_t n) { return static_cast<float*>(alloc(n * 4)); };
  auto bf16 = [&](std::size_t n) { return static_cast<__nv_bfloat16*>(alloc(n * 2)); };
  auto i32 = [&](std::size_t n) { return static_cast<int*>(alloc(n * 4)); };
  B0_ = f32(C * H), B1_ = f32(C * H), B1_0_ = f32(C * H);
  for (int p = 0; p < MAX_PASSES; ++p) B2_[p] = f32(C * H), E_[p] = f32(C * H);
  hid_ = f32(C * H), part_ = f32(C * H), y_ = f32(C * H), y2_ = f32(C * H);
  xin_ = bf16(3 * C * H), xm_ = bf16(C * H), xf_ = bf16(C * H);
  mixf_ = f32(3 * C * H), msgs_ = f32(4 * C * H), mixm_ = f32(C * H);
  proj_ = bf16(C * PROJ_ROWS_FULL);
  q_ = bf16(C * HEADS * HEAD_DIM), rel16_ = bf16(C * HEADS * D_REL), rel_ = bf16(C * HEADS * REL_EXTENT);
  krows_ = bf16(std::size_t(kpos_rows_) * KV_DIM), vrows_ = bf16(std::size_t(kpos_rows_) * KV_DIM);
  kpos_ = i32(kpos_rows_);
  bounds_ = static_cast<int4*>(alloc(std::size_t(kpos_rows_ / pk::kAttnKeyTile) * sizeof(int4)));
  attn_out_ = bf16(C * HEADS * HEAD_DIM), wo_out_ = bf16(C * H);
  g16_ = bf16(C * GATE_RANK);
  // message-gate scratch lives in buffers dead while the gates run: gin_ in rel_ (written by rel_logits after
  // the attention-side gates, dead before the MLP-side gate), fpre_/gpre_ in down_ (written by the experts after
  // both gates)
  static_assert(3 * 2 * HIDDEN * 2 <= HEADS * REL_EXTENT * 2 && 2 * HIDDEN * 4 <= TOP_K * HIDDEN * 2);
  router_logits_ = f32(C * EXPERTS), wts_ = f32(C * TOP_K);
  idx_ = i32(C * TOP_K);
  counts_ = i32(EXPERTS), tiles_n_ = i32(1), pair_token_ = i32(C * TOP_K), pair_dst_ = i32(C * TOP_K);
  tiles_ = static_cast<int4*>(alloc(std::size_t(pk::moe_tiles_capacity(max_chunk)) * sizeof(int4)));
  act_ = bf16(C * TOP_K * INTER), down_ = bf16(C * TOP_K * H), moe_sum_ = bf16(C * H);
  gin_ = rel_;
  fpre_ = reinterpret_cast<float*>(down_), gpre_ = fpre_ + C * H;
  wscratch_ = w.dense_fp8 ? bf16(std::max(std::size_t(PROJ_ROWS_FULL) * H, std::size_t(H) * HEADS * HEAD_DIM)) : nullptr;
  ids_ = static_cast<std::int64_t*>(alloc(C * 8));
  for (auto& b : storage_) b.fill(0);  // e.g. gathered sliding rows past ring + chunk: never keys, kept finite
}

Prefiller::~Prefiller() = default;

std::size_t Prefiller::device_bytes() const {
  std::size_t n = 0;
  for (const auto& b : storage_) n += b.bytes;
  return n;
}

const float* const* Prefiller::block_table(const std::vector<const float*>& blocks) {
  auto it = tables_.find(blocks);
  if (it == tables_.end()) {
    DeviceBuffer b(std::max<std::size_t>(blocks.size(), 1) * sizeof(void*));
    if (!blocks.empty()) b.copy_from_host(blocks.data(), blocks.size() * sizeof(void*));
    it = tables_.emplace(blocks, std::move(b)).first;
  }
  return static_cast<const float* const*>(it->second.p);
}

void Prefiller::run(State& st, const std::int32_t* tokens, int T, int pos0, float* logits, Tensor* taps,
                    std::span<const EmbedRows> rows, const PrefillHook* hook, std::span<const LayerPatch> patches,
                    Tensor* extra_taps, const ResidualPatch* res_patch, const AdditivePatch* add_patch) {
  if (T < 1 || T > max_chunk_) throw std::invalid_argument("Prefiller::run: T outside 1..max_chunk");
  if (pos0 < 0 || pos0 + T > st.max_ctx)
    throw std::invalid_argument("context " + std::to_string(pos0 + T) + " exceeds max_ctx " +
                                std::to_string(st.max_ctx));
  if (res_patch && res_patch->d_unit_vec && (res_patch->tok_slot < 0 || res_patch->tok_slot >= T))
    throw std::invalid_argument("Prefiller::run: ResidualPatch tok_slot outside chunk");
  const Weights& w = w_;
  const cudaStream_t s = stream_;
  const std::size_t slab = std::size_t(T) * H;  // one [T, H] slab of a [G, T, H] buffer
  const float* attn_dirs = f32p(abl_.attn_dirs);
  const float* attn_w = f32p(abl_.attn_w);
  const float* mlp_dirs = f32p(abl_.mlp_dirs);
  const float* mlp_w = f32p(abl_.mlp_w);
  __nv_bfloat16* tap_out = taps ? static_cast<__nv_bfloat16*>(taps->data) : nullptr;
  __nv_bfloat16* extra_tap_out = extra_taps ? static_cast<__nv_bfloat16*>(extra_taps->data) : nullptr;

  auto mix = [&](const std::vector<const float*>& blocks, const float* base, const float* write, const float* abl_r,
                 const float* abl_w, float* partial_out, const float* queries, int Q, const float* norm_w,
                 __nv_bfloat16* out_bf16, float* out_f32) {
    dense::MixParams p;
    p.blocks = blocks.empty() ? nullptr : block_table(blocks);
    p.nblocks = int(blocks.size());
    p.base = base;
    p.write = write;
    p.abl_r = write ? abl_r : nullptr;
    p.abl_d = write && abl_.detect ? abl_r + std::size_t(NUM_VISITS) * H : nullptr;  // the detector of the same visit
    p.abl_w = write ? abl_w : nullptr;
    p.partial_out = partial_out;
    p.queries = queries;
    p.Q = Q;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = out_f32;
    p.M = T;
    dense::mix(p, false, s);
  };
  // B rows of a Dense matrix as BF16: the matrix itself, or its FP8 rows dequantized (weights.dequant)
  auto bf16_rows = [&](const Dense& d) -> const __nv_bfloat16* {
    if (!d.fp8()) return bf16p(d.w);
    dense::dequant_rows(d.w.data, f32p(d.scale), d.rows(), d.cols(), wscratch_, s);
    return wscratch_;
  };
  // message_gate for G gates: h_g, msg_g fp32 [T, H] -> out bf16 [G, T, H] = bf16(rms_norm(gated) * norm_w[g])
  auto gates = [&](int l, int p, bool is_qkv, const pk::GateRows& rows, int G, const Tensor& down,
                   const Tensor& forget16, const Tensor& gain16, const float* norm_w, __nv_bfloat16* out) {
    pk::gate_inputs(rows, G, T, gin_, s);
    for (int g = 0; g < G; ++g) {
      const __nv_bfloat16* x_down = gin_ + std::size_t(g) * T * 2 * H;
      const __nv_bfloat16* gd = bf16p(down) + std::size_t(g) * GATE_RANK * 2 * H;
      gemm_->run(x_down, 2 * H, gd, 2 * H, g16_, GATE_RANK, false, T, GATE_RANK, 2 * H, s);
      if (hook && hook->on_linear) {
        const HookMatrix m = is_qkv ? static_cast<HookMatrix>(int(HookMatrix::QkvGateDown0) + g)
                                    : HookMatrix::MlpGateDown;
        hook->on_linear(l, p, m, x_down, false, g16_, false, T, 2 * H, GATE_RANK, s);
      }
      gemm_->run(g16_, GATE_RANK, bf16p(forget16) + std::size_t(g) * H * GATE_RANK, GATE_RANK, fpre_, H, true, T, H,
                 GATE_RANK, s);
      if (hook && hook->on_linear) {
        const HookMatrix m = is_qkv ? static_cast<HookMatrix>(int(HookMatrix::QkvGateForget0) + g)
                                    : HookMatrix::MlpGateForget;
        hook->on_linear(l, p, m, g16_, false, fpre_, true, T, GATE_RANK, H, s);
      }
      gemm_->run(g16_, GATE_RANK, bf16p(gain16) + std::size_t(g) * H * GATE_RANK, GATE_RANK, gpre_, H, true, T, H,
                 GATE_RANK, s);
      if (hook && hook->on_linear) {
        const HookMatrix m = is_qkv ? static_cast<HookMatrix>(int(HookMatrix::QkvGateGain0) + g)
                                    : HookMatrix::MlpGateGain;
        hook->on_linear(l, p, m, g16_, false, gpre_, true, T, GATE_RANK, H, s);
      }
      pk::gate_apply(rows.h[g], rows.msg[g], fpre_, gpre_, norm_w + std::size_t(g) * H, T, out + std::size_t(g) * slab,
                     s);
    }
  };

  pk::widen_ids(tokens, T, ids_, IMAGE_PLACEHOLDER_ID, s);
  dense::embed(ids_, T, bf16p(w.embed), f32p(w.embed_norm), B0_, false, s);
  // image tokens: the vision tower's rows take the place of the placeholder's embedding (model.forward's
  // masked_scatter into the normed embeddings); every later read of the embedding block sees them
  for (const EmbedRows& r : rows) {
    if (r.row < 0 || r.count < 0 || r.row + r.count > T) throw std::invalid_argument("Prefiller::run: embedding rows outside the chunk");
    pk::put_rows(r.src, r.count, B0_ + std::size_t(r.row) * H, s);
  }
  for (const LayerPatch& pt : patches) {
    if (pt.row < 0 || pt.count < 0 || pt.row + pt.count > T)
      throw std::invalid_argument("Prefiller::run: patch rows outside the chunk");
    if (pt.layer == 0 && pt.point == 0 && pt.count > 0) {
      pk::put_rows(pt.src, pt.count, B0_ + std::size_t(pt.row) * H, s);
    }
  }
  if (res_patch && res_patch->d_unit_vec && res_patch->block_idx == -1) {
    patch_resid_rms_matched_f32(B0_, res_patch->d_unit_vec, res_patch->tok_slot, H,
                                res_patch->scale, res_patch->blend, s);
  }
  if (add_patch && add_patch->d_delta_vec && add_patch->visit_idx == 0 && add_patch->tok_slot >= 0 &&
      add_patch->tok_slot < T) {
    add_resid_delta_f32(B0_, add_patch->d_delta_vec, add_patch->tok_slot, H, add_patch->scale, s);
  }
  int prev_v = -1;
  int tap = 0;
  int etap = 0;
  const LoopPlan& plan = st.plan;
  const int last_pass = plan.num_passes - 1;
  bool prev_was_deep_crown = false;

  for (int v = 0; v < plan.num_visits; ++v) {
    const int l = plan.visits[v].layer, p = plan.visits[v].pass;
    const int av = plan.abl_visit[v];
    const Layer& layer = w.layers[l];
    const bool is_breath_start = (plan.breath_len > 0 && p > 0 && (p % plan.breath_len == 0));
    const bool msgs = is_loop_layer(l) && p > 0 && !is_breath_start;
    const bool boundary = l % BLOCK == 0;
    const std::vector<const float*> blocks = blocks_of(l, p, last_pass, B0_, B1_, B2_, E_);

    if (l == DEEP_START && p == 0 && st.crown_tori && st.crown_tori->is_deep_active()) {
      const int pv_17 = prev_v >= 0 ? plan.abl_visit[prev_v] : 0;
      mix({}, part_, y2_, mlp_dirs + std::size_t(pv_17) * H, mlp_w + 4 * std::size_t(pv_17), E_[last_pass], nullptr, 1,
          nullptr, nullptr, nullptr);
      DeepPrefillScratch sc{gemm_.get(), xin_, xm_, proj_, q_, rel16_, rel_, krows_, vrows_, kpos_, bounds_, kpos_rows_,
                            attn_out_, wo_out_, router_logits_, wts_, idx_, counts_, tiles_n_, tiles_, pair_token_,
                            pair_dst_, act_, down_, moe_sum_, wscratch_, y_};
      st.crown_tori->deep()->prefill_l18_l22(w, abl_, plan, B0_, B1_, B2_[last_pass], E_[last_pass], hid_, T, pos0, sc, s);
      prev_was_deep_crown = true;
      prev_v = v + (DEEP_LAYERS - 1);
      v += (DEEP_LAYERS - 1);
      continue;
    }

    // ---- hidden entering this visit (the previous MLP write applied), stored where it is a block
    float* hid;
    const float* base;
    const float* write;
    if (prev_was_deep_crown) {
      hid = hid_, base = hid_, write = nullptr;
      prev_was_deep_crown = false;
    } else if (v == 0) {
      hid = B0_, base = B0_, write = nullptr;
    } else if (l == LOOP_START && p > 0) {
      hid = B1_, base = B1_, write = nullptr;
    } else {
      hid = l == 6 ? B1_ : l == 12 ? B2_[p] : l == 18 ? E_[last_pass] : hid_;
      base = part_, write = y2_;
    }
    const int pv = prev_v >= 0 ? plan.abl_visit[prev_v] : 0;
    const float* r_prev = mlp_dirs + std::size_t(pv) * H;
    const float* w_prev = mlp_w + 4 * std::size_t(pv);
    bool res_patched_e_prev = false;
    if (res_patch && res_patch->d_unit_vec && v == res_patch->block_idx + 1 && l == LOOP_START && p > 0) {
      mix({}, part_, y2_, r_prev, w_prev, E_[p - 1], nullptr, 1, nullptr, nullptr, nullptr);
      patch_resid_rms_matched_f32(E_[p - 1], res_patch->d_unit_vec, res_patch->tok_slot, H,
                                  res_patch->scale, res_patch->blend, s);
      res_patched_e_prev = true;
    }
    if (add_patch && add_patch->d_delta_vec && v == add_patch->visit_idx && v > 0 && l == LOOP_START && p > 0 &&
        add_patch->tok_slot >= 0 && add_patch->tok_slot < T) {
      if (!res_patched_e_prev) {
        mix({}, part_, y2_, r_prev, w_prev, E_[p - 1], nullptr, 1, nullptr, nullptr, nullptr);
        res_patched_e_prev = true;
      }
      add_resid_delta_f32(E_[p - 1], add_patch->d_delta_vec, add_patch->tok_slot, H, add_patch->scale, s);
    }
    if (is_breath_start && l == LOOP_START) {
      if (!res_patched_e_prev) {
        mix({}, part_, y2_, r_prev, w_prev, E_[p - 1], nullptr, 1, nullptr, nullptr, nullptr);
      }
      apply_breath_bridge_f32(
          B1_0_, B1_, E_[p - 1], B1_, T, H,
          f32p(st.breath_beta), static_cast<const std::int32_t*>(st.breath_rank.data),
          static_cast<const std::int32_t*>(st.breath_mode.data),
          static_cast<const std::int32_t*>(st.breath_has_gate.data),
          f32p(st.breath_gate_b), f32p(st.breath_alpha_id),
          f32p(st.breath_mu_in), f32p(st.breath_mu_out),
          f32p(st.breath_A), f32p(st.breath_B_T), f32p(st.breath_gate_w), s);
    }
    if (msgs) {
      const int i = l - LOOP_START;
      const bool mat_e = (i == 0 && !res_patched_e_prev);
      const float* src_base = mat_e ? part_ : E_[p - 1];
      const float* src_write = mat_e ? y2_ : nullptr;
      mix({B2_[p - 1]}, src_base, src_write, r_prev, w_prev, mat_e ? E_[p - 1] : nullptr,
          f32p(w.message_queries) + std::size_t(i) * 4 * H, 4, nullptr, nullptr, msgs_);
      if (i == 0) write = nullptr;
    }
    // ---- attention read(s)
    const float* queries = layer.attn_query.data ? f32p(layer.attn_query) : nullptr;
    const int nq = layer.attn_query.data ? layer.attn_query.ne[1] : 1;
    float* partial_out = hid != base ? hid : nullptr;
    // Mid-layer Modality Bus injection: a patch targeting PreLayer(l) or PostLayer(l-1) triggers when
    // entering (l, p == 0). For example, (layer=5, PostLayer) materializes B1_ right before L6 pass 0,
    // overwrites the K placeholder rows in B1_, and lets L6 (all passes) + L7..L23 + head read it.
    if (!patches.empty() && p == 0) {
      bool any_here = false;
      for (const LayerPatch& pt : patches) {
        if (pt.count > 0 && ((pt.point == 0 && pt.layer == l && l > 0) || (pt.point == 1 && pt.layer == l - 1))) {
          any_here = true;
          break;
        }
      }
      if (any_here) {
        if (write != nullptr) {
          mix({}, base, write, r_prev, w_prev, hid, nullptr, 1, nullptr, nullptr, nullptr);
          base = hid;
          write = nullptr;
          partial_out = nullptr;
        }
        for (const LayerPatch& pt : patches) {
          if (pt.count > 0 && ((pt.point == 0 && pt.layer == l && l > 0) || (pt.point == 1 && pt.layer == l - 1))) {
            pk::put_rows(pt.src, pt.count, hid + std::size_t(pt.row) * H, s);
          }
        }
      }
    }
    if (res_patch && res_patch->d_unit_vec && v == res_patch->block_idx + 1 && !res_patched_e_prev) {
      if (write != nullptr) {
        mix({}, base, write, r_prev, w_prev, hid, nullptr, 1, nullptr, nullptr, nullptr);
        base = hid;
        write = nullptr;
        partial_out = nullptr;
      }
      patch_resid_rms_matched_f32(hid, res_patch->d_unit_vec, res_patch->tok_slot, H,
                                  res_patch->scale, res_patch->blend, s);
    }
    if (add_patch && add_patch->d_delta_vec && v == add_patch->visit_idx && v > 0 && !res_patched_e_prev &&
        add_patch->tok_slot >= 0 && add_patch->tok_slot < T) {
      if (write != nullptr) {
        mix({}, base, write, r_prev, w_prev, hid, nullptr, 1, nullptr, nullptr, nullptr);
        base = hid;
        write = nullptr;
        partial_out = nullptr;
      }
      add_resid_delta_f32(hid, add_patch->d_delta_vec, add_patch->tok_slot, H, add_patch->scale, s);
    }
    if (msgs) {
      mix(blocks, base, write, r_prev, w_prev, partial_out, queries, nq, nullptr, nullptr, mixf_);
      pk::GateRows rows;
      for (int g = 0; g < 3; ++g) rows.h[g] = mixf_ + (layer.full ? g : 0) * slab, rows.msg[g] = msgs_ + g * slab;
      gates(l, p, true, rows, 3, layer.qkv_gate_down, layer.qkv_gate_forget16, layer.qkv_gate_gain16,
            f32p(layer.attn_norm3), xin_);
    } else {
      mix(blocks, base, write, r_prev, w_prev, partial_out, l > 0 ? queries : nullptr, l > 0 ? nq : 1,
          f32p(layer.attn_norm_mix), xin_, nullptr);
    }
    if (l == LOOP_START && p == 0 && plan.breath_len > 0) {
      CUDA_CHECK(cudaMemcpyAsync(B1_0_, B1_, std::size_t(T) * H * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    if (hook && hook->on_layer_in) hook->on_layer_in(v, l, p, hid, T, H, s);
    if (tap < 3 && v == plan.tap_visits[tap]) {
      if (tap_out) pk::store_tap(hid, T, tap_out + std::size_t(tap) * H, std::int64_t(NUM_TAPS) * H, s);
      ++tap;
    } else if (etap < NUM_EXTRA_TAPS && v == plan.extra_tap_visits[etap]) {
      if (extra_tap_out)
        pk::store_tap(hid, T, extra_tap_out + std::size_t(etap) * H, std::int64_t(NUM_EXTRA_TAPS) * H, s);
      ++etap;
    }

    // ---- projections (fast.proj_layout): one GEMM for a single input, else per input segment
    const int R = proj_rows(layer.full);
    const __nv_bfloat16* wp = bf16_rows(layer.wproj);
    const bool single = !layer.full && !msgs;
    LoraRuntime* lora = st.lora.get();
    if (single) {
      gemm_->run(xin_, H, wp, H, proj_, R, false, T, R, H, s);
    } else {
      struct Part {
        int begin, end, input;
      };
      const Part parts[] = {{SEG_BEGIN[SEG_Q], SEG_BEGIN[SEG_K], 0},
                            {SEG_BEGIN[SEG_K], SEG_BEGIN[SEG_V], 1},
                            {SEG_BEGIN[SEG_V], SEG_BEGIN[SEG_K_DYN], 2},
                            {SEG_BEGIN[SEG_K_DYN], SEG_BEGIN[SEG_V_DYN], 1},
                            {SEG_BEGIN[SEG_V_DYN], SEG_BEGIN[NUM_SEGS], 2}};
      for (const Part& part : parts) {
        if (part.begin >= R) break;
        gemm_->run(xin_ + std::size_t(part.input) * slab, H, wp + std::size_t(part.begin) * H, H, proj_ + part.begin,
                   R, false, T, part.end - part.begin, H, s);
      }
    }
    if (lora) {
      lora->apply_proj_prefill(l, xin_, T, layer.full, msgs, proj_, R, s);
    }

    // ---- attention
    pk::AttnPrepParams ap;
    ap.proj = proj_, ap.ld = R, ap.T = T, ap.pos0 = pos0, ap.full = layer.full;
    ap.q_scale = f32p(layer.q_scale), ap.r_scale = f32p(layer.r_scale);
    ap.k_w = f32p(layer.full ? layer.k_static : layer.k_conv);
    ap.v_w = f32p(layer.full ? layer.v_static : layer.v_conv);
    ap.conv_k = st.conv_k_at(v), ap.conv_v = st.conv_v_at(v);
    ap.q = q_, ap.rel = rel16_;
    pk::AttnParams at;
    at.q = q_, at.T = T, at.pos0 = pos0, at.rel = rel_, at.proj = proj_, at.ld = R, at.out = attn_out_;
    if (layer.full && st.sidecar) {
      ap.k_out = krows_;
      ap.v_out = vrows_;
      ap.k_anchor = nullptr;
      ap.v_anchor = nullptr;
      ap.out_fp8 = false;
      ap.out_tq4 = false;
      ap.out_ld2 = false;
      pk::attn_prep(ap, s);
      pk::conv_state_update(st.conv_k_at(v), proj_ + SEG_BEGIN[SEG_K], R, T, KV_DIM, s);
      pk::conv_state_update(st.conv_v_at(v), proj_ + SEG_BEGIN[SEG_V], R, T, KV_DIM, s);
      kernels::sidecar::PrefillArgs sp;
      sp.full_visit = plan.full_index[v];
      sp.pos0 = pos0;
      sp.T = T;
      sp.proj = proj_;
      sp.ld = R;
      sp.q = q_;
      sp.rel16 = rel16_;
      sp.k = krows_;
      sp.v = vrows_;
      sp.out = attn_out_;
      st.sidecar->prefill(sp, s);
    } else {
      if (layer.full) {
        const int fi = plan.full_index[v];
        void* kc = st.k_full_at(fi).data;
        void* vc = st.v_full_at(fi).data;
        if (st.kv_field) {
          const kernels::FieldCtrl& fc = st.kv_field_state->ctrl_host();
          const int live_off = pos0 - int(fc.live_pos0);
          if (live_off < 0 || live_off + T > fc.live_cap) {
            throw std::invalid_argument("Prefiller::run: field live tail overflow (live_off=" +
                                        std::to_string(live_off) + ", T=" + std::to_string(T) +
                                        ", live_cap=" + std::to_string(fc.live_cap) + ")");
          }
          const std::size_t row_bytes = st.full_row_bytes[fi];
          const std::size_t off = std::size_t(fc.live_base() + live_off) * row_bytes;
          ap.k_out = static_cast<char*>(kc) + off, ap.v_out = static_cast<char*>(vc) + off;
          ap.k_anchor = nullptr, ap.v_anchor = nullptr;
          ap.out_fp8 = false, ap.out_tq4 = false, ap.out_ld2 = false;
          ap.tau_cap = fc.tau_cap;
          pk::attn_prep(ap, s);
          at.k = kc, at.v = vc, at.k_anchor = nullptr, at.v_anchor = nullptr;
          at.kv_fp8 = false, at.kv_tq4 = false, at.kv_ld2 = false;
          at.kv_field = true;
          at.field_ctrl = fc;
          at.field_bias = st.kv_field_state->bias_at(fi);
          at.kpos = nullptr, at.bounds = nullptr;
          at.L = fc.prefix_len() + live_off + T;
          at.window = 0;
        } else {
          const int anc = st.kv_loopdelta ? plan.full_anchor[fi] : -1;
          const bool is_ld2 = st.kv_loopdelta && anc >= 0;
          const bool is_tq4 = st.kv_tq4 || (st.kv_loopdelta && anc < 0);
          const std::size_t row_bytes = st.full_row_bytes[fi];
          const std::size_t off = std::size_t(pos0) * row_bytes;
          const void* akc = is_ld2 ? st.k_full_at(anc).data : nullptr;
          const void* avc = is_ld2 ? st.v_full_at(anc).data : nullptr;
          ap.k_out = static_cast<char*>(kc) + off, ap.v_out = static_cast<char*>(vc) + off;
          ap.k_anchor = is_ld2 ? static_cast<const char*>(akc) + std::size_t(pos0) * TQ4_ROW_BYTES : nullptr;
          ap.v_anchor = is_ld2 ? static_cast<const char*>(avc) + std::size_t(pos0) * TQ4_ROW_BYTES : nullptr;
          ap.out_fp8 = st.kv_fp8, ap.out_tq4 = is_tq4, ap.out_ld2 = is_ld2;
          pk::attn_prep(ap, s);
          at.k = kc, at.v = vc, at.k_anchor = akc, at.v_anchor = avc;
          at.kv_fp8 = st.kv_fp8, at.kv_tq4 = is_tq4, at.kv_ld2 = is_ld2;
          at.kpos = nullptr, at.bounds = nullptr, at.L = pos0 + T;
          at.window = 0;
        }
      } else {
        const int ri = plan.ring_index[v];
        auto* k_ring = static_cast<__nv_bfloat16*>(st.k_ring_at(ri).data);
        auto* v_ring = static_cast<__nv_bfloat16*>(st.v_ring_at(ri).data);
        std::int64_t* ring_pos = st.ring_pos_at(ri);
        // keys = cat(ring, chunk) as model.prefill reads them, before the ring takes the chunk's last rows
        pk::ring_gather(k_ring, v_ring, ring_pos, pos0, T, krows_, vrows_, kpos_, kpos_rows_, s);
        ap.k_out = krows_ + std::size_t(WINDOW) * KV_DIM, ap.v_out = vrows_ + std::size_t(WINDOW) * KV_DIM;
        ap.k_anchor = nullptr, ap.v_anchor = nullptr;
        ap.out_fp8 = false, ap.out_tq4 = false, ap.out_ld2 = false;
        pk::attn_prep(ap, s);
        pk::ring_update(krows_, vrows_, pos0, T, k_ring, v_ring, ring_pos, s);
        pk::key_tile_bounds(kpos_, WINDOW + T, bounds_, s);
        at.k = krows_, at.v = vrows_, at.k_anchor = nullptr, at.v_anchor = nullptr;
        at.kv_fp8 = false, at.kv_tq4 = false, at.kv_ld2 = false, at.kpos = kpos_, at.bounds = bounds_, at.L = WINDOW + T;
        at.window = WINDOW;
      }
      pk::conv_state_update(st.conv_k_at(v), proj_ + SEG_BEGIN[SEG_K], R, T, KV_DIM, s);
      pk::conv_state_update(st.conv_v_at(v), proj_ + SEG_BEGIN[SEG_V], R, T, KV_DIM, s);
      pk::rel_logits(rel16_, f32p(layer.rel_proj), T, rel_, s);
      pk::attention(at, s);
    }

    // ---- output projection + post-attention conv
    const __nv_bfloat16* wo = bf16_rows(layer.wo);
    gemm_->run(attn_out_, HEADS * HEAD_DIM, wo, HEADS * HEAD_DIM, wo_out_, H, false, T, H, HEADS * HEAD_DIM, s);
    if (lora) {
      lora->apply_wo_prefill(l, attn_out_, T, wo_out_, s);
    }
    if (hook && hook->on_linear) {
      hook->on_linear(l, p, HookMatrix::Wo, attn_out_, false, wo_out_, false, T, HEADS * HEAD_DIM, H, s);
    }
    pk::static_conv(wo_out_, H, T, H, f32p(layer.attn_conv), st.conv_attn_at(v), y_, s);
    pk::conv_state_update(st.conv_attn_at(v), wo_out_, H, T, H, s);

    // ---- MLP read: this visit's attention write, ablated, on top of hid (or a fresh block)
    std::vector<const float*> mlp_blocks = blocks;
    if (boundary) mlp_blocks.push_back(hid);
    const float* mbase = boundary ? nullptr : hid;
    if (msgs) {
      mix(mlp_blocks, mbase, y_, attn_dirs + std::size_t(av) * H, attn_w + 4 * std::size_t(av), part_, f32p(layer.mlp_query), 1, nullptr,
          nullptr, mixm_);
      pk::GateRows rows;
      rows.h[0] = mixm_, rows.msg[0] = msgs_ + 3 * slab;
      gates(l, p, false, rows, 1, layer.mlp1_gate_down, layer.mlp1_gate_forget16, layer.mlp1_gate_gain16,
            f32p(layer.mlp_norm1), xm_);
    } else {
      mix(mlp_blocks, mbase, y_, attn_dirs + std::size_t(av) * H, attn_w + 4 * std::size_t(av), part_, f32p(layer.mlp_query), 1,
          f32p(layer.mlp_norm1), xm_, nullptr);
    }

    // ---- routed experts (model._moe_grouped) + post-MLP conv
    gemm_->run(xm_, H, bf16p(layer.router_bf16), H, router_logits_, EXPERTS, true, T, EXPERTS, H, s);
    if (lora) {
      lora->apply_router_prefill(l, xm_, T, router_logits_, s);
    }
    if (hook && hook->on_linear) {
      hook->on_linear(l, p, HookMatrix::Router, xm_, false, router_logits_, true, T, H, EXPERTS, s);
    }
    CUDA_CHECK(cudaMemsetAsync(counts_, 0, EXPERTS * sizeof(int), s));
    pk::moe_topk(router_logits_, f32p(layer.router_bias), T, idx_, wts_, counts_, s);
    const pk::MoeWork work{counts_, tiles_n_, tiles_, pair_token_, pair_dst_};
    pk::moe_route(idx_, T, work, s);
    const Experts& ex = layer.experts;
    const pk::MoeExperts me{static_cast<int>(ex.fmt), ex.w13.data, ex.w13_scale.data,
                            f32p(ex.w13_factor), ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
    const __half* up_lora = lora ? lora->compute_moe_up_prefill(l, xm_, T, work, s) : nullptr;
    pk::moe_gate_up(me, xm_, T, work, act_, s, up_lora);
    pk::moe_down(me, act_, T, work, down_, s);
    pk::moe_combine(down_, wts_, T, moe_sum_, s);
    if (lora) {
      lora->apply_moe_down_prefill(l, act_, T, work, idx_, wts_, moe_sum_, s);
    }
    pk::static_conv(moe_sum_, H, T, H, f32p(layer.mlp_conv), st.conv_mlp_at(v), y2_, s);
    pk::conv_state_update(st.conv_mlp_at(v), moe_sum_, H, T, H, s);
    if (hook && hook->on_visit_out) hook->on_visit_out(v, l, p, y2_, T, H, s);
    if (st.steer_flag.data) {
      apply_steering(y2_, T, H, f32p(st.steer_bias) + std::size_t(v) * H, f32p(st.steer_gain) + std::size_t(v) * H,
                     static_cast<const std::int32_t*>(st.steer_flag.data), s);
    }
    if (st.ablate_count.data) {
      ablate_resid_dirs(part_, y2_, T, H, f32p(st.ablate_vecs), f32p(st.ablate_betas),
                        static_cast<const std::uint32_t*>(st.ablate_visit_mask.data) + v,
                        static_cast<const std::int32_t*>(st.ablate_count.data), s);
    }
    prev_v = v;
  }

  // ---- final read, taps, head of the last row
  const int final_pv = plan.abl_visit[prev_v];
  const float* final_base = part_;
  const float* final_write = y2_;
  if (res_patch && res_patch->d_unit_vec && res_patch->block_idx == plan.num_visits - 1) {
    mix({}, part_, y2_, mlp_dirs + std::size_t(final_pv) * H, mlp_w + 4 * std::size_t(final_pv),
        hid_, nullptr, 1, nullptr, nullptr, nullptr);
    patch_resid_rms_matched_f32(hid_, res_patch->d_unit_vec, res_patch->tok_slot, H,
                                res_patch->scale, res_patch->blend, s);
    final_base = hid_;
    final_write = nullptr;
  }
  mix({B0_, B1_, B2_[last_pass], E_[last_pass]}, final_base, final_write, mlp_dirs + std::size_t(final_pv) * H,
      mlp_w + 4 * std::size_t(final_pv), nullptr, f32p(w.final_query), 1, f32p(w.final_norm), xf_, nullptr);
  if (tap_out)
    CUDA_CHECK(cudaMemcpy2DAsync(tap_out + std::size_t(NUM_TAPS - 1) * H, std::size_t(NUM_TAPS) * H * 2, xf_,
                                 std::size_t(H) * 2, std::size_t(H) * 2, T, cudaMemcpyDeviceToDevice, s));
  if (logits) {
    if (st.crown_tori) st.crown_tori->apply_inplace(xf_ + std::size_t(T - 1) * H, 1, s);
    pk::head_logits(xf_ + std::size_t(T - 1) * H, w.unembed.w.data, f32p(w.unembed.scale), UNPADDED_VOCAB, logits, s);
  }
  CUDA_CHECK(cudaGetLastError());
  st.length = pos0 + T;
}

}  // namespace ingine::model
