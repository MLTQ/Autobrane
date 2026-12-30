// model.State and fast.Buffers allocation.
#include "model/runtime.h"
#include "model/crown_tori.h"
#include "model/kv_field.h"

#include "core/device.h"

#include <stdexcept>

namespace ingine::model {
namespace {

Tensor zeros(std::vector<DeviceBuffer>& storage, DType dt, std::initializer_list<std::int32_t> shape) {
  std::size_t n = 1;
  for (std::int32_t d : shape) n *= std::size_t(d);
  storage.emplace_back(n * dtype_size(dt));
  CUDA_CHECK(cudaMemset(storage.back().p, 0, storage.back().bytes));
  return rm(storage.back().p, dt, shape);
}

}  // namespace

Tensor State::k_ring_at(int ring) const {
  return rm(ptr<char>(k_ring) + std::size_t(ring) * WINDOW * KV_DIM * 2, DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
Tensor State::v_ring_at(int ring) const {
  return rm(ptr<char>(v_ring) + std::size_t(ring) * WINDOW * KV_DIM * 2, DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
std::int64_t* State::ring_pos_at(int ring) const { return ptr<std::int64_t>(ring_pos) + std::size_t(ring) * WINDOW; }
Tensor State::k_full_at(int full) const {
  const int rows = full_alloc_rows > 0 ? full_alloc_rows : max_ctx;
  if (kv_tq4 || kv_loopdelta) {
    return rm(ptr<char>(k_full) + full_off[full], DType::U8,
              {rows, static_cast<std::int32_t>(full_row_bytes[full])});
  }
  const std::size_t es = kv_fp8 ? 1 : 2;
  return rm(ptr<char>(k_full) + std::size_t(full) * rows * KV_DIM * es, k_full.dtype, {rows, KV_HEADS, HEAD_DIM});
}
Tensor State::v_full_at(int full) const {
  const int rows = full_alloc_rows > 0 ? full_alloc_rows : max_ctx;
  if (kv_tq4 || kv_loopdelta) {
    return rm(ptr<char>(v_full) + full_off[full], DType::U8,
              {rows, static_cast<std::int32_t>(full_row_bytes[full])});
  }
  const std::size_t es = kv_fp8 ? 1 : 2;
  return rm(ptr<char>(v_full) + std::size_t(full) * rows * KV_DIM * es, v_full.dtype, {rows, KV_HEADS, HEAD_DIM});
}

State make_state(int max_ctx, bool kv_fp8, bool kv_tq4, bool kv_loopdelta, bool kv_sidecar, int loop_passes,
                 bool kv_field, const FieldConfig* field_cfg, int breath_len) {
  // the attention kernel keeps positions in int32 and caps full caches at 2^30 rows
  if (max_ctx < 1 || max_ctx > (1 << 30)) throw std::invalid_argument("max_ctx must be in 1..2^30");
  if (loop_passes < 1 || loop_passes > MAX_PASSES)
    throw std::invalid_argument("loop_passes must be in 1.." + std::to_string(MAX_PASSES));
  if (breath_len < 0 || breath_len > MAX_PASSES)
    throw std::invalid_argument("breath_len must be in 0.." + std::to_string(MAX_PASSES));
  if (int(kv_fp8) + int(kv_tq4) + int(kv_loopdelta) + int(kv_field) > 1)
    throw std::invalid_argument("kv_fp8, kv_tq4, kv_loopdelta and kv_field are mutually exclusive");
  if (kv_sidecar && kv_field)
    throw std::invalid_argument("kv_field is single-GPU fixed-memory and cannot be combined with --kv-sidecar");
  if (kv_sidecar && kv_fp8)
    throw std::invalid_argument("kv_sidecar supports TQ4 (--kv-tq4) or LoopDelta-TQ (--kv-loopdelta), not --kv-fp8");
  if (kv_sidecar && !kv_tq4 && !kv_loopdelta) kv_loopdelta = true;  // default sidecar format: LoopDelta-TQ
  State st;
  st.plan = make_loop_plan(loop_passes, breath_len);
  st.max_ctx = max_ctx;
  st.kv_fp8 = kv_fp8;
  st.kv_tq4 = kv_tq4;
  st.kv_loopdelta = kv_loopdelta;
  st.kv_sidecar = kv_sidecar;
  st.kv_field = kv_field;
  int alloc_rows = max_ctx;
  if (kv_field) {
    FieldConfig cfg = field_cfg ? *field_cfg : FieldConfig{};
    if (cfg.window_keep < WINDOW) cfg.window_keep = WINDOW;
    if (cfg.live_cap < cfg.window_keep + 256) cfg.live_cap = cfg.window_keep + 256;
    alloc_rows = cfg.anchor_cap + cfg.gist_cap + cfg.recall_cap + cfg.live_cap;
  }
  st.full_alloc_rows = alloc_rows;
  const int nv = st.plan.num_visits;
  const int nf = st.plan.num_full_visits;
  const int ns = st.plan.num_sliding_visits;
  st.k_ring = zeros(st.storage, DType::BF16, {ns, WINDOW, KV_HEADS, HEAD_DIM});
  st.v_ring = zeros(st.storage, DType::BF16, {ns, WINDOW, KV_HEADS, HEAD_DIM});
  st.ring_pos = zeros(st.storage, DType::I64, {ns, WINDOW});
  CUDA_CHECK(cudaMemset(st.ring_pos.data, 0xff, st.storage.back().bytes));  // -1
  std::size_t total_full_bytes = 0;
  for (int fi = 0; fi < nf; ++fi) {
    st.full_off[fi] = total_full_bytes;
    if (kv_loopdelta) st.full_row_bytes[fi] = st.plan.full_anchor[fi] >= 0 ? LD2_ROW_BYTES : TQ4_ROW_BYTES;
    else if (kv_tq4) st.full_row_bytes[fi] = TQ4_ROW_BYTES;
    else st.full_row_bytes[fi] = std::size_t(KV_DIM) * (kv_fp8 ? 1 : 2);
    total_full_bytes += std::size_t(alloc_rows) * st.full_row_bytes[fi];
  }
  if (kv_sidecar) {
    // Full-attention KV caches live on the sidecar GPU: 0 bytes allocated on primary GPU!
  } else if (kv_tq4 || kv_loopdelta) {
    st.storage.emplace_back(total_full_bytes);
    CUDA_CHECK(cudaMemset(st.storage.back().p, 0, total_full_bytes));
    st.k_full = rm(st.storage.back().p, DType::U8, {static_cast<std::int32_t>(total_full_bytes)});
    st.storage.emplace_back(total_full_bytes);
    CUDA_CHECK(cudaMemset(st.storage.back().p, 0, total_full_bytes));
    st.v_full = rm(st.storage.back().p, DType::U8, {static_cast<std::int32_t>(total_full_bytes)});
  } else {
    const DType full = kv_fp8 ? DType::FP8_E4M3FN : DType::BF16;
    st.k_full = zeros(st.storage, full, {nf, alloc_rows, KV_HEADS, HEAD_DIM});
    st.v_full = zeros(st.storage, full, {nf, alloc_rows, KV_HEADS, HEAD_DIM});
  }
  st.conv_k = zeros(st.storage, DType::FP32, {nv, CONV_K - 1, KV_DIM});
  st.conv_v = zeros(st.storage, DType::FP32, {nv, CONV_K - 1, KV_DIM});
  st.conv_attn = zeros(st.storage, DType::FP32, {nv, CONV_K - 1, HIDDEN});
  st.conv_mlp = zeros(st.storage, DType::FP32, {nv, CONV_K - 1, HIDDEN});
  st.steer_bias = zeros(st.storage, DType::FP32, {MAX_VISITS, HIDDEN});
  st.steer_gain = zeros(st.storage, DType::FP32, {MAX_VISITS, HIDDEN});
  st.steer_flag = zeros(st.storage, DType::I32, {1});
  st.ablate_vecs = zeros(st.storage, DType::FP32, {MAX_ABLATE, HIDDEN});
  st.ablate_betas = zeros(st.storage, DType::FP32, {MAX_ABLATE});
  st.ablate_visit_mask = zeros(st.storage, DType::I32, {MAX_VISITS});
  st.ablate_count = zeros(st.storage, DType::I32, {1});
  st.breath_beta = zeros(st.storage, DType::FP32, {1});
  st.breath_rank = zeros(st.storage, DType::I32, {1});
  st.breath_mode = zeros(st.storage, DType::I32, {1});
  st.breath_has_gate = zeros(st.storage, DType::I32, {1});
  st.breath_gate_b = zeros(st.storage, DType::FP32, {1});
  st.breath_alpha_id = zeros(st.storage, DType::FP32, {1});
  const float one = 1.0f;
  CUDA_CHECK(cudaMemcpy(st.breath_alpha_id.data, &one, sizeof(float), cudaMemcpyHostToDevice));
  st.breath_mu_in = zeros(st.storage, DType::FP32, {HIDDEN});
  st.breath_mu_out = zeros(st.storage, DType::FP32, {HIDDEN});
  st.breath_A = zeros(st.storage, DType::FP32, {MAX_BREATH_RANK, HIDDEN});
  st.breath_B_T = zeros(st.storage, DType::FP32, {MAX_BREATH_RANK, HIDDEN});
  st.breath_gate_w = zeros(st.storage, DType::FP32, {HIDDEN});
  st.length = 0;
  return st;
}

void reset_state(State& st, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(st.ring_pos.data, 0xff, st.ring_pos.bytes(), stream));
  for (Tensor* t : {&st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp})
    CUDA_CHECK(cudaMemsetAsync(t->data, 0, t->bytes(), stream));
  if (st.crown_tori) st.crown_tori->reset_state(stream);
  if (st.kv_field_state) st.kv_field_state->reset(stream);
  st.length = 0;
}

Buffers make_buffers(int m, int loop_passes) {
  if (m < 1 || m > 8) throw std::invalid_argument("call width must be in 1..8");
  if (loop_passes < 1 || loop_passes > MAX_PASSES)
    throw std::invalid_argument("loop_passes must be in 1.." + std::to_string(MAX_PASSES));
  Buffers b;
  b.m = m;
  b.num_passes = loop_passes;
  const int nv = make_loop_plan(loop_passes).num_visits;
  auto& s = b.storage;
  const int H = HIDDEN;
  b.token = zeros(s, DType::I64, {m});
  b.B0 = zeros(s, DType::FP32, {m, H});
  b.B1 = zeros(s, DType::FP32, {m, H});
  b.B1_0 = zeros(s, DType::FP32, {m, H});
  for (int p = 0; p < loop_passes; ++p) {
    b.B2[p] = zeros(s, DType::FP32, {m, H});
    b.E[p] = zeros(s, DType::FP32, {m, H});
  }
  b.hid = zeros(s, DType::FP32, {m, H});
  b.part = zeros(s, DType::FP32, {m, H});
  b.y = zeros(s, DType::FP32, {m, H});
  b.y2 = zeros(s, DType::FP32, {m, H});
  b.xin = zeros(s, DType::BF16, {3, m, H});
  b.mixf = zeros(s, DType::FP32, {3, m, H});
  b.msgs = zeros(s, DType::FP32, {4, m, H});
  b.xm = zeros(s, DType::BF16, {1, m, H});
  b.mixm = zeros(s, DType::FP32, {1, m, H});
  b.proj_sliding = zeros(s, DType::FP32, {m, PROJ_ROWS_SLIDING});
  b.proj_full = zeros(s, DType::FP32, {m, PROJ_ROWS_FULL});
  b.attn_out = zeros(s, DType::BF16, {m, HEADS * HEAD_DIM});
  b.idx = zeros(s, DType::I32, {m, TOP_K});
  b.wts = zeros(s, DType::FP32, {m, TOP_K});
  b.act = zeros(s, DType::BF16, {m, TOP_K, INTER});
  b.xf = zeros(s, DType::BF16, {1, m, H});
  b.logits = zeros(s, DType::FP32, {m, UNPADDED_VOCAB});
  b.taps = zeros(s, DType::BF16, {m, NUM_TAPS, H});
  b.extra_taps = zeros(s, DType::BF16, {m, NUM_EXTRA_TAPS, H});
  b.hist_attn = zeros(s, DType::FP32, {nv, m, H});
  b.hist_mlp = zeros(s, DType::FP32, {nv, m, H});
  b.hist_k = zeros(s, DType::FP32, {nv, m, KV_DIM});
  b.hist_v = zeros(s, DType::FP32, {nv, m, KV_DIM});
  return b;
}

std::vector<const float*> Buffers::blocks(int l, int p) const {
  auto f = [](const Tensor& t) { return static_cast<const float*>(t.data); };
  const int last = num_passes - 1;
  if (l < 1) return {};
  if (l < 7) return {f(B0)};
  if (l < 13) return {f(B0), f(B1)};
  if (l < 19) return {f(B0), f(B1), f(B2[l < LOOP_END ? p : last])};
  return {f(B0), f(B1), f(B2[last]), f(E[last])};
}

}  // namespace ingine::model
