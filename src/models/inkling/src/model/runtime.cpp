// Model runtime: weights + ablation + state + decoder, decode graphs per call width (engine.Engine._capture),
// state snapshots and speculative rollback (engine.Engine._snapshot/_restore/_rollback), pipelined width-1
// steps and the switch graphs of device-selected verify widths.
#include "model/runtime.h"

#include "core/device.h"
#include "kernels/sidecar/sidecar.h"
#include "model/crown_tori.h"
#include "model/deep_crown.h"
#include "model/es_overlay.h"
#include "model/kv_field.h"
#include "model/lora.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ingine::model {
namespace {

constexpr int kMaxWidth = 8;
constexpr std::array<int, 3> kVerifyWidths = {2, 4, 8};
constexpr std::array<int, 5> kTreeVerifyWidths = {2, 3, 4, 6, 8};

DeviceBuffer device_copy(const Tensor& t, cudaStream_t stream) {
  DeviceBuffer b(t.bytes());
  CUDA_CHECK(cudaMemcpyAsync(b.p, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream));
  return b;
}

// Carves consecutive 256-byte aligned pieces out of one allocation.
struct Carve {
  char* p;
  template <class T>
  T* take(std::size_t count) {
    T* r = reinterpret_cast<T*>(p);
    p += (count * sizeof(T) + 255) / 256 * 256;
    return r;
  }
};
constexpr std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

std::size_t undo_bytes(int nv, int ns) {
  return carved(std::size_t(nv) * CONV_ROW_FLOATS * 4) + 2 * carved(std::size_t(ns) * KV_DIM * 2) +
         carved(std::size_t(ns) * 8);
}
std::size_t backup_bytes(int nv, int ns) {
  return 2 * carved(std::size_t(nv) * 3 * KV_DIM * 4) + 2 * carved(std::size_t(nv) * 3 * HIDDEN * 4) +
         2 * carved(std::size_t(ns) * kMaxWidth * KV_DIM * 2) + carved(std::size_t(ns) * kMaxWidth * 8);
}

LoraStorage parse_lora_storage_str(const std::string& s) {
  if (s == "fp8" || s == "e4m3") return LoraStorage::FP8;
  if (s == "bf16" || s == "bfloat16") return LoraStorage::BF16;
  return LoraStorage::Auto;
}

std::string lora_storage_str(LoraStorage st) {
  switch (st) {
    case LoraStorage::FP8: return "fp8";
    case LoraStorage::BF16: return "bf16";
    default: return "auto";
  }
}

LoraStateInfo to_lora_state_info(const LoraInfo& li) {
  LoraStateInfo out;
  out.loaded = li.loaded;
  out.active = li.active;
  out.path = li.path;
  out.name = li.name;
  out.base_model = li.base_model;
  out.mode = (li.mode == LoraMode::Merge) ? "merge" : "runtime";
  out.dtype = lora_storage_str(li.storage);
  out.rank = li.rank;
  out.alpha = li.alpha;
  out.peft_scaling = li.peft_scaling;
  out.scale = li.scale;
  out.num_attn_adapters = li.num_attn_adapters;
  out.num_moe_adapters = li.num_moe_adapters;
  out.vram_bytes = li.vram_bytes;
  out.load_ms = li.load_ms;
  out.live_scale_supported = li.live_scale_supported;
  out.error = li.error;
  return out;
}

}  // namespace

GraphExec::~GraphExec() {
  if (exec_) cudaGraphExecDestroy(exec_);
}

GraphExec& GraphExec::operator=(GraphExec&& o) noexcept {
  if (this != &o) {
    if (exec_) cudaGraphExecDestroy(exec_);
    exec_ = o.exec_;
    o.exec_ = nullptr;
  }
  return *this;
}

void GraphExec::launch(cudaStream_t stream) const {
  if (!exec_) throw std::logic_error("GraphExec::launch: empty graph");
  CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

Runtime::Runtime(const RuntimeOptions& options) : options_(options) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  if (options.primary_device >= 0) {
    CUDA_CHECK(cudaSetDevice(options.primary_device));
  } else if (options.kv_sidecar) {
    kernels::sidecar::select_primary_device();
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  weights_ = load_weights(options.model_dir, options.dense_fp8, stream_, options.embed_cpu, options.experts_fp4,
                          options.experts_quant);
  if (!options.es_weights.empty()) apply_es_weights(weights_, options.es_weights, stream_);
  if (!options.lora_path.empty() && options.lora_mode == "merge") {
    LoraControl lc;
    lc.path = options.lora_path;
    lc.scale = options.lora_scale;
    lc.mode = LoraMode::Merge;
    lc.storage = parse_lora_storage_str(options.lora_dtype);
    merged_lora_ = to_lora_state_info(apply_lora_merge(weights_, lc, stream_));
  }
  ablation_ = load_ablation(options.ablation);
  init();
}

Runtime::Runtime(const RuntimeOptions& options, Weights weights, Ablation ablation)
    : options_(options), weights_(std::move(weights)), ablation_(std::move(ablation)) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  init();
}

void Runtime::init() {
  const RuntimeOptions& options = options_;
  max_loop_passes_ = options.loop_passes;
  FieldConfig fcfg;
  if (options.kv_field) {
    fcfg.anchor_cap = options.field_anchor;
    fcfg.gist_cap = options.field_wells;
    fcfg.recall_cap = options.field_recall_slots;
    fcfg.window_keep = WINDOW;
    fcfg.live_cap = std::max(2048, WINDOW + std::min(options.prefill_chunk, 1024));
  }
  state_ = make_state(options.max_ctx, options.kv_fp8, options.kv_tq4, options.kv_loopdelta, options.kv_sidecar,
                      options.loop_passes, options.kv_field, options.kv_field ? &fcfg : nullptr);
  if (options.kv_field) {
    state_.kv_field_state = std::make_shared<KvField>(fcfg, state_.plan.num_full_visits, stream_);
  }
  const int nv = state_.plan.num_visits;
  const int ns = state_.plan.num_sliding_visits;
  if (options.kv_sidecar) {
    int pri_dev = 0;
    CUDA_CHECK(cudaGetDevice(&pri_dev));
    const int nf = state_.plan.num_full_visits;
    std::vector<const float*> rel_proj(std::size_t(nf), nullptr);
    std::vector<int> full_anchor(std::size_t(nf), -1);
    for (int v = 0; v < nv; ++v) {
      const int fi = state_.plan.full_index[v];
      if (fi >= 0) {
        rel_proj[fi] = ptr<float>(weights_.layers[state_.plan.visits[v].layer].rel_proj);
        full_anchor[fi] = state_.plan.full_anchor[fi];
      }
    }
    state_.sidecar = std::make_shared<kernels::sidecar::Sidecar>(pri_dev, options.max_ctx, options.prefill_chunk,
                                                                 state_.kv_loopdelta, rel_proj, full_anchor, stream_,
                                                                 options.sidecar_device);
  }
  if (!options_.crown_tori.empty()) {
    state_.crown_tori = std::make_shared<CrownTori>(options_.crown_tori, kMaxWidth, stream_);
  }
  if (!options_.lora_path.empty() && options_.lora_mode != "merge") {
    LoraControl lc;
    lc.path = options_.lora_path;
    lc.scale = options_.lora_scale;
    lc.mode = LoraMode::Runtime;
    lc.storage = parse_lora_storage_str(options_.lora_dtype);
    state_.lora = std::make_shared<LoraRuntime>(lc, stream_);
  }
  decoder_ = std::make_unique<Decoder>(weights_, ablation_, state_, true);
  pos_ = DeviceBuffer(sizeof(std::int64_t));
  pos_.fill(0);
  token_ = DeviceBuffer(kMaxWidth * sizeof(std::int64_t));
  token_.fill(0);
  CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamNonBlocking));
  for (cudaEvent_t& e : chain_done_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  chain_host_ = MappedHostBuffer(2 * sizeof(std::int32_t));
  for (int i = 0; i < 2; ++i) {
    undo_storage_[i] = DeviceBuffer(undo_bytes(nv, ns));
    Carve c{static_cast<char*>(undo_storage_[i].p)};
    undo_[i].conv = c.take<float>(std::size_t(nv) * CONV_ROW_FLOATS);
    undo_[i].k = c.take<__nv_bfloat16>(std::size_t(ns) * KV_DIM);
    undo_[i].v = c.take<__nv_bfloat16>(std::size_t(ns) * KV_DIM);
    undo_[i].pos = c.take<std::int64_t>(ns);
  }

  buffers_.emplace(1, make_buffers(1, options.loop_passes));
  history_[1] = false;
  if (options.spec) {
    if (options.spec_tree) {
      for (int w : kTreeVerifyWidths) {
        buffers_.emplace(w, make_buffers(w, options.loop_passes));
        history_[w] = true;
        verify_widths_.push_back(w);
      }
    } else {
      for (int w : kVerifyWidths) {
        buffers_.emplace(w, make_buffers(w, options.loop_passes));
        history_[w] = true;
        verify_widths_.push_back(w);
      }
    }
    backup_storage_ = DeviceBuffer(backup_bytes(nv, ns));
    Carve c{static_cast<char*>(backup_storage_.p)};
    for (int i = 0; i < 4; ++i) backup_.conv[i] = c.take<float>(std::size_t(nv) * 3 * CONV_COLS[i]);
    backup_.k = c.take<__nv_bfloat16>(std::size_t(ns) * kMaxWidth * KV_DIM);
    backup_.v = c.take<__nv_bfloat16>(std::size_t(ns) * kMaxWidth * KV_DIM);
    backup_.pos = c.take<std::int64_t>(std::size_t(ns) * kMaxWidth);
  }
  // every width reads its tokens from the shared buffer (set_inputs, chain_advance and the verify selector
  // write one place)
  for (auto& [m, b] : buffers_) b.token = rm(token_.p, DType::I64, {m});
  for (const auto& [m, history] : history_) capture(m, history);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

Runtime::~Runtime() {
  if (stream_) cudaStreamSynchronize(stream_);
  for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
  graphs_.clear();
  decoder_.reset();
  for (cudaEvent_t e : chain_done_)
    if (e) cudaEventDestroy(e);
  if (capture_stream_) cudaStreamDestroy(capture_stream_);
  if (stream_) cudaStreamDestroy(stream_);
}

bool Runtime::has_width(int m) const { return buffers_.count(m) != 0; }

void Runtime::upload_breath_bridge() {
  const float beta = std::clamp(breath_cfg_.beta, 0.0f, 1.0f);
  const std::int32_t rank = std::clamp(breath_cfg_.rank, 0, MAX_BREATH_RANK);
  const std::int32_t mode = (breath_cfg_.mode == 1) ? 1 : 0;
  const std::int32_t has_gate = (breath_cfg_.has_gate && breath_cfg_.gate_w.size() == HIDDEN) ? 1 : 0;
  const float gate_b = breath_cfg_.gate_b;
  const float alpha_id = breath_cfg_.alpha_id;
  CUDA_CHECK(cudaMemcpyAsync(state_.breath_beta.data, &beta, sizeof(float), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(state_.breath_rank.data, &rank, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(state_.breath_mode.data, &mode, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(state_.breath_has_gate.data, &has_gate, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(state_.breath_gate_b.data, &gate_b, sizeof(float), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(state_.breath_alpha_id.data, &alpha_id, sizeof(float), cudaMemcpyHostToDevice, stream_));
  if (breath_cfg_.mu_in.size() == HIDDEN) {
    CUDA_CHECK(cudaMemcpyAsync(state_.breath_mu_in.data, breath_cfg_.mu_in.data(),
                               std::size_t(HIDDEN) * sizeof(float), cudaMemcpyHostToDevice, stream_));
  } else {
    CUDA_CHECK(cudaMemsetAsync(state_.breath_mu_in.data, 0, std::size_t(HIDDEN) * sizeof(float), stream_));
  }
  if (breath_cfg_.mu_out.size() == HIDDEN) {
    CUDA_CHECK(cudaMemcpyAsync(state_.breath_mu_out.data, breath_cfg_.mu_out.data(),
                               std::size_t(HIDDEN) * sizeof(float), cudaMemcpyHostToDevice, stream_));
  } else {
    CUDA_CHECK(cudaMemsetAsync(state_.breath_mu_out.data, 0, std::size_t(HIDDEN) * sizeof(float), stream_));
  }
  if (rank > 0 && breath_cfg_.A.size() == std::size_t(rank) * HIDDEN &&
      breath_cfg_.B_T.size() == std::size_t(rank) * HIDDEN) {
    CUDA_CHECK(cudaMemcpyAsync(state_.breath_A.data, breath_cfg_.A.data(),
                               std::size_t(rank) * HIDDEN * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(state_.breath_B_T.data, breath_cfg_.B_T.data(),
                               std::size_t(rank) * HIDDEN * sizeof(float), cudaMemcpyHostToDevice, stream_));
  }
  if (has_gate) {
    CUDA_CHECK(cudaMemcpyAsync(state_.breath_gate_w.data, breath_cfg_.gate_w.data(),
                               std::size_t(HIDDEN) * sizeof(float), cudaMemcpyHostToDevice, stream_));
  } else {
    CUDA_CHECK(cudaMemsetAsync(state_.breath_gate_w.data, 0, std::size_t(HIDDEN) * sizeof(float), stream_));
  }
}

void Runtime::set_loop_passes(int passes) {
  set_loop_config(passes, state_.plan.breath_len);
}

void Runtime::set_loop_breath(const LoopBreathConfig& cfg) {
  if (cfg.breath_len < 0 || cfg.breath_len > MAX_PASSES) {
    throw std::invalid_argument("set_loop_breath: breath_len " + std::to_string(cfg.breath_len) +
                                " outside 0.." + std::to_string(MAX_PASSES));
  }
  if (cfg.rank < 0 || cfg.rank > MAX_BREATH_RANK) {
    throw std::invalid_argument("set_loop_breath: rank " + std::to_string(cfg.rank) +
                                " outside 0.." + std::to_string(MAX_BREATH_RANK));
  }
  if (!cfg.mu_in.empty() && cfg.mu_in.size() != HIDDEN) {
    throw std::invalid_argument("set_loop_breath: mu_in length must be " + std::to_string(HIDDEN));
  }
  if (!cfg.mu_out.empty() && cfg.mu_out.size() != HIDDEN) {
    throw std::invalid_argument("set_loop_breath: mu_out length must be " + std::to_string(HIDDEN));
  }
  if (cfg.rank > 0 && (cfg.A.size() != std::size_t(cfg.rank) * HIDDEN ||
                       cfg.B_T.size() != std::size_t(cfg.rank) * HIDDEN)) {
    throw std::invalid_argument("set_loop_breath: A and B_T must have length rank * HIDDEN");
  }
  if (cfg.has_gate && cfg.gate_w.size() != HIDDEN) {
    throw std::invalid_argument("set_loop_breath: gate_w length must be " + std::to_string(HIDDEN));
  }
  breath_cfg_ = cfg;
  breath_cfg_.beta = std::clamp(breath_cfg_.beta, 0.0f, 1.0f);
  if (breath_cfg_.breath_len != state_.plan.breath_len) {
    set_loop_config(state_.plan.num_passes, breath_cfg_.breath_len);
  } else {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    upload_breath_bridge();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }
}

void Runtime::set_loop_config(int passes, int breath_len) {
  if (passes < 1 || passes > MAX_PASSES) {
    throw std::invalid_argument("set_loop_config: passes " + std::to_string(passes) + " outside 1.." +
                                std::to_string(MAX_PASSES));
  }
  if (breath_len < 0 || breath_len > MAX_PASSES) {
    throw std::invalid_argument("set_loop_config: breath_len " + std::to_string(breath_len) + " outside 0.." +
                                std::to_string(MAX_PASSES));
  }
  if (passes == state_.plan.num_passes && breath_len == state_.plan.breath_len) return;
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  breath_cfg_.breath_len = breath_len;
  if (breath_len == 0 && state_.plan.breath_len == 0 && passes <= max_loop_passes_ && !state_.kv_sidecar &&
      !state_.kv_field) {
    state_.plan = make_loop_plan(passes, 0);
    for (auto& [m, b] : buffers_) b.num_passes = passes;
    for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
    graphs_.clear();
    for (const auto& [m, history] : history_) capture(m, history);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return;
  }
  // Reallocate state, buffers, rollback storage, and decoder cleanly for the new pass/breath plan.
  for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
  graphs_.clear();
  decoder_.reset();
  buffers_.clear();
  state_.sidecar.reset();
  state_.kv_field_state.reset();
  auto saved_crown = state_.crown_tori;
  auto saved_lora = state_.lora;
  // Release old KV/state/rollback storage BEFORE allocating the new state to avoid 2x peak VRAM during switches (e.g. P=12..18).
  state_.storage.clear();
  backup_storage_ = DeviceBuffer{};
  undo_storage_[0] = DeviceBuffer{};
  undo_storage_[1] = DeviceBuffer{};

  options_.loop_passes = passes;
  max_loop_passes_ = passes;
  FieldConfig fcfg;
  if (options_.kv_field) {
    fcfg.anchor_cap = options_.field_anchor;
    fcfg.gist_cap = options_.field_wells;
    fcfg.recall_cap = options_.field_recall_slots;
    fcfg.window_keep = WINDOW;
    fcfg.live_cap = std::max(2048, WINDOW + std::min(options_.prefill_chunk, 1024));
  }
  state_ = make_state(options_.max_ctx, options_.kv_fp8, options_.kv_tq4, options_.kv_loopdelta, options_.kv_sidecar,
                      passes, options_.kv_field, options_.kv_field ? &fcfg : nullptr, breath_len);
  upload_breath_bridge();
  if (options_.kv_field) {
    state_.kv_field_state = std::make_shared<KvField>(fcfg, state_.plan.num_full_visits, stream_);
  }
  state_.crown_tori = saved_crown;
  state_.lora = saved_lora;
  const int nv = state_.plan.num_visits;
  const int ns = state_.plan.num_sliding_visits;
  if (options_.kv_sidecar) {
    int pri_dev = 0;
    CUDA_CHECK(cudaGetDevice(&pri_dev));
    const int nf = state_.plan.num_full_visits;
    std::vector<const float*> rel_proj(std::size_t(nf), nullptr);
    std::vector<int> full_anchor(std::size_t(nf), -1);
    for (int v = 0; v < nv; ++v) {
      const int fi = state_.plan.full_index[v];
      if (fi >= 0) {
        rel_proj[fi] = ptr<float>(weights_.layers[state_.plan.visits[v].layer].rel_proj);
        full_anchor[fi] = state_.plan.full_anchor[fi];
      }
    }
    state_.sidecar = std::make_shared<kernels::sidecar::Sidecar>(pri_dev, options_.max_ctx, options_.prefill_chunk,
                                                                 state_.kv_loopdelta, rel_proj, full_anchor, stream_,
                                                                 options_.sidecar_device);
  }
  decoder_ = std::make_unique<Decoder>(weights_, ablation_, state_, true);
  for (int i = 0; i < 2; ++i) {
    undo_storage_[i] = DeviceBuffer(undo_bytes(nv, ns));
    Carve c{static_cast<char*>(undo_storage_[i].p)};
    undo_[i].conv = c.take<float>(std::size_t(nv) * CONV_ROW_FLOATS);
    undo_[i].k = c.take<__nv_bfloat16>(std::size_t(ns) * KV_DIM);
    undo_[i].v = c.take<__nv_bfloat16>(std::size_t(ns) * KV_DIM);
    undo_[i].pos = c.take<std::int64_t>(ns);
  }
  for (const auto& [m, _] : history_) {
    buffers_.emplace(m, make_buffers(m, passes));
  }
  if (options_.spec) {
    backup_storage_ = DeviceBuffer(backup_bytes(nv, ns));
    Carve c{static_cast<char*>(backup_storage_.p)};
    for (int i = 0; i < 4; ++i) backup_.conv[i] = c.take<float>(std::size_t(nv) * 3 * CONV_COLS[i]);
    backup_.k = c.take<__nv_bfloat16>(std::size_t(ns) * kMaxWidth * KV_DIM);
    backup_.v = c.take<__nv_bfloat16>(std::size_t(ns) * kMaxWidth * KV_DIM);
    backup_.pos = c.take<std::int64_t>(std::size_t(ns) * kMaxWidth);
  }
  for (auto& [m, b] : buffers_) b.token = rm(token_.p, DType::I64, {m});
  for (const auto& [m, history] : history_) capture(m, history);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

CrownToriStatus Runtime::get_crown_tori() const {
  CrownToriStatus out;
  if (!state_.crown_tori) return out;
  auto t = state_.crown_tori->read_telemetry(stream_);
  out.loaded = t.loaded;
  out.enabled = t.enabled;
  out.passes = t.passes;
  out.mode = t.mode;
  out.path = t.path;
  out.aliases = t.aliases;
  out.last_merge_w = t.last_merge_w;
  out.last_link_mass = t.last_link_mass;
  out.expert_overlap = t.expert_overlap;
  out.expert_top_ids = t.expert_top_ids;
  out.control.enabled = t.control.enabled;
  out.control.passes = t.control.passes;
  out.control.cut_links = t.control.cut_links;
  out.control.mix_auto = t.control.mix_auto;
  out.control.mix = t.control.mix;
  out.control.hear = t.control.hear;
  out.control.value_off = t.control.value_off;
  out.control.path = t.path;
  return out;
}

CrownToriStatus Runtime::set_crown_tori(const CrownToriControl& ctrl) {
  bool need_recapture = false;
  if (!ctrl.path.empty() && (!state_.crown_tori || state_.crown_tori->path() != ctrl.path)) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_.crown_tori = std::make_shared<CrownTori>(ctrl.path, kMaxWidth, stream_);
    need_recapture = true;
  }
  if (state_.crown_tori) {
    CrownControl c;
    c.enabled = ctrl.enabled;
    c.passes = std::clamp(ctrl.passes, 1, CROWN_MAX_PASSES);
    c.cut_links = ctrl.cut_links;
    c.mix_auto = ctrl.mix_auto;
    c.mix = ctrl.mix;
    c.hear = ctrl.hear;
    c.value_off = ctrl.value_off;
    if (state_.crown_tori->set_control(c, stream_)) need_recapture = true;
  }
  if (need_recapture) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
    graphs_.clear();
    for (const auto& [m, history] : history_) capture(m, history);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }
  return get_crown_tori();
}

LoraStateInfo Runtime::get_lora() const {
  if (state_.lora) return to_lora_state_info(state_.lora->info());
  if (merged_lora_.loaded) return merged_lora_;
  return {};
}

LoraStateInfo Runtime::set_lora(const LoraLoadRequest& req, bool* graphs_recaptured) {
  if (graphs_recaptured) *graphs_recaptured = false;
  if (req.path.empty()) return clear_lora(graphs_recaptured);
  if (merged_lora_.loaded) {
    throw std::runtime_error(
        "A LoRA is currently merged into base weights; reload Inkling-2 to switch or clear a merged LoRA");
  }
  if (req.mode == "merge") {
    throw std::runtime_error(
        "Merge-mode LoRA applies at model load time; reload Inkling-2 with lora_mode='merge'");
  }
  const LoraStorage want_storage = parse_lora_storage_str(req.dtype);
  if (state_.lora && state_.lora->info().path == req.path.string() &&
      state_.lora->info().storage == want_storage) {
    return set_lora_scale(req.scale);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  // Destroy existing graphs before releasing previous runtime LoRA so no graph retains freed device pointers.
  const bool had_lora = static_cast<bool>(state_.lora);
  for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
  graphs_.clear();
  state_.lora.reset();
  try {
    LoraControl lc;
    lc.path = req.path;
    lc.scale = req.scale;
    lc.mode = LoraMode::Runtime;
    lc.storage = want_storage;
    state_.lora = std::make_shared<LoraRuntime>(lc, stream_);
    options_.lora_path = req.path;
    options_.lora_scale = req.scale;
    options_.lora_mode = "runtime";
    options_.lora_dtype = req.dtype;
  } catch (...) {
    if (had_lora) options_.lora_path.clear();
    // Recapture base-model decode graphs cleanly so subsequent decode never dereferences freed LoRA memory.
    try {
      for (const auto& [m, history] : history_) capture(m, history);
      cudaStreamSynchronize(stream_);
      if (graphs_recaptured) *graphs_recaptured = true;
    } catch (...) {
    }
    throw;
  }

  for (const auto& [m, history] : history_) capture(m, history);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  if (graphs_recaptured) *graphs_recaptured = true;
  return get_lora();
}

LoraStateInfo Runtime::set_lora_scale(float scale) {
  if (merged_lora_.loaded) {
    throw std::runtime_error("Cannot live-scale a merged LoRA; switch to lora_mode='runtime' or reload");
  }
  if (!state_.lora) return {};
  state_.lora->set_scale(scale, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  options_.lora_scale = scale;
  return get_lora();
}

LoraStateInfo Runtime::clear_lora(bool* graphs_recaptured) {
  if (graphs_recaptured) *graphs_recaptured = false;
  if (merged_lora_.loaded) {
    throw std::runtime_error("Cannot unload a merged LoRA in place; reload Inkling-2 without lora_path");
  }
  options_.lora_path.clear();
  if (!state_.lora) return {};
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  state_.lora.reset();
  for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
  graphs_.clear();
  for (const auto& [m, history] : history_) capture(m, history);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  if (graphs_recaptured) *graphs_recaptured = true;
  return {};
}

std::span<const int> Runtime::verify_widths() const { return verify_widths_; }

Buffers& Runtime::buffers(int m) {
  auto it = buffers_.find(m);
  if (it == buffers_.end()) throw std::invalid_argument("no decode buffers for width " + std::to_string(m));
  return it->second;
}

StatePtrs Runtime::state_ptrs() const {
  StatePtrs p;
  p.conv[0] = ptr<float>(state_.conv_k);
  p.conv[1] = ptr<float>(state_.conv_v);
  p.conv[2] = ptr<float>(state_.conv_attn);
  p.conv[3] = ptr<float>(state_.conv_mlp);
  p.k_ring = ptr<__nv_bfloat16>(state_.k_ring);
  p.v_ring = ptr<__nv_bfloat16>(state_.v_ring);
  p.ring_pos = ptr<std::int64_t>(state_.ring_pos);
  p.k_full = state_.k_full.data ? static_cast<std::uint8_t*>(state_.k_full.data) : nullptr;
  p.v_full = state_.v_full.data ? static_cast<std::uint8_t*>(state_.v_full.data) : nullptr;
  p.num_full = state_.plan.num_full_visits;
  p.max_ctx = state_.max_ctx;
  p.field_ctrl = state_.kv_field_state ? state_.kv_field_state->ctrl_dev() : nullptr;
  for (int fi = 0; fi < p.num_full; ++fi) {
    p.full_off[fi] = state_.full_off[fi];
    p.full_row_bytes[fi] = state_.full_row_bytes[fi];
  }
  p.num_visits = state_.plan.num_visits;
  p.num_sliding = state_.plan.num_sliding_visits;
  return p;
}

void Runtime::capture(int m, bool history) {
  // warm up so the pointer tables and kernel attributes are set outside capture; the scratch writes to the
  // conv states and ring positions are undone afterwards (the cache rows it wrote are never valid)
  const Snapshot saved = snapshot();
  Buffers& b = buffers(m);
  for (int i = 0; i < 2; ++i) decoder_->decode(b, pos(), history, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  try {
    decoder_->decode(b, pos(), history, stream_);
  } catch (...) {
    cudaStreamEndCapture(stream_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CUDA_CHECK(err);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  graphs_[m] = exec;
  restore(saved);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::set_inputs(std::span<const std::int32_t> tokens, int position) {
  const int m = int(tokens.size());
  buffers(m);  // the width must exist
  set_step_inputs(tokens.data(), m, position, this->tokens(), pos(), stream_);
}

const float* Runtime::run_step(int m) {
  auto it = graphs_.find(m);
  if (it == graphs_.end()) throw std::invalid_argument("no decode graph for width " + std::to_string(m));
  CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
  return static_cast<const float*>(buffers(m).logits.data);
}

const float* Runtime::run_step_eager(int m) {
  Buffers& b = buffers(m);
  decoder_->decode(b, pos(), history_.at(m), stream_);
  return static_cast<const float*>(b.logits.data);
}

const float* Runtime::decode_logits(std::int32_t token, int position) {
  const std::int32_t t[1] = {token};
  set_inputs(t, position);
  return run_step(1);
}

void Runtime::chain_advance(const std::int32_t* sampled, int position) {
  const int k = position & 1;
  model::chain_advance(sampled, tokens(), pos(), position, static_cast<std::int32_t*>(chain_host_.device_ptr()) + k,
                       state_ptrs(), undo_[k], stream_);
  CUDA_CHECK(cudaEventRecord(chain_done_[k], stream_));
}

std::int32_t Runtime::chain_token(int position) {
  const int k = position & 1;
  CUDA_CHECK(cudaEventSynchronize(chain_done_[k]));
  return static_cast<const volatile std::int32_t*>(chain_host_.data())[k];
}

void Runtime::chain_undo(int position) { model::chain_undo(state_ptrs(), undo_[position & 1], position, stream_); }

Runtime::Snapshot Runtime::snapshot() {
  Snapshot s;
  for (const Tensor* t : {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp})
    s.tensors.push_back(device_copy(*t, stream_));
  if (state_.crown_tori && state_.crown_tori->is_deep()) {
    auto ds = state_.crown_tori->deep()->snapshot(stream_);
    for (auto& b : ds.tensors) s.tensors.push_back(std::move(b));
  }
  return s;
}

void Runtime::restore(const Snapshot& snap) {
  const Tensor* ts[5] = {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp};
  for (int i = 0; i < 5; ++i)
    CUDA_CHECK(cudaMemcpyAsync(ts[i]->data, snap.tensors[i].p, ts[i]->bytes(), cudaMemcpyDeviceToDevice, stream_));
  if (state_.crown_tori && state_.crown_tori->is_deep() && snap.tensors.size() >= 10) {
    DeepCrown::Snapshot ds;
    for (int i = 5; i < 10; ++i) {
      DeviceBuffer copy{snap.tensors[i].bytes};
      CUDA_CHECK(cudaMemcpyAsync(copy.p, snap.tensors[i].p, snap.tensors[i].bytes, cudaMemcpyDeviceToDevice, stream_));
      ds.tensors.push_back(std::move(copy));
    }
    state_.crown_tori->deep()->restore(ds, stream_);
  }
}

namespace {
// the state tensors a prompt checkpoint holds, in checkpoint order
std::array<const Tensor*, 7> checkpoint_tensors(const State& st) {
  return {&st.k_ring, &st.v_ring, &st.ring_pos, &st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp};
}
}  // namespace

std::size_t Runtime::checkpoint_bytes() const {
  std::size_t n = 0;
  for (const Tensor* t : checkpoint_tensors(state_)) n += carved(t->bytes());
  if (state_.kv_field_state) n += carved(state_.kv_field_state->snapshot_bytes());
  return n;
}

void Runtime::save_checkpoint(void* dst) {
  char* p = static_cast<char*>(dst);
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(p, t->data, t->bytes(), cudaMemcpyDefault, stream_));
    p += carved(t->bytes());
  }
  if (state_.kv_field_state) state_.kv_field_state->save_snapshot(state_, p, stream_);
}

void Runtime::restore_checkpoint(const void* src) {
  const char* p = static_cast<const char*>(src);
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(t->data, p, t->bytes(), cudaMemcpyDefault, stream_));
    p += carved(t->bytes());
  }
  if (state_.kv_field_state) state_.kv_field_state->restore_snapshot(state_, p, stream_);
}

std::size_t Runtime::full_rows_bytes(int n) const {
  if (n < 0 || n > options_.max_ctx)
    throw std::invalid_argument("full_rows_bytes: n = " + std::to_string(n) + " outside [0, max_ctx = " +
                                std::to_string(options_.max_ctx) + "]");
  if (state_.kv_field) return 0;
  if (state_.sidecar) return state_.sidecar->full_rows_bytes(n);
  std::size_t row_sum = 0;
  for (int fi = 0; fi < state_.plan.num_full_visits; ++fi) row_sum += state_.full_row_bytes[fi];
  return 2 * row_sum * std::size_t(n);
}

void Runtime::save_full_rows(void* dst, int n) {
  if (n == 0) return;
  if (state_.sidecar) {
    state_.sidecar->save_full_rows(dst, n, stream_);
    return;
  }
  char* p = static_cast<char*>(dst);
  for (const Tensor* t : {&state_.k_full, &state_.v_full}) {
    for (int fi = 0; fi < state_.plan.num_full_visits; ++fi) {
      const std::size_t w = std::size_t(n) * state_.full_row_bytes[fi];
      CUDA_CHECK(cudaMemcpyAsync(p, static_cast<const char*>(t->data) + state_.full_off[fi], w, cudaMemcpyDefault,
                                 stream_));
      p += w;
    }
  }
}

void Runtime::restore_full_rows(const void* src, int n) {
  if (n == 0) return;
  if (state_.sidecar) {
    state_.sidecar->restore_full_rows(src, n, stream_);
    return;
  }
  const char* p = static_cast<const char*>(src);
  for (const Tensor* t : {&state_.k_full, &state_.v_full}) {
    for (int fi = 0; fi < state_.plan.num_full_visits; ++fi) {
      const std::size_t w = std::size_t(n) * state_.full_row_bytes[fi];
      CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(t->data) + state_.full_off[fi], p, w, cudaMemcpyDefault, stream_));
      p += w;
    }
  }
}

void Runtime::save_verify(int P, int m) {
  if (verify_widths_.empty()) throw std::logic_error("save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, nullptr, P, m, stream_);
}

void Runtime::rollback(int P, int commit, int m) {
  if (commit == m) return;
  if (commit < 1 || commit > m) throw std::invalid_argument("rollback: commit out of range");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, nullptr, P, nullptr, commit, m, stream_);
}

void Runtime::record_step(int m, cudaStream_t stream, const kernels::TreePlan* tree) {
  if (!graphs_.count(m)) throw std::invalid_argument("record_step: no decode graph for width " + std::to_string(m));
  decoder_->decode(buffers(m), pos(), history_.at(m), stream, tree);
}

void Runtime::record_save_verify(int m, cudaStream_t stream) {
  if (verify_widths_.empty()) throw std::logic_error("record_save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, pos(), 0, m, stream);
}

void Runtime::record_rollback(int m, const std::int32_t* accepted, cudaStream_t stream) {
  if (!history_.count(m) || !history_.at(m)) throw std::invalid_argument("record_rollback: width without history");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, pos(), 0, accepted, 0, m, stream);
}

void Runtime::record_tree_rollback(int m, const kernels::TreeAcceptResult* res, cudaStream_t stream, bool compact_kv) {
  if (!history_.count(m) || !history_.at(m))
    throw std::invalid_argument("record_tree_rollback: width without history");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  tree_verify_rollback(state_ptrs(), backup_, hist, ptr<__nv_bfloat16>(b.taps), pos(), res, m, stream, compact_kv,
                       ptr<__nv_bfloat16>(b.extra_taps));
  if (compact_kv && state_.sidecar) state_.sidecar->compact_tree(pos(), res, stream);
}

GraphExec Runtime::capture_switch(const std::function<void(cudaStream_t, cudaGraphConditionalHandle)>& head,
                                  const std::function<void(cudaStream_t, int)>& branch) {
  if (verify_widths_.empty()) throw std::logic_error("capture_switch needs the speculative widths (options.spec)");
  const cudaStream_t s = capture_stream_;
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&graph, 0));
  struct Owned {
    cudaGraph_t g;
    ~Owned() { cudaGraphDestroy(g); }
  } owned{graph};
  // run `body` captured into `g` (an exception ends the capture first)
  auto captured = [&](cudaGraph_t g, const std::function<void()>& body) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    try {
      body();
    } catch (...) {
      cudaGraph_t out = nullptr;
      cudaStreamEndCapture(s, &out);
      throw;
    }
    cudaGraph_t out = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(s, &out));
  };

  cudaGraphConditionalHandle handle;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0));
  cudaGraph_t* bodies = nullptr;
  captured(graph, [&] {
    head(s, handle);
    cudaStreamCaptureStatus status;
    cudaGraph_t g = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    std::size_t n = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &deps, &edges, &n));
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = handle;
    p.conditional.type = cudaGraphCondTypeSwitch;
    p.conditional.size = unsigned(verify_widths_.size());
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, edges, n, &p));
    bodies = p.conditional.phGraph_out;
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
  });
  for (std::size_t i = 0; i < verify_widths_.size(); ++i)
    captured(bodies[i], [&] { branch(s, verify_widths_[i]); });

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  GraphExec result(exec);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  return result;
}

}  // namespace ingine::model
