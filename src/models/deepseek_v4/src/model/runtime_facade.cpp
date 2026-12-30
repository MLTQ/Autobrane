#include "whalord/runtime_facade.h"

#include "core/cuda_check.h"
#include "core/manifest.h"
#include "model/budget.h"
#include "model/runtime.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace whalord {

namespace {
constexpr std::size_t kMaxRamStashBytes = 512ULL * 1024ULL * 1024ULL;
}  // namespace

FacadeBudgetResult plan_deepseek_budget(
    const std::string& model_dir,
    const std::vector<std::string>& nvme_stripe_dirs,
    const std::string& hot_overlay_path,
    std::size_t max_pinned_experts,
    std::size_t primary_vram_avail,
    std::size_t sidecar_vram_avail,
    std::size_t host_ram_avail,
    std::size_t max_ctx,
    bool enable_sidecar_kv,
    bool enable_sidecar_l1b,
    bool enable_dspark) {
  FacadeBudgetResult out;
  if (model_dir.empty() || !std::filesystem::exists(model_dir)) {
    out.summary = "DeepSeek-V4.1 model directory not found; exact budget unavailable.";
    return out;
  }

  ManifestInfo manifest;
  try {
    manifest = load_manifest(model_dir, nvme_stripe_dirs, hot_overlay_path, max_pinned_experts);
    out.manifest_loaded = true;
  } catch (const std::exception& ex) {
    out.summary = std::string("Failed to parse DeepSeek-V4.1 manifest: ") + ex.what();
    return out;
  }

  HardwareBudget hb;
  hb.vram_total_bytes = primary_vram_avail;
  hb.ram_total_bytes = host_ram_avail;
  hb.max_ctx = max_ctx;
  hb.use_dspark = enable_dspark && !manifest.dspark_path.empty() &&
                  std::filesystem::exists(manifest.dspark_path);
  hb.use_compact_spine = !manifest.compact_path.empty() &&
                         std::filesystem::exists(manifest.compact_path);
  hb.engram_fp4 = (manifest.engram_format == "fp4");
  hb.hot_mxfp4_count = max_pinned_experts;

  const BudgetReport rep = estimate_budget(manifest, hb);
  const bool sc_kv = enable_sidecar_kv && sidecar_vram_avail > 0;
  const std::size_t primary_kv = sc_kv ? (64ULL << 20) : rep.vram_kv_bytes;
  out.primary_vram_required_bytes =
      rep.vram_spine_bytes + primary_kv + rep.vram_dspark_bytes + rep.vram_workspace_bytes +
      rep.vram_l1_hot_mxfp4_bytes;
  out.sidecar_vram_required_bytes = sc_kv ? rep.vram_kv_bytes : 0ULL;
  if (enable_sidecar_l1b && sidecar_vram_avail > out.sidecar_vram_required_bytes + (768ULL << 20)) {
    out.sidecar_vram_required_bytes +=
        std::min<std::size_t>(2ULL << 30, sidecar_vram_avail - out.sidecar_vram_required_bytes - (640ULL << 20));
  }
  out.host_ram_required_bytes = rep.ram_embed_bytes + rep.ram_l2_budget_bytes;
  out.summary = format_budget_report(rep, hb);

  if (out.primary_vram_required_bytes > primary_vram_avail) {
    out.warnings.push_back("Spine + pinned Hot-MXFP4 + KV exceeds available primary GPU VRAM.");
  }
  if (sc_kv && out.sidecar_vram_required_bytes > sidecar_vram_avail) {
    out.warnings.push_back("Sidecar INT8 KV + L1B exceeds secondary GPU free VRAM.");
  }
  return out;
}

struct DeepSeekRuntimeFacade::Impl {
  ManifestInfo manifest;
  RuntimeOptions opts;
  Tokenizer tokenizer;
  std::unique_ptr<DeepSeekV41Runtime> rt;
  KvRamStash kv_ram_stash;
  int primary_dev = -1;
};

DeepSeekRuntimeFacade::DeepSeekRuntimeFacade() : impl_(std::make_unique<Impl>()) {}

DeepSeekRuntimeFacade::~DeepSeekRuntimeFacade() {
  try {
    unload();
  } catch (...) {
  }
}

void DeepSeekRuntimeFacade::load(const FacadeLoadParams& p) {
  auto& m = *impl_;
  if (m.rt) return;

  m.manifest = load_manifest(p.model_dir, p.nvme_stripe_dirs, p.hot_overlay_path,
                             p.max_pinned_experts);

  const std::filesystem::path tok_path = std::filesystem::path(p.model_dir) / "tokenizer.json";
  if (!std::filesystem::exists(tok_path)) {
    throw std::runtime_error("DeepSeek-V4.1 tokenizer.json not found in " + p.model_dir);
  }
  m.tokenizer.load(tok_path.string());

  RuntimeOptions ro;
  ro.device_id = p.device_id;
  ro.kv_sidecar = p.kv_sidecar && p.sidecar_device_id >= 0 && p.sidecar_device_id != p.device_id;
  ro.kv_device_id = ro.kv_sidecar ? p.sidecar_device_id : -1;
  ro.enable_sidecar_l1 =
      p.enable_sidecar_l1 && p.sidecar_device_id >= 0 && p.sidecar_device_id != p.device_id;
  if (ro.enable_sidecar_l1 && ro.kv_device_id < 0) {
    ro.kv_device_id = p.sidecar_device_id;
  }
  ro.sidecar_l1_bytes = p.sidecar_l1_bytes;
  ro.max_ctx = p.max_ctx;
  ro.l1_vram_bytes = p.l1_vram_bytes;
  ro.l2_ram_bytes = p.l2_ram_bytes;
  ro.enable_engram = p.enable_engram;
  ro.enable_dspark = p.enable_dspark;
  ro.dspark_path = p.dspark_path;
  ro.dspark_device_id = p.dspark_device_id;
  ro.tap_count = std::clamp(p.tap_count, 4, 40);
  ro.rs_lens_path = p.rs_lens_path;
  ro.neuron_lens = !p.rs_lens_path.empty();
  ro.kv_cache_dir = p.kv_cache_dir;
  ro.sticky_router_bias = p.sticky_router_bias;
  ro.l3_miss_gate = p.l3_miss_gate;
  ro.max_l3_per_layer = p.max_l3_per_layer;

  m.opts = ro;
  m.primary_dev = ro.device_id;
  m.rt = std::make_unique<DeepSeekV41Runtime>(m.manifest, m.opts);

  // Restore cross-unload host-RAM KV stash if compatible (0 NVMe writes!)
  if (!m.kv_ram_stash.empty()) {
    std::size_t restored_toks = 0;
    if (m.rt->import_kv_checkpoint_ram(m.kv_ram_stash, &restored_toks)) {
      m.kv_ram_stash.clear();
    }
  }
}

void DeepSeekRuntimeFacade::unload() {
  auto& m = *impl_;
  if (!m.rt) return;

  const int dev_pri = m.opts.device_id;
  const int dev_dspark = m.opts.dspark_device_id;
  const int dev_kv = m.rt->kv_sidecar_active() ? m.rt->kv_device_id() : -1;
  const int dev_l1b = m.rt->sidecar_l1_active() ? m.rt->sidecar_l1_device_id() : -1;

  try {
    (void)m.rt->export_deepest_kv_checkpoint_ram(m.kv_ram_stash, kMaxRamStashBytes);
  } catch (...) {
    m.kv_ram_stash.clear();
  }
  m.rt->set_external_tap_sink(nullptr);
  m.rt.reset();

  auto reset_dev = [](int d) {
    if (d >= 0 && cudaSetDevice(d) == cudaSuccess) {
      (void)cudaDeviceReset();
    }
  };
  reset_dev(dev_pri);
  if (dev_dspark >= 0 && dev_dspark != dev_pri) reset_dev(dev_dspark);
  if (dev_kv >= 0 && dev_kv != dev_pri && dev_kv != dev_dspark) reset_dev(dev_kv);
  if (dev_l1b >= 0 && dev_l1b != dev_pri && dev_l1b != dev_dspark && dev_l1b != dev_kv) {
    reset_dev(dev_l1b);
  }
  bump_cuda_context_epoch();
}

bool DeepSeekRuntimeFacade::is_loaded() const noexcept { return impl_->rt != nullptr; }

DeepSeekV41Config DeepSeekRuntimeFacade::config() const { return impl_->manifest.config; }

std::vector<int> DeepSeekRuntimeFacade::live_tap_layers() const {
  if (!impl_->rt) return {4, 9, 14, 19, 24, 29, 34, 39};
  auto layers = impl_->rt->live_tap_layers();
  layers.push_back(impl_->manifest.config.n_layers - 1);
  return layers;
}

FacadeTelemetry DeepSeekRuntimeFacade::telemetry() const {
  FacadeTelemetry t;
  if (!impl_->rt) return t;
  const auto& rt = *impl_->rt;
  const auto& cs = rt.cache_stats();
  const auto& ss = rt.spec_stats();
  t.primary_vram_used_bytes = rt.primary_vram_used_bytes();
  t.sidecar_vram_used_bytes = rt.sidecar_vram_used_bytes();
  t.host_ram_used_bytes = impl_->opts.l2_ram_bytes;
  t.kv_used_tokens = rt.kv_used_tokens();
  t.kv_max_tokens = static_cast<int>(impl_->opts.max_ctx);
  t.l1_hit_rate = cs.l1_hit_rate();
  t.l1_plus_l2_hit_rate = cs.l1_plus_l2_hit_rate();
  t.spec_accept_rate = ss.draft_accept_rate();
  t.dspark_ready = rt.dspark_ready();
  t.kv_sidecar_active = rt.kv_sidecar_active();
  t.sidecar_l1_active = rt.sidecar_l1_active();
  return t;
}

int DeepSeekRuntimeFacade::primary_device_id() const noexcept { return impl_->primary_dev; }

std::vector<int> DeepSeekRuntimeFacade::encode(const std::string& text, bool add_bos) const {
  return impl_->tokenizer.encode(text, add_bos);
}

std::vector<int> DeepSeekRuntimeFacade::encode_plain(const std::string& text) const {
  return impl_->tokenizer.encode_plain(text);
}

std::string DeepSeekRuntimeFacade::decode(const std::vector<int>& ids, bool skip_special) const {
  return impl_->tokenizer.decode(ids, skip_special);
}

std::string DeepSeekRuntimeFacade::decode_token(int id) const {
  return impl_->tokenizer.decode_token(id);
}

FacadeRenderedPrompt DeepSeekRuntimeFacade::render_chat_request(
    const std::string& messages_json,
    const std::string& tools_json,
    bool has_enable_thinking,
    bool enable_thinking,
    const std::string& reasoning_effort) const {
  nlohmann::json body = nlohmann::json::object();
  body["messages"] = nlohmann::json::parse(messages_json);
  if (!tools_json.empty()) body["tools"] = nlohmann::json::parse(tools_json);
  if (has_enable_thinking) {
    body["chat_template_kwargs"] = {{"thinking", enable_thinking}};
  }
  if (!reasoning_effort.empty()) {
    body["reasoning_effort"] = reasoning_effort;
  }
  const auto r = render_deepseek_v41_chat_request(impl_->tokenizer, body, /*add_generation_prompt=*/true);
  FacadeRenderedPrompt out;
  out.token_ids = r.token_ids;
  out.system_prefix_tokens = r.system_prefix_tokens;
  out.checkpoint_len = r.checkpoint_len;
  out.enable_thinking = r.enable_thinking;
  out.has_tools = r.has_tools;
  return out;
}

int DeepSeekRuntimeFacade::bos_id() const noexcept { return impl_->tokenizer.bos_id(); }
int DeepSeekRuntimeFacade::eos_id() const noexcept { return impl_->tokenizer.eos_id(); }
int DeepSeekRuntimeFacade::eot_id() const noexcept { return impl_->tokenizer.eot_id(); }
int DeepSeekRuntimeFacade::think_start_id() const noexcept { return impl_->tokenizer.think_start_id(); }
int DeepSeekRuntimeFacade::think_end_id() const noexcept { return impl_->tokenizer.think_end_id(); }

int DeepSeekRuntimeFacade::prefill_cached_ex(
    const std::vector<int>& token_ids,
    std::size_t checkpoint_len,
    const SamplingParams& sp,
    bool in_thinking,
    int chunk_size,
    float* out_eff_temp,
    float* out_rep_boost,
    std::size_t* out_reused_tokens,
    std::size_t pinned_prefix_len,
    const std::function<bool(int pos, int total)>& on_chunk) {
  return impl_->rt->prefill_prompt_cached_ex(
      token_ids, checkpoint_len, sp, in_thinking, chunk_size, out_eff_temp, out_rep_boost,
      out_reused_tokens, pinned_prefix_len, on_chunk);
}

int DeepSeekRuntimeFacade::decode_step_ex(
    int token_id, int pos, const SamplingParams& sp, const std::vector<int>& recent_tokens,
    bool in_thinking, int think_tokens, float* out_eff_temp, float* out_rep_boost) {
  return impl_->rt->decode_step_ex(token_id, pos, sp, recent_tokens, in_thinking, think_tokens,
                                   out_eff_temp, out_rep_boost);
}

std::vector<int> DeepSeekRuntimeFacade::speculative_decode_step(
    int cur_token, int start_pos, float temperature, float top_p, int top_k, std::uint64_t seed) {
  return impl_->rt->speculative_decode_step(cur_token, start_pos, temperature, top_p, top_k, seed);
}

void DeepSeekRuntimeFacade::save_kv_checkpoint_after_decode(
    const std::vector<int>& full_tokens, std::size_t kv_len) {
  impl_->rt->save_kv_checkpoint_after_decode(full_tokens, kv_len);
}

std::vector<FacadeDecisionLogits> DeepSeekRuntimeFacade::score_decision_batch(
    const std::vector<int>& prefix_tokens,
    const std::vector<FacadeDecisionQuestion>& questions,
    bool reuse_prefix,
    int chunk_size) {
  std::vector<DecisionQuestionTokens> qs;
  qs.reserve(questions.size());
  for (const auto& q : questions) {
    qs.push_back(DecisionQuestionTokens{q.suffix_tokens, q.option_token_ids});
  }
  const auto res = impl_->rt->score_decision_batch(prefix_tokens, qs, reuse_prefix, chunk_size);
  std::vector<FacadeDecisionLogits> out;
  out.reserve(res.questions.size());
  for (const auto& ql : res.questions) {
    out.push_back(FacadeDecisionLogits{ql.option_logits, ql.full_logsumexp});
  }
  return out;
}

double DeepSeekRuntimeFacade::score_sequence_nll(const std::vector<int>& tokens, int start_pos) {
  return impl_->rt->score_sequence_nll(tokens, start_pos);
}

void DeepSeekRuntimeFacade::set_steering(const std::vector<SteeringSpec>& specs) {
  if (impl_->rt) impl_->rt->set_steering(specs);
}

void DeepSeekRuntimeFacade::set_lexotomy(const std::vector<LexotomyRule>& rules) {
  if (impl_->rt) impl_->rt->set_lexotomy(rules);
}

void DeepSeekRuntimeFacade::set_external_tap_sink(const FacadeExternalTapSink* sink) {
  if (!impl_->rt) return;
  if (!sink) {
    impl_->rt->set_external_tap_sink(nullptr);
    return;
  }
  ExternalTapSink es;
  es.emit_device_bf16 = sink->emit_device_bf16;
  es.emit_tokens = sink->emit_tokens;
  es.emit_logits = sink->emit_logits;
  es.emit_idle = sink->emit_idle;
  impl_->rt->set_external_tap_sink(&es);
}

void DeepSeekRuntimeFacade::set_suppress_taps(bool suppress) {
  if (impl_->rt) impl_->rt->set_suppress_taps(suppress);
}

void DeepSeekRuntimeFacade::emit_tap_tokens(std::uint16_t phase, int pos,
                                            const std::vector<int>& tokens) {
  if (impl_->rt) impl_->rt->emit_tap_tokens(static_cast<TapPhase>(phase), pos, tokens);
}

void DeepSeekRuntimeFacade::emit_tap_idle(int pos) {
  if (impl_->rt) impl_->rt->emit_tap_idle(pos);
}

std::vector<float> DeepSeekRuntimeFacade::extract_taps(
    const std::vector<int>& prompt, const std::vector<int>& blocks, TapPoolMode pool) {
  return impl_->rt->extract_taps(prompt, blocks, pool, /*fast_cache=*/false);
}

std::vector<float> DeepSeekRuntimeFacade::extract_taps_layer_major(
    const std::vector<std::vector<int>>& prompts,
    const std::vector<int>& blocks,
    TapPoolMode pool,
    bool final_readout_last_layer,
    const std::function<void(double, const std::string&)>& progress_cb,
    const std::atomic<bool>* cancel) {
  return impl_->rt->extract_taps_layer_major(
      prompts, blocks, pool, final_readout_last_layer, progress_cb, cancel);
}

TrajectoryResult DeepSeekRuntimeFacade::extract_trajectory(const std::vector<int>& prompt) {
  return impl_->rt->extract_trajectory(prompt);
}

FacadePeakDecode DeepSeekRuntimeFacade::decode_patchscope(
    const std::vector<int>& prefix_ids, int placeholder_id, const std::vector<int>& suffix_ids,
    const std::vector<float>& residual_vec, int inject_block, int max_new_tokens,
    float patch_scale, float patch_blend, int eos_id, int newline_id, int think_open_id,
    int eot_id) {
  const auto r = impl_->rt->decode_patchscope(
      prefix_ids, placeholder_id, suffix_ids, residual_vec, inject_block, max_new_tokens,
      patch_scale, patch_blend, eos_id, newline_id, think_open_id, eot_id);
  return FacadePeakDecode{r.token_ids, r.prefill_ms, r.decode_ms, r.reused_prefix};
}

int DeepSeekRuntimeFacade::prefill_branch_ex(
    const std::vector<int>& token_ids, const SamplingParams& sp, bool in_thinking,
    const FacadeBranchOpts& bopts, int chunk_size, float* out_eff_temp, float* out_rep_boost) {
  BranchSteerOptions bo;
  bo.base_specs = bopts.base_specs;
  bo.branch_specs = bopts.branch_specs;
  bo.impulse_only = bopts.impulse_only;
  bo.suppress_prefill_taps = bopts.suppress_prefill_taps;
  return impl_->rt->prefill_prompt_branch_ex(token_ids, sp, in_thinking, bo, chunk_size,
                                             out_eff_temp, out_rep_boost);
}

void DeepSeekRuntimeFacade::project_to_logits(const float* x_host, std::vector<float>& logits_out) {
  impl_->rt->project_to_logits(x_host, logits_out);
}

std::vector<LensTokenProb> DeepSeekRuntimeFacade::project_s_lens_topk(
    const float* q_host, float mean_dot, int top_k) const {
  return impl_->rt->project_s_lens_topk(q_host, mean_dot, top_k);
}

FacadePerturbedEval DeepSeekRuntimeFacade::eval_perturbed(
    const std::vector<int>& prompt, int src_layer, int dst_layer, int tok_slot,
    const std::vector<float>& delta_vec, float scale, bool all_positions, bool want_logits) {
  const auto r = impl_->rt->eval_perturbed(prompt, src_layer, dst_layer, tok_slot, delta_vec,
                                           scale, all_positions, want_logits);
  return FacadePerturbedEval{r.dst_residuals, r.logits};
}

struct FacadeDsmlSplitter::Impl {
  DsmlStreamSplitter splitter;
  explicit Impl(bool enabled) : splitter(enabled) {}
};

FacadeDsmlSplitter::FacadeDsmlSplitter(bool enabled) : impl_(std::make_unique<Impl>(enabled)) {}
FacadeDsmlSplitter::~FacadeDsmlSplitter() = default;

void FacadeDsmlSplitter::feed(const std::string& piece, std::string& safe_content_out) {
  impl_->splitter.feed(piece, safe_content_out);
}

FacadeParsedCompletion FacadeDsmlSplitter::finish(const std::string& id_prefix,
                                                  std::string& trailing_content_out) {
  const auto p = impl_->splitter.finish(id_prefix, trailing_content_out);
  FacadeParsedCompletion out;
  out.content = p.content;
  out.tool_calls.reserve(p.tool_calls.size());
  for (const auto& tc : p.tool_calls) {
    out.tool_calls.push_back(FacadeParsedToolCall{tc.id, tc.name, tc.arguments});
  }
  return out;
}

}  // namespace whalord
