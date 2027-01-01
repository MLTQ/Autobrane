#include "nemochonk_backend.h"

// Internal LeChatonFat runtime headers (resolved privately from src/models/nemochonk/)
#include "lechaton/cache.h"
#include "lechaton/config.h"
#include "model/budget.h"
#include "model/runtime.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

// Autobrane core & mechinterp headers
#include "autobrane/decision_api.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace autobrane {
namespace {

using json = nlohmann::json;

inline float bf16_bits_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

std::vector<int> default_nemochonk_tap_blocks(int num_blocks) {
  std::vector<int> out;
  if (num_blocks >= 8) {
    for (int k = 1; k <= 8; ++k) {
      out.push_back(std::max(0, (k * num_blocks) / 8 - 1));
    }
  } else if (num_blocks >= 4) {
    out = {std::max(0, num_blocks / 4 - 1), std::max(0, num_blocks / 2 - 1),
           std::max(0, (3 * num_blocks) / 4 - 1), num_blocks - 1};
  } else if (num_blocks > 0) {
    out = {num_blocks - 1};
  }
  return out;
}

std::vector<std::string> make_block_labels(const std::vector<int>& blocks) {
  std::vector<std::string> labels;
  labels.reserve(blocks.size());
  for (int b : blocks) labels.push_back("B" + std::to_string(b));
  return labels;
}

std::vector<float> normalize_unit_rms(const std::vector<float>& in, int H) {
  std::vector<float> out(static_cast<std::size_t>(H), 0.0f);
  if (static_cast<int>(in.size()) != H) return out;
  double sq = 0.0;
  for (int i = 0; i < H; ++i) {
    const float v = std::isfinite(in[static_cast<std::size_t>(i)]) ? in[static_cast<std::size_t>(i)] : 0.0f;
    out[static_cast<std::size_t>(i)] = v;
    sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const double rms = std::sqrt(sq / static_cast<double>(std::max(1, H)) + 1e-12);
  if (rms < 1e-8) return out;
  const float inv = static_cast<float>(1.0 / rms);
  for (float& v : out) v *= inv;
  return out;
}

std::vector<LogitLensTokenProb> topk_from_logits(
    std::span<const float> logits, int top_k,
    const std::function<std::string(int32_t)>& decode_fn) {
  const int V = static_cast<int>(logits.size());
  if (V == 0) return {};
  const auto probs = softmax_f32(logits);
  const int k = std::clamp(top_k, 1, std::min(64, V));
  std::vector<int> idx(static_cast<std::size_t>(V));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  std::vector<LogitLensTokenProb> out;
  out.reserve(static_cast<std::size_t>(k));
  for (int i = 0; i < k; ++i) {
    const int tid = idx[static_cast<std::size_t>(i)];
    out.push_back(LogitLensTokenProb{
        tid, decode_fn ? decode_fn(tid) : std::to_string(tid),
        probs[static_cast<std::size_t>(tid)], logits[static_cast<std::size_t>(tid)]});
  }
  return out;
}

class NemoChonkBackend final : public ModelBackend {
 public:
  explicit NemoChonkBackend(ProfileConfig cfg) : cfg_(std::move(cfg)) {
    try_peek_manifest();
  }

  ~NemoChonkBackend() override { unload(); }

  ModelInfo info() const override {
    std::lock_guard<std::mutex> lk(mu_);
    ModelInfo mi;
    mi.id = cfg_.id.empty() ? "nemochonk" : cfg_.id;
    mi.family = "nemochonk";
    mi.display_name = cfg_.display_name.empty() ? "Mistral NemoChonk" : cfg_.display_name;
    mi.model_id = cfg_.model_id.empty() ? "mistralai/NemoChonk-Nano-95B-A7B-Preview" : cfg_.model_id;
    mi.theme_hex = "#CF3C4E";
    mi.num_layers = manifest_ready_ ? static_cast<int>(manifest_.config.blocks.size()) : 40;
    mi.hidden_dim = manifest_ready_ ? manifest_.config.dim : 3072;
    mi.vocab_size = manifest_ready_ ? manifest_.config.vocab_size : 262144;
    mi.max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 32768;
    mi.default_tap_layers =
        runtime_ ? runtime_->tap_blocks() : default_nemochonk_tap_blocks(mi.num_layers);
    mi.tap_labels = make_block_labels(mi.default_tap_layers);
    mi.caps = kCapText | kCapThinking | kCapSpeculative | kCapTieredMoE | kCapSteering |
              kCapAblation | kCapSelfIE | kCapLexotomy | kCapLogitLens | kCapJacobianLens;
    if (!cfg_.rs_lens_path.empty() || rs_lens_.loaded()) {
      mi.caps |= kCapRSLensPack;
    }
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport rep;
    rep.primary_vram_available_bytes = hw.usable_primary_vram();
    rep.sidecar_vram_available_bytes =
        (cfg.enable_sidecar_l1b && hw.has_sidecar_gpu() && hw.sidecar())
            ? hw.sidecar()->free_vram_bytes
            : 0;
    rep.host_ram_available_bytes = hw.usable_host_ram();

    try {
      lechaton::CheckpointManifest mf;
      if (!cfg.model_dir.empty() && std::filesystem::exists(cfg.model_dir)) {
        mf = lechaton::load_checkpoint_manifest(cfg.model_dir.string());
      } else if (manifest_ready_) {
        mf = manifest_;
      } else {
        rep.fits = false;
        rep.warnings.push_back("Checkpoint directory not found: " + cfg.model_dir.string());
        rep.summary = "Mistral NemoChonk checkpoint missing";
        return rep;
      }

      lechaton::HardwareBudget hb;
      hb.vram_total_bytes = hw.primary() ? hw.primary()->total_vram_bytes : 0;
      hb.vram_display_guard_bytes = 1536ULL * 1024 * 1024;
      hb.sidecar_vram_bytes =
          (cfg.enable_sidecar_l1b && hw.has_sidecar_gpu() && hw.sidecar())
              ? hw.sidecar()->free_vram_bytes
              : 0;
      hb.ram_total_bytes = hw.host_ram_total_bytes;
      hb.ram_os_guard_bytes = 10ULL * 1024 * 1024 * 1024;
      hb.max_ctx = static_cast<std::size_t>(cfg.max_ctx > 0 ? cfg.max_ctx : 32768);
      hb.spine_fp8 = cfg.spine_fp8;
      hb.fp8_kv = (cfg.kv_format != "bf16");
      hb.embed_on_cpu = cfg.embed_cpu;
      hb.use_mtp = cfg.enable_spec;
      hb.use_vision = false;
      hb.kv_on_sidecar = false;

      const auto br = lechaton::estimate_budget(mf, hb);
      const std::size_t fixed_vram = br.vram_spine_bytes + br.vram_embed_bytes +
                                     br.vram_lm_head_bytes + br.vram_gdp_state_bytes +
                                     br.vram_dsa_kv_bytes + br.vram_mtp_spine_bytes +
                                     br.vram_workspace_bytes;
      rep.primary_vram_required_bytes = fixed_vram;
      rep.sidecar_vram_required_bytes = br.sidecar_l1b_bytes;
      rep.host_ram_required_bytes = br.ram_embed_bytes + std::min(br.ram_l2_budget_bytes,
                                                                  br.l2_experts * br.expert_mxfp4_bytes);
      rep.summary = lechaton::format_budget_report(br, mf, hb);

      if (!hw.has_primary_gpu()) {
        rep.fits = false;
        rep.warnings.push_back("No CUDA GPU detected in HardwareInventory.");
      } else if (fixed_vram > rep.primary_vram_available_bytes) {
        rep.fits = false;
        rep.warnings.push_back("Spine + KV footprint exceeds usable primary GPU VRAM.");
      }
      if (!mf.weights_present_on_disk) {
        rep.warnings.push_back("Safetensors weight shards are not yet present on disk.");
      }
    } catch (const std::exception& ex) {
      rep.fits = false;
      rep.warnings.push_back(ex.what());
    }
    return rep;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw,
            ProgressCb progress = nullptr) override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    state_ = "loading";
    last_error_.clear();

    try {
      if (!hw.has_primary_gpu()) {
        throw std::runtime_error("NemoChonkBackend: no primary CUDA GPU available");
      }
      if (cfg_.model_dir.empty() || !std::filesystem::exists(cfg_.model_dir)) {
        throw std::runtime_error("NemoChonkBackend: checkpoint directory not found: " +
                                 cfg_.model_dir.string());
      }

      if (progress) progress(0.10, "Loading NemoChonk manifest and Tekken v15 tokenizer");
      manifest_ = lechaton::load_checkpoint_manifest(cfg_.model_dir.string());
      manifest_ready_ = true;
      tokenizer_ = std::make_unique<lechaton::text::TekkenTokenizer>(
          lechaton::text::TekkenTokenizer::load_from_dir(cfg_.model_dir.string()));

      if (progress) progress(0.25, "Loading spine weights, 3-tier MXFP4 expert cache, and Fast Partial-MTP");
      lechaton::RuntimeOptions ropts;
      ropts.primary_device = hw.primary_device;
      // Hardware-agnostic sidecar gating: ONLY enable L1B sidecar when explicitly requested AND present
      ropts.sidecar_device =
          (cfg_.enable_sidecar_l1b && hw.has_sidecar_gpu() && hw.sidecar_device != hw.primary_device)
              ? hw.sidecar_device
              : -1;
      ropts.max_ctx = static_cast<std::size_t>(cfg_.max_ctx > 0 ? cfg_.max_ctx : 32768);
      ropts.spine_fp8 = cfg_.spine_fp8;
      ropts.fp8_kv = (cfg_.kv_format != "bf16");
      ropts.embed_on_cpu = cfg_.embed_cpu;
      ropts.use_mtp = cfg_.enable_spec;
      ropts.spec_mtp = cfg_.enable_spec;
      ropts.prefill_chunk = (cfg_.prefill_chunk > 0) ? std::min(cfg_.prefill_chunk, 256) : 256;
      ropts.io_threads = std::clamp(hw.cpu_threads / 2, 2, 16);
      ropts.tap_socket.clear();  // Managed externally via Autobrane TapStreamer
      ropts.tap_blocks =
          default_nemochonk_tap_blocks(static_cast<int>(manifest_.config.blocks.size()));

      if (cfg_.l1_vram_gb > 0.0) {
        ropts.l1_vram_override_bytes =
            static_cast<std::size_t>(cfg_.l1_vram_gb * 1024.0 * 1024.0 * 1024.0);
      }
      if (cfg_.l2_ram_gb > 0.0) {
        ropts.l2_ram_override_bytes =
            static_cast<std::size_t>(cfg_.l2_ram_gb * 1024.0 * 1024.0 * 1024.0);
      }

      if (auto it = cfg_.extra.find("spine_int8"); it != cfg_.extra.end()) {
        ropts.spine_int8 = (it->second == "1" || it->second == "true");
      }
      if (auto it = cfg_.extra.find("gdp_fp8"); it != cfg_.extra.end()) {
        ropts.gdp_fp8 = (it->second == "1" || it->second == "true");
      }
      if (auto it = cfg_.extra.find("lm_head_fp8"); it != cfg_.extra.end()) {
        ropts.lm_head_fp8 = (it->second == "1" || it->second == "true");
      }
      if (auto it = cfg_.extra.find("mtp_steps"); it != cfg_.extra.end()) {
        ropts.mtp_steps = std::clamp(std::stoi(it->second), 1, 6);
      }
      if (auto it = cfg_.extra.find("mtp_hot_experts"); it != cfg_.extra.end()) {
        ropts.mtp_hot_experts = std::stoi(it->second);
      }
      if (auto it = cfg_.extra.find("cpu_experts_mode"); it != cfg_.extra.end()) {
        ropts.cpu_experts_mode = std::stoi(it->second);
      }
      if (auto it = cfg_.extra.find("sticky_bias"); it != cfg_.extra.end()) {
        ropts.sticky_bias = std::stof(it->second);
      }
      if (auto it = cfg_.extra.find("use_o_direct"); it != cfg_.extra.end()) {
        ropts.use_o_direct = (it->second != "0" && it->second != "false");
      }

      std::size_t free_before = 0, total_mem = 0;
      cudaSetDevice(ropts.primary_device);
      cudaMemGetInfo(&free_before, &total_mem);

      runtime_ = std::make_unique<lechaton::NemoChonkRuntime>(manifest_, ropts);
      primary_device_ = runtime_->primary_device();
      sidecar_device_ = ropts.sidecar_device;

      std::size_t free_after = 0;
      cudaSetDevice(primary_device_);
      cudaMemGetInfo(&free_after, &total_mem);
      primary_vram_used_bytes_ = (free_before > free_after)
                                     ? (free_before - free_after)
                                     : runtime_->spine().vram_bytes();
      sidecar_vram_used_bytes_ = runtime_->peer_active() ? runtime_->peer_vram_bytes() : 0;
      const auto cstats = runtime_->cache().stats();
      host_ram_used_bytes_ = runtime_->spine().host_ram_bytes() +
                             cstats.l2_slots * manifest_.config.moe.expert_mxfp4_bytes();

      if (progress) progress(0.90, "Attaching mechinterp hooks and optional R/S-Lens pack");
      attach_tap_sink_locked();
      apply_combined_steering_locked();
      if (!lexotomy_spec_.token_ids.empty()) {
        runtime_->set_lexotomy(lexotomy_spec_.token_ids, lexotomy_spec_.biases);
      }

      rs_lens_.unload();
      if (!cfg_.rs_lens_path.empty() && std::filesystem::exists(cfg_.rs_lens_path)) {
        try {
          rs_lens_.load(cfg_.rs_lens_path,
                        static_cast<int32_t>(manifest_.config.blocks.size()),
                        manifest_.config.dim);
        } catch (const std::exception& ex) {
          spdlog::warn("[NemoChonkBackend] Failed to load R/S-Lens pack {}: {}",
                       cfg_.rs_lens_path.string(), ex.what());
        }
      }

      state_ = "loaded";
      if (progress) progress(1.0, "Loaded");
      spdlog::info(
          "[NemoChonkBackend] Loaded on device {} (sidecar={}, L1={} experts, L2={} experts, "
          "peer={} experts, cpu_offload={})",
          primary_device_, sidecar_device_, cstats.l1_slots, cstats.l2_slots,
          runtime_->peer_loaded_experts(), runtime_->cpu_offload_active() ? "on" : "off");
    } catch (const std::exception& ex) {
      runtime_.reset();
      rs_lens_.unload();
      primary_vram_used_bytes_ = 0;
      sidecar_vram_used_bytes_ = 0;
      host_ram_used_bytes_ = 0;
      state_ = "error";
      last_error_ = ex.what();
      throw;
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    state_ = "unloading";
    if (runtime_) {
      const int pdev = primary_device_;
      const int sdev = sidecar_device_;
      runtime_->set_external_tap_sink({});
      runtime_.reset();
      if (sdev >= 0 && sdev != pdev && cudaSetDevice(sdev) == cudaSuccess) {
        cudaDeviceSynchronize();
      }
      if (pdev >= 0 && cudaSetDevice(pdev) == cudaSuccess) {
        cudaDeviceSynchronize();
      }
    }
    rs_lens_.unload();
    primary_vram_used_bytes_ = 0;
    sidecar_vram_used_bytes_ = 0;
    host_ram_used_bytes_ = 0;
    last_prefill_tps_ = 0.0;
    last_decode_tps_ = 0.0;
    last_spec_accept_rate_ = 0.0;
    state_ = "unloaded";
  }

  bool is_loaded() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return runtime_ != nullptr;
  }

  TelemetrySnapshot telemetry() const override {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot t;
    t.loaded = (runtime_ != nullptr);
    t.busy = busy_.load(std::memory_order_relaxed);
    t.state = state_;
    t.active_requests = t.busy ? 1 : 0;
    t.primary_vram_used_bytes = primary_vram_used_bytes_;
    t.sidecar_vram_used_bytes = sidecar_vram_used_bytes_;
    t.host_ram_used_bytes = host_ram_used_bytes_;
    t.kv_used_tokens = runtime_ ? runtime_->seq_len() : 0;
    t.kv_max_tokens = runtime_ ? static_cast<int>(runtime_->kv_capacity()) : cfg_.max_ctx;
    t.last_prefill_tps = last_prefill_tps_;
    t.last_decode_tps = last_decode_tps_;
    t.spec_accept_rate = last_spec_accept_rate_;
    if (runtime_) {
      const auto cs = runtime_->cache().stats();
      const double tot = static_cast<double>(std::max<uint64_t>(1, cs.total_requests));
      t.l1_hit_rate = static_cast<double>(cs.l1_hits + cs.l1_remote_hits) / tot;
      t.l1_plus_l2_hit_rate =
          static_cast<double>(cs.l1_hits + cs.l1_remote_hits + cs.l2_hits) / tot;
    }
    t.active_steering_count = static_cast<int>(steering_specs_.size());
    t.active_sculpt_lock_count = static_cast<int>(sculpt_lock_specs_.size());
    t.effective_temp = last_effective_temp_;
    t.last_error = last_error_;
    return t;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens,
                         std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<int32_t> prompt_ids;
    bool start_in_thinking = false;
    bool use_mistral_parser = false;
    encode_prompt_locked(prompt, prompt_ids, start_in_thinking, use_mistral_parser);
    if (prompt_ids.empty()) prompt_ids.push_back(tokenizer_->bos_id());

    lechaton::kernels::SamplingParams sp = to_lechaton_sampling(params.sampling, start_in_thinking);
    if (params.think_budget >= 0) {
      sp.max_think_tokens = params.think_budget;
      if (params.think_budget == 0) sp.start_in_thinking = false;
    } else if (prompt.enable_thinking.has_value() && !(*prompt.enable_thinking)) {
      sp.max_think_tokens = 0;
      sp.start_in_thinking = false;
    }
    last_effective_temp_ = sp.temperature;

    const bool prev_spec = runtime_->spec_mtp_enabled();
    runtime_->set_spec_mtp(params.enable_spec && runtime_->spine().mtp().loaded);

    const bool prev_sup = ext_tap_streamer_ ? ext_tap_streamer_->suppressed() : false;
    struct GenRestoreGuard {
      lechaton::NemoChonkRuntime* rt;
      bool prev_spec;
      TapStreamer* ts;
      bool restore_ts;
      bool prev_sup;
      ~GenRestoreGuard() {
        if (restore_ts && ts) ts->set_suppressed(prev_sup);
        if (rt) rt->set_spec_mtp(prev_spec);
      }
    } gen_guard{runtime_.get(), prev_spec, ext_tap_streamer_, ext_tap_streamer_ && !params.stream_taps,
                prev_sup};
    if (ext_tap_streamer_ && !params.stream_taps) {
      ext_tap_streamer_->set_suppressed(true);
    }

    const int32_t eos_id = tokenizer_->eos_id();
    lechaton::text::MistralStreamParser parser(*tokenizer_);
    parser.set_thinking(sp.start_in_thinking);
    std::string raw_accum;
    bool stopped_by_stop_id = false;
    bool stopped_by_string = false;
    bool callback_stopped = false;

    lechaton::GenerateStats lstats;
    auto gen_ids = runtime_->generate(
        prompt_ids, params.max_new_tokens, sp, eos_id,
        [&](std::int32_t tid) -> bool {
          if (cancel.load(std::memory_order_relaxed)) return false;
          if (tid == eos_id) return false;
          if (std::find(params.stop_ids.begin(), params.stop_ids.end(), tid) !=
              params.stop_ids.end()) {
            stopped_by_stop_id = true;
            return false;
          }

          TokenDelta delta;
          delta.token_id = tid;
          delta.logprob = runtime_->last_token_logprob();
          delta.has_logprob = runtime_->has_last_token_logprob();
          if (use_mistral_parser) {
            const auto sd = parser.push_token(tid);
            delta.is_thinking = parser.in_thinking();
            delta.reasoning_text = sd.reasoning_delta;
            delta.text = sd.content_delta;
            if (sd.finished_tool_call) {
              const int idx = std::max(0, static_cast<int>(parser.tool_calls().size()) - 1);
              delta.tool_calls.push_back(ToolCall{
                  idx, sd.completed_tool_call.id, sd.completed_tool_call.name,
                  sd.completed_tool_call.arguments_json});
            }
          } else {
            const std::string piece = tokenizer_->decode_token(tid, /*skip_special_tokens=*/true);
            delta.text = piece;
            raw_accum += piece;
            delta.is_thinking = false;
          }

          if (!params.stop_strings.empty()) {
            const std::string& hay = use_mistral_parser ? parser.full_content() : raw_accum;
            for (const auto& ss : params.stop_strings) {
              if (!ss.empty() && hay.size() >= ss.size() &&
                  hay.compare(hay.size() - ss.size(), ss.size(), ss) == 0) {
                stopped_by_string = true;
                return false;
              }
            }
          }

          if (on_tokens &&
              (!delta.text.empty() || !delta.reasoning_text.empty() || !delta.tool_calls.empty())) {
            if (!on_tokens(delta)) {
              callback_stopped = true;
              return false;
            }
          }
          return true;
        },
        &lstats, nullptr, nullptr);

    if (use_mistral_parser) {
      const auto flushed = parser.flush_pending_tool_calls();
      if (on_tokens && !flushed.empty()) {
        TokenDelta td;
        const int base_idx = std::max(
            0, static_cast<int>(parser.tool_calls().size()) - static_cast<int>(flushed.size()));
        for (std::size_t i = 0; i < flushed.size(); ++i) {
          td.tool_calls.push_back(ToolCall{
              base_idx + static_cast<int>(i), flushed[i].id, flushed[i].name,
              flushed[i].arguments_json});
        }
        on_tokens(td);
      }
    }

    // Record last run for counterfactual branch_steer()
    last_run_prompt_ids_ = prompt_ids;
    last_run_gen_ids_ = gen_ids;
    last_run_sampling_ = sp;
    last_run_start_think_ = sp.start_in_thinking;
    last_run_used_chat_parser_ = use_mistral_parser;

    GenerateStats out;
    out.prompt_tokens = lstats.prompt_tokens;
    out.reused_tokens = 0;
    out.generated_tokens = lstats.generated_tokens;
    out.prefill_seconds = lstats.prefill_ms * 1e-3;
    out.decode_seconds = lstats.decode_ms * 1e-3;
    out.spec_rounds = lstats.spec_cycles;
    out.spec_accepted = lstats.mtp_accepted + lstats.look_accepted;
    if (use_mistral_parser) {
      out.full_text = parser.full_content();
      out.full_reasoning = parser.full_reasoning();
      const auto& ptcs = parser.tool_calls();
      out.tool_calls.reserve(ptcs.size());
      for (std::size_t i = 0; i < ptcs.size(); ++i) {
        out.tool_calls.push_back(
            ToolCall{static_cast<int>(i), ptcs[i].id, ptcs[i].name, ptcs[i].arguments_json});
      }
    } else {
      out.full_text = raw_accum;
    }

    if (cancel.load(std::memory_order_relaxed) || callback_stopped) {
      out.finish_reason = "cancelled";
    } else if (stopped_by_stop_id || stopped_by_string) {
      out.finish_reason = "stop";
    } else if (use_mistral_parser && !parser.tool_calls().empty()) {
      out.finish_reason = "tool_calls";
    } else if (lstats.generated_tokens >= params.max_new_tokens) {
      out.finish_reason = "length";
    } else {
      out.finish_reason = "stop";
    }

    last_prefill_tps_ = out.prefill_tps();
    last_decode_tps_ = out.decode_tps();
    const int tot_draft = lstats.mtp_drafted + lstats.look_drafted;
    last_spec_accept_rate_ =
        tot_draft > 0 ? static_cast<double>(out.spec_accepted) / static_cast<double>(tot_draft)
                      : 0.0;
    return out;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    std::vector<int32_t> prefix_ids;
    bool unused_think = false;
    bool unused_chat = false;
    encode_prompt_locked(req.prompt, prefix_ids, unused_think, unused_chat);
    if (prefix_ids.empty()) prefix_ids.push_back(tokenizer_->bos_id());

    lechaton::DecisionQuestionTokens q;
    q.option_token_ids.reserve(req.choices.size());
    for (const auto& c : req.choices) {
      if (!c.token_ids.empty()) {
        q.option_token_ids.push_back(c.token_ids);
      } else {
        std::vector<int32_t> tids;
        auto enc_plain = tokenizer_->encode(c.label, false, false, false);
        if (!enc_plain.empty()) tids.push_back(enc_plain[0]);
        auto enc_space = tokenizer_->encode(" " + c.label, false, false, false);
        if (!enc_space.empty() &&
            std::find(tids.begin(), tids.end(), enc_space[0]) == tids.end()) {
          tids.push_back(enc_space[0]);
        }
        q.option_token_ids.push_back(std::move(tids));
      }
    }

    const auto batch = runtime_->score_decision_batch(prefix_ids, {q}, /*reuse_prefix=*/true);
    DecisionResult res;
    if (batch.questions.empty()) return res;
    const auto& qr = batch.questions[0];

    const std::size_t M = qr.option_logits.size();
    res.logprobs.resize(M, -1e9);
    res.probs.resize(M, 0.0);
    if (M == 0) return res;

    double max_l = -1e30;
    for (std::size_t i = 0; i < M; ++i) {
      res.logprobs[i] = static_cast<double>(qr.option_logits[i]) - qr.full_logsumexp;
      if (static_cast<double>(qr.option_logits[i]) > max_l) {
        max_l = static_cast<double>(qr.option_logits[i]);
        res.best_index = static_cast<int>(i);
      }
    }
    double sum_e = 0.0;
    for (std::size_t i = 0; i < M; ++i) {
      res.probs[i] = std::exp(static_cast<double>(qr.option_logits[i]) - max_l);
      sum_e += res.probs[i];
    }
    const double inv = 1.0 / std::max(sum_e, 1e-30);
    double ent = 0.0;
    for (std::size_t i = 0; i < M; ++i) {
      res.probs[i] *= inv;
      if (req.return_entropy && res.probs[i] > 1e-12) {
        ent -= res.probs[i] * std::log(res.probs[i]);
      }
    }
    res.entropy = ent;
    return res;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    return tokenizer_->encode(text, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
  }

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const auto& tok = *tokenizer_;
    auto append_enc = [&](std::vector<std::int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = tok.encode(s, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    std::vector<std::int32_t> prefix_ids;
    if (!req.null_mode && !req.messages_json.empty()) {
      const auto jmsgs = json::parse(req.messages_json);
      std::vector<lechaton::text::ChatMessage> msgs;
      bool has_sys = false;
      for (const auto& jm : jmsgs) {
        if (!jm.is_object()) continue;
        lechaton::text::ChatMessage cm;
        cm.role = jm.value("role", "user");
        if (cm.role == "system" || cm.role == "developer") has_sys = true;
        if (jm.contains("content") && jm["content"].is_string()) {
          cm.content = jm["content"].get<std::string>();
        } else if (jm.contains("content") && jm["content"].is_array()) {
          for (const auto& part : jm["content"]) {
            if (part.is_object() && part.value("type", "") == "text") {
              cm.content += part.value("text", "");
            }
          }
        }
        msgs.push_back(std::move(cm));
      }
      if (!has_sys && !req.system_prompt.empty()) {
        msgs.insert(msgs.begin(), {"system", req.system_prompt, "", "", "", {}});
      }
      lechaton::text::ChatFormatOptions cf;
      cf.reasoning_effort = "";
      prefix_ids = lechaton::text::format_mistral_v15_chat(tok, msgs, cf);
      prefix_ids.push_back(tok.inst_start_id());
    } else {
      prefix_ids.push_back(tok.bos_id());
      if (!req.system_prompt.empty()) {
        prefix_ids.push_back(tok.sys_start_id());
        append_enc(prefix_ids, req.system_prompt);
        prefix_ids.push_back(tok.sys_end_id());
      }
      prefix_ids.push_back(tok.inst_start_id());
      append_enc(prefix_ids, std::string("Context:\n") +
                                 (req.null_mode ? std::string(decision_api::kNullContextPlaceholder)
                                                : req.input_text) +
                                 "\n\n");
    }

    std::vector<lechaton::DecisionQuestionTokens> qtoks;
    qtoks.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      lechaton::DecisionQuestionTokens qt;
      append_enc(qt.suffix_tokens, q.suffix_text);
      qt.suffix_tokens.push_back(tok.inst_end_id());
      qt.suffix_tokens.push_back(tok.think_start_id());
      if (req.enable_thinking) {
        append_enc(qt.suffix_tokens, "\n");
      } else {
        qt.suffix_tokens.push_back(tok.think_end_id());
      }
      if (!req.answer_prefix.empty()) append_enc(qt.suffix_tokens, req.answer_prefix);
      qt.option_token_ids = q.option_token_ids;
      qtoks.push_back(std::move(qt));
    }

    auto on_prog = [&](int, int) -> bool { return !cancel.load(std::memory_order_acquire); };
    const auto batch =
        runtime_->score_decision_batch(prefix_ids, qtoks, req.reuse_prefix, on_prog);

    DecisionBatchRes out;
    out.prefix_tokens = batch.prefix_tokens;
    out.reused_prefix_tokens = batch.reused_prefix_tokens;
    out.prefix_ms = batch.prefix_ms;
    out.questions_ms = batch.questions_ms;
    out.cancelled = batch.cancelled;
    out.questions.reserve(batch.questions.size());
    for (const auto& qr : batch.questions) {
      DecisionBatchItemResult item;
      item.option_logits = qr.option_logits;
      item.full_logsumexp = qr.full_logsumexp;
      item.suffix_tokens = qr.suffix_tokens;
      out.questions.push_back(std::move(item));
    }
    return out;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    return runtime_->eval_nll(std::vector<std::int32_t>(tokens.begin(), tokens.end()));
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const int nb = static_cast<int>(manifest_.config.blocks.size());
    const int H = manifest_.config.dim;

    std::vector<int> blocks = req.layers.empty() ? runtime_->tap_blocks() : req.layers;
    for (int& b : blocks) b = std::clamp(b, 0, nb - 1);

    lechaton::TapReadoutMode rmode = lechaton::TapReadoutMode::Final;
    if (req.readout == "next" || req.readout == "next_block") {
      rmode = lechaton::TapReadoutMode::NextBlock;
    } else if (req.readout == "mean_streams" || req.readout == "layer_mix") {
      rmode = lechaton::TapReadoutMode::MeanStreams;
    }

    ResidualBatch batch;
    batch.num_layers = static_cast<int>(blocks.size());
    batch.hidden_dim = H;
    batch.layer_indices = blocks;
    batch.layer_labels = make_block_labels(blocks);

    if (req.prompts.empty() || blocks.empty()) return batch;

    if (req.pool == "all_tokens") {
      int total_tokens = 0;
      for (const auto& p : req.prompts) {
        auto ids = tokenizer_->encode(p, /*add_bos=*/true, /*add_eos=*/false, /*allow_special=*/false);
        if (ids.empty()) ids.push_back(tokenizer_->bos_id());
        const int T = static_cast<int>(ids.size());
        auto traj_bf16 = runtime_->extract_trajectory_bf16(ids, blocks, rmode);  // [blocks.size(), T, H]

        batch.item_token_counts.push_back(T);
        for (int32_t tid : ids) {
          batch.token_ids.push_back(tid);
          batch.token_texts.push_back(tokenizer_->decode_token(tid, false));
        }

        const std::size_t old_sz = batch.data.size();
        batch.data.resize(old_sz + static_cast<std::size_t>(T) * blocks.size() * H);
        // Transpose [num_layers, T, H] BF16 -> [T, num_layers, H] FP32
        for (int t = 0; t < T; ++t) {
          for (std::size_t li = 0; li < blocks.size(); ++li) {
            const std::size_t src =
                (li * static_cast<std::size_t>(T) + static_cast<std::size_t>(t)) * H;
            const std::size_t dst =
                old_sz + (static_cast<std::size_t>(t) * blocks.size() + li) * H;
            for (int h = 0; h < H; ++h) {
              batch.data[dst + h] = bf16_bits_to_f32(traj_bf16[src + h]);
            }
          }
        }
        total_tokens += T;
      }
      batch.num_items = total_tokens;
    } else {
      lechaton::TapPoolMode pm = lechaton::TapPoolMode::Mean;
      if (req.pool == "last") pm = lechaton::TapPoolMode::Last;
      else if (req.pool == "mean_no_bos" || req.pool == "mean_nobos") pm = lechaton::TapPoolMode::MeanNoBos;

      const std::size_t total_p = req.prompts.size();
      batch.num_items = static_cast<int>(total_p);
      batch.data.resize(static_cast<std::size_t>(batch.num_items) * blocks.size() * H);
      for (std::size_t pi = 0; pi < total_p; ++pi) {
        if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
        auto ids = tokenizer_->encode(req.prompts[pi], /*add_bos=*/true, /*add_eos=*/false,
                                      /*allow_special=*/false);
        if (ids.empty()) ids.push_back(tokenizer_->bos_id());
        batch.item_token_counts.push_back(static_cast<int>(ids.size()));
        auto flat = runtime_->extract_taps(ids, blocks, pm, rmode);  // [blocks.size() * H]
        std::copy_n(flat.data(), blocks.size() * static_cast<std::size_t>(H),
                    batch.data.data() + pi * blocks.size() * H);
        if (req.progress_cb && (((pi + 1) & 15) == 0 || pi + 1 == total_p)) {
          req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                          "Concepts " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
        }
      }
    }
    return batch;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (req.wait_lock) {
      lk.lock();
    } else if (!lk.try_lock()) {
      return {};
    }
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    const int H = manifest_.config.dim;
    if (static_cast<int>(req.residual.size()) != H) {
      throw std::invalid_argument("NemoChonkBackend::decode_peak residual dimension mismatch");
    }

    const std::string prefix_txt =
        !req.prefix_override.empty()
            ? req.prefix_override
            : std::string(
                  "cat -> Domestic feline\n"
                  "photosynthesis -> Plant light energy conversion\n"
                  "Westphalia -> Early modern European sovereignty\n"
                  "qualia -> Subjective conscious experience\n");
    const std::string suffix_txt =
        !req.suffix_override.empty() ? req.suffix_override : std::string(" ->");
    const auto prefix_ids =
        tokenizer_->encode(prefix_txt, /*add_bos=*/true, /*add_eos=*/false, /*allow_special=*/false);
    const auto suffix_ids =
        tokenizer_->encode(suffix_txt, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
    const auto ph_toks = tokenizer_->encode("X", false, false, false);
    const int32_t placeholder_id = ph_toks.empty() ? 1 : ph_toks[0];
    const auto nl_toks = tokenizer_->encode("\n", false, false, false);
    const int32_t nl_id = nl_toks.empty() ? -1 : nl_toks[0];

    const int inject_blk = (req.inject_layer >= 0) ? req.inject_layer : 2;
    const int max_toks = std::clamp(req.max_tokens, 2, 32);

    const auto dec = runtime_->decode_patchscope(
        prefix_ids, placeholder_id, suffix_ids, req.residual,
        inject_blk, max_toks, /*patch_scale=*/1.0f, /*patch_blend=*/1.0f,
        tokenizer_->eos_id(), nl_id, tokenizer_->think_start_id());

    std::string clean = tokenizer_->decode(dec.token_ids, /*skip_special_tokens=*/true);
    if (const auto p_nl = clean.find('\n'); p_nl != std::string::npos) clean.resize(p_nl);
    if (const auto p_ar = clean.find("->"); p_ar != std::string::npos && p_ar > 0) clean.resize(p_ar);
    auto is_trim = [](unsigned char ch) {
      return ch == ' ' || ch == '\t' || ch == '\r' || ch == '"' || ch == '\'' || ch == '`';
    };
    while (!clean.empty() && is_trim(static_cast<unsigned char>(clean.front()))) clean.erase(clean.begin());
    while (!clean.empty() && (is_trim(static_cast<unsigned char>(clean.back())) || clean.back() == '.')) {
      clean.pop_back();
    }

    SelfIEResult out;
    out.verbalization = std::move(clean);
    out.token_ids = dec.token_ids;
    out.latency_ms = dec.prefill_ms + dec.decode_ms;
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    const int nb = manifest_ready_ ? static_cast<int>(manifest_.config.blocks.size()) : 40;
    const int H = manifest_ready_ ? manifest_.config.dim : 3072;

    steering_specs_.clear();
    for (const auto& s : specs) {
      if (static_cast<int>(s.direction.size()) != H) continue;
      if (std::fabs(s.strength) < 1e-5f && !s.directional_ablate) continue;
      lechaton::SteeringSpec ls;
      ls.slug = s.slug;
      ls.label = s.label;
      ls.strength = s.strength;
      ls.layer_start = std::clamp(s.layer_start, 0, nb - 1);
      ls.layer_end = (s.layer_end < 0) ? (nb - 1) : std::clamp(s.layer_end, ls.layer_start, nb - 1);
      ls.stream_mask = (s.stream_mask & 0x7u) != 0u ? (s.stream_mask & 0x7u) : 0x7u;
      ls.rms_distributed = s.rms_distributed;
      ls.directional_ablate = s.directional_ablate;
      ls.ablate_beta = s.directional_ablate ? std::clamp(std::fabs(s.strength), 0.1f, 1.5f) : 0.0f;
      ls.vector = normalize_unit_rms(s.direction, H);
      steering_specs_.push_back(std::move(ls));
    }
    apply_combined_steering_locked();
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    sculpt_lock_specs_ = convert_sculpt_locks_locked(locks);
    apply_combined_steering_locked();
  }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);

    if (last_run_prompt_ids_.empty()) {
      throw std::runtime_error("NemoChonkBackend::branch_steer: no previous generation run recorded");
    }

    std::vector<int32_t> full_ids = last_run_prompt_ids_;
    full_ids.insert(full_ids.end(), last_run_gen_ids_.begin(), last_run_gen_ids_.end());
    const int total_n = static_cast<int>(full_ids.size());
    const int branch_pos = std::clamp(req.branch_pos, 0, total_n - 1);
    const int keep_len = branch_pos + 1;
    std::vector<int32_t> branch_prefix(full_ids.begin(), full_ids.begin() + keep_len);

    // Reconstruct exact thinking state at branch_pos
    bool think_at_branch = last_run_start_think_;
    const int p_len = static_cast<int>(last_run_prompt_ids_.size());
    std::vector<int32_t> kept_gen;
    if (keep_len > p_len) {
      kept_gen.assign(full_ids.begin() + p_len, full_ids.begin() + keep_len);
      for (int32_t tid : kept_gen) {
        if (tid == tokenizer_->think_start_id()) think_at_branch = true;
        else if (tid == tokenizer_->think_end_id()) think_at_branch = false;
      }
    }

    auto pin_specs = convert_sculpt_locks_locked(req.pins);
    lechaton::BranchSteerOptions bopts;
    bopts.base_specs = combined_steering_locked();
    bopts.branch_specs = bopts.base_specs;
    bopts.branch_specs.insert(bopts.branch_specs.end(), pin_specs.begin(), pin_specs.end());
    bopts.impulse_only = (req.mode == "impulse");
    bopts.suppress_prefill_taps = true;

    lechaton::kernels::SamplingParams sp = last_run_sampling_;
    sp.seed = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    sp.think_open_id = tokenizer_->think_start_id();
    sp.think_close_id = tokenizer_->think_end_id();
    sp.start_in_thinking = think_at_branch;

    lechaton::text::MistralStreamParser parser(*tokenizer_);
    parser.set_thinking(think_at_branch);
    std::string raw_text;

    lechaton::GenerateStats gstats;
    auto new_gen = runtime_->generate(
        branch_prefix, std::clamp(req.max_tokens, 1, 4096), sp, tokenizer_->eos_id(),
        [&](std::int32_t tid) {
          if (last_run_used_chat_parser_) {
            parser.push_token(tid);
          } else {
            raw_text += tokenizer_->decode_token(tid, true);
          }
          return true;
        },
        &gstats, nullptr, &bopts);
    if (last_run_used_chat_parser_) parser.flush_pending_tool_calls();

    std::vector<int32_t> merged_gen = kept_gen;
    merged_gen.insert(merged_gen.end(), new_gen.begin(), new_gen.end());
    last_run_gen_ids_ = std::move(merged_gen);

    BranchSteerResult out;
    out.branch_pos = branch_pos;
    out.token_ids = new_gen;
    out.text = last_run_used_chat_parser_ ? parser.full_content() : raw_text;
    out.reasoning = last_run_used_chat_parser_ ? parser.full_reasoning() : std::string();
    out.hidden_dim = manifest_.config.dim;
    out.num_taps = static_cast<int>(runtime_->tap_blocks().size());

    if (!new_gen.empty()) {
      std::vector<int32_t> forked = branch_prefix;
      forked.insert(forked.end(), new_gen.begin(), new_gen.end());
      const auto& tblocks = runtime_->tap_blocks();
      auto traj = runtime_->extract_trajectory_bf16(forked, tblocks, lechaton::TapReadoutMode::Final);
      const int T_all = static_cast<int>(forked.size());
      const int T_b = static_cast<int>(new_gen.size());
      const int H = out.hidden_dim;
      out.taps_flat.resize(static_cast<std::size_t>(T_b) * tblocks.size() * H);
      for (int t = 0; t < T_b; ++t) {
        const int global_t = keep_len + t;
        for (std::size_t li = 0; li < tblocks.size(); ++li) {
          const std::size_t src =
              (li * static_cast<std::size_t>(T_all) + static_cast<std::size_t>(global_t)) * H;
          const std::size_t dst = (static_cast<std::size_t>(t) * tblocks.size() + li) * H;
          for (int h = 0; h < H; ++h) out.taps_flat[dst + h] = bf16_bits_to_f32(traj[src + h]);
        }
      }
    }
    return out;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    lexotomy_spec_ = spec;
    if (runtime_) {
      runtime_->set_lexotomy(spec.token_ids, spec.biases);
    }
  }

  void set_tap_streamer(TapStreamer* streamer) override {
    std::lock_guard<std::mutex> lk(mu_);
    ext_tap_streamer_ = streamer;
    attach_tap_sink_locked();
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    const int nb = static_cast<int>(manifest_.config.blocks.size());
    const int H = manifest_.config.dim;
    const int V = manifest_.config.vocab_size;

    std::vector<int32_t> ids;
    bool unused_think = false;
    bool unused_chat = false;
    encode_prompt_locked(req.prompt, ids, unused_think, unused_chat);
    if (ids.empty()) ids.push_back(tokenizer_->bos_id());

    std::vector<int> req_blocks = req.layers;
    if (req_blocks.empty()) {
      // Dense cortical stride across all 40 fused blocks (including B0 and final block B39)
      req_blocks.push_back(0);
      for (int b = 3; b < nb; b += 4) req_blocks.push_back(b);
      if (req_blocks.back() != nb - 1) req_blocks.push_back(nb - 1);
    }
    for (int& b : req_blocks) b = std::clamp(b, 0, nb - 1);

    std::vector<int> cap_blocks = req_blocks;
    int final_cap_idx = -1;
    for (std::size_t i = 0; i < cap_blocks.size(); ++i) {
      if (cap_blocks[i] == nb - 1) {
        final_cap_idx = static_cast<int>(i);
        break;
      }
    }
    if (final_cap_idx < 0) {
      final_cap_idx = static_cast<int>(cap_blocks.size());
      cap_blocks.push_back(nb - 1);
    }

    auto traj_bf16 =
        runtime_->extract_trajectory_bf16(ids, cap_blocks, lechaton::TapReadoutMode::Final);
    const int T = static_cast<int>(ids.size());
    const int max_pos = std::clamp(req.max_positions, 1, T);
    const int pos_start = T - max_pos;

    auto extract_layer_slice_f32 = [&](int cap_idx) {
      std::vector<float> buf(static_cast<std::size_t>(max_pos) * H);
      for (int p = 0; p < max_pos; ++p) {
        const std::size_t src =
            (static_cast<std::size_t>(cap_idx) * T + static_cast<std::size_t>(pos_start + p)) * H;
        for (int h = 0; h < H; ++h) {
          buf[static_cast<std::size_t>(p) * H + h] = bf16_bits_to_f32(traj_bf16[src + h]);
        }
      }
      return buf;
    };

    const auto final_h = extract_layer_slice_f32(final_cap_idx);
    const auto final_logits_all =
        runtime_->project_residuals_to_logits(final_h.data(), max_pos, /*apply_final_norm=*/true);
    std::vector<std::vector<float>> final_probs(static_cast<std::size_t>(max_pos));
    for (int p = 0; p < max_pos; ++p) {
      final_probs[static_cast<std::size_t>(p)] =
          softmax_f32(std::span<const float>(final_logits_all.data() + static_cast<std::size_t>(p) * V, V));
    }

    auto decode_fn = [&](int32_t tid) { return tokenizer_->decode_token(tid, false); };

    LogitLensResult res;
    res.layers = req_blocks;
    res.layer_labels = make_block_labels(req_blocks);
    res.prompt_token_ids.assign(ids.begin() + pos_start, ids.end());
    res.prompt_token_texts.reserve(static_cast<std::size_t>(max_pos));
    for (int32_t tid : res.prompt_token_ids) {
      res.prompt_token_texts.push_back(tokenizer_->decode_token(tid, false));
    }
    res.cells.reserve(static_cast<std::size_t>(max_pos) * req_blocks.size());

    for (std::size_t li = 0; li < req_blocks.size(); ++li) {
      const int blk = req_blocks[li];
      const std::vector<float>* logits_ptr = &final_logits_all;
      std::vector<float> layer_logits;
      if (static_cast<int>(li) != final_cap_idx) {
        const auto lh = extract_layer_slice_f32(static_cast<int>(li));
        layer_logits =
            runtime_->project_residuals_to_logits(lh.data(), max_pos, /*apply_final_norm=*/true);
        logits_ptr = &layer_logits;
      }
      for (int p = 0; p < max_pos; ++p) {
        auto cell = analyze_logit_lens_cell(
            blk, pos_start + p,
            std::span<const float>(logits_ptr->data() + static_cast<std::size_t>(p) * V, V),
            final_probs[static_cast<std::size_t>(p)], req.top_k, req.track_tokens, decode_fn);
        res.cells.push_back(std::move(cell));
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const auto t0 = std::chrono::steady_clock::now();

    const int nb = static_cast<int>(manifest_.config.blocks.size());
    const int H = manifest_.config.dim;
    const int V = manifest_.config.vocab_size;

    std::vector<int32_t> ids;
    bool unused_think = false;
    bool unused_chat = false;
    encode_prompt_locked(req.prompt, ids, unused_think, unused_chat);
    if (ids.empty()) ids.push_back(tokenizer_->bos_id());

    const int T = static_cast<int>(ids.size());
    const int src_blk = std::clamp(req.src_layer, 0, nb - 1);
    const int dst_blk = (req.dst_layer < 0) ? (nb - 1) : std::clamp(req.dst_layer, src_blk, nb - 1);
    const int tok_pos = (req.token_pos < 0) ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);
    const int inject_after = (src_blk < dst_blk) ? src_blk : (src_blk - 1);

    auto decode_fn = [&](int32_t tid) { return tokenizer_->decode_token(tid, false); };
    auto vocab_decode_fn = [&](const std::vector<float>& vec, int top_k) {
      const auto logits =
          runtime_->project_residuals_to_logits(vec.data(), 1, /*apply_final_norm=*/true);
      return topk_from_logits(logits, top_k, decode_fn);
    };

    // Baseline residual at src_blk for RMS-scaled finite-difference epsilon
    std::vector<int32_t> prefix_to_pos(ids.begin(), ids.begin() + tok_pos + 1);
    auto base_src_bf16 =
        runtime_->extract_trajectory_bf16(prefix_to_pos, {src_blk}, lechaton::TapReadoutMode::Final);
    std::vector<float> h_src(static_cast<std::size_t>(H));
    double s2 = 0.0;
    for (int h = 0; h < H; ++h) {
      const float v = bf16_bits_to_f32(base_src_bf16[static_cast<std::size_t>(tok_pos) * H + h]);
      h_src[static_cast<std::size_t>(h)] = v;
      s2 += static_cast<double>(v) * v;
    }
    const float norm_h = static_cast<float>(std::sqrt(s2 + 1e-8));
    const float eps = std::max(1e-3f, std::max(0.05f, req.eps_scale) * norm_h);

    if (req.mode == JacobianMode::LayerSpectrum) {
      auto jvp_eval_fn = [&](const std::vector<float>& v_in) -> std::vector<float> {
        std::vector<float> hp, hm;
        runtime_->extract_perturbed_block(prefix_to_pos, inject_after, dst_blk, tok_pos,
                                          v_in, +eps, /*capture_dst_all_pos=*/true,
                                          /*capture_last_logits=*/false, &hp, nullptr);
        runtime_->extract_perturbed_block(prefix_to_pos, inject_after, dst_blk, tok_pos,
                                          v_in, -eps, /*capture_dst_all_pos=*/true,
                                          /*capture_last_logits=*/false, &hm, nullptr);
        std::vector<float> y(static_cast<std::size_t>(H), 0.0f);
        const std::size_t off = static_cast<std::size_t>(tok_pos) * H;
        const float inv2e = 0.5f / eps;
        for (int h = 0; h < H; ++h) {
          y[static_cast<std::size_t>(h)] = (hp[off + h] - hm[off + h]) * inv2e;
        }
        return y;
      };
      return solve_jacobian_spectrum_jvp(primary_device_, H, src_blk, dst_blk, tok_pos,
                                         req.rank, req.top_k, jvp_eval_fn, vocab_decode_fn);
    }

    JacobianLensResult res;
    res.mode = req.mode;
    res.src_layer = src_blk;
    res.dst_layer = dst_blk;
    res.token_pos = tok_pos;

    if (req.mode == JacobianMode::TokenCausal) {
      const int max_causal = std::min(T, 24);
      const int p0 = T - max_causal;
      res.causal_dim = max_causal;
      res.token_texts.reserve(static_cast<std::size_t>(max_causal));
      for (int p = p0; p < T; ++p) {
        res.token_texts.push_back(tokenizer_->decode_token(ids[static_cast<std::size_t>(p)], false));
      }
      res.causal_matrix.assign(static_cast<std::size_t>(max_causal) * max_causal, 0.0f);

      const int n_probes = std::clamp(req.rank, 2, 4);
      std::mt19937_64 rng(2026);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<std::vector<float>> probes(static_cast<std::size_t>(n_probes),
                                             std::vector<float>(static_cast<std::size_t>(H)));
      for (int k = 0; k < n_probes; ++k) {
        double n2 = 0.0;
        for (int h = 0; h < H; ++h) {
          const float v = nd(rng);
          probes[static_cast<std::size_t>(k)][static_cast<std::size_t>(h)] = v;
          n2 += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(std::max(n2, 1e-12)));
        for (float& x : probes[static_cast<std::size_t>(k)]) x *= inv;
      }

      const float inv2e = 0.5f / eps;
      for (int t1 = 0; t1 < max_causal; ++t1) {
        std::vector<double> accum(static_cast<std::size_t>(max_causal), 0.0);
        for (int k = 0; k < n_probes; ++k) {
          std::vector<float> hp, hm;
          runtime_->extract_perturbed_block(ids, inject_after, dst_blk, p0 + t1,
                                            probes[static_cast<std::size_t>(k)], +eps,
                                            /*capture_dst_all_pos=*/true,
                                            /*capture_last_logits=*/false, &hp, nullptr);
          runtime_->extract_perturbed_block(ids, inject_after, dst_blk, p0 + t1,
                                            probes[static_cast<std::size_t>(k)], -eps,
                                            /*capture_dst_all_pos=*/true,
                                            /*capture_last_logits=*/false, &hm, nullptr);
          for (int t2 = t1; t2 < max_causal; ++t2) {
            const std::size_t off = static_cast<std::size_t>(p0 + t2) * H;
            double d2 = 0.0;
            for (int h = 0; h < H; ++h) {
              const double jv = static_cast<double>(hp[off + h] - hm[off + h]) * inv2e;
              d2 += jv * jv;
            }
            accum[static_cast<std::size_t>(t2)] += d2;
          }
        }
        for (int t2 = t1; t2 < max_causal; ++t2) {
          res.causal_matrix[static_cast<std::size_t>(t2) * max_causal + t1] =
              static_cast<float>(std::sqrt(accum[static_cast<std::size_t>(t2)] / n_probes));
        }
      }
    } else if (req.mode == JacobianMode::ConceptLogit) {
      const int inject_b = (req.src_layer > 0) ? src_blk : (nb / 2);
      const float inv2e = 0.5f / eps;
      for (const auto& dir : req.probe_directions) {
        if (static_cast<int>(dir.direction.size()) != H) continue;
        std::vector<float> u = dir.direction;
        double n2 = 0.0;
        for (float x : u) n2 += static_cast<double>(x) * x;
        const float inv = static_cast<float>(1.0 / std::sqrt(std::max(n2, 1e-12)));
        for (float& x : u) x *= inv;

        std::vector<float> lp, lm;
        runtime_->extract_perturbed_block(prefix_to_pos, inject_b, nb - 1, tok_pos,
                                          u, +eps, /*capture_dst_all_pos=*/false,
                                          /*capture_last_logits=*/true, nullptr, &lp);
        runtime_->extract_perturbed_block(prefix_to_pos, inject_b, nb - 1, tok_pos,
                                          u, -eps, /*capture_dst_all_pos=*/false,
                                          /*capture_last_logits=*/true, nullptr, &lm);

        std::vector<float> dl(static_cast<std::size_t>(V));
        double norm2 = 0.0;
        for (int v = 0; v < V; ++v) {
          const float d = (lp[static_cast<std::size_t>(v)] - lm[static_cast<std::size_t>(v)]) * inv2e;
          dl[static_cast<std::size_t>(v)] = d;
          norm2 += static_cast<double>(d) * d;
        }

        const int k = std::clamp(req.top_k, 1, std::min(32, V));
        std::vector<int> idx(static_cast<std::size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);

        JacobianLensResult::ConceptSensitivity cs;
        cs.label = dir.label.empty() ? dir.slug : dir.label;
        cs.logit_l2_norm = static_cast<float>(std::sqrt(norm2));

        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return dl[a] > dl[b]; });
        for (int i = 0; i < k; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_promoted.push_back(LogitLensTokenProb{tid, decode_fn(tid), 0.0f, dl[tid]});
        }
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return dl[a] < dl[b]; });
        for (int i = 0; i < k; ++i) {
          const int tid = idx[static_cast<std::size_t>(i)];
          cs.top_suppressed.push_back(LogitLensTokenProb{tid, decode_fn(tid), 0.0f, dl[tid]});
        }
        res.concept_sensitivities.push_back(std::move(cs));
      }
    } else if (req.mode == JacobianMode::RSLensCompare) {
      res.has_rs_pack = rs_lens_.loaded();
      res.depth_band = RSLensPack::depth_band(src_blk, nb);
      if (rs_lens_.loaded()) {
        std::vector<float> r_vec(static_cast<std::size_t>(H));
        std::vector<float> s_vec(static_cast<std::size_t>(H));
        rs_lens_.apply_r(src_blk, h_src, r_vec, req.hub_strip, rs_lens_.final_rms());
        rs_lens_.apply_s(src_blk, h_src, s_vec, req.hub_strip, /*apply_metric=*/false);

        const auto r_logits =
            runtime_->project_residuals_to_logits(r_vec.data(), 1, /*apply_final_norm=*/true);
        const auto s_logits =
            runtime_->project_residuals_to_logits(s_vec.data(), 1, /*apply_final_norm=*/true);
        res.vocab_skew = RSLensPack::vocab_skew(r_logits);
        res.r_lens_top = topk_from_logits(r_logits, req.top_k, decode_fn);
        res.s_lens_top = topk_from_logits(s_logits, req.top_k, decode_fn);
      } else {
        const auto direct_logits =
            runtime_->project_residuals_to_logits(h_src.data(), 1, /*apply_final_norm=*/true);
        res.vocab_skew = RSLensPack::vocab_skew(direct_logits);
        res.r_lens_top = topk_from_logits(direct_logits, req.top_k, decode_fn);
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  const RSLensPack* rs_lens_pack() const override {
    return rs_lens_.loaded() ? &rs_lens_ : nullptr;
  }

  std::string decode_token_text(int32_t token_id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return tokenizer_ ? tokenizer_->decode_token(token_id, false) : std::string{};
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    const int H = manifest_.config.dim;
    if (count <= 0 || H <= 0 ||
        vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) {
      return {};
    }
    return runtime_->project_residuals_to_logits(vecs_f32.data(), count, /*apply_final_norm=*/true);
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    BusyGuard bg(busy_);
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const int nb = static_cast<int>(manifest_.config.blocks.size());
    const int H = manifest_.config.dim;
    const int V = manifest_.config.vocab_size;
    std::vector<int32_t> ids(req.token_ids.begin(), req.token_ids.end());
    const int T = static_cast<int>(ids.size());
    const int slot = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int src_blk = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, nb - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);

    std::vector<float> delta = req.delta_vec;
    float sc = req.scale;
    if (req.directional_ablate && src_blk >= 0 && static_cast<int>(delta.size()) == H) {
      auto base_bf16 =
          runtime_->extract_trajectory_bf16(ids, {src_blk}, lechaton::TapReadoutMode::Final);
      if (base_bf16.size() >= static_cast<std::size_t>(slot + 1) * H) {
        double dot = 0.0;
        for (int i = 0; i < H; ++i) {
          dot += static_cast<double>(bf16_bits_to_f32(base_bf16[static_cast<std::size_t>(slot) * H + i])) *
                 delta[static_cast<std::size_t>(i)];
        }
        sc = (dot > 0.0) ? static_cast<float>(-req.scale * dot) : 0.0f;
      }
    }

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, nb - 1);

    out.supported = true;
    out.hidden_dim = H;
    out.vocab_size = V;
    out.num_tokens = T;
    out.captured_layers = cap_layers;
    out.captured_residuals.resize(cap_layers.size() * static_cast<std::size_t>(T) * H, 0.0f);

    bool got_logits = false;
    for (std::size_t ci = 0; ci < cap_layers.size(); ++ci) {
      std::vector<float> h_cap;
      std::vector<float> lg_last;
      const bool want_last_here = req.return_logits && !got_logits && l_pos == T - 1 && cap_layers[ci] == nb - 1;
      runtime_->extract_perturbed_block(ids, src_blk, cap_layers[ci], slot, delta, sc, true,
                                        want_last_here, &h_cap, want_last_here ? &lg_last : nullptr);
      if (h_cap.size() >= static_cast<std::size_t>(T) * H) {
        std::copy_n(h_cap.data(), static_cast<std::size_t>(T) * H,
                    out.captured_residuals.data() + ci * static_cast<std::size_t>(T) * H);
      }
      if (want_last_here && static_cast<int>(lg_last.size()) >= V) {
        out.logits = std::move(lg_last);
        got_logits = true;
      }
    }
    if (req.return_logits && !got_logits) {
      std::vector<float> h_fin;
      std::vector<float> lg_last;
      runtime_->extract_perturbed_block(ids, src_blk, nb - 1, slot, delta, sc, true,
                                        l_pos == T - 1, &h_fin, l_pos == T - 1 ? &lg_last : nullptr);
      if (l_pos == T - 1 && static_cast<int>(lg_last.size()) >= V) {
        out.logits = std::move(lg_last);
      } else if (h_fin.size() >= static_cast<std::size_t>(l_pos + 1) * H) {
        out.logits = runtime_->project_residuals_to_logits(
            h_fin.data() + static_cast<std::size_t>(l_pos) * H, 1, /*apply_final_norm=*/true);
      }
    }
    return out;
  }

 private:
  struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
    ~BusyGuard() { flag.store(false, std::memory_order_relaxed); }
  };

  void try_peek_manifest() {
    if (cfg_.model_dir.empty() || !std::filesystem::exists(cfg_.model_dir)) return;
    try {
      manifest_ = lechaton::load_checkpoint_manifest(cfg_.model_dir.string());
      manifest_ready_ = true;
    } catch (...) {
    }
  }

  void ensure_loaded_locked() const {
    if (!runtime_ || !tokenizer_) {
      throw std::runtime_error("NemoChonkBackend: model is not loaded");
    }
    if (primary_device_ >= 0) cudaSetDevice(primary_device_);
  }

  void attach_tap_sink_locked() {
    if (!runtime_) return;
    if (!ext_tap_streamer_) {
      runtime_->set_external_tap_sink({});
      return;
    }
    TapStreamer* ts = ext_tap_streamer_;
    lechaton::ExternalTapSink sink;
    sink.has_listener = [ts]() -> bool {
      return ts && !ts->suppressed() &&
             (ts->subscriber_count() > 0 ||
              (!ts->socket_path().empty() && (::access(ts->socket_path().c_str(), F_OK) == 0)));
    };
    sink.emit_device = [ts](const void* taps_dev, cudaStream_t producer_stream,
                            lechaton::TapPhase phase, std::int32_t token_id, std::int32_t pos,
                            std::uint16_t spec_accepted, std::uint16_t spec_width,
                            std::uint32_t meta_packed) {
      if (!ts) return;
      ts->emit_device_bf16(taps_dev, producer_stream, static_cast<autobrane::TapPhase>(phase),
                           token_id, pos, spec_accepted, spec_width, meta_packed);
    };
    sink.emit_tokens = [ts](lechaton::TapPhase phase, std::int32_t pos,
                            std::span<const std::int32_t> tokens) {
      if (!ts) return;
      ts->emit_tokens(static_cast<autobrane::TapPhase>(phase), pos, tokens);
    };
    sink.emit_logits = [ts](lechaton::TapPhase phase, std::int32_t token_id, std::int32_t pos,
                            float entropy_nats, float top1_prob, float top2_margin,
                            float varentropy, float eff_temp, float selected_prob,
                            std::uint32_t flags) {
      if (!ts) return;
      TapLogitStats st;
      st.entropy_nats = entropy_nats;
      st.top1_prob = top1_prob;
      st.top2_margin = top2_margin;
      st.varentropy = varentropy;
      st.eff_temp = eff_temp;
      st.selected_prob = selected_prob;
      st.flags = flags;
      ts->emit_logits(static_cast<autobrane::TapPhase>(phase), token_id, pos, st);
    };
    sink.emit_idle = [ts](std::int32_t pos) {
      if (!ts) return;
      ts->emit_idle(pos);
    };
    runtime_->set_external_tap_sink(std::move(sink));
  }

  std::vector<lechaton::SteeringSpec> convert_sculpt_locks_locked(
      const std::vector<SculptLockSpec>& locks) const {
    const int nb = manifest_ready_ ? static_cast<int>(manifest_.config.blocks.size()) : 40;
    const int H = manifest_ready_ ? manifest_.config.dim : 3072;
    constexpr float kCalibratedGain = 0.14f;

    std::vector<lechaton::SteeringSpec> out;
    for (const auto& sp : locks) {
      if (static_cast<int>(sp.direction.size()) != H) continue;
      if (std::fabs(sp.strength) < 1e-4f) continue;

      const float signed_ui = sp.directional_ablate ? -std::fabs(sp.strength) : sp.strength;
      const float clamped_ui = std::clamp(signed_ui, -2.5f, 2.5f);

      lechaton::SteeringSpec ls;
      ls.slug = sp.id.empty() ? "sculpt" : sp.id;
      ls.label = sp.label.empty() ? ls.slug : sp.label;
      ls.strength = clamped_ui * kCalibratedGain;
      ls.layer_start = (sp.layer_start > 0 || sp.layer_end >= 0)
                           ? std::clamp(sp.layer_start, 0, nb - 1)
                           : std::min(16, nb - 1);
      ls.layer_end = (sp.layer_end < 0)
                         ? std::min(28, nb - 1)
                         : std::clamp(sp.layer_end, ls.layer_start, nb - 1);
      ls.stream_mask = 0x7u;
      ls.rms_distributed = true;
      ls.directional_ablate = sp.directional_ablate;
      ls.ablate_beta = sp.directional_ablate
                           ? std::clamp(std::fabs(clamped_ui) * 0.65f, 0.15f, 1.35f)
                           : 0.0f;
      ls.vector = normalize_unit_rms(sp.direction, H);
      out.push_back(std::move(ls));
    }
    return out;
  }

  std::vector<lechaton::SteeringSpec> combined_steering_locked() const {
    std::vector<lechaton::SteeringSpec> out = steering_specs_;
    out.insert(out.end(), sculpt_lock_specs_.begin(), sculpt_lock_specs_.end());
    return out;
  }

  void apply_combined_steering_locked() {
    if (!runtime_) return;
    runtime_->set_steering(combined_steering_locked());
  }

  lechaton::kernels::SamplingParams to_lechaton_sampling(const SamplingParams& s,
                                                         bool start_in_thinking) const {
    lechaton::kernels::SamplingParams out;
    out.temperature = s.temperature;
    out.top_p = s.top_p;
    out.min_p = (s.min_p > 0.0f) ? s.min_p : 0.005f;
    out.top_k = s.top_k;
    out.repeat_penalty = s.repetition_penalty;
    out.seed = s.seed.value_or(
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    out.think_open_id = tokenizer_->think_start_id();
    out.think_close_id = tokenizer_->think_end_id();
    out.start_in_thinking = start_in_thinking;
    return out;
  }

  void encode_prompt_locked(const Prompt& prompt,
                            std::vector<int32_t>& out_ids,
                            bool& out_start_in_thinking,
                            bool& out_used_chat_parser) const {
    out_ids.clear();
    out_start_in_thinking = false;
    out_used_chat_parser = false;

    if (!prompt.token_ids.empty()) {
      out_ids = prompt.token_ids;
      return;
    }

    if (!prompt.messages_json.empty()) {
      try {
        const auto jmsgs = json::parse(prompt.messages_json);
        if (jmsgs.is_array()) {
          std::vector<lechaton::text::ChatMessage> msgs;
          for (const auto& jm : jmsgs) {
            if (!jm.is_object()) continue;
            lechaton::text::ChatMessage cm;
            cm.role = jm.value("role", "user");
            cm.reasoning = jm.value("reasoning_content", "");
            if (cm.reasoning.empty()) cm.reasoning = jm.value("reasoning", "");
            cm.name = jm.value("name", "");
            cm.tool_call_id = jm.value("tool_call_id", "");

            if (jm.contains("content")) {
              const auto& c = jm["content"];
              if (c.is_string()) {
                cm.content = c.get<std::string>();
              } else if (c.is_array()) {
                for (const auto& part : c) {
                  if (!part.is_object()) continue;
                  const std::string ptype = part.value("type", "");
                  if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                    cm.content += part.value("text", "");
                  }
                }
              }
            }

            if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
              for (const auto& jtc : jm["tool_calls"]) {
                if (!jtc.is_object()) continue;
                lechaton::text::ToolCall tc;
                tc.id = jtc.value("id", "");
                const auto& fn = jtc.contains("function") ? jtc["function"] : jtc;
                tc.name = fn.value("name", "");
                if (fn.contains("arguments")) {
                  tc.arguments_json = fn["arguments"].is_string()
                                          ? fn["arguments"].get<std::string>()
                                          : fn["arguments"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                }
                cm.tool_calls.push_back(std::move(tc));
              }
            }
            msgs.push_back(std::move(cm));
          }

          lechaton::text::ChatFormatOptions fopts;
          if (prompt.reasoning_effort.has_value()) {
            fopts.reasoning_effort = *prompt.reasoning_effort;
          } else if (prompt.enable_thinking.has_value() && !(*prompt.enable_thinking)) {
            fopts.reasoning_effort = "low";
          } else {
            fopts.reasoning_effort = cfg_.auto_think ? "high" : "low";
          }
          fopts.tools_json = prompt.tools_json;
          fopts.add_generation_prompt = true;

          out_ids = lechaton::text::format_mistral_v15_chat(*tokenizer_, msgs, fopts);
          if (prompt.enable_thinking.has_value()) {
            if (*prompt.enable_thinking) {
              out_ids.push_back(tokenizer_->think_start_id());
              out_start_in_thinking = true;
            } else {
              out_ids.push_back(tokenizer_->think_start_id());
              out_ids.push_back(tokenizer_->think_end_id());
              out_start_in_thinking = false;
            }
          }
          out_used_chat_parser = true;
          return;
        }
      } catch (...) {
      }
    }

    if (!prompt.raw_text.empty()) {
      out_ids = tokenizer_->encode(prompt.raw_text, /*add_bos=*/true, /*add_eos=*/false,
                                   /*allow_special=*/true);
    }
  }

  ProfileConfig cfg_;
  mutable std::mutex mu_;
  std::atomic<bool> busy_{false};
  std::string state_ = "unloaded";
  std::string last_error_;

  bool manifest_ready_ = false;
  lechaton::CheckpointManifest manifest_;
  std::unique_ptr<lechaton::text::TekkenTokenizer> tokenizer_;
  std::unique_ptr<lechaton::NemoChonkRuntime> runtime_;
  RSLensPack rs_lens_;

  int primary_device_ = -1;
  int sidecar_device_ = -1;
  std::size_t primary_vram_used_bytes_ = 0;
  std::size_t sidecar_vram_used_bytes_ = 0;
  std::size_t host_ram_used_bytes_ = 0;
  double last_prefill_tps_ = 0.0;
  double last_decode_tps_ = 0.0;
  double last_spec_accept_rate_ = 0.0;
  float last_effective_temp_ = 0.0f;

  TapStreamer* ext_tap_streamer_ = nullptr;
  std::vector<lechaton::SteeringSpec> steering_specs_;
  std::vector<lechaton::SteeringSpec> sculpt_lock_specs_;
  LexotomySpec lexotomy_spec_;

  std::vector<int32_t> last_run_prompt_ids_;
  std::vector<int32_t> last_run_gen_ids_;
  lechaton::kernels::SamplingParams last_run_sampling_{};
  bool last_run_start_think_ = false;
  bool last_run_used_chat_parser_ = false;
};

}  // namespace

std::unique_ptr<ModelBackend> create_nemochonk_backend(const ProfileConfig& cfg) {
  return std::make_unique<NemoChonkBackend>(cfg);
}

}  // namespace autobrane
