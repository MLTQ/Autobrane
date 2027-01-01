#include "choir_backend.h"

#include "autobrane/decision_api.h"
#include "choir_engine.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace autobrane {
namespace {

using json = nlohmann::json;

double vec_rms(const float* v, int dim) {
  if (!v || dim <= 0) return 1.0;
  double s = 0.0;
  for (int i = 0; i < dim; ++i) s += double(v[i]) * double(v[i]);
  return std::sqrt(s / double(dim) + 1e-12);
}

bool is_strand_model(const choir::ModelConfig& cfg) {
  return cfg.strandK > 0 && cfg.numLayers >= 4;
}

int strand_trunk_layer(const choir::ModelConfig& cfg) {
  if (cfg.torusArch == "toroid_v2_muses") {
    return std::clamp(cfg.torusStart - 1, 0, std::max(0, cfg.numLayers - 1));
  }
  if (cfg.strandBandStart > 0) {
    return std::clamp(cfg.strandBandStart - 1, 0, std::max(0, cfg.numLayers - 1));
  }
  return 0;
}

int strand_premerge_layer(const choir::ModelConfig& cfg) {
  if (cfg.torusArch == "toroid_v2_muses") {
    return std::clamp(cfg.torusEnd - 1, 0, std::max(0, cfg.numLayers - 1));
  }
  const int merge_l = (cfg.strandMergeLayer > 0) ? cfg.strandMergeLayer
                                                 : std::max(1, (3 * cfg.numLayers) / 4);
  return std::clamp(merge_l - 1, 0, std::max(0, cfg.numLayers - 1));
}

std::vector<int> strand_phys_layers(const choir::ModelConfig& cfg) {
  std::vector<int> out;
  const int l_trunk = strand_trunk_layer(cfg);
  const int l_strand = strand_premerge_layer(cfg);
  const int l_mix = std::max(0, cfg.numLayers - 1);
  for (int l : {l_trunk, l_strand, l_mix}) {
    if (std::find(out.begin(), out.end(), l) == out.end()) out.push_back(l);
  }
  return out;
}

std::vector<int> compute_default_tap_layers(int num_layers, const choir::ModelConfig& cfg) {
  if (num_layers <= 0) return {0, 2, 5, 8, 9};
  if (is_strand_model(cfg)) {
    // Generalized strand layout: [Trunk (0), Strand_0..Strand_{K-1} (1..K), Mix (K+1)]
    // Works for Choir-1.15B (9 Muses), Kotodama-Strands (5 Strands), and any K-strand model.
    const int n_taps = cfg.strandK + 2;
    std::vector<int> out;
    out.reserve(size_t(n_taps));
    for (int i = 0; i < n_taps; ++i) out.push_back(i);
    return out;
  }
  if (cfg.torusArch == "toroid_v2_native" || cfg.torusArch == "toroid_v2_muses") {
    std::vector<int> out;
    int pre = std::clamp(cfg.torusStart - 1, 0, num_layers - 1);
    int mid1 = std::clamp(cfg.torusStart + (cfg.torusEnd - cfg.torusStart) / 3, 0, num_layers - 1);
    int mid2 = std::clamp(cfg.torusStart + (2 * (cfg.torusEnd - cfg.torusStart)) / 3, 0, num_layers - 1);
    int coreEnd = std::clamp(cfg.torusEnd - 1, 0, num_layers - 1);
    int fin = num_layers - 1;
    for (int l : {pre, mid1, mid2, coreEnd, fin}) {
      if (std::find(out.begin(), out.end(), l) == out.end()) out.push_back(l);
    }
    return out;
  }
  // Standard non-strand 4-depth taps
  std::vector<int> cand = {
      std::clamp(num_layers / 4, 0, num_layers - 1),
      std::clamp(num_layers / 2, 0, num_layers - 1),
      std::clamp((3 * num_layers) / 4, 0, num_layers - 1),
      num_layers - 1,
  };
  std::vector<int> out;
  for (int l : cand) {
    if (std::find(out.begin(), out.end(), l) == out.end()) out.push_back(l);
  }
  return out;
}

std::vector<std::string> compute_tap_labels(const std::vector<int>& layers,
                                            const choir::ModelConfig* cfg = nullptr,
                                            const std::vector<std::string>* aliases = nullptr) {
  if (cfg && is_strand_model(*cfg) && int(layers.size()) == cfg->strandK + 2) {
    std::vector<std::string> labels;
    labels.reserve(size_t(cfg->strandK + 2));
    labels.push_back("Trunk");
    for (int k = 0; k < cfg->strandK; ++k) {
      if (aliases && k < int(aliases->size()) && !(*aliases)[size_t(k)].empty()) {
        labels.push_back((*aliases)[size_t(k)]);
      } else {
        labels.push_back("Strand " + std::to_string(k));
      }
    }
    labels.push_back("Mix");
    return labels;
  }
  std::vector<std::string> labels;
  labels.reserve(layers.size());
  for (int l : layers) labels.push_back("L" + std::to_string(l));
  return labels;
}

// Collapse [B_at_layer, S, D] -> [S, D], weighting by live MuseMerge weights when available
// instead of smearing distinct Strands with a flat 1/K average.
std::vector<float> pool_strands_to_single(const std::vector<float>& cap, int S, int D,
                                          const std::vector<float>* merge_w = nullptr) {
  const size_t row_elems = size_t(S) * size_t(D);
  if (row_elems == 0 || cap.size() < row_elems) return {};
  if (cap.size() == row_elems) return cap;
  const int B = int(cap.size() / row_elems);
  std::vector<float> out(row_elems, 0.0f);
  const bool use_w = (merge_w != nullptr && merge_w->size() == size_t(S) * size_t(B));
  if (use_w) {
    for (int t = 0; t < S; ++t) {
      float* dst = out.data() + size_t(t) * D;
      for (int b = 0; b < B; ++b) {
        const float w = (*merge_w)[size_t(t) * B + b];
        if (w <= 0.0f) continue;
        const float* src = cap.data() + (size_t(b) * S + t) * D;
        for (int d = 0; d < D; ++d) dst[d] += src[d] * w;
      }
    }
    return out;
  }
  const float invB = 1.0f / float(std::max(1, B));
  for (int b = 0; b < B; ++b) {
    const float* src = cap.data() + size_t(b) * row_elems;
    for (size_t i = 0; i < row_elems; ++i) out[i] += src[i] * invB;
  }
  return out;
}

// Extract K + 2 distinct sheets for any strand model (Choir Muses, Kotodama Strands, or any K-strand):
//   sheets[0]      = Base Trunk pre-split residual ([S, D])
//   sheets[1..K]   = Each individual strand k's own un-averaged pre-merge residual ([S, D])
//   sheets[K + 1]  = Combined Mix post-merge final residual ([S, D])
std::vector<std::vector<float>> extract_strand_sheets(const choir::ForwardOutput& out,
                                                      const choir::ModelConfig& cfg,
                                                      int S, int D) {
  const int K = std::max(1, cfg.strandK);
  const int l_trunk = strand_trunk_layer(cfg);
  const int l_strand = strand_premerge_layer(cfg);
  const int l_mix = std::max(0, cfg.numLayers - 1);
  const size_t row_elems = size_t(S) * size_t(D);
  std::vector<std::vector<float>> sheets(size_t(K + 2));

  // Sheet 0: Shared base Trunk (pre-split stem; strand 0 is identical across all K copies)
  auto it_tr = out.captured.find(l_trunk);
  if (it_tr != out.captured.end() && it_tr->second.size() >= row_elems) {
    sheets[0].assign(it_tr->second.data(), it_tr->second.data() + row_elems);
  } else {
    sheets[0].assign(row_elems, 0.0f);
  }

  // Sheets 1..K: Each strand's un-averaged pre-merge residual
  auto it_st = out.captured.find(l_strand);
  if (it_st != out.captured.end() && it_st->second.size() >= size_t(K) * row_elems) {
    for (int k = 0; k < K; ++k) {
      const float* src = it_st->second.data() + size_t(k) * row_elems;
      sheets[size_t(1 + k)].assign(src, src + row_elems);
    }
  } else {
    for (int k = 0; k < K; ++k) sheets[size_t(1 + k)].assign(row_elems, 0.0f);
  }

  // Sheet K + 1: Combined Mix post-merge final residual
  auto it_mx = out.captured.find(l_mix);
  if (it_mx != out.captured.end()) {
    sheets[size_t(K + 1)] = pool_strands_to_single(it_mx->second, S, D, &out.mergeW);
  }
  if (sheets[size_t(K + 1)].size() != row_elems) {
    sheets[size_t(K + 1)].assign(row_elems, 0.0f);
  }
  return sheets;
}

std::vector<LogitLensTokenProb> topk_from_logits(
    std::span<const float> logits, int top_k, bool lowest,
    const std::function<std::string(int32_t)>& decode_fn) {
  const int V = int(logits.size());
  if (V == 0 || top_k <= 0) return {};
  const int k = std::min(top_k, V);
  const auto probs = softmax_f32(logits);
  std::vector<int32_t> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  if (lowest) {
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] < logits[b]; });
  } else {
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
  }
  std::vector<LogitLensTokenProb> out;
  out.reserve(k);
  for (int i = 0; i < k; ++i) {
    const int32_t id = idx[i];
    out.push_back({id, decode_fn(id), probs[id], logits[id]});
  }
  return out;
}

std::string render_chatml_from_messages_json(const std::string& messages_json) {
  try {
    const auto msgs = json::parse(messages_json);
    if (!msgs.is_array() || msgs.empty()) return {};
    std::string out;
    for (const auto& m : msgs) {
      if (!m.is_object()) continue;
      const std::string role = m.value("role", std::string("user"));
      std::string content;
      if (m.contains("content") && m["content"].is_string()) {
        content = m["content"].get<std::string>();
      } else if (m.contains("content") && m["content"].is_array()) {
        for (const auto& part : m["content"]) {
          if (part.is_object() && part.value("type", std::string()) == "text") {
            content += part.value("text", std::string());
          }
        }
      }
      out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
  } catch (...) {
    return {};
  }
}

class ChoirBackend final : public ModelBackend, public ChoirExtension, public LoopExtension {
 public:
  explicit ChoirBackend(ProfileConfig cfg) : cfg_(std::move(cfg)) {
    info_.id = cfg_.id.empty() ? "choir" : cfg_.id;
    info_.family = cfg_.family.empty() ? "choir" : cfg_.family;
    info_.display_name = cfg_.display_name.empty() ? "Choir Toroid" : cfg_.display_name;
    info_.model_id = cfg_.model_id.empty() ? "choir-toroid-520m" : cfg_.model_id;
    info_.theme_hex = "#C084FC";
    info_.num_layers = 10;
    info_.hidden_dim = 2048;
    info_.vocab_size = 49152;
    info_.max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 4096;
    info_.default_tap_layers = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    info_.tap_labels = {"Trunk", "Calliope", "Clio", "Urania", "Polyhymnia", "Erato",
                        "Thalia", "Melpomene", "Euterpe", "Terpsichore", "Mix"};
    info_.caps = kCapText | kCapSteering | kCapAblation | kCapSelfIE | kCapLexotomy |
                 kCapLogitLens | kCapJacobianLens | kCapLoopDepth | kCapMultiSelfStrands;
  }

  ~ChoirBackend() override { unload(); }

  // ── Lifecycle ───────────────────────────────────────────────────────────────────────────────

  ModelInfo info() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return info_;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport r;
    const auto* gpu = hw.primary();
    r.primary_vram_available_bytes = gpu ? gpu->free_vram_bytes : 0;
    r.host_ram_available_bytes = hw.host_ram_avail_bytes;

    std::size_t weight_bytes = 0;
    std::error_code ec;
    const auto st_path = cfg.model_dir / "model.safetensors";
    const auto ov_path = cfg.model_dir / "overlay.safetensors";
    if (std::filesystem::exists(st_path, ec)) {
      weight_bytes += std::size_t(std::filesystem::file_size(st_path, ec));
    }
    if (std::filesystem::exists(ov_path, ec)) {
      weight_bytes += std::size_t(std::filesystem::file_size(ov_path, ec));
      if (weight_bytes < (512ULL << 20)) {
        // Lean overlay references a ~1 GiB base checkpoint
        weight_bytes += (1100ULL << 20);
      }
    }
    if (weight_bytes == 0) {
      weight_bytes = 1200ULL << 20;  // ~1.2 GiB default estimate for Choir 520M BF16
    }

    const int max_ctx = cfg.max_ctx > 0 ? cfg.max_ctx : 4096;
    // Estimate KV cache + scratch + cuBLAS workspace (~256..512 MiB)
    const std::size_t kv_and_scratch = (256ULL << 20) + std::size_t(max_ctx) * 65536ULL;
    r.primary_vram_required_bytes = weight_bytes + kv_and_scratch;
    r.host_ram_required_bytes = 256ULL << 20;
    r.fits = (!gpu) || (r.primary_vram_required_bytes <= r.primary_vram_available_bytes + (256ULL << 20));
    r.summary = "Choir Toroid BF16 CUDA: ~" +
                std::to_string(r.primary_vram_required_bytes / (1024 * 1024)) + " MiB primary VRAM";
    if (!r.fits) {
      r.warnings.push_back("Estimated VRAM exceeds currently free primary GPU VRAM.");
    }
    return r;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw, ProgressCb progress) override {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    primary_device_ = hw.primary_device;
    last_error_.clear();

    if (progress) progress(0.05, "Initializing Choir CUDA engine");

    // Derive repoRoot + extra search roots from cfg_.model_dir cleanly (zero hardcoded GPU names)
    std::vector<std::string> extra_roots;
    std::string repo_root;
    if (!cfg_.model_dir.empty()) {
      extra_roots.push_back(cfg_.model_dir.string());
      if (cfg_.model_dir.has_parent_path()) {
        const auto parent = cfg_.model_dir.parent_path();
        extra_roots.push_back(parent.string());
        if (parent.filename() == "checkpoints" && parent.has_parent_path()) {
          repo_root = parent.parent_path().string();
          extra_roots.push_back(repo_root);
        } else {
          repo_root = parent.string();
        }
      }
    }
    const char* home = std::getenv("HOME");
    if (home) {
      const std::filesystem::path home_p(home);
      extra_roots.push_back((home_p / ".local/share/autobrane/models/choir").string());
      extra_roots.push_back((home_p / "Code/Choir").string());
      if (repo_root.empty()) repo_root = (home_p / "Code/Choir").string();
    }

    engine_.setLogCallback([](const std::string& msg) { spdlog::info("[choir] {}", msg); });
    engine_.setExtraSearchRoots(extra_roots);

    std::string err;
    if (!engine_.init(repo_root, primary_device_, &err)) {
      last_error_ = err;
      throw std::runtime_error("ChoirEngine::init failed: " + err);
    }

    if (progress) progress(0.30, "Loading Choir checkpoint weights to GPU");

    // Determine initial checkpoint target (prefer cfg_.model_dir if valid, else "main")
    std::string target = cfg_.model_dir.string();
    std::error_code ec;
    const bool dir_has_weights =
        !target.empty() &&
        (std::filesystem::exists(cfg_.model_dir / "model.safetensors", ec) ||
         std::filesystem::exists(cfg_.model_dir / "overlay.safetensors", ec));
    if (!dir_has_weights) {
      target = "main";
    }

    if (!engine_.loadModel(target, &err, [&](const std::string& stage) {
          if (progress) progress(0.65, stage);
        })) {
      engine_.shutdown();
      last_error_ = err;
      throw std::runtime_error("ChoirEngine::loadModel failed: " + err);
    }

    refresh_info_locked();
    sync_external_steers_locked();
    engine_.setLexotomy(lexotomy_.token_ids, lexotomy_.biases);

    // Optional zero-VRAM R/S-Lens pack
    rs_pack_.unload();
    std::filesystem::path rs_path = cfg_.rs_lens_path;
    if (rs_path.empty() && !engine_.currentModelPath().empty()) {
      const auto cand = std::filesystem::path(engine_.currentModelPath()) / "rs_lens.safetensors";
      if (std::filesystem::exists(cand, ec)) rs_path = cand;
    }
    if (!rs_path.empty() && std::filesystem::exists(rs_path, ec)) {
      try {
        rs_pack_.load(rs_path, info_.num_layers, info_.hidden_dim);
        info_.caps |= kCapRSLensPack;
      } catch (const std::exception& ex) {
        spdlog::warn("[choir] Failed to load rs_lens.safetensors: {}", ex.what());
      }
    }

    if (tap_streamer_) {
      tap_streamer_->reconfigure(info_.hidden_dim, int32_t(info_.default_tap_layers.size()));
    }

    if (progress) progress(1.0, "Choir ready");
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    rs_pack_.unload();
    engine_.shutdown();
    last_prompt_ids_.clear();
    last_gen_ids_.clear();
  }

  bool is_loaded() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return engine_.isLoaded();
  }

  TelemetrySnapshot telemetry() const override {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot snap;
    snap.loaded = engine_.isLoaded();
    snap.state = snap.loaded ? "loaded" : "unloaded";
    snap.kv_used_tokens = engine_.kvUsedTokens();
    snap.kv_max_tokens = info_.max_ctx;
    snap.last_prefill_tps = last_prefill_tps_;
    snap.last_decode_tps = last_decode_tps_;
    snap.active_steering_count = int(steering_specs_.size());
    snap.active_sculpt_lock_count = int(sculpt_locks_.size());
    snap.active_loop_passes = snap.loaded ? engine_.activeLoopPasses() : 0;
    snap.effective_temp = last_temp_;
    snap.last_error = last_error_;

    if (snap.loaded && primary_device_ >= 0) {
      int prev_dev = 0;
      cudaGetDevice(&prev_dev);
      if (cudaSetDevice(primary_device_) == cudaSuccess) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
          snap.primary_vram_used_bytes = total_b - free_b;
        }
      }
      cudaSetDevice(prev_dev);
    }
    return snap;
  }

  // ── Generation & Calibrated Evaluation ──────────────────────────────────────────────────────

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens, std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int D = mcfg.hiddenSize;

    std::vector<int32_t> prompt_ids = tokenize_prompt_locked(prompt);
    if (prompt_ids.empty()) prompt_ids.push_back(tok.bosId());

    const int max_ctx = info_.max_ctx > 0 ? info_.max_ctx : mcfg.maxPos;
    if (int(prompt_ids.size()) >= max_ctx) {
      prompt_ids.erase(prompt_ids.begin(),
                       prompt_ids.begin() + (int(prompt_ids.size()) - max_ctx + 1));
    }

    const bool want_taps = (tap_streamer_ != nullptr && params.stream_taps && !tap_streamer_->suppressed());
    const bool use_strand_sheets = want_taps && is_strand_model(mcfg);
    const std::vector<int> tap_layers = want_taps ? info_.default_tap_layers : std::vector<int>{};
    const std::vector<int> phys_tap_layers =
        use_strand_sheets ? strand_phys_layers(mcfg) : tap_layers;

    engine_.clearKvCache();
    std::vector<int32_t> pre_ids;
    pre_ids.reserve(size_t(B_in) * prompt_ids.size());
    for (int r = 0; r < B_in; ++r) {
      pre_ids.insert(pre_ids.end(), prompt_ids.begin(), prompt_ids.end());
    }

    auto t_pre0 = std::chrono::steady_clock::now();
    choir::ForwardOptions pre_opts;
    pre_opts.useStrands = fronted;
    pre_opts.mergeMid = fronted;
    pre_opts.useKvCache = true;
    pre_opts.posOffset = 0;
    pre_opts.promptLen = int(prompt_ids.size());
    pre_opts.captureLayers = phys_tap_layers;
    pre_opts.recordMass = fronted && (params.max_new_tokens <= 1);

    choir::ForwardOutput out;
    std::string err;
    if (!engine_.forward(pre_ids, B_in, int(prompt_ids.size()), {}, {}, pre_opts, out, &err)) {
      last_error_ = err;
      throw std::runtime_error("Choir prefill forward failed: " + err);
    }
    auto t_pre1 = std::chrono::steady_clock::now();

    if (want_taps) {
      tap_streamer_->emit_tokens(TapPhase::Prefill, 0, prompt_ids);
      emit_captured_taps_locked(out, tap_layers, use_strand_sheets, int(prompt_ids.size()), D,
                                TapPhase::Prefill, prompt_ids, 0, params.sampling.temperature);
    }

    GenerateStats stats;
    stats.prompt_tokens = int(prompt_ids.size());
    stats.prefill_seconds = std::chrono::duration<double>(t_pre1 - t_pre0).count();
    stats.finish_reason = "length";

    const int max_new = std::max(0, std::min(params.max_new_tokens, max_ctx - int(prompt_ids.size())));
    uint64_t rng = params.sampling.seed.value_or(
        uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (rng == 0) rng = 42;
    last_temp_ = params.sampling.temperature;

    const bool stop_on_im_end = !prompt.messages_json.empty() ||
                                prompt.raw_text.find("<|im_start|>") != std::string::npos;

    auto is_stop_id = [&](int32_t tid) {
      if (tid == tok.eosId()) return true;
      if (stop_on_im_end && tid == tok.imEndId()) return true;
      return std::find(params.stop_ids.begin(), params.stop_ids.end(), tid) != params.stop_ids.end();
    };

    std::vector<int32_t> generated;
    generated.reserve(size_t(max_new));
    int pos = int(prompt_ids.size());

    auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new; ++step) {
      if (cancel.load(std::memory_order_relaxed)) {
        stats.finish_reason = "cancelled";
        break;
      }

      const auto sr = engine_.sampleNextToken(
          out.logitsLast.data(), mcfg.vocabSize, params.sampling.temperature, params.sampling.top_k,
          params.sampling.top_p, params.sampling.min_p, params.sampling.repetition_penalty,
          generated, rng);

      if (is_stop_id(sr.tokenId)) {
        stats.finish_reason = "stop";
        break;
      }

      const std::string piece = tok.decodeOne(sr.tokenId);
      generated.push_back(sr.tokenId);
      stats.full_text += piece;
      stats.generated_tokens++;

      // Check string stops
      bool hit_stop_str = false;
      for (const auto& s : params.stop_strings) {
        if (!s.empty() && stats.full_text.size() >= s.size() &&
            stats.full_text.compare(stats.full_text.size() - s.size(), s.size(), s) == 0) {
          stats.full_text.resize(stats.full_text.size() - s.size());
          hit_stop_str = true;
          break;
        }
      }

      if (!hit_stop_str && on_tokens) {
        TokenDelta td;
        td.token_id = sr.tokenId;
        td.text = piece;
        td.logprob = (sr.topProb > 1e-12f) ? std::log(sr.topProb) : -20.0f;
        td.has_logprob = true;
        if (!on_tokens(td)) {
          stats.finish_reason = "stop";
          break;
        }
      }
      if (hit_stop_str) {
        stats.finish_reason = "stop";
        break;
      }

      if (step + 1 >= max_new && !want_taps) break;

      const TapLogitStats lstats =
          want_taps ? compute_logit_stats_host(out.logitsLast.data(), mcfg.vocabSize, sr.tokenId,
                                               params.sampling.temperature, false)
                    : TapLogitStats{};

      std::vector<int32_t> step_ids(B_in, sr.tokenId);
      choir::ForwardOptions step_opts;
      step_opts.useStrands = fronted;
      step_opts.mergeMid = fronted;
      step_opts.useKvCache = true;
      step_opts.posOffset = pos;
      step_opts.promptLen = int(prompt_ids.size());
      step_opts.captureLayers = phys_tap_layers;
      step_opts.recordMass = fronted && (step + 2 >= max_new);

      if (!engine_.forward(step_ids, B_in, 1, {}, {}, step_opts, out, &err)) {
        last_error_ = err;
        break;
      }
      if (want_taps) {
        const int32_t tid_arr[1] = {sr.tokenId};
        tap_streamer_->emit_tokens(TapPhase::Decode, pos, tid_arr);
        emit_captured_taps_locked(out, tap_layers, use_strand_sheets, 1, D, TapPhase::Decode,
                                  {sr.tokenId}, pos, params.sampling.temperature, &lstats);
      }
      pos++;
      if (step + 1 >= max_new) break;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_seconds = std::chrono::duration<double>(t_dec1 - t_dec0).count();

    if (want_taps) {
      tap_streamer_->emit_idle(pos);
    }

    last_prefill_tps_ = stats.prefill_tps();
    last_decode_tps_ = stats.decode_tps();
    last_prompt_ids_ = std::move(prompt_ids);
    last_gen_ids_ = std::move(generated);
    return stats;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int V = mcfg.vocabSize;

    std::vector<int32_t> prompt_ids = tokenize_prompt_locked(req.prompt);
    if (prompt_ids.empty()) prompt_ids.push_back(tok.bosId());

    auto compute_log_softmax = [&](const std::vector<float>& logits, int32_t tid) -> double {
      if (tid < 0 || tid >= V) return -1e9;
      float mx = *std::max_element(logits.begin(), logits.begin() + V);
      double sum_e = 0.0;
      for (int i = 0; i < V; ++i) sum_e += std::exp(double(logits[i] - mx));
      return double(logits[tid] - mx) - std::log(std::max(1e-30, sum_e));
    };

    // Single prefill pass for prompt
    engine_.clearKvCache();
    std::vector<int32_t> pre_ids;
    pre_ids.reserve(size_t(B_in) * prompt_ids.size());
    for (int r = 0; r < B_in; ++r) pre_ids.insert(pre_ids.end(), prompt_ids.begin(), prompt_ids.end());

    choir::ForwardOptions fo;
    fo.useStrands = fronted;
    fo.mergeMid = fronted;
    fo.useKvCache = false;
    choir::ForwardOutput base_out;
    std::string err;
    if (!engine_.forward(pre_ids, B_in, int(prompt_ids.size()), {}, {}, fo, base_out, &err)) {
      throw std::runtime_error("Choir eval_decisions forward failed: " + err);
    }

    DecisionResult res;
    res.logprobs.resize(req.choices.size(), -1e9);

    for (size_t c = 0; c < req.choices.size(); ++c) {
      std::vector<int32_t> c_ids = req.choices[c].token_ids;
      if (c_ids.empty() && !req.choices[c].label.empty()) {
        c_ids = tok.encode(req.choices[c].label);
      }
      if (c_ids.empty()) continue;

      double lp = compute_log_softmax(base_out.logitsLast, c_ids[0]);
      if (c_ids.size() > 1) {
        std::vector<int32_t> full_seq = prompt_ids;
        full_seq.insert(full_seq.end(), c_ids.begin(), c_ids.end());
        std::vector<int32_t> batch_ids;
        batch_ids.reserve(size_t(B_in) * full_seq.size());
        for (int r = 0; r < B_in; ++r) batch_ids.insert(batch_ids.end(), full_seq.begin(), full_seq.end());

        choir::ForwardOutput full_out;
        if (engine_.forward(batch_ids, B_in, int(full_seq.size()), {}, {}, fo, full_out, &err)) {
          const int D = mcfg.hiddenSize;
          const int start_pos = int(prompt_ids.size());
          const int extra = int(c_ids.size()) - 1;
          std::vector<float> rows(size_t(extra) * D);
          for (int j = 0; j < extra; ++j) {
            const int pos = start_pos + j;
            std::memcpy(rows.data() + size_t(j) * D,
                        full_out.hiddenLast.data() + size_t(pos) * D, size_t(D) * sizeof(float));
          }
          std::vector<float> lg_all;
          if (engine_.projectHiddenToLogits(rows.data(), extra, /*applyFinalNorm=*/false, lg_all, &err)) {
            for (int j = 0; j < extra; ++j) {
              std::vector<float> row_lg(lg_all.begin() + size_t(j) * V,
                                        lg_all.begin() + size_t(j + 1) * V);
              lp += compute_log_softmax(row_lg, c_ids[size_t(j + 1)]);
            }
          }
        }
      }
      res.logprobs[c] = lp;
    }

    // Softmax across choices
    if (!res.logprobs.empty()) {
      double mx = *std::max_element(res.logprobs.begin(), res.logprobs.end());
      double sum_e = 0.0;
      res.probs.resize(res.logprobs.size(), 0.0);
      for (size_t i = 0; i < res.logprobs.size(); ++i) {
        res.probs[i] = std::exp(res.logprobs[i] - mx);
        sum_e += res.probs[i];
      }
      double best_p = -1.0;
      double ent = 0.0;
      for (size_t i = 0; i < res.probs.size(); ++i) {
        res.probs[i] /= std::max(1e-30, sum_e);
        if (res.probs[i] > best_p) {
          best_p = res.probs[i];
          res.best_index = int(i);
        }
        if (res.probs[i] > 1e-12) ent -= res.probs[i] * std::log(res.probs[i]);
      }
      if (req.return_entropy) res.entropy = ent;
    }
    return res;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    return engine_.tokenizer().encode(text);
  }

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int V = mcfg.vocabSize;

    std::string prefix_text;
    if (!req.null_mode && !req.messages_json.empty()) {
      prefix_text = render_chatml_from_messages_json(req.messages_json);
      const std::string asst_hdr = "<|im_start|>assistant\n";
      if (prefix_text.size() >= asst_hdr.size() &&
          prefix_text.compare(prefix_text.size() - asst_hdr.size(), asst_hdr.size(), asst_hdr) == 0) {
        prefix_text.resize(prefix_text.size() - asst_hdr.size());
      }
      prefix_text += "<|im_start|>user\n";
    } else {
      if (!req.system_prompt.empty()) {
        prefix_text += "<|im_start|>system\n" + req.system_prompt + "<|im_end|>\n";
      }
      prefix_text += "<|im_start|>user\nContext:\n" +
                     (req.null_mode ? std::string(decision_api::kNullContextPlaceholder) : req.input_text) +
                     "\n\n";
    }
    std::vector<int32_t> prefix_ids = tok.encodeWithSpecials(prefix_text);
    if (prefix_ids.empty()) prefix_ids.push_back(tok.bosId());

    DecisionBatchRes out;
    out.prefix_tokens = static_cast<int>(prefix_ids.size());
    out.questions.reserve(req.questions.size());

    const auto t0 = std::chrono::steady_clock::now();
    choir::ForwardOptions fo;
    fo.useStrands = fronted;
    fo.mergeMid = fronted;
    fo.useKvCache = false;

    for (const auto& q : req.questions) {
      if (cancel.load(std::memory_order_acquire)) {
        out.cancelled = true;
        return out;
      }
      std::vector<int32_t> suf_ids = tok.encode(q.suffix_text);
      const auto tail = tok.encodeWithSpecials("<|im_end|>\n<|im_start|>assistant\n");
      suf_ids.insert(suf_ids.end(), tail.begin(), tail.end());
      if (!req.answer_prefix.empty()) {
        const auto ap = tok.encode(req.answer_prefix);
        suf_ids.insert(suf_ids.end(), ap.begin(), ap.end());
      }

      std::vector<int32_t> full_ids = prefix_ids;
      full_ids.insert(full_ids.end(), suf_ids.begin(), suf_ids.end());
      if (static_cast<int>(full_ids.size()) > mcfg.maxPos) {
        full_ids.resize(static_cast<std::size_t>(mcfg.maxPos));
      }

      std::vector<int32_t> batch_ids;
      batch_ids.reserve(static_cast<std::size_t>(B_in) * full_ids.size());
      for (int r = 0; r < B_in; ++r) {
        batch_ids.insert(batch_ids.end(), full_ids.begin(), full_ids.end());
      }

      engine_.clearKvCache();
      choir::ForwardOutput fout;
      std::string err;
      if (!engine_.forward(batch_ids, B_in, static_cast<int>(full_ids.size()), {}, {}, fo, fout, &err)) {
        throw std::runtime_error("Choir score_decision_batch failed: " + err);
      }

      const auto raw = decision_api::summarize_vocab_logits(fout.logitsLast.data(), V, q.option_token_ids);
      DecisionBatchItemResult item;
      item.option_logits = raw.option_logits;
      item.full_logsumexp = raw.full_logsumexp;
      item.suffix_tokens = static_cast<int>(suf_ids.size());
      out.questions.push_back(std::move(item));
    }
    out.questions_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    if (tokens.size() < 2) return 0.0;

    const auto& mcfg = engine_.config();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int S = int(tokens.size());
    const int D = mcfg.hiddenSize;
    const int V = mcfg.vocabSize;

    std::vector<int32_t> ids;
    ids.reserve(size_t(B_in) * S);
    for (int r = 0; r < B_in; ++r) ids.insert(ids.end(), tokens.begin(), tokens.end());

    engine_.clearKvCache();
    choir::ForwardOptions fo;
    fo.useStrands = fronted;
    fo.mergeMid = fronted;
    fo.useKvCache = false;
    choir::ForwardOutput out;
    std::string err;
    if (!engine_.forward(ids, B_in, S, {}, {}, fo, out, &err)) {
      throw std::runtime_error("Choir eval_nll forward failed: " + err);
    }

    // out.hiddenLast is already final-RMSNormed [S, D] (or [B_out*S, D] -> take first S rows)
    std::vector<float> logits_all;
    if (!engine_.projectHiddenToLogits(out.hiddenLast.data(), S - 1, /*applyFinalNorm=*/false,
                                       logits_all, &err)) {
      throw std::runtime_error("Choir eval_nll LM head failed: " + err);
    }

    double nll_sum = 0.0;
    int valid = 0;
    for (int t = 0; t + 1 < S; ++t) {
      const int32_t tgt = tokens[size_t(t + 1)];
      if (tgt < 0 || tgt >= V) continue;
      const float* lg = logits_all.data() + size_t(t) * V;
      float mx = *std::max_element(lg, lg + V);
      double sum_e = 0.0;
      for (int v = 0; v < V; ++v) sum_e += std::exp(double(lg[v] - mx));
      nll_sum += -(double(lg[tgt] - mx) - std::log(std::max(1e-30, sum_e)));
      valid++;
    }
    return valid > 0 ? (nll_sum / double(valid)) : 0.0;
  }

  // ── Universal Mechinterp ────────────────────────────────────────────────────────────────────

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int D = mcfg.hiddenSize;

    std::vector<int> layers = req.layers.empty() ? info_.default_tap_layers : req.layers;
    const bool use_strand_sheets =
        is_strand_model(mcfg) && (req.layers.empty() || layers == info_.default_tap_layers);
    if (!use_strand_sheets) {
      for (int& l : layers) l = std::clamp(l, 0, std::max(0, mcfg.numLayers - 1));
    }
    const std::vector<int> phys_layers =
        use_strand_sheets ? strand_phys_layers(mcfg) : layers;

    ResidualBatch batch;
    batch.num_layers = int(layers.size());
    batch.hidden_dim = D;
    batch.layer_indices = layers;
    batch.layer_labels = use_strand_sheets ? compute_tap_labels(layers, &mcfg, &engine_.aliases())
                                           : compute_tap_labels(layers);

    const std::size_t total_p = req.prompts.size();
    for (std::size_t pi = 0; pi < total_p; ++pi) {
      if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
      const auto& prompt_str = req.prompts[pi];
      std::vector<int32_t> ids = tok.encodeWithSpecials(prompt_str);
      if (ids.empty()) ids.push_back(tok.bosId());
      if (int(ids.size()) > info_.max_ctx) ids.resize(size_t(info_.max_ctx));
      const int S = int(ids.size());

      std::vector<int32_t> batch_ids;
      batch_ids.reserve(size_t(B_in) * S);
      for (int r = 0; r < B_in; ++r) batch_ids.insert(batch_ids.end(), ids.begin(), ids.end());

      engine_.clearKvCache();
      choir::ForwardOptions fo;
      fo.useStrands = fronted;
      fo.mergeMid = fronted;
      fo.useKvCache = false;
      fo.captureLayers = phys_layers;
      choir::ForwardOutput out;
      std::string err;
      if (!engine_.forward(batch_ids, B_in, S, {}, {}, fo, out, &err)) {
        throw std::runtime_error("Choir extract_residuals failed: " + err);
      }

      std::vector<std::vector<float>> layer_mats;
      if (use_strand_sheets) {
        layer_mats = extract_strand_sheets(out, mcfg, S, D);
      } else {
        layer_mats.resize(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
          auto it = out.captured.find(layers[li]);
          if (it != out.captured.end()) {
            layer_mats[li] = pool_strands_to_single(it->second, S, D, &out.mergeW);
          }
          if (layer_mats[li].size() != size_t(S) * D) {
            layer_mats[li].assign(size_t(S) * D, 0.0f);
          }
        }
      }

      batch.item_token_counts.push_back(S);
      if (req.pool == "all_tokens") {
        for (int t = 0; t < S; ++t) {
          batch.token_ids.push_back(ids[t]);
          batch.token_texts.push_back(tok.decodeOne(ids[t]));
          for (size_t li = 0; li < layers.size(); ++li) {
            const float* src = layer_mats[li].data() + size_t(t) * D;
            batch.data.insert(batch.data.end(), src, src + D);
          }
          batch.num_items++;
        }
      } else if (req.pool == "last") {
        batch.token_ids.push_back(ids.back());
        batch.token_texts.push_back(tok.decodeOne(ids.back()));
        for (size_t li = 0; li < layers.size(); ++li) {
          const float* src = layer_mats[li].data() + size_t(S - 1) * D;
          batch.data.insert(batch.data.end(), src, src + D);
        }
        batch.num_items++;
      } else {
        // Default: "mean"
        for (size_t li = 0; li < layers.size(); ++li) {
          std::vector<float> avg(D, 0.0f);
          const float invS = 1.0f / float(S);
          for (int t = 0; t < S; ++t) {
            const float* src = layer_mats[li].data() + size_t(t) * D;
            for (int d = 0; d < D; ++d) avg[d] += src[d] * invS;
          }
          batch.data.insert(batch.data.end(), avg.begin(), avg.end());
        }
        batch.num_items++;
      }
      if (req.progress_cb && (((pi + 1) & 15) == 0 || pi + 1 == total_p)) {
        req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                        "Concepts " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
      }
    }
    return batch;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    auto t0 = std::chrono::steady_clock::now();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int D = mcfg.hiddenSize;

    if (int(req.residual.size()) != D) {
      throw std::invalid_argument("SelfIE residual length mismatch");
    }

    const int inject_layer = (req.inject_layer >= 0)
                                 ? std::clamp(req.inject_layer, 0, std::max(0, mcfg.numLayers - 1))
                                 : std::clamp(mcfg.numLayers / 5, 0, std::max(0, mcfg.numLayers - 1));

    // SelfIE / Patchscopes template with explicit placeholder token position
    const std::string p_txt =
        !req.prefix_override.empty() ? req.prefix_override : std::string("The concept of ");
    const std::string s_txt =
        !req.suffix_override.empty() ? req.suffix_override : std::string(" is described as:");
    const auto prefix_ids = tok.encode(p_txt);
    const auto ph_ids = tok.encode(!req.prefix_override.empty() ? "X" : "_");
    const auto suffix_ids = tok.encode(s_txt);
    std::vector<int32_t> prompt_ids = prefix_ids;
    const int ph_pos = int(prompt_ids.size());
    prompt_ids.insert(prompt_ids.end(), ph_ids.begin(), ph_ids.end());
    prompt_ids.insert(prompt_ids.end(), suffix_ids.begin(), suffix_ids.end());
    if (prompt_ids.empty()) prompt_ids.push_back(tok.bosId());

    std::vector<int32_t> pre_ids;
    pre_ids.reserve(size_t(B_in) * prompt_ids.size());
    for (int r = 0; r < B_in; ++r) pre_ids.insert(pre_ids.end(), prompt_ids.begin(), prompt_ids.end());

    engine_.clearKvCache();
    choir::ForwardOptions pre_opts;
    pre_opts.useStrands = fronted;
    pre_opts.mergeMid = fronted;
    pre_opts.useKvCache = true;
    pre_opts.posOffset = 0;
    pre_opts.applyExternalSteer = false;
    pre_opts.patch.layer = inject_layer;
    pre_opts.patch.tokenPos = ph_pos;
    pre_opts.patch.scale = 1.0f;
    pre_opts.patch.replaceRmsMatched = true;
    pre_opts.patch.vecHost = req.residual.data();

    choir::ForwardOutput out;
    std::string err;
    if (!engine_.forward(pre_ids, B_in, int(prompt_ids.size()), {}, {}, pre_opts, out, &err)) {
      throw std::runtime_error("Choir SelfIE prefill failed: " + err);
    }

    SelfIEResult res;
    const int max_tok = std::clamp(req.max_tokens, 1, 64);
    uint64_t rng = 42;
    int pos = int(prompt_ids.size());
    for (int step = 0; step < max_tok; ++step) {
      auto sr = engine_.sampleNextToken(out.logitsLast.data(), mcfg.vocabSize, 0.0f, 1, 1.0f, 0.0f,
                                        1.1f, res.token_ids, rng);
      if (sr.tokenId == tok.eosId() || sr.tokenId == tok.imEndId()) break;
      res.token_ids.push_back(sr.tokenId);
      res.verbalization += tok.decodeOne(sr.tokenId);
      if (step + 1 >= max_tok) break;

      std::vector<int32_t> step_ids(B_in, sr.tokenId);
      choir::ForwardOptions s_opts;
      s_opts.useStrands = fronted;
      s_opts.mergeMid = fronted;
      s_opts.useKvCache = true;
      s_opts.applyExternalSteer = false;
      s_opts.posOffset = pos++;
      if (!engine_.forward(step_ids, B_in, 1, {}, {}, s_opts, out, &err)) break;
    }

    auto t1 = std::chrono::steady_clock::now();
    res.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    steering_specs_ = specs;
    sync_external_steers_locked();
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    sculpt_locks_ = locks;
    sync_external_steers_locked();
  }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int D = mcfg.hiddenSize;

    // Reconstruct sequence up to req.branch_pos
    std::vector<int32_t> hist = last_prompt_ids_;
    hist.insert(hist.end(), last_gen_ids_.begin(), last_gen_ids_.end());
    if (hist.empty()) hist.push_back(tok.bosId());
    const int bpos = std::clamp(req.branch_pos, 1, int(hist.size()));
    std::vector<int32_t> prefix(hist.begin(), hist.begin() + bpos);

    // Temporarily apply req.pins on top of existing steers
    const auto saved_locks = sculpt_locks_;
    sculpt_locks_.insert(sculpt_locks_.end(), req.pins.begin(), req.pins.end());
    sync_external_steers_locked();

    const auto tap_layers = info_.default_tap_layers;
    const bool use_strand_sheets = is_strand_model(mcfg);
    const std::vector<int> phys_tap_layers =
        use_strand_sheets ? strand_phys_layers(mcfg) : tap_layers;
    std::vector<int32_t> pre_ids;
    pre_ids.reserve(size_t(B_in) * prefix.size());
    for (int r = 0; r < B_in; ++r) pre_ids.insert(pre_ids.end(), prefix.begin(), prefix.end());

    engine_.clearKvCache();
    choir::ForwardOptions pre_opts;
    pre_opts.useStrands = fronted;
    pre_opts.mergeMid = fronted;
    pre_opts.useKvCache = true;
    pre_opts.posOffset = 0;
    pre_opts.captureLayers = phys_tap_layers;

    choir::ForwardOutput out;
    std::string err;
    if (!engine_.forward(pre_ids, B_in, int(prefix.size()), {}, {}, pre_opts, out, &err)) {
      sculpt_locks_ = saved_locks;
      sync_external_steers_locked();
      throw std::runtime_error("Choir branch_steer prefill failed: " + err);
    }

    // If impulse mode, clear the temporary pins right after the branch point prefill
    if (req.mode == "impulse") {
      sculpt_locks_ = saved_locks;
      sync_external_steers_locked();
    }

    BranchSteerResult res;
    res.branch_pos = bpos;
    res.num_taps = int(tap_layers.size());
    res.hidden_dim = D;

    const int max_new = std::clamp(req.max_tokens, 1, std::max(1, info_.max_ctx - bpos));
    uint64_t rng = 42;
    int pos = bpos;
    for (int step = 0; step < max_new; ++step) {
      auto sr = engine_.sampleNextToken(out.logitsLast.data(), mcfg.vocabSize, 0.7f, 40, 0.92f,
                                        0.05f, 1.1f, res.token_ids, rng);
      if (sr.tokenId == tok.eosId() || sr.tokenId == tok.imEndId()) break;
      res.token_ids.push_back(sr.tokenId);
      res.text += tok.decodeOne(sr.tokenId);

      // Append taps for this step
      const int cur_s = (step == 0) ? int(prefix.size()) : 1;
      if (use_strand_sheets) {
        auto sheets = extract_strand_sheets(out, mcfg, cur_s, D);
        for (const auto& sh : sheets) {
          if (sh.size() >= size_t(D)) {
            const float* tail = sh.data() + (sh.size() - size_t(D));
            res.taps_flat.insert(res.taps_flat.end(), tail, tail + D);
          } else {
            res.taps_flat.insert(res.taps_flat.end(), size_t(D), 0.0f);
          }
        }
      } else {
        for (int l : tap_layers) {
          auto it = out.captured.find(l);
          if (it != out.captured.end()) {
            auto pooled = pool_strands_to_single(it->second, cur_s, D, &out.mergeW);
            if (pooled.size() >= size_t(D)) {
              const float* tail = pooled.data() + (pooled.size() - size_t(D));
              res.taps_flat.insert(res.taps_flat.end(), tail, tail + D);
            } else {
              res.taps_flat.insert(res.taps_flat.end(), size_t(D), 0.0f);
            }
          } else {
            res.taps_flat.insert(res.taps_flat.end(), size_t(D), 0.0f);
          }
        }
      }

      if (step + 1 >= max_new) break;
      std::vector<int32_t> step_ids(B_in, sr.tokenId);
      choir::ForwardOptions s_opts;
      s_opts.useStrands = fronted;
      s_opts.mergeMid = fronted;
      s_opts.useKvCache = true;
      s_opts.posOffset = pos++;
      s_opts.captureLayers = phys_tap_layers;
      if (!engine_.forward(step_ids, B_in, 1, {}, {}, s_opts, out, &err)) break;
    }

    sculpt_locks_ = saved_locks;
    sync_external_steers_locked();
    return res;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    lexotomy_ = spec;
    if (engine_.isLoaded()) {
      engine_.setLexotomy(spec.token_ids, spec.biases);
    }
  }

  void set_tap_streamer(TapStreamer* streamer) override {
    std::lock_guard<std::mutex> lk(mu_);
    tap_streamer_ = streamer;
    if (tap_streamer_ && engine_.isLoaded()) {
      tap_streamer_->reconfigure(info_.hidden_dim, int32_t(info_.default_tap_layers.size()));
    }
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    auto t0 = std::chrono::steady_clock::now();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int D = mcfg.hiddenSize;
    const int V = mcfg.vocabSize;

    std::vector<int32_t> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty()) ids.push_back(tok.bosId());
    if (int(ids.size()) > info_.max_ctx) ids.resize(size_t(info_.max_ctx));
    const int S = int(ids.size());
    const int max_pos = std::clamp(req.max_positions > 0 ? req.max_positions : 64, 1, S);
    const int pos_start = S - max_pos;

    std::vector<int> layers = req.layers;
    if (layers.empty()) {
      const int stride = (mcfg.numLayers > 24) ? 2 : 1;
      for (int l = 0; l < mcfg.numLayers; l += stride) layers.push_back(l);
      if (layers.empty() || layers.back() != mcfg.numLayers - 1) {
        layers.push_back(mcfg.numLayers - 1);
      }
    } else {
      for (int& l : layers) l = std::clamp(l, 0, std::max(0, mcfg.numLayers - 1));
    }

    std::vector<int32_t> batch_ids;
    batch_ids.reserve(size_t(B_in) * S);
    for (int r = 0; r < B_in; ++r) batch_ids.insert(batch_ids.end(), ids.begin(), ids.end());

    engine_.clearKvCache();
    choir::ForwardOptions fo;
    fo.useStrands = fronted;
    fo.mergeMid = fronted;
    fo.useKvCache = false;
    fo.captureLayers = layers;
    choir::ForwardOutput out;
    std::string err;
    if (!engine_.forward(batch_ids, B_in, S, {}, {}, fo, out, &err)) {
      throw std::runtime_error("Choir run_logit_lens forward failed: " + err);
    }

    // Project final-layer normalized hidden states for trailing `max_pos` tokens -> final_probs
    const auto final_pooled = pool_strands_to_single(out.hiddenLast, S, D);
    std::vector<float> final_rows(static_cast<size_t>(max_pos) * D);
    for (int p = 0; p < max_pos; ++p) {
      std::memcpy(final_rows.data() + static_cast<size_t>(p) * D,
                  final_pooled.data() + static_cast<size_t>(pos_start + p) * D,
                  static_cast<size_t>(D) * sizeof(float));
    }
    std::vector<float> final_logits;
    if (!engine_.projectHiddenToLogits(final_rows.data(), max_pos, /*applyFinalNorm=*/false,
                                       final_logits, &err)) {
      throw std::runtime_error("Choir run_logit_lens final LM head failed: " + err);
    }
    std::vector<std::vector<float>> final_probs(static_cast<size_t>(max_pos));
    for (int p = 0; p < max_pos; ++p) {
      final_probs[p] = softmax_f32(std::span<const float>(final_logits.data() + size_t(p) * V, V));
    }

    LogitLensResult res;
    res.layers = layers;
    res.layer_labels = compute_tap_labels(layers);
    for (int p = pos_start; p < S; ++p) {
      res.prompt_token_ids.push_back(ids[p]);
      res.prompt_token_texts.push_back(tok.decodeOne(ids[p]));
    }
    res.cells.reserve(size_t(max_pos) * layers.size());

    auto decode_fn = [&](int32_t id) { return tok.decodeOne(id); };

    for (int l : layers) {
      std::vector<float> layer_logits;
      if (l == mcfg.numLayers - 1) {
        layer_logits = final_logits;
      } else {
        auto it = out.captured.find(l);
        if (it == out.captured.end()) continue;
        auto pooled = pool_strands_to_single(it->second, S, D);
        std::vector<float> rows(size_t(max_pos) * D);
        for (int p = 0; p < max_pos; ++p) {
          std::memcpy(rows.data() + size_t(p) * D,
                      pooled.data() + size_t(pos_start + p) * D, size_t(D) * sizeof(float));
        }
        if (!engine_.projectHiddenToLogits(rows.data(), max_pos, /*applyFinalNorm=*/true,
                                           layer_logits, &err)) {
          throw std::runtime_error("Choir run_logit_lens layer LM head failed: " + err);
        }
      }
      for (int p = 0; p < max_pos; ++p) {
        res.cells.push_back(analyze_logit_lens_cell(
            l, pos_start + p,
            std::span<const float>(layer_logits.data() + size_t(p) * V, V),
            final_probs[p], req.top_k, req.track_tokens, decode_fn));
      }
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    auto t0 = std::chrono::steady_clock::now();

    const auto& mcfg = engine_.config();
    const auto& tok = engine_.tokenizer();
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int D = mcfg.hiddenSize;
    const int V = mcfg.vocabSize;

    std::vector<int32_t> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty()) ids.push_back(tok.bosId());
    if (int(ids.size()) > 128) ids.resize(128);
    const int S = int(ids.size());

    const int src_layer = std::clamp(req.src_layer, 0, std::max(0, mcfg.numLayers - 1));
    const int dst_layer = (req.dst_layer < 0)
                              ? (mcfg.numLayers - 1)
                              : std::clamp(req.dst_layer, src_layer, std::max(0, mcfg.numLayers - 1));
    const int tok_pos = (req.token_pos < 0) ? (S - 1) : std::clamp(req.token_pos, 0, S - 1);
    const int patch_site = (src_layer == dst_layer) ? (src_layer == 0 ? -2 : src_layer - 1) : src_layer;

    std::vector<int32_t> batch_ids;
    batch_ids.reserve(size_t(B_in) * S);
    for (int r = 0; r < B_in; ++r) batch_ids.insert(batch_ids.end(), ids.begin(), ids.end());

    auto eval_perturbed_at = [&](int layer_site, int p_pos, const float* vec, float scale,
                                 int cap_layer) -> std::vector<float> {
      engine_.clearKvCache();
      choir::ForwardOptions fo;
      fo.useStrands = fronted;
      fo.mergeMid = fronted;
      fo.useKvCache = false;
      fo.applyExternalSteer = false;
      fo.captureLayers = {cap_layer};
      if (vec && scale != 0.0f) {
        fo.patch.layer = layer_site;
        fo.patch.tokenPos = p_pos;
        fo.patch.scale = scale;
        fo.patch.replaceRmsMatched = false;
        fo.patch.vecHost = vec;
      }
      choir::ForwardOutput out;
      std::string err;
      if (!engine_.forward(batch_ids, B_in, S, {}, {}, fo, out, &err)) {
        throw std::runtime_error("Choir Jacobian JVP forward failed: " + err);
      }
      if (cap_layer == mcfg.numLayers - 1 && out.captured.find(cap_layer) == out.captured.end()) {
        return pool_strands_to_single(out.hiddenLast, S, D);
      }
      return pool_strands_to_single(out.captured[cap_layer], S, D);
    };

    auto decode_fn = [&](int32_t id) { return tok.decodeOne(id); };
    auto vocab_decode_vec = [&](const std::vector<float>& vec, int top_k) -> std::vector<LogitLensTokenProb> {
      std::vector<float> lg;
      std::string err;
      if (!engine_.projectHiddenToLogits(vec.data(), 1, /*applyFinalNorm=*/true, lg, &err) ||
          int(lg.size()) < V) {
        return {};
      }
      return topk_from_logits(std::span<const float>(lg.data(), V), top_k, false, decode_fn);
    };

    // Baseline capture at src_layer to calibrate BF16-safe finite-difference epsilon
    auto base_src = eval_perturbed_at(-1, tok_pos, nullptr, 0.0f, src_layer);
    const float h_norm = float(vec_rms(base_src.data() + size_t(tok_pos) * D, D) * std::sqrt(double(D)));
    const float eps = std::max(1e-3f, std::max(0.05f, req.eps_scale) * h_norm);

    if (req.mode == JacobianMode::LayerSpectrum) {
      auto jvp_fn = [&](const std::vector<float>& v) -> std::vector<float> {
        auto y_plus = eval_perturbed_at(patch_site, tok_pos, v.data(), +eps, dst_layer);
        auto y_minus = eval_perturbed_at(patch_site, tok_pos, v.data(), -eps, dst_layer);
        std::vector<float> diff(D, 0.0f);
        const float inv = 0.5f / eps;
        const size_t off = size_t(tok_pos) * D;
        for (int d = 0; d < D; ++d) diff[d] = (y_plus[off + d] - y_minus[off + d]) * inv;
        return diff;
      };
      auto res = solve_jacobian_spectrum_jvp(
          primary_device_, D, src_layer, dst_layer, tok_pos, std::clamp(req.rank, 2, 16),
          std::clamp(req.top_k, 1, 32), jvp_fn, vocab_decode_vec);
      auto t1 = std::chrono::steady_clock::now();
      res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      return res;
    }

    JacobianLensResult res;
    res.mode = req.mode;
    res.src_layer = src_layer;
    res.dst_layer = dst_layer;
    res.token_pos = tok_pos;

    if (req.mode == JacobianMode::TokenCausal) {
      const int T = std::min(S, 32);
      const int t_start = S - T;
      res.causal_dim = T;
      res.causal_matrix.assign(size_t(T) * T, 0.0f);
      for (int i = 0; i < T; ++i) res.token_texts.push_back(tok.decodeOne(ids[t_start + i]));

      const int n_probes = std::clamp(req.rank / 2, 2, 4);
      std::mt19937 rng(2026);
      std::bernoulli_distribution coin(0.5);
      std::vector<float> v(D);
      const float scale_v = 1.0f / std::sqrt(float(D));

      for (int c = 0; c < T; ++c) {
        const int p_in = t_start + c;
        for (int pr = 0; pr < n_probes; ++pr) {
          for (int d = 0; d < D; ++d) v[d] = coin(rng) ? scale_v : -scale_v;
          auto y_p = eval_perturbed_at(patch_site, p_in, v.data(), +eps, dst_layer);
          auto y_m = eval_perturbed_at(patch_site, p_in, v.data(), -eps, dst_layer);
          const float inv = 0.5f / eps;
          for (int r = c; r < T; ++r) {
            const int p_out = t_start + r;
            double sq = 0.0;
            const size_t off = size_t(p_out) * D;
            for (int d = 0; d < D; ++d) {
              double df = double(y_p[off + d] - y_m[off + d]) * inv;
              sq += df * df;
            }
            res.causal_matrix[size_t(r) * T + c] += float(std::sqrt(sq)) / float(n_probes);
          }
        }
      }
    } else if (req.mode == JacobianMode::ConceptLogit) {
      for (const auto& probe : req.probe_directions) {
        if (int(probe.direction.size()) != D) continue;
        std::vector<float> u = probe.direction;
        double n2 = 0.0;
        for (float x : u) n2 += double(x) * double(x);
        if (n2 < 1e-12) continue;
        const float invN = float(1.0 / std::sqrt(n2));
        for (float& x : u) x *= invN;

        auto y_p = eval_perturbed_at(patch_site, tok_pos, u.data(), +eps, mcfg.numLayers - 1);
        auto y_m = eval_perturbed_at(patch_site, tok_pos, u.data(), -eps, mcfg.numLayers - 1);
        const size_t off = size_t(tok_pos) * D;
        std::vector<float> pair(2 * size_t(D));
        std::memcpy(pair.data(), y_p.data() + off, size_t(D) * sizeof(float));
        std::memcpy(pair.data() + D, y_m.data() + off, size_t(D) * sizeof(float));

        std::vector<float> lg_pair;
        std::string err;
        if (!engine_.projectHiddenToLogits(pair.data(), 2, /*applyFinalNorm=*/true, lg_pair, &err)) {
          continue;
        }
        std::vector<float> dlog(V);
        const float inv = 0.5f / eps;
        double norm_sq = 0.0;
        for (int v_idx = 0; v_idx < V; ++v_idx) {
          dlog[v_idx] = (lg_pair[v_idx] - lg_pair[size_t(V) + v_idx]) * inv;
          norm_sq += double(dlog[v_idx]) * double(dlog[v_idx]);
        }

        JacobianLensResult::ConceptSensitivity cs;
        cs.label = probe.label.empty() ? probe.slug : probe.label;
        cs.logit_l2_norm = float(std::sqrt(norm_sq));
        cs.top_promoted = topk_from_logits(dlog, req.top_k, false, decode_fn);
        cs.top_suppressed = topk_from_logits(dlog, req.top_k, true, decode_fn);
        res.concept_sensitivities.push_back(std::move(cs));
      }
    } else if (req.mode == JacobianMode::RSLensCompare) {
      res.has_rs_pack = rs_pack_.loaded();
      res.depth_band = RSLensPack::depth_band(src_layer, mcfg.numLayers);
      if (rs_pack_.loaded()) {
        std::span<const float> x_span(base_src.data() + size_t(tok_pos) * D, D);
        std::vector<float> xr(D, 0.0f), xs(D, 0.0f);
        if (rs_pack_.has_r()) rs_pack_.apply_r(src_layer, x_span, xr, req.hub_strip, rs_pack_.final_rms());
        if (rs_pack_.has_s()) rs_pack_.apply_s(src_layer, x_span, xs, req.hub_strip, false);
        std::vector<float> pair(2 * size_t(D));
        std::memcpy(pair.data(), xr.data(), size_t(D) * sizeof(float));
        std::memcpy(pair.data() + D, xs.data(), size_t(D) * sizeof(float));
        std::vector<float> lg_pair;
        std::string err;
        if (engine_.projectHiddenToLogits(pair.data(), 2, /*applyFinalNorm=*/true, lg_pair, &err)) {
          auto r_lg = std::span<const float>(lg_pair.data(), V);
          auto s_lg = std::span<const float>(lg_pair.data() + V, V);
          res.vocab_skew = RSLensPack::vocab_skew(r_lg);
          res.r_lens_top = topk_from_logits(r_lg, req.top_k, false, decode_fn);
          res.s_lens_top = topk_from_logits(s_lg, req.top_k, false, decode_fn);
        }
      }
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }

  const RSLensPack* rs_lens_pack() const override {
    return rs_pack_.loaded() ? &rs_pack_ : nullptr;
  }

  std::string decode_token_text(int32_t token_id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return engine_.isLoaded() ? engine_.tokenizer().decodeOne(token_id) : std::string{};
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    const int H = engine_.config().hiddenSize;
    if (count <= 0 || H <= 0 ||
        vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) {
      return {};
    }
    std::vector<float> lg;
    std::string err;
    if (!engine_.projectHiddenToLogits(vecs_f32.data(), count, /*applyFinalNorm=*/true, lg, &err)) {
      return {};
    }
    return lg;
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    require_loaded_locked();
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const auto& mcfg = engine_.config();
    const int L = mcfg.numLayers;
    const int D = mcfg.hiddenSize;
    const int V = mcfg.vocabSize;
    const int S = static_cast<int>(req.token_ids.size());
    const int K = mcfg.strandK;
    const bool fronted = (K > 0);
    const int B_in = fronted ? K : 1;
    const int slot = (req.patch_pos < 0) ? (S - 1) : std::clamp(req.patch_pos, 0, S - 1);
    const int src_l = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, L - 1);
    const int l_pos = (req.logits_pos < 0) ? (S - 1) : std::clamp(req.logits_pos, 0, S - 1);

    std::vector<int32_t> batch_ids;
    batch_ids.reserve(static_cast<std::size_t>(B_in) * S);
    for (int r = 0; r < B_in; ++r) batch_ids.insert(batch_ids.end(), req.token_ids.begin(), req.token_ids.end());

    std::vector<float> delta = req.delta_vec;
    float sc = req.scale;
    if (req.directional_ablate && src_l >= 0 && static_cast<int>(delta.size()) == D) {
      engine_.clearKvCache();
      choir::ForwardOptions fo;
      fo.useStrands = fronted;
      fo.mergeMid = fronted;
      fo.useKvCache = false;
      fo.applyExternalSteer = false;
      fo.captureLayers = {src_l};
      choir::ForwardOutput base_out;
      std::string err;
      if (engine_.forward(batch_ids, B_in, S, {}, {}, fo, base_out, &err) &&
          base_out.captured.count(src_l)) {
        const auto pooled = pool_strands_to_single(base_out.captured[src_l], S, D);
        double dot = 0.0;
        for (int i = 0; i < D; ++i) dot += static_cast<double>(pooled[static_cast<std::size_t>(slot) * D + i]) * delta[i];
        sc = (dot > 0.0) ? static_cast<float>(-req.scale * dot) : 0.0f;
      }
    }

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, L - 1);

    engine_.clearKvCache();
    choir::ForwardOptions fo;
    fo.useStrands = fronted;
    fo.mergeMid = fronted;
    fo.useKvCache = false;
    fo.applyExternalSteer = false;
    fo.captureLayers = cap_layers;
    if (src_l >= 0 && static_cast<int>(delta.size()) == D && sc != 0.0f) {
      fo.patch.layer = src_l;
      fo.patch.tokenPos = slot;
      fo.patch.scale = sc;
      fo.patch.replaceRmsMatched = false;
      fo.patch.vecHost = delta.data();
    }
    choir::ForwardOutput fwd_out;
    std::string err;
    if (!engine_.forward(batch_ids, B_in, S, {}, {}, fo, fwd_out, &err)) {
      return out;
    }

    out.supported = true;
    out.hidden_dim = D;
    out.vocab_size = V;
    out.num_tokens = S;
    out.captured_layers = cap_layers;
    out.captured_residuals.resize(cap_layers.size() * static_cast<std::size_t>(S) * D, 0.0f);
    for (std::size_t ci = 0; ci < cap_layers.size(); ++ci) {
      const int cl = cap_layers[ci];
      std::vector<float> pooled;
      if (fwd_out.captured.count(cl)) {
        pooled = pool_strands_to_single(fwd_out.captured[cl], S, D);
      } else if (cl == L - 1) {
        pooled = pool_strands_to_single(fwd_out.hiddenLast, S, D);
      }
      if (pooled.size() >= static_cast<std::size_t>(S) * D) {
        std::copy_n(pooled.data(), static_cast<std::size_t>(S) * D,
                    out.captured_residuals.data() + ci * static_cast<std::size_t>(S) * D);
      }
    }
    if (req.return_logits) {
      const auto last_pooled = pool_strands_to_single(fwd_out.hiddenLast, S, D);
      if (last_pooled.size() >= static_cast<std::size_t>(l_pos + 1) * D) {
        engine_.projectHiddenToLogits(
            last_pooled.data() + static_cast<std::size_t>(l_pos) * D, 1,
            /*applyFinalNorm=*/false, out.logits, &err);
      }
    }
    return out;
  }

  // ── Optional Extensions ─────────────────────────────────────────────────────────────────────

  ChoirExtension* choir_ext() override { return this; }
  LoopExtension* loop_ext() override { return this; }

  // LoopExtension
  int loop_passes() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return engine_.isLoaded() ? engine_.activeLoopPasses() : 4;
  }

  std::vector<int> supported_loop_passes() const override {
    std::lock_guard<std::mutex> lk(mu_);
    if (engine_.isLoaded() && !engine_.torusPresent()) return {1};
    return {1, 2, 3, 4, 6, 8};
  }

  void set_loop_passes(int passes) override {
    std::lock_guard<std::mutex> lk(mu_);
    engine_.setLoopPasses(passes);
  }

  // ChoirExtension
  std::string state_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    json st = engine_.stateJson();
    st["affect"] = engine_.affectBankJson();
    st["egv"] = engine_.egvInfoJson();
    return st.dump(-1, ' ', false, json::error_handler_t::replace);
  }

  std::string set_control_json(const std::string& patch_json) override {
    std::lock_guard<std::mutex> lk(mu_);
    json patch = patch_json.empty() ? json::object() : json::parse(patch_json);
    engine_.setControl(patch);
    json st = engine_.stateJson();
    st["affect"] = engine_.affectBankJson();
    st["egv"] = engine_.egvInfoJson();
    return st.dump(-1, ' ', false, json::error_handler_t::replace);
  }

  std::string run_weave_json(const std::string& req_json) override {
    std::lock_guard<std::mutex> lk(mu_);
    json req = req_json.empty() ? json::object() : json::parse(req_json);
    return engine_.runWeave(req).dump(-1, ' ', false, json::error_handler_t::replace);
  }

  std::string run_selves_json(const std::string& req_json) override {
    std::lock_guard<std::mutex> lk(mu_);
    json req = req_json.empty() ? json::object() : json::parse(req_json);
    return engine_.runSelves(req).dump(-1, ' ', false, json::error_handler_t::replace);
  }

  std::string run_lesion_json(const std::string& req_json) override {
    std::lock_guard<std::mutex> lk(mu_);
    json req = req_json.empty() ? json::object() : json::parse(req_json);
    return engine_.runLesion(req).dump(-1, ' ', false, json::error_handler_t::replace);
  }

  std::string list_checkpoints_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return json{
        {"current", engine_.currentRevision()},
        {"model_path", engine_.currentModelPath()},
        {"checkpoints", engine_.listAvailableModels()},
    }
        .dump(-1, ' ', false, json::error_handler_t::replace);
  }

  std::string switch_checkpoint_json(const std::string& rev) override {
    std::lock_guard<std::mutex> lk(mu_);
    std::string err;
    if (!engine_.loadModel(rev, &err)) {
      last_error_ = err;
      return json{{"ok", false}, {"error", err}}.dump(-1, ' ', false, json::error_handler_t::replace);
    }
    refresh_info_locked();
    sync_external_steers_locked();
    engine_.setLexotomy(lexotomy_.token_ids, lexotomy_.biases);
    if (tap_streamer_) {
      tap_streamer_->reconfigure(info_.hidden_dim, int32_t(info_.default_tap_layers.size()));
    }
    json st = engine_.stateJson();
    st["ok"] = true;
    return st.dump(-1, ' ', false, json::error_handler_t::replace);
  }

 private:
  void require_loaded_locked() const {
    if (!engine_.isLoaded()) {
      throw std::runtime_error("Choir backend is not loaded");
    }
    if (primary_device_ >= 0) cudaSetDevice(primary_device_);
  }

  void refresh_info_locked() {
    const auto& mc = engine_.config();
    info_.num_layers = mc.numLayers;
    info_.hidden_dim = mc.hiddenSize;
    info_.vocab_size = mc.vocabSize;
    info_.max_ctx = (cfg_.max_ctx > 0) ? std::min(cfg_.max_ctx, mc.maxPos) : mc.maxPos;
    info_.default_tap_layers = compute_default_tap_layers(mc.numLayers, mc);
    info_.tap_labels = compute_tap_labels(info_.default_tap_layers, &mc, &engine_.aliases());
  }

  void sync_external_steers_locked() {
    std::vector<choir::ExternalSteerItem> items;
    items.reserve(steering_specs_.size() + sculpt_locks_.size());
    for (const auto& s : steering_specs_) {
      choir::ExternalSteerItem it;
      it.direction = s.direction;
      it.strength = s.strength;
      it.layerStart = s.layer_start;
      it.layerEnd = s.layer_end;
      it.rmsDistributed = s.rms_distributed;
      it.directionalAblate = s.directional_ablate;
      items.push_back(std::move(it));
    }
    for (const auto& l : sculpt_locks_) {
      choir::ExternalSteerItem it;
      it.direction = l.direction;
      it.strength = l.strength;
      it.layerStart = l.layer_start;
      it.layerEnd = l.layer_end;
      it.rmsDistributed = true;
      it.directionalAblate = l.directional_ablate;
      items.push_back(std::move(it));
    }
    engine_.setExternalSteers(items);
  }

  std::vector<int32_t> tokenize_prompt_locked(const Prompt& prompt) const {
    if (!prompt.token_ids.empty()) return prompt.token_ids;
    const auto& tok = engine_.tokenizer();
    if (!prompt.messages_json.empty()) {
      const std::string rendered = render_chatml_from_messages_json(prompt.messages_json);
      if (!rendered.empty()) return tok.encodeWithSpecials(rendered);
    }
    return tok.encodeWithSpecials(prompt.raw_text);
  }

  void emit_captured_taps_locked(const choir::ForwardOutput& out,
                                 const std::vector<int>& tap_layers, bool use_strand_sheets,
                                 int S, int D, TapPhase phase, const std::vector<int32_t>& token_ids,
                                 int pos_offset, float eff_temp,
                                 const TapLogitStats* logit_stats = nullptr) {
    if (!tap_streamer_ || tap_layers.empty() || S <= 0) return;
    std::vector<std::vector<float>> pooled;
    if (use_strand_sheets) {
      pooled = extract_strand_sheets(out, engine_.config(), S, D);
    } else {
      const int nt = int(tap_layers.size());
      pooled.resize(size_t(nt));
      for (int li = 0; li < nt; ++li) {
        auto it = out.captured.find(tap_layers[li]);
        if (it != out.captured.end()) {
          pooled[li] = pool_strands_to_single(it->second, S, D, &out.mergeW);
        }
        if (pooled[li].size() != size_t(S) * D) {
          pooled[li].assign(size_t(S) * D, 0.0f);
        }
      }
    }
    const int nt = int(pooled.size());
    std::vector<float> packet(size_t(nt) * D);
    const uint32_t meta = pack_tap_meta(eff_temp, false, 0.0f);
    for (int t = 0; t < S; ++t) {
      for (int li = 0; li < nt; ++li) {
        std::memcpy(packet.data() + size_t(li) * D,
                    pooled[li].data() + size_t(t) * D, size_t(D) * sizeof(float));
      }
      const int32_t tid = (t < int(token_ids.size())) ? token_ids[t] : -1;
      const TapLogitStats* ls = (t + 1 == S) ? logit_stats : nullptr;
      tap_streamer_->emit_host_f32(packet, phase, tid, pos_offset + t, 0, 0, meta, ls);
    }
  }

  mutable std::mutex mu_;
  ProfileConfig cfg_;
  ModelInfo info_;
  int primary_device_ = 0;
  choir::ChoirEngine engine_;
  RSLensPack rs_pack_;
  TapStreamer* tap_streamer_ = nullptr;

  std::vector<SteeringSpec> steering_specs_;
  std::vector<SculptLockSpec> sculpt_locks_;
  LexotomySpec lexotomy_;

  double last_prefill_tps_ = 0.0;
  double last_decode_tps_ = 0.0;
  float last_temp_ = 0.7f;
  std::string last_error_;

  std::vector<int32_t> last_prompt_ids_;
  std::vector<int32_t> last_gen_ids_;
};

}  // namespace

std::unique_ptr<ModelBackend> create_choir_backend(const ProfileConfig& cfg) {
  return std::make_unique<ChoirBackend>(cfg);
}

}  // namespace autobrane
