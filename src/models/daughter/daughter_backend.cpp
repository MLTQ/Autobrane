#include "models/daughter/daughter_backend.h"

#include "core/safetensors.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace autobrane {
namespace {

constexpr int kUnkId = 1;

struct DaughterConfig {
  int vocab = 384;
  int width = 128;
  int period = 128;
  int heads = 2;
  int layers = 2;
  double dropout = 0.03;
  int batch = 8;
  std::vector<std::string> vocab_tokens;
  std::unordered_map<std::string, int32_t> token_to_id;
};

struct HeadWeights {
  std::vector<double> q;  // [H, H]
  std::vector<double> k;  // [H, H]
  std::vector<double> v;  // [H, H]
  std::vector<double> o;  // [H, H]
};

struct LayerWeights {
  std::vector<HeadWeights> heads;
  std::vector<double> first;   // [H, H]
  std::vector<double> second;  // [H, H]
};

struct DaughterWeights {
  std::vector<double> embed;    // [V, H] = (input.word + input.meaning @ descriptors).T
  std::vector<double> unembed;  // [V, H] = (output.word + output.meaning @ descriptors).T
  std::vector<double> bias;     // [P, V]
  std::vector<LayerWeights> layers;
  std::vector<double> pointer_q;              // [H, H]
  std::vector<double> pointer_k;              // [H, H]
  std::vector<std::vector<double>> position;  // [heads + 1][P, P]
  std::size_t host_bytes = 0;
};

struct ForwardPatch {
  int layer_start = -1;
  int layer_end = -1;
  int pos = -1;
  const float* vec = nullptr;
  int vec_dim = 0;
  float scale = 1.0f;
  bool directional_ablate = false;
  bool replace_residual = false;  // Used by SelfIE injection
};

// Split a UTF-8 string into individual Unicode character substrings.
std::vector<std::string> split_utf8_chars(const std::string& s) {
  std::vector<std::string> out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    std::size_t len = 1;
    if ((c & 0x80u) == 0x00u) {
      len = 1;
    } else if ((c & 0xE0u) == 0xC0u) {
      len = 2;
    } else if ((c & 0xF0u) == 0xE0u) {
      len = 3;
    } else if ((c & 0xF8u) == 0xF0u) {
      len = 4;
    }
    if (i + len > s.size()) len = s.size() - i;
    out.emplace_back(s.data() + i, len);
    i += len;
  }
  return out;
}

std::vector<double> load_f32_as_f64(const SafetensorsDir& sf, const std::string& name,
                                    std::initializer_list<int64_t> expected_shape) {
  const auto& t = sf.require(name);
  if (t.dtype != "F32") {
    throw std::runtime_error("Daughter tensor " + name + " expected F32, got " + t.dtype);
  }
  if (t.shape.size() != expected_shape.size()) {
    throw std::runtime_error("Daughter tensor " + name + " rank mismatch");
  }
  std::size_t idx = 0;
  int64_t numel = 1;
  for (int64_t d : expected_shape) {
    if (t.shape[idx++] != d) {
      throw std::runtime_error("Daughter tensor " + name + " shape mismatch");
    }
    numel *= d;
  }
  std::vector<double> out(static_cast<std::size_t>(numel));
  const auto* src = reinterpret_cast<const float*>(t.ptr);
  for (int64_t i = 0; i < numel; ++i) {
    out[static_cast<std::size_t>(i)] = static_cast<double>(src[i]);
  }
  return out;
}

inline void rms_norm_row(const double* x, double* y, int H) noexcept {
  double ss = 0.0;
  for (int j = 0; j < H; ++j) ss += x[j] * x[j];
  const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + 1e-6);
  for (int j = 0; j < H; ++j) y[j] = x[j] * inv;
}

inline void rms_norm_seq(const std::vector<double>& x, std::vector<double>& y, int T, int H) {
  y.resize(static_cast<std::size_t>(T) * H);
  for (int t = 0; t < T; ++t) {
    rms_norm_row(x.data() + static_cast<std::size_t>(t) * H,
                 y.data() + static_cast<std::size_t>(t) * H, H);
  }
}

// out[T, N] = x[T, K] @ W[N, K].T
inline void matmul_nt(const double* x, const double* W, double* out, int T, int N, int K) noexcept {
  for (int t = 0; t < T; ++t) {
    const double* xr = x + static_cast<std::size_t>(t) * K;
    double* orow = out + static_cast<std::size_t>(t) * N;
    for (int n = 0; n < N; ++n) {
      const double* wr = W + static_cast<std::size_t>(n) * K;
      double acc = 0.0;
      for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
      orow[n] = acc;
    }
  }
}

// Compute attention scores [T, T] (only s <= t populated; s > t = -inf).
// Matches daughter.py `_scores`: first half of each key comes from the previous position.
void compute_scores(const std::vector<double>& x, const std::vector<double>& q_w,
                    const std::vector<double>& k_w, const std::vector<double>& pos_bias,
                    int T, int H, int P, std::vector<double>& q_buf, std::vector<double>& k_raw,
                    std::vector<double>& k_buf, std::vector<double>& scores) {
  const int half = H / 2;
  const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(H));
  q_buf.resize(static_cast<std::size_t>(T) * H);
  k_raw.resize(static_cast<std::size_t>(T) * H);
  k_buf.resize(static_cast<std::size_t>(T) * H);
  scores.assign(static_cast<std::size_t>(T) * T, -std::numeric_limits<double>::infinity());

  matmul_nt(x.data(), q_w.data(), q_buf.data(), T, H, H);
  matmul_nt(x.data(), k_w.data(), k_raw.data(), T, H, H);

  for (int t = 0; t < T; ++t) {
    double* kd = k_buf.data() + static_cast<std::size_t>(t) * H;
    const double* kr_cur = k_raw.data() + static_cast<std::size_t>(t) * H;
    if (t == 0) {
      std::fill_n(kd, half, 0.0);
    } else {
      const double* kr_prev = k_raw.data() + static_cast<std::size_t>(t - 1) * H;
      std::copy_n(kr_prev, half, kd);
    }
    std::copy_n(kr_cur + half, H - half, kd + half);
  }

  for (int t = 0; t < T; ++t) {
    const double* qt = q_buf.data() + static_cast<std::size_t>(t) * H;
    const double* pb = pos_bias.data() + static_cast<std::size_t>(t) * P;
    double* srow = scores.data() + static_cast<std::size_t>(t) * T;
    for (int s = 0; s <= t; ++s) {
      const double* ks = k_buf.data() + static_cast<std::size_t>(s) * H;
      double dot = 0.0;
      for (int j = 0; j < H; ++j) dot += qt[j] * ks[j];
      srow[s] = dot * inv_sqrt_h + pb[s];
    }
  }
}

void apply_steering_vec(double* h, int H, const std::vector<float>& dir, float strength,
                        bool directional_ablate, bool rms_distributed) noexcept {
  if (static_cast<int>(dir.size()) != H || strength == 0.0f) return;
  if (directional_ablate) {
    double dot = 0.0;
    for (int j = 0; j < H; ++j) dot += h[j] * static_cast<double>(dir[j]);
    if (dot > 0.0) {
      const double coeff = static_cast<double>(strength) * dot;
      for (int j = 0; j < H; ++j) h[j] -= coeff * static_cast<double>(dir[j]);
    }
    return;
  }
  double scale = static_cast<double>(strength);
  if (rms_distributed) {
    double ss = 0.0;
    for (int j = 0; j < H; ++j) ss += h[j] * h[j];
    const double rms = std::sqrt(ss / static_cast<double>(H) + 1e-6);
    scale *= rms;
  }
  for (int j = 0; j < H; ++j) h[j] += scale * static_cast<double>(dir[j]);
}

void apply_control_brane_layer(double* h, int H, const ControlBraneLayerSpec& cb,
                               float global_scale) noexcept {
  if (global_scale == 0.0f || cb.layer_scale == 0.0f) return;
  if (cb.hidden_dim != H) return;
  double ss = 0.0;
  for (int j = 0; j < H; ++j) ss += h[j] * h[j];
  const double r_h = std::sqrt(ss / static_cast<double>(H) + 1e-6);
  const double inv_r = 1.0 / r_h;

  std::vector<double> h_hat(static_cast<std::size_t>(H));
  const bool has_mu = static_cast<int>(cb.mu.size()) == H;
  for (int j = 0; j < H; ++j) {
    h_hat[j] = (h[j] - (has_mu ? static_cast<double>(cb.mu[j]) : 0.0)) * inv_r;
  }

  double g = 1.0;
  if (cb.has_gate && static_cast<int>(cb.gate_w.size()) == H) {
    double z = static_cast<double>(cb.gate_b);
    for (int j = 0; j < H; ++j) z += static_cast<double>(cb.gate_w[j]) * h_hat[j];
    g = 1.0 / (1.0 + std::exp(-z));
  }

  std::vector<double> delta(static_cast<std::size_t>(H), 0.0);
  if (static_cast<int>(cb.bias.size()) == H) {
    for (int j = 0; j < H; ++j) delta[j] = static_cast<double>(cb.bias[j]);
  }
  if (cb.rank > 0 && static_cast<int>(cb.A.size()) == cb.rank * H &&
      static_cast<int>(cb.B_T.size()) == cb.rank * H) {
    std::vector<double> u(static_cast<std::size_t>(cb.rank), 0.0);
    const bool has_c = static_cast<int>(cb.c.size()) == cb.rank;
    for (int r = 0; r < cb.rank; ++r) {
      double acc = has_c ? static_cast<double>(cb.c[r]) : 0.0;
      const float* arow = cb.A.data() + static_cast<std::size_t>(r) * H;
      for (int j = 0; j < H; ++j) acc += static_cast<double>(arow[j]) * h_hat[j];
      if (cb.nonlinear) acc = acc / (1.0 + std::exp(-acc));
      u[r] = acc;
    }
    for (int r = 0; r < cb.rank; ++r) {
      const float* brow = cb.B_T.data() + static_cast<std::size_t>(r) * H;
      const double ur = u[r];
      for (int j = 0; j < H; ++j) delta[j] += ur * static_cast<double>(brow[j]);
    }
  }

  double dss = 0.0;
  for (int j = 0; j < H; ++j) dss += delta[j] * delta[j];
  const double d_rms = std::sqrt(dss / static_cast<double>(H) + 1e-12);
  const double clamp_factor =
      cb.max_rms_ratio > 0.0f ? std::min(1.0, static_cast<double>(cb.max_rms_ratio) / (d_rms + 1e-8))
                              : 1.0;
  const double mult = static_cast<double>(global_scale) * static_cast<double>(cb.layer_scale) * g *
                      r_h * clamp_factor;
  for (int j = 0; j < H; ++j) h[j] += mult * delta[j];
}

// Extract last user message content from OpenAI messages_json if raw_text is empty.
std::string extract_prompt_from_messages_json(const std::string& messages_json) {
  if (messages_json.empty()) return {};
  try {
    auto arr = nlohmann::json::parse(messages_json);
    if (!arr.is_array()) return {};
    for (auto it = arr.rbegin(); it != arr.rend(); ++it) {
      if (!it->is_object()) continue;
      if (it->value("role", "") == "user") {
        if (it->contains("content") && (*it)["content"].is_string()) {
          return (*it)["content"].get<std::string>();
        }
      }
    }
    if (!arr.empty() && arr.back().is_object() && arr.back().contains("content") &&
        arr.back()["content"].is_string()) {
      return arr.back()["content"].get<std::string>();
    }
  } catch (...) {
  }
  return {};
}

class DaughterBackend final : public ModelBackend {
 public:
  explicit DaughterBackend(const ProfileConfig& cfg) : profile_(cfg) {}
  ~DaughterBackend() override { unload(); }

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = profile_.id.empty() ? "daughter" : profile_.id;
    mi.family = "daughter";
    mi.display_name =
        profile_.display_name.empty() ? "Daughter (EIM-1)" : profile_.display_name;
    mi.model_id = profile_.model_id.empty() ? "Sauers/daughter-eim1" : profile_.model_id;
    mi.theme_hex = "#2DD4BF";
    mi.num_layers = cfg_.layers;
    mi.hidden_dim = cfg_.width;
    mi.vocab_size = cfg_.vocab;
    mi.max_ctx = cfg_.period;
    for (int l = 0; l < cfg_.layers; ++l) {
      mi.default_tap_layers.push_back(l);
      mi.tap_labels.push_back("L" + std::to_string(l));
    }
    mi.caps = kCapText | kCapSteering | kCapAblation | kCapSelfIE | kCapLexotomy |
              kCapLogitLens | kCapJacobianLens;
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig& /*cfg*/,
                           const HardwareInventory& hw) const override {
    BudgetReport r;
    r.fits = true;
    r.primary_vram_required_bytes = 0;
    r.primary_vram_available_bytes = hw.usable_primary_vram();
    r.sidecar_vram_required_bytes = 0;
    r.sidecar_vram_available_bytes = 0;
    r.host_ram_required_bytes = 16ULL * 1024 * 1024;  // ~5.1 MB FP64 weights + scratch
    r.host_ram_available_bytes = hw.usable_host_ram();
    r.summary = "CPU FP64 exact runtime (639K params, ~5 MB RAM, 0 B VRAM)";
    return r;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& /*hw*/,
            ProgressCb progress = nullptr) override {
    std::lock_guard<std::mutex> lk(mu_);
    profile_ = cfg;
    state_ = "loading";
    last_error_.clear();

    try {
      if (progress) progress(0.1, "Reading Daughter config.json");
      const auto dir = cfg.model_dir;
      const auto cfg_path = dir / "config.json";
      if (!std::filesystem::exists(cfg_path)) {
        throw std::runtime_error("Daughter config.json not found in " + dir.string());
      }

      DaughterConfig dcfg;
      {
        std::ifstream ifs(cfg_path);
        auto j = nlohmann::json::parse(ifs);
        const auto& c = j.at("config");
        dcfg.vocab = c.value("vocab", 384);
        dcfg.width = c.value("width", 128);
        dcfg.period = c.value("period", 128);
        dcfg.heads = c.value("heads", 2);
        dcfg.layers = c.value("layers", 2);
        dcfg.dropout = c.value("dropout", 0.03);
        dcfg.batch = c.value("batch", 8);

        const auto& varr = j.at("vocab");
        if (!varr.is_array() || static_cast<int>(varr.size()) != dcfg.vocab) {
          throw std::runtime_error("Daughter config.json vocab array size mismatch");
        }
        dcfg.vocab_tokens.reserve(dcfg.vocab);
        for (int i = 0; i < dcfg.vocab; ++i) {
          std::string tok = varr[static_cast<std::size_t>(i)].get<std::string>();
          dcfg.token_to_id[tok] = i;
          dcfg.vocab_tokens.push_back(std::move(tok));
        }
      }

      if (progress) progress(0.4, "Loading model.safetensors");
      const auto sf = SafetensorsDir::open(dir);

      const int V = dcfg.vocab;
      const int H = dcfg.width;
      const int P = dcfg.period;
      const int L = dcfg.layers;
      const int NH = dcfg.heads;

      DaughterWeights w;
      const auto descriptors = load_f32_as_f64(sf, "descriptors", {H, V});
      const auto in_word = load_f32_as_f64(sf, "input.word", {H, V});
      const auto in_meaning = load_f32_as_f64(sf, "input.meaning", {H, H});
      const auto out_word = load_f32_as_f64(sf, "output.word", {H, V});
      const auto out_meaning = load_f32_as_f64(sf, "output.meaning", {H, H});

      // embed[v, h] = input.word[h, v] + sum_k input.meaning[h, k] * descriptors[k, v]
      w.embed.assign(static_cast<std::size_t>(V) * H, 0.0);
      w.unembed.assign(static_cast<std::size_t>(V) * H, 0.0);
      for (int h = 0; h < H; ++h) {
        const double* im = in_meaning.data() + static_cast<std::size_t>(h) * H;
        const double* om = out_meaning.data() + static_cast<std::size_t>(h) * H;
        const double* iw = in_word.data() + static_cast<std::size_t>(h) * V;
        const double* ow = out_word.data() + static_cast<std::size_t>(h) * V;
        for (int v = 0; v < V; ++v) {
          double acc_in = iw[v];
          double acc_out = ow[v];
          for (int k = 0; k < H; ++k) {
            const double dkv = descriptors[static_cast<std::size_t>(k) * V + v];
            acc_in += im[k] * dkv;
            acc_out += om[k] * dkv;
          }
          w.embed[static_cast<std::size_t>(v) * H + h] = acc_in;
          w.unembed[static_cast<std::size_t>(v) * H + h] = acc_out;
        }
      }

      w.bias = load_f32_as_f64(sf, "bias", {P, V});
      w.layers.resize(static_cast<std::size_t>(L));
      for (int l = 0; l < L; ++l) {
        auto& lw = w.layers[static_cast<std::size_t>(l)];
        lw.heads.resize(static_cast<std::size_t>(NH));
        for (int i = 0; i < NH; ++i) {
          const std::string pfx = "layers." + std::to_string(l) + ".heads." + std::to_string(i);
          lw.heads[static_cast<std::size_t>(i)].q = load_f32_as_f64(sf, pfx + ".q", {H, H});
          lw.heads[static_cast<std::size_t>(i)].k = load_f32_as_f64(sf, pfx + ".k", {H, H});
          lw.heads[static_cast<std::size_t>(i)].v = load_f32_as_f64(sf, pfx + ".v", {H, H});
          lw.heads[static_cast<std::size_t>(i)].o = load_f32_as_f64(sf, pfx + ".o", {H, H});
        }
        lw.first = load_f32_as_f64(sf, "layers." + std::to_string(l) + ".first", {H, H});
        lw.second = load_f32_as_f64(sf, "layers." + std::to_string(l) + ".second", {H, H});
      }

      w.pointer_q = load_f32_as_f64(sf, "pointer.q", {H, H});
      w.pointer_k = load_f32_as_f64(sf, "pointer.k", {H, H});
      w.position.resize(static_cast<std::size_t>(NH + 1));
      for (int i = 0; i <= NH; ++i) {
        w.position[static_cast<std::size_t>(i)] =
            load_f32_as_f64(sf, "position." + std::to_string(i), {P, P});
      }

      // Track total host footprint of loaded FP64 weights
      std::size_t n_doubles = w.embed.size() + w.unembed.size() + w.bias.size() +
                              w.pointer_q.size() + w.pointer_k.size();
      for (const auto& lw : w.layers) {
        n_doubles += lw.first.size() + lw.second.size();
        for (const auto& hw : lw.heads) {
          n_doubles += hw.q.size() + hw.k.size() + hw.v.size() + hw.o.size();
        }
      }
      for (const auto& p : w.position) n_doubles += p.size();
      w.host_bytes = n_doubles * sizeof(double);

      cfg_ = std::move(dcfg);
      w_ = std::move(w);
      loaded_ = true;
      state_ = "loaded";
      if (progress) progress(1.0, "Daughter (EIM-1) ready");
      spdlog::info("Loaded Daughter (EIM-1): {} layers, H={}, V={}, P={}, {:.2f} MB host FP64",
                   cfg_.layers, cfg_.width, cfg_.vocab, cfg_.period,
                   static_cast<double>(w_.host_bytes) / (1024.0 * 1024.0));
    } catch (const std::exception& e) {
      loaded_ = false;
      state_ = "error";
      last_error_ = e.what();
      throw;
    }
  }

  void unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    w_ = DaughterWeights{};
    last_window_.clear();
    loaded_ = false;
    state_ = "unloaded";
  }

  bool is_loaded() const override { return loaded_; }

  TelemetrySnapshot telemetry() const override {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot t;
    t.loaded = loaded_;
    t.busy = busy_;
    t.state = state_;
    t.active_requests = busy_ ? 1 : 0;
    t.primary_vram_used_bytes = 0;
    t.sidecar_vram_used_bytes = 0;
    t.host_ram_used_bytes = loaded_ ? w_.host_bytes : 0;
    t.kv_used_tokens = static_cast<int>(last_window_.size());
    t.kv_max_tokens = cfg_.period;
    t.last_prefill_tps = last_prefill_tps_;
    t.last_decode_tps = last_decode_tps_;
    t.active_steering_count = static_cast<int>(steering_.size());
    t.active_sculpt_lock_count = static_cast<int>(sculpt_locks_.size());
    t.effective_temp = last_temp_;
    t.last_error = last_error_;
    return t;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::vector<int32_t> ids;
    const auto chars = split_utf8_chars(text);
    ids.reserve(chars.size());
    for (const auto& ch : chars) {
      auto it = cfg_.token_to_id.find(ch);
      ids.push_back(it != cfg_.token_to_id.end() ? it->second : kUnkId);
    }
    return ids;
  }

  std::string decode_token_text(int32_t token_id) const override {
    if (token_id >= 0 && token_id < static_cast<int32_t>(cfg_.vocab_tokens.size())) {
      return cfg_.vocab_tokens[static_cast<std::size_t>(token_id)];
    }
    return {};
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens, std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();
    busy_ = true;
    struct BusyGuard {
      bool& b;
      ~BusyGuard() { b = false; }
    } bg{busy_};

    std::vector<int32_t> ids = resolve_prompt_ids(prompt);
    if (ids.empty()) ids.push_back(0);  // "~" starts a poem

    const auto t_prefill_start = std::chrono::steady_clock::now();
    std::vector<int32_t> window;
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
      push_window(window, ids[i]);
    }
    int32_t nxt = ids.back();

    // Emit prefill tokens to TapStreamer if attached
    if (params.stream_taps && tap_streamer_) {
      tap_streamer_->emit_tokens(TapPhase::Prefill, 0, ids);
    }

    const auto t_prefill_end = std::chrono::steady_clock::now();
    GenerateStats stats;
    stats.prompt_tokens = static_cast<int>(ids.size());
    stats.prefill_seconds =
        std::chrono::duration<double>(t_prefill_end - t_prefill_start).count();
    if (stats.prefill_seconds > 1e-6) {
      last_prefill_tps_ = static_cast<double>(stats.prompt_tokens) / stats.prefill_seconds;
    }

    const int max_new = std::max(0, params.max_new_tokens);
    const float temp = params.sampling.temperature > 0.0f ? params.sampling.temperature : 0.0f;
    last_temp_ = temp;
    std::mt19937_64 rng(params.sampling.seed.value_or(
        static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count())));

    std::vector<int32_t> generated_ids;
    generated_ids.reserve(static_cast<std::size_t>(max_new));
    std::vector<int> token_counts(static_cast<std::size_t>(cfg_.vocab), 0);
    for (int32_t id : ids) {
      if (id >= 0 && id < cfg_.vocab) token_counts[static_cast<std::size_t>(id)]++;
    }

    std::vector<int> all_layers;
    for (int l = 0; l < cfg_.layers; ++l) all_layers.push_back(l);

    const auto t_decode_start = std::chrono::steady_clock::now();
    stats.finish_reason = "length";

    for (int step = 0; step < max_new; ++step) {
      if (cancel.load(std::memory_order_relaxed)) {
        stats.finish_reason = "cancelled";
        break;
      }
      push_window(window, nxt);

      std::vector<double> logprobs;
      std::vector<float> taps_all;
      forward_window(window, &logprobs,
                     (params.stream_taps && tap_streamer_) ? &all_layers : nullptr,
                     (params.stream_taps && tap_streamer_) ? &taps_all : nullptr, nullptr, true);

      const int T = static_cast<int>(window.size());
      const double* lp = logprobs.data() + static_cast<std::size_t>(T - 1) * cfg_.vocab;

      // Apply lexotomy biases + penalties + suppress unknown token (id 1)
      std::vector<double> adj(static_cast<std::size_t>(cfg_.vocab));
      for (int v = 0; v < cfg_.vocab; ++v) adj[static_cast<std::size_t>(v)] = lp[v];
      adj[kUnkId] = -std::numeric_limits<double>::infinity();
      apply_lexotomy_and_penalties(adj, token_counts, params.sampling);

      float sampled_lp = 0.0f;
      nxt = sample_token(adj, params.sampling, rng, sampled_lp);
      generated_ids.push_back(nxt);
      if (nxt >= 0 && nxt < cfg_.vocab) token_counts[static_cast<std::size_t>(nxt)]++;

      const std::string piece = decode_token_text(nxt);
      stats.full_text += piece;
      stats.generated_tokens++;

      // Emit live taps for the last position [L, H]
      if (params.stream_taps && tap_streamer_ && !taps_all.empty()) {
        const std::size_t stride = static_cast<std::size_t>(cfg_.layers) * cfg_.width;
        const float* last_taps = taps_all.data() + static_cast<std::size_t>(T - 1) * stride;
        const int pos = stats.prompt_tokens + step;
        const TapLogitStats lstats =
            compute_logit_stats_host(adj.data(), cfg_.vocab, nxt, temp, false);
        tap_streamer_->emit_host_f32(std::span<const float>(last_taps, stride), TapPhase::Decode,
                                     nxt, pos, 0, 0, pack_tap_meta(temp, false, 0.0f), &lstats);
      }

      bool stop_hit = false;
      for (int32_t sid : params.stop_ids) {
        if (nxt == sid) {
          stop_hit = true;
          break;
        }
      }
      if (!stop_hit) {
        for (const auto& sstr : params.stop_strings) {
          if (!sstr.empty() && stats.full_text.size() >= sstr.size() &&
              stats.full_text.compare(stats.full_text.size() - sstr.size(), sstr.size(), sstr) ==
                  0) {
            stop_hit = true;
            break;
          }
        }
      }

      if (on_tokens) {
        TokenDelta td;
        td.token_id = nxt;
        td.text = piece;
        td.logprob = sampled_lp;
        td.has_logprob = true;
        if (!on_tokens(td)) {
          stats.finish_reason = "stop";
          break;
        }
      }

      if (stop_hit) {
        stats.finish_reason = "stop";
        break;
      }
    }

    last_window_ = window;
    if (params.stream_taps && tap_streamer_) {
      tap_streamer_->emit_idle(stats.prompt_tokens + stats.generated_tokens);
    }

    const auto t_decode_end = std::chrono::steady_clock::now();
    stats.decode_seconds = std::chrono::duration<double>(t_decode_end - t_decode_start).count();
    if (stats.decode_seconds > 1e-6) {
      last_decode_tps_ = static_cast<double>(stats.generated_tokens) / stats.decode_seconds;
    }
    return stats;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();

    std::vector<int32_t> base_ids = resolve_prompt_ids(req.prompt);
    if (base_ids.empty()) base_ids.push_back(0);

    DecisionResult res;
    res.logprobs.reserve(req.choices.size());
    for (const auto& ch : req.choices) {
      if (ch.token_ids.empty()) {
        res.logprobs.push_back(-1e9);
        continue;
      }
      std::vector<int32_t> window;
      for (int32_t id : base_ids) push_window(window, id);

      double sum_lp = 0.0;
      for (std::size_t i = 0; i < ch.token_ids.size(); ++i) {
        std::vector<double> logprobs;
        forward_window(window, &logprobs, nullptr, nullptr, nullptr, true);
        const int T = static_cast<int>(window.size());
        const int32_t tid = std::clamp(ch.token_ids[i], 0, cfg_.vocab - 1);
        sum_lp += logprobs[static_cast<std::size_t>(T - 1) * cfg_.vocab + tid];
        push_window(window, tid);
      }
      res.logprobs.push_back(sum_lp);
    }

    if (!res.logprobs.empty()) {
      const double m = *std::max_element(res.logprobs.begin(), res.logprobs.end());
      double z = 0.0;
      res.probs.resize(res.logprobs.size());
      for (std::size_t i = 0; i < res.logprobs.size(); ++i) {
        res.probs[i] = std::exp(res.logprobs[i] - m);
        z += res.probs[i];
      }
      double ent = 0.0;
      int best = 0;
      for (std::size_t i = 0; i < res.probs.size(); ++i) {
        res.probs[i] /= z;
        if (res.probs[i] > res.probs[static_cast<std::size_t>(best)]) best = static_cast<int>(i);
        if (res.probs[i] > 1e-12) ent -= res.probs[i] * std::log(res.probs[i]);
      }
      res.best_index = best;
      res.entropy = ent;
    }
    return res;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    return eval_nll_from(tokens, 0);
  }

  double eval_nll_from(std::span<const int32_t> tokens, int start_pos) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();
    if (tokens.size() < 2) return 0.0;

    // If fits in a single window, evaluate in one forward pass!
    if (static_cast<int>(tokens.size()) <= cfg_.period) {
      std::vector<int32_t> win(tokens.begin(), tokens.end());
      std::vector<double> logprobs;
      forward_window(win, &logprobs, nullptr, nullptr, nullptr, false);
      const int begin = std::max(0, start_pos);
      double nll = 0.0;
      int cnt = 0;
      for (int t = begin; t + 1 < static_cast<int>(tokens.size()); ++t) {
        const int32_t target = std::clamp(tokens[static_cast<std::size_t>(t + 1)], 0, cfg_.vocab - 1);
        nll -= logprobs[static_cast<std::size_t>(t) * cfg_.vocab + target];
        ++cnt;
      }
      return cnt > 0 ? nll / static_cast<double>(cnt) : 0.0;
    }

    // Longer than period: step with sliding window `_push`
    std::vector<int32_t> win;
    double nll = 0.0;
    int cnt = 0;
    for (int t = 0; t + 1 < static_cast<int>(tokens.size()); ++t) {
      push_window(win, tokens[static_cast<std::size_t>(t)]);
      if (t >= start_pos) {
        std::vector<double> logprobs;
        forward_window(win, &logprobs, nullptr, nullptr, nullptr, false);
        const int T = static_cast<int>(win.size());
        const int32_t target = std::clamp(tokens[static_cast<std::size_t>(t + 1)], 0, cfg_.vocab - 1);
        nll -= logprobs[static_cast<std::size_t>(T - 1) * cfg_.vocab + target];
        ++cnt;
      }
    }
    return cnt > 0 ? nll / static_cast<double>(cnt) : 0.0;
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();

    std::vector<int> layers = req.layers;
    if (layers.empty()) {
      for (int l = 0; l < cfg_.layers; ++l) layers.push_back(l);
    }
    for (int& l : layers) l = std::clamp(l, 0, cfg_.layers - 1);

    ResidualBatch out;
    out.num_layers = static_cast<int>(layers.size());
    out.hidden_dim = cfg_.width;
    out.layer_indices = layers;
    for (int l : layers) out.layer_labels.push_back("L" + std::to_string(l));

    const int L = out.num_layers;
    const int H = cfg_.width;
    const std::size_t n_prompts = req.prompts.size();

    for (std::size_t pi = 0; pi < n_prompts; ++pi) {
      if (req.cancel && req.cancel->load(std::memory_order_relaxed)) break;
      if (req.progress_cb) {
        req.progress_cb(static_cast<double>(pi) / std::max<std::size_t>(1, n_prompts),
                        "Extracting Daughter residuals");
      }

      std::vector<int32_t> ids = encode_plain_text(req.prompts[pi]);
      if (ids.empty()) ids.push_back(0);
      if (static_cast<int>(ids.size()) > cfg_.period) {
        ids.erase(ids.begin(), ids.end() - cfg_.period);
      }

      std::vector<float> cap;
      forward_window(ids, nullptr, &layers, &cap, nullptr, false);
      const int T = static_cast<int>(ids.size());

      if (req.pool == "all_tokens") {
        out.item_token_counts.push_back(T);
        for (int t = 0; t < T; ++t) {
          out.token_ids.push_back(ids[static_cast<std::size_t>(t)]);
          out.token_texts.push_back(decode_token_text(ids[static_cast<std::size_t>(t)]));
          const float* src = cap.data() + static_cast<std::size_t>(t) * L * H;
          out.data.insert(out.data.end(), src, src + static_cast<std::size_t>(L) * H);
          out.num_items++;
        }
      } else if (req.pool == "last") {
        out.item_token_counts.push_back(1);
        out.token_ids.push_back(ids.back());
        out.token_texts.push_back(decode_token_text(ids.back()));
        const float* src = cap.data() + static_cast<std::size_t>(T - 1) * L * H;
        out.data.insert(out.data.end(), src, src + static_cast<std::size_t>(L) * H);
        out.num_items++;
      } else {
        // mean pool
        out.item_token_counts.push_back(T);
        std::vector<float> mean(static_cast<std::size_t>(L) * H, 0.0f);
        for (int t = 0; t < T; ++t) {
          const float* src = cap.data() + static_cast<std::size_t>(t) * L * H;
          for (int k = 0; k < L * H; ++k) mean[static_cast<std::size_t>(k)] += src[k];
        }
        const float inv_t = 1.0f / static_cast<float>(T);
        for (float& v : mean) v *= inv_t;
        out.data.insert(out.data.end(), mean.begin(), mean.end());
        out.num_items++;
      }
    }
    if (req.progress_cb) req.progress_cb(1.0, "Done");
    return out;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();
    if (static_cast<int>(req.residual.size()) != cfg_.width) {
      throw std::invalid_argument("Daughter decode_peak: residual length mismatch");
    }
    const auto t0 = std::chrono::steady_clock::now();

    const int inject_l =
        req.inject_layer < 0 ? 0 : std::clamp(req.inject_layer, 0, cfg_.layers - 1);
    const int max_tok = std::clamp(req.max_tokens, 1, 32);

    // Seed with "~" (poem start) and inject the target residual at position 0, layer inject_l
    std::vector<int32_t> window = {0};
    SelfIEResult res;

    ForwardPatch patch;
    patch.layer_start = inject_l;
    patch.layer_end = inject_l;
    patch.pos = 0;
    patch.vec = req.residual.data();
    patch.vec_dim = cfg_.width;
    patch.scale = 1.0f;
    patch.replace_residual = true;

    for (int step = 0; step < max_tok; ++step) {
      std::vector<double> logprobs;
      forward_window(window, &logprobs, nullptr, nullptr, &patch, false);
      const int T = static_cast<int>(window.size());
      const double* lp = logprobs.data() + static_cast<std::size_t>(T - 1) * cfg_.vocab;
      int32_t best = 0;
      double best_v = -std::numeric_limits<double>::infinity();
      for (int v = 0; v < cfg_.vocab; ++v) {
        if (v == kUnkId) continue;
        if (lp[v] > best_v) {
          best_v = lp[v];
          best = v;
        }
      }
      res.token_ids.push_back(best);
      res.verbalization += decode_token_text(best);
      if (best == 0 || best == 2 || best == 6) break;  // ~ or 。 or \n
      push_window(window, best);
    }

    res.latency_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    steering_ = specs;
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    sculpt_locks_ = locks;
  }

  void set_control_brane(const ControlBraneSpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    control_brane_ = spec;
  }

  bool supports_control_brane() const override { return true; }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();

    std::vector<int32_t> window = last_window_;
    if (window.empty()) window.push_back(0);
    if (req.branch_pos >= 0 && req.branch_pos < static_cast<int>(window.size())) {
      window.resize(static_cast<std::size_t>(req.branch_pos) + 1);
    }

    const auto saved_locks = sculpt_locks_;
    sculpt_locks_ = req.pins;
    struct LockRestore {
      std::vector<SculptLockSpec>& dst;
      const std::vector<SculptLockSpec>& src;
      ~LockRestore() { dst = src; }
    } lr{sculpt_locks_, saved_locks};

    std::vector<int> all_layers;
    for (int l = 0; l < cfg_.layers; ++l) all_layers.push_back(l);

    BranchSteerResult res;
    res.branch_pos = req.branch_pos;
    res.num_taps = cfg_.layers;
    res.hidden_dim = cfg_.width;

    const int max_tok = std::clamp(req.max_tokens, 1, 256);
    std::mt19937_64 rng(42);
    SamplingParams sp;
    sp.temperature = 0.85f;
    sp.top_p = 0.95f;

    for (int step = 0; step < max_tok; ++step) {
      if (req.mode == "impulse" && step > 0) sculpt_locks_.clear();
      std::vector<double> logprobs;
      std::vector<float> taps;
      forward_window(window, &logprobs, &all_layers, &taps, nullptr, true);
      const int T = static_cast<int>(window.size());
      const double* lp = logprobs.data() + static_cast<std::size_t>(T - 1) * cfg_.vocab;
      std::vector<double> adj(lp, lp + cfg_.vocab);
      adj[kUnkId] = -std::numeric_limits<double>::infinity();
      float slp = 0.0f;
      const int32_t tok = sample_token(adj, sp, rng, slp);
      res.token_ids.push_back(tok);
      res.text += decode_token_text(tok);

      const std::size_t stride = static_cast<std::size_t>(cfg_.layers) * cfg_.width;
      const float* last_t = taps.data() + static_cast<std::size_t>(T - 1) * stride;
      res.taps_flat.insert(res.taps_flat.end(), last_t, last_t + stride);

      push_window(window, tok);
    }
    return res;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    lexotomy_ = spec;
  }

  void set_tap_streamer(TapStreamer* streamer) override { tap_streamer_ = streamer; }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> ids = resolve_prompt_ids(req.prompt);
    if (ids.empty()) ids.push_back(0);
    if (static_cast<int>(ids.size()) > cfg_.period) {
      ids.erase(ids.begin(), ids.end() - cfg_.period);
    }

    std::vector<int> layers = req.layers;
    if (layers.empty()) {
      for (int l = 0; l < cfg_.layers; ++l) layers.push_back(l);
    }
    for (int& l : layers) l = std::clamp(l, 0, cfg_.layers - 1);

    std::vector<double> final_logprobs;
    std::vector<float> captured;
    forward_window(ids, &final_logprobs, &layers, &captured, nullptr, false);

    const int T = static_cast<int>(ids.size());
    const int pos_start = std::max(0, T - std::max(1, req.max_positions));
    const int L = static_cast<int>(layers.size());
    const int H = cfg_.width;
    const int V = cfg_.vocab;

    LogitLensResult res;
    res.layers = layers;
    for (int l : layers) res.layer_labels.push_back("L" + std::to_string(l));
    for (int t = pos_start; t < T; ++t) {
      res.prompt_token_ids.push_back(ids[static_cast<std::size_t>(t)]);
      res.prompt_token_texts.push_back(decode_token_text(ids[static_cast<std::size_t>(t)]));
    }

    auto dec_tok = [this](int32_t id) { return decode_token_text(id); };

    for (int t = pos_start; t < T; ++t) {
      std::vector<float> final_lg(static_cast<std::size_t>(V));
      const double* flp = final_logprobs.data() + static_cast<std::size_t>(t) * V;
      for (int v = 0; v < V; ++v) final_lg[static_cast<std::size_t>(v)] = static_cast<float>(flp[v]);
      const auto final_probs = softmax_f32(final_lg);

      for (int li = 0; li < L; ++li) {
        const float* h_ptr = captured.data() + (static_cast<std::size_t>(t) * L + li) * H;
        const auto lg = (layers[static_cast<std::size_t>(li)] == cfg_.layers - 1)
                            ? final_lg
                            : project_hidden_to_logits_at(h_ptr, t);
        res.cells.push_back(analyze_logit_lens_cell(layers[static_cast<std::size_t>(li)],
                                                    t - pos_start, lg, final_probs, req.top_k,
                                                    req.track_tokens, dec_tok));
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded();
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> ids = resolve_prompt_ids(req.prompt);
    if (ids.empty()) ids.push_back(0);
    if (static_cast<int>(ids.size()) > cfg_.period) {
      ids.erase(ids.begin(), ids.end() - cfg_.period);
    }

    const int T = static_cast<int>(ids.size());
    const int H = cfg_.width;
    const int src_l = std::clamp(req.src_layer, 0, cfg_.layers - 1);
    const int dst_l =
        req.dst_layer < 0 ? (cfg_.layers - 1) : std::clamp(req.dst_layer, src_l, cfg_.layers - 1);
    const int tpos = req.token_pos < 0 ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);

    // Compute baseline RMS at (src_l, tpos) to scale eps
    std::vector<int> cap_src = {src_l};
    std::vector<float> base_src;
    forward_window(ids, nullptr, &cap_src, &base_src, nullptr, false);
    double ss = 0.0;
    for (int j = 0; j < H; ++j) {
      const double v = base_src[static_cast<std::size_t>(tpos) * H + j];
      ss += v * v;
    }
    const float rms = static_cast<float>(std::sqrt(ss / H + 1e-6));
    const float eps = std::max(1e-5f, req.eps_scale * rms);

    auto vocab_decode = [this, tpos](const std::vector<float>& vec, int k) {
      const auto lg = project_hidden_to_logits_at(vec.data(), tpos);
      const auto probs = softmax_f32(lg);
      std::vector<int> idx(static_cast<std::size_t>(cfg_.vocab));
      std::iota(idx.begin(), idx.end(), 0);
      const int kk = std::clamp(k, 1, cfg_.vocab);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return lg[a] > lg[b]; });
      std::vector<LogitLensTokenProb> out;
      out.reserve(static_cast<std::size_t>(kk));
      for (int i = 0; i < kk; ++i) {
        out.push_back(LogitLensTokenProb{idx[i], decode_token_text(idx[i]), probs[idx[i]], lg[idx[i]]});
      }
      return out;
    };

    if (req.mode == JacobianMode::TokenCausal) {
      JacobianLensResult res;
      res.mode = JacobianMode::TokenCausal;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tpos;
      res.causal_dim = T;
      for (int t = 0; t < T; ++t) res.token_texts.push_back(decode_token_text(ids[t]));
      res.causal_matrix.assign(static_cast<std::size_t>(T) * T, 0.0f);

      std::mt19937 rng(2026);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> probe(static_cast<std::size_t>(H));
      double norm = 0.0;
      for (float& v : probe) {
        v = nd(rng);
        norm += static_cast<double>(v) * v;
      }
      norm = std::sqrt(norm + 1e-12);
      for (float& v : probe) v = static_cast<float>(v / norm);

      std::vector<int> cap_dst = {dst_l};
      for (int t_in = 0; t_in < T; ++t_in) {
        ForwardPatch p_plus{src_l, src_l, t_in, probe.data(), H, eps, false, false};
        ForwardPatch p_minus{src_l, src_l, t_in, probe.data(), H, -eps, false, false};
        std::vector<float> hp, hm;
        forward_window(ids, nullptr, &cap_dst, &hp, &p_plus, false);
        forward_window(ids, nullptr, &cap_dst, &hm, &p_minus, false);
        for (int t_out = t_in; t_out < T; ++t_out) {
          double d2 = 0.0;
          for (int j = 0; j < H; ++j) {
            const double d = (hp[static_cast<std::size_t>(t_out) * H + j] -
                              hm[static_cast<std::size_t>(t_out) * H + j]) /
                             (2.0 * eps);
            d2 += d * d;
          }
          res.causal_matrix[static_cast<std::size_t>(t_out) * T + t_in] =
              static_cast<float>(std::sqrt(d2));
        }
      }
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    if (req.mode == JacobianMode::ConceptLogit) {
      JacobianLensResult res;
      res.mode = JacobianMode::ConceptLogit;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tpos;
      const int V = cfg_.vocab;
      for (const auto& sp : req.probe_directions) {
        if (static_cast<int>(sp.direction.size()) != H) continue;
        ForwardPatch p_plus{src_l, src_l, tpos, sp.direction.data(), H, eps, false, false};
        ForwardPatch p_minus{src_l, src_l, tpos, sp.direction.data(), H, -eps, false, false};
        std::vector<double> lp_p, lp_m;
        forward_window(ids, &lp_p, nullptr, nullptr, &p_plus, false);
        forward_window(ids, &lp_m, nullptr, nullptr, &p_minus, false);

        std::vector<float> diff(static_cast<std::size_t>(V));
        double l2 = 0.0;
        for (int v = 0; v < V; ++v) {
          const double d = (lp_p[static_cast<std::size_t>(tpos) * V + v] -
                            lp_m[static_cast<std::size_t>(tpos) * V + v]) /
                           (2.0 * eps);
          diff[static_cast<std::size_t>(v)] = static_cast<float>(d);
          l2 += d * d;
        }
        JacobianLensResult::ConceptSensitivity cs;
        cs.label = sp.label.empty() ? sp.slug : sp.label;
        cs.logit_l2_norm = static_cast<float>(std::sqrt(l2));
        std::vector<int> idx(static_cast<std::size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        const int kk = std::clamp(req.top_k, 1, V);
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return diff[a] > diff[b]; });
        for (int i = 0; i < kk; ++i) {
          cs.top_promoted.push_back(
              LogitLensTokenProb{idx[i], decode_token_text(idx[i]), 0.0f, diff[idx[i]]});
        }
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return diff[a] < diff[b]; });
        for (int i = 0; i < kk; ++i) {
          cs.top_suppressed.push_back(
              LogitLensTokenProb{idx[i], decode_token_text(idx[i]), 0.0f, diff[idx[i]]});
        }
        res.concept_sensitivities.push_back(std::move(cs));
      }
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    // LayerSpectrum (default): central finite-difference JVP via shared solver
    std::vector<int> cap_dst = {dst_l};
    auto jvp_eval = [&](const std::vector<float>& v_in) -> std::vector<float> {
      ForwardPatch p_plus{src_l, src_l, tpos, v_in.data(), H, eps, false, false};
      ForwardPatch p_minus{src_l, src_l, tpos, v_in.data(), H, -eps, false, false};
      std::vector<float> hp, hm;
      forward_window(ids, nullptr, &cap_dst, &hp, &p_plus, false);
      forward_window(ids, nullptr, &cap_dst, &hm, &p_minus, false);
      std::vector<float> out(static_cast<std::size_t>(H));
      for (int j = 0; j < H; ++j) {
        out[static_cast<std::size_t>(j)] =
            (hp[static_cast<std::size_t>(tpos) * H + j] -
             hm[static_cast<std::size_t>(tpos) * H + j]) /
            (2.0f * eps);
      }
      return out;
    };

    return solve_jacobian_spectrum_jvp(0, H, src_l, dst_l, tpos, req.rank, req.top_k, jvp_eval,
                                       vocab_decode, 2026);
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_ || count <= 0) return {};
    const int H = cfg_.width;
    const int V = cfg_.vocab;
    if (vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) return {};
    std::vector<float> out(static_cast<std::size_t>(count) * static_cast<std::size_t>(V));
    for (int i = 0; i < count; ++i) {
      const auto lg =
          project_hidden_to_logits_at(vecs_f32.data() + static_cast<std::size_t>(i) * H, 0);
      std::copy_n(lg.data(), V, out.data() + static_cast<std::size_t>(i) * V);
    }
    return out;
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    PatchedForwardResult out;
    if (!loaded_ || req.token_ids.empty()) return out;

    const int L = cfg_.layers;
    const int H = cfg_.width;
    const int V = cfg_.vocab;
    std::vector<int32_t> ids = req.token_ids;
    if (static_cast<int>(ids.size()) > cfg_.period) {
      ids.erase(ids.begin(), ids.end() - cfg_.period);
    }
    const int T = static_cast<int>(ids.size());
    const int slot = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int l_start = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, L - 1);
    const int l_end = (req.patch_layer_end < 0)
                          ? l_start
                          : std::clamp(req.patch_layer_end, std::max(0, l_start), L - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);

    ForwardPatch patch;
    const ForwardPatch* p_ptr = nullptr;
    if (l_start >= 0 && static_cast<int>(req.delta_vec.size()) == H && req.scale != 0.0f) {
      patch.layer_start = l_start;
      patch.layer_end = l_end;
      patch.pos = slot;
      patch.vec = req.delta_vec.data();
      patch.vec_dim = H;
      patch.scale = req.scale;
      patch.directional_ablate = req.directional_ablate;
      p_ptr = &patch;
    }

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, L - 1);

    std::vector<double> logprobs;
    std::vector<float> cap_tlh;  // [T, K_cap, H]
    forward_window(ids, req.return_logits ? &logprobs : nullptr,
                   cap_layers.empty() ? nullptr : &cap_layers,
                   cap_layers.empty() ? nullptr : &cap_tlh, p_ptr, false);

    out.supported = true;
    out.used_multi_layer_stream = (p_ptr != nullptr && l_end > l_start);
    out.hidden_dim = H;
    out.vocab_size = V;
    out.num_tokens = T;
    out.captured_layers = cap_layers;

    // Transpose [T, K_cap, H] -> [K_cap, T, H] per PatchedForwardResult contract
    const int K = static_cast<int>(cap_layers.size());
    out.captured_residuals.resize(static_cast<std::size_t>(K) * T * H);
    for (int k = 0; k < K; ++k) {
      for (int t = 0; t < T; ++t) {
        const float* src = cap_tlh.data() + (static_cast<std::size_t>(t) * K + k) * H;
        float* dst = out.captured_residuals.data() + (static_cast<std::size_t>(k) * T + t) * H;
        std::copy_n(src, H, dst);
      }
    }

    if (req.return_logits && !logprobs.empty()) {
      out.logits.resize(static_cast<std::size_t>(V));
      const double* lp = logprobs.data() + static_cast<std::size_t>(l_pos) * V;
      for (int v = 0; v < V; ++v) out.logits[static_cast<std::size_t>(v)] = static_cast<float>(lp[v]);
    }
    return out;
  }

 private:
  void ensure_loaded() const {
    if (!loaded_) throw std::runtime_error("Daughter (EIM-1) is not loaded");
  }

  void push_window(std::vector<int32_t>& window, int32_t tok) const {
    if (static_cast<int>(window.size()) == cfg_.period) {
      const int keep = cfg_.period / 2;
      window.erase(window.begin(), window.end() - keep);
    }
    window.push_back(std::clamp(tok, 0, cfg_.vocab - 1));
  }

  std::vector<int32_t> resolve_prompt_ids(const Prompt& prompt) const {
    if (!prompt.token_ids.empty()) return prompt.token_ids;
    std::string text = prompt.raw_text;
    if (text.empty() && !prompt.messages_json.empty()) {
      text = extract_prompt_from_messages_json(prompt.messages_json);
    }
    return encode_plain_text(text);
  }

  std::vector<float> project_hidden_to_logits_at(const float* h_f32, int pos) const {
    const int H = cfg_.width;
    const int V = cfg_.vocab;
    const int p = std::clamp(pos, 0, cfg_.period - 1);
    std::vector<double> h_in(static_cast<std::size_t>(H));
    for (int j = 0; j < H; ++j) h_in[static_cast<std::size_t>(j)] = static_cast<double>(h_f32[j]);
    std::vector<double> h_norm(static_cast<std::size_t>(H));
    rms_norm_row(h_in.data(), h_norm.data(), H);

    std::vector<float> lg(static_cast<std::size_t>(V));
    const double* b_row = w_.bias.data() + static_cast<std::size_t>(p) * V;
    for (int v = 0; v < V; ++v) {
      const double* u = w_.unembed.data() + static_cast<std::size_t>(v) * H;
      double acc = b_row[v];
      for (int j = 0; j < H; ++j) acc += h_norm[static_cast<std::size_t>(j)] * u[j];
      lg[static_cast<std::size_t>(v)] = static_cast<float>(acc);
    }
    return lg;
  }

  // Exact forward pass matching daughter.py:
  //   out_logprobs: [T, V] exact log-probabilities (vocab + pointer copy)
  //   capture_layers + out_captured: [T, capture_layers.size(), H] FP32 residuals after each layer
  void forward_window(const std::vector<int32_t>& ids, std::vector<double>* out_logprobs,
                      const std::vector<int>* capture_layers, std::vector<float>* out_captured,
                      const ForwardPatch* patch, bool apply_live_interventions) const {
    const int T = static_cast<int>(ids.size());
    const int H = cfg_.width;
    const int V = cfg_.vocab;
    const int P = cfg_.period;
    const int L = cfg_.layers;
    const int NH = cfg_.heads;

    if (T <= 0 || T > P) {
      throw std::invalid_argument("Daughter forward_window: sequence length must be in 1.." +
                                  std::to_string(P));
    }

    // Token embeddings: x[T, H]
    std::vector<double> x(static_cast<std::size_t>(T) * H);
    for (int t = 0; t < T; ++t) {
      const int32_t id = std::clamp(ids[static_cast<std::size_t>(t)], 0, V - 1);
      std::copy_n(w_.embed.data() + static_cast<std::size_t>(id) * H, H,
                  x.data() + static_cast<std::size_t>(t) * H);
    }

    const int K_cap = capture_layers ? static_cast<int>(capture_layers->size()) : 0;
    if (out_captured && K_cap > 0) {
      out_captured->assign(static_cast<std::size_t>(T) * K_cap * H, 0.0f);
    }

    std::vector<double> h_norm, add, q_buf, k_raw, k_buf, scores, v_buf, ctx_buf, o_buf, act_buf;
    h_norm.resize(static_cast<std::size_t>(T) * H);
    add.resize(static_cast<std::size_t>(T) * H);
    v_buf.resize(static_cast<std::size_t>(T) * H);
    ctx_buf.resize(static_cast<std::size_t>(T) * H);
    o_buf.resize(static_cast<std::size_t>(T) * H);
    act_buf.resize(static_cast<std::size_t>(T) * H);

    for (int l = 0; l < L; ++l) {
      const auto& lw = w_.layers[static_cast<std::size_t>(l)];
      rms_norm_seq(x, h_norm, T, H);
      std::fill(add.begin(), add.end(), 0.0);

      for (int i = 0; i < NH; ++i) {
        const auto& hw = lw.heads[static_cast<std::size_t>(i)];
        compute_scores(h_norm, hw.q, hw.k, w_.position[static_cast<std::size_t>(i)], T, H, P,
                       q_buf, k_raw, k_buf, scores);
        matmul_nt(h_norm.data(), hw.v.data(), v_buf.data(), T, H, H);

        // Softmax over s <= t and weighted sum of v
        std::fill(ctx_buf.begin(), ctx_buf.end(), 0.0);
        for (int t = 0; t < T; ++t) {
          const double* srow = scores.data() + static_cast<std::size_t>(t) * T;
          double m = srow[0];
          for (int s = 1; s <= t; ++s) {
            if (srow[s] > m) m = srow[s];
          }
          double z = 0.0;
          for (int s = 0; s <= t; ++s) z += std::exp(srow[s] - m);
          const double inv_z = 1.0 / z;
          double* crow = ctx_buf.data() + static_cast<std::size_t>(t) * H;
          for (int s = 0; s <= t; ++s) {
            const double a = std::exp(srow[s] - m) * inv_z;
            const double* vs = v_buf.data() + static_cast<std::size_t>(s) * H;
            for (int j = 0; j < H; ++j) crow[j] += a * vs[j];
          }
        }

        matmul_nt(ctx_buf.data(), hw.o.data(), o_buf.data(), T, H, H);
        for (std::size_t idx = 0; idx < add.size(); ++idx) add[idx] += o_buf[idx];
      }

      for (std::size_t idx = 0; idx < x.size(); ++idx) x[idx] += add[idx];

      // ReLU MLP: x = x + relu(rms_norm(x) @ first.T) @ second.T
      rms_norm_seq(x, h_norm, T, H);
      matmul_nt(h_norm.data(), lw.first.data(), act_buf.data(), T, H, H);
      for (double& v : act_buf) {
        if (v < 0.0) v = 0.0;
      }
      matmul_nt(act_buf.data(), lw.second.data(), o_buf.data(), T, H, H);
      for (std::size_t idx = 0; idx < x.size(); ++idx) x[idx] += o_buf[idx];

      // Live steering, sculpt locks, and Control-Brane interventions
      if (apply_live_interventions) {
        for (int t = 0; t < T; ++t) {
          double* xt = x.data() + static_cast<std::size_t>(t) * H;
          for (const auto& sp : steering_) {
            const int end_l = sp.layer_end < 0 ? (L - 1) : sp.layer_end;
            if (l >= sp.layer_start && l <= end_l) {
              apply_steering_vec(xt, H, sp.direction, sp.strength, sp.directional_ablate,
                                 sp.rms_distributed);
            }
          }
          for (const auto& lk : sculpt_locks_) {
            const int end_l = lk.layer_end < 0 ? (L - 1) : lk.layer_end;
            if (l >= lk.layer_start && l <= end_l) {
              apply_steering_vec(xt, H, lk.direction, lk.strength, lk.directional_ablate, true);
            }
          }
          if (control_brane_.scale != 0.0f) {
            for (const auto& cbl : control_brane_.layers) {
              if (cbl.layer == l) apply_control_brane_layer(xt, H, cbl, control_brane_.scale);
            }
          }
        }
      }

      // Optional causal patch / SelfIE injection at layer l
      if (patch && patch->vec && patch->vec_dim == H && l >= patch->layer_start &&
          l <= patch->layer_end && patch->pos >= 0 && patch->pos < T) {
        double* xt = x.data() + static_cast<std::size_t>(patch->pos) * H;
        if (patch->replace_residual) {
          for (int j = 0; j < H; ++j) xt[j] = static_cast<double>(patch->vec[j]) * patch->scale;
        } else if (patch->directional_ablate) {
          double dot = 0.0;
          for (int j = 0; j < H; ++j) dot += xt[j] * static_cast<double>(patch->vec[j]);
          if (dot > 0.0) {
            const double c = static_cast<double>(patch->scale) * dot;
            for (int j = 0; j < H; ++j) xt[j] -= c * static_cast<double>(patch->vec[j]);
          }
        } else {
          for (int j = 0; j < H; ++j) xt[j] += static_cast<double>(patch->vec[j]) * patch->scale;
        }
      }

      // Capture requested layers
      if (capture_layers && out_captured) {
        for (int k = 0; k < K_cap; ++k) {
          if ((*capture_layers)[static_cast<std::size_t>(k)] == l) {
            for (int t = 0; t < T; ++t) {
              const double* src = x.data() + static_cast<std::size_t>(t) * H;
              float* dst = out_captured->data() + (static_cast<std::size_t>(t) * K_cap + k) * H;
              for (int j = 0; j < H; ++j) dst[j] = static_cast<float>(src[j]);
            }
          }
        }
      }
    }

    if (!out_logprobs) return;

    // Final RMSNorm + vocab logits + pointer copy mechanism
    rms_norm_seq(x, h_norm, T, H);
    compute_scores(h_norm, w_.pointer_q, w_.pointer_k, w_.position[static_cast<std::size_t>(NH)],
                   T, H, P, q_buf, k_raw, k_buf, scores);

    out_logprobs->resize(static_cast<std::size_t>(T) * V);
    std::vector<double> vocab_lg(static_cast<std::size_t>(V));
    std::vector<double> probs(static_cast<std::size_t>(V));

    for (int t = 0; t < T; ++t) {
      const double* ht = h_norm.data() + static_cast<std::size_t>(t) * H;
      const double* bt = w_.bias.data() + static_cast<std::size_t>(t) * V;
      const double* srow = scores.data() + static_cast<std::size_t>(t) * T;

      double m = -std::numeric_limits<double>::infinity();
      for (int v = 0; v < V; ++v) {
        const double* u = w_.unembed.data() + static_cast<std::size_t>(v) * H;
        double acc = bt[v];
        for (int j = 0; j < H; ++j) acc += ht[j] * u[j];
        vocab_lg[static_cast<std::size_t>(v)] = acc;
        if (acc > m) m = acc;
      }
      for (int s = 0; s <= t; ++s) {
        if (srow[s] > m) m = srow[s];
      }

      double z = 0.0;
      for (int v = 0; v < V; ++v) {
        const double e = std::exp(vocab_lg[static_cast<std::size_t>(v)] - m);
        probs[static_cast<std::size_t>(v)] = e;
        z += e;
      }
      for (int s = 0; s <= t; ++s) {
        z += std::exp(srow[s] - m);
      }

      const double inv_z = 1.0 / z;
      for (int v = 0; v < V; ++v) probs[static_cast<std::size_t>(v)] *= inv_z;
      for (int s = 0; s <= t; ++s) {
        const int32_t cid = std::clamp(ids[static_cast<std::size_t>(s)], 0, V - 1);
        probs[static_cast<std::size_t>(cid)] += std::exp(srow[s] - m) * inv_z;
      }

      double* lp_out = out_logprobs->data() + static_cast<std::size_t>(t) * V;
      for (int v = 0; v < V; ++v) {
        lp_out[v] = std::log(std::max(probs[static_cast<std::size_t>(v)], 1e-300));
      }
    }
  }

  void apply_lexotomy_and_penalties(std::vector<double>& lp, const std::vector<int>& counts,
                                    const SamplingParams& sp) const {
    const std::size_t n_lex = std::min(lexotomy_.token_ids.size(), lexotomy_.biases.size());
    for (std::size_t i = 0; i < n_lex; ++i) {
      const int32_t tid = lexotomy_.token_ids[i];
      if (tid >= 0 && tid < cfg_.vocab) {
        lp[static_cast<std::size_t>(tid)] += static_cast<double>(lexotomy_.biases[i]);
      }
    }
    if (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f ||
        sp.frequency_penalty != 0.0f) {
      for (int v = 0; v < cfg_.vocab; ++v) {
        const int c = counts[static_cast<std::size_t>(v)];
        if (c <= 0) continue;
        double& val = lp[static_cast<std::size_t>(v)];
        if (!std::isfinite(val)) continue;
        if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) {
          val = val < 0.0 ? val * sp.repetition_penalty : val / sp.repetition_penalty;
        }
        val -= static_cast<double>(sp.presence_penalty);
        val -= static_cast<double>(sp.frequency_penalty) * static_cast<double>(c);
      }
    }
  }

  int32_t sample_token(const std::vector<double>& lp, const SamplingParams& sp,
                       std::mt19937_64& rng, float& out_lp) const {
    const int V = cfg_.vocab;
    if (sp.temperature <= 1e-5f) {
      int32_t best = 0;
      double bv = -std::numeric_limits<double>::infinity();
      for (int v = 0; v < V; ++v) {
        if (lp[static_cast<std::size_t>(v)] > bv) {
          bv = lp[static_cast<std::size_t>(v)];
          best = v;
        }
      }
      out_lp = static_cast<float>(bv);
      return best;
    }

    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    std::vector<std::pair<double, int32_t>> cand;
    cand.reserve(static_cast<std::size_t>(V));
    double m = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < V; ++v) {
      if (!std::isfinite(lp[static_cast<std::size_t>(v)])) continue;
      const double s = lp[static_cast<std::size_t>(v)] * inv_t;
      if (s > m) m = s;
      cand.emplace_back(s, v);
    }
    if (cand.empty()) {
      out_lp = 0.0f;
      return 0;
    }

    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && static_cast<int>(cand.size()) > sp.top_k) {
      cand.resize(static_cast<std::size_t>(sp.top_k));
    }

    std::vector<double> probs(cand.size());
    double z = 0.0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
      probs[i] = std::exp(cand[i].first - m);
      z += probs[i];
    }
    for (double& p : probs) p /= z;

    // min_p filter
    if (sp.min_p > 0.0f && !probs.empty()) {
      const double thresh = probs[0] * static_cast<double>(sp.min_p);
      std::size_t keep = 1;
      while (keep < probs.size() && probs[keep] >= thresh) ++keep;
      probs.resize(keep);
      cand.resize(keep);
    }

    // top_p filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && probs.size() > 1) {
      double cum = 0.0;
      std::size_t keep = 0;
      while (keep < probs.size()) {
        cum += probs[keep++];
        if (cum >= static_cast<double>(sp.top_p)) break;
      }
      probs.resize(keep);
      cand.resize(keep);
    }

    double sum = 0.0;
    for (double p : probs) sum += p;
    std::uniform_real_distribution<double> ud(0.0, sum);
    double r = ud(rng);
    int32_t chosen = cand.back().second;
    for (std::size_t i = 0; i < probs.size(); ++i) {
      r -= probs[i];
      if (r <= 0.0) {
        chosen = cand[i].second;
        break;
      }
    }
    out_lp = static_cast<float>(lp[static_cast<std::size_t>(chosen)]);
    return chosen;
  }

  mutable std::mutex mu_;
  ProfileConfig profile_;
  DaughterConfig cfg_;
  DaughterWeights w_;
  bool loaded_ = false;
  bool busy_ = false;
  std::string state_ = "unloaded";
  std::string last_error_;
  double last_prefill_tps_ = 0.0;
  double last_decode_tps_ = 0.0;
  float last_temp_ = 0.85f;
  std::vector<int32_t> last_window_;
  std::vector<SteeringSpec> steering_;
  std::vector<SculptLockSpec> sculpt_locks_;
  ControlBraneSpec control_brane_;
  LexotomySpec lexotomy_;
  TapStreamer* tap_streamer_ = nullptr;
};

}  // namespace

std::unique_ptr<ModelBackend> create_daughter_backend(const ProfileConfig& cfg) {
  return std::make_unique<DaughterBackend>(cfg);
}

}  // namespace autobrane
