// The Generator (engine.Engine): one resident model, one request at a time. Prefill runs in chunks through
// the Prefiller; plain decoding replays the width-1 graph per token, pipelined (each step's input token
// stays on the device, the host launches the next step before it reads the current token); with
// options.spec the speculative loop (SpecLoop) drafts with DSpark and verifies with the width-2/4/8 graphs.
// A prompt that extends the tokens already in the state only prefills the new suffix; any other prompt
// starts from an empty state.
#include "ingine/generator.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/sidecar/sidecar.h"
#include "model/crown_tori.h"
#include "model/drafter.h"
#include "model/es_overlay.h"
#include "model/kv_field.h"
#include "model/modality_bus.h"
#include "model/model_kernels.h"
#include "model/prefill.h"
#include "model/repeat_guard.h"
#include "model/runtime.h"
#include "model/spec.h"
#include "model/tap_stream.h"
#include "model/vision.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace ingine::model {
namespace {

namespace head = kernels::head;

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

inline float lex_bf16_to_f32(std::uint16_t b) {
  const std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

inline std::uint16_t lex_f32_to_bf16(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

constexpr std::int32_t kCotEndMsgId = 200010;  // <|end_message|>
constexpr std::int32_t kCotThinkId = 200008;   // <|content_thinking|>
constexpr std::int32_t kCotTextId = 200004;    // <|content_text|>

const RuntimeOptions& without_spec(const RuntimeOptions& options) {
  if (options.spec) throw std::invalid_argument("make_generator over given weights: spec needs the model directory");
  return options;
}

class EngineGenerator final : public Generator {
 public:
  explicit EngineGenerator(const RuntimeOptions& options)
      : EngineGenerator(options, std::make_unique<Runtime>(options)) {}
  EngineGenerator(const RuntimeOptions& options, Weights weights, Ablation ablation)
      : EngineGenerator(without_spec(options),
                        std::make_unique<Runtime>(options, std::move(weights), std::move(ablation))) {}

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override { return options_.max_ctx; }
  int hidden_dim() const override { return HIDDEN; }

  bool supports_images() const override { return vision_ != nullptr; }
  bool supports_bus() const override { return true; }

  std::vector<std::uint8_t> make_bus_test_wav(std::string_view preset) const override {
    return encode_wav_16k(synthesize_test_clip(preset));
  }

  std::string default_bus_encoder_path() const override { return discover_default_whisper_path(); }

  std::vector<std::pair<std::string, std::vector<float>>> make_bus_builtin_corpus(int seed = 42) const override {
    auto items = synthesize_acoustic_corpus(seed);
    std::vector<std::pair<std::string, std::vector<float>>> out;
    out.reserve(items.size());
    for (auto& it : items) out.emplace_back(std::move(it.text), std::move(it.pcm16k));
    return out;
  }

  BusAdapterInfo set_bus_adapter(const std::string& adapter_path, const std::string& encoder_path = {}) override {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(bus_mutex_);
    BusAdapterInfo info;
    if (adapter_path.empty()) {
      bus_adapter_.reset();
      if (encoder_path.empty()) bus_encoder_.reset();
      info.loaded = false;
      info.encoder_loaded = bus_encoder_ != nullptr;
      if (bus_encoder_) info.encoder_path = bus_encoder_->path();
      info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return info;
    }
    try {
      RidgeAdapter loaded = load_ridge_adapter(adapter_path);
      std::string enc = !encoder_path.empty() ? encoder_path : loaded.info.encoder_path;
      if (enc.empty() || !std::filesystem::exists(enc)) enc = discover_default_whisper_path();
      if (!enc.empty()) {
        if (!bus_encoder_ || bus_encoder_->path() != enc) {
          const int pref = sidecar_device() >= 0 ? sidecar_device()
                                                 : (options_.sidecar_device >= 0 ? options_.sidecar_device : device_);
          bus_encoder_ = std::make_unique<WhisperEncoder>(enc, pref);
        }
        loaded.info.encoder_path = bus_encoder_->path();
        loaded.info.encoder_loaded = true;
      } else {
        loaded.info.encoder_loaded = (bus_encoder_ != nullptr);
      }
      loaded.info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      info = loaded.info;
      bus_adapter_ = std::make_unique<RidgeAdapter>(std::move(loaded));
      return info;
    } catch (const std::exception& e) {
      info.loaded = false;
      info.error = e.what();
      return info;
    }
  }

  BusAdapterInfo get_bus_adapter() const override {
    std::lock_guard<std::mutex> lk(bus_mutex_);
    if (bus_adapter_) {
      BusAdapterInfo info = bus_adapter_->info;
      info.encoder_loaded = bus_encoder_ != nullptr;
      if (bus_encoder_) info.encoder_path = bus_encoder_->path();
      return info;
    }
    BusAdapterInfo info;
    info.encoder_loaded = bus_encoder_ != nullptr;
    if (bus_encoder_) info.encoder_path = bus_encoder_->path();
    else info.encoder_path = discover_default_whisper_path();
    return info;
  }

  BusAudioEncodeResult encode_bus_audio(std::span<const float> pcm16k, int chunks = 1, bool placebo = false) override {
    const auto t0 = std::chrono::steady_clock::now();
    BusAudioEncodeResult res;
    res.chunks = std::clamp(chunks, 1, 8);
    res.placebo = placebo;
    res.duration_sec = double(pcm16k.size()) / 16000.0;
    if (pcm16k.empty()) {
      res.error = "audio buffer is empty";
      return res;
    }
    std::lock_guard<std::mutex> lk(bus_mutex_);
    if (!bus_adapter_) {
      res.error = "no L5 audio Ridge adapter loaded (POST /v1/bus/adapter or fit one first)";
      return res;
    }
    if (!bus_encoder_) {
      std::string enc = bus_adapter_->info.encoder_path;
      if (enc.empty() || !std::filesystem::exists(enc)) enc = discover_default_whisper_path();
      if (enc.empty()) {
        res.error = "no Whisper safetensors encoder found on disk";
        return res;
      }
      const int pref = sidecar_device() >= 0 ? sidecar_device() : -1;
      bus_encoder_ = std::make_unique<WhisperEncoder>(enc, pref);
    }
    try {
      const int slots = bus_adapter_->info.slots;
      const int d_in = bus_encoder_->d_model();
      if (d_in != bus_adapter_->info.d_in) {
        res.error = "encoder dim (" + std::to_string(d_in) + ") != adapter d_in (" +
                    std::to_string(bus_adapter_->info.d_in) + ")";
        return res;
      }
      std::vector<float> all_x;
      all_x.reserve(std::size_t(res.chunks) * slots * d_in);
      for (int c = 0; c < res.chunks; ++c) {
        const std::size_t s0 = (std::size_t(c) * pcm16k.size()) / std::size_t(res.chunks);
        const std::size_t s1 = std::max(s0 + 1, ((std::size_t(c + 1) * pcm16k.size()) / std::size_t(res.chunks)));
        const std::size_t len = std::min(pcm16k.size() - s0, s1 - s0);
        auto x_chunk = bus_encoder_->encode_slots(pcm16k.subspan(s0, len), slots);
        all_x.insert(all_x.end(), x_chunk.begin(), x_chunk.end());
      }
      const int total_slots = res.chunks * slots;
      float rms = 0.0f;
      auto bf16 = bus_adapter_->project_bf16(all_x, total_slots, placebo, &rms);
      res.patch.pos = 0;
      res.patch.count = total_slots;
      res.patch.layer = bus_adapter_->info.layer;
      res.patch.point = bus_adapter_->info.point;
      res.patch.bf16 = std::make_shared<std::vector<std::uint16_t>>(std::move(bf16));
      res.l5_rms = rms;
      res.ok = true;
      res.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    } catch (const std::exception& e) {
      res.error = e.what();
      return res;
    }
  }

  BusAudioEncodeResult encode_bus_audio_bytes(std::span<const std::uint8_t> bytes, std::string_view format,
                                              int chunks = 1, bool placebo = false) override {
    std::string err;
    std::vector<float> pcm = decode_audio_16k(bytes, format, err);
    if (pcm.empty()) {
      BusAudioEncodeResult r;
      r.error = err.empty() ? "failed to decode audio bytes" : err;
      return r;
    }
    return encode_bus_audio(pcm, chunks, placebo);
  }

  BusCaptureResult capture_bus(const BusCaptureRequest& req) override {
    const auto t0 = std::chrono::steady_clock::now();
    BusCaptureResult res;
    res.layer = req.layer;
    res.point = req.point;
    res.hidden = HIDDEN;
    if (req.prompt_ids.empty()) {
      res.error = "capture_bus: prompt_ids is empty";
      return res;
    }
    const int target_layer = (req.point == PatchPoint::PostLayer) ? (req.layer + 1) : req.layer;
    if (target_layer < 0 || target_layer >= LAYERS) {
      res.error = "capture_bus: layer/point out of range (valid: layer 0..23 pre, 0..22 post)";
      return res;
    }
    std::vector<int> positions = req.positions;
    if (positions.empty()) {
      positions.resize(req.prompt_ids.size());
      for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = int(i);
    }
    for (int p : positions) {
      if (p < 0 || p >= int(req.prompt_ids.size())) {
        res.error = "capture_bus: position out of range";
        return res;
      }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();
    forget_state();
    parked_.clear();

    try {
      State& st = rt_.state();
      const cudaStream_t s = rt_.stream();
      reset_state(st, s);
      st.length = 0;

      // Upload any patches attached to this capture request (supports oracle logit-margin probes!).
      std::vector<DeviceBuffer> patch_bufs;
      patch_bufs.reserve(req.patches.size());
      for (const PromptPatch& pp : req.patches) {
        if (!pp.bf16 || pp.count < 1 || pp.bf16->size() != std::size_t(pp.count) * HIDDEN) {
          throw std::invalid_argument("capture_bus: invalid patch payload");
        }
        DeviceBuffer buf(pp.bf16->size() * sizeof(std::uint16_t));
        buf.copy_from_host(pp.bf16->data(), buf.bytes);
        patch_bufs.push_back(std::move(buf));
      }

      std::vector<float> all_captured(req.prompt_ids.size() * HIDDEN, 0.0f);
      std::size_t cur_chunk_start = 0;
      PrefillHook hook;
      hook.on_layer_in = [&](int /*visit*/, int l, int p, const float* hid, int T, int H, cudaStream_t stream) {
        if (l == target_layer && p == 0) {
          CUDA_CHECK(cudaMemcpyAsync(all_captured.data() + cur_chunk_start * std::size_t(H), hid,
                                     std::size_t(T) * std::size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
      };

      const std::size_t chunk = std::size_t(options_.prefill_chunk);
      std::vector<LayerPatch> chunk_patches;
      for (std::size_t pos = 0; pos < req.prompt_ids.size(); pos += chunk) {
        cur_chunk_start = pos;
        const int T = int(std::min(chunk, req.prompt_ids.size() - pos));
        chunk_patches.clear();
        for (std::size_t pi = 0; pi < req.patches.size(); ++pi) {
          const PromptPatch& pp = req.patches[pi];
          const std::int64_t first = std::max<std::int64_t>(pp.pos, std::int64_t(pos));
          const std::int64_t last = std::min<std::int64_t>(std::int64_t(pp.pos) + pp.count, std::int64_t(pos) + T);
          if (first < last) {
            chunk_patches.push_back(LayerPatch{
                pp.layer, static_cast<int>(pp.point), int(first - std::int64_t(pos)), int(last - first),
                static_cast<const __nv_bfloat16*>(patch_bufs[pi].p) + std::size_t(first - pp.pos) * HIDDEN});
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, req.prompt_ids.data() + pos,
                                   std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
        prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(pos),
                       static_cast<float*>(logits_.p), nullptr, {}, &hook, chunk_patches);
      }

      std::vector<float> host_logits;
      if (!req.logit_ids.empty() || true) {
        host_logits.resize(UNPADDED_VOCAB);
        CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), logits_.p, std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
      }
      CUDA_CHECK(cudaStreamSynchronize(s));
      forget_state();

      res.rows = int(positions.size());
      res.bf16.resize(std::size_t(res.rows) * HIDDEN);
      for (std::size_t i = 0; i < positions.size(); ++i) {
        const float* src = all_captured.data() + std::size_t(positions[i]) * HIDDEN;
        std::uint16_t* dst = res.bf16.data() + i * HIDDEN;
        for (int h = 0; h < HIDDEN; ++h) dst[h] = lex_f32_to_bf16(src[h]);
      }

      res.logit_values.reserve(req.logit_ids.size());
      for (std::int32_t id : req.logit_ids) {
        res.logit_values.push_back((id >= 0 && id < UNPADDED_VOCAB) ? host_logits[std::size_t(id)] : 0.0f);
      }
      // Top-8 next tokens
      std::array<std::pair<float, std::int32_t>, 8> top;
      top.fill({-1e30f, -1});
      for (std::int32_t id = 0; id < UNPADDED_VOCAB; ++id) {
        const float v = host_logits[std::size_t(id)];
        if (v > top[7].first) {
          top[7] = {v, id};
          for (int k = 7; k > 0 && top[k].first > top[k - 1].first; --k) std::swap(top[k], top[k - 1]);
        }
      }
      for (const auto& [v, id] : top) {
        if (id >= 0) {
          res.top_ids.push_back(id);
          res.top_logits.push_back(v);
        }
      }
      res.ok = true;
      res.capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    } catch (const std::exception& e) {
      forget_state();
      res.error = e.what();
      return res;
    }
  }

  BusFitResult fit_bus_adapter(const BusFitRequest& req) override {
    const auto t0 = std::chrono::steady_clock::now();
    BusFitResult res;
    res.layer = req.layer;
    res.point = req.point;
    res.slots = std::max(1, req.slots);
    res.label = req.label.empty() ? "whisper_l5_bus" : req.label;
    res.adapter_path = req.out_path.empty() ? ("adapters/" + res.label + ".safetensors") : req.out_path;
    if (req.samples.size() < 4) {
      res.error = "fit_bus_adapter requires at least 4 paired samples";
      return res;
    }

    try {
      std::string enc = req.encoder_path;
      if (enc.empty() || !std::filesystem::exists(enc)) enc = discover_default_whisper_path();
      if (enc.empty()) {
        res.error = "no Whisper model.safetensors found (cache openai/whisper-small.en or specify encoder_path)";
        return res;
      }
      res.encoder_path = enc;

      // Ensure encoder is loaded
      int d_in = 0;
      {
        std::lock_guard<std::mutex> lk(bus_mutex_);
        if (!bus_encoder_ || bus_encoder_->path() != enc) {
          const int pref = sidecar_device() >= 0 ? sidecar_device()
                                                 : (options_.sidecar_device >= 0 ? options_.sidecar_device : device_);
          bus_encoder_ = std::make_unique<WhisperEncoder>(enc, pref);
        }
        d_in = bus_encoder_->d_model();
      }

      const int n_clips = int(req.samples.size());
      const int K = res.slots;
      std::vector<float> X_all;
      std::vector<float> Y_all;
      X_all.reserve(std::size_t(n_clips) * K * d_in);
      Y_all.reserve(std::size_t(n_clips) * K * HIDDEN);

      double enc_ms = 0.0;
      double cap_ms = 0.0;
      for (const BusFitSample& s : req.samples) {
        // 1) Audio -> frozen Whisper encoder -> [K, d_in]
        const auto te0 = std::chrono::steady_clock::now();
        std::vector<float> pcm;
        if (!s.pcm16k.empty()) {
          pcm = s.pcm16k;
        } else if (!s.audio_path.empty()) {
          std::ifstream f(s.audio_path, std::ios::binary);
          if (!f) throw std::runtime_error("cannot read audio file: " + s.audio_path);
          std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
          std::string derr;
          pcm = decode_audio_16k(raw, "", derr);
          if (pcm.empty()) throw std::runtime_error(s.audio_path + ": " + derr);
        } else {
          throw std::invalid_argument("fit sample has neither pcm16k nor audio_path");
        }
        std::vector<float> x_slots;
        {
          std::lock_guard<std::mutex> lk(bus_mutex_);
          x_slots = bus_encoder_->encode_slots(pcm, K);
        }
        enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        X_all.insert(X_all.end(), x_slots.begin(), x_slots.end());

        // 2) Text prompt -> exact L5 target states -> adaptive pool span [span_begin, span_end) into [K, 2304]
        const auto tc0 = std::chrono::steady_clock::now();
        BusCaptureRequest creq;
        creq.prompt_ids = s.prompt_ids;
        creq.layer = req.layer;
        creq.point = req.point;
        const int sb = std::clamp(s.span_begin, 0, int(s.prompt_ids.size()) - 1);
        const int se = std::clamp(s.span_end > sb ? s.span_end : int(s.prompt_ids.size()), sb + 1,
                                  int(s.prompt_ids.size()));
        creq.positions.reserve(std::size_t(se - sb));
        for (int p = sb; p < se; ++p) creq.positions.push_back(p);
        BusCaptureResult cres = capture_bus(creq);
        if (!cres.ok) throw std::runtime_error("L5 capture failed: " + cres.error);
        cap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

        const int span_len = cres.rows;
        std::vector<float> y_slots(std::size_t(K) * HIDDEN, 0.0f);
        for (int k = 0; k < K; ++k) {
          const int r0 = (k * span_len) / K;
          const int r1 = std::max(r0 + 1, ((k + 1) * span_len) / K);
          const float inv = 1.0f / float(r1 - r0);
          float* dst = y_slots.data() + std::size_t(k) * HIDDEN;
          for (int r = r0; r < r1; ++r) {
            const std::uint16_t* src = cres.bf16.data() + std::size_t(r) * HIDDEN;
            for (int h = 0; h < HIDDEN; ++h) dst[h] += lex_bf16_to_f32(src[h]);
          }
          for (int h = 0; h < HIDDEN; ++h) dst[h] *= inv;
        }
        Y_all.insert(Y_all.end(), y_slots.begin(), y_slots.end());
      }

      auto fit = fit_and_save_ridge_adapter(X_all, Y_all, n_clips, K, d_in, req.layer, req.point, req.ridge_alpha,
                                            res.label, enc, res.adapter_path);
      if (req.auto_load) {
        std::lock_guard<std::mutex> lk(bus_mutex_);
        fit.adapter.info.encoder_loaded = (bus_encoder_ != nullptr);
        bus_adapter_ = std::make_unique<RidgeAdapter>(std::move(fit.adapter));
      }
      res.ok = true;
      res.n_train = fit.n_train;
      res.n_val = fit.n_val;
      res.ridge_alpha = fit.alpha;
      res.val_cos = fit.val_cos;
      res.val_r2 = fit.val_r2;
      res.encode_ms = enc_ms;
      res.capture_ms = cap_ms;
      res.solve_ms = fit.solve_ms;
      res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    } catch (const std::exception& e) {
      res.error = e.what();
      return res;
    }
  }

  Runtime& runtime() { return rt_; }
  int device() const { return device_; }
  int sidecar_device() const { return rt_.state().sidecar ? rt_.state().sidecar->sidecar_device() : -1; }
  int primary_device_id() const override { return device_; }
  int sidecar_device_id() const override { return sidecar_device(); }
  int kv_used_tokens() const override {
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(mutex_));
    return int(tokens_in_state_.size());
  }

  void set_tap_socket(const std::string& path, bool all_visits = false) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    if (path.empty()) {
      tap_streamer_.reset();
      return;
    }
    tap_streamer_ = std::make_unique<TapStreamer>(path, all_visits);
    if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
    if (all_visits && !extra_taps_.p) {
      extra_taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_EXTRA_TAPS * HIDDEN * 2);
    }
  }

  void set_external_tap_sink(const ExternalTapSink* sink, bool all_visits = false) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    if (!sink || !(*sink)) {
      tap_streamer_.reset();
      return;
    }
    tap_streamer_ = std::make_unique<TapStreamer>(*sink, all_visits);
    if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
    if (all_visits && !extra_taps_.p) {
      extra_taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_EXTRA_TAPS * HIDDEN * 2);
    }
  }

  void set_logit_biases(std::span<const std::int32_t> token_ids, std::span<const float> biases) override {
    std::lock_guard<std::mutex> lk(logit_bias_mutex_);
    const std::size_t n = std::min(token_ids.size(), biases.size());
    logit_bias_ids_.assign(token_ids.begin(), token_ids.begin() + std::ptrdiff_t(n));
    logit_bias_vals_.assign(biases.begin(), biases.begin() + std::ptrdiff_t(n));
  }

  void invalidate_state() {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
  }

  void set_loop_passes(int passes) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    if (passes == rt_.loop_passes()) return;
    checkpoint_ = DeviceBuffer{};
    rt_.set_loop_passes(passes);
    options_.loop_passes = passes;
    checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
    checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
    checkpoint_ = DeviceBuffer(checkpoint_logits_ + logits_.bytes);
    {
      std::lock_guard<std::mutex> sl(steer_mutex_);
      steer_dirty_ = true;
    }
    if (spec_) spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
  }

  int loop_passes() const override { return rt_.loop_passes(); }

  LoopBreathConfig loop_breath() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return rt_.loop_breath();
  }

  void set_loop_breath(const LoopBreathConfig& cfg) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    const int prev_bl = rt_.state().plan.breath_len;
    if (cfg.breath_len != prev_bl) checkpoint_ = DeviceBuffer{};
    rt_.set_loop_breath(cfg);
    if (cfg.breath_len != prev_bl) {
      checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
      checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
      checkpoint_ = DeviceBuffer(checkpoint_logits_ + logits_.bytes);
      {
        std::lock_guard<std::mutex> sl(steer_mutex_);
        steer_dirty_ = true;
      }
      if (spec_) spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
    }
  }

  double eval_nll(std::span<const std::int32_t> tokens) override {
    if (tokens.size() < 2) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();
    forget_state();
    parked_.clear();
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    reset_state(st, s);
    st.length = 0;
    if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);

    const int n_eval = int(tokens.size()) - 1;
    const Dense& unembed = rt_.weights().unembed;
    const kernels::dense::Matrix head_mat{
        unembed.w.data, unembed.fp8() ? static_cast<const float*>(unembed.scale.data) : nullptr, UNPADDED_VOCAB};
    constexpr int kBatch = 8;
    DeviceBuffer xf_batch(std::size_t(kBatch) * HIDDEN * sizeof(__nv_bfloat16));
    DeviceBuffer logits_batch(std::size_t(kBatch) * UNPADDED_VOCAB * sizeof(float));
    DeviceBuffer targets_batch(std::size_t(kBatch) * sizeof(std::int32_t));
    DeviceBuffer nll_accum(sizeof(double));
    CUDA_CHECK(cudaMemsetAsync(nll_accum.p, 0, sizeof(double), s));

    const int chunk = options_.prefill_chunk;
    for (int pos = 0; pos < n_eval; pos += chunk) {
      const int T = std::min(chunk, n_eval - pos);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, tokens.data() + pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      Tensor taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, pos, nullptr, &taps);
      for (int off = 0; off < T; off += kBatch) {
        const int M = std::min(kBatch, T - off);
        const __nv_bfloat16* src =
            static_cast<const __nv_bfloat16*>(taps_.p) + (std::size_t(off) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
        CUDA_CHECK(cudaMemcpy2DAsync(xf_batch.p, std::size_t(HIDDEN) * 2, src, std::size_t(NUM_TAPS) * HIDDEN * 2,
                                     std::size_t(HIDDEN) * 2, M, cudaMemcpyDeviceToDevice, s));
        kernels::dense::head(static_cast<const __nv_bfloat16*>(xf_batch.p), M, head_mat,
                             static_cast<float*>(logits_batch.p), false, s);
        CUDA_CHECK(cudaMemcpyAsync(targets_batch.p, tokens.data() + pos + off + 1,
                                   std::size_t(M) * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
        accum_nll_from_logits(static_cast<const float*>(logits_batch.p),
                              static_cast<const std::int32_t*>(targets_batch.p), M, UNPADDED_VOCAB,
                              static_cast<double*>(nll_accum.p), s);
      }
    }
    double total_nll = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&total_nll, nll_accum.p, sizeof(double), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    forget_state();
    return total_nll / double(n_eval);
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> residuals_f32, int num_rows) override {
    if (num_rows <= 0) return {};
    if (residuals_f32.size() < std::size_t(num_rows) * HIDDEN) {
      throw std::invalid_argument("project_residuals_to_logits: buffer smaller than num_rows * HIDDEN");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_lexotomy_if_dirty();
    const cudaStream_t s = rt_.stream();
    const Weights& w = rt_.weights();
    const kernels::dense::Matrix head_mat{
        w.unembed.w.data, w.unembed.fp8() ? static_cast<const float*>(w.unembed.scale.data) : nullptr, UNPADDED_VOCAB};

    constexpr int kBatch = 8;
    DeviceBuffer d_in(std::size_t(kBatch) * HIDDEN * sizeof(float));
    DeviceBuffer d_bf16(std::size_t(kBatch) * HIDDEN * sizeof(__nv_bfloat16));
    DeviceBuffer d_logits(std::size_t(kBatch) * UNPADDED_VOCAB * sizeof(float));
    std::vector<float> out(std::size_t(num_rows) * UNPADDED_VOCAB);

    for (int r0 = 0; r0 < num_rows; r0 += kBatch) {
      const int M = std::min(kBatch, num_rows - r0);
      CUDA_CHECK(cudaMemcpyAsync(d_in.p, residuals_f32.data() + std::size_t(r0) * HIDDEN,
                                 std::size_t(M) * HIDDEN * sizeof(float), cudaMemcpyHostToDevice, s));
      rmsnorm_to_bf16_f32(static_cast<const float*>(d_in.p), static_cast<const float*>(w.final_norm.data),
                          static_cast<__nv_bfloat16*>(d_bf16.p), M, HIDDEN, EPS, s);
      kernels::dense::head(static_cast<const __nv_bfloat16*>(d_bf16.p), M, head_mat,
                           static_cast<float*>(d_logits.p), false, s);
      CUDA_CHECK(cudaMemcpyAsync(out.data() + std::size_t(r0) * UNPADDED_VOCAB, d_logits.p,
                                 std::size_t(M) * UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
  }

  std::vector<float> eval_perturbed_layer(std::span<const std::int32_t> ids, int src_visit, int dst_visit,
                                          int tok_pos, std::span<const float> delta_vec, float scale,
                                          std::vector<float>* out_all_dst = nullptr,
                                          std::vector<float>* out_logits = nullptr) override {
    if (ids.empty()) return {};
    const int N = int(ids.size());
    if (tok_pos < 0 || tok_pos >= N) tok_pos = N - 1;
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();
    forget_state();
    parked_.clear();

    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    const int nv = st.plan.num_visits;
    const bool want_final = (dst_visit < 0 || dst_visit >= nv);
    reset_state(st, s);
    st.length = 0;

    DeviceBuffer d_delta;
    const bool do_perturb = (!delta_vec.empty() && int(delta_vec.size()) == HIDDEN && std::abs(scale) > 0.0f &&
                             src_visit >= 0 && src_visit < nv);
    if (do_perturb) {
      d_delta = DeviceBuffer(std::size_t(HIDDEN) * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(d_delta.p, delta_vec.data(), std::size_t(HIDDEN) * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
    }

    if (want_final && !taps_.p) {
      taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
    }

    std::vector<float> all_dst;
    if (out_all_dst) all_dst.assign(std::size_t(N) * HIDDEN, 0.0f);
    std::vector<float> tok_dst(HIDDEN, 0.0f);
    std::vector<std::uint16_t> chunk_taps_host;
    if (want_final) chunk_taps_host.resize(std::size_t(std::min(N, options_.prefill_chunk)) * NUM_TAPS * HIDDEN);

    int cur_chunk_pos = 0;
    PrefillHook hook;
    if (!want_final) {
      hook.on_layer_in = [&](int v, int, int, const float* hid, int T, int H, cudaStream_t stream) {
        if (v != dst_visit) return;
        if (out_all_dst) {
          CUDA_CHECK(cudaMemcpyAsync(all_dst.data() + std::size_t(cur_chunk_pos) * H, hid,
                                     std::size_t(T) * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (tok_pos >= cur_chunk_pos && tok_pos < cur_chunk_pos + T) {
          CUDA_CHECK(cudaMemcpyAsync(tok_dst.data(), hid + std::size_t(tok_pos - cur_chunk_pos) * H,
                                     std::size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
      };
    }

    const int chunk = options_.prefill_chunk;
    for (int pos = 0; pos < N; pos += chunk) {
      cur_chunk_pos = pos;
      const int T = std::min(chunk, N - pos);
      const bool is_last = (pos + T == N);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      Tensor taps;
      if (want_final) taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
      AdditivePatch ap{};
      const AdditivePatch* ap_ptr = nullptr;
      if (do_perturb && tok_pos >= pos && tok_pos < pos + T) {
        ap.visit_idx = src_visit;
        ap.tok_slot = tok_pos - pos;
        ap.d_delta_vec = static_cast<const float*>(d_delta.p);
        ap.scale = scale;
        ap_ptr = &ap;
      }
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, pos,
                     (is_last && out_logits) ? static_cast<float*>(logits_.p) : nullptr,
                     want_final ? &taps : nullptr, {}, !want_final ? &hook : nullptr, {}, nullptr, nullptr, ap_ptr);
      if (want_final) {
        CUDA_CHECK(cudaMemcpyAsync(chunk_taps_host.data(), taps_.p,
                                   std::size_t(T) * NUM_TAPS * HIDDEN * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int t = 0; t < T; ++t) {
          const int gpos = pos + t;
          if (!out_all_dst && gpos != tok_pos) continue;
          const std::uint16_t* src = chunk_taps_host.data() + (std::size_t(t) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
          float* dst = out_all_dst ? (all_dst.data() + std::size_t(gpos) * HIDDEN) : tok_dst.data();
          for (int h = 0; h < HIDDEN; ++h) dst[h] = lex_bf16_to_f32(src[h]);
        }
      }
    }
    if (out_logits) {
      out_logits->resize(UNPADDED_VOCAB);
      CUDA_CHECK(cudaMemcpyAsync(out_logits->data(), logits_.p, std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                 cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    forget_state();
    if (out_all_dst) {
      std::memcpy(tok_dst.data(), all_dst.data() + std::size_t(tok_pos) * HIDDEN, std::size_t(HIDDEN) * sizeof(float));
      *out_all_dst = std::move(all_dst);
    }
    return tok_dst;
  }

  void set_steering(const SteeringConfig& cfg) override {
    std::vector<float> bias(std::size_t(MAX_VISITS) * HIDDEN, 0.0f);
    std::vector<float> gain(std::size_t(MAX_VISITS) * HIDDEN, 0.0f);
    bool any_nonzero = false;

    const LoopPlan& rt_plan = rt_.state().plan;
    const int rt_nv = rt_plan.num_visits;
    constexpr int kLoopLen = LOOP_END - LOOP_START;

    for (const auto& spec : cfg.layers) {
      if (spec.path.empty() || std::abs(spec.strength) < 1e-6f) continue;
      SafetensorsFile sf(spec.path);
      const bool use_bias = (spec.mode == "both" || spec.mode == "bias");
      const bool use_neurons = (spec.mode == "both" || spec.mode == "neurons");
      const int v_lo = std::max(0, spec.visit_min);
      const int v_hi = std::min(rt_nv - 1, spec.visit_max);

      // Detect calibrated loop_passes from safetensors metadata (default 3) so 3-pass vectors
      // automatically align prelude, loop passes (mirroring final pass onto pass 4/5), and postlude
      // onto any active runtime loop-pass count without leaving pass 4+ or postlude unsteered!
      int file_passes = PASSES;
      if (auto it = sf.metadata().find("loop_passes"); it != sf.metadata().end()) {
        try {
          const int parsed = std::stoi(it->second);
          if (parsed >= 1 && parsed <= MAX_PASSES) file_passes = parsed;
        } catch (...) {
        }
      }
      // Preserve total loop-pass residual energy when expanding a 3P vector onto 4P/5P:
      // scale all loop visits by sqrt(file_passes / rt_passes) (~0.866x on 4P) and gently damp
      // late postlude visits (0.65x when rt_passes > file_passes) so Pass 4+ stays expressive
      // without destabilizing logits or arithmetic/JSON integrity.
      const float extra_pass_ratio =
          (rt_plan.num_passes > file_passes)
              ? std::sqrt(float(file_passes) / float(rt_plan.num_passes)) * 0.88f
              : 1.0f;
      const float postlude_ratio = (rt_plan.num_passes > file_passes) ? 0.65f : 1.0f;
      auto map_visit = [&](int rt_v, float& pass_scale) -> int {
        pass_scale = 1.0f;
        const Visit& vis = rt_plan.visits[rt_v];
        if (vis.layer < LOOP_START) return vis.layer;
        if (vis.layer < LOOP_END) {
          const int src_p = vis.pass < file_passes ? vis.pass : (file_passes - 1);
          pass_scale = extra_pass_ratio;
          return LOOP_START + src_p * kLoopLen + (vis.layer - LOOP_START);
        }
        pass_scale = postlude_ratio;
        return LOOP_START + file_passes * kLoopLen + (vis.layer - LOOP_END);
      };

      std::vector<float> file_bias;
      int bias_visits = 0;
      if (const auto* t = sf.find("steer.bias")) {
        if (t->shape.size() == 2 && t->shape[1] == HIDDEN && t->dtype == "F32") {
          bias_visits = std::min(MAX_VISITS, int(t->shape[0]));
          file_bias.resize(std::size_t(t->shape[0]) * HIDDEN);
          sf.read(*t, file_bias.data());
        }
      }

      std::vector<float> file_d;
      int d_visits = 0;
      if (const auto* t = sf.find("steer.cohen_d")) {
        if (t->shape.size() == 2 && t->shape[1] == HIDDEN && t->dtype == "F32") {
          d_visits = std::min(MAX_VISITS, int(t->shape[0]));
          file_d.resize(std::size_t(t->shape[0]) * HIDDEN);
          sf.read(*t, file_d.data());
        }
      }

      if (use_bias && !file_bias.empty()) {
        for (int v = v_lo; v <= v_hi; ++v) {
          float ps = 1.0f;
          const int src_v = map_visit(v, ps);
          if (src_v < 0 || src_v >= bias_visits) continue;
          const float scale = spec.strength * ps;
          for (int c = 0; c < HIDDEN; ++c) {
            const float val = scale * file_bias[std::size_t(src_v) * HIDDEN + c];
            if (val != 0.0f) {
              bias[std::size_t(v) * HIDDEN + c] += val;
              any_nonzero = true;
            }
          }
        }
      }

      if (use_neurons && !file_d.empty()) {
        struct Cand {
          float abs_d;
          float d;
          int v;
          int src_v;
          float ps;
          int c;
        };
        std::vector<Cand> cands;
        cands.reserve(std::size_t(std::max(0, v_hi - v_lo + 1)) * HIDDEN);
        for (int v = v_lo; v <= v_hi; ++v) {
          float ps = 1.0f;
          const int src_v = map_visit(v, ps);
          if (src_v < 0 || src_v >= d_visits) continue;
          for (int c = 0; c < HIDDEN; ++c) {
            const float dv = file_d[std::size_t(src_v) * HIDDEN + c];
            const float ad = std::abs(dv);
            if (ad > 0.25f) cands.push_back({ad, dv, v, src_v, ps, c});
          }
        }
        // Scale effective K proportionally when expanded onto 4P/5P so every pass retains full neuron density
        const int scaled_k = std::max(1, (spec.top_k * rt_plan.num_passes) / std::max(1, file_passes));
        const int k = std::max(1, std::min(scaled_k, int(cands.size())));
        if (k < int(cands.size())) {
          std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                           [](const Cand& a, const Cand& b) { return a.abs_d > b.abs_d; });
          cands.resize(k);
        }
        float max_d = 1e-6f;
        for (const auto& cd : cands) max_d = std::max(max_d, cd.abs_d);
        // When running in pure sparse "neurons" mode, rescale the selected top-K neurons' additive bias
        // to preserve causal subspace energy (clamped to 4.2x for stability) so modulating only the top
        // affect channels produces unmistakable causal leverage without touching unrelated neurons.
        float sparse_renorm = 1.0f;
        if (!use_bias && !file_bias.empty()) {
          double tot_sq = 0.0, sel_sq = 0.0;
          for (int v = v_lo; v <= v_hi; ++v) {
            float ps = 1.0f;
            const int src_v = map_visit(v, ps);
            if (src_v < 0 || src_v >= bias_visits) continue;
            for (int c = 0; c < HIDDEN; ++c) {
              const float bv = ps * file_bias[std::size_t(src_v) * HIDDEN + c];
              tot_sq += double(bv) * double(bv);
            }
          }
          for (const auto& cd : cands) {
            if (cd.src_v < bias_visits) {
              const float bv = cd.ps * file_bias[std::size_t(cd.src_v) * HIDDEN + cd.c];
              sel_sq += double(bv) * double(bv);
            }
          }
          if (sel_sq > 1e-12 && tot_sq > sel_sq) {
            sparse_renorm = float(std::min(4.0, std::sqrt(tot_sq / sel_sq)));
          }
        }
        for (const auto& cd : cands) {
          const std::size_t dst_off = std::size_t(cd.v) * HIDDEN + cd.c;
          const std::size_t src_off = std::size_t(cd.src_v) * HIDDEN + cd.c;
          const float norm_d = cd.abs_d / max_d;
          const float sgn = cd.d >= 0.0f ? 1.0f : -1.0f;
          // Targeted multiplicative neuron modulation (amplify positive affect neurons / suppress negative)
          gain[dst_off] += spec.strength * cd.ps * (use_bias ? 0.26f : 0.85f) * sgn * norm_d;
          // In pure "neurons" mode, also apply energy-compensated sparse shift ONLY on the top-K neurons!
          if (!use_bias && cd.src_v < bias_visits && !file_bias.empty()) {
            bias[dst_off] += spec.strength * cd.ps * sparse_renorm * file_bias[src_off];
          }
          any_nonzero = true;
        }
      }
    }

    // Clamp multiplicative gains to safe stability band [-0.85, +1.50]
    for (float& g : gain) g = std::max(-0.85f, std::min(1.50f, g));

    std::lock_guard<std::mutex> sl(steer_mutex_);
    steer_cfg_ = cfg;
    affect_bias_host_ = std::move(bias);
    affect_gain_host_ = std::move(gain);
    affect_active_host_ = any_nonzero;
    rebuild_combined_steering_locked(nullptr);
    steer_dirty_ = true;
  }

  SteeringConfig get_steering() const override {
    std::lock_guard<std::mutex> sl(steer_mutex_);
    return steer_cfg_;
  }

  void set_sculpt_locks(const std::vector<SculptPinSpec>& pins) override {
    std::lock_guard<std::mutex> sl(steer_mutex_);
    sculpt_locks_host_ = pins;
    rebuild_combined_steering_locked(nullptr);
    steer_dirty_ = true;
  }

  std::vector<SculptPinSpec> get_sculpt_locks() const override {
    std::lock_guard<std::mutex> sl(steer_mutex_);
    return sculpt_locks_host_;
  }

  CrownToriStatus get_crown_tori() const override {
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(mutex_));
    CUDA_CHECK(cudaSetDevice(device_));
    return rt_.get_crown_tori();
  }

  CrownToriStatus set_crown_tori(const CrownToriControl& ctrl) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    auto st = rt_.set_crown_tori(ctrl);
    if (rt_.state().crown_tori && rt_.state().crown_tori->is_deep()) {
      forget_state();
    }
    return st;
  }

  LoraStateInfo get_lora() const override {
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(mutex_));
    CUDA_CHECK(cudaSetDevice(device_));
    return rt_.get_lora();
  }

  LoraStateInfo set_lora(const LoraLoadRequest& req) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    bool recaptured = false;
    LoraStateInfo st;
    try {
      st = rt_.set_lora(req, &recaptured);
    } catch (...) {
      if (recaptured && spec_) {
        try {
          spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
        } catch (...) {
          spec_.reset();
        }
      }
      throw;
    }
    options_.lora_path = req.path;
    options_.lora_scale = req.scale;
    options_.lora_mode = req.mode;
    options_.lora_dtype = req.dtype;
    if (recaptured && spec_) {
      spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
    }
    return st;
  }

  LoraStateInfo set_lora_scale(float scale) override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    options_.lora_scale = scale;
    return rt_.set_lora_scale(scale);
  }

  LoraStateInfo clear_lora() override {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    bool recaptured = false;
    auto st = rt_.clear_lora(&recaptured);
    options_.lora_path.clear();
    if (recaptured && spec_) {
      spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
    }
    return st;
  }

  LexotomyStats set_lexotomy(const LexotomyConfig& cfg) override {
    {
      std::lock_guard<std::mutex> ll(lex_mutex_);
      lex_cfg_ = cfg;
      lex_dirty_ = true;
    }
    // If no generation is currently holding mutex_, apply immediately for sub-millisecond feedback.
    if (mutex_.try_lock()) {
      std::lock_guard<std::mutex> lk(mutex_, std::adopt_lock);
      CUDA_CHECK(cudaSetDevice(device_));
      sync_lexotomy_if_dirty();
      std::lock_guard<std::mutex> ll(lex_mutex_);
      return lex_stats_;
    }
    std::lock_guard<std::mutex> ll(lex_mutex_);
    LexotomyStats st = lex_stats_;
    st.pending = true;
    return st;
  }

  LexotomyConfig get_lexotomy() const override {
    std::lock_guard<std::mutex> ll(lex_mutex_);
    return lex_cfg_;
  }

  LexotomyStats get_lexotomy_stats() const override {
    std::lock_guard<std::mutex> ll(lex_mutex_);
    return lex_stats_;
  }

  void prefill_with_hook(std::span<const std::int32_t> ids, const PrefillHook* hook, int* out_chunk_pos = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    reset_state(st, s);
    st.length = 0;
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    for (std::size_t pos = 0; pos < ids.size(); pos += chunk) {
      const int T = int(std::min(chunk, ids.size() - pos));
      if (out_chunk_pos) *out_chunk_pos = int(pos);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(pos),
                     static_cast<float*>(logits_.p), nullptr, {}, hook);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    forget_state();
  }

  // Runs Prefiller over `ids` (resetting state first) and invokes `on_chunk_taps(chunk_start, T, taps_ptr)`
  // for every chunk. `taps_ptr` is device bf16 [T, NUM_TAPS, HIDDEN].
  void prefill_with_taps(std::span<const std::int32_t> ids,
                         const std::function<void(int, int, const __nv_bfloat16*)>& on_chunk_taps) {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    reset_state(st, s);
    st.length = 0;
    if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    for (std::size_t pos = 0; pos < ids.size(); pos += chunk) {
      const int T = int(std::min(chunk, ids.size() - pos));
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      Tensor taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(pos),
                     static_cast<float*>(logits_.p), &taps, {});
      on_chunk_taps(int(pos), T, static_cast<const __nv_bfloat16*>(taps_.p));
    }
    forget_state();
  }

  TrajectoryResult extract_trajectory(std::span<const std::int32_t> prompt_ids,
                                      std::span<const int> visits = {},
                                      bool as_fp32 = false,
                                      bool apply_steering = false) override {
    if (prompt_ids.empty()) {
      throw std::invalid_argument("extract_trajectory: prompt_ids cannot be empty");
    }
    if (int(prompt_ids.size()) > options_.max_ctx) {
      throw std::invalid_argument("extract_trajectory: prompt exceeds max_ctx (" +
                                  std::to_string(prompt_ids.size()) + " > " +
                                  std::to_string(options_.max_ctx) + ")");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();

    State& st = rt_.state();
    const LoopPlan& plan = st.plan;
    const int N = int(prompt_ids.size());
    const bool use_default_taps = visits.empty();

    TrajectoryResult res;
    res.tokens = N;
    res.hidden = HIDDEN;
    res.loop_passes = plan.num_passes;

    std::vector<int> resolved_visits;
    if (use_default_taps) {
      res.num_taps = NUM_TAPS;
      res.tap_names = {
          "D0_L5",
          "D1_L11p1",
          "D2_L17p" + std::to_string(plan.num_passes - 1),
          "D3_final",
      };
      if (as_fp32) {
        resolved_visits = {plan.tap_visits[0], plan.tap_visits[1], plan.tap_visits[2], -1};
      }
    } else {
      resolved_visits.reserve(visits.size());
      res.tap_names.reserve(visits.size());
      for (int v : visits) {
        if (v == -1 || v == plan.num_visits) {
          resolved_visits.push_back(-1);
          res.tap_names.emplace_back("D3_final");
        } else if (v >= 0 && v < plan.num_visits) {
          resolved_visits.push_back(v);
          const Visit vis = plan.visits[v];
          if (is_loop_layer(vis.layer)) {
            res.tap_names.push_back("V" + std::to_string(v) + "_L" + std::to_string(vis.layer) +
                                    "p" + std::to_string(vis.pass));
          } else {
            res.tap_names.push_back("V" + std::to_string(v) + "_L" + std::to_string(vis.layer));
          }
        } else {
          throw std::invalid_argument("extract_trajectory: visit " + std::to_string(v) +
                                      " out of range [-1, " + std::to_string(plan.num_visits) + "]");
        }
      }
      res.num_taps = int(resolved_visits.size());
    }

    const std::size_t total_elems = std::size_t(res.num_taps) * std::size_t(N) * std::size_t(HIDDEN);
    if (as_fp32) res.fp32.resize(total_elems);
    else res.bf16.resize(total_elems);

    forget_state();
    parked_.clear();
    const cudaStream_t s = rt_.stream();
    reset_state(st, s);
    st.length = 0;

    struct SteerSuppressGuard {
      void*& steer_ptr;
      void* saved_steer;
      void*& ablate_ptr;
      void* saved_ablate;
      ~SteerSuppressGuard() {
        steer_ptr = saved_steer;
        ablate_ptr = saved_ablate;
      }
    } steer_guard{st.steer_flag.data, st.steer_flag.data, st.ablate_count.data, st.ablate_count.data};
    if (!apply_steering) {
      st.steer_flag.data = nullptr;
      st.ablate_count.data = nullptr;
    }

    const int chunk = options_.prefill_chunk;
    const int chunk_cap = std::min(N, chunk);

    try {
      if (use_default_taps && !as_fp32) {
        if (!taps_.p) taps_ = DeviceBuffer(std::size_t(chunk) * NUM_TAPS * HIDDEN * 2);
        std::vector<std::uint16_t> chunk_host(std::size_t(chunk_cap) * NUM_TAPS * HIDDEN);
        for (int pos = 0; pos < N; pos += chunk) {
          const int T = std::min(chunk, N - pos);
          CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt_ids.data() + pos,
                                     std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
          Tensor taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
          prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, pos,
                         /*logits=*/nullptr, &taps, {});
          CUDA_CHECK(cudaMemcpyAsync(chunk_host.data(), taps_.p,
                                     std::size_t(T) * NUM_TAPS * HIDDEN * sizeof(std::uint16_t),
                                     cudaMemcpyDeviceToHost, s));
          CUDA_CHECK(cudaStreamSynchronize(s));
          for (int d = 0; d < NUM_TAPS; ++d) {
            std::uint16_t* dst_tap =
                res.bf16.data() + (std::size_t(d) * std::size_t(N) + std::size_t(pos)) * HIDDEN;
            for (int t = 0; t < T; ++t) {
              const std::uint16_t* src = chunk_host.data() + (std::size_t(t) * NUM_TAPS + std::size_t(d)) * HIDDEN;
              std::memcpy(dst_tap + std::size_t(t) * HIDDEN, src, std::size_t(HIDDEN) * sizeof(std::uint16_t));
            }
          }
        }
      } else {
        std::vector<int> visit_to_uid(std::size_t(plan.num_visits), -1);
        int num_unique_visits = 0;
        bool need_final = false;
        for (int v : resolved_visits) {
          if (v < 0) {
            need_final = true;
          } else if (visit_to_uid[std::size_t(v)] < 0) {
            visit_to_uid[std::size_t(v)] = num_unique_visits++;
          }
        }

        std::vector<float> chunk_f32(std::size_t(num_unique_visits) * std::size_t(chunk_cap) * HIDDEN);
        std::vector<std::uint16_t> chunk_taps_host;
        if (need_final) {
          if (!taps_.p) taps_ = DeviceBuffer(std::size_t(chunk) * NUM_TAPS * HIDDEN * 2);
          chunk_taps_host.resize(std::size_t(chunk_cap) * NUM_TAPS * HIDDEN);
        }

        PrefillHook hook;
        if (num_unique_visits > 0) {
          hook.on_layer_in = [&](int v, int /*l*/, int /*p*/, const float* hid, int T, int H, cudaStream_t stream) {
            if (v >= 0 && v < plan.num_visits) {
              const int uid = visit_to_uid[std::size_t(v)];
              if (uid >= 0) {
                float* dst = chunk_f32.data() + std::size_t(uid) * std::size_t(chunk_cap) * HIDDEN;
                CUDA_CHECK(cudaMemcpyAsync(dst, hid, std::size_t(T) * std::size_t(H) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
              }
            }
          };
        }

        for (int pos = 0; pos < N; pos += chunk) {
          const int T = std::min(chunk, N - pos);
          CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt_ids.data() + pos,
                                     std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
          Tensor taps;
          if (need_final) taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
          prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, pos,
                         /*logits=*/nullptr, need_final ? &taps : nullptr, {},
                         num_unique_visits > 0 ? &hook : nullptr);
          if (need_final) {
            CUDA_CHECK(cudaMemcpyAsync(chunk_taps_host.data(), taps_.p,
                                       std::size_t(T) * NUM_TAPS * HIDDEN * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost, s));
          }
          CUDA_CHECK(cudaStreamSynchronize(s));

          for (int slot = 0; slot < res.num_taps; ++slot) {
            const int v = resolved_visits[std::size_t(slot)];
            const std::size_t dst_base = (std::size_t(slot) * std::size_t(N) + std::size_t(pos)) * HIDDEN;
            if (v < 0) {
              for (int t = 0; t < T; ++t) {
                const std::uint16_t* src =
                    chunk_taps_host.data() + (std::size_t(t) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
                if (as_fp32) {
                  float* dst = res.fp32.data() + dst_base + std::size_t(t) * HIDDEN;
                  for (int h = 0; h < HIDDEN; ++h) dst[h] = lex_bf16_to_f32(src[h]);
                } else {
                  std::uint16_t* dst = res.bf16.data() + dst_base + std::size_t(t) * HIDDEN;
                  std::memcpy(dst, src, std::size_t(HIDDEN) * sizeof(std::uint16_t));
                }
              }
            } else {
              const int uid = visit_to_uid[std::size_t(v)];
              const float* src_base = chunk_f32.data() + std::size_t(uid) * std::size_t(chunk_cap) * HIDDEN;
              if (as_fp32) {
                std::memcpy(res.fp32.data() + dst_base, src_base, std::size_t(T) * HIDDEN * sizeof(float));
              } else {
                std::uint16_t* dst = res.bf16.data() + dst_base;
                const std::size_t elems = std::size_t(T) * HIDDEN;
                for (std::size_t e = 0; e < elems; ++e) dst[e] = lex_f32_to_bf16(src_base[e]);
              }
            }
          }
        }
      }
    } catch (...) {
      forget_state();
      throw;
    }

    forget_state();
    return res;
  }

  PeakDecodeResult decode_patchscope(std::span<const std::int32_t> prefix_ids,
                                     std::int32_t placeholder_id,
                                     std::span<const std::int32_t> suffix_ids,
                                     std::span<const float> residual_vec,
                                     int inject_block,
                                     int max_new_tokens,
                                     float patch_scale,
                                     float patch_blend,
                                     std::span<const std::int32_t> stop_ids,
                                     std::int32_t newline_id = -1,
                                     std::int32_t think_open_id = -1) override {
    PeakDecodeResult res{};
    if (int(residual_vec.size()) != HIDDEN || prefix_ids.empty() || max_new_tokens <= 0) {
      return res;
    }
    const int P = int(prefix_ids.size());
    const int S = int(suffix_ids.size());
    const int total_needed = P + 1 + S + max_new_tokens;
    if (total_needed > options_.max_ctx) {
      throw std::invalid_argument("decode_patchscope: prompt exceeds max_ctx (" + std::to_string(total_needed) +
                                  " > " + std::to_string(options_.max_ctx) + ")");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();

    State& st = rt_.state();
    const cudaStream_t stream = rt_.stream();
    if (!patch_vec_.p) patch_vec_ = DeviceBuffer(std::size_t(HIDDEN) * sizeof(float));

    // Normalize residual vector to exact unit-RMS so RMS matching in patch_resid_rms_matched_f32 stays exact.
    std::vector<float> unit_v(std::size_t(HIDDEN), 0.0f);
    double sq = 0.0;
    for (int i = 0; i < HIDDEN; ++i) {
      const float v = std::isfinite(residual_vec[std::size_t(i)]) ? residual_vec[std::size_t(i)] : 0.0f;
      unit_v[std::size_t(i)] = v;
      sq += double(v) * double(v);
    }
    const float rms = std::sqrt(float(sq / double(HIDDEN)) + 1e-8f);
    const float inv_rms = 1.0f / rms;
    for (int i = 0; i < HIDDEN; ++i) unit_v[std::size_t(i)] *= inv_rms;
    CUDA_CHECK(cudaMemcpyAsync(patch_vec_.p, unit_v.data(), std::size_t(HIDDEN) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    // RAII guard: suppress live ITAP/ITOK tap emission & both additive steering and directional ablation
    // (host pointers for prefill AND device flags for CUDA-graph width-1 decode!).
    std::int32_t saved_steer_flag = 0;
    std::int32_t saved_ablate_count = 0;
    {
      std::lock_guard<std::mutex> sl(steer_mutex_);
      saved_steer_flag = steer_active_host_;
      saved_ablate_count = ablate_count_host_;
    }
    struct ProbeGuard {
      bool& sup_tap;
      bool prev_tap;
      void*& steer_ptr;
      void* prev_steer_ptr;
      void* dev_flag;
      std::int32_t prev_flag;
      void*& ablate_ptr;
      void* prev_ablate_ptr;
      void* dev_ablate;
      std::int32_t prev_ablate;
      cudaStream_t stream;
      ProbeGuard(bool& t, void*& sp, std::int32_t flag, void*& ap, std::int32_t acnt, cudaStream_t s)
          : sup_tap(t),
            prev_tap(t),
            steer_ptr(sp),
            prev_steer_ptr(sp),
            dev_flag(sp),
            prev_flag(flag),
            ablate_ptr(ap),
            prev_ablate_ptr(ap),
            dev_ablate(ap),
            prev_ablate(acnt),
            stream(s) {
        sup_tap = true;
        steer_ptr = nullptr;
        ablate_ptr = nullptr;
        const std::int32_t zero = 0;
        if (dev_flag && prev_flag != 0) {
          CUDA_CHECK(cudaMemcpyAsync(dev_flag, &zero, sizeof(zero), cudaMemcpyHostToDevice, stream));
        }
        if (dev_ablate && prev_ablate != 0) {
          CUDA_CHECK(cudaMemcpyAsync(dev_ablate, &zero, sizeof(zero), cudaMemcpyHostToDevice, stream));
        }
      }
      ~ProbeGuard() {
        sup_tap = prev_tap;
        steer_ptr = prev_steer_ptr;
        ablate_ptr = prev_ablate_ptr;
        if (dev_flag && prev_flag != 0) {
          (void)cudaMemcpyAsync(dev_flag, &prev_flag, sizeof(prev_flag), cudaMemcpyHostToDevice, stream);
        }
        if (dev_ablate && prev_ablate != 0) {
          (void)cudaMemcpyAsync(dev_ablate, &prev_ablate, sizeof(prev_ablate), cudaMemcpyHostToDevice, stream);
        }
      }
    } guard(suppress_taps_, st.steer_flag.data, saved_steer_flag, st.ablate_count.data, saved_ablate_count, stream);

    const bool deep_crown = st.crown_tori && st.crown_tori->is_deep();
    const bool can_reuse = !st.kv_field_state && !deep_crown;
    const std::size_t chunk = std::size_t(options_.prefill_chunk);

    try {
      const auto tp0 = std::chrono::steady_clock::now();
      if (can_reuse) {
        const bool ckpt_match =
            checkpoint_ids_.size() == prefix_ids.size() &&
            std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), prefix_ids.begin());
        if (ckpt_match) {
          if (tokens_in_state_ != checkpoint_ids_) {
            restore_checkpoint();
          }
          st.length = P;
          res.reused_prefix = true;
        } else {
          GenerateStats pstats{};
          prefill(prefix_ids, {}, {}, pstats);
          if (checkpoint_ids_ != tokens_in_state_) save_checkpoint();
          res.reused_prefix = (pstats.reused_tokens == P);
        }
      } else {
        forget_state();
        reset_state(st, stream);
        st.length = 0;
        for (int pos = 0; pos < P; pos += int(chunk)) {
          const int T = std::min<int>(int(chunk), P - pos);
          CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prefix_ids.data() + pos,
                                     std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
          prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, pos, nullptr, nullptr);
        }
        res.reused_prefix = false;
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      res.prefill_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

      const auto td0 = std::chrono::steady_clock::now();
      ResidualPatch patch{};
      patch.block_idx = std::clamp(inject_block, -1, st.plan.num_visits - 1);
      patch.tok_slot = 0;
      patch.d_unit_vec = static_cast<const float*>(patch_vec_.p);
      patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
      patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);
      res.inject_block = patch.block_idx;

      // 1. Run single patched placeholder token at position P
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, &placeholder_id, sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), 1, P,
                     S == 0 ? static_cast<float*>(logits_.p) : nullptr,
                     /*taps=*/nullptr, {}, nullptr, {}, nullptr, &patch);

      // 2. Run suffix tokens after the patched token
      int cur_pos = P + 1;
      for (int spos = 0; spos < S; spos += int(chunk)) {
        const int T = std::min<int>(int(chunk), S - spos);
        const bool is_last = (spos + T == S);
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, suffix_ids.data() + spos,
                                   std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, cur_pos,
                       is_last ? static_cast<float*>(logits_.p) : nullptr, nullptr);
        cur_pos += T;
      }

      // 3. Greedy decode (banning thinking-open tag, stopping on stop_ids or newline)
      const bool ban_think = (think_open_id >= 0 && think_open_id < UNPADDED_VOCAB);
      if (ban_think) {
        const float ban_val = -1e9f;
        CUDA_CHECK(cudaMemcpyAsync(bias_ids_.p, &think_open_id, sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bias_vals_.p, &ban_val, sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      head::SamplingParams greedy_params{};
      greedy_params.temperature = 0.0f;
      head::SamplerRng greedy_rng{};
      auto pick_greedy = [&](float* lg_dev) -> std::int32_t {
        if (ban_think) {
          head::apply_logit_bias(lg_dev, UNPADDED_VOCAB, static_cast<const std::int32_t*>(bias_ids_.p),
                                 static_cast<const float*>(bias_vals_.p), 1, stream);
        }
        head::sample(lg_dev, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, greedy_params, greedy_rng,
                     static_cast<std::int32_t*>(token_.p), stream);
        CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), token_.p, sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return *static_cast<const std::int32_t*>(host_token_.data());
      };
      auto is_stop = [&](std::int32_t tok) {
        return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
      };

      std::int32_t next_tok = pick_greedy(static_cast<float*>(logits_.p));
      res.token_ids.reserve(std::size_t(max_new_tokens));
      for (int step = 0; step < max_new_tokens; ++step) {
        if (is_stop(next_tok) || (newline_id >= 0 && next_tok == newline_id && !res.token_ids.empty())) {
          break;
        }
        res.token_ids.push_back(next_tok);
        if (step + 1 >= max_new_tokens) break;
        const float* lg = rt_.decode_logits(next_tok, cur_pos);
        ++cur_pos;
        next_tok = pick_greedy(const_cast<float*>(lg));
      }

      // Restore cached prefix checkpoint so subsequent hover probes reuse KV in <1 ms.
      if (can_reuse) {
        restore_checkpoint();
        st.length = P;
        CUDA_CHECK(cudaStreamSynchronize(stream));
      } else {
        forget_state();
      }
      res.decode_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    } catch (...) {
      forget_state();
      throw;
    }
    return res;
  }

 private:
  EngineGenerator(const RuntimeOptions& options, std::unique_ptr<Runtime> runtime)
      : options_(options),
        runtime_(std::move(runtime)),
        rt_(*runtime_),
        prefiller_(rt_.weights(), rt_.ablation(), options.prefill_chunk, rt_.stream()),
        chunk_tokens_(std::size_t(options.prefill_chunk) * sizeof(std::int32_t)),
        logits_(std::size_t(UNPADDED_VOCAB) * sizeof(float)),
        token_(sizeof(std::int32_t)),
        pen_history_(1024 * sizeof(std::int32_t)),
        bias_ids_(1024 * sizeof(std::int32_t)),
        bias_vals_(1024 * sizeof(float)),
        live_temp_(sizeof(head::LiveTempState)),
        host_token_(sizeof(std::int32_t)) {
    if (options.prefill_chunk < 1) throw std::invalid_argument("prefill_chunk must be positive");
    CUDA_CHECK(cudaGetDevice(&device_));
    if (options.spec) {
      const int dctx = std::min(options.max_ctx, std::max(16, options.draft_ctx));
      drafter_ = std::make_unique<Drafter>(options.model_dir, rt_.weights(), dctx, rt_.stream(),
                                           Drafter::SHORTLIST_ROWS, options.spec_tree);
      drafter_->capture();
      taps_ = DeviceBuffer(std::size_t(options.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
      spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
    }
    if (!options.tap_socket.empty()) {
      tap_streamer_ = std::make_unique<TapStreamer>(options.tap_socket, options.tap_all_visits);
      if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
      if (options.tap_all_visits) {
        extra_taps_ = DeviceBuffer(std::size_t(options.prefill_chunk) * NUM_EXTRA_TAPS * HIDDEN * 2);
      }
    }
    // checkpoint layout: target state | drafter context | last prompt logits
    checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
    checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
    checkpoint_ = DeviceBuffer(checkpoint_logits_ + logits_.bytes);
    if (options.kv_field && options.field_recall_slots > 0) {
      const int nf = rt_.state().plan.num_full_visits;
      rehydrate_cap_ = std::min(options.prefill_chunk, 512);
      rehydrate_k_ = DeviceBuffer(std::size_t(nf) * rehydrate_cap_ * KV_DIM * sizeof(__nv_bfloat16));
      rehydrate_v_ = DeviceBuffer(std::size_t(nf) * rehydrate_cap_ * KV_DIM * sizeof(__nv_bfloat16));
      rehydrate_tokens_ = DeviceBuffer(std::size_t(rehydrate_cap_) * sizeof(std::int32_t));
      rehydrate_logits_ = DeviceBuffer(std::size_t(UNPADDED_VOCAB) * sizeof(float));
    }
    // the vision tower's weights are resident: loaded before the park budget below is measured
    if (options.vision) vision_ = std::make_unique<VisionEncoder>(options.model_dir, rt_.stream());
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    if (options.kv_field) {
      park_budget_ = 0;  // fixed-memory field mode uses prompt checkpoints without linear-KV parking
    } else if (options.park_mb < 0) {  // leave room for the workspaces a long prefill adds later
      std::size_t free = 0, total = 0;
      CUDA_CHECK(cudaMemGetInfo(&free, &total));
      park_budget_ = std::min<std::size_t>(3072, std::max<std::size_t>(free >> 20, 4096) - 4096) << 20;
    } else {
      park_budget_ = std::size_t(options.park_mb) << 20;
    }
    if (!options.steering.empty() && std::abs(options.steering_strength) > 1e-6f) {
      SteeringConfig sc;
      SteeringLayerSpec sp;
      sp.path = options.steering.string();
      sp.strength = options.steering_strength;
      sc.layers.push_back(std::move(sp));
      set_steering(sc);
      sync_steering_if_dirty();
    }
    if (!options.audio_adapter.empty()) {
      set_bus_adapter(options.audio_adapter.string(), options.audio_encoder.string());
    }
    // parked conversations are best-effort: a device allocation that fails releases them and retries
    release_hook_ = add_release_hook([this] { return release_parked(); });
  }

 public:
  GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    const std::span<const std::int32_t> prompt = full_prompt.ids;
    if (prompt.empty()) throw std::invalid_argument("prompt is empty");
    const int n = int(prompt.size());
    const int image_tokens = check_images(full_prompt);
    if (!sampling.forced.empty()) max_new_tokens = std::min(max_new_tokens, int(sampling.forced.size()));
    // a verify call writes up to max(verify widths) positions
    const int reserve = drafter_ ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    if (n + std::int64_t(max_new_tokens) + reserve > options_.max_ctx) {
      max_new_tokens = options_.max_ctx - n - reserve;
      if (max_new_tokens <= 0)
        throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                    std::to_string(options_.max_ctx));
    }
    GenerateStats stats;
    head::SamplerRng rng;
    rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    std::lock_guard<std::mutex> lock(mutex_);
    // Scheduler calls generate() on a worker thread whose default CUDA device is 0 (which may be the sidecar GPU
    // when CUDA_DEVICE_ORDER=PCI_BUS_ID). Always bind the thread to the primary GPU where Runtime lives!
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();

    auto t = std::chrono::steady_clock::now();
    try {
      const bool emit_taps = tap_streamer_ != nullptr && !suppress_taps_;
      if (emit_taps && !prompt.empty()) {
        const std::size_t tail = prompt.size() > 64 ? 64 : prompt.size();
        tap_streamer_->emit_tokens(TapPhase::Prefill, n, prompt.subspan(prompt.size() - tail, tail));
      }
      prefill(prompt, full_prompt.images, full_prompt.patches, stats);
      stats.prompt_tokens = n;
      stats.image_tokens = image_tokens;
      std::function<bool(std::span<const std::int32_t>)> tap_on_tokens =
          emit_taps
              ? std::function<bool(std::span<const std::int32_t>)>([&](std::span<const std::int32_t> toks) {
                  if (!toks.empty() && !suppress_taps_)
                    tap_streamer_->emit_tokens(TapPhase::Decode, int(tokens_in_state_.size()), toks);
                  return on_tokens(toks);
                })
              : on_tokens;
      bool has_logit_biases = false;
      {
        std::lock_guard<std::mutex> lk(logit_bias_mutex_);
        has_logit_biases = !logit_bias_ids_.empty();
      }
      const bool explicit_penalties =
          sampling.forced.empty() &&
          (has_logit_biases || sampling.repetition_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
           sampling.presence_penalty != 0.0f || sampling.dry_multiplier > 0.0f);
      PhaseTracker init_phase;
      init_phase.observe_span(prompt);
      if (explicit_penalties) {
        std::vector<std::int32_t> gen_tokens;
        decode_penalized(false, 0, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, t, gen_tokens, false,
                         init_phase);
      } else if (spec_) {
        std::int32_t token = sample(static_cast<const float*>(logits_.p), sampling, rng, init_phase.in_thinking, 0.f);
        if (!sampling.forced.empty()) token = sampling.forced[0];
        stats.prefill_seconds = seconds_since(t);
        t = std::chrono::steady_clock::now();
        if (max_new_tokens > 0) {
          drafter_->set_seed(rng.seed);
          SpecLoop::EscapeState escape;
          spec_->generate(token, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, tokens_in_state_,
                          suppress_taps_ ? nullptr : tap_streamer_.get(), &escape);
          if (escape.think_budget_hit && !sampling.think_close_ids.empty() &&
              stats.generated_tokens < max_new_tokens) {
            // Gracefully close thinking by injecting think_close_ids and resuming full-speed spec decode!
            auto feed_one = [&](std::int32_t tid) -> const float* {
              const int pos = int(tokens_in_state_.size());
              const float* lg = rt_.decode_logits(tid, pos);
              drafter_->commit(static_cast<const __nv_bfloat16*>(rt_.buffers(1).taps.data), 1, pos);
              tokens_in_state_.push_back(tid);
              return lg;
            };
            const float* cur_lg = feed_one(escape.anchor);
            bool keep_going = true;
            for (std::int32_t ct : sampling.think_close_ids) {
              if (stats.generated_tokens >= max_new_tokens) { keep_going = false; break; }
              const std::int32_t out1[1] = {ct};
              stats.generated_tokens += 1;
              if (!tap_on_tokens(out1)) { keep_going = false; break; }
              drafter_->note_tokens(out1);
              cur_lg = feed_one(ct);
            }
            if (keep_going && stats.generated_tokens < max_new_tokens) {
              Sampling ans_smp = sampling;
              ans_smp.max_think_tokens = -1;
              ans_smp.think_close_ids.clear();
              const std::int32_t ans_tok = sample(cur_lg, ans_smp, rng, /*in_thinking=*/false, 0.f);
              GenerateStats ans_stats{};
              SpecLoop::EscapeState ans_escape;
              spec_->generate(ans_tok, max_new_tokens - stats.generated_tokens, ans_smp, rng, stop_ids,
                              tap_on_tokens, ans_stats, tokens_in_state_,
                              suppress_taps_ ? nullptr : tap_streamer_.get(), &ans_escape);
              stats.generated_tokens += ans_stats.generated_tokens;
              stats.spec_rounds += ans_stats.spec_rounds;
              stats.spec_accepted += ans_stats.spec_accepted;
              if (ans_escape.triggered && stats.generated_tokens < max_new_tokens) {
                PhaseTracker esc_phase;
                esc_phase.in_thinking = false;
                decode_penalized(true, ans_escape.anchor, max_new_tokens - stats.generated_tokens, ans_smp, rng,
                                 stop_ids, tap_on_tokens, stats, t, ans_escape.generated, true, esc_phase);
              }
            }
          } else if (escape.triggered && stats.generated_tokens < max_new_tokens) {
            PhaseTracker esc_phase = init_phase;
            esc_phase.observe_span(escape.generated);
            decode_penalized(true, escape.anchor, max_new_tokens - stats.generated_tokens, sampling, rng, stop_ids,
                             tap_on_tokens, stats, t, escape.generated, true, esc_phase);
          }
        }
      } else {
        decode(n, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, t, init_phase);
      }
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
      if (tap_streamer_ && !suppress_taps_) tap_streamer_->emit_idle(int(tokens_in_state_.size()));
    } catch (...) {
      forget_state();
      throw;
    }
    stats.decode_seconds = seconds_since(t);
    return stats;
  }

  GenerateStats generate_branch(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                                std::span<const std::int32_t> stop_ids, const BranchSteerOptions& branch_opts,
                                const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    const std::span<const std::int32_t> prompt = full_prompt.ids;
    if (prompt.empty()) throw std::invalid_argument("branch prompt is empty");
    const int n = int(prompt.size());
    const int image_tokens = check_images(full_prompt);
    const int reserve = drafter_ ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    if (n + std::int64_t(max_new_tokens) + reserve > options_.max_ctx) {
      max_new_tokens = options_.max_ctx - n - reserve;
      if (max_new_tokens <= 0)
        throw std::invalid_argument("branch prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                    std::to_string(options_.max_ctx));
    }

    GenerateStats stats;
    head::SamplerRng rng;
    rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_lexotomy_if_dirty();

    // RAII guard: ALWAYS restore tap suppression and base steering (Affect Lab + locked sculpt pins) on exit,
    // and invalidate KV cache so temporary unlocked branch pins never leak into future requests.
    struct BranchGuard {
      EngineGenerator* self = nullptr;
      bool prev_suppress = false;
      bool need_restore_base = false;
      ~BranchGuard() {
        if (!self) return;
        self->suppress_taps_ = prev_suppress;
        if (need_restore_base) {
          self->upload_steering_profile(/*extra_pins=*/nullptr, /*invalidate_cache=*/true);
        }
      }
    } guard{this, suppress_taps_, !branch_opts.branch_pins.empty()};

    auto t = std::chrono::steady_clock::now();
    try {
      // 1. Ensure base steering (Affect Lab + global locked sculpt pins) is loaded on GPU
      upload_steering_profile(/*extra_pins=*/nullptr, /*invalidate_cache=*/true);

      State& st = rt_.state();
      const cudaStream_t stream = rt_.stream();
      reset_state(st, stream);
      if (drafter_) drafter_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      st.length = 0;

      // 2. Prefill prefix tokens [0 .. n-2] cleanly under base steering with prefill ITAP suppressed
      // (CRITICAL: emitting prefill ITAP packets at pos <= m_lastIngestedPos would wipe the desktop prefix!)
      suppress_taps_ = branch_opts.suppress_prefill_taps;
      const int chunk = options_.prefill_chunk;
      const int pre_end = std::max(0, n - 1);
      auto run_prefill_span = [&](int seg_start, int seg_end, bool want_last_logits) {
        int s = seg_start;
        while (s < seg_end) {
          int max_t = std::min(chunk, seg_end - s);
          if (st.kv_field_state) {
            KvField& field = *st.kv_field_state;
            const int live_cap = field.config().live_cap;
            const int keep_win = field.config().window_keep;
            const int max_step = std::max(1, live_cap - keep_win);
            int live_len = s - int(field.ctrl_host().live_pos0);
            if (live_len + std::min(max_t, max_step) > live_cap) {
              field.absorb(st, s, keep_win, stream);
              live_len = s - int(field.ctrl_host().live_pos0);
            }
            max_t = std::min(max_t, std::max(1, live_cap - live_len));
          }
          const int T = max_t;
          const bool is_last = want_last_logits && (s + T == seg_end);
          CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt.data() + s, std::size_t(T) * sizeof(std::int32_t),
                                     cudaMemcpyHostToDevice, stream));
          Tensor taps;
          const bool need_taps = drafter_ != nullptr;
          if (need_taps) taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
          prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, s,
                         is_last ? static_cast<float*>(logits_.p) : nullptr,
                         need_taps ? &taps : nullptr);
          if (drafter_) {
            drafter_->note_tokens(prompt.subspan(std::size_t(s), std::size_t(T)));
            drafter_->commit(taps, s);
          }
          s += T;
        }
      };

      if (pre_end > 0) {
        run_prefill_span(0, pre_end, /*want_last_logits=*/false);
      }

      // 3. Apply sculpted branch_pins at exact paused token `n - 1` WITHOUT resetting KV state!
      if (!branch_opts.branch_pins.empty()) {
        upload_steering_profile(&branch_opts.branch_pins, /*invalidate_cache=*/false);
      }
      run_prefill_span(n - 1, n, /*want_last_logits=*/true);
      tokens_in_state_.assign(prompt.begin(), prompt.end());
      st.length = n;
      if (st.kv_field_state) {
        st.kv_field_state->orbital().ingest(prompt, 0, field_turn_id_++);
      }

      // 4. In impulse mode, release temporary branch_pins immediately after the paused branch token!
      if (branch_opts.impulse_only && !branch_opts.branch_pins.empty()) {
        upload_steering_profile(/*extra_pins=*/nullptr, /*invalidate_cache=*/false);
      }

      // 5. Re-enable live ITAP/ITOK emission for forked decode tokens starting at pos = n (= branch_pos + 1)!
      suppress_taps_ = false;
      const bool emit_taps = tap_streamer_ != nullptr;
      if (emit_taps && !branch_opts.divider_tokens.empty()) {
        tap_streamer_->emit_tokens(TapPhase::Decode, n, branch_opts.divider_tokens);
      }
      stats.prompt_tokens = n;
      stats.image_tokens = image_tokens;
      std::function<bool(std::span<const std::int32_t>)> tap_on_tokens =
          emit_taps
              ? std::function<bool(std::span<const std::int32_t>)>([&](std::span<const std::int32_t> toks) {
                  if (!toks.empty() && !suppress_taps_)
                    tap_streamer_->emit_tokens(TapPhase::Decode, int(tokens_in_state_.size()), toks);
                  return on_tokens(toks);
                })
              : on_tokens;
      bool has_logit_biases = false;
      {
        std::lock_guard<std::mutex> lk(logit_bias_mutex_);
        has_logit_biases = !logit_bias_ids_.empty();
      }
      const bool explicit_penalties =
          sampling.forced.empty() &&
          (has_logit_biases || sampling.repetition_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
           sampling.presence_penalty != 0.0f || sampling.dry_multiplier > 0.0f);
      PhaseTracker init_phase;
      init_phase.observe_span(prompt);
      if (explicit_penalties) {
        std::vector<std::int32_t> gen_tokens;
        decode_penalized(false, 0, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, t, gen_tokens, false,
                         init_phase);
      } else if (spec_) {
        std::int32_t token = sample(static_cast<const float*>(logits_.p), sampling, rng, init_phase.in_thinking, 0.f);
        stats.prefill_seconds = seconds_since(t);
        t = std::chrono::steady_clock::now();
        if (max_new_tokens > 0) {
          drafter_->set_seed(rng.seed);
          SpecLoop::EscapeState escape;
          spec_->generate(token, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, tokens_in_state_,
                          tap_streamer_.get(), &escape);
          if (escape.triggered && stats.generated_tokens < max_new_tokens) {
            PhaseTracker esc_phase = init_phase;
            esc_phase.observe_span(escape.generated);
            decode_penalized(true, escape.anchor, max_new_tokens - stats.generated_tokens, sampling, rng, stop_ids,
                             tap_on_tokens, stats, t, escape.generated, true, esc_phase);
          }
        }
      } else {
        decode(n, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, t, init_phase);
      }
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
      if (tap_streamer_) tap_streamer_->emit_idle(int(tokens_in_state_.size()));
    } catch (...) {
      forget_state();
      throw;
    }
    stats.decode_seconds = seconds_since(t);
    return stats;
  }

  DecisionBatchResult score_decision_batch(const Prompt& prefix,
                                           const std::vector<DecisionQuestionTokens>& questions,
                                           bool reuse_prefix = true) override {
    if (questions.empty()) {
      throw std::invalid_argument("score_decision_batch: questions must not be empty");
    }
    const std::size_t P = prefix.ids.size();
    (void)check_images(prefix);
    for (std::size_t i = 0; i < questions.size(); ++i) {
      const std::size_t total_len = P + questions[i].suffix_tokens.size();
      if (total_len < 1) {
        throw std::invalid_argument("score_decision_batch: empty prompt for question " +
                                    std::to_string(i));
      }
      if (int(total_len) > options_.max_ctx) {
        throw std::invalid_argument("score_decision_batch: question " + std::to_string(i) +
                                    " exceeds max_ctx (" + std::to_string(total_len) + " > " +
                                    std::to_string(options_.max_ctx) + ")");
      }
    }

    auto extract_logits = [&](const float* lg,
                              const std::vector<std::vector<std::int32_t>>& opt_ids)
        -> DecisionQuestionLogits {
      DecisionQuestionLogits out;
      float mx = lg[0];
      for (int v = 1; v < UNPADDED_VOCAB; ++v) {
        if (lg[v] > mx) mx = lg[v];
      }
      double sum = 0.0;
      for (int v = 0; v < UNPADDED_VOCAB; ++v) {
        sum += std::exp(static_cast<double>(lg[v] - mx));
      }
      out.full_logsumexp =
          static_cast<float>(static_cast<double>(mx) + std::log(std::max(sum, 1e-300)));
      out.option_logits.resize(opt_ids.size(), -1e30f);
      for (std::size_t k = 0; k < opt_ids.size(); ++k) {
        double omx = -std::numeric_limits<double>::infinity();
        for (std::int32_t tid : opt_ids[k]) {
          if (tid >= 0 && tid < UNPADDED_VOCAB) omx = std::max(omx, static_cast<double>(lg[tid]));
        }
        if (std::isfinite(omx)) {
          double osum = 0.0;
          for (std::int32_t tid : opt_ids[k]) {
            if (tid >= 0 && tid < UNPADDED_VOCAB) {
              osum += std::exp(static_cast<double>(lg[tid]) - omx);
            }
          }
          out.option_logits[k] = static_cast<float>(omx + std::log(std::max(osum, 1e-300)));
        }
      }
      return out;
    };

    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();

    DecisionBatchResult res;
    res.prefix_tokens = int(P);
    res.loop_passes = rt_.loop_passes();
    res.questions.resize(questions.size());

    State& st = rt_.state();
    const cudaStream_t stream = rt_.stream();
    std::vector<float> host_logits(static_cast<std::size_t>(UNPADDED_VOCAB));
    const bool deep_crown = st.crown_tori && st.crown_tori->is_deep();
    const bool can_reuse = reuse_prefix && P > 0 && !st.kv_field_state && !deep_crown;

    try {
      if (can_reuse) {
        const auto tp0 = std::chrono::steady_clock::now();
        GenerateStats pstats{};
        prefill(prefix.ids, prefix.images, prefix.patches, pstats);
        if (checkpoint_ids_ != tokens_in_state_) save_checkpoint();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        res.reused_prefix_tokens = pstats.reused_tokens;
        res.prefix_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        const auto tq0 = std::chrono::steady_clock::now();
        const std::size_t chunk = std::size_t(options_.prefill_chunk);
        for (std::size_t i = 0; i < questions.size(); ++i) {
          if (i > 0) restore_checkpoint();
          st.length = int(P);
          const auto& suf = questions[i].suffix_tokens;
          if (!suf.empty()) {
            for (std::size_t off = 0; off < suf.size(); off += chunk) {
              const int T = int(std::min(chunk, suf.size() - off));
              CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, suf.data() + off,
                                         std::size_t(T) * sizeof(std::int32_t),
                                         cudaMemcpyHostToDevice, stream));
              prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T,
                             int(P + off), static_cast<float*>(logits_.p), nullptr, {}, nullptr, {});
            }
          }
          CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), logits_.p,
                                     std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          res.questions[i] = extract_logits(host_logits.data(), questions[i].option_token_ids);
          res.question_tokens += int(suf.size());
        }
        res.questions_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();

        // Leave KV/sliding/conv/drafter state cleanly restored at `P` for instant reuse!
        restore_checkpoint();
        st.length = int(P);
        CUDA_CHECK(cudaStreamSynchronize(stream));
      } else {
        const auto tq0 = std::chrono::steady_clock::now();
        std::vector<std::int32_t> full;
        for (std::size_t i = 0; i < questions.size(); ++i) {
          forget_state();
          full.clear();
          full.reserve(P + questions[i].suffix_tokens.size());
          full.insert(full.end(), prefix.ids.begin(), prefix.ids.end());
          full.insert(full.end(), questions[i].suffix_tokens.begin(),
                      questions[i].suffix_tokens.end());
          GenerateStats pstats{};
          prefill(full, prefix.images, prefix.patches, pstats);
          CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), logits_.p,
                                     std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          res.questions[i] = extract_logits(host_logits.data(), questions[i].option_token_ids);
          res.question_tokens += int(questions[i].suffix_tokens.size());
        }
        res.questions_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
        forget_state();
      }
    } catch (...) {
      forget_state();
      throw;
    }

    return res;
  }

  ~EngineGenerator() override {
    cudaSetDevice(device_);
    remove_release_hook(release_hook_);
    // nothing queued may outlive the graphs and buffers of the members destroyed below
    if (rt_.stream()) cudaStreamSynchronize(rt_.stream());
  }

 private:
  // The images and latent patches of a prompt lie inside it, in order and without overlap, and together cover
  // exactly its negative ids. Returns the image token count.
  int check_images(const Prompt& prompt) const {
    if (!prompt.images.empty() && !vision_) {
      throw std::invalid_argument("the prompt has images but the vision tower is not loaded (RuntimeOptions::vision)");
    }
    const std::int64_t n = std::int64_t(prompt.ids.size());
    std::int64_t end = 0, img_tokens = 0, patch_tokens = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> spans;
    spans.reserve(prompt.images.size() + prompt.patches.size());
    for (const PromptImage& image : prompt.images) {
      if (!image.rgb || image.height < 1 || image.width < 1 ||
          image.rgb->size() != std::size_t(image.height) * std::size_t(image.width) * 3) {
        throw std::invalid_argument("a prompt image has no pixels or pixels of another size");
      }
      if (image.pos < end || std::int64_t(image.pos) + image.tokens() > n) {
        throw std::invalid_argument("the prompt's images overlap, are out of order or lie outside the prompt");
      }
      end = std::int64_t(image.pos) + image.tokens();
      img_tokens += image.tokens();
      spans.emplace_back(image.pos, end);
    }
    std::int64_t pend = 0;
    for (const PromptPatch& pp : prompt.patches) {
      if (!pp.bf16 || pp.count < 1 || pp.bf16->size() != std::size_t(pp.count) * HIDDEN) {
        throw std::invalid_argument("a prompt latent patch has invalid payload size");
      }
      if (pp.layer < 0 || pp.layer >= LAYERS ||
          (pp.point == PatchPoint::PostLayer && pp.layer >= LAYERS - 1)) {
        throw std::invalid_argument("a prompt latent patch targets an out-of-range layer");
      }
      if (pp.pos < pend || std::int64_t(pp.pos) + pp.count > n) {
        throw std::invalid_argument("the prompt's latent patches overlap, are out of order or lie outside the prompt");
      }
      pend = std::int64_t(pp.pos) + pp.count;
      patch_tokens += pp.count;
      spans.emplace_back(pp.pos, pend);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) {
      if (spans[i].first < spans[i - 1].second) {
        throw std::invalid_argument("prompt images and latent patches overlap");
      }
    }
    const std::int64_t negative = std::count_if(prompt.ids.begin(), prompt.ids.end(), [](std::int32_t id) { return id < 0; });
    bool covered = negative == (img_tokens + patch_tokens);
    for (const auto& [b, e] : spans) {
      for (std::int64_t p = b; covered && p < e; ++p) covered = prompt.ids[std::size_t(p)] < 0;
    }
    if (!covered) throw std::invalid_argument("negative token ids of the prompt are not exactly its image/latent tokens");
    return int(img_tokens);
  }

  // After a failure anywhere in a request the device state may be ahead of or behind tokens_in_state_ (a step
  // in flight, a partial prefill, a round between launch and bookkeeping): wait for the stream and forget
  // everything reusable, so the next request starts from an empty state.
  void forget_state() noexcept {
    cudaStreamSynchronize(rt_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    if (drafter_) drafter_->reset();  // stream-ordered; CUDA failures abort (CUDA_CHECK)
  }

  // Plain decoding after the prefill of n tokens (logits in logits_): the token at position p is sampled on
  // the device, chain_advance makes it the width-1 step's input, and the step at p is launched before the
  // host reads that token, so the GPU never waits for the host. A step launched for a token that ends the
  // generation (stop token, cancel) is undone, leaving the state at tokens_in_state_. Sets prefill_seconds
  // (until the first token is known) and restarts `t` for the decode time.
  void decode(int n, int max_new_tokens, const Sampling& sampling, head::SamplerRng& rng,
              std::span<const std::int32_t> stop_ids,
              const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
              std::chrono::steady_clock::time_point& t, PhaseTracker phase) {
    const cudaStream_t stream = rt_.stream();
    const bool live = uses_live_thermal(sampling);
    head::LiveTempState last_lt{-1.f, -1.f, -1.f, -1.f};
    std::vector<std::int32_t> gen_tokens;
    const bool watch_loops = sampling.repeat_guard && sampling.forced.empty();
    if (watch_loops || (live && sampling.thermal_kick))
      gen_tokens.reserve(std::size_t(std::min(max_new_tokens, 2048)));

    auto* sampled = static_cast<std::int32_t*>(token_.p);
    // forced replay: the forced tokens on the device; each sampled token is replaced by its forced one
    DeviceBuffer forced;
    if (!sampling.forced.empty()) {
      forced = DeviceBuffer(sampling.forced.size_bytes());
      CUDA_CHECK(cudaMemcpyAsync(forced.p, sampling.forced.data(), sampling.forced.size_bytes(),
                                 cudaMemcpyHostToDevice, stream));
    }
    // engine._sample of the logits into `sampled`, then the inputs of the step at `position`
    auto sample_for = [&](const float* logits, int position) {
      const float rb = (live && sampling.thermal_kick) ? compute_rep_pressure(gen_tokens, phase.in_thinking) : 0.f;
      const head::SamplingParams params = make_sampling_params(sampling, phase.in_thinking, rb, last_lt);
      head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
      if (forced.p)
        CUDA_CHECK(cudaMemcpyAsync(sampled, static_cast<const std::int32_t*>(forced.p) + (position - n),
                                   sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
      rt_.chain_advance(sampled, position);
    };
    // the step at `position` (its input token is on the device), then the next token
    auto launch = [&](int position) {
      if (auto& st = rt_.state(); st.kv_field_state) {
        const int live_len = position - int(st.kv_field_state->ctrl_host().live_pos0);
        if (live_len + 1 > st.kv_field_state->config().live_cap) {
          st.kv_field_state->absorb(st, position, st.kv_field_state->config().window_keep, stream);
        }
      }
      sample_for(rt_.run_step(1), position + 1);
    };
    auto is_stop = [&](std::int32_t tok) { return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end(); };

    sample_for(static_cast<const float*>(logits_.p), n);
    if (max_new_tokens > 1) launch(n);
    std::int32_t token = rt_.chain_token(n);
    stats.prefill_seconds = seconds_since(t);
    t = std::chrono::steady_clock::now();
    const bool track_think = sampling.max_think_tokens > 0 && !sampling.think_close_ids.empty();
    int think_tokens = 0;
    for (int i = 0; i < max_new_tokens; ++i) {
      // `token` is at position n + i; its step is in flight unless it is the budget's last token
      const bool last = i + 1 == max_new_tokens;
      stats.generated_tokens = i + 1;
      const std::int32_t out[1] = {token};
      const bool go_on = on_tokens(out);
      const bool was_thinking = phase.in_thinking;
      if (live || track_think) phase.observe(token);
      if (track_think && was_thinking && phase.in_thinking) ++think_tokens;
      if (watch_loops || (live && sampling.thermal_kick)) gen_tokens.push_back(token);
      if (last || is_stop(token) || !go_on) {
        if (!last) rt_.chain_undo(n + i);
        break;
      }
      if (track_think && phase.in_thinking && think_tokens >= sampling.max_think_tokens) {
        // Undo the pipelined step past `token`, commit `token` + think_close_ids, then resume in answer phase!
        rt_.chain_undo(n + i);
        auto feed_step = [&](std::int32_t tid) -> const float* {
          const int pos = int(tokens_in_state_.size());
          const float* lg = rt_.decode_logits(tid, pos);
          tokens_in_state_.push_back(tid);
          return lg;
        };
        const float* lg = feed_step(token);
        bool keep_going = true;
        int emitted_close = 0;
        for (std::int32_t ct : sampling.think_close_ids) {
          if (stats.generated_tokens >= max_new_tokens) { keep_going = false; break; }
          const std::int32_t c1[1] = {ct};
          stats.generated_tokens += 1;
          ++emitted_close;
          phase.observe(ct);
          if (watch_loops || (live && sampling.thermal_kick)) gen_tokens.push_back(ct);
          if (!on_tokens(c1)) { keep_going = false; break; }
          lg = feed_step(ct);
        }
        if (keep_going && stats.generated_tokens < max_new_tokens) {
          Sampling ans_smp = sampling;
          ans_smp.max_think_tokens = -1;
          ans_smp.think_close_ids.clear();
          const std::int32_t ans_tok = sample(lg, ans_smp, rng, false, 0.f);
          const std::int32_t a1[1] = {ans_tok};
          stats.generated_tokens += 1;
          gen_tokens.push_back(ans_tok);
          phase.observe(ans_tok);
          if (on_tokens(a1) && !is_stop(ans_tok) && stats.generated_tokens < max_new_tokens) {
            decode_penalized(true, ans_tok, max_new_tokens - stats.generated_tokens, ans_smp, rng, stop_ids,
                             on_tokens, stats, t, gen_tokens, false, phase);
          }
        }
        (void)emitted_close;
        return;
      }
      if (watch_loops) {
        const CycleMatch cm = detect_trailing_cycle(gen_tokens);
        if (should_hard_stop(cm)) {
          std::fprintf(stderr, "repeat_guard: hard-stopping degenerate loop (period=%d, repeats=%d)\n", cm.period,
                       cm.repeats);
          rt_.chain_undo(n + i);
          break;
        }
        if (should_engage_escape(cm)) {
          std::fprintf(stderr, "repeat_guard: cycle detected in decode (period=%d, repeats=%d); engaging DRY escape\n",
                       cm.period, cm.repeats);
          rt_.chain_undo(n + i);
          decode_penalized(true, token, max_new_tokens - (i + 1), sampling, rng, stop_ids, on_tokens, stats, t,
                           gen_tokens, true, phase);
          return;
        }
      }
      tokens_in_state_.push_back(token);
      if (i + 2 < max_new_tokens) launch(n + i + 1);
      const std::int32_t next_tok = rt_.chain_token(n + i + 1);
      if (tap_streamer_ && !suppress_taps_) {
        const Buffers& b1 = rt_.buffers(1);
        tap_streamer_->emit_device(b1.taps.data, 0, nullptr, TapPhase::Decode, token, n + i, 0, 0, b1.extra_taps.data);
        if (tap_streamer_->wants_logits() && b1.logits.data) {
          tap_streamer_->emit_logits_device(static_cast<const float*>(b1.logits.data), UNPADDED_VOCAB,
                                            nullptr, TapPhase::Decode, token, n + i, sampling.temperature,
                                            phase.in_thinking);
        }
      }
      token = next_tok;
    }
  }

  // Applies standard repetition/frequency/presence penalties and DRY/cycle-escape logit biases on GPU.
  void apply_penalties_and_dry(float* logits_dev, const Sampling& sampling,
                               const std::vector<std::int32_t>& gen_tokens, bool escape_mode) {
    const cudaStream_t stream = rt_.stream();
    {
      std::lock_guard<std::mutex> lk(logit_bias_mutex_);
      if (!logit_bias_ids_.empty()) {
        const int count = std::min<int>(int(logit_bias_ids_.size()), 1024);
        CUDA_CHECK(cudaMemcpyAsync(bias_ids_.p, logit_bias_ids_.data(), std::size_t(count) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bias_vals_.p, logit_bias_vals_.data(), std::size_t(count) * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        head::apply_logit_bias(logits_dev, UNPADDED_VOCAB, static_cast<const std::int32_t*>(bias_ids_.p),
                               static_cast<const float*>(bias_vals_.p), count, stream);
      }
    }
    if (gen_tokens.empty()) return;
    if (sampling.repetition_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
        sampling.presence_penalty != 0.0f) {
      const int win = std::min<int>({int(gen_tokens.size()), std::max(1, sampling.penalty_window), 1024});
      const std::int32_t* src = gen_tokens.data() + (gen_tokens.size() - std::size_t(win));
      CUDA_CHECK(cudaMemcpyAsync(pen_history_.p, src, std::size_t(win) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      head::apply_penalties(logits_dev, UNPADDED_VOCAB, static_cast<const std::int32_t*>(pen_history_.p), win,
                            sampling.repetition_penalty, sampling.frequency_penalty, sampling.presence_penalty,
                            stream);
    }
    if (sampling.dry_multiplier > 0.0f || escape_mode) {
      const LogitBiasList biases = compute_dry_biases(gen_tokens, sampling, escape_mode, 1024);
      if (!biases.ids.empty()) {
        const int count = int(biases.ids.size());
        CUDA_CHECK(cudaMemcpyAsync(bias_ids_.p, biases.ids.data(), std::size_t(count) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bias_vals_.p, biases.vals.data(), std::size_t(count) * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        head::apply_logit_bias(logits_dev, UNPADDED_VOCAB, static_cast<const std::int32_t*>(bias_ids_.p),
                               static_cast<const float*>(bias_vals_.p), count, stream);
      }
    }
  }

  // Width-1 CUDA-graph decode with exact GPU repetition/frequency/presence/DRY penalties and loop-guard escape.
  // When `has_anchor` is true, resumes seamlessly after `SpecLoop` or pipelined `decode()` where `anchor` was
  // already emitted to `on_tokens` and `gen_tokens` but has not yet been fed into `rt_`.
  void decode_penalized(bool has_anchor, std::int32_t anchor, int remaining_tokens, const Sampling& sampling,
                        head::SamplerRng& rng, std::span<const std::int32_t> stop_ids,
                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                        std::chrono::steady_clock::time_point& t, std::vector<std::int32_t>& gen_tokens,
                        bool escape_mode, PhaseTracker phase) {
    if (remaining_tokens <= 0) return;
    const bool live = uses_live_thermal(sampling);
    const bool track_think = sampling.max_think_tokens > 0 && !sampling.think_close_ids.empty();
    int think_tokens = 0;
    auto is_stop = [&](std::int32_t tok) { return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end(); };
    std::int32_t cur = anchor;
    if (!has_anchor) {
      float* init_logits = static_cast<float*>(logits_.p);
      apply_penalties_and_dry(init_logits, sampling, gen_tokens, escape_mode);
      const float rb = (live && sampling.thermal_kick) ? compute_rep_pressure(gen_tokens, phase.in_thinking) : 0.f;
      cur = sample(init_logits, sampling, rng, phase.in_thinking, rb);
      stats.prefill_seconds = seconds_since(t);
      t = std::chrono::steady_clock::now();
      stats.generated_tokens += 1;
      gen_tokens.push_back(cur);
      const bool was_t = phase.in_thinking;
      phase.observe(cur);
      if (track_think && was_t && phase.in_thinking) ++think_tokens;
      const std::int32_t out[1] = {cur};
      const bool go_on = on_tokens(out);
      --remaining_tokens;
      if (remaining_tokens <= 0 || is_stop(cur) || !go_on) return;
    }

    std::size_t pending_close_idx = sampling.think_close_ids.size();
    while (remaining_tokens > 0) {
      if (track_think && phase.in_thinking && think_tokens >= sampling.max_think_tokens &&
          pending_close_idx >= sampling.think_close_ids.size()) {
        pending_close_idx = 0;
      }
      const int pos = int(tokens_in_state_.size());
      if (auto& st = rt_.state(); st.kv_field_state) {
        const int live_len = pos - int(st.kv_field_state->ctrl_host().live_pos0);
        if (live_len + 1 > st.kv_field_state->config().live_cap) {
          st.kv_field_state->absorb(st, pos, st.kv_field_state->config().window_keep, rt_.stream());
        }
      }
      const std::int32_t in_tok[1] = {cur};
      rt_.set_inputs(in_tok, pos);
      (void)rt_.run_step(1);
      tokens_in_state_.push_back(cur);
      if (tap_streamer_ && !suppress_taps_) {
        const Buffers& b1 = rt_.buffers(1);
        tap_streamer_->emit_device(b1.taps.data, 0, nullptr, TapPhase::Decode, cur, pos, 0, 0, b1.extra_taps.data);
        if (tap_streamer_->wants_logits() && b1.logits.data) {
          tap_streamer_->emit_logits_device(static_cast<const float*>(b1.logits.data), UNPADDED_VOCAB,
                                            nullptr, TapPhase::Decode, cur, pos, sampling.temperature,
                                            phase.in_thinking);
        }
      }

      if (sampling.repeat_guard && !escape_mode) {
        const CycleMatch cm = detect_trailing_cycle(gen_tokens);
        if (should_engage_escape(cm)) {
          std::fprintf(stderr, "repeat_guard: cycle detected (period=%d, repeats=%d); engaging DRY escape\n",
                       cm.period, cm.repeats);
          escape_mode = true;
        }
      }

      std::int32_t next_tok = 0;
      if (pending_close_idx < sampling.think_close_ids.size()) {
        next_tok = sampling.think_close_ids[pending_close_idx++];
      } else {
        float* step_logits = static_cast<float*>(rt_.buffers(1).logits.data);
        apply_penalties_and_dry(step_logits, sampling, gen_tokens, escape_mode);
        const float rb = (live && sampling.thermal_kick) ? compute_rep_pressure(gen_tokens, phase.in_thinking) : 0.f;
        next_tok = sample(step_logits, sampling, rng, phase.in_thinking, rb);
      }

      stats.generated_tokens += 1;
      gen_tokens.push_back(next_tok);
      const bool was_t = phase.in_thinking;
      phase.observe(next_tok);
      if (track_think && was_t && phase.in_thinking) ++think_tokens;
      const std::int32_t out[1] = {next_tok};
      const bool go_on = on_tokens(out);
      --remaining_tokens;
      if (remaining_tokens <= 0 || is_stop(next_tok) || !go_on) break;
      if (sampling.repeat_guard) {
        const CycleMatch cm = detect_trailing_cycle(gen_tokens);
        if (should_hard_stop(cm)) {
          std::fprintf(stderr, "repeat_guard: hard-stopping persistent loop (period=%d, repeats=%d)\n", cm.period,
                       cm.repeats);
          break;
        }
      }
      cur = next_tok;
    }
  }

  // engine._prefill with prompt checkpoints: brings the state to `ids` (last logits in logits_) and sets
  // stats.reused_tokens and stats.reuse.
  // * Extend: `ids` extends tokens_in_state_ (the previous prompt and the generated tokens processed since):
  //   prefill the new suffix.
  // * Checkpoint: the prompt of the request that saved the checkpoint (the state right after its prefill) is a
  //   prefix of `ids`: restore it and prefill the rest. This is the agent-loop case: the next prompt
  //   re-renders the previous answer differently from the tokens the model generated.
  // * Parked: a parked conversation's prompt is a longer prefix of `ids` than the live state offers: park the
  //   live conversation, restore the parked one's checkpoint and prefill the rest.
  // * None: park the live conversation, reset and prefill everything.
  // After a prefill the checkpoint moves to the end of `ids`.
  //
  // Images: an image token's id is a function of the image's content, so the comparisons above tell images
  // apart. The vision tower encodes an image when the first chunk that holds some of its tokens is reached
  // (images inside the reused prefix are not encoded again), and the Prefiller writes its rows over the
  // embeddings of its tokens; an image may span chunks.
  // Tier 2 Orbital Recall: selects relevant past statements from OrbitalMemory (strictly outside
  // [0, anchor_len) and [live_pos0, cur_pos)), re-prefills each in its original preceding context
  // using a 16 MiB BF16 scratch full-KV buffer (borrowing checkpoint_ to save/restore live sliding
  // rings & conv states), and copies ONLY the statement K/V rows into the field's recalled pool.
  void run_orbital_recall(std::span<const std::int32_t> query_tokens) {
    State& st = rt_.state();
    if (!st.kv_field_state || st.kv_field_state->config().recall_cap <= 0 || rehydrate_cap_ < 64) return;
    KvField& field = *st.kv_field_state;
    const cudaStream_t stream = rt_.stream();
    const int anchor_len = field.ctrl_host().anchor_len;
    const int live_pos0 = int(field.ctrl_host().live_pos0);
    if (live_pos0 <= anchor_len) {
      field.clear_recall(stream);
      return;
    }

    const auto hits = field.orbital().select(query_tokens, anchor_len, live_pos0, field.config().recall_cap, 80);
    if (hits.empty()) {
      field.clear_recall(stream);
      return;
    }

    // Save live sliding rings & conv states into the front of checkpoint_ (safe: prefill overwrites checkpoint_ at end).
    const std::array<const Tensor*, 7> ring_ts = {&st.k_ring, &st.v_ring, &st.ring_pos, &st.conv_k,
                                                  &st.conv_v, &st.conv_attn, &st.conv_mlp};
    char* bk = static_cast<char*>(checkpoint_.p);
    for (const Tensor* t : ring_ts) {
      CUDA_CHECK(cudaMemcpyAsync(bk, t->data, t->bytes(), cudaMemcpyDeviceToDevice, stream));
      bk += carved(t->bytes());
    }

    // Build lightweight BF16 scratch State view sharing sliding rings & conv buffers, with 16 MiB scratch full KV.
    const int nf = st.plan.num_full_visits;
    State tmp;
    tmp.plan = st.plan;
    tmp.max_ctx = rehydrate_cap_;
    tmp.full_alloc_rows = rehydrate_cap_;
    tmp.kv_field = false;
    tmp.k_ring = st.k_ring;
    tmp.v_ring = st.v_ring;
    tmp.ring_pos = st.ring_pos;
    tmp.k_full = rm(rehydrate_k_.p, DType::BF16, {nf, rehydrate_cap_, KV_HEADS, HEAD_DIM});
    tmp.v_full = rm(rehydrate_v_.p, DType::BF16, {nf, rehydrate_cap_, KV_HEADS, HEAD_DIM});
    for (int fi = 0; fi < nf; ++fi) {
      tmp.full_row_bytes[fi] = std::size_t(KV_DIM) * sizeof(__nv_bfloat16);
      tmp.full_off[fi] = std::size_t(fi) * rehydrate_cap_ * tmp.full_row_bytes[fi];
    }
    tmp.conv_k = st.conv_k;
    tmp.conv_v = st.conv_v;
    tmp.conv_attn = st.conv_attn;
    tmp.conv_mlp = st.conv_mlp;
    tmp.steer_bias = st.steer_bias;
    tmp.steer_gain = st.steer_gain;
    tmp.steer_flag = st.steer_flag;
    tmp.ablate_vecs = st.ablate_vecs;
    tmp.ablate_betas = st.ablate_betas;
    tmp.ablate_visit_mask = st.ablate_visit_mask;
    tmp.ablate_count = st.ablate_count;
    tmp.crown_tori = nullptr;

    const auto& hist = field.orbital().history();
    const int anch_keep = std::min({anchor_len, 48, int(hist.size())});
    std::vector<std::int32_t> seq;
    seq.reserve(std::size_t(rehydrate_cap_));
    int dst_off = 0;

    for (const OrbitalHit& h : hits) {
      const int rem_slots = field.config().recall_cap - dst_off;
      if (rem_slots <= 0) break;
      // Spans are already padded and budgeted strictly inside recall_cap by OrbitalMemory::select.
      const int stmt_start = h.pos;
      const int stmt_len = std::min({h.len, rem_slots, rehydrate_cap_ - anch_keep - 16});
      if (stmt_len <= 0 || stmt_start + stmt_len > int(hist.size())) continue;

      const int max_pre = std::max(0, std::min(80, rehydrate_cap_ - anch_keep - stmt_len));
      const int pre_start = std::max(anchor_len, stmt_start - max_pre);
      const int pre_len = stmt_start - pre_start;

      seq.clear();
      for (int i = 0; i < anch_keep; ++i) seq.push_back(hist[std::size_t(i)]);
      for (int i = 0; i < pre_len; ++i) seq.push_back(hist[std::size_t(pre_start + i)]);
      const int src_row = int(seq.size());
      for (int i = 0; i < stmt_len; ++i) seq.push_back(hist[std::size_t(stmt_start + i)]);
      // Replace any negative image/patch placeholder ids with IMAGE_PLACEHOLDER_ID for safe re-prefill
      for (std::int32_t& id : seq) {
        if (id < 0) id = IMAGE_PLACEHOLDER_ID;
      }

      CUDA_CHECK(cudaMemsetAsync(tmp.ring_pos.data, 0xff, tmp.ring_pos.bytes(), stream));
      for (Tensor* t : {&tmp.conv_k, &tmp.conv_v, &tmp.conv_attn, &tmp.conv_mlp})
        CUDA_CHECK(cudaMemsetAsync(t->data, 0, t->bytes(), stream));
      tmp.length = 0;

      CUDA_CHECK(cudaMemcpyAsync(rehydrate_tokens_.p, seq.data(), seq.size() * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      prefiller_.run(tmp, static_cast<const std::int32_t*>(rehydrate_tokens_.p), int(seq.size()), 0,
                     static_cast<float*>(rehydrate_logits_.p), nullptr);
      field.copy_to_recall_pool(st, rehydrate_k_.p, rehydrate_v_.p, rehydrate_cap_, src_row, stmt_len, dst_off, stream);
      dst_off += stmt_len;
    }

    // Restore live sliding rings & conv states
    const char* rbk = static_cast<const char*>(checkpoint_.p);
    for (const Tensor* t : ring_ts) {
      CUDA_CHECK(cudaMemcpyAsync(t->data, rbk, t->bytes(), cudaMemcpyDeviceToDevice, stream));
      rbk += carved(t->bytes());
    }
    field.set_recall_len(dst_off, stream);
  }

  void prefill(std::span<const std::int32_t> ids, std::span<const PromptImage> images,
               std::span<const PromptPatch> patches, GenerateStats& stats) {
    const std::vector<std::int32_t>& prev = tokens_in_state_;
    const std::size_t n = ids.size();
    const bool drafter_in_step = !drafter_ || drafter_->length() == int(prev.size());  // else a row is missing
    State& st = rt_.state();
    const cudaStream_t stream = rt_.stream();
    const bool deep_crown = st.crown_tori && st.crown_tori->is_deep();
    const bool extend =
        !deep_crown && drafter_in_step && !prev.empty() && prev.size() < n && std::equal(prev.begin(), prev.end(), ids.begin());
    const bool checkpoint = !deep_crown && !extend && !checkpoint_ids_.empty() && checkpoint_ids_.size() <= n &&
                            std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());
    Parked* parked = deep_crown ? nullptr : find_parked(ids, extend ? prev.size() : checkpoint ? checkpoint_ids_.size() : 0);
    std::size_t start = 0;
    if (parked) {
      // parking the live conversation may move the parked list (never evicting the one to restore)
      const std::vector<std::int32_t> keep = parked->ids;
      park_live(&keep);
      unpark(*std::find_if(parked_.begin(), parked_.end(), [&](const Parked& p) { return p.ids == keep; }));
      restore_checkpoint();
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Parked;
    } else if (extend) {
      start = prev.size();
      stats.reuse = Reuse::Extend;
    } else if (checkpoint) {
      restore_checkpoint();
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Checkpoint;
    } else {
      park_live();
      reset_state(st, stream);
      if (drafter_) drafter_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      stats.reuse = Reuse::None;
    }
    st.length = int(start);  // decode steps advance the state without its host-side length
    if (st.kv_field_state) {
      KvField& field = *st.kv_field_state;
      field.clear_recall(stream);
      if (checkpoint) {
        field.orbital().truncate(int(start));
      } else if (extend && int(start) > field.orbital().history_len()) {
        const int h0 = field.orbital().history_len();
        field.orbital().ingest(ids.subspan(std::size_t(h0), start - std::size_t(h0)), h0, field_turn_id_);
      }
      ++field_turn_id_;
    }

    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    struct Encoded {
      const PromptImage* image;
      DeviceBuffer rows;  // bf16 [>= tokens, HIDDEN]
    };
    std::deque<Encoded> encoded;  // images whose rows the chunks still need (or were queued to read)
    std::size_t next_image = 0;
    while (next_image < images.size() &&
           std::size_t(images[next_image].pos) + std::size_t(images[next_image].tokens()) <= start) {
      ++next_image;  // inside the reused prefix
    }
    // Upload active mid-layer latent patches intersecting [start, n) (typically ~18 KiB for K=4).
    struct UploadedPatch {
      const PromptPatch* patch;
      DeviceBuffer rows;  // bf16 [count, HIDDEN]
    };
    std::vector<UploadedPatch> uploaded_patches;
    for (const PromptPatch& pp : patches) {
      if (std::size_t(pp.pos) + std::size_t(pp.count) <= start) continue;
      DeviceBuffer buf(pp.bf16->size() * sizeof(std::uint16_t));
      buf.copy_from_host(pp.bf16->data(), buf.bytes);
      uploaded_patches.push_back(UploadedPatch{&pp, std::move(buf)});
    }
    std::vector<EmbedRows> rows;
    std::vector<LayerPatch> layer_patches;

    // Helper to prefill [seg_start, seg_end) respecting both prefill_chunk and field live_cap.
    auto prefill_range = [&](std::size_t seg_start, std::size_t seg_end) {
      std::size_t s = seg_start;
      while (s < seg_end) {
        std::size_t max_t = std::min(chunk, seg_end - s);
        if (st.kv_field_state) {
          KvField& field = *st.kv_field_state;
          const int live_cap = field.config().live_cap;
          const int keep_win = field.config().window_keep;
          const int max_step = std::max(1, live_cap - keep_win);
          int live_len = int(s) - int(field.ctrl_host().live_pos0);
          if (live_len + int(std::min<std::size_t>(max_t, std::size_t(max_step))) > live_cap) {
            field.absorb(st, int(s), keep_win, stream);
            live_len = int(s) - int(field.ctrl_host().live_pos0);
          }
          const int avail = std::max(1, live_cap - live_len);
          max_t = std::min<std::size_t>(max_t, std::size_t(avail));
        }
        const int T = int(max_t);
        for (; next_image < images.size() && std::size_t(images[next_image].pos) < s + std::size_t(T); ++next_image) {
          const PromptImage& image = images[next_image];
          const auto t = std::chrono::steady_clock::now();
          DeviceBuffer out = vision_->encode(image.rgb->data(), image.height, image.width);
          // encode() returns with the stream idle: the rows of images that ended before this chunk have been read
          while (!encoded.empty() && std::size_t(encoded.front().image->pos + encoded.front().image->tokens()) <= s) {
            encoded.pop_front();
          }
          encoded.push_back(Encoded{&image, std::move(out)});
          stats.vision_seconds += seconds_since(t);
          ++stats.images_encoded;
        }
        rows.clear();
        for (const Encoded& e : encoded) {
          const std::int64_t first = std::max<std::int64_t>(e.image->pos, std::int64_t(s));
          const std::int64_t last = std::min<std::int64_t>(std::int64_t(e.image->pos) + e.image->tokens(), std::int64_t(s) + T);
          if (first < last) {
            rows.push_back(EmbedRows{int(first - std::int64_t(s)), int(last - first),
                                     static_cast<const __nv_bfloat16*>(e.rows.p) + std::size_t(first - e.image->pos) * HIDDEN});
          }
        }
        layer_patches.clear();
        for (const UploadedPatch& up : uploaded_patches) {
          const std::int64_t first = std::max<std::int64_t>(up.patch->pos, std::int64_t(s));
          const std::int64_t last = std::min<std::int64_t>(std::int64_t(up.patch->pos) + up.patch->count, std::int64_t(s) + T);
          if (first < last) {
            layer_patches.push_back(LayerPatch{
                up.patch->layer, static_cast<int>(up.patch->point), int(first - std::int64_t(s)), int(last - first),
                static_cast<const __nv_bfloat16*>(up.rows.p) + std::size_t(first - up.patch->pos) * HIDDEN});
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + s, std::size_t(T) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        Tensor taps;
        Tensor extra_taps;
        const bool emit_taps = tap_streamer_ != nullptr && !suppress_taps_;
        const bool need_taps = drafter_ != nullptr || emit_taps;
        const bool need_extra = emit_taps && tap_streamer_->all_visits() && extra_taps_.p != nullptr;
        if (need_taps) taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
        if (need_extra) extra_taps = rm(extra_taps_.p, DType::BF16, {T, NUM_EXTRA_TAPS, HIDDEN});
        prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(s), static_cast<float*>(logits_.p),
                       need_taps ? &taps : nullptr, rows, nullptr, layer_patches,
                       need_extra ? &extra_taps : nullptr);
        if (drafter_) {
          drafter_->note_tokens(ids.subspan(s, std::size_t(T)));  // the prompt's tokens join the drafter's shortlist
          drafter_->commit(taps, int(s));
        }
        if (emit_taps && T > 0) {
          tap_streamer_->emit_device(taps_.p, T - 1, stream, TapPhase::Prefill, ids[s + std::size_t(T - 1)],
                                     int(s) + T - 1, 0, 0, need_extra ? extra_taps_.p : nullptr);
        }
        s += std::size_t(T);
      }
    };

    if (st.kv_field_state && start < n) {
      KvField& field = *st.kv_field_state;
      const std::size_t suffix_len = n - start;
      const bool recall_on = field.config().recall_cap > 0;
      if (recall_on && suffix_len > std::size_t(field.config().window_keep)) {
        // Single long document (§3.5): prefill & index body, run Orbital Recall on question tail, then prefill tail.
        const std::size_t tail_len = std::min<std::size_t>(128, std::max<std::size_t>(64, suffix_len / 16));
        const std::size_t split_pos = n - tail_len;
        prefill_range(start, split_pos);
        // Ensure body overflow past window_keep is absorbed before Orbital Recall inspects [anchor, live_pos0).
        if (int(split_pos) - int(field.ctrl_host().live_pos0) > field.config().window_keep) {
          field.absorb(st, int(split_pos), field.config().window_keep, stream);
        }
        field.orbital().ingest(ids.subspan(start, split_pos - start), int(start), field_turn_id_);
        run_orbital_recall(ids.subspan(split_pos, tail_len));
        prefill_range(split_pos, n);
        field.orbital().ingest(ids.subspan(split_pos, tail_len), int(split_pos), field_turn_id_);
      } else {
        // Multi-turn follow-up (§3.4) or short prompt: recall from prior turns before feeding the new turn.
        if (recall_on && start > 0) {
          run_orbital_recall(ids.subspan(start, suffix_len));
        }
        prefill_range(start, n);
        field.orbital().ingest(ids.subspan(start, suffix_len), int(start), field_turn_id_);
      }
    } else {
      prefill_range(start, n);
    }
    if (!encoded.empty() || !uploaded_patches.empty()) CUDA_CHECK(cudaStreamSynchronize(stream));  // queued chunks read the rows freed here
    tokens_in_state_.assign(ids.begin(), ids.end());
    if (start < n) save_checkpoint();
    stats.reused_tokens = int(start);
  }

  // Conversation parking. A parked conversation is a packed copy of a prompt checkpoint (target state |
  // drafter checkpoint regions | last logits) plus the target's full-attention rows [0, n) of its n prompt
  // tokens, in device memory within park_budget_ (least recently used evicted), and the drafter's context
  // tokens of the checkpoint (its shortlist rows).
  struct Parked {
    std::vector<std::int32_t> ids, context;
    DeviceBuffer data;
    std::uint64_t used = 0;
  };
  static constexpr std::size_t kMinParked = 256;  // shorter prompts are cheaper to prefill than to keep

  // the layout of a parked copy of n tokens: {offset, bytes} of each drafter region, logits, full rows
  struct ParkLayout {
    std::array<Drafter::Region, 3> drafter{};
    std::size_t drafter_off[3] = {}, logits = 0, rows = 0, bytes = 0;
  };
  ParkLayout park_layout(int n) const {
    ParkLayout l;
    std::size_t off = checkpoint_drafter_;
    if (drafter_) {
      l.drafter = drafter_->checkpoint_regions(n);
      for (int i = 0; i < 3; ++i) l.drafter_off[i] = off, off += carved(l.drafter[i].bytes);
    }
    l.logits = off;
    l.rows = off + carved(logits_.bytes);
    l.bytes = l.rows + rt_.full_rows_bytes(n);
    return l;
  }

  // the parked conversation whose prompt is the longest prefix of `ids`, if longer than `live` (and kMinParked)
  Parked* find_parked(std::span<const std::int32_t> ids, std::size_t live) {
    Parked* best = nullptr;
    for (Parked& p : parked_)
      if (p.ids.size() >= kMinParked && p.ids.size() > live && p.ids.size() <= ids.size() &&
          (!best || p.ids.size() > best->ids.size()) && std::equal(p.ids.begin(), p.ids.end(), ids.begin()))
        best = &p;
    return best;
  }

  // The release hook (core/arena.h): a device allocation failed; drop every parked conversation so that it can
  // be retried. Runs on the allocating thread, i.e. inside a request (the Generator allocates nothing else).
  bool release_parked() {
    if (parking_ || parked_.empty()) return false;
    cudaStreamSynchronize(rt_.stream());  // copies from or into parked buffers may be queued
    std::fprintf(stderr, "device memory low: released %zu parked conversation(s)\n", parked_.size());
    parked_.clear();
    return true;
  }

  // Parks the live conversation's checkpoint (the state after its last prompt; the full rows [0, n) are still
  // in the caches) unless it is short, already parked or larger than the budget; the parked conversation with
  // prompt `keep` (if given) stays. Never fails the request: a failed allocation disables parking.
  void park_live(const std::vector<std::int32_t>* keep = nullptr) {
    const std::size_t n = checkpoint_ids_.size();
    if (park_budget_ == 0 || n < kMinParked) return;
    for (Parked& p : parked_)
      if (p.ids == checkpoint_ids_) {
        p.used = ++clock_;
        return;
      }
    auto kept = [&](const Parked& p) { return keep && p.ids == *keep; };
    // a parked prefix of this conversation is superseded by it
    std::erase_if(parked_, [&](const Parked& p) {
      return !kept(p) && p.ids.size() < n && std::equal(p.ids.begin(), p.ids.end(), checkpoint_ids_.begin());
    });
    const ParkLayout l = park_layout(int(n));
    std::size_t used = 0, kept_bytes = 0;
    for (const Parked& p : parked_) used += p.data.bytes, kept_bytes += kept(p) ? p.data.bytes : 0;
    if (kept_bytes + l.bytes > park_budget_) return;
    while (used + l.bytes > park_budget_) {  // least recently used first
      auto lru = parked_.end();
      for (auto it = parked_.begin(); it != parked_.end(); ++it)
        if (!kept(*it) && (lru == parked_.end() || it->used < lru->used)) lru = it;
      used -= lru->data.bytes;
      parked_.erase(lru);
    }
    Parked p;
    try {
      parking_ = true;  // a failure here must not release the parked conversations through the hook
      p.data = DeviceBuffer(l.bytes);
      parking_ = false;
    } catch (const std::exception& e) {
      parking_ = false;
      std::fprintf(stderr, "conversation parking disabled: %s\n", e.what());
      cudaGetLastError();  // the failed allocation is not a sticky error
      park_budget_ = 0;
      std::erase_if(parked_, [&](const Parked& q) { return !kept(q); });
      return;
    }
    char* d = static_cast<char*>(p.data.p);
    const char* c = static_cast<const char*>(checkpoint_.p);
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(d, c, checkpoint_drafter_, cudaMemcpyDeviceToDevice, s));
    for (int i = 0; i < 3 && drafter_; ++i)
      CUDA_CHECK(cudaMemcpyAsync(d + l.drafter_off[i], c + checkpoint_drafter_ + l.drafter[i].offset,
                                 l.drafter[i].bytes, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d + l.logits, c + checkpoint_logits_, logits_.bytes, cudaMemcpyDeviceToDevice, s));
    rt_.save_full_rows(d + l.rows, int(n));
    p.ids = checkpoint_ids_;
    if (drafter_) p.context = drafter_->checkpoint_context();
    p.used = ++clock_;
    parked_.push_back(std::move(p));
  }

  // Puts a parked conversation back as the prompt checkpoint (restore_checkpoint() then restores it) and its
  // full rows into the caches. It stays parked.
  void unpark(Parked& p) {
    const int n = int(p.ids.size());
    const ParkLayout l = park_layout(n);
    const char* d = static_cast<const char*>(p.data.p);
    char* c = static_cast<char*>(checkpoint_.p);
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(c, d, checkpoint_drafter_, cudaMemcpyDeviceToDevice, s));
    for (int i = 0; i < 3 && drafter_; ++i)
      CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_drafter_ + l.drafter[i].offset, d + l.drafter_off[i],
                                 l.drafter[i].bytes, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_logits_, d + l.logits, logits_.bytes, cudaMemcpyDeviceToDevice, s));
    rt_.restore_full_rows(d + l.rows, n);
    if (drafter_) drafter_->adopt_checkpoint(c + checkpoint_drafter_, n, p.context);
    checkpoint_ids_ = p.ids;
    p.used = ++clock_;
  }

  // The checkpoint (on the device): target state (Runtime::save_checkpoint) | drafter context
  // (Drafter::save_checkpoint) | logits of the last prompt token.
  void save_checkpoint() {
    char* p = static_cast<char*>(checkpoint_.p);
    rt_.save_checkpoint(p);
    if (drafter_) drafter_->save_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(p + checkpoint_logits_, logits_.p, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    checkpoint_ids_ = tokens_in_state_;
  }

  void restore_checkpoint() {
    const char* p = static_cast<const char*>(checkpoint_.p);
    rt_.restore_checkpoint(p);
    if (drafter_) drafter_->restore_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(logits_.p, p + checkpoint_logits_, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    tokens_in_state_ = checkpoint_ids_;
  }

  static std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

  head::SamplingParams make_sampling_params(const Sampling& sampling, bool in_thinking, float rep_boost,
                                            head::LiveTempState& last_lt) {
    head::SamplingParams p;
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k;
    p.top_p = sampling.top_p;
    if (uses_live_thermal(sampling) && (sampling.temperature > 0.f || sampling.thinking_temperature > 0.f)) {
      const float phase_t =
          (in_thinking && sampling.thinking_temperature >= 0.f) ? sampling.thinking_temperature : sampling.temperature;
      const float safe_t = std::max(0.05f, phase_t);
      float t_lo = sampling.dyn_temp_answer_only
                       ? (in_thinking ? safe_t : sampling.dyn_temp_min)
                       : (in_thinking ? sampling.dyn_temp_min : std::max(0.10f, sampling.dyn_temp_min * 0.75f));
      t_lo = std::min(std::max(0.05f, t_lo), safe_t);
      const head::LiveTempState cur{safe_t, t_lo, std::max(t_lo, safe_t), rep_boost};
      if (cur.t_base != last_lt.t_base || cur.t_min != last_lt.t_min || cur.t_max != last_lt.t_max ||
          cur.rep_boost != last_lt.rep_boost) {
        CUDA_CHECK(cudaMemcpyAsync(live_temp_.p, &cur, sizeof(cur), cudaMemcpyHostToDevice, rt_.stream()));
        last_lt = cur;
      }
      p.temperature = safe_t;
      p.live_temp = static_cast<const head::LiveTempState*>(live_temp_.p);
      p.dyn_temp.enabled = sampling.dyn_temp;
      p.dyn_temp.h_lo = sampling.dyn_temp_h_lo;
      p.dyn_temp.h_hi = sampling.dyn_temp_h_hi;
      p.dyn_temp.v_damp = sampling.dyn_temp_v_damp;
    }
    return p;
  }

  // engine._sample with a host synchronisation (the speculative loop's first anchor): argmax at
  // temperature <= 0, else one draw from engine._probs.
  std::int32_t sample(const float* logits, const Sampling& sampling, head::SamplerRng& rng, bool in_thinking = false,
                      float rep_boost = 0.f) {
    head::LiveTempState last_lt{-1.f, -1.f, -1.f, -1.f};
    const head::SamplingParams p = make_sampling_params(sampling, in_thinking, rep_boost, last_lt);
    head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, p, rng, static_cast<std::int32_t*>(token_.p),
                 rt_.stream());
    CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), token_.p, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               rt_.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    return *static_cast<const std::int32_t*>(host_token_.data());
  }

  // Caller must hold `steer_mutex_`. Composes Affect Lab `affect_bias_host_` / `affect_gain_host_`
  // with persistent `sculpt_locks_host_` and optional temporary `extra_pins` (for branch_steer).
  void build_steering_tables_locked(const std::vector<SculptPinSpec>* extra_pins,
                                    std::vector<float>& out_bias, std::vector<float>& out_gain,
                                    std::int32_t& out_steer_flag,
                                    std::vector<float>& out_ablate_vecs, std::vector<float>& out_ablate_betas,
                                    std::vector<std::uint32_t>& out_ablate_mask,
                                    std::int32_t& out_ablate_count) const {
    const std::size_t table_sz = std::size_t(MAX_VISITS) * HIDDEN;
    if (affect_bias_host_.size() == table_sz) out_bias = affect_bias_host_;
    else out_bias.assign(table_sz, 0.0f);
    if (affect_gain_host_.size() == table_sz) out_gain = affect_gain_host_;
    else out_gain.assign(table_sz, 0.0f);
    bool any_add = affect_active_host_;

    out_ablate_vecs.assign(std::size_t(MAX_ABLATE) * HIDDEN, 0.0f);
    out_ablate_betas.assign(std::size_t(MAX_ABLATE), 0.0f);
    out_ablate_mask.assign(std::size_t(MAX_VISITS), 0u);
    int n_ablate = 0;

    const int rt_nv = rt_.state().plan.num_visits;
    auto apply_pins = [&](const std::vector<SculptPinSpec>& pins) {
      for (const auto& sp : pins) {
        if ((std::abs(sp.strength) < 1e-5f && sp.ablate_beta <= 0.0f) || int(sp.vector.size()) != HIDDEN) continue;
        const int v0 = std::clamp(sp.visit_start, 0, rt_nv - 1);
        const int v1 = std::clamp(sp.visit_end, v0, rt_nv - 1);

        if (sp.directional_ablate && (sp.ablate_beta > 0.0f || sp.strength < 0.0f) && n_ablate < MAX_ABLATE) {
          double sq = 0.0;
          for (int c = 0; c < HIDDEN; ++c) {
            const double val = double(sp.vector[std::size_t(c)]);
            sq += val * val;
          }
          if (sq > 1e-12) {
            const float inv = float(1.0 / std::sqrt(sq));
            const int idx = n_ablate++;
            float* dst_u = out_ablate_vecs.data() + std::size_t(idx) * HIDDEN;
            for (int c = 0; c < HIDDEN; ++c) dst_u[c] = sp.vector[std::size_t(c)] * inv;
            const float beta = (sp.ablate_beta > 0.0f) ? sp.ablate_beta : (-sp.strength);
            out_ablate_betas[std::size_t(idx)] = std::clamp(beta, 0.05f, 1.85f);
            for (int v = v0; v <= v1; ++v) {
              out_ablate_mask[std::size_t(v)] |= (1u << idx);
            }
          }
          // If ablate_beta was NOT paired with an explicit additive strength, skip additive bias
          if (sp.ablate_beta <= 0.0f) continue;
        }

        if (std::abs(sp.strength) < 1e-5f) continue;
        const int n_vis = std::max(1, v1 - v0 + 1);
        const float per_v = sp.rms_distributed ? (sp.strength / std::sqrt(float(n_vis)))
                                               : (sp.strength / float(n_vis));
        any_add = true;
        for (int v = v0; v <= v1; ++v) {
          float* dst = out_bias.data() + std::size_t(v) * HIDDEN;
          for (int c = 0; c < HIDDEN; ++c) {
            dst[c] += per_v * sp.vector[std::size_t(c)];
          }
        }
      }
    };

    apply_pins(sculpt_locks_host_);
    if (extra_pins != nullptr) apply_pins(*extra_pins);

    out_steer_flag = any_add ? 1 : 0;
    out_ablate_count = n_ablate;
  }

  // Caller must hold `steer_mutex_`.
  void rebuild_combined_steering_locked(const std::vector<SculptPinSpec>* extra_pins) {
    build_steering_tables_locked(extra_pins, steer_bias_host_, steer_gain_host_, steer_active_host_,
                                 ablate_vecs_host_, ablate_betas_host_, ablate_visit_mask_host_, ablate_count_host_);
  }

  void upload_steering_profile(const std::vector<SculptPinSpec>* extra_pins, bool invalidate_cache) {
    std::vector<float> b, g, avec, abeta;
    std::vector<std::uint32_t> amask;
    std::int32_t flag = 0, acount = 0;
    {
      std::lock_guard<std::mutex> sl(steer_mutex_);
      build_steering_tables_locked(extra_pins, b, g, flag, avec, abeta, amask, acount);
      if (extra_pins == nullptr) {
        steer_bias_host_ = b;
        steer_gain_host_ = g;
        steer_active_host_ = flag;
        ablate_vecs_host_ = avec;
        ablate_betas_host_ = abeta;
        ablate_visit_mask_host_ = amask;
        ablate_count_host_ = acount;
        steer_dirty_ = false;
      }
    }
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(st.steer_bias.data, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(st.steer_gain.data, g.data(), g.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(st.steer_flag.data, &flag, sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
    if (acount > 0) {
      CUDA_CHECK(cudaMemcpyAsync(st.ablate_vecs.data, avec.data(),
                                 std::size_t(acount) * HIDDEN * sizeof(float), cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(st.ablate_betas.data, abeta.data(),
                                 std::size_t(acount) * sizeof(float), cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(st.ablate_visit_mask.data, amask.data(),
                               amask.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(st.ablate_count.data, &acount, sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (invalidate_cache) {
      forget_state();
      parked_.clear();
    }
  }

  void sync_steering_if_dirty() {
    {
      std::lock_guard<std::mutex> sl(steer_mutex_);
      if (!steer_dirty_) return;
    }
    upload_steering_profile(/*extra_pins=*/nullptr, /*invalidate_cache=*/true);
  }

  void sync_lexotomy_if_dirty() {
    LexotomyConfig cfg;
    {
      std::lock_guard<std::mutex> ll(lex_mutex_);
      if (!lex_dirty_) return;
      cfg = lex_cfg_;
      lex_dirty_ = false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Weights& w = rt_.mutable_weights();
    const cudaStream_t s = rt_.stream();
    const bool wu_fp8 = w.unembed.fp8();
    const std::size_t wu_row_bytes = std::size_t(HIDDEN) * (wu_fp8 ? 1 : 2);
    const std::size_t we_row_bytes = std::size_t(HIDDEN) * 2;
    auto valid_wu = [](std::int32_t id) { return id >= 0 && id < UNPADDED_VOCAB; };
    auto valid_we = [](std::int32_t id) { return id >= 0 && id < VOCAB; };

    // 1) Snapshot clean W_U FP8 scales once (800 KB host RAM)
    if (wu_fp8 && orig_wu_scales_.empty()) {
      orig_wu_scales_.resize(std::size_t(UNPADDED_VOCAB));
      CUDA_CHECK(cudaMemcpyAsync(orig_wu_scales_.data(), w.unembed.scale.data,
                                 orig_wu_scales_.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }

    auto read_wu_raw = [&](std::int32_t id, std::uint8_t* dst) {
      CUDA_CHECK(cudaMemcpy(dst, static_cast<const std::uint8_t*>(w.unembed.w.data) + std::size_t(id) * wu_row_bytes,
                            wu_row_bytes, cudaMemcpyDeviceToHost));
    };
    auto write_wu_raw = [&](std::int32_t id, const std::uint8_t* src) {
      CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(w.unembed.w.data) + std::size_t(id) * wu_row_bytes, src,
                                 wu_row_bytes, cudaMemcpyHostToDevice, s));
    };
    auto backup_wu_row = [&](std::int32_t id) -> const std::vector<std::uint8_t>& {
      auto it = orig_wu_rows_.find(id);
      if (it == orig_wu_rows_.end()) {
        std::vector<std::uint8_t> buf(wu_row_bytes);
        read_wu_raw(id, buf.data());
        it = orig_wu_rows_.emplace(id, std::move(buf)).first;
      }
      return it->second;
    };

    auto read_we_row = [&](std::int32_t id, std::uint16_t* dst) {
      if (w.embed_host.data()) {
        std::memcpy(dst, w.embed_host.data() + std::size_t(id) * we_row_bytes, we_row_bytes);
      } else {
        CUDA_CHECK(cudaMemcpy(dst, static_cast<const std::uint8_t*>(w.embed.data) + std::size_t(id) * we_row_bytes,
                              we_row_bytes, cudaMemcpyDeviceToHost));
      }
    };
    auto write_we_row = [&](std::int32_t id, const std::uint16_t* src) {
      if (w.embed_host.data()) {
        std::memcpy(w.embed_host.data() + std::size_t(id) * we_row_bytes, src, we_row_bytes);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(w.embed.data) + std::size_t(id) * we_row_bytes, src,
                                   we_row_bytes, cudaMemcpyHostToDevice, s));
      }
    };
    auto backup_we_row = [&](std::int32_t id) -> const std::vector<std::uint16_t>& {
      auto it = orig_we_rows_.find(id);
      if (it == orig_we_rows_.end()) {
        std::vector<std::uint16_t> buf(HIDDEN);
        read_we_row(id, buf.data());
        it = orig_we_rows_.emplace(id, std::move(buf)).first;
      }
      return it->second;
    };

    // 2) Restore any previously modified W_U and W_E raw rows so edits are always exact & drift-free
    for (std::int32_t id : active_wu_raw_ids_) {
      auto it = orig_wu_rows_.find(id);
      if (it != orig_wu_rows_.end()) write_wu_raw(id, it->second.data());
    }
    active_wu_raw_ids_.clear();

    for (std::int32_t id : active_we_ids_) {
      auto it = orig_we_rows_.find(id);
      if (it != orig_we_rows_.end()) write_we_row(id, it->second.data());
    }
    active_we_ids_.clear();

    std::unordered_set<std::int32_t> wu_touched, we_touched;
    std::vector<float> cur_scales;
    if (wu_fp8) cur_scales = orig_wu_scales_;

    // Track BF16 W_U working rows when dense_fp8 is off
    std::unordered_map<std::int32_t, std::vector<float>> bf16_wu_work;
    auto get_bf16_wu = [&](std::int32_t id) -> std::vector<float>& {
      auto it = bf16_wu_work.find(id);
      if (it != bf16_wu_work.end()) return it->second;
      const auto& raw = backup_wu_row(id);
      const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw.data());
      std::vector<float> f(HIDDEN);
      for (int i = 0; i < HIDDEN; ++i) f[i] = lex_bf16_to_f32(b16[i]);
      return bf16_wu_work.emplace(id, std::move(f)).first->second;
    };

    std::unordered_map<std::int32_t, std::vector<float>> we_work;
    auto get_we_f32 = [&](std::int32_t id) -> std::vector<float>& {
      auto it = we_work.find(id);
      if (it != we_work.end()) return it->second;
      const auto& raw = backup_we_row(id);
      std::vector<float> f(HIDDEN);
      for (int i = 0; i < HIDDEN; ++i) f[i] = lex_bf16_to_f32(raw[i]);
      return we_work.emplace(id, std::move(f)).first->second;
    };

    auto apply_wu_scale = [&](std::int32_t id, float alpha) {
      if (!valid_wu(id)) return;
      if (wu_fp8) {
        cur_scales[std::size_t(id)] *= alpha;
      } else {
        auto& v = get_bf16_wu(id);
        for (float& x : v) x *= alpha;
      }
      wu_touched.insert(id);
    };

    // 3) Apply 1-Row CoT Compute Dial on W_U[200010] (<|end_message|>)
    if (std::abs(cfg.cot_alpha - 1.0f) > 1e-5f) {
      apply_wu_scale(kCotEndMsgId, cfg.cot_alpha);
    }

    // 4) Apply 2-Row Dual-Interface CoT blend on W_E[200008] <- (1-b)*W_E[200008] + b*W_E[200004]
    if (std::abs(cfg.cot_think_blend) > 1e-5f) {
      const float b = std::clamp(cfg.cot_think_blend, 0.0f, 1.0f);
      const std::vector<float> src_copy = get_we_f32(kCotTextId);
      auto& dst = get_we_f32(kCotThinkId);
      for (int i = 0; i < HIDDEN; ++i) dst[i] = (1.0f - b) * dst[i] + b * src_copy[i];
      we_touched.insert(kCotThinkId);
    }

    // 5) Apply custom ops in order
    for (const LexotomyOp& op : cfg.ops) {
      if (op.kind == "wu_scale") {
        for (std::int32_t id : op.ids) apply_wu_scale(id, op.alpha);
      } else if (op.kind == "wu_graft") {
        if (!valid_wu(op.src) || !valid_wu(op.dst)) continue;
        if (wu_fp8) {
          const auto& src_raw = backup_wu_row(op.src);
          (void)backup_wu_row(op.dst);
          write_wu_raw(op.dst, src_raw.data());
          active_wu_raw_ids_.insert(op.dst);
          const float src_sc = orig_wu_scales_[std::size_t(op.src)];
          cur_scales[std::size_t(op.dst)] = src_sc * op.alpha;
          cur_scales[std::size_t(op.src)] = src_sc * op.beta;
        } else {
          const std::vector<float> src_copy = get_bf16_wu(op.src);
          auto& dst_v = get_bf16_wu(op.dst);
          auto& src_v = get_bf16_wu(op.src);
          for (int i = 0; i < HIDDEN; ++i) {
            dst_v[i] = src_copy[i] * op.alpha;
            src_v[i] = src_copy[i] * op.beta;
          }
        }
        wu_touched.insert(op.src);
        wu_touched.insert(op.dst);
      } else if (op.kind == "we_scale") {
        for (std::int32_t id : op.ids) {
          if (!valid_we(id)) continue;
          auto& v = get_we_f32(id);
          for (float& x : v) x *= op.alpha;
          we_touched.insert(id);
        }
      } else if (op.kind == "we_blend") {
        if (!valid_we(op.src) || !valid_we(op.dst)) continue;
        const float b = std::clamp(op.alpha, 0.0f, 1.0f);
        const std::vector<float> src_copy = get_we_f32(op.src);
        auto& dst_v = get_we_f32(op.dst);
        for (int i = 0; i < HIDDEN; ++i) dst_v[i] = (1.0f - b) * dst_v[i] + b * src_copy[i];
        we_touched.insert(op.dst);
      }
    }

    // 6) Flush modified W_U and W_E rows to device/host memory
    if (wu_fp8) {
      CUDA_CHECK(cudaMemcpyAsync(w.unembed.scale.data, cur_scales.data(),
                                 cur_scales.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    } else {
      std::vector<std::uint16_t> row16(HIDDEN);
      for (std::int32_t id : wu_touched) {
        const auto& v = bf16_wu_work.at(id);
        for (int i = 0; i < HIDDEN; ++i) row16[i] = lex_f32_to_bf16(v[i]);
        write_wu_raw(id, reinterpret_cast<const std::uint8_t*>(row16.data()));
        active_wu_raw_ids_.insert(id);
      }
    }

    if (!we_touched.empty()) {
      std::vector<std::uint16_t> row16(HIDDEN);
      for (std::int32_t id : we_touched) {
        const auto& v = we_work.at(id);
        for (int i = 0; i < HIDDEN; ++i) row16[i] = lex_f32_to_bf16(v[i]);
        write_we_row(id, row16.data());
        active_we_ids_.insert(id);
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(s));
    forget_state();
    parked_.clear();

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> ll(lex_mutex_);
    lex_stats_.wu_rows_modified = int(wu_touched.size());
    lex_stats_.we_rows_modified = int(we_touched.size());
    lex_stats_.apply_ms = ms;
    lex_stats_.pending = false;
  }

  RuntimeOptions options_;
  mutable std::mutex steer_mutex_;
  SteeringConfig steer_cfg_;
  std::vector<float> affect_bias_host_;
  std::vector<float> affect_gain_host_;
  bool affect_active_host_ = false;
  std::vector<SculptPinSpec> sculpt_locks_host_;
  std::vector<float> steer_bias_host_;
  std::vector<float> steer_gain_host_;
  std::int32_t steer_active_host_ = 0;
  std::vector<float> ablate_vecs_host_;
  std::vector<float> ablate_betas_host_;
  std::vector<std::uint32_t> ablate_visit_mask_host_;
  std::int32_t ablate_count_host_ = 0;
  bool steer_dirty_ = false;
  mutable std::mutex lex_mutex_;
  LexotomyConfig lex_cfg_;
  LexotomyStats lex_stats_;
  bool lex_dirty_ = false;
  std::vector<float> orig_wu_scales_;
  std::unordered_map<std::int32_t, std::vector<std::uint8_t>> orig_wu_rows_;
  std::unordered_map<std::int32_t, std::vector<std::uint16_t>> orig_we_rows_;
  std::unordered_set<std::int32_t> active_wu_raw_ids_;
  std::unordered_set<std::int32_t> active_we_ids_;
  std::unique_ptr<Runtime> runtime_;
  Runtime& rt_;
  Prefiller prefiller_;
  std::unique_ptr<Drafter> drafter_;
  std::unique_ptr<SpecLoop> spec_;
  std::unique_ptr<TapStreamer> tap_streamer_;
  std::unique_ptr<VisionEncoder> vision_;  // image input (RuntimeOptions::vision)
  mutable std::mutex bus_mutex_;
  std::unique_ptr<WhisperEncoder> bus_encoder_;
  std::unique_ptr<RidgeAdapter> bus_adapter_;
  DeviceBuffer chunk_tokens_, logits_, token_, taps_, extra_taps_;
  DeviceBuffer pen_history_, bias_ids_, bias_vals_, live_temp_, patch_vec_;
  bool suppress_taps_ = false;
  PinnedHostBuffer host_token_;
  // prompt checkpoint (save_checkpoint) and the prompt it holds (empty: none)
  DeviceBuffer checkpoint_;
  std::size_t checkpoint_drafter_ = 0, checkpoint_logits_ = 0;  // byte offsets in checkpoint_
  std::vector<std::int32_t> checkpoint_ids_;
  // Tier 2 Orbital Recall KV rehydration scratch (allocated only when --kv-field && recall_slots > 0)
  int rehydrate_cap_ = 0;
  int field_turn_id_ = 0;
  DeviceBuffer rehydrate_k_, rehydrate_v_, rehydrate_tokens_, rehydrate_logits_;
  std::vector<std::int32_t> tokens_in_state_;
  std::vector<Parked> parked_;
  std::size_t park_budget_ = 0;  // bytes
  std::uint64_t clock_ = 0;      // last use of a parked conversation
  bool parking_ = false;         // park_live is allocating
  int device_ = 0;
  int release_hook_ = -1;
  mutable std::mutex logit_bias_mutex_;
  std::vector<std::int32_t> logit_bias_ids_;
  std::vector<float> logit_bias_vals_;
  mutable std::mutex mutex_;
};

class ManagedEngineGenerator final : public Generator {
 public:
  explicit ManagedEngineGenerator(const RuntimeOptions& options) : options_(options) {
    if (!options_.steering.empty() && std::abs(options_.steering_strength) > 1e-6f) {
      SteeringLayerSpec sp;
      sp.path = options_.steering.string();
      sp.strength = options_.steering_strength;
      steering_cfg_.layers.push_back(std::move(sp));
    }
    if (!options_.start_unloaded) load();
  }

  ~ManagedEngineGenerator() override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    loaded_.store(false, std::memory_order_release);
    inner_.reset();
  }

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override { return options_.max_ctx; }
  int hidden_dim() const override { return HIDDEN; }

  bool supports_images() const override { return options_.vision; }
  bool supports_bus() const override { return true; }

  std::vector<std::uint8_t> make_bus_test_wav(std::string_view preset) const override {
    return encode_wav_16k(synthesize_test_clip(preset));
  }

  std::string default_bus_encoder_path() const override { return discover_default_whisper_path(); }

  std::vector<std::pair<std::string, std::vector<float>>> make_bus_builtin_corpus(int seed = 42) const override {
    auto items = synthesize_acoustic_corpus(seed);
    std::vector<std::pair<std::string, std::vector<float>>> out;
    out.reserve(items.size());
    for (auto& it : items) out.emplace_back(std::move(it.text), std::move(it.pcm16k));
    return out;
  }

  BusAdapterInfo set_bus_adapter(const std::string& adapter_path, const std::string& encoder_path = {}) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    bus_adapter_path_ = adapter_path;
    bus_encoder_path_ = encoder_path;
    has_bus_override_ = true;
    if (inner_) return inner_->set_bus_adapter(adapter_path, encoder_path);
    BusAdapterInfo info;
    info.adapter_path = adapter_path;
    info.encoder_path = encoder_path.empty() ? discover_default_whisper_path() : encoder_path;
    info.loaded = false;
    return info;
  }

  BusAdapterInfo get_bus_adapter() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_bus_adapter();
    BusAdapterInfo info;
    info.adapter_path = bus_adapter_path_;
    info.encoder_path = bus_encoder_path_.empty() ? discover_default_whisper_path() : bus_encoder_path_;
    return info;
  }

  BusAudioEncodeResult encode_bus_audio(std::span<const float> pcm16k, int chunks = 1, bool placebo = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusAudioEncodeResult r;
      r.error = "model is unloaded";
      return r;
    }
    return g->encode_bus_audio(pcm16k, chunks, placebo);
  }

  BusAudioEncodeResult encode_bus_audio_bytes(std::span<const std::uint8_t> bytes, std::string_view format,
                                              int chunks = 1, bool placebo = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusAudioEncodeResult r;
      r.error = "model is unloaded";
      return r;
    }
    return g->encode_bus_audio_bytes(bytes, format, chunks, placebo);
  }

  BusCaptureResult capture_bus(const BusCaptureRequest& req) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusCaptureResult r;
      r.error = "model is unloaded";
      return r;
    }
    return g->capture_bus(req);
  }

  BusFitResult fit_bus_adapter(const BusFitRequest& req) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusFitResult r;
      r.error = "model is unloaded";
      return r;
    }
    BusFitResult out = g->fit_bus_adapter(req);
    if (out.ok && req.auto_load) {
      std::lock_guard<std::mutex> lock(api_mutex_);
      bus_adapter_path_ = out.adapter_path;
      bus_encoder_path_ = out.encoder_path;
      has_bus_override_ = true;
    }
    return out;
  }

  bool is_loaded() const override { return loaded_.load(std::memory_order_acquire); }

  void load() override {
    if (loaded_.load(std::memory_order_acquire)) return;
    std::unique_ptr<EngineGenerator> fresh;
    try {
      fresh = std::make_unique<EngineGenerator>(options_);
    } catch (...) {
      // Synchronize devices so any partial allocations released by stack unwinding return to CUDA immediately.
      int count = 0;
      if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) {
          (void)cudaDeviceSynchronize();
          cudaMemPool_t pool = nullptr;
          if (cudaDeviceGetDefaultMemPool(&pool, cur_dev) == cudaSuccess && pool) (void)cudaMemPoolTrimTo(pool, 0);
        }
      }
      throw;
    }
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (has_steering_override_) fresh->set_steering(steering_cfg_);
    if (!sculpt_locks_.empty()) fresh->set_sculpt_locks(sculpt_locks_);
    if (has_lexotomy_override_) lexotomy_stats_ = fresh->set_lexotomy(lexotomy_cfg_);
    if (has_bus_override_) fresh->set_bus_adapter(bus_adapter_path_, bus_encoder_path_);
    if (has_tap_override_) fresh->set_tap_socket(tap_socket_override_, tap_all_visits_override_);
    if (has_ext_tap_sink_) fresh->set_external_tap_sink(&ext_tap_sink_, ext_tap_all_visits_);
    if (has_breath_override_) fresh->set_loop_breath(breath_cfg_);
    if (!logit_bias_ids_.empty()) fresh->set_logit_biases(logit_bias_ids_, logit_bias_vals_);
    primary_device_ = fresh->device();
    sidecar_device_ = fresh->sidecar_device();
    inner_ = std::move(fresh);
    loaded_.store(true, std::memory_order_release);
  }

  void unload() override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (!inner_) {
      loaded_.store(false, std::memory_order_release);
      return;
    }
    const int pri = primary_device_;
    const int sc = sidecar_device_;
    loaded_.store(false, std::memory_order_release);
    inner_.reset();
    primary_device_ = -1;
    sidecar_device_ = -1;
    auto trim_dev = [](int dev) {
      if (dev < 0) return;
      if (cudaSetDevice(dev) == cudaSuccess) {
        (void)cudaDeviceSynchronize();
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
          (void)cudaMemPoolTrimTo(pool, 0);
        }
      }
    };
    trim_dev(pri);
    if (sc != pri) trim_dev(sc);
    if (pri >= 0) (void)cudaSetDevice(pri);
  }

  int loop_passes() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->loop_passes();
    return options_.loop_passes;
  }

  void set_loop_passes(int passes) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      options_.loop_passes = passes;
      g = inner_.get();
    }
    if (g) g->set_loop_passes(passes);
  }

  LoopBreathConfig loop_breath() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->loop_breath();
    return breath_cfg_;
  }

  void set_loop_breath(const LoopBreathConfig& cfg) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      breath_cfg_ = cfg;
      has_breath_override_ = true;
      g = inner_.get();
    }
    if (g) g->set_loop_breath(cfg);
  }

  int primary_device_id() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    return primary_device_;
  }

  int sidecar_device_id() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    return sidecar_device_;
  }

  int kv_used_tokens() const override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    return g ? g->kv_used_tokens() : 0;
  }

  void set_tap_socket(const std::string& path, bool all_visits = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      has_tap_override_ = true;
      tap_socket_override_ = path;
      tap_all_visits_override_ = all_visits;
      g = inner_.get();
    }
    if (g) g->set_tap_socket(path, all_visits);
  }

  void set_external_tap_sink(const ExternalTapSink* sink, bool all_visits = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      if (sink && *sink) {
        has_ext_tap_sink_ = true;
        ext_tap_sink_ = *sink;
        ext_tap_all_visits_ = all_visits;
      } else {
        has_ext_tap_sink_ = false;
        ext_tap_sink_ = {};
        ext_tap_all_visits_ = false;
      }
      g = inner_.get();
    }
    if (g) g->set_external_tap_sink(sink, all_visits);
  }

  void set_logit_biases(std::span<const std::int32_t> token_ids, std::span<const float> biases) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      const std::size_t n = std::min(token_ids.size(), biases.size());
      logit_bias_ids_.assign(token_ids.begin(), token_ids.begin() + std::ptrdiff_t(n));
      logit_bias_vals_.assign(biases.begin(), biases.begin() + std::ptrdiff_t(n));
      g = inner_.get();
    }
    if (g) g->set_logit_biases(token_ids, biases);
  }

  double eval_nll(std::span<const std::int32_t> tokens) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->eval_nll(tokens);
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> residuals_f32, int num_rows) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->project_residuals_to_logits(residuals_f32, num_rows);
  }

  std::vector<float> eval_perturbed_layer(std::span<const std::int32_t> ids, int src_visit, int dst_visit,
                                          int tok_pos, std::span<const float> delta_vec, float scale,
                                          std::vector<float>* out_all_dst = nullptr,
                                          std::vector<float>* out_logits = nullptr) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->eval_perturbed_layer(ids, src_visit, dst_visit, tok_pos, delta_vec, scale, out_all_dst, out_logits);
  }

  GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  DecisionBatchResult score_decision_batch(const Prompt& prefix,
                                           const std::vector<DecisionQuestionTokens>& questions,
                                           bool reuse_prefix = true) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->score_decision_batch(prefix, questions, reuse_prefix);
  }

  TrajectoryResult extract_trajectory(std::span<const std::int32_t> prompt_ids,
                                      std::span<const int> visits = {},
                                      bool as_fp32 = false,
                                      bool apply_steering = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->extract_trajectory(prompt_ids, visits, as_fp32, apply_steering);
  }

  PeakDecodeResult decode_patchscope(std::span<const std::int32_t> prefix_ids,
                                     std::int32_t placeholder_id,
                                     std::span<const std::int32_t> suffix_ids,
                                     std::span<const float> residual_vec,
                                     int inject_block,
                                     int max_new_tokens,
                                     float patch_scale,
                                     float patch_blend,
                                     std::span<const std::int32_t> stop_ids,
                                     std::int32_t newline_id = -1,
                                     std::int32_t think_open_id = -1) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->decode_patchscope(prefix_ids, placeholder_id, suffix_ids, residual_vec, inject_block, max_new_tokens,
                                patch_scale, patch_blend, stop_ids, newline_id, think_open_id);
  }

  void set_steering(const SteeringConfig& cfg) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    steering_cfg_ = cfg;
    has_steering_override_ = true;
    if (inner_) inner_->set_steering(cfg);
  }

  SteeringConfig get_steering() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_steering();
    return steering_cfg_;
  }

  void set_sculpt_locks(const std::vector<SculptPinSpec>& pins) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    sculpt_locks_ = pins;
    if (inner_) inner_->set_sculpt_locks(pins);
  }

  std::vector<SculptPinSpec> get_sculpt_locks() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_sculpt_locks();
    return sculpt_locks_;
  }

  GenerateStats generate_branch(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                std::span<const std::int32_t> stop_ids, const BranchSteerOptions& branch_opts,
                                const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->generate_branch(prompt, max_new_tokens, sampling, stop_ids, branch_opts, on_tokens);
  }

  CrownToriStatus get_crown_tori() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_crown_tori();
    return {};
  }

  CrownToriStatus set_crown_tori(const CrownToriControl& ctrl) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (!ctrl.path.empty()) options_.crown_tori = ctrl.path;
    if (inner_) return inner_->set_crown_tori(ctrl);
    CrownToriStatus s;
    s.control = ctrl;
    s.path = ctrl.path;
    return s;
  }

  LoraStateInfo get_lora() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_lora();
    return {};
  }

  LoraStateInfo set_lora(const LoraLoadRequest& req) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    options_.lora_path = req.path;
    options_.lora_scale = req.scale;
    options_.lora_mode = req.mode;
    options_.lora_dtype = req.dtype;
    if (inner_) return inner_->set_lora(req);
    LoraStateInfo s;
    s.path = req.path.string();
    s.scale = req.scale;
    s.mode = req.mode;
    s.dtype = req.dtype;
    return s;
  }

  LoraStateInfo set_lora_scale(float scale) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    options_.lora_scale = scale;
    if (inner_) return inner_->set_lora_scale(scale);
    LoraStateInfo s;
    s.path = options_.lora_path.string();
    s.scale = scale;
    s.mode = options_.lora_mode;
    s.dtype = options_.lora_dtype;
    return s;
  }

  LoraStateInfo clear_lora() override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    options_.lora_path.clear();
    if (inner_) return inner_->clear_lora();
    return {};
  }

  LexotomyStats set_lexotomy(const LexotomyConfig& cfg) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    lexotomy_cfg_ = cfg;
    has_lexotomy_override_ = true;
    if (inner_) {
      lexotomy_stats_ = inner_->set_lexotomy(cfg);
      return lexotomy_stats_;
    }
    LexotomyStats pending;
    pending.pending = true;
    lexotomy_stats_ = pending;
    return pending;
  }

  LexotomyConfig get_lexotomy() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_lexotomy();
    return lexotomy_cfg_;
  }

  LexotomyStats get_lexotomy_stats() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_lexotomy_stats();
    return lexotomy_stats_;
  }

 private:
  RuntimeOptions options_;
  mutable std::mutex api_mutex_;
  std::unique_ptr<EngineGenerator> inner_;
  std::atomic<bool> loaded_{false};
  int primary_device_ = -1;
  int sidecar_device_ = -1;
  bool has_steering_override_ = false;
  SteeringConfig steering_cfg_;
  std::vector<SculptPinSpec> sculpt_locks_;
  bool has_lexotomy_override_ = false;
  LexotomyConfig lexotomy_cfg_;
  LexotomyStats lexotomy_stats_;
  bool has_bus_override_ = false;
  std::string bus_adapter_path_;
  std::string bus_encoder_path_;
  bool has_tap_override_ = false;
  std::string tap_socket_override_;
  bool tap_all_visits_override_ = false;
  bool has_ext_tap_sink_ = false;
  ExternalTapSink ext_tap_sink_{};
  bool ext_tap_all_visits_ = false;
  bool has_breath_override_ = false;
  LoopBreathConfig breath_cfg_;
  std::vector<std::int32_t> logit_bias_ids_;
  std::vector<float> logit_bias_vals_;
};

}  // namespace

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<ManagedEngineGenerator>(options);
}

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options, Weights weights, Ablation ablation) {
  return std::make_unique<EngineGenerator>(options, std::move(weights), std::move(ablation));
}


}  // namespace ingine::model
