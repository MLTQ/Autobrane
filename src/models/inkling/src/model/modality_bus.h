// Native C++/CUDA L5 Modality Bus: frozen Whisper audio encoder (reading HuggingFace model.safetensors
// directly), exact Slaney log-mel spectrogram, WAV/PCM decoder, procedural acoustic calibration corpus,
// closed-form Ridge regression solver (Cholesky with validation alpha selection), and .safetensors adapter I/O.
#pragma once

#include "ingine/generator.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::model {

// Decodes a WAV buffer (PCM 8/16/24/32-bit int or IEEE f32, any sample rate/channels) into 16 kHz mono float [-1, 1].
// Returns empty vector and sets `err` on failure.
std::vector<float> decode_wav_16k(std::span<const std::uint8_t> bytes, std::string& err);

// Decodes WAV natively, or falls back to `ffmpeg` CLI for MP3/FLAC/OGG/M4A/WEBM into 16 kHz mono float [-1, 1].
std::vector<float> decode_audio_16k(std::span<const std::uint8_t> bytes, std::string_view format_hint, std::string& err);

// Writes 16 kHz mono float PCM [-1, 1] as standard 16-bit PCM WAV bytes.
std::vector<std::uint8_t> encode_wav_16k(std::span<const float> pcm16k);

// Generates a built-in deterministic acoustic calibration corpus (pitch, burst counts, dry vs reverberant room,
// sweeps, dual-event orderings, alarms, rain/engine/chords) for zero-dependency native Ridge fitting.
struct AcousticCalibrationItem {
  std::string text;
  std::vector<float> pcm16k;
};
std::vector<AcousticCalibrationItem> synthesize_acoustic_corpus(int seed = 42);

// Synthesizes a single named quick-test acoustic clip ("bursts_3", "reverb_bell", "pitch_high", "order_low_high",
// "alarm_siren", "rain_noise") for immediate live probing in the desktop loader.
std::vector<float> synthesize_test_clip(std::string_view preset);

// Auto-discovers a cached HuggingFace Whisper safetensors file (preferring whisper-small.en / small / base / tiny).
std::string discover_default_whisper_path();

// Native CUDA Whisper encoder (auto-detects tiny/base/small/medium/large from safetensors shapes).
// Prefers a secondary CUDA device (e.g. sidecar GPU) when available so 0 MB is used on the primary LLM GPU.
class WhisperEncoder {
 public:
  explicit WhisperEncoder(const std::filesystem::path& safetensors_path, int preferred_device = -1);
  ~WhisperEncoder();
  WhisperEncoder(const WhisperEncoder&) = delete;
  WhisperEncoder& operator=(const WhisperEncoder&) = delete;

  int d_model() const;
  int n_mels() const;
  int n_layers() const;
  int device() const;
  const std::string& path() const;

  // Encodes 16 kHz mono PCM into `slots` temporal-pooled encoder hidden vectors [slots * d_model] (FP32).
  std::vector<float> encode_slots(std::span<const float> pcm16k, int slots);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Closed-form Ridge linear map W: R^{d_in} -> R^{2304} + bias + input standardization, stored in .safetensors.
struct RidgeAdapter {
  BusAdapterInfo info;
  std::vector<float> weight;     // [d_out, d_in] row-major
  std::vector<float> bias;       // [d_out]
  std::vector<float> slot_bias;  // optional [slots, d_out] (empty if unused)
  std::vector<float> x_mean;     // [d_in]
  std::vector<float> x_std;      // [d_in]
  float target_rms = 0.0f;

  // Projects `n_rows` encoder vectors [n_rows, d_in] into BF16 [n_rows, 2304] L5 hidden states.
  // If `placebo` is true, applies a deterministic norm-matched channel permutation per row.
  std::vector<std::uint16_t> project_bf16(std::span<const float> x_rows, int n_rows, bool placebo,
                                          float* out_rms = nullptr) const;
};

// Loads a Ridge adapter .safetensors file.
RidgeAdapter load_ridge_adapter(const std::filesystem::path& path);

// Solves closed-form Ridge regression (X^T X + alpha I) W^T = X^T Y with optional validation grid search over alpha
// (when `alpha <= 0`), writes `out_path` (.safetensors) + sidecar `.json`, and returns the fitted adapter.
struct RidgeFitOutput {
  RidgeAdapter adapter;
  int n_train = 0;
  int n_val = 0;
  float alpha = 0.0f;
  float val_cos = 0.0f;
  float val_r2 = 0.0f;
  double solve_ms = 0.0;
};

RidgeFitOutput fit_and_save_ridge_adapter(std::span<const float> X_all,  // [n_clips * slots, d_in]
                                          std::span<const float> Y_all,  // [n_clips * slots, 2304]
                                          int n_clips, int slots, int d_in, int layer, PatchPoint point,
                                          float fixed_alpha, const std::string& label,
                                          const std::string& encoder_path, const std::filesystem::path& out_path);

}  // namespace ingine::model
