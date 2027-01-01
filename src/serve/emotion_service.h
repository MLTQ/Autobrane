#pragma once

#include "autobrane/backend.h"
#include "autobrane/mechinterp.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace autobrane {

// Canonical 12-emotion affective circumplex from Anthropic (2026)
// "Emotion Concepts and their Function in a Large Language Model".
inline constexpr int kNumCoreEmotions = 12;

struct EmotionAxisSpec {
  std::string slug;
  std::string label;
  std::string cluster;       // K-means cluster name (Paper Table 12)
  std::string color_hex;     // Semantic spoke accent color
  float nominal_valence;     // [-1, +1]
  float nominal_arousal;     // [-1, +1]
  std::vector<std::string> synonyms;  // Used for probe-vs-SelfIE agreement checks
};

struct EmotionVectorRecord {
  std::string slug;
  std::string label;
  std::string cluster;
  std::string color_hex;
  float nominal_valence = 0.0f;
  float nominal_arousal = 0.0f;
  float pca_valence = 0.0f;        // Empirical PC1 of the 12 emotion vectors
  float pca_arousal = 0.0f;        // Empirical PC2 of the 12 emotion vectors
  float neutral_cos_mean = 0.0f;   // Baseline cosine similarity on neutral passages
  float neutral_cos_std = 0.05f;   // Baseline std on neutral passages (floored for z-scores)
  float snr = 0.0f;                // Separation SNR on calibration stories vs neutral
  std::vector<float> unit_vector;  // Unit-L2 residual direction [H]
  std::vector<std::string> top_tokens;     // Paper Table 1 logit-lens top promoted tokens
  std::vector<std::string> bottom_tokens;  // Paper Table 1 logit-lens top suppressed tokens
};

struct EmotionBank {
  std::string model_key;
  std::string model_family;
  int hidden_dim = 0;
  int num_layers = 0;
  int layer = -1;                  // Model layer where vectors were extracted (~67% depth)
  int tap_index = -1;              // Index into default_tap_layers (-1 if not a default tap)
  int neutral_pcs_removed = 0;     // Number of neutral-variance PCs projected out (>=50% var)
  float typical_residual_norm = 1.0f;
  double calibrate_ms = 0.0;
  std::string calibrated_at;
  std::vector<EmotionVectorRecord> emotions;  // Always size kNumCoreEmotions when calibrated
  std::vector<float> cosine_matrix;           // [12 * 12] pairwise cosine similarity
  // Orthonormal basis of the emotion subspace [basis_rank * H] for clean subspace projection
  int basis_rank = 0;
  std::vector<float> ortho_basis;
};

struct EmotionProbeResult {
  std::string model_key;
  int layer = -1;
  int tap_index = -1;
  int num_tokens = 0;
  std::vector<std::string> token_texts;
  std::vector<int32_t> token_ids;
  std::array<float, kNumCoreEmotions> last_cos{};
  std::array<float, kNumCoreEmotions> mean_cos{};
  std::array<float, kNumCoreEmotions> peak_cos{};
  std::array<float, kNumCoreEmotions> last_z{};
  std::array<float, kNumCoreEmotions> mean_z{};
  std::vector<float> per_token_cos;  // [T * 12]
  std::vector<float> per_token_z;    // [T * 12]
  float valence = 0.0f;
  float arousal = 0.0f;
  int dominant_idx = 0;
  std::string dominant_slug;
  std::string dominant_label;
  std::vector<float> last_residual;  // [H] FP32
  double elapsed_ms = 0.0;
};

struct EmotionSelfIEReq {
  std::string prompt_style = "affect_fewshot";  // "affect_fewshot" | "first_person" | "concept_default"
  std::string source_mode = "full";             // "full" | "emotion_subspace" | "both" | "synthetic"
  int inject_layer = -1;
  int max_tokens = 14;
  int token_index = -1;                         // Optional index into last cached probe residuals
  std::string emotion_slug;                     // Optional single emotion slug to SelfIE-verify
  std::vector<float> weights;                   // Optional [12] weights from starchart point click
  std::vector<float> residual;                  // Optional explicit [H] residual vector
  bool force = false;                           // Allow attempting SelfIE even on non-LLM vocabs
  bool wait_lock = true;
};

struct EmotionSelfIEResult {
  bool applicable = true;
  std::string inapplicable_reason;
  std::string model_key;
  std::string prompt_style;
  std::string source_mode;
  std::string source_label;
  std::string verbalization;
  std::string subspace_verbalization;
  std::array<float, kNumCoreEmotions> starchart_cos{};
  std::array<float, kNumCoreEmotions> starchart_z{};
  float valence = 0.0f;
  float arousal = 0.0f;
  int dominant_idx = -1;
  std::string dominant_slug;
  std::string dominant_label;
  bool probe_agreement = false;
  std::vector<std::string> matched_emotions;
  std::vector<std::string> logit_lens_top;
  double latency_ms = 0.0;
};

// Native C++20 Emotion Concept Probing, Starchart Projection & SelfIE Emotion Identification Service.
// Zero Python: persists calibrated per-model 12-emotion banks to `<data_dir>/emotions/<model>.json`.
class EmotionService {
 public:
  // Static metadata for the 12 circumplex core emotions.
  static const std::vector<EmotionAxisSpec>& core_axes();

  // Returns whether a backend family + capability bitmask supports English SelfIE emotion ID.
  static bool is_selfie_applicable(const ModelInfo& mi, std::string* reason = nullptr);

  // Loads any persisted `<dir>/*.json` calibrated emotion banks into memory (0 B VRAM).
  void load_dir(const std::filesystem::path& dir);

  [[nodiscard]] bool has_bank(const std::string& model_key) const;
  [[nodiscard]] bool get_bank(const std::string& model_key, EmotionBank& out) const;

  // Serializes current calibration status (and optionally base64 FP32 vectors) for a model.
  [[nodiscard]] nlohmann::json bank_to_json(const std::string& model_key,
                                            const ModelInfo* mi = nullptr,
                                            bool include_vectors = false) const;

  // Calibrates the 12-emotion bank on `backend` using Paper Part 1 story-mean centering +
  // neutral-transcript PCA denoising (projecting out PCs explaining >=50% neutral variance).
  EmotionBank calibrate(ModelBackend& backend, const std::string& model_key,
                        const std::filesystem::path& save_dir, int layer_override = -1,
                        bool denoise_neutral_pca = true);

  // Probes arbitrary text / transcript token-by-token on the calibrated emotion bank.
  EmotionProbeResult probe_text(ModelBackend& backend, const std::string& model_key,
                                const std::string& text, bool cache_tokens = true);

  // Runs SelfIE-style emotion self-identification on a live residual, probed token, or starchart point.
  EmotionSelfIEResult run_selfie(ModelBackend& backend, const std::string& model_key,
                                 const EmotionSelfIEReq& req) const;

  // Builds a SteeringSpec / SteeringRecord direction for a calibrated emotion slug.
  bool get_emotion_direction(const std::string& model_key, const std::string& slug,
                             std::vector<float>& out_dir, EmotionVectorRecord* out_meta = nullptr,
                             int* out_layer = nullptr, int* out_num_layers = nullptr) const;

  // Helper: projects a single residual [H] against a bank -> cosines, z-scores, valence, arousal.
  static void project_residual(const EmotionBank& bank, const float* residual,
                               std::array<float, kNumCoreEmotions>& out_cos,
                               std::array<float, kNumCoreEmotions>& out_z,
                               float& out_valence, float& out_arousal, int& out_dominant);

  // Helper: projects a residual onto the bank's orthonormalized emotion subspace [H].
  static std::vector<float> project_to_emotion_subspace(const EmotionBank& bank,
                                                        const std::vector<float>& residual);

  // Helper: synthesizes a residual [H] from 12 starchart spoke weights.
  static std::vector<float> synthesize_from_weights(const EmotionBank& bank,
                                                    const std::vector<float>& weights);

  // Helper: selects the optimal mid-late (~67% depth) layer and matching tap index.
  static std::pair<int, int> choose_emotion_layer(const ModelInfo& mi, int layer_override = -1);

  // Helper: base64 FP32 encode/decode for compact wire & disk storage.
  static std::string encode_f32_b64(const std::vector<float>& v);
  static std::vector<float> decode_f32_b64(const std::string& b64);

  // Builds SelfIE prompt prefix/suffix for the requested prompt_style.
  static std::pair<std::string, std::string> selfie_prompt_for_style(const std::string& style);

 private:
  struct CachedProbe {
    int hidden_dim = 0;
    int num_tokens = 0;
    std::vector<std::string> token_texts;
    std::vector<float> token_residuals;  // [T * H]
  };

  static void rebuild_ortho_basis(EmotionBank& bank);
  static bool save_bank_atomic(const std::filesystem::path& path, const EmotionBank& bank);
  static bool load_bank_file(const std::filesystem::path& path, EmotionBank& out);
  static std::string utc_now_iso8601();

  mutable std::mutex mu_;
  std::map<std::string, EmotionBank> banks_;
  std::map<std::string, CachedProbe> last_probes_;
};

}  // namespace autobrane
