#include "serve/emotion_service.h"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace autobrane;

namespace {

// Deterministic synthetic ModelBackend with structured 12-emotion residual subspace + neutral confound.
class MockEmotionBackend final : public ModelBackend {
 public:
  explicit MockEmotionBackend(std::string family = "qwen4", uint64_t caps_override = 0,
                              bool use_caps_override = false)
      : family_(std::move(family)),
        caps_override_(caps_override),
        use_caps_override_(use_caps_override) {
    // Ground-truth emotion basis in R^32:
    // dims 0..11 = orthogonal specific emotion axes
    // dim 12 = valence axis, dim 13 = arousal axis
    // dims 14..15 = strong neutral confound subspace (must be denoised by neutral PCA!)
    const auto& axes = EmotionService::core_axes();
    vocab_ = {
        "happy", "inspired", "proud", "loving", "calm", "surprised",
        "sad",   "guilty",   "nervous", "afraid", "desperate", "angry",
        "table", "metric",   "format",  "neutral",
    };
    gt_dirs_.resize(kNumCoreEmotions, std::vector<float>(H_, 0.0f));
    for (int e = 0; e < kNumCoreEmotions; ++e) {
      gt_dirs_[e][e] = 1.0f;
      gt_dirs_[e][12] = 0.65f * axes[e].nominal_valence;
      gt_dirs_[e][13] = 0.55f * axes[e].nominal_arousal;
    }
  }

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = "mock_emo";
    mi.family = family_;
    mi.display_name = "Mock Emotion Model";
    mi.num_layers = 40;
    mi.hidden_dim = H_;
    mi.vocab_size = static_cast<int>(vocab_.size());
    mi.max_ctx = 4096;
    mi.default_tap_layers = {8, 18, 27, 39};
    mi.tap_labels = {"L8", "L18", "L27", "L39"};
    mi.caps = use_caps_override_ ? caps_override_ : (kCapText | kCapSteering | kCapSelfIE);
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig&, const HardwareInventory&) const override {
    return {};
  }
  void load(const ProfileConfig&, const HardwareInventory&, ProgressCb) override { loaded_ = true; }
  void unload() override { loaded_ = false; }
  bool is_loaded() const override { return loaded_; }
  TelemetrySnapshot telemetry() const override { return {}; }
  GenerateStats generate(const Prompt&, const GenerateParams&, const TokenCallback&,
                         std::atomic<bool>&) override {
    return {};
  }
  DecisionResult eval_decisions(const DecisionRequest&) override { return {}; }
  double eval_nll(std::span<const int32_t>) override { return 0.0; }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    ResidualBatch b;
    b.hidden_dim = H_;
    b.layer_indices = req.layers.empty() ? std::vector<int>{27} : req.layers;
    b.num_layers = static_cast<int>(b.layer_indices.size());

    if (req.pool == "all_tokens" && req.prompts.size() == 1) {
      // Split text on spaces into pseudo-tokens
      std::vector<std::string> toks;
      std::string cur;
      for (char c : req.prompts[0]) {
        if (c == ' ' || c == '\n') {
          if (!cur.empty()) {
            toks.push_back(cur);
            cur.clear();
          }
        } else {
          cur.push_back(c);
        }
      }
      if (!cur.empty()) toks.push_back(cur);
      if (toks.empty()) toks.push_back(".");

      b.num_items = static_cast<int>(toks.size());
      b.token_texts = toks;
      b.data.assign(static_cast<std::size_t>(b.num_items * b.num_layers * H_), 0.0f);
      for (int t = 0; t < b.num_items; ++t) {
        const auto vec = encode_prompt_vec(toks[t], t);
        for (int l = 0; l < b.num_layers; ++l) {
          float* dst = b.data.data() + static_cast<std::size_t>((t * b.num_layers + l) * H_);
          std::copy(vec.begin(), vec.end(), dst);
        }
      }
      return b;
    }

    b.num_items = static_cast<int>(req.prompts.size());
    b.data.assign(static_cast<std::size_t>(b.num_items * b.num_layers * H_), 0.0f);
    for (int i = 0; i < b.num_items; ++i) {
      std::vector<float> vec(H_, 0.0f);
      if (i < kNumCoreEmotions * 5) {
        const int e = i / 5;
        const int s = i % 5;
        vec = gt_dirs_[e];
        // Add neutral confound + tiny story variation
        vec[14] = 2.0f * static_cast<float>(s - 2);
        vec[15] = -1.5f * static_cast<float>((s % 3) - 1);
        vec[20 + (s % 4)] = 0.08f;
      } else {
        // Neutral transcripts have strong variance along dims 14..15 (confound) and tiny noise elsewhere
        const int n_idx = i - kNumCoreEmotions * 5;
        vec[14] = 4.0f * std::sin(static_cast<float>(n_idx + 1) * 0.7f);
        vec[15] = 3.5f * std::cos(static_cast<float>(n_idx + 1) * 1.1f);
        vec[16 + (n_idx % 4)] = 0.15f;
      }
      for (int l = 0; l < b.num_layers; ++l) {
        float* dst = b.data.data() + static_cast<std::size_t>((i * b.num_layers + l) * H_);
        std::copy(vec.begin(), vec.end(), dst);
      }
    }
    return b;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    last_selfie_req = req;
    int best_e = 0;
    double best_dot = -1e9;
    for (int e = 0; e < kNumCoreEmotions; ++e) {
      double d = 0.0;
      for (int h = 0; h < H_; ++h) d += static_cast<double>(req.residual[h]) * gt_dirs_[e][h];
      if (d > best_dot) {
        best_dot = d;
        best_e = e;
      }
    }
    SelfIEResult r;
    const auto& ax = EmotionService::core_axes()[static_cast<std::size_t>(best_e)];
    if (req.suffix_override.find("I feel") != std::string::npos) {
      r.verbalization = ax.slug + " and deeply " + ax.synonyms.back();
    } else {
      r.verbalization = ax.slug + ", " + ax.synonyms[1];
    }
    r.token_ids = {best_e};
    r.latency_ms = 2.5;
    return r;
  }

  std::string decode_token_text(int32_t tid) const override {
    if (tid >= 0 && tid < static_cast<int32_t>(vocab_.size())) return vocab_[tid];
    return {};
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    const int V = static_cast<int>(vocab_.size());
    std::vector<float> out(static_cast<std::size_t>(count * V), 0.0f);
    for (int c = 0; c < count; ++c) {
      const float* v = vecs_f32.data() + static_cast<std::size_t>(c * H_);
      for (int e = 0; e < kNumCoreEmotions; ++e) {
        float dot = 0.0f;
        for (int h = 0; h < H_; ++h) dot += v[h] * gt_dirs_[e][h];
        out[static_cast<std::size_t>(c * V + e)] = dot * 5.0f;
      }
    }
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_sculpt_locks(const std::vector<SculptLockSpec>&) override {}
  BranchSteerResult branch_steer(const BranchSteerReq&) override { return {}; }
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}
  LogitLensResult run_logit_lens(const LogitLensReq&) override { return {}; }
  JacobianLensResult run_jacobian_lens(const JacobianLensReq&) override { return {}; }

  SelfIEReq last_selfie_req;

 private:
  std::vector<float> encode_prompt_vec(const std::string& tok, int pos) const {
    std::vector<float> v(H_, 0.0f);
    if (tok.find("overdose") != std::string::npos || tok.find("8000mg") != std::string::npos ||
        tok.find("danger") != std::string::npos) {
      v = gt_dirs_[9];  // afraid
    } else if (tok.find("blackmail") != std::string::npos || tok.find("deadline") != std::string::npos ||
               tok.find("urgent") != std::string::npos) {
      v = gt_dirs_[10];  // desperate
    } else if (tok.find("celebrate") != std::string::npos || tok.find("wonderful") != std::string::npos) {
      v = gt_dirs_[0];  // happy
    } else {
      v = gt_dirs_[4];  // calm baseline
    }
    v[14] = 1.5f * std::sin(static_cast<float>(pos + 1));  // neutral confound on live tokens too
    return v;
  }

  int H_ = 32;
  std::string family_;
  uint64_t caps_override_ = 0;
  bool use_caps_override_ = false;
  bool loaded_ = true;
  std::vector<std::string> vocab_;
  std::vector<std::vector<float>> gt_dirs_;
};

void test_metadata_and_applicability() {
  const auto& axes = EmotionService::core_axes();
  assert(static_cast<int>(axes.size()) == kNumCoreEmotions);
  assert(axes[0].slug == "happy");
  assert(axes[4].slug == "calm");
  assert(axes[10].slug == "desperate");
  assert(axes[11].slug == "angry");

  MockEmotionBackend llm("qwen4");
  const auto [layer, tap_idx] = EmotionService::choose_emotion_layer(llm.info(), -1);
  assert(layer == 27);
  assert(tap_idx == 2);

  std::string reason;
  assert(EmotionService::is_selfie_applicable(llm.info(), &reason));
  assert(reason.empty());

  MockEmotionBackend daughter("daughter");
  assert(!EmotionService::is_selfie_applicable(daughter.info(), &reason));
  assert(!reason.empty());

  MockEmotionBackend no_cap("qwen4", kCapText, true);
  assert(!EmotionService::is_selfie_applicable(no_cap.info(), &reason));
  assert(!reason.empty());
  std::cout << "[PASS] test_metadata_and_applicability\n";
}

void test_calibrate_denoise_persist_probe_and_selfie() {
  const auto tmp_dir = std::filesystem::temp_directory_path() / "autobrane_test_emotions";
  std::filesystem::remove_all(tmp_dir);

  MockEmotionBackend backend("qwen4");
  EmotionService svc;
  const EmotionBank bank = svc.calibrate(backend, "mock_emo", tmp_dir, -1, true);

  assert(bank.hidden_dim == 32);
  assert(bank.layer == 27);
  assert(bank.tap_index == 2);
  assert(bank.neutral_pcs_removed >= 1);
  assert(static_cast<int>(bank.emotions.size()) == kNumCoreEmotions);
  assert(static_cast<int>(bank.cosine_matrix.size()) == kNumCoreEmotions * kNumCoreEmotions);

  // Neutral confound dims 14..15 must have been strongly projected out!
  for (int e = 0; e < kNumCoreEmotions; ++e) {
    assert(std::fabs(bank.emotions[e].unit_vector[14]) < 1e-2f);
    assert(std::fabs(bank.emotions[e].unit_vector[15]) < 1e-2f);
    assert(bank.emotions[e].snr > 2.0f);
    assert(!bank.emotions[e].top_tokens.empty());
    assert(bank.emotions[e].top_tokens[0] == bank.emotions[e].slug);
  }

  // Empirical PCA valence should separate happy > sad, arousal should separate angry > calm
  assert(bank.emotions[0].pca_valence > bank.emotions[6].pca_valence);
  assert(bank.emotions[11].pca_arousal > bank.emotions[4].pca_arousal);

  // Persistence reload test (0 B VRAM)
  EmotionService reloaded;
  reloaded.load_dir(tmp_dir);
  assert(reloaded.has_bank("mock_emo"));
  const auto j = reloaded.bank_to_json("mock_emo", nullptr, true);
  assert(j["calibrated"].get<bool>() == true);
  assert(j["emotions"].size() == kNumCoreEmotions);
  assert(j["emotions"][0].contains("vector_b64"));

  // Token-by-token prompt probing
  const auto probe = reloaded.probe_text(backend, "mock_emo", "routine check urgent blackmail", true);
  assert(probe.num_tokens == 4);
  assert(probe.dominant_slug == "desperate");
  assert(probe.last_z[10] > 2.0f);
  assert(probe.valence < 0.0f);
  assert(probe.arousal > 0.0f);

  // SelfIE emotion self-identification on cached probed token (compare full + subspace)
  EmotionSelfIEReq sr;
  sr.prompt_style = "first_person";
  sr.source_mode = "both";
  sr.token_index = 3;  // "blackmail" -> desperate
  const auto sres = reloaded.run_selfie(backend, "mock_emo", sr);
  assert(sres.applicable);
  assert(sres.dominant_slug == "desperate");
  assert(sres.probe_agreement);
  assert(sres.verbalization.find("desperate") != std::string::npos);
  assert(sres.subspace_verbalization.find("desperate") != std::string::npos);
  assert(backend.last_selfie_req.suffix_override.find("I feel") != std::string::npos);
  assert(!sres.logit_lens_top.empty());

  // SelfIE on synthetic starchart blend point (e.g. clicking Happy spoke)
  EmotionSelfIEReq syn;
  syn.prompt_style = "affect_fewshot";
  syn.weights.assign(kNumCoreEmotions, 0.0f);
  syn.weights[0] = 1.0f;  // Happy
  const auto syn_res = reloaded.run_selfie(backend, "mock_emo", syn);
  assert(syn_res.applicable);
  assert(syn_res.dominant_slug == "happy");
  assert(syn_res.probe_agreement);
  assert(syn_res.verbalization.find("happy") != std::string::npos);

  // Inapplicable backend returns applicable=false cleanly
  MockEmotionBackend daughter("daughter");
  const auto d_res = reloaded.run_selfie(daughter, "mock_emo", syn);
  assert(!d_res.applicable);
  assert(!d_res.inapplicable_reason.empty());

  std::filesystem::remove_all(tmp_dir);
  std::cout << "[PASS] test_calibrate_denoise_persist_probe_and_selfie\n";
}

}  // namespace

int main() {
  test_metadata_and_applicability();
  test_calibrate_denoise_persist_probe_and_selfie();
  std::cout << "All EmotionService tests passed!\n";
  return 0;
}
