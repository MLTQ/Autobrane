// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace qwunner::model {

enum class SpeculationMode : std::uint8_t { Auto = 0, DFlash = 1, Mtp = 2, Lookup = 3, None = 4 };
enum class SpecSource : std::uint8_t { None = 0, Model = 1, Lookup = 2 };

std::optional<SpeculationMode> parse_speculation_mode(std::string_view s);
const char* to_string(SpeculationMode m);
const char* to_string(SpecSource s);

struct SpecDecision {
  SpecSource source = SpecSource::None;
  int k = 0;            // draft count; verify width T = 1 + k
  double value = 0.0;   // expected committed tokens/s
  bool probe = false;
  int width() const noexcept { return 1 + k; }
};

struct SpecSourceStats {
  std::uint64_t decisions = 0;
  std::uint64_t rounds = 0;
  std::uint64_t drafts_offered = 0;
  std::uint64_t drafts_accepted = 0;
  double tokens_per_round() const noexcept {
    return rounds ? double(drafts_accepted + rounds) / double(rounds) : 0.0;
  }
  double acceptance() const noexcept {
    return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
  }
};

// Online cost-model controller choosing (None | DFlash2/MTP | PromptLookup, k) to maximize
// expected committed tok/s = (1 + sum_{i=1..k} prod_{j=1..i} a_j) / L(1 + k).
class SpeculationController {
 public:
  static constexpr int kMaxWidth = 8;
  static constexpr int kMaxMtpDrafts = 3;
  static constexpr int kMaxDflashDrafts = 7;
  static constexpr int kMaxModelDrafts = 7;
  static constexpr int kMaxLookupDrafts = 7;
  static constexpr std::array<int, 3> kLookupWindows{8, 4, 2};
  static constexpr std::array<double, kMaxModelDrafts> kMtpAcceptance{
      0.70, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45};
  static constexpr std::array<double, kMaxModelDrafts> kDflashAcceptance{
      0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68};
  static constexpr double kStartWeight = 10.0;
  static constexpr double kMaxWeight = 50.0;
  static constexpr double kMinWeight = 5.0;
  static constexpr double kWeightDecay = 0.99;
  static constexpr double kLookupAlpha = 0.05;
  // primary GPU default priors: ~6.5 ms base step, ~10% per extra verify token with MoE dedup.
  static constexpr double kBaseSeconds = 0.0065;
  static constexpr double kTokenShare = 0.10;
  static constexpr double kBaseAlpha = 0.2;
  static constexpr double kTokenShareRate = 0.08;
  static constexpr double kMinTokenShare = 0.01;
  static constexpr double kMaxTokenShare = 0.5;
  static constexpr int kProbeInterval = 32;
  static constexpr int kMaxProbeInterval = 128;
  static constexpr double kProbeBudget = 0.004;

  explicit SpeculationController(SpeculationMode mode, int max_model = kMaxMtpDrafts,
                                 int max_lookup = kMaxLookupDrafts);

  SpecDecision decide(int model_drafts_avail, int lookup_drafts_avail, float lookup_token_prob,
                      int lookup_window = 0);

  // Confidence-adaptive verify width trimming for DFlash2/DMTP: maximizes expected committed
  // tokens / step_latency(1 + k) using the online cost model and drafter confidences
  // (override via QWUNNER_SPEC_CONF="tau/kmin", "0" disables).
  int trim_dflash_width(int kd, std::span<const float> draft_conf,
                        bool greedy = true) const noexcept;

  void record_step(int T, double seconds);
  void record_model_outcome(int offered, int accepted);
  void record_lookup_outcome(int window, int offered, int accepted);
  void record_plain_round();

  double step_latency(int T) const noexcept;
  double lookup_acceptance(int window) const noexcept;
  const SpecSourceStats& stats(SpecSource s) const noexcept { return stats_[size_t(s)]; }
  SpeculationMode mode() const noexcept { return mode_; }
  double tokens_per_round() const noexcept;

 private:
  static int window_index(int window) noexcept;
  double lookup_prob(float token_prob, int window) const noexcept;
  double expected_tokens(SpecSource source, int k, double p) const noexcept;
  void age_model(int offered) noexcept;

  SpeculationMode mode_;
  int max_model_;
  int max_lookup_;
  double base_ = kBaseSeconds;
  double token_share_ = kTokenShare;
  double recent_width_ = 1.0;
  bool measured_any_ = false;
  std::array<std::uint64_t, kMaxWidth> measured_{};
  std::array<double, kMaxModelDrafts> model_accept_ = kMtpAcceptance;
  std::array<double, kMaxModelDrafts> model_weight_{kStartWeight, kStartWeight, kStartWeight,
                                                    kStartWeight, kStartWeight, kStartWeight,
                                                    kStartWeight};
  std::array<double, kLookupWindows.size()> lookup_accept_{0.8, 0.8, 0.8};
  std::array<SpecSourceStats, 3> stats_{};
  int since_probe_ = 0;
  bool probe_wider_ = false;
  std::uint64_t probes_ = 0;
};

}  // namespace qwunner::model
