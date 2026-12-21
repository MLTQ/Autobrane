// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "model/speculation.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace qwunner::model {

std::optional<SpeculationMode> parse_speculation_mode(std::string_view s) {
  if (s == "auto") return SpeculationMode::Auto;
  if (s == "dflash" || s == "dmtp") return SpeculationMode::DFlash;
  if (s == "mtp") return SpeculationMode::Mtp;
  if (s == "lookup") return SpeculationMode::Lookup;
  if (s == "none" || s == "off") return SpeculationMode::None;
  return std::nullopt;
}

const char* to_string(SpeculationMode m) {
  switch (m) {
    case SpeculationMode::Auto: return "auto";
    case SpeculationMode::DFlash: return "dflash";
    case SpeculationMode::Mtp: return "mtp";
    case SpeculationMode::Lookup: return "lookup";
    case SpeculationMode::None: return "none";
  }
  return "?";
}

const char* to_string(SpecSource s) {
  switch (s) {
    case SpecSource::None: return "none";
    case SpecSource::Model: return "model";
    case SpecSource::Lookup: return "lookup";
  }
  return "?";
}

SpeculationController::SpeculationController(SpeculationMode mode, int max_model, int max_lookup)
    : mode_(mode),
      max_model_(std::clamp(max_model, 0, kMaxModelDrafts)),
      max_lookup_(std::clamp(max_lookup, 0, kMaxLookupDrafts)) {
  if (mode_ == SpeculationMode::DFlash || max_model_ > kMaxMtpDrafts) {
    model_accept_ = kDflashAcceptance;
  }
}

int SpeculationController::window_index(int window) noexcept {
  for (std::size_t i = 0; i < kLookupWindows.size(); ++i) {
    if (kLookupWindows[i] == window) return static_cast<int>(i);
  }
  return -1;
}

double SpeculationController::lookup_acceptance(int window) const noexcept {
  const int i = window_index(window);
  return i >= 0 ? lookup_accept_[static_cast<std::size_t>(i)]
                : *std::min_element(lookup_accept_.begin(), lookup_accept_.end());
}

double SpeculationController::lookup_prob(float token_prob, int window) const noexcept {
  if (token_prob > 0.0f && token_prob <= 1.0f) return static_cast<double>(token_prob);
  return lookup_acceptance(window);
}

double SpeculationController::step_latency(int T) const noexcept {
  const double t = static_cast<double>(std::clamp(T, 1, kMaxWidth));
  return base_ * (1.0 + token_share_ * t);
}

double SpeculationController::expected_tokens(SpecSource source, int k, double p) const noexcept {
  double tokens = 1.0, run = 1.0;
  if (source == SpecSource::Model) {
    for (int i = 0; i < std::clamp(k, 0, max_model_); ++i) {
      tokens += (run *= model_accept_[static_cast<std::size_t>(i)]);
    }
  } else if (source == SpecSource::Lookup) {
    for (int i = 0; i < std::clamp(k, 0, kMaxLookupDrafts); ++i) {
      tokens += (run *= p);
    }
  }
  return tokens;
}

SpecDecision SpeculationController::decide(int model_drafts_avail, int lookup_drafts_avail,
                                           float lookup_token_prob, int lookup_window) {
  const bool use_model = mode_ == SpeculationMode::Auto || mode_ == SpeculationMode::Mtp ||
                         mode_ == SpeculationMode::DFlash;
  const bool use_lookup = mode_ == SpeculationMode::Auto || mode_ == SpeculationMode::Lookup;
  const int kmod = use_model ? std::clamp(model_drafts_avail, 0, max_model_) : 0;
  const int klook = use_lookup ? std::clamp(lookup_drafts_avail, 0, max_lookup_) : 0;
  const double p = lookup_prob(lookup_token_prob, lookup_window);
  const auto value = [&](SpecSource source, int k) {
    return expected_tokens(source, k, p) / step_latency(1 + k);
  };

  if (mode_ == SpeculationMode::DFlash) {
    SpecDecision d{kmod > 0 ? SpecSource::Model : SpecSource::None, kmod,
                   kmod > 0 ? value(SpecSource::Model, kmod) : 1.0 / step_latency(1)};
    ++stats_[static_cast<std::size_t>(d.source)].decisions;
    return d;
  }

  SpecDecision best{SpecSource::None, 0, 1.0 / step_latency(1)};
  const bool dflash_mode = max_model_ > kMaxMtpDrafts;
  for (int k = 1; k <= std::max(kmod, klook); ++k) {
    if (k <= kmod && (!dflash_mode || k == kmod)) {
      const double v = value(SpecSource::Model, k);
      if (v > best.value * (1.0 + 1e-9)) best = {SpecSource::Model, k, v};
    }
    if (k <= klook) {
      const double v = value(SpecSource::Lookup, k);
      if (v > best.value * (1.0 + 1e-9)) best = {SpecSource::Lookup, k, v};
    }
  }
  if (!dflash_mode && (kmod > 0 || klook > 0) && ++since_probe_ >= kProbeInterval) {
    const SpecSource src = best.source != SpecSource::None
                               ? best.source
                               : (kmod > 0 ? SpecSource::Model : SpecSource::Lookup);
    const int avail = (src == SpecSource::Model) ? kmod : klook;
    const int wider = best.k + 1 <= avail ? best.k + 1 : 0;
    const int narrower = best.k - 1 >= 1 ? best.k - 1 : 0;
    const int k = probe_wider_ ? (wider ? wider : narrower) : (narrower ? narrower : wider);
    if (k > 0) {
      const double pv = value(src, k);
      const double lost = std::max(0.0, best.value - pv) * step_latency(1 + k) /
                          (best.value * step_latency(1 + best.k));
      const double interval = std::min(static_cast<double>(kMaxProbeInterval), lost / kProbeBudget);
      if (static_cast<double>(since_probe_) >= interval) {
        probe_wider_ = (k < best.k);
        best = {src, k, pv, true};
        since_probe_ = 0;
        ++probes_;
      }
    }
  }
  ++stats_[static_cast<std::size_t>(best.source)].decisions;
  return best;
}

int SpeculationController::trim_dflash_width(int kd, std::span<const float> draft_conf,
                                             bool greedy) const noexcept {
  if (kd <= 1 || static_cast<int>(draft_conf.size()) < kd) return kd;
  struct ConfRule {
    double tau = 0.0;
    int kmin = 3;
    bool from_env = false;
  };
  static const ConfRule rule = [] {
    const char* e = std::getenv("QWUNNER_SPEC_CONF");
    if (e == nullptr || e[0] == '\0') return ConfRule{0.0, 3, false};
    char* end = nullptr;
    const double tau = std::strtod(e, &end);
    const int kmin = (end != nullptr && *end == '/') ? std::atoi(end + 1) : 2;
    return ConfRule{tau, std::max(1, kmin), true};
  }();
  if (rule.from_env) {
    if (rule.tau <= 0.0) return kd;
    double run = 1.0;
    int k = 0;
    while (k < kd) {
      const double p =
          std::clamp(static_cast<double>(draft_conf[static_cast<std::size_t>(k)]), 0.0, 1.0);
      if (run * p < rule.tau) break;
      run *= p;
      ++k;
    }
    return std::min(kd, std::max(k, rule.kmin));
  }

  // Cost-model optimal verify width: choose k in [kmin..kd] maximizing E[toks(k)] / L(1+k).
  // Under stochastic rejection sampling (T > 0), raw top-1 softmax confidence underestimates
  // acceptance, so blend gently with the empirical per-slot acceptance rate.
  const int kmin = std::min(kd, rule.kmin);
  double run = 1.0;
  double exp_toks = 1.0;
  int best_k = kmin;
  double best_rate = -1.0;
  for (int i = 0; i < kd; ++i) {
    const double raw_p =
        std::clamp(static_cast<double>(draft_conf[static_cast<std::size_t>(i)]), 0.0, 1.0);
    const double emp_p = model_accept_[static_cast<std::size_t>(std::min(i, kMaxModelDrafts - 1))];
    const double p = greedy ? raw_p : std::max(raw_p, 0.5 * (raw_p + emp_p));
    run *= p;
    exp_toks += run;
    const int k = i + 1;
    if (k >= kmin) {
      const double rate = exp_toks / step_latency(1 + k);
      if (rate > best_rate * (1.0 + 1e-9)) {
        best_rate = rate;
        best_k = k;
      }
    }
  }
  return best_k;
}

void SpeculationController::record_step(int T, double seconds) {
  if (T < 1 || T > kMaxWidth || !(seconds > 0.0) || !std::isfinite(seconds)) return;
  ++measured_[static_cast<std::size_t>(T - 1)];
  const double t = static_cast<double>(T);
  if (!measured_any_) {
    base_ = std::max(0.1 * seconds, seconds) / (1.0 + token_share_ * t);
    recent_width_ = t;
    measured_any_ = true;
    return;
  }
  const double err = seconds - base_ * (1.0 + token_share_ * t);
  const double dt = t - recent_width_;
  if (std::fabs(dt) >= 0.5) {
    token_share_ = std::clamp(token_share_ + kTokenShareRate * err * dt / (base_ * (dt * dt + 0.25)),
                              kMinTokenShare, kMaxTokenShare);
  }
  base_ = std::max(1e-6, base_ + kBaseAlpha * err / (1.0 + token_share_ * t));
  recent_width_ += kBaseAlpha * (t - recent_width_);
}

void SpeculationController::age_model(int offered) noexcept {
  for (int i = std::max(offered, 0); i < max_model_; ++i) {
    model_weight_[static_cast<std::size_t>(i)] =
        std::max(kMinWeight, model_weight_[static_cast<std::size_t>(i)] * kWeightDecay);
  }
}

void SpeculationController::record_model_outcome(int offered, int accepted) {
  if (offered <= 0) return;
  accepted = std::clamp(accepted, 0, offered);
  const int obs = std::min({offered, accepted + 1, max_model_});
  for (int i = 0; i < obs; ++i) {
    double& w = model_weight_[static_cast<std::size_t>(i)];
    w = std::min(kMaxWeight, w + 1.0);
    model_accept_[static_cast<std::size_t>(i)] +=
        ((i < accepted ? 1.0 : 0.0) - model_accept_[static_cast<std::size_t>(i)]) / w;
  }
  age_model(offered);
  auto& s = stats_[static_cast<std::size_t>(SpecSource::Model)];
  ++s.rounds;
  s.drafts_offered += static_cast<std::uint64_t>(offered);
  s.drafts_accepted += static_cast<std::uint64_t>(accepted);
}

void SpeculationController::record_lookup_outcome(int window, int offered, int accepted) {
  if (offered <= 0) return;
  accepted = std::clamp(accepted, 0, offered);
  if (const int w = window_index(window); w >= 0) {
    double& a = lookup_accept_[static_cast<std::size_t>(w)];
    for (int i = 1; i <= std::min(offered, accepted + 1); ++i) {
      a += kLookupAlpha * ((i <= accepted ? 1.0 : 0.0) - a);
    }
  }
  auto& s = stats_[static_cast<std::size_t>(SpecSource::Lookup)];
  ++s.rounds;
  s.drafts_offered += static_cast<std::uint64_t>(offered);
  s.drafts_accepted += static_cast<std::uint64_t>(accepted);
}

void SpeculationController::record_plain_round() {
  age_model(0);
  ++stats_[static_cast<std::size_t>(SpecSource::None)].rounds;
}

double SpeculationController::tokens_per_round() const noexcept {
  std::uint64_t rounds = 0, tokens = 0;
  for (const auto& s : stats_) {
    rounds += s.rounds;
    tokens += s.rounds + s.drafts_accepted;
  }
  return rounds ? static_cast<double>(tokens) / static_cast<double>(rounds) : 0.0;
}

}  // namespace qwunner::model
