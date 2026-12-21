// Automatic repetition-loop detection and DRY (Don't Repeat Yourself) sequence-continuation penalties.
// Pure host logic (< 1 us per step on trailing 512 tokens) so both plain decode and speculative decode
// can detect contiguous loops with zero GPU overhead and escape them cleanly without corrupting JSON/code.
#pragma once

#include "ingine/generator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::model {

struct CycleMatch {
  int period = 0;   // cycle length P in tokens (0 = none)
  int repeats = 0;  // contiguous copies at the trailing suffix (>= 2 when period > 0)
  int span = 0;     // period * repeats
};

// Scans the trailing suffix of `tokens` for the longest-span contiguous cycle S^k (period P in [1, max_period]).
inline CycleMatch detect_trailing_cycle(std::span<const std::int32_t> tokens, int max_period = 128) {
  const int n = int(tokens.size());
  CycleMatch best{};
  const int lim = std::min(max_period, n / 2);
  for (int p = 1; p <= lim; ++p) {
    int reps = 1;
    while ((reps + 1) * p <= n) {
      bool eq = true;
      const int a = n - p;
      const int b = n - (reps + 1) * p;
      for (int j = 0; j < p; ++j) {
        if (tokens[a + j] != tokens[b + j]) {
          eq = false;
          break;
        }
      }
      if (!eq) break;
      ++reps;
    }
    if (reps >= 2) {
      const int span = p * reps;
      if (span > best.span) best = {p, reps, span};
    }
  }
  return best;
}

// Early trigger: wakes up DRY escape + cycle-continuation ban as soon as a verbatim contiguous loop forms.
// Does NOT terminate generation — simply nudges/bans the exact continuation token so the model breaks out.
inline bool should_engage_escape(const CycleMatch& c) {
  if (c.period >= 6 && c.repeats >= 2) return true;
  if (c.period >= 4 && c.period <= 5 && c.repeats >= 3) return true;
  if (c.period >= 2 && c.period <= 3 && c.repeats >= 6) return true;
  if (c.period == 1 && c.repeats >= 12) return true;
  return false;
}

// Last-resort failsafe: guarantees termination even if a pathological attractor persists past escape attempts.
inline bool should_hard_stop(const CycleMatch& c) {
  if (c.period >= 4 && c.repeats >= 4 && c.span >= 64) return true;
  if (c.period >= 1 && c.period <= 3 && c.span >= 64) return true;
  return false;
}

struct LogitBiasList {
  std::vector<std::int32_t> ids;
  std::vector<float> vals;
};

// Computes sparse additive logit penalties (negative values) for DRY sequence anti-repetition and,
// when `escape_mode` is active, hard cycle-continuation bans (-1000.0) on any contiguous trailing cycle.
inline LogitBiasList compute_dry_biases(std::span<const std::int32_t> tokens, const Sampling& sampling,
                                        bool escape_mode, int max_entries = 1024) {
  LogitBiasList out;
  const int n = int(tokens.size());
  if (n < 2) return out;

  float mult = sampling.dry_multiplier;
  float base = sampling.dry_base;
  int allowed = std::max(1, sampling.dry_allowed_length);
  int last_n = sampling.dry_penalty_last_n;

  if (escape_mode) {
    if (mult <= 0.0f) {
      mult = 1.5f;
      base = 1.75f;
      allowed = 2;
      last_n = std::max(last_n, 512);
    } else {
      mult = std::max(mult * 1.5f, 1.5f);
      last_n = std::max(last_n, 512);
    }
  }

  std::unordered_map<std::int32_t, float> pen_by_id;

  if (mult > 0.0f && n >= allowed) {
    const int window = (last_n > 0) ? std::min(n, last_n) : n;
    const int lo = n - window;
    const int last_idx = n - 1;
    const std::int32_t last_tok = tokens[last_idx];
    std::unordered_map<std::int32_t, int> max_match;

    for (int i = last_idx - 1; i >= lo; --i) {
      if (tokens[i] != last_tok) continue;
      int m = 1;
      while (m < 128 && i - m >= lo && tokens[i - m] == tokens[last_idx - m]) ++m;
      if (m >= allowed) {
        const std::int32_t next_tok = tokens[i + 1];
        auto& best_m = max_match[next_tok];
        if (m > best_m) best_m = m;
      }
    }

    for (const auto& [tok, m] : max_match) {
      const float exp_pow = std::min(20.0f, float(m - allowed));
      const float pen = std::min(1e4f, mult * std::pow(base, exp_pow));
      auto& p = pen_by_id[tok];
      if (pen > p) p = pen;
    }
  }

  if (escape_mode) {
    // Directly ban the continuation token of any active contiguous trailing cycle (even at T=0 greedy).
    const int lim = std::min(128, n / 2);
    for (int p = 1; p <= lim; ++p) {
      int reps = 1;
      while ((reps + 1) * p <= n) {
        bool eq = true;
        const int a = n - p;
        const int b = n - (reps + 1) * p;
        for (int j = 0; j < p; ++j) {
          if (tokens[a + j] != tokens[b + j]) {
            eq = false;
            break;
          }
        }
        if (!eq) break;
        ++reps;
      }
      if (should_engage_escape(CycleMatch{p, reps, p * reps})) {
        const std::int32_t cont_tok = tokens[n - p];
        auto& pen = pen_by_id[cont_tok];
        if (1000.0f > pen) pen = 1000.0f;
      }
    }
  }

  if (pen_by_id.empty()) return out;

  std::vector<std::pair<std::int32_t, float>> items(pen_by_id.begin(), pen_by_id.end());
  if (int(items.size()) > max_entries) {
    std::nth_element(items.begin(), items.begin() + max_entries, items.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    items.resize(std::size_t(max_entries));
  }
  out.ids.reserve(items.size());
  out.vals.reserve(items.size());
  for (const auto& [id, pen] : items) {
    out.ids.push_back(id);
    out.vals.push_back(-pen);
  }
  return out;
}

// Tracks whether generation is currently inside Inkling-2-Mini's <|content_thinking|> block.
struct PhaseTracker {
  static constexpr std::int32_t kEndMsgId = 200010;  // <|end_message|>
  static constexpr std::int32_t kThinkId = 200008;   // <|content_thinking|>
  static constexpr std::int32_t kTextId = 200004;    // <|content_text|>

  bool in_thinking = false;

  void observe(std::int32_t tok) {
    if (tok == kThinkId) in_thinking = true;
    else if (tok == kTextId || tok == kEndMsgId) in_thinking = false;
  }
  void observe_span(std::span<const std::int32_t> toks) {
    for (std::int32_t t : toks) observe(t);
  }
};

// Smooth repetition-pressure thermal boost in [0.0, 0.30] inside thinking blocks.
// Uses two cheap host signals (< 1 us on trailing 160 tokens):
//   1. Trailing suffix match length (early warning before a full cycle locks in)
//   2. Repeated 4-gram fraction in the trailing window (catches fuzzy "Wait, let me double check..." ruts)
// Returns 0 outside thinking so code/JSON/LaTeX output is never perturbed.
inline float compute_rep_pressure(std::span<const std::int32_t> tokens, bool in_thinking) {
  if (!in_thinking) return 0.0f;
  const int n = int(tokens.size());
  if (n < 24) return 0.0f;

  // 1. Longest recent suffix match in trailing 160 tokens
  const int win = std::min(n, 160);
  const int lo = n - win;
  const int last_idx = n - 1;
  const std::int32_t last_tok = tokens[last_idx];
  int max_suf = 0;
  for (int i = last_idx - 1; i >= lo; --i) {
    if (tokens[i] != last_tok) continue;
    int m = 1;
    while (m < 32 && i - m >= lo && tokens[i - m] == tokens[last_idx - m]) ++m;
    if (m > max_suf) max_suf = m;
  }

  // 2. Repeated 4-gram density in trailing 128 tokens
  const int w4 = std::min(n, 128);
  const int lo4 = n - w4;
  int total4 = 0, dup4 = 0;
  std::unordered_map<std::uint64_t, int> seen4;
  seen4.reserve(std::size_t(w4));
  for (int i = lo4; i + 4 <= n; ++i) {
    std::uint64_t h = 14695981039346656037ull;
    for (int j = 0; j < 4; ++j) {
      h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tokens[i + j]));
      h *= 1099511628211ull;
    }
    if (++seen4[h] > 1) ++dup4;
    ++total4;
  }
  const float dup_ratio = total4 > 0 ? float(dup4) / float(total4) : 0.0f;

  float boost = 0.0f;
  if (max_suf >= 4) boost = std::max(boost, std::min(0.28f, float(max_suf - 3) * 0.045f));
  if (dup_ratio > 0.25f) boost = std::max(boost, std::min(0.30f, (dup_ratio - 0.25f) * 0.75f));
  return std::min(0.30f, boost);
}

inline bool uses_live_thermal(const Sampling& s) {
  return s.forced.empty() && (s.dyn_temp || s.thinking_temperature >= 0.0f || s.thermal_kick);
}

}  // namespace ingine::model
