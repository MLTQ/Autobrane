#pragma once

// Lossless speculative decoding policy (`Spec2Policy`) and dual-order stateful-cursor
// prompt/history matcher (`SuffixDrafter`), adapted from Strata v0.2.36 (MIT).
//
// Draft sources evaluated by renewal-reward rate (expected committed tokens / total cycle ms):
//   - LOOK: dual-order (n=3 + LONG_ORDER=8) stateful-cursor suffix match in prompt + generated text
//   - MTP : Fast Partial-MTP chain (depth 1..6) with 8-bin confidence calibration + free SuffixDrafter
//           tail extension when a confident MTP chain re-enters prompt/history text!

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lechaton {

struct SuffixDrafter {
  static constexpr int kMaxSlots = 4;
  static constexpr int kLongOrder = 8;

  struct PosList {
    int pos[kMaxSlots] = {};
    std::uint8_t count = 0;
    std::uint8_t head = 0;
    void push(int p) noexcept {
      pos[head] = p;
      head = static_cast<std::uint8_t>((head + 1) & (kMaxSlots - 1));
      if (count < kMaxSlots) ++count;
    }
  };

  int n = 3;
  std::unordered_map<std::uint64_t, PosList> prompt_idx;
  std::unordered_map<std::uint64_t, PosList> gen_idx;
  std::unordered_map<std::uint64_t, PosList> prompt_long_idx;
  std::unordered_map<std::uint64_t, PosList> gen_long_idx;
  std::size_t prompt_len = 0;
  std::size_t gen_done = 0;

  // Live stateful cursor: `cur_pos` is the next predicted token index in H (valid when >= 0)
  int cur_pos = -1;
  int cur_len = 0;
  bool cur_in_prompt = false;

  static std::uint64_t mix(std::uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
  }

  static std::uint64_t key_n(const std::int32_t* p, int order) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < order; ++i) {
      h = mix(h ^ static_cast<std::uint32_t>(p[i])) + static_cast<std::uint64_t>(i);
    }
    return h;
  }

  void reset(const std::vector<std::int32_t>& prompt, int look_min = 3) {
    n = std::max(2, look_min);
    prompt_idx.clear();
    gen_idx.clear();
    prompt_long_idx.clear();
    gen_long_idx.clear();
    prompt_len = prompt.size();
    gen_done = prompt_len;
    cur_pos = -1;
    cur_len = 0;
    cur_in_prompt = false;
    if (prompt_len >= static_cast<std::size_t>(n)) {
      prompt_idx.reserve(prompt_len);
      for (std::size_t i = static_cast<std::size_t>(n - 1); i < prompt_len; ++i) {
        prompt_idx[key_n(prompt.data() + i + 1 - static_cast<std::size_t>(n), n)].push(
            static_cast<int>(i));
        if (i + 1 >= static_cast<std::size_t>(kLongOrder)) {
          prompt_long_idx[key_n(
              prompt.data() + i + 1 - static_cast<std::size_t>(kLongOrder), kLongOrder)]
              .push(static_cast<int>(i));
        }
      }
    }
  }

  void sync_gen(const std::vector<std::int32_t>& h, std::size_t upto) {
    for (; gen_done <= upto && gen_done < h.size(); ++gen_done) {
      if (static_cast<int>(gen_done) + 1 >= n) {
        gen_idx[key_n(h.data() + gen_done + 1 - static_cast<std::size_t>(n), n)].push(
            static_cast<int>(gen_done));
      }
      if (static_cast<int>(gen_done) + 1 >= kLongOrder) {
        gen_long_idx[key_n(
            h.data() + gen_done + 1 - static_cast<std::size_t>(kLongOrder), kLongOrder)]
            .push(static_cast<int>(gen_done));
      }
    }
  }

  // O(1) cursor advance on each committed token (zero re-hashing while riding a match!).
  void note_committed(const std::vector<std::int32_t>& h, std::int32_t tok) noexcept {
    if (cur_pos >= 0 && cur_pos + 1 < static_cast<int>(h.size()) &&
        h[static_cast<std::size_t>(cur_pos)] == tok) {
      ++cur_pos;
      cur_len = std::min(64, cur_len + 1);
      return;
    }
    cur_pos = -1;
    cur_len = 0;
  }

  int find(const std::vector<std::int32_t>& h, int& match_len) {
    match_len = 0;
    if (static_cast<int>(h.size()) < n) return -1;
    // Fast path: live stateful cursor still valid
    if (cur_pos >= 1 && cur_pos < static_cast<int>(h.size()) - 1 && cur_len >= n) {
      const int end = cur_pos - 1;
      if (h[static_cast<std::size_t>(end)] == h.back()) {
        match_len = cur_len;
        return end;
      }
      cur_pos = -1;
      cur_len = 0;
    }
    int best_end = -1;
    int best_len = 0;
    auto scan = [&](const std::unordered_map<std::uint64_t, PosList>& tbl, std::uint64_t k) {
      auto it = tbl.find(k);
      if (it == tbl.end()) return;
      const PosList& pl = it->second;
      for (int c = 0; c < static_cast<int>(pl.count); ++c) {
        const int end = pl.pos[c];
        if (end < 0 || end + 1 >= static_cast<int>(h.size())) continue;
        int L = 0;
        while (L < 64 && end - L >= 0 && static_cast<int>(h.size()) - 1 - L >= 0 &&
               h[static_cast<std::size_t>(end - L)] ==
                   h[h.size() - 1 - static_cast<std::size_t>(L)]) {
          ++L;
        }
        if (L < n) continue;
        if (L > best_len || (L == best_len && end > best_end)) {
          best_len = L;
          best_end = end;
        }
      }
    };
    if (static_cast<int>(h.size()) >= kLongOrder) {
      const std::uint64_t lk =
          key_n(h.data() + h.size() - static_cast<std::size_t>(kLongOrder), kLongOrder);
      scan(gen_long_idx, lk);
      scan(prompt_long_idx, lk);
    }
    const std::uint64_t k = key_n(h.data() + h.size() - static_cast<std::size_t>(n), n);
    scan(gen_idx, k);
    scan(prompt_idx, k);
    if (best_end >= 0) {
      cur_pos = best_end + 1;
      cur_len = best_len;
      cur_in_prompt = (static_cast<std::size_t>(best_end) < prompt_len);
      match_len = best_len;
    }
    return best_end;
  }

  // Extend a confident MTP draft chain when its tail re-enters prompt/history text (0 GPU draft cost!).
  int propose_after(const std::vector<std::int32_t>& h,
                    const std::int32_t* extra, int extra_n,
                    int max_k, std::int32_t* out, int& match_len) const {
    match_len = 0;
    const int base_n = static_cast<int>(h.size());
    const int tot = base_n + extra_n;
    if (tot < n + 1 || max_k <= 0) return 0;
    const int cur = tot - 1;
    auto at = [&](int idx) -> std::int32_t {
      return (idx < base_n) ? h[static_cast<std::size_t>(idx)] : extra[idx - base_n];
    };
    std::int32_t tail[kLongOrder];
    int best_end = -1;
    int best_len = 0;
    auto check_pos = [&](int end) {
      if (end < 0 || end >= cur) return;
      int L = 0;
      while (L < 64 && end - L >= 0 && cur - L >= 0 && at(end - L) == at(cur - L)) ++L;
      if (L < n) return;
      if (L > best_len || (L == best_len && end > best_end)) {
        best_len = L;
        best_end = end;
      }
    };
    auto scan = [&](const std::unordered_map<std::uint64_t, PosList>& tbl, std::uint64_t k) {
      auto it = tbl.find(k);
      if (it == tbl.end()) return;
      const PosList& pl = it->second;
      for (int c = 0; c < static_cast<int>(pl.count); ++c) check_pos(pl.pos[c]);
    };
    if (tot >= kLongOrder) {
      for (int i = 0; i < kLongOrder; ++i) tail[i] = at(tot - kLongOrder + i);
      const std::uint64_t lk = key_n(tail, kLongOrder);
      scan(gen_long_idx, lk);
      scan(prompt_long_idx, lk);
    }
    for (int i = 0; i < n; ++i) tail[i] = at(tot - n + i);
    const std::uint64_t k = key_n(tail, n);
    scan(gen_idx, k);
    scan(prompt_idx, k);
    if (best_end < 0 || best_len < n) return 0;
    match_len = best_len;
    int out_k = 0;
    for (int q = best_end + 1; q <= cur && out_k < max_k; ++q) {
      out[out_k++] = at(q);
    }
    return out_k;
  }
};

struct Spec2Config {
  bool use_look = true;
  bool use_mtp = true;
  int max_t = 8;           // Max verify batch rows (1 + 7 drafts)
  int mtp_max_depth = 6;   // Max chained MTP drafts
  int look_min = 3;
  float dcut = 0.25f;      // Stop chaining MTP if top-1 proxy confidence < dcut
  double margin = 0.03;    // Draft source must beat plain rate by 3%
  double rho0 = 0.30;      // Prior marginal verify cost per extra row (fraction of T=1 step)
  int mtp_probe_every = 24;
  double mtp_gate = 0.95;  // Try MTP every cycle while measured rate ratio >= gate
};

// Renewal-reward adaptive speculative controller with 8-bin confidence calibration.
class Spec2Policy {
 public:
  static constexpr int kPBins = 8;
  struct Bin {
    double acc = 0.0;
    double dr = 0.0;
  };
  struct LookCandidate {
    bool valid = false;
    std::vector<std::int32_t> toks;
    int bin = 0;
    int match_len = 0;
    double rate = 0.0;
  };

  Spec2Config cfg;
  std::vector<std::int32_t> H;
  SuffixDrafter look;

  double cw[9] = {};
  int cn[9] = {};
  char seen[9] = {};
  std::int64_t last_tick[9] = {};
  std::int64_t tick = 0;
  double mtp_draft_ms = 0.35;
  double mtp_step_ms = 0.22;

  Bin lb[4];
  Bin mp[2][kPBins];
  int last_b[8] = {};
  int last_mtp_len = 0;
  double mtp_rate_ratio = 1.05;
  int since_mtp = 0;
  std::uint64_t cycles = 0;

  void begin(const std::vector<std::int32_t>& prompt, std::int32_t y0) {
    H = prompt;
    H.push_back(y0);
    look.reset(prompt, cfg.look_min);
    cycles = 0;
    since_mtp = 0;
  }

  static double bin_q(const Bin& b, double prior, double n0 = 6.0) noexcept {
    return (b.acc + prior * n0) / (b.dr + n0);
  }

  static int prob_bin(float p) noexcept {
    static constexpr float edges[kPBins - 1] = {
        0.25f, 0.45f, 0.65f, 0.78f, 0.88f, 0.94f, 0.975f};
    int b = 0;
    while (b < kPBins - 1 && p >= edges[b]) ++b;
    return b;
  }

  static double mp_prior(int d, int b) noexcept {
    static constexpr double pr[2][kPBins] = {
        {0.16, 0.36, 0.56, 0.72, 0.84, 0.91, 0.96, 0.985},
        {0.12, 0.32, 0.52, 0.68, 0.80, 0.89, 0.94, 0.975}};
    return pr[d == 0 ? 0 : 1][std::clamp(b, 0, kPBins - 1)];
  }

  double mp_q(int d, int b) const noexcept {
    const int dg = (d == 0) ? 0 : 1;
    return bin_q(mp[dg][std::clamp(b, 0, kPBins - 1)], mp_prior(dg, b), 8.0);
  }

  double best_chain_q() const noexcept {
    double hi = 0.0;
    for (int b = 0; b < kPBins; ++b) hi = std::max(hi, mp_q(1, b));
    return hi;
  }

  static int look_bin(int L) noexcept {
    return (L < 5) ? 0 : ((L < 8) ? 1 : ((L < 14) ? 2 : 3));
  }

  static double look_prior(int b) noexcept {
    static constexpr double pr[4] = {0.42, 0.72, 0.88, 0.95};
    return pr[std::clamp(b, 0, 3)];
  }

  bool fresh(int t) const noexcept {
    return t >= 1 && t <= 8 && cn[t] >= 2 && (tick - last_tick[t]) < 48;
  }

  double plain_ms() const noexcept { return (cn[1] > 0) ? cw[1] : 10.0; }
  double plain_rate() const noexcept { return 1.0 / std::max(0.1, plain_ms()); }

  double cost(int t) const noexcept {
    t = std::clamp(t, 1, 8);
    if (fresh(t)) return cw[t];
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= 8; ++u) {
      if (u == t || !fresh(u)) continue;
      if (u < t) {
        below = lo;
        lo = u;
      } else if (hi == 0) {
        hi = u;
      }
    }
    if (lo > 0 && hi > 0) {
      return cw[lo] + (cw[hi] - cw[lo]) * static_cast<double>(t - lo) / static_cast<double>(hi - lo);
    }
    if (lo > 0 && below > 0) {
      const double slope =
          std::max(cw[1] * 0.04, (cw[lo] - cw[below]) / static_cast<double>(lo - below));
      return cw[lo] + slope * static_cast<double>(t - lo);
    }
    const double c1 = plain_ms();
    if (lo > 0) return cw[lo] + c1 * cfg.rho0 * static_cast<double>(t - lo);
    if (hi > 0) return std::max(c1 * 0.5, cw[hi] - c1 * cfg.rho0 * static_cast<double>(hi - t));
    return c1 * (1.0 + cfg.rho0 * static_cast<double>(t - 1));
  }

  void measured(int t, double ms) noexcept {
    t = std::clamp(t, 1, 8);
    if (seen[t] < ((t == 1) ? 2 : 1)) {
      ++seen[t];
      return;
    }
    const bool regime_shift = (cn[t] > 0) && (ms < 0.6 * cw[t] || ms > 1.7 * cw[t]);
    const double alpha =
        (cn[t] == 0) ? 1.0 : (regime_shift ? 0.65 : ((tick - last_tick[t] >= 48) ? 0.5 : 0.25));
    cw[t] = (1.0 - alpha) * cw[t] + alpha * ms;
    ++cn[t];
    last_tick[t] = tick;
  }

  double best_k_uniform(double q, int avail, double extra_ms, int kmax, int& k_out) const noexcept {
    double best = 0.0;
    double E = 1.0;
    double run = 1.0;
    k_out = 0;
    const int lim = std::min(avail, kmax);
    for (int k = 1; k <= lim; ++k) {
      run *= q;
      E += run;
      const double r = E / (cost(k + 1) + extra_ms);
      if (r > best) {
        best = r;
        k_out = k;
      }
    }
    return best;
  }

  LookCandidate propose_lookup(int budget) {
    LookCandidate c;
    if (!cfg.use_look || budget <= 1) return c;
    if (H.size() >= 2) look.sync_gen(H, H.size() - 2);
    int L = 0;
    const int end = look.find(H, L);
    if (end < 0 || end + 1 >= static_cast<int>(H.size()) || L < cfg.look_min) return c;
    const int avail = std::min({cfg.max_t - 1, budget - 1, static_cast<int>(H.size()) - 1 - end});
    if (avail <= 0) return c;
    const int b = look_bin(L);
    const double q = bin_q(lb[b], look_prior(b), 4.0);
    int k = 0;
    const double r = best_k_uniform(q, avail, 0.0, cfg.max_t - 1, k);
    if (k > 0 && r > plain_rate() * (1.0 + cfg.margin)) {
      c.valid = true;
      c.bin = b;
      c.match_len = L;
      c.rate = r;
      c.toks.assign(H.begin() + end + 1, H.begin() + end + 1 + k);
    }
    return c;
  }

  bool should_chain_next_mtp(int cur_depth, double E_cur, double run_cur,
                             double spent_ms) const noexcept {
    const double q_hi = best_chain_q();
    const double r_cur = E_cur / (cost(cur_depth + 1) + spent_ms);
    const double r_next =
        (E_cur + run_cur * q_hi) / (cost(cur_depth + 2) + spent_ms + mtp_step_ms);
    const bool probe_sz = !fresh(cur_depth + 2) && (run_cur >= 0.45);
    return (r_next > r_cur) || probe_sz;
  }

  // Choose optimal prefix `k_best` of `ch` (where first `mtp_len` came from MTP and any remainder
  // came from SuffixDrafter tail extension) maximizing expected committed tokens/ms.
  int select_mtp_k(const std::vector<std::int32_t>& ch,
                   const std::vector<float>& pr,
                   int mtp_len,
                   double draft_ms,
                   double& out_best_rate) noexcept {
    const double plain_with_dt = 1.0 / (plain_ms() + draft_ms);
    double E = 1.0, run = 1.0, best = 0.0;
    int k_best = 0;
    const int lim = std::min<int>(static_cast<int>(ch.size()), cfg.max_t - 1);
    for (int k = 1; k <= lim; ++k) {
      const int idx = k - 1;
      double qk = 0.0;
      if (idx < mtp_len) {
        const int b = prob_bin(pr[static_cast<std::size_t>(idx)]);
        last_b[idx] = b;
        qk = mp_q(idx, b);
      } else {
        qk = static_cast<double>(pr[static_cast<std::size_t>(idx)]);
      }
      run *= qk;
      E += run;
      const double r = E / (cost(k + 1) + draft_ms);
      if (r > best) {
        best = r;
        k_best = k;
      }
    }
    // Probe unmeasured window size `k_best + 1` if joint survival is strong
    if (k_best > 0 && k_best < lim && !fresh(k_best + 2)) {
      double jprob = 1.0;
      for (int i = 0; i <= k_best; ++i) {
        jprob *= (i < mtp_len) ? mp_q(i, last_b[i]) : static_cast<double>(pr[static_cast<std::size_t>(i)]);
      }
      if (jprob >= 0.55) ++k_best;
    }
    out_best_rate = best;
    return (k_best > 0 && best > plain_with_dt) ? k_best : 0;
  }

  // src: 0=plain, 1=look, 2=mtp
  void record_cycle(int src, int look_bin_idx, int K, int n_acc, int emitted_count,
                    double verify_ms) noexcept {
    measured(K + 1, verify_ms);
    if (K <= 0) return;
    if (src == 1) {
      Bin& b = lb[std::clamp(look_bin_idx, 0, 3)];
      b.acc = 0.98 * b.acc + static_cast<double>(n_acc);
      b.dr = 0.98 * b.dr + static_cast<double>(std::min(K, n_acc + 1));
    } else if (src == 2) {
      for (int k = 0; k < last_mtp_len; ++k) {
        if (k > n_acc) break;
        Bin& b = mp[k == 0 ? 0 : 1][std::clamp(last_b[k], 0, kPBins - 1)];
        b.acc = 0.98 * b.acc + ((k < n_acc) ? 1.0 : 0.0);
        b.dr = 0.98 * b.dr + 1.0;
      }
      const double cyc_ms = verify_ms + mtp_draft_ms;
      const double ratio = (static_cast<double>(emitted_count) / std::max(0.1, cyc_ms)) / plain_rate();
      mtp_rate_ratio = 0.9 * mtp_rate_ratio + 0.1 * ratio;
    }
  }

  void commit_tokens(const std::vector<std::int32_t>& emitted) {
    for (std::int32_t t : emitted) {
      H.push_back(t);
      look.note_committed(H, t);
    }
  }
};

}  // namespace lechaton
