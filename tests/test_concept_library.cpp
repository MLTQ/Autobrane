#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/concept_library.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/xenobrane.h"
#include "interp/nonverbal_engine.h"
#include "serve/concept_library_service.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace autobrane;

namespace {

double dot_vec(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return s;
}

double norm_vec(const std::vector<float>& a) { return std::sqrt(dot_vec(a, a)); }

std::vector<float> unit_random(std::mt19937& rng, int H) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(static_cast<std::size_t>(H));
  for (float& x : v) x = nd(rng);
  const float inv = static_cast<float>(1.0 / std::max(norm_vec(v), 1e-12));
  for (float& x : v) x *= inv;
  return v;
}

void orthonormalize(std::vector<std::vector<float>>& basis) {
  for (std::size_t i = 0; i < basis.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const float d = static_cast<float>(dot_vec(basis[i], basis[j]));
      for (std::size_t k = 0; k < basis[i].size(); ++k) basis[i][k] -= d * basis[j][k];
    }
    const float inv = static_cast<float>(1.0 / std::max(norm_vec(basis[i]), 1e-12));
    for (float& x : basis[i]) x *= inv;
  }
}

// ── Test 1: Active-set NNLS exact recovery + non-verbal remainder orthogonality ───────────────────

void test_nnls_exact_recovery_and_orthogonality(int gpu_dev) {
  constexpr int H = 128;
  constexpr int K = 6;
  std::mt19937 rng(101);

  std::vector<std::vector<float>> basis;
  basis.reserve(K + 2);
  for (int i = 0; i < K + 2; ++i) basis.push_back(unit_random(rng, H));
  orthonormalize(basis);

  // Pack A [K, H] with non-unit scales to test scale handling too.
  const std::vector<float> scales = {1.0f, 2.0f, 0.5f, 1.5f, 1.0f, 3.0f};
  std::vector<float> A(static_cast<std::size_t>(K) * H);
  for (int k = 0; k < K; ++k) {
    for (int h = 0; h < H; ++h) {
      A[static_cast<std::size_t>(k) * H + h] = scales[static_cast<std::size_t>(k)] *
                                               basis[static_cast<std::size_t>(k)][static_cast<std::size_t>(h)];
    }
  }

  // Construct z = 2.5*A[0] + 1.2*A[2] - 1.8*A[4] + 3.0*u_nonverbal0 + 1.5*u_nonverbal1
  // NNLS must recover c[0]~=2.5, c[2]~=1.2, c[4]==0 (clamped!), and remainder orthogonal to A[0], A[2].
  std::vector<float> z(static_cast<std::size_t>(H), 0.0f);
  for (int h = 0; h < H; ++h) {
    z[static_cast<std::size_t>(h)] =
        2.5f * A[0 * H + h] + 1.2f * A[2 * H + h] - 1.8f * A[4 * H + h] +
        3.0f * basis[K][static_cast<std::size_t>(h)] +
        1.5f * basis[K + 1][static_cast<std::size_t>(h)];
  }

  const auto res = NonverbalEngine::nnls_verbal_projection(z, A.data(), K, H);
  assert(res.coeffs.size() == K);
  assert(std::fabs(res.coeffs[0] - 2.5f) < 5e-3f);
  assert(std::fabs(res.coeffs[1]) < 1e-3f);
  assert(std::fabs(res.coeffs[2] - 1.2f) < 5e-3f);
  assert(std::fabs(res.coeffs[3]) < 1e-3f);
  assert(res.coeffs[4] == 0.0f);
  assert(std::fabs(res.coeffs[5]) < 1e-3f);

  // Verify verbal + remainder == z exactly and remainder is orthogonal to active verbal basis.
  for (int h = 0; h < H; ++h) {
    assert(std::fabs((res.verbal[static_cast<std::size_t>(h)] +
                      res.remainder[static_cast<std::size_t>(h)]) -
                     z[static_cast<std::size_t>(h)]) < 1e-4f);
  }
  const double dot_a0_r =
      dot_vec(std::vector<float>(A.begin(), A.begin() + H), res.remainder);
  const double dot_a2_r =
      dot_vec(std::vector<float>(A.begin() + 2 * H, A.begin() + 3 * H), res.remainder);
  const double dot_v_r = dot_vec(res.verbal, res.remainder);
  assert(std::fabs(dot_a0_r) < 5e-3);
  assert(std::fabs(dot_a2_r) < 5e-3);
  assert(std::fabs(dot_v_r) / (norm_vec(res.verbal) * norm_vec(res.remainder) + 1e-8) < 2e-3);

  // Also test batched GPU/CPU NNLS parity (N = 24 triggers GPU path when CUDA available).
  constexpr int N = 24;
  std::vector<float> Z_batch(static_cast<std::size_t>(N) * H);
  std::vector<float> A_batch(static_cast<std::size_t>(N) * K * H);
  for (int n = 0; n < N; ++n) {
    const float f = 0.5f + 0.1f * static_cast<float>(n);
    for (int h = 0; h < H; ++h) Z_batch[static_cast<std::size_t>(n) * H + h] = f * z[static_cast<std::size_t>(h)];
    std::copy(A.begin(), A.end(), A_batch.begin() + static_cast<std::ptrdiff_t>(n * K * H));
  }
  const auto batch_res =
      NonverbalEngine::nnls_verbal_projection_batch(Z_batch.data(), A_batch.data(), N, K, H, 10,
                                                    1e-4f, gpu_dev);
  assert(batch_res.size() == N);
  for (int n = 0; n < N; ++n) {
    const float f = 0.5f + 0.1f * static_cast<float>(n);
    assert(std::fabs(batch_res[static_cast<std::size_t>(n)].coeffs[0] - 2.5f * f) < 1e-2f);
    assert(batch_res[static_cast<std::size_t>(n)].coeffs[4] == 0.0f);
  }

  std::cout << "[PASS] nnls_exact_recovery_and_orthogonality (c0=" << res.coeffs[0]
            << ", c2=" << res.coeffs[2] << ", c4=" << res.coeffs[4] << ")\n";
}

// ── Test 2: Privileged sink coordinate detection (100x outlier like d3994) & 4-way split ──────────

void test_privileged_sink_detection_and_decompose(int gpu_dev) {
  constexpr int N = 256;
  constexpr int H = 512;
  constexpr int kSinkDim = 394;  // Synthetic counterpart of Lens d3994
  std::mt19937 rng(202);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  std::vector<float> R(static_cast<std::size_t>(N) * H);
  for (int i = 0; i < N; ++i) {
    for (int d = 0; d < H; ++d) {
      float v = nd(rng);
      if (d == kSinkDim) v = 100.0f + 5.0f * nd(rng);  // Massive ~10,000x energy outlier
      R[static_cast<std::size_t>(i) * H + d] = v;
    }
  }

  const auto pdet = NonverbalEngine::detect_privileged_dims(R.data(), N, H, 12.0f, 0.015f, gpu_dev);
  assert(pdet.dims.size() == 1);
  assert(pdet.dims[0].dim == kSinkDim);
  assert(pdet.indices.size() == 1 && pdet.indices[0] == kSinkDim);
  assert(pdet.dims[0].energy_share > 0.90f);
  assert(pdet.dims[0].median_ratio > 1000.0f);

  // Verify exact 4-way split (verbal / sink / known_atom / unexplained) with zeroed sink dim.
  std::vector<std::vector<float>> dirs(4);
  for (int i = 0; i < 4; ++i) {
    dirs[static_cast<std::size_t>(i)] = unit_random(rng, H);
    dirs[static_cast<std::size_t>(i)][kSinkDim] = 0.0f;  // Orthogonal to sink axis
  }
  orthonormalize(dirs);
  // dirs[0] = verbal, dirs[1] = known atom, dirs[2] = unexplained
  std::vector<float> z(static_cast<std::size_t>(H), 0.0f);
  for (int h = 0; h < H; ++h) {
    z[static_cast<std::size_t>(h)] =
        2.0f * dirs[0][static_cast<std::size_t>(h)] +
        3.0f * dirs[1][static_cast<std::size_t>(h)] +
        4.0f * dirs[2][static_cast<std::size_t>(h)];
  }
  z[kSinkDim] = 5.0f;  // Sink component: energy 25; total energy = 4 + 9 + 16 + 25 = 54

  const auto dec = NonverbalEngine::decompose_vector(
      z, dirs[0].data(), 1, pdet.indices, dirs[1].data(), 1, {"xi_0001"}, 8, 0.20f);
  assert(std::fabs(dec.r1_after_sink[kSinkDim]) < 1e-6f);
  assert(std::fabs(dec.r_unexplained[kSinkDim]) < 1e-6f);
  assert(std::fabs(dec.verbal_share - (4.0f / 54.0f)) < 2e-3f);
  assert(std::fabs(dec.sink_share - (25.0f / 54.0f)) < 2e-3f);
  assert(std::fabs(dec.known_atom_share - (9.0f / 54.0f)) < 2e-3f);
  assert(std::fabs(dec.unexplained_share - (16.0f / 54.0f)) < 2e-3f);
  assert(dec.top_atoms.size() == 1 && dec.top_atoms[0].first == "xi_0001");
  const float sum_shares =
      dec.verbal_share + dec.sink_share + dec.known_atom_share + dec.unexplained_share;
  assert(std::fabs(sum_shares - 1.0f) < 5e-3f);

  std::cout << "[PASS] privileged_sink_detection_and_decompose (dim=" << pdet.dims[0].dim
            << ", share=" << pdet.dims[0].energy_share << ", sum_shares=" << sum_shares << ")\n";
}

// ── Test 3: Online spherical atom harvesting in H=512 (recovers cos > 0.95 + flags Machinery) ─────

void test_spherical_atom_harvesting(int gpu_dev) {
  constexpr int H = 512;
  constexpr int N = 220;
  std::mt19937 rng(303);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Plant 3 specific non-verbal concept directions + 1 always-on machinery direction + 1 already-known dir.
  std::vector<std::vector<float>> planted(5);
  for (int i = 0; i < 5; ++i) planted[static_cast<std::size_t>(i)] = unit_random(rng, H);
  orthonormalize(planted);
  const auto& u0 = planted[0];
  const auto& u1 = planted[1];
  const auto& u2 = planted[2];
  const auto& m_mach = planted[3];  // Always-on machinery direction superimposed across pool
  const auto& u_existing = planted[4];

  std::vector<float> pool(static_cast<std::size_t>(N) * H, 0.0f);
  std::vector<int> prompt_ids(static_cast<std::size_t>(N), 0);

  // 16 vectors each for u0, u1, u2 (7.3% each < 15% machinery threshold) in distinct prompt subsets,
  // 12 vectors for u_existing (must NOT be re-harvested!), and 160 isotropic background vectors.
  // Always-on machinery direction m_mach is added to 85% of all tokens across all prompts.
  for (int i = 0; i < N; ++i) {
    float* row = pool.data() + static_cast<std::size_t>(i) * H;
    // Small isotropic background noise
    const float noise_scale = (i < 60) ? (0.20f / std::sqrt(static_cast<float>(H)))
                                       : (0.85f / std::sqrt(static_cast<float>(H)));
    for (int h = 0; h < H; ++h) row[h] = noise_scale * nd(rng);

    // Superimpose always-on machinery direction across 85% of all pool tokens
    if (i % 20 < 17) {
      for (int h = 0; h < H; ++h) row[h] += 0.95f * m_mach[static_cast<std::size_t>(h)];
    }

    if (i < 16) {
      prompt_ids[static_cast<std::size_t>(i)] = i % 2;  // Concentrated in prompts 0..1
      for (int h = 0; h < H; ++h) row[h] += 1.4f * u0[static_cast<std::size_t>(h)];
    } else if (i < 32) {
      prompt_ids[static_cast<std::size_t>(i)] = 2 + (i % 2);  // Prompts 2..3
      for (int h = 0; h < H; ++h) row[h] += 1.4f * u1[static_cast<std::size_t>(h)];
    } else if (i < 48) {
      prompt_ids[static_cast<std::size_t>(i)] = 4 + (i % 2);  // Prompts 4..5
      for (int h = 0; h < H; ++h) row[h] += 1.4f * u2[static_cast<std::size_t>(h)];
    } else if (i < 60) {
      prompt_ids[static_cast<std::size_t>(i)] = 6 + (i % 2);
      for (int h = 0; h < H; ++h) row[h] += 1.4f * u_existing[static_cast<std::size_t>(h)];
    } else {
      prompt_ids[static_cast<std::size_t>(i)] = i % 12;  // Spread across 12 prompts
    }
  }

  HarvestConfig cfg;
  cfg.max_new_atoms = 8;
  cfg.min_cluster_size = 6;
  cfg.min_cohesion_cos = 0.45f;
  cfg.seed_cos_thresh = 0.45f;
  cfg.merge_cos_thresh = 0.80f;
  cfg.device_id = gpu_dev;

  const auto harvested = NonverbalEngine::harvest_atoms_from_pool(
      pool.data(), N, H, u_existing.data(), 1, cfg, prompt_ids);

  float best_c0 = 0.0f, best_c1 = 0.0f, best_c2 = 0.0f, best_mach = 0.0f, best_exist = 0.0f;
  int mach_count = 0;
  int cand_count = 0;
  for (const auto& hc : harvested) {
    assert(static_cast<int>(hc.direction.size()) == H);
    assert(std::fabs(norm_vec(hc.direction) - 1.0) < 1e-4);
    const float c0 = static_cast<float>(dot_vec(hc.direction, u0));
    const float c1 = static_cast<float>(dot_vec(hc.direction, u1));
    const float c2 = static_cast<float>(dot_vec(hc.direction, u2));
    const float cm = static_cast<float>(dot_vec(hc.direction, m_mach));
    const float ce = static_cast<float>(dot_vec(hc.direction, u_existing));
    best_exist = std::max(best_exist, ce);

    if (hc.status == ConceptStatus::Machinery) {
      ++mach_count;
      best_mach = std::max(best_mach, cm);
    } else {
      ++cand_count;
      best_c0 = std::max(best_c0, c0);
      best_c1 = std::max(best_c1, c1);
      best_c2 = std::max(best_c2, c2);
    }
  }

  assert(mach_count >= 1 && best_mach > 0.95f);
  assert(cand_count >= 3);
  assert(best_c0 > 0.95f && best_c1 > 0.95f && best_c2 > 0.95f);
  assert(best_exist < 0.80f);  // Existing atom was NOT duplicated!

  std::cout << "[PASS] spherical_atom_harvesting (cos=[" << best_c0 << ", " << best_c1 << ", "
            << best_c2 << "], machinery_cos=" << best_mach << ", cand=" << cand_count
            << ", mach=" << mach_count << ")\n";
}

// ── Test 4: Exact AUROC + Shuffled Control Classification ─────────────────────────────────────────

void test_auroc_and_classification() {
  // Perfect separation
  const std::vector<float> p1 = {3.0f, 4.0f, 5.0f};
  const std::vector<float> n1 = {-2.0f, 0.0f, 1.0f};
  assert(std::fabs(NonverbalEngine::compute_auroc(p1, n1) - 1.0f) < 1e-6f);

  // Inverse separation
  assert(std::fabs(NonverbalEngine::compute_auroc(n1, p1) - 0.0f) < 1e-6f);

  // Exact ties -> 0.5
  const std::vector<float> eq = {1.0f, 1.0f, 1.0f};
  assert(std::fabs(NonverbalEngine::compute_auroc(eq, eq) - 0.5f) < 1e-6f);

  // Partial overlap with tie: pos={2, 1}, neg={1, 0} -> pairs: (2>1)=1, (2>0)=1, (1==1)=0.5, (1>0)=1 -> 3.5/4 = 0.875
  const std::vector<float> p2 = {2.0f, 1.0f};
  const std::vector<float> n2 = {1.0f, 0.0f};
  assert(std::fabs(NonverbalEngine::compute_auroc(p2, n2) - 0.875f) < 1e-6f);

  // Large-array O(N log N) path parity check against analytic expectation
  std::vector<float> big_p(1200, 1.0f), big_n(1200, 0.0f);
  for (int i = 0; i < 600; ++i) big_p[static_cast<std::size_t>(i)] = 0.0f;  // 50% tied with neg, 50% > neg
  // Expected: 0.5 * 0.5 + 0.5 * 1.0 = 0.75
  assert(std::fabs(NonverbalEngine::compute_auroc(big_p, big_n) - 0.75f) < 1e-5f);

  // Strict research-grade classification boundaries
  assert(NonverbalEngine::classify_autointerp_status(12, 0.85f, 0.50f) == ConceptStatus::Verified);
  // High held-out AUROC but sycophantic shuffled control (delta 0.10 < 0.18) -> stays Candidate!
  assert(NonverbalEngine::classify_autointerp_status(12, 0.85f, 0.75f) == ConceptStatus::Candidate);
  // Reliable firing (>= 6) but near-chance describability (< 0.62) -> Xeno!
  assert(NonverbalEngine::classify_autointerp_status(8, 0.54f, 0.49f) == ConceptStatus::Xeno);
  // Rare atom (< 6 firings) stays Candidate even with low AUROC
  assert(NonverbalEngine::classify_autointerp_status(4, 0.50f, 0.50f) == ConceptStatus::Candidate);

  // Matched-norm orthogonal control vector verification
  std::mt19937 rng(404);
  const auto d = unit_random(rng, 256);
  const auto ctrl1 = NonverbalEngine::make_matched_orthogonal_control(d, 12345ULL);
  const auto ctrl2 = NonverbalEngine::make_matched_orthogonal_control(d, 12345ULL);
  assert(ctrl1 == ctrl2);  // Deterministic
  assert(std::fabs(norm_vec(ctrl1) - norm_vec(d)) < 1e-5);
  assert(std::fabs(dot_vec(ctrl1, d)) < 1e-5);

  std::cout << "[PASS] auroc_and_classification\n";
}

// ── Synthetic MockBackend for full ConceptLibraryService end-to-end verification ──────────────────

class ConceptMockBackend : public ModelBackend {
 public:
  ConceptMockBackend(std::string id, int H, std::vector<float> verbal_dir,
                     std::vector<float> xeno_dir, std::vector<float> verified_dir, int sink_dim)
      : id_(std::move(id)),
        H_(H),
        verbal_dir_(std::move(verbal_dir)),
        xeno_dir_(std::move(xeno_dir)),
        verified_dir_(std::move(verified_dir)),
        sink_dim_(sink_dim) {}

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = id_;
    mi.family = "mock";
    mi.display_name = "MockModel";
    mi.model_id = id_;
    mi.num_layers = 12;
    mi.hidden_dim = H_;
    mi.vocab_size = 100;
    mi.default_tap_layers = {2, 5, 8, 11};
    mi.tap_labels = {"L2", "L5", "L8", "L11"};
    return mi;
  }
  BudgetReport plan_budget(const ProfileConfig&, const HardwareInventory&) const override {
    return {};
  }
  void load(const ProfileConfig&, const HardwareInventory&, ProgressCb) override { loaded_ = true; }
  void unload() override { loaded_ = false; }
  bool is_loaded() const override { return loaded_; }
  TelemetrySnapshot telemetry() const override {
    TelemetrySnapshot t;
    t.loaded = loaded_;
    t.state = loaded_ ? "loaded" : "unloaded";
    return t;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    if (text == "Yes") return {10};
    if (text == "No") return {11};
    std::vector<int32_t> ids;
    std::istringstream iss(text);
    std::string w;
    while (iss >> w) {
      int32_t h = 20;
      for (unsigned char c : w) h = (h * 31 + c) % 90 + 20;
      ids.push_back(h);
    }
    if (ids.empty()) ids.push_back(20);
    return ids;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams&, const TokenCallback&,
                         std::atomic<bool>&) override {
    last_prompt_tokens_ = encode_plain_text(prompt.raw_text);
    GenerateStats gs;
    gs.prompt_tokens = static_cast<int>(last_prompt_tokens_.size());
    gs.generated_tokens = 4;
    if (prompt.raw_text.find("COURT") != std::string::npos) {
      gs.full_text = "legal courtroom nouns and statutory terms";
    } else if (prompt.raw_text.find("XENO") != std::string::npos) {
      gs.full_text = "miscellaneous function words or punctuation";
    } else {
      gs.full_text = "baseline continuation";
    }
    return gs;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    DecisionResult r;
    const std::string& txt = req.prompt.raw_text;
    const bool asks_legal = txt.find("legal courtroom nouns") != std::string::npos;
    const bool has_court_tok = (txt.find("[[COURT") != std::string::npos) ||
                               (txt.find("[[ COURT") != std::string::npos);
    double yes_lp = -0.7;
    double no_lp = -0.7;
    if (asks_legal) {
      if (has_court_tok) {
        yes_lp = -0.05;
        no_lp = -3.0;
      } else {
        yes_lp = -3.0;
        no_lp = -0.05;
      }
    } else {
      // Unrelated / shuffled / vague description scores near chance!
      yes_lp = -0.69;
      no_lp = -0.70;
    }
    r.logprobs = {yes_lp, no_lp};
    r.probs = {std::exp(yes_lp), std::exp(no_lp)};
    r.best_index = (yes_lp > no_lp) ? 0 : 1;
    return r;
  }

  double eval_nll(std::span<const int32_t>) override {
    // Ablating verified_dir_ causes a strong NLL shift (+0.85); orthogonal control causes tiny (+0.02).
    double base = 1.50;
    for (const auto& lk : locks_) {
      if (lk.directional_ablate && lk.direction.size() == verified_dir_.size()) {
        const double align = std::fabs(dot_vec(lk.direction, verified_dir_));
        base += 0.85 * align + 0.02 * (1.0 - align);
      }
    }
    return base;
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    ResidualBatch b;
    b.hidden_dim = H_;
    b.num_layers = 1;
    b.layer_indices = req.layers.empty() ? std::vector<int>{8} : std::vector<int>{req.layers[0]};
    b.layer_labels = {"L" + std::to_string(b.layer_indices[0])};

    if (req.pool == "all_tokens") {
      std::istringstream iss(req.prompts[0]);
      std::vector<std::string> toks;
      std::string w;
      while (iss >> w) toks.push_back(w);
      b.num_items = static_cast<int>(toks.size());
      b.item_token_counts = {b.num_items};
      b.data.reserve(static_cast<std::size_t>(b.num_items) * H_);
      for (int t = 0; t < b.num_items; ++t) {
        b.token_ids.push_back(100 + t);
        b.token_texts.push_back((t > 0 ? " " : "") + toks[static_cast<std::size_t>(t)]);
        std::vector<float> vec(static_cast<std::size_t>(H_), 0.0f);
        // Include verbal component + privileged sink dim + concept or unique background remainder
        const std::string& tok = toks[static_cast<std::size_t>(t)];
        for (int h = 0; h < H_; ++h) {
          vec[static_cast<std::size_t>(h)] = 1.0f * verbal_dir_[static_cast<std::size_t>(h)];
          if (tok.rfind("COURT", 0) == 0) {
            vec[static_cast<std::size_t>(h)] += 3.5f * verified_dir_[static_cast<std::size_t>(h)];
          } else if (tok.rfind("XENO", 0) == 0) {
            vec[static_cast<std::size_t>(h)] += 3.5f * xeno_dir_[static_cast<std::size_t>(h)];
          }
        }
        if (tok.rfind("COURT", 0) != 0 && tok.rfind("XENO", 0) != 0) {
          // Unique per-token orthogonal non-verbal remainder so plain tokens populate diverse pool & silent controls
          std::mt19937 trng(static_cast<uint32_t>(std::hash<std::string>{}(tok) ^ 0x5A5A5A5Au));
          auto bg = unit_random(trng, H_);
          bg[static_cast<std::size_t>(sink_dim_)] = 0.0f;
          const float dv = static_cast<float>(dot_vec(bg, verbal_dir_));
          const float dc = static_cast<float>(dot_vec(bg, verified_dir_));
          const float dx = static_cast<float>(dot_vec(bg, xeno_dir_));
          for (int h = 0; h < H_; ++h) {
            bg[static_cast<std::size_t>(h)] -=
                dv * verbal_dir_[static_cast<std::size_t>(h)] +
                dc * verified_dir_[static_cast<std::size_t>(h)] +
                dx * xeno_dir_[static_cast<std::size_t>(h)];
          }
          const float inv = static_cast<float>(1.0 / std::max(norm_vec(bg), 1e-8));
          for (int h = 0; h < H_; ++h) vec[static_cast<std::size_t>(h)] += 3.5f * bg[static_cast<std::size_t>(h)] * inv;
        }
        vec[static_cast<std::size_t>(sink_dim_)] += 3.5f;
        b.data.insert(b.data.end(), vec.begin(), vec.end());
      }
    } else {
      // Batched verbal token residual extraction (pool == "last")
      b.num_items = static_cast<int>(req.prompts.size());
      b.data.reserve(static_cast<std::size_t>(b.num_items) * H_);
      for (const auto& p : req.prompts) {
        b.item_token_counts.push_back(1);
        if (p == "the") {
          b.data.insert(b.data.end(), verbal_dir_.begin(), verbal_dir_.end());
        } else {
          std::vector<float> v(static_cast<std::size_t>(H_), 0.0f);
          v[0] = 1.0f;
          b.data.insert(b.data.end(), v.begin(), v.end());
        }
      }
    }
    return b;
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    LogitLensResult ll;
    const int layer = req.layers.empty() ? 8 : req.layers[0];
    ll.layers = {layer};
    ll.layer_labels = {"L" + std::to_string(layer)};
    std::istringstream iss(req.prompt.raw_text);
    std::string w;
    int pos = 0;
    while (iss >> w) {
      ll.prompt_token_ids.push_back(100 + pos);
      ll.prompt_token_texts.push_back((pos > 0 ? " " : "") + w);
      LogitLensCell cell;
      cell.layer = layer;
      cell.pos = pos;
      cell.top_k = {LogitLensTokenProb{1, "the", 0.7f, 3.0f}};
      ll.cells.push_back(std::move(cell));
      ++pos;
    }
    return ll;
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override { locks_ = locks; }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    assert(!last_prompt_tokens_.empty());  // Enforces same precondition as real Autobrane backends!
    BranchSteerResult res;
    res.branch_pos = req.branch_pos;
    double align = 0.0;
    for (const auto& p : req.pins) {
      if (p.directional_ablate && p.direction.size() == verified_dir_.size()) {
        align = std::max(align, std::fabs(dot_vec(p.direction, verified_dir_)));
      }
    }
    if (align > 0.8) {
      res.token_ids = {501, 502, 503, 504};
      res.text = "ablated counterfactual divergence";
    } else {
      res.token_ids = {101, 102, 103, 104};
      res.text = "standard baseline continuation";
    }
    return res;
  }

  SelfIEResult decode_peak(const SelfIEReq&) override { return {}; }
  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}
  JacobianLensResult run_jacobian_lens(const JacobianLensReq&) override { return {}; }

  std::vector<SculptLockSpec> locks_;

 private:
  std::string id_;
  int H_ = 128;
  std::vector<float> verbal_dir_;
  std::vector<float> xeno_dir_;
  std::vector<float> verified_dir_;
  int sink_dim_ = 37;
  bool loaded_ = false;
  std::vector<int32_t> last_prompt_tokens_;
};

// ── Test 5: Full ConceptLibraryService pipeline + Atomic Save/Reload + Xenobrane K=96 ─────────────

void test_service_end_to_end_and_persistence(const std::filesystem::path& tmp) {
  constexpr int H = 128;
  constexpr int kSinkDim = 37;
  std::mt19937 rng(505);

  std::vector<std::vector<float>> dirs(3);
  for (int i = 0; i < 3; ++i) {
    dirs[static_cast<std::size_t>(i)] = unit_random(rng, H);
    dirs[static_cast<std::size_t>(i)][kSinkDim] = 0.0f;
  }
  orthonormalize(dirs);
  const auto& verbal_dir = dirs[0];
  const auto& verified_dir = dirs[1];
  const auto& xeno_dir = dirs[2];

  auto cfg = build_default_config();
  cfg.unload_settle_seconds = 0.0;
  const auto hw = probe_hardware();
  VRAMCoordinator coord(cfg, hw);
  auto mock = std::make_unique<ConceptMockBackend>("mockm", H, verbal_dir, xeno_dir, verified_dir,
                                                   kSinkDim);
  auto* mock_ptr = mock.get();
  coord.register_backend("mockm", std::move(mock));

  // Arm a pre-existing sculpt lock so we can verify knockout restores it cleanly.
  SculptLockSpec pre_lock;
  pre_lock.id = "user_armed_lock";
  pre_lock.strength = 0.5f;
  coord.set_armed_sculpt_locks("mockm", {pre_lock}, false);

  const auto xeno_dir_path = tmp / "xenobrane";
  const auto data_dir = tmp / "data";
  XenobraneService xeno(coord, xeno_dir_path, tmp / "probes");
  ConceptLibraryService svc(coord, xeno, data_dir);

  // 1. Decompose diverse prompts (default harvest_min_unexplained = 0.25) to populate Uncharted Pool
  //    and detect the privileged sink dim.
  const std::vector<std::string> prompts = {
      "alpha COURT1 beta COURT2 gamma COURT3 delta COURT4 eps COURT5 zeta p01 p02",
      "one COURT6 two COURT7 three COURT8 four COURT9 five COURT10 six p03 p04",
      "foo XENO1 bar XENO2 baz XENO3 qux XENO4 quux XENO5 corge p05 p06",
      "n1 XENO6 n2 XENO7 n3 XENO8 n4 XENO9 n5 XENO10 n6 p07 p08",
      "bg01 bg02 bg03 bg04 bg05 bg06 bg07 bg08 bg09 bg10 bg11 bg12",
      "bg13 bg14 bg15 bg16 bg17 bg18 bg19 bg20 bg21 bg22 bg23 bg24",
      "bg25 bg26 bg27 bg28 bg29 bg30 bg31 bg32 bg33 bg34 bg35 bg36",
      "bg37 bg38 bg39 bg40 bg41 bg42 bg43 bg44 bg45 bg46 bg47 bg48",
  };
  for (const auto& pr : prompts) {
    DecomposeReq dr;
    dr.model_id = "mockm";
    dr.prompt = pr;
    dr.harvest_to_pool = true;
    const auto out = svc.decompose_prompt(dr);
    assert(out.ok);
    assert(!out.points.empty());
    assert(!out.privileged_dims.empty() && out.privileged_dims[0].dim == kSinkDim);
    assert(out.mean_sink_share > 0.40f);
    assert(out.mean_unexplained_share > 0.40f);
    assert(out.pool_appended > 0);
  }

  // 2. Harvest recurring non-verbal atoms from Uncharted Pool -> should discover verified_dir & xeno_dir!
  HarvestReq hreq;
  hreq.model_id = "mockm";
  hreq.max_new_atoms = 8;
  hreq.min_cluster_size = 5;
  hreq.min_cohesion_cos = 0.45f;
  const auto hres = svc.harvest_candidates(hreq);
  assert(hres.ok);
  assert(hres.new_atoms_added >= 2);

  // Find which atom matches verified_dir and which matches xeno_dir.
  const auto atoms = svc.list_atoms("mockm", std::nullopt, /*include_directions=*/true);
  std::string verified_id, xeno_id;
  for (const auto& a : atoms) {
    assert(static_cast<int>(a.direction.size()) == H);
    if (dot_vec(a.direction, verified_dir) > 0.95) verified_id = a.atom_id;
    if (dot_vec(a.direction, xeno_dir) > 0.95) xeno_id = a.atom_id;
  }
  assert(!verified_id.empty() && !xeno_id.empty());

  // 3. Autointerp + Held-Out AUROC + Shuffled Control falsification.
  AutointerpReq areq;
  areq.model_id = "mockm";
  areq.n_describe = 5;
  areq.n_pos = 5;
  areq.n_neg = 5;
  const auto ares = svc.run_autointerp_falsify(areq);
  assert(ares.ok);
  assert(ares.processed >= 2);

  const auto a_ver = svc.get_atom("mockm", verified_id, true);
  const auto a_xen = svc.get_atom("mockm", xeno_id, true);
  assert(a_ver.has_value() && a_xen.has_value());
  assert(a_ver->status == ConceptStatus::Verified);
  assert(a_ver->heldout_auroc >= 0.95f);
  assert(a_ver->shuffled_control_auroc <= 0.60f);
  assert(a_xen->status == ConceptStatus::Xeno);
  assert(a_xen->heldout_auroc < 0.62f);

  // 4. Causal knockout verification (atom vs matched-norm orthogonal random control).
  KnockoutVerifyReq kreq;
  kreq.model_id = "mockm";
  kreq.atom_id = verified_id;
  kreq.prompt = "The COURT1 ruled on the motion";
  kreq.max_tokens = 12;
  const auto kres = svc.verify_knockout(kreq);
  assert(kres.ok);
  assert(kres.causal_verified);
  assert(kres.causal_kl_delta > 0.50f);
  assert(kres.control_kl_delta < 0.05f);
  assert(kres.causal_ratio > 10.0f);
  // Pre-existing armed sculpt lock MUST be restored cleanly!
  assert(mock_ptr->locks_.size() == 1 && mock_ptr->locks_[0].id == "user_armed_lock");

  // 5. Xenobrane projection with dynamic non-64 k_dim = 96!
  {
    constexpr int K = 96;
    constexpr int C = 16;
    XbrnV2Bundle bundle;
    bundle.version = 2;
    bundle.bundle_id = "synth_k96";
    bundle.name = "Synthetic K=96 Bundle";
    bundle.probe_bank_name = "synth";
    bundle.concept_count = C;
    bundle.k_dim = K;
    bundle.domains = {{"Law", "#38bdf8", 0.0f, 0.0f}};
    bundle.lon.assign(C, 0.0f);
    bundle.lat.assign(C, 0.0f);
    bundle.canopy_h.assign(C, 0.5f);
    bundle.u_xeno.assign(static_cast<std::size_t>(C) * K, 0.0f);
    for (int c = 0; c < C; ++c) {
      bundle.concepts.push_back(ConceptMeta{c, "Concept_" + std::to_string(c),
                                            "Concept_" + std::to_string(c), "p", 0, false});
      // Place concept 3 directly on axis 0 of K-space!
      bundle.u_xeno[static_cast<std::size_t>(c) * K + (c % K)] = 1.0f;
    }

    // Member 0 ("mockm"): W_PK column 0 == verified_dir, columns 1..K-1 orthogonal to BOTH verified_dir and xeno_dir!
    // Thus verified_dir is 100% IN-BRANE (out_of_brane_ratio ~= 0), while xeno_dir is 100% OUT-OF-BRANE (ratio ~= 1)!
    std::vector<std::vector<float>> span_basis;
    span_basis.push_back(verified_dir);
    span_basis.push_back(xeno_dir);  // Index 1 reserved as excluded out-of-brane axis!
    for (int k = 1; k < K; ++k) span_basis.push_back(unit_random(rng, H));
    orthonormalize(span_basis);

    XenobraneMemberModel mm0;
    mm0.model_id = "mockm";
    mm0.display_name = "MockModel";
    mm0.theme_hex = "#38BDF8";
    mm0.hidden_dim = H;
    mm0.num_taps = 1;
    mm0.optimal_tap_index = 0;
    mm0.tap_blocks = {8};
    mm0.tap_labels = {"L8"};
    mm0.probe_cos = {0.95f};
    mm0.mu_x.assign(H, 0.0f);
    mm0.mu_t.assign(K, 0.0f);
    mm0.w_pk.assign(static_cast<std::size_t>(H) * K, 0.0f);
    mm0.w_pk_pinv.assign(static_cast<std::size_t>(K) * H, 0.0f);
    for (int k = 0; k < K; ++k) {
      const auto& col = (k == 0) ? span_basis[0] : span_basis[static_cast<std::size_t>(k + 1)];
      for (int h = 0; h < H; ++h) {
        mm0.w_pk[static_cast<std::size_t>(h) * K + k] = col[static_cast<std::size_t>(h)];
        mm0.w_pk_pinv[static_cast<std::size_t>(k) * H + h] = col[static_cast<std::size_t>(h)];
      }
    }
    mm0.u_aligned = bundle.u_xeno;

    // Member 1 ("peer_model"): Concept 0 sits on axis 0 for cross-model resonance check.
    XenobraneMemberModel mm1 = mm0;
    mm1.model_id = "peer_model";
    mm1.display_name = "PeerModel";
    mm1.u_aligned = bundle.u_xeno;

    bundle.members = {mm0, mm1};
    bundle.mnn25_matrix = {1.0f, 0.8f, 0.8f, 1.0f};
    bundle.cka_matrix = {1.0f, 0.9f, 0.9f, 1.0f};
    save_xbrn_v2(bundle, xeno_dir_path / "synth_k96.xbrn2");

    const auto p_in = svc.project_to_xenobrane(
        ProjectAtomXenobraneReq{"mockm", verified_id, "synth_k96", 10});
    assert(p_in.ok);
    assert(p_in.k_dim == K);
    assert(p_in.out_of_brane_ratio < 0.05f);
    assert(!p_in.nearest_concepts.empty() && p_in.nearest_concepts[0].first == "Concept_0");
    assert(p_in.cross_model_resonance.size() == 1 &&
           p_in.cross_model_resonance[0].model_id == "peer_model" &&
           p_in.cross_model_resonance[0].max_cosine > 0.95f);

    const auto p_out =
        svc.project_to_xenobrane(ProjectAtomXenobraneReq{"mockm", xeno_id, "synth_k96", 10});
    assert(p_out.ok);
    assert(p_out.k_dim == K);
    assert(p_out.out_of_brane_ratio > 0.95f);
  }

  // 6. Atomic JSON + binary .f32 save/reload round-trip with a brand-new ConceptLibraryService!
  {
    const auto before_ver = svc.get_atom("mockm", verified_id, true);
    const auto before_sum = svc.summary("mockm");
    assert(before_ver.has_value());

    ConceptLibraryService svc2(coord, xeno, data_dir);
    const auto after_ver = svc2.get_atom("mockm", verified_id, true);
    const auto after_sum = svc2.summary("mockm");
    assert(after_ver.has_value());
    assert(after_sum.total_atoms == before_sum.total_atoms);
    assert(after_sum.verified_count == before_sum.verified_count);
    assert(after_sum.xeno_count == before_sum.xeno_count);
    assert(after_sum.pool_size == before_sum.pool_size);
    assert(after_ver->status == before_ver->status);
    assert(after_ver->label == before_ver->label);
    assert(after_ver->causal_verified == before_ver->causal_verified);
    assert(std::fabs(after_ver->heldout_auroc - before_ver->heldout_auroc) < 1e-6f);
    assert(std::fabs(after_ver->out_of_brane_ratio - before_ver->out_of_brane_ratio) < 1e-6f);
    assert(after_ver->direction.size() == before_ver->direction.size());
    for (std::size_t i = 0; i < after_ver->direction.size(); ++i) {
      assert(after_ver->direction[i] == before_ver->direction[i]);  // Bit-exact .f32 round-trip!
    }
    assert(std::filesystem::exists(data_dir / "concepts" / "mockm" / "library.json"));
    assert(std::filesystem::exists(data_dir / "concepts" / "mockm" / "atoms.f32"));
    assert(std::filesystem::exists(data_dir / "concepts" / "mockm" / "pool.json"));
    assert(std::filesystem::exists(data_dir / "concepts" / "mockm" / "pool.f32"));
  }

  std::cout << "[PASS] service_end_to_end_and_persistence (verified=" << verified_id
            << ", xeno=" << xeno_id << ", causal_ratio=" << kres.causal_ratio << ")\n";
}

}  // namespace

int main() {
  const auto hw = probe_hardware();
  const int gpu_dev = hw.has_primary_gpu() ? hw.primary_device : -1;

  test_nnls_exact_recovery_and_orthogonality(gpu_dev);
  test_privileged_sink_detection_and_decompose(gpu_dev);
  test_spherical_atom_harvesting(gpu_dev);
  test_auroc_and_classification();

  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_concept_library";
  std::filesystem::remove_all(tmp);
  test_service_end_to_end_and_persistence(tmp);
  std::filesystem::remove_all(tmp);

  std::cout << "ALL CONCEPT LIBRARY & NON-VERBAL ENGINE TESTS PASSED\n";
  return 0;
}
