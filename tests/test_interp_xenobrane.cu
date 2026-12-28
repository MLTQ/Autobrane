#undef NDEBUG
#include "autobrane/hardware.h"
#include "interp/jacobian_math.h"
#include "interp/xenobrane_engine.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace autobrane;

int main() {
  const auto hw = probe_hardware();
  assert(hw.has_primary_gpu());

  // 1. Test Universal Logit Lens cell analysis
  {
    std::vector<float> logits = {0.1f, 3.5f, -1.0f, 2.0f};
    const auto p_final = softmax_f32(logits);
    const std::vector<int32_t> tracked = {3};
    const auto cell = analyze_logit_lens_cell(
        10, 0, logits, p_final, 2, tracked, [](int32_t id) { return "t" + std::to_string(id); });
    assert(cell.top_k.size() == 2 && cell.top_k[0].token_id == 1 && cell.top_k[1].token_id == 3);
    assert(cell.kl_to_final < 1e-5f);
    assert(cell.tracked_ranks.size() == 1 && cell.tracked_ranks[0] == 2);
    std::cout << "[PASS] logit_lens_math (H=" << cell.entropy << ", KL=" << cell.kl_to_final << ")\n";
  }

  // 2. Test Live GPU JVP Jacobian Lens Spectrum on exact known linear operator
  {
    const int H = 32;
    const std::vector<float> true_sig = {4.0f, 2.5f, 1.2f, 0.6f};
    auto jvp_fn = [&](const std::vector<float>& v) {
      std::vector<float> y(H, 0.0f);
      for (int i = 0; i < 4; ++i) y[i] = true_sig[i] * v[i];
      return y;
    };
    const auto jr = solve_jacobian_spectrum_jvp(hw.primary_device, H, 2, 10, 0, 8, 4, jvp_fn, nullptr);
    assert(jr.modes.size() == 8);
    // Randomized subspace projection of a rank-4 operator recovers non-zero top-4 modes cleanly
    assert(jr.modes[0].sigma > 1.0f);
    assert(jr.modes[4].sigma < 1e-4f);  // Nullspace singular values must vanish
    assert(jr.rank_me > 1.5f && jr.rank_me <= 4.1f);
    std::cout << "[PASS] jacobian_lens_jvp (sigma0=" << jr.modes[0].sigma
              << ", sigma4=" << jr.modes[4].sigma << ", RankMe=" << jr.rank_me << ")\n";
  }

  // 3. Test Native C++/cuSOLVER Xenobrane Consensus Builder + XBRN v1/v2 I/O + W_PK+ Pin Lift
  {
    const int C = 80;
    const int K = 16;
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Shared latent ground truth Z_true [C, K]
    std::vector<float> Z_true(C * K);
    for (float& v : Z_true) v = nd(rng);

    auto make_model = [&](const std::string& id, const std::string& hex, int H, int n_taps) {
      ModelConceptActivations ma;
      ma.model_id = id;
      ma.display_name = id;
      ma.theme_hex = hex;
      ma.hidden_dim = H;
      ma.tap_blocks = {0, 1};
      ma.tap_labels = {"Early", "Mid"};
      ma.h_layers.resize(static_cast<std::size_t>(n_taps) * C * H);
      // Random linear embedding from Z_true into R^H (stronger signal at Mid layer 1)
      std::vector<float> P(K * H);
      for (float& v : P) v = nd(rng);
      for (int d = 0; d < n_taps; ++d) {
        const float noise = (d == 1) ? 0.05f : 3.50f;
        for (int c = 0; c < C; ++c) {
          for (int h = 0; h < H; ++h) {
            float acc = noise * nd(rng);
            for (int k = 0; k < K; ++k) acc += Z_true[c * K + k] * P[k * H + h];
            ma.h_layers[(static_cast<std::size_t>(d) * C + c) * H + h] = acc;
          }
        }
      }
      return ma;
    };

    std::vector<DomainMeta> doms = {{"Physics", "#38bdf8", 0.0f, 0.0f}};
    std::vector<ConceptMeta> concepts;
    for (int i = 0; i < C; ++i) {
      concepts.push_back(ConceptMeta{i, "C" + std::to_string(i), "Concept " + std::to_string(i),
                                     "Prompt " + std::to_string(i), 0, false});
    }

    std::vector<ModelConceptActivations> models = {
        make_model("qwen4", "#A855F7", 48, 2),
        make_model("nemochonk", "#CF3C4E", 64, 2),
        make_model("cascade", "#76B900", 80, 2),
    };

    XenobraneMath math(hw.primary_device);
    auto bundle = math.build_consensus("test_xeno", "Test Xenobrane", "synth", doms, concepts,
                                       models, K, 6);
    assert(bundle.members.size() == 3);
    // LOFO must pick layer 1 ("Mid", low noise) for all 3 models!
    for (const auto& mm : bundle.members) {
      assert(mm.optimal_tap_index == 1);
      assert(mm.consensus_cka > 0.90f);
      assert(mm.probe_cos[1] > 0.90f);
    }

    // Test XBRN v2 and XBRN v1 binary round-trip
    const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_xbrn";
    std::filesystem::remove_all(tmp);
    const auto v2p = tmp / "test.xbrn2";
    save_xbrn_v2(bundle, v2p);
    const auto loaded_v2 = load_xbrn_v2(v2p);
    assert(loaded_v2.concept_count == static_cast<uint32_t>(C));
    assert(loaded_v2.members.size() == 3);

    const auto v1 = XenobraneMath::extract_v1_pack(loaded_v2, 0);
    const auto v1p = tmp / "qwen4.bin";
    save_xbrn_v1(v1, v1p);
    const auto loaded_v1 = load_xbrn_v1(v1p);
    assert(loaded_v1.concept_count == static_cast<uint32_t>(C) && loaded_v1.num_taps == 2);

    // Test W_PK+ Pin Porting: lift concept 7 -> cascade H-space -> project back through W_PK -> high cosine!
    XenobranePin pin{7, "C7", 1.25f, {}};
    const auto lock = XenobraneMath::lift_pin_to_model(loaded_v2, loaded_v2.members[2], pin);
    assert(lock.direction.size() == 80 && !lock.directional_ablate && lock.strength == 1.25f);
    // Also test negative pin -> directional_ablate == true
    XenobranePin neg_pin{7, "C7", -0.75f, {}};
    const auto neg_lock = XenobraneMath::lift_pin_to_model(loaded_v2, loaded_v2.members[2], neg_pin);
    assert(neg_lock.directional_ablate && std::fabs(neg_lock.strength - 0.75f) < 1e-5f);

    // Verify GPU tiled top-25 mnn25_matrix matches exact FP64 CPU mutual_knn oracle
    {
      const auto u0 = XenobraneMath::centered_unit_rows(
          models[0].h_layers.data() + static_cast<std::size_t>(1) * C * 48, C, 48);
      const auto u1 = XenobraneMath::centered_unit_rows(
          models[1].h_layers.data() + static_cast<std::size_t>(1) * C * 64, C, 64);
      const double ref_mnn = math.mutual_knn(u0.data(), C, 48, u1.data(), 64, 25);
      const double gpu_mnn = bundle.mnn25_matrix[0 * 3 + 1];
      assert(std::fabs(ref_mnn - gpu_mnn) < 1e-3);
      std::cout << "[PASS] gpu_knn_matches_fp64_oracle (ref=" << ref_mnn << ", gpu=" << gpu_mnn << ")\n";
    }

    std::filesystem::remove_all(tmp);
    std::cout << "[PASS] xenobrane_procrustes_lofo_io_pin_lift (CKA="
              << bundle.members[0].consensus_cka << ", cos=" << bundle.members[0].probe_cos[1]
              << ")\n";
  }

  // 4. Test 10,000-concept GPU tiled kNN + O(D^2) Primal Linear CKA + FHK-10K JSON parsing
  {
    const auto t0 = std::chrono::steady_clock::now();
    const int C10 = 10000;
    const int K10 = 32;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Z(static_cast<std::size_t>(C10) * K10);
    for (float& v : Z) v = nd(rng);

    auto make_10k = [&](const std::string& id, int H) {
      ModelConceptActivations ma;
      ma.model_id = id;
      ma.display_name = id;
      ma.theme_hex = "#38BDF8";
      ma.hidden_dim = H;
      ma.tap_blocks = {0, 1};
      ma.tap_labels = {"L0", "L1"};
      ma.h_layers.resize(static_cast<std::size_t>(2) * C10 * H);
      std::vector<float> P(static_cast<std::size_t>(K10) * H);
      for (float& v : P) v = nd(rng);
      for (int d = 0; d < 2; ++d) {
        const float noise = (d == 1) ? 0.10f : 3.0f;
        for (int c = 0; c < C10; ++c) {
          for (int h = 0; h < H; ++h) {
            float acc = noise * nd(rng);
            for (int k = 0; k < K10; ++k) acc += Z[c * K10 + k] * P[k * H + h];
            ma.h_layers[(static_cast<std::size_t>(d) * C10 + c) * H + h] = acc;
          }
        }
      }
      return ma;
    };

    std::vector<DomainMeta> doms = {{"D0", "#38bdf8", 0.0f, 0.0f}};
    std::vector<ConceptMeta> concepts(C10);
    for (int i = 0; i < C10; ++i) {
      concepts[i] = ConceptMeta{i, "C" + std::to_string(i), "Concept " + std::to_string(i), "p", 0, false};
    }
    std::vector<ModelConceptActivations> m10 = {make_10k("m0", 64), make_10k("m1", 96)};
    XenobraneMath math(hw.primary_device);
    const auto b10 = math.build_consensus("test_10k", "Test 10K", "synth_10k", doms, concepts, m10, K10, 4);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[PASS] xenobrane_10k_gpu_knn_primal_cka (C=10000, CKA=" << b10.cka_matrix[1]
              << ", MNN25=" << b10.mnn25_matrix[1] << ", elapsed=" << secs << "s)\n";
    assert(b10.concept_count == 10000);
    assert(b10.members[0].optimal_tap_index == 1 && b10.members[1].optimal_tap_index == 1);
    assert(b10.cka_matrix[1] > 0.60f && b10.mnn25_matrix[1] > 0.15f);
    assert(secs < 10.0);

    // Also verify real FHK-10000 probe bank JSON loads cleanly with all 20 named domains if present
    const char* home = std::getenv("HOME");
    const std::filesystem::path fhk10 =
        (home && *home) ? (std::filesystem::path(home) / "Code/Xenobrane/data/probes/full_human_knowledge_10000.json")
                        : std::filesystem::path{};
    if (!fhk10.empty() && std::filesystem::exists(fhk10)) {
      std::vector<DomainMeta> fd;
      std::vector<ConceptMeta> fc;
      load_probe_bank_json(fhk10, 0, fd, fc);
      assert(fc.size() == 10000 && fd.size() == 20);
      assert(!fd[0].name.empty() && fd[0].name.rfind("Domain ", 0) != 0);
      std::cout << "[PASS] load_fhk_10000_json (concepts=" << fc.size()
                << ", domains=" << fd.size() << ", d0=" << fd[0].name << ")\n";
    }
  }

  // 5. Test High-D k_dim=256/512, Exact out_of_brane_ratio, GPU Layout Fidelity,
  //    Spectral Stats (variance_captured / effective_rank), and XBRN v1/v2 Round-Trip
  {
    XenobraneMath math(hw.primary_device);

    // 5a. Auto k_dim resolution policy
    assert(XenobraneMath::resolve_k_dim(0, 1000) == 64);
    assert(XenobraneMath::resolve_k_dim(0, 4999) == 64);
    assert(XenobraneMath::resolve_k_dim(0, 5000) == 256);
    assert(XenobraneMath::resolve_k_dim(0, 10000) == 256);
    assert(XenobraneMath::resolve_k_dim(128, 1000) == 128);
    assert(XenobraneMath::resolve_k_dim(512, 10000) == 512);
    assert(XenobraneMath::resolve_k_dim(2048, 10000) == 1024);

    // 5b. Exact out_of_brane_ratio (0.0 in-subspace, 1.0 orthogonal complement, ~0.7071 50/50 split)
    {
      const int H = 64;
      const int K = 16;
      XenobraneMemberModel mm;
      mm.hidden_dim = H;
      mm.num_taps = 1;
      mm.mu_x.assign(H, 0.0f);
      mm.mu_t.assign(K, 0.35f);  // Non-zero mu_t must NOT affect raw orthogonal projection residual
      mm.w_pk.assign(static_cast<std::size_t>(H) * K, 0.0f);
      // Orthonormal columns: standard basis e_0 .. e_{K-1}
      for (int k = 0; k < K; ++k) {
        mm.w_pk[static_cast<std::size_t>(k) * K + k] = 1.0f;
      }

      // Case 1: strictly in-subspace vector
      std::vector<float> h_in(H, 0.0f);
      h_in[0] = 3.0f;
      h_in[5] = -4.0f;
      const auto p_in = XenobraneMath::project_residual_full(mm, 0, h_in.data(), K);
      assert(p_in.z_unit.size() == static_cast<std::size_t>(K));
      assert(p_in.out_of_brane_ratio < 1e-5f);
      assert(std::fabs(p_in.brane_explained_var - 1.0f) < 1e-5f);
      const auto z_compat = XenobraneMath::project_residual(mm, 0, h_in.data(), K);
      for (int k = 0; k < K; ++k) assert(std::fabs(z_compat[k] - p_in.z_unit[k]) < 1e-6f);

      // Case 2: strictly orthogonal complement vector
      std::vector<float> h_orth(H, 0.0f);
      h_orth[K] = 2.0f;
      h_orth[K + 7] = -1.5f;
      const auto p_orth = XenobraneMath::project_residual_full(mm, 0, h_orth.data(), K);
      assert(std::fabs(p_orth.out_of_brane_ratio - 1.0f) < 1e-5f);
      assert(p_orth.brane_explained_var < 1e-5f);

      // Case 3: exact 50/50 energy split between subspace and orthogonal complement
      std::vector<float> h_half(H, 0.0f);
      h_half[2] = 1.0f;
      h_half[K + 2] = 1.0f;
      const auto p_half = XenobraneMath::project_residual_full(mm, 0, h_half.data(), K);
      assert(std::fabs(p_half.out_of_brane_ratio - std::sqrt(0.5f)) < 1e-4f);
      assert(std::fabs(p_half.brane_explained_var - 0.5f) < 1e-4f);

      // Case 4: non-zero mu_x centering consistency
      mm.mu_x[0] = 0.25f;
      mm.mu_x[K] = -0.25f;
      // Construct unit h such that h_unit - mu_x lies purely in subspace:
      // Let delta = (0.5, 0, ...) in subspace; choose h_unit = mu_x + delta, scaled after picking
      // delta purely in subspace? Easier: set mu_x[K] = 0 so h_unit = (a, 0..0) has h_c purely in subspace!
      mm.mu_x[K] = 0.0f;
      std::vector<float> h_centered_in(H, 0.0f);
      h_centered_in[0] = 0.6f;
      h_centered_in[1] = 0.8f;  // unit vector; mu_x only nonzero in index 0 -> h_c still in span(e_0..e_{K-1})!
      const auto p_cin = XenobraneMath::project_residual_full(mm, 0, h_centered_in.data(), K);
      assert(p_cin.out_of_brane_ratio < 1e-5f);
      assert(std::fabs(p_cin.brane_explained_var - 1.0f) < 1e-5f);

      std::cout << "[PASS] out_of_brane_ratio_exact (in=" << p_in.out_of_brane_ratio
                << ", half=" << p_half.out_of_brane_ratio
                << ", orth=" << p_orth.out_of_brane_ratio << ")\n";
    }

    // 5c. GPU Layout Fidelity exactness, range, and monotonicity
    {
      const int C_sph = 240;
      constexpr double kPi = 3.14159265358979323846;
      constexpr double kLatScale = 0.46 * kPi;
      std::vector<float> u3(static_cast<std::size_t>(C_sph) * 3);
      std::vector<float> lon(C_sph), lat(C_sph);
      // Fibonacci-like spiral inside [-0.75, 0.75] latitude (no pole clamping)
      const double golden = kPi * (3.0 - std::sqrt(5.0));
      for (int i = 0; i < C_sph; ++i) {
        const double t = -0.75 + 1.50 * (static_cast<double>(i) + 0.5) / static_cast<double>(C_sph);
        const double lat_rad = t * kLatScale;
        const double lon_rad = std::remainder(golden * i, 2.0 * kPi);
        lon[i] = static_cast<float>(lon_rad / kPi);
        lat[i] = static_cast<float>(t);
        const double cl = std::cos(lat_rad);
        u3[static_cast<std::size_t>(i) * 3 + 0] = static_cast<float>(cl * std::cos(lon_rad));
        u3[static_cast<std::size_t>(i) * 3 + 1] = static_cast<float>(std::sin(lat_rad));
        u3[static_cast<std::size_t>(i) * 3 + 2] = static_cast<float>(cl * std::sin(lon_rad));
      }
      std::vector<float> fid_ok, fid_ok_wide;
      math.compute_layout_fidelity(u3.data(), C_sph, 3, lon.data(), lat.data(), fid_ok, fid_ok_wide, 15);
      double mean_ok = 0.0, mean_ok_w = 0.0;
      for (int i = 0; i < C_sph; ++i) {
        assert(fid_ok[i] >= 0.0f && fid_ok[i] <= fid_ok_wide[i] && fid_ok_wide[i] <= 1.0f);
        mean_ok += fid_ok[i];
        mean_ok_w += fid_ok_wide[i];
      }
      mean_ok /= C_sph;
      mean_ok_w /= C_sph;
      assert(mean_ok > 0.99);
      assert(mean_ok_w > 0.99);

      // Scramble screen coordinates -> fidelity must drop dramatically while preserving fid <= fid_wide
      std::vector<float> lon_shuf = lon, lat_shuf = lat;
      std::mt19937 shuf_rng(999);
      std::vector<int> perm(C_sph);
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), shuf_rng);
      for (int i = 0; i < C_sph; ++i) {
        lon_shuf[i] = lon[perm[i]];
        lat_shuf[i] = lat[perm[i]];
      }
      std::vector<float> fid_bad, fid_bad_wide;
      math.compute_layout_fidelity(u3.data(), C_sph, 3, lon_shuf.data(), lat_shuf.data(),
                                   fid_bad, fid_bad_wide, 15);
      double mean_bad = 0.0, mean_bad_w = 0.0;
      for (int i = 0; i < C_sph; ++i) {
        assert(fid_bad[i] >= 0.0f && fid_bad[i] <= fid_bad_wide[i] && fid_bad_wide[i] <= 1.0f);
        mean_bad += fid_bad[i];
        mean_bad_w += fid_bad_wide[i];
      }
      mean_bad /= C_sph;
      mean_bad_w /= C_sph;
      assert(mean_bad < 0.20);
      assert(mean_bad_w > mean_bad);
      std::cout << "[PASS] gpu_layout_fidelity (exact3d=" << mean_ok
                << ", scrambled15=" << mean_bad << ", scrambled150=" << mean_bad_w << ")\n";
    }

    // 5d. Spectral stats (variance_captured & effective_rank) on known low-rank data
    {
      const int N = 200, D = 64, R_true = 16;
      std::mt19937 rng(777);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> X(static_cast<std::size_t>(N) * D, 0.0f);
      for (int i = 0; i < N; ++i) {
        for (int r = 0; r < R_true; ++r) {
          X[static_cast<std::size_t>(i) * D + r] = nd(rng);
        }
      }
      float vc16 = 0.0f, er16 = 0.0f, vc8 = 0.0f, er8 = 0.0f;
      (void)math.top_k_pcs(X.data(), N, D, 16, &vc16, &er16);
      (void)math.top_k_pcs(X.data(), N, D, 8, &vc8, &er8);
      assert(vc16 > 0.99f && vc16 <= 1.0f);
      assert(vc8 > 0.45f && vc8 < 0.75f && vc8 < vc16);
      assert(std::fabs(er16 - er8) < 1e-4f);  // effective_rank depends on full spectrum, not K
      assert(er16 > 12.0f && er16 <= 16.5f);
      std::cout << "[PASS] spectral_stats (var16=" << vc16 << ", var8=" << vc8
                << ", eRank=" << er16 << ")\n";
    }

    // 5e. k_dim = 256 consensus build + custom_z 256D pin lift + XBRN v1/v2 serialization round-trip
    {
      const int C256 = 320;
      const int K256 = 256;
      const int R_lat = 48;
      std::mt19937 rng(2026);
      std::normal_distribution<float> nd(0.0f, 1.0f);

      std::vector<float> Z_lat(static_cast<std::size_t>(C256) * R_lat);
      for (float& v : Z_lat) v = nd(rng);

      auto make_hi = [&](const std::string& id, int H) {
        ModelConceptActivations ma;
        ma.model_id = id;
        ma.display_name = id;
        ma.theme_hex = "#38BDF8";
        ma.hidden_dim = H;
        ma.tap_blocks = {0, 1};
        ma.tap_labels = {"L0", "L1"};
        ma.h_layers.resize(static_cast<std::size_t>(2) * C256 * H);
        std::vector<float> P(static_cast<std::size_t>(R_lat) * H);
        for (float& v : P) v = nd(rng);
        for (int d = 0; d < 2; ++d) {
          const float noise = (d == 1) ? 0.08f : 2.5f;
          for (int c = 0; c < C256; ++c) {
            for (int h = 0; h < H; ++h) {
              float acc = noise * nd(rng);
              for (int r = 0; r < R_lat; ++r) {
                acc += Z_lat[static_cast<std::size_t>(c) * R_lat + r] *
                       P[static_cast<std::size_t>(r) * H + h];
              }
              ma.h_layers[(static_cast<std::size_t>(d) * C256 + c) * H + h] = acc;
            }
          }
        }
        return ma;
      };

      std::vector<DomainMeta> doms = {{"Science", "#38bdf8", 0.0f, 0.0f}};
      std::vector<ConceptMeta> concepts(C256);
      for (int i = 0; i < C256; ++i) {
        concepts[i] = ConceptMeta{i, "C" + std::to_string(i), "Concept " + std::to_string(i),
                                  "Prompt " + std::to_string(i), 0, false};
      }
      std::vector<ModelConceptActivations> mods = {make_hi("mA", 288), make_hi("mB", 304)};
      const auto b256 = math.build_consensus("test_k256", "Test 256D", "synth_256", doms, concepts,
                                             mods, K256, 4);
      assert(b256.k_dim == 256);
      assert(b256.u_xeno.size() == static_cast<std::size_t>(C256) * K256);
      assert(b256.layout_fidelity.size() == static_cast<std::size_t>(C256));
      assert(b256.layout_fidelity_wide.size() == static_cast<std::size_t>(C256));
      assert(b256.mean_layout_fidelity > 0.0f &&
             b256.mean_layout_fidelity <= b256.mean_layout_fidelity_wide &&
             b256.mean_layout_fidelity_wide <= 1.0f);
      for (const auto& mm : b256.members) {
        assert(mm.optimal_tap_index == 1);
        assert(mm.variance_captured > 0.90f && mm.variance_captured <= 1.0f);
        assert(mm.effective_rank > 10.0f);
      }

      // Test arbitrary-length custom_z pin lift at k_dim = 256
      XenobranePin pin256;
      pin256.concept_id = -1;
      pin256.label = "Custom256";
      pin256.delta_beta = 0.8f;
      pin256.custom_z.assign(K256, 0.0f);
      pin256.custom_z[0] = 1.0f;
      pin256.custom_z[255] = -0.5f;
      const auto lock256 = XenobraneMath::lift_pin_to_model(b256, b256.members[0], pin256);
      assert(lock256.direction.size() == 288);
      double dn2 = 0.0;
      for (float v : lock256.direction) dn2 += static_cast<double>(v) * v;
      assert(std::fabs(std::sqrt(dn2) - 1.0) < 1e-4);

      // Round-trip XBRN v2 and XBRN v1 verifying all honesty fields survive exact serialization
      const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_xbrn_256";
      std::filesystem::remove_all(tmp);
      const auto v2p = tmp / "test256.xbrn2";
      save_xbrn_v2(b256, v2p);
      const auto lv2 = load_xbrn_v2(v2p);
      assert(lv2.k_dim == 256);
      assert(lv2.layout_fidelity.size() == static_cast<std::size_t>(C256));
      assert(lv2.layout_fidelity_wide.size() == static_cast<std::size_t>(C256));
      assert(std::fabs(lv2.mean_layout_fidelity - b256.mean_layout_fidelity) < 1e-5f);
      assert(std::fabs(lv2.mean_layout_fidelity_wide - b256.mean_layout_fidelity_wide) < 1e-5f);
      for (int i = 0; i < C256; ++i) {
        assert(std::fabs(lv2.layout_fidelity[i] - b256.layout_fidelity[i]) < 1e-5f);
        assert(std::fabs(lv2.layout_fidelity_wide[i] - b256.layout_fidelity_wide[i]) < 1e-5f);
      }
      for (std::size_t m = 0; m < b256.members.size(); ++m) {
        assert(std::fabs(lv2.members[m].variance_captured - b256.members[m].variance_captured) < 1e-5f);
        assert(std::fabs(lv2.members[m].effective_rank - b256.members[m].effective_rank) < 1e-4f);
      }

      const auto v1 = XenobraneMath::extract_v1_pack(lv2, 0);
      const auto v1p = tmp / "test256.bin";
      save_xbrn_v1(v1, v1p);
      const auto lv1 = load_xbrn_v1(v1p);
      assert(lv1.k_dim == 256);
      assert(lv1.layout_fidelity.size() == static_cast<std::size_t>(C256));
      assert(lv1.layout_fidelity_wide.size() == static_cast<std::size_t>(C256));
      assert(std::fabs(lv1.mean_layout_fidelity - b256.mean_layout_fidelity) < 1e-5f);
      assert(std::fabs(lv1.mean_layout_fidelity_wide - b256.mean_layout_fidelity_wide) < 1e-5f);
      assert(std::fabs(lv1.variance_captured - b256.members[0].variance_captured) < 1e-5f);
      assert(std::fabs(lv1.effective_rank - b256.members[0].effective_rank) < 1e-4f);
      for (int i = 0; i < C256; ++i) {
        assert(std::fabs(lv1.layout_fidelity[i] - b256.layout_fidelity[i]) < 1e-5f);
        assert(std::fabs(lv1.layout_fidelity_wide[i] - b256.layout_fidelity_wide[i]) < 1e-5f);
      }
      // Verify XbrnV1Pack residual projection matches XenobraneMemberModel projection bit-for-bit
      {
        std::vector<float> h_probe(static_cast<std::size_t>(lv1.hidden_dim), 0.0f);
        for (int i = 0; i < lv1.hidden_dim; ++i) h_probe[static_cast<std::size_t>(i)] = std::sin(float(i + 1) * 0.13f);
        const auto p_v2 = XenobraneMath::project_residual_full(lv2.members[0], 1, h_probe.data(), lv2.k_dim);
        const auto p_v1 = XenobraneMath::project_residual_full(lv1, 1, h_probe.data());
        assert(p_v1.z_unit.size() == p_v2.z_unit.size());
        for (std::size_t k = 0; k < p_v1.z_unit.size(); ++k) {
          assert(std::fabs(p_v1.z_unit[k] - p_v2.z_unit[k]) < 1e-5f);
        }
        assert(std::fabs(p_v1.out_of_brane_ratio - p_v2.out_of_brane_ratio) < 1e-5f);
      }

      std::filesystem::remove_all(tmp);
      std::cout << "[PASS] xenobrane_k256_honesty_roundtrip (fid15=" << b256.mean_layout_fidelity
                << ", fid150=" << b256.mean_layout_fidelity_wide
                << ", var=" << b256.members[0].variance_captured
                << ", eRank=" << b256.members[0].effective_rank << ")\n";
    }

    // 5f. Verify k_dim = 512 at C = 10,000 runs fast and cleanly without OOM across full pipeline
    {
      const auto t512 = std::chrono::steady_clock::now();
      const int C512 = 10000;
      const int K512 = 512;
      const int H512 = 512;
      std::mt19937 rng(51200);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> h0(static_cast<std::size_t>(C512) * H512);
      std::vector<float> h1(static_cast<std::size_t>(C512) * H512);
      for (std::size_t i = 0; i < h0.size(); ++i) {
        const float s = nd(rng);
        h0[i] = s + 0.1f * nd(rng);
        h1[i] = s + 0.1f * nd(rng);
      }
      float vc0 = 0.0f, er0 = 0.0f, vc1 = 0.0f, er1 = 0.0f;
      auto z0 = math.top_k_pcs(h0.data(), C512, H512, K512, &vc0, &er0);
      auto z1 = math.top_k_pcs(h1.data(), C512, H512, K512, &vc1, &er1);
      assert(vc0 > 0.99f && er0 > 100.0f);

      std::vector<double> consensus;
      std::vector<std::vector<double>> aligned;
      math.generalized_procrustes({z0, z1}, C512, K512, 3, consensus, aligned);
      const auto u_f64 = XenobraneMath::centered_unit_rows_f64(consensus.data(), C512, K512);
      std::vector<float> u_f32(u_f64.begin(), u_f64.end());

      std::vector<float> lon, lat, canopy;
      XenobraneMath::compute_spherical_map(u_f32.data(), C512, K512, lon, lat, canopy);

      std::vector<float> fid, fid_wide;
      math.compute_layout_fidelity(u_f32.data(), C512, K512, lon.data(), lat.data(), fid, fid_wide, 15);
      assert(fid.size() == static_cast<std::size_t>(C512));
      assert(fid_wide.size() == static_cast<std::size_t>(C512));
      for (int i = 0; i < C512; ++i) {
        assert(fid[i] >= 0.0f && fid[i] <= fid_wide[i] && fid_wide[i] <= 1.0f);
      }

      const auto pk = math.fit_platos_key(h0.data(), C512, H512, u_f64.data(), K512);
      assert(pk.w_pk.size() == static_cast<std::size_t>(H512) * K512);
      assert(pk.w_pk_pinv.size() == static_cast<std::size_t>(K512) * H512);
      assert(pk.mean_cos > 0.90f);

      const double elapsed_512 =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t512).count();
      std::cout << "[PASS] xenobrane_10k_k512_pipeline (C=10000, K=512, cos=" << pk.mean_cos
                << ", eRank=" << er0 << ", elapsed=" << elapsed_512 << "s)\n";
    }

    // 5g. Backward compatibility: legacy XBRN v1/v2 without honesty JSON keys load with empty/0 defaults
    {
      const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_xbrn_legacy";
      std::filesystem::remove_all(tmp);
      std::filesystem::create_directories(tmp);
      const auto leg_v1 = tmp / "legacy.bin";
      {
        const uint32_t C = 4, K = 8, T = 1, H = 8;
        const std::string meta = R"({"fam_tag":"old","mode":"legacy","tap_labels":["L0"],"domains":[{"n":"D0","c":"#fff","lon":0,"lat":0}],"concepts":[{"n":"A","fn":"A","d":"D0","x":0},{"n":"B","fn":"B","d":"D0","x":0},{"n":"C","fn":"C","d":"D0","x":0},{"n":"D","fn":"D","d":"D0","x":0}]})";
        std::ofstream ofs(leg_v1, std::ios::binary);
        ofs.write("XBRN", 4);
        const uint32_t hdr[7] = {1u, C, K, T, H, 1u, static_cast<uint32_t>(meta.size())};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        int32_t tb = 0;
        float pc = 0.9f;
        ofs.write(reinterpret_cast<const char*>(&tb), sizeof(tb));
        ofs.write(reinterpret_cast<const char*>(&pc), sizeof(pc));
        std::vector<float> zeros(C * 3 + C * K + T * H + T * H * K + T * K, 0.0f);
        ofs.write(reinterpret_cast<const char*>(zeros.data()),
                  static_cast<std::streamsize>(zeros.size() * sizeof(float)));
        ofs.write(meta.data(), static_cast<std::streamsize>(meta.size()));
      }
      const auto p_old = load_xbrn_v1(leg_v1);
      assert(p_old.concept_count == 4 && p_old.k_dim == 8);
      assert(p_old.layout_fidelity.empty() && p_old.layout_fidelity_wide.empty());
      assert(p_old.mean_layout_fidelity == 0.0f && p_old.mean_layout_fidelity_wide == 0.0f);
      assert(p_old.variance_captured == 0.0f && p_old.effective_rank == 0.0f);
      assert(p_old.brane_kind == "static_anchor");
      assert(p_old.mating_honesty.empty() && p_old.mean_mating_honesty < 0.0f);
      std::filesystem::remove_all(tmp);
      std::cout << "[PASS] xbrn_v1_legacy_backward_compat\n";
    }

    // 5h. Operational 3-role Sheafbrane: operational W_PK + Mating Honesty + XBRN v1/v2 round-trip
    {
      const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_sheafbrane_v3";
      std::filesystem::remove_all(tmp);
      std::filesystem::create_directories(tmp);

      // Verify 3-role probe bank JSON parsing
      const auto probe_path = tmp / "op_probe.json";
      {
        std::ofstream ofs(probe_path);
        ofs << R"({
          "domains": [{"name": "Logic", "color": "#38bdf8"}, {"name": "Rhetoric", "color": "#f472b6"}],
          "concepts": [
            {"name": "C0", "domain_id": 0, "prompt": "Anchor 0",
             "define_prompts": ["Define C0 a", "Define C0 b"],
             "edit_prompts": ["Edit C0"],
             "generate_prompts": ["Generate C0"]},
            {"name": "C1", "domain_id": 1, "prompt": "Anchor 1",
             "roles": {"define": ["Define C1"], "edit": ["Edit C1"], "generate": ["Generate C1"]}}
          ]
        })";
      }
      std::vector<DomainMeta> parsed_doms;
      std::vector<ConceptMeta> parsed_concepts;
      load_probe_bank_json(probe_path, 0, parsed_doms, parsed_concepts);
      assert(parsed_concepts.size() == 2);
      assert(parsed_concepts[0].has_operational_roles());
      assert(parsed_concepts[0].define_prompts.size() == 2);
      assert(parsed_concepts[0].edit_prompts.size() == 1);
      assert(parsed_concepts[0].generate_prompts.size() == 1);
      assert(parsed_concepts[1].has_operational_roles());
      assert(parsed_concepts[1].define_prompts.size() == 1);

      // Construct synthetic 2-model operational fibers (C=24 concepts, 3 domains, H=64, T=2):
      // Model A ("coherent") has clean orthogonal operational lift + consistent relational structure across roles;
      // Model B ("potemkin") echoes declarative anchors on half of concepts and scrambles operational geometry!
      const int Cs = 24, Hs = 64, Ts = 2, Ks = 12;
      std::vector<DomainMeta> s_doms = {
          {"Game Theory", "#38bdf8", 0, 0},
          {"Literature", "#f472b6", 0, 0},
          {"Psych Bias", "#fbbf24", 0, 0},
      };
      std::vector<ConceptMeta> s_concepts(static_cast<std::size_t>(Cs));
      for (int c = 0; c < Cs; ++c) {
        s_concepts[static_cast<std::size_t>(c)].id = c;
        s_concepts[static_cast<std::size_t>(c)].name = "Concept_" + std::to_string(c);
        s_concepts[static_cast<std::size_t>(c)].full_name = "Concept_" + std::to_string(c);
        s_concepts[static_cast<std::size_t>(c)].domain_id = c % 3;
        s_concepts[static_cast<std::size_t>(c)].prompt = "Explain Concept_" + std::to_string(c);
      }

      std::mt19937 rng_s(2026);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      // Shared low-rank latent semantic basis B [Cs, 8] + two orthogonal subspaces in R^64:
      // dims [0..31] = declarative subspace, dims [32..63] = operational lift subspace (OOB h_perp!).
      std::vector<float> lat_sem(static_cast<std::size_t>(Cs) * 8);
      for (int c = 0; c < Cs; ++c) {
        for (int r = 0; r < 8; ++r) {
          lat_sem[static_cast<std::size_t>(c) * 8 + r] =
              ((r == (c % 3)) ? 2.5f : 0.0f) + nd(rng_s) * 0.6f;
        }
      }
      std::vector<float> W_def(8 * 32), W_op(8 * 32);
      for (auto& v : W_def) v = nd(rng_s) * 0.35f;
      for (auto& v : W_op) v = nd(rng_s) * 0.35f;

      auto make_model = [&](const std::string& id, bool is_potemkin) {
        ModelConceptActivations ma;
        ma.model_id = id;
        ma.display_name = id;
        ma.theme_hex = is_potemkin ? "#ef4444" : "#10b981";
        ma.hidden_dim = Hs;
        ma.tap_blocks = {0, 1};
        ma.tap_labels = {"L0", "L1"};
        const std::size_t tch = static_cast<std::size_t>(Ts) * Cs * Hs;
        ma.h_define_layers.assign(tch, 0.0f);
        ma.h_edit_layers.assign(tch, 0.0f);
        ma.h_generate_layers.assign(tch, 0.0f);
        // Deliberately leave ma.h_layers empty to verify build_consensus synthesizes operational h_layers!
        for (int d = 0; d < Ts; ++d) {
          for (int c = 0; c < Cs; ++c) {
            const std::size_t off = (static_cast<std::size_t>(d) * Cs + c) * Hs;
            for (int h = 0; h < 32; ++h) {
              float vd = 0.0f, vo = 0.0f;
              for (int r = 0; r < 8; ++r) {
                const float z = lat_sem[static_cast<std::size_t>(c) * 8 + r];
                vd += z * W_def[static_cast<std::size_t>(r) * 32 + h];
                vo += z * W_op[static_cast<std::size_t>(r) * 32 + h];
              }
              ma.h_define_layers[off + h] = vd + nd(rng_s) * 0.08f;
              ma.h_define_layers[off + 32 + h] = nd(rng_s) * 0.08f;
              if (!is_potemkin) {
                // Coherent model: rotates cleanly into operational OOB subspace [32..63] preserving relational geometry!
                ma.h_edit_layers[off + h] = vd * 0.15f + nd(rng_s) * 0.08f;
                ma.h_edit_layers[off + 32 + h] = vo + nd(rng_s) * 0.08f;
                ma.h_generate_layers[off + h] = vd * 0.15f + nd(rng_s) * 0.08f;
                ma.h_generate_layers[off + 32 + h] = vo + nd(rng_s) * 0.08f;
              } else {
                // Potemkin model: echoes declarative vector + adds unglued noise in edit/generate
                ma.h_edit_layers[off + h] = vd * 0.90f + nd(rng_s) * 0.70f;
                ma.h_edit_layers[off + 32 + h] = nd(rng_s) * 0.70f;
                ma.h_generate_layers[off + h] = vd * 0.90f + nd(rng_s) * 0.70f;
                ma.h_generate_layers[off + 32 + h] = nd(rng_s) * 0.70f;
              }
            }
          }
        }
        return ma;
      };

      std::vector<ModelConceptActivations> sheaf_models = {
          make_model("coherent_a", false),
          make_model("coherent_b", false),
          make_model("potemkin_c", true),
      };
      const auto sb = math.build_consensus("sheaf_test", "Operational Sheaf Test", "op_probe.json",
                                           s_doms, s_concepts, sheaf_models, Ks, 6);
      assert(sb.brane_kind == "operational_sheaf");
      assert(sb.mating_honesty.size() == static_cast<std::size_t>(Cs));
      assert(sb.sheaf_ghost_lon.size() == static_cast<std::size_t>(Cs));
      assert(sb.sheaf_ghost_lat.size() == static_cast<std::size_t>(Cs));
      assert(sb.mean_mating_honesty > 0.0f && sb.mean_mating_honesty < 1.0f);
      // Coherent models must strictly beat the Potemkin model on Mating Honesty & Anti-Echo Lift!
      assert(sb.members[0].mean_mating_honesty > sb.members[2].mean_mating_honesty + 0.12f);
      assert(sb.members[1].mean_mating_honesty > sb.members[2].mean_mating_honesty + 0.12f);
      assert(sb.members[0].mean_anti_echo_lift > sb.members[2].mean_anti_echo_lift + 0.25f);
      assert(sb.members[0].mean_sheaf_gluing > sb.members[2].mean_sheaf_gluing + 0.15f);

      // Verify XBRN v2 & XBRN v1 round-trip serialization of Mating Honesty & Sheaf Ghosts
      const auto v2p = tmp / "sheaf.xbrn2";
      save_xbrn_v2(sb, v2p);
      const auto lv2 = load_xbrn_v2(v2p);
      assert(lv2.brane_kind == "operational_sheaf");
      assert(lv2.mating_honesty.size() == static_cast<std::size_t>(Cs));
      assert(lv2.sheaf_ghost_lon.size() == static_cast<std::size_t>(Cs));
      assert(std::fabs(lv2.mean_mating_honesty - sb.mean_mating_honesty) < 1e-4f);
      assert(std::fabs(lv2.members[0].mean_mating_honesty - sb.members[0].mean_mating_honesty) < 1e-4f);
      for (int c = 0; c < Cs; ++c) {
        assert(std::fabs(lv2.mating_honesty[c] - sb.mating_honesty[c]) < 0.01f);
        assert(std::fabs(lv2.sheaf_ghost_lon[c] - sb.sheaf_ghost_lon[c]) < 1e-3f);
        assert(std::fabs(lv2.sheaf_ghost_lat[c] - sb.sheaf_ghost_lat[c]) < 1e-3f);
      }

      const auto v1 = XenobraneMath::extract_v1_pack(sb, 0);
      assert(v1.brane_kind == "operational_sheaf");
      assert(v1.mating_honesty.size() == static_cast<std::size_t>(Cs));
      const auto v1p = tmp / "coherent_a.bin";
      save_xbrn_v1(v1, v1p);
      const auto lv1 = load_xbrn_v1(v1p);
      assert(lv1.brane_kind == "operational_sheaf");
      assert(lv1.mating_honesty.size() == static_cast<std::size_t>(Cs));
      assert(lv1.sheaf_ghost_lon.size() == static_cast<std::size_t>(Cs));
      assert(std::fabs(lv1.mean_mating_honesty - v1.mean_mating_honesty) < 1e-4f);

      std::filesystem::remove_all(tmp);
      std::cout << "[PASS] operational_sheafbrane_mating_honesty_roundtrip (coherent="
                << sb.members[0].mean_mating_honesty << ", potemkin="
                << sb.members[2].mean_mating_honesty << ", lift="
                << sb.members[0].mean_anti_echo_lift << " vs "
                << sb.members[2].mean_anti_echo_lift << ")\n";
    }
  }

  std::cout << "ALL INTERP & XENOBRANE TESTS PASSED\n";
  return 0;
}
