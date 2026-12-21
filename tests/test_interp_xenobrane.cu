#undef NDEBUG
#include "autobrane/hardware.h"
#include "interp/jacobian_math.h"
#include "interp/xenobrane_engine.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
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
    const std::filesystem::path fhk10 = "/home/m/Code/Xenobrane/data/probes/full_human_knowledge_10000.json";
    if (std::filesystem::exists(fhk10)) {
      std::vector<DomainMeta> fd;
      std::vector<ConceptMeta> fc;
      load_probe_bank_json(fhk10, 0, fd, fc);
      assert(fc.size() == 10000 && fd.size() == 20);
      assert(!fd[0].name.empty() && fd[0].name.rfind("Domain ", 0) != 0);
      std::cout << "[PASS] load_fhk_10000_json (concepts=" << fc.size()
                << ", domains=" << fd.size() << ", d0=" << fd[0].name << ")\n";
    }
  }

  std::cout << "ALL INTERP & XENOBRANE TESTS PASSED\n";
  return 0;
}
