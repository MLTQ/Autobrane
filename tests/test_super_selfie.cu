#include "interp/super_selfie.h"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace autobrane;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

class MockSuperSelfIEBackend : public ModelBackend {
 public:
  MockSuperSelfIEBackend(int H, int V) : H_(H), V_(V) {
    vocab_.resize(static_cast<std::size_t>(V));
    for (int v = 0; v < V; ++v) {
      vocab_[static_cast<std::size_t>(v)] = "tok_" + std::to_string(v);
    }
    vocab_[0] = "<|im_end|>";
    vocab_[1] = " the";
    vocab_[2] = " Gravity";
    vocab_[3] = "gravity";
    vocab_[4] = " Orbit";
    vocab_[5] = " Quantum";
    vocab_[6] = " Wave";
    vocab_[7] = " Entropy";
    vocab_[8] = ",,,";
    vocab_[9] = " Photosynthesis";
  }

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = "mock_super_selfie";
    mi.family = "mock";
    mi.display_name = "Mock";
    mi.hidden_dim = H_;
    mi.vocab_size = V_;
    mi.num_layers = 12;
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig&, const HardwareInventory&) const override { return {}; }
  void load(const ProfileConfig&, const HardwareInventory&, ProgressCb) override {}
  void unload() override {}
  bool is_loaded() const override { return true; }
  TelemetrySnapshot telemetry() const override { return {}; }
  GenerateStats generate(const Prompt&, const GenerateParams&, const TokenCallback&,
                         std::atomic<bool>&) override { return {}; }
  DecisionResult eval_decisions(const DecisionRequest&) override { return {}; }
  double eval_nll(std::span<const int32_t>) override { return 0.0; }
  ResidualBatch extract_residuals(const ResidualExtractReq&) override { return {}; }
  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_sculpt_locks(const std::vector<SculptLockSpec>&) override {}
  BranchSteerResult branch_steer(const BranchSteerReq&) override { return {}; }
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}
  LogitLensResult run_logit_lens(const LogitLensReq&) override { return {}; }
  JacobianLensResult run_jacobian_lens(const JacobianLensReq&) override { return {}; }

  std::string decode_token_text(int32_t token_id) const override {
    if (token_id < 0 || token_id >= V_) return {};
    return vocab_[static_cast<std::size_t>(token_id)];
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    ++gemm_calls;
    last_gemm_batch = count;
    std::vector<float> out(static_cast<std::size_t>(count) * static_cast<std::size_t>(V_), 0.0f);
    for (int m = 0; m < count; ++m) {
      const float* h = vecs_f32.data() + static_cast<std::size_t>(m) * H_;
      float* row = out.data() + static_cast<std::size_t>(m) * V_;
      // Inject strong shared hub bias on token 1 (" the") & special token 0
      row[0] = 9.0f;
      row[1] = 10.0f;
      row[8] = 8.5f;
      // Distinct semantic directions mapped to distinct concept tokens
      row[2] = 6.0f * h[0];  // " Gravity"
      row[3] = 5.8f * h[0];  // "gravity" (variant to merge!)
      row[4] = 5.4f * h[0];  // " Orbit" (secondary facet!)
      row[5] = 6.5f * h[1];  // " Quantum"
      row[6] = 5.9f * h[1];  // " Wave"
      row[7] = 6.8f * h[2];  // " Entropy"
      row[9] = 6.7f * h[3];  // " Photosynthesis"
    }
    return out;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    ++patchscope_calls;
    SelfIEResult r;
    r.latency_ms = 2.5;
    if (req.residual.size() >= 4) {
      int arg = 0;
      for (int i = 1; i < 4; ++i) {
        if (req.residual[static_cast<std::size_t>(i)] > req.residual[static_cast<std::size_t>(arg)]) {
          arg = i;
        }
      }
      static const char* kPhrases[] = {
          "Gravitational attraction", "Quantum wave superposition",
          "Thermodynamic entropy", "Plant photosynthesis"};
      r.verbalization = kPhrases[arg];
    }
    return r;
  }

  int H_ = 0;
  int V_ = 0;
  int gemm_calls = 0;
  int last_gemm_batch = 0;
  int patchscope_calls = 0;
  std::vector<std::string> vocab_;
};

void test_lift_cpu_vs_gpu() {
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int N = 48, K = 128, H = 512;
  std::vector<float> z(N * K), mu_t(K), pinv(K * H), mu_x(H), ctx(H);
  for (float& v : z) v = nd(rng);
  for (float& v : mu_t) v = 0.1f * nd(rng);
  for (float& v : pinv) v = 0.05f * nd(rng);
  for (float& v : mu_x) v = 0.1f * nd(rng);
  for (float& v : ctx) v = nd(rng);

  const auto cpu = SuperSelfIEEngine::lift_brane_coords_simd(
      z.data(), N, K, H, mu_t.data(), pinv.data(), mu_x.data(), ctx.data(), 0.15f, -1);
  const auto gpu = SuperSelfIEEngine::lift_brane_coords_simd(
      z.data(), N, K, H, mu_t.data(), pinv.data(), mu_x.data(), ctx.data(), 0.15f, 0);
  require(cpu.size() == static_cast<std::size_t>(N * H), "lift cpu size");
  require(gpu.size() == cpu.size(), "lift gpu size");

  float max_diff = 0.0f;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(cpu[i] - gpu[i]));
  }
  require(max_diff < 1e-4f, "lift CPU vs GPU max_diff = " + std::to_string(max_diff));

  for (int i = 0; i < N; ++i) {
    double sq = 0.0;
    for (int d = 0; d < H; ++d) sq += double(gpu[i * H + d]) * double(gpu[i * H + d]);
    require(std::abs(std::sqrt(sq) - 1.0) < 1e-4, "lift output must be unit normalized");
  }
  std::cout << "[PASS] lift_brane_coords_simd CPU/GPU parity (max_diff=" << max_diff << ")\n";
}

void test_contrastive_topk_cpu_vs_gpu() {
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int M = 24, V = 16384;
  std::vector<float> logits(static_cast<std::size_t>(M) * V);
  for (int m = 0; m < M; ++m) {
    float* row = logits.data() + static_cast<std::size_t>(m) * V;
    for (int v = 0; v < V; ++v) row[v] = nd(rng);
    // Shared hub token at v=7 across all rows
    row[7] = 12.0f;
    // Distinct per-row semantic peak
    row[100 + m * 13] = 9.5f;
    row[200 + m * 13] = 8.2f;
  }

  const auto cpu = SuperSelfIEEngine::extract_contrastive_topk(logits.data(), M, V, 0.85f, 16, -1);
  const auto gpu = SuperSelfIEEngine::extract_contrastive_topk(logits.data(), M, V, 0.85f, 16, 0);
  require(cpu.size() == static_cast<std::size_t>(M) && gpu.size() == static_cast<std::size_t>(M),
          "contrastive row count");

  for (int m = 0; m < M; ++m) {
    // Contrastive hub-stripping must suppress shared hub token v=7 and surface row peak 100+m*13!
    require(gpu[m].token_ids[0] == 100 + m * 13, "hub stripped & row peak #1 surfaced");
    require(gpu[m].token_ids[1] == 200 + m * 13, "row peak #2 surfaced");
    require(cpu[m].token_ids == gpu[m].token_ids, "GPU vs CPU exact top-K token IDs match");
    require(std::abs(cpu[m].entropy - gpu[m].entropy) < 1e-3f, "GPU vs CPU entropy match");
    require(std::abs(cpu[m].probs[0] - gpu[m].probs[0]) < 1e-4f, "GPU vs CPU top-1 prob match");
  }
  std::cout << "[PASS] extract_contrastive_topk GPU/CPU parity & hub-stripping (M=" << M
            << ", V=" << V << ")\n";
}

void test_end_to_end_super_selfie() {
  const int H = 32, V = 4096;
  MockSuperSelfIEBackend backend(H, V);

  // 8 brane positions: 3 near-duplicates of Gravity, 2 of Quantum, 2 of Entropy, 1 of Photosynthesis
  const int N = 8;
  std::vector<float> res(static_cast<std::size_t>(N * H), 0.0f);
  auto set_pos = [&](int idx, int dim, float noise) {
    res[idx * H + dim] = 1.0f;
    res[idx * H + ((dim + 5) % H)] = noise;
  };
  set_pos(0, 0, 0.00f);
  set_pos(1, 0, 0.05f);  // dedups with 0
  set_pos(2, 0, 0.08f);  // dedups with 0
  set_pos(3, 1, 0.00f);
  set_pos(4, 1, 0.04f);  // dedups with 3
  set_pos(5, 2, 0.00f);
  set_pos(6, 2, 0.06f);  // dedups with 5
  set_pos(7, 3, 0.00f);

  // 1. Pure SIMD mode
  SuperSelfIEReq req;
  req.residuals = res;
  req.count = N;
  req.hidden_dim = H;
  req.mode = SuperSelfIEMode::SimdVocab;
  req.contrastive_alpha = 0.85f;
  req.dedup_cos_thresh = 0.95f;

  const auto r_simd = SuperSelfIEEngine::run(backend, req, 0);
  require(backend.gemm_calls == 1, "SIMD mode must perform exactly 1 batched GEMM");
  require(backend.last_gemm_batch == 4, "8 positions must deduplicate into 4 unique basins");
  require(backend.patchscope_calls == 0, "SIMD mode makes 0 patchscope calls");
  require(r_simd.unique_basins == 4, "unique_basins == 4");
  require(r_simd.positions.size() == 8, "returns all 8 positions");
  // Check Gravity variant merging (" Gravity" + "gravity") and secondary facet (" Orbit")
  require(r_simd.positions[0].simd_label.find("Gravity") != std::string::npos,
          "pos 0 must decode Gravity, got: " + r_simd.positions[0].simd_label);
  require(r_simd.positions[0].basin_id == r_simd.positions[1].basin_id, "pos 0 & 1 share basin");
  require(r_simd.positions[3].simd_label.find("Quantum") != std::string::npos,
          "pos 3 must decode Quantum, got: " + r_simd.positions[3].simd_label);
  require(r_simd.positions[5].simd_label.find("Entropy") != std::string::npos,
          "pos 5 must decode Entropy, got: " + r_simd.positions[5].simd_label);
  require(r_simd.positions[7].simd_label.find("Photosynthesis") != std::string::npos,
          "pos 7 must decode Photosynthesis, got: " + r_simd.positions[7].simd_label);

  // 2. Hybrid mode with patchscope_limit = 2
  req.mode = SuperSelfIEMode::Hybrid;
  req.patchscope_limit = 2;
  const auto r_hyb = SuperSelfIEEngine::run(backend, req, 0);
  require(backend.gemm_calls == 2, "Hybrid mode runs 1 batched GEMM");
  require(backend.patchscope_calls == 2, "Hybrid mode respects patchscope_limit=2");
  require(r_hyb.patchscope_decoded == 2, "patchscope_decoded == 2");

  std::cout << "[PASS] SuperSelfIEEngine::run end-to-end SIMD & Hybrid ("
            << r_simd.total_ms << " ms, " << r_simd.positions_per_sec << " pos/s)\n";
}

}  // namespace

int main() {
  test_lift_cpu_vs_gpu();
  test_contrastive_topk_cpu_vs_gpu();
  test_end_to_end_super_selfie();
  std::cout << "ALL SUPER-SELFIE TESTS PASSED!\n";
  return 0;
}
