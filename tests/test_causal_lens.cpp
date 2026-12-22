#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/causal_lens.h"
#include "autobrane/concept_library.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/xenobrane.h"
#include "serve/causal_lens_service.h"
#include "serve/concept_library_service.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace autobrane;

namespace {

// Self-contained deterministic 4-layer causal mock backend with exact RMSNorm + lm_head and
// true cross-position information routing (pos 1 -> pos 2 -> pos 3) so Swap, Logit Race,
// Thought Chain, and Space ξ Elevation are all tested with exact analytical ground truth.
class MockCausalBackend : public ModelBackend {
 public:
  static constexpr int kL = 4;
  static constexpr int kH = 32;
  static constexpr int kV = 12;

  explicit MockCausalBackend(std::string id) : id_(std::move(id)) {
    vocab_ = {"<bos>", "The", "boot", "dragon", "is", "the", "Italy", "China", "euro", "yuan", "coin", "gold"};
    // Unembedding matrix W_lm [V, H] (unit rows along distinct orthogonal coordinates)
    w_lm_.assign(kV * kH, 0.0f);
    for (int v = 0; v < kV; ++v) {
      w_lm_[static_cast<std::size_t>(v) * kH + v] = 4.0f;
    }
    // Give "euro" (8) a 70% brane component (dim 0) + 30% OOB component (dim 20)
    // and "yuan" (9) a -70% brane component (dim 0) - 30% OOB component (dim 20) so
    // Swap full / brane_only / oob_only cleanly separate!
    w_lm_[8 * kH + 0] = 3.5f;
    w_lm_[8 * kH + 20] = 1.5f;
    w_lm_[9 * kH + 0] = -3.5f;
    w_lm_[9 * kH + 20] = -1.5f;
  }

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = id_;
    mi.family = "mock_causal";
    mi.display_name = "MockCausal";
    mi.model_id = id_;
    mi.num_layers = kL;
    mi.hidden_dim = kH;
    mi.vocab_size = kV;
    mi.max_ctx = 256;
    mi.default_tap_layers = {1, 3};
    mi.tap_labels = {"L1", "L3"};
    return mi;
  }
  BudgetReport plan_budget(const ProfileConfig&, const HardwareInventory&) const override { return {}; }
  void load(const ProfileConfig&, const HardwareInventory&, ProgressCb = nullptr) override { loaded_ = true; }
  void unload() override { loaded_ = false; }
  bool is_loaded() const override { return loaded_; }
  TelemetrySnapshot telemetry() const override {
    TelemetrySnapshot t;
    t.loaded = loaded_;
    return t;
  }
  GenerateStats generate(const Prompt&, const GenerateParams&, const TokenCallback&,
                         std::atomic<bool>&) override {
    return {};
  }
  DecisionResult eval_decisions(const DecisionRequest&) override { return {}; }
  double eval_nll(std::span<const int32_t>) override { return 0.5; }
  SelfIEResult decode_peak(const SelfIEReq&) override { return {}; }
  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override { locks_ = locks; }
  BranchSteerResult branch_steer(const BranchSteerReq&) override { return {}; }
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}
  LogitLensResult run_logit_lens(const LogitLensReq&) override { return {}; }
  JacobianLensResult run_jacobian_lens(const JacobianLensReq&) override { return {}; }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::vector<int32_t> ids;
    std::istringstream iss(text);
    std::string w;
    while (iss >> w) {
      int32_t found = 1;
      for (int v = 0; v < kV; ++v) {
        if (vocab_[static_cast<std::size_t>(v)] == w) {
          found = v;
          break;
        }
      }
      ids.push_back(found);
    }
    if (ids.empty()) ids.push_back(1);
    return ids;
  }

  std::string decode_token_text(int32_t token_id) const override {
    if (token_id >= 0 && token_id < kV) return vocab_[static_cast<std::size_t>(token_id)];
    return "?";
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::vector<float> out(static_cast<std::size_t>(count) * kV, 0.0f);
    for (int i = 0; i < count; ++i) {
      const float* h = vecs_f32.data() + static_cast<std::size_t>(i) * kH;
      double sq = 0.0;
      for (int d = 0; d < kH; ++d) sq += static_cast<double>(h[d]) * h[d];
      const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / kH + 1e-6));
      for (int v = 0; v < kV; ++v) {
        double acc = 0.0;
        for (int d = 0; d < kH; ++d) {
          acc += static_cast<double>(h[d] * inv_rms) * w_lm_[static_cast<std::size_t>(v) * kH + d];
        }
        out[static_cast<std::size_t>(i) * kV + v] = static_cast<float>(acc);
      }
    }
    return out;
  }

  // Deterministic 4-layer causal forward pass:
  //   Layer 0: token embedding (+ dims 0, 6, 20 for "boot", -dims 0, 7, 20 for "dragon")
  //   Layer 1: amplifies entity concept at pos 1 ("Italy" on dim 6, brane dim 0, OOB dim 20)
  //   Layer 2: causal attention copies pos 1's (dim 0, dim 6, dim 20) into pos >= 2!
  //   Layer 3: maps dims (0, 6, 20) at last pos into "euro" (8) vs "yuan" (9) readout!
  void run_forward_all(const std::vector<int32_t>& ids, const PatchedForwardReq* patch,
                       std::vector<std::vector<float>>& layers_out) const {
    const int T = static_cast<int>(ids.size());
    std::vector<float> X(static_cast<std::size_t>(T) * kH, 0.0f);
    layers_out.assign(kL, std::vector<float>(static_cast<std::size_t>(T) * kH, 0.0f));

    // Initial token embeddings
    for (int t = 0; t < T; ++t) {
      float* x = X.data() + static_cast<std::size_t>(t) * kH;
      const int32_t tid = ids[static_cast<std::size_t>(t)];
      x[tid % kH] += 0.6f;
      x[15] += 0.25f;  // Shared constant baseline norm
      if (tid == 2) {  // "boot"
        x[0] += 1.0f;   // Brane concept dim
        x[6] += 1.4f;   // "Italy" verbal dim
        x[20] += 1.0f;  // OOB dim
      } else if (tid == 3) {  // "dragon"
        x[0] -= 1.0f;
        x[7] += 1.4f;   // "China" verbal dim
        x[20] -= 1.0f;
      }
    }

    auto apply_patch_if = [&](int l) {
      if (!patch || patch->patch_layer < 0 || patch->delta_vec.size() != kH || patch->scale == 0.0f) return;
      const int le = (patch->patch_layer_end >= patch->patch_layer) ? patch->patch_layer_end : patch->patch_layer;
      if (l < patch->patch_layer || l > le) return;
      const int slot = std::clamp(patch->patch_pos, 0, T - 1);
      float* x = X.data() + static_cast<std::size_t>(slot) * kH;
      if (patch->directional_ablate) {
        double dot = 0.0;
        for (int d = 0; d < kH; ++d) dot += static_cast<double>(x[d]) * patch->delta_vec[d];
        if (dot > 0.0) {
          for (int d = 0; d < kH; ++d) x[d] -= static_cast<float>(patch->scale * dot) * patch->delta_vec[d];
        }
      } else {
        for (int d = 0; d < kH; ++d) x[d] += patch->scale * patch->delta_vec[d];
      }
    };

    for (int l = 0; l < kL; ++l) {
      std::vector<float> nextX = X;
      if (l == 1) {
        for (int t = 0; t < T; ++t) {
          float* x = nextX.data() + static_cast<std::size_t>(t) * kH;
          if (x[6] > 0.2f) {
            x[6] += 0.8f * x[6];
            x[0] += 0.4f * x[6];
          }
        }
      } else if (l == 2) {
        // Causal attention: later tokens read from earlier tokens (strictly s < t)!
        for (int t = 1; t < T; ++t) {
          float* dst = nextX.data() + static_cast<std::size_t>(t) * kH;
          for (int s = 0; s < t; ++s) {
            const float* src = X.data() + static_cast<std::size_t>(s) * kH;
            dst[0] += 0.65f * src[0];
            dst[6] += 0.70f * src[6];
            dst[7] += 0.70f * src[7];
            dst[20] += 0.65f * src[20];
          }
        }
      } else if (l == 3) {
        // Final readout mapping from carried dims into euro(8) / yuan(9) / coin(10)
        for (int t = 0; t < T; ++t) {
          float* dst = nextX.data() + static_cast<std::size_t>(t) * kH;
          dst[8] += 0.35f * dst[6];
          dst[9] += 0.35f * dst[7];
          dst[10] += 0.20f;
        }
      }
      X = std::move(nextX);
      apply_patch_if(l);
      layers_out[static_cast<std::size_t>(l)] = X;
    }
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    ResidualBatch rb;
    std::vector<int> layers = req.layers;
    if (layers.empty()) layers = {1, 3};
    rb.num_layers = static_cast<int>(layers.size());
    rb.hidden_dim = kH;
    rb.layer_indices = layers;
    for (int l : layers) rb.layer_labels.push_back("L" + std::to_string(l));

    for (const auto& p : req.prompts) {
      const auto ids = encode_plain_text(p);
      std::vector<std::vector<float>> all_l;
      run_forward_all(ids, nullptr, all_l);
      const int T = static_cast<int>(ids.size());
      rb.item_token_counts.push_back(T);
      for (int t = 0; t < T; ++t) {
        rb.token_ids.push_back(ids[static_cast<std::size_t>(t)]);
        rb.token_texts.push_back(decode_token_text(ids[static_cast<std::size_t>(t)]));
        for (int l : layers) {
          const int cl = std::clamp(l, 0, kL - 1);
          const float* src = all_l[static_cast<std::size_t>(cl)].data() + static_cast<std::size_t>(t) * kH;
          rb.data.insert(rb.data.end(), src, src + kH);
        }
        rb.num_items++;
      }
    }
    return rb;
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;
    std::vector<std::vector<float>> all_l;
    run_forward_all(req.token_ids, &req, all_l);
    const int T = static_cast<int>(req.token_ids.size());
    out.supported = true;
    out.used_multi_layer_stream = (req.patch_layer >= 0 && req.patch_layer_end > req.patch_layer);
    out.hidden_dim = kH;
    out.vocab_size = kV;
    out.num_tokens = T;
    out.captured_layers = req.capture_layers;
    for (int l : req.capture_layers) {
      const int cl = std::clamp(l, 0, kL - 1);
      const auto& mat = all_l[static_cast<std::size_t>(cl)];
      out.captured_residuals.insert(out.captured_residuals.end(), mat.begin(), mat.end());
    }
    if (req.return_logits) {
      const int lpos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);
      const float* h = all_l[kL - 1].data() + static_cast<std::size_t>(lpos) * kH;
      out.logits = project_residuals_to_logits(std::span<const float>(h, kH), 1);
    }
    return out;
  }

  std::vector<SculptLockSpec> locks_;

 private:
  std::string id_;
  bool loaded_ = false;
  std::vector<std::string> vocab_;
  std::vector<float> w_lm_;
};

// Writes a synthetic XBRN v2 bundle spanning ONLY dims [0..7] (so dim 20 is strictly Out-of-Brane!).
void write_test_brane(const std::filesystem::path& path, const std::string& model_id) {
  constexpr int H = MockCausalBackend::kH;
  constexpr int K = 8;
  constexpr int C = 8;
  XbrnV2Bundle b;
  b.version = 2;
  b.bundle_id = "test_causal_brane";
  b.name = "test_causal_brane";
  b.concept_count = C;
  b.k_dim = K;
  b.domains = {DomainMeta{"Geo", "#38bdf8", 0.0f, 0.0f}};
  const std::vector<std::string> names = {"Italy", "China", "Euro", "Yuan", "Coin", "Gold", "Shape", "State"};
  b.concepts.resize(C);
  b.lon.resize(C);
  b.lat.resize(C);
  b.canopy_h.assign(C, 0.5f);
  b.layout_fidelity.assign(C, 0.9f);
  b.layout_fidelity_wide.assign(C, 0.95f);
  b.u_xeno.assign(C * K, 0.0f);
  for (int c = 0; c < C; ++c) {
    b.concepts[c].id = c;
    b.concepts[c].name = names[static_cast<std::size_t>(c)];
    b.concepts[c].full_name = b.concepts[c].name;
    b.lon[c] = -0.8f + 0.22f * static_cast<float>(c);
    b.lat[c] = -0.4f + 0.11f * static_cast<float>(c);
    b.u_xeno[static_cast<std::size_t>(c) * K + c] = 1.0f;
  }
  XenobraneMemberModel mm;
  mm.model_id = model_id;
  mm.display_name = "MockCausal";
  mm.hidden_dim = H;
  mm.num_taps = 2;
  mm.optimal_tap_index = 0;
  mm.tap_blocks = {1, 3};
  mm.tap_labels = {"L1", "L3"};
  mm.probe_cos = {0.95f, 0.92f};
  mm.mu_x.assign(mm.num_taps * H, 0.0f);
  mm.mu_t.assign(mm.num_taps * K, 0.0f);
  mm.w_pk.assign(mm.num_taps * H * K, 0.0f);
  mm.w_pk_pinv.assign(mm.num_taps * K * H, 0.0f);
  mm.u_aligned = b.u_xeno;
  // Exact orthonormal projection onto standard basis dims [0..7] -> dim 20 is 100% orthogonal (OOB)!
  for (int tap = 0; tap < mm.num_taps; ++tap) {
    for (int k = 0; k < K; ++k) {
      mm.w_pk[(static_cast<std::size_t>(tap) * H + k) * K + k] = 1.0f;
      mm.w_pk_pinv[(static_cast<std::size_t>(tap) * K + k) * H + k] = 1.0f;
    }
  }
  b.members.push_back(std::move(mm));
  b.mnn25_matrix = {1.0f};
  b.cka_matrix = {1.0f};
  std::filesystem::create_directories(path.parent_path());
  save_xbrn_v2(b, path);
}

}  // namespace

int main() {
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_causal_lens";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp / "xenobrane", ec);

  AutobraneConfig cfg;
  cfg.data_dir = tmp;
  cfg.xenobrane_dir = tmp / "xenobrane";
  ProfileConfig mc;
  mc.id = "mock_causal";
  mc.family = "mock_causal";
  mc.display_name = "MockCausal";
  cfg.models.push_back(mc);

  write_test_brane(cfg.xenobrane_dir / "test_causal_brane.xbrn2", "mock_causal");

  HardwareInventory hw;
  VRAMCoordinator coord(cfg, hw);
  coord.register_backend("mock_causal", std::make_unique<MockCausalBackend>("mock_causal"));
  XenobraneService xeno(coord, cfg.xenobrane_dir, tmp / "probes");
  ConceptLibraryService concepts(coord, xeno, cfg.data_dir);
  CausalLensService causal(coord, xeno, concepts);

  // ── Test 1: Swap / Interchange Patching (Full vs. 256D Brane-Only vs. OOB-Only!) ───────────────
  {
    SwapPatchReq req;
    req.model_id = "mock_causal";
    req.donor_prompt = "The boot is the";
    req.receiver_prompt = "The dragon is the";
    req.direction = "donor_to_receiver";
    req.subspace_mode = "full";
    req.layer_stride = 1;

    const SwapPatchResult r_full = causal.run_swap(req);
    assert(r_full.ok);
    assert(r_full.aligned_exact);
    assert(r_full.has_brane && r_full.brane_k_dim == 8);
    assert(r_full.first_diff_pos == 1);
    assert(r_full.target_a_text == "euro");
    assert(r_full.target_b_text == "yuan");
    // Final output cell (L3, last pos) MUST recover ~1.000!
    assert(std::abs(r_full.final_cell_recovery - 1.0f) < 0.05f);

    req.subspace_mode = "brane_only";
    const SwapPatchResult r_brane = causal.run_swap(req);
    assert(r_brane.ok);

    req.subspace_mode = "oob_only";
    const SwapPatchResult r_oob = causal.run_swap(req);
    assert(r_oob.ok);

    auto find_rec = [](const SwapPatchResult& r, int layer, int pos) -> float {
      for (const auto& c : r.cells) {
        if (c.layer == layer && c.pos == pos) return c.recovery;
      }
      return -999.0f;
    };
    const float rec_full = find_rec(r_full, 1, 1);
    const float rec_brane = find_rec(r_brane, 1, 1);
    const float rec_oob = find_rec(r_oob, 1, 1);
    assert(rec_full > 0.85f);
    assert(rec_brane > 0.45f && rec_brane < rec_full);
    assert(rec_oob > 0.10f && rec_oob < rec_brane);

    // Inspect cell + arm causal diff directly as an Autobrane Sculpt Pin!
    SwapCellInspectReq ireq;
    ireq.model_id = "mock_causal";
    ireq.donor_prompt = req.donor_prompt;
    ireq.receiver_prompt = req.receiver_prompt;
    ireq.layer = 1;
    ireq.pos = 1;
    ireq.arm_sculpt_pin = true;
    ireq.pin_strength = 1.2f;
    const SwapCellInspectResult insp = causal.inspect_swap_cell(ireq);
    assert(insp.ok);
    assert(insp.pin_armed);
    assert(!insp.top_risen_concepts.empty());
    assert(!coord.armed_sculpt_locks("mock_causal").empty());
    coord.set_armed_sculpt_locks("mock_causal", {}, true);

    std::cout << "[PASS] Test 1: Swap full (" << rec_full << "), brane_only (" << rec_brane
              << "), oob_only (" << rec_oob << "), final_rec=" << r_full.final_cell_recovery
              << ", sculpt pin armed\n";
  }

  // ── Test 2: Logit Race (Exact Telescoping Linear Attribution + Brane/OOB Split) ────────────────
  {
    LogitRaceReq rr;
    rr.model_id = "mock_causal";
    rr.prompt = "The boot is the";
    rr.token_pos = -1;
    const LogitRaceResult race = causal.run_logit_race(rr);
    assert(race.ok);
    assert(race.steps.size() == MockCausalBackend::kL);
    assert(race.has_brane);
    assert(race.exactness_error < 1e-3f);
    for (const auto& st : race.steps) {
      assert(std::abs((st.brane_margin_r1 + st.oob_margin_r1) - st.delta_margin_r1) < 1e-3f);
      assert(std::abs((st.brane_margin_r2 + st.oob_margin_r2) - st.delta_margin_r2) < 1e-3f);
    }
    const auto j = CausalLensService::logit_race_to_json(race);
    assert(j["ok"] == true && j["steps"].size() == MockCausalBackend::kL);
    std::cout << "[PASS] Test 2: Logit Race exactness_error=" << race.exactness_error
              << " winner=" << race.candidate_texts[0] << " vs " << race.candidate_texts[1] << "\n";
  }

  // ── Test 3: Thought Chain (Causal Graph + Geometry Subtraction + Control + Brane Coords) ───────
  {
    ThoughtChainReq tc;
    tc.model_id = "mock_causal";
    tc.prompt = "The boot is the";
    tc.max_thoughts = 6;
    const ThoughtChainResult chain = causal.run_thought_chain(tc);
    assert(chain.ok);
    assert(chain.has_brane);
    assert(chain.nodes.size() >= 2);
    assert(chain.nodes.back().id == "out");
    for (const auto& nd : chain.nodes) {
      assert(nd.has_brane_pos);
      assert(nd.pre_pos_max_drift < 1e-4f);  // Strict causal masking check!
    }
    bool found_causal_edge = false;
    for (const auto& e : chain.edges) {
      if (e.clears_control && e.causal_effect > 0.08f) found_causal_edge = true;
    }
    assert(found_causal_edge);
    const auto j = CausalLensService::thought_chain_to_json(chain);
    assert(j["ok"] == true && !j["edges"].empty());
    std::cout << "[PASS] Test 3: Thought Chain (" << chain.nodes.size() << " nodes, "
              << chain.edges.size() << " edges, mode=" << chain.knockout_mode << ")\n";
  }

  // ── Test 4: Space View C ξ Atom Elevation ──────────────────────────────────────────────────────
  {
    const SpaceAtomsResult sa = causal.compute_space_atoms("mock_causal", 32);
    assert(sa.ok);
    const auto j = CausalLensService::space_atoms_to_json(sa);
    assert(j["ok"] == true);
    std::cout << "[PASS] Test 4: Space ξ Atom elevation endpoint\n";
  }

  std::filesystem::remove_all(tmp, ec);
  std::cout << "ALL test_causal_lens TESTS PASSED\n";
  return 0;
}
