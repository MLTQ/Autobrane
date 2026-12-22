#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/concept_library.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/loom.h"
#include "autobrane/xenobrane.h"
#include "serve/concept_library_service.h"
#include "serve/live_hub.h"
#include "serve/loom_service.h"
#include "serve/vram_coordinator.h"
#include "serve/xenobrane_service.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <set>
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

std::vector<std::string> split_words(const std::string& text) {
  std::vector<std::string> words;
  std::istringstream iss(text);
  std::string w;
  while (iss >> w) words.push_back(w);
  return words;
}

// Writes a synthetic XBRN v2 bundle whose member W_PK maps planted directions directly to
// consensus concepts so Autobrane out-of-brane ratio, inhibited delta, and W_PK^+ lifting are exact.
void write_synthetic_brane_bundle(const std::filesystem::path& out_path,
                                  const std::string& bundle_id, const std::string& model_id,
                                  int H, int K, int concept_count,
                                  const std::vector<std::vector<float>>& basis_dirs) {
  assert(static_cast<int>(basis_dirs.size()) >= K);
  XbrnV2Bundle b;
  b.version = 2;
  b.bundle_id = bundle_id;
  b.name = bundle_id;
  b.probe_bank_name = "synthetic_loom_probes";
  b.concept_count = static_cast<uint32_t>(concept_count);
  b.k_dim = static_cast<uint32_t>(K);
  b.domains = {DomainMeta{"History", "#38bdf8", 0.0f, 0.0f}};

  const std::vector<std::string> names = {
      "Monarchy", "Republic", "Geography", "Diplomacy", "Economics", "Philosophy",
  };
  b.concepts.resize(static_cast<std::size_t>(concept_count));
  b.lon.assign(static_cast<std::size_t>(concept_count), 0.0f);
  b.lat.assign(static_cast<std::size_t>(concept_count), 0.0f);
  b.canopy_h.assign(static_cast<std::size_t>(concept_count), 0.5f);
  b.layout_fidelity.assign(static_cast<std::size_t>(concept_count), 0.9f);
  b.layout_fidelity_wide.assign(static_cast<std::size_t>(concept_count), 0.95f);
  b.u_xeno.assign(static_cast<std::size_t>(concept_count) * K, 0.0f);

  for (int c = 0; c < concept_count; ++c) {
    b.concepts[static_cast<std::size_t>(c)].id = c;
    b.concepts[static_cast<std::size_t>(c)].name =
        (c < static_cast<int>(names.size())) ? names[static_cast<std::size_t>(c)]
                                             : ("Concept_" + std::to_string(c));
    b.concepts[static_cast<std::size_t>(c)].full_name =
        b.concepts[static_cast<std::size_t>(c)].name;
    b.concepts[static_cast<std::size_t>(c)].prompt =
        "Explain " + b.concepts[static_cast<std::size_t>(c)].name;
    b.u_xeno[static_cast<std::size_t>(c) * K + (c % K)] = 1.0f;
  }

  XenobraneMemberModel mm;
  mm.model_id = model_id;
  mm.display_name = "MockLoom";
  mm.theme_hex = "#A855F7";
  mm.hidden_dim = H;
  mm.num_taps = 2;
  mm.optimal_tap_index = 0;
  mm.tap_blocks = {5, 11};
  mm.tap_labels = {"L5", "L11"};
  mm.probe_cos = {0.95f, 0.90f};
  mm.mu_x.assign(static_cast<std::size_t>(mm.num_taps) * H, 0.0f);
  mm.mu_t.assign(static_cast<std::size_t>(mm.num_taps) * K, 0.0f);
  mm.w_pk.assign(static_cast<std::size_t>(mm.num_taps) * H * K, 0.0f);
  mm.w_pk_pinv.assign(static_cast<std::size_t>(mm.num_taps) * K * H, 0.0f);
  mm.u_aligned = b.u_xeno;

  // Orthonormal projection columns: column k of W_PK is basis_dirs[k], and row k of W_PK^+ is basis_dirs[k].
  for (int tap = 0; tap < mm.num_taps; ++tap) {
    for (int k = 0; k < K; ++k) {
      for (int h = 0; h < H; ++h) {
        const float val = basis_dirs[static_cast<std::size_t>(k)][static_cast<std::size_t>(h)];
        mm.w_pk[(static_cast<std::size_t>(tap) * H + h) * K + k] = val;
        mm.w_pk_pinv[(static_cast<std::size_t>(tap) * K + k) * H + h] = val;
      }
    }
  }

  b.members.push_back(std::move(mm));
  b.mnn25_matrix = {1.0f};
  b.cka_matrix = {1.0f};

  std::filesystem::create_directories(out_path.parent_path());
  save_xbrn_v2(b, out_path);
}

// ── Self-Contained MockLoomBackend ────────────────────────────────────────────────────────────────

class MockLoomBackend : public ModelBackend {
 public:
  MockLoomBackend(std::string id, int H, int sink_dim, std::vector<float> verbal_dir,
                  std::vector<float> xeno_dir, std::vector<float> brane_mid_dir,
                  std::vector<float> brane_final_dir, std::vector<float> rescue_dir)
      : id_(std::move(id)),
        H_(H),
        sink_dim_(sink_dim),
        verbal_dir_(std::move(verbal_dir)),
        xeno_dir_(std::move(xeno_dir)),
        brane_mid_dir_(std::move(brane_mid_dir)),
        brane_final_dir_(std::move(brane_final_dir)),
        rescue_dir_(std::move(rescue_dir)) {}

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = id_;
    mi.family = "mock_loom";
    mi.display_name = "MockLoom";
    mi.model_id = id_;
    mi.num_layers = 12;
    mi.hidden_dim = H_;
    mi.vocab_size = 500;
    mi.default_tap_layers = {2, 5, 8, 11};
    mi.tap_labels = {"L2", "L5", "L8", "L11"};
    mi.caps = kCapText | kCapSteering | kCapAblation | kCapLogitLens | kCapJacobianLens |
              (enable_rs_pack ? static_cast<uint64_t>(kCapRSLensPack) : 0ULL);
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
    const auto words = split_words(text);
    std::vector<int32_t> ids;
    ids.reserve(words.size());
    for (const auto& w : words) {
      int32_t h = 50;
      for (unsigned char c : w) h = (h * 31 + c) % 400 + 50;
      ids.push_back(h);
    }
    if (ids.empty()) ids.push_back(50);
    return ids;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens, std::atomic<bool>&) override {
    last_generate_prompt = prompt.raw_text;
    last_messages_json = prompt.messages_json;
    last_generate_seed = params.sampling.seed;
    last_generate_top_p = params.sampling.top_p;
    last_generate_temp = params.sampling.temperature;
    if (params.sampling.seed.has_value()) observed_seeds.push_back(*params.sampling.seed);
    ++generate_calls;

    GenerateStats gs;
    gs.prompt_tokens = static_cast<int>(encode_plain_text(prompt.raw_text).size());

    double knock_align = 0.0;
    double rescue_align = 0.0;
    for (const auto& lk : locks_) {
      if (static_cast<int>(lk.direction.size()) != H_) continue;
      if (lk.directional_ablate) {
        knock_align = std::max(knock_align, std::fabs(dot_vec(lk.direction, xeno_dir_)));
        knock_align = std::max(knock_align, std::fabs(dot_vec(lk.direction, brane_mid_dir_)));
      } else {
        rescue_align = std::max(rescue_align, std::fabs(dot_vec(lk.direction, rescue_dir_)));
        rescue_align = std::max(rescue_align, std::fabs(dot_vec(lk.direction, brane_mid_dir_)));
      }
    }

    std::vector<std::string> emitted;
    if (params.sampling.seed.has_value() && *params.sampling.seed != 0) {
      const uint64_t tag = *params.sampling.seed % 9973ULL;
      emitted = {" rollout", " path_" + std::to_string(tag)};
    } else if (knock_align > 0.80) {
      emitted = {" Lisbon", " is", " coastal"};
    } else if (rescue_align > 0.80) {
      emitted = {" Berlin", " rises", " again"};
    } else if (prompt.raw_text == "The capital of Italy") {
      emitted = {" is", " Rome"};
    } else if (prompt.raw_text == "The capital of Italy is") {
      emitted = {" Rome"};
    } else if (prompt.raw_text == "The capital of") {
      emitted = {" France", " is", " Paris"};
    } else if (prompt.raw_text == "What about Germany?") {
      emitted = {" Berlin", " is", " German"};
    } else if (prompt.raw_text == "And Spain?") {
      emitted = {" Madrid", " shines"};
    } else {
      emitted = {" stays", " steady"};
    }

    if (!mock_reasoning.empty()) {
      gs.full_reasoning = mock_reasoning;
      if (on_tokens) {
        TokenDelta rtd;
        rtd.token_id = 299;
        rtd.reasoning_text = mock_reasoning;
        rtd.is_thinking = true;
        rtd.logprob = -0.20f;
        rtd.has_logprob = true;
        on_tokens(rtd);
      }
    }

    std::string full;
    for (std::size_t i = 0; i < emitted.size(); ++i) {
      full += emitted[i];
      if (on_tokens) {
        TokenDelta td;
        td.token_id = 300 + static_cast<int32_t>(i);
        td.text = emitted[i];
        td.logprob = -0.35f;
        td.has_logprob = true;
        on_tokens(td);
      }
    }
    gs.generated_tokens = static_cast<int>(emitted.size());
    gs.full_text = full;
    return gs;
  }

  DecisionResult eval_decisions(const DecisionRequest&) override { return {}; }

  // Lock-sensitive NLL: quadratic projection energy (cos^2) onto planted directions shifts NLL
  // by ~0.90 for true interventions while any orthogonal random control shifts NLL by ~0.015
  // (causal_ratio >> 5.0).
  double eval_nll(std::span<const int32_t>) override {
    double nll = 1.40;
    for (const auto& lk : locks_) {
      if (static_cast<int>(lk.direction.size()) != H_) continue;
      double align = 0.0;
      if (lk.directional_ablate) {
        align = std::max(std::fabs(dot_vec(lk.direction, xeno_dir_)),
                         std::fabs(dot_vec(lk.direction, brane_mid_dir_)));
      } else {
        align = std::max(std::fabs(dot_vec(lk.direction, rescue_dir_)),
                         std::fabs(dot_vec(lk.direction, brane_mid_dir_)));
      }
      const double energy = align * align;
      nll += (0.90 * energy + 0.015 * (1.0 - energy)) *
             static_cast<double>(std::max(0.1f, lk.strength));
    }
    return nll;
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    ResidualBatch b;
    b.hidden_dim = H_;
    std::vector<int> layers = req.layers.empty() ? std::vector<int>{5, 8, 11} : req.layers;
    b.num_layers = static_cast<int>(layers.size());
    b.layer_indices = layers;
    for (int l : layers) b.layer_labels.push_back("L" + std::to_string(l));

    if (req.pool == "all_tokens") {
      const auto words = split_words(req.prompts.empty() ? "" : req.prompts[0]);
      b.num_items = static_cast<int>(words.size());
      b.item_token_counts = {b.num_items};
      b.data.reserve(static_cast<std::size_t>(b.num_items) * b.num_layers * H_);

      for (int t = 0; t < b.num_items; ++t) {
        const std::string& w = words[static_cast<std::size_t>(t)];
        b.token_ids.push_back(100 + t);
        b.token_texts.push_back((t > 0 ? " " : "") + w);

        for (int l : layers) {
          std::vector<float> vec(static_cast<std::size_t>(H_), 0.0f);
          if (w == "of") {
            if (l <= 6) {
              // Mid-depth strongly encodes brane_mid_dir_ ("Monarchy") + orthogonal xeno component.
              for (int h = 0; h < H_; ++h) {
                vec[static_cast<std::size_t>(h)] =
                    3.0f * brane_mid_dir_[static_cast<std::size_t>(h)] +
                    1.0f * xeno_dir_[static_cast<std::size_t>(h)];
              }
            } else if (l >= 10) {
              // Final layer suppresses "Monarchy" and rotates to "Republic" (brane_final_dir_).
              for (int h = 0; h < H_; ++h) {
                vec[static_cast<std::size_t>(h)] =
                    3.0f * brane_final_dir_[static_cast<std::size_t>(h)] +
                    0.5f * verbal_dir_[static_cast<std::size_t>(h)];
              }
            } else {
              // Mid-late tap (L8): clear 4-way split (verbal + sink + living xeno atom + unexplained).
              for (int h = 0; h < H_; ++h) {
                vec[static_cast<std::size_t>(h)] =
                    1.5f * verbal_dir_[static_cast<std::size_t>(h)] +
                    3.0f * xeno_dir_[static_cast<std::size_t>(h)] +
                    1.0f * rescue_dir_[static_cast<std::size_t>(h)];
              }
              vec[static_cast<std::size_t>(sink_dim_)] += 2.0f;
            }
          } else {
            for (int h = 0; h < H_; ++h) {
              vec[static_cast<std::size_t>(h)] =
                  2.0f * brane_final_dir_[static_cast<std::size_t>(h)] +
                  1.5f * verbal_dir_[static_cast<std::size_t>(h)];
            }
          }
          b.data.insert(b.data.end(), vec.begin(), vec.end());
        }
      }
    } else {
      // pool == "last": return synthetic directions per requested prompt/token text.
      b.num_items = static_cast<int>(req.prompts.size());
      b.data.reserve(static_cast<std::size_t>(b.num_items) * b.num_layers * H_);
      for (const auto& p : req.prompts) {
        b.item_token_counts.push_back(1);
        const std::vector<float>* src = &verbal_dir_;
        if (p.find("Berlin") != std::string::npos || p.find("berlin") != std::string::npos) {
          src = &rescue_dir_;
        } else if (p.find("Monarchy") != std::string::npos) {
          src = &brane_mid_dir_;
        }
        for (int li = 0; li < b.num_layers; ++li) {
          b.data.insert(b.data.end(), src->begin(), src->end());
        }
      }
    }
    return b;
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    LogitLensResult ll;
    std::vector<int> layers = req.layers.empty() ? std::vector<int>{5, 8, 11} : req.layers;
    ll.layers = layers;
    for (int l : layers) ll.layer_labels.push_back("L" + std::to_string(l));

    const auto words = split_words(req.prompt.raw_text);
    const int T = static_cast<int>(words.size());
    const int max_pos = std::clamp(req.max_positions, 1, std::max(1, T));
    const int pos_start = std::max(0, T - max_pos);

    for (int t = pos_start; t < T; ++t) {
      ll.prompt_token_ids.push_back(100 + t);
      ll.prompt_token_texts.push_back((t > 0 ? " " : "") + words[static_cast<std::size_t>(t)]);
    }

    for (int l : layers) {
      for (int t = pos_start; t < T; ++t) {
        const std::string& w = words[static_cast<std::size_t>(t)];
        LogitLensCell cell;
        cell.layer = l;
        cell.pos = t;

        if (w == "The") {
          // Sparse low-entropy token: all non-emitted rivals <= 0.05 -> Lane 1 MUST be empty.
          cell.entropy = 0.08f;
          cell.top_k = {
              LogitLensTokenProb{101, " capital", 0.94f, 5.0f},
              LogitLensTokenProb{201, " city", 0.03f, 1.5f},
              LogitLensTokenProb{202, " king", 0.02f, 1.0f},
          };
        } else if (w == "of") {
          // Bifurcation token: emitted next token is " France" (or " Italy" on SurfaceToken fork).
          // Contains "Italy" (0.11) + " italian" (0.08) -> merged 0.19; " Spain" (0.09);
          // " Germany" (0.05 exact boundary -> OMITTED!) and " Portugal" (0.03 -> OMITTED!).
          cell.entropy = 2.10f;
          cell.top_k = {
              LogitLensTokenProb{103, " France", 0.42f, 3.2f},
              LogitLensTokenProb{210, "Italy", 0.11f, 2.0f},
              LogitLensTokenProb{211, " italian", 0.08f, 1.6f},
              LogitLensTokenProb{212, " Spain", 0.09f, 1.8f},
              LogitLensTokenProb{213, " Germany", 0.05f, 1.1f},
              LogitLensTokenProb{214, " Portugal", 0.03f, 0.7f},
          };
        } else if (w == "is") {
          cell.entropy = 1.10f;
          cell.top_k = {
              LogitLensTokenProb{105, " Paris", 0.60f, 3.5f},
              LogitLensTokenProb{220, " Lyon", 0.14f, 2.1f},
              LogitLensTokenProb{221, " Rome", 0.04f, 0.8f},
          };
        } else {
          cell.entropy = 0.15f;
          cell.top_k = {
              LogitLensTokenProb{100 + t + 1, " next", 0.93f, 4.5f},
              LogitLensTokenProb{230, " other", 0.04f, 1.2f},
          };
        }
        ll.cells.push_back(std::move(cell));
      }
    }
    return ll;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    ++rs_probe_count;
    JacobianLensResult jr;
    jr.mode = req.mode;
    jr.src_layer = req.src_layer;
    jr.dst_layer = req.dst_layer;
    jr.token_pos = req.token_pos;
    jr.has_rs_pack = enable_rs_pack;
    if (!enable_rs_pack) return jr;

    const auto words = split_words(req.prompt.raw_text);
    const std::string w =
        (req.token_pos >= 0 && req.token_pos < static_cast<int>(words.size()))
            ? words[static_cast<std::size_t>(req.token_pos)]
            : "";
    if (w == "of") {
      // Mid-stack R-Lens has strong "Berlin" (0.36) that is vetoed at final layer (p_final = 0.0)
      // plus "Vienna" (0.08 < 0.12 threshold -> must be omitted).
      jr.r_lens_top = {
          LogitLensTokenProb{103, " France", 0.40f, 3.1f},
          LogitLensTokenProb{310, " Berlin", 0.36f, 2.9f},
          LogitLensTokenProb{311, " Vienna", 0.08f, 1.3f},
      };
      // S-Lens carries lookahead "Europe" (p_s = 0.34, p_r = 0.0 -> s_minus_r delta = 0.34 >= 0.08).
      jr.s_lens_top = {
          LogitLensTokenProb{103, " France", 0.42f, 3.2f},
          LogitLensTokenProb{320, " Europe", 0.34f, 2.8f},
          LogitLensTokenProb{321, " Paris", 0.05f, 0.9f},
      };
    } else {
      jr.r_lens_top = {LogitLensTokenProb{401, " steady", 0.85f, 4.0f}};
      jr.s_lens_top = {LogitLensTokenProb{401, " steady", 0.84f, 4.0f}};
    }
    return jr;
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    locks_ = locks;
    for (const auto& lk : locks) {
      if (lk.origin == "loom:random_control") last_control_dir = lk.direction;
    }
  }
  BranchSteerResult branch_steer(const BranchSteerReq&) override { return {}; }
  SelfIEResult decode_peak(const SelfIEReq&) override { return {}; }
  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}

  bool enable_rs_pack = true;
  int rs_probe_count = 0;
  int generate_calls = 0;
  std::string last_generate_prompt;
  std::string last_messages_json;
  std::optional<uint64_t> last_generate_seed;
  float last_generate_top_p = 0.0f;
  float last_generate_temp = 0.0f;
  std::vector<uint64_t> observed_seeds;
  std::string mock_reasoning;
  std::vector<SculptLockSpec> locks_;
  std::vector<float> last_control_dir;

 private:
  std::string id_;
  int H_ = 64;
  int sink_dim_ = 19;
  std::vector<float> verbal_dir_;
  std::vector<float> xeno_dir_;
  std::vector<float> brane_mid_dir_;
  std::vector<float> brane_final_dir_;
  std::vector<float> rescue_dir_;
  bool loaded_ = false;
};

const LoomTokenColumn* find_column_by_word(const LoomNode& node, const std::string& word) {
  for (const auto& col : node.ribbon) {
    if (col.token_text == word || col.token_text == (" " + word)) return &col;
  }
  return nullptr;
}

const LoomNode* find_node_by_id(const LoomSession& sess, const std::string& id) {
  for (const auto& n : sess.nodes) {
    if (n.node_id == id) return &n;
  }
  return nullptr;
}

}  // namespace

int main() {
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_loom_service";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp, ec);

  constexpr int H = 128;
  constexpr int kSinkDim = 19;
  std::mt19937 rng(707);

  // Build 20 orthonormal basis directions in R^128 (all zero on sink_dim).
  std::vector<std::vector<float>> basis(20);
  for (int i = 0; i < 20; ++i) {
    basis[static_cast<std::size_t>(i)] = unit_random(rng, H);
    basis[static_cast<std::size_t>(i)][static_cast<std::size_t>(kSinkDim)] = 0.0f;
  }
  orthonormalize(basis);

  const auto& brane_mid_dir = basis[0];    // Concept 0: "Monarchy"
  const auto& brane_final_dir = basis[1];  // Concept 1: "Republic"
  const auto& verbal_dir = basis[16];      // Orthogonal to 16D brane subspace
  const auto& xeno_dir = basis[17];        // Out-of-brane Living Library Xeno atom
  const auto& rescue_dir = basis[18];      // Rescue direction ("Berlin")

  // Persist two XBRN v2 bundles: 8D (4 concepts) and 16D (6 concepts).
  // LoomService MUST select the highest k_dim (16D) bundle automatically!
  const auto xeno_dir_path = tmp / "xenobrane";
  write_synthetic_brane_bundle(xeno_dir_path / "small_8d.xbrn2", "small_8d", "mock_loom", H, 8, 4,
                               basis);
  write_synthetic_brane_bundle(xeno_dir_path / "rich_16d.xbrn2", "rich_16d", "mock_loom", H, 16, 6,
                               basis);

  auto cfg = build_default_config();
  cfg.unload_settle_seconds = 0.0;
  const auto hw = probe_hardware();
  VRAMCoordinator coord(cfg, hw);

  auto mock = std::make_unique<MockLoomBackend>("mock_loom", H, kSinkDim, verbal_dir, xeno_dir,
                                                brane_mid_dir, brane_final_dir, rescue_dir);
  auto* mock_ptr = mock.get();
  coord.register_backend("mock_loom", std::move(mock));

  // Arm a pre-existing user sculpt lock to verify RAII restore after forks.
  SculptLockSpec pre_lock;
  pre_lock.id = "user_armed_lock";
  pre_lock.strength = 0.4f;
  coord.set_armed_sculpt_locks("mock_loom", {pre_lock}, false);

  const auto data_dir = tmp / "data";
  XenobraneService xeno(coord, xeno_dir_path, tmp / "probes");
  ConceptLibraryService concepts(coord, xeno, data_dir);

  // Seed a Living Library Xeno atom (`xi_0001`) so Lane 3 detects `living_xeno` and Knockout uses it.
  ConceptAtom xeno_atom;
  xeno_atom.atom_id = "xi_0001";
  xeno_atom.model_id = "mock_loom";
  xeno_atom.hidden_dim = H;
  xeno_atom.direction = xeno_dir;
  xeno_atom.status = ConceptStatus::Xeno;
  xeno_atom.label = "unverbalized routing tension";
  xeno_atom.peak_layer = 8;
  xeno_atom.firing_count = 12;
  const std::string saved_atom_id = concepts.upsert_atom("mock_loom", xeno_atom);
  assert(saved_atom_id == "xi_0001");

  LoomService loom(coord, xeno, concepts, data_dir);

  // ── Test 1 & 2a: Stratified Ribbon with Calibrated R/S-Lens + Sparsity + Variant Merging ────────
  {
    mock_ptr->enable_rs_pack = true;
    mock_ptr->rs_probe_count = 0;

    LoomAnalyzeReq req;
    req.model_id = "mock_loom";
    req.prompt = "The capital of";
    req.generate_tokens = 16;
    req.temperature = 0.0f;
    req.max_positions = 32;
    req.max_rs_positions = 4;
    req.rival_prob_thresh = 0.05f;
    req.veto_delta_thresh = 0.12f;

    const LoomAnalyzeResult res = loom.analyze_session(req);
    assert(res.ok);
    assert(!res.session.session_id.empty());
    assert(res.session.nodes.size() == 1);

    const auto& root = res.session.nodes[0];
    assert(root.node_id == "root");
    assert(root.op == LoomForkOp::Root);
    assert(root.has_rs_lens == true);
    assert(root.lane2_calibration == "r_lens_calibrated");
    assert(root.lane3_calibration == "s_minus_r_plus_living");
    assert(root.brane_k_dim == 16);  // Automatically picked highest k_dim (16D over 8D)!
    assert(root.mean_perplexity > 1.0f);
    assert(root.ribbon.size() == 6);  // "The capital of France is Paris"

    // 1. Lane 1 sparsity: low-entropy "The" has all rivals <= 0.05 -> surface_rivals MUST be empty!
    const auto* col_the = find_column_by_word(root, "The");
    assert(col_the != nullptr);
    assert(col_the->surface_rivals.empty());

    // 1b. Lane 1 variant merging ("Italy" 0.11 + " italian" 0.08 -> 0.19) & exact threshold (0.05 omitted).
    const auto* col_of = find_column_by_word(root, "of");
    assert(col_of != nullptr);
    assert(col_of->is_bifurcation == true);
    assert(col_of->bifurcation_score >= 0.35f);
    assert(col_of->surface_rivals.size() == 2);
    assert(col_of->surface_rivals[0].label == "Italy");
    assert(col_of->surface_rivals[0].source == "lm_head");
    assert(std::fabs(col_of->surface_rivals[0].score - 0.19f) < 1e-4f);
    assert(col_of->surface_rivals[0].merged_variants.size() == 2);
    assert(col_of->surface_rivals[1].label == "Spain");
    assert(std::fabs(col_of->surface_rivals[1].score - 0.09f) < 1e-4f);
    for (const auto& c : col_of->surface_rivals) {
      assert(c.score > 0.05f);
      assert(c.label != "Germany");
      assert(c.label != "Portugal");
    }

    // 2. Lane 2 calibrated `r_lens_veto` ("Berlin" delta=0.36) + `autobrane_veto` ("Monarchy")
    bool found_r_veto = false;
    bool found_ab_veto = false;
    for (const auto& v : col_of->vetoed_items) {
      if (v.source == "r_lens_veto" && v.label == "Berlin") {
        assert(std::fabs(v.score - 0.36f) < 1e-4f);
        assert(std::fabs(v.detail_val - 0.36f) < 1e-4f);
        found_r_veto = true;
      }
      if (v.source == "autobrane_veto" && v.label == "Monarchy") {
        assert(v.score > 0.50f);
        found_ab_veto = true;
      }
      assert(v.label != "Vienna");  // 0.08 < 0.12 veto_delta_thresh -> omitted!
    }
    assert(found_r_veto);
    assert(found_ab_veto);

    // 2b. Lane 3 `s_minus_r` ("Europe" delta=0.34) + Living Library `living_xeno` (`xi_0001`)
    bool found_sr = false;
    bool found_xeno = false;
    for (const auto& l : col_of->latent_items) {
      if (l.source == "s_minus_r" && l.label == "Europe") {
        assert(std::fabs(l.score - 0.34f) < 1e-4f);
        found_sr = true;
      }
      if (l.source == "living_xeno" && l.atom_id == "xi_0001") {
        assert(l.score > 0.50f);
        found_xeno = true;
      }
    }
    assert(found_sr);
    assert(found_xeno);

    // Lane 4 energy shares & out-of-brane ratio
    assert(col_of->out_of_brane_ratio >= 0.0f && col_of->out_of_brane_ratio <= 1.0f);
    assert(col_of->known_atom_share > 0.25f);
    const float sum_shares = col_of->verbal_share + col_of->sink_share +
                             col_of->known_atom_share + col_of->unexplained_share;
    assert(std::fabs(sum_shares - 1.0f) < 0.05f);

    std::cout << "[PASS] Test 1 & 2a: Lane 1 sparsity/merging, Lane 2 r_lens_veto + autobrane_veto, "
                 "Lane 3 s_minus_r + living_xeno, Lane 4 shares (k_dim="
              << root.brane_k_dim << ")\n";

    // ── Test 3: Recursive Loom Tree + Automatic RandomControl Sibling ─────────────────────────────
    const std::string sid = res.session.session_id;

    // 3a. SurfaceToken fork from `root` at `fork_pos = col_of->pos` forcing "Italy"
    LoomForkReq f_surf;
    f_surf.session_id = sid;
    f_surf.parent_node_id = "root";
    f_surf.fork_pos = col_of->pos;
    f_surf.op = LoomForkOp::SurfaceToken;
    f_surf.target_label = "Italy";
    f_surf.forced_token_id = col_of->surface_rivals[0].token_id;
    f_surf.max_tokens = 16;
    f_surf.analyze_child = true;
    const LoomForkResult r_surf = loom.fork_branch(f_surf);
    assert(r_surf.ok);
    assert(!r_surf.has_control_sibling);
    assert(r_surf.node.parent_id == "root");
    assert(r_surf.node.op == LoomForkOp::SurfaceToken);
    assert(r_surf.node.prompt_prefix == "The capital of");
    assert(r_surf.node.text.find("Italy") != std::string::npos);
    assert(r_surf.node.text.find("Rome") != std::string::npos);
    assert(!r_surf.node.ribbon.empty());

    // 3b. Knockout fork-of-fork from `r_surf.node.node_id` at `" is"` (after forced `"Italy"`!)
    //     targeting Living Library `xi_0001`! Verifies recursive prefix reconstruction at depth 2.
    const auto* surf_col_is = find_column_by_word(r_surf.node, "is");
    assert(surf_col_is != nullptr);

    LoomForkReq f_ko;
    f_ko.session_id = sid;
    f_ko.parent_node_id = r_surf.node.node_id;
    f_ko.fork_pos = surf_col_is->pos;
    f_ko.op = LoomForkOp::Knockout;
    f_ko.target_atom_id = "xi_0001";
    f_ko.target_label = "unverbalized routing tension";
    f_ko.strength = 1.0f;
    f_ko.include_random_control = true;
    f_ko.analyze_child = true;
    const LoomForkResult r_ko = loom.fork_branch(f_ko);
    assert(r_ko.ok);
    assert(r_ko.has_control_sibling);
    assert(r_ko.node.parent_id == r_surf.node.node_id);
    assert(r_ko.node.op == LoomForkOp::Knockout);
    assert(r_ko.node.prompt_prefix == "The capital of Italy is");
    assert(r_ko.node.control_sibling_id == r_ko.node.node_id + "_ctrl");
    assert(r_ko.control_node.node_id == r_ko.node.node_id + "_ctrl");
    assert(r_ko.control_node.op == LoomForkOp::RandomControl);
    assert(r_ko.control_node.parent_id == r_surf.node.node_id);
    assert(r_ko.control_node.control_sibling_id.empty());
    assert(r_ko.control_node.ribbon.empty());  // Fast control sibling skips full ribbon analysis
    assert(r_ko.session.nodes.size() == 4);
    const auto fj = LoomService::fork_result_to_json(r_ko);
    assert(fj["ok"] == true);
    assert(fj["session"]["nodes"].size() == 4);
    assert(r_ko.node.text.find("Lisbon") != std::string::npos);
    assert(r_ko.control_node.text.find("Rome") != std::string::npos);
    assert(r_ko.node.kl_delta > 0.80f);
    assert(r_ko.node.control_kl_delta < 0.08f);
    assert(r_ko.node.causal_ratio > 5.0f);
    assert(r_ko.node.causal_clears_control == true);
    assert(static_cast<int>(mock_ptr->last_control_dir.size()) == H);
    assert(std::fabs(norm_vec(mock_ptr->last_control_dir) - 1.0) < 1e-4);
    assert(std::fabs(dot_vec(mock_ptr->last_control_dir, xeno_dir)) < 1e-5);
    assert(!r_ko.node.ribbon.empty());

    // 3c. Rescue fork from `r_ko.node.node_id` (depth 3!) at `" Lisbon"` targeting "Berlin"
    //     (live residual extraction) with `ablate_winner_on_rescue = true` and RandomControl.
    const auto* ko_col_lisbon = find_column_by_word(r_ko.node, "Lisbon");
    assert(ko_col_lisbon != nullptr);

    LoomForkReq f_res;
    f_res.session_id = sid;
    f_res.parent_node_id = r_ko.node.node_id;
    f_res.fork_pos = ko_col_lisbon->pos;
    f_res.op = LoomForkOp::Rescue;
    f_res.target_label = "Berlin";
    f_res.strength = 1.0f;
    f_res.include_random_control = true;
    f_res.ablate_winner_on_rescue = true;
    f_res.analyze_child = true;
    const LoomForkResult r_res = loom.fork_branch(f_res);
    assert(r_res.ok);
    assert(r_res.has_control_sibling);
    assert(r_res.node.parent_id == r_ko.node.node_id);
    assert(r_res.node.op == LoomForkOp::Rescue);
    assert(r_res.node.prompt_prefix == "The capital of Italy is Lisbon");
    assert(r_res.node.text.find("Berlin") != std::string::npos);
    assert(r_res.control_node.text.find("steady") != std::string::npos);
    assert(r_res.node.causal_ratio > 5.0f);
    assert(r_res.node.causal_clears_control == true);

    // Verify pre-existing armed sculpt lock was restored cleanly by RAII guard!
    assert(mock_ptr->locks_.size() == 1 && mock_ptr->locks_[0].id == "user_armed_lock");

    // Verify JSON helpers produce expected schema fields.
    const auto sess_opt = loom.get_session(sid);
    assert(sess_opt.has_value());
    assert(sess_opt->nodes.size() == 6);  // root + surf + ko + ko_ctrl + res + res_ctrl
    const auto sj = LoomService::session_to_json(*sess_opt);
    assert(sj["session_id"] == sid);
    assert(sj["nodes"].size() == 6);
    const auto sumj = LoomService::session_summary_to_json(*sess_opt);
    assert(sumj["node_count"] == 6);
    assert(sumj["has_rs_lens"] == true);
    assert(sumj["brane_k_dim"] == 16);

    std::cout << "[PASS] Test 3: Recursive tree (root -> SurfaceToken -> Knockout -> Rescue), "
                 "causal_ratio="
              << r_ko.node.causal_ratio << ", rescue_ratio=" << r_res.node.causal_ratio << "\n";

    // ── Test 4: Atomic Session JSON Persistence + Reload + prune_node ─────────────────────────────
    const auto persisted_file = data_dir / "loom" / (sid + ".json");
    assert(std::filesystem::exists(persisted_file));

    LoomService loom_reloaded(coord, xeno, concepts, data_dir);
    const auto listed = loom_reloaded.list_sessions();
    assert(!listed.empty());
    assert(loom_reloaded.list_sessions("mock_loom").size() == 1);
    assert(loom_reloaded.list_sessions("other_model").empty());
    const auto reloaded_opt = loom_reloaded.get_session(sid);
    assert(reloaded_opt.has_value());
    assert(reloaded_opt->nodes.size() == 6);
    assert(find_node_by_id(*reloaded_opt, r_ko.node.node_id) != nullptr);
    assert(find_node_by_id(*reloaded_opt, r_ko.control_node.node_id) != nullptr);
    assert(find_node_by_id(*reloaded_opt, r_res.node.node_id) != nullptr);
    assert(find_node_by_id(*reloaded_opt, r_res.control_node.node_id) != nullptr);

    // Pruning root must fail cleanly.
    assert(!loom_reloaded.prune_node(sid, "root"));

    // Pruning `r_ko` MUST remove `r_ko`, its control sibling `r_ko_ctrl`, AND its descendants
    // `r_res` + `r_res_ctrl`, leaving only `root` and `r_surf`!
    assert(loom_reloaded.prune_node(sid, r_ko.node.node_id));
    const auto after_prune = loom_reloaded.get_session(sid);
    assert(after_prune.has_value());
    assert(after_prune->nodes.size() == 2);
    assert(find_node_by_id(*after_prune, "root") != nullptr);
    assert(find_node_by_id(*after_prune, r_surf.node.node_id) != nullptr);
    assert(find_node_by_id(*after_prune, r_ko.node.node_id) == nullptr);
    assert(find_node_by_id(*after_prune, r_ko.control_node.node_id) == nullptr);
    assert(find_node_by_id(*after_prune, r_res.node.node_id) == nullptr);
    assert(find_node_by_id(*after_prune, r_res.control_node.node_id) == nullptr);

    // Verify pruned state persisted cleanly to disk across another fresh reload.
    LoomService loom_reloaded2(coord, xeno, concepts, data_dir);
    const auto after_reload2 = loom_reloaded2.get_session(sid);
    assert(after_reload2.has_value());
    assert(after_reload2->nodes.size() == 2);

    std::cout << "[PASS] Test 4: Atomic persistence, fresh reload, and recursive prune_node\n";
  }

  // ── Test 2b: Explicit non-R/S fallback calibration badges & early-exit when has_rs_pack=false ──
  {
    mock_ptr->enable_rs_pack = false;
    mock_ptr->rs_probe_count = 0;

    LoomAnalyzeReq req;
    req.model_id = "mock_loom";
    req.prompt = "The capital of";
    req.generate_tokens = 16;
    req.max_rs_positions = 6;

    const LoomAnalyzeResult res = loom.analyze_session(req);
    assert(res.ok);
    const auto& root = res.session.nodes[0];
    assert(root.has_rs_lens == false);
    assert(root.brane_k_dim == 16);
    assert(root.lane2_calibration == "autobrane_16d_delta");
    assert(root.lane3_calibration == "living_library_only");
    // Early-exit check: must stop immediately after the first probe reports has_rs_pack == false!
    assert(mock_ptr->rs_probe_count == 1);

    // Must NEVER emit fake r_lens_veto or s_minus_r chips when has_rs_pack == false;
    // Autobrane veto & Living Library xeno atom still operate accurately!
    const auto* col_of = find_column_by_word(root, "of");
    assert(col_of != nullptr);
    bool found_ab_veto = false;
    for (const auto& v : col_of->vetoed_items) {
      assert(v.source != "r_lens_veto");
      if (v.source == "autobrane_veto" && v.label == "Monarchy") found_ab_veto = true;
    }
    assert(found_ab_veto);

    bool found_xeno = false;
    for (const auto& l : col_of->latent_items) {
      assert(l.source != "s_minus_r");
      if (l.source == "living_xeno" && l.atom_id == "xi_0001") found_xeno = true;
    }
    assert(found_xeno);

    // Also test W_PK^+ lifting from Xenobrane concept ("Monarchy") when target_atom_id is empty!
    LoomForkReq f_xeno_lift;
    f_xeno_lift.session_id = res.session.session_id;
    f_xeno_lift.parent_node_id = "root";
    f_xeno_lift.fork_pos = col_of->pos;
    f_xeno_lift.op = LoomForkOp::Knockout;
    f_xeno_lift.target_label = "Monarchy";
    f_xeno_lift.include_random_control = true;
    f_xeno_lift.analyze_child = false;
    const LoomForkResult r_lift = loom.fork_branch(f_xeno_lift);
    assert(r_lift.ok);
    assert(r_lift.has_control_sibling);
    assert(r_lift.node.causal_ratio > 5.0f);
    assert(r_lift.node.causal_clears_control == true);

    std::cout << "[PASS] Test 2b: Explicit non-R/S fallback badges (" << root.lane2_calibration
              << " / " << root.lane3_calibration << "), early-exit rs_probes="
              << mock_ptr->rs_probe_count << ", W_PK^+ lift ratio=" << r_lift.node.causal_ratio
              << "\n";
  }

  // ── Test 2c: No brane bundle & no R/S pack -> explicit "no_calibrated_lens" badge ───────────────
  {
    std::filesystem::remove_all(xeno_dir_path, ec);
    XenobraneService empty_xeno(coord, xeno_dir_path, tmp / "probes");
    LoomService bare_loom(coord, empty_xeno, concepts, tmp / "bare_data");

    mock_ptr->enable_rs_pack = false;
    mock_ptr->rs_probe_count = 0;

    LoomAnalyzeReq req;
    req.model_id = "mock_loom";
    req.prompt = "The capital of";
    req.generate_tokens = 16;

    const LoomAnalyzeResult res = bare_loom.analyze_session(req);
    assert(res.ok);
    const auto& root = res.session.nodes[0];
    assert(root.has_rs_lens == false);
    assert(root.brane_k_dim == 0);
    assert(root.lane2_calibration == "no_calibrated_lens");
    assert(root.lane3_calibration == "living_library_only");
    for (const auto& col : root.ribbon) {
      assert(col.out_of_brane_ratio < 0.0f);  // -1 when no brane pack available
      assert(col.vetoed_items.empty());       // Never fabricates uncalibrated logit-lens vetos!
    }

    std::cout << "[PASS] Test 2c: No-brane fallback badge (no_calibrated_lens, out_of_brane=-1)\n";
  }

  // ── Test 5: Interactive Loom (FollowUp lineage, Rollout x3, Inject, Edit, Bookmark, LiveHub) ──
  {
    LiveOutputHub live_hub;
    const auto interactive_dir = tmp / "interactive_data";
    XenobraneService empty_xeno(coord, tmp / "empty_xeno", tmp / "probes");
    LoomService iloom(coord, empty_xeno, concepts, interactive_dir, &live_hub);

    mock_ptr->enable_rs_pack = true;
    mock_ptr->mock_reasoning = "checking European geography";

    // 5a. Analyze root with reasoning + LiveOutputHub mirroring + generated_start_pos
    LoomAnalyzeReq req;
    req.model_id = "mock_loom";
    req.prompt = "The capital of";
    req.prompt_mode = "chat";
    req.generate_tokens = 24;
    req.temperature = 0.0f;
    const LoomAnalyzeResult ares = iloom.analyze_session(req);
    assert(ares.ok);
    const std::string sid = ares.session.session_id;
    const auto& root = ares.session.nodes[0];
    assert(root.user_turn == "The capital of");
    assert(root.text == " France is Paris");
    assert(root.reasoning == "checking European geography");
    assert(root.generated_start_pos == 3);  // "The" (0), " capital" (1), " of" (2) -> " France" (3)
    assert(root.bookmarked == false);

    // Verify LiveOutputHub captured reasoning, content, and finished cleanly!
    const auto snap = live_hub.snapshot_json();
    assert(snap["finished"] == true);
    assert(snap["endpoint"] == "/v1/loom/analyze");
    assert(snap["reasoning"] == "checking European geography");
    assert(snap["content"] == " France is Paris");
    assert(snap["token_ppls"].size() == 4);  // 1 reasoning delta + 3 content tokens

    mock_ptr->mock_reasoning.clear();

    // 5b. SurfaceToken fork then Multi-Turn FollowUp lineage (verifying messages_json!)
    const auto* col_of = find_column_by_word(root, "of");
    assert(col_of != nullptr);

    LoomForkReq f_surf;
    f_surf.session_id = sid;
    f_surf.parent_node_id = "root";
    f_surf.fork_pos = col_of->pos;
    f_surf.op = LoomForkOp::SurfaceToken;
    f_surf.target_label = "Italy";
    f_surf.max_tokens = 16;
    f_surf.analyze_child = true;
    const LoomForkResult r_surf = iloom.fork_branch(f_surf);
    assert(r_surf.ok);
    assert(r_surf.node.generated_start_pos == col_of->pos + 1);

    LoomFollowUpReq fu1;
    fu1.session_id = sid;
    fu1.parent_node_id = r_surf.node.node_id;
    fu1.user_message = "What about Germany?";
    fu1.max_tokens = 24;
    fu1.temperature = 0.6f;
    fu1.analyze_child = true;
    const LoomForkResult r_fu1 = iloom.continue_follow_up(fu1);
    assert(r_fu1.ok);
    assert(r_fu1.node.op == LoomForkOp::FollowUp);
    assert(r_fu1.node.parent_id == r_surf.node.node_id);
    assert(r_fu1.node.user_turn == "What about Germany?");
    assert(r_fu1.node.intervention_label == "Follow-up: What about Germany?");
    assert(r_fu1.node.text == " Berlin is German");
    assert(r_fu1.node.generated_start_pos == 3);  // "What" (0), " about" (1), " Germany?" (2)
    assert(!r_fu1.node.ribbon.empty());

    // Inspect OpenAI messages_json sent to backend: MUST contain forked assistant response!
    const auto msgs1 = nlohmann::json::parse(mock_ptr->last_messages_json);
    assert(msgs1.is_array() && msgs1.size() == 3);
    assert(msgs1[0]["role"] == "user" && msgs1[0]["content"] == "The capital of");
    assert(msgs1[1]["role"] == "assistant" && msgs1[1]["content"] == " Italy is Rome");
    assert(msgs1[2]["role"] == "user" && msgs1[2]["content"] == "What about Germany?");

    // Second FollowUp turn from r_fu1 -> MUST accumulate 5 turns cleanly!
    LoomFollowUpReq fu2;
    fu2.session_id = sid;
    fu2.parent_node_id = r_fu1.node.node_id;
    fu2.user_message = "And Spain?";
    fu2.max_tokens = 24;
    fu2.temperature = 0.5f;
    fu2.analyze_child = true;
    const LoomForkResult r_fu2 = iloom.continue_follow_up(fu2);
    assert(r_fu2.ok);
    assert(r_fu2.node.op == LoomForkOp::FollowUp);
    assert(r_fu2.node.text == " Madrid shines");
    const auto msgs2 = nlohmann::json::parse(mock_ptr->last_messages_json);
    assert(msgs2.is_array() && msgs2.size() == 5);
    assert(msgs2[0]["role"] == "user" && msgs2[0]["content"] == "The capital of");
    assert(msgs2[1]["role"] == "assistant" && msgs2[1]["content"] == " Italy is Rome");
    assert(msgs2[2]["role"] == "user" && msgs2[2]["content"] == "What about Germany?");
    assert(msgs2[3]["role"] == "assistant" && msgs2[3]["content"] == " Berlin is German");
    assert(msgs2[4]["role"] == "user" && msgs2[4]["content"] == "And Spain?");

    // 5c. Rollout x3 from end of r_fu2 (fork_pos = -1) with distinct seeds!
    mock_ptr->observed_seeds.clear();
    LoomRolloutReq rreq;
    rreq.session_id = sid;
    rreq.parent_node_id = r_fu2.node.node_id;
    rreq.fork_pos = -1;
    rreq.count = 3;
    rreq.max_tokens = 24;
    rreq.temperature = 0.85f;
    rreq.top_p = 0.92f;
    rreq.analyze_children = true;
    const LoomRolloutResult r_roll = iloom.rollout_branches(rreq);
    assert(r_roll.ok);
    assert(r_roll.nodes.size() == 3);
    assert(mock_ptr->observed_seeds.size() == 3);
    std::set<uint64_t> unique_seeds(mock_ptr->observed_seeds.begin(), mock_ptr->observed_seeds.end());
    assert(unique_seeds.size() == 3);
    for (uint64_t s : unique_seeds) assert(s != 0);
    std::set<std::string> unique_texts;
    for (int i = 0; i < 3; ++i) {
      const auto& rn = r_roll.nodes[static_cast<std::size_t>(i)];
      assert(rn.op == LoomForkOp::Rollout);
      assert(rn.parent_id == r_fu2.node.node_id);
      assert(rn.intervention_label.find("Rollout #" + std::to_string(i + 1)) == 0);
      assert(!rn.ribbon.empty());
      assert(rn.generated_start_pos == r_fu2.node.ribbon.back().pos + 1);
      unique_texts.insert(rn.text);
    }
    assert(unique_texts.size() == 3);
    assert(std::fabs(mock_ptr->last_generate_top_p - 0.92f) < 1e-4f);
    const auto rj = LoomService::rollout_result_to_json(r_roll);
    assert(rj["ok"] == true);
    assert(rj["nodes"].size() == 3);
    assert(rj["session"]["nodes"].size() == 7);  // root + surf + fu1 + fu2 + 3 rollouts

    // 5d. Inject splice + continuation
    LoomForkReq f_inj;
    f_inj.session_id = sid;
    f_inj.parent_node_id = "root";
    f_inj.fork_pos = col_of->pos;
    f_inj.op = LoomForkOp::Inject;
    f_inj.injected_text = " Belgium";
    f_inj.max_tokens = 12;
    f_inj.analyze_child = true;
    const LoomForkResult r_inj = iloom.fork_branch(f_inj);
    assert(r_inj.ok);
    assert(r_inj.node.op == LoomForkOp::Inject);
    assert(r_inj.node.injected_text == " Belgium");
    assert(r_inj.node.intervention_label == "Inject \"Belgium\"");
    assert(r_inj.node.text == " Belgium stays steady");
    assert(r_inj.node.generated_start_pos == col_of->pos + 1);
    assert(!r_inj.node.ribbon.empty());

    // 5e. Edit non-destructive rewrite with max_tokens = 0 (no generation!) AND max_tokens > 0
    const int calls_before_edit0 = mock_ptr->generate_calls;
    LoomForkReq f_edit0;
    f_edit0.session_id = sid;
    f_edit0.parent_node_id = "root";
    f_edit0.fork_pos = col_of->pos;
    f_edit0.op = LoomForkOp::Edit;
    f_edit0.injected_text = " Austria is Vienna";
    f_edit0.max_tokens = 0;
    f_edit0.analyze_child = true;
    const LoomForkResult r_edit0 = iloom.fork_branch(f_edit0);
    assert(r_edit0.ok);
    assert(mock_ptr->generate_calls == calls_before_edit0);  // ZERO generation calls!
    assert(r_edit0.node.op == LoomForkOp::Edit);
    assert(r_edit0.node.injected_text == " Austria is Vienna");
    assert(r_edit0.node.intervention_label == "Edit branch");
    assert(r_edit0.node.text == " Austria is Vienna");
    assert(r_edit0.node.generated_start_pos == col_of->pos + 1);
    assert(!r_edit0.node.ribbon.empty());

    LoomForkReq f_edit1 = f_edit0;
    f_edit1.max_tokens = 12;
    const LoomForkResult r_edit1 = iloom.fork_branch(f_edit1);
    assert(r_edit1.ok);
    assert(mock_ptr->generate_calls == calls_before_edit0 + 1);
    assert(r_edit1.node.text == " Austria is Vienna stays steady");

    // 5f. Raw-mode FollowUp check
    LoomAnalyzeReq raw_req;
    raw_req.model_id = "mock_loom";
    raw_req.prompt = "The capital of";
    raw_req.prompt_mode = "raw";
    raw_req.generate_tokens = 16;
    const LoomAnalyzeResult raw_res = iloom.analyze_session(raw_req);
    assert(raw_res.ok);
    assert(raw_res.session.nodes[0].generated_start_pos == 3);
    LoomFollowUpReq raw_fu;
    raw_fu.session_id = raw_res.session.session_id;
    raw_fu.parent_node_id = "root";
    raw_fu.user_message = "Next question";
    raw_fu.max_tokens = 12;
    const LoomForkResult raw_fu_res = iloom.continue_follow_up(raw_fu);
    assert(raw_fu_res.ok);
    assert(raw_fu_res.node.prompt_prefix == "The capital of France is Paris\n\nNext question\n");
    assert(raw_fu_res.node.user_turn == "Next question");

    // 5g. toggle_bookmark + persistence round-trip for ALL new fields!
    const auto bm_on = iloom.toggle_bookmark(sid, r_inj.node.node_id);
    assert(bm_on.has_value());
    const auto* bm_node = find_node_by_id(*bm_on, r_inj.node.node_id);
    assert(bm_node != nullptr && bm_node->bookmarked == true);

    LoomService iloom_reloaded(coord, empty_xeno, concepts, interactive_dir);
    const auto reloaded_sess = iloom_reloaded.get_session(sid);
    assert(reloaded_sess.has_value());
    const auto* r_root_r = find_node_by_id(*reloaded_sess, "root");
    assert(r_root_r != nullptr);
    assert(r_root_r->user_turn == "The capital of");
    assert(r_root_r->reasoning == "checking European geography");
    assert(r_root_r->generated_start_pos == 3);
    const auto* r_fu1_r = find_node_by_id(*reloaded_sess, r_fu1.node.node_id);
    assert(r_fu1_r != nullptr && r_fu1_r->op == LoomForkOp::FollowUp);
    assert(r_fu1_r->user_turn == "What about Germany?");
    const auto* r_inj_r = find_node_by_id(*reloaded_sess, r_inj.node.node_id);
    assert(r_inj_r != nullptr && r_inj_r->op == LoomForkOp::Inject);
    assert(r_inj_r->injected_text == " Belgium");
    assert(r_inj_r->bookmarked == true);
    const auto* r_edit0_r = find_node_by_id(*reloaded_sess, r_edit0.node.node_id);
    assert(r_edit0_r != nullptr && r_edit0_r->op == LoomForkOp::Edit);
    assert(r_edit0_r->injected_text == " Austria is Vienna");
    const auto* r_roll0_r = find_node_by_id(*reloaded_sess, r_roll.nodes[0].node_id);
    assert(r_roll0_r != nullptr && r_roll0_r->op == LoomForkOp::Rollout);

    // Toggle bookmark OFF and verify persistence!
    const auto bm_off = iloom_reloaded.toggle_bookmark(sid, r_inj.node.node_id);
    assert(bm_off.has_value());
    assert(find_node_by_id(*bm_off, r_inj.node.node_id)->bookmarked == false);
    assert(!iloom_reloaded.toggle_bookmark(sid, "nonexistent_node").has_value());

    std::cout << "[PASS] Test 5: FollowUp multi-turn lineage, Rollout x3, Inject, Edit, "
                 "toggle_bookmark, LiveOutputHub mirroring, reasoning & generated_start_pos\n";

    // ── Test 6: Single-Chain Export to Autobrane 3D Cortical Flight ──────────────────────────────
    // Export the deep chain root -> r_fu1 -> r_fu2 (ignoring sibling r_inj, r_edit0, r_roll).
    LoomToAutobraneReq ab_req;
    ab_req.session_id = sid;
    ab_req.node_id = r_fu2.node.node_id;
    const LoomToAutobraneResult ab = iloom_reloaded.export_chain_to_autobrane(ab_req);
    assert(ab.ok);
    assert(ab.model_id == "mock_loom");
    assert(ab.session_id == sid);
    assert(ab.node_id == r_fu2.node.node_id);
    assert(ab.num_tokens > 0);
    assert(ab.num_taps > 0);
    assert(ab.hidden_dim == H);
    assert(static_cast<int>(ab.token_ids.size()) == ab.num_tokens);
    assert(static_cast<int>(ab.token_texts.size()) == ab.num_tokens);
    assert(static_cast<int>(ab.in_thinking.size()) == ab.num_tokens);
    assert(ab.taps_bf16.size() ==
           static_cast<std::size_t>(ab.num_tokens) * ab.num_taps * ab.hidden_dim);

    // Must contain ONLY the 4-node single lineage chain [root, r_surf, r_fu1, r_fu2], NOT siblings!
    assert(ab.segments.size() == 4);
    assert(ab.segments[0].node_id == "root");
    assert(ab.segments[0].op == LoomForkOp::Root);
    assert(ab.segments[0].start_pos == 0);
    assert(ab.segments[1].node_id == r_surf.node.node_id);
    assert(ab.segments[1].op == LoomForkOp::SurfaceToken);
    assert(ab.segments[2].node_id == r_fu1.node.node_id);
    assert(ab.segments[2].op == LoomForkOp::FollowUp);
    assert(ab.segments[3].node_id == r_fu2.node.node_id);
    assert(ab.segments[3].op == LoomForkOp::FollowUp);
    assert(ab.segments[3].end_pos == ab.num_tokens - 1);
    assert(ab.segments[0].start_pos <= ab.segments[1].start_pos);
    assert(ab.segments[1].start_pos <= ab.segments[2].start_pos);
    assert(ab.segments[2].start_pos <= ab.segments[3].start_pos);
    assert(ab.chain_summary.find("root") != std::string::npos);
    assert(ab.chain_summary.find(r_fu2.node.node_id) != std::string::npos);

    // Verify BF16 payload has non-zero residual activations and JSON meta round-trips cleanly.
    bool any_nonzero_bf16 = false;
    for (uint16_t bits : ab.taps_bf16) {
      if ((bits & 0x7FFFu) != 0) {
        any_nonzero_bf16 = true;
        break;
      }
    }
    assert(any_nonzero_bf16);
    const nlohmann::json ab_meta = LoomService::to_autobrane_meta_json(ab);
    assert(ab_meta.value("ok", false) == true);
    assert(ab_meta.value("num_tokens", 0) == ab.num_tokens);
    assert(ab_meta["segments"].size() == 4);

    // Verify missing node/session errors cleanly.
    LoomToAutobraneReq ab_bad;
    ab_bad.session_id = sid;
    ab_bad.node_id = "missing_node";
    const LoomToAutobraneResult ab_err = iloom_reloaded.export_chain_to_autobrane(ab_bad);
    assert(!ab_err.ok);

    std::cout << "[PASS] Test 6: export_chain_to_autobrane single-chain extraction, BF16 taps & "
                 "segment boundaries\n";
  }

  // Test 7: Byte-level BPE partial UTF-8 fragments (e.g. lone 0x82 byte) serialize cleanly with
  // error_handler_t::replace and round-trip through JSON parsing without throwing type_error.316.
  {
    LoomRolloutResult bad_utf8;
    bad_utf8.ok = true;
    bad_utf8.session.session_id = "utf8_bpe_test";
    LoomNode nd;
    nd.node_id = "n1";
    nd.text = std::string("partial ") + "\x82" + " token";
    LoomTokenColumn col;
    col.pos = 0;
    col.token_id = 42;
    col.token_text = std::string("\xE2\x80");  // truncated 3-byte UTF-8 sequence
    nd.ribbon.push_back(col);
    bad_utf8.session.nodes.push_back(nd);
    bad_utf8.nodes.push_back(nd);
    const std::string dumped =
        LoomService::rollout_result_to_json(bad_utf8).dump(
            -1, ' ', false, nlohmann::json::error_handler_t::replace);
    const auto parsed = nlohmann::json::parse(dumped);
    assert(parsed.value("ok", false) == true);
    assert(parsed["nodes"].size() == 1);
    std::cout << "[PASS] Test 7: partial UTF-8 BPE byte serialization safety\n";
  }

  std::filesystem::remove_all(tmp, ec);
  std::cout << "ALL test_loom_service TESTS PASSED\n";
  return 0;
}
