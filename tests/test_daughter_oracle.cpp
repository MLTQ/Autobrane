#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "models/daughter/daughter_backend.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("FAILED: " + msg);
  }
}

void check_near(double got, double expected, double tol, const std::string& msg) {
  if (std::fabs(got - expected) > tol) {
    throw std::runtime_error("FAILED: " + msg + " (got=" + std::to_string(got) +
                             ", expected=" + std::to_string(expected) +
                             ", diff=" + std::to_string(std::fabs(got - expected)) + ")");
  }
}

}  // namespace

int main() {
  using namespace autobrane;
  register_builtin_backends();
  check(BackendRegistry::instance().has_family("daughter"), "daughter family registered");

  const char* home_env = std::getenv("HOME");
  const std::filesystem::path model_dir =
      home_env ? (std::filesystem::path(home_env) / ".local/share/autobrane/models/daughter-eim1")
               : std::filesystem::path();

  if (model_dir.empty() || !std::filesystem::exists(model_dir / "model.safetensors")) {
    std::cout << "[SKIP] Daughter weights not found at " << model_dir << "\n";
    return 0;
  }

  check(detect_checkpoint_family(model_dir) == "daughter", "detect_checkpoint_family == daughter");

  ProfileConfig pcfg;
  pcfg.id = "daughter";
  pcfg.family = "daughter";
  pcfg.model_dir = model_dir;

  auto backend = BackendRegistry::instance().create(pcfg);
  HardwareInventory hw = probe_hardware();
  const auto budget = backend->plan_budget(pcfg, hw);
  check(budget.fits && budget.primary_vram_required_bytes == 0, "0 B VRAM budget");

  backend->load(pcfg, hw);
  check(backend->is_loaded(), "backend loaded");

  const auto mi = backend->info();
  check(mi.num_layers == 2 && mi.hidden_dim == 128 && mi.vocab_size == 384 && mi.max_ctx == 128,
        "model dimensions match");

  // 1. Exact tokenizer & NLL oracle parity against daughter.py (PyTorch float64)
  const std::string prompt_text = "~今夜的月";
  const auto ids = backend->encode_plain_text(prompt_text);
  const std::vector<int32_t> expected_ids = {0, 50, 95, 9, 15};
  check(ids == expected_ids, "encode_plain_text matches daughter.py");

  const double nll = backend->eval_nll(ids);
  check_near(nll, 3.6764538357, 1e-6, "eval_nll exact float64 parity with daughter.py");

  // 2. Exact next-character log-probabilities via eval_patched_forward (clean)
  PatchedForwardReq pfreq;
  pfreq.token_ids = ids;
  pfreq.capture_layers = {0, 1};
  pfreq.return_logits = true;
  pfreq.logits_pos = -1;
  const auto pfres = backend->eval_patched_forward(pfreq);
  check(pfres.supported && pfres.logits.size() == 384, "eval_patched_forward logits");
  check(pfres.captured_residuals.size() == 2 * ids.size() * 128, "captured_residuals size");
  check_near(pfres.logits[2], -1.2530144864, 1e-5, "logprob('。')");
  check_near(pfres.logits[222], -1.5428201189, 1e-5, "logprob('亮')");
  check_near(pfres.logits[20], -2.4088147305, 1e-5, "logprob('兒')");
  check_near(pfres.logits[8], -2.7837572927, 1e-5, "logprob('，')");
  check_near(pfres.logits[82], -3.0367823538, 1e-5, "logprob('影')");

  // 3. Causal patching changes downstream logits
  PatchedForwardReq pfreq_pert = pfreq;
  pfreq_pert.patch_layer = 0;
  pfreq_pert.patch_pos = static_cast<int>(ids.size()) - 1;
  pfreq_pert.delta_vec.assign(128, 0.5f);
  pfreq_pert.scale = 1.0f;
  const auto pfres_pert = backend->eval_patched_forward(pfreq_pert);
  double max_diff = 0.0;
  for (int v = 0; v < 384; ++v) {
    max_diff = std::max(max_diff, static_cast<double>(std::fabs(pfres_pert.logits[v] - pfres.logits[v])));
  }
  check(max_diff > 1e-3, "causal patch perturbs logits");

  // 4. Generation produces valid Traditional Chinese text without unknown token
  Prompt pr;
  pr.raw_text = prompt_text;
  GenerateParams gp;
  gp.max_new_tokens = 32;
  gp.sampling.temperature = 0.85f;
  gp.sampling.seed = 0;
  gp.stream_taps = false;
  std::atomic<bool> cancel{false};
  const auto gstats = backend->generate(pr, gp, nullptr, cancel);
  check(gstats.generated_tokens == 32, "generated 32 tokens");
  check(gstats.full_text.find("＊") == std::string::npos, "never emits unknown token");
  std::cout << "[OK] Daughter sample: " << prompt_text << gstats.full_text << "\n";

  // 5. Logit Lens, Residual Extraction, SelfIE, Decisions, Jacobian Lens
  ResidualExtractReq rreq;
  rreq.prompts = {prompt_text};
  rreq.pool = "last";
  const auto rbatch = backend->extract_residuals(rreq);
  check(rbatch.num_items == 1 && rbatch.num_layers == 2 && rbatch.hidden_dim == 128,
        "extract_residuals shape");

  LogitLensReq lreq;
  lreq.prompt = pr;
  lreq.top_k = 5;
  const auto lres = backend->run_logit_lens(lreq);
  check(lres.cells.size() == ids.size() * 2, "logit lens cells count");
  check(lres.cells.back().top_k[0].token_id == 2, "logit lens final top-1 is '。'");

  SelfIEReq sreq;
  sreq.residual.assign(rbatch.data.begin(), rbatch.data.begin() + 128);
  sreq.max_tokens = 6;
  const auto sres = backend->decode_peak(sreq);
  check(!sres.token_ids.empty(), "SelfIE produced tokens");

  DecisionRequest dreq;
  dreq.prompt = pr;
  dreq.choices.push_back(DecisionChoice{"。", {2}});
  dreq.choices.push_back(DecisionChoice{"亮", {222}});
  const auto dres = backend->eval_decisions(dreq);
  check(dres.best_index == 0, "eval_decisions prefers '。' over '亮'");

  JacobianLensReq jreq;
  jreq.prompt = pr;
  jreq.mode = JacobianMode::TokenCausal;
  const auto jres = backend->run_jacobian_lens(jreq);
  check(jres.causal_dim == static_cast<int>(ids.size()), "Jacobian TokenCausal dim");

  backend->unload();
  check(!backend->is_loaded(), "backend unloaded cleanly");
  std::cout << "[PASS] All Daughter (EIM-1) oracle & mechinterp checks passed!\n";
  return 0;
}
