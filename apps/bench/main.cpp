#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"

#include <atomic>
#include <iostream>

int main(int argc, char** argv) {
  std::string model_key;
  std::string prompt_text = "The capital of France is";
  int max_tokens = 64;
  int turns = 1;
  float temperature = 0.0f;
  std::vector<std::pair<std::string, std::string>> overrides;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_key = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
    else if (a == "--turns" && i + 1 < argc) turns = std::max(1, std::stoi(argv[++i]));
    else if (a == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
    else if (a == "--set" && i + 1 < argc) {
      std::string kv = argv[++i];
      auto eq = kv.find('=');
      if (eq != std::string::npos) overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
    }
  }

  autobrane::register_builtin_backends();
  auto cfg = autobrane::load_or_create_config();
  const auto hw = autobrane::probe_hardware();

  if (model_key.empty()) {
    std::cout << "Registered backend families:";
    for (const auto& f : autobrane::BackendRegistry::instance().families()) {
      std::cout << " " << f;
    }
    std::cout << "\nUsage: autobrane-bench --model <qwen4|nemochonk|deepseek|muse|inkling|choir|cascade> [--prompt ...] [--max-tokens 64] [--turns 1] [--set k=v]\n";
    return 0;
  }

  const auto* prof_ptr = cfg.find_model(model_key);
  if (!prof_ptr) {
    std::cerr << "Unknown model key: " << model_key << "\n";
    return 1;
  }

  autobrane::ProfileConfig prof = *prof_ptr;
  for (const auto& [k, v] : overrides) {
    if (k == "max_ctx") prof.max_ctx = std::stoi(v);
    else if (k == "kv_format") prof.kv_format = v;
    else if (k == "enable_sidecar_kv") prof.enable_sidecar_kv = (v == "1" || v == "true");
    else if (k == "enable_sidecar_l1b") prof.enable_sidecar_l1b = (v == "1" || v == "true");
    else if (k == "enable_spec") prof.enable_spec = (v == "1" || v == "true");
    else if (k == "embed_cpu") prof.embed_cpu = (v == "1" || v == "true");
    else if (k == "l1_vram_gb") prof.l1_vram_gb = std::stod(v);
    else if (k == "l2_ram_gb") prof.l2_ram_gb = std::stod(v);
    else if (k == "max_pinned_experts") prof.max_pinned_experts = std::stoi(v);
    else prof.extra[k] = v;
  }

  auto backend = autobrane::BackendRegistry::instance().create(prof);
  backend->load(prof, hw);
  for (int turn = 0; turn < turns; ++turn) {
    autobrane::Prompt p;
    p.raw_text = prompt_text;
    autobrane::GenerateParams gp;
    gp.max_new_tokens = max_tokens;
    gp.sampling.temperature = temperature;
    std::atomic<bool> cancel{false};
    const auto st = backend->generate(
        p, gp,
        [](const autobrane::TokenDelta& d) {
          std::cout << d.text << std::flush;
          return true;
        },
        cancel);
    std::cout << "\n--- [Turn " << (turn + 1) << "/" << turns << "] Prefill: " << st.prefill_tps()
              << " tok/s | Decode: " << st.decode_tps()
              << " tok/s (" << st.generated_tokens << " tok) ---\n";
  }
  backend->unload();
  return 0;
}
