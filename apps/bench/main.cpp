#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"

#include <atomic>
#include <iostream>

int main(int argc, char** argv) {
  std::string model_key;
  std::string prompt_text = "The capital of France is";
  int max_tokens = 64;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_key = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
  }

  autobrane::register_builtin_backends();
  auto cfg = autobrane::load_or_create_config();
  const auto hw = autobrane::probe_hardware();

  if (model_key.empty()) {
    std::cout << "Registered backend families:";
    for (const auto& f : autobrane::BackendRegistry::instance().families()) {
      std::cout << " " << f;
    }
    std::cout << "\nUsage: autobrane-bench --model <qwen4|nemochonk|deepseek|muse|inkling|braid|cascade> [--prompt ...] [--max-tokens 64]\n";
    return 0;
  }

  const auto* prof = cfg.find_model(model_key);
  if (!prof) {
    std::cerr << "Unknown model key: " << model_key << "\n";
    return 1;
  }

  auto backend = autobrane::BackendRegistry::instance().create(*prof);
  backend->load(*prof, hw);
  autobrane::Prompt p;
  p.raw_text = prompt_text;
  autobrane::GenerateParams gp;
  gp.max_new_tokens = max_tokens;
  gp.sampling.temperature = 0.0f;
  std::atomic<bool> cancel{false};
  const auto st = backend->generate(
      p, gp,
      [](const autobrane::TokenDelta& d) {
        std::cout << d.text << std::flush;
        return true;
      },
      cancel);
  std::cout << "\n--- Prefill: " << st.prefill_tps() << " tok/s | Decode: " << st.decode_tps()
            << " tok/s (" << st.generated_tokens << " tok) ---\n";
  backend->unload();
  return 0;
}
