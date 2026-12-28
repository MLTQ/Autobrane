#include "autobrane/backend.h"

#include <nlohmann/json.hpp>
#include <fstream>

namespace autobrane {

std::string detect_checkpoint_family(const std::filesystem::path& model_dir) {
  if (model_dir.empty() || !std::filesystem::exists(model_dir)) return {};

  // Mistral NemoChonk uses params.json
  const auto params_path = model_dir / "params.json";
  if (std::filesystem::exists(params_path)) {
    try {
      std::ifstream ifs(params_path);
      auto j = nlohmann::json::parse(ifs);
      if (j.contains("hybrid_layer_pattern") || j.contains("gdp") || j.contains("wide_residual")) {
        return "nemochonk";
      }
    } catch (...) {
    }
  }

  // DeepSeek-V4.1 quantized tier directories contain spine.safetensors + experts/
  if (std::filesystem::exists(model_dir / "spine.safetensors") &&
      std::filesystem::exists(model_dir / "experts")) {
    return "deepseek_v4";
  }

  const auto cfg_path = model_dir / "config.json";
  if (std::filesystem::exists(cfg_path)) {
    try {
      std::ifstream ifs(cfg_path);
      auto j = nlohmann::json::parse(ifs);
      const std::string mt = j.value("model_type", "");
      std::string arch;
      if (j.contains("architectures") && j["architectures"].is_array() && !j["architectures"].empty()) {
        arch = j["architectures"][0].get<std::string>();
      }
      if (mt == "nemotron_h" || arch == "NemotronHForCausalLM") return "nemotron_cascade";
      if (mt == "muse_glimmer" || arch.find("MuseGlimmer") != std::string::npos) return "muse_glimmer";
      if (mt.find("qwen4") != std::string::npos || arch.find("Qwen4") != std::string::npos ||
          j.contains("ple_layer_ids")) {
        return "qwen4";
      }
      if (mt.find("deepseek") != std::string::npos || arch.find("Deepseek") != std::string::npos) {
        return "deepseek_v4";
      }
      if (mt.find("inkling") != std::string::npos || arch.find("Inkling") != std::string::npos) {
        return "inkling";
      }
      if (j.contains("torus_arch") || j.contains("strand_k") || j.contains("attn_res")) {
        return "choir";
      }
      if (j.contains("config") && j["config"].is_object() && j.contains("vocab") &&
          j["vocab"].is_array() && j["config"].contains("period") &&
          j["config"].contains("width")) {
        return "daughter";
      }
    } catch (...) {
    }
  }
  return {};
}

BackendRegistry& BackendRegistry::instance() {
  static BackendRegistry reg;
  return reg;
}

void BackendRegistry::register_family(const std::string& family, BackendFactoryFn factory) {
  factories_[family] = std::move(factory);
}

bool BackendRegistry::has_family(const std::string& family) const {
  return factories_.find(family) != factories_.end();
}

std::vector<std::string> BackendRegistry::families() const {
  std::vector<std::string> out;
  out.reserve(factories_.size());
  for (const auto& [k, _] : factories_) out.push_back(k);
  return out;
}

std::unique_ptr<ModelBackend> BackendRegistry::create(const ProfileConfig& cfg) const {
  std::string fam = cfg.family;
  if (fam.empty()) fam = detect_checkpoint_family(cfg.model_dir);
  auto it = factories_.find(fam);
  if (it == factories_.end()) {
    throw std::runtime_error("Model backend family not compiled/registered: " + fam);
  }
  return it->second(cfg);
}

}  // namespace autobrane
