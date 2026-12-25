#include "autobrane/lora.h"

#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace autobrane {
namespace {

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::filesystem::path find_adapter_config_json(const std::filesystem::path& path) {
  if (path.empty()) return {};
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) {
    const auto cfg = path / "adapter_config.json";
    if (std::filesystem::exists(cfg, ec)) return cfg;
    return {};
  }
  if (path.has_parent_path()) {
    const auto cfg = path.parent_path() / "adapter_config.json";
    if (std::filesystem::exists(cfg, ec)) return cfg;
  }
  return {};
}

bool looks_like_lora_safetensors_file(const std::filesystem::path& p) {
  try {
    auto sf = SafetensorsFile::open(p);
    for (const auto& [name, _] : sf.tensors()) {
      if (name.find("lora_A") != std::string::npos || name.find("lora_B") != std::string::npos ||
          name.find("lora_a") != std::string::npos || name.find("lora_b") != std::string::npos) {
        return true;
      }
    }
  } catch (...) {
  }
  return false;
}

}  // namespace

float PeftLoraConfig::default_scaling() const noexcept {
  if (r <= 0) return 1.0f;
  const float eff_alpha = lora_alpha > 0.0f ? lora_alpha : static_cast<float>(r);
  if (use_rslora) {
    return eff_alpha / std::sqrt(static_cast<float>(r));
  }
  return eff_alpha / static_cast<float>(r);
}

float PeftLoraConfig::scaling_for(const std::string& module_key, int actual_rank) const noexcept {
  int eff_r = actual_rank > 0 ? actual_rank : r;
  float eff_alpha = lora_alpha;

  // Match PEFT pattern overrides (exact or suffix match on module_key)
  for (const auto& [pat, val] : rank_pattern) {
    if (!pat.empty() && (module_key == pat || ends_with(module_key, pat) ||
                         module_key.find(pat) != std::string::npos)) {
      if (val > 0) eff_r = val;
      break;
    }
  }
  for (const auto& [pat, val] : alpha_pattern) {
    if (!pat.empty() && (module_key == pat || ends_with(module_key, pat) ||
                         module_key.find(pat) != std::string::npos)) {
      eff_alpha = val;
      break;
    }
  }

  if (eff_r <= 0) return 1.0f;
  if (!from_config_json && eff_alpha <= 0.0f) return 1.0f;
  if (eff_alpha <= 0.0f) eff_alpha = static_cast<float>(eff_r);
  if (use_rslora) {
    return eff_alpha / std::sqrt(static_cast<float>(eff_r));
  }
  return eff_alpha / static_cast<float>(eff_r);
}

std::filesystem::path resolve_lora_weights_path(const std::filesystem::path& path) {
  if (path.empty()) return {};
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    throw std::runtime_error("LoRA path does not exist: " + path.string());
  }
  if (std::filesystem::is_regular_file(path, ec)) {
    return path;
  }
  if (std::filesystem::is_directory(path, ec)) {
    const auto standard = path / "adapter_model.safetensors";
    if (std::filesystem::exists(standard, ec)) return standard;
    const auto idx = path / "adapter_model.safetensors.index.json";
    if (std::filesystem::exists(idx, ec)) return path;
    // Fallback: pick the first .safetensors file inside the directory
    std::vector<std::filesystem::path> cands;
    for (const auto& ent : std::filesystem::directory_iterator(path, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
        cands.push_back(ent.path());
      }
    }
    std::sort(cands.begin(), cands.end());
    if (!cands.empty()) return cands.front();
  }
  throw std::runtime_error("No adapter_model.safetensors found in LoRA directory: " + path.string());
}

PeftLoraConfig parse_peft_lora_config(const std::filesystem::path& path) {
  PeftLoraConfig cfg;
  const auto cfg_path = find_adapter_config_json(path);
  if (cfg_path.empty()) return cfg;

  std::ifstream ifs(cfg_path);
  if (!ifs) return cfg;
  const auto j = nlohmann::json::parse(ifs);
  cfg.from_config_json = true;
  if (j.contains("peft_type") && j["peft_type"].is_string()) {
    cfg.peft_type = j["peft_type"].get<std::string>();
  }
  if (j.contains("base_model_name_or_path") && j["base_model_name_or_path"].is_string()) {
    cfg.base_model_name_or_path = j["base_model_name_or_path"].get<std::string>();
  }
  if (j.contains("r") && j["r"].is_number_integer()) {
    cfg.r = j["r"].get<int>();
  }
  if (j.contains("lora_alpha") && j["lora_alpha"].is_number()) {
    cfg.lora_alpha = j["lora_alpha"].get<float>();
  }
  if (j.contains("use_rslora") && j["use_rslora"].is_boolean()) {
    cfg.use_rslora = j["use_rslora"].get<bool>();
  }
  if (j.contains("fan_in_fan_out") && j["fan_in_fan_out"].is_boolean()) {
    cfg.fan_in_fan_out = j["fan_in_fan_out"].get<bool>();
  }
  if (j.contains("rank_pattern") && j["rank_pattern"].is_object()) {
    for (const auto& [k, v] : j["rank_pattern"].items()) {
      if (v.is_number_integer()) cfg.rank_pattern[k] = v.get<int>();
    }
  }
  if (j.contains("alpha_pattern") && j["alpha_pattern"].is_object()) {
    for (const auto& [k, v] : j["alpha_pattern"].items()) {
      if (v.is_number()) cfg.alpha_pattern[k] = v.get<float>();
    }
  }
  if (j.contains("target_modules")) {
    if (j["target_modules"].is_string()) {
      cfg.target_modules.push_back(j["target_modules"].get<std::string>());
    } else if (j["target_modules"].is_array()) {
      for (const auto& item : j["target_modules"]) {
        if (item.is_string()) cfg.target_modules.push_back(item.get<std::string>());
      }
    }
  }
  return cfg;
}

std::string infer_lora_model_family(const std::string& base_model,
                                    const std::vector<std::string>& tensor_names) {
  const std::string bm = to_lower_copy(base_model);
  if (bm.find("inkling") != std::string::npos || bm.find("squidling") != std::string::npos) {
    return "inkling";
  }
  if (bm.find("qwen") != std::string::npos) return "qwen4";
  if (bm.find("nemochonk") != std::string::npos || bm.find("mistral") != std::string::npos) {
    return "nemochonk";
  }
  if (bm.find("deepseek") != std::string::npos) return "deepseek_v4";
  if (bm.find("muse") != std::string::npos || bm.find("glimmer") != std::string::npos) {
    return "muse_glimmer";
  }
  if (bm.find("choir") != std::string::npos || bm.find("toroid") != std::string::npos) {
    return "choir";
  }
  if (bm.find("nemotron") != std::string::npos || bm.find("cascade") != std::string::npos) {
    return "nemotron_cascade";
  }

  for (const auto& n : tensor_names) {
    if (n.find("wq_du") != std::string::npos || n.find("wr_du") != std::string::npos ||
        n.find("wk_dv") != std::string::npos || n.find("wo_ud") != std::string::npos ||
        n.find("gate_attn") != std::string::npos) {
      return "inkling";
    }
    if (n.find("mixer.in_proj") != std::string::npos || n.find("mixer.out_proj") != std::string::npos) {
      return "nemotron_cascade";
    }
  }
  return {};
}

LoraDescriptor inspect_lora_adapter(const std::filesystem::path& path) {
  LoraDescriptor d;
  d.path = path;
  d.weights_path = resolve_lora_weights_path(path);

  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) {
    d.id = path.filename().string();
    d.name = d.id;
  } else {
    d.id = path.stem().string();
    d.name = d.id;
  }

  const PeftLoraConfig cfg = parse_peft_lora_config(path);
  d.has_config_json = cfg.from_config_json;
  d.base_model = cfg.base_model_name_or_path;
  d.rank = cfg.r;
  d.alpha = cfg.lora_alpha;
  d.use_rslora = cfg.use_rslora;

  std::vector<std::string> names;
  if (std::filesystem::is_regular_file(d.weights_path, ec)) {
    d.file_bytes = std::filesystem::file_size(d.weights_path, ec);
    auto sf = SafetensorsFile::open(d.weights_path);
    d.num_tensors = static_cast<int>(sf.tensors().size());
    names.reserve(sf.tensors().size());
    for (const auto& [name, t] : sf.tensors()) {
      names.push_back(name);
      if (name.find("experts") != std::string::npos) d.has_moe_adapters = true;
      if (d.rank <= 0 && name.find("lora_A") != std::string::npos) {
        if (t.shape.size() == 2) {
          d.rank = static_cast<int>(t.shape[0]);
        } else if (t.shape.size() == 3) {
          d.rank = static_cast<int>(t.shape[1]);
        }
      }
    }
  } else if (std::filesystem::is_directory(d.weights_path, ec)) {
    for (const auto& ent : std::filesystem::directory_iterator(d.weights_path, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
        d.file_bytes += ent.file_size(ec);
        auto sf = SafetensorsFile::open(ent.path());
        d.num_tensors += static_cast<int>(sf.tensors().size());
        for (const auto& [name, t] : sf.tensors()) {
          names.push_back(name);
          if (name.find("experts") != std::string::npos) d.has_moe_adapters = true;
          if (d.rank <= 0 && name.find("lora_A") != std::string::npos) {
            if (t.shape.size() == 2) d.rank = static_cast<int>(t.shape[0]);
            else if (t.shape.size() == 3) d.rank = static_cast<int>(t.shape[1]);
          }
        }
      }
    }
  }
  if (d.alpha <= 0.0f && d.rank > 0) d.alpha = static_cast<float>(d.rank);
  d.model_family = infer_lora_model_family(d.base_model, names);
  return d;
}

std::vector<LoraDescriptor> discover_lora_adapters(const std::vector<std::filesystem::path>& search_dirs) {
  std::vector<LoraDescriptor> out;
  std::set<std::string> seen_canonical;
  std::error_code ec;

  auto try_add = [&](const std::filesystem::path& cand) {
    const auto canon = std::filesystem::weakly_canonical(cand, ec).string();
    if (seen_canonical.count(canon)) return;
    try {
      auto desc = inspect_lora_adapter(cand);
      if (desc.num_tensors > 0) {
        seen_canonical.insert(canon);
        out.push_back(std::move(desc));
      }
    } catch (...) {
    }
  };

  for (const auto& root : search_dirs) {
    if (root.empty() || !std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
      continue;
    }
    // Check if root itself is an adapter directory
    if (std::filesystem::exists(root / "adapter_config.json", ec) ||
        std::filesystem::exists(root / "adapter_model.safetensors", ec)) {
      try_add(root);
    }
    for (const auto& ent : std::filesystem::directory_iterator(root, ec)) {
      const auto p = ent.path();
      if (ent.is_directory(ec)) {
        if (std::filesystem::exists(p / "adapter_config.json", ec) ||
            std::filesystem::exists(p / "adapter_model.safetensors", ec) ||
            std::filesystem::exists(p / "adapter_model.safetensors.index.json", ec)) {
          try_add(p);
        }
      } else if (ent.is_regular_file(ec) && p.extension() == ".safetensors") {
        if (looks_like_lora_safetensors_file(p)) {
          try_add(p);
        }
      }
    }
  }

  std::sort(out.begin(), out.end(), [](const LoraDescriptor& a, const LoraDescriptor& b) {
    return a.name < b.name;
  });
  return out;
}

}  // namespace autobrane
