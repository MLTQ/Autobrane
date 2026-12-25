#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace autobrane {

enum class LoraMode : uint8_t {
  Runtime = 0,  // Unmerged FP8/BF16 side-branch; exact deltas + live scale slider / hot-swap
  Merge = 1,    // Load-time GPU merge into base weights; 0 B steady-state VRAM & 0% runtime overhead
};

enum class LoraStorageDtype : uint8_t {
  Auto = 0,  // Dense & shared MoE tensors in BF16; per-expert MoE tensors in per-row FP8 E4M3
  FP8 = 1,   // All runtime LoRA tensors in per-row FP8 E4M3 + FP32 row scale
  BF16 = 2,  // All runtime LoRA tensors in BF16
};

[[nodiscard]] inline std::string lora_mode_to_string(LoraMode m) {
  return m == LoraMode::Merge ? "merge" : "runtime";
}

[[nodiscard]] inline LoraMode parse_lora_mode(const std::string& s) {
  if (s == "merge" || s == "merged" || s == "baked") return LoraMode::Merge;
  return LoraMode::Runtime;
}

[[nodiscard]] inline std::string lora_dtype_to_string(LoraStorageDtype d) {
  switch (d) {
    case LoraStorageDtype::FP8: return "fp8";
    case LoraStorageDtype::BF16: return "bf16";
    default: return "auto";
  }
}

[[nodiscard]] inline LoraStorageDtype parse_lora_dtype(const std::string& s) {
  if (s == "fp8" || s == "e4m3") return LoraStorageDtype::FP8;
  if (s == "bf16" || s == "bfloat16") return LoraStorageDtype::BF16;
  return LoraStorageDtype::Auto;
}

// Parsed HuggingFace PEFT adapter_config.json (or synthesized fallback for raw .safetensors LoRAs).
struct PeftLoraConfig {
  std::string peft_type = "LORA";
  std::string base_model_name_or_path;
  int r = 0;
  float lora_alpha = 0.0f;
  bool use_rslora = false;
  bool fan_in_fan_out = false;
  std::map<std::string, int> rank_pattern;
  std::map<std::string, float> alpha_pattern;
  std::vector<std::string> target_modules;
  bool from_config_json = false;

  // Returns the PEFT intrinsic scale (alpha / r, or alpha / sqrt(r) if use_rslora).
  [[nodiscard]] float scaling_for(const std::string& module_key, int actual_rank) const noexcept;
  [[nodiscard]] float default_scaling() const noexcept;
};

// Lightweight metadata for a discovered local LoRA adapter (no weight bytes read).
struct LoraDescriptor {
  std::string id;
  std::string name;
  std::filesystem::path path;
  std::filesystem::path weights_path;
  std::string base_model;
  std::string model_family;  // "inkling", "qwen4", "nemochonk", "deepseek_v4", "muse_glimmer", "choir", "nemotron_cascade", or ""
  int rank = 0;
  float alpha = 0.0f;
  bool use_rslora = false;
  std::size_t file_bytes = 0;
  int num_tensors = 0;
  bool has_moe_adapters = false;
  bool has_config_json = false;
};

struct LoraLoadSpec {
  std::filesystem::path path;  // Empty => unload / clear LoRA
  float scale = 1.0f;          // User multiplier on top of PEFT alpha/r (0.0 => base model bypass)
  LoraMode mode = LoraMode::Runtime;
  LoraStorageDtype dtype = LoraStorageDtype::Auto;
};

struct LoraStatus {
  bool supported = false;
  bool loaded = false;
  bool active = false;  // loaded && |scale| > 1e-6
  std::string path;
  std::string name;
  std::string base_model;
  std::string mode = "runtime";
  std::string dtype = "auto";
  int rank = 0;
  float alpha = 0.0f;
  float peft_scaling = 1.0f;
  float scale = 1.0f;
  int num_attn_adapters = 0;
  int num_moe_adapters = 0;
  std::size_t vram_bytes = 0;
  double load_ms = 0.0;
  bool live_scale_supported = false;
  std::string error;
};

// Resolves a LoRA directory or .safetensors path to its primary weights path (file or directory with shards).
std::filesystem::path resolve_lora_weights_path(const std::filesystem::path& path);

// Parses adapter_config.json next to or inside `path` (falls back gracefully if absent).
PeftLoraConfig parse_peft_lora_config(const std::filesystem::path& path);

// Infers which Autobrane model family a LoRA targets from its base_model string and tensor names.
std::string infer_lora_model_family(const std::string& base_model,
                                    const std::vector<std::string>& tensor_names);

// Fast header-only inspection of a local PEFT LoRA adapter directory or .safetensors file.
LoraDescriptor inspect_lora_adapter(const std::filesystem::path& path);

// Scans one or more search directories for PEFT LoRA directories and standalone LoRA .safetensors files.
std::vector<LoraDescriptor> discover_lora_adapters(const std::vector<std::filesystem::path>& search_dirs);

}  // namespace autobrane
