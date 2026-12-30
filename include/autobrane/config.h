#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace autobrane {

struct ProfileConfig {
  std::string id;                   // "qwen4", "nemochonk", "deepseek", "muse", "inkling", "choir", "cascade"
  std::string family;               // Backend family identifier
  std::string display_name;         // Human-readable model name (e.g. "Qwen 4", "NVIDIA Nemotron Cascade 3")
  std::string model_id;             // Exposed OpenAI /v1/models ID
  std::string hf_repo_id;           // Optional HuggingFace repo for first-time download (e.g. nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
  std::filesystem::path model_dir;
  std::filesystem::path expert_pack_path;    // Optional NVFP4/OQ3/Hot-MXFP4 overlay
  std::filesystem::path draft_dir;           // Optional DFlash2 / DSpark draft checkpoint
  std::filesystem::path ablation_path;       // Optional inference ablation overlay
  std::filesystem::path es_overlay_path;     // Optional inference-only evolved overlay
  std::filesystem::path rs_lens_path;        // Optional mmap R-Lens/S-Lens .safetensors pack
  std::filesystem::path autobrane_pack_path; // Optional XBRN v1 pack
  std::filesystem::path space_pack_path;     // Optional SSPC v1 pack
  std::filesystem::path steering_dir;        // Directory of saved Affect/steering JSON vectors
  std::filesystem::path lora_path;           // Optional PEFT LoRA adapter dir or .safetensors
  float lora_scale = 1.0f;                   // Multiplier on top of PEFT alpha/r (0.0 = base bypass)
  std::string lora_mode = "runtime";         // "runtime" (live scale/hot-swap) | "merge" (0 B VRAM)
  std::string lora_dtype = "auto";           // "auto" (BF16 dense + FP8 MoE) | "fp8" | "bf16"

  // Hardware-agnostic optionality (dynamically gated on detected hardware)
  int preferred_primary_gpu = -1;   // -1 = auto-select primary GPU
  int preferred_sidecar_gpu = -1;   // -1 = auto-select secondary GPU if present
  bool enable_sidecar_kv = false;   // Optional secondary-GPU split-attention KV sidecar
  bool enable_sidecar_l1b = false;  // Optional secondary-GPU L1B remote expert cache
  std::vector<std::filesystem::path> nvme_stripe_dirs; // Optional multi-NVMe O_DIRECT striping paths

  // Memory & execution parameters
  int max_ctx = 65536;
  int prefill_chunk = 1024;
  int draft_ctx = 8192;
  double l1_vram_gb = 0.0;          // 0 = auto from primary GPU free VRAM - display guard
  double l2_ram_gb = 0.0;           // 0 = auto from host RAM - OS guard
  int max_pinned_experts = 0;
  int loop_passes = 0;              // 0 = checkpoint default
  int breath_len = 0;               // 0 = stock continuous loop; 3 = Macro-Breath 3-pass cycles
  float breath_beta = 0.0f;         // Macro-Breath Halpern/Mann bridge weight in [0, 1]
  int breath_mode = 0;              // 0 = Halpern (anchor B1_0), 1 = Mann (chain previous B1)
  float breath_alpha_id = 0.0f;     // Orthogonal complement passthrough (0.0 recommended)
  std::filesystem::path breath_bridge_path; // Optional saved .npz Procrustes bridge
  std::string kv_format = "auto";   // "auto", "bf16", "fp8", "k8v4", "q4", "tq4", "loopdelta", "selective", "selective_host"
  std::string experts_quant = "auto"; // "auto", "nvfp4", "mxfp4", "bf16", "oq3", "rtr"
  bool spine_fp8 = false;
  bool embed_cpu = true;
  bool enable_spec = true;
  bool enable_vision = true;
  bool auto_think = true;

  // Legacy compatibility routing & port aliasing
  int legacy_port = 0;              // Optional per-model loopback port (0 = disabled, e.g. 8013..8019)
  std::vector<std::string> provider_aliases;
  std::string tap_socket_path;      // e.g. "/tmp/autobrane-taps.sock" (shared or per-model)
  std::map<std::string, std::string> extra; // Backend-specific flags
};

struct HermesWatchConfig {
  bool enabled = false;
  std::filesystem::path home;       // Defaults to ~/.hermes
  double poll_interval_seconds = 0.5;
  bool unload_on_cloud = true;
  std::vector<std::string> ignore_session_sources = {
      "cron", "tool", "subagent", "delegation", "heartbeat", "kanban", "oneshot"
  };
};

struct AutobraneConfig {
  std::string host = "127.0.0.1";
  int port = 8010;                  // Unified master API + admin port
  bool start_unloaded = true;       // Boot HTTP API in 0 B VRAM standby
  bool auto_load = true;            // Auto-load target model on incoming inference/decision API calls
  bool auto_think = false;          // Default continuous 0-token decision Auto-Think router
  std::string startup_model;        // Optional model key to pre-load on boot when !start_unloaded
  bool force_unload = true;
  double unload_settle_seconds = 0.2;
  double display_vram_guard_gb = 1.5;
  double os_ram_guard_gb = 10.0;
  std::filesystem::path data_dir;   // Defaults to ~/.local/share/autobrane
  std::filesystem::path state_dir;  // Defaults to ~/.local/state/autobrane
  std::filesystem::path probe_dir;  // Concept probe banks (e.g. FHK-1000 / FHK-10K)
  std::filesystem::path xenobrane_dir; // Saved XBRN v2 bundles & trajectory caches
  std::filesystem::path lora_dir;      // Saved PEFT LoRA adapters (defaults to ~/.local/share/autobrane/loras)
  std::string tap_socket = "/tmp/autobrane-taps.sock";
  std::string tap_pub_socket = "/tmp/autobrane-taps-pub.sock";

  HermesWatchConfig hermes;
  std::vector<ProfileConfig> models;

  [[nodiscard]] const ProfileConfig* find_model(const std::string& key_or_alias) const;
  [[nodiscard]] ProfileConfig* find_model_mut(const std::string& key_or_alias);
};

std::filesystem::path default_config_path();
AutobraneConfig build_default_config();
AutobraneConfig load_or_create_config(const std::filesystem::path& path = {});
void save_config(const AutobraneConfig& cfg, const std::filesystem::path& path);

}  // namespace autobrane
