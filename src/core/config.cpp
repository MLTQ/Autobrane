#include "autobrane/config.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>

namespace autobrane {

namespace {

std::filesystem::path expand_home(const std::string& raw) {
  if (raw.empty()) return {};
  if (raw[0] == '~') {
    const char* home = std::getenv("HOME");
    if (home) {
      if (raw.size() == 1) return std::filesystem::path(home);
      if (raw[1] == '/') return std::filesystem::path(home) / raw.substr(2);
    }
  }
  return std::filesystem::path(raw);
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::filesystem::path first_existing(std::initializer_list<std::filesystem::path> candidates) {
  for (const auto& p : candidates) {
    if (!p.empty() && std::filesystem::exists(p)) return p;
  }
  return {};
}

}  // namespace

std::filesystem::path default_config_path() {
  return expand_home("~/.config/autobrane/config.yaml");
}

const ProfileConfig* AutobraneConfig::find_model(const std::string& key_or_alias) const {
  const std::string q = to_lower(key_or_alias);
  for (const auto& m : models) {
    if (to_lower(m.id) == q || to_lower(m.model_id) == q || to_lower(m.family) == q) return &m;
    for (const auto& a : m.provider_aliases) {
      if (to_lower(a) == q) return &m;
    }
  }
  return nullptr;
}

ProfileConfig* AutobraneConfig::find_model_mut(const std::string& key_or_alias) {
  return const_cast<ProfileConfig*>(
      static_cast<const AutobraneConfig*>(this)->find_model(key_or_alias));
}

AutobraneConfig build_default_config() {
  AutobraneConfig cfg;
  const auto home = expand_home("~");
  cfg.data_dir = home / ".local/share/autobrane";
  cfg.state_dir = home / ".local/state/autobrane";
  cfg.xenobrane_dir = cfg.data_dir / "xenobrane";
  cfg.lora_dir = cfg.data_dir / "loras";
  const char* env_probe_dir = std::getenv("AUTOBRANE_PROBE_DIR");
  cfg.probe_dir = first_existing({
      env_probe_dir ? expand_home(env_probe_dir) : std::filesystem::path{},
      cfg.data_dir / "probes",
      std::filesystem::current_path() / "data/probes",
      std::filesystem::path("/usr/share/autobrane/probes"),
      home / "Code/Autobrane/data/probes",
      home / "Code/Xenobrane/data/probes",
  });
  if (cfg.probe_dir.empty()) cfg.probe_dir = cfg.data_dir / "probes";
  cfg.hermes.home = home / ".hermes";
  cfg.hermes.enabled = std::filesystem::exists(cfg.hermes.home);

  // 1. Qwen 4 (qwen4)
  {
    ProfileConfig m;
    m.id = "qwen4";
    m.family = "qwen4";
    m.display_name = "Qwen 4";
    m.model_id = "Qwen4-35B-A3B-NVFP4-Abliterated";
    m.model_dir = first_existing({
        cfg.data_dir / "models/Qwen4-35B-A3B-NVFP4-Abliterated",
        home / "Code/Qwunner/models/Qwen4-35B-A3B-NVFP4-Abliterated",
    });
    m.expert_pack_path = first_existing({
        home / "Code/Qwunner/models/Qwen4-35B-A3B-Abliterated-OQ3-experts.safetensors",
    });
    m.draft_dir = first_existing({
        home / "Code/Qwunner/models/Qwen4-35B-A3B-Dflash2",
    });
    m.rs_lens_path = first_existing({
        home / "Code/Qwunner/results/neuron_lens/qwen4_35b_rs_lens.safetensors",
    });
    m.autobrane_pack_path = first_existing({
        cfg.data_dir / "xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "autobrane/qwen4-fhk-10000-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k-autobrane.bin",
        home / "Code/Qwunner/results/xenobrane/qwen4-35b-fhk-10k-6L-xenobrane.bin",
        home / "Code/Qwunner/results/xenobrane/qwen4-35b-fhk-xenobrane.bin",
    });
    m.space_pack_path = first_existing({
        home / "Code/Qwunner/results/space/qwen4-35b-a3b-nvfp4-abliterated-space.bin",
    });
    m.steering_dir = cfg.data_dir / "steering/qwen4";
    m.max_ctx = 65536;
    m.kv_format = "k8v4";
    m.experts_quant = "oq3";
    m.enable_sidecar_kv = true;  // Auto-ignored if no secondary GPU is present
    m.legacy_port = 8014;
    m.provider_aliases = {"qwen4", "qwunner", "custom:qwunner", "custom:qwen4"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 2. Mistral NemoChonk (nemochonk)
  {
    ProfileConfig m;
    m.id = "nemochonk";
    m.family = "nemochonk";
    m.display_name = "Mistral NemoChonk";
    m.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    m.model_dir = first_existing({
        cfg.data_dir / "models/NemoChonk-Nano-95B-A7B-Preview",
        home / "Code/LeChatonFat/models/NemoChonk-Nano-95B-A7B-Preview",
    });
    m.autobrane_pack_path = first_existing({
        cfg.data_dir / "xenobrane/autobrane_packs/nemochonk-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "autobrane/nemochonk-fhk-10000-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/nemochonk-frontier_xenobrane_10k-autobrane.bin",
        home / "Code/LeChatonFat/results/xenobrane/nemochonk-nano-95b-fhk-10k-xenobrane.bin",
        home / "Code/LeChatonFat/results/xenobrane/nemochonk-nano-95b-fhk-xenobrane.bin",
    });
    m.space_pack_path = first_existing({
        home / "Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin",
    });
    m.steering_dir = first_existing({
        home / "Code/LeChatonFat/results/steering",
    });
    if (m.steering_dir.empty()) m.steering_dir = cfg.data_dir / "steering/nemochonk";
    m.max_ctx = 32768;
    m.spine_fp8 = true;
    m.kv_format = "fp8";
    m.experts_quant = "mxfp4";
    m.l2_ram_gb = 28.0;
    m.legacy_port = 8017;
    m.provider_aliases = {"nemochonk", "lechaton", "custom:lechaton", "lechatonfat", "custom:lechatonfat"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 3. DeepSeek-V4.1 (deepseek)
  {
    ProfileConfig m;
    m.id = "deepseek";
    m.family = "deepseek_v4";
    m.display_name = "DeepSeek-V4.1";
    m.model_id = "deepseek-v4.1-flash";
    m.model_dir = first_existing({
        cfg.data_dir / "models/deepseek-v41-tier5",
        home / "Code/Whalord/models/deepseek-v41-tier5",
    });
    m.expert_pack_path = first_existing({
        home / "Code/Whalord/models/deepseek-v41-hot-mxfp4/hot_mxfp4_overlay.json",
    });
    m.autobrane_pack_path = first_existing({
        cfg.data_dir / "xenobrane/autobrane_packs/deepseek-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "autobrane/deepseek-fhk-10000-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/deepseek-frontier_xenobrane_10k-autobrane.bin",
        home / "Code/Whalord/results/xenobrane/deepseek-v41-fhk-10k-xenobrane.bin",
        home / "Code/Whalord/results/xenobrane/deepseek-v41-fhk-1k-xenobrane.bin",
    });
    m.space_pack_path = first_existing({
        home / "Code/Whalord/results/space/deepseek-v41-tier5-space.bin",
    });
    m.steering_dir = cfg.data_dir / "steering/deepseek";
    m.max_ctx = 1048576;
    m.l1_vram_gb = 16.5;
    m.l2_ram_gb = 32.0;
    m.max_pinned_experts = 512;
    m.enable_sidecar_kv = true;
    m.enable_sidecar_l1b = true;
    m.experts_quant = "rtr";
    m.legacy_port = 8015;
    m.provider_aliases = {"deepseek", "whalord", "custom:whalord", "tier5_pure_lru_rtr2p5"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 4. Meta Muse Glimmer 1.5 (muse)
  {
    ProfileConfig m;
    m.id = "muse";
    m.family = "muse_glimmer";
    m.display_name = "Meta Muse Glimmer 1.5";
    m.model_id = "Muse-Glimmer-1.5-30B-INT4";
    m.model_dir = first_existing({
        cfg.data_dir / "models/Muse-Glimmer-1.5-30B-INT4",
        home / "Code/Mask/models/Muse-Glimmer-1.5-30B-INT4",
    });
    m.draft_dir = first_existing({
        home / "Code/Mask/models/Muse-Glimmer-1.5-30B-INT4-assistant",
    });
    m.autobrane_pack_path = first_existing({
        cfg.data_dir / "xenobrane/autobrane_packs/muse-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "autobrane/muse-fhk-10000-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/muse-frontier_xenobrane_10k-autobrane.bin",
        home / "Code/Mask/results/xenobrane/muse-glimmer-1-5-fhk-10k-xenobrane.bin",
    });
    m.space_pack_path = first_existing({
        cfg.data_dir / "space/muse-glimmer-space.bin",
        home / "Code/Mask/results/space/muse-glimmer-space.bin",
    });
    if (m.space_pack_path.empty()) m.space_pack_path = cfg.data_dir / "space/muse-glimmer-space.bin";
    m.steering_dir = cfg.data_dir / "steering/muse";
    m.max_ctx = 131072;
    m.kv_format = "q4";
    m.experts_quant = "frac_q4";
    m.embed_cpu = true;
    m.legacy_port = 8018;
    m.provider_aliases = {"muse", "mask", "custom:mask", "custom:muse"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 5. Inkling-2 (inkling)
  {
    ProfileConfig m;
    m.id = "inkling";
    m.family = "inkling";
    m.display_name = "Inkling-2";
    m.model_id = "inkling-2-mini-abliterated";
    m.model_dir = first_existing({
        cfg.data_dir / "models/Inkling-2-Mini",
        home / "Code/Squidling/models/Inkling-2-Mini",
    });
    m.ablation_path = first_existing({
        home / "Code/Squidling/models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors",
    });
    m.es_overlay_path = first_existing({
        home / "Code/Squidling/es_runs/rsi_v3/squidling_rsi_v3_best.safetensors",
    });
    m.autobrane_pack_path = first_existing({
        cfg.data_dir / "xenobrane/autobrane_packs/inkling-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "autobrane/inkling-fhk-10000-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/inkling-frontier_xenobrane_10k-autobrane.bin",
        home / "Code/Squidling/results/xenobrane/inkling-2-mini-fhk-10k-xenobrane.bin",
        home / "Code/Squidling/results/xenobrane/inkling-2-mini-fhk-1k-xenobrane.bin",
    });
    m.space_pack_path = first_existing({
        cfg.data_dir / "space/inkling2-space.bin",
        home / "Code/Squidling/lenses/space/inkling2-space.bin",
    });
    if (m.space_pack_path.empty()) m.space_pack_path = cfg.data_dir / "space/inkling2-space.bin";
    m.steering_dir = first_existing({
        home / "Code/Squidling/steering",
    });
    if (m.steering_dir.empty()) m.steering_dir = cfg.data_dir / "steering/inkling";
    m.max_ctx = 131072;
    m.loop_passes = 3;
    m.kv_format = "loopdelta";
    m.experts_quant = "nvfp4";
    m.spine_fp8 = true;
    m.embed_cpu = true;
    m.legacy_port = 8013;
    m.provider_aliases = {"inkling", "squidling", "custom:squidling", "custom:inkling"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 6. Choir / Kotodama Toroid (choir)
  {
    ProfileConfig m;
    m.id = "choir";
    m.family = "choir";
    m.display_name = "Choir-1.15B Toroid";
    m.model_id = "choir-1.15b-muses-chat";
    m.model_dir = first_existing({
        cfg.data_dir / "models/choir-1.15b-chat-muses",
        home / "Code/Choir/checkpoints/choir-1.15b-chat-muses",
        home / "Code/Choir/checkpoints/choir-1.15b-final",
        cfg.data_dir / "models/choir-520m-chat",
        cfg.data_dir / "models/choir",
        home / "Code/Choir/checkpoints/choir-520m-chat",
        home / "Code/Choir/checkpoints/choir-520m-base-80k",
    });
    m.autobrane_pack_path = first_existing({
        home / "Code/Choir/results/xenobrane/choir-1.15b-strand-11sheet-fhk-10k-256d-autobrane.bin",
        home / "Code/Choir/results/xenobrane/choir-1.15b-choir-10sheet-fhk-10k-256d-autobrane.bin",
        home / "Code/Choir/results/xenobrane/choir-1.15b-chat-muses-fhk-10k-256d-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/choir-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/choir-fhk-10k-autobrane.bin",
        cfg.data_dir / "autobrane/choir-fhk-10000-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/choir-frontier_xenobrane_10k-autobrane.bin",
        home / "Code/Choir/results/xenobrane/choir-520m-chat-fhk-10k-xenobrane.bin",
        home / "Code/Choir/results/xenobrane/choir-520m-fhk-10k-xenobrane.bin",
    });
    m.space_pack_path = first_existing({
        cfg.data_dir / "space/choir-520m-space.bin",
        home / "Code/Choir/results/space/choir-520m-space.bin",
    });
    if (m.space_pack_path.empty()) m.space_pack_path = cfg.data_dir / "space/choir-520m-space.bin";
    m.steering_dir = cfg.data_dir / "steering/choir";
    m.max_ctx = 4096;
    m.loop_passes = 4;
    m.kv_format = "bf16";
    m.experts_quant = "bf16";
    m.legacy_port = 8011;
    m.provider_aliases = {"choir", "braid", "kotodama", "toroid", "custom:choir", "custom:braid"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 7. NVIDIA Nemotron Cascade 3 (cascade)
  {
    ProfileConfig m;
    m.id = "cascade";
    m.family = "nemotron_cascade";
    m.display_name = "NVIDIA Nemotron Cascade 3";
    m.model_id = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B";
    m.hf_repo_id = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B";
    m.model_dir = cfg.data_dir / "models/Nemotron-Labs-Cascade-3-30B-A3B";
    m.expert_pack_path = m.model_dir / "experts_nvfp4.safetensors";
    m.autobrane_pack_path = first_existing({
        cfg.data_dir / "xenobrane/autobrane_packs/cascade-frontier_xenobrane_10k_256d-autobrane.bin",
        cfg.data_dir / "autobrane/cascade-fhk-10000-autobrane.bin",
        cfg.data_dir / "autobrane/cascade-3-30b-fhk-10k-autobrane.bin",
        cfg.data_dir / "xenobrane/autobrane_packs/cascade-frontier_xenobrane_10k-autobrane.bin",
    });
    if (m.autobrane_pack_path.empty())
      m.autobrane_pack_path = cfg.data_dir / "autobrane/cascade-fhk-10000-autobrane.bin";
    m.space_pack_path = cfg.data_dir / "space/cascade-3-30b-space.bin";
    m.steering_dir = cfg.data_dir / "steering/cascade";
    m.max_ctx = 131072;
    m.kv_format = "fp8";
    m.experts_quant = "nvfp4";  // Native first-time GPU pack (~15.5 GB -> resident on 24 GB+ GPU!)
    m.embed_cpu = true;
    m.legacy_port = 8019;
    m.provider_aliases = {"cascade", "nemotron", "nemotron-cascade", "custom:cascade"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  // 8. Daughter (EIM-1) (daughter)
  {
    ProfileConfig m;
    m.id = "daughter";
    m.family = "daughter";
    m.display_name = "Daughter (EIM-1)";
    m.model_id = "Sauers/daughter-eim1";
    m.hf_repo_id = "Sauers/daughter-eim1";
    m.model_dir = cfg.data_dir / "models/daughter-eim1";
    m.autobrane_pack_path = cfg.data_dir / "autobrane/daughter-fhk-10000-autobrane.bin";
    m.space_pack_path = cfg.data_dir / "space/daughter-eim1-space.bin";
    m.steering_dir = cfg.data_dir / "steering/daughter";
    m.max_ctx = 128;
    m.kv_format = "fp64";
    m.experts_quant = "fp32";
    m.legacy_port = 8020;
    m.provider_aliases = {"daughter", "daughter-eim1", "eim1", "custom:daughter"};
    m.tap_socket_path = cfg.tap_socket;
    cfg.models.push_back(std::move(m));
  }

  return cfg;
}

AutobraneConfig load_or_create_config(const std::filesystem::path& path) {
  const auto cfg_path = path.empty() ? default_config_path() : path;
  AutobraneConfig cfg = build_default_config();

  if (!std::filesystem::exists(cfg_path)) {
    // Auto-import optional stripe dirs / Hermes settings from legacy vram-swap-proxy config if present.
    const auto legacy_cfg = expand_home("~/.config/vram-swap-proxy/config.yaml");
    if (std::filesystem::exists(legacy_cfg)) {
      try {
        YAML::Node leg = YAML::LoadFile(legacy_cfg.string());
        if (leg["admin_port"]) cfg.port = leg["admin_port"].as<int>(8010);
        if (leg["force_unload"]) cfg.force_unload = leg["force_unload"].as<bool>(true);
        if (leg["unload_on_cloud"]) cfg.hermes.unload_on_cloud = leg["unload_on_cloud"].as<bool>(true);
        if (leg["unload_settle_seconds"]) {
          cfg.unload_settle_seconds = leg["unload_settle_seconds"].as<double>(0.2);
        }
        if (auto bks = leg["backends"]; bks && bks.IsMap()) {
          if (auto wh = bks["whalord"]; wh && wh["launch"] && wh["launch"]["command"]) {
            const auto cmd = wh["launch"]["command"].as<std::vector<std::string>>();
            for (std::size_t i = 0; i + 1 < cmd.size(); ++i) {
              if (cmd[i] == "--stripe-dir") {
                if (auto* dm = cfg.find_model_mut("deepseek")) {
                  dm->nvme_stripe_dirs.push_back(expand_home(cmd[i + 1]));
                }
              }
            }
          }
        }
      } catch (...) {
      }
    }
    try {
      save_config(cfg, cfg_path);
    } catch (...) {
    }
    return cfg;
  }

  YAML::Node root = YAML::LoadFile(cfg_path.string());
  if (root["host"]) cfg.host = root["host"].as<std::string>(cfg.host);
  if (root["port"]) cfg.port = root["port"].as<int>(cfg.port);
  if (root["start_unloaded"]) cfg.start_unloaded = root["start_unloaded"].as<bool>(cfg.start_unloaded);
  if (root["auto_load"]) cfg.auto_load = root["auto_load"].as<bool>(cfg.auto_load);
  if (root["auto_think"]) cfg.auto_think = root["auto_think"].as<bool>(cfg.auto_think);
  if (root["startup_model"]) cfg.startup_model = root["startup_model"].as<std::string>(cfg.startup_model);
  if (root["force_unload"]) cfg.force_unload = root["force_unload"].as<bool>(cfg.force_unload);
  if (root["unload_settle_seconds"])
    cfg.unload_settle_seconds = root["unload_settle_seconds"].as<double>(cfg.unload_settle_seconds);
  if (root["display_vram_guard_gb"])
    cfg.display_vram_guard_gb = root["display_vram_guard_gb"].as<double>(cfg.display_vram_guard_gb);
  if (root["os_ram_guard_gb"])
    cfg.os_ram_guard_gb = root["os_ram_guard_gb"].as<double>(cfg.os_ram_guard_gb);
  if (root["data_dir"]) cfg.data_dir = expand_home(root["data_dir"].as<std::string>());
  if (root["state_dir"]) cfg.state_dir = expand_home(root["state_dir"].as<std::string>());
  if (root["probe_dir"]) cfg.probe_dir = expand_home(root["probe_dir"].as<std::string>());
  if (root["xenobrane_dir"]) cfg.xenobrane_dir = expand_home(root["xenobrane_dir"].as<std::string>());
  if (root["lora_dir"]) cfg.lora_dir = expand_home(root["lora_dir"].as<std::string>());
  if (cfg.lora_dir.empty()) cfg.lora_dir = cfg.data_dir / "loras";
  if (root["tap_socket"]) cfg.tap_socket = root["tap_socket"].as<std::string>();
  if (root["tap_pub_socket"]) cfg.tap_pub_socket = root["tap_pub_socket"].as<std::string>();

  if (auto h = root["hermes"]; h && h.IsMap()) {
    if (h["enabled"]) cfg.hermes.enabled = h["enabled"].as<bool>(true);
    if (h["home"]) cfg.hermes.home = expand_home(h["home"].as<std::string>());
    if (h["poll_interval_seconds"])
      cfg.hermes.poll_interval_seconds = std::max(0.2, h["poll_interval_seconds"].as<double>(0.5));
    if (h["unload_on_cloud"]) cfg.hermes.unload_on_cloud = h["unload_on_cloud"].as<bool>(true);
    if (h["ignore_session_sources"] && h["ignore_session_sources"].IsSequence()) {
      cfg.hermes.ignore_session_sources = h["ignore_session_sources"].as<std::vector<std::string>>();
    }
  }

  if (auto ms = root["models"]; ms && ms.IsSequence()) {
    const AutobraneConfig defaults = build_default_config();
    cfg.models.clear();
    for (const auto& n : ms) {
      ProfileConfig m;
      m.id = n["id"].as<std::string>("");
      const ProfileConfig* def_m = defaults.find_model(m.id);
      m.family = n["family"].as<std::string>("");
      m.display_name = n["display_name"].as<std::string>(m.id);
      m.model_id = n["model_id"].as<std::string>(m.id);
      m.hf_repo_id = n["hf_repo_id"].as<std::string>("");
      if (n["model_dir"]) m.model_dir = expand_home(n["model_dir"].as<std::string>());
      if (n["expert_pack_path"]) m.expert_pack_path = expand_home(n["expert_pack_path"].as<std::string>());
      if (n["draft_dir"]) m.draft_dir = expand_home(n["draft_dir"].as<std::string>());
      if (n["ablation_path"]) m.ablation_path = expand_home(n["ablation_path"].as<std::string>());
      if (n["es_overlay_path"]) m.es_overlay_path = expand_home(n["es_overlay_path"].as<std::string>());
      if (n["rs_lens_path"]) m.rs_lens_path = expand_home(n["rs_lens_path"].as<std::string>());
      if (n["autobrane_pack_path"])
        m.autobrane_pack_path = expand_home(n["autobrane_pack_path"].as<std::string>());
      if (n["space_pack_path"]) m.space_pack_path = expand_home(n["space_pack_path"].as<std::string>());
      if (n["steering_dir"]) m.steering_dir = expand_home(n["steering_dir"].as<std::string>());
      if (n["lora_path"]) m.lora_path = expand_home(n["lora_path"].as<std::string>());
      if (n["lora_scale"]) m.lora_scale = n["lora_scale"].as<float>(1.0f);
      if (n["lora_mode"]) m.lora_mode = n["lora_mode"].as<std::string>("runtime");
      if (n["lora_dtype"]) m.lora_dtype = n["lora_dtype"].as<std::string>("auto");
      // Backfill newly discovered default packs/steering dirs if absent in an older config.yaml
      if (def_m) {
        if (m.space_pack_path.empty() || !std::filesystem::exists(m.space_pack_path)) {
          if (!def_m->space_pack_path.empty() &&
              (m.space_pack_path.empty() || std::filesystem::exists(def_m->space_pack_path))) {
            m.space_pack_path = def_m->space_pack_path;
          }
        }
        if (m.autobrane_pack_path.empty() && !def_m->autobrane_pack_path.empty()) {
          m.autobrane_pack_path = def_m->autobrane_pack_path;
        }
        if ((m.steering_dir.empty() || !std::filesystem::exists(m.steering_dir)) &&
            !def_m->steering_dir.empty() &&
            (m.steering_dir.empty() || std::filesystem::exists(def_m->steering_dir))) {
          m.steering_dir = def_m->steering_dir;
        }
      }
      if (m.steering_dir.empty() && !m.id.empty()) {
        m.steering_dir = cfg.data_dir / "steering" / m.id;
      }
      m.preferred_primary_gpu = n["preferred_primary_gpu"].as<int>(-1);
      m.preferred_sidecar_gpu = n["preferred_sidecar_gpu"].as<int>(-1);
      m.enable_sidecar_kv = n["enable_sidecar_kv"].as<bool>(false);
      m.enable_sidecar_l1b = n["enable_sidecar_l1b"].as<bool>(false);
      if (n["nvme_stripe_dirs"] && n["nvme_stripe_dirs"].IsSequence()) {
        for (const auto& sd : n["nvme_stripe_dirs"]) {
          m.nvme_stripe_dirs.push_back(expand_home(sd.as<std::string>()));
        }
      }
      m.max_ctx = n["max_ctx"].as<int>(65536);
      m.prefill_chunk = n["prefill_chunk"].as<int>(1024);
      m.draft_ctx = n["draft_ctx"].as<int>(8192);
      m.l1_vram_gb = n["l1_vram_gb"].as<double>(0.0);
      m.l2_ram_gb = n["l2_ram_gb"].as<double>(0.0);
      m.max_pinned_experts = n["max_pinned_experts"].as<int>(0);
      m.loop_passes = n["loop_passes"].as<int>(0);
      m.breath_len = n["breath_len"].as<int>(0);
      m.breath_beta = n["breath_beta"].as<float>(0.0f);
      m.breath_mode = n["breath_mode"].as<int>(0);
      m.breath_alpha_id = n["breath_alpha_id"].as<float>(0.0f);
      if (n["breath_bridge_path"] && !n["breath_bridge_path"].IsNull()) {
        const auto s = n["breath_bridge_path"].as<std::string>("");
        if (!s.empty()) m.breath_bridge_path = expand_home(s);
      }
      m.kv_format = n["kv_format"].as<std::string>("auto");
      m.experts_quant = n["experts_quant"].as<std::string>("auto");
      m.spine_fp8 = n["spine_fp8"].as<bool>(false);
      m.embed_cpu = n["embed_cpu"].as<bool>(true);
      m.enable_spec = n["enable_spec"].as<bool>(true);
      m.enable_vision = n["enable_vision"].as<bool>(true);
      m.auto_think = n["auto_think"].as<bool>(true);
      m.legacy_port = n["legacy_port"].as<int>(0);
      if (n["provider_aliases"] && n["provider_aliases"].IsSequence()) {
        m.provider_aliases = n["provider_aliases"].as<std::vector<std::string>>();
      }
      m.tap_socket_path = n["tap_socket_path"].as<std::string>(cfg.tap_socket);
      if (n["extra"] && n["extra"].IsMap()) {
        for (const auto& kv : n["extra"]) {
          m.extra[kv.first.as<std::string>()] = kv.second.as<std::string>();
        }
      }
      cfg.models.push_back(std::move(m));
    }
  }
  return cfg;
}

void save_config(const AutobraneConfig& cfg, const std::filesystem::path& path) {
  const auto target = path.empty() ? default_config_path() : path;
  if (target.has_parent_path()) {
    std::filesystem::create_directories(target.parent_path());
  }

  YAML::Emitter out;
  out << YAML::BeginMap;
  out << YAML::Key << "host" << YAML::Value << cfg.host;
  out << YAML::Key << "port" << YAML::Value << cfg.port;
  out << YAML::Key << "start_unloaded" << YAML::Value << cfg.start_unloaded;
  out << YAML::Key << "auto_load" << YAML::Value << cfg.auto_load;
  out << YAML::Key << "auto_think" << YAML::Value << cfg.auto_think;
  if (!cfg.startup_model.empty()) {
    out << YAML::Key << "startup_model" << YAML::Value << cfg.startup_model;
  }
  out << YAML::Key << "force_unload" << YAML::Value << cfg.force_unload;
  out << YAML::Key << "unload_settle_seconds" << YAML::Value << cfg.unload_settle_seconds;
  out << YAML::Key << "display_vram_guard_gb" << YAML::Value << cfg.display_vram_guard_gb;
  out << YAML::Key << "os_ram_guard_gb" << YAML::Value << cfg.os_ram_guard_gb;
  out << YAML::Key << "data_dir" << YAML::Value << cfg.data_dir.string();
  out << YAML::Key << "state_dir" << YAML::Value << cfg.state_dir.string();
  out << YAML::Key << "probe_dir" << YAML::Value << cfg.probe_dir.string();
  out << YAML::Key << "xenobrane_dir" << YAML::Value << cfg.xenobrane_dir.string();
  if (!cfg.lora_dir.empty()) {
    out << YAML::Key << "lora_dir" << YAML::Value << cfg.lora_dir.string();
  }
  out << YAML::Key << "tap_socket" << YAML::Value << cfg.tap_socket;
  out << YAML::Key << "tap_pub_socket" << YAML::Value << cfg.tap_pub_socket;

  out << YAML::Key << "hermes" << YAML::Value << YAML::BeginMap;
  out << YAML::Key << "enabled" << YAML::Value << cfg.hermes.enabled;
  out << YAML::Key << "home" << YAML::Value << cfg.hermes.home.string();
  out << YAML::Key << "poll_interval_seconds" << YAML::Value << cfg.hermes.poll_interval_seconds;
  out << YAML::Key << "unload_on_cloud" << YAML::Value << cfg.hermes.unload_on_cloud;
  out << YAML::Key << "ignore_session_sources" << YAML::Value << cfg.hermes.ignore_session_sources;
  out << YAML::EndMap;

  out << YAML::Key << "models" << YAML::Value << YAML::BeginSeq;
  for (const auto& m : cfg.models) {
    out << YAML::BeginMap;
    out << YAML::Key << "id" << YAML::Value << m.id;
    out << YAML::Key << "family" << YAML::Value << m.family;
    out << YAML::Key << "display_name" << YAML::Value << m.display_name;
    out << YAML::Key << "model_id" << YAML::Value << m.model_id;
    if (!m.hf_repo_id.empty()) out << YAML::Key << "hf_repo_id" << YAML::Value << m.hf_repo_id;
    out << YAML::Key << "model_dir" << YAML::Value << m.model_dir.string();
    if (!m.expert_pack_path.empty())
      out << YAML::Key << "expert_pack_path" << YAML::Value << m.expert_pack_path.string();
    if (!m.draft_dir.empty()) out << YAML::Key << "draft_dir" << YAML::Value << m.draft_dir.string();
    if (!m.ablation_path.empty())
      out << YAML::Key << "ablation_path" << YAML::Value << m.ablation_path.string();
    if (!m.es_overlay_path.empty())
      out << YAML::Key << "es_overlay_path" << YAML::Value << m.es_overlay_path.string();
    if (!m.rs_lens_path.empty())
      out << YAML::Key << "rs_lens_path" << YAML::Value << m.rs_lens_path.string();
    if (!m.autobrane_pack_path.empty())
      out << YAML::Key << "autobrane_pack_path" << YAML::Value << m.autobrane_pack_path.string();
    if (!m.space_pack_path.empty())
      out << YAML::Key << "space_pack_path" << YAML::Value << m.space_pack_path.string();
    if (!m.steering_dir.empty())
      out << YAML::Key << "steering_dir" << YAML::Value << m.steering_dir.string();
    if (!m.lora_path.empty())
      out << YAML::Key << "lora_path" << YAML::Value << m.lora_path.string();
    if (!m.lora_path.empty() || std::abs(m.lora_scale - 1.0f) > 1e-5f || m.lora_mode != "runtime" ||
        m.lora_dtype != "auto") {
      out << YAML::Key << "lora_scale" << YAML::Value << m.lora_scale;
      out << YAML::Key << "lora_mode" << YAML::Value << m.lora_mode;
      out << YAML::Key << "lora_dtype" << YAML::Value << m.lora_dtype;
    }
    out << YAML::Key << "preferred_primary_gpu" << YAML::Value << m.preferred_primary_gpu;
    out << YAML::Key << "preferred_sidecar_gpu" << YAML::Value << m.preferred_sidecar_gpu;
    out << YAML::Key << "enable_sidecar_kv" << YAML::Value << m.enable_sidecar_kv;
    out << YAML::Key << "enable_sidecar_l1b" << YAML::Value << m.enable_sidecar_l1b;
    if (!m.nvme_stripe_dirs.empty()) {
      out << YAML::Key << "nvme_stripe_dirs" << YAML::Value << YAML::BeginSeq;
      for (const auto& sd : m.nvme_stripe_dirs) out << sd.string();
      out << YAML::EndSeq;
    }
    out << YAML::Key << "max_ctx" << YAML::Value << m.max_ctx;
    out << YAML::Key << "prefill_chunk" << YAML::Value << m.prefill_chunk;
    out << YAML::Key << "draft_ctx" << YAML::Value << m.draft_ctx;
    out << YAML::Key << "l1_vram_gb" << YAML::Value << m.l1_vram_gb;
    out << YAML::Key << "l2_ram_gb" << YAML::Value << m.l2_ram_gb;
    out << YAML::Key << "max_pinned_experts" << YAML::Value << m.max_pinned_experts;
    out << YAML::Key << "loop_passes" << YAML::Value << m.loop_passes;
    if (m.breath_len > 0 || m.breath_beta > 0.0f || m.breath_mode != 0 || !m.breath_bridge_path.empty()) {
      out << YAML::Key << "breath_len" << YAML::Value << m.breath_len;
      out << YAML::Key << "breath_beta" << YAML::Value << m.breath_beta;
      out << YAML::Key << "breath_mode" << YAML::Value << m.breath_mode;
      out << YAML::Key << "breath_alpha_id" << YAML::Value << m.breath_alpha_id;
      if (!m.breath_bridge_path.empty()) {
        out << YAML::Key << "breath_bridge_path" << YAML::Value << m.breath_bridge_path.string();
      }
    }
    out << YAML::Key << "kv_format" << YAML::Value << m.kv_format;
    out << YAML::Key << "experts_quant" << YAML::Value << m.experts_quant;
    out << YAML::Key << "spine_fp8" << YAML::Value << m.spine_fp8;
    out << YAML::Key << "embed_cpu" << YAML::Value << m.embed_cpu;
    out << YAML::Key << "enable_spec" << YAML::Value << m.enable_spec;
    out << YAML::Key << "enable_vision" << YAML::Value << m.enable_vision;
    out << YAML::Key << "auto_think" << YAML::Value << m.auto_think;
    out << YAML::Key << "legacy_port" << YAML::Value << m.legacy_port;
    out << YAML::Key << "provider_aliases" << YAML::Value << m.provider_aliases;
    out << YAML::Key << "tap_socket_path" << YAML::Value << m.tap_socket_path;
    if (!m.extra.empty()) {
      out << YAML::Key << "extra" << YAML::Value << YAML::BeginMap;
      for (const auto& [ek, ev] : m.extra) {
        out << YAML::Key << ek << YAML::Value << ev;
      }
      out << YAML::EndMap;
    }
    out << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::EndMap;

  const auto tmp = target.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    ofs << out.c_str() << "\n";
  }
  std::filesystem::rename(tmp, target);
}

}  // namespace autobrane
