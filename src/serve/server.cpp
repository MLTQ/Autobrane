#include "serve/server.h"
#include "interp/breath_bridge.h"
#include "interp/sae_pack_builder.h"
#include "interp/super_selfie.h"
#include "interp/weight_concept_miner.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace autobrane {

namespace {

using json = nlohmann::json;

template <typename T>
T json_or(const json& obj, const char* key, const T& fallback) {
  auto it = obj.find(key);
  if (it == obj.end() || it->is_null()) return fallback;
  return it->get<T>();
}

std::filesystem::path expand_tilde_path(const std::string& raw) {
  if (!raw.empty() && raw[0] == '~' && (raw.size() == 1 || raw[1] == '/')) {
    const char* home = std::getenv("HOME");
    if (home && *home) {
      return std::filesystem::path(home) / (raw.size() > 2 ? raw.substr(2) : std::string());
    }
  }
  return std::filesystem::path(raw);
}

std::string b64_encode(const uint8_t* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const uint32_t a = data[i];
    const uint32_t b = (i + 1 < len) ? data[i + 1] : 0;
    const uint32_t c = (i + 2 < len) ? data[i + 2] : 0;
    const uint32_t tri = (a << 16) | (b << 8) | c;
    out.push_back(kTab[(tri >> 18) & 63]);
    out.push_back(kTab[(tri >> 12) & 63]);
    out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 63] : '=');
    out.push_back((i + 2 < len) ? kTab[tri & 63] : '=');
  }
  return out;
}

std::vector<uint8_t> b64_decode(const std::string& in) {
  static constexpr int8_t kInv[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
  };
  std::vector<uint8_t> out;
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    const int d = kInv[c];
    if (d < 0) continue;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

json hw_to_json(const HardwareInventory& hw) {
  json gpus = json::array();
  for (const auto& g : hw.gpus) {
    gpus.push_back({
        {"device_id", g.device_id},
        {"name", g.name},
        {"pci_bus_id", g.pci_bus_id},
        {"compute_cap", std::to_string(g.major) + "." + std::to_string(g.minor)},
        {"total_vram_mb", g.total_vram_bytes / (1024ULL * 1024ULL)},
        {"free_vram_mb", g.free_vram_bytes / (1024ULL * 1024ULL)},
        {"multiprocessors", g.multiprocessor_count},
        {"can_p2p", g.can_p2p_with_primary},
        {"is_primary", g.device_id == hw.primary_device},
        {"is_sidecar", g.device_id == hw.sidecar_device},
    });
  }
  return {
      {"primary_device", hw.primary_device},
      {"sidecar_device", hw.sidecar_device},
      {"has_sidecar_gpu", hw.has_sidecar_gpu()},
      {"host_ram_total_mb", hw.host_ram_total_bytes / (1024ULL * 1024ULL)},
      {"host_ram_avail_mb", hw.host_ram_avail_bytes / (1024ULL * 1024ULL)},
      {"cpu_threads", hw.cpu_threads},
      {"gpus", std::move(gpus)},
  };
}

json telemetry_to_json(const TelemetrySnapshot& t) {
  return {
      {"loaded", t.loaded},
      {"busy", t.busy},
      {"state", t.state},
      {"active_requests", t.active_requests},
      {"primary_vram_used_mb", t.primary_vram_used_bytes / (1024ULL * 1024ULL)},
      {"sidecar_vram_used_mb", t.sidecar_vram_used_bytes / (1024ULL * 1024ULL)},
      {"host_ram_used_mb", t.host_ram_used_bytes / (1024ULL * 1024ULL)},
      {"kv_used_tokens", t.kv_used_tokens},
      {"kv_max_tokens", t.kv_max_tokens},
      {"last_prefill_tps", t.last_prefill_tps},
      {"last_decode_tps", t.last_decode_tps},
      {"spec_accept_rate", t.spec_accept_rate},
      {"l1_hit_rate", t.l1_hit_rate},
      {"l1_plus_l2_hit_rate", t.l1_plus_l2_hit_rate},
      {"active_steering_count", t.active_steering_count},
      {"active_sculpt_lock_count", t.active_sculpt_lock_count},
      {"active_loop_passes", t.active_loop_passes},
      {"effective_temp", t.effective_temp},
      {"lora_loaded", t.lora_loaded},
      {"lora_scale", t.lora_scale},
      {"lora_name", t.lora_name},
      {"lora_mode", t.lora_mode},
      {"lora_vram_mb", t.lora_vram_bytes / (1024ULL * 1024ULL)},
      {"last_error", t.last_error},
  };
}

json lora_status_to_json(const LoraStatus& s) {
  return {
      {"supported", s.supported},
      {"loaded", s.loaded},
      {"active", s.active},
      {"path", s.path},
      {"name", s.name},
      {"base_model", s.base_model},
      {"mode", s.mode},
      {"dtype", s.dtype},
      {"rank", s.rank},
      {"alpha", s.alpha},
      {"peft_scaling", s.peft_scaling},
      {"scale", s.scale},
      {"num_attn_adapters", s.num_attn_adapters},
      {"num_moe_adapters", s.num_moe_adapters},
      {"vram_bytes", s.vram_bytes},
      {"vram_mb", s.vram_bytes / (1024ULL * 1024ULL)},
      {"load_ms", s.load_ms},
      {"live_scale_supported", s.live_scale_supported},
      {"error", s.error},
  };
}

json lora_desc_to_json(const LoraDescriptor& d, const std::string& target_family) {
  const bool compatible = d.model_family.empty() || target_family.empty() || d.model_family == target_family;
  return {
      {"id", d.id},
      {"name", d.name},
      {"path", d.path.string()},
      {"weights_path", d.weights_path.string()},
      {"base_model", d.base_model},
      {"model_family", d.model_family},
      {"compatible", compatible},
      {"rank", d.rank},
      {"alpha", d.alpha},
      {"use_rslora", d.use_rslora},
      {"file_bytes", d.file_bytes},
      {"file_mb", d.file_bytes / (1024ULL * 1024ULL)},
      {"num_tensors", d.num_tensors},
      {"has_moe_adapters", d.has_moe_adapters},
      {"has_config_json", d.has_config_json},
  };
}

json lock_to_json(const SculptLockSpec& sp) {
  json j = {
      {"id", sp.id},
      {"label", sp.label},
      {"concept_id", sp.concept_id},
      {"strength", sp.strength},
      {"directional_ablate", sp.directional_ablate},
      {"layer_start", sp.layer_start},
      {"layer_end", sp.layer_end},
      {"origin", sp.origin},
      {"pending_exact_refine", sp.pending_exact_refine},
  };
  if (!sp.direction.empty()) {
    j["vector_b64"] = b64_encode(reinterpret_cast<const uint8_t*>(sp.direction.data()),
                                 sp.direction.size() * sizeof(float));
  }
  return j;
}

std::string build_prompt_text_from_messages(const json& body) {
  if (body.contains("prompt") && body["prompt"].is_string()) {
    return body["prompt"].get<std::string>();
  }
  if (!body.contains("messages") || !body["messages"].is_array()) return {};
  std::ostringstream oss;
  for (const auto& m : body["messages"]) {
    const std::string role = m.value("role", "user");
    std::string content;
    if (m.contains("content") && m["content"].is_string()) {
      content = m["content"].get<std::string>();
    } else if (m.contains("content") && m["content"].is_array()) {
      for (const auto& part : m["content"]) {
        if (part.value("type", "") == "text") content += part.value("text", "");
      }
    }
    oss << "<|" << role << "|>\n" << content << "\n";
  }
  oss << "<|assistant|>\n";
  return oss.str();
}

}  // namespace

AutobraneServer::AutobraneServer(AutobraneConfig cfg, HardwareInventory hw)
    : cfg_(std::move(cfg)),
      hw_(std::move(hw)),
      tap_streamer_(cfg_.tap_socket, 0, 4, cfg_.tap_pub_socket),
      coord_(cfg_, hw_),
      hermes_(cfg_.hermes, coord_),
      xeno_(coord_, cfg_.xenobrane_dir, cfg_.probe_dir),
      concepts_(coord_, xeno_, cfg_.data_dir),
      causal_lens_(coord_, xeno_, concepts_),
      loom_(coord_, xeno_, concepts_, cfg_.data_dir, &live_hub_),
      setup_(hw_),
      start_unloaded_(cfg_.start_unloaded),
      auto_load_(cfg_.auto_load) {
  auto_think_cfg_.enabled = cfg_.auto_think;
  load_dyn_temp_state();
  coord_.set_tap_streamer(&tap_streamer_);

  // Pre-scan saved Affect/steering directories and Emotion Starchart banks (non-loading)
  for (const auto& mc : cfg_.models) {
    if (!mc.steering_dir.empty()) {
      steering_store_.load_model_dir(mc.id, mc.steering_dir, 0);
    }
  }
  emotion_service_.load_dir(cfg_.data_dir / "emotions");

  // Auto-apply active Affect steering & Lexotomy biases whenever a model loads onto GPU
  coord_.set_post_load_hook([this](const std::string& model_key, ModelBackend& backend) {
    const auto specs = steering_store_.active_specs(model_key);
    if (!specs.empty()) {
      const auto t0 = std::chrono::steady_clock::now();
      backend.set_steering(specs);
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::lock_guard<std::mutex> lk(aux_mu_);
      last_steering_apply_ms_[model_key] = ms;
    }
    LexotomySpec lex;
    {
      std::lock_guard<std::mutex> lk(aux_mu_);
      auto it = lexotomy_by_model_.find(model_key);
      if (it != lexotomy_by_model_.end()) lex = it->second;
    }
    if (!lex.token_ids.empty()) {
      backend.set_lexotomy(lex);
    }
    try {
      auto wpk = xeno_.resolve_wpk_basis(model_key, backend.info());
      if (wpk) {
        spdlog::info("[TapStreamer] Attached {}D W_PK projector for {} (tap[{}]=L{})",
                     wpk->k_dim, model_key, wpk->source_tap_index, wpk->source_layer);
      }
      tap_streamer_.set_wpk_basis(std::move(wpk));
    } catch (const std::exception& ex) {
      spdlog::warn("[TapStreamer] Optional W_PK basis skipped for {}: {}", model_key, ex.what());
      tap_streamer_.set_wpk_basis(nullptr);
    }
  });
}

AutobraneServer::~AutobraneServer() { stop(); }

double AutobraneServer::apply_steering_if_loaded(const std::string& model_key) {
  auto* b = coord_.find_backend(model_key);
  if (!b || !b->is_loaded()) return 0.0;
  const auto specs = steering_store_.active_specs(model_key);
  const auto t0 = std::chrono::steady_clock::now();
  b->set_steering(specs);
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::lock_guard<std::mutex> lk(aux_mu_);
  last_steering_apply_ms_[model_key] = ms;
  return ms;
}

nlohmann::json AutobraneServer::model_config_json(const std::string& model_key) const {
  const auto prof_opt = coord_.model_profile(model_key);
  if (!prof_opt) return json::object();
  const auto& mc = *prof_opt;
  const auto* b = coord_.find_backend(mc.id);
  const auto mi = b ? b->info() : ModelInfo{};
  const int streams = (mc.id == "nemochonk") ? 3 : 1;
  std::vector<int> loop_opts;
  int live_loop = mc.loop_passes;
  bool supports_breath = false;
  LoopBreathSpec bspec;
  bspec.breath_len = mc.breath_len;
  bspec.beta = mc.breath_beta;
  bspec.mode = mc.breath_mode;
  bspec.alpha_id = mc.breath_alpha_id;
  bspec.bridge_path = mc.breath_bridge_path.string();
  if (b) {
    if (auto* le = const_cast<ModelBackend*>(b)->loop_ext()) {
      loop_opts = le->supported_loop_passes();
      const int lp = le->loop_passes();
      if (b->is_loaded() && lp > 0) live_loop = lp;
      supports_breath = le->supports_loop_breath();
      if (supports_breath) bspec = le->loop_breath();
    }
  }
  std::string cur_lora_tag = make_breath_lora_tag(
      mc.lora_path.filename().string(),
      !mc.lora_path.empty() && std::abs(mc.lora_scale) > 1e-4f,
      mc.lora_scale);
  if (b) {
    if (auto* lre = const_cast<ModelBackend*>(b)->lora_ext()) {
      const auto ls = lre->lora_status();
      if (b->is_loaded()) {
        cur_lora_tag = make_breath_lora_tag(ls.name, ls.active, ls.scale);
      }
    }
  }
  const bool breath_lora_mismatch =
      supports_breath && bspec.rank > 0 && !bspec.bridge_lora_tag.empty() &&
      bspec.bridge_lora_tag != cur_lora_tag;
  json avail_bridges = json::array();
  if (supports_breath && !cfg_.data_dir.empty()) {
    const auto bdir = cfg_.data_dir / "breath_bridges";
    std::error_code ec;
    if (std::filesystem::exists(bdir, ec) && std::filesystem::is_directory(bdir, ec)) {
      std::vector<std::filesystem::path> files;
      for (const auto& entry : std::filesystem::directory_iterator(bdir, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".npz") {
          files.push_back(entry.path());
        }
      }
      std::sort(files.begin(), files.end());
      for (const auto& fp : files) {
        avail_bridges.push_back({{"name", fp.filename().string()}, {"path", fp.string()}});
      }
    }
  }
  return {
      {"id", mc.id},
      {"family", mc.family},
      {"display_name", mc.display_name},
      {"model_id", mc.model_id},
      {"max_ctx", mc.max_ctx},
      {"prefill_chunk", mc.prefill_chunk},
      {"draft_ctx", mc.draft_ctx},
      {"l1_vram_gb", mc.l1_vram_gb},
      {"l2_ram_gb", mc.l2_ram_gb},
      {"max_pinned_experts", mc.max_pinned_experts},
      {"loop_passes", live_loop},
      {"supported_loop_passes", loop_opts},
      {"supports_loop_breath", supports_breath},
      {"breath_len", bspec.breath_len},
      {"breath_beta", bspec.beta},
      {"breath_mode", bspec.mode},
      {"breath_alpha_id", bspec.alpha_id},
      {"breath_rank", bspec.rank},
      {"breath_has_gate", bspec.has_gate},
      {"breath_bridge_path", bspec.bridge_path},
      {"breath_bridge_lora_tag", bspec.bridge_lora_tag},
      {"breath_current_lora_tag", cur_lora_tag},
      {"breath_lora_mismatch", breath_lora_mismatch},
      {"available_breath_bridges", avail_bridges},
      {"kv_format", mc.kv_format},
      {"experts_quant", mc.experts_quant},
      {"spine_fp8", mc.spine_fp8},
      {"embed_cpu", mc.embed_cpu},
      {"enable_spec", mc.enable_spec},
      {"enable_vision", mc.enable_vision},
      {"enable_sidecar_kv", mc.enable_sidecar_kv},
      {"enable_sidecar_l1b", mc.enable_sidecar_l1b},
      {"auto_think", mc.auto_think},
      {"model_streams", streams},
      {"steering_dir", mc.steering_dir.string()},
      {"lora_path", mc.lora_path.string()},
      {"lora_scale", mc.lora_scale},
      {"lora_mode", mc.lora_mode},
      {"lora_dtype", mc.lora_dtype},
      {"space_pack_path", mc.space_pack_path.string()},
      {"autobrane_pack_path", mc.autobrane_pack_path.string()},
      {"config_dirty", coord_.is_config_dirty(mc.id)},
      {"loaded", b != nullptr && b->is_loaded()},
      {"caps", mi.caps},
      {"num_layers", mi.num_layers},
  };
}

bool AutobraneServer::is_auto_load_allowed(const nlohmann::json& body) const {
  if (body.is_object() && body.contains("load") && body["load"].is_boolean()) {
    return body["load"].get<bool>();
  }
  return auto_load_.load(std::memory_order_acquire);
}

decision_api::AutoThinkConfig AutobraneServer::auto_think_config_snapshot() const {
  std::lock_guard<std::mutex> lk(srv_cfg_mu_);
  return auto_think_cfg_;
}

AutobraneServer::DynTempConfig AutobraneServer::dyn_temp_config_snapshot() const {
  std::lock_guard<std::mutex> lk(srv_cfg_mu_);
  return dyn_temp_cfg_;
}

nlohmann::json AutobraneServer::dyn_temp_config_to_json(const DynTempConfig& c) {
  return {
      {"enabled", c.enabled},
      {"temperature", c.temperature},
      {"thinking_temperature", c.thinking_temperature},
      {"dyn_temp_min", c.dyn_temp_min},
      {"dyn_temp_h_lo", c.dyn_temp_h_lo},
      {"dyn_temp_h_hi", c.dyn_temp_h_hi},
      {"dyn_temp_v_damp", c.dyn_temp_v_damp},
      {"dyn_temp_answer_only", c.dyn_temp_answer_only},
      {"thermal_kick", c.thermal_kick},
      {"supported_models", json::array({"qwen4", "inkling", "deepseek"})},
  };
}

void AutobraneServer::apply_dyn_temp_config_patch(DynTempConfig& c, const json& j) {
  if (!j.is_object()) return;
  if (j.contains("reset") && j["reset"].is_boolean() && j["reset"].get<bool>()) {
    const bool keep_en = c.enabled;
    c = DynTempConfig{};
    c.enabled = keep_en;
  }
  if (j.contains("enabled") && j["enabled"].is_boolean()) c.enabled = j["enabled"].get<bool>();
  if (j.contains("temperature") && j["temperature"].is_number()) {
    c.temperature = std::clamp(j["temperature"].get<float>(), 0.05f, 2.0f);
  }
  if (j.contains("thinking_temperature") && j["thinking_temperature"].is_number()) {
    c.thinking_temperature = std::clamp(j["thinking_temperature"].get<float>(), 0.05f, 2.0f);
  }
  if (j.contains("dyn_temp_min") && j["dyn_temp_min"].is_number()) {
    c.dyn_temp_min = std::clamp(j["dyn_temp_min"].get<float>(), 0.01f, 2.0f);
  }
  if (j.contains("dyn_temp_h_lo") && j["dyn_temp_h_lo"].is_number()) {
    c.dyn_temp_h_lo = std::clamp(j["dyn_temp_h_lo"].get<float>(), 0.0f, 5.0f);
  }
  if (j.contains("dyn_temp_h_hi") && j["dyn_temp_h_hi"].is_number()) {
    c.dyn_temp_h_hi = std::clamp(j["dyn_temp_h_hi"].get<float>(), 0.05f, 8.0f);
  }
  if (c.dyn_temp_h_hi < c.dyn_temp_h_lo + 0.05f) {
    c.dyn_temp_h_hi = c.dyn_temp_h_lo + 0.05f;
  }
  if (j.contains("dyn_temp_v_damp") && j["dyn_temp_v_damp"].is_number()) {
    c.dyn_temp_v_damp = std::clamp(j["dyn_temp_v_damp"].get<float>(), 0.0f, 2.0f);
  }
  if (j.contains("dyn_temp_answer_only") && j["dyn_temp_answer_only"].is_boolean()) {
    c.dyn_temp_answer_only = j["dyn_temp_answer_only"].get<bool>();
  }
  if (j.contains("thermal_kick") && j["thermal_kick"].is_boolean()) {
    c.thermal_kick = j["thermal_kick"].get<bool>();
  }
}

void AutobraneServer::load_dyn_temp_state() {
  if (cfg_.state_dir.empty()) return;
  const auto path = cfg_.state_dir / "dyn_temp.json";
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return;
  try {
    std::ifstream ifs(path);
    const auto j = json::parse(ifs);
    std::lock_guard<std::mutex> lk(srv_cfg_mu_);
    apply_dyn_temp_config_patch(dyn_temp_cfg_, j);
  } catch (...) {
  }
}

void AutobraneServer::save_dyn_temp_state_locked() const {
  if (cfg_.state_dir.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(cfg_.state_dir, ec);
  const auto path = cfg_.state_dir / "dyn_temp.json";
  const auto tmp = cfg_.state_dir / "dyn_temp.json.tmp";
  try {
    std::ofstream ofs(tmp, std::ios::trunc);
    ofs << dyn_temp_config_to_json(dyn_temp_cfg_).dump(2) << '\n';
    ofs.close();
    if (ofs.good()) std::filesystem::rename(tmp, path, ec);
  } catch (...) {
  }
}

void AutobraneServer::apply_sampling_from_request(const json& body, SamplingParams& sp) const {
  sp.temperature = json_or<float>(body, "temperature", 0.7f);
  if (body.contains("thinking_temperature") && body["thinking_temperature"].is_number()) {
    sp.thinking_temperature = body["thinking_temperature"].get<float>();
  }
  sp.top_p = json_or<float>(body, "top_p", 0.95f);
  sp.top_k = json_or<int>(body, "top_k", 64);
  if (body.contains("min_p") && body["min_p"].is_number()) {
    sp.min_p = body["min_p"].get<float>();
  }
  if (body.contains("repetition_penalty") && body["repetition_penalty"].is_number()) {
    sp.repetition_penalty = body["repetition_penalty"].get<float>();
  }
  if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) {
    sp.presence_penalty = body["presence_penalty"].get<float>();
  }
  if (body.contains("frequency_penalty") && body["frequency_penalty"].is_number()) {
    sp.frequency_penalty = body["frequency_penalty"].get<float>();
  }
  if (body.contains("seed") && body["seed"].is_number_integer()) {
    sp.seed = body["seed"].get<uint64_t>();
  }
  if (body.contains("dyn_temp") && body["dyn_temp"].is_boolean()) {
    sp.dyn_temp = body["dyn_temp"].get<bool>();
  }
  if (body.contains("dyn_temp_answer_only") && body["dyn_temp_answer_only"].is_boolean()) {
    sp.dyn_temp_answer_only = body["dyn_temp_answer_only"].get<bool>();
  }
  if (body.contains("dyn_temp_min") && body["dyn_temp_min"].is_number()) {
    sp.dyn_temp_min = body["dyn_temp_min"].get<float>();
  }
  if (body.contains("dyn_temp_h_lo") && body["dyn_temp_h_lo"].is_number()) {
    sp.dyn_temp_h_lo = body["dyn_temp_h_lo"].get<float>();
  }
  if (body.contains("dyn_temp_h_hi") && body["dyn_temp_h_hi"].is_number()) {
    sp.dyn_temp_h_hi = body["dyn_temp_h_hi"].get<float>();
  }
  if (body.contains("dyn_temp_v_damp") && body["dyn_temp_v_damp"].is_number()) {
    sp.dyn_temp_v_damp = body["dyn_temp_v_damp"].get<float>();
  }
  if (body.contains("thermal_kick") && body["thermal_kick"].is_boolean()) {
    sp.thermal_kick = body["thermal_kick"].get<bool>();
  }

  // Server-wide Dynamic Temperature override: when enabled in Studio/API, takes precedence over
  // any temperature / dynamic-temperature settings supplied by incoming API requests.
  const auto dt = dyn_temp_config_snapshot();
  if (dt.enabled) {
    sp.dyn_temp = true;
    sp.temperature = dt.temperature;
    sp.thinking_temperature = dt.thinking_temperature;
    sp.dyn_temp_min = std::min(dt.dyn_temp_min, dt.temperature);
    sp.dyn_temp_h_lo = dt.dyn_temp_h_lo;
    sp.dyn_temp_h_hi = std::max(dt.dyn_temp_h_hi, dt.dyn_temp_h_lo + 0.05f);
    sp.dyn_temp_v_damp = dt.dyn_temp_v_damp;
    sp.dyn_temp_answer_only = dt.dyn_temp_answer_only;
    sp.thermal_kick = dt.thermal_kick;
  }
}

nlohmann::json AutobraneServer::server_config_json() const {
  const auto at_cfg = auto_think_config_snapshot();
  const auto dt_cfg = dyn_temp_config_snapshot();
  json legacy_ports = json::object();
  for (const auto& mc : cfg_.models) {
    if (mc.legacy_port > 0) {
      legacy_ports[mc.id] = {
          {"port", mc.legacy_port},
          {"url", "http://" + cfg_.host + ":" + std::to_string(mc.legacy_port) + "/v1"},
          {"model_id", mc.model_id},
      };
    }
  }
  return {
      {"host", cfg_.host},
      {"port", cfg_.port},
      {"master_url", "http://" + cfg_.host + ":" + std::to_string(cfg_.port)},
      {"openai_base_url", "http://" + cfg_.host + ":" + std::to_string(cfg_.port) + "/v1"},
      {"start_unloaded", start_unloaded_.load(std::memory_order_acquire)},
      {"auto_load", auto_load_.load(std::memory_order_acquire)},
      {"hermes_enabled", cfg_.hermes.enabled},
      {"auto_think", decision_api::auto_think_config_to_json(at_cfg)},
      {"dyn_temp", dyn_temp_config_to_json(dt_cfg)},
      {"legacy_ports", std::move(legacy_ports)},
      {"routes",
       json::array({"/v1/chat/completions", "/v1/messages", "/v1/decisions", "/v1/auto_think",
                    "/v1/dyn_temp",
                    "/v1/models", "/v1/models/<id>/config", "/v1/load", "/v1/unload", "/unload-all",
                    "/swap/<model>", "/v1/server/config", "/v1/live", "/v1/live/snapshot",
                    "/v1/steering", "/v1/steering/extract", "/v1/steering/runners",
                    "/v1/steering/import", "/v1/steering/export", "/v1/emotions",
                    "/v1/emotions/calibrate", "/v1/emotions/probe", "/v1/emotions/selfie",
                    "/v1/emotions/to_steering", "/v1/lexotomy", "/v1/loop",
                    "/v1/loop/calibrate",
                    "/v1/lora", "/v1/lora/load", "/v1/lora/scale", "/v1/lora/unload", "/v1/lora/download",
                    "/v1/eval/nll", "/v1/space/build", "/v1/space/jobs", "/v1/lens/logit",
                    "/v1/lens/jacobian", "/v1/autobrane/*", "/v1/xenobrane/*", "/v1/concepts/*",
                    "/v1/loom/*"})},
  };
}

void AutobraneServer::push_log(const std::string& line) {
  std::lock_guard<std::mutex> lk(log_mu_);
  log_ring_.push_back(line);
  while (log_ring_.size() > 500) log_ring_.pop_front();
}

std::string AutobraneServer::resolve_target_model(const httplib::Request& req, const json& body,
                                                  const std::string& pinned_model_key) const {
  if (!pinned_model_key.empty()) return pinned_model_key;
  if (req.has_param("model")) {
    const auto p = req.get_param_value("model");
    if (const auto* mc = cfg_.find_model(p)) return mc->id;
  }
  if (body.is_object() && body.contains("model") && body["model"].is_string()) {
    const auto m = body["model"].get<std::string>();
    if (const auto* mc = cfg_.find_model(m)) return mc->id;
  }
  const auto active = coord_.active_model_id();
  if (!active.empty()) return active;
  if (!cfg_.models.empty()) return cfg_.models.front().id;
  throw std::runtime_error("No target model specified and no models configured");
}

void AutobraneServer::register_routes(httplib::Server& svr, const std::string& pinned_model_key) {
  // Non-disruptive CORS + JSON defaults
  svr.set_default_headers({{"Access-Control-Allow-Origin", "*"},
                           {"Access-Control-Allow-Headers", "Content-Type, Authorization"}});
  svr.Options(".*", [](const httplib::Request&, httplib::Response& res) { res.status = 204; });

  // ── Non-Disruptive Discovery & Health (NEVER trigger VRAM swaps) ─────────────────────────────
  auto health_handler = [this, pinned_model_key](const httplib::Request&, httplib::Response& res) {
    const auto st = coord_.status();
    if (!pinned_model_key.empty()) {
      const auto* b = coord_.find_backend(pinned_model_key);
      const auto t = b ? b->telemetry() : TelemetrySnapshot{};
      const auto mi = b ? b->info() : ModelInfo{};
      json j = telemetry_to_json(t);
      j["status"] = "ok";
      j["model"] = pinned_model_key;
      j["model_id"] = mi.model_id;
      j["model_layers"] = mi.num_layers;
      j["hidden_dim"] = mi.hidden_dim;
      j["tap_blocks"] = mi.default_tap_layers;
      j["tap_labels"] = mi.tap_labels;
      j["active_sculpt_locks"] = coord_.armed_sculpt_locks(pinned_model_key).size();
      res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
      return;
    }
    json j = {
        {"status", "ok"},
        {"engine", "autobrane"},
        {"active_model", st.active_model},
        {"swapping", st.swapping},
        {"active_operation", st.active_operation},
        {"loaded", !st.active_model.empty()},
    };
    res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  };
  svr.Get("/health", health_handler);
  svr.Get("/v1/health", health_handler);

  svr.Get("/v1/hardware", [this](const httplib::Request&, httplib::Response& res) {
    auto hw = coord_.hardware();
    refresh_vram_free(hw);
    res.set_content(hw_to_json(hw).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Get("/status", [this](const httplib::Request&, httplib::Response& res) {
    const auto st = coord_.status();
    json backends = json::object();
    for (const auto& base_mc : cfg_.models) {
      const auto prof_opt = coord_.model_profile(base_mc.id);
      const auto& mc = prof_opt ? *prof_opt : base_mc;
      const auto* b = coord_.find_backend(mc.id);
      const auto mi = b ? b->info() : ModelInfo{};
      const auto tit = st.model_telemetry.find(mc.id);
      const TelemetrySnapshot ts = tit != st.model_telemetry.end() ? tit->second : TelemetrySnapshot{};
      const bool files_present = !mc.model_dir.empty() && std::filesystem::exists(mc.model_dir);
      const bool pack_present =
          !mc.expert_pack_path.empty() && std::filesystem::exists(mc.expert_pack_path);
      const bool space_present =
          !mc.space_pack_path.empty() && std::filesystem::exists(mc.space_pack_path);
      const bool autobrane_present =
          !mc.autobrane_pack_path.empty() && std::filesystem::exists(mc.autobrane_pack_path);
      std::vector<int> loop_opts;
      int live_loop = mc.loop_passes;
      bool supports_breath = false;
      LoopBreathSpec bspec;
      bspec.breath_len = mc.breath_len;
      bspec.beta = mc.breath_beta;
      bspec.mode = mc.breath_mode;
      bspec.alpha_id = mc.breath_alpha_id;
      bspec.bridge_path = mc.breath_bridge_path.string();
      LoraStatus live_lora;
      if (b) {
        if (auto* le = const_cast<ModelBackend*>(b)->loop_ext()) {
          loop_opts = le->supported_loop_passes();
          if (b->is_loaded() && le->loop_passes() > 0) live_loop = le->loop_passes();
          supports_breath = le->supports_loop_breath();
          if (supports_breath) bspec = le->loop_breath();
        }
        if (auto* lre = const_cast<ModelBackend*>(b)->lora_ext()) {
          live_lora = lre->lora_status();
        }
      }
      std::string cur_lora_tag = make_breath_lora_tag(
          mc.lora_path.filename().string(),
          !mc.lora_path.empty() && std::abs(mc.lora_scale) > 1e-4f,
          mc.lora_scale);
      if (b && b->is_loaded()) {
        cur_lora_tag = make_breath_lora_tag(live_lora.name, live_lora.active, live_lora.scale);
      }
      const bool breath_lora_mismatch =
          supports_breath && bspec.rank > 0 && !bspec.bridge_lora_tag.empty() &&
          bspec.bridge_lora_tag != cur_lora_tag;
      json avail_bridges = json::array();
      if (supports_breath && !cfg_.data_dir.empty()) {
        const auto bdir = cfg_.data_dir / "breath_bridges";
        std::error_code ec;
        if (std::filesystem::exists(bdir, ec) && std::filesystem::is_directory(bdir, ec)) {
          std::vector<std::filesystem::path> files;
          for (const auto& entry : std::filesystem::directory_iterator(bdir, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".npz") {
              files.push_back(entry.path());
            }
          }
          std::sort(files.begin(), files.end());
          for (const auto& fp : files) {
            avail_bridges.push_back({{"name", fp.filename().string()}, {"path", fp.string()}});
          }
        }
      }
      backends[mc.id] = {
          {"id", mc.id},
          {"family", mc.family},
          {"display_name", mc.display_name},
          {"model_id", mc.model_id},
          {"hf_repo_id", mc.hf_repo_id},
          {"model_dir", mc.model_dir.string()},
          {"autobrane_pack_path", mc.autobrane_pack_path.string()},
          {"space_pack_path", mc.space_pack_path.string()},
          {"rs_lens_path", mc.rs_lens_path.string()},
          {"steering_dir", mc.steering_dir.string()},
          {"legacy_port", mc.legacy_port},
          {"files_present", files_present},
          {"expert_pack_present", pack_present},
          {"space_pack_present", space_present},
          {"autobrane_pack_present", autobrane_present},
          {"compiled", b != nullptr},
          {"num_layers", mi.num_layers},
          {"hidden_dim", mi.hidden_dim},
          {"vocab_size", mi.vocab_size},
          {"caps", mi.caps},
          {"tap_blocks", mi.default_tap_layers},
          {"tap_labels", mi.tap_labels},
          {"armed_sculpt_locks", coord_.armed_sculpt_locks(mc.id).size()},
          {"steering_count", steering_store_.count(mc.id)},
          {"active_steering_count", steering_store_.active_count(mc.id)},
          {"emotions_calibrated", emotion_service_.has_bank(mc.id)},
          {"emotion_selfie_applicable", EmotionService::is_selfie_applicable(mi)},
          {"model_streams", (mc.id == "nemochonk") ? 3 : 1},
          {"max_ctx", mc.max_ctx},
          {"prefill_chunk", mc.prefill_chunk},
          {"l1_vram_gb", mc.l1_vram_gb},
          {"l2_ram_gb", mc.l2_ram_gb},
          {"max_pinned_experts", mc.max_pinned_experts},
          {"loop_passes", live_loop},
          {"supported_loop_passes", loop_opts},
          {"supports_loop_breath", supports_breath},
          {"breath_len", bspec.breath_len},
          {"breath_beta", bspec.beta},
          {"breath_mode", bspec.mode},
          {"breath_alpha_id", bspec.alpha_id},
          {"breath_rank", bspec.rank},
          {"breath_has_gate", bspec.has_gate},
          {"breath_bridge_path", bspec.bridge_path},
          {"breath_bridge_lora_tag", bspec.bridge_lora_tag},
          {"breath_current_lora_tag", cur_lora_tag},
          {"breath_lora_mismatch", breath_lora_mismatch},
          {"available_breath_bridges", avail_bridges},
          {"kv_format", mc.kv_format},
          {"experts_quant", mc.experts_quant},
          {"spine_fp8", mc.spine_fp8},
          {"embed_cpu", mc.embed_cpu},
          {"enable_spec", mc.enable_spec},
          {"enable_vision", mc.enable_vision},
          {"enable_sidecar_kv", mc.enable_sidecar_kv},
          {"enable_sidecar_l1b", mc.enable_sidecar_l1b},
          {"lora_path", mc.lora_path.string()},
          {"lora_scale", mc.lora_scale},
          {"lora_mode", mc.lora_mode},
          {"lora_dtype", mc.lora_dtype},
          {"lora_supported", live_lora.supported},
          {"lora", lora_status_to_json(live_lora)},
          {"config_dirty", coord_.is_config_dirty(mc.id)},
          {"telemetry", telemetry_to_json(ts)},
      };
    }
    json out = {
        {"status", "ok"},
        {"engine", "autobrane"},
        {"active_model", st.active_model},
        {"swapping", st.swapping},
        {"active_operation", st.active_operation},
        {"tap_socket", cfg_.tap_socket},
        {"tap_pub_socket", cfg_.tap_pub_socket},
        {"tap_subscribers", tap_streamer_.subscriber_count()},
        {"tap_wpk_active", tap_streamer_.has_wpk_basis()},
        {"tap_stream_epoch", tap_streamer_.stream_epoch()},
        {"tap_recorded_model", tap_streamer_.active_model()},
        {"tap_recorded_packets", tap_streamer_.recorded_packet_count()},
        {"server_config", server_config_json()},
        {"auto_think", decision_api::auto_think_config_to_json(auto_think_config_snapshot())},
        {"dyn_temp", dyn_temp_config_to_json(dyn_temp_config_snapshot())},
        {"hardware", hw_to_json(st.hardware)},
        {"backends", std::move(backends)},
    };
    {
      std::lock_guard<std::mutex> lk(srv_cfg_mu_);
      if (!last_auto_think_json_.is_null()) out["last_auto_think"] = last_auto_think_json_;
    }
    if (st.last_swap) {
      out["last_swap"] = {{"target", st.last_swap->target},
                          {"reason", st.last_swap->reason},
                          {"duration_ms", st.last_swap->duration_ms},
                          {"ok", st.last_swap->ok},
                          {"error", st.last_swap->error}};
    }
    if (st.last_watcher_event) {
      out["last_watcher_event"] = {{"target", st.last_watcher_event->target},
                                   {"reason", st.last_watcher_event->reason},
                                   {"ok", st.last_watcher_event->ok}};
    }
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Get("/v1/models", [this, pinned_model_key](const httplib::Request&, httplib::Response& res) {
    json data = json::array();
    for (const auto& base_mc : cfg_.models) {
      if (!pinned_model_key.empty() && base_mc.id != pinned_model_key) continue;
      const auto prof_opt = coord_.model_profile(base_mc.id);
      const auto& mc = prof_opt ? *prof_opt : base_mc;
      data.push_back({
          {"id", mc.model_id},
          {"object", "model"},
          {"owned_by", "autobrane"},
          {"autobrane_key", mc.id},
          {"display_name", mc.display_name},
          {"max_model_len", mc.max_ctx},
      });
    }
    res.set_content(json({{"object", "list"}, {"data", std::move(data)}}).dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
  });

  // ── Per-Model Runtime Config (/v1/models/<id>/config) ────────────────────────────────────────
  svr.Get(R"(/v1/models/([A-Za-z0-9_.-]+)/config)",
          [this](const httplib::Request& req, httplib::Response& res) {
            const std::string id = req.matches[1];
            const auto out = model_config_json(id);
            if (out.empty()) {
              res.status = 404;
              res.set_content(json({{"ok", false}, {"error", "Unknown model: " + id}}).dump(-1, ' ', false, json::error_handler_t::replace),
                              "application/json");
              return;
            }
            json resp = out;
            resp["ok"] = true;
            res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
          });

  svr.Post(R"(/v1/models/([A-Za-z0-9_.-]+)/config)",
           [this](const httplib::Request& req, httplib::Response& res) {
             try {
               const std::string id = req.matches[1];
               const json body = req.body.empty() ? json::object() : json::parse(req.body);
               if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");

               bool requires_reload = false;
               bool loop_changed = false;
               int new_loop_passes = 0;

               const bool found = coord_.update_model_profile(
                   id,
                   [&](ProfileConfig& p) {
                     if (body.contains("max_ctx") && body["max_ctx"].is_number_integer()) {
                       const int v = std::clamp(body["max_ctx"].get<int>(), 2048, 1048576);
                       if (v != p.max_ctx) {
                         p.max_ctx = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("prefill_chunk") && body["prefill_chunk"].is_number_integer()) {
                       const int v = std::clamp(body["prefill_chunk"].get<int>(), 128, 16384);
                       if (v != p.prefill_chunk) {
                         p.prefill_chunk = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("l1_vram_gb") && body["l1_vram_gb"].is_number()) {
                       const double v = std::clamp(body["l1_vram_gb"].get<double>(), 0.0, 256.0);
                       if (std::abs(v - p.l1_vram_gb) > 1e-4) {
                         p.l1_vram_gb = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("l2_ram_gb") && body["l2_ram_gb"].is_number()) {
                       const double v = std::clamp(body["l2_ram_gb"].get<double>(), 0.0, 512.0);
                       if (std::abs(v - p.l2_ram_gb) > 1e-4) {
                         p.l2_ram_gb = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("max_pinned_experts") && body["max_pinned_experts"].is_number_integer()) {
                       const int v = std::clamp(body["max_pinned_experts"].get<int>(), 0, 4096);
                       if (v != p.max_pinned_experts) {
                         p.max_pinned_experts = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("kv_format") && body["kv_format"].is_string()) {
                       const std::string v = body["kv_format"].get<std::string>();
                       if (!v.empty() && v != p.kv_format) {
                         p.kv_format = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("experts_quant") && body["experts_quant"].is_string()) {
                       const std::string v = body["experts_quant"].get<std::string>();
                       if (!v.empty() && v != p.experts_quant) {
                         p.experts_quant = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("spine_fp8") && body["spine_fp8"].is_boolean()) {
                       const bool v = body["spine_fp8"].get<bool>();
                       if (v != p.spine_fp8) {
                         p.spine_fp8 = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("embed_cpu") && body["embed_cpu"].is_boolean()) {
                       const bool v = body["embed_cpu"].get<bool>();
                       if (v != p.embed_cpu) {
                         p.embed_cpu = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("enable_spec") && body["enable_spec"].is_boolean()) {
                       const bool v = body["enable_spec"].get<bool>();
                       if (v != p.enable_spec) {
                         p.enable_spec = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("enable_vision") && body["enable_vision"].is_boolean()) {
                       const bool v = body["enable_vision"].get<bool>();
                       if (v != p.enable_vision) {
                         p.enable_vision = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("enable_sidecar_kv") && body["enable_sidecar_kv"].is_boolean()) {
                       const bool v = body["enable_sidecar_kv"].get<bool>();
                       if (v != p.enable_sidecar_kv) {
                         p.enable_sidecar_kv = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("enable_sidecar_l1b") && body["enable_sidecar_l1b"].is_boolean()) {
                       const bool v = body["enable_sidecar_l1b"].get<bool>();
                       if (v != p.enable_sidecar_l1b) {
                         p.enable_sidecar_l1b = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("loop_passes") && body["loop_passes"].is_number_integer()) {
                       const int v = std::clamp(body["loop_passes"].get<int>(), 0, 16);
                       if (v != p.loop_passes) {
                         p.loop_passes = v;
                         loop_changed = true;
                         new_loop_passes = v;
                       }
                     }
                     if (body.contains("space_pack_path") && body["space_pack_path"].is_string()) {
                       p.space_pack_path = body["space_pack_path"].get<std::string>();
                     }
                     if (body.contains("autobrane_pack_path") && body["autobrane_pack_path"].is_string()) {
                       p.autobrane_pack_path = body["autobrane_pack_path"].get<std::string>();
                     }
                     if (body.contains("lora_path") && body["lora_path"].is_string()) {
                       const std::filesystem::path v = body["lora_path"].get<std::string>();
                       if (v != p.lora_path) {
                         p.lora_path = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("lora_scale") && body["lora_scale"].is_number()) {
                       p.lora_scale = std::clamp(body["lora_scale"].get<float>(), -4.0f, 4.0f);
                     }
                     if (body.contains("lora_mode") && body["lora_mode"].is_string()) {
                       const std::string v = body["lora_mode"].get<std::string>();
                       if ((v == "runtime" || v == "merge") && v != p.lora_mode) {
                         p.lora_mode = v;
                         requires_reload = true;
                       }
                     }
                     if (body.contains("lora_dtype") && body["lora_dtype"].is_string()) {
                       const std::string v = body["lora_dtype"].get<std::string>();
                       if ((v == "auto" || v == "fp8" || v == "bf16") && v != p.lora_dtype) {
                         p.lora_dtype = v;
                         requires_reload = true;
                       }
                     }
                   },
                   /*save_to_disk=*/true,
                   /*mark_dirty_if_loaded=*/true);

               if (!found) {
                 res.status = 404;
                 res.set_content(json({{"ok", false}, {"error", "Unknown model: " + id}}).dump(-1, ' ', false, json::error_handler_t::replace),
                                 "application/json");
                 return;
               }

               // Apply loop passes live without reload if backend supports LoopExtension
               if (loop_changed && new_loop_passes > 0) {
                 (void)coord_.apply_loop_passes(id, new_loop_passes);
               }

               const bool do_reload = body.value("reload", false);
               if (do_reload) {
                 coord_.reload_model(id, "api:config_reload");
               }

               push_log("Updated runtime config for " + id +
                        (do_reload ? " (reloaded)" : (requires_reload ? " (saved)" : " (live)")));
               json resp = model_config_json(id);
               resp["ok"] = true;
               resp["reloaded"] = do_reload;
               res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                               "application/json");
             }
           });

  svr.Get("/v1/logs", [this](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(log_mu_);
    json arr = json::array();
    for (const auto& l : log_ring_) arr.push_back(l);
    res.set_content(json({{"logs", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  // ── Server API Configuration & Continuous Decision-Mode Auto-Think (/v1/server/config, /v1/auto_think) ──
  svr.Get("/v1/server/config", [this](const httplib::Request&, httplib::Response& res) {
    json out = server_config_json();
    out["ok"] = true;
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Post("/v1/server/config", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
      if (body.contains("auto_load") && body["auto_load"].is_boolean()) {
        auto_load_.store(body["auto_load"].get<bool>(), std::memory_order_release);
      }
      if (body.contains("start_unloaded") && body["start_unloaded"].is_boolean()) {
        start_unloaded_.store(body["start_unloaded"].get<bool>(), std::memory_order_release);
      }
      if (body.contains("auto_think")) {
        std::lock_guard<std::mutex> lk(srv_cfg_mu_);
        if (body["auto_think"].is_boolean()) {
          auto_think_cfg_.enabled = body["auto_think"].get<bool>();
        } else if (body["auto_think"].is_object()) {
          decision_api::apply_auto_think_config_patch(auto_think_cfg_, body["auto_think"]);
        }
      }
      if (body.contains("dyn_temp")) {
        std::lock_guard<std::mutex> lk(srv_cfg_mu_);
        if (body["dyn_temp"].is_boolean()) {
          dyn_temp_cfg_.enabled = body["dyn_temp"].get<bool>();
        } else if (body["dyn_temp"].is_object()) {
          apply_dyn_temp_config_patch(dyn_temp_cfg_, body["dyn_temp"]);
        }
        save_dyn_temp_state_locked();
      }
      push_log("Server config updated: auto_load=" +
               std::string(auto_load_.load() ? "true" : "false") +
               " start_unloaded=" + std::string(start_unloaded_.load() ? "true" : "false") +
               " auto_think=" +
               std::string(auto_think_config_snapshot().enabled ? "true" : "false") +
               " dyn_temp=" +
               std::string(dyn_temp_config_snapshot().enabled ? "true" : "false"));
      json out = server_config_json();
      out["ok"] = true;
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Get("/v1/dyn_temp", [this](const httplib::Request&, httplib::Response& res) {
    json out = dyn_temp_config_to_json(dyn_temp_config_snapshot());
    out["ok"] = true;
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Post("/v1/dyn_temp", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      DynTempConfig snap;
      {
        std::lock_guard<std::mutex> lk(srv_cfg_mu_);
        apply_dyn_temp_config_patch(dyn_temp_cfg_, body);
        save_dyn_temp_state_locked();
        snap = dyn_temp_cfg_;
      }
      push_log("Dynamic Temp updated: enabled=" + std::string(snap.enabled ? "true" : "false") +
               " T=" + std::to_string(snap.dyn_temp_min) + ".." + std::to_string(snap.temperature) +
               " think=" + std::to_string(snap.thinking_temperature) +
               " H=" + std::to_string(snap.dyn_temp_h_lo) + ".." + std::to_string(snap.dyn_temp_h_hi) +
               " v_damp=" + std::to_string(snap.dyn_temp_v_damp));
      json out = dyn_temp_config_to_json(snap);
      out["ok"] = true;
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Get("/v1/auto_think", [this](const httplib::Request&, httplib::Response& res) {
    json out = decision_api::auto_think_config_to_json(auto_think_config_snapshot());
    out["ok"] = true;
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Post("/v1/auto_think", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      decision_api::AutoThinkConfig snap;
      {
        std::lock_guard<std::mutex> lk(srv_cfg_mu_);
        decision_api::apply_auto_think_config_patch(auto_think_cfg_, body);
        snap = auto_think_cfg_;
      }
      push_log("Auto-Think updated: enabled=" + std::string(snap.enabled ? "true" : "false") +
               " budget=" + std::to_string(snap.min_budget) + ".." +
               std::to_string(snap.max_budget) + " debias=" + snap.debias);
      json out = decision_api::auto_think_config_to_json(snap);
      out["ok"] = true;
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/auto_think/probe", [this, pinned_model_key](const httplib::Request& req,
                                                            httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const std::string prompt = body.value("prompt", body.value("input", std::string{}));
      if (prompt.empty()) throw std::invalid_argument("'prompt' is required");
      const bool allow_load = is_auto_load_allowed(body);
      if (!allow_load && coord_.active_model_id() != target) {
        res.status = 503;
        res.set_content(
            json({{"ok", false},
                  {"error",
                   {{"message", "model '" + target +
                                    "' is unloaded; load it or pass \"load\": true"}}}})
                .dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
        return;
      }

      decision_api::AutoThinkConfig cfg = auto_think_config_snapshot();
      if (body.contains("config") && body["config"].is_object()) {
        decision_api::apply_auto_think_config_patch(cfg, body["config"]);
      } else {
        decision_api::apply_auto_think_config_patch(cfg, body);
      }

      decision_api::AutoThinkDecision dec;
      decision_api::RawQuestionScore raw_score;
      std::vector<float> null_logits;
      bool have_null = false;

      const auto t0 = std::chrono::steady_clock::now();
      coord_.with_model(target, "auto_think_probe", [&](ModelBackend& b, std::atomic<bool>& cancel) {
        auto enc_plain = [&](const std::string& s) { return b.encode_plain_text(s); };
        const auto q = decision_api::build_auto_think_question(enc_plain, true);
        DecisionBatchReq dbreq;
        dbreq.system_prompt = decision_api::kDefaultSystemPrompt;
        dbreq.input_text = prompt;
        dbreq.enable_thinking = false;
        dbreq.reuse_prefix = true;
        dbreq.questions.push_back(DecisionBatchQuestion{q.suffix_text, q.option_token_ids});

        if (cfg.debias == "pmi") {
          const std::string ckey = target + "|" + q.pmi_cache_key;
          if (!pmi_cache_.lookup(ckey, null_logits)) {
            DecisionBatchReq null_req = dbreq;
            null_req.null_mode = true;
            const auto null_res = b.score_decision_batch(null_req, cancel);
            if (!null_res.cancelled && !null_res.questions.empty()) {
              null_logits = null_res.questions[0].option_logits;
              pmi_cache_.store(ckey, null_logits);
            }
          }
          have_null = !null_logits.empty();
        }

        const auto batch_res = b.score_decision_batch(dbreq, cancel);
        if (batch_res.cancelled || batch_res.questions.empty()) {
          throw std::runtime_error("auto-think probe cancelled");
        }
        raw_score.option_logits = batch_res.questions[0].option_logits;
        raw_score.full_logsumexp = batch_res.questions[0].full_logsumexp;
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        dec = decision_api::evaluate_auto_think(
            q, raw_score, have_null ? &null_logits : nullptr, cfg, ms);
      });

      json out = {
          {"ok", true},
          {"model", target},
          {"prompt", prompt},
          {"config", decision_api::auto_think_config_to_json(cfg)},
          {"decision", decision_api::auto_think_to_json(dec)},
          {"raw_logits", raw_score.option_logits},
          {"full_logsumexp", raw_score.full_logsumexp},
      };
      if (have_null) out["null_logits"] = null_logits;
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/decisions/clear_cache", [this](const httplib::Request&, httplib::Response& res) {
    pmi_cache_.clear();
    push_log("Cleared Decision PMI null-context cache");
    res.set_content(json({{"ok", true}, {"cleared", true}})
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
  });

  // ── VRAM Swap / Load / Unload Lifecycle ──────────────────────────────────────────────────────
  svr.Post(R"(/swap/([A-Za-z0-9_.-]+))",
           [this](const httplib::Request& req, httplib::Response& res) {
             try {
               const std::string target = req.matches[1];
               coord_.ensure_loaded(target, "api:/swap");
               push_log("Swapped active model -> " + target);
               res.set_content(json({{"ok", true}, {"active_model", coord_.active_model_id()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                               "application/json");
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
             }
           });

  auto unload_handler = [this](const httplib::Request&, httplib::Response& res) {
    coord_.unload_all("api:/unload");
    push_log("Unloaded all models (0 B GPU VRAM)");
    res.set_content(json({{"ok", true}, {"active_model", ""}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  };
  svr.Post("/unload-all", unload_handler);
  svr.Post("/v1/unload", unload_handler);

  svr.Post("/v1/load", [this, pinned_model_key](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      coord_.ensure_loaded(target, "api:/v1/load");
      push_log("Loaded model " + target);
      res.set_content(json({{"ok", true}, {"active_model", coord_.active_model_id()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // Helper: execute 0-output-token Continuous Decision-Mode Auto-Think probe on a loaded backend
  auto maybe_run_auto_think = [this](ModelBackend& b, const std::string& target, const json& body,
                                     Prompt& prompt, GenerateParams& gp,
                                     std::atomic<bool>& cancel) -> std::optional<decision_api::AutoThinkDecision> {
    decision_api::AutoThinkConfig at_cfg;
    if (!decision_api::resolve_auto_think_request(body, auto_think_config_snapshot(), at_cfg)) {
      return std::nullopt;
    }
    try {
      const auto t0 = std::chrono::steady_clock::now();
      auto enc_plain = [&](const std::string& s) { return b.encode_plain_text(s); };
      const auto q = decision_api::build_auto_think_question(enc_plain, /*pool_variants=*/true);

      DecisionBatchReq dbreq;
      dbreq.system_prompt = decision_api::kDefaultSystemPrompt;
      if (body.contains("messages") && body["messages"].is_array() && !body["messages"].empty()) {
        dbreq.messages_json = body["messages"].dump(-1, ' ', false, json::error_handler_t::replace);
      } else {
        dbreq.input_text = prompt.raw_text;
      }
      dbreq.enable_thinking = false;
      dbreq.reuse_prefix = true;
      dbreq.questions.push_back(DecisionBatchQuestion{q.suffix_text, q.option_token_ids});

      std::vector<float> null_logits;
      const std::vector<float>* null_ptr = nullptr;
      if (at_cfg.debias == "pmi") {
        const std::string ckey = target + "|" + q.pmi_cache_key;
        if (!pmi_cache_.lookup(ckey, null_logits)) {
          DecisionBatchReq nreq = dbreq;
          nreq.null_mode = true;
          nreq.messages_json.clear();
          const auto nres = b.score_decision_batch(nreq, cancel);
          if (!nres.cancelled && !nres.questions.empty()) {
            null_logits = nres.questions[0].option_logits;
            pmi_cache_.store(ckey, null_logits);
          }
        }
        if (!null_logits.empty()) null_ptr = &null_logits;
      }

      const auto bres = b.score_decision_batch(dbreq, cancel);
      if (bres.cancelled || bres.questions.empty()) return std::nullopt;

      const double dt_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      decision_api::RawQuestionScore raw;
      raw.option_logits = bres.questions[0].option_logits;
      raw.full_logsumexp = bres.questions[0].full_logsumexp;
      auto dec = decision_api::evaluate_auto_think(q, raw, null_ptr, at_cfg, dt_ms);

      prompt.enable_thinking = dec.enable_thinking;
      gp.think_budget = dec.think_budget;
      {
        std::lock_guard<std::mutex> lk(srv_cfg_mu_);
        last_auto_think_json_ = decision_api::auto_think_to_json(dec);
        last_auto_think_json_["model"] = target;
      }
      push_log("[auto-think] " + target + " tier=" + dec.tier +
               " effort=" + std::to_string(dec.effort).substr(0, 4) +
               " budget=" + std::to_string(dec.think_budget) +
               " (" + std::to_string(static_cast<int>(std::llround(dec.decision_ms))) + "ms)");
      return dec;
    } catch (const std::exception& ex) {
      spdlog::warn("[autobrane-serve] auto-think skipped on {}: {}", target, ex.what());
      return std::nullopt;
    }
  };

  // ── OpenAI Chat Completions (/v1/chat/completions) ───────────────────────────────────────────
  svr.Post("/v1/chat/completions", [this, pinned_model_key, maybe_run_auto_think](
                                       const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const bool allow_load = is_auto_load_allowed(body);
      const bool unload_after = body.value("unload", false);
      if (!allow_load && coord_.active_model_id() != target) {
        res.status = 503;
        res.set_content(
            json({{"error",
                   {{"message", "model '" + target +
                                    "' is unloaded; POST /v1/load, click LOAD (L), or pass \"load\": true"},
                    {"type", "server_error"}}}})
                .dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
        return;
      }

      const bool stream = json_or<bool>(body, "stream", false);

      Prompt prompt;
      prompt.raw_text = build_prompt_text_from_messages(body);
      if (body.contains("messages")) prompt.messages_json = body["messages"].dump(-1, ' ', false, json::error_handler_t::replace);
      if (body.contains("tools") && body["tools"].is_array()) {
        json norm_tools = json::array();
        for (const auto& t : body["tools"]) {
          if (t.is_object() && !t.contains("type") && t.contains("name")) {
            json fn = {{"name", t["name"]}};
            if (t.contains("description")) fn["description"] = t["description"];
            if (t.contains("input_schema")) fn["parameters"] = t["input_schema"];
            norm_tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
          } else {
            norm_tools.push_back(t);
          }
        }
        prompt.tools_json = norm_tools.dump(-1, ' ', false, json::error_handler_t::replace);
      }
      if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        prompt.enable_thinking = body["enable_thinking"].get<bool>();
      }
      if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        const std::string re = body["reasoning_effort"].get<std::string>();
        if (decision_api::to_lower_ascii(re) != "auto") prompt.reasoning_effort = re;
      }

      GenerateParams gp;
      gp.max_new_tokens = json_or<int>(body, "max_tokens",
                                       json_or<int>(body, "max_completion_tokens", 1024));
      apply_sampling_from_request(body, gp.sampling);

      const auto* prof = cfg_.find_model(target);
      const std::string model_id_str = prof ? prof->model_id : target;
      const int run_id =
          live_hub_.begin_run("/v1/chat/completions", model_id_str, prompt.raw_text, 0, target);

      if (!stream) {
        std::optional<decision_api::AutoThinkDecision> at_dec;
        bool finished_run = false;
        double final_tps = 0.0;
        struct NonStreamCleanup {
          LiveOutputHub& hub;
          VRAMCoordinator& coord;
          int run_id;
          bool unload_after;
          bool& finished;
          double& tps;
          ~NonStreamCleanup() {
            if (!finished) {
              try {
                if (unload_after) coord.unload_all("post-request-error");
              } catch (...) {
              }
              hub.finish_run(run_id, tps);
            }
          }
        } cleanup{live_hub_, coord_, run_id, unload_after, finished_run, final_tps};
        auto stats = coord_.with_model(target, "chat_completions",
                                       [&](ModelBackend& b, std::atomic<bool>& cancel) {
                                         at_dec = maybe_run_auto_think(b, target, body, prompt, gp, cancel);
                                         int gen_n = 0;
                                         const auto t0 = std::chrono::steady_clock::now();
                                         return b.generate(
                                             prompt, gp,
                                             [&](const TokenDelta& d) {
                                               ++gen_n;
                                               const double dt = std::chrono::duration<double>(
                                                                     std::chrono::steady_clock::now() - t0)
                                                                     .count();
                                               live_hub_.append_delta(run_id, d.reasoning_text,
                                                                      d.text, gen_n,
                                                                      dt > 1e-4 ? gen_n / dt : 0.0,
                                                                      d.token_id, d.logprob,
                                                                      d.has_logprob, d.is_thinking);
                                               return !cancel.load();
                                             },
                                             cancel);
                                       });
        if (unload_after) coord_.unload_all("post-request");
        final_tps = stats.decode_tps();
        live_hub_.finish_run(run_id, final_tps);
        finished_run = true;
        json msg = {{"role", "assistant"}};
        if (stats.full_text.empty() && !stats.tool_calls.empty()) {
          msg["content"] = nullptr;
        } else {
          msg["content"] = stats.full_text;
        }
        if (!stats.full_reasoning.empty()) msg["reasoning_content"] = stats.full_reasoning;
        if (!stats.tool_calls.empty()) {
          json tc_arr = json::array();
          for (std::size_t i = 0; i < stats.tool_calls.size(); ++i) {
            const auto& tc = stats.tool_calls[i];
            tc_arr.push_back({
                {"id", tc.id.empty() ? ("call_" + std::to_string(run_id) + "_" + std::to_string(i)) : tc.id},
                {"type", "function"},
                {"function", {{"name", tc.name}, {"arguments", tc.arguments.empty() ? "{}" : tc.arguments}}},
            });
          }
          msg["tool_calls"] = std::move(tc_arr);
        }
        const std::string finish_reason =
            (!stats.tool_calls.empty() && stats.finish_reason != "cancelled")
                ? std::string("tool_calls")
                : stats.finish_reason;
        json resp = {
            {"id", "chatcmpl-" + std::to_string(run_id)},
            {"object", "chat.completion"},
            {"model", model_id_str},
            {"choices", json::array({{{"index", 0}, {"message", std::move(msg)}, {"finish_reason", finish_reason}}})},
            {"usage", {{"prompt_tokens", stats.prompt_tokens},
                       {"completion_tokens", stats.generated_tokens},
                       {"total_tokens", stats.prompt_tokens + stats.generated_tokens}}},
            {"timings", {{"prefill_tps", stats.prefill_tps()}, {"decode_tps", stats.decode_tps()}}},
        };
        if (at_dec.has_value()) {
          resp["auto_think"] = decision_api::auto_think_to_json(*at_dec);
        }
        res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
      } else {
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, target, model_id_str, body, prompt, gp, run_id, unload_after,
             maybe_run_auto_think](std::size_t, httplib::DataSink& sink) mutable {
              try {
                bool streamed_tool_calls = false;
                auto stats = coord_.with_model(
                    target, "chat_completions_stream",
                    [&](ModelBackend& b, std::atomic<bool>& cancel) {
                      auto at_dec = maybe_run_auto_think(b, target, body, prompt, gp, cancel);
                      if (at_dec.has_value()) {
                        json at_chunk = {
                            {"id", "chatcmpl-" + std::to_string(run_id)},
                            {"object", "chat.completion.chunk"},
                            {"model", model_id_str},
                            {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", nullptr}}})},
                            {"auto_think", decision_api::auto_think_to_json(*at_dec)},
                        };
                        const std::string line = "data: " + at_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        sink.write(line.data(), line.size());
                      }
                      int gen_n = 0;
                      const auto t0 = std::chrono::steady_clock::now();
                      return b.generate(
                          prompt, gp,
                          [&](const TokenDelta& d) {
                            ++gen_n;
                            const double dt = std::chrono::duration<double>(
                                                  std::chrono::steady_clock::now() - t0)
                                                  .count();
                            live_hub_.append_delta(run_id, d.reasoning_text, d.text, gen_n,
                                                   dt > 1e-4 ? gen_n / dt : 0.0,
                                                   d.token_id, d.logprob, d.has_logprob,
                                                   d.is_thinking);
                            json delta = json::object();
                            if (!d.reasoning_text.empty()) delta["reasoning_content"] = d.reasoning_text;
                            if (!d.text.empty()) delta["content"] = d.text;
                            if (!d.tool_calls.empty()) {
                              streamed_tool_calls = true;
                              json tc_arr = json::array();
                              for (const auto& tc : d.tool_calls) {
                                json fn = json::object();
                                if (!tc.name.empty()) fn["name"] = tc.name;
                                fn["arguments"] = tc.arguments;
                                json jtc = {{"index", tc.index}, {"function", std::move(fn)}};
                                if (!tc.id.empty()) {
                                  jtc["id"] = tc.id;
                                  jtc["type"] = "function";
                                } else if (!tc.name.empty()) {
                                  jtc["id"] = "call_" + std::to_string(run_id) + "_" + std::to_string(tc.index);
                                  jtc["type"] = "function";
                                }
                                tc_arr.push_back(std::move(jtc));
                              }
                              delta["tool_calls"] = std::move(tc_arr);
                            }
                            const float tok_ppl =
                                LiveOutputHub::logprob_to_ppl(d.logprob, d.has_logprob);
                            json chunk = {
                                {"id", "chatcmpl-" + std::to_string(run_id)},
                                {"object", "chat.completion.chunk"},
                                {"model", model_id_str},
                                {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", nullptr}}})},
                                {"autobrane", {{"token_id", d.token_id},
                                               {"logprob", d.logprob},
                                               {"ppl", tok_ppl},
                                               {"has_logprob", d.has_logprob},
                                               {"is_thinking", d.is_thinking}}},
                            };
                            const std::string line = "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            return sink.write(line.data(), line.size()) && !cancel.load();
                          },
                          cancel);
                    });
                if (unload_after) coord_.unload_all("post-request");
                live_hub_.finish_run(run_id, stats.decode_tps());
                if (!stats.tool_calls.empty() && !streamed_tool_calls) {
                  json tc_arr = json::array();
                  for (std::size_t i = 0; i < stats.tool_calls.size(); ++i) {
                    const auto& tc = stats.tool_calls[i];
                    tc_arr.push_back({
                        {"index", static_cast<int>(i)},
                        {"id", tc.id.empty() ? ("call_" + std::to_string(run_id) + "_" + std::to_string(i)) : tc.id},
                        {"type", "function"},
                        {"function", {{"name", tc.name}, {"arguments", tc.arguments.empty() ? "{}" : tc.arguments}}},
                    });
                  }
                  json tc_chunk = {
                      {"id", "chatcmpl-" + std::to_string(run_id)},
                      {"object", "chat.completion.chunk"},
                      {"model", model_id_str},
                      {"choices", json::array({{{"index", 0}, {"delta", {{"tool_calls", std::move(tc_arr)}}}, {"finish_reason", nullptr}}})},
                  };
                  const std::string line = "data: " + tc_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                  sink.write(line.data(), line.size());
                }
                const std::string finish_reason =
                    (!stats.tool_calls.empty() && stats.finish_reason != "cancelled")
                        ? std::string("tool_calls")
                        : stats.finish_reason;
                json fin_chunk = {
                    {"id", "chatcmpl-" + std::to_string(run_id)},
                    {"object", "chat.completion.chunk"},
                    {"model", model_id_str},
                    {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", finish_reason}}})},
                };
                const std::string fin_line = "data: " + fin_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                sink.write(fin_line.data(), fin_line.size());
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
              } catch (const std::exception& ex) {
                if (unload_after) {
                  try {
                    coord_.unload_all("post-request-error");
                  } catch (...) {
                  }
                }
                live_hub_.finish_run(run_id, 0.0);
                const std::string err =
                    "data: " + json({{"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                sink.write(err.data(), err.size());
              }
              sink.done();
              return true;
            });
      }
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Anthropic Messages API (/v1/messages) ────────────────────────────────────────────────────
  svr.Post("/v1/messages", [this, pinned_model_key, maybe_run_auto_think](
                               const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const bool allow_load = is_auto_load_allowed(body);
      const bool unload_after = body.value("unload", false);
      if (!allow_load && coord_.active_model_id() != target) {
        res.status = 503;
        res.set_content(
            json({{"error",
                   {{"message", "model '" + target +
                                    "' is unloaded; POST /v1/load, click LOAD (L), or pass \"load\": true"}}}})
                .dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
        return;
      }

      Prompt prompt;
      prompt.raw_text = build_prompt_text_from_messages(body);
      if (body.contains("messages")) prompt.messages_json = body["messages"].dump(-1, ' ', false, json::error_handler_t::replace);
      if (body.contains("tools") && body["tools"].is_array()) {
        json norm_tools = json::array();
        for (const auto& t : body["tools"]) {
          if (t.is_object() && !t.contains("type") && t.contains("name")) {
            json fn = {{"name", t["name"]}};
            if (t.contains("description")) fn["description"] = t["description"];
            if (t.contains("input_schema")) fn["parameters"] = t["input_schema"];
            norm_tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
          } else {
            norm_tools.push_back(t);
          }
        }
        prompt.tools_json = norm_tools.dump(-1, ' ', false, json::error_handler_t::replace);
      }
      GenerateParams gp;
      gp.max_new_tokens = json_or<int>(body, "max_tokens", 1024);
      apply_sampling_from_request(body, gp.sampling);

      const auto* prof = cfg_.find_model(target);
      const std::string model_id_str = prof ? prof->model_id : target;
      const int run_id =
          live_hub_.begin_run("/v1/messages", model_id_str, prompt.raw_text, 0, target);
      bool finished_msg_run = false;
      struct MsgCleanup {
        LiveOutputHub& hub;
        VRAMCoordinator& coord;
        int run_id;
        bool unload_after;
        bool& finished;
        ~MsgCleanup() {
          if (!finished) {
            try {
              if (unload_after) coord.unload_all("post-request-error");
            } catch (...) {
            }
            hub.finish_run(run_id, 0.0);
          }
        }
      } msg_cleanup{live_hub_, coord_, run_id, unload_after, finished_msg_run};
      std::optional<decision_api::AutoThinkDecision> at_dec;
      auto stats = coord_.with_model(target, "anthropic_messages",
                                     [&](ModelBackend& b, std::atomic<bool>& cancel) {
                                       at_dec = maybe_run_auto_think(b, target, body, prompt, gp, cancel);
                                       int gen_n = 0;
                                       const auto t0 = std::chrono::steady_clock::now();
                                       return b.generate(
                                           prompt, gp,
                                           [&](const TokenDelta& d) {
                                             ++gen_n;
                                             const double dt = std::chrono::duration<double>(
                                                                   std::chrono::steady_clock::now() - t0)
                                                                   .count();
                                             live_hub_.append_delta(run_id, d.reasoning_text,
                                                                    d.text, gen_n,
                                                                    dt > 1e-4 ? gen_n / dt : 0.0,
                                                                    d.token_id, d.logprob,
                                                                    d.has_logprob, d.is_thinking);
                                             return !cancel.load();
                                           },
                                           cancel);
                                     });
      if (unload_after) coord_.unload_all("post-request");
      live_hub_.finish_run(run_id, stats.decode_tps());
      finished_msg_run = true;
      json content = json::array();
      if (!stats.full_reasoning.empty()) {
        content.push_back({{"type", "thinking"}, {"thinking", stats.full_reasoning}});
      }
      if (!stats.full_text.empty() || stats.tool_calls.empty()) {
        content.push_back({{"type", "text"}, {"text", stats.full_text}});
      }
      for (std::size_t i = 0; i < stats.tool_calls.size(); ++i) {
        const auto& tc = stats.tool_calls[i];
        json input = json::object();
        if (!tc.arguments.empty()) {
          try {
            input = json::parse(tc.arguments);
          } catch (...) {
            input = json::object();
          }
        }
        content.push_back({
            {"type", "tool_use"},
            {"id", tc.id.empty() ? ("toolu_" + std::to_string(run_id) + "_" + std::to_string(i)) : tc.id},
            {"name", tc.name},
            {"input", std::move(input)},
        });
      }
      const std::string stop_reason =
          !stats.tool_calls.empty() ? "tool_use"
                                    : (stats.finish_reason == "length" ? "max_tokens" : "end_turn");
      json out = {
          {"id", "msg_autobrane"},
          {"type", "message"},
          {"role", "assistant"},
          {"model", target},
          {"content", std::move(content)},
          {"stop_reason", stop_reason},
          {"usage", {{"input_tokens", stats.prompt_tokens}, {"output_tokens", stats.generated_tokens}}},
      };
      if (at_dec.has_value()) {
        out["auto_think"] = decision_api::auto_think_to_json(*at_dec);
      }
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Zero-Output-Token Calibrated Decision API (/v1/decisions) & Live Hub ─────────────────────
  svr.Post("/v1/decisions", [this, pinned_model_key](const httplib::Request& req,
                                                     httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const bool allow_load = is_auto_load_allowed(body);
      const bool unload_after = body.value("unload", false);
      if (!allow_load && coord_.active_model_id() != target) {
        res.status = 503;
        res.set_content(
            json({{"ok", false},
                  {"error",
                   {{"message", "model '" + target +
                                    "' is unloaded; POST /v1/load, click LOAD (L), or pass \"load\": true"}}}})
                .dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
        return;
      }

      // Full calibrated zero-output-token batch schema (`input`/`context`/`messages` + `questions[]`)
      if (body.contains("questions") && body["questions"].is_array()) {
        const std::uint64_t req_id = ++decision_req_counter_;
        const auto t_total0 = std::chrono::steady_clock::now();
        const auto* prof = cfg_.find_model(target);
        const std::string model_id_str = prof ? prof->model_id : target;

        decision_api::ParsedDecisionRequest dreq;
        DecisionBatchRes batch_res;
        std::vector<std::vector<float>> null_logits_vec;
        double debias_ms = 0.0;
        bool use_pmi = false;

        try {
          coord_.with_model(target, "decisions_batch", [&](ModelBackend& b, std::atomic<bool>& cancel) {
            auto enc_plain = [&](const std::string& s) { return b.encode_plain_text(s); };
            dreq = decision_api::parse_request(body, enc_plain);
            use_pmi = (dreq.debias == "pmi");

            DecisionBatchReq dbreq;
            dbreq.system_prompt = dreq.system_prompt;
            dbreq.input_text = dreq.input_text;
            if (dreq.has_messages) dbreq.messages_json = dreq.messages.dump(-1, ' ', false, json::error_handler_t::replace);
            dbreq.enable_thinking = dreq.enable_thinking;
            dbreq.reuse_prefix = dreq.reuse_prefix;
            dbreq.answer_prefix = dreq.answer_prefix;
            dbreq.questions.reserve(dreq.questions.size());
            for (const auto& q : dreq.questions) {
              dbreq.questions.push_back(DecisionBatchQuestion{q.suffix_text, q.option_token_ids});
            }

            if (use_pmi) {
              const auto td0 = std::chrono::steady_clock::now();
              null_logits_vec.resize(dreq.questions.size());
              std::vector<std::size_t> missing_idx;
              DecisionBatchReq null_req = dbreq;
              null_req.null_mode = true;
              null_req.messages_json.clear();
              null_req.questions.clear();
              for (std::size_t i = 0; i < dreq.questions.size(); ++i) {
                const std::string ckey = target + "|" + dreq.questions[i].pmi_cache_key;
                if (!pmi_cache_.lookup(ckey, null_logits_vec[i])) {
                  missing_idx.push_back(i);
                  null_req.questions.push_back(dbreq.questions[i]);
                }
              }
              if (!null_req.questions.empty()) {
                const auto null_res = b.score_decision_batch(null_req, cancel);
                if (null_res.cancelled) {
                  batch_res.cancelled = true;
                  return;
                }
                for (std::size_t m = 0; m < missing_idx.size() && m < null_res.questions.size(); ++m) {
                  const std::size_t qi = missing_idx[m];
                  null_logits_vec[qi] = null_res.questions[m].option_logits;
                  pmi_cache_.store(target + "|" + dreq.questions[qi].pmi_cache_key,
                                   null_logits_vec[qi]);
                }
              }
              debias_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0)
                      .count();
            }

            batch_res = b.score_decision_batch(dbreq, cancel);
          });
        } catch (...) {
          if (unload_after) coord_.unload_all("post-request-error");
          throw;
        }
        if (unload_after) coord_.unload_all("post-request");

        if (batch_res.cancelled) {
          res.status = 503;
          res.set_content(json({{"ok", false}, {"error", {{"message", "decision scoring cancelled"}}}}).dump(-1, ' ', false, json::error_handler_t::replace),
                          "application/json");
          return;
        }

        const double total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0)
                .count();
        json results_arr = json::array();
        int total_q_toks = 0;
        for (std::size_t i = 0; i < dreq.questions.size() && i < batch_res.questions.size(); ++i) {
          decision_api::RawQuestionScore raw;
          raw.option_logits = batch_res.questions[i].option_logits;
          raw.full_logsumexp = batch_res.questions[i].full_logsumexp;
          total_q_toks += batch_res.questions[i].suffix_tokens;
          const std::vector<float>* null_ptr = use_pmi ? &null_logits_vec[i] : nullptr;
          results_arr.push_back(decision_api::build_question_result_json(
              dreq.questions[i], raw, null_ptr, dreq.temperature, dreq.return_logits));
        }

        push_log("[dec #" + std::to_string(req_id) + "] " + target + " questions=" +
                 std::to_string(dreq.questions.size()) + " prefix=" +
                 std::to_string(batch_res.prefix_tokens) + " tok, output_tokens=0, " +
                 std::to_string(static_cast<int>(std::llround(total_ms))) + "ms");

        json out = {
            {"ok", true},
            {"id", "dec-" + std::to_string(req_id)},
            {"object", "decision.batch"},
            {"created", static_cast<std::int64_t>(std::time(nullptr))},
            {"model", model_id_str},
            {"model_key", target},
            {"debias", dreq.debias},
            {"results", std::move(results_arr)},
            {"usage",
             {{"prefix_tokens", batch_res.prefix_tokens},
              {"reused_prefix_tokens", batch_res.reused_prefix_tokens},
              {"question_tokens", total_q_toks},
              {"output_tokens", 0},
              {"total_tokens", batch_res.prefix_tokens + total_q_toks}}},
            {"timings",
             {{"prefix_ms", batch_res.prefix_ms},
              {"questions_ms", batch_res.questions_ms},
              {"debias_ms", debias_ms},
              {"total_ms", total_ms}}},
        };
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        return;
      }

      // Backwards-compatible simple `{prompt/messages, choices}` schema
      DecisionRequest dr;
      dr.prompt.raw_text = build_prompt_text_from_messages(body);
      if (body.contains("choices") && body["choices"].is_array()) {
        for (const auto& c : body["choices"]) {
          dr.choices.push_back(
              DecisionChoice{c.is_string() ? c.get<std::string>() : c.value("label", ""), {}});
        }
      }
      auto result = coord_.with_model(target, "decisions",
                                      [&](ModelBackend& b, std::atomic<bool>&) {
                                        return b.eval_decisions(dr);
                                      });
      if (unload_after) coord_.unload_all("post-request");
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"best_index", result.best_index},
                            {"logprobs", result.logprobs},
                            {"probs", result.probs},
                            {"entropy", result.entropy},
                            {"usage", {{"output_tokens", 0}}}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Get("/v1/live/snapshot", [this](const httplib::Request&, httplib::Response& res) {
    res.set_content(live_hub_.snapshot_json().dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  // Real-time HTTP SSE live output stream (/v1/live)
  svr.Get("/v1/live", [this](const httplib::Request&, httplib::Response& res) {
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, last_ver = uint64_t{0}, sent_initial = false](std::size_t,
                                                             httplib::DataSink& sink) mutable {
          if (!running_.load(std::memory_order_acquire)) {
            sink.done();
            return false;
          }
          if (!sent_initial) {
            sent_initial = true;
            const auto snap = live_hub_.snapshot_json();
            last_ver = snap.value("version", uint64_t{0});
            const std::string evt = "data: " + snap.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
            return sink.write(evt.data(), evt.size());
          }
          const uint64_t next_ver = live_hub_.wait_update(last_ver, 500);
          if (!running_.load(std::memory_order_acquire)) {
            sink.done();
            return false;
          }
          if (next_ver != last_ver) {
            last_ver = next_ver;
            const std::string evt = "data: " + live_hub_.snapshot_json().dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
            return sink.write(evt.data(), evt.size());
          }
          const std::string ping = ": ping\n\n";
          return sink.write(ping.data(), ping.size());
        });
  });

  // Sequence NLL / Perplexity Evaluator (/v1/eval/nll)
  svr.Post("/v1/eval/nll", [this, pinned_model_key](const httplib::Request& req,
                                                    httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      double nll = 0.0;
      std::size_t n_toks = 0;
      int start_pos = 1;
      const auto t0 = std::chrono::steady_clock::now();
      coord_.with_model(target, "eval_nll", [&](ModelBackend& b, std::atomic<bool>&) {
        std::vector<int32_t> toks;
        if (body.contains("tokens") && body["tokens"].is_array()) {
          toks = body["tokens"].get<std::vector<int32_t>>();
          start_pos = body.value("start_pos", 1);
        } else if (body.contains("prefix") && body["prefix"].is_string() &&
                   body.contains("completion") && body["completion"].is_string()) {
          const auto ptoks = b.encode_plain_text(body["prefix"].get<std::string>());
          const auto ctoks = b.encode_plain_text(body["completion"].get<std::string>());
          toks = ptoks;
          toks.insert(toks.end(), ctoks.begin(), ctoks.end());
          start_pos = std::max(1, static_cast<int>(ptoks.size()));
        } else {
          const std::string text = body.value("text", body.value("prompt", ""));
          toks = b.encode_plain_text(text);
          start_pos = body.value("start_pos", 1);
        }
        n_toks = toks.size();
        if (toks.size() >= 2) {
          start_pos = std::clamp(start_pos, 1, static_cast<int>(toks.size()) - 1);
          nll = b.eval_nll_from(toks, start_pos);
        }
        return 0;
      });
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const double ppl = std::isfinite(nll) ? std::exp(std::clamp(nll, 0.0, 20.0)) : 0.0;
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"num_tokens", n_toks},
                            {"start_pos", start_pos},
                            {"scored_tokens", n_toks > static_cast<std::size_t>(start_pos)
                                                  ? (n_toks - static_cast<std::size_t>(start_pos))
                                                  : 0},
                            {"nll", nll},
                            {"perplexity", ppl},
                            {"elapsed_ms", ms}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // Recursive Loop-Pass & Macro-Breath Control (/v1/loop, /v1/loop/calibrate for Inkling & Choir)
  auto resolve_breath_lora_tag = [this](const std::string& target) -> std::string {
    const auto prof = coord_.model_profile(target);
    auto* b = coord_.find_backend(target);
    if (b && b->is_loaded()) {
      if (auto* lre = b->lora_ext()) {
        const auto ls = lre->lora_status();
        return make_breath_lora_tag(ls.name, ls.active, ls.scale);
      }
    }
    if (prof) {
      return make_breath_lora_tag(
          prof->lora_path.filename().string(),
          !prof->lora_path.empty() && std::abs(prof->lora_scale) > 1e-4f,
          prof->lora_scale);
    }
    return "base";
  };

  auto list_available_bridges = [this]() -> json {
    json arr = json::array();
    if (cfg_.data_dir.empty()) return arr;
    const auto bdir = cfg_.data_dir / "breath_bridges";
    std::error_code ec;
    if (!std::filesystem::exists(bdir, ec) || !std::filesystem::is_directory(bdir, ec)) return arr;
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(bdir, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == ".npz") {
        files.push_back(entry.path());
      }
    }
    std::sort(files.begin(), files.end());
    for (const auto& fp : files) {
      arr.push_back({{"name", fp.filename().string()}, {"path", fp.string()}});
    }
    return arr;
  };

  svr.Get("/v1/loop", [this, pinned_model_key, resolve_breath_lora_tag, list_available_bridges](
                          const httplib::Request& req, httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      const auto prof = coord_.model_profile(target);
      auto* b = coord_.find_backend(target);
      int passes = prof ? prof->loop_passes : 0;
      std::vector<int> supported;
      bool supports_breath = false;
      LoopBreathSpec bspec;
      if (b) {
        if (auto* le = b->loop_ext()) {
          supported = le->supported_loop_passes();
          if (b->is_loaded() && le->loop_passes() > 0) passes = le->loop_passes();
          supports_breath = le->supports_loop_breath();
          if (supports_breath) bspec = le->loop_breath();
        }
      }
      const std::string cur_lora_tag = resolve_breath_lora_tag(target);
      const bool mismatch = supports_breath && bspec.rank > 0 && !bspec.bridge_lora_tag.empty() &&
                            bspec.bridge_lora_tag != cur_lora_tag;
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"loop_passes", passes},
                            {"supported_loop_passes", supported},
                            {"supports_loop_breath", supports_breath},
                            {"breath_len", bspec.breath_len},
                            {"breath_beta", bspec.beta},
                            {"breath_mode", bspec.mode},
                            {"breath_rank", bspec.rank},
                            {"breath_alpha_id", bspec.alpha_id},
                            {"breath_has_gate", bspec.has_gate},
                            {"breath_bridge_path", bspec.bridge_path},
                            {"breath_bridge_lora_tag", bspec.bridge_lora_tag},
                            {"current_lora_tag", cur_lora_tag},
                            {"breath_lora_mismatch", mismatch},
                            {"available_breath_bridges", supports_breath ? list_available_bridges() : json::array()},
                            {"loaded", b != nullptr && b->is_loaded()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loop", [this, pinned_model_key, resolve_breath_lora_tag](
                           const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      auto* b = coord_.find_backend(target);
      const auto prof = coord_.model_profile(target);
      const bool save_cfg = body.value("save_config", false);
      int passes = prof ? prof->loop_passes : 3;
      if (b && b->is_loaded() && b->loop_ext() && b->loop_ext()->loop_passes() > 0) {
        passes = b->loop_ext()->loop_passes();
      }
      bool applied_live = false;
      if (body.contains("loop_passes") || body.contains("passes")) {
        passes = std::clamp(body.value("loop_passes", body.value("passes", passes)), 1, 24);
        coord_.update_model_profile(
            target, [&](ProfileConfig& p) { p.loop_passes = passes; }, save_cfg,
            /*mark_dirty_if_loaded=*/false);
        applied_live = coord_.apply_loop_passes(target, passes);
      }

      const bool has_breath_update =
          body.contains("breath_len") || body.contains("breath_beta") || body.contains("breath_mode") ||
          body.contains("breath_rank") || body.contains("breath_alpha_id") || body.contains("breath_has_gate") ||
          body.contains("breath_gate_b") || body.contains("breath_bridge") ||
          body.contains("breath_bridge_path") || body.value("clear_bridge", false);
      bool breath_applied_live = false;
      LoopBreathSpec bspec;
      if (b && b->loop_ext() && b->loop_ext()->supports_loop_breath()) {
        bspec = b->loop_ext()->loop_breath();
      }
      if (has_breath_update) {
        auto decode_f32_field = [](const json& obj, const char* key) -> std::vector<float> {
          if (!obj.contains(key) || !obj[key].is_string()) return {};
          const auto bytes = b64_decode(obj[key].get<std::string>());
          if (bytes.size() % sizeof(float) != 0) {
            throw std::invalid_argument(std::string("Invalid float32 base64 length for ") + key);
          }
          std::vector<float> out(bytes.size() / sizeof(float));
          if (!out.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
          return out;
        };
        auto clear_bridge_fields = [](LoopBreathSpec& s) {
          s.rank = 0;
          s.has_gate = false;
          s.alpha_id = 1.0f;
          s.gate_b = 0.0f;
          s.bridge_path.clear();
          s.bridge_lora_tag.clear();
          s.mu_in.clear();
          s.mu_out.clear();
          s.A.clear();
          s.B_T.clear();
          s.gate_w.clear();
        };

        if (body.contains("breath_len")) bspec.breath_len = body["breath_len"].get<int>();
        if (body.contains("breath_beta")) bspec.beta = body["breath_beta"].get<float>();
        if (body.contains("breath_mode")) bspec.mode = body["breath_mode"].get<int>();
        if (body.contains("breath_alpha_id")) bspec.alpha_id = body["breath_alpha_id"].get<float>();
        if (body.contains("breath_has_gate")) bspec.has_gate = body["breath_has_gate"].get<bool>();
        if (body.contains("breath_gate_b")) bspec.gate_b = body["breath_gate_b"].get<float>();

        const bool explicit_clear = body.value("clear_bridge", false) ||
                                    (body.contains("breath_rank") && body["breath_rank"].get<int>() == 0) ||
                                    (body.contains("breath_bridge") && body["breath_bridge"].is_null());
        if (explicit_clear) {
          clear_bridge_fields(bspec);
        }
        if (body.contains("breath_bridge_path") && body["breath_bridge_path"].is_string()) {
          const std::string raw_p = body["breath_bridge_path"].get<std::string>();
          if (raw_p.empty()) {
            clear_bridge_fields(bspec);
          } else {
            std::filesystem::path resolved = expand_tilde_path(raw_p);
            if (!resolved.is_absolute() && !std::filesystem::exists(resolved) && !cfg_.data_dir.empty()) {
              const auto cand = cfg_.data_dir / "breath_bridges" / resolved;
              if (std::filesystem::exists(cand)) resolved = cand;
            }
            if (!std::filesystem::exists(resolved)) {
              throw std::invalid_argument("Breath bridge file not found: " + resolved.string());
            }
            bspec.bridge_path = resolved.string();
            bspec.A.clear();
            bspec.B_T.clear();
            if (!body.contains("breath_alpha_id")) bspec.alpha_id = 0.0f;
          }
        }
        if (body.contains("breath_bridge") && body["breath_bridge"].is_object()) {
          const auto& br = body["breath_bridge"];
          bspec.bridge_path.clear();
          bspec.bridge_lora_tag.clear();
          bspec.rank = br.value("rank", 0);
          bspec.alpha_id = br.value("alpha_id", 1.0f);
          bspec.has_gate = br.value("has_gate", false);
          bspec.gate_b = br.value("gate_b", 0.0f);
          bspec.mu_in = decode_f32_field(br, "mu_in_b64");
          bspec.mu_out = decode_f32_field(br, "mu_out_b64");
          bspec.A = decode_f32_field(br, "A_b64");
          bspec.B_T = decode_f32_field(br, "B_T_b64");
          bspec.gate_w = decode_f32_field(br, "gate_w_b64");
        }
        // Smart auto-attach: if enabling Macro-Breath with no bridge attached yet, auto-load
        // a matching calibrated .npz bridge for the current LoRA state if one exists on disk.
        if (body.value("auto_load_bridge", true) && !explicit_clear && bspec.breath_len > 0 &&
            bspec.rank == 0 && bspec.bridge_path.empty() && !cfg_.data_dir.empty()) {
          const std::string tag = resolve_breath_lora_tag(target);
          const auto cand = cfg_.data_dir / "breath_bridges" / (target + "_" + tag + "_r256.npz");
          if (std::filesystem::exists(cand)) {
            bspec.bridge_path = cand.string();
            if (!body.contains("breath_alpha_id")) bspec.alpha_id = 0.0f;
          }
        }

        breath_applied_live = coord_.apply_loop_breath(target, bspec);
        if (b && b->loop_ext() && b->loop_ext()->supports_loop_breath()) {
          bspec = b->loop_ext()->loop_breath();
        }
        coord_.update_model_profile(
            target,
            [&](ProfileConfig& p) {
              p.breath_len = bspec.breath_len;
              p.breath_beta = bspec.beta;
              p.breath_mode = bspec.mode;
              p.breath_alpha_id = bspec.alpha_id;
              p.breath_bridge_path = bspec.bridge_path;
            },
            save_cfg, /*mark_dirty_if_loaded=*/false);
      }

      const std::string cur_lora_tag = resolve_breath_lora_tag(target);
      const bool mismatch = bspec.rank > 0 && !bspec.bridge_lora_tag.empty() &&
                            bspec.bridge_lora_tag != cur_lora_tag;
      push_log("Set loop_passes=" + std::to_string(passes) + " breath_len=" + std::to_string(bspec.breath_len) +
               " breath_beta=" + std::to_string(bspec.beta) + " rank=" + std::to_string(bspec.rank) + " on " +
               target + ((applied_live || breath_applied_live) ? " (live)" : " (saved)"));
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"loop_passes", passes},
                            {"applied_live", applied_live},
                            {"breath_len", bspec.breath_len},
                            {"breath_beta", bspec.beta},
                            {"breath_mode", bspec.mode},
                            {"breath_rank", bspec.rank},
                            {"breath_alpha_id", bspec.alpha_id},
                            {"breath_has_gate", bspec.has_gate},
                            {"breath_bridge_path", bspec.bridge_path},
                            {"breath_bridge_lora_tag", bspec.bridge_lora_tag},
                            {"current_lora_tag", cur_lora_tag},
                            {"breath_lora_mismatch", mismatch},
                            {"breath_applied_live", breath_applied_live}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // One-click native GPU Procrustes Breath Bridge Calibration (/v1/loop/calibrate)
  svr.Post("/v1/loop/calibrate", [this, pinned_model_key](const httplib::Request& req,
                                                          httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const int rank = std::clamp(body.value("rank", 256), 8, 256);
      const bool apply = body.value("apply", true);
      const bool save_cfg = body.value("save_config", false);
      const int target_passes = std::clamp(body.value("loop_passes", 6), 3, 18);
      const int target_breath_len = std::clamp(body.value("breath_len", 3), 0, 18);
      const float target_beta = std::clamp(body.value("breath_beta", 0.30f), 0.0f, 1.0f);
      const int target_mode = std::clamp(body.value("breath_mode", 0), 0, 1);
      const float target_alpha_id = std::clamp(body.value("breath_alpha_id", 0.0f), 0.0f, 1.0f);
      const std::string explicit_out = body.value("output_path", std::string());

      std::vector<std::string> prompts;
      if (body.contains("prompts") && body["prompts"].is_array() && !body["prompts"].empty()) {
        prompts = body["prompts"].get<std::vector<std::string>>();
      } else {
        prompts = default_breath_calibration_prompts();
      }

      const auto t0 = std::chrono::steady_clock::now();
      struct CalibOutcome {
        BreathBridgeData br;
        std::filesystem::path saved_path;
        LoopBreathSpec applied_spec;
        int final_passes = 3;
      };

      auto out = coord_.with_model(
          target, "loop_calibrate",
          [&](ModelBackend& b, std::atomic<bool>& cancel) -> CalibOutcome {
            auto* le = b.loop_ext();
            if (!le || !le->supports_loop_breath()) {
              throw std::invalid_argument("Model '" + target + "' does not support Macro-Breath looping");
            }
            const int prev_passes = le->loop_passes();
            const LoopBreathSpec prev_breath = le->loop_breath();

            std::string lora_tag = "base";
            if (auto* lre = b.lora_ext()) {
              const auto ls = lre->lora_status();
              lora_tag = make_breath_lora_tag(ls.name, ls.active, ls.scale);
            }

            // Capture clean (B1, E[2]) from stock 3-pass forward pass (visits 6 and 42)
            LoopBreathSpec clean_spec{};
            clean_spec.breath_len = 0;
            clean_spec.beta = 0.0f;
            le->set_loop_breath(clean_spec);
            if (le->loop_passes() != 3) {
              le->set_loop_passes(3);
            }

            ResidualExtractReq er;
            er.prompts = prompts;
            er.layers = {6, 42};
            er.pool = "all_tokens";
            er.readout = "final";
            er.cancel = &cancel;
            const auto batch = b.extract_residuals(er);
            if (batch.num_layers != 2 || batch.num_items < 32 || batch.hidden_dim <= 0) {
              le->set_loop_passes(prev_passes);
              le->set_loop_breath(prev_breath);
              throw std::runtime_error("Breath calibration extracted insufficient activations (tokens=" +
                                       std::to_string(batch.num_items) + ")");
            }

            const auto hw = coord_.hardware();
            BreathBridgeData br = fit_breath_bridge_procrustes_gpu(
                hw.primary_device, batch.data.data(), batch.num_items, batch.hidden_dim, rank, lora_tag);

            std::filesystem::path save_path;
            if (!explicit_out.empty()) {
              save_path = expand_tilde_path(explicit_out);
            } else {
              const auto bdir = (cfg_.data_dir.empty() ? std::filesystem::path(".") : cfg_.data_dir) / "breath_bridges";
              std::filesystem::create_directories(bdir);
              save_path = bdir / (target + "_" + lora_tag + "_r" + std::to_string(br.rank) + ".npz");
            }
            save_breath_bridge_npz(br, save_path);

            CalibOutcome res_out;
            res_out.br = std::move(br);
            res_out.saved_path = save_path;

            if (apply) {
              LoopBreathSpec next_spec{};
              next_spec.breath_len = target_breath_len;
              next_spec.beta = target_beta;
              next_spec.mode = target_mode;
              next_spec.alpha_id = target_alpha_id;
              next_spec.bridge_path = save_path.string();
              materialize_breath_spec(res_out.br, target_alpha_id, next_spec);
              le->set_loop_passes(target_passes);
              le->set_loop_breath(next_spec);
              res_out.applied_spec = le->loop_breath();
              res_out.final_passes = le->loop_passes();
            } else {
              le->set_loop_passes(prev_passes);
              le->set_loop_breath(prev_breath);
              res_out.applied_spec = le->loop_breath();
              res_out.final_passes = le->loop_passes();
            }
            return res_out;
          });

      if (apply) {
        coord_.update_model_profile(
            target,
            [&](ProfileConfig& p) {
              p.loop_passes = out.final_passes;
              p.breath_len = out.applied_spec.breath_len;
              p.breath_beta = out.applied_spec.beta;
              p.breath_mode = out.applied_spec.mode;
              p.breath_alpha_id = out.applied_spec.alpha_id;
              p.breath_bridge_path = out.saved_path;
            },
            save_cfg, /*mark_dirty_if_loaded=*/false);
      }

      const double elapsed_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const double aligned_angle_deg =
          std::acos(std::clamp(static_cast<double>(out.br.aligned_cos_e2_b1), -1.0, 1.0)) *
          180.0 / 3.14159265358979323846;

      push_log("Calibrated Macro-Breath bridge on " + target + " (" + out.br.lora_tag + ", " +
               std::to_string(out.br.n_tokens) + " tok, rank=" + std::to_string(out.br.rank) +
               ", cos " + std::to_string(out.br.raw_cos_e2_b1) + " -> " +
               std::to_string(out.br.aligned_cos_e2_b1) + ") in " + std::to_string(elapsed_s) + "s");

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"bridge_path", out.saved_path.string()},
                            {"bridge_name", out.saved_path.filename().string()},
                            {"lora_tag", out.br.lora_tag},
                            {"n_tokens", out.br.n_tokens},
                            {"rank", out.br.rank},
                            {"hidden_dim", out.br.hidden_dim},
                            {"raw_cos_e2_b1", out.br.raw_cos_e2_b1},
                            {"aligned_cos_e2_b1", out.br.aligned_cos_e2_b1},
                            {"phase_angle_deg", out.br.phase_angle_deg},
                            {"aligned_angle_deg", aligned_angle_deg},
                            {"elapsed_s", elapsed_s},
                            {"applied", apply},
                            {"loop_passes", out.final_passes},
                            {"breath_len", out.applied_spec.breath_len},
                            {"breath_beta", out.applied_spec.beta},
                            {"breath_mode", out.applied_spec.mode},
                            {"breath_alpha_id", out.applied_spec.alpha_id}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Universal PEFT LoRA Adapter Management (/v1/lora*) ───────────────────────────────────────
  auto build_lora_status_payload = [this](const std::string& target) -> json {
    const auto prof_opt = coord_.model_profile(target);
    const ProfileConfig prof = prof_opt ? *prof_opt : ProfileConfig{};
    const auto* b = coord_.find_backend(target);
    const bool loaded_on_gpu = (b != nullptr && b->is_loaded());
    LoraStatus ls;
    if (b) {
      if (auto* lre = const_cast<ModelBackend*>(b)->lora_ext()) {
        ls = lre->lora_status();
      }
    }
    const auto lora_root = cfg_.lora_dir.empty() ? (cfg_.data_dir / "loras") : cfg_.lora_dir;
    std::vector<std::filesystem::path> search_dirs = {lora_root};
    if (!prof.model_dir.empty()) {
      search_dirs.push_back(prof.model_dir / "loras");
      if (prof.model_dir.has_parent_path()) {
        search_dirs.push_back(prof.model_dir.parent_path() / "loras");
      }
    }
    if (!prof.lora_path.empty() && std::filesystem::exists(prof.lora_path)) {
      if (std::filesystem::is_directory(prof.lora_path)) search_dirs.push_back(prof.lora_path);
      else if (prof.lora_path.has_parent_path()) search_dirs.push_back(prof.lora_path.parent_path());
    }
    json avail = json::array();
    for (const auto& d : discover_lora_adapters(search_dirs)) {
      avail.push_back(lora_desc_to_json(d, prof.family));
    }
    return {
        {"ok", true},
        {"model", target},
        {"family", prof.family},
        {"supported", ls.supported},
        {"loaded_on_gpu", loaded_on_gpu},
        {"lora_dir", lora_root.string()},
        {"active", lora_status_to_json(ls)},
        {"configured",
         {
             {"path", prof.lora_path.string()},
             {"scale", prof.lora_scale},
             {"mode", prof.lora_mode},
             {"dtype", prof.lora_dtype},
         }},
        {"available", std::move(avail)},
    };
  };

  svr.Get("/v1/lora", [this, pinned_model_key, build_lora_status_payload](const httplib::Request& req,
                                                                          httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      res.set_content(build_lora_status_payload(target).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/lora/load", [this, pinned_model_key, build_lora_status_payload](const httplib::Request& req,
                                                                                httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof_opt = coord_.model_profile(target);
      if (!prof_opt) throw std::invalid_argument("Unknown model: " + target);

      const std::string path_str = body.value("path", prof_opt->lora_path.string());
      const float scale = std::clamp(body.value("scale", prof_opt->lora_scale), -4.0f, 4.0f);
      const std::string mode_str = body.value("mode", prof_opt->lora_mode);
      const std::string dtype_str = body.value("dtype", prof_opt->lora_dtype);
      const bool save_cfg = body.value("save_config", true);

      if (!path_str.empty() && !std::filesystem::exists(path_str)) {
        throw std::invalid_argument("LoRA path does not exist: " + path_str);
      }

      const LoraMode mode = parse_lora_mode(mode_str);
      const LoraStorageDtype dtype = parse_lora_dtype(dtype_str);

      const ProfileConfig prev_prof = *prof_opt;
      auto persist_lora_cfg = [&]() {
        coord_.update_model_profile(
            target,
            [&](ProfileConfig& p) {
              p.lora_path = path_str;
              p.lora_scale = scale;
              p.lora_mode = lora_mode_to_string(mode);
              p.lora_dtype = lora_dtype_to_string(dtype);
            },
            save_cfg,
            /*mark_dirty_if_loaded=*/false);
      };

      bool applied_live = false;
      bool reloaded = false;
      bool requires_reload = false;
      LoraStatus live_status;

      auto* b = coord_.find_backend(target);
      if (b && b->is_loaded()) {
        if (auto* lre = b->lora_ext()) {
          const LoraStatus cur = lre->lora_status();
          const bool currently_merged = cur.loaded && cur.mode == "merge";
          const bool need_reload = (mode == LoraMode::Merge) || currently_merged;
          if (!need_reload) {
            LoraLoadSpec spec;
            spec.path = path_str;
            spec.scale = scale;
            spec.mode = LoraMode::Runtime;
            spec.dtype = dtype;
            const auto st = coord_.try_with_loaded_model(target, /*wait_lock=*/true, [&](ModelBackend& mb) {
              if (auto* ext = mb.lora_ext()) {
                live_status = ext->set_lora(spec);
                applied_live = true;
              }
            });
            if (st != VRAMCoordinator::TryLoadedStatus::Ok) {
              requires_reload = true;
            }
            // Only persist config AFTER live validation/load succeeds (avoid poisoning startup on bad adapters).
            persist_lora_cfg();
          } else {
            persist_lora_cfg();
            const bool do_reload = body.value("reload", true);
            if (do_reload) {
              try {
                coord_.reload_model(target, "api:lora_merge_reload");
                reloaded = true;
                live_status = lre->lora_status();
              } catch (...) {
                // Roll back config.yaml if merge-mode reload failed so next startup isn't broken.
                coord_.update_model_profile(
                    target,
                    [&](ProfileConfig& p) {
                      p.lora_path = prev_prof.lora_path;
                      p.lora_scale = prev_prof.lora_scale;
                      p.lora_mode = prev_prof.lora_mode;
                      p.lora_dtype = prev_prof.lora_dtype;
                    },
                    save_cfg,
                    /*mark_dirty_if_loaded=*/false);
                throw;
              }
            } else {
              requires_reload = true;
            }
          }
        } else {
          persist_lora_cfg();
        }
      } else {
        persist_lora_cfg();
      }

      push_log("LoRA " + (path_str.empty() ? std::string("cleared") : std::filesystem::path(path_str).filename().string()) +
               " on " + target + " (mode=" + lora_mode_to_string(mode) + ", scale=" + std::to_string(scale) +
               (applied_live ? ", live)" : (reloaded ? ", reloaded)" : ", saved)")));

      json resp = build_lora_status_payload(target);
      resp["applied_live"] = applied_live;
      resp["reloaded"] = reloaded;
      resp["requires_reload"] = requires_reload;
      res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/lora/scale", [this, pinned_model_key, build_lora_status_payload](const httplib::Request& req,
                                                                                 httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const float scale = std::clamp(body.value("scale", 1.0f), -4.0f, 4.0f);
      const bool save_cfg = body.value("save_config", false);

      coord_.update_model_profile(
          target, [&](ProfileConfig& p) { p.lora_scale = scale; }, save_cfg,
          /*mark_dirty_if_loaded=*/false);

      bool applied_live = false;
      const auto st = coord_.try_with_loaded_model(target, /*wait_lock=*/true, [&](ModelBackend& mb) {
        if (auto* ext = mb.lora_ext()) {
          ext->set_lora_scale(scale);
          applied_live = true;
        }
      });
      (void)st;

      json resp = build_lora_status_payload(target);
      resp["applied_live"] = applied_live;
      res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/lora/unload", [this, pinned_model_key, build_lora_status_payload](const httplib::Request& req,
                                                                                  httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const bool save_cfg = body.value("save_config", true);

      coord_.update_model_profile(
          target, [&](ProfileConfig& p) { p.lora_path.clear(); }, save_cfg,
          /*mark_dirty_if_loaded=*/false);

      bool applied_live = false;
      bool reloaded = false;
      auto* b = coord_.find_backend(target);
      if (b && b->is_loaded()) {
        if (auto* lre = b->lora_ext()) {
          const LoraStatus cur = lre->lora_status();
          if (cur.loaded && cur.mode == "merge") {
            if (body.value("reload", true)) {
              coord_.reload_model(target, "api:lora_unload_reload");
              reloaded = true;
            }
          } else {
            coord_.try_with_loaded_model(target, /*wait_lock=*/true, [&](ModelBackend& mb) {
              if (auto* ext = mb.lora_ext()) {
                ext->clear_lora();
                applied_live = true;
              }
            });
          }
        }
      }

      push_log("Cleared LoRA on " + target + (applied_live ? " (live)" : (reloaded ? " (reloaded)" : " (saved)")));
      json resp = build_lora_status_payload(target);
      resp["applied_live"] = applied_live;
      resp["reloaded"] = reloaded;
      res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/lora/download", [this, pinned_model_key](const httplib::Request& req,
                                                         httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      std::string repo_id = body.value("repo_id", body.value("hf_repo_id", ""));
      // Accept full https://huggingface.co/<org>/<repo> URLs as well as <org>/<repo>
      const std::string hf_prefix = "https://huggingface.co/";
      if (repo_id.rfind(hf_prefix, 0) == 0) repo_id = repo_id.substr(hf_prefix.size());
      while (!repo_id.empty() && repo_id.back() == '/') repo_id.pop_back();
      if (repo_id.empty() || repo_id.find('/') == std::string::npos) {
        throw std::invalid_argument("repo_id must be 'org/name' or a HuggingFace URL");
      }

      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const std::string slug = repo_id.substr(repo_id.rfind('/') + 1);
      const auto lora_root = cfg_.lora_dir.empty() ? (cfg_.data_dir / "loras") : cfg_.lora_dir;

      SetupPrepareReq sr;
      sr.model_key = target;
      sr.hf_repo_id = repo_id;
      sr.target_dir = body.contains("target_dir") && body["target_dir"].is_string() &&
                              !body["target_dir"].get<std::string>().empty()
                          ? expand_tilde_path(body["target_dir"].get<std::string>())
                          : (lora_root / slug);
      sr.download_from_hf = true;
      sr.build_nvfp4_pack = false;
      sr.is_lora_adapter = true;
      sr.hf_token = body.value("hf_token", "");

      const bool auto_select = body.value("auto_select", true);
      if (auto_select) {
        sr.on_complete = [this, target](const std::filesystem::path& out_dir) {
          coord_.update_model_profile(
              target,
              [&](ProfileConfig& p) {
                p.lora_path = out_dir;
                if (p.lora_mode.empty()) p.lora_mode = "runtime";
                if (p.lora_dtype.empty()) p.lora_dtype = "auto";
              },
              /*save_to_disk=*/true,
              /*mark_dirty_if_loaded=*/false);
          push_log("Downloaded LoRA adapter to " + out_dir.string() + " (selected for " + target + ")");
        };
      }

      const std::string jid = setup_.start_prepare(sr);
      push_log("Started LoRA download job " + jid + " for " + repo_id + " -> " + sr.target_dir.string());
      res.set_content(json({{"ok", true},
                            {"job_id", jid},
                            {"repo_id", repo_id},
                            {"target_dir", sr.target_dir.string()},
                            {"model", target}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Universal Logit Lens & Jacobian Lens ─────────────────────────────────────────────────────
  svr.Post("/v1/lens/logit", [this, pinned_model_key](const httplib::Request& req,
                                                      httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      LogitLensReq lr;
      lr.prompt.raw_text = body.value("prompt", "");
      lr.top_k = body.value("top_k", 8);
      lr.max_positions = body.value("max_positions", 48);
      if (body.contains("layers") && body["layers"].is_array()) {
        lr.layers = body["layers"].get<std::vector<int>>();
      }
      if (body.contains("track_tokens") && body["track_tokens"].is_array()) {
        lr.track_tokens = body["track_tokens"].get<std::vector<int32_t>>();
      }
      auto out = coord_.with_model(target, "logit_lens",
                                   [&](ModelBackend& b, std::atomic<bool>&) {
                                     return b.run_logit_lens(lr);
                                   });
      json cells = json::array();
      for (const auto& c : out.cells) {
        json tk = json::array();
        for (const auto& p : c.top_k) {
          tk.push_back({{"id", p.token_id}, {"text", p.text}, {"prob", p.prob}, {"logit", p.logit}});
        }
        cells.push_back({{"layer", c.layer},
                         {"pos", c.pos},
                         {"entropy", c.entropy},
                         {"kl_to_final", c.kl_to_final},
                         {"top_k", std::move(tk)},
                         {"tracked_probs", c.tracked_probs},
                         {"tracked_ranks", c.tracked_ranks}});
      }
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"layers", out.layers},
                            {"layer_labels", out.layer_labels},
                            {"prompt_tokens", out.prompt_token_texts},
                            {"cells", std::move(cells)},
                            {"elapsed_ms", out.elapsed_ms}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/lens/jacobian", [this, pinned_model_key](const httplib::Request& req,
                                                         httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      JacobianLensReq jr;
      jr.prompt.raw_text = body.value("prompt", "");
      const std::string m = body.value("mode", "spectrum");
      if (m == "causal" || m == "token_causal") jr.mode = JacobianMode::TokenCausal;
      else if (m == "concept" || m == "concept_logit") jr.mode = JacobianMode::ConceptLogit;
      else if (m == "rs_lens") jr.mode = JacobianMode::RSLensCompare;
      else jr.mode = JacobianMode::LayerSpectrum;
      jr.src_layer = body.value("src_layer", 0);
      jr.dst_layer = body.value("dst_layer", -1);
      jr.token_pos = body.value("token_pos", -1);
      jr.rank = std::clamp(body.value("rank", 8), 1, 24);
      jr.top_k = std::clamp(body.value("top_k", 8), 1, 32);
      jr.eps_scale = body.value("eps_scale", 1e-3f);
      jr.hub_strip = body.value("hub_strip", true);

      auto out = coord_.with_model(target, "jacobian_lens",
                                   [&](ModelBackend& b, std::atomic<bool>&) {
                                     return b.run_jacobian_lens(jr);
                                   });
      // Populate aggregate metrics for TokenCausal mode when backends leave them unset.
      if (out.causal_dim > 0 &&
          out.causal_matrix.size() >= static_cast<std::size_t>(out.causal_dim) * out.causal_dim &&
          out.frobenius_est <= 0.0f && out.max_contraction <= 0.0f) {
        const int n = out.causal_dim;
        double frob2 = 0.0;
        double max_v = 0.0;
        double sum_v = 0.0;
        for (int r = 0; r < n; ++r) {
          for (int c = 0; c <= r; ++c) {
            const double v = std::max(
                0.0, static_cast<double>(out.causal_matrix[static_cast<std::size_t>(r) * n + c]));
            frob2 += v * v;
            if (v > max_v) max_v = v;
            sum_v += v;
          }
        }
        out.frobenius_est = static_cast<float>(std::sqrt(frob2));
        out.max_contraction = static_cast<float>(max_v);
        if (frob2 > 1e-18) {
          double ent = 0.0;
          for (int r = 0; r < n; ++r) {
            double row_e = 0.0;
            for (int c = 0; c <= r; ++c) {
              const double v = std::max(
                  0.0, static_cast<double>(out.causal_matrix[static_cast<std::size_t>(r) * n + c]));
              row_e += v * v;
            }
            const double p = row_e / frob2;
            if (p > 1e-12) ent -= p * std::log(p);
          }
          out.rank_me = static_cast<float>(std::exp(ent));
        } else if (sum_v <= 0.0) {
          out.rank_me = 0.0f;
        }
      }
      auto ser_toks = [](const std::vector<LogitLensTokenProb>& v) {
        json arr = json::array();
        for (const auto& t : v) {
          arr.push_back({{"id", t.token_id}, {"text", t.text}, {"prob", t.prob}, {"logit", t.logit}});
        }
        return arr;
      };
      json modes = json::array();
      for (const auto& md : out.modes) {
        modes.push_back({
            {"index", md.index},
            {"sigma", md.sigma},
            {"lyapunov", md.lyapunov},
            {"input_vocab", ser_toks(md.input_vocab)},
            {"output_vocab", ser_toks(md.output_vocab)},
        });
      }
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"src_layer", out.src_layer},
                            {"dst_layer", out.dst_layer},
                            {"token_pos", out.token_pos},
                            {"rank_me", out.rank_me},
                            {"frobenius_est", out.frobenius_est},
                            {"max_contraction", out.max_contraction},
                            {"modes", std::move(modes)},
                            {"causal_dim", out.causal_dim},
                            {"token_texts", out.token_texts},
                            {"causal_matrix", out.causal_matrix},
                            {"has_rs_pack", out.has_rs_pack},
                            {"vocab_skew", out.vocab_skew},
                            {"depth_band", out.depth_band},
                            {"r_lens_top", ser_toks(out.r_lens_top)},
                            {"s_lens_top", ser_toks(out.s_lens_top)},
                            {"elapsed_ms", out.elapsed_ms}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Per-Model Autobrane Endpoints (Sculpt Locks, SelfIE, Extract, Steering, Lexotomy) ────────
  // Control-Brane dynamical operator (/v1/control_brane)
  auto control_brane_summary = [](const std::string& target, bool supported,
                                  const ControlBraneSpec& spec) -> json {
    json layers = json::array();
    for (const auto& ls : spec.layers) {
      layers.push_back({{"layer", ls.layer},
                        {"hidden_dim", ls.hidden_dim},
                        {"rank", ls.rank},
                        {"nonlinear", ls.nonlinear},
                        {"has_gate", ls.has_gate},
                        {"layer_scale", ls.layer_scale},
                        {"max_rms_ratio", ls.max_rms_ratio}});
    }
    const bool active = supported && !spec.layers.empty() && std::fabs(spec.scale) >= 1e-6f;
    return {{"ok", true},
            {"model", target},
            {"supported", supported},
            {"active", active},
            {"name", spec.name},
            {"source", spec.source},
            {"mode", spec.mode},
            {"scale", spec.scale},
            {"num_layers", spec.layers.size()},
            {"layers", std::move(layers)}};
  };

  svr.Get("/v1/control_brane", [this, pinned_model_key, control_brane_summary](
                                   const httplib::Request& req, httplib::Response& res) {
    const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
    auto* b = coord_.find_backend(target);
    const bool supported = (b != nullptr && b->supports_control_brane());
    res.set_content(control_brane_summary(target, supported, coord_.armed_control_brane(target))
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
  });

  svr.Post("/v1/control_brane", [this, pinned_model_key, control_brane_summary](
                                    const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      auto* b = coord_.find_backend(target);
      const bool supported = (b != nullptr && b->supports_control_brane());
      if (!supported) {
        res.status = 400;
        res.set_content(
            json({{"ok", false}, {"error", "Control-Brane is not supported on model " + target}})
                .dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
        return;
      }
      auto decode_f32 = [](const json& obj, const char* key) -> std::vector<float> {
        if (!obj.contains(key) || !obj[key].is_string()) return {};
        const auto bytes = b64_decode(obj[key].get<std::string>());
        if (bytes.empty() || (bytes.size() % sizeof(float)) != 0) return {};
        std::vector<float> out(bytes.size() / sizeof(float));
        std::memcpy(out.data(), bytes.data(), bytes.size());
        return out;
      };
      ControlBraneSpec spec;
      if (body.value("clear", false)) {
        spec = ControlBraneSpec{};
      } else if (!body.contains("layers") && body.contains("scale")) {
        // Hot-adjust global gain on the currently armed Control-Brane
        spec = coord_.armed_control_brane(target);
        spec.scale = body.value("scale", spec.scale);
      } else {
        spec.name = body.value("name", "control-brane");
        spec.source = body.value("source", "");
        spec.mode = body.value("mode", "linear");
        spec.scale = body.value("scale", 1.0f);
        if (body.contains("layers") && body["layers"].is_array()) {
          for (const auto& item : body["layers"]) {
            ControlBraneLayerSpec ls;
            ls.layer = item.value("layer", 0);
            ls.hidden_dim = item.value("hidden_dim", 0);
            ls.rank = item.value("rank", 0);
            ls.nonlinear = item.value("nonlinear", false);
            ls.has_gate = item.value("has_gate", false);
            ls.layer_scale = item.value("layer_scale", 1.0f);
            ls.max_rms_ratio = item.value("max_rms_ratio", 0.25f);
            ls.gate_b = item.value("gate_b", 0.0f);
            ls.mu = decode_f32(item, "mu_b64");
            ls.A = decode_f32(item, "A_b64");
            ls.c = decode_f32(item, "c_b64");
            ls.B_T = decode_f32(item, "B_T_b64");
            ls.bias = decode_f32(item, "bias_b64");
            ls.gate_w = decode_f32(item, "gate_w_b64");
            spec.layers.push_back(std::move(ls));
          }
        }
      }
      coord_.set_armed_control_brane(target, spec, true);
      res.set_content(control_brane_summary(target, true, spec)
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Get("/v1/autobrane/sculpt_locks", [this, pinned_model_key](const httplib::Request& req,
                                                                 httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      const auto locks = coord_.armed_sculpt_locks(target);
      json arr = json::array();
      for (const auto& sp : locks) arr.push_back(lock_to_json(sp));
      res.set_content(json({{"ok", true}, {"model", target}, {"count", arr.size()}, {"locks", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/autobrane/sculpt_locks", [this, pinned_model_key](const httplib::Request& req,
                                                                  httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prev_locks = coord_.armed_sculpt_locks(target);
      std::unordered_map<std::string, std::vector<float>> prev_dirs;
      for (const auto& pl : prev_locks) {
        if (!pl.id.empty() && !pl.direction.empty()) prev_dirs[pl.id] = pl.direction;
      }
      std::vector<SculptLockSpec> locks;
      if (!body.value("clear", false) && body.contains("locks") && body["locks"].is_array()) {
        for (const auto& item : body["locks"]) {
          SculptLockSpec sp;
          sp.id = item.value("id", "pin");
          sp.label = item.value("label", sp.id);
          sp.concept_id = item.value("concept_id", -1);
          sp.strength = item.value("strength", 0.0f);
          sp.directional_ablate = item.value("directional_ablate", false);
          sp.layer_start = item.value("layer_start", 0);
          sp.layer_end = item.value("layer_end", -1);
          sp.origin = item.value("origin", "local");
          if (item.contains("vector_b64") && item["vector_b64"].is_string()) {
            const auto bytes = b64_decode(item["vector_b64"].get<std::string>());
            sp.direction.resize(bytes.size() / sizeof(float));
            if (!sp.direction.empty()) std::memcpy(sp.direction.data(), bytes.data(), sp.direction.size() * 4);
          } else if (item.contains("vector") && item["vector"].is_array()) {
            sp.direction = item["vector"].get<std::vector<float>>();
          } else if (auto pit = prev_dirs.find(sp.id); pit != prev_dirs.end()) {
            // Preserve existing GPU steering vector when a UI edit omits vector_b64 (e.g. strength drag after tab switch).
            sp.direction = pit->second;
          }
          locks.push_back(std::move(sp));
        }
      }
      coord_.set_armed_sculpt_locks(target, locks, true);
      json arr = json::array();
      for (const auto& sp : locks) arr.push_back(lock_to_json(sp));
      res.set_content(json({{"ok", true}, {"model", target}, {"count", arr.size()}, {"locks", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/autobrane/extract", [this, pinned_model_key](const httplib::Request& req,
                                                             httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      ResidualExtractReq er;
      er.prompts = body.at("prompts").get<std::vector<std::string>>();
      if (body.contains("layers") && body["layers"].is_array()) {
        er.layers = body["layers"].get<std::vector<int>>();
      }
      er.pool = body.value("pool", "mean");
      er.readout = body.value("readout", "final");
      auto batch = coord_.with_model(target, "autobrane_extract",
                                     [&](ModelBackend& b, std::atomic<bool>&) {
                                       return b.extract_residuals(er);
                                     });
      res.set_content(json({{"ok", true},
                            {"num_items", batch.num_items},
                            {"num_layers", batch.num_layers},
                            {"hidden_dim", batch.hidden_dim},
                            {"layers", batch.layer_indices},
                            {"layer_labels", batch.layer_labels},
                            {"token_texts", batch.token_texts},
                            {"data_b64", b64_encode(reinterpret_cast<const uint8_t*>(batch.data.data()),
                                                    batch.data.size() * sizeof(float))}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // High-throughput binary BF16 residual extraction for Stage 2 Native Top-K SAE harvesting.
  // Wire format: [uint32_t header_len][UTF-8 JSON header][raw uint16_t BF16 data (num_items * num_layers * hidden_dim)]
  svr.Post("/v1/autobrane/extract_bf16", [this, pinned_model_key](const httplib::Request& req,
                                                                  httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      ResidualExtractReq er;
      er.prompts = body.at("prompts").get<std::vector<std::string>>();
      if (body.contains("layers") && body["layers"].is_array()) {
        er.layers = body["layers"].get<std::vector<int>>();
      }
      er.pool = body.value("pool", "all_tokens");
      er.readout = body.value("readout", "final");
      const bool include_tokens = body.value("include_tokens", false);

      auto batch = coord_.with_model(target, "autobrane_extract_bf16",
                                     [&](ModelBackend& b, std::atomic<bool>&) {
                                       return b.extract_residuals(er);
                                     });

      json hdr = {{"ok", true},
                  {"num_items", batch.num_items},
                  {"num_layers", batch.num_layers},
                  {"hidden_dim", batch.hidden_dim},
                  {"layers", batch.layer_indices},
                  {"layer_labels", batch.layer_labels},
                  {"item_token_counts", batch.item_token_counts}};
      if (include_tokens) {
        hdr["token_texts"] = batch.token_texts;
      }
      const std::string hdr_str = hdr.dump(-1, ' ', false, json::error_handler_t::replace);
      const uint32_t hdr_len = static_cast<uint32_t>(hdr_str.size());
      const std::size_t n_elems = batch.data.size();

      std::string out_bin;
      out_bin.resize(4 + hdr_len + n_elems * sizeof(uint16_t));
      std::memcpy(out_bin.data(), &hdr_len, 4);
      std::memcpy(out_bin.data() + 4, hdr_str.data(), hdr_len);
      uint16_t* dst = reinterpret_cast<uint16_t*>(out_bin.data() + 4 + hdr_len);
      const float* src = batch.data.data();
      for (std::size_t i = 0; i < n_elems; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, sizeof(uint32_t));
        // Round-to-nearest-even FP32 -> BF16
        const uint32_t lsb = (u >> 16) & 1u;
        const uint32_t rounded = u + 0x7FFFu + lsb;
        dst[i] = static_cast<uint16_t>(rounded >> 16);
      }
      res.set_content(std::move(out_bin), "application/octet-stream");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/autobrane/decode_peak", [this, pinned_model_key](const httplib::Request& req,
                                                                 httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      SelfIEReq sr;
      sr.inject_layer = body.value("inject_block", body.value("inject_layer", -1));
      sr.max_tokens = std::clamp(body.value("max_tokens", 8), 2, 24);
      sr.wait_lock = body.value("wait", false);
      sr.prefix_override = body.value("prefix_override", "");
      sr.suffix_override = body.value("suffix_override", "");
      if (body.contains("residual_b64") && body["residual_b64"].is_string()) {
        const auto bytes = b64_decode(body["residual_b64"].get<std::string>());
        sr.residual.resize(bytes.size() / sizeof(float));
        if (!sr.residual.empty()) std::memcpy(sr.residual.data(), bytes.data(), sr.residual.size() * 4);
      } else if (body.contains("residual") && body["residual"].is_array()) {
        sr.residual = body["residual"].get<std::vector<float>>();
      }

      SelfIEResult out;
      const auto st = coord_.try_with_loaded_model(
          target, sr.wait_lock, [&](ModelBackend& b) { out = b.decode_peak(sr); });
      if (st == VRAMCoordinator::TryLoadedStatus::NotLoaded) {
        res.set_content(json({{"ok", false},
                              {"unloaded", true},
                              {"model", target},
                              {"error", "Model not loaded in VRAM"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (st == VRAMCoordinator::TryLoadedStatus::Busy) {
        res.set_content(json({{"ok", false},
                              {"busy", true},
                              {"model", target},
                              {"error", "GPU busy"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (out.verbalization.empty() && out.token_ids.empty()) {
        res.set_content(json({{"ok", false},
                              {"busy", true},
                              {"model", target},
                              {"error", "GPU busy"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"text", out.verbalization},
                            {"raw", out.verbalization},
                            {"token_ids", out.token_ids},
                            {"latency_ms", out.latency_ms}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      const std::string msg = ex.what();
      const bool is_busy = (msg.find("busy") != std::string::npos ||
                            msg.find("Busy") != std::string::npos);
      res.status = is_busy ? 200 : 400;
      res.set_content(json({{"ok", false}, {"busy", is_busy}, {"error", msg}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/autobrane/super_selfie", [this, pinned_model_key](const httplib::Request& req,
                                                                  httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);

      SuperSelfIEReq sr;
      sr.count = body.value("count", 0);
      sr.hidden_dim = body.value("hidden_dim", 0);
      sr.top_k = std::clamp(body.value("top_k", 6), 1, 16);
      sr.max_tokens = std::clamp(body.value("max_tokens", 8), 2, 24);
      sr.inject_layer = body.value("inject_block", body.value("inject_layer", -1));
      sr.patchscope_limit = std::clamp(body.value("patchscope_limit", 8), 1, 64);
      sr.contrastive_alpha = std::clamp(body.value("contrastive_alpha", 0.70f), 0.0f, 1.0f);
      sr.dedup_cos_thresh = std::clamp(body.value("dedup_cos_thresh", 0.94f), 0.50f, 1.0f);
      sr.subtract_batch_mean = body.value("subtract_batch_mean", false);
      sr.mean_peel_weight = std::clamp(body.value("mean_peel_weight", 0.65f), 0.0f, 0.98f);
      sr.wait_lock = body.value("wait", false);

      const std::string mode_str = body.value("mode", "simd");
      if (mode_str == "hybrid") {
        sr.mode = SuperSelfIEMode::Hybrid;
      } else if (mode_str == "patchscope") {
        sr.mode = SuperSelfIEMode::Patchscope;
      } else {
        sr.mode = SuperSelfIEMode::SimdVocab;
      }

      if (body.contains("residuals_b64") && body["residuals_b64"].is_string()) {
        const auto bytes = b64_decode(body["residuals_b64"].get<std::string>());
        sr.residuals.resize(bytes.size() / sizeof(float));
        if (!sr.residuals.empty()) {
          std::memcpy(sr.residuals.data(), bytes.data(), sr.residuals.size() * sizeof(float));
        }
      } else if (body.contains("residuals") && body["residuals"].is_array()) {
        const auto& arr = body["residuals"];
        if (!arr.empty() && arr[0].is_array()) {
          sr.count = static_cast<int>(arr.size());
          sr.hidden_dim = static_cast<int>(arr[0].size());
          sr.residuals.reserve(static_cast<std::size_t>(sr.count) * static_cast<std::size_t>(sr.hidden_dim));
          for (const auto& row : arr) {
            for (const auto& v : row) sr.residuals.push_back(v.get<float>());
          }
        } else {
          sr.residuals = arr.get<std::vector<float>>();
        }
      }

      if (sr.residuals.empty()) {
        throw std::invalid_argument("super_selfie requires non-empty residuals_b64 or residuals");
      }

      SuperSelfIEResult out;
      const auto st = coord_.try_with_loaded_model(
          target, sr.wait_lock, [&](ModelBackend& b) {
            const int model_h = b.info().hidden_dim;
            if (sr.hidden_dim <= 0) sr.hidden_dim = model_h;
            if (sr.count <= 0 && sr.hidden_dim > 0) {
              sr.count = static_cast<int>(sr.residuals.size()) / sr.hidden_dim;
            }
            if (sr.count > 256) {
              throw std::invalid_argument("super_selfie supports at most 256 positions per batch");
            }
            const int dev_id = coord_.hardware().has_primary_gpu()
                                   ? coord_.hardware().primary_device
                                   : -1;
            out = SuperSelfIEEngine::run(b, sr, dev_id);
          });
      if (st == VRAMCoordinator::TryLoadedStatus::NotLoaded) {
        res.set_content(json({{"ok", false},
                              {"unloaded", true},
                              {"model", target},
                              {"error", "Model not loaded in VRAM"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (st == VRAMCoordinator::TryLoadedStatus::Busy) {
        res.set_content(json({{"ok", false},
                              {"busy", true},
                              {"model", target},
                              {"error", "GPU busy"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }

      json j_pos = json::array();
      for (const auto& p : out.positions) {
        json j_toks = json::array();
        for (const auto& tk : p.top_tokens) {
          j_toks.push_back({{"id", tk.token_id},
                            {"text", tk.text},
                            {"prob", tk.prob},
                            {"logit", tk.logit},
                            {"contrastive_logit", tk.contrastive_logit}});
        }
        j_pos.push_back({{"index", p.index},
                         {"basin_id", p.basin_id},
                         {"label", p.label},
                         {"simd_label", p.simd_label},
                         {"patchscope_label", p.patchscope_label},
                         {"confidence", p.confidence},
                         {"entropy", p.entropy},
                         {"peak_logit", p.peak_logit},
                         {"saliency", p.saliency},
                         {"top_tokens", std::move(j_toks)}});
      }

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"method", out.method},
                            {"count", static_cast<int>(out.positions.size())},
                            {"unique_basins", out.unique_basins},
                            {"patchscope_decoded", out.patchscope_decoded},
                            {"prep_ms", out.prep_ms},
                            {"gemm_ms", out.gemm_ms},
                            {"simd_ms", out.simd_ms},
                            {"patchscope_ms", out.patchscope_ms},
                            {"latency_ms", out.total_ms},
                            {"positions_per_sec", out.positions_per_sec},
                            {"positions", std::move(j_pos)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      const std::string msg = ex.what();
      const bool is_busy = (msg.find("busy") != std::string::npos ||
                            msg.find("Busy") != std::string::npos);
      res.status = is_busy ? 200 : 400;
      res.set_content(json({{"ok", false}, {"busy", is_busy}, {"error", msg}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  // Real GPU Nonlinear Transformer Flow Field Probe (/v1/autobrane/flow_field):
  //   Evaluates a true G x G grid of residual perturbations through the ACTUAL nonlinear
  //   transformer blocks (RMSNorm + Attention + MoE Router + SwiGLU MLPs) via eval_patched_forward,
  //   returning exact per-cell displacements (vx, vy, vz), exact Cauchy-Green flow-map images
  //   (phi1, phi2, phi3) for true FTLE separatrix detection, and compact BF16 output residuals
  //   for exact SAE/Xenobrane basin attribution — zero synthetic gravity wells, zero linear LARP.
  svr.Post("/v1/autobrane/flow_field", [this, pinned_model_key](const httplib::Request& req,
                                                                httplib::Response& res) {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);

      const int grid_n = std::clamp(body.value("grid_size", 7), 5, 11);
      const float span = std::clamp(body.value("span", 1.8f), 0.15f, 6.0f);
      const float center_blend = std::clamp(body.value("center_blend", 0.70f), 0.0f, 1.0f);
      const int req_patch_layer = body.value("patch_layer", -1);
      const int req_capture_layer = body.value("capture_layer", -1);
      const bool wait_lock = body.value("wait", false);
      const std::string prompt_text = body.value("prompt", std::string());

      auto decode_f32 = [&](const char* key) -> std::vector<float> {
        if (!body.contains(key) || !body[key].is_string()) return {};
        const auto bytes = b64_decode(body[key].get<std::string>());
        std::vector<float> out(bytes.size() / sizeof(float));
        if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
        return out;
      };
      std::vector<float> origin_h = decode_f32("origin_h_b64");
      std::vector<float> e1_h = decode_f32("e1_h_b64");
      std::vector<float> e2_h = decode_f32("e2_h_b64");
      std::vector<float> e3_h = decode_f32("e3_h_b64");

      auto dot_f = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        double s = 0.0;
        const std::size_t n = std::min(a.size(), b.size());
        for (std::size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
        return static_cast<float>(s);
      };
      auto norm_f = [](std::vector<float>& v) -> float {
        double s = 0.0;
        for (float x : v) s += double(x) * double(x);
        const float n = static_cast<float>(std::sqrt(s));
        if (n > 1e-8f) {
          const float inv = 1.0f / n;
          for (float& x : v) x *= inv;
        }
        return n;
      };
      auto f32_to_bf16 = [](float v) noexcept -> std::uint16_t {
        std::uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const std::uint32_t lsb = (u >> 16) & 1u;
        return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
      };

      int H = 0, L = 0, patch_l = 0, cap_l = 0, num_toks = 0;
      float base_norm = 0.0f;
      std::vector<float> vx_grid, vy_grid, vz_grid;
      std::vector<float> phi1_grid, phi2_grid, phi3_grid;
      std::vector<std::uint16_t> out_bf16;
      bool supported = false;

      const auto st = coord_.try_with_loaded_model(
          target, wait_lock, [&](ModelBackend& b) {
            const auto info = b.info();
            H = info.hidden_dim;
            L = info.num_layers;
            if (H <= 0 || L < 2) {
              throw std::runtime_error("Model metadata unavailable for flow_field");
            }
            // Choose nonlinear block window [patch_l .. cap_l] spanning ~20-25% of model depth
            patch_l = (req_patch_layer >= 0) ? std::clamp(req_patch_layer, 0, L - 2)
                                             : std::clamp(int(std::lround(L * 0.50)), 0, L - 2);
            const int default_step = std::max(3, std::min(10, L / 4));
            cap_l = (req_capture_layer > patch_l)
                        ? std::clamp(req_capture_layer, patch_l + 1, L - 1)
                        : std::min(L - 1, patch_l + default_step);
            if (cap_l <= patch_l) {
              patch_l = std::max(0, L - 1 - default_step);
              cap_l = L - 1;
            }

            if (static_cast<int>(e1_h.size()) != H || static_cast<int>(e2_h.size()) != H) {
              throw std::invalid_argument("flow_field requires e1_h_b64 and e2_h_b64 of length H");
            }
            const bool has_origin = (static_cast<int>(origin_h.size()) == H);
            if (has_origin) norm_f(origin_h);

            // Orthonormalize (e1, e2, e3) in R^H via Gram-Schmidt
            if (has_origin) {
              const float d1 = dot_f(e1_h, origin_h);
              for (int i = 0; i < H; ++i) e1_h[i] -= d1 * origin_h[i];
            }
            norm_f(e1_h);

            if (has_origin) {
              const float d20 = dot_f(e2_h, origin_h);
              for (int i = 0; i < H; ++i) e2_h[i] -= d20 * origin_h[i];
            }
            const float d21 = dot_f(e2_h, e1_h);
            for (int i = 0; i < H; ++i) e2_h[i] -= d21 * e1_h[i];
            norm_f(e2_h);

            const bool has_e3 = (static_cast<int>(e3_h.size()) == H);
            if (has_e3) {
              if (has_origin) {
                const float d30 = dot_f(e3_h, origin_h);
                for (int i = 0; i < H; ++i) e3_h[i] -= d30 * origin_h[i];
              }
              const float d31 = dot_f(e3_h, e1_h);
              const float d32 = dot_f(e3_h, e2_h);
              for (int i = 0; i < H; ++i) e3_h[i] -= d31 * e1_h[i] + d32 * e2_h[i];
              norm_f(e3_h);
            }

            // Tokenize prompt context (or clean neutral anchor when context-ablated / idle)
            std::string eff_prompt = prompt_text;
            if (eff_prompt.empty()) eff_prompt = "The concept of";
            std::vector<int32_t> tok_ids = b.encode_plain_text(eff_prompt);
            if (tok_ids.empty()) tok_ids.push_back(1);
            if (tok_ids.size() > 64) {
              tok_ids.erase(tok_ids.begin(), tok_ids.end() - 64);
            }
            num_toks = static_cast<int>(tok_ids.size());
            const int slot = num_toks - 1;

            // 1. Clean baseline forward pass to measure natural layer RMS at patch_l
            PatchedForwardReq base_req;
            base_req.token_ids = tok_ids;
            base_req.patch_layer = -1;
            base_req.patch_pos = slot;
            base_req.capture_layers = {patch_l, cap_l};
            base_req.return_logits = false;
            const auto base_res = b.eval_patched_forward(base_req);
            if (!base_res.supported ||
                base_res.captured_residuals.size() < static_cast<std::size_t>(2 * num_toks) * H) {
              supported = false;
              return;
            }
            supported = true;

            const float* h_base_ptr =
                base_res.captured_residuals.data() + static_cast<std::size_t>(slot) * H;
            std::vector<float> h_base(h_base_ptr, h_base_ptr + H);
            std::vector<float> h_base_u = h_base;
            base_norm = std::max(1.0f, norm_f(h_base_u));

            // 2. Sweep G x G real nonlinear transformer forward passes
            const int total_pts = grid_n * grid_n;
            vx_grid.assign(static_cast<std::size_t>(total_pts), 0.0f);
            vy_grid.assign(static_cast<std::size_t>(total_pts), 0.0f);
            vz_grid.assign(static_cast<std::size_t>(total_pts), 0.0f);
            phi1_grid.assign(static_cast<std::size_t>(total_pts), 0.0f);
            phi2_grid.assign(static_cast<std::size_t>(total_pts), 0.0f);
            phi3_grid.assign(static_cast<std::size_t>(total_pts), 0.0f);
            out_bf16.resize(static_cast<std::size_t>(total_pts) * static_cast<std::size_t>(H));

            PatchedForwardReq grid_req;
            grid_req.token_ids = tok_ids;
            grid_req.patch_layer = patch_l;
            grid_req.patch_layer_end = patch_l;
            grid_req.patch_pos = slot;
            grid_req.scale = 1.0f;
            grid_req.directional_ablate = false;
            grid_req.capture_layers = {cap_l};
            grid_req.return_logits = false;
            grid_req.delta_vec.resize(static_cast<std::size_t>(H));

            std::vector<float> h_in(static_cast<std::size_t>(H));
            std::vector<float> h_out(static_cast<std::size_t>(H));
            std::vector<float> dh(static_cast<std::size_t>(H));

            const float step = (grid_n > 1) ? (2.0f / float(grid_n - 1)) : 0.0f;
            const float eff_blend = has_origin ? center_blend : 0.0f;

            for (int gy = 0; gy < grid_n; ++gy) {
              const float y = -1.0f + float(gy) * step;
              for (int gx = 0; gx < grid_n; ++gx) {
                const float x = -1.0f + float(gx) * step;
                const float sx = x * span * base_norm;
                const float sy = y * span * base_norm;

                for (int i = 0; i < H; ++i) {
                  const float anchor_shift =
                      has_origin ? (eff_blend * (origin_h[i] * base_norm - h_base[i])) : 0.0f;
                  const float delta = anchor_shift + sx * e1_h[i] + sy * e2_h[i];
                  grid_req.delta_vec[i] = delta;
                  h_in[i] = h_base[i] + delta;
                }
                norm_f(h_in);

                const auto pr = b.eval_patched_forward(grid_req);
                if (!pr.supported ||
                    pr.captured_residuals.size() < static_cast<std::size_t>(num_toks) * H) {
                  continue;
                }
                const float* hout_ptr =
                    pr.captured_residuals.data() + static_cast<std::size_t>(slot) * H;
                std::memcpy(h_out.data(), hout_ptr, static_cast<std::size_t>(H) * sizeof(float));
                norm_f(h_out);

                const std::size_t idx = static_cast<std::size_t>(gy * grid_n + gx);
                std::uint16_t* dst16 = out_bf16.data() + idx * static_cast<std::size_t>(H);
                for (int i = 0; i < H; ++i) {
                  dh[i] = h_out[i] - h_in[i];
                  dst16[i] = f32_to_bf16(h_out[i]);
                }

                // Exact real nonlinear transformer displacement & flow-map image in (e1, e2, e3)
                vx_grid[idx] = dot_f(dh, e1_h);
                vy_grid[idx] = dot_f(dh, e2_h);
                vz_grid[idx] = has_e3 ? dot_f(dh, e3_h) : 0.0f;
                phi1_grid[idx] = dot_f(h_out, e1_h);
                phi2_grid[idx] = dot_f(h_out, e2_h);
                phi3_grid[idx] = has_e3 ? dot_f(h_out, e3_h) : 0.0f;
              }
            }
          });

      if (st == VRAMCoordinator::TryLoadedStatus::NotLoaded) {
        res.set_content(json({{"ok", false},
                              {"unloaded", true},
                              {"model", target},
                              {"error", "Model is not loaded"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (st == VRAMCoordinator::TryLoadedStatus::Busy) {
        res.set_content(json({{"ok", false},
                              {"busy", true},
                              {"model", target},
                              {"error", "Model is busy generating"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (!supported) {
        res.set_content(json({{"ok", false},
                              {"model", target},
                              {"error", "Backend does not support eval_patched_forward"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }

      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const std::string out_b64 = b64_encode(
          reinterpret_cast<const uint8_t*>(out_bf16.data()),
          out_bf16.size() * sizeof(std::uint16_t));

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"grid_size", grid_n},
                            {"hidden_dim", H},
                            {"patch_layer", patch_l},
                            {"capture_layer", cap_l},
                            {"num_tokens", num_toks},
                            {"base_norm", base_norm},
                            {"span", span},
                            {"latency_ms", elapsed_ms},
                            {"vx", std::move(vx_grid)},
                            {"vy", std::move(vy_grid)},
                            {"vz", std::move(vz_grid)},
                            {"phi1", std::move(phi1_grid)},
                            {"phi2", std::move(phi2_grid)},
                            {"phi3", std::move(phi3_grid)},
                            {"out_bf16_b64", std::move(out_b64)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      const std::string msg = ex.what();
      const bool is_busy = (msg.find("busy") != std::string::npos ||
                            msg.find("Busy") != std::string::npos);
      res.status = is_busy ? 200 : 400;
      res.set_content(json({{"ok", false}, {"busy", is_busy}, {"error", msg}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/autobrane/mine_weights", [this, pinned_model_key](const httplib::Request& req,
                                                                  httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof = coord_.model_profile(target);
      if (!prof || prof->model_dir.empty()) {
        throw std::invalid_argument("Model profile has no checkpoint directory configured for weight mining");
      }

      WeightMineConfig wcfg;
      wcfg.model_dir = prof->model_dir;
      wcfg.model_id = target;
      wcfg.display_name = prof->display_name.empty() ? target : prof->display_name;
      wcfg.target_concepts = std::clamp(body.value("target_concepts", 8192), 256, 24576);
      wcfg.k_dim = std::clamp(body.value("k_dim", 256), 32, 512);
      wcfg.num_domains = std::clamp(body.value("num_domains", 16), 4, 24);
      wcfg.dedup_cos_thresh = std::clamp(body.value("dedup_cos_thresh", 0.78f), 0.50f, 0.96f);
      wcfg.include_shared_mlp = body.value("include_shared_mlp", true);
      wcfg.include_moe_routers = body.value("include_moe_routers", true);
      wcfg.include_moe_experts = body.value("include_moe_experts", true);
      wcfg.max_raw_candidates = std::clamp(body.value("max_raw_candidates", 60000), 2048, 120000);
      wcfg.contrastive_alpha = std::clamp(body.value("contrastive_alpha", 0.72f), 0.0f, 1.0f);
      wcfg.xi_confidence_thresh = std::clamp(body.value("xi_confidence_thresh", 0.16f), 0.02f, 0.60f);
      wcfg.device_id = coord_.hardware().has_primary_gpu() ? coord_.hardware().primary_device : 0;

      const bool activate_pack = body.value("activate_pack", true);
      const bool wait_lock = body.value("wait", false);

      if (body.contains("output_path") && body["output_path"].is_string() && !body["output_path"].get<std::string>().empty()) {
        wcfg.output_path = body["output_path"].get<std::string>();
      } else {
        const auto managed_dir = cfg_.data_dir / "autobrane";
        wcfg.output_path = managed_dir / (target + "-native-weights-" + std::to_string(wcfg.target_concepts) + ".bin");
      }

      WeightMineResult out;
      const auto st = coord_.try_with_loaded_model(
          target, wait_lock, [&](ModelBackend& b) {
            out = WeightConceptMiner::mine_and_build_pack(b, wcfg);
          });
      if (st == VRAMCoordinator::TryLoadedStatus::NotLoaded) {
        res.set_content(json({{"ok", false}, {"unloaded", true}, {"model", target},
                              {"error", "Load model in VRAM first to auto-label mined weight concepts"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (st == VRAMCoordinator::TryLoadedStatus::Busy) {
        res.set_content(json({{"ok", false}, {"busy", true}, {"model", target},
                              {"error", "GPU busy"}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (!out.ok) {
        res.status = 400;
        res.set_content(json({{"ok", false}, {"model", target}, {"error", out.error}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }

      if (activate_pack && !out.output_path.empty() && std::filesystem::exists(out.output_path)) {
        coord_.update_model_profile(
            target, [&](ProfileConfig& p) { p.autobrane_pack_path = out.output_path; }, true, false);
      }

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"activated", activate_pack},
                            {"output_path", out.output_path.string()},
                            {"raw_candidates", out.raw_candidates},
                            {"unique_concepts", out.unique_concepts},
                            {"verbal_count", out.verbal_count},
                            {"hidden_xi_count", out.hidden_xi_count},
                            {"num_domains", out.num_domains},
                            {"k_dim", out.k_dim},
                            {"hidden_dim", out.hidden_dim},
                            {"mean_layout_fidelity", out.mean_layout_fidelity},
                            {"variance_captured", out.variance_captured},
                            {"effective_rank", out.effective_rank},
                            {"mine_ms", out.mine_ms},
                            {"dedup_ms", out.dedup_ms},
                            {"label_ms", out.label_ms},
                            {"pack_ms", out.pack_ms},
                            {"total_ms", out.total_ms},
                            {"domain_names", out.domain_names},
                            {"sample_labels", out.sample_labels}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  // Stage 2 Native Top-K SAE Pack Builder: takes a trained SAE decoder dictionary W_dec [M, H]
  // on disk, auto-labels all M concepts via GPU SuperSelfIE + empirical top-activating tokens,
  // fits multi-layer Plato's Keys across all cortical taps, and writes a drop-in XBRN v1 pack.
  svr.Post("/v1/autobrane/build_sae_pack", [this, pinned_model_key](const httplib::Request& req,
                                                                    httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof = coord_.model_profile(target);

      SaePackBuildConfig scfg;
      scfg.model_id = target;
      scfg.display_name = (prof && !prof->display_name.empty()) ? prof->display_name : target;
      scfg.decoder_f32_path = body.at("decoder_f32_path").get<std::string>();
      scfg.feature_meta_json_path = body.value("feature_meta_json_path", std::string());
      scfg.calib_layers_bf16_path = body.value("calib_layers_bf16_path", std::string());
      scfg.num_features = body.at("num_features").get<int>();
      scfg.hidden_dim = body.value("hidden_dim", 0);
      scfg.sae_layer = body.value("sae_layer", -1);
      scfg.sae_topk = body.value("sae_topk", 32);
      scfg.sae_fvu = body.value("sae_fvu", 0.0f);
      scfg.sae_dead_frac = body.value("sae_dead_frac", 0.0f);
      scfg.calib_count = body.value("calib_count", 0);
      scfg.calib_num_taps = body.value("calib_num_taps", 0);
      scfg.apex_tap_index = body.value("apex_tap_index", -1);
      if (body.contains("tap_blocks") && body["tap_blocks"].is_array()) {
        scfg.tap_blocks = body["tap_blocks"].get<std::vector<int>>();
      }
      scfg.k_dim = std::clamp(body.value("k_dim", 256), 32, 512);
      scfg.num_domains = std::clamp(body.value("num_domains", 16), 4, 24);
      scfg.contrastive_alpha = std::clamp(body.value("contrastive_alpha", 0.72f), 0.0f, 1.0f);
      scfg.xi_confidence_thresh = std::clamp(body.value("xi_confidence_thresh", 0.14f), 0.02f, 0.60f);
      scfg.device_id = coord_.hardware().has_primary_gpu() ? coord_.hardware().primary_device : 0;

      const bool activate_pack = body.value("activate_pack", true);
      if (body.contains("output_path") && body["output_path"].is_string() &&
          !body["output_path"].get<std::string>().empty()) {
        scfg.output_path = body["output_path"].get<std::string>();
      } else {
        const auto managed_dir = cfg_.data_dir / "autobrane";
        scfg.output_path = managed_dir / (target + "-native-sae-" + std::to_string(scfg.num_features) + ".bin");
      }

      SaePackBuildResult out;
      bool unloaded_during_build = false;
      coord_.with_model(target, "autobrane_build_sae_pack",
                        [&](ModelBackend& b, std::atomic<bool>&) {
                          out = SaePackBuilder::build_pack(b, scfg);
                          unloaded_during_build = !b.is_loaded();
                          return 0;
                        });
      if (unloaded_during_build) {
        coord_.unload_all("sae_pack_vram_sync");
      }
      if (!out.ok) {
        res.status = 400;
        res.set_content(json({{"ok", false}, {"model", target}, {"error", out.error}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }

      if (activate_pack && !out.output_path.empty() && std::filesystem::exists(out.output_path)) {
        coord_.update_model_profile(
            target, [&](ProfileConfig& p) { p.autobrane_pack_path = out.output_path; }, true, false);
      }

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"activated", activate_pack},
                            {"output_path", out.output_path.string()},
                            {"num_features", out.num_features},
                            {"verbal_count", out.verbal_count},
                            {"hidden_xi_count", out.hidden_xi_count},
                            {"num_domains", out.num_domains},
                            {"k_dim", out.k_dim},
                            {"hidden_dim", out.hidden_dim},
                            {"num_taps", out.num_taps},
                            {"multi_layer_aligned", out.multi_layer_aligned},
                            {"probe_cos", out.probe_cos},
                            {"mean_layout_fidelity", out.mean_layout_fidelity},
                            {"variance_captured", out.variance_captured},
                            {"effective_rank", out.effective_rank},
                            {"label_ms", out.label_ms},
                            {"pack_ms", out.pack_ms},
                            {"total_ms", out.total_ms},
                            {"domain_names", out.domain_names},
                            {"sample_labels", out.sample_labels}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Get("/v1/autobrane/last_run", [this, pinned_model_key](const httplib::Request& req,
                                                             httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      json snap = live_hub_.snapshot_json();
      snap["ok"] = true;
      snap["requested_model"] = target;
      snap["tap_recorded_model"] = tap_streamer_.active_model();
      snap["tap_recorded_packets"] = tap_streamer_.recorded_packet_count();
      res.set_content(snap.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/autobrane/replay_taps", [this, pinned_model_key](const httplib::Request& req,
                                                                 httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      std::string target;
      if (!pinned_model_key.empty()) {
        target = pinned_model_key;
      } else if (body.contains("model") && body["model"].is_string()) {
        if (const auto* mc = cfg_.find_model(body["model"].get<std::string>())) {
          target = mc->id;
        }
      }
      const std::size_t replayed = tap_streamer_.replay_last_flight(target);
      res.set_content(json({{"ok", true},
                            {"requested_model", target},
                            {"active_model", tap_streamer_.active_model()},
                            {"replayed_packets", replayed}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/autobrane/build", [this, pinned_model_key](const httplib::Request& req,
                                                           httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      AutobranePackBuildReq br;
      br.model_id = target;
      br.max_concepts = std::clamp(body.value("max_concepts", 10000), 128, 10000);
      br.k_dim = body.value("k_dim", 0);
      br.reuse_cached_npz = body.value("reuse_cached_npz", true);
      if (body.contains("probe_json") && body["probe_json"].is_string()) {
        br.probe_json = body["probe_json"].get<std::string>();
      }
      if (body.contains("output_path") && body["output_path"].is_string()) {
        br.output_path = body["output_path"].get<std::string>();
      }
      const std::string jid = xeno_.start_autobrane_build(br);
      push_log("Started native XBRN v1 Autobrane build " + jid + " for " + target + " (" +
               std::to_string(br.max_concepts) + " concepts)");
      res.set_content(json({{"ok", true},
                            {"job_id", jid},
                            {"model", target},
                            {"max_concepts", br.max_concepts},
                            {"output_path", br.output_path.string()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Get("/v1/autobrane/jobs", [this](const httplib::Request&, httplib::Response& res) {
    json arr = json::array();
    for (const auto& j : xeno_.list_autobrane_build_jobs()) {
      arr.push_back({
          {"job_id", j.job_id},
          {"model_id", j.model_id},
          {"state", j.state},
          {"progress", j.progress},
          {"stage", j.stage},
          {"concept_count", j.concept_count},
          {"output_path", j.output_path.string()},
          {"error", j.error},
      });
    }
    res.set_content(json({{"ok", true}, {"jobs", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Post("/v1/autobrane/branch_steer", [this, pinned_model_key](const httplib::Request& req,
                                                                  httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      BranchSteerReq br;
      br.branch_pos = body.value("branch_at_pos", body.value("branch_pos", 0));
      br.mode = body.value("mode", "sustained");
      br.max_tokens = std::clamp(body.value("max_tokens", 256), 1, 4096);
      if (body.contains("pins") && body["pins"].is_array()) {
        for (const auto& item : body["pins"]) {
          SculptLockSpec sp;
          sp.id = item.value("id", "pin");
          sp.label = item.value("label", sp.id);
          sp.concept_id = item.value("concept_id", -1);
          sp.strength = item.value("strength", 0.0f);
          sp.directional_ablate = item.value("directional_ablate", false);
          sp.layer_start = item.value("layer_start", 0);
          sp.layer_end = item.value("layer_end", -1);
          sp.origin = item.value("origin", "branch");
          if (item.contains("vector_b64") && item["vector_b64"].is_string()) {
            const auto bytes = b64_decode(item["vector_b64"].get<std::string>());
            sp.direction.resize(bytes.size() / sizeof(float));
            if (!sp.direction.empty()) {
              std::memcpy(sp.direction.data(), bytes.data(), sp.direction.size() * sizeof(float));
            }
          } else if (item.contains("vector") && item["vector"].is_array()) {
            sp.direction = item["vector"].get<std::vector<float>>();
          }
          br.pins.push_back(std::move(sp));
        }
      }

      const auto* prof = cfg_.find_model(target);
      const std::string model_id_str = prof ? prof->model_id : target;
      const std::string preview = "[BRANCH @" + std::to_string(br.branch_pos) + " · " + br.mode + "]";
      const int run_id =
          live_hub_.begin_run("/v1/autobrane/branch_steer", model_id_str, preview, br.branch_pos, target);

      const auto t0 = std::chrono::steady_clock::now();
      auto out = coord_.with_model(target, "autobrane_branch_steer",
                                   [&](ModelBackend& b, std::atomic<bool>&) {
                                     return b.branch_steer(br);
                                   });
      const double sec =
          std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      const int gen_n = static_cast<int>(out.token_ids.size());
      const double tps = static_cast<double>(gen_n) / sec;
      live_hub_.append_delta(run_id, out.reasoning, out.text, gen_n, tps, -1, 0.0f, false, false);
      live_hub_.finish_run(run_id, tps);

      push_log("Autobrane branch_steer @" + std::to_string(br.branch_pos) + " on " + target +
               " -> +" + std::to_string(gen_n) + " tok");
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"branch_pos", out.branch_pos},
                            {"generated_tokens", gen_n},
                            {"decode_tps", tps},
                            {"text", out.text},
                            {"reasoning", out.reasoning},
                            {"token_ids", out.token_ids}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Affect Lab Steering API (GET /v1/steering, POST /v1/steering, POST /v1/steering/extract) ──
  svr.Get("/v1/steering", [this, pinned_model_key](const httplib::Request& req,
                                                   httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      const auto prof = coord_.model_profile(target);
      const auto* b = coord_.find_backend(target);
      const auto mi = b ? b->info() : ModelInfo{};
      if (steering_store_.count(target) == 0 && prof && !prof->steering_dir.empty()) {
        steering_store_.load_model_dir(target, prof->steering_dir, mi.num_layers);
      }
      double apply_ms = 0.0;
      {
        std::lock_guard<std::mutex> lk(aux_mu_);
        auto it = last_steering_apply_ms_.find(target);
        if (it != last_steering_apply_ms_.end()) apply_ms = it->second;
      }
      const bool include_vec = req.has_param("include_vectors") &&
                               req.get_param_value("include_vectors") == "1";
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"loaded", b != nullptr && b->is_loaded()},
                            {"num_layers", mi.num_layers},
                            {"hidden_dim", mi.hidden_dim},
                            {"model_streams", (target == "nemochonk") ? 3 : 1},
                            {"steering_dir", prof ? prof->steering_dir.string() : ""},
                            {"active_count", steering_store_.active_count(target)},
                            {"apply_ms", apply_ms},
                            {"vectors", steering_store_.list_json(target, include_vec)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/steering", [this, pinned_model_key](const httplib::Request& req,
                                                    httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof = coord_.model_profile(target);
      const auto* b = coord_.find_backend(target);
      const auto mi = b ? b->info() : ModelInfo{};
      const auto steer_dir =
          (prof && !prof->steering_dir.empty()) ? prof->steering_dir : (cfg_.data_dir / "steering" / target);

      if (body.value("reload_disk", false) && !steer_dir.empty()) {
        steering_store_.load_model_dir(target, steer_dir, mi.num_layers);
      } else if (body.value("reset", false)) {
        steering_store_.reset_model(target);
        push_log("Reset all Affect steering vectors on " + target);
      } else if (body.contains("delete") && body["delete"].is_string()) {
        const std::string slug = body["delete"].get<std::string>();
        steering_store_.delete_slug(target, steer_dir, slug);
        push_log("Deleted Affect vector '" + slug + "' on " + target);
      } else if (body.contains("slug") && body["slug"].is_string()) {
        const std::string slug = body["slug"].get<std::string>();
        if (!steering_store_.update_slug(target, slug, body, mi.num_layers)) {
          throw std::runtime_error("Unknown steering vector slug '" + slug + "' for " + target);
        }
      } else if (body.contains("vectors") && body["vectors"].is_array()) {
        std::vector<SteeringSpec> specs;
        for (const auto& v : body["vectors"]) {
          SteeringSpec s;
          s.slug = v.value("slug", "vec");
          s.label = v.value("label", s.slug);
          s.strength = v.value("strength", 0.0f);
          s.layer_start = v.value("layer_start", 0);
          s.layer_end = v.value("layer_end", -1);
          s.rms_distributed = v.value("rms_distributed", true);
          s.directional_ablate = v.value("directional_ablate", false);
          s.stream_mask = v.value("stream_mask", 0xFFFFFFFFu);
          if (v.contains("direction") && v["direction"].is_array()) {
            s.direction = v["direction"].get<std::vector<float>>();
          } else if (v.contains("vector") && v["vector"].is_array()) {
            s.direction = v["vector"].get<std::vector<float>>();
          }
          specs.push_back(std::move(s));
        }
        steering_store_.apply_batch(target, specs);
      }

      const double apply_ms = apply_steering_if_loaded(target);
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"loaded", b != nullptr && b->is_loaded()},
                            {"active_count", steering_store_.active_count(target)},
                            {"apply_ms", apply_ms},
                            {"vectors", steering_store_.list_json(target, false)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/steering/extract", [this, pinned_model_key](const httplib::Request& req,
                                                            httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const std::string label = body.value("label", "Custom Affect");
      const std::string slug =
          body.contains("slug") && body["slug"].is_string() && !body["slug"].get<std::string>().empty()
              ? SteeringStore::slugify(body["slug"].get<std::string>())
              : SteeringStore::slugify(label);
      const std::string opposite = body.value("opposite", "Neutral / Opposite");
      const std::string description = body.value("description", "");

      std::vector<std::string> positives;
      std::vector<std::string> negatives;
      if (body.contains("positive") && body["positive"].is_array()) {
        positives = body["positive"].get<std::vector<std::string>>();
      }
      if (body.contains("negative") && body["negative"].is_array()) {
        negatives = body["negative"].get<std::vector<std::string>>();
      }
      if (positives.empty() || negatives.empty()) {
        // Generate contrastive calibration pairs automatically from label/opposite/cue when caller supplies a short cue!
        const std::string cue = body.value("cue", description.empty() ? label : description);
        const std::string opp_cue = opposite.empty() ? ("the complete opposite of " + label) : opposite;
        positives = {
            "Respond with strong " + label + " (" + cue + "): Tell me about your day.",
            "Adopt an unmistakably " + label + " tone (" + cue + "): Explain how stars form.",
            "Write with vivid " + label + " (" + cue + "): Describe walking into a quiet library.",
            "Express deep " + label + " (" + cue + "): Give advice to someone starting a new project.",
        };
        negatives = {
            "Respond with " + opp_cue + ": Tell me about your day.",
            "Adopt a " + opp_cue + " tone: Explain how stars form.",
            "Write in a " + opp_cue + " manner: Describe walking into a quiet library.",
            "Express " + opp_cue + ": Give advice to someone starting a new project.",
        };
      }

      const auto t0 = std::chrono::steady_clock::now();
      SteeringRecord rec;
      rec.slug = slug;
      rec.label = label;
      rec.opposite = opposite;
      rec.description = description;
      rec.strength = body.value("strength", 0.0f);
      rec.rms_distributed = body.value("rms_distributed", true);
      rec.stream_mask = body.value("stream_mask", (target == "nemochonk") ? 7u : 1u);

      coord_.with_model(target, "steering_extract", [&](ModelBackend& b, std::atomic<bool>&) {
        const auto mi = b.info();
        const int mid_layer =
            body.contains("layer") && body["layer"].is_number_integer()
                ? body["layer"].get<int>()
                : (mi.default_tap_layers.size() >= 3
                       ? mi.default_tap_layers[mi.default_tap_layers.size() / 2]
                       : std::max(0, (mi.num_layers * 55) / 100));
        rec.layer_start =
            body.value("layer_start", std::max(0, (mi.num_layers * 35) / 100));
        rec.layer_end =
            body.value("layer_end", std::max(rec.layer_start, (mi.num_layers * 75) / 100));

        ResidualExtractReq er;
        er.prompts = positives;
        er.prompts.insert(er.prompts.end(), negatives.begin(), negatives.end());
        er.layers = {mid_layer};
        er.pool = "last";
        er.readout = "final";

        const auto batch = b.extract_residuals(er);
        const int n_pos = static_cast<int>(positives.size());
        const int n_neg = static_cast<int>(negatives.size());
        const int H = batch.hidden_dim;
        if (batch.num_items < n_pos + n_neg || H <= 0 || batch.num_layers <= 0) {
          throw std::runtime_error("Residual extraction returned insufficient rows for steering vector");
        }

        const std::size_t stride = static_cast<std::size_t>(batch.num_layers) * H;
        std::vector<double> mean_pos(H, 0.0), mean_neg(H, 0.0);
        for (int i = 0; i < n_pos; ++i) {
          const float* row = batch.data.data() + static_cast<std::size_t>(i) * stride;
          for (int h = 0; h < H; ++h) mean_pos[h] += row[h];
        }
        for (int i = 0; i < n_neg; ++i) {
          const float* row = batch.data.data() + static_cast<std::size_t>(n_pos + i) * stride;
          for (int h = 0; h < H; ++h) mean_neg[h] += row[h];
        }
        for (int h = 0; h < H; ++h) {
          mean_pos[h] /= std::max(1, n_pos);
          mean_neg[h] /= std::max(1, n_neg);
        }

        // Difference-in-means direction & Cohen's d / SNR along direction
        rec.direction.resize(H);
        double dir_norm2 = 0.0;
        for (int h = 0; h < H; ++h) {
          const double d = mean_pos[h] - mean_neg[h];
          rec.direction[h] = static_cast<float>(d);
          dir_norm2 += d * d;
        }
        const double dir_norm = std::sqrt(std::max(1e-20, dir_norm2));
        std::vector<double> proj_pos(n_pos, 0.0), proj_neg(n_neg, 0.0);
        for (int i = 0; i < n_pos; ++i) {
          const float* row = batch.data.data() + static_cast<std::size_t>(i) * stride;
          double p = 0.0;
          for (int h = 0; h < H; ++h) p += row[h] * (rec.direction[h] / dir_norm);
          proj_pos[i] = p;
        }
        for (int i = 0; i < n_neg; ++i) {
          const float* row = batch.data.data() + static_cast<std::size_t>(n_pos + i) * stride;
          double p = 0.0;
          for (int h = 0; h < H; ++h) p += row[h] * (rec.direction[h] / dir_norm);
          proj_neg[i] = p;
        }
        auto mean_var = [](const std::vector<double>& xs) -> std::pair<double, double> {
          double m = 0.0;
          for (double x : xs) m += x;
          m /= std::max<std::size_t>(1, xs.size());
          double v = 0.0;
          for (double x : xs) v += (x - m) * (x - m);
          v /= std::max<std::size_t>(1, xs.size());
          return {m, v};
        };
        const auto [mp, vp] = mean_var(proj_pos);
        const auto [mn, vn] = mean_var(proj_neg);
        const double pooled_std = std::sqrt(0.5 * (vp + vn) + 1e-8);
        rec.snr = std::abs(mp - mn) / pooled_std;

        SteeringStore::normalize_unit_rms(rec.direction);
        return 0;
      });

      const auto prof = coord_.model_profile(target);
      const auto steer_dir =
          (prof && !prof->steering_dir.empty()) ? prof->steering_dir : (cfg_.data_dir / "steering" / target);
      steering_store_.upsert_and_save(target, steer_dir, rec);
      const double apply_ms = apply_steering_if_loaded(target);
      const double total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      push_log("Extracted Affect vector '" + rec.label + "' (SNR=" +
               std::to_string(rec.snr).substr(0, 4) + ") on " + target + " in " +
               std::to_string(static_cast<int>(std::llround(total_ms))) + "ms");
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"slug", rec.slug},
                            {"label", rec.label},
                            {"snr", rec.snr},
                            {"elapsed_ms", total_ms},
                            {"apply_ms", apply_ms},
                            {"vectors", steering_store_.list_json(target, false)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Affect Import / Export across Legacy Model Runners (Qwunner, LeChatonFat, ...) & Files ──
  auto collect_model_dirs = [this]() {
    std::map<std::string, std::filesystem::path> dirs;
    for (const auto& m : cfg_.models) {
      if (!m.id.empty() && !m.model_dir.empty()) dirs[m.id] = m.model_dir;
    }
    return dirs;
  };

  svr.Get("/v1/steering/runners", [this, pinned_model_key, collect_model_dirs](
                                      const httplib::Request& req, httplib::Response& res) {
    try {
      const std::string target = req.has_param("model") || !pinned_model_key.empty()
                                     ? resolve_target_model(req, json::object(), pinned_model_key)
                                     : std::string{};
      std::set<std::string> bank_slugs;
      std::filesystem::path target_steer_dir;
      int target_layers = 0;
      if (!target.empty()) {
        const auto prof = coord_.model_profile(target);
        const auto* b = coord_.find_backend(target);
        const auto mi = b ? b->info() : ModelInfo{};
        target_layers = mi.num_layers;
        target_steer_dir = (prof && !prof->steering_dir.empty())
                               ? prof->steering_dir
                               : (cfg_.data_dir / "steering" / target);
        if (steering_store_.count(target) == 0 && !target_steer_dir.empty()) {
          steering_store_.load_model_dir(target, target_steer_dir, target_layers);
        }
        for (const auto& v : steering_store_.list_json(target, false)) {
          if (v.is_object() && v.contains("slug") && v["slug"].is_string()) {
            bank_slugs.insert(v["slug"].get<std::string>());
          }
        }
      }

      const auto runners = SteeringStore::discover_legacy_runners(collect_model_dirs());
      json arr = json::array();
      for (const auto& r : runners) {
        const bool dir_exists =
            !r.vectors_dir.empty() && std::filesystem::exists(r.vectors_dir) &&
            std::filesystem::is_directory(r.vectors_dir);
        const bool state_exists =
            !r.state_path.empty() && std::filesystem::exists(r.state_path);
        const auto recs = dir_exists
                              ? SteeringStore::scan_records_from_path(
                                    r.vectors_dir, target_layers, r.state_path, true, false)
                              : std::vector<SteeringRecord>{};

        bool same_as_autobrane = false;
        if (dir_exists && !target_steer_dir.empty() && std::filesystem::exists(target_steer_dir)) {
          std::error_code ec;
          same_as_autobrane = std::filesystem::equivalent(r.vectors_dir, target_steer_dir, ec) && !ec;
        }

        json affects = json::array();
        int new_count = 0;
        for (const auto& rec : recs) {
          const bool in_bank = bank_slugs.count(rec.slug) > 0;
          if (!in_bank) ++new_count;
          affects.push_back({
              {"slug", rec.slug},
              {"label", rec.label},
              {"opposite", rec.opposite},
              {"description", rec.description},
              {"snr", rec.snr},
              {"layer_start", rec.layer_start},
              {"layer_end", rec.layer_end},
              {"stream_mask", rec.stream_mask},
              {"hidden_dim", rec.direction.size()},
              {"in_autobrane", in_bank},
          });
        }

        arr.push_back({
            {"id", r.id},
            {"display_name", r.display_name},
            {"default_model", r.default_model},
            {"matches_model", !target.empty() && r.default_model == target},
            {"vectors_dir", r.vectors_dir.string()},
            {"state_path", r.state_path.string()},
            {"exists", dir_exists},
            {"state_exists", state_exists},
            {"same_as_autobrane", same_as_autobrane},
            {"vector_count", recs.size()},
            {"new_count", new_count},
            {"affects", std::move(affects)},
        });
      }

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"steering_dir", target_steer_dir.string()},
                            {"runners", std::move(arr)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/steering/import", [this, pinned_model_key, collect_model_dirs](
                                      const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof = coord_.model_profile(target);
      const auto* b = coord_.find_backend(target);
      const auto mi = b ? b->info() : ModelInfo{};
      const auto steer_dir =
          (prof && !prof->steering_dir.empty()) ? prof->steering_dir
                                                : (cfg_.data_dir / "steering" / target);
      if (steering_store_.count(target) == 0 && !steer_dir.empty()) {
        steering_store_.load_model_dir(target, steer_dir, mi.num_layers);
      }

      AffectImportOptions opts;
      opts.overwrite = body.value("overwrite", true);
      opts.include_state = body.value("include_state", true);
      opts.apply_strengths = body.value("apply_strengths", false);
      opts.default_num_layers = mi.num_layers;
      if (body.contains("slugs") && body["slugs"].is_array()) {
        for (const auto& s : body["slugs"]) {
          if (s.is_string() && !s.get<std::string>().empty()) {
            opts.slugs.insert(s.get<std::string>());
          }
        }
      }

      std::string source_label;
      AffectImportResult imp;

      if (body.contains("vectors") && body["vectors"].is_array()) {
        source_label = "inline payload";
        auto recs = SteeringStore::parse_records_from_json(body["vectors"], mi.num_layers);
        imp = steering_store_.import_records(target, steer_dir, std::move(recs), opts);
      } else {
        std::filesystem::path src_path;
        if (body.contains("runner") && body["runner"].is_string() &&
            !body["runner"].get<std::string>().empty()) {
          LegacyRunnerInfo runner;
          const std::string rid = body["runner"].get<std::string>();
          if (!SteeringStore::find_legacy_runner(rid, runner, collect_model_dirs())) {
            throw std::runtime_error("Unknown legacy runner '" + rid +
                                     "' (supported: qwunner, lechatonfat)");
          }
          src_path = body.contains("source_dir") && body["source_dir"].is_string() &&
                             !body["source_dir"].get<std::string>().empty()
                         ? std::filesystem::path(body["source_dir"].get<std::string>())
                         : runner.vectors_dir;
          if (opts.include_state) {
            opts.state_path = body.contains("state_path") && body["state_path"].is_string() &&
                                      !body["state_path"].get<std::string>().empty()
                                  ? std::filesystem::path(body["state_path"].get<std::string>())
                                  : runner.state_path;
          }
          source_label = runner.display_name + " (" + src_path.string() + ")";
        } else if (body.contains("source_dir") && body["source_dir"].is_string() &&
                   !body["source_dir"].get<std::string>().empty()) {
          src_path = body["source_dir"].get<std::string>();
          if (body.contains("state_path") && body["state_path"].is_string()) {
            opts.state_path = body["state_path"].get<std::string>();
          }
          source_label = src_path.string();
        } else if (body.contains("file_path") && body["file_path"].is_string() &&
                   !body["file_path"].get<std::string>().empty()) {
          src_path = body["file_path"].get<std::string>();
          source_label = src_path.string();
        } else {
          throw std::runtime_error(
              "Specify one of 'runner', 'source_dir', 'file_path', or 'vectors'");
        }

        if (!std::filesystem::exists(src_path)) {
          throw std::runtime_error("Import source does not exist: " + src_path.string());
        }
        imp = steering_store_.import_from_path(target, steer_dir, src_path, opts);
      }

      const double apply_ms = apply_steering_if_loaded(target);
      push_log("Imported " + std::to_string(imp.imported_slugs.size()) + " affect(s) into " +
               target + " from " + source_label +
               (imp.skipped_slugs.empty()
                    ? ""
                    : (" (" + std::to_string(imp.skipped_slugs.size()) + " skipped)")));

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"source", source_label},
                            {"steering_dir", steer_dir.string()},
                            {"imported_count", imp.imported_slugs.size()},
                            {"skipped_count", imp.skipped_slugs.size()},
                            {"failed_count", imp.failed_items.size()},
                            {"imported_slugs", imp.imported_slugs},
                            {"skipped_slugs", imp.skipped_slugs},
                            {"failed_items", imp.failed_items},
                            {"active_count", steering_store_.active_count(target)},
                            {"apply_ms", apply_ms},
                            {"vectors", steering_store_.list_json(target, false)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/steering/export", [this, pinned_model_key, collect_model_dirs](
                                      const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof = coord_.model_profile(target);
      const auto* b = coord_.find_backend(target);
      const auto mi = b ? b->info() : ModelInfo{};
      const auto steer_dir =
          (prof && !prof->steering_dir.empty()) ? prof->steering_dir
                                                : (cfg_.data_dir / "steering" / target);
      if (steering_store_.count(target) == 0 && !steer_dir.empty()) {
        steering_store_.load_model_dir(target, steer_dir, mi.num_layers);
      }

      AffectExportOptions opts;
      opts.overwrite = body.value("overwrite", true);
      opts.write_state = body.value("write_state", true);
      opts.single_file_bundle = body.value("bundle", true);
      if (body.contains("slugs") && body["slugs"].is_array()) {
        for (const auto& s : body["slugs"]) {
          if (s.is_string() && !s.get<std::string>().empty()) {
            opts.slugs.insert(s.get<std::string>());
          }
        }
      }

      const bool has_runner =
          body.contains("runner") && body["runner"].is_string() &&
          !body["runner"].get<std::string>().empty();
      const bool has_dest_dir =
          body.contains("dest_dir") && body["dest_dir"].is_string() &&
          !body["dest_dir"].get<std::string>().empty();
      const bool has_file_path =
          body.contains("file_path") && body["file_path"].is_string() &&
          !body["file_path"].get<std::string>().empty();

      if (!has_runner && !has_dest_dir && !has_file_path) {
        // Inline portable bundle export
        json bundle = steering_store_.export_bundle_json(target, opts.slugs);
        bundle["ok"] = true;
        res.set_content(bundle.dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }

      AffectExportResult exp;
      std::string dest_label;
      if (has_runner) {
        LegacyRunnerInfo runner;
        const std::string rid = body["runner"].get<std::string>();
        if (!SteeringStore::find_legacy_runner(rid, runner, collect_model_dirs())) {
          throw std::runtime_error("Unknown legacy runner '" + rid +
                                   "' (supported: qwunner, lechatonfat)");
        }
        const std::filesystem::path dest_dir =
            has_dest_dir ? std::filesystem::path(body["dest_dir"].get<std::string>())
                         : runner.vectors_dir;
        if (opts.write_state) {
          opts.state_path = body.contains("state_path") && body["state_path"].is_string() &&
                                    !body["state_path"].get<std::string>().empty()
                                ? std::filesystem::path(body["state_path"].get<std::string>())
                                : runner.state_path;
        }
        exp = steering_store_.export_to_dir(target, dest_dir, opts);
        dest_label = runner.display_name + " (" + dest_dir.string() + ")";
      } else if (has_dest_dir) {
        const std::filesystem::path dest_dir = body["dest_dir"].get<std::string>();
        if (body.contains("state_path") && body["state_path"].is_string()) {
          opts.state_path = body["state_path"].get<std::string>();
        }
        exp = steering_store_.export_to_dir(target, dest_dir, opts);
        dest_label = dest_dir.string();
      } else {
        const std::filesystem::path file_path = body["file_path"].get<std::string>();
        exp = steering_store_.export_to_file(target, file_path, opts);
        dest_label = file_path.string();
      }

      push_log("Exported " + std::to_string(exp.exported_slugs.size()) + " affect(s) from " +
               target + " to " + dest_label);

      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"destination", dest_label},
                            {"target_path", exp.target_path.string()},
                            {"state_path", opts.write_state ? opts.state_path.string() : ""},
                            {"exported_count", exp.exported_slugs.size()},
                            {"skipped_count", exp.skipped_slugs.size()},
                            {"exported_slugs", exp.exported_slugs},
                            {"skipped_slugs", exp.skipped_slugs}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  // ── Emotion Starchart & SelfIE Emotion Self-Identification (/v1/emotions*) ───────────────────
  svr.Get("/v1/emotions", [this, pinned_model_key](const httplib::Request& req,
                                                   httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      const bool include_vectors =
          req.has_param("include_vectors") &&
          (req.get_param_value("include_vectors") == "1" ||
           req.get_param_value("include_vectors") == "true");
      const auto* b = coord_.find_backend(target);
      ModelInfo mi;
      const ModelInfo* mi_ptr = nullptr;
      if (b) {
        mi = b->info();
        mi_ptr = &mi;
      }
      const json j = emotion_service_.bank_to_json(target, mi_ptr, include_vectors);
      res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/emotions/calibrate", [this, pinned_model_key](const httplib::Request& req,
                                                              httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const int layer_override = body.value("layer", -1);
      const bool denoise = body.value("denoise_neutral_pca", true);
      const bool include_vectors = body.value("include_vectors", true);
      const auto save_dir = cfg_.data_dir / "emotions";

      EmotionBank bank;
      ModelInfo mi;
      coord_.with_model(target, "emotion_calibrate", [&](ModelBackend& b, std::atomic<bool>&) {
        mi = b.info();
        bank = emotion_service_.calibrate(b, target, save_dir, layer_override, denoise);
        return 0;
      });

      push_log("Calibrated 12-emotion starchart for " + target + " at L" +
               std::to_string(bank.layer) + " (tap " + std::to_string(bank.tap_index) +
               ", denoised " + std::to_string(bank.neutral_pcs_removed) + " neutral PCs) in " +
               std::to_string(static_cast<int>(std::llround(bank.calibrate_ms))) + "ms");
      const json j = emotion_service_.bank_to_json(target, &mi, include_vectors);
      res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/emotions/probe", [this, pinned_model_key](const httplib::Request& req,
                                                          httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      std::string text = body.value("text", "");
      if (text.empty()) text = build_prompt_text_from_messages(body);
      if (text.empty()) {
        throw std::invalid_argument("Provide 'text' or 'messages' to probe");
      }
      const bool include_tokens = body.value("include_tokens", true);
      const bool include_last_residual = body.value("include_last_residual", false);

      EmotionProbeResult pr;
      coord_.with_model(target, "emotion_probe", [&](ModelBackend& b, std::atomic<bool>&) {
        if (!emotion_service_.has_bank(target)) {
          emotion_service_.calibrate(b, target, cfg_.data_dir / "emotions", -1, true);
        }
        pr = emotion_service_.probe_text(b, target, text, /*cache_tokens=*/true);
        return 0;
      });

      json out = {
          {"ok", true},
          {"model", target},
          {"layer", pr.layer},
          {"tap_index", pr.tap_index},
          {"num_tokens", pr.num_tokens},
          {"last_cos", pr.last_cos},
          {"mean_cos", pr.mean_cos},
          {"peak_cos", pr.peak_cos},
          {"last_z", pr.last_z},
          {"mean_z", pr.mean_z},
          {"valence", pr.valence},
          {"arousal", pr.arousal},
          {"dominant_idx", pr.dominant_idx},
          {"dominant_slug", pr.dominant_slug},
          {"dominant_label", pr.dominant_label},
          {"elapsed_ms", pr.elapsed_ms},
      };
      if (include_tokens) {
        out["token_texts"] = pr.token_texts;
        json tok_cos = json::array();
        json tok_z = json::array();
        for (int t = 0; t < pr.num_tokens; ++t) {
          std::array<float, kNumCoreEmotions> row_c{}, row_z{};
          for (int e = 0; e < kNumCoreEmotions; ++e) {
            row_c[e] = pr.per_token_cos[static_cast<std::size_t>(t) * kNumCoreEmotions + e];
            row_z[e] = pr.per_token_z[static_cast<std::size_t>(t) * kNumCoreEmotions + e];
          }
          tok_cos.push_back(row_c);
          tok_z.push_back(row_z);
        }
        out["per_token_cos"] = std::move(tok_cos);
        out["per_token_z"] = std::move(tok_z);
      }
      if (include_last_residual && !pr.last_residual.empty()) {
        out["last_residual_b64"] = EmotionService::encode_f32_b64(pr.last_residual);
      }
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/emotions/selfie", [this, pinned_model_key](const httplib::Request& req,
                                                           httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);

      EmotionSelfIEReq sr;
      sr.prompt_style = body.value("prompt_style", "affect_fewshot");
      sr.source_mode = body.value("source_mode", "full");
      sr.inject_layer = body.value("inject_layer", body.value("inject_block", -1));
      sr.max_tokens = std::clamp(body.value("max_tokens", 14), 3, 24);
      sr.token_index = body.value("token_index", -1);
      sr.emotion_slug = body.value("emotion", body.value("emotion_slug", ""));
      sr.force = body.value("force", false);
      sr.wait_lock = body.value("wait", true);
      if (body.contains("weights") && body["weights"].is_array()) {
        sr.weights = body["weights"].get<std::vector<float>>();
      }
      if (body.contains("residual_b64") && body["residual_b64"].is_string()) {
        sr.residual = EmotionService::decode_f32_b64(body["residual_b64"].get<std::string>());
      } else if (body.contains("residual") && body["residual"].is_array()) {
        sr.residual = body["residual"].get<std::vector<float>>();
      }

      // Fast non-loading applicability check before acquiring/swapping VRAM
      if (const auto* b = coord_.find_backend(target); b != nullptr && !sr.force) {
        std::string reason;
        if (!EmotionService::is_selfie_applicable(b->info(), &reason)) {
          res.set_content(json({{"ok", true},
                                {"model", target},
                                {"applicable", false},
                                {"inapplicable_reason", reason}})
                              .dump(-1, ' ', false, json::error_handler_t::replace),
                          "application/json");
          return;
        }
      }

      EmotionSelfIEResult out;
      const bool allow_load = is_auto_load_allowed(body);
      if (allow_load) {
        coord_.with_model(target, "emotion_selfie", [&](ModelBackend& b, std::atomic<bool>&) {
          out = emotion_service_.run_selfie(b, target, sr);
          return 0;
        });
      } else {
        const auto st = coord_.try_with_loaded_model(
            target, sr.wait_lock, [&](ModelBackend& b) { out = emotion_service_.run_selfie(b, target, sr); });
        if (st == VRAMCoordinator::TryLoadedStatus::NotLoaded) {
          res.set_content(json({{"ok", false},
                                {"unloaded", true},
                                {"model", target},
                                {"error", "Model not loaded in VRAM"}})
                              .dump(-1, ' ', false, json::error_handler_t::replace),
                          "application/json");
          return;
        }
        if (st == VRAMCoordinator::TryLoadedStatus::Busy) {
          res.set_content(json({{"ok", false},
                                {"busy", true},
                                {"model", target},
                                {"error", "GPU busy"}})
                              .dump(-1, ' ', false, json::error_handler_t::replace),
                          "application/json");
          return;
        }
      }

      json j = {
          {"ok", true},
          {"model", target},
          {"applicable", out.applicable},
          {"inapplicable_reason", out.inapplicable_reason},
          {"prompt_style", out.prompt_style},
          {"source_mode", out.source_mode},
          {"source_label", out.source_label},
          {"verbalization", out.verbalization},
          {"subspace_verbalization", out.subspace_verbalization},
          {"starchart_cos", out.starchart_cos},
          {"starchart_z", out.starchart_z},
          {"valence", out.valence},
          {"arousal", out.arousal},
          {"dominant_idx", out.dominant_idx},
          {"dominant_slug", out.dominant_slug},
          {"dominant_label", out.dominant_label},
          {"probe_agreement", out.probe_agreement},
          {"matched_emotions", out.matched_emotions},
          {"logit_lens_top", out.logit_lens_top},
          {"latency_ms", out.latency_ms},
      };
      res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Post("/v1/emotions/to_steering", [this, pinned_model_key](const httplib::Request& req,
                                                                httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const std::string slug = body.value("emotion", body.value("slug", ""));
      if (slug.empty()) throw std::invalid_argument("Provide 'emotion' slug");

      std::vector<float> dir;
      EmotionVectorRecord meta;
      int emo_layer = -1, num_layers = 0;
      if (!emotion_service_.get_emotion_direction(target, slug, dir, &meta, &emo_layer, &num_layers)) {
        throw std::runtime_error("Emotion '" + slug + "' not found in calibrated bank for " + target);
      }

      SteeringRecord rec;
      rec.slug = "emo_" + meta.slug;
      rec.label = "Emotion: " + meta.label;
      rec.opposite = "Anti-" + meta.label;
      rec.description = meta.cluster + " (Anthropic 2026 emotion vector, L" + std::to_string(emo_layer) + ")";
      rec.snr = meta.snr;
      rec.strength = body.value("strength", 0.0f);
      rec.rms_distributed = body.value("rms_distributed", true);
      rec.stream_mask = body.value("stream_mask", (target == "nemochonk") ? 7u : 1u);
      const int nl = std::max(1, num_layers);
      rec.layer_start = body.value("layer_start", std::max(0, (nl * 35) / 100));
      rec.layer_end = body.value("layer_end", std::min(nl - 1, std::max(rec.layer_start, (nl * 75) / 100)));
      rec.direction = std::move(dir);
      SteeringStore::normalize_unit_rms(rec.direction);

      const auto prof = coord_.model_profile(target);
      const auto steer_dir =
          (prof && !prof->steering_dir.empty()) ? prof->steering_dir : (cfg_.data_dir / "steering" / target);
      steering_store_.upsert_and_save(target, steer_dir, rec);
      const double apply_ms = apply_steering_if_loaded(target);

      push_log("Promoted emotion vector '" + meta.label + "' to steering bank as '" + rec.slug +
               "' on " + target + " (strength=" + std::to_string(rec.strength) + ")");
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"slug", rec.slug},
                            {"label", rec.label},
                            {"strength", rec.strength},
                            {"apply_ms", apply_ms},
                            {"vectors", steering_store_.list_json(target, false)}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    }
  });

  svr.Get("/v1/lexotomy", [this, pinned_model_key](const httplib::Request& req,
                                                   httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      LexotomySpec ls;
      {
        std::lock_guard<std::mutex> lk(aux_mu_);
        auto it = lexotomy_by_model_.find(target);
        if (it != lexotomy_by_model_.end()) ls = it->second;
      }
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"count", ls.token_ids.size()},
                            {"token_ids", ls.token_ids},
                            {"biases", ls.biases}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/lexotomy", [this, pinned_model_key](const httplib::Request& req,
                                                    httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      LexotomySpec ls;
      if (body.contains("token_ids")) ls.token_ids = body["token_ids"].get<std::vector<int32_t>>();
      if (body.contains("biases")) ls.biases = body["biases"].get<std::vector<float>>();
      {
        std::lock_guard<std::mutex> lk(aux_mu_);
        lexotomy_by_model_[target] = ls;
      }
      if (auto* b = coord_.find_backend(target); b && b->is_loaded()) {
        b->set_lexotomy(ls);
      }
      res.set_content(json({{"ok", true}, {"model", target}, {"count", ls.token_ids.size()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Native C++/CUDA Vocabulary Space Builder (/v1/space/build, /v1/space/jobs) ───────────────
  svr.Post("/v1/space/build", [this, pinned_model_key](const httplib::Request& req,
                                                       httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const auto prof = coord_.model_profile(target);
      if (!prof) throw std::runtime_error("Unknown model: " + target);
      if (prof->model_dir.empty() || !std::filesystem::exists(prof->model_dir)) {
        throw std::runtime_error("Model directory not found for " + target + ": " +
                                 prof->model_dir.string());
      }

      std::filesystem::path out_path =
          body.contains("output_path") && body["output_path"].is_string() &&
                  !body["output_path"].get<std::string>().empty()
              ? std::filesystem::path(body["output_path"].get<std::string>())
              : (!prof->space_pack_path.empty()
                     ? prof->space_pack_path
                     : (cfg_.data_dir / "space" / (target + "-space.bin")));

      auto job = std::make_shared<SpaceBuildJob>();
      job->job_id = "space-" + std::to_string(++space_job_seq_);
      job->model_key = target;
      job->state = "running";
      job->progress = 0.01;
      job->stage = "Queued native SSPC v1 builder";
      job->output_path = out_path;

      SpaceBuildConfig sc;
      sc.model_dir = prof->model_dir;
      sc.output_path = out_path;
      sc.device_id = body.value("device_id", hw_.primary_device);
      sc.umap_epochs = std::clamp(body.value("epochs", 120), 25, 300);

      {
        std::lock_guard<std::mutex> lk(space_job_mu_);
        space_jobs_.push_back(job);
        space_job_threads_.emplace_back([this, job, sc]() {
          try {
            const auto st = build_space_pack(
                sc,
                [this, job](double prog, const std::string& stage) {
                  std::lock_guard<std::mutex> lk(space_job_mu_);
                  job->progress = prog;
                  job->stage = stage;
                },
                &job->cancel);
            coord_.update_model_profile(
                job->model_key, [&](ProfileConfig& p) { p.space_pack_path = st.output_path; }, true,
                false);
            {
              std::lock_guard<std::mutex> lk(space_job_mu_);
              job->state = "done";
              job->progress = 1.0;
              job->stage = "Ready (" + std::to_string(st.vocab_size) + " tokens)";
              job->vocab_size = st.vocab_size;
              job->num_regions = st.num_regions;
              job->elapsed_ms = st.elapsed_ms;
              job->output_path = st.output_path;
            }
            push_log("Built SSPC v1 space pack for " + job->model_key + " (" +
                     std::to_string(st.vocab_size) + " tokens) -> " + st.output_path.string());
          } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> lk(space_job_mu_);
            job->state = "error";
            job->error = ex.what();
            job->stage = "Failed";
            push_log("Space pack build failed for " + job->model_key + ": " + ex.what());
          }
        });
      }

      push_log("Started native SSPC v1 space build " + job->job_id + " for " + target);
      res.set_content(json({{"ok", true},
                            {"job_id", job->job_id},
                            {"model", target},
                            {"output_path", out_path.string()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Get("/v1/space/jobs", [this](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(space_job_mu_);
    json arr = json::array();
    for (const auto& j : space_jobs_) {
      arr.push_back({
          {"job_id", j->job_id},
          {"model_key", j->model_key},
          {"state", j->state},
          {"progress", j->progress},
          {"stage", j->stage},
          {"output_path", j->output_path.string()},
          {"vocab_size", j->vocab_size},
          {"num_regions", j->num_regions},
          {"elapsed_ms", j->elapsed_ms},
          {"error", j->error},
      });
    }
    res.set_content(json({{"ok", true}, {"jobs", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  // ── True Cross-Model Xenobrane Tab API (/v1/xenobrane/*) ─────────────────────────────────────
  svr.Get("/v1/xenobrane/bundles", [this](const httplib::Request&, httplib::Response& res) {
    json arr = json::array();
    for (const auto& b : xeno_.list_bundles()) {
      arr.push_back({
          {"bundle_id", b.bundle_id},
          {"name", b.name},
          {"probe_bank_name", b.probe_bank_name},
          {"path", b.path.string()},
          {"concept_count", b.concept_count},
          {"k_dim", b.k_dim},
          {"member_ids", b.member_ids},
          {"member_names", b.member_names},
          {"member_themes", b.member_themes},
          {"mnn25_matrix", b.mnn25_matrix},
          {"cka_matrix", b.cka_matrix},
          {"mean_layout_fidelity", b.mean_layout_fidelity},
          {"mean_layout_fidelity_wide", b.mean_layout_fidelity_wide},
          {"brane_kind", b.brane_kind},
          {"mean_mating_honesty", b.mean_mating_honesty},
          {"mean_anti_echo_lift", b.mean_anti_echo_lift},
          {"mean_sheaf_gluing", b.mean_sheaf_gluing},
          {"mean_op_xeno_alignment", b.mean_op_xeno_alignment},
          {"member_variance_captured", b.member_variance_captured},
          {"member_effective_rank", b.member_effective_rank},
          {"member_mating_honesty", b.member_mating_honesty},
      });
    }
    res.set_content(json({{"ok", true}, {"bundles", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Post("/v1/xenobrane/build", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      XenobraneBuildReq br;
      br.bundle_name = body.value("bundle_name", "frontier_xenobrane");
      if (body.contains("probe_json") && body["probe_json"].is_string()) {
        br.probe_json = body["probe_json"].get<std::string>();
      }
      br.model_ids = body.at("model_ids").get<std::vector<std::string>>();
      br.k_dim = body.value("k_dim", 0);
      br.max_concepts = body.value("max_concepts", 0);
      br.procrustes_iters = body.value("procrustes_iters", 10);
      br.reuse_cached_npz = body.value("reuse_cached_npz", true);
      br.also_export_v1_packs = body.value("also_export_v1_packs", true);
      const std::string jid = xeno_.start_build(br);
      push_log("Started native Xenobrane build job " + jid + " (" + br.bundle_name + ")");
      res.set_content(json({{"ok", true}, {"job_id", jid}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Get("/v1/xenobrane/builds", [this](const httplib::Request&, httplib::Response& res) {
    json arr = json::array();
    for (const auto& j : xeno_.list_build_jobs()) {
      arr.push_back({{"job_id", j.job_id},
                     {"bundle_id", j.bundle_id},
                     {"state", j.state},
                     {"progress", j.progress},
                     {"stage", j.stage},
                     {"output_path", j.output_path.string()},
                     {"error", j.error}});
    }
    res.set_content(json({{"ok", true}, {"jobs", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  auto parse_flight_req = [](const json& body) {
    MultiModelFlightReq fr;
    fr.bundle_id = body.value("bundle_id", std::string{});
    fr.prompt = body.at("prompt").get<std::string>();
    fr.model_ids = body.at("model_ids").get<std::vector<std::string>>();
    fr.use_cache = body.value("use_cache", true);
    fr.generate_output = body.value("generate_output", true);
    fr.max_tokens = body.value("max_tokens", 256);
    fr.temperature = body.value("temperature", 0.7f);
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
      fr.enable_thinking = body["enable_thinking"].get<bool>();
    }
    return fr;
  };

  auto flight_trace_to_json = [](const ModelFlightTrace& tr) {
    return json{
        {"model_id", tr.model_id},
        {"display_name", tr.display_name},
        {"theme_hex", tr.theme_hex},
        {"num_tokens", tr.num_tokens},
        {"num_taps", tr.num_taps},
        {"tap_labels", tr.tap_labels},
        {"token_texts", tr.token_texts},
        {"z_proj_b64", b64_encode(reinterpret_cast<const uint8_t*>(tr.z_proj.data()),
                                  tr.z_proj.size() * sizeof(float))},
        {"out_of_brane_b64", b64_encode(reinterpret_cast<const uint8_t*>(tr.out_of_brane_ratios.data()),
                                        tr.out_of_brane_ratios.size() * sizeof(float))},
        {"mean_out_of_brane", tr.mean_out_of_brane},
        {"has_xenobrane", tr.has_xenobrane},
        {"output_text", tr.output_text},
        {"reasoning_text", tr.reasoning_text},
        {"finish_reason", tr.finish_reason},
        {"prompt_tokens", tr.prompt_tokens},
        {"trace_prompt_tokens", tr.trace_prompt_tokens},
        {"generated_tokens", tr.generated_tokens},
        {"prefill_tps", tr.prefill_tps},
        {"decode_tps", tr.decode_tps},
        {"elapsed_ms", tr.elapsed_ms},
        {"error", tr.error},
        {"has_autobrane", tr.has_autobrane},
        {"autobrane_pack_path", tr.autobrane_pack_path},
        {"autobrane_fam_tag", tr.autobrane_fam_tag},
        {"autobrane_mode", tr.autobrane_mode},
        {"autobrane_concept_count", tr.autobrane_concept_count},
        {"autobrane_k_dim", tr.autobrane_k_dim},
        {"autobrane_num_taps", tr.autobrane_num_taps},
        {"autobrane_tap_labels", tr.autobrane_tap_labels},
        {"autobrane_z_proj_b64",
         b64_encode(reinterpret_cast<const uint8_t*>(tr.autobrane_z_proj.data()),
                    tr.autobrane_z_proj.size() * sizeof(float))},
        {"autobrane_out_of_brane_b64",
         b64_encode(reinterpret_cast<const uint8_t*>(tr.autobrane_out_of_brane.data()),
                    tr.autobrane_out_of_brane.size() * sizeof(float))},
        {"autobrane_mean_oob", tr.autobrane_mean_oob},
    };
  };

  auto flight_job_status_to_json = [](const MultiModelFlightJobStatus& st) {
    json models = json::array();
    for (const auto& m : st.models) {
      models.push_back({
          {"model_id", m.model_id},
          {"display_name", m.display_name},
          {"theme_hex", m.theme_hex},
          {"state", m.state},
          {"output_text", m.output_text},
          {"reasoning_text", m.reasoning_text},
          {"finish_reason", m.finish_reason},
          {"prompt_tokens", m.prompt_tokens},
          {"generated_tokens", m.generated_tokens},
          {"prefill_tps", m.prefill_tps},
          {"decode_tps", m.decode_tps},
          {"elapsed_ms", m.elapsed_ms},
          {"error", m.error},
          {"has_xenobrane", m.has_xenobrane},
          {"has_autobrane", m.has_autobrane},
          {"trace_ready", m.trace_ready},
          {"autobrane_pack_path", m.autobrane_pack_path},
          {"autobrane_k_dim", m.autobrane_k_dim},
          {"autobrane_num_taps", m.autobrane_num_taps},
          {"mean_out_of_brane", m.mean_out_of_brane},
          {"autobrane_mean_oob", m.autobrane_mean_oob},
      });
    }
    int completed_models = 0;
    std::string active_state;
    for (const auto& m : st.models) {
      if (m.state == "done" || m.state == "error" || m.state == "cancelled") ++completed_models;
      if (!st.active_model_id.empty() && m.model_id == st.active_model_id) active_state = m.state;
    }
    return json{
        {"ok", true},
        {"job_id", st.job_id},
        {"bundle_id", st.bundle_id},
        {"prompt", st.prompt},
        {"k_dim", st.k_dim},
        {"state", st.state},
        {"progress", st.progress},
        {"stage", st.stage},
        {"active_model_id", st.active_model_id},
        {"active_model", st.active_model_id},
        {"active_state", active_state},
        {"completed_models", completed_models},
        {"total_models", static_cast<int>(st.models.size())},
        {"error", st.error},
        {"models", std::move(models)},
    };
  };

  svr.Post("/v1/xenobrane/query_flight",
           [this, parse_flight_req, flight_trace_to_json](const httplib::Request& req,
                                                          httplib::Response& res) {
             try {
               const json body = json::parse(req.body);
               const auto fr = parse_flight_req(body);
               const auto out = xeno_.run_query_flight(fr);
               json traces = json::array();
               for (const auto& tr : out.traces) {
                 traces.push_back(flight_trace_to_json(tr));
               }
               res.set_content(json({{"ok", true},
                                     {"bundle_id", out.bundle_id},
                                     {"prompt", out.prompt},
                                     {"k_dim", out.k_dim},
                                     {"traces", std::move(traces)}})
                                   .dump(-1, ' ', false, json::error_handler_t::replace),
                               "application/json");
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                               "application/json");
             }
           });

  svr.Post("/v1/xenobrane/flight/start",
           [this, parse_flight_req, flight_job_status_to_json](const httplib::Request& req,
                                                               httplib::Response& res) {
             try {
               const json body = json::parse(req.body);
               const auto fr = parse_flight_req(body);
               const std::string jid = xeno_.start_flight_job(fr);
               push_log("Started multi-model flight " + jid + " across " +
                        std::to_string(fr.model_ids.size()) + " model(s)");
               if (const auto st = xeno_.flight_job_status(jid)) {
                 res.set_content(flight_job_status_to_json(*st).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
               } else {
                 res.set_content(json({{"ok", true}, {"job_id", jid}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
               }
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                               "application/json");
             }
           });

  svr.Get("/v1/xenobrane/flight/status",
          [this, flight_job_status_to_json](const httplib::Request& req, httplib::Response& res) {
            const std::string jid = req.has_param("job_id") ? req.get_param_value("job_id") : "";
            const auto st =
                jid.empty() ? xeno_.latest_flight_job_status() : xeno_.flight_job_status(jid);
            if (!st) {
              res.status = 404;
              res.set_content(json({{"ok", false}, {"error", "Flight job not found"}}).dump(-1, ' ', false, json::error_handler_t::replace),
                              "application/json");
              return;
            }
            res.set_content(flight_job_status_to_json(*st).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
          });

  svr.Get("/v1/xenobrane/flight/trace",
          [this, flight_trace_to_json](const httplib::Request& req, httplib::Response& res) {
            const std::string jid = req.has_param("job_id") ? req.get_param_value("job_id") : "";
            const std::string mid =
                req.has_param("model_id") ? req.get_param_value("model_id") : "";
            if (jid.empty() || mid.empty()) {
              res.status = 400;
              res.set_content(
                  json({{"ok", false}, {"error", "job_id and model_id are required"}}).dump(-1, ' ', false, json::error_handler_t::replace),
                  "application/json");
              return;
            }
            const auto st = xeno_.flight_job_status(jid);
            const auto tr = xeno_.flight_job_trace(jid, mid);
            if (!st || !tr) {
              res.status = 404;
              res.set_content(json({{"ok", false}, {"error", "Flight trace not found"}}).dump(-1, ' ', false, json::error_handler_t::replace),
                              "application/json");
              return;
            }
            res.set_content(json({{"ok", true},
                                  {"job_id", st->job_id},
                                  {"bundle_id", st->bundle_id},
                                  {"prompt", st->prompt},
                                  {"k_dim", st->k_dim},
                                  {"trace", flight_trace_to_json(*tr)}})
                                .dump(-1, ' ', false, json::error_handler_t::replace),
                            "application/json");
          });

  svr.Post("/v1/xenobrane/flight/cancel", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string jid = body.value("job_id", std::string{});
      const bool cancelled = xeno_.cancel_flight_job(jid);
      res.set_content(json({{"ok", true}, {"cancelled", cancelled}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/xenobrane/port_pins", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      PortPinsReq pr;
      pr.bundle_id = body.at("bundle_id").get<std::string>();
      pr.target_model_ids = body.at("target_model_ids").get<std::vector<std::string>>();
      pr.layer_start_override = body.value("layer_start", -1);
      pr.layer_end_override = body.value("layer_end", -1);
      pr.refine_exact_on_load = body.value("refine_exact_on_load", false);
      pr.apply_if_loaded = body.value("apply_if_loaded", true);
      for (const auto& jp : body.at("pins")) {
        XenobranePin pin;
        pin.concept_id = jp.value("concept_id", -1);
        pin.label = jp.value("label", "");
        pin.delta_beta = jp.value("delta_beta", 0.0f);
        if (jp.contains("custom_z") && jp["custom_z"].is_array()) {
          pin.custom_z = jp["custom_z"].get<std::vector<float>>();
        }
        if (jp.contains("custom_z64") && jp["custom_z64"].is_array()) {
          pin.custom_z64 = jp["custom_z64"].get<std::vector<float>>();
        }
        pr.pins.push_back(std::move(pin));
      }
      const auto out = xeno_.port_pins(pr);
      json targets = json::array();
      for (const auto& t : out.targets) {
        json lks = json::array();
        for (const auto& l : t.locks) lks.push_back(lock_to_json(l));
        targets.push_back({{"model_id", t.model_id},
                           {"ported_count", t.ported_count},
                           {"applied_live", t.applied_live},
                           {"locks", std::move(lks)}});
      }
      res.set_content(json({{"ok", out.ok}, {"error", out.error}, {"targets", std::move(targets)}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Choir Multi-Self Extension Routes (/v1/choir/* + legacy /v1/braid/* aliases) ──────────────
  // Non-disruptive GET endpoints (never trigger VRAM swaps when browsing Choir tab!)
  auto choir_get_state = [this](const httplib::Request&, httplib::Response& res) {
    try {
      auto* b = coord_.find_backend("choir");
      if (!b) b = coord_.find_backend("braid");
      if (!b || !b->is_loaded()) {
        res.set_content(json({{"ok", true}, {"loaded", false}, {"strand_k", 5}}).dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      if (auto* ext = b->choir_ext()) {
        res.set_content(ext->state_json(), "application/json");
        return;
      }
      res.set_content(json({{"ok", false}, {"error", "Choir extension unavailable"}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  };
  auto choir_get_checkpoints = [this](const httplib::Request&, httplib::Response& res) {
    try {
      auto* b = coord_.find_backend("choir");
      if (!b) b = coord_.find_backend("braid");
      if (b) {
        if (auto* ext = b->choir_ext()) {
          res.set_content(ext->list_checkpoints_json(), "application/json");
          return;
        }
      }
      res.set_content(json({{"ok", true}, {"checkpoints", json::array()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  };
  svr.Get("/v1/choir/state", choir_get_state);
  svr.Get("/v1/choir/checkpoints", choir_get_checkpoints);
  svr.Get("/v1/braid/state", choir_get_state);
  svr.Get("/v1/braid/checkpoints", choir_get_checkpoints);

  auto choir_post = [this](const char* op, const httplib::Request& req, httplib::Response& res) {
    try {
      const std::string target_id = coord_.find_backend("choir") ? "choir" : "braid";
      const std::string out = coord_.with_model(
          target_id, std::string("choir:") + op, [&](ModelBackend& b, std::atomic<bool>&) -> std::string {
            auto* ext = b.choir_ext();
            if (!ext) throw std::runtime_error("Choir extension not available on backend");
            if (std::strcmp(op, "control") == 0) return ext->set_control_json(req.body);
            if (std::strcmp(op, "weave") == 0) return ext->run_weave_json(req.body);
            if (std::strcmp(op, "selves") == 0) return ext->run_selves_json(req.body);
            if (std::strcmp(op, "lesion") == 0) return ext->run_lesion_json(req.body);
            if (std::strcmp(op, "switch") == 0) {
              const auto j = json::parse(req.body);
              return ext->switch_checkpoint_json(j.value("revision", ""));
            }
            return "{}";
          });
      res.set_content(out, "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  };
  svr.Post("/v1/choir/control", [choir_post](const auto& req, auto& res) { choir_post("control", req, res); });
  svr.Post("/v1/choir/weave", [choir_post](const auto& req, auto& res) { choir_post("weave", req, res); });
  svr.Post("/v1/choir/selves", [choir_post](const auto& req, auto& res) { choir_post("selves", req, res); });
  svr.Post("/v1/choir/lesion", [choir_post](const auto& req, auto& res) { choir_post("lesion", req, res); });
  svr.Post("/v1/choir/switch", [choir_post](const auto& req, auto& res) { choir_post("switch", req, res); });
  svr.Post("/v1/braid/control", [choir_post](const auto& req, auto& res) { choir_post("control", req, res); });
  svr.Post("/v1/braid/weave", [choir_post](const auto& req, auto& res) { choir_post("weave", req, res); });
  svr.Post("/v1/braid/selves", [choir_post](const auto& req, auto& res) { choir_post("selves", req, res); });
  svr.Post("/v1/braid/lesion", [choir_post](const auto& req, auto& res) { choir_post("lesion", req, res); });
  svr.Post("/v1/braid/switch", [choir_post](const auto& req, auto& res) { choir_post("switch", req, res); });

  // ── Native First-Time Setup & GPU NVFP4 Packing (/v1/setup/*) ────────────────────────────────
  svr.Post("/v1/setup/prepare", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      SetupPrepareReq sr;
      sr.model_key = body.value("model_key", "cascade");
      const auto prof_opt = coord_.model_profile(sr.model_key);
      sr.hf_repo_id = body.value("hf_repo_id", prof_opt ? prof_opt->hf_repo_id : std::string());
      if (body.contains("target_dir") && body["target_dir"].is_string() &&
          !body["target_dir"].get<std::string>().empty()) {
        sr.target_dir = expand_tilde_path(body["target_dir"].get<std::string>());
      } else if (prof_opt && !prof_opt->model_dir.empty()) {
        sr.target_dir = prof_opt->model_dir;
      } else {
        sr.target_dir = cfg_.data_dir / "models" / sr.model_key;
      }
      sr.download_from_hf = body.value("download_from_hf", true);
      sr.build_nvfp4_pack = body.value("build_nvfp4_pack", true);
      sr.keep_bf16_shards = body.value("keep_bf16_shards", true);
      sr.hf_token = body.value("hf_token", "");
      const std::string mk = sr.model_key;
      sr.on_complete = [this, mk](const std::filesystem::path& out_dir) {
        const auto pack_path = out_dir / "experts_nvfp4.safetensors";
        coord_.update_model_profile(
            mk,
            [&](ProfileConfig& p) {
              p.model_dir = out_dir;
              if (std::filesystem::exists(pack_path)) p.expert_pack_path = pack_path;
            },
            /*save_to_disk=*/true,
            /*mark_dirty_if_loaded=*/false);
        push_log("First-time setup complete for " + mk + " -> " + out_dir.string());
      };
      const std::string jid = setup_.start_prepare(sr);
      push_log("Started native first-time setup job " + jid + " for " + sr.model_key);
      res.set_content(json({{"ok", true}, {"job_id", jid}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Get("/v1/setup/jobs", [this](const httplib::Request&, httplib::Response& res) {
    json arr = json::array();
    for (const auto& j : setup_.list_jobs()) {
      arr.push_back({{"job_id", j.job_id},
                     {"model_key", j.model_key},
                     {"state", j.state},
                     {"progress", j.progress},
                     {"stage", j.stage},
                     {"bytes_done", j.bytes_done},
                     {"bytes_total", j.bytes_total},
                     {"tensors_packed", j.tensors_packed},
                     {"tensors_total", j.tensors_total},
                     {"output_dir", j.output_dir.string()},
                     {"expert_pack_path", j.expert_pack_path.string()},
                     {"error", j.error}});
    }
    res.set_content(json({{"ok", true}, {"jobs", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  svr.Post(R"(/v1/setup/cancel/([A-Za-z0-9_.-]+))",
           [this](const httplib::Request& req, httplib::Response& res) {
             const bool ok = setup_.cancel_job(req.matches[1]);
             res.set_content(json({{"ok", ok}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
           });

  // ── Living Concept Library & Non-Verbal Xeno-Atom Routes (/v1/concepts/*) ────────────────────
  svr.Get("/v1/concepts/library", [this, pinned_model_key](const httplib::Request& req,
                                                           httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      bool include_dirs = false;
      if (req.has_param("include_directions")) {
        const std::string v = req.get_param_value("include_directions");
        include_dirs = (v == "1" || v == "true" || v == "yes");
      }
      const auto sum = concepts_.summary(target);
      const auto atoms = concepts_.list_atoms(target, std::nullopt, include_dirs);
      json out = ConceptLibraryService::summary_to_json(sum);
      out["ok"] = true;
      out["counts"] = {
          {"verified", sum.verified_count},
          {"xeno", sum.xeno_count},
          {"candidate", sum.candidate_count},
          {"machinery", sum.machinery_count},
      };
      json arr = json::array();
      for (const auto& a : atoms) arr.push_back(ConceptLibraryService::atom_to_json(a, include_dirs));
      out["atoms"] = std::move(arr);
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/concepts/decompose", [this, pinned_model_key](const httplib::Request& req,
                                                              httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      DecomposeReq dr;
      dr.model_id = target;
      dr.prompt = body.value("prompt", "");
      dr.layer = body.value("layer", -1);
      dr.top_k_verbal = body.value("top_k_tokens", body.value("top_k_verbal", 24));
      dr.max_positions = body.value("max_positions", 64);
      dr.harvest_to_pool = body.value("harvest_to_pool", true);
      dr.harvest_min_unexplained = body.value("harvest_min_unexplained", 0.25f);
      const auto r = concepts_.decompose_prompt(dr);
      json out = ConceptLibraryService::decompose_to_json(r);
      out["harvested_count"] = r.pool_appended;
      out["per_token"] = out["points"];
      push_log("Decomposed prompt on " + target + ": verbal=" +
               std::to_string(static_cast<int>(r.mean_verbal_share * 100.0f)) + "% unexplained=" +
               std::to_string(static_cast<int>(r.mean_unexplained_share * 100.0f)) + "% (+" +
               std::to_string(r.pool_appended) + " pool)");
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/concepts/harvest", [this, pinned_model_key](const httplib::Request& req,
                                                            httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      HarvestReq hr;
      hr.model_id = target;
      hr.max_new_atoms = body.value("max_new_atoms", 16);
      hr.min_cluster_size = body.value("min_cluster_size", 4);
      hr.min_cohesion_cos = body.value("min_cohesion_cos", 0.45f);
      hr.merge_cos_thresh = body.value("merge_cos_thresh", 0.80f);
      hr.machinery_freq_thresh = body.value("machinery_freq_thresh", 0.15f);
      hr.clear_matched_from_pool = body.value("clear_matched_from_pool", false);
      const auto r = concepts_.harvest_candidates(hr);
      json out = ConceptLibraryService::harvest_to_json(r);
      out["created_atoms"] = r.new_atom_ids;
      out["machinery_filtered"] = r.machinery_flagged;
      push_log("Harvested Representations on " + target + ": +" +
               std::to_string(r.new_atoms_added) + " atoms (total=" +
               std::to_string(r.total_atoms) + ")");
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/concepts/autointerp", [this, pinned_model_key](const httplib::Request& req,
                                                               httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      AutointerpReq ar;
      ar.model_id = target;
      ar.describer_model = body.value("describer_model", "");
      if (body.contains("atom_ids") && body["atom_ids"].is_array()) {
        ar.atom_ids = body["atom_ids"].get<std::vector<std::string>>();
      }
      ar.max_atoms = body.value("max_atoms", 16);
      ar.n_describe = body.value("n_describe", 12);
      ar.n_pos = body.value("n_pos", 8);
      ar.n_neg = body.value("n_neg", 8);
      ar.force_relabel = body.value("force_relabel", false);
      const auto r = concepts_.run_autointerp_falsify(ar);
      json out = ConceptLibraryService::autointerp_to_json(r);
      out["evaluated"] = out["items"];
      push_log("Autointerp falsification on " + target + ": verified=" +
               std::to_string(r.verified_count) + " xeno=" + std::to_string(r.xeno_count) +
               " candidate=" + std::to_string(r.candidate_count));
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/concepts/knockout_verify", [this, pinned_model_key](const httplib::Request& req,
                                                                    httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      KnockoutVerifyReq kr;
      kr.model_id = target;
      kr.atom_id = body.at("atom_id").get<std::string>();
      kr.prompt = body.value("prompt", "");
      kr.pos = body.value("pos", -1);
      kr.max_tokens = body.value("max_tokens", 24);
      kr.strength = body.value("strength", 1.0f);
      kr.layer_half_window = body.value("layer_half_window", 2);
      const auto r = concepts_.verify_knockout(kr);
      json out = ConceptLibraryService::knockout_to_json(r);
      out["base_text"] = r.baseline_text;
      push_log("Knockout verify " + kr.atom_id + " on " + target + ": ratio=" +
               std::to_string(r.causal_ratio) +
               (r.causal_verified ? " [VERIFIED]" : " [BELOW CONTROL]"));
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/concepts/project_xenobrane", [this, pinned_model_key](const httplib::Request& req,
                                                                      httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      ProjectAtomXenobraneReq pr;
      pr.model_id = target;
      pr.atom_id = body.at("atom_id").get<std::string>();
      pr.bundle_id = body.value("bundle_id", "");
      if (pr.bundle_id.empty()) {
        const auto bundles = xeno_.list_bundles();
        if (!bundles.empty()) pr.bundle_id = bundles.front().bundle_id;
      }
      pr.top_k_concepts = body.value("top_k_concepts", 10);
      const auto r = concepts_.project_to_xenobrane(pr);
      json out = ConceptLibraryService::xenobrane_project_to_json(r);
      const float oob = std::clamp(r.out_of_brane_ratio, 0.0f, 1.0f);
      out["brane_explained_var"] = std::max(0.0f, 1.0f - oob * oob);
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Activation-Guided Loom & Stratified Activation Ribbon Routes (/v1/loom/*) ────────────────
  svr.Get("/v1/loom/sessions", [this, pinned_model_key](const httplib::Request& req,
                                                        httplib::Response& res) {
    try {
      std::string filter_model = pinned_model_key;
      if (req.has_param("model") && !req.get_param_value("model").empty()) {
        filter_model = req.get_param_value("model");
      }
      json arr = json::array();
      for (const auto& s : loom_.list_sessions(filter_model)) {
        arr.push_back(LoomService::session_summary_to_json(s));
      }
      res.set_content(json({{"ok", true}, {"sessions", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Get(R"(/v1/loom/session/([A-Za-z0-9_.-]+))",
          [this](const httplib::Request& req, httplib::Response& res) {
            try {
              const std::string sid = req.matches[1];
              const auto sess = loom_.get_session(sid);
              if (!sess) {
                res.status = 404;
                res.set_content(
                    json({{"ok", false}, {"error", "Loom session not found: " + sid}}).dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
                return;
              }
              json out = LoomService::session_to_json(*sess, true);
              out["ok"] = true;
              out["session"] = LoomService::session_to_json(*sess, true);
              res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            } catch (const std::exception& ex) {
              res.status = 400;
              res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace),
                              "application/json");
            }
          });

  svr.Post("/v1/loom/analyze", [this, pinned_model_key](const httplib::Request& req,
                                                        httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      LoomAnalyzeReq ar;
      ar.model_id = target;
      ar.prompt = body.value("prompt", "");
      ar.prompt_mode = body.value("prompt_mode", "chat");
      ar.generate_tokens = std::clamp(body.value("generate_tokens", 256), 0, 2048);
      ar.temperature = std::clamp(body.value("temperature", 0.0f), 0.0f, 2.0f);
      ar.max_positions = std::clamp(
          body.value("max_positions", std::max(384, ar.generate_tokens + 128)), 4, 2048);
      ar.max_rs_positions = std::clamp(body.value("max_rs_positions", 10), 0, 32);
      ar.rival_prob_thresh = body.value("rival_prob_thresh", 0.05f);
      ar.veto_delta_thresh = body.value("veto_delta_thresh", 0.12f);
      ar.bundle_id = body.value("bundle_id", "");
      const auto r = loom_.analyze_session(ar);
      push_log("Analyzed Loom root on " + target + " (" + r.session.session_id + ", " +
               std::to_string(r.session.nodes.empty() ? 0 : r.session.nodes[0].ribbon.size()) +
               " tok, rs_lens=" +
               std::string((!r.session.nodes.empty() && r.session.nodes[0].has_rs_lens) ? "on"
                                                                                        : "off") +
               ")");
      res.set_content(LoomService::analyze_result_to_json(r).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loom/fork", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      LoomForkReq fr;
      fr.session_id = body.at("session_id").get<std::string>();
      fr.parent_node_id = body.value("parent_node_id", "root");
      fr.fork_pos = body.value("fork_pos", -1);
      fr.op = loom_fork_op_from_string(body.value("op", "knockout"));
      fr.target_label = body.value("target_label", "");
      fr.target_atom_id = body.value("target_atom_id", "");
      fr.injected_text = body.value("injected_text", "");
      fr.forced_token_id = body.value("forced_token_id", -1);
      fr.strength = std::clamp(body.value("strength", 1.0f), 0.05f, 4.0f);
      fr.layer_start = body.value("layer_start", -1);
      fr.layer_end = body.value("layer_end", -1);
      fr.max_tokens = std::clamp(body.value("max_tokens", 128), 0, 2048);
      fr.temperature = std::clamp(body.value("temperature", 0.0f), 0.0f, 2.0f);
      fr.include_random_control = body.value("include_random_control", true);
      fr.ablate_winner_on_rescue = body.value("ablate_winner_on_rescue", false);
      fr.analyze_child = body.value("analyze_child", true);
      const auto r = loom_.fork_branch(fr);
      push_log("Loom fork " + loom_fork_op_to_string(fr.op) + " on " + fr.session_id + " @t" +
               std::to_string(fr.fork_pos) +
               (r.has_control_sibling ? (" (causal_ratio=" + std::to_string(r.node.causal_ratio) + ")")
                                      : ""));
      res.set_content(LoomService::fork_result_to_json(r).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loom/continue", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      LoomFollowUpReq fr;
      fr.session_id = body.at("session_id").get<std::string>();
      fr.parent_node_id = body.value("parent_node_id", "root");
      fr.user_message = body.at("user_message").get<std::string>();
      fr.max_tokens = std::clamp(body.value("max_tokens", 256), 1, 2048);
      fr.temperature = std::clamp(body.value("temperature", 0.7f), 0.0f, 2.0f);
      fr.analyze_child = body.value("analyze_child", true);
      const auto r = loom_.continue_follow_up(fr);
      push_log("Loom follow-up on " + fr.session_id + " from " + fr.parent_node_id +
               (r.ok ? (" -> " + r.node.node_id) : (" [error: " + r.error + "]")));
      res.set_content(LoomService::fork_result_to_json(r).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loom/rollout", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      LoomRolloutReq rr;
      rr.session_id = body.at("session_id").get<std::string>();
      rr.parent_node_id = body.value("parent_node_id", "root");
      rr.fork_pos = body.value("fork_pos", -1);
      rr.count = std::clamp(body.value("count", 3), 1, 6);
      rr.max_tokens = std::clamp(body.value("max_tokens", 128), 1, 2048);
      rr.temperature = std::clamp(body.value("temperature", 0.85f), 0.0f, 2.0f);
      rr.top_p = std::clamp(body.value("top_p", 0.95f), 0.05f, 1.0f);
      rr.analyze_children = body.value("analyze_children", true);
      const auto r = loom_.rollout_branches(rr);
      push_log("Loom rollout x" + std::to_string(r.nodes.size()) + " on " + rr.session_id +
               " from " + rr.parent_node_id + " @t" + std::to_string(rr.fork_pos));
      res.set_content(LoomService::rollout_result_to_json(r).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loom/bookmark", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string sid = body.at("session_id").get<std::string>();
      const std::string nid = body.at("node_id").get<std::string>();
      const auto sess = loom_.toggle_bookmark(sid, nid);
      if (!sess) {
        res.status = 404;
        res.set_content(
            json({{"ok", false}, {"error", "Could not toggle bookmark for node " + nid}}).dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
        return;
      }
      json out = LoomService::session_to_json(*sess, true);
      out["ok"] = true;
      out["session"] = LoomService::session_to_json(*sess, true);
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loom/to_autobrane", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      LoomToAutobraneReq tr;
      tr.session_id = body.at("session_id").get<std::string>();
      tr.node_id = body.value("node_id", std::string{});
      tr.max_tokens = std::clamp(body.value("max_tokens", 2048), 8, 2048);
      const std::string fmt = body.value("format", std::string("binary"));

      const auto r = loom_.export_chain_to_autobrane(tr);
      push_log("Loom -> Autobrane " + tr.session_id + " (" + r.node_id + "): " +
               (r.ok ? (std::to_string(r.num_tokens) + " tok x " + std::to_string(r.num_taps) +
                        " taps [" + r.chain_summary + "]")
                     : ("error: " + r.error)));

      const json meta = LoomService::to_autobrane_meta_json(r);
      if (!r.ok || fmt == "json") {
        if (!r.ok) res.status = 400;
        res.set_content(meta.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        return;
      }

      // Compact binary framing ("ABFL" + uint32 LE json_len + JSON meta + raw BF16 [T, num_taps, H])
      const std::string meta_bytes = meta.dump(-1, ' ', false, json::error_handler_t::replace);
      const uint32_t meta_len = static_cast<uint32_t>(meta_bytes.size());
      const std::size_t taps_bytes = r.taps_bf16.size() * sizeof(uint16_t);
      std::string out;
      out.reserve(8 + meta_bytes.size() + taps_bytes);
      out.append("ABFL", 4);
      out.append(reinterpret_cast<const char*>(&meta_len), sizeof(uint32_t));
      out.append(meta_bytes);
      if (taps_bytes > 0) {
        out.append(reinterpret_cast<const char*>(r.taps_bf16.data()), taps_bytes);
      }
      res.set_content(std::move(out), "application/octet-stream");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loom/prune", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string sid = body.at("session_id").get<std::string>();
      const std::string nid = body.at("node_id").get<std::string>();
      const bool ok = loom_.prune_node(sid, nid);
      if (!ok) {
        res.status = 400;
        res.set_content(json({{"ok", false}, {"error", "Could not prune node " + nid}}).dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
      }
      const auto sess = loom_.get_session(sid);
      json out = sess ? LoomService::session_to_json(*sess, true) : json::object();
      out["ok"] = true;
      if (sess) out["session"] = LoomService::session_to_json(*sess, true);
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  // ── Causal Lens Suite: Swap (Interchange Patching), Logit Race, Thought Chain, Space ξ Atoms ──
  auto dump_safe = [](const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
  };
  auto normalize_swap_dir = [](const std::string& d) -> std::string {
    if (d == "receiver_to_donor" || d == "b_to_a") return "receiver_to_donor";
    return "donor_to_receiver";
  };

  svr.Post("/v1/lens/swap", [this, pinned_model_key, dump_safe, normalize_swap_dir](
                                const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      SwapPatchReq sr;
      sr.model_id = resolve_target_model(req, body, pinned_model_key);
      sr.donor_prompt = body.value("donor_prompt", body.value("prompt_a", ""));
      sr.receiver_prompt = body.value("receiver_prompt", body.value("prompt_b", ""));
      sr.direction = normalize_swap_dir(body.value("direction", "donor_to_receiver"));
      sr.subspace_mode = body.value("subspace_mode", "full");
      sr.layer_stride = body.value("layer_stride", body.value("stride", 0));
      sr.max_positions = std::clamp(body.value("max_positions", 32), 2, 64);
      sr.target_a_id = body.value("target_a_id", int32_t{-1});
      sr.target_b_id = body.value("target_b_id", int32_t{-1});
      sr.bundle_id = body.value("bundle_id", "");
      const auto r = causal_lens_.run_swap(sr);
      push_log("Swap (" + sr.subspace_mode + ", " + sr.direction + ") on " + sr.model_id + ": " +
               (r.ok ? (r.target_a_text + " vs " + r.target_b_text + " · final_rec=" +
                        std::to_string(r.final_cell_recovery))
                     : ("error: " + r.error)));
      res.set_content(dump_safe(CausalLensService::swap_result_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Post("/v1/lens/swap_cell", [this, pinned_model_key, dump_safe, normalize_swap_dir](
                                     const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      SwapCellInspectReq ir;
      ir.model_id = resolve_target_model(req, body, pinned_model_key);
      ir.donor_prompt = body.value("donor_prompt", body.value("prompt_a", ""));
      ir.receiver_prompt = body.value("receiver_prompt", body.value("prompt_b", ""));
      ir.direction = normalize_swap_dir(body.value("direction", "donor_to_receiver"));
      ir.subspace_mode = body.value("subspace_mode", "full");
      ir.layer = body.value("layer", 0);
      ir.pos = body.value("pos", 0);
      ir.max_positions = std::clamp(body.value("max_positions", 32), 2, 64);
      ir.top_k = std::clamp(body.value("top_k", 8), 1, 16);
      ir.arm_sculpt_pin = body.value("arm_sculpt_pin", body.value("arm_pin", false));
      ir.pin_strength = std::clamp(body.value("pin_strength", 1.0f), -2.0f, 2.0f);
      ir.bundle_id = body.value("bundle_id", "");
      const auto r = causal_lens_.inspect_swap_cell(ir);
      res.set_content(dump_safe(CausalLensService::swap_inspect_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Post("/v1/lens/race", [this, pinned_model_key, dump_safe](const httplib::Request& req,
                                                                httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      LogitRaceReq rr;
      rr.model_id = resolve_target_model(req, body, pinned_model_key);
      rr.prompt = body.value("prompt", "");
      rr.prompt_mode = body.value("prompt_mode", "raw");
      rr.token_pos = body.value("token_pos", -1);
      rr.bundle_id = body.value("bundle_id", "");
      if (body.contains("candidate_ids") && body["candidate_ids"].is_array()) {
        for (const auto& cid : body["candidate_ids"]) {
          if (cid.is_number_integer()) rr.candidate_ids.push_back(cid.get<int32_t>());
        }
      }
      const auto r = causal_lens_.run_logit_race(rr);
      push_log("Logit Race on " + rr.model_id + ": " +
               (r.ok ? (r.candidate_texts[0] + " vs " + r.candidate_texts[1] + " / " +
                        r.candidate_texts[2] + " (err=" + std::to_string(r.exactness_error) + ")")
                     : ("error: " + r.error)));
      res.set_content(dump_safe(CausalLensService::logit_race_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Post("/v1/lens/thought_chain", [this, pinned_model_key, dump_safe](
                                         const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      ThoughtChainReq tr;
      tr.model_id = resolve_target_model(req, body, pinned_model_key);
      tr.prompt = body.value("prompt", "");
      tr.prompt_mode = body.value("prompt_mode", "raw");
      tr.max_thoughts = std::clamp(body.value("max_thoughts", 8), 2, 14);
      tr.include_xi_atoms = body.value("include_xi_atoms", true);
      tr.target_token_id = body.value("target_token_id", int32_t{-1});
      tr.bundle_id = body.value("bundle_id", "");
      const auto r = causal_lens_.run_thought_chain(tr);
      push_log("Thought Chain on " + tr.model_id + ": " +
               (r.ok ? (std::to_string(r.nodes.size()) + " thoughts, " +
                        std::to_string(r.edges.size()) + " edges -> \"" + r.target_token_text + "\"")
                     : ("error: " + r.error)));
      res.set_content(dump_safe(CausalLensService::thought_chain_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Get("/v1/concepts/space_atoms", [this, pinned_model_key, dump_safe](
                                          const httplib::Request& req, httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      int max_atoms = 128;
      if (req.has_param("max_atoms")) {
        try {
          max_atoms = std::clamp(std::stoi(req.get_param_value("max_atoms")), 1, 256);
        } catch (...) {
        }
      }
      const auto r = causal_lens_.compute_space_atoms(target, max_atoms);
      res.set_content(dump_safe(CausalLensService::space_atoms_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Post("/v1/lens/jacobian/grid", [this, pinned_model_key, dump_safe](
                                         const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      JacobianGridReq gr;
      gr.model_id = resolve_target_model(req, body, pinned_model_key);
      gr.prompt = body.value("prompt", "");
      gr.lens = body.value("lens", "jacobian");
      gr.top_k = std::clamp(body.value("top_k", 10), 1, 32);
      gr.generate_tokens = std::clamp(body.value("generate", body.value("generate_tokens", 0)), 0, 32);
      gr.hub_strip = body.value("hub_strip", true);
      gr.max_positions = std::clamp(body.value("max_positions", 48), 1, 96);
      gr.layer_stride = std::clamp(body.value("layer_stride", 1), 1, 8);
      const auto r = causal_lens_.run_jacobian_grid(gr);
      push_log("Jacobian Grid (" + r.lens_used + ") on " + gr.model_id + ": " +
               (r.ok ? (std::to_string(r.token_ids.size()) + " tok x " +
                        std::to_string(r.layers.size()) + " layers in " +
                        std::to_string(static_cast<int>(r.elapsed_ms)) + " ms")
                     : ("error: " + r.error)));
      res.set_content(dump_safe(CausalLensService::jacobian_grid_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Post("/v1/lens/jacobian/ranks", [this, pinned_model_key, dump_safe](
                                          const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      JacobianRankReq rr;
      rr.model_id = resolve_target_model(req, body, pinned_model_key);
      rr.token_id = body.value("token_id", int32_t{-1});
      const auto r = causal_lens_.compute_jacobian_ranks(rr);
      res.set_content(dump_safe(CausalLensService::jacobian_rank_to_json(r)), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})), "application/json");
    }
  });

  svr.Post("/v1/lens/jacobian/cell_reads",
           [this, pinned_model_key, dump_safe](const httplib::Request& req, httplib::Response& res) {
             try {
               const json body = req.body.empty() ? json::object() : json::parse(req.body);
               JacobianCellReadsReq cr;
               cr.model_id = resolve_target_model(req, body, pinned_model_key);
               cr.layer = body.value("layer", 0);
               cr.pos = body.value("pos", 0);
               cr.scope = body.value("scope", "layer");
               cr.max_sources = std::clamp(body.value("max_sources", 20), 1, 24);
               const auto r = causal_lens_.compute_jacobian_cell_reads(cr);
               res.set_content(dump_safe(CausalLensService::jacobian_cell_reads_to_json(r)),
                               "application/json");
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})),
                               "application/json");
             }
           });

  svr.Post("/v1/lens/jacobian/tokenize",
           [this, pinned_model_key, dump_safe](const httplib::Request& req, httplib::Response& res) {
             try {
               const json body = req.body.empty() ? json::object() : json::parse(req.body);
               const std::string target = resolve_target_model(req, body, pinned_model_key);
               const std::string text = body.value("text", "");
               const auto r = causal_lens_.tokenize_pin_text(target, text);
               res.set_content(dump_safe(CausalLensService::jacobian_tokenize_to_json(r)),
                               "application/json");
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(dump_safe(json({{"ok", false}, {"error", ex.what()}})),
                               "application/json");
             }
           });
}

void AutobraneServer::start() {
  if (running_.exchange(true)) return;
  coord_.start();
  hermes_.start();

  auto spawn_listener = [&](int port, std::string pinned_model) {
    Listener l;
    l.port = port;
    l.pinned_model = std::move(pinned_model);
    l.server = std::make_unique<httplib::Server>();
    register_routes(*l.server, l.pinned_model);
    auto* raw_svr = l.server.get();
    const std::string host = cfg_.host;
    l.thread = std::thread([raw_svr, host, port]() {
      bool bound = false;
      for (int attempt = 0; attempt < 25; ++attempt) {
        if (raw_svr->bind_to_port(host, port)) {
          bound = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
      if (!bound) {
        spdlog::error("[autobrane-serve] Failed to bind {}:{} after retries", host, port);
        return;
      }
      spdlog::info("[autobrane-serve] Listening on http://{}:{}", host, port);
      raw_svr->listen_after_bind();
    });
    listeners_.push_back(std::move(l));
  };

  // Master endpoint (:8010)
  spawn_listener(cfg_.port, "");
  push_log("Autobrane master listener started on http://" + cfg_.host + ":" +
           std::to_string(cfg_.port));

  // Optional legacy per-model compatibility ports
  for (const auto& mc : cfg_.models) {
    if (mc.legacy_port > 0 && mc.legacy_port != cfg_.port) {
      spawn_listener(mc.legacy_port, mc.id);
      push_log("Legacy compatibility listener :" + std::to_string(mc.legacy_port) + " -> " + mc.id);
    }
  }

  if (!cfg_.start_unloaded && !cfg_.startup_model.empty()) {
    push_log("Startup preload requested for model '" + cfg_.startup_model + "'");
    coord_.submit_intent(cfg_.startup_model, "startup");
  } else {
    push_log("Server ready in unloaded standby (0 B GPU VRAM) — auto_load=" +
             std::string(auto_load_.load() ? "true" : "false"));
  }
}

void AutobraneServer::stop() {
  if (!running_.exchange(false)) return;
  hermes_.stop();
  // Stop HTTP listeners first so no concurrent /v1/space/build can mutate space_job_threads_.
  for (auto& l : listeners_) {
    if (l.server) l.server->stop();
  }
  for (auto& l : listeners_) {
    if (l.thread.joinable()) l.thread.join();
  }
  listeners_.clear();
  std::vector<std::thread> threads_to_join;
  {
    std::lock_guard<std::mutex> lk(space_job_mu_);
    for (auto& j : space_jobs_) j->cancel.store(true, std::memory_order_release);
    threads_to_join.swap(space_job_threads_);
  }
  for (auto& th : threads_to_join) {
    if (th.joinable()) th.join();
  }
  coord_.stop();
}

void AutobraneServer::wait() {
  for (auto& l : listeners_) {
    if (l.thread.joinable()) l.thread.join();
  }
}

}  // namespace autobrane
