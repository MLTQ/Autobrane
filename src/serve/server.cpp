#include "serve/server.h"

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
      tap_streamer_(cfg_.tap_socket, 0, 4),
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
  coord_.set_tap_streamer(&tap_streamer_);

  // Pre-scan saved Affect/steering directories for every configured model (non-loading)
  for (const auto& mc : cfg_.models) {
    if (!mc.steering_dir.empty()) {
      steering_store_.load_model_dir(mc.id, mc.steering_dir, 0);
    }
  }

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
  if (b) {
    if (auto* le = const_cast<ModelBackend*>(b)->loop_ext()) {
      loop_opts = le->supported_loop_passes();
      const int lp = le->loop_passes();
      if (lp > 0) live_loop = lp;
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

nlohmann::json AutobraneServer::server_config_json() const {
  const auto at_cfg = auto_think_config_snapshot();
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
      {"legacy_ports", std::move(legacy_ports)},
      {"routes",
       json::array({"/v1/chat/completions", "/v1/messages", "/v1/decisions", "/v1/auto_think",
                    "/v1/models", "/v1/models/<id>/config", "/v1/load", "/v1/unload", "/unload-all",
                    "/swap/<model>", "/v1/server/config", "/v1/live", "/v1/live/snapshot",
                    "/v1/steering", "/v1/steering/extract", "/v1/lexotomy", "/v1/loop",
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
      LoraStatus live_lora;
      if (b) {
        if (auto* le = const_cast<ModelBackend*>(b)->loop_ext()) {
          loop_opts = le->supported_loop_passes();
          if (le->loop_passes() > 0) live_loop = le->loop_passes();
        }
        if (auto* lre = const_cast<ModelBackend*>(b)->lora_ext()) {
          live_lora = lre->lora_status();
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
          {"model_streams", (mc.id == "nemochonk") ? 3 : 1},
          {"max_ctx", mc.max_ctx},
          {"prefill_chunk", mc.prefill_chunk},
          {"l1_vram_gb", mc.l1_vram_gb},
          {"l2_ram_gb", mc.l2_ram_gb},
          {"max_pinned_experts", mc.max_pinned_experts},
          {"loop_passes", live_loop},
          {"supported_loop_passes", loop_opts},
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
        {"tap_recorded_model", tap_streamer_.active_model()},
        {"tap_recorded_packets", tap_streamer_.recorded_packet_count()},
        {"server_config", server_config_json()},
        {"auto_think", decision_api::auto_think_config_to_json(auto_think_config_snapshot())},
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
      push_log("Server config updated: auto_load=" +
               std::string(auto_load_.load() ? "true" : "false") +
               " start_unloaded=" + std::string(start_unloaded_.load() ? "true" : "false") +
               " auto_think=" +
               std::string(auto_think_config_snapshot().enabled ? "true" : "false"));
      json out = server_config_json();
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
      if (body.contains("tools")) prompt.tools_json = body["tools"].dump(-1, ' ', false, json::error_handler_t::replace);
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
      gp.sampling.temperature = json_or<float>(body, "temperature", 0.7f);
      gp.sampling.top_p = json_or<float>(body, "top_p", 0.95f);
      gp.sampling.top_k = json_or<int>(body, "top_k", 64);
      if (body.contains("seed") && body["seed"].is_number_integer()) {
        gp.sampling.seed = body["seed"].get<uint64_t>();
      }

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
        json msg = {{"role", "assistant"}, {"content", stats.full_text}};
        if (!stats.full_reasoning.empty()) msg["reasoning_content"] = stats.full_reasoning;
        json resp = {
            {"id", "chatcmpl-" + std::to_string(run_id)},
            {"object", "chat.completion"},
            {"model", model_id_str},
            {"choices", json::array({{{"index", 0}, {"message", std::move(msg)}, {"finish_reason", stats.finish_reason}}})},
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
      GenerateParams gp;
      gp.max_new_tokens = json_or<int>(body, "max_tokens", 1024);
      gp.sampling.temperature = json_or<float>(body, "temperature", 0.7f);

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
      content.push_back({{"type", "text"}, {"text", stats.full_text}});
      json out = {
          {"id", "msg_autobrane"},
          {"type", "message"},
          {"role", "assistant"},
          {"model", target},
          {"content", std::move(content)},
          {"stop_reason", stats.finish_reason == "length" ? "max_tokens" : "end_turn"},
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
      const auto t0 = std::chrono::steady_clock::now();
      coord_.with_model(target, "eval_nll", [&](ModelBackend& b, std::atomic<bool>&) {
        std::vector<int32_t> toks;
        if (body.contains("tokens") && body["tokens"].is_array()) {
          toks = body["tokens"].get<std::vector<int32_t>>();
        } else {
          const std::string text = body.value("text", body.value("prompt", ""));
          toks = b.encode_plain_text(text);
        }
        n_toks = toks.size();
        if (toks.size() >= 2) {
          nll = b.eval_nll(toks);
        }
        return 0;
      });
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const double ppl = std::isfinite(nll) ? std::exp(std::clamp(nll, 0.0, 20.0)) : 0.0;
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"num_tokens", n_toks},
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

  // Recursive Loop-Pass Depth Control (/v1/loop for Inkling & Choir)
  svr.Get("/v1/loop", [this, pinned_model_key](const httplib::Request& req,
                                               httplib::Response& res) {
    try {
      const std::string target = resolve_target_model(req, json::object(), pinned_model_key);
      const auto prof = coord_.model_profile(target);
      auto* b = coord_.find_backend(target);
      int passes = prof ? prof->loop_passes : 0;
      std::vector<int> supported;
      if (b) {
        if (auto* le = b->loop_ext()) {
          supported = le->supported_loop_passes();
          if (le->loop_passes() > 0) passes = le->loop_passes();
        }
      }
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"loop_passes", passes},
                            {"supported_loop_passes", supported},
                            {"loaded", b != nullptr && b->is_loaded()}})
                          .dump(-1, ' ', false, json::error_handler_t::replace),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }
  });

  svr.Post("/v1/loop", [this, pinned_model_key](const httplib::Request& req,
                                                httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      const int passes = std::clamp(body.value("loop_passes", body.value("passes", 0)), 1, 16);
      coord_.update_model_profile(
          target, [&](ProfileConfig& p) { p.loop_passes = passes; }, true, false);
      const bool applied_live = coord_.apply_loop_passes(target, passes);
      push_log("Set loop_passes=" + std::to_string(passes) + " on " + target +
               (applied_live ? " (live)" : " (saved)"));
      res.set_content(json({{"ok", true},
                            {"model", target},
                            {"loop_passes", passes},
                            {"applied_live", applied_live}})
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

  svr.Post("/v1/autobrane/decode_peak", [this, pinned_model_key](const httplib::Request& req,
                                                                 httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      SelfIEReq sr;
      sr.inject_layer = body.value("inject_block", body.value("inject_layer", -1));
      sr.max_tokens = std::clamp(body.value("max_tokens", 8), 2, 24);
      sr.wait_lock = body.value("wait", false);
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
          {"member_variance_captured", b.member_variance_captured},
          {"member_effective_rank", b.member_effective_rank},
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
      const auto sum = concepts_.summary(target);
      const auto atoms = concepts_.list_atoms(target, std::nullopt, false);
      json out = ConceptLibraryService::summary_to_json(sum);
      out["ok"] = true;
      out["counts"] = {
          {"verified", sum.verified_count},
          {"xeno", sum.xeno_count},
          {"candidate", sum.candidate_count},
          {"machinery", sum.machinery_count},
      };
      json arr = json::array();
      for (const auto& a : atoms) arr.push_back(ConceptLibraryService::atom_to_json(a, false));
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
