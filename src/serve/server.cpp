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
      {"last_error", t.last_error},
  };
}

json lock_to_json(const SculptLockSpec& sp) {
  return {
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
      setup_(hw_),
      start_unloaded_(cfg_.start_unloaded),
      auto_load_(cfg_.auto_load) {
  auto_think_cfg_.enabled = cfg_.auto_think;
  coord_.set_tap_streamer(&tap_streamer_);
}

AutobraneServer::~AutobraneServer() { stop(); }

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
                    "/v1/models", "/v1/load", "/v1/unload", "/unload-all", "/swap/<model>",
                    "/v1/server/config", "/v1/live/snapshot", "/v1/lens/logit",
                    "/v1/lens/jacobian", "/v1/autobrane/*", "/v1/xenobrane/*"})},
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
      res.set_content(j.dump(), "application/json");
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
    res.set_content(j.dump(), "application/json");
  };
  svr.Get("/health", health_handler);
  svr.Get("/v1/health", health_handler);

  svr.Get("/v1/hardware", [this](const httplib::Request&, httplib::Response& res) {
    auto hw = coord_.hardware();
    refresh_vram_free(hw);
    res.set_content(hw_to_json(hw).dump(), "application/json");
  });

  svr.Get("/status", [this](const httplib::Request&, httplib::Response& res) {
    const auto st = coord_.status();
    json backends = json::object();
    for (const auto& mc : cfg_.models) {
      const auto* b = coord_.find_backend(mc.id);
      const auto mi = b ? b->info() : ModelInfo{};
      const auto tit = st.model_telemetry.find(mc.id);
      const TelemetrySnapshot ts = tit != st.model_telemetry.end() ? tit->second : TelemetrySnapshot{};
      const bool files_present = !mc.model_dir.empty() && std::filesystem::exists(mc.model_dir);
      const bool pack_present =
          !mc.expert_pack_path.empty() && std::filesystem::exists(mc.expert_pack_path);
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
          {"legacy_port", mc.legacy_port},
          {"files_present", files_present},
          {"expert_pack_present", pack_present},
          {"compiled", b != nullptr},
          {"num_layers", mi.num_layers},
          {"hidden_dim", mi.hidden_dim},
          {"vocab_size", mi.vocab_size},
          {"caps", mi.caps},
          {"tap_blocks", mi.default_tap_layers},
          {"tap_labels", mi.tap_labels},
          {"armed_sculpt_locks", coord_.armed_sculpt_locks(mc.id).size()},
          {"telemetry", telemetry_to_json(ts)},
      };
    }
    json out = {
        {"status", "ok"},
        {"engine", "autobrane"},
        {"active_model", st.active_model},
        {"swapping", st.swapping},
        {"active_operation", st.active_operation},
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
    res.set_content(out.dump(), "application/json");
  });

  svr.Get("/v1/models", [this, pinned_model_key](const httplib::Request&, httplib::Response& res) {
    json data = json::array();
    for (const auto& mc : cfg_.models) {
      if (!pinned_model_key.empty() && mc.id != pinned_model_key) continue;
      data.push_back({
          {"id", mc.model_id},
          {"object", "model"},
          {"owned_by", "autobrane"},
          {"autobrane_key", mc.id},
          {"display_name", mc.display_name},
          {"max_model_len", mc.max_ctx},
      });
    }
    res.set_content(json({{"object", "list"}, {"data", std::move(data)}}).dump(),
                    "application/json");
  });

  svr.Get("/v1/logs", [this](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(log_mu_);
    json arr = json::array();
    for (const auto& l : log_ring_) arr.push_back(l);
    res.set_content(json({{"logs", std::move(arr)}}).dump(), "application/json");
  });

  // ── Server API Configuration & Continuous Decision-Mode Auto-Think (/v1/server/config, /v1/auto_think) ──
  svr.Get("/v1/server/config", [this](const httplib::Request&, httplib::Response& res) {
    json out = server_config_json();
    out["ok"] = true;
    res.set_content(out.dump(), "application/json");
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
      res.set_content(out.dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(),
                      "application/json");
    }
  });

  svr.Get("/v1/auto_think", [this](const httplib::Request&, httplib::Response& res) {
    json out = decision_api::auto_think_config_to_json(auto_think_config_snapshot());
    out["ok"] = true;
    res.set_content(out.dump(), "application/json");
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
      res.set_content(out.dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(),
                      "application/json");
    }
  });

  // ── VRAM Swap / Load / Unload Lifecycle ──────────────────────────────────────────────────────
  svr.Post(R"(/swap/([A-Za-z0-9_.-]+))",
           [this](const httplib::Request& req, httplib::Response& res) {
             try {
               const std::string target = req.matches[1];
               coord_.ensure_loaded(target, "api:/swap");
               push_log("Swapped active model -> " + target);
               res.set_content(json({{"ok", true}, {"active_model", coord_.active_model_id()}}).dump(),
                               "application/json");
             } catch (const std::exception& ex) {
               res.status = 400;
               res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
             }
           });

  auto unload_handler = [this](const httplib::Request&, httplib::Response& res) {
    coord_.unload_all("api:/unload");
    push_log("Unloaded all models (0 B GPU VRAM)");
    res.set_content(json({{"ok", true}, {"active_model", ""}}).dump(), "application/json");
  };
  svr.Post("/unload-all", unload_handler);
  svr.Post("/v1/unload", unload_handler);

  svr.Post("/v1/load", [this, pinned_model_key](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = req.body.empty() ? json::object() : json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      coord_.ensure_loaded(target, "api:/v1/load");
      push_log("Loaded model " + target);
      res.set_content(json({{"ok", true}, {"active_model", coord_.active_model_id()}}).dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
        dbreq.messages_json = body["messages"].dump();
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
                .dump(),
            "application/json");
        return;
      }

      const bool stream = body.value("stream", false);

      Prompt prompt;
      prompt.raw_text = build_prompt_text_from_messages(body);
      if (body.contains("messages")) prompt.messages_json = body["messages"].dump();
      if (body.contains("tools")) prompt.tools_json = body["tools"].dump();
      if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        prompt.enable_thinking = body["enable_thinking"].get<bool>();
      }
      if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        const std::string re = body["reasoning_effort"].get<std::string>();
        if (decision_api::to_lower_ascii(re) != "auto") prompt.reasoning_effort = re;
      }

      GenerateParams gp;
      gp.max_new_tokens = body.value("max_tokens", body.value("max_completion_tokens", 1024));
      gp.sampling.temperature = body.value("temperature", 0.7f);
      gp.sampling.top_p = body.value("top_p", 0.95f);
      gp.sampling.top_k = body.value("top_k", 64);
      if (body.contains("seed") && body["seed"].is_number_integer()) {
        gp.sampling.seed = body["seed"].get<uint64_t>();
      }

      const auto* prof = cfg_.find_model(target);
      const std::string model_id_str = prof ? prof->model_id : target;
      const int run_id =
          live_hub_.begin_run("/v1/chat/completions", model_id_str, prompt.raw_text, 0, target);

      if (!stream) {
        std::optional<decision_api::AutoThinkDecision> at_dec;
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
        live_hub_.finish_run(run_id, stats.decode_tps());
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
        res.set_content(resp.dump(), "application/json");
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
                        const std::string line = "data: " + at_chunk.dump() + "\n\n";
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
                            const std::string line = "data: " + chunk.dump() + "\n\n";
                            return sink.write(line.data(), line.size()) && !cancel.load();
                          },
                          cancel);
                    });
                if (unload_after) coord_.unload_all("post-request");
                live_hub_.finish_run(run_id, stats.decode_tps());
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
              } catch (const std::exception& ex) {
                if (unload_after) coord_.unload_all("post-request-error");
                const std::string err =
                    "data: " + json({{"error", ex.what()}}).dump() + "\n\n";
                sink.write(err.data(), err.size());
              }
              sink.done();
              return true;
            });
      }
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(), "application/json");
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
                .dump(),
            "application/json");
        return;
      }

      Prompt prompt;
      prompt.raw_text = build_prompt_text_from_messages(body);
      if (body.contains("messages")) prompt.messages_json = body["messages"].dump();
      GenerateParams gp;
      gp.max_new_tokens = body.value("max_tokens", 1024);
      gp.sampling.temperature = body.value("temperature", 0.7f);

      const auto* prof = cfg_.find_model(target);
      const std::string model_id_str = prof ? prof->model_id : target;
      const int run_id =
          live_hub_.begin_run("/v1/messages", model_id_str, prompt.raw_text, 0, target);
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
      res.set_content(out.dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(), "application/json");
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
                .dump(),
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
            if (dreq.has_messages) dbreq.messages_json = dreq.messages.dump();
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
          res.set_content(json({{"ok", false}, {"error", {{"message", "decision scoring cancelled"}}}}).dump(),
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
                          .dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", {{"message", ex.what()}}}}).dump(),
                      "application/json");
    }
  });

  svr.Get("/v1/live/snapshot", [this](const httplib::Request&, httplib::Response& res) {
    res.set_content(live_hub_.snapshot_json().dump(), "application/json");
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
                          .dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
                          .dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
      res.set_content(json({{"ok", true}, {"model", target}, {"count", arr.size()}, {"locks", std::move(arr)}}).dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  svr.Post("/v1/autobrane/sculpt_locks", [this, pinned_model_key](const httplib::Request& req,
                                                                  httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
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
          }
          locks.push_back(std::move(sp));
        }
      }
      coord_.set_armed_sculpt_locks(target, locks, true);
      json arr = json::array();
      for (const auto& sp : locks) arr.push_back(lock_to_json(sp));
      res.set_content(json({{"ok", true}, {"model", target}, {"count", arr.size()}, {"locks", std::move(arr)}}).dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
                          .dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  svr.Post("/v1/autobrane/decode_peak", [this, pinned_model_key](const httplib::Request& req,
                                                                 httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      SelfIEReq sr;
      sr.inject_layer = body.value("inject_block", body.value("inject_layer", -1));
      sr.max_tokens = body.value("max_tokens", 8);
      sr.wait_lock = body.value("wait", false);
      if (body.contains("residual_b64") && body["residual_b64"].is_string()) {
        const auto bytes = b64_decode(body["residual_b64"].get<std::string>());
        sr.residual.resize(bytes.size() / sizeof(float));
        if (!sr.residual.empty()) std::memcpy(sr.residual.data(), bytes.data(), sr.residual.size() * 4);
      } else if (body.contains("residual") && body["residual"].is_array()) {
        sr.residual = body["residual"].get<std::vector<float>>();
      }
      auto out = coord_.with_model(target, "selfie_decode_peak",
                                   [&](ModelBackend& b, std::atomic<bool>&) {
                                     return b.decode_peak(sr);
                                   });
      res.set_content(json({{"ok", true},
                            {"text", out.verbalization},
                            {"token_ids", out.token_ids},
                            {"latency_ms", out.latency_ms}})
                          .dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  svr.Post("/v1/steering", [this, pinned_model_key](const httplib::Request& req,
                                                    httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      const std::string target = resolve_target_model(req, body, pinned_model_key);
      std::vector<SteeringSpec> specs;
      if (body.contains("vectors") && body["vectors"].is_array()) {
        for (const auto& v : body["vectors"]) {
          SteeringSpec s;
          s.slug = v.value("slug", "vec");
          s.label = v.value("label", s.slug);
          s.strength = v.value("strength", 0.0f);
          s.layer_start = v.value("layer_start", 0);
          s.layer_end = v.value("layer_end", -1);
          s.rms_distributed = v.value("rms_distributed", true);
          s.directional_ablate = v.value("directional_ablate", false);
          if (v.contains("direction") && v["direction"].is_array()) {
            s.direction = v["direction"].get<std::vector<float>>();
          }
          specs.push_back(std::move(s));
        }
      }
      coord_.with_model(target, "set_steering", [&](ModelBackend& b, std::atomic<bool>&) {
        b.set_steering(specs);
        return 0;
      });
      res.set_content(json({{"ok", true}, {"count", specs.size()}}).dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
      coord_.with_model(target, "set_lexotomy", [&](ModelBackend& b, std::atomic<bool>&) {
        b.set_lexotomy(ls);
        return 0;
      });
      res.set_content(json({{"ok", true}, {"count", ls.token_ids.size()}}).dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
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
      });
    }
    res.set_content(json({{"ok", true}, {"bundles", std::move(arr)}}).dump(), "application/json");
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
      br.k_dim = body.value("k_dim", 64);
      br.max_concepts = body.value("max_concepts", 0);
      br.procrustes_iters = body.value("procrustes_iters", 10);
      br.reuse_cached_npz = body.value("reuse_cached_npz", true);
      br.also_export_v1_packs = body.value("also_export_v1_packs", true);
      const std::string jid = xeno_.start_build(br);
      push_log("Started native Xenobrane build job " + jid + " (" + br.bundle_name + ")");
      res.set_content(json({{"ok", true}, {"job_id", jid}}).dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
    res.set_content(json({{"ok", true}, {"jobs", std::move(arr)}}).dump(), "application/json");
  });

  svr.Post("/v1/xenobrane/query_flight", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      MultiModelFlightReq fr;
      fr.bundle_id = body.at("bundle_id").get<std::string>();
      fr.prompt = body.at("prompt").get<std::string>();
      fr.model_ids = body.at("model_ids").get<std::vector<std::string>>();
      fr.use_cache = body.value("use_cache", true);
      const auto out = xeno_.run_query_flight(fr);
      json traces = json::array();
      for (const auto& tr : out.traces) {
        traces.push_back({
            {"model_id", tr.model_id},
            {"display_name", tr.display_name},
            {"theme_hex", tr.theme_hex},
            {"num_tokens", tr.num_tokens},
            {"num_taps", tr.num_taps},
            {"tap_labels", tr.tap_labels},
            {"token_texts", tr.token_texts},
            {"z_proj_b64", b64_encode(reinterpret_cast<const uint8_t*>(tr.z_proj.data()),
                                      tr.z_proj.size() * sizeof(float))},
        });
      }
      res.set_content(json({{"ok", true},
                            {"bundle_id", out.bundle_id},
                            {"prompt", out.prompt},
                            {"k_dim", out.k_dim},
                            {"traces", std::move(traces)}})
                          .dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
      res.set_content(json({{"ok", out.ok}, {"error", out.error}, {"targets", std::move(targets)}}).dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  // ── Braid Multi-Self Extension Routes (/v1/braid/*) ──────────────────────────────────────────
  auto braid_post = [this](const char* op, const httplib::Request& req, httplib::Response& res) {
    try {
      const std::string out = coord_.with_model(
          "braid", std::string("braid:") + op, [&](ModelBackend& b, std::atomic<bool>&) -> std::string {
            auto* ext = b.braid_ext();
            if (!ext) throw std::runtime_error("Braid extension not available on backend");
            if (std::strcmp(op, "state") == 0) return ext->state_json();
            if (std::strcmp(op, "control") == 0) return ext->set_control_json(req.body);
            if (std::strcmp(op, "weave") == 0) return ext->run_weave_json(req.body);
            if (std::strcmp(op, "selves") == 0) return ext->run_selves_json(req.body);
            if (std::strcmp(op, "lesion") == 0) return ext->run_lesion_json(req.body);
            if (std::strcmp(op, "checkpoints") == 0) return ext->list_checkpoints_json();
            if (std::strcmp(op, "switch") == 0) {
              const auto j = json::parse(req.body);
              return ext->switch_checkpoint_json(j.value("revision", ""));
            }
            return "{}";
          });
      res.set_content(out, "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  };
  svr.Get("/v1/braid/state", [braid_post](const auto& req, auto& res) { braid_post("state", req, res); });
  svr.Get("/v1/braid/checkpoints", [braid_post](const auto& req, auto& res) { braid_post("checkpoints", req, res); });
  svr.Post("/v1/braid/control", [braid_post](const auto& req, auto& res) { braid_post("control", req, res); });
  svr.Post("/v1/braid/weave", [braid_post](const auto& req, auto& res) { braid_post("weave", req, res); });
  svr.Post("/v1/braid/selves", [braid_post](const auto& req, auto& res) { braid_post("selves", req, res); });
  svr.Post("/v1/braid/lesion", [braid_post](const auto& req, auto& res) { braid_post("lesion", req, res); });
  svr.Post("/v1/braid/switch", [braid_post](const auto& req, auto& res) { braid_post("switch", req, res); });

  // ── Native First-Time Setup & GPU NVFP4 Packing (/v1/setup/*) ────────────────────────────────
  svr.Post("/v1/setup/prepare", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      SetupPrepareReq sr;
      sr.model_key = body.value("model_key", "cascade");
      const auto* prof = cfg_.find_model(sr.model_key);
      sr.hf_repo_id = body.value("hf_repo_id", prof ? prof->hf_repo_id : std::string());
      sr.target_dir = body.contains("target_dir") && !body["target_dir"].get<std::string>().empty()
                          ? std::filesystem::path(body["target_dir"].get<std::string>())
                          : (prof ? prof->model_dir : (cfg_.data_dir / "models" / sr.model_key));
      sr.download_from_hf = body.value("download_from_hf", true);
      sr.build_nvfp4_pack = body.value("build_nvfp4_pack", true);
      sr.keep_bf16_shards = body.value("keep_bf16_shards", true);
      sr.hf_token = body.value("hf_token", "");
      const std::string jid = setup_.start_prepare(sr);
      push_log("Started native first-time setup job " + jid + " for " + sr.model_key);
      res.set_content(json({{"ok", true}, {"job_id", jid}}).dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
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
    res.set_content(json({{"ok", true}, {"jobs", std::move(arr)}}).dump(), "application/json");
  });

  svr.Post(R"(/v1/setup/cancel/([A-Za-z0-9_.-]+))",
           [this](const httplib::Request& req, httplib::Response& res) {
             const bool ok = setup_.cancel_job(req.matches[1]);
             res.set_content(json({{"ok", ok}}).dump(), "application/json");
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
  for (auto& l : listeners_) {
    if (l.server) l.server->stop();
  }
  for (auto& l : listeners_) {
    if (l.thread.joinable()) l.thread.join();
  }
  listeners_.clear();
  coord_.stop();
}

void AutobraneServer::wait() {
  for (auto& l : listeners_) {
    if (l.thread.joinable()) l.thread.join();
  }
}

}  // namespace autobrane
