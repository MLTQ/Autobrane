#include "serve/hermes_watcher.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <sqlite3.h>
#include <sys/stat.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <chrono>

namespace autobrane {

namespace {

std::string trim(std::string s) {
  auto ws = [](unsigned char c) { return std::isspace(c) != 0; };
  s.erase(s.begin(), std::find_if_not(s.begin(), s.end(), ws));
  s.erase(std::find_if_not(s.rbegin(), s.rend(), ws).base(), s.end());
  return s;
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string col_text(sqlite3_stmt* st, int col) {
  const auto* p = sqlite3_column_text(st, col);
  return p ? reinterpret_cast<const char*>(p) : std::string();
}

}  // namespace

HermesSwitchWatcher::HermesSwitchWatcher(HermesWatchConfig cfg, VRAMCoordinator& coord)
    : cfg_(std::move(cfg)), coord_(coord) {
  config_path_ = cfg_.home / "config.yaml";
  db_path_ = cfg_.home / "state.db";
  wal_path_ = cfg_.home / "state.db-wal";
  for (const auto& s : cfg_.ignore_session_sources) {
    ignored_sources_.insert(to_lower(trim(s)));
  }
}

HermesSwitchWatcher::~HermesSwitchWatcher() { stop(); }

void HermesSwitchWatcher::start() {
  if (!cfg_.enabled || thread_.joinable()) return;
  stop_.store(false);
  thread_ = std::thread(&HermesSwitchWatcher::run_loop, this);
}

void HermesSwitchWatcher::stop() {
  stop_.store(true);
  if (thread_.joinable()) thread_.join();
}

HermesSwitchWatcher::FileStat HermesSwitchWatcher::stat_file(const std::filesystem::path& p) {
  struct stat st{};
  if (::stat(p.c_str(), &st) != 0) return {};
  return FileStat{
      static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec),
      static_cast<uint64_t>(st.st_size),
  };
}

std::optional<HermesSwitchWatcher::RouteTuple> HermesSwitchWatcher::read_config_route() const {
  if (!std::filesystem::exists(config_path_)) return std::nullopt;
  try {
    YAML::Node root = YAML::LoadFile(config_path_.string());
    if (!root || !root["model"]) return std::nullopt;
    const auto mc = root["model"];
    if (mc.IsScalar()) {
      return RouteTuple{trim(mc.as<std::string>("")), "", ""};
    }
    if (mc.IsMap()) {
      std::string mdl = mc["default"] ? mc["default"].as<std::string>("") : "";
      if (mdl.empty() && mc["model"]) mdl = mc["model"].as<std::string>("");
      std::string prov = mc["provider"] ? mc["provider"].as<std::string>("") : "";
      std::string burl = mc["base_url"] ? mc["base_url"].as<std::string>("") : "";
      return RouteTuple{trim(mdl), trim(prov), trim(burl)};
    }
  } catch (...) {
  }
  return std::nullopt;
}

void HermesSwitchWatcher::read_db_snapshot(
    std::map<std::string, std::optional<RouteTuple>>& routing_overrides,
    std::map<std::string, std::optional<RouteTuple>>& session_routes) const {
  routing_overrides.clear();
  session_routes.clear();
  if (!std::filesystem::exists(db_path_)) return;

  sqlite3* db = nullptr;
  const std::string uri = "file:" + db_path_.string() + "?mode=ro";
  if (sqlite3_open_v2(uri.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr) !=
      SQLITE_OK) {
    if (db) sqlite3_close(db);
    return;
  }
  sqlite3_busy_timeout(db, 500);
  sqlite3_exec(db, "PRAGMA query_only = ON;", nullptr, nullptr, nullptr);

  // 1. gateway_routing table
  {
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, "SELECT session_key, entry_json FROM gateway_routing", -1, &st,
                           nullptr) == SQLITE_OK) {
      while (sqlite3_step(st) == SQLITE_ROW) {
        const std::string skey = col_text(st, 0);
        const std::string raw = col_text(st, 1);
        try {
          const auto j = raw.empty() ? nlohmann::json::object() : nlohmann::json::parse(raw);
          if (j.contains("model_override") && j["model_override"].is_object()) {
            const auto& ov = j["model_override"];
            const std::string mdl = trim(ov.value("model", ""));
            const std::string prov = trim(ov.value("provider", ""));
            const std::string burl = trim(ov.value("base_url", ""));
            if (!mdl.empty() || !prov.empty() || !burl.empty()) {
              routing_overrides[skey] = RouteTuple{mdl, prov, burl};
            } else {
              routing_overrides[skey] = std::nullopt;
            }
          } else {
            routing_overrides[skey] = std::nullopt;
          }
        } catch (...) {
        }
      }
      sqlite3_finalize(st);
    }
  }

  // 2. interactive sessions table
  {
    sqlite3_stmt* st = nullptr;
    const char* sql =
        "SELECT id, source, model, billing_provider, billing_base_url, model_config "
        "FROM sessions ORDER BY COALESCE(last_activity_at, started_at) DESC LIMIT 80";
    if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) == SQLITE_OK) {
      while (sqlite3_step(st) == SQLITE_ROW) {
        const std::string sid = col_text(st, 0);
        const std::string src = to_lower(trim(col_text(st, 1)));
        if (ignored_sources_.count(src) > 0) continue;

        std::string mdl = trim(col_text(st, 2));
        const std::string bprov = trim(col_text(st, 3));
        const std::string burl = trim(col_text(st, 4));
        const std::string mc_raw = col_text(st, 5);

        std::string prov, burl_eff;
        if (!mc_raw.empty()) {
          try {
            const auto mc = nlohmann::json::parse(mc_raw);
            if (mc.is_object()) {
              if (mc.contains("gateway_runtime") && mc["gateway_runtime"].is_object()) {
                const auto& gwr = mc["gateway_runtime"];
                prov = trim(gwr.value("provider", ""));
                burl_eff = trim(gwr.value("base_url", ""));
                if (mdl.empty()) mdl = trim(gwr.value("model", ""));
              }
              if (prov.empty()) prov = trim(mc.value("provider", ""));
              if (burl_eff.empty()) burl_eff = trim(mc.value("base_url", ""));
            }
          } catch (...) {
          }
        }
        if (prov.empty()) prov = bprov;
        if (burl_eff.empty()) burl_eff = burl;
        if (!mdl.empty() || !prov.empty() || !burl_eff.empty()) {
          session_routes[sid] = RouteTuple{mdl, prov, burl_eff};
        } else {
          session_routes[sid] = std::nullopt;
        }
      }
      sqlite3_finalize(st);
    }
  }

  sqlite3_close(db);
}

std::optional<HermesSwitchWatcher::SwitchEvent> HermesSwitchWatcher::poll_once() {
  const auto cfg_st = stat_file(config_path_);
  const auto db_st = stat_file(db_path_);
  const auto wal_st = stat_file(wal_path_);

  const bool cfg_changed = !(cfg_st == last_cfg_stat_);
  const bool db_changed = !(db_st == last_db_stat_) || !(wal_st == last_wal_stat_);

  if (baseline_ready_ && !cfg_changed && !db_changed) return std::nullopt;

  auto new_cfg_route =
      (cfg_changed || !baseline_ready_) ? read_config_route() : last_cfg_route_;
  std::map<std::string, std::optional<RouteTuple>> new_routing, new_sessions;
  if (db_changed || !baseline_ready_) {
    read_db_snapshot(new_routing, new_sessions);
  } else {
    new_routing = last_routing_;
    new_sessions = last_sessions_;
  }

  last_cfg_stat_ = cfg_st;
  last_db_stat_ = db_st;
  last_wal_stat_ = wal_st;

  if (!baseline_ready_) {
    last_cfg_route_ = new_cfg_route;
    last_routing_ = std::move(new_routing);
    last_sessions_ = std::move(new_sessions);
    baseline_ready_ = true;
    return std::nullopt;
  }

  std::optional<RouteTuple> detected;
  std::string reason;

  // Priority 1: gateway_routing override changes
  if (db_changed) {
    for (const auto& [skey, new_ov] : new_routing) {
      auto old_it = last_routing_.find(skey);
      if (old_it == last_routing_.end()) {
        if (new_ov.has_value()) {
          detected = new_ov;
          reason = "hermes gateway_routing new override (" + skey + ")";
          break;
        }
      } else if (new_ov != old_it->second) {
        if (new_ov.has_value()) {
          detected = new_ov;
          reason = "hermes gateway_routing override (" + skey + ")";
        } else {
          detected = new_cfg_route;
          reason = "hermes gateway_routing reset (" + skey + ")";
        }
        break;
      }
    }
  }

  // Priority 2: config.yaml changes
  if (!detected.has_value() && cfg_changed && new_cfg_route.has_value() &&
      new_cfg_route != last_cfg_route_) {
    detected = new_cfg_route;
    reason = "hermes config.yaml model change (" + std::get<0>(*new_cfg_route) + ")";
  }

  // Priority 3: interactive session route changes
  if (!detected.has_value() && db_changed) {
    for (const auto& [sid, new_sr] : new_sessions) {
      auto old_it = last_sessions_.find(sid);
      if (old_it != last_sessions_.end() && new_sr.has_value() && new_sr != old_it->second) {
        const auto old_t = old_it->second.has_value()
                               ? coord_.resolve_backend(std::get<2>(*old_it->second),
                                                        std::get<1>(*old_it->second),
                                                        std::get<0>(*old_it->second))
                               : std::nullopt;
        const auto new_t = coord_.resolve_backend(std::get<2>(*new_sr), std::get<1>(*new_sr),
                                                  std::get<0>(*new_sr));
        if (!old_it->second.has_value()) {
          detected = new_sr;
          reason = "hermes session route initialized (" + sid + ")";
          break;
        } else if (new_t != old_t || std::get<0>(*new_sr) != std::get<0>(*old_it->second)) {
          detected = new_sr;
          reason = "hermes session model switch (" + sid + ")";
          break;
        }
      }
    }
  }

  last_cfg_route_ = new_cfg_route;
  last_routing_ = std::move(new_routing);
  last_sessions_ = std::move(new_sessions);

  if (!detected.has_value()) return std::nullopt;

  auto target = coord_.resolve_backend(std::get<2>(*detected), std::get<1>(*detected),
                                       std::get<0>(*detected));
  spdlog::info("[HermesWatcher] {} -> {}", reason, target.value_or("CLOUD/UNLOAD_ALL"));
  return SwitchEvent{std::move(target), std::move(reason)};
}

void HermesSwitchWatcher::run_loop() {
  const auto sleep_ms =
      std::chrono::milliseconds(static_cast<int>(std::max(0.2, cfg_.poll_interval_seconds) * 1000.0));
  while (!stop_.load()) {
    try {
      if (auto ev = poll_once()) {
        coord_.submit_intent(ev->target, ev->reason);
      }
    } catch (const std::exception& ex) {
      spdlog::debug("[HermesWatcher] poll error: {}", ex.what());
    }
    std::this_thread::sleep_for(sleep_ms);
  }
}

}  // namespace autobrane
