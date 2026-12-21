#pragma once

#include "autobrane/config.h"
#include "serve/vram_coordinator.h"

#include <atomic>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>

namespace autobrane {

// Native C++20 replacement for vram-swap-proxy's HermesSwitchWatcher:
// Polls ~/.hermes/config.yaml and ~/.hermes/state.db (read-only SQLite) to trigger immediate
// VRAM swaps on local /model switches and immediate unload-all on cloud switches.
class HermesSwitchWatcher {
 public:
  HermesSwitchWatcher(HermesWatchConfig cfg, VRAMCoordinator& coord);
  ~HermesSwitchWatcher();
  HermesSwitchWatcher(const HermesSwitchWatcher&) = delete;
  HermesSwitchWatcher& operator=(const HermesSwitchWatcher&) = delete;

  void start();
  void stop();

  // Single synchronous poll step (exposed for deterministic unit tests).
  // Returns {target_backend_or_nullopt_for_cloud, reason} if a switch was detected.
  struct SwitchEvent {
    std::optional<std::string> target;
    std::string reason;
  };
  std::optional<SwitchEvent> poll_once();

 private:
  using RouteTuple = std::tuple<std::string, std::string, std::string>;  // (model, provider, base_url)
  struct FileStat {
    int64_t mtime_ns = 0;
    uint64_t size = 0;
    bool operator==(const FileStat&) const = default;
  };

  static FileStat stat_file(const std::filesystem::path& p);
  std::optional<RouteTuple> read_config_route() const;
  void read_db_snapshot(std::map<std::string, std::optional<RouteTuple>>& routing_overrides,
                        std::map<std::string, std::optional<RouteTuple>>& session_routes) const;
  void run_loop();

  HermesWatchConfig cfg_;
  VRAMCoordinator& coord_;
  std::set<std::string> ignored_sources_;

  std::filesystem::path config_path_;
  std::filesystem::path db_path_;
  std::filesystem::path wal_path_;

  FileStat last_cfg_stat_{};
  FileStat last_db_stat_{};
  FileStat last_wal_stat_{};
  bool baseline_ready_ = false;
  std::optional<RouteTuple> last_cfg_route_;
  std::map<std::string, std::optional<RouteTuple>> last_routing_;
  std::map<std::string, std::optional<RouteTuple>> last_sessions_;

  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace autobrane
