#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "serve/server.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <optional>
#include <thread>

namespace {
volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int) {
  g_stop_requested = 1;
}
}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path cfg_path;
  int port_override = -1;
  bool disable_hermes = false;
  std::optional<bool> start_unloaded_override;
  std::optional<bool> auto_load_override;
  std::optional<bool> auto_think_override;
  std::string startup_model_override;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) cfg_path = argv[++i];
    else if (arg == "--port" && i + 1 < argc) port_override = std::stoi(argv[++i]);
    else if (arg == "--start-unloaded") {
      start_unloaded_override = true;
      startup_model_override.clear();
    } else if (arg == "--load" && i + 1 < argc) {
      start_unloaded_override = false;
      startup_model_override = argv[++i];
    } else if (arg == "--auto-load") auto_load_override = true;
    else if (arg == "--no-auto-load") auto_load_override = false;
    else if (arg == "--auto-think") auto_think_override = true;
    else if (arg == "--no-auto-think") auto_think_override = false;
    else if (arg == "--no-hermes") disable_hermes = true;
    else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: autobrane-serve [--config path.yaml] [--port 8010] "
                   "[--start-unloaded | --load <model>] [--auto-load | --no-auto-load] "
                   "[--auto-think | --no-auto-think] [--no-hermes]\n";
      return 0;
    }
  }

  try {
    auto cfg = autobrane::load_or_create_config(cfg_path);
    if (port_override > 0) cfg.port = port_override;
    if (disable_hermes) cfg.hermes.enabled = false;
    if (start_unloaded_override.has_value()) cfg.start_unloaded = *start_unloaded_override;
    if (!startup_model_override.empty()) cfg.startup_model = startup_model_override;
    if (auto_load_override.has_value()) cfg.auto_load = *auto_load_override;
    if (auto_think_override.has_value()) cfg.auto_think = *auto_think_override;

    const auto hw = autobrane::probe_hardware();
    spdlog::info(
        "[autobrane-serve] Discovered {} CUDA GPU(s), primary={}, sidecar={}, host RAM={} GiB "
        "(start_unloaded={}, auto_load={}, auto_think={})",
        hw.gpus.size(), hw.primary_device, hw.sidecar_device,
        hw.host_ram_total_bytes / (1024ULL * 1024ULL * 1024ULL),
        cfg.start_unloaded, cfg.auto_load, cfg.auto_think);

    autobrane::register_builtin_backends();
    autobrane::AutobraneServer server(cfg, hw);
    for (const auto& mc : cfg.models) {
      if (autobrane::BackendRegistry::instance().has_family(mc.family)) {
        server.coordinator().register_backend(
            mc.id, autobrane::BackendRegistry::instance().create(mc));
      }
    }

    g_stop_requested = 0;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    server.start();
    while (!g_stop_requested) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    spdlog::info("[autobrane-serve] Signal received; stopping listeners cleanly...");
    server.stop();
    return 0;
  } catch (const std::exception& ex) {
    spdlog::error("[autobrane-serve] Fatal: {}", ex.what());
    return 1;
  }
}
