#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "serve/server.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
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

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) cfg_path = argv[++i];
    else if (arg == "--port" && i + 1 < argc) port_override = std::stoi(argv[++i]);
    else if (arg == "--no-hermes") disable_hermes = true;
    else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: autobrane-serve [--config path.yaml] [--port 8010] [--no-hermes]\n";
      return 0;
    }
  }

  try {
    auto cfg = autobrane::load_or_create_config(cfg_path);
    if (port_override > 0) cfg.port = port_override;
    if (disable_hermes) cfg.hermes.enabled = false;

    const auto hw = autobrane::probe_hardware();
    spdlog::info("[autobrane-serve] Discovered {} CUDA GPU(s), primary={}, sidecar={}, host RAM={} GiB",
                 hw.gpus.size(), hw.primary_device, hw.sidecar_device,
                 hw.host_ram_total_bytes / (1024ULL * 1024ULL * 1024ULL));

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
