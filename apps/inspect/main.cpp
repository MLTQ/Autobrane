#include "autobrane/backend.h"
#include "autobrane/hardware.h"

#include <iostream>

int main(int argc, char** argv) {
  const auto hw = autobrane::probe_hardware();
  std::cout << "=== Autobrane Hardware Inventory ===\n";
  for (const auto& g : hw.gpus) {
    std::cout << "  GPU " << g.device_id << " [" << g.pci_bus_id << "] " << g.name
              << " (sm_" << g.major << g.minor << ", "
              << (g.total_vram_bytes / (1024ULL * 1024ULL)) << " MiB total, "
              << (g.free_vram_bytes / (1024ULL * 1024ULL)) << " MiB free)"
              << (g.device_id == hw.primary_device ? " [PRIMARY]" : "")
              << (g.device_id == hw.sidecar_device ? " [SIDECAR]" : "") << "\n";
  }
  std::cout << "  Host RAM: " << (hw.host_ram_total_bytes / (1024ULL * 1024ULL * 1024ULL))
            << " GiB total, " << hw.cpu_threads << " CPU threads\n";

  if (argc >= 2) {
    const std::filesystem::path dir = argv[1];
    const auto fam = autobrane::detect_checkpoint_family(dir);
    std::cout << "Checkpoint: " << dir << " -> detected family: "
              << (fam.empty() ? "unknown" : fam) << "\n";
  }
  return 0;
}
