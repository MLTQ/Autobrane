#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace autobrane {

struct GpuDeviceInfo {
  int device_id = -1;
  std::string name;         // Discovered dynamically from cudaGetDeviceProperties
  std::string pci_bus_id;   // e.g. "0000:08:00.0"
  int major = 0;
  int minor = 0;
  std::size_t total_vram_bytes = 0;
  std::size_t free_vram_bytes = 0;
  int multiprocessor_count = 0;
  bool can_p2p_with_primary = false;

  [[nodiscard]] int compute_cap() const noexcept { return major * 10 + minor; }
};

struct HardwareInventory {
  std::vector<GpuDeviceInfo> gpus;
  int primary_device = -1;       // Auto-selected highest-compute / highest-VRAM GPU (>= sm_89 preferred)
  int sidecar_device = -1;       // Optional secondary GPU (>= sm_75); -1 when single-GPU
  std::size_t host_ram_total_bytes = 0;
  std::size_t host_ram_avail_bytes = 0;
  int cpu_threads = 1;

  [[nodiscard]] bool has_primary_gpu() const noexcept { return primary_device >= 0; }
  [[nodiscard]] bool has_sidecar_gpu() const noexcept { return sidecar_device >= 0; }

  [[nodiscard]] const GpuDeviceInfo* primary() const noexcept {
    for (const auto& g : gpus) {
      if (g.device_id == primary_device) return &g;
    }
    return nullptr;
  }

  [[nodiscard]] const GpuDeviceInfo* sidecar() const noexcept {
    for (const auto& g : gpus) {
      if (g.device_id == sidecar_device) return &g;
    }
    return nullptr;
  }

  // Computes safe usable primary VRAM after reserving a display/compositor guard.
  [[nodiscard]] std::size_t usable_primary_vram(
      std::size_t display_guard_bytes = 1536ULL * 1024 * 1024) const noexcept {
    const auto* g = primary();
    if (!g) return 0;
    const std::size_t basis = g->free_vram_bytes > 0 ? g->free_vram_bytes : g->total_vram_bytes;
    return basis > display_guard_bytes ? (basis - display_guard_bytes) : 0;
  }

  // Computes safe usable L2 host RAM after reserving an OS guard.
  [[nodiscard]] std::size_t usable_host_ram(
      std::size_t os_guard_bytes = 10ULL * 1024 * 1024 * 1024) const noexcept {
    return host_ram_total_bytes > os_guard_bytes ? (host_ram_total_bytes - os_guard_bytes) : 0;
  }
};

// Enforces CUDA_DEVICE_ORDER=PCI_BUS_ID and probes all CUDA GPUs + host memory dynamically.
// Passing preferred_primary >= 0 or preferred_sidecar >= 0 overrides auto-selection if valid.
HardwareInventory probe_hardware(int preferred_primary = -1, int preferred_sidecar = -1);

// Refreshes live free VRAM counts on all discovered GPUs (fast cudaMemGetInfo query).
void refresh_vram_free(HardwareInventory& inv);

}  // namespace autobrane
