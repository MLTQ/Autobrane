#include "autobrane/hardware.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <thread>

namespace autobrane {

namespace {

void read_host_ram(std::size_t& total_bytes, std::size_t& avail_bytes) {
  total_bytes = 0;
  avail_bytes = 0;
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream iss(line);
    std::string key;
    std::size_t kb = 0;
    iss >> key >> kb;
    if (key == "MemTotal:") total_bytes = kb * 1024ULL;
    else if (key == "MemAvailable:") avail_bytes = kb * 1024ULL;
  }
}

}  // namespace

HardwareInventory probe_hardware(int preferred_primary, int preferred_sidecar) {
  // Ensure deterministic PCI bus ordering across all backends and config files.
  setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);

  HardwareInventory inv;
  read_host_ram(inv.host_ram_total_bytes, inv.host_ram_avail_bytes);
  inv.cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return inv;
  }

  inv.gpus.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;

    GpuDeviceInfo g;
    g.device_id = i;
    g.name = prop.name;
    g.major = prop.major;
    g.minor = prop.minor;
    g.total_vram_bytes = prop.totalGlobalMem;
    g.multiprocessor_count = prop.multiProcessorCount;

    char bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), i) == cudaSuccess) {
      g.pci_bus_id = bus_id;
    }

    int prev = -1;
    cudaGetDevice(&prev);
    if (cudaSetDevice(i) == cudaSuccess) {
      std::size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
        g.free_vram_bytes = free_b;
        g.total_vram_bytes = tot_b;
      }
    }
    if (prev >= 0) cudaSetDevice(prev);

    inv.gpus.push_back(std::move(g));
  }

  auto valid_dev = [&](int id) -> bool {
    return std::any_of(inv.gpus.begin(), inv.gpus.end(),
                       [id](const GpuDeviceInfo& g) { return g.device_id == id; });
  };

  // Primary GPU selection: prefer caller override if valid, otherwise highest VRAM then highest compute cap.
  if (preferred_primary >= 0 && valid_dev(preferred_primary)) {
    inv.primary_device = preferred_primary;
  } else if (!inv.gpus.empty()) {
    auto best = std::max_element(inv.gpus.begin(), inv.gpus.end(),
                                 [](const GpuDeviceInfo& a, const GpuDeviceInfo& b) {
                                   if (a.total_vram_bytes != b.total_vram_bytes)
                                     return a.total_vram_bytes < b.total_vram_bytes;
                                   return a.compute_cap() < b.compute_cap();
                                 });
    inv.primary_device = best->device_id;
  }

  // Optional Sidecar GPU selection: any distinct GPU >= sm_75 (disabled cleanly on single-GPU machines).
  if (preferred_sidecar >= 0 && preferred_sidecar != inv.primary_device && valid_dev(preferred_sidecar)) {
    inv.sidecar_device = preferred_sidecar;
  } else {
    const GpuDeviceInfo* best_sc = nullptr;
    for (const auto& g : inv.gpus) {
      if (g.device_id == inv.primary_device) continue;
      if (g.compute_cap() < 75) continue;
      if (!best_sc || g.total_vram_bytes > best_sc->total_vram_bytes) {
        best_sc = &g;
      }
    }
    if (best_sc) inv.sidecar_device = best_sc->device_id;
  }

  // Query P2P capability relative to primary GPU.
  if (inv.primary_device >= 0) {
    for (auto& g : inv.gpus) {
      if (g.device_id == inv.primary_device) {
        g.can_p2p_with_primary = true;
      } else {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, inv.primary_device, g.device_id) == cudaSuccess) {
          g.can_p2p_with_primary = (can != 0);
        }
      }
    }
  }

  return inv;
}

void refresh_vram_free(HardwareInventory& inv) {
  read_host_ram(inv.host_ram_total_bytes, inv.host_ram_avail_bytes);
  int prev = -1;
  cudaGetDevice(&prev);
  for (auto& g : inv.gpus) {
    if (cudaSetDevice(g.device_id) == cudaSuccess) {
      std::size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
        g.free_vram_bytes = free_b;
        g.total_vram_bytes = tot_b;
      }
    }
  }
  if (prev >= 0) cudaSetDevice(prev);
}

}  // namespace autobrane
