#include "core/arena.h"
#include "core/cuda_check.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace autobrane {

DeviceArena::~DeviceArena() { release(); }

void DeviceArena::init(int device_id, std::size_t capacity_bytes) {
  release();
  if (capacity_bytes == 0) return;
  AB_CUDA_CHECK(cudaSetDevice(device_id));
  void* ptr = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&ptr, capacity_bytes));
  device_id_ = device_id;
  base_ = static_cast<uint8_t*>(ptr);
  capacity_ = capacity_bytes;
  offset_ = 0;
}

void DeviceArena::release() noexcept {
  if (base_) {
    int prev = -1;
    cudaGetDevice(&prev);
    if (device_id_ >= 0) cudaSetDevice(device_id_);
    cudaFree(base_);
    if (prev >= 0 && prev != device_id_) cudaSetDevice(prev);
  }
  base_ = nullptr;
  device_id_ = -1;
  capacity_ = 0;
  offset_ = 0;
}

void* DeviceArena::alloc(std::size_t bytes, std::size_t alignment) {
  const std::size_t aligned = (offset_ + alignment - 1) & ~(alignment - 1);
  if (aligned + bytes > capacity_) {
    throw std::runtime_error("DeviceArena out of memory");
  }
  offset_ = aligned + bytes;
  return base_ + aligned;
}

}  // namespace autobrane
