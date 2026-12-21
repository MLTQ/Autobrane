#pragma once

#include <cstddef>
#include <cstdint>

namespace autobrane {

class DeviceArena {
 public:
  DeviceArena() = default;
  ~DeviceArena();
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  void init(int device_id, std::size_t capacity_bytes);
  void release() noexcept;
  void reset() noexcept { offset_ = 0; }

  void* alloc(std::size_t bytes, std::size_t alignment = 256);

  [[nodiscard]] int device_id() const noexcept { return device_id_; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t used() const noexcept { return offset_; }

 private:
  int device_id_ = -1;
  uint8_t* base_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t offset_ = 0;
};

}  // namespace autobrane
