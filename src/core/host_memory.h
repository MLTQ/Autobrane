#pragma once

#include <cstddef>
#include <cstdint>

namespace autobrane {

// 4 KiB-aligned pinned host allocation (compatible with O_DIRECT NVMe reads and async PCIe DMA).
class PinnedHostBuffer {
 public:
  PinnedHostBuffer() = default;
  ~PinnedHostBuffer();
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

  void allocate(std::size_t bytes, bool mapped = false);
  void release() noexcept;

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] const void* data() const noexcept { return ptr_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void* ptr_ = nullptr;
  std::size_t size_ = 0;
  bool registered_ = false;
};

}  // namespace autobrane
