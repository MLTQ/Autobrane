#include "core/host_memory.h"
#include "core/cuda_check.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <stdexcept>

namespace autobrane {

PinnedHostBuffer::~PinnedHostBuffer() { release(); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_), registered_(other.registered_) {
  other.ptr_ = nullptr;
  other.size_ = 0;
  other.registered_ = false;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
  if (this != &other) {
    release();
    ptr_ = other.ptr_;
    size_ = other.size_;
    registered_ = other.registered_;
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.registered_ = false;
  }
  return *this;
}

void PinnedHostBuffer::allocate(std::size_t bytes, bool mapped) {
  release();
  if (bytes == 0) return;
  const std::size_t aligned = (bytes + 4095ULL) & ~4095ULL;
  void* p = nullptr;
  if (posix_memalign(&p, 4096, aligned) != 0 || !p) {
    throw std::runtime_error("posix_memalign failed for PinnedHostBuffer");
  }
  const unsigned int flags = mapped ? cudaHostRegisterMapped : cudaHostRegisterDefault;
  const cudaError_t err = cudaHostRegister(p, aligned, flags);
  if (err != cudaSuccess) {
    // Graceful fallback to pageable 4K-aligned host RAM if system RLIMIT_MEMLOCK is tight.
    registered_ = false;
  } else {
    registered_ = true;
  }
  ptr_ = p;
  size_ = aligned;
}

void PinnedHostBuffer::release() noexcept {
  if (ptr_) {
    if (registered_) cudaHostUnregister(ptr_);
    std::free(ptr_);
  }
  ptr_ = nullptr;
  size_ = 0;
  registered_ = false;
}

}  // namespace autobrane
