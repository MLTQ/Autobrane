#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

namespace whalord {

// Monotonic process-wide epoch bumped right after `cudaDeviceReset()` (e.g. POST /v1/unload).
// Any `thread_local` GPU scratch pool compares its cached epoch against this counter so worker
// threads NEVER reuse or `cudaFree` dangling pointers from a destroyed CUDA context!
inline std::atomic<std::uint64_t>& cuda_context_epoch_ref() noexcept {
  static std::atomic<std::uint64_t> epoch{1};
  return epoch;
}

inline std::uint64_t cuda_context_epoch() noexcept {
  return cuda_context_epoch_ref().load(std::memory_order_acquire);
}

inline void bump_cuda_context_epoch() noexcept {
  cuda_context_epoch_ref().fetch_add(1, std::memory_order_acq_rel);
}

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    std::ostringstream oss;
    oss << "CUDA error (" << cudaGetErrorName(err) << "): " << cudaGetErrorString(err)
        << " at " << file << ":" << line << " [" << expr << "]";
    throw std::runtime_error(oss.str());
  }
}

#define WHALORD_CUDA_CHECK(expr) ::whalord::cuda_check((expr), #expr, __FILE__, __LINE__)

struct CudaStream {
  cudaStream_t handle = nullptr;
  CudaStream() = default;
  explicit CudaStream(unsigned int flags) { WHALORD_CUDA_CHECK(cudaStreamCreateWithFlags(&handle, flags)); }
  ~CudaStream() {
    if (handle) cudaStreamDestroy(handle);
  }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  CudaStream(CudaStream&& o) noexcept : handle(o.handle) { o.handle = nullptr; }
  CudaStream& operator=(CudaStream&& o) noexcept {
    if (this != &o) {
      if (handle) cudaStreamDestroy(handle);
      handle = o.handle;
      o.handle = nullptr;
    }
    return *this;
  }
  operator cudaStream_t() const noexcept { return handle; }
};

struct CudaEvent {
  cudaEvent_t handle = nullptr;
  CudaEvent() = default;
  explicit CudaEvent(unsigned int flags) { WHALORD_CUDA_CHECK(cudaEventCreateWithFlags(&handle, flags)); }
  ~CudaEvent() {
    if (handle) cudaEventDestroy(handle);
  }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  CudaEvent(CudaEvent&& o) noexcept : handle(o.handle) { o.handle = nullptr; }
  CudaEvent& operator=(CudaEvent&& o) noexcept {
    if (this != &o) {
      if (handle) cudaEventDestroy(handle);
      handle = o.handle;
      o.handle = nullptr;
    }
    return *this;
  }
  operator cudaEvent_t() const noexcept { return handle; }
};

}  // namespace whalord
