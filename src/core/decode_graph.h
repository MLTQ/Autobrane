#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <unordered_map>

namespace autobrane {

// Context-bucketed CUDA Graph cache shared across model runtimes.
class DecodeGraphCache {
 public:
  DecodeGraphCache() = default;
  ~DecodeGraphCache();
  DecodeGraphCache(const DecodeGraphCache&) = delete;
  DecodeGraphCache& operator=(const DecodeGraphCache&) = delete;

  void clear() noexcept;
  bool launch_or_capture(uint64_t key, cudaStream_t stream,
                         const std::function<void(cudaStream_t)>& record_fn);

 private:
  std::unordered_map<uint64_t, cudaGraphExec_t> execs_;
};

}  // namespace autobrane
