#include "core/decode_graph.h"
#include "core/cuda_check.h"

namespace autobrane {

DecodeGraphCache::~DecodeGraphCache() { clear(); }

void DecodeGraphCache::clear() noexcept {
  for (auto& [_, exec] : execs_) {
    if (exec) cudaGraphExecDestroy(exec);
  }
  execs_.clear();
}

bool DecodeGraphCache::launch_or_capture(uint64_t key, cudaStream_t stream,
                                         const std::function<void(cudaStream_t)>& record_fn) {
  auto it = execs_.find(key);
  if (it != execs_.end()) {
    AB_CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    return true;
  }
  cudaGraph_t graph = nullptr;
  AB_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
  try {
    record_fn(stream);
  } catch (...) {
    cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  AB_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = nullptr;
  AB_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  cudaGraphDestroy(graph);
  execs_.emplace(key, exec);
  AB_CUDA_CHECK(cudaGraphLaunch(exec, stream));
  return false;
}

}  // namespace autobrane
