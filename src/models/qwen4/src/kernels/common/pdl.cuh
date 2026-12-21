#pragma once

#include "core/pdl.cuh"

namespace qwunner::kernels {

template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t pdl_launch(void (*kernel)(KernelArgs...), dim3 grid, dim3 block,
                                            std::size_t smem, cudaStream_t stream,
                                            CallArgs&&... args) {
  return pdl::launch_dependent({grid, block, smem, stream}, kernel, std::forward<CallArgs>(args)...);
}

__device__ __forceinline__ void pdl_trigger() { pdl::trigger_dependents(); }
__device__ __forceinline__ void pdl_wait() { pdl::wait_for_dependencies(); }

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* p) {
  return p;
}

}  // namespace qwunner::kernels
