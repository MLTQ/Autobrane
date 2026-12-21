#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace mask {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    std::ostringstream oss;
    oss << "CUDA error at " << file << ":" << line << " (" << expr << "): "
        << cudaGetErrorString(err);
    throw std::runtime_error(oss.str());
  }
}

inline void cublas_check(cublasStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::ostringstream oss;
    oss << "cuBLAS error at " << file << ":" << line << " (" << expr << "): status="
        << static_cast<int>(st);
    throw std::runtime_error(oss.str());
  }
}

}  // namespace mask

#define MASK_CUDA_CHECK(expr) ::mask::cuda_check((expr), #expr, __FILE__, __LINE__)
#define MASK_CUBLAS_CHECK(expr) ::mask::cublas_check((expr), #expr, __FILE__, __LINE__)
