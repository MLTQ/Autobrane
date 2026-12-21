#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace lechaton {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    std::ostringstream oss;
    oss << "CUDA error at " << file << ":" << line << " in `" << expr << "`: "
        << cudaGetErrorString(err) << " (" << static_cast<int>(err) << ")";
    throw std::runtime_error(oss.str());
  }
}

inline void cublas_check(cublasStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::ostringstream oss;
    oss << "cuBLAS error at " << file << ":" << line << " in `" << expr << "`: status="
        << static_cast<int>(st);
    throw std::runtime_error(oss.str());
  }
}

}  // namespace lechaton

#define LECHATON_CUDA_CHECK(expr) ::lechaton::cuda_check((expr), #expr, __FILE__, __LINE__)
#define LECHATON_CUBLAS_CHECK(expr) ::lechaton::cublas_check((expr), #expr, __FILE__, __LINE__)
