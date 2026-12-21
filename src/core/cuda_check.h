#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace autobrane {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    std::ostringstream os;
    os << "CUDA error (" << cudaGetErrorName(err) << "): " << cudaGetErrorString(err)
       << " at " << file << ":" << line << " [" << expr << "]";
    throw std::runtime_error(os.str());
  }
}

inline void cublas_check(cublasStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::ostringstream os;
    os << "cuBLAS error (" << static_cast<int>(st) << ") at " << file << ":" << line
       << " [" << expr << "]";
    throw std::runtime_error(os.str());
  }
}

inline void cusolver_check(cusolverStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUSOLVER_STATUS_SUCCESS) {
    std::ostringstream os;
    os << "cuSOLVER error (" << static_cast<int>(st) << ") at " << file << ":" << line
       << " [" << expr << "]";
    throw std::runtime_error(os.str());
  }
}

}  // namespace autobrane

#define AB_CUDA_CHECK(expr) ::autobrane::cuda_check((expr), #expr, __FILE__, __LINE__)
#define AB_CUBLAS_CHECK(expr) ::autobrane::cublas_check((expr), #expr, __FILE__, __LINE__)
#define AB_CUSOLVER_CHECK(expr) ::autobrane::cusolver_check((expr), #expr, __FILE__, __LINE__)
