#include "interp/xenobrane_engine.h"
#include "core/cuda_check.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace autobrane {

namespace {

// Row-major C[M, N] = A[M, K] @ B[K, N] (or transposed variants) using cuBLAS column-major trick.
// In column-major: C^T[N, M] = B^T[N, K] @ A^T[K, M].
void gpu_dgemm_rm(cublasHandle_t handle, bool transA, bool transB, int M, int N, int K,
                  const double* d_A, const double* d_B, double* d_C) {
  const double alpha = 1.0, beta = 0.0;
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldb = transB ? K : N;
  const int lda = transA ? M : K;
  AB_CUBLAS_CHECK(cublasDgemm(handle, op_b, op_a, N, M, K, &alpha, d_B, ldb, d_A, lda, &beta, d_C, N));
}

void gpu_sgemm_rm(cublasHandle_t handle, bool transA, bool transB, int M, int N, int K,
                  const float* d_A, const float* d_B, float* d_C) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldb = transB ? K : N;
  const int lda = transA ? M : K;
  AB_CUBLAS_CHECK(cublasSgemm(handle, op_b, op_a, N, M, K, &alpha, d_B, ldb, d_A, lda, &beta, d_C, N));
}

// Exact per-row top-k neighbor index extractor on GPU (1 block of 256 threads per row).
// Modifies S_tile in-place to mask self and picked maxima; works for arbitrary k <= N - 1.
// When `sort_ascending` is true, sorts the k output indices ascending for O(k) merge intersection.
// When `sort_ascending` is false, preserves decreasing-similarity rank order [0..k-1].
__global__ void knn_row_topk_kernel(float* __restrict__ S_tile, int* __restrict__ out_idx,
                                    int B, int N, int row0, int k, bool sort_ascending) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= B) return;
  float* row = S_tile + static_cast<std::size_t>(r) * static_cast<std::size_t>(N);
  int* dst = out_idx + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
  const int self_id = row0 + r;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid == 0 && self_id >= 0 && self_id < N) {
    row[self_id] = -1e30f;
  }
  __syncthreads();

  __shared__ float sm_val[256];
  __shared__ int sm_idx[256];

  for (int step = 0; step < k; ++step) {
    float best_v = -1e30f;
    int best_i = -1;
    for (int j = tid; j < N; j += 256) {
      const float v = row[j];
      if (v > best_v || (v == best_v && (best_i < 0 || j < best_i))) {
        best_v = v;
        best_i = j;
      }
    }
    sm_val[tid] = best_v;
    sm_idx[tid] = best_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sm_val[tid + s];
        const int oi = sm_idx[tid + s];
        const float cv = sm_val[tid];
        const int ci = sm_idx[tid];
        if (ov > cv || (ov == cv && oi >= 0 && (ci < 0 || oi < ci))) {
          sm_val[tid] = ov;
          sm_idx[tid] = oi;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int win = sm_idx[0];
      dst[step] = win;
      if (win >= 0 && win < N) row[win] = -1e30f;
    }
    __syncthreads();
  }

  // Optionally sort the k neighbor indices ascending for O(k) linear merge intersection on host.
  if (sort_ascending && tid == 0) {
    for (int i = 1; i < k; ++i) {
      const int key = dst[i];
      int j = i - 1;
      while (j >= 0 && dst[j] > key) {
        dst[j + 1] = dst[j];
        --j;
      }
      dst[j + 1] = key;
    }
  }
}

// Compute top-k dot-product neighbor indices [N, k] for pre-normalized unit matrix `U_f32 [N, D]`
// using tiled GPU SGEMM (<= 40 MB VRAM even for N = 10,000!).
std::vector<int32_t> tiled_knn_unit_gpu(int device_id, cublasHandle_t blas, const float* U_f32,
                                        int N, int D, int k, bool sort_ascending) {
  k = std::clamp(k, 1, std::max(1, N - 1));
  if (N <= 1) return std::vector<int32_t>(static_cast<std::size_t>(std::max(0, N)) * k, 0);

  AB_CUDA_CHECK(cudaSetDevice(device_id));
  constexpr int kTile = 1024;
  const int tile_b = std::min(kTile, N);
  float *d_U = nullptr, *d_S = nullptr;
  int* d_idx = nullptr;
  const std::size_t u_elems = static_cast<std::size_t>(N) * static_cast<std::size_t>(D);
  AB_CUDA_CHECK(cudaMalloc(&d_U, u_elems * sizeof(float)));
  AB_CUDA_CHECK(cudaMalloc(&d_S, static_cast<std::size_t>(tile_b) * N * sizeof(float)));
  AB_CUDA_CHECK(cudaMalloc(&d_idx, static_cast<std::size_t>(tile_b) * k * sizeof(int)));
  AB_CUDA_CHECK(cudaMemcpy(d_U, U_f32, u_elems * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<int32_t> out(static_cast<std::size_t>(N) * k);
  for (int r0 = 0; r0 < N; r0 += tile_b) {
    const int bn = std::min(tile_b, N - r0);
    gpu_sgemm_rm(blas, false, true, bn, N, D, d_U + static_cast<std::size_t>(r0) * D, d_U, d_S);
    knn_row_topk_kernel<<<bn, 256>>>(d_S, d_idx, bn, N, r0, k, sort_ascending);
    AB_CUDA_CHECK(cudaGetLastError());
    AB_CUDA_CHECK(cudaMemcpy(out.data() + static_cast<std::size_t>(r0) * k, d_idx,
                             static_cast<std::size_t>(bn) * k * sizeof(int32_t),
                             cudaMemcpyDeviceToHost));
  }
  cudaFree(d_idx);
  cudaFree(d_S);
  cudaFree(d_U);
  return out;
}

// Compute sorted top-k cosine neighbor indices [N, k] for centered-unit matrix `h_f32 [N, D]`
// using tiled GPU SGEMM (<= 40 MB VRAM even for N = 10,000!).
std::vector<int32_t> precompute_knn_gpu(int device_id, cublasHandle_t blas, const float* h_f32,
                                        int N, int D, int k) {
  k = std::clamp(k, 1, std::max(1, N - 1));
  if (N <= 1) return std::vector<int32_t>(static_cast<std::size_t>(std::max(0, N)) * k, 0);

  // Unit-normalize -> mean-center -> unit-normalize in FP64 then pack FP32 for fast GPU SGEMM.
  std::vector<double> X(static_cast<std::size_t>(N) * D);
  std::vector<double> mean(D, 0.0);
  for (int i = 0; i < N; ++i) {
    const float* row = h_f32 + static_cast<std::size_t>(i) * D;
    double s2 = 0.0;
    for (int j = 0; j < D; ++j) {
      const double v = std::isfinite(row[j]) ? static_cast<double>(row[j]) : 0.0;
      X[static_cast<std::size_t>(i) * D + j] = v;
      s2 += v * v;
    }
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    for (int j = 0; j < D; ++j) {
      const double v = X[static_cast<std::size_t>(i) * D + j] * inv;
      X[static_cast<std::size_t>(i) * D + j] = v;
      mean[j] += v;
    }
  }
  const double inv_n = 1.0 / static_cast<double>(N);
  for (int j = 0; j < D; ++j) mean[j] *= inv_n;

  std::vector<float> U_f32(static_cast<std::size_t>(N) * D);
  for (int i = 0; i < N; ++i) {
    double s2 = 0.0;
    for (int j = 0; j < D; ++j) {
      const double v = X[static_cast<std::size_t>(i) * D + j] - mean[j];
      X[static_cast<std::size_t>(i) * D + j] = v;
      s2 += v * v;
    }
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    for (int j = 0; j < D; ++j) {
      U_f32[static_cast<std::size_t>(i) * D + j] =
          static_cast<float>(X[static_cast<std::size_t>(i) * D + j] * inv);
    }
  }

  return tiled_knn_unit_gpu(device_id, blas, U_f32.data(), N, D, k, /*sort_ascending=*/true);
}

double mutual_knn_from_sorted(const std::vector<int32_t>& knn1, const std::vector<int32_t>& knn2,
                              int N, int k) noexcept {
  if (N <= 0 || k <= 0) return 0.0;
  double sum_overlap = 0.0;
  for (int i = 0; i < N; ++i) {
    const int32_t* n1 = knn1.data() + static_cast<std::size_t>(i) * k;
    const int32_t* n2 = knn2.data() + static_cast<std::size_t>(i) * k;
    int hit = 0, a = 0, b = 0;
    while (a < k && b < k) {
      if (n1[a] == n2[b]) { ++hit; ++a; ++b; }
      else if (n1[a] < n2[b]) ++a;
      else ++b;
    }
    sum_overlap += static_cast<double>(hit) / static_cast<double>(k);
  }
  return sum_overlap / static_cast<double>(N);
}

// Symmetric eigendecomposition of symmetric matrix S [n, n] (row-major == col-major).
// Returns ascending eigenvalues in `evals[n]` and column-major eigenvectors in `evecs_cm[n*n]`.
void gpu_sym_eigh(cusolverDnHandle_t solver, int n, const double* h_sym,
                  std::vector<double>& evals, std::vector<double>& evecs_cm) {
  double* d_A = nullptr;
  double* d_W = nullptr;
  int* d_info = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_A, static_cast<std::size_t>(n) * n * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_W, static_cast<std::size_t>(n) * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
  AB_CUDA_CHECK(cudaMemcpy(d_A, h_sym, static_cast<std::size_t>(n) * n * sizeof(double),
                           cudaMemcpyHostToDevice));

  int lwork = 0;
  AB_CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
      solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, d_A, n, d_W, &lwork));
  double* d_work = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_work, static_cast<std::size_t>(lwork) * sizeof(double)));

  AB_CUSOLVER_CHECK(cusolverDnDsyevd(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                     d_A, n, d_W, d_work, lwork, d_info));
  int info = 0;
  AB_CUDA_CHECK(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
  evals.resize(n);
  evecs_cm.resize(static_cast<std::size_t>(n) * n);
  AB_CUDA_CHECK(cudaMemcpy(evals.data(), d_W, static_cast<std::size_t>(n) * sizeof(double),
                           cudaMemcpyDeviceToHost));
  AB_CUDA_CHECK(cudaMemcpy(evecs_cm.data(), d_A, static_cast<std::size_t>(n) * n * sizeof(double),
                           cudaMemcpyDeviceToHost));

  cudaFree(d_work);
  cudaFree(d_info);
  cudaFree(d_W);
  cudaFree(d_A);
  if (info != 0) {
    throw std::runtime_error("cusolverDnDsyevd failed with info=" + std::to_string(info));
  }
}

// Thin SVD of row-major matrix M_rm [rows, cols] with rows >= cols via cuSOLVER.
// Returns U_rm [rows, cols], S [cols], Vt_rm [cols, cols] such that M_rm = U_rm * diag(S) * Vt_rm.
void gpu_thin_svd_rm(cusolverDnHandle_t solver, int rows, int cols, const double* h_rm,
                     std::vector<double>& U_rm, std::vector<double>& S,
                     std::vector<double>& Vt_rm) {
  // Convert row-major [rows, cols] to column-major [rows, cols]
  std::vector<double> A_cm(static_cast<std::size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      A_cm[static_cast<std::size_t>(c) * rows + r] = h_rm[static_cast<std::size_t>(r) * cols + c];
    }
  }

  double *d_A = nullptr, *d_S = nullptr, *d_U = nullptr, *d_Vt = nullptr;
  int* d_info = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_A, A_cm.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_S, cols * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_U, static_cast<std::size_t>(rows) * cols * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Vt, static_cast<std::size_t>(cols) * cols * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
  AB_CUDA_CHECK(cudaMemcpy(d_A, A_cm.data(), A_cm.size() * sizeof(double), cudaMemcpyHostToDevice));

  int lwork = 0;
  AB_CUSOLVER_CHECK(cusolverDnDgesvd_bufferSize(solver, rows, cols, &lwork));
  double* d_work = nullptr;
  double* d_rwork = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_work, static_cast<std::size_t>(std::max(1, lwork)) * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_rwork, static_cast<std::size_t>(std::max(1, cols - 1)) * sizeof(double)));

  AB_CUSOLVER_CHECK(cusolverDnDgesvd(solver, 'S', 'S', rows, cols, d_A, rows, d_S, d_U, rows, d_Vt,
                                     cols, d_work, lwork, d_rwork, d_info));
  int info = 0;
  AB_CUDA_CHECK(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));

  std::vector<double> U_cm(static_cast<std::size_t>(rows) * cols);
  std::vector<double> Vt_cm(static_cast<std::size_t>(cols) * cols);
  S.resize(cols);
  AB_CUDA_CHECK(cudaMemcpy(S.data(), d_S, cols * sizeof(double), cudaMemcpyDeviceToHost));
  AB_CUDA_CHECK(cudaMemcpy(U_cm.data(), d_U, U_cm.size() * sizeof(double), cudaMemcpyDeviceToHost));
  AB_CUDA_CHECK(cudaMemcpy(Vt_cm.data(), d_Vt, Vt_cm.size() * sizeof(double), cudaMemcpyDeviceToHost));

  cudaFree(d_rwork);
  cudaFree(d_work);
  cudaFree(d_info);
  cudaFree(d_Vt);
  cudaFree(d_U);
  cudaFree(d_S);
  cudaFree(d_A);
  if (info != 0) {
    throw std::runtime_error("cusolverDnDgesvd failed with info=" + std::to_string(info));
  }

  U_rm.resize(static_cast<std::size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      U_rm[static_cast<std::size_t>(r) * cols + c] = U_cm[static_cast<std::size_t>(c) * rows + r];
    }
  }
  Vt_rm.resize(static_cast<std::size_t>(cols) * cols);
  for (int r = 0; r < cols; ++r) {
    for (int c = 0; c < cols; ++c) {
      Vt_rm[static_cast<std::size_t>(r) * cols + c] = Vt_cm[static_cast<std::size_t>(c) * cols + r];
    }
  }
}

std::vector<double> unit_rows_f32_to_f64(const float* h, int N, int D) {
  std::vector<double> X(static_cast<std::size_t>(N) * D);
  for (int i = 0; i < N; ++i) {
    double s2 = 0.0;
    const float* row = h + static_cast<std::size_t>(i) * D;
    for (int j = 0; j < D; ++j) {
      const double v = std::isfinite(row[j]) ? static_cast<double>(row[j]) : 0.0;
      X[static_cast<std::size_t>(i) * D + j] = v;
      s2 += v * v;
    }
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    for (int j = 0; j < D; ++j) X[static_cast<std::size_t>(i) * D + j] *= inv;
  }
  return X;
}

std::vector<double> orthogonal_procrustes_gpu(cublasHandle_t blas, cusolverDnHandle_t solver,
                                              const double* A, const double* B, int N, int K) {
  // M = A^T B [K, K]
  double *d_A = nullptr, *d_B = nullptr, *d_M = nullptr;
  const std::size_t nk = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
  const std::size_t kk = static_cast<std::size_t>(K) * static_cast<std::size_t>(K);
  AB_CUDA_CHECK(cudaMalloc(&d_A, nk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_B, nk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_M, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_A, A, nk * sizeof(double), cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_B, B, nk * sizeof(double), cudaMemcpyHostToDevice));
  gpu_dgemm_rm(blas, true, false, K, K, N, d_A, d_B, d_M);

  std::vector<double> h_M(kk);
  AB_CUDA_CHECK(cudaMemcpy(h_M.data(), d_M, kk * sizeof(double), cudaMemcpyDeviceToHost));
  cudaFree(d_M);
  cudaFree(d_B);
  cudaFree(d_A);

  std::vector<double> U_rm, S, Vt_rm;
  gpu_thin_svd_rm(solver, K, K, h_M.data(), U_rm, S, Vt_rm);

  // R = U @ Vt [K, K]
  double *d_U = nullptr, *d_Vt = nullptr, *d_R = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_U, U_rm.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Vt, Vt_rm.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_R, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_U, U_rm.data(), U_rm.size() * sizeof(double), cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_Vt, Vt_rm.data(), Vt_rm.size() * sizeof(double), cudaMemcpyHostToDevice));
  gpu_dgemm_rm(blas, false, false, K, K, K, d_U, d_Vt, d_R);

  std::vector<double> R(kk);
  AB_CUDA_CHECK(cudaMemcpy(R.data(), d_R, kk * sizeof(double), cudaMemcpyDeviceToHost));

  cudaFree(d_R);
  cudaFree(d_Vt);
  cudaFree(d_U);
  return R;
}

}  // namespace

XenobraneMath::XenobraneMath(int device_id) : device_id_(device_id) {}

int XenobraneMath::resolve_k_dim(int requested_k, int concept_count) {
  const int target = (requested_k > 0) ? std::clamp(requested_k, 8, 1024)
                                       : (concept_count >= 5000 ? 256 : 64);
  return std::min(target, std::max(1, concept_count - 1));
}

std::vector<double> XenobraneMath::centered_unit_rows(const float* h_f32, int N, int D) {
  auto X = unit_rows_f32_to_f64(h_f32, N, D);
  return centered_unit_rows_f64(X.data(), N, D);
}

std::vector<double> XenobraneMath::centered_unit_rows_f64(const double* h_f64, int N, int D) {
  std::vector<double> X(h_f64, h_f64 + static_cast<std::size_t>(N) * D);
  for (int i = 0; i < N; ++i) {
    double s2 = 0.0;
    for (int j = 0; j < D; ++j) s2 += X[static_cast<std::size_t>(i) * D + j] *
                                      X[static_cast<std::size_t>(i) * D + j];
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    for (int j = 0; j < D; ++j) X[static_cast<std::size_t>(i) * D + j] *= inv;
  }
  std::vector<double> mean(D, 0.0);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < D; ++j) mean[j] += X[static_cast<std::size_t>(i) * D + j];
  }
  for (int j = 0; j < D; ++j) mean[j] /= static_cast<double>(std::max(1, N));
  for (int i = 0; i < N; ++i) {
    double s2 = 0.0;
    for (int j = 0; j < D; ++j) {
      double v = X[static_cast<std::size_t>(i) * D + j] - mean[j];
      X[static_cast<std::size_t>(i) * D + j] = v;
      s2 += v * v;
    }
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    for (int j = 0; j < D; ++j) X[static_cast<std::size_t>(i) * D + j] *= inv;
  }
  return X;
}

std::vector<double> XenobraneMath::top_k_pcs(const float* h_f32, int N, int D, int K,
                                             float* out_variance_captured,
                                             float* out_effective_rank) const {
  if (out_variance_captured) *out_variance_captured = 0.0f;
  if (out_effective_rank) *out_effective_rank = 0.0f;
  if (N <= 1 || D <= 0 || K <= 0) {
    return std::vector<double>(static_cast<std::size_t>(std::max(0, N)) * std::max(0, K), 0.0);
  }

  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  auto X = unit_rows_f32_to_f64(h_f32, N, D);
  std::vector<double> mean(D, 0.0);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < D; ++j) mean[j] += X[static_cast<std::size_t>(i) * D + j];
  }
  for (int j = 0; j < D; ++j) mean[j] /= static_cast<double>(std::max(1, N));
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < D; ++j) X[static_cast<std::size_t>(i) * D + j] -= mean[j];
  }

  cublasHandle_t blas = nullptr;
  cusolverDnHandle_t solver = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));
  AB_CUSOLVER_CHECK(cusolverDnCreate(&solver));

  const int eff_k = std::min({K, N - 1, D});
  std::vector<double> Z(static_cast<std::size_t>(N) * K, 0.0);

  auto record_spectral_stats = [&](const std::vector<double>& evals_asc) {
    double total_var = 0.0;
    for (double ev : evals_asc) {
      if (ev > 0.0) total_var += ev;
    }
    double topk_var = 0.0;
    const int n_ev = static_cast<int>(evals_asc.size());
    for (int j = 0; j < eff_k && j < n_ev; ++j) {
      const double ev = evals_asc[static_cast<std::size_t>(n_ev - 1 - j)];
      if (ev > 0.0) topk_var += ev;
    }
    double var_cap = 0.0;
    double erank = 0.0;
    if (total_var > 1e-12) {
      var_cap = std::clamp(topk_var / total_var, 0.0, 1.0);
      double h_spec = 0.0;
      for (double ev : evals_asc) {
        if (ev > 0.0) {
          const double p = ev / total_var;
          if (p > 1e-15) h_spec -= p * std::log(p);
        }
      }
      erank = std::exp(h_spec);
    }
    if (out_variance_captured) *out_variance_captured = static_cast<float>(var_cap);
    if (out_effective_rank) *out_effective_rank = static_cast<float>(erank);
  };

  double* d_X = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_X, X.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(double), cudaMemcpyHostToDevice));

  if (N > D) {
    // Primal covariance C = X^T X [D, D]
    double* d_C = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_C, static_cast<std::size_t>(D) * D * sizeof(double)));
    gpu_dgemm_rm(blas, true, false, D, D, N, d_X, d_X, d_C);
    std::vector<double> h_C(static_cast<std::size_t>(D) * D);
    AB_CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_C);

    std::vector<double> evals, evecs_cm;
    gpu_sym_eigh(solver, D, h_C.data(), evals, evecs_cm);
    record_spectral_stats(evals);

    // Top eff_k eigenvectors V_k [D, eff_k] row-major
    std::vector<double> V_k(static_cast<std::size_t>(D) * eff_k);
    for (int j = 0; j < eff_k; ++j) {
      const int col = D - 1 - j;
      for (int r = 0; r < D; ++r) {
        V_k[static_cast<std::size_t>(r) * eff_k + j] =
            evecs_cm[static_cast<std::size_t>(col) * D + r];
      }
    }

    double *d_V = nullptr, *d_Z = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_V, V_k.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Z, static_cast<std::size_t>(N) * eff_k * sizeof(double)));
    AB_CUDA_CHECK(cudaMemcpy(d_V, V_k.data(), V_k.size() * sizeof(double), cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, false, false, N, eff_k, D, d_X, d_V, d_Z);
    std::vector<double> Z_eff(static_cast<std::size_t>(N) * eff_k);
    AB_CUDA_CHECK(cudaMemcpy(Z_eff.data(), d_Z, Z_eff.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_V);
    cudaFree(d_Z);

    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < eff_k; ++j) {
        Z[static_cast<std::size_t>(i) * K + j] = Z_eff[static_cast<std::size_t>(i) * eff_k + j];
      }
    }
  } else {
    // Dual Gram G = X X^T [N, N]
    double* d_G = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_G, static_cast<std::size_t>(N) * N * sizeof(double)));
    gpu_dgemm_rm(blas, false, true, N, N, D, d_X, d_X, d_G);
    std::vector<double> h_G(static_cast<std::size_t>(N) * N);
    AB_CUDA_CHECK(cudaMemcpy(h_G.data(), d_G, h_G.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_G);

    std::vector<double> evals, evecs_cm;
    gpu_sym_eigh(solver, N, h_G.data(), evals, evecs_cm);
    record_spectral_stats(evals);

    for (int j = 0; j < eff_k; ++j) {
      const int col = N - 1 - j;
      const double sv = std::sqrt(std::max(evals[col], 0.0));
      for (int i = 0; i < N; ++i) {
        Z[static_cast<std::size_t>(i) * K + j] =
            evecs_cm[static_cast<std::size_t>(col) * N + i] * sv;
      }
    }
  }

  cudaFree(d_X);
  cusolverDnDestroy(solver);
  cublasDestroy(blas);

  // Frobenius normalize so every model family contributes equal variance: ||Z||_F = sqrt(N)
  double f2 = 0.0;
  for (double v : Z) f2 += v * v;
  const double scale = std::sqrt(static_cast<double>(N)) / (std::sqrt(f2) + 1e-12);
  for (double& v : Z) v *= scale;
  return Z;
}

double XenobraneMath::linear_cka(const double* u1, int N, int D1, const double* u2, int D2) const {
  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  auto center = [](const double* src, int n, int d) {
    std::vector<double> out(src, src + static_cast<std::size_t>(n) * d);
    for (int j = 0; j < d; ++j) {
      double m = 0.0;
      for (int i = 0; i < n; ++i) m += out[static_cast<std::size_t>(i) * d + j];
      m /= static_cast<double>(std::max(1, n));
      for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i) * d + j] -= m;
    }
    return out;
  };
  const auto X = center(u1, N, D1);
  const auto Y = center(u2, N, D2);

  cublasHandle_t blas = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));

  double *d_X = nullptr, *d_Y = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_X, X.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Y, Y.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(double), cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_Y, Y.data(), Y.size() * sizeof(double), cudaMemcpyHostToDevice));

  double num = 0.0, nx = 0.0, ny = 0.0;
  if (N > std::max(D1, D2)) {
    // Primal O(D^2) exact Linear CKA: tr(X X^T Y Y^T) = ||X^T Y||_F^2, ||X X^T||_F = ||X^T X||_F!
    // Avoids 1.6 GiB N x N Gram matrices at N = 10,000 while staying 100% mathematically identical.
    double *d_XY = nullptr, *d_XX = nullptr, *d_YY = nullptr;
    const std::size_t n_xy = static_cast<std::size_t>(D1) * D2;
    const std::size_t n_xx = static_cast<std::size_t>(D1) * D1;
    const std::size_t n_yy = static_cast<std::size_t>(D2) * D2;
    AB_CUDA_CHECK(cudaMalloc(&d_XY, n_xy * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_XX, n_xx * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_YY, n_yy * sizeof(double)));
    gpu_dgemm_rm(blas, true, false, D1, D2, N, d_X, d_Y, d_XY);
    gpu_dgemm_rm(blas, true, false, D1, D1, N, d_X, d_X, d_XX);
    gpu_dgemm_rm(blas, true, false, D2, D2, N, d_Y, d_Y, d_YY);
    double nxy = 0.0;
    AB_CUBLAS_CHECK(cublasDnrm2(blas, static_cast<int>(n_xy), d_XY, 1, &nxy));
    AB_CUBLAS_CHECK(cublasDnrm2(blas, static_cast<int>(n_xx), d_XX, 1, &nx));
    AB_CUBLAS_CHECK(cublasDnrm2(blas, static_cast<int>(n_yy), d_YY, 1, &ny));
    num = nxy * nxy;
    cudaFree(d_YY);
    cudaFree(d_XX);
    cudaFree(d_XY);
  } else {
    double *d_Kx = nullptr, *d_Ky = nullptr;
    const std::size_t nn = static_cast<std::size_t>(N) * N;
    AB_CUDA_CHECK(cudaMalloc(&d_Kx, nn * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Ky, nn * sizeof(double)));
    gpu_dgemm_rm(blas, false, true, N, N, D1, d_X, d_X, d_Kx);
    gpu_dgemm_rm(blas, false, true, N, N, D2, d_Y, d_Y, d_Ky);
    AB_CUBLAS_CHECK(cublasDdot(blas, static_cast<int>(nn), d_Kx, 1, d_Ky, 1, &num));
    AB_CUBLAS_CHECK(cublasDnrm2(blas, static_cast<int>(nn), d_Kx, 1, &nx));
    AB_CUBLAS_CHECK(cublasDnrm2(blas, static_cast<int>(nn), d_Ky, 1, &ny));
    cudaFree(d_Ky);
    cudaFree(d_Kx);
  }

  cudaFree(d_Y);
  cudaFree(d_X);
  cublasDestroy(blas);
  return num / (nx * ny + 1e-12);
}

double XenobraneMath::mutual_knn(const double* u1, int N, int D1, const double* u2, int D2,
                                 int k) const {
  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  k = std::min(k, std::max(1, N - 1));
  cublasHandle_t blas = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));

  auto compute_sim = [&](const double* u, int d) {
    double *d_U = nullptr, *d_S = nullptr;
    const std::size_t nn = static_cast<std::size_t>(N) * N;
    AB_CUDA_CHECK(cudaMalloc(&d_U, static_cast<std::size_t>(N) * d * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_S, nn * sizeof(double)));
    AB_CUDA_CHECK(cudaMemcpy(d_U, u, static_cast<std::size_t>(N) * d * sizeof(double),
                             cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, false, true, N, N, d, d_U, d_U, d_S);
    std::vector<double> S(nn);
    AB_CUDA_CHECK(cudaMemcpy(S.data(), d_S, nn * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_S);
    cudaFree(d_U);
    return S;
  };

  const auto S1 = compute_sim(u1, D1);
  const auto S2 = compute_sim(u2, D2);
  cublasDestroy(blas);

  auto topk_row = [&](const double* row, int self_idx, std::vector<int>& out) {
    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    idx.erase(idx.begin() + self_idx);
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                     [row](int a, int b) { return row[a] > row[b]; });
    out.assign(idx.begin(), idx.begin() + k);
  };

  double sum_overlap = 0.0;
  std::vector<int> n1, n2;
  for (int i = 0; i < N; ++i) {
    topk_row(S1.data() + static_cast<std::size_t>(i) * N, i, n1);
    topk_row(S2.data() + static_cast<std::size_t>(i) * N, i, n2);
    std::sort(n1.begin(), n1.end());
    std::sort(n2.begin(), n2.end());
    int hit = 0;
    int a = 0, b = 0;
    while (a < k && b < k) {
      if (n1[a] == n2[b]) { ++hit; ++a; ++b; }
      else if (n1[a] < n2[b]) ++a;
      else ++b;
    }
    sum_overlap += static_cast<double>(hit) / static_cast<double>(k);
  }
  return sum_overlap / static_cast<double>(std::max(1, N));
}

std::vector<double> XenobraneMath::orthogonal_procrustes(const double* A, const double* B, int N,
                                                         int K) const {
  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  cublasHandle_t blas = nullptr;
  cusolverDnHandle_t solver = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));
  AB_CUSOLVER_CHECK(cusolverDnCreate(&solver));
  auto R = orthogonal_procrustes_gpu(blas, solver, A, B, N, K);
  cusolverDnDestroy(solver);
  cublasDestroy(blas);
  return R;
}

void XenobraneMath::generalized_procrustes(const std::vector<std::vector<double>>& z_list, int N,
                                           int K, int n_iters, std::vector<double>& out_consensus,
                                           std::vector<std::vector<double>>& out_aligned) const {
  if (z_list.empty()) throw std::runtime_error("generalized_procrustes requires >= 1 model");
  const int M = static_cast<int>(z_list.size());
  std::vector<double> ref = z_list[0];
  out_aligned = z_list;

  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  cublasHandle_t blas = nullptr;
  cusolverDnHandle_t solver = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));
  AB_CUSOLVER_CHECK(cusolverDnCreate(&solver));

  const std::size_t nk = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
  const std::size_t kk = static_cast<std::size_t>(K) * static_cast<std::size_t>(K);
  double *d_Z = nullptr, *d_R = nullptr, *d_O = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_Z, nk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_R, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_O, nk * sizeof(double)));

  auto mul_nk_kk = [&](const std::vector<double>& Z, const std::vector<double>& R) {
    AB_CUDA_CHECK(cudaMemcpy(d_Z, Z.data(), nk * sizeof(double), cudaMemcpyHostToDevice));
    AB_CUDA_CHECK(cudaMemcpy(d_R, R.data(), kk * sizeof(double), cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, false, false, N, K, K, d_Z, d_R, d_O);
    std::vector<double> out(nk);
    AB_CUDA_CHECK(cudaMemcpy(out.data(), d_O, nk * sizeof(double), cudaMemcpyDeviceToHost));
    return out;
  };

  // Canonicalize mat [N, K] into principal coordinates U * diag(S) = mat @ V via K x K eigh of mat^T mat
  // (200x faster than N x K gesvd at N = 10,000, K = 512 and mathematically identical up to column signs).
  auto canonicalize = [&](std::vector<double>& mat, bool renorm) {
    AB_CUDA_CHECK(cudaMemcpy(d_Z, mat.data(), nk * sizeof(double), cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, true, false, K, K, N, d_Z, d_Z, d_R);
    std::vector<double> h_C(kk);
    AB_CUDA_CHECK(cudaMemcpy(h_C.data(), d_R, kk * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<double> evals, evecs_cm;
    gpu_sym_eigh(solver, K, h_C.data(), evals, evecs_cm);

    std::vector<double> V_desc(kk);
    for (int j = 0; j < K; ++j) {
      const int col = K - 1 - j;
      for (int r = 0; r < K; ++r) {
        V_desc[static_cast<std::size_t>(r) * K + j] =
            evecs_cm[static_cast<std::size_t>(col) * K + r];
      }
    }
    AB_CUDA_CHECK(cudaMemcpy(d_R, V_desc.data(), kk * sizeof(double), cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, false, false, N, K, K, d_Z, d_R, d_O);
    AB_CUDA_CHECK(cudaMemcpy(mat.data(), d_O, nk * sizeof(double), cudaMemcpyDeviceToHost));
    if (renorm) {
      double f2 = 0.0;
      for (double v : mat) f2 += v * v;
      const double sc = std::sqrt(static_cast<double>(N)) / (std::sqrt(f2) + 1e-12);
      for (double& v : mat) v *= sc;
    }
  };

  for (int it = 0; it < n_iters; ++it) {
    std::vector<double> mean(nk, 0.0);
    for (int m = 0; m < M; ++m) {
      const auto R = orthogonal_procrustes_gpu(blas, solver, z_list[m].data(), ref.data(), N, K);
      out_aligned[m] = mul_nk_kk(z_list[m], R);
      for (std::size_t i = 0; i < mean.size(); ++i) mean[i] += out_aligned[m][i];
    }
    for (double& v : mean) v /= static_cast<double>(M);
    canonicalize(mean, true);
    ref = std::move(mean);
  }

  out_consensus.assign(nk, 0.0);
  for (int m = 0; m < M; ++m) {
    const auto R = orthogonal_procrustes_gpu(blas, solver, z_list[m].data(), ref.data(), N, K);
    out_aligned[m] = mul_nk_kk(z_list[m], R);
    for (std::size_t i = 0; i < out_consensus.size(); ++i) out_consensus[i] += out_aligned[m][i];
  }
  for (double& v : out_consensus) v /= static_cast<double>(M);
  canonicalize(out_consensus, false);

  cudaFree(d_O);
  cudaFree(d_R);
  cudaFree(d_Z);
  cusolverDnDestroy(solver);
  cublasDestroy(blas);
}

PlatosKeyFit XenobraneMath::fit_platos_key(const float* h_src, int N, int H, const double* z_tgt,
                                           int K, double ridge_lambda) const {
  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  auto X = unit_rows_f32_to_f64(h_src, N, H);
  std::vector<double> mu_x(H, 0.0);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < H; ++j) mu_x[j] += X[static_cast<std::size_t>(i) * H + j];
  }
  for (int j = 0; j < H; ++j) mu_x[j] /= static_cast<double>(std::max(1, N));
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < H; ++j) X[static_cast<std::size_t>(i) * H + j] -= mu_x[j];
  }

  const int eff_k = std::min({K, N - 1, H});
  cublasHandle_t blas = nullptr;
  cusolverDnHandle_t solver = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));
  AB_CUSOLVER_CHECK(cusolverDnCreate(&solver));

  double* d_X = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_X, X.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(double), cudaMemcpyHostToDevice));

  std::vector<double> V_k(static_cast<std::size_t>(H) * eff_k, 0.0);
  if (N > H) {
    double* d_C = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_C, static_cast<std::size_t>(H) * H * sizeof(double)));
    gpu_dgemm_rm(blas, true, false, H, H, N, d_X, d_X, d_C);
    std::vector<double> h_C(static_cast<std::size_t>(H) * H);
    AB_CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_C);

    std::vector<double> evals, evecs_cm;
    gpu_sym_eigh(solver, H, h_C.data(), evals, evecs_cm);
    for (int j = 0; j < eff_k; ++j) {
      const int col = H - 1 - j;
      for (int r = 0; r < H; ++r) {
        V_k[static_cast<std::size_t>(r) * eff_k + j] =
            evecs_cm[static_cast<std::size_t>(col) * H + r];
      }
    }
  } else {
    double* d_G = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_G, static_cast<std::size_t>(N) * N * sizeof(double)));
    gpu_dgemm_rm(blas, false, true, N, N, H, d_X, d_X, d_G);
    std::vector<double> h_G(static_cast<std::size_t>(N) * N);
    AB_CUDA_CHECK(cudaMemcpy(h_G.data(), d_G, h_G.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_G);

    std::vector<double> evals, evecs_cm;
    gpu_sym_eigh(solver, N, h_G.data(), evals, evecs_cm);
    std::vector<double> U_top(static_cast<std::size_t>(N) * eff_k);
    std::vector<double> inv_S(eff_k);
    for (int j = 0; j < eff_k; ++j) {
      const int col = N - 1 - j;
      inv_S[j] = 1.0 / std::sqrt(std::max(evals[col], 1e-10));
      for (int i = 0; i < N; ++i) {
        U_top[static_cast<std::size_t>(i) * eff_k + j] =
            evecs_cm[static_cast<std::size_t>(col) * N + i];
      }
    }
    double *d_Ut = nullptr, *d_Vk = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_Ut, U_top.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Vk, V_k.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMemcpy(d_Ut, U_top.data(), U_top.size() * sizeof(double), cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, true, false, H, eff_k, N, d_X, d_Ut, d_Vk);
    AB_CUDA_CHECK(cudaMemcpy(V_k.data(), d_Vk, V_k.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_Vk);
    cudaFree(d_Ut);
    for (int r = 0; r < H; ++r) {
      for (int j = 0; j < eff_k; ++j) V_k[static_cast<std::size_t>(r) * eff_k + j] *= inv_S[j];
    }
  }

  // Z_src = Xc @ V_k [N, eff_k]
  double *d_Vk = nullptr, *d_Zsrc = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_Vk, V_k.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Zsrc, static_cast<std::size_t>(N) * eff_k * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_Vk, V_k.data(), V_k.size() * sizeof(double), cudaMemcpyHostToDevice));
  gpu_dgemm_rm(blas, false, false, N, eff_k, H, d_X, d_Vk, d_Zsrc);
  std::vector<double> Z_src(static_cast<std::size_t>(N) * eff_k);
  AB_CUDA_CHECK(cudaMemcpy(Z_src.data(), d_Zsrc, Z_src.size() * sizeof(double), cudaMemcpyDeviceToHost));
  cudaFree(d_Zsrc);
  cudaFree(d_X);

  // Center Z_tgt[:, :eff_k]
  std::vector<double> mu_t(K, 0.0);
  std::vector<double> Zt_c(static_cast<std::size_t>(N) * eff_k);
  for (int j = 0; j < eff_k; ++j) {
    double m = 0.0;
    for (int i = 0; i < N; ++i) m += z_tgt[static_cast<std::size_t>(i) * K + j];
    mu_t[j] = m / static_cast<double>(std::max(1, N));
    for (int i = 0; i < N; ++i) {
      Zt_c[static_cast<std::size_t>(i) * eff_k + j] =
          z_tgt[static_cast<std::size_t>(i) * K + j] - mu_t[j];
    }
  }

  // Orthogonal Procrustes R [eff_k, eff_k] and W_eff = V_k @ R [H, eff_k]
  const auto R = orthogonal_procrustes_gpu(blas, solver, Z_src.data(), Zt_c.data(), N, eff_k);
  double *d_R = nullptr, *d_Weff = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_R, R.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Weff, static_cast<std::size_t>(H) * eff_k * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_R, R.data(), R.size() * sizeof(double), cudaMemcpyHostToDevice));
  gpu_dgemm_rm(blas, false, false, H, eff_k, eff_k, d_Vk, d_R, d_Weff);
  std::vector<double> W_eff(static_cast<std::size_t>(H) * eff_k);
  AB_CUDA_CHECK(cudaMemcpy(W_eff.data(), d_Weff, W_eff.size() * sizeof(double), cudaMemcpyDeviceToHost));
  cudaFree(d_Weff);
  cudaFree(d_Vk);

  // Measure probe predictions on GPU: Z_pred_c = Z_src @ R [N, eff_k] (avoids O(N*K^2) CPU loop at K=512!)
  std::vector<double> Z_pred_c(static_cast<std::size_t>(N) * eff_k);
  {
    double *d_Zs = nullptr, *d_Zp = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_Zs, Z_src.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Zp, Z_pred_c.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMemcpy(d_Zs, Z_src.data(), Z_src.size() * sizeof(double), cudaMemcpyHostToDevice));
    gpu_dgemm_rm(blas, false, false, N, eff_k, eff_k, d_Zs, d_R, d_Zp);
    AB_CUDA_CHECK(cudaMemcpy(Z_pred_c.data(), d_Zp, Z_pred_c.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_Zp);
    cudaFree(d_Zs);
  }
  cudaFree(d_R);

  // Ridge pseudoinverse W_pk_pinv [K, H] = (W^T W + lambda I)^-1 W^T
  // Note: W_eff has orthonormal columns (V_k orthonormal, R orthogonal) so W^T W = I,
  // hence (W^T W + lambda I)^-1 W^T = (1 / (1 + lambda)) * W^T — we compute exact eigh anyway for generality!
  std::vector<double> W_full(static_cast<std::size_t>(H) * K, 0.0);
  for (int r = 0; r < H; ++r) {
    for (int j = 0; j < eff_k; ++j) {
      W_full[static_cast<std::size_t>(r) * K + j] = W_eff[static_cast<std::size_t>(r) * eff_k + j];
    }
  }

  double *d_W = nullptr, *d_WtW = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_W, W_full.size() * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_WtW, static_cast<std::size_t>(K) * K * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_W, W_full.data(), W_full.size() * sizeof(double), cudaMemcpyHostToDevice));
  gpu_dgemm_rm(blas, true, false, K, K, H, d_W, d_W, d_WtW);
  std::vector<double> WtW(static_cast<std::size_t>(K) * K);
  AB_CUDA_CHECK(cudaMemcpy(WtW.data(), d_WtW, WtW.size() * sizeof(double), cudaMemcpyDeviceToHost));
  for (int i = 0; i < K; ++i) WtW[static_cast<std::size_t>(i) * K + i] += ridge_lambda;

  std::vector<double> ev, evec_cm;
  gpu_sym_eigh(solver, K, WtW.data(), ev, evec_cm);
  // inv(WtW + lambda I) = Q diag(1/ev) Q^T computed on GPU via cuBLAS (sub-ms even at K=512!)
  const std::size_t kk = static_cast<std::size_t>(K) * K;
  std::vector<double> Q_rm(kk), Qs_rm(kk);
  for (int r = 0; r < K; ++r) {
    for (int c = 0; c < K; ++c) {
      const double q = evec_cm[static_cast<std::size_t>(c) * K + r];
      const double inv_e = 1.0 / std::max(ev[c], 1e-12);
      Q_rm[static_cast<std::size_t>(r) * K + c] = q;
      Qs_rm[static_cast<std::size_t>(r) * K + c] = q * inv_e;
    }
  }

  double *d_Q = nullptr, *d_Qs = nullptr, *d_Inv = nullptr, *d_Pinv = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_Q, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Qs, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Inv, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Pinv, static_cast<std::size_t>(K) * H * sizeof(double)));
  AB_CUDA_CHECK(cudaMemcpy(d_Q, Q_rm.data(), kk * sizeof(double), cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_Qs, Qs_rm.data(), kk * sizeof(double), cudaMemcpyHostToDevice));
  gpu_dgemm_rm(blas, false, true, K, K, K, d_Qs, d_Q, d_Inv);
  gpu_dgemm_rm(blas, false, true, K, H, K, d_Inv, d_W, d_Pinv);
  std::vector<double> Pinv(static_cast<std::size_t>(K) * H);
  AB_CUDA_CHECK(cudaMemcpy(Pinv.data(), d_Pinv, Pinv.size() * sizeof(double), cudaMemcpyDeviceToHost));

  cudaFree(d_Pinv);
  cudaFree(d_Inv);
  cudaFree(d_Qs);
  cudaFree(d_Q);
  cudaFree(d_WtW);
  cudaFree(d_W);
  cusolverDnDestroy(solver);
  cublasDestroy(blas);

  // Measure probe alignment cosine
  double cos_sum = 0.0;
  for (int i = 0; i < N; ++i) {
    double dot = 0.0, np = 0.0, nt = 0.0;
    for (int j = 0; j < K; ++j) {
      const double p = mu_t[j] + (j < eff_k ? Z_pred_c[static_cast<std::size_t>(i) * eff_k + j] : 0.0);
      const double t = z_tgt[static_cast<std::size_t>(i) * K + j];
      dot += p * t;
      np += p * p;
      nt += t * t;
    }
    cos_sum += dot / (std::sqrt(np * nt) + 1e-12);
  }

  PlatosKeyFit fit;
  fit.mu_x.assign(mu_x.begin(), mu_x.end());
  fit.w_pk.assign(W_full.begin(), W_full.end());
  fit.w_pk_pinv.assign(Pinv.begin(), Pinv.end());
  fit.mu_t.assign(mu_t.begin(), mu_t.end());
  fit.mean_cos = static_cast<float>(cos_sum / static_cast<double>(std::max(1, N)));
  return fit;
}

void XenobraneMath::compute_spherical_map(const float* u_xeno, int C, int K,
                                          std::vector<float>& out_lon,
                                          std::vector<float>& out_lat,
                                          std::vector<float>& out_canopy) {
  out_lon.resize(C);
  out_lat.resize(C);
  out_canopy.resize(C);
  constexpr double kPi = 3.14159265358979323846;

  // Map top-3 principal coordinates of u_xeno onto unit sphere (lon, lat) + local density canopy_h
  std::vector<std::array<float, 3>> xyz(C);
  for (int i = 0; i < C; ++i) {
    const float* row = u_xeno + static_cast<std::size_t>(i) * K;
    const float x = K > 0 ? row[0] : 1.0f;
    const float y = K > 1 ? row[1] : 0.0f;
    const float z = K > 2 ? row[2] : 0.0f;
    const float n = std::max(std::sqrt(x * x + y * y + z * z), 1e-8f);
    xyz[i] = {x / n, y / n, z / n};
    out_lon[i] = static_cast<float>(std::atan2(xyz[i][1], xyz[i][0]) / kPi);
    out_lat[i] = std::clamp(static_cast<float>(std::asin(std::clamp(xyz[i][2], -1.0f, 1.0f)) /
                                               (0.46 * kPi)),
                            -1.0f, 1.0f);
  }

  // Canopy height: local angular neighborhood density normalized to [0, 1]
  float h_min = 1e9f, h_max = -1e9f;
  const int sample_step = std::max(1, C / 500);
  for (int i = 0; i < C; ++i) {
    float acc = 0.0f;
    for (int j = 0; j < C; j += sample_step) {
      const float d = xyz[i][0] * xyz[j][0] + xyz[i][1] * xyz[j][1] + xyz[i][2] * xyz[j][2];
      acc += std::exp(6.0f * (d - 1.0f));
    }
    out_canopy[i] = acc;
    h_min = std::min(h_min, acc);
    h_max = std::max(h_max, acc);
  }
  const float inv = 1.0f / std::max(h_max - h_min, 1e-6f);
  for (float& h : out_canopy) h = (h - h_min) * inv;
}

void XenobraneMath::compute_layout_fidelity(const float* u_xeno, int C, int K, const float* lon,
                                            const float* lat, std::vector<float>& out_fid,
                                            std::vector<float>& out_fid_wide, int k_nn) const {
  out_fid.assign(static_cast<std::size_t>(std::max(0, C)), 0.0f);
  out_fid_wide.assign(static_cast<std::size_t>(std::max(0, C)), 0.0f);
  if (C <= 1 || K <= 0 || !u_xeno || !lon || !lat) return;

  const int k_strict = std::clamp(k_nn, 1, std::max(1, C - 1));
  const int k_wide = std::clamp(10 * k_strict, k_strict, std::max(1, C - 1));

  // Normalize u_xeno rows to unit length in FP32 for exact cosine kNN in K-D brane space.
  std::vector<float> U_f32(static_cast<std::size_t>(C) * K, 0.0f);
  for (int i = 0; i < C; ++i) {
    const float* src = u_xeno + static_cast<std::size_t>(i) * K;
    float* dst = U_f32.data() + static_cast<std::size_t>(i) * K;
    double s2 = 0.0;
    for (int j = 0; j < K; ++j) {
      const double v = std::isfinite(src[j]) ? static_cast<double>(src[j]) : 0.0;
      s2 += v * v;
    }
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    for (int j = 0; j < K; ++j) {
      const double v = std::isfinite(src[j]) ? static_cast<double>(src[j]) : 0.0;
      dst[j] = static_cast<float>(v * inv);
    }
  }

  // Convert normalized spherical map coordinates (lon in [-1,1] -> [-pi,pi], lat in [-1,1] -> [-0.46pi, 0.46pi])
  // into 3D unit sphere vectors so cosine similarity == angular proximity on the rendered globe.
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kLatScale = 0.46 * kPi;
  std::vector<float> S_f32(static_cast<std::size_t>(C) * 3, 0.0f);
  for (int i = 0; i < C; ++i) {
    const double lon_rad = (std::isfinite(lon[i]) ? static_cast<double>(lon[i]) : 0.0) * kPi;
    const double lat_rad = (std::isfinite(lat[i]) ? static_cast<double>(lat[i]) : 0.0) * kLatScale;
    const double clat = std::cos(lat_rad);
    S_f32[static_cast<std::size_t>(i) * 3 + 0] = static_cast<float>(clat * std::cos(lon_rad));
    S_f32[static_cast<std::size_t>(i) * 3 + 1] = static_cast<float>(std::sin(lat_rad));
    S_f32[static_cast<std::size_t>(i) * 3 + 2] = static_cast<float>(clat * std::sin(lon_rad));
  }

  AB_CUDA_CHECK(cudaSetDevice(device_id_));
  cublasHandle_t blas = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));
  const auto hd_knn = tiled_knn_unit_gpu(device_id_, blas, U_f32.data(), C, K, k_strict,
                                         /*sort_ascending=*/true);
  const auto ld_knn = tiled_knn_unit_gpu(device_id_, blas, S_f32.data(), C, 3, k_wide,
                                         /*sort_ascending=*/false);
  cublasDestroy(blas);

  const float inv_k = 1.0f / static_cast<float>(k_strict);
  for (int i = 0; i < C; ++i) {
    const int32_t* hd_begin = hd_knn.data() + static_cast<std::size_t>(i) * k_strict;
    const int32_t* hd_end = hd_begin + k_strict;
    const int32_t* ld_row = ld_knn.data() + static_cast<std::size_t>(i) * k_wide;
    int hit_strict = 0;
    int hit_wide = 0;
    for (int j = 0; j < k_wide; ++j) {
      if (std::binary_search(hd_begin, hd_end, ld_row[j])) {
        ++hit_wide;
        if (j < k_strict) ++hit_strict;
      }
    }
    out_fid[static_cast<std::size_t>(i)] = static_cast<float>(hit_strict) * inv_k;
    out_fid_wide[static_cast<std::size_t>(i)] = static_cast<float>(hit_wide) * inv_k;
  }
}

namespace {

// Pearson correlation between two equal-length double vectors (returns 0 if constant or len < 2).
double pearson_corr(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n < 2) return 0.0;
  double ma = 0.0, mb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    ma += a[i];
    mb += b[i];
  }
  ma /= static_cast<double>(n);
  mb /= static_cast<double>(n);
  double num = 0.0, da = 0.0, db = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double xa = a[i] - ma;
    const double xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  const double den = std::sqrt(da * db);
  return (den > 1e-12) ? std::clamp(num / den, -1.0, 1.0) : 0.0;
}

// Solves SPD system (A + lambda I) x = b via in-place Cholesky factorization (k x k, k <= 64).
bool solve_spd_cholesky(std::vector<double>& A, const std::vector<double>& b, int k,
                        double lambda, std::vector<double>& x_out) {
  x_out.assign(static_cast<std::size_t>(k), 0.0);
  if (k <= 0) return false;
  for (int i = 0; i < k; ++i) {
    A[static_cast<std::size_t>(i) * k + i] += lambda;
  }
  // L stored in lower triangle of A
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = A[static_cast<std::size_t>(i) * k + j];
      for (int p = 0; p < j; ++p) {
        sum -= A[static_cast<std::size_t>(i) * k + p] * A[static_cast<std::size_t>(j) * k + p];
      }
      if (i == j) {
        if (sum <= 1e-12) return false;
        A[static_cast<std::size_t>(i) * k + i] = std::sqrt(sum);
      } else {
        A[static_cast<std::size_t>(i) * k + j] = sum / A[static_cast<std::size_t>(j) * k + j];
      }
    }
  }
  // Forward substitution L y = b
  std::vector<double> y(static_cast<std::size_t>(k), 0.0);
  for (int i = 0; i < k; ++i) {
    double sum = b[static_cast<std::size_t>(i)];
    for (int p = 0; p < i; ++p) {
      sum -= A[static_cast<std::size_t>(i) * k + p] * y[static_cast<std::size_t>(p)];
    }
    y[static_cast<std::size_t>(i)] = sum / A[static_cast<std::size_t>(i) * k + i];
  }
  // Back substitution L^T x = y
  for (int i = k - 1; i >= 0; --i) {
    double sum = y[static_cast<std::size_t>(i)];
    for (int p = i + 1; p < k; ++p) {
      sum -= A[static_cast<std::size_t>(p) * k + i] * x_out[static_cast<std::size_t>(p)];
    }
    x_out[static_cast<std::size_t>(i)] = sum / A[static_cast<std::size_t>(i) * k + i];
  }
  return true;
}

inline double dot_rows_f64(const double* a, const double* b, int D) {
  double s = 0.0;
  for (int k = 0; k < D; ++k) s += a[k] * b[k];
  return s;
}

inline float sigmoid_f32(double x) {
  const double xc = std::clamp(x, -20.0, 20.0);
  return static_cast<float>(1.0 / (1.0 + std::exp(-xc)));
}

}  // namespace

void XenobraneMath::compute_sheaf_mating_honesty(
    const std::vector<ConceptMeta>& concepts,
    const std::vector<ModelConceptActivations>& models,
    const std::vector<int>& opt_idx,
    XbrnV2Bundle& bundle) {
  const int M = static_cast<int>(models.size());
  const int C = static_cast<int>(concepts.size());
  if (M <= 0 || C < 3 || static_cast<int>(bundle.members.size()) != M) return;

  bool any_operational = false;
  for (const auto& m : models) {
    if (m.has_operational_fibers()) {
      any_operational = true;
      break;
    }
  }
  if (!any_operational) return;

  bundle.brane_kind = "operational_sheaf";
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kLatScale = 0.46 * kPi;

  // Precompute 3D unit sphere coordinates for each concept on the bundle's map
  std::vector<std::array<double, 3>> sph_xyz(static_cast<std::size_t>(C));
  for (int i = 0; i < C; ++i) {
    const double lon_r = (i < static_cast<int>(bundle.lon.size()) ? bundle.lon[i] : 0.0f) * kPi;
    const double lat_r = (i < static_cast<int>(bundle.lat.size()) ? bundle.lat[i] : 0.0f) * kLatScale;
    const double cl = std::cos(lat_r);
    sph_xyz[static_cast<std::size_t>(i)] = {cl * std::cos(lon_r), cl * std::sin(lon_r), std::sin(lat_r)};
  }

  // Group concept indices by domain for within-domain relational triangle invariance
  std::unordered_map<int, std::vector<int>> dom_members;
  for (int i = 0; i < C; ++i) {
    dom_members[concepts[static_cast<std::size_t>(i)].domain_id].push_back(i);
  }

  // Prepare centered-unit [C, H] role matrices at each model's optimal operational depth
  struct ModelRoleMats {
    bool valid = false;
    int H = 0;
    std::vector<double> u_def;
    std::vector<double> u_edit;
    std::vector<double> u_gen;
    std::vector<double> u_op;
  };
  std::vector<ModelRoleMats> rmats(static_cast<std::size_t>(M));
  int valid_models = 0;

  for (int m = 0; m < M; ++m) {
    if (!models[m].has_operational_fibers()) continue;
    const int H = models[m].hidden_dim;
    const int T = static_cast<int>(models[m].tap_blocks.size());
    if (H <= 0 || T <= 0) continue;
    // Operational Potemkin lift & sheaf gluing emerge in mid-to-late semantic layers (>= 2/3 depth)
    const int base_d = (m < static_cast<int>(opt_idx.size())) ? opt_idx[m] : (T / 2);
    const int d = std::clamp(std::max(base_d, (T * 2) / 3), 0, T - 1);
    const std::size_t slice = static_cast<std::size_t>(C) * H;
    const std::size_t off = static_cast<std::size_t>(d) * slice;
    if (models[m].h_define_layers.size() < off + slice) continue;
    const bool has_edit = models[m].h_edit_layers.size() >= off + slice;
    const bool has_gen = models[m].h_generate_layers.size() >= off + slice;
    if (!has_edit && !has_gen) continue;

    auto& rm = rmats[static_cast<std::size_t>(m)];
    rm.valid = true;
    rm.H = H;
    rm.u_def = centered_unit_rows(models[m].h_define_layers.data() + off, C, H);

    if (models[m].h_layers.size() >= off + slice) {
      rm.u_op = centered_unit_rows(models[m].h_layers.data() + off, C, H);
    } else if (has_edit && has_gen) {
      std::vector<float> pooled(slice);
      const float* pe = models[m].h_edit_layers.data() + off;
      const float* pg = models[m].h_generate_layers.data() + off;
      for (std::size_t k = 0; k < slice; ++k) pooled[k] = 0.5f * (pe[k] + pg[k]);
      rm.u_op = centered_unit_rows(pooled.data(), C, H);
    } else if (has_edit) {
      rm.u_op = centered_unit_rows(models[m].h_edit_layers.data() + off, C, H);
    } else {
      rm.u_op = centered_unit_rows(models[m].h_generate_layers.data() + off, C, H);
    }

    rm.u_edit = has_edit ? centered_unit_rows(models[m].h_edit_layers.data() + off, C, H) : rm.u_op;
    rm.u_gen = has_gen ? centered_unit_rows(models[m].h_generate_layers.data() + off, C, H) : rm.u_op;
    ++valid_models;
  }
  if (valid_models == 0) return;

  // Determine a deterministic peer set N_c (size <= 32) per concept for fast O(C * k^3) Sheaf Gluing & LOFO Op-Xeno.
  // For C <= 64 (e.g. Potemkin 31), use all j != c so results match full-matrix ridge sheaf gluing identically.
  std::vector<std::vector<int>> sheaf_peers(static_cast<std::size_t>(C));
  const int k_sheaf_max = (C <= 64) ? (C - 1) : 32;
  for (int c = 0; c < C; ++c) {
    if (C <= 64) {
      sheaf_peers[static_cast<std::size_t>(c)].reserve(static_cast<std::size_t>(C - 1));
      for (int j = 0; j < C; ++j) {
        if (j != c) sheaf_peers[static_cast<std::size_t>(c)].push_back(j);
      }
    } else {
      // Top-32 peers in shared bundle.u_xeno space (fast, shared across models for LOFO Op-Xeno)
      const int K = static_cast<int>(bundle.k_dim);
      const float* uc = bundle.u_xeno.data() + static_cast<std::size_t>(c) * K;
      std::vector<std::pair<float, int>> scored;
      scored.reserve(static_cast<std::size_t>(C - 1));
      for (int j = 0; j < C; ++j) {
        if (j == c) continue;
        const float* uj = bundle.u_xeno.data() + static_cast<std::size_t>(j) * K;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += uc[k] * uj[k];
        scored.emplace_back(s, j);
      }
      std::nth_element(scored.begin(), scored.begin() + k_sheaf_max, scored.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      sheaf_peers[static_cast<std::size_t>(c)].reserve(static_cast<std::size_t>(k_sheaf_max));
      for (int p = 0; p < k_sheaf_max; ++p) {
        sheaf_peers[static_cast<std::size_t>(c)].push_back(scored[static_cast<std::size_t>(p)].second);
      }
    }
  }

  // Precompute per-model WITHIN-DOMAIN operational relational rows (strips domain-template confounds!)
  // for LOFO Op-Xeno alignment, plus domain-centered unit vectors for within-domain Sheaf Gluing.
  std::vector<std::vector<int>> rel_peers_by_c(static_cast<std::size_t>(C));
  for (int c = 0; c < C; ++c) {
    const auto& dlist = dom_members[concepts[static_cast<std::size_t>(c)].domain_id];
    if (dlist.size() >= 4) {
      const std::size_t step = std::max<std::size_t>(1, dlist.size() / 64);
      for (std::size_t idx = 0; idx < dlist.size(); idx += step) {
        if (dlist[idx] != c) rel_peers_by_c[static_cast<std::size_t>(c)].push_back(dlist[idx]);
      }
    } else {
      rel_peers_by_c[static_cast<std::size_t>(c)] = sheaf_peers[static_cast<std::size_t>(c)];
    }
  }

  std::vector<std::vector<std::vector<double>>> op_rel_rows(
      static_cast<std::size_t>(M), std::vector<std::vector<double>>(static_cast<std::size_t>(C)));
  for (int m = 0; m < M; ++m) {
    if (!rmats[static_cast<std::size_t>(m)].valid) continue;
    const auto& rm = rmats[static_cast<std::size_t>(m)];
    for (int c = 0; c < C; ++c) {
      const auto& peers = rel_peers_by_c[static_cast<std::size_t>(c)];
      auto& row = op_rel_rows[static_cast<std::size_t>(m)][static_cast<std::size_t>(c)];
      row.resize(peers.size());
      const double* u_c = rm.u_op.data() + static_cast<std::size_t>(c) * rm.H;
      for (std::size_t p = 0; p < peers.size(); ++p) {
        const double* u_j = rm.u_op.data() + static_cast<std::size_t>(peers[p]) * rm.H;
        row[p] = dot_rows_f64(u_c, u_j, rm.H);
      }
    }
  }

  // Compute per-model Mating Honesty components + Spherical Sheaf-Predicted Ghost coordinates
  for (int m = 0; m < M; ++m) {
    if (!rmats[static_cast<std::size_t>(m)].valid) continue;
    const auto& rm = rmats[static_cast<std::size_t>(m)];
    auto& mm = bundle.members[static_cast<std::size_t>(m)];
    mm.mating_honesty.assign(static_cast<std::size_t>(C), 0.5f);
    mm.anti_echo_lift.assign(static_cast<std::size_t>(C), 0.0f);
    mm.sheaf_gluing.assign(static_cast<std::size_t>(C), 0.0f);
    mm.op_xeno_alignment.assign(static_cast<std::size_t>(C), 0.0f);
    mm.rel_tri_invariance.assign(static_cast<std::size_t>(C), 0.0f);
    mm.sheaf_ghost_lon.assign(static_cast<std::size_t>(C), 0.0f);
    mm.sheaf_ghost_lat.assign(static_cast<std::size_t>(C), 0.0f);

    double sum_hon = 0.0, sum_ae = 0.0, sum_sg = 0.0, sum_ox = 0.0;
    for (int c = 0; c < C; ++c) {
      const double* u_def_c = rm.u_def.data() + static_cast<std::size_t>(c) * rm.H;
      const double* u_edit_c = rm.u_edit.data() + static_cast<std::size_t>(c) * rm.H;
      const double* u_gen_c = rm.u_gen.data() + static_cast<std::size_t>(c) * rm.H;
      const double* u_op_c = rm.u_op.data() + static_cast<std::size_t>(c) * rm.H;

      // 1. Anti-Echo Operational Lift: 1 - cos(define, op)
      const double cos_def_op = std::clamp(dot_rows_f64(u_def_c, u_op_c, rm.H), -1.0, 1.0);
      const double anti_echo = 1.0 - cos_def_op;

      // 2. Within-Domain Relational Triangle Invariance ({define, edit, generate})
      const auto& rel_peers = rel_peers_by_c[static_cast<std::size_t>(c)];
      std::vector<double> r_def(rel_peers.size()), r_edit(rel_peers.size()), r_gen(rel_peers.size());
      for (std::size_t p = 0; p < rel_peers.size(); ++p) {
        const int j = rel_peers[p];
        r_def[p] = dot_rows_f64(u_def_c, rm.u_def.data() + static_cast<std::size_t>(j) * rm.H, rm.H);
        r_edit[p] = dot_rows_f64(u_edit_c, rm.u_edit.data() + static_cast<std::size_t>(j) * rm.H, rm.H);
        r_gen[p] = dot_rows_f64(u_gen_c, rm.u_gen.data() + static_cast<std::size_t>(j) * rm.H, rm.H);
      }
      const double rel_tri =
          (pearson_corr(r_def, r_edit) + pearson_corr(r_def, r_gen) + pearson_corr(r_edit, r_gen)) / 3.0;

      // 3. Sheaf Gluing Consistency: solve (S_def[N_c, N_c] + 0.15 I) w = S_def[N_c, c]
      const auto& peers = sheaf_peers[static_cast<std::size_t>(c)];
      const int kp = static_cast<int>(peers.size());
      std::vector<double> G(static_cast<std::size_t>(kp) * kp, 0.0);
      std::vector<double> rhs(static_cast<std::size_t>(kp), 0.0);
      for (int a = 0; a < kp; ++a) {
        const double* ua = rm.u_def.data() + static_cast<std::size_t>(peers[static_cast<std::size_t>(a)]) * rm.H;
        rhs[static_cast<std::size_t>(a)] = dot_rows_f64(ua, u_def_c, rm.H);
        G[static_cast<std::size_t>(a) * kp + a] = 1.0;
        for (int b = a + 1; b < kp; ++b) {
          const double* ub = rm.u_def.data() + static_cast<std::size_t>(peers[static_cast<std::size_t>(b)]) * rm.H;
          const double v = dot_rows_f64(ua, ub, rm.H);
          G[static_cast<std::size_t>(a) * kp + b] = v;
          G[static_cast<std::size_t>(b) * kp + a] = v;
        }
      }
      std::vector<double> w;
      solve_spd_cholesky(G, rhs, kp, 0.15, w);

      std::vector<double> pred_op(static_cast<std::size_t>(rm.H), 0.0);
      for (int a = 0; a < kp; ++a) {
        const double wa = w[static_cast<std::size_t>(a)];
        const double* uop_a = rm.u_op.data() + static_cast<std::size_t>(peers[static_cast<std::size_t>(a)]) * rm.H;
        for (int k = 0; k < rm.H; ++k) pred_op[static_cast<std::size_t>(k)] += wa * uop_a[k];
      }
      double pn2 = 0.0;
      for (double v : pred_op) pn2 += v * v;
      const double pinv = 1.0 / std::max(std::sqrt(pn2), 1e-12);
      for (double& v : pred_op) v *= pinv;
      const double sheaf_glue = std::clamp(dot_rows_f64(pred_op.data(), u_op_c, rm.H), -1.0, 1.0);

      // Sheaf-Predicted Ghost Position on the spherical atlas:
      // Softmax over top-6 operational matches of pred_op in {c} U N_c -> weighted spherical barycenter.
      // When sheaf_glue is high, pred_op matches c itself -> zero tear; when fractured, ghost pulls
      // directly toward the mismatched operational concepts predicted by the declarative sheaf!
      std::vector<std::pair<double, int>> ghost_cands;
      ghost_cands.reserve(static_cast<std::size_t>(kp + 1));
      ghost_cands.emplace_back(sheaf_glue, c);
      for (int a = 0; a < kp; ++a) {
        const int j = peers[static_cast<std::size_t>(a)];
        const double* uop_j = rm.u_op.data() + static_cast<std::size_t>(j) * rm.H;
        ghost_cands.emplace_back(dot_rows_f64(pred_op.data(), uop_j, rm.H), j);
      }
      const int top_g = std::min<int>(6, static_cast<int>(ghost_cands.size()));
      std::partial_sort(ghost_cands.begin(), ghost_cands.begin() + top_g, ghost_cands.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      const double max_s = ghost_cands[0].first;
      constexpr double kTemp = 0.08;
      double gx = 0.0, gy = 0.0, gz = 0.0, wsum = 0.0;
      for (int gi = 0; gi < top_g; ++gi) {
        const double ew = std::exp((ghost_cands[static_cast<std::size_t>(gi)].first - max_s) / kTemp);
        const auto& p3 = sph_xyz[static_cast<std::size_t>(ghost_cands[static_cast<std::size_t>(gi)].second)];
        gx += ew * p3[0];
        gy += ew * p3[1];
        gz += ew * p3[2];
        wsum += ew;
      }
      const double gn = std::max(std::sqrt(gx * gx + gy * gy + gz * gz), 1e-12);
      const float g_lon = static_cast<float>(std::atan2(gy / gn, gx / gn) / kPi);
      const float g_lat = std::clamp(
          static_cast<float>(std::asin(std::clamp(gz / gn, -1.0, 1.0)) / kLatScale), -1.0f, 1.0f);

      // 4. LOFO Within-Domain Operational Xenobrane Alignment (falls back to rel_tri when single-model)
      double op_xeno = rel_tri;
      if (valid_models >= 2) {
        std::vector<double> mean_other(rel_peers.size(), 0.0);
        int cnt_other = 0;
        for (int o = 0; o < M; ++o) {
          if (o == m || !rmats[static_cast<std::size_t>(o)].valid) continue;
          const auto& orow = op_rel_rows[static_cast<std::size_t>(o)][static_cast<std::size_t>(c)];
          for (std::size_t p = 0; p < rel_peers.size(); ++p) mean_other[p] += orow[p];
          ++cnt_other;
        }
        if (cnt_other > 0) {
          const double inv_o = 1.0 / static_cast<double>(cnt_other);
          for (double& v : mean_other) v *= inv_o;
          op_xeno = pearson_corr(op_rel_rows[static_cast<std::size_t>(m)][static_cast<std::size_t>(c)],
                                 mean_other);
        }
      }

      // Zero-fitting calibrated composite Mating Honesty in (0, 1) using empirical reference centers/scales
      // preserving both within-model Potemkin ranking and cross-model competence ordering.
      const double z_ae = (anti_echo - 0.75) / 0.25;
      const double z_rt = (rel_tri - 0.35) / 0.22;
      const double z_sg = (sheaf_glue - 0.55) / 0.20;
      const double z_ox = (op_xeno - 0.60) / 0.22;
      const double z_comp = 0.30 * z_ae + 0.25 * z_rt + 0.20 * z_sg + 0.25 * z_ox;
      const float honesty = sigmoid_f32(z_comp);

      mm.anti_echo_lift[static_cast<std::size_t>(c)] = static_cast<float>(anti_echo);
      mm.rel_tri_invariance[static_cast<std::size_t>(c)] = static_cast<float>(rel_tri);
      mm.sheaf_gluing[static_cast<std::size_t>(c)] = static_cast<float>(sheaf_glue);
      mm.op_xeno_alignment[static_cast<std::size_t>(c)] = static_cast<float>(op_xeno);
      mm.mating_honesty[static_cast<std::size_t>(c)] = honesty;
      mm.sheaf_ghost_lon[static_cast<std::size_t>(c)] = g_lon;
      mm.sheaf_ghost_lat[static_cast<std::size_t>(c)] = g_lat;

      sum_hon += static_cast<double>(honesty);
      sum_ae += anti_echo;
      sum_sg += sheaf_glue;
      sum_ox += op_xeno;
    }

    const double inv_c = 1.0 / static_cast<double>(C);
    mm.mean_mating_honesty = static_cast<float>(sum_hon * inv_c);
    mm.mean_anti_echo_lift = static_cast<float>(sum_ae * inv_c);
    mm.mean_sheaf_gluing = static_cast<float>(sum_sg * inv_c);
    mm.mean_op_xeno_alignment = static_cast<float>(sum_ox * inv_c);
  }

  // Aggregate consensus per-concept Mating Honesty & circular-mean Sheaf Ghost across valid members
  bundle.mating_honesty.assign(static_cast<std::size_t>(C), 0.0f);
  bundle.anti_echo_lift.assign(static_cast<std::size_t>(C), 0.0f);
  bundle.sheaf_gluing.assign(static_cast<std::size_t>(C), 0.0f);
  bundle.op_xeno_alignment.assign(static_cast<std::size_t>(C), 0.0f);
  bundle.rel_tri_invariance.assign(static_cast<std::size_t>(C), 0.0f);
  bundle.sheaf_ghost_lon.assign(static_cast<std::size_t>(C), 0.0f);
  bundle.sheaf_ghost_lat.assign(static_cast<std::size_t>(C), 0.0f);

  double b_hon = 0.0, b_ae = 0.0, b_sg = 0.0, b_ox = 0.0;
  for (int c = 0; c < C; ++c) {
    double s_hon = 0.0, s_ae = 0.0, s_sg = 0.0, s_ox = 0.0, s_rt = 0.0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    int cnt = 0;
    for (int m = 0; m < M; ++m) {
      if (!rmats[static_cast<std::size_t>(m)].valid) continue;
      const auto& mm = bundle.members[static_cast<std::size_t>(m)];
      s_hon += mm.mating_honesty[static_cast<std::size_t>(c)];
      s_ae += mm.anti_echo_lift[static_cast<std::size_t>(c)];
      s_sg += mm.sheaf_gluing[static_cast<std::size_t>(c)];
      s_ox += mm.op_xeno_alignment[static_cast<std::size_t>(c)];
      s_rt += mm.rel_tri_invariance[static_cast<std::size_t>(c)];
      const double lon_r = mm.sheaf_ghost_lon[static_cast<std::size_t>(c)] * kPi;
      const double lat_r = mm.sheaf_ghost_lat[static_cast<std::size_t>(c)] * kLatScale;
      const double cl = std::cos(lat_r);
      gx += cl * std::cos(lon_r);
      gy += cl * std::sin(lon_r);
      gz += std::sin(lat_r);
      ++cnt;
    }
    if (cnt > 0) {
      const double inv = 1.0 / static_cast<double>(cnt);
      bundle.mating_honesty[static_cast<std::size_t>(c)] = static_cast<float>(s_hon * inv);
      bundle.anti_echo_lift[static_cast<std::size_t>(c)] = static_cast<float>(s_ae * inv);
      bundle.sheaf_gluing[static_cast<std::size_t>(c)] = static_cast<float>(s_sg * inv);
      bundle.op_xeno_alignment[static_cast<std::size_t>(c)] = static_cast<float>(s_ox * inv);
      bundle.rel_tri_invariance[static_cast<std::size_t>(c)] = static_cast<float>(s_rt * inv);
      const double gn = std::max(std::sqrt(gx * gx + gy * gy + gz * gz), 1e-12);
      bundle.sheaf_ghost_lon[static_cast<std::size_t>(c)] =
          static_cast<float>(std::atan2(gy / gn, gx / gn) / kPi);
      bundle.sheaf_ghost_lat[static_cast<std::size_t>(c)] = std::clamp(
          static_cast<float>(std::asin(std::clamp(gz / gn, -1.0, 1.0)) / kLatScale), -1.0f, 1.0f);
      b_hon += s_hon * inv;
      b_ae += s_ae * inv;
      b_sg += s_sg * inv;
      b_ox += s_ox * inv;
    }
  }
  const double inv_c = 1.0 / static_cast<double>(C);
  bundle.mean_mating_honesty = static_cast<float>(b_hon * inv_c);
  bundle.mean_anti_echo_lift = static_cast<float>(b_ae * inv_c);
  bundle.mean_sheaf_gluing = static_cast<float>(b_sg * inv_c);
  bundle.mean_op_xeno_alignment = static_cast<float>(b_ox * inv_c);
}

XbrnV2Bundle XenobraneMath::build_consensus(
    const std::string& bundle_id, const std::string& name, const std::string& probe_bank_name,
    const std::vector<DomainMeta>& domains, const std::vector<ConceptMeta>& concepts,
    const std::vector<ModelConceptActivations>& models_in, int k_dim, int procrustes_iters,
    std::function<void(double, const std::string&)> progress) const {
  if (models_in.empty()) throw std::runtime_error("Xenobrane build requires at least 1 model");
  const int M = static_cast<int>(models_in.size());
  const int C = static_cast<int>(concepts.size());
  const int K = resolve_k_dim(k_dim, C);

  // If a caller supplied 3-role operational fibers (h_define / h_edit / h_generate) without
  // pre-populating h_layers, automatically pool (edit + generate) into h_layers so LOFO,
  // Generalized Procrustes, and Plato's Key W_PK all fit directly on operational fibers!
  std::vector<std::vector<float>> synthesized_op_layers(static_cast<std::size_t>(M));
  auto get_primary_layers = [&](int m) -> const float* {
    if (!models_in[m].h_layers.empty()) return models_in[m].h_layers.data();
    return synthesized_op_layers[static_cast<std::size_t>(m)].data();
  };
  for (int m = 0; m < M; ++m) {
    if (models_in[m].h_layers.empty() && models_in[m].has_operational_fibers()) {
      const bool he = !models_in[m].h_edit_layers.empty();
      const bool hg = !models_in[m].h_generate_layers.empty();
      if (he && hg && models_in[m].h_edit_layers.size() == models_in[m].h_generate_layers.size()) {
        auto& dst = synthesized_op_layers[static_cast<std::size_t>(m)];
        dst.resize(models_in[m].h_edit_layers.size());
        for (std::size_t i = 0; i < dst.size(); ++i) {
          dst[i] = 0.5f * (models_in[m].h_edit_layers[i] + models_in[m].h_generate_layers[i]);
        }
      } else if (he) {
        synthesized_op_layers[static_cast<std::size_t>(m)] = models_in[m].h_edit_layers;
      } else if (hg) {
        synthesized_op_layers[static_cast<std::size_t>(m)] = models_in[m].h_generate_layers;
      }
    }
  }
  const auto& models = models_in;

  const int k_nn = (C >= 60) ? std::min(25, C - 1) : std::max(3, C / 4);

  // Precompute exact GPU-accelerated top-25 neighbor tables ONCE per (model, depth)
  // (1 MB per layer instead of 13+ GB FP64 all_U, and < 1s total for C = 10,000!).
  if (progress) progress(0.05, "Precomputing GPU top-25 neighbor graphs across all depths");
  std::vector<std::vector<std::vector<int32_t>>> all_knn(M);
  if (M >= 2) {
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    cublasHandle_t knn_blas = nullptr;
    AB_CUBLAS_CHECK(cublasCreate(&knn_blas));
    for (int m = 0; m < M; ++m) {
      const int T = static_cast<int>(models[m].tap_blocks.size());
      const int H = models[m].hidden_dim;
      all_knn[m].resize(T);
      for (int d = 0; d < T; ++d) {
        const float* ptr = get_primary_layers(m) + static_cast<std::size_t>(d) * C * H;
        all_knn[m][d] = precompute_knn_gpu(device_id_, knn_blas, ptr, C, H, k_nn);
      }
      if (progress) {
        progress(0.05 + 0.20 * (static_cast<double>(m + 1) / M),
                 "Precomputed GPU kNN graphs for " + models[m].display_name);
      }
    }
    cublasDestroy(knn_blas);
  }

  // 2-pass Leave-One-Family-Out (LOFO) optimal depth selection (O(C * k) per pair!)
  if (progress) progress(0.28, "Running 2-pass LOFO optimal depth sweep");
  std::vector<int> opt_idx(M, 0);
  for (int m = 0; m < M; ++m) opt_idx[m] = static_cast<int>(models[m].tap_blocks.size()) / 2;

  std::vector<float> best_lofo(M, 0.0f);
  if (M >= 2) {
    for (int pass = 0; pass < 2; ++pass) {
      for (int m = 0; m < M; ++m) {
        const int T = static_cast<int>(models[m].tap_blocks.size());
        double best_sc = -1.0;
        int best_d = opt_idx[m];
        for (int d = 0; d < T; ++d) {
          double sum = 0.0;
          for (int o = 0; o < M; ++o) {
            if (o == m) continue;
            sum += mutual_knn_from_sorted(all_knn[m][d], all_knn[o][opt_idx[o]], C, k_nn);
          }
          const double sc = sum / static_cast<double>(M - 1);
          if (sc > best_sc) {
            best_sc = sc;
            best_d = d;
          }
        }
        opt_idx[m] = best_d;
        best_lofo[m] = static_cast<float>(best_sc);
      }
    }
  }

  // Keep centered-unit FP64 matrices ONLY for each model's single optimal depth (8x less RAM!)
  std::vector<std::vector<double>> opt_U(M);
  for (int m = 0; m < M; ++m) {
    const int H = models[m].hidden_dim;
    const float* ptr = get_primary_layers(m) + static_cast<std::size_t>(opt_idx[m]) * C * H;
    opt_U[m] = centered_unit_rows(ptr, C, H);
  }

  // Top-K PCs + Generalized Orthogonal Procrustes consensus
  if (progress) progress(0.45, "Computing GPU thin SVD & Generalized Orthogonal Procrustes");
  std::vector<std::vector<double>> z_list(M);
  std::vector<float> member_var_cap(M, 0.0f);
  std::vector<float> member_eff_rank(M, 0.0f);
  for (int m = 0; m < M; ++m) {
    const int H = models[m].hidden_dim;
    const float* ptr = get_primary_layers(m) + static_cast<std::size_t>(opt_idx[m]) * C * H;
    z_list[m] = top_k_pcs(ptr, C, H, K, &member_var_cap[m], &member_eff_rank[m]);
  }
  std::vector<double> consensus_f64;
  std::vector<std::vector<double>> aligned_f64;
  generalized_procrustes(z_list, C, K, procrustes_iters, consensus_f64, aligned_f64);
  const auto u_xeno_f64 = centered_unit_rows_f64(consensus_f64.data(), C, K);

  XbrnV2Bundle bundle;
  bundle.version = 2;
  bundle.bundle_id = bundle_id;
  bundle.name = name;
  bundle.probe_bank_name = probe_bank_name;
  bundle.concept_count = static_cast<uint32_t>(C);
  bundle.k_dim = static_cast<uint32_t>(K);
  bundle.domains = domains;
  bundle.concepts = concepts;
  bundle.u_xeno.assign(u_xeno_f64.begin(), u_xeno_f64.end());
  compute_spherical_map(bundle.u_xeno.data(), C, K, bundle.lon, bundle.lat, bundle.canopy_h);

  // Per-point GPU 15-NN strict & 150-NN wide spherical layout fidelity
  if (progress) progress(0.58, "Computing GPU 15-NN & 150-NN spherical layout fidelity");
  compute_layout_fidelity(bundle.u_xeno.data(), C, K, bundle.lon.data(), bundle.lat.data(),
                          bundle.layout_fidelity, bundle.layout_fidelity_wide, 15);
  if (!bundle.layout_fidelity.empty()) {
    double s_fid = 0.0, s_wide = 0.0;
    for (std::size_t i = 0; i < bundle.layout_fidelity.size(); ++i) {
      s_fid += static_cast<double>(bundle.layout_fidelity[i]);
      s_wide += static_cast<double>(bundle.layout_fidelity_wide[i]);
    }
    const double inv_c = 1.0 / static_cast<double>(bundle.layout_fidelity.size());
    bundle.mean_layout_fidelity = static_cast<float>(s_fid * inv_c);
    bundle.mean_layout_fidelity_wide = static_cast<float>(s_wide * inv_c);
  }

  // Compute circular mean (lon, lat) centroids for every domain so domain labels land on their continents
  if (!bundle.domains.empty()) {
    const std::size_t D = bundle.domains.size();
    std::vector<double> sx(D, 0.0), sy(D, 0.0), slat(D, 0.0);
    std::vector<int> cnt(D, 0);
    constexpr double kPi = 3.14159265358979323846;
    for (int i = 0; i < C; ++i) {
      const int di = bundle.concepts[i].domain_id;
      if (di < 0 || static_cast<std::size_t>(di) >= D) continue;
      const double ang = static_cast<double>(bundle.lon[i]) * kPi;
      sx[di] += std::cos(ang);
      sy[di] += std::sin(ang);
      slat[di] += static_cast<double>(bundle.lat[i]);
      cnt[di] += 1;
    }
    for (std::size_t di = 0; di < D; ++di) {
      if (cnt[di] > 0) {
        bundle.domains[di].lon = static_cast<float>(std::atan2(sy[di], sx[di]) / kPi);
        bundle.domains[di].lat = static_cast<float>(slat[di] / static_cast<double>(cnt[di]));
      }
    }
  }

  // Pairwise M x M Mutual-25NN and Linear CKA matrices
  if (progress) progress(0.65, "Computing M x M Mutual-25NN & O(D^2) Linear CKA Grand Matrix");
  bundle.mnn25_matrix.assign(static_cast<std::size_t>(M) * M, 1.0f);
  bundle.cka_matrix.assign(static_cast<std::size_t>(M) * M, 1.0f);
  for (int i = 0; i < M; ++i) {
    for (int j = i + 1; j < M; ++j) {
      const float mnn = static_cast<float>(
          mutual_knn_from_sorted(all_knn[i][opt_idx[i]], all_knn[j][opt_idx[j]], C, k_nn));
      const float cka = static_cast<float>(linear_cka(
          opt_U[i].data(), C, models[i].hidden_dim,
          opt_U[j].data(), models[j].hidden_dim));
      bundle.mnn25_matrix[i * M + j] = bundle.mnn25_matrix[j * M + i] = mnn;
      bundle.cka_matrix[i * M + j] = bundle.cka_matrix[j * M + i] = cka;
    }
  }
  all_knn.clear();
  all_knn.shrink_to_fit();

  // Fit per-depth Plato's Key operators W_PK and ridge pseudoinverses W_PK^+ for every member
  bundle.members.resize(M);
  for (int m = 0; m < M; ++m) {
    if (progress) {
      progress(0.70 + 0.28 * (static_cast<double>(m) / M),
               "Fitting Plato's Key & W_PK+ for " + models[m].display_name);
    }
    auto& mm = bundle.members[m];
    const int T = static_cast<int>(models[m].tap_blocks.size());
    const int H = models[m].hidden_dim;
    mm.model_id = models[m].model_id;
    mm.display_name = models[m].display_name;
    mm.theme_hex = models[m].theme_hex;
    mm.hidden_dim = H;
    mm.num_taps = T;
    mm.optimal_tap_index = opt_idx[m];
    mm.lofo_mnn25 = best_lofo[m];
    mm.consensus_cka = static_cast<float>(
        linear_cka(opt_U[m].data(), C, H, u_xeno_f64.data(), K));
    mm.variance_captured = member_var_cap[m];
    mm.effective_rank = member_eff_rank[m];
    mm.tap_blocks = models[m].tap_blocks;
    mm.tap_labels = models[m].tap_labels;
    mm.probe_cos.resize(T);
    mm.mu_x.resize(static_cast<std::size_t>(T) * H);
    mm.w_pk.resize(static_cast<std::size_t>(T) * H * K);
    mm.w_pk_pinv.resize(static_cast<std::size_t>(T) * K * H);
    mm.mu_t.resize(static_cast<std::size_t>(T) * K);

    const auto u_al = centered_unit_rows_f64(aligned_f64[m].data(), C, K);
    mm.u_aligned.assign(u_al.begin(), u_al.end());

    for (int d = 0; d < T; ++d) {
      const float* ptr = get_primary_layers(m) + static_cast<std::size_t>(d) * C * H;
      const auto fit = fit_platos_key(ptr, C, H, u_xeno_f64.data(), K);
      mm.probe_cos[d] = fit.mean_cos;
      std::copy(fit.mu_x.begin(), fit.mu_x.end(), mm.mu_x.begin() + static_cast<std::size_t>(d) * H);
      std::copy(fit.w_pk.begin(), fit.w_pk.end(),
                mm.w_pk.begin() + static_cast<std::size_t>(d) * H * K);
      std::copy(fit.w_pk_pinv.begin(), fit.w_pk_pinv.end(),
                mm.w_pk_pinv.begin() + static_cast<std::size_t>(d) * K * H);
      std::copy(fit.mu_t.begin(), fit.mu_t.end(), mm.mu_t.begin() + static_cast<std::size_t>(d) * K);
    }
  }

  // Compute label-free Operational Sheafbrane Mating Honesty & Sheaf Ghost Tear Vectors
  // whenever 3-role operational fibers (define / edit / generate) are present.
  bool any_op = false;
  for (const auto& m : models) {
    if (m.has_operational_fibers()) {
      any_op = true;
      break;
    }
  }
  if (any_op) {
    if (progress) progress(0.96, "Computing Operational Sheafbrane Mating Honesty & Tear Vectors");
    compute_sheaf_mating_honesty(concepts, models, opt_idx, bundle);
  }

  if (progress) progress(1.0, "Xenobrane consensus complete");
  return bundle;
}

XbrnV1Pack XenobraneMath::extract_v1_pack(const XbrnV2Bundle& bundle, int member_index) {
  const auto& mm = bundle.members.at(static_cast<std::size_t>(member_index));
  XbrnV1Pack p;
  p.version = 1;
  p.concept_count = bundle.concept_count;
  p.k_dim = bundle.k_dim;
  p.num_taps = static_cast<uint32_t>(mm.num_taps);
  p.hidden_dim = static_cast<uint32_t>(mm.hidden_dim);
  p.flags = 1u;  // live fit
  p.fam_tag = mm.display_name;
  p.mode = bundle.name;
  p.tap_blocks = mm.tap_blocks;
  p.tap_labels = mm.tap_labels;
  p.probe_cos = mm.probe_cos;
  p.lon = bundle.lon;
  p.lat = bundle.lat;
  p.canopy_h = bundle.canopy_h;
  p.u_xeno = bundle.u_xeno;
  p.mu_x = mm.mu_x;
  p.w_pk = mm.w_pk;
  p.mu_t = mm.mu_t;
  p.domains = bundle.domains;
  p.concepts = bundle.concepts;
  p.layout_fidelity = bundle.layout_fidelity;
  p.layout_fidelity_wide = bundle.layout_fidelity_wide;
  p.mean_layout_fidelity = bundle.mean_layout_fidelity;
  p.mean_layout_fidelity_wide = bundle.mean_layout_fidelity_wide;
  p.variance_captured = mm.variance_captured;
  p.effective_rank = mm.effective_rank;
  p.brane_kind = bundle.brane_kind;
  if (!mm.mating_honesty.empty()) {
    p.mating_honesty = mm.mating_honesty;
    p.anti_echo_lift = mm.anti_echo_lift;
    p.sheaf_gluing = mm.sheaf_gluing;
    p.op_xeno_alignment = mm.op_xeno_alignment;
    p.rel_tri_invariance = mm.rel_tri_invariance;
    p.sheaf_ghost_lon = mm.sheaf_ghost_lon;
    p.sheaf_ghost_lat = mm.sheaf_ghost_lat;
    p.mean_mating_honesty = mm.mean_mating_honesty;
    p.mean_anti_echo_lift = mm.mean_anti_echo_lift;
    p.mean_sheaf_gluing = mm.mean_sheaf_gluing;
    p.mean_op_xeno_alignment = mm.mean_op_xeno_alignment;
  } else if (!bundle.mating_honesty.empty()) {
    p.mating_honesty = bundle.mating_honesty;
    p.anti_echo_lift = bundle.anti_echo_lift;
    p.sheaf_gluing = bundle.sheaf_gluing;
    p.op_xeno_alignment = bundle.op_xeno_alignment;
    p.rel_tri_invariance = bundle.rel_tri_invariance;
    p.sheaf_ghost_lon = bundle.sheaf_ghost_lon;
    p.sheaf_ghost_lat = bundle.sheaf_ghost_lat;
    p.mean_mating_honesty = bundle.mean_mating_honesty;
    p.mean_anti_echo_lift = bundle.mean_anti_echo_lift;
    p.mean_sheaf_gluing = bundle.mean_sheaf_gluing;
    p.mean_op_xeno_alignment = bundle.mean_op_xeno_alignment;
  }
  return p;
}

namespace {

BraneProjection project_residual_impl(int H, int num_taps, int K,
                                      const std::vector<float>& mu_x_all,
                                      const std::vector<float>& w_pk_all,
                                      const std::vector<float>& mu_t_all,
                                      int depth_idx, const float* h_f32) {
  BraneProjection res;
  res.z_unit.assign(static_cast<std::size_t>(std::max(0, K)), 0.0f);
  if (H <= 0 || K <= 0 || num_taps <= 0 || !h_f32) return res;

  const int d = std::clamp(depth_idx, 0, std::max(0, num_taps - 1));
  const std::size_t mu_x_off = static_cast<std::size_t>(d) * H;
  const std::size_t w_pk_off = static_cast<std::size_t>(d) * H * K;
  const std::size_t mu_t_off = static_cast<std::size_t>(d) * K;
  if (mu_x_off + H > mu_x_all.size() || w_pk_off + static_cast<std::size_t>(H) * K > w_pk_all.size() ||
      mu_t_off + K > mu_t_all.size()) {
    return res;
  }

  std::vector<double> u(static_cast<std::size_t>(H));
  double s2 = 0.0;
  for (int i = 0; i < H; ++i) {
    const double v = std::isfinite(h_f32[i]) ? static_cast<double>(h_f32[i]) : 0.0;
    u[static_cast<std::size_t>(i)] = v;
    s2 += v * v;
  }
  const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
  const float* mu_x = mu_x_all.data() + mu_x_off;
  double total_norm_sq = 0.0;
  for (int i = 0; i < H; ++i) {
    const double c = u[static_cast<std::size_t>(i)] * inv - static_cast<double>(mu_x[i]);
    u[static_cast<std::size_t>(i)] = c;
    total_norm_sq += c * c;
  }

  const float* w_pk = w_pk_all.data() + w_pk_off;
  const float* mu_t = mu_t_all.data() + mu_t_off;
  double proj_norm_sq = 0.0;
  double zn2 = 0.0;
  for (int k = 0; k < K; ++k) {
    double z_raw = 0.0;
    for (int i = 0; i < H; ++i) {
      z_raw += u[static_cast<std::size_t>(i)] *
               static_cast<double>(w_pk[static_cast<std::size_t>(i) * K + k]);
    }
    proj_norm_sq += z_raw * z_raw;
    const double z_val = static_cast<double>(mu_t[k]) + z_raw;
    res.z_unit[static_cast<std::size_t>(k)] = static_cast<float>(z_val);
    zn2 += z_val * z_val;
  }
  const double zinv = 1.0 / std::max(std::sqrt(zn2), 1e-8);
  for (float& v : res.z_unit) v = static_cast<float>(static_cast<double>(v) * zinv);

  const double explained = std::clamp(proj_norm_sq / std::max(total_norm_sq, 1e-12), 0.0, 1.0);
  res.brane_explained_var = static_cast<float>(explained);
  res.out_of_brane_ratio = static_cast<float>(std::sqrt(std::max(0.0, 1.0 - explained)));
  return res;
}

}  // namespace

BraneProjection XenobraneMath::project_residual_full(const XenobraneMemberModel& member,
                                                     int depth_idx, const float* h_f32, int K) {
  return project_residual_impl(member.hidden_dim, member.num_taps, K,
                               member.mu_x, member.w_pk, member.mu_t, depth_idx, h_f32);
}

BraneProjection XenobraneMath::project_residual_full(const XbrnV1Pack& pack, int depth_idx,
                                                     const float* h_f32) {
  return project_residual_impl(static_cast<int>(pack.hidden_dim), static_cast<int>(pack.num_taps),
                               static_cast<int>(pack.k_dim), pack.mu_x, pack.w_pk, pack.mu_t,
                               depth_idx, h_f32);
}

std::vector<float> XenobraneMath::project_residual(const XenobraneMemberModel& member,
                                                   int depth_idx, const float* h_f32, int K) {
  return project_residual_full(member, depth_idx, h_f32, K).z_unit;
}

SculptLockSpec XenobraneMath::lift_pin_to_model(const XbrnV2Bundle& bundle,
                                                const XenobraneMemberModel& member,
                                                const XenobranePin& pin,
                                                int layer_start_override, int layer_end_override,
                                                bool refine_exact_on_load) {
  const int K = static_cast<int>(bundle.k_dim);
  const int H = member.hidden_dim;
  const int d = std::clamp(member.optimal_tap_index, 0, std::max(0, member.num_taps - 1));

  std::vector<float> z_dir(K, 0.0f);
  if (pin.custom_z.size() == static_cast<std::size_t>(K)) {
    z_dir = pin.custom_z;
  } else if (pin.custom_z64.size() == static_cast<std::size_t>(K)) {
    z_dir = pin.custom_z64;
  } else if (pin.concept_id >= 0 && static_cast<uint32_t>(pin.concept_id) < bundle.concept_count) {
    const float* u = bundle.u_xeno.data() + static_cast<std::size_t>(pin.concept_id) * K;
    const float* mu_t = member.mu_t.data() + static_cast<std::size_t>(d) * K;
    for (int k = 0; k < K; ++k) z_dir[k] = u[k] - mu_t[k];
  } else {
    throw std::runtime_error(
        "XenobranePin must provide a valid concept_id or custom_z matching k_dim=" +
        std::to_string(K));
  }

  // Lift via ridge pseudoinverse: v_H = z_dir @ W_PK^+ ([K] @ [K, H] -> [H])
  const float* pinv = member.w_pk_pinv.data() + static_cast<std::size_t>(d) * K * H;
  std::vector<float> dir(H, 0.0f);
  double n2 = 0.0;
  for (int i = 0; i < H; ++i) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
      acc += static_cast<double>(z_dir[k]) * pinv[static_cast<std::size_t>(k) * H + i];
    }
    dir[i] = static_cast<float>(acc);
    n2 += acc * acc;
  }
  const float inv = static_cast<float>(1.0 / std::max(std::sqrt(n2), 1e-8));
  for (float& v : dir) v *= inv;

  const int opt_blk = (d < static_cast<int>(member.tap_blocks.size())) ? member.tap_blocks[d] : 0;
  SculptLockSpec lock;
  lock.id = "xeno_" + bundle.bundle_id + "_" + std::to_string(pin.concept_id);
  lock.label = pin.label.empty() && pin.concept_id >= 0 &&
                       pin.concept_id < static_cast<int>(bundle.concepts.size())
                   ? bundle.concepts[pin.concept_id].name
                   : pin.label;
  lock.concept_id = pin.concept_id;
  lock.direction = std::move(dir);
  lock.strength = std::fabs(pin.delta_beta);
  lock.directional_ablate = (pin.delta_beta < 0.0f);
  lock.layer_start = layer_start_override >= 0 ? layer_start_override : std::max(0, opt_blk - 4);
  lock.layer_end = layer_end_override >= 0 ? layer_end_override : (opt_blk + 8);
  lock.origin = "xenobrane:" + bundle.bundle_id;
  lock.pending_exact_refine = refine_exact_on_load;
  return lock;
}

void load_probe_bank_json(const std::filesystem::path& path, int max_concepts,
                          std::vector<DomainMeta>& out_domains,
                          std::vector<ConceptMeta>& out_concepts) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot open probe bank JSON: " + path.string());
  const auto j = nlohmann::json::parse(ifs);

  out_domains.clear();
  out_concepts.clear();
  std::unordered_map<std::string, int> dom_map;

  static constexpr const char* kPalette[20] = {
      "#38bdf8", "#f472b6", "#fbbf24", "#34d399", "#a78bfa",
      "#fb923c", "#2dd4bf", "#f87171", "#e879f9", "#818cf8",
      "#a3e635", "#22d3ee", "#facc15", "#c084fc", "#4ade80",
      "#f97316", "#60a5fa", "#fb7185", "#94a3b8", "#fcd34d"
  };

  if (j.contains("domains") && j["domains"].is_array()) {
    int idx = 0;
    for (const auto& d : j["domains"]) {
      DomainMeta dm;
      if (d.is_string()) {
        dm.name = d.get<std::string>();
        dm.color_hex = kPalette[idx % 20];
      } else {
        dm.name = d.value("name", d.value("n", "Domain " + std::to_string(idx)));
        dm.color_hex = d.value("color", d.value("c", std::string(kPalette[idx % 20])));
      }
      dom_map[dm.name] = idx++;
      out_domains.push_back(std::move(dm));
    }
  }

  const auto& carr = j.contains("concepts") ? j["concepts"] : j;
  int cid = 0;
  for (const auto& c : carr) {
    if (max_concepts > 0 && cid >= max_concepts) break;
    ConceptMeta cm;
    cm.id = cid++;
    cm.name = c.value("name", c.value("title", c.value("n", "Concept " + std::to_string(cm.id))));
    cm.full_name = c.value("full_name", c.value("fn", cm.name));
    cm.prompt = c.value("prompt", c.value("text", "Explain the concept of " + cm.full_name + "."));
    cm.is_xeno = (c.value("source_kind", "") == "xeno") || c.value("x", false);
    auto read_str_list = [](const nlohmann::json& obj, const char* key,
                            std::vector<std::string>& dst) {
      if (obj.contains(key) && obj[key].is_array()) {
        for (const auto& s : obj[key]) {
          if (s.is_string()) {
            const auto v = s.get<std::string>();
            if (!v.empty()) dst.push_back(v);
          }
        }
      }
    };
    read_str_list(c, "define_prompts", cm.define_prompts);
    read_str_list(c, "edit_prompts", cm.edit_prompts);
    read_str_list(c, "generate_prompts", cm.generate_prompts);
    if (c.contains("roles") && c["roles"].is_object()) {
      const auto& r = c["roles"];
      if (cm.define_prompts.empty()) read_str_list(r, "define", cm.define_prompts);
      if (cm.edit_prompts.empty()) read_str_list(r, "edit", cm.edit_prompts);
      if (cm.generate_prompts.empty()) read_str_list(r, "generate", cm.generate_prompts);
    }
    int explicit_dom_id = -1;
    if (c.contains("domain_id") && c["domain_id"].is_number_integer()) {
      explicit_dom_id = c["domain_id"].get<int>();
    } else if (c.contains("domain_idx") && c["domain_idx"].is_number_integer()) {
      explicit_dom_id = c["domain_idx"].get<int>();
    }
    const std::string c_dom_name =
        (c.contains("domain") && c["domain"].is_string()) ? c["domain"].get<std::string>() : "";
    const std::string c_color =
        (c.contains("color") && c["color"].is_string()) ? c["color"].get<std::string>() : "";

    if (explicit_dom_id >= 0) {
      cm.domain_id = explicit_dom_id;
      if (static_cast<std::size_t>(explicit_dom_id) >= out_domains.size()) {
        const std::size_t old_n = out_domains.size();
        out_domains.resize(static_cast<std::size_t>(explicit_dom_id + 1));
        for (std::size_t di = old_n; di < out_domains.size(); ++di) {
          out_domains[di] = DomainMeta{"Domain " + std::to_string(di), kPalette[di % 20], 0.0f, 0.0f};
        }
      }
      auto& dm = out_domains[static_cast<std::size_t>(explicit_dom_id)];
      if (!c_dom_name.empty() && (dm.name.empty() || dm.name.rfind("Domain ", 0) == 0)) {
        dm.name = c_dom_name;
        dom_map[c_dom_name] = explicit_dom_id;
      }
      if (!c_color.empty()) dm.color_hex = c_color;
    } else if (!c_dom_name.empty()) {
      auto it = dom_map.find(c_dom_name);
      if (it == dom_map.end()) {
        const int id = static_cast<int>(out_domains.size());
        dom_map[c_dom_name] = id;
        out_domains.push_back(DomainMeta{c_dom_name, c_color.empty() ? kPalette[id % 20] : c_color, 0.0f, 0.0f});
        cm.domain_id = id;
      } else {
        cm.domain_id = it->second;
      }
    }
    out_concepts.push_back(std::move(cm));
  }
}

}  // namespace autobrane
