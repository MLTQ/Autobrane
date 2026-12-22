#include "interp/nonverbal_engine.h"
#include "core/cuda_check.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace autobrane {

namespace {

bool can_use_cuda(int device_id) noexcept {
  if (device_id < 0) return false;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || device_id >= count) return false;
  return true;
}

template <typename T>
struct CudaBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  CudaBuf() = default;
  explicit CudaBuf(std::size_t n) { allocate(n); }
  ~CudaBuf() { reset(); }

  CudaBuf(const CudaBuf&) = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;

  void reset() noexcept {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }

  void allocate(std::size_t n) {
    reset();
    if (n == 0) return;
    AB_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    count = n;
  }

  void copy_from_host(const T* src, std::size_t n) {
    if (n == 0) return;
    AB_CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  }

  void copy_to_host(T* dst, std::size_t n) const {
    if (n == 0) return;
    AB_CUDA_CHECK(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

struct CublasGuard {
  cublasHandle_t handle = nullptr;
  CublasGuard() { AB_CUBLAS_CHECK(cublasCreate(&handle)); }
  ~CublasGuard() {
    if (handle) cublasDestroy(handle);
  }
  CublasGuard(const CublasGuard&) = delete;
  CublasGuard& operator=(const CublasGuard&) = delete;
};

// Row-major C[M, N] = A[M, K] @ B[K, N] (or transposed variants) via cuBLAS column-major identity.
void gpu_sgemm_rm(cublasHandle_t handle, bool transA, bool transB, int M, int N, int K,
                  const float* d_A, const float* d_B, float* d_C) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldb = transB ? K : N;
  const int lda = transA ? M : K;
  AB_CUBLAS_CHECK(cublasSgemm(handle, op_b, op_a, N, M, K, &alpha, d_B, ldb, d_A, lda, &beta, d_C, N));
}

// Coalesced per-coordinate mean squared energy: d_E[d] = (1/N) sum_{i=0..N-1} R[i, d]^2.
__global__ void coord_sq_energy_kernel(const float* __restrict__ R, double* __restrict__ E,
                                       int N, int H) {
  const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (d >= H) return;
  double acc = 0.0;
  for (int i = 0; i < N; ++i) {
    const float v = R[static_cast<std::size_t>(i) * H + d];
    if (isfinite(v)) {
      const double dv = static_cast<double>(v);
      acc += dv * dv;
    }
  }
  E[d] = acc / static_cast<double>(N);
}

// Batched Gram matrix G[n, i, j] = dot(A[n, i], A[n, j]) and RHS b[n, i] = dot(A[n, i], Z[n]).
// One block per batch item n; threads cover (i, j) pairs.
__global__ void batched_gram_rhs_kernel(const float* __restrict__ Z, const float* __restrict__ A,
                                        double* __restrict__ G, double* __restrict__ b,
                                        int N, int K, int H) {
  const int n = static_cast<int>(blockIdx.x);
  if (n >= N) return;
  const float* z_row = Z + static_cast<std::size_t>(n) * H;
  const float* a_mat = A + static_cast<std::size_t>(n) * K * H;
  double* g_mat = G + static_cast<std::size_t>(n) * K * K;
  double* b_vec = b + static_cast<std::size_t>(n) * K;

  const int total_pairs = K * K;
  for (int idx = static_cast<int>(threadIdx.x); idx < total_pairs; idx += static_cast<int>(blockDim.x)) {
    const int i = idx / K;
    const int j = idx % K;
    if (j < i) continue;
    const float* ai = a_mat + static_cast<std::size_t>(i) * H;
    const float* aj = a_mat + static_cast<std::size_t>(j) * H;
    double dot = 0.0;
    for (int h = 0; h < H; ++h) {
      dot += static_cast<double>(ai[h]) * static_cast<double>(aj[h]);
    }
    g_mat[static_cast<std::size_t>(i) * K + j] = dot;
    g_mat[static_cast<std::size_t>(j) * K + i] = dot;
  }

  for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
    const float* ai = a_mat + static_cast<std::size_t>(i) * H;
    double dot = 0.0;
    for (int h = 0; h < H; ++h) {
      dot += static_cast<double>(ai[h]) * static_cast<double>(z_row[h]);
    }
    b_vec[i] = dot;
  }
}

// Peels positive projection along unit direction `d_c [H]` from active rows of `d_W [N, H]`,
// updating normalized `d_W_unit [N, H]` and `d_active [N]`. Inactive rows become zero in d_W_unit.
__global__ void peel_direction_kernel(float* __restrict__ W, float* __restrict__ W_unit,
                                      uint8_t* __restrict__ active, const float* __restrict__ c,
                                      int N, int H, float min_residual_norm) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* w = W + static_cast<std::size_t>(row) * H;
  float* wu = W_unit + static_cast<std::size_t>(row) * H;

  if (!active[row]) {
    for (int h = tid; h < H; h += static_cast<int>(blockDim.x)) wu[h] = 0.0f;
    return;
  }

  __shared__ double sm[256];
  double local_dot = 0.0;
  for (int h = tid; h < H; h += static_cast<int>(blockDim.x)) {
    local_dot += static_cast<double>(w[h]) * static_cast<double>(c[h]);
  }
  sm[tid] = local_dot;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  const float proj = (sm[0] > 0.0) ? static_cast<float>(sm[0]) : 0.0f;
  __syncthreads();

  double local_n2 = 0.0;
  for (int h = tid; h < H; h += static_cast<int>(blockDim.x)) {
    float v = w[h];
    if (proj > 0.0f) {
      v -= proj * c[h];
      w[h] = v;
    }
    local_n2 += static_cast<double>(v) * static_cast<double>(v);
  }
  sm[tid] = local_n2;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  const float norm = sqrtf(static_cast<float>(sm[0]));
  if (norm < min_residual_norm) {
    if (tid == 0) active[row] = 0;
    for (int h = tid; h < H; h += static_cast<int>(blockDim.x)) wu[h] = 0.0f;
  } else {
    const float inv = 1.0f / norm;
    for (int h = tid; h < H; h += static_cast<int>(blockDim.x)) wu[h] = w[h] * inv;
  }
}

double dot_f32(const float* a, const float* b, int H) noexcept {
  double acc = 0.0;
  for (int i = 0; i < H; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return acc;
}

double norm_sq_f32(const float* a, int H) noexcept {
  double acc = 0.0;
  for (int i = 0; i < H; ++i) {
    const double v = std::isfinite(a[i]) ? static_cast<double>(a[i]) : 0.0;
    acc += v * v;
  }
  return acc;
}

bool normalize_in_place(std::vector<float>& v) noexcept {
  const double n2 = norm_sq_f32(v.data(), static_cast<int>(v.size()));
  if (n2 <= 1e-24) {
    std::fill(v.begin(), v.end(), 0.0f);
    return false;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(n2));
  for (float& x : v) x = std::isfinite(x) ? (x * inv) : 0.0f;
  return true;
}

// Solves symmetric positive-definite K x K system M x = rhs in FP64 via Cholesky,
// with partial-pivoted Gaussian elimination fallback for numerical safety.
bool solve_linear_system_f64(int K, const std::vector<double>& M, const std::vector<double>& rhs,
                             std::vector<double>& x) {
  x.assign(static_cast<std::size_t>(K), 0.0);
  if (K <= 0) return true;

  // Attempt Cholesky M = L L^T
  std::vector<double> L(static_cast<std::size_t>(K) * K, 0.0);
  bool cholesky_ok = true;
  for (int i = 0; i < K && cholesky_ok; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = M[static_cast<std::size_t>(i) * K + j];
      for (int p = 0; p < j; ++p) {
        sum -= L[static_cast<std::size_t>(i) * K + p] * L[static_cast<std::size_t>(j) * K + p];
      }
      if (i == j) {
        if (sum <= 1e-18 || !std::isfinite(sum)) {
          cholesky_ok = false;
          break;
        }
        L[static_cast<std::size_t>(i) * K + j] = std::sqrt(sum);
      } else {
        L[static_cast<std::size_t>(i) * K + j] = sum / L[static_cast<std::size_t>(j) * K + j];
      }
    }
  }

  if (cholesky_ok) {
    // Forward substitution L y = rhs
    std::vector<double> y(static_cast<std::size_t>(K), 0.0);
    for (int i = 0; i < K; ++i) {
      double sum = rhs[static_cast<std::size_t>(i)];
      for (int p = 0; p < i; ++p) sum -= L[static_cast<std::size_t>(i) * K + p] * y[static_cast<std::size_t>(p)];
      y[static_cast<std::size_t>(i)] = sum / L[static_cast<std::size_t>(i) * K + i];
    }
    // Backward substitution L^T x = y
    for (int i = K - 1; i >= 0; --i) {
      double sum = y[static_cast<std::size_t>(i)];
      for (int p = i + 1; p < K; ++p) sum -= L[static_cast<std::size_t>(p) * K + i] * x[static_cast<std::size_t>(p)];
      x[static_cast<std::size_t>(i)] = sum / L[static_cast<std::size_t>(i) * K + i];
    }
    return true;
  }

  // Fallback: Gaussian elimination with partial pivoting
  std::vector<double> A = M;
  std::vector<double> b = rhs;
  for (int col = 0; col < K; ++col) {
    int piv = col;
    double best = std::fabs(A[static_cast<std::size_t>(col) * K + col]);
    for (int r = col + 1; r < K; ++r) {
      const double val = std::fabs(A[static_cast<std::size_t>(r) * K + col]);
      if (val > best) {
        best = val;
        piv = r;
      }
    }
    if (best < 1e-18) continue;
    if (piv != col) {
      for (int c = col; c < K; ++c) {
        std::swap(A[static_cast<std::size_t>(col) * K + c], A[static_cast<std::size_t>(piv) * K + c]);
      }
      std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(piv)]);
    }
    const double diag = A[static_cast<std::size_t>(col) * K + col];
    for (int r = col + 1; r < K; ++r) {
      const double f = A[static_cast<std::size_t>(r) * K + col] / diag;
      if (f == 0.0) continue;
      for (int c = col; c < K; ++c) {
        A[static_cast<std::size_t>(r) * K + c] -= f * A[static_cast<std::size_t>(col) * K + c];
      }
      b[static_cast<std::size_t>(r)] -= f * b[static_cast<std::size_t>(col)];
    }
  }
  for (int r = K - 1; r >= 0; --r) {
    const double diag = A[static_cast<std::size_t>(r) * K + r];
    if (std::fabs(diag) < 1e-18) {
      x[static_cast<std::size_t>(r)] = 0.0;
      continue;
    }
    double sum = b[static_cast<std::size_t>(r)];
    for (int c = r + 1; c < K; ++c) {
      sum -= A[static_cast<std::size_t>(r) * K + c] * x[static_cast<std::size_t>(c)];
    }
    x[static_cast<std::size_t>(r)] = sum / diag;
  }
  return true;
}

// Active-set NNLS from precomputed Gram matrix G [K, K] and b [K] in FP64
// matching Lens/scripts/train_atoms.py:70-84.
std::vector<float> solve_active_set_nnls_from_gram(const double* G, const double* b, int K,
                                                   int max_iters, float ridge_rel) {
  std::vector<float> out(static_cast<std::size_t>(std::max(0, K)), 0.0f);
  if (K <= 0) return out;

  double diag_sum = 0.0;
  for (int i = 0; i < K; ++i) diag_sum += G[static_cast<std::size_t>(i) * K + i];
  const double mean_diag = diag_sum / static_cast<double>(K);
  if (mean_diag <= 1e-18 || !std::isfinite(mean_diag)) return out;

  const double ridge = std::max(static_cast<double>(ridge_rel) * mean_diag, 1e-12);
  std::vector<uint8_t> active(static_cast<std::size_t>(K), 1);
  std::vector<double> M(static_cast<std::size_t>(K) * K, 0.0);
  std::vector<double> rhs(static_cast<std::size_t>(K), 0.0);
  std::vector<double> c(static_cast<std::size_t>(K), 0.0);

  const int iters = std::max(1, max_iters);
  for (int it = 0; it < iters; ++it) {
    bool any_active = false;
    for (int i = 0; i < K; ++i) {
      if (active[static_cast<std::size_t>(i)]) {
        any_active = true;
        rhs[static_cast<std::size_t>(i)] = b[i];
      } else {
        rhs[static_cast<std::size_t>(i)] = 0.0;
      }
      for (int j = 0; j < K; ++j) {
        if (active[static_cast<std::size_t>(i)] && active[static_cast<std::size_t>(j)]) {
          M[static_cast<std::size_t>(i) * K + j] =
              G[static_cast<std::size_t>(i) * K + j] + (i == j ? ridge : 0.0);
        } else {
          M[static_cast<std::size_t>(i) * K + j] = (i == j) ? (1.0 + ridge) : 0.0;
        }
      }
    }
    if (!any_active) {
      std::fill(c.begin(), c.end(), 0.0);
      break;
    }

    solve_linear_system_f64(K, M, rhs, c);

    bool any_neg = false;
    for (int i = 0; i < K; ++i) {
      if (active[static_cast<std::size_t>(i)] && c[static_cast<std::size_t>(i)] < 0.0) {
        active[static_cast<std::size_t>(i)] = 0;
        any_neg = true;
      }
    }
    if (!any_neg) break;
  }

  for (int i = 0; i < K; ++i) {
    const double v = active[static_cast<std::size_t>(i)] ? c[static_cast<std::size_t>(i)] : 0.0;
    out[static_cast<std::size_t>(i)] = (std::isfinite(v) && v > 0.0) ? static_cast<float>(v) : 0.0f;
  }
  return out;
}

double compute_median_f64(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const std::size_t n = v.size();
  const std::size_t mid = n / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  if ((n & 1u) == 1u) return v[mid];
  const double hi = v[mid];
  const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (lo + hi);
}

float compute_median_f32(std::vector<float> v) {
  if (v.empty()) return 0.0f;
  const std::size_t n = v.size();
  const std::size_t mid = n / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  if ((n & 1u) == 1u) return v[mid];
  const float hi = v[mid];
  const float lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5f * (lo + hi);
}

void compute_cosine_matrix_cpu(const float* W_unit, const uint8_t* active, int N, int H,
                               std::vector<float>& S) {
  S.assign(static_cast<std::size_t>(N) * N, 0.0f);
  for (int i = 0; i < N; ++i) {
    if (!active[static_cast<std::size_t>(i)]) continue;
    S[static_cast<std::size_t>(i) * N + i] = 1.0f;
    const float* wi = W_unit + static_cast<std::size_t>(i) * H;
    for (int j = i + 1; j < N; ++j) {
      if (!active[static_cast<std::size_t>(j)]) continue;
      const float* wj = W_unit + static_cast<std::size_t>(j) * H;
      const float d = static_cast<float>(dot_f32(wi, wj, H));
      S[static_cast<std::size_t>(i) * N + j] = d;
      S[static_cast<std::size_t>(j) * N + i] = d;
    }
  }
}

void peel_direction_cpu(std::vector<float>& W, std::vector<float>& W_unit,
                        std::vector<uint8_t>& active, const std::vector<float>& c, int N, int H,
                        float min_residual_norm) {
  for (int i = 0; i < N; ++i) {
    float* w = W.data() + static_cast<std::size_t>(i) * H;
    float* wu = W_unit.data() + static_cast<std::size_t>(i) * H;
    if (!active[static_cast<std::size_t>(i)]) {
      std::fill_n(wu, H, 0.0f);
      continue;
    }
    const double proj = dot_f32(w, c.data(), H);
    if (proj > 0.0) {
      const float pf = static_cast<float>(proj);
      for (int h = 0; h < H; ++h) w[h] -= pf * c[static_cast<std::size_t>(h)];
    }
    const double n2 = norm_sq_f32(w, H);
    const float norm = static_cast<float>(std::sqrt(n2));
    if (norm < min_residual_norm) {
      active[static_cast<std::size_t>(i)] = 0;
      std::fill_n(wu, H, 0.0f);
    } else {
      const float inv = 1.0f / norm;
      for (int h = 0; h < H; ++h) wu[h] = w[h] * inv;
    }
  }
}

struct MachineryEval {
  bool is_machinery = false;
  int firing_count = 0;
  float firing_freq = 0.0f;
  float context_specificity = 1.0f;
};

MachineryEval evaluate_machinery_stats(const std::vector<float>& X_orig, int Nv, int H,
                                       const std::vector<float>& dir, const HarvestConfig& cfg,
                                       const std::vector<int>& valid_prompt_ids,
                                       int num_distinct_prompts) {
  MachineryEval out;
  if (Nv <= 0) return out;

  std::vector<float> dots(static_cast<std::size_t>(Nv), 0.0f);
  std::unordered_map<int, int> prompt_hits;
  int pos_tail_count = 0;

  for (int i = 0; i < Nv; ++i) {
    const float d = static_cast<float>(
        dot_f32(X_orig.data() + static_cast<std::size_t>(i) * H, dir.data(), H));
    dots[static_cast<std::size_t>(i)] = d;
    if (d >= cfg.fire_cos_thresh) {
      ++out.firing_count;
      if (!valid_prompt_ids.empty()) {
        prompt_hits[valid_prompt_ids[static_cast<std::size_t>(i)]] += 1;
      }
    }
    if (d > 0.15f) ++pos_tail_count;
  }

  out.firing_freq = static_cast<float>(out.firing_count) / static_cast<float>(Nv);
  const float pos_frac = static_cast<float>(pos_tail_count) / static_cast<float>(Nv);
  const float med_cos = compute_median_f32(dots);

  if (num_distinct_prompts >= 3 && out.firing_count > 0) {
    double ent = 0.0;
    const double inv_f = 1.0 / static_cast<double>(out.firing_count);
    for (const auto& [_, cnt] : prompt_hits) {
      const double p = static_cast<double>(cnt) * inv_f;
      if (p > 1e-12) ent -= p * std::log(p);
    }
    const double max_ent = std::log(static_cast<double>(num_distinct_prompts));
    const double h_norm = (max_ent > 1e-12) ? std::clamp(ent / max_ent, 0.0, 1.0) : 0.0;
    out.context_specificity = static_cast<float>(1.0 - h_norm);
    out.is_machinery = (out.firing_freq > cfg.machinery_freq_thresh &&
                        out.context_specificity < cfg.machinery_specificity_thresh);
  } else {
    // Without prompt metadata, broad alignment across the pool (high positive tail, positive
    // pool-wide median cosine, or >25% firing share) indicates low-specificity background machinery.
    out.context_specificity = std::clamp(1.0f - std::max(pos_frac, out.firing_freq), 0.0f, 1.0f);
    out.is_machinery = (out.firing_freq > cfg.machinery_freq_thresh &&
                        (pos_frac > 0.35f || med_cos > 0.12f || out.firing_freq > 0.25f));
  }
  return out;
}

float max_cosine_against_set(const std::vector<float>& dir, const float* existing_dirs, int M,
                             const std::vector<std::vector<float>>& extra_dirs, int H) {
  float best = -1.0f;
  for (int m = 0; m < M; ++m) {
    const float* row = existing_dirs + static_cast<std::size_t>(m) * H;
    const double n2 = norm_sq_f32(row, H);
    if (n2 <= 1e-18) continue;
    const float c = static_cast<float>(dot_f32(dir.data(), row, H) / std::sqrt(n2));
    if (c > best) best = c;
  }
  for (const auto& ed : extra_dirs) {
    if (static_cast<int>(ed.size()) != H) continue;
    const float c = static_cast<float>(dot_f32(dir.data(), ed.data(), H));
    if (c > best) best = c;
  }
  return best;
}

}  // namespace

NnlsResult NonverbalEngine::nnls_verbal_projection(std::span<const float> z, const float* A,
                                                   int K, int H, int max_iters, float ridge_rel) {
  NnlsResult res;
  if (H <= 0 || static_cast<int>(z.size()) < H) return res;
  res.verbal.assign(static_cast<std::size_t>(H), 0.0f);
  res.remainder.assign(z.begin(), z.begin() + H);
  if (K <= 0 || !A) return res;

  std::vector<double> G(static_cast<std::size_t>(K) * K, 0.0);
  std::vector<double> b(static_cast<std::size_t>(K), 0.0);
  for (int i = 0; i < K; ++i) {
    const float* ai = A + static_cast<std::size_t>(i) * H;
    b[static_cast<std::size_t>(i)] = dot_f32(ai, z.data(), H);
    for (int j = i; j < K; ++j) {
      const float* aj = A + static_cast<std::size_t>(j) * H;
      const double d = dot_f32(ai, aj, H);
      G[static_cast<std::size_t>(i) * K + j] = d;
      G[static_cast<std::size_t>(j) * K + i] = d;
    }
  }

  res.coeffs = solve_active_set_nnls_from_gram(G.data(), b.data(), K, max_iters, ridge_rel);
  for (int i = 0; i < K; ++i) {
    const float ci = res.coeffs[static_cast<std::size_t>(i)];
    if (ci <= 0.0f) continue;
    const float* ai = A + static_cast<std::size_t>(i) * H;
    for (int h = 0; h < H; ++h) {
      res.verbal[static_cast<std::size_t>(h)] += ci * ai[h];
    }
  }
  for (int h = 0; h < H; ++h) {
    res.remainder[static_cast<std::size_t>(h)] =
        z[static_cast<std::size_t>(h)] - res.verbal[static_cast<std::size_t>(h)];
  }
  return res;
}

std::vector<NnlsResult> NonverbalEngine::nnls_verbal_projection_batch(
    const float* Z, const float* A_batch, int N, int K, int H, int max_iters, float ridge_rel,
    int device_id) {
  std::vector<NnlsResult> results(static_cast<std::size_t>(std::max(0, N)));
  if (N <= 0 || H <= 0 || !Z) return results;

  if (K <= 0 || !A_batch) {
    for (int n = 0; n < N; ++n) {
      const float* zn = Z + static_cast<std::size_t>(n) * H;
      results[static_cast<std::size_t>(n)].verbal.assign(static_cast<std::size_t>(H), 0.0f);
      results[static_cast<std::size_t>(n)].remainder.assign(zn, zn + H);
    }
    return results;
  }

  // Use GPU kernel for computing batched Gram matrices when batch is sufficiently large.
  if (N >= 16 && K <= 128 && can_use_cuda(device_id)) {
    AB_CUDA_CHECK(cudaSetDevice(device_id));
    const std::size_t z_elems = static_cast<std::size_t>(N) * H;
    const std::size_t a_elems = static_cast<std::size_t>(N) * K * H;
    const std::size_t g_elems = static_cast<std::size_t>(N) * K * K;
    const std::size_t b_elems = static_cast<std::size_t>(N) * K;

    CudaBuf<float> d_Z(z_elems);
    CudaBuf<float> d_A(a_elems);
    CudaBuf<double> d_G(g_elems);
    CudaBuf<double> d_b(b_elems);
    d_Z.copy_from_host(Z, z_elems);
    d_A.copy_from_host(A_batch, a_elems);

    const int threads = std::min(256, std::max(32, K * K));
    batched_gram_rhs_kernel<<<N, threads>>>(d_Z.ptr, d_A.ptr, d_G.ptr, d_b.ptr, N, K, H);
    AB_CUDA_CHECK(cudaGetLastError());

    std::vector<double> h_G(g_elems);
    std::vector<double> h_b(b_elems);
    d_G.copy_to_host(h_G.data(), g_elems);
    d_b.copy_to_host(h_b.data(), b_elems);

    for (int n = 0; n < N; ++n) {
      auto& r = results[static_cast<std::size_t>(n)];
      const float* zn = Z + static_cast<std::size_t>(n) * H;
      const float* an = A_batch + static_cast<std::size_t>(n) * K * H;
      r.coeffs = solve_active_set_nnls_from_gram(
          h_G.data() + static_cast<std::size_t>(n) * K * K,
          h_b.data() + static_cast<std::size_t>(n) * K, K, max_iters, ridge_rel);
      r.verbal.assign(static_cast<std::size_t>(H), 0.0f);
      r.remainder.resize(static_cast<std::size_t>(H));
      for (int i = 0; i < K; ++i) {
        const float ci = r.coeffs[static_cast<std::size_t>(i)];
        if (ci <= 0.0f) continue;
        const float* ai = an + static_cast<std::size_t>(i) * H;
        for (int h = 0; h < H; ++h) r.verbal[static_cast<std::size_t>(h)] += ci * ai[h];
      }
      for (int h = 0; h < H; ++h) {
        r.remainder[static_cast<std::size_t>(h)] = zn[h] - r.verbal[static_cast<std::size_t>(h)];
      }
    }
    return results;
  }

  for (int n = 0; n < N; ++n) {
    const float* zn = Z + static_cast<std::size_t>(n) * H;
    const float* an = A_batch + static_cast<std::size_t>(n) * K * H;
    results[static_cast<std::size_t>(n)] =
        nnls_verbal_projection(std::span<const float>(zn, static_cast<std::size_t>(H)), an, K, H,
                               max_iters, ridge_rel);
  }
  return results;
}

PrivilegedDimsResult NonverbalEngine::detect_privileged_dims_from_energy(
    const double* coord_energy, int H, float median_thresh, float min_energy_share) {
  PrivilegedDimsResult out;
  if (!coord_energy || H <= 0) return out;

  std::vector<double> energies(static_cast<std::size_t>(H), 0.0);
  double total_e = 0.0;
  for (int d = 0; d < H; ++d) {
    const double e = (std::isfinite(coord_energy[d]) && coord_energy[d] > 0.0) ? coord_energy[d] : 0.0;
    energies[static_cast<std::size_t>(d)] = e;
    total_e += e;
  }
  out.total_energy = total_e;
  if (total_e <= 1e-18) return out;

  const double med_e = compute_median_f64(energies);
  out.median_energy = med_e;
  const double mean_e = total_e / static_cast<double>(H);

  for (int d = 0; d < H; ++d) {
    const double e = energies[static_cast<std::size_t>(d)];
    const double share = e / total_e;
    if (share <= static_cast<double>(min_energy_share)) continue;
    const double ratio = (med_e > 1e-18) ? (e / med_e) : (e / std::max(mean_e, 1e-18));
    if (med_e > 1e-18 && e <= static_cast<double>(median_thresh) * med_e) continue;
    if (med_e <= 1e-18 && ratio <= static_cast<double>(median_thresh)) continue;

    PrivilegedDimInfo info;
    info.dim = d;
    info.energy_share = static_cast<float>(share);
    info.median_ratio = static_cast<float>(ratio);
    out.dims.push_back(info);
  }

  std::sort(out.dims.begin(), out.dims.end(), [](const PrivilegedDimInfo& a, const PrivilegedDimInfo& b) {
    if (a.energy_share != b.energy_share) return a.energy_share > b.energy_share;
    return a.dim < b.dim;
  });
  out.indices.reserve(out.dims.size());
  for (const auto& info : out.dims) out.indices.push_back(info.dim);
  std::sort(out.indices.begin(), out.indices.end());
  return out;
}

PrivilegedDimsResult NonverbalEngine::detect_privileged_dims(const float* R, int N, int H,
                                                             float median_thresh,
                                                             float min_energy_share,
                                                             int device_id) {
  if (!R || N <= 0 || H <= 0) return {};

  std::vector<double> E(static_cast<std::size_t>(H), 0.0);
  const std::size_t total_elems = static_cast<std::size_t>(N) * static_cast<std::size_t>(H);

  if (total_elems >= 65536 && can_use_cuda(device_id)) {
    AB_CUDA_CHECK(cudaSetDevice(device_id));
    CudaBuf<float> d_R(total_elems);
    CudaBuf<double> d_E(static_cast<std::size_t>(H));
    d_R.copy_from_host(R, total_elems);
    const int threads = 256;
    const int blocks = (H + threads - 1) / threads;
    coord_sq_energy_kernel<<<blocks, threads>>>(d_R.ptr, d_E.ptr, N, H);
    AB_CUDA_CHECK(cudaGetLastError());
    d_E.copy_to_host(E.data(), static_cast<std::size_t>(H));
  } else {
    for (int i = 0; i < N; ++i) {
      const float* row = R + static_cast<std::size_t>(i) * H;
      for (int d = 0; d < H; ++d) {
        const float v = row[d];
        if (std::isfinite(v)) {
          const double dv = static_cast<double>(v);
          E[static_cast<std::size_t>(d)] += dv * dv;
        }
      }
    }
    const double inv_n = 1.0 / static_cast<double>(N);
    for (double& e : E) e *= inv_n;
  }

  return detect_privileged_dims_from_energy(E.data(), H, median_thresh, min_energy_share);
}

VectorDecompResult NonverbalEngine::finish_decompose_from_r0(
    std::span<const float> z, std::span<const float> verbal, std::span<const float> r0,
    std::span<const int> priv_dims, const float* lib_dirs, int M,
    const std::vector<std::string>& lib_atom_ids, int max_active_atoms, float min_atom_cos) {
  VectorDecompResult out;
  const int H = static_cast<int>(z.size());
  if (H <= 0) return out;

  out.verbal.assign(verbal.begin(), verbal.end());
  out.r0_after_verbal.assign(r0.begin(), r0.end());
  out.r1_after_sink = out.r0_after_verbal;

  const double z_e = norm_sq_f32(z.data(), H);
  if (z_e <= 1e-18) {
    out.r_unexplained.assign(static_cast<std::size_t>(H), 0.0f);
    return out;
  }

  const double verbal_e = norm_sq_f32(out.verbal.data(), H);
  out.verbal_share = static_cast<float>(std::clamp(verbal_e / z_e, 0.0, 1.0));

  // Step 2: isolate and zero privileged / sink dimensions in r0 -> sink_share, r1
  double sink_e = 0.0;
  std::vector<uint8_t> seen_priv(static_cast<std::size_t>(H), 0);
  for (int d : priv_dims) {
    if (d < 0 || d >= H || seen_priv[static_cast<std::size_t>(d)]) continue;
    seen_priv[static_cast<std::size_t>(d)] = 1;
    const double v = static_cast<double>(out.r1_after_sink[static_cast<std::size_t>(d)]);
    sink_e += v * v;
    out.r1_after_sink[static_cast<std::size_t>(d)] = 0.0f;
  }
  out.sink_share = static_cast<float>(std::clamp(sink_e / z_e, 0.0, 1.0));

  // Step 3: Greedy non-negative orthogonal matching pursuit onto library atoms (up to max_active_atoms)
  out.r_unexplained = out.r1_after_sink;
  if (M > 0 && lib_dirs != nullptr && max_active_atoms > 0) {
    const int k_cap = std::min(max_active_atoms, M);
    std::vector<int> selected;
    selected.reserve(static_cast<std::size_t>(k_cap));
    std::vector<uint8_t> used(static_cast<std::size_t>(M), 0);
    std::vector<float> sel_basis;
    sel_basis.reserve(static_cast<std::size_t>(k_cap) * H);

    // Precompute unit norms of library directions in case any caller passes non-unit vectors.
    std::vector<double> lib_inv_norm(static_cast<std::size_t>(M), 0.0);
    for (int m = 0; m < M; ++m) {
      const double n2 = norm_sq_f32(lib_dirs + static_cast<std::size_t>(m) * H, H);
      lib_inv_norm[static_cast<std::size_t>(m)] = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
    }

    NnlsResult last_fit;
    std::vector<float> cur_rem = out.r1_after_sink;
    for (int step = 0; step < k_cap; ++step) {
      const double rem_n2 = norm_sq_f32(cur_rem.data(), H);
      if (rem_n2 <= 1e-18) break;
      const double inv_rem = 1.0 / std::sqrt(rem_n2);

      int best_m = -1;
      float best_cos = min_atom_cos;
      for (int m = 0; m < M; ++m) {
        if (used[static_cast<std::size_t>(m)] || lib_inv_norm[static_cast<std::size_t>(m)] == 0.0) {
          continue;
        }
        const float* dm = lib_dirs + static_cast<std::size_t>(m) * H;
        const float cos_v = static_cast<float>(
            dot_f32(cur_rem.data(), dm, H) * inv_rem * lib_inv_norm[static_cast<std::size_t>(m)]);
        if (cos_v > best_cos) {
          best_cos = cos_v;
          best_m = m;
        }
      }
      if (best_m < 0) break;

      used[static_cast<std::size_t>(best_m)] = 1;
      selected.push_back(best_m);
      const float* dm = lib_dirs + static_cast<std::size_t>(best_m) * H;
      const float inv_dm = static_cast<float>(lib_inv_norm[static_cast<std::size_t>(best_m)]);
      for (int h = 0; h < H; ++h) sel_basis.push_back(dm[h] * inv_dm);

      // Refit exact NNLS on the selected library subset against r1_after_sink.
      last_fit = nnls_verbal_projection(out.r1_after_sink, sel_basis.data(),
                                        static_cast<int>(selected.size()), H, 10, 1e-4f);
      cur_rem = last_fit.remainder;
    }

    if (!selected.empty()) {
      const double known_e = norm_sq_f32(last_fit.verbal.data(), H);
      out.known_atom_share = static_cast<float>(std::clamp(known_e / z_e, 0.0, 1.0));
      out.r_unexplained = std::move(last_fit.remainder);

      for (std::size_t i = 0; i < selected.size(); ++i) {
        const float act = last_fit.coeffs[i];
        if (act <= 1e-6f) continue;
        const int idx = selected[i];
        out.top_atom_indices.emplace_back(idx, act);
        const std::string id =
            (idx >= 0 && static_cast<std::size_t>(idx) < lib_atom_ids.size())
                ? lib_atom_ids[static_cast<std::size_t>(idx)]
                : ("atom_" + std::to_string(idx));
        out.top_atoms.emplace_back(id, act);
      }
      std::sort(out.top_atoms.begin(), out.top_atoms.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      std::sort(out.top_atom_indices.begin(), out.top_atom_indices.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
    }
  }

  const double unexp_e = norm_sq_f32(out.r_unexplained.data(), H);
  out.unexplained_share = static_cast<float>(std::clamp(unexp_e / z_e, 0.0, 1.0));
  return out;
}

VectorDecompResult NonverbalEngine::decompose_vector(
    std::span<const float> z, const float* A, int K, std::span<const int> priv_dims,
    const float* lib_dirs, int M, const std::vector<std::string>& lib_atom_ids,
    int max_active_atoms, float min_atom_cos) {
  const int H = static_cast<int>(z.size());
  if (H <= 0) return {};
  const auto nnls = nnls_verbal_projection(z, A, K, H, 10, 1e-4f);
  return finish_decompose_from_r0(z, nnls.verbal, nnls.remainder, priv_dims, lib_dirs, M,
                                  lib_atom_ids, max_active_atoms, min_atom_cos);
}

std::vector<HarvestedAtomCandidate> NonverbalEngine::harvest_atoms_from_pool(
    const float* R_pool, int N, int H, const float* existing_dirs, int M, const HarvestConfig& cfg,
    std::span<const int> prompt_ids) {
  std::vector<HarvestedAtomCandidate> out;
  if (!R_pool || N <= 0 || H <= 0 || cfg.max_new_atoms <= 0) return out;

  const int min_csize = std::max(2, cfg.min_cluster_size);
  if (N < min_csize) return out;

  // 1. Collect valid (non-zero norm) pool vectors and unit-normalize them.
  std::vector<int> valid_to_orig;
  valid_to_orig.reserve(static_cast<std::size_t>(N));
  std::vector<float> row_norms;
  row_norms.reserve(static_cast<std::size_t>(N));
  std::vector<float> X_orig;
  X_orig.reserve(static_cast<std::size_t>(N) * H);
  std::vector<int> valid_prompt_ids;
  const bool have_prompts = (static_cast<int>(prompt_ids.size()) == N);
  std::unordered_set<int> distinct_prompts;

  for (int i = 0; i < N; ++i) {
    const float* row = R_pool + static_cast<std::size_t>(i) * H;
    const double n2 = norm_sq_f32(row, H);
    if (n2 <= 1e-12) continue;
    const float norm = static_cast<float>(std::sqrt(n2));
    const float inv = 1.0f / norm;
    valid_to_orig.push_back(i);
    row_norms.push_back(norm);
    for (int h = 0; h < H; ++h) {
      const float v = std::isfinite(row[h]) ? row[h] : 0.0f;
      X_orig.push_back(v * inv);
    }
    if (have_prompts) {
      const int pid = prompt_ids[static_cast<std::size_t>(i)];
      valid_prompt_ids.push_back(pid);
      distinct_prompts.insert(pid);
    }
  }

  const int Nv = static_cast<int>(valid_to_orig.size());
  if (Nv < min_csize) return out;
  const int num_distinct_prompts = static_cast<int>(distinct_prompts.size());

  // Working deflated vectors W [Nv, H] and unit-normalized W_unit [Nv, H].
  std::vector<float> W = X_orig;
  std::vector<float> W_unit = X_orig;
  std::vector<uint8_t> active(static_cast<std::size_t>(Nv), 1);

  constexpr float kMinResidualNorm = 0.25f;

  // Peel existing library atoms from the working pool so we don't re-discover known clusters.
  if (existing_dirs && M > 0) {
    for (int m = 0; m < M; ++m) {
      std::vector<float> ed(existing_dirs + static_cast<std::size_t>(m) * H,
                            existing_dirs + static_cast<std::size_t>(m + 1) * H);
      if (normalize_in_place(ed)) {
        peel_direction_cpu(W, W_unit, active, ed, Nv, H, kMinResidualNorm);
      }
    }
  }

  // GPU workspace for fast O(N^2 H) cosine matrix + direction peeling when Nv >= 64.
  const bool use_gpu = (Nv >= 64 && can_use_cuda(cfg.device_id));
  std::unique_ptr<CublasGuard> blas;
  CudaBuf<float> d_W, d_W_unit, d_S, d_c;
  CudaBuf<uint8_t> d_active;

  if (use_gpu) {
    AB_CUDA_CHECK(cudaSetDevice(cfg.device_id));
    blas = std::make_unique<CublasGuard>();
    const std::size_t nh = static_cast<std::size_t>(Nv) * H;
    d_W.allocate(nh);
    d_W_unit.allocate(nh);
    d_S.allocate(static_cast<std::size_t>(Nv) * Nv);
    d_c.allocate(static_cast<std::size_t>(H));
    d_active.allocate(static_cast<std::size_t>(Nv));
    d_W.copy_from_host(W.data(), nh);
    d_W_unit.copy_from_host(W_unit.data(), nh);
    d_active.copy_from_host(active.data(), static_cast<std::size_t>(Nv));
  }

  std::vector<float> S(static_cast<std::size_t>(Nv) * Nv, 0.0f);
  auto recompute_cosine_matrix = [&]() {
    if (use_gpu) {
      gpu_sgemm_rm(blas->handle, false, true, Nv, Nv, H, d_W_unit.ptr, d_W_unit.ptr, d_S.ptr);
      d_S.copy_to_host(S.data(), S.size());
    } else {
      compute_cosine_matrix_cpu(W_unit.data(), active.data(), Nv, H, S);
    }
  };

  auto peel_direction = [&](const std::vector<float>& c) {
    if (use_gpu) {
      d_c.copy_from_host(c.data(), static_cast<std::size_t>(H));
      peel_direction_kernel<<<Nv, 256>>>(d_W.ptr, d_W_unit.ptr, d_active.ptr, d_c.ptr, Nv, H,
                                         kMinResidualNorm);
      AB_CUDA_CHECK(cudaGetLastError());
      d_W_unit.copy_to_host(W_unit.data(), W_unit.size());
      d_active.copy_to_host(active.data(), active.size());
    } else {
      peel_direction_cpu(W, W_unit, active, c, Nv, H, kMinResidualNorm);
    }
  };

  struct RawProto {
    std::vector<float> dir;
    bool is_machinery = false;
  };
  std::vector<RawProto> discovered;
  std::vector<std::vector<float>> all_accepted_dirs;

  // 2. Check for a global superimposed always-on machinery direction before local seeding.
  //    A single cone shift present on most tokens creates high positive-pair density (>55%)
  //    and high median alignment to the pool mean (>0.28), distinguishing it from disjoint clusters.
  recompute_cosine_matrix();
  {
    std::vector<float> mean_dir(static_cast<std::size_t>(H), 0.0f);
    int n_act = 0;
    for (int i = 0; i < Nv; ++i) {
      if (!active[static_cast<std::size_t>(i)]) continue;
      ++n_act;
      const float* wu = W_unit.data() + static_cast<std::size_t>(i) * H;
      for (int h = 0; h < H; ++h) mean_dir[static_cast<std::size_t>(h)] += wu[h];
    }
    if (n_act >= min_csize && normalize_in_place(mean_dir)) {
      std::vector<float> mdots;
      mdots.reserve(static_cast<std::size_t>(n_act));
      for (int i = 0; i < Nv; ++i) {
        if (!active[static_cast<std::size_t>(i)]) continue;
        mdots.push_back(static_cast<float>(
            dot_f32(W_unit.data() + static_cast<std::size_t>(i) * H, mean_dir.data(), H)));
      }
      const float med_m = compute_median_f32(mdots);

      std::size_t pos_pairs = 0;
      std::size_t total_pairs = 0;
      for (int i = 0; i < Nv; ++i) {
        if (!active[static_cast<std::size_t>(i)]) continue;
        for (int j = i + 1; j < Nv; ++j) {
          if (!active[static_cast<std::size_t>(j)]) continue;
          ++total_pairs;
          if (S[static_cast<std::size_t>(i) * Nv + j] > 0.15f) ++pos_pairs;
        }
      }
      const float frac_pos_pairs =
          (total_pairs > 0) ? (static_cast<float>(pos_pairs) / static_cast<float>(total_pairs)) : 0.0f;

      if (med_m > 0.28f && frac_pos_pairs > 0.55f) {
        // Refine global machinery direction with 3 spherical iterations on positive support.
        for (int it = 0; it < 3; ++it) {
          std::vector<float> next_c(static_cast<std::size_t>(H), 0.0f);
          int cnt = 0;
          for (int i = 0; i < Nv; ++i) {
            if (!active[static_cast<std::size_t>(i)]) continue;
            const float* wu = W_unit.data() + static_cast<std::size_t>(i) * H;
            if (dot_f32(wu, mean_dir.data(), H) >= 0.25) {
              for (int h = 0; h < H; ++h) next_c[static_cast<std::size_t>(h)] += wu[h];
              ++cnt;
            }
          }
          if (cnt >= min_csize && normalize_in_place(next_c)) mean_dir = std::move(next_c);
        }
        const auto meval = evaluate_machinery_stats(X_orig, Nv, H, mean_dir, cfg, valid_prompt_ids,
                                                    num_distinct_prompts);
        if (meval.is_machinery) {
          const float dup_cos =
              max_cosine_against_set(mean_dir, existing_dirs, M, all_accepted_dirs, H);
          if (dup_cos < cfg.merge_cos_thresh) {
            discovered.push_back(RawProto{mean_dir, true});
            all_accepted_dirs.push_back(mean_dir);
          }
          peel_direction(mean_dir);
          recompute_cosine_matrix();
        }
      }
    }
  }

  // 3. Greedy spherical density seeding + spherical mean-shift + residual peeling.
  std::vector<uint8_t> tried_seed(static_cast<std::size_t>(Nv), 0);
  const int max_attempts = cfg.max_new_atoms + 12;
  for (int attempt = 0; attempt < max_attempts &&
                        static_cast<int>(discovered.size()) < cfg.max_new_atoms + 4;
       ++attempt) {
    int best_seed = -1;
    int best_deg = 0;
    double best_weight = -1.0;

    for (int i = 0; i < Nv; ++i) {
      if (!active[static_cast<std::size_t>(i)] || tried_seed[static_cast<std::size_t>(i)]) continue;
      int deg = 0;
      double weight = 0.0;
      const float* srow = S.data() + static_cast<std::size_t>(i) * Nv;
      for (int j = 0; j < Nv; ++j) {
        if (!active[static_cast<std::size_t>(j)]) continue;
        if (srow[j] >= cfg.seed_cos_thresh) {
          ++deg;
          weight += static_cast<double>(srow[j]);
        }
      }
      if (deg > best_deg || (deg == best_deg && weight > best_weight)) {
        best_deg = deg;
        best_weight = weight;
        best_seed = i;
      }
    }

    if (best_seed < 0 || best_deg < min_csize) break;

    // Initialize centroid from seed neighborhood.
    std::vector<float> c(static_cast<std::size_t>(H), 0.0f);
    const float* srow = S.data() + static_cast<std::size_t>(best_seed) * Nv;
    for (int j = 0; j < Nv; ++j) {
      if (!active[static_cast<std::size_t>(j)] || srow[j] < cfg.seed_cos_thresh) continue;
      const float* wj = W_unit.data() + static_cast<std::size_t>(j) * H;
      for (int h = 0; h < H; ++h) c[static_cast<std::size_t>(h)] += wj[h];
    }
    if (!normalize_in_place(c)) {
      tried_seed[static_cast<std::size_t>(best_seed)] = 1;
      continue;
    }

    // Spherical mean-shift refinement on W_unit.
    std::vector<int> members;
    double mean_cos = 0.0;
    const int k_iters = std::max(1, cfg.kmeans_iters);
    for (int it = 0; it < k_iters; ++it) {
      members.clear();
      mean_cos = 0.0;
      std::vector<float> next_c(static_cast<std::size_t>(H), 0.0f);
      for (int j = 0; j < Nv; ++j) {
        if (!active[static_cast<std::size_t>(j)]) continue;
        const float* wj = W_unit.data() + static_cast<std::size_t>(j) * H;
        const float d = static_cast<float>(dot_f32(wj, c.data(), H));
        if (d >= cfg.min_cohesion_cos) {
          members.push_back(j);
          mean_cos += static_cast<double>(d);
          for (int h = 0; h < H; ++h) next_c[static_cast<std::size_t>(h)] += wj[h];
        }
      }
      if (static_cast<int>(members.size()) < min_csize) break;
      mean_cos /= static_cast<double>(members.size());
      if (!normalize_in_place(next_c)) break;
      c = std::move(next_c);
    }

    // Re-evaluate final cohesion with converged c.
    members.clear();
    mean_cos = 0.0;
    for (int j = 0; j < Nv; ++j) {
      if (!active[static_cast<std::size_t>(j)]) continue;
      const float d = static_cast<float>(
          dot_f32(W_unit.data() + static_cast<std::size_t>(j) * H, c.data(), H));
      if (d >= cfg.min_cohesion_cos) {
        members.push_back(j);
        mean_cos += static_cast<double>(d);
      }
    }
    if (static_cast<int>(members.size()) < min_csize ||
        (mean_cos / static_cast<double>(members.size())) < static_cast<double>(cfg.min_cohesion_cos)) {
      tried_seed[static_cast<std::size_t>(best_seed)] = 1;
      continue;
    }

    const float dup_cos = max_cosine_against_set(c, existing_dirs, M, all_accepted_dirs, H);
    if (dup_cos < cfg.merge_cos_thresh) {
      const auto meval = evaluate_machinery_stats(X_orig, Nv, H, c, cfg, valid_prompt_ids,
                                                  num_distinct_prompts);
      discovered.push_back(RawProto{c, meval.is_machinery});
      all_accepted_dirs.push_back(c);
    }

    // Peel c from working pool so subsequent seeds uncover distinct orthogonal concepts.
    peel_direction(c);
    recompute_cosine_matrix();
  }

  if (discovered.empty()) return out;

  // 4. Joint 5-iter spherical k-means refinement for Candidate prototypes on X_clean
  //    (X_orig with existing library atoms and discovered Machinery directions peeled out).
  std::vector<float> X_clean = X_orig;
  std::vector<float> X_clean_unit = X_orig;
  std::vector<uint8_t> clean_active(static_cast<std::size_t>(Nv), 1);

  if (existing_dirs && M > 0) {
    for (int m = 0; m < M; ++m) {
      std::vector<float> ed(existing_dirs + static_cast<std::size_t>(m) * H,
                            existing_dirs + static_cast<std::size_t>(m + 1) * H);
      if (normalize_in_place(ed)) {
        peel_direction_cpu(X_clean, X_clean_unit, clean_active, ed, Nv, H, kMinResidualNorm);
      }
    }
  }
  for (const auto& p : discovered) {
    if (p.is_machinery) {
      peel_direction_cpu(X_clean, X_clean_unit, clean_active, p.dir, Nv, H, kMinResidualNorm);
    }
  }

  std::vector<int> cand_indices;
  for (int i = 0; i < static_cast<int>(discovered.size()); ++i) {
    if (!discovered[static_cast<std::size_t>(i)].is_machinery) cand_indices.push_back(i);
  }

  const int Nc = static_cast<int>(cand_indices.size());
  if (Nc > 0) {
    const int k_iters = std::max(1, cfg.kmeans_iters);
    for (int it = 0; it < k_iters; ++it) {
      std::vector<std::vector<float>> sums(static_cast<std::size_t>(Nc),
                                           std::vector<float>(static_cast<std::size_t>(H), 0.0f));
      std::vector<int> counts(static_cast<std::size_t>(Nc), 0);
      for (int i = 0; i < Nv; ++i) {
        if (!clean_active[static_cast<std::size_t>(i)]) continue;
        const float* xi = X_clean_unit.data() + static_cast<std::size_t>(i) * H;
        int best_k = -1;
        float best_d = cfg.min_cohesion_cos;
        for (int k = 0; k < Nc; ++k) {
          const auto& ck = discovered[static_cast<std::size_t>(cand_indices[static_cast<std::size_t>(k)])].dir;
          const float d = static_cast<float>(dot_f32(xi, ck.data(), H));
          if (d > best_d) {
            best_d = d;
            best_k = k;
          }
        }
        if (best_k >= 0) {
          counts[static_cast<std::size_t>(best_k)] += 1;
          auto& acc = sums[static_cast<std::size_t>(best_k)];
          for (int h = 0; h < H; ++h) acc[static_cast<std::size_t>(h)] += xi[h];
        }
      }
      for (int k = 0; k < Nc; ++k) {
        if (counts[static_cast<std::size_t>(k)] >= min_csize &&
            normalize_in_place(sums[static_cast<std::size_t>(k)])) {
          discovered[static_cast<std::size_t>(cand_indices[static_cast<std::size_t>(k)])].dir =
              std::move(sums[static_cast<std::size_t>(k)]);
        }
      }
    }
  }

  // 5. Finalize candidates: filter duplicates, compute exact statistics, exemplars, and silents.
  std::vector<std::vector<float>> final_dirs;
  for (const auto& p : discovered) {
    if (static_cast<int>(out.size()) >= cfg.max_new_atoms) break;
    const float dup = max_cosine_against_set(p.dir, existing_dirs, M, final_dirs, H);
    if (dup >= cfg.merge_cos_thresh) continue;

    const auto meval = evaluate_machinery_stats(X_orig, Nv, H, p.dir, cfg, valid_prompt_ids,
                                                num_distinct_prompts);
    const bool is_mach = p.is_machinery || meval.is_machinery;

    // Measure cluster cohesion against X_clean_unit (for Candidate) or X_orig (for Machinery).
    const float* eval_mat = is_mach ? X_orig.data() : X_clean_unit.data();
    int cluster_sz = 0;
    double cos_sum = 0.0;
    double energy_sum = 0.0;
    std::vector<std::pair<int, float>> member_acts;
    std::vector<int> silent_idx;

    for (int i = 0; i < Nv; ++i) {
      const int orig_i = valid_to_orig[static_cast<std::size_t>(i)];
      const float cos_orig = static_cast<float>(
          dot_f32(X_orig.data() + static_cast<std::size_t>(i) * H, p.dir.data(), H));
      const float cos_eval =
          (!is_mach && !clean_active[static_cast<std::size_t>(i)])
              ? 0.0f
              : static_cast<float>(dot_f32(eval_mat + static_cast<std::size_t>(i) * H, p.dir.data(), H));

      const float thresh = is_mach ? cfg.fire_cos_thresh : cfg.min_cohesion_cos;
      if (cos_eval >= thresh) {
        ++cluster_sz;
        cos_sum += static_cast<double>(cos_eval);
        const float raw_act = cos_orig * row_norms[static_cast<std::size_t>(i)];
        energy_sum += static_cast<double>(raw_act) * static_cast<double>(raw_act);
        if (raw_act > 0.0f) {
          member_acts.emplace_back(orig_i, raw_act);
        }
      } else if (cos_orig < 0.10f && cos_eval < 0.10f) {
        silent_idx.push_back(orig_i);
      }
    }

    if (cluster_sz < min_csize) continue;
    const float mean_c = static_cast<float>(cos_sum / static_cast<double>(cluster_sz));
    if (!is_mach && mean_c < cfg.min_cohesion_cos) continue;

    std::sort(member_acts.begin(), member_acts.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    HarvestedAtomCandidate hc;
    hc.direction = p.dir;
    hc.status = is_mach ? ConceptStatus::Machinery : ConceptStatus::Candidate;
    hc.cluster_size = cluster_sz;
    hc.firing_count = std::max(cluster_sz, meval.firing_count);
    hc.firing_freq = std::max(meval.firing_freq,
                              static_cast<float>(cluster_sz) / static_cast<float>(Nv));
    hc.intra_cluster_cos = mean_c;
    hc.context_specificity = meval.context_specificity;
    hc.mean_unexplained_energy = static_cast<float>(energy_sum / static_cast<double>(cluster_sz));
    hc.member_activations = std::move(member_acts);
    hc.silent_indices = std::move(silent_idx);

    final_dirs.push_back(hc.direction);
    out.push_back(std::move(hc));
  }

  return out;
}

float NonverbalEngine::compute_auroc(std::span<const float> pos_margins,
                                     std::span<const float> neg_margins) {
  if (pos_margins.empty() || neg_margins.empty()) return 0.5f;
  const std::size_t n_pos = pos_margins.size();
  const std::size_t n_neg = neg_margins.size();

  if (n_pos * n_neg <= 1000000ULL) {
    double wins = 0.0;
    for (float p : pos_margins) {
      for (float n : neg_margins) {
        if (p > n) wins += 1.0;
        else if (p == n) wins += 0.5;
      }
    }
    return static_cast<float>(wins / (static_cast<double>(n_pos) * static_cast<double>(n_neg)));
  }

  // O((P+N) log(P+N)) Mann-Whitney U with exact average-rank tie handling for large batches.
  struct Scored {
    float val;
    bool is_pos;
  };
  std::vector<Scored> all;
  all.reserve(n_pos + n_neg);
  for (float v : pos_margins) all.push_back({v, true});
  for (float v : neg_margins) all.push_back({v, false});
  std::sort(all.begin(), all.end(), [](const Scored& a, const Scored& b) { return a.val < b.val; });

  double rank_sum_pos = 0.0;
  std::size_t i = 0;
  while (i < all.size()) {
    std::size_t j = i + 1;
    while (j < all.size() && all[j].val == all[i].val) ++j;
    const double avg_rank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
    for (std::size_t k = i; k < j; ++k) {
      if (all[k].is_pos) rank_sum_pos += avg_rank;
    }
    i = j;
  }
  const double u_stat =
      rank_sum_pos - (static_cast<double>(n_pos) * static_cast<double>(n_pos + 1)) * 0.5;
  return static_cast<float>(
      std::clamp(u_stat / (static_cast<double>(n_pos) * static_cast<double>(n_neg)), 0.0, 1.0));
}

ConceptStatus NonverbalEngine::classify_autointerp_status(int firing_count, float heldout_auroc,
                                                          float shuffled_control_auroc) {
  if (heldout_auroc >= 0.78f && (heldout_auroc - shuffled_control_auroc) >= 0.18f) {
    return ConceptStatus::Verified;
  }
  if (firing_count >= 6 && heldout_auroc < 0.62f) {
    return ConceptStatus::Xeno;
  }
  return ConceptStatus::Candidate;
}

std::vector<float> NonverbalEngine::make_matched_orthogonal_control(
    std::span<const float> direction, uint64_t seed) {
  const int H = static_cast<int>(direction.size());
  std::vector<float> out(static_cast<std::size_t>(std::max(0, H)), 0.0f);
  if (H <= 1) return out;

  const double target_n2 = norm_sq_f32(direction.data(), H);
  if (target_n2 <= 1e-24) return out;
  const double target_norm = std::sqrt(target_n2);

  std::vector<double> u(static_cast<std::size_t>(H));
  for (int i = 0; i < H; ++i) u[static_cast<std::size_t>(i)] = static_cast<double>(direction[i]) / target_norm;

  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> v(static_cast<std::size_t>(H));
  for (int i = 0; i < H; ++i) v[static_cast<std::size_t>(i)] = nd(rng);

  auto orthogonalize = [&]() {
    for (int pass = 0; pass < 2; ++pass) {
      double dot = 0.0;
      for (int i = 0; i < H; ++i) dot += v[static_cast<std::size_t>(i)] * u[static_cast<std::size_t>(i)];
      for (int i = 0; i < H; ++i) v[static_cast<std::size_t>(i)] -= dot * u[static_cast<std::size_t>(i)];
    }
    double vn2 = 0.0;
    for (double x : v) vn2 += x * x;
    return std::sqrt(vn2);
  };

  double v_norm = orthogonalize();
  if (v_norm < 1e-10) {
    // Deterministic fallback to coordinate axis least aligned with u.
    int min_idx = 0;
    double min_abs = std::fabs(u[0]);
    for (int i = 1; i < H; ++i) {
      if (std::fabs(u[static_cast<std::size_t>(i)]) < min_abs) {
        min_abs = std::fabs(u[static_cast<std::size_t>(i)]);
        min_idx = i;
      }
    }
    std::fill(v.begin(), v.end(), 0.0);
    v[static_cast<std::size_t>(min_idx)] = 1.0;
    v_norm = orthogonalize();
  }

  const double scale = target_norm / std::max(v_norm, 1e-18);
  for (int i = 0; i < H; ++i) out[static_cast<std::size_t>(i)] = static_cast<float>(v[static_cast<std::size_t>(i)] * scale);
  return out;
}

}  // namespace autobrane
