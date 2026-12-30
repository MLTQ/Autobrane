#include "interp/breath_bridge.h"

#include "core/cuda_check.h"
#include "core/npz_io.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace autobrane {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Row-major DGEMM wrapper: C[m, n] = op(A) * op(B)
void dgemm_rm(cublasHandle_t blas, bool transA, bool transB, int m, int n, int k,
              const double* d_A, const double* d_B, double* d_C, double beta = 0.0) {
  const double alpha = 1.0;
  const int lda = transA ? m : k;
  const int ldb = transB ? k : n;
  const int ldc = n;
  AB_CUBLAS_CHECK(cublasDgemm(
      blas,
      transB ? CUBLAS_OP_T : CUBLAS_OP_N,
      transA ? CUBLAS_OP_T : CUBLAS_OP_N,
      n, m, k,
      &alpha,
      d_B, ldb,
      d_A, lda,
      &beta,
      d_C, ldc));
}

// Symmetric eigendecomposition of symmetric matrix S[n, n] via cuSOLVER.
// Returns ascending eigenvalues `evals[n]` and column-major eigenvectors `evecs_cm[n * n]`.
void gpu_syevd(cusolverDnHandle_t solver, int n, const double* d_S_in,
               std::vector<double>& evals, std::vector<double>& evecs_cm) {
  double* d_A = nullptr;
  double* d_W = nullptr;
  int* d_info = nullptr;
  const std::size_t nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
  AB_CUDA_CHECK(cudaMalloc(&d_A, nn * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_W, static_cast<std::size_t>(n) * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
  AB_CUDA_CHECK(cudaMemcpy(d_A, d_S_in, nn * sizeof(double), cudaMemcpyDeviceToDevice));

  int lwork = 0;
  AB_CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
      solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, d_A, n, d_W, &lwork));
  double* d_work = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_work, static_cast<std::size_t>(std::max(1, lwork)) * sizeof(double)));

  AB_CUSOLVER_CHECK(cusolverDnDsyevd(
      solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, d_A, n, d_W, d_work, lwork, d_info));
  int info = 0;
  AB_CUDA_CHECK(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));

  evals.resize(static_cast<std::size_t>(n));
  evecs_cm.resize(nn);
  AB_CUDA_CHECK(cudaMemcpy(evals.data(), d_W, static_cast<std::size_t>(n) * sizeof(double),
                           cudaMemcpyDeviceToHost));
  AB_CUDA_CHECK(cudaMemcpy(evecs_cm.data(), d_A, nn * sizeof(double), cudaMemcpyDeviceToHost));

  cudaFree(d_work);
  cudaFree(d_info);
  cudaFree(d_W);
  cudaFree(d_A);
  if (info != 0) {
    throw std::runtime_error("breath_bridge: cusolverDnDsyevd failed with info=" + std::to_string(info));
  }
}

// Square SVD of row-major M[k, k] via cuSOLVER. Returns row-major U[k, k], S[k], Vt[k, k].
void gpu_svd_sq_rm(cusolverDnHandle_t solver, int k, const double* h_M_rm,
                   std::vector<double>& U_rm, std::vector<double>& S, std::vector<double>& Vt_rm) {
  const std::size_t kk = static_cast<std::size_t>(k) * static_cast<std::size_t>(k);
  std::vector<double> A_cm(kk);
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < k; ++c) {
      A_cm[static_cast<std::size_t>(c) * k + r] = h_M_rm[static_cast<std::size_t>(r) * k + c];
    }
  }

  double *d_A = nullptr, *d_S = nullptr, *d_U = nullptr, *d_Vt = nullptr;
  int* d_info = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_A, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_S, static_cast<std::size_t>(k) * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_U, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_Vt, kk * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
  AB_CUDA_CHECK(cudaMemcpy(d_A, A_cm.data(), kk * sizeof(double), cudaMemcpyHostToDevice));

  int lwork = 0;
  AB_CUSOLVER_CHECK(cusolverDnDgesvd_bufferSize(solver, k, k, &lwork));
  double* d_work = nullptr;
  double* d_rwork = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_work, static_cast<std::size_t>(std::max(1, lwork)) * sizeof(double)));
  AB_CUDA_CHECK(cudaMalloc(&d_rwork, static_cast<std::size_t>(std::max(1, k - 1)) * sizeof(double)));

  AB_CUSOLVER_CHECK(cusolverDnDgesvd(solver, 'A', 'A', k, k, d_A, k, d_S, d_U, k, d_Vt, k,
                                     d_work, lwork, d_rwork, d_info));
  int info = 0;
  AB_CUDA_CHECK(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));

  std::vector<double> U_cm(kk), Vt_cm(kk);
  S.resize(static_cast<std::size_t>(k));
  AB_CUDA_CHECK(cudaMemcpy(S.data(), d_S, static_cast<std::size_t>(k) * sizeof(double), cudaMemcpyDeviceToHost));
  AB_CUDA_CHECK(cudaMemcpy(U_cm.data(), d_U, kk * sizeof(double), cudaMemcpyDeviceToHost));
  AB_CUDA_CHECK(cudaMemcpy(Vt_cm.data(), d_Vt, kk * sizeof(double), cudaMemcpyDeviceToHost));

  cudaFree(d_rwork);
  cudaFree(d_work);
  cudaFree(d_info);
  cudaFree(d_Vt);
  cudaFree(d_U);
  cudaFree(d_S);
  cudaFree(d_A);
  if (info != 0) {
    throw std::runtime_error("breath_bridge: cusolverDnDgesvd failed with info=" + std::to_string(info));
  }

  U_rm.resize(kk);
  Vt_rm.resize(kk);
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < k; ++c) {
      U_rm[static_cast<std::size_t>(r) * k + c] = U_cm[static_cast<std::size_t>(c) * k + r];
      Vt_rm[static_cast<std::size_t>(r) * k + c] = Vt_cm[static_cast<std::size_t>(c) * k + r];
    }
  }
}

int read_scalar_i32(const NpyArray& a) {
  if (a.raw.size() >= sizeof(int32_t) && (a.descr.find("i4") != std::string::npos)) {
    int32_t v = 0;
    std::memcpy(&v, a.raw.data(), sizeof(int32_t));
    return static_cast<int>(v);
  }
  if (a.raw.size() >= sizeof(int64_t) && (a.descr.find("i8") != std::string::npos)) {
    int64_t v = 0;
    std::memcpy(&v, a.raw.data(), sizeof(int64_t));
    return static_cast<int>(v);
  }
  auto vf = a.to_f32();
  return vf.empty() ? 0 : static_cast<int>(std::lround(vf[0]));
}

float read_scalar_f32(const NpyArray& a) {
  auto vf = a.to_f32();
  return vf.empty() ? 0.0f : vf[0];
}

}  // namespace

void materialize_breath_spec(const BreathBridgeData& br, float alpha_id, LoopBreathSpec& dst) {
  if (!br.valid()) {
    throw std::invalid_argument("Cannot materialize invalid BreathBridgeData");
  }
  const int R = br.rank;
  const int H = br.hidden_dim;
  dst.rank = R;
  dst.alpha_id = alpha_id;
  dst.mu_in = br.mu_e;
  dst.mu_out = br.mu_b;
  dst.A = br.V;  // [R, H]
  dst.B_T.assign(static_cast<std::size_t>(R) * static_cast<std::size_t>(H), 0.0f);

  // M = Q_proc - alpha_id * I_R  [R, R]
  // B_T = M^T @ V  [R, H]:  B_T[r, h] = sum_k M[k, r] * V[k, h]
  for (int k = 0; k < R; ++k) {
    const float* v_row = br.V.data() + static_cast<std::size_t>(k) * H;
    const float* q_row = br.Q_proc.data() + static_cast<std::size_t>(k) * R;
    for (int r = 0; r < R; ++r) {
      const float m_kr = q_row[r] - (k == r ? alpha_id : 0.0f);
      if (m_kr == 0.0f) continue;
      float* bt_row = dst.B_T.data() + static_cast<std::size_t>(r) * H;
      for (int h = 0; h < H; ++h) {
        bt_row[h] += m_kr * v_row[h];
      }
    }
  }
  dst.bridge_lora_tag = br.lora_tag;
}

BreathBridgeData load_breath_bridge_npz(const std::filesystem::path& path) {
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("Breath bridge file not found: " + path.string());
  }
  const auto npz = load_npz(path);
  auto req_arr = [&](const char* key) -> const NpyArray& {
    auto it = npz.find(key);
    if (it == npz.end()) {
      throw std::runtime_error("Breath bridge NPZ missing required tensor '" + std::string(key) +
                               "': " + path.string());
    }
    return it->second;
  };

  BreathBridgeData br;
  br.mu_e = req_arr("mu_e").to_f32();
  br.mu_b = req_arr("mu_b").to_f32();
  const auto& v_arr = req_arr("V");
  const auto& q_arr = req_arr("Q_proc");
  br.V = v_arr.to_f32();
  br.Q_proc = q_arr.to_f32();

  if (v_arr.shape.size() != 2 || q_arr.shape.size() != 2) {
    throw std::runtime_error("Breath bridge NPZ expects 2D V [R,H] and Q_proc [R,R]: " + path.string());
  }
  br.rank = static_cast<int>(v_arr.shape[0]);
  br.hidden_dim = static_cast<int>(v_arr.shape[1]);
  if (static_cast<int>(q_arr.shape[0]) != br.rank || static_cast<int>(q_arr.shape[1]) != br.rank ||
      static_cast<int>(br.mu_e.size()) != br.hidden_dim || static_cast<int>(br.mu_b.size()) != br.hidden_dim) {
    throw std::runtime_error("Breath bridge NPZ dimension mismatch in " + path.string());
  }

  if (auto it = npz.find("n_tokens"); it != npz.end()) {
    br.n_tokens = read_scalar_i32(it->second);
  }
  if (auto it = npz.find("raw_cos"); it != npz.end()) {
    br.raw_cos_e2_b1 = read_scalar_f32(it->second);
    br.phase_angle_deg = static_cast<float>(
        std::acos(std::clamp(static_cast<double>(br.raw_cos_e2_b1), -1.0, 1.0)) * 180.0 / kPi);
  }
  if (auto it = npz.find("aligned_cos"); it != npz.end()) {
    br.aligned_cos_e2_b1 = read_scalar_f32(it->second);
  }
  if (auto it = npz.find("lora_tag"); it != npz.end()) {
    auto strs = it->second.to_strings();
    if (!strs.empty()) br.lora_tag = strs[0];
  } else {
    // Infer tag from conventional filenames if saved by Python calibration script
    const std::string stem = path.stem().string();
    if (stem.find("base_") != std::string::npos || stem.find("_base_") != std::string::npos) {
      br.lora_tag = "base";
    }
  }
  return br;
}

void save_breath_bridge_npz(const BreathBridgeData& br, const std::filesystem::path& path) {
  if (!br.valid()) {
    throw std::invalid_argument("Cannot save invalid BreathBridgeData");
  }
  std::unordered_map<std::string, NpyArray> out;
  out["mu_e"] = NpyArray::from_f32({br.hidden_dim}, br.mu_e.data());
  out["mu_b"] = NpyArray::from_f32({br.hidden_dim}, br.mu_b.data());
  out["V"] = NpyArray::from_f32({br.rank, br.hidden_dim}, br.V.data());
  out["Q_proc"] = NpyArray::from_f32({br.rank, br.rank}, br.Q_proc.data());
  const int32_t nt = br.n_tokens;
  out["n_tokens"] = NpyArray::from_i32({1}, &nt);
  out["raw_cos"] = NpyArray::from_f32({1}, &br.raw_cos_e2_b1);
  out["aligned_cos"] = NpyArray::from_f32({1}, &br.aligned_cos_e2_b1);
  if (!br.lora_tag.empty()) {
    out["lora_tag"] = NpyArray::from_strings({br.lora_tag});
  }
  save_npz_atomic(out, path, /*compress=*/false);
}

BreathBridgeData fit_breath_bridge_procrustes_gpu(int device_id,
                                                  const float* interleaved_b1_e2,
                                                  int n_tokens,
                                                  int hidden_dim,
                                                  int rank,
                                                  const std::string& lora_tag) {
  if (!interleaved_b1_e2 || n_tokens < 16 || hidden_dim <= 0) {
    throw std::invalid_argument("fit_breath_bridge_procrustes_gpu: invalid input dimensions");
  }
  const int R = std::clamp(rank, 1, std::min({256, hidden_dim, n_tokens}));
  const int N = n_tokens;
  const int H = hidden_dim;

  // 1. Unit-normalize B1 and E[2] in FP64, measure raw cosine & means
  const std::size_t nh = static_cast<std::size_t>(N) * static_cast<std::size_t>(H);
  std::vector<double> Ub(nh), Ue(nh);
  std::vector<double> mu_b(static_cast<std::size_t>(H), 0.0);
  std::vector<double> mu_e(static_cast<std::size_t>(H), 0.0);
  double raw_cos_sum = 0.0;

  for (int i = 0; i < N; ++i) {
    const float* b_src = interleaved_b1_e2 + (static_cast<std::size_t>(i) * 2 + 0) * H;
    const float* e_src = interleaved_b1_e2 + (static_cast<std::size_t>(i) * 2 + 1) * H;
    double sb = 0.0, se = 0.0;
    for (int j = 0; j < H; ++j) {
      const double bv = std::isfinite(b_src[j]) ? static_cast<double>(b_src[j]) : 0.0;
      const double ev = std::isfinite(e_src[j]) ? static_cast<double>(e_src[j]) : 0.0;
      sb += bv * bv;
      se += ev * ev;
    }
    const double inv_b = 1.0 / std::sqrt(sb + 1e-12);
    const double inv_e = 1.0 / std::sqrt(se + 1e-12);
    double dot = 0.0;
    double* ub_row = Ub.data() + static_cast<std::size_t>(i) * H;
    double* ue_row = Ue.data() + static_cast<std::size_t>(i) * H;
    for (int j = 0; j < H; ++j) {
      const double u_b = (std::isfinite(b_src[j]) ? static_cast<double>(b_src[j]) : 0.0) * inv_b;
      const double u_e = (std::isfinite(e_src[j]) ? static_cast<double>(e_src[j]) : 0.0) * inv_e;
      ub_row[j] = u_b;
      ue_row[j] = u_e;
      mu_b[static_cast<std::size_t>(j)] += u_b;
      mu_e[static_cast<std::size_t>(j)] += u_e;
      dot += u_b * u_e;
    }
    raw_cos_sum += dot;
  }
  const double inv_n = 1.0 / static_cast<double>(N);
  for (int j = 0; j < H; ++j) {
    mu_b[static_cast<std::size_t>(j)] *= inv_n;
    mu_e[static_cast<std::size_t>(j)] *= inv_n;
  }
  const double raw_cos = raw_cos_sum * inv_n;

  // Center Xb = Ub - mu_b, Xe = Ue - mu_e
  std::vector<double> Xb(nh), Xe(nh);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < H; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * H + j;
      Xb[idx] = Ub[idx] - mu_b[static_cast<std::size_t>(j)];
      Xe[idx] = Ue[idx] - mu_e[static_cast<std::size_t>(j)];
    }
  }

  // 2. GPU shared covariance C = Xb^T Xb + Xe^T Xe [H, H], top-R eigenvectors V [R, H]
  if (device_id >= 0) {
    AB_CUDA_CHECK(cudaSetDevice(device_id));
  }
  cublasHandle_t blas = nullptr;
  cusolverDnHandle_t solver = nullptr;
  AB_CUBLAS_CHECK(cublasCreate(&blas));
  AB_CUSOLVER_CHECK(cusolverDnCreate(&solver));

  double *d_Xb = nullptr, *d_Xe = nullptr, *d_C = nullptr;
  double *d_V = nullptr, *d_Zb = nullptr, *d_Ze = nullptr, *d_M = nullptr;
  auto cleanup = [&]() {
    if (d_M) cudaFree(d_M);
    if (d_Ze) cudaFree(d_Ze);
    if (d_Zb) cudaFree(d_Zb);
    if (d_V) cudaFree(d_V);
    if (d_C) cudaFree(d_C);
    if (d_Xe) cudaFree(d_Xe);
    if (d_Xb) cudaFree(d_Xb);
    if (solver) cusolverDnDestroy(solver);
    if (blas) cublasDestroy(blas);
  };

  std::vector<double> V_rm(static_cast<std::size_t>(R) * H);
  std::vector<double> Q_rm(static_cast<std::size_t>(R) * R);

  try {
    const std::size_t hh = static_cast<std::size_t>(H) * H;
    const std::size_t nr = static_cast<std::size_t>(N) * R;
    const std::size_t rr = static_cast<std::size_t>(R) * R;

    AB_CUDA_CHECK(cudaMalloc(&d_Xb, nh * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Xe, nh * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_C, hh * sizeof(double)));
    AB_CUDA_CHECK(cudaMemcpy(d_Xb, Xb.data(), nh * sizeof(double), cudaMemcpyHostToDevice));
    AB_CUDA_CHECK(cudaMemcpy(d_Xe, Xe.data(), nh * sizeof(double), cudaMemcpyHostToDevice));

    // C = Xb^T Xb + Xe^T Xe
    dgemm_rm(blas, true, false, H, H, N, d_Xb, d_Xb, d_C, 0.0);
    dgemm_rm(blas, true, false, H, H, N, d_Xe, d_Xe, d_C, 1.0);

    std::vector<double> evals, evecs_cm;
    gpu_syevd(solver, H, d_C, evals, evecs_cm);
    cudaFree(d_C);
    d_C = nullptr;

    // Top-R eigenvectors are the LAST R columns of evecs_cm (ascending order -> pick H-1 down to H-R)
    for (int r = 0; r < R; ++r) {
      const int col = H - 1 - r;
      const double* src_col = evecs_cm.data() + static_cast<std::size_t>(col) * H;
      double* dst_row = V_rm.data() + static_cast<std::size_t>(r) * H;
      std::memcpy(dst_row, src_col, static_cast<std::size_t>(H) * sizeof(double));
    }

    // 3. Project Zb = Xb @ V^T [N, R], Ze = Xe @ V^T [N, R], M = Zb^T @ Ze [R, R]
    AB_CUDA_CHECK(cudaMalloc(&d_V, V_rm.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Zb, nr * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_Ze, nr * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_M, rr * sizeof(double)));
    AB_CUDA_CHECK(cudaMemcpy(d_V, V_rm.data(), V_rm.size() * sizeof(double), cudaMemcpyHostToDevice));

    dgemm_rm(blas, false, true, N, R, H, d_Xb, d_V, d_Zb, 0.0);
    dgemm_rm(blas, false, true, N, R, H, d_Xe, d_V, d_Ze, 0.0);
    dgemm_rm(blas, true, false, R, R, N, d_Zb, d_Ze, d_M, 0.0);

    std::vector<double> h_M(rr);
    AB_CUDA_CHECK(cudaMemcpy(h_M.data(), d_M, rr * sizeof(double), cudaMemcpyDeviceToHost));

    // 4. Orthogonal Procrustes: SVD(M) = U S Vt => Q_proc = U @ Vt [R, R]
    std::vector<double> U_rm, S_p, Vt_rm;
    gpu_svd_sq_rm(solver, R, h_M.data(), U_rm, S_p, Vt_rm);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < R; ++c) {
        double acc = 0.0;
        for (int k = 0; k < R; ++k) {
          acc += U_rm[static_cast<std::size_t>(r) * R + k] * Vt_rm[static_cast<std::size_t>(k) * R + c];
        }
        Q_rm[static_cast<std::size_t>(r) * R + c] = acc;
      }
    }
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }

  // 5. Pack FP32 BreathBridgeData & compute post-alignment cosine diagnostic on sample tokens
  BreathBridgeData br;
  br.rank = R;
  br.hidden_dim = H;
  br.n_tokens = N;
  br.raw_cos_e2_b1 = static_cast<float>(raw_cos);
  br.phase_angle_deg = static_cast<float>(std::acos(std::clamp(raw_cos, -1.0, 1.0)) * 180.0 / kPi);
  br.lora_tag = lora_tag;
  br.mu_e.resize(static_cast<std::size_t>(H));
  br.mu_b.resize(static_cast<std::size_t>(H));
  br.V.resize(V_rm.size());
  br.Q_proc.resize(Q_rm.size());
  for (int j = 0; j < H; ++j) {
    br.mu_e[static_cast<std::size_t>(j)] = static_cast<float>(mu_e[static_cast<std::size_t>(j)]);
    br.mu_b[static_cast<std::size_t>(j)] = static_cast<float>(mu_b[static_cast<std::size_t>(j)]);
  }
  for (std::size_t i = 0; i < V_rm.size(); ++i) br.V[i] = static_cast<float>(V_rm[i]);
  for (std::size_t i = 0; i < Q_rm.size(); ++i) br.Q_proc[i] = static_cast<float>(Q_rm[i]);

  // Measure aligned cosine on up to 512 strided tokens for fast exact telemetry
  LoopBreathSpec tmp;
  materialize_breath_spec(br, /*alpha_id=*/0.0f, tmp);
  const int stride = std::max(1, N / 512);
  double aligned_sum = 0.0;
  int eval_cnt = 0;
  std::vector<double> z(static_cast<std::size_t>(R));
  std::vector<double> u(static_cast<std::size_t>(H));
  for (int i = 0; i < N; i += stride) {
    const double* xe_row = Xe.data() + static_cast<std::size_t>(i) * H;
    const double* ub_row = Ub.data() + static_cast<std::size_t>(i) * H;
    for (int r = 0; r < R; ++r) {
      const float* a_row = tmp.A.data() + static_cast<std::size_t>(r) * H;
      double acc = 0.0;
      for (int h = 0; h < H; ++h) acc += static_cast<double>(a_row[h]) * xe_row[h];
      z[static_cast<std::size_t>(r)] = acc;
    }
    double norm2 = 0.0;
    for (int h = 0; h < H; ++h) {
      double acc = mu_b[static_cast<std::size_t>(h)];
      for (int r = 0; r < R; ++r) {
        acc += z[static_cast<std::size_t>(r)] * static_cast<double>(tmp.B_T[static_cast<std::size_t>(r) * H + h]);
      }
      u[static_cast<std::size_t>(h)] = acc;
      norm2 += acc * acc;
    }
    const double inv_u = 1.0 / std::sqrt(norm2 + 1e-12);
    double dot = 0.0;
    for (int h = 0; h < H; ++h) dot += (u[static_cast<std::size_t>(h)] * inv_u) * ub_row[h];
    aligned_sum += dot;
    ++eval_cnt;
  }
  br.aligned_cos_e2_b1 = eval_cnt > 0 ? static_cast<float>(aligned_sum / eval_cnt) : 0.0f;
  return br;
}

std::vector<std::string> default_breath_calibration_prompts() {
  return {
      // 1. Formal logic & mathematics
      "Prove that there are infinitely many prime numbers congruent to 3 modulo 4. Suppose for contradiction that p_1, ..., p_k are all such primes, and consider N = 4 * p_1 * ... * p_k - 1. Because N is odd and congruent to 3 mod 4, it cannot be a product solely of primes congruent to 1 mod 4.",
      "Consider a linear operator T on a finite-dimensional real inner product space V. If T is self-adjoint, the Spectral Theorem guarantees an orthonormal basis of eigenvectors with real eigenvalues, and the Rayleigh quotient achieves its extrema on the unit sphere at the extremal eigenvectors.",
      "In propositional calculus, the contrapositive of (P -> Q) is (~Q -> ~P), which is logically equivalent across all truth assignments. By contrast, the converse (Q -> P) and inverse (~P -> ~Q) are equivalent to each other but independent of the original implication.",
      "Suppose an urn contains 7 cobalt spheres and 5 amber spheres. Three spheres are drawn sequentially without replacement. The probability of drawing exactly two cobalt spheres and one amber sphere equals C(7,2)*C(5,1)/C(12,3) = 21*5/220 = 21/44.",
      "To solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with initial conditions a_0 = 2 and a_1 = 5, factor the characteristic polynomial r^2 - 5r + 6 = (r - 2)(r - 3) = 0, giving a_n = 2^n + 3^n for all integers n >= 0.",
      "Let f: X -> X be a contraction mapping on a complete metric space (X, d) with Lipschitz constant L < 1. By the Banach fixed-point theorem, repeated iteration x_{k+1} = f(x_k) converges geometrically to the unique fixed point x* with error bounded by L^k / (1 - L) * d(x_1, x_0).",
      // 2. Algorithms & software engineering
      "def dijkstra(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, 10**18):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
      "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not intervals:\n        return []\n    intervals = sorted(intervals)\n    out = [intervals[0]]\n    for lo, hi in intervals[1:]:\n        prev_lo, prev_hi = out[-1]\n        if lo <= prev_hi:\n            out[-1] = (prev_lo, max(prev_hi, hi))\n        else:\n            out.append((lo, hi))\n    return out\n",
      "template <typename T>\nclass RingBuffer {\n  std::vector<T> buf_;\n  std::atomic<size_t> head_{0}, tail_{0};\npublic:\n  explicit RingBuffer(size_t cap) : buf_(cap) {}\n  bool try_push(const T& v) {\n    size_t t = tail_.load(std::memory_order_relaxed);\n    size_t next = (t + 1) % buf_.size();\n    if (next == head_.load(std::memory_order_acquire)) return false;\n    buf_[t] = v;\n    tail_.store(next, std::memory_order_release);\n    return true;\n  }\n};\n",
      "diff --git a/src/cache.rs b/src/cache.rs\n--- a/src/cache.rs\n+++ b/src/cache.rs\n@@ -114,7 +114,7 @@ impl LruCache {\n-    if self.entries.len() > self.cap {\n+    if self.entries.len() >= self.cap && !self.entries.contains_key(&key) {\n         self.evict_oldest();\n     }\n",
      "SELECT tenant_id, COUNT(*) AS failures, PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95\nFROM rpc_events WHERE status_code >= 500 AND ts >= NOW() - INTERVAL '15 minutes'\nGROUP BY tenant_id HAVING COUNT(*) > 25 ORDER BY p95 DESC LIMIT 10;\n",
      "def resolve_retry_policy(env: dict[str, str], base_ms: int) -> dict[int, int]:\n    mult = float(env.get('RETRY_SCALE', '1.5'))\n    jitter = int(env.get('JITTER_MS', '40'))\n    cap = int(env.get('MAX_BACKOFF_MS', '12000'))\n    return {'initial_ms': min(cap, int(base_ms * mult) + jitter), 'cap_ms': cap}\n",
      // 3. Systems, SRE logs, YAML manifests, & structured JSON tool calls
      "{\"tool\": \"read_file\", \"arguments\": {\"path\": \"/srv/app/config/prod.yaml\", \"start_line\": 42, \"end_line\": 120}}\n{\"status\": \"ok\", \"sha256\": \"9f86d081884c7d659a2feaa0c55ad015\", \"port\": 8443, \"region\": \"us-west-2\"}\n{\"tool\": \"apply_patch\", \"arguments\": {\"file\": \"router.py\", \"line\": 88, \"old\": \"timeout=300\", \"new\": \"timeout=750\"}}\n",
      "2026-04-12T08:14:22Z INFO  gateway[pid=4821] upstream=billing-v3 req_id=tx_7f3a91c2 latency_ms=412 status=200\n2026-04-12T08:14:23Z WARN  gateway[pid=4821] circuit_breaker=half_open retry_budget=0.15 node=eu-central-1b\n2026-04-12T08:14:24Z ERROR worker[pid=4839] checksum_mismatch expected=0x4a91f00e actual=0x4a91f00f shard=17\n",
      "SERVICE_MANIFEST_V4:\n  auth-edge: {port: 9011, tls: true, token_ttl_sec: 1800, failover: auth-edge-dr}\n  kv-index:  {port: 9044, shards: 16, replication: 3, key_prefix: 'idx_99a4_'}\n  scheduler: {port: 9088, max_inflight: 256, queue_mode: 'fifo_strict'}\n",
      "To mitigate head-of-line blocking in HTTP/2 over lossy wireless links, QUIC moves stream multiplexing onto UDP with independent per-stream flow control and 1-RTT cryptographic handshakes integrating TLS 1.3 key exchange directly into transport setup.",
      // 4. Physics, electrical engineering, security, & neuroscience
      "In a damped harmonic oscillator governed by m x'' + c x' + k x = 0, the damping ratio zeta = c / (2 sqrt(m k)) separates underdamped oscillation (zeta < 1), critical damping (zeta = 1), and overdamped exponential decay (zeta > 1) without overshoot.",
      "An operational amplifier wired as an inverting integrator with input resistor R and feedback capacitor C produces V_out(t) = -(1 / RC) * integral(V_in(tau) dtau). Adding a large parallel bleeder resistor prevents DC input offset voltage from saturating the output rail.",
      "Public-key TLS authentication relies on binding a server's ephemeral Diffie-Hellman key share with a signature from a leaf certificate chained to a trusted root authority, providing both endpoint authentication and forward secrecy against later key compromise.",
      "During slow-wave sleep, hippocampal sharp-wave ripples coordinate compressed temporal replay of waking place-cell sequences, driving spindle-coupled synaptic consolidation into distributed neocortical associative networks.",
      // 5. Multi-step word problems & analytical reasoning
      "A regional warehouse ships 140 crates on Monday, 25% more on Tuesday, and 30 fewer crates on Wednesday than on Tuesday. On Tuesday it ships 140 * 1.25 = 175 crates, and on Wednesday 175 - 30 = 145 crates, totaling 140 + 175 + 145 = 460 crates across all three days.",
      "Two freight trains depart stations 540 kilometers apart heading toward each other on parallel tracks. Train A travels at 85 km/h while Train B leaves one hour later at 95 km/h. After one hour the remaining gap is 455 km, which closes at 180 km/h in 2.528 hours.",
      "When comparing two estimators with identical asymptotic consistency, the bias-variance decomposition MSE = Bias^2 + Variance shows that introducing modest shrinkage can reduce total expected error whenever the variance reduction exceeds the squared bias penalty.",
      // 6. Narrative & technical expository prose
      "Before dawn on the high desert plateau, the calibration crew walked the gravel ridge between thirty-two parabolic antennas, tightening waveguide flanges and checking cryogenic receiver temperatures against the correlator telemetry screen.",
      "A ship's chronometer solved the longitude problem not by inventing new celestial mechanics, but by preserving an accurate reference phase from the home port across months of pitch, roll, salt humidity, and shifting cabin temperatures.",
      "When debugging intermittent memory corruption in GPU kernels, isolating whether the fault occurs during graph capture or graph replay immediately narrows the search space between invalid device pointer lifetimes and unsynchronized stream hazards.",
      "In database storage engines, log-structured merge trees convert random small updates into sequential disk writes at the cost of periodic background compaction and read amplification across sorted string tables.",
      "Counterfactual reasoning requires holding upstream causal mechanisms fixed while surgically replacing a single variable's structural equation, distinguishing interventional distributions P(Y | do(X = x)) from ordinary observational conditioning P(Y | X = x).",
  };
}

std::string make_breath_lora_tag(const std::string& lora_name, bool lora_active, float lora_scale) {
  if (!lora_active || lora_name.empty() || std::abs(lora_scale) < 1e-4f) {
    return "base";
  }
  std::string clean;
  clean.reserve(lora_name.size());
  for (unsigned char ch : lora_name) {
    if (std::isalnum(ch) || ch == '-' || ch == '_') clean.push_back(static_cast<char>(ch));
    else clean.push_back('_');
  }
  if (clean.size() > 40) clean.resize(40);
  std::ostringstream oss;
  oss << "lora_" << clean << "_s" << std::fixed << std::setprecision(2) << lora_scale;
  return oss.str();
}

}  // namespace autobrane
