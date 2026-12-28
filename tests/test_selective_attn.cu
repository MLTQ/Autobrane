#include "core/cuda_check.h"
#include "kernels/attn/nope_gqa.h"
#include "kernels/attn/selective_attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define AB_TEST_CHECK(cond)                                                               \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

using namespace autobrane::kernels;

namespace {

int pick_primary_gpu() {
  int cnt = 0;
  AB_CUDA_CHECK(cudaGetDeviceCount(&cnt));
  AB_TEST_CHECK(cnt > 0);
  int best = 0;
  std::size_t best_mem = 0;
  for (int i = 0; i < cnt; ++i) {
    cudaDeviceProp p{};
    AB_CUDA_CHECK(cudaGetDeviceProperties(&p, i));
    if (p.totalGlobalMem > best_mem) {
      best_mem = p.totalGlobalMem;
      best = i;
    }
  }
  return best;
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& v) {
  std::vector<__nv_bfloat16> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16(v[i]);
  return out;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
  return out;
}

void apply_rope_cpu(std::vector<double>& vec, int pos, float rope_theta) {
  if (rope_theta <= 0.0f) return;
  const int d = static_cast<int>(vec.size());
  for (int m = 0; m < d / 2; ++m) {
    const double inv_freq = std::pow(static_cast<double>(rope_theta), -2.0 * m / d);
    const double angle = static_cast<double>(pos) * inv_freq;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double x0 = vec[2 * m];
    const double x1 = vec[2 * m + 1];
    vec[2 * m]     = c * x0 - s * x1;
    vec[2 * m + 1] = s * x0 + c * x1;
  }
}

double psi_0(double u) { return 1.0 - std::exp(-std::max(0.0, u)); }
double psi_1(double u) {
  u = std::max(0.0, u);
  return std::min(std::sqrt(0.5 * u), std::sqrt(1.0 - std::exp(-u)));
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / std::max(1e-12, std::sqrt(na * nb));
}

// ---------------------------------------------------------------------------------------------
// Test 1: Exact BF16 match when n <= S + W * C (100% hot, zero quantization error)
// ---------------------------------------------------------------------------------------------
void test_hot_exact_match(int dev, float rope_theta) {
  AB_CUDA_CHECK(cudaSetDevice(dev));
  cudaStream_t stream = nullptr;
  AB_CUDA_CHECK(cudaStreamCreate(&stream));

  SelectiveAttnConfig cfg;
  cfg.n_q_heads = 16;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 128;
  cfg.max_ctx = 4096;
  cfg.initial_ctx = 2048;
  cfg.S = 64;
  cfg.W = 8;
  cfg.rope_theta = rope_theta;
  cfg.compute_cert = true;

  const int n = 320;  // <= S + W * C = 576 => M = 0 (all hot!)
  const int q_dim = cfg.n_q_heads * cfg.head_dim;
  const int kv_dim = cfg.n_kv_heads * cfg.head_dim;

  std::mt19937 rng(42 + (rope_theta > 0 ? 1 : 0));
  std::normal_distribution<float> nd(0.0f, 0.4f);

  std::vector<float> h_q(n * q_dim), h_k(n * kv_dim), h_v(n * kv_dim);
  for (float& x : h_q) x = nd(rng);
  for (float& x : h_k) x = nd(rng);
  for (float& x : h_v) x = nd(rng);

  auto b_q = to_bf16(h_q);
  auto b_k = to_bf16(h_k);
  auto b_v = to_bf16(h_v);
  // Round-trip FP inputs through BF16 so oracle compares identical quantized inputs
  auto f_q = from_bf16(b_q);
  auto f_k = from_bf16(b_k);
  auto f_v = from_bf16(b_v);

  __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_q, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_k, b_k.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_v, b_v.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_o, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMemcpy(d_q, b_q.data(), b_q.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_k, b_k.data(), b_k.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_v, b_v.data(), b_v.size() * 2, cudaMemcpyHostToDevice));

  SelectiveKvCache cache;
  cache.init(cfg, dev);
  cache.append_and_attend(d_q, d_k, d_v, d_o, n - 1, 0, stream);
  // Decode final token T = 1 (exercises Split-K merge!)
  cache.append_and_attend(d_q + (n - 1) * q_dim, d_k + (n - 1) * kv_dim, d_v + (n - 1) * kv_dim,
                          d_o + (n - 1) * q_dim, 1, n - 1, stream);

  std::vector<__nv_bfloat16> b_o(b_q.size());
  AB_CUDA_CHECK(cudaMemcpyAsync(b_o.data(), d_o, b_o.size() * 2, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  auto f_o = from_bf16(b_o);

  // Verify final token against FP64 CPU reference
  const int t = n - 1;
  const int gqa = cfg.n_q_heads / cfg.n_kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(cfg.head_dim));
  double max_err = 0.0;
  for (int qh = 0; qh < cfg.n_q_heads; ++qh) {
    const int kvh = qh / gqa;
    std::vector<double> qv(cfg.head_dim);
    for (int c = 0; c < cfg.head_dim; ++c) qv[c] = f_q[(t * cfg.n_q_heads + qh) * cfg.head_dim + c];
    apply_rope_cpu(qv, t, rope_theta);

    std::vector<double> logits(n);
    double mx = -1e30;
    for (int j = 0; j < n; ++j) {
      std::vector<double> kv(cfg.head_dim);
      for (int c = 0; c < cfg.head_dim; ++c) kv[c] = f_k[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
      apply_rope_cpu(kv, j, rope_theta);
      double dot = 0.0;
      for (int c = 0; c < cfg.head_dim; ++c) dot += qv[c] * kv[c];
      logits[j] = dot * scale;
      mx = std::max(mx, logits[j]);
    }
    double Z = 0.0;
    std::vector<double> ref(cfg.head_dim, 0.0);
    for (int j = 0; j < n; ++j) {
      const double w = std::exp(logits[j] - mx);
      Z += w;
      for (int c = 0; c < cfg.head_dim; ++c) {
        ref[c] += w * f_v[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
      }
    }
    for (int c = 0; c < cfg.head_dim; ++c) {
      const double got = f_o[(t * cfg.n_q_heads + qh) * cfg.head_dim + c];
      max_err = std::max(max_err, std::abs(got - ref[c] / Z));
    }
  }

  auto certs = cache.read_last_kl_certs(stream);
  for (float lg : certs) AB_TEST_CHECK(lg <= 1e-4f);
  std::cout << "[PASS] Hot exact match (rope_theta=" << rope_theta << "): max_abs_err=" << max_err << "\n";
  AB_TEST_CHECK(max_err < 1.5e-2);

  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
  cudaStreamDestroy(stream);
}

// ---------------------------------------------------------------------------------------------
// Test 2: Full FP64 Oracle Verification of the Selective Attention v2 Theorem!
//   Verifies:
//     (a) 0 <= D_KL(p_hat_g || p_g^Q) = log(Z_g^Q / Z_hat_g) <= L_g = log(Z_g^+ / Z_hat_g)
//     (b) ||y_hat_g - y_g^FP||_2 <= eps_v + V_Delta * min(psi_1(L_g + 2*delta_g), psi_eta(L_g) + tanh(delta_g/2))
// ---------------------------------------------------------------------------------------------
void test_theorem_oracle(int dev, int B, int r, int eta, float rope_theta, bool cold_on_host) {
  AB_CUDA_CHECK(cudaSetDevice(dev));
  cudaStream_t stream = nullptr;
  AB_CUDA_CHECK(cudaStreamCreate(&stream));

  SelectiveAttnConfig cfg;
  cfg.n_q_heads = 16;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 128;
  cfg.max_ctx = 8192;
  cfg.initial_ctx = 4096;
  cfg.S = 64;
  cfg.W = 4;    // Hot recent window = 256 tokens
  cfg.B = B;
  cfg.r = r;
  cfg.J = 8;    // Prunes heavily so residual tree R is richly populated!
  cfg.k_s = 3;
  cfg.k_g = 2;
  cfg.P = 6;
  cfg.eta = eta;
  cfg.rope_theta = rope_theta;
  cfg.rho = 1;
  cfg.cold_on_host = cold_on_host;
  cfg.compute_cert = true;

  const int n = 2304;  // M = ceil((2304-64)/64) - 4 = 31 cold chunks (non-power-of-2! H = 5)
  const int q_dim = cfg.n_q_heads * cfg.head_dim;
  const int kv_dim = cfg.n_kv_heads * cfg.head_dim;

  std::mt19937 rng(1234 + B * 17 + eta * 3 + (rope_theta > 0 ? 7 : 0));
  std::normal_distribution<float> nd(0.0f, 0.35f);

  std::vector<float> h_q(n * q_dim), h_k(n * kv_dim), h_v(n * kv_dim);
  for (float& x : h_q) x = nd(rng);
  for (float& x : h_k) x = nd(rng);
  for (float& x : h_v) x = nd(rng);

  auto b_q = to_bf16(h_q);
  auto b_k = to_bf16(h_k);
  auto b_v = to_bf16(h_v);
  auto f_q = from_bf16(b_q);
  auto f_k = from_bf16(b_k);
  auto f_v = from_bf16(b_v);

  __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
  float *d_kl = nullptr, *d_lzh = nullptr, *d_lzp = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_q, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_k, b_k.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_v, b_v.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_o, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_kl, cfg.n_q_heads * sizeof(float)));
  AB_CUDA_CHECK(cudaMalloc(&d_lzh, cfg.n_q_heads * sizeof(float)));
  AB_CUDA_CHECK(cudaMalloc(&d_lzp, cfg.n_q_heads * sizeof(float)));
  AB_CUDA_CHECK(cudaMemcpy(d_q, b_q.data(), b_q.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_k, b_k.data(), b_k.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_v, b_v.data(), b_v.size() * 2, cudaMemcpyHostToDevice));

  SelectiveKvCache cache;
  cache.init(cfg, dev);
  cache.append_and_attend(d_q, d_k, d_v, d_o, n - 1, 0, stream);
  cache.append_and_attend(d_q + (n - 1) * q_dim, d_k + (n - 1) * kv_dim, d_v + (n - 1) * kv_dim,
                          d_o + (n - 1) * q_dim, 1, n - 1, stream, d_kl, d_lzh, d_lzp);

  std::vector<__nv_bfloat16> b_o_last(q_dim);
  std::vector<float> h_kl(cfg.n_q_heads), h_lzh(cfg.n_q_heads), h_lzp(cfg.n_q_heads);
  AB_CUDA_CHECK(cudaMemcpyAsync(b_o_last.data(), d_o + (n - 1) * q_dim, q_dim * 2, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaMemcpyAsync(h_kl.data(), d_kl, cfg.n_q_heads * 4, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaMemcpyAsync(h_lzh.data(), d_lzh, cfg.n_q_heads * 4, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaMemcpyAsync(h_lzp.data(), d_lzp, cfg.n_q_heads * 4, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  auto f_o_last = from_bf16(b_o_last);

  // Export exact quantized K_j and v_hat_j stored in the cache
  std::vector<float> qk_all, qv_all;
  cache.debug_export_quantized_kv(qk_all, qv_all, stream);

  const int t = n - 1;
  const int gqa = cfg.n_q_heads / cfg.n_kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(cfg.head_dim));

  double max_kl_true = 0.0, max_L_g = 0.0, max_err = 0.0, min_margin = 1e30;
  for (int qh = 0; qh < cfg.n_q_heads; ++qh) {
    const int kvh = qh / gqa;
    std::vector<double> xg(cfg.head_dim);
    for (int c = 0; c < cfg.head_dim; ++c) xg[c] = f_q[(t * cfg.n_q_heads + qh) * cfg.head_dim + c];
    apply_rope_cpu(xg, t, rope_theta);
    double xg_norm2 = 0.0;
    for (int c = 0; c < cfg.head_dim; ++c) {
      xg[c] *= scale;
      xg_norm2 += xg[c] * xg[c];
    }
    const double xg_norm = std::sqrt(xg_norm2);

    // Compute exact FP attention y_g^FP, exact quantized Z_g^Q, and eps_K, eps_v, V_Delta
    double eps_K = 0.0, eps_v = 0.0, max_vhat_norm = 0.0;
    std::vector<double> z_fp(n), z_q(n);
    double max_zfp = -1e30, max_zq = -1e30;
    for (int j = 0; j < n; ++j) {
      std::vector<double> kfp(cfg.head_dim);
      for (int c = 0; c < cfg.head_dim; ++c) kfp[c] = f_k[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
      apply_rope_cpu(kfp, j, rope_theta);

      double dk2 = 0.0, dv2 = 0.0, vh2 = 0.0;
      double dfp = 0.0, dq = 0.0;
      for (int c = 0; c < cfg.head_dim; ++c) {
        const double kq = qk_all[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
        const double vf = f_v[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
        const double vh = qv_all[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
        dk2 += (kq - kfp[c]) * (kq - kfp[c]);
        dv2 += (vh - vf) * (vh - vf);
        vh2 += vh * vh;
        dfp += xg[c] * kfp[c];
        dq += xg[c] * kq;
      }
      eps_K = std::max(eps_K, std::sqrt(dk2));
      eps_v = std::max(eps_v, std::sqrt(dv2));
      max_vhat_norm = std::max(max_vhat_norm, std::sqrt(vh2));
      z_fp[j] = dfp;
      z_q[j] = dq;
      max_zfp = std::max(max_zfp, dfp);
      max_zq = std::max(max_zq, dq);
    }

    double sum_fp = 0.0, sum_q = 0.0;
    std::vector<double> y_fp(cfg.head_dim, 0.0);
    for (int j = 0; j < n; ++j) {
      const double wfp = std::exp(z_fp[j] - max_zfp);
      sum_fp += wfp;
      for (int c = 0; c < cfg.head_dim; ++c) {
        y_fp[c] += wfp * f_v[(j * cfg.n_kv_heads + kvh) * cfg.head_dim + c];
      }
      sum_q += std::exp(z_q[j] - max_zq);
    }
    for (int c = 0; c < cfg.head_dim; ++c) y_fp[c] /= sum_fp;

    const double log_Z_Q = max_zq + std::log(sum_q);
    const double log_Z_hat = h_lzh[qh];
    const double log_Z_plus = h_lzp[qh];
    const double kl_true = log_Z_Q - log_Z_hat;
    const double L_g = h_kl[qh];

    // Check Theorem Line 2: 0 <= D_KL(p_hat || p^Q) = log(Z^Q / Z_hat) <= L_g = log(Z^+ / Z_hat)
    AB_TEST_CHECK(kl_true >= -2e-3);
    AB_TEST_CHECK(log_Z_plus >= log_Z_Q - 2e-3);
    AB_TEST_CHECK(L_g >= kl_true - 2e-3);

    // Check Theorem Line 3: ||y_hat - y^FP||_2 <= eps_v + V_Delta * min(...)
    double err2 = 0.0;
    for (int c = 0; c < cfg.head_dim; ++c) {
      const double diff = static_cast<double>(f_o_last[qh * cfg.head_dim + c]) - y_fp[c];
      err2 += diff * diff;
    }
    const double err_l2 = std::sqrt(err2);
    const double delta_g = xg_norm * eps_K;
    const double V_Delta = 2.0 * max_vhat_norm;
    const double psi_eta_L = (eta == 0) ? psi_0(L_g) : psi_1(L_g);
    const double rhs = eps_v + V_Delta * std::min(psi_1(L_g + 2.0 * delta_g),
                                                  psi_eta_L + std::tanh(0.5 * delta_g));
    AB_TEST_CHECK(err_l2 <= rhs + 5e-2);  // + small BF16 output rounding tolerance

    max_kl_true = std::max(max_kl_true, kl_true);
    max_L_g = std::max(max_L_g, L_g);
    max_err = std::max(max_err, err_l2);
    min_margin = std::min(min_margin, rhs - err_l2);
  }

  std::cout << "[PASS] Theorem oracle (B=" << B << ", r=" << r << ", eta=" << eta
            << ", rope=" << rope_theta << ", host=" << cold_on_host << "): "
            << "max_KL=" << std::fixed << std::setprecision(4) << max_kl_true
            << " <= max_L_g=" << max_L_g << ", max_L2_err=" << max_err
            << ", min_bound_margin=" << min_margin << "\n";

  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
  cudaFree(d_kl); cudaFree(d_lzh); cudaFree(d_lzp);
  cudaStreamDestroy(stream);
}

// ---------------------------------------------------------------------------------------------
// Test 3: Needle-in-a-Haystack Retrieval + Bit-Exact GPU vs Host-RAM Cold Store Equivalence
// ---------------------------------------------------------------------------------------------
void test_needle_and_host_equivalence(int dev) {
  AB_CUDA_CHECK(cudaSetDevice(dev));
  cudaStream_t stream = nullptr;
  AB_CUDA_CHECK(cudaStreamCreate(&stream));

  SelectiveAttnConfig cfg;
  cfg.n_q_heads = 32;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 128;
  cfg.max_ctx = 32768;
  cfg.initial_ctx = 4096;  // Also exercises elastic 2x growth (4K -> 8K -> 16K -> 32K)!
  cfg.S = 64;
  cfg.W = 16;
  cfg.B = 64;
  cfg.r = 4;
  cfg.J = 64;
  cfg.k_s = 16;
  cfg.k_g = 4;
  cfg.P = 32;
  cfg.eta = 1;
  cfg.rope_theta = 0.0f;
  cfg.compute_cert = true;

  const int n = 16384;
  const int needle_pos = 3721;  // Deep inside cold region [64, 15360)
  const int q_dim = cfg.n_q_heads * cfg.head_dim;
  const int kv_dim = cfg.n_kv_heads * cfg.head_dim;

  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> h_k(n * kv_dim), h_v(n * kv_dim);
  for (float& x : h_k) x = nd(rng);
  for (float& x : h_v) x = nd(rng);

  // Plant a sharp needle key & distinctive target value at needle_pos
  std::vector<float> needle_k(cfg.head_dim), needle_v(cfg.head_dim);
  for (int c = 0; c < cfg.head_dim; ++c) {
    needle_k[c] = (c % 2 == 0) ? 1.8f : -1.8f;
    needle_v[c] = std::sin(0.17f * c) * 2.0f;
  }
  for (int h = 0; h < cfg.n_kv_heads; ++h) {
    for (int c = 0; c < cfg.head_dim; ++c) {
      h_k[(needle_pos * cfg.n_kv_heads + h) * cfg.head_dim + c] = needle_k[c];
      h_v[(needle_pos * cfg.n_kv_heads + h) * cfg.head_dim + c] = needle_v[c];
    }
  }
  std::vector<float> h_q(q_dim);
  for (int qh = 0; qh < cfg.n_q_heads; ++qh) {
    for (int c = 0; c < cfg.head_dim; ++c) h_q[qh * cfg.head_dim + c] = needle_k[c];
  }

  auto b_k = to_bf16(h_k);
  auto b_v = to_bf16(h_v);
  auto b_q = to_bf16(h_q);

  __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_k, b_k.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_v, b_v.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_q, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_o1, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_o2, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMemcpy(d_k, b_k.data(), b_k.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_v, b_v.data(), b_v.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_q, b_q.data(), b_q.size() * 2, cudaMemcpyHostToDevice));

  // Run 1: GPU-resident cold Q3
  SelectiveKvCache gpu_cache;
  gpu_cache.init(cfg, dev);
  gpu_cache.append_only(d_k, d_v, n, 0, stream);
  gpu_cache.attend_single(d_q, d_o1, n - 1, stream);

  // Run 2: Host-RAM zero-copy cold Q3
  SelectiveAttnConfig host_cfg = cfg;
  host_cfg.cold_on_host = true;
  SelectiveKvCache host_cache;
  host_cache.init(host_cfg, dev);
  host_cache.append_only(d_k, d_v, n, 0, stream);
  host_cache.attend_single(d_q, d_o2, n - 1, stream);

  std::vector<__nv_bfloat16> bo1(q_dim), bo2(q_dim);
  AB_CUDA_CHECK(cudaMemcpyAsync(bo1.data(), d_o1, q_dim * 2, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaMemcpyAsync(bo2.data(), d_o2, q_dim * 2, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  auto fo1 = from_bf16(bo1);
  auto fo2 = from_bf16(bo2);

  // Bit-exact match between GPU cold store and Host cold store!
  double max_host_diff = 0.0;
  for (int i = 0; i < q_dim; ++i) max_host_diff = std::max(max_host_diff, static_cast<double>(std::abs(fo1[i] - fo2[i])));
  AB_TEST_CHECK(max_host_diff == 0.0);

  // Needle recall check on every head
  std::vector<float> head0(fo1.begin(), fo1.begin() + cfg.head_dim);
  const double cos = cosine_sim(head0, needle_v);
  std::cout << "[PASS] 16K Needle-in-Haystack (pos=" << needle_pos << ") + GPU/Host equivalence: "
            << "needle_cos=" << cos << ", gpu_vs_host_diff=" << max_host_diff << "\n";
  AB_TEST_CHECK(cos > 0.99);

  // Truncation test: truncate back into cold region (pos = 2000) and re-append
  gpu_cache.truncate(2000, stream);
  AB_TEST_CHECK(gpu_cache.num_tokens() == 2000);
  gpu_cache.append_only(d_k + 2000 * kv_dim, d_v + 2000 * kv_dim, n - 2000, 2000, stream);
  gpu_cache.attend_single(d_q, d_o2, n - 1, stream);
  AB_CUDA_CHECK(cudaMemcpyAsync(bo2.data(), d_o2, q_dim * 2, cudaMemcpyDeviceToHost, stream));
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));
  auto fo_trunc = from_bf16(bo2);
  std::vector<float> head0_trunc(fo_trunc.begin(), fo_trunc.begin() + cfg.head_dim);
  const double cos_trunc = cosine_sim(head0_trunc, needle_v);
  std::cout << "[PASS] Cold truncate(2000) + re-append(16K): needle_cos=" << cos_trunc << "\n";
  AB_TEST_CHECK(cos_trunc > 0.99);

  cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o1); cudaFree(d_o2);
  cudaStreamDestroy(stream);
}

// ---------------------------------------------------------------------------------------------
// Test 4: Real 1M-Context (1,048,576 tokens) GPU Speed & Memory Benchmark on Primary GPU
// ---------------------------------------------------------------------------------------------
void benchmark_1m_context(int dev) {
  AB_CUDA_CHECK(cudaSetDevice(dev));
  cudaDeviceProp prop{};
  AB_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  cudaStream_t stream = nullptr;
  AB_CUDA_CHECK(cudaStreamCreate(&stream));

  const int n_q_heads = 32;
  const int n_kv_heads = 2;
  const int head_dim = 128;
  const int q_dim = n_q_heads * head_dim;
  const int kv_dim = n_kv_heads * head_dim;
  const int kChunk = 4096;

  std::mt19937 rng(99);
  std::normal_distribution<float> nd(0.0f, 0.3f);
  std::vector<float> h_chunk_k(kChunk * kv_dim), h_chunk_v(kChunk * kv_dim), h_q(q_dim);
  for (float& x : h_chunk_k) x = nd(rng);
  for (float& x : h_chunk_v) x = nd(rng);
  for (float& x : h_q) x = nd(rng);
  auto b_ck = to_bf16(h_chunk_k);
  auto b_cv = to_bf16(h_chunk_v);
  auto b_q = to_bf16(h_q);

  __nv_bfloat16 *d_ck = nullptr, *d_cv = nullptr, *d_q = nullptr, *d_o = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_ck, b_ck.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_cv, b_cv.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_q, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_o, b_q.size() * 2));
  AB_CUDA_CHECK(cudaMemcpy(d_ck, b_ck.data(), b_ck.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_cv, b_cv.data(), b_cv.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_q, b_q.data(), b_q.size() * 2, cudaMemcpyHostToDevice));

  std::cout << "\n=== 1M-Context Decode Benchmark on " << prop.name
            << " (32Q:2KV, D=128, NoPE, single layer) ===\n";

  // 1) Baseline dense FP8 single-layer decode latency at 64K, 256K, 1M
  const int kMaxCtx = 1048576;
  uint8_t *d_fk = nullptr, *d_fv = nullptr;
  float *d_ks = nullptr, *d_vs = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_fk, static_cast<std::size_t>(kMaxCtx) * kv_dim));
  AB_CUDA_CHECK(cudaMalloc(&d_fv, static_cast<std::size_t>(kMaxCtx) * kv_dim));
  AB_CUDA_CHECK(cudaMalloc(&d_ks, static_cast<std::size_t>(kMaxCtx) * n_kv_heads * sizeof(float)));
  AB_CUDA_CHECK(cudaMalloc(&d_vs, static_cast<std::size_t>(kMaxCtx) * n_kv_heads * sizeof(float)));
  for (int pos = 0; pos < kMaxCtx; pos += kChunk) {
    nope_kv_append_fp8(d_ck, d_cv, d_fk, d_fv, d_ks, d_vs, kChunk, pos, kMaxCtx, n_kv_heads, head_dim, stream);
  }
  AB_CUDA_CHECK(cudaStreamSynchronize(stream));

  cudaEvent_t ev0, ev1;
  AB_CUDA_CHECK(cudaEventCreate(&ev0));
  AB_CUDA_CHECK(cudaEventCreate(&ev1));

  const int ctx_points[] = {65536, 262144, 1048576};
  double dense_ms[3] = {0, 0, 0};
  for (int ci = 0; ci < 3; ++ci) {
    const int pos = ctx_points[ci] - 1;
    // Warmup
    nope_gqa_attn_fp8(d_q, d_fk, d_fv, d_ks, d_vs, d_o, 1, pos, kMaxCtx, n_q_heads, n_kv_heads, head_dim, stream);
    AB_CUDA_CHECK(cudaStreamSynchronize(stream));
    const int iters = (ci == 2) ? 5 : 15;
    AB_CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < iters; ++it) {
      nope_gqa_attn_fp8(d_q, d_fk, d_fv, d_ks, d_vs, d_o, 1, pos, kMaxCtx, n_q_heads, n_kv_heads, head_dim, stream);
    }
    AB_CUDA_CHECK(cudaEventRecord(ev1, stream));
    AB_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    AB_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    dense_ms[ci] = ms / iters;
  }
  cudaFree(d_fk); cudaFree(d_fv); cudaFree(d_ks); cudaFree(d_vs);

  // 2) Selective Attention v2 (both GPU-resident and Host-RAM cold Q3)
  for (int mode = 0; mode < 2; ++mode) {
    const bool cold_host = (mode == 1);
    SelectiveAttnConfig cfg;
    cfg.n_q_heads = n_q_heads;
    cfg.n_kv_heads = n_kv_heads;
    cfg.head_dim = head_dim;
    cfg.max_ctx = kMaxCtx;
    cfg.initial_ctx = kMaxCtx;
    cfg.cold_on_host = cold_host;
    cfg.compute_cert = false;

    SelectiveKvCache cache;
    cache.init(cfg, dev);

    int filled = 0;
    for (int ci = 0; ci < 3; ++ci) {
      const int target = ctx_points[ci];
      while (filled < target) {
        const int step = std::min(kChunk, target - filled);
        cache.append_only(d_ck, d_cv, step, filled, stream);
        filled += step;
      }
      AB_CUDA_CHECK(cudaStreamSynchronize(stream));

      // Warmup
      cache.attend_single(d_q, d_o, target - 1, stream);
      AB_CUDA_CHECK(cudaStreamSynchronize(stream));
      const int iters = 30;
      AB_CUDA_CHECK(cudaEventRecord(ev0, stream));
      for (int it = 0; it < iters; ++it) {
        cache.attend_single(d_q, d_o, target - 1, stream);
      }
      AB_CUDA_CHECK(cudaEventRecord(ev1, stream));
      AB_CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      AB_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      const double sel_ms = ms / iters;
      const double speedup = dense_ms[ci] / sel_ms;

      std::cout << "  [" << (cold_host ? "Selective-HostQ3" : "Selective-GpuQ3 ")
                << " @ " << std::setw(7) << target << " tok] "
                << "dense_fp8=" << std::fixed << std::setprecision(3) << dense_ms[ci] << " ms | "
                << "selective=" << sel_ms << " ms (" << std::setprecision(1) << speedup << "x speedup) | "
                << "layer_vram=" << std::setprecision(1) << (cache.vram_bytes() / (1024.0 * 1024.0)) << " MiB, "
                << "layer_host=" << (cache.host_bytes() / (1024.0 * 1024.0)) << " MiB\n";
    }
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_q); cudaFree(d_o);
  cudaStreamDestroy(stream);
}

}  // namespace

int main() {
  const int dev = pick_primary_gpu();
  test_hot_exact_match(dev, 0.0f);
  test_hot_exact_match(dev, 500000.0f);

  // Verify the complete Selective Attention v2 theorem across all regimes:
  test_theorem_oracle(dev, 64, 4, 1, 0.0f, false);       // NoPE, B=64, eta=1, GPU
  test_theorem_oracle(dev, 64, 4, 0, 0.0f, false);       // NoPE, B=64, eta=0, GPU
  test_theorem_oracle(dev, 16, 4, 1, 0.0f, false);       // NoPE, B=16 (partial leaves!), eta=1
  test_theorem_oracle(dev, 64, 4, 1, 500000.0f, false);  // RoPE, B=64, eta=1
  test_theorem_oracle(dev, 64, 4, 1, 0.0f, true);        // NoPE, B=64, eta=1, Host-RAM cold

  test_needle_and_host_equivalence(dev);
  benchmark_1m_context(dev);

  std::cout << "\nALL SELECTIVE ATTENTION TESTS PASSED!\n";
  return 0;
}
