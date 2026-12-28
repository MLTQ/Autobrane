#include "interp/super_selfie.h"
#include "core/cuda_check.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace autobrane {

namespace {

constexpr int kCudaMaxRawK = 32;
constexpr int kCudaThreads = 256;
constexpr int kPerThreadTop = 4;

bool can_use_cuda_dev(int device_id) noexcept {
  if (device_id < 0) return false;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || device_id >= count) return false;
  return true;
}

template <typename T>
struct ScopedGpuBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  ScopedGpuBuf() = default;
  explicit ScopedGpuBuf(std::size_t n) { allocate(n); }
  ~ScopedGpuBuf() { reset(); }

  ScopedGpuBuf(const ScopedGpuBuf&) = delete;
  ScopedGpuBuf& operator=(const ScopedGpuBuf&) = delete;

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

  void h2d(const T* src, std::size_t n) {
    if (n == 0) return;
    AB_CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  }

  void d2h(T* dst, std::size_t n) const {
    if (n == 0) return;
    AB_CUDA_CHECK(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

// ── AVX2 / Scalar SIMD Vector Primitives ──────────────────────────────────────────────────────────

inline float simd_dot_f32(const float* a, const float* b, int n) noexcept {
  int i = 0;
#if defined(__AVX2__)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  __m128 lo = _mm256_castps256_ps128(acc0);
  __m128 hi = _mm256_extractf128_ps(acc0, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  float total = _mm_cvtss_f32(sum);
#else
  float total = 0.0f;
#endif
  for (; i < n; ++i) total += a[i] * b[i];
  return total;
}

inline void simd_l2_normalize_f32(const float* src, float* dst, int n) noexcept {
  const float sq = simd_dot_f32(src, src, n);
  const float inv = (sq > 1e-16f) ? (1.0f / std::sqrt(sq)) : 0.0f;
  int i = 0;
#if defined(__AVX2__)
  const __m256 vinv = _mm256_set1_ps(inv);
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vinv));
  }
#endif
  for (; i < n; ++i) dst[i] = src[i] * inv;
}

inline void simd_axpy_f32(float a, const float* x, float* y, int n) noexcept {
  int i = 0;
#if defined(__AVX2__)
  const __m256 va = _mm256_set1_ps(a);
  for (; i + 8 <= n; i += 8) {
    const __m256 vy = _mm256_loadu_ps(y + i);
    const __m256 vx = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
  }
#endif
  for (; i < n; ++i) y[i] += a * x[i];
}

// ── CUDA Kernels for SIMD Contrastive Hub-Stripping & Parallel Top-K ─────────────────────────────

// Coalesced column-wise mean: mean[v] = (1/M) * sum_{m=0..M-1} logits[m * V + v]
__global__ void compute_logit_mean_kernel(const float* __restrict__ logits,
                                          float* __restrict__ mean_out,
                                          int M, int V) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= V) return;
  float sum = 0.0f;
  const float inv_m = 1.0f / static_cast<float>(M);
  for (int m = 0; m < M; ++m) {
    sum += logits[static_cast<std::size_t>(m) * static_cast<std::size_t>(V) + v];
  }
  mean_out[v] = sum * inv_m;
}

struct DeviceCand {
  float adj;
  float raw;
  int32_t idx;
};

struct DeviceRowOut {
  float max_adj;
  float logsumexp;
  float entropy;
  int32_t count;
  int32_t ids[kCudaMaxRawK];
  float raw_logits[kCudaMaxRawK];
  float adj_logits[kCudaMaxRawK];
};

// One block (256 threads) per basin row m in [0..M-1].
// Pass 1: contrastive adjustment + block max + per-thread top-4 candidates in registers.
// Pass 2: exact softmax logsumexp + exact Shannon entropy across all V vocab tokens.
// Pass 3: shared-memory parallel merge into exact top-K candidates (K <= 32).
__global__ void contrastive_topk_and_stats_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ mean_logits,  // nullptr if alpha == 0 or M <= 1
    DeviceRowOut* __restrict__ out_rows,
    int M, int V, float alpha, int raw_k) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<std::size_t>(m) * static_cast<std::size_t>(V);

  float local_max = -1e30f;
  DeviceCand top[kPerThreadTop];
  for (int j = 0; j < kPerThreadTop; ++j) {
    top[j].adj = -1e30f;
    top[j].raw = -1e30f;
    top[j].idx = -1;
  }

  for (int v = tid; v < V; v += kCudaThreads) {
    const float raw = row[v];
    if (!isfinite(raw)) continue;
    const float adj = (mean_logits != nullptr) ? (raw - alpha * mean_logits[v]) : raw;
    if (adj > local_max) local_max = adj;
    if (adj > top[kPerThreadTop - 1].adj) {
      int pos = kPerThreadTop - 1;
      while (pos > 0 && adj > top[pos - 1].adj) {
        top[pos] = top[pos - 1];
        --pos;
      }
      top[pos].adj = adj;
      top[pos].raw = raw;
      top[pos].idx = v;
    }
  }

  __shared__ float s_reduce[kCudaThreads];
  __shared__ float s_reduce2[kCudaThreads];
  s_reduce[tid] = local_max;
  __syncthreads();
  for (int stride = kCudaThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + stride]);
    }
    __syncthreads();
  }
  const float row_max = s_reduce[0];
  __syncthreads();

  // Pass 2: exact softmax denominator and entropy numerator
  float local_sum_exp = 0.0f;
  float local_sum_xexp = 0.0f;
  for (int v = tid; v < V; v += kCudaThreads) {
    const float raw = row[v];
    if (!isfinite(raw)) continue;
    const float adj = (mean_logits != nullptr) ? (raw - alpha * mean_logits[v]) : raw;
    const float dx = adj - row_max;
    const float e = expf(fmaxf(dx, -80.0f));
    local_sum_exp += e;
    local_sum_xexp += dx * e;
  }
  s_reduce[tid] = local_sum_exp;
  s_reduce2[tid] = local_sum_xexp;
  __syncthreads();
  for (int stride = kCudaThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_reduce[tid] += s_reduce[tid + stride];
      s_reduce2[tid] += s_reduce2[tid + stride];
    }
    __syncthreads();
  }
  const float total_exp = fmaxf(s_reduce[0], 1e-30f);
  const float lse = row_max + logf(total_exp);
  const float entropy = fmaxf(0.0f, logf(total_exp) - (s_reduce2[0] / total_exp));

  // Pass 3: gather 256 * 4 = 1024 candidates in shared memory and pick exact top `raw_k`
  __shared__ DeviceCand s_cands[kCudaThreads * kPerThreadTop];
  for (int j = 0; j < kPerThreadTop; ++j) {
    s_cands[tid * kPerThreadTop + j] = top[j];
  }
  __syncthreads();

  const int total_cands = kCudaThreads * kPerThreadTop;
  const int K_out = min(raw_k, kCudaMaxRawK);

  // Iterative parallel argmax selection (K_out <= 32 iterations, ~2 us total!)
  __shared__ float s_best_val[kCudaThreads];
  __shared__ int s_best_slot[kCudaThreads];

  if (tid == 0) {
    out_rows[m].max_adj = row_max;
    out_rows[m].logsumexp = lse;
    out_rows[m].entropy = entropy;
    out_rows[m].count = 0;
  }
  __syncthreads();

  for (int k = 0; k < K_out; ++k) {
    float bv = -1e30f;
    int bs = -1;
    for (int idx = tid; idx < total_cands; idx += kCudaThreads) {
      if (s_cands[idx].idx >= 0 && s_cands[idx].adj > bv) {
        bv = s_cands[idx].adj;
        bs = idx;
      }
    }
    s_best_val[tid] = bv;
    s_best_slot[tid] = bs;
    __syncthreads();

    for (int stride = kCudaThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        if (s_best_val[tid + stride] > s_best_val[tid]) {
          s_best_val[tid] = s_best_val[tid + stride];
          s_best_slot[tid] = s_best_slot[tid + stride];
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int win = s_best_slot[0];
      if (win >= 0 && s_cands[win].idx >= 0) {
        const int pos = out_rows[m].count;
        out_rows[m].ids[pos] = s_cands[win].idx;
        out_rows[m].raw_logits[pos] = s_cands[win].raw;
        out_rows[m].adj_logits[pos] = s_cands[win].adj;
        out_rows[m].count = pos + 1;
        s_cands[win].idx = -1;
        s_cands[win].adj = -1e30f;
      }
    }
    __syncthreads();
  }
}

// ── CPU Multi-Threaded AVX2 Fallback for Contrastive Top-K ───────────────────────────────────────

std::vector<ContrastiveRowTopK> extract_contrastive_topk_cpu(
    const float* logits, int M, int V, float alpha, int raw_k) {
  std::vector<float> mean_v;
  const bool use_mean = (M > 1 && alpha > 1e-6f);
  if (use_mean) {
    mean_v.assign(static_cast<std::size_t>(V), 0.0f);
    for (int m = 0; m < M; ++m) {
      simd_axpy_f32(1.0f, logits + static_cast<std::size_t>(m) * V, mean_v.data(), V);
    }
    const float inv_m = 1.0f / static_cast<float>(M);
    for (int v = 0; v < V; ++v) mean_v[static_cast<std::size_t>(v)] *= inv_m;
  }

  std::vector<ContrastiveRowTopK> results(static_cast<std::size_t>(M));
  const int K_out = std::clamp(raw_k, 1, std::min(V, 64));

  auto process_row = [&](int m) {
    const float* row = logits + static_cast<std::size_t>(m) * static_cast<std::size_t>(V);
    struct Cand {
      float adj;
      float raw;
      int32_t id;
    };
    std::vector<Cand> heap;
    heap.reserve(static_cast<std::size_t>(K_out + 1));
    auto cmp_min = [](const Cand& a, const Cand& b) { return a.adj > b.adj; };

    float row_max = -1e30f;
    for (int v = 0; v < V; ++v) {
      const float raw = row[v];
      if (!std::isfinite(raw)) continue;
      const float adj = use_mean ? (raw - alpha * mean_v[static_cast<std::size_t>(v)]) : raw;
      if (adj > row_max) row_max = adj;
      if (static_cast<int>(heap.size()) < K_out) {
        heap.push_back(Cand{adj, raw, v});
        std::push_heap(heap.begin(), heap.end(), cmp_min);
      } else if (adj > heap.front().adj) {
        std::pop_heap(heap.begin(), heap.end(), cmp_min);
        heap.back() = Cand{adj, raw, v};
        std::push_heap(heap.begin(), heap.end(), cmp_min);
      }
    }

    double sum_exp = 0.0;
    double sum_xexp = 0.0;
    for (int v = 0; v < V; ++v) {
      const float raw = row[v];
      if (!std::isfinite(raw)) continue;
      const float adj = use_mean ? (raw - alpha * mean_v[static_cast<std::size_t>(v)]) : raw;
      const double dx = static_cast<double>(adj - row_max);
      const double e = std::exp(std::max(dx, -80.0));
      sum_exp += e;
      sum_xexp += dx * e;
    }
    sum_exp = std::max(sum_exp, 1e-30);
    const float lse = row_max + static_cast<float>(std::log(sum_exp));
    const float entropy = std::max(0.0f, static_cast<float>(std::log(sum_exp) - sum_xexp / sum_exp));

    std::sort(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.adj > b.adj; });
    ContrastiveRowTopK out;
    out.max_adj_logit = row_max;
    out.logsumexp = lse;
    out.entropy = entropy;
    out.token_ids.reserve(heap.size());
    out.probs.reserve(heap.size());
    out.raw_logits.reserve(heap.size());
    out.adj_logits.reserve(heap.size());
    for (const auto& c : heap) {
      out.token_ids.push_back(c.id);
      out.raw_logits.push_back(c.raw);
      out.adj_logits.push_back(c.adj);
      out.probs.push_back(static_cast<float>(std::exp(std::max(static_cast<double>(c.adj - lse), -80.0))));
    }
    results[static_cast<std::size_t>(m)] = std::move(out);
  };

  const int n_threads = std::min(M, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
  if (n_threads <= 1 || M <= 2) {
    for (int m = 0; m < M; ++m) process_row(m);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      workers.emplace_back([&, t]() {
        for (int m = t; m < M; m += n_threads) process_row(m);
      });
    }
    for (auto& w : workers) w.join();
  }
  return results;
}

// ── Lexical Surface Cleaning & Normalization ──────────────────────────────────────────────────────

std::string clean_token_surface(const std::string& raw) {
  std::string s = raw;
  // Reject control / special template markers like <|im_end|>, <think>, [INST], etc.
  if (s.find("<|") != std::string::npos || s.find("|>") != std::string::npos) return {};
  if (s.size() >= 3 && s.front() == '<' && s.back() == '>') return {};
  // Strip UTF-8 replacement char U+FFFD (EF BF BD)
  if (s.find("\xEF\xBF\xBD") != std::string::npos) return {};

  // Trim leading/trailing whitespace and light punctuation wrappers
  auto is_trim = [](unsigned char c) {
    return c <= 32 || c == '"' || c == '\'' || c == '`' || c == ',' || c == ';' || c == ':' ||
           c == '.' || c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}';
  };
  std::size_t start = 0;
  while (start < s.size() && is_trim(static_cast<unsigned char>(s[start]))) ++start;
  std::size_t end = s.size();
  while (end > start && is_trim(static_cast<unsigned char>(s[end - 1]))) --end;
  s = s.substr(start, end - start);
  if (s.empty()) return {};

  // Reject pure control / non-letter noise; require at least 1 letter (ASCII or UTF-8 multibyte)
  int letter_count = 0;
  for (unsigned char c : s) {
    if (c < 32) return {};
    if (std::isalpha(c) || c >= 0x80) ++letter_count;
  }
  if (letter_count == 0) return {};
  // Filter 1-character stray ASCII fragments unless they are meaningful symbols (none for concepts)
  if (s.size() == 1 && static_cast<unsigned char>(s[0]) < 0x80) return {};
  return s;
}

std::string canonical_key(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c < 0x80) {
      out.push_back(static_cast<char>(std::tolower(c)));
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

bool is_generic_stopword(const std::string& lower_key) {
  static const char* kStops[] = {
      "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
      "had", "not", "but", "you", "your", "they", "their", "them", "its", "into", "about", "what",
      "which", "when", "where", "who", "how", "can", "will", "would", "could", "should", "been",
      "being", "also", "more", "than", "then", "there", "here", "just", "only", "some", "any",
      "all", "one", "two", "new", "use", "used", "using", "such", "may", "might", "must", "like",
      "well", "very", "even", "most", "much", "many", "other", "each", "both", "between", "through",
      "over", "under", "after", "before", "during", "while", "because", "however", "therefore",
      "of", "to", "in", "on", "at", "by", "as", "is", "it", "be", "or", "an", "if", "so", "no",
      "up", "do", "we", "he", "she", "my", "me", "us", "ok", "yes",
  };
  for (const char* sw : kStops) {
    if (lower_key == sw) return true;
  }
  return false;
}

}  // namespace

// ── SuperSelfIEEngine Implementation ──────────────────────────────────────────────────────────────

std::vector<float> SuperSelfIEEngine::lift_brane_coords_simd(
    const float* z_coords, int N, int K, int H,
    const float* mu_t, const float* w_pk_pinv, const float* mu_x,
    const float* ctx_residual, float ctx_blend, int device_id) {
  if (N <= 0 || K <= 0 || H <= 0 || !z_coords || !w_pk_pinv) return {};

  std::vector<float> z_centered(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
  for (int i = 0; i < N; ++i) {
    const float* zi = z_coords + static_cast<std::size_t>(i) * K;
    float* zc = z_centered.data() + static_cast<std::size_t>(i) * K;
    if (mu_t) {
      for (int k = 0; k < K; ++k) zc[k] = zi[k] - mu_t[k];
    } else {
      std::memcpy(zc, zi, static_cast<std::size_t>(K) * sizeof(float));
    }
  }

  std::vector<float> out(static_cast<std::size_t>(N) * static_cast<std::size_t>(H), 0.0f);

  const bool use_gpu = can_use_cuda_dev(device_id) && (static_cast<std::int64_t>(N) * K * H >= 2'000'000);
  if (use_gpu) {
    AB_CUDA_CHECK(cudaSetDevice(device_id));
    cublasHandle_t handle = nullptr;
    AB_CUBLAS_CHECK(cublasCreate(&handle));
    try {
      ScopedGpuBuf<float> d_Z(z_centered.size());
      ScopedGpuBuf<float> d_P(static_cast<std::size_t>(K) * static_cast<std::size_t>(H));
      ScopedGpuBuf<float> d_Out(out.size());
      d_Z.h2d(z_centered.data(), z_centered.size());
      d_P.h2d(w_pk_pinv, static_cast<std::size_t>(K) * static_cast<std::size_t>(H));
      // Row-major Out[N, H] = Z[N, K] @ P[K, H]
      const float alpha = 1.0f;
      const float beta = 0.0f;
      AB_CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, H, N, K,
                                  &alpha, d_P.ptr, H, d_Z.ptr, K, &beta, d_Out.ptr, H));
      d_Out.d2h(out.data(), out.size());
    } catch (...) {
      cublasDestroy(handle);
      throw;
    }
    cublasDestroy(handle);
  } else {
    for (int i = 0; i < N; ++i) {
      const float* zc = z_centered.data() + static_cast<std::size_t>(i) * K;
      float* hi = out.data() + static_cast<std::size_t>(i) * H;
      for (int k = 0; k < K; ++k) {
        const float zk = zc[k];
        if (std::abs(zk) < 1e-12f) continue;
        simd_axpy_f32(zk, w_pk_pinv + static_cast<std::size_t>(k) * H, hi, H);
      }
    }
  }

  // Add mu_x, L2-normalize, and optionally blend with live context residual
  std::vector<float> ctx_unit;
  const bool do_ctx = (ctx_residual != nullptr && ctx_blend > 1e-4f);
  const float b = std::clamp(ctx_blend, 0.0f, 0.95f);
  if (do_ctx) {
    ctx_unit.resize(static_cast<std::size_t>(H));
    simd_l2_normalize_f32(ctx_residual, ctx_unit.data(), H);
  }

  for (int i = 0; i < N; ++i) {
    float* hi = out.data() + static_cast<std::size_t>(i) * H;
    if (mu_x) simd_axpy_f32(1.0f, mu_x, hi, H);
    simd_l2_normalize_f32(hi, hi, H);
    if (do_ctx) {
      for (int j = 0; j < H; ++j) {
        hi[j] = (1.0f - b) * hi[j] + b * ctx_unit[static_cast<std::size_t>(j)];
      }
      simd_l2_normalize_f32(hi, hi, H);
    }
  }
  return out;
}

BasinDedupResult SuperSelfIEEngine::deduplicate_basins(
    const float* residuals, int N, int H,
    float dedup_cos_thresh, bool subtract_batch_mean, float mean_peel_weight) {
  BasinDedupResult res;
  res.num_positions = N;
  res.hidden_dim = H;
  if (N <= 0 || H <= 0 || !residuals) return res;

  std::vector<float> unit_h(static_cast<std::size_t>(N) * static_cast<std::size_t>(H));
  for (int i = 0; i < N; ++i) {
    simd_l2_normalize_f32(residuals + static_cast<std::size_t>(i) * H,
                          unit_h.data() + static_cast<std::size_t>(i) * H, H);
  }

  // Compute batch centroid for optional mean-peeling & saliency ranking
  std::vector<float> centroid(static_cast<std::size_t>(H), 0.0f);
  for (int i = 0; i < N; ++i) {
    simd_axpy_f32(1.0f, unit_h.data() + static_cast<std::size_t>(i) * H, centroid.data(), H);
  }
  const float inv_n = 1.0f / static_cast<float>(N);
  for (int d = 0; d < H; ++d) centroid[static_cast<std::size_t>(d)] *= inv_n;

  if (subtract_batch_mean && N >= 2 && mean_peel_weight > 1e-4f) {
    const float peel = -std::clamp(mean_peel_weight, 0.0f, 0.98f);
    for (int i = 0; i < N; ++i) {
      float* hi = unit_h.data() + static_cast<std::size_t>(i) * H;
      simd_axpy_f32(peel, centroid.data(), hi, H);
      simd_l2_normalize_f32(hi, hi, H);
    }
    // Recompute centroid after peeling
    std::fill(centroid.begin(), centroid.end(), 0.0f);
    for (int i = 0; i < N; ++i) {
      simd_axpy_f32(1.0f, unit_h.data() + static_cast<std::size_t>(i) * H, centroid.data(), H);
    }
    for (int d = 0; d < H; ++d) centroid[static_cast<std::size_t>(d)] *= inv_n;
  }

  std::vector<float> centroid_unit(static_cast<std::size_t>(H));
  simd_l2_normalize_f32(centroid.data(), centroid_unit.data(), H);

  res.pos_to_basin.assign(static_cast<std::size_t>(N), -1);
  const float thresh = std::clamp(dedup_cos_thresh, 0.50f, 1.0001f);

  for (int i = 0; i < N; ++i) {
    const float* hi = unit_h.data() + static_cast<std::size_t>(i) * H;
    int best_basin = -1;
    float best_cos = thresh;
    if (thresh < 0.9999f) {
      for (int m = 0; m < res.num_basins; ++m) {
        const float* rep = res.basin_vectors.data() + static_cast<std::size_t>(m) * H;
        const float c = simd_dot_f32(hi, rep, H);
        if (c >= best_cos) {
          best_cos = c;
          best_basin = m;
        }
      }
    }
    if (best_basin >= 0) {
      res.pos_to_basin[static_cast<std::size_t>(i)] = best_basin;
    } else {
      const int m = res.num_basins++;
      res.pos_to_basin[static_cast<std::size_t>(i)] = m;
      res.basin_first_pos.push_back(i);
      const std::size_t old_sz = res.basin_vectors.size();
      res.basin_vectors.resize(old_sz + static_cast<std::size_t>(H));
      std::memcpy(res.basin_vectors.data() + old_sz, hi, static_cast<std::size_t>(H) * sizeof(float));
      const float c_cent = simd_dot_f32(hi, centroid_unit.data(), H);
      res.basin_saliency.push_back(std::max(0.0f, 1.0f - c_cent));
    }
  }
  return res;
}

std::vector<ContrastiveRowTopK> SuperSelfIEEngine::extract_contrastive_topk(
    const float* logits, int M, int V, float contrastive_alpha, int raw_k, int device_id) {
  if (M <= 0 || V <= 0 || !logits) return {};
  const float alpha = std::clamp(contrastive_alpha, 0.0f, 1.0f);
  const int K_clamped = std::clamp(raw_k, 1, std::min(V, kCudaMaxRawK));

  const bool use_gpu = can_use_cuda_dev(device_id) &&
                       (static_cast<std::int64_t>(M) * static_cast<std::int64_t>(V) >= 65536);
  if (!use_gpu) {
    return extract_contrastive_topk_cpu(logits, M, V, alpha, K_clamped);
  }

  AB_CUDA_CHECK(cudaSetDevice(device_id));
  const std::size_t total_elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(V);
  ScopedGpuBuf<float> d_logits(total_elems);
  d_logits.h2d(logits, total_elems);

  ScopedGpuBuf<float> d_mean;
  const bool use_mean = (M > 1 && alpha > 1e-6f);
  if (use_mean) {
    d_mean.allocate(static_cast<std::size_t>(V));
    const int blocks_v = (V + kCudaThreads - 1) / kCudaThreads;
    compute_logit_mean_kernel<<<blocks_v, kCudaThreads>>>(d_logits.ptr, d_mean.ptr, M, V);
    AB_CUDA_CHECK(cudaGetLastError());
  }

  ScopedGpuBuf<DeviceRowOut> d_out(static_cast<std::size_t>(M));
  contrastive_topk_and_stats_kernel<<<M, kCudaThreads>>>(
      d_logits.ptr, use_mean ? d_mean.ptr : nullptr, d_out.ptr, M, V, alpha, K_clamped);
  AB_CUDA_CHECK(cudaGetLastError());

  std::vector<DeviceRowOut> h_out(static_cast<std::size_t>(M));
  d_out.d2h(h_out.data(), static_cast<std::size_t>(M));

  std::vector<ContrastiveRowTopK> results(static_cast<std::size_t>(M));
  for (int m = 0; m < M; ++m) {
    const auto& ro = h_out[static_cast<std::size_t>(m)];
    ContrastiveRowTopK out;
    out.max_adj_logit = ro.max_adj;
    out.logsumexp = ro.logsumexp;
    out.entropy = ro.entropy;
    const int cnt = std::clamp(ro.count, 0, kCudaMaxRawK);
    out.token_ids.reserve(static_cast<std::size_t>(cnt));
    out.probs.reserve(static_cast<std::size_t>(cnt));
    out.raw_logits.reserve(static_cast<std::size_t>(cnt));
    out.adj_logits.reserve(static_cast<std::size_t>(cnt));
    for (int k = 0; k < cnt; ++k) {
      out.token_ids.push_back(ro.ids[k]);
      out.raw_logits.push_back(ro.raw_logits[k]);
      out.adj_logits.push_back(ro.adj_logits[k]);
      out.probs.push_back(
          static_cast<float>(std::exp(std::max(static_cast<double>(ro.adj_logits[k] - ro.logsumexp), -80.0))));
    }
    results[static_cast<std::size_t>(m)] = std::move(out);
  }
  return results;
}

void SuperSelfIEEngine::build_concept_readout(
    const ContrastiveRowTopK& row,
    const std::function<std::string(int32_t)>& decode_token,
    int top_k,
    std::string& out_label,
    float& out_confidence,
    std::vector<SuperSelfIEToken>& out_tokens) {
  out_tokens.clear();
  out_label.clear();
  out_confidence = 0.0f;

  struct Merged {
    SuperSelfIEToken tok;
    bool is_stop = false;
  };
  std::vector<Merged> merged;
  std::unordered_map<std::string, std::size_t> key_to_idx;

  const std::size_t n = row.token_ids.size();
  for (std::size_t i = 0; i < n; ++i) {
    const std::string raw = decode_token ? decode_token(row.token_ids[i]) : std::string();
    const std::string clean = clean_token_surface(raw);
    if (clean.empty()) continue;
    const std::string key = canonical_key(clean);
    auto it = key_to_idx.find(key);
    if (it != key_to_idx.end()) {
      auto& existing = merged[it->second].tok;
      existing.prob += row.probs[i];
      if (row.adj_logits[i] > existing.contrastive_logit) {
        existing.contrastive_logit = row.adj_logits[i];
        existing.logit = row.raw_logits[i];
        existing.token_id = row.token_ids[i];
        // Prefer capitalized display surface when scores tie or improve
        if (std::isupper(static_cast<unsigned char>(clean[0]))) {
          existing.text = clean;
        }
      }
    } else {
      Merged m;
      m.tok.token_id = row.token_ids[i];
      m.tok.text = clean;
      m.tok.prob = row.probs[i];
      m.tok.logit = row.raw_logits[i];
      m.tok.contrastive_logit = row.adj_logits[i];
      m.is_stop = is_generic_stopword(key);
      key_to_idx.emplace(key, merged.size());
      merged.push_back(std::move(m));
    }
  }

  // Prefer substantive content tokens over stopwords unless only stopwords exist
  std::vector<SuperSelfIEToken> content_toks;
  std::vector<SuperSelfIEToken> fallback_toks;
  for (const auto& m : merged) {
    if (m.is_stop) fallback_toks.push_back(m.tok);
    else content_toks.push_back(m.tok);
  }
  auto& chosen = !content_toks.empty() ? content_toks : fallback_toks;
  std::sort(chosen.begin(), chosen.end(), [](const SuperSelfIEToken& a, const SuperSelfIEToken& b) {
    if (std::abs(a.prob - b.prob) > 1e-6f) return a.prob > b.prob;
    return a.contrastive_logit > b.contrastive_logit;
  });

  const int keep = std::clamp(top_k, 1, 16);
  if (static_cast<int>(chosen.size()) > keep) chosen.resize(static_cast<std::size_t>(keep));
  out_tokens = std::move(chosen);

  if (!out_tokens.empty()) {
    out_confidence = out_tokens[0].prob;
    out_label = out_tokens[0].text;
    // Keep labels crisp and single-concept: only pair a second clean word if the top token is a
    // tiny <=2-char fragment and the runner-up is virtually tied (>=88% of top probability).
    if (out_tokens.size() >= 2 && out_tokens[0].text.size() <= 2 &&
        out_tokens[1].text.size() >= 3 &&
        out_tokens[1].prob >= 0.88f * out_tokens[0].prob) {
      const std::string k0 = canonical_key(out_tokens[0].text);
      const std::string k1 = canonical_key(out_tokens[1].text);
      const bool redundant = (k0.find(k1) != std::string::npos || k1.find(k0) != std::string::npos);
      if (!redundant) {
        out_label += " " + out_tokens[1].text;
      }
    }
  } else {
    out_label = "(non-verbal)";
  }
}

SuperSelfIEResult SuperSelfIEEngine::run(ModelBackend& backend, const SuperSelfIEReq& req,
                                         int device_id) {
  const auto t_start = std::chrono::steady_clock::now();
  const ModelInfo info = backend.info();
  const int H = (req.hidden_dim > 0) ? req.hidden_dim : info.hidden_dim;
  const int N = (req.count > 0) ? req.count : (H > 0 ? static_cast<int>(req.residuals.size()) / H : 0);
  if (N <= 0 || H <= 0) {
    throw std::invalid_argument("SuperSelfIEEngine::run: empty residuals or invalid hidden_dim");
  }
  if (static_cast<int>(req.residuals.size()) != N * H) {
    throw std::invalid_argument("SuperSelfIEEngine::run: residuals size mismatch (expected " +
                                std::to_string(N * H) + ", got " +
                                std::to_string(req.residuals.size()) + ")");
  }

  SuperSelfIEResult out;

  // Stage 1: SIMD normalization, optional mean-peeling & cosine basin deduplication
  const auto t_prep0 = std::chrono::steady_clock::now();
  const BasinDedupResult dedup = deduplicate_basins(
      req.residuals.data(), N, H, req.dedup_cos_thresh,
      req.subtract_batch_mean, req.mean_peel_weight);
  const auto t_prep1 = std::chrono::steady_clock::now();
  out.prep_ms = std::chrono::duration<double, std::milli>(t_prep1 - t_prep0).count();
  out.unique_basins = dedup.num_basins;

  const int M = dedup.num_basins;

  // Stage 2: Single-GEMM GPU batched lm_head projection across ALL M unique basins.
  // Scale unit-L2 directions to RMS=1 (||v|| = sqrt(H)): invariant for RMSNorm-wrapped backends,
  // and restores true logit temperature for raw lm_head projections (e.g. Qwen4).
  const auto t_gemm0 = std::chrono::steady_clock::now();
  const float rms1_scale = std::sqrt(static_cast<float>(std::max(1, H)));
  std::vector<float> rms1_basins(dedup.basin_vectors.size());
  for (std::size_t i = 0; i < dedup.basin_vectors.size(); ++i) {
    rms1_basins[i] = dedup.basin_vectors[i] * rms1_scale;
  }
  const std::vector<float> logits = backend.project_residuals_to_logits(rms1_basins, M);
  const auto t_gemm1 = std::chrono::steady_clock::now();
  out.gemm_ms = std::chrono::duration<double, std::milli>(t_gemm1 - t_gemm0).count();

  const int V = (M > 0 && !logits.empty()) ? static_cast<int>(logits.size() / static_cast<std::size_t>(M)) : 0;

  // Stage 3: GPU/SIMD contrastive hub-stripping & parallel top-K lexical decoding
  const auto t_simd0 = std::chrono::steady_clock::now();
  std::vector<SuperSelfIEPositionResult> basin_results(static_cast<std::size_t>(M));
  if (V > 0) {
    const auto topk_rows = extract_contrastive_topk(
        logits.data(), M, V, req.contrastive_alpha, 32, device_id);
    auto dec_fn = [&backend](int32_t tid) { return backend.decode_token_text(tid); };
    for (int m = 0; m < M; ++m) {
      auto& br = basin_results[static_cast<std::size_t>(m)];
      br.basin_id = m;
      br.entropy = topk_rows[static_cast<std::size_t>(m)].entropy;
      br.peak_logit = topk_rows[static_cast<std::size_t>(m)].max_adj_logit;
      br.saliency = dedup.basin_saliency[static_cast<std::size_t>(m)];
      build_concept_readout(topk_rows[static_cast<std::size_t>(m)], dec_fn, req.top_k,
                            br.simd_label, br.confidence, br.top_tokens);
      br.label = br.simd_label;
    }
  } else {
    for (int m = 0; m < M; ++m) {
      auto& br = basin_results[static_cast<std::size_t>(m)];
      br.basin_id = m;
      br.saliency = dedup.basin_saliency[static_cast<std::size_t>(m)];
      br.simd_label = "(lm_head unavailable)";
      br.label = br.simd_label;
    }
  }
  const auto t_simd1 = std::chrono::steady_clock::now();
  out.simd_ms = std::chrono::duration<double, std::milli>(t_simd1 - t_simd0).count();

  // Stage 4: Optional single-lock prefix-cached Patchscopes verbalization (Hybrid / Patchscope)
  const auto t_ps0 = std::chrono::steady_clock::now();
  if (req.mode == SuperSelfIEMode::Hybrid || req.mode == SuperSelfIEMode::Patchscope) {
    std::vector<int> order(static_cast<std::size_t>(M));
    std::iota(order.begin(), order.end(), 0);
    // Prioritize highest-saliency (most distinctive) basins first
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const float sa = basin_results[static_cast<std::size_t>(a)].saliency;
      const float sb = basin_results[static_cast<std::size_t>(b)].saliency;
      if (std::abs(sa - sb) > 1e-4f) return sa > sb;
      return basin_results[static_cast<std::size_t>(a)].confidence >
             basin_results[static_cast<std::size_t>(b)].confidence;
    });
    const int budget = (req.mode == SuperSelfIEMode::Patchscope)
                           ? M
                           : std::min(M, std::clamp(req.patchscope_limit, 1, 64));
    for (int k = 0; k < budget; ++k) {
      const int m = order[static_cast<std::size_t>(k)];
      SelfIEReq ps_req;
      ps_req.inject_layer = req.inject_layer;
      ps_req.max_tokens = std::clamp(req.max_tokens, 2, 24);
      ps_req.wait_lock = true;
      ps_req.residual.assign(
          dedup.basin_vectors.begin() + static_cast<std::size_t>(m) * H,
          dedup.basin_vectors.begin() + static_cast<std::size_t>(m + 1) * H);
      try {
        const SelfIEResult ps_res = backend.decode_peak(ps_req);
        if (!ps_res.verbalization.empty()) {
          std::string clean_ps = ps_res.verbalization;
          for (char& c : clean_ps) {
            if (c == '\n' || c == '\r' || c == '\t') c = ' ';
          }
          std::size_t a = 0;
          while (a < clean_ps.size() &&
                 (clean_ps[a] == ' ' || clean_ps[a] == '"' || clean_ps[a] == '\'' ||
                  clean_ps[a] == ':' || clean_ps[a] == '-')) {
            ++a;
          }
          std::size_t b = clean_ps.size();
          while (b > a && (clean_ps[b - 1] == ' ' || clean_ps[b - 1] == '"' || clean_ps[b - 1] == '\'')) {
            --b;
          }
          clean_ps = clean_ps.substr(a, b - a);
          if (!clean_ps.empty()) {
            basin_results[static_cast<std::size_t>(m)].patchscope_label = clean_ps;
            basin_results[static_cast<std::size_t>(m)].label = clean_ps;
            ++out.patchscope_decoded;
          }
        }
      } catch (...) {
        // Keep the instant SIMD vocab label if Patchscope fails for one basin
      }
    }
  }
  const auto t_ps1 = std::chrono::steady_clock::now();
  out.patchscope_ms = std::chrono::duration<double, std::milli>(t_ps1 - t_ps0).count();

  // Map deduplicated basin readouts back to all N requested brane positions
  out.positions.resize(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) {
    const int m = dedup.pos_to_basin[static_cast<std::size_t>(i)];
    out.positions[static_cast<std::size_t>(i)] = basin_results[static_cast<std::size_t>(m)];
    out.positions[static_cast<std::size_t>(i)].index = i;
  }

  const auto t_end = std::chrono::steady_clock::now();
  out.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  out.positions_per_sec = (out.total_ms > 1e-4) ? (static_cast<double>(N) * 1000.0 / out.total_ms) : 0.0;
  if (req.mode == SuperSelfIEMode::SimdVocab) {
    out.method = "simd_contrastive_lm_head";
  } else if (req.mode == SuperSelfIEMode::Hybrid) {
    out.method = "hybrid_simd_patchscope";
  } else {
    out.method = "simd_patchscope";
  }
  return out;
}

}  // namespace autobrane
