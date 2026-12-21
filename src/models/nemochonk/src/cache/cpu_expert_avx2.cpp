#include "cache/cpu_expert_avx2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LECHATON_CPU_PAUSE() _mm_pause()
#else
#define LECHATON_CPU_PAUSE() std::this_thread::yield()
#endif

namespace lechaton {

namespace detail {

CpuMxfp4Tables::CpuMxfp4Tables() {
  for (int i = 0; i < 256; ++i) {
    mx_one[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
    mx_half[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 128);
  }
}

static constexpr float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

void mxfp4_rows_dot_scalar(const CpuMxfp4Tables& T,
                           const std::uint8_t* w_q,
                           const std::uint8_t* w_s,
                           int K, int r0, int nrows,
                           const float* x, float* out) {
  const std::size_t rb = static_cast<std::size_t>(K >> 1);
  const std::size_t sb = static_cast<std::size_t>(K >> 5);
  const int nb = K >> 5;
  for (int i = 0; i < nrows; ++i) {
    const int r = r0 + i;
    const std::uint8_t* wr = w_q + static_cast<std::size_t>(r) * rb;
    const std::uint8_t* sr = w_s + static_cast<std::size_t>(r) * sb;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      float blk = 0.0f;
      const float* xb = x + b * 32;
      const std::uint8_t* wb = wr + b * 16;
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t byte = wb[j];
        blk += kE2M1[byte & 15u] * xb[2 * j] + kE2M1[byte >> 4] * xb[2 * j + 1];
      }
      acc += blk * T.mx_one[sr[b]];
    }
    out[i] = acc;
  }
}

void mxfp4_rows_dot_m_scalar(const CpuMxfp4Tables& T,
                             const std::uint8_t* w_q,
                             const std::uint8_t* w_s,
                             int K, int r0, int nrows,
                             const float* const* xs, int M, float* const* outs) {
  for (int m = 0; m < M; ++m) {
    mxfp4_rows_dot_scalar(T, w_q, w_s, K, r0, nrows, xs[m], outs[m]);
  }
}

void mxfp4_act128_scalar(float* h, float clamp_scale) {
  const float inv = 1.0f / clamp_scale;
  for (int i = 0; i < 128; ++i) {
    const float v = h[i];
    if (v <= 0.0f) {
      h[i] = 0.0f;
    } else {
      const float r = clamp_scale * std::tanh(v * inv);
      h[i] = r * r;
    }
  }
}

}  // namespace detail

namespace {

constexpr int kW1Rows = 4096;
constexpr int kW1Cols = 768;
constexpr int kW2Rows = 768;
constexpr int kW2Cols = 4096;
constexpr std::size_t kW1ScaleOff = 4096ULL * 384ULL;
constexpr std::size_t kW2QOff = 4096ULL * (384ULL + 24ULL);
constexpr std::size_t kW2ScaleOff = kW2QOff + 768ULL * 2048ULL;
constexpr int kP1Blk = 128;
constexpr int kP1Items = kW1Rows / kP1Blk;  // 32
constexpr int kP2Blk = 16;
constexpr int kP2Items = kW2Rows / kP2Blk;  // 48

inline void wait_backoff(unsigned& n) {
  ++n;
  if (n < 256u) {
    LECHATON_CPU_PAUSE();
  } else if (n < 1024u) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::microseconds(25));
  }
}

bool cpu_supports_avx2() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("f16c");
#else
  return false;
#endif
}

}  // namespace

struct CpuMxfp4ExpertPool::Impl {
  using DotFn = void (*)(const detail::CpuMxfp4Tables&, const std::uint8_t*, const std::uint8_t*,
                         int, int, int, const float*, float*);
  using DotMFn = void (*)(const detail::CpuMxfp4Tables&, const std::uint8_t*, const std::uint8_t*,
                          int, int, int, const float* const*, int, float* const*);
  using ActFn = void (*)(float*, float);

  detail::CpuMxfp4Tables T;
  DotFn dot = detail::mxfp4_rows_dot_scalar;
  DotMFn dotm = detail::mxfp4_rows_dot_m_scalar;
  ActFn act = detail::mxfp4_act128_scalar;
  const char* isa_name = "scalar";

  int nthreads = 1;
  int spin_us = 150;
  std::vector<std::thread> workers;

  static constexpr std::int64_t kClosed = -(static_cast<std::int64_t>(1) << 40);
  alignas(64) std::atomic<std::int64_t> ctr{kClosed};
  int total_items = 0;
  alignas(64) std::atomic<std::uint32_t> wake_gen{0};
  std::atomic<int> sleepers{0};
  std::atomic<bool> stop{false};
  alignas(64) std::atomic<int> done{0};

  const CpuExpertJob* jobs = nullptr;
  int n = 0;
  std::vector<float> a_buf;  // [n, 4096]
  std::unique_ptr<std::atomic<int>[]> p1_left;
  int p1_cap = 0;

  static constexpr int kUMax = 8;
  int nu = 0;
  std::vector<int> mem, ustart, ulen;
  std::vector<std::pair<const std::uint8_t*, int>> sortbuf;
  bool whole = false;
  int m1 = 1, m2 = 1;
  int i1 = kP1Items, i2 = kP2Items;
  bool pending = false;

  void w1_blocks(int u, int b, int nb) {
    const int M = ulen[static_cast<std::size_t>(u)];
    const int* mj = mem.data() + ustart[static_cast<std::size_t>(u)];
    const CpuExpertJob& j0 = jobs[mj[0]];
    const std::uint8_t* w1_q = j0.blob;
    const std::uint8_t* w1_s = j0.blob + kW1ScaleOff;

    const float* xs[kUMax];
    for (int m = 0; m < M; ++m) xs[m] = jobs[mj[m]].z;

    for (int bb = b; bb < b + nb; ++bb) {
      alignas(64) float h[kUMax][kP1Blk];
      if (M == 1) {
        dot(T, w1_q, w1_s, kW1Cols, bb * kP1Blk, kP1Blk, xs[0], h[0]);
      } else {
        float* outs[kUMax];
        for (int m = 0; m < M; ++m) outs[m] = h[m];
        dotm(T, w1_q, w1_s, kW1Cols, bb * kP1Blk, kP1Blk, xs, M, outs);
      }
      for (int m = 0; m < M; ++m) {
        const CpuExpertJob& jm = jobs[mj[m]];
        act(h[m], jm.clamp_scale);
        const std::size_t off =
            static_cast<std::size_t>(mj[m]) * kW1Rows + static_cast<std::size_t>(bb) * kP1Blk;
        std::memcpy(a_buf.data() + off, h[m], sizeof(float) * kP1Blk);
      }
    }
  }

  void w2_rows(int u, int r0, int nr) {
    const int M = ulen[static_cast<std::size_t>(u)];
    const int* mj = mem.data() + ustart[static_cast<std::size_t>(u)];
    const CpuExpertJob& j0 = jobs[mj[0]];
    const std::uint8_t* w2_q = j0.blob + kW2QOff;
    const std::uint8_t* w2_s = j0.blob + kW2ScaleOff;

    if (M == 1) {
      const int j = mj[0];
      float* dst = jobs[j].y + r0;
      dot(T, w2_q, w2_s, kW2Cols, r0, nr,
          a_buf.data() + static_cast<std::size_t>(j) * kW1Rows, dst);
      const float rw = jobs[j].route_weight;
      if (rw != 1.0f) {
        for (int r = 0; r < nr; ++r) dst[r] *= rw;
      }
      return;
    }

    const float* xs[kUMax];
    float* outs[kUMax];
    for (int m = 0; m < M; ++m) {
      xs[m] = a_buf.data() + static_cast<std::size_t>(mj[m]) * kW1Rows;
      outs[m] = jobs[mj[m]].y + r0;
    }
    dotm(T, w2_q, w2_s, kW2Cols, r0, nr, xs, M, outs);
    for (int m = 0; m < M; ++m) {
      const float rw = jobs[mj[m]].route_weight;
      if (rw != 1.0f) {
        for (int r = 0; r < nr; ++r) outs[m][r] *= rw;
      }
    }
  }

  void do_item(int it) {
    if (whole) {
      w1_blocks(it, 0, kP1Items);
      w2_rows(it, 0, kW2Rows);
      return;
    }
    const int n1 = nu * i1;
    if (it < n1) {
      const int u = it / i1;
      const int b = it % i1;
      w1_blocks(u, b * m1, m1);
      p1_left[static_cast<std::size_t>(u)].fetch_sub(1, std::memory_order_release);
    } else {
      const int k = it - n1;
      const int u = k / i2;
      const int b = k % i2;
      for (unsigned w = 0; p1_left[static_cast<std::size_t>(u)].load(std::memory_order_acquire) != 0;) {
        wait_backoff(w);
      }
      w2_rows(u, b * kP2Blk * m2, kP2Blk * m2);
    }
  }

  void work() {
    for (;;) {
      const std::int64_t v = ctr.fetch_sub(1, std::memory_order_acq_rel);
      if (v <= 0) return;
      do_item(total_items - static_cast<int>(v));
      done.fetch_add(1, std::memory_order_release);
    }
  }

  void worker_main() {
    std::uint32_t seen = wake_gen.load(std::memory_order_acquire);
    for (;;) {
      auto t0 = std::chrono::steady_clock::now();
      std::uint32_t g = seen;
      for (int it = 0;; ++it) {
        if (stop.load(std::memory_order_acquire)) return;
        g = wake_gen.load(std::memory_order_acquire);
        if (g != seen) break;
        if ((it & 63) == 63 &&
            std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) {
          sleepers.fetch_add(1, std::memory_order_seq_cst);
          if (wake_gen.load(std::memory_order_seq_cst) == seen &&
              !stop.load(std::memory_order_seq_cst)) {
            wake_gen.wait(seen, std::memory_order_seq_cst);
          }
          sleepers.fetch_sub(1, std::memory_order_seq_cst);
          t0 = std::chrono::steady_clock::now();
          it = 0;
        }
        LECHATON_CPU_PAUSE();
      }
      seen = g;
      work();
    }
  }

  void finish() {
    work();
    for (unsigned w = 0; done.load(std::memory_order_acquire) != total_items;) {
      wait_backoff(w);
    }
    ctr.store(kClosed, std::memory_order_relaxed);
    pending = false;
  }
};

CpuMxfp4ExpertPool::CpuMxfp4ExpertPool(int num_threads) : p_(std::make_unique<Impl>()) {
  Impl& I = *p_;
  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 0) hw = 4;
  // Default to physical-core count (~hw/2 capped to [2..16]) to avoid SMT contention on AVX2 FMA.
  int nt = (num_threads > 0) ? num_threads : std::clamp(hw / 2, 2, 16);
  I.nthreads = std::max(1, nt);

  if (!force_isa("avx2")) {
    force_isa("scalar");
  }
  for (int i = 1; i < I.nthreads; ++i) {
    I.workers.emplace_back([&I]() { I.worker_main(); });
  }
}

CpuMxfp4ExpertPool::~CpuMxfp4ExpertPool() {
  if (!p_) return;
  Impl& I = *p_;
  if (I.pending) I.finish();
  I.stop.store(true, std::memory_order_seq_cst);
  I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
  I.wake_gen.notify_all();
  for (auto& t : I.workers) {
    if (t.joinable()) t.join();
  }
}

int CpuMxfp4ExpertPool::threads() const noexcept { return p_->nthreads; }
const char* CpuMxfp4ExpertPool::isa() const noexcept { return p_->isa_name; }

bool CpuMxfp4ExpertPool::force_isa(const char* name) {
  Impl& I = *p_;
  if (std::strcmp(name, "scalar") == 0) {
    I.dot = detail::mxfp4_rows_dot_scalar;
    I.dotm = detail::mxfp4_rows_dot_m_scalar;
    I.act = detail::mxfp4_act128_scalar;
    I.isa_name = "scalar";
    return true;
  }
#if defined(__x86_64__) || defined(_M_X64)
  if (std::strcmp(name, "avx2") == 0 && cpu_supports_avx2()) {
    I.dot = detail::mxfp4_rows_dot_avx2;
    I.dotm = detail::mxfp4_rows_dot_m_avx2;
    I.act = detail::mxfp4_act128_avx2;
    I.isa_name = "avx2";
    return true;
  }
#endif
  return false;
}

void CpuMxfp4ExpertPool::submit(const CpuExpertJob* jobs, int count) {
  Impl& I = *p_;
  if (I.pending) I.finish();
  if (count <= 0) return;

  I.mem.clear();
  I.ustart.clear();
  I.ulen.clear();
  if (count > 1) {
    I.sortbuf.resize(static_cast<std::size_t>(count));
    for (int j = 0; j < count; ++j) I.sortbuf[static_cast<std::size_t>(j)] = {jobs[j].blob, j};
    std::sort(I.sortbuf.begin(), I.sortbuf.end());
    for (int j = 0; j < count; ++j) {
      const bool same = (j > 0 &&
                         I.sortbuf[static_cast<std::size_t>(j)].first ==
                             I.sortbuf[static_cast<std::size_t>(j - 1)].first &&
                         I.ulen.back() < Impl::kUMax);
      if (!same) {
        I.ustart.push_back(j);
        I.ulen.push_back(0);
      }
      I.mem.push_back(I.sortbuf[static_cast<std::size_t>(j)].second);
      ++I.ulen.back();
    }
  } else {
    I.mem.push_back(0);
    I.ustart.push_back(0);
    I.ulen.push_back(1);
  }

  const int nu = static_cast<int>(I.ulen.size());
  I.nu = nu;
  const int nt = I.nthreads;
  I.whole = (nt == 1) || (nu >= 2 * nt);
  I.m1 = 1;
  I.m2 = 1;
  if (!I.whole) {
    const int want = 4 * nt;
    while (I.m1 < 8 && nu * (kP1Items / (I.m1 * 2)) >= want) I.m1 *= 2;
    for (int c : {2, 3, 4, 6, 8, 12}) {
      if (nu * (kP2Items / c) >= want) I.m2 = c;
    }
  }
  I.i1 = kP1Items / I.m1;
  I.i2 = kP2Items / I.m2;
  const int total = I.whole ? nu : nu * (I.i1 + I.i2);

  I.jobs = jobs;
  I.n = count;
  I.a_buf.resize(static_cast<std::size_t>(count) * kW1Rows);
  if (I.p1_cap < nu) {
    I.p1_left.reset(new std::atomic<int>[static_cast<std::size_t>(nu)]);
    I.p1_cap = nu;
  }
  for (int u = 0; u < nu; ++u) {
    I.p1_left[static_cast<std::size_t>(u)].store(I.i1, std::memory_order_relaxed);
  }

  I.done.store(0, std::memory_order_relaxed);
  I.total_items = total;
  I.pending = true;
  I.ctr.store(total, std::memory_order_release);
  I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
  if (I.sleepers.load(std::memory_order_seq_cst) > 0) {
    I.wake_gen.notify_all();
  }
}

void CpuMxfp4ExpertPool::wait() {
  if (p_->pending) p_->finish();
}

void CpuMxfp4ExpertPool::run(const CpuExpertJob* jobs, int count) {
  submit(jobs, count);
  wait();
}

double CpuMxfp4ExpertPool::benchmark_us_per_expert(const std::uint8_t* sample_blob, int iters) {
  if (!sample_blob || iters <= 0) return 1e9;
  alignas(64) float z[kW1Cols];
  alignas(64) float y[kW2Rows];
  for (int i = 0; i < kW1Cols; ++i) {
    z[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
  }
  CpuExpertJob job{sample_blob, z, y, 0.25f, 16.0f};
  // Warmup
  run(&job, 1);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    run(&job, 1);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double total_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  return total_us / static_cast<double>(iters);
}

}  // namespace lechaton
