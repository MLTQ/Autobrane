#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace lechaton {

// Single routed MXFP4 expert execution job on CPU (stock 3,342,336 B NemoChonk layout):
//   blob + 0                 : W1_q [4096, 384]   (packed E2M1 nibbles, 2 weights/byte)
//   blob + 1,572,864         : W1_s [4096, 24]    (UE8M0 scales, 1/32 weights)
//   blob + 1,671,168         : W2_q [768, 2048]   (packed E2M1 nibbles)
//   blob + 3,244,032         : W2_s [768, 128]    (UE8M0 scales)
//
// Computes: y[0..767] = route_weight * W2(clamped_relu2(W1(z), clamp_scale)).
struct CpuExpertJob {
  const std::uint8_t* blob = nullptr;
  const float* z = nullptr;   // Input latent [768]
  float* y = nullptr;         // Output latent [768]
  float route_weight = 1.0f;
  float clamp_scale = 16.0f;
};

// ReLU^2-sparse AVX2+FMA+F16C MXFP4 CPU expert executor with a persistent low-latency thread pool.
// Exploits the ~85.6% ReLU^2 activation sparsity in W2 using a per-block 4-bit quarter-nonzero
// bitmask (zero extra RAM, bit-exact with dense evaluation).
class CpuMxfp4ExpertPool {
 public:
  explicit CpuMxfp4ExpertPool(int num_threads = 0);
  ~CpuMxfp4ExpertPool();

  CpuMxfp4ExpertPool(const CpuMxfp4ExpertPool&) = delete;
  CpuMxfp4ExpertPool& operator=(const CpuMxfp4ExpertPool&) = delete;

  // Submit jobs asynchronously (returns immediately; workers start right away).
  void submit(const CpuExpertJob* jobs, int count);
  // Wait for the currently submitted batch (caller participates as thread 0).
  void wait();
  // Synchronous convenience wrapper (`submit` + `wait`).
  void run(const CpuExpertJob* jobs, int count);

  int threads() const noexcept;
  const char* isa() const noexcept;
  bool force_isa(const char* name);  // "avx2" or "scalar" (for oracle testing)

  // Measure average microseconds per MXFP4 expert on this CPU (used by startup auto-calibration
  // to decide whether CPU miss compute beats PCIe H2D for the current L1 fraction / link speed).
  double benchmark_us_per_expert(const std::uint8_t* sample_blob, int iters = 8);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

namespace detail {

struct CpuMxfp4Tables {
  float mx_one[256];
  float mx_half[256];
  CpuMxfp4Tables();
};

void mxfp4_rows_dot_scalar(const CpuMxfp4Tables& T,
                           const std::uint8_t* w_q,
                           const std::uint8_t* w_s,
                           int K, int r0, int nrows,
                           const float* x, float* out);
void mxfp4_rows_dot_m_scalar(const CpuMxfp4Tables& T,
                             const std::uint8_t* w_q,
                             const std::uint8_t* w_s,
                             int K, int r0, int nrows,
                             const float* const* xs, int M, float* const* outs);
void mxfp4_act128_scalar(float* h, float clamp_scale);

#if defined(__x86_64__) || defined(_M_X64)
void mxfp4_rows_dot_avx2(const CpuMxfp4Tables& T,
                         const std::uint8_t* w_q,
                         const std::uint8_t* w_s,
                         int K, int r0, int nrows,
                         const float* x, float* out);
void mxfp4_rows_dot_m_avx2(const CpuMxfp4Tables& T,
                           const std::uint8_t* w_q,
                           const std::uint8_t* w_s,
                           int K, int r0, int nrows,
                           const float* const* xs, int M, float* const* outs);
void mxfp4_act128_avx2(float* h, float clamp_scale);
#endif

}  // namespace detail

}  // namespace lechaton
