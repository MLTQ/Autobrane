// Compiled with `-mavx2 -mfma -mf16c` (only invoked after runtime AVX2+FMA+F16C detection).
// ReLU^2-sparse AVX2 MXFP4 row kernels adapted from Strata v0.2.36 (MIT).
#include "cache/cpu_expert_avx2.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace lechaton::detail {

namespace {

inline float hsum8(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

// ReLU^2-sparse MXFP4 32-weight block dot product (skips zero 8-float quarters, bit-exact).
inline __m256 mx_blk_sp(const std::uint8_t* wp, const float* xs, std::uint8_t qmask,
                        __m128i lut, __m128i m0f) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
  const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
  const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
  __m256 a = _mm256_setzero_ps();
  __m256 b = _mm256_setzero_ps();
  if (qmask & 3u) {
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);  // elements 0..15
    if (qmask & 1u) {
      a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), _mm256_loadu_ps(xs));
    }
    if (qmask & 2u) {
      b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))),
                        _mm256_loadu_ps(xs + 8));
    }
  }
  if (qmask & 12u) {
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);  // elements 16..31
    if (qmask & 4u) {
      a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)),
                          _mm256_loadu_ps(xs + 16), a);
    }
    if (qmask & 8u) {
      b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))),
                          _mm256_loadu_ps(xs + 24), b);
    }
  }
  return _mm256_add_ps(a, b);
}

template <int R>
inline void rows_mx_r(const CpuMxfp4Tables& T,
                      const std::uint8_t* w_q, const std::uint8_t* w_s,
                      std::size_t rb, std::size_t sb, int r0, int nb,
                      const float* x, const std::uint8_t* nz4, float* out) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i m0f = _mm_set1_epi8(0x0F);
  __m256 acc[R];
  for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
  const std::uint8_t* wr[R];
  const std::uint8_t* sr[R];
  for (int r = 0; r < R; ++r) {
    wr[r] = w_q + static_cast<std::size_t>(r0 + r) * rb;
    sr[r] = w_s + static_cast<std::size_t>(r0 + r) * sb;
  }
  for (int b = 0; b < nb; ++b) {
    const std::uint8_t m = nz4[b];
    if (!m) continue;
    const float* xb = x + 32 * b;
    for (int r = 0; r < R; ++r) {
      acc[r] = _mm256_fmadd_ps(mx_blk_sp(wr[r] + 16 * b, xb, m, lut, m0f),
                               _mm256_set1_ps(T.mx_half[sr[r][b]]), acc[r]);
    }
  }
  for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int M>
void rows_mx_m(const CpuMxfp4Tables& T,
               const std::uint8_t* w_q, const std::uint8_t* w_s,
               int K, int b0, int b1, int r0, int nrows,
               const float* const* xs, float* const* outs) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i m0f = _mm_set1_epi8(0x0F);
  const std::size_t rb = static_cast<std::size_t>(K >> 1);
  const std::size_t sbn = static_cast<std::size_t>(K >> 5);
  for (int i = 0; i < nrows; ++i) {
    const int r = r0 + i;
    const std::uint8_t* wr = w_q + static_cast<std::size_t>(r) * rb;
    const std::uint8_t* sc = w_s + static_cast<std::size_t>(r) * sbn;
    __m256 acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = b0; b < b1; ++b) {
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + 16 * b));
      const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
      const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
      const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
      const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
      const __m256 s = _mm256_set1_ps(T.mx_half[sc[b]]);
      const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), s);
      const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), s);
      const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), s);
      const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), s);
      for (int m = 0; m < M; ++m) {
        const float* xb = xs[m] + 32 * b;
        acc[m] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb), acc[m]);
        acc[m] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc[m]);
        acc[m] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), acc[m]);
        acc[m] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), acc[m]);
      }
    }
    for (int m = 0; m < M; ++m) {
      outs[m][i] = (b0 ? outs[m][i] : 0.0f) + hsum8(acc[m]);
    }
  }
}

template <int M>
void rows_mx_m_dispatch(const CpuMxfp4Tables& T,
                        const std::uint8_t* w_q, const std::uint8_t* w_s,
                        int K, int r0, int nrows,
                        const float* const* xs, float* const* outs) {
  const int cb = 8 * ((6144 / (256 * M)) > 0 ? (6144 / (256 * M)) : 1);
  const int nb = K >> 5;
  for (int rr = 0; rr < nrows; rr += 16) {
    float* o2[M];
    for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
    const int nr = (nrows - rr < 16) ? (nrows - rr) : 16;
    for (int b0 = 0; b0 < nb; b0 += cb) {
      rows_mx_m<M>(T, w_q, w_s, K, b0, (b0 + cb < nb) ? (b0 + cb) : nb, r0 + rr, nr, xs, o2);
    }
  }
}

// Eigen rational fast tanh (float accuracy < 1 ULP, clamped at +-7.9053)
inline __m256 tanh8(__m256 x) {
  x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)),
                    _mm256_set1_ps(-7.90531110763549805f));
  const __m256 x2 = _mm256_mul_ps(x, x);
  __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
  p = _mm256_mul_ps(p, x);
  __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
  const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
  const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
  return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}

}  // namespace

void mxfp4_rows_dot_avx2(const CpuMxfp4Tables& T,
                         const std::uint8_t* w_q,
                         const std::uint8_t* w_s,
                         int K, int r0, int nrows,
                         const float* x, float* out) {
  if ((K & 63) != 0 || K > 8192) {
    mxfp4_rows_dot_scalar(T, w_q, w_s, K, r0, nrows, x, out);
    return;
  }
  const std::size_t rb = static_cast<std::size_t>(K >> 1);
  const std::size_t sb = static_cast<std::size_t>(K >> 5);
  const int nb = K >> 5;
  std::uint8_t nz4[256];
  const __m256 z = _mm256_setzero_ps();
  for (int b = 0; b < nb; ++b) {
    const float* xb = x + 32 * b;
    std::uint8_t m = 0;
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb), z, _CMP_NEQ_OQ))) m |= 1u;
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 8), z, _CMP_NEQ_OQ))) m |= 2u;
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 16), z, _CMP_NEQ_OQ))) m |= 4u;
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 24), z, _CMP_NEQ_OQ))) m |= 8u;
    nz4[b] = m;
  }
  int i = 0;
  for (; i + 2 <= nrows; i += 2) {
    rows_mx_r<2>(T, w_q, w_s, rb, sb, r0 + i, nb, x, nz4, out + i);
  }
  if (i < nrows) {
    rows_mx_r<1>(T, w_q, w_s, rb, sb, r0 + i, nb, x, nz4, out + i);
  }
}

void mxfp4_rows_dot_m_avx2(const CpuMxfp4Tables& T,
                           const std::uint8_t* w_q,
                           const std::uint8_t* w_s,
                           int K, int r0, int nrows,
                           const float* const* xs, int M, float* const* outs) {
  if ((K & 63) != 0) {
    for (int m = 0; m < M; ++m) mxfp4_rows_dot_avx2(T, w_q, w_s, K, r0, nrows, xs[m], outs[m]);
    return;
  }
  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mc = (M - m0 < 4) ? (M - m0) : 4;
    switch (mc) {
      case 1: mxfp4_rows_dot_avx2(T, w_q, w_s, K, r0, nrows, xs[m0], outs[m0]); break;
      case 2: rows_mx_m_dispatch<2>(T, w_q, w_s, K, r0, nrows, xs + m0, outs + m0); break;
      case 3: rows_mx_m_dispatch<3>(T, w_q, w_s, K, r0, nrows, xs + m0, outs + m0); break;
      default: rows_mx_m_dispatch<4>(T, w_q, w_s, K, r0, nrows, xs + m0, outs + m0); break;
    }
  }
}

void mxfp4_act128_avx2(float* h, float clamp_scale) {
  const __m256 z = _mm256_setzero_ps();
  const __m256 c = _mm256_set1_ps(clamp_scale);
  const __m256 inv = _mm256_set1_ps(1.0f / clamp_scale);
  for (int i = 0; i < 16; ++i) {
    __m256 v = _mm256_loadu_ps(h + 8 * i);
    if (_mm256_movemask_ps(_mm256_cmp_ps(v, z, _CMP_GT_OQ)) == 0) {
      _mm256_storeu_ps(h + 8 * i, z);
    } else {
      const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, tanh8(_mm256_mul_ps(v, inv))), z);
      _mm256_storeu_ps(h + 8 * i, _mm256_mul_ps(r, r));
    }
  }
}

}  // namespace lechaton::detail
#endif
