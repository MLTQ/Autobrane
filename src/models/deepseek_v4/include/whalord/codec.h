#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace whalord {

enum class WeightRate : std::uint8_t {
  Unknown = 0,
  MXFP4 = 1,   // Native DeepSeek 4.25 bpw (E2M1 + UE8M0/32)
  RTR2 = 2,    // 2.0 bpw periodic (2,) 12-bit rotated row trellis + FP16 row scale
  RTR2P5 = 3,  // 2.5 bpw periodic (2, 3)
  RTR3 = 4,    // 3.0 bpw periodic (3,)
  RTR3P5 = 5,  // 3.5 bpw periodic (3, 4)
  RTR4 = 6,    // 4.0 bpw periodic (4,)
  LM6 = 7,     // 6-bit Lloyd-Max (lm_head)
  FP8 = 8,     // Block-32 FP8 E4M3 + UE8M0
  BF16 = 9,
};

inline constexpr bool is_rtr_rate(WeightRate r) noexcept {
  return r == WeightRate::RTR2 || r == WeightRate::RTR2P5 || r == WeightRate::RTR3 ||
         r == WeightRate::RTR3P5 || r == WeightRate::RTR4;
}

inline WeightRate parse_weight_rate(std::string_view s) {
  if (s == "mxfp4") return WeightRate::MXFP4;
  if (s == "rtr2") return WeightRate::RTR2;
  if (s == "rtr2p5") return WeightRate::RTR2P5;
  if (s == "rtr3") return WeightRate::RTR3;
  if (s == "rtr3p5") return WeightRate::RTR3P5;
  if (s == "rtr4") return WeightRate::RTR4;
  if (s == "lm6") return WeightRate::LM6;
  if (s == "fp8") return WeightRate::FP8;
  if (s == "bf16") return WeightRate::BF16;
  return WeightRate::Unknown;
}

inline constexpr std::string_view weight_rate_name(WeightRate r) noexcept {
  switch (r) {
    case WeightRate::MXFP4: return "mxfp4";
    case WeightRate::RTR2: return "rtr2";
    case WeightRate::RTR2P5: return "rtr2p5";
    case WeightRate::RTR3: return "rtr3";
    case WeightRate::RTR3P5: return "rtr3p5";
    case WeightRate::RTR4: return "rtr4";
    case WeightRate::LM6: return "lm6";
    case WeightRate::FP8: return "fp8";
    case WeightRate::BF16: return "bf16";
    default: return "unknown";
  }
}

struct RtrSchedule {
  int period = 1;       // 1 or 2 columns per period
  int step0 = 2;        // bits for even column
  int step1 = 2;        // bits for odd column (same as step0 if period == 1)
  int period_bits = 2;  // step0 (period=1) or step0+step1 (period=2)
};

inline constexpr RtrSchedule rtr_schedule(WeightRate r) noexcept {
  switch (r) {
    case WeightRate::RTR2:   return {1, 2, 2, 2};
    case WeightRate::RTR2P5: return {2, 2, 3, 5};
    case WeightRate::RTR3:   return {1, 3, 3, 3};
    case WeightRate::RTR3P5: return {2, 3, 4, 7};
    case WeightRate::RTR4:   return {1, 4, 4, 4};
    default:                 return {1, 0, 0, 0};
  }
}

// Number of uint32 words per row of K columns for an RTR rate.
inline constexpr std::size_t rtr_words_per_row(std::size_t K, WeightRate r) noexcept {
  const RtrSchedule sch = rtr_schedule(r);
  if (sch.period_bits == 0) return 0;
  return ((K / static_cast<std::size_t>(sch.period)) * static_cast<std::size_t>(sch.period_bits)) / 32;
}

// Exact byte slice of one matrix inside an expert binary record (codes/weights + scales).
struct MatrixByteSlice {
  std::size_t codes_offset = 0;
  std::size_t codes_bytes = 0;
  std::size_t scales_offset = 0;
  std::size_t scales_bytes = 0;
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t words_per_row = 0;  // for RTR
};

// Complete verified sub-record layout of one expert in `experts/layer_XX.bin`.
// Verified order: w1 [inter, dim], w2 [dim, inter], w3 [inter, dim].
struct ExpertByteLayout {
  WeightRate rate = WeightRate::Unknown;
  MatrixByteSlice w1;
  MatrixByteSlice w2;
  MatrixByteSlice w3;
  std::size_t total_bytes = 0;
};

inline ExpertByteLayout compute_expert_layout(WeightRate rate, std::size_t dim, std::size_t inter_dim) {
  ExpertByteLayout out;
  out.rate = rate;
  auto pack_matrix = [&](MatrixByteSlice& s, std::size_t rows, std::size_t cols, std::size_t off) -> std::size_t {
    s.rows = rows;
    s.cols = cols;
    s.codes_offset = off;
    if (rate == WeightRate::MXFP4) {
      s.words_per_row = 0;
      s.codes_bytes = rows * (cols / 2);
      s.scales_offset = off + s.codes_bytes;
      s.scales_bytes = rows * (cols / 32);
    } else if (is_rtr_rate(rate)) {
      s.words_per_row = rtr_words_per_row(cols, rate);
      s.codes_bytes = rows * s.words_per_row * sizeof(std::uint32_t);
      s.scales_offset = off + s.codes_bytes;
      s.scales_bytes = rows * sizeof(std::uint16_t);  // FP16 per-row scale
    } else {
      throw std::invalid_argument("Unsupported expert WeightRate");
    }
    return s.scales_offset + s.scales_bytes;
  };

  std::size_t off = 0;
  off = pack_matrix(out.w1, inter_dim, dim, off);
  off = pack_matrix(out.w2, dim, inter_dim, off);
  off = pack_matrix(out.w3, inter_dim, dim, off);
  out.total_bytes = off;
  return out;
}

// Host-side bit-exact reference codecs (used for unit tests & FP64 oracles).
inline constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float ue8m0_to_f32_host(std::uint8_t e) noexcept {
  if (e == 255u) return 0.0f;  // NaN sentinel -> 0
  return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

inline float fp16_bits_to_f32_host(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// Extract the 12-bit forward MSB-first trellis state for column `c` from row `codes[wpr]`.
inline std::uint32_t rtr_state_at_col(const std::uint32_t* row_codes, std::size_t col, RtrSchedule sch) noexcept {
  const std::size_t period_idx = col / static_cast<std::size_t>(sch.period);
  const std::size_t rem = col % static_cast<std::size_t>(sch.period);
  // Bit index (from MSB of word 0) immediately AFTER column `col`'s bits:
  const std::size_t end_bit = period_idx * static_cast<std::size_t>(sch.period_bits) +
                              static_cast<std::size_t>(rem == 0 ? sch.step0 : sch.period_bits);
  // We want the 12 bits ending at end_bit (exclusive): [end_bit - 12, end_bit).
  const std::size_t wi = (end_bit - 1) >> 5;
  const unsigned bit_in_word = static_cast<unsigned>((end_bit - 1) & 31u);  // 0..31 from MSB
  const unsigned shift_right = 31u - bit_in_word;  // bits below end_bit in word wi
  const std::uint32_t w_curr = row_codes[wi];
  const std::uint32_t w_prev = (wi > 0) ? row_codes[wi - 1] : 0u;
  // Combine [w_prev (hi 32) | w_curr (lo 32)] and shift right by shift_right.
  const std::uint64_t combined = (static_cast<std::uint64_t>(w_prev) << 32) | static_cast<std::uint64_t>(w_curr);
  return static_cast<std::uint32_t>((combined >> shift_right) & 0xFFFu);
}

// Exact host-side Sylvester(q) ⊗ Paley(p) input rotation (float64 intermediate for oracle precision).
inline void paley_rht_in_host(
    const double* x,
    const float* sign_scale,
    const float* paley,
    int K,
    int p,
    double* y_out) {
  const int q = K / p;
  std::vector<double> buf(static_cast<std::size_t>(K));
  for (int i = 0; i < K; ++i) {
    buf[i] = x[i] * static_cast<double>(sign_scale[i]);
  }
  // Unnormalized FWHT along q (stride = p, shape [q, p]).
  for (int h = 1; h < q; h <<= 1) {
    for (int i = 0; i < q; i += (h << 1)) {
      for (int j = 0; j < h; ++j) {
        double* a = buf.data() + static_cast<std::size_t>(i + j) * p;
        double* b = buf.data() + static_cast<std::size_t>(i + j + h) * p;
        for (int c = 0; c < p; ++c) {
          const double u = a[c];
          const double v = b[c];
          a[c] = u + v;
          b[c] = u - v;
        }
      }
    }
  }
  // Right-multiply each [p] slice by paley^T: y[r, j] = sum_c buf[r, c] * paley[j, c].
  if (p == 1) {
    const double p0 = static_cast<double>(paley[0]);
    for (int i = 0; i < K; ++i) y_out[i] = buf[i] * p0;
    return;
  }
  for (int r = 0; r < q; ++r) {
    const double* src = buf.data() + static_cast<std::size_t>(r) * p;
    double* dst = y_out + static_cast<std::size_t>(r) * p;
    for (int j = 0; j < p; ++j) {
      double acc = 0.0;
      const float* prow = paley + static_cast<std::size_t>(j) * p;
      for (int c = 0; c < p; ++c) {
        acc += src[c] * static_cast<double>(prow[c]);
      }
      dst[j] = acc;
    }
  }
}

}  // namespace whalord
