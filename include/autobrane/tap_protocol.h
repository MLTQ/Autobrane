#pragma once

// Autobrane Unified Binary Telemetry Tap Protocol (v1)
//
// Versioned, read-only, self-describing binary frame contract streamed over:
//   1. AF_UNIX SOCK_SEQPACKET pub-sub socket (default: /tmp/autobrane-taps-pub.sock)
//      Multi-subscriber: any number of external tools (memory routers, viewers, loggers)
//      can connect() simultaneously without contending with Autobrane Studio.
//      New subscribers immediately receive an IMET metadata frame upon connect.
//   2. AF_UNIX SOCK_DGRAM unicast socket (default: /tmp/autobrane-taps.sock)
//      Legacy single-listener Studio socket carrying the exact same binary frames.
//
// Every message starts with a 4-byte ASCII magic and uint16_t version (little-endian).
// Unknown magics MUST be ignored by consumers for forward compatibility.
//
// Frame types:
//   "IMET" (0x54454D49) : Stream-start / model-change / on-connect metadata frame
//                         (model_id, family, num_layers, hidden_dim, vocab_size, tap_layers[],
//                          tap_labels, optional W_PK dim & tap index)
//   "ITAP" (0x50415449) : Multi-depth BF16 residual taps [num_taps, hidden_dim]
//   "IXEN" (0x4E455849) : Optional full-model BF16 residual stack [num_layers, hidden_dim]
//   "ITOK" (0x4B4F5449) : Exact token IDs [num_tokens] (int32)
//   "ILOG" (0x474F4C49) : Per-token logit uncertainty scalars
//                         (entropy H, top1_prob, top2_margin, varentropy, eff_temp, selected_prob)
//   "IXPK" (0x4B505849) : Optional projected 256D Plato's Key (W_PK) brane vector
//   "IATN" (0x4E544149) : Optional attention-band masses (only when already materialized;
//                         never forces FlashAttention off)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace autobrane {

inline constexpr uint16_t kTapProtocolVersion = 1;

inline constexpr uint32_t kTapMagic   = 0x50415449u;  // "ITAP"
inline constexpr uint32_t kXenoMagic  = 0x4E455849u;  // "IXEN"
inline constexpr uint32_t kTokMagic   = 0x4B4F5449u;  // "ITOK"
inline constexpr uint32_t kMetaMagic  = 0x54454D49u;  // "IMET"
inline constexpr uint32_t kLogitMagic = 0x474F4C49u;  // "ILOG"
inline constexpr uint32_t kWpkMagic   = 0x4B505849u;  // "IXPK"
inline constexpr uint32_t kAttnMagic  = 0x4E544149u;  // "IATN"

enum class TapPhase : uint16_t {
  Prefill = 0,
  Decode = 1,
  Idle = 2,
};

enum TapMetaFlags : uint16_t {
  kTapMetaLoaded    = 1u << 0,  // Active model is loaded (cleared on unload)
  kTapMetaHasLogits = 1u << 1,  // Active backend emits ILOG per-token logit scalars
  kTapMetaHasWpk    = 1u << 2,  // Active streamer emits IXPK W_PK projected vectors
  kTapMetaHasAttn   = 1u << 3,  // Active backend emits optional IATN attention-band masses
  kTapMetaGenStart  = 1u << 4,  // Marks the start of a new generation / replay flight
};

enum TapLogitFlags : uint32_t {
  kTapLogitValidEntropy      = 1u << 0,  // entropy_nats is finite and valid
  kTapLogitValidTop1         = 1u << 1,  // top1_prob is finite and valid
  kTapLogitValidMargin       = 1u << 2,  // top2_margin (p1 - p2) is finite and valid
  kTapLogitValidVarentropy   = 1u << 3,  // varentropy is finite and valid
  kTapLogitValidSelectedProb = 1u << 4,  // selected_prob is finite and valid
  kTapLogitInThinking        = 1u << 5,  // Token emitted during <think> / reasoning phase
  kTapLogitExactFullVocab    = 1u << 6,  // Computed over full vocabulary (vs truncated top-k)
};

enum TapWpkDtype : uint16_t {
  kTapWpkFloat32 = 0,
  kTapWpkBFloat16 = 1,
};

enum TapWpkFlags : uint16_t {
  kTapWpkUnitNorm = 1u << 0,  // Output vector is L2-normalized to unit length
};

// Fixed 40-byte header for ITAP and IXEN packets, followed by [num_taps, hidden_dim] uint16 BF16.
struct TapHeaderV1 {
  uint32_t magic;          // kTapMagic ("ITAP") or kXenoMagic ("IXEN")
  uint16_t version;        // 1
  uint16_t phase;          // TapPhase
  uint16_t num_taps;       // 1..64 (or 0 for Idle)
  uint16_t hidden_dim;     // Model hidden dim H
  uint32_t seq;            // Monotonic packet sequence number
  int32_t token_id;        // Last emitted/prefilled token ID (-1 if none)
  int32_t pos;             // Sequence position
  uint16_t spec_accepted;  // Speculative accepted draft count
  uint16_t spec_width;     // Speculative verify width
  uint32_t reserved;       // Bit-packed thermal/thinking/accept metadata (pack_tap_meta)
  uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapHeaderV1) == 40, "TapHeaderV1 must be 40 bytes");

// Fixed 24-byte header for ITOK packets, followed by `num_tokens` int32_t token IDs.
struct TapTokenHeaderV1 {
  uint32_t magic;          // kTokMagic ("ITOK")
  uint16_t version;        // 1
  uint16_t phase;          // TapPhase
  uint16_t num_tokens;     // Count of int32 token IDs
  uint16_t reserved;       // 0
  int32_t pos;             // Sequence position
  uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapTokenHeaderV1) == 24, "TapTokenHeaderV1 must be 24 bytes");

// Fixed 48-byte header for IMET packets, followed immediately by:
//   1. int32_t tap_layers[num_taps]     (4 * num_taps bytes; exact model layer indices)
//   2. char    model_id[model_id_len]   (UTF-8, not NUL-terminated)
//   3. char    family[family_len]       (UTF-8, not NUL-terminated)
//   4. char    labels[labels_len]       (UTF-8 '\0'-delimited tap labels, optional)
struct TapMetaHeaderV1 {
  uint32_t magic;          // kMetaMagic ("IMET")
  uint16_t version;        // 1
  uint16_t flags;          // TapMetaFlags bitmask
  uint32_t stream_epoch;   // Monotonically increments on model load/swap/reconfigure
  uint32_t num_layers;     // Total layers in active model (0 if unloaded)
  uint32_t hidden_dim;     // Residual hidden dimension H (0 if unloaded)
  uint32_t vocab_size;     // Vocabulary size V (0 if unknown/unloaded)
  uint16_t num_taps;       // Number of tapped layers in tap_layers[]
  uint16_t model_id_len;   // Byte length of UTF-8 model_id
  uint16_t family_len;     // Byte length of UTF-8 family
  uint16_t labels_len;     // Byte length of '\0'-delimited tap_labels
  uint32_t wpk_dim;        // Projected W_PK dimension (e.g. 256) when kTapMetaHasWpk set, else 0
  uint32_t wpk_tap_index;  // Index into tap_layers[] projected by W_PK (0xFFFFFFFF if none)
  uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapMetaHeaderV1) == 48, "TapMetaHeaderV1 must be 48 bytes");

// Fixed 56-byte self-contained packet for ILOG per-token logit uncertainty scalars.
// Unavailable float fields are encoded as quiet NaN and their corresponding valid bit is 0.
struct TapLogitHeaderV1 {
  uint32_t magic;          // kLogitMagic ("ILOG")
  uint16_t version;        // 1
  uint16_t phase;          // TapPhase (0=Prefill, 1=Decode)
  uint32_t seq;            // Matches associated ITAP seq (or 0 if unpaired)
  int32_t token_id;        // Emitted token ID (-1 if none)
  int32_t pos;             // Sequence position
  uint32_t flags;          // TapLogitFlags bitmask
  float entropy_nats;      // Pre-temperature (T=1) Shannon entropy H = -sum p log p (nats)
  float top1_prob;         // Pre-temperature (T=1) max token probability p_1 in [0, 1]
  float top2_margin;       // Pre-temperature (T=1) probability margin (p_1 - p_2) in [0, 1]
  float varentropy;        // Pre-temperature (T=1) varentropy Var(-log p) (nats^2)
  float eff_temp;          // Effective sampling temperature applied (0 = greedy)
  float selected_prob;     // Pre-temperature (T=1) probability of emitted token_id
  uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapLogitHeaderV1) == 56, "TapLogitHeaderV1 must be 56 bytes");

// Fixed 48-byte header for IXPK packets, followed by `k_dim` float32 (dtype=0) or uint16 bf16 (dtype=1).
struct TapWpkHeaderV1 {
  uint32_t magic;                // kWpkMagic ("IXPK")
  uint16_t version;              // 1
  uint16_t phase;                // TapPhase
  uint32_t seq;                  // Matches associated ITAP seq
  int32_t token_id;              // Associated token ID (-1 if none)
  int32_t pos;                   // Sequence position
  uint16_t k_dim;                // Projected dimension (typically 256)
  uint16_t dtype;                // TapWpkDtype (0=float32, 1=bf16)
  int32_t source_layer;          // Exact model layer index projected
  uint16_t source_tap_index;     // Index into tap_layers[] projected
  uint16_t flags;                // TapWpkFlags bitmask
  float brane_explained_var;     // Fraction of centered residual variance inside W_PK subspace [0, 1]
  float out_of_brane_ratio;      // sqrt(1 - brane_explained_var)
  uint64_t timestamp_us;         // steady_clock microseconds
};
static_assert(sizeof(TapWpkHeaderV1) == 48, "TapWpkHeaderV1 must be 48 bytes");

// Fixed 32-byte header for optional IATN attention-band masses, followed by
// `num_layers * num_bands` float32 band masses (e.g. sink / local / mid / far).
// Only emitted when attention weights are already materialized; never disables FlashAttention.
struct TapAttnHeaderV1 {
  uint32_t magic;          // kAttnMagic ("IATN")
  uint16_t version;        // 1
  uint16_t phase;          // TapPhase
  uint32_t seq;            // Matches associated ITAP seq
  int32_t token_id;        // Associated token ID (-1 if none)
  int32_t pos;             // Sequence position
  uint16_t num_layers;     // Number of reported layers
  uint16_t num_bands;      // Number of bands per layer
  uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapAttnHeaderV1) == 32, "TapAttnHeaderV1 must be 32 bytes");

// Packs live dynamic temperature / thinking / accept metadata into TapHeaderV1::reserved.
inline uint32_t pack_tap_meta(float eff_temp, bool in_thinking, float accept_or_boost = 0.0f) noexcept {
  const auto t_u16 = static_cast<uint32_t>(
      eff_temp <= 0.f ? 0 : (eff_temp >= 65.f ? 65000 : static_cast<int>(eff_temp * 1000.f + 0.5f)));
  const auto a_u8 = static_cast<uint32_t>(
      accept_or_boost <= 0.f ? 0
                             : (accept_or_boost >= 255.f ? 255 : static_cast<int>(accept_or_boost + 0.5f)));
  return 0x80000000u | (in_thinking ? 0x40000000u : 0u) | ((a_u8 & 0xFFu) << 16) | (t_u16 & 0xFFFFu);
}

// Per-token logit uncertainty summary passed from samplers into TapStreamer.
struct TapLogitStats {
  float entropy_nats = std::numeric_limits<float>::quiet_NaN();
  float top1_prob = std::numeric_limits<float>::quiet_NaN();
  float top2_margin = std::numeric_limits<float>::quiet_NaN();
  float varentropy = std::numeric_limits<float>::quiet_NaN();
  float eff_temp = 0.0f;
  float selected_prob = std::numeric_limits<float>::quiet_NaN();
  uint32_t flags = 0;

  [[nodiscard]] bool valid() const noexcept { return flags != 0; }
};

// Exact single-row T=1 full-vocab logit stats computation for host-side float32/float64 logits.
template <typename Real>
inline TapLogitStats compute_logit_stats_host(const Real* logits, int vocab_size,
                                              int32_t selected_token, float eff_temp,
                                              bool in_thinking) noexcept {
  TapLogitStats out{};
  out.eff_temp = eff_temp;
  if (!logits || vocab_size <= 0) return out;

  double m1 = -std::numeric_limits<double>::infinity();
  double m2 = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < vocab_size; ++i) {
    const double v = static_cast<double>(logits[i]);
    if (!std::isfinite(v)) continue;
    if (v > m1) {
      m2 = m1;
      m1 = v;
    } else if (v > m2) {
      m2 = v;
    }
  }
  if (!std::isfinite(m1)) return out;

  double s0 = 0.0;
  double s1 = 0.0;
  double s2 = 0.0;
  for (int i = 0; i < vocab_size; ++i) {
    const double v = static_cast<double>(logits[i]);
    if (!std::isfinite(v)) continue;
    const double d = v - m1;
    if (d < -40.0) continue;
    const double e = std::exp(d);
    s0 += e;
    s1 += e * d;
    s2 += e * d * d;
  }
  if (!(s0 > 0.0)) return out;

  const double inv_s0 = 1.0 / s0;
  const double mu_d = s1 * inv_s0;
  const double H = std::max(0.0, std::log(s0) - mu_d);
  const double V = std::max(0.0, s2 * inv_s0 - mu_d * mu_d);
  const double p1 = std::clamp(inv_s0, 0.0, 1.0);
  const double p2 = std::isfinite(m2) ? std::clamp(std::exp(m2 - m1) * inv_s0, 0.0, 1.0) : 0.0;

  out.entropy_nats = static_cast<float>(H);
  out.top1_prob = static_cast<float>(p1);
  out.top2_margin = static_cast<float>(std::clamp(p1 - p2, 0.0, 1.0));
  out.varentropy = static_cast<float>(V);
  out.flags = kTapLogitValidEntropy | kTapLogitValidTop1 | kTapLogitValidMargin |
              kTapLogitValidVarentropy | kTapLogitExactFullVocab |
              (in_thinking ? kTapLogitInThinking : 0u);

  if (selected_token >= 0 && selected_token < vocab_size) {
    const double vs = static_cast<double>(logits[selected_token]);
    if (std::isfinite(vs)) {
      const double ds = vs - m1;
      out.selected_prob =
          static_cast<float>((ds < -60.0) ? 0.0 : std::clamp(std::exp(ds) * inv_s0, 0.0, 1.0));
      out.flags |= kTapLogitValidSelectedProb;
    }
  }
  return out;
}

}  // namespace autobrane
