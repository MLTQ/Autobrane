#pragma once

// Squidling/Qwunner/LeChatonFat-compatible AF_UNIX SOCK_DGRAM telemetry streamer ("ITAP" + "ITOK")
// for Mask (Meta Muse Glimmer 1.5 30B).
// Streams 4-stage depth residual taps [4, H=6656] BF16 (Layers 12, 25, 38, 51) + exact token IDs
// to the native Qt Quick desktop app (Oscilloscope, Space Map, and Xenobrane Activation Flight)
// with zero overhead when no socket is configured.

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string>

namespace mask {

enum class TapPhase : std::uint16_t {
  Prefill = 0,
  Decode = 1,
  Idle = 2,
};

struct TapHeaderV1 {
  std::uint32_t magic;          // 0x50415449 ("ITAP")
  std::uint16_t version;        // 1
  std::uint16_t phase;          // TapPhase
  std::uint16_t num_taps;       // 4 (or 0 for Idle)
  std::uint16_t hidden_dim;     // H (6656 for Muse Glimmer 1.5)
  std::uint32_t seq;            // monotonic counter
  std::int32_t token_id;        // last emitted/prefilled token id (-1 if none)
  std::int32_t pos;             // sequence position
  std::uint16_t spec_accepted;  // DFlash2 accepted drafts
  std::uint16_t spec_width;     // DFlash2 verify width
  std::uint32_t reserved;       // bit 31=valid, bit 30=in_thinking, bits 23..16=accept_pct, bits 15..0=eff_temp*1000
  std::uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapHeaderV1) == 40, "TapHeaderV1 must be 40 bytes");

struct TapTokenHeaderV1 {
  std::uint32_t magic;       // 0x4B4F5449 ("ITOK")
  std::uint16_t version;     // 1
  std::uint16_t phase;       // TapPhase
  std::uint16_t num_tokens;  // count of int32 token IDs
  std::uint16_t reserved;    // 0
  std::int32_t pos;          // sequence position
  std::uint64_t timestamp_us;
};
static_assert(sizeof(TapTokenHeaderV1) == 24, "TapTokenHeaderV1 must be 24 bytes");

inline std::uint32_t pack_tap_meta(float eff_temp, bool in_thinking, float accept_pct = 0.0f) noexcept {
  const auto t_u16 = static_cast<std::uint32_t>(
      eff_temp <= 0.f ? 0 : (eff_temp >= 65.f ? 65000 : static_cast<int>(eff_temp * 1000.f + 0.5f)));
  const auto a_u8 = static_cast<std::uint32_t>(
      accept_pct <= 0.f ? 0 : (accept_pct >= 100.f ? 100 : static_cast<int>(accept_pct + 0.5f)));
  return 0x80000000u | (in_thinking ? 0x40000000u : 0u) | ((a_u8 & 0xFFu) << 16) | (t_u16 & 0xFFFFu);
}

class TapStreamer {
 public:
  TapStreamer(std::string socket_path, std::int32_t hidden_dim, std::int32_t num_taps = 4);
  ~TapStreamer();
  TapStreamer(const TapStreamer&) = delete;
  TapStreamer& operator=(const TapStreamer&) = delete;

  const std::string& socket_path() const noexcept { return path_; }
  bool has_listener() const noexcept;

  void emit_device(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                   std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted = 0,
                   std::uint16_t spec_width = 0, std::uint32_t meta_packed = 0) noexcept;
  void emit_idle(std::int32_t pos) noexcept;
  void emit_tokens(TapPhase phase, std::int32_t pos,
                   std::span<const std::int32_t> tokens) noexcept;

 private:
  void send_bytes(const void* buf, std::size_t len) noexcept;

  std::string path_;
  std::int32_t hidden_dim_ = 0;
  std::int32_t num_taps_ = 4;
  int fd_ = -1;
  void* host_packet_ = nullptr;
  std::size_t packet_bytes_ = 0;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_event_ = nullptr;
  std::uint32_t seq_ = 0;
};

}  // namespace mask
