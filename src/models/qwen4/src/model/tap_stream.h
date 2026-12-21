#pragma once

// Squidling-compatible AF_UNIX SOCK_DGRAM telemetry streamer ("ITAP" + "ITOK") for Qwunner.
// Streams dynamic 4-stage depth residual taps [4, H] BF16 + exact token IDs with zero CUDA-graph
// disruption and zero overhead when disabled.

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string>

namespace qwunner::model {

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
  std::uint16_t hidden_dim;     // H (dynamic: 2048 for 35B, etc.)
  std::uint32_t seq;            // monotonic counter
  std::int32_t token_id;        // last emitted/prefilled token id (-1 if none)
  std::int32_t pos;             // sequence position
  std::uint16_t spec_accepted;  // MTP accepted drafts
  std::uint16_t spec_width;     // MTP verify width
  std::uint32_t reserved;       // 0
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

// Packs exact live GPU dynamic temperature telemetry into TapHeaderV1::reserved (0 => unset).
// Bit 31: valid(1), Bit 30: in_thinking, Bits 23..16: rep_boost*100, Bits 15..0: eff_temp*1000.
inline std::uint32_t pack_tap_thermal(float eff_temp, bool in_thinking, float rep_boost) noexcept {
  const auto t_u16 = static_cast<std::uint32_t>(
      eff_temp <= 0.f ? 0 : (eff_temp >= 65.f ? 65000 : static_cast<int>(eff_temp * 1000.f + 0.5f)));
  const auto b_u8 = static_cast<std::uint32_t>(
      rep_boost <= 0.f ? 0 : (rep_boost >= 2.55f ? 255 : static_cast<int>(rep_boost * 100.f + 0.5f)));
  return 0x80000000u | (in_thinking ? 0x40000000u : 0u) | ((b_u8 & 0xFFu) << 16) | (t_u16 & 0xFFFFu);
}

class TapStreamer {
 public:
  TapStreamer(std::string socket_path, std::int32_t hidden_dim, std::int32_t num_taps = 4,
              std::int32_t xeno_layers = 0);
  ~TapStreamer();
  TapStreamer(const TapStreamer&) = delete;
  TapStreamer& operator=(const TapStreamer&) = delete;

  void set_suppressed(bool suppressed) noexcept { suppressed_ = suppressed; }
  [[nodiscard]] bool suppressed() const noexcept { return suppressed_; }

  void emit_device(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                   std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted = 0,
                   std::uint16_t spec_width = 0, std::uint32_t thermal_packed = 0,
                   const void* xeno_dev = nullptr) noexcept;
  void emit_idle(std::int32_t pos) noexcept;
  void emit_tokens(TapPhase phase, std::int32_t pos,
                   std::span<const std::int32_t> tokens) noexcept;

 private:
  void send_bytes(const void* buf, std::size_t len) noexcept;

  std::string path_;
  std::int32_t hidden_dim_ = 0;
  std::int32_t num_taps_ = 4;
  std::int32_t xeno_layers_ = 0;
  int fd_ = -1;
  bool suppressed_ = false;
  void* host_packet_ = nullptr;
  std::size_t packet_bytes_ = 0;
  void* xeno_host_packet_ = nullptr;
  std::size_t xeno_packet_bytes_ = 0;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_event_ = nullptr;
  std::uint32_t seq_ = 0;
};

}  // namespace qwunner::model
