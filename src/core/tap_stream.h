#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace autobrane {

enum class TapPhase : uint16_t {
  Prefill = 0,
  Decode = 1,
  Idle = 2,
};

struct TapHeaderV1 {
  uint32_t magic;          // 0x50415449 ("ITAP")
  uint16_t version;        // 1
  uint16_t phase;          // TapPhase
  uint16_t num_taps;       // 1..64 (or 0 for Idle)
  uint16_t hidden_dim;     // Model hidden dim H
  uint32_t seq;            // Monotonic packet sequence number
  int32_t token_id;        // Last emitted/prefilled token ID (-1 if none)
  int32_t pos;             // Sequence position
  uint16_t spec_accepted;  // Speculative accepted draft count
  uint16_t spec_width;     // Speculative verify width
  uint32_t reserved;       // Bit-packed thermal/thinking/accept metadata
  uint64_t timestamp_us;   // steady_clock microseconds
};
static_assert(sizeof(TapHeaderV1) == 40, "TapHeaderV1 must be 40 bytes");

struct TapTokenHeaderV1 {
  uint32_t magic;          // 0x4B4F5449 ("ITOK")
  uint16_t version;        // 1
  uint16_t phase;          // TapPhase
  uint16_t num_tokens;     // Count of int32 token IDs
  uint16_t reserved;       // 0
  int32_t pos;             // Sequence position
  uint64_t timestamp_us;
};
static_assert(sizeof(TapTokenHeaderV1) == 24, "TapTokenHeaderV1 must be 24 bytes");

inline uint32_t pack_tap_meta(float eff_temp, bool in_thinking, float accept_or_boost = 0.0f) noexcept {
  const auto t_u16 = static_cast<uint32_t>(
      eff_temp <= 0.f ? 0 : (eff_temp >= 65.f ? 65000 : static_cast<int>(eff_temp * 1000.f + 0.5f)));
  const auto a_u8 = static_cast<uint32_t>(
      accept_or_boost <= 0.f ? 0
                             : (accept_or_boost >= 255.f ? 255 : static_cast<int>(accept_or_boost + 0.5f)));
  return 0x80000000u | (in_thinking ? 0x40000000u : 0u) | ((a_u8 & 0xFFu) << 16) | (t_u16 & 0xFFFFu);
}

class TapStreamer {
 public:
  TapStreamer(std::string socket_path, int32_t hidden_dim, int32_t num_taps = 4);
  ~TapStreamer();
  TapStreamer(const TapStreamer&) = delete;
  TapStreamer& operator=(const TapStreamer&) = delete;

  void reconfigure(int32_t hidden_dim, int32_t num_taps);
  void set_active_model(const std::string& model_id);
  [[nodiscard]] std::string active_model() const;
  [[nodiscard]] std::size_t recorded_packet_count() const;
  std::size_t replay_last_flight(const std::string& expected_model = "");
  void clear_recorded_flight();
  void set_suppressed(bool suppressed) noexcept { suppressed_ = suppressed; }
  [[nodiscard]] bool suppressed() const noexcept { return suppressed_; }
  [[nodiscard]] const std::string& socket_path() const noexcept { return path_; }

  void emit_device_bf16(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                        int32_t token_id, int32_t pos, uint16_t spec_accepted = 0,
                        uint16_t spec_width = 0, uint32_t meta_packed = 0) noexcept;
  void emit_host_f32(std::span<const float> taps_f32, TapPhase phase, int32_t token_id,
                     int32_t pos, uint16_t spec_accepted = 0, uint16_t spec_width = 0,
                     uint32_t meta_packed = 0) noexcept;
  void emit_idle(int32_t pos) noexcept;
  void emit_tokens(TapPhase phase, int32_t pos, std::span<const int32_t> tokens) noexcept;

 private:
  void record_packet(const TapHeaderV1& hdr, const void* raw_packet, std::size_t len) noexcept;
  void send_bytes(const void* buf, std::size_t len) noexcept;
  void free_buffers() noexcept;

  std::string path_;
  int32_t hidden_dim_ = 0;
  int32_t num_taps_ = 4;
  int fd_ = -1;
  bool suppressed_ = false;
  void* host_packet_ = nullptr;
  std::size_t packet_bytes_ = 0;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_event_ = nullptr;
  uint32_t seq_ = 0;

  static constexpr std::size_t kMaxRecordedPackets = 256;
  mutable std::mutex rec_mu_;
  std::string active_model_;
  int32_t last_recorded_pos_ = -1;
  uint16_t last_recorded_phase_ = 0;
  std::deque<std::vector<uint8_t>> last_flight_;
};

}  // namespace autobrane
