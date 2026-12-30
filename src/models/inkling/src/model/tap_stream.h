// Opt-in, non-blocking Unix datagram streamer for Inkling-2-Mini's 4-depth residual taps (bf16 [4, H]).
// Designed so `ingine-serve --tap-socket /tmp/inkling-taps.sock` streams live internal activations to an
// external Display Organ without touching CUDA graphs, blocking generation, or adding overhead when disabled.
#pragma once

#include "ingine/generator.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string>

namespace ingine::model {

enum class TapPhase : std::uint16_t {
  Prefill = 0,
  Decode = 1,
  Idle = 2,
};

// Fixed 40-byte little-endian header, followed by `num_taps * hidden_dim` raw IEEE/CUDA bfloat16 values
// (0 bytes when phase == TapPhase::Idle).
struct TapHeaderV1 {
  std::uint32_t magic;         // 0x50415449 ("ITAP")
  std::uint16_t version;       // 1
  std::uint16_t phase;         // TapPhase
  std::uint16_t num_taps;      // 4 (or 0 for Idle)
  std::uint16_t hidden_dim;    // 2304 (or 0 for Idle)
  std::uint32_t seq;           // monotonic packet counter
  std::int32_t token_id;       // last emitted/prefilled token id (-1 if none)
  std::int32_t pos;            // sequence position
  std::uint16_t spec_accepted; // accepted drafts in round (0 for prefill/plain)
  std::uint16_t spec_width;    // verify width (0 for prefill/plain)
  std::uint32_t reserved;      // 0
  std::uint64_t timestamp_us;  // steady_clock microseconds
};
static_assert(sizeof(TapHeaderV1) == 40, "TapHeaderV1 must be 40 bytes");

// Fixed 24-byte little-endian header for token-ID stream packets ("ITOK"), followed by `num_tokens` int32_t IDs.
// Sent alongside ITAP packets on the same AF_UNIX SOCK_DGRAM socket with zero GPU synchronization.
struct TapTokenHeaderV1 {
  std::uint32_t magic;       // 0x4B4F5449 ("ITOK")
  std::uint16_t version;     // 1
  std::uint16_t phase;       // TapPhase (Prefill tail or Decode tokens)
  std::uint16_t num_tokens;  // count of int32_t token IDs following header
  std::uint16_t reserved;    // 0
  std::int32_t pos;          // sequence position
  std::uint64_t timestamp_us;
};
static_assert(sizeof(TapTokenHeaderV1) == 24, "TapTokenHeaderV1 must be 24 bytes");

class TapStreamer {
 public:
  explicit TapStreamer(std::string socket_path, bool all_visits = false);
  explicit TapStreamer(ExternalTapSink ext_sink, bool all_visits = false);
  ~TapStreamer();
  TapStreamer(const TapStreamer&) = delete;
  TapStreamer& operator=(const TapStreamer&) = delete;

  bool all_visits() const noexcept { return all_visits_; }
  bool wants_logits() const noexcept { return has_ext_sink_ && static_cast<bool>(ext_sink_.emit_logits); }

  // Copies row `row` of `taps_dev` (bf16 [rows, NUM_TAPS, HIDDEN]) — and when `all_visits_` is enabled and
  // `extra_taps_dev` is non-null, also row `row` of `extra_taps_dev` (bf16 [rows, NUM_EXTRA_TAPS, HIDDEN]) —
  // into pinned host memory and fires a non-blocking AF_UNIX SOCK_DGRAM packet (`num_taps = 4` or `8`).
  // Silently drops packets when no listener is bound or the socket buffer is full.
  void emit_device(const void* taps_dev, int row, cudaStream_t producer_stream, TapPhase phase,
                   std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted = 0,
                   std::uint16_t spec_width = 0, const void* extra_taps_dev = nullptr) noexcept;

  // Computes exact full-vocab T=1 logit uncertainty scalars on GPU and emits an ILOG frame via ext_sink_.
  void emit_logits_device(const float* logits_dev, int vocab, cudaStream_t producer_stream,
                          TapPhase phase, std::int32_t token_id, std::int32_t pos,
                          float eff_temp, bool in_thinking) noexcept;

  // Sends a 40-byte Idle header (no payload) when a generation finishes.
  void emit_idle(std::int32_t pos) noexcept;

  // Sends a lightweight ITOK packet containing exact token IDs (prompt tail on prefill, or emitted decode tokens).
  void emit_tokens(TapPhase phase, std::int32_t pos, std::span<const std::int32_t> tokens) noexcept;

 private:
  void send_bytes(const void* buf, std::size_t len) noexcept;

  std::string path_;
  bool all_visits_ = false;
  bool has_ext_sink_ = false;
  ExternalTapSink ext_sink_{};
  int fd_ = -1;
  void* host_packet_ = nullptr;   // pinned host buffer: TapHeaderV1 + [NUM_STREAM_TAPS, HIDDEN] bf16
  void* host_stage_ = nullptr;    // pinned staging buffer: [NUM_TAPS + NUM_EXTRA_TAPS, HIDDEN] bf16
  float* dev_stats5_ = nullptr;   // 20-byte device buffer for GPU logit stats reduction
  float* host_stats5_ = nullptr;  // 20-byte pinned host buffer for GPU logit stats readout
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_event_ = nullptr;
  std::uint32_t seq_ = 0;
};

}  // namespace ingine::model
