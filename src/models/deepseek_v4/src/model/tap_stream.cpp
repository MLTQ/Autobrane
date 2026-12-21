#include "model/tap_stream.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace whalord {
namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;  // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;  // "ITOK"

std::uint64_t now_us() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path, std::int32_t hidden_dim, std::int32_t num_taps)
    : path_(std::move(socket_path)), hidden_dim_(hidden_dim), num_taps_(num_taps) {
  if (path_.empty()) return;
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ >= 0) {
    int sndbuf = 2 << 20;
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
  }
  packet_bytes_ =
      sizeof(TapHeaderV1) + static_cast<std::size_t>(num_taps_) * hidden_dim_ * sizeof(std::uint16_t);
  if (cudaHostAlloc(&host_packet_, packet_bytes_, cudaHostAllocDefault) != cudaSuccess) {
    host_packet_ = nullptr;
  }
  if (cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
    copy_stream_ = nullptr;
  }
  if (cudaEventCreateWithFlags(&ready_event_, cudaEventDisableTiming) != cudaSuccess) {
    ready_event_ = nullptr;
  }
}

TapStreamer::~TapStreamer() {
  if (copy_stream_) {
    cudaStreamSynchronize(copy_stream_);
    cudaStreamDestroy(copy_stream_);
  }
  if (ready_event_) cudaEventDestroy(ready_event_);
  if (host_packet_) cudaFreeHost(host_packet_);
  if (fd_ >= 0) ::close(fd_);
}

void TapStreamer::send_bytes(const void* buf, std::size_t len) noexcept {
  if (fd_ < 0 || path_.empty() || path_.size() >= sizeof(sockaddr_un::sun_path)) return;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path_.data(), path_.size() + 1);
  (void)::sendto(fd_, buf, len, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&addr),
                 sizeof(addr));
}

void TapStreamer::emit_device(const void* taps_dev_bf16, cudaStream_t producer_stream, TapPhase phase,
                              std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                              std::uint16_t spec_width, std::uint32_t thermal_packed) noexcept {
  if (fd_ < 0 || !host_packet_ || !copy_stream_ || !ready_event_ || !taps_dev_bf16) return;
  const std::size_t payload_bytes =
      static_cast<std::size_t>(num_taps_) * hidden_dim_ * sizeof(std::uint16_t);
  if (producer_stream) {
    cudaEventRecord(ready_event_, producer_stream);
    cudaStreamWaitEvent(copy_stream_, ready_event_, 0);
  }
  auto* dst = static_cast<std::uint8_t*>(host_packet_) + sizeof(TapHeaderV1);
  if (cudaMemcpyAsync(dst, taps_dev_bf16, payload_bytes, cudaMemcpyDeviceToHost, copy_stream_) !=
      cudaSuccess) {
    return;
  }
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_taps = static_cast<std::uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<std::uint16_t>(hidden_dim_);
  hdr.seq = ++seq_;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = thermal_packed;
  hdr.timestamp_us = now_us();
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  send_bytes(host_packet_, sizeof(hdr) + payload_bytes);
}

void TapStreamer::emit_host_bf16(const std::uint16_t* taps_bf16, TapPhase phase,
                                 std::int32_t token_id, std::int32_t pos,
                                 std::uint16_t spec_accepted, std::uint16_t spec_width,
                                 std::uint32_t thermal_packed) noexcept {
  if (fd_ < 0 || !host_packet_ || !taps_bf16) return;
  const std::size_t payload_bytes =
      static_cast<std::size_t>(num_taps_) * hidden_dim_ * sizeof(std::uint16_t);
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_taps = static_cast<std::uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<std::uint16_t>(hidden_dim_);
  hdr.seq = ++seq_;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = thermal_packed;
  hdr.timestamp_us = now_us();
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  std::memcpy(static_cast<std::uint8_t*>(host_packet_) + sizeof(hdr), taps_bf16, payload_bytes);
  send_bytes(host_packet_, sizeof(hdr) + payload_bytes);
}

void TapStreamer::emit_idle(std::int32_t pos) noexcept {
  if (fd_ < 0) return;
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(TapPhase::Idle);
  hdr.num_taps = 0;
  hdr.hidden_dim = 0;
  hdr.seq = ++seq_;
  hdr.token_id = -1;
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  send_bytes(&hdr, sizeof(hdr));
}

void TapStreamer::emit_tokens(TapPhase phase, std::int32_t pos,
                              std::span<const std::int32_t> tokens) noexcept {
  if (fd_ < 0 || tokens.empty()) return;
  const std::size_t max_tok = (phase == TapPhase::Prefill) ? 128ULL : 512ULL;
  const std::size_t n = std::min<std::size_t>(tokens.size(), max_tok);
  const std::size_t start_off = (phase == TapPhase::Prefill) ? (tokens.size() - n) : 0ULL;
  std::vector<std::uint8_t> pkt(sizeof(TapTokenHeaderV1) + n * sizeof(std::int32_t));
  TapTokenHeaderV1 hdr{};
  hdr.magic = kTokMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_tokens = static_cast<std::uint16_t>(n);
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  std::memcpy(pkt.data() + sizeof(hdr), tokens.data() + start_off, n * sizeof(std::int32_t));
  send_bytes(pkt.data(), pkt.size());
}

}  // namespace whalord
