#include "model/tap_stream.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <vector>

namespace qwunner::model {
namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;   // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;   // "ITOK"
constexpr std::uint32_t kXenoMagic = 0x4E455849u;  // "IXEN" (full-model cortical stack)

std::uint64_t now_us() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path, std::int32_t hidden_dim, std::int32_t num_taps,
                         std::int32_t xeno_layers)
    : path_(std::move(socket_path)),
      hidden_dim_(hidden_dim),
      num_taps_(num_taps),
      xeno_layers_(xeno_layers) {
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ >= 0) {
    int sndbuf = 1 << 20;
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
  }
  packet_bytes_ =
      sizeof(TapHeaderV1) + static_cast<std::size_t>(num_taps_) * hidden_dim_ * sizeof(std::uint16_t);
  if (cudaHostAlloc(&host_packet_, packet_bytes_, cudaHostAllocDefault) != cudaSuccess) {
    host_packet_ = nullptr;
  }
  if (xeno_layers_ > 0) {
    xeno_packet_bytes_ = sizeof(TapHeaderV1) +
                         static_cast<std::size_t>(xeno_layers_) * hidden_dim_ * sizeof(std::uint16_t);
    if (cudaHostAlloc(&xeno_host_packet_, xeno_packet_bytes_, cudaHostAllocDefault) != cudaSuccess) {
      xeno_host_packet_ = nullptr;
    }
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
  if (xeno_host_packet_) cudaFreeHost(xeno_host_packet_);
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

void TapStreamer::emit_device(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                              std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                              std::uint16_t spec_width, std::uint32_t thermal_packed,
                              const void* xeno_dev) noexcept {
  if (suppressed_ || fd_ < 0 || !host_packet_ || !copy_stream_ || !ready_event_ || !taps_dev) return;
  const std::size_t payload_bytes =
      static_cast<std::size_t>(num_taps_) * hidden_dim_ * sizeof(std::uint16_t);
  const bool send_xeno = (xeno_dev != nullptr && xeno_host_packet_ != nullptr && xeno_layers_ > 0);
  const std::size_t xeno_payload_bytes =
      send_xeno ? (static_cast<std::size_t>(xeno_layers_) * hidden_dim_ * sizeof(std::uint16_t)) : 0;

  if (producer_stream) {
    cudaEventRecord(ready_event_, producer_stream);
    cudaStreamWaitEvent(copy_stream_, ready_event_, 0);
  }
  auto* dst = static_cast<std::uint8_t*>(host_packet_) + sizeof(TapHeaderV1);
  if (cudaMemcpyAsync(dst, taps_dev, payload_bytes, cudaMemcpyDeviceToHost, copy_stream_) !=
      cudaSuccess) {
    return;
  }
  if (send_xeno) {
    auto* xdst = static_cast<std::uint8_t*>(xeno_host_packet_) + sizeof(TapHeaderV1);
    (void)cudaMemcpyAsync(xdst, xeno_dev, xeno_payload_bytes, cudaMemcpyDeviceToHost, copy_stream_);
  }
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  const std::uint64_t ts = now_us();
  const std::uint32_t seq_val = ++seq_;
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_taps = static_cast<std::uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<std::uint16_t>(hidden_dim_);
  hdr.seq = seq_val;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = thermal_packed;
  hdr.timestamp_us = ts;
  if (send_xeno) {
    TapHeaderV1 xhdr = hdr;
    xhdr.magic = kXenoMagic;
    xhdr.num_taps = static_cast<std::uint16_t>(xeno_layers_);
    std::memcpy(xeno_host_packet_, &xhdr, sizeof(xhdr));
    send_bytes(xeno_host_packet_, sizeof(xhdr) + xeno_payload_bytes);
  }
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  send_bytes(host_packet_, sizeof(hdr) + payload_bytes);
}

void TapStreamer::emit_idle(std::int32_t pos) noexcept {
  if (suppressed_ || fd_ < 0) return;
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
  if (suppressed_ || fd_ < 0 || tokens.empty()) return;
  const std::size_t n = std::min<std::size_t>(tokens.size(), 512);
  std::vector<std::uint8_t> pkt(sizeof(TapTokenHeaderV1) + n * sizeof(std::int32_t));
  TapTokenHeaderV1 hdr{};
  hdr.magic = kTokMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_tokens = static_cast<std::uint16_t>(n);
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  std::memcpy(pkt.data() + sizeof(hdr), tokens.data(), n * sizeof(std::int32_t));
  send_bytes(pkt.data(), pkt.size());
}

}  // namespace qwunner::model
