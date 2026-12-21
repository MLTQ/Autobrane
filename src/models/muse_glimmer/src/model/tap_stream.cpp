#include "model/tap_stream.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <vector>

namespace mask {
namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;  // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;  // "ITOK"

std::uint64_t steady_us() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path, std::int32_t hidden_dim, std::int32_t num_taps)
    : path_(std::move(socket_path)), hidden_dim_(hidden_dim), num_taps_(num_taps) {
  if (path_.empty() || hidden_dim_ <= 0 || num_taps_ <= 0) return;
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ < 0) return;

  int sndbuf = 2 * 1024 * 1024;
  (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

  packet_bytes_ = sizeof(TapHeaderV1) +
                  static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(hidden_dim_) * 2ULL;
  if (cudaHostAlloc(&host_packet_, packet_bytes_, cudaHostAllocDefault) != cudaSuccess) {
    host_packet_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    return;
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

bool TapStreamer::has_listener() const noexcept {
  return fd_ >= 0 && !path_.empty() && ::access(path_.c_str(), F_OK) == 0;
}

void TapStreamer::send_bytes(const void* buf, std::size_t len) noexcept {
  if (fd_ < 0 || path_.empty() || path_.size() >= sizeof(sockaddr_un::sun_path)) return;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path_.data(), path_.size() + 1);
  (void)::sendto(fd_, buf, len, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&addr),
                 static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path_.size() + 1));
}

void TapStreamer::emit_device(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                              std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                              std::uint16_t spec_width, std::uint32_t meta_packed) noexcept {
  if (!has_listener() || !host_packet_ || !taps_dev) return;
  const std::size_t payload_bytes =
      static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(hidden_dim_) * 2ULL;

  cudaStream_t st = copy_stream_ ? copy_stream_ : producer_stream;
  if (copy_stream_ && ready_event_ && producer_stream != copy_stream_) {
    if (cudaEventRecord(ready_event_, producer_stream) == cudaSuccess) {
      (void)cudaStreamWaitEvent(copy_stream_, ready_event_, 0);
    }
  }
  if (cudaMemcpyAsync(static_cast<std::uint8_t*>(host_packet_) + sizeof(TapHeaderV1), taps_dev,
                      payload_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
    return;
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return;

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
  hdr.reserved = meta_packed;
  hdr.timestamp_us = steady_us();
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  send_bytes(host_packet_, packet_bytes_);
}

void TapStreamer::emit_idle(std::int32_t pos) noexcept {
  if (!has_listener()) return;
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(TapPhase::Idle);
  hdr.num_taps = 0;
  hdr.hidden_dim = static_cast<std::uint16_t>(hidden_dim_);
  hdr.seq = ++seq_;
  hdr.token_id = -1;
  hdr.pos = pos;
  hdr.timestamp_us = steady_us();
  send_bytes(&hdr, sizeof(hdr));
}

void TapStreamer::emit_tokens(TapPhase phase, std::int32_t pos,
                              std::span<const std::int32_t> tokens) noexcept {
  if (!has_listener() || tokens.empty()) return;
  constexpr std::size_t kMaxChunk = 4096;
  std::vector<std::uint8_t> pkt(sizeof(TapTokenHeaderV1) + std::min(tokens.size(), kMaxChunk) * 4);
  for (std::size_t off = 0; off < tokens.size(); off += kMaxChunk) {
    const std::size_t cnt = std::min(kMaxChunk, tokens.size() - off);
    TapTokenHeaderV1 hdr{};
    hdr.magic = kTokMagic;
    hdr.version = 1;
    hdr.phase = static_cast<std::uint16_t>(phase);
    hdr.num_tokens = static_cast<std::uint16_t>(cnt);
    hdr.pos = pos + static_cast<std::int32_t>(off);
    hdr.timestamp_us = steady_us();
    std::memcpy(pkt.data(), &hdr, sizeof(hdr));
    std::memcpy(pkt.data() + sizeof(hdr), tokens.data() + off, cnt * sizeof(std::int32_t));
    send_bytes(pkt.data(), sizeof(hdr) + cnt * sizeof(std::int32_t));
  }
}

}  // namespace mask
