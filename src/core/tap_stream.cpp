#include "core/tap_stream.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace autobrane {

namespace {

uint64_t now_us() noexcept {
  using namespace std::chrono;
  return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

uint16_t f32_to_bf16(float f) noexcept {
  if (!std::isfinite(f)) return 0;
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path, int32_t hidden_dim, int32_t num_taps)
    : path_(std::move(socket_path)) {
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ >= 0) {
    int sndbuf = 4 * 1024 * 1024;
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
  }
  if (hidden_dim > 0 && num_taps > 0) {
    reconfigure(hidden_dim, num_taps);
  }
}

TapStreamer::~TapStreamer() {
  free_buffers();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void TapStreamer::free_buffers() noexcept {
  if (ready_event_) {
    cudaEventDestroy(ready_event_);
    ready_event_ = nullptr;
  }
  if (copy_stream_) {
    cudaStreamDestroy(copy_stream_);
    copy_stream_ = nullptr;
  }
  if (host_packet_) {
    cudaFreeHost(host_packet_);
    host_packet_ = nullptr;
  }
  packet_bytes_ = 0;
}

void TapStreamer::reconfigure(int32_t hidden_dim, int32_t num_taps) {
  free_buffers();
  clear_recorded_flight();
  hidden_dim_ = std::max(0, hidden_dim);
  num_taps_ = std::clamp(num_taps, 1, 64);
  if (hidden_dim_ <= 0) return;

  packet_bytes_ = sizeof(TapHeaderV1) +
                  static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(hidden_dim_) * 2ULL;
  if (cudaHostAlloc(&host_packet_, packet_bytes_, cudaHostAllocDefault) != cudaSuccess) {
    host_packet_ = nullptr;
    return;
  }
  cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking);
  cudaEventCreateWithFlags(&ready_event_, cudaEventDisableTiming);
}

void TapStreamer::set_active_model(const std::string& model_id) {
  std::lock_guard<std::mutex> lk(rec_mu_);
  if (active_model_ != model_id) {
    active_model_ = model_id;
    last_flight_.clear();
    last_recorded_pos_ = -1;
    last_recorded_phase_ = 0;
  }
}

std::string TapStreamer::active_model() const {
  std::lock_guard<std::mutex> lk(rec_mu_);
  return active_model_;
}

std::size_t TapStreamer::recorded_packet_count() const {
  std::lock_guard<std::mutex> lk(rec_mu_);
  return last_flight_.size();
}

void TapStreamer::clear_recorded_flight() {
  std::lock_guard<std::mutex> lk(rec_mu_);
  last_flight_.clear();
  last_recorded_pos_ = -1;
  last_recorded_phase_ = 0;
}

void TapStreamer::record_packet(const TapHeaderV1& hdr, const void* raw_packet,
                                std::size_t len) noexcept {
  if (!raw_packet || len <= sizeof(TapHeaderV1) || hdr.phase == static_cast<uint16_t>(TapPhase::Idle)) {
    return;
  }
  try {
    std::lock_guard<std::mutex> lk(rec_mu_);
    const bool new_gen =
        !last_flight_.empty() &&
        (hdr.pos <= last_recorded_pos_ ||
         (hdr.phase == static_cast<uint16_t>(TapPhase::Prefill) &&
          last_recorded_phase_ == static_cast<uint16_t>(TapPhase::Decode)));
    if (new_gen) {
      last_flight_.clear();
    }
    last_recorded_pos_ = hdr.pos;
    last_recorded_phase_ = hdr.phase;
    const auto* bytes = static_cast<const uint8_t*>(raw_packet);
    last_flight_.emplace_back(bytes, bytes + len);
    while (last_flight_.size() > kMaxRecordedPackets) {
      last_flight_.pop_front();
    }
  } catch (...) {
  }
}

std::size_t TapStreamer::replay_last_flight(const std::string& expected_model) {
  std::vector<std::vector<uint8_t>> snap;
  {
    std::lock_guard<std::mutex> lk(rec_mu_);
    if (!expected_model.empty() && !active_model_.empty() && active_model_ != expected_model) {
      return 0;
    }
    snap.assign(last_flight_.begin(), last_flight_.end());
  }
  if (snap.empty()) return 0;
  std::size_t sent = 0;
  for (const auto& pkt : snap) {
    send_bytes(pkt.data(), pkt.size());
    ++sent;
    if ((sent % 16) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
  }
  return sent;
}

void TapStreamer::send_bytes(const void* buf, std::size_t len) noexcept {
  if (fd_ < 0 || path_.empty() || suppressed_) return;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path_.size() >= sizeof(addr.sun_path)) return;
  std::memcpy(addr.sun_path, path_.data(), path_.size() + 1);
  (void)::sendto(fd_, buf, len, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
}

void TapStreamer::emit_device_bf16(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                                   int32_t token_id, int32_t pos, uint16_t spec_accepted,
                                   uint16_t spec_width, uint32_t meta_packed) noexcept {
  if (suppressed_ || !taps_dev || !host_packet_ || !copy_stream_ || !ready_event_) return;

  const std::size_t payload_bytes = packet_bytes_ - sizeof(TapHeaderV1);
  if (cudaEventRecord(ready_event_, producer_stream) != cudaSuccess) return;
  if (cudaStreamWaitEvent(copy_stream_, ready_event_, 0) != cudaSuccess) return;
  if (cudaMemcpyAsync(static_cast<uint8_t*>(host_packet_) + sizeof(TapHeaderV1), taps_dev,
                      payload_bytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) {
    return;
  }
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  TapHeaderV1 hdr{};
  hdr.magic = 0x50415449u;
  hdr.version = 1;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = ++seq_;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = meta_packed;
  hdr.timestamp_us = now_us();
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  record_packet(hdr, host_packet_, packet_bytes_);
  send_bytes(host_packet_, packet_bytes_);
}

void TapStreamer::emit_host_f32(std::span<const float> taps_f32, TapPhase phase, int32_t token_id,
                                int32_t pos, uint16_t spec_accepted, uint16_t spec_width,
                                uint32_t meta_packed) noexcept {
  if (suppressed_ || hidden_dim_ <= 0 || num_taps_ <= 0) return;
  const std::size_t expected = static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(hidden_dim_);
  if (taps_f32.size() < expected) return;

  std::vector<uint8_t> pkt(sizeof(TapHeaderV1) + expected * 2);
  TapHeaderV1 hdr{};
  hdr.magic = 0x50415449u;
  hdr.version = 1;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = ++seq_;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = meta_packed;
  hdr.timestamp_us = now_us();
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));

  auto* dst = reinterpret_cast<uint16_t*>(pkt.data() + sizeof(hdr));
  for (std::size_t i = 0; i < expected; ++i) {
    dst[i] = f32_to_bf16(taps_f32[i]);
  }
  record_packet(hdr, pkt.data(), pkt.size());
  send_bytes(pkt.data(), pkt.size());
}

void TapStreamer::emit_idle(int32_t pos) noexcept {
  if (suppressed_) return;
  TapHeaderV1 hdr{};
  hdr.magic = 0x50415449u;
  hdr.version = 1;
  hdr.phase = static_cast<uint16_t>(TapPhase::Idle);
  hdr.num_taps = 0;
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = ++seq_;
  hdr.token_id = -1;
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  send_bytes(&hdr, sizeof(hdr));
}

void TapStreamer::emit_tokens(TapPhase phase, int32_t pos, std::span<const int32_t> tokens) noexcept {
  if (suppressed_ || tokens.empty()) return;
  const auto n = static_cast<uint16_t>(std::min<std::size_t>(tokens.size(), 4096));
  std::vector<uint8_t> pkt(sizeof(TapTokenHeaderV1) + static_cast<std::size_t>(n) * sizeof(int32_t));
  TapTokenHeaderV1 hdr{};
  hdr.magic = 0x4B4F5449u;
  hdr.version = 1;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_tokens = n;
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  std::memcpy(pkt.data() + sizeof(hdr), tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
  send_bytes(pkt.data(), pkt.size());
}

}  // namespace autobrane
