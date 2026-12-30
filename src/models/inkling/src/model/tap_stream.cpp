#include "model/tap_stream.h"

#include "core/device.h"
#include "kernels/head/head.h"
#include "model/model_data.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ingine::model {
namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;  // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;  // "ITOK"
constexpr std::size_t kRowBytes = std::size_t(HIDDEN) * 2;
constexpr std::size_t kPayload4Bytes = std::size_t(NUM_TAPS) * kRowBytes;
constexpr std::size_t kExtraBytes = std::size_t(NUM_EXTRA_TAPS) * kRowBytes;
constexpr std::size_t kPayload8Bytes = std::size_t(NUM_STREAM_TAPS) * kRowBytes;
constexpr std::size_t kPacket4Bytes = sizeof(TapHeaderV1) + kPayload4Bytes;
constexpr std::size_t kPacket8Bytes = sizeof(TapHeaderV1) + kPayload8Bytes;

std::uint64_t now_us() noexcept {
  const auto dt = std::chrono::steady_clock::now().time_since_epoch();
  return std::uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(dt).count());
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path, bool all_visits)
    : path_(std::move(socket_path)), all_visits_(all_visits) {
  if (path_.empty()) throw std::invalid_argument("TapStreamer: empty socket path");
  if (path_.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::invalid_argument("TapStreamer: socket path exceeds sun_path limit");
  }
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ < 0) throw std::runtime_error("TapStreamer: socket() failed");
  const int sndbuf = 1 << 20;  // 1 MiB so rapid decode bursts never block
  (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

  CUDA_CHECK(cudaHostAlloc(&host_packet_, kPacket8Bytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&host_stage_, kPayload4Bytes + kExtraBytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ready_event_, cudaEventDisableTiming));
}

TapStreamer::TapStreamer(ExternalTapSink ext_sink, bool all_visits)
    : all_visits_(all_visits), has_ext_sink_(true), ext_sink_(std::move(ext_sink)) {
  CUDA_CHECK(cudaHostAlloc(&host_packet_, kPacket8Bytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&host_stage_, kPayload4Bytes + kExtraBytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaMalloc(&dev_stats5_, 5 * sizeof(float)));
  CUDA_CHECK(cudaHostAlloc(&host_stats5_, 5 * sizeof(float), cudaHostAllocDefault));
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ready_event_, cudaEventDisableTiming));
}

TapStreamer::~TapStreamer() {
  if (copy_stream_) {
    (void)cudaStreamSynchronize(copy_stream_);
    (void)cudaStreamDestroy(copy_stream_);
  }
  if (ready_event_) (void)cudaEventDestroy(ready_event_);
  if (host_stats5_) (void)cudaFreeHost(host_stats5_);
  if (dev_stats5_) (void)cudaFree(dev_stats5_);
  if (host_stage_) (void)cudaFreeHost(host_stage_);
  if (host_packet_) (void)cudaFreeHost(host_packet_);
  if (fd_ >= 0) ::close(fd_);
}

void TapStreamer::emit_device(const void* taps_dev, int row, cudaStream_t producer_stream, TapPhase phase,
                              std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                              std::uint16_t spec_width, const void* extra_taps_dev) noexcept {
  if (!taps_dev || row < 0 || !host_packet_) return;
  const bool emit8 = all_visits_ && extra_taps_dev != nullptr && host_stage_ != nullptr;

  if (producer_stream) {
    if (cudaEventRecord(ready_event_, producer_stream) != cudaSuccess) return;
    if (cudaStreamWaitEvent(copy_stream_, ready_event_, 0) != cudaSuccess) return;
  }

  const auto* src4 = static_cast<const std::uint8_t*>(taps_dev) + std::size_t(row) * kPayload4Bytes;
  auto* pkt_payload = static_cast<std::uint8_t*>(host_packet_) + sizeof(TapHeaderV1);

  if (emit8) {
    const auto* src_ex = static_cast<const std::uint8_t*>(extra_taps_dev) + std::size_t(row) * kExtraBytes;
    auto* stg4 = static_cast<std::uint8_t*>(host_stage_);
    auto* stg_ex = stg4 + kPayload4Bytes;
    if (cudaMemcpyAsync(stg4, src4, kPayload4Bytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) return;
    if (cudaMemcpyAsync(stg_ex, src_ex, kExtraBytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) return;
    if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

    // Interleave into exact chronological loop-visit order:
    //   [0]=V5_L5 (t0), [1]=V11_L11p0 (e0), [2]=V17_L17p0 (e1), [3]=V23_L11p1 (t1),
    //   [4]=V29_L17p1 (e2), [5]=V35_L11p2 (e3), [6]=V41_L17p2 (t2), [7]=D3_final (t3)
    std::memcpy(pkt_payload + 0 * kRowBytes, stg4 + 0 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 1 * kRowBytes, stg_ex + 0 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 2 * kRowBytes, stg_ex + 1 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 3 * kRowBytes, stg4 + 1 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 4 * kRowBytes, stg_ex + 2 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 5 * kRowBytes, stg_ex + 3 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 6 * kRowBytes, stg4 + 2 * kRowBytes, kRowBytes);
    std::memcpy(pkt_payload + 7 * kRowBytes, stg4 + 3 * kRowBytes, kRowBytes);
  } else {
    if (cudaMemcpyAsync(pkt_payload, src4, kPayload4Bytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) return;
    if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;
  }

  const std::int32_t nt = emit8 ? NUM_STREAM_TAPS : NUM_TAPS;
  if (has_ext_sink_) {
    if (ext_sink_.emit_host_bf16) {
      const auto* bf16_ptr = reinterpret_cast<const std::uint16_t*>(pkt_payload);
      ext_sink_.emit_host_bf16(std::span<const std::uint16_t>(bf16_ptr, std::size_t(nt) * HIDDEN),
                               nt, HIDDEN, static_cast<std::uint16_t>(phase), token_id, pos,
                               spec_accepted, spec_width, 0u);
    }
    return;
  }

  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_taps = static_cast<std::uint16_t>(nt);
  hdr.hidden_dim = static_cast<std::uint16_t>(HIDDEN);
  hdr.seq = ++seq_;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = 0;
  hdr.timestamp_us = now_us();
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  send_bytes(host_packet_, emit8 ? kPacket8Bytes : kPacket4Bytes);
}

void TapStreamer::emit_logits_device(const float* logits_dev, int vocab, cudaStream_t producer_stream,
                                     TapPhase phase, std::int32_t token_id, std::int32_t pos,
                                     float eff_temp, bool in_thinking) noexcept {
  if (!has_ext_sink_ || !ext_sink_.emit_logits || !logits_dev || vocab <= 0 || !dev_stats5_ ||
      !host_stats5_ || !copy_stream_) {
    return;
  }
  if (producer_stream) {
    if (cudaEventRecord(ready_event_, producer_stream) != cudaSuccess) return;
    if (cudaStreamWaitEvent(copy_stream_, ready_event_, 0) != cudaSuccess) return;
  }
  kernels::head::logit_stats_row(logits_dev, vocab, token_id, dev_stats5_, copy_stream_);
  if (cudaMemcpyAsync(host_stats5_, dev_stats5_, 5 * sizeof(float), cudaMemcpyDeviceToHost,
                      copy_stream_) != cudaSuccess) {
    return;
  }
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  const float H = host_stats5_[0];
  const float p1 = host_stats5_[1];
  const float margin = host_stats5_[2];
  const float Vent = host_stats5_[3];
  const float sel_p = host_stats5_[4];
  if (!std::isfinite(H)) return;
  std::uint32_t flags = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 6) |
                        (in_thinking ? (1u << 5) : 0u);
  if (std::isfinite(sel_p)) flags |= (1u << 4);
  ext_sink_.emit_logits(static_cast<std::uint16_t>(phase), token_id, pos, H, p1, margin, Vent,
                        eff_temp, sel_p, flags);
}

void TapStreamer::emit_idle(std::int32_t pos) noexcept {
  if (has_ext_sink_) {
    if (ext_sink_.emit_idle) ext_sink_.emit_idle(pos);
    return;
  }
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(TapPhase::Idle);
  hdr.num_taps = 0;
  hdr.hidden_dim = 0;
  hdr.seq = ++seq_;
  hdr.token_id = -1;
  hdr.pos = pos;
  hdr.spec_accepted = 0;
  hdr.spec_width = 0;
  hdr.reserved = 0;
  hdr.timestamp_us = now_us();
  send_bytes(&hdr, sizeof(hdr));
}

void TapStreamer::emit_tokens(TapPhase phase, std::int32_t pos, std::span<const std::int32_t> tokens) noexcept {
  if (tokens.empty()) return;
  if (has_ext_sink_) {
    if (ext_sink_.emit_tokens) ext_sink_.emit_tokens(static_cast<std::uint16_t>(phase), pos, tokens);
    return;
  }
  if (fd_ < 0) return;
  constexpr std::size_t kMaxChunk = 128;
  const std::size_t count = tokens.size() > kMaxChunk ? kMaxChunk : tokens.size();
  alignas(8) std::uint8_t buf[sizeof(TapTokenHeaderV1) + kMaxChunk * sizeof(std::int32_t)];
  TapTokenHeaderV1 hdr{};
  hdr.magic = kTokMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_tokens = static_cast<std::uint16_t>(count);
  hdr.reserved = 0;
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  std::memcpy(buf, &hdr, sizeof(hdr));
  std::memcpy(buf + sizeof(hdr), tokens.data(), count * sizeof(std::int32_t));
  send_bytes(buf, sizeof(hdr) + count * sizeof(std::int32_t));
}

void TapStreamer::send_bytes(const void* buf, std::size_t len) noexcept {
  if (fd_ < 0) return;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path_.data(), path_.size());
  const auto addr_len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path_.size() + 1);
  // Best-effort non-blocking datagram: silently drop if no listener is bound or queue is full.
  (void)::sendto(fd_, buf, len, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&addr), addr_len);
}

}  // namespace ingine::model
