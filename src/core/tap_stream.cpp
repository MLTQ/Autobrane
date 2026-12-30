#include "core/tap_stream.h"

#include <errno.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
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

float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path, int32_t hidden_dim, int32_t num_taps,
                         std::string pub_socket_path)
    : path_(std::move(socket_path)), pub_path_(std::move(pub_socket_path)) {
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ >= 0) {
    int sndbuf = 4 * 1024 * 1024;
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
  }
  {
    std::lock_guard<std::mutex> lk(meta_mu_);
    refresh_cached_meta_locked();
  }
  if (!pub_path_.empty()) {
    start_pub_server();
  }
  if (hidden_dim > 0 && num_taps > 0) {
    reconfigure(hidden_dim, num_taps);
  }
}

TapStreamer::~TapStreamer() {
  stop_pub_server();
  free_buffers();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void TapStreamer::start_pub_server() {
  if (pub_path_.empty() || pub_path_.size() >= sizeof(sockaddr_un::sun_path)) return;

  ::unlink(pub_path_.c_str());
  pub_listen_fd_ = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (pub_listen_fd_ < 0) return;

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, pub_path_.data(), pub_path_.size() + 1);
  if (::bind(pub_listen_fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(pub_listen_fd_, 32) != 0) {
    ::close(pub_listen_fd_);
    pub_listen_fd_ = -1;
    return;
  }

  struct stat st {};
  if (::lstat(pub_path_.c_str(), &st) == 0) {
    pub_bound_dev_ = static_cast<uint64_t>(st.st_dev);
    pub_bound_ino_ = static_cast<uint64_t>(st.st_ino);
  }

  pub_wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  pub_stop_.store(false, std::memory_order_release);
  pub_thread_ = std::thread(&TapStreamer::pub_accept_loop, this);
}

void TapStreamer::stop_pub_server() {
  pub_stop_.store(true, std::memory_order_release);
  if (pub_wake_fd_ >= 0) {
    const uint64_t one = 1;
    (void)::write(pub_wake_fd_, &one, sizeof(one));
  }
  if (pub_thread_.joinable()) {
    pub_thread_.join();
  }
  {
    std::lock_guard<std::mutex> lk(sub_mu_);
    for (int cfd : sub_fds_) {
      if (cfd >= 0) ::close(cfd);
    }
    sub_fds_.clear();
  }
  if (pub_wake_fd_ >= 0) {
    ::close(pub_wake_fd_);
    pub_wake_fd_ = -1;
  }
  if (pub_listen_fd_ >= 0) {
    ::close(pub_listen_fd_);
    pub_listen_fd_ = -1;
    if (!pub_path_.empty() && pub_bound_ino_ != 0) {
      struct stat st {};
      if (::lstat(pub_path_.c_str(), &st) == 0 &&
          static_cast<uint64_t>(st.st_dev) == pub_bound_dev_ &&
          static_cast<uint64_t>(st.st_ino) == pub_bound_ino_) {
        ::unlink(pub_path_.c_str());
      }
    }
    pub_bound_dev_ = 0;
    pub_bound_ino_ = 0;
  }
}

void TapStreamer::pub_accept_loop() {
  while (!pub_stop_.load(std::memory_order_acquire)) {
    struct pollfd pfds[2]{};
    pfds[0].fd = pub_listen_fd_;
    pfds[0].events = POLLIN;
    pfds[1].fd = pub_wake_fd_;
    pfds[1].events = POLLIN;
    const int nfds = (pub_wake_fd_ >= 0) ? 2 : 1;
    const int rc = ::poll(pfds, nfds, 250);
    if (rc <= 0) continue;
    if (pub_stop_.load(std::memory_order_acquire)) break;

    if (pfds[0].revents & POLLIN) {
      for (;;) {
        const int cfd = ::accept4(pub_listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (cfd < 0) {
          if (errno == EINTR) continue;
          break;
        }
        int sndbuf = 4 * 1024 * 1024;
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

        // Immediately push current IMET metadata frame so new subscribers self-sync on connect.
        std::vector<uint8_t> init_meta;
        {
          std::lock_guard<std::mutex> mlk(meta_mu_);
          init_meta = cached_meta_pkt_;
        }
        if (!init_meta.empty()) {
          if (init_meta.size() >= sizeof(TapMetaHeaderV1)) {
            TapMetaHeaderV1 hdr{};
            std::memcpy(&hdr, init_meta.data(), sizeof(hdr));
            hdr.timestamp_us = now_us();
            std::memcpy(init_meta.data(), &hdr, sizeof(hdr));
          }
          const ssize_t sent =
              ::send(cfd, init_meta.data(), init_meta.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
          if (sent < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            ::close(cfd);
            continue;
          }
        }
        std::lock_guard<std::mutex> slk(sub_mu_);
        sub_fds_.push_back(cfd);
      }
    }
  }
}

std::size_t TapStreamer::subscriber_count() const {
  std::lock_guard<std::mutex> lk(sub_mu_);
  return sub_fds_.size();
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
  if (xeno_host_packet_) {
    cudaFreeHost(xeno_host_packet_);
    xeno_host_packet_ = nullptr;
  }
  packet_bytes_ = 0;
  xeno_packet_bytes_ = 0;
}

void TapStreamer::reconfigure(int32_t hidden_dim, int32_t num_taps) {
  free_buffers();
  clear_recorded_flight();
  hidden_dim_ = std::max(0, hidden_dim);
  num_taps_ = (hidden_dim_ > 0) ? std::clamp(num_taps, 1, 64) : 0;
  if (hidden_dim_ <= 0) {
    std::lock_guard<std::mutex> wlk(wpk_mu_);
    wpk_basis_.reset();
    return;
  }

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

std::vector<uint8_t> TapStreamer::build_meta_packet_locked(bool gen_start) const {
  std::shared_ptr<const TapWpkBasis> basis;
  {
    std::lock_guard<std::mutex> wlk(wpk_mu_);
    basis = wpk_basis_;
  }

  const uint16_t nt = static_cast<uint16_t>(std::min<std::size_t>(meta_.tap_layers.size(), 64));
  const std::string& mid = !meta_.model_id.empty() ? meta_.model_id : meta_.model_key;
  const uint16_t mid_len = static_cast<uint16_t>(std::min<std::size_t>(mid.size(), 1024));
  const uint16_t fam_len = static_cast<uint16_t>(std::min<std::size_t>(meta_.family.size(), 256));

  std::string labels_blob;
  if (!meta_.tap_labels.empty()) {
    for (std::size_t i = 0; i < meta_.tap_labels.size() && i < nt; ++i) {
      if (i > 0) labels_blob.push_back('\0');
      labels_blob.append(meta_.tap_labels[i]);
    }
    if (labels_blob.size() > 4096) labels_blob.resize(4096);
  }
  const uint16_t labels_len = static_cast<uint16_t>(labels_blob.size());

  uint16_t flags = 0;
  if (meta_.loaded && meta_.hidden_dim > 0) flags |= kTapMetaLoaded;
  if (meta_.has_logits) flags |= kTapMetaHasLogits;
  if (basis && basis->k_dim > 0 && basis->hidden_dim == meta_.hidden_dim) flags |= kTapMetaHasWpk;
  if (meta_.has_attn) flags |= kTapMetaHasAttn;
  if (gen_start) flags |= kTapMetaGenStart;

  TapMetaHeaderV1 hdr{};
  hdr.magic = kMetaMagic;
  hdr.version = kTapProtocolVersion;
  hdr.flags = flags;
  hdr.stream_epoch = stream_epoch_.load(std::memory_order_acquire);
  hdr.num_layers = static_cast<uint32_t>(std::max(0, meta_.num_layers));
  hdr.hidden_dim = static_cast<uint32_t>(std::max(0, meta_.hidden_dim));
  hdr.vocab_size = static_cast<uint32_t>(std::max(0, meta_.vocab_size));
  hdr.num_taps = nt;
  hdr.model_id_len = mid_len;
  hdr.family_len = fam_len;
  hdr.labels_len = labels_len;
  if ((flags & kTapMetaHasWpk) != 0u && basis) {
    hdr.wpk_dim = static_cast<uint32_t>(basis->k_dim);
    hdr.wpk_tap_index = static_cast<uint32_t>(std::max(0, basis->source_tap_index));
  } else {
    hdr.wpk_dim = 0;
    hdr.wpk_tap_index = 0xFFFFFFFFu;
  }
  hdr.timestamp_us = now_us();

  const std::size_t total = sizeof(TapMetaHeaderV1) + static_cast<std::size_t>(nt) * sizeof(int32_t) +
                            mid_len + fam_len + labels_len;
  std::vector<uint8_t> pkt(total);
  std::size_t off = 0;
  std::memcpy(pkt.data() + off, &hdr, sizeof(hdr));
  off += sizeof(hdr);
  if (nt > 0) {
    std::memcpy(pkt.data() + off, meta_.tap_layers.data(), static_cast<std::size_t>(nt) * sizeof(int32_t));
    off += static_cast<std::size_t>(nt) * sizeof(int32_t);
  }
  if (mid_len > 0) {
    std::memcpy(pkt.data() + off, mid.data(), mid_len);
    off += mid_len;
  }
  if (fam_len > 0) {
    std::memcpy(pkt.data() + off, meta_.family.data(), fam_len);
    off += fam_len;
  }
  if (labels_len > 0) {
    std::memcpy(pkt.data() + off, labels_blob.data(), labels_len);
    off += labels_len;
  }
  return pkt;
}

void TapStreamer::refresh_cached_meta_locked() {
  cached_meta_pkt_ = build_meta_packet_locked(/*gen_start=*/false);
}

void TapStreamer::set_stream_metadata(TapStreamMetadata meta) {
  std::vector<uint8_t> pkt;
  {
    std::lock_guard<std::mutex> lk(meta_mu_);
    meta_ = std::move(meta);
    stream_epoch_.fetch_add(1, std::memory_order_acq_rel);
    last_emitted_pos_ = -1;
    last_emitted_phase_ = static_cast<uint16_t>(TapPhase::Idle);
    refresh_cached_meta_locked();
    pkt = cached_meta_pkt_;
  }
  if (!pkt.empty()) {
    send_bytes(pkt.data(), pkt.size());
  }
}

void TapStreamer::clear_stream_metadata() {
  {
    std::lock_guard<std::mutex> wlk(wpk_mu_);
    wpk_basis_.reset();
  }
  TapStreamMetadata empty{};
  empty.loaded = false;
  set_stream_metadata(std::move(empty));
}

void TapStreamer::emit_metadata(bool gen_start) noexcept {
  if (suppressed_) return;
  try {
    std::vector<uint8_t> pkt;
    {
      std::lock_guard<std::mutex> lk(meta_mu_);
      pkt = build_meta_packet_locked(gen_start);
    }
    if (!pkt.empty()) {
      send_bytes(pkt.data(), pkt.size());
    }
  } catch (...) {
  }
}

void TapStreamer::set_wpk_basis(std::shared_ptr<const TapWpkBasis> basis) {
  bool changed = false;
  {
    std::lock_guard<std::mutex> wlk(wpk_mu_);
    changed = (wpk_basis_ != basis);
    wpk_basis_ = std::move(basis);
  }
  if (!changed) return;
  std::vector<uint8_t> pkt;
  bool should_broadcast = false;
  {
    std::lock_guard<std::mutex> mlk(meta_mu_);
    should_broadcast = meta_.loaded && meta_.hidden_dim > 0;
    refresh_cached_meta_locked();
    pkt = cached_meta_pkt_;
  }
  if (should_broadcast && !pkt.empty()) {
    send_bytes(pkt.data(), pkt.size());
  }
}

bool TapStreamer::has_wpk_basis() const noexcept {
  std::lock_guard<std::mutex> wlk(wpk_mu_);
  return wpk_basis_ != nullptr && wpk_basis_->k_dim > 0;
}

void TapStreamer::maybe_emit_gen_start_meta(TapPhase phase, int32_t pos) noexcept {
  if (suppressed_ || phase == TapPhase::Idle) return;
  try {
    std::vector<uint8_t> pkt;
    {
      std::lock_guard<std::mutex> lk(meta_mu_);
      const uint16_t ph = static_cast<uint16_t>(phase);
      const bool is_gen_start =
          (last_emitted_phase_ == static_cast<uint16_t>(TapPhase::Idle)) ||
          (pos <= last_emitted_pos_) ||
          (phase == TapPhase::Prefill && last_emitted_phase_ == static_cast<uint16_t>(TapPhase::Decode));
      last_emitted_pos_ = pos;
      last_emitted_phase_ = ph;
      if (is_gen_start && meta_.loaded && meta_.hidden_dim > 0) {
        pkt = build_meta_packet_locked(/*gen_start=*/true);
      }
    }
    if (!pkt.empty()) {
      send_bytes(pkt.data(), pkt.size());
    }
  } catch (...) {
  }
}

void TapStreamer::emit_wpk_from_row_f32(const TapWpkBasis& basis, const float* row_f32, TapPhase phase,
                                        uint32_t seq, int32_t token_id, int32_t pos,
                                        uint64_t ts) noexcept {
  const int32_t H = basis.hidden_dim;
  const int32_t K = basis.k_dim;
  if (!row_f32 || H <= 0 || K <= 0 || basis.mu_x.size() < static_cast<std::size_t>(H) ||
      basis.mu_t.size() < static_cast<std::size_t>(K) ||
      basis.w_pk_t.size() < static_cast<std::size_t>(K) * static_cast<std::size_t>(H)) {
    return;
  }

  try {
    std::vector<float> centered(static_cast<std::size_t>(H));
    double s2 = 0.0;
    for (int32_t i = 0; i < H; ++i) {
      const float v = std::isfinite(row_f32[i]) ? row_f32[i] : 0.0f;
      centered[static_cast<std::size_t>(i)] = v;
      s2 += static_cast<double>(v) * static_cast<double>(v);
    }
    const double inv = 1.0 / std::max(std::sqrt(s2), 1e-8);
    double total_norm_sq = 0.0;
    const float* mu_x = basis.mu_x.data();
    for (int32_t i = 0; i < H; ++i) {
      const double c = static_cast<double>(centered[static_cast<std::size_t>(i)]) * inv -
                       static_cast<double>(mu_x[i]);
      centered[static_cast<std::size_t>(i)] = static_cast<float>(c);
      total_norm_sq += c * c;
    }

    std::vector<uint8_t> pkt(sizeof(TapWpkHeaderV1) + static_cast<std::size_t>(K) * sizeof(float));
    auto* z_out = reinterpret_cast<float*>(pkt.data() + sizeof(TapWpkHeaderV1));

    const float* w_t = basis.w_pk_t.data();
    const float* mu_t = basis.mu_t.data();
    double proj_norm_sq = 0.0;
    double zn2 = 0.0;
    for (int32_t k = 0; k < K; ++k) {
      const float* wrow = w_t + static_cast<std::size_t>(k) * static_cast<std::size_t>(H);
      double z_raw = 0.0;
      for (int32_t i = 0; i < H; ++i) {
        z_raw += static_cast<double>(centered[static_cast<std::size_t>(i)]) *
                 static_cast<double>(wrow[i]);
      }
      proj_norm_sq += z_raw * z_raw;
      const double z_val = static_cast<double>(mu_t[k]) + z_raw;
      z_out[k] = static_cast<float>(z_val);
      zn2 += z_val * z_val;
    }
    const double zinv = 1.0 / std::max(std::sqrt(zn2), 1e-8);
    for (int32_t k = 0; k < K; ++k) {
      z_out[k] = static_cast<float>(static_cast<double>(z_out[k]) * zinv);
    }

    const double explained = std::clamp(proj_norm_sq / std::max(total_norm_sq, 1e-12), 0.0, 1.0);
    TapWpkHeaderV1 hdr{};
    hdr.magic = kWpkMagic;
    hdr.version = kTapProtocolVersion;
    hdr.phase = static_cast<uint16_t>(phase);
    hdr.seq = seq;
    hdr.token_id = token_id;
    hdr.pos = pos;
    hdr.k_dim = static_cast<uint16_t>(K);
    hdr.dtype = kTapWpkFloat32;
    hdr.source_layer = basis.source_layer;
    hdr.source_tap_index = static_cast<uint16_t>(std::max(0, basis.source_tap_index));
    hdr.flags = kTapWpkUnitNorm;
    hdr.brane_explained_var = static_cast<float>(explained);
    hdr.out_of_brane_ratio = static_cast<float>(std::sqrt(std::max(0.0, 1.0 - explained)));
    hdr.timestamp_us = ts;
    std::memcpy(pkt.data(), &hdr, sizeof(hdr));
    send_bytes(pkt.data(), pkt.size());
  } catch (...) {
  }
}

void TapStreamer::maybe_emit_wpk_from_bf16(const uint16_t* taps_bf16, int32_t num_taps,
                                           int32_t hidden_dim, TapPhase phase, uint32_t seq,
                                           int32_t token_id, int32_t pos, uint64_t ts) noexcept {
  if (suppressed_ || !taps_bf16 || phase == TapPhase::Idle) return;
  std::shared_ptr<const TapWpkBasis> basis;
  {
    std::lock_guard<std::mutex> wlk(wpk_mu_);
    basis = wpk_basis_;
  }
  if (!basis || basis->hidden_dim != hidden_dim || basis->k_dim <= 0) return;
  const int32_t tap_idx = std::clamp(basis->source_tap_index, 0, std::max(0, num_taps - 1));
  if (tap_idx >= num_taps) return;

  try {
    std::vector<float> row(static_cast<std::size_t>(hidden_dim));
    const uint16_t* src = taps_bf16 + static_cast<std::size_t>(tap_idx) * static_cast<std::size_t>(hidden_dim);
    for (int32_t i = 0; i < hidden_dim; ++i) {
      row[static_cast<std::size_t>(i)] = bf16_to_f32(src[i]);
    }
    emit_wpk_from_row_f32(*basis, row.data(), phase, seq, token_id, pos, ts);
  } catch (...) {
  }
}

void TapStreamer::maybe_emit_wpk_from_f32(const float* taps_f32, int32_t num_taps,
                                          int32_t hidden_dim, TapPhase phase, uint32_t seq,
                                          int32_t token_id, int32_t pos, uint64_t ts) noexcept {
  if (suppressed_ || !taps_f32 || phase == TapPhase::Idle) return;
  std::shared_ptr<const TapWpkBasis> basis;
  {
    std::lock_guard<std::mutex> wlk(wpk_mu_);
    basis = wpk_basis_;
  }
  if (!basis || basis->hidden_dim != hidden_dim || basis->k_dim <= 0) return;
  const int32_t tap_idx = std::clamp(basis->source_tap_index, 0, std::max(0, num_taps - 1));
  if (tap_idx >= num_taps) return;

  const float* src = taps_f32 + static_cast<std::size_t>(tap_idx) * static_cast<std::size_t>(hidden_dim);
  emit_wpk_from_row_f32(*basis, src, phase, seq, token_id, pos, ts);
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
  emit_metadata(/*gen_start=*/true);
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
  if (suppressed_ || !buf || len == 0) return;

  // 1. Legacy AF_UNIX SOCK_DGRAM unicast (Studio compatibility)
  if (fd_ >= 0 && !path_.empty() && path_.size() < sizeof(sockaddr_un::sun_path)) {
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path_.data(), path_.size() + 1);
    (void)::sendto(fd_, buf, len, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&addr),
                   sizeof(addr));
  }

  // 2. Unified multi-subscriber AF_UNIX SOCK_SEQPACKET fanout (strictly non-blocking)
  if (pub_listen_fd_ >= 0) {
    std::lock_guard<std::mutex> lk(sub_mu_);
    if (!sub_fds_.empty()) {
      std::size_t write_idx = 0;
      for (std::size_t i = 0; i < sub_fds_.size(); ++i) {
        const int cfd = sub_fds_[i];
        const ssize_t rc = ::send(cfd, buf, len, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (rc < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          ::close(cfd);
          continue;
        }
        sub_fds_[write_idx++] = cfd;
      }
      sub_fds_.resize(write_idx);
    }
  }
}

void TapStreamer::emit_device_bf16(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                                   int32_t token_id, int32_t pos, uint16_t spec_accepted,
                                   uint16_t spec_width, uint32_t meta_packed,
                                   const TapLogitStats* logit_stats) noexcept {
  if (suppressed_ || !taps_dev || !host_packet_ || !copy_stream_ || !ready_event_) return;

  const std::size_t payload_bytes = packet_bytes_ - sizeof(TapHeaderV1);
  if (cudaEventRecord(ready_event_, producer_stream) != cudaSuccess) return;
  if (cudaStreamWaitEvent(copy_stream_, ready_event_, 0) != cudaSuccess) return;
  if (cudaMemcpyAsync(static_cast<uint8_t*>(host_packet_) + sizeof(TapHeaderV1), taps_dev,
                      payload_bytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) {
    return;
  }
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  maybe_emit_gen_start_meta(phase, pos);

  const uint64_t ts = now_us();
  const uint32_t seq_val = seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
  last_tap_seq_.store(seq_val, std::memory_order_release);

  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = seq_val;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = meta_packed;
  hdr.timestamp_us = ts;
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  record_packet(hdr, host_packet_, packet_bytes_);
  send_bytes(host_packet_, packet_bytes_);

  if (logit_stats && logit_stats->valid()) {
    emit_logits(phase, token_id, pos, *logit_stats, seq_val);
  }
  const auto* taps_bf16 =
      reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(host_packet_) + sizeof(TapHeaderV1));
  maybe_emit_wpk_from_bf16(taps_bf16, num_taps_, hidden_dim_, phase, seq_val, token_id, pos, ts);
}

void TapStreamer::emit_host_f32(std::span<const float> taps_f32, TapPhase phase, int32_t token_id,
                                int32_t pos, uint16_t spec_accepted, uint16_t spec_width,
                                uint32_t meta_packed, const TapLogitStats* logit_stats) noexcept {
  if (suppressed_ || hidden_dim_ <= 0 || num_taps_ <= 0) return;
  const std::size_t expected = static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(hidden_dim_);
  if (taps_f32.size() < expected) return;

  maybe_emit_gen_start_meta(phase, pos);

  const uint64_t ts = now_us();
  const uint32_t seq_val = seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
  last_tap_seq_.store(seq_val, std::memory_order_release);

  std::vector<uint8_t> pkt(sizeof(TapHeaderV1) + expected * 2);
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(num_taps_);
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = seq_val;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = meta_packed;
  hdr.timestamp_us = ts;
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));

  auto* dst = reinterpret_cast<uint16_t*>(pkt.data() + sizeof(hdr));
  for (std::size_t i = 0; i < expected; ++i) {
    dst[i] = f32_to_bf16(taps_f32[i]);
  }
  record_packet(hdr, pkt.data(), pkt.size());
  send_bytes(pkt.data(), pkt.size());

  if (logit_stats && logit_stats->valid()) {
    emit_logits(phase, token_id, pos, *logit_stats, seq_val);
  }
  maybe_emit_wpk_from_f32(taps_f32.data(), num_taps_, hidden_dim_, phase, seq_val, token_id, pos, ts);
}

void TapStreamer::emit_host_bf16(std::span<const uint16_t> taps_bf16, int32_t num_taps,
                                 int32_t hidden_dim, TapPhase phase, int32_t token_id, int32_t pos,
                                 uint16_t spec_accepted, uint16_t spec_width, uint32_t meta_packed,
                                 const TapLogitStats* logit_stats) noexcept {
  if (suppressed_ || hidden_dim <= 0 || num_taps <= 0) return;
  const int32_t nt = std::clamp(num_taps, 1, 64);
  const std::size_t expected = static_cast<std::size_t>(nt) * static_cast<std::size_t>(hidden_dim);
  if (taps_bf16.size() < expected) return;

  maybe_emit_gen_start_meta(phase, pos);

  const uint64_t ts = now_us();
  const uint32_t seq_val = seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
  last_tap_seq_.store(seq_val, std::memory_order_release);

  std::vector<uint8_t> pkt(sizeof(TapHeaderV1) + expected * sizeof(uint16_t));
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(nt);
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim);
  hdr.seq = seq_val;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = meta_packed;
  hdr.timestamp_us = ts;
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  std::memcpy(pkt.data() + sizeof(hdr), taps_bf16.data(), expected * sizeof(uint16_t));
  record_packet(hdr, pkt.data(), pkt.size());
  send_bytes(pkt.data(), pkt.size());

  if (logit_stats && logit_stats->valid()) {
    emit_logits(phase, token_id, pos, *logit_stats, seq_val);
  }
  maybe_emit_wpk_from_bf16(taps_bf16.data(), nt, hidden_dim, phase, seq_val, token_id, pos, ts);
}

void TapStreamer::emit_xeno_device_bf16(const void* xeno_dev, int32_t num_layers,
                                        cudaStream_t producer_stream, TapPhase phase,
                                        int32_t token_id, int32_t pos, uint16_t spec_accepted,
                                        uint16_t spec_width, uint32_t meta_packed) noexcept {
  if (suppressed_ || !xeno_dev || num_layers <= 0 || hidden_dim_ <= 0 || !copy_stream_ || !ready_event_) {
    return;
  }
  const int32_t nl = std::clamp(num_layers, 1, 64);
  const std::size_t payload_bytes =
      static_cast<std::size_t>(nl) * static_cast<std::size_t>(hidden_dim_) * sizeof(uint16_t);
  const std::size_t need_bytes = sizeof(TapHeaderV1) + payload_bytes;
  if (need_bytes > xeno_packet_bytes_ || !xeno_host_packet_) {
    if (xeno_host_packet_) {
      cudaFreeHost(xeno_host_packet_);
      xeno_host_packet_ = nullptr;
      xeno_packet_bytes_ = 0;
    }
    if (cudaHostAlloc(&xeno_host_packet_, need_bytes, cudaHostAllocDefault) != cudaSuccess) {
      xeno_host_packet_ = nullptr;
      return;
    }
    xeno_packet_bytes_ = need_bytes;
  }

  if (cudaEventRecord(ready_event_, producer_stream) != cudaSuccess) return;
  if (cudaStreamWaitEvent(copy_stream_, ready_event_, 0) != cudaSuccess) return;
  if (cudaMemcpyAsync(static_cast<uint8_t*>(xeno_host_packet_) + sizeof(TapHeaderV1), xeno_dev,
                      payload_bytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) {
    return;
  }
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  TapHeaderV1 hdr{};
  hdr.magic = kXenoMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(nl);
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = last_tap_seq_.load(std::memory_order_acquire);
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = meta_packed;
  hdr.timestamp_us = now_us();
  std::memcpy(xeno_host_packet_, &hdr, sizeof(hdr));
  send_bytes(xeno_host_packet_, need_bytes);
}

void TapStreamer::emit_idle(int32_t pos) noexcept {
  if (suppressed_) return;
  {
    std::lock_guard<std::mutex> lk(meta_mu_);
    last_emitted_phase_ = static_cast<uint16_t>(TapPhase::Idle);
    last_emitted_pos_ = -1;
  }
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(TapPhase::Idle);
  hdr.num_taps = 0;
  hdr.hidden_dim = static_cast<uint16_t>(hidden_dim_);
  hdr.seq = seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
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
  hdr.magic = kTokMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_tokens = n;
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  std::memcpy(pkt.data() + sizeof(hdr), tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
  send_bytes(pkt.data(), pkt.size());
}

void TapStreamer::emit_logits(TapPhase phase, int32_t token_id, int32_t pos,
                              const TapLogitStats& stats, uint32_t assoc_seq) noexcept {
  if (suppressed_ || !stats.valid()) return;
  TapLogitHeaderV1 hdr{};
  hdr.magic = kLogitMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.seq = (assoc_seq != 0) ? assoc_seq : last_tap_seq_.load(std::memory_order_acquire);
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.flags = stats.flags;
  hdr.entropy_nats = stats.entropy_nats;
  hdr.top1_prob = stats.top1_prob;
  hdr.top2_margin = stats.top2_margin;
  hdr.varentropy = stats.varentropy;
  hdr.eff_temp = stats.eff_temp;
  hdr.selected_prob = stats.selected_prob;
  hdr.timestamp_us = now_us();
  send_bytes(&hdr, sizeof(hdr));
}

void TapStreamer::emit_attn_bands(TapPhase phase, int32_t token_id, int32_t pos,
                                  uint16_t num_layers, uint16_t num_bands,
                                  std::span<const float> masses, uint32_t assoc_seq) noexcept {
  if (suppressed_ || num_layers == 0 || num_bands == 0) return;
  const std::size_t count = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_bands);
  if (masses.size() < count) return;
  std::vector<uint8_t> pkt(sizeof(TapAttnHeaderV1) + count * sizeof(float));
  TapAttnHeaderV1 hdr{};
  hdr.magic = kAttnMagic;
  hdr.version = kTapProtocolVersion;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.seq = (assoc_seq != 0) ? assoc_seq : last_tap_seq_.load(std::memory_order_acquire);
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.num_layers = num_layers;
  hdr.num_bands = num_bands;
  hdr.timestamp_us = now_us();
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  std::memcpy(pkt.data() + sizeof(hdr), masses.data(), count * sizeof(float));
  send_bytes(pkt.data(), pkt.size());
}

}  // namespace autobrane
