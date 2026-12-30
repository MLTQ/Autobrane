#pragma once

#include "autobrane/tap_protocol.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace autobrane {

struct TapStreamMetadata {
  std::string model_key;              // Canonical backend key (e.g. "qwen4")
  std::string model_id;               // Exposed model ID (e.g. "Qwen4-35B-A3B-NVFP4-Abliterated")
  std::string family;                 // Architecture family (e.g. "qwen4")
  int32_t num_layers = 0;             // Total layers (0 if unloaded)
  int32_t hidden_dim = 0;             // Hidden dim H (0 if unloaded)
  int32_t vocab_size = 0;             // Vocabulary size V
  std::vector<int32_t> tap_layers;    // Exact tapped layer indices matching ITAP rows
  std::vector<std::string> tap_labels;
  bool loaded = false;
  bool has_logits = false;
  bool has_attn = false;
};

// Pre-transposed single-depth Plato's Key (W_PK) projection basis for fast CPU IXPK emission.
// Matches XenobraneMath::project_residual_full:
//   u = normalize(h) - mu_x
//   z_raw[k] = dot(u, w_pk_T[k])
//   z_unit = normalize(mu_t + z_raw)
struct TapWpkBasis {
  int32_t hidden_dim = 0;
  int32_t k_dim = 0;
  int32_t source_tap_index = 0;
  int32_t source_layer = -1;
  std::vector<float> mu_x;    // [H]
  std::vector<float> w_pk_t;  // [K, H] row-major (transposed from [H, K])
  std::vector<float> mu_t;    // [K]
};

class TapStreamer {
 public:
  TapStreamer(std::string socket_path, int32_t hidden_dim, int32_t num_taps = 4,
              std::string pub_socket_path = "");
  ~TapStreamer();
  TapStreamer(const TapStreamer&) = delete;
  TapStreamer& operator=(const TapStreamer&) = delete;

  void reconfigure(int32_t hidden_dim, int32_t num_taps);
  void set_active_model(const std::string& model_id);
  [[nodiscard]] std::string active_model() const;

  // Sets stream metadata (model_id, num_layers, hidden_dim, tap_layers[], etc.), increments
  // stream_epoch, caches the serialized IMET frame for late-joining SOCK_SEQPACKET subscribers,
  // and immediately broadcasts IMET to all active listeners.
  void set_stream_metadata(TapStreamMetadata meta);
  void clear_stream_metadata();
  void emit_metadata(bool gen_start = false) noexcept;
  [[nodiscard]] uint32_t stream_epoch() const noexcept { return stream_epoch_.load(std::memory_order_acquire); }

  // Attaches (or clears when nullptr) an optional Plato's Key W_PK basis for live IXPK emission.
  void set_wpk_basis(std::shared_ptr<const TapWpkBasis> basis);
  [[nodiscard]] bool has_wpk_basis() const noexcept;

  [[nodiscard]] std::size_t recorded_packet_count() const;
  std::size_t replay_last_flight(const std::string& expected_model = "");
  void clear_recorded_flight();
  void set_suppressed(bool suppressed) noexcept { suppressed_ = suppressed; }
  [[nodiscard]] bool suppressed() const noexcept { return suppressed_; }
  [[nodiscard]] const std::string& socket_path() const noexcept { return path_; }
  [[nodiscard]] const std::string& pub_socket_path() const noexcept { return pub_path_; }
  [[nodiscard]] std::size_t subscriber_count() const;

  void emit_device_bf16(const void* taps_dev, cudaStream_t producer_stream, TapPhase phase,
                        int32_t token_id, int32_t pos, uint16_t spec_accepted = 0,
                        uint16_t spec_width = 0, uint32_t meta_packed = 0,
                        const TapLogitStats* logit_stats = nullptr) noexcept;
  void emit_host_f32(std::span<const float> taps_f32, TapPhase phase, int32_t token_id,
                     int32_t pos, uint16_t spec_accepted = 0, uint16_t spec_width = 0,
                     uint32_t meta_packed = 0,
                     const TapLogitStats* logit_stats = nullptr) noexcept;
  void emit_host_bf16(std::span<const uint16_t> taps_bf16, int32_t num_taps, int32_t hidden_dim,
                      TapPhase phase, int32_t token_id, int32_t pos, uint16_t spec_accepted = 0,
                      uint16_t spec_width = 0, uint32_t meta_packed = 0,
                      const TapLogitStats* logit_stats = nullptr) noexcept;
  void emit_xeno_device_bf16(const void* xeno_dev, int32_t num_layers, cudaStream_t producer_stream,
                             TapPhase phase, int32_t token_id, int32_t pos,
                             uint16_t spec_accepted = 0, uint16_t spec_width = 0,
                             uint32_t meta_packed = 0) noexcept;
  void emit_idle(int32_t pos) noexcept;
  void emit_tokens(TapPhase phase, int32_t pos, std::span<const int32_t> tokens) noexcept;
  void emit_logits(TapPhase phase, int32_t token_id, int32_t pos, const TapLogitStats& stats,
                   uint32_t assoc_seq = 0) noexcept;
  void emit_attn_bands(TapPhase phase, int32_t token_id, int32_t pos, uint16_t num_layers,
                       uint16_t num_bands, std::span<const float> masses,
                       uint32_t assoc_seq = 0) noexcept;

  [[nodiscard]] uint32_t last_tap_seq() const noexcept {
    return last_tap_seq_.load(std::memory_order_acquire);
  }

 private:
  void start_pub_server();
  void stop_pub_server();
  void pub_accept_loop();
  std::vector<uint8_t> build_meta_packet_locked(bool gen_start) const;
  void refresh_cached_meta_locked();
  void maybe_emit_gen_start_meta(TapPhase phase, int32_t pos) noexcept;
  void maybe_emit_wpk_from_bf16(const uint16_t* taps_bf16, int32_t num_taps, int32_t hidden_dim,
                                TapPhase phase, uint32_t seq, int32_t token_id, int32_t pos,
                                uint64_t ts) noexcept;
  void maybe_emit_wpk_from_f32(const float* taps_f32, int32_t num_taps, int32_t hidden_dim,
                               TapPhase phase, uint32_t seq, int32_t token_id, int32_t pos,
                               uint64_t ts) noexcept;
  void emit_wpk_from_row_f32(const TapWpkBasis& basis, const float* row_f32, TapPhase phase,
                             uint32_t seq, int32_t token_id, int32_t pos, uint64_t ts) noexcept;
  void record_packet(const TapHeaderV1& hdr, const void* raw_packet, std::size_t len) noexcept;
  void send_bytes(const void* buf, std::size_t len) noexcept;
  void free_buffers() noexcept;

  std::string path_;
  std::string pub_path_;
  int32_t hidden_dim_ = 0;
  int32_t num_taps_ = 4;
  int fd_ = -1;
  bool suppressed_ = false;
  void* host_packet_ = nullptr;
  std::size_t packet_bytes_ = 0;
  void* xeno_host_packet_ = nullptr;
  std::size_t xeno_packet_bytes_ = 0;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_event_ = nullptr;
  std::atomic<uint32_t> seq_{0};
  std::atomic<uint32_t> last_tap_seq_{0};
  std::atomic<uint32_t> stream_epoch_{0};

  // Multi-subscriber AF_UNIX SOCK_SEQPACKET pub-sub server
  int pub_listen_fd_ = -1;
  int pub_wake_fd_ = -1;
  uint64_t pub_bound_dev_ = 0;
  uint64_t pub_bound_ino_ = 0;
  std::atomic<bool> pub_stop_{false};
  std::thread pub_thread_;
  mutable std::mutex sub_mu_;
  std::vector<int> sub_fds_;

  // Stream metadata & cached IMET frame
  mutable std::mutex meta_mu_;
  TapStreamMetadata meta_;
  std::vector<uint8_t> cached_meta_pkt_;
  int32_t last_emitted_pos_ = -1;
  uint16_t last_emitted_phase_ = static_cast<uint16_t>(TapPhase::Idle);

  // Optional W_PK projection basis
  mutable std::mutex wpk_mu_;
  std::shared_ptr<const TapWpkBasis> wpk_basis_;

  static constexpr std::size_t kMaxRecordedPackets = 256;
  mutable std::mutex rec_mu_;
  std::string active_model_;
  int32_t last_recorded_pos_ = -1;
  uint16_t last_recorded_phase_ = 0;
  std::deque<std::vector<uint8_t>> last_flight_;
};

}  // namespace autobrane
