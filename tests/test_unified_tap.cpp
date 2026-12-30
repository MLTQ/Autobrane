#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/tap_protocol.h"
#include "core/tap_stream.h"
#include "serve/vram_coordinator.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace autobrane;

namespace {

int connect_seqpacket(const std::string& path) {
  const int fd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  assert(fd >= 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  assert(path.size() < sizeof(addr.sun_path));
  std::memcpy(addr.sun_path, path.data(), path.size() + 1);
  assert(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
  return fd;
}

int bind_dgram(const std::string& path) {
  ::unlink(path.c_str());
  const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  assert(fd >= 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  assert(path.size() < sizeof(addr.sun_path));
  std::memcpy(addr.sun_path, path.data(), path.size() + 1);
  assert(::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
  return fd;
}

bool recv_packet(int fd, std::vector<uint8_t>& out, int timeout_ms = 1000) {
  struct pollfd pfd {};
  pfd.fd = fd;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, timeout_ms);
  if (rc <= 0 || !(pfd.revents & POLLIN)) return false;
  out.resize(65536);
  const ssize_t n = ::recv(fd, out.data(), out.size(), 0);
  if (n <= 0) return false;
  out.resize(static_cast<std::size_t>(n));
  return true;
}

uint32_t pkt_magic(const std::vector<uint8_t>& pkt) {
  assert(pkt.size() >= 4);
  uint32_t m = 0;
  std::memcpy(&m, pkt.data(), 4);
  return m;
}

void test_logit_stats_math() {
  // 1. Uniform distribution over 4 tokens: H = ln(4), p1 = 0.25, margin = 0, V = 0
  const float uniform[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  const auto su = compute_logit_stats_host(uniform, 4, 2, 0.7f, true);
  assert(su.valid());
  assert(std::abs(su.entropy_nats - std::log(4.0f)) < 1e-4f);
  assert(std::abs(su.top1_prob - 0.25f) < 1e-5f);
  assert(std::abs(su.top2_margin - 0.0f) < 1e-5f);
  assert(std::abs(su.varentropy - 0.0f) < 1e-4f);
  assert(std::abs(su.selected_prob - 0.25f) < 1e-5f);
  assert((su.flags & kTapLogitInThinking) != 0u);
  assert((su.flags & kTapLogitExactFullVocab) != 0u);

  // 2. Peaked distribution: logits = {10, 8, 0, -10}
  const double peaked[4] = {10.0, 8.0, 0.0, -10.0};
  const auto sp = compute_logit_stats_host(peaked, 4, 1, 0.0f, false);
  const double z = 1.0 + std::exp(-2.0) + std::exp(-10.0) + std::exp(-20.0);
  const double p1 = 1.0 / z;
  const double p2 = std::exp(-2.0) / z;
  const double p3 = std::exp(-10.0) / z;
  const double p4 = std::exp(-20.0) / z;
  const double H = -(p1 * std::log(p1) + p2 * std::log(p2) + p3 * std::log(p3) + p4 * std::log(p4));
  assert(std::abs(sp.entropy_nats - static_cast<float>(H)) < 1e-4f);
  assert(std::abs(sp.top1_prob - static_cast<float>(p1)) < 1e-5f);
  assert(std::abs(sp.top2_margin - static_cast<float>(p1 - p2)) < 1e-5f);
  assert(std::abs(sp.selected_prob - static_cast<float>(p2)) < 1e-5f);
  assert((sp.flags & kTapLogitInThinking) == 0u);
  std::cout << "[PASS] test_logit_stats_math\n";
}

void test_unified_tap_pub_sub_and_frames() {
  const std::string tag = std::to_string(::getpid());
  const std::string dgram_path = "/tmp/autobrane-utest-dgram-" + tag + ".sock";
  const std::string pub_path = "/tmp/autobrane-utest-pub-" + tag + ".sock";

  const int dgram_fd = bind_dgram(dgram_path);
  {
    TapStreamer ts(dgram_path, 16, 4, pub_path);

    // Configure rich metadata (including early-depth 25% layer)
    TapStreamMetadata meta;
    meta.model_key = "qwen4";
    meta.model_id = "Qwen4-35B-A3B-Test";
    meta.family = "qwen4";
    meta.num_layers = 40;
    meta.hidden_dim = 16;
    meta.vocab_size = 151936;
    meta.tap_layers = {9, 19, 29, 39};
    meta.tap_labels = {"L9", "L19", "L29", "L39"};
    meta.loaded = true;
    meta.has_logits = true;
    meta.has_attn = false;
    ts.set_stream_metadata(meta);

    // Attach a deterministic 4D W_PK basis (identity on first 4 dims of tap[1]=L19)
    auto basis = std::make_shared<TapWpkBasis>();
    basis->hidden_dim = 16;
    basis->k_dim = 4;
    basis->source_tap_index = 1;
    basis->source_layer = 19;
    basis->mu_x.assign(16, 0.0f);
    basis->mu_t.assign(4, 0.0f);
    basis->w_pk_t.assign(4 * 16, 0.0f);
    for (int k = 0; k < 4; ++k) basis->w_pk_t[static_cast<std::size_t>(k) * 16 + k] = 1.0f;
    ts.set_wpk_basis(basis);

    // Connect TWO independent SOCK_SEQPACKET subscribers AFTER metadata was already set!
    const int sub1 = connect_seqpacket(pub_path);
    const int sub2 = connect_seqpacket(pub_path);

    // Both late-joining subscribers must immediately receive IMET on connect!
    for (int sfd : {sub1, sub2}) {
      std::vector<uint8_t> pkt;
      assert(recv_packet(sfd, pkt));
      assert(pkt_magic(pkt) == kMetaMagic);
      TapMetaHeaderV1 mh{};
      std::memcpy(&mh, pkt.data(), sizeof(mh));
      assert(mh.version == kTapProtocolVersion);
      assert((mh.flags & kTapMetaLoaded) != 0u);
      assert((mh.flags & kTapMetaHasLogits) != 0u);
      assert((mh.flags & kTapMetaHasWpk) != 0u);
      assert(mh.num_layers == 40);
      assert(mh.hidden_dim == 16);
      assert(mh.vocab_size == 151936);
      assert(mh.num_taps == 4);
      assert(mh.wpk_dim == 4);
      assert(mh.wpk_tap_index == 1);
      const auto* layers = reinterpret_cast<const int32_t*>(pkt.data() + sizeof(TapMetaHeaderV1));
      assert(layers[0] == 9 && layers[1] == 19 && layers[2] == 29 && layers[3] == 39);
      const std::string got_mid(
          reinterpret_cast<const char*>(pkt.data() + sizeof(TapMetaHeaderV1) + 4 * sizeof(int32_t)),
          mh.model_id_len);
      assert(got_mid == "Qwen4-35B-A3B-Test");
    }

    // Drain any earlier IMETs on dgram_fd
    std::vector<uint8_t> drain;
    while (recv_packet(dgram_fd, drain, 5)) {}

    // Emit one Decode step with residuals + exact logit stats -> must trigger:
    //   IMET (kTapMetaGenStart), ITAP, ILOG (matching seq), IXPK (matching seq)
    std::vector<float> taps(4 * 16, 0.0f);
    // Tap[1] (L19) = [3, 4, 0, 0, 0, ...] -> unit = [0.6, 0.8, 0, 0, ...], 100% explained in W_PK!
    taps[1 * 16 + 0] = 3.0f;
    taps[1 * 16 + 1] = 4.0f;
    const float logits[4] = {5.0f, 3.0f, 1.0f, 0.0f};
    const auto lstats = compute_logit_stats_host(logits, 4, 0, 0.65f, true);
    ts.emit_host_f32(taps, TapPhase::Decode, 42, 7, 1, 4, pack_tap_meta(0.65f, true, 0.0f), &lstats);

    // Emit an optional IATN frame as well
    const float attn[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    ts.emit_attn_bands(TapPhase::Decode, 42, 7, 1, 4, attn);

    // Verify BOTH SOCK_SEQPACKET subscribers AND legacy SOCK_DGRAM receive all 5 frames!
    for (int rfd : {sub1, sub2, dgram_fd}) {
      std::vector<uint8_t> p_meta, p_tap, p_log, p_wpk, p_atn;
      assert(recv_packet(rfd, p_meta));
      assert(recv_packet(rfd, p_tap));
      assert(recv_packet(rfd, p_log));
      assert(recv_packet(rfd, p_wpk));
      assert(recv_packet(rfd, p_atn));

      assert(pkt_magic(p_meta) == kMetaMagic);
      TapMetaHeaderV1 mh{};
      std::memcpy(&mh, p_meta.data(), sizeof(mh));
      assert((mh.flags & kTapMetaGenStart) != 0u);

      assert(pkt_magic(p_tap) == kTapMagic);
      TapHeaderV1 th{};
      std::memcpy(&th, p_tap.data(), sizeof(th));
      assert(th.num_taps == 4 && th.hidden_dim == 16 && th.token_id == 42 && th.pos == 7);

      assert(pkt_magic(p_log) == kLogitMagic);
      TapLogitHeaderV1 lh{};
      std::memcpy(&lh, p_log.data(), sizeof(lh));
      assert(lh.seq == th.seq && lh.token_id == 42 && lh.pos == 7);
      assert(std::abs(lh.entropy_nats - lstats.entropy_nats) < 1e-5f);
      assert(std::abs(lh.top1_prob - lstats.top1_prob) < 1e-5f);
      assert(std::abs(lh.top2_margin - lstats.top2_margin) < 1e-5f);
      assert(std::abs(lh.eff_temp - 0.65f) < 1e-5f);
      assert((lh.flags & kTapLogitInThinking) != 0u);

      assert(pkt_magic(p_wpk) == kWpkMagic);
      TapWpkHeaderV1 wh{};
      std::memcpy(&wh, p_wpk.data(), sizeof(wh));
      assert(wh.seq == th.seq && wh.token_id == 42 && wh.pos == 7);
      assert(wh.k_dim == 4 && wh.source_tap_index == 1 && wh.source_layer == 19);
      assert(std::abs(wh.brane_explained_var - 1.0f) < 1e-4f);
      assert(wh.out_of_brane_ratio < 1e-3f);
      const auto* z = reinterpret_cast<const float*>(p_wpk.data() + sizeof(TapWpkHeaderV1));
      assert(std::abs(z[0] - 0.6f) < 1e-4f);
      assert(std::abs(z[1] - 0.8f) < 1e-4f);

      assert(pkt_magic(p_atn) == kAttnMagic);
      TapAttnHeaderV1 ah{};
      std::memcpy(&ah, p_atn.data(), sizeof(ah));
      assert(ah.seq == th.seq && ah.num_layers == 1 && ah.num_bands == 4);
    }

    // Disconnect sub1 and verify sub2 continues receiving cleanly and subscriber count drops to 1
    ::close(sub1);
    ts.emit_idle(8);
    std::vector<uint8_t> p_idle;
    assert(recv_packet(sub2, p_idle));
    assert(pkt_magic(p_idle) == kTapMagic);
    assert(ts.subscriber_count() == 1);

    ::close(sub2);
  }
  ::close(dgram_fd);
  ::unlink(dgram_path.c_str());
  std::cout << "[PASS] test_unified_tap_pub_sub_and_frames\n";
}

class TinyTapMockBackend : public ModelBackend {
 public:
  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = "tiny";
    mi.family = "tiny_family";
    mi.display_name = "Tiny";
    mi.model_id = "tiny-7b-test";
    mi.num_layers = 12;
    mi.hidden_dim = 32;
    mi.vocab_size = 1000;
    mi.default_tap_layers = {2, 5, 8, 11};
    mi.tap_labels = {"L2", "L5", "L8", "L11"};
    return mi;
  }
  BudgetReport plan_budget(const ProfileConfig&, const HardwareInventory&) const override {
    return {};
  }
  void load(const ProfileConfig&, const HardwareInventory&, ProgressCb) override { loaded_ = true; }
  void unload() override { loaded_ = false; }
  bool is_loaded() const override { return loaded_; }
  TelemetrySnapshot telemetry() const override { return {}; }
  GenerateStats generate(const Prompt&, const GenerateParams&, const TokenCallback&,
                         std::atomic<bool>&) override {
    return {};
  }
  DecisionResult eval_decisions(const DecisionRequest&) override { return {}; }
  double eval_nll(std::span<const int32_t>) override { return 0.0; }
  ResidualBatch extract_residuals(const ResidualExtractReq&) override { return {}; }
  SelfIEResult decode_peak(const SelfIEReq&) override { return {}; }
  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_sculpt_locks(const std::vector<SculptLockSpec>&) override {}
  BranchSteerResult branch_steer(const BranchSteerReq&) override { return {}; }
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}
  LogitLensResult run_logit_lens(const LogitLensReq&) override { return {}; }
  JacobianLensResult run_jacobian_lens(const JacobianLensReq&) override { return {}; }

 private:
  bool loaded_ = false;
};

void test_coordinator_publishes_imet_on_load_unload() {
  const std::string tag = std::to_string(::getpid());
  const std::string dgram_path = "/tmp/autobrane-utest-coord-dgram-" + tag + ".sock";
  const std::string pub_path = "/tmp/autobrane-utest-coord-pub-" + tag + ".sock";

  AutobraneConfig cfg;
  cfg.unload_settle_seconds = 0.0;
  ProfileConfig pc;
  pc.id = "tiny";
  pc.family = "tiny_family";
  cfg.models.push_back(pc);

  HardwareInventory hw;
  TapStreamer ts(dgram_path, 0, 4, pub_path);
  VRAMCoordinator coord(cfg, hw);
  coord.set_tap_streamer(&ts);
  coord.register_backend("tiny", std::make_unique<TinyTapMockBackend>());

  const int sub = connect_seqpacket(pub_path);
  std::vector<uint8_t> init_pkt;
  assert(recv_packet(sub, init_pkt));
  assert(pkt_magic(init_pkt) == kMetaMagic);
  {
    TapMetaHeaderV1 mh{};
    std::memcpy(&mh, init_pkt.data(), sizeof(mh));
    assert((mh.flags & kTapMetaLoaded) == 0u);
  }

  coord.ensure_loaded("tiny", "unit_test");
  std::vector<uint8_t> load_pkt;
  assert(recv_packet(sub, load_pkt));
  assert(pkt_magic(load_pkt) == kMetaMagic);
  {
    TapMetaHeaderV1 mh{};
    std::memcpy(&mh, load_pkt.data(), sizeof(mh));
    assert((mh.flags & kTapMetaLoaded) != 0u);
    assert(mh.num_layers == 12 && mh.hidden_dim == 32 && mh.num_taps == 4);
    const std::string got_mid(
        reinterpret_cast<const char*>(load_pkt.data() + sizeof(TapMetaHeaderV1) + 4 * sizeof(int32_t)),
        mh.model_id_len);
    assert(got_mid == "tiny-7b-test");
  }

  coord.unload_all("unit_test");
  std::vector<uint8_t> unload_pkt;
  assert(recv_packet(sub, unload_pkt));
  assert(pkt_magic(unload_pkt) == kMetaMagic);
  {
    TapMetaHeaderV1 mh{};
    std::memcpy(&mh, unload_pkt.data(), sizeof(mh));
    assert((mh.flags & kTapMetaLoaded) == 0u);
    assert(mh.hidden_dim == 0);
  }

  ::close(sub);
  std::cout << "[PASS] test_coordinator_publishes_imet_on_load_unload\n";
}

}  // namespace

int main() {
  test_logit_stats_math();
  test_unified_tap_pub_sub_and_frames();
  test_coordinator_publishes_imet_on_load_unload();
  std::cout << "All unified tap tests passed!\n";
  return 0;
}
