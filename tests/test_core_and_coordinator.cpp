#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "cache/tiered_expert_cache.h"
#include "core/npz_io.h"
#include "core/safetensors.h"
#include "serve/hermes_watcher.h"
#include "serve/vram_coordinator.h"

#include <cuda_runtime.h>
#include <sqlite3.h>

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace autobrane;

namespace {

class MockBackend : public ModelBackend {
 public:
  MockBackend(std::string id, int H, std::vector<std::string>* log)
      : id_(std::move(id)), H_(H), log_(log) {}

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = id_;
    mi.family = id_;
    mi.display_name = id_;
    mi.model_id = id_ + "-model";
    mi.num_layers = 8;
    mi.hidden_dim = H_;
    mi.vocab_size = 32;
    mi.default_tap_layers = {1, 3, 5, 7};
    mi.tap_labels = {"L1", "L3", "L5", "L7"};
    return mi;
  }
  BudgetReport plan_budget(const ProfileConfig&, const HardwareInventory&) const override {
    return BudgetReport{};
  }
  void load(const ProfileConfig&, const HardwareInventory&, ProgressCb) override {
    loaded_ = true;
    if (log_) log_->push_back("load:" + id_);
  }
  void unload() override {
    loaded_ = false;
    if (log_) log_->push_back("unload:" + id_);
  }
  bool is_loaded() const override { return loaded_; }
  TelemetrySnapshot telemetry() const override {
    TelemetrySnapshot t;
    t.loaded = loaded_;
    t.state = loaded_ ? "loaded" : "unloaded";
    t.active_sculpt_lock_count = static_cast<int>(locks_.size());
    return t;
  }
  GenerateStats generate(const Prompt&, const GenerateParams&, const TokenCallback&,
                         std::atomic<bool>&) override {
    return GenerateStats{};
  }
  DecisionResult eval_decisions(const DecisionRequest&) override { return DecisionResult{}; }
  double eval_nll(std::span<const int32_t>) override { return 0.0; }
  ResidualBatch extract_residuals(const ResidualExtractReq&) override { return ResidualBatch{}; }
  SelfIEResult decode_peak(const SelfIEReq&) override { return SelfIEResult{}; }
  void set_steering(const std::vector<SteeringSpec>&) override {}
  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override { locks_ = locks; }
  BranchSteerResult branch_steer(const BranchSteerReq&) override { return BranchSteerResult{}; }
  void set_lexotomy(const LexotomySpec&) override {}
  void set_tap_streamer(TapStreamer*) override {}
  LogitLensResult run_logit_lens(const LogitLensReq&) override { return LogitLensResult{}; }
  JacobianLensResult run_jacobian_lens(const JacobianLensReq&) override { return JacobianLensResult{}; }

  std::vector<SculptLockSpec> locks_;

 private:
  std::string id_;
  int H_ = 64;
  bool loaded_ = false;
  std::vector<std::string>* log_ = nullptr;
};

void test_hardware_probe() {
  const auto hw = probe_hardware();
  assert(hw.host_ram_total_bytes > 0);
  assert(hw.cpu_threads >= 1);
  assert(hw.has_primary_gpu());
  assert(hw.primary() != nullptr);
  assert(hw.primary()->total_vram_bytes > 0);
  std::cout << "[PASS] hardware_probe (primary=" << hw.primary_device
            << ", sidecar=" << hw.sidecar_device << ", gpus=" << hw.gpus.size() << ")\n";
}

void test_safetensors_and_npz(const std::filesystem::path& tmp) {
  // Safetensors round-trip
  std::vector<float> vals = {1.0f, -2.5f, 3.25f, 4.5f, 5.0f, -6.0f};
  SafetensorsWriter w;
  w.set_metadata("engine", "autobrane");
  w.add_tensor("test.weight", "F32", {2, 3},
               std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vals.data()),
                                        vals.size() * sizeof(float)));
  const auto sf_path = tmp / "model.safetensors";
  w.write_atomic(sf_path);
  auto sf = SafetensorsFile::open(sf_path);
  const auto* t = sf.find("test.weight");
  assert(t != nullptr && t->shape.size() == 2 && t->shape[0] == 2 && t->shape[1] == 3);
  assert(sf.metadata().at("engine") == "autobrane");
  float out[6] = {};
  std::memcpy(out, t->ptr, sizeof(out));
  for (int i = 0; i < 6; ++i) assert(out[i] == vals[i]);

  // Native NPZ store + deflate round-trip
  std::unordered_map<std::string, NpyArray> arrs;
  arrs["weights"] = NpyArray::from_f32({2, 3}, vals.data());
  arrs["labels"] = NpyArray::from_strings({"L0", "L1", "L2"});
  for (bool compress : {false, true}) {
    const auto npz_path = tmp / (compress ? "c.npz" : "u.npz");
    save_npz_atomic(arrs, npz_path, compress);
    auto loaded = load_npz(npz_path);
    assert(loaded.count("weights") == 1 && loaded.count("labels") == 1);
    auto f = loaded.at("weights").to_f32();
    assert(f.size() == 6);
    for (int i = 0; i < 6; ++i) assert(std::fabs(f[i] - vals[i]) < 1e-6f);
    auto ls = loaded.at("labels").to_strings();
    assert(ls.size() == 3 && ls[0] == "L0" && ls[2] == "L2");
  }
  std::cout << "[PASS] safetensors_and_npz\n";
}

void test_vram_coordinator_and_hermes(const std::filesystem::path& tmp) {
  auto cfg = build_default_config();
  cfg.unload_settle_seconds = 0.0;
  cfg.hermes.home = tmp / "hermes";
  std::filesystem::create_directories(cfg.hermes.home);

  const auto hw = probe_hardware();
  VRAMCoordinator coord(cfg, hw);
  std::vector<std::string> log;
  auto ma = std::make_unique<MockBackend>("muse", 64, &log);
  auto* ma_ptr = ma.get();
  auto mb = std::make_unique<MockBackend>("nemochonk", 64, &log);
  coord.register_backend("muse", std::move(ma));
  coord.register_backend("nemochonk", std::move(mb));

  // Arm a Xenobrane sculpt lock BEFORE loading muse
  SculptLockSpec lock;
  lock.id = "xeno_pin_1";
  lock.label = "Physics";
  lock.strength = 0.8f;
  lock.origin = "xenobrane:test";
  coord.set_armed_sculpt_locks("muse", {lock}, true);

  // Ensure muse loads and receives the armed lock
  coord.ensure_loaded("muse", "test1");
  assert(coord.active_model_id() == "muse");
  assert(ma_ptr->locks_.size() == 1 && ma_ptr->locks_[0].id == "xeno_pin_1");

  // Swap to nemochonk: muse MUST unload strictly BEFORE nemochonk loads
  coord.ensure_loaded("nemochonk", "test2");
  assert(coord.active_model_id() == "nemochonk");
  assert(log.size() == 3 && log[0] == "load:muse" && log[1] == "unload:muse" &&
         log[2] == "load:nemochonk");

  // Test native C++ HermesSwitchWatcher against temp SQLite DB + YAML
  {
    std::ofstream ofs(cfg.hermes.home / "config.yaml");
    ofs << "model:\n  default: mistralai/NemoChonk-Nano-95B-A7B-Preview\n  provider: lechaton\n";
  }
  sqlite3* db = nullptr;
  assert(sqlite3_open((cfg.hermes.home / "state.db").c_str(), &db) == SQLITE_OK);
  const char* ddl =
      "CREATE TABLE gateway_routing (session_key TEXT PRIMARY KEY, entry_json TEXT);"
      "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, model TEXT, billing_provider TEXT, "
      "billing_base_url TEXT, model_config TEXT, started_at INTEGER, last_activity_at INTEGER);";
  assert(sqlite3_exec(db, ddl, nullptr, nullptr, nullptr) == SQLITE_OK);
  sqlite3_close(db);

  HermesSwitchWatcher watcher(cfg.hermes, coord);
  assert(!watcher.poll_once().has_value());  // Captures baseline

  // Simulate Telegram /model override switching to Mask (legacy port 8018)
  assert(sqlite3_open((cfg.hermes.home / "state.db").c_str(), &db) == SQLITE_OK);
  const char* ins1 =
      "INSERT INTO gateway_routing VALUES ('tg:1', "
      "'{\"model_override\":{\"model\":\"Muse-Glimmer-1.5-30B-INT4\",\"base_url\":\"http://127.0.0.1:8018/v1\"}}');";
  assert(sqlite3_exec(db, ins1, nullptr, nullptr, nullptr) == SQLITE_OK);
  // Also insert an ignored cron session pointing to cloud
  const char* ins_cron =
      "INSERT INTO sessions VALUES ('s_cron', 'cron', 'claude-4', 'anthropic', '', '', 100, 200);";
  assert(sqlite3_exec(db, ins_cron, nullptr, nullptr, nullptr) == SQLITE_OK);
  sqlite3_close(db);

  auto ev1 = watcher.poll_once();
  assert(ev1.has_value() && ev1->target.has_value() && *ev1->target == "muse");

  // Simulate switching to cloud provider -> target == nullopt (unload_all)
  assert(sqlite3_open((cfg.hermes.home / "state.db").c_str(), &db) == SQLITE_OK);
  const char* upd_cloud =
      "UPDATE gateway_routing SET entry_json = "
      "'{\"model_override\":{\"model\":\"claude-opus\",\"provider\":\"anthropic\",\"base_url\":\"https://api.anthropic.com\"}}' "
      "WHERE session_key = 'tg:1';";
  assert(sqlite3_exec(db, upd_cloud, nullptr, nullptr, nullptr) == SQLITE_OK);
  sqlite3_close(db);

  auto ev2 = watcher.poll_once();
  assert(ev2.has_value() && !ev2->target.has_value());

  coord.unload_all("done");
  assert(coord.active_model_id().empty());
  std::cout << "[PASS] vram_coordinator_and_hermes\n";
}

void test_tiered_expert_cache(const std::filesystem::path& tmp) {
  const auto hw = probe_hardware();
  const auto stripe0 = tmp / "nvme0";
  const auto stripe1 = tmp / "nvme1";
  std::filesystem::create_directories(stripe0);
  std::filesystem::create_directories(stripe1);

  const std::size_t stride = 8192;
  std::vector<uint8_t> rec0(stride, 0xA5);
  std::vector<uint8_t> rec1(stride, 0x5A);
  {
    std::ofstream f0(stripe0 / "layer_00.bin", std::ios::binary);
    f0.write(reinterpret_cast<const char*>(rec0.data()), stride);
    std::ofstream f1(stripe1 / "layer_01.bin", std::ios::binary);
    f1.write(reinterpret_cast<const char*>(rec1.data()), stride);
  }

  TieredCacheConfig cfg;
  cfg.primary_device = hw.primary_device;
  cfg.sidecar_device = -1;
  cfg.record_stride = stride;
  cfg.l1_vram_bytes = stride * 4;
  cfg.l1_staging_slots = 2;
  cfg.l2_ram_bytes = stride * 4;
  cfg.use_o_direct = true;
  cfg.admit_on_second_hit = true;
  cfg.stripe_dirs = {stripe0, stripe1};

  TieredExpertCache cache;
  cache.init(cfg, {
                      ExpertSourceRecord{0, 0, stripe0 / "layer_00.bin", 0, stride},
                      ExpertSourceRecord{1, 0, stripe1 / "layer_01.bin", 0, stride},
                  });

  cudaStream_t stream = nullptr;
  cudaSetDevice(hw.primary_device);
  cudaStreamCreate(&stream);

  // First fetch -> L3 NVMe -> L1 staging (TinyLFU 1st hit)
  auto h1 = cache.fetch(0, 0, stream);
  assert(h1.residence == ExpertResidence::L1_Staging && !h1.from_l1_hit);
  // Second fetch -> L2 hit -> promoted to L1 cache
  auto h2 = cache.fetch(0, 0, stream);
  assert(h2.residence == ExpertResidence::L1_Cache && h2.from_l2_hit);
  // Third fetch -> L1 hit!
  auto h3 = cache.fetch(0, 0, stream);
  assert(h3.residence == ExpertResidence::L1_Cache && h3.from_l1_hit);

  // Verify bytes on GPU match 0xA5
  std::vector<uint8_t> back(stride, 0);
  cudaMemcpyAsync(back.data(), h3.device_ptr, stride, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  assert(back[0] == 0xA5 && back[stride - 1] == 0xA5);

  // Verify striped layer 1 read
  auto h4 = cache.fetch(1, 0, stream);
  cudaMemcpyAsync(back.data(), h4.device_ptr, stride, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  assert(back[0] == 0x5A && back[stride - 1] == 0x5A);

  cudaStreamDestroy(stream);
  cache.release();
  std::cout << "[PASS] tiered_expert_cache (L1/L2/L3 + TinyLFU + striped O_DIRECT)\n";
}

}  // namespace

int main() {
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_core";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);
  test_hardware_probe();
  test_safetensors_and_npz(tmp);
  test_vram_coordinator_and_hermes(tmp);
  test_tiered_expert_cache(tmp);
  std::filesystem::remove_all(tmp);
  std::cout << "ALL CORE & COORDINATOR TESTS PASSED\n";
  return 0;
}
