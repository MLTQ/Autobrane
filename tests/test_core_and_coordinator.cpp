#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/decision_api.h"
#include "autobrane/hardware.h"
#include "autobrane/lora.h"
#include "cache/tiered_expert_cache.h"
#include "core/npz_io.h"
#include "core/safetensors.h"
#include "interp/space_builder.h"
#include "serve/hermes_watcher.h"
#include "serve/server.h"
#include "serve/steering_store.h"
#include "serve/vram_coordinator.h"

#include <cuda_runtime.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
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

class MockLoraBackend : public MockBackend, public LoraExtension {
 public:
  MockLoraBackend(std::string id, int H, std::vector<std::string>* log)
      : MockBackend(std::move(id), H, log) {}

  ModelInfo info() const override {
    auto mi = MockBackend::info();
    mi.caps |= kCapLora;
    return mi;
  }

  LoraExtension* lora_ext() override { return this; }

  void load(const ProfileConfig& prof, const HardwareInventory& hw, ProgressCb cb) override {
    MockBackend::load(prof, hw, std::move(cb));
    ++load_count;
    lora_ = LoraStatus{};
    lora_.supported = true;
    if (!prof.lora_path.empty()) {
      LoraLoadSpec sp;
      sp.path = prof.lora_path;
      sp.scale = prof.lora_scale;
      sp.mode = parse_lora_mode(prof.lora_mode);
      sp.dtype = parse_lora_dtype(prof.lora_dtype);
      set_lora(sp);
    }
  }

  void unload() override {
    MockBackend::unload();
    lora_ = LoraStatus{};
    lora_.supported = true;
  }

  TelemetrySnapshot telemetry() const override {
    auto t = MockBackend::telemetry();
    t.lora_loaded = lora_.loaded;
    t.lora_scale = lora_.scale;
    t.lora_name = lora_.name;
    t.lora_mode = lora_.mode;
    t.lora_vram_bytes = lora_.vram_bytes;
    return t;
  }

  LoraStatus lora_status() const override { return lora_; }

  LoraStatus set_lora(const LoraLoadSpec& spec) override {
    lora_ = LoraStatus{};
    lora_.supported = true;
    if (spec.path.empty()) return lora_;
    const auto desc = inspect_lora_adapter(spec.path);
    lora_.loaded = true;
    lora_.scale = spec.scale;
    lora_.active = std::fabs(spec.scale) > 1e-6f;
    lora_.path = spec.path.string();
    lora_.name = desc.name;
    lora_.base_model = desc.base_model;
    lora_.mode = lora_mode_to_string(spec.mode);
    lora_.dtype = lora_dtype_to_string(spec.dtype);
    lora_.rank = desc.rank > 0 ? desc.rank : 64;
    lora_.alpha = desc.alpha > 0.0f ? desc.alpha : 32.0f;
    lora_.peft_scaling = lora_.alpha / static_cast<float>(lora_.rank);
    lora_.live_scale_supported = (spec.mode == LoraMode::Runtime);
    lora_.vram_bytes = (spec.mode == LoraMode::Runtime) ? (780ULL * 1024ULL * 1024ULL) : 0ULL;
    return lora_;
  }

  LoraStatus set_lora_scale(float scale) override {
    if (!lora_.loaded) return lora_;
    if (!lora_.live_scale_supported) {
      throw std::runtime_error("merge mode requires reload to change scale");
    }
    lora_.scale = scale;
    lora_.active = std::fabs(scale) > 1e-6f;
    return lora_;
  }

  LoraStatus clear_lora() override {
    lora_ = LoraStatus{};
    lora_.supported = true;
    return lora_;
  }

  int load_count = 0;

 private:
  LoraStatus lora_{.supported = true};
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
  cfg.hermes.enabled = true;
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

  // Master-port /v1 URLs fall through to provider/model lookup (including provider: autobrane).
  assert(coord.resolve_backend("http://127.0.0.1:8010/v1", "autobrane",
                               "Qwen4-35B-A3B-NVFP4-Abliterated") == "qwen4");
  assert(coord.resolve_backend("http://127.0.0.1:8010", "custom:autobrane",
                               "deepseek-v4.1-flash") == "deepseek");
  assert(!coord.resolve_backend("http://127.0.0.1:8010/v1", "autobrane", "nonexistent")
              .has_value());
  assert(!coord.resolve_backend("http://127.0.0.1:1234/v1", "local",
                                "Qwen4-35B-A3B-NVFP4-Abliterated")
              .has_value());
  assert(!coord.resolve_backend("https://inference-api.nousresearch.com/v1", "nous",
                                "nvidia/nemotron-3-super-120b-a12b")
              .has_value());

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

void test_decision_api_and_auto_think() {
  using namespace autobrane::decision_api;
  std::unordered_map<std::string, int32_t> vocab = {
      {"Yes", 10}, {" Yes", 11}, {"yes", 12}, {" yes", 13}, {"YES", 14}, {" YES", 15},
      {"No", 20},  {" No", 21},  {"no", 22},  {" no", 23},  {"NO", 24},  {" NO", 25},
      {"A", 30},   {" A", 31},   {"B", 32},   {" B", 33},   {"C", 34},   {" C", 35},
      {"D", 36},   {" D", 37},   {"E", 38},   {" E", 39},
  };
  auto enc = [&](const std::string& s) -> std::vector<int32_t> {
    auto it = vocab.find(s);
    if (it != vocab.end()) return {it->second};
    return {1, 2};
  };

  nlohmann::json body = {
      {"input", "All tests passed with 0 B VRAM leaked."},
      {"debias", "pmi"},
      {"return_logits", true},
      {"questions",
       {{{"id", "ship"}, {"type", "yes_no"}, {"prompt", "Ready to ship?"}},
        {{"id", "action"},
         {"type", "choice"},
         {"prompt", "Pick action"},
         {"choices", {"Merge", "Hold", "Revert"}}},
        {{"id", "quality"},
         {"type", "score"},
         {"prompt", "Rate quality"},
         {"levels",
          {{{"label", "Bad"}, {"value", 0.0}},
           {{"label", "OK"}, {"value", 0.5}},
           {{"label", "Great"}, {"value", 1.0}}}}}}},
  };
  const auto parsed = parse_request(body, enc);
  assert(parsed.questions.size() == 3);
  assert(parsed.questions[0].option_token_ids[0].size() == 6);  // Yes + variants
  assert(parsed.questions[1].option_token_ids.size() == 3);

  std::vector<float> logits(64, -5.0f);
  logits[10] = 6.0f;  // "Yes"
  logits[11] = 5.0f;  // " Yes"
  logits[20] = 1.0f;  // "No"
  const auto raw0 = summarize_vocab_logits(logits.data(), 64, parsed.questions[0].option_token_ids);
  std::vector<float> null0 = {2.0f, 1.5f};  // mild Yes prior
  const auto j0 = build_question_result_json(parsed.questions[0], raw0, &null0, 1.0, true);
  assert(j0["answer"].get<bool>() == true);
  assert(j0["probability"].get<double>() > 0.90);
  assert(j0["valid_mass"].get<double>() > 0.90);
  assert(j0.contains("debiased_logits"));

  // Rubric expected value
  std::vector<float> logits2(64, -6.0f);
  logits2[30] = 0.0f;  // A = 0.0
  logits2[32] = 0.0f;  // B = 0.5
  logits2[34] = 4.0f;  // C = 1.0
  const auto raw2 = summarize_vocab_logits(logits2.data(), 64, parsed.questions[2].option_token_ids);
  const auto j2 = build_question_result_json(parsed.questions[2], raw2, nullptr, 1.0, false);
  assert(j2["expected_value"].get<double>() > 0.90);

  // Continuous Auto-Think router
  AutoThinkConfig srv_cfg;
  srv_cfg.enabled = false;
  AutoThinkConfig eff_cfg;
  assert(resolve_auto_think_request(nlohmann::json{{"reasoning_effort", "auto"}}, srv_cfg, eff_cfg));
  assert(!resolve_auto_think_request(nlohmann::json{{"enable_thinking", false}}, AutoThinkConfig{true}, eff_cfg));

  const auto at_q = build_auto_think_question(enc, true);
  std::vector<float> low_l(64, -6.0f);
  low_l[30] = 8.0f;  // A = none (0.0)
  const auto d_low = evaluate_auto_think(
      at_q, summarize_vocab_logits(low_l.data(), 64, at_q.option_token_ids), nullptr, AutoThinkConfig{true}, 1.2);
  assert(!d_low.enable_thinking && d_low.think_budget == 0 && d_low.tier == "none");

  std::vector<float> mid_l(64, -6.0f);
  mid_l[34] = 8.0f;  // C = moderate (0.50)
  const auto d_mid = evaluate_auto_think(
      at_q, summarize_vocab_logits(mid_l.data(), 64, at_q.option_token_ids), nullptr, AutoThinkConfig{true}, 1.5);
  assert(d_mid.enable_thinking && d_mid.think_budget >= 128 && d_mid.think_budget <= 4096 && d_mid.tier == "medium");

  std::vector<float> max_l(64, -6.0f);
  max_l[38] = 8.0f;  // E = maximum (1.0)
  const auto d_max = evaluate_auto_think(
      at_q, summarize_vocab_logits(max_l.data(), 64, at_q.option_token_ids), nullptr, AutoThinkConfig{true}, 1.8);
  assert(d_max.enable_thinking && d_max.think_budget == -1 && d_max.tier == "max");

  std::cout << "[PASS] decision_api_and_auto_think (yes_no/choice/score + PMI + continuous budget)\n";
}

void test_steering_store_and_space_builder(const std::filesystem::path& tmp) {
  // 1. SteeringStore: save, reload, update, reset, delete + Squidling safetensors ingestion
  const auto steer_dir = tmp / "steering";
  SteeringStore store;
  SteeringRecord rec;
  rec.slug = SteeringStore::slugify("Warmth / Empathy");
  assert(rec.slug == "warmth_empathy");
  rec.label = "Warmth";
  rec.opposite = "Cold";
  rec.description = "Kind and warm";
  rec.snr = 4.25;
  rec.strength = 0.75f;
  rec.layer_start = 12;
  rec.layer_end = 28;
  rec.stream_mask = 7;
  rec.direction.assign(128, 0.0f);
  for (int i = 0; i < 128; ++i) rec.direction[i] = static_cast<float>((i % 7) - 3);
  SteeringStore::normalize_unit_rms(rec.direction);
  store.upsert_and_save("test_m", steer_dir, rec);
  assert(std::filesystem::exists(steer_dir / "warmth_empathy.json"));
  assert(store.active_specs("test_m").size() == 1);

  // Reload from disk into a fresh store
  SteeringStore store2;
  store2.load_model_dir("test_m", steer_dir, 40);
  assert(store2.count("test_m") == 1);
  assert(store2.update_slug("test_m", "warmth_empathy", nlohmann::json{{"strength", 1.1}, {"layer_start", 14}}, 40));
  assert(store2.active_specs("test_m").size() == 1);
  store2.reset_model("test_m");
  assert(store2.active_specs("test_m").empty());
  assert(store2.delete_slug("test_m", steer_dir, "warmth_empathy"));
  assert(!std::filesystem::exists(steer_dir / "warmth_empathy.json"));

  // Verify real legacy steering banks if present on disk
  if (const char* home = std::getenv("HOME"); home && *home) {
    const auto legacy_nemo = std::filesystem::path(home) / "Code/LeChatonFat/results/steering";
    if (std::filesystem::exists(legacy_nemo)) {
      SteeringStore legacy;
      legacy.load_model_dir("nemochonk", legacy_nemo, 40);
      assert(legacy.count("nemochonk") >= 10);
    }
    const auto legacy_ink = std::filesystem::path(home) / "Code/Squidling/steering";
    if (std::filesystem::exists(legacy_ink)) {
      SteeringStore legacy_sq;
      legacy_sq.load_model_dir("inkling", legacy_ink, 32);
      assert(legacy_sq.count("inkling") >= 5);
    }
  }
  std::cout << "[PASS] steering_store (JSON + Squidling safetensors + atomic save/update/delete)\n";

  // 2. Native SpaceBuilder: synthetic [256, 64] readout -> SSPC v1 binary validation
  const uint32_t V = 256, H = 64;
  std::vector<float> W(static_cast<std::size_t>(V) * H, 0.0f);
  std::vector<std::string> toks(V);
  for (uint32_t i = 0; i < V; ++i) {
    const int cluster = static_cast<int>(i % 8);
    for (uint32_t h = 0; h < H; ++h) {
      const float base = (static_cast<int>(h % 8) == cluster) ? 2.5f : 0.1f;
      W[static_cast<std::size_t>(i) * H + h] = base + 0.05f * std::sin(static_cast<float>(i * 13 + h));
    }
    if (cluster == 0) toks[i] = "alpha" + std::to_string(i);
    else if (cluster == 1) toks[i] = "fn_" + std::to_string(i);
    else if (cluster == 2) toks[i] = std::to_string(i);
    else if (cluster == 3) toks[i] = "<|spec_" + std::to_string(i) + "|>";
    else toks[i] = "token" + std::to_string(i);
  }
  SpaceBuildConfig sc;
  sc.output_path = tmp / "synthetic-space.bin";
  sc.pca_dim = 24;
  sc.k_nn = 15;
  sc.num_regions = 8;
  sc.umap_epochs = 25;
  const auto st = build_space_pack_from_matrix(W, V, H, toks, sc);
  assert(st.vocab_size == V && st.hidden_dim == H && st.num_regions == 8);
  assert(std::filesystem::exists(sc.output_path));

  // Verify SSPC v1 header byte-for-byte
  std::ifstream ifs(sc.output_path, std::ios::binary);
  char magic[4] = {};
  uint32_t hdr[7] = {};
  ifs.read(magic, 4);
  ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  assert(std::memcmp(magic, "SSPC", 4) == 0);
  assert(hdr[0] == 1u);
  assert(hdr[1] == V);
  assert(hdr[2] == 15u);
  assert(hdr[3] == 19u);
  assert(hdr[4] == 8u);
  assert(hdr[5] > 0u && hdr[6] > 0u);
  std::cout << "[PASS] space_builder (native C++/CUDA SSPC v1 binary pack round-trip)\n";
}

void test_lora_http_api(const std::filesystem::path& tmp) {
  // Create a synthetic PEFT adapter directory in tmp/loras/inkling-2-mini-4chan-anon-graft
  const auto lora_root = tmp / "loras";
  const auto adapter_dir = lora_root / "inkling-2-mini-4chan-anon-graft";
  std::filesystem::create_directories(adapter_dir);
  {
    std::ofstream ofs(adapter_dir / "adapter_config.json");
    ofs << R"({"peft_type":"LORA","base_model_name_or_path":"thinkingmachines/Inkling-2-Mini","r":64,"lora_alpha":32,"use_rslora":false})";
  }
  {
    std::vector<float> dummy(64, 0.1f);
    SafetensorsWriter sw;
    sw.add_tensor("language_model.layers.0.attn.wq_du.lora_A.weight", "F32", {8, 8},
                  std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(dummy.data()),
                                           dummy.size() * sizeof(float)));
    sw.write_atomic(adapter_dir / "adapter_model.safetensors");
  }

  auto cfg = build_default_config();
  cfg.host = "127.0.0.1";
  cfg.port = 18417;
  cfg.data_dir = tmp / "srv_data";
  cfg.state_dir = tmp / "srv_state";
  cfg.lora_dir = lora_root;
  cfg.start_unloaded = true;
  cfg.unload_settle_seconds = 0.0;
  cfg.hermes.enabled = false;
  cfg.hermes.home = tmp / "srv_hermes";
  cfg.tap_socket = (tmp / "test_taps.sock").string();
  std::filesystem::create_directories(cfg.hermes.home);
  for (auto& m : cfg.models) m.legacy_port = 0;

  const auto hw = probe_hardware();
  std::vector<std::string> log;
  AutobraneServer srv(cfg, hw);
  auto ink = std::make_unique<MockLoraBackend>("inkling", 64, &log);
  auto* ink_ptr = ink.get();
  auto muse = std::make_unique<MockBackend>("muse", 64, &log);
  srv.coordinator().register_backend("inkling", std::move(ink));
  srv.coordinator().register_backend("muse", std::move(muse));
  srv.start();

  httplib::Client cli("127.0.0.1", cfg.port);
  cli.set_connection_timeout(2, 0);
  cli.set_read_timeout(5, 0);

  // Wait briefly for listener bind
  bool ready = false;
  for (int i = 0; i < 40; ++i) {
    if (auto r = cli.Get("/status"); r && r->status == 200) {
      ready = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  assert(ready);

  // 1. GET /v1/lora?model=inkling lists our adapter & reports supported=true
  {
    auto r = cli.Get("/v1/lora?model=inkling");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["ok"].get<bool>() == true);
    assert(j["supported"].get<bool>() == true);
    assert(j["lora_dir"].get<std::string>() == lora_root.string());
    assert(j["available"].size() == 1);
    assert(j["available"][0]["id"].get<std::string>() == "inkling-2-mini-4chan-anon-graft");
    assert(j["available"][0]["compatible"].get<bool>() == true);
  }

  // 2. Non-LoRA backend reports supported=false
  {
    auto r = cli.Get("/v1/lora?model=muse");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["supported"].get<bool>() == false);
  }

  // 3. Stage LoRA while unloaded, then load inkling -> picks up staged LoRA!
  {
    const nlohmann::json req = {
        {"model", "inkling"},
        {"path", adapter_dir.string()},
        {"scale", 1.25},
        {"mode", "runtime"},
        {"dtype", "auto"},
        {"save_config", false},
    };
    auto r = cli.Post("/v1/lora/load", req.dump(), "application/json");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["applied_live"].get<bool>() == false);
    assert(j["configured"]["path"].get<std::string>() == adapter_dir.string());
  }
  {
    auto r = cli.Post("/v1/load", R"({"model":"inkling"})", "application/json");
    assert(r && r->status == 200);
    assert(ink_ptr->load_count == 1);
    assert(ink_ptr->lora_status().loaded == true);
    assert(std::fabs(ink_ptr->lora_status().scale - 1.25f) < 1e-4f);
  }

  // 4. Live scale update while loaded -> applied_live=true without reload
  {
    auto r = cli.Post("/v1/lora/scale", R"({"model":"inkling","scale":-0.5,"save_config":false})", "application/json");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["applied_live"].get<bool>() == true);
    assert(std::fabs(j["active"]["scale"].get<float>() - (-0.5f)) < 1e-4f);
    assert(ink_ptr->load_count == 1);
  }

  // 5. /status includes telemetry lora_* fields and backend lora status block
  {
    auto r = cli.Get("/status");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    const auto& bk = j["backends"]["inkling"];
    assert(bk["lora_supported"].get<bool>() == true);
    assert(bk["lora"]["loaded"].get<bool>() == true);
    const auto& tel = bk["telemetry"];
    assert(tel["lora_loaded"].get<bool>() == true);
    assert(std::fabs(tel["lora_scale"].get<float>() - (-0.5f)) < 1e-4f);
    assert(tel["lora_mode"].get<std::string>() == "runtime");
  }

  // 6. Live unload clears LoRA with zero reload
  {
    auto r = cli.Post("/v1/lora/unload", R"({"model":"inkling","save_config":false})", "application/json");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["applied_live"].get<bool>() == true);
    assert(j["active"]["loaded"].get<bool>() == false);
    assert(ink_ptr->load_count == 1);
  }

  // 7. Merge mode request while loaded triggers reload with 0 B extra VRAM
  {
    const nlohmann::json req = {
        {"model", "inkling"},
        {"path", adapter_dir.string()},
        {"scale", 1.0},
        {"mode", "merge"},
        {"reload", true},
        {"save_config", false},
    };
    auto r = cli.Post("/v1/lora/load", req.dump(), "application/json");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["reloaded"].get<bool>() == true);
    assert(j["active"]["mode"].get<std::string>() == "merge");
    assert(j["active"]["vram_bytes"].get<std::uint64_t>() == 0ULL);
    assert(j["active"]["live_scale_supported"].get<bool>() == false);
    assert(ink_ptr->load_count == 2);
  }

  srv.stop();
  std::cout << "[PASS] lora_http_api (/v1/lora, /v1/lora/load, /v1/lora/scale, /v1/lora/unload, /status)\n";
}

}  // namespace

void test_steering_import_export(const std::filesystem::path& tmp) {
  const auto qw_dir = tmp / "qwunner_vectors";
  const auto qw_state = tmp / "qwunner_state.json";
  const auto lc_dir = tmp / "lechaton_repo" / "results" / "steering";
  const auto lc_model_dir = tmp / "lechaton_repo" / "models" / "NemoChonk";
  const auto lc_state = tmp / "lechaton_state.json";
  const auto ab_qwen_dir = tmp / "autobrane_qwen4";
  const auto ab_nemo_dir = tmp / "autobrane_nemochonk";
  std::filesystem::create_directories(qw_dir);
  std::filesystem::create_directories(lc_dir);
  std::filesystem::create_directories(lc_model_dir);

  // 1. Legacy runner discovery + repo-local LeChatonFat inference
  {
    const auto runners = SteeringStore::discover_legacy_runners({{"nemochonk", lc_model_dir}});
    bool saw_qw = false, saw_lc = false;
    for (const auto& r : runners) {
      if (r.id == "qwunner") {
        saw_qw = true;
        assert(r.default_model == "qwen4");
      } else if (r.id == "lechatonfat") {
        saw_lc = true;
        assert(r.default_model == "nemochonk");
        assert(r.vectors_dir == lc_dir);
      }
    }
    assert(saw_qw && saw_lc);
    LegacyRunnerInfo found;
    assert(SteeringStore::find_legacy_runner("LeChaton", found, {{"nemochonk", lc_model_dir}}));
    assert(found.id == "lechatonfat");
    assert(SteeringStore::find_legacy_runner("QWUNNER", found));
    assert(found.id == "qwunner");
  }

  // 2. Seed Qwunner-style vectors (single-layer + multi-layer) and affect_state.json
  {
    nlohmann::json v1 = {
        {"slug", "wistful"},
        {"label", "Wistful"},
        {"opposite", "Present"},
        {"description", "Nostalgic tone"},
        {"snr", 2.4},
        {"strength", 0.0},
        {"layer_start", 14},
        {"layer_end", 28},
        {"stream_mask", 15},
        {"rms_distributed", false},
        {"vector", {0.5f, -0.5f, 1.0f, -1.0f}},
    };
    std::ofstream(qw_dir / "wistful.json") << v1.dump();

    nlohmann::json v2 = {
        {"slug", "k_vector_gdn"},
        {"label", "K Vector"},
        {"opposite", "Baseline"},
        {"snr", 0.5},
        {"strength", 0.0},
        {"layer_start", 22},
        {"layer_end", 38},
        {"stream_mask", 15},
        {"rms_distributed", true},
        {"vector", std::vector<float>(16, 0.25f)},
    };
    std::ofstream(qw_dir / "k_vector_gdn.json") << v2.dump();

    nlohmann::json st = {
        {"wistful", {{"layer_start", 18}, {"layer_end", 27}, {"stream_mask", 15}, {"strength", 0.35}}},
    };
    std::ofstream(qw_state) << st.dump();
  }

  SteeringStore store;
  AffectImportOptions imp_opts;
  imp_opts.state_path = qw_state;
  imp_opts.include_state = true;
  imp_opts.apply_strengths = false;
  imp_opts.default_num_layers = 40;

  const auto imp = store.import_from_path("qwen4", ab_qwen_dir, qw_dir, imp_opts);
  assert(imp.imported_slugs.size() == 2);
  assert(imp.skipped_slugs.empty());
  assert(store.count("qwen4") == 2);
  assert(std::filesystem::exists(ab_qwen_dir / "wistful.json"));
  assert(std::filesystem::exists(ab_qwen_dir / "k_vector_gdn.json"));

  // Verify affect_state.json layer bounds overlaid, while strength stayed neutral (apply_strengths=false)
  const auto qlist = store.list_json("qwen4", true);
  bool checked_wistful = false, checked_kv = false;
  for (const auto& item : qlist) {
    if (item["slug"] == "wistful") {
      assert(item["layer_start"] == 18);
      assert(item["layer_end"] == 27);
      assert(item["stream_mask"] == 15);
      assert(std::abs(item["strength"].get<double>()) < 1e-6);
      assert(item["vector"].size() == 4);
      checked_wistful = true;
    } else if (item["slug"] == "k_vector_gdn") {
      assert(item["vector"].size() == 16);
      checked_kv = true;
    }
  }
  assert(checked_wistful && checked_kv);

  // 3. Re-import with overwrite=false skips existing slugs
  imp_opts.overwrite = false;
  const auto imp2 = store.import_from_path("qwen4", ab_qwen_dir, qw_dir, imp_opts);
  assert(imp2.imported_slugs.empty());
  assert(imp2.skipped_slugs.size() == 2);

  // 4. Export from Autobrane to LeChatonFat dir + merge affect_state.json without clobbering unrelated keys
  {
    nlohmann::json existing_state = {
        {"unrelated_affect", {{"layer_start", 10}, {"layer_end", 20}, {"stream_mask", 7}, {"strength", 0.2}}},
    };
    std::ofstream(lc_state) << existing_state.dump();
  }
  AffectExportOptions exp_opts;
  exp_opts.slugs = {"wistful"};
  exp_opts.state_path = lc_state;
  exp_opts.write_state = true;
  const auto exp = store.export_to_dir("qwen4", lc_dir, exp_opts);
  assert(exp.exported_slugs.size() == 1);
  assert(exp.exported_slugs[0] == "wistful");
  assert(std::filesystem::exists(lc_dir / "wistful.json"));
  {
    std::ifstream ifs(lc_state);
    const auto merged = nlohmann::json::parse(ifs);
    assert(merged.contains("unrelated_affect"));
    assert(merged.contains("wistful"));
    assert(merged["wistful"]["layer_start"] == 18);
  }

  // 5. Portable bundle export + re-import roundtrip into another model bank
  const auto bundle_path = tmp / "qwen4_bundle.json";
  AffectExportOptions b_opts;
  b_opts.single_file_bundle = true;
  const auto bexp = store.export_to_file("qwen4", bundle_path, b_opts);
  assert(bexp.exported_slugs.size() == 2);
  assert(std::filesystem::exists(bundle_path));

  AffectImportOptions b_imp;
  const auto roundtrip = store.import_from_path("nemochonk", ab_nemo_dir, bundle_path, b_imp);
  assert(roundtrip.imported_slugs.size() == 2);
  assert(store.count("nemochonk") == 2);
}

void test_tool_calls_http_api(const std::filesystem::path& tmp) {
  class MockToolBackend : public MockBackend {
   public:
    MockToolBackend(std::string id, int H, std::vector<std::string>* log)
        : MockBackend(std::move(id), H, log) {}

    bool stream_deltas = true;
    std::string last_tools_json;
    SamplingParams last_sampling;

    GenerateStats generate(const Prompt& prompt, const GenerateParams& gp,
                           const TokenCallback& on_tokens,
                           std::atomic<bool>&) override {
      last_tools_json = prompt.tools_json;
      last_sampling = gp.sampling;
      ToolCall tc;
      tc.index = 0;
      tc.id = "call_mock_0";
      tc.name = "queue_clip";
      tc.arguments = R"({"title":"Arrival","duration":12})";

      if (on_tokens) {
        TokenDelta r;
        r.token_id = 1;
        r.reasoning_text = "Calling queue_clip.";
        r.is_thinking = true;
        on_tokens(r);
        if (stream_deltas) {
          TokenDelta td;
          td.token_id = 2;
          td.tool_calls.push_back(tc);
          on_tokens(td);
        }
      }

      GenerateStats st;
      st.prompt_tokens = 12;
      st.generated_tokens = 8;
      st.full_reasoning = "Calling queue_clip.";
      st.full_text = "";
      st.tool_calls.push_back(tc);
      st.finish_reason = "tool_calls";
      return st;
    }
  };

  auto cfg = build_default_config();
  cfg.host = "127.0.0.1";
  cfg.port = 18418;
  cfg.data_dir = tmp / "tc_data";
  cfg.state_dir = tmp / "tc_state";
  cfg.start_unloaded = false;
  cfg.unload_settle_seconds = 0.0;
  cfg.hermes.enabled = false;
  cfg.hermes.home = tmp / "tc_hermes";
  cfg.tap_socket = (tmp / "tc_taps.sock").string();
  std::filesystem::create_directories(cfg.hermes.home);
  for (auto& m : cfg.models) m.legacy_port = 0;

  const auto hw = probe_hardware();
  std::vector<std::string> log;
  AutobraneServer srv(cfg, hw);
  auto q4 = std::make_unique<MockToolBackend>("qwen4", 64, &log);
  auto* q4_ptr = q4.get();
  srv.coordinator().register_backend("qwen4", std::move(q4));
  srv.start();

  httplib::Client cli("127.0.0.1", cfg.port);
  cli.set_connection_timeout(2, 0);
  cli.set_read_timeout(5, 0);

  // 1. Non-streaming OpenAI /v1/chat/completions
  {
    const nlohmann::json req = {
        {"model", "qwen4"},
        {"load", true},
        {"stream", false},
        {"messages", {{{"role", "user"}, {"content", "Queue Arrival"}}}},
        {"tools",
         {{{"type", "function"},
           {"function",
            {{"name", "queue_clip"},
             {"description", "Queue a clip"},
             {"parameters",
              {{"type", "object"},
               {"properties", {{"title", {{"type", "string"}}}}}}}}}}}},
    };
    auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["choices"].size() == 1);
    assert(j["choices"][0]["finish_reason"] == "tool_calls");
    assert(j["choices"][0]["message"]["content"].is_null());
    assert(j["choices"][0]["message"]["reasoning_content"] == "Calling queue_clip.");
    assert(j["choices"][0]["message"]["tool_calls"].is_array());
    assert(j["choices"][0]["message"]["tool_calls"].size() == 1);
    const auto& tc = j["choices"][0]["message"]["tool_calls"][0];
    assert(tc["id"] == "call_mock_0");
    assert(tc["type"] == "function");
    assert(tc["function"]["name"] == "queue_clip");
    assert(nlohmann::json::parse(tc["function"]["arguments"].get<std::string>())["title"] == "Arrival");
    assert(!q4_ptr->last_tools_json.empty());
  }

  // 2. Streaming OpenAI /v1/chat/completions (both streamed-delta and fallback modes)
  for (bool stream_deltas : {true, false}) {
    q4_ptr->stream_deltas = stream_deltas;
    const nlohmann::json req = {
        {"model", "qwen4"},
        {"load", true},
        {"stream", true},
        {"messages", {{{"role", "user"}, {"content", "Queue Arrival"}}}},
        {"tools", {{{"type", "function"}, {"function", {{"name", "queue_clip"}}}}}},
    };
    auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    assert(r && r->status == 200);
    bool saw_tc_delta = false;
    bool saw_finish_tool_calls = false;
    bool saw_done = false;
    std::istringstream iss(r->body);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      const std::string payload = line.substr(6);
      if (payload == "[DONE]") {
        saw_done = true;
        continue;
      }
      const auto chunk = nlohmann::json::parse(payload);
      if (chunk.contains("choices") && !chunk["choices"].empty()) {
        const auto& c0 = chunk["choices"][0];
        if (c0.contains("delta") && c0["delta"].contains("tool_calls")) {
          const auto& tc0 = c0["delta"]["tool_calls"][0];
          assert(tc0["index"] == 0);
          assert(tc0["id"] == "call_mock_0");
          assert(tc0["type"] == "function");
          assert(tc0["function"]["name"] == "queue_clip");
          assert(nlohmann::json::parse(tc0["function"]["arguments"].get<std::string>())["duration"] == 12);
          saw_tc_delta = true;
        }
        if (c0.contains("finish_reason") && c0["finish_reason"] == "tool_calls") {
          saw_finish_tool_calls = true;
        }
      }
    }
    assert(saw_tc_delta);
    assert(saw_finish_tool_calls);
    assert(saw_done);
  }

  // 3. Anthropic /v1/messages with Anthropic input_schema tools -> tool_use response
  {
    q4_ptr->last_tools_json.clear();
    const nlohmann::json req = {
        {"model", "qwen4"},
        {"load", true},
        {"messages", {{{"role", "user"}, {"content", "Queue Arrival"}}}},
        {"tools",
         {{{"name", "queue_clip"},
           {"description", "Queue a clip"},
           {"input_schema",
            {{"type", "object"},
             {"properties", {{"title", {{"type", "string"}}}}}}}}}},
    };
    auto r = cli.Post("/v1/messages", req.dump(), "application/json");
    assert(r && r->status == 200);
    const auto j = nlohmann::json::parse(r->body);
    assert(j["stop_reason"] == "tool_use");
    bool saw_tool_use = false;
    for (const auto& blk : j["content"]) {
      if (blk["type"] == "tool_use") {
        assert(blk["id"] == "call_mock_0");
        assert(blk["name"] == "queue_clip");
        assert(blk["input"]["title"] == "Arrival");
        saw_tool_use = true;
      }
    }
    assert(saw_tool_use);
    const auto norm_tools = nlohmann::json::parse(q4_ptr->last_tools_json);
    assert(norm_tools.is_array() && norm_tools[0]["type"] == "function");
    assert(norm_tools[0]["function"]["name"] == "queue_clip");
    assert(norm_tools[0]["function"]["parameters"]["type"] == "object");
  }

  // 4. Server-wide Dynamic Temperature override (/v1/dyn_temp) overrides API request temperatures
  {
    // Off by default -> respects caller temperature
    const nlohmann::json req_off = {
        {"model", "qwen4"},
        {"temperature", 0.33},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
    };
    auto r0 = cli.Post("/v1/chat/completions", req_off.dump(), "application/json");
    assert(r0 && r0->status == 200);
    assert(!q4_ptr->last_sampling.dyn_temp);
    assert(std::abs(q4_ptr->last_sampling.temperature - 0.33f) < 1e-4f);

    // Enable server-wide Dyn Temp override via POST /v1/dyn_temp
    const nlohmann::json dt_patch = {
        {"enabled", true},
        {"temperature", 0.85},
        {"thinking_temperature", 1.05},
        {"dyn_temp_min", 0.12},
        {"dyn_temp_h_lo", 0.20},
        {"dyn_temp_h_hi", 2.10},
        {"dyn_temp_v_damp", 0.35},
        {"dyn_temp_answer_only", true},
        {"thermal_kick", true},
    };
    auto r_set = cli.Post("/v1/dyn_temp", dt_patch.dump(), "application/json");
    assert(r_set && r_set->status == 200);
    const auto j_set = nlohmann::json::parse(r_set->body);
    assert(j_set["ok"] == true && j_set["enabled"] == true);
    assert(std::filesystem::exists(cfg.state_dir / "dyn_temp.json"));

    // Incoming OpenAI request tries to force temperature=0.0 and dyn_temp=false -> OVERRIDDEN!
    const nlohmann::json req_override = {
        {"model", "qwen4"},
        {"temperature", 0.0},
        {"dyn_temp", false},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
    };
    auto r1 = cli.Post("/v1/chat/completions", req_override.dump(), "application/json");
    assert(r1 && r1->status == 200);
    assert(q4_ptr->last_sampling.dyn_temp == true);
    assert(std::abs(q4_ptr->last_sampling.temperature - 0.85f) < 1e-4f);
    assert(std::abs(q4_ptr->last_sampling.thinking_temperature - 1.05f) < 1e-4f);
    assert(std::abs(q4_ptr->last_sampling.dyn_temp_min - 0.12f) < 1e-4f);
    assert(std::abs(q4_ptr->last_sampling.dyn_temp_h_lo - 0.20f) < 1e-4f);
    assert(std::abs(q4_ptr->last_sampling.dyn_temp_h_hi - 2.10f) < 1e-4f);
    assert(std::abs(q4_ptr->last_sampling.dyn_temp_v_damp - 0.35f) < 1e-4f);
    assert(q4_ptr->last_sampling.dyn_temp_answer_only == true);
    assert(q4_ptr->last_sampling.thermal_kick == true);

    // Incoming Anthropic /v1/messages with temperature=1.4 -> ALSO OVERRIDDEN!
    const nlohmann::json msg_override = {
        {"model", "qwen4"},
        {"temperature", 1.4},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
    };
    auto r2 = cli.Post("/v1/messages", msg_override.dump(), "application/json");
    assert(r2 && r2->status == 200);
    assert(q4_ptr->last_sampling.dyn_temp == true);
    assert(std::abs(q4_ptr->last_sampling.temperature - 0.85f) < 1e-4f);

    // Disable -> returns control to incoming request
    auto r_off = cli.Post("/v1/dyn_temp", R"({"enabled":false})", "application/json");
    assert(r_off && r_off->status == 200);
    auto r3 = cli.Post("/v1/chat/completions", req_off.dump(), "application/json");
    assert(r3 && r3->status == 200);
    assert(!q4_ptr->last_sampling.dyn_temp);
    assert(std::abs(q4_ptr->last_sampling.temperature - 0.33f) < 1e-4f);
  }

  srv.stop();
  std::cout << "[PASS] tool_calls_http_api + dyn_temp_override\n";
}

int main() {
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_core";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);
  test_hardware_probe();
  test_safetensors_and_npz(tmp);
  test_vram_coordinator_and_hermes(tmp);
  test_tiered_expert_cache(tmp);
  test_decision_api_and_auto_think();
  test_steering_store_and_space_builder(tmp);
  test_steering_import_export(tmp);
  test_lora_http_api(tmp);
  test_tool_calls_http_api(tmp);
  std::filesystem::remove_all(tmp);
  std::cout << "ALL CORE & COORDINATOR TESTS PASSED\n";
  return 0;
}
