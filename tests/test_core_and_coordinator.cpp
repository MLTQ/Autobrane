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
  AutobraneServer srv(cfg, hw);
  std::vector<std::string> log;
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
  test_lora_http_api(tmp);
  std::filesystem::remove_all(tmp);
  std::cout << "ALL CORE & COORDINATOR TESTS PASSED\n";
  return 0;
}
