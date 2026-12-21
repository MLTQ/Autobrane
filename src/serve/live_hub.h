#pragma once

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>

namespace autobrane {

struct LiveRunSnapshot {
  int run_id = 0;
  std::string endpoint;
  std::string model_id;
  std::string prompt_preview;
  std::string reasoning;
  std::string content;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double decode_tps = 0.0;
  bool finished = false;
  int64_t started_ms = 0;
};

// Thread-safe SSE hub broadcasting live inference output to the Studio Console & Live Output drawer.
class LiveOutputHub {
 public:
  int begin_run(const std::string& endpoint, const std::string& model_id,
                const std::string& prompt_preview, int prompt_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    LiveRunSnapshot s;
    s.run_id = ++seq_;
    s.endpoint = endpoint;
    s.model_id = model_id;
    s.prompt_preview = prompt_preview.substr(0, 240);
    s.prompt_tokens = prompt_tokens;
    s.started_ms = now_ms();
    current_ = s;
    history_.push_back(s);
    while (history_.size() > 32) history_.pop_front();
    ++version_;
    cv_.notify_all();
    return s.run_id;
  }

  void append_delta(int run_id, const std::string& reasoning_delta,
                    const std::string& content_delta, int gen_tokens, double tps) {
    std::lock_guard<std::mutex> lk(mu_);
    if (current_.run_id != run_id) return;
    current_.reasoning += reasoning_delta;
    current_.content += content_delta;
    current_.generated_tokens = gen_tokens;
    current_.decode_tps = tps;
    if (!history_.empty() && history_.back().run_id == run_id) history_.back() = current_;
    ++version_;
    cv_.notify_all();
  }

  void finish_run(int run_id, double tps) {
    std::lock_guard<std::mutex> lk(mu_);
    if (current_.run_id != run_id) return;
    current_.finished = true;
    current_.decode_tps = tps;
    if (!history_.empty() && history_.back().run_id == run_id) history_.back() = current_;
    ++version_;
    cv_.notify_all();
  }

  nlohmann::json snapshot_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    return {
        {"run_id", current_.run_id},
        {"endpoint", current_.endpoint},
        {"model_id", current_.model_id},
        {"prompt_preview", current_.prompt_preview},
        {"reasoning", current_.reasoning},
        {"content", current_.content},
        {"prompt_tokens", current_.prompt_tokens},
        {"generated_tokens", current_.generated_tokens},
        {"decode_tps", current_.decode_tps},
        {"finished", current_.finished},
        {"version", version_},
    };
  }

  uint64_t wait_update(uint64_t last_ver, int timeout_ms = 500) const {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return version_ != last_ver; });
    return version_;
  }

 private:
  static int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
  }

  mutable std::mutex mu_;
  mutable std::condition_variable cv_;
  int seq_ = 0;
  uint64_t version_ = 0;
  LiveRunSnapshot current_;
  std::deque<LiveRunSnapshot> history_;
};

}  // namespace autobrane
