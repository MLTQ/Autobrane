#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

namespace autobrane {

struct LiveTokenPpl {
  int32_t token_id = -1;
  std::string text;
  float logprob = 0.0f;
  float ppl = 1.0f;
  bool has_logprob = false;
  bool is_thinking = false;
};

struct LiveRunSnapshot {
  int run_id = 0;
  std::string endpoint;
  std::string model_key;
  std::string model_id;
  std::string prompt_preview;
  std::string reasoning;
  std::string content;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double decode_tps = 0.0;
  bool finished = false;
  int64_t started_ms = 0;

  // Per-token perplexity history for the entire latest output (capped at 1000 latest emitted tokens)
  std::deque<LiveTokenPpl> token_ppls;
  double sum_nll = 0.0;
  int nll_count = 0;
  double max_ppl = 1.0;
  double last_ppl = 1.0;
};

// Thread-safe live hub broadcasting real-time inference output + per-token perplexity to Studio.
class LiveOutputHub {
 public:
  static constexpr std::size_t kMaxPplTokens = 1000;

  static float logprob_to_ppl(float logprob, bool has_logprob) noexcept {
    if (!has_logprob || !std::isfinite(logprob)) return 1.0f;
    const double nll = std::clamp(static_cast<double>(-logprob), 0.0, 9.21034);  // cap at 10,000
    return static_cast<float>(std::exp(nll));
  }

  int begin_run(const std::string& endpoint, const std::string& model_id,
                const std::string& prompt_preview, int prompt_tokens,
                const std::string& model_key = {}) {
    std::lock_guard<std::mutex> lk(mu_);
    LiveRunSnapshot s;
    s.run_id = ++seq_;
    s.endpoint = endpoint;
    s.model_key = model_key.empty() ? model_id : model_key;
    s.model_id = model_id;
    s.prompt_preview = prompt_preview.substr(0, 320);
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
                    const std::string& content_delta, int gen_tokens, double tps,
                    int32_t token_id = -1, float logprob = 0.0f, bool has_logprob = false,
                    bool is_thinking = false) {
    std::lock_guard<std::mutex> lk(mu_);
    if (current_.run_id != run_id) return;
    current_.reasoning += reasoning_delta;
    current_.content += content_delta;
    current_.generated_tokens = gen_tokens;
    current_.decode_tps = tps;

    const std::string piece = !content_delta.empty() ? content_delta : reasoning_delta;
    if (token_id >= 0 || !piece.empty()) {
      LiveTokenPpl tp;
      tp.token_id = token_id;
      tp.text = piece;
      tp.logprob = logprob;
      tp.has_logprob = has_logprob;
      tp.is_thinking = is_thinking || (!reasoning_delta.empty() && content_delta.empty());
      tp.ppl = logprob_to_ppl(logprob, has_logprob);
      if (has_logprob && std::isfinite(logprob)) {
        const double nll = std::clamp(static_cast<double>(-logprob), 0.0, 9.21034);
        current_.sum_nll += nll;
        current_.nll_count += 1;
        current_.last_ppl = static_cast<double>(tp.ppl);
        if (current_.last_ppl > current_.max_ppl) current_.max_ppl = current_.last_ppl;
      }
      current_.token_ppls.push_back(std::move(tp));
      while (current_.token_ppls.size() > kMaxPplTokens) {
        current_.token_ppls.pop_front();
      }
    }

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
    nlohmann::json ppls = nlohmann::json::array();
    for (const auto& t : current_.token_ppls) {
      ppls.push_back({
          {"id", t.token_id},
          {"text", t.text},
          {"logprob", t.logprob},
          {"ppl", t.ppl},
          {"has_logprob", t.has_logprob},
          {"is_thinking", t.is_thinking},
      });
    }
    const double mean_ppl = current_.nll_count > 0
                                ? std::exp(current_.sum_nll / static_cast<double>(current_.nll_count))
                                : 1.0;
    return {
        {"run_id", current_.run_id},
        {"endpoint", current_.endpoint},
        {"model_key", current_.model_key},
        {"model_id", current_.model_id},
        {"prompt_preview", current_.prompt_preview},
        {"reasoning", current_.reasoning},
        {"content", current_.content},
        {"prompt_tokens", current_.prompt_tokens},
        {"generated_tokens", current_.generated_tokens},
        {"decode_tps", current_.decode_tps},
        {"finished", current_.finished},
        {"mean_ppl", mean_ppl},
        {"max_ppl", current_.max_ppl},
        {"last_ppl", current_.last_ppl},
        {"token_ppls", std::move(ppls)},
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
