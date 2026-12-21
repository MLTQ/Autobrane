// Adapted from satellitedown/qwengine (Apache-2.0) / cinference for Qwunner.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwunner::text {

// Zero-VRAM incremental suffix n-gram proposer (windows 8, 4, 2) + bounded 64K-token
// cross-request suffix ring cache (windows 8, 4; 4-way set-associative LRU table).
// Works on every Qwen4 architecture (35B-A3B, 27B, etc.) with zero GPU memory!
class PromptLookup {
 public:
  static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};
  static constexpr std::array<std::uint32_t, 2> kHistoryWindows{8, 4};
  static constexpr std::size_t kHistoryCapacity = 65536;  // power of 2 (~256 KiB ring)

  PromptLookup();

  // Writes up to `out.size()` candidate tokens following the most recent earlier match of the
  // longest suffix window in `context` (or cross-request history ring). Returns tokens written.
  std::uint32_t propose(std::span<const std::int32_t> context, std::span<std::int32_t> out);

  // Appends a completed model output into the cross-request suffix cache so future requests
  // (repeated tool-call schemas, boilerplate, regenerated code) can reuse its continuations.
  void record_output(std::span<const std::int32_t> tokens);

  // Updates acceptance statistics against the tokens actually committed this round.
  void observe(std::span<const std::int32_t> committed);

  // Per-token log-probability estimate of the last proposal (0 when none).
  [[nodiscard]] float log_probability() const noexcept;
  [[nodiscard]] int last_window() const noexcept {
    if (proposal_window_ < 0 || proposal_source_ == ProposalSource::None) return 0;
    return proposal_source_ == ProposalSource::History
               ? static_cast<int>(kHistoryWindows[static_cast<std::size_t>(proposal_window_)])
               : static_cast<int>(kWindows[static_cast<std::size_t>(proposal_window_)]);
  }
  [[nodiscard]] bool confident() const noexcept;
  static constexpr float kConfident = 0.96f;

  void set_history_enabled(bool enabled) noexcept { history_enabled_ = enabled; }
  [[nodiscard]] bool history_enabled() const noexcept { return history_enabled_; }
  [[nodiscard]] bool last_proposal_from_history() const noexcept {
    return proposal_source_ == ProposalSource::History;
  }

  // Resets in-context index (preserves cross-request history ring!).
  void reset() noexcept;
  // Clears cross-request history ring & tables too.
  void clear_history() noexcept;

 private:
  enum class ProposalSource : std::uint8_t { None = 0, Context = 1, History = 2 };

  struct WindowTable {
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> ends;  // end position + 1; 0 marks empty slot
    std::size_t size = 0;

    void insert(std::uint64_t key, std::uint32_t end);
    [[nodiscard]] std::uint32_t find(std::uint64_t key) const noexcept;
    void clear() noexcept;
  };

  // Fixed-size 4-way set-associative table with per-set LRU eviction (never degrades over uptime).
  struct HistoryTable {
    static constexpr std::size_t kSets = 16384;
    static constexpr std::size_t kWays = 4;
    struct Slot {
      std::uint64_t key = 0;
      std::uint64_t end1 = 0;  // monotonic logical ring index + 1; 0 marks empty
    };
    std::vector<Slot> slots;

    void ensure_allocated();
    void insert(std::uint64_t key, std::uint64_t end);
    [[nodiscard]] std::uint64_t find(std::uint64_t key) const noexcept;
    void clear() noexcept;
  };

  struct Estimate {
    double hits = 0.0;
    double misses = 0.0;
  };

  void index_until(std::span<const std::int32_t> context, std::size_t end);

  std::array<WindowTable, kWindows.size()> tables_;
  std::array<Estimate, kWindows.size()> estimates_{};
  std::size_t indexed_ = 0;
  std::int32_t indexed_last_ = 0;

  // Cross-request suffix cache state (persists across context resets).
  bool history_enabled_ = true;
  std::vector<std::int32_t> hist_ring_;
  std::uint64_t hist_pos_ = 0;
  std::array<HistoryTable, kHistoryWindows.size()> hist_tables_;
  std::array<Estimate, kHistoryWindows.size()> hist_estimates_{};

  std::vector<std::int32_t> proposal_;
  ProposalSource proposal_source_ = ProposalSource::None;
  int proposal_window_ = -1;
  std::size_t proposal_match_ = 0;
};

}  // namespace qwunner::text
