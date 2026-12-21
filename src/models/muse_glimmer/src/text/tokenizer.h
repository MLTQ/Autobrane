#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mask::text {

// Native C++20 ByteLevel BPE tokenizer for Muse Glimmer 1.5 (200,000 BPE + 2,048 special tokens).
// Loads HuggingFace `tokenizer.json` directly with zero Python dependency.
class Tokenizer {
 public:
  Tokenizer() = default;
  explicit Tokenizer(const std::string& tokenizer_json_path);

  std::vector<std::int32_t> encode(std::string_view text, bool add_bos = false,
                                   bool allow_special = true) const;
  std::string decode(const std::vector<std::int32_t>& ids, bool skip_special = false) const;
  std::string decode_token(std::int32_t id, bool skip_special = false) const;

  std::int32_t token_to_id(std::string_view token) const;
  bool is_special(std::int32_t id) const noexcept;
  std::int32_t vocab_size() const noexcept { return static_cast<std::int32_t>(id_to_piece_.size()); }
  std::int32_t bos_id() const noexcept { return bos_id_; }
  std::int32_t eos_id() const noexcept { return eos_id_; }
  std::int32_t eom_id() const noexcept { return eom_id_; }
  std::int32_t eot_id() const noexcept { return eot_id_; }

  // Incremental UTF-8 safe piece decoder for SSE streaming.
  struct StreamDecoder {
    std::string pending_bytes;
    std::string push(const Tokenizer& tok, std::int32_t id, bool skip_special = false);
    std::string flush();
  };

 private:
  void encode_ordinary(std::string_view text, std::vector<std::int32_t>& out) const;
  void bpe_encode_chunk(std::string_view raw_bytes, std::vector<std::int32_t>& out) const;

  std::vector<std::string> id_to_piece_;       // Raw bytes (BPE decoded) or special token text
  std::vector<bool> id_is_special_;
  std::unordered_map<std::string, std::int32_t> piece_to_id_;  // GPT-2 byte-level unicode -> id
  std::unordered_map<std::string, std::int32_t> special_to_id_;
  std::vector<std::pair<std::string, std::int32_t>> special_tokens_sorted_;  // longest first

  // Packed pair rank: key = (uint64_t(a) << 32) | uint32_t(b) -> merge rank (lower = earlier)
  std::unordered_map<std::uint64_t, std::uint32_t> merge_ranks_;
  std::unordered_map<std::uint64_t, std::int32_t> merge_result_;
  std::int32_t byte_to_id_[256]{};

  std::int32_t bos_id_ = 200000;
  std::int32_t eos_id_ = 200001;
  std::int32_t eom_id_ = 200007;
  std::int32_t eot_id_ = 200008;
};

}  // namespace mask::text
