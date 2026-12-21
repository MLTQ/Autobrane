#pragma once

// Native Qwen4 BPE tokenizer supporting HuggingFace `tiktoken.model` + `tokenizer_config.json`
// (exact Qwen4 pat_str word splitter via utf8proc + byte-pair rank merging + special tokens).

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwunner::text {

struct AddedToken {
  std::int32_t id = -1;
  std::string content;
  bool special = false;
};

class Tokenizer {
 public:
  // Loads `tiktoken.model` + optional `tokenizer_config.json` from `model_dir`.
  static Tokenizer load(const std::filesystem::path& model_dir);
  // Loads from in-memory tiktoken lines + optional added tokens (for unit tests).
  static Tokenizer from_tiktoken_lines(std::string_view tiktoken_data,
                                       std::vector<AddedToken> added = {});

  [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text, bool allow_special = true) const;
  [[nodiscard]] std::string decode(std::span<const std::int32_t> ids) const;
  [[nodiscard]] std::string token_bytes(std::int32_t id) const;
  [[nodiscard]] std::optional<std::int32_t> token_id(std::string_view special_text) const;
  [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_bytes_.size(); }

 private:
  void encode_ordinary(std::string_view text, std::vector<std::int32_t>& out) const;
  void encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const;

  std::unordered_map<std::string, std::int32_t> bytes_to_rank_;
  std::unordered_map<std::string, std::int32_t> special_to_id_;
  std::vector<AddedToken> added_tokens_;
  std::vector<std::string> id_to_bytes_;
  std::size_t max_special_len_ = 0;
};

}  // namespace qwunner::text
