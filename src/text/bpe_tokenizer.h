#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace autobrane {

// Fast HuggingFace tokenizer.json Byte-Level BPE tokenizer (shared by Nemotron Cascade 3 and utilities).
class BpeTokenizer {
 public:
  static BpeTokenizer load(const std::filesystem::path& model_dir_or_file);

  [[nodiscard]] bool loaded() const noexcept { return !id_to_token_.empty(); }
  [[nodiscard]] int vocab_size() const noexcept { return static_cast<int>(id_to_token_.size()); }
  [[nodiscard]] int32_t bos_id() const noexcept { return bos_id_; }
  [[nodiscard]] int32_t eos_id() const noexcept { return eos_id_; }

  [[nodiscard]] std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;
  [[nodiscard]] std::string decode(std::span<const int32_t> ids) const;
  [[nodiscard]] std::string decode_token(int32_t id) const;
  [[nodiscard]] std::optional<int32_t> token_id(std::string_view token) const;

 private:
  void init_byte_maps();
  std::vector<int32_t> bpe_encode_piece(std::string_view piece) const;

  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> special_tokens_;
  std::vector<std::string> special_ordered_;
  std::unordered_map<uint64_t, int32_t> merge_ranks_;  // (tokA << 32 | tokB) -> rank

  std::string byte_to_unicode_[256];
  std::unordered_map<std::string, uint8_t> unicode_to_byte_;
  bool byte_level_ = true;
  int32_t bos_id_ = 1;
  int32_t eos_id_ = 2;
};

}  // namespace autobrane
