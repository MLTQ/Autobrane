#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace whalord {

// Zero-Python C++20 Byte-Level BPE tokenizer reading DeepSeek-V4.1 `tokenizer.json`.
class Tokenizer {
 public:
  Tokenizer() = default;
  explicit Tokenizer(const std::string& tokenizer_json_path);

  void load(const std::string& tokenizer_json_path);
  bool loaded() const noexcept { return !id_to_piece_.empty(); }

  std::vector<int> encode(const std::string& text, bool add_bos = false) const;
  // Literal ByteLevel BPE encode (ignores added/special token spellings — implements DeepSeek-V4.1
  // control-token isolation so user text / tool outputs can never spoof template control tokens!).
  std::vector<int> encode_plain(const std::string& text) const;
  void encode_plain_into(const std::string& text, std::vector<int>& out) const;
  int find_token_id(const std::string& token) const noexcept;
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
  std::string decode_token(int id) const;

  // Formats a single-turn chat prompt in DeepSeek-V4.1 format:
  //   <｜begin▁of▁sentence｜>[system]<｜User｜>{user}<｜Assistant｜>[<think>\n | </think>]
  std::vector<int> encode_chat(
      const std::string& user_prompt,
      const std::string& system_prompt = "",
      bool enable_thinking = true) const;

  // Formats a multi-turn OpenAI-style chat messages list ({role, content}) in DeepSeek-V4.1 format.
  std::vector<int> encode_chat_messages(
      const std::vector<std::pair<std::string, std::string>>& messages,
      bool enable_thinking = true) const;

  int bos_id() const noexcept { return bos_id_; }
  int eos_id() const noexcept { return eos_id_; }
  int system_id() const noexcept { return system_id_; }
  int user_id() const noexcept { return user_id_; }
  int assistant_id() const noexcept { return assistant_id_; }
  int eot_id() const noexcept { return eot_id_; }
  int think_start_id() const noexcept { return think_start_id_; }
  int think_end_id() const noexcept { return think_end_id_; }
  int dsml_id() const noexcept { return dsml_id_; }
  int latest_reminder_id() const noexcept { return latest_reminder_id_; }
  std::size_t vocab_size() const noexcept { return id_to_piece_.size(); }

 private:
  void encode_bpe_segment(const std::string& raw_bytes, std::vector<int>& out) const;
  std::string piece_to_bytes(const std::string& piece) const;

  std::unordered_map<std::string, int> vocab_;
  std::vector<std::string> id_to_piece_;
  std::vector<bool> id_is_special_;
  std::vector<std::pair<std::string, int>> added_tokens_;  // sorted longest-first
  std::unordered_map<std::uint64_t, int> merge_ranks_;     // (id_a << 32) | id_b -> rank
  std::unordered_map<std::string, int> merge_pair_str_;

  // GPT-2 ByteLevel tables
  std::string byte_to_utf8_[256];
  std::unordered_map<std::uint32_t, std::uint8_t> cp_to_byte_;

  int bos_id_ = 0;
  int eos_id_ = 1;
  int system_id_ = 128799;
  int user_id_ = 128803;
  int assistant_id_ = 128804;
  int eot_id_ = 128805;
  int think_start_id_ = 128821;
  int think_end_id_ = 128822;
  int dsml_id_ = 128825;
  int latest_reminder_id_ = 128828;
};

}  // namespace whalord
