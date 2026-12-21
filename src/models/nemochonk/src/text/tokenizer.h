#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lechaton::text {

struct SpecialTokenInfo {
  std::int32_t id = -1;
  std::string token_str;
  bool is_control = true;
};

// Native C++20 Mistral Tekken v15 tokenizer (`tekken.json`):
//   - Special tokens occupy IDs [0 .. num_special_tokens - 1] (default 1000)
//   - Regular BPE tokens occupy IDs [num_special_tokens .. vocab_size - 1]
//   - Exact Tekken v15 Unicode pre-tokenizer (via utf8proc) + rank-ordered BPE merge
class TekkenTokenizer {
 public:
  static TekkenTokenizer load_from_file(const std::string& tekken_json_path);
  static TekkenTokenizer load_from_dir(const std::string& model_dir);
  static TekkenTokenizer from_json_string(std::string_view json_str);

  std::vector<std::int32_t> encode(std::string_view text, bool add_bos = false, bool add_eos = false,
                                   bool allow_special = true) const;

  std::string decode(std::span<const std::int32_t> ids, bool skip_special_tokens = true) const;
  std::string decode_token(std::int32_t id, bool skip_special_tokens = false) const;

  std::optional<std::int32_t> special_token_id(std::string_view s) const;
  bool is_special(std::int32_t id) const noexcept { return id >= 0 && id < num_special_tokens_; }
  bool is_control(std::int32_t id) const noexcept;

  std::int32_t vocab_size() const noexcept { return vocab_size_; }
  std::int32_t num_special_tokens() const noexcept { return num_special_tokens_; }
  const std::string& version() const noexcept { return version_; }

  // Well-known Mistral Tekken v15 special token IDs (populated dynamically from tekken.json)
  std::int32_t unk_id() const noexcept { return id_unk_; }
  std::int32_t bos_id() const noexcept { return id_bos_; }
  std::int32_t eos_id() const noexcept { return id_eos_; }
  std::int32_t pad_id() const noexcept { return id_pad_; }
  std::int32_t inst_start_id() const noexcept { return id_inst_start_; }
  std::int32_t inst_end_id() const noexcept { return id_inst_end_; }
  std::int32_t avail_tools_start_id() const noexcept { return id_avail_tools_start_; }
  std::int32_t avail_tools_end_id() const noexcept { return id_avail_tools_end_; }
  std::int32_t tool_results_start_id() const noexcept { return id_tool_results_start_; }
  std::int32_t tool_results_end_id() const noexcept { return id_tool_results_end_; }
  std::int32_t tool_calls_id() const noexcept { return id_tool_calls_; }
  std::int32_t args_id() const noexcept { return id_args_; }
  std::int32_t call_id_tok() const noexcept { return id_call_id_; }
  std::int32_t sys_start_id() const noexcept { return id_sys_start_; }
  std::int32_t sys_end_id() const noexcept { return id_sys_end_; }
  std::int32_t think_start_id() const noexcept { return id_think_start_; }
  std::int32_t think_end_id() const noexcept { return id_think_end_; }
  std::int32_t model_settings_start_id() const noexcept { return id_settings_start_; }
  std::int32_t model_settings_end_id() const noexcept { return id_settings_end_; }
  std::int32_t img_id() const noexcept { return id_img_; }
  std::int32_t img_break_id() const noexcept { return id_img_break_; }
  std::int32_t img_end_id() const noexcept { return id_img_end_; }

  // Exposed for testing the Tekken v15 Unicode pre-tokenizer directly.
  static std::vector<std::string_view> split_tekken_v15(std::string_view text);

 private:
  void encode_ordinary(std::string_view text, std::vector<std::int32_t>& out) const;
  void bpe_encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const;
  void resolve_known_specials();

  std::string version_ = "v15";
  std::int32_t vocab_size_ = 262144;
  std::int32_t num_special_tokens_ = 1000;

  // Regular vocab: raw bytes -> rank in [0 .. vocab_size - num_special_tokens)
  std::unordered_map<std::string, std::int32_t> bytes_to_rank_;
  // All tokens: token_id -> raw bytes (or token_str for special tokens)
  std::vector<std::string> id_to_bytes_;
  std::vector<bool> id_is_control_;

  // Special token string -> token_id
  std::unordered_map<std::string, std::int32_t> special_to_id_;
  std::vector<SpecialTokenInfo> special_tokens_;
  std::size_t max_special_len_ = 0;

  std::int32_t id_unk_ = 0;
  std::int32_t id_bos_ = 1;
  std::int32_t id_eos_ = 2;
  std::int32_t id_inst_start_ = 3;
  std::int32_t id_inst_end_ = 4;
  std::int32_t id_avail_tools_start_ = 5;
  std::int32_t id_avail_tools_end_ = 6;
  std::int32_t id_tool_results_start_ = 7;
  std::int32_t id_tool_results_end_ = 8;
  std::int32_t id_tool_calls_ = 9;
  std::int32_t id_img_ = 10;
  std::int32_t id_pad_ = 11;
  std::int32_t id_img_break_ = 12;
  std::int32_t id_img_end_ = 13;
  std::int32_t id_sys_start_ = 17;
  std::int32_t id_sys_end_ = 18;
  std::int32_t id_args_ = 32;
  std::int32_t id_call_id_ = 33;
  std::int32_t id_think_start_ = 34;
  std::int32_t id_think_end_ = 35;
  std::int32_t id_settings_start_ = 36;
  std::int32_t id_settings_end_ = 37;
};

}  // namespace lechaton::text
