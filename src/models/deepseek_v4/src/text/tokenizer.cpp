#include "text/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace whalord {

namespace {

std::string cp_to_utf8(std::uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return s;
}

std::uint32_t next_utf8_cp(const std::string& s, std::size_t& idx) {
  const auto c0 = static_cast<std::uint8_t>(s[idx]);
  if (c0 < 0x80) {
    ++idx;
    return c0;
  } else if ((c0 & 0xE0) == 0xC0 && idx + 1 < s.size()) {
    const std::uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<std::uint8_t>(s[idx + 1]) & 0x3Fu);
    idx += 2;
    return cp;
  } else if ((c0 & 0xF0) == 0xE0 && idx + 2 < s.size()) {
    const std::uint32_t cp = ((c0 & 0x0Fu) << 12) |
                             ((static_cast<std::uint8_t>(s[idx + 1]) & 0x3Fu) << 6) |
                             (static_cast<std::uint8_t>(s[idx + 2]) & 0x3Fu);
    idx += 3;
    return cp;
  } else if ((c0 & 0xF8) == 0xF0 && idx + 3 < s.size()) {
    const std::uint32_t cp = ((c0 & 0x07u) << 18) |
                             ((static_cast<std::uint8_t>(s[idx + 1]) & 0x3Fu) << 12) |
                             ((static_cast<std::uint8_t>(s[idx + 2]) & 0x3Fu) << 6) |
                             (static_cast<std::uint8_t>(s[idx + 3]) & 0x3Fu);
    idx += 4;
    return cp;
  }
  ++idx;
  return c0;
}

// Lightweight pre-tokenizer matching DeepSeek's Split rules (1..3 digits, words w/ optional leading
// space, punctuation, whitespace/newlines, UTF-8 multibyte chunks).
std::vector<std::string> pretokenize_deepseek(const std::string& text) {
  std::vector<std::string> chunks;
  std::size_t i = 0;
  const std::size_t n = text.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    // 1. Digits: groups of 1..3
    if (std::isdigit(c)) {
      std::size_t j = i;
      while (j < n && j - i < 3 && std::isdigit(static_cast<unsigned char>(text[j]))) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
      continue;
    }
    // 2. Newlines (with optional preceding spaces)
    if (c == '\r' || c == '\n') {
      std::size_t j = i;
      while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
      continue;
    }
    // 3. Single space followed by ASCII word or punctuation
    if (c == ' ' && i + 1 < n) {
      const unsigned char c1 = static_cast<unsigned char>(text[i + 1]);
      if (std::isalpha(c1)) {
        std::size_t j = i + 2;
        while (j < n && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
        chunks.push_back(text.substr(i, j - i));
        i = j;
        continue;
      }
      if (std::ispunct(c1)) {
        std::size_t j = i + 2;
        while (j < n && std::ispunct(static_cast<unsigned char>(text[j]))) ++j;
        while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
        chunks.push_back(text.substr(i, j - i));
        i = j;
        continue;
      }
    }
    // 4. ASCII word
    if (std::isalpha(c)) {
      std::size_t j = i + 1;
      while (j < n && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
      continue;
    }
    // 5. Punctuation (+ optional letters if single punct before ASCII letters, e.g. '.py' / "'s")
    if (std::ispunct(c)) {
      if (i + 1 < n && std::isalpha(static_cast<unsigned char>(text[i + 1]))) {
        std::size_t j = i + 2;
        while (j < n && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
        chunks.push_back(text.substr(i, j - i));
        i = j;
        continue;
      }
      std::size_t j = i + 1;
      while (j < n && std::ispunct(static_cast<unsigned char>(text[j]))) ++j;
      while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
      continue;
    }
    // 6. Whitespace run
    if (std::isspace(c)) {
      std::size_t j = i + 1;
      while (j < n && std::isspace(static_cast<unsigned char>(text[j])) && text[j] != '\r' && text[j] != '\n') ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
      continue;
    }
    // 7. Multibyte UTF-8 sequence (e.g. CJK / accented letters)
    std::size_t j = i;
    while (j < n && static_cast<unsigned char>(text[j]) >= 0x80) {
      next_utf8_cp(text, j);
    }
    chunks.push_back(text.substr(i, j - i));
    i = j;
  }
  return chunks;
}

}  // namespace

Tokenizer::Tokenizer(const std::string& tokenizer_json_path) { load(tokenizer_json_path); }

void Tokenizer::load(const std::string& tokenizer_json_path) {
  // Build standard GPT-2 ByteLevel bijection (256 bytes <-> 256 printable Unicode codepoints).
  bool direct[256] = {};
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;
  std::uint32_t extra_cp = 256;
  cp_to_byte_.clear();
  for (int b = 0; b < 256; ++b) {
    const std::uint32_t cp = direct[b] ? static_cast<std::uint32_t>(b) : extra_cp++;
    byte_to_utf8_[b] = cp_to_utf8(cp);
    cp_to_byte_[cp] = static_cast<std::uint8_t>(b);
  }

  std::ifstream ifs(tokenizer_json_path);
  if (!ifs) throw std::runtime_error("Tokenizer: failed to open " + tokenizer_json_path);
  const auto j = nlohmann::json::parse(ifs);

  vocab_.clear();
  added_tokens_.clear();
  merge_pair_str_.clear();

  int max_id = 0;
  const auto& vobj = j.at("model").at("vocab");
  vocab_.reserve(vobj.size() + 2048);
  for (auto it = vobj.begin(); it != vobj.end(); ++it) {
    const int id = it.value().get<int>();
    vocab_[it.key()] = id;
    if (id > max_id) max_id = id;
  }

  if (j.contains("added_tokens")) {
    for (const auto& t : j.at("added_tokens")) {
      const int id = t.at("id").get<int>();
      const std::string content = t.at("content").get<std::string>();
      vocab_[content] = id;
      if (id > max_id) max_id = id;
      added_tokens_.emplace_back(content, id);
    }
  }

  id_to_piece_.assign(static_cast<std::size_t>(max_id) + 1, "");
  id_is_special_.assign(static_cast<std::size_t>(max_id) + 1, false);
  for (const auto& [piece, id] : vocab_) {
    if (id >= 0 && static_cast<std::size_t>(id) < id_to_piece_.size()) {
      id_to_piece_[id] = piece;
    }
  }
  if (j.contains("added_tokens")) {
    for (const auto& t : j.at("added_tokens")) {
      const int id = t.at("id").get<int>();
      if (id >= 0 && static_cast<std::size_t>(id) < id_is_special_.size()) {
        id_is_special_[id] = t.value("special", false);
      }
    }
  }

  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  const auto& merges = j.at("model").at("merges");
  merge_pair_str_.reserve(merges.size());
  for (std::size_t rank = 0; rank < merges.size(); ++rank) {
    const auto& m = merges[rank];
    std::string key;
    if (m.is_string()) {
      key = m.get<std::string>();
    } else if (m.is_array() && m.size() == 2) {
      key = m[0].get<std::string>() + " " + m[1].get<std::string>();
    }
    merge_pair_str_.emplace(std::move(key), static_cast<int>(rank));
  }

  auto find_id = [&](const char* tok, int fallback) {
    auto it = vocab_.find(tok);
    return (it != vocab_.end()) ? it->second : fallback;
  };
  bos_id_ = find_id("<｜begin▁of▁sentence｜>", 0);
  eos_id_ = find_id("<｜end▁of▁sentence｜>", 1);
  system_id_ = find_id("<｜System｜>", 128799);
  user_id_ = find_id("<｜User｜>", 128803);
  assistant_id_ = find_id("<｜Assistant｜>", 128804);
  eot_id_ = find_id("<|EOT|>", 128805);
  think_start_id_ = find_id("<think>", 128821);
  think_end_id_ = find_id("</think>", 128822);
  dsml_id_ = find_id("｜DSML｜", 128825);
  latest_reminder_id_ = find_id("<｜latest_reminder｜>", 128828);
}

void Tokenizer::encode_bpe_segment(const std::string& raw_bytes, std::vector<int>& out) const {
  if (raw_bytes.empty()) return;
  std::vector<std::string> syms;
  syms.reserve(raw_bytes.size());
  for (unsigned char b : raw_bytes) {
    syms.push_back(byte_to_utf8_[b]);
  }

  while (syms.size() > 1) {
    int best_rank = std::numeric_limits<int>::max();
    std::size_t best_pos = syms.size();
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
      const std::string pair_key = syms[i] + " " + syms[i + 1];
      auto it = merge_pair_str_.find(pair_key);
      if (it != merge_pair_str_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = i;
      }
    }
    if (best_pos == syms.size()) break;
    syms[best_pos] += syms[best_pos + 1];
    syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
  }

  for (const auto& s : syms) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) {
      out.push_back(it->second);
    } else {
      // Byte fallback
      for (unsigned char b : s) {
        auto it2 = vocab_.find(byte_to_utf8_[b]);
        if (it2 != vocab_.end()) out.push_back(it2->second);
      }
    }
  }
}

void Tokenizer::encode_plain_into(const std::string& text, std::vector<int>& out) const {
  if (text.empty()) return;
  const auto chunks = pretokenize_deepseek(text);
  for (const auto& ch : chunks) encode_bpe_segment(ch, out);
}

std::vector<int> Tokenizer::encode_plain(const std::string& text) const {
  std::vector<int> ids;
  encode_plain_into(text, ids);
  return ids;
}

int Tokenizer::find_token_id(const std::string& token) const noexcept {
  auto it = vocab_.find(token);
  return (it != vocab_.end()) ? it->second : -1;
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
  std::vector<int> ids;
  if (add_bos) ids.push_back(bos_id_);
  if (text.empty()) return ids;

  // Split around any added/special token occurrences (longest match first).
  std::size_t pos = 0;
  std::size_t plain_start = 0;
  auto flush_plain = [&](std::size_t end) {
    if (end <= plain_start) return;
    const auto chunks = pretokenize_deepseek(text.substr(plain_start, end - plain_start));
    for (const auto& ch : chunks) encode_bpe_segment(ch, ids);
  };

  while (pos < text.size()) {
    bool matched = false;
    // Fast gate: almost all DeepSeek special tokens start with '<' or '｜'.
    const unsigned char ch0 = static_cast<unsigned char>(text[pos]);
    if (ch0 == '<' || ch0 == 0xEF) {
      for (const auto& [tok, tid] : added_tokens_) {
        if (tok.size() <= text.size() - pos && text.compare(pos, tok.size(), tok) == 0) {
          flush_plain(pos);
          ids.push_back(tid);
          pos += tok.size();
          plain_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) ++pos;
  }
  flush_plain(text.size());
  return ids;
}

std::string Tokenizer::piece_to_bytes(const std::string& piece) const {
  std::string out;
  out.reserve(piece.size());
  std::size_t i = 0;
  while (i < piece.size()) {
    const std::size_t start = i;
    const std::uint32_t cp = next_utf8_cp(piece, i);
    auto it = cp_to_byte_.find(cp);
    if (it != cp_to_byte_.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(piece, start, i - start);
    }
  }
  return out;
}

std::string Tokenizer::decode_token(int id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= id_to_piece_.size()) return "";
  const auto& piece = id_to_piece_[id];
  if (id_is_special_[id] || id >= 128000) return piece;
  return piece_to_bytes(piece);
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string out;
  for (int id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_piece_.size()) continue;
    if (skip_special && id_is_special_[id]) continue;
    out += decode_token(id);
  }
  return out;
}

std::vector<int> Tokenizer::encode_chat(
    const std::string& user_prompt,
    const std::string& system_prompt,
    bool enable_thinking) const {
  std::vector<int> ids;
  ids.push_back(bos_id_);
  if (!system_prompt.empty()) {
    auto sys_ids = encode(system_prompt, false);
    ids.insert(ids.end(), sys_ids.begin(), sys_ids.end());
  }
  ids.push_back(user_id_);
  auto u_ids = encode(user_prompt, false);
  ids.insert(ids.end(), u_ids.begin(), u_ids.end());
  ids.push_back(assistant_id_);
  if (enable_thinking) {
    ids.push_back(think_start_id_);
    auto nl = encode("\n", false);
    ids.insert(ids.end(), nl.begin(), nl.end());
  } else {
    ids.push_back(think_end_id_);
  }
  return ids;
}

std::vector<int> Tokenizer::encode_chat_messages(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool enable_thinking) const {
  std::vector<int> ids;
  ids.push_back(bos_id_);
  std::string sys_combined;
  for (const auto& [role, content] : messages) {
    if (role == "system" && !content.empty()) {
      if (!sys_combined.empty()) sys_combined += "\n\n";
      sys_combined += content;
    }
  }
  if (!sys_combined.empty()) {
    auto sys_ids = encode(sys_combined, false);
    ids.insert(ids.end(), sys_ids.begin(), sys_ids.end());
  }
  for (const auto& [role, content] : messages) {
    if (role == "system") continue;
    if (role == "user" || role == "tool") {
      ids.push_back(user_id_);
      auto u = encode(content, false);
      ids.insert(ids.end(), u.begin(), u.end());
    } else if (role == "assistant") {
      ids.push_back(assistant_id_);
      auto a = encode(content, false);
      ids.insert(ids.end(), a.begin(), a.end());
      ids.push_back(eos_id_);
    }
  }
  ids.push_back(assistant_id_);
  if (enable_thinking) {
    ids.push_back(think_start_id_);
    auto nl = encode("\n", false);
    ids.insert(ids.end(), nl.begin(), nl.end());
  } else {
    ids.push_back(think_end_id_);
  }
  return ids;
}

}  // namespace whalord
