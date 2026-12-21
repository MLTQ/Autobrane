#include "text/tokenizer.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace mask::text {
namespace {

// GPT-2 ByteLevel bijection between raw bytes [0..255] and Unicode codepoints.
struct ByteLevelTables {
  std::array<std::string, 256> byte_to_utf8;
  std::unordered_map<std::int32_t, std::uint8_t> cp_to_byte;

  ByteLevelTables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      const int cp = direct[b] ? b : next_cp++;
      cp_to_byte[cp] = static_cast<std::uint8_t>(b);
      char buf[4];
      int len = 0;
      if (cp < 0x80) {
        buf[0] = static_cast<char>(cp);
        len = 1;
      } else if (cp < 0x800) {
        buf[0] = static_cast<char>(0xC0 | (cp >> 6));
        buf[1] = static_cast<char>(0x80 | (cp & 0x3F));
        len = 2;
      } else {
        buf[0] = static_cast<char>(0xE0 | (cp >> 12));
        buf[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = static_cast<char>(0x80 | (cp & 0x3F));
        len = 3;
      }
      byte_to_utf8[b].assign(buf, static_cast<std::size_t>(len));
    }
  }
};

const ByteLevelTables& byte_tables() {
  static const ByteLevelTables t;
  return t;
}

std::string bytelevel_to_raw(std::string_view s) {
  const auto& tbl = byte_tables();
  std::string out;
  out.reserve(s.size());
  std::size_t pos = 0;
  while (pos < s.size()) {
    utf8proc_int32_t cp = 0;
    const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(s.data() + pos),
                                    static_cast<utf8proc_ssize_t>(s.size() - pos), &cp);
    if (n <= 0) {
      out.push_back(s[pos++]);
      continue;
    }
    auto it = tbl.cp_to_byte.find(cp);
    if (it != tbl.cp_to_byte.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(s.data() + pos, static_cast<std::size_t>(n));
    }
    pos += static_cast<std::size_t>(n);
  }
  return out;
}

struct Cp {
  std::int32_t code = 0;
  std::size_t off = 0;
  std::size_t len = 0;
};

inline Cp next_cp(std::string_view s, std::size_t pos) {
  utf8proc_int32_t cp = 0;
  const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(s.data() + pos),
                                  static_cast<utf8proc_ssize_t>(s.size() - pos), &cp);
  if (n <= 0) return {static_cast<unsigned char>(s[pos]), pos, 1};
  return {cp, pos, static_cast<std::size_t>(n)};
}

inline bool is_mark(std::int32_t cp) {
  const auto c = utf8proc_category(cp);
  return c >= UTF8PROC_CATEGORY_MN && c <= UTF8PROC_CATEGORY_ME;
}

inline bool is_letter(std::int32_t cp) {
  const auto c = utf8proc_category(cp);
  return c >= UTF8PROC_CATEGORY_LU && c <= UTF8PROC_CATEGORY_LO;
}

inline bool is_upper_title_mod_other_mark(std::int32_t cp) {
  const auto c = utf8proc_category(cp);
  return c == UTF8PROC_CATEGORY_LU || c == UTF8PROC_CATEGORY_LT ||
         c == UTF8PROC_CATEGORY_LM || c == UTF8PROC_CATEGORY_LO || is_mark(cp);
}

inline bool is_lower_mod_other_mark(std::int32_t cp) {
  const auto c = utf8proc_category(cp);
  return c == UTF8PROC_CATEGORY_LL || c == UTF8PROC_CATEGORY_LM ||
         c == UTF8PROC_CATEGORY_LO || is_mark(cp);
}

inline bool is_number(std::int32_t cp) {
  const auto c = utf8proc_category(cp);
  return c >= UTF8PROC_CATEGORY_ND && c <= UTF8PROC_CATEGORY_NO;
}

inline bool is_space(std::int32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
  const auto c = utf8proc_category(cp);
  return c == UTF8PROC_CATEGORY_ZS || c == UTF8PROC_CATEGORY_ZL || c == UTF8PROC_CATEGORY_ZP;
}

inline bool is_newline(std::int32_t cp) { return cp == '\n' || cp == '\r'; }

inline std::size_t match_contraction_at(std::string_view s, std::size_t p) {
  const std::size_t N = s.size();
  if (p >= N || s[p] != '\'' || p + 1 >= N) return 0;
  auto lo = [](char c) -> char { return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c; };
  const char c1 = lo(s[p + 1]);
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
  if (p + 2 < N) {
    const char c2 = lo(s[p + 2]);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      return 3;
    }
  }
  return 0;
}

// Hand-written Unicode regex matcher matching Muse Glimmer 1.5's exact tokenizer.json Split pattern:
//  1) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  2) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  3) \p{N}{1,3}
//  4)  ?[^\s\p{L}\p{N}]+[\r\n/]*
//  5) \s*[\r\n]+
//  6) \s+(?!\S)
//  7) \s+
std::size_t match_muse_piece(std::string_view s, std::size_t start) {
  const std::size_t N = s.size();
  const Cp first = next_cp(s, start);

  // Try branches 1 and 2 with optional leading [^\r\n\p{L}\p{N}]
  auto try_word_branch1 = [&](std::size_t p) -> std::size_t {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // Note Lm/Lo/M are in both sets; greedy match with backtracking on the last boundary:
    // Any non-empty run of chars where every char is in (U|L) and the run contains at least one
    // char in L after all strictly-Lu/Lt chars. More precisely:
    //   prefix of [Lu|Lt|Lm|Lo|M]* followed by [Ll|Lm|Lo|M]+.
    // Find maximal contiguous span of (Lu|Lt|Ll|Lm|Lo|M), then split after the last Lu/Lt:
    // Actually in regex, greedy [Lu|Lt|Lm|Lo|M]* consumes until a char NOT in that class (like Ll),
    // or backtracks 1 if the last char is Lm/Lo/M! So branch 1 matches iff after consuming
    // [Lu|Lt|Lm|Lo|M]* followed by [Ll|Lm|Lo|M]+ we get a non-empty match.
    // Specifically: scan maximal run of [Lu|Lt|Lm|Lo|M]*, then if next char is Ll, consume
    // [Ll|Lm|Lo|M]+. If next char is NOT Ll, check if the last char of the run is in [Ll|Lm|Lo|M]
    // (i.e. Lm/Lo/M), in which case backtracking 1 char satisfies [Ll|Lm|Lo|M]+!
    std::size_t cur = p;
    std::size_t last_non_upper_end = 0;
    while (cur < N) {
      const Cp c = next_cp(s, cur);
      if (!is_upper_title_mod_other_mark(c.code)) break;
      cur += c.len;
      if (is_lower_mod_other_mark(c.code)) last_non_upper_end = cur;
    }
    if (cur < N) {
      const Cp c = next_cp(s, cur);
      if (is_lower_mod_other_mark(c.code)) {
        cur += c.len;
        while (cur < N) {
          const Cp c2 = next_cp(s, cur);
          if (!is_lower_mod_other_mark(c2.code)) break;
          cur += c2.len;
        }
        cur += match_contraction_at(s, cur);
        return cur;
      }
    }
    if (last_non_upper_end > p) {
      // Regex [Lu|Lt|Lm|Lo|M]* backtracks to just before the last Lm/Lo/M so [Ll|Lm|Lo|M]+ matches it;
      // the total consumed span is `last_non_upper_end`!
      // Wait: if there were Lu/Lt AFTER last_non_upper_end, branch 1 can only match up to last_non_upper_end.
      std::size_t end = last_non_upper_end;
      end += match_contraction_at(s, end);
      return end;
    }
    return 0;
  };

  auto try_word_branch2 = [&](std::size_t p) -> std::size_t {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    std::size_t cur = p;
    bool got_one = false;
    while (cur < N) {
      const Cp c = next_cp(s, cur);
      if (!is_upper_title_mod_other_mark(c.code)) break;
      cur += c.len;
      got_one = true;
    }
    if (!got_one) return 0;
    while (cur < N) {
      const Cp c = next_cp(s, cur);
      if (!is_lower_mod_other_mark(c.code)) break;
      cur += c.len;
    }
    cur += match_contraction_at(s, cur);
    return cur;
  };

  // Branch 1: optional [^\r\n\p{L}\p{N}]
  {
    const bool lead_ok = !is_newline(first.code) && !is_letter(first.code) && !is_number(first.code);
    if (lead_ok && start + first.len < N) {
      const std::size_t m = try_word_branch1(start + first.len);
      if (m > 0) return m;
    }
    const std::size_t m0 = try_word_branch1(start);
    if (m0 > 0) return m0;
  }

  // Branch 2: optional [^\r\n\p{L}\p{N}]
  {
    const bool lead_ok = !is_newline(first.code) && !is_letter(first.code) && !is_number(first.code);
    if (lead_ok && start + first.len < N) {
      const std::size_t m = try_word_branch2(start + first.len);
      if (m > 0) return m;
    }
    const std::size_t m0 = try_word_branch2(start);
    if (m0 > 0) return m0;
  }

  // Branch 3: \p{N}{1,3}
  if (is_number(first.code)) {
    std::size_t p = start + first.len;
    int count = 1;
    while (p < N && count < 3) {
      const Cp c = next_cp(s, p);
      if (!is_number(c.code)) break;
      p += c.len;
      ++count;
    }
    return p;
  }

  // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
  auto is_punct4 = [](std::int32_t cp) {
    return !is_space(cp) && !is_letter(cp) && !is_number(cp);
  };
  {
    std::size_t p = start;
    if (first.code == ' ' && start + first.len < N) {
      const Cp second = next_cp(s, start + first.len);
      if (is_punct4(second.code)) p = start + first.len;
    }
    if (p < N) {
      const Cp cur = next_cp(s, p);
      if (is_punct4(cur.code)) {
        p += cur.len;
        while (p < N) {
          const Cp c = next_cp(s, p);
          if (!is_punct4(c.code)) break;
          p += c.len;
        }
        while (p < N && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
        return p;
      }
    }
  }

  // Branches 5, 6, 7: whitespace
  if (is_space(first.code)) {
    // 5: \s*[\r\n]+
    std::size_t p = start;
    std::size_t last_nl_end = 0;
    while (p < N) {
      const Cp c = next_cp(s, p);
      if (!is_space(c.code)) break;
      p += c.len;
      if (is_newline(c.code)) last_nl_end = p;
    }
    if (last_nl_end > start) return last_nl_end;

    // 6: \s+(?!\S)
    if (p == N) return p;  // trailing whitespace to EOF
    // Otherwise p points at a non-space char; backtrack 1 whitespace codepoint if len > 1
    std::size_t prev = start;
    std::size_t cur = start;
    while (cur < p) {
      prev = cur;
      cur += next_cp(s, cur).len;
    }
    if (prev > start) return prev;
    // 7: \s+
    return p;
  }

  return start + first.len;
}

inline std::uint64_t pair_key(std::int32_t a, std::int32_t b) noexcept {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
         static_cast<std::uint32_t>(b);
}

// Returns number of complete UTF-8 bytes at prefix of s.
std::size_t utf8_complete_prefix_len(std::string_view s) noexcept {
  std::size_t i = 0;
  const std::size_t n = s.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    std::size_t need = 1;
    if (c < 0x80) need = 1;
    else if ((c & 0xE0) == 0xC0) need = 2;
    else if ((c & 0xF0) == 0xE0) need = 3;
    else if ((c & 0xF8) == 0xF0) need = 4;
    else {
      // Invalid leading byte; emit 1 byte so we don't stall forever.
      ++i;
      continue;
    }
    if (i + need > n) break;
    i += need;
  }
  return i;
}

}  // namespace

Tokenizer::Tokenizer(const std::string& tokenizer_json_path) {
  std::ifstream ifs(tokenizer_json_path);
  if (!ifs) {
    throw std::runtime_error("Tokenizer: failed to open " + tokenizer_json_path);
  }
  const auto j = nlohmann::json::parse(ifs);

  const auto& model = j.at("model");
  const auto& vocab = model.at("vocab");
  std::int32_t max_id = 0;
  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    max_id = std::max(max_id, it.value().get<std::int32_t>());
  }
  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (const auto& at : j["added_tokens"]) {
      max_id = std::max(max_id, at.at("id").get<std::int32_t>());
    }
  }

  id_to_piece_.assign(static_cast<std::size_t>(max_id) + 1, "");
  id_is_special_.assign(static_cast<std::size_t>(max_id) + 1, false);
  piece_to_id_.reserve(vocab.size() * 2);

  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    const std::string& tok = it.key();
    const std::int32_t id = it.value().get<std::int32_t>();
    piece_to_id_[tok] = id;
    id_to_piece_[static_cast<std::size_t>(id)] = bytelevel_to_raw(tok);
  }

  const auto& bt = byte_tables();
  for (int b = 0; b < 256; ++b) {
    auto it = piece_to_id_.find(bt.byte_to_utf8[b]);
    byte_to_id_[b] = (it != piece_to_id_.end()) ? it->second : -1;
  }

  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (const auto& at : j["added_tokens"]) {
      const std::int32_t id = at.at("id").get<std::int32_t>();
      const std::string content = at.at("content").get<std::string>();
      const bool sp = at.value("special", true);
      if (id >= 0 && static_cast<std::size_t>(id) < id_to_piece_.size()) {
        id_to_piece_[static_cast<std::size_t>(id)] = content;
        id_is_special_[static_cast<std::size_t>(id)] = sp;
      }
      special_to_id_[content] = id;
      special_tokens_sorted_.emplace_back(content, id);
      if (content == "<|begin_of_text|>") bos_id_ = id;
      else if (content == "<|end_of_text|>") eos_id_ = id;
      else if (content == "<|eom|>") eom_id_ = id;
      else if (content == "<|eot|>") eot_id_ = id;
    }
    std::sort(special_tokens_sorted_.begin(), special_tokens_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }

  if (model.contains("merges") && model["merges"].is_array()) {
    const auto& merges = model["merges"];
    merge_ranks_.reserve(merges.size() * 2);
    merge_result_.reserve(merges.size() * 2);
    std::uint32_t rank = 0;
    for (const auto& m : merges) {
      std::string a, b;
      if (m.is_array() && m.size() == 2) {
        a = m[0].get<std::string>();
        b = m[1].get<std::string>();
      } else if (m.is_string()) {
        const std::string s = m.get<std::string>();
        const auto sp = s.find(' ');
        if (sp == std::string::npos) {
          ++rank;
          continue;
        }
        a = s.substr(0, sp);
        b = s.substr(sp + 1);
      } else {
        ++rank;
        continue;
      }
      auto ita = piece_to_id_.find(a);
      auto itb = piece_to_id_.find(b);
      auto itab = piece_to_id_.find(a + b);
      if (ita != piece_to_id_.end() && itb != piece_to_id_.end() && itab != piece_to_id_.end()) {
        const std::uint64_t k = pair_key(ita->second, itb->second);
        merge_ranks_.emplace(k, rank);
        merge_result_.emplace(k, itab->second);
      }
      ++rank;
    }
  }
}

std::int32_t Tokenizer::token_to_id(std::string_view token) const {
  const std::string key(token);
  if (auto it = special_to_id_.find(key); it != special_to_id_.end()) return it->second;
  if (auto it = piece_to_id_.find(key); it != piece_to_id_.end()) return it->second;
  return -1;
}

bool Tokenizer::is_special(std::int32_t id) const noexcept {
  return id >= 0 && static_cast<std::size_t>(id) < id_is_special_.size() &&
         id_is_special_[static_cast<std::size_t>(id)];
}

void Tokenizer::bpe_encode_chunk(std::string_view raw_bytes, std::vector<std::int32_t>& out) const {
  if (raw_bytes.empty()) return;

  // Fast path: whole chunk directly in vocab
  const auto& bt = byte_tables();
  std::string bl;
  bl.reserve(raw_bytes.size() * 2);
  for (unsigned char c : raw_bytes) {
    bl.append(bt.byte_to_utf8[c]);
  }
  if (auto it = piece_to_id_.find(bl); it != piece_to_id_.end()) {
    out.push_back(it->second);
    return;
  }

  std::vector<std::int32_t> syms;
  syms.reserve(raw_bytes.size());
  for (unsigned char c : raw_bytes) {
    const std::int32_t id = byte_to_id_[c];
    if (id >= 0) syms.push_back(id);
  }
  if (syms.size() <= 1) {
    out.insert(out.end(), syms.begin(), syms.end());
    return;
  }

  while (syms.size() > 1) {
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    std::int32_t best_a = -1, best_b = -1, best_res = -1;
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
      const std::uint64_t k = pair_key(syms[i], syms[i + 1]);
      auto it = merge_ranks_.find(k);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_a = syms[i];
        best_b = syms[i + 1];
        best_res = merge_result_.at(k);
      }
    }
    if (best_rank == std::numeric_limits<std::uint32_t>::max()) break;

    std::size_t w = 0;
    for (std::size_t i = 0; i < syms.size();) {
      if (i + 1 < syms.size() && syms[i] == best_a && syms[i + 1] == best_b) {
        syms[w++] = best_res;
        i += 2;
      } else {
        syms[w++] = syms[i++];
      }
    }
    syms.resize(w);
  }

  out.insert(out.end(), syms.begin(), syms.end());
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<std::int32_t>& out) const {
  std::size_t pos = 0;
  const std::size_t N = text.size();
  while (pos < N) {
    const std::size_t next = match_muse_piece(text, pos);
    const std::size_t end = (next > pos) ? next : (pos + 1);
    bpe_encode_chunk(text.substr(pos, end - pos), out);
    pos = end;
  }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool add_bos,
                                            bool allow_special) const {
  std::vector<std::int32_t> out;
  out.reserve(text.size() / 3 + 4);
  if (add_bos) out.push_back(bos_id_);
  if (!allow_special || special_tokens_sorted_.empty()) {
    encode_ordinary(text, out);
    return out;
  }

  // Scan for `<|` delimiters (all Muse Glimmer special tokens start with `<|`).
  std::size_t pos = 0;
  std::size_t seg_start = 0;
  const std::size_t N = text.size();
  while (pos < N) {
    const std::size_t hit = text.find("<|", pos);
    if (hit == std::string_view::npos) break;
    const std::size_t close = text.find("|>", hit + 2);
    if (close != std::string_view::npos && close - hit <= 64) {
      const std::string cand(text.substr(hit, close + 2 - hit));
      auto it = special_to_id_.find(cand);
      if (it != special_to_id_.end()) {
        if (hit > seg_start) {
          encode_ordinary(text.substr(seg_start, hit - seg_start), out);
        }
        out.push_back(it->second);
        pos = close + 2;
        seg_start = pos;
        continue;
      }
    }
    pos = hit + 2;
  }
  if (seg_start < N) {
    encode_ordinary(text.substr(seg_start), out);
  }
  return out;
}

std::string Tokenizer::decode_token(std::int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<std::size_t>(id) >= id_to_piece_.size()) return {};
  if (skip_special && id_is_special_[static_cast<std::size_t>(id)]) return {};
  return id_to_piece_[static_cast<std::size_t>(id)];
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids, bool skip_special) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (std::int32_t id : ids) {
    out.append(decode_token(id, skip_special));
  }
  return out;
}

std::string Tokenizer::StreamDecoder::push(const Tokenizer& tok, std::int32_t id,
                                           bool skip_special) {
  pending_bytes.append(tok.decode_token(id, skip_special));
  const std::size_t ok = utf8_complete_prefix_len(pending_bytes);
  if (ok == 0) return {};
  std::string emit = pending_bytes.substr(0, ok);
  pending_bytes.erase(0, ok);
  return emit;
}

std::string Tokenizer::StreamDecoder::flush() {
  std::string out = std::move(pending_bytes);
  pending_bytes.clear();
  return out;
}

}  // namespace mask::text
