#include "text/tokenizer.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace qwunner::text {
namespace {

std::string base64_decode(std::string_view s) {
  static constexpr std::int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::string out;
  out.reserve((s.size() * 3) / 4);
  int val = 0, valb = -8;
  for (unsigned char c : s) {
    if (c == '=') break;
    const int d = kDec[c];
    if (d < 0) continue;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

struct Cp {
  std::int32_t code = 0;
  std::size_t off = 0;
  std::size_t len = 0;
};

Cp next_cp(std::string_view s, std::size_t pos) {
  utf8proc_int32_t cp = 0;
  const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(s.data() + pos),
                                  static_cast<utf8proc_ssize_t>(s.size() - pos), &cp);
  if (n <= 0) return {static_cast<unsigned char>(s[pos]), pos, 1};
  return {cp, pos, static_cast<std::size_t>(n)};
}

bool is_letter_or_mark(std::int32_t cp) {
  const auto cat = utf8proc_category(cp);
  return (cat >= UTF8PROC_CATEGORY_LU && cat <= UTF8PROC_CATEGORY_LO) ||
         (cat >= UTF8PROC_CATEGORY_MN && cat <= UTF8PROC_CATEGORY_ME);
}

bool is_number(std::int32_t cp) {
  const auto cat = utf8proc_category(cp);
  return cat >= UTF8PROC_CATEGORY_ND && cat <= UTF8PROC_CATEGORY_NO;
}

bool is_space(std::int32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
  const auto cat = utf8proc_category(cp);
  return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL || cat == UTF8PROC_CATEGORY_ZP;
}

bool is_newline(std::int32_t cp) { return cp == '\n' || cp == '\r'; }

// Hand-written matcher for Qwen4's exact `pat_str`:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   |\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
std::size_t match_qwen4_piece(std::string_view s, std::size_t start) {
  const std::size_t N = s.size();
  // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (s[start] == '\'' && start + 1 < N) {
    auto lo = [](char c) -> char { return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c; };
    const char c1 = lo(s[start + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return start + 2;
    if (start + 2 < N) {
      const char c2 = lo(s[start + 2]);
      if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
        return start + 3;
      }
    }
  }

  const Cp first = next_cp(s, start);

  // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  if (is_letter_or_mark(first.code)) {
    std::size_t p = start + first.len;
    while (p < N) {
      const Cp c = next_cp(s, p);
      if (!is_letter_or_mark(c.code)) break;
      p += c.len;
    }
    return p;
  }
  if (!is_newline(first.code) && !is_number(first.code) && start + first.len < N) {
    const Cp second = next_cp(s, start + first.len);
    if (is_letter_or_mark(second.code)) {
      std::size_t p = start + first.len + second.len;
      while (p < N) {
        const Cp c = next_cp(s, p);
        if (!is_letter_or_mark(c.code)) break;
        p += c.len;
      }
      return p;
    }
  }

  // 3. \p{N} (single digit/number codepoint!)
  if (is_number(first.code)) return start + first.len;

  // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  auto is_punct = [](std::int32_t cp) {
    return !is_space(cp) && !is_letter_or_mark(cp) && !is_number(cp);
  };
  {
    std::size_t p = start;
    if (first.code == ' ' && start + first.len < N) {
      const Cp second = next_cp(s, start + first.len);
      if (is_punct(second.code)) p = start + first.len;
    }
    if (p < N) {
      const Cp cur = next_cp(s, p);
      if (is_punct(cur.code)) {
        p += cur.len;
        while (p < N) {
          const Cp c = next_cp(s, p);
          if (!is_punct(c.code)) break;
          p += c.len;
        }
        while (p < N && (s[p] == '\r' || s[p] == '\n')) ++p;
        return p;
      }
    }
  }

  // 5 & 6 & 7. Whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
  if (is_space(first.code)) {
    std::size_t p = start;
    std::size_t last_nl_end = 0;
    while (p < N) {
      const Cp c = next_cp(s, p);
      if (!is_space(c.code)) break;
      p += c.len;
      if (is_newline(c.code)) last_nl_end = p;
    }
    if (last_nl_end > start) return last_nl_end;
    if (p < N && p - start > first.len) {
      // \s+(?!\S): leave the final whitespace character for the following word.
      std::size_t prev = start;
      std::size_t q = start;
      while (q < p) {
        prev = q;
        q += next_cp(s, q).len;
      }
      if (prev > start) return prev;
    }
    return p;
  }

  return start + first.len;
}

}  // namespace

Tokenizer Tokenizer::from_tiktoken_lines(std::string_view tiktoken_data,
                                         std::vector<AddedToken> added) {
  Tokenizer tok;
  std::int32_t max_id = -1;
  std::size_t pos = 0;
  while (pos < tiktoken_data.size()) {
    std::size_t nl = tiktoken_data.find('\n', pos);
    if (nl == std::string_view::npos) nl = tiktoken_data.size();
    std::string_view line = tiktoken_data.substr(pos, nl - pos);
    pos = nl + 1;
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
    if (line.empty()) continue;
    const std::size_t sp = line.find(' ');
    if (sp == std::string_view::npos) continue;
    const std::string bytes = base64_decode(line.substr(0, sp));
    const std::int32_t rank = std::stoi(std::string(line.substr(sp + 1)));
    tok.bytes_to_rank_[bytes] = rank;
    if (rank > max_id) max_id = rank;
  }
  for (const auto& a : added) {
    if (a.id > max_id) max_id = a.id;
  }
  tok.id_to_bytes_.resize(static_cast<std::size_t>(max_id + 1));
  for (const auto& [bytes, rank] : tok.bytes_to_rank_) {
    tok.id_to_bytes_[static_cast<std::size_t>(rank)] = bytes;
  }
  tok.added_tokens_ = std::move(added);
  for (const auto& a : tok.added_tokens_) {
    if (a.id >= 0 && static_cast<std::size_t>(a.id) < tok.id_to_bytes_.size()) {
      tok.id_to_bytes_[static_cast<std::size_t>(a.id)] = a.content;
    }
    tok.special_to_id_[a.content] = a.id;
    tok.max_special_len_ = std::max(tok.max_special_len_, a.content.size());
  }
  return tok;
}

Tokenizer Tokenizer::load(const std::filesystem::path& model_dir) {
  const auto tt_path = model_dir / "tiktoken.model";
  std::ifstream in(tt_path, std::ios::binary);
  if (!in) throw std::runtime_error("tokenizer: cannot open " + tt_path.string());
  std::ostringstream ss;
  ss << in.rdbuf();

  std::vector<AddedToken> added;
  const auto cfg_path = model_dir / "tokenizer_config.json";
  if (std::filesystem::exists(cfg_path)) {
    std::ifstream cin(cfg_path);
    nlohmann::json j;
    cin >> j;
    if (j.contains("added_tokens_decoder") && j["added_tokens_decoder"].is_object()) {
      for (auto it = j["added_tokens_decoder"].begin(); it != j["added_tokens_decoder"].end(); ++it) {
        AddedToken a;
        a.id = std::stoi(it.key());
        a.content = it.value().at("content").get<std::string>();
        a.special = it.value().value("special", true);
        added.push_back(std::move(a));
      }
    }
  }
  return from_tiktoken_lines(ss.str(), std::move(added));
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const {
  if (piece.empty()) return;
  auto direct = bytes_to_rank_.find(std::string(piece));
  if (direct != bytes_to_rank_.end()) {
    out.push_back(direct->second);
    return;
  }

  // Standard tiktoken BPE merge loop over byte-slice boundaries.
  std::vector<std::size_t> parts;
  parts.reserve(piece.size() + 1);
  for (std::size_t i = 0; i <= piece.size(); ++i) parts.push_back(i);

  auto pair_rank = [&](std::size_t i) -> std::int32_t {
    if (i + 2 >= parts.size()) return std::numeric_limits<std::int32_t>::max();
    auto it = bytes_to_rank_.find(std::string(piece.substr(parts[i], parts[i + 2] - parts[i])));
    return (it == bytes_to_rank_.end()) ? std::numeric_limits<std::int32_t>::max() : it->second;
  };

  std::vector<std::int32_t> ranks(piece.size());
  for (std::size_t i = 0; i < piece.size(); ++i) ranks[i] = pair_rank(i);

  while (parts.size() > 2) {
    std::int32_t best_r = std::numeric_limits<std::int32_t>::max();
    std::size_t best_i = 0;
    for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
      if (ranks[i] < best_r) {
        best_r = ranks[i];
        best_i = i;
      }
    }
    if (best_r == std::numeric_limits<std::int32_t>::max()) break;
    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    ranks.erase(ranks.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    if (best_i > 0) ranks[best_i - 1] = pair_rank(best_i - 1);
    if (best_i < ranks.size()) ranks[best_i] = pair_rank(best_i);
  }

  for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
    const std::string sub(piece.substr(parts[i], parts[i + 1] - parts[i]));
    auto it = bytes_to_rank_.find(sub);
    if (it != bytes_to_rank_.end()) out.push_back(it->second);
  }
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<std::int32_t>& out) const {
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t end = match_qwen4_piece(text, pos);
    encode_piece(text.substr(pos, end - pos), out);
    pos = end;
  }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool allow_special) const {
  std::vector<std::int32_t> out;
  if (!allow_special || special_to_id_.empty()) {
    encode_ordinary(text, out);
    return out;
  }
  std::size_t pos = 0, seg_start = 0;
  while (pos < text.size()) {
    std::int32_t matched_id = -1;
    std::size_t matched_len = 0;
    const std::size_t max_l = std::min(max_special_len_, text.size() - pos);
    // Longest special token match at pos (fast check: Qwen4 specials all start with '<').
    if (text[pos] == '<') {
      for (const auto& a : added_tokens_) {
        if (a.content.size() <= max_l && a.content.size() > matched_len &&
            text.substr(pos, a.content.size()) == a.content) {
          matched_id = a.id;
          matched_len = a.content.size();
        }
      }
    }
    if (matched_len > 0) {
      if (pos > seg_start) encode_ordinary(text.substr(seg_start, pos - seg_start), out);
      out.push_back(matched_id);
      pos += matched_len;
      seg_start = pos;
    } else {
      ++pos;
    }
  }
  if (seg_start < text.size()) encode_ordinary(text.substr(seg_start), out);
  return out;
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids) const {
  std::string out;
  for (auto id : ids) {
    if (id >= 0 && static_cast<std::size_t>(id) < id_to_bytes_.size()) {
      out += id_to_bytes_[static_cast<std::size_t>(id)];
    }
  }
  return out;
}

std::string Tokenizer::token_bytes(std::int32_t id) const {
  if (id >= 0 && static_cast<std::size_t>(id) < id_to_bytes_.size()) {
    return id_to_bytes_[static_cast<std::size_t>(id)];
  }
  return {};
}

std::optional<std::int32_t> Tokenizer::token_id(std::string_view special_text) const {
  auto it = special_to_id_.find(std::string(special_text));
  if (it == special_to_id_.end()) return std::nullopt;
  return it->second;
}

}  // namespace qwunner::text
