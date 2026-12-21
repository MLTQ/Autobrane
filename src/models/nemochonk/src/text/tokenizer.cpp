#include "text/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

namespace lechaton::text {

namespace {

std::string base64_decode(std::string_view in) {
  static constexpr std::int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::string out;
  out.reserve((in.size() * 3) / 4);
  std::uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : in) {
    const std::int8_t d = kDec[c];
    if (d == -1) continue;
    if (d == -2) break;
    val = (val << 6) | static_cast<std::uint32_t>(d);
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<char>((val >> bits) & 0xFFu));
      bits -= 8;
    }
  }
  return out;
}

struct CpInfo {
  std::size_t off;
  std::size_t len;
  utf8proc_int32_t cp;
  utf8proc_category_t cat;
};

inline bool is_letter(utf8proc_category_t cat) noexcept {
  return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LL ||
         cat == UTF8PROC_CATEGORY_LT || cat == UTF8PROC_CATEGORY_LM ||
         cat == UTF8PROC_CATEGORY_LO;
}
inline bool is_upper_tmo(utf8proc_category_t cat) noexcept {
  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
  return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LT ||
         cat == UTF8PROC_CATEGORY_LM || cat == UTF8PROC_CATEGORY_LO ||
         cat == UTF8PROC_CATEGORY_MN || cat == UTF8PROC_CATEGORY_MC ||
         cat == UTF8PROC_CATEGORY_ME;
}
inline bool is_lower_mo(utf8proc_category_t cat) noexcept {
  // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  return cat == UTF8PROC_CATEGORY_LL || cat == UTF8PROC_CATEGORY_LM ||
         cat == UTF8PROC_CATEGORY_LO || cat == UTF8PROC_CATEGORY_MN ||
         cat == UTF8PROC_CATEGORY_MC || cat == UTF8PROC_CATEGORY_ME;
}
inline bool is_number(utf8proc_category_t cat) noexcept {
  return cat == UTF8PROC_CATEGORY_ND || cat == UTF8PROC_CATEGORY_NL ||
         cat == UTF8PROC_CATEGORY_NO;
}
inline bool is_ws(utf8proc_int32_t cp, utf8proc_category_t cat) noexcept {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
      cp == 0x85 || cp == 0xA0) {
    return true;
  }
  return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL || cat == UTF8PROC_CATEGORY_ZP;
}
inline bool is_rn(utf8proc_int32_t cp) noexcept { return cp == '\r' || cp == '\n'; }

std::vector<CpInfo> decode_utf8(std::string_view s) {
  std::vector<CpInfo> cps;
  cps.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    utf8proc_int32_t cp = 0;
    utf8proc_ssize_t n = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(s.data() + i),
        static_cast<utf8proc_ssize_t>(s.size() - i), &cp);
    if (n <= 0 || cp < 0) {
      cps.push_back({i, 1, static_cast<unsigned char>(s[i]), UTF8PROC_CATEGORY_CN});
      i += 1;
    } else {
      cps.push_back({i, static_cast<std::size_t>(n), cp, utf8proc_category(cp)});
      i += static_cast<std::size_t>(n);
    }
  }
  return cps;
}

}  // namespace

// Exact implementation of Tekken v15 regex pattern:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
// | \p{N}{1,2}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
std::vector<std::string_view> TekkenTokenizer::split_tekken_v15(std::string_view text) {
  std::vector<std::string_view> out;
  if (text.empty()) return out;
  const auto cps = decode_utf8(text);
  const std::size_t N = cps.size();
  std::size_t pos = 0;

  auto emit = [&](std::size_t a, std::size_t b) {
    const std::size_t start_byte = cps[a].off;
    const std::size_t end_byte = (b < N) ? cps[b].off : text.size();
    out.push_back(text.substr(start_byte, end_byte - start_byte));
  };

  while (pos < N) {
    std::size_t end = pos;

    // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    auto try_word_alt1 = [&](std::size_t p) -> std::size_t {
      std::size_t j = p;
      bool took_prefix = false;
      if (j < N && !is_rn(cps[j].cp) && !is_letter(cps[j].cat) && !is_number(cps[j].cat)) {
        took_prefix = true;
        j++;
      }
      // Greedy match upper_tmo* then lower_mo+, backtracking upper_tmo if needed so lower_mo+ is non-empty.
      std::size_t k = j;
      while (k < N && is_upper_tmo(cps[k].cat)) k++;
      // Try from largest k down to j to find longest match with non-empty lower_mo+
      std::size_t best = 0;
      for (std::size_t split = k + 1; split-- > j;) {
        if (split < N && is_lower_mo(cps[split].cat)) {
          std::size_t m = split;
          while (m < N && is_lower_mo(cps[m].cat)) m++;
          if (m > best) best = m;
          break;
        }
      }
      if (best > 0) return best;
      if (took_prefix) {
        // Retry without optional prefix? Only if prefix itself were upper/lower (which it wasn't).
      }
      return 0;
    };

    auto try_word_alt2 = [&](std::size_t p) -> std::size_t {
      std::size_t j = p;
      if (j < N && !is_rn(cps[j].cp) && !is_letter(cps[j].cat) && !is_number(cps[j].cat)) {
        j++;
      }
      if (j < N && is_upper_tmo(cps[j].cat)) {
        std::size_t k = j;
        while (k < N && is_upper_tmo(cps[k].cat)) k++;
        while (k < N && is_lower_mo(cps[k].cat)) k++;
        return k;
      }
      return 0;
    };

    if (std::size_t m1 = try_word_alt1(pos); m1 > pos) {
      end = m1;
    } else if (std::size_t m2 = try_word_alt2(pos); m2 > pos) {
      end = m2;
    } else if (is_number(cps[pos].cat)) {
      // Alt 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))  |  Alt 4: \p{N}{1,2}
      // Count consecutive numbers from pos:
      std::size_t run = pos;
      while (run < N && is_number(cps[run].cat)) run++;
      const std::size_t rem = run - pos;
      const std::size_t take = (rem % 3 == 0) ? 3 : (rem % 3);
      end = pos + take;
    } else {
      // Alt 5: " ?[^\s\p{L}\p{N}]+[\r\n/]*"
      std::size_t j = pos;
      if (cps[j].cp == ' ' && j + 1 < N && !is_ws(cps[j + 1].cp, cps[j + 1].cat) &&
          !is_letter(cps[j + 1].cat) && !is_number(cps[j + 1].cat)) {
        j++;
      }
      if (j < N && !is_ws(cps[j].cp, cps[j].cat) && !is_letter(cps[j].cat) &&
          !is_number(cps[j].cat)) {
        while (j < N && !is_ws(cps[j].cp, cps[j].cat) && !is_letter(cps[j].cat) &&
               !is_number(cps[j].cat)) {
          j++;
        }
        while (j < N && (cps[j].cp == '\r' || cps[j].cp == '\n' || cps[j].cp == '/')) {
          j++;
        }
        end = j;
      } else if (is_ws(cps[pos].cp, cps[pos].cat)) {
        // Alt 6: \s*[\r\n]+
        std::size_t last_rn = std::string::npos;
        std::size_t k = pos;
        while (k < N && is_ws(cps[k].cp, cps[k].cat)) {
          if (is_rn(cps[k].cp)) last_rn = k;
          k++;
        }
        if (last_rn != std::string::npos) {
          end = last_rn + 1;
        } else if (k < N && k - pos > 1) {
          // Alt 7: \s+(?!\S) -> all spaces except the last one before a non-space
          end = k - 1;
        } else {
          // Alt 8: \s+
          end = k;
        }
      } else {
        end = pos + 1;
      }
    }

    emit(pos, end);
    pos = end;
  }
  return out;
}

TekkenTokenizer TekkenTokenizer::from_json_string(std::string_view json_str) {
  const auto j = nlohmann::json::parse(json_str);
  TekkenTokenizer tok;

  const auto& cfg = j.at("config");
  tok.version_ = cfg.value("version", std::string("v15"));
  tok.vocab_size_ = cfg.value("default_vocab_size", cfg.value("num_vocab_tokens", 262144));
  tok.num_special_tokens_ = cfg.value("default_num_special_tokens", 1000);

  tok.id_to_bytes_.assign(static_cast<std::size_t>(tok.vocab_size_), "");
  tok.id_is_control_.assign(static_cast<std::size_t>(tok.vocab_size_), false);

  // 1. Load special tokens [0 .. num_special_tokens - 1]
  if (j.contains("special_tokens") && j["special_tokens"].is_array()) {
    for (const auto& st : j["special_tokens"]) {
      const std::int32_t id = st.at("rank").get<std::int32_t>();
      if (id < 0 || id >= tok.num_special_tokens_) continue;
      SpecialTokenInfo info;
      info.id = id;
      info.token_str = st.at("token_str").get<std::string>();
      info.is_control = st.value("is_control", true);
      tok.id_to_bytes_[static_cast<std::size_t>(id)] = info.token_str;
      tok.id_is_control_[static_cast<std::size_t>(id)] = info.is_control;
      tok.special_to_id_[info.token_str] = id;
      if (info.token_str.size() > tok.max_special_len_) {
        tok.max_special_len_ = info.token_str.size();
      }
      tok.special_tokens_.push_back(std::move(info));
    }
  }
  // Fill any missing special token slots with <SPECIAL_i>
  for (std::int32_t i = 0; i < tok.num_special_tokens_; ++i) {
    if (tok.id_to_bytes_[static_cast<std::size_t>(i)].empty()) {
      std::string name = "<SPECIAL_" + std::to_string(i) + ">";
      tok.id_to_bytes_[static_cast<std::size_t>(i)] = name;
      tok.id_is_control_[static_cast<std::size_t>(i)] = true;
      tok.special_to_id_[name] = i;
      if (name.size() > tok.max_special_len_) tok.max_special_len_ = name.size();
    }
  }

  // 2. Load inner BPE vocabulary [0 .. vocab_size - num_special_tokens)
  const std::int32_t inner_vocab = tok.vocab_size_ - tok.num_special_tokens_;
  const auto& vocab = j.at("vocab");
  tok.bytes_to_rank_.reserve(static_cast<std::size_t>(std::min<std::size_t>(
      vocab.size(), static_cast<std::size_t>(std::max(0, inner_vocab)))));

  for (const auto& entry : vocab) {
    const std::int32_t rank = entry.at("rank").get<std::int32_t>();
    if (rank < 0 || rank >= inner_vocab) continue;
    std::string raw = base64_decode(entry.at("token_bytes").get<std::string>());
    tok.id_to_bytes_[static_cast<std::size_t>(rank + tok.num_special_tokens_)] = raw;
    tok.bytes_to_rank_.emplace(std::move(raw), rank);
  }

  tok.resolve_known_specials();
  return tok;
}

TekkenTokenizer TekkenTokenizer::load_from_file(const std::string& tekken_json_path) {
  std::ifstream ifs(tekken_json_path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("TekkenTokenizer: failed to open " + tekken_json_path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return from_json_string(oss.str());
}

TekkenTokenizer TekkenTokenizer::load_from_dir(const std::string& model_dir) {
  const std::filesystem::path p = std::filesystem::path(model_dir) / "tekken.json";
  return load_from_file(p.string());
}

void TekkenTokenizer::resolve_known_specials() {
  auto lookup = [&](std::string_view s, std::int32_t& dst) {
    auto it = special_to_id_.find(std::string(s));
    if (it != special_to_id_.end()) dst = it->second;
  };
  lookup("<unk>", id_unk_);
  lookup("<s>", id_bos_);
  lookup("</s>", id_eos_);
  lookup("[INST]", id_inst_start_);
  lookup("[/INST]", id_inst_end_);
  lookup("[AVAILABLE_TOOLS]", id_avail_tools_start_);
  lookup("[/AVAILABLE_TOOLS]", id_avail_tools_end_);
  lookup("[TOOL_RESULTS]", id_tool_results_start_);
  lookup("[/TOOL_RESULTS]", id_tool_results_end_);
  lookup("[TOOL_CALLS]", id_tool_calls_);
  lookup("[IMG]", id_img_);
  lookup("<pad>", id_pad_);
  lookup("[IMG_BREAK]", id_img_break_);
  lookup("[IMG_END]", id_img_end_);
  lookup("[SYSTEM_PROMPT]", id_sys_start_);
  lookup("[/SYSTEM_PROMPT]", id_sys_end_);
  lookup("[ARGS]", id_args_);
  lookup("[CALL_ID]", id_call_id_);
  lookup("[THINK]", id_think_start_);
  lookup("[/THINK]", id_think_end_);
  lookup("[MODEL_SETTINGS]", id_settings_start_);
  lookup("[/MODEL_SETTINGS]", id_settings_end_);
}

std::optional<std::int32_t> TekkenTokenizer::special_token_id(std::string_view s) const {
  auto it = special_to_id_.find(std::string(s));
  if (it == special_to_id_.end()) return std::nullopt;
  return it->second;
}

bool TekkenTokenizer::is_control(std::int32_t id) const noexcept {
  if (id < 0 || id >= static_cast<std::int32_t>(id_is_control_.size())) return false;
  return id_is_control_[static_cast<std::size_t>(id)];
}

void TekkenTokenizer::bpe_encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const {
  if (piece.empty()) return;

  // Fast path: whole piece is in vocab directly
  {
    auto it = bytes_to_rank_.find(std::string(piece));
    if (it != bytes_to_rank_.end()) {
      out.push_back(it->second + num_special_tokens_);
      return;
    }
  }
  if (piece.size() == 1) {
    // Byte fallback (ranks 0..255 are raw single bytes in Tekken!)
    const unsigned char b = static_cast<unsigned char>(piece[0]);
    out.push_back(static_cast<std::int32_t>(b) + num_special_tokens_);
    return;
  }

  // Tiktoken rank-ordered greedy BPE merge over byte ranges
  struct Part {
    std::size_t start;
    std::int32_t rank;
  };
  constexpr std::int32_t kInf = std::numeric_limits<std::int32_t>::max();
  std::vector<Part> parts;
  parts.reserve(piece.size() + 1);
  for (std::size_t i = 0; i < piece.size(); ++i) {
    parts.push_back({i, kInf});
  }
  parts.push_back({piece.size(), kInf});

  auto pair_rank = [&](std::size_t idx) -> std::int32_t {
    if (idx + 2 >= parts.size()) return kInf;
    const std::size_t s = parts[idx].start;
    const std::size_t e = parts[idx + 2].start;
    auto it = bytes_to_rank_.find(std::string(piece.substr(s, e - s)));
    return (it != bytes_to_rank_.end()) ? it->second : kInf;
  };

  for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
    parts[i].rank = pair_rank(i);
  }

  while (parts.size() > 2) {
    std::int32_t best_rank = kInf;
    std::size_t best_idx = 0;
    for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
      if (parts[i].rank < best_rank) {
        best_rank = parts[i].rank;
        best_idx = i;
      }
    }
    if (best_rank == kInf) break;
    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    parts[best_idx].rank = pair_rank(best_idx);
    if (best_idx > 0) {
      parts[best_idx - 1].rank = pair_rank(best_idx - 1);
    }
  }

  for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
    const std::size_t s = parts[i].start;
    const std::size_t e = parts[i + 1].start;
    auto it = bytes_to_rank_.find(std::string(piece.substr(s, e - s)));
    if (it != bytes_to_rank_.end()) {
      out.push_back(it->second + num_special_tokens_);
    } else {
      for (std::size_t b = s; b < e; ++b) {
        out.push_back(static_cast<std::int32_t>(static_cast<unsigned char>(piece[b])) +
                      num_special_tokens_);
      }
    }
  }
}

void TekkenTokenizer::encode_ordinary(std::string_view text, std::vector<std::int32_t>& out) const {
  const auto pieces = split_tekken_v15(text);
  for (std::string_view p : pieces) {
    bpe_encode_piece(p, out);
  }
}

std::vector<std::int32_t> TekkenTokenizer::encode(
    std::string_view text, bool add_bos, bool add_eos, bool allow_special) const {
  std::vector<std::int32_t> out;
  out.reserve(text.size() / 3 + 4);
  if (add_bos) out.push_back(id_bos_);

  if (!allow_special || special_to_id_.empty()) {
    encode_ordinary(text, out);
  } else {
    std::size_t pos = 0;
    std::size_t plain_start = 0;
    while (pos < text.size()) {
      // Only check special tokens at '[' or '<' (all Tekken special tokens start with '[' or '<')
      std::int32_t matched_id = -1;
      std::size_t matched_len = 0;
      if (text[pos] == '[' || text[pos] == '<') {
        const std::size_t max_len = std::min(max_special_len_, text.size() - pos);
        for (std::size_t len = max_len; len >= 3; --len) {
          const char last = text[pos + len - 1];
          if (last != ']' && last != '>') continue;
          auto it = special_to_id_.find(std::string(text.substr(pos, len)));
          if (it != special_to_id_.end()) {
            matched_id = it->second;
            matched_len = len;
            break;
          }
        }
      }
      if (matched_id >= 0) {
        if (pos > plain_start) {
          encode_ordinary(text.substr(plain_start, pos - plain_start), out);
        }
        out.push_back(matched_id);
        pos += matched_len;
        plain_start = pos;
      } else {
        pos += 1;
      }
    }
    if (plain_start < text.size()) {
      encode_ordinary(text.substr(plain_start), out);
    }
  }

  if (add_eos) out.push_back(id_eos_);
  return out;
}

std::string TekkenTokenizer::decode_token(std::int32_t id, bool skip_special_tokens) const {
  if (id < 0 || id >= static_cast<std::int32_t>(id_to_bytes_.size())) return "";
  if (skip_special_tokens && id < num_special_tokens_) return "";
  return id_to_bytes_[static_cast<std::size_t>(id)];
}

std::string TekkenTokenizer::decode(std::span<const std::int32_t> ids, bool skip_special_tokens) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (std::int32_t id : ids) {
    if (id < 0 || id >= static_cast<std::int32_t>(id_to_bytes_.size())) continue;
    if (skip_special_tokens && id < num_special_tokens_) continue;
    out.append(id_to_bytes_[static_cast<std::size_t>(id)]);
  }
  return out;
}

}  // namespace lechaton::text
