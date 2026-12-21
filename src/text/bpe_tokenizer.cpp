#include "text/bpe_tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace autobrane {

namespace {

std::string cp_to_utf8(uint32_t cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

uint64_t pair_key(int32_t a, int32_t b) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

}  // namespace

void BpeTokenizer::init_byte_maps() {
  bool direct[256] = {};
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;

  uint32_t extra = 256;
  for (int b = 0; b < 256; ++b) {
    const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (extra++);
    const std::string u = cp_to_utf8(cp);
    byte_to_unicode_[b] = u;
    unicode_to_byte_[u] = static_cast<uint8_t>(b);
  }
}

BpeTokenizer BpeTokenizer::load(const std::filesystem::path& model_dir_or_file) {
  BpeTokenizer tok;
  tok.init_byte_maps();

  std::filesystem::path tok_path = model_dir_or_file;
  std::filesystem::path cfg_dir = model_dir_or_file.parent_path();
  if (std::filesystem::is_directory(model_dir_or_file)) {
    cfg_dir = model_dir_or_file;
    tok_path = model_dir_or_file / "tokenizer.json";
  }

  std::ifstream ifs(tok_path);
  if (!ifs) throw std::runtime_error("Cannot open tokenizer.json: " + tok_path.string());
  const auto j = nlohmann::json::parse(ifs);

  if (j.contains("model") && j["model"].contains("vocab") && j["model"]["vocab"].is_object()) {
    const auto& vocab = j["model"]["vocab"];
    int32_t max_id = 0;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
      max_id = std::max(max_id, it.value().get<int32_t>());
    }
    tok.id_to_token_.resize(static_cast<std::size_t>(max_id + 1));
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
      const int32_t id = it.value().get<int32_t>();
      tok.id_to_token_[static_cast<std::size_t>(id)] = it.key();
      tok.token_to_id_[it.key()] = id;
    }
  }

  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (const auto& at : j["added_tokens"]) {
      const int32_t id = at.value("id", -1);
      const std::string content = at.value("content", "");
      if (id < 0 || content.empty()) continue;
      if (static_cast<std::size_t>(id) >= tok.id_to_token_.size()) {
        tok.id_to_token_.resize(static_cast<std::size_t>(id + 1));
      }
      tok.id_to_token_[static_cast<std::size_t>(id)] = content;
      tok.token_to_id_[content] = id;
      if (at.value("special", false)) {
        tok.special_tokens_[content] = id;
        tok.special_ordered_.push_back(content);
      }
    }
    std::sort(tok.special_ordered_.begin(), tok.special_ordered_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
  }

  if (j.contains("model") && j["model"].contains("merges") && j["model"]["merges"].is_array()) {
    int32_t rank = 0;
    for (const auto& m : j["model"]["merges"]) {
      std::string a, b;
      if (m.is_string()) {
        const auto s = m.get<std::string>();
        const auto sp = s.find(' ');
        if (sp == std::string::npos) continue;
        a = s.substr(0, sp);
        b = s.substr(sp + 1);
      } else if (m.is_array() && m.size() == 2) {
        a = m[0].get<std::string>();
        b = m[1].get<std::string>();
      }
      auto ia = tok.token_to_id_.find(a);
      auto ib = tok.token_to_id_.find(b);
      if (ia != tok.token_to_id_.end() && ib != tok.token_to_id_.end()) {
        tok.merge_ranks_[pair_key(ia->second, ib->second)] = rank++;
      }
    }
  }

  // Read BOS/EOS from config.json if present
  const auto cfg_path = cfg_dir / "config.json";
  if (std::filesystem::exists(cfg_path)) {
    try {
      std::ifstream cf(cfg_path);
      const auto cj = nlohmann::json::parse(cf);
      if (cj.contains("bos_token_id") && cj["bos_token_id"].is_number_integer()) {
        tok.bos_id_ = cj["bos_token_id"].get<int32_t>();
      }
      if (cj.contains("eos_token_id")) {
        if (cj["eos_token_id"].is_number_integer()) tok.eos_id_ = cj["eos_token_id"].get<int32_t>();
        else if (cj["eos_token_id"].is_array() && !cj["eos_token_id"].empty()) {
          tok.eos_id_ = cj["eos_token_id"][0].get<int32_t>();
        }
      }
    } catch (...) {
    }
  }
  return tok;
}

std::vector<int32_t> BpeTokenizer::bpe_encode_piece(std::string_view piece) const {
  if (piece.empty()) return {};
  std::vector<int32_t> ids;
  ids.reserve(piece.size());
  for (unsigned char b : piece) {
    auto it = token_to_id_.find(byte_to_unicode_[b]);
    if (it != token_to_id_.end()) ids.push_back(it->second);
  }
  if (ids.size() < 2) return ids;

  while (ids.size() >= 2) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    std::size_t best_idx = std::string::npos;
    int32_t best_merged = -1;

    for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
      auto it = merge_ranks_.find(pair_key(ids[i], ids[i + 1]));
      if (it != merge_ranks_.end() && it->second < best_rank) {
        const std::string merged_str = id_to_token_[ids[i]] + id_to_token_[ids[i + 1]];
        auto mit = token_to_id_.find(merged_str);
        if (mit != token_to_id_.end()) {
          best_rank = it->second;
          best_idx = i;
          best_merged = mit->second;
        }
      }
    }
    if (best_idx == std::string::npos) break;
    ids[best_idx] = best_merged;
    ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
  }
  return ids;
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text, bool allow_special) const {
  std::vector<int32_t> out;
  auto emit_plain = [&](std::string_view chunk) {
    // Simple GPT-2/o200k-style word/whitespace/punctuation splitting
    std::size_t pos = 0;
    while (pos < chunk.size()) {
      std::size_t end = pos + 1;
      const unsigned char c0 = static_cast<unsigned char>(chunk[pos]);
      if (c0 == '\r' || c0 == '\n') {
        while (end < chunk.size() && (chunk[end] == '\r' || chunk[end] == '\n')) ++end;
      } else if (c0 == ' ' && end < chunk.size() &&
                 (std::isalnum(static_cast<unsigned char>(chunk[end])) ||
                  static_cast<unsigned char>(chunk[end]) >= 128)) {
        const bool is_num = std::isdigit(static_cast<unsigned char>(chunk[end])) != 0;
        ++end;
        int digits = is_num ? 1 : 0;
        while (end < chunk.size()) {
          const unsigned char c = static_cast<unsigned char>(chunk[end]);
          if (is_num) {
            if (!std::isdigit(c) || digits >= 3) break;
            ++digits;
          } else {
            if (!(std::isalpha(c) || c >= 128)) break;
          }
          ++end;
        }
      } else if (std::isalpha(c0) || c0 >= 128) {
        while (end < chunk.size() &&
               (std::isalpha(static_cast<unsigned char>(chunk[end])) ||
                static_cast<unsigned char>(chunk[end]) >= 128)) {
          ++end;
        }
      } else if (std::isdigit(c0)) {
        int digits = 1;
        while (end < chunk.size() && std::isdigit(static_cast<unsigned char>(chunk[end])) &&
               digits < 3) {
          ++end;
          ++digits;
        }
      }
      auto piece_ids = bpe_encode_piece(chunk.substr(pos, end - pos));
      out.insert(out.end(), piece_ids.begin(), piece_ids.end());
      pos = end;
    }
  };

  if (!allow_special || special_ordered_.empty()) {
    emit_plain(text);
    return out;
  }

  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t next_sp = std::string::npos;
    std::string matched;
    for (const auto& sp : special_ordered_) {
      const std::size_t found = text.find(sp, pos);
      if (found != std::string::npos && (next_sp == std::string::npos || found < next_sp)) {
        next_sp = found;
        matched = sp;
      }
    }
    if (next_sp == std::string::npos) {
      emit_plain(text.substr(pos));
      break;
    }
    if (next_sp > pos) emit_plain(text.substr(pos, next_sp - pos));
    out.push_back(special_tokens_.at(matched));
    pos = next_sp + matched.size();
  }
  return out;
}

std::string BpeTokenizer::decode_token(int32_t id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) return {};
  const auto& tok = id_to_token_[static_cast<std::size_t>(id)];
  if (special_tokens_.count(tok)) return tok;
  if (!byte_level_) return tok;

  std::string out;
  out.reserve(tok.size());
  for (std::size_t i = 0; i < tok.size();) {
    const unsigned char c = static_cast<unsigned char>(tok[i]);
    std::size_t len = 1;
    if ((c & 0xE0) == 0xC0) len = 2;
    else if ((c & 0xF0) == 0xE0) len = 3;
    else if ((c & 0xF8) == 0xF0) len = 4;
    if (i + len > tok.size()) len = 1;
    const std::string sym = tok.substr(i, len);
    auto it = unicode_to_byte_.find(sym);
    if (it != unicode_to_byte_.end()) out.push_back(static_cast<char>(it->second));
    else out.append(sym);
    i += len;
  }
  return out;
}

std::string BpeTokenizer::decode(std::span<const int32_t> ids) const {
  std::string out;
  for (int32_t id : ids) out += decode_token(id);
  return out;
}

std::optional<int32_t> BpeTokenizer::token_id(std::string_view token) const {
  auto it = token_to_id_.find(std::string(token));
  if (it == token_to_id_.end()) return std::nullopt;
  return it->second;
}

}  // namespace autobrane
