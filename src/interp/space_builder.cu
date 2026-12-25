#include "interp/space_builder.h"
#include "core/safetensors.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace autobrane {

namespace {

using json = nlohmann::json;

inline float bf16_to_f32(uint16_t bits) noexcept {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(float));
  return f;
}

template <typename Fn>
void parallel_for(std::size_t n, Fn&& fn) {
  if (n == 0) return;
  const unsigned hw_t = std::max(1u, std::thread::hardware_concurrency());
  const std::size_t n_threads = std::min<std::size_t>(hw_t, std::max<std::size_t>(1, n / 64));
  if (n_threads <= 1) {
    fn(0, n);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(n_threads);
  const std::size_t chunk = (n + n_threads - 1) / n_threads;
  for (std::size_t t = 0; t < n_threads; ++t) {
    const std::size_t beg = t * chunk;
    if (beg >= n) break;
    const std::size_t end = std::min(n, beg + chunk);
    pool.emplace_back([&, beg, end]() { fn(beg, end); });
  }
  for (auto& th : pool) th.join();
}

// ── UTF-8 + GPT-2 ByteLevel Decoder & 19-Script Category Classifier ──────────────────────────────

const std::array<std::string, 19>& category_names() {
  static const std::array<std::string, 19> kCats = {
      "english/latin",      // 0
      "latin (accented)",   // 1
      "code/markup",        // 2
      "digits",             // 3
      "punctuation/symbol", // 4
      "whitespace",         // 5
      "cjk",                // 6
      "japanese",           // 7
      "korean",             // 8
      "cyrillic",           // 9
      "arabic",             // 10
      "hebrew",             // 11
      "greek",              // 12
      "thai",               // 13
      "indic",              // 14
      "other script",       // 15
      "byte fragment",      // 16
      "special",            // 17
      "padding",            // 18
  };
  return kCats;
}

// Builds GPT-2 bytes_to_unicode inverse map (unicode codepoint -> raw byte).
const std::unordered_map<uint32_t, uint8_t>& gpt2_unicode_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> table = []() {
    std::unordered_map<uint32_t, uint8_t> m;
    std::array<bool, 256> direct{};
    auto mark = [&](int a, int b) {
      for (int c = a; c <= b; ++c) {
        direct[c] = true;
        m[static_cast<uint32_t>(c)] = static_cast<uint8_t>(c);
      }
    };
    mark(33, 126);
    mark(161, 172);
    mark(174, 255);
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
      if (!direct[b]) {
        m[extra++] = static_cast<uint8_t>(b);
      }
    }
    return m;
  }();
  return table;
}

bool decode_next_utf8(const std::string& s, std::size_t& i, uint32_t& cp) {
  if (i >= s.size()) return false;
  const uint8_t b0 = static_cast<uint8_t>(s[i]);
  if (b0 < 0x80) {
    cp = b0;
    i += 1;
    return true;
  }
  if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    if ((b1 & 0xC0) == 0x80) {
      cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      i += 2;
      return true;
    }
  } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      i += 3;
      return true;
    }
  } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
    const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      i += 4;
      return true;
    }
  }
  cp = 0xFFFDu;
  i += 1;
  return false;
}

bool is_valid_utf8(const std::string& s) {
  std::size_t i = 0;
  uint32_t cp = 0;
  while (i < s.size()) {
    if (!decode_next_utf8(s, i, cp)) return false;
  }
  return true;
}

std::string decode_bpe_token_string(const std::string& raw, bool byte_level) {
  if (raw.empty()) return raw;
  // Preserve explicit special tokens verbatim
  if (raw.size() >= 3 &&
      ((raw.front() == '<' && raw.back() == '>') || (raw.front() == '[' && raw.back() == ']'))) {
    return raw;
  }
  if (!byte_level) {
    // SentencePiece U+2581 ('▁') -> space
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size();) {
      if (i + 2 < raw.size() && static_cast<uint8_t>(raw[i]) == 0xE2 &&
          static_cast<uint8_t>(raw[i + 1]) == 0x96 && static_cast<uint8_t>(raw[i + 2]) == 0x81) {
        out.push_back(' ');
        i += 3;
      } else {
        out.push_back(raw[i++]);
      }
    }
    return out;
  }

  const auto& inv = gpt2_unicode_to_byte();
  std::string bytes;
  bytes.reserve(raw.size());
  std::size_t i = 0;
  uint32_t cp = 0;
  bool all_mapped = true;
  while (i < raw.size()) {
    if (!decode_next_utf8(raw, i, cp)) {
      all_mapped = false;
      break;
    }
    auto it = inv.find(cp);
    if (it == inv.end()) {
      all_mapped = false;
      break;
    }
    bytes.push_back(static_cast<char>(it->second));
  }
  if (all_mapped && !bytes.empty() && is_valid_utf8(bytes)) {
    return bytes;
  }
  return raw;
}

uint8_t classify_token_category(const std::string& tok, bool is_special) {
  if (is_special) return 17;
  if (tok.empty()) return 18;
  if (tok.size() >= 3 &&
      ((tok.front() == '<' && tok.back() == '>' &&
        (tok.find('|') != std::string::npos || tok.find("0x") != std::string::npos ||
         tok == "<s>" || tok == "</s>" || tok == "<pad>" || tok == "<unk>" ||
         tok == "<bos>" || tok == "<eos>" || tok.find("think") != std::string::npos ||
         tok.find("reserved") != std::string::npos || tok.find("unused") != std::string::npos)) ||
       (tok.front() == '[' && tok.back() == ']' &&
        (tok.find("INST") != std::string::npos || tok.find("BOS") != std::string::npos ||
         tok.find("EOS") != std::string::npos || tok.find("PAD") != std::string::npos ||
         tok.find("SPECIAL") != std::string::npos)))) {
    if (tok.find("pad") != std::string::npos || tok.find("PAD") != std::string::npos ||
        tok.find("unused") != std::string::npos || tok.find("reserved") != std::string::npos) {
      return 18;
    }
    if (tok.find("<0x") == 0) return 16;
    return 17;
  }

  // Decode codepoints and check script membership
  int n_ascii_alpha = 0, n_latin_ext = 0, n_digit = 0, n_ws = 0, n_punct = 0;
  int n_code_sym = 0, n_cjk = 0, n_jp = 0, n_kr = 0, n_cyr = 0;
  int n_arab = 0, n_heb = 0, n_grk = 0, n_thai = 0, n_ind = 0, n_other = 0, n_bad = 0;

  std::size_t i = 0;
  uint32_t cp = 0;
  while (i < tok.size()) {
    if (!decode_next_utf8(tok, i, cp)) {
      ++n_bad;
      continue;
    }
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x00A0u) {
      ++n_ws;
    } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
      ++n_ascii_alpha;
    } else if (cp >= '0' && cp <= '9') {
      ++n_digit;
    } else if (cp == '_' || cp == '{' || cp == '}' || cp == '(' || cp == ')' || cp == '[' ||
               cp == ']' || cp == ';' || cp == '<' || cp == '>' || cp == '=' || cp == '/' ||
               cp == '\\' || cp == '#' || cp == '$' || cp == '@' || cp == ':' || cp == '|' ||
               cp == '&' || cp == '*' || cp == '+' || cp == '~' || cp == '^') {
      ++n_code_sym;
    } else if (cp < 128) {
      ++n_punct;
    } else if ((cp >= 0x00C0u && cp <= 0x024Fu) || (cp >= 0x1E00u && cp <= 0x1EFFu)) {
      ++n_latin_ext;
    } else if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu)) {
      ++n_jp;
    } else if ((cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0x1100u && cp <= 0x11FFu) ||
               (cp >= 0x3130u && cp <= 0x318Fu)) {
      ++n_kr;
    } else if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
               (cp >= 0x20000u && cp <= 0x2A6DFu)) {
      ++n_cjk;
    } else if (cp >= 0x0400u && cp <= 0x052Fu) {
      ++n_cyr;
    } else if ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu) ||
               (cp >= 0xFB50u && cp <= 0xFDFFu) || (cp >= 0xFE70u && cp <= 0xFEFFu)) {
      ++n_arab;
    } else if (cp >= 0x0590u && cp <= 0x05FFu) {
      ++n_heb;
    } else if ((cp >= 0x0370u && cp <= 0x03FFu) || (cp >= 0x1F00u && cp <= 0x1FFFu)) {
      ++n_grk;
    } else if (cp >= 0x0E00u && cp <= 0x0E7Fu) {
      ++n_thai;
    } else if (cp >= 0x0900u && cp <= 0x0DFFu) {
      ++n_ind;
    } else if (cp >= 0x2000u && cp <= 0x2BFFu) {
      ++n_punct;
    } else if (cp >= 0x0100u) {
      ++n_other;
    }
  }

  if (n_bad > 0) return 16;
  if (n_jp > 0) return 7;
  if (n_kr > 0) return 8;
  if (n_cjk > 0) return 6;
  if (n_cyr > 0) return 9;
  if (n_arab > 0) return 10;
  if (n_heb > 0) return 11;
  if (n_grk > 0) return 12;
  if (n_thai > 0) return 13;
  if (n_ind > 0) return 14;
  if (n_other > 0) return 15;
  if (n_latin_ext > 0) return 1;

  // Code/markup heuristics: underscores, brackets, camelCase, syntax symbols
  if (n_code_sym > 0) {
    if (n_ascii_alpha > 0 || n_code_sym >= 2 || tok.find("->") != std::string::npos ||
        tok.find("::") != std::string::npos || tok.find("==") != std::string::npos ||
        tok.find("//") != std::string::npos || tok.find("/*") != std::string::npos) {
      return 2;
    }
  }
  if (n_ascii_alpha > 0) {
    // Check camelCase or snake_case
    bool has_lower = false, has_inner_upper = false;
    for (std::size_t k = 0; k < tok.size(); ++k) {
      const char c = tok[k];
      if (c >= 'a' && c <= 'z') has_lower = true;
      else if (has_lower && c >= 'A' && c <= 'Z') has_inner_upper = true;
    }
    if (has_inner_upper) return 2;
    return 0;
  }
  if (n_digit > 0 && n_punct == 0 && n_code_sym == 0) return 3;
  if (n_punct > 0 || n_code_sym > 0) return 4;
  if (n_ws > 0) return 5;
  return 16;
}

// ── Checkpoint Tokenizer & Weight Loader ─────────────────────────────────────────────────────────

std::filesystem::path find_tokenizer_json(const std::filesystem::path& model_dir) {
  const auto direct = model_dir / "tokenizer.json";
  if (std::filesystem::exists(direct)) return direct;
  const auto parent = model_dir.parent_path() / "tokenizer.json";
  if (std::filesystem::exists(parent)) return parent;
  // Choir SmolLM2 fallback
  const char* home = std::getenv("HOME");
  if (home) {
    const std::filesystem::path choir_tok = std::filesystem::path(home) / "Code/Choir/tokenizer.json";
    if (std::filesystem::exists(choir_tok)) return choir_tok;
    const std::filesystem::path hf_hub = std::filesystem::path(home) / ".cache/huggingface/hub";
    if (std::filesystem::exists(hf_hub)) {
      std::error_code ec;
      for (const auto& d : std::filesystem::directory_iterator(hf_hub, ec)) {
        if (d.path().filename().string().find("SmolLM2") != std::string::npos) {
          const auto snaps = d.path() / "snapshots";
          if (std::filesystem::exists(snaps, ec)) {
            for (const auto& s : std::filesystem::directory_iterator(snaps, ec)) {
              if (std::filesystem::exists(s.path() / "tokenizer.json", ec)) {
                return s.path() / "tokenizer.json";
              }
            }
          }
        }
      }
    }
  }
  return {};
}

std::vector<std::string> load_vocab_tokens(const std::filesystem::path& model_dir,
                                           uint32_t vocab_size,
                                           std::vector<uint8_t>& special_flags) {
  std::vector<std::string> tokens(vocab_size);
  special_flags.assign(vocab_size, 0);

  // 1. HuggingFace tokenizer.json
  const auto tok_path = find_tokenizer_json(model_dir);
  if (!tok_path.empty()) {
    try {
      std::ifstream ifs(tok_path);
      const json j = json::parse(ifs);
      bool is_byte_level = false;
      if (j.contains("decoder") && j["decoder"].is_object()) {
        const std::string dt = j["decoder"].value("type", "");
        if (dt == "ByteLevel") is_byte_level = true;
        if (dt == "Sequence" && j["decoder"].contains("decoders")) {
          for (const auto& d : j["decoder"]["decoders"]) {
            if (d.value("type", "") == "ByteLevel") is_byte_level = true;
          }
        }
      }
      if (!is_byte_level && j.contains("pre_tokenizer") && j["pre_tokenizer"].is_object()) {
        const std::string pt = j["pre_tokenizer"].dump();
        if (pt.find("ByteLevel") != std::string::npos) is_byte_level = true;
      }

      if (j.contains("model") && j["model"].is_object() && j["model"].contains("vocab")) {
        const auto& v = j["model"]["vocab"];
        if (v.is_object()) {
          for (auto it = v.begin(); it != v.end(); ++it) {
            if (!it.value().is_number_integer()) continue;
            const int64_t id = it.value().get<int64_t>();
            if (id >= 0 && static_cast<uint64_t>(id) < vocab_size) {
              tokens[static_cast<std::size_t>(id)] = decode_bpe_token_string(it.key(), is_byte_level);
            }
          }
        } else if (v.is_array()) {
          for (std::size_t id = 0; id < v.size() && id < vocab_size; ++id) {
            if (v[id].is_array() && !v[id].empty() && v[id][0].is_string()) {
              tokens[id] = decode_bpe_token_string(v[id][0].get<std::string>(), is_byte_level);
            }
          }
        }
      }
      if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& at : j["added_tokens"]) {
          const int64_t id = at.value("id", int64_t(-1));
          if (id >= 0 && static_cast<uint64_t>(id) < vocab_size) {
            tokens[static_cast<std::size_t>(id)] = at.value("content", "");
            if (at.value("special", false)) special_flags[static_cast<std::size_t>(id)] = 1;
          }
        }
      }
    } catch (const std::exception& ex) {
      spdlog::warn("[SpaceBuilder] Failed parsing {}: {}", tok_path.string(), ex.what());
    }
  }

  // 2. Mistral tekken.json fallback
  const auto tekken_path = model_dir / "tekken.json";
  if (tok_path.empty() && std::filesystem::exists(tekken_path)) {
    try {
      std::ifstream ifs(tekken_path);
      const json j = json::parse(ifs);
      if (j.contains("special_tokens") && j["special_tokens"].is_array()) {
        for (const auto& st : j["special_tokens"]) {
          const int64_t id = st.value("rank", int64_t(-1));
          if (id >= 0 && static_cast<uint64_t>(id) < vocab_size) {
            tokens[static_cast<std::size_t>(id)] = st.value("token_str", "");
            special_flags[static_cast<std::size_t>(id)] = 1;
          }
        }
      }
      if (j.contains("vocab") && j["vocab"].is_array()) {
        const int offset = j.contains("config") ? j["config"].value("default_num_special_tokens", 1000) : 1000;
        for (const auto& v : j["vocab"]) {
          const int64_t id = v.value("rank", int64_t(-1)) + offset;
          if (id >= 0 && static_cast<uint64_t>(id) < vocab_size && v.contains("token_str") &&
              v["token_str"].is_string()) {
            tokens[static_cast<std::size_t>(id)] = v["token_str"].get<std::string>();
          }
        }
      }
    } catch (...) {
    }
  }

  for (uint32_t i = 0; i < vocab_size; ++i) {
    if (tokens[i].empty()) {
      tokens[i] = "<tok_" + std::to_string(i) + ">";
      special_flags[i] = 1;
    }
  }
  return tokens;
}

bool extract_readout_matrix(const std::filesystem::path& model_dir, std::vector<float>& out_w,
                            uint32_t& out_v, uint32_t& out_h, std::string& out_tensor_name) {
  auto st_dir = SafetensorsDir::open(model_dir);

  // 1. Standard dense BF16 / F16 / F32 readout or embedding tensors
  static const std::vector<std::string> kDenseCandidates = {
      "lm_head.weight",
      "output.weight",
      "model.language_model.lm_head.weight",
      "model.embed_tokens.weight",
      "embed_tokens.weight",
      "backbone.embeddings.weight",
      "tok_embeddings.weight",
      "model.language_model.embed_tokens.weight",
      "transformer.wte.weight",
      "wte.weight",
  };
  for (const auto& name : kDenseCandidates) {
    const auto* t = st_dir.find(name);
    if (!t || t->shape.size() != 2 || !t->ptr) continue;
    if (t->dtype != "BF16" && t->dtype != "F16" && t->dtype != "F32") continue;
    out_v = static_cast<uint32_t>(t->shape[0]);
    out_h = static_cast<uint32_t>(t->shape[1]);
    out_tensor_name = name;
    const std::size_t total = static_cast<std::size_t>(out_v) * out_h;
    out_w.resize(total);
    if (t->dtype == "F32") {
      std::memcpy(out_w.data(), t->ptr, total * sizeof(float));
    } else if (t->dtype == "BF16") {
      const auto* src = reinterpret_cast<const uint16_t*>(t->ptr);
      parallel_for(out_v, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          const std::size_t off = r * out_h;
          for (uint32_t c = 0; c < out_h; ++c) out_w[off + c] = bf16_to_f32(src[off + c]);
        }
      });
    } else if (t->dtype == "F16") {
      const auto* src = reinterpret_cast<const uint16_t*>(t->ptr);
      parallel_for(out_v, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          const std::size_t off = r * out_h;
          for (uint32_t c = 0; c < out_h; ++c) out_w[off + c] = f16_to_f32(src[off + c]);
        }
      });
    }
    return true;
  }

  // 2. Groupwise INT4 packed readout (Muse Glimmer: lm_head.weight_packed + weight_scale + weight_offset)
  static const std::vector<std::string> kPackedPrefixes = {
      "lm_head",
      "model.language_model.embed_tokens",
      "model.embed_tokens",
  };
  for (const auto& pfx : kPackedPrefixes) {
    const auto* pk = st_dir.find(pfx + ".weight_packed");
    const auto* sc = st_dir.find(pfx + ".weight_scale");
    const auto* of = st_dir.find(pfx + ".weight_offset");
    const bool has_min = (of == nullptr) && (st_dir.find(pfx + ".weight_min") != nullptr);
    if (!of && has_min) of = st_dir.find(pfx + ".weight_min");
    if (!pk || !sc || !of || pk->shape.size() != 2 || sc->shape.size() != 2) continue;

    out_v = static_cast<uint32_t>(pk->shape[0]);
    const uint32_t packed_cols = static_cast<uint32_t>(pk->shape[1]);
    out_h = packed_cols * 2u;
    const uint32_t n_groups = static_cast<uint32_t>(sc->shape[1]);
    const uint32_t group_size = std::max(1u, out_h / std::max(1u, n_groups));
    out_tensor_name = pfx + ".weight_packed (INT4)";
    out_w.resize(static_cast<std::size_t>(out_v) * out_h);

    const uint8_t* p_ptr = pk->ptr;
    const bool sc_f16 = (sc->dtype == "F16");
    const bool sc_bf16 = (sc->dtype == "BF16");
    auto read_s = [&](const SafetensorsTensor* t, std::size_t idx) -> float {
      if (t->dtype == "F16") return f16_to_f32(reinterpret_cast<const uint16_t*>(t->ptr)[idx]);
      if (t->dtype == "BF16") return bf16_to_f32(reinterpret_cast<const uint16_t*>(t->ptr)[idx]);
      return reinterpret_cast<const float*>(t->ptr)[idx];
    };
    (void)sc_f16;
    (void)sc_bf16;

    parallel_for(out_v, [&](std::size_t r0, std::size_t r1) {
      for (std::size_t r = r0; r < r1; ++r) {
        const uint8_t* row_pk = p_ptr + r * packed_cols;
        float* row_out = out_w.data() + r * out_h;
        for (uint32_t g = 0; g < n_groups; ++g) {
          const float scale_v = read_s(sc, r * n_groups + g);
          const float off_v = read_s(of, r * n_groups + g);
          const uint32_t c_beg = g * group_size;
          const uint32_t c_end = std::min(out_h, c_beg + group_size);
          for (uint32_t c = c_beg; c + 1 < c_end; c += 2) {
            const uint8_t byte = row_pk[c >> 1];
            const float q0 = static_cast<float>(byte & 0xFu);
            const float q1 = static_cast<float>(byte >> 4);
            if (has_min) {
              row_out[c] = q0 * scale_v + off_v;
              row_out[c + 1] = q1 * scale_v + off_v;
            } else {
              row_out[c] = (q0 + off_v) * scale_v;
              row_out[c + 1] = (q1 + off_v) * scale_v;
            }
          }
        }
      }
    });
    return true;
  }

  return false;
}

// ── CUDA Top-K Cosine Kernel (Warp-Free Fast Per-Row Top-30 Merger) ──────────────────────────────

__global__ void merge_topk_tile_kernel(const float* __restrict__ sims, int q_rows, int k_cols,
                                       int q_base, int k_base, int K,
                                       uint32_t* __restrict__ best_ids,
                                       float* __restrict__ best_sims) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= q_rows) return;
  const uint32_t self_id = static_cast<uint32_t>(q_base + r);
  const float* row = sims + static_cast<std::size_t>(r) * k_cols;

  uint32_t ids[32];
  float vals[32];
  const int k_cap = K <= 32 ? K : 32;
  uint32_t* g_ids = best_ids + static_cast<std::size_t>(r) * K;
  float* g_vals = best_sims + static_cast<std::size_t>(r) * K;

  for (int i = 0; i < k_cap; ++i) {
    ids[i] = g_ids[i];
    vals[i] = g_vals[i];
  }
  float min_val = vals[k_cap - 1];

  for (int c = 0; c < k_cols; ++c) {
    const uint32_t cid = static_cast<uint32_t>(k_base + c);
    if (cid == self_id) continue;
    const float v = row[c];
    if (v <= min_val) continue;
    int pos = k_cap - 1;
    while (pos > 0 && v > vals[pos - 1]) {
      vals[pos] = vals[pos - 1];
      ids[pos] = ids[pos - 1];
      --pos;
    }
    vals[pos] = v;
    ids[pos] = cid;
    min_val = vals[k_cap - 1];
  }

  for (int i = 0; i < k_cap; ++i) {
    g_ids[i] = ids[i];
    g_vals[i] = vals[i];
  }
}

bool pick_gpu_device(int requested_dev, int& out_dev) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
  auto usable = [](int dev) -> bool {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    if (prop.major < 8) return false;  // Compiled for SM 89+
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    return free_b >= (512ULL * 1024ULL * 1024ULL);
  };
  if (requested_dev >= 0 && requested_dev < count) {
    if (usable(requested_dev)) {
      out_dev = requested_dev;
      return true;
    }
    return false;
  }
  for (int d = 0; d < count; ++d) {
    if (usable(d)) {
      out_dev = d;
      return true;
    }
  }
  return false;
}

// ── Dense Symmetric Jacobi Eigensolver (for tiny D x D Gram matrix, D <= 80) ─────────────────────

void symmetric_jacobi_eigen(int n, std::vector<double>& a, std::vector<double>& evals,
                            std::vector<double>& evecs) {
  evecs.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) evecs[static_cast<std::size_t>(i) * n + i] = 1.0;

  for (int sweep = 0; sweep < 60; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[static_cast<std::size_t>(p) * n + q];
        if (std::abs(apq) > max_off) max_off = std::abs(apq);
        if (std::abs(apq) < 1e-13) continue;
        const double app = a[static_cast<std::size_t>(p) * n + p];
        const double aqq = a[static_cast<std::size_t>(q) * n + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        a[static_cast<std::size_t>(p) * n + p] = app - t * apq;
        a[static_cast<std::size_t>(q) * n + q] = aqq + t * apq;
        a[static_cast<std::size_t>(p) * n + q] = 0.0;
        a[static_cast<std::size_t>(q) * n + p] = 0.0;

        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = a[static_cast<std::size_t>(r) * n + p];
          const double arq = a[static_cast<std::size_t>(r) * n + q];
          a[static_cast<std::size_t>(r) * n + p] = c * arp - s * arq;
          a[static_cast<std::size_t>(p) * n + r] = a[static_cast<std::size_t>(r) * n + p];
          a[static_cast<std::size_t>(r) * n + q] = s * arp + c * arq;
          a[static_cast<std::size_t>(q) * n + r] = a[static_cast<std::size_t>(r) * n + q];
        }
        for (int r = 0; r < n; ++r) {
          const double vrp = evecs[static_cast<std::size_t>(r) * n + p];
          const double vrq = evecs[static_cast<std::size_t>(r) * n + q];
          evecs[static_cast<std::size_t>(r) * n + p] = c * vrp - s * vrq;
          evecs[static_cast<std::size_t>(r) * n + q] = s * vrp + c * vrq;
        }
      }
    }
    if (max_off < 1e-11) break;
  }

  evals.resize(n);
  for (int i = 0; i < n; ++i) evals[i] = a[static_cast<std::size_t>(i) * n + i];
}

// ── Tiled GEMM Helper (Row-Major C[M, N] = A[M, K] * B[K, N] on CPU or cuBLAS) ──────────────────

void gemm_rm_cpu(const float* A, const float* B, float* C, int M, int N, int K, bool transB) {
  parallel_for(M, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t r = r0; r < r1; ++r) {
      const float* a_row = A + r * K;
      float* c_row = C + r * N;
      if (!transB) {
        std::fill(c_row, c_row + N, 0.0f);
        for (int k = 0; k < K; ++k) {
          const float av = a_row[k];
          const float* b_row = B + static_cast<std::size_t>(k) * N;
          for (int j = 0; j < N; ++j) c_row[j] += av * b_row[j];
        }
      } else {
        for (int j = 0; j < N; ++j) {
          const float* b_row = B + static_cast<std::size_t>(j) * K;
          float sum = 0.0f;
          for (int k = 0; k < K; ++k) sum += a_row[k] * b_row[k];
          c_row[j] = sum;
        }
      }
    }
  });
}

// Compute Z64 [V, P] via randomized SVD with 1 power iteration (low memory, exact top subspace)
std::vector<float> compute_pca_subspace(const std::vector<float>& U, uint32_t V, uint32_t H,
                                        int P, uint32_t seed, bool use_gpu, int gpu_dev) {
  const int L = std::min<int>(static_cast<int>(std::min(V, H)), P + 8);
  std::mt19937 rng(seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(H)));

  std::vector<float> Omega(static_cast<std::size_t>(H) * L);
  for (float& v : Omega) v = norm_dist(rng);

  std::vector<float> Y(static_cast<std::size_t>(V) * L, 0.0f);

  // Helper: multiply U[V, H] * X[H, L] -> Out[V, L] (tiled on GPU if available)
  auto mul_U_X = [&](const std::vector<float>& X, std::vector<float>& Out) {
    if (!use_gpu) {
      gemm_rm_cpu(U.data(), X.data(), Out.data(), static_cast<int>(V), L, static_cast<int>(H), false);
      return;
    }
    cudaSetDevice(gpu_dev);
    cublasHandle_t h = nullptr;
    cublasCreate(&h);
    const int tile_v = 8192;
    float *d_U = nullptr, *d_X = nullptr, *d_Y = nullptr;
    cudaMalloc(&d_U, static_cast<std::size_t>(tile_v) * H * sizeof(float));
    cudaMalloc(&d_X, static_cast<std::size_t>(H) * L * sizeof(float));
    cudaMalloc(&d_Y, static_cast<std::size_t>(tile_v) * L * sizeof(float));
    cudaMemcpy(d_X, X.data(), static_cast<std::size_t>(H) * L * sizeof(float),
               cudaMemcpyHostToDevice);
    const float alpha = 1.0f, beta = 0.0f;
    for (uint32_t v0 = 0; v0 < V; v0 += static_cast<uint32_t>(tile_v)) {
      const int rows = static_cast<int>(std::min<uint32_t>(tile_v, V - v0));
      cudaMemcpy(d_U, U.data() + static_cast<std::size_t>(v0) * H,
                 static_cast<std::size_t>(rows) * H * sizeof(float), cudaMemcpyHostToDevice);
      // Row-major Out[rows, L] = U[rows, H] * X[H, L]  <=>  Col-major Out^T[L, rows] = X^T[L, H] * U^T[H, rows]
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, L, rows, static_cast<int>(H), &alpha, d_X, L, d_U,
                  static_cast<int>(H), &beta, d_Y, L);
      cudaMemcpy(Out.data() + static_cast<std::size_t>(v0) * L, d_Y,
                 static_cast<std::size_t>(rows) * L * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_U);
    cudaFree(d_X);
    cudaFree(d_Y);
    cublasDestroy(h);
  };

  // Helper: multiply U^T[H, V] * Y[V, L] -> Out[H, L]
  auto mul_UT_Y = [&](const std::vector<float>& Yin, std::vector<float>& Out) {
    Out.assign(static_cast<std::size_t>(H) * L, 0.0f);
    if (!use_gpu) {
      const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
      std::vector<std::vector<float>> partials(nt, std::vector<float>(static_cast<std::size_t>(H) * L, 0.0f));
      std::vector<std::thread> pool;
      const std::size_t chunk = (V + nt - 1) / nt;
      for (unsigned t = 0; t < nt; ++t) {
        const std::size_t r0 = t * chunk;
        if (r0 >= V) break;
        const std::size_t r1 = std::min<std::size_t>(V, r0 + chunk);
        pool.emplace_back([&, t, r0, r1]() {
          auto& acc = partials[t];
          for (std::size_t r = r0; r < r1; ++r) {
            const float* u_row = U.data() + r * H;
            const float* y_row = Yin.data() + r * L;
            for (uint32_t h = 0; h < H; ++h) {
              const float uh = u_row[h];
              float* a_row = acc.data() + static_cast<std::size_t>(h) * L;
              for (int j = 0; j < L; ++j) a_row[j] += uh * y_row[j];
            }
          }
        });
      }
      for (auto& th : pool) th.join();
      for (const auto& part : partials) {
        for (std::size_t i = 0; i < Out.size(); ++i) Out[i] += part[i];
      }
      return;
    }
    cudaSetDevice(gpu_dev);
    cublasHandle_t h = nullptr;
    cublasCreate(&h);
    const int tile_v = 8192;
    float *d_U = nullptr, *d_Y = nullptr, *d_O = nullptr;
    cudaMalloc(&d_U, static_cast<std::size_t>(tile_v) * H * sizeof(float));
    cudaMalloc(&d_Y, static_cast<std::size_t>(tile_v) * L * sizeof(float));
    cudaMalloc(&d_O, static_cast<std::size_t>(H) * L * sizeof(float));
    cudaMemset(d_O, 0, static_cast<std::size_t>(H) * L * sizeof(float));
    const float alpha = 1.0f, beta = 1.0f;
    for (uint32_t v0 = 0; v0 < V; v0 += static_cast<uint32_t>(tile_v)) {
      const int rows = static_cast<int>(std::min<uint32_t>(tile_v, V - v0));
      cudaMemcpy(d_U, U.data() + static_cast<std::size_t>(v0) * H,
                 static_cast<std::size_t>(rows) * H * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_Y, Yin.data() + static_cast<std::size_t>(v0) * L,
                 static_cast<std::size_t>(rows) * L * sizeof(float), cudaMemcpyHostToDevice);
      // Row-major Out[H, L] += U^T[H, rows] * Y[rows, L]
      // Col-major Out^T[L, H] += Y^T[L, rows] * U[rows, H]  (note U^T is [H, rows], so OP_T gives [rows, H])
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, L, static_cast<int>(H), rows, &alpha, d_Y, L, d_U,
                  static_cast<int>(H), &beta, d_O, L);
    }
    cudaMemcpy(Out.data(), d_O, static_cast<std::size_t>(H) * L * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(d_U);
    cudaFree(d_Y);
    cudaFree(d_O);
    cublasDestroy(h);
  };

  // Orthonormalize columns of Y [V, L] via Modified Gram-Schmidt
  auto orthonormalize_cols = [&](std::vector<float>& M) {
    for (int j = 0; j < L; ++j) {
      for (int i = 0; i < j; ++i) {
        double dot = 0.0;
        for (uint32_t r = 0; r < V; ++r) {
          dot += static_cast<double>(M[static_cast<std::size_t>(r) * L + i]) *
                 static_cast<double>(M[static_cast<std::size_t>(r) * L + j]);
        }
        const float d = static_cast<float>(dot);
        for (uint32_t r = 0; r < V; ++r) {
          M[static_cast<std::size_t>(r) * L + j] -= d * M[static_cast<std::size_t>(r) * L + i];
        }
      }
      double n2 = 0.0;
      for (uint32_t r = 0; r < V; ++r) {
        const double val = M[static_cast<std::size_t>(r) * L + j];
        n2 += val * val;
      }
      const float inv = (n2 > 1e-20) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
      for (uint32_t r = 0; r < V; ++r) {
        M[static_cast<std::size_t>(r) * L + j] *= inv;
      }
    }
  };

  // 1. Initial sketch Y = U * Omega, then 1 power iteration
  mul_U_X(Omega, Y);
  orthonormalize_cols(Y);
  std::vector<float> B_hl;
  mul_UT_Y(Y, B_hl);
  mul_U_X(B_hl, Y);
  orthonormalize_cols(Y);

  // 2. B_hl = U^T * Y  (so B = Y^T * U has shape [L, H], B_hl is B^T [H, L])
  mul_UT_Y(Y, B_hl);

  // 3. Gram matrix G[L, L] = B * B^T = B_hl^T * B_hl
  std::vector<double> G(static_cast<std::size_t>(L) * L, 0.0);
  for (uint32_t h = 0; h < H; ++h) {
    const float* row = B_hl.data() + static_cast<std::size_t>(h) * L;
    for (int i = 0; i < L; ++i) {
      const double ri = row[i];
      for (int j = i; j < L; ++j) G[static_cast<std::size_t>(i) * L + j] += ri * row[j];
    }
  }
  for (int i = 0; i < L; ++i) {
    for (int j = 0; j < i; ++j) G[static_cast<std::size_t>(i) * L + j] = G[static_cast<std::size_t>(j) * L + i];
  }

  std::vector<double> evals, evecs;
  symmetric_jacobi_eigen(L, G, evals, evecs);

  std::vector<int> order(L);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return evals[a] > evals[b]; });

  // 4. Project Z[V, P] = (Y * V_top) * diag(sqrt(evals_top))  (true principal component scores!)
  std::vector<float> W_proj(static_cast<std::size_t>(L) * P, 0.0f);
  for (int k = 0; k < P; ++k) {
    const int src_col = order[k];
    const double s = std::sqrt(std::max(1e-12, evals[src_col]));
    for (int i = 0; i < L; ++i) {
      W_proj[static_cast<std::size_t>(i) * P + k] =
          static_cast<float>(evecs[static_cast<std::size_t>(i) * L + src_col] * s);
    }
  }

  std::vector<float> Z(static_cast<std::size_t>(V) * P, 0.0f);
  gemm_rm_cpu(Y.data(), W_proj.data(), Z.data(), static_cast<int>(V), P, L, false);

  // Unit-normalize each row of Z so dot product == cosine similarity in PCA-P subspace
  parallel_for(V, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t r = r0; r < r1; ++r) {
      float* row = Z.data() + r * P;
      double n2 = 0.0;
      for (int k = 0; k < P; ++k) n2 += static_cast<double>(row[k]) * row[k];
      const float inv = (n2 > 1e-18) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
      for (int k = 0; k < P; ++k) row[k] *= inv;
    }
  });
  return Z;
}

// ── Exact Tiled Top-K Cosine Nearest Neighbors in Z [V, P] ───────────────────────────────────────

void compute_exact_knn(const std::vector<float>& Z, uint32_t V, int P, int K,
                       bool use_gpu, int gpu_dev,
                       std::vector<uint32_t>& nn_ids, std::vector<float>& nn_sims,
                       SpaceProgressCb progress) {
  nn_ids.assign(static_cast<std::size_t>(V) * K, 0u);
  nn_sims.assign(static_cast<std::size_t>(V) * K, -2.0f);

  if (use_gpu) {
    cudaSetDevice(gpu_dev);
    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);

    const uint32_t q_tile = 2048;
    const uint32_t k_tile = 16384;
    float *d_Q = nullptr, *d_K = nullptr, *d_S = nullptr, *d_best_sims = nullptr;
    uint32_t* d_best_ids = nullptr;

    cudaMalloc(&d_Q, static_cast<std::size_t>(q_tile) * P * sizeof(float));
    cudaMalloc(&d_K, static_cast<std::size_t>(k_tile) * P * sizeof(float));
    cudaMalloc(&d_S, static_cast<std::size_t>(q_tile) * k_tile * sizeof(float));
    cudaMalloc(&d_best_ids, static_cast<std::size_t>(q_tile) * K * sizeof(uint32_t));
    cudaMalloc(&d_best_sims, static_cast<std::size_t>(q_tile) * K * sizeof(float));

    const std::vector<float> init_sims(static_cast<std::size_t>(q_tile) * K, -2.0f);
    const std::vector<uint32_t> init_ids(static_cast<std::size_t>(q_tile) * K, 0u);
    const float alpha = 1.0f, beta = 0.0f;

    for (uint32_t q0 = 0; q0 < V; q0 += q_tile) {
      const int qr = static_cast<int>(std::min<uint32_t>(q_tile, V - q0));
      cudaMemcpy(d_Q, Z.data() + static_cast<std::size_t>(q0) * P,
                 static_cast<std::size_t>(qr) * P * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_best_ids, init_ids.data(), static_cast<std::size_t>(qr) * K * sizeof(uint32_t),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_best_sims, init_sims.data(), static_cast<std::size_t>(qr) * K * sizeof(float),
                 cudaMemcpyHostToDevice);

      for (uint32_t k0 = 0; k0 < V; k0 += k_tile) {
        const int kc = static_cast<int>(std::min<uint32_t>(k_tile, V - k0));
        cudaMemcpy(d_K, Z.data() + static_cast<std::size_t>(k0) * P,
                   static_cast<std::size_t>(kc) * P * sizeof(float), cudaMemcpyHostToDevice);
        // Row-major S[qr, kc] = Q[qr, P] * K^T[P, kc]
        // Col-major S^T[kc, qr] = K[kc, P] * Q^T[P, qr]  => (OP_T on K^T[P, kc], OP_N on Q^T[P, qr])
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, kc, qr, P, &alpha, d_K, P, d_Q, P, &beta,
                    d_S, kc);
        const int threads = 128;
        const int blocks = (qr + threads - 1) / threads;
        merge_topk_tile_kernel<<<blocks, threads>>>(d_S, qr, kc, static_cast<int>(q0),
                                                    static_cast<int>(k0), K, d_best_ids,
                                                    d_best_sims);
      }

      cudaMemcpy(nn_ids.data() + static_cast<std::size_t>(q0) * K, d_best_ids,
                 static_cast<std::size_t>(qr) * K * sizeof(uint32_t), cudaMemcpyDeviceToHost);
      cudaMemcpy(nn_sims.data() + static_cast<std::size_t>(q0) * K, d_best_sims,
                 static_cast<std::size_t>(qr) * K * sizeof(float), cudaMemcpyDeviceToHost);
      if (progress) {
        const double frac = static_cast<double>(q0 + qr) / static_cast<double>(V);
        progress(0.28 + 0.30 * frac, "GPU Top-30 cosine kNN (" + std::to_string(q0 + qr) + "/" +
                                         std::to_string(V) + ")");
      }
    }

    cudaDeviceSynchronize();
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_S);
    cudaFree(d_best_ids);
    cudaFree(d_best_sims);
    cublasDestroy(handle);
    return;
  }

  // Multi-core CPU exact kNN fallback
  std::atomic<uint32_t> rows_done{0};
  parallel_for(V, [&](std::size_t r0, std::size_t r1) {
    std::vector<uint32_t> ids(static_cast<std::size_t>(K), 0u);
    std::vector<float> vals(static_cast<std::size_t>(K), -2.0f);
    for (std::size_t r = r0; r < r1; ++r) {
      std::fill(ids.begin(), ids.end(), 0u);
      std::fill(vals.begin(), vals.end(), -2.0f);
      float min_val = -2.0f;
      const float* q = Z.data() + r * P;
      for (uint32_t c = 0; c < V; ++c) {
        if (c == r) continue;
        const float* k = Z.data() + static_cast<std::size_t>(c) * P;
        float dot = 0.0f;
        for (int p = 0; p < P; ++p) dot += q[p] * k[p];
        if (dot <= min_val) continue;
        int pos = K - 1;
        while (pos > 0 && dot > vals[pos - 1]) {
          vals[pos] = vals[pos - 1];
          ids[pos] = ids[pos - 1];
          --pos;
        }
        vals[pos] = dot;
        ids[pos] = c;
        min_val = vals[K - 1];
      }
      std::memcpy(nn_ids.data() + r * K, ids.data(), static_cast<std::size_t>(K) * sizeof(uint32_t));
      std::memcpy(nn_sims.data() + r * K, vals.data(), static_cast<std::size_t>(K) * sizeof(float));
      const uint32_t done = ++rows_done;
      if (progress && (done % 4096 == 0 || done == V)) {
        const double frac = static_cast<double>(done) / static_cast<double>(V);
        progress(0.28 + 0.30 * frac, "CPU Top-30 cosine kNN (" + std::to_string(done) + "/" +
                                         std::to_string(V) + ")");
      }
    }
  });
}

// ── UMAP-Style Sparse SGD Layout Optimizer (3D & 2D) ─────────────────────────────────────────────

void optimize_umap_layout(std::vector<float>& coords, uint32_t V, int dim,
                          const std::vector<uint32_t>& nn_ids, const std::vector<float>& nn_sims,
                          int K, int edge_k, int epochs, float a_param, float b_param,
                          int neg_samples, uint32_t seed) {
  const int use_k = std::min(K, edge_k);
  const float gamma = 1.0f;

  // Precompute fuzzy simplicial edge weights per node (UMAP smooth exponential kernel)
  std::vector<float> edge_w(static_cast<std::size_t>(V) * use_k, 1.0f);
  parallel_for(V, [&](std::size_t i0, std::size_t i1) {
    for (std::size_t i = i0; i < i1; ++i) {
      const float* sims = nn_sims.data() + i * K;
      const float rho = std::max(0.0f, 1.0f - sims[0]);
      float sigma = 0.0f;
      for (int m = 0; m < use_k; ++m) sigma += std::max(0.0f, 1.0f - sims[m] - rho);
      sigma = std::max(1e-3f, sigma / static_cast<float>(use_k));
      for (int m = 0; m < use_k; ++m) {
        const float d = std::max(0.0f, 1.0f - sims[m] - rho);
        edge_w[i * use_k + m] = std::exp(-d / sigma);
      }
    }
  });

  // Hogwild parallel SGD across epochs
  for (int ep = 0; ep < epochs; ++ep) {
    const float alpha = 1.0f * (1.0f - static_cast<float>(ep) / static_cast<float>(epochs + 1));
    parallel_for(V, [&](std::size_t i0, std::size_t i1) {
      uint64_t rng = (static_cast<uint64_t>(seed) * 6364136223846793005ULL) ^
                     (static_cast<uint64_t>(ep + 1) * 1442695040888963407ULL) ^
                     static_cast<uint64_t>(i0 * 2654435761ULL);
      auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
      };

      for (std::size_t i = i0; i < i1; ++i) {
        float* ci = coords.data() + i * dim;
        for (int m = 0; m < use_k; ++m) {
          const float w = edge_w[i * use_k + m];
          if (w < 0.05f && (next_u32() & 3u) != 0u) continue;

          // Attractive step toward neighbor j
          const uint32_t j = nn_ids[i * K + m];
          if (j >= V || j == i) continue;
          float* cj = coords.data() + static_cast<std::size_t>(j) * dim;
          float dist2 = 0.0f;
          float diff[3];
          for (int d = 0; d < dim; ++d) {
            diff[d] = ci[d] - cj[d];
            dist2 += diff[d] * diff[d];
          }
          if (dist2 > 1e-8f) {
            const float grad_coeff =
                (-2.0f * a_param * b_param * std::pow(dist2, b_param - 1.0f)) /
                (1.0f + a_param * std::pow(dist2, b_param));
            for (int d = 0; d < dim; ++d) {
              const float g = std::clamp(grad_coeff * diff[d], -4.0f, 4.0f) * alpha * w;
              ci[d] += g;
              cj[d] -= g;
            }
          }

          // Repulsive negative samples
          for (int ns = 0; ns < neg_samples; ++ns) {
            const uint32_t neg = next_u32() % V;
            if (neg == i) continue;
            const float* cn = coords.data() + static_cast<std::size_t>(neg) * dim;
            float nd2 = 0.0f;
            float ndiff[3];
            for (int d = 0; d < dim; ++d) {
              ndiff[d] = ci[d] - cn[d];
              nd2 += ndiff[d] * ndiff[d];
            }
            const float denom = (0.001f + nd2) * (1.0f + a_param * std::pow(std::max(1e-6f, nd2), b_param));
            const float rep_coeff = (2.0f * gamma * b_param) / std::max(1e-6f, denom);
            for (int d = 0; d < dim; ++d) {
              const float g = std::clamp(rep_coeff * ndiff[d], -4.0f, 4.0f) * alpha;
              ci[d] += g;
            }
          }
        }
      }
    });
  }

  // Center and normalize robustly to [-0.96, 0.96] using 99.5th percentile radius
  double mean[3] = {0.0, 0.0, 0.0};
  for (uint32_t i = 0; i < V; ++i) {
    for (int d = 0; d < dim; ++d) mean[d] += coords[static_cast<std::size_t>(i) * dim + d];
  }
  for (int d = 0; d < dim; ++d) mean[d] /= static_cast<double>(std::max(1u, V));

  std::vector<float> radii(V, 0.0f);
  for (uint32_t i = 0; i < V; ++i) {
    float r2 = 0.0f;
    for (int d = 0; d < dim; ++d) {
      float& v = coords[static_cast<std::size_t>(i) * dim + d];
      v -= static_cast<float>(mean[d]);
      r2 += v * v;
    }
    radii[i] = std::sqrt(r2);
  }
  const std::size_t p995_idx = std::min<std::size_t>(V - 1, static_cast<std::size_t>(V * 0.995));
  std::nth_element(radii.begin(), radii.begin() + static_cast<std::ptrdiff_t>(p995_idx), radii.end());
  const float scale = std::max(1e-5f, radii[p995_idx]);
  const float inv = 0.94f / scale;
  for (float& v : coords) {
    v = std::clamp(v * inv, -1.18f, 1.18f);
  }
}

// ── 15-NN Preservation Fidelity Score (0..15) ────────────────────────────────────────────────────

std::vector<uint8_t> compute_layout_fidelity(const std::vector<float>& coords, uint32_t V, int dim,
                                             const std::vector<uint32_t>& nn_ids, int K) {
  const int eval_k = std::min(15, K);
  std::vector<uint8_t> fid(V, 0);
  if (V < 16) return fid;

  parallel_for(V, [&](std::size_t i0, std::size_t i1) {
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (i0 * 2654435761ULL);
    auto next_u32 = [&]() -> uint32_t {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      return static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    };

    for (std::size_t i = i0; i < i1; ++i) {
      const float* ci = coords.data() + i * dim;
      auto sq_dist = [&](uint32_t j) -> float {
        const float* cj = coords.data() + static_cast<std::size_t>(j) * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; ++d) {
          const float df = ci[d] - cj[d];
          s += df * df;
        }
        return s;
      };

      // Build local candidate pool: true 1-hop (eval_k) + 2-hop neighbors + 32 random probes
      // Count how many true top-15 fall inside the top-15 closest layout distances among pool!
      std::vector<std::pair<float, bool>> pool;
      pool.reserve(128);
      for (int m = 0; m < eval_k; ++m) {
        const uint32_t nb = nn_ids[i * K + m];
        pool.emplace_back(sq_dist(nb), true);
        // 3 two-hop non-true neighbors
        for (int h2 = 0; h2 < 3 && h2 < K; ++h2) {
          const uint32_t nb2 = nn_ids[static_cast<std::size_t>(nb) * K + h2];
          if (nb2 == i) continue;
          bool in_true = false;
          for (int q = 0; q < eval_k; ++q) {
            if (nn_ids[i * K + q] == nb2) {
              in_true = true;
              break;
            }
          }
          if (!in_true) pool.emplace_back(sq_dist(nb2), false);
        }
      }
      for (int r = 0; r < 24; ++r) {
        const uint32_t rnd = next_u32() % V;
        if (rnd != i) pool.emplace_back(sq_dist(rnd), false);
      }
      const std::size_t top_n = std::min<std::size_t>(static_cast<std::size_t>(eval_k), pool.size());
      std::nth_element(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(top_n), pool.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      int kept = 0;
      for (std::size_t k = 0; k < top_n; ++k) {
        if (pool[k].second) ++kept;
      }
      fid[i] = static_cast<uint8_t>(std::clamp(kept, 0, 15));
    }
  });
  return fid;
}

// ── Spherical K-Means Regions in Z64 ─────────────────────────────────────────────────────────────

struct RegionMeta {
  int id = 0;
  int size = 0;
  float coherence = 0.0f;
  std::string label;
};

void compute_semantic_regions(const std::vector<float>& Z, uint32_t V, int P, int num_regions,
                              const std::vector<std::string>& tokens,
                              const std::vector<uint8_t>& cats, uint32_t seed,
                              std::vector<uint16_t>& region_of, std::vector<RegionMeta>& regions) {
  const int R = std::clamp(num_regions, 4, static_cast<int>(std::min<uint32_t>(V, 128)));
  region_of.assign(V, 0);
  std::vector<float> centroids(static_cast<std::size_t>(R) * P, 0.0f);

  std::mt19937 rng(seed + 1337u);
  // Stride-spaced seeded initialization across vocabulary for diverse regions
  for (int r = 0; r < R; ++r) {
    const uint32_t pick = (static_cast<uint32_t>((static_cast<uint64_t>(r) * V) / R) + (rng() % std::max(1u, V / static_cast<uint32_t>(R)))) % V;
    std::memcpy(centroids.data() + static_cast<std::size_t>(r) * P,
                Z.data() + static_cast<std::size_t>(pick) * P,
                static_cast<std::size_t>(P) * sizeof(float));
  }

  std::vector<float> best_dots(V, -2.0f);
  for (int iter = 0; iter < 12; ++iter) {
    parallel_for(V, [&](std::size_t i0, std::size_t i1) {
      for (std::size_t i = i0; i < i1; ++i) {
        const float* z = Z.data() + i * P;
        int best_r = 0;
        float best_d = -2.0f;
        for (int r = 0; r < R; ++r) {
          const float* c = centroids.data() + static_cast<std::size_t>(r) * P;
          float d = 0.0f;
          for (int p = 0; p < P; ++p) d += z[p] * c[p];
          if (d > best_d) {
            best_d = d;
            best_r = r;
          }
        }
        region_of[i] = static_cast<uint16_t>(best_r);
        best_dots[i] = best_d;
      }
    });

    std::vector<double> sum_c(static_cast<std::size_t>(R) * P, 0.0);
    std::vector<int> counts(R, 0);
    for (uint32_t i = 0; i < V; ++i) {
      const int r = region_of[i];
      ++counts[r];
      const float* z = Z.data() + static_cast<std::size_t>(i) * P;
      double* sc = sum_c.data() + static_cast<std::size_t>(r) * P;
      for (int p = 0; p < P; ++p) sc[p] += z[p];
    }
    for (int r = 0; r < R; ++r) {
      if (counts[r] == 0) continue;
      double* sc = sum_c.data() + static_cast<std::size_t>(r) * P;
      double n2 = 0.0;
      for (int p = 0; p < P; ++p) n2 += sc[p] * sc[p];
      const double inv = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
      float* dst = centroids.data() + static_cast<std::size_t>(r) * P;
      for (int p = 0; p < P; ++p) dst[p] = static_cast<float>(sc[p] * inv);
    }
  }

  // Build metadata + 3 representative clean tokens per region
  regions.resize(R);
  std::vector<std::vector<std::pair<float, uint32_t>>> top_members(R);
  std::vector<double> coh_sum(R, 0.0);
  for (int r = 0; r < R; ++r) {
    regions[r].id = r;
    regions[r].size = 0;
  }
  for (uint32_t i = 0; i < V; ++i) {
    const int r = region_of[i];
    ++regions[r].size;
    coh_sum[r] += std::max(0.0f, best_dots[i]);
    // Prefer printable multi-char non-padding tokens for region callout labels
    if (cats[i] != 5 && cats[i] != 16 && cats[i] != 18) {
      std::string trimmed = tokens[i];
      while (!trimmed.empty() && trimmed.front() == ' ') trimmed.erase(trimmed.begin());
      if (trimmed.size() >= 2 && trimmed.size() <= 16) {
        auto& tm = top_members[r];
        if (tm.size() < 6) {
          tm.emplace_back(best_dots[i], i);
          std::sort(tm.begin(), tm.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        } else if (best_dots[i] > tm.back().first) {
          tm.back() = {best_dots[i], i};
          std::sort(tm.begin(), tm.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
      }
    }
  }
  for (int r = 0; r < R; ++r) {
    regions[r].coherence = regions[r].size > 0
                               ? static_cast<float>(coh_sum[r] / static_cast<double>(regions[r].size))
                               : 0.0f;
    std::string lbl;
    int added = 0;
    for (const auto& [sim, tid] : top_members[r]) {
      std::string w = tokens[tid];
      while (!w.empty() && (w.front() == ' ' || w.front() == '\n' || w.front() == '\t')) w.erase(w.begin());
      while (!w.empty() && (w.back() == ' ' || w.back() == '\n' || w.back() == '\t')) w.pop_back();
      if (w.empty() || lbl.find(w) != std::string::npos) continue;
      if (!lbl.empty()) lbl += " · ";
      lbl += w;
      if (++added >= 3) break;
    }
    if (lbl.empty()) lbl = "cluster-" + std::to_string(r);
    regions[r].label = lbl;
  }
}

}  // namespace

SpaceBuildStats build_space_pack_from_matrix(const std::vector<float>& weights_vh,
                                             uint32_t vocab_size, uint32_t hidden_dim,
                                             const std::vector<std::string>& tokens,
                                             const SpaceBuildConfig& cfg,
                                             SpaceProgressCb progress,
                                             std::atomic<bool>* cancel) {
  const auto t0 = std::chrono::steady_clock::now();
  if (vocab_size < 16 || hidden_dim < 4) {
    throw std::invalid_argument("SpaceBuilder requires vocab_size >= 16 and hidden_dim >= 4");
  }
  if (weights_vh.size() < static_cast<std::size_t>(vocab_size) * hidden_dim) {
    throw std::invalid_argument("SpaceBuilder weights buffer smaller than V * H");
  }
  if (cfg.output_path.empty()) {
    throw std::invalid_argument("SpaceBuilder output_path is empty");
  }
  auto check_cancel = [&]() {
    if (cancel && cancel->load(std::memory_order_acquire)) {
      throw std::runtime_error("Space build cancelled");
    }
  };

  int gpu_dev = -1;
  const bool use_gpu = pick_gpu_device(cfg.device_id, gpu_dev);
  spdlog::info("[SpaceBuilder] Building {}x{} vocabulary space -> {} (accel={})",
               vocab_size, hidden_dim, cfg.output_path.string(),
               use_gpu ? ("CUDA dev " + std::to_string(gpu_dev)) : "multi-core CPU");

  // 1. Compute L2 row norms & unit-normalize W -> U [V, H]
  if (progress) progress(0.08, "Normalizing " + std::to_string(vocab_size) + " readout vectors");
  std::vector<float> norms(vocab_size, 0.0f);
  std::vector<float> U(static_cast<std::size_t>(vocab_size) * hidden_dim, 0.0f);
  parallel_for(vocab_size, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t r = r0; r < r1; ++r) {
      const float* src = weights_vh.data() + r * hidden_dim;
      float* dst = U.data() + r * hidden_dim;
      double n2 = 0.0;
      for (uint32_t c = 0; c < hidden_dim; ++c) n2 += static_cast<double>(src[c]) * src[c];
      const float nrm = static_cast<float>(std::sqrt(n2));
      norms[r] = nrm;
      const float inv = (nrm > 1e-12f) ? (1.0f / nrm) : 0.0f;
      for (uint32_t c = 0; c < hidden_dim; ++c) dst[c] = src[c] * inv;
    }
  });
  check_cancel();

  // 2. Randomized SVD -> PCA-P subspace Z [V, P]
  const int P = std::clamp(cfg.pca_dim, 8, static_cast<int>(std::min<uint32_t>(vocab_size - 1, hidden_dim)));
  if (progress) progress(0.16, "Computing PCA-" + std::to_string(P) + " principal subspace");
  const auto Z = compute_pca_subspace(U, vocab_size, hidden_dim, P, cfg.seed, use_gpu, gpu_dev);
  U.clear();
  U.shrink_to_fit();  // Free large [V, H] buffer before kNN & UMAP
  check_cancel();

  // 3. Exact Top-K Cosine Nearest Neighbors in Z [V, P]
  const int K = std::clamp(cfg.k_nn, 5, static_cast<int>(std::min<uint32_t>(30, vocab_size - 1)));
  std::vector<uint32_t> nn_ids;
  std::vector<float> nn_sims;
  compute_exact_knn(Z, vocab_size, P, K, use_gpu, gpu_dev, nn_ids, nn_sims, progress);
  check_cancel();

  // Isolation score = 1 - mean(top-5 cosine sim)
  std::vector<float> iso(vocab_size, 0.0f);
  const int iso_k = std::min(5, K);
  for (uint32_t i = 0; i < vocab_size; ++i) {
    float s = 0.0f;
    for (int m = 0; m < iso_k; ++m) s += std::clamp(nn_sims[static_cast<std::size_t>(i) * K + m], -1.0f, 1.0f);
    iso[i] = 1.0f - (s / static_cast<float>(iso_k));
  }

  // 4. Multi-scale 3D/2D UMAP Manifold Layouts: A3 (global), A3L (local), A2 (flat 2D)
  if (progress) progress(0.60, "Optimizing A3 global 3D galaxy manifold");
  std::vector<float> a3(static_cast<std::size_t>(vocab_size) * 3, 0.0f);
  std::mt19937 jrng(cfg.seed + 7u);
  std::normal_distribution<float> jitter(0.0f, 0.01f);
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const float* z = Z.data() + static_cast<std::size_t>(i) * P;
    a3[static_cast<std::size_t>(i) * 3 + 0] = z[0] * 4.0f + jitter(jrng);
    a3[static_cast<std::size_t>(i) * 3 + 1] = z[1] * 4.0f + jitter(jrng);
    a3[static_cast<std::size_t>(i) * 3 + 2] = z[2] * 4.0f + jitter(jrng);
  }
  const int ep_global = std::max(25, cfg.umap_epochs);
  optimize_umap_layout(a3, vocab_size, 3, nn_ids, nn_sims, K, 15, ep_global, 1.577f, 0.895f, 5, cfg.seed);
  check_cancel();

  if (progress) progress(0.73, "Optimizing A3L local 3D cluster manifold");
  std::vector<float> a3l = a3;
  for (float& v : a3l) v *= 3.0f;
  optimize_umap_layout(a3l, vocab_size, 3, nn_ids, nn_sims, K, 10, std::max(20, (ep_global * 2) / 3),
                       1.929f, 0.7915f, 4, cfg.seed + 101u);
  check_cancel();

  if (progress) progress(0.84, "Optimizing A2 flat 2D vocabulary map");
  std::vector<float> a2(static_cast<std::size_t>(vocab_size) * 2, 0.0f);
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const float* z = Z.data() + static_cast<std::size_t>(i) * P;
    a2[static_cast<std::size_t>(i) * 2 + 0] = z[0] * 4.0f + jitter(jrng);
    a2[static_cast<std::size_t>(i) * 2 + 1] = z[1] * 4.0f + jitter(jrng);
  }
  optimize_umap_layout(a2, vocab_size, 2, nn_ids, nn_sims, K, 15, ep_global, 1.577f, 0.895f, 5,
                       cfg.seed + 202u);
  check_cancel();

  // 5. Compute 15-NN Preservation Fidelity (0..15) for A3, A3L, A2
  if (progress) progress(0.90, "Computing 15-NN neighborhood fidelity & semantic regions");
  const auto fid_a3 = compute_layout_fidelity(a3, vocab_size, 3, nn_ids, K);
  const auto fid_a3l = compute_layout_fidelity(a3l, vocab_size, 3, nn_ids, K);
  const auto fid_a2 = compute_layout_fidelity(a2, vocab_size, 2, nn_ids, K);

  // 6. Token script categories & semantic regions
  std::vector<uint8_t> cats(vocab_size, 0);
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const std::string& tok = (i < tokens.size()) ? tokens[i] : std::string();
    cats[i] = classify_token_category(tok, false);
  }
  std::vector<uint16_t> region_of;
  std::vector<RegionMeta> regions;
  compute_semantic_regions(Z, vocab_size, P, cfg.num_regions, tokens, cats, cfg.seed, region_of,
                           regions);

  // 7. Pack SSPC v1 binary matching studio/src/space_viewer.cpp byte-for-byte!
  if (progress) progress(0.96, "Writing SSPC v1 binary space pack");
  std::vector<uint16_t> nn_sim_u16(static_cast<std::size_t>(vocab_size) * K, 0);
  for (std::size_t i = 0; i < nn_sim_u16.size(); ++i) {
    const float clamped = std::clamp(nn_sims[i], 0.0f, 1.0f);
    nn_sim_u16[i] = static_cast<uint16_t>(std::lround(clamped * 65535.0f));
  }

  std::vector<uint32_t> tok_offs(vocab_size + 1, 0u);
  std::string tok_blob;
  tok_blob.reserve(static_cast<std::size_t>(vocab_size) * 8);
  for (uint32_t i = 0; i < vocab_size; ++i) {
    tok_offs[i] = static_cast<uint32_t>(tok_blob.size());
    if (i < tokens.size()) tok_blob.append(tokens[i]);
  }
  tok_offs[vocab_size] = static_cast<uint32_t>(tok_blob.size());

  json cats_json = json::array();
  for (const auto& c : category_names()) cats_json.push_back(c);
  json regs_json = json::array();
  for (const auto& r : regions) {
    regs_json.push_back({
        {"id", r.id},
        {"size", r.size},
        {"coherence", r.coherence},
        {"label", r.label},
    });
  }
  const std::string space_desc =
      cfg.space_name.empty()
          ? ("unit(readout) -> PCA" + std::to_string(P) + " -> UMAP (cosine)")
          : cfg.space_name;
  const std::string meta_str = json({
                                        {"space", space_desc},
                                        {"categories", std::move(cats_json)},
                                        {"regions", std::move(regs_json)},
                                    })
                                   .dump();

  std::error_code ec;
  std::filesystem::create_directories(cfg.output_path.parent_path(), ec);
  const auto tmp_path = cfg.output_path.string() + ".tmp";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open output space pack: " + tmp_path);

    const char magic[4] = {'S', 'S', 'P', 'C'};
    const uint32_t header[7] = {
        1u,                                        // version
        vocab_size,                                // n
        static_cast<uint32_t>(K),                  // kNn
        static_cast<uint32_t>(category_names().size()),  // nCats
        static_cast<uint32_t>(regions.size()),     // nRegs
        static_cast<uint32_t>(tok_blob.size()),    // tokBlobLen
        static_cast<uint32_t>(meta_str.size()),    // metaLen
    };
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(header), sizeof(header));
    ofs.write(reinterpret_cast<const char*>(a3.data()), static_cast<std::streamsize>(a3.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(a3l.data()), static_cast<std::streamsize>(a3l.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(a2.data()), static_cast<std::streamsize>(a2.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(cats.data()), static_cast<std::streamsize>(cats.size()));
    ofs.write(reinterpret_cast<const char*>(norms.data()), static_cast<std::streamsize>(norms.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(iso.data()), static_cast<std::streamsize>(iso.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(fid_a3.data()), static_cast<std::streamsize>(fid_a3.size()));
    ofs.write(reinterpret_cast<const char*>(fid_a3l.data()), static_cast<std::streamsize>(fid_a3l.size()));
    ofs.write(reinterpret_cast<const char*>(fid_a2.data()), static_cast<std::streamsize>(fid_a2.size()));
    ofs.write(reinterpret_cast<const char*>(nn_ids.data()), static_cast<std::streamsize>(nn_ids.size() * sizeof(uint32_t)));
    ofs.write(reinterpret_cast<const char*>(nn_sim_u16.data()), static_cast<std::streamsize>(nn_sim_u16.size() * sizeof(uint16_t)));
    ofs.write(reinterpret_cast<const char*>(region_of.data()), static_cast<std::streamsize>(region_of.size() * sizeof(uint16_t)));
    ofs.write(reinterpret_cast<const char*>(tok_offs.data()), static_cast<std::streamsize>(tok_offs.size() * sizeof(uint32_t)));
    if (!tok_blob.empty()) ofs.write(tok_blob.data(), static_cast<std::streamsize>(tok_blob.size()));
    if (!meta_str.empty()) ofs.write(meta_str.data(), static_cast<std::streamsize>(meta_str.size()));
    if (!ofs.good()) throw std::runtime_error("I/O error writing space pack: " + tmp_path);
  }
  std::filesystem::rename(tmp_path, cfg.output_path, ec);
  if (ec) throw std::runtime_error("Failed renaming space pack into place: " + ec.message());

  if (progress) progress(1.0, "Complete");

  SpaceBuildStats st;
  st.vocab_size = vocab_size;
  st.hidden_dim = hidden_dim;
  st.pca_dim = static_cast<uint32_t>(P);
  st.num_regions = static_cast<uint32_t>(regions.size());
  st.used_gpu = use_gpu;
  st.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  st.output_path = cfg.output_path;
  return st;
}

SpaceBuildStats build_space_pack(const SpaceBuildConfig& cfg, SpaceProgressCb progress,
                                 std::atomic<bool>* cancel) {
  if (cfg.model_dir.empty() || !std::filesystem::exists(cfg.model_dir)) {
    throw std::runtime_error("Model directory does not exist: " + cfg.model_dir.string());
  }
  if (progress) progress(0.02, "Reading readout weight matrix from checkpoint");
  std::vector<float> weights;
  uint32_t V = 0, H = 0;
  std::string tensor_name;
  if (!extract_readout_matrix(cfg.model_dir, weights, V, H, tensor_name)) {
    throw std::runtime_error("Could not find readout/embedding tensor in " + cfg.model_dir.string());
  }

  if (progress) progress(0.05, "Loading tokenizer vocabulary (" + std::to_string(V) + " tokens)");
  std::vector<uint8_t> special_flags;
  const auto tokens = load_vocab_tokens(cfg.model_dir, V, special_flags);

  SpaceBuildConfig eff = cfg;
  if (eff.space_name.empty()) {
    eff.space_name = "unit(" + tensor_name + ") -> PCA" + std::to_string(eff.pca_dim) +
                     " -> UMAP (cosine)";
  }
  auto st = build_space_pack_from_matrix(weights, V, H, tokens, eff, progress, cancel);
  st.source_tensor = tensor_name;
  return st;
}

}  // namespace autobrane
