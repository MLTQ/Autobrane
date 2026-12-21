#include "tokenizer.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <fstream>

namespace braid {

namespace {
std::atomic<uint64_t> g_tokLoadGen{1};

std::string utf8EncodeCodepoint(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        s.push_back(char(0xE0 | (cp >> 12)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(char(0xF0 | (cp >> 18)));
        s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}

struct Utf8Span {
    utf8proc_int32_t cp = 0;
    size_t start = 0;
    size_t end = 0;
};

std::vector<Utf8Span> decodeUtf8Spans(const std::string &text) {
    std::vector<Utf8Span> out;
    out.reserve(text.size());
    size_t off = 0;
    while (off < text.size()) {
        utf8proc_int32_t cp = 0;
        utf8proc_ssize_t len = utf8proc_iterate(
            reinterpret_cast<const utf8proc_uint8_t *>(text.data() + off),
            static_cast<utf8proc_ssize_t>(text.size() - off),
            &cp);
        if (len <= 0 || cp < 0) {
            cp = static_cast<unsigned char>(text[off]);
            len = 1;
        }
        out.push_back({cp, off, off + size_t(len)});
        off += size_t(len);
    }
    return out;
}

inline bool isDecimalDigit(utf8proc_int32_t cp) {
    return utf8proc_category(cp) == UTF8PROC_CATEGORY_ND;
}

inline bool isLetter(utf8proc_int32_t cp) {
    const auto cat = utf8proc_category(cp);
    return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LL ||
           cat == UTF8PROC_CATEGORY_LT || cat == UTF8PROC_CATEGORY_LM ||
           cat == UTF8PROC_CATEGORY_LO;
}

inline bool isNumber(utf8proc_int32_t cp) {
    const auto cat = utf8proc_category(cp);
    return cat == UTF8PROC_CATEGORY_ND || cat == UTF8PROC_CATEGORY_NL ||
           cat == UTF8PROC_CATEGORY_NO;
}

inline bool isSpace(utf8proc_int32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0x85) {
        return true;
    }
    const auto cat = utf8proc_category(cp);
    return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL || cat == UTF8PROC_CATEGORY_ZP;
}

inline bool isOther(utf8proc_int32_t cp) {
    return !isSpace(cp) && !isLetter(cp) && !isNumber(cp);
}

// Exact GPT-2 regex tokenizer over a UTF-8 segment:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string> gpt2SplitSegment(const std::string &seg) {
    std::vector<std::string> pieces;
    if (seg.empty()) return pieces;
    const auto spans = decodeUtf8Spans(seg);
    const size_t n = spans.size();
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        const auto cp0 = spans[i].cp;

        // 1. English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (cp0 == '\'' && i + 1 < n) {
            const auto cp1 = spans[i + 1].cp;
            if (cp1 == 's' || cp1 == 't' || cp1 == 'm' || cp1 == 'd') {
                j = i + 2;
            } else if (i + 2 < n) {
                const auto cp2 = spans[i + 2].cp;
                if ((cp1 == 'r' && cp2 == 'e') ||
                    (cp1 == 'v' && cp2 == 'e') ||
                    (cp1 == 'l' && cp2 == 'l')) {
                    j = i + 3;
                }
            }
        }

        // 2.  ?\p{L}+
        if (j == i) {
            if (isLetter(cp0)) {
                j = i + 1;
                while (j < n && isLetter(spans[j].cp)) ++j;
            } else if (cp0 == ' ' && i + 1 < n && isLetter(spans[i + 1].cp)) {
                j = i + 2;
                while (j < n && isLetter(spans[j].cp)) ++j;
            }
        }

        // 3.  ?\p{N}+
        if (j == i) {
            if (isNumber(cp0)) {
                j = i + 1;
                while (j < n && isNumber(spans[j].cp)) ++j;
            } else if (cp0 == ' ' && i + 1 < n && isNumber(spans[i + 1].cp)) {
                j = i + 2;
                while (j < n && isNumber(spans[j].cp)) ++j;
            }
        }

        // 4.  ?[^\s\p{L}\p{N}]+
        if (j == i) {
            if (isOther(cp0)) {
                j = i + 1;
                while (j < n && isOther(spans[j].cp)) ++j;
            } else if (cp0 == ' ' && i + 1 < n && isOther(spans[i + 1].cp)) {
                j = i + 2;
                while (j < n && isOther(spans[j].cp)) ++j;
            }
        }

        // 5. \s+(?!\S) | \s+
        if (j == i) {
            if (isSpace(cp0)) {
                j = i + 1;
                while (j < n && isSpace(spans[j].cp)) ++j;
                if (j < n && (j - i) > 1) {
                    --j; // backtrack 1 whitespace char so lookahead (?!\S) holds
                }
            } else {
                j = i + 1;
            }
        }

        const size_t byteStart = spans[i].start;
        const size_t byteEnd = spans[j - 1].end;
        pieces.push_back(seg.substr(byteStart, byteEnd - byteStart));
        i = j;
    }
    return pieces;
}

} // namespace

bool BpeTokenizer::load(const std::string &tokenizerJsonPath, std::string *err) {
    m_tokenToId.clear();
    m_idToToken.clear();
    m_mergeRanks.clear();
    m_specialTokens.clear();
    m_unicodeToByte.clear();
    m_eosId = 0;
    m_bosId = 0;
    m_imStartId = 1;
    m_imEndId = 2;

    // Standard GPT-2 / ByteLevel byte <-> unicode bijection
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t nextCp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? uint32_t(b) : nextCp++;
        std::string u = utf8EncodeCodepoint(cp);
        m_byteToUnicode[b] = u;
        m_unicodeToByte[u] = uint8_t(b);
    }

    std::ifstream ifs(tokenizerJsonPath, std::ios::binary);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open tokenizer.json: " + tokenizerJsonPath;
        return false;
    }
    nlohmann::json root;
    try {
        ifs >> root;
    } catch (const std::exception &ex) {
        if (err) *err = std::string("Invalid tokenizer.json: ") + ex.what();
        return false;
    }
    if (!root.is_object()) {
        if (err) *err = "Invalid tokenizer.json root object";
        return false;
    }

    const auto model = root.value("model", nlohmann::json::object());
    const auto vocab = model.value("vocab", nlohmann::json::object());
    const auto added = root.value("added_tokens", nlohmann::json::array());

    int maxId = -1;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        maxId = std::max(maxId, it.value().get<int>());
    }
    for (const auto &ao : added) {
        if (ao.is_object()) {
            maxId = std::max(maxId, ao.value("id", -1));
        }
    }
    if (maxId < 0) {
        if (err) *err = "Empty vocabulary in tokenizer.json";
        return false;
    }
    m_idToToken.resize(size_t(maxId + 1));

    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const std::string tok = it.key();
        const int32_t id = it.value().get<int32_t>();
        m_tokenToId[tok] = id;
        if (id >= 0 && size_t(id) < m_idToToken.size())
            m_idToToken[size_t(id)] = tok;
    }
    for (const auto &ao : added) {
        if (!ao.is_object()) continue;
        const std::string content = ao.value("content", std::string());
        const int32_t id = ao.value("id", -1);
        if (id >= 0 && size_t(id) < m_idToToken.size())
            m_idToToken[size_t(id)] = content;
        m_tokenToId[content] = id;
        if (ao.value("special", false))
            m_specialTokens[content] = id;
        if (content == "<|endoftext|>")
            m_eosId = id;
        if (content == "<|im_start|>") {
            m_bosId = id;
            m_imStartId = id;
        }
        if (content == "<|im_end|>") {
            m_imEndId = id;
        }
    }

    if (model.contains("merges") && model["merges"].is_array()) {
        const auto &merges = model["merges"];
        m_mergeRanks.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            if (merges[i].is_string()) {
                m_mergeRanks[merges[i].get<std::string>()] = int(i);
            } else if (merges[i].is_array() && merges[i].size() == 2) {
                m_mergeRanks[merges[i][0].get<std::string>() + " " + merges[i][1].get<std::string>()] = int(i);
            }
        }
    }
    m_loadGen = g_tokLoadGen.fetch_add(1, std::memory_order_relaxed);
    return !m_idToToken.empty();
}

std::vector<int32_t> BpeTokenizer::bpeWord(const std::string &word) const {
    if (word.empty())
        return {};

    // Thread-local memoization cache
    thread_local uint64_t tlGen = 0;
    thread_local std::unordered_map<std::string, std::vector<int32_t>> tlCache;
    if (tlGen != m_loadGen) {
        tlCache.clear();
        tlCache.reserve(65536);
        tlGen = m_loadGen;
    }
    auto cit = tlCache.find(word);
    if (cit != tlCache.end())
        return cit->second;

    std::vector<std::string> syms;
    for (size_t i = 0; i < word.size();) {
        unsigned char c = static_cast<unsigned char>(word[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > word.size()) len = word.size() - i;
        syms.push_back(word.substr(i, len));
        i += len;
    }

    while (syms.size() > 1) {
        int bestRank = INT_MAX;
        size_t bestIdx = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = m_mergeRanks.find(syms[i] + " " + syms[i + 1]);
            if (it != m_mergeRanks.end() && it->second < bestRank) {
                bestRank = it->second;
                bestIdx = i;
            }
        }
        if (bestRank == INT_MAX)
            break;
        const std::string a = syms[bestIdx];
        const std::string b = syms[bestIdx + 1];
        const std::string merged = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(syms[i]);
                ++i;
            }
        }
        syms = std::move(next);
    }

    std::vector<int32_t> out;
    out.reserve(syms.size());
    for (const std::string &s : syms) {
        auto it = m_tokenToId.find(s);
        if (it != m_tokenToId.end())
            out.push_back(it->second);
    }
    if (tlCache.size() < 65536) {
        tlCache.emplace(word, out);
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string &text) const {
    if (text.empty() || m_idToToken.empty())
        return {};

    // SmolLM2 pre-tokenizer: Digits(individual_digits=true) then ByteLevel(GPT-2 regex)
    const auto spans = decodeUtf8Spans(text);
    std::vector<std::string> segments;
    size_t segStartByte = 0;
    for (const auto &sp : spans) {
        if (isDecimalDigit(sp.cp)) {
            if (sp.start > segStartByte) {
                segments.push_back(text.substr(segStartByte, sp.start - segStartByte));
            }
            segments.push_back(text.substr(sp.start, sp.end - sp.start));
            segStartByte = sp.end;
        }
    }
    if (segStartByte < text.size()) {
        segments.push_back(text.substr(segStartByte));
    }

    std::vector<int32_t> out;
    for (const std::string &seg : segments) {
        for (const std::string &piece : gpt2SplitSegment(seg)) {
            std::string encoded;
            encoded.reserve(piece.size() * 2);
            for (unsigned char b : piece)
                encoded += m_byteToUnicode[b];
            auto ids = bpeWord(encoded);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encodeWithSpecials(const std::string &text) const {
    if (text.empty() || m_idToToken.empty()) return {};
    if (m_specialTokens.empty()) return encode(text);

    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t bestPos = std::string::npos;
        size_t bestLen = 0;
        int32_t bestId = -1;
        for (const auto &[tok, id] : m_specialTokens) {
            if (tok.empty()) continue;
            size_t found = text.find(tok, pos);
            if (found != std::string::npos &&
                (found < bestPos || (found == bestPos && tok.size() > bestLen))) {
                bestPos = found;
                bestLen = tok.size();
                bestId = id;
            }
        }
        if (bestPos == std::string::npos) {
            auto tail = encode(text.substr(pos));
            out.insert(out.end(), tail.begin(), tail.end());
            break;
        }
        if (bestPos > pos) {
            auto seg = encode(text.substr(pos, bestPos - pos));
            out.insert(out.end(), seg.begin(), seg.end());
        }
        out.push_back(bestId);
        pos = bestPos + bestLen;
    }
    return out;
}

std::string BpeTokenizer::decodeOne(int32_t id) const {
    if (id < 0 || size_t(id) >= m_idToToken.size())
        return "";
    const std::string &tok = m_idToToken[size_t(id)];
    if (m_specialTokens.find(tok) != m_specialTokens.end())
        return tok;
    std::string bytes;
    bytes.reserve(tok.size());
    for (size_t i = 0; i < tok.size();) {
        unsigned char c = static_cast<unsigned char>(tok[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > tok.size()) len = tok.size() - i;
        std::string ch = tok.substr(i, len);
        auto it = m_unicodeToByte.find(ch);
        if (it != m_unicodeToByte.end())
            bytes.push_back(char(it->second));
        else
            bytes += ch;
        i += len;
    }
    return bytes;
}

std::string BpeTokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string out;
    for (int32_t id : ids)
        out += decodeOne(id);
    return out;
}

} // namespace braid
