#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace braid {

// Native C++ SmolLM2 Byte-Level BPE tokenizer (loads HuggingFace tokenizer.json directly, zero Qt).
class BpeTokenizer {
public:
    bool load(const std::string &tokenizerJsonPath, std::string *err = nullptr);
    bool isLoaded() const { return !m_idToToken.empty(); }

    int vocabSize() const { return int(m_idToToken.size()); }
    int eosId() const { return m_eosId; }
    int bosId() const { return m_bosId; }
    int imStartId() const { return m_imStartId; }
    int imEndId() const { return m_imEndId; }

    std::vector<int32_t> encode(const std::string &text) const;
    std::vector<int32_t> encodeWithSpecials(const std::string &text) const;
    std::string decode(const std::vector<int32_t> &ids) const;
    std::string decodeOne(int32_t id) const;

private:
    std::vector<int32_t> bpeWord(const std::string &byteEncodedWord) const;

    std::unordered_map<std::string, int32_t> m_tokenToId;
    std::vector<std::string> m_idToToken;
    std::unordered_map<std::string, int> m_mergeRanks; // "a b" -> rank
    std::unordered_map<std::string, int32_t> m_specialTokens;

    std::string m_byteToUnicode[256];
    std::unordered_map<std::string, uint8_t> m_unicodeToByte;
    int m_eosId = 0;
    int m_bosId = 0;
    int m_imStartId = 1;
    int m_imEndId = 2;
    uint64_t m_loadGen = 0;
};

} // namespace braid
