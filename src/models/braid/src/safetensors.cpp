#include "safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace braid {

SafeTensorsFile::~SafeTensorsFile() { close(); }

void SafeTensorsFile::close() {
    if (m_map && m_map != MAP_FAILED) {
        munmap(m_map, m_fileSize);
        m_map = nullptr;
    }
    if (m_fd >= 0) {
        ::close(m_fd);
        m_fd = -1;
    }
    m_fileSize = 0;
    m_dataBase = 0;
    m_tensors.clear();
}

bool SafeTensorsFile::open(const std::string &path, std::string *err) {
    close();
    m_fd = ::open(path.c_str(), O_RDONLY);
    if (m_fd < 0) {
        if (err) *err = "Failed to open safetensors: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(m_fd, &st) != 0 || st.st_size < 16) {
        if (err) *err = "Invalid safetensors file size: " + path;
        close();
        return false;
    }
    m_fileSize = size_t(st.st_size);
    m_map = mmap(nullptr, m_fileSize, PROT_READ, MAP_PRIVATE, m_fd, 0);
    if (m_map == MAP_FAILED) {
        m_map = nullptr;
        if (err) *err = "mmap failed on: " + path;
        close();
        return false;
    }

    uint64_t hdrLen = 0;
    std::memcpy(&hdrLen, m_map, sizeof(uint64_t));
    if (8 + hdrLen > m_fileSize) {
        if (err) *err = "Corrupt safetensors header length";
        close();
        return false;
    }
    m_dataBase = 8 + size_t(hdrLen);

    const char *hdrPtr = static_cast<const char *>(m_map) + 8;
    nlohmann::json root;
    try {
        root = nlohmann::json::parse(std::string_view(hdrPtr, size_t(hdrLen)));
    } catch (const std::exception &ex) {
        if (err) *err = std::string("Invalid safetensors JSON header: ") + ex.what();
        close();
        return false;
    }
    if (!root.is_object()) {
        if (err) *err = "Safetensors header is not a JSON object";
        close();
        return false;
    }

    for (auto it = root.begin(); it != root.end(); ++it) {
        if (it.key() == "__metadata__")
            continue;
        if (!it.value().is_object())
            continue;
        const auto &obj = it.value();
        TensorMeta tm;
        tm.name = it.key();
        tm.dtype = obj.value("dtype", std::string());
        if (obj.contains("shape") && obj["shape"].is_array()) {
            for (const auto &sv : obj["shape"]) {
                tm.shape.push_back(sv.get<int64_t>());
            }
        }
        if (!obj.contains("data_offsets") || !obj["data_offsets"].is_array() ||
            obj["data_offsets"].size() != 2) {
            continue;
        }
        const uint64_t s0 = obj["data_offsets"][0].get<uint64_t>();
        const uint64_t s1 = obj["data_offsets"][1].get<uint64_t>();
        if (m_dataBase + s1 > m_fileSize || s1 < s0)
            continue;
        tm.offset = size_t(s0);
        tm.nbytes = size_t(s1 - s0);
        m_tensors[tm.name] = std::move(tm);
    }
    return true;
}

bool SafeTensorsFile::has(const std::string &name) const {
    return m_tensors.find(name) != m_tensors.end();
}

const TensorMeta *SafeTensorsFile::meta(const std::string &name) const {
    auto it = m_tensors.find(name);
    return it == m_tensors.end() ? nullptr : &it->second;
}

const void *SafeTensorsFile::dataPtr(const std::string &name) const {
    auto it = m_tensors.find(name);
    if (it == m_tensors.end() || !m_map)
        return nullptr;
    return static_cast<const uint8_t *>(m_map) + m_dataBase + it->second.offset;
}

std::vector<std::string> SafeTensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(m_tensors.size());
    for (const auto &kv : m_tensors)
        out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

bool writeSafeTensors(const std::string &path, const std::vector<WriteTensor> &tensors, std::string *err) {
    nlohmann::json hdr = nlohmann::json::object();
    size_t cursor = 0;
    for (const auto &t : tensors) {
        nlohmann::json entry = nlohmann::json::object();
        entry["dtype"] = t.dtype;
        entry["shape"] = t.shape;
        entry["data_offsets"] = nlohmann::json::array({cursor, cursor + t.nbytes});
        hdr[t.name] = std::move(entry);
        cursor += t.nbytes;
    }

    std::string hdrBytes = hdr.dump();
    while (hdrBytes.size() % 8 != 0)
        hdrBytes.push_back(' ');

    const std::string tmpPath = path + ".tmp";
    FILE *fp = std::fopen(tmpPath.c_str(), "wb");
    if (!fp) {
        if (err) *err = "Failed to open output safetensors for writing: " + tmpPath;
        return false;
    }
    const uint64_t hdrLen = uint64_t(hdrBytes.size());
    bool ok = (std::fwrite(&hdrLen, sizeof(uint64_t), 1, fp) == 1) &&
              (std::fwrite(hdrBytes.data(), 1, size_t(hdrLen), fp) == size_t(hdrLen));
    for (const auto &t : tensors) {
        if (!ok) break;
        if (t.nbytes > 0)
            ok = (std::fwrite(t.data, 1, t.nbytes, fp) == t.nbytes);
    }
    std::fclose(fp);
    if (!ok) {
        std::remove(tmpPath.c_str());
        if (err) *err = "Write error while saving safetensors: " + path;
        return false;
    }
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        if (err) *err = "Rename failed for safetensors: " + path;
        return false;
    }
    return true;
}

} // namespace braid
