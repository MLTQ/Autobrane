#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace braid {

struct TensorMeta {
    std::string name;
    std::string dtype; // "BF16", "F32", "F16", "I64", "I32"
    std::vector<int64_t> shape;
    size_t offset = 0; // byte offset relative to start of data section
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Zero-copy mmap SafeTensors reader.
class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile();
    SafeTensorsFile(const SafeTensorsFile &) = delete;
    SafeTensorsFile &operator=(const SafeTensorsFile &) = delete;

    bool open(const std::string &path, std::string *err = nullptr);
    void close();

    bool has(const std::string &name) const;
    const TensorMeta *meta(const std::string &name) const;
    const void *dataPtr(const std::string &name) const;
    std::vector<std::string> keys() const;

private:
    int m_fd = -1;
    void *m_map = nullptr;
    size_t m_fileSize = 0;
    size_t m_dataBase = 0;
    std::unordered_map<std::string, TensorMeta> m_tensors;
};

struct WriteTensor {
    std::string name;
    std::string dtype; // "BF16" | "F32" | "I64"
    std::vector<int64_t> shape;
    const void *data = nullptr;
    size_t nbytes = 0;
};

// Atomic SafeTensors writer (writes .tmp then renames).
bool writeSafeTensors(const std::string &path, const std::vector<WriteTensor> &tensors, std::string *err = nullptr);

} // namespace braid
