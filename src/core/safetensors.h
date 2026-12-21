#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace autobrane {

struct SafetensorsTensor {
  std::string name;
  std::string dtype;  // "BF16", "F16", "F32", "F64", "F8_E4M3", "U8", "I8", "I32", "I64"
  std::vector<int64_t> shape;
  std::size_t data_offset = 0;  // Relative to tensor data region start
  std::size_t file_offset = 0;  // Absolute byte offset in shard file
  std::size_t byte_size = 0;
  const uint8_t* ptr = nullptr; // Valid while parent SafetensorsFile is alive
  std::filesystem::path shard_path;

  [[nodiscard]] int64_t numel() const noexcept {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

  static SafetensorsFile open(const std::filesystem::path& path);
  void close() noexcept;

  [[nodiscard]] const SafetensorsTensor* find(const std::string& name) const noexcept;
  [[nodiscard]] const std::unordered_map<std::string, SafetensorsTensor>& tensors() const noexcept {
    return tensors_;
  }
  [[nodiscard]] const std::unordered_map<std::string, std::string>& metadata() const noexcept {
    return metadata_;
  }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  [[nodiscard]] std::size_t file_size() const noexcept { return file_size_; }

 private:
  std::filesystem::path path_;
  int fd_ = -1;
  uint8_t* map_ = nullptr;
  std::size_t file_size_ = 0;
  std::unordered_map<std::string, SafetensorsTensor> tensors_;
  std::unordered_map<std::string, std::string> metadata_;
};

// Multi-shard HuggingFace safetensors directory reader (reads model.safetensors.index.json or single shard).
class SafetensorsDir {
 public:
  static SafetensorsDir open(const std::filesystem::path& dir_or_file);

  [[nodiscard]] const SafetensorsTensor* find(const std::string& name) const noexcept;
  [[nodiscard]] const SafetensorsTensor& require(const std::string& name) const;
  [[nodiscard]] std::vector<std::string> tensor_names() const;
  [[nodiscard]] std::size_t num_shards() const noexcept { return shards_.size(); }

 private:
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
  std::unordered_map<std::string, const SafetensorsTensor*> index_;
};

// Streaming atomic safetensors writer (used by native GPU NVFP4 packer & pack exporters).
class SafetensorsWriter {
 public:
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
  };

  void set_metadata(std::string key, std::string value) {
    metadata_[std::move(key)] = std::move(value);
  }
  void add_tensor(std::string name, std::string dtype, std::vector<int64_t> shape,
                  std::span<const uint8_t> bytes);
  void add_tensor_owned(std::string name, std::string dtype, std::vector<int64_t> shape,
                        std::vector<uint8_t> bytes);
  void write_atomic(const std::filesystem::path& path) const;

 private:
  std::unordered_map<std::string, std::string> metadata_;
  std::vector<Entry> entries_;
};

}  // namespace autobrane
