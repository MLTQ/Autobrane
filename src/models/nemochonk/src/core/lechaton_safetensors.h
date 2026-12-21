#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace lechaton {

struct SafetensorEntry {
  std::string name;
  std::string dtype;  // "F32", "F16", "BF16", "I32", "U8", "F8_E4M3"
  std::vector<std::int64_t> shape;
  std::size_t data_offset = 0;  // Relative to payload start
  std::size_t file_offset = 0;  // Absolute byte offset in file (payload_offset + data_offset)
  std::size_t nbytes = 0;
};

// Lightweight safetensors reader supporting both header-only inspection (zero mmap overhead)
// and zero-copy mmap payload access.
class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  explicit SafetensorsFile(const std::string& path, bool mmap_payload = true);
  ~SafetensorsFile();

  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  SafetensorsFile(SafetensorsFile&& o) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& o) noexcept;

  bool has(const std::string& name) const;
  const SafetensorEntry& info(const std::string& name) const;
  const void* data(const std::string& name) const;
  const std::unordered_map<std::string, SafetensorEntry>& entries() const noexcept { return entries_; }
  const std::unordered_map<std::string, std::string>& metadata() const noexcept { return metadata_; }
  const std::string& path() const noexcept { return path_; }
  std::size_t file_size() const noexcept { return file_size_; }
  std::size_t payload_offset() const noexcept { return payload_offset_; }

 private:
  void close();

  std::string path_;
  int fd_ = -1;
  void* mapped_ = nullptr;
  std::size_t file_size_ = 0;
  std::size_t payload_offset_ = 0;
  std::unordered_map<std::string, SafetensorEntry> entries_;
  std::unordered_map<std::string, std::string> metadata_;
};

}  // namespace lechaton
