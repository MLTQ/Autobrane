#include "core/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

namespace whalord {

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error("SafetensorsFile: failed to open " + path);
  }
  struct stat st {};
  if (::fstat(fd_, &st) != 0) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("SafetensorsFile: failed to stat " + path);
  }
  file_size_ = static_cast<std::size_t>(st.st_size);
  if (file_size_ < 8) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("SafetensorsFile: truncated file " + path);
  }
  mapped_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapped_ == MAP_FAILED) {
    mapped_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("SafetensorsFile: mmap failed for " + path);
  }

  std::uint64_t header_len = 0;
  std::memcpy(&header_len, mapped_, sizeof(header_len));
  if (8ULL + header_len > file_size_) {
    close();
    throw std::runtime_error("SafetensorsFile: invalid header length in " + path);
  }
  payload_offset_ = static_cast<std::size_t>(8ULL + header_len);

  const char* json_begin = static_cast<const char*>(mapped_) + 8;
  auto header = nlohmann::json::parse(json_begin, json_begin + header_len);
  for (auto it = header.begin(); it != header.end(); ++it) {
    if (it.key() == "__metadata__") {
      if (it.value().is_object()) {
        for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
          if (mit.value().is_string()) {
            metadata_.emplace(mit.key(), mit.value().get<std::string>());
          } else {
            metadata_.emplace(mit.key(), mit.value().dump());
          }
        }
      }
      continue;
    }
    const auto& obj = it.value();
    SafetensorEntry e;
    e.name = it.key();
    e.dtype = obj.at("dtype").get<std::string>();
    e.shape = obj.at("shape").get<std::vector<std::int64_t>>();
    const auto offsets = obj.at("data_offsets").get<std::vector<std::size_t>>();
    if (offsets.size() != 2 || offsets[1] < offsets[0] || payload_offset_ + offsets[1] > file_size_) {
      close();
      throw std::runtime_error("SafetensorsFile: invalid data_offsets for tensor " + e.name);
    }
    e.data_offset = offsets[0];
    e.nbytes = offsets[1] - offsets[0];
    entries_.emplace(e.name, std::move(e));
  }
}

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& o) noexcept
    : path_(std::move(o.path_)),
      fd_(o.fd_),
      mapped_(o.mapped_),
      file_size_(o.file_size_),
      payload_offset_(o.payload_offset_),
      entries_(std::move(o.entries_)),
      metadata_(std::move(o.metadata_)) {
  o.fd_ = -1;
  o.mapped_ = nullptr;
  o.file_size_ = 0;
  o.payload_offset_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& o) noexcept {
  if (this != &o) {
    close();
    path_ = std::move(o.path_);
    fd_ = o.fd_;
    mapped_ = o.mapped_;
    file_size_ = o.file_size_;
    payload_offset_ = o.payload_offset_;
    entries_ = std::move(o.entries_);
    metadata_ = std::move(o.metadata_);
    o.fd_ = -1;
    o.mapped_ = nullptr;
    o.file_size_ = 0;
    o.payload_offset_ = 0;
  }
  return *this;
}

void SafetensorsFile::close() {
  if (mapped_) {
    ::munmap(mapped_, file_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
  payload_offset_ = 0;
}

bool SafetensorsFile::has(const std::string& name) const {
  return entries_.find(name) != entries_.end();
}

const SafetensorEntry& SafetensorsFile::info(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end()) {
    throw std::out_of_range("SafetensorsFile: missing tensor " + name + " in " + path_);
  }
  return it->second;
}

const void* SafetensorsFile::data(const std::string& name) const {
  const auto& e = info(name);
  return static_cast<const std::uint8_t*>(mapped_) + payload_offset_ + e.data_offset;
}

}  // namespace whalord
