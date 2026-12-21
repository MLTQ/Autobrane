#include "core/lechaton_safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

namespace lechaton {

SafetensorsFile::SafetensorsFile(const std::string& path, bool mmap_payload) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error("SafetensorsFile: failed to open " + path);
  }
  struct stat st {};
  if (::fstat(fd_, &st) != 0) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("SafetensorsFile: fstat failed for " + path);
  }
  file_size_ = static_cast<std::size_t>(st.st_size);
  if (file_size_ < 8) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("SafetensorsFile: file too small: " + path);
  }

  std::uint64_t hdr_len = 0;
  if (::pread(fd_, &hdr_len, 8, 0) != 8 || 8ULL + hdr_len > file_size_) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("SafetensorsFile: invalid header length in " + path);
  }

  std::string hdr_buf(static_cast<std::size_t>(hdr_len), '\0');
  std::size_t got = 0;
  while (got < hdr_len) {
    ssize_t r = ::pread(fd_, hdr_buf.data() + got, static_cast<std::size_t>(hdr_len) - got,
                        static_cast<off_t>(8ULL + got));
    if (r <= 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("SafetensorsFile: truncated header in " + path);
    }
    got += static_cast<std::size_t>(r);
  }

  payload_offset_ = 8ULL + static_cast<std::size_t>(hdr_len);
  const auto j = nlohmann::json::parse(hdr_buf);
  entries_.reserve(j.size());

  for (auto it = j.begin(); it != j.end(); ++it) {
    if (it.key() == "__metadata__") {
      if (it.value().is_object()) {
        for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
          if (mit.value().is_string()) {
            metadata_[mit.key()] = mit.value().get<std::string>();
          }
        }
      }
      continue;
    }
    SafetensorEntry e;
    e.name = it.key();
    e.dtype = it.value().at("dtype").get<std::string>();
    e.shape = it.value().at("shape").get<std::vector<std::int64_t>>();
    const auto& offs = it.value().at("data_offsets");
    const std::size_t start = offs.at(0).get<std::size_t>();
    const std::size_t end = offs.at(1).get<std::size_t>();
    e.data_offset = start;
    e.file_offset = payload_offset_ + start;
    e.nbytes = end - start;
    entries_.emplace(e.name, std::move(e));
  }

  if (mmap_payload) {
    mapped_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
      mapped_ = nullptr;
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("SafetensorsFile: mmap failed for " + path);
    }
    ::madvise(mapped_, file_size_, MADV_RANDOM);
  } else {
    ::close(fd_);
    fd_ = -1;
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
    ::madvise(mapped_, file_size_, MADV_DONTNEED);
    ::munmap(mapped_, file_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd_);
    fd_ = -1;
  }
}

bool SafetensorsFile::has(const std::string& name) const {
  return entries_.find(name) != entries_.end();
}

const SafetensorEntry& SafetensorsFile::info(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end()) {
    throw std::runtime_error("SafetensorsFile: missing tensor '" + name + "' in " + path_);
  }
  return it->second;
}

const void* SafetensorsFile::data(const std::string& name) const {
  if (!mapped_) {
    throw std::runtime_error("SafetensorsFile: file not mmapped: " + path_);
  }
  const auto& e = info(name);
  return static_cast<const std::uint8_t*>(mapped_) + e.file_offset;
}

}  // namespace lechaton
