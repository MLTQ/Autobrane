#include "core/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace autobrane {

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      map_(other.map_),
      file_size_(other.file_size_),
      tensors_(std::move(other.tensors_)),
      metadata_(std::move(other.metadata_)) {
  other.fd_ = -1;
  other.map_ = nullptr;
  other.file_size_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    fd_ = other.fd_;
    map_ = other.map_;
    file_size_ = other.file_size_;
    tensors_ = std::move(other.tensors_);
    metadata_ = std::move(other.metadata_);
    other.fd_ = -1;
    other.map_ = nullptr;
    other.file_size_ = 0;
  }
  return *this;
}

void SafetensorsFile::close() noexcept {
  if (map_ && map_ != MAP_FAILED) {
    munmap(map_, file_size_);
  }
  map_ = nullptr;
  file_size_ = 0;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  tensors_.clear();
  metadata_.clear();
}

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path) {
  SafetensorsFile sf;
  sf.path_ = path;
  sf.fd_ = ::open(path.c_str(), O_RDONLY);
  if (sf.fd_ < 0) {
    throw std::runtime_error("Failed to open safetensors file: " + path.string());
  }
  struct stat st{};
  if (fstat(sf.fd_, &st) != 0 || st.st_size < 8) {
    sf.close();
    throw std::runtime_error("Invalid safetensors file size: " + path.string());
  }
  sf.file_size_ = static_cast<std::size_t>(st.st_size);
  void* ptr = mmap(nullptr, sf.file_size_, PROT_READ, MAP_PRIVATE, sf.fd_, 0);
  if (ptr == MAP_FAILED) {
    sf.close();
    throw std::runtime_error("mmap failed for safetensors: " + path.string());
  }
  sf.map_ = static_cast<uint8_t*>(ptr);

  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, sf.map_, sizeof(hdr_len));
  if (8ULL + hdr_len > sf.file_size_) {
    sf.close();
    throw std::runtime_error("Corrupt safetensors header length: " + path.string());
  }

  const std::size_t data_base = 8ULL + static_cast<std::size_t>(hdr_len);
  const auto hdr_json = nlohmann::json::parse(
      reinterpret_cast<const char*>(sf.map_ + 8),
      reinterpret_cast<const char*>(sf.map_ + data_base));

  for (auto it = hdr_json.begin(); it != hdr_json.end(); ++it) {
    if (it.key() == "__metadata__") {
      if (it.value().is_object()) {
        for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
          sf.metadata_[mit.key()] = mit.value().is_string()
                                        ? mit.value().get<std::string>()
                                        : mit.value().dump();
        }
      }
      continue;
    }
    const auto& obj = it.value();
    SafetensorsTensor t;
    t.name = it.key();
    t.dtype = obj.at("dtype").get<std::string>();
    t.shape = obj.at("shape").get<std::vector<int64_t>>();
    const auto offs = obj.at("data_offsets").get<std::vector<std::size_t>>();
    if (offs.size() != 2 || offs[1] < offs[0] || data_base + offs[1] > sf.file_size_) {
      sf.close();
      throw std::runtime_error("Invalid tensor offsets for " + t.name + " in " + path.string());
    }
    t.data_offset = offs[0];
    t.file_offset = data_base + offs[0];
    t.byte_size = offs[1] - offs[0];
    t.ptr = sf.map_ + t.file_offset;
    t.shard_path = path;
    sf.tensors_.emplace(t.name, std::move(t));
  }
  return sf;
}

const SafetensorsTensor* SafetensorsFile::find(const std::string& name) const noexcept {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

SafetensorsDir SafetensorsDir::open(const std::filesystem::path& dir_or_file) {
  SafetensorsDir sd;
  std::vector<std::filesystem::path> shard_paths;

  if (std::filesystem::is_regular_file(dir_or_file)) {
    shard_paths.push_back(dir_or_file);
  } else if (std::filesystem::is_directory(dir_or_file)) {
    const auto idx_path = dir_or_file / "model.safetensors.index.json";
    if (std::filesystem::exists(idx_path)) {
      std::ifstream f(idx_path);
      auto j = nlohmann::json::parse(f);
      std::vector<std::string> unique_files;
      for (auto it = j.at("weight_map").begin(); it != j.at("weight_map").end(); ++it) {
        unique_files.push_back(it.value().get<std::string>());
      }
      std::sort(unique_files.begin(), unique_files.end());
      unique_files.erase(std::unique(unique_files.begin(), unique_files.end()), unique_files.end());
      for (const auto& rel : unique_files) {
        shard_paths.push_back(dir_or_file / rel);
      }
    } else {
      for (const auto& ent : std::filesystem::directory_iterator(dir_or_file)) {
        if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
          shard_paths.push_back(ent.path());
        }
      }
      std::sort(shard_paths.begin(), shard_paths.end());
    }
  } else {
    throw std::runtime_error("Safetensors path does not exist: " + dir_or_file.string());
  }

  for (const auto& sp : shard_paths) {
    auto sf = std::make_unique<SafetensorsFile>(SafetensorsFile::open(sp));
    for (const auto& [k, v] : sf->tensors()) {
      sd.index_[k] = &v;
    }
    sd.shards_.push_back(std::move(sf));
  }
  return sd;
}

const SafetensorsTensor* SafetensorsDir::find(const std::string& name) const noexcept {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : it->second;
}

const SafetensorsTensor& SafetensorsDir::require(const std::string& name) const {
  const auto* t = find(name);
  if (!t) throw std::runtime_error("Missing required safetensors tensor: " + name);
  return *t;
}

std::vector<std::string> SafetensorsDir::tensor_names() const {
  std::vector<std::string> out;
  out.reserve(index_.size());
  for (const auto& [k, _] : index_) out.push_back(k);
  std::sort(out.begin(), out.end());
  return out;
}

void SafetensorsWriter::add_tensor(std::string name, std::string dtype, std::vector<int64_t> shape,
                                   std::span<const uint8_t> bytes) {
  std::vector<uint8_t> copy(bytes.begin(), bytes.end());
  add_tensor_owned(std::move(name), std::move(dtype), std::move(shape), std::move(copy));
}

void SafetensorsWriter::add_tensor_owned(std::string name, std::string dtype,
                                         std::vector<int64_t> shape, std::vector<uint8_t> bytes) {
  entries_.push_back(Entry{std::move(name), std::move(dtype), std::move(shape), std::move(bytes)});
}

void SafetensorsWriter::write_atomic(const std::filesystem::path& path) const {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  nlohmann::ordered_json hdr;
  if (!metadata_.empty()) {
    nlohmann::ordered_json meta;
    for (const auto& [k, v] : metadata_) meta[k] = v;
    hdr["__metadata__"] = std::move(meta);
  }
  std::size_t off = 0;
  for (const auto& e : entries_) {
    const std::size_t end = off + e.data.size();
    hdr[e.name] = {
        {"dtype", e.dtype},
        {"shape", e.shape},
        {"data_offsets", {off, end}},
    };
    off = end;
  }

  std::string hdr_str = hdr.dump();
  while ((hdr_str.size() + 8) % 64 != 0) hdr_str.push_back(' ');
  const uint64_t hdr_len = hdr_str.size();

  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open safetensors output: " + tmp);
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries_) {
      if (!e.data.empty()) {
        ofs.write(reinterpret_cast<const char*>(e.data.data()),
                  static_cast<std::streamsize>(e.data.size()));
      }
    }
    if (!ofs.good()) throw std::runtime_error("Write error on safetensors output: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

}  // namespace autobrane
