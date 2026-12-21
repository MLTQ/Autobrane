#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lechaton {

struct ReadRequest {
  std::uint16_t file_id = 0;
  std::uint64_t offset = 0;
  std::size_t length = 0;
  void* dst = nullptr;
};

// Zero-copy 4 KiB-aligned O_DIRECT read descriptor:
// Reads exact [byte_offset .. byte_offset + byte_size) into:
//   (uint8_t*)dst_4k_base + (byte_offset & 4095)
// without intermediate memcpy.
struct DirectReadRequest {
  std::uint16_t file_id = 0;
  std::uint64_t byte_offset = 0;
  std::size_t byte_size = 0;
  void* dst_4k_base = nullptr;
};

class IoUringStore {
 public:
  IoUringStore(int queue_depth = 64, bool use_o_direct = true, int num_threads = 8);
  ~IoUringStore();

  IoUringStore(const IoUringStore&) = delete;
  IoUringStore& operator=(const IoUringStore&) = delete;

  void open_files(const std::vector<std::string>& paths);
  void close_all();

  std::size_t read_batch(const std::vector<ReadRequest>& reqs);
  std::size_t read_batch_direct(const std::vector<DirectReadRequest>& reqs);

  bool using_io_uring() const noexcept { return ring_ready_; }
  std::size_t num_open_files() const noexcept { return fds_.size(); }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  int queue_depth_ = 64;
  bool use_o_direct_ = true;
  int num_threads_ = 8;
  bool ring_ready_ = false;
  std::vector<int> fds_;
  std::vector<bool> fd_is_direct_;
  std::vector<std::uint64_t> fd_sizes_;
  std::vector<std::string> paths_;
};

}  // namespace lechaton
