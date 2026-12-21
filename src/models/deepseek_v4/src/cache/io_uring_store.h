#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace whalord {

struct ReadRequest {
  std::uint16_t file_id = 0;
  std::uint64_t offset = 0;
  std::size_t length = 0;
  void* dst = nullptr;
};

// Zero-copy 4 KiB-aligned O_DIRECT read descriptor:
// Reads the exact [byte_offset .. byte_offset + byte_size) payload into
//   (uint8_t*)dst_4k_base + (byte_offset & 4095)
// without any intermediate memcpy! `dst_4k_base` must be 4096-byte aligned with at least
//   align_up((byte_offset & 4095) + byte_size, 4096) bytes of capacity.
struct DirectReadRequest {
  std::uint16_t file_id = 0;
  std::uint64_t byte_offset = 0;
  std::size_t byte_size = 0;
  void* dst_4k_base = nullptr;
};

// High-QD asynchronous multi-drive striped file reader backed by:
//   - Persistent multi-threaded 4 KiB-aligned O_DIRECT pread pool (saturates LUKS+btrfs NVMe @ ~2.7 GB/s
//     per drive with ZERO Linux page-cache pollution!)
//   - Linux `io_uring` for batched tiny non-O_DIRECT reads (e.g. FP4 Engram 48 x 128B random rows).
class IoUringStore {
 public:
  IoUringStore(int queue_depth = 64, bool use_o_direct = false, int num_threads = 0);
  ~IoUringStore();

  IoUringStore(const IoUringStore&) = delete;
  IoUringStore& operator=(const IoUringStore&) = delete;

  // Opens a list of backing files (matching ManifestInfo::backing_files indices).
  void open_files(const std::vector<std::string>& paths);
  void close_all();

  // Submits a batch of concurrent reads across all open drives and waits for completion.
  // Returns total bytes read. Throws on I/O error or short read.
  std::size_t read_batch(const std::vector<ReadRequest>& reqs);

  // Multi-threaded zero-copy 4 KiB-aligned O_DIRECT batch read (falls back seamlessly to exact
  // pread at dst_4k_base + (byte_offset & 4095) if a file could not be opened with O_DIRECT).
  std::size_t read_batch_direct(const std::vector<DirectReadRequest>& reqs);

  bool using_io_uring() const noexcept { return ring_ready_; }
  std::size_t num_open_files() const noexcept { return fds_.size(); }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  int queue_depth_ = 64;
  bool use_o_direct_ = false;
  int num_threads_ = 0;
  bool ring_ready_ = false;
  std::vector<int> fds_;
  std::vector<bool> fd_is_direct_;
  std::vector<std::uint64_t> fd_sizes_;
  std::vector<std::string> paths_;
};

}  // namespace whalord
