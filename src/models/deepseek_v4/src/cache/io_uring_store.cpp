#include "cache/io_uring_store.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

#if WHALORD_HAS_IO_URING
#include <liburing.h>
#endif

namespace whalord {

namespace {

constexpr std::size_t align_up_4k(std::size_t v) noexcept {
  return (v + 4095ULL) & ~4095ULL;
}

std::size_t pread_exact(int fd, std::uint8_t* dst, std::size_t len, std::uint64_t off, std::size_t min_required) {
  std::size_t got = 0;
  while (got < len) {
    const ssize_t n = ::pread(fd, dst + got, len - got, static_cast<off_t>(off + got));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("IoUringStore: pread failed: " + std::string(std::strerror(errno)));
    }
    if (n == 0) {
      if (got >= min_required) break;
      throw std::runtime_error("IoUringStore: unexpected EOF during pread");
    }
    got += static_cast<std::size_t>(n);
  }
  return got;
}

}  // namespace

struct IoUringStore::Impl {
#if WHALORD_HAS_IO_URING
  io_uring ring{};
#endif
  // Persistent low-latency worker pool for parallel 4K-aligned O_DIRECT reads (parallelizes
  // kernel dm-crypt AES-NI decryption + NVMe submission across Ryzen cores with zero spawn cost!).
  std::vector<std::thread> workers;
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  bool stop = false;
  std::uint64_t generation = 0;
  const std::vector<DirectReadRequest>* active_reqs = nullptr;
  const std::vector<int>* active_fds = nullptr;
  const std::vector<bool>* active_direct = nullptr;
  const std::vector<std::uint64_t>* active_sizes = nullptr;
  std::atomic<std::size_t> next_idx{0};
  std::atomic<std::size_t> batch_bytes{0};
  std::size_t remaining_workers = 0;
  std::exception_ptr first_err = nullptr;
  std::mutex err_mu;

  void start_workers(int n) {
    if (n <= 1) return;
    workers.reserve(static_cast<std::size_t>(n));
    for (int t = 0; t < n; ++t) {
      workers.emplace_back([this]() { worker_loop(); });
    }
  }

  void stop_workers() {
    if (workers.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_work.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
    workers.clear();
  }

  static std::size_t exec_one_direct(
      const DirectReadRequest& r,
      const std::vector<int>& fds,
      const std::vector<bool>& is_direct,
      const std::vector<std::uint64_t>& sizes) {
    if (r.file_id >= fds.size()) {
      throw std::out_of_range("IoUringStore: invalid file_id");
    }
    const int fd = fds[r.file_id];
    const std::size_t lead = static_cast<std::size_t>(r.byte_offset & 4095ULL);
    auto* base = static_cast<std::uint8_t*>(r.dst_4k_base);
    if (is_direct[r.file_id]) {
      const std::uint64_t aligned_off = r.byte_offset & ~4095ULL;
      std::size_t aligned_len = align_up_4k(lead + r.byte_size);
      const std::uint64_t fsz = sizes[r.file_id];
      const std::uint64_t fsz_aligned = align_up_4k(static_cast<std::size_t>(fsz));
      if (aligned_off + aligned_len > fsz_aligned && fsz_aligned > aligned_off) {
        aligned_len = static_cast<std::size_t>(fsz_aligned - aligned_off);
      }
      return pread_exact(fd, base, aligned_len, aligned_off, lead + r.byte_size);
    } else {
      return pread_exact(fd, base + lead, r.byte_size, r.byte_offset, r.byte_size);
    }
  }

  void worker_loop() {
    std::uint64_t my_gen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_work.wait(lk, [&]() { return stop || generation != my_gen; });
        if (stop) return;
        my_gen = generation;
      }
      const auto& reqs = *active_reqs;
      const std::size_t n = reqs.size();
      std::size_t local_bytes = 0;
      try {
        for (;;) {
          const std::size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (i >= n) break;
          local_bytes += exec_one_direct(reqs[i], *active_fds, *active_direct, *active_sizes);
        }
      } catch (...) {
        std::lock_guard<std::mutex> elk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
      batch_bytes.fetch_add(local_bytes, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(mu);
        if (--remaining_workers == 0) {
          cv_done.notify_one();
        }
      }
    }
  }
};

IoUringStore::IoUringStore(int queue_depth, bool use_o_direct, int num_threads)
    : impl_(new Impl()),
      queue_depth_(queue_depth),
      use_o_direct_(use_o_direct),
      num_threads_(num_threads) {
#if WHALORD_HAS_IO_URING
  if (io_uring_queue_init(static_cast<unsigned>(queue_depth_), &impl_->ring, 0) == 0) {
    ring_ready_ = true;
  }
#endif
  if (num_threads_ > 1) {
    impl_->start_workers(num_threads_);
  }
}

IoUringStore::~IoUringStore() {
  impl_->stop_workers();
  close_all();
#if WHALORD_HAS_IO_URING
  if (ring_ready_) {
    io_uring_queue_exit(&impl_->ring);
    ring_ready_ = false;
  }
#endif
  delete impl_;
}

void IoUringStore::open_files(const std::vector<std::string>& paths) {
  close_all();
  paths_ = paths;
  fds_.reserve(paths.size());
  fd_is_direct_.reserve(paths.size());
  fd_sizes_.reserve(paths.size());
  for (const auto& p : paths) {
    bool is_direct = false;
    int fd = -1;
    if (use_o_direct_) {
      fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
      if (fd >= 0) {
        is_direct = true;
      }
    }
    if (fd < 0) {
      fd = ::open(p.c_str(), O_RDONLY);
    }
    if (fd < 0) {
      close_all();
      throw std::runtime_error("IoUringStore: failed to open " + p + ": " + std::strerror(errno));
    }
    struct stat st{};
    std::uint64_t fsz = 0;
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
      fsz = static_cast<std::uint64_t>(st.st_size);
    }
    fds_.push_back(fd);
    fd_is_direct_.push_back(is_direct);
    fd_sizes_.push_back(fsz);
  }
}

void IoUringStore::close_all() {
  for (int fd : fds_) {
    if (fd >= 0) ::close(fd);
  }
  fds_.clear();
  fd_is_direct_.clear();
  fd_sizes_.clear();
}

std::size_t IoUringStore::read_batch_direct(const std::vector<DirectReadRequest>& reqs) {
  if (reqs.empty()) return 0;

  if (reqs.size() == 1 || impl_->workers.empty()) {
    std::size_t tot = 0;
    for (const auto& r : reqs) {
      tot += Impl::exec_one_direct(r, fds_, fd_is_direct_, fd_sizes_);
    }
    return tot;
  }

  impl_->active_reqs = &reqs;
  impl_->active_fds = &fds_;
  impl_->active_direct = &fd_is_direct_;
  impl_->active_sizes = &fd_sizes_;
  impl_->next_idx.store(0, std::memory_order_relaxed);
  impl_->batch_bytes.store(0, std::memory_order_relaxed);
  impl_->first_err = nullptr;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->remaining_workers = impl_->workers.size();
    ++impl_->generation;
  }
  impl_->cv_work.notify_all();

  {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&]() { return impl_->remaining_workers == 0; });
  }
  if (impl_->first_err) {
    std::rethrow_exception(impl_->first_err);
  }
  return impl_->batch_bytes.load(std::memory_order_relaxed);
}

std::size_t IoUringStore::read_batch(const std::vector<ReadRequest>& reqs) {
  if (reqs.empty()) return 0;

  std::size_t total_bytes = 0;

#if WHALORD_HAS_IO_URING
  if (ring_ready_) {
    constexpr std::size_t kChunk = 4ULL * 1024ULL * 1024ULL;
    struct SubOp {
      int fd;
      std::uint64_t off;
      std::size_t len;
      std::uint8_t* dst;
    };
    std::vector<SubOp> ops;
    ops.reserve(reqs.size() * 2);
    for (const auto& r : reqs) {
      if (r.file_id >= fds_.size()) {
        throw std::out_of_range("IoUringStore: invalid file_id");
      }
      const int fd = fds_[r.file_id];
      std::size_t done = 0;
      while (done < r.length) {
        const std::size_t n = std::min(kChunk, r.length - done);
        ops.push_back({fd, r.offset + done, n, static_cast<std::uint8_t*>(r.dst) + done});
        done += n;
      }
    }

    std::size_t next_submit = 0;
    std::size_t inflight = 0;
    const std::size_t max_q = static_cast<std::size_t>(queue_depth_);

    while (next_submit < ops.size() || inflight > 0) {
      std::size_t queued_now = 0;
      while (next_submit < ops.size() && inflight < max_q) {
        io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
        if (!sqe) break;
        const auto& op = ops[next_submit];
        io_uring_prep_read(sqe, op.fd, op.dst, static_cast<unsigned>(op.len), op.off);
        io_uring_sqe_set_data64(sqe, static_cast<std::uint64_t>(next_submit));
        ++next_submit;
        ++inflight;
        ++queued_now;
      }
      if (queued_now > 0) {
        const int ret = io_uring_submit(&impl_->ring);
        if (ret < 0) {
          throw std::runtime_error(std::string("io_uring_submit failed: ") + std::strerror(-ret));
        }
      }

      io_uring_cqe* cqe = nullptr;
      const int wret = io_uring_wait_cqe(&impl_->ring, &cqe);
      if (wret < 0) {
        throw std::runtime_error(std::string("io_uring_wait_cqe failed: ") + std::strerror(-wret));
      }
      const std::size_t op_idx = static_cast<std::size_t>(io_uring_cqe_get_data64(cqe));
      const int res = cqe->res;
      io_uring_cqe_seen(&impl_->ring, cqe);
      --inflight;

      if (res < 0) {
        throw std::runtime_error(std::string("io_uring read failed: ") + std::strerror(-res));
      }
      if (static_cast<std::size_t>(res) != ops[op_idx].len) {
        pread_exact(
            ops[op_idx].fd, ops[op_idx].dst + res, ops[op_idx].len - static_cast<std::size_t>(res),
            ops[op_idx].off + static_cast<std::size_t>(res), ops[op_idx].len - static_cast<std::size_t>(res));
      }
      total_bytes += ops[op_idx].len;
    }
    return total_bytes;
  }
#endif

  for (const auto& r : reqs) {
    if (r.file_id >= fds_.size()) throw std::out_of_range("IoUringStore: invalid file_id");
    total_bytes += pread_exact(fds_[r.file_id], static_cast<std::uint8_t*>(r.dst), r.length, r.offset, r.length);
  }
  return total_bytes;
}

}  // namespace whalord
