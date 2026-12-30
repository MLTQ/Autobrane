#include "model/weights.h"

#include "core/device.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dmtp.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/statfs.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwunner::model {

struct PleHostRuntime {
  std::vector<PleShardRef> shards;
  std::vector<std::int64_t> shard_row_offsets;
  std::vector<const std::uint8_t*> shard_base;
  std::int32_t total_heads = 0;
  std::int32_t head_dim = 0;
  std::size_t row_bytes = 0;
  std::uint64_t uniform_shard_rows = 0;
  std::uint64_t shard_rcp = 0;
  bool is_fp8 = false;
  bool is_int4 = false;
  HostRegion resident_int4;

  // Persistent up-to-16-thread work-stealing pool for zero-spawn prefill & async Layer-0 overlap.
  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::vector<std::thread> workers;
  bool pool_stop = false;
  std::uint64_t job_gen = 0;
  const std::uint32_t* job_ids = nullptr;
  std::uint8_t* job_staging = nullptr;
  std::size_t job_total = 0;
  std::size_t job_chunk = 8;
  std::uint32_t* job_ready_flag = nullptr;
  std::uint32_t job_ready_seq = 0;
  std::atomic<std::size_t> job_next{0};
  std::atomic<std::size_t> job_done{0};
  std::atomic<std::size_t> workers_left{0};
  std::vector<std::uint32_t> async_ids;
  bool async_active = false;

  // Idle-only background page-cache prewarm thread.
  std::atomic<bool> prewarm_stop{false};
  std::atomic<int> prewarm_pause{0};
  std::thread prewarm_thread;

  ~PleHostRuntime() {
    stop_prewarm();
    stop_pool();
  }

  static void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
  }

  void ensure_pool() {
    if (!workers.empty()) return;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t count = std::clamp<std::size_t>(hw ? hw : 8u, 4u, 16u);
    pool_stop = false;
    workers.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
      workers.emplace_back([this] {
        std::uint64_t seen = 0;
        for (;;) {
          const std::uint32_t* ids = nullptr;
          std::uint8_t* staging = nullptr;
          std::size_t total = 0;
          std::size_t chunk = 8;
          std::uint32_t* ready_flag = nullptr;
          std::uint32_t ready_seq = 0;
          {
            std::unique_lock lock(pool_mu);
            pool_cv.wait(lock, [&] { return pool_stop || job_gen != seen; });
            if (pool_stop) return;
            seen = job_gen;
            ids = job_ids;
            staging = job_staging;
            total = job_total;
            chunk = job_chunk;
            ready_flag = job_ready_flag;
            ready_seq = job_ready_seq;
          }
          run_work_steal(ids, staging, total, chunk, ready_flag, ready_seq);
          workers_left.fetch_sub(1, std::memory_order_release);
        }
      });
    }
  }

  void stop_pool() {
    if (async_active) gather_async_finish();
    while (workers_left.load(std::memory_order_acquire) > 0) std::this_thread::yield();
    if (workers.empty()) return;
    {
      std::lock_guard lock(pool_mu);
      pool_stop = true;
    }
    pool_cv.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
  }

  void stop_prewarm() {
    prewarm_stop.store(true, std::memory_order_relaxed);
    if (prewarm_thread.joinable()) prewarm_thread.join();
  }

  inline const std::uint8_t* resolve_row_ptr(std::uint64_t row) const noexcept {
    std::size_t si = 0;
    std::uint64_t local = 0;
    if (uniform_shard_rows > 0) {
#if defined(__SIZEOF_INT128__)
      std::uint64_t sh =
          static_cast<std::uint64_t>((static_cast<unsigned __int128>(row) * shard_rcp) >> 64);
      local = row - sh * uniform_shard_rows;
      if (local >= uniform_shard_rows) {
        ++sh;
        local -= uniform_shard_rows;
      }
      si = static_cast<std::size_t>(sh);
#else
      si = static_cast<std::size_t>(row / uniform_shard_rows);
      local = row - static_cast<std::uint64_t>(si) * uniform_shard_rows;
#endif
    } else {
      auto it = std::upper_bound(shard_row_offsets.begin(), shard_row_offsets.end(),
                                 static_cast<std::int64_t>(row));
      si = (it == shard_row_offsets.begin())
               ? 0
               : static_cast<std::size_t>((it - shard_row_offsets.begin()) - 1);
      local = row - static_cast<std::uint64_t>(shard_row_offsets[si]);
    }
    const std::uint8_t* base = shard_base[si];
    return base ? (base + local * row_bytes) : nullptr;
  }

  void gather_slice(const std::uint32_t* ids, std::uint8_t* staging, std::size_t begin,
                    std::size_t end) const noexcept {
    constexpr std::size_t kPrefetchAhead = 8;
    const std::size_t rb = row_bytes;
    if (!shard_base.empty() && shard_base[0] != nullptr) {
      const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
      for (std::size_t i = begin; i < pre_end; ++i) {
        const std::uint8_t* p = resolve_row_ptr(ids[i]);
        if (p) {
          __builtin_prefetch(p, 0, 0);
          if (rb > 64) __builtin_prefetch(p + 64, 0, 0);
        }
      }
      for (std::size_t i = begin; i < end; ++i) {
        if (i + kPrefetchAhead < end) {
          const std::uint8_t* pf = resolve_row_ptr(ids[i + kPrefetchAhead]);
          if (pf) {
            __builtin_prefetch(pf, 0, 0);
            if (rb > 64) __builtin_prefetch(pf + 64, 0, 0);
          }
        }
        const std::uint8_t* src = resolve_row_ptr(ids[i]);
        std::memcpy(staging + i * rb, src, rb);
      }
      return;
    }
    // Non-mmap pread fallback
    for (std::size_t i = begin; i < end; ++i) {
      const std::int64_t r = ids[i];
      auto it = std::upper_bound(shard_row_offsets.begin(), shard_row_offsets.end(), r);
      const std::size_t si = (it == shard_row_offsets.begin())
                                 ? 0
                                 : static_cast<std::size_t>((it - shard_row_offsets.begin()) - 1);
      const std::int64_t local = r - shard_row_offsets[si];
      const auto& sh = shards[si];
      sh.file->read_range(sh.offset + static_cast<std::uint64_t>(local) * rb, rb, staging + i * rb);
    }
  }

  void run_work_steal(const std::uint32_t* ids, std::uint8_t* staging, std::size_t total,
                      std::size_t chunk, std::uint32_t* ready_flag,
                      std::uint32_t ready_seq) noexcept {
    for (;;) {
      const std::size_t begin = job_next.fetch_add(chunk, std::memory_order_relaxed);
      if (begin >= total) return;
      const std::size_t end = std::min(begin + chunk, total);
      gather_slice(ids, staging, begin, end);
      const std::size_t cnt = end - begin;
      const std::size_t prev = job_done.fetch_add(cnt, std::memory_order_acq_rel);
      if (prev + cnt == total && ready_flag != nullptr) {
        __atomic_store_n(ready_flag, ready_seq, __ATOMIC_RELEASE);
      }
    }
  }

  void gather_sync(const std::uint32_t* ids, std::int32_t T, void* dst) {
    if (shards.empty() || T <= 0) return;
    if (async_active) gather_async_finish();
    const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(total_heads);
    auto* out = static_cast<std::uint8_t*>(dst);
    if (total < 512) {
      gather_slice(ids, out, 0, total);
      return;
    }
    ensure_pool();
    while (workers_left.load(std::memory_order_acquire) > 0) cpu_pause();
    const std::size_t chunk = std::max<std::size_t>(32, total / (workers.size() * 4));
    {
      std::lock_guard lock(pool_mu);
      job_ids = ids;
      job_staging = out;
      job_total = total;
      job_chunk = chunk;
      job_ready_flag = nullptr;
      job_ready_seq = 0;
      job_next.store(0, std::memory_order_relaxed);
      job_done.store(0, std::memory_order_relaxed);
      workers_left.store(workers.size(), std::memory_order_release);
      ++job_gen;
    }
    pool_cv.notify_all();
    run_work_steal(ids, out, total, chunk, nullptr, 0);
    while (job_done.load(std::memory_order_acquire) < total ||
           workers_left.load(std::memory_order_acquire) > 0) {
      cpu_pause();
    }
  }

  void gather_async_begin(const std::uint32_t* ids, std::int32_t T, void* dst,
                          std::uint32_t* ready_flag_host, std::uint32_t seq) {
    if (async_active) gather_async_finish();
    if (shards.empty() || T <= 0) {
      if (ready_flag_host != nullptr) __atomic_store_n(ready_flag_host, seq, __ATOMIC_RELEASE);
      return;
    }
    const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(total_heads);
    auto* out = static_cast<std::uint8_t*>(dst);
    // When resident in RAM (`is_int4`) and T <= 2 (<= 32 tiny rows, ~2-4 KB), inline gather takes
    // ~1-2 us vs ~20-40 us of waking 12 sleeping worker threads via FUTEX_WAKE.
    if (is_int4 && T <= 2) {
      gather_slice(ids, out, 0, total);
      if (ready_flag_host != nullptr) __atomic_store_n(ready_flag_host, seq, __ATOMIC_RELEASE);
      return;
    }
    if (T > 16) {
      gather_sync(ids, T, dst);
      if (ready_flag_host != nullptr) __atomic_store_n(ready_flag_host, seq, __ATOMIC_RELEASE);
      return;
    }
    ensure_pool();
    while (workers_left.load(std::memory_order_acquire) > 0) cpu_pause();
    async_ids.assign(ids, ids + total);
    {
      std::lock_guard lock(pool_mu);
      job_ids = async_ids.data();
      job_staging = out;
      job_total = total;
      job_chunk = 8;
      job_ready_flag = ready_flag_host;
      job_ready_seq = seq;
      job_next.store(0, std::memory_order_relaxed);
      job_done.store(0, std::memory_order_relaxed);
      workers_left.store(workers.size(), std::memory_order_release);
      ++job_gen;
    }
    async_active = true;
    pool_cv.notify_all();
  }

  void gather_async_finish() {
    if (!async_active) return;
    run_work_steal(job_ids, job_staging, job_total, job_chunk, job_ready_flag, job_ready_seq);
    while (job_done.load(std::memory_order_acquire) < job_total) {
      cpu_pause();
    }
    async_active = false;
  }

  static bool mapping_mostly_resident(const void* addr, std::size_t length) noexcept {
    if (!addr || length == 0) return true;
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return false;
    const std::size_t ps = static_cast<std::size_t>(page_sz);
    const std::size_t total_pages = (length + ps - 1) / ps;
    const std::size_t stride = std::max<std::size_t>(1, total_pages / 1024);
    std::size_t checked = 0, resident = 0;
    unsigned char vec = 0;
    const auto* base = static_cast<const unsigned char*>(addr);
    for (std::size_t pg = 0; pg < total_pages; pg += stride) {
      if (::mincore(const_cast<unsigned char*>(base + pg * ps), ps, &vec) == 0) {
        ++checked;
        if (vec & 1u) ++resident;
      }
    }
    return checked > 0 && (resident * 10 >= checked * 9);
  }

  void start_prewarm(int mode) {
    if (is_int4 || shards.empty() || prewarm_thread.joinable()) return;
    int force = mode;
    if (force < 0) {
      if (const char* env = std::getenv("QWUNNER_PLE_PREWARM")) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
      }
    }
    if (force == 0) return;

    struct PrewarmTarget {
      std::filesystem::path path;
      const void* addr = nullptr;
      std::size_t length = 0;
    };
    std::unordered_set<const SafetensorsFile*> seen;
    std::vector<PrewarmTarget> targets;
    std::uint64_t total_bytes = 0;
    for (const auto& sh : shards) {
      if (sh.file == nullptr || !seen.insert(sh.file).second) continue;
      if (sh.file->mapped_data() == nullptr || sh.file->file_size() == 0) continue;
      targets.push_back({sh.file->path(), sh.file->mapped_data(),
                         static_cast<std::size_t>(sh.file->file_size())});
      total_bytes += sh.file->file_size();
    }
    if (targets.empty()) return;
    if (force != 1 && total_bytes < (64ull << 20)) return;  // skip tiny synthetic test files
    if (force != 1) {
      struct statfs sfs{};
      if (::statfs(targets.front().path.c_str(), &sfs) == 0) {
        const auto ft = static_cast<std::uint64_t>(sfs.f_type);
        // exFAT (0x2011BAB0), FAT/VFAT (0x4d44), FUSE/NTFS-3G (0x65735546), CIFS/SMB, NFS
        if (ft == 0x2011BAB0ull || ft == 0x4d44ull || ft == 0x65735546ull ||
            ft == 0xFF534D42ull || ft == 0xFE534D42ull || ft == 0x6969ull) {
          spdlog::info(
              "qwunner: PLE page-cache prewarm skipped on external/FUSE filesystem "
              "(pass --ple-prewarm to force)");
          return;
        }
      }
    }
    const std::uint64_t avail = mem_available_bytes();
    const std::uint64_t need = total_bytes + (8ull << 30);
    if (force != 1 && avail > 0 && avail < need) {
      spdlog::info("qwunner: PLE page-cache prewarm skipped (MemAvailable {:.1f} GiB < {:.1f} GiB)",
                   double(avail) / double(1ull << 30), double(need) / double(1ull << 30));
      return;
    }

    prewarm_stop.store(false, std::memory_order_relaxed);
    prewarm_thread = std::thread([this, targets = std::move(targets)] {
      constexpr std::size_t kChunk = 4ull << 20;
      for (const auto& t : targets) {
        if (prewarm_stop.load(std::memory_order_relaxed)) return;
        if (mapping_mostly_resident(t.addr, t.length)) continue;
        const int fd = ::open(t.path.c_str(), O_RDONLY);
        if (fd < 0) continue;
        std::size_t off = 0;
        while (off < t.length && !prewarm_stop.load(std::memory_order_relaxed)) {
          while (prewarm_pause.load(std::memory_order_relaxed) > 0 &&
                 !prewarm_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          if (prewarm_stop.load(std::memory_order_relaxed)) break;
          const std::size_t want = std::min(kChunk, t.length - off);
          (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(want),
                                POSIX_FADV_WILLNEED);
          off += want;
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        ::close(fd);
      }
    });
  }
};

namespace {

using namespace qwunner::kernels;

inline float fp8_e4m3_to_f32_host(std::uint8_t bits) {
  const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
  const int exp = (bits >> 3) & 0x0Fu;
  const int mant = bits & 0x07u;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -9);
  if (exp == 15 && mant == 7) return 0.0f;  // NaN -> 0
  return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

// Reads a slice `[row0, row0 + rows)` of a single 2D safetensors tensor as BF16 into `dst`.
void read_tensor_rows_as_bf16(const SafetensorsModel& sf, const std::string& name,
                              std::int32_t row0, std::int32_t rows, __nv_bfloat16* dst) {
  const auto ref = sf.at(name);
  const std::int64_t cols = (ref->shape.size() >= 2) ? ref->shape[1] : ref->numel();
  const std::int64_t n = static_cast<std::int64_t>(rows) * cols;
  if (ref->dtype == "BF16") {
    const std::uint64_t off_b = static_cast<std::uint64_t>(row0) * cols * sizeof(__nv_bfloat16);
    const std::uint64_t len_b = static_cast<std::uint64_t>(n) * sizeof(__nv_bfloat16);
    if (const void* mp = ref.file->tensor_ptr(*ref.tensor)) {
      std::memcpy(dst, static_cast<const std::uint8_t*>(mp) + off_b, len_b);
    } else {
      ref.file->read_range(ref->offset + off_b, len_b, dst);
    }
    return;
  }
  if (ref->dtype == "F32") {
    const std::uint64_t off_b = static_cast<std::uint64_t>(row0) * cols * sizeof(float);
    const std::uint64_t len_b = static_cast<std::uint64_t>(n) * sizeof(float);
    std::vector<float> tmp(static_cast<std::size_t>(n));
    ref.file->read_range(ref->offset + off_b, len_b, tmp.data());
    for (std::int64_t i = 0; i < n; ++i) dst[i] = __float2bfloat16(tmp[static_cast<std::size_t>(i)]);
    return;
  }
  if (ref->dtype == "F8_E4M3") {
    std::string base = name;
    if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
      base.resize(base.size() - 7);
    }
    const std::uint64_t off_b = static_cast<std::uint64_t>(row0) * cols;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(n));
    ref.file->read_range(ref->offset + off_b, static_cast<std::uint64_t>(n), raw.data());
    const std::string sinv = base + ".weight_scale_inv";
    if (ref->shape.size() == 2 && sf.contains(sinv)) {
      const auto sref = sf.at(sinv);
      const auto sraw = sf.read(sinv);
      const std::int64_t s_cols = (sref->shape.size() >= 2) ? sref->shape[1] : 1;
      const auto* sc = reinterpret_cast<const float*>(sraw.data());
      for (std::int32_t r = 0; r < rows; ++r) {
        const std::int64_t br = static_cast<std::int64_t>(row0 + r) >> 7;
        for (std::int64_t c = 0; c < cols; ++c) {
          const float s = sc[br * s_cols + (c >> 7)];
          dst[static_cast<std::size_t>(r) * cols + c] =
              __float2bfloat16(fp8_e4m3_to_f32_host(raw[static_cast<std::size_t>(r) * cols + c]) * s);
        }
      }
    } else {
      float sc = 1.0f;
      if (sf.contains(base + ".weight_scale")) {
        auto sb = sf.read(base + ".weight_scale");
        if (sb.size() == 4) std::memcpy(&sc, sb.data(), 4);
      }
      for (std::int64_t i = 0; i < n; ++i) {
        dst[i] = __float2bfloat16(fp8_e4m3_to_f32_host(raw[static_cast<std::size_t>(i)]) * sc);
      }
    }
    return;
  }
  throw std::runtime_error("weights: unsupported BF16 dtype " + ref->dtype + " for " + name);
}

// Parallel double-buffered pinned-staging dense weight upload + FP8 quantization pipeline.
// Eliminates ~300 per-tensor cudaStreamSynchronize stalls on 35B-A3B while keeping temp VRAM <= 64 MiB.
struct LoadScratch {
  DeviceBuffer dev_bf16;
  void* pinned = nullptr;
  std::size_t pinned_bytes = 0;

  struct DenseJob {
    const SafetensorsModel* sf = nullptr;
    std::vector<std::string> tensor_names;
    void* dst_data = nullptr;
    float* dst_scales = nullptr;
    std::int32_t total_n = 0;
    std::int32_t k = 0;
    bool want_fp8 = false;
  };
  std::vector<DenseJob> dense_jobs;

  ~LoadScratch() {
    if (pinned) cudaFreeHost(pinned);
  }
  void ensure(std::size_t bytes) {
    if (dev_bf16.bytes < bytes) dev_bf16 = DeviceBuffer(bytes);
    if (pinned_bytes < bytes) {
      if (pinned) cudaFreeHost(pinned);
      pinned = nullptr;
      pinned_bytes = 0;
      const std::size_t alloc_b = std::max<std::size_t>(bytes, 16ull << 20);
      if (cudaHostAlloc(&pinned, alloc_b, cudaHostAllocPortable) == cudaSuccess) {
        pinned_bytes = alloc_b;
      }
    }
  }

  void flush_dense(cudaStream_t stream) {
    if (dense_jobs.empty()) return;
    constexpr std::size_t kAlign = 256;
    auto align_up = [](std::size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); };

    // Determine ping-pong staging size: capped at 64 MiB unless a single concat tensor is larger.
    std::size_t total_bf16_b = 0;
    std::size_t min_stage_b = 0;
    bool any_fp8 = false;
    for (const auto& j : dense_jobs) {
      const std::size_t jb =
          align_up(static_cast<std::size_t>(j.total_n) * j.k * sizeof(__nv_bfloat16));
      total_bf16_b += jb;
      if (j.want_fp8) any_fp8 = true;
      if (j.tensor_names.size() > 1) {
        min_stage_b = std::max(min_stage_b, jb);
      } else {
        min_stage_b = std::max(min_stage_b, align_up(static_cast<std::size_t>(j.k) * sizeof(__nv_bfloat16)));
      }
    }
    const std::size_t stage_bytes =
        std::max<std::size_t>(min_stage_b, std::min<std::size_t>(total_bf16_b, 64ull << 20));

    struct Chunk {
      std::size_t job_idx = 0;
      std::int32_t row0 = 0;
      std::int32_t rows = 0;
      std::size_t h_off = 0;
      std::size_t bytes = 0;
    };
    struct Batch {
      std::vector<Chunk> chunks;
      std::size_t used = 0;
    };
    std::vector<Batch> batches;
    batches.emplace_back();
    for (std::size_t ji = 0; ji < dense_jobs.size(); ++ji) {
      const auto& j = dense_jobs[ji];
      const std::size_t row_b = static_cast<std::size_t>(j.k) * sizeof(__nv_bfloat16);
      const std::int32_t max_rows =
          (j.tensor_names.size() == 1)
              ? std::max<std::int32_t>(1, static_cast<std::int32_t>(stage_bytes / row_b))
              : j.total_n;
      for (std::int32_t r0 = 0; r0 < j.total_n; r0 += max_rows) {
        const std::int32_t nr = std::min(max_rows, j.total_n - r0);
        const std::size_t nb = static_cast<std::size_t>(nr) * row_b;
        const std::size_t anb = align_up(nb);
        if (batches.back().used + anb > stage_bytes && !batches.back().chunks.empty()) {
          batches.emplace_back();
        }
        auto& cur = batches.back();
        cur.chunks.push_back({ji, r0, nr, cur.used, nb});
        cur.used += anb;
      }
    }

    PinnedHostBuffer h_stage[2] = {PinnedHostBuffer(stage_bytes), PinnedHostBuffer(stage_bytes)};
    DeviceBuffer d_stage_local;
    if (any_fp8) d_stage_local = DeviceBuffer(stage_bytes);
    cudaEvent_t stage_done[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaEventCreateWithFlags(&stage_done[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&stage_done[1], cudaEventDisableTiming));
    struct EvGuard {
      cudaEvent_t* ev;
      ~EvGuard() {
        if (ev[0]) cudaEventDestroy(ev[0]);
        if (ev[1]) cudaEventDestroy(ev[1]);
      }
    } ev_guard{stage_done};

    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t max_threads = std::clamp<std::size_t>(hw ? hw : 8u, 2u, 8u);

    for (std::size_t bi = 0; bi < batches.size(); ++bi) {
      const int slot = static_cast<int>(bi & 1);
      if (bi >= 2) CUDA_CHECK(cudaEventSynchronize(stage_done[slot]));
      auto* h_base = static_cast<std::uint8_t*>(h_stage[slot].data());
      const auto& batch = batches[bi];

      auto fill_chunk = [&](const Chunk& ch) {
        const auto& j = dense_jobs[ch.job_idx];
        auto* dst_bf16 = reinterpret_cast<__nv_bfloat16*>(h_base + ch.h_off);
        if (j.tensor_names.size() == 1) {
          read_tensor_rows_as_bf16(*j.sf, j.tensor_names[0], ch.row0, ch.rows, dst_bf16);
        } else {
          std::size_t elem_off = 0;
          for (const auto& tname : j.tensor_names) {
            const auto ref = j.sf->at(tname);
            const auto nr = static_cast<std::int32_t>(ref->shape[0]);
            read_tensor_rows_as_bf16(*j.sf, tname, 0, nr, dst_bf16 + elem_off);
            elem_off += static_cast<std::size_t>(nr) * j.k;
          }
        }
      };

      const std::size_t n_threads =
          (batch.chunks.size() >= 2 && batch.used >= (1ull << 20))
              ? std::min(max_threads, batch.chunks.size())
              : 1u;
      if (n_threads <= 1) {
        for (const auto& ch : batch.chunks) fill_chunk(ch);
      } else {
        std::atomic<std::size_t> next_c{0};
        std::exception_ptr err;
        std::mutex err_mu;
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (std::size_t t = 0; t < n_threads; ++t) {
          workers.emplace_back([&] {
            try {
              for (;;) {
                const std::size_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
                if (ci >= batch.chunks.size()) return;
                fill_chunk(batch.chunks[ci]);
              }
            } catch (...) {
              std::lock_guard lock(err_mu);
              if (!err) err = std::current_exception();
            }
          });
        }
        for (auto& w : workers) w.join();
        if (err) std::rethrow_exception(err);
      }

      // Async H2D + optional GPU FP8 row quantization on `stream` (zero per-tensor sync!).
      for (const auto& ch : batch.chunks) {
        const auto& j = dense_jobs[ch.job_idx];
        const void* h_src = h_base + ch.h_off;
        if (j.want_fp8) {
          void* d_tmp = static_cast<std::uint8_t*>(d_stage_local.p) + ch.h_off;
          CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_src, ch.bytes, cudaMemcpyHostToDevice, stream));
          auto* dst_codes =
              static_cast<std::uint8_t*>(j.dst_data) + static_cast<std::size_t>(ch.row0) * j.k;
          float* dst_sc = j.dst_scales + ch.row0;
          quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_tmp), ch.rows, j.k,
                                   dst_codes, dst_sc, stream);
        } else {
          void* d_dst = static_cast<std::uint8_t*>(j.dst_data) +
                        static_cast<std::size_t>(ch.row0) * j.k * sizeof(__nv_bfloat16);
          CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, ch.bytes, cudaMemcpyHostToDevice, stream));
        }
      }
      CUDA_CHECK(cudaEventRecord(stage_done[slot], stream));
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    dense_jobs.clear();
  }
};

DeviceBuffer load_norm_f32(const SafetensorsModel& sf, const std::string& name, bool one_plus_w) {
  const auto ref = sf.at(name);
  const auto raw = sf.read(name);
  const std::int64_t n = ref->numel();
  std::vector<float> f32(static_cast<std::size_t>(n));
  if (ref->dtype == "F32") {
    std::memcpy(f32.data(), raw.data(), f32.size() * sizeof(float));
  } else if (ref->dtype == "BF16") {
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(raw.data());
    for (std::int64_t i = 0; i < n; ++i) f32[i] = __bfloat162float(src[i]);
  } else {
    throw std::runtime_error("weights: unsupported norm dtype " + ref->dtype + " for " + name);
  }
  if (one_plus_w) {
    for (float& v : f32) v += 1.0f;
  }
  DeviceBuffer buf(f32.size() * sizeof(float));
  buf.copy_from_host(f32.data(), buf.bytes);
  return buf;
}

std::vector<__nv_bfloat16> read_as_bf16_host(const SafetensorsModel& sf, const std::string& name) {
  const auto ref = sf.at(name);
  const auto raw = sf.read(name);
  const std::int64_t n = ref->numel();
  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(n));
  if (ref->dtype == "BF16") {
    std::memcpy(out.data(), raw.data(), out.size() * sizeof(__nv_bfloat16));
  } else if (ref->dtype == "F32") {
    const auto* src = reinterpret_cast<const float*>(raw.data());
    for (std::int64_t i = 0; i < n; ++i) out[i] = __float2bfloat16(src[i]);
  } else if (ref->dtype == "F8_E4M3") {
    // Supports FP8-E4M3 block-128 (`weight_scale_inv`) or scalar `weight_scale`.
    std::string base = name;
    if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
      base.resize(base.size() - 7);
    }
    const std::string sinv = base + ".weight_scale_inv";
    if (ref->shape.size() == 2 && sf.contains(sinv)) {
      const auto sref = sf.at(sinv);
      const auto sraw = sf.read(sinv);
      const std::int64_t rows = ref->shape[0];
      const std::int64_t cols = ref->shape[1];
      const std::int64_t s_cols = (sref->shape.size() >= 2) ? sref->shape[1] : 1;
      const auto* sc = reinterpret_cast<const float*>(sraw.data());
      for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t br = r >> 7;
        for (std::int64_t c = 0; c < cols; ++c) {
          const float s = sc[br * s_cols + (c >> 7)];
          out[static_cast<std::size_t>(r * cols + c)] = __float2bfloat16(
              fp8_e4m3_to_f32_host(static_cast<std::uint8_t>(raw[static_cast<std::size_t>(r * cols + c)])) * s);
        }
      }
    } else {
      float sc = 1.0f;
      if (sf.contains(base + ".weight_scale")) {
        auto sb = sf.read(base + ".weight_scale");
        if (sb.size() == 4) std::memcpy(&sc, sb.data(), 4);
      }
      for (std::int64_t i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] = __float2bfloat16(
            fp8_e4m3_to_f32_host(static_cast<std::uint8_t>(raw[static_cast<std::size_t>(i)])) * sc);
      }
    }
  } else {
    throw std::runtime_error("weights: unsupported BF16 dtype " + ref->dtype + " for " + name);
  }
  return out;
}

DeviceBuffer load_bf16_raw(const SafetensorsModel& sf, const std::string& name) {
  auto bf = read_as_bf16_host(sf, name);
  DeviceBuffer buf(bf.size() * sizeof(__nv_bfloat16));
  buf.copy_from_host(bf.data(), buf.bytes);
  return buf;
}

OwnedLinear upload_bf16_or_fp8(const __nv_bfloat16* host_bf16, std::int32_t n, std::int32_t k,
                               bool want_fp8, LoadScratch& scratch, cudaStream_t stream) {
  OwnedLinear out;
  const std::size_t bytes = static_cast<std::size_t>(n) * k * sizeof(__nv_bfloat16);
  if (want_fp8 && k >= 64) {
    scratch.ensure(bytes);
    if (scratch.pinned) {
      std::memcpy(scratch.pinned, host_bf16, bytes);
      CUDA_CHECK(cudaMemcpyAsync(scratch.dev_bf16.p, scratch.pinned, bytes,
                                 cudaMemcpyHostToDevice, stream));
    } else {
      scratch.dev_bf16.copy_from_host(host_bf16, bytes);
    }
    out.data_buf = DeviceBuffer(static_cast<std::size_t>(n) * k);
    out.scale_buf = DeviceBuffer(static_cast<std::size_t>(n) * sizeof(float));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(scratch.dev_bf16.p), n, k,
                             static_cast<std::uint8_t*>(out.data_buf.p),
                             static_cast<float*>(out.scale_buf.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out.view = {WeightFormat::FP8_ROW, out.data_buf.p, out.scale_buf.p, 1.0f, n, k};
  } else {
    out.data_buf = DeviceBuffer(bytes);
    if (bytes >= (1ull << 20)) {
      scratch.ensure(bytes);
      if (scratch.pinned) {
        std::memcpy(scratch.pinned, host_bf16, bytes);
        CUDA_CHECK(cudaMemcpyAsync(out.data_buf.p, scratch.pinned, bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
      } else {
        out.data_buf.copy_from_host(host_bf16, bytes);
      }
    } else {
      out.data_buf.copy_from_host(host_bf16, bytes);
    }
    out.view = {WeightFormat::BF16, out.data_buf.p, nullptr, 1.0f, n, k};
  }
  return out;
}

OwnedLinear load_linear(const SafetensorsModel& sf, const std::string& base_prefix, bool want_fp8,
                        LoadScratch& scratch, cudaStream_t stream) {
  const std::string w_name = base_prefix + ".weight";
  const auto ref = sf.at(w_name);
  if (ref->shape.size() != 2) {
    throw std::runtime_error("weights: expected 2D tensor for " + w_name);
  }
  const std::int32_t n = static_cast<std::int32_t>(ref->shape[0]);

  const std::string ws_name = base_prefix + ".weight_scale";
  const std::string ws2_name = base_prefix + ".weight_scale_2";
  if (ref->dtype == "U8" && sf.contains(ws_name)) {
    OwnedLinear out;
    const std::int32_t k = static_cast<std::int32_t>(ref->shape[1] * 2);
    const auto raw_w = sf.read(w_name);
    const auto raw_s = sf.read(ws_name);
    float s2 = 1.0f;
    if (sf.contains(ws2_name)) {
      const auto raw_s2 = sf.read(ws2_name);
      if (raw_s2.size() == 4) std::memcpy(&s2, raw_s2.data(), 4);
    }
    out.data_buf = DeviceBuffer(raw_w.size());
    out.scale_buf = DeviceBuffer(raw_s.size());
    out.data_buf.copy_from_host(raw_w.data(), raw_w.size());
    out.scale_buf.copy_from_host(raw_s.data(), raw_s.size());
    out.view = {WeightFormat::NVFP4_G16, out.data_buf.p, out.scale_buf.p, s2, n, k};
    return out;
  }

  const std::int32_t k = static_cast<std::int32_t>(ref->shape[1]);
  const bool fp8_ok = (want_fp8 && k >= 64);
  OwnedLinear out;
  if (fp8_ok) {
    out.data_buf = DeviceBuffer(static_cast<std::size_t>(n) * k);
    out.scale_buf = DeviceBuffer(static_cast<std::size_t>(n) * sizeof(float));
    out.view = {WeightFormat::FP8_ROW, out.data_buf.p, out.scale_buf.p, 1.0f, n, k};
  } else {
    out.data_buf = DeviceBuffer(static_cast<std::size_t>(n) * k * sizeof(__nv_bfloat16));
    out.view = {WeightFormat::BF16, out.data_buf.p, nullptr, 1.0f, n, k};
  }
  scratch.dense_jobs.push_back(LoadScratch::DenseJob{
      &sf, {w_name}, out.data_buf.p, static_cast<float*>(out.scale_buf.p), n, k, fp8_ok});
  (void)stream;
  return out;
}

// Row-concatenates 2+ dense projections [N_i, K] into one fused matrix [sum N_i, K] via parallel
// double-buffered staging (zero per-tensor cudaStreamSynchronize).
OwnedLinear load_linear_concat(const SafetensorsModel& sf,
                               const std::vector<std::string>& base_prefixes, bool want_fp8,
                               LoadScratch& scratch, cudaStream_t stream) {
  std::int32_t total_n = 0;
  std::int32_t k = -1;
  std::vector<std::string> names;
  names.reserve(base_prefixes.size());
  for (const auto& pfx : base_prefixes) {
    const std::string wn = pfx + ".weight";
    const auto ref = sf.at(wn);
    if (ref->shape.size() != 2) throw std::runtime_error("weights: expected 2D for " + pfx);
    if (k < 0) k = static_cast<std::int32_t>(ref->shape[1]);
    else if (ref->shape[1] != k) throw std::runtime_error("weights: K mismatch in concat " + pfx);
    total_n += static_cast<std::int32_t>(ref->shape[0]);
    names.push_back(wn);
  }
  const bool fp8_ok = (want_fp8 && k >= 64);
  OwnedLinear out;
  if (fp8_ok) {
    out.data_buf = DeviceBuffer(static_cast<std::size_t>(total_n) * k);
    out.scale_buf = DeviceBuffer(static_cast<std::size_t>(total_n) * sizeof(float));
    out.view = {WeightFormat::FP8_ROW, out.data_buf.p, out.scale_buf.p, 1.0f, total_n, k};
  } else {
    out.data_buf = DeviceBuffer(static_cast<std::size_t>(total_n) * k * sizeof(__nv_bfloat16));
    out.view = {WeightFormat::BF16, out.data_buf.p, nullptr, 1.0f, total_n, k};
  }
  scratch.dense_jobs.push_back(LoadScratch::DenseJob{
      &sf, std::move(names), out.data_buf.p, static_cast<float*>(out.scale_buf.p), total_n, k,
      fp8_ok});
  (void)stream;
  return out;
}

GrBlockWeights load_gr_block(const SafetensorsModel& sf, const std::string& pfx,
                             const std::string& fallback_norm_name, bool has_gr, bool has_inject,
                             bool dense_fp8, LoadScratch& scratch, cudaStream_t stream) {
  GrBlockWeights gr;
  if (!has_gr) {
    gr.hc_norm = load_norm_f32(sf, fallback_norm_name, /*one_plus_w=*/true);
    return gr;
  }
  gr.hc_norm = load_norm_f32(sf, pfx + ".hc_norm.weight", /*one_plus_w=*/true);
  gr.down = load_linear(sf, pfx + ".input_mix_weight_down", dense_fp8, scratch, stream);
  gr.up = load_linear(sf, pfx + ".input_mix_weight_up", dense_fp8, scratch, stream);
  if (has_inject) {
    gr.inject = load_bf16_raw(sf, pfx + ".block_inject_weight.weight");
  }
  return gr;
}

DFlashNvfp4Weight load_dflash_nvfp4_concat(const SafetensorsModel& sf,
                                           const std::vector<std::string>& bases,
                                           bool interleave_half, LoadScratch& scratch,
                                           cudaStream_t stream) {
  std::int32_t total_n = 0;
  std::int32_t k = 0;
  for (const auto& b : bases) {
    const auto r = sf.at(b + ".weight");
    if (r->shape.size() != 2) {
      throw std::runtime_error("dflash nvfp4: expected 2D tensor " + b + ".weight");
    }
    const auto n_i = static_cast<std::int32_t>(r->shape[0]);
    const auto k_i = static_cast<std::int32_t>(r->shape[1]);
    if (k == 0) k = k_i;
    else if (k != k_i) throw std::runtime_error("dflash nvfp4: K mismatch in concat " + b);
    total_n += n_i;
  }
  std::vector<__nv_bfloat16> cat(static_cast<std::size_t>(total_n) * k);
  std::size_t off = 0;
  for (const auto& b : bases) {
    auto part = read_as_bf16_host(sf, b + ".weight");
    std::memcpy(cat.data() + off, part.data(), part.size() * sizeof(__nv_bfloat16));
    off += part.size();
  }
  const std::size_t bytes = cat.size() * sizeof(__nv_bfloat16);
  scratch.ensure(bytes);
  if (scratch.pinned) {
    std::memcpy(scratch.pinned, cat.data(), bytes);
    CUDA_CHECK(cudaMemcpyAsync(scratch.dev_bf16.p, scratch.pinned, bytes, cudaMemcpyHostToDevice,
                               stream));
  } else {
    scratch.dev_bf16.copy_from_host(cat.data(), bytes);
  }

  DFlashNvfp4Weight out;
  out.n = total_n;
  out.k = k;
  out.codes_buf = DeviceBuffer(static_cast<std::size_t>(total_n) * (k / 2));
  out.scales_buf = DeviceBuffer(static_cast<std::size_t>(total_n) * (k / 16));
  out.row_scale2_buf = DeviceBuffer(static_cast<std::size_t>(total_n) * sizeof(float));
  dflash_quantize_bf16_to_nvfp4(static_cast<const __nv_bfloat16*>(scratch.dev_bf16.p), total_n, k,
                                interleave_half, static_cast<std::uint8_t*>(out.codes_buf.p),
                                static_cast<std::uint8_t*>(out.scales_buf.p),
                                static_cast<float*>(out.row_scale2_buf.p), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  out.codes = static_cast<const std::uint8_t*>(out.codes_buf.p);
  out.scales = static_cast<const std::uint8_t*>(out.scales_buf.p);
  out.row_scale2 = static_cast<const float*>(out.row_scale2_buf.p);
  return out;
}

std::vector<std::int32_t> try_load_draft_vocab_ids(const RuntimeOptions& opt, std::int32_t vocab) {
  std::filesystem::path p = opt.draft_vocab_path;
  if (p.empty() && !opt.model_dir.empty() && std::filesystem::exists(opt.model_dir / "draft-vocab.bin")) {
    p = opt.model_dir / "draft-vocab.bin";
  }
  if (p.empty() && !opt.dflash_dir.empty() && std::filesystem::exists(opt.dflash_dir / "draft-vocab.bin")) {
    p = opt.dflash_dir / "draft-vocab.bin";
  }
  if (p.empty()) return {};
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) {
    if (!opt.draft_vocab_path.empty()) {
      throw std::runtime_error("draft-vocab: cannot open " + p.string());
    }
    return {};
  }
  const auto sz = in.tellg();
  if (sz <= 0 || (sz % 4) != 0) {
    throw std::runtime_error("draft-vocab: invalid file size in " + p.string());
  }
  const std::size_t n = static_cast<std::size_t>(sz / 4);
  if (n > static_cast<std::size_t>(vocab) || (n % 4) != 0) {
    throw std::runtime_error("draft-vocab: invalid entry count " + std::to_string(n));
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::int32_t> ids(n);
  in.read(reinterpret_cast<char*>(ids.data()), sz);
  for (std::int32_t id : ids) {
    if (id < 0 || id >= vocab) {
      throw std::runtime_error("draft-vocab: token id out of range: " + std::to_string(id));
    }
  }
  return ids;
}

void load_qsa_block(const SafetensorsModel& sf, const std::string& ap, const ModelConfig& cfg,
                    bool dense_fp8, QsaLayerWeights& q, LoadScratch& scratch, cudaStream_t stream) {
  q.qkv = load_linear_concat(sf, {ap + ".q_proj", ap + ".k_proj", ap + ".v_proj"}, dense_fp8, scratch, stream);
  q.o_proj = load_linear(sf, ap + ".o_proj", dense_fp8, scratch, stream);
  q.q_norm = load_norm_f32(sf, ap + ".q_norm.weight", /*one_plus_w=*/true);
  q.k_norm = load_norm_f32(sf, ap + ".k_norm.weight", /*one_plus_w=*/true);
  if (cfg.has_qsa_indexer() && sf.contains(ap + ".indexer.index_qk_proj.weight")) {
    q.idx_qk_proj = load_linear(sf, ap + ".indexer.index_qk_proj", /*want_fp8=*/false, scratch, stream);
    q.idx_q_norm = load_norm_f32(sf, ap + ".indexer.q_layernorm.weight", true);
    q.idx_k_norm = load_norm_f32(sf, ap + ".indexer.k_layernorm.weight", true);
  }
}

void load_moe_layer(const SafetensorsModel& sf, const SafetensorsFile* quant_pack,
                    int layer_idx_for_pack, const std::string& pfx, const ModelConfig& cfg,
                    bool dense_fp8, bool want_nvfp4_quant, LoadScratch& scratch,
                    std::vector<UploadRequest>& bulk_reqs, MoeLayerWeights& m,
                    cudaStream_t stream) {
  m.router = load_linear(sf, pfx + ".gate", /*want_fp8=*/false, scratch, stream);

  const int E = cfg.num_experts;
  const int H = cfg.hidden;
  const int I = cfg.moe_inter;
  m.view.num_experts = E;
  m.view.hidden = H;
  m.view.inter = I;

  // 1. Optional VQ2 / OQ3 compressed expert pack override for this layer (batched async upload!).
  if (quant_pack && layer_idx_for_pack >= 0) {
    const std::string lp = "layers." + std::to_string(layer_idx_for_pack) + ".";
    const bool has_vq2 = quant_pack->contains(lp + "gate_vq2");
    const bool has_oq3 = quant_pack->contains(lp + "gate_oq3");
    if (has_vq2 || has_oq3) {
      const std::string tag = has_vq2 ? "vq2" : "oq3";
      m.view.format = has_vq2 ? MoeFormat::VQ2 : MoeFormat::OQ3;
      auto queue_pack_t = [&](const std::string& name, DeviceBuffer& dst) {
        const auto& t = quant_pack->at(name);
        dst = DeviceBuffer(t.bytes);
        bulk_reqs.push_back(upload_request(*quant_pack, t, dst.p));
      };
      queue_pack_t(lp + "gate_" + tag, m.gate_w);
      queue_pack_t(lp + "gate_scale", m.gate_s);
      queue_pack_t(lp + "gate_scale2", m.gate_s2);
      queue_pack_t(lp + "up_" + tag, m.up_w);
      queue_pack_t(lp + "up_scale", m.up_s);
      queue_pack_t(lp + "up_scale2", m.up_s2);
      queue_pack_t(lp + "down_" + tag, m.down_w);
      queue_pack_t(lp + "down_scale", m.down_s);
      queue_pack_t(lp + "down_scale2", m.down_s2);
      m.view.gate_w = m.gate_w.p; m.view.gate_s = m.gate_s.p; m.view.gate_s2 = static_cast<const float*>(m.gate_s2.p);
      m.view.up_w = m.up_w.p; m.view.up_s = m.up_s.p; m.view.up_s2 = static_cast<const float*>(m.up_s2.p);
      m.view.down_w = m.down_w.p; m.view.down_s = m.down_s.p; m.view.down_s2 = static_cast<const float*>(m.down_s2.p);
      goto load_shared;
    }
  }

  // 2. Stacked BF16 MTP experts (`experts.gate_up_proj` [E, 2*I, H], `experts.down_proj` [E, H, I]).
  if (sf.contains(pfx + ".experts.gate_up_proj")) {
    auto gu_all = read_as_bf16_host(sf, pfx + ".experts.gate_up_proj");
    auto dn_all = read_as_bf16_host(sf, pfx + ".experts.down_proj");
    if (want_nvfp4_quant) {
      m.view.format = MoeFormat::NVFP4_G16;
      const std::size_t gu_w_e = static_cast<std::size_t>(I) * (H / 2);
      const std::size_t gu_s_e = static_cast<std::size_t>(I) * (H / 16);
      const std::size_t dn_w_e = static_cast<std::size_t>(H) * (I / 2);
      const std::size_t dn_s_e = static_cast<std::size_t>(H) * (I / 16);
      m.gate_w = DeviceBuffer(gu_w_e * E); m.gate_s = DeviceBuffer(gu_s_e * E); m.gate_s2 = DeviceBuffer(4ull * E);
      m.up_w = DeviceBuffer(gu_w_e * E);   m.up_s = DeviceBuffer(gu_s_e * E);   m.up_s2 = DeviceBuffer(4ull * E);
      m.down_w = DeviceBuffer(dn_w_e * E); m.down_s = DeviceBuffer(dn_s_e * E); m.down_s2 = DeviceBuffer(4ull * E);

      std::vector<float> gs2(E), us2(E), ds2(E);
      DeviceBuffer tmp(static_cast<std::size_t>(std::max(I * H, H * I)) * 2);
      for (int e = 0; e < E; ++e) {
        const __nv_bfloat16* ge = gu_all.data() + static_cast<std::size_t>(e) * (2 * I) * H;
        const __nv_bfloat16* ue = ge + static_cast<std::size_t>(I) * H;
        const __nv_bfloat16* de = dn_all.data() + static_cast<std::size_t>(e) * H * I;
        tmp.copy_from_host(ge, static_cast<std::size_t>(I) * H * 2);
        gs2[e] = quantize_bf16_to_nvfp4_g16(static_cast<const __nv_bfloat16*>(tmp.p), I, H,
                                            static_cast<std::uint8_t*>(m.gate_w.p) + gu_w_e * e,
                                            static_cast<std::uint8_t*>(m.gate_s.p) + gu_s_e * e, stream);
        tmp.copy_from_host(ue, static_cast<std::size_t>(I) * H * 2);
        us2[e] = quantize_bf16_to_nvfp4_g16(static_cast<const __nv_bfloat16*>(tmp.p), I, H,
                                            static_cast<std::uint8_t*>(m.up_w.p) + gu_w_e * e,
                                            static_cast<std::uint8_t*>(m.up_s.p) + gu_s_e * e, stream);
        tmp.copy_from_host(de, static_cast<std::size_t>(H) * I * 2);
        ds2[e] = quantize_bf16_to_nvfp4_g16(static_cast<const __nv_bfloat16*>(tmp.p), H, I,
                                            static_cast<std::uint8_t*>(m.down_w.p) + dn_w_e * e,
                                            static_cast<std::uint8_t*>(m.down_s.p) + dn_s_e * e, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      m.gate_s2.copy_from_host(gs2.data(), gs2.size() * 4);
      m.up_s2.copy_from_host(us2.data(), us2.size() * 4);
      m.down_s2.copy_from_host(ds2.data(), ds2.size() * 4);
      m.view.gate_w = m.gate_w.p; m.view.gate_s = m.gate_s.p; m.view.gate_s2 = static_cast<const float*>(m.gate_s2.p);
      m.view.up_w = m.up_w.p; m.view.up_s = m.up_s.p; m.view.up_s2 = static_cast<const float*>(m.up_s2.p);
      m.view.down_w = m.down_w.p; m.view.down_s = m.down_s.p; m.view.down_s2 = static_cast<const float*>(m.down_s2.p);
    } else {
      m.view.format = MoeFormat::BF16;
      const std::size_t gu_e = static_cast<std::size_t>(I) * H * 2;
      m.gate_w = DeviceBuffer(gu_e * E);
      m.up_w = DeviceBuffer(gu_e * E);
      m.down_w = DeviceBuffer(dn_all.size() * 2);
      std::vector<__nv_bfloat16> g_sep(static_cast<std::size_t>(E) * I * H);
      std::vector<__nv_bfloat16> u_sep(static_cast<std::size_t>(E) * I * H);
      for (int e = 0; e < E; ++e) {
        const __nv_bfloat16* ge = gu_all.data() + static_cast<std::size_t>(e) * (2 * I) * H;
        std::memcpy(g_sep.data() + static_cast<std::size_t>(e) * I * H, ge, gu_e);
        std::memcpy(u_sep.data() + static_cast<std::size_t>(e) * I * H, ge + static_cast<std::size_t>(I) * H, gu_e);
      }
      m.gate_w.copy_from_host(g_sep.data(), m.gate_w.bytes);
      m.up_w.copy_from_host(u_sep.data(), m.up_w.bytes);
      m.down_w.copy_from_host(dn_all.data(), m.down_w.bytes);
      m.view.gate_w = m.gate_w.p; m.view.up_w = m.up_w.p; m.view.down_w = m.down_w.p;
    }
    goto load_shared;
  }

  // 3. Individual HF per-expert tensors (NVFP4 or BF16).
  {
    const auto e0_ref = sf.at(pfx + ".experts.0.gate_proj.weight");
    const bool is_nvfp4 = (e0_ref->dtype == "U8");
    const bool is_fp8_b128 = (e0_ref->dtype == "F8_E4M3");
    m.view.format = (is_nvfp4 || (is_fp8_b128 && want_nvfp4_quant)) ? MoeFormat::NVFP4_G16 : MoeFormat::BF16;

    if (is_fp8_b128) {
      // Per-expert FP8-E4M3 block-128 (e.g. satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated MTP experts).
      // Parallel multi-threaded host dequantization from mmap -> fast GPU upload/NVFP4 quantization!
      const std::size_t gu_elems = static_cast<std::size_t>(I) * H;
      const std::size_t dn_elems = static_cast<std::size_t>(H) * I;
      std::vector<__nv_bfloat16> g_all(static_cast<std::size_t>(E) * gu_elems);
      std::vector<__nv_bfloat16> u_all(static_cast<std::size_t>(E) * gu_elems);
      std::vector<__nv_bfloat16> d_all(static_cast<std::size_t>(E) * dn_elems);
      auto dequant_one = [&](const std::string& w_name, __nv_bfloat16* dst) {
        const auto ref = sf.at(w_name);
        std::string base = w_name;
        if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) base.resize(base.size() - 7);
        const auto sref = sf.at(base + ".weight_scale_inv");
        const std::int64_t rows = ref->shape[0];
        const std::int64_t cols = ref->shape[1];
        const std::int64_t s_cols = (sref->shape.size() >= 2) ? sref->shape[1] : 1;
        const auto* raw_ptr = static_cast<const std::uint8_t*>(ref.file->tensor_ptr(*ref.tensor));
        const auto* sc_ptr = static_cast<const float*>(sref.file->tensor_ptr(*sref.tensor));
        std::vector<std::byte> raw_tmp, sc_tmp;
        if (!raw_ptr) { raw_tmp = sf.read(w_name); raw_ptr = reinterpret_cast<const std::uint8_t*>(raw_tmp.data()); }
        if (!sc_ptr) { sc_tmp = sf.read(base + ".weight_scale_inv"); sc_ptr = reinterpret_cast<const float*>(sc_tmp.data()); }
        for (std::int64_t r = 0; r < rows; ++r) {
          const std::int64_t br = r >> 7;
          for (std::int64_t c = 0; c < cols; ++c) {
            const float s = sc_ptr[br * s_cols + (c >> 7)];
            dst[r * cols + c] = __float2bfloat16(fp8_e4m3_to_f32_host(raw_ptr[r * cols + c]) * s);
          }
        }
      };
      const int n_threads = std::min<int>(E, std::max<int>(1, std::min<int>(12, int(std::thread::hardware_concurrency()))));
      std::atomic<int> next_e{0};
      std::vector<std::thread> workers;
      workers.reserve(static_cast<std::size_t>(n_threads));
      for (int th = 0; th < n_threads; ++th) {
        workers.emplace_back([&]() {
          for (;;) {
            const int e = next_e.fetch_add(1, std::memory_order_relaxed);
            if (e >= E) break;
            const std::string ep = pfx + ".experts." + std::to_string(e);
            dequant_one(ep + ".gate_proj.weight", g_all.data() + static_cast<std::size_t>(e) * gu_elems);
            dequant_one(ep + ".up_proj.weight", u_all.data() + static_cast<std::size_t>(e) * gu_elems);
            dequant_one(ep + ".down_proj.weight", d_all.data() + static_cast<std::size_t>(e) * dn_elems);
          }
        });
      }
      for (auto& th : workers) th.join();

      if (want_nvfp4_quant) {
        const std::size_t gu_w_e = static_cast<std::size_t>(I) * (H / 2);
        const std::size_t gu_s_e = static_cast<std::size_t>(I) * (H / 16);
        const std::size_t dn_w_e = static_cast<std::size_t>(H) * (I / 2);
        const std::size_t dn_s_e = static_cast<std::size_t>(H) * (I / 16);
        m.gate_w = DeviceBuffer(gu_w_e * E); m.gate_s = DeviceBuffer(gu_s_e * E); m.gate_s2 = DeviceBuffer(4ull * E);
        m.up_w = DeviceBuffer(gu_w_e * E);   m.up_s = DeviceBuffer(gu_s_e * E);   m.up_s2 = DeviceBuffer(4ull * E);
        m.down_w = DeviceBuffer(dn_w_e * E); m.down_s = DeviceBuffer(dn_s_e * E); m.down_s2 = DeviceBuffer(4ull * E);

        std::vector<float> gs2(E), us2(E), ds2(E);
        const std::size_t one_bytes = std::max(gu_elems, dn_elems) * 2;
        scratch.ensure(one_bytes);
        for (int e = 0; e < E; ++e) {
          scratch.dev_bf16.copy_from_host(g_all.data() + static_cast<std::size_t>(e) * gu_elems, gu_elems * 2);
          gs2[e] = quantize_bf16_to_nvfp4_g16(static_cast<const __nv_bfloat16*>(scratch.dev_bf16.p), I, H,
                                              static_cast<std::uint8_t*>(m.gate_w.p) + gu_w_e * e,
                                              static_cast<std::uint8_t*>(m.gate_s.p) + gu_s_e * e, stream);
          scratch.dev_bf16.copy_from_host(u_all.data() + static_cast<std::size_t>(e) * gu_elems, gu_elems * 2);
          us2[e] = quantize_bf16_to_nvfp4_g16(static_cast<const __nv_bfloat16*>(scratch.dev_bf16.p), I, H,
                                              static_cast<std::uint8_t*>(m.up_w.p) + gu_w_e * e,
                                              static_cast<std::uint8_t*>(m.up_s.p) + gu_s_e * e, stream);
          scratch.dev_bf16.copy_from_host(d_all.data() + static_cast<std::size_t>(e) * dn_elems, dn_elems * 2);
          ds2[e] = quantize_bf16_to_nvfp4_g16(static_cast<const __nv_bfloat16*>(scratch.dev_bf16.p), H, I,
                                              static_cast<std::uint8_t*>(m.down_w.p) + dn_w_e * e,
                                              static_cast<std::uint8_t*>(m.down_s.p) + dn_s_e * e, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        m.gate_s2.copy_from_host(gs2.data(), gs2.size() * 4);
        m.up_s2.copy_from_host(us2.data(), us2.size() * 4);
        m.down_s2.copy_from_host(ds2.data(), ds2.size() * 4);
        m.view.gate_w = m.gate_w.p; m.view.gate_s = m.gate_s.p; m.view.gate_s2 = static_cast<const float*>(m.gate_s2.p);
        m.view.up_w = m.up_w.p; m.view.up_s = m.up_s.p; m.view.up_s2 = static_cast<const float*>(m.up_s2.p);
        m.view.down_w = m.down_w.p; m.view.down_s = m.down_s.p; m.view.down_s2 = static_cast<const float*>(m.down_s2.p);
      } else {
        m.gate_w = DeviceBuffer(g_all.size() * 2);
        m.up_w = DeviceBuffer(u_all.size() * 2);
        m.down_w = DeviceBuffer(d_all.size() * 2);
        m.gate_w.copy_from_host(g_all.data(), m.gate_w.bytes);
        m.up_w.copy_from_host(u_all.data(), m.up_w.bytes);
        m.down_w.copy_from_host(d_all.data(), m.down_w.bytes);
        m.view.gate_w = m.gate_w.p; m.view.up_w = m.up_w.p; m.view.down_w = m.down_w.p;
      }
    } else if (is_nvfp4) {
      const std::size_t gu_w_e = static_cast<std::size_t>(I) * (H / 2);
      const std::size_t gu_s_e = static_cast<std::size_t>(I) * (H / 16);
      const std::size_t dn_w_e = static_cast<std::size_t>(H) * (I / 2);
      const std::size_t dn_s_e = static_cast<std::size_t>(H) * (I / 16);

      m.gate_w = DeviceBuffer(gu_w_e * E); m.gate_s = DeviceBuffer(gu_s_e * E); m.gate_s2 = DeviceBuffer(4ull * E);
      m.up_w = DeviceBuffer(gu_w_e * E);   m.up_s = DeviceBuffer(gu_s_e * E);   m.up_s2 = DeviceBuffer(4ull * E);
      m.down_w = DeviceBuffer(dn_w_e * E); m.down_s = DeviceBuffer(dn_s_e * E); m.down_s2 = DeviceBuffer(4ull * E);

      std::vector<float> gs2(E, 1.f), us2(E, 1.f), ds2(E, 1.f);
      for (int e = 0; e < E; ++e) {
        const std::string ep = pfx + ".experts." + std::to_string(e);
        bulk_reqs.push_back(upload_request(sf.at(ep + ".gate_proj.weight"),
                                           static_cast<std::uint8_t*>(m.gate_w.p) + gu_w_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".gate_proj.weight_scale"),
                                           static_cast<std::uint8_t*>(m.gate_s.p) + gu_s_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".up_proj.weight"),
                                           static_cast<std::uint8_t*>(m.up_w.p) + gu_w_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".up_proj.weight_scale"),
                                           static_cast<std::uint8_t*>(m.up_s.p) + gu_s_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".down_proj.weight"),
                                           static_cast<std::uint8_t*>(m.down_w.p) + dn_w_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".down_proj.weight_scale"),
                                           static_cast<std::uint8_t*>(m.down_s.p) + dn_s_e * e));
        if (sf.contains(ep + ".gate_proj.weight_scale_2")) {
          const auto ref = sf.at(ep + ".gate_proj.weight_scale_2");
          if (ref->bytes == 4) ref.file->read(*ref.tensor, &gs2[e]);
        }
        if (sf.contains(ep + ".up_proj.weight_scale_2")) {
          const auto ref = sf.at(ep + ".up_proj.weight_scale_2");
          if (ref->bytes == 4) ref.file->read(*ref.tensor, &us2[e]);
        }
        if (sf.contains(ep + ".down_proj.weight_scale_2")) {
          const auto ref = sf.at(ep + ".down_proj.weight_scale_2");
          if (ref->bytes == 4) ref.file->read(*ref.tensor, &ds2[e]);
        }
      }
      m.gate_s2.copy_from_host(gs2.data(), gs2.size() * 4);
      m.up_s2.copy_from_host(us2.data(), us2.size() * 4);
      m.down_s2.copy_from_host(ds2.data(), ds2.size() * 4);
      m.view.gate_w = m.gate_w.p; m.view.gate_s = m.gate_s.p; m.view.gate_s2 = static_cast<const float*>(m.gate_s2.p);
      m.view.up_w = m.up_w.p; m.view.up_s = m.up_s.p; m.view.up_s2 = static_cast<const float*>(m.up_s2.p);
      m.view.down_w = m.down_w.p; m.view.down_s = m.down_s.p; m.view.down_s2 = static_cast<const float*>(m.down_s2.p);
    } else {
      const std::size_t gu_e = static_cast<std::size_t>(I) * H * 2;
      const std::size_t dn_e = static_cast<std::size_t>(H) * I * 2;
      m.gate_w = DeviceBuffer(gu_e * E);
      m.up_w = DeviceBuffer(gu_e * E);
      m.down_w = DeviceBuffer(dn_e * E);
      for (int e = 0; e < E; ++e) {
        const std::string ep = pfx + ".experts." + std::to_string(e);
        bulk_reqs.push_back(upload_request(sf.at(ep + ".gate_proj.weight"),
                                           static_cast<std::uint8_t*>(m.gate_w.p) + gu_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".up_proj.weight"),
                                           static_cast<std::uint8_t*>(m.up_w.p) + gu_e * e));
        bulk_reqs.push_back(upload_request(sf.at(ep + ".down_proj.weight"),
                                           static_cast<std::uint8_t*>(m.down_w.p) + dn_e * e));
      }
      m.view.gate_w = m.gate_w.p; m.view.up_w = m.up_w.p; m.view.down_w = m.down_w.p;
    }
  }

load_shared:
  if (cfg.shared_inter > 0 && sf.contains(pfx + ".shared_expert.gate_proj.weight")) {
    m.has_shared = true;
    m.shared_gate_up = load_linear_concat(
        sf, {pfx + ".shared_expert.gate_proj", pfx + ".shared_expert.up_proj"}, dense_fp8, scratch, stream);
    m.shared_down_proj = load_linear(sf, pfx + ".shared_expert.down_proj", dense_fp8, scratch, stream);
    m.shared_gate = load_linear(sf, pfx + ".shared_expert_gate", /*want_fp8=*/false, scratch, stream);
  }
}

PleLayerWeights load_ple_layer(const SafetensorsModel& sf, const SafetensorsModel* ple_override,
                               const std::string& pfx, std::int32_t layer_idx,
                               const ModelConfig& cfg, const RuntimeOptions& opt,
                               LoadScratch& scratch, cudaStream_t stream) {
  PleLayerWeights p;
  p.layer = layer_idx;
  p.head_dim = cfg.ple_head_dim();
  p.key_proj = load_linear(sf, pfx + ".key_proj", opt.dense_fp8, scratch, stream);
  p.value_proj = load_linear(sf, pfx + ".value_proj", opt.dense_fp8, scratch, stream);
  p.norm_key = load_norm_f32(sf, pfx + ".norm_key.weight", /*one_plus_w=*/true);
  p.norm_query = load_norm_f32(sf, pfx + ".norm_query.weight", /*one_plus_w=*/true);
  p.norm_conv = load_norm_f32(sf, pfx + ".norm_conv.weight", /*one_plus_w=*/true);
  p.conv_w = load_norm_f32(sf, pfx + ".conv1d.weight", /*one_plus_w=*/false);

  p.ngram_params.eos_token = cfg.eos_token_ids.empty() ? cfg.bos_token_id : cfg.eos_token_ids.back();
  p.ngram_params.heads_per_ngram = cfg.heads_per_ngram;
  p.ngram_params.ngram_size = cfg.ngram_size;

  const std::string mul_name = pfx + ".ple_embedding.layer_multipliers";
  if (sf.contains(mul_name)) {
    const auto raw = sf.read(mul_name);
    const auto ref = sf.at(mul_name);
    if (ref->dtype == "I64" && ref->numel() >= 3) {
      std::memcpy(p.ngram_params.multipliers, raw.data(), 3 * sizeof(std::int64_t));
    } else if (ref->dtype == "I32" && ref->numel() >= 3) {
      std::int32_t m32[3];
      std::memcpy(m32, raw.data(), 12);
      for (int i = 0; i < 3; ++i) p.ngram_params.multipliers[i] = m32[i];
    }
  } else {
    p.ngram_params.multipliers[0] = 1000003ll;
    p.ngram_params.multipliers[1] = 2000003ll;
    p.ngram_params.multipliers[2] = 3000017ll;
  }

  const SafetensorsModel& shard_sf = (ple_override != nullptr) ? *ple_override : sf;
  std::string expected_dtype;
  std::int64_t total_rows = 0;
  for (int s = 0; s < cfg.split_ngram_parts; ++s) {
    const std::string sname =
        pfx + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
    if (!shard_sf.contains(sname)) {
      if (ple_override != nullptr) {
        throw std::runtime_error("ple: override missing shard tensor " + sname);
      }
      break;
    }
    const auto ref = shard_sf.at(sname);
    if (ref->shape.size() != 2 || ref->shape[1] != cfg.ple_head_dim()) {
      throw std::runtime_error("ple: unexpected shape for " + sname + " (expected cols=" +
                               std::to_string(cfg.ple_head_dim()) + ")");
    }
    if (s == 0) {
      expected_dtype = ref->dtype;
      if (expected_dtype != "F8_E4M3" && expected_dtype != "BF16") {
        throw std::runtime_error("ple: unsupported dtype " + expected_dtype + " for " + sname +
                                 " (expected F8_E4M3 or BF16)");
      }
      p.is_fp8 = (expected_dtype == "F8_E4M3");
      if (p.is_fp8) {
        const std::string sc_top = pfx + ".ple_embedding.ngram_embedding.weight_scale";
        const std::string sc_s0 = pfx + ".ple_embedding.ngram_embedding.shard_0.weight_scale";
        auto read_scale_scalar = [&](const SafetensorsModel& src, const std::string& sc_name) {
          auto b = src.read(sc_name);
          if (b.size() == 4) {
            std::memcpy(&p.ngram_scale, b.data(), 4);
          } else if (b.size() == 2) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, b.data(), 2);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&p.ngram_scale, &u, 4);
          }
        };
        if (shard_sf.contains(sc_top)) {
          read_scale_scalar(shard_sf, sc_top);
        } else if (shard_sf.contains(sc_s0)) {
          read_scale_scalar(shard_sf, sc_s0);
        } else if (ple_override != nullptr && sf.contains(sc_top)) {
          read_scale_scalar(sf, sc_top);
        }
      }
    } else if (ref->dtype != expected_dtype) {
      throw std::runtime_error("ple: inconsistent dtype " + ref->dtype + " for " + sname +
                               " (expected " + expected_dtype + ")");
    }
    p.shard_row_offsets.push_back(total_rows);
    p.shards.push_back({ref.file, ref->offset, ref->shape[0], ref->shape[1]});
    if (s == 0 || ref.file != p.shards[static_cast<std::size_t>(s - 1)].file) {
      ref.file->advise_random();
    }
    total_rows += ref->shape[0];
  }

  // Exact HF prime per-head vocab sizes and offsets when present in the checkpoint!
  const int nh = cfg.ple_total_heads();
  const std::string vs_name = pfx + ".ple_embedding.ngram_heads_vocab_sizes";
  const std::string off_name = pfx + ".ple_embedding.ngram_heads_offsets";
  if (sf.contains(vs_name) && sf.contains(off_name)) {
    const auto vs_raw = sf.read(vs_name);
    const auto off_raw = sf.read(off_name);
    p.ngram_params.head_sizes.resize(static_cast<std::size_t>(nh));
    p.ngram_params.head_offsets.resize(static_cast<std::size_t>(nh));
    std::memcpy(p.ngram_params.head_sizes.data(), vs_raw.data(), static_cast<std::size_t>(nh) * 8);
    std::memcpy(p.ngram_params.head_offsets.data(), off_raw.data(), static_cast<std::size_t>(nh) * 8);
  } else {
    const std::int64_t per_head = (nh > 0 && total_rows > 0) ? (total_rows / nh) : 1;
    p.ngram_params.head_sizes.assign(static_cast<std::size_t>(nh), per_head);
    p.ngram_params.head_offsets.resize(static_cast<std::size_t>(nh));
    for (int h = 0; h < nh; ++h) p.ngram_params.head_offsets[h] = static_cast<std::int64_t>(h) * per_head;
  }

  // Build persistent PleHostRuntime (O(1) reciprocal shard lookup, 16-thread work-stealing pool,
  // optional resident INT4 host packing, and idle-only background page-cache prewarm).
  if (!p.shards.empty()) {
    auto rt = std::make_shared<PleHostRuntime>();
    rt->shards = p.shards;
    rt->shard_row_offsets = p.shard_row_offsets;
    rt->total_heads = nh;
    rt->head_dim = p.head_dim;
    rt->is_fp8 = p.is_fp8;

    bool uniform = true;
    const std::int64_t sr0 = p.shards[0].rows;
    for (const auto& sh : p.shards) {
      if (sh.rows != sr0 || sh.rows <= 0) {
        uniform = false;
        break;
      }
    }
    if (uniform && sr0 > 0) {
      rt->uniform_shard_rows = static_cast<std::uint64_t>(sr0);
#if defined(__SIZEOF_INT128__)
      rt->shard_rcp = static_cast<std::uint64_t>((static_cast<unsigned __int128>(1) << 64) /
                                                 rt->uniform_shard_rows);
#endif
    }

    bool want_int4 = opt.ple_int4;
    if (!want_int4) {
      if (const char* env = std::getenv("QWUNNER_PLE_INT4")) {
        if (std::atoi(env) != 0) want_int4 = true;
      }
    }
    if (want_int4 && p.is_fp8 && (p.head_dim % 16 == 0)) {
      const auto t0 = std::chrono::steady_clock::now();
      const std::size_t int4_rb = static_cast<std::size_t>(ple_int4_row_bytes(p.head_dim));
      const std::size_t fp8_rb = static_cast<std::size_t>(p.head_dim);
      const std::size_t total_int4_b = static_cast<std::size_t>(total_rows) * int4_rb;
      const std::uint64_t avail = mem_available_bytes();
      const std::uint64_t need = static_cast<std::uint64_t>(total_int4_b) + (2ull << 30);
      if (avail > 0 && total_int4_b >= (64ull << 20) && avail < need) {
        throw std::runtime_error("ple: --ple-int4 needs ~" +
                                 std::to_string((need + (1ull << 29)) >> 30) +
                                 " GiB available RAM (" + std::to_string(avail >> 30) +
                                 " GiB available)");
      }
      rt->resident_int4 = HostRegion(total_int4_b);
      auto* base = reinterpret_cast<std::uint8_t*>(rt->resident_int4.data());
      rt->shard_base.resize(p.shards.size());
      for (std::size_t s = 0; s < p.shards.size(); ++s) {
        rt->shard_base[s] = base + static_cast<std::size_t>(p.shard_row_offsets[s]) * int4_rb;
      }
      const unsigned hw = std::thread::hardware_concurrency();
      const std::size_t n_threads =
          std::min<std::size_t>(p.shards.size(), std::clamp<std::size_t>(hw ? hw : 8u, 4u, 16u));
      std::atomic<std::size_t> next_s{0};
      std::mutex err_mu;
      std::exception_ptr err;
      std::vector<std::thread> ths;
      ths.reserve(n_threads);
      for (std::size_t ti = 0; ti < n_threads; ++ti) {
        ths.emplace_back([&] {
          constexpr std::size_t kChunkRows = 32768;
          std::vector<std::uint8_t> tmp(kChunkRows * fp8_rb);
          try {
            for (;;) {
              const std::size_t s = next_s.fetch_add(1, std::memory_order_relaxed);
              if (s >= p.shards.size()) return;
              const auto& sh = p.shards[s];
              auto* dst = base + static_cast<std::size_t>(p.shard_row_offsets[s]) * int4_rb;
              for (std::int64_t r = 0; r < sh.rows; r += static_cast<std::int64_t>(kChunkRows)) {
                const std::size_t cnt = static_cast<std::size_t>(
                    std::min<std::int64_t>(static_cast<std::int64_t>(kChunkRows), sh.rows - r));
                sh.file->read_range(sh.offset + static_cast<std::uint64_t>(r) * fp8_rb,
                                    cnt * fp8_rb, tmp.data());
                for (std::size_t i = 0; i < cnt; ++i) {
                  ple_quantize_row_fp8_to_int4(tmp.data() + i * fp8_rb, p.head_dim,
                                               dst + (static_cast<std::size_t>(r) + i) * int4_rb);
                }
              }
              if (sh.file->fd() >= 0) {
                (void)::posix_fadvise(sh.file->fd(), static_cast<off_t>(sh.offset),
                                      static_cast<off_t>(static_cast<std::uint64_t>(sh.rows) * fp8_rb),
                                      POSIX_FADV_DONTNEED);
              }
            }
          } catch (...) {
            std::lock_guard lock(err_mu);
            if (!err) err = std::current_exception();
          }
        });
      }
      for (auto& th : ths) th.join();
      if (err) std::rethrow_exception(err);
      p.is_int4 = true;
      rt->is_int4 = true;
      rt->row_bytes = int4_rb;
      const double secs =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      spdlog::info(
          "qwunner: layer {} PLE table packed to resident INT4 ({} shards, {}x{}, {:.2f} GiB RAM "
          "in {:.2f}s)",
          layer_idx, p.shards.size(), total_rows, p.head_dim,
          double(total_int4_b) / double(1ull << 30), secs);
    } else {
      rt->row_bytes = static_cast<std::size_t>(p.head_dim) * (p.is_fp8 ? 1u : 2u);
      rt->shard_base.resize(p.shards.size(), nullptr);
      for (std::size_t s = 0; s < p.shards.size(); ++s) {
        if (const void* m = p.shards[s].file->mapped_data()) {
          rt->shard_base[s] = static_cast<const std::uint8_t*>(m) + p.shards[s].offset;
        }
      }
      const double table_gib =
          static_cast<double>(total_rows) * static_cast<double>(rt->row_bytes) /
          double(1ull << 30);
      spdlog::info(
          "qwunner: layer {} PLE table loaded ({}, {} shards, {}x{}, {:.2f} GiB host mmap, {})",
          layer_idx, p.is_fp8 ? "FP8-E4M3" : "BF16", p.shards.size(), total_rows, p.head_dim,
          table_gib, ple_override != nullptr ? "override" : "checkpoint");
    }
    p.host_runtime = std::move(rt);
  }
  return p;
}

}  // namespace

std::size_t PleLayerWeights::gathered_row_bytes() const noexcept {
  if (host_runtime) return host_runtime->row_bytes;
  return static_cast<std::size_t>(head_dim) * (is_fp8 ? 1u : 2u);
}

void PleLayerWeights::gather_rows_host(const std::uint32_t* row_ids, std::int32_t T,
                                       void* dst) const {
  if (host_runtime) host_runtime->gather_sync(row_ids, T, dst);
}

void PleLayerWeights::gather_rows_async_begin(const std::uint32_t* row_ids, std::int32_t T,
                                              void* dst, std::uint32_t* ready_flag_host,
                                              std::uint32_t seq) const {
  if (host_runtime) {
    host_runtime->gather_async_begin(row_ids, T, dst, ready_flag_host, seq);
  } else if (ready_flag_host != nullptr) {
    __atomic_store_n(ready_flag_host, seq, __ATOMIC_RELEASE);
  }
}

void PleLayerWeights::gather_rows_async_finish() const {
  if (host_runtime) host_runtime->gather_async_finish();
}

void PleLayerWeights::start_background_prewarm(int mode) const {
  if (host_runtime) host_runtime->start_prewarm(mode);
}

void PleLayerWeights::pause_prewarm() const noexcept {
  if (host_runtime) host_runtime->prewarm_pause.fetch_add(1, std::memory_order_relaxed);
}

void PleLayerWeights::resume_prewarm() const noexcept {
  if (host_runtime) host_runtime->prewarm_pause.fetch_sub(1, std::memory_order_relaxed);
}

bool DmtpWeights::is_dmtp_dir(const std::filesystem::path& dir) {
  std::error_code ec;
  if (dir.empty() || !std::filesystem::exists(dir / "config.json", ec)) return false;
  try {
    std::ifstream in(dir / "config.json");
    if (!in) return false;
    nlohmann::json j = nlohmann::json::parse(in);
    if (!j.contains("dflash_config") || !j["dflash_config"].is_object()) return false;
    if (!j["dflash_config"].value("use_hc", false)) return false;
    SafetensorsModel sf(dir);
    return sf.contains("mtp_prefix_conditioner.proj.weight");
  } catch (...) {
    return false;
  }
}

Weights Weights::load(const RuntimeOptions& opt, cudaStream_t stream) {
  const auto load_t0 = std::chrono::steady_clock::now();
  Weights w;
  w.cfg = ModelConfig::load_dir(opt.model_dir);
  w.safetensors = std::make_unique<SafetensorsModel>(opt.model_dir);
  const auto& sf = *w.safetensors;

  std::unique_ptr<SafetensorsFile> quant_pack;
  if (!opt.experts_quant.empty()) {
    quant_pack = std::make_unique<SafetensorsFile>(opt.experts_quant);
    if (quant_pack->contains("vq2.codebook")) {
      auto raw = quant_pack->read("vq2.codebook");
      if (raw.size() == 256 * 4 * sizeof(float)) {
        moe_set_vq2_codebook(reinterpret_cast<const float*>(raw.data()));
      }
    }
    if (quant_pack->contains("oq3.codebook")) {
      auto raw = quant_pack->read("oq3.codebook");
      if (raw.size() == 8 * sizeof(float)) {
        moe_set_oq3_codebook(reinterpret_cast<const float*>(raw.data()));
      }
    }
    spdlog::info("qwunner: loaded VQ2/OQ3 compressed MoE pack {}", opt.experts_quant.string());
  }

  if (!opt.ple_dir.empty()) {
    w.ple_safetensors = std::make_unique<SafetensorsModel>(opt.ple_dir);
    spdlog::info("qwunner: using PLE n-gram override {}", opt.ple_dir.string());
  }

  const std::string pfx =
      sf.contains("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
  spdlog::info("qwunner: loading {} ({} layers: {} GDN + {} QSA, H={}, streams={}, MoE={})",
               w.cfg.architecture.empty() ? w.cfg.model_type : w.cfg.architecture, w.cfg.layers,
               w.cfg.num_gdn_layers(), w.cfg.num_qsa_layers(), w.cfg.hidden, w.cfg.streams,
               w.cfg.has_moe() ? "yes" : "no (dense)");

  LoadScratch scratch;
  std::vector<UploadRequest> bulk_reqs;
  bulk_reqs.reserve(static_cast<std::size_t>(w.cfg.layers) * 16);

  // 1. Embeddings (GPU or mapped hugepage CPU RAM).
  const auto emb_ref = sf.at(pfx + "embed_tokens.weight");
  w.embed_on_cpu = opt.embed_cpu;
  if (opt.embed_cpu) {
    w.embed_host = HostRegion(emb_ref->bytes);
    emb_ref.file->read(*emb_ref.tensor, w.embed_host.data());
    if (w.embed_host.register_with_cuda() && w.embed_host.device_ptr() != nullptr) {
      w.embed_dev_ptr = static_cast<const __nv_bfloat16*>(w.embed_host.device_ptr());
    } else {
      w.embed_on_cpu = false;
      w.embed_gpu = DeviceBuffer(emb_ref->bytes);
      w.embed_gpu.copy_from_host(w.embed_host.data(), emb_ref->bytes);
      w.embed_dev_ptr = static_cast<const __nv_bfloat16*>(w.embed_gpu.p);
    }
  } else {
    w.embed_gpu = DeviceBuffer(emb_ref->bytes);
    bulk_reqs.push_back(upload_request(emb_ref, w.embed_gpu.p));
    w.embed_dev_ptr = static_cast<const __nv_bfloat16*>(w.embed_gpu.p);
  }

  // 2. Final mixer / norm, lm_head, and optional 32K control-token draft shortlist head.
  std::filesystem::path dmtp_path;
  if (!opt.dmtp_dir.empty()) {
    dmtp_path = opt.dmtp_dir;
  } else if (!opt.dflash_dir.empty() && DmtpWeights::is_dmtp_dir(opt.dflash_dir)) {
    dmtp_path = opt.dflash_dir;
  }
  const bool has_dmtp = !dmtp_path.empty();
  const bool has_dflash = !has_dmtp && !opt.dflash_dir.empty();

  w.final_mixer = load_gr_block(sf, pfx + "hyper_connection_mixer", pfx + "norm.weight",
                                w.cfg.has_gr(), /*has_inject=*/false, opt.dense_fp8, scratch, stream);
  const bool need_draft_head =
      ((has_dflash || has_dmtp) && opt.dflash_use_draft_head) ||
      ((opt.mtp || has_dmtp) && w.cfg.mtp_layers > 0);
  auto draft_ids = need_draft_head ? try_load_draft_vocab_ids(opt, w.cfg.vocab)
                                   : std::vector<std::int32_t>{};
  auto build_mapped_draft_head = [&](const __nv_bfloat16* full_bf16, std::int32_t K, bool want_fp8) {
    const std::int32_t dn = static_cast<std::int32_t>(draft_ids.size());
    std::vector<__nv_bfloat16> gathered(static_cast<std::size_t>(dn) * K);
    for (std::int32_t i = 0; i < dn; ++i) {
      std::memcpy(gathered.data() + static_cast<std::size_t>(i) * K,
                  full_bf16 + static_cast<std::size_t>(draft_ids[static_cast<std::size_t>(i)]) * K,
                  static_cast<std::size_t>(K) * sizeof(__nv_bfloat16));
    }
    w.draft_head_owned = upload_bf16_or_fp8(gathered.data(), dn, K, want_fp8, scratch, stream);
    w.draft_head_view = w.draft_head_owned.view;
    w.draft_vocab_ids_host = draft_ids;
    w.draft_vocab_ids_dev = DeviceBuffer(draft_ids.size() * sizeof(std::int32_t));
    w.draft_vocab_ids_dev.copy_from_host(draft_ids.data(), draft_ids.size() * sizeof(std::int32_t));
    spdlog::info("qwunner: loaded {}-token control-inclusive draft shortlist head", dn);
  };

  if (w.cfg.tie_word_embeddings || !sf.contains("lm_head.weight")) {
    w.lm_head.view = {WeightFormat::BF16, w.embed_dev_ptr, nullptr, 1.0f, w.cfg.vocab, w.cfg.hidden};
    if (!draft_ids.empty()) {
      const auto bf = read_as_bf16_host(sf, pfx + "embed_tokens.weight");
      build_mapped_draft_head(bf.data(), w.cfg.hidden, opt.dense_fp8);
    } else {
      w.draft_head_view = w.lm_head.view;
      w.draft_head_view.n = std::min<std::int32_t>(32768, w.cfg.vocab);
    }
  } else if (opt.bitplane_lmhead && opt.dense_fp8 && (w.cfg.hidden % 256 == 0) &&
             (w.cfg.vocab >= 4096) && sf.at("lm_head.weight")->dtype != "U8") {
    const auto bf = read_as_bf16_host(sf, "lm_head.weight");
    const std::int32_t V = w.cfg.vocab;
    const std::int32_t K = w.cfg.hidden;
    w.lm_head_bp_buf = DeviceBuffer(bitplane_lmhead_weight_bytes(V, K));
    w.lm_head_bp = bitplane_lmhead_view(V, K, w.lm_head_bp_buf.p);
    constexpr std::int32_t kChunkRows = 8192;
    scratch.ensure(static_cast<std::size_t>(std::min(V, kChunkRows)) * K * sizeof(__nv_bfloat16));
    for (std::int32_t r0 = 0; r0 < V; r0 += kChunkRows) {
      const std::int32_t nr = std::min<std::int32_t>(kChunkRows, V - r0);
      const std::size_t chunk_b = static_cast<std::size_t>(nr) * K * sizeof(__nv_bfloat16);
      const __nv_bfloat16* src_p = bf.data() + static_cast<std::size_t>(r0) * K;
      if (scratch.pinned) {
        std::memcpy(scratch.pinned, src_p, chunk_b);
        CUDA_CHECK(cudaMemcpyAsync(scratch.dev_bf16.p, scratch.pinned, chunk_b,
                                   cudaMemcpyHostToDevice, stream));
      } else {
        scratch.dev_bf16.copy_from_host(src_p, chunk_b);
      }
      BitPlaneLmHeadView sub = w.lm_head_bp;
      sub.hi4 += static_cast<std::size_t>(r0) * (K >> 1);
      sub.lo4 += static_cast<std::size_t>(r0) * (K >> 1);
      sub.d += static_cast<std::size_t>(r0) * (K >> 5);
      sub.rho_lo += static_cast<std::size_t>(r0) * (K >> 8);
      sub.rho_hi += static_cast<std::size_t>(r0) * (K >> 8);
      sub.n = nr;
      quantize_bf16_to_bitplane_q8(static_cast<const __nv_bfloat16*>(scratch.dev_bf16.p), sub,
                                   stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (need_draft_head) {
      if (!draft_ids.empty()) {
        build_mapped_draft_head(bf.data(), K, /*want_fp8=*/true);
      } else {
        const std::int32_t draft_n = std::min<std::int32_t>(32768, V);
        w.draft_head_owned =
            upload_bf16_or_fp8(bf.data(), draft_n, K, /*want_fp8=*/true, scratch, stream);
        w.draft_head_view = w.draft_head_owned.view;
      }
    }
    spdlog::info(
        "qwunner: quantized lm_head [{}x{}] -> Exact 2-Stage Bit-Plane Q8_0 ({:.1f} MiB{})",
        V, K, double(w.lm_head_bp_buf.bytes) / double(1ull << 20),
        need_draft_head ? ", +64 MiB L2 32K draft head" : "");
  } else {
    w.lm_head = load_linear(sf, "lm_head", opt.dense_fp8, scratch, stream);
    if (!draft_ids.empty() && sf.at("lm_head.weight")->dtype != "U8") {
      const auto bf = read_as_bf16_host(sf, "lm_head.weight");
      build_mapped_draft_head(bf.data(), w.cfg.hidden, opt.dense_fp8);
    } else {
      // Zero-extra-VRAM L2-resident 32K draft head view (first 32,768 rows of lm_head = 64 MiB FP8 -> fits in primary GPU's 72 MiB L2!).
      w.draft_head_view = w.lm_head.view;
      w.draft_head_view.n = std::min<std::int32_t>(32768, w.cfg.vocab);
    }
  }

  // 3. Decoder layers (batch all MoE uploads into one parallel DeviceUploader pass!).
  w.layers.resize(static_cast<std::size_t>(w.cfg.layers));
  for (int l = 0; l < w.cfg.layers; ++l) {
    const std::string lp = pfx + "layers." + std::to_string(l);
    auto& lw = w.layers[static_cast<std::size_t>(l)];
    lw.is_qsa = w.cfg.is_qsa(l);
    lw.is_moe = w.cfg.layer_is_moe[static_cast<std::size_t>(l)];

    lw.attn_gr = load_gr_block(sf, lp + ".attn_hyper_connection", lp + ".input_layernorm.weight",
                               w.cfg.has_gr(), /*has_inject=*/true, opt.dense_fp8, scratch, stream);
    lw.mlp_gr = load_gr_block(sf, lp + ".mlp_hyper_connection",
                              lp + ".post_attention_layernorm.weight", w.cfg.has_gr(),
                              /*has_inject=*/true, opt.dense_fp8, scratch, stream);

    if (lw.is_qsa) {
      load_qsa_block(sf, lp + ".self_attn", w.cfg, opt.dense_fp8, lw.qsa, scratch, stream);
    } else {
      const std::string gp = lp + ".linear_attn";
      lw.gdn.qkvz = load_linear_concat(sf, {gp + ".in_proj_qkv", gp + ".in_proj_z"}, opt.dense_fp8, scratch, stream);
      lw.gdn.ab = load_linear_concat(sf, {gp + ".in_proj_a", gp + ".in_proj_b"}, /*want_fp8=*/false, scratch, stream);
      lw.gdn.out_proj = load_linear(sf, gp + ".out_proj", opt.dense_fp8, scratch, stream);
      lw.gdn.conv_w = load_norm_f32(sf, gp + ".conv1d.weight", /*one_plus_w=*/false);
      lw.gdn.A_log = load_norm_f32(sf, gp + ".A_log", /*one_plus_w=*/false);
      lw.gdn.dt_bias = load_norm_f32(sf, gp + ".dt_bias", /*one_plus_w=*/false);
      lw.gdn.norm_w = load_norm_f32(sf, gp + ".norm.weight", /*one_plus_w=*/false);
    }

    if (lw.is_moe) {
      load_moe_layer(sf, quant_pack.get(), l, lp + ".mlp", w.cfg, opt.dense_fp8,
                     /*want_nvfp4_quant=*/false, scratch, bulk_reqs, lw.moe, stream);
    } else {
      lw.dense_mlp.gate_up =
          load_linear_concat(sf, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, opt.dense_fp8, scratch, stream);
      lw.dense_mlp.down_proj = load_linear(sf, lp + ".mlp.down_proj", opt.dense_fp8, scratch, stream);
    }

    if (w.cfg.is_ple_layer(l) && sf.contains(lp + ".ple.key_proj.weight")) {
      auto ple_w = load_ple_layer(sf, w.ple_safetensors.get(), lp + ".ple", l, w.cfg, opt,
                                  scratch, stream);
      w.cfg.quant.ple_fp8 = ple_w.is_fp8;
      w.ples.push_back(std::move(ple_w));
    }
  }

  // 3b. Optional MFlashKV distilled lookahead index overlay (e.g. saladday1/Qwen4-35B-A3B-MFlashKV
  //     weights/qwen4-index.safetensors, 65 MiB): updates ONLY the 10 QSA `idx_qk_proj` weights
  //     (and optional `attn_hyper_connection.input_mix_weight_up`) with zero extra parameters.
  if (!opt.index_weights_path.empty() && std::filesystem::exists(opt.index_weights_path)) {
    SafetensorsModel idx_sf(opt.index_weights_path);
    int n_idx_overlaid = 0;
    int n_gr_overlaid = 0;
    for (int l = 0; l < w.cfg.layers; ++l) {
      auto& lw = w.layers[static_cast<std::size_t>(l)];
      if (!lw.is_qsa) continue;
      const std::string p_bare = "layers." + std::to_string(l);
      const std::string p_full = pfx + p_bare;
      const std::string qk_bare = p_bare + ".self_attn.indexer.index_qk_proj";
      const std::string qk_full = p_full + ".self_attn.indexer.index_qk_proj";
      if (idx_sf.contains(qk_bare + ".weight")) {
        lw.qsa.idx_qk_proj = load_linear(idx_sf, qk_bare, /*want_fp8=*/false, scratch, stream);
        ++n_idx_overlaid;
      } else if (idx_sf.contains(qk_full + ".weight")) {
        lw.qsa.idx_qk_proj = load_linear(idx_sf, qk_full, /*want_fp8=*/false, scratch, stream);
        ++n_idx_overlaid;
      }
      const std::string up_bare = p_bare + ".attn_hyper_connection.input_mix_weight_up";
      const std::string up_full = p_full + ".attn_hyper_connection.input_mix_weight_up";
      if (idx_sf.contains(up_bare + ".weight")) {
        lw.attn_gr.up = load_linear(idx_sf, up_bare, opt.dense_fp8, scratch, stream);
        ++n_gr_overlaid;
      } else if (idx_sf.contains(up_full + ".weight")) {
        lw.attn_gr.up = load_linear(idx_sf, up_full, opt.dense_fp8, scratch, stream);
        ++n_gr_overlaid;
      }
    }
    scratch.flush_dense(stream);
    spdlog::info("qwunner: overlaid MFlashKV distilled index from {} ({} QSA indexers, {} GR up)",
                 opt.index_weights_path.string(), n_idx_overlaid, n_gr_overlaid);
  }

  // 4. Optional DFlash2 / DMTP block-diffusion drafter & native MTP layer.
  //    Note: DMTP drafts T1 from the native MTP head, so keep MTP loaded whenever `has_dmtp`!
  if (has_dflash) {
    const auto df_t0 = std::chrono::steady_clock::now();
    std::ifstream cfg_in(opt.dflash_dir / "config.json");
    if (!cfg_in) {
      throw std::runtime_error("dflash: cannot open " + (opt.dflash_dir / "config.json").string());
    }
    nlohmann::json dj = nlohmann::json::parse(cfg_in);
    auto& df = w.dflash;
    df.loaded = true;
    df.num_layers = dj.value("num_hidden_layers", 5);
    df.hidden = dj.value("hidden_size", 2048);
    df.inter = dj.value("intermediate_size", 6144);
    df.sliding_window = dj.value("sliding_window", 2048);
    df.block_size = dj.value("block_size", 8);
    df.is_causal = dj.value("is_causal", true);
    df.rms_norm_eps = dj.value("rms_norm_eps", 1e-6f);
    if (dj.contains("dflash_config") && dj["dflash_config"].is_object()) {
      const auto& dc = dj["dflash_config"];
      df.mask_token_id = dc.value("mask_token_id", 248077);
      if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array() &&
          dc["target_layer_ids"].size() == 5) {
        for (int s = 0; s < 5; ++s) df.target_layer_ids[s] = dc["target_layer_ids"][s].get<int>();
      }
    }
    if (df.hidden != w.cfg.hidden || df.hidden != 2048 || df.num_layers != 5) {
      throw std::runtime_error("dflash: drafter dims incompatible with loaded target model");
    }

    SafetensorsModel df_sf(opt.dflash_dir);
    bool use_nvfp4 = opt.dflash_fp4 && opt.dense_fp8 && (df.hidden == 2048) && ((df.inter % 512) == 0);
    if (const char* env = std::getenv("QWUNNER_DFLASH_FP4")) {
      if (std::atoi(env) == 0) use_nvfp4 = false;
    }
    df.use_nvfp4 = use_nvfp4;

    df.fc = load_linear(df_sf, "fc", opt.dense_fp8, scratch, stream);
    df.hidden_norm = load_bf16_raw(df_sf, "hidden_norm.weight");
    df.norm = load_bf16_raw(df_sf, "norm.weight");
    df.selector_hidden = load_linear(df_sf, "candidate_selector.hidden_projection", opt.dense_fp8, scratch, stream);

    // Optional zero-copy host-pinned selector codebooks (frees 242.5 MiB VRAM on 24 GB GPUs!).
    const auto pred_ref = df_sf.at("candidate_selector.predecessor_codebook");
    const auto succ_ref = df_sf.at("candidate_selector.successor_codebook");
    const std::size_t pred_b = static_cast<std::size_t>(pred_ref->numel()) * sizeof(__nv_bfloat16);
    const std::size_t succ_b = static_cast<std::size_t>(succ_ref->numel()) * sizeof(__nv_bfloat16);
    const std::size_t cb_total = ((pred_b + 255ull) & ~255ull) + ((succ_b + 255ull) & ~255ull);
    int cb_host_mode = opt.dflash_host_codebooks;
    if (cb_host_mode < 0) {
      if (const char* env = std::getenv("QWUNNER_DFLASH_CODEBOOK_VRAM")) {
        if (std::strcmp(env, "0") == 0) cb_host_mode = 1;
        else if (std::strcmp(env, "1") == 0) cb_host_mode = 0;
      }
    }
    bool put_cb_on_host = (cb_host_mode == 1);
    if (cb_host_mode < 0 && cb_total >= (64ull << 20)) {
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < cb_total + (3ull << 30)) {
        put_cb_on_host = true;
      }
    }
    if (put_cb_on_host) {
      const std::size_t succ_off = (pred_b + 255ull) & ~255ull;
      df.codebooks_host = HostRegion(cb_total);
      auto* h_base = reinterpret_cast<std::uint8_t*>(df.codebooks_host.data());
      auto pred_h = read_as_bf16_host(df_sf, "candidate_selector.predecessor_codebook");
      auto succ_h = read_as_bf16_host(df_sf, "candidate_selector.successor_codebook");
      std::memcpy(h_base, pred_h.data(), pred_b);
      std::memcpy(h_base + succ_off, succ_h.data(), succ_b);
      if (df.codebooks_host.register_with_cuda()) {
        df.codebooks_on_host = true;
        auto* d_base = static_cast<const std::uint8_t*>(df.codebooks_host.device_ptr());
        df.pred_codebook_ptr = reinterpret_cast<const __nv_bfloat16*>(d_base);
        df.succ_codebook_ptr = reinterpret_cast<const __nv_bfloat16*>(d_base + succ_off);
      } else {
        df.codebooks_host = HostRegion{};
        put_cb_on_host = false;
      }
    }
    if (!put_cb_on_host) {
      df.pred_codebook = load_bf16_raw(df_sf, "candidate_selector.predecessor_codebook");
      df.succ_codebook = load_bf16_raw(df_sf, "candidate_selector.successor_codebook");
      df.pred_codebook_ptr = static_cast<const __nv_bfloat16*>(df.pred_codebook.p);
      df.succ_codebook_ptr = static_cast<const __nv_bfloat16*>(df.succ_codebook.p);
    }

    df.layers.resize(static_cast<std::size_t>(df.num_layers));
    for (int l = 0; l < df.num_layers; ++l) {
      const std::string lp = "layers." + std::to_string(l);
      auto& dl = df.layers[static_cast<std::size_t>(l)];
      dl.input_layernorm = load_bf16_raw(df_sf, lp + ".input_layernorm.weight");
      dl.post_attention_layernorm = load_bf16_raw(df_sf, lp + ".post_attention_layernorm.weight");
      dl.q_norm = load_bf16_raw(df_sf, lp + ".self_attn.q_norm.weight");
      dl.k_norm = load_bf16_raw(df_sf, lp + ".self_attn.k_norm.weight");
      dl.attn_conv_base = load_bf16_raw(df_sf, lp + ".attention_conv.base_kernel");
      dl.attn_conv_proj = load_linear(df_sf, lp + ".attention_conv.kernel_projection", opt.dense_fp8, scratch, stream);
      dl.mlp_conv_base = load_bf16_raw(df_sf, lp + ".mlp_conv.base_kernel");
      dl.mlp_conv_proj = load_linear(df_sf, lp + ".mlp_conv.kernel_projection", opt.dense_fp8, scratch, stream);
      dl.qkv_proj = load_linear_concat(
          df_sf, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
          opt.dense_fp8, scratch, stream);
      // Non-owning kv_proj view over rows [2048..2560) of qkv_proj!
      dl.kv_proj_view = dl.qkv_proj.view;
      dl.kv_proj_view.n = 512;
      if (dl.kv_proj_view.format == WeightFormat::FP8_ROW) {
        dl.kv_proj_view.data =
            static_cast<const std::uint8_t*>(dl.qkv_proj.view.data) + std::size_t(2048) * 2048;
        dl.kv_proj_view.scales = static_cast<const float*>(dl.qkv_proj.view.scales) + 2048;
      } else {
        dl.kv_proj_view.data =
            static_cast<const __nv_bfloat16*>(dl.qkv_proj.view.data) + std::size_t(2048) * 2048;
      }
      if (use_nvfp4) {
        dl.o_nvfp4 = load_dflash_nvfp4_concat(df_sf, {lp + ".self_attn.o_proj"}, false, scratch, stream);
        dl.gate_up_nvfp4 = load_dflash_nvfp4_concat(
            df_sf, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, /*interleave_half=*/true, scratch, stream);
        dl.down_nvfp4 = load_dflash_nvfp4_concat(df_sf, {lp + ".mlp.down_proj"}, false, scratch, stream);
      } else {
        dl.o_proj = load_linear(df_sf, lp + ".self_attn.o_proj", opt.dense_fp8, scratch, stream);
        dl.gate_up_proj = load_linear_concat(
            df_sf, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, opt.dense_fp8, scratch, stream);
        dl.down_proj = load_linear(df_sf, lp + ".mlp.down_proj", opt.dense_fp8, scratch, stream);
      }
    }
    // Flush DFlash2 queued dense weights while `df_sf` is still alive!
    scratch.flush_dense(stream);
    const double df_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - df_t0).count();
    spdlog::info(
        "qwunner: loaded DFlash2 block-diffusion drafter ({} layers, block={}, fp4={}, codebooks={}, "
        "taps=[{},{},{},{},{}]) in {:.2f}s",
        df.num_layers, df.block_size, df.use_nvfp4 ? "nvfp4" : (opt.dense_fp8 ? "fp8" : "bf16"),
        df.codebooks_on_host ? "host-pinned" : "vram", df.target_layer_ids[0] + 1,
        df.target_layer_ids[1] + 1, df.target_layer_ids[2] + 1, df.target_layer_ids[3] + 1,
        df.target_layer_ids[4] + 1, df_s);
  } else if ((opt.mtp || has_dmtp) && w.cfg.mtp_layers > 0 && sf.contains("mtp.fc_hidden.weight")) {
    w.mtp.loaded = true;
    w.mtp.pre_fc_norm_embedding = load_norm_f32(sf, "mtp.pre_fc_norm_embedding.weight", true);
    w.mtp.pre_fc_norm_hidden = load_norm_f32(sf, "mtp.pre_fc_norm_hidden.weight", true);
    w.mtp.fc_embedding = load_linear(sf, "mtp.fc_embedding", opt.dense_fp8, scratch, stream);
    w.mtp.fc_hidden = load_linear(sf, "mtp.fc_hidden", opt.dense_fp8, scratch, stream);
    w.mtp.mixer = load_gr_block(sf, "mtp.hyper_connection_mixer", "mtp.norm.weight",
                                w.cfg.has_gr(), false, opt.dense_fp8, scratch, stream);

    auto& ml = w.mtp.layer;
    ml.is_qsa = true;
    ml.is_moe = w.cfg.has_moe();
    ml.attn_gr = load_gr_block(sf, "mtp.layers.0.attn_hyper_connection",
                               "mtp.layers.0.input_layernorm.weight", w.cfg.has_gr(), true,
                               opt.dense_fp8, scratch, stream);
    ml.mlp_gr = load_gr_block(sf, "mtp.layers.0.mlp_hyper_connection",
                              "mtp.layers.0.post_attention_layernorm.weight", w.cfg.has_gr(), true,
                              opt.dense_fp8, scratch, stream);
    load_qsa_block(sf, "mtp.layers.0.self_attn", w.cfg, opt.dense_fp8, ml.qsa, scratch, stream);
    if (ml.is_moe) {
      load_moe_layer(sf, nullptr, -1, "mtp.layers.0.mlp", w.cfg, opt.dense_fp8, opt.mtp_fp4,
                     scratch, bulk_reqs, ml.moe, stream);
    } else {
      ml.dense_mlp.gate_up = load_linear_concat(
          sf, {"mtp.layers.0.mlp.gate_proj", "mtp.layers.0.mlp.up_proj"}, opt.dense_fp8, scratch, stream);
      ml.dense_mlp.down_proj = load_linear(sf, "mtp.layers.0.mlp.down_proj", opt.dense_fp8, scratch, stream);
    }
    spdlog::info("qwunner: loaded native MTP layer (mtp_fp4={})", opt.mtp_fp4 ? "yes" : "no");
  }

  if (has_dmtp) {
    if (!w.mtp.loaded) {
      throw std::runtime_error("dmtp: DMTP drafting requires the target model's native MTP layer");
    }
    const auto dm_t0 = std::chrono::steady_clock::now();
    std::ifstream cfg_in(dmtp_path / "config.json");
    if (!cfg_in) {
      throw std::runtime_error("dmtp: cannot open " + (dmtp_path / "config.json").string());
    }
    nlohmann::json dj = nlohmann::json::parse(cfg_in);
    auto& dm = w.dmtp;
    dm.loaded = true;
    dm.hidden = dj.value("hidden_size", 2048);
    dm.num_layers = dj.value("num_hidden_layers", 5);
    dm.inter = dj.value("intermediate_size", 512);
    dm.rms_eps = dj.value("rms_norm_eps", 1e-6f);
    dm.sliding_window = dj.value("sliding_window", 2049) - 1;
    if (dm.sliding_window <= 0) dm.sliding_window = 2048;
    dm.block_size = 8;
    dm.mask_token_id = 248280;
    dm.target_layer_ids = {0, 10, 20, 30, 39};
    if (dj.contains("dflash_config") && dj["dflash_config"].is_object()) {
      const auto& dc = dj["dflash_config"];
      dm.block_size = dc.value("block_size", 8);
      dm.mask_token_id = dc.value("mask_token_id", 248280);
      if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array() &&
          !dc["target_layer_ids"].empty()) {
        dm.target_layer_ids.clear();
        for (const auto& v : dc["target_layer_ids"]) {
          dm.target_layer_ids.push_back(v.get<std::int32_t>());
        }
      }
    }
    if (dm.hidden != w.cfg.hidden || dm.num_layers < 1 || dm.num_layers > 5 || dm.block_size != 8) {
      throw std::runtime_error("dmtp: drafter dims incompatible with loaded target model");
    }
    if (!w.cfg.has_gr()) {
      throw std::runtime_error("dmtp: hyper-connection DMTP drafter requires a multi-stream GR model");
    }

    SafetensorsModel dm_sf(dmtp_path);
    dm.fc = load_linear(dm_sf, "fc", opt.dense_fp8, scratch, stream);
    dm.hidden_norm = load_norm_f32(dm_sf, "hidden_norm.weight", /*one_plus_w=*/true);
    dm.hc_mixer = load_gr_block(dm_sf, "hc_mixer", "", /*has_gr=*/true, /*has_inject=*/false,
                                opt.dense_fp8, scratch, stream);

    dm.cond.norm = load_norm_f32(dm_sf, "mtp_prefix_conditioner.norm.weight", /*one_plus_w=*/false);
    dm.cond.down = load_linear(dm_sf, "mtp_prefix_conditioner.down_proj", /*want_fp8=*/false,
                               scratch, stream);
    dm.cond.proj = load_linear(dm_sf, "mtp_prefix_conditioner.proj", /*want_fp8=*/false,
                               scratch, stream);
    dm.selector_hidden = load_linear(dm_sf, "candidate_selector.hidden_projection",
                                     /*want_fp8=*/false, scratch, stream);
    dm.selector_rank = dm.selector_hidden.view.n;

    // Optional zero-copy host-pinned selector codebooks (same auto/env policy as DFlash2).
    const auto pred_ref = dm_sf.at("candidate_selector.predecessor_codebook");
    const auto succ_ref = dm_sf.at("candidate_selector.successor_codebook");
    const std::size_t pred_b = static_cast<std::size_t>(pred_ref->numel()) * sizeof(__nv_bfloat16);
    const std::size_t succ_b = static_cast<std::size_t>(succ_ref->numel()) * sizeof(__nv_bfloat16);
    const std::size_t cb_total = ((pred_b + 255ull) & ~255ull) + ((succ_b + 255ull) & ~255ull);
    int cb_host_mode = opt.dflash_host_codebooks;
    if (cb_host_mode < 0) {
      if (const char* env = std::getenv("QWUNNER_DFLASH_CODEBOOK_VRAM")) {
        if (std::strcmp(env, "0") == 0) cb_host_mode = 1;
        else if (std::strcmp(env, "1") == 0) cb_host_mode = 0;
      }
    }
    bool put_cb_on_host = (cb_host_mode == 1);
    if (cb_host_mode < 0 && cb_total >= (64ull << 20)) {
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < cb_total + (3ull << 30)) {
        put_cb_on_host = true;
      }
    }
    if (put_cb_on_host) {
      const std::size_t succ_off = (pred_b + 255ull) & ~255ull;
      dm.codebooks_host = HostRegion(cb_total);
      auto* h_base = reinterpret_cast<std::uint8_t*>(dm.codebooks_host.data());
      auto pred_h = read_as_bf16_host(dm_sf, "candidate_selector.predecessor_codebook");
      auto succ_h = read_as_bf16_host(dm_sf, "candidate_selector.successor_codebook");
      std::memcpy(h_base, pred_h.data(), pred_b);
      std::memcpy(h_base + succ_off, succ_h.data(), succ_b);
      if (dm.codebooks_host.register_with_cuda()) {
        dm.codebooks_on_host = true;
        auto* d_base = static_cast<const std::uint8_t*>(dm.codebooks_host.device_ptr());
        dm.pred_codebook_ptr = reinterpret_cast<const __nv_bfloat16*>(d_base);
        dm.succ_codebook_ptr = reinterpret_cast<const __nv_bfloat16*>(d_base + succ_off);
      } else {
        dm.codebooks_host = HostRegion{};
        put_cb_on_host = false;
      }
    }
    if (!put_cb_on_host) {
      dm.pred_codebook = load_bf16_raw(dm_sf, "candidate_selector.predecessor_codebook");
      dm.succ_codebook = load_bf16_raw(dm_sf, "candidate_selector.successor_codebook");
      dm.pred_codebook_ptr = static_cast<const __nv_bfloat16*>(dm.pred_codebook.p);
      dm.succ_codebook_ptr = static_cast<const __nv_bfloat16*>(dm.succ_codebook.p);
    }

    dm.layers.resize(static_cast<std::size_t>(dm.num_layers));
    for (int l = 0; l < dm.num_layers; ++l) {
      const std::string lp = "layers." + std::to_string(l);
      auto& dl = dm.layers[static_cast<std::size_t>(l)];
      dl.attn_hc = load_gr_block(dm_sf, lp + ".attn_hc", "", /*has_gr=*/true, /*has_inject=*/true,
                                 opt.dense_fp8, scratch, stream);
      dl.mlp_hc = load_gr_block(dm_sf, lp + ".mlp_hc", "", /*has_gr=*/true, /*has_inject=*/true,
                                opt.dense_fp8, scratch, stream);
      dl.attn_conv.base_kernel = load_bf16_raw(dm_sf, lp + ".attention_conv.base_kernel");
      dl.attn_conv.kernel_projection =
          load_linear(dm_sf, lp + ".attention_conv.kernel_projection", opt.dense_fp8, scratch, stream);
      dl.mlp_conv.base_kernel = load_bf16_raw(dm_sf, lp + ".mlp_conv.base_kernel");
      dl.mlp_conv.kernel_projection =
          load_linear(dm_sf, lp + ".mlp_conv.kernel_projection", opt.dense_fp8, scratch, stream);
      dl.qkvg = load_linear_concat(
          dm_sf,
          {lp + ".self_attn.q_proj", lp + ".self_attn.output_gate_proj",
           lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
          opt.dense_fp8, scratch, stream);
      // Zero-copy view over rows [8192..9216) = K[512] | V[512] of qkvg!
      dl.kv_view = dl.qkvg.view;
      const std::size_t row0 = static_cast<std::size_t>(2 * kernels::kDmtpQDim);
      dl.kv_view.n = 2 * kernels::kDmtpKvDim;
      if (dl.kv_view.format == WeightFormat::FP8_ROW) {
        dl.kv_view.data = static_cast<const std::uint8_t*>(dl.qkvg.view.data) +
                          row0 * static_cast<std::size_t>(dm.hidden);
        dl.kv_view.scales = static_cast<const float*>(dl.qkvg.view.scales) + row0;
      } else {
        dl.kv_view.data = static_cast<const __nv_bfloat16*>(dl.qkvg.view.data) +
                          row0 * static_cast<std::size_t>(dm.hidden);
      }
      dl.q_norm = load_norm_f32(dm_sf, lp + ".self_attn.q_norm.weight", /*one_plus_w=*/true);
      dl.k_norm = load_norm_f32(dm_sf, lp + ".self_attn.k_norm.weight", /*one_plus_w=*/true);
      dl.o_proj = load_linear(dm_sf, lp + ".self_attn.o_proj", opt.dense_fp8, scratch, stream);
      dl.gate_up = load_linear_concat(
          dm_sf, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, opt.dense_fp8, scratch, stream);
      dl.down_proj = load_linear(dm_sf, lp + ".mlp.down_proj", opt.dense_fp8, scratch, stream);
    }
    // Flush DMTP queued dense weights while `dm_sf` is still alive!
    scratch.flush_dense(stream);
    const double dm_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - dm_t0).count();
    spdlog::info(
        "qwunner: loaded native DMTP drafter ({} layers, inter={}, block={}, dense={}, full_kv={}, "
        "codebooks={}) in {:.2f}s",
        dm.num_layers, dm.inter, dm.block_size, opt.dense_fp8 ? "fp8" : "bf16",
        opt.dmtp_fp8 ? "fp8" : "bf16", dm.codebooks_on_host ? "host-pinned" : "vram", dm_s);
  }

  // Flush all queued main-model & MTP dense projections in parallel double-buffered batches!
  scratch.flush_dense(stream);

  // Execute all queued MoE & embedding H2D transfers in offset order with parallel pinned staging!
  if (!bulk_reqs.empty()) {
    std::sort(bulk_reqs.begin(), bulk_reqs.end(), [](const UploadRequest& a, const UploadRequest& b) {
      return a.file != b.file ? a.file < b.file : a.offset < b.offset;
    });
    UploadOptions uopt;
    uopt.chunk_bytes = 16ull << 20;
    uopt.staging_buffers = 8;
    uopt.reader_threads = 8;
    DeviceUploader uploader(uopt);
    const auto ustats = uploader.upload(bulk_reqs, stream);
    spdlog::info("qwunner: uploaded {:.2f} GiB bulk weights in {:.2f}s ({:.1f} GiB/s)",
                 static_cast<double>(ustats.bytes) / (1024.0 * 1024.0 * 1024.0), ustats.seconds,
                 ustats.seconds > 0.0
                     ? (static_cast<double>(ustats.bytes) / (1024.0 * 1024.0 * 1024.0)) / ustats.seconds
                     : 0.0);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (opt.enable_vision) {
    w.vision = VisionEncoder::try_load(*w.safetensors, w.cfg.hidden, stream);
  }
  if (!opt.loop_dir.empty()) {
    LoopLoadOptions lopt;
    lopt.depth_override = opt.loop_depth;
    lopt.cd_omega_override = opt.loop_cd_omega;
    lopt.cd_ref_first_override = opt.loop_cd_ref_first;
    w.loop_adapter = LoopAdapterWeights::load(opt.loop_dir, w.cfg, stream, lopt);
  }
  if (!opt.lora_path.empty() && opt.lora_mode == "merge") {
    LoraControl lc;
    lc.path = opt.lora_path;
    lc.scale = opt.lora_scale;
    lc.mode = LoraMode::Merge;
    lc.storage = (opt.lora_dtype == "fp8") ? LoraStorage::FP8
                 : (opt.lora_dtype == "bf16" ? LoraStorage::BF16 : LoraStorage::Auto);
    w.merged_lora_info = apply_lora_merge(w, lc, stream);
  }
  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
  spdlog::info("qwunner: model weights ready in {:.2f}s", total_s);
  // Start idle-only PLE prewarm ONLY after all GPU weights have finished loading from disk!
  for (const auto& p : w.ples) {
    p.start_background_prewarm(opt.ple_prewarm);
  }
  return w;
}

}  // namespace qwunner::model
