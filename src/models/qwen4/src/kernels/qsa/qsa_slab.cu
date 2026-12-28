#include "kernels/qsa/qsa_slab.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwunner::kernels {
namespace {

inline constexpr std::int32_t kMaxBatchTiles = 4096;
inline constexpr std::int32_t kHashCap = 8192;  // power of 2, > 2 * kMaxBatchTiles (32 KiB SMEM!)

struct TableUpdate {
  std::int32_t logical_tile;
  std::int32_t phys_slot;
};

__device__ __forceinline__ std::size_t tile_bms_bytes(int head_dim) {
  return static_cast<std::size_t>(head_dim / 2 + head_dim / 8);
}

// 1 CTA (256 threads) per tile: packs or unpacks one 16-token K4V4 BMS tile between
// the GPU slab (`cache`) and contiguous `stage_buf [M, tile_bytes]`.
template <bool PackToStage>
__global__ void qsa_slab_transfer_tiles_kernel(QsaKvCache cache,
                                               const std::int32_t* __restrict__ phys_slots,
                                               std::uint8_t* __restrict__ stage_buf, int M,
                                               std::size_t tile_bytes) {
  const int bi = static_cast<int>(blockIdx.x);
  if (bi >= M) return;
  const int phys = phys_slots[bi];
  if (phys < 0) return;

  const int H = cache.kv_heads;
  const int D = cache.head_dim;
  const std::size_t n_code = static_cast<std::size_t>(kQsaBmsTile) * H * (D / 2);
  const std::size_t n_sc = static_cast<std::size_t>(kQsaBmsTile) * H * 2;
  const std::size_t n_bms = static_cast<std::size_t>(H) * tile_bms_bytes(D);

  const std::size_t tok_slot0 = static_cast<std::size_t>(phys) * kQsaBmsTile * H;
  const std::size_t tile_slot0 = static_cast<std::size_t>(phys) * H;

  auto* stg = stage_buf + static_cast<std::size_t>(bi) * tile_bytes;

  auto copy_region = [&](void* slab_base, std::size_t slab_off, std::size_t stg_off,
                         std::size_t n_bytes) {
    auto* sp = static_cast<std::uint8_t*>(slab_base) + slab_off;
    auto* tp = stg + stg_off;
    // All 6 regions are multiples of 8 bytes and 8B-aligned (slab allocations are 256B-aligned).
    const std::size_t n_u64 = n_bytes >> 3;
    auto* sp64 = reinterpret_cast<std::uint64_t*>(sp);
    auto* tp64 = reinterpret_cast<std::uint64_t*>(tp);
    for (std::size_t i = threadIdx.x; i < n_u64; i += blockDim.x) {
      if constexpr (PackToStage) tp64[i] = sp64[i];
      else sp64[i] = tp64[i];
    }
  };

  std::size_t off = 0;
  copy_region(cache.k, tok_slot0 * (D / 2), off, n_code);
  off += n_code;
  copy_region(cache.k_scale, tok_slot0 * 2, off, n_sc);
  off += n_sc;
  copy_region(cache.v, tok_slot0 * (D / 2), off, n_code);
  off += n_code;
  copy_region(cache.v_scale, tok_slot0 * 2, off, n_sc);
  off += n_sc;
  copy_region(cache.bms_k, tile_slot0 * tile_bms_bytes(D), off, n_bms);
  off += n_bms;
  copy_region(cache.bms_v, tile_slot0 * tile_bms_bytes(D), off, n_bms);
}

__global__ void qsa_slab_apply_updates_kernel(std::int32_t* __restrict__ tile_to_slot,
                                              const TableUpdate* __restrict__ updates, int n_upd) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_upd) return;
  const TableUpdate u = updates[i];
  if (u.logical_tile >= 0) {
    tile_to_slot[u.logical_tile] = u.phys_slot;
  }
}

// Single-CTA (< 3 us) GPU miss detector + CLOCK hit marker:
// Inspects every 16-token tile referenced by `selected[0..T-1]` (or dense `[64..tail_start)`),
// deduplicates via an 8192-entry SMEM hash table, stamps `slot_touched[phys] = step_epoch` for
// resident hits, and emits unique missing logical tiles into mapped pinned `miss_tiles`.
__global__ void __launch_bounds__(256)
    qsa_slab_find_misses_kernel(const std::int32_t* __restrict__ tile_to_slot,
                                int num_logical_tiles, const std::int32_t* __restrict__ selected,
                                const std::int32_t* __restrict__ counts,
                                const std::int32_t* __restrict__ positions, int T, int top_blocks,
                                int block_sz, std::uint32_t step_epoch,
                                std::uint32_t* __restrict__ slot_touched,
                                std::int32_t* __restrict__ miss_tiles,
                                std::uint32_t* __restrict__ miss_cnt,
                                std::uint32_t* __restrict__ hit_cnt, int max_batch,
                                int sealed_end_pos) {
  __shared__ std::int32_t s_ht[kHashCap];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < kHashCap; i += 256) s_ht[i] = -1;
  if (tid == 0) {
    *miss_cnt = 0u;
    *hit_cnt = 0u;
  }
  __syncthreads();

  const int p_end = (sealed_end_pos >= 0) ? max(sealed_end_pos, positions[T - 1]) : positions[T - 1];
  const int tail_tile = (p_end + 1) >> 4;
  constexpr int kSinkTiles = kQsaSinkToks / kQsaBmsTile;  // 4
  if (tail_tile <= kSinkTiles) {
    if (tid == 0) __threadfence_system();
    return;
  }

  auto visit_tile = [&](int logical_tile) {
    if (logical_tile < kSinkTiles || logical_tile >= tail_tile || logical_tile >= num_logical_tiles) {
      return;
    }
    // Insert into SMEM open-addressed hash table so each logical tile is processed ONCE.
    unsigned int h = (static_cast<unsigned int>(logical_tile) * 2654435761u) & (kHashCap - 1);
    bool claimed = false;
    for (int probe = 0; probe < kHashCap; ++probe) {
      const std::int32_t cur = s_ht[h];
      if (cur == logical_tile) return;  // already visited!
      if (cur == -1) {
        const std::int32_t prev = atomicCAS(&s_ht[h], -1, logical_tile);
        if (prev == logical_tile) return;
        if (prev == -1) {
          claimed = true;
          break;
        }
      }
      h = (h + 1u) & (kHashCap - 1);
    }
    if (!claimed) return;

    const std::int32_t phys = tile_to_slot[logical_tile];
    if (phys >= 0) {
      slot_touched[phys] = step_epoch;
      atomicAdd(hit_cnt, 1u);
    } else {
      const unsigned int slot = atomicAdd(miss_cnt, 1u);
      if (static_cast<int>(slot) < max_batch) {
        miss_tiles[slot] = logical_tile;
      }
    }
  };

  for (int t = 0; t < T; ++t) {
    const int pos = positions[t];
    const int nb = (block_sz > 0) ? ((pos + 1) / block_sz) : 0;
    const bool use_sparse =
        (selected != nullptr && counts != nullptr && top_blocks > 0 && nb > top_blocks);
    if (!use_sparse) {
      const int n_tiles_t = (pos + 1) >> 4;
      for (int tl = kSinkTiles + tid; tl < n_tiles_t; tl += 256) {
        visit_tile(tl);
      }
    } else {
      const int n_sel = counts[t];
      const std::int32_t* sel = selected + static_cast<std::int64_t>(t) * top_blocks;
      for (int i = tid; i < n_sel; i += 256) {
        const int b = sel[i];
        const int tl = (b * block_sz) >> 4;
        visit_tile(tl);
      }
    }
  }
  __syncthreads();
  if (tid == 0) __threadfence_system();
}

}  // namespace

struct QsaTieredSlab::Impl {
  std::int32_t num_layers = 0;
  std::int32_t kv_heads = 0;
  std::int32_t head_dim = 0;
  std::int32_t logical_max_ctx = 0;
  std::int32_t slab_tokens = 0;
  std::int32_t num_logical_tiles = 0;
  std::int32_t num_slab_slots = 0;
  std::size_t tile_bytes = 0;
  std::size_t gpu_bytes = 0;
  std::size_t cold_bytes = 0;

  // Cold KV store: either MAP_ANONYMOUS demand-paged Host RAM or sparse file mmap.
  int cold_fd = -1;
  std::uint8_t* cold_base = nullptr;
  std::size_t cold_layer_stride = 0;

  struct LayerState {
    void* kv_slab_dev = nullptr;
    QsaKvCache kv;
    std::int32_t* tile_to_slot_dev = nullptr;
    std::vector<std::int32_t> tile_to_slot_host;
    std::vector<std::int32_t> slot_to_tile;
    std::vector<std::uint8_t> slot_ref;
    std::vector<std::uint32_t> slot_last_seen_epoch;
    std::uint32_t* slot_touched_host = nullptr;  // mapped pinned [num_slab_slots]
    std::uint32_t* slot_touched_dev = nullptr;
    std::int32_t clock_hand = 0;
    std::uint32_t epoch = 0;
  };
  std::vector<LayerState> layers;

  // Shared staging & metadata exchange buffers (zero per-step allocations!).
  std::uint8_t* h_stage = nullptr;
  std::uint8_t* d_stage = nullptr;
  std::int32_t* h_phys_slots = nullptr;
  std::int32_t* d_phys_slots = nullptr;
  TableUpdate* h_updates = nullptr;
  TableUpdate* d_updates = nullptr;
  std::int32_t* h_miss_tiles = nullptr;
  std::int32_t* d_miss_tiles = nullptr;
  std::uint32_t* h_miss_cnt = nullptr;
  std::uint32_t* d_miss_cnt = nullptr;
  std::uint32_t* h_hit_cnt = nullptr;
  std::uint32_t* d_hit_cnt = nullptr;

  QsaSlabStats stats;

  std::uint8_t* cold_tile_ptr(std::int32_t layer, std::int32_t logical_tile) noexcept {
    return cold_base + static_cast<std::size_t>(layer) * cold_layer_stride +
           static_cast<std::size_t>(logical_tile) * tile_bytes;
  }

  // Allocates a physical slab slot in layer `l` via CLOCK LRU, never evicting any slot touched in
  // `protected_epoch` (0 => no protection). Appends page-table updates to `updates`.
  std::int32_t clock_alloc(std::int32_t l, std::int32_t new_tile, std::uint32_t protected_epoch,
                           std::vector<TableUpdate>& updates) {
    auto& ls = layers[static_cast<std::size_t>(l)];
    const std::int32_t N = num_slab_slots;
    // Sweep CLOCK up to 3*N steps (first pass clears ref=1 -> 0, second pass evicts ref=0).
    for (int iter = 0; iter < 3 * N; ++iter) {
      const std::int32_t s = ls.clock_hand;
      ls.clock_hand = (s + 1 < N) ? (s + 1) : 0;

      // Refresh host ref bit from GPU hit tracker if touched on ANY step since last CLOCK visit!
      // (Fixes CLOCK degeneration to FIFO when hot hits took the misses == 0 fast path.)
      const std::uint32_t touched = ls.slot_touched_host[s];
      if (touched != ls.slot_last_seen_epoch[static_cast<std::size_t>(s)]) {
        ls.slot_last_seen_epoch[static_cast<std::size_t>(s)] = touched;
        ls.slot_ref[static_cast<std::size_t>(s)] = 1;
        if (protected_epoch != 0u && touched == protected_epoch) {
          continue;  // pinned for the current attention step!
        }
      } else if (protected_epoch != 0u && touched == protected_epoch) {
        ls.slot_ref[static_cast<std::size_t>(s)] = 1;
        continue;
      }
      const std::int32_t old_tile = ls.slot_to_tile[static_cast<std::size_t>(s)];
      if (old_tile < 0) {
        // Free slot!
        ls.slot_to_tile[static_cast<std::size_t>(s)] = new_tile;
        ls.slot_ref[static_cast<std::size_t>(s)] = 1;
        ls.tile_to_slot_host[static_cast<std::size_t>(new_tile)] = s;
        ls.slot_touched_host[s] = protected_epoch;
        ls.slot_last_seen_epoch[static_cast<std::size_t>(s)] = protected_epoch;
        updates.push_back({new_tile, s});
        return s;
      }
      if (ls.slot_ref[static_cast<std::size_t>(s)] != 0) {
        ls.slot_ref[static_cast<std::size_t>(s)] = 0;
        continue;
      }
      // Evict `old_tile` (zero D2H because sealed tiles are written through on creation!).
      ls.tile_to_slot_host[static_cast<std::size_t>(old_tile)] = -1;
      ls.slot_to_tile[static_cast<std::size_t>(s)] = new_tile;
      ls.slot_ref[static_cast<std::size_t>(s)] = 1;
      ls.tile_to_slot_host[static_cast<std::size_t>(new_tile)] = s;
      ls.slot_touched_host[s] = protected_epoch;
      ls.slot_last_seen_epoch[static_cast<std::size_t>(s)] = protected_epoch;
      updates.push_back({old_tile, -1});
      updates.push_back({new_tile, s});
      ++stats.evictions;
      return s;
    }
    throw std::runtime_error(
        "QsaTieredSlab: slab exhausted (all slots pinned in single step — increase --kv-slab)");
  }

  void push_updates(std::int32_t l, const std::vector<TableUpdate>& updates, cudaStream_t stream) {
    if (updates.empty()) return;
    auto& ls = layers[static_cast<std::size_t>(l)];
    std::size_t off = 0;
    while (off < updates.size()) {
      const std::size_t n = std::min<std::size_t>(updates.size() - off, 2u * kMaxBatchTiles);
      std::memcpy(h_updates, updates.data() + off, n * sizeof(TableUpdate));
      CUDA_CHECK(cudaMemcpyAsync(d_updates, h_updates, n * sizeof(TableUpdate),
                                 cudaMemcpyHostToDevice, stream));
      const int blocks = static_cast<int>((n + 255) / 256);
      qsa_slab_apply_updates_kernel<<<blocks, 256, 0, stream>>>(ls.tile_to_slot_dev, d_updates,
                                                                static_cast<int>(n));
      off += n;
    }
    CUDA_CHECK(cudaGetLastError());
  }
};

QsaTieredSlab::QsaTieredSlab(std::int32_t num_layers, std::int32_t kv_heads, std::int32_t head_dim,
                             std::int32_t logical_max_ctx, std::int32_t slab_tokens,
                             const std::filesystem::path& cold_dir, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
  auto& m = *impl_;
  m.num_layers = num_layers;
  m.kv_heads = kv_heads;
  m.head_dim = head_dim;
  m.logical_max_ctx = ((logical_max_ctx + kQsaBmsTile - 1) / kQsaBmsTile) * kQsaBmsTile;
  m.slab_tokens = std::max<std::int32_t>(
      256, ((std::min(slab_tokens, m.logical_max_ctx) + kQsaBmsTile - 1) / kQsaBmsTile) *
               kQsaBmsTile);
  m.num_logical_tiles = m.logical_max_ctx / kQsaBmsTile;
  m.num_slab_slots = m.slab_tokens / kQsaBmsTile;
  m.tile_bytes = qsa_k4v4_tile_bytes(kv_heads, head_dim);
  m.cold_layer_stride = static_cast<std::size_t>(m.num_logical_tiles) * m.tile_bytes;
  m.cold_bytes = static_cast<std::size_t>(num_layers) * m.cold_layer_stride;

  // Allocate Cold KV Store: sparse file mmap if `cold_dir` given, else lazy MAP_ANONYMOUS RAM.
  if (!cold_dir.empty()) {
    std::filesystem::create_directories(cold_dir);
    const std::filesystem::path fpath =
        cold_dir / ("qwunner_cold_kv_" + std::to_string(static_cast<long>(getpid())) + ".bin");
    m.cold_fd = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (m.cold_fd < 0) {
      throw std::runtime_error("QsaTieredSlab: failed to create cold mmap file " + fpath.string());
    }
    // Unlink immediately so even an abrupt crash leaves zero stale multi-GB files on disk!
    ::unlink(fpath.c_str());
    if (::ftruncate(m.cold_fd, static_cast<off_t>(m.cold_bytes)) != 0) {
      ::close(m.cold_fd);
      m.cold_fd = -1;
      throw std::runtime_error("QsaTieredSlab: ftruncate failed for " +
                               std::to_string(m.cold_bytes) + " bytes");
    }
    void* ptr = ::mmap(nullptr, m.cold_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, m.cold_fd, 0);
    if (ptr == MAP_FAILED) {
      ::close(m.cold_fd);
      m.cold_fd = -1;
      throw std::runtime_error("QsaTieredSlab: mmap(file) failed");
    }
    m.cold_base = static_cast<std::uint8_t*>(ptr);
    ::madvise(m.cold_base, m.cold_bytes, MADV_RANDOM);
  } else {
    void* ptr = ::mmap(nullptr, m.cold_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (ptr == MAP_FAILED) {
      throw std::runtime_error("QsaTieredSlab: mmap(MAP_ANONYMOUS) failed for " +
                               std::to_string(m.cold_bytes) + " bytes");
    }
    m.cold_base = static_cast<std::uint8_t*>(ptr);
    ::madvise(m.cold_base, m.cold_bytes, MADV_HUGEPAGE);
  }

  // Allocate GPU Hot Slab + page tables per layer.
  const std::size_t kv_slab_bytes =
      qsa_kv_layer_bytes(model::KvFormat::K4V4, kv_heads, head_dim, m.slab_tokens, false);
  const std::size_t pt_bytes = static_cast<std::size_t>(m.num_logical_tiles) * sizeof(std::int32_t);
  m.layers.resize(static_cast<std::size_t>(num_layers));
  for (int l = 0; l < num_layers; ++l) {
    auto& ls = m.layers[static_cast<std::size_t>(l)];
    CUDA_CHECK(cudaMalloc(&ls.kv_slab_dev, kv_slab_bytes));
    CUDA_CHECK(cudaMalloc(&ls.tile_to_slot_dev, pt_bytes));
    m.gpu_bytes += kv_slab_bytes + pt_bytes;

    ls.kv = qsa_kv_cache_view(model::KvFormat::K4V4, kv_heads, head_dim, m.slab_tokens,
                              ls.kv_slab_dev, false);
    ls.kv.tile_to_slot = ls.tile_to_slot_dev;
    ls.kv.logical_capacity_tokens = m.logical_max_ctx;

    ls.tile_to_slot_host.assign(static_cast<std::size_t>(m.num_logical_tiles), -1);
    ls.slot_to_tile.assign(static_cast<std::size_t>(m.num_slab_slots), -1);
    ls.slot_ref.assign(static_cast<std::size_t>(m.num_slab_slots), 0);
    ls.slot_last_seen_epoch.assign(static_cast<std::size_t>(m.num_slab_slots), 0);

    const std::size_t touch_bytes =
        static_cast<std::size_t>(m.num_slab_slots) * sizeof(std::uint32_t);
    CUDA_CHECK(cudaHostAlloc(&ls.slot_touched_host, touch_bytes,
                             cudaHostAllocPortable | cudaHostAllocMapped));
    std::memset(ls.slot_touched_host, 0, touch_bytes);
    CUDA_CHECK(cudaHostGetDevicePointer(&ls.slot_touched_dev, ls.slot_touched_host, 0));
  }

  // Allocate shared staging buffers.
  const std::size_t stage_bytes = static_cast<std::size_t>(kMaxBatchTiles) * m.tile_bytes;
  CUDA_CHECK(cudaHostAlloc(&m.h_stage, stage_bytes, cudaHostAllocPortable));
  CUDA_CHECK(cudaMalloc(&m.d_stage, stage_bytes));
  CUDA_CHECK(cudaHostAlloc(&m.h_phys_slots, kMaxBatchTiles * sizeof(std::int32_t),
                           cudaHostAllocPortable));
  CUDA_CHECK(cudaMalloc(&m.d_phys_slots, kMaxBatchTiles * sizeof(std::int32_t)));
  CUDA_CHECK(cudaHostAlloc(&m.h_updates, 2u * kMaxBatchTiles * sizeof(TableUpdate),
                           cudaHostAllocPortable));
  CUDA_CHECK(cudaMalloc(&m.d_updates, 2u * kMaxBatchTiles * sizeof(TableUpdate)));
  CUDA_CHECK(cudaHostAlloc(&m.h_miss_tiles, kMaxBatchTiles * sizeof(std::int32_t),
                           cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(&m.d_miss_tiles, m.h_miss_tiles, 0));
  CUDA_CHECK(cudaHostAlloc(&m.h_miss_cnt, sizeof(std::uint32_t),
                           cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(&m.d_miss_cnt, m.h_miss_cnt, 0));
  CUDA_CHECK(cudaHostAlloc(&m.h_hit_cnt, sizeof(std::uint32_t),
                           cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(&m.d_hit_cnt, m.h_hit_cnt, 0));
  m.gpu_bytes += stage_bytes + kMaxBatchTiles * sizeof(std::int32_t) +
                 2u * kMaxBatchTiles * sizeof(TableUpdate);

  reset(stream);
  spdlog::info(
      "qwunner: Tiered QSA K4V4 Slab active ({} layers, logical_ctx={}, gpu_slab={} tokens "
      "({:.2f} GiB VRAM), cold_store={:.2f} GiB {})",
      num_layers, m.logical_max_ctx, m.slab_tokens, double(m.gpu_bytes) / double(1ull << 30),
      double(m.cold_bytes) / double(1ull << 30), cold_dir.empty() ? "lazy-RAM" : "sparse-mmap");
}

QsaTieredSlab::~QsaTieredSlab() {
  if (!impl_) return;
  auto& m = *impl_;
  for (auto& ls : m.layers) {
    if (ls.kv_slab_dev) cudaFree(ls.kv_slab_dev);
    if (ls.tile_to_slot_dev) cudaFree(ls.tile_to_slot_dev);
    if (ls.slot_touched_host) cudaFreeHost(ls.slot_touched_host);
  }
  if (m.h_stage) cudaFreeHost(m.h_stage);
  if (m.d_stage) cudaFree(m.d_stage);
  if (m.h_phys_slots) cudaFreeHost(m.h_phys_slots);
  if (m.d_phys_slots) cudaFree(m.d_phys_slots);
  if (m.h_updates) cudaFreeHost(m.h_updates);
  if (m.d_updates) cudaFree(m.d_updates);
  if (m.h_miss_tiles) cudaFreeHost(m.h_miss_tiles);
  if (m.h_miss_cnt) cudaFreeHost(m.h_miss_cnt);
  if (m.h_hit_cnt) cudaFreeHost(m.h_hit_cnt);
  if (m.cold_base) ::munmap(m.cold_base, m.cold_bytes);
  if (m.cold_fd >= 0) ::close(m.cold_fd);
}

QsaKvCache QsaTieredSlab::layer_cache_view(std::int32_t layer) const noexcept {
  return impl_->layers[static_cast<std::size_t>(layer)].kv;
}

std::int32_t QsaTieredSlab::num_layers() const noexcept { return impl_->num_layers; }
std::int32_t QsaTieredSlab::slab_tokens() const noexcept { return impl_->slab_tokens; }
std::int32_t QsaTieredSlab::logical_max_ctx() const noexcept { return impl_->logical_max_ctx; }
std::size_t QsaTieredSlab::gpu_vram_bytes() const noexcept { return impl_->gpu_bytes; }
std::size_t QsaTieredSlab::cold_backing_bytes() const noexcept { return impl_->cold_bytes; }
QsaSlabStats QsaTieredSlab::stats() const noexcept { return impl_->stats; }

void QsaTieredSlab::reset(cudaStream_t stream) {
  auto& m = *impl_;
  const std::size_t pt_bytes = static_cast<std::size_t>(m.num_logical_tiles) * sizeof(std::int32_t);
  for (auto& ls : m.layers) {
    CUDA_CHECK(cudaMemsetAsync(ls.tile_to_slot_dev, 0xFF, pt_bytes, stream));  // -1
    std::fill(ls.tile_to_slot_host.begin(), ls.tile_to_slot_host.end(), -1);
    std::fill(ls.slot_to_tile.begin(), ls.slot_to_tile.end(), -1);
    std::fill(ls.slot_ref.begin(), ls.slot_ref.end(), 0);
    std::fill(ls.slot_last_seen_epoch.begin(), ls.slot_last_seen_epoch.end(), 0);
    std::memset(ls.slot_touched_host, 0,
                static_cast<std::size_t>(m.num_slab_slots) * sizeof(std::uint32_t));
    ls.clock_hand = 0;
    ls.epoch = 0;
  }
  m.stats = {};
}

bool QsaTieredSlab::prepare_seal_slots(std::int32_t layer, std::int32_t pos0, std::int32_t T,
                                       cudaStream_t stream) {
  auto& m = *impl_;
  const std::int32_t first_tile = std::max<std::int32_t>(kQsaSinkToks / kQsaBmsTile, pos0 >> 4);
  const std::int32_t last_tile = std::min<std::int32_t>(m.num_logical_tiles - 1, ((pos0 + T) >> 4) - 1);
  if (first_tile > last_tile) return false;

  auto& ls = m.layers[static_cast<std::size_t>(layer)];
  std::vector<TableUpdate> updates;
  updates.reserve(static_cast<std::size_t>(last_tile - first_tile + 1) * 2u);
  const std::uint32_t seal_epoch = ++ls.epoch;
  if (seal_epoch == 0u) ls.epoch = 1u;
  for (std::int32_t tl = first_tile; tl <= last_tile; ++tl) {
    const std::int32_t cur = ls.tile_to_slot_host[static_cast<std::size_t>(tl)];
    if (cur >= 0) {
      ls.slot_ref[static_cast<std::size_t>(cur)] = 1;
      ls.slot_touched_host[cur] = ls.epoch;
    } else {
      m.clock_alloc(layer, tl, ls.epoch, updates);
    }
  }
  m.push_updates(layer, updates, stream);
  return true;
}

void QsaTieredSlab::write_through_sealed(std::int32_t layer, std::int32_t pos0, std::int32_t T,
                                         cudaStream_t stream) {
  auto& m = *impl_;
  const std::int32_t first_tile = std::max<std::int32_t>(kQsaSinkToks / kQsaBmsTile, pos0 >> 4);
  const std::int32_t last_tile = std::min<std::int32_t>(m.num_logical_tiles - 1, ((pos0 + T) >> 4) - 1);
  if (first_tile > last_tile) return;

  const auto t0 = std::chrono::steady_clock::now();
  auto& ls = m.layers[static_cast<std::size_t>(layer)];
  const std::int32_t total = last_tile - first_tile + 1;
  std::int32_t done = 0;
  while (done < total) {
    const std::int32_t n = std::min<std::int32_t>(total - done, kMaxBatchTiles);
    for (int i = 0; i < n; ++i) {
      m.h_phys_slots[i] = ls.tile_to_slot_host[static_cast<std::size_t>(first_tile + done + i)];
    }
    CUDA_CHECK(cudaMemcpyAsync(m.d_phys_slots, m.h_phys_slots,
                               static_cast<std::size_t>(n) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    qsa_slab_transfer_tiles_kernel<true><<<n, 256, 0, stream>>>(ls.kv, m.d_phys_slots, m.d_stage, n,
                                                                m.tile_bytes);
    const std::size_t bytes = static_cast<std::size_t>(n) * m.tile_bytes;
    CUDA_CHECK(cudaMemcpyAsync(m.h_stage, m.d_stage, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Copy packed tiles into Cold Store (contiguous logical range -> ONE single memcpy!).
    std::memcpy(m.cold_tile_ptr(layer, first_tile + done), m.h_stage, bytes);
    m.stats.tiles_written_through += static_cast<std::uint64_t>(n);
    done += n;
  }
  const auto t1 = std::chrono::steady_clock::now();
  m.stats.write_through_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void QsaTieredSlab::ensure_selected_resident(std::int32_t layer, const std::int32_t* selected_dev,
                                             const std::int32_t* counts_dev,
                                             const std::int32_t* positions_dev, std::int32_t T,
                                             std::int32_t top_blocks, std::int32_t block_sz,
                                             cudaStream_t stream, std::int32_t sealed_end_pos) {
  auto& m = *impl_;
  auto& ls = m.layers[static_cast<std::size_t>(layer)];
  if (++ls.epoch == 0u) {
    // Wraparound guard (once per 4B steps).
    std::memset(ls.slot_touched_host, 0,
                static_cast<std::size_t>(m.num_slab_slots) * sizeof(std::uint32_t));
    std::fill(ls.slot_last_seen_epoch.begin(), ls.slot_last_seen_epoch.end(), 0);
    ls.epoch = 1u;
  }
  const std::uint32_t cur_epoch = ls.epoch;

  qsa_slab_find_misses_kernel<<<1, 256, 0, stream>>>(
      ls.tile_to_slot_dev, m.num_logical_tiles, selected_dev, counts_dev, positions_dev, T,
      top_blocks, block_sz, cur_epoch, ls.slot_touched_dev, m.d_miss_tiles, m.d_miss_cnt,
      m.d_hit_cnt, kMaxBatchTiles, sealed_end_pos);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::uint32_t misses = *m.h_miss_cnt;
  const std::uint32_t hits = *m.h_hit_cnt;
  m.stats.tile_hits += hits;
  m.stats.tile_misses += misses;
  m.stats.tile_lookups += static_cast<std::uint64_t>(hits) + misses;

  if (misses == 0u) return;  // HOT SLAB HIT fast path!

  const auto t0 = std::chrono::steady_clock::now();
  const int M = std::min<int>(static_cast<int>(misses), kMaxBatchTiles);

  // Allocate physical slots via CLOCK LRU (protecting all slots touched in `cur_epoch`!).
  std::vector<TableUpdate> updates;
  updates.reserve(static_cast<std::size_t>(M) * 2u);
  for (int i = 0; i < M; ++i) {
    const std::int32_t logical_tl = m.h_miss_tiles[i];
    const std::int32_t phys = m.clock_alloc(layer, logical_tl, cur_epoch, updates);
    m.h_phys_slots[i] = phys;
  }

  // Gather missing tiles from Cold Store into pinned `h_stage` (parallel QD=8 for large cold bursts!).
  const std::size_t tb = m.tile_bytes;
  if (M >= 64) {
    constexpr int kThreads = 8;
    std::thread workers[kThreads];
    for (int wi = 0; wi < kThreads; ++wi) {
      const int i0 = (M * wi) / kThreads;
      const int i1 = (M * (wi + 1)) / kThreads;
      workers[wi] = std::thread([&, i0, i1]() {
        for (int i = i0; i < i1; ++i) {
          std::memcpy(m.h_stage + static_cast<std::size_t>(i) * tb,
                      m.cold_tile_ptr(layer, m.h_miss_tiles[i]), tb);
        }
      });
    }
    for (auto& th : workers) th.join();
  } else {
    for (int i = 0; i < M; ++i) {
      std::memcpy(m.h_stage + static_cast<std::size_t>(i) * tb,
                  m.cold_tile_ptr(layer, m.h_miss_tiles[i]), tb);
    }
  }

  // ONE batched H2D DMA + ONE scatter kernel + ONE page-table update kernel!
  CUDA_CHECK(cudaMemcpyAsync(m.d_stage, m.h_stage, static_cast<std::size_t>(M) * tb,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(m.d_phys_slots, m.h_phys_slots,
                             static_cast<std::size_t>(M) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  qsa_slab_transfer_tiles_kernel<false><<<M, 256, 0, stream>>>(ls.kv, m.d_phys_slots, m.d_stage, M,
                                                               tb);
  m.push_updates(layer, updates, stream);
  const auto t1 = std::chrono::steady_clock::now();
  m.stats.cold_fetch_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void QsaTieredSlab::copy_logical_kv_slice(std::int32_t layer, std::int32_t tok_start,
                                          std::int32_t tok_count, void* host_buf, bool to_host,
                                          cudaStream_t stream) {
  auto& m = *impl_;
  auto& ls = m.layers[static_cast<std::size_t>(layer)];
  auto* hp = static_cast<std::uint8_t*>(host_buf);
  const std::int32_t t0 = tok_start / kQsaBmsTile;
  const std::int32_t tn = tok_count / kQsaBmsTile;
  const std::size_t cold_n = static_cast<std::size_t>(tn) * m.tile_bytes;
  if (to_host) {
    std::memcpy(hp, m.cold_tile_ptr(layer, t0), cold_n);
  } else {
    std::memcpy(m.cold_tile_ptr(layer, t0), hp, cold_n);
    // Invalidate any stale slab residency for overwritten logical tiles so next attention fetches fresh!
    std::vector<TableUpdate> updates;
    for (int i = 0; i < tn; ++i) {
      const std::int32_t tl = t0 + i;
      const std::int32_t old_s = ls.tile_to_slot_host[static_cast<std::size_t>(tl)];
      if (old_s >= 0) {
        ls.tile_to_slot_host[static_cast<std::size_t>(tl)] = -1;
        ls.slot_to_tile[static_cast<std::size_t>(old_s)] = -1;
        ls.slot_ref[static_cast<std::size_t>(old_s)] = 0;
        updates.push_back({tl, -1});
      }
    }
    m.push_updates(layer, updates, stream);
  }
  hp += cold_n;
  if (tok_start == 0) {
    const std::size_t sink_b =
        static_cast<std::size_t>(std::min(m.slab_tokens, kQsaSinkToks)) * m.kv_heads * m.head_dim * 2;
    const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    if (to_host) {
      CUDA_CHECK(cudaMemcpyAsync(hp, ls.kv.sink_k, sink_b, kind, stream));
      hp += sink_b;
      CUDA_CHECK(cudaMemcpyAsync(hp, ls.kv.sink_v, sink_b, kind, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(ls.kv.sink_k, hp, sink_b, kind, stream));
      hp += sink_b;
      CUDA_CHECK(cudaMemcpyAsync(ls.kv.sink_v, hp, sink_b, kind, stream));
    }
  }
}

}  // namespace qwunner::kernels
