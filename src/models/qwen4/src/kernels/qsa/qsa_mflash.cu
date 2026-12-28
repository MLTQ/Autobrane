#include "kernels/qsa/qsa_mflash.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwunner::kernels {
namespace {

constexpr int kMaxPrefetchMisses = 512;
constexpr int kHashCap = 2048;

struct MFlashDeviceMeta {
  std::int32_t clock_hand;
  std::uint32_t epoch;
  float adaptive_bonus;
  std::uint32_t last_misses;
  unsigned long long lookups;
  unsigned long long hits;
  unsigned long long misses;
};

// Pure-GPU CLOCK LRU resolver + deduplicator (1 block, 256 threads — 100% CUDA-graph safe!).
// Resolves unique logical blocks in `selected_blocks[0..T*top_blocks)`, pins all hit slots to
// `cur_epoch`, allocates physical slots for misses via CLOCK eviction, and writes `(logical, phys)`
// pairs into `miss_logical` / `miss_phys` for the immediately following UVA uint4 gather kernel.
__global__ void __launch_bounds__(256)
    mflash_resolve_lru_kernel(std::int32_t* __restrict__ block_to_slot,
                              std::int32_t* __restrict__ slot_to_block,
                              std::uint8_t* __restrict__ slot_ref,
                              std::uint32_t* __restrict__ slot_epoch,
                              MFlashDeviceMeta* __restrict__ meta,
                              const std::int32_t* __restrict__ selected_blocks,
                              const std::int32_t* __restrict__ counts, int T, int top_blocks,
                              int num_logical_blocks, int pool_slots, int target_misses,
                              std::int32_t* __restrict__ miss_logical,
                              std::int32_t* __restrict__ miss_phys,
                              std::int32_t* __restrict__ miss_count_out) {
  __shared__ std::int32_t s_ht[kHashCap];
  __shared__ std::int32_t s_miss_blk[kMaxPrefetchMisses];
  __shared__ std::uint32_t s_miss_cnt;
  __shared__ std::uint32_t s_hit_cnt;
  __shared__ std::uint32_t s_epoch;

  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < kHashCap; i += 256) s_ht[i] = -1;
  if (tid == 0) {
    s_miss_cnt = 0u;
    s_hit_cnt = 0u;
    std::uint32_t ep = meta->epoch + 1u;
    if (ep == 0u) ep = 1u;
    meta->epoch = ep;
    s_epoch = ep;
  }
  __syncthreads();

  const std::uint32_t cur_ep = s_epoch;
  for (int t = 0; t < T; ++t) {
    const int n_sel = (counts != nullptr) ? min(counts[t], top_blocks) : top_blocks;
    const std::int32_t* sel = selected_blocks + static_cast<std::int64_t>(t) * top_blocks;
    for (int i = tid; i < n_sel; i += 256) {
      const std::int32_t blk = sel[i];
      if (blk < 0 || blk >= num_logical_blocks) continue;
      unsigned int h = (static_cast<unsigned int>(blk) * 2654435761u) & (kHashCap - 1);
      bool claimed = false;
      for (int probe = 0; probe < kHashCap; ++probe) {
        const std::int32_t cur = s_ht[h];
        if (cur == blk) break;
        if (cur == -1) {
          const std::int32_t prev = atomicCAS(&s_ht[h], -1, blk);
          if (prev == blk) break;
          if (prev == -1) {
            claimed = true;
            break;
          }
        }
        h = (h + 1u) & (kHashCap - 1);
      }
      if (!claimed) continue;

      const std::int32_t phys = block_to_slot[blk];
      if (phys >= 0) {
        slot_ref[phys] = 1u;
        slot_epoch[phys] = cur_ep;
        atomicAdd(&s_hit_cnt, 1u);
      } else {
        const std::uint32_t idx = atomicAdd(&s_miss_cnt, 1u);
        if (idx < static_cast<std::uint32_t>(kMaxPrefetchMisses)) {
          s_miss_blk[idx] = blk;
        }
      }
    }
  }
  __syncthreads();

  // Single-thread CLOCK allocation over the small miss list (typically 0..32 misses on 97%+ hit rate).
  if (tid == 0) {
    const int nm = min(static_cast<int>(s_miss_cnt), kMaxPrefetchMisses);
    int hand = meta->clock_hand;
    int allocated = 0;
    for (int m = 0; m < nm; ++m) {
      const std::int32_t new_blk = s_miss_blk[m];
      std::int32_t chosen = -1;
      for (int step = 0; step < 3 * pool_slots; ++step) {
        const int s = hand;
        hand = (s + 1 < pool_slots) ? (s + 1) : 0;
        if (slot_epoch[s] == cur_ep) {
          slot_ref[s] = 1u;
          continue;  // pinned for the current step!
        }
        const std::int32_t old_blk = slot_to_block[s];
        if (old_blk < 0) {
          chosen = s;
          break;
        }
        if (slot_ref[s] != 0u) {
          slot_ref[s] = 0u;
          continue;
        }
        block_to_slot[old_blk] = -1;
        chosen = s;
        break;
      }
      if (chosen < 0) break;
      slot_to_block[chosen] = new_blk;
      block_to_slot[new_blk] = chosen;
      slot_ref[chosen] = 1u;
      slot_epoch[chosen] = cur_ep;
      miss_logical[allocated] = new_blk;
      miss_phys[allocated] = chosen;
      ++allocated;
    }
    meta->clock_hand = hand;
    meta->last_misses = static_cast<std::uint32_t>(allocated);
    meta->hits += s_hit_cnt;
    meta->misses += static_cast<unsigned long long>(allocated);
    meta->lookups += static_cast<unsigned long long>(s_hit_cnt) + allocated;
    // Per-layer adaptive cache bonus controller (MFlashKV Trick #4):
    // raises bonus when misses exceed target, decays gently when below target.
    if (target_misses > 0) {
      float b = meta->adaptive_bonus;
      if (allocated > target_misses) {
        b = fminf(b + 0.05f, 4.0f);
      } else if (allocated < target_misses) {
        b = fmaxf(b - 0.02f, 0.0f);
      }
      meta->adaptive_bonus = b;
    }
    *miss_count_out = allocated;
  }
}

// Pure-GPU coalesced uint4 UVA gather from pinned Host RAM -> GPU FP8 page pool (1 CTA/miss!).
// Overlaps 100% asynchronously on `aux_stream` behind the 3 intervening GDN+MoE layers!
__global__ void __launch_bounds__(256)
    mflash_uva_gather_blocks_kernel(const std::uint8_t* __restrict__ host_ram_cold_uva,
                                    std::uint8_t* __restrict__ gpu_pool,
                                    const std::int32_t* __restrict__ miss_logical,
                                    const std::int32_t* __restrict__ miss_phys,
                                    const std::int32_t* __restrict__ miss_count,
                                    std::size_t block_bytes) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= *miss_count) return;
  const std::int32_t logical = miss_logical[m];
  const std::int32_t phys = miss_phys[m];
  const uint4* src =
      reinterpret_cast<const uint4*>(host_ram_cold_uva + static_cast<std::size_t>(logical) * block_bytes);
  uint4* dst =
      reinterpret_cast<uint4*>(gpu_pool + static_cast<std::size_t>(phys) * block_bytes);
  const std::size_t n16 = block_bytes >> 4;
  for (std::size_t i = static_cast<std::size_t>(threadIdx.x); i < n16; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void __launch_bounds__(256)
    mflash_uva_spill_block_kernel(const std::uint8_t* __restrict__ gpu_pool,
                                  std::uint8_t* __restrict__ host_ram_cold_uva,
                                  std::int32_t logical_block, std::int32_t phys_slot,
                                  std::size_t block_bytes) {
  const uint4* src =
      reinterpret_cast<const uint4*>(gpu_pool + static_cast<std::size_t>(phys_slot) * block_bytes);
  uint4* dst = reinterpret_cast<uint4*>(host_ram_cold_uva +
                                        static_cast<std::size_t>(logical_block) * block_bytes);
  const std::size_t n16 = block_bytes >> 4;
  for (std::size_t i = static_cast<std::size_t>(threadIdx.x); i < n16; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace

struct QsaRamMFlashCache::Impl {
  std::int32_t num_layers = 0;
  std::int32_t num_logical_blocks = 0;
  std::int32_t pool_blocks = 0;
  std::size_t block_bytes = 0;
  std::size_t gpu_bytes = 0;
  std::size_t ram_bytes = 0;

  // Cold store: strictly pinned/UVA-mapped Host RAM (ZERO NVMe writes!).
  std::uint8_t* host_cold = nullptr;
  std::uint8_t* host_cold_dev = nullptr;
  std::size_t layer_cold_stride = 0;

  struct Layer {
    std::uint8_t* gpu_pool = nullptr;
    std::int32_t* block_to_slot = nullptr;
    std::int32_t* slot_to_block = nullptr;
    std::uint8_t* slot_ref = nullptr;
    std::uint32_t* slot_epoch = nullptr;
    MFlashDeviceMeta* meta = nullptr;
  };
  std::vector<Layer> layers;

  // Shared GPU scratch for miss gather (1 layer prefetched at a time on aux_stream).
  std::int32_t* miss_logical = nullptr;
  std::int32_t* miss_phys = nullptr;
  std::int32_t* miss_count = nullptr;
};

QsaRamMFlashCache::QsaRamMFlashCache(std::int32_t num_qsa_layers, std::int32_t kv_heads,
                                     std::int32_t head_dim, std::int32_t logical_max_ctx,
                                     std::int32_t gpu_pool_blocks_per_layer, std::int32_t block_sz,
                                     cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
  auto& m = *impl_;
  m.num_layers = num_qsa_layers;
  m.num_logical_blocks = (logical_max_ctx + block_sz - 1) / block_sz;
  m.pool_blocks = std::clamp(gpu_pool_blocks_per_layer, 1024, m.num_logical_blocks);
  m.block_bytes = qsa_mflash_k8v8_block_bytes(kv_heads, head_dim, block_sz);
  m.layer_cold_stride = static_cast<std::size_t>(m.num_logical_blocks) * m.block_bytes;
  m.ram_bytes = static_cast<std::size_t>(num_qsa_layers) * m.layer_cold_stride;

  CUDA_CHECK(cudaHostAlloc(&m.host_cold, m.ram_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(&m.host_cold_dev, m.host_cold, 0));

  m.layers.resize(static_cast<std::size_t>(num_qsa_layers));
  const std::size_t pool_bytes = static_cast<std::size_t>(m.pool_blocks) * m.block_bytes;
  const std::size_t pt_bytes = static_cast<std::size_t>(m.num_logical_blocks) * sizeof(std::int32_t);
  const std::size_t slot_i32_bytes = static_cast<std::size_t>(m.pool_blocks) * sizeof(std::int32_t);
  const std::size_t slot_u8_bytes = static_cast<std::size_t>(m.pool_blocks);
  const std::size_t slot_u32_bytes = static_cast<std::size_t>(m.pool_blocks) * sizeof(std::uint32_t);

  for (int l = 0; l < num_qsa_layers; ++l) {
    auto& ly = m.layers[static_cast<std::size_t>(l)];
    CUDA_CHECK(cudaMalloc(&ly.gpu_pool, pool_bytes));
    CUDA_CHECK(cudaMalloc(&ly.block_to_slot, pt_bytes));
    CUDA_CHECK(cudaMalloc(&ly.slot_to_block, slot_i32_bytes));
    CUDA_CHECK(cudaMalloc(&ly.slot_ref, slot_u8_bytes));
    CUDA_CHECK(cudaMalloc(&ly.slot_epoch, slot_u32_bytes));
    CUDA_CHECK(cudaMalloc(&ly.meta, sizeof(MFlashDeviceMeta)));
    m.gpu_bytes +=
        pool_bytes + pt_bytes + slot_i32_bytes + slot_u8_bytes + slot_u32_bytes + sizeof(MFlashDeviceMeta);
  }

  CUDA_CHECK(cudaMalloc(&m.miss_logical, kMaxPrefetchMisses * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMalloc(&m.miss_phys, kMaxPrefetchMisses * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMalloc(&m.miss_count, sizeof(std::int32_t)));
  m.gpu_bytes += (2 * kMaxPrefetchMisses + 1) * sizeof(std::int32_t);

  reset(stream);
  spdlog::info(
      "qwunner: Pure-GPU RAM-Paged MFlashKV K8V8 active ({}L, logical_ctx={}, gpu_pool={}/L "
      "({:.2f} GiB VRAM), pinned Host RAM cold store={:.2f} GiB, ZERO NVMe writes)",
      num_qsa_layers, logical_max_ctx, m.pool_blocks, double(m.gpu_bytes) / double(1ull << 30),
      double(m.ram_bytes) / double(1ull << 30));
}

QsaRamMFlashCache::~QsaRamMFlashCache() {
  if (!impl_) return;
  auto& m = *impl_;
  for (auto& ly : m.layers) {
    if (ly.gpu_pool) cudaFree(ly.gpu_pool);
    if (ly.block_to_slot) cudaFree(ly.block_to_slot);
    if (ly.slot_to_block) cudaFree(ly.slot_to_block);
    if (ly.slot_ref) cudaFree(ly.slot_ref);
    if (ly.slot_epoch) cudaFree(ly.slot_epoch);
    if (ly.meta) cudaFree(ly.meta);
  }
  if (m.miss_logical) cudaFree(m.miss_logical);
  if (m.miss_phys) cudaFree(m.miss_phys);
  if (m.miss_count) cudaFree(m.miss_count);
  if (m.host_cold) cudaFreeHost(m.host_cold);
}

void QsaRamMFlashCache::reset(cudaStream_t stream) {
  auto& m = *impl_;
  const std::size_t pt_bytes = static_cast<std::size_t>(m.num_logical_blocks) * sizeof(std::int32_t);
  const std::size_t slot_i32_bytes = static_cast<std::size_t>(m.pool_blocks) * sizeof(std::int32_t);
  const std::size_t slot_u8_bytes = static_cast<std::size_t>(m.pool_blocks);
  const std::size_t slot_u32_bytes = static_cast<std::size_t>(m.pool_blocks) * sizeof(std::uint32_t);
  for (auto& ly : m.layers) {
    CUDA_CHECK(cudaMemsetAsync(ly.block_to_slot, 0xFF, pt_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(ly.slot_to_block, 0xFF, slot_i32_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(ly.slot_ref, 0, slot_u8_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(ly.slot_epoch, 0, slot_u32_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(ly.meta, 0, sizeof(MFlashDeviceMeta), stream));
  }
}

void QsaRamMFlashCache::prefetch_blocks_gpu(std::int32_t layer,
                                            const std::int32_t* selected_blocks_dev,
                                            const std::int32_t* counts_dev, std::int32_t T,
                                            std::int32_t top_blocks,
                                            std::int32_t target_misses_per_step,
                                            cudaStream_t aux_stream) {
  auto& m = *impl_;
  auto& ly = m.layers[static_cast<std::size_t>(layer)];
  mflash_resolve_lru_kernel<<<1, 256, 0, aux_stream>>>(
      ly.block_to_slot, ly.slot_to_block, ly.slot_ref, ly.slot_epoch, ly.meta, selected_blocks_dev,
      counts_dev, T, top_blocks, m.num_logical_blocks, m.pool_blocks, target_misses_per_step,
      m.miss_logical, m.miss_phys, m.miss_count);
  const std::uint8_t* layer_cold_uva =
      m.host_cold_dev + static_cast<std::size_t>(layer) * m.layer_cold_stride;
  mflash_uva_gather_blocks_kernel<<<kMaxPrefetchMisses, 256, 0, aux_stream>>>(
      layer_cold_uva, ly.gpu_pool, m.miss_logical, m.miss_phys, m.miss_count, m.block_bytes);
  CUDA_CHECK(cudaGetLastError());
}

void QsaRamMFlashCache::spill_block_to_ram_gpu(std::int32_t layer, std::int32_t logical_block,
                                               std::int32_t phys_slot, cudaStream_t aux_stream) {
  auto& m = *impl_;
  auto& ly = m.layers[static_cast<std::size_t>(layer)];
  std::uint8_t* layer_cold_uva =
      m.host_cold_dev + static_cast<std::size_t>(layer) * m.layer_cold_stride;
  mflash_uva_spill_block_kernel<<<1, 256, 0, aux_stream>>>(ly.gpu_pool, layer_cold_uva,
                                                           logical_block, phys_slot, m.block_bytes);
  CUDA_CHECK(cudaGetLastError());
}

const std::int32_t* QsaRamMFlashCache::block_to_slot_dev(std::int32_t layer) const noexcept {
  return impl_->layers[static_cast<std::size_t>(layer)].block_to_slot;
}

const float* QsaRamMFlashCache::adaptive_bonus_dev(std::int32_t layer) const noexcept {
  return &impl_->layers[static_cast<std::size_t>(layer)].meta->adaptive_bonus;
}

void* QsaRamMFlashCache::gpu_pool_base(std::int32_t layer) const noexcept {
  return impl_->layers[static_cast<std::size_t>(layer)].gpu_pool;
}

std::size_t QsaRamMFlashCache::block_stride_bytes() const noexcept { return impl_->block_bytes; }
std::size_t QsaRamMFlashCache::gpu_vram_bytes() const noexcept { return impl_->gpu_bytes; }
std::size_t QsaRamMFlashCache::host_ram_bytes() const noexcept { return impl_->ram_bytes; }

MFlashLayerStats QsaRamMFlashCache::layer_stats(std::int32_t layer) const {
  MFlashDeviceMeta hm{};
  CUDA_CHECK(cudaMemcpy(&hm, impl_->layers[static_cast<std::size_t>(layer)].meta, sizeof(hm),
                        cudaMemcpyDeviceToHost));
  return {hm.lookups, hm.hits, hm.misses, hm.adaptive_bonus};
}

}  // namespace qwunner::kernels
