#include "kernels/sidecar/sidecar.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace qwunner::kernels::sidecar {
namespace {

struct alignas(64) DoorbellBlock {
  volatile std::uint32_t req_seq;
  volatile std::uint32_t done_seq;
  volatile std::int32_t qsa_idx;
  volatile std::int32_t T;
  volatile std::uint32_t has_idx;
  volatile std::int32_t positions[8];
  volatile std::uint32_t pad[3];
};

__device__ __forceinline__ void st_release_sys_u32(volatile std::uint32_t* p, std::uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys_u32(volatile std::uint32_t* p) {
  std::uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Single-block CUDA-graph-capturable primary-GPU doorbell bridge for T=1..8 QSA decode/verify:
// 1. Copies tiny Q, K, QKV, optional idx_qk into mapped pinned RAM.
// 2. Rings .sys-scope atomic doorbell to the sidecar GPU worker thread.
// 3. Spins on done_seq, then copies tiny output O back into primary VRAM.
__global__ void sidecar_decode_bridge_kernel(DoorbellBlock* __restrict__ db,
                                             std::uint32_t* __restrict__ seq_counter,
                                             int qsa_idx, int T,
                                             const std::int32_t* __restrict__ pos_dev,
                                             const __nv_bfloat16* __restrict__ q_src, int q_elems,
                                             const __nv_bfloat16* __restrict__ k_src, int k_elems,
                                             const __nv_bfloat16* __restrict__ qkv_src, int qkv_elems,
                                             const __nv_bfloat16* __restrict__ idx_src, int idx_elems,
                                             __nv_bfloat16* __restrict__ host_q,
                                             __nv_bfloat16* __restrict__ host_k,
                                             __nv_bfloat16* __restrict__ host_qkv,
                                             __nv_bfloat16* __restrict__ host_idx,
                                             const __nv_bfloat16* __restrict__ host_out,
                                             __nv_bfloat16* __restrict__ out_dst) {
  const int tid = threadIdx.x;
  const int nthr = blockDim.x;

  for (int i = tid; i < q_elems; i += nthr) host_q[i] = q_src[i];
  for (int i = tid; i < k_elems; i += nthr) host_k[i] = k_src[i];
  for (int i = tid; i < qkv_elems; i += nthr) host_qkv[i] = qkv_src[i];
  if (idx_src != nullptr && idx_elems > 0) {
    for (int i = tid; i < idx_elems; i += nthr) host_idx[i] = idx_src[i];
  }
  __syncthreads();

  if (tid == 0) {
    const std::uint32_t next_seq = (*seq_counter) + 1u;
    *seq_counter = next_seq;
    db->qsa_idx = qsa_idx;
    db->T = T;
    for (int t = 0; t < T; ++t) db->positions[t] = pos_dev[t];
    db->has_idx = (idx_src != nullptr && idx_elems > 0) ? 1u : 0u;
    __threadfence_system();
    st_release_sys_u32(&db->req_seq, next_seq);
    while (ld_acquire_sys_u32(&db->done_seq) < next_seq) {
      // Spin in system memory until sidecar completes.
    }
  }
  __syncthreads();

  for (int i = tid; i < q_elems; i += nthr) out_dst[i] = host_out[i];
}

struct ScopedDevice {
  int prev = 0;
  explicit ScopedDevice(int dev) {
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != dev) CUDA_CHECK(cudaSetDevice(dev));
  }
  ~ScopedDevice() {
    if (prev >= 0) cudaSetDevice(prev);
  }
};

}  // namespace

int select_primary_device() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count <= 0) throw std::runtime_error("no CUDA devices found");
  int best = 0;
  int best_score = -1;
  for (int d = 0; d < count; ++d) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, d));
    const int score = p.major * 1000 + p.minor * 10 + static_cast<int>(p.totalGlobalMem >> 30);
    if (score > best_score) {
      best_score = score;
      best = d;
    }
  }
  CUDA_CHECK(cudaSetDevice(best));
  return best;
}

int find_sidecar_device(int primary_dev) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return -1;
  int best = -1;
  std::size_t best_mem = 0;
  for (int d = 0; d < count; ++d) {
    if (d == primary_dev) continue;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) continue;
    if (p.major * 10 + p.minor < 75) continue;
    if (p.totalGlobalMem > best_mem) {
      best_mem = p.totalGlobalMem;
      best = d;
    }
  }
  return best;
}

struct QsaSidecar::Impl {
  int primary_dev = 0;
  int sidecar_dev = -1;
  int num_layers = 0;
  int max_ctx = 0;
  int max_chunk = 0;
  int max_blocks = 0;
  model::KvFormat kv_fmt = model::KvFormat::K8V4;
  QsaGeom geom;
  QsaIndexerOpts idx_opts;
  std::size_t total_vram = 0;

  cudaStream_t sc_stream = nullptr;
  // Sidecar-resident per-layer KV + indexer state.
  struct LayerBufs {
    void* kv_mem = nullptr;
    QsaKvCache kv;
    __nv_bfloat16* idx_ring = nullptr;
    void* idx_block_keys = nullptr;
    float* idx_q_norm = nullptr;
    float* idx_k_norm = nullptr;
  };
  std::vector<LayerBufs> layers;

  // Sidecar-resident scratch for decode/prefill.
  __nv_bfloat16* sc_q = nullptr;
  __nv_bfloat16* sc_k = nullptr;
  __nv_bfloat16* sc_qkv = nullptr;
  __nv_bfloat16* sc_idx_qk = nullptr;
  __nv_bfloat16* sc_idx_q = nullptr;
  __nv_bfloat16* sc_out = nullptr;
  std::int32_t* sc_pos = nullptr;
  void* sc_scores = nullptr;
  std::int32_t* sc_selected = nullptr;
  std::int32_t* sc_counts = nullptr;
  void* sc_attn_ws = nullptr;
  std::size_t sc_attn_ws_bytes = 0;

  // Primary-GPU sequence counter + mapped pinned host exchange buffers.
  std::uint32_t* pri_seq = nullptr;
  DoorbellBlock* db_host = nullptr;
  DoorbellBlock* db_pri_dev = nullptr;
  __nv_bfloat16* h_q = nullptr;
  __nv_bfloat16* h_k = nullptr;
  __nv_bfloat16* h_qkv = nullptr;
  __nv_bfloat16* h_idx = nullptr;
  __nv_bfloat16* h_out = nullptr;

  std::atomic<bool> stop{false};
  std::thread worker;

  void run_sidecar_tokens(int qsa_idx, int T, const std::int32_t* positions, bool has_idx) {
    auto& lb = layers[static_cast<std::size_t>(qsa_idx)];
    const int q_elems = T * geom.q_heads * geom.head_dim;
    const int k_elems = T * geom.kv_heads * geom.head_dim;
    const int qkv_elems = T * geom.qkv_rows();
    const int idx_elems = T * (geom.indexer_heads + 1) * geom.indexer_head_dim;

    CUDA_CHECK(cudaMemcpyAsync(sc_q, h_q, q_elems * 2, cudaMemcpyHostToDevice, sc_stream));
    CUDA_CHECK(cudaMemcpyAsync(sc_k, h_k, k_elems * 2, cudaMemcpyHostToDevice, sc_stream));
    CUDA_CHECK(cudaMemcpyAsync(sc_qkv, h_qkv, qkv_elems * 2, cudaMemcpyHostToDevice, sc_stream));
    CUDA_CHECK(cudaMemcpyAsync(sc_pos, positions, T * 4, cudaMemcpyHostToDevice, sc_stream));

    const __nv_bfloat16* v_ptr = sc_qkv + geom.q_proj_rows() + geom.kv_dim();
    qsa_kv_append(lb.kv, sc_k, v_ptr, geom.qkv_rows(), sc_pos, T, sc_stream);

    const std::int32_t* sel_p = nullptr;
    const std::int32_t* cnt_p = nullptr;
    if (has_idx && geom.indexer_top_blocks > 0 && lb.idx_q_norm != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(sc_idx_qk, h_idx, idx_elems * 2, cudaMemcpyHostToDevice, sc_stream));
      qsa_indexer_prepare(sc_idx_qk, sc_pos, T, lb.idx_q_norm, lb.idx_k_norm, geom, lb.idx_ring,
                          lb.idx_block_keys, sc_idx_q, sc_stream, idx_opts.format);
      qsa_indexer_score_topk(sc_idx_q, lb.idx_block_keys, sc_pos, T, geom, sc_scores,
                             sc_selected, sc_counts, sc_stream, idx_opts);
      sel_p = sc_selected;
      cnt_p = sc_counts;
    }

    qsa_attention(lb.kv, sc_q, sc_qkv, sc_pos, sel_p, cnt_p, T, geom, sc_out, sc_stream,
                  sc_attn_ws, sc_attn_ws_bytes, positions[0]);
    CUDA_CHECK(cudaMemcpyAsync(h_out, sc_out, q_elems * 2, cudaMemcpyDeviceToHost, sc_stream));
    CUDA_CHECK(cudaStreamSynchronize(sc_stream));
  }

  void worker_loop() {
    CUDA_CHECK(cudaSetDevice(sidecar_dev));
    std::uint32_t seen = 0;
    int idle_spins = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const std::uint32_t req = __atomic_load_n(&db_host->req_seq, __ATOMIC_ACQUIRE);
      if (req <= seen) {
        // Stay awake across the ~0.5-1.5 ms gap between consecutive QSA layers during active decode!
        if (++idle_spins > 200000) {
          std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        continue;
      }
      idle_spins = 0;
      seen = req;
      const int qsa_idx = db_host->qsa_idx;
      const int T = db_host->T;
      std::int32_t pos_local[8];
      for (int t = 0; t < T; ++t) pos_local[t] = db_host->positions[t];
      const bool has_idx = db_host->has_idx != 0;
      run_sidecar_tokens(qsa_idx, T, pos_local, has_idx);
      __atomic_store_n(&db_host->done_seq, seen, __ATOMIC_RELEASE);
    }
  }
};

QsaSidecar::QsaSidecar(int primary_dev, int sidecar_dev, int num_qsa_layers, int max_ctx,
                       int max_chunk, model::KvFormat kv_fmt, const QsaGeom& geom,
                       const std::vector<SidecarLayerNorms>& layer_norms,
                       cudaStream_t primary_stream, const QsaIndexerOpts& idx_opts)
    : impl_(std::make_unique<Impl>()) {
  auto& m = *impl_;
  m.primary_dev = primary_dev;
  m.sidecar_dev = sidecar_dev;
  m.num_layers = num_qsa_layers;
  m.max_ctx = max_ctx;
  m.max_chunk = max_chunk;
  m.kv_fmt = kv_fmt;
  m.geom = geom;
  m.idx_opts = idx_opts;
  if (m.idx_opts.format == model::IdxFormat::Auto) {
    m.idx_opts.format = model::resolve_idx_format(model::IdxFormat::Auto, kv_fmt, max_ctx);
  }
  m.max_blocks = geom.indexer_top_blocks > 0 ? ((max_ctx + geom.indexer_block - 1) / geom.indexer_block) : 0;

  // Allocate mapped pinned host buffers (accessible from primary GPU and CPU/sidecar).
  const std::size_t q_bytes = static_cast<std::size_t>(max_chunk) * geom.q_heads * geom.head_dim * 2;
  const std::size_t k_bytes = static_cast<std::size_t>(max_chunk) * geom.kv_heads * geom.head_dim * 2;
  const std::size_t qkv_bytes = static_cast<std::size_t>(max_chunk) * geom.qkv_rows() * 2;
  const std::size_t idx_bytes =
      std::max<std::size_t>(64, static_cast<std::size_t>(max_chunk) * (geom.indexer_heads + 1) * geom.indexer_head_dim * 2);

  CUDA_CHECK(cudaSetDevice(primary_dev));
  CUDA_CHECK(cudaMalloc(&m.pri_seq, sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMemsetAsync(m.pri_seq, 0, sizeof(std::uint32_t), primary_stream));
  CUDA_CHECK(cudaHostAlloc(&m.db_host, sizeof(DoorbellBlock), cudaHostAllocPortable | cudaHostAllocMapped));
  std::memset(m.db_host, 0, sizeof(DoorbellBlock));
  CUDA_CHECK(cudaHostGetDevicePointer(&m.db_pri_dev, m.db_host, 0));

  CUDA_CHECK(cudaHostAlloc(&m.h_q, q_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&m.h_k, k_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&m.h_qkv, qkv_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&m.h_idx, idx_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&m.h_out, q_bytes, cudaHostAllocPortable | cudaHostAllocMapped));

  // Copy indexer norms from primary GPU to host first (no P2P assumption!).
  std::vector<std::vector<float>> h_iqn(num_qsa_layers), h_ikn(num_qsa_layers);
  for (int i = 0; i < num_qsa_layers; ++i) {
    if (i < static_cast<int>(layer_norms.size()) && layer_norms[i].idx_q_norm && geom.indexer_head_dim > 0) {
      h_iqn[i].resize(geom.indexer_head_dim);
      h_ikn[i].resize(geom.indexer_head_dim);
      CUDA_CHECK(cudaMemcpyAsync(h_iqn[i].data(), layer_norms[i].idx_q_norm,
                                 geom.indexer_head_dim * 4, cudaMemcpyDeviceToHost, primary_stream));
      CUDA_CHECK(cudaMemcpyAsync(h_ikn[i].data(), layer_norms[i].idx_k_norm,
                                 geom.indexer_head_dim * 4, cudaMemcpyDeviceToHost, primary_stream));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));

  // Allocate KV caches & scratch on the secondary GPU (e.g. sidecar GPU).
  {
    ScopedDevice sd(sidecar_dev);
    CUDA_CHECK(cudaStreamCreate(&m.sc_stream));
    m.layers.resize(static_cast<std::size_t>(num_qsa_layers));
    for (int i = 0; i < num_qsa_layers; ++i) {
      auto& lb = m.layers[i];
      const int anc = (i < static_cast<int>(layer_norms.size())) ? layer_norms[i].anchor_layer : -1;
      const bool use_ld2 = (kv_fmt == model::KvFormat::K4V4 && anc >= 0 && anc < i);
      const std::size_t kv_bytes =
          qsa_kv_layer_bytes(kv_fmt, geom.kv_heads, geom.head_dim, max_ctx, use_ld2);
      CUDA_CHECK(cudaMalloc(&lb.kv_mem, kv_bytes));
      lb.kv = qsa_kv_cache_view(kv_fmt, geom.kv_heads, geom.head_dim, max_ctx, lb.kv_mem, use_ld2);
      if (use_ld2) {
        lb.kv.anchor_k = m.layers[static_cast<std::size_t>(anc)].kv.k;
        lb.kv.anchor_k_scale = m.layers[static_cast<std::size_t>(anc)].kv.k_scale;
        lb.kv.anchor_v = m.layers[static_cast<std::size_t>(anc)].kv.v;
        lb.kv.anchor_v_scale = m.layers[static_cast<std::size_t>(anc)].kv.v_scale;
        lb.kv.anchor_bms_k = m.layers[static_cast<std::size_t>(anc)].kv.bms_k;
        lb.kv.anchor_bms_v = m.layers[static_cast<std::size_t>(anc)].kv.bms_v;
      }
      m.total_vram += kv_bytes;
      if (m.max_blocks > 0) {
        const std::size_t rb = 16ull * geom.indexer_head_dim * 2;
        const std::size_t bkb =
            qsa_indexer_block_bytes(m.max_blocks, geom.indexer_head_dim, m.idx_opts.format);
        CUDA_CHECK(cudaMalloc(&lb.idx_ring, rb));
        CUDA_CHECK(cudaMalloc(&lb.idx_block_keys, bkb));
        m.total_vram += rb + bkb;
        if (!h_iqn[i].empty()) {
          CUDA_CHECK(cudaMalloc(&lb.idx_q_norm, geom.indexer_head_dim * 4));
          CUDA_CHECK(cudaMalloc(&lb.idx_k_norm, geom.indexer_head_dim * 4));
          CUDA_CHECK(cudaMemcpy(lb.idx_q_norm, h_iqn[i].data(), geom.indexer_head_dim * 4, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(lb.idx_k_norm, h_ikn[i].data(), geom.indexer_head_dim * 4, cudaMemcpyHostToDevice));
        }
      }
    }
    CUDA_CHECK(cudaMalloc(&m.sc_q, q_bytes));
    CUDA_CHECK(cudaMalloc(&m.sc_k, k_bytes));
    CUDA_CHECK(cudaMalloc(&m.sc_qkv, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&m.sc_idx_qk, idx_bytes));
    CUDA_CHECK(cudaMalloc(&m.sc_out, q_bytes));
    CUDA_CHECK(cudaMalloc(&m.sc_pos, static_cast<std::size_t>(max_chunk) * 4));
    if (m.max_blocks > 0) {
      CUDA_CHECK(cudaMalloc(&m.sc_idx_q, static_cast<std::size_t>(max_chunk) * geom.indexer_heads * geom.indexer_head_dim * 2));
      CUDA_CHECK(cudaMalloc(&m.sc_scores, qsa_indexer_workspace_bytes()));
      CUDA_CHECK(cudaMalloc(&m.sc_selected, static_cast<std::size_t>(max_chunk) * geom.indexer_top_blocks * 4));
      CUDA_CHECK(cudaMalloc(&m.sc_counts, static_cast<std::size_t>(max_chunk) * 4));
    }
    m.sc_attn_ws_bytes = qsa_attention_workspace_bytes(std::min(max_chunk, 8), geom.q_heads, geom.head_dim);
    if (m.sc_attn_ws_bytes > 0) {
      CUDA_CHECK(cudaMalloc(&m.sc_attn_ws, m.sc_attn_ws_bytes));
    }
  }

  m.worker = std::thread([&m] { m.worker_loop(); });
  spdlog::info("qwunner: QSA Sidecar active (primary GPU {}, sidecar GPU {}, {} layers, {:.2f} GiB KV on sidecar)",
               primary_dev, sidecar_dev, num_qsa_layers, double(m.total_vram) / double(1ull << 30));
}

QsaSidecar::~QsaSidecar() {
  if (!impl_) return;
  auto& m = *impl_;
  m.stop.store(true, std::memory_order_release);
  if (m.worker.joinable()) m.worker.join();
  {
    ScopedDevice sd(m.sidecar_dev);
    for (auto& lb : m.layers) {
      if (lb.kv_mem) cudaFree(lb.kv_mem);
      if (lb.idx_ring) cudaFree(lb.idx_ring);
      if (lb.idx_block_keys) cudaFree(lb.idx_block_keys);
      if (lb.idx_q_norm) cudaFree(lb.idx_q_norm);
      if (lb.idx_k_norm) cudaFree(lb.idx_k_norm);
    }
    if (m.sc_q) cudaFree(m.sc_q);
    if (m.sc_k) cudaFree(m.sc_k);
    if (m.sc_qkv) cudaFree(m.sc_qkv);
    if (m.sc_idx_qk) cudaFree(m.sc_idx_qk);
    if (m.sc_idx_q) cudaFree(m.sc_idx_q);
    if (m.sc_out) cudaFree(m.sc_out);
    if (m.sc_pos) cudaFree(m.sc_pos);
    if (m.sc_scores) cudaFree(m.sc_scores);
    if (m.sc_selected) cudaFree(m.sc_selected);
    if (m.sc_counts) cudaFree(m.sc_counts);
    if (m.sc_attn_ws) cudaFree(m.sc_attn_ws);
    if (m.sc_stream) cudaStreamDestroy(m.sc_stream);
  }
  CUDA_CHECK(cudaSetDevice(m.primary_dev));
  if (m.pri_seq) cudaFree(m.pri_seq);
  if (m.db_host) cudaFreeHost(m.db_host);
  if (m.h_q) cudaFreeHost(m.h_q);
  if (m.h_k) cudaFreeHost(m.h_k);
  if (m.h_qkv) cudaFreeHost(m.h_qkv);
  if (m.h_idx) cudaFreeHost(m.h_idx);
  if (m.h_out) cudaFreeHost(m.h_out);
}

int QsaSidecar::primary_device() const noexcept { return impl_->primary_dev; }
int QsaSidecar::sidecar_device() const noexcept { return impl_->sidecar_dev; }
std::size_t QsaSidecar::sidecar_vram_bytes() const noexcept { return impl_->total_vram; }

void QsaSidecar::decode_step(int qsa_idx, const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* qkv, const __nv_bfloat16* idx_qk,
                             const std::int32_t* pos_dev, int T, __nv_bfloat16* out,
                             cudaStream_t primary_stream) {
  auto& m = *impl_;
  __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dqkv = nullptr, *didx = nullptr, *dout = nullptr;
  CUDA_CHECK(cudaHostGetDevicePointer(&dq, m.h_q, 0));
  CUDA_CHECK(cudaHostGetDevicePointer(&dk, m.h_k, 0));
  CUDA_CHECK(cudaHostGetDevicePointer(&dqkv, m.h_qkv, 0));
  CUDA_CHECK(cudaHostGetDevicePointer(&didx, m.h_idx, 0));
  CUDA_CHECK(cudaHostGetDevicePointer(&dout, m.h_out, 0));

  const int q_elems = T * m.geom.q_heads * m.geom.head_dim;
  const int k_elems = T * m.geom.kv_heads * m.geom.head_dim;
  const int qkv_elems = T * m.geom.qkv_rows();
  const int idx_elems = T * (m.geom.indexer_heads + 1) * m.geom.indexer_head_dim;

  sidecar_decode_bridge_kernel<<<1, 256, 0, primary_stream>>>(
      m.db_pri_dev, m.pri_seq, qsa_idx, T, pos_dev, q, q_elems, k, k_elems, qkv, qkv_elems, idx_qk,
      idx_elems, dq, dk, dqkv, didx, dout, out);
  CUDA_CHECK(cudaGetLastError());
}

void QsaSidecar::prefill_step(int qsa_idx, const __nv_bfloat16* q, const __nv_bfloat16* k,
                              const __nv_bfloat16* qkv, const __nv_bfloat16* idx_qk,
                              const std::int32_t* pos_dev, int T, int pos0, __nv_bfloat16* out,
                              cudaStream_t primary_stream) {
  auto& m = *impl_;
  const std::size_t q_b = static_cast<std::size_t>(T) * m.geom.q_heads * m.geom.head_dim * 2;
  const std::size_t k_b = static_cast<std::size_t>(T) * m.geom.kv_heads * m.geom.head_dim * 2;
  const std::size_t qkv_b = static_cast<std::size_t>(T) * m.geom.qkv_rows() * 2;
  const std::size_t idx_b = static_cast<std::size_t>(T) * (m.geom.indexer_heads + 1) * m.geom.indexer_head_dim * 2;

  std::vector<std::int32_t> h_pos(static_cast<std::size_t>(T));
  CUDA_CHECK(cudaMemcpyAsync(m.h_q, q, q_b, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(m.h_k, k, k_b, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(m.h_qkv, qkv, qkv_b, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(h_pos.data(), pos_dev, T * 4, cudaMemcpyDeviceToHost, primary_stream));
  if (idx_qk && idx_b > 0) {
    CUDA_CHECK(cudaMemcpyAsync(m.h_idx, idx_qk, idx_b, cudaMemcpyDeviceToHost, primary_stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));

  {
    ScopedDevice sd(m.sidecar_dev);
    auto& lb = m.layers[static_cast<std::size_t>(qsa_idx)];
    CUDA_CHECK(cudaMemcpyAsync(m.sc_q, m.h_q, q_b, cudaMemcpyHostToDevice, m.sc_stream));
    CUDA_CHECK(cudaMemcpyAsync(m.sc_k, m.h_k, k_b, cudaMemcpyHostToDevice, m.sc_stream));
    CUDA_CHECK(cudaMemcpyAsync(m.sc_qkv, m.h_qkv, qkv_b, cudaMemcpyHostToDevice, m.sc_stream));
    CUDA_CHECK(cudaMemcpyAsync(m.sc_pos, h_pos.data(), T * 4, cudaMemcpyHostToDevice, m.sc_stream));

    const __nv_bfloat16* v_ptr = m.sc_qkv + m.geom.q_proj_rows() + m.geom.kv_dim();
    qsa_kv_append(lb.kv, m.sc_k, v_ptr, m.geom.qkv_rows(), m.sc_pos, T, m.sc_stream);

    const std::int32_t* sel_p = nullptr;
    const std::int32_t* cnt_p = nullptr;
    if (idx_qk && m.geom.indexer_top_blocks > 0 && lb.idx_q_norm != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(m.sc_idx_qk, m.h_idx, idx_b, cudaMemcpyHostToDevice, m.sc_stream));
      qsa_indexer_prepare(m.sc_idx_qk, m.sc_pos, T, lb.idx_q_norm, lb.idx_k_norm, m.geom,
                          lb.idx_ring, lb.idx_block_keys, m.sc_idx_q, m.sc_stream,
                          m.idx_opts.format);
      qsa_indexer_score_topk(m.sc_idx_q, lb.idx_block_keys, m.sc_pos, T, m.geom, m.sc_scores,
                             m.sc_selected, m.sc_counts, m.sc_stream, m.idx_opts);
      sel_p = m.sc_selected;
      cnt_p = m.sc_counts;
    }

    qsa_attention(lb.kv, m.sc_q, m.sc_qkv, m.sc_pos, sel_p, cnt_p, T, m.geom, m.sc_out, m.sc_stream,
                  m.sc_attn_ws, m.sc_attn_ws_bytes, pos0);
    CUDA_CHECK(cudaMemcpyAsync(m.h_out, m.sc_out, q_b, cudaMemcpyDeviceToHost, m.sc_stream));
    CUDA_CHECK(cudaStreamSynchronize(m.sc_stream));
  }

  CUDA_CHECK(cudaMemcpyAsync(out, m.h_out, q_b, cudaMemcpyHostToDevice, primary_stream));
}

int QsaSidecar::num_layers() const noexcept { return impl_->num_layers; }

std::size_t QsaSidecar::kv_slice_bytes_all(int tok_start, int tok_count) const noexcept {
  const auto& m = *impl_;
  const int idx_blk = (m.geom.indexer_top_blocks > 0) ? m.geom.indexer_block : 0;
  const int idx_dim = (m.geom.indexer_top_blocks > 0) ? m.geom.indexer_head_dim : 0;
  std::size_t total = 0;
  for (int i = 0; i < m.num_layers; ++i) {
    total += qsa_kv_slice_bytes(m.layers[static_cast<std::size_t>(i)].kv, tok_start, tok_count,
                                idx_blk, idx_dim, m.idx_opts.format);
  }
  return total;
}

void QsaSidecar::copy_kv_slice_all(int tok_start, int tok_count, void* host_buf, bool to_host) {
  auto& m = *impl_;
  ScopedDevice guard(m.sidecar_dev);
  const int idx_blk = (m.geom.indexer_top_blocks > 0) ? m.geom.indexer_block : 0;
  const int idx_dim = (m.geom.indexer_top_blocks > 0) ? m.geom.indexer_head_dim : 0;
  auto* hp = static_cast<std::uint8_t*>(host_buf);
  for (int i = 0; i < m.num_layers; ++i) {
    auto& lb = m.layers[static_cast<std::size_t>(i)];
    const std::size_t nb =
        qsa_kv_slice_bytes(lb.kv, tok_start, tok_count, idx_blk, idx_dim, m.idx_opts.format);
    qsa_copy_kv_slice(lb.kv, lb.idx_block_keys, tok_start, tok_count, idx_blk, idx_dim,
                      m.idx_opts.format, hp, to_host, m.sc_stream);
    hp += nb;
  }
  CUDA_CHECK(cudaStreamSynchronize(m.sc_stream));
}

std::size_t QsaSidecar::ephemeral_bytes_all() const noexcept {
  const auto& m = *impl_;
  const int idx_dim = (m.geom.indexer_top_blocks > 0) ? m.geom.indexer_head_dim : 0;
  std::size_t total = 0;
  for (int i = 0; i < m.num_layers; ++i) {
    total += qsa_ephemeral_bytes(m.layers[static_cast<std::size_t>(i)].kv, idx_dim);
  }
  return total;
}

void QsaSidecar::copy_ephemeral_all(void* host_buf, bool to_host) {
  auto& m = *impl_;
  ScopedDevice guard(m.sidecar_dev);
  const int idx_dim = (m.geom.indexer_top_blocks > 0) ? m.geom.indexer_head_dim : 0;
  auto* hp = static_cast<std::uint8_t*>(host_buf);
  for (int i = 0; i < m.num_layers; ++i) {
    auto& lb = m.layers[static_cast<std::size_t>(i)];
    const std::size_t nb = qsa_ephemeral_bytes(lb.kv, idx_dim);
    qsa_copy_ephemeral(lb.kv, lb.idx_ring, idx_dim, hp, to_host, m.sc_stream);
    hp += nb;
  }
  CUDA_CHECK(cudaStreamSynchronize(m.sc_stream));
}

}  // namespace qwunner::kernels::sidecar
