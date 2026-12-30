#include "model/prefix_cache.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <string>

namespace qwunner::model {
namespace {

// ============================================================================
// Standard Reference BLAKE3-256 (exact RFC/spec algorithm, zero dependencies)
// ============================================================================
constexpr std::uint32_t kB3Iv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

constexpr std::uint8_t kB3Perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

constexpr std::uint32_t kB3ChunkStart = 1u << 0;
constexpr std::uint32_t kB3ChunkEnd = 1u << 1;
constexpr std::uint32_t kB3Parent = 1u << 2;
constexpr std::uint32_t kB3Root = 1u << 3;

inline std::uint32_t rotr32(std::uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

inline std::uint32_t load_le32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

inline void store_le32(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v & 0xffu);
  p[1] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
  p[2] = static_cast<std::uint8_t>((v >> 16) & 0xffu);
  p[3] = static_cast<std::uint8_t>((v >> 24) & 0xffu);
}

inline void b3_g(std::uint32_t s[16], int a, int b, int c, int d, std::uint32_t mx,
                 std::uint32_t my) noexcept {
  s[a] = s[a] + s[b] + mx;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void b3_round(std::uint32_t s[16], const std::uint32_t m[16]) noexcept {
  b3_g(s, 0, 4, 8, 12, m[0], m[1]);
  b3_g(s, 1, 5, 9, 13, m[2], m[3]);
  b3_g(s, 2, 6, 10, 14, m[4], m[5]);
  b3_g(s, 3, 7, 11, 15, m[6], m[7]);
  b3_g(s, 0, 5, 10, 15, m[8], m[9]);
  b3_g(s, 1, 6, 11, 12, m[10], m[11]);
  b3_g(s, 2, 7, 8, 13, m[12], m[13]);
  b3_g(s, 3, 4, 9, 14, m[14], m[15]);
}

void b3_compress(const std::uint32_t cv[8], const std::uint8_t block[64], std::uint8_t block_len,
                 std::uint64_t counter, std::uint32_t flags, std::uint32_t out[16]) noexcept {
  std::uint32_t m[16];
  for (int i = 0; i < 16; ++i) m[i] = load_le32(block + i * 4);
  std::uint32_t s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kB3Iv[0], kB3Iv[1], kB3Iv[2], kB3Iv[3],
      static_cast<std::uint32_t>(counter), static_cast<std::uint32_t>(counter >> 32),
      static_cast<std::uint32_t>(block_len), flags,
  };
  for (int r = 0; r < 7; ++r) {
    b3_round(s, m);
    if (r < 6) {
      std::uint32_t permuted[16];
      for (int i = 0; i < 16; ++i) permuted[i] = m[kB3Perm[i]];
      std::memcpy(m, permuted, sizeof(m));
    }
  }
  for (int i = 0; i < 8; ++i) {
    out[i] = s[i] ^ s[i + 8];
    out[i + 8] = s[i + 8] ^ cv[i];
  }
}

struct B3Output {
  std::uint32_t input_cv[8];
  std::uint8_t block[64];
  std::uint8_t block_len = 0;
  std::uint64_t counter = 0;
  std::uint32_t flags = 0;

  std::array<std::uint32_t, 8> chaining_value() const noexcept {
    std::uint32_t words[16];
    b3_compress(input_cv, block, block_len, counter, flags, words);
    std::array<std::uint32_t, 8> cv{};
    for (int i = 0; i < 8; ++i) cv[i] = words[i];
    return cv;
  }

  Blake3Digest root_digest() const noexcept {
    std::uint32_t words[16];
    b3_compress(input_cv, block, block_len, 0, flags | kB3Root, words);
    Blake3Digest d{};
    for (int i = 0; i < 8; ++i) store_le32(d.data() + i * 4, words[i]);
    return d;
  }
};

B3Output b3_parent_output(const std::array<std::uint32_t, 8>& left,
                          const std::array<std::uint32_t, 8>& right) noexcept {
  B3Output out{};
  std::memcpy(out.input_cv, kB3Iv, sizeof(kB3Iv));
  for (int i = 0; i < 8; ++i) {
    store_le32(out.block + i * 4, left[i]);
    store_le32(out.block + 32 + i * 4, right[i]);
  }
  out.block_len = 64;
  out.counter = 0;
  out.flags = kB3Parent;
  return out;
}

B3Output b3_chunk_output(const std::uint8_t* data, std::size_t len, std::uint64_t chunk_idx) noexcept {
  std::uint32_t cv[8];
  std::memcpy(cv, kB3Iv, sizeof(kB3Iv));
  std::size_t off = 0;
  int blocks_compressed = 0;
  while (len - off > 64) {
    std::uint32_t words[16];
    const std::uint32_t flags = (blocks_compressed == 0) ? kB3ChunkStart : 0u;
    b3_compress(cv, data + off, 64, chunk_idx, flags, words);
    std::memcpy(cv, words, sizeof(cv));
    off += 64;
    ++blocks_compressed;
  }
  B3Output out{};
  std::memcpy(out.input_cv, cv, sizeof(cv));
  std::memset(out.block, 0, sizeof(out.block));
  const std::size_t rem = len - off;
  if (rem > 0) std::memcpy(out.block, data + off, rem);
  out.block_len = static_cast<std::uint8_t>(rem);
  out.counter = chunk_idx;
  out.flags = kB3ChunkEnd | ((blocks_compressed == 0) ? kB3ChunkStart : 0u);
  return out;
}

constexpr std::size_t align64(std::size_t n) noexcept { return (n + 63ull) & ~63ull; }

std::size_t dmtp_full_kv_slice_bytes(const ModelState& state, std::int32_t tok_count) noexcept {
  if (!state.has_dmtp_state()) return 0;
  const std::size_t elem_b = state.dmtp_fp8 ? 1ull : sizeof(__nv_bfloat16);
  const std::size_t kv_b =
      static_cast<std::size_t>(tok_count) * static_cast<std::size_t>(kernels::kDmtpKvDim) * elem_b;
  const std::size_t sc_b =
      state.dmtp_fp8 ? (static_cast<std::size_t>(tok_count) * 4ull * sizeof(float)) : 0ull;
  return 2 * kv_b + sc_b;
}

void copy_dmtp_full_kv_slice(const ModelState& state, std::int32_t tok_start,
                             std::int32_t tok_count, std::uint8_t* hp, bool to_host,
                             cudaStream_t stream) {
  if (!state.has_dmtp_state()) return;
  const std::size_t elem_b = state.dmtp_fp8 ? 1ull : sizeof(__nv_bfloat16);
  const std::size_t row_b = static_cast<std::size_t>(kernels::kDmtpKvDim) * elem_b;
  const std::size_t off_b = static_cast<std::size_t>(tok_start) * row_b;
  const std::size_t len_b = static_cast<std::size_t>(tok_count) * row_b;
  auto* k_dev = reinterpret_cast<std::uint8_t*>(state.dmtp_full_k_ptr) + off_b;
  auto* v_dev = reinterpret_cast<std::uint8_t*>(state.dmtp_full_v_ptr) + off_b;
  const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  if (to_host) {
    CUDA_CHECK(cudaMemcpyAsync(hp, k_dev, len_b, kind, stream));
    hp += len_b;
    CUDA_CHECK(cudaMemcpyAsync(hp, v_dev, len_b, kind, stream));
    hp += len_b;
  } else {
    CUDA_CHECK(cudaMemcpyAsync(k_dev, hp, len_b, kind, stream));
    hp += len_b;
    CUDA_CHECK(cudaMemcpyAsync(v_dev, hp, len_b, kind, stream));
    hp += len_b;
  }
  if (state.dmtp_fp8 && state.dmtp_full_scales_ptr != nullptr) {
    const std::size_t sc_off = static_cast<std::size_t>(tok_start) * 4ull * sizeof(float);
    const std::size_t sc_len = static_cast<std::size_t>(tok_count) * 4ull * sizeof(float);
    auto* s_dev = reinterpret_cast<std::uint8_t*>(state.dmtp_full_scales_ptr) + sc_off;
    if (to_host) {
      CUDA_CHECK(cudaMemcpyAsync(hp, s_dev, sc_len, kind, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(s_dev, hp, sc_len, kind, stream));
    }
  }
}

std::size_t primary_kv_slice_bytes(const ModelConfig& cfg, const ModelState& state,
                                   std::int32_t tok_start, std::int32_t tok_count) noexcept {
  const std::int32_t idx_blk = cfg.has_qsa_indexer() ? cfg.indexer_block : 0;
  const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
  std::size_t total = 0;
  for (const auto& qs : state.qsa) {
    total += kernels::qsa_kv_slice_bytes(qs.kv, tok_start, tok_count, idx_blk, idx_dim,
                                         state.idx_format);
  }
  total += dmtp_full_kv_slice_bytes(state, tok_count);
  return total;
}

std::size_t primary_ephem_bytes(const ModelConfig& cfg, const ModelState& state) noexcept {
  const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
  std::size_t total = 0;
  for (const auto& qs : state.qsa) {
    total += kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
  }
  return total;
}

void copy_primary_kv_block(const ModelState& state, const ModelConfig& cfg, std::int32_t tok_start,
                           std::int32_t tok_count, std::uint8_t* hp, bool to_host,
                           cudaStream_t stream) {
  const std::int32_t idx_blk = cfg.has_qsa_indexer() ? cfg.indexer_block : 0;
  const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
  for (std::size_t qi = 0; qi < state.qsa.size(); ++qi) {
    const auto& qs = state.qsa[qi];
    if (state.slab) {
      state.slab->copy_logical_kv_slice(static_cast<std::int32_t>(qi), tok_start, tok_count, hp,
                                        to_host, stream);
      std::size_t kv_b = static_cast<std::size_t>(tok_count / 16) *
                         kernels::qsa_k4v4_tile_bytes(qs.kv.kv_heads, qs.kv.head_dim);
      if (tok_start == 0) {
        const std::size_t sink_slots =
            static_cast<std::size_t>(std::min(state.slab->slab_tokens(), 64)) * qs.kv.kv_heads;
        kv_b += sink_slots * static_cast<std::size_t>(qs.kv.head_dim) * 2ull * 2ull;
      }
      hp += kv_b;
      if (idx_blk > 0 && idx_dim > 0 && qs.idx_block_keys_ptr != nullptr) {
        const std::size_t off_b =
            kernels::qsa_indexer_block_bytes(tok_start / idx_blk, idx_dim, state.idx_format);
        const std::size_t len_b =
            kernels::qsa_indexer_block_bytes(tok_count / idx_blk, idx_dim, state.idx_format);
        auto* dev_p = static_cast<std::uint8_t*>(qs.idx_block_keys_ptr) + off_b;
        const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        if (to_host) {
          CUDA_CHECK(cudaMemcpyAsync(hp, dev_p, len_b, kind, stream));
        } else {
          CUDA_CHECK(cudaMemcpyAsync(dev_p, hp, len_b, kind, stream));
        }
        hp += len_b;
      }
    } else {
      const std::size_t nb = kernels::qsa_kv_slice_bytes(qs.kv, tok_start, tok_count, idx_blk,
                                                         idx_dim, state.idx_format);
      kernels::qsa_copy_kv_slice(qs.kv, qs.idx_block_keys_ptr, tok_start, tok_count, idx_blk,
                                 idx_dim, state.idx_format, hp, to_host, stream);
      hp += nb;
    }
  }
  if (state.has_dmtp_state()) {
    copy_dmtp_full_kv_slice(state, tok_start, tok_count, hp, to_host, stream);
  }
}

// Copies all mutable recurrent state (GDN + PLE + DFlash2 + QSA ephemeral rings) into one contiguous
// buffer (device `vram_stage` via D2D OR pinned host `snap_dst` via D2H) on `stream`.
void pack_recurrent_state(const ModelState& state, const ModelConfig& cfg, std::uint8_t* dst,
                          cudaMemcpyKind kind, cudaStream_t stream) {
  std::uint8_t* p = dst;
  for (const auto& g : state.gdn) {
    CUDA_CHECK(cudaMemcpyAsync(p, g.recurrent.p, g.recurrent.bytes, kind, stream));
    p += g.recurrent.bytes;
    CUDA_CHECK(cudaMemcpyAsync(p, g.conv.p, g.conv.bytes, kind, stream));
    p += g.conv.bytes;
  }
  for (const auto& ps : state.ple) {
    CUDA_CHECK(cudaMemcpyAsync(p, ps.conv_state.p, ps.conv_state.bytes, kind, stream));
    p += ps.conv_state.bytes;
  }
  for (std::size_t i = 0; i < state.dflash_k_ring.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(p, state.dflash_k_ring[i].p, state.dflash_k_ring[i].bytes, kind,
                               stream));
    p += state.dflash_k_ring[i].bytes;
    CUDA_CHECK(cudaMemcpyAsync(p, state.dflash_v_ring[i].p, state.dflash_v_ring[i].bytes, kind,
                               stream));
    p += state.dflash_v_ring[i].bytes;
  }
  for (std::size_t i = 0; i < state.dmtp_k_ring.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(p, state.dmtp_k_ring[i].p, state.dmtp_k_ring[i].bytes, kind, stream));
    p += state.dmtp_k_ring[i].bytes;
    CUDA_CHECK(cudaMemcpyAsync(p, state.dmtp_v_ring[i].p, state.dmtp_v_ring[i].bytes, kind, stream));
    p += state.dmtp_v_ring[i].bytes;
  }
  const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
  if (state.sidecar && kind == cudaMemcpyDeviceToHost) {
    state.sidecar->copy_ephemeral_all(p, /*to_host=*/true);
  } else if (!state.sidecar) {
    for (const auto& qs : state.qsa) {
      const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
      if (nb == 0) continue;
      if (kind == cudaMemcpyDeviceToHost) {
        kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, p, /*to_host=*/true, stream);
      } else {
        // D2D pack of K4V4 FP16 rings + idx_ring into VRAM staging buffer.
        std::uint8_t* ep = p;
        if (qs.kv.format == KvFormat::K4V4 && qs.kv.ring_k != nullptr && qs.kv.ring_v != nullptr) {
          const std::size_t rb = static_cast<std::size_t>(kernels::kQsaRingToks) * qs.kv.kv_heads *
                                 qs.kv.head_dim * 2ull;
          CUDA_CHECK(cudaMemcpyAsync(ep, qs.kv.ring_k, rb, cudaMemcpyDeviceToDevice, stream));
          ep += rb;
          CUDA_CHECK(cudaMemcpyAsync(ep, qs.kv.ring_v, rb, cudaMemcpyDeviceToDevice, stream));
          ep += rb;
        }
        if (qs.idx_ring.p != nullptr && idx_dim > 0) {
          const std::size_t ib = 16ull * static_cast<std::size_t>(idx_dim) * 2ull;
          CUDA_CHECK(cudaMemcpyAsync(ep, qs.idx_ring.p, ib, cudaMemcpyDeviceToDevice, stream));
        }
      }
      p += nb;
    }
  }
}

constexpr char kDiskMagic[8] = {'Q', 'W', 'K', 'V', 'C', '0', '0', '2'};
constexpr std::uint32_t kDiskVersion = 2;

struct DiskPrefixHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t num_blocks;
  std::uint32_t block_tokens;
  std::uint32_t ple_hist_count;
  std::uint64_t kv_slot_bytes;
  std::uint64_t snap_slot_bytes;
  Blake3Digest domain_seed;
  Blake3Digest snap_key;
  Blake3Digest header_crc;
};

Blake3Digest compute_disk_header_crc(const DiskPrefixHeader& hdr,
                                     std::span<const Blake3Digest> chain,
                                     std::span<const kernels::PleNgramHistory> hist) {
  const std::size_t hdr_pre = offsetof(DiskPrefixHeader, header_crc);
  const std::size_t chain_b = chain.size() * sizeof(Blake3Digest);
  const std::size_t hist_b = hist.size() * sizeof(kernels::PleNgramHistory);
  std::vector<std::uint8_t> buf;
  buf.reserve(hdr_pre + chain_b + hist_b);
  const auto* h_ptr = reinterpret_cast<const std::uint8_t*>(&hdr);
  buf.insert(buf.end(), h_ptr, h_ptr + hdr_pre);
  if (chain_b > 0) {
    const auto* c_ptr = reinterpret_cast<const std::uint8_t*>(chain.data());
    buf.insert(buf.end(), c_ptr, c_ptr + chain_b);
  }
  if (hist_b > 0) {
    const auto* p_ptr = reinterpret_cast<const std::uint8_t*>(hist.data());
    buf.insert(buf.end(), p_ptr, p_ptr + hist_b);
  }
  return blake3_hash(buf.data(), buf.size());
}

std::string hex16(const Blake3Digest& d) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 0; i < 8; ++i) {
    out[2 * i] = kHex[d[i] >> 4];
    out[2 * i + 1] = kHex[d[i] & 0xFu];
  }
  return out;
}

}  // namespace

Blake3Digest blake3_hash(const void* data, std::size_t len) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(data);
  if (len <= 1024) {
    return b3_chunk_output(p, len, 0).root_digest();
  }
  std::array<std::array<std::uint32_t, 8>, 54> cv_stack{};
  int stack_len = 0;
  std::uint64_t chunks = 0;
  std::size_t off = 0;
  while (len - off > 1024) {
    auto new_cv = b3_chunk_output(p + off, 1024, chunks).chaining_value();
    off += 1024;
    ++chunks;
    std::uint64_t total = chunks;
    while ((total & 1u) == 0u) {
      new_cv = b3_parent_output(cv_stack[--stack_len], new_cv).chaining_value();
      total >>= 1;
    }
    cv_stack[stack_len++] = new_cv;
  }
  B3Output out = b3_chunk_output(p + off, len - off, chunks);
  while (stack_len > 0) {
    out = b3_parent_output(cv_stack[--stack_len], out.chaining_value());
  }
  return out.root_digest();
}

PrefixRingCache::~PrefixRingCache() {
  try {
    flush_async();
  } catch (...) {
  }
  if (d2h_ready_ev_) cudaEventDestroy(d2h_ready_ev_);
  if (d2h_done_ev_) cudaEventDestroy(d2h_done_ev_);
  if (d2h_stream_) cudaStreamDestroy(d2h_stream_);
}

void PrefixRingCache::compute_layout_and_seed(const ModelConfig& cfg, const ModelState& state,
                                              KvFormat kv_fmt) {
  struct DomainKey {
    std::uint32_t magic = 0x51575043u;  // "QWPC"
    std::int32_t layers = 0;
    std::int32_t hidden = 0;
    std::int32_t kv_fmt_i = 0;
    std::int32_t idx_fmt_i = 0;
    std::int32_t is_slab = 0;
    std::int32_t loop_passes = 1;
    std::int32_t loop_start = -1;
    std::int32_t loop_end = -1;
    std::int32_t block_tokens = kBlockTokens;
    std::int32_t has_dflash = 0;
  } dk;
  dk.layers = cfg.layers;
  dk.hidden = cfg.hidden;
  dk.kv_fmt_i = static_cast<std::int32_t>(state.slab ? KvFormat::K4V4 : kv_fmt);
  dk.idx_fmt_i = static_cast<std::int32_t>(state.idx_format);
  dk.is_slab = state.slab ? 1 : 0;
  dk.loop_passes = state.loop_passes;
  dk.loop_start = state.loop_start;
  dk.loop_end = state.loop_end;
  dk.has_dflash = (state.dflash_k_ring.empty() ? 0 : 1) |
                  (state.has_dmtp_state() ? (state.dmtp_fp8 ? 6 : 2) : 0);
  base_domain_seed_ = blake3_hash(&dk, sizeof(dk));
  if (variant_tag_.empty()) {
    domain_seed_ = base_domain_seed_;
  } else {
    std::vector<std::uint8_t> buf(base_domain_seed_.size() + variant_tag_.size());
    std::memcpy(buf.data(), base_domain_seed_.data(), base_domain_seed_.size());
    std::memcpy(buf.data() + base_domain_seed_.size(), variant_tag_.data(), variant_tag_.size());
    domain_seed_ = blake3_hash(buf.data(), buf.size());
  }

  const std::size_t raw_kv =
      state.sidecar
          ? (state.sidecar->kv_slice_bytes_all(0, kBlockTokens) +
             dmtp_full_kv_slice_bytes(state, kBlockTokens))
          : primary_kv_slice_bytes(cfg, state, 0, kBlockTokens);
  kv_slot_bytes_ = align64(raw_kv);

  gdn_bytes_ = 0;
  for (const auto& g : state.gdn) gdn_bytes_ += g.recurrent.bytes + g.conv.bytes;
  ple_conv_bytes_ = 0;
  for (const auto& p : state.ple) ple_conv_bytes_ += p.conv_state.bytes;
  qsa_ephem_bytes_ = state.sidecar ? state.sidecar->ephemeral_bytes_all()
                                   : primary_ephem_bytes(cfg, state);
  dflash_bytes_ = 0;
  for (std::size_t i = 0; i < state.dflash_k_ring.size(); ++i) {
    dflash_bytes_ += state.dflash_k_ring[i].bytes + state.dflash_v_ring[i].bytes;
  }
  for (std::size_t i = 0; i < state.dmtp_k_ring.size(); ++i) {
    dflash_bytes_ += state.dmtp_k_ring[i].bytes + state.dmtp_v_ring[i].bytes;
  }
  snap_slot_bytes_ = align64(gdn_bytes_ + ple_conv_bytes_ + qsa_ephem_bytes_ + dflash_bytes_);
  layout_ready_ = (snap_slot_bytes_ > 0);
}

void PrefixRingCache::set_variant_tag(std::string_view tag) {
  if (variant_tag_ == tag) return;
  flush_async();
  variant_tag_.assign(tag.begin(), tag.end());
  if (!layout_ready_) return;
  if (variant_tag_.empty()) {
    domain_seed_ = base_domain_seed_;
  } else {
    std::vector<std::uint8_t> buf(base_domain_seed_.size() + variant_tag_.size());
    std::memcpy(buf.data(), base_domain_seed_.data(), base_domain_seed_.size());
    std::memcpy(buf.data() + base_domain_seed_.size(), variant_tag_.data(), variant_tag_.size());
    domain_seed_ = blake3_hash(buf.data(), buf.size());
  }
}

void PrefixRingCache::init(const ModelConfig& cfg, const ModelState& state, KvFormat kv_fmt,
                           std::size_t budget_bytes) {
  flush_async();
  enabled_ = false;
  kv_map_.clear();
  snap_map_.clear();
  kv_slots_.clear();
  snap_slots_.clear();
  vram_stage_ = DeviceBuffer{};
  if (budget_bytes < (64ull << 20)) return;

  compute_layout_and_seed(cfg, state, kv_fmt);
  if (!layout_ready_) return;

  // Partition budget: ~25% for KV chunks (shared across branches), ~75% for recurrent snapshots.
  std::size_t kv_budget = (kv_slot_bytes_ > 0) ? (budget_bytes / 4) : 0;
  std::size_t snap_budget = budget_bytes - kv_budget;
  std::size_t n_kv = (kv_slot_bytes_ > 0) ? (kv_budget / kv_slot_bytes_) : 0;
  std::size_t n_snap = snap_budget / snap_slot_bytes_;
  if (kv_slot_bytes_ > 0 && n_kv < 4 && budget_bytes >= kv_slot_bytes_ * 4 + snap_slot_bytes_) {
    n_kv = 4;
    n_snap = (budget_bytes - n_kv * kv_slot_bytes_) / snap_slot_bytes_;
  }
  if (n_snap == 0 || (kv_slot_bytes_ > 0 && n_kv == 0)) {
    spdlog::warn(
        "qwunner: prefix cache budget {:.2f} GiB too small (kv_slot={:.1f} MiB, snap_slot={:.1f} MiB); disabling",
        double(budget_bytes) / double(1ull << 30), double(kv_slot_bytes_) / double(1ull << 20),
        double(snap_slot_bytes_) / double(1ull << 20));
    return;
  }

  const std::size_t kv_pool_bytes = align64(n_kv * kv_slot_bytes_);
  const std::size_t snap_pool_bytes = align64(n_snap * snap_slot_bytes_);
  const std::size_t total_bytes = kv_pool_bytes + snap_pool_bytes;

  arena_ = HostRegion(total_bytes);
  const bool pinned = arena_.register_with_cuda();
  kv_base_ = reinterpret_cast<std::uint8_t*>(arena_.data());
  snap_base_ = kv_base_ + kv_pool_bytes;
  kv_slots_.assign(n_kv, KvSlotMeta{});
  snap_slots_.assign(n_snap, SnapSlotMeta{});
  enabled_ = true;

  // Allocate VRAM staging buffer + non-blocking D2H stream when headroom allows (zero prefill stall!).
  if (pinned && !state.sidecar && !state.slab && snap_slot_bytes_ > 0) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
        free_b > snap_slot_bytes_ + (256ull << 20)) {
      try {
        if (!d2h_stream_) {
          CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
          CUDA_CHECK(cudaEventCreateWithFlags(&d2h_ready_ev_, cudaEventDisableTiming));
          CUDA_CHECK(cudaEventCreateWithFlags(&d2h_done_ev_, cudaEventDisableTiming));
        }
        vram_stage_ = DeviceBuffer(snap_slot_bytes_);
      } catch (...) {
        vram_stage_ = DeviceBuffer{};
      }
    }
  }

  spdlog::info(
      "qwunner: BLAKE3 prefix ring cache ready ({:.2f} GiB {}, block={} tok, {} KV chunks [{:.1f} MiB/blk], {} recurrent snapshots [{:.1f} MiB/snap], async_d2h={})",
      double(arena_.size()) / double(1ull << 30),
      pinned ? "2MiB HugePages pinned" : "pageable fallback", kBlockTokens, n_kv,
      double(kv_slot_bytes_) / double(1ull << 20), n_snap,
      double(snap_slot_bytes_) / double(1ull << 20), vram_stage_.p ? "vram-staged" : "sync");
}

void PrefixRingCache::enable_disk_cache(const std::filesystem::path& dir, std::size_t max_bytes,
                                        const ModelConfig& cfg, const ModelState& state,
                                        KvFormat kv_fmt) {
  flush_async();
  disk_enabled_ = false;
  disk_entries_.clear();
  disk_map_.clear();
  disk_bytes_ = 0;
  disk_dir_ = dir;
  disk_max_bytes_ = max_bytes;
  if (dir.empty() || max_bytes == 0) return;

  if (!layout_ready_) compute_layout_and_seed(cfg, state, kv_fmt);
  if (!layout_ready_) return;

  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    spdlog::warn("qwunner: disk KV prefix cache disabled: cannot create {}: {}", dir.string(),
                 ec.message());
    return;
  }

  struct Loaded {
    DiskEntry entry;
    std::filesystem::file_time_type mtime;
  };
  std::vector<Loaded> loaded;

  for (const auto& dirent : std::filesystem::directory_iterator(dir, ec)) {
    if (!dirent.is_regular_file(ec)) continue;
    const std::filesystem::path p = dirent.path();
    const std::string fname = p.filename().string();
    if (fname.find(".qwkv.tmp") != std::string::npos) {
      std::filesystem::remove(p, ec);
      continue;
    }
    if (p.extension() != ".qwkv") continue;

    const std::uint64_t fsize = dirent.file_size(ec);
    if (ec || fsize < sizeof(DiskPrefixHeader)) continue;

    std::ifstream ifs(p, std::ios::binary);
    DiskPrefixHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
    if (std::memcmp(hdr.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 ||
        hdr.version != kDiskVersion || hdr.block_tokens != static_cast<std::uint32_t>(kBlockTokens) ||
        hdr.domain_seed != domain_seed_ || hdr.kv_slot_bytes != kv_slot_bytes_ ||
        hdr.snap_slot_bytes != snap_slot_bytes_ || hdr.num_blocks == 0 ||
        hdr.ple_hist_count != static_cast<std::uint32_t>(state.ple.size())) {
      continue;
    }

    const std::uint64_t chain_b = static_cast<std::uint64_t>(hdr.num_blocks) * sizeof(Blake3Digest);
    const std::uint64_t hist_b =
        static_cast<std::uint64_t>(hdr.ple_hist_count) * sizeof(kernels::PleNgramHistory);
    const std::uint64_t kv_b = static_cast<std::uint64_t>(hdr.num_blocks) * hdr.kv_slot_bytes;
    const std::uint64_t expect_size =
        sizeof(DiskPrefixHeader) + chain_b + hist_b + kv_b + hdr.snap_slot_bytes;
    if (fsize != expect_size) {
      spdlog::warn("qwunner: disk KV cache ignoring truncated file {}", fname);
      continue;
    }

    std::vector<Blake3Digest> chain(hdr.num_blocks);
    std::vector<kernels::PleNgramHistory> hist(hdr.ple_hist_count);
    if (!ifs.read(reinterpret_cast<char*>(chain.data()), static_cast<std::streamsize>(chain_b))) {
      continue;
    }
    if (hist_b > 0 &&
        !ifs.read(reinterpret_cast<char*>(hist.data()), static_cast<std::streamsize>(hist_b))) {
      continue;
    }
    if (chain.back() != hdr.snap_key ||
        compute_disk_header_crc(hdr, chain, hist) != hdr.header_crc) {
      spdlog::warn("qwunner: disk KV cache ignoring corrupted header {}", fname);
      continue;
    }

    DiskEntry de;
    de.id = next_disk_id_++;
    de.path = p;
    de.snap_key = hdr.snap_key;
    de.chain_keys = std::move(chain);
    de.num_blocks = static_cast<std::int32_t>(hdr.num_blocks);
    de.file_bytes = static_cast<std::size_t>(fsize);
    de.ple_hist = std::move(hist);
    const auto mtime = dirent.last_write_time(ec);
    loaded.push_back({std::move(de), mtime});
  }

  std::sort(loaded.begin(), loaded.end(),
            [](const Loaded& a, const Loaded& b) { return a.mtime < b.mtime; });
  for (auto& item : loaded) {
    if (disk_map_.find(item.entry.snap_key) != disk_map_.end()) continue;
    item.entry.lru = ++tick_;
    disk_bytes_ += item.entry.file_bytes;
    disk_map_[item.entry.snap_key] = item.entry.id;
    disk_entries_.push_back(std::move(item.entry));
  }

  while (!disk_entries_.empty() && disk_bytes_ > disk_max_bytes_) {
    auto victim = std::min_element(disk_entries_.begin(), disk_entries_.end(),
                                   [](const DiskEntry& a, const DiskEntry& b) {
                                     return a.lru < b.lru;
                                   });
    std::filesystem::remove(victim->path, ec);
    disk_map_.erase(victim->snap_key);
    disk_bytes_ -= victim->file_bytes;
    disk_entries_.erase(victim);
  }

  disk_enabled_ = true;
  spdlog::info("qwunner: disk KV prefix cache ready ({} entries, {:.1f} MiB / {:.1f} GiB cap in {})",
               disk_entries_.size(), double(disk_bytes_) / double(1ull << 20),
               double(disk_max_bytes_) / double(1ull << 30), disk_dir_.string());
}

void PrefixRingCache::sync_d2h_only() {
  if (!pending_async_) return;
  if (d2h_done_ev_) {
    CUDA_CHECK(cudaEventSynchronize(d2h_done_ev_));
  }
  pending_async_ = false;
}

void PrefixRingCache::flush_async() {
  sync_d2h_only();
  if (pending_disk_.active) {
    auto pd = std::move(pending_disk_);
    pending_disk_ = PendingDiskSave{};
    if (disk_enabled_ && enabled_ && pd.snap_slot >= 0 &&
        static_cast<std::size_t>(pd.snap_slot) < snap_slots_.size() &&
        snap_slots_[static_cast<std::size_t>(pd.snap_slot)].valid &&
        snap_slots_[static_cast<std::size_t>(pd.snap_slot)].key == pd.chain.back()) {
      std::vector<const std::uint8_t*> kv_ptrs;
      bool kv_ok = true;
      if (kv_slot_bytes_ > 0) {
        kv_ptrs.reserve(pd.kv_slots.size());
        for (std::size_t b = 0; b < pd.kv_slots.size(); ++b) {
          const int ks = pd.kv_slots[b];
          if (ks < 0 || static_cast<std::size_t>(ks) >= kv_slots_.size() ||
              !kv_slots_[static_cast<std::size_t>(ks)].valid ||
              kv_slots_[static_cast<std::size_t>(ks)].key != pd.chain[b]) {
            kv_ok = false;
            break;
          }
          kv_ptrs.push_back(kv_base_ + static_cast<std::size_t>(ks) * kv_slot_bytes_);
        }
      }
      if (kv_ok) {
        const std::uint8_t* sp =
            snap_base_ + static_cast<std::size_t>(pd.snap_slot) * snap_slot_bytes_;
        (void)persist_to_disk(pd.chain, kv_ptrs, sp, pd.ple_hist);
      }
    }
  }
}

bool PrefixRingCache::persist_to_disk(const std::vector<Blake3Digest>& chain,
                                      const std::vector<const std::uint8_t*>& kv_ptrs,
                                      const std::uint8_t* snap_ptr,
                                      const std::vector<kernels::PleNgramHistory>& ple_hist) {
  if (!disk_enabled_ || chain.empty() || snap_ptr == nullptr) return false;
  const Blake3Digest& snap_key = chain.back();
  if (auto it = disk_map_.find(snap_key); it != disk_map_.end()) {
    for (auto& e : disk_entries_) {
      if (e.id == it->second) {
        e.lru = ++tick_;
        break;
      }
    }
    return true;
  }

  const std::size_t num_blocks = chain.size();
  const std::size_t chain_b = num_blocks * sizeof(Blake3Digest);
  const std::size_t hist_b = ple_hist.size() * sizeof(kernels::PleNgramHistory);
  const std::size_t kv_b = num_blocks * kv_slot_bytes_;
  const std::size_t total_b = sizeof(DiskPrefixHeader) + chain_b + hist_b + kv_b + snap_slot_bytes_;
  if (total_b > disk_max_bytes_) return false;

  std::error_code ec;
  while (!disk_entries_.empty() && disk_bytes_ + total_b > disk_max_bytes_) {
    auto victim = std::min_element(disk_entries_.begin(), disk_entries_.end(),
                                   [](const DiskEntry& a, const DiskEntry& b) {
                                     return a.lru < b.lru;
                                   });
    std::filesystem::remove(victim->path, ec);
    disk_map_.erase(victim->snap_key);
    disk_bytes_ -= victim->file_bytes;
    disk_entries_.erase(victim);
  }

  DiskPrefixHeader hdr{};
  std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
  hdr.version = kDiskVersion;
  hdr.num_blocks = static_cast<std::uint32_t>(num_blocks);
  hdr.block_tokens = static_cast<std::uint32_t>(kBlockTokens);
  hdr.ple_hist_count = static_cast<std::uint32_t>(ple_hist.size());
  hdr.kv_slot_bytes = kv_slot_bytes_;
  hdr.snap_slot_bytes = snap_slot_bytes_;
  hdr.domain_seed = domain_seed_;
  hdr.snap_key = snap_key;
  hdr.header_crc = compute_disk_header_crc(hdr, chain, ple_hist);

  const std::string fname =
      hex16(domain_seed_) + "_" + hex16(snap_key) + "_b" + std::to_string(num_blocks) + ".qwkv";
  const std::filesystem::path final_path = disk_dir_ / fname;
  const std::filesystem::path tmp_path =
      disk_dir_ / (fname + ".tmp." + std::to_string(next_disk_id_));

  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(chain.data()), static_cast<std::streamsize>(chain_b));
    if (hist_b > 0) {
      ofs.write(reinterpret_cast<const char*>(ple_hist.data()),
                static_cast<std::streamsize>(hist_b));
    }
    if (kv_slot_bytes_ > 0) {
      for (std::size_t b = 0; b < num_blocks; ++b) {
        ofs.write(reinterpret_cast<const char*>(kv_ptrs[b]),
                  static_cast<std::streamsize>(kv_slot_bytes_));
      }
    }
    ofs.write(reinterpret_cast<const char*>(snap_ptr),
              static_cast<std::streamsize>(snap_slot_bytes_));
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      std::filesystem::remove(tmp_path, ec);
      return false;
    }
  }
  std::filesystem::rename(tmp_path, final_path, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }

  DiskEntry de;
  de.id = next_disk_id_++;
  de.path = final_path;
  de.snap_key = snap_key;
  de.chain_keys = chain;
  de.num_blocks = static_cast<std::int32_t>(num_blocks);
  de.file_bytes = total_b;
  de.lru = ++tick_;
  de.ple_hist = ple_hist;
  disk_bytes_ += total_b;
  disk_map_[snap_key] = de.id;
  disk_entries_.push_back(std::move(de));
  return true;
}

PrefixCacheStats PrefixRingCache::stats() const noexcept {
  PrefixCacheStats s;
  s.enabled = enabled_ || disk_enabled_;
  s.capacity_bytes = arena_.size();
  s.block_tokens = kBlockTokens;
  s.kv_chunks_used = static_cast<std::int32_t>(kv_map_.size());
  s.kv_chunks_cap = static_cast<std::int32_t>(kv_slots_.size());
  s.snapshots_used = static_cast<std::int32_t>(snap_map_.size());
  s.snapshots_cap = static_cast<std::int32_t>(snap_slots_.size());
  s.hits = hits_;
  s.misses = misses_;
  s.captures = captures_;
  s.tokens_restored = tokens_restored_;
  s.disk_entries = disk_entries_.size();
  s.disk_bytes = disk_bytes_;
  s.disk_hits = disk_hits_;
  return s;
}

std::vector<Blake3Digest> PrefixRingCache::compute_chain(
    std::span<const std::int32_t> tokens) const {
  const std::size_t n_blocks = tokens.size() / static_cast<std::size_t>(kBlockTokens);
  std::vector<Blake3Digest> chain;
  chain.reserve(n_blocks);
  if (n_blocks == 0) return chain;

  std::vector<std::uint8_t> buf(32 + sizeof(std::int32_t) +
                                static_cast<std::size_t>(kBlockTokens) * sizeof(std::int32_t));
  Blake3Digest prev = domain_seed_;
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const std::int32_t b_i32 = static_cast<std::int32_t>(b);
    std::memcpy(buf.data(), prev.data(), 32);
    std::memcpy(buf.data() + 32, &b_i32, sizeof(std::int32_t));
    std::memcpy(buf.data() + 32 + sizeof(std::int32_t),
                tokens.data() + b * static_cast<std::size_t>(kBlockTokens),
                static_cast<std::size_t>(kBlockTokens) * sizeof(std::int32_t));
    prev = blake3_hash(buf.data(), buf.size());
    chain.push_back(prev);
  }
  return chain;
}

std::int32_t PrefixRingCache::lookup_longest(std::span<const std::int32_t> prompt,
                                             std::vector<Blake3Digest>* out_chain) const {
  if (!enabled() || prompt.size() <= static_cast<std::size_t>(kBlockTokens)) return 0;
  // Leave at least 1 token so forward_step computes exact logits for the last prompt token!
  const auto prefix = prompt.subspan(0, prompt.size() - 1);
  auto chain = compute_chain(prefix);
  int best_block = -1;
  if (enabled_) {
    for (int b = 0; b < static_cast<int>(chain.size()); ++b) {
      if (kv_slot_bytes_ > 0 && kv_map_.find(chain[static_cast<std::size_t>(b)]) == kv_map_.end()) {
        break;
      }
      if (snap_map_.find(chain[static_cast<std::size_t>(b)]) != snap_map_.end()) {
        best_block = b;
      }
    }
  }
  if (disk_enabled_) {
    for (int b = static_cast<int>(chain.size()) - 1; b > best_block; --b) {
      if (disk_map_.find(chain[static_cast<std::size_t>(b)]) != disk_map_.end()) {
        best_block = b;
        break;
      }
    }
  }
  if (out_chain) *out_chain = std::move(chain);
  return (best_block >= 0) ? ((best_block + 1) * kBlockTokens) : 0;
}

int PrefixRingCache::alloc_kv_slot() {
  int victim = 0;
  std::uint64_t best_lru = UINT64_MAX;
  for (int i = 0; i < static_cast<int>(kv_slots_.size()); ++i) {
    if (!kv_slots_[static_cast<std::size_t>(i)].valid) return i;
    if (kv_slots_[static_cast<std::size_t>(i)].lru < best_lru) {
      best_lru = kv_slots_[static_cast<std::size_t>(i)].lru;
      victim = i;
    }
  }
  kv_map_.erase(kv_slots_[static_cast<std::size_t>(victim)].key);
  kv_slots_[static_cast<std::size_t>(victim)].valid = false;
  return victim;
}

int PrefixRingCache::alloc_snap_slot() {
  int victim = 0;
  std::uint64_t best_lru = UINT64_MAX;
  for (int i = 0; i < static_cast<int>(snap_slots_.size()); ++i) {
    if (!snap_slots_[static_cast<std::size_t>(i)].valid) return i;
    if (snap_slots_[static_cast<std::size_t>(i)].lru < best_lru) {
      best_lru = snap_slots_[static_cast<std::size_t>(i)].lru;
      victim = i;
    }
  }
  snap_map_.erase(snap_slots_[static_cast<std::size_t>(victim)].key);
  snap_slots_[static_cast<std::size_t>(victim)].valid = false;
  return victim;
}

void PrefixRingCache::capture_kv_block_locked(const Blake3Digest& key, std::int32_t block_idx,
                                              const ModelState& state, const ModelConfig& cfg,
                                              cudaStream_t stream) {
  if (kv_slot_bytes_ == 0) return;
  if (auto it = kv_map_.find(key); it != kv_map_.end()) {
    kv_slots_[static_cast<std::size_t>(it->second)].lru = ++tick_;
    return;
  }
  const int slot = alloc_kv_slot();
  std::uint8_t* dst = kv_base_ + static_cast<std::size_t>(slot) * kv_slot_bytes_;
  const std::int32_t tok_start = block_idx * kBlockTokens;
  if (state.sidecar) {
    state.sidecar->copy_kv_slice_all(tok_start, kBlockTokens, dst, /*to_host=*/true);
    if (state.has_dmtp_state()) {
      copy_dmtp_full_kv_slice(state, tok_start, kBlockTokens,
                              dst + state.sidecar->kv_slice_bytes_all(0, kBlockTokens),
                              /*to_host=*/true, stream);
    }
  } else {
    copy_primary_kv_block(state, cfg, tok_start, kBlockTokens, dst, /*to_host=*/true, stream);
  }
  auto& meta = kv_slots_[static_cast<std::size_t>(slot)];
  meta.valid = true;
  meta.key = key;
  meta.block_idx = block_idx;
  meta.lru = ++tick_;
  kv_map_[key] = slot;
}

void PrefixRingCache::capture_boundary(std::span<const std::int32_t> prefix_tokens,
                                       const ModelState& state, const ModelConfig& cfg,
                                       cudaStream_t stream) {
  if (!enabled() || prefix_tokens.empty() || (prefix_tokens.size() % kBlockTokens) != 0) return;
  const auto chain = compute_chain(prefix_tokens);
  const int last_b = static_cast<int>(chain.size()) - 1;
  if (last_b < 0) return;
  const Blake3Digest& snap_key = chain[static_cast<std::size_t>(last_b)];

  // Disk-only mode (when RAM ring is disabled with `--prefix-cache-gb 0 --kv-cache-dir ...`):
  if (!enabled_) {
    if (!disk_enabled_ || disk_map_.find(snap_key) != disk_map_.end()) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint8_t> kv_buf(chain.size() * kv_slot_bytes_);
    std::vector<const std::uint8_t*> kv_ptrs;
    if (kv_slot_bytes_ > 0) {
      kv_ptrs.reserve(chain.size());
      for (std::size_t b = 0; b < chain.size(); ++b) {
        std::uint8_t* dst = kv_buf.data() + b * kv_slot_bytes_;
        const std::int32_t tok_start = static_cast<std::int32_t>(b) * kBlockTokens;
        if (state.sidecar) {
          state.sidecar->copy_kv_slice_all(tok_start, kBlockTokens, dst, /*to_host=*/true);
          if (state.has_dmtp_state()) {
            copy_dmtp_full_kv_slice(state, tok_start, kBlockTokens,
                                    dst + state.sidecar->kv_slice_bytes_all(0, kBlockTokens),
                                    /*to_host=*/true, stream);
          }
        } else {
          copy_primary_kv_block(state, cfg, tok_start, kBlockTokens, dst, /*to_host=*/true, stream);
        }
        kv_ptrs.push_back(dst);
      }
    }
    std::vector<std::uint8_t> snap_buf(snap_slot_bytes_);
    pack_recurrent_state(state, cfg, snap_buf.data(), cudaMemcpyDeviceToHost, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<kernels::PleNgramHistory> hist;
    hist.reserve(state.ple.size());
    for (const auto& ps : state.ple) hist.push_back(ps.history);
    if (persist_to_disk(chain, kv_ptrs, snap_buf.data(), hist)) ++captures_;
    return;
  }

  // Wait for any previous async D2H + flush pending disk write before touching RAM ring slots.
  flush_async();

  // Check if everything in [0..last_b] + snapshot(last_b) is already resident in RAM ring.
  bool all_present = (snap_map_.find(snap_key) != snap_map_.end());
  if (all_present && kv_slot_bytes_ > 0) {
    for (int b = 0; b <= last_b; ++b) {
      if (kv_map_.find(chain[static_cast<std::size_t>(b)]) == kv_map_.end()) {
        all_present = false;
        break;
      }
    }
  }
  if (all_present) {
    std::vector<const std::uint8_t*> kv_ptrs;
    for (int b = 0; b <= last_b; ++b) {
      if (auto it = kv_map_.find(chain[static_cast<std::size_t>(b)]); it != kv_map_.end()) {
        kv_slots_[static_cast<std::size_t>(it->second)].lru = ++tick_;
        kv_ptrs.push_back(kv_base_ + static_cast<std::size_t>(it->second) * kv_slot_bytes_);
      }
    }
    const int ss = snap_map_[snap_key];
    snap_slots_[static_cast<std::size_t>(ss)].lru = ++tick_;
    if (disk_enabled_ && disk_map_.find(snap_key) == disk_map_.end()) {
      (void)persist_to_disk(chain, kv_ptrs, snap_base_ + static_cast<std::size_t>(ss) * snap_slot_bytes_,
                            snap_slots_[static_cast<std::size_t>(ss)].ple_hist);
    }
    return;
  }

  std::vector<kernels::PleNgramHistory> cur_hist;
  cur_hist.reserve(state.ple.size());
  for (const auto& ps : state.ple) cur_hist.push_back(ps.history);

  // Fast non-blocking VRAM-staged async D2H path (zero cudaStreamSynchronize on prefill stream!):
  if (vram_stage_.p != nullptr && d2h_stream_ != nullptr && !state.sidecar && !state.slab) {
    // 1. Copy mutable recurrent state D2D into vram_stage_ on main `stream` (~50 us at 1 TB/s).
    pack_recurrent_state(state, cfg, static_cast<std::uint8_t*>(vram_stage_.p),
                         cudaMemcpyDeviceToDevice, stream);
    CUDA_CHECK(cudaEventRecord(d2h_ready_ev_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, d2h_ready_ev_, 0));

    // 2. Asynchronously D2H any missing finalized KV blocks [0..last_b] on `d2h_stream_`.
    std::vector<int> kv_slot_ids;
    if (kv_slot_bytes_ > 0) {
      kv_slot_ids.reserve(chain.size());
      for (int b = 0; b <= last_b; ++b) {
        const Blake3Digest& kkey = chain[static_cast<std::size_t>(b)];
        if (auto it = kv_map_.find(kkey); it != kv_map_.end()) {
          kv_slots_[static_cast<std::size_t>(it->second)].lru = ++tick_;
          kv_slot_ids.push_back(it->second);
        } else {
          const int ks = alloc_kv_slot();
          std::uint8_t* dst = kv_base_ + static_cast<std::size_t>(ks) * kv_slot_bytes_;
          copy_primary_kv_block(state, cfg, b * kBlockTokens, kBlockTokens, dst, /*to_host=*/true,
                                d2h_stream_);
          auto& km = kv_slots_[static_cast<std::size_t>(ks)];
          km.valid = true;
          km.key = kkey;
          km.block_idx = b;
          km.lru = ++tick_;
          kv_map_[kkey] = ks;
          kv_slot_ids.push_back(ks);
        }
      }
    }

    // 3. Asynchronously D2H recurrent snapshot from `vram_stage_` -> pinned HugePage slot!
    int ss = -1;
    if (auto it = snap_map_.find(snap_key); it != snap_map_.end()) {
      ss = it->second;
      snap_slots_[static_cast<std::size_t>(ss)].lru = ++tick_;
    } else {
      ss = alloc_snap_slot();
      std::uint8_t* dst = snap_base_ + static_cast<std::size_t>(ss) * snap_slot_bytes_;
      CUDA_CHECK(cudaMemcpyAsync(dst, vram_stage_.p, snap_slot_bytes_, cudaMemcpyDeviceToHost,
                                 d2h_stream_));
      auto& sm = snap_slots_[static_cast<std::size_t>(ss)];
      sm.valid = true;
      sm.key = snap_key;
      sm.num_blocks = last_b + 1;
      sm.lru = ++tick_;
      sm.ple_hist = cur_hist;
      snap_map_[snap_key] = ss;
      ++captures_;
    }

    CUDA_CHECK(cudaEventRecord(d2h_done_ev_, d2h_stream_));
    pending_async_ = true;
    if (disk_enabled_ && disk_map_.find(snap_key) == disk_map_.end()) {
      pending_disk_ = PendingDiskSave{true, chain, ss, std::move(kv_slot_ids), std::move(cur_hist)};
    }
    return;
  }

  // Synchronous fallback (sidecar, tiered slab, or tight VRAM without vram_stage_).
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int b = 0; b <= last_b; ++b) {
    capture_kv_block_locked(chain[static_cast<std::size_t>(b)], b, state, cfg, stream);
  }
  int ss = -1;
  if (auto it = snap_map_.find(snap_key); it != snap_map_.end()) {
    ss = it->second;
    snap_slots_[static_cast<std::size_t>(ss)].lru = ++tick_;
    CUDA_CHECK(cudaStreamSynchronize(stream));
  } else {
    ss = alloc_snap_slot();
    std::uint8_t* dst = snap_base_ + static_cast<std::size_t>(ss) * snap_slot_bytes_;
    pack_recurrent_state(state, cfg, dst, cudaMemcpyDeviceToHost, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto& sm = snap_slots_[static_cast<std::size_t>(ss)];
    sm.valid = true;
    sm.key = snap_key;
    sm.num_blocks = last_b + 1;
    sm.lru = ++tick_;
    sm.ple_hist = cur_hist;
    snap_map_[snap_key] = ss;
    ++captures_;
  }
  if (disk_enabled_ && disk_map_.find(snap_key) == disk_map_.end()) {
    std::vector<const std::uint8_t*> kv_ptrs;
    if (kv_slot_bytes_ > 0) {
      kv_ptrs.reserve(chain.size());
      for (int b = 0; b <= last_b; ++b) {
        kv_ptrs.push_back(kv_base_ + static_cast<std::size_t>(kv_map_[chain[b]]) * kv_slot_bytes_);
      }
    }
    (void)persist_to_disk(chain, kv_ptrs, snap_base_ + static_cast<std::size_t>(ss) * snap_slot_bytes_,
                          cur_hist);
  }
}

std::int32_t PrefixRingCache::restore_from_disk(const std::vector<Blake3Digest>& chain,
                                                std::span<const std::int32_t> prompt,
                                                std::int32_t target_tokens, ModelState& state,
                                                const ModelConfig& cfg, cudaStream_t stream) {
  if (!disk_enabled_ || chain.empty()) return 0;
  const Blake3Digest& snap_key = chain.back();
  auto dit = disk_map_.find(snap_key);
  if (dit == disk_map_.end()) return 0;
  auto eit = std::find_if(disk_entries_.begin(), disk_entries_.end(),
                          [id = dit->second](const DiskEntry& e) { return e.id == id; });
  if (eit == disk_entries_.end()) return 0;

  std::ifstream ifs(eit->path, std::ios::binary);
  DiskPrefixHeader hdr{};
  if (!ifs || !ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) ||
      std::memcmp(hdr.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 ||
      hdr.domain_seed != domain_seed_ || hdr.snap_key != snap_key ||
      hdr.num_blocks != static_cast<std::uint32_t>(chain.size()) ||
      hdr.kv_slot_bytes != kv_slot_bytes_ || hdr.snap_slot_bytes != snap_slot_bytes_) {
    disk_bytes_ -= eit->file_bytes;
    disk_map_.erase(snap_key);
    disk_entries_.erase(eit);
    return 0;
  }
  const std::size_t chain_b = chain.size() * sizeof(Blake3Digest);
  const std::size_t hist_b = hdr.ple_hist_count * sizeof(kernels::PleNgramHistory);
  ifs.seekg(static_cast<std::streamoff>(chain_b + hist_b), std::ios::cur);

  const std::size_t num_blocks = chain.size();
  std::vector<std::uint8_t> kv_payload(num_blocks * kv_slot_bytes_);
  std::vector<std::uint8_t> snap_payload(snap_slot_bytes_);
  if (kv_slot_bytes_ > 0 &&
      !ifs.read(reinterpret_cast<char*>(kv_payload.data()),
                static_cast<std::streamsize>(kv_payload.size()))) {
    return 0;
  }
  if (!ifs.read(reinterpret_cast<char*>(snap_payload.data()),
                static_cast<std::streamsize>(snap_payload.size()))) {
    return 0;
  }
  eit->lru = ++tick_;

  // Populate RAM ring too when enabled, so subsequent turns hit pinned HugePages directly!
  if (enabled_) {
    if (kv_slot_bytes_ > 0) {
      for (std::size_t b = 0; b < num_blocks; ++b) {
        if (kv_map_.find(chain[b]) == kv_map_.end()) {
          const int ks = alloc_kv_slot();
          std::memcpy(kv_base_ + static_cast<std::size_t>(ks) * kv_slot_bytes_,
                      kv_payload.data() + b * kv_slot_bytes_, kv_slot_bytes_);
          auto& km = kv_slots_[static_cast<std::size_t>(ks)];
          km.valid = true;
          km.key = chain[b];
          km.block_idx = static_cast<std::int32_t>(b);
          km.lru = ++tick_;
          kv_map_[chain[b]] = ks;
        }
      }
    }
    if (snap_map_.find(snap_key) == snap_map_.end()) {
      const int ss = alloc_snap_slot();
      std::memcpy(snap_base_ + static_cast<std::size_t>(ss) * snap_slot_bytes_,
                  snap_payload.data(), snap_slot_bytes_);
      auto& sm = snap_slots_[static_cast<std::size_t>(ss)];
      sm.valid = true;
      sm.key = snap_key;
      sm.num_blocks = static_cast<std::int32_t>(num_blocks);
      sm.lru = ++tick_;
      sm.ple_hist = eit->ple_hist;
      snap_map_[snap_key] = ss;
    }
  }

  state.ensure_capacity(target_tokens);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::uint8_t* ephem_src = snap_payload.data() + gdn_bytes_ + ple_conv_bytes_ + dflash_bytes_;
  if (state.sidecar) {
    const std::size_t sc_b = state.sidecar->kv_slice_bytes_all(0, kBlockTokens);
    for (std::size_t b = 0; b < num_blocks; ++b) {
      state.sidecar->copy_kv_slice_all(static_cast<std::int32_t>(b) * kBlockTokens, kBlockTokens,
                                       kv_payload.data() + b * kv_slot_bytes_, /*to_host=*/false);
      if (state.has_dmtp_state()) {
        copy_dmtp_full_kv_slice(state, static_cast<std::int32_t>(b) * kBlockTokens, kBlockTokens,
                                kv_payload.data() + b * kv_slot_bytes_ + sc_b, /*to_host=*/false,
                                stream);
      }
    }
    if (qsa_ephem_bytes_ > 0) {
      state.sidecar->copy_ephemeral_all(const_cast<std::uint8_t*>(ephem_src), /*to_host=*/false);
    }
  } else if (kv_slot_bytes_ > 0) {
    const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
    for (std::size_t b = 0; b < num_blocks; ++b) {
      copy_primary_kv_block(state, cfg, static_cast<std::int32_t>(b) * kBlockTokens, kBlockTokens,
                            kv_payload.data() + b * kv_slot_bytes_, /*to_host=*/false, stream);
    }
    if (qsa_ephem_bytes_ > 0) {
      std::uint8_t* qp = const_cast<std::uint8_t*>(ephem_src);
      for (auto& qs : state.qsa) {
        const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
        kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, qp, /*to_host=*/false, stream);
        qp += nb;
      }
    }
  }

  const std::uint8_t* p = snap_payload.data();
  for (auto& g : state.gdn) {
    CUDA_CHECK(cudaMemcpyAsync(g.recurrent.p, p, g.recurrent.bytes, cudaMemcpyHostToDevice, stream));
    p += g.recurrent.bytes;
    CUDA_CHECK(cudaMemcpyAsync(g.conv.p, p, g.conv.bytes, cudaMemcpyHostToDevice, stream));
    p += g.conv.bytes;
  }
  for (std::size_t pi = 0; pi < state.ple.size(); ++pi) {
    CUDA_CHECK(cudaMemcpyAsync(state.ple[pi].conv_state.p, p, state.ple[pi].conv_state.bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.ple[pi].conv_state.bytes;
    if (pi < eit->ple_hist.size()) state.ple[pi].history = eit->ple_hist[pi];
  }
  for (std::size_t i = 0; i < state.dflash_k_ring.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(state.dflash_k_ring[i].p, p, state.dflash_k_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dflash_k_ring[i].bytes;
    CUDA_CHECK(cudaMemcpyAsync(state.dflash_v_ring[i].p, p, state.dflash_v_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dflash_v_ring[i].bytes;
  }
  for (std::size_t i = 0; i < state.dmtp_k_ring.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(state.dmtp_k_ring[i].p, p, state.dmtp_k_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dmtp_k_ring[i].bytes;
    CUDA_CHECK(cudaMemcpyAsync(state.dmtp_v_ring[i].p, p, state.dmtp_v_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dmtp_v_ring[i].bytes;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  state.pos = target_tokens;
  state.cached_tokens.assign(prompt.begin(), prompt.begin() + target_tokens);
  ++hits_;
  ++disk_hits_;
  tokens_restored_ += static_cast<std::uint64_t>(target_tokens);
  return target_tokens;
}

std::int32_t PrefixRingCache::restore_prefix(std::span<const std::int32_t> prompt,
                                             std::int32_t target_tokens, ModelState& state,
                                             const ModelConfig& cfg, cudaStream_t stream) {
  if (!enabled() || target_tokens <= 0 || (target_tokens % kBlockTokens) != 0 ||
      static_cast<std::size_t>(target_tokens) >= prompt.size()) {
    return 0;
  }
  flush_async();
  const int num_blocks = target_tokens / kBlockTokens;
  const auto chain = compute_chain(prompt.subspan(0, static_cast<std::size_t>(target_tokens)));
  if (static_cast<int>(chain.size()) != num_blocks) return 0;

  bool in_ram = enabled_;
  int snap_slot = -1;
  std::vector<int> kv_slot_ids;
  if (in_ram) {
    auto snap_it = snap_map_.find(chain[static_cast<std::size_t>(num_blocks - 1)]);
    if (snap_it == snap_map_.end()) {
      in_ram = false;
    } else {
      snap_slot = snap_it->second;
      if (kv_slot_bytes_ > 0) {
        kv_slot_ids.reserve(static_cast<std::size_t>(num_blocks));
        for (int b = 0; b < num_blocks; ++b) {
          auto it = kv_map_.find(chain[static_cast<std::size_t>(b)]);
          if (it == kv_map_.end()) {
            in_ram = false;
            break;
          }
          kv_slot_ids.push_back(it->second);
        }
      }
    }
  }
  if (!in_ram) {
    return restore_from_disk(chain, prompt, target_tokens, state, cfg, stream);
  }

  state.ensure_capacity(target_tokens);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  auto& sm = snap_slots_[static_cast<std::size_t>(snap_slot)];
  sm.lru = ++tick_;
  const std::uint8_t* snap_src =
      snap_base_ + static_cast<std::size_t>(snap_slot) * snap_slot_bytes_;
  const std::uint8_t* ephem_src = snap_src + gdn_bytes_ + ple_conv_bytes_ + dflash_bytes_;

  // Overlap sidecar GPU sidecar QSA H2D restore with primary GPU GDN+PLE+DFlash2 H2D restore!
  std::future<void> sc_fut;
  if (state.sidecar) {
    sc_fut = std::async(std::launch::async, [&]() {
      const std::size_t sc_b = state.sidecar->kv_slice_bytes_all(0, kBlockTokens);
      for (int b = 0; b < num_blocks; ++b) {
        const int kslot = kv_slot_ids[static_cast<std::size_t>(b)];
        std::uint8_t* src = kv_base_ + static_cast<std::size_t>(kslot) * kv_slot_bytes_;
        state.sidecar->copy_kv_slice_all(b * kBlockTokens, kBlockTokens, src, /*to_host=*/false);
      }
      if (qsa_ephem_bytes_ > 0) {
        state.sidecar->copy_ephemeral_all(const_cast<std::uint8_t*>(ephem_src), /*to_host=*/false);
      }
    });
    if (state.has_dmtp_state()) {
      const std::size_t sc_b = state.sidecar->kv_slice_bytes_all(0, kBlockTokens);
      for (int b = 0; b < num_blocks; ++b) {
        const int kslot = kv_slot_ids[static_cast<std::size_t>(b)];
        std::uint8_t* src = kv_base_ + static_cast<std::size_t>(kslot) * kv_slot_bytes_;
        copy_dmtp_full_kv_slice(state, b * kBlockTokens, kBlockTokens, src + sc_b,
                                /*to_host=*/false, stream);
      }
    }
  } else if (kv_slot_bytes_ > 0) {
    const std::int32_t idx_dim = cfg.has_qsa_indexer() ? cfg.indexer_head_dim : 0;
    for (int b = 0; b < num_blocks; ++b) {
      const int kslot = kv_slot_ids[static_cast<std::size_t>(b)];
      std::uint8_t* hp = kv_base_ + static_cast<std::size_t>(kslot) * kv_slot_bytes_;
      const std::int32_t tok_start = b * kBlockTokens;
      copy_primary_kv_block(state, cfg, tok_start, kBlockTokens, hp, /*to_host=*/false, stream);
    }
    if (qsa_ephem_bytes_ > 0) {
      std::uint8_t* qp = const_cast<std::uint8_t*>(ephem_src);
      for (auto& qs : state.qsa) {
        const std::size_t nb = kernels::qsa_ephemeral_bytes(qs.kv, idx_dim);
        kernels::qsa_copy_ephemeral(qs.kv, qs.idx_ring.p, idx_dim, qp, /*to_host=*/false, stream);
        qp += nb;
      }
    }
  }

  // Restore GDN + PLE + DFlash2 rings on primary GPU.
  const std::uint8_t* p = snap_src;
  for (auto& g : state.gdn) {
    CUDA_CHECK(cudaMemcpyAsync(g.recurrent.p, p, g.recurrent.bytes, cudaMemcpyHostToDevice, stream));
    p += g.recurrent.bytes;
    CUDA_CHECK(cudaMemcpyAsync(g.conv.p, p, g.conv.bytes, cudaMemcpyHostToDevice, stream));
    p += g.conv.bytes;
  }
  for (std::size_t pi = 0; pi < state.ple.size(); ++pi) {
    CUDA_CHECK(cudaMemcpyAsync(state.ple[pi].conv_state.p, p, state.ple[pi].conv_state.bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.ple[pi].conv_state.bytes;
    if (pi < sm.ple_hist.size()) state.ple[pi].history = sm.ple_hist[pi];
  }
  for (std::size_t i = 0; i < state.dflash_k_ring.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(state.dflash_k_ring[i].p, p, state.dflash_k_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dflash_k_ring[i].bytes;
    CUDA_CHECK(cudaMemcpyAsync(state.dflash_v_ring[i].p, p, state.dflash_v_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dflash_v_ring[i].bytes;
  }
  for (std::size_t i = 0; i < state.dmtp_k_ring.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(state.dmtp_k_ring[i].p, p, state.dmtp_k_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dmtp_k_ring[i].bytes;
    CUDA_CHECK(cudaMemcpyAsync(state.dmtp_v_ring[i].p, p, state.dmtp_v_ring[i].bytes,
                               cudaMemcpyHostToDevice, stream));
    p += state.dmtp_v_ring[i].bytes;
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (sc_fut.valid()) sc_fut.get();

  for (int kslot : kv_slot_ids) {
    kv_slots_[static_cast<std::size_t>(kslot)].lru = ++tick_;
  }
  state.pos = target_tokens;
  state.cached_tokens.assign(prompt.begin(), prompt.begin() + target_tokens);
  ++hits_;
  tokens_restored_ += static_cast<std::uint64_t>(target_tokens);
  return target_tokens;
}

}  // namespace qwunner::model
