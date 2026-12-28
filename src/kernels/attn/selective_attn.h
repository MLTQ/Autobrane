#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace autobrane::kernels {

// Configuration for Selective Attention v2 (dyadic bounding-box tree + Q4 sub-block rerank +
// GQA shared & round-robin block selection + 3-bit cold KV + mass-weighted residual centroids +
// computable online KL certificate L_g = log(Z_g^+ / Z_hat_g)).
struct SelectiveAttnConfig {
  int n_q_heads = 32;
  int n_kv_heads = 2;
  int head_dim = 128;          // Even, multiple of 32 (64, 128, or 256)
  int max_ctx = 1048576;       // Maximum logical sequence length (elastic growth up to max_ctx)
  int initial_ctx = 8192;      // Initial capacity allocated on init (grows lazily by 2x up to max_ctx)

  // Partition & tree hyperparameters matching the Selective Attention v2 equations:
  int C = 64;                  // Cold chunk size (tokens per leaf node; currently fixed at 64)
  int S = 64;                  // Attention sink tokens [0, min(S, n))
  int W = 16;                  // Recent hot window in chunks of C (up to W*C = 1024 exact BF16 tokens)
  int B = 64;                  // Selection block size (64 or 16, dividing C)
  int r = 4;                   // Sub-blocks per block: (B, r) in {(64,16), (16,4), (64,4)}, a = B/r
  int J = 64;                  // Dyadic tree beam width per level (N_nodes <= 1 + 2*J*H)
  int k_s = 16;                // Shared GQA top blocks S
  int k_g = 4;                 // Per-head top blocks N_g merged via round-robin
  int P = 32;                  // Total selected cold blocks budget (|B| <= P <= J*C/B)
  int eta = 1;                 // eta_g in {0, 1}: 1 = include residual centroids R, 0 = pure sparse
  int rho = 1;                 // For RoPE: 1 = post-RoPE low-freq signatures, 0 = pre-RoPE
  float rope_theta = 0.0f;     // 0.0f => NoPE (R_p = I, Pi = I); >0 => RoPE inv_freq = theta^(-2m/d)
  float attn_scale = 0.0f;     // <=0 => 1/sqrt(head_dim); >0 => explicit logit scale (e.g. Muse qk_scale)

  // Storage placement:
  //   cold_on_host = false: cold 3-bit K/V payloads reside in GPU VRAM (fastest, ~1.8 GiB @ 1M Cascade).
  //   cold_on_host = true:  cold 3-bit K/V payloads reside in pinned zero-copy host RAM
  //                         (cudaHostAllocMapped), keeping GPU VRAM strictly to hot + tree + sigs
  //                         (~0.55 GiB @ 1M Cascade, ~1.2 GiB @ 1M Muse).
  bool cold_on_host = false;

  // Optional online KL certificate computation (L_g = log(Z_g^+ / Z_hat_g)).
  bool compute_cert = false;
};

struct SelectiveAttnStats {
  int num_tokens = 0;
  int num_cold_chunks = 0;
  int capacity_tokens = 0;
  std::size_t vram_bytes = 0;
  std::size_t host_bytes = 0;
  float last_max_kl_cert = 0.0f;   // max_g L_g from latest step (when compute_cert = true)
  float last_mean_kl_cert = 0.0f;  // mean_g L_g from latest step
};

// Reusable per-layer Selective Attention v2 KV cache & execution engine.
// Supports arbitrary NoPE or RoPE GQA layers, elastic capacity growth up to 1M+ tokens,
// O(1) prefix rollback inside the hot window, full cold truncation, and online KL certificates.
class SelectiveKvCache {
 public:
  SelectiveKvCache() = default;
  ~SelectiveKvCache();

  SelectiveKvCache(const SelectiveKvCache&) = delete;
  SelectiveKvCache& operator=(const SelectiveKvCache&) = delete;
  SelectiveKvCache(SelectiveKvCache&&) noexcept;
  SelectiveKvCache& operator=(SelectiveKvCache&&) noexcept;

  // Estimate memory footprint at a given logical token count (useful for ModelBackend::plan_budget).
  static void estimate_bytes(const SelectiveAttnConfig& cfg, int tokens,
                             std::size_t* out_vram_bytes, std::size_t* out_host_bytes);

  void init(const SelectiveAttnConfig& cfg, int device_id = -1);
  void release();
  void reset(cudaStream_t stream = nullptr);

  // Truncate logical sequence length to `new_len` (0 <= new_len <= num_tokens).
  // O(1) when new_len stays inside the live hot window; rebuilds tail tree levels if rolling
  // back past sealed cold chunks.
  void truncate(int new_len, cudaStream_t stream);

  // Ensure backing buffers can hold at least `needed_tokens` tokens (grows elastically by 2x
  // up to cfg_.max_ctx without losing existing KV state).
  void ensure_capacity(int needed_tokens, cudaStream_t stream);

  // Append K, V [T, n_kv_heads, head_dim] (BF16, pre-RoPE if rope_theta > 0) at [pos0, pos0 + T)
  // and compute causal Selective Attention for Q [T, n_q_heads, head_dim] -> Out [T, n_q_heads, head_dim].
  // If `pos0 < num_tokens_`, automatically truncates back to `pos0` first (prefix reuse safe).
  // Internally slices T > C into <= C chunks so the cold dyadic tree is always strictly causal.
  // Optional `d_kl_cert_out` [n_q_heads] receives L_g = log(Z_g^+ / Z_hat_g) for the final token t = pos0 + T - 1.
  void append_and_attend(
      const __nv_bfloat16* d_q,
      const __nv_bfloat16* d_k,
      const __nv_bfloat16* d_v,
      __nv_bfloat16* d_out,
      int T, int pos0,
      cudaStream_t stream,
      float* d_kl_cert_out = nullptr,
      float* d_z_hat_out = nullptr,
      float* d_z_plus_out = nullptr);

  // Append-only helper (e.g., if caller wants to populate KV without computing attention).
  void append_only(const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
                   int T, int pos0, cudaStream_t stream);

  // Attend-only helper for a single query token at logical position `q_pos` against current cache
  // (primarily for unit/oracle testing and external inspection).
  void attend_single(
      const __nv_bfloat16* d_q,
      __nv_bfloat16* d_out,
      int q_pos,
      cudaStream_t stream,
      float* d_kl_cert_out = nullptr,
      float* d_z_hat_out = nullptr,
      float* d_z_plus_out = nullptr);

  [[nodiscard]] const SelectiveAttnConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] int num_tokens() const noexcept { return num_tokens_; }
  [[nodiscard]] int num_cold_chunks() const noexcept { return num_cold_chunks_; }
  [[nodiscard]] int capacity_tokens() const noexcept { return cap_tokens_; }
  [[nodiscard]] std::size_t vram_bytes() const noexcept { return vram_bytes_; }
  [[nodiscard]] std::size_t host_bytes() const noexcept { return host_bytes_; }
  [[nodiscard]] SelectiveAttnStats stats() const noexcept;

  // Read back the latest device-side KL certificate [n_q_heads] synchronously (for tests/telemetry).
  std::vector<float> read_last_kl_certs(cudaStream_t stream) const;

  // Export dequantized post-RoPE K_j and quantized v_hat_j for all [0, num_tokens_) to host FP32
  // (used exclusively by unit/oracle tests to verify D_KL and output error theorems exactly!).
  void debug_export_quantized_kv(std::vector<float>& k_out, std::vector<float>& v_out,
                                 cudaStream_t stream) const;

 private:
  void allocate_for_chunks(int new_max_chunks, cudaStream_t stream);
  void seal_chunks(int m_start, int m_end, cudaStream_t stream);
  void update_tree_range(int m_start, int m_end, cudaStream_t stream);
  void run_single_slice(const __nv_bfloat16* d_q, const __nv_bfloat16* d_k,
                        const __nv_bfloat16* d_v, __nv_bfloat16* d_out,
                        int T, int pos0, cudaStream_t stream,
                        float* d_kl_cert_out, float* d_z_hat_out, float* d_z_plus_out);

  SelectiveAttnConfig cfg_{};
  int device_id_ = 0;
  bool initialized_ = false;

  int num_tokens_ = 0;
  int num_cold_chunks_ = 0;
  int cap_chunks_ = 0;
  int cap_tokens_ = 0;
  int max_levels_ = 0;         // Number of tree levels allocated (0..max_levels_-1)
  int hot_ring_cap_ = 0;       // (W + 2) * C
  int sigs_per_chunk_ = 0;     // C / (B / r)
  int blocks_per_chunk_ = 0;   // C / B
  int subblocks_per_block_ = 0;// r
  int subblock_len_ = 0;       // a = B / r

  std::size_t vram_bytes_ = 0;
  std::size_t host_bytes_ = 0;

  // Level offsets into flat tree node arrays (host + device copy)
  std::vector<int> level_offsets_;
  int total_tree_nodes_ = 0;

  // --- Hot BF16 Buffers (always GPU VRAM) ---
  __nv_bfloat16* d_sink_k_ = nullptr;   // [S, n_kv_heads, d]
  __nv_bfloat16* d_sink_v_ = nullptr;   // [S, n_kv_heads, d]
  __nv_bfloat16* d_ring_k_ = nullptr;   // [hot_ring_cap_, n_kv_heads, d]
  __nv_bfloat16* d_ring_v_ = nullptr;   // [hot_ring_cap_, n_kv_heads, d]

  // --- Cold 3-bit Bitplane KV Buffers (GPU VRAM or pinned zero-copy Host RAM) ---
  // Each 32-dim group packs into 3 uint32_t bitplanes (b0, b1, b2) = 12 B -> 48 B for d=128.
  uint32_t* cold_k_q3_ = nullptr;       // [cap_chunks * C, n_kv_heads, (d/32) * 3]
  __half*   cold_k_lo_ = nullptr;       // [cap_chunks, n_kv_heads, d] (per-channel per chunk)
  __half*   cold_k_step_ = nullptr;     // [cap_chunks, n_kv_heads, d]

  uint32_t* cold_v_q3_ = nullptr;       // [cap_chunks * C, n_kv_heads, (d/32) * 3]
  __half*   cold_v_lo_ = nullptr;       // [cap_chunks * C, n_kv_heads, d/32] (group-32 per token)
  __half*   cold_v_step_ = nullptr;     // [cap_chunks * C, n_kv_heads, d/32]

  // --- Dyadic Segment Tree (always GPU VRAM) ---
  // Indexed by [level_offsets_[lvl] + idx, n_kv_heads, d]
  __half*  d_tree_box_lo_ = nullptr;    // Outward-rounded lower bound (__float2half_rd)
  __half*  d_tree_box_hi_ = nullptr;    // Outward-rounded upper bound (__float2half_ru)
  float*   d_tree_mean_k_ = nullptr;    // Exact FP32 post-RoPE mean K_D
  float*   d_tree_mean_v_ = nullptr;    // Exact FP32 mean v_hat_D
  int32_t* d_tree_count_ = nullptr;     // [total_tree_nodes_] token count |A|

  // --- Q4 Sub-block Signatures (always GPU VRAM) ---
  // Indexed by [chunk * sigs_per_chunk + sub, n_kv_heads, ...]
  uint8_t* d_sig_q4_ = nullptr;         // [cap_chunks * sigs_per_chunk, n_kv_heads, d/2]
  __half*  d_sig_lo_ = nullptr;         // [cap_chunks * sigs_per_chunk, n_kv_heads]
  __half*  d_sig_step_ = nullptr;       // [cap_chunks * sigs_per_chunk, n_kv_heads]

  // --- RoPE / Low-Freq Projection Mask (GPU VRAM) ---
  float*   d_rope_inv_freq_ = nullptr;  // [d/2]
  uint8_t* d_pi_mask_ = nullptr;        // [d/2] (1 if m in J else 0)

  // --- Static Per-Step Routing & Attention Scratch (GPU VRAM, tiny & O(1)) ---
  int32_t* d_level_offsets_ = nullptr;  // [max_levels_ + 1]
  int32_t* d_sel_blocks_ = nullptr;     // [C, n_kv_heads, P] selected global block indices
  int32_t* d_sel_count_ = nullptr;      // [C, n_kv_heads] |B| <= P
  // Residual nodes: node_id >= 0 => tree node flat index; plus partial leaf mask (4-bit for B=16)
  int32_t* d_res_nodes_ = nullptr;      // [C, n_kv_heads, max_res_nodes_]
  uint8_t* d_res_mask_ = nullptr;       // [C, n_kv_heads, max_res_nodes_] (0xFF = full node, else 4-bit keep mask)
  int32_t* d_res_count_ = nullptr;      // [C, n_kv_heads] |R|
  int      max_res_nodes_ = 0;

  // Split-K scratch for T=1 high-occupancy decode
  float*   d_split_m_ = nullptr;        // [n_q_heads, kMaxSplitK]
  float*   d_split_l_ = nullptr;        // [n_q_heads, kMaxSplitK]
  float*   d_split_o_ = nullptr;        // [n_q_heads, kMaxSplitK, d]
  float*   d_split_zplus_ = nullptr;    // [n_q_heads, kMaxSplitK]

  // Latest per-head KL certificate [n_q_heads]
  float*   d_last_kl_ = nullptr;
};

}  // namespace autobrane::kernels
