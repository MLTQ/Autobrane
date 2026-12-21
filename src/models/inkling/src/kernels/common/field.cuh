// Shared fixed-memory Semantic Gravity Field metadata & logical-to-physical slot mapping for
// Inkling-2-Mini full-attention visits (NoPE keys + capped d<1024 relative bias + log_scaling).
//
// Physical KV cache layout per full-attention visit (BF16 [total_cap, HKV, HEAD_DIM]):
//   [0, anchor_cap)                     : Anchor (exact leading tokens, never merged/evicted)
//   [gist_base, gist_base + gist_cap)   : Gist Field (mass-weighted merged centroids per KV head; bias = log2(mass))
//   [recall_base, recall_base + rec_cap): Recalled Pool (rehydrated episodic statements for current turn)
//   [live_base, live_base + live_cap)   : Live Tail (exact recent >=1024 tokens + bridge/decode headroom)
//
// Logical key space u in [0, L_old) compacts away unused capacity so short prompts scan only active keys,
// while every gist/recalled entry uses sentinel kpos = kFieldFarPos (-2) so rel_proj bias is 0 (exact match
// to Inkling-2-Mini's full-KV behavior for all distances >= 1024).
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define INGINE_FIELD_HD __host__ __device__ __forceinline__
#else
#define INGINE_FIELD_HD inline
#endif

namespace ingine::kernels {

inline constexpr std::int32_t kFieldFarPos = -2;

struct alignas(16) FieldCtrl {
  std::int64_t live_pos0 = 0;    // true token position at slot live_base + 0
  std::int32_t anchor_len = 0;   // active anchor tokens in [0, anchor_cap]
  std::int32_t gist_len = 0;     // active gist wells per KV head in [0, gist_cap]
  std::int32_t recall_len = 0;   // active recalled tokens in [0, recall_cap]
  std::int32_t anchor_cap = 64;
  std::int32_t gist_cap = 2048;
  std::int32_t recall_cap = 512;
  std::int32_t live_cap = 2048;
  std::int32_t tau_cap = 1048576;  // cap effective position in log_scaling tau(p) (0 => uncapped)

  INGINE_FIELD_HD std::int32_t gist_base() const noexcept { return anchor_cap; }
  INGINE_FIELD_HD std::int32_t recall_base() const noexcept { return anchor_cap + gist_cap; }
  INGINE_FIELD_HD std::int32_t live_base() const noexcept {
    return anchor_cap + gist_cap + recall_cap;
  }
  INGINE_FIELD_HD std::int32_t total_cap() const noexcept {
    return anchor_cap + gist_cap + recall_cap + live_cap;
  }
  INGINE_FIELD_HD std::int32_t prefix_len() const noexcept {
    return anchor_len + gist_len + recall_len;
  }
};

struct FieldSlot {
  std::int32_t phys_slot;  // physical row index in [0, total_cap)
  std::int32_t kpos;       // true token position (>= 0) or kFieldFarPos (-2) for gist/recall
  std::int32_t gist_idx;   // [0, gist_cap) when gist well, else -1
};

INGINE_FIELD_HD FieldSlot field_map_key(const FieldCtrl& fc, std::int32_t u) noexcept {
  const std::int32_t n0 = fc.anchor_len;
  if (u < n0) return {u, u, -1};
  const std::int32_t n1 = n0 + fc.gist_len;
  if (u < n1) {
    const std::int32_t gi = u - n0;
    return {fc.gist_base() + gi, kFieldFarPos, gi};
  }
  const std::int32_t n2 = n1 + fc.recall_len;
  if (u < n2) {
    const std::int32_t ri = u - n1;
    return {fc.recall_base() + ri, kFieldFarPos, -1};
  }
  const std::int32_t li = u - n2;
  return {fc.live_base() + li, static_cast<std::int32_t>(fc.live_pos0 + li), -1};
}

#ifdef __CUDACC__
__device__ __forceinline__ FieldCtrl ld_field_ctrl(const FieldCtrl* p) {
  FieldCtrl fc;
  // Coherent global loads so CUDA graphs never reuse stale cached metadata after absorb/recall updates.
  long long lp0;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(lp0) : "l"(&p->live_pos0) : "memory");
  fc.live_pos0 = lp0;
  auto ld32 = [](const std::int32_t* q) {
    std::int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(q) : "memory");
    return v;
  };
  fc.anchor_len = ld32(&p->anchor_len);
  fc.gist_len = ld32(&p->gist_len);
  fc.recall_len = ld32(&p->recall_len);
  fc.anchor_cap = ld32(&p->anchor_cap);
  fc.gist_cap = ld32(&p->gist_cap);
  fc.recall_cap = ld32(&p->recall_cap);
  fc.live_cap = ld32(&p->live_cap);
  fc.tau_cap = ld32(&p->tau_cap);
  return fc;
}
#endif

}  // namespace ingine::kernels
