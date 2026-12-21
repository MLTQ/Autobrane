// Shared device-resident tree plan and acceptance result for adaptive Markov tree speculation.
// Included by draft, attn, dense, moe, sidecar, and model.
#pragma once

#include <cstdint>

namespace ingine::kernels {

inline constexpr int TREE_MAX_M = 8;
inline constexpr int TREE_MAX_WIDTHS = 6;

// 52-byte POD describing a rooted speculative tree of up to 8 nodes (root 0 = anchor).
// Invariants:
//   - parent[0] = -1, parent[r] in [0, r-1] for r in [1, m-1] (topological order).
//   - depth[0] = 0, depth[r] = depth[parent[r]] + 1 in [1, 7].
//   - conv_src[r][0..2] index into ext[0..2=conv_state, 3..10=x[0..7]] for lags 3, 2, 1 (oldest -> parent).
//   - anc_mask[r] has bit k set iff node k is an ancestor of node r (including k == r).
struct TreePlan {
  std::int8_t parent[TREE_MAX_M];
  std::int8_t depth[TREE_MAX_M];
  std::int8_t conv_src[TREE_MAX_M][3];
  std::uint8_t anc_mask[TREE_MAX_M];
  std::int32_t m;
};

struct TreeAcceptResult {
  std::int32_t accepted;                // accepted draft count (0..7); commit = accepted + 1
  std::int32_t next;                    // bonus/fallback token (written by greedy accept)
  std::int32_t last_node;               // node index of path[accepted]
  std::int32_t path[TREE_MAX_M];        // path[0] = 0, path[1..accepted] = accepted node indices (strictly increasing)
  std::int32_t tokens[TREE_MAX_M];      // tokens[0..accepted-1] = accepted draft token ids
};

#ifdef __CUDACC__
// Keeps small float ext[N] arrays in registers instead of spilling to local memory when indexing dynamically.
template <int N>
__device__ __forceinline__ float pick_reg(const float (&ext)[N], int idx) {
  float v = ext[0];
#pragma unroll
  for (int k = 1; k < N; ++k) {
    if (idx == k) v = ext[k];
  }
  return v;
}
#endif

}  // namespace ingine::kernels
