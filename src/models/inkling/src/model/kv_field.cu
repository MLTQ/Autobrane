#include "model/kv_field.h"

#include "core/device.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ingine::model {
namespace {

constexpr int D = HEAD_DIM;  // 128
constexpr int HKV = KV_HEADS;
constexpr int kThreads = 256;

void check_cublas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed (cuBLAS status " + std::to_string(int(st)) + ")");
}

std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

int next_pow2(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

// --------------------------------------------------------------------------------------- GPU kernels

// Copies `count` rows [src_slot, src_slot + count) -> [dst_slot, dst_slot + count) in a BF16 [cap, HKV, D] visit.
// Requires non-overlapping [src_slot, src_slot+count) and [dst_slot, dst_slot+count).
__global__ void copy_bf16_rows_kernel(const uint4* __restrict__ src_k, const uint4* __restrict__ src_v,
                                      uint4* __restrict__ dst_k, uint4* __restrict__ dst_v, int src_slot, int dst_slot,
                                      int count) {
  constexpr int kRowVec16 = (HKV * D * 2) / 16;  // 128 uint4 per token row
  const int r = blockIdx.x;
  const int c = threadIdx.x;
  if (r < count && c < kRowVec16) {
    dst_k[std::size_t(dst_slot + r) * kRowVec16 + c] = src_k[std::size_t(src_slot + r) * kRowVec16 + c];
    dst_v[std::size_t(dst_slot + r) * kRowVec16 + c] = src_v[std::size_t(src_slot + r) * kRowVec16 + c];
  }
}

// Lossless absorb when gist_len + count <= gist_cap: copies `count` rows from live tail BF16 into
// gist FP32 masters, gist BF16 cache slots, and initializes mass=1, bias=0, pos=pos0+r.
__global__ void absorb_lossless_kernel(const __nv_bfloat16* __restrict__ k_visit,
                                       const __nv_bfloat16* __restrict__ v_visit, __nv_bfloat16* __restrict__ k_out,
                                       __nv_bfloat16* __restrict__ v_out, float* __restrict__ gist_k_f32,
                                       float* __restrict__ gist_v_f32, float* __restrict__ gist_mass,
                                       float* __restrict__ gist_bias, float* __restrict__ gist_pos, int live_src_slot,
                                       int gist_base, int gist_len, int gist_cap, int pos0, int count) {
  const int r = blockIdx.x;  // 0..count-1
  const int g = blockIdx.y;  // 0..HKV-1
  const int d = threadIdx.x; // 0..D-1
  if (r >= count || g >= HKV || d >= D) return;
  const int dst_g = gist_len + r;
  const std::size_t src_off = (std::size_t(live_src_slot + r) * HKV + g) * D + d;
  const std::size_t dst_kv_off = (std::size_t(gist_base + dst_g) * HKV + g) * D + d;
  const std::size_t dst_f32_off = (std::size_t(g) * gist_cap + dst_g) * D + d;
  const __nv_bfloat16 kb = k_visit[src_off];
  const __nv_bfloat16 vb = v_visit[src_off];
  k_out[dst_kv_off] = kb;
  v_out[dst_kv_off] = vb;
  gist_k_f32[dst_f32_off] = __bfloat162float(kb);
  gist_v_f32[dst_f32_off] = __bfloat162float(vb);
  if (d == 0) {
    const std::size_t moff = std::size_t(g) * gist_cap + dst_g;
    gist_mass[moff] = 1.0f;
    gist_bias[moff] = 0.0f;
    gist_pos[moff] = float(pos0 + r);
  }
}

// Loads existing `gist_len` FP32 wells + `incoming_n` BF16 live rows into contiguous single-head pool [0, N).
__global__ void load_head_pool_kernel(const float* __restrict__ gist_k_f32, const float* __restrict__ gist_v_f32,
                                      const float* __restrict__ gist_mass, const float* __restrict__ gist_pos,
                                      const __nv_bfloat16* __restrict__ k_visit,
                                      const __nv_bfloat16* __restrict__ v_visit, int g, int gist_len, int gist_cap,
                                      int incoming_n, int live_src_slot, int incoming_pos0, float* __restrict__ pool_k,
                                      float* __restrict__ pool_v, float* __restrict__ pool_mass,
                                      float* __restrict__ pool_pos, std::uint8_t* __restrict__ pool_alive) {
  const int i = blockIdx.x;
  const int d = threadIdx.x;
  const int N = gist_len + incoming_n;
  if (i >= N || d >= D) return;
  if (i < gist_len) {
    const std::size_t src = (std::size_t(g) * gist_cap + i) * D + d;
    pool_k[std::size_t(i) * D + d] = gist_k_f32[src];
    pool_v[std::size_t(i) * D + d] = gist_v_f32[src];
    if (d == 0) {
      pool_mass[i] = gist_mass[std::size_t(g) * gist_cap + i];
      pool_pos[i] = gist_pos[std::size_t(g) * gist_cap + i];
      pool_alive[i] = 1;
    }
  } else {
    const int r = i - gist_len;
    const std::size_t src = (std::size_t(live_src_slot + r) * HKV + g) * D + d;
    pool_k[std::size_t(i) * D + d] = __bfloat162float(k_visit[src]);
    pool_v[std::size_t(i) * D + d] = __bfloat162float(v_visit[src]);
    if (d == 0) {
      pool_mass[i] = 1.0f;
      pool_pos[i] = float(incoming_pos0 + r);
      pool_alive[i] = 1;
    }
  }
}

// Computes pool_norm[i] = ||k_i||^2 + val_weight * ||v_i||^2 for every pool row i in [0, N).
__global__ void compute_pool_norms_kernel(const float* __restrict__ pool_k, const float* __restrict__ pool_v,
                                          const std::uint8_t* __restrict__ pool_alive, int N, float val_weight,
                                          float* __restrict__ pool_norm) {
  const int i = blockIdx.x;
  const int d = threadIdx.x;  // 0..127 (4 warps)
  if (i >= N) return;
  if (!pool_alive[i]) {
    if (d == 0) pool_norm[i] = 0.0f;
    return;
  }
  const float kv = pool_k[std::size_t(i) * D + d];
  const float vv = pool_v[std::size_t(i) * D + d];
  float s = kv * kv + val_weight * (vv * vv);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float wsum[4];
  if ((d & 31) == 0) wsum[d >> 5] = s;
  __syncthreads();
  if (d == 0) pool_norm[i] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
}

// For every alive well i in [0, N), finds the minimum Ward-cost partner j != i across all alive j in [0, N).
// dist_mat[i * stride + j] holds -2 * (k_i . k_j) - 2 * val_weight * (v_i . v_j).
__global__ void find_best_partner_kernel(const float* __restrict__ dist_mat, const float* __restrict__ pool_norm,
                                         const float* __restrict__ pool_mass, const float* __restrict__ pool_pos,
                                         const std::uint8_t* __restrict__ pool_alive, int N, int stride,
                                         float recency_protect, float inv_cur_pos, int* __restrict__ best_j,
                                         float* __restrict__ best_cost) {
  const int i = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  if (i >= N) return;
  if (!pool_alive[i]) {
    if (tid == 0) {
      best_j[i] = -1;
      best_cost[i] = FLT_MAX;
    }
    return;
  }
  const float ni = pool_norm[i];
  const float mi = pool_mass[i];
  const float pi = pool_pos[i];
  const float* row = dist_mat + std::size_t(i) * stride;

  float my_cost = FLT_MAX;
  int my_j = -1;
  for (int j = tid; j < N; j += blockDim.x) {
    if (j == i || !pool_alive[j]) continue;
    const float d2 = fmaxf(0.0f, ni + pool_norm[j] + row[j]);
    const float mj = pool_mass[j];
    const float ward = (mi * mj) / (mi + mj);
    const float rec = 1.0f + recency_protect * fminf(1.0f, fmaxf(pi, pool_pos[j]) * inv_cur_pos);
    const float c = ward * d2 * rec;
    if (c < my_cost || (c == my_cost && (my_j < 0 || j < my_j))) {
      my_cost = c;
      my_j = j;
    }
  }

  // Warp reduction
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float oc = __shfl_xor_sync(0xffffffffu, my_cost, o);
    const int oj = __shfl_xor_sync(0xffffffffu, my_j, o);
    if (oc < my_cost || (oc == my_cost && oj >= 0 && (my_j < 0 || oj < my_j))) {
      my_cost = oc;
      my_j = oj;
    }
  }
  __shared__ float sc[4];
  __shared__ int sj[4];
  if ((tid & 31) == 0) {
    sc[tid >> 5] = my_cost;
    sj[tid >> 5] = my_j;
  }
  __syncthreads();
  if (tid == 0) {
    float bc = sc[0];
    int bj = sj[0];
    for (int w = 1; w < 4; ++w) {
      if (sc[w] < bc || (sc[w] == bc && sj[w] >= 0 && (bj < 0 || sj[w] < bj))) {
        bc = sc[w];
        bj = sj[w];
      }
    }
    best_cost[i] = bc;
    best_j[i] = bj;
  }
}

__device__ __forceinline__ int uf_find(int* parent, int x) {
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

// Single-CTA bitonic sort + fan-in-capped union-find merge selection.
// Guarantees deterministic lowest-Ward-cost merges with exact target count control.
__global__ void select_merges_kernel(const int* __restrict__ best_j, const float* __restrict__ best_cost,
                                     const float* __restrict__ pool_mass, const std::uint8_t* __restrict__ pool_alive,
                                     int N, int P2, int merges_already_done, int target_merges, int max_fan_in,
                                     float* __restrict__ sort_cost, int* __restrict__ sort_idx,
                                     int* __restrict__ parent, int* __restrict__ group_adds,
                                     int* __restrict__ head_child, int* __restrict__ next_child,
                                     volatile int* merges_out) {
  const int tid = threadIdx.x;
  for (int i = tid; i < P2; i += blockDim.x) {
    if (i < N && pool_alive[i] && best_j[i] >= 0) {
      sort_cost[i] = best_cost[i];
      sort_idx[i] = i;
    } else {
      sort_cost[i] = FLT_MAX;
      sort_idx[i] = -1;
    }
  }
  for (int i = tid; i < N; i += blockDim.x) {
    parent[i] = i;
    group_adds[i] = 0;
    head_child[i] = -1;
    next_child[i] = -1;
  }
  __syncthreads();

  // Parallel bitonic sort over [0, P2) ascending by (cost, idx)
  for (int k = 2; k <= P2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = tid; idx < P2; idx += blockDim.x) {
        const int ixj = idx ^ j;
        if (ixj > idx) {
          const bool asc = ((idx & k) == 0);
          const float ci = sort_cost[idx];
          const float cj = sort_cost[ixj];
          const int ii = sort_idx[idx];
          const int ij = sort_idx[ixj];
          const bool do_swap =
              asc ? (ci > cj || (ci == cj && ii > ij)) : (ci < cj || (ci == cj && ii < ij));
          if (do_swap) {
            sort_cost[idx] = cj;
            sort_cost[ixj] = ci;
            sort_idx[idx] = ij;
            sort_idx[ixj] = ii;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    const int need = target_merges - merges_already_done;
    int added = 0;
    float deferred_cost_cap = FLT_MAX;
    for (int s = 0; s < N && added < need; ++s) {
      const int u = sort_idx[s];
      if (u < 0) break;
      const float c = sort_cost[s];
      // Never accept an edge substantially costlier than a real edge we deferred due to max_fan_in;
      // deferring stops outliers from being merged before cheaper clusters finish in the next round.
      if (c > deferred_cost_cap) break;
      const int v = best_j[u];
      if (v < 0 || !pool_alive[u] || !pool_alive[v]) continue;
      const int ru = uf_find(parent, u);
      const int rv = uf_find(parent, v);
      if (ru == rv) continue;
      const float mru = pool_mass[ru];
      const float mrv = pool_mass[rv];
      const int root = (mru > mrv || (mru == mrv && ru < rv)) ? ru : rv;
      const int ch = (root == ru) ? rv : ru;
      if (c > 1e-6f && group_adds[root] + 1 + group_adds[ch] > max_fan_in) {
        deferred_cost_cap = fminf(deferred_cost_cap, c * 2.0f);
        continue;
      }
      parent[ch] = root;
      group_adds[root] += 1 + group_adds[ch];
      ++added;
    }
    // Materialize flat root -> child linked lists for parallel centroid accumulation
    for (int i = 0; i < N; ++i) {
      if (!pool_alive[i]) continue;
      const int r = uf_find(parent, i);
      if (r != i) {
        next_child[i] = head_child[r];
        head_child[r] = i;
      }
    }
    merges_out[0] = added;
    merges_out[1] = merges_already_done + added;
  }
}

// Accumulates exact FP32 mass-weighted centroids for every root that absorbed >=1 child.
__global__ void apply_merges_kernel(float* __restrict__ pool_k, float* __restrict__ pool_v,
                                    float* __restrict__ pool_mass, float* __restrict__ pool_pos,
                                    std::uint8_t* __restrict__ pool_alive, const int* __restrict__ head_child,
                                    const int* __restrict__ next_child, int N) {
  const int r = blockIdx.x;
  const int d = threadIdx.x;  // 0..127
  if (r >= N || d >= D) return;
  if (!pool_alive[r]) return;
  const int first_c = head_child[r];
  if (first_c < 0) return;

  float m_acc = pool_mass[r];
  float k_acc = m_acc * pool_k[std::size_t(r) * D + d];
  float v_acc = m_acc * pool_v[std::size_t(r) * D + d];
  float p_acc = m_acc * pool_pos[r];
  for (int c = first_c; c != -1; c = next_child[c]) {
    const float mc = pool_mass[c];
    m_acc += mc;
    k_acc += mc * pool_k[std::size_t(c) * D + d];
    v_acc += mc * pool_v[std::size_t(c) * D + d];
    p_acc += mc * pool_pos[c];
    if (d == 0) pool_alive[c] = 0;
  }
  const float inv_m = 1.0f / m_acc;
  pool_k[std::size_t(r) * D + d] = k_acc * inv_m;
  pool_v[std::size_t(r) * D + d] = v_acc * inv_m;
  if (d == 0) {
    pool_mass[r] = m_acc;
    pool_pos[r] = p_acc * inv_m;
  }
}

// Prefix-scans alive flags into destination indices [0..gist_cap-1].
__global__ void build_compact_map_kernel(const std::uint8_t* __restrict__ pool_alive, int N,
                                         int* __restrict__ alive_dst) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int out = 0;
  for (int i = 0; i < N; ++i) {
    if (pool_alive[i]) alive_dst[i] = out++;
    else alive_dst[i] = -1;
  }
}

// Compacts surviving wells into FP32 masters, log2(mass) bias table, and BF16 full KV cache slots.
__global__ void compact_head_gist_kernel(const float* __restrict__ pool_k, const float* __restrict__ pool_v,
                                         const float* __restrict__ pool_mass, const float* __restrict__ pool_pos,
                                         const int* __restrict__ alive_dst, int N, int g, int gist_base, int gist_cap,
                                         float* __restrict__ gist_k_f32, float* __restrict__ gist_v_f32,
                                         float* __restrict__ gist_mass, float* __restrict__ gist_bias,
                                         float* __restrict__ gist_pos, __nv_bfloat16* __restrict__ k_visit,
                                         __nv_bfloat16* __restrict__ v_visit) {
  const int i = blockIdx.x;
  const int d = threadIdx.x;
  if (i >= N || d >= D) return;
  const int dst = alive_dst[i];
  if (dst < 0 || dst >= gist_cap) return;
  const float kf = pool_k[std::size_t(i) * D + d];
  const float vf = pool_v[std::size_t(i) * D + d];
  const std::size_t f32_off = (std::size_t(g) * gist_cap + dst) * D + d;
  const std::size_t kv_off = (std::size_t(gist_base + dst) * HKV + g) * D + d;
  gist_k_f32[f32_off] = kf;
  gist_v_f32[f32_off] = vf;
  k_visit[kv_off] = __float2bfloat16_rn(kf);
  v_visit[kv_off] = __float2bfloat16_rn(vf);
  if (d == 0) {
    const float m = fmaxf(1.0f, pool_mass[i]);
    const std::size_t moff = std::size_t(g) * gist_cap + dst;
    gist_mass[moff] = m;
    gist_bias[moff] = log2f(m);
    gist_pos[moff] = pool_pos[i];
  }
}

}  // namespace

// --------------------------------------------------------------------------------------- OrbitalMemory

void OrbitalMemory::set_boundary_table(std::vector<std::uint8_t> flags) { boundary_flags_ = std::move(flags); }

void OrbitalMemory::reset() {
  history_.clear();
  records_.clear();
  inverted_.clear();
  dedup_.clear();
  indexed_upto_ = 0;
}

bool OrbitalMemory::is_soft_boundary(std::int32_t tok) const noexcept {
  if (tok < 0) return false;
  if (std::size_t(tok) < boundary_flags_.size()) return boundary_flags_[std::size_t(tok)] >= 1;
  return tok >= 200000;
}

bool OrbitalMemory::is_hard_boundary(std::int32_t tok) const noexcept {
  if (tok < 0) return false;
  if (std::size_t(tok) < boundary_flags_.size()) return boundary_flags_[std::size_t(tok)] >= 2;
  return tok >= 200000;
}

void OrbitalMemory::flush_span(int start, int end, int turn_id) {
  const int len = end - start;
  if (len < 4) return;
  // Content hash of non-special tokens in [start, end)
  std::uint64_t h = 14695981039346656037ull;
  std::vector<std::int32_t> uniq;
  uniq.reserve(std::size_t(len));
  for (int i = start; i < end; ++i) {
    const std::int32_t tok = history_[std::size_t(i)];
    h ^= static_cast<std::uint64_t>(tok) + 0x9e3779b97f4a7c15ull;
    h *= 1099511628211ull;
    if (tok >= 0 && tok < 200000) uniq.push_back(tok);
  }
  if (uniq.empty()) return;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

  // Deduplicate exact repeated boilerplate spans by keeping the latest occurrence position/turn.
  if (auto it = dedup_.find(h); it != dedup_.end()) {
    Record& existing = records_[std::size_t(it->second)];
    if (existing.len == len &&
        std::equal(history_.begin() + existing.pos, history_.begin() + existing.pos + len, history_.begin() + start)) {
      existing.pos = start;
      existing.turn_id = turn_id;
      return;
    }
  }

  const int rid = int(records_.size());
  Record rec;
  rec.pos = start;
  rec.len = len;
  rec.turn_id = turn_id;
  rec.hash = h;
  rec.uniq = std::move(uniq);
  for (std::int32_t tok : rec.uniq) inverted_[tok].push_back(rid);
  dedup_[h] = rid;
  records_.push_back(std::move(rec));
}

void OrbitalMemory::ingest(std::span<const std::int32_t> tokens, int pos0, int turn_id) {
  if (tokens.empty()) return;
  if (pos0 < int(history_.size())) truncate(pos0);
  if (pos0 > int(history_.size())) {
    history_.resize(std::size_t(pos0), 0);
    indexed_upto_ = pos0;
  }
  history_.insert(history_.end(), tokens.begin(), tokens.end());

  constexpr int kMinSpan = 16;
  constexpr int kTargetSpan = 40;
  constexpr int kMaxSpan = 64;
  const int n = int(history_.size());
  int cur = indexed_upto_;
  while (cur < n) {
    // Skip leading special control tokens
    while (cur < n && is_hard_boundary(history_[std::size_t(cur)])) ++cur;
    if (cur >= n) break;
    int end = cur;
    int last_soft = -1;
    while (end < n && (end - cur) < kMaxSpan) {
      const std::int32_t tok = history_[std::size_t(end)];
      if (end > cur && is_hard_boundary(tok)) break;
      ++end;
      if (is_soft_boundary(tok)) {
        last_soft = end;
        if ((end - cur) >= kTargetSpan) break;
      }
    }
    // If we hit max span without a clean cut, back up to the last sentence/line boundary if >= kMinSpan.
    if ((end - cur) >= kMaxSpan && last_soft > cur + kMinSpan) {
      end = last_soft;
    }
    // Don't emit a tiny trailing fragment mid-stream unless it hit a hard turn boundary.
    if (end == n && (end - cur) < kMinSpan && !is_hard_boundary(history_[std::size_t(n - 1)])) {
      break;
    }
    flush_span(cur, end, turn_id);
    cur = end;
  }
  indexed_upto_ = cur;
}

void OrbitalMemory::truncate(int new_len) {
  if (new_len <= 0) {
    reset();
    return;
  }
  if (new_len >= int(history_.size())) return;
  history_.resize(std::size_t(new_len));
  // Rebuild compact index from surviving records (only happens on rare checkpoint rewind).
  std::vector<Record> kept;
  kept.reserve(records_.size());
  for (auto& r : records_) {
    if (r.pos + r.len <= new_len) kept.push_back(std::move(r));
  }
  records_ = std::move(kept);
  inverted_.clear();
  dedup_.clear();
  for (int i = 0; i < int(records_.size()); ++i) {
    for (std::int32_t tok : records_[std::size_t(i)].uniq) inverted_[tok].push_back(i);
    dedup_[records_[std::size_t(i)].hash] = i;
  }
  indexed_upto_ = records_.empty() ? 0 : (records_.back().pos + records_.back().len);
  if (indexed_upto_ > new_len) indexed_upto_ = new_len;
}

std::vector<OrbitalHit> OrbitalMemory::select(std::span<const std::int32_t> query_tokens, int anchor_len,
                                              int live_pos0, int max_recall_tokens, int prefix_ctx) const {
  if (max_recall_tokens <= 0 || records_.empty() || query_tokens.empty() || live_pos0 <= anchor_len) return {};

  // Deduplicate query content tokens (boosting the final 64 content tokens so questions at the end of a long
  // prompt dominate any preceding body text) and extract adjacent bigrams for phrase matching.
  std::unordered_map<std::int32_t, double> q_weight;
  q_weight.reserve(query_tokens.size());
  std::unordered_set<std::uint64_t> q_bigrams;
  const int q_tail_cut = std::max(0, int(query_tokens.size()) - 64);
  std::int32_t prev_tok = -1;
  for (int qi = 0; qi < int(query_tokens.size()); ++qi) {
    const std::int32_t tok = query_tokens[std::size_t(qi)];
    if (tok >= 0 && tok < 200000) {
      const double w = (qi >= q_tail_cut) ? 1.5 : 1.0;
      auto it = q_weight.find(tok);
      if (it == q_weight.end() || w > it->second) q_weight[tok] = w;
      if (prev_tok >= 0) {
        q_bigrams.insert((std::uint64_t(std::uint32_t(prev_tok)) << 32) | std::uint32_t(tok));
      }
      prev_tok = tok;
    } else {
      prev_tok = -1;
    }
  }
  if (q_weight.empty()) return {};

  const double N = double(records_.size());
  auto idf_of = [&](std::int32_t tok) -> double {
    auto it = inverted_.find(tok);
    if (it == inverted_.end()) return 0.0;
    const double df = double(it->second.size());
    return std::log((N - df + 0.5) / (df + 0.5) + 1.0);
  };

  std::unordered_map<int, double> scores;
  scores.reserve(256);

  // Pass 1: IDF-weighted overlap over eligible records strictly inside [anchor_len, live_pos0).
  for (const auto& [tok, qw] : q_weight) {
    auto it = inverted_.find(tok);
    if (it == inverted_.end()) continue;
    const double df = double(it->second.size());
    // Skip ultra-common stop-tokens appearing in >35% of all statements
    if (records_.size() >= 16 && df > 0.35 * N) continue;
    const double idf = std::log((N - df + 0.5) / (df + 0.5) + 1.0);
    if (idf <= 0.1) continue;
    for (int rid : it->second) {
      const Record& r = records_[std::size_t(rid)];
      if (r.pos < anchor_len || r.pos + r.len > live_pos0) continue;
      // Mild BM25 length normalization (avg len ~ 36)
      const double norm = 1.0 / (0.65 + 0.35 * (double(r.len) / 36.0));
      scores[rid] += qw * idf * norm;
    }
  }
  if (scores.empty()) return {};

  // Pass 2: Bigram bonus on top candidates + gentle recency tie-breaker.
  std::vector<std::pair<double, int>> cands;
  cands.reserve(scores.size());
  for (const auto& [rid, sc] : scores) cands.emplace_back(sc, rid);
  const std::size_t top_check = std::min<std::size_t>(cands.size(), 96);
  std::partial_sort(cands.begin(), cands.begin() + std::ptrdiff_t(top_check), cands.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  cands.resize(top_check);

  for (auto& [sc, rid] : cands) {
    const Record& r = records_[std::size_t(rid)];
    int bg_hits = 0;
    for (int i = r.pos; i + 1 < r.pos + r.len; ++i) {
      const std::uint64_t bg =
          (std::uint64_t(std::uint32_t(history_[std::size_t(i)])) << 32) | std::uint32_t(history_[std::size_t(i + 1)]);
      if (q_bigrams.count(bg)) ++bg_hits;
    }
    sc += 1.25 * double(bg_hits);
    // Tiny recency preference so updated facts break ties cleanly over superseded ones
    sc *= (1.0 + 0.05 * (double(r.pos) / double(std::max(1, live_pos0))));
    scores[rid] = sc;
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

  // Pass 3: 1-hop entity-link expansion from top-2 hits (supports variable chains & multi-hop QA).
  const std::size_t hop_seeds = std::min<std::size_t>(cands.size(), 2);
  std::vector<std::pair<double, std::int32_t>> bridge_toks;
  for (std::size_t s = 0; s < hop_seeds; ++s) {
    const Record& r = records_[std::size_t(cands[s].second)];
    for (std::int32_t tok : r.uniq) {
      if (q_weight.count(tok)) continue;
      const double idf = idf_of(tok);
      if (idf >= 2.0) bridge_toks.emplace_back(idf, tok);
    }
  }
  if (!bridge_toks.empty()) {
    std::sort(bridge_toks.begin(), bridge_toks.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const std::size_t kBridge = std::min<std::size_t>(bridge_toks.size(), 6);
    for (std::size_t b = 0; b < kBridge; ++b) {
      auto it = inverted_.find(bridge_toks[b].second);
      if (it == inverted_.end()) continue;
      // Only follow selective bridge tokens (<= 32 occurrences)
      if (it->second.size() > 32) continue;
      for (int rid : it->second) {
        const Record& r = records_[std::size_t(rid)];
        if (r.pos < anchor_len || r.pos + r.len > live_pos0) continue;
        scores[rid] += 0.45 * bridge_toks[b].first;
      }
    }
    cands.clear();
    cands.reserve(scores.size());
    for (const auto& [rid, sc] : scores) cands.emplace_back(sc, rid);
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  }

  // Pack highest-scoring non-overlapping padded records strictly inside max_recall_tokens.
  // Padding (-8/+12) happens here BEFORE budgeting so top-ranked hits are never dropped after chronological sort.
  std::vector<OrbitalHit> hits;
  int used = 0;
  for (const auto& [sc, rid] : cands) {
    if (sc <= 0.5) break;
    const Record& r = records_[std::size_t(rid)];
    int s0 = std::max(anchor_len, r.pos - 8);
    int s1 = std::min(live_pos0, r.pos + r.len + 12);
    // Clip padding against already-selected hits; skip if core span itself overlaps.
    bool core_overlap = false;
    for (const auto& h : hits) {
      if (!(r.pos + r.len <= h.pos || r.pos >= h.pos + h.len)) {
        core_overlap = true;
        break;
      }
      if (h.pos + h.len > s0 && h.pos + h.len <= r.pos) s0 = h.pos + h.len;
      if (h.pos < s1 && h.pos >= r.pos + r.len) s1 = h.pos;
    }
    if (core_overlap || s1 <= s0) continue;
    const int slen = s1 - s0;
    if (used + slen > max_recall_tokens) continue;
    const int p_start = std::max(anchor_len, s0 - prefix_ctx);
    hits.push_back(OrbitalHit{s0, slen, p_start, s0 - p_start, float(sc)});
    used += slen;
    if (used >= max_recall_tokens) break;
  }

  // Chronological order matches how facts originally unfolded in the session/document.
  std::sort(hits.begin(), hits.end(), [](const OrbitalHit& a, const OrbitalHit& b) { return a.pos < b.pos; });
  return hits;
}

// --------------------------------------------------------------------------------------- KvField

KvField::KvField(const FieldConfig& cfg, int num_full_visits, cudaStream_t stream)
    : cfg_(cfg), nf_(num_full_visits) {
  if (cfg_.anchor_cap < 0 || cfg_.anchor_cap > 4096)
    throw std::invalid_argument("KvField: anchor_cap must be in 0..4096");
  if (cfg_.gist_cap < 16 || cfg_.gist_cap > 16384)
    throw std::invalid_argument("KvField: gist_cap must be in 16..16384");
  if (cfg_.recall_cap < 0 || cfg_.recall_cap > 4096)
    throw std::invalid_argument("KvField: recall_cap must be in 0..4096");
  if (cfg_.window_keep < WINDOW) cfg_.window_keep = WINDOW;
  if (cfg_.live_cap < cfg_.window_keep + 256) cfg_.live_cap = cfg_.window_keep + 256;
  if (nf_ < 1 || nf_ > MAX_FULL_VISITS)
    throw std::invalid_argument("KvField: num_full_visits out of range");

  const int bridge_max = cfg_.live_cap - cfg_.window_keep;
  pool_cap_ = cfg_.gist_cap + bridge_max;
  sort_pow2_ = next_pow2(pool_cap_);

  ctrl_host_.live_pos0 = 0;
  ctrl_host_.anchor_len = 0;
  ctrl_host_.gist_len = 0;
  ctrl_host_.recall_len = 0;
  ctrl_host_.anchor_cap = cfg_.anchor_cap;
  ctrl_host_.gist_cap = cfg_.gist_cap;
  ctrl_host_.recall_cap = cfg_.recall_cap;
  ctrl_host_.live_cap = cfg_.live_cap;
  ctrl_host_.tau_cap = cfg_.tau_cap;

  check_cublas(cublasCreate(&cublas_), "KvField cublasCreate");
  check_cublas(cublasSetStream(cublas_, stream), "KvField cublasSetStream");

  ctrl_dev_ = DeviceBuffer(sizeof(kernels::FieldCtrl));
  const std::size_t gist_vecs = std::size_t(nf_) * HKV * cfg_.gist_cap;
  gist_k_f32_ = DeviceBuffer(gist_vecs * D * sizeof(float));
  gist_v_f32_ = DeviceBuffer(gist_vecs * D * sizeof(float));
  gist_mass_ = DeviceBuffer(gist_vecs * sizeof(float));
  gist_bias_ = DeviceBuffer(gist_vecs * sizeof(float));
  gist_pos_ = DeviceBuffer(gist_vecs * sizeof(float));

  pool_k_f32_ = DeviceBuffer(std::size_t(pool_cap_) * D * sizeof(float));
  pool_v_f32_ = DeviceBuffer(std::size_t(pool_cap_) * D * sizeof(float));
  pool_mass_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(float));
  pool_pos_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(float));
  pool_norm_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(float));
  pool_alive_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(std::uint8_t));
  dist_mat_ = DeviceBuffer(std::size_t(pool_cap_) * pool_cap_ * sizeof(float));
  best_j_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(int));
  best_cost_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(float));
  sort_cost_ = DeviceBuffer(std::size_t(sort_pow2_) * sizeof(float));
  sort_idx_ = DeviceBuffer(std::size_t(sort_pow2_) * sizeof(int));
  parent_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(int));
  group_adds_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(int));
  head_child_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(int));
  next_child_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(int));
  alive_scan_ = DeviceBuffer(std::size_t(pool_cap_) * sizeof(int));
  shift_tmp_k_ = DeviceBuffer(std::size_t(cfg_.window_keep) * HKV * D * sizeof(__nv_bfloat16));
  shift_tmp_v_ = DeviceBuffer(std::size_t(cfg_.window_keep) * HKV * D * sizeof(__nv_bfloat16));
  merges_host_ = MappedHostBuffer(2 * sizeof(int));

  reset(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

KvField::~KvField() {
  if (cublas_) cublasDestroy(cublas_);
}

std::size_t KvField::device_bytes() const noexcept {
  return ctrl_dev_.bytes + gist_k_f32_.bytes + gist_v_f32_.bytes + gist_mass_.bytes + gist_bias_.bytes +
         gist_pos_.bytes + pool_k_f32_.bytes + pool_v_f32_.bytes + pool_mass_.bytes + pool_pos_.bytes +
         pool_norm_.bytes + pool_alive_.bytes + dist_mat_.bytes + best_j_.bytes + best_cost_.bytes + sort_cost_.bytes +
         sort_idx_.bytes + parent_.bytes + group_adds_.bytes + head_child_.bytes + next_child_.bytes +
         alive_scan_.bytes + shift_tmp_k_.bytes + shift_tmp_v_.bytes;
}

void KvField::sync_ctrl(cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(ctrl_dev_.p, &ctrl_host_, sizeof(ctrl_host_), cudaMemcpyHostToDevice, stream));
}

void KvField::reset(cudaStream_t stream) {
  ctrl_host_.live_pos0 = 0;
  ctrl_host_.anchor_len = 0;
  ctrl_host_.gist_len = 0;
  ctrl_host_.recall_len = 0;
  CUDA_CHECK(cudaMemsetAsync(gist_bias_.p, 0, gist_bias_.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(gist_mass_.p, 0, gist_mass_.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(gist_pos_.p, 0, gist_pos_.bytes, stream));
  sync_ctrl(stream);
  orbital_.reset();
}

void KvField::clear_recall(cudaStream_t stream) {
  if (ctrl_host_.recall_len == 0) return;
  ctrl_host_.recall_len = 0;
  sync_ctrl(stream);
}

void KvField::set_recall_len(int n, cudaStream_t stream) {
  if (n < 0 || n > cfg_.recall_cap)
    throw std::invalid_argument("KvField::set_recall_len out of range");
  ctrl_host_.recall_len = n;
  sync_ctrl(stream);
  if (n > 0) {
    ++stats_.recall_calls;
    stats_.recall_tokens_loaded += n;
  }
}

void KvField::copy_to_recall_pool(State& st, const void* src_k_full, const void* src_v_full, int src_cap, int src_row,
                                  int count, int dst_offset, cudaStream_t stream) {
  if (count <= 0) return;
  if (dst_offset < 0 || dst_offset + count > cfg_.recall_cap)
    throw std::invalid_argument("KvField::copy_to_recall_pool exceeds recall_cap");
  const int dst_slot = ctrl_host_.recall_base() + dst_offset;
  const std::size_t src_visit_stride = std::size_t(src_cap) * KV_DIM * sizeof(__nv_bfloat16);
  for (int fi = 0; fi < nf_; ++fi) {
    const auto* sk = reinterpret_cast<const uint4*>(static_cast<const char*>(src_k_full) + std::size_t(fi) * src_visit_stride);
    const auto* sv = reinterpret_cast<const uint4*>(static_cast<const char*>(src_v_full) + std::size_t(fi) * src_visit_stride);
    auto* dk = reinterpret_cast<uint4*>(st.k_full_at(fi).data);
    auto* dv = reinterpret_cast<uint4*>(st.v_full_at(fi).data);
    copy_bf16_rows_kernel<<<unsigned(count), 128, 0, stream>>>(sk, sv, dk, dv, src_row, dst_slot, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

void KvField::merge_visit_head(int fi, int g, int gist_len, int incoming_n, int live_src_slot, int incoming_pos0,
                               int cur_len, __nv_bfloat16* k_visit, __nv_bfloat16* v_visit, cudaStream_t stream) {
  const int N = gist_len + incoming_n;
  const int target_merges = N - cfg_.gist_cap;
  const int P2 = next_pow2(N);
  const std::size_t visit_off_f32 = std::size_t(fi) * HKV * cfg_.gist_cap * D;
  const std::size_t visit_off_m = std::size_t(fi) * HKV * cfg_.gist_cap;

  float* gk_f32 = static_cast<float*>(gist_k_f32_.p) + visit_off_f32;
  float* gv_f32 = static_cast<float*>(gist_v_f32_.p) + visit_off_f32;
  float* gm = static_cast<float*>(gist_mass_.p) + visit_off_m;
  float* gb = static_cast<float*>(gist_bias_.p) + visit_off_m;
  float* gp = static_cast<float*>(gist_pos_.p) + visit_off_m;

  float* pk = static_cast<float*>(pool_k_f32_.p);
  float* pv = static_cast<float*>(pool_v_f32_.p);
  float* pm = static_cast<float*>(pool_mass_.p);
  float* pp = static_cast<float*>(pool_pos_.p);
  float* pn = static_cast<float*>(pool_norm_.p);
  auto* pa = static_cast<std::uint8_t*>(pool_alive_.p);
  float* dm = static_cast<float*>(dist_mat_.p);

  load_head_pool_kernel<<<unsigned(N), D, 0, stream>>>(gk_f32, gv_f32, gm, gp, k_visit, v_visit, g, gist_len,
                                                       cfg_.gist_cap, incoming_n, live_src_slot, incoming_pos0, pk, pv,
                                                       pm, pp, pa);

  check_cublas(cublasSetStream(cublas_, stream), "KvField cublasSetStream");
  auto* merges_dev = static_cast<int*>(merges_host_.device_ptr());
  const auto* merges_h = static_cast<const volatile int*>(merges_host_.data());
  const float inv_cur_pos = 1.0f / float(std::max(1, cur_len));

  int merges_done = 0;
  constexpr int kMaxRounds = 16;
  for (int round = 0; round < kMaxRounds && merges_done < target_merges; ++round) {
    compute_pool_norms_kernel<<<unsigned(N), D, 0, stream>>>(pk, pv, pa, N, cfg_.val_weight, pn);

    // Exact FP32 pairwise dot products: dist_mat = -2 * (K @ K^T) - 2 * val_weight * (V @ V^T)
    const float alpha_k = -2.0f;
    const float beta0 = 0.0f;
    check_cublas(cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D, &alpha_k, pk, D, pk, D, &beta0, dm, pool_cap_),
                 "KvField cublasSgemm K");
    if (cfg_.val_weight > 0.0f) {
      const float alpha_v = -2.0f * cfg_.val_weight;
      const float beta1 = 1.0f;
      check_cublas(
          cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D, &alpha_v, pv, D, pv, D, &beta1, dm, pool_cap_),
          "KvField cublasSgemm V");
    }

    find_best_partner_kernel<<<unsigned(N), 128, 0, stream>>>(
        dm, pn, pm, pp, pa, N, pool_cap_, cfg_.recency_protect, inv_cur_pos, static_cast<int*>(best_j_.p),
        static_cast<float*>(best_cost_.p));

    // Gentle fan-in cap on early rounds prevents chaining drift; cost-gated deferral protects outliers.
    const int fan_cap = (round + 1 == kMaxRounds) ? N : (round < 4 ? 4 : (round < 8 ? 8 : (round < 12 ? 32 : 128)));
    select_merges_kernel<<<1, kThreads, 0, stream>>>(
        static_cast<const int*>(best_j_.p), static_cast<const float*>(best_cost_.p), pm, pa, N, P2, merges_done,
        target_merges, fan_cap, static_cast<float*>(sort_cost_.p), static_cast<int*>(sort_idx_.p),
        static_cast<int*>(parent_.p), static_cast<int*>(group_adds_.p), static_cast<int*>(head_child_.p),
        static_cast<int*>(next_child_.p), merges_dev);

    apply_merges_kernel<<<unsigned(N), D, 0, stream>>>(pk, pv, pm, pp, pa, static_cast<const int*>(head_child_.p),
                                                       static_cast<const int*>(next_child_.p), N);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    merges_done = merges_h[1];
    if (merges_h[0] == 0) break;
  }

  build_compact_map_kernel<<<1, 1, 0, stream>>>(pa, N, static_cast<int*>(alive_scan_.p));
  compact_head_gist_kernel<<<unsigned(N), D, 0, stream>>>(
      pk, pv, pm, pp, static_cast<const int*>(alive_scan_.p), N, g, ctrl_host_.gist_base(), cfg_.gist_cap, gk_f32,
      gv_f32, gm, gb, gp, k_visit, v_visit);
  CUDA_CHECK(cudaGetLastError());
}

void KvField::absorb(State& st, int cur_len, int keep_window, cudaStream_t stream) {
  if (keep_window < 0) keep_window = cfg_.window_keep;
  if (keep_window > cfg_.window_keep) keep_window = cfg_.window_keep;
  const int live_len = cur_len - int(ctrl_host_.live_pos0);
  const int absorb_n = live_len - keep_window;
  if (absorb_n <= 0) return;

  const auto t0 = std::chrono::steady_clock::now();
  const int live_base = ctrl_host_.live_base();
  const int anchor_rem = cfg_.anchor_cap - ctrl_host_.anchor_len;
  const int take_a = std::min(absorb_n, anchor_rem);
  const int take_g = absorb_n - take_a;
  const int old_anchor = ctrl_host_.anchor_len;
  const int old_gist = ctrl_host_.gist_len;
  const int incoming_pos0 = int(ctrl_host_.live_pos0) + take_a;

  // 1. Fill anchor region with exact leading tokens (never merged/evicted)
  if (take_a > 0) {
    for (int fi = 0; fi < nf_; ++fi) {
      auto* k = reinterpret_cast<uint4*>(st.k_full_at(fi).data);
      auto* v = reinterpret_cast<uint4*>(st.v_full_at(fi).data);
      copy_bf16_rows_kernel<<<unsigned(take_a), 128, 0, stream>>>(k, v, k, v, live_base, old_anchor, take_a);
    }
    ctrl_host_.anchor_len += take_a;
  }

  // 2. Absorb remaining tokens into the gist field (lossless until gist_cap, else Ward merge per head)
  if (take_g > 0) {
    const int live_src_slot = live_base + take_a;
    if (old_gist + take_g <= cfg_.gist_cap) {
      const dim3 grid(unsigned(take_g), HKV);
      for (int fi = 0; fi < nf_; ++fi) {
        auto* kv = static_cast<__nv_bfloat16*>(st.k_full_at(fi).data);
        auto* vv = static_cast<__nv_bfloat16*>(st.v_full_at(fi).data);
        const std::size_t off_f32 = std::size_t(fi) * HKV * cfg_.gist_cap * D;
        const std::size_t off_m = std::size_t(fi) * HKV * cfg_.gist_cap;
        absorb_lossless_kernel<<<grid, D, 0, stream>>>(
            kv, vv, kv, vv, static_cast<float*>(gist_k_f32_.p) + off_f32, static_cast<float*>(gist_v_f32_.p) + off_f32,
            static_cast<float*>(gist_mass_.p) + off_m, static_cast<float*>(gist_bias_.p) + off_m,
            static_cast<float*>(gist_pos_.p) + off_m, live_src_slot, ctrl_host_.gist_base(), old_gist, cfg_.gist_cap,
            incoming_pos0, take_g);
      }
      ctrl_host_.gist_len += take_g;
    } else {
      // Chunk large absorptions so each merge batch fits inside pool_cap_
      const int max_batch = pool_cap_ - cfg_.gist_cap;
      int cur_gist = old_gist;
      int offset = 0;
      while (offset < take_g) {
        const int batch = std::min(take_g - offset, max_batch);
        if (cur_gist + batch <= cfg_.gist_cap) {
          const dim3 grid(unsigned(batch), HKV);
          for (int fi = 0; fi < nf_; ++fi) {
            auto* kv = static_cast<__nv_bfloat16*>(st.k_full_at(fi).data);
            auto* vv = static_cast<__nv_bfloat16*>(st.v_full_at(fi).data);
            const std::size_t off_f32 = std::size_t(fi) * HKV * cfg_.gist_cap * D;
            const std::size_t off_m = std::size_t(fi) * HKV * cfg_.gist_cap;
            absorb_lossless_kernel<<<grid, D, 0, stream>>>(
                kv, vv, kv, vv, static_cast<float*>(gist_k_f32_.p) + off_f32,
                static_cast<float*>(gist_v_f32_.p) + off_f32, static_cast<float*>(gist_mass_.p) + off_m,
                static_cast<float*>(gist_bias_.p) + off_m, static_cast<float*>(gist_pos_.p) + off_m,
                live_src_slot + offset, ctrl_host_.gist_base(), cur_gist, cfg_.gist_cap, incoming_pos0 + offset, batch);
          }
          cur_gist += batch;
        } else {
          for (int fi = 0; fi < nf_; ++fi) {
            auto* kv = static_cast<__nv_bfloat16*>(st.k_full_at(fi).data);
            auto* vv = static_cast<__nv_bfloat16*>(st.v_full_at(fi).data);
            for (int g = 0; g < HKV; ++g) {
              merge_visit_head(fi, g, cur_gist, batch, live_src_slot + offset, incoming_pos0 + offset, cur_len, kv, vv,
                               stream);
            }
          }
          stats_.total_merges += std::int64_t(cur_gist + batch - cfg_.gist_cap) * nf_ * HKV;
          cur_gist = cfg_.gist_cap;
        }
        offset += batch;
      }
      ctrl_host_.gist_len = cur_gist;
    }
  }

  // 3. Shift remaining `keep_window` live tokens down to live_base (overlap-safe via shift_tmp)
  if (keep_window > 0) {
    auto* tk = reinterpret_cast<uint4*>(shift_tmp_k_.p);
    auto* tv = reinterpret_cast<uint4*>(shift_tmp_v_.p);
    for (int fi = 0; fi < nf_; ++fi) {
      auto* k = reinterpret_cast<uint4*>(st.k_full_at(fi).data);
      auto* v = reinterpret_cast<uint4*>(st.v_full_at(fi).data);
      copy_bf16_rows_kernel<<<unsigned(keep_window), 128, 0, stream>>>(k, v, tk, tv, live_base + absorb_n, 0,
                                                                       keep_window);
      copy_bf16_rows_kernel<<<unsigned(keep_window), 128, 0, stream>>>(tk, tv, k, v, 0, live_base, keep_window);
    }
  }

  ctrl_host_.live_pos0 += absorb_n;
  sync_ctrl(stream);
  CUDA_CHECK(cudaGetLastError());

  stats_.total_absorbed += absorb_n;
  ++stats_.absorb_calls;
  stats_.absorb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::size_t KvField::snapshot_bytes() const noexcept {
  const std::size_t kv_visit_bytes = std::size_t(total_cap()) * KV_DIM * sizeof(__nv_bfloat16);
  return carved(sizeof(ctrl_host_)) + 2 * carved(std::size_t(nf_) * kv_visit_bytes) + carved(gist_k_f32_.bytes) +
         carved(gist_v_f32_.bytes) + carved(gist_mass_.bytes) + carved(gist_bias_.bytes) + carved(gist_pos_.bytes);
}

void KvField::save_snapshot(const State& st, void* dst, cudaStream_t stream) const {
  char* p = static_cast<char*>(dst);
  CUDA_CHECK(cudaMemcpyAsync(p, &ctrl_host_, sizeof(ctrl_host_), cudaMemcpyDefault, stream));
  p += carved(sizeof(ctrl_host_));
  const std::size_t full_bytes = st.k_full.bytes();
  CUDA_CHECK(cudaMemcpyAsync(p, st.k_full.data, full_bytes, cudaMemcpyDefault, stream));
  p += carved(full_bytes);
  CUDA_CHECK(cudaMemcpyAsync(p, st.v_full.data, full_bytes, cudaMemcpyDefault, stream));
  p += carved(full_bytes);
  for (const DeviceBuffer* b : {&gist_k_f32_, &gist_v_f32_, &gist_mass_, &gist_bias_, &gist_pos_}) {
    CUDA_CHECK(cudaMemcpyAsync(p, b->p, b->bytes, cudaMemcpyDefault, stream));
    p += carved(b->bytes);
  }
}

void KvField::restore_snapshot(State& st, const void* src, cudaStream_t stream) {
  const char* p = static_cast<const char*>(src);
  // ctrl_host_ sits at offset 0 of device snapshot -> read back into host mirror then sync ctrl_dev_
  CUDA_CHECK(cudaMemcpyAsync(&ctrl_host_, p, sizeof(ctrl_host_), cudaMemcpyDefault, stream));
  p += carved(sizeof(ctrl_host_));
  const std::size_t full_bytes = st.k_full.bytes();
  CUDA_CHECK(cudaMemcpyAsync(st.k_full.data, p, full_bytes, cudaMemcpyDefault, stream));
  p += carved(full_bytes);
  CUDA_CHECK(cudaMemcpyAsync(st.v_full.data, p, full_bytes, cudaMemcpyDefault, stream));
  p += carved(full_bytes);
  for (DeviceBuffer* b : {&gist_k_f32_, &gist_v_f32_, &gist_mass_, &gist_bias_, &gist_pos_}) {
    CUDA_CHECK(cudaMemcpyAsync(b->p, p, b->bytes, cudaMemcpyDefault, stream));
    p += carved(b->bytes);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  sync_ctrl(stream);
}

}  // namespace ingine::model
