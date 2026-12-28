#include "kernels/engram/engram.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <unordered_set>

#include "kernels/common/mxfp4.cuh"

namespace whalord::kernels {

namespace {

bool is_prime_u64(std::uint64_t n) noexcept {
  if (n < 2) return false;
  if ((n & 1ULL) == 0ULL) return n == 2ULL;
  for (std::uint64_t d = 3ULL; d * d <= n; d += 2ULL) {
    if (n % d == 0ULL) return false;
  }
  return true;
}

__global__ void engram_fp4_dequant_f32_kernel(
    const std::uint8_t* __restrict__ weight_bytes,
    const std::uint8_t* __restrict__ scale_bytes,
    float* __restrict__ out_f32,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || tid >= 128) return;

  const std::uint8_t byte = weight_bytes[static_cast<std::size_t>(row) * 128ULL + tid];
  const int blk = tid >> 4;  // 16 bytes = 32 elements per UE8M0 scale
  const float scale = ue8m0_to_f32(scale_bytes[static_cast<std::size_t>(row) * 8ULL + blk]);
  const float2 vals = __half22float2(e2m1_unpack_byte_h2(byte));

  float* dst = out_f32 + static_cast<std::size_t>(row) * 256ULL + static_cast<std::size_t>(tid) * 2ULL;
  dst[0] = vals.x * scale;
  dst[1] = vals.y * scale;
}

// 1 CTA (256 threads) per HC copy c in [0, 4).
__global__ void engram_gate_add_f32_kernel(
    float* __restrict__ h_streams,
    const float* __restrict__ kv_25600,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    int dim,
    float eps,
    float clamp_val) {
  const int c = static_cast<int>(blockIdx.x);
  if (c >= 4) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* hc = h_streams + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);
  const float* kc = kv_25600 + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);
  const float* val = kv_25600 + 4ULL * static_cast<std::size_t>(dim);
  const __nv_bfloat16* qw = q_weight + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);
  const __nv_bfloat16* kw = k_weight + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);

  float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
  if ((dim & 3) == 0) {
    const float4* h4 = reinterpret_cast<const float4*>(hc);
    const float4* k4 = reinterpret_cast<const float4*>(kc);
    const uint2* qw4 = reinterpret_cast<const uint2*>(qw);
    const uint2* kw4 = reinterpret_cast<const uint2*>(kw);
    const int d4 = dim >> 2;
    for (int d = tid; d < d4; d += 256) {
      const float4 hv = h4[d];
      const float4 kv = k4[d];
      const uint2 qp = qw4[d];
      const uint2 kp = kw4[d];
      const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.x));
      const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.y));
      const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp.x));
      const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp.y));
      h_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, h_sq))));
      k_sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, k_sq))));
      dot = fmaf(hv.x * (q0.x * k0.x), kv.x,
                 fmaf(hv.y * (q0.y * k0.y), kv.y,
                      fmaf(hv.z * (q1.x * k1.x), kv.z, fmaf(hv.w * (q1.y * k1.y), kv.w, dot))));
    }
  } else {
    for (int d = tid; d < dim; d += 256) {
      const float hv = hc[d];
      const float kv = kc[d];
      const float w = __bfloat162float(qw[d]) * __bfloat162float(kw[d]);
      h_sq = fmaf(hv, hv, h_sq);
      k_sq = fmaf(kv, kv, k_sq);
      dot = fmaf(hv * w, kv, dot);
    }
  }

  __shared__ float sm_h[8], sm_k[8], sm_d[8];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    h_sq += __shfl_down_sync(0xffffffffu, h_sq, off);
    k_sq += __shfl_down_sync(0xffffffffu, k_sq, off);
    dot += __shfl_down_sync(0xffffffffu, dot, off);
  }
  if (lane == 0) {
    sm_h[warp] = h_sq;
    sm_k[warp] = k_sq;
    sm_d[warp] = dot;
  }
  __syncthreads();

  __shared__ float sm_gate;
  if (tid == 0) {
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    for (int w = 0; w < 8; ++w) {
      th += sm_h[w];
      tk += sm_k[w];
      td += sm_d[w];
    }
    const float rstd = rsqrtf(th / static_cast<float>(dim) + eps) *
                       rsqrtf(tk / static_cast<float>(dim) + eps);
    const float ndot = td * rstd * rsqrtf(static_cast<float>(dim));
    const float ssqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), clamp_val)), ndot);
    sm_gate = 1.0f / (1.0f + expf(-ssqrt));
  }
  __syncthreads();

  const float gate = sm_gate;
  if ((dim & 3) == 0) {
    float4* h4 = reinterpret_cast<float4*>(hc);
    const float4* v4 = reinterpret_cast<const float4*>(val);
    const int d4 = dim >> 2;
    for (int d = tid; d < d4; d += 256) {
      float4 hv = h4[d];
      const float4 vv = v4[d];
      hv.x = fmaf(gate, vv.x, hv.x);
      hv.y = fmaf(gate, vv.y, hv.y);
      hv.z = fmaf(gate, vv.z, hv.z);
      hv.w = fmaf(gate, vv.w, hv.w);
      h4[d] = hv;
    }
  } else {
    for (int d = tid; d < dim; d += 256) {
      hc[d] = fmaf(gate, val[d], hc[d]);
    }
  }
}

// 1 CTA (256 threads) per (HC copy c in [0, 4), token b in [0, B)).
__global__ void engram_gate_add_batch_f32_kernel(
    float* __restrict__ h_streams_batch,
    const float* __restrict__ kv_batch,
    int kv_stride,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    int B,
    int dim,
    float eps,
    float clamp_val) {
  const int c = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (c >= 4 || b >= B) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* hc = h_streams_batch + (static_cast<std::size_t>(b) * 4ULL + static_cast<std::size_t>(c)) * static_cast<std::size_t>(dim);
  const float* kv_t = kv_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_stride);
  const float* kc = kv_t + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);
  const float* val = kv_t + 4ULL * static_cast<std::size_t>(dim);
  const __nv_bfloat16* qw = q_weight + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);
  const __nv_bfloat16* kw = k_weight + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);

  float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
  if ((dim & 3) == 0) {
    const float4* h4 = reinterpret_cast<const float4*>(hc);
    const float4* k4 = reinterpret_cast<const float4*>(kc);
    const uint2* qw4 = reinterpret_cast<const uint2*>(qw);
    const uint2* kw4 = reinterpret_cast<const uint2*>(kw);
    const int d4 = dim >> 2;
    for (int d = tid; d < d4; d += 256) {
      const float4 hv = h4[d];
      const float4 kv = k4[d];
      const uint2 qp = qw4[d];
      const uint2 kp = kw4[d];
      const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.x));
      const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.y));
      const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp.x));
      const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp.y));
      h_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, h_sq))));
      k_sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, k_sq))));
      dot = fmaf(hv.x * (q0.x * k0.x), kv.x,
                 fmaf(hv.y * (q0.y * k0.y), kv.y,
                      fmaf(hv.z * (q1.x * k1.x), kv.z, fmaf(hv.w * (q1.y * k1.y), kv.w, dot))));
    }
  } else {
    for (int d = tid; d < dim; d += 256) {
      const float hv = hc[d];
      const float kv = kc[d];
      const float w = __bfloat162float(qw[d]) * __bfloat162float(kw[d]);
      h_sq = fmaf(hv, hv, h_sq);
      k_sq = fmaf(kv, kv, k_sq);
      dot = fmaf(hv * w, kv, dot);
    }
  }

  __shared__ float sm_h[8], sm_k[8], sm_d[8];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    h_sq += __shfl_down_sync(0xffffffffu, h_sq, off);
    k_sq += __shfl_down_sync(0xffffffffu, k_sq, off);
    dot += __shfl_down_sync(0xffffffffu, dot, off);
  }
  if (lane == 0) {
    sm_h[warp] = h_sq;
    sm_k[warp] = k_sq;
    sm_d[warp] = dot;
  }
  __syncthreads();

  __shared__ float sm_gate;
  if (tid == 0) {
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    for (int w = 0; w < 8; ++w) {
      th += sm_h[w];
      tk += sm_k[w];
      td += sm_d[w];
    }
    const float rstd = rsqrtf(th / static_cast<float>(dim) + eps) *
                       rsqrtf(tk / static_cast<float>(dim) + eps);
    const float ndot = td * rstd * rsqrtf(static_cast<float>(dim));
    const float ssqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), clamp_val)), ndot);
    sm_gate = 1.0f / (1.0f + expf(-ssqrt));
  }
  __syncthreads();

  const float gate = sm_gate;
  if ((dim & 3) == 0) {
    float4* h4 = reinterpret_cast<float4*>(hc);
    const float4* v4 = reinterpret_cast<const float4*>(val);
    const int d4 = dim >> 2;
    for (int d = tid; d < d4; d += 256) {
      float4 hv = h4[d];
      const float4 vv = v4[d];
      hv.x = fmaf(gate, vv.x, hv.x);
      hv.y = fmaf(gate, vv.y, hv.y);
      hv.z = fmaf(gate, vv.z, hv.z);
      hv.w = fmaf(gate, vv.w, hv.w);
      h4[d] = hv;
    }
  } else {
    for (int d = tid; d < dim; d += 256) {
      hc[d] = fmaf(gate, val[d], hc[d]);
    }
  }
}

}  // namespace

EngramHashTable EngramHashTable::build_deepseek_v41(
    const DeepSeekV41Config& cfg,
    std::vector<std::int32_t> token_map_in) {
  EngramHashTable t;
  t.token_map = std::move(token_map_in);
  if (cfg.engram_pad_id >= 0 && static_cast<std::size_t>(cfg.engram_pad_id) < t.token_map.size()) {
    t.pad_compressed_id = t.token_map[static_cast<std::size_t>(cfg.engram_pad_id)];
  } else {
    t.pad_compressed_id = cfg.engram_pad_id;
  }

  std::unordered_set<std::uint64_t> seen;
  seen.reserve(64);
  for (int li = 0; li < kNumLayers; ++li) {
    t.layer_ids[li] = (li < static_cast<int>(cfg.engram_layer_ids.size())) ? cfg.engram_layer_ids[li] : (li == 0 ? 1 : 14);
    std::uint64_t offset = 0;
    int col = 0;
    for (int ng = 0; ng < kMaxNgram - 1; ++ng) {
      std::uint64_t cur = static_cast<std::uint64_t>(cfg.engram_vocab_size - 1);
      for (int h = 0; h < kNumHeads; ++h) {
        ++cur;
        while (!is_prime_u64(cur) || seen.count(cur) > 0) ++cur;
        seen.insert(cur);
        t.primes[li][col] = cur;
        t.offsets[li][col] = offset;
        offset += cur;
        ++col;
      }
    }
    t.num_embeddings[li] = offset;
  }

  t.multipliers[0] = {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL};
  t.multipliers[1] = {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL};
  return t;
}

void EngramHashTable::hash_position(
    int engram_layer_idx,
    const std::int32_t* compressed_history,
    std::size_t pos,
    std::uint64_t* out_row_ids_24) const noexcept {
  std::int64_t toks[kMaxNgram];
  bool blocked = false;
  for (int shift = 0; shift < kMaxNgram; ++shift) {
    const bool before_start = pos < static_cast<std::size_t>(shift);
    const std::int32_t src = before_start ? -1 : compressed_history[pos - static_cast<std::size_t>(shift)];
    if (before_start || src == -1) blocked = true;
    toks[shift] = blocked ? static_cast<std::int64_t>(pad_compressed_id) : static_cast<std::int64_t>(src);
  }

  const auto& mults = multipliers[engram_layer_idx];
  const auto& pr = primes[engram_layer_idx];
  const auto& offs = offsets[engram_layer_idx];

  std::int64_t rolling = toks[0] * mults[0];
  int col = 0;
  for (int i = 1; i < kMaxNgram; ++i) {
    rolling ^= (toks[i] * mults[i]);
    for (int h = 0; h < kNumHeads; ++h) {
      const std::int64_t mod = static_cast<std::int64_t>(pr[col]);
      std::int64_t rem = rolling % mod;
      if (rem < 0) rem += mod;
      out_row_ids_24[col] = static_cast<std::uint64_t>(rem) + offs[col];
      ++col;
    }
  }
}

void EngramFp4Store::open(const std::string& engram_dir) {
  namespace fs = std::filesystem;
  const fs::path d(engram_dir);
  const std::vector<std::string> files = {
      (d / "layer_1_weight.bin").string(),
      (d / "layer_1_scale.bin").string(),
      (d / "layer_14_weight.bin").string(),
      (d / "layer_14_scale.bin").string(),
  };
  store_.open_files(files);
  for (int li = 0; li < 2; ++li) {
    ram_cache_[li].resize(kCacheSlots);
    for (auto& e : ram_cache_[li]) e.tag = kEmptyTag;
  }
  opened_ = true;
}

void EngramFp4Store::fetch_24_rows(
    int engram_layer_idx,
    const std::uint64_t* row_ids_24,
    std::uint8_t* out_weights,
    std::uint8_t* out_scales) {
  fetch_batch_rows(engram_layer_idx, row_ids_24, 1, out_weights, out_scales);
}

void EngramFp4Store::fetch_batch_rows(
    int engram_layer_idx,
    const std::uint64_t* row_ids_flat,
    int num_tokens,
    std::uint8_t* out_weights,
    std::uint8_t* out_scales) {
  const std::uint16_t w_fid = static_cast<std::uint16_t>(engram_layer_idx * 2);
  const std::uint16_t s_fid = static_cast<std::uint16_t>(engram_layer_idx * 2 + 1);
  const int total_rows = num_tokens * 24;
  auto& cache = ram_cache_[engram_layer_idx & 1];
  const bool use_cache = (cache.size() == kCacheSlots);

  reqs_scratch_.clear();
  miss_list_scratch_.clear();
  reqs_scratch_.reserve(static_cast<std::size_t>(total_rows) * 2ULL);
  miss_list_scratch_.reserve(static_cast<std::size_t>(total_rows));

  for (int i = 0; i < total_rows; ++i) {
    const std::uint64_t rid = row_ids_flat[i];
    std::uint8_t* dst_w = out_weights + static_cast<std::size_t>(i) * 128ULL;
    std::uint8_t* dst_s = out_scales + static_cast<std::size_t>(i) * 8ULL;
    if (use_cache) {
      // Splitmix64-style index mix so contiguous prime-modded row_ids spread uniformly across slots.
      const std::size_t slot = static_cast<std::size_t>((rid * 0x9E3779B97F4A7C15ULL) >> 47) & (kCacheSlots - 1ULL);
      const auto& ce = cache[slot];
      if (ce.tag == rid) {
        std::memcpy(dst_w, ce.weight, 128ULL);
        std::memcpy(dst_s, ce.scale, 8ULL);
        continue;
      }
      miss_list_scratch_.emplace_back(rid, i);
    }
    reqs_scratch_.push_back({w_fid, rid * 128ULL, 128ULL, dst_w});
    reqs_scratch_.push_back({s_fid, rid * 8ULL, 8ULL, dst_s});
  }

  if (!reqs_scratch_.empty()) {
    store_.read_batch(reqs_scratch_);
    if (use_cache) {
      for (const auto& [rid, i] : miss_list_scratch_) {
        const std::size_t slot = static_cast<std::size_t>((rid * 0x9E3779B97F4A7C15ULL) >> 47) & (kCacheSlots - 1ULL);
        auto& ce = cache[slot];
        std::memcpy(ce.weight, out_weights + static_cast<std::size_t>(i) * 128ULL, 128ULL);
        std::memcpy(ce.scale, out_scales + static_cast<std::size_t>(i) * 8ULL, 8ULL);
        ce.tag = rid;
      }
    }
  }
}

void launch_engram_fp4_dequant_f32(
    const std::uint8_t* weight_bytes,
    const std::uint8_t* scale_bytes,
    float* out_f32,
    int num_rows,
    cudaStream_t stream) {
  engram_fp4_dequant_f32_kernel<<<num_rows, 128, 0, stream>>>(weight_bytes, scale_bytes, out_f32, num_rows);
}

void launch_engram_gate_add_f32(
    float* h_streams,
    const float* kv_25600,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    int dim,
    float eps,
    float clamp_val,
    cudaStream_t stream) {
  engram_gate_add_f32_kernel<<<4, 256, 0, stream>>>(h_streams, kv_25600, q_weight, k_weight, dim, eps, clamp_val);
}

void launch_engram_gate_add_batch_f32(
    float* h_streams_batch,
    const float* kv_batch,
    int kv_stride,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    int B,
    int dim,
    float eps,
    float clamp_val,
    cudaStream_t stream) {
  if (B <= 0) return;
  engram_gate_add_batch_f32_kernel<<<dim3(4, B), 256, 0, stream>>>(
      h_streams_batch, kv_batch, kv_stride, q_weight, k_weight, B, dim, eps, clamp_val);
}

}  // namespace whalord::kernels
