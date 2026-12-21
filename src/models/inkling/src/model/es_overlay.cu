// Inference-only evolved weights overlay (.safetensors) loader and GPU NLL reduction kernel.
#include "model/es_overlay.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {
namespace {

unsigned grid_of(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void scatter_fp8_rows_kernel(const std::uint8_t* __restrict__ src_w, const float* __restrict__ src_scale,
                                        const std::int32_t* __restrict__ row_ids, int K, int cols,
                                        std::uint8_t* __restrict__ dst_w, float* __restrict__ dst_scale) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(K) * cols;
  if (i >= n) return;
  const int k = static_cast<int>(i / cols);
  const int c = static_cast<int>(i - std::size_t(k) * cols);
  const int r = row_ids[k];
  dst_w[std::size_t(r) * cols + c] = src_w[i];
  if (c == 0) dst_scale[r] = src_scale[k];
}

__global__ void scatter_bf16_rows_kernel(const __nv_bfloat16* __restrict__ src_w,
                                         const std::int32_t* __restrict__ row_ids, int K, int cols,
                                         __nv_bfloat16* __restrict__ dst_w) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(K) * cols;
  if (i >= n) return;
  const int k = static_cast<int>(i / cols);
  const int c = static_cast<int>(i - std::size_t(k) * cols);
  dst_w[std::size_t(row_ids[k]) * cols + c] = src_w[i];
}

__global__ void row_nll_kernel(const float* __restrict__ logits, const std::int32_t* __restrict__ targets, int V,
                               double* __restrict__ out_nll) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + std::size_t(r) * V;

  float mx = -1e30f;
  for (int i = tid; i < V; i += 256) mx = fmaxf(mx, row[i]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm_mx[8];
  if ((tid & 31) == 0) sm_mx[tid >> 5] = mx;
  __syncthreads();
  if (tid < 8) {
    float v = sm_mx[tid];
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
    if (tid == 0) sm_mx[0] = v;
  }
  __syncthreads();
  const float row_max = sm_mx[0];

  double sum = 0.0;
  for (int i = tid; i < V; i += 256) sum += exp(double(row[i] - row_max));
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  __shared__ double sm_sum[8];
  if ((tid & 31) == 0) sm_sum[tid >> 5] = sum;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w) tot += sm_sum[w];
    const int tgt = targets[r];
    const double lse = double(row_max) + log(tot);
    const double val = (tgt >= 0 && tgt < V) ? (lse - double(row[tgt])) : 0.0;
    atomicAdd(out_nll, val);
  }
}

void write_sparse_unembed_rows(Weights& weights, const std::vector<std::int32_t>& row_ids,
                               const std::vector<float>& rows_f32, cudaStream_t stream) {
  if (row_ids.empty()) return;
  const int K = int(row_ids.size());
  const std::size_t n = std::size_t(K) * HIDDEN;
  DeviceBuffer d_ids(std::size_t(K) * sizeof(std::int32_t));
  DeviceBuffer d_f32(n * sizeof(float));
  DeviceBuffer d_bf16(n * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(d_ids.p, row_ids.data(), std::size_t(K) * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(d_f32.p, rows_f32.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  f32_to_bf16_kernel<<<grid_of(n), 256, 0, stream>>>(static_cast<const float*>(d_f32.p),
                                                     static_cast<__nv_bfloat16*>(d_bf16.p), n);
  if (weights.unembed.fp8()) {
    DeviceBuffer d_fp8(n);
    DeviceBuffer d_sc(std::size_t(K) * sizeof(float));
    kernels::dense::fp8_rows(static_cast<const __nv_bfloat16*>(d_bf16.p), K, HIDDEN, d_fp8.p,
                             static_cast<float*>(d_sc.p), stream);
    scatter_fp8_rows_kernel<<<grid_of(n), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(d_fp8.p), static_cast<const float*>(d_sc.p),
        static_cast<const std::int32_t*>(d_ids.p), K, HIDDEN, static_cast<std::uint8_t*>(weights.unembed.w.data),
        static_cast<float*>(weights.unembed.scale.data));
  } else {
    scatter_bf16_rows_kernel<<<grid_of(n), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_bf16.p), static_cast<const std::int32_t*>(d_ids.p), K, HIDDEN,
        static_cast<__nv_bfloat16*>(weights.unembed.w.data));
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void apply_es_weights(Weights& weights, const std::filesystem::path& path, cudaStream_t stream) {
  if (path.empty()) return;
  SafetensorsFile sf(path);

  std::vector<float> host_buf;
  DeviceBuffer d_f32;
  DeviceBuffer d_bf16;
  std::size_t num_tensors = 0;
  std::size_t num_params = 0;

  auto ensure_scratch = [&](std::size_t n, bool need_bf16) {
    if (d_f32.bytes < n * sizeof(float)) d_f32 = DeviceBuffer(n * sizeof(float));
    if (need_bf16 && d_bf16.bytes < n * sizeof(__nv_bfloat16)) d_bf16 = DeviceBuffer(n * sizeof(__nv_bfloat16));
  };

  auto apply_f32_bf16 = [&](const std::string& name, int rows, int cols, Tensor* dst_f32, Tensor* dst_bf16) {
    const SafetensorsTensor* t = sf.find(name);
    if (!t) return;
    const std::size_t n = std::size_t(rows) * cols;
    if (t->dtype != "F32" || std::size_t(t->numel()) != n) {
      throw std::runtime_error("apply_es_weights: shape/dtype mismatch for " + name);
    }
    host_buf.resize(n);
    sf.read(*t, host_buf.data());
    ensure_scratch(n, false);
    float* f32_src = (dst_f32 && dst_f32->data) ? static_cast<float*>(dst_f32->data) : static_cast<float*>(d_f32.p);
    CUDA_CHECK(cudaMemcpyAsync(f32_src, host_buf.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
    if (dst_bf16 && dst_bf16->data) {
      f32_to_bf16_kernel<<<grid_of(n), 256, 0, stream>>>(f32_src, static_cast<__nv_bfloat16*>(dst_bf16->data), n);
      CUDA_CHECK(cudaGetLastError());
    }
    ++num_tensors;
    num_params += n;
  };

  auto apply_dense = [&](const std::string& name, Dense& d) {
    const SafetensorsTensor* t = sf.find(name);
    if (!t) return;
    const int rows = d.rows();
    const int cols = d.cols();
    const std::size_t n = std::size_t(rows) * cols;
    if (t->dtype != "F32" || std::size_t(t->numel()) != n) {
      throw std::runtime_error("apply_es_weights: shape/dtype mismatch for " + name);
    }
    host_buf.resize(n);
    sf.read(*t, host_buf.data());
    ensure_scratch(n, d.fp8());
    CUDA_CHECK(cudaMemcpyAsync(d_f32.p, host_buf.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
    __nv_bfloat16* bf_dst = d.fp8() ? static_cast<__nv_bfloat16*>(d_bf16.p) : static_cast<__nv_bfloat16*>(d.w.data);
    f32_to_bf16_kernel<<<grid_of(n), 256, 0, stream>>>(static_cast<const float*>(d_f32.p), bf_dst, n);
    if (d.fp8()) {
      kernels::dense::fp8_rows(bf_dst, rows, cols, d.w.data, static_cast<float*>(d.scale.data), stream);
    }
    CUDA_CHECK(cudaGetLastError());
    ++num_tensors;
    num_params += n;
  };

  for (int l = 0; l < LAYERS; ++l) {
    Layer& layer = weights.layers[l];
    const std::string p = "es.layer." + std::to_string(l) + ".";
    apply_f32_bf16(p + "router", EXPERTS, HIDDEN, &layer.router, &layer.router_bf16);
    apply_f32_bf16(p + "router_bias", 1, EXPERTS, &layer.router_bias, nullptr);
    if (layer.loop) {
      apply_f32_bf16(p + "qkv_gate_down", 3 * GATE_RANK, 2 * HIDDEN, nullptr, &layer.qkv_gate_down);
      apply_f32_bf16(p + "qkv_gate_forget", 3 * HIDDEN, GATE_RANK, &layer.qkv_gate_forget, &layer.qkv_gate_forget16);
      apply_f32_bf16(p + "qkv_gate_gain", 3 * HIDDEN, GATE_RANK, &layer.qkv_gate_gain, &layer.qkv_gate_gain16);
      apply_f32_bf16(p + "mlp1_gate_down", GATE_RANK, 2 * HIDDEN, nullptr, &layer.mlp1_gate_down);
      apply_f32_bf16(p + "mlp1_gate_forget", HIDDEN, GATE_RANK, &layer.mlp1_gate_forget, &layer.mlp1_gate_forget16);
      apply_f32_bf16(p + "mlp1_gate_gain", HIDDEN, GATE_RANK, &layer.mlp1_gate_gain, &layer.mlp1_gate_gain16);
    }
    apply_dense(p + "wo", layer.wo);
    apply_dense(p + "wproj", layer.wproj);
  }
  apply_f32_bf16("es.message_queries", 12 * 4, HIDDEN, &weights.message_queries, nullptr);

  std::size_t sparse_rows = 0;
  const SafetensorsTensor* t_ids = sf.find("es.unembed.row_ids");
  const SafetensorsTensor* t_rows = sf.find("es.unembed.rows");
  if (t_ids && t_rows) {
    const std::size_t K = static_cast<std::size_t>(t_ids->numel());
    if (t_ids->dtype != "I32" || t_rows->dtype != "F32" || static_cast<std::size_t>(t_rows->numel()) != K * HIDDEN) {
      throw std::runtime_error("apply_es_weights: invalid es.unembed.* tensors");
    }
    std::vector<std::int32_t> rids(K);
    std::vector<float> rows(K * HIDDEN);
    sf.read(*t_ids, rids.data());
    sf.read(*t_rows, rows.data());
    write_sparse_unembed_rows(weights, rids, rows, stream);
    sparse_rows = K;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::fprintf(stderr,
               "[inkling] applied inference-only overlay %s (%zu dense tensors, %.1fM params, %zu sparse unembed rows)\n",
               path.c_str(), num_tensors, double(num_params) / 1e6, sparse_rows);
}

void accum_nll_from_logits(const float* logits, const std::int32_t* targets, int R, int V, double* accum_nll,
                           cudaStream_t stream) {
  if (R <= 0) return;
  row_nll_kernel<<<R, 256, 0, stream>>>(logits, targets, V, accum_nll);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::model
