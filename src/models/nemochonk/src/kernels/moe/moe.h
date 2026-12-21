#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "lechaton/config.h"

namespace lechaton::kernels {

static constexpr int kMoeMaxVerifyBatch = 8;

// Exact Mistral 5 NORMALIZED_SIGMOID top-K router:
//   scores[e] = sigmoid(logits[e])
//   key[e]    = (bias_space == Logit ? logits[e] : scores[e]) + bias[e]
//               + (residency_mask && residency_mask[e] ? sticky_bias : 0)
//   Select top-K by key (lower expert_id wins ties), then:
//   weights[k] = (scores[id[k]] / sum_j scores[id[j]]) * routed_scale
void launch_moe_sigmoid_bias_topk_f32(
    const float* logits,                  // [T, num_experts] FP32
    const float* router_biases,           // [num_experts] FP32 (nullable)
    const std::uint8_t* residency_mask,   // [num_experts] optional (nullable)
    int* topk_ids,                        // [T, topk]
    float* topk_weights,                  // [T, topk]
    int T, int num_experts, int topk,
    float routed_scale,
    RouterBiasSpace bias_space,
    float sticky_bias = 0.0f,
    cudaStream_t stream = nullptr);

// Resident-masked top-K router for Fast Partial-MTP (masks to `res_mask[e] != 0` before top-K
// when `router_mode == 0`, or drops non-resident weights after true top-K when `router_mode == 1`).
void launch_moe_mtp_router_topk_f32(
    const float* logits,                  // [T, num_experts] FP32
    const float* router_biases,           // [num_experts] FP32 (nullable)
    const std::uint8_t* res_mask,         // [num_experts] uint8 (nullable = all resident)
    int* topk_ids,                        // [T, topk]
    float* topk_weights,                  // [T, topk]
    int T, int num_experts, int topk,
    float routed_scale,
    RouterBiasSpace bias_space,
    int router_mode = 0,
    cudaStream_t stream = nullptr);

// Execute one contiguous MXFP4 routed expert (`w1.w | w1.s | w2.w | w2.s`) for 1 token:
//   act = clamped_relu2(x_latent @ w1.T, clamp_scale) * route_weight
//   y_latent += act @ w2.T
// Uses software-pipelined mx4_i8 + __dp4a X16 kernel when (latent_dim==768, expert_hidden_dim==4096).
void launch_moe_mxfp4_expert_f32(
    const void* expert_blob,              // Contiguous 3,342,336 B MXFP4 record on device
    const float* x_latent,                // [latent_dim] (768)
    float* act_scratch,                   // [expert_hidden_dim] (4096 floats = 16 KiB)
    float* y_latent_accum,                // [latent_dim] (768), accumulated in place
    int latent_dim, int expert_hidden_dim,
    float clamp_scale, float route_weight,
    cudaStream_t stream = nullptr,
    bool use_x16 = true);

// Descriptor for fused multi-expert dispatch (up to 80 single-token experts across TB=1..8 tokens
// in a SINGLE CUDA grid launch). Writes each expert's output into its canonical `out_slots[e]`
// slot in `partial_y` so final reduction is 100% cache-order-independent!
struct MultiExpertBatch {
  static constexpr int kMaxExperts = 80;
  const void* ptrs[kMaxExperts];
  float weights[kMaxExperts];
  int tok_ids[kMaxExperts];
  int out_slots[kMaxExperts];
  int count = 0;
};

// Execute up to 80 contiguous single-token MXFP4 experts (possibly from different tokens in TB=1..8)
// in 2 fused grid launches, reading `x_latent_all[batch.tok_ids[e]]` and writing into canonical
// `partial_y_multi[batch.out_slots[e], 0..latent_dim)`.
void launch_moe_mxfp4_multi_expert_partial_f32(
    const MultiExpertBatch& batch,
    const float* x_latent_all,
    float* act_scratch_multi,
    float* partial_y_multi,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream = nullptr,
    bool use_x16 = true);

// Device-side residency-table dp4a dispatch (ZERO host sync!):
//   - `d_exp_ptrs[eid]`: device pointer to expert blob if resident on primary GPU, else `nullptr`
//   - Pairs whose `d_exp_ptrs[d_topk_ids[p]] == nullptr` exit immediately on-device!
//   - Pairs that hit write `partial_y_all[p, 0..767]` scaled by `d_topk_weights[p]`.
void launch_moe_mxfp4_table_dp4a_f32(
    const void* const* d_exp_ptrs,        // [num_experts] on device
    const int* d_topk_ids,                // [TB * topk] on device
    const float* d_topk_weights,          // [TB * topk] on device
    const float* d_x_latent_all,          // [TB, 768] on device
    float* act_scratch_multi,             // [TB * topk, 4096] floats (16 KiB/pair)
    float* partial_y_all,                 // [TB * topk, 768]
    int TB, int topk,
    float clamp_scale,
    cudaStream_t stream = nullptr,
    bool use_x16 = true);

// Descriptor for up to 40 shared MXFP4 experts each shared by the SAME `tb` in [2..8] tokens,
// dispatched in 2 fused grid launches (`grid.y = num_experts`) reading weights ONCE across `tb` tokens!
struct MultiIndexedBatch {
  static constexpr int kMaxExperts = 40;
  const void* ptrs[kMaxExperts];
  int tok_ids[kMaxExperts][kMoeMaxVerifyBatch];
  int out_slots[kMaxExperts][kMoeMaxVerifyBatch];
  float weights[kMaxExperts][kMoeMaxVerifyBatch];
  int num_experts = 0;
  int tb = 2;
};

void launch_moe_mxfp4_multi_indexed_batch_f32(
    const MultiIndexedBatch& batch,
    const float* x_latent_all,
    float* act_scratch_multi,     // [num_experts * tb, expert_hidden_dim] (<= 80 * expert_hidden_dim)
    float* partial_y_all,         // [TB * topk, latent_dim]
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream = nullptr,
    bool use_x16 = true);

// Descriptor for 1 MXFP4 expert shared by `count` in [1..8] tokens during batched TB=2..8 verify/prefill.
struct IndexedExpertRun {
  const void* ptr = nullptr;
  int count = 0;                            // 1..8 tokens sharing this expert
  int tok_ids[kMoeMaxVerifyBatch];          // index into x_latent_all [TB, latent_dim]
  int out_slots[kMoeMaxVerifyBatch];        // index into partial_y_all [TB * topk, latent_dim]
  float weights[kMoeMaxVerifyBatch];        // routing weight per token
};

// Execute a single MXFP4 expert shared across `run.count` in [1..8] tokens, reading `x_latent_all`
// at `run.tok_ids[t]` and writing `partial_y_all` at `run.out_slots[t]` (reading weights ONCE!).
void launch_moe_mxfp4_indexed_batch_f32(
    const IndexedExpertRun& run,
    const float* x_latent_all,
    float* act_scratch_batch,     // [kMoeMaxVerifyBatch, expert_hidden_dim]
    float* partial_y_all,         // [TB * topk, latent_dim]
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream = nullptr);

// Canonical deterministic reduction over `[T, topk, latent_dim]` -> `[T, latent_dim]` (exact k=0..topk-1 order!).
void launch_moe_reduce_latent_f32(
    const float* partial_y_all,   // [T * topk, latent_dim]
    float* y_latent_out,          // [T, latent_dim] (overwritten)
    int T, int topk, int latent_dim,
    cudaStream_t stream = nullptr);

// Execute one contiguous MXFP4 routed expert for a batch of TB in [1..4] tokens simultaneously.
void launch_moe_mxfp4_expert_batch_f32(
    const void* expert_blob,
    const float* x_latent_batch,          // [TB, latent_dim]
    float* act_scratch_batch,             // [TB, expert_hidden_dim]
    float* y_latent_accum_batch,          // [TB, latent_dim]
    int TB, int latent_dim, int expert_hidden_dim,
    float clamp_scale, const float* route_weights,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
