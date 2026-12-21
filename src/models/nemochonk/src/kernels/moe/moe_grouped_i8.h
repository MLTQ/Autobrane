#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lechaton::kernels {

// Reusable device workspace for INT8 Tensor Core grouped MXFP4 prefill experts (`T` up to 2048+).
struct GroupedExpertScratch {
  int* d_order = nullptr;   // [max_pairs]
  int* d_wl_e = nullptr;    // [max_items]
  int* d_wl_s = nullptr;    // [max_items]
  int* d_wl_c = nullptr;    // [max_items]
  int* d_ng = nullptr;      // [1]
  std::int8_t* d_zq = nullptr;   // [max_T, 2, 768] (hi + lo planes)
  float* d_zs = nullptr;         // [max_T, 8]
  std::int8_t* d_aq = nullptr;   // [max_pairs, 2, 4096] (hi + lo planes)
  float* d_asc = nullptr;        // [max_pairs, 32]
  float* d_y = nullptr;          // [max_pairs, 768]

  int cap_tokens = 0;
  int cap_pairs = 0;
  int cap_items = 0;

  void ensure(int max_tokens, int topk, bool use_x16 = true);
  void release();
  ~GroupedExpertScratch() { release(); }
};

// Grouped INT8 Tensor Core (`m16n8k32` on sm_80+, dp4a fallback on sm_75) MXFP4 expert execution
// for prefill chunks (e.g., T = 16..2048).
//
// Decodes each expert weight ONCE per <=16-token work tile instead of once per (token, expert) pair!
// - `d_exp_ptrs[512]`: device pointer table for this layer or staging group (`nullptr` = skip expert).
// - `d_topk_ids[T * topk]`, `d_topk_weights[T * topk]`: router outputs.
// - `d_latent[T, 768]`: pre-expert down-projected latent (FP32).
// - `d_z_accum[T, 768]`: accumulated weighted latent output (zeroed on `zero_accum=true`, else `+=`).
// Zero host synchronization!
void launch_moe_mxfp4_grouped_i8_f32(
    const void* const* d_exp_ptrs,
    const int* d_topk_ids,
    const float* d_topk_weights,
    const float* d_latent,
    float* d_z_accum,
    bool zero_accum,
    int T, int topk,
    float clamp_scale,
    GroupedExpertScratch& scratch,
    bool use_x16 = true,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
