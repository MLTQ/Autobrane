#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mask::kernels {

// Standard LayerNorm with weight and bias (ViT-G/14 ln_pre, norm1, norm2, ln_post).
void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                    __nv_bfloat16* y, int N, int D, float eps, cudaStream_t stream);

// Add 4-tap bilinear interpolated position embeddings to patch embeddings in-place.
// emb: [N, D] BF16, table: [G*G, D] BF16, idx: [N*4] int32, wt: [N*4] float.
void vision_pos_emb_add_inplace(__nv_bfloat16* emb, const __nv_bfloat16* pos_table,
                                const std::int32_t* interp_idx, const float* interp_wt,
                                int N, int D, cudaStream_t stream);

// Gather/reorder rows: out[i, :] = in[index[i], :]
void vision_gather_rows(const __nv_bfloat16* in, const std::int32_t* index,
                        __nv_bfloat16* out, int N, int D, cudaStream_t stream);

// 2D Axial RoPE for ViT-G/14 (head_dim = 96, spatial_dim = 48, 24 freqs per axis):
// pos_wh: [N, 2] int32 storing (w+1, h+1) in window order.
// cos/sin = cat([freq_w(24), freq_h(24), freq_w(24), freq_h(24)]), applied with rotate_half!
void vision_axial_rope_2d_inplace(__nv_bfloat16* Q, __nv_bfloat16* K,
                                  const std::int32_t* pos_wh, int N, int n_heads,
                                  int head_dim, float rope_theta, cudaStream_t stream);

// Variable-length bidirectional SDPA over cu_seqlens segments (window_attention & full_attention).
// Q, K, V, Out: [N, n_heads * head_dim] BF16; cu_seqlens: [num_segs + 1] int32 (on GPU).
void vision_varlen_sdpa(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                        __nv_bfloat16* Out, const std::int32_t* cu_seqlens, int num_segs,
                        int N, int n_heads, int head_dim, cudaStream_t stream);

// Exact erf GELU activation in-place: 0.5 * x * (1 + erf(x / sqrt(2))).
void gelu_exact_inplace(__nv_bfloat16* x, std::size_t n, cudaStream_t stream);

// 2x2 pixel shuffle matching modeling_muse_glimmer.py:
//   x_shuf = in[shuffle_index]              [N, D]
//   view(N/4, 4, D).permute(0, 2, 1).reshape(N/4, D*4)
// Notice: output feature (c * 4 + p) holds patch p (0..3) of channel c (0..D-1)!
void vision_pixel_shuffle_2x2(const __nv_bfloat16* in, const std::int32_t* shuffle_index,
                              __nv_bfloat16* out, int N_merged, int D, cudaStream_t stream);

}  // namespace mask::kernels
