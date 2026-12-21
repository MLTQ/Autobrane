#pragma once

#include <cuda_runtime.h>

namespace whalord::kernels {

// Exact DeepSeek-V4.1 4-stream Hyper-Connections:
// 1. hc_mixes_and_sinkhorn:
//    - Flattens x [B, hc_mult, D] -> [B, hc_mult * D]
//    - Normalizes by rsqrt(mean(x^2) + norm_eps)
//    - Projects with hc_fn [24, hc_mult * D]
//    - Splits & applies sigmoid + eps (pre), 2*sigmoid (post), and 20-iter Sinkhorn (comb)
void launch_hc_mixes_and_sinkhorn_f32(
    const float* x_streams,     // [B, 4, D]
    const float* hc_fn,         // [24, 4*D]
    const float* hc_scale,      // [3]
    const float* hc_base,       // [24]
    float* pre_out,             // [B, 4]
    float* post_out,            // [B, 4]
    float* comb_out,            // [B, 4, 4]
    int B,
    int D,
    int sinkhorn_iters = 20,
    float hc_eps = 1e-6f,
    float norm_eps = 1e-20f,
    cudaStream_t stream = nullptr);

// 2. hc_pre: collapses 4 streams [B, 4, D] weighted by pre [B, 4] -> [B, D].
void launch_hc_pre_f32(
    const float* x_streams,  // [B, 4, D]
    const float* pre,        // [B, 4]
    float* y_out,            // [B, D]
    int B,
    int D,
    cudaStream_t stream = nullptr);

// 3. hc_post: expands sublayer output x [B, D] back into 4 streams and mixes residual [B, 4, D]
//    via doubly-stochastic comb [B, 4, 4]:
//      y[b, i, d] = post[b, i] * x[b, d] + sum_{j=0..3} comb[b, j, i] * residual[b, j, d]
//    (Matches DeepSeek model.py: `post.unsqueeze(-1)*x.unsqueeze(-2) + sum(comb.unsqueeze(-1)*residual.unsqueeze(-2), dim=2)`.)
void launch_hc_post_f32(
    const float* x_sublayer,  // [B, D]
    const float* residual,    // [B, 4, D]
    const float* post,        // [B, 4]
    const float* comb,        // [B, 4, 4]
    float* y_streams,         // [B, 4, D]
    int B,
    int D,
    cudaStream_t stream = nullptr);

// 4. Runtime Directional Orthogonalization (Heretic-style Abliteration & Xenobrane One-Sided Ablation)
//    on DeepSeek-V4.1's 4-stream HC residual:
//      dot = dot(h[b, s, :], u_hat[s, :])
//      if (!positive_only || dot > 0): h[b, s, :] <- h[b, s, :] - alpha_s * dot * u_hat[s, :]
//    where u_hat[s, :] is unit-normalized (||u_hat[s]||_2 == 1). alpha_s == 1.0 gives exact 100% orthogonalization!
void launch_hc_ablate_4stream_f32(
    float* h_streams,         // [B, 4, D] in-place
    const float* u_hat,       // [4, D] unit-normalized direction per stream
    float alpha0,
    float alpha1,
    float alpha2,
    float alpha3,
    int B,
    int D,
    cudaStream_t stream = nullptr,
    bool positive_only = false);

}  // namespace whalord::kernels
