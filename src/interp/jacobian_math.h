#pragma once

#include "autobrane/mechinterp.h"

#include <functional>
#include <span>
#include <string>
#include <vector>

namespace autobrane {

// Universal Logit Lens cell analysis from raw FP32 logits [V] and final layer probs [V].
LogitLensCell analyze_logit_lens_cell(
    int layer, int pos, std::span<const float> logits_f32,
    std::span<const float> final_probs_f32, int top_k,
    std::span<const int32_t> track_tokens,
    const std::function<std::string(int32_t)>& decode_token);

// Computes exact softmax probabilities [V] in FP32.
std::vector<float> softmax_f32(std::span<const float> logits_f32);

// Universal live GPU Jacobian Lens solver using randomized central finite-difference JVPs + cuSOLVER SVD.
// `jvp_eval_fn(v_in [H]) -> y_out [H]` evaluates (F(h + eps*v) - F(h - eps*v)) / (2*eps) on the backend.
// `vocab_decode_fn(vec [H], top_k) -> top tokens` decodes singular directions through the model's lm_head.
JacobianLensResult solve_jacobian_spectrum_jvp(
    int device_id, int hidden_dim, int src_layer, int dst_layer, int token_pos, int rank,
    int top_k,
    const std::function<std::vector<float>(const std::vector<float>&)>& jvp_eval_fn,
    const std::function<std::vector<LogitLensTokenProb>(const std::vector<float>&, int)>& vocab_decode_fn,
    uint64_t seed = 2026);

}  // namespace autobrane
