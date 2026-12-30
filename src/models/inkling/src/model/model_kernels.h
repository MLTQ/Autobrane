// Small device helpers of the model runtime (not part of the ported decode kernels): step inputs, the
// bookkeeping between pipelined width-1 steps (Runtime::chain_*), the speculative verify call's state backup
// and rollback, and the selectors of the device-chosen verify width (conditional graph nodes).
#pragma once

#include "kernels/common/field.cuh"
#include "kernels/common/tree.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ingine::model {

// dst[r * dst_stride + c] = bf16(src[r * cols + c]) (round to nearest even, torch copy_ to BF16).
void f32_to_bf16_rows(const float* src, int rows, int cols, __nv_bfloat16* dst, std::int64_t dst_stride,
                      cudaStream_t stream);

// Live CUDA-graph-safe affect/concept steering on post-MLP write y [rows, cols]:
// if (*active_flag != 0) y[r, c] = y[r, c] * (1 + gain[c]) + bias[c].
void apply_steering(float* y, int rows, int cols, const float* bias, const float* gain,
                    const std::int32_t* active_flag, cudaStream_t stream);

// Live CUDA-graph-safe per-token orthogonal directional ablation on post-visit residual h = part + y2:
// For each active ablated unit-L2 direction u_k with beta_k > 0:
//   dot = <part + y2, u_k>;  if (dot > 0) y2 -= beta_k * dot * u_k
// Fast-exits in 1 device load when *ablate_count == 0 or *visit_mask == 0 (0% overhead when inactive!).
void ablate_resid_dirs(const float* part, float* y2, int rows, int cols, const float* ablate_vecs,
                       const float* ablate_betas, const std::uint32_t* visit_mask_ptr,
                       const std::int32_t* ablate_count_ptr, cudaStream_t stream);

// Single-block RMS-matched residual stream patch for Patchscopes / SelfIE peak decoding:
// matches live RMS norm of resid[tok_slot, :] so injecting unit_vec (unit-RMS [H]) causes zero norm shock.
void patch_resid_rms_matched_f32(float* resid, const float* unit_vec, int tok_slot, int cols,
                                 float scale, float blend, cudaStream_t stream);

// Exact additive single-token residual perturbation for live GPU Jacobian JVP finite differences:
// resid[tok_slot, c] += scale * delta_vec[c].
void add_resid_delta_f32(float* resid, const float* delta_vec, int tok_slot, int cols,
                         float scale, cudaStream_t stream);

// Batched RMSNorm(FP32 [rows, cols]) * weight[cols] -> BF16 [rows, cols] for Logit Lens & Jacobian Lens.
void rmsnorm_to_bf16_f32(const float* x, const float* w, __nv_bfloat16* out, int rows, int cols,
                         float eps, cudaStream_t stream);

// CUDA-graph-safe Macro-Breath re-entry bridge at p % breath_len == 0 (p > 0):
// Transports unit-normalized E[p-1] via optional rank-R affine/Bures-Wasserstein operator and blends on the
// unit sphere with B1_0 (mode==0, Halpern) or previous B1 (mode==1, Mann), preserving exact L2/RMS norm of anchor.
// When *beta_dev <= 0.0f, copies anchor bit-for-bit into b1_out.
void apply_breath_bridge_f32(const float* b1_orig, const float* b1_prev, const float* e_prev, float* b1_out,
                             int rows, int cols, const float* beta_dev, const std::int32_t* rank_dev,
                             const std::int32_t* mode_dev, const std::int32_t* has_gate_dev,
                             const float* gate_b_dev, const float* alpha_id_dev,
                             const float* mu_in, const float* mu_out,
                             const float* A, const float* B_T, const float* gate_w,
                             cudaStream_t stream);

// Accumulates row-wise sum over rows [start_row, start_row + count) of y [T, H] into float out_sum [H]
// for fast GPU activation pooling in capture_visits.
void accum_rows_sum(const float* y, int start_row, int count, int cols, float* out_sum, cudaStream_t stream);

// Requantizes an MXFP8 expert weight tensor [E, R, K] (F8_E4M3 codes + U8 E8M0 block-32 scales) into
// Inkling-2-Mini's NVFP4 format (U8 packed E2M1 [E, R, K/2] + F8_E4M3 block-16 scales [E, R, K/16] +
// FP32 per-expert outer factors [E]).
void mxfp8_to_nvfp4(const void* mx_w, const void* mx_scale, int E, int R, int K, void* nv_w, void* nv_scale,
                    float* nv_factor, cudaStream_t stream);

// Device pointers of the recurrent decode state a step overwrites besides the cache rows at its own
// positions: the conv states (fp32 [48, 3, C], oldest input first; C = KV_DIM for k/v, HIDDEN for attn/mlp)
// and the sliding rings (k/v bf16 [40, WINDOW, KV_DIM], positions int64 [40, WINDOW]).
struct StatePtrs {
  float* conv[4];  // conv_k, conv_v, conv_attn, conv_mlp
  __nv_bfloat16* k_ring;
  __nv_bfloat16* v_ring;
  std::int64_t* ring_pos;
  std::uint8_t* k_full = nullptr;
  std::uint8_t* v_full = nullptr;
  std::size_t full_off[MAX_FULL_VISITS] = {};
  std::size_t full_row_bytes[MAX_FULL_VISITS] = {};
  int num_full = 0;
  int max_ctx = 0;
  const kernels::FieldCtrl* field_ctrl = nullptr;
  int num_visits = NUM_VISITS;
  int num_sliding = NUM_SLIDING_VISITS;
};
inline constexpr int CONV_COLS[4] = {KV_DIM, KV_DIM, HIDDEN, HIDDEN};
inline constexpr int CONV_ROW_FLOATS = 2 * KV_DIM + 2 * HIDDEN;  // one row of all four conv states per visit

// What one width-1 step at position p overwrites: row 0 of every conv state (shifted out by the step) and
// ring slot p % WINDOW of every sliding visit.
struct StepUndo {
  float* conv;           // fp32 [48, CONV_ROW_FLOATS]: per visit k | v | attn | mlp
  __nv_bfloat16* k;      // bf16 [40, KV_DIM]
  __nv_bfloat16* v;      // bf16 [40, KV_DIM]
  std::int64_t* pos;     // int64 [40]
};

// What a verify call of up to 8 rows at P overwrites: conv state rows 1 and 2 (row 0 is never restored:
// a rollback keeps at least one row) and ring slots (P + r) % WINDOW, r < m.
struct VerifyBackup {
  float* conv[4];        // fp32 [48, 3, C] like the conv states (rows 1, 2 written)
  __nv_bfloat16* k;      // bf16 [40, 8, KV_DIM]
  __nv_bfloat16* v;      // bf16 [40, 8, KV_DIM]
  std::int64_t* pos;     // int64 [40, 8]
};

// token[i] = tokens[i] (i < m), *pos = position: the inputs of a decode call (m <= 8).
void set_step_inputs(const std::int32_t* tokens, int m, int position, std::int64_t* token, std::int64_t* pos,
                     cudaStream_t stream);

// Between pipelined width-1 steps: *token = *sampled, *pos = position, *host_token = *sampled (mapped host
// memory, visible to the host once the kernel completed), and `undo` = what the step at `position` will
// overwrite (taken from the current state).
void chain_advance(const std::int32_t* sampled, std::int64_t* token, std::int64_t* pos, int position,
                   std::int32_t* host_token, const StatePtrs& st, const StepUndo& undo, cudaStream_t stream);

// Undoes the width-1 step at `position`, the last step run on `st`, from the record chain_advance took
// before it: conv rows shift back (row 2 = row 1, row 1 = row 0, row 0 = undo) and the ring slot returns.
void chain_undo(const StatePtrs& st, const StepUndo& undo, int position, cudaStream_t stream);

// Saves what a verify call of m rows at P overwrites. P = *pos_dev if pos_dev, else pos_host.
void verify_save(const StatePtrs& st, const VerifyBackup& bk, const std::int64_t* pos_dev, int pos_host, int m,
                 cudaStream_t stream);

// After a verify call of m rows at P (history on: hist[i] fp32 [48, m, C] = each row's conv inputs) keeps
// its first `commit` rows: conv state = cat([old, hist])[:, commit:commit + 3], ring slots of rows >= commit
// back from the backup. commit = *accepted_dev + 1 if accepted_dev, else commit_host; nothing to do when
// commit == m. P = *pos_dev if pos_dev, else pos_host.
void verify_rollback(const StatePtrs& st, const VerifyBackup& bk, const float* const hist[4],
                     const std::int64_t* pos_dev, int pos_host, const std::int32_t* accepted_dev, int commit_host,
                     int m, cudaStream_t stream);

// Up to TREE_MAX_WIDTHS verify widths, ascending (Runtime::verify_widths()).
struct Widths {
  int n = 0;
  int w[kernels::TREE_MAX_WIDTHS] = {};
  float cost[kernels::TREE_MAX_WIDTHS] = {};  // relative verify step cost for expected-throughput selection
};

// Verify width selection on the device (engine._generate_spec): lead = leading conf[i] > threshold (i < 7),
// m = the smallest width >= lead + 1; token[1 + i] = drafts[i] (i < 7), *m_out = m, and the switch
// condition `handle` = index of m in `widths`. Captured into the graph that owns `handle`.
void verify_select(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                   std::int64_t* token, std::int32_t* m_out, cudaGraphConditionalHandle handle, cudaStream_t stream);

// Tree verify width selection: maximizes expected tokens per verify cost:
// m* = argmax_{w in widths} ((1 + sum_{i=0..w-2} node_joint[i]) / cost[i]).
void tree_verify_select(const float* node_joint, const std::int32_t* drafts, float threshold, const Widths& widths,
                        std::int64_t* token, kernels::TreePlan* tree, std::int32_t* m_out,
                        cudaGraphConditionalHandle handle, cudaStream_t stream);

// Tree path compaction & rollback: updates conv states, compacts accepted path in sliding rings, full KV caches,
// and drafter taps [m, 4, H] (+ optional extra_taps [m, 4, H]), and restores rejected sliding ring slots from `bk`.
void tree_verify_rollback(const StatePtrs& st, const VerifyBackup& bk, const float* const hist[4],
                          __nv_bfloat16* taps, const std::int64_t* pos_dev, const kernels::TreeAcceptResult* res,
                          int m, cudaStream_t stream, bool compact_kv = true, __nv_bfloat16* extra_taps = nullptr);

// The switch condition `handle` = index of *m in `widths`. Captured into the graph that owns `handle`.
void width_select(const std::int32_t* m, const Widths& widths, cudaGraphConditionalHandle handle,
                  cudaStream_t stream);

// The host's view of a speculative round: written to mapped host memory by verify_publish.
struct VerifyRecord {
  std::int32_t m;          // verify width
  std::int32_t accepted;   // accepted drafts
  std::int32_t next;       // the token after them (greedy; sampled decoding writes it separately)
  std::int32_t drafts[7];  // the drafted tokens (the verify rows 1..7) or accepted path tokens in tree mode
};

// rec->m = *m, rec->accepted = *accepted, rec->next = *next (if next != nullptr), rec->drafts = token[1..7]
// (rec: mapped host memory).
void verify_publish(const std::int32_t* m, const std::int32_t* accepted, const std::int32_t* next,
                    const std::int64_t* token, VerifyRecord* rec, cudaStream_t stream);

void tree_verify_publish(const std::int32_t* m, const kernels::TreeAcceptResult* res, const std::int32_t* next,
                         VerifyRecord* rec, cudaStream_t stream);

}  // namespace ingine::model
