// Native prompt processing: model.Model.prefill for one chunk, without PyTorch.
#pragma once

#include "core/arena.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace ingine::kernels::prefill {
class Gemm;
}

namespace ingine::model {

// Processes prompt tokens [T] (device int32) at positions pos0..pos0+T-1 on top of `state` (exactly
// model.Model.prefill for one chunk): writes caches/conv state, sets state.length = pos0 + T, returns the last
// token's logits (device fp32 [UNPADDED_VOCAB], softcapped like the head) and, if taps != nullptr, every row's
// DSpark taps (bf16 [T, 4, H], model.TAP_VISITS + final normed hidden).
//
// The visit sequence is fast.FastDecoder.decode's (the same block-state wiring and mix / message-gate kernels)
// with T rows; projections are cuBLASLt BF16 GEMMs over the dequantized weight rows (weights.dequant), the
// attention a flash-attention prefill kernel, the MoE grouped GEMMs over the experts decoded on the fly.
// Stream-ordered on `stream`; run() only synchronises for its first use of a block-pointer table.
// Embedding rows computed elsewhere (image tokens from the vision tower) for rows [row, row + count) of a
// chunk: src bf16 [count, HIDDEN] on the device replaces the token embeddings of those rows (which the model
// feeds in as they are: no embedding norm).
struct EmbedRows {
  int row = 0, count = 0;
  const __nv_bfloat16* src = nullptr;
};

// Mid-layer latent bus injection rows for rows [row, row + count) of a chunk.
// point == 0 (PreLayer): overwrites hidden state entering `layer` on pass 0.
// point == 1 (PostLayer): overwrites hidden state exiting `layer` on pass 0 (e.g. layer=5 PostLayer => B1_ entering L6).
struct LayerPatch {
  int layer = 5;
  int point = 1;
  int row = 0, count = 0;
  const __nv_bfloat16* src = nullptr;
};

// RMS-matched single-token residual patch for Patchscopes / SelfIE peak decoding.
// block_idx == -1 patches B0_ immediately after embedding; 0..num_visits-1 patches post-visit `block_idx`.
struct ResidualPatch {
  int block_idx = 5;
  int tok_slot = 0;
  const float* d_unit_vec = nullptr;  // device FP32 [HIDDEN], unit-RMS normalized
  float scale = 1.0f;
  float blend = 1.0f;
};

// Exact additive single-token perturbation entering `visit_idx` (0..num_visits-1) for GPU Jacobian JVPs.
struct AdditivePatch {
  int visit_idx = 0;
  int tok_slot = 0;
  const float* d_delta_vec = nullptr;  // device FP32 [HIDDEN]
  float scale = 0.0f;
};

// Optional linear-layer activation hook for closed-form FP-Solve & Null-Space Context Distillation.
enum class HookMatrix : int {
  QkvGateDown0 = 0,
  QkvGateDown1,
  QkvGateDown2,
  QkvGateForget0,
  QkvGateForget1,
  QkvGateForget2,
  QkvGateGain0,
  QkvGateGain1,
  QkvGateGain2,
  Wo,
  MlpGateDown,
  MlpGateForget,
  MlpGateGain,
  Router,
  Count
};

struct PrefillHook {
  // Called on `stream` immediately after computing Y = X @ W^T for `mat` at (layer `l`, pass `p`).
  std::function<void(int l, int p, HookMatrix mat, const void* x, bool x_f32, const void* y, bool y_f32, int T,
                     int d_in, int d_out, cudaStream_t s)>
      on_linear;
  // Called on `stream` immediately after each visit's post-MLP conv write y2 (fp32 [T, H]), before steering.
  std::function<void(int visit, int l, int p, const float* y2, int T, int H, cudaStream_t s)> on_visit_out;
  // Called on `stream` with the materialized fp32 [T, H] residual state entering (visit, l, p) (e.g. v=5 Pre-L5, v=6 B1_ Post-L5).
  std::function<void(int visit, int l, int p, const float* hid, int T, int H, cudaStream_t s)> on_layer_in;
};

class Prefiller {
 public:
  Prefiller(const Weights& w, const Ablation& abl, int max_chunk, cudaStream_t stream);
  ~Prefiller();
  Prefiller(const Prefiller&) = delete;
  Prefiller& operator=(const Prefiller&) = delete;

  // Tokens with a negative id must be covered by `rows` or `patches` (their L0 embedding is IMAGE_PLACEHOLDER_ID otherwise).
  void run(State& state, const std::int32_t* tokens, int T, int pos0, float* logits, Tensor* taps,
           std::span<const EmbedRows> rows = {}, const PrefillHook* hook = nullptr,
           std::span<const LayerPatch> patches = {}, Tensor* extra_taps = nullptr,
           const ResidualPatch* res_patch = nullptr, const AdditivePatch* add_patch = nullptr);

  int max_chunk() const { return max_chunk_; }
  std::size_t device_bytes() const;  // scratch held by this object

 private:
  const float* const* block_table(const std::vector<const float*>& blocks);

  const Weights& w_;
  const Ablation& abl_;
  int max_chunk_;
  cudaStream_t stream_;
  std::unique_ptr<kernels::prefill::Gemm> gemm_;
  std::vector<DeviceBuffer> storage_;
  std::map<std::vector<const float*>, DeviceBuffer> tables_;

  // activations (rows = max_chunk), see prefill.cpp
  float *B0_, *B1_, *B1_0_, *B2_[MAX_PASSES], *E_[MAX_PASSES], *hid_, *part_, *y_, *y2_;
  __nv_bfloat16 *xin_, *xm_, *xf_;
  float *mixf_, *msgs_, *mixm_;
  __nv_bfloat16 *proj_, *q_, *rel16_, *rel_, *krows_, *vrows_, *attn_out_, *wo_out_;
  int* kpos_;
  int4* bounds_;
  __nv_bfloat16 *gin_, *g16_;
  float *fpre_, *gpre_;
  float *router_logits_, *wts_;
  int* idx_;
  int *counts_, *tiles_n_, *pair_token_, *pair_dst_;
  int4* tiles_;
  __nv_bfloat16 *act_, *down_, *moe_sum_;
  __nv_bfloat16* wscratch_;  // dequantized FP8 rows of wproj / wo (dense_fp8)
  std::int64_t* ids_;
  int kpos_rows_;
};

}  // namespace ingine::model
