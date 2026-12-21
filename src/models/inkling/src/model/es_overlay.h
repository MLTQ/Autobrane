// Inference-only evolved weights overlay loader (.safetensors) and exact GPU NLL evaluation helper.
#pragma once

#include "model/model_data.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>

namespace ingine::model {

// Applies a pre-evolved inference overlay (.safetensors containing `es.layer.*`, `es.message_queries`,
// and/or sparse `es.unembed.row_ids` + `es.unembed.rows`) on top of loaded Weights in-place.
void apply_es_weights(Weights& weights, const std::filesystem::path& path, cudaStream_t stream);

// Accumulates exact per-row cross-entropy NLL from device FP32 logits [R, V] and target ids [R].
void accum_nll_from_logits(const float* logits, const std::int32_t* targets, int R, int V, double* accum_nll,
                           cudaStream_t stream);

}  // namespace ingine::model
