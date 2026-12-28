#pragma once

#include "kernels/qsa/qsa.h"

namespace qwunner::kernels::detail {

// Returns true if handled by Tensor-Core QSA attention (D=256, group<=16, BF16/K8V8/K8V4, sm_80+);
// returns false to fall back to the scalar warp kernel (K4V4 Sink+BMS/Slab, D=64/128, sm_75).
bool try_launch_qsa_attention_tc(const QsaKvCache& cache, const __nv_bfloat16* q,
                                 const __nv_bfloat16* qkv, const std::int32_t* positions,
                                 const std::int32_t* selected, const std::int32_t* counts,
                                 std::int32_t T, const QsaGeom& geom, __nv_bfloat16* out,
                                 cudaStream_t stream, void* workspace, std::size_t workspace_bytes,
                                 std::int32_t first_pos, std::int32_t sealed_end_pos = -1);

}  // namespace qwunner::kernels::detail
