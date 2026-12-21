# DeepSeek-V4.1 inference backend (ported from Whalord into Autobrane).
# Preserves 100% of battle-tested Whalord CUDA kernels: 4-stream Sinkhorn-20 HC, compressed
# latent MLA + 2-level indexer, Paley-Sylvester RHT + RTR bitstreams + Hot-MXFP4 3-tier
# streaming cache (multi-NVMe O_DIRECT striping + optional L1B sidecar GPU), NVMe FP4 Engram,
# LM6 6-bit head, and DSpark block-5 speculative drafter.

set(_ds_sm_defs WHALORD_HAS_SM90=0 WHALORD_HAS_SM120=0)
if(CMAKE_CUDA_ARCHITECTURES MATCHES "120a" AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "89")
  set(_ds_sm_defs WHALORD_HAS_SM90=1 WHALORD_HAS_SM120=1)
endif()

# Compute deduplicated sidecar+primary CUDA architectures (always includes sm_75 when ENABLE_SIDECAR
# so INT8 KV sidecar, Tier 1B L1B remote MoE, and optional sidecar DSpark run on sm_75+ GPUs).
set(_ds_cuda_archs ${CMAKE_CUDA_ARCHITECTURES})
if(NOT DEFINED ENABLE_SIDECAR OR ENABLE_SIDECAR)
  list(FIND _ds_cuda_archs "75" _ds_has_75)
  if(_ds_has_75 EQUAL -1)
    list(PREPEND _ds_cuda_archs "75")
  endif()
endif()

# Optional liburing for high-QD async O_DIRECT NVMe expert + Engram streaming (falls back to pread).
find_path(_DS_LIBURING_INCLUDE_DIR liburing.h)
find_library(_DS_LIBURING_LIBRARY uring)
set(_ds_uring_libs)
if(_DS_LIBURING_INCLUDE_DIR AND _DS_LIBURING_LIBRARY)
  list(APPEND _ds_sm_defs WHALORD_HAS_IO_URING=1)
  list(APPEND _ds_uring_libs ${_DS_LIBURING_LIBRARY})
  message(STATUS "Autobrane deepseek_v4: liburing found (${_DS_LIBURING_LIBRARY}) — async io_uring enabled")
else()
  list(APPEND _ds_sm_defs WHALORD_HAS_IO_URING=0)
  message(STATUS "Autobrane deepseek_v4: liburing not found — falling back to pread")
endif()

# 1. Core Whalord runtime, CUDA kernels, cache, and text stack (strictly private include roots!).
add_library(autobrane_deepseek_runtime STATIC
  # Core & Manifest
  src/core/safetensors.cpp
  src/core/manifest.cpp
  # 3-Tier Expert Cache & O_DIRECT Multi-NVMe I/O
  src/cache/io_uring_store.cpp
  src/cache/expert_cache.cpp
  # Text & DeepSeek-V4.1 Chat/DSML Template
  src/text/tokenizer.cpp
  src/text/chat_template.cpp
  # CUDA Kernels
  src/kernels/hc/hc.cu
  src/kernels/moe/moe.cu
  src/kernels/engram/engram.cu
  src/kernels/attn/attn.cu
  # Model Runtime & Header-Isolated Facade
  src/model/budget.cpp
  src/model/spine_weights.cu
  src/model/dspark.cu
  src/model/tap_stream.cpp
  src/model/rs_lens.cpp
  src/model/runtime.cu
  src/model/runtime_facade.cpp
)
set_target_properties(autobrane_deepseek_runtime PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF
  CUDA_ARCHITECTURES "${_ds_cuda_archs}"
)
target_compile_options(autobrane_deepseek_runtime PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>
)
target_compile_definitions(autobrane_deepseek_runtime PRIVATE ${_ds_sm_defs})
target_include_directories(autobrane_deepseek_runtime PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
if(_DS_LIBURING_INCLUDE_DIR)
  target_include_directories(autobrane_deepseek_runtime PRIVATE ${_DS_LIBURING_INCLUDE_DIR})
endif()
target_link_libraries(autobrane_deepseek_runtime PRIVATE
  ${_ds_uring_libs}
  nlohmann_json::nlohmann_json
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)

get_filename_component(_AUTOBRANE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

# 2. Public Autobrane ModelBackend adapter target.
add_library(autobrane_model_deepseek STATIC
  deepseek_backend.cpp
)
target_include_directories(autobrane_model_deepseek PUBLIC
  ${_AUTOBRANE_ROOT}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)
# Autobrane src/ + ONLY Whalord's CUDA-free include/ facade (ZERO clash with Autobrane src/core/).
target_include_directories(autobrane_model_deepseek PRIVATE
  ${_AUTOBRANE_ROOT}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(autobrane_model_deepseek PUBLIC
  autobrane_core
  autobrane_interp
)
target_link_libraries(autobrane_model_deepseek PRIVATE
  autobrane_deepseek_runtime
  autobrane_utf8proc
  autobrane_jinja
  autobrane_stb
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
)
