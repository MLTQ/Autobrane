# Qwen4 inference backend (ported from Qwunner into Autobrane).
# Preserves 100% of battle-tested Qwunner CUDA kernels (4-stream GR HC, GDN, QSA 4-tok indexer,
# CPU-mmap 128-shard PLE, NVFP4/OQ3/VQ2 MoE, DFlash2/DMTP/MTP/PromptLookup, optional sm_75+
# dual-GPU split-attention sidecar, Qwen4-VL Vision, NeuronLens, BLAKE3 HugePage prefix cache).

set(_qwen4_sm_defs QWUNNER_HAS_SM90=0 QWUNNER_HAS_SM120=0)
if(CMAKE_CUDA_ARCHITECTURES MATCHES "120a" AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "89")
  set(_qwen4_sm_defs QWUNNER_HAS_SM90=1 QWUNNER_HAS_SM120=1)
endif()

# Compute deduplicated sidecar+primary CUDA architectures (always includes sm_75 when ENABLE_SIDECAR).
set(_qwen4_sidecar_archs ${CMAKE_CUDA_ARCHITECTURES})
if(NOT DEFINED ENABLE_SIDECAR OR ENABLE_SIDECAR)
  list(FIND _qwen4_sidecar_archs "75" _qwen4_has_75)
  if(_qwen4_has_75 EQUAL -1)
    list(PREPEND _qwen4_sidecar_archs "75")
  endif()
endif()

# 1. QSA + Split-Attention Sidecar kernels compiled for sm_75 + primary GPU architectures.
add_library(autobrane_qwen4_sidecar_kernels STATIC
  src/kernels/qsa/qsa.cu
  src/kernels/qsa/qsa_slab.cu
  src/kernels/qsa/qsa_mflash.cu
  src/kernels/qsa/qsa_tc_attn.cu
  src/kernels/sidecar/sidecar.cu
)
set_target_properties(autobrane_qwen4_sidecar_kernels PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF
  CUDA_ARCHITECTURES "${_qwen4_sidecar_archs}"
)
target_compile_options(autobrane_qwen4_sidecar_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr --extra-device-vectorization>
  $<$<COMPILE_LANGUAGE:CXX>:${AUTOBRANE_HOST_ARCH_FLAG}>
)
target_compile_definitions(autobrane_qwen4_sidecar_kernels PRIVATE ${_qwen4_sm_defs})
target_include_directories(autobrane_qwen4_sidecar_kernels PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(autobrane_qwen4_sidecar_kernels PRIVATE
  spdlog::spdlog
  nlohmann_json::nlohmann_json
  CUDA::cudart
  Threads::Threads
)

# 2. Core Qwunner runtime, kernels, and text processing (strictly private include roots!).
add_library(autobrane_qwen4_runtime STATIC
  # Core
  src/core/arena.cu
  src/core/decode_graph.cpp
  src/core/device.cu
  src/core/dtype.cpp
  src/core/host_memory.cpp
  src/core/safetensors.cpp
  src/core/tensor.cpp
  src/core/vmm.cpp
  # Text / Vision preprocessing
  src/text/tokenizer.cpp
  src/text/chat.cpp
  src/text/prompt_lookup.cpp
  src/text/image_processor.cpp
  # Primary-arch CUDA kernels
  src/kernels/dense/dense.cu
  src/kernels/dense/bitplane_lmhead.cu
  src/kernels/dflash/dflash.cu
  src/kernels/dflash/dmtp.cu
  src/kernels/gdn/gdn.cu
  src/kernels/gr/gr.cu
  src/kernels/head/head.cu
  src/kernels/loop/loop_ops.cu
  src/kernels/moe/moe.cu
  src/kernels/ple/ple.cu
  src/kernels/vision/vision.cu
  # Model runtime
  src/model/config.cpp
  src/model/weights.cpp
  src/model/lora.cu
  src/model/loop_weights.cpp
  src/model/vision_encoder.cpp
  src/model/tap_stream.cpp
  src/model/speculation.cpp
  src/model/prefix_cache.cpp
  src/model/neuron_lens.cpp
  src/model/runtime.cpp
)
set_target_properties(autobrane_qwen4_runtime PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)
target_compile_options(autobrane_qwen4_runtime PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr --extra-device-vectorization>
  $<$<COMPILE_LANGUAGE:CXX>:${AUTOBRANE_HOST_ARCH_FLAG}>
)
target_compile_definitions(autobrane_qwen4_runtime PRIVATE ${_qwen4_sm_defs})
target_include_directories(autobrane_qwen4_runtime PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(autobrane_qwen4_runtime PRIVATE
  autobrane_qwen4_sidecar_kernels
  autobrane_utf8proc
  autobrane_jinja
  autobrane_stb
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
if(TARGET CUDA::nvtx3)
  target_link_libraries(autobrane_qwen4_runtime PRIVATE CUDA::nvtx3)
endif()

get_filename_component(_AUTOBRANE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

# 3. Public Autobrane ModelBackend adapter target.
add_library(autobrane_model_qwen4 STATIC
  qwen4_backend.cpp
)
target_include_directories(autobrane_model_qwen4 PUBLIC
  ${_AUTOBRANE_ROOT}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)
# Autobrane src/ FIRST so interp/rs_lens_pack.h -> core/safetensors.h resolves to Autobrane core;
# Qwen4 private include/ and text headers come after (zero collision with Autobrane src/core/).
target_include_directories(autobrane_model_qwen4 PRIVATE
  ${_AUTOBRANE_ROOT}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(autobrane_model_qwen4 PUBLIC
  autobrane_core
  autobrane_interp
)
target_link_libraries(autobrane_model_qwen4 PRIVATE
  autobrane_qwen4_runtime
  autobrane_utf8proc
  autobrane_jinja
  autobrane_stb
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
)
