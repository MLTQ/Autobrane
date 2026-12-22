# Inkling-2 Inference-Only Backend (3-5x looped MoE decoder, TQ4/LoopDelta-TQ/BMS, optional sm_75+ sidecar, DSpark, ViT-20, ModalityBus, Mechinterp).
# Strictly excludes ES/FP-Solve trainers (es_engine.*, fp_solve.*).

# Embed DSpark shortlist ranking table as generated C++ source inside namespace ingine::kernels::draft.
set(_inkling_shortlist_bin ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/draft/draft_shortlist.bin)
set(_inkling_shortlist_cpp ${CMAKE_CURRENT_BINARY_DIR}/draft_shortlist_data.cpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_inkling_shortlist_bin})
file(READ ${_inkling_shortlist_bin} _inkling_shortlist_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _inkling_shortlist_bytes "${_inkling_shortlist_hex}")
file(WRITE ${_inkling_shortlist_cpp}.tmp
  "// Generated from draft_shortlist.bin by src/models/inkling/CMakeLists.txt.\n"
  "#include \"kernels/draft/shortlist.h\"\n"
  "namespace ingine::kernels::draft {\nnamespace {\n"
  "alignas(4) const unsigned char kBytes[] = {${_inkling_shortlist_bytes}};\n}\n"
  "std::span<const std::uint32_t> draft_shortlist_ranks() {\n"
  "  return {reinterpret_cast<const std::uint32_t*>(kBytes), sizeof(kBytes) / 4};\n}\n}\n")
file(COPY_FILE ${_inkling_shortlist_cpp}.tmp ${_inkling_shortlist_cpp} ONLY_IF_DIFFERENT)

# Compose architecture list for sm_75+ sidecar & audio bus targets when ENABLE_SIDECAR=ON.
set(_inkling_sidecar_arches ${CMAKE_CUDA_ARCHITECTURES})
if(NOT DEFINED ENABLE_SIDECAR OR ENABLE_SIDECAR)
  list(FIND _inkling_sidecar_arches "75" _inkling_has_75)
  if(_inkling_has_75 EQUAL -1)
    list(PREPEND _inkling_sidecar_arches "75")
  endif()
endif()

# Optional sm_75+ dual-GPU split-attention KV sidecar + L5 Modality Bus audio encoder
add_library(inkling_sidecar_and_bus STATIC
  src/kernels/sidecar/sidecar.cu
  src/model/modality_bus.cu
)
target_include_directories(inkling_sidecar_and_bus PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(inkling_sidecar_and_bus PROPERTIES
  CUDA_ARCHITECTURES "${_inkling_sidecar_arches}"
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)
target_compile_options(inkling_sidecar_and_bus PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>
)
target_compile_definitions(inkling_sidecar_and_bus PRIVATE
  INGINE_HAS_SM90=AUTOBRANE_HAS_SM90
  INGINE_HAS_SM120=AUTOBRANE_HAS_SM120
)
target_link_libraries(inkling_sidecar_and_bus PRIVATE
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)

# Core Inkling-2 inference engine (strictly private include roots so ingine core/* headers never clash with autobrane core/*)
add_library(inkling_engine_core STATIC
  # core
  src/core/arena.cu
  src/core/decode_graph.cpp
  src/core/device.cu
  src/core/dtype.cpp
  src/core/host_memory.cpp
  src/core/safetensors.cpp
  src/core/tensor.cpp
  # text
  src/text/unicode.cpp
  src/text/tokenizer.cpp
  src/text/pyjson.cpp
  src/text/jinja.cpp
  src/text/chat.cpp
  # image (stb_image statically folded into image.cpp -> zero global stbi_* symbols)
  src/image/image.cpp
  src/image/resize.cpp
  # kernels
  src/kernels/attn/attn.cu
  src/kernels/dense/gemv.cu
  src/kernels/dense/mix.cu
  src/kernels/dense/gates.cu
  src/kernels/dense/router.cu
  src/kernels/draft/accept.cu
  src/kernels/draft/attention.cu
  src/kernels/draft/block.cu
  src/kernels/draft/fold.cu
  src/kernels/draft/gemm.cpp
  src/kernels/draft/markov.cu
  ${_inkling_shortlist_cpp}
  src/kernels/head/head.cu
  src/kernels/moe/moe.cu
  src/kernels/moe/dequant.cu
  src/kernels/prefill/attention.cu
  src/kernels/prefill/moe.cu
  src/kernels/prefill/wgemm.cu
  src/kernels/prefill/rows.cu
  src/kernels/prefill/gemm.cpp
  src/kernels/vision/vision.cu
  # inference-only model runtime (excludes es_engine.* and fp_solve.*)
  src/model/weights.cpp
  src/model/state.cpp
  src/model/decoder.cpp
  src/model/runtime.cpp
  src/model/generator.cpp
  src/model/tap_stream.cpp
  src/model/prefill.cpp
  src/model/drafter.cpp
  src/model/spec.cpp
  src/model/vision.cpp
  src/model/model_kernels.cu
  src/model/es_overlay.cu
  src/model/lora.cu
  src/model/kv_field.cu
  src/model/crown_tori.cu
  src/model/deep_crown.cu
)
autobrane_cuda_target(inkling_engine_core)
target_include_directories(inkling_engine_core PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(inkling_engine_core PRIVATE
  INGINE_HAS_SM90=AUTOBRANE_HAS_SM90
  INGINE_HAS_SM120=AUTOBRANE_HAS_SM120
)
target_link_libraries(inkling_engine_core PRIVATE
  inkling_sidecar_and_bus
  autobrane_utf8proc
  autobrane_jinja
  autobrane_stb
  autobrane_webp
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)

# Public Autobrane ModelBackend adapter target for Inkling-2
add_library(autobrane_model_inkling STATIC
  inkling_backend.cpp
)
autobrane_public_includes(autobrane_model_inkling)
autobrane_internal_includes(autobrane_model_inkling)
target_include_directories(autobrane_model_inkling PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
)
target_include_directories(autobrane_model_inkling PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(autobrane_model_inkling PUBLIC
  autobrane_core
  autobrane_interp
  autobrane_utf8proc
  autobrane_jinja
  autobrane_stb
  autobrane_webp
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
)
target_link_libraries(autobrane_model_inkling PRIVATE
  inkling_engine_core
  inkling_sidecar_and_bus
)
