# Braid Kotodama / Toroid INFERENCE-ONLY Backend (Pure C++20/CUDA, Zero Qt)
# Excludes all trainers (kernels_bwd.cu, braid_trainer.cpp, braid_pretrain.cpp,
# braid_torus.cpp, braid_muses.cpp), pdf_reader, and http_api.

add_library(braid_engine_core STATIC
  src/safetensors.cpp
  src/tokenizer.cpp
  src/kernels.cu
  src/braid_engine.cpp
  src/braid_analysis.cpp
)

set_target_properties(braid_engine_core PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)
autobrane_cuda_target(braid_engine_core)

target_include_directories(braid_engine_core PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(braid_engine_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-unused-parameter -Wno-sign-compare>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
)

target_link_libraries(braid_engine_core PRIVATE
  autobrane_utf8proc
  nlohmann_json::nlohmann_json
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
)

add_library(autobrane_model_braid STATIC
  braid_backend.cpp
)
autobrane_public_includes(autobrane_model_braid)
autobrane_internal_includes(autobrane_model_braid)

set_target_properties(autobrane_model_braid PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(autobrane_model_braid
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(autobrane_model_braid
  PUBLIC
    autobrane_core
    autobrane_interp
  PRIVATE
    braid_engine_core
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
