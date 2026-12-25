# Choir Kotodama / Toroid INFERENCE-ONLY Backend (Pure C++20/CUDA, Zero Qt)
# Excludes all trainers (kernels_bwd.cu, choir_trainer.cpp, choir_pretrain.cpp,
# choir_torus.cpp, choir_muses.cpp), pdf_reader, and http_api.

add_library(choir_engine_core STATIC
  src/safetensors.cpp
  src/tokenizer.cpp
  src/kernels.cu
  src/choir_engine.cpp
  src/choir_analysis.cpp
)

set_target_properties(choir_engine_core PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)
autobrane_cuda_target(choir_engine_core)

target_include_directories(choir_engine_core PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(choir_engine_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-unused-parameter -Wno-sign-compare>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
)

target_link_libraries(choir_engine_core PRIVATE
  autobrane_utf8proc
  nlohmann_json::nlohmann_json
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
)

add_library(autobrane_model_choir STATIC
  choir_backend.cpp
)
autobrane_public_includes(autobrane_model_choir)
autobrane_internal_includes(autobrane_model_choir)

set_target_properties(autobrane_model_choir PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(autobrane_model_choir
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(autobrane_model_choir
  PUBLIC
    autobrane_core
    autobrane_interp
  PRIVATE
    choir_engine_core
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
