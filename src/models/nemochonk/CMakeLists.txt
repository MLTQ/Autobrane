find_path(NEMOCHONK_LIBURING_INCLUDE_DIR liburing.h)
find_library(NEMOCHONK_LIBURING_LIBRARY uring)

# Sidecar L1B peer pool + dp4a MXFP4 MoE kernels compiled for sm_75 + primary architectures when ENABLE_SIDECAR=ON.
set(_nemochonk_sidecar_archs ${CMAKE_CUDA_ARCHITECTURES})
if(NOT DEFINED ENABLE_SIDECAR OR ENABLE_SIDECAR)
  list(FIND _nemochonk_sidecar_archs "75" _nemochonk_has_75)
  if(_nemochonk_has_75 EQUAL -1)
    list(PREPEND _nemochonk_sidecar_archs "75")
  endif()
endif()

add_library(autobrane_nemochonk_sidecar_kernels STATIC
  src/cache/peer_pool.cu
  src/kernels/moe/moe.cu
)
autobrane_public_includes(autobrane_nemochonk_sidecar_kernels)
autobrane_cuda_target(autobrane_nemochonk_sidecar_kernels)
set_target_properties(autobrane_nemochonk_sidecar_kernels PROPERTIES
  CUDA_ARCHITECTURES "${_nemochonk_sidecar_archs}"
)
target_include_directories(autobrane_nemochonk_sidecar_kernels PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
)
target_link_libraries(autobrane_nemochonk_sidecar_kernels PUBLIC
  autobrane_core
)

add_library(autobrane_model_nemochonk STATIC
  nemochonk_backend.cpp
  src/core/safetensors.cpp
  src/core/manifest.cpp
  src/text/tokenizer.cpp
  src/text/chat_template.cpp
  src/cache/io_uring_store.cpp
  src/cache/kv_arena.cpp
  src/cache/cpu_expert_avx2.cpp
  src/cache/cpu_expert_avx2_kernels.cpp
  src/cache/expert_cache.cpp
  src/kernels/common/trunk_gemm.cu
  src/kernels/resid/wide_residual.cu
  src/kernels/gdp/gdp.cu
  src/kernels/dsa/dsa.cu
  src/kernels/moe/moe_grouped_i8.cu
  src/kernels/head/head.cu
  src/kernels/head/mtp_fast.cu
  src/model/budget.cpp
  src/model/spine_weights.cu
  src/model/tap_stream.cpp
  src/model/runtime.cu
)

autobrane_public_includes(autobrane_model_nemochonk)
autobrane_cuda_target(autobrane_model_nemochonk)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(src/cache/cpu_expert_avx2_kernels.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
  )
endif()

# Keep LeChatonFat's internal headers strictly PRIVATE and ahead of Autobrane's src/ so internal
# includes like "kernels/head/head.h", "model/runtime.h", "cache/expert_cache.h", and
# "text/tokenizer.h" resolve cleanly without colliding with other backends or Autobrane's src/.
target_include_directories(autobrane_model_nemochonk PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
)

if(NEMOCHONK_LIBURING_INCLUDE_DIR AND NEMOCHONK_LIBURING_LIBRARY)
  target_include_directories(autobrane_model_nemochonk PRIVATE ${NEMOCHONK_LIBURING_INCLUDE_DIR})
  target_link_libraries(autobrane_model_nemochonk PRIVATE ${NEMOCHONK_LIBURING_LIBRARY})
  target_compile_definitions(autobrane_model_nemochonk PRIVATE LECHATON_HAS_IO_URING=1)
else()
  target_compile_definitions(autobrane_model_nemochonk PRIVATE LECHATON_HAS_IO_URING=0)
endif()

target_link_libraries(autobrane_model_nemochonk PUBLIC
  autobrane_nemochonk_sidecar_kernels
  autobrane_core
  autobrane_interp
)

target_link_libraries(autobrane_model_nemochonk PRIVATE
  autobrane_utf8proc
  autobrane_stb
  nlohmann_json::nlohmann_json
  Threads::Threads
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)
