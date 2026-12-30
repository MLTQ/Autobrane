add_library(autobrane_model_muse STATIC
  muse_backend.cpp
  src/core/safetensors.cpp
  src/core/manifest.cpp
  src/text/tokenizer.cpp
  src/text/chat_template.cpp
  src/text/image_processor.cpp
  src/kernels/quant/quant.cu
  src/kernels/quant/w4a8_mma.cu
  src/kernels/attn/attn.cu
  src/kernels/vision/vision.cu
  src/kernels/dflash/dflash.cu
  src/kernels/head/head.cu
  src/model/budget.cpp
  src/model/lora.cu
  src/model/tap_stream.cpp
  src/model/weights.cu
  src/model/runtime.cu
)

autobrane_public_includes(autobrane_model_muse)
autobrane_cuda_target(autobrane_model_muse)

# Keep Mask's internal headers strictly PRIVATE and ahead of Autobrane's src/ so internal
# includes like "kernels/head/head.h", "model/runtime.h", and "text/tokenizer.h" never
# collide with other model backends or Autobrane's own src/ trees.
target_include_directories(autobrane_model_muse PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(autobrane_model_muse PUBLIC
  autobrane_core
  autobrane_interp
)

target_link_libraries(autobrane_model_muse PRIVATE
  autobrane_kernels
  autobrane_utf8proc
  autobrane_stb
  nlohmann_json::nlohmann_json
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)
