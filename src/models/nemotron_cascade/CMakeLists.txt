add_library(autobrane_model_cascade STATIC
  cascade_runtime.cu
)
autobrane_public_includes(autobrane_model_cascade)
autobrane_internal_includes(autobrane_model_cascade)
autobrane_cuda_target(autobrane_model_cascade)
target_link_libraries(autobrane_model_cascade PUBLIC
  autobrane_core
  autobrane_text
  autobrane_cache
  autobrane_kernels
  autobrane_interp
  CUDA::cublas
)
