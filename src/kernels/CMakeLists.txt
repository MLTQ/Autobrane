add_library(autobrane_kernels STATIC
  ssm/mamba2.cu
  quant/nvfp4_ops.cu
  attn/nope_gqa.cu
  attn/selective_attn.cu
  interp/interp_ops.cu
)
autobrane_public_includes(autobrane_kernels)
autobrane_internal_includes(autobrane_kernels)
autobrane_cuda_target(autobrane_kernels)
target_link_libraries(autobrane_kernels PUBLIC
  autobrane_core
  CUDA::cublas
  CUDA::cublasLt
)
