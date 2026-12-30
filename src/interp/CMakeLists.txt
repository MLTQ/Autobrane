add_library(autobrane_interp STATIC
  xbrn_io.cpp
  xenobrane_engine.cu
  nonverbal_engine.cu
  super_selfie.cu
  weight_concept_miner.cu
  sae_pack_builder.cu
  rs_lens_pack.cpp
  jacobian_math.cu
  space_builder.cu
  breath_bridge.cu
)
autobrane_public_includes(autobrane_interp)
autobrane_internal_includes(autobrane_interp)
autobrane_cuda_target(autobrane_interp)
target_link_libraries(autobrane_interp PUBLIC
  autobrane_core
  CUDA::cublas
  CUDA::cusolver
)
