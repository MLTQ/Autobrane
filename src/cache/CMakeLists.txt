add_library(autobrane_cache STATIC
  tiered_expert_cache.cu
)
autobrane_public_includes(autobrane_cache)
autobrane_internal_includes(autobrane_cache)
autobrane_cuda_target(autobrane_cache)
target_link_libraries(autobrane_cache PUBLIC
  autobrane_core
)
