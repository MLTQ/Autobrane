add_library(autobrane_core STATIC
  hardware_probe.cpp
  config.cpp
  lora.cpp
  safetensors.cpp
  npz_io.cpp
  tap_stream.cpp
  arena.cu
  host_memory.cpp
  decode_graph.cpp
)
autobrane_public_includes(autobrane_core)
autobrane_internal_includes(autobrane_core)
autobrane_cuda_target(autobrane_core)
target_link_libraries(autobrane_core PUBLIC
  CUDA::cudart
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  yaml-cpp::yaml-cpp
  ZLIB::ZLIB
  Threads::Threads
)
