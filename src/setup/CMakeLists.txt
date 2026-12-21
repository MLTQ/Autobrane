add_library(autobrane_setup STATIC
  hf_downloader.cpp
  nvfp4_packer.cu
  setup_manager.cpp
)
autobrane_public_includes(autobrane_setup)
autobrane_internal_includes(autobrane_setup)
autobrane_cuda_target(autobrane_setup)
target_link_libraries(autobrane_setup PUBLIC
  autobrane_core
  CURL::libcurl
  OpenSSL::Crypto
)
