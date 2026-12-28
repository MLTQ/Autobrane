find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(CURL REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(SQLite3 REQUIRED)
if(TARGET SQLite::SQLite3 AND NOT TARGET SQLite3::SQLite3)
  add_library(SQLite3::SQLite3 ALIAS SQLite::SQLite3)
endif()
find_package(ZLIB REQUIRED)
find_package(yaml-cpp REQUIRED)

foreach(_cuda_target CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cusolver)
  if(NOT TARGET ${_cuda_target})
    message(FATAL_ERROR "CUDAToolkit does not provide ${_cuda_target}")
  endif()
endforeach()

function(autobrane_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
endfunction()

function(autobrane_public_includes target)
  target_include_directories(${target} PUBLIC
    ${PROJECT_SOURCE_DIR}/include)
endfunction()

option(AUTOBRANE_PORTABLE_RELEASE "Use portable -march=x86-64-v3 instead of -march=native for release binaries" OFF)
if(AUTOBRANE_PORTABLE_RELEASE)
  set(AUTOBRANE_HOST_ARCH_FLAG -march=x86-64-v3)
else()
  set(AUTOBRANE_HOST_ARCH_FLAG -march=native)
endif()

function(autobrane_cuda_target target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr --extra-device-vectorization>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:${AUTOBRANE_HOST_ARCH_FLAG}>)
endfunction()

set(AUTOBRANE_ORACLE_FLAGS -fno-fast-math -ffp-contract=off)
