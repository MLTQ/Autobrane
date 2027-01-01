add_executable(test_core_and_coordinator test_core_and_coordinator.cpp)
autobrane_internal_includes(test_core_and_coordinator)
target_link_libraries(test_core_and_coordinator PRIVATE
  autobrane_core
  autobrane_cache
  autobrane_serve
  SQLite::SQLite3
)
add_test(NAME test_core_and_coordinator COMMAND test_core_and_coordinator)
set_tests_properties(test_core_and_coordinator PROPERTIES LABELS "core")

add_executable(test_unified_tap test_unified_tap.cpp)
autobrane_internal_includes(test_unified_tap)
target_link_libraries(test_unified_tap PRIVATE
  autobrane_core
  autobrane_serve
)
add_test(NAME test_unified_tap COMMAND test_unified_tap)
set_tests_properties(test_unified_tap PROPERTIES LABELS "core;tap")

add_executable(test_nvfp4_packer test_nvfp4_packer.cu)
autobrane_internal_includes(test_nvfp4_packer)
autobrane_cuda_target(test_nvfp4_packer)
target_link_libraries(test_nvfp4_packer PRIVATE
  autobrane_setup
)
add_test(NAME test_nvfp4_packer COMMAND test_nvfp4_packer)
set_tests_properties(test_nvfp4_packer PROPERTIES LABELS "core;kernels")

add_executable(test_selective_attn test_selective_attn.cu)
autobrane_internal_includes(test_selective_attn)
autobrane_cuda_target(test_selective_attn)
target_link_libraries(test_selective_attn PRIVATE
  autobrane_kernels
  CUDA::cudart
)
add_test(NAME test_selective_attn COMMAND test_selective_attn)
set_tests_properties(test_selective_attn PROPERTIES LABELS "core;kernels;selective")

add_executable(test_interp_xenobrane test_interp_xenobrane.cu)
autobrane_internal_includes(test_interp_xenobrane)
autobrane_cuda_target(test_interp_xenobrane)
target_link_libraries(test_interp_xenobrane PRIVATE
  autobrane_interp
)
add_test(NAME test_interp_xenobrane COMMAND test_interp_xenobrane)
set_tests_properties(test_interp_xenobrane PROPERTIES LABELS "interp")

add_executable(test_super_selfie test_super_selfie.cu)
autobrane_internal_includes(test_super_selfie)
autobrane_cuda_target(test_super_selfie)
target_link_libraries(test_super_selfie PRIVATE
  autobrane_interp
)
add_test(NAME test_super_selfie COMMAND test_super_selfie)
set_tests_properties(test_super_selfie PROPERTIES LABELS "interp;kernels")

add_executable(test_concept_library test_concept_library.cpp)
autobrane_internal_includes(test_concept_library)
target_link_libraries(test_concept_library PRIVATE
  autobrane_core
  autobrane_interp
  autobrane_serve
)
add_test(NAME test_concept_library COMMAND test_concept_library)
set_tests_properties(test_concept_library PROPERTIES LABELS "interp;serve")

add_executable(test_loom_service test_loom_service.cpp)
autobrane_internal_includes(test_loom_service)
target_link_libraries(test_loom_service PRIVATE
  autobrane_core
  autobrane_interp
  autobrane_serve
)
add_test(NAME test_loom_service COMMAND test_loom_service)
set_tests_properties(test_loom_service PROPERTIES LABELS "interp;serve")

add_executable(test_causal_lens test_causal_lens.cpp)
autobrane_internal_includes(test_causal_lens)
target_link_libraries(test_causal_lens PRIVATE
  autobrane_core
  autobrane_interp
  autobrane_serve
)
add_test(NAME test_causal_lens COMMAND test_causal_lens)
set_tests_properties(test_causal_lens PROPERTIES LABELS "interp;serve")

add_executable(test_emotion_service test_emotion_service.cpp)
autobrane_internal_includes(test_emotion_service)
target_link_libraries(test_emotion_service PRIVATE
  autobrane_core
  autobrane_interp
  autobrane_serve
)
add_test(NAME test_emotion_service COMMAND test_emotion_service)
set_tests_properties(test_emotion_service PROPERTIES LABELS "interp;serve;emotions")

if(ENABLE_CASCADE AND EXISTS ${PROJECT_SOURCE_DIR}/src/models/nemotron_cascade/CMakeLists.txt)
  add_executable(test_cascade_oracle test_cascade_oracle.cu)
  autobrane_internal_includes(test_cascade_oracle)
  autobrane_cuda_target(test_cascade_oracle)
  target_link_libraries(test_cascade_oracle PRIVATE
    autobrane_model_cascade
    autobrane_setup
  )
  add_test(NAME test_cascade_oracle COMMAND test_cascade_oracle)
  set_tests_properties(test_cascade_oracle PROPERTIES LABELS "cascade;kernels;interp")
endif()

if(ENABLE_INKLING AND EXISTS ${PROJECT_SOURCE_DIR}/src/models/inkling/CMakeLists.txt)
  add_executable(test_inkling_lora test_inkling_lora.cu)
  autobrane_internal_includes(test_inkling_lora)
  autobrane_cuda_target(test_inkling_lora)
  target_include_directories(test_inkling_lora BEFORE PRIVATE
    ${PROJECT_SOURCE_DIR}/src/models/inkling/include
    ${PROJECT_SOURCE_DIR}/src/models/inkling/src
  )
  target_link_libraries(test_inkling_lora PRIVATE
    autobrane_core
    inkling_engine_core
    nlohmann_json::nlohmann_json
    CUDA::cudart
    CUDA::cublas
  )
  add_test(NAME test_inkling_lora COMMAND test_inkling_lora)
  set_tests_properties(test_inkling_lora PROPERTIES LABELS "inkling;lora;kernels")
endif()

if(ENABLE_QWEN4 AND EXISTS ${PROJECT_SOURCE_DIR}/src/models/qwen4/CMakeLists.txt)
  add_executable(test_qwen4_lora test_qwen4_lora.cu)
  autobrane_internal_includes(test_qwen4_lora)
  autobrane_cuda_target(test_qwen4_lora)
  target_include_directories(test_qwen4_lora BEFORE PRIVATE
    ${PROJECT_SOURCE_DIR}/src/models/qwen4/include
    ${PROJECT_SOURCE_DIR}/src/models/qwen4/src
  )
  target_link_libraries(test_qwen4_lora PRIVATE
    autobrane_core
    autobrane_qwen4_runtime
    nlohmann_json::nlohmann_json
    CUDA::cudart
    CUDA::cublas
  )
  add_test(NAME test_qwen4_lora COMMAND test_qwen4_lora)
  set_tests_properties(test_qwen4_lora PROPERTIES LABELS "qwen4;lora;kernels")
endif()

if(ENABLE_MUSE AND EXISTS ${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/CMakeLists.txt)
  add_executable(test_muse_lora test_muse_lora.cu)
  autobrane_internal_includes(test_muse_lora)
  autobrane_cuda_target(test_muse_lora)
  target_include_directories(test_muse_lora BEFORE PRIVATE
    ${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/include
    ${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/src
  )
  target_link_libraries(test_muse_lora PRIVATE
    autobrane_core
    autobrane_model_muse
    nlohmann_json::nlohmann_json
    CUDA::cudart
    CUDA::cublas
  )
  add_test(NAME test_muse_lora COMMAND test_muse_lora)
  set_tests_properties(test_muse_lora PROPERTIES LABELS "muse;lora;kernels")
endif()

if(ENABLE_DAUGHTER AND EXISTS ${PROJECT_SOURCE_DIR}/src/models/daughter/CMakeLists.txt)
  add_executable(test_daughter_oracle test_daughter_oracle.cpp)
  autobrane_internal_includes(test_daughter_oracle)
  target_link_libraries(test_daughter_oracle PRIVATE
    autobrane_models
  )
  add_test(NAME test_daughter_oracle COMMAND test_daughter_oracle)
  set_tests_properties(test_daughter_oracle PROPERTIES LABELS "daughter;interp")
endif()
