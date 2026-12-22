add_executable(test_core_and_coordinator test_core_and_coordinator.cpp)
autobrane_internal_includes(test_core_and_coordinator)
target_link_libraries(test_core_and_coordinator PRIVATE
  autobrane_core
  autobrane_cache
  autobrane_serve
  SQLite3::SQLite3
)
add_test(NAME test_core_and_coordinator COMMAND test_core_and_coordinator)
set_tests_properties(test_core_and_coordinator PROPERTIES LABELS "core")

add_executable(test_nvfp4_packer test_nvfp4_packer.cu)
autobrane_internal_includes(test_nvfp4_packer)
autobrane_cuda_target(test_nvfp4_packer)
target_link_libraries(test_nvfp4_packer PRIVATE
  autobrane_setup
)
add_test(NAME test_nvfp4_packer COMMAND test_nvfp4_packer)
set_tests_properties(test_nvfp4_packer PROPERTIES LABELS "core;kernels")

add_executable(test_interp_xenobrane test_interp_xenobrane.cu)
autobrane_internal_includes(test_interp_xenobrane)
autobrane_cuda_target(test_interp_xenobrane)
target_link_libraries(test_interp_xenobrane PRIVATE
  autobrane_interp
)
add_test(NAME test_interp_xenobrane COMMAND test_interp_xenobrane)
set_tests_properties(test_interp_xenobrane PROPERTIES LABELS "interp")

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
