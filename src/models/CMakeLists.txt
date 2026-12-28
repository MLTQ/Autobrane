add_library(autobrane_models STATIC
  registry.cpp
  builtin_backends.cpp
)
autobrane_public_includes(autobrane_models)
autobrane_internal_includes(autobrane_models)
target_link_libraries(autobrane_models PUBLIC
  autobrane_core
  autobrane_cache
  autobrane_interp
)

if(ENABLE_CASCADE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/nemotron_cascade/CMakeLists.txt)
  add_subdirectory(nemotron_cascade)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_cascade)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_CASCADE=1)
endif()

if(ENABLE_MUSE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/muse_glimmer/CMakeLists.txt)
  add_subdirectory(muse_glimmer)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_muse)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_MUSE=1)
endif()

if(ENABLE_NEMOCHONK AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk/CMakeLists.txt)
  add_subdirectory(nemochonk)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_nemochonk)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_NEMOCHONK=1)
endif()

if(ENABLE_QWEN4 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4/CMakeLists.txt)
  add_subdirectory(qwen4)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_qwen4)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_QWEN4=1)
endif()

if(ENABLE_DEEPSEEK AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek_v4/CMakeLists.txt)
  add_subdirectory(deepseek_v4)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_deepseek)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_DEEPSEEK=1)
endif()

if(ENABLE_INKLING AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/inkling/CMakeLists.txt)
  add_subdirectory(inkling)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_inkling)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_INKLING=1)
endif()

if(ENABLE_CHOIR AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/choir/CMakeLists.txt)
  add_subdirectory(choir)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_choir)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_CHOIR=1)
endif()

if(ENABLE_DAUGHTER AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/daughter/CMakeLists.txt)
  add_subdirectory(daughter)
  target_link_libraries(autobrane_models PUBLIC autobrane_model_daughter)
  target_compile_definitions(autobrane_models PRIVATE AUTOBRANE_ENABLE_DAUGHTER=1)
endif()
