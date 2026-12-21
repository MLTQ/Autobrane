add_executable(autobrane-inspect main.cpp)
autobrane_internal_includes(autobrane-inspect)
target_link_libraries(autobrane-inspect PRIVATE
  autobrane_models
)
