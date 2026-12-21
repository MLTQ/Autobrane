add_executable(autobrane-bench main.cpp)
autobrane_internal_includes(autobrane-bench)
target_link_libraries(autobrane-bench PRIVATE
  autobrane_models
  autobrane_serve
)
