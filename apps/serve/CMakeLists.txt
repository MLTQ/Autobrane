add_executable(autobrane-serve main.cpp)
autobrane_internal_includes(autobrane-serve)
target_link_libraries(autobrane-serve PRIVATE
  autobrane_serve
  autobrane_models
)
