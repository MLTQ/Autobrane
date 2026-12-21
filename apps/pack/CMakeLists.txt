add_executable(autobrane-pack main.cpp)
autobrane_internal_includes(autobrane-pack)
target_link_libraries(autobrane-pack PRIVATE
  autobrane_setup
  autobrane_interp
)
