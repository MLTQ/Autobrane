add_executable(autobrane-ctl main.cpp)
autobrane_internal_includes(autobrane-ctl)
target_link_libraries(autobrane-ctl PRIVATE
  httplib::httplib
  nlohmann_json::nlohmann_json
)
