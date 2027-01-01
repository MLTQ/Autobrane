add_library(autobrane_serve STATIC
  vram_coordinator.cpp
  hermes_watcher.cpp
  steering_store.cpp
  emotion_service.cpp
  xenobrane_service.cpp
  concept_library_service.cpp
  causal_lens_service.cpp
  loom_service.cpp
  server.cpp
)
autobrane_public_includes(autobrane_serve)
autobrane_internal_includes(autobrane_serve)
target_link_libraries(autobrane_serve PUBLIC
  autobrane_core
  autobrane_setup
  autobrane_interp
  httplib::httplib
  SQLite::SQLite3
)
