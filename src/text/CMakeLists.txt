add_library(autobrane_text STATIC
  bpe_tokenizer.cpp
)
autobrane_public_includes(autobrane_text)
autobrane_internal_includes(autobrane_text)
target_link_libraries(autobrane_text PUBLIC
  autobrane_core
  autobrane_utf8proc
  autobrane_jinja
)
