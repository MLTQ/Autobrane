#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "text/tokenizer.h"

namespace whalord {

struct RenderedChatPrompt {
  std::vector<int> token_ids;
  // Exact token length right after the leading System+Tools block (0 if no substantial leading system prompt).
  // Used to pin the System+Tools KV checkpoint so new sessions / retries skip re-prefilling thousands of tokens!
  std::size_t system_prefix_tokens = 0;
  // Exact token length right before the trailing `<think>`/`</think>` token (guaranteed < token_ids.size()).
  std::size_t checkpoint_len = 0;
  bool enable_thinking = true;
  int reasoning_budget = 75;
  bool has_tools = false;
  // Optional human-readable rendered prompt (identical to decoded token_ids, useful for tests/debugging).
  std::string rendered_text;
};

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments;  // Always valid JSON object string (e.g. "{\"cmd\":\"ls\"}")
};

struct ParsedCompletion {
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
};

// Renders an OpenAI `/v1/chat/completions` JSON request body into DeepSeek-V4.1-Flash-1214 token IDs
// following the official `encoding/encoding.py` & `chat_template.jinja` spec:
//   - `<｜System｜>` + numeric `Reasoning Effort: {1..100}` header in thinking mode
//   - Leading `## Tools` DSML schema block (`<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>`)
//   - `role: "developer"` alias, multipart `content` arrays, `role: "tool"` -> `<tool_result>` merging
//     & reordering by preceding assistant `tool_calls` order
//   - Assistant `tool_calls` re-encoded into V4.1 spaced DSML blocks
//   - Control-token isolation (`encode_plain` on user/tool text so raw text can never spoof control tokens!)
RenderedChatPrompt render_deepseek_v41_chat_request(
    const Tokenizer& tok,
    const nlohmann::json& body,
    bool add_generation_prompt = true);

// Parses DeepSeek-V4.1 spaced DSML (`<｜DSML｜ calls>`) and V4/V3.2 unspaced DSML
// (`<｜DSML｜tool_calls>`, `<｜DSML｜function_calls>`) tool calls from post-`</think>` assistant text.
ParsedCompletion parse_deepseek_v41_tool_calls(
    const std::string& raw_content,
    const std::string& id_prefix = "call_wh_");

// Zero-leak streaming DSML splitter for SSE `/v1/chat/completions`:
// Emits normal content tokens immediately while holding back only the tiny suffix that could begin
// a `<｜DSML｜` block (<= 12 bytes). Once `<｜DSML｜` arrives, buffers the tool block cleanly without
// leaking DSML markup into `delta.content`, and parses structured `tool_calls` on finish().
class DsmlStreamSplitter {
 public:
  explicit DsmlStreamSplitter(bool enabled) : enabled_(enabled) {}

  void feed(const std::string& piece, std::string& safe_content_out);
  ParsedCompletion finish(const std::string& id_prefix, std::string& trailing_content_out);
  bool saw_dsml() const noexcept { return in_dsml_; }

 private:
  bool enabled_ = false;
  bool in_dsml_ = false;
  std::string pending_;
  std::string pre_dsml_ws_;
  std::string dsml_buf_;
};

}  // namespace whalord
