#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "text/tokenizer.h"

namespace lechaton::text {

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ChatMessage {
  std::string role;       // "system", "user", "assistant", "tool"
  std::string content;
  std::string reasoning;  // Optional assistant thinking trace ([THINK]...[/THINK])
  std::string tool_call_id;
  std::string name;
  std::vector<ToolCall> tool_calls;
};

struct ChatFormatOptions {
  std::string reasoning_effort = "high";  // "low", "high", "max", or "" (omit [MODEL_SETTINGS])
  std::string tools_json;                 // Optional JSON array string of available tools
  bool add_generation_prompt = true;
};

// Exact Mistral v15 Instruct formatter matching `mistral_common` InstructTokenizerV15:
//   <s>
//   [SYSTEM_PROMPT]system[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
//   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//   [INST]user[/INST]
//   [THINK]reasoning[/THINK]assistant_text[TOOL_CALLS]fn[ARGS]{...}</s>
//   [TOOL_RESULTS]tool_output[/TOOL_RESULTS]
std::vector<std::int32_t> format_mistral_v15_chat(
    const TekkenTokenizer& tok,
    const std::vector<ChatMessage>& messages,
    const ChatFormatOptions& opts = {});

// Streaming output delta emitted for each generated token by `MistralStreamParser`.
struct StreamDelta {
  std::string reasoning_delta;
  std::string content_delta;
  bool finished_tool_call = false;
  ToolCall completed_tool_call;
};

// Stateful token-level parser for Mistral v15 output:
//   [THINK] ... [/THINK] -> reasoning_delta
//   plain text           -> content_delta
//   [TOOL_CALLS] name [ARGS] {...} -> structured ToolCall
class MistralStreamParser {
 public:
  explicit MistralStreamParser(const TekkenTokenizer& tok);

  StreamDelta push_token(std::int32_t token_id);
  std::vector<ToolCall> flush_pending_tool_calls();

  const std::string& full_reasoning() const noexcept { return full_reasoning_; }
  const std::string& full_content() const noexcept { return full_content_; }
  const std::vector<ToolCall>& tool_calls() const noexcept { return tool_calls_; }
  bool in_thinking() const noexcept { return state_ == State::Thinking; }
  void set_thinking(bool v) noexcept { state_ = v ? State::Thinking : State::Normal; }

 private:
  enum class State { Normal, Thinking, ToolName, ToolArgs };

  void finalize_current_tool(StreamDelta* delta);

  const TekkenTokenizer& tok_;
  State state_ = State::Normal;
  std::string full_reasoning_;
  std::string full_content_;
  std::string cur_tool_name_;
  std::string cur_tool_args_;
  std::vector<ToolCall> tool_calls_;
  int tool_seq_ = 0;
};

}  // namespace lechaton::text
