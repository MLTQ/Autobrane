#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace mask::text {

struct ChatToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;  // JSON string of arguments object
};

struct ChatMessage {
  std::string role;               // "system", "developer", "user", "assistant", "tool"
  std::string content;            // Text content (may contain <|patch|> / <|video|> placeholders)
  std::string reasoning_content;  // Optional prior assistant reasoning (to=self)
  std::string recipient;          // Optional assistant recipient ("user", "commentary", "self", tool)
  std::string tool_name;          // For role=="tool"
  std::string tool_call_id;       // For role=="tool"
  std::vector<ChatToolCall> tool_calls;  // For role=="assistant"
};

struct ChatRenderOptions {
  std::string reasoning_effort = "xhigh";  // "low" (8), "medium" (32), "high" (256), "xhigh" (512)
  std::string cutoff_date = "2026-02-28";
  std::string current_date;                // Empty => today's UTC/local YYYY-MM-DD
  bool add_generation_prompt = true;
  nlohmann::json tools = nlohmann::json::array();
  nlohmann::json response_format = nullptr;
};

// Returns numeric reasoning strength (8, 32, 256, 512) or throws std::invalid_argument.
int reasoning_effort_to_strength(std::string_view effort);

// Renders Muse Glimmer 1.5 ("Muse Spark Open") prompt string matching chat_template.jinja.
std::string render_muse_chat_prompt(const std::vector<ChatMessage>& messages,
                                    const ChatRenderOptions& opts = {});

// Streaming & final output parser for Muse Glimmer 1.5 channel messages:
//   <|start|>assistant to=self<|message|>...<|eom|>
//   <|start|>assistant to=commentary<|message|>...<|eom|>
//   <|start|>assistant to=<tool><|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>
//   <|start|>assistant to=user<|message|>...<|eot|>
struct ParsedDelta {
  std::string reasoning_delta;
  std::string content_delta;
  std::string commentary_delta;
  std::vector<ChatToolCall> completed_tool_calls;
  bool in_thinking = false;
  bool turn_finished = false;
};

class MuseStreamParser {
 public:
  MuseStreamParser() = default;

  // Feed one decoded token string (including special tokens `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`).
  ParsedDelta push_piece(std::string_view piece);
  ParsedDelta finish();

  bool in_thinking() const noexcept { return channel_ == Channel::Self; }
  const std::string& full_reasoning() const noexcept { return full_reasoning_; }
  const std::string& full_content() const noexcept { return full_content_; }
  const std::string& full_commentary() const noexcept { return full_commentary_; }
  const std::vector<ChatToolCall>& tool_calls() const noexcept { return tool_calls_; }

 private:
  enum class State { Header, Body };
  enum class Channel { Unknown, Self, User, Commentary, Tool };

  void enter_body();
  void flush_tool_body(ParsedDelta& out);

  State state_ = State::Header;
  Channel channel_ = Channel::Unknown;
  std::string header_buf_;
  std::string tool_name_;
  std::string tool_body_;
  int tool_counter_ = 0;

  std::string full_reasoning_;
  std::string full_content_;
  std::string full_commentary_;
  std::vector<ChatToolCall> tool_calls_;
};

// Parse an `<atem:function_calls>` block into one or more ChatToolCalls.
std::vector<ChatToolCall> parse_atem_function_calls(std::string_view text,
                                                    std::string_view default_name,
                                                    int& call_counter);

}  // namespace mask::text
