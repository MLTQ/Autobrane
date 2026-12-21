#pragma once

// Qwen4 chat formatting (<|im_start|>/<|im_end|>, thinking mode, tools, vision, <think>/<tool_call> stream parser).

#include "text/image_processor.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qwunner::text {

struct ChatOptions {
  bool enable_thinking = true;
  std::string reasoning_effort;  // "", "off", "low", "high", "xhigh"
};

struct ToolCall {
  int index = 0;
  std::string id;
  std::string name;
  std::string arguments;  // JSON-encoded object string
};

struct StreamDelta {
  std::string reasoning_content;
  std::string content;
  std::vector<ToolCall> tool_calls;
};

class StreamParser {
 public:
  StreamParser(const Tokenizer& tok, bool start_in_thinking, std::vector<std::int32_t> stop_ids,
               nlohmann::json tools = nlohmann::json(), std::vector<std::string> stop_strings = {});

  StreamDelta feed(std::int32_t token_id);
  StreamDelta finish();
  [[nodiscard]] bool finished() const noexcept { return finished_; }
  [[nodiscard]] bool has_tool_calls() const noexcept { return tool_call_count_ > 0; }

 private:
  ToolCall parse_tool_call_body(std::string_view body);

  const Tokenizer& tok_;
  bool in_thinking_ = false;
  bool in_tool_call_ = false;
  bool strip_leading_nl_ = false;
  bool finished_ = false;
  int tool_call_count_ = 0;
  std::vector<std::int32_t> stop_ids_;
  std::vector<std::string> stop_strings_;
  nlohmann::json tools_;
  std::string pending_;
  std::string tool_buf_;
};

class ChatFormat {
 public:
  static ChatFormat load(const std::filesystem::path& model_dir);
  explicit ChatFormat(Tokenizer tok);

  [[nodiscard]] std::vector<std::int32_t> render(const nlohmann::json& messages,
                                                 const ChatOptions& opt = {}) const;
  [[nodiscard]] std::vector<std::int32_t> render(const nlohmann::json& messages,
                                                 const nlohmann::json& tools,
                                                 const ChatOptions& opt = {}) const;
  [[nodiscard]] ExpandedVisionPrompt render_multimodal(
      const nlohmann::json& messages,
      const nlohmann::json& tools = nlohmann::json(),
      const ChatOptions& opt = {},
      const ImageProcessOptions& img_opt = {}) const;
  [[nodiscard]] std::vector<std::int32_t> stop_ids() const;
  [[nodiscard]] StreamParser parser(const ChatOptions& opt = {},
                                    const nlohmann::json& tools = nlohmann::json(),
                                    std::vector<std::string> stop_strings = {}) const;
  [[nodiscard]] const Tokenizer& tokenizer() const noexcept { return tok_; }

 private:
  Tokenizer tok_;
  std::vector<std::int32_t> stop_ids_;
};

}  // namespace qwunner::text
