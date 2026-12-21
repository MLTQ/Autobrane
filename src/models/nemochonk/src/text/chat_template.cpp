#include "text/chat_template.h"

#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace lechaton::text {

namespace {

void append_encoded(const TekkenTokenizer& tok, std::string_view s, std::vector<std::int32_t>& dst) {
  if (s.empty()) return;
  auto ids = tok.encode(s, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
  dst.insert(dst.end(), ids.begin(), ids.end());
}

}  // namespace

std::vector<std::int32_t> format_mistral_v15_chat(
    const TekkenTokenizer& tok,
    const std::vector<ChatMessage>& messages,
    const ChatFormatOptions& opts) {
  std::vector<std::int32_t> out;
  out.push_back(tok.bos_id());

  // 1. Collect leading system messages (V7/V13/V15 emit [SYSTEM_PROMPT]...[/SYSTEM_PROMPT])
  std::string sys_combined;
  std::size_t idx = 0;
  while (idx < messages.size() && messages[idx].role == "system") {
    if (!sys_combined.empty()) sys_combined.append("\n\n");
    sys_combined.append(messages[idx].content);
    idx++;
  }
  if (!sys_combined.empty()) {
    out.push_back(tok.sys_start_id());
    append_encoded(tok, sys_combined, out);
    out.push_back(tok.sys_end_id());
  }

  // 2. Build [AVAILABLE_TOOLS] + [MODEL_SETTINGS] prefix placed before the FIRST user message (V13/V15!)
  std::vector<std::int32_t> first_user_prefix;
  if (!opts.tools_json.empty()) {
    first_user_prefix.push_back(tok.avail_tools_start_id());
    append_encoded(tok, opts.tools_json, first_user_prefix);
    first_user_prefix.push_back(tok.avail_tools_end_id());
  }
  if (!opts.reasoning_effort.empty()) {
    // Matches Python json.dumps({"reasoning_effort": effort}, ensure_ascii=False)
    const std::string settings_json =
        "{\"reasoning_effort\": \"" + opts.reasoning_effort + "\"}";
    first_user_prefix.push_back(tok.model_settings_start_id());
    append_encoded(tok, settings_json, first_user_prefix);
    first_user_prefix.push_back(tok.model_settings_end_id());
  }

  bool saw_first_user = false;
  for (; idx < messages.size(); ++idx) {
    const auto& msg = messages[idx];
    if (msg.role == "system") {
      out.push_back(tok.sys_start_id());
      append_encoded(tok, msg.content, out);
      out.push_back(tok.sys_end_id());
    } else if (msg.role == "user") {
      if (!saw_first_user) {
        saw_first_user = true;
        out.insert(out.end(), first_user_prefix.begin(), first_user_prefix.end());
      }
      out.push_back(tok.inst_start_id());
      append_encoded(tok, msg.content, out);
      out.push_back(tok.inst_end_id());
    } else if (msg.role == "assistant") {
      if (!msg.reasoning.empty()) {
        out.push_back(tok.think_start_id());
        append_encoded(tok, msg.reasoning, out);
        out.push_back(tok.think_end_id());
      }
      if (!msg.content.empty()) {
        append_encoded(tok, msg.content, out);
      }
      // V13/V15 tool calls: [TOOL_CALLS] name [ARGS] json_args (no CALL_ID!)
      for (const auto& tc : msg.tool_calls) {
        out.push_back(tok.tool_calls_id());
        append_encoded(tok, tc.name, out);
        out.push_back(tok.args_id());
        append_encoded(tok, tc.arguments_json.empty() ? "{}" : tc.arguments_json, out);
      }
      out.push_back(tok.eos_id());
    } else if (msg.role == "tool") {
      // V13/V15 tool results: [TOOL_RESULTS] content [/TOOL_RESULTS]
      out.push_back(tok.tool_results_start_id());
      append_encoded(tok, msg.content, out);
      out.push_back(tok.tool_results_end_id());
    }
  }

  // If no user message was present but settings were specified, still attach them.
  if (!saw_first_user && !first_user_prefix.empty()) {
    out.insert(out.end(), first_user_prefix.begin(), first_user_prefix.end());
  }
  (void)opts.add_generation_prompt;
  return out;
}

MistralStreamParser::MistralStreamParser(const TekkenTokenizer& tok) : tok_(tok) {}

void MistralStreamParser::finalize_current_tool(StreamDelta* delta) {
  if (cur_tool_name_.empty() && cur_tool_args_.empty()) return;
  ToolCall tc;
  // 9-char alphanumeric-like deterministic call id compatible with Mistral/OpenAI APIs
  char id_buf[32];
  std::snprintf(id_buf, sizeof(id_buf), "call_%04d", ++tool_seq_);
  tc.id = id_buf;
  tc.name = cur_tool_name_;
  tc.arguments_json = cur_tool_args_.empty() ? "{}" : cur_tool_args_;
  tool_calls_.push_back(tc);
  if (delta) {
    delta->finished_tool_call = true;
    delta->completed_tool_call = tc;
  }
  cur_tool_name_.clear();
  cur_tool_args_.clear();
}

StreamDelta MistralStreamParser::push_token(std::int32_t token_id) {
  StreamDelta d;
  if (token_id == tok_.eos_id()) {
    if (state_ == State::ToolName || state_ == State::ToolArgs) {
      finalize_current_tool(&d);
      state_ = State::Normal;
    }
    return d;
  }
  if (token_id == tok_.think_start_id()) {
    state_ = State::Thinking;
    return d;
  }
  if (token_id == tok_.think_end_id()) {
    if (state_ == State::Thinking) state_ = State::Normal;
    return d;
  }
  if (token_id == tok_.tool_calls_id()) {
    if (state_ == State::ToolName || state_ == State::ToolArgs) {
      finalize_current_tool(&d);
    }
    state_ = State::ToolName;
    return d;
  }
  if (token_id == tok_.args_id()) {
    if (state_ == State::ToolName) {
      state_ = State::ToolArgs;
    }
    return d;
  }
  if (tok_.is_special(token_id)) {
    return d;
  }

  const std::string piece = tok_.decode_token(token_id, /*skip_special_tokens=*/true);
  switch (state_) {
    case State::Thinking:
      full_reasoning_.append(piece);
      d.reasoning_delta = piece;
      break;
    case State::Normal:
      full_content_.append(piece);
      d.content_delta = piece;
      break;
    case State::ToolName:
      cur_tool_name_.append(piece);
      break;
    case State::ToolArgs:
      cur_tool_args_.append(piece);
      break;
  }
  return d;
}

std::vector<ToolCall> MistralStreamParser::flush_pending_tool_calls() {
  if (state_ == State::ToolName || state_ == State::ToolArgs) {
    finalize_current_tool(nullptr);
    state_ = State::Normal;
  }
  return tool_calls_;
}

}  // namespace lechaton::text
