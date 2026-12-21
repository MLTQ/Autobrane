#include "text/chat_template.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <set>
#include <sstream>
#include <stdexcept>

namespace mask::text {
namespace {

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
  std::size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

std::string esc(std::string_view v) {
  std::string s(v);
  s = replace_all(std::move(s), "<|", "< |");
  s = replace_all(std::move(s), "<image>", "< image>");
  s = replace_all(std::move(s), "<video>", "< video>");
  return s;
}

std::string esc_header(std::string_view v) {
  std::string s = esc(v);
  s = replace_all(std::move(s), "\r", " ");
  s = replace_all(std::move(s), "\n", " ");
  return s;
}

std::string esc_attr(std::string_view v) {
  std::string s = esc_header(v);
  s = replace_all(std::move(s), "&", "&amp;");
  s = replace_all(std::move(s), "\"", "&quot;");
  s = replace_all(std::move(s), "'", "&#39;");
  s = replace_all(std::move(s), "<", "&lt;");
  s = replace_all(std::move(s), ">", "&gt;");
  return s;
}

std::string unescape_xml_attr(std::string_view v) {
  std::string s(v);
  s = replace_all(std::move(s), "&lt;", "<");
  s = replace_all(std::move(s), "&gt;", ">");
  s = replace_all(std::move(s), "&quot;", "\"");
  s = replace_all(std::move(s), "&#39;", "'");
  s = replace_all(std::move(s), "&amp;", "&");
  return s;
}

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string today_iso_date() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  localtime_r(&now, &tm_buf);
  char buf[16];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm_buf);
  return std::string(buf);
}

std::string trim_copy(std::string_view s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

// Escape text content EXCEPT keeping Muse multimodal placeholders (`<|patch|>`, `<|video|>`,
// `<|image_start|>`, `<|image_end|>`, `<|vid_start|>`, `<|vid_end|>`, `<|vid_frame_separator|>`).
std::string esc_preserving_media_tokens(std::string_view v) {
  static constexpr std::string_view kKeep[] = {
      "<|image_start|>", "<|image_end|>", "<|patch|>",
      "<|vid_start|>",   "<|vid_end|>",   "<|vid_frame_separator|>", "<|video|>",
  };
  std::string out;
  out.reserve(v.size());
  std::size_t pos = 0;
  while (pos < v.size()) {
    std::size_t hit = v.find("<|", pos);
    if (hit == std::string_view::npos) {
      out.append(esc(v.substr(pos)));
      break;
    }
    if (hit > pos) out.append(esc(v.substr(pos, hit - pos)));
    bool matched = false;
    for (auto tok : kKeep) {
      if (v.substr(hit, tok.size()) == tok) {
        out.append(tok);
        pos = hit + tok.size();
        matched = true;
        break;
      }
    }
    if (!matched) {
      out.append("< |");
      pos = hit + 2;
    }
  }
  return out;
}

std::string render_atem_call(const ChatToolCall& tc) {
  std::ostringstream oss;
  oss << "<atem:function_calls>\n<atem:invoke name=\"" << esc_attr(tc.name) << "\">\n";
  nlohmann::json args = nlohmann::json::object();
  if (!tc.arguments_json.empty()) {
    try {
      args = nlohmann::json::parse(tc.arguments_json);
    } catch (...) {
      args = nlohmann::json::object();
    }
  }
  if (args.is_object()) {
    for (auto it = args.begin(); it != args.end(); ++it) {
      oss << "<atem:parameter name=\"" << esc_attr(it.key()) << "\">";
      if (it.value().is_boolean()) {
        oss << (it.value().get<bool>() ? "true" : "false");
      } else if (it.value().is_null()) {
        oss << "null";
      } else if (it.value().is_string()) {
        oss << esc(it.value().get<std::string>());
      } else {
        oss << esc(it.value().dump());
      }
      oss << "</atem:parameter>\n";
    }
  }
  oss << "</atem:invoke>\n</atem:function_calls>";
  return oss.str();
}

std::string render_fn_line(const std::string& name, const nlohmann::json& fn) {
  const std::string desc = fn.contains("description") && fn["description"].is_string()
                               ? fn["description"].get<std::string>()
                               : "";
  nlohmann::json p = fn.contains("parameters") && fn["parameters"].is_object()
                         ? fn["parameters"]
                         : nlohmann::json::object();
  std::string p_str;
  if (p.empty()) {
    p_str = R"({"type": "object", "properties": {}, "additionalProperties": false})";
  } else if (!p.contains("additionalProperties")) {
    p_str = p.dump();
    if (!p_str.empty() && p_str.back() == '}') {
      p_str.pop_back();
      p_str += R"(, "additionalProperties": false})";
    }
  } else {
    p_str = p.dump();
  }
  return "\n{\"name\": " + esc(nlohmann::json(name).dump()) +
         ", \"description\": " + esc(nlohmann::json(desc).dump()) +
         ", \"parameters\": " + esc(p_str) + "}";
}

std::string render_tool_defs(const nlohmann::json& tools) {
  std::ostringstream oss;
  oss << "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      << "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      << "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
      << "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
      << "...\n</atem:invoke>\n</atem:function_calls>\n\n"
      << "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
      << "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
      << "Here are the functions available in JSONSchema format:\n";

  std::string meta;
  std::string fns;
  bool loose = false;
  for (const auto& tool : tools) {
    if (!tool.is_object()) continue;
    const nlohmann::json& fn = (tool.contains("function") && tool["function"].is_object())
                                   ? tool["function"]
                                   : tool;
    if (!loose) {
      meta += "\n{\"name\": \"\", \"description\": \"\"}";
      loose = true;
    }
    const std::string name = fn.value("name", "");
    fns += render_fn_line(name, fn);
  }
  oss << "// Tool metadata" << meta << "\n// Function schemas" << fns << "\n\n"
      << "Here are examples of how to call functions in the tool set. To make parallel tool calls, "
      << "emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
      << "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
      << "rather than `example_tool_name_1.example_function_name_1`)\n\n"
      << "to=example_tool_name_1.example_function_name_1\n\n"
      << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      << "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      << "</atem:invoke>\n</atem:function_calls>\n\n"
      << "to=example_tool_name_2.example_function_name_2\n\n"
      << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      << "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
      << "that can span\n\"multiple\" lines\n</atem:parameter>\n"
      << "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      << "</atem:invoke>\n</atem:function_calls>\n\n"
      << "Tool Use Constraints:\n"
      << "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, "
      << "emit them across separate messages in the same assistant turn, one per message.";
  return oss.str();
}

std::string render_valid_recipients(const nlohmann::json& tools) {
  std::ostringstream oss;
  std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
  oss << "Use the appropriate recipient for each message:\n\n"
      << "- \"self\": private reasoning and tool planning.\n"
      << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
         "including messages sent to the user before or between tool calls.\n";
  if (tools.is_array() && !tools.empty()) {
    std::string first_name;
    for (const auto& tool : tools) {
      if (!tool.is_object()) continue;
      const auto& fn = (tool.contains("function") && tool["function"].is_object())
                           ? tool["function"]
                           : tool;
      if (fn.contains("name") && fn["name"].is_string()) {
        first_name = fn["name"].get<std::string>();
        break;
      }
    }
    if (!first_name.empty()) {
      recipients.push_back("\"[func_name] (e.g., " + esc_header(first_name) + ")\"");
    }
    oss << "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  recipients.push_back("\"user\"");
  oss << "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
         "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
      << "# Valid recipients: ";
  for (std::size_t i = 0; i < recipients.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << recipients[i];
  }
  oss << ".";
  return oss.str();
}

}  // namespace

int reasoning_effort_to_strength(std::string_view effort) {
  if (effort == "low") return 8;
  if (effort == "medium") return 32;
  if (effort == "high") return 256;
  if (effort == "xhigh" || effort.empty()) return 512;
  throw std::invalid_argument("Unsupported reasoning_effort: '" + std::string(effort) +
                              "'. Expected one of: low, medium, high, xhigh.");
}

std::string render_muse_chat_prompt(const std::vector<ChatMessage>& messages,
                                    const ChatRenderOptions& opts) {
  const int strength = reasoning_effort_to_strength(opts.reasoning_effort);
  const std::string cur_date = opts.current_date.empty() ? today_iso_date() : opts.current_date;

  std::string instructions;
  std::size_t start_idx = 0;
  if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
    instructions = esc_preserving_media_tokens(messages[0].content);
    instructions = replace_all(std::move(instructions), "Reasoning effort", "Reasoning strength");
    instructions = replace_all(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
    instructions = replace_all(std::move(instructions), "reasoning effort", "reasoning strength");
    instructions = replace_all(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
    start_idx = 1;
  }

  std::vector<std::string> sys_parts;
  sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
  sys_parts.push_back("Knowledge cutoff: " + opts.cutoff_date + ".");
  if (!cur_date.empty()) {
    sys_parts.push_back("Current date: " + cur_date + ".");
  }
  if (!instructions.empty()) {
    sys_parts.push_back(instructions);
  }
  if (opts.tools.is_array() && !opts.tools.empty()) {
    sys_parts.push_back(render_tool_defs(opts.tools));
  }
  if (opts.response_format.is_object() &&
      opts.response_format.value("type", "") == "json_schema" &&
      opts.response_format.contains("json_schema") &&
      opts.response_format["json_schema"].is_object() &&
      opts.response_format["json_schema"].contains("schema")) {
    sys_parts.push_back(
        "In your final response to the user's latest message the output must adhere to the following json schema: " +
        esc(opts.response_format["json_schema"]["schema"].dump()));
  }
  if (to_lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
    sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
  }
  sys_parts.push_back(render_valid_recipients(opts.tools));

  std::ostringstream out;
  out << "<|begin_of_text|><|start|>system<|message|>";
  for (std::size_t i = 0; i < sys_parts.size(); ++i) {
    if (i > 0) out << "\n\n";
    out << sys_parts[i];
  }
  out << "<|eot|>";

  for (std::size_t i = start_idx; i < messages.size(); ++i) {
    const auto& m = messages[i];
    const bool next_same_role = (i + 1 < messages.size() && messages[i + 1].role == m.role);
    const std::string end_tok = next_same_role ? "<|eom|>" : "<|eot|>";

    if (m.role == "system" || m.role == "developer") {
      out << "<|start|>" << m.role << "<|message|>" << esc_preserving_media_tokens(m.content) << "<|eot|>";
    } else if (m.role == "user") {
      out << "<|start|>user<|message|>" << esc_preserving_media_tokens(m.content) << "<|eot|>";
    } else if (m.role == "tool") {
      std::string tname = m.tool_name;
      if (tname.empty() && !m.tool_call_id.empty()) {
        for (const auto& prev : messages) {
          for (const auto& tc : prev.tool_calls) {
            if (tc.id == m.tool_call_id) {
              tname = tc.name;
              break;
            }
          }
          if (!tname.empty()) break;
        }
        if (tname.empty()) tname = m.tool_call_id;
      }
      if (tname.empty()) tname = "tool";
      out << "<|start|>tool " << esc_header(tname) << "<|message|><tool_output name=\""
          << esc_attr(tname) << "\">\n"
          << esc_preserving_media_tokens(m.content) << "\n</tool_output><|eot|>";
    } else if (m.role == "assistant") {
      if (!m.reasoning_content.empty()) {
        out << "<|start|>assistant to=self<|message|>" << esc(m.reasoning_content) << "<|eom|>";
      }
      const std::string body = esc_preserving_media_tokens(m.content);
      if (!m.tool_calls.empty()) {
        if (!body.empty()) {
          out << "<|start|>assistant to=commentary<|message|>" << body << "<|eom|>";
        }
        for (std::size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
          const auto& tc = m.tool_calls[ti];
          out << "<|start|>assistant to=" << esc_header(tc.name) << "<|message|>"
              << render_atem_call(tc)
              << ((ti + 1 == m.tool_calls.size()) ? end_tok : "<|eom|>");
        }
      } else if (!body.empty() || m.reasoning_content.empty()) {
        const std::string rec = m.recipient.empty() ? "user" : m.recipient;
        const bool end_turn = (rec == "user");
        out << "<|start|>assistant to=" << esc_header(rec) << "<|message|>" << body
            << (end_turn ? "<|eot|>" : "<|eom|>");
      }
    }
  }

  if (opts.add_generation_prompt) {
    out << "<|start|>assistant";
  }
  return out.str();
}

std::vector<ChatToolCall> parse_atem_function_calls(std::string_view text,
                                                    std::string_view default_name,
                                                    int& call_counter) {
  std::vector<ChatToolCall> out;
  std::size_t pos = 0;
  while (true) {
    const std::size_t inv = text.find("<atem:invoke", pos);
    if (inv == std::string_view::npos) break;
    const std::size_t gt = text.find('>', inv);
    if (gt == std::string_view::npos) break;
    const std::size_t end_inv = text.find("</atem:invoke>", gt + 1);
    const std::size_t body_end = (end_inv == std::string_view::npos) ? text.size() : end_inv;

    // Extract name="..."
    std::string fn_name(default_name);
    const std::string_view open_tag = text.substr(inv, gt - inv);
    const std::size_t np = open_tag.find("name=\"");
    if (np != std::string_view::npos) {
      const std::size_t q2 = open_tag.find('"', np + 6);
      if (q2 != std::string_view::npos) {
        fn_name = unescape_xml_attr(open_tag.substr(np + 6, q2 - (np + 6)));
      }
    }

    nlohmann::json args = nlohmann::json::object();
    std::size_t p = gt + 1;
    while (p < body_end) {
      const std::size_t ps = text.find("<atem:parameter", p);
      if (ps == std::string_view::npos || ps >= body_end) break;
      const std::size_t pgt = text.find('>', ps);
      if (pgt == std::string_view::npos || pgt >= body_end) break;
      const std::size_t pe = text.find("</atem:parameter>", pgt + 1);
      if (pe == std::string_view::npos || pe > body_end) break;

      const std::string_view ptag = text.substr(ps, pgt - ps);
      std::string key;
      const std::size_t knp = ptag.find("name=\"");
      if (knp != std::string_view::npos) {
        const std::size_t kq2 = ptag.find('"', knp + 6);
        if (kq2 != std::string_view::npos) {
          key = unescape_xml_attr(ptag.substr(knp + 6, kq2 - (knp + 6)));
        }
      }
      const std::string raw_val(text.substr(pgt + 1, pe - (pgt + 1)));
      if (!key.empty()) {
        // Parse JSON objects/arrays/bools/numbers/null if exact JSON, else keep raw string unstripped.
        const std::string trimmed = trim_copy(raw_val);
        bool parsed_json = false;
        if (!trimmed.empty() &&
            (trimmed[0] == '{' || trimmed[0] == '[' || trimmed == "true" ||
             trimmed == "false" || trimmed == "null" ||
             (trimmed[0] == '-' || std::isdigit(static_cast<unsigned char>(trimmed[0]))))) {
          try {
            auto parsed = nlohmann::json::parse(trimmed);
            // Keep scalar strings with leading/trailing spaces verbatim; only accept non-string JSON when trimmed == raw_val
            if (trimmed == raw_val) {
              args[key] = std::move(parsed);
              parsed_json = true;
            }
          } catch (...) {
          }
        }
        if (!parsed_json) {
          args[key] = raw_val;
        }
      }
      p = pe + 17;  // strlen("</atem:parameter>")
    }

    ChatToolCall tc;
    tc.id = "call_mask_" + std::to_string(++call_counter);
    tc.name = std::move(fn_name);
    tc.arguments_json = args.dump();
    out.push_back(std::move(tc));

    if (end_inv == std::string_view::npos) break;
    pos = end_inv + 14;  // strlen("</atem:invoke>")
  }
  return out;
}

void MuseStreamParser::enter_body() {
  state_ = State::Body;
  tool_name_.clear();
  tool_body_.clear();

  const std::size_t eq = header_buf_.find("to=");
  if (eq != std::string::npos) {
    const std::string rec = trim_copy(header_buf_.substr(eq + 3));
    if (rec == "self") {
      channel_ = Channel::Self;
    } else if (rec == "user") {
      channel_ = Channel::User;
    } else if (rec == "commentary") {
      channel_ = Channel::Commentary;
    } else if (!rec.empty()) {
      channel_ = Channel::Tool;
      tool_name_ = rec;
    } else {
      channel_ = Channel::User;
    }
  } else {
    channel_ = Channel::User;
  }
  header_buf_.clear();
}

void MuseStreamParser::flush_tool_body(ParsedDelta& out) {
  if (channel_ == Channel::Tool && !tool_body_.empty()) {
    auto calls = parse_atem_function_calls(tool_body_, tool_name_, tool_counter_);
    for (auto& tc : calls) {
      tool_calls_.push_back(tc);
      out.completed_tool_calls.push_back(std::move(tc));
    }
    tool_body_.clear();
  }
}

ParsedDelta MuseStreamParser::push_piece(std::string_view piece) {
  ParsedDelta d;
  if (piece.empty()) {
    d.in_thinking = in_thinking();
    return d;
  }

  if (piece == "<|eot|>" || piece == "<|end_of_text|>") {
    flush_tool_body(d);
    state_ = State::Header;
    channel_ = Channel::Unknown;
    header_buf_.clear();
    d.turn_finished = true;
    d.in_thinking = false;
    return d;
  }
  if (piece == "<|eom|>") {
    flush_tool_body(d);
    state_ = State::Header;
    channel_ = Channel::Unknown;
    header_buf_.clear();
    d.in_thinking = false;
    return d;
  }
  if (piece == "<|start|>") {
    flush_tool_body(d);
    state_ = State::Header;
    channel_ = Channel::Unknown;
    header_buf_.clear();
    d.in_thinking = false;
    return d;
  }
  if (piece == "<|message|>") {
    enter_body();
    d.in_thinking = in_thinking();
    return d;
  }

  if (state_ == State::Header) {
    header_buf_.append(piece);
    d.in_thinking = false;
    return d;
  }

  switch (channel_) {
    case Channel::Self:
      full_reasoning_.append(piece);
      d.reasoning_delta.append(piece);
      break;
    case Channel::Commentary:
      full_commentary_.append(piece);
      d.commentary_delta.append(piece);
      break;
    case Channel::Tool:
      tool_body_.append(piece);
      break;
    case Channel::User:
    case Channel::Unknown:
      full_content_.append(piece);
      d.content_delta.append(piece);
      break;
  }
  d.in_thinking = in_thinking();
  return d;
}

ParsedDelta MuseStreamParser::finish() {
  ParsedDelta d;
  flush_tool_body(d);
  d.turn_finished = true;
  d.in_thinking = false;
  return d;
}

}  // namespace mask::text
