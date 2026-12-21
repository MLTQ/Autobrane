#include "text/chat_template.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_map>

namespace whalord {

namespace {

using json = nlohmann::json;

constexpr const char* kBosStr = "<｜begin▁of▁sentence｜>";
constexpr const char* kEosStr = "<｜end▁of▁sentence｜>";
constexpr const char* kSysStr = "<｜System｜>";
constexpr const char* kUserStr = "<｜User｜>";
constexpr const char* kAsstStr = "<｜Assistant｜>";
constexpr const char* kThinkStartStr = "<think>";
constexpr const char* kThinkEndStr = "</think>";
constexpr const char* kDsmlStr = "｜DSML｜";
constexpr const char* kLatestRemStr = "<｜latest_reminder｜>";
constexpr const char* kImgPlaceholder = "<｜deepseek_image｜>";

struct ContentBlock {
  std::string type;  // "text" | "image" | "tool_result" | other
  std::string text;
  std::string tool_use_id;
  std::size_t orig_order = 0;
};

struct NormMsg {
  std::string role;  // "system" | "user" | "assistant" | "latest_reminder"
  std::string content;
  std::string reasoning_content;
  std::vector<ContentBlock> content_blocks;
  json tools = json();            // array or null
  json response_format = json();  // object or null
  json tool_calls = json();       // array or null
  bool wo_eos = false;
};

std::string trim_copy(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string dump_json_utf8(const json& j) {
  return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string extract_blocks_text(const json& content_json) {
  if (content_json.is_string()) return content_json.get<std::string>();
  if (!content_json.is_array()) return "";
  std::string out;
  bool first = true;
  for (const auto& b : content_json) {
    if (!b.is_object()) continue;
    const std::string t = b.value("type", "");
    std::string part;
    if (t == "text" || t == "input_text" || t == "output_text") {
      if (b.contains("text") && b["text"].is_string()) part = b["text"].get<std::string>();
    } else if (t == "image" || t == "image_url") {
      part = kImgPlaceholder;
    } else {
      continue;
    }
    if (!first) out += "\n\n";
    out += part;
    first = false;
  }
  return out;
}

std::vector<ContentBlock> parse_content_blocks(const json& content_json) {
  std::vector<ContentBlock> out;
  if (content_json.is_array()) {
    for (const auto& b : content_json) {
      if (!b.is_object()) continue;
      ContentBlock cb;
      const std::string t = b.value("type", "");
      if (t == "text" || t == "input_text" || t == "output_text") {
        cb.type = "text";
        if (b.contains("text") && b["text"].is_string()) cb.text = b["text"].get<std::string>();
      } else if (t == "image" || t == "image_url") {
        cb.type = "image";
        cb.text = kImgPlaceholder;
      } else {
        cb.type = t.empty() ? "unknown" : t;
      }
      out.push_back(std::move(cb));
    }
  } else if (content_json.is_string()) {
    out.push_back({"text", content_json.get<std::string>(), "", 0});
  } else {
    out.push_back({"text", "", "", 0});
  }
  return out;
}

std::string qualify_tool_name(const std::string& raw_name, const json& ns_val) {
  std::string ns;
  if (ns_val.is_string()) {
    ns = ns_val.get<std::string>();
  } else if (ns_val.is_object() && ns_val.contains("name") && ns_val["name"].is_string()) {
    ns = ns_val["name"].get<std::string>();
  }
  const std::size_t sep = raw_name.find("::");
  if (sep != std::string::npos) return raw_name;
  if (!ns.empty()) return ns + "::" + raw_name;
  return raw_name;
}

int parse_effort_budget(const json& val, bool& is_none_out) {
  is_none_out = false;
  if (val.is_number_integer()) {
    return std::clamp(val.get<int>(), 1, 100);
  }
  if (val.is_string()) {
    std::string s = val.get<std::string>();
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "none") {
      is_none_out = true;
      return 75;
    }
    if (s == "minimal" || s == "low") return 50;
    if (s == "medium" || s == "high" || s == "xhigh") return 75;
    if (s == "max") return 100;
    // Allow numeric string e.g. "60"
    try {
      int n = std::stoi(s);
      return std::clamp(n, 1, 100);
    } catch (...) {
    }
  }
  return 75;
}

struct PromptBuilder {
  const Tokenizer& tok;
  std::vector<int> ids;
  std::string text;

  void emit_special(int id, const char* repr) {
    ids.push_back(id);
    text += repr;
  }

  void emit_plain(const std::string& s) {
    if (s.empty()) return;
    tok.encode_plain_into(s, ids);
    text += s;
  }

  // Emit assistant text while preserving any DeepSeek grounding tokens if present (matches encoding.py).
  void emit_assistant_plain(const std::string& s) {
    emit_plain(s);
  }
};

void emit_tools_block(PromptBuilder& pb, const json& tools_arr) {
  pb.emit_plain("## Tools\n\nYou have access to a set of tools to help answer the user's question. "
                "You can invoke tools by writing a \"<");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" calls>\" block like the following:\n\n<");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" calls>\n<");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" invoke name=\"$TOOL_NAME\">\n<");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" parameter>\n...\n</");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" invoke>\n<");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" invoke name=\"$TOOL_NAME2\">\n...\n</");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" invoke>\n</");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" calls>\n\n"
                "String parameters should be specified as is and set `string=\"true\"`. "
                "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format "
                "and set `string=\"false\"`.\n\n"
                "If thinking_mode is enabled (triggered by ");
  pb.emit_special(pb.tok.think_start_id(), kThinkStartStr);
  pb.emit_plain("), you MUST output your complete reasoning inside ");
  pb.emit_special(pb.tok.think_start_id(), kThinkStartStr);
  pb.emit_plain("...");
  pb.emit_special(pb.tok.think_end_id(), kThinkEndStr);
  pb.emit_plain(" BEFORE any tool calls or final response.\n\n"
                "Otherwise, output directly after ");
  pb.emit_special(pb.tok.think_end_id(), kThinkEndStr);
  pb.emit_plain(" with tool calls or final response.\n\n"
                "### Available Tool Schemas\n\n");

  bool first_schema = true;
  for (const auto& tool : tools_arr) {
    if (!tool.is_object()) continue;
    const json& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
    if (!fn.contains("name") || !fn["name"].is_string()) continue;
    json ns_val = json();
    if (tool.contains("namespace") && !tool["namespace"].is_null()) {
      ns_val = tool["namespace"];
    } else if (fn.contains("namespace") && !fn["namespace"].is_null()) {
      ns_val = fn["namespace"];
    }
    json schema = json::object();
    for (auto it = fn.begin(); it != fn.end(); ++it) {
      if (it.key() == "namespace") continue;
      schema[it.key()] = it.value();
    }
    schema["name"] = qualify_tool_name(fn["name"].get<std::string>(), ns_val);
    if (ns_val.is_object() && ns_val.contains("description") && ns_val["description"].is_string() &&
        !ns_val["description"].get<std::string>().empty()) {
      const std::string fn_desc = (fn.contains("description") && fn["description"].is_string())
                                      ? fn["description"].get<std::string>()
                                      : "";
      schema["description"] = ns_val["description"].get<std::string>() + "\n" + fn_desc;
    }
    if (!first_schema) pb.emit_plain("\n");
    pb.emit_plain(dump_json_utf8(schema));
    first_schema = false;
  }

  pb.emit_plain("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

void emit_assistant_tool_calls(PromptBuilder& pb, const json& tool_calls_arr) {
  if (!tool_calls_arr.is_array() || tool_calls_arr.empty()) return;

  pb.emit_plain("\n\n<");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" calls>\n");

  bool first_call = true;
  for (const auto& tc : tool_calls_arr) {
    if (!tc.is_object()) continue;
    const json& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
    if (!fn.contains("name") || !fn["name"].is_string()) continue;

    json ns_val = json();
    if (tc.contains("namespace") && !tc["namespace"].is_null()) {
      ns_val = tc["namespace"];
    } else if (fn.contains("namespace") && !fn["namespace"].is_null()) {
      ns_val = fn["namespace"];
    }
    const std::string qname = qualify_tool_name(fn["name"].get<std::string>(), ns_val);

    // Parse arguments: tolerate JSON string (OpenAI wire format), double-encoded JSON string, or JSON object.
    json args = json::object();
    if (fn.contains("arguments") && !fn["arguments"].is_null()) {
      json raw = fn["arguments"];
      for (int tries = 0; tries < 2 && raw.is_string(); ++tries) {
        const std::string s = trim_copy(raw.get<std::string>());
        if (s.empty()) {
          raw = json::object();
          break;
        }
        try {
          raw = json::parse(s);
        } catch (...) {
          break;
        }
      }
      if (raw.is_object()) {
        args = std::move(raw);
      } else if (!raw.is_null()) {
        args = json{{"arguments", raw}};
      }
    }

    if (!first_call) pb.emit_plain("\n");
    first_call = false;

    pb.emit_plain("<");
    pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
    pb.emit_plain(" invoke name=\"" + qname + "\">\n");

    bool first_param = true;
    for (auto it = args.begin(); it != args.end(); ++it) {
      if (!first_param) pb.emit_plain("\n");
      first_param = false;
      const bool is_str = it.value().is_string();
      const std::string val_str = is_str ? it.value().get<std::string>() : dump_json_utf8(it.value());
      pb.emit_plain("<");
      pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
      pb.emit_plain(" parameter name=\"" + it.key() + "\" string=\"" + (is_str ? "true" : "false") + "\">");
      pb.emit_assistant_plain(val_str);
      pb.emit_plain("</");
      pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
      pb.emit_plain(" parameter>");
    }

    if (!args.empty()) pb.emit_plain("\n");
    pb.emit_plain("</");
    pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
    pb.emit_plain(" invoke>");
  }

  pb.emit_plain("\n</");
  pb.emit_special(pb.tok.dsml_id(), kDsmlStr);
  pb.emit_plain(" calls>");
}

// Find earliest occurrence of any DSML calls-block opening tag.
// Returns {start_pos, after_open_tag_pos} or {npos, npos}.
std::pair<std::size_t, std::size_t> find_dsml_calls_open(const std::string& s, std::size_t from = 0) {
  static const char* kOpenTags[] = {
      "<｜DSML｜ calls>",
      "<｜DSML｜tool_calls>",
      "<｜DSML｜function_calls>",
      "<｜DSML｜ calls",
      "<｜DSML｜tool_calls",
      "<｜DSML｜function_calls",
  };
  std::size_t best_pos = std::string::npos;
  std::size_t best_end = std::string::npos;
  for (const char* tag : kOpenTags) {
    const std::size_t p = s.find(tag, from);
    if (p != std::string::npos && p < best_pos) {
      const std::size_t gt = s.find('>', p + std::char_traits<char>::length("<｜DSML｜"));
      if (gt != std::string::npos) {
        best_pos = p;
        best_end = gt + 1;
      }
    }
  }
  return {best_pos, best_end};
}

// Find earliest occurrence of any tag matching `<｜DSML｜[ ]<word>` or `</｜DSML｜[ ]<word>`.
bool parse_attr_value(const std::string& header, const std::string& attr_name, std::string& out_val) {
  const std::string needle = attr_name + "=\"";
  const std::size_t p = header.find(needle);
  if (p == std::string::npos) return false;
  const std::size_t vstart = p + needle.size();
  const std::size_t vend = header.find('"', vstart);
  if (vend == std::string::npos) return false;
  out_val = header.substr(vstart, vend - vstart);
  return true;
}

std::size_t find_any_of(const std::string& s, std::size_t from, const std::vector<const char*>& needles,
                        std::size_t* matched_len = nullptr) {
  std::size_t best = std::string::npos;
  std::size_t best_len = 0;
  for (const char* n : needles) {
    const std::size_t p = s.find(n, from);
    if (p != std::string::npos && p < best) {
      best = p;
      best_len = std::char_traits<char>::length(n);
    }
  }
  if (matched_len) *matched_len = best_len;
  return best;
}

}  // namespace

RenderedChatPrompt render_deepseek_v41_chat_request(
    const Tokenizer& tok,
    const json& body,
    bool add_generation_prompt) {
  RenderedChatPrompt out;

  // 1. Resolve reasoning_effort & thinking_mode (exact DeepSeek-V4.1 precedence + Hermes `reasoning` object).
  bool effort_is_none = false;
  int budget = 75;
  bool has_effort = false;
  if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
    budget = parse_effort_budget(body["reasoning_effort"], effort_is_none);
    has_effort = true;
  } else if (body.contains("reasoning") && body["reasoning"].is_object() &&
             body["reasoning"].contains("effort") && !body["reasoning"]["effort"].is_null()) {
    budget = parse_effort_budget(body["reasoning"]["effort"], effort_is_none);
    has_effort = true;
  } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
             body["chat_template_kwargs"].contains("reasoning_effort") &&
             !body["chat_template_kwargs"]["reasoning_effort"].is_null()) {
    budget = parse_effort_budget(body["chat_template_kwargs"]["reasoning_effort"], effort_is_none);
    has_effort = true;
  }

  bool thinking = true;
  bool thinking_explicit = false;
  auto apply_thinking_mode_str = [&](const std::string& tm) {
    if (tm == "thinking") {
      thinking = true;
      thinking_explicit = true;
    } else if (tm == "chat") {
      thinking = false;
      thinking_explicit = true;
    }
  };
  if (body.contains("thinking_mode") && body["thinking_mode"].is_string()) {
    apply_thinking_mode_str(body["thinking_mode"].get<std::string>());
  } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
             body["chat_template_kwargs"].contains("thinking_mode") &&
             body["chat_template_kwargs"]["thinking_mode"].is_string()) {
    apply_thinking_mode_str(body["chat_template_kwargs"]["thinking_mode"].get<std::string>());
  }
  if (!thinking_explicit && body.contains("thinking") && body["thinking"].is_boolean()) {
    thinking = body["thinking"].get<bool>();
    thinking_explicit = true;
  }
  if (!thinking_explicit && body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
    thinking = body["enable_thinking"].get<bool>();
    thinking_explicit = true;
  }
  if (!thinking_explicit && body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
      body["chat_template_kwargs"].contains("enable_thinking") &&
      body["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
    thinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
    thinking_explicit = true;
  }
  if (!thinking_explicit && body.contains("reasoning") && body["reasoning"].is_object() &&
      body["reasoning"].contains("enabled") && body["reasoning"]["enabled"].is_boolean()) {
    thinking = body["reasoning"]["enabled"].get<bool>();
    thinking_explicit = true;
  }
  if (!thinking_explicit && has_effort && effort_is_none) {
    thinking = false;
  }

  bool drop_thinking = true;
  if (body.contains("drop_thinking") && body["drop_thinking"].is_boolean()) {
    drop_thinking = body["drop_thinking"].get<bool>();
  } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
             body["chat_template_kwargs"].contains("drop_thinking") &&
             body["chat_template_kwargs"]["drop_thinking"].is_boolean()) {
    drop_thinking = body["chat_template_kwargs"]["drop_thinking"].get<bool>();
  }

  // Top-level tools (unless tool_choice == "none").
  json top_tools = json();
  bool tool_choice_none = false;
  if (body.contains("tool_choice") && body["tool_choice"].is_string() &&
      body["tool_choice"].get<std::string>() == "none") {
    tool_choice_none = true;
  }
  if (!tool_choice_none && body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
    top_tools = body["tools"];
  }

  // 2. Preprocess messages: normalize roles, merge tool messages & consecutive user turns.
  std::vector<NormMsg> msgs;
  if (body.contains("messages") && body["messages"].is_array()) {
    for (const auto& m : body["messages"]) {
      if (!m.is_object()) continue;
      std::string role = m.value("role", "user");
      if (role == "developer") role = "system";

      const json content_j = m.contains("content") ? m["content"] : json();

      if (role == "tool") {
        ContentBlock tb;
        tb.type = "tool_result";
        tb.tool_use_id = m.contains("tool_call_id") && m["tool_call_id"].is_string()
                             ? m["tool_call_id"].get<std::string>()
                             : "";
        tb.text = extract_blocks_text(content_j);
        if (!msgs.empty() && msgs.back().role == "user") {
          tb.orig_order = msgs.back().content_blocks.size();
          msgs.back().content_blocks.push_back(std::move(tb));
        } else {
          NormMsg um;
          um.role = "user";
          um.content_blocks.push_back(std::move(tb));
          msgs.push_back(std::move(um));
        }
      } else if (role == "user") {
        auto blocks = parse_content_blocks(content_j);
        if (!msgs.empty() && msgs.back().role == "user") {
          for (auto& b : blocks) {
            b.orig_order = msgs.back().content_blocks.size();
            msgs.back().content_blocks.push_back(std::move(b));
          }
        } else {
          NormMsg um;
          um.role = "user";
          for (std::size_t i = 0; i < blocks.size(); ++i) blocks[i].orig_order = i;
          um.content_blocks = std::move(blocks);
          msgs.push_back(std::move(um));
        }
      } else {
        NormMsg nm;
        nm.role = role;
        nm.content = extract_blocks_text(content_j);
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
          nm.reasoning_content = m["reasoning_content"].get<std::string>();
        } else if (m.contains("thinking") && m["thinking"].is_string()) {
          nm.reasoning_content = m["thinking"].get<std::string>();
        } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
          nm.reasoning_content = m["reasoning"].get<std::string>();
        }
        if (m.contains("tools") && m["tools"].is_array() && !m["tools"].empty()) {
          nm.tools = m["tools"];
        }
        if (m.contains("response_format") && m["response_format"].is_object()) {
          nm.response_format = m["response_format"];
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) {
          nm.tool_calls = m["tool_calls"];
        }
        nm.wo_eos = m.value("wo_eos", false);
        msgs.push_back(std::move(nm));
      }
    }
  }

  if (msgs.empty()) {
    throw std::invalid_argument("messages array is empty");
  }

  // Attach top-level tools to leading system message (or prepend an empty system message).
  if (top_tools.is_array() && !top_tools.empty()) {
    if (msgs[0].role == "system") {
      if (!msgs[0].tools.is_array() || msgs[0].tools.empty()) {
        msgs[0].tools = top_tools;
      }
    } else {
      NormMsg sm;
      sm.role = "system";
      sm.tools = top_tools;
      msgs.insert(msgs.begin(), std::move(sm));
    }
  }
  if (body.contains("response_format") && body["response_format"].is_object()) {
    const auto& rf = body["response_format"];
    if (rf.value("type", "") != "text") {
      if (msgs[0].role == "system" && msgs[0].response_format.is_null()) {
        msgs[0].response_format = rf;
      }
    }
  }

  // 3. Reorder tool_result blocks in each user turn to match preceding assistant tool_calls order.
  std::unordered_map<std::string, std::size_t> last_tc_order;
  for (auto& m : msgs) {
    if (m.role == "assistant" && m.tool_calls.is_array() && !m.tool_calls.empty()) {
      last_tc_order.clear();
      for (std::size_t i = 0; i < m.tool_calls.size(); ++i) {
        const auto& tc = m.tool_calls[i];
        std::string id;
        if (tc.contains("id") && tc["id"].is_string()) {
          id = tc["id"].get<std::string>();
        } else if (tc.contains("function") && tc["function"].is_object() &&
                   tc["function"].contains("id") && tc["function"]["id"].is_string()) {
          id = tc["function"]["id"].get<std::string>();
        }
        if (!id.empty()) last_tc_order[id] = i;
      }
    } else if (m.role == "user" && !m.content_blocks.empty() && !last_tc_order.empty()) {
      std::vector<ContentBlock> tblocks;
      for (const auto& b : m.content_blocks) {
        if (b.type == "tool_result") tblocks.push_back(b);
      }
      if (tblocks.size() > 1) {
        std::stable_sort(tblocks.begin(), tblocks.end(), [&](const ContentBlock& a, const ContentBlock& b) {
          const std::size_t oa = last_tc_order.count(a.tool_use_id) ? last_tc_order[a.tool_use_id] : 0;
          const std::size_t ob = last_tc_order.count(b.tool_use_id) ? last_tc_order[b.tool_use_id] : 0;
          return oa < ob;
        });
        std::size_t ti = 0;
        for (auto& b : m.content_blocks) {
          if (b.type == "tool_result") b = tblocks[ti++];
        }
      }
    }
  }

  // 4. Find last_user_idx & has_tools (exact V4.1 rules: mid-conversation system counts; tool-only user doesn't).
  int last_user_idx = -1;
  bool has_tools = false;
  for (int idx = 0; idx < static_cast<int>(msgs.size()); ++idx) {
    const auto& m = msgs[idx];
    bool starts_turn = (m.role == "system" && idx > 0);
    if (m.role == "user") {
      bool has_real = m.content_blocks.empty();
      for (const auto& b : m.content_blocks) {
        if (b.type == "text" || b.type == "image") {
          has_real = true;
          break;
        }
      }
      starts_turn = has_real;
    }
    if (starts_turn) last_user_idx = idx;
    if (m.tools.is_array() && !m.tools.empty()) has_tools = true;
  }
  const bool effective_drop = drop_thinking && !has_tools;

  // 5. Render tokens directly with strict control-token isolation!
  PromptBuilder pb{tok, {}, {}};
  pb.ids.reserve(512);
  pb.emit_special(tok.bos_id(), kBosStr);

  for (int idx = 0; idx < static_cast<int>(msgs.size()); ++idx) {
    const auto& m = msgs[idx];
    const bool is_last = (idx + 1 == static_cast<int>(msgs.size()));

    if (idx == 0) {
      if (thinking || m.role == "system") {
        pb.emit_special(tok.system_id(), kSysStr);
      }
      if (thinking) {
        pb.emit_plain("Reasoning Effort: " + std::to_string(budget) +
                      " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
      }
    }

    if (m.role == "system") {
      if (idx > 0) pb.emit_special(tok.system_id(), kSysStr);
      pb.emit_plain(m.content);
      if (m.tools.is_array() && !m.tools.empty()) {
        pb.emit_plain("\n\n");
        emit_tools_block(pb, m.tools);
      }
      if (m.response_format.is_object()) {
        pb.emit_plain("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" +
                      dump_json_utf8(m.response_format));
      }
      if (idx == 0 && pb.ids.size() >= 64) {
        out.system_prefix_tokens = pb.ids.size();
      }
    } else if (m.role == "user") {
      pb.emit_special(tok.user_id(), kUserStr);
      for (std::size_t bi = 0; bi < m.content_blocks.size(); ++bi) {
        if (bi > 0) pb.emit_plain("\n\n");
        const auto& b = m.content_blocks[bi];
        if (b.type == "text") {
          pb.emit_plain(b.text);
        } else if (b.type == "image") {
          const int img_id = tok.find_token_id(kImgPlaceholder);
          if (img_id >= 0) {
            pb.emit_special(img_id, kImgPlaceholder);
          } else {
            pb.emit_plain(kImgPlaceholder);
          }
        } else if (b.type == "tool_result") {
          pb.emit_plain("<tool_result>");
          pb.emit_plain(b.text);
          pb.emit_plain("</tool_result>");
        } else {
          pb.emit_plain("[Unsupported " + b.type + "]");
        }
      }
    } else if (m.role == "latest_reminder") {
      pb.emit_special(tok.latest_reminder_id(), kLatestRemStr);
      pb.emit_plain(m.content);
    } else if (m.role == "assistant") {
      if (thinking && (!effective_drop || idx > last_user_idx)) {
        pb.emit_assistant_plain(m.reasoning_content);
        pb.emit_special(tok.think_end_id(), kThinkEndStr);
      }
      pb.emit_assistant_plain(m.content);
      if (m.tool_calls.is_array() && !m.tool_calls.empty()) {
        emit_assistant_tool_calls(pb, m.tool_calls);
      }
      if (!m.wo_eos) {
        pb.emit_special(tok.eos_id(), kEosStr);
      }
    }

    // Transition tokens into next assistant turn or generation prompt.
    const bool next_is_asst = (!is_last && (msgs[idx + 1].role == "assistant" || msgs[idx + 1].role == "latest_reminder"));
    if (is_last || next_is_asst) {
      if ((m.role == "user" || (m.role == "system" && idx > 0)) && (add_generation_prompt || !is_last)) {
        pb.emit_special(tok.assistant_id(), kAsstStr);
        if (is_last) {
          // Checkpoint right after `<｜Assistant｜>` and before `<think>`/`</think>`:
          // matches BOTH thinking and chat continuations AND drop_thinking transitions!
          out.checkpoint_len = pb.ids.size();
        }
        if (thinking && (!effective_drop || idx >= last_user_idx)) {
          pb.emit_special(tok.think_start_id(), kThinkStartStr);
        } else {
          pb.emit_special(tok.think_end_id(), kThinkEndStr);
        }
      }
    }
  }

  if (out.checkpoint_len == 0 && pb.ids.size() > 1) {
    out.checkpoint_len = pb.ids.size() - 1;
  }

  out.token_ids = std::move(pb.ids);
  out.enable_thinking = thinking;
  out.reasoning_budget = budget;
  out.has_tools = has_tools;
  out.rendered_text = std::move(pb.text);
  return out;
}

ParsedCompletion parse_deepseek_v41_tool_calls(
    const std::string& raw_content,
    const std::string& id_prefix) {
  ParsedCompletion res;
  const auto [open_pos, body_start] = find_dsml_calls_open(raw_content, 0);
  if (open_pos == std::string::npos) {
    res.content = raw_content;
    return res;
  }

  // Trim up to one leading blank-line separator (`\n\n` or `\n`) right before the DSML block.
  std::string prefix = raw_content.substr(0, open_pos);
  while (!prefix.empty() && (prefix.back() == '\n' || prefix.back() == '\r')) {
    prefix.pop_back();
  }
  res.content = prefix;

  // Locate optional closing calls tag (if absent due to max_tokens truncation, parse up to EOF).
  static const std::vector<const char*> kCallsClose = {
      "</｜DSML｜ calls>",
      "</｜DSML｜tool_calls>",
      "</｜DSML｜function_calls>",
  };
  static const std::vector<const char*> kInvokeOpen = {
      "<｜DSML｜ invoke",
      "<｜DSML｜invoke",
  };
  static const std::vector<const char*> kInvokeClose = {
      "</｜DSML｜ invoke>",
      "</｜DSML｜invoke>",
  };
  static const std::vector<const char*> kParamOpen = {
      "<｜DSML｜ parameter",
      "<｜DSML｜parameter",
  };
  static const std::vector<const char*> kParamClose = {
      "</｜DSML｜ parameter>",
      "</｜DSML｜parameter>",
  };

  std::size_t close_len = 0;
  std::size_t block_end = find_any_of(raw_content, body_start, kCallsClose, &close_len);
  if (block_end == std::string::npos) block_end = raw_content.size();

  std::size_t cur = body_start;
  int call_idx = 0;
  while (cur < block_end) {
    std::size_t inv_open_len = 0;
    const std::size_t inv_pos = find_any_of(raw_content, cur, kInvokeOpen, &inv_open_len);
    if (inv_pos == std::string::npos || inv_pos >= block_end) break;

    const std::size_t hdr_end = raw_content.find('>', inv_pos + inv_open_len);
    if (hdr_end == std::string::npos || hdr_end >= block_end) break;
    const std::string inv_hdr = raw_content.substr(inv_pos + inv_open_len, hdr_end - (inv_pos + inv_open_len));
    std::string tool_name;
    if (!parse_attr_value(inv_hdr, "name", tool_name) || tool_name.empty()) {
      cur = hdr_end + 1;
      continue;
    }

    std::size_t inv_close_len = 0;
    std::size_t inv_end = find_any_of(raw_content, hdr_end + 1, kInvokeClose, &inv_close_len);
    if (inv_end == std::string::npos || inv_end > block_end) inv_end = block_end;

    json args_obj = json::object();
    std::size_t pcur = hdr_end + 1;
    while (pcur < inv_end) {
      std::size_t popen_len = 0;
      const std::size_t ppos = find_any_of(raw_content, pcur, kParamOpen, &popen_len);
      if (ppos == std::string::npos || ppos >= inv_end) break;
      const std::size_t phdr_end = raw_content.find('>', ppos + popen_len);
      if (phdr_end == std::string::npos || phdr_end >= inv_end) break;
      const std::string phdr = raw_content.substr(ppos + popen_len, phdr_end - (ppos + popen_len));

      std::string pname;
      std::string is_str_attr = "true";
      const bool has_name = parse_attr_value(phdr, "name", pname);
      (void)parse_attr_value(phdr, "string", is_str_attr);

      std::size_t pclose_len = 0;
      const std::size_t pend = find_any_of(raw_content, phdr_end + 1, kParamClose, &pclose_len);
      if (pend == std::string::npos || pend > inv_end) break;

      if (has_name && !pname.empty()) {
        const std::string raw_val = raw_content.substr(phdr_end + 1, pend - (phdr_end + 1));
        if (is_str_attr == "false") {
          try {
            args_obj[pname] = json::parse(raw_val);
          } catch (...) {
            const std::string trimmed = trim_copy(raw_val);
            try {
              args_obj[pname] = json::parse(trimmed);
            } catch (...) {
              args_obj[pname] = raw_val;
            }
          }
        } else {
          args_obj[pname] = raw_val;
        }
      }
      pcur = pend + pclose_len;
    }

    ParsedToolCall call;
    call.id = id_prefix + std::to_string(call_idx++);
    call.name = std::move(tool_name);
    call.arguments = dump_json_utf8(args_obj);
    res.tool_calls.push_back(std::move(call));

    cur = (inv_end < block_end) ? (inv_end + inv_close_len) : block_end;
  }

  // If no valid invoke calls were parsed (malformed / prose mention), restore raw_content cleanly.
  if (res.tool_calls.empty()) {
    res.content = raw_content;
  }
  return res;
}

void DsmlStreamSplitter::feed(const std::string& piece, std::string& safe_content_out) {
  safe_content_out.clear();
  if (piece.empty()) return;
  if (!enabled_) {
    safe_content_out = piece;
    return;
  }
  if (in_dsml_) {
    dsml_buf_ += piece;
    return;
  }

  pending_ += piece;

  // Check if the full DSML trigger `<｜DSML｜` has appeared in pending_.
  static constexpr const char* kTrigger = "<｜DSML｜";
  const std::size_t trig_pos = pending_.find(kTrigger);
  if (trig_pos != std::string::npos) {
    // Strip any immediately preceding blank-line separator before `<｜DSML｜` into pre_dsml_ws_
    // so content before tool calls doesn't end with dangling `\n\n`, while keeping exact fallback!
    std::size_t ws_start = trig_pos;
    while (ws_start > 0 && (pending_[ws_start - 1] == '\n' || pending_[ws_start - 1] == '\r')) {
      --ws_start;
    }
    safe_content_out = pending_.substr(0, ws_start);
    pre_dsml_ws_ = pending_.substr(ws_start, trig_pos - ws_start);
    dsml_buf_ = pending_.substr(trig_pos);
    pending_.clear();
    in_dsml_ = true;
    return;
  }

  // Compute the longest trailing suffix of pending_ that could be a prefix of `\r*\n*<｜DSML｜`.
  // Normal text tokens never match this, so 99.9% of tokens flush immediately with zero delay!
  static const std::string kTrigStr(kTrigger);
  std::size_t hold = 0;
  // Walk back over trailing `<｜DSML｜` partial prefix, plus any preceding `\n`/`\r`.
  const std::size_t max_check = std::min(pending_.size(), kTrigStr.size() - 1);
  for (std::size_t len = max_check; len >= 1; --len) {
    if (pending_.compare(pending_.size() - len, len, kTrigStr, 0, len) == 0) {
      hold = len;
      break;
    }
  }
  // Also hold trailing `\n`/`\r` right before a partial trigger (or at end of pending_ up to 4 bytes).
  std::size_t ws_pos = pending_.size() - hold;
  std::size_t ws_count = 0;
  while (ws_pos > 0 && ws_count < 4 &&
         (pending_[ws_pos - 1] == '\n' || pending_[ws_pos - 1] == '\r')) {
    --ws_pos;
    ++ws_count;
  }
  hold += ws_count;

  if (pending_.size() > hold) {
    const std::size_t emit_len = pending_.size() - hold;
    safe_content_out = pending_.substr(0, emit_len);
    pending_.erase(0, emit_len);
  }
}

ParsedCompletion DsmlStreamSplitter::finish(
    const std::string& id_prefix,
    std::string& trailing_content_out) {
  trailing_content_out.clear();
  ParsedCompletion res;
  if (!enabled_) return res;

  if (!in_dsml_) {
    trailing_content_out = std::move(pending_);
    pending_.clear();
    return res;
  }

  res = parse_deepseek_v41_tool_calls(dsml_buf_, id_prefix);
  if (res.tool_calls.empty()) {
    // False alarm (no valid invoke block) -> emit everything as normal content so nothing is lost!
    trailing_content_out = pre_dsml_ws_ + dsml_buf_;
  }
  pre_dsml_ws_.clear();
  dsml_buf_.clear();
  return res;
}

}  // namespace whalord
