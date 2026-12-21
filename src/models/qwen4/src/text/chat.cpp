#include "text/chat.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace qwunner::text {
namespace {

// Returns the largest prefix length <= `max_flush` that does not split a UTF-8 codepoint.
std::size_t utf8_safe_prefix(std::string_view s, std::size_t max_flush) {
  std::size_t n = std::min(max_flush, s.size());
  while (n > 0 && n < s.size() && (static_cast<unsigned char>(s[n]) & 0xC0u) == 0x80u) {
    --n;
  }
  if (n == 0) return 0;
  std::size_t i = n;
  while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) --i;
  if (i == 0) return 0;
  const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
  std::size_t expected = 1;
  if ((lead & 0x80u) == 0x00u) expected = 1;
  else if ((lead & 0xE0u) == 0xC0u) expected = 2;
  else if ((lead & 0xF0u) == 0xE0u) expected = 3;
  else if ((lead & 0xF8u) == 0xF0u) expected = 4;
  else return i - 1;
  return ((n - (i - 1)) < expected) ? (i - 1) : n;
}

std::string trim_sv(std::string_view s) {
  std::size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return std::string(s.substr(a, b - a));
}

std::string json_to_text(const nlohmann::json& v) {
  if (v.is_string()) return v.get<std::string>();
  if (v.is_null()) return {};
  return v.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string extract_content_text(const nlohmann::json& content) {
  if (content.is_null()) return {};
  if (content.is_string()) return content.get<std::string>();
  if (content.is_array()) {
    std::string out;
    for (const auto& part : content) {
      if (part.is_string()) {
        out += part.get<std::string>();
      } else if (part.is_object()) {
        const auto t_it = part.find("type");
        const bool is_text = (t_it == part.end() || t_it->is_null() ||
                              (t_it->is_string() && t_it->get<std::string>() == "text"));
        if (is_text && part.contains("text") && part["text"].is_string()) {
          out += part["text"].get<std::string>();
        }
      }
    }
    return out;
  }
  return json_to_text(content);
}

std::string schema_type_of(const nlohmann::json& schema) {
  if (!schema.is_object()) return {};
  if (auto it = schema.find("type"); it != schema.end()) {
    if (it->is_string()) return it->get<std::string>();
    if (it->is_array()) {
      for (const auto& item : *it) {
        if (item.is_string() && item.get<std::string>() != "null") return item.get<std::string>();
      }
      return "null";
    }
  }
  for (const char* uk : {"anyOf", "oneOf"}) {
    if (auto it = schema.find(uk); it != schema.end() && it->is_array()) {
      for (const auto& ch : *it) {
        std::string t = schema_type_of(ch);
        if (!t.empty() && t != "null") return t;
      }
    }
  }
  if (schema.contains("properties")) return "object";
  if (schema.contains("items")) return "array";
  return {};
}

nlohmann::json find_tool_properties(const nlohmann::json& tools, const std::string& fn_name) {
  if (!tools.is_array()) return nlohmann::json::object();
  for (const auto& t : tools) {
    if (!t.is_object()) continue;
    const nlohmann::json* fn = nullptr;
    if (t.contains("function") && t["function"].is_object()) fn = &t["function"];
    else fn = &t;
    if (fn->contains("name") && (*fn)["name"].is_string() && (*fn)["name"].get<std::string>() == fn_name) {
      if (fn->contains("parameters") && (*fn)["parameters"].is_object() &&
          (*fn)["parameters"].contains("properties") && (*fn)["parameters"]["properties"].is_object()) {
        return (*fn)["parameters"]["properties"];
      }
      return nlohmann::json::object();
    }
  }
  return nlohmann::json::object();
}

bool ascii_case_equal(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

bool find_parameter_open_before(std::string_view text, std::size_t scan, std::size_t limit,
                                std::size_t& open_end) {
  static constexpr std::string_view kParamOpen = "<parameter=";
  std::size_t cand = text.find(kParamOpen, scan);
  while (cand != std::string_view::npos && cand < limit) {
    const std::size_t nb = cand + kParamOpen.size();
    const std::size_t ne = text.find('>', nb);
    if (ne != std::string_view::npos && ne < limit && ne != nb) {
      open_end = ne + 1;
      return true;
    }
    cand = text.find(kParamOpen, cand + 1);
  }
  return false;
}

bool find_parameter_close_nested(std::string_view text, std::size_t value_begin,
                                 std::size_t& value_end) {
  static constexpr std::string_view kParamClose = "</parameter>";
  std::size_t depth = 1;
  std::size_t scan = value_begin;
  for (;;) {
    const std::size_t close = text.find(kParamClose, scan);
    if (close == std::string_view::npos) return false;
    std::size_t nested_open_end = 0;
    if (find_parameter_open_before(text, scan, close, nested_open_end)) {
      ++depth;
      scan = nested_open_end;
      continue;
    }
    --depth;
    if (depth == 0) {
      value_end = close;
      return true;
    }
    scan = close + kParamClose.size();
  }
}

// Strips leading whitespace and leaked XML closing tags that can appear between/after parallel
// `<tool_call>` blocks (e.g., stray `</think>`, `</parameter>`, `</function>`, `</tool_call>`).
void strip_leading_leaked_tool_tags(std::string& s) {
  static constexpr std::string_view kLeaked[] = {
      "</think>", "</tool_call>", "</function>", "</parameter>",
  };
  std::size_t pos = 0;
  for (;;) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
      ++pos;
    }
    bool matched = false;
    for (std::string_view tag : kLeaked) {
      if (s.size() - pos >= tag.size() && std::string_view(s).substr(pos, tag.size()) == tag) {
        pos += tag.size();
        matched = true;
        break;
      }
    }
    if (!matched) break;
  }
  if (pos > 0) s.erase(0, pos);
}

bool is_only_leaked_tool_noise(std::string_view sv) {
  std::string tmp(sv);
  strip_leading_leaked_tool_tags(tmp);
  return tmp.empty();
}

nlohmann::json decode_param_value(const std::string& raw, const nlohmann::json& schema) {
  const std::string kind = schema_type_of(schema);
  if (kind == "string") return raw;
  if (kind == "boolean") {
    const std::string t = trim_sv(raw);
    if (ascii_case_equal(t, "true")) return true;
    if (ascii_case_equal(t, "false")) return false;
  }
  try {
    auto val = nlohmann::json::parse(raw);
    if (kind == "integer") {
      if (val.is_number_integer()) return val;
      if (val.is_number_float()) {
        double d = val.get<double>();
        if (static_cast<double>(static_cast<std::int64_t>(d)) == d) return static_cast<std::int64_t>(d);
      }
      return raw;
    }
    if (kind == "number") return val.is_number() ? val : nlohmann::json(raw);
    if (kind == "boolean") return val.is_boolean() ? val : nlohmann::json(raw);
    if (kind == "object") return val.is_object() ? val : nlohmann::json(raw);
    if (kind == "array") return val.is_array() ? val : nlohmann::json(raw);
    if (kind == "null") return val.is_null() ? val : nlohmann::json(raw);
    return val;
  } catch (...) {
    return raw;
  }
}

}  // namespace

StreamParser::StreamParser(const Tokenizer& tok, bool start_in_thinking,
                           std::vector<std::int32_t> stop_ids, nlohmann::json tools,
                           std::vector<std::string> stop_strings)
    : tok_(tok),
      in_thinking_(start_in_thinking),
      stop_ids_(std::move(stop_ids)),
      stop_strings_(std::move(stop_strings)),
      tools_(std::move(tools)) {}

ToolCall StreamParser::parse_tool_call_body(std::string_view body) {
  ToolCall tc;
  tc.index = tool_call_count_++;
  tc.id = "call_qw_" + std::to_string(tc.index);

  // Normalize \r\n -> \n.
  std::string norm;
  norm.reserve(body.size());
  for (std::size_t i = 0; i < body.size(); ++i) {
    if (body[i] == '\r' && i + 1 < body.size() && body[i + 1] == '\n') continue;
    norm.push_back(body[i]);
  }

  // Primary Qwen4 XML format:
  //   <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
  const std::string_view fn_pfx = "<function=";
  const auto fn_pos = norm.find(fn_pfx);
  if (fn_pos != std::string::npos) {
    const auto fn_gt = norm.find('>', fn_pos + fn_pfx.size());
    if (fn_gt != std::string::npos) {
      tc.name = trim_sv(std::string_view(norm).substr(fn_pos + fn_pfx.size(), fn_gt - (fn_pos + fn_pfx.size())));
      auto fn_end = norm.find("</function>", fn_gt + 1);
      if (fn_end == std::string::npos) fn_end = norm.size();
      const std::string_view inner = std::string_view(norm).substr(fn_gt + 1, fn_end - (fn_gt + 1));

      const nlohmann::json props = find_tool_properties(tools_, tc.name);
      nlohmann::json args = nlohmann::json::object();

      std::size_t cur = 0;
      const std::string_view p_pfx = "<parameter=";
      const std::string_view p_end = "</parameter>";
      while (cur < inner.size()) {
        const auto p_pos = inner.find(p_pfx, cur);
        if (p_pos == std::string_view::npos) break;
        const auto p_gt = inner.find('>', p_pos + p_pfx.size());
        if (p_gt == std::string_view::npos) break;
        const std::string key = trim_sv(inner.substr(p_pos + p_pfx.size(), p_gt - (p_pos + p_pfx.size())));
        std::size_t val_start = p_gt + 1;
        if (val_start < inner.size() && inner[val_start] == '\n') ++val_start;
        std::size_t c_pos = std::string_view::npos;
        if (!find_parameter_close_nested(inner, val_start, c_pos)) break;
        std::size_t val_end = c_pos;
        if (val_end > val_start && inner[val_end - 1] == '\n') --val_end;
        const std::string raw_val(inner.substr(val_start, val_end - val_start));
        const nlohmann::json schema = props.contains(key) ? props[key] : nlohmann::json();
        args[key] = decode_param_value(raw_val, schema);
        cur = c_pos + p_end.size();
      }
      tc.arguments = args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
      return tc;
    }
  }

  // Fallback JSON format: {"name": "...", "arguments": {...}}
  try {
    auto j = nlohmann::json::parse(trim_sv(norm));
    if (j.is_object() && j.contains("name") && j["name"].is_string()) {
      tc.name = j["name"].get<std::string>();
      if (j.contains("arguments")) {
        tc.arguments = j["arguments"].is_string()
                           ? j["arguments"].get<std::string>()
                           : j["arguments"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
      } else {
        tc.arguments = "{}";
      }
      return tc;
    }
  } catch (...) {
  }

  tc.name = "unknown";
  tc.arguments = nlohmann::json({{"raw", trim_sv(norm)}}).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  return tc;
}

StreamDelta StreamParser::feed(std::int32_t token_id) {
  StreamDelta d;
  if (finished_) return d;
  for (auto sid : stop_ids_) {
    if (token_id == sid) {
      finished_ = true;
      return finish();
    }
  }
  const std::string piece = tok_.token_bytes(token_id);

  if (in_tool_call_) {
    tool_buf_ += piece;
  } else {
    pending_ += piece;
    if (strip_leading_nl_) {
      while (!pending_.empty() && pending_[0] == '\n') pending_.erase(0, 1);
      if (!pending_.empty()) strip_leading_nl_ = false;
    }
  }

  static constexpr std::string_view kOpen = "<think>";
  static constexpr std::string_view kClose = "</think>";
  static constexpr std::string_view kToolOpen = "<tool_call>";
  static constexpr std::string_view kToolClose = "</tool_call>";

  // Compute max holdback needed for stop strings when in normal content mode.
  std::size_t stop_hold = 0;
  for (const auto& ss : stop_strings_) {
    if (ss.size() > 1) stop_hold = std::max(stop_hold, ss.size() - 1);
  }

  while (true) {
    if (in_tool_call_) {
      const auto pos = tool_buf_.find(kToolClose);
      if (pos != std::string::npos) {
        d.tool_calls.push_back(parse_tool_call_body(std::string_view(tool_buf_).substr(0, pos)));
        const std::string rest = tool_buf_.substr(pos + kToolClose.size());
        tool_buf_.clear();
        in_tool_call_ = false;
        strip_leading_nl_ = true;
        pending_ = rest + pending_;
        strip_leading_leaked_tool_tags(pending_);
        if (!pending_.empty()) strip_leading_nl_ = false;
        continue;
      }
      // Recover missing `</tool_call>` between adjacent parallel calls:
      // `<tool_call><function=a>...</function>\n<tool_call><function=b>...`
      const auto fn_end = tool_buf_.find("</function>");
      if (fn_end != std::string::npos) {
        const auto next_open = tool_buf_.find(kToolOpen, fn_end + std::string_view("</function>").size());
        if (next_open != std::string::npos) {
          d.tool_calls.push_back(parse_tool_call_body(std::string_view(tool_buf_).substr(0, next_open)));
          tool_buf_.erase(0, next_open + kToolOpen.size());
          continue;
        }
      }
      break;
    }

    if (pending_.empty()) break;

    if (in_thinking_) {
      const auto pos = pending_.find(kClose);
      if (pos != std::string::npos) {
        d.reasoning_content.append(pending_, 0, pos);
        pending_.erase(0, pos + kClose.size());
        strip_leading_nl_ = true;
        while (!pending_.empty() && pending_[0] == '\n') pending_.erase(0, 1);
        if (!pending_.empty()) strip_leading_nl_ = false;
        in_thinking_ = false;
        continue;
      }
      if (pending_.size() >= kClose.size()) {
        const std::size_t flush = utf8_safe_prefix(pending_, pending_.size() - (kClose.size() - 1));
        if (flush > 0) {
          d.reasoning_content.append(pending_, 0, flush);
          pending_.erase(0, flush);
        }
      }
      break;
    }

    // After emitting >= 1 tool call, suppress stray leaked closing XML tags (e.g. `</parameter>`,
    // `</think>`, `</function>`, `</tool_call>`) between or after parallel tool-call blocks.
    if (tool_call_count_ > 0) {
      strip_leading_leaked_tool_tags(pending_);
      if (pending_.empty()) break;
    }

    // Normal content mode: check user stop strings first, then <think> and <tool_call>.
    std::size_t stop_pos = std::string::npos;
    for (const auto& ss : stop_strings_) {
      if (ss.empty()) continue;
      const auto p = pending_.find(ss);
      if (p != std::string::npos && p < stop_pos) stop_pos = p;
    }
    const auto think_pos = pending_.find(kOpen);
    const auto tool_pos = pending_.find(kToolOpen);

    if (stop_pos != std::string::npos && stop_pos <= think_pos && stop_pos <= tool_pos) {
      const std::string_view pre(pending_.data(), stop_pos);
      if (!(tool_call_count_ > 0 && is_only_leaked_tool_noise(pre))) {
        d.content.append(pre);
      }
      pending_.clear();
      finished_ = true;
      break;
    }
    if (tool_pos != std::string::npos && tool_pos < think_pos) {
      const std::string_view pre(pending_.data(), tool_pos);
      if (!(tool_call_count_ > 0 && is_only_leaked_tool_noise(pre))) {
        d.content.append(pre);
      }
      tool_buf_ = pending_.substr(tool_pos + kToolOpen.size());
      pending_.clear();
      in_tool_call_ = true;
      continue;
    }
    if (think_pos != std::string::npos) {
      d.content.append(pending_, 0, think_pos);
      pending_.erase(0, think_pos + kOpen.size());
      if (!pending_.empty() && pending_[0] == '\n') pending_.erase(0, 1);
      in_thinking_ = true;
      continue;
    }

    const std::size_t leaked_hold = (tool_call_count_ > 0) ? std::size_t(12) : std::size_t(0);
    const std::size_t hold =
        std::max<std::size_t>({kOpen.size() - 1, kToolOpen.size() - 1, stop_hold, leaked_hold});
    if (pending_.size() > hold) {
      const std::size_t flush = utf8_safe_prefix(pending_, pending_.size() - hold);
      if (flush > 0) {
        d.content.append(pending_, 0, flush);
        pending_.erase(0, flush);
      }
    }
    break;
  }
  return d;
}

StreamDelta StreamParser::finish() {
  StreamDelta d;
  if (in_tool_call_ && !tool_buf_.empty()) {
    // Emit partial/unterminated tool call only if it has a complete </function> block.
    if (tool_buf_.find("</function>") != std::string::npos) {
      d.tool_calls.push_back(parse_tool_call_body(tool_buf_));
    } else {
      d.content += "<tool_call>" + tool_buf_;
    }
    tool_buf_.clear();
    in_tool_call_ = false;
  }
  if (!pending_.empty()) {
    if (in_thinking_) {
      d.reasoning_content = std::move(pending_);
    } else {
      if (tool_call_count_ > 0) strip_leading_leaked_tool_tags(pending_);
      if (!pending_.empty()) d.content += std::move(pending_);
    }
    pending_.clear();
  }
  return d;
}

ChatFormat::ChatFormat(Tokenizer tok) : tok_(std::move(tok)) {
  if (auto id = tok_.token_id("<|im_end|>")) stop_ids_.push_back(*id);
  if (auto id = tok_.token_id("<|endoftext|>")) stop_ids_.push_back(*id);
  if (stop_ids_.empty()) stop_ids_ = {248046, 248044};
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_dir) {
  return ChatFormat(Tokenizer::load(model_dir));
}

std::vector<std::int32_t> ChatFormat::render(const nlohmann::json& messages,
                                             const ChatOptions& opt) const {
  return render(messages, nlohmann::json(), opt);
}

std::vector<std::int32_t> ChatFormat::render(const nlohmann::json& messages,
                                             const nlohmann::json& tools,
                                             const ChatOptions& opt) const {
  return render_multimodal(messages, tools, opt).token_ids;
}

ExpandedVisionPrompt ChatFormat::render_multimodal(const nlohmann::json& messages,
                                                   const nlohmann::json& tools,
                                                   const ChatOptions& opt,
                                                   const ImageProcessOptions& img_opt) const {
  std::vector<std::int32_t> ids;
  std::vector<ProcessedImage> images;
  const std::int32_t vis_start_id = tok_.token_id("<|vision_start|>").value_or(248053);
  const std::int32_t vis_end_id = tok_.token_id("<|vision_end|>").value_or(248054);
  const std::int32_t vis_pad_id = tok_.token_id("<|image_pad|>").value_or(248056);

  auto emit_special = [&](std::string_view s) {
    if (s.empty()) return;
    const auto t = tok_.encode(s, /*allow_special=*/true);
    ids.insert(ids.end(), t.begin(), t.end());
  };
  auto emit_data = [&](std::string_view s) {
    if (s.empty()) return;
    const auto t = tok_.encode(s, /*allow_special=*/false);
    ids.insert(ids.end(), t.begin(), t.end());
  };
  auto emit_image_placeholder = [&]() {
    ids.push_back(vis_start_id);
    ids.push_back(vis_pad_id);
    ids.push_back(vis_end_id);
  };
  auto emit_content = [&](const nlohmann::json& content) {
    if (content.is_null()) return;
    if (content.is_string()) {
      emit_data(content.get<std::string>());
      return;
    }
    if (!content.is_array()) {
      emit_data(json_to_text(content));
      return;
    }
    for (const auto& part : content) {
      if (part.is_string()) {
        emit_data(part.get<std::string>());
      } else if (part.is_object()) {
        const auto t_it = part.find("type");
        const std::string ptype =
            (t_it != part.end() && t_it->is_string()) ? t_it->get<std::string>() : std::string("text");
        if (ptype == "text" && part.contains("text") && part["text"].is_string()) {
          emit_data(part["text"].get<std::string>());
        } else if (ptype == "image_url" && part.contains("image_url")) {
          const auto& iu = part["image_url"];
          std::string url;
          if (iu.is_string()) {
            url = iu.get<std::string>();
          } else if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
            url = iu["url"].get<std::string>();
          } else {
            throw std::invalid_argument("image_url part must contain a string url");
          }
          images.push_back(process_image_url(url, img_opt));
          emit_image_placeholder();
        } else if (ptype == "image" && part.contains("source") && part["source"].is_object()) {
          const auto& src = part["source"];
          const std::string stype = src.value("type", "");
          if (stype == "base64" && src.contains("data") && src["data"].is_string()) {
            images.push_back(process_image_base64(src["data"].get<std::string>(), img_opt));
            emit_image_placeholder();
          } else if (stype == "url" && src.contains("url") && src["url"].is_string()) {
            images.push_back(process_image_url(src["url"].get<std::string>(), img_opt));
            emit_image_placeholder();
          } else {
            throw std::invalid_argument("unsupported image source type (expected base64 or data URL)");
          }
        }
      }
    }
  };

  // Normalize tools array (per Qwen4 encoding_qwen4.py).
  std::vector<nlohmann::json> tools_norm;
  if (tools.is_array()) {
    for (const auto& t : tools) {
      if (!t.is_object()) continue;
      if (t.contains("type") && t["type"] == "function" && t.contains("function")) {
        tools_norm.push_back(t);
      } else if (t.contains("function")) {
        tools_norm.push_back(nlohmann::json{{"type", "function"}, {"function", t["function"]}});
      } else {
        tools_norm.push_back(nlohmann::json{{"type", "function"}, {"function", t}});
      }
    }
  }

  auto emit_tools_block = [&]() {
    emit_special("# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>\n");
    for (const auto& t : tools_norm) {
      emit_data(t.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
      emit_special("\n");
    }
    emit_special("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
    emit_data("<function={function-name}>\n"
              "<parameter={parameter-name}>\n"
              "{parameter-value}\n"
              "</parameter>\n"
              "</function>\n");
    emit_special("</tool_call>");
  };

  // Build normalized message list (map developer -> system; synthesize system turn if tools present).
  std::vector<nlohmann::json> msgs;
  if (messages.is_array()) {
    for (const auto& m : messages) {
      if (m.is_object()) msgs.push_back(m);
    }
  }
  for (auto& m : msgs) {
    if (m.contains("role") && m["role"].is_string() && m["role"].get<std::string>() == "developer") {
      m["role"] = "system";
    }
  }

  int tools_target = -1;
  if (!tools_norm.empty()) {
    if (!msgs.empty() && msgs[0].contains("role") && msgs[0]["role"] == "system") {
      tools_target = 0;
    } else {
      msgs.insert(msgs.begin(), nlohmann::json{{"role", "system"}, {"content", ""}});
      tools_target = 0;
    }
  }

  for (int i = 0; i < static_cast<int>(msgs.size()); ++i) {
    const auto& m = msgs[static_cast<std::size_t>(i)];
    const std::string role = (m.contains("role") && m["role"].is_string())
                                 ? m["role"].get<std::string>()
                                 : std::string("user");
    const bool has_content = m.contains("content");

    if (role == "system") {
      const std::string content = has_content ? extract_content_text(m["content"]) : std::string();
      emit_special("<|im_start|>system\n");
      emit_data(content);
      if (i == tools_target) {
        if (!content.empty()) emit_special("\n\n");
        emit_tools_block();
      }
      emit_special("<|im_end|>\n");
    } else if (role == "tool") {
      emit_special("<|im_start|>tool\n");
      if (has_content) emit_content(m["content"]);
      emit_special("\n<|im_end|>\n");
    } else if (role == "assistant") {
      const std::string content = has_content ? extract_content_text(m["content"]) : std::string();
      emit_special("<|im_start|>assistant\n");
      std::string reasoning;
      if (m.contains("reasoning_content")) reasoning = extract_content_text(m["reasoning_content"]);
      else if (m.contains("reasoning")) reasoning = extract_content_text(m["reasoning"]);
      reasoning = trim_sv(reasoning);
      if (!reasoning.empty() || (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty())) {
        emit_special("<think>");
        emit_data(reasoning);
        emit_special("</think>");
      }
      emit_data(content);
      if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
        for (const auto& tc : m["tool_calls"]) {
          if (!tc.is_object()) continue;
          const nlohmann::json* fn = (tc.contains("function") && tc["function"].is_object()) ? &tc["function"] : &tc;
          const std::string fn_name = (fn->contains("name") && (*fn)["name"].is_string())
                                          ? (*fn)["name"].get<std::string>()
                                          : std::string();
          nlohmann::json args = nlohmann::json::object();
          if (fn->contains("arguments")) {
            if ((*fn)["arguments"].is_string()) {
              try {
                args = nlohmann::json::parse((*fn)["arguments"].get<std::string>());
              } catch (...) {
                args = nlohmann::json::object();
              }
            } else if ((*fn)["arguments"].is_object()) {
              args = (*fn)["arguments"];
            }
          }
          std::ostringstream body;
          body << "<function=" << fn_name << ">\n";
          if (args.is_object()) {
            for (auto it = args.begin(); it != args.end(); ++it) {
              body << "<parameter=" << it.key() << ">\n"
                   << json_to_text(it.value()) << "\n</parameter>\n";
            }
          }
          body << "</function>\n";
          emit_special("<tool_call>\n");
          emit_data(body.str());
          emit_special("</tool_call>");
        }
      }
      emit_special("<|im_end|>\n");
    } else {
      emit_special("<|im_start|>");
      emit_data(role);
      emit_special("\n");
      if (has_content) emit_content(m["content"]);
      emit_special("<|im_end|>\n");
    }
  }

  const bool thinking = opt.enable_thinking && opt.reasoning_effort != "off";
  emit_special("<|im_start|>assistant\n");
  if (thinking) {
    emit_special("<think>\n");
  } else {
    emit_special("<think>\n\n</think>\n\n");
  }
  return expand_vision_tokens_and_mrope(ids, std::move(images), vis_pad_id, img_opt.merge_size);
}

std::vector<std::int32_t> ChatFormat::stop_ids() const { return stop_ids_; }

StreamParser ChatFormat::parser(const ChatOptions& opt, const nlohmann::json& tools,
                                std::vector<std::string> stop_strings) const {
  const bool thinking = opt.enable_thinking && opt.reasoning_effort != "off";
  return StreamParser(tok_, thinking, stop_ids_, tools, std::move(stop_strings));
}

}  // namespace qwunner::text
