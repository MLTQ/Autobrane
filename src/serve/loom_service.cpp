#include "serve/loom_service.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace autobrane {

namespace {

using json = nlohmann::json;

uint64_t fnv1a_64(const std::string& s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

double dot_f32(const float* a, const float* b, int n) noexcept {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return acc;
}

double norm_sq_f32(const float* a, int n) noexcept {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    const double v = std::isfinite(a[i]) ? static_cast<double>(a[i]) : 0.0;
    acc += v * v;
  }
  return acc;
}

bool normalize_unit(std::vector<float>& v) noexcept {
  const double n2 = norm_sq_f32(v.data(), static_cast<int>(v.size()));
  if (n2 <= 1e-24) {
    std::fill(v.begin(), v.end(), 0.0f);
    return false;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(n2));
  for (float& x : v) x = std::isfinite(x) ? (x * inv) : 0.0f;
  return true;
}

void write_bytes_atomic(const std::filesystem::path& path, const void* data, std::size_t bytes) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  auto tmp = path;
  tmp += ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open temp file for writing: " + tmp.string());
    if (bytes > 0 && data != nullptr) {
      ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    ofs.flush();
    if (!ofs.good()) throw std::runtime_error("Failed flushing temp file: " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
}

void write_json_atomic(const std::filesystem::path& path, const json& j) {
  const std::string s = j.dump(2, ' ', false, json::error_handler_t::replace);
  write_bytes_atomic(path, s.data(), s.size());
}

// Replaces GPT/BPE space markers (Ġ = U+0120, ▁ = U+2581) with ASCII space and trims whitespace.
std::string clean_token_display(const std::string& raw) {
  std::string s;
  s.reserve(raw.size());
  for (std::size_t i = 0; i < raw.size();) {
    const unsigned char c0 = static_cast<unsigned char>(raw[i]);
    if (c0 == 0xC4u && i + 1 < raw.size() && static_cast<unsigned char>(raw[i + 1]) == 0xA0u) {
      s.push_back(' ');
      i += 2;
    } else if (c0 == 0xE2u && i + 2 < raw.size() &&
               static_cast<unsigned char>(raw[i + 1]) == 0x96u &&
               static_cast<unsigned char>(raw[i + 2]) == 0x81u) {
      s.push_back(' ');
      i += 3;
    } else {
      s.push_back(raw[i]);
      ++i;
    }
  }
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  if (b > a) return s.substr(a, b - a);
  return raw;
}

// Canonical key for lexical/case/leading-space/punctuation variant comparison.
std::string normalize_variant_key(const std::string& raw) {
  std::string s = clean_token_display(raw);
  std::size_t a = 0;
  while (a < s.size() && (std::isspace(static_cast<unsigned char>(s[a])) ||
                          std::ispunct(static_cast<unsigned char>(s[a])))) {
    ++a;
  }
  std::size_t b = s.size();
  while (b > a && (std::isspace(static_cast<unsigned char>(s[b - 1])) ||
                   std::ispunct(static_cast<unsigned char>(s[b - 1])))) {
    --b;
  }
  std::string out;
  if (b > a) {
    out.reserve(b - a);
    for (std::size_t i = a; i < b; ++i) {
      out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
  }
  // Pure punctuation / whitespace token: preserve trimmed form so unrelated punctuation doesn't collide.
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

bool is_ascii_alpha_word(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (!std::isalpha(c)) return false;
  }
  return true;
}

bool is_in_suffix_list(const std::string& suf, const std::initializer_list<const char*>& list) {
  for (const char* item : list) {
    if (suf == item) return true;
  }
  return false;
}

// Determines whether two normalized variant keys represent lexical/morphological variants
// of the same surface word (e.g., "Italy" + " italy", "Italy" + " italian", "Germany" + " German").
bool are_lexical_variants(const std::string& a, const std::string& b) {
  if (a.empty() || b.empty()) return a == b;
  if (a == b) return true;
  if (!is_ascii_alpha_word(a) || !is_ascii_alpha_word(b)) return false;

  const std::string& sh = (a.size() <= b.size()) ? a : b;
  const std::string& lo = (a.size() <= b.size()) ? b : a;
  if (sh.size() < 4) return false;

  // Direct prefix + inflectional / demonym suffix (e.g., "paris"+"ian", "america"+"n", "german"+"y")
  if (lo.size() > sh.size() && lo.compare(0, sh.size(), sh) == 0) {
    const std::string suf = lo.substr(sh.size());
    if (is_in_suffix_list(suf, {"s", "es", "ed", "ing", "n", "an", "ans", "ian", "ians", "ean",
                                "eans", "ic", "ics", "al", "ly"})) {
      return true;
    }
    if (sh.size() >= 5 && suf == "y") return true;
  }

  // Stem-vowel drop + inflectional / demonym suffix (e.g., "italy" -> "ital" + "ian" = "italian",
  // "canada" -> "canad" + "ian", "europe" -> "europ" + "ean").
  const char last = sh.back();
  if (last == 'y' || last == 'a' || last == 'e') {
    const std::string stem = sh.substr(0, sh.size() - 1);
    if (stem.size() >= 4 && lo.size() > stem.size() && lo.compare(0, stem.size(), stem) == 0) {
      const std::string rem = lo.substr(stem.size());
      if (is_in_suffix_list(rem, {"ian", "ians", "ean", "eans", "an", "ans", "ic", "ics", "ies",
                                  "ied", "ing", "ed", "es"})) {
        return true;
      }
    }
  }

  return false;
}

int find_closest_layer_slot(const std::vector<int>& layer_indices, int target_layer,
                            int num_layers) {
  if (num_layers <= 1) return 0;
  if (layer_indices.empty()) return std::clamp(target_layer, 0, num_layers - 1);
  int best_slot = 0;
  int best_dist = std::abs(layer_indices[0] - target_layer);
  const int n = std::min<int>(static_cast<int>(layer_indices.size()), num_layers);
  for (int i = 1; i < n; ++i) {
    const int d = std::abs(layer_indices[static_cast<std::size_t>(i)] - target_layer);
    if (d < best_dist) {
      best_dist = d;
      best_slot = i;
    }
  }
  return best_slot;
}

int find_closest_tap_index(const std::vector<int32_t>& tap_blocks, int target_layer, int num_taps,
                           int fallback_tap) {
  if (num_taps <= 1) return 0;
  if (tap_blocks.empty()) return std::clamp(fallback_tap, 0, num_taps - 1);
  const int n = std::min<int>(static_cast<int>(tap_blocks.size()), num_taps);
  int best_idx = 0;
  int best_dist = std::abs(static_cast<int>(tap_blocks[0]) - target_layer);
  for (int i = 1; i < n; ++i) {
    const int d = std::abs(static_cast<int>(tap_blocks[static_cast<std::size_t>(i)]) - target_layer);
    if (d < best_dist) {
      best_dist = d;
      best_idx = i;
    }
  }
  return best_idx;
}

float lookup_prob_in_topk(const std::vector<LogitLensTokenProb>& topk, int32_t token_id,
                          const std::string& norm_key) {
  float sum_exact_id = 0.0f;
  bool found_id = false;
  float sum_variant = 0.0f;
  for (const auto& tp : topk) {
    if (token_id >= 0 && tp.token_id == token_id) {
      sum_exact_id += std::max(0.0f, tp.prob);
      found_id = true;
    }
    if (!norm_key.empty() && normalize_variant_key(tp.text) == norm_key) {
      sum_variant += std::max(0.0f, tp.prob);
    }
  }
  if (found_id) return std::max(sum_exact_id, sum_variant);
  return sum_variant;
}

std::string to_lower_trimmed(const std::string& s) {
  std::string t = clean_token_display(s);
  for (char& c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return t;
}

std::string truncate_label(const std::string& raw, std::size_t max_chars = 48) {
  std::string s;
  s.reserve(std::min(raw.size(), max_chars + 4));
  bool prev_space = false;
  for (char ch : raw) {
    if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
      if (!s.empty() && !prev_space) {
        s.push_back(' ');
        prev_space = true;
      }
    } else {
      s.push_back(ch);
      prev_space = false;
    }
  }
  while (!s.empty() && s.back() == ' ') s.pop_back();
  if (s.size() <= max_chars) return s;
  std::size_t cut = max_chars;
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) --cut;
  return s.substr(0, cut) + "...";
}

int resolve_generated_start_pos(const LoomNode& node, int known_prefix_tokens,
                                const std::string& prefix_str, ModelBackend& b) {
  if (!node.ribbon.empty() && node.ribbon.front().pos == 0 && !prefix_str.empty()) {
    std::size_t acc_len = 0;
    for (const auto& col : node.ribbon) {
      acc_len += col.token_text.size();
      if (acc_len == prefix_str.size()) return col.pos + 1;
      if (acc_len > prefix_str.size()) return col.pos;
    }
    return node.ribbon.back().pos + 1;
  }
  if (known_prefix_tokens >= 0) return known_prefix_tokens;
  if (!node.ribbon.empty() && !node.text.empty()) {
    std::size_t suf_len = 0;
    for (int i = static_cast<int>(node.ribbon.size()) - 1; i >= 0; --i) {
      suf_len += node.ribbon[static_cast<std::size_t>(i)].token_text.size();
      if (suf_len >= node.text.size()) {
        return node.ribbon[static_cast<std::size_t>(i)].pos;
      }
    }
    return node.ribbon.front().pos;
  }
  if (!prefix_str.empty()) {
    try {
      return static_cast<int>(b.encode_plain_text(prefix_str).size());
    } catch (...) {
    }
  }
  return 0;
}

json build_chat_messages_for_lineage(const LoomSession& sess, const std::string& parent_node_id,
                                     const std::string& new_user_message) {
  std::unordered_map<std::string, const LoomNode*> by_id;
  by_id.reserve(sess.nodes.size());
  for (const auto& n : sess.nodes) by_id[n.node_id] = &n;

  std::vector<const LoomNode*> lineage;
  std::unordered_set<std::string> visited;
  std::string cur = parent_node_id;
  while (!cur.empty()) {
    if (!visited.insert(cur).second) break;
    auto it = by_id.find(cur);
    if (it == by_id.end()) break;
    lineage.push_back(it->second);
    cur = it->second->parent_id;
  }
  std::reverse(lineage.begin(), lineage.end());

  auto reconstruct_turn_assistant = [](const LoomNode* anchor,
                                       const LoomNode& node) -> std::string {
    const std::string full = node.prompt_prefix + node.text;
    if (anchor != nullptr && !anchor->prompt_prefix.empty()) {
      const std::string& ap = anchor->prompt_prefix;
      if (full.size() >= ap.size() && full.compare(0, ap.size(), ap) == 0) {
        return full.substr(ap.size());
      }
    }
    return node.text;
  };

  json msgs = json::array();
  const LoomNode* turn_anchor = nullptr;

  for (std::size_t i = 0; i < lineage.size(); ++i) {
    const LoomNode& node = *lineage[i];
    if (i == 0 || node.op == LoomForkOp::Root) {
      const std::string u = !node.user_turn.empty() ? node.user_turn : sess.root_prompt;
      msgs.push_back(json{{"role", "user"}, {"content", u}});
      if (!node.text.empty()) {
        msgs.push_back(json{{"role", "assistant"}, {"content", node.text}});
      }
      turn_anchor = &node;
    } else if (node.op == LoomForkOp::FollowUp) {
      if (!node.user_turn.empty()) {
        msgs.push_back(json{{"role", "user"}, {"content", node.user_turn}});
      }
      if (!node.text.empty()) {
        msgs.push_back(json{{"role", "assistant"}, {"content", node.text}});
      }
      turn_anchor = &node;
    } else {
      const std::string asst = reconstruct_turn_assistant(turn_anchor, node);
      if (!asst.empty()) {
        if (!msgs.empty() && msgs.back().value("role", "") == "assistant") {
          msgs.back()["content"] = asst;
        } else {
          msgs.push_back(json{{"role", "assistant"}, {"content", asst}});
        }
      }
    }
  }

  msgs.push_back(json{{"role", "user"}, {"content", new_user_message}});
  return msgs;
}

struct ParentSplit {
  std::string prefix;
  std::string post_fork_text;
  std::vector<int32_t> post_fork_ids;
  int resolved_fork_pos = 0;
  int ribbon_idx = -1;
};

ParentSplit reconstruct_parent_split(const LoomNode& parent, int req_fork_pos) {
  ParentSplit out;
  const std::string parent_full = parent.prompt_prefix + parent.text;

  if (!parent.ribbon.empty()) {
    int idx = static_cast<int>(parent.ribbon.size()) - 1;
    if (req_fork_pos >= 0) {
      bool matched_pos = false;
      for (int i = 0; i < static_cast<int>(parent.ribbon.size()); ++i) {
        if (parent.ribbon[static_cast<std::size_t>(i)].pos == req_fork_pos) {
          idx = i;
          matched_pos = true;
          break;
        }
      }
      if (!matched_pos) {
        idx = std::clamp(req_fork_pos, 0, static_cast<int>(parent.ribbon.size()) - 1);
      }
    }

    out.ribbon_idx = idx;
    out.resolved_fork_pos = parent.ribbon[static_cast<std::size_t>(idx)].pos;

    std::string ribbon_up_to;
    std::string ribbon_all;
    for (int i = 0; i < static_cast<int>(parent.ribbon.size()); ++i) {
      const auto& col = parent.ribbon[static_cast<std::size_t>(i)];
      ribbon_all += col.token_text;
      if (i <= idx) {
        ribbon_up_to += col.token_text;
      } else {
        out.post_fork_text += col.token_text;
        if (col.token_id >= 0) out.post_fork_ids.push_back(col.token_id);
      }
    }

    if (parent.ribbon[0].pos == 0) {
      out.prefix = !ribbon_up_to.empty() ? ribbon_up_to : parent.prompt_prefix;
    } else {
      // Ribbon covers a trailing window of parent_full; recover exact head preceding ribbon[0].
      std::string head;
      if (parent_full.size() >= ribbon_all.size() &&
          parent_full.compare(parent_full.size() - ribbon_all.size(), ribbon_all.size(),
                              ribbon_all) == 0) {
        head = parent_full.substr(0, parent_full.size() - ribbon_all.size());
      } else {
        const auto pos = parent_full.rfind(ribbon_all);
        if (pos != std::string::npos) {
          head = parent_full.substr(0, pos);
        } else {
          head = parent.prompt_prefix;
        }
      }
      out.prefix = head + ribbon_up_to;
    }
    return out;
  }

  out.resolved_fork_pos = std::max(0, req_fork_pos);
  out.prefix = parent_full;
  return out;
}

struct GenOutput {
  std::string text;
  std::string reasoning;
  float mean_perplexity = 1.0f;
  int generated_tokens = 0;
};

struct LiveMirrorContext {
  LiveOutputHub* hub = nullptr;
  std::string endpoint;
  std::string model_id;
  std::string model_key;
  std::string prompt_preview;
  int prompt_tokens = 0;
};

LiveMirrorContext make_live_ctx(LiveOutputHub* hub, const std::string& endpoint,
                                const ModelBackend& b, const std::string& model_key,
                                const std::string& prompt_preview, int prompt_tokens = 0) {
  LiveMirrorContext ctx;
  ctx.hub = hub;
  if (!hub) return ctx;
  const ModelInfo mi = b.info();
  ctx.endpoint = endpoint;
  ctx.model_id = !mi.model_id.empty() ? mi.model_id : model_key;
  ctx.model_key = model_key;
  ctx.prompt_preview = prompt_preview;
  ctx.prompt_tokens = std::max(0, prompt_tokens);
  return ctx;
}

GenOutput run_generation_and_ppl_prompt(ModelBackend& backend, const Prompt& p,
                                        const std::string& fallback_prefix_text, int max_tokens,
                                        float temperature, std::atomic<bool>& cancel,
                                        float top_p = 0.95f, uint64_t seed = 0,
                                        const LiveMirrorContext* live = nullptr) {
  GenOutput out;

  GenerateParams gp;
  gp.max_new_tokens = std::clamp(max_tokens, 1, 2048);
  gp.think_budget = 0;
  gp.sampling.temperature = std::max(0.0f, temperature);
  gp.sampling.top_k = (temperature <= 1e-6f) ? 1 : 64;
  gp.sampling.top_p = (temperature <= 1e-6f) ? 1.0f : std::clamp(top_p, 0.05f, 1.0f);
  if (seed != 0) gp.sampling.seed = seed;
  gp.stream_taps = false;

  struct LiveRunGuard {
    LiveOutputHub* hub = nullptr;
    int run_id = 0;
    double final_tps = 0.0;
    bool active = false;
    ~LiveRunGuard() {
      if (active && hub != nullptr && run_id > 0) {
        try {
          hub->finish_run(run_id, final_tps);
        } catch (...) {
        }
      }
    }
  } live_guard;

  if (live != nullptr && live->hub != nullptr) {
    live_guard.hub = live->hub;
    live_guard.run_id = live->hub->begin_run(live->endpoint, live->model_id, live->prompt_preview,
                                             live->prompt_tokens, live->model_key);
    live_guard.active = (live_guard.run_id > 0);
  }

  const auto t_gen0 = std::chrono::steady_clock::now();
  std::string streamed;
  std::string streamed_reasoning;
  double sum_lp = 0.0;
  int n_lp = 0;
  int gen_n = 0;
  TokenCallback cb = [&](const TokenDelta& td) {
    ++gen_n;
    if (!td.text.empty()) streamed += td.text;
    if (!td.reasoning_text.empty()) streamed_reasoning += td.reasoning_text;
    if (td.has_logprob && std::isfinite(td.logprob)) {
      sum_lp += static_cast<double>(td.logprob);
      ++n_lp;
    }
    if (live_guard.active) {
      const double dt =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
      const double tps = (dt > 1e-4) ? (static_cast<double>(gen_n) / dt) : 0.0;
      live_guard.final_tps = tps;
      live_guard.hub->append_delta(live_guard.run_id, td.reasoning_text, td.text, gen_n, tps,
                                   td.token_id, td.logprob, td.has_logprob, td.is_thinking);
    }
    return !cancel.load();
  };

  const GenerateStats gs = backend.generate(p, gp, cb, cancel);
  if (live_guard.active) {
    const double tps = gs.decode_tps();
    if (tps > 0.0) live_guard.final_tps = tps;
  }
  out.text = !gs.full_text.empty() ? gs.full_text : streamed;
  out.reasoning = !gs.full_reasoning.empty() ? gs.full_reasoning : streamed_reasoning;
  out.generated_tokens = gs.generated_tokens;

  if (n_lp > 0) {
    const double mean_nll = -sum_lp / static_cast<double>(n_lp);
    out.mean_perplexity = static_cast<float>(std::exp(std::clamp(mean_nll, 0.0, 12.0)));
    return out;
  }

  // Fallback: exact sequence NLL via backend.eval_nll (mean NLL per token in nats).
  try {
    const std::string full = fallback_prefix_text + out.text;
    const auto ids = backend.encode_plain_text(full);
    if (ids.size() >= 2) {
      const double nll = backend.eval_nll(ids);
      if (std::isfinite(nll) && nll >= 0.0) {
        out.mean_perplexity = static_cast<float>(std::exp(std::clamp(nll, 0.0, 12.0)));
        return out;
      }
    }
  } catch (...) {
  }

  out.mean_perplexity = 1.0f;
  return out;
}

GenOutput run_generation_and_ppl(ModelBackend& backend, const std::string& prompt_text,
                                 int max_tokens, float temperature, std::atomic<bool>& cancel,
                                 float top_p = 0.95f, uint64_t seed = 0,
                                 const LiveMirrorContext* live = nullptr) {
  Prompt p;
  p.raw_text = prompt_text;
  p.enable_thinking = false;
  return run_generation_and_ppl_prompt(backend, p, prompt_text, max_tokens, temperature, cancel,
                                       top_p, seed, live);
}

LoomChip chip_from_json(const json& j) {
  LoomChip c;
  c.label = j.value("label", "");
  c.token_id = j.value("token_id", int32_t{-1});
  c.atom_id = j.value("atom_id", "");
  c.score = j.value("score", 0.0f);
  c.detail_val = j.value("detail_val", 0.0f);
  c.source = j.value("source", "");
  c.peak_layer = j.value("peak_layer", -1);
  if (j.contains("merged_variants") && j["merged_variants"].is_array()) {
    for (const auto& v : j["merged_variants"]) {
      if (v.is_string()) c.merged_variants.push_back(v.get<std::string>());
    }
  }
  return c;
}

LoomTokenColumn column_from_json(const json& j) {
  LoomTokenColumn col;
  col.pos = j.value("pos", 0);
  col.token_id = j.value("token_id", int32_t{-1});
  col.token_text = j.value("token_text", "");
  col.entropy = j.value("entropy", 0.0f);
  col.prob = j.value("prob", 0.0f);
  col.perplexity = j.value("perplexity", 1.0f);
  col.bifurcation_score = j.value("bifurcation_score", 0.0f);
  col.is_bifurcation = j.value("is_bifurcation", false);
  if (j.contains("surface_rivals") && j["surface_rivals"].is_array()) {
    for (const auto& item : j["surface_rivals"]) col.surface_rivals.push_back(chip_from_json(item));
  }
  if (j.contains("vetoed_items") && j["vetoed_items"].is_array()) {
    for (const auto& item : j["vetoed_items"]) col.vetoed_items.push_back(chip_from_json(item));
  }
  if (j.contains("latent_items") && j["latent_items"].is_array()) {
    for (const auto& item : j["latent_items"]) col.latent_items.push_back(chip_from_json(item));
  }
  col.verbal_share = j.value("verbal_share", 0.0f);
  col.sink_share = j.value("sink_share", 0.0f);
  col.known_atom_share = j.value("known_atom_share", 0.0f);
  col.unexplained_share = j.value("unexplained_share", 0.0f);
  col.out_of_brane_ratio = j.value("out_of_brane_ratio", -1.0f);
  return col;
}

LoomNode node_from_json(const json& j) {
  LoomNode n;
  n.node_id = j.value("node_id", "");
  n.parent_id = j.value("parent_id", "");
  n.control_sibling_id = j.value("control_sibling_id", "");
  n.fork_pos = j.value("fork_pos", -1);
  n.op = loom_fork_op_from_string(j.value("op", "root"));
  n.intervention_label = j.value("intervention_label", "");
  n.target_chip_label = j.value("target_chip_label", "");
  n.target_atom_id = j.value("target_atom_id", "");
  n.forced_token_id = j.value("forced_token_id", int32_t{-1});
  n.layer_start = j.value("layer_start", 0);
  n.layer_end = j.value("layer_end", -1);
  n.strength = j.value("strength", 1.0f);
  n.prompt_prefix = j.value("prompt_prefix", "");
  n.user_turn = j.value("user_turn", "");
  n.injected_text = j.value("injected_text", "");
  n.text = j.value("text", "");
  n.reasoning = j.value("reasoning", "");
  n.generated_start_pos = j.value("generated_start_pos", 0);
  n.bookmarked = j.value("bookmarked", false);
  n.mean_perplexity = j.value("mean_perplexity", 0.0f);
  n.kl_delta = j.value("kl_delta", 0.0f);
  n.control_kl_delta = j.value("control_kl_delta", 0.0f);
  n.causal_ratio = j.value("causal_ratio", 0.0f);
  n.causal_clears_control = j.value("causal_clears_control", false);
  n.lane2_calibration = j.value("lane2_calibration", "");
  n.lane3_calibration = j.value("lane3_calibration", "");
  n.has_rs_lens = j.value("has_rs_lens", false);
  n.brane_k_dim = j.value("brane_k_dim", 0);
  if (j.contains("ribbon") && j["ribbon"].is_array()) {
    n.ribbon.reserve(j["ribbon"].size());
    for (const auto& col_j : j["ribbon"]) n.ribbon.push_back(column_from_json(col_j));
  }
  return n;
}

LoomSession session_from_json(const json& j) {
  LoomSession s;
  s.session_id = j.value("session_id", "");
  s.model_id = j.value("model_id", "");
  s.root_prompt = j.value("root_prompt", "");
  s.prompt_mode = j.value("prompt_mode", "raw");
  s.created_at = j.value("created_at", "");
  if (j.contains("nodes") && j["nodes"].is_array()) {
    s.nodes.reserve(j["nodes"].size());
    for (const auto& nj : j["nodes"]) s.nodes.push_back(node_from_json(nj));
  }
  return s;
}

}  // namespace

// ── VerbalLruCache ────────────────────────────────────────────────────────────────────────────────

bool LoomService::VerbalLruCache::get(const std::string& key, std::vector<float>& out) {
  auto it = index.find(key);
  if (it == index.end()) return false;
  lru.splice(lru.begin(), lru, it->second);
  out = it->second->second;
  return true;
}

void LoomService::VerbalLruCache::put(const std::string& key, std::vector<float> vec,
                                      std::size_t cap) {
  auto it = index.find(key);
  if (it != index.end()) {
    it->second->second = std::move(vec);
    lru.splice(lru.begin(), lru, it->second);
    return;
  }
  lru.emplace_front(key, std::move(vec));
  index[key] = lru.begin();
  while (lru.size() > cap) {
    const auto& back_key = lru.back().first;
    index.erase(back_key);
    lru.pop_back();
  }
}

void LoomService::VerbalLruCache::clear() {
  lru.clear();
  index.clear();
}

// ── Lifecycle & Persistence Helpers ───────────────────────────────────────────────────────────────

LoomService::LoomService(VRAMCoordinator& coord, XenobraneService& xeno,
                         ConceptLibraryService& concepts, std::filesystem::path data_dir,
                         LiveOutputHub* live_hub)
    : coord_(coord),
      xeno_(xeno),
      concepts_(concepts),
      data_dir_(std::move(data_dir)),
      live_hub_(live_hub) {
  std::error_code ec;
  std::filesystem::create_directories(data_dir_ / "loom", ec);
  reload_from_disk();
}

std::string LoomService::sanitize_id(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char c : raw) {
    if (std::isalnum(c) || c == '-' || c == '_') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? "session" : out;
}

std::string LoomService::utc_now_iso8601() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm utc_tm{};
  gmtime_r(&tt, &utc_tm);
  std::ostringstream oss;
  oss << std::put_time(&utc_tm, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

std::filesystem::path LoomService::session_path(const std::string& session_id) const {
  return data_dir_ / "loom" / (sanitize_id(session_id) + ".json");
}

std::string LoomService::next_session_id_locked() {
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();
  for (;;) {
    const std::string cand =
        "loom_" + std::to_string(ms) + "_" + std::to_string(next_session_seq_++);
    if (sessions_.find(cand) == sessions_.end()) return cand;
  }
}

std::string LoomService::next_node_id(const LoomSession& session) {
  uint64_t max_num = 0;
  std::unordered_set<std::string> used;
  for (const auto& n : session.nodes) {
    used.insert(n.node_id);
    if (n.node_id.size() >= 2 && n.node_id[0] == 'n' &&
        std::isdigit(static_cast<unsigned char>(n.node_id[1]))) {
      try {
        std::size_t pos = 0;
        const uint64_t val = std::stoull(n.node_id.substr(1), &pos);
        if (pos == n.node_id.size() - 1) max_num = std::max(max_num, val);
      } catch (...) {
      }
    }
  }
  uint64_t next = max_num + 1;
  while (used.count("n" + std::to_string(next)) > 0) ++next;
  return "n" + std::to_string(next);
}

LoomSessionSummary LoomService::make_summary(const LoomSession& session) {
  LoomSessionSummary s;
  s.session_id = session.session_id;
  s.model_id = session.model_id;
  s.root_prompt = session.root_prompt;
  s.prompt_mode = session.prompt_mode;
  s.created_at = session.created_at;
  s.node_count = static_cast<int>(session.nodes.size());
  for (const auto& n : session.nodes) {
    if (n.has_rs_lens) s.has_rs_lens = true;
    if (n.brane_k_dim > s.brane_k_dim) s.brane_k_dim = n.brane_k_dim;
  }
  return s;
}

void LoomService::save_session_atomic_locked(const LoomSession& session) const {
  write_json_atomic(session_path(session.session_id), session_to_json(session, true));
}

void LoomService::reload_from_disk() {
  const auto dir = data_dir_ / "loom";
  std::map<std::string, LoomSession> loaded;
  if (std::filesystem::exists(dir)) {
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
      if (!ent.is_regular_file() || ent.path().extension() != ".json") continue;
      try {
        std::ifstream ifs(ent.path());
        if (!ifs) continue;
        const json j = json::parse(ifs);
        LoomSession s = session_from_json(j);
        if (s.session_id.empty()) s.session_id = ent.path().stem().string();
        loaded[s.session_id] = std::move(s);
      } catch (const std::exception& ex) {
        spdlog::warn("LoomService: failed loading {}: {}", ent.path().string(), ex.what());
      }
    }
  }
  std::lock_guard<std::mutex> lk(mu_);
  sessions_ = std::move(loaded);
}

// ── Brane Discovery (Highest k_dim & concept_count) ───────────────────────────────────────────────

LoomService::BraneHandle LoomService::find_best_brane(const std::string& model_id,
                                                      const std::string& preferred_bundle_id) {
  BraneHandle out;
  auto match_member = [&](const std::shared_ptr<const XbrnV2Bundle>& b) -> BraneHandle {
    if (!b || b->k_dim == 0 || b->concept_count == 0) return {};
    for (const auto& mm : b->members) {
      if (mm.model_id == model_id && mm.hidden_dim > 0 && mm.num_taps > 0) {
        return BraneHandle{b, &mm};
      }
    }
    return {};
  };

  if (!preferred_bundle_id.empty()) {
    try {
      auto b = xeno_.load_bundle(preferred_bundle_id);
      if (auto h = match_member(b); h.member != nullptr) return h;
    } catch (...) {
    }
  }

  std::vector<XenobraneBundleSummary> candidates;
  try {
    for (const auto& sum : xeno_.list_bundles()) {
      if (std::find(sum.member_ids.begin(), sum.member_ids.end(), model_id) !=
          sum.member_ids.end()) {
        candidates.push_back(sum);
      }
    }
  } catch (...) {
    return out;
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const XenobraneBundleSummary& a, const XenobraneBundleSummary& b) {
              if (a.k_dim != b.k_dim) return a.k_dim > b.k_dim;
              if (a.concept_count != b.concept_count) return a.concept_count > b.concept_count;
              return a.bundle_id < b.bundle_id;
            });

  for (const auto& sum : candidates) {
    try {
      auto b = xeno_.load_bundle(sum.bundle_id);
      if (auto h = match_member(b); h.member != nullptr) return h;
    } catch (...) {
    }
  }
  return out;
}

// ── Stratified Activation Ribbon Computation ──────────────────────────────────────────────────────

void LoomService::analyze_text_on_backend(ModelBackend& backend, const std::string& model_id,
                                          const std::string& full_text, const LoomAnalyzeReq& opts,
                                          LoomNode& node, std::atomic<bool>& cancel) {
  const ModelInfo mi = backend.info();
  const int L = (mi.num_layers > 0)
                    ? mi.num_layers
                    : (!mi.default_tap_layers.empty() ? (mi.default_tap_layers.back() + 1) : 12);
  const int final_layer = std::max(0, L - 1);

  // Discover highest-dimensionality Xenobrane bundle containing this model.
  const BraneHandle brane = find_best_brane(model_id, opts.bundle_id);
  const bool have_brane_meta = (brane.bundle != nullptr && brane.member != nullptr);

  // Choose ~45-55% mid layer (aligned with brane tap when available), mid-late tap for
  // Living Library decomposition, and final layer.
  int mid_layer = std::clamp((L * 45) / 100, 0, final_layer);
  int brane_mid_tap = 0;
  int brane_final_tap = 0;
  int brane_mid_block = mid_layer;
  int brane_final_block = final_layer;

  if (have_brane_meta) {
    const auto& mm = *brane.member;
    brane_final_tap = std::max(0, mm.num_taps - 1);
    const int target_mid = std::clamp((L * 50) / 100, 0, final_layer);
    brane_mid_tap = find_closest_tap_index(mm.tap_blocks, target_mid, mm.num_taps,
                                           std::clamp(mm.optimal_tap_index, 0, brane_final_tap));
    if (brane_mid_tap < static_cast<int>(mm.tap_blocks.size())) {
      brane_mid_block = std::clamp(static_cast<int>(mm.tap_blocks[static_cast<std::size_t>(brane_mid_tap)]),
                                   0, final_layer);
      mid_layer = brane_mid_block;
    }
    if (brane_final_tap < static_cast<int>(mm.tap_blocks.size())) {
      brane_final_block =
          std::clamp(static_cast<int>(mm.tap_blocks[static_cast<std::size_t>(brane_final_tap)]), 0,
                     final_layer);
    }
  } else if (!mi.default_tap_layers.empty()) {
    const int target_mid = std::clamp((L * 45) / 100, 0, final_layer);
    int best_l = mi.default_tap_layers[0];
    int best_d = std::abs(best_l - target_mid);
    for (int l : mi.default_tap_layers) {
      if (std::abs(l - target_mid) < best_d) {
        best_d = std::abs(l - target_mid);
        best_l = l;
      }
    }
    mid_layer = std::clamp(best_l, 0, final_layer);
    brane_mid_block = mid_layer;
  }

  int mid_late_layer = std::clamp((L * 70) / 100, 0, final_layer);
  if (!mi.default_tap_layers.empty()) {
    const std::size_t idx = (mi.default_tap_layers.size() * 2) / 3;
    mid_late_layer = std::clamp(
        mi.default_tap_layers[std::min(idx, mi.default_tap_layers.size() - 1)], 0, final_layer);
  }

  // Unique sorted tap layers for logit lens (final + ~2 mid layers) and residual extraction.
  auto dedup_layers = [](std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  };
  const std::vector<int> ll_layers = dedup_layers({mid_layer, mid_late_layer, final_layer});
  std::vector<int> er_layers = {mid_layer, mid_late_layer, final_layer};
  if (have_brane_meta) {
    er_layers.push_back(brane_mid_block);
    er_layers.push_back(brane_final_block);
  }
  er_layers = dedup_layers(std::move(er_layers));

  // 1. Extract all-token residuals across tapped depths.
  ResidualExtractReq er;
  er.prompts = {full_text};
  er.layers = er_layers;
  er.pool = "all_tokens";
  er.readout = "final";
  er.cancel = &cancel;
  const ResidualBatch rb = backend.extract_residuals(er);

  const int H = rb.hidden_dim;
  const int T_rb = rb.num_items;
  const int rb_num_layers = std::max(1, rb.num_layers);

  // 2. Run universal logit lens (final layer + ~2 mid layers, top_k = 12).
  LogitLensReq lr;
  lr.prompt.raw_text = full_text;
  lr.prompt.enable_thinking = false;
  lr.layers = ll_layers;
  lr.top_k = 12;
  lr.max_positions = std::max(1, opts.max_positions);
  const LogitLensResult ll = backend.run_logit_lens(lr);

  const int T_total =
      (T_rb > 0) ? T_rb : static_cast<int>(ll.prompt_token_texts.size());
  if (T_total <= 0) {
    node.ribbon.clear();
    node.has_rs_lens = false;
    node.brane_k_dim = 0;
    node.lane2_calibration = "no_calibrated_lens";
    node.lane3_calibration = "living_library_only";
    return;
  }

  const int max_pos = std::clamp(opts.max_positions, 1, T_total);
  const int pos_start = T_total - max_pos;
  const int n_pos = max_pos;

  // Resolve exact final & mid-late layer IDs actually present in `ll`.
  int ll_final_layer = final_layer;
  int ll_mid_late_layer = mid_late_layer;
  if (!ll.layers.empty()) {
    ll_final_layer = ll.layers.back();
    int best_ml = ll.layers[0];
    int best_d = std::abs(best_ml - mid_late_layer);
    for (int l : ll.layers) {
      if (std::abs(l - mid_late_layer) < best_d) {
        best_d = std::abs(l - mid_late_layer);
        best_ml = l;
      }
    }
    ll_mid_late_layer = best_ml;
  }

  // Index LogitLensCell by (layer, pos).
  std::map<std::pair<int, int>, const LogitLensCell*> ll_cell_map;
  for (const auto& cell : ll.cells) {
    ll_cell_map[{cell.layer, cell.pos}] = &cell;
  }
  auto get_ll_cell = [&](int layer, int global_pos, int local_idx) -> const LogitLensCell* {
    if (auto it = ll_cell_map.find({layer, global_pos}); it != ll_cell_map.end()) return it->second;
    if (auto it = ll_cell_map.find({layer, local_idx}); it != ll_cell_map.end()) return it->second;
    return nullptr;
  };

  // Validate Xenobrane bundle dimension compatibility with backend hidden_dim.
  bool use_brane = false;
  int brane_K = 0;
  if (have_brane_meta && H > 0 && brane.member->hidden_dim == H) {
    const int K = static_cast<int>(brane.bundle->k_dim);
    const std::size_t nt = static_cast<std::size_t>(brane.member->num_taps);
    const std::size_t need_mu_x = nt * static_cast<std::size_t>(H);
    const std::size_t need_wpk = nt * static_cast<std::size_t>(H) * static_cast<std::size_t>(K);
    const std::size_t need_mu_t = nt * static_cast<std::size_t>(K);
    if (K > 0 && brane.member->mu_x.size() >= need_mu_x && brane.member->w_pk.size() >= need_wpk &&
        brane.member->mu_t.size() >= need_mu_t) {
      use_brane = true;
      brane_K = K;
    }
  }
  node.brane_k_dim = use_brane ? brane_K : 0;

  // Build token metadata for the trailing ribbon window [pos_start .. pos_start + n_pos - 1].
  node.ribbon.assign(static_cast<std::size_t>(n_pos), LoomTokenColumn{});
  const int ll_tok_offset =
      (static_cast<int>(ll.prompt_token_ids.size()) == n_pos)
          ? 0
          : std::max(0, static_cast<int>(ll.prompt_token_ids.size()) - n_pos);

  for (int pi = 0; pi < n_pos; ++pi) {
    const int t = pos_start + pi;
    auto& col = node.ribbon[static_cast<std::size_t>(pi)];
    col.pos = t;

    if (t >= 0 && t < static_cast<int>(rb.token_ids.size())) {
      col.token_id = rb.token_ids[static_cast<std::size_t>(t)];
    } else if (ll_tok_offset + pi < static_cast<int>(ll.prompt_token_ids.size())) {
      col.token_id = ll.prompt_token_ids[static_cast<std::size_t>(ll_tok_offset + pi)];
    }

    if (t >= 0 && t < static_cast<int>(rb.token_texts.size())) {
      col.token_text = rb.token_texts[static_cast<std::size_t>(t)];
    } else if (ll_tok_offset + pi < static_cast<int>(ll.prompt_token_texts.size())) {
      col.token_text = ll.prompt_token_texts[static_cast<std::size_t>(ll_tok_offset + pi)];
    } else {
      col.token_text = "#" + std::to_string(t);
    }
  }

  // 3. Lane 1 (Surface Rivals — Sparse & Variant-Merged) + entropy / prob / perplexity.
  std::vector<float> rival_mass(static_cast<std::size_t>(n_pos), 0.0f);

  for (int pi = 0; pi < n_pos; ++pi) {
    const int t = pos_start + pi;
    auto& col = node.ribbon[static_cast<std::size_t>(pi)];
    const LogitLensCell* fcell = get_ll_cell(ll_final_layer, t, pi);
    if (!fcell) continue;

    // Sort a local copy of final-layer top_k by probability descending.
    std::vector<LogitLensTokenProb> topk = fcell->top_k;
    std::sort(topk.begin(), topk.end(),
              [](const LogitLensTokenProb& a, const LogitLensTokenProb& b) {
                return a.prob > b.prob;
              });

    // Entropy (prefer exact backend Shannon entropy; fallback to top_k entropy if unset).
    float ent = std::max(0.0f, fcell->entropy);
    if (ent <= 1e-7f && topk.size() >= 2 && topk[0].prob < 0.999f) {
      double h = 0.0;
      double sum_p = 0.0;
      for (const auto& tp : topk) {
        if (tp.prob > 1e-9f) {
          h -= static_cast<double>(tp.prob) * std::log(static_cast<double>(tp.prob));
          sum_p += static_cast<double>(tp.prob);
        }
      }
      if (sum_p < 0.999 && (1.0 - sum_p) > 1e-6) {
        const double rem = 1.0 - sum_p;
        h -= rem * std::log(rem);
      }
      ent = static_cast<float>(std::max(0.0, h));
    }
    col.entropy = ent;
    col.perplexity = static_cast<float>(std::exp(std::clamp(static_cast<double>(ent), 0.0, 12.0)));

    // Determine emitted next token (or rank-0 token at last position) to exclude from rivals.
    int32_t excl_id = -1;
    std::string excl_norm;
    if (pi + 1 < n_pos) {
      excl_id = node.ribbon[static_cast<std::size_t>(pi + 1)].token_id;
      excl_norm = normalize_variant_key(node.ribbon[static_cast<std::size_t>(pi + 1)].token_text);
      // Emitted next token probability
      float p_emit = lookup_prob_in_topk(topk, excl_id, excl_norm);
      if (p_emit <= 0.0f && !topk.empty()) {
        double sum_p = 0.0;
        for (const auto& tp : topk) sum_p += static_cast<double>(std::max(0.0f, tp.prob));
        p_emit = static_cast<float>(
            std::clamp(std::min<double>(topk.back().prob, std::max(0.0, 1.0 - sum_p)), 1e-4, 1.0));
      }
      col.prob = std::clamp(p_emit, 0.0f, 1.0f);
    } else if (!topk.empty()) {
      excl_id = topk[0].token_id;
      excl_norm = normalize_variant_key(topk[0].text);
      col.prob = std::clamp(topk[0].prob, 0.0f, 1.0f);
    }

    // Group lexical/case/leading-space/morphological variants into sparse rival clusters.
    struct RivalCluster {
      std::string canonical_key;
      std::string canonical_label;
      int32_t best_token_id = -1;
      float best_prob = -1.0f;
      float total_prob = 0.0f;
      std::vector<std::string> variants;
    };
    std::vector<RivalCluster> clusters;

    for (std::size_t k = 0; k < topk.size(); ++k) {
      const auto& tp = topk[k];
      if (tp.prob <= 0.0f) continue;

      const std::string norm = normalize_variant_key(tp.text);
      // Exclude the actually emitted next token (or rank-0 at last position) and its lexical variants.
      const bool is_winner =
          (pi + 1 == n_pos && k == 0) || (excl_id >= 0 && tp.token_id == excl_id) ||
          (!excl_norm.empty() && !norm.empty() && are_lexical_variants(norm, excl_norm));
      if (is_winner) continue;

      int matched_cluster = -1;
      for (int ci = 0; ci < static_cast<int>(clusters.size()); ++ci) {
        if (are_lexical_variants(clusters[static_cast<std::size_t>(ci)].canonical_key, norm)) {
          matched_cluster = ci;
          break;
        }
      }

      if (matched_cluster < 0) {
        RivalCluster rc;
        rc.canonical_key = norm;
        rc.canonical_label = clean_token_display(tp.text);
        rc.best_token_id = tp.token_id;
        rc.best_prob = tp.prob;
        rc.total_prob = tp.prob;
        rc.variants.push_back(tp.text);
        clusters.push_back(std::move(rc));
      } else {
        auto& rc = clusters[static_cast<std::size_t>(matched_cluster)];
        rc.total_prob += tp.prob;
        if (std::find(rc.variants.begin(), rc.variants.end(), tp.text) == rc.variants.end()) {
          rc.variants.push_back(tp.text);
        }
        if (tp.prob > rc.best_prob) {
          rc.best_prob = tp.prob;
          rc.best_token_id = tp.token_id;
          rc.canonical_label = clean_token_display(tp.text);
        }
      }
    }

    std::sort(clusters.begin(), clusters.end(),
              [](const RivalCluster& a, const RivalCluster& b) {
                if (a.total_prob != b.total_prob) return a.total_prob > b.total_prob;
                return a.best_prob > b.best_prob;
              });

    for (const auto& rc : clusters) {
      if (rc.total_prob <= opts.rival_prob_thresh) break;
      if (col.surface_rivals.size() >= 3) break;
      LoomChip chip;
      chip.label = rc.canonical_label;
      chip.token_id = rc.best_token_id;
      chip.score = rc.total_prob;
      chip.detail_val = rc.best_prob;
      chip.source = "lm_head";
      chip.peak_layer = ll_final_layer;
      if (rc.variants.size() > 1) {
        chip.merged_variants = rc.variants;
      }
      rival_mass[static_cast<std::size_t>(pi)] += chip.score;
      col.surface_rivals.push_back(std::move(chip));
    }
  }

  // 4. Autobrane mid-to-final inhibited brane delta (Lane 2 `autobrane_veto`) + `out_of_brane_ratio`.
  std::vector<float> autobrane_inh_norm(static_cast<std::size_t>(n_pos), 0.0f);
  std::vector<std::vector<LoomChip>> autobrane_vetos(static_cast<std::size_t>(n_pos));

  const bool have_rb_data =
      (H > 0 && T_rb > 0 &&
       static_cast<int>(rb.data.size()) >= T_rb * rb_num_layers * H);

  if (use_brane && have_rb_data) {
    const auto& bundle = *brane.bundle;
    const auto& member = *brane.member;
    const int K = brane_K;
    const int C = static_cast<int>(bundle.concept_count);
    const int mid_rb_slot = find_closest_layer_slot(rb.layer_indices, brane_mid_block, rb_num_layers);
    const int final_rb_slot =
        find_closest_layer_slot(rb.layer_indices, brane_final_block, rb_num_layers);

    // Precompute inverse norms of bundle->u_xeno rows for exact cosine scoring.
    std::vector<float> u_inv_norm(static_cast<std::size_t>(C), 0.0f);
    const bool has_uxeno =
        (static_cast<int>(bundle.u_xeno.size()) >= C * K &&
         static_cast<int>(bundle.concepts.size()) >= C);
    if (has_uxeno) {
      for (int c = 0; c < C; ++c) {
        const double n2 = norm_sq_f32(bundle.u_xeno.data() + static_cast<std::size_t>(c) * K, K);
        u_inv_norm[static_cast<std::size_t>(c)] = (n2 > 1e-18) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
      }
    }

    std::vector<float> z_inh(static_cast<std::size_t>(K), 0.0f);
    for (int pi = 0; pi < n_pos; ++pi) {
      const int t = pos_start + pi;
      if (t < 0 || t >= T_rb) continue;

      const float* h_mid = rb.data.data() +
                           (static_cast<std::size_t>(t) * rb_num_layers + mid_rb_slot) * H;
      const float* h_final = rb.data.data() +
                             (static_cast<std::size_t>(t) * rb_num_layers + final_rb_slot) * H;

      const BraneProjection proj_mid =
          XenobraneMath::project_residual_full(member, brane_mid_tap, h_mid, K);
      const BraneProjection proj_final =
          XenobraneMath::project_residual_full(member, brane_final_tap, h_final, K);

      node.ribbon[static_cast<std::size_t>(pi)].out_of_brane_ratio = proj_mid.out_of_brane_ratio;

      const double dot_mf = dot_f32(proj_mid.z_unit.data(), proj_final.z_unit.data(), K);
      double inh_n2 = 0.0;
      for (int k = 0; k < K; ++k) {
        const double v = static_cast<double>(proj_mid.z_unit[static_cast<std::size_t>(k)]) -
                         dot_mf * static_cast<double>(proj_final.z_unit[static_cast<std::size_t>(k)]);
        z_inh[static_cast<std::size_t>(k)] = static_cast<float>(v);
        inh_n2 += v * v;
      }
      const float inh_norm = static_cast<float>(std::sqrt(inh_n2));
      autobrane_inh_norm[static_cast<std::size_t>(pi)] = inh_norm;

      if (has_uxeno && inh_norm > 0.25f) {
        const float inv_inh = 1.0f / inh_norm;
        std::vector<LoomChip> cands;
        for (int c = 0; c < C; ++c) {
          const float u_inv = u_inv_norm[static_cast<std::size_t>(c)];
          if (u_inv <= 0.0f) continue;
          const float* uc = bundle.u_xeno.data() + static_cast<std::size_t>(c) * K;
          const float inh_cos = static_cast<float>(dot_f32(z_inh.data(), uc, K) * inv_inh * u_inv);
          if (inh_cos <= 0.30f) continue;

          const float mid_cos =
              static_cast<float>(dot_f32(proj_mid.z_unit.data(), uc, K) * u_inv);
          const float final_cos =
              static_cast<float>(dot_f32(proj_final.z_unit.data(), uc, K) * u_inv);
          const float delta = mid_cos - final_cos;
          if (delta <= 0.0f) continue;

          LoomChip chip;
          const auto& cm = bundle.concepts[static_cast<std::size_t>(c)];
          chip.label = !cm.name.empty() ? cm.name : cm.full_name;
          chip.score = delta;
          chip.detail_val = mid_cos;
          chip.source = "autobrane_veto";
          chip.peak_layer = brane_mid_block;
          cands.push_back(std::move(chip));
        }

        std::sort(cands.begin(), cands.end(), [](const LoomChip& a, const LoomChip& b) {
          if (a.score != b.score) return a.score > b.score;
          return a.detail_val > b.detail_val;
        });
        if (cands.size() > 3) cands.resize(3);
        autobrane_vetos[static_cast<std::size_t>(pi)] = std::move(cands);
      }
    }
  }

  // 5. Calibrated R/S-Lens Probing on top preliminary bifurcation candidates + last position.
  std::vector<std::vector<LoomChip>> rs_vetos(static_cast<std::size_t>(n_pos));
  std::vector<std::vector<LoomChip>> rs_lookahead(static_cast<std::size_t>(n_pos));
  bool has_rs_pack = false;

  if (opts.max_rs_positions > 0 && n_pos > 0) {
    struct PrelimCand {
      int pi = 0;
      float score = 0.0f;
    };
    std::vector<PrelimCand> prelim;
    prelim.reserve(static_cast<std::size_t>(n_pos));
    for (int pi = 0; pi < n_pos; ++pi) {
      const float ps = node.ribbon[static_cast<std::size_t>(pi)].entropy +
                       rival_mass[static_cast<std::size_t>(pi)] +
                       autobrane_inh_norm[static_cast<std::size_t>(pi)];
      prelim.push_back({pi, ps});
    }
    std::sort(prelim.begin(), prelim.end(), [](const PrelimCand& a, const PrelimCand& b) {
      if (a.score != b.score) return a.score > b.score;
      return a.pi > b.pi;
    });

    std::vector<int> probe_pis;
    std::unordered_set<int> chosen;
    const int cap = std::min(n_pos, opts.max_rs_positions);
    for (int i = 0; i < cap; ++i) {
      probe_pis.push_back(prelim[static_cast<std::size_t>(i)].pi);
      chosen.insert(prelim[static_cast<std::size_t>(i)].pi);
    }
    if (chosen.find(n_pos - 1) == chosen.end()) {
      probe_pis.push_back(n_pos - 1);
    }

    // Probe BOTH association (~45% depth) and workspace (~75% depth) bands so we catch both
    // early-mid conceptual vetoes and late-workspace vetoes (e.g. L30-32 suppression before lm_head).
    std::vector<int> rs_layers;
    const int l_assoc = std::clamp((L * 45) / 100, 0, final_layer);
    const int l_work = std::clamp((L * 75) / 100, 0, final_layer);
    rs_layers.push_back(l_assoc);
    if (l_work != l_assoc && l_work < final_layer) rs_layers.push_back(l_work);

    for (std::size_t idx_p = 0; idx_p < probe_pis.size(); ++idx_p) {
      if (cancel.load()) break;
      const int pi = probe_pis[idx_p];
      const int global_pos = node.ribbon[static_cast<std::size_t>(pi)].pos;
      const std::string cur_tok_norm =
          normalize_variant_key(node.ribbon[static_cast<std::size_t>(pi)].token_text);

      const LogitLensCell* fcell = get_ll_cell(ll_final_layer, global_pos, pi);
      std::vector<LoomChip> veto_cands;
      std::unordered_map<std::string, std::size_t> veto_by_key;
      std::vector<LoomChip> sr_cands;
      std::unordered_map<std::string, std::size_t> sr_by_key;

      bool abort_no_pack = false;
      for (int rs_src_layer : rs_layers) {
        if (cancel.load()) break;
        JacobianLensReq jreq;
        jreq.prompt.raw_text = full_text;
        jreq.prompt.enable_thinking = false;
        jreq.mode = JacobianMode::RSLensCompare;
        jreq.src_layer = rs_src_layer;
        jreq.dst_layer = final_layer;
        jreq.token_pos = global_pos;
        jreq.top_k = 12;
        jreq.hub_strip = true;

        JacobianLensResult jres;
        try {
          jres = backend.run_jacobian_lens(jreq);
        } catch (...) {
          has_rs_pack = false;
          abort_no_pack = true;
          break;
        }

        if (!jres.has_rs_pack) {
          if (idx_p == 0) has_rs_pack = false;
          abort_no_pack = true;
          break;
        }
        has_rs_pack = true;

        const int used_layer = (jres.src_layer >= 0) ? jres.src_layer : rs_src_layer;

        // Lane 2 (`r_lens_veto`): mid/workspace R-Lens probability minus final-layer probability.
        for (const auto& tp : jres.r_lens_top) {
          const std::string norm = normalize_variant_key(tp.text);
          const float p_final =
              fcell ? lookup_prob_in_topk(fcell->top_k, tp.token_id, norm) : 0.0f;
          const float delta = tp.prob - p_final;
          if (delta < opts.veto_delta_thresh) continue;

          LoomChip chip;
          chip.label = clean_token_display(tp.text);
          chip.token_id = tp.token_id;
          chip.score = delta;
          chip.detail_val = tp.prob;
          chip.source = "r_lens_veto";
          chip.peak_layer = used_layer;
          if (!norm.empty()) {
            auto it = veto_by_key.find(norm);
            if (it != veto_by_key.end()) {
              if (chip.score > veto_cands[it->second].score) veto_cands[it->second] = std::move(chip);
              continue;
            }
            veto_by_key[norm] = veto_cands.size();
          }
          veto_cands.push_back(std::move(chip));
        }

        // Lane 3 (`s_minus_r`): guard against top-k-only softmax uniform floor (`~1/k = 0.083`)
        // produced when S-Lens projects unit-norm vectors onto input embeddings (`dot ~ 0.05..0.5`).
        if (!jres.s_lens_top.empty()) {
          const std::size_t sk = jres.s_lens_top.size();
          float max_s_logit = 0.0f;
          float max_s_prob = 0.0f;
          std::vector<float> s_logits;
          s_logits.reserve(sk);
          for (const auto& tp : jres.s_lens_top) {
            max_s_logit = std::max(max_s_logit, tp.logit);
            max_s_prob = std::max(max_s_prob, tp.prob);
            s_logits.push_back(tp.logit);
          }
          std::sort(s_logits.begin(), s_logits.end());
          const float tail_med = s_logits[sk / 2];
          const float uniform_floor = 1.0f / static_cast<float>(std::max<std::size_t>(1, sk));
          // Embed-projection mode has small dot-product scale (<= 1.5) and nearly flat top-k probs.
          const bool embed_dot_scale =
              (max_s_logit > 0.0f && max_s_logit <= 1.5f && max_s_prob < uniform_floor * 2.2f);

          for (const auto& tp : jres.s_lens_top) {
            const std::string norm = normalize_variant_key(tp.text);
            const float p_r = lookup_prob_in_topk(jres.r_lens_top, tp.token_id, norm);
            float score = 0.0f;
            float detail = 0.0f;
            if (embed_dot_scale) {
              // Suppress flat noise: require real dot-product prominence >= 1.45x over top-k median
              // AND dot >= 0.10, and ignore trivial self-echo of the current surface token or R-top.
              const float prom = tp.logit / std::max(tail_med, 1e-4f);
              if (tp.logit < 0.10f || prom < 1.45f) continue;
              if (p_r >= 0.10f) continue;
              if (!norm.empty() && norm == cur_tok_norm) continue;
              score = tp.logit;
              detail = prom;
            } else {
              // Calibrated full-vocab probability mode (or mock tests with genuine sharp S-probs).
              const float delta = tp.prob - p_r;
              if (delta < 0.08f) continue;
              score = delta;
              detail = tp.prob;
            }

            LoomChip chip;
            chip.label = clean_token_display(tp.text);
            chip.token_id = tp.token_id;
            chip.score = score;
            chip.detail_val = detail;
            chip.source = "s_minus_r";
            chip.peak_layer = used_layer;
            if (!norm.empty()) {
              auto it = sr_by_key.find(norm);
              if (it != sr_by_key.end()) {
                if (chip.score > sr_cands[it->second].score) sr_cands[it->second] = std::move(chip);
                continue;
              }
              sr_by_key[norm] = sr_cands.size();
            }
            sr_cands.push_back(std::move(chip));
          }
        }
      }
      if (abort_no_pack) break;

      std::sort(veto_cands.begin(), veto_cands.end(), [](const LoomChip& a, const LoomChip& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.detail_val > b.detail_val;
      });
      if (veto_cands.size() > 3) veto_cands.resize(3);
      rs_vetos[static_cast<std::size_t>(pi)] = std::move(veto_cands);

      std::sort(sr_cands.begin(), sr_cands.end(), [](const LoomChip& a, const LoomChip& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.detail_val > b.detail_val;
      });
      if (sr_cands.size() > 3) sr_cands.resize(3);
      rs_lookahead[static_cast<std::size_t>(pi)] = std::move(sr_cands);
    }
  }

  node.has_rs_lens = has_rs_pack;
  if (has_rs_pack) {
    node.lane2_calibration = "r_lens_calibrated";
    node.lane3_calibration = "s_minus_r_plus_living";
  } else {
    node.lane2_calibration =
        use_brane ? ("autobrane_" + std::to_string(brane_K) + "d_delta") : "no_calibrated_lens";
    node.lane3_calibration = "living_library_only";
  }

  // 6. Lane 3 & Lane 4: Living Library verified/xeno atoms + exact 4-way NNLS energy shares.
  std::vector<std::vector<LoomChip>> living_chips(static_cast<std::size_t>(n_pos));

  if (have_rb_data) {
    const int ml_rb_slot =
        find_closest_layer_slot(rb.layer_indices, mid_late_layer, rb_num_layers);
    const int actual_ml_layer =
        (ml_rb_slot < static_cast<int>(rb.layer_indices.size()))
            ? rb.layer_indices[static_cast<std::size_t>(ml_rb_slot)]
            : mid_late_layer;

    // Gather verbal token residual directions (cached per model+layer, batched extraction for unseen).
    std::vector<std::string> unique_toks;
    std::unordered_set<std::string> seen_toks;
    for (int pi = 0; pi < n_pos; ++pi) {
      const int t = pos_start + pi;
      const LogitLensCell* ml_cell = get_ll_cell(ll_mid_late_layer, t, pi);
      if (!ml_cell) ml_cell = get_ll_cell(ll_final_layer, t, pi);
      if (!ml_cell) continue;
      int added_here = 0;
      for (const auto& tp : ml_cell->top_k) {
        if (added_here >= 6 || unique_toks.size() >= 48) break;
        if (!tp.text.empty() && seen_toks.insert(tp.text).second) {
          unique_toks.push_back(tp.text);
          ++added_here;
        }
      }
    }

    std::unordered_map<std::string, std::vector<float>> token_vecs;
    std::vector<std::string> unseen_toks;
    const std::string key_prefix = model_id + "\x1f" + std::to_string(actual_ml_layer) + "\x1f";
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto& tok : unique_toks) {
        std::vector<float> cached;
        if (verbal_cache_.get(key_prefix + tok, cached) && static_cast<int>(cached.size()) == H) {
          token_vecs.emplace(tok, std::move(cached));
        } else {
          unseen_toks.push_back(tok);
        }
      }
    }

    if (!unseen_toks.empty() && !cancel.load()) {
      try {
        ResidualExtractReq ver;
        ver.prompts = unseen_toks;
        ver.layers = {actual_ml_layer};
        ver.pool = "last";
        ver.readout = "final";
        ver.cancel = &cancel;
        const ResidualBatch vrb = backend.extract_residuals(ver);
        const int vh = vrb.hidden_dim;
        const int vl = std::max(1, vrb.num_layers);
        const int n_got = std::min<int>(vrb.num_items, static_cast<int>(unseen_toks.size()));
        if (vh == H && n_got > 0 && static_cast<int>(vrb.data.size()) >= n_got * vl * vh) {
          std::lock_guard<std::mutex> lk(mu_);
          for (int i = 0; i < n_got; ++i) {
            const float* ptr = vrb.data.data() + static_cast<std::size_t>(i) * vl * vh;
            std::vector<float> dir(ptr, ptr + vh);
            if (normalize_unit(dir)) {
              verbal_cache_.put(key_prefix + unseen_toks[static_cast<std::size_t>(i)], dir,
                                kMaxVerbalCacheEntries);
              token_vecs.emplace(unseen_toks[static_cast<std::size_t>(i)], std::move(dir));
            }
          }
        }
      } catch (...) {
      }
    }

    // Load Living Library Verified + Xeno atoms and privileged sink dims.
    std::vector<ConceptAtom> active_atoms;
    std::vector<float> lib_dirs;
    std::vector<std::string> lib_ids;
    for (auto& atom : concepts_.list_atoms(model_id, std::nullopt, /*include_directions=*/true)) {
      if (atom.status != ConceptStatus::Verified && atom.status != ConceptStatus::Xeno) continue;
      if (static_cast<int>(atom.direction.size()) != H) continue;
      if (!normalize_unit(atom.direction)) continue;
      lib_dirs.insert(lib_dirs.end(), atom.direction.begin(), atom.direction.end());
      lib_ids.push_back(atom.atom_id);
      active_atoms.push_back(std::move(atom));
    }
    const int M = static_cast<int>(active_atoms.size());

    const ConceptLibrarySummary lib_sum = concepts_.summary(model_id);
    std::vector<int> priv_indices;
    priv_indices.reserve(lib_sum.privileged_dims.size());
    for (const auto& pd : lib_sum.privileged_dims) priv_indices.push_back(pd.dim);

    for (int pi = 0; pi < n_pos; ++pi) {
      const int t = pos_start + pi;
      if (t < 0 || t >= T_rb) continue;

      const float* z_ptr = rb.data.data() +
                           (static_cast<std::size_t>(t) * rb_num_layers + ml_rb_slot) * H;
      const std::span<const float> z_span(z_ptr, static_cast<std::size_t>(H));

      std::vector<float> A_flat;
      int K_v = 0;
      const LogitLensCell* ml_cell = get_ll_cell(ll_mid_late_layer, t, pi);
      if (!ml_cell) ml_cell = get_ll_cell(ll_final_layer, t, pi);
      if (ml_cell) {
        std::unordered_set<std::string> used_toks;
        for (const auto& tp : ml_cell->top_k) {
          if (K_v >= 6) break;
          if (!used_toks.insert(tp.text).second) continue;
          auto vit = token_vecs.find(tp.text);
          if (vit != token_vecs.end() && static_cast<int>(vit->second.size()) == H) {
            A_flat.insert(A_flat.end(), vit->second.begin(), vit->second.end());
            ++K_v;
          }
        }
      }

      const VectorDecompResult dec = NonverbalEngine::decompose_vector(
          z_span, A_flat.empty() ? nullptr : A_flat.data(), K_v, priv_indices,
          lib_dirs.empty() ? nullptr : lib_dirs.data(), M, lib_ids, /*max_active_atoms=*/6,
          /*min_atom_cos=*/0.20f);

      auto& col = node.ribbon[static_cast<std::size_t>(pi)];
      col.verbal_share = dec.verbal_share;
      col.sink_share = dec.sink_share;
      col.known_atom_share = dec.known_atom_share;
      col.unexplained_share = dec.unexplained_share;

      const double r1_norm = std::sqrt(norm_sq_f32(dec.r1_after_sink.data(), H));
      if (M > 0 && r1_norm > 1e-6) {
        std::vector<LoomChip> acands;
        for (const auto& [m_idx, act] : dec.top_atom_indices) {
          if (m_idx < 0 || m_idx >= M) continue;
          const auto& atom = active_atoms[static_cast<std::size_t>(m_idx)];
          const float cos_v = static_cast<float>(
              std::clamp(dot_f32(dec.r1_after_sink.data(), atom.direction.data(), H) / r1_norm,
                         0.0, 1.0));
          if (cos_v < 0.20f) continue;

          LoomChip chip;
          chip.atom_id = atom.atom_id;
          chip.label = !atom.label.empty() ? atom.label : atom.atom_id;
          chip.score = cos_v;
          chip.detail_val = act;
          chip.source = (atom.status == ConceptStatus::Xeno) ? "living_xeno" : "living_verified";
          chip.peak_layer = (atom.peak_layer >= 0) ? atom.peak_layer : actual_ml_layer;
          acands.push_back(std::move(chip));
        }
        std::sort(acands.begin(), acands.end(), [](const LoomChip& a, const LoomChip& b) {
          if (a.score != b.score) return a.score > b.score;
          return a.detail_val > b.detail_val;
        });
        if (acands.size() > 3) acands.resize(3);
        living_chips[static_cast<std::size_t>(pi)] = std::move(acands);
      }
    }
  }

  // 7. Merge Lane 2 (`r_lens_veto` + `autobrane_veto`), Lane 3 (`s_minus_r` + Living Library),
  //    and compute exact Bifurcation Score & markings.
  for (int pi = 0; pi < n_pos; ++pi) {
    auto& col = node.ribbon[static_cast<std::size_t>(pi)];

    // Lane 2: combine calibrated R-Lens vetos and Autobrane mid-to-final inhibited vetos (max 3).
    std::vector<LoomChip> l2 = rs_vetos[static_cast<std::size_t>(pi)];
    for (const auto& av : autobrane_vetos[static_cast<std::size_t>(pi)]) {
      l2.push_back(av);
    }
    std::sort(l2.begin(), l2.end(), [](const LoomChip& a, const LoomChip& b) {
      if (std::fabs(a.score - b.score) > 1e-4f) return a.score > b.score;
      const bool a_rs = (a.source == "r_lens_veto");
      const bool b_rs = (b.source == "r_lens_veto");
      if (a_rs != b_rs) return a_rs;
      return a.detail_val > b.detail_val;
    });
    if (l2.size() > 3) l2.resize(3);
    col.vetoed_items = std::move(l2);

    // Lane 3: combine S - R lookahead and active Living Library verified/xeno atoms (max 3).
    // When both sources fire at a position, preserve top chip from each plus best remaining chip.
    const auto& sr = rs_lookahead[static_cast<std::size_t>(pi)];
    const auto& lv = living_chips[static_cast<std::size_t>(pi)];
    std::vector<LoomChip> l3;
    if (!sr.empty() && !lv.empty()) {
      l3.push_back(sr[0]);
      l3.push_back(lv[0]);
      std::vector<LoomChip> rest;
      for (std::size_t i = 1; i < sr.size(); ++i) rest.push_back(sr[i]);
      for (std::size_t i = 1; i < lv.size(); ++i) rest.push_back(lv[i]);
      if (!rest.empty()) {
        auto best_it = std::max_element(
            rest.begin(), rest.end(),
            [](const LoomChip& a, const LoomChip& b) { return a.score < b.score; });
        l3.push_back(*best_it);
      }
    } else {
      l3 = !sr.empty() ? sr : lv;
    }
    std::sort(l3.begin(), l3.end(), [](const LoomChip& a, const LoomChip& b) {
      if (a.score != b.score) return a.score > b.score;
      return a.detail_val > b.detail_val;
    });
    if (l3.size() > 3) l3.resize(3);
    col.latent_items = std::move(l3);

    // Exact Bifurcation Score.
    const float top_veto_score = col.vetoed_items.empty() ? 0.0f : col.vetoed_items[0].score;
    const float top_rival_prob = col.surface_rivals.empty() ? 0.0f : col.surface_rivals[0].score;
    col.bifurcation_score =
        0.45f * std::min(1.0f, col.entropy / 3.0f) +
        0.35f * std::min(1.0f, top_veto_score * 2.0f) +
        0.20f * std::min(1.0f, top_rival_prob * 2.0f);
    col.is_bifurcation = (col.bifurcation_score >= 0.35f);
  }

  // Ensure top-3 peaks with bifurcation_score >= 0.20 are also marked as bifurcations.
  std::vector<int> peak_indices;
  peak_indices.reserve(static_cast<std::size_t>(n_pos));
  for (int pi = 0; pi < n_pos; ++pi) {
    if (node.ribbon[static_cast<std::size_t>(pi)].bifurcation_score >= 0.20f) {
      peak_indices.push_back(pi);
    }
  }
  std::sort(peak_indices.begin(), peak_indices.end(), [&](int a, int b) {
    return node.ribbon[static_cast<std::size_t>(a)].bifurcation_score >
           node.ribbon[static_cast<std::size_t>(b)].bifurcation_score;
  });
  const int top_mark = std::min<int>(3, static_cast<int>(peak_indices.size()));
  for (int i = 0; i < top_mark; ++i) {
    node.ribbon[static_cast<std::size_t>(peak_indices[static_cast<std::size_t>(i)])].is_bifurcation =
        true;
  }
}

// ── Full-H Intervention Direction Resolution ──────────────────────────────────────────────────────

std::vector<float> LoomService::resolve_intervention_direction(
    ModelBackend& backend, const std::string& model_id, int hidden_dim, int mid_late_layer,
    const std::string& target_atom_id, const std::string& target_label,
    const std::string& preferred_bundle_id, std::string& resolved_label_out,
    std::atomic<bool>& cancel) {
  resolved_label_out = target_label;

  // Priority 1: Exact native full-R^H Living Library atom direction.
  if (!target_atom_id.empty()) {
    if (auto atom = concepts_.get_atom(model_id, target_atom_id, /*include_direction=*/true)) {
      if (static_cast<int>(atom->direction.size()) == hidden_dim) {
        std::vector<float> v = atom->direction;
        if (normalize_unit(v)) {
          if (resolved_label_out.empty()) {
            resolved_label_out = !atom->label.empty() ? atom->label : atom->atom_id;
          }
          return v;
        }
      }
    }
  }

  // Priority 2: Xenobrane bundle concept lifted via W_PK^+ (ridge pseudoinverse).
  if (!target_label.empty()) {
    const BraneHandle brane = find_best_brane(model_id, preferred_bundle_id);
    if (brane.bundle && brane.member && brane.member->hidden_dim == hidden_dim &&
        brane.bundle->k_dim > 0) {
      const std::string needle = to_lower_trimmed(target_label);
      int matched_cid = -1;
      for (int c = 0; c < static_cast<int>(brane.bundle->concepts.size()); ++c) {
        const auto& cm = brane.bundle->concepts[static_cast<std::size_t>(c)];
        if (to_lower_trimmed(cm.name) == needle || to_lower_trimmed(cm.full_name) == needle) {
          matched_cid = c;
          break;
        }
      }
      if (matched_cid >= 0) {
        const int K = static_cast<int>(brane.bundle->k_dim);
        const int d = std::clamp(brane.member->optimal_tap_index, 0,
                                 std::max(0, brane.member->num_taps - 1));
        const std::size_t need_pinv =
            static_cast<std::size_t>(d + 1) * static_cast<std::size_t>(K) *
            static_cast<std::size_t>(hidden_dim);
        if (brane.member->w_pk_pinv.size() >= need_pinv) {
          XenobranePin pin;
          pin.concept_id = matched_cid;
          pin.label = brane.bundle->concepts[static_cast<std::size_t>(matched_cid)].name;
          pin.delta_beta = 1.0f;
          const SculptLockSpec lifted =
              XenobraneMath::lift_pin_to_model(*brane.bundle, *brane.member, pin);
          if (static_cast<int>(lifted.direction.size()) == hidden_dim) {
            std::vector<float> v = lifted.direction;
            if (normalize_unit(v)) {
              if (resolved_label_out.empty()) resolved_label_out = pin.label;
              return v;
            }
          }
        }
      }
    }
  }

  // Priority 3: Live full-R^H direction extracted via backend.extract_residuals at mid-late tap
  // (centered unit vector).
  const std::string probe_text =
      !target_label.empty() ? target_label : (!target_atom_id.empty() ? target_atom_id : "concept");
  if (resolved_label_out.empty()) resolved_label_out = probe_text;

  ResidualExtractReq er;
  er.prompts = {probe_text};
  er.layers = {mid_late_layer};
  er.pool = "last";
  er.readout = "final";
  er.cancel = &cancel;
  const ResidualBatch rb = backend.extract_residuals(er);
  if (rb.hidden_dim == hidden_dim && rb.num_items > 0 &&
      static_cast<int>(rb.data.size()) >= hidden_dim) {
    std::vector<float> v(rb.data.begin(), rb.data.begin() + hidden_dim);
    // Center the residual direction when it has non-trivial coordinate variance.
    double mean = 0.0;
    for (float x : v) mean += std::isfinite(x) ? static_cast<double>(x) : 0.0;
    mean /= static_cast<double>(hidden_dim);
    std::vector<float> centered(static_cast<std::size_t>(hidden_dim));
    for (int i = 0; i < hidden_dim; ++i) {
      centered[static_cast<std::size_t>(i)] =
          static_cast<float>(static_cast<double>(v[static_cast<std::size_t>(i)]) - mean);
    }
    if (normalize_unit(centered)) return centered;
    if (normalize_unit(v)) return v;
  }

  return {};
}

// ── 1. Analyze Session (Root Trajectory + Stratified Ribbon) ──────────────────────────────────────

LoomAnalyzeResult LoomService::analyze_session(const LoomAnalyzeReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  LoomAnalyzeResult res;

  if (req.model_id.empty()) {
    res.ok = false;
    res.error = "model_id is required";
    return res;
  }
  if (req.prompt.empty()) {
    res.ok = false;
    res.error = "prompt is empty";
    return res;
  }

  try {
    const std::string mode = (to_lower_trimmed(req.prompt_mode) == "raw") ? "raw" : "chat";
    const bool is_chat = (mode == "chat");

    LoomNode root;
    root.node_id = "root";
    root.parent_id = "";
    root.fork_pos = -1;
    root.op = LoomForkOp::Root;
    root.intervention_label = is_chat ? "Chat Baseline" : "Raw Completion Baseline";
    root.prompt_prefix = req.prompt;
    root.user_turn = req.prompt;

    coord_.with_model(req.model_id, "loom_analyze", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      Prompt seed_prompt;
      seed_prompt.raw_text = req.prompt;
      seed_prompt.enable_thinking = false;
      std::string rendered_prefix = req.prompt;
      int prefix_tok_count = -1;

      if (is_chat) {
        seed_prompt.messages_json =
            json::array({json{{"role", "user"}, {"content", req.prompt}}})
                .dump(-1, ' ', false, json::error_handler_t::replace);
        // Capture exact chat-rendered prefix (with native special tokens) so recursive forks
        // inside the assistant's reply preserve the exact instruct chat template!
        try {
          const ModelInfo mi = b.info();
          const int final_l = std::max(0, (mi.num_layers > 0 ? mi.num_layers : 1) - 1);
          LogitLensReq pre_ll;
          pre_ll.prompt = seed_prompt;
          pre_ll.layers = {final_l};
          pre_ll.top_k = 1;
          pre_ll.max_positions = 1024;
          const auto pre_res = b.run_logit_lens(pre_ll);
          if (!pre_res.prompt_token_ids.empty()) {
            prefix_tok_count = static_cast<int>(pre_res.prompt_token_ids.size());
          }
          if (!pre_res.prompt_token_texts.empty()) {
            std::string joined;
            for (const auto& t : pre_res.prompt_token_texts) joined += t;
            if (!joined.empty()) rendered_prefix = std::move(joined);
          }
        } catch (...) {
        }
      }

      root.prompt_prefix = rendered_prefix;
      std::string full_text = rendered_prefix;
      if (req.generate_tokens > 0) {
        const LiveMirrorContext live_ctx = make_live_ctx(
            live_hub_, "/v1/loom/analyze", b, req.model_id, req.prompt,
            std::max(0, prefix_tok_count));
        const GenOutput gen = run_generation_and_ppl_prompt(
            b, seed_prompt, rendered_prefix, req.generate_tokens, req.temperature, cancel, 0.95f, 0,
            &live_ctx);
        root.text = gen.text;
        root.reasoning = gen.reasoning;
        root.mean_perplexity = gen.mean_perplexity;
        full_text += gen.text;
      } else {
        root.text = "";
        try {
          const auto ids = b.encode_plain_text(full_text);
          if (ids.size() >= 2) {
            const double nll = b.eval_nll(ids);
            if (std::isfinite(nll) && nll >= 0.0) {
              root.mean_perplexity = static_cast<float>(std::exp(std::clamp(nll, 0.0, 12.0)));
            }
          }
        } catch (...) {
        }
      }

      analyze_text_on_backend(b, req.model_id, full_text, req, root, cancel);
      root.generated_start_pos =
          resolve_generated_start_pos(root, prefix_tok_count, rendered_prefix, b);

      if (root.mean_perplexity <= 0.0f && !root.ribbon.empty()) {
        double sum_ent = 0.0;
        for (const auto& col : root.ribbon) sum_ent += static_cast<double>(col.entropy);
        root.mean_perplexity = static_cast<float>(
            std::exp(std::clamp(sum_ent / static_cast<double>(root.ribbon.size()), 0.0, 12.0)));
      }
      return 0;
    });

    LoomSession session;
    {
      std::lock_guard<std::mutex> lk(mu_);
      session.session_id = next_session_id_locked();
      session.model_id = req.model_id;
      session.root_prompt = req.prompt;
      session.prompt_mode = mode;
      session.created_at = utc_now_iso8601();
      session.nodes.push_back(std::move(root));
      sessions_[session.session_id] = session;
      session_opts_[session.session_id] = req;
      save_session_atomic_locked(session);
    }

    res.session = std::move(session);
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 2. Controlled Counterfactual Forking ──────────────────────────────────────────────────────────

LoomForkResult LoomService::fork_branch(const LoomForkReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  LoomForkResult res;
  res.session_id = req.session_id;

  if (req.session_id.empty() || req.parent_node_id.empty()) {
    res.ok = false;
    res.error = "session_id and parent_node_id are required";
    return res;
  }
  if (req.op == LoomForkOp::Root) {
    res.ok = false;
    res.error = "Cannot fork with op=root";
    return res;
  }
  if (req.op == LoomForkOp::FollowUp) {
    res.ok = false;
    res.error = "Use continue_follow_up for op=follow_up";
    return res;
  }
  if (req.op == LoomForkOp::Rollout) {
    res.ok = false;
    res.error = "Use rollout_branches for op=rollout";
    return res;
  }
  if (req.op == LoomForkOp::Inject && req.injected_text.empty() && req.target_label.empty()) {
    res.ok = false;
    res.error = "injected_text is required for op=inject";
    return res;
  }

  // Snapshot parent node and session analysis options under lock.
  std::string model_id;
  LoomNode parent;
  std::string child_id;
  LoomAnalyzeReq analyze_opts;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = sessions_.find(req.session_id);
    if (sit == sessions_.end()) {
      res.ok = false;
      res.error = "Session not found: " + req.session_id;
      return res;
    }
    const auto& sess = sit->second;
    model_id = sess.model_id;
    bool found_parent = false;
    for (const auto& n : sess.nodes) {
      if (n.node_id == req.parent_node_id) {
        parent = n;
        found_parent = true;
        break;
      }
    }
    if (!found_parent) {
      res.ok = false;
      res.error = "Parent node not found: " + req.parent_node_id;
      return res;
    }
    child_id = next_node_id(sess);
    if (auto oit = session_opts_.find(req.session_id); oit != session_opts_.end()) {
      analyze_opts = oit->second;
    } else {
      analyze_opts.model_id = model_id;
    }
  }

  const ParentSplit split = reconstruct_parent_split(parent, req.fork_pos);
  const int prefix_tok_hint = !parent.ribbon.empty() ? (split.resolved_fork_pos + 1) : -1;
  const float strength = (req.strength > 0.0f) ? req.strength : 1.0f;
  const int max_tokens = std::clamp(req.max_tokens, 1, 2048);

  try {
    const auto saved_locks = coord_.armed_sculpt_locks(model_id);

    LoomNode child;
    child.node_id = child_id;
    child.parent_id = req.parent_node_id;
    child.fork_pos = split.resolved_fork_pos;
    child.op = req.op;
    child.target_chip_label = req.target_label;
    child.target_atom_id = req.target_atom_id;
    child.forced_token_id = req.forced_token_id;
    child.strength = strength;
    child.prompt_prefix = split.prefix;

    bool created_control = false;
    LoomNode ctrl_node;

    coord_.with_model(model_id, "loom_fork", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0)
                        ? mi.num_layers
                        : (!mi.default_tap_layers.empty() ? (mi.default_tap_layers.back() + 1) : 12);
      const int H = mi.hidden_dim;
      const int final_layer = std::max(0, L - 1);
      int mid_late_layer = std::clamp((L * 70) / 100, 0, final_layer);
      if (!mi.default_tap_layers.empty()) {
        const std::size_t idx = (mi.default_tap_layers.size() * 2) / 3;
        mid_late_layer = std::clamp(
            mi.default_tap_layers[std::min(idx, mi.default_tap_layers.size() - 1)], 0, final_layer);
      }

      // RAII guard guarantees armed sculpt locks are ALWAYS restored on scope exit or exception.
      struct LockRestoreGuard {
        ModelBackend& backend;
        std::vector<SculptLockSpec> prev;
        ~LockRestoreGuard() {
          try {
            backend.set_sculpt_locks(prev);
          } catch (...) {
          }
        }
      } restore_guard{b, saved_locks};

      if (req.op == LoomForkOp::Inject || req.op == LoomForkOp::Edit) {
        const std::string inj = !req.injected_text.empty() ? req.injected_text : req.target_label;
        child.injected_text = inj;
        child.layer_start = 0;
        child.layer_end = final_layer;
        if (req.op == LoomForkOp::Inject) {
          child.intervention_label = "Inject \"" + truncate_label(inj, 40) + "\"";
        } else {
          child.intervention_label = "Edit branch";
        }

        b.set_sculpt_locks({});
        const std::string spliced_prefix = split.prefix + inj;
        if (req.max_tokens > 0) {
          const int gen_max = std::clamp(req.max_tokens, 1, 2048);
          const LiveMirrorContext live_ctx = make_live_ctx(
              live_hub_, "/v1/loom/fork", b, model_id, spliced_prefix,
              std::max(0, prefix_tok_hint));
          const GenOutput gen = run_generation_and_ppl(
              b, spliced_prefix, gen_max, req.temperature, cancel, 0.95f, 0, &live_ctx);
          child.text = inj + gen.text;
          child.reasoning = gen.reasoning;
          child.mean_perplexity = gen.mean_perplexity;
        } else {
          child.text = inj;
          child.reasoning.clear();
          try {
            const auto ids = b.encode_plain_text(spliced_prefix);
            if (ids.size() >= 2) {
              const double nll = b.eval_nll(ids);
              if (std::isfinite(nll) && nll >= 0.0) {
                child.mean_perplexity = static_cast<float>(std::exp(std::clamp(nll, 0.0, 12.0)));
              }
            }
          } catch (...) {
          }
        }

        if (req.analyze_child) {
          analyze_text_on_backend(b, model_id, split.prefix + child.text, analyze_opts, child,
                                  cancel);
        }
        child.generated_start_pos =
            resolve_generated_start_pos(child, prefix_tok_hint, split.prefix, b);
        if (child.mean_perplexity <= 0.0f && !child.ribbon.empty()) {
          double sum_ent = 0.0;
          for (const auto& col : child.ribbon) sum_ent += static_cast<double>(col.entropy);
          child.mean_perplexity = static_cast<float>(
              std::exp(std::clamp(sum_ent / static_cast<double>(child.ribbon.size()), 0.0, 12.0)));
        }
        return 0;
      }

      if (req.op == LoomForkOp::SurfaceToken) {
        // Resolve exact forced token text (preserving word-boundary spacing cleanly).
        std::string forced_text = req.target_label;
        if (split.ribbon_idx >= 0 &&
            split.ribbon_idx < static_cast<int>(parent.ribbon.size())) {
          const auto& pcol = parent.ribbon[static_cast<std::size_t>(split.ribbon_idx)];
          for (const auto& chip : pcol.surface_rivals) {
            const bool id_match = (req.forced_token_id >= 0 && chip.token_id == req.forced_token_id);
            const bool lbl_match =
                (!req.target_label.empty() &&
                 to_lower_trimmed(chip.label) == to_lower_trimmed(req.target_label));
            if (id_match || lbl_match) {
              if (child.forced_token_id < 0) child.forced_token_id = chip.token_id;
              if (child.target_chip_label.empty()) child.target_chip_label = chip.label;
              if (forced_text.empty()) {
                forced_text = !chip.merged_variants.empty() ? chip.merged_variants[0] : chip.label;
              }
              break;
            }
          }
        }

        if (!forced_text.empty() && !split.prefix.empty()) {
          const unsigned char first_c = static_cast<unsigned char>(forced_text.front());
          const unsigned char last_p = static_cast<unsigned char>(split.prefix.back());
          const bool forced_starts_word = std::isalnum(first_c) != 0;
          const bool prefix_ends_space = std::isspace(last_p) != 0;
          bool expects_leading_space = true;
          if (split.ribbon_idx >= 0 &&
              split.ribbon_idx + 1 < static_cast<int>(parent.ribbon.size())) {
            const auto& next_tok =
                parent.ribbon[static_cast<std::size_t>(split.ribbon_idx + 1)].token_text;
            if (!next_tok.empty() &&
                std::isspace(static_cast<unsigned char>(next_tok.front())) == 0) {
              expects_leading_space = false;
            }
          }
          if (expects_leading_space && forced_starts_word && !prefix_ends_space) {
            forced_text = " " + forced_text;
          }
        }

        child.intervention_label =
            "Surface: " +
            (!child.target_chip_label.empty() ? child.target_chip_label : clean_token_display(forced_text));
        child.layer_start = 0;
        child.layer_end = final_layer;

        b.set_sculpt_locks({});
        const std::string forced_prefix = split.prefix + forced_text;
        const LiveMirrorContext live_ctx = make_live_ctx(
            live_hub_, "/v1/loom/fork", b, model_id, forced_prefix,
            std::max(0, prefix_tok_hint));
        const GenOutput gen = run_generation_and_ppl(
            b, forced_prefix, max_tokens, req.temperature, cancel, 0.95f, 0, &live_ctx);
        child.text = forced_text + gen.text;
        child.reasoning = gen.reasoning;
        child.mean_perplexity = gen.mean_perplexity;

        if (req.analyze_child) {
          analyze_text_on_backend(b, model_id, split.prefix + child.text, analyze_opts, child,
                                  cancel);
        }
        child.generated_start_pos =
            resolve_generated_start_pos(child, prefix_tok_hint, split.prefix, b);
        return 0;
      }

      // Knockout / Rescue / explicit RandomControl: resolve full-R^H unit direction `v`.
      std::string resolved_label = req.target_label;
      std::vector<float> dir = resolve_intervention_direction(
          b, model_id, H, mid_late_layer, req.target_atom_id, req.target_label,
          analyze_opts.bundle_id, resolved_label, cancel);
      if (static_cast<int>(dir.size()) != H || H <= 0) {
        throw std::runtime_error("Failed to resolve full-H intervention direction for '" +
                                 (resolved_label.empty() ? req.target_atom_id : resolved_label) +
                                 "'");
      }

      const int layer_start =
          (req.layer_start >= 0) ? std::clamp(req.layer_start, 0, final_layer) : std::max(0, L / 4);
      const int layer_end = (req.layer_end >= 0)
                                ? std::clamp(req.layer_end, layer_start, final_layer)
                                : std::clamp((3 * L) / 4, layer_start, final_layer);

      child.layer_start = layer_start;
      child.layer_end = layer_end;
      child.target_chip_label = resolved_label;

      const uint64_t ctrl_seed =
          fnv1a_64(req.session_id + "|" + req.parent_node_id + "|" +
                   std::to_string(split.resolved_fork_pos) + "|" + resolved_label) ^
          0x9E3779B97F4A7C15ULL;

      const bool is_knockout = (req.op == LoomForkOp::Knockout || req.op == LoomForkOp::RandomControl);
      std::vector<float> active_dir =
          (req.op == LoomForkOp::RandomControl)
              ? NonverbalEngine::make_matched_orthogonal_control(dir, ctrl_seed)
              : dir;

      SculptLockSpec main_lock;
      main_lock.id = "loom_" + child_id;
      main_lock.label = resolved_label;
      main_lock.direction = active_dir;
      main_lock.strength = strength;
      main_lock.directional_ablate = is_knockout;
      main_lock.layer_start = layer_start;
      main_lock.layer_end = layer_end;
      main_lock.origin = "loom:" + loom_fork_op_to_string(req.op);

      std::vector<SculptLockSpec> target_locks = {main_lock};

      // Optional Rescue companion: ablate the baseline winner direction orthogonalized against `dir`.
      if (req.op == LoomForkOp::Rescue && req.ablate_winner_on_rescue &&
          split.ribbon_idx >= 0 && split.ribbon_idx + 1 < static_cast<int>(parent.ribbon.size())) {
        const std::string win_tok =
            clean_token_display(parent.ribbon[static_cast<std::size_t>(split.ribbon_idx + 1)].token_text);
        if (!win_tok.empty()) {
          std::string win_lbl;
          std::vector<float> v_win = resolve_intervention_direction(
              b, model_id, H, mid_late_layer, "", win_tok, analyze_opts.bundle_id, win_lbl, cancel);
          if (static_cast<int>(v_win.size()) == H) {
            const float proj = static_cast<float>(dot_f32(v_win.data(), active_dir.data(), H));
            for (int i = 0; i < H; ++i) {
              v_win[static_cast<std::size_t>(i)] -= proj * active_dir[static_cast<std::size_t>(i)];
            }
            if (normalize_unit(v_win)) {
              SculptLockSpec win_lock;
              win_lock.id = "loom_" + child_id + "_ablate_winner";
              win_lock.label = "Ablate winner (" + win_tok + ")";
              win_lock.direction = std::move(v_win);
              win_lock.strength = strength;
              win_lock.directional_ablate = true;
              win_lock.layer_start = layer_start;
              win_lock.layer_end = layer_end;
              win_lock.origin = "loom:rescue_ablate_winner";
              target_locks.push_back(std::move(win_lock));
            }
          }
        }
      }

      if (req.op == LoomForkOp::Knockout) {
        child.intervention_label = "Knockout: " + resolved_label;
      } else if (req.op == LoomForkOp::Rescue) {
        child.intervention_label = "Rescue: " + resolved_label;
      } else {
        child.intervention_label = "Random Control: " + resolved_label;
      }

      // Build sequence tokens for exact NLL shift evaluation on parent's post-fork continuation.
      auto build_eval_seq = [&](const std::string& fallback_cont) -> std::vector<int32_t> {
        const std::string eval_text =
            !split.post_fork_text.empty() ? (split.prefix + split.post_fork_text)
                                          : (split.prefix + fallback_cont);
        std::vector<int32_t> seq = b.encode_plain_text(eval_text);
        if (seq.size() < 2 && !parent.ribbon.empty()) {
          seq.clear();
          for (const auto& col : parent.ribbon) {
            if (col.token_id >= 0) seq.push_back(col.token_id);
          }
        }
        return seq;
      };

      // 1. Run target intervention generation.
      b.set_sculpt_locks(target_locks);
      const LiveMirrorContext live_ctx = make_live_ctx(
          live_hub_, "/v1/loom/fork", b, model_id, split.prefix, std::max(0, prefix_tok_hint));
      const GenOutput target_gen = run_generation_and_ppl(
          b, split.prefix, max_tokens, req.temperature, cancel, 0.95f, 0, &live_ctx);
      child.text = target_gen.text;
      child.reasoning = target_gen.reasoning;
      child.mean_perplexity = target_gen.mean_perplexity;

      // 2. Evaluate exact NLL under baseline vs intervened locks.
      const std::vector<int32_t> eval_seq = build_eval_seq(target_gen.text);
      double nll_base = 0.0;
      double nll_target = 0.0;
      bool have_nll = false;
      if (eval_seq.size() >= 2) {
        try {
          b.set_sculpt_locks({});
          nll_base = b.eval_nll(eval_seq);
          b.set_sculpt_locks(target_locks);
          nll_target = b.eval_nll(eval_seq);
          if (std::isfinite(nll_base) && std::isfinite(nll_target)) {
            child.kl_delta = static_cast<float>(std::fabs(nll_target - nll_base));
            have_nll = true;
          }
        } catch (...) {
        }
      }

      // 3. Optional Stratified Ribbon analysis on the newly created counterfactual child.
      if (req.analyze_child) {
        b.set_sculpt_locks(target_locks);
        analyze_text_on_backend(b, model_id, split.prefix + child.text, analyze_opts, child,
                                cancel);
      }
      child.generated_start_pos =
          resolve_generated_start_pos(child, prefix_tok_hint, split.prefix, b);

      // 4. Automatic matched-norm orthogonal RandomControl sibling for Knockout / Rescue.
      if (req.include_random_control &&
          (req.op == LoomForkOp::Knockout || req.op == LoomForkOp::Rescue)) {
        const std::vector<float> ctrl_dir =
            NonverbalEngine::make_matched_orthogonal_control(dir, ctrl_seed);

        SculptLockSpec ctrl_lock = main_lock;
        ctrl_lock.id = "loom_" + child_id + "_ctrl";
        ctrl_lock.label = "matched_orthogonal_control";
        ctrl_lock.direction = ctrl_dir;
        ctrl_lock.origin = "loom:random_control";

        b.set_sculpt_locks({ctrl_lock});
        const GenOutput ctrl_gen =
            run_generation_and_ppl(b, split.prefix, max_tokens, req.temperature, cancel);

        float ctrl_kl = 0.0f;
        if (have_nll && eval_seq.size() >= 2) {
          try {
            const double nll_ctrl = b.eval_nll(eval_seq);
            if (std::isfinite(nll_ctrl)) {
              ctrl_kl = static_cast<float>(std::fabs(nll_ctrl - nll_base));
            }
          } catch (...) {
          }
        }

        child.control_kl_delta = ctrl_kl;
        child.causal_ratio = child.kl_delta / std::max(ctrl_kl, 1e-4f);
        const float seq_steps =
            static_cast<float>(std::max<std::size_t>(1, eval_seq.size() > 1 ? eval_seq.size() - 1 : 1));
        const float total_nats_delta = child.kl_delta * seq_steps;
        child.causal_clears_control =
            ((child.kl_delta >= 0.015f || total_nats_delta >= 0.25f) && child.causal_ratio >= 1.8f);
        child.control_sibling_id = child_id + "_ctrl";

        ctrl_node.node_id = child_id + "_ctrl";
        ctrl_node.parent_id = req.parent_node_id;
        ctrl_node.control_sibling_id.clear();
        ctrl_node.fork_pos = split.resolved_fork_pos;
        ctrl_node.op = LoomForkOp::RandomControl;
        ctrl_node.intervention_label = "Random Control (" + resolved_label + ")";
        ctrl_node.target_chip_label = resolved_label;
        ctrl_node.target_atom_id = req.target_atom_id;
        ctrl_node.layer_start = layer_start;
        ctrl_node.layer_end = layer_end;
        ctrl_node.strength = strength;
        ctrl_node.prompt_prefix = split.prefix;
        ctrl_node.text = ctrl_gen.text;
        ctrl_node.reasoning = ctrl_gen.reasoning;
        ctrl_node.generated_start_pos =
            resolve_generated_start_pos(ctrl_node, prefix_tok_hint, split.prefix, b);
        ctrl_node.mean_perplexity = ctrl_gen.mean_perplexity;
        ctrl_node.kl_delta = ctrl_kl;
        ctrl_node.control_kl_delta = ctrl_kl;
        ctrl_node.causal_ratio = 1.0f;
        ctrl_node.causal_clears_control = false;
        created_control = true;
      }

      return 0;
    });

    // Commit child (+ optional control sibling) into session and persist atomically.
    LoomSession updated_session;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto sit = sessions_.find(req.session_id);
      if (sit == sessions_.end()) {
        res.ok = false;
        res.error = "Session disappeared during fork: " + req.session_id;
        return res;
      }
      const std::string committed_id = next_node_id(sit->second);
      child.node_id = committed_id;
      if (created_control) {
        child.control_sibling_id = committed_id + "_ctrl";
        ctrl_node.node_id = committed_id + "_ctrl";
      }
      sit->second.nodes.push_back(child);
      if (created_control) sit->second.nodes.push_back(ctrl_node);
      save_session_atomic_locked(sit->second);
      updated_session = sit->second;
    }

    res.node = std::move(child);
    res.has_control_sibling = created_control;
    if (created_control) res.control_node = std::move(ctrl_node);
    res.session = std::move(updated_session);
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 2b. Multi-Turn Follow-Up Continuation ─────────────────────────────────────────────────────────

LoomForkResult LoomService::continue_follow_up(const LoomFollowUpReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  LoomForkResult res;
  res.session_id = req.session_id;

  if (req.session_id.empty() || req.parent_node_id.empty()) {
    res.ok = false;
    res.error = "session_id and parent_node_id are required";
    return res;
  }
  if (req.user_message.empty()) {
    res.ok = false;
    res.error = "user_message is required";
    return res;
  }

  LoomSession sess_snap;
  LoomNode parent;
  LoomAnalyzeReq analyze_opts;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = sessions_.find(req.session_id);
    if (sit == sessions_.end()) {
      res.ok = false;
      res.error = "Session not found: " + req.session_id;
      return res;
    }
    sess_snap = sit->second;
    bool found_parent = false;
    for (const auto& n : sess_snap.nodes) {
      if (n.node_id == req.parent_node_id) {
        parent = n;
        found_parent = true;
        break;
      }
    }
    if (!found_parent) {
      res.ok = false;
      res.error = "Parent node not found: " + req.parent_node_id;
      return res;
    }
    if (auto oit = session_opts_.find(req.session_id); oit != session_opts_.end()) {
      analyze_opts = oit->second;
    } else {
      analyze_opts.model_id = sess_snap.model_id;
    }
  }

  const bool is_chat = (to_lower_trimmed(sess_snap.prompt_mode) != "raw");
  const int max_tokens = std::clamp(req.max_tokens, 1, 2048);
  const std::string model_id = sess_snap.model_id;

  try {
    LoomNode child;
    child.parent_id = req.parent_node_id;
    child.fork_pos = !parent.ribbon.empty() ? parent.ribbon.back().pos : -1;
    child.op = LoomForkOp::FollowUp;
    child.user_turn = req.user_message;
    child.intervention_label = "Follow-up: " + truncate_label(req.user_message, 48);

    coord_.with_model(model_id, "loom_continue", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0)
                        ? mi.num_layers
                        : (!mi.default_tap_layers.empty() ? (mi.default_tap_layers.back() + 1) : 12);
      const int final_layer = std::max(0, L - 1);
      child.layer_start = 0;
      child.layer_end = final_layer;

      Prompt follow_prompt;
      follow_prompt.enable_thinking = false;
      std::string rendered_prefix;
      int prefix_tok_count = -1;

      if (is_chat) {
        const json msgs =
            build_chat_messages_for_lineage(sess_snap, req.parent_node_id, req.user_message);
        follow_prompt.messages_json = msgs.dump(-1, ' ', false, json::error_handler_t::replace);
        follow_prompt.raw_text = req.user_message;
        rendered_prefix = parent.prompt_prefix + parent.text + "\n\n" + req.user_message + "\n";
        try {
          LogitLensReq pre_ll;
          pre_ll.prompt = follow_prompt;
          pre_ll.layers = {final_layer};
          pre_ll.top_k = 1;
          pre_ll.max_positions = 1024;
          const auto pre_res = b.run_logit_lens(pre_ll);
          if (!pre_res.prompt_token_ids.empty()) {
            prefix_tok_count = static_cast<int>(pre_res.prompt_token_ids.size());
          }
          if (!pre_res.prompt_token_texts.empty()) {
            std::string joined;
            for (const auto& t : pre_res.prompt_token_texts) joined += t;
            if (!joined.empty()) rendered_prefix = std::move(joined);
          }
        } catch (...) {
        }
      } else {
        rendered_prefix = parent.prompt_prefix + parent.text + "\n\n" + req.user_message + "\n";
        follow_prompt.raw_text = rendered_prefix;
      }

      child.prompt_prefix = rendered_prefix;
      const LiveMirrorContext live_ctx = make_live_ctx(
          live_hub_, "/v1/loom/continue", b, model_id, req.user_message,
          std::max(0, prefix_tok_count));
      const GenOutput gen = run_generation_and_ppl_prompt(
          b, follow_prompt, rendered_prefix, max_tokens, req.temperature, cancel, 0.95f, 0,
          &live_ctx);
      child.text = gen.text;
      child.reasoning = gen.reasoning;
      child.mean_perplexity = gen.mean_perplexity;

      if (req.analyze_child) {
        analyze_text_on_backend(b, model_id, rendered_prefix + child.text, analyze_opts, child,
                                cancel);
      }
      child.generated_start_pos =
          resolve_generated_start_pos(child, prefix_tok_count, rendered_prefix, b);

      if (child.mean_perplexity <= 0.0f && !child.ribbon.empty()) {
        double sum_ent = 0.0;
        for (const auto& col : child.ribbon) sum_ent += static_cast<double>(col.entropy);
        child.mean_perplexity = static_cast<float>(
            std::exp(std::clamp(sum_ent / static_cast<double>(child.ribbon.size()), 0.0, 12.0)));
      }
      return 0;
    });

    LoomSession updated_session;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto sit = sessions_.find(req.session_id);
      if (sit == sessions_.end()) {
        res.ok = false;
        res.error = "Session disappeared during follow-up: " + req.session_id;
        return res;
      }
      child.node_id = next_node_id(sit->second);
      sit->second.nodes.push_back(child);
      save_session_atomic_locked(sit->second);
      updated_session = sit->second;
    }

    res.node = std::move(child);
    res.has_control_sibling = false;
    res.session = std::move(updated_session);
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 2c. Multi-Sample Rollout ×N ───────────────────────────────────────────────────────────────────

LoomRolloutResult LoomService::rollout_branches(const LoomRolloutReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  LoomRolloutResult res;
  res.session_id = req.session_id;

  if (req.session_id.empty() || req.parent_node_id.empty()) {
    res.ok = false;
    res.error = "session_id and parent_node_id are required";
    return res;
  }

  std::string model_id;
  LoomNode parent;
  LoomAnalyzeReq analyze_opts;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = sessions_.find(req.session_id);
    if (sit == sessions_.end()) {
      res.ok = false;
      res.error = "Session not found: " + req.session_id;
      return res;
    }
    const auto& sess = sit->second;
    model_id = sess.model_id;
    bool found_parent = false;
    for (const auto& n : sess.nodes) {
      if (n.node_id == req.parent_node_id) {
        parent = n;
        found_parent = true;
        break;
      }
    }
    if (!found_parent) {
      res.ok = false;
      res.error = "Parent node not found: " + req.parent_node_id;
      return res;
    }
    if (auto oit = session_opts_.find(req.session_id); oit != session_opts_.end()) {
      analyze_opts = oit->second;
    } else {
      analyze_opts.model_id = model_id;
    }
  }

  const ParentSplit split = reconstruct_parent_split(parent, req.fork_pos);
  const int prefix_tok_hint = !parent.ribbon.empty() ? (split.resolved_fork_pos + 1) : -1;
  const int count = std::clamp(req.count, 1, 6);
  const int max_tokens = std::clamp(req.max_tokens, 1, 2048);
  const float temp = std::max(0.25f, req.temperature);
  const float top_p = std::clamp(req.top_p, 0.05f, 1.0f);

  std::ostringstream t_oss;
  t_oss << std::fixed << std::setprecision(2) << temp;
  const std::string temp_str = t_oss.str();

  const uint64_t now_ns =
      static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  uint64_t base_seed =
      fnv1a_64(req.session_id + "|" + req.parent_node_id + "|" +
               std::to_string(split.resolved_fork_pos)) ^
      now_ns ^ 0x517CC1B727220A95ULL;
  if (base_seed == 0) base_seed = 1ULL;

  try {
    std::vector<LoomNode> created_nodes;
    created_nodes.reserve(static_cast<std::size_t>(count));

    coord_.with_model(model_id, "loom_rollout", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0)
                        ? mi.num_layers
                        : (!mi.default_tap_layers.empty() ? (mi.default_tap_layers.back() + 1) : 12);
      const int final_layer = std::max(0, L - 1);

      for (int i = 0; i < count; ++i) {
        if (cancel.load()) break;

        uint64_t sample_seed = base_seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        if (sample_seed == 0) sample_seed = static_cast<uint64_t>(i + 1);

        LoomNode child;
        child.parent_id = req.parent_node_id;
        child.fork_pos = split.resolved_fork_pos;
        child.op = LoomForkOp::Rollout;
        child.intervention_label =
            "Rollout #" + std::to_string(i + 1) + " (T=" + temp_str + ")";
        child.layer_start = 0;
        child.layer_end = final_layer;
        child.prompt_prefix = split.prefix;

        const LiveMirrorContext live_ctx = make_live_ctx(
            live_hub_, "/v1/loom/rollout", b, model_id, split.prefix,
            std::max(0, prefix_tok_hint));
        const GenOutput gen = run_generation_and_ppl(
            b, split.prefix, max_tokens, temp, cancel, top_p, sample_seed, &live_ctx);
        child.text = gen.text;
        child.reasoning = gen.reasoning;
        child.mean_perplexity = gen.mean_perplexity;

        if (req.analyze_children) {
          analyze_text_on_backend(b, model_id, split.prefix + child.text, analyze_opts, child,
                                  cancel);
        }
        child.generated_start_pos =
            resolve_generated_start_pos(child, prefix_tok_hint, split.prefix, b);

        if (child.mean_perplexity <= 0.0f && !child.ribbon.empty()) {
          double sum_ent = 0.0;
          for (const auto& col : child.ribbon) sum_ent += static_cast<double>(col.entropy);
          child.mean_perplexity = static_cast<float>(
              std::exp(std::clamp(sum_ent / static_cast<double>(child.ribbon.size()), 0.0, 12.0)));
        }
        created_nodes.push_back(std::move(child));
      }
      return 0;
    });

    LoomSession updated_session;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto sit = sessions_.find(req.session_id);
      if (sit == sessions_.end()) {
        res.ok = false;
        res.error = "Session disappeared during rollout: " + req.session_id;
        return res;
      }
      for (auto& child : created_nodes) {
        child.node_id = next_node_id(sit->second);
        sit->second.nodes.push_back(child);
      }
      save_session_atomic_locked(sit->second);
      updated_session = sit->second;
    }

    res.nodes = std::move(created_nodes);
    res.session = std::move(updated_session);
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 2d. Export Single DAG Lineage Chain -> Full Cortical Autobrane Flight ─────────────────────────

LoomToAutobraneResult LoomService::export_chain_to_autobrane(const LoomToAutobraneReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  LoomToAutobraneResult res;
  res.session_id = req.session_id;
  res.node_id = req.node_id;

  if (req.session_id.empty()) {
    res.ok = false;
    res.error = "session_id is required";
    return res;
  }

  LoomSession sess_snap;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = sessions_.find(req.session_id);
    if (sit == sessions_.end()) {
      res.ok = false;
      res.error = "Session not found: " + req.session_id;
      return res;
    }
    sess_snap = sit->second;
  }

  if (sess_snap.nodes.empty()) {
    res.ok = false;
    res.error = "Session has no nodes: " + req.session_id;
    return res;
  }

  std::unordered_map<std::string, const LoomNode*> by_id;
  by_id.reserve(sess_snap.nodes.size());
  for (const auto& n : sess_snap.nodes) by_id[n.node_id] = &n;

  const std::string resolved_node_id =
      req.node_id.empty() ? sess_snap.nodes.front().node_id : req.node_id;
  res.node_id = resolved_node_id;

  auto tit = by_id.find(resolved_node_id);
  if (tit == by_id.end()) {
    res.ok = false;
    res.error = "Node not found: " + resolved_node_id;
    return res;
  }

  // Walk parent_id back to root (with cycle guard) and reverse -> exact single chain [root .. target].
  std::vector<const LoomNode*> lineage;
  std::unordered_set<std::string> visited;
  std::string cur = resolved_node_id;
  while (!cur.empty()) {
    if (!visited.insert(cur).second) break;
    auto it = by_id.find(cur);
    if (it == by_id.end()) break;
    lineage.push_back(it->second);
    cur = it->second->parent_id;
  }
  std::reverse(lineage.begin(), lineage.end());

  const LoomNode& target = *lineage.back();
  std::string full_text = target.prompt_prefix + target.text;
  if (full_text.empty()) {
    for (auto it = lineage.rbegin(); it != lineage.rend(); ++it) {
      const std::string cand = (*it)->prompt_prefix + (*it)->text;
      if (!cand.empty()) {
        full_text = cand;
        break;
      }
    }
  }
  if (full_text.empty()) full_text = sess_snap.root_prompt;
  if (full_text.empty()) {
    res.ok = false;
    res.error = "Target chain has empty text";
    return res;
  }

  res.model_id = sess_snap.model_id;

  auto f32_to_bf16 = [](float f) noexcept -> uint16_t {
    if (!std::isfinite(f)) return 0;
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  };

  auto seg_label_for = [](const LoomNode& n) -> std::string {
    if (n.op == LoomForkOp::Root) return "Root";
    if (!n.intervention_label.empty()) return truncate_label(n.intervention_label, 38);
    if (!n.user_turn.empty()) return "Follow-up: " + truncate_label(n.user_turn, 32);
    if (!n.target_chip_label.empty()) {
      return loom_fork_op_to_string(n.op) + ": " + truncate_label(n.target_chip_label, 30);
    }
    return loom_fork_op_to_string(n.op);
  };

  try {
    const auto saved_locks = coord_.armed_sculpt_locks(sess_snap.model_id);
    const int max_keep = std::clamp(req.max_tokens > 0 ? req.max_tokens : 2048, 8, 2048);

    coord_.with_model(
        sess_snap.model_id, "loom_to_autobrane", [&](ModelBackend& b, std::atomic<bool>& cancel) {
          struct LockRestoreGuard {
            ModelBackend& backend;
            std::vector<SculptLockSpec> prev;
            ~LockRestoreGuard() {
              try {
                backend.set_sculpt_locks(prev);
              } catch (...) {
              }
            }
          } restore_guard{b, saved_locks};

          // Evaluate the exact single-chain trajectory on the clean cortical manifold.
          b.set_sculpt_locks({});

          const ModelInfo mi = b.info();
          const int L = (mi.num_layers > 0)
                            ? mi.num_layers
                            : (!mi.default_tap_layers.empty() ? (mi.default_tap_layers.back() + 1) : 12);

          ResidualExtractReq er;
          er.prompts = {full_text};
          if (!mi.default_tap_layers.empty()) {
            er.layers = mi.default_tap_layers;
            for (int& l : er.layers) l = std::clamp(l, 0, std::max(0, L - 1));
            std::sort(er.layers.begin(), er.layers.end());
            er.layers.erase(std::unique(er.layers.begin(), er.layers.end()), er.layers.end());
          }
          er.pool = "all_tokens";
          er.readout = "final";
          er.cancel = &cancel;

          const ResidualBatch rb = b.extract_residuals(er);
          const int T_orig = rb.num_items;
          const int num_taps = rb.num_layers;
          const int H = rb.hidden_dim;
          const std::size_t expected_f32 =
              static_cast<std::size_t>(std::max(0, T_orig)) *
              static_cast<std::size_t>(std::max(0, num_taps)) *
              static_cast<std::size_t>(std::max(0, H));
          if (T_orig <= 0 || num_taps <= 0 || H <= 0 || rb.data.size() < expected_f32) {
            throw std::runtime_error("Backend returned empty residual trajectory for Loom chain");
          }

          // Reconstruct cumulative byte offsets along token_texts[0..T_orig-1] for exact segment spans.
          std::vector<std::string> tok_texts(static_cast<std::size_t>(T_orig));
          std::vector<int32_t> tok_ids(static_cast<std::size_t>(T_orig), -1);
          std::vector<std::size_t> cum_bytes(static_cast<std::size_t>(T_orig) + 1, 0);
          for (int t = 0; t < T_orig; ++t) {
            const std::size_t ti = static_cast<std::size_t>(t);
            if (ti < rb.token_ids.size()) tok_ids[ti] = rb.token_ids[ti];
            if (ti < rb.token_texts.size()) {
              tok_texts[ti] = rb.token_texts[ti];
            } else {
              tok_texts[ti] = "#" + std::to_string(tok_ids[ti]);
            }
            cum_bytes[ti + 1] = cum_bytes[ti] + tok_texts[ti].size();
          }

          auto byte_to_tok_idx = [&](std::size_t byte_off, int fallback_pos) -> int {
            if (cum_bytes.back() == 0) {
              return std::clamp(fallback_pos, 0, T_orig - 1);
            }
            auto it = std::lower_bound(cum_bytes.begin(), cum_bytes.end(), byte_off);
            const int idx = static_cast<int>(it - cum_bytes.begin());
            return std::clamp(idx, 0, T_orig - 1);
          };

          // Compute exact raw start position for each node in the single lineage chain.
          const int M = static_cast<int>(lineage.size());
          std::vector<int> starts(static_cast<std::size_t>(M), 0);
          for (int i = 1; i < M; ++i) {
            const LoomNode& nd = *lineage[static_cast<std::size_t>(i)];
            const LoomNode& prev = *lineage[static_cast<std::size_t>(i - 1)];
            const int fallback = (nd.fork_pos >= 0) ? (nd.fork_pos + 1) : std::max(0, nd.generated_start_pos);
            std::size_t byte_boundary = 0;
            bool have_boundary = false;
            if (nd.op == LoomForkOp::FollowUp) {
              const std::string prev_full = prev.prompt_prefix + prev.text;
              if (!prev_full.empty() && full_text.size() >= prev_full.size() &&
                  full_text.compare(0, prev_full.size(), prev_full) == 0) {
                byte_boundary = prev_full.size();
                have_boundary = true;
              } else if (!nd.user_turn.empty()) {
                const auto pos = nd.prompt_prefix.rfind(nd.user_turn);
                if (pos != std::string::npos) {
                  byte_boundary = pos;
                  have_boundary = true;
                }
              }
            } else if (!nd.prompt_prefix.empty()) {
              byte_boundary = nd.prompt_prefix.size();
              have_boundary = true;
            }
            starts[static_cast<std::size_t>(i)] =
                have_boundary ? byte_to_tok_idx(byte_boundary, fallback)
                              : std::clamp(fallback, 0, T_orig - 1);
          }

          // Enforce non-decreasing starts backwards so earlier child forks cleanly truncate parent spans.
          for (int i = M - 2; i >= 0; --i) {
            starts[static_cast<std::size_t>(i)] =
                std::min(starts[static_cast<std::size_t>(i)],
                         starts[static_cast<std::size_t>(i + 1)]);
          }

          // Keep up to `max_keep` trailing tokens (2048 default; full chain unless > 2048 tokens).
          const int slice_start = std::max(0, T_orig - max_keep);
          const int T = T_orig - slice_start;

          res.num_tokens = T;
          res.num_taps = num_taps;
          res.hidden_dim = H;
          res.layer_indices = rb.layer_indices;
          res.layer_labels = rb.layer_labels;
          if (static_cast<int>(res.layer_labels.size()) < num_taps) {
            res.layer_labels.resize(static_cast<std::size_t>(num_taps));
            for (int d = 0; d < num_taps; ++d) {
              if (res.layer_labels[static_cast<std::size_t>(d)].empty()) {
                const int blk = (d < static_cast<int>(res.layer_indices.size()))
                                    ? res.layer_indices[static_cast<std::size_t>(d)]
                                    : d;
                res.layer_labels[static_cast<std::size_t>(d)] =
                    "D" + std::to_string(d) + "·L" + std::to_string(blk);
              }
            }
          }

          res.token_ids.assign(tok_ids.begin() + slice_start, tok_ids.end());
          res.token_texts.assign(tok_texts.begin() + slice_start, tok_texts.end());

          // Scan <think> / </think> markers across the full sequence to preserve thinking highlights.
          res.in_thinking.assign(static_cast<std::size_t>(T), 0);
          bool in_think = false;
          for (int t = 0; t < T_orig; ++t) {
            const std::string& tx = tok_texts[static_cast<std::size_t>(t)];
            bool cur_think = in_think;
            if (tx.find("<think>") != std::string::npos || tx.find("[THINK]") != std::string::npos) {
              in_think = true;
              cur_think = true;
            } else if (tx.find("</think>") != std::string::npos ||
                       tx.find("[/THINK]") != std::string::npos) {
              cur_think = true;
              in_think = false;
            }
            if (t >= slice_start) {
              res.in_thinking[static_cast<std::size_t>(t - slice_start)] = cur_think ? 1 : 0;
            }
          }

          // Finalize lineage segments mapped onto [0 .. T - 1].
          res.segments.clear();
          res.segments.reserve(static_cast<std::size_t>(M));
          std::ostringstream sum_oss;
          for (int i = 0; i < M; ++i) {
            const LoomNode& nd = *lineage[static_cast<std::size_t>(i)];
            const int s_orig = starts[static_cast<std::size_t>(i)];
            const int e_orig = (i + 1 < M) ? (starts[static_cast<std::size_t>(i + 1)] - 1) : (T_orig - 1);
            LoomAutobraneSegment seg;
            seg.node_id = nd.node_id;
            seg.op = nd.op;
            seg.label = seg_label_for(nd);
            seg.user_turn = nd.user_turn;
            seg.start_pos = std::clamp(s_orig - slice_start, 0, T - 1);
            seg.end_pos = (e_orig < s_orig)
                              ? (seg.start_pos - 1)
                              : std::clamp(e_orig - slice_start, seg.start_pos, T - 1);
            seg.fork_pos = nd.fork_pos;
            seg.mean_perplexity = nd.mean_perplexity;
            res.segments.push_back(std::move(seg));

            if (i > 0) sum_oss << " → ";
            sum_oss << nd.node_id;
            if (nd.op != LoomForkOp::Root) {
              sum_oss << " (" << loom_fork_op_to_string(nd.op) << ")";
            }
          }
          res.chain_summary = sum_oss.str();

          // Encode flat [T, num_taps, H] FP32 residuals into compact BF16 payload.
          const std::size_t stride =
              static_cast<std::size_t>(num_taps) * static_cast<std::size_t>(H);
          const std::size_t total_vals = static_cast<std::size_t>(T) * stride;
          res.taps_bf16.resize(total_vals);
          const float* src = rb.data.data() + static_cast<std::size_t>(slice_start) * stride;
          for (std::size_t k = 0; k < total_vals; ++k) {
            res.taps_bf16[k] = f32_to_bf16(src[k]);
          }
          return 0;
        });
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 3. Session & Tree Management ──────────────────────────────────────────────────────────────────

std::optional<LoomSession> LoomService::toggle_bookmark(const std::string& session_id,
                                                        const std::string& node_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) return std::nullopt;
  for (auto& n : sit->second.nodes) {
    if (n.node_id == node_id) {
      n.bookmarked = !n.bookmarked;
      save_session_atomic_locked(sit->second);
      return sit->second;
    }
  }
  return std::nullopt;
}

std::vector<LoomSessionSummary> LoomService::list_sessions(const std::string& model_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<LoomSessionSummary> out;
  out.reserve(sessions_.size());
  for (const auto& [_, sess] : sessions_) {
    if (!model_id.empty() && sess.model_id != model_id) continue;
    out.push_back(make_summary(sess));
  }
  std::sort(out.begin(), out.end(), [](const LoomSessionSummary& a, const LoomSessionSummary& b) {
    if (a.created_at != b.created_at) return a.created_at > b.created_at;
    return a.session_id > b.session_id;
  });
  return out;
}

std::optional<LoomSession> LoomService::get_session(const std::string& session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) return std::nullopt;
  return it->second;
}

bool LoomService::prune_node(const std::string& session_id, const std::string& node_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) return false;

  auto& nodes = sit->second.nodes;
  const LoomNode* target = nullptr;
  for (const auto& n : nodes) {
    if (n.node_id == node_id) {
      target = &n;
      break;
    }
  }
  if (!target) return false;
  // Never prune the root node (use delete_session to remove an entire session).
  if (target->op == LoomForkOp::Root || target->parent_id.empty()) return false;

  std::unordered_set<std::string> to_remove;
  to_remove.insert(target->node_id);
  if (target->op != LoomForkOp::RandomControl && !target->control_sibling_id.empty()) {
    to_remove.insert(target->control_sibling_id);
  }

  // Fixed-point traversal to collect all descendants and their attached control siblings.
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto& n : nodes) {
      if (to_remove.count(n.node_id) > 0) continue;
      if (!n.parent_id.empty() && to_remove.count(n.parent_id) > 0) {
        to_remove.insert(n.node_id);
        if (n.op != LoomForkOp::RandomControl && !n.control_sibling_id.empty()) {
          to_remove.insert(n.control_sibling_id);
        }
        changed = true;
      }
    }
  }

  nodes.erase(std::remove_if(nodes.begin(), nodes.end(),
                             [&](const LoomNode& n) { return to_remove.count(n.node_id) > 0; }),
              nodes.end());

  // Clear any dangling control_sibling_id pointers (e.g. if a control sibling was pruned alone).
  for (auto& n : nodes) {
    if (!n.control_sibling_id.empty() && to_remove.count(n.control_sibling_id) > 0) {
      n.control_sibling_id.clear();
    }
  }

  save_session_atomic_locked(sit->second);
  return true;
}

bool LoomService::delete_session(const std::string& session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) return false;
  sessions_.erase(sit);
  session_opts_.erase(session_id);
  std::error_code ec;
  std::filesystem::remove(session_path(session_id), ec);
  return true;
}

// ── 4. JSON Serialization Helpers ─────────────────────────────────────────────────────────────────

nlohmann::json LoomService::chip_to_json(const LoomChip& chip) {
  return json{
      {"label", chip.label},
      {"token_id", chip.token_id},
      {"atom_id", chip.atom_id},
      {"score", chip.score},
      {"detail_val", chip.detail_val},
      {"source", chip.source},
      {"peak_layer", chip.peak_layer},
      {"merged_variants", chip.merged_variants},
  };
}

nlohmann::json LoomService::column_to_json(const LoomTokenColumn& col) {
  json rivals = json::array();
  for (const auto& c : col.surface_rivals) rivals.push_back(chip_to_json(c));
  json vetoed = json::array();
  for (const auto& c : col.vetoed_items) vetoed.push_back(chip_to_json(c));
  json latent = json::array();
  for (const auto& c : col.latent_items) latent.push_back(chip_to_json(c));

  return json{
      {"pos", col.pos},
      {"token_id", col.token_id},
      {"token_text", col.token_text},
      {"entropy", col.entropy},
      {"prob", col.prob},
      {"perplexity", col.perplexity},
      {"bifurcation_score", col.bifurcation_score},
      {"is_bifurcation", col.is_bifurcation},
      {"surface_rivals", std::move(rivals)},
      {"vetoed_items", std::move(vetoed)},
      {"latent_items", std::move(latent)},
      {"verbal_share", col.verbal_share},
      {"sink_share", col.sink_share},
      {"known_atom_share", col.known_atom_share},
      {"unexplained_share", col.unexplained_share},
      {"out_of_brane_ratio", col.out_of_brane_ratio},
  };
}

nlohmann::json LoomService::node_to_json(const LoomNode& node, bool include_ribbon) {
  json j = {
      {"node_id", node.node_id},
      {"parent_id", node.parent_id},
      {"control_sibling_id", node.control_sibling_id},
      {"fork_pos", node.fork_pos},
      {"op", loom_fork_op_to_string(node.op)},
      {"intervention_label", node.intervention_label},
      {"target_chip_label", node.target_chip_label},
      {"target_atom_id", node.target_atom_id},
      {"forced_token_id", node.forced_token_id},
      {"layer_start", node.layer_start},
      {"layer_end", node.layer_end},
      {"strength", node.strength},
      {"prompt_prefix", node.prompt_prefix},
      {"user_turn", node.user_turn},
      {"injected_text", node.injected_text},
      {"text", node.text},
      {"reasoning", node.reasoning},
      {"generated_start_pos", node.generated_start_pos},
      {"bookmarked", node.bookmarked},
      {"mean_perplexity", node.mean_perplexity},
      {"kl_delta", node.kl_delta},
      {"control_kl_delta", node.control_kl_delta},
      {"causal_ratio", node.causal_ratio},
      {"causal_clears_control", node.causal_clears_control},
      {"lane2_calibration", node.lane2_calibration},
      {"lane3_calibration", node.lane3_calibration},
      {"has_rs_lens", node.has_rs_lens},
      {"brane_k_dim", node.brane_k_dim},
  };
  if (include_ribbon) {
    json rib = json::array();
    for (const auto& col : node.ribbon) rib.push_back(column_to_json(col));
    j["ribbon"] = std::move(rib);
  }
  return j;
}

nlohmann::json LoomService::session_to_json(const LoomSession& session, bool include_ribbons) {
  json nodes_arr = json::array();
  for (const auto& n : session.nodes) {
    nodes_arr.push_back(node_to_json(n, include_ribbons));
  }
  return json{
      {"version", 1},
      {"session_id", session.session_id},
      {"model_id", session.model_id},
      {"root_prompt", session.root_prompt},
      {"prompt_mode", session.prompt_mode},
      {"created_at", session.created_at},
      {"node_count", static_cast<int>(session.nodes.size())},
      {"nodes", std::move(nodes_arr)},
  };
}

nlohmann::json LoomService::session_summary_to_json(const LoomSession& session) {
  return session_summary_to_json(make_summary(session));
}

nlohmann::json LoomService::session_summary_to_json(const LoomSessionSummary& summary) {
  return json{
      {"session_id", summary.session_id},
      {"model_id", summary.model_id},
      {"root_prompt", summary.root_prompt},
      {"prompt_mode", summary.prompt_mode},
      {"created_at", summary.created_at},
      {"node_count", summary.node_count},
      {"has_rs_lens", summary.has_rs_lens},
      {"brane_k_dim", summary.brane_k_dim},
  };
}

nlohmann::json LoomService::analyze_result_to_json(const LoomAnalyzeResult& res) {
  return json{
      {"ok", res.ok},
      {"error", res.error},
      {"elapsed_ms", res.elapsed_ms},
      {"session", res.ok ? session_to_json(res.session, true) : json(nullptr)},
  };
}

nlohmann::json LoomService::fork_result_to_json(const LoomForkResult& res) {
  return json{
      {"ok", res.ok},
      {"error", res.error},
      {"session_id", res.session_id},
      {"elapsed_ms", res.elapsed_ms},
      {"node", res.ok ? node_to_json(res.node, true) : json(nullptr)},
      {"has_control_sibling", res.has_control_sibling},
      {"control_node", res.has_control_sibling ? node_to_json(res.control_node, true) : json(nullptr)},
      {"session", res.ok ? session_to_json(res.session, true) : json(nullptr)},
  };
}

nlohmann::json LoomService::rollout_result_to_json(const LoomRolloutResult& res) {
  json nodes_arr = json::array();
  if (res.ok) {
    for (const auto& n : res.nodes) {
      nodes_arr.push_back(node_to_json(n, true));
    }
  }
  return json{
      {"ok", res.ok},
      {"error", res.error},
      {"session_id", res.session_id},
      {"elapsed_ms", res.elapsed_ms},
      {"nodes", std::move(nodes_arr)},
      {"session", res.ok ? session_to_json(res.session, true) : json(nullptr)},
  };
}

nlohmann::json LoomService::to_autobrane_meta_json(const LoomToAutobraneResult& res) {
  json segs = json::array();
  for (const auto& s : res.segments) {
    segs.push_back({
        {"node_id", s.node_id},
        {"op", loom_fork_op_to_string(s.op)},
        {"label", s.label},
        {"user_turn", s.user_turn},
        {"start_pos", s.start_pos},
        {"end_pos", s.end_pos},
        {"fork_pos", s.fork_pos},
        {"mean_perplexity", s.mean_perplexity},
    });
  }
  json think_arr = json::array();
  for (uint8_t f : res.in_thinking) think_arr.push_back(f != 0);
  return json{
      {"ok", res.ok},
      {"error", res.error},
      {"session_id", res.session_id},
      {"node_id", res.node_id},
      {"model_id", res.model_id},
      {"chain_summary", res.chain_summary},
      {"num_tokens", res.num_tokens},
      {"num_taps", res.num_taps},
      {"hidden_dim", res.hidden_dim},
      {"layer_indices", res.layer_indices},
      {"layer_labels", res.layer_labels},
      {"token_ids", res.token_ids},
      {"token_texts", res.token_texts},
      {"in_thinking", std::move(think_arr)},
      {"segments", std::move(segs)},
      {"taps_bf16_bytes", res.taps_bf16.size() * sizeof(uint16_t)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

}  // namespace autobrane
