#pragma once

// Shared zero-output-token calibrated Decision API & Continuous Auto-Think Router (`POST /v1/decisions`,
// `GET/POST /v1/auto_think`).
//
// Turns any loaded Autobrane LLM/VLM/Toroid into a fast, calibrated decision model with zero extra
// weights and zero generated output tokens (`output_tokens == 0`):
//   - Question types: "yes_no" (aliases: "yesno", "noul", "boolean", "binary"),
//                     "choice" (alias: "multiple_choice"),
//                     "score"  (alias: "rubric")
//   - Exact surface-variant logsumexp symbol pooling + full-vocab `valid_mass`
//   - Optional inference-time contextual calibration ("debias": "pmi") with an in-memory
//     null-context logit cache keyed per (model, system, question prompt, symbols, enable_thinking)
//   - Temperature scaling, Shannon entropy, normalized confidence, and expected rubric value
//   - Continuous Decision-Mode Auto-Think Router (`--auto-think`, `reasoning_effort: "auto"`)

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace autobrane::decision_api {

inline constexpr const char* kDefaultSystemPrompt =
    "You are a precise decision engine. Evaluate each question based strictly on the provided "
    "context and reply with only the requested option symbol.";

inline constexpr const char* kNullContextPlaceholder = "N/A";

enum class QuestionKind {
  YesNo,
  Choice,
  Score,
};

struct ScoreLevel {
  std::string label;
  double value = 0.0;
};

struct ParsedQuestion {
  std::string id;
  QuestionKind kind = QuestionKind::YesNo;
  std::string prompt;
  std::string extra_context;  // optional per-question snippet (e.g. candidate item)
  std::vector<std::string> choices;
  std::vector<ScoreLevel> levels;
  std::vector<std::string> symbols;
  std::string suffix_text;  // formatted user suffix for this question
  std::string pmi_cache_key;
  std::vector<std::vector<std::int32_t>> option_token_ids;
};

struct ParsedDecisionRequest {
  std::string system_prompt;
  std::string input_text;
  nlohmann::json messages;  // non-empty array if caller passed `messages` instead of `input`
  bool has_messages = false;
  std::vector<ParsedQuestion> questions;
  double temperature = 1.0;
  std::string debias = "none";  // "none" | "pmi"
  bool enable_thinking = false;
  bool reuse_prefix = true;
  bool return_logits = false;
  bool pool_variants = true;
  std::string answer_prefix;  // optional forced assistant prefix (default "")
};

struct RawQuestionScore {
  std::vector<float> option_logits;
  float full_logsumexp = 0.0f;
};

struct PmiNullCache {
  std::mutex mu;
  std::unordered_map<std::string, std::vector<float>> entries;

  bool lookup(const std::string& key, std::vector<float>& out) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = entries.find(key);
    if (it == entries.end()) return false;
    out = it->second;
    return true;
  }

  void store(const std::string& key, const std::vector<float>& logits) {
    std::lock_guard<std::mutex> lk(mu);
    if (entries.size() > 8192) entries.clear();
    entries[key] = logits;
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu);
    entries.clear();
  }
};

inline std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

inline std::string to_upper_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  return s;
}

inline std::string default_letter_symbol(std::size_t idx) {
  return std::string(1, static_cast<char>('A' + idx));
}

inline std::string join_symbols_list(const std::vector<std::string>& syms) {
  std::string out;
  for (std::size_t i = 0; i < syms.size(); ++i) {
    if (i > 0) out += (i + 1 == syms.size() ? " or " : ", ");
    out += syms[i];
  }
  return out;
}

inline std::string build_question_suffix_text(const ParsedQuestion& q) {
  std::string out;
  if (!q.extra_context.empty()) {
    out += q.extra_context;
    if (out.back() != '\n') out += '\n';
    out += '\n';
  }
  out += "Question: ";
  out += q.prompt;
  out += '\n';

  if (q.kind == QuestionKind::YesNo) {
    out += "Answer with only ";
    out += q.symbols[0];
    out += " or ";
    out += q.symbols[1];
    out += ".";
  } else if (q.kind == QuestionKind::Choice) {
    out += "Options:\n";
    for (std::size_t i = 0; i < q.choices.size(); ++i) {
      out += q.symbols[i];
      out += ") ";
      out += q.choices[i];
      out += '\n';
    }
    out += "Answer with only the single option symbol (";
    out += join_symbols_list(q.symbols);
    out += ").";
  } else {
    out += "Scale:\n";
    for (std::size_t i = 0; i < q.levels.size(); ++i) {
      out += q.symbols[i];
      out += ") ";
      out += q.levels[i].label;
      out += '\n';
    }
    out += "Answer with only the single scale symbol (";
    out += join_symbols_list(q.symbols);
    out += ").";
  }
  return out;
}

// Resolves single-token option IDs (plus non-overlapping surface variants when `pool_variants` is
// true). `encode_fn(text)` must encode `text` with special-token parsing disabled and return IDs.
template <typename EncodeFn>
inline void resolve_question_symbols(ParsedQuestion& q, bool pool_variants, EncodeFn&& encode_fn) {
  const std::size_t K = q.symbols.size();
  q.option_token_ids.assign(K, {});
  std::unordered_set<std::int32_t> primary_used;

  // Pass 1: primary token for each symbol (must be unique and 1 token; if tokenizer splits a word
  // like "Yes" in a tiny byte-level vocab, accept first token only when unique across symbols).
  for (std::size_t k = 0; k < K; ++k) {
    const auto ids = encode_fn(q.symbols[k]);
    if (ids.empty()) {
      throw std::invalid_argument("question '" + q.id + "' symbol '" + q.symbols[k] +
                                  "' encoded to 0 tokens");
    }
    if (ids.size() != 1) {
      throw std::invalid_argument("question '" + q.id + "' symbol '" + q.symbols[k] +
                                  "' must encode to exactly 1 token (got " +
                                  std::to_string(ids.size()) + ")");
    }
    const std::int32_t tid = static_cast<std::int32_t>(ids[0]);
    if (!primary_used.insert(tid).second) {
      throw std::invalid_argument("question '" + q.id + "' has duplicate symbol token for '" +
                                  q.symbols[k] + "'");
    }
    q.option_token_ids[k].push_back(tid);
  }

  if (!pool_variants) return;

  // Pass 2: collect non-overlapping 1-token surface variants (leading space, case variants for yes/no).
  std::vector<std::vector<std::int32_t>> cand_lists(K);
  std::unordered_map<std::int32_t, int> ownership;
  for (std::size_t k = 0; k < K; ++k) {
    ownership[q.option_token_ids[k][0]] = static_cast<int>(k);
  }

  auto try_add_variant = [&](std::size_t k, const std::string& s) {
    const auto ids = encode_fn(s);
    if (ids.size() != 1) return;
    const std::int32_t tid = static_cast<std::int32_t>(ids[0]);
    if (tid == q.option_token_ids[k][0]) return;
    auto it = ownership.find(tid);
    if (it == ownership.end()) {
      ownership[tid] = static_cast<int>(k);
      cand_lists[k].push_back(tid);
    } else if (it->second != static_cast<int>(k)) {
      it->second = -1;  // ambiguous across options -> exclude from all
    }
  };

  for (std::size_t k = 0; k < K; ++k) {
    const std::string& sym = q.symbols[k];
    try_add_variant(k, " " + sym);
    if (q.kind == QuestionKind::YesNo) {
      const std::string lo = to_lower_ascii(sym);
      const std::string hi = to_upper_ascii(sym);
      if (lo != sym) {
        try_add_variant(k, lo);
        try_add_variant(k, " " + lo);
      }
      if (hi != sym && hi != lo) {
        try_add_variant(k, hi);
        try_add_variant(k, " " + hi);
      }
    }
  }

  for (std::size_t k = 0; k < K; ++k) {
    for (std::int32_t tid : cand_lists[k]) {
      if (ownership[tid] == static_cast<int>(k)) {
        q.option_token_ids[k].push_back(tid);
      }
    }
  }
}

template <typename EncodeFn>
inline ParsedDecisionRequest parse_request(const nlohmann::json& body, EncodeFn&& encode_fn) {
  if (!body.is_object()) {
    throw std::invalid_argument("request body must be a JSON object");
  }

  ParsedDecisionRequest req;
  req.system_prompt = body.contains("system") && body["system"].is_string()
                          ? body["system"].get<std::string>()
                          : std::string(kDefaultSystemPrompt);

  if (body.contains("messages") && body["messages"].is_array() && !body["messages"].empty()) {
    req.has_messages = true;
    req.messages = body["messages"];
  } else if (body.contains("input") && body["input"].is_string()) {
    req.input_text = body["input"].get<std::string>();
  } else if (body.contains("context") && body["context"].is_string()) {
    req.input_text = body["context"].get<std::string>();
  } else if (body.contains("prefix") && body["prefix"].is_string()) {
    req.input_text = body["prefix"].get<std::string>();
  } else {
    throw std::invalid_argument(
        "request requires string 'input' / 'context' / 'prefix' (or non-empty 'messages' array)");
  }

  if (body.contains("temperature")) {
    if (!body["temperature"].is_number()) {
      throw std::invalid_argument("'temperature' must be a positive number");
    }
    req.temperature = body["temperature"].get<double>();
    if (!(req.temperature > 0.0) || !std::isfinite(req.temperature)) {
      throw std::invalid_argument("'temperature' must be > 0");
    }
  }
  if (body.contains("debias") && body["debias"].is_string()) {
    req.debias = to_lower_ascii(body["debias"].get<std::string>());
    if (req.debias != "none" && req.debias != "pmi") {
      throw std::invalid_argument("'debias' must be 'none' or 'pmi'");
    }
  }
  if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
    req.enable_thinking = body["enable_thinking"].get<bool>();
  }
  if (body.contains("reuse_prefix") && body["reuse_prefix"].is_boolean()) {
    req.reuse_prefix = body["reuse_prefix"].get<bool>();
  }
  if (body.contains("return_logits") && body["return_logits"].is_boolean()) {
    req.return_logits = body["return_logits"].get<bool>();
  }
  if (body.contains("pool_variants") && body["pool_variants"].is_boolean()) {
    req.pool_variants = body["pool_variants"].get<bool>();
  }
  if (body.contains("answer_prefix") && body["answer_prefix"].is_string()) {
    req.answer_prefix = body["answer_prefix"].get<std::string>();
  }

  if (!body.contains("questions") || !body["questions"].is_array() || body["questions"].empty()) {
    throw std::invalid_argument("'questions' must be a non-empty array");
  }
  if (body["questions"].size() > 1000) {
    throw std::invalid_argument("'questions' supports at most 1000 questions per request");
  }

  std::unordered_set<std::string> seen_ids;
  for (std::size_t qi = 0; qi < body["questions"].size(); ++qi) {
    const auto& jq = body["questions"][qi];
    if (!jq.is_object()) {
      throw std::invalid_argument("each element of 'questions' must be an object");
    }
    ParsedQuestion q;
    q.id = (jq.contains("id") && jq["id"].is_string() && !jq["id"].get<std::string>().empty())
               ? jq["id"].get<std::string>()
               : ("q" + std::to_string(qi));
    if (!seen_ids.insert(q.id).second) {
      throw std::invalid_argument("duplicate question id '" + q.id + "'");
    }

    if (jq.contains("prompt") && jq["prompt"].is_string()) {
      q.prompt = jq["prompt"].get<std::string>();
    } else if (jq.contains("question") && jq["question"].is_string()) {
      q.prompt = jq["question"].get<std::string>();
    }
    if (q.prompt.empty()) {
      throw std::invalid_argument("question '" + q.id + "' requires non-empty 'prompt'");
    }
    if (jq.contains("context") && jq["context"].is_string()) {
      q.extra_context = jq["context"].get<std::string>();
    }

    const std::string t =
        to_lower_ascii((jq.contains("type") && jq["type"].is_string())
                           ? jq["type"].get<std::string>()
                           : std::string("yes_no"));

    if (t == "yes_no" || t == "yesno" || t == "noul" || t == "boolean" || t == "binary") {
      q.kind = QuestionKind::YesNo;
      q.symbols = {"Yes", "No"};
    } else if (t == "choice" || t == "multiple_choice") {
      q.kind = QuestionKind::Choice;
      if (!jq.contains("choices") || !jq["choices"].is_array() || jq["choices"].size() < 2 ||
          jq["choices"].size() > 26) {
        throw std::invalid_argument("choice question '" + q.id +
                                    "' requires 'choices' array of 2..26 items");
      }
      for (const auto& c : jq["choices"]) {
        if (!c.is_string() || c.get<std::string>().empty()) {
          throw std::invalid_argument("choice question '" + q.id +
                                      "' choices must be non-empty strings");
        }
        q.choices.push_back(c.get<std::string>());
      }
      q.symbols.reserve(q.choices.size());
      for (std::size_t i = 0; i < q.choices.size(); ++i) {
        q.symbols.push_back(default_letter_symbol(i));
      }
    } else if (t == "score" || t == "rubric") {
      q.kind = QuestionKind::Score;
      const char* lv_key = jq.contains("levels") ? "levels" : "scale";
      if (!jq.contains(lv_key) || !jq[lv_key].is_array() || jq[lv_key].size() < 2 ||
          jq[lv_key].size() > 26) {
        throw std::invalid_argument("score question '" + q.id +
                                    "' requires 'levels' array of 2..26 items");
      }
      const std::size_t L = jq[lv_key].size();
      for (std::size_t i = 0; i < L; ++i) {
        const auto& lv = jq[lv_key][i];
        ScoreLevel sl;
        if (lv.is_object()) {
          sl.label = lv.value("label", std::to_string(i));
          sl.value = lv.contains("value") && lv["value"].is_number() ? lv["value"].get<double>()
                                                                     : static_cast<double>(i);
        } else if (lv.is_string()) {
          sl.label = lv.get<std::string>();
          sl.value = static_cast<double>(i);
        } else if (lv.is_number()) {
          sl.value = lv.get<double>();
          if (lv.is_number_integer()) {
            sl.label = std::to_string(lv.get<std::int64_t>());
          } else {
            sl.label = lv.dump();
          }
        } else {
          throw std::invalid_argument("score question '" + q.id +
                                      "' level entries must be object, string, or number");
        }
        q.levels.push_back(std::move(sl));
      }
      q.symbols.reserve(L);
      for (std::size_t i = 0; i < L; ++i) {
        q.symbols.push_back(default_letter_symbol(i));
      }
    } else {
      throw std::invalid_argument("question '" + q.id + "' has unsupported type '" + t +
                                  "' (expected yes_no/noul, choice, or score)");
    }

    if (jq.contains("symbols")) {
      if (!jq["symbols"].is_array() || jq["symbols"].size() != q.symbols.size()) {
        throw std::invalid_argument("question '" + q.id +
                                    "' 'symbols' must match option count (" +
                                    std::to_string(q.symbols.size()) + ")");
      }
      q.symbols.clear();
      for (const auto& s : jq["symbols"]) {
        if (!s.is_string() || s.get<std::string>().empty()) {
          throw std::invalid_argument("question '" + q.id + "' symbols must be non-empty strings");
        }
        q.symbols.push_back(s.get<std::string>());
      }
    }

    resolve_question_symbols(q, req.pool_variants, encode_fn);
    q.suffix_text = build_question_suffix_text(q);

    std::string ck;
    ck.reserve(req.system_prompt.size() + q.suffix_text.size() + 64);
    ck += req.enable_thinking ? "1|" : "0|";
    ck += req.pool_variants ? "1|" : "0|";
    ck += req.answer_prefix;
    ck += "|";
    ck += req.system_prompt;
    ck += "|";
    for (const auto& s : q.symbols) {
      ck += s;
      ck += ',';
    }
    ck += "|";
    ck += q.suffix_text;
    q.pmi_cache_key = std::move(ck);

    req.questions.push_back(std::move(q));
  }

  return req;
}

inline double logsumexp_vec(const std::vector<double>& vals) {
  if (vals.empty()) return -std::numeric_limits<double>::infinity();
  double mx = vals[0];
  for (std::size_t i = 1; i < vals.size(); ++i) mx = std::max(mx, vals[i]);
  double sum = 0.0;
  for (double v : vals) sum += std::exp(v - mx);
  return mx + std::log(std::max(sum, 1e-300));
}

inline RawQuestionScore summarize_vocab_logits(
    const float* vocab_logits,
    int vocab_size,
    const std::vector<std::vector<std::int32_t>>& option_token_ids) {
  RawQuestionScore out;
  if (vocab_size <= 0 || !vocab_logits) return out;
  float mx = vocab_logits[0];
  for (int v = 1; v < vocab_size; ++v) {
    if (vocab_logits[v] > mx) mx = vocab_logits[v];
  }
  double sum = 0.0;
  for (int v = 0; v < vocab_size; ++v) {
    sum += std::exp(static_cast<double>(vocab_logits[v] - mx));
  }
  out.full_logsumexp =
      static_cast<float>(static_cast<double>(mx) + std::log(std::max(sum, 1e-300)));
  out.option_logits.resize(option_token_ids.size(), -1e30f);
  for (std::size_t k = 0; k < option_token_ids.size(); ++k) {
    std::vector<double> vs;
    vs.reserve(option_token_ids[k].size());
    for (std::int32_t tid : option_token_ids[k]) {
      if (tid >= 0 && tid < vocab_size) {
        vs.push_back(static_cast<double>(vocab_logits[tid]));
      }
    }
    if (!vs.empty()) {
      out.option_logits[k] = static_cast<float>(logsumexp_vec(vs));
    }
  }
  return out;
}

inline nlohmann::json build_question_result_json(
    const ParsedQuestion& q,
    const RawQuestionScore& raw,
    const std::vector<float>* null_logits,
    double temperature,
    bool return_logits) {
  const std::size_t K = q.symbols.size();
  std::vector<double> eff(K, 0.0);
  double valid_mass = 0.0;
  for (std::size_t k = 0; k < K; ++k) {
    const double r = (k < raw.option_logits.size()) ? static_cast<double>(raw.option_logits[k]) : -30.0;
    const double n =
        (null_logits && k < null_logits->size()) ? static_cast<double>((*null_logits)[k]) : 0.0;
    eff[k] = (r - n) / temperature;
    valid_mass += std::exp(std::clamp(r - static_cast<double>(raw.full_logsumexp), -80.0, 0.0));
  }
  valid_mass = std::clamp(valid_mass, 0.0, 1.0);

  const double lse = logsumexp_vec(eff);
  std::vector<double> probs(K, 0.0);
  std::size_t best = 0;
  for (std::size_t k = 0; k < K; ++k) {
    probs[k] = std::exp(eff[k] - lse);
    if (probs[k] > probs[best]) best = k;
  }

  double entropy = 0.0;
  for (double p : probs) {
    if (p > 1e-30) entropy -= p * std::log(p);
  }
  const double max_h = (K > 1) ? std::log(static_cast<double>(K)) : 1.0;
  const double confidence = (K > 1) ? std::clamp(1.0 - entropy / max_h, 0.0, 1.0) : 1.0;

  nlohmann::json item;
  item["id"] = q.id;
  item["entropy_nats"] = entropy;
  item["confidence"] = confidence;
  item["valid_mass"] = valid_mass;

  if (q.kind == QuestionKind::YesNo) {
    item["type"] = "yes_no";
    const bool yes = (probs[0] >= probs[1]);
    item["answer"] = yes;
    item["label"] = yes ? q.symbols[0] : q.symbols[1];
    item["probability"] = probs[0];  // P(Yes)
    item["chosen_probability"] = yes ? probs[0] : probs[1];
    item["probabilities"] = nlohmann::json{
        {q.symbols[0], probs[0]},
        {q.symbols[1], probs[1]},
    };
  } else if (q.kind == QuestionKind::Choice) {
    item["type"] = "choice";
    item["answer"] = q.choices[best];
    item["choice_index"] = best;
    item["symbol"] = q.symbols[best];
    item["probability"] = probs[best];
    nlohmann::json parr = nlohmann::json::array();
    for (std::size_t k = 0; k < K; ++k) {
      parr.push_back(nlohmann::json{
          {"choice", q.choices[k]},
          {"symbol", q.symbols[k]},
          {"probability", probs[k]},
      });
    }
    item["probabilities"] = std::move(parr);
  } else {
    item["type"] = "score";
    double expected = 0.0;
    for (std::size_t k = 0; k < K; ++k) expected += probs[k] * q.levels[k].value;
    item["expected_value"] = expected;
    item["answer"] = q.levels[best].label;
    item["choice_index"] = best;
    item["symbol"] = q.symbols[best];
    item["probability"] = probs[best];
    nlohmann::json parr = nlohmann::json::array();
    for (std::size_t k = 0; k < K; ++k) {
      parr.push_back(nlohmann::json{
          {"label", q.levels[k].label},
          {"symbol", q.symbols[k]},
          {"value", q.levels[k].value},
          {"probability", probs[k]},
      });
    }
    item["probabilities"] = std::move(parr);
  }

  if (return_logits) {
    item["raw_logits"] = raw.option_logits;
    item["full_logsumexp"] = raw.full_logsumexp;
    if (null_logits) {
      item["null_logits"] = *null_logits;
      std::vector<double> deb(K, 0.0);
      for (std::size_t k = 0; k < K; ++k) {
        deb[k] = static_cast<double>(raw.option_logits[k]) -
                 (k < null_logits->size() ? static_cast<double>((*null_logits)[k]) : 0.0);
      }
      item["debiased_logits"] = std::move(deb);
    }
  }

  return item;
}

// ── Continuous Decision-Mode Auto-Think Router (`--auto-think` / `reasoning_effort: "auto"`) ───

struct AutoThinkConfig {
  bool enabled = false;               // server-wide default (--auto-think)
  double off_threshold = 0.15;        // expected effort < off_threshold => thinking OFF (budget = 0)
  double unlimited_threshold = 0.85;  // expected effort >= unlimited_threshold => unlimited (-1)
  int min_budget = 128;               // continuous token budget at effort == off_threshold
  int max_budget = 4096;              // continuous token budget just below unlimited_threshold
  double temperature = 1.0;           // temperature applied to rubric logits
  std::string debias = "none";        // "none" | "pmi"
};

struct AutoThinkDecision {
  bool active = false;
  bool enable_thinking = true;
  int think_budget = -1;              // 0 = thinking off, >0 = continuous token cap, -1 = unlimited
  double effort = 0.0;                // continuous expected effort in [0, 1]
  double confidence = 0.0;
  double valid_mass = 0.0;
  double decision_ms = 0.0;
  std::string tier = "none";          // "none" | "low" | "medium" | "high" | "max"
  std::array<double, 5> probs = {};   // [A(none), B(brief), C(moderate), D(deep), E(maximum)]
};

inline bool is_auto_effort_value(const nlohmann::json& v) {
  return v.is_string() && to_lower_ascii(v.get<std::string>()) == "auto";
}

inline bool is_none_effort_value(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = to_lower_ascii(v.get<std::string>());
  return s == "none" || s == "off";
}

inline bool resolve_auto_think_request(const nlohmann::json& body,
                                       const AutoThinkConfig& server_cfg,
                                       AutoThinkConfig& out_cfg) {
  out_cfg = server_cfg;
  if (!body.is_object()) return out_cfg.enabled;

  if (body.contains("auto_think_off") && body["auto_think_off"].is_number()) {
    out_cfg.off_threshold = std::clamp(body["auto_think_off"].get<double>(), 0.0, 0.95);
  }
  if (body.contains("auto_think_unlimited") && body["auto_think_unlimited"].is_number()) {
    out_cfg.unlimited_threshold =
        std::clamp(body["auto_think_unlimited"].get<double>(), 0.05, 1.01);
  }
  if (out_cfg.unlimited_threshold <= out_cfg.off_threshold + 0.02) {
    out_cfg.unlimited_threshold = std::min(1.01, out_cfg.off_threshold + 0.05);
  }
  if (body.contains("auto_think_min") && body["auto_think_min"].is_number_integer()) {
    out_cfg.min_budget = std::clamp(body["auto_think_min"].get<int>(), 16, 32768);
  }
  if (body.contains("auto_think_max") && body["auto_think_max"].is_number_integer()) {
    out_cfg.max_budget = std::clamp(body["auto_think_max"].get<int>(), out_cfg.min_budget, 65536);
  }
  if (body.contains("auto_think_temperature") && body["auto_think_temperature"].is_number()) {
    const double t = body["auto_think_temperature"].get<double>();
    if (t > 0.0 && std::isfinite(t)) out_cfg.temperature = t;
  }
  if (body.contains("auto_think_debias") && body["auto_think_debias"].is_string()) {
    const std::string d = to_lower_ascii(body["auto_think_debias"].get<std::string>());
    if (d == "none" || d == "pmi") out_cfg.debias = d;
  }

  if (body.contains("auto_think") && body["auto_think"].is_boolean()) {
    out_cfg.enabled = body["auto_think"].get<bool>();
    return out_cfg.enabled;
  }

  const nlohmann::json* ctk =
      (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
          ? &body["chat_template_kwargs"]
          : nullptr;
  const nlohmann::json* r_obj = (body.contains("reasoning") && body["reasoning"].is_object())
                                    ? &body["reasoning"]
                                    : nullptr;

  bool req_auto = false;
  bool req_explicit_off = false;
  auto check_effort = [&](const nlohmann::json& v) {
    if (is_auto_effort_value(v)) req_auto = true;
    if (is_none_effort_value(v)) req_explicit_off = true;
  };
  if (body.contains("reasoning_effort")) check_effort(body["reasoning_effort"]);
  if (r_obj && r_obj->contains("effort")) check_effort((*r_obj)["effort"]);
  if (ctk && ctk->contains("reasoning_effort")) check_effort((*ctk)["reasoning_effort"]);

  if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean() &&
      !body["enable_thinking"].get<bool>()) {
    req_explicit_off = true;
  }
  if (ctk && ctk->contains("enable_thinking") && ctk->at("enable_thinking").is_boolean() &&
      !ctk->at("enable_thinking").get<bool>()) {
    req_explicit_off = true;
  }
  if (body.contains("thinking") && body["thinking"].is_boolean() && !body["thinking"].get<bool>()) {
    req_explicit_off = true;
  }
  if (body.contains("thinking") && body["thinking"].is_object() &&
      body["thinking"].contains("type") && body["thinking"]["type"].is_string() &&
      to_lower_ascii(body["thinking"]["type"].get<std::string>()) == "disabled") {
    req_explicit_off = true;
  }
  if (body.contains("thinking_mode") && body["thinking_mode"].is_string() &&
      to_lower_ascii(body["thinking_mode"].get<std::string>()) == "chat") {
    req_explicit_off = true;
  }
  if (r_obj && r_obj->contains("enabled") && (*r_obj)["enabled"].is_boolean() &&
      !(*r_obj)["enabled"].get<bool>()) {
    req_explicit_off = true;
  }

  if (req_auto) {
    out_cfg.enabled = true;
    return true;
  }
  if (req_explicit_off) {
    out_cfg.enabled = false;
    return false;
  }
  return out_cfg.enabled;
}

template <typename EncodeFn>
inline ParsedQuestion build_auto_think_question(EncodeFn&& encode_fn, bool pool_variants = true) {
  ParsedQuestion q;
  q.id = "auto_think";
  q.kind = QuestionKind::Score;
  q.prompt = "How much internal reasoning is needed to answer the user's latest message?";
  q.levels = {
      {"none (greeting, casual chat, acknowledgment, trivial reply)", 0.00},
      {"brief (quick fact, short explanation, simple one-step edit)", 0.25},
      {"moderate (multi-step task, standard coding, light planning)", 0.50},
      {"deep (complex debugging, architecture, math, subtle tradeoffs)", 0.75},
      {"maximum (very hard multi-angle problem needing thorough reasoning)", 1.00},
  };
  q.symbols = {"A", "B", "C", "D", "E"};
  resolve_question_symbols(q, pool_variants, encode_fn);
  q.suffix_text = build_question_suffix_text(q);
  q.pmi_cache_key = std::string("auto_think|v1|") + (pool_variants ? "1|" : "0|") + q.suffix_text;
  return q;
}

inline AutoThinkDecision evaluate_auto_think(const ParsedQuestion& q,
                                             const RawQuestionScore& raw,
                                             const std::vector<float>* null_logits,
                                             const AutoThinkConfig& cfg,
                                             double decision_ms) {
  AutoThinkDecision d;
  d.active = true;
  d.decision_ms = decision_ms;
  const std::size_t K = std::min<std::size_t>(5, q.levels.size());
  const double temp =
      (cfg.temperature > 0.0 && std::isfinite(cfg.temperature)) ? cfg.temperature : 1.0;

  std::vector<double> eff(K, 0.0);
  double valid_mass = 0.0;
  for (std::size_t k = 0; k < K; ++k) {
    const double r =
        (k < raw.option_logits.size()) ? static_cast<double>(raw.option_logits[k]) : -30.0;
    const double n =
        (null_logits && k < null_logits->size()) ? static_cast<double>((*null_logits)[k]) : 0.0;
    eff[k] = (r - n) / temp;
    valid_mass += std::exp(std::clamp(r - static_cast<double>(raw.full_logsumexp), -80.0, 0.0));
  }
  d.valid_mass = std::clamp(valid_mass, 0.0, 1.0);

  const double lse = logsumexp_vec(eff);
  double entropy = 0.0;
  double expected = 0.0;
  for (std::size_t k = 0; k < K; ++k) {
    const double p = std::exp(eff[k] - lse);
    d.probs[k] = p;
    expected += p * q.levels[k].value;
    if (p > 1e-30) entropy -= p * std::log(p);
  }
  d.effort = std::clamp(expected, 0.0, 1.0);
  d.confidence =
      (K > 1) ? std::clamp(1.0 - entropy / std::log(static_cast<double>(K)), 0.0, 1.0) : 1.0;

  if (d.effort < cfg.off_threshold) {
    d.enable_thinking = false;
    d.think_budget = 0;
    d.tier = "none";
  } else if (d.effort >= cfg.unlimited_threshold) {
    d.enable_thinking = true;
    d.think_budget = -1;
    d.tier = "max";
  } else {
    d.enable_thinking = true;
    const double span = std::max(1e-6, cfg.unlimited_threshold - cfg.off_threshold);
    const double u = std::clamp((d.effort - cfg.off_threshold) / span, 0.0, 1.0);
    const double lo = static_cast<double>(std::max(16, cfg.min_budget));
    const double hi = static_cast<double>(std::max(cfg.min_budget, cfg.max_budget));
    const double budget_f = lo * std::pow(hi / lo, u);
    d.think_budget = std::max(16, static_cast<int>(std::llround(budget_f)));
    if (d.effort < 0.35) d.tier = "low";
    else if (d.effort < 0.65) d.tier = "medium";
    else d.tier = "high";
  }
  return d;
}

inline nlohmann::json auto_think_config_to_json(const AutoThinkConfig& cfg) {
  return nlohmann::json{
      {"enabled", cfg.enabled},
      {"off_threshold", cfg.off_threshold},
      {"unlimited_threshold", cfg.unlimited_threshold},
      {"min_budget", cfg.min_budget},
      {"max_budget", cfg.max_budget},
      {"temperature", cfg.temperature},
      {"debias", cfg.debias},
  };
}

inline void apply_auto_think_config_patch(AutoThinkConfig& cfg, const nlohmann::json& body) {
  if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
  if (body.contains("enabled")) {
    if (!body["enabled"].is_boolean()) throw std::invalid_argument("'enabled' must be a boolean");
    cfg.enabled = body["enabled"].get<bool>();
  }
  if (body.contains("off_threshold") && body["off_threshold"].is_number()) {
    cfg.off_threshold = std::clamp(body["off_threshold"].get<double>(), 0.0, 0.95);
  }
  if (body.contains("unlimited_threshold") && body["unlimited_threshold"].is_number()) {
    cfg.unlimited_threshold = std::clamp(body["unlimited_threshold"].get<double>(), 0.05, 1.01);
  }
  if (cfg.unlimited_threshold <= cfg.off_threshold + 0.02) {
    cfg.unlimited_threshold = std::min(1.01, cfg.off_threshold + 0.05);
  }
  if (body.contains("min_budget") && body["min_budget"].is_number_integer()) {
    cfg.min_budget = std::clamp(body["min_budget"].get<int>(), 16, 32768);
  }
  if (body.contains("max_budget") && body["max_budget"].is_number_integer()) {
    cfg.max_budget = std::clamp(body["max_budget"].get<int>(), cfg.min_budget, 65536);
  }
  if (cfg.max_budget < cfg.min_budget) cfg.max_budget = cfg.min_budget;
  if (body.contains("temperature") && body["temperature"].is_number()) {
    const double t = body["temperature"].get<double>();
    if (!(t > 0.0) || !std::isfinite(t)) throw std::invalid_argument("'temperature' must be > 0");
    cfg.temperature = t;
  }
  if (body.contains("debias") && body["debias"].is_string()) {
    const std::string d = to_lower_ascii(body["debias"].get<std::string>());
    if (d != "none" && d != "pmi") throw std::invalid_argument("'debias' must be 'none' or 'pmi'");
    cfg.debias = d;
  }
}

inline nlohmann::json auto_think_to_json(const AutoThinkDecision& d) {
  return nlohmann::json{
      {"enabled", d.enable_thinking},
      {"tier", d.tier},
      {"effort", d.effort},
      {"think_budget", d.think_budget},
      {"confidence", d.confidence},
      {"valid_mass", d.valid_mass},
      {"decision_ms", d.decision_ms},
      {"probs",
       {{"A_none", d.probs[0]},
        {"B_brief", d.probs[1]},
        {"C_moderate", d.probs[2]},
        {"D_deep", d.probs[3]},
        {"E_maximum", d.probs[4]}}},
  };
}

}  // namespace autobrane::decision_api
