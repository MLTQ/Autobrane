#include "model/spec.h"

#include "core/device.h"
#include "kernels/draft/draft.h"
#include "model/kv_field.h"
#include "model/model_kernels.h"
#include "model/repeat_guard.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ingine::model {

namespace kd = kernels::draft;
namespace kh = kernels::head;

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

static_assert(sizeof(VerifyRecord::drafts) / sizeof(std::int32_t) == kd::GAMMA);

Widths verify_widths(const Runtime& rt) {
  const std::span<const int> w = rt.verify_widths();
  if (w.empty() || w.size() > kernels::TREE_MAX_WIDTHS)
    throw std::invalid_argument("SpecLoop: the runtime has no verify widths (spec off)");
  Widths r;
  r.n = int(w.size());
  for (int i = 0; i < r.n; ++i) {
    r.w[i] = w[i];
    // Empirically calibrated primary GPU MoE relative verify cost: ~8.0ms(M=2) -> ~14.5ms(M=8)
    r.cost[i] = 0.73f + 0.135f * float(w[i]);
  }
  if (r.w[r.n - 1] < kd::BLOCK) throw std::invalid_argument("SpecLoop: the widest verify call must hold a block");
  return r;
}

}  // namespace

SpecLoop::SpecLoop(Runtime& rt, Drafter& drafter)
    : rt_(rt), drafter_(drafter), width_(sizeof(std::int32_t)), live_temp_(sizeof(kh::LiveTempState)),
      record_(sizeof(VerifyRecord)), forced_window_(kd::BLOCK * sizeof(std::int32_t)) {
  if (drafter.stream() != rt.stream()) throw std::invalid_argument("SpecLoop: drafter and runtime streams differ");
  const Widths widths = verify_widths(rt);
  // the draft outputs live at fixed addresses: one draft names them (its scratch rows are reset)
  draft_ = drafter.draft(0, 0, 0.f);
  drafter.reset();
  width_.fill(0);
  const float threshold = rt.options().spec_threshold;
  const bool tree_mode = drafter.tree_mode();
  verify_ = rt.capture_switch(
      [&](cudaStream_t s, cudaGraphConditionalHandle h) {
        if (tree_mode) {
          tree_verify_select(draft_.conf, draft_.tokens, threshold, widths, rt_.tokens(), drafter_.tree_plan(),
                             static_cast<std::int32_t*>(width_.p), h, s);
        } else {
          verify_select(draft_.conf, draft_.tokens, threshold, widths, rt_.tokens(),
                        static_cast<std::int32_t*>(width_.p), h, s);
        }
      },
      [&](cudaStream_t s, int m) {
        rt_.record_save_verify(m, s);
        rt_.record_step(m, s, tree_mode ? drafter_.tree_plan() : nullptr);
      });
  // where a round's outcome lives on the device: after the acceptance the drafter commits the accepted
  // rows and drafts for the next anchor from these (one graph, no host round trip in between)
  {
    const Drafter::AcceptScratch& scratch = drafter.accept_scratch();
    kd::RoundInputs round;
    round.nwidths = widths.n;
    for (int i = 0; i < widths.n; ++i) {
      round.widths[i] = widths.w[i];
      round.taps[i] = ptr<const __nv_bfloat16>(rt.buffers(widths.w[i]).taps);
    }
    round.m = static_cast<const std::int32_t*>(width_.p);
    round.accepted = tree_mode ? &scratch.tree_result->accepted : &scratch.result->accepted;
    round.next_greedy = tree_mode ? &scratch.tree_result->next : &scratch.result->next;
    round.next_sampled = &static_cast<VerifyRecord*>(record_.device_ptr())->next;  // sample_from_probs
    drafter.bind_round(round);
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
  CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
}

SpecLoop::~SpecLoop() {
  if (done_) cudaEventDestroy(done_);
}

namespace {

kh::LiveTempState build_live_temp(const Sampling& s, bool in_thinking, float rep_boost) {
  const float phase_t = (in_thinking && s.thinking_temperature >= 0.f) ? s.thinking_temperature : s.temperature;
  const float safe_t = std::max(0.05f, phase_t);
  float t_lo = s.dyn_temp_answer_only
                   ? (in_thinking ? safe_t : s.dyn_temp_min)
                   : (in_thinking ? s.dyn_temp_min : std::max(0.10f, s.dyn_temp_min * 0.75f));
  t_lo = std::min(std::max(0.05f, t_lo), safe_t);
  return kh::LiveTempState{safe_t, t_lo, std::max(t_lo, safe_t), rep_boost};
}

kh::DynTempConfig build_dyn_cfg(const Sampling& s) {
  kh::DynTempConfig c;
  c.enabled = s.dyn_temp;
  c.h_lo = s.dyn_temp_h_lo;
  c.h_hi = s.dyn_temp_h_hi;
  c.v_damp = s.dyn_temp_v_damp;
  return c;
}

float proposal_temp_for(const Sampling& s) {
  const float t = (s.temperature > 0.f) ? s.temperature : s.thinking_temperature;
  return std::max(0.05f, t);
}

}  // namespace

void SpecLoop::prepare_accept(const Sampling& sampling) {
  const bool forced = !sampling.forced.empty();
  const bool live = uses_live_thermal(sampling);
  const bool greedy = (sampling.temperature <= 0.f && sampling.thinking_temperature <= 0.f) || forced;
  const float q_temp = proposal_temp_for(sampling);
  const AcceptKey key =
      greedy ? AcceptKey{true, forced, false, false, 0.f, 1.f, 0.f, 0.f, 0.f, 0}
             : AcceptKey{false, false, live, sampling.dyn_temp, q_temp, sampling.top_p,
                         sampling.dyn_temp ? sampling.dyn_temp_h_lo : 0.f,
                         sampling.dyn_temp ? sampling.dyn_temp_h_hi : 0.f,
                         sampling.dyn_temp ? sampling.dyn_temp_v_damp : 0.f, sampling.top_k};
  if (accept_ && key == accept_key_) return;
  const Widths widths = verify_widths(rt_);
  const int V = drafter_.vocab();
  const Drafter::AcceptScratch& scratch = drafter_.accept_scratch();
  kh::SamplingParams params{q_temp, sampling.top_k, sampling.top_p};
  if (live) {
    params.live_temp = static_cast<const kh::LiveTempState*>(live_temp_.p);
    params.dyn_temp = build_dyn_cfg(sampling);
  }
  const auto* width = static_cast<const std::int32_t*>(width_.p);
  auto* record = static_cast<VerifyRecord*>(record_.device_ptr());
  // forced replay: the drafts are compared with the forced tokens (the argmax still runs, for the timing)
  const auto* target = forced ? static_cast<const std::int32_t*>(forced_window_.device_ptr()) : scratch.target;
  const bool tree_mode = drafter_.tree_mode();
  accept_ = GraphExec();
  accept_ = rt_.capture_switch(
      [&](cudaStream_t s, cudaGraphConditionalHandle h) { width_select(width, widths, h, s); },
      [&](cudaStream_t s, int m) {
        // engine._accept over the m verify rows (anchor + m - 1 drafts)
        const float* logits = static_cast<const float*>(rt_.buffers(m).logits.data);
        const int n = m - 1;
        if (tree_mode) {
          if (greedy) {
            kh::argmax(logits, m, V, V, scratch.target, s);
            kd::tree_greedy_accept(target, rt_.tokens(), drafter_.tree_plan(), m, scratch.tree_result, s);
          } else {
            kh::sampling_probs(logits, m, V, V, params, scratch.probs, s);
            kd::tree_sampled_accept(scratch.probs, V, rt_.tokens(), drafter_.tree_plan(), m, scratch.uniforms,
                                    scratch.ws, scratch.resid, scratch.tree_result, s);
          }
          rt_.record_tree_rollback(m, scratch.tree_result, s, true);
          tree_verify_publish(width, scratch.tree_result, greedy ? &scratch.tree_result->next : nullptr, record, s);
        } else {
          if (greedy) {
            kh::argmax(logits, m, V, V, scratch.target, s);
            kd::greedy_accept(target, draft_.tokens, n, scratch.result, s);
          } else {
            kh::sampling_probs(logits, m, V, V, params, scratch.probs, s);
            kd::sampled_accept(scratch.probs, draft_.logits, V, draft_.tokens, n, q_temp, draft_.qstats,
                               scratch.uniforms, scratch.ws, scratch.resid, scratch.result, s);
          }
          rt_.record_rollback(m, &scratch.result->accepted, s);
          verify_publish(width, &scratch.result->accepted, greedy ? &scratch.result->next : nullptr, rt_.tokens(),
                         record, s);
        }
      });
  accept_key_ = key;
}

void SpecLoop::generate(std::int32_t token, int max_new_tokens, const Sampling& sampling, kh::SamplerRng& rng,
                        std::span<const std::int32_t> stop_ids,
                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                        std::vector<std::int32_t>& tokens_in_state, TapStreamer* tap_streamer, EscapeState* escape) {
  const cudaStream_t stream = rt_.stream();
  int P = int(tokens_in_state.size());  // position of the anchor (sampled, not yet processed)
  if (drafter_.length() != P) throw std::logic_error("SpecLoop: drafter context does not match the state");

  const bool forced = !sampling.forced.empty();
  const bool live = uses_live_thermal(sampling);
  const bool greedy = (sampling.temperature <= 0.f && sampling.thinking_temperature <= 0.f) || forced;
  const float q_temp = greedy ? 0.f : proposal_temp_for(sampling);
  const int V = drafter_.vocab();
  const Drafter::AcceptScratch& scratch = drafter_.accept_scratch();
  auto* record_dev = static_cast<VerifyRecord*>(record_.device_ptr());
  const auto* record = static_cast<const VerifyRecord*>(record_.data());
  prepare_accept(sampling);
  if (!greedy) drafter_.set_seed(splitmix64(rng.seed ^ splitmix64(rng.counter++)));

  PhaseTracker phase;
  phase.observe_span(tokens_in_state);
  std::vector<std::int32_t> rep_hist;
  if (live && sampling.thermal_kick) rep_hist.reserve(std::size_t(std::min(max_new_tokens, 2048)));
  kh::LiveTempState last_uploaded{-1.f, -1.f, -1.f, -1.f};
  auto sync_live_temp = [&]() {
    if (!live || greedy) return;
    const float rb = sampling.thermal_kick ? compute_rep_pressure(rep_hist, phase.in_thinking) : 0.f;
    const kh::LiveTempState cur = build_live_temp(sampling, phase.in_thinking, rb);
    if (cur.t_base != last_uploaded.t_base || cur.t_min != last_uploaded.t_min ||
        cur.t_max != last_uploaded.t_max || cur.rep_boost != last_uploaded.rep_boost) {
      CUDA_CHECK(cudaMemcpyAsync(live_temp_.p, &cur, sizeof(cur), cudaMemcpyHostToDevice, stream));
      last_uploaded = cur;
    }
  };

  int emitted = 0, rounds = 0, accepted = 0, think_tokens = 0;
  const bool track_think = sampling.max_think_tokens > 0 && !sampling.think_close_ids.empty();
  std::vector<std::int32_t> out{token};
  // the last verify call (none before the first round): its position, width and accepted drafts
  int round_P = -1, round_m = 0, round_acc = 0;
  // forced replay: per round, events around the verify + acceptance and around the next draft
  struct RoundEvents {
    cudaEvent_t e[3];
  };
  std::vector<RoundEvents> events;
  auto record_event = [&](int i) {
    CUDA_CHECK(cudaEventCreate(&events.back().e[i]));
    CUDA_CHECK(cudaEventRecord(events.back().e[i], stream));
  };
  // the first draft; later ones are enqueued by the previous round (they leave the target state alone, so
  // the last one is wasted when the generation ends) and run while the host emits
  drafter_.draft(token, P, q_temp);
  for (;;) {
    const std::int32_t anchor = out.back();

    // emit this round's tokens up to a stop token or the budget
    std::size_t k = 0;
    bool done = false;
    bool budget_hit = false;
    while (k < out.size()) {
      const std::int32_t tok = out[k++];
      ++emitted;
      const bool was_thinking = phase.in_thinking;
      if (live || track_think) phase.observe(tok);
      if (track_think && was_thinking && phase.in_thinking) {
        ++think_tokens;
        if (think_tokens >= sampling.max_think_tokens) {
          budget_hit = true;
          done = true;
          break;
        }
      }
      if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end() || emitted == max_new_tokens) {
        done = true;
        break;
      }
    }
    stats.generated_tokens = emitted;
    const bool go_on = on_tokens(std::span<const std::int32_t>(out.data(), k));
    drafter_.note_tokens(std::span<const std::int32_t>(out.data(), k));  // for the drafts after the next one
    if (live && sampling.thermal_kick) {
      rep_hist.insert(rep_hist.end(), out.data(), out.data() + k);
    }
    if (escape && sampling.repeat_guard && !forced) {
      escape->generated.insert(escape->generated.end(), out.data(), out.data() + k);
    }
    if (done || !go_on) {
      // The last emitted token stays unprocessed, as in plain decoding. If the generation ended inside the
      // round's accepted drafts (out[k - 1] with k - 1 < accepted), the state, the drafter and
      // tokens_in_state hold drafts past it: keep the verify call's first k rows (anchor + k - 1 drafts).
      const int keep = int(k) - 1;
      if (round_P >= 0 && keep < round_acc) {
        if (drafter_.tree_mode()) {
          const std::int32_t keep32 = keep;
          CUDA_CHECK(cudaMemcpyAsync(const_cast<std::int32_t*>(&scratch.tree_result->accepted), &keep32, sizeof(keep32),
                                     cudaMemcpyHostToDevice, stream));
          rt_.record_tree_rollback(round_m, scratch.tree_result, stream, false);
        } else {
          rt_.rollback(round_P, keep + 1, round_m);
        }
        drafter_.commit(ptr<const __nv_bfloat16>(rt_.buffers(round_m).taps), keep + 1, round_P);
        tokens_in_state.resize(tokens_in_state.size() - std::size_t(round_acc - keep));
      }
      if (budget_hit && go_on && escape && k > 0) {
        escape->think_budget_hit = true;
        escape->anchor = out[k - 1];
      }
      break;
    }
    if (escape && sampling.repeat_guard && !forced) {
      const CycleMatch cm = detect_trailing_cycle(escape->generated);
      if (should_hard_stop(cm)) {
        std::fprintf(stderr, "repeat_guard: hard-stopping degenerate loop (period=%d, repeats=%d)\n", cm.period,
                     cm.repeats);
        escape->hard_stopped = true;
        break;
      }
      if (should_engage_escape(cm)) {
        std::fprintf(stderr, "repeat_guard: cycle detected in spec decode (period=%d, repeats=%d); engaging DRY escape\n",
                     cm.period, cm.repeats);
        escape->triggered = true;
        escape->anchor = anchor;
        break;
      }
    }

    // verify the confident drafts in the width the device picks, accept, roll back the rejected rows; then
    // commit the accepted rows and draft for the next anchor, all from device values
    if (auto& st = rt_.state(); st.kv_field_state) {
      const int live_len = P - int(st.kv_field_state->ctrl_host().live_pos0);
      if (live_len + kd::BLOCK > st.kv_field_state->config().live_cap) {
        st.kv_field_state->absorb(st, P, st.kv_field_state->config().window_keep, stream);
      }
    }
    const std::int32_t inputs[1] = {anchor};
    rt_.set_inputs(inputs, P);
    if (forced) {  // the forced tokens after the anchor (forced[emitted - 1]); the accept graph reads them
      auto* w = static_cast<std::int32_t*>(forced_window_.data());
      for (int i = 0; i < kd::BLOCK; ++i)
        w[i] = std::size_t(emitted + i) < sampling.forced.size() ? sampling.forced[emitted + i] : 0;
      events.emplace_back();
      record_event(0);
    }
    if (!greedy) kh::uniform(kd::GAMMA, rng, scratch.uniforms, stream);
    sync_live_temp();
    verify_.launch(stream);
    accept_.launch(stream);
    if (!greedy) kh::sample_from_probs(scratch.resid, 1, V, V, rng, &record_dev->next, stream);
    CUDA_CHECK(cudaEventRecord(done_, stream));
    if (forced) record_event(1);
    drafter_.advance(P);
    if (forced) record_event(2);
    CUDA_CHECK(cudaEventSynchronize(done_));  // the round's only host synchronisation
    VerifyRecord r;
    std::memcpy(&r, record, sizeof r);
    const int acc = r.accepted;
    const int commit = acc + 1;
    if (tap_streamer) {
      const std::int32_t last_tok = acc == 0 ? anchor : r.drafts[acc - 1];
      const Buffers& rb = rt_.buffers(r.m);
      tap_streamer->emit_device(rb.taps.data, acc, nullptr, TapPhase::Decode, last_tok, P + acc,
                                static_cast<std::uint16_t>(acc), static_cast<std::uint16_t>(r.m), rb.extra_taps.data);
      if (tap_streamer->wants_logits() && rb.logits.data) {
        const float* row_lg =
            static_cast<const float*>(rb.logits.data) + std::size_t(acc) * std::size_t(V);
        tap_streamer->emit_logits_device(row_lg, V, nullptr, TapPhase::Decode, last_tok, P + acc,
                                         sampling.temperature, false);
      }
    }
    round_P = P;
    round_m = r.m;
    round_acc = acc;
    if (forced) {  // the run all 7 drafts would have reached
      int all = 0;
      while (all < kd::GAMMA && std::size_t(emitted + all) < sampling.forced.size() &&
             r.drafts[all] == sampling.forced[emitted + all])
        ++all;
      stats.spec_trace.push_back({r.m, acc, all, 0.f, 0.f});
    }

    drafter_.advanced(commit);
    tokens_in_state.push_back(anchor);
    tokens_in_state.insert(tokens_in_state.end(), r.drafts, r.drafts + acc);
    P += commit;
    ++rounds;
    accepted += acc;
    out.assign(r.drafts, r.drafts + acc);
    out.push_back(r.next);
  }
  if (forced) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < events.size(); ++i) {
      if (i < stats.spec_trace.size()) {
        CUDA_CHECK(cudaEventElapsedTime(&stats.spec_trace[i].verify_ms, events[i].e[0], events[i].e[1]));
        CUDA_CHECK(cudaEventElapsedTime(&stats.spec_trace[i].draft_ms, events[i].e[1], events[i].e[2]));
      }
      for (cudaEvent_t e : events[i].e) cudaEventDestroy(e);
    }
  }
  stats.spec_rounds = rounds;
  stats.spec_accepted = accepted;
}

}  // namespace ingine::model
