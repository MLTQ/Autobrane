#include "serve/xenobrane_service.h"
#include "core/tap_stream.h"
#include "core/npz_io.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <functional>
#include <sstream>
#include <unordered_map>

namespace autobrane {

namespace {

std::string sanitize_slug(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_') out.push_back(static_cast<char>(std::tolower(c)));
    else if (c == ' ') out.push_back('_');
  }
  return out.empty() ? "xenobrane" : out;
}

std::string theme_for_model(const std::string& id) {
  if (id == "qwen4") return "#A855F7";
  if (id == "nemochonk") return "#CF3C4E";
  if (id == "deepseek") return "#38BDF8";
  if (id == "muse") return "#0866FF";
  if (id == "inkling") return "#F472B6";
  if (id == "choir") return "#A78BFA";
  if (id == "cascade") return "#76B900";
  if (id == "daughter") return "#2DD4BF";
  return "#F59E0B";
}

// Resolves real transformer block indices when cached-NPZ builds stored ordinal tap indices
// [0, 1, ..., T-1] alongside explicit layer labels such as "L9", "B4", "L39 (Final)", or "Final".
std::vector<int> resolve_real_tap_blocks(const std::vector<int32_t>& stored_blocks,
                                         const std::vector<std::string>& labels,
                                         const std::vector<int>& backend_defaults,
                                         int num_layers) {
  std::vector<int> out(stored_blocks.begin(), stored_blocks.end());
  if (out.empty()) return backend_defaults;

  bool looks_ordinal = (out.size() >= 2);
  for (std::size_t i = 0; i < out.size() && looks_ordinal; ++i) {
    if (out[i] != static_cast<int>(i)) looks_ordinal = false;
  }
  if (!looks_ordinal) return out;

  if (labels.size() == out.size()) {
    std::vector<int> parsed;
    parsed.reserve(out.size());
    bool all_ok = true;
    bool differs = false;
    for (std::size_t i = 0; i < labels.size(); ++i) {
      const std::string& lbl = labels[i];
      int val = -1;
      if (lbl.size() >= 2 && (lbl[0] == 'L' || lbl[0] == 'l' || lbl[0] == 'B' || lbl[0] == 'b') &&
          std::isdigit(static_cast<unsigned char>(lbl[1]))) {
        std::size_t pos = 1;
        int acc = 0;
        while (pos < lbl.size() && std::isdigit(static_cast<unsigned char>(lbl[pos]))) {
          acc = acc * 10 + (lbl[pos] - '0');
          ++pos;
        }
        val = acc;
      } else {
        std::string low = lbl;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("final") != std::string::npos && num_layers > 0) {
          val = num_layers - 1;
        }
      }
      if (val < 0) {
        all_ok = false;
        break;
      }
      if (val != out[i]) differs = true;
      parsed.push_back(val);
    }
    if (all_ok && differs) return parsed;
  }

  if (backend_defaults.size() == out.size()) return backend_defaults;
  return out;
}

std::string truncate_utf8_bytes(const std::string& s, std::size_t max_bytes) {
  if (s.size() <= max_bytes) return s;
  std::size_t cut = max_bytes;
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
    --cut;
  }
  return s.substr(0, cut);
}

int estimate_prompt_token_boundary(const std::vector<std::string>& token_texts,
                                   const std::string& prompt) {
  if (token_texts.empty() || prompt.empty()) return 0;
  std::size_t acc = 0;
  for (std::size_t i = 0; i < token_texts.size(); ++i) {
    acc += token_texts[i].size();
    if (acc >= prompt.size()) {
      return static_cast<int>(std::min<std::size_t>(i + 1, token_texts.size()));
    }
  }
  return static_cast<int>(token_texts.size());
}

}  // namespace

XenobraneService::XenobraneService(VRAMCoordinator& coord, std::filesystem::path xenobrane_dir,
                                   std::filesystem::path probe_dir)
    : coord_(coord), xeno_dir_(std::move(xenobrane_dir)), probe_dir_(std::move(probe_dir)) {
  std::error_code ec;
  std::filesystem::create_directories(xeno_dir_, ec);
}

XenobraneService::~XenobraneService() {
  std::vector<std::thread> to_join;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [_, j] : jobs_) {
      j->cancel.store(true);
      if (j->worker.joinable()) to_join.push_back(std::move(j->worker));
    }
    for (auto& [_, j] : autobrane_jobs_) {
      j->cancel.store(true);
      if (j->worker.joinable()) to_join.push_back(std::move(j->worker));
    }
    for (auto& [_, j] : flight_jobs_) {
      j->cancel.store(true);
      if (j->worker.joinable()) to_join.push_back(std::move(j->worker));
    }
  }
  for (auto& t : to_join) t.join();
}

std::vector<XenobraneBundleSummary> XenobraneService::list_bundles() const {
  std::vector<XenobraneBundleSummary> out;
  if (!std::filesystem::exists(xeno_dir_)) return out;
  for (const auto& ent : std::filesystem::directory_iterator(xeno_dir_)) {
    if (!ent.is_regular_file() || ent.path().extension() != ".xbrn2") continue;
    try {
      const auto b = load_xbrn_v2(ent.path());
      XenobraneBundleSummary s;
      s.bundle_id = b.bundle_id;
      s.name = b.name;
      s.probe_bank_name = b.probe_bank_name;
      s.path = ent.path();
      s.concept_count = b.concept_count;
      s.k_dim = b.k_dim;
      s.mean_layout_fidelity = b.mean_layout_fidelity;
      s.mean_layout_fidelity_wide = b.mean_layout_fidelity_wide;
      s.brane_kind = b.brane_kind;
      s.mean_mating_honesty = b.mean_mating_honesty;
      s.mean_anti_echo_lift = b.mean_anti_echo_lift;
      s.mean_sheaf_gluing = b.mean_sheaf_gluing;
      s.mean_op_xeno_alignment = b.mean_op_xeno_alignment;
      s.mnn25_matrix = b.mnn25_matrix;
      s.cka_matrix = b.cka_matrix;
      for (const auto& mm : b.members) {
        s.member_ids.push_back(mm.model_id);
        s.member_names.push_back(mm.display_name);
        s.member_themes.push_back(mm.theme_hex);
        s.member_variance_captured.push_back(mm.variance_captured);
        s.member_effective_rank.push_back(mm.effective_rank);
        s.member_mating_honesty.push_back(mm.mean_mating_honesty);
      }
      out.push_back(std::move(s));
    } catch (...) {
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    if (a.concept_count != b.concept_count) return a.concept_count > b.concept_count;
    if (a.k_dim != b.k_dim) return a.k_dim > b.k_dim;
    return a.bundle_id < b.bundle_id;
  });
  return out;
}

std::shared_ptr<const XbrnV2Bundle> XenobraneService::load_bundle(const std::string& bundle_id) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = bundle_cache_.find(bundle_id); it != bundle_cache_.end()) return it->second;
  }
  const auto p = xeno_dir_ / (bundle_id + ".xbrn2");
  auto ptr = std::make_shared<XbrnV2Bundle>(load_xbrn_v2(p));
  {
    std::lock_guard<std::mutex> lk(mu_);
    bundle_cache_[bundle_id] = ptr;
  }
  return ptr;
}

std::string XenobraneService::start_build(const XenobraneBuildReq& req) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string jid = "xbuild-" + std::to_string(next_job_id_++);
  const std::string bid = sanitize_slug(req.bundle_name);
  auto job = std::make_unique<BuildJob>();
  job->status.job_id = jid;
  job->status.bundle_id = bid;
  job->status.state = "pending";
  job->status.stage = "Queued";
  job->status.output_path = xeno_dir_ / (bid + ".xbrn2");

  BuildJob* raw = job.get();
  job->worker = std::thread([this, raw, req, bid]() {
    auto update = [&](auto fn) {
      std::lock_guard<std::mutex> g(mu_);
      fn(raw->status);
    };
    try {
      std::filesystem::path probe_path = req.probe_json;
      if (probe_path.empty()) {
        std::vector<std::string> cands;
        if (req.max_concepts <= 0 || req.max_concepts > 1000) {
          cands = {"full_human_knowledge_10000.json", "full_human_knowledge_1000.json",
                   "xenosystem_1000_concepts.json"};
        } else {
          cands = {"full_human_knowledge_1000.json", "full_human_knowledge_10000.json",
                   "xenosystem_1000_concepts.json"};
        }
        for (const auto& cand : cands) {
          if (std::filesystem::exists(probe_dir_ / cand)) {
            probe_path = probe_dir_ / cand;
            break;
          }
        }
      }
      if (probe_path.empty() || !std::filesystem::exists(probe_path)) {
        throw std::runtime_error(
            "No FHK probe bank JSON found in " + probe_dir_.string() +
            " (expected full_human_knowledge_1000.json or full_human_knowledge_10000.json)");
      }
      std::vector<DomainMeta> domains;
      std::vector<ConceptMeta> concepts;
      load_probe_bank_json(probe_path, req.max_concepts, domains, concepts);
      if (concepts.empty()) throw std::runtime_error("Probe bank contains 0 concepts");

      bool has_op_roles = false;
      for (const auto& c : concepts) {
        if (c.has_operational_roles()) {
          has_op_roles = true;
          break;
        }
      }

      // Build flat GPU prompt plan: either single static prompt per concept or 3-role operational fibers
      // (role 0 = define, role 1 = edit, role 2 = generate).
      std::vector<std::string> prompts;
      std::vector<int> prompt_cid;
      std::vector<int> prompt_role;
      if (has_op_roles) {
        for (int ci = 0; ci < static_cast<int>(concepts.size()); ++ci) {
          const auto& c = concepts[static_cast<std::size_t>(ci)];
          const auto push_role = [&](const std::vector<std::string>& list, int role) {
            if (!list.empty()) {
              for (const auto& p : list) {
                prompts.push_back(p);
                prompt_cid.push_back(ci);
                prompt_role.push_back(role);
              }
            } else {
              prompts.push_back(c.prompt);
              prompt_cid.push_back(ci);
              prompt_role.push_back(role);
            }
          };
          push_role(c.define_prompts, 0);
          push_role(c.edit_prompts, 1);
          push_role(c.generate_prompts, 2);
        }
      } else {
        prompts.reserve(concepts.size());
        for (const auto& c : concepts) prompts.push_back(c.prompt);
      }

      auto load_role_slice = [](const std::unordered_map<std::string, NpyArray>& npz,
                                const char* key, int T, int C, int H, std::vector<float>& dst) {
        auto it = npz.find(key);
        if (it == npz.end() || it->second.shape.size() != 3 ||
            it->second.shape[0] != T || it->second.shape[1] < C || it->second.shape[2] != H) {
          return false;
        }
        const int C_full = static_cast<int>(it->second.shape[1]);
        auto full = it->second.to_f32();
        dst.resize(static_cast<std::size_t>(T) * C * H);
        for (int d = 0; d < T; ++d) {
          std::copy_n(full.data() + static_cast<std::size_t>(d) * C_full * H,
                      static_cast<std::size_t>(C) * H,
                      dst.data() + static_cast<std::size_t>(d) * C * H);
        }
        return true;
      };

      update([&](XenobraneBuildJobStatus& st) {
        st.state = "extracting";
        st.stage = (has_op_roles ? "Extracting 3-role operational fibers across "
                                 : "Extracting concept activations across ") +
                   std::to_string(req.model_ids.size()) + " models";
      });

      std::vector<ModelConceptActivations> model_acts;
      const int M = static_cast<int>(req.model_ids.size());
      const bool spill_caches_during_extract = (M >= 2 && concepts.size() >= 2000);
      std::vector<std::filesystem::path> model_cache_paths(static_cast<std::size_t>(M));
      for (int mi = 0; mi < M; ++mi) {
        if (raw->cancel.load()) throw std::runtime_error("Build cancelled");
        const auto& mid = req.model_ids[mi];
        const auto cache_npz = xeno_dir_ / "cache" / (mid + "_" + probe_path.stem().string() + ".npz");
        model_cache_paths[static_cast<std::size_t>(mi)] = cache_npz;

        ModelConceptActivations ma;
        ma.model_id = mid;
        ma.theme_hex = theme_for_model(mid);
        if (const auto* prof = coord_.config().find_model(mid)) {
          ma.display_name = prof->display_name;
        } else {
          ma.display_name = mid;
        }

        bool loaded_cache = false;
        if (req.reuse_cached_npz && std::filesystem::exists(cache_npz)) {
          try {
            auto npz = load_npz(cache_npz);
            const auto& arr = npz.count("H_layers") ? npz.at("H_layers") : npz.at("H_depths");
            const bool cache_has_roles =
                !has_op_roles || (npz.count("H_define") && (npz.count("H_edit") || npz.count("H_generate")));
            if (cache_has_roles && arr.shape.size() == 3 && arr.shape[1] >= static_cast<int64_t>(concepts.size())) {
              const int T = static_cast<int>(arr.shape[0]);
              const int C_full = static_cast<int>(arr.shape[1]);
              const int H = static_cast<int>(arr.shape[2]);
              const int C = static_cast<int>(concepts.size());
              ma.hidden_dim = H;
              if (!spill_caches_during_extract) {
                auto full_f32 = arr.to_f32();
                ma.h_layers.resize(static_cast<std::size_t>(T) * C * H);
                for (int d = 0; d < T; ++d) {
                  std::copy_n(full_f32.data() + static_cast<std::size_t>(d) * C_full * H,
                              static_cast<std::size_t>(C) * H,
                              ma.h_layers.data() + static_cast<std::size_t>(d) * C * H);
                }
                if (has_op_roles) {
                  load_role_slice(npz, "H_define", T, C, H, ma.h_define_layers);
                  load_role_slice(npz, "H_edit", T, C, H, ma.h_edit_layers);
                  load_role_slice(npz, "H_generate", T, C, H, ma.h_generate_layers);
                }
              }
              if (npz.count("layers")) ma.tap_labels = npz.at("layers").to_strings();
              else if (npz.count("depths")) ma.tap_labels = npz.at("depths").to_strings();
              ma.tap_blocks.resize(T);
              for (int d = 0; d < T; ++d) ma.tap_blocks[d] = d;
              if (ma.tap_labels.size() != static_cast<std::size_t>(T)) {
                ma.tap_labels.clear();
                for (int d = 0; d < T; ++d) ma.tap_labels.push_back("D" + std::to_string(d));
              }
              loaded_cache = true;
            }
          } catch (...) {
          }
        }

        if (!loaded_cache) {
          update([&](XenobraneBuildJobStatus& st) {
            st.stage = "Swapping VRAM -> " + ma.display_name +
                       (has_op_roles ? " & extracting 3-role operational fibers" : " & extracting concepts");
            st.progress = 0.65 * (static_cast<double>(mi) / std::max(1, M));
          });
          auto batch = coord_.with_model(
              mid, "xenobrane_build", [&](ModelBackend& b, std::atomic<bool>&) {
                ResidualExtractReq er;
                er.prompts = prompts;
                er.pool = "mean";
                er.readout = "final";
                er.cancel = &raw->cancel;
                er.progress_cb = [&](double frac, const std::string& sub_stage) {
                  update([&](XenobraneBuildJobStatus& st) {
                    const double clamped_f = std::clamp(frac, 0.0, 1.0);
                    st.progress = 0.65 * ((static_cast<double>(mi) + clamped_f) / std::max(1, M));
                    st.stage = "Extracting " + ma.display_name + " · " + sub_stage;
                  });
                };
                return b.extract_residuals(er);
              });
          ma.hidden_dim = batch.hidden_dim;
          ma.tap_blocks = batch.layer_indices;
          ma.tap_labels = batch.layer_labels;
          const int C = static_cast<int>(concepts.size());
          const int T = batch.num_layers;
          const int H = batch.hidden_dim;
          const std::size_t tch = static_cast<std::size_t>(T) * C * H;
          if (has_op_roles) {
            ma.h_define_layers.assign(tch, 0.0f);
            ma.h_edit_layers.assign(tch, 0.0f);
            ma.h_generate_layers.assign(tch, 0.0f);
            std::vector<int> cnt_def(static_cast<std::size_t>(C), 0);
            std::vector<int> cnt_edit(static_cast<std::size_t>(C), 0);
            std::vector<int> cnt_gen(static_cast<std::size_t>(C), 0);
            for (int pi = 0; pi < batch.num_items && pi < static_cast<int>(prompt_cid.size()); ++pi) {
              const int ci = prompt_cid[static_cast<std::size_t>(pi)];
              const int role = prompt_role[static_cast<std::size_t>(pi)];
              std::vector<float>* dst = nullptr;
              if (role == 0) { dst = &ma.h_define_layers; cnt_def[static_cast<std::size_t>(ci)]++; }
              else if (role == 1) { dst = &ma.h_edit_layers; cnt_edit[static_cast<std::size_t>(ci)]++; }
              else { dst = &ma.h_generate_layers; cnt_gen[static_cast<std::size_t>(ci)]++; }
              for (int d = 0; d < T; ++d) {
                const float* src = batch.data.data() + (static_cast<std::size_t>(pi) * T + d) * H;
                float* out = dst->data() + (static_cast<std::size_t>(d) * C + ci) * H;
                for (int h = 0; h < H; ++h) out[h] += src[h];
              }
            }
            ma.h_layers.assign(tch, 0.0f);
            for (int d = 0; d < T; ++d) {
              for (int ci = 0; ci < C; ++ci) {
                const std::size_t off = (static_cast<std::size_t>(d) * C + ci) * H;
                const float id = cnt_def[static_cast<std::size_t>(ci)] > 0 ? 1.0f / cnt_def[static_cast<std::size_t>(ci)] : 0.0f;
                const float ie = cnt_edit[static_cast<std::size_t>(ci)] > 0 ? 1.0f / cnt_edit[static_cast<std::size_t>(ci)] : 0.0f;
                const float ig = cnt_gen[static_cast<std::size_t>(ci)] > 0 ? 1.0f / cnt_gen[static_cast<std::size_t>(ci)] : 0.0f;
                for (int h = 0; h < H; ++h) {
                  ma.h_define_layers[off + h] *= id;
                  ma.h_edit_layers[off + h] *= ie;
                  ma.h_generate_layers[off + h] *= ig;
                  // Primary operational brane centroid = mean(edit, generate)
                  ma.h_layers[off + h] = 0.5f * (ma.h_edit_layers[off + h] + ma.h_generate_layers[off + h]);
                }
              }
            }
          } else {
            // Legacy single-prompt transpose [C, T, H] -> [T, C, H]
            ma.h_layers.resize(tch);
            for (int c = 0; c < C && c < batch.num_items; ++c) {
              for (int d = 0; d < T; ++d) {
                std::copy_n(batch.data.data() + (static_cast<std::size_t>(c) * T + d) * H, H,
                            ma.h_layers.data() + (static_cast<std::size_t>(d) * C + c) * H);
              }
            }
          }
          // Save reusable native .npz cache
          std::unordered_map<std::string, NpyArray> cache_out;
          cache_out["H_layers"] = NpyArray::from_f32({T, C, H}, ma.h_layers.data());
          if (has_op_roles) {
            cache_out["H_define"] = NpyArray::from_f32({T, C, H}, ma.h_define_layers.data());
            cache_out["H_edit"] = NpyArray::from_f32({T, C, H}, ma.h_edit_layers.data());
            cache_out["H_generate"] = NpyArray::from_f32({T, C, H}, ma.h_generate_layers.data());
          }
          cache_out["layers"] = NpyArray::from_strings(ma.tap_labels);
          save_npz_atomic(cache_out, cache_npz, false);

          // For large 10K multi-model builds, release host RAM between models so heavy MoE
          // models (DeepSeek-V4.1, NemoChonk) get maximum MemAvailable during extraction!
          if (spill_caches_during_extract) {
            ma.h_layers.clear();
            ma.h_layers.shrink_to_fit();
            ma.h_define_layers.clear();
            ma.h_define_layers.shrink_to_fit();
            ma.h_edit_layers.clear();
            ma.h_edit_layers.shrink_to_fit();
            ma.h_generate_layers.clear();
            ma.h_generate_layers.shrink_to_fit();
          }
        }

        model_acts.push_back(std::move(ma));
      }

      // Free 100% of VRAM and pinned L2 host RAM before cuSOLVER LOFO + Procrustes alignment!
      update([&](XenobraneBuildJobStatus& st) {
        st.state = "aligning";
        st.progress = 0.68;
        st.stage = "Unloading active model & loading cached activations for GPU cuSOLVER alignment";
      });
      coord_.unload_all("xenobrane_align");

      if (spill_caches_during_extract) {
        const int C = static_cast<int>(concepts.size());
        for (int mi = 0; mi < M; ++mi) {
          auto& ma = model_acts[static_cast<std::size_t>(mi)];
          if (!ma.h_layers.empty()) continue;
          auto npz = load_npz(model_cache_paths[static_cast<std::size_t>(mi)]);
          const auto& arr = npz.count("H_layers") ? npz.at("H_layers") : npz.at("H_depths");
          const int T = static_cast<int>(arr.shape[0]);
          const int C_full = static_cast<int>(arr.shape[1]);
          const int H = static_cast<int>(arr.shape[2]);
          auto full_f32 = arr.to_f32();
          ma.hidden_dim = H;
          ma.h_layers.resize(static_cast<std::size_t>(T) * C * H);
          for (int d = 0; d < T; ++d) {
            std::copy_n(full_f32.data() + static_cast<std::size_t>(d) * C_full * H,
                        static_cast<std::size_t>(C) * H,
                        ma.h_layers.data() + static_cast<std::size_t>(d) * C * H);
          }
          if (has_op_roles) {
            load_role_slice(npz, "H_define", T, C, H, ma.h_define_layers);
            load_role_slice(npz, "H_edit", T, C, H, ma.h_edit_layers);
            load_role_slice(npz, "H_generate", T, C, H, ma.h_generate_layers);
          }
        }
      }

      const int resolved_k =
          XenobraneMath::resolve_k_dim(req.k_dim, static_cast<int>(concepts.size()));
      update([&](XenobraneBuildJobStatus& st) {
        st.state = "aligning";
        st.progress = 0.70;
        st.stage = "Running native cuSOLVER " + std::to_string(resolved_k) +
                   "D LOFO + Generalized Orthogonal Procrustes";
      });

      const int dev_id = std::max(0, coord_.hardware().primary_device);
      XenobraneMath math(dev_id);
      auto bundle = math.build_consensus(
          bid, req.bundle_name.empty() ? bid : req.bundle_name, probe_path.filename().string(),
          domains, concepts, model_acts, resolved_k, req.procrustes_iters,
          [&](double frac, const std::string& stg) {
            update([&](XenobraneBuildJobStatus& st) {
              st.progress = 0.70 + 0.28 * frac;
              st.stage = stg;
            });
          });

      const auto out_path = xeno_dir_ / (bid + ".xbrn2");
      save_xbrn_v2(bundle, out_path);

      if (req.also_export_v1_packs) {
        for (int i = 0; i < static_cast<int>(bundle.members.size()); ++i) {
          const auto v1 = XenobraneMath::extract_v1_pack(bundle, i);
          const auto v1_path =
              xeno_dir_ / "autobrane_packs" / (bundle.members[i].model_id + "-" + bid + "-autobrane.bin");
          save_xbrn_v1(v1, v1_path);
        }
      }

      {
        std::lock_guard<std::mutex> g(mu_);
        bundle_cache_[bid] = std::make_shared<XbrnV2Bundle>(std::move(bundle));
      }
      update([&](XenobraneBuildJobStatus& st) {
        st.state = "done";
        st.progress = 1.0;
        st.stage = "Xenobrane ready";
        st.output_path = out_path;
      });
    } catch (const std::exception& ex) {
      spdlog::error("[XenobraneService] Build {} failed: {}", raw->status.job_id, ex.what());
      update([&](XenobraneBuildJobStatus& st) {
        st.state = "error";
        st.error = ex.what();
        st.stage = "Error";
      });
    }
  });

  jobs_.emplace(jid, std::move(job));
  return jid;
}

XenobraneBuildJobStatus XenobraneService::build_status(const std::string& job_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = jobs_.find(job_id);
  return it == jobs_.end() ? XenobraneBuildJobStatus{} : it->second->status;
}

std::vector<XenobraneBuildJobStatus> XenobraneService::list_build_jobs() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<XenobraneBuildJobStatus> out;
  for (const auto& [_, j] : jobs_) out.push_back(j->status);
  return out;
}

std::string XenobraneService::start_autobrane_build(const AutobranePackBuildReq& req) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string jid = "abuild-" + std::to_string(next_job_id_++);
  auto job = std::make_unique<AutobraneJob>();
  job->status.job_id = jid;
  job->status.model_id = req.model_id;
  job->status.state = "pending";
  job->status.stage = "Queued native C++/cuSOLVER Autobrane fit";
  job->status.output_path = req.output_path;

  AutobraneJob* raw = job.get();
  job->worker = std::thread([this, raw, req]() {
    auto update = [&](auto fn) {
      std::lock_guard<std::mutex> g(mu_);
      fn(raw->status);
    };
    try {
      std::filesystem::path probe_path = req.probe_json;
      if (probe_path.empty()) {
        const bool want_10k = (req.max_concepts <= 0 || req.max_concepts > 1000);
        std::vector<std::string> cands;
        if (want_10k) {
          cands = {"full_human_knowledge_10000.json", "full_human_knowledge_1000.json",
                   "xenosystem_1000_concepts.json"};
        } else {
          cands = {"full_human_knowledge_1000.json", "full_human_knowledge_10000.json",
                   "xenosystem_1000_concepts.json"};
        }
        for (const auto& cand : cands) {
          if (std::filesystem::exists(probe_dir_ / cand)) {
            probe_path = probe_dir_ / cand;
            break;
          }
        }
      }
      if (probe_path.empty() || !std::filesystem::exists(probe_path)) {
        throw std::runtime_error("No FHK probe bank JSON found in " + probe_dir_.string());
      }

      std::vector<DomainMeta> domains;
      std::vector<ConceptMeta> concepts;
      load_probe_bank_json(probe_path, std::max(128, req.max_concepts), domains, concepts);
      if (concepts.empty()) throw std::runtime_error("Probe bank contains 0 concepts");

      const int C = static_cast<int>(concepts.size());
      bool has_op_roles = false;
      for (const auto& c : concepts) {
        if (c.has_operational_roles()) {
          has_op_roles = true;
          break;
        }
      }

      update([&](AutobraneBuildJobStatus& st) {
        st.state = "extracting";
        st.concept_count = C;
        st.progress = 0.02;
        st.stage = "Preparing " + std::to_string(C) +
                   (has_op_roles ? " operational sheaf concepts for " : " FHK concepts for ") +
                   req.model_id;
      });

      ModelConceptActivations ma;
      ma.model_id = req.model_id;
      ma.theme_hex = theme_for_model(req.model_id);
      if (const auto* prof = coord_.config().find_model(req.model_id)) {
        ma.display_name = prof->display_name;
      } else {
        ma.display_name = req.model_id;
      }

      auto load_role_slice = [](const std::unordered_map<std::string, NpyArray>& npz,
                                const char* key, int T, int C_want, int H,
                                std::vector<float>& dst) {
        auto it = npz.find(key);
        if (it == npz.end() || it->second.shape.size() != 3 || it->second.shape[0] != T ||
            it->second.shape[1] < C_want || it->second.shape[2] != H) {
          return false;
        }
        const int C_full = static_cast<int>(it->second.shape[1]);
        auto full = it->second.to_f32();
        dst.resize(static_cast<std::size_t>(T) * C_want * H);
        for (int d = 0; d < T; ++d) {
          std::copy_n(full.data() + static_cast<std::size_t>(d) * C_full * H,
                      static_cast<std::size_t>(C_want) * H,
                      dst.data() + static_cast<std::size_t>(d) * C_want * H);
        }
        return true;
      };

      const auto cache_npz =
          xeno_dir_ / "cache" / (req.model_id + "_" + probe_path.stem().string() + ".npz");
      bool loaded_cache = false;
      if (req.reuse_cached_npz && std::filesystem::exists(cache_npz)) {
        try {
          auto npz = load_npz(cache_npz);
          const auto& arr = npz.count("H_layers") ? npz.at("H_layers") : npz.at("H_depths");
          const bool cache_has_roles =
              !has_op_roles || (npz.count("H_define") && (npz.count("H_edit") || npz.count("H_generate")));
          if (cache_has_roles && arr.shape.size() == 3 && arr.shape[1] >= static_cast<int64_t>(C)) {
            const int T = static_cast<int>(arr.shape[0]);
            const int C_full = static_cast<int>(arr.shape[1]);
            const int H = static_cast<int>(arr.shape[2]);
            auto full_f32 = arr.to_f32();
            ma.hidden_dim = H;
            ma.h_layers.resize(static_cast<std::size_t>(T) * C * H);
            for (int d = 0; d < T; ++d) {
              std::copy_n(full_f32.data() + static_cast<std::size_t>(d) * C_full * H,
                          static_cast<std::size_t>(C) * H,
                          ma.h_layers.data() + static_cast<std::size_t>(d) * C * H);
            }
            if (has_op_roles) {
              load_role_slice(npz, "H_define", T, C, H, ma.h_define_layers);
              load_role_slice(npz, "H_edit", T, C, H, ma.h_edit_layers);
              load_role_slice(npz, "H_generate", T, C, H, ma.h_generate_layers);
            }
            if (npz.count("layers")) ma.tap_labels = npz.at("layers").to_strings();
            else if (npz.count("depths")) ma.tap_labels = npz.at("depths").to_strings();
            ma.tap_blocks.resize(T);
            for (int d = 0; d < T; ++d) ma.tap_blocks[d] = d;
            if (ma.tap_labels.size() != static_cast<std::size_t>(T)) {
              ma.tap_labels.clear();
              for (int d = 0; d < T; ++d) ma.tap_labels.push_back("D" + std::to_string(d));
            }
            loaded_cache = true;
          }
        } catch (...) {
        }
      }

      if (!loaded_cache) {
        int T = 0;
        int H = 0;
        std::vector<std::string> prompts;
        std::vector<int> prompt_cid;
        std::vector<int> prompt_role;
        if (has_op_roles) {
          for (int ci = 0; ci < C; ++ci) {
            const auto& c = concepts[static_cast<std::size_t>(ci)];
            const auto push_role = [&](const std::vector<std::string>& list, int role) {
              if (!list.empty()) {
                for (const auto& p : list) {
                  prompts.push_back(p);
                  prompt_cid.push_back(ci);
                  prompt_role.push_back(role);
                }
              } else {
                prompts.push_back(c.prompt);
                prompt_cid.push_back(ci);
                prompt_role.push_back(role);
              }
            };
            push_role(c.define_prompts, 0);
            push_role(c.edit_prompts, 1);
            push_role(c.generate_prompts, 2);
          }
        } else {
          prompts.reserve(static_cast<std::size_t>(C));
          for (const auto& c : concepts) prompts.push_back(c.prompt);
        }

        update([&](AutobraneBuildJobStatus& st) {
          st.progress = 0.04;
          st.stage = "Swapping VRAM -> " + ma.display_name + " & extracting " +
                     std::to_string(C) + (has_op_roles ? " operational sheaf concepts" : " concepts");
        });

        auto batch = coord_.with_model(
            req.model_id, "autobrane_build", [&](ModelBackend& b, std::atomic<bool>&) {
              if (raw->cancel.load()) throw std::runtime_error("Autobrane build cancelled");
              ResidualExtractReq er;
              er.prompts = std::move(prompts);
              er.pool = "mean";
              er.readout = "final";
              er.cancel = &raw->cancel;
              er.progress_cb = [&](double frac, const std::string& sub_stage) {
                update([&](AutobraneBuildJobStatus& st) {
                  st.progress = 0.04 + 0.72 * std::clamp(frac, 0.0, 1.0);
                  st.stage = "Extracting " + ma.display_name + " · " + sub_stage;
                });
              };
              return b.extract_residuals(er);
            });

        T = batch.num_layers;
        H = batch.hidden_dim;
        ma.hidden_dim = H;
        ma.tap_blocks = batch.layer_indices;
        ma.tap_labels = batch.layer_labels;
        const std::size_t tch = static_cast<std::size_t>(T) * C * H;
        if (has_op_roles) {
          ma.h_define_layers.assign(tch, 0.0f);
          ma.h_edit_layers.assign(tch, 0.0f);
          ma.h_generate_layers.assign(tch, 0.0f);
          std::vector<int> cnt_def(static_cast<std::size_t>(C), 0);
          std::vector<int> cnt_edit(static_cast<std::size_t>(C), 0);
          std::vector<int> cnt_gen(static_cast<std::size_t>(C), 0);
          for (int pi = 0; pi < batch.num_items && pi < static_cast<int>(prompt_cid.size()); ++pi) {
            const int ci = prompt_cid[static_cast<std::size_t>(pi)];
            const int role = prompt_role[static_cast<std::size_t>(pi)];
            std::vector<float>* dst = nullptr;
            if (role == 0) { dst = &ma.h_define_layers; cnt_def[static_cast<std::size_t>(ci)]++; }
            else if (role == 1) { dst = &ma.h_edit_layers; cnt_edit[static_cast<std::size_t>(ci)]++; }
            else { dst = &ma.h_generate_layers; cnt_gen[static_cast<std::size_t>(ci)]++; }
            for (int d = 0; d < T; ++d) {
              const float* src = batch.data.data() + (static_cast<std::size_t>(pi) * T + d) * H;
              float* out = dst->data() + (static_cast<std::size_t>(d) * C + ci) * H;
              for (int h = 0; h < H; ++h) out[h] += src[h];
            }
          }
          ma.h_layers.assign(tch, 0.0f);
          for (int d = 0; d < T; ++d) {
            for (int ci = 0; ci < C; ++ci) {
              const std::size_t off = (static_cast<std::size_t>(d) * C + ci) * H;
              const float id = cnt_def[static_cast<std::size_t>(ci)] > 0 ? 1.0f / cnt_def[static_cast<std::size_t>(ci)] : 0.0f;
              const float ie = cnt_edit[static_cast<std::size_t>(ci)] > 0 ? 1.0f / cnt_edit[static_cast<std::size_t>(ci)] : 0.0f;
              const float ig = cnt_gen[static_cast<std::size_t>(ci)] > 0 ? 1.0f / cnt_gen[static_cast<std::size_t>(ci)] : 0.0f;
              for (int h = 0; h < H; ++h) {
                ma.h_define_layers[off + h] *= id;
                ma.h_edit_layers[off + h] *= ie;
                ma.h_generate_layers[off + h] *= ig;
                ma.h_layers[off + h] = 0.5f * (ma.h_edit_layers[off + h] + ma.h_generate_layers[off + h]);
              }
            }
          }
        } else {
          ma.h_layers.assign(tch, 0.0f);
          for (int i = 0; i < C && i < batch.num_items; ++i) {
            for (int d = 0; d < T; ++d) {
              std::copy_n(batch.data.data() + (static_cast<std::size_t>(i) * T + d) * H, H,
                          ma.h_layers.data() + (static_cast<std::size_t>(d) * C + i) * H);
            }
          }
        }

        try {
          std::unordered_map<std::string, NpyArray> cache_out;
          cache_out["H_layers"] = NpyArray::from_f32({T, C, H}, ma.h_layers.data());
          if (has_op_roles) {
            cache_out["H_define"] = NpyArray::from_f32({T, C, H}, ma.h_define_layers.data());
            cache_out["H_edit"] = NpyArray::from_f32({T, C, H}, ma.h_edit_layers.data());
            cache_out["H_generate"] = NpyArray::from_f32({T, C, H}, ma.h_generate_layers.data());
          }
          cache_out["layers"] = NpyArray::from_strings(ma.tap_labels);
          save_npz_atomic(cache_out, cache_npz, false);
        } catch (const std::exception& cex) {
          spdlog::warn("[XenobraneService] Cache save skipped: {}", cex.what());
        }
      }

      if (C >= 2000) {
        coord_.unload_all("autobrane_fit");
      }

      const int resolved_k = XenobraneMath::resolve_k_dim(req.k_dim, C);
      update([&](AutobraneBuildJobStatus& st) {
        st.state = "fitting";
        st.progress = 0.78;
        st.stage = "Fitting native cuSOLVER " + std::to_string(resolved_k) +
                   "D Plato's Key across all tap layers";
      });

      const int dev_id = std::max(0, coord_.hardware().primary_device);
      XenobraneMath math(dev_id);
      std::vector<ModelConceptActivations> one{std::move(ma)};
      auto bundle = math.build_consensus(
          req.model_id + "_autobrane", "FHK-" + std::to_string(C) + " Live Plato's Key",
          probe_path.filename().string(), domains, concepts, one, resolved_k, 1,
          [&](double frac, const std::string& stg) {
            update([&](AutobraneBuildJobStatus& st) {
              st.progress = 0.78 + 0.20 * frac;
              st.stage = stg;
            });
          });

      auto v1 = XenobraneMath::extract_v1_pack(bundle, 0);
      v1.fam_tag = one[0].display_name + " · FHK-" + std::to_string(C);
      v1.mode = "Live Plato's Key";

      std::filesystem::path out_path = req.output_path;
      if (out_path.empty()) {
        const auto managed_dir = xeno_dir_.parent_path() / "autobrane";
        out_path = managed_dir / (req.model_id + "-fhk-" + std::to_string(C) + "-autobrane.bin");
      }
      save_xbrn_v1(v1, out_path);
      if (const auto prof = coord_.model_profile(req.model_id);
          !prof || prof->autobrane_pack_path.empty() ||
          !std::filesystem::exists(prof->autobrane_pack_path) ||
          (prof->autobrane_pack_path.parent_path() == out_path.parent_path() &&
           prof->autobrane_pack_path.filename().string().find("-native-sae-") == std::string::npos)) {
        coord_.update_model_profile(
            req.model_id, [&](ProfileConfig& p) { p.autobrane_pack_path = out_path; }, true, false);
      }

      update([&](AutobraneBuildJobStatus& st) {
        st.state = "done";
        st.progress = 1.0;
        st.stage = "Ready (" + std::to_string(C) + " concepts · " +
                   std::to_string(v1.k_dim) + "D · " +
                   std::to_string(v1.num_taps) + "L)";
        st.output_path = out_path;
      });
      spdlog::info(
          "[XenobraneService] Built XBRN v1 Autobrane pack for {} ({} concepts, {}D, {}L, "
          "fid15={:.3f}, fid150={:.3f}, var={:.3f}, eRank={:.1f}) -> {}",
          req.model_id, C, v1.k_dim, v1.num_taps, v1.mean_layout_fidelity,
          v1.mean_layout_fidelity_wide, v1.variance_captured, v1.effective_rank,
          out_path.string());
    } catch (const std::exception& ex) {
      spdlog::error("[XenobraneService] Autobrane build {} failed: {}", raw->status.job_id,
                    ex.what());
      update([&](AutobraneBuildJobStatus& st) {
        st.state = "error";
        st.error = ex.what();
        st.stage = "Error";
      });
    }
  });

  autobrane_jobs_.emplace(jid, std::move(job));
  return jid;
}

std::vector<AutobraneBuildJobStatus> XenobraneService::list_autobrane_build_jobs() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<AutobraneBuildJobStatus> out;
  for (const auto& [_, j] : autobrane_jobs_) out.push_back(j->status);
  return out;
}

std::shared_ptr<const XbrnV2Bundle> XenobraneService::try_load_bundle(const std::string& bundle_id) {
  if (bundle_id.empty() || bundle_id == "preview_atlas") return nullptr;
  try {
    return load_bundle(bundle_id);
  } catch (const std::exception& ex) {
    spdlog::warn("[XenobraneService] Optional bundle '{}' not loaded: {}", bundle_id, ex.what());
    return nullptr;
  }
}

std::pair<std::filesystem::path, std::shared_ptr<const XbrnV1Pack>>
XenobraneService::load_v1_pack_for_model(const std::string& model_id,
                                         const std::string& bundle_id) {
  std::vector<std::filesystem::path> candidates;
  if (const auto prof = coord_.model_profile(model_id);
      prof && !prof->autobrane_pack_path.empty()) {
    candidates.push_back(prof->autobrane_pack_path);
  }
  if (!bundle_id.empty() && bundle_id != "preview_atlas") {
    candidates.push_back(xeno_dir_ / "autobrane_packs" /
                         (model_id + "-" + bundle_id + "-autobrane.bin"));
  }
  const auto managed_dir = xeno_dir_.parent_path() / "autobrane";
  std::error_code ec;
  if (std::filesystem::exists(managed_dir, ec)) {
    const std::string prefix = model_id + "-";
    for (const auto& ent : std::filesystem::directory_iterator(managed_dir, ec)) {
      if (!ent.is_regular_file()) continue;
      const std::string fn = ent.path().filename().string();
      if (fn.rfind(prefix, 0) == 0 && ent.path().extension() == ".bin") {
        candidates.push_back(ent.path());
      }
    }
  }

  for (const auto& p : candidates) {
    if (p.empty() || !std::filesystem::exists(p, ec)) continue;
    const auto mtime = std::filesystem::last_write_time(p, ec);
    const std::string key = p.string();
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = v1_pack_cache_.find(key); it != v1_pack_cache_.end() && it->second.mtime == mtime) {
        return {p, it->second.pack};
      }
    }
    try {
      auto pk = std::make_shared<XbrnV1Pack>(load_xbrn_v1(p));
      {
        std::lock_guard<std::mutex> lk(mu_);
        v1_pack_cache_[key] = CachedV1Pack{mtime, pk};
      }
      return {p, pk};
    } catch (const std::exception& ex) {
      spdlog::warn("[XenobraneService] Could not load Autobrane pack {} for {}: {}",
                   p.string(), model_id, ex.what());
    }
  }
  return {{}, nullptr};
}

ModelFlightTrace XenobraneService::run_single_model_flight(
    const MultiModelFlightReq& req, const std::string& model_id,
    const std::shared_ptr<const XbrnV2Bundle>& bundle, std::atomic<bool>* cancel_flag,
    const std::function<void(const ModelFlightModelProgress&)>& on_progress) {
  ModelFlightTrace tr;
  tr.model_id = model_id;
  tr.theme_hex = theme_for_model(model_id);
  if (const auto prof = coord_.model_profile(model_id)) {
    tr.display_name = prof->display_name;
  } else {
    tr.display_name = model_id;
  }

  const XenobraneMemberModel* member = nullptr;
  if (bundle) {
    for (const auto& mm : bundle->members) {
      if (mm.model_id == model_id) {
        member = &mm;
        if (!mm.display_name.empty()) tr.display_name = mm.display_name;
        if (!mm.theme_hex.empty()) tr.theme_hex = mm.theme_hex;
        break;
      }
    }
  }

  const auto [v1_path, v1_pack] =
      load_v1_pack_for_model(model_id, bundle ? bundle->bundle_id : req.bundle_id);

  const int clamped_max = std::clamp(req.max_tokens, 16, 2048);
  const float clamped_temp = std::clamp(req.temperature, 0.0f, 2.0f);
  const bool think_flag = req.enable_thinking.value_or(false);

  std::ostringstream ck;
  ck << (bundle ? bundle->bundle_id : std::string("none")) << "|" << model_id << "|"
     << std::hash<std::string>{}(req.prompt) << "|g=" << (req.generate_output ? 1 : 0)
     << "|m=" << clamped_max << "|t=" << static_cast<int>(std::lround(clamped_temp * 100.0f))
     << "|th=" << (think_flag ? 1 : 0) << "|ab=" << v1_path.string();
  const std::string cache_key = ck.str();

  auto emit_prog = [&](const ModelFlightModelProgress& mp) {
    if (on_progress) on_progress(mp);
  };

  ModelFlightModelProgress prog;
  prog.model_id = tr.model_id;
  prog.display_name = tr.display_name;
  prog.theme_hex = tr.theme_hex;
  prog.autobrane_pack_path = v1_path.string();
  if (v1_pack) {
    prog.autobrane_k_dim = static_cast<int>(v1_pack->k_dim);
    prog.autobrane_num_taps = static_cast<int>(v1_pack->num_taps);
  }

  if (req.use_cache) {
    std::optional<ModelFlightTrace> cached_opt;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = flight_cache_.find(cache_key); it != flight_cache_.end()) {
        cached_opt = it->second;
      }
    }
    if (cached_opt.has_value()) {
      const auto& cached = *cached_opt;
      prog.state = cached.error.empty() ? "done" : "error";
      prog.output_text = cached.output_text;
      prog.reasoning_text = cached.reasoning_text;
      prog.finish_reason = cached.finish_reason;
      prog.prompt_tokens = cached.prompt_tokens;
      prog.generated_tokens = cached.generated_tokens;
      prog.prefill_tps = cached.prefill_tps;
      prog.decode_tps = cached.decode_tps;
      prog.elapsed_ms = cached.elapsed_ms;
      prog.error = cached.error;
      prog.has_xenobrane = cached.has_xenobrane;
      prog.has_autobrane = cached.has_autobrane;
      prog.trace_ready = true;
      prog.mean_out_of_brane = cached.mean_out_of_brane;
      prog.autobrane_mean_oob = cached.autobrane_mean_oob;
      emit_prog(prog);
      return *cached_opt;
    }
  }

  const auto t_start = std::chrono::steady_clock::now();
  try {
    if (cancel_flag && cancel_flag->load()) {
      tr.error = "Cancelled";
      prog.state = "cancelled";
      prog.error = tr.error;
      emit_prog(prog);
      return tr;
    }

    prog.state = "loading";
    emit_prog(prog);

    struct ModelRunOut {
      GenerateStats gen_stats;
      ResidualBatch batch;
      std::vector<int> xeno_col_idx;
      std::vector<int> ab_col_idx;
      bool ran_generate = false;
      bool had_layers = false;
    };

    auto run_out = coord_.with_model(
        model_id, "xenobrane_query_flight", [&](ModelBackend& b, std::atomic<bool>& coord_cancel) {
          ModelRunOut mo;
          const auto minfo = b.info();
          if (req.generate_output) {
            mo.ran_generate = true;
            prog.state = "generating";
            emit_prog(prog);

            Prompt p;
            p.messages_json =
                nlohmann::json::array({{{"role", "user"}, {"content", req.prompt}}})
                    .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
            p.raw_text = req.prompt;
            p.enable_thinking = think_flag;

            GenerateParams gp;
            gp.max_new_tokens = clamped_max;
            gp.sampling.temperature = clamped_temp;
            gp.sampling.top_p = 0.95f;
            gp.sampling.top_k = 64;
            gp.stream_taps = false;

            const auto gen_t0 = std::chrono::steady_clock::now();
            int gen_toks = 0;
            mo.gen_stats = b.generate(
                p, gp,
                [&](const TokenDelta& d) {
                  if ((cancel_flag && cancel_flag->load()) || coord_cancel.load()) {
                    coord_cancel.store(true);
                    return false;
                  }
                  ++gen_toks;
                  if (!d.reasoning_text.empty()) prog.reasoning_text += d.reasoning_text;
                  if (!d.text.empty()) prog.output_text += d.text;
                  prog.generated_tokens = gen_toks;
                  const double dt = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - gen_t0)
                                        .count();
                  prog.decode_tps = dt > 1e-4 ? static_cast<double>(gen_toks) / dt : 0.0;
                  prog.elapsed_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_start)
                                        .count();
                  emit_prog(prog);
                  return true;
                },
                coord_cancel);

            if (!mo.gen_stats.full_text.empty()) prog.output_text = mo.gen_stats.full_text;
            if (!mo.gen_stats.full_reasoning.empty()) {
              prog.reasoning_text = mo.gen_stats.full_reasoning;
            }
            prog.prompt_tokens = mo.gen_stats.prompt_tokens;
            prog.generated_tokens = mo.gen_stats.generated_tokens;
            prog.prefill_tps = mo.gen_stats.prefill_tps();
            prog.decode_tps = mo.gen_stats.decode_tps();
            prog.finish_reason = mo.gen_stats.finish_reason;
          }

          if (cancel_flag && cancel_flag->load()) return mo;

          // Resolve exact tap layers for BOTH the shared Xenobrane member and the model's distinct
          // Autobrane pack, then extract their union in a single fast forward pass.
          std::vector<int> xeno_layers;
          if (member && member->hidden_dim == minfo.hidden_dim && member->num_taps > 0) {
            xeno_layers = resolve_real_tap_blocks(member->tap_blocks, member->tap_labels,
                                                  minfo.default_tap_layers, minfo.num_layers);
          }
          std::vector<int> ab_layers;
          if (v1_pack && static_cast<int>(v1_pack->hidden_dim) == minfo.hidden_dim &&
              v1_pack->num_taps > 0) {
            ab_layers = resolve_real_tap_blocks(v1_pack->tap_blocks, v1_pack->tap_labels,
                                                minfo.default_tap_layers, minfo.num_layers);
          }

          std::vector<int> union_layers;
          std::unordered_map<int, int> layer_to_col;
          auto add_layer = [&](int l) {
            auto it = layer_to_col.find(l);
            if (it != layer_to_col.end()) return it->second;
            const int col = static_cast<int>(union_layers.size());
            union_layers.push_back(l);
            layer_to_col[l] = col;
            return col;
          };
          for (int l : xeno_layers) mo.xeno_col_idx.push_back(add_layer(l));
          for (int l : ab_layers) mo.ab_col_idx.push_back(add_layer(l));

          if (!union_layers.empty()) {
            mo.had_layers = true;
            prog.state = "extracting";
            emit_prog(prog);

            std::string trace_text = req.prompt;
            if (mo.ran_generate) {
              std::string generated_body;
              if (!mo.gen_stats.full_reasoning.empty()) {
                generated_body += "[THINK]\n" + mo.gen_stats.full_reasoning + "\n[/THINK]\n";
              }
              if (!mo.gen_stats.full_text.empty()) {
                generated_body += mo.gen_stats.full_text;
              }
              if (!generated_body.empty()) {
                trace_text = req.prompt + "\n\n" + generated_body;
              }
              trace_text = truncate_utf8_bytes(trace_text, 2400);
            }

            ResidualExtractReq er;
            er.prompts = {trace_text};
            er.layers = union_layers;
            er.pool = "all_tokens";
            er.readout = "final";
            er.cancel = cancel_flag;
            mo.batch = b.extract_residuals(er);
          }
          return mo;
        });

    tr.elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_start)
                        .count();

    if (run_out.ran_generate) {
      tr.output_text = run_out.gen_stats.full_text;
      tr.reasoning_text = run_out.gen_stats.full_reasoning;
      tr.finish_reason = run_out.gen_stats.finish_reason;
      tr.prompt_tokens = run_out.gen_stats.prompt_tokens;
      tr.generated_tokens = run_out.gen_stats.generated_tokens;
      tr.prefill_tps = run_out.gen_stats.prefill_tps();
      tr.decode_tps = run_out.gen_stats.decode_tps();
    }

    if (cancel_flag && cancel_flag->load()) {
      tr.error = "Cancelled";
      prog.state = "cancelled";
      prog.error = tr.error;
      prog.elapsed_ms = tr.elapsed_ms;
      emit_prog(prog);
      return tr;
    }

    const auto& batch = run_out.batch;
    tr.num_tokens = batch.num_items;
    tr.token_texts = batch.token_texts;
    tr.trace_prompt_tokens = req.generate_output
                                 ? estimate_prompt_token_boundary(tr.token_texts, req.prompt)
                                 : tr.num_tokens;

    const int H = batch.hidden_dim;
    // 1. Project into shared Xenobrane consensus space (when model is a bundle member)
    if (bundle && member && !run_out.xeno_col_idx.empty() && H == member->hidden_dim &&
        tr.num_tokens > 0 && batch.num_layers > 0) {
      const int K = static_cast<int>(bundle->k_dim);
      const int nT = std::min<int>(static_cast<int>(run_out.xeno_col_idx.size()), member->num_taps);
      tr.num_taps = nT;
      tr.tap_labels.assign(member->tap_labels.begin(),
                           member->tap_labels.begin() +
                               std::min<std::size_t>(member->tap_labels.size(),
                                                     static_cast<std::size_t>(nT)));
      const std::size_t n_pts = static_cast<std::size_t>(tr.num_tokens) * nT;
      tr.z_proj.resize(n_pts * K);
      tr.out_of_brane_ratios.resize(n_pts, 0.0f);
      double oob_sum = 0.0;
      for (int t = 0; t < tr.num_tokens; ++t) {
        for (int d = 0; d < nT; ++d) {
          const int col = run_out.xeno_col_idx[static_cast<std::size_t>(d)];
          const float* h_ptr =
              batch.data.data() + (static_cast<std::size_t>(t) * batch.num_layers + col) * H;
          const auto proj = XenobraneMath::project_residual_full(*member, d, h_ptr, K);
          const std::size_t pt_idx = static_cast<std::size_t>(t) * nT + d;
          std::copy(proj.z_unit.begin(), proj.z_unit.end(), tr.z_proj.begin() + pt_idx * K);
          tr.out_of_brane_ratios[pt_idx] = proj.out_of_brane_ratio;
          oob_sum += static_cast<double>(proj.out_of_brane_ratio);
        }
      }
      tr.mean_out_of_brane =
          n_pts > 0 ? static_cast<float>(oob_sum / static_cast<double>(n_pts)) : -1.0f;
      tr.has_xenobrane = true;
    }

    // 2. Project into this model's distinct single-model Autobrane pack (XBRN v1)
    if (v1_pack && !run_out.ab_col_idx.empty() && H == static_cast<int>(v1_pack->hidden_dim) &&
        tr.num_tokens > 0 && batch.num_layers > 0) {
      const int abK = static_cast<int>(v1_pack->k_dim);
      const int abT = std::min<int>(static_cast<int>(run_out.ab_col_idx.size()),
                                    static_cast<int>(v1_pack->num_taps));
      tr.has_autobrane = true;
      tr.autobrane_pack_path = v1_path.string();
      tr.autobrane_fam_tag = v1_pack->fam_tag;
      tr.autobrane_mode = v1_pack->mode;
      tr.autobrane_concept_count = static_cast<int>(v1_pack->concept_count);
      tr.autobrane_k_dim = abK;
      tr.autobrane_num_taps = abT;
      tr.autobrane_tap_labels.assign(
          v1_pack->tap_labels.begin(),
          v1_pack->tap_labels.begin() +
              std::min<std::size_t>(v1_pack->tap_labels.size(), static_cast<std::size_t>(abT)));
      const std::size_t n_pts = static_cast<std::size_t>(tr.num_tokens) * abT;
      tr.autobrane_z_proj.resize(n_pts * abK);
      tr.autobrane_out_of_brane.resize(n_pts, 0.0f);
      double ab_oob_sum = 0.0;
      for (int t = 0; t < tr.num_tokens; ++t) {
        for (int d = 0; d < abT; ++d) {
          const int col = run_out.ab_col_idx[static_cast<std::size_t>(d)];
          const float* h_ptr =
              batch.data.data() + (static_cast<std::size_t>(t) * batch.num_layers + col) * H;
          const auto proj = XenobraneMath::project_residual_full(*v1_pack, d, h_ptr);
          const std::size_t pt_idx = static_cast<std::size_t>(t) * abT + d;
          std::copy(proj.z_unit.begin(), proj.z_unit.end(),
                    tr.autobrane_z_proj.begin() + pt_idx * abK);
          tr.autobrane_out_of_brane[pt_idx] = proj.out_of_brane_ratio;
          ab_oob_sum += static_cast<double>(proj.out_of_brane_ratio);
        }
      }
      tr.autobrane_mean_oob =
          n_pts > 0 ? static_cast<float>(ab_oob_sum / static_cast<double>(n_pts)) : -1.0f;
    }

    {
      std::lock_guard<std::mutex> lk(mu_);
      flight_cache_[cache_key] = tr;
    }

    prog.state = "done";
    prog.output_text = tr.output_text;
    prog.reasoning_text = tr.reasoning_text;
    prog.finish_reason = tr.finish_reason;
    prog.prompt_tokens = tr.prompt_tokens;
    prog.generated_tokens = tr.generated_tokens;
    prog.prefill_tps = tr.prefill_tps;
    prog.decode_tps = tr.decode_tps;
    prog.elapsed_ms = tr.elapsed_ms;
    prog.has_xenobrane = tr.has_xenobrane;
    prog.has_autobrane = tr.has_autobrane;
    prog.trace_ready = true;
    prog.autobrane_pack_path = tr.autobrane_pack_path;
    prog.autobrane_k_dim = tr.autobrane_k_dim;
    prog.autobrane_num_taps = tr.autobrane_num_taps;
    prog.mean_out_of_brane = tr.mean_out_of_brane;
    prog.autobrane_mean_oob = tr.autobrane_mean_oob;
    emit_prog(prog);
  } catch (const std::exception& ex) {
    tr.elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_start)
                        .count();
    tr.error = ex.what();
    spdlog::error("[XenobraneService] Multi-model flight failed for {}: {}", model_id, tr.error);
    prog.state = "error";
    prog.error = tr.error;
    prog.elapsed_ms = tr.elapsed_ms;
    prog.trace_ready = true;
    emit_prog(prog);
  }

  return tr;
}

MultiModelFlightResult XenobraneService::run_query_flight(const MultiModelFlightReq& req) {
  auto bundle = try_load_bundle(req.bundle_id);
  MultiModelFlightResult res;
  res.bundle_id = bundle ? bundle->bundle_id : req.bundle_id;
  res.prompt = req.prompt;
  res.k_dim = bundle ? static_cast<int>(bundle->k_dim) : 0;

  for (const auto& mid : req.model_ids) {
    res.traces.push_back(run_single_model_flight(req, mid, bundle, nullptr, nullptr));
  }
  return res;
}

std::string XenobraneService::start_flight_job(const MultiModelFlightReq& req) {
  if (req.model_ids.empty()) {
    throw std::invalid_argument("Multi-model flight requires at least one highlighted model");
  }

  auto bundle = try_load_bundle(req.bundle_id);

  std::lock_guard<std::mutex> lk(mu_);
  const std::string jid = "xflight-" + std::to_string(next_job_id_++);
  auto job = std::make_unique<FlightJob>();
  job->status.job_id = jid;
  job->status.bundle_id = bundle ? bundle->bundle_id : req.bundle_id;
  job->status.prompt = req.prompt;
  job->status.k_dim = bundle ? static_cast<int>(bundle->k_dim) : 0;
  job->status.state = "running";
  job->status.progress = 0.0;
  job->status.stage = "Starting multi-model flight across " +
                      std::to_string(req.model_ids.size()) + " model(s)";

  for (const auto& mid : req.model_ids) {
    ModelFlightModelProgress mp;
    mp.model_id = mid;
    mp.theme_hex = theme_for_model(mid);
    if (const auto prof = coord_.model_profile(mid)) {
      mp.display_name = prof->display_name;
    } else {
      mp.display_name = mid;
    }
    if (bundle) {
      for (const auto& mm : bundle->members) {
        if (mm.model_id == mid && !mm.display_name.empty()) {
          mp.display_name = mm.display_name;
          break;
        }
      }
    }
    mp.state = "queued";
    job->status.models.push_back(std::move(mp));
  }

  FlightJob* raw = job.get();
  latest_flight_job_id_ = jid;

  // Run the currently-loaded model first if it's in the highlighted set (avoids an extra swap)
  // while keeping job->status.models strictly in the user's highlighted display order.
  std::vector<std::size_t> exec_order(req.model_ids.size());
  for (std::size_t i = 0; i < exec_order.size(); ++i) exec_order[i] = i;
  const std::string active_now = coord_.active_model_id();
  if (!active_now.empty()) {
    auto it = std::find(req.model_ids.begin(), req.model_ids.end(), active_now);
    if (it != req.model_ids.end() && it != req.model_ids.begin()) {
      const std::size_t active_idx = static_cast<std::size_t>(it - req.model_ids.begin());
      exec_order.erase(exec_order.begin() + static_cast<std::ptrdiff_t>(active_idx));
      exec_order.insert(exec_order.begin(), active_idx);
    }
  }

  job->worker = std::thread([this, raw, req, bundle, exec_order]() {
    const std::size_t total = exec_order.size();
    std::size_t done_count = 0;
    try {
      for (std::size_t step = 0; step < total; ++step) {
        if (raw->cancel.load()) break;
        const std::size_t idx = exec_order[step];
        const std::string& mid = req.model_ids[idx];

        auto on_prog = [&](const ModelFlightModelProgress& mp) {
          std::lock_guard<std::mutex> g(mu_);
          if (idx < raw->status.models.size()) {
            raw->status.models[idx] = mp;
          }
          raw->status.active_model_id = mid;
          double sub = 0.0;
          if (mp.state == "loading") sub = 0.15;
          else if (mp.state == "generating") {
            const int cap = std::max(1, std::clamp(req.max_tokens, 16, 2048));
            sub = 0.20 + 0.65 * std::min(1.0, static_cast<double>(mp.generated_tokens) / cap);
          } else if (mp.state == "extracting") sub = 0.90;
          else if (mp.state == "done" || mp.state == "error") sub = 1.0;

          raw->status.progress =
              std::clamp((static_cast<double>(done_count) + sub) / static_cast<double>(total),
                         0.0, 1.0);
          std::ostringstream stg;
          stg << "(" << (done_count + 1) << "/" << total << ") " << mp.display_name << " · ";
          if (mp.state == "loading") stg << "Loading into VRAM…";
          else if (mp.state == "generating") {
            stg << "Generating (" << mp.generated_tokens << " tok";
            if (mp.decode_tps > 0.1) {
              stg << " · " << static_cast<int>(std::lround(mp.decode_tps)) << " t/s";
            }
            stg << ")";
          } else if (mp.state == "extracting") stg << "Extracting Autobrane & Xenobrane…";
          else if (mp.state == "done") stg << "Done";
          else if (mp.state == "error") stg << "Error: " << mp.error;
          else stg << mp.state;
          raw->status.stage = stg.str();
        };

        auto tr = run_single_model_flight(req, mid, bundle, &raw->cancel, on_prog);
        {
          std::lock_guard<std::mutex> g(mu_);
          raw->traces[mid] = std::move(tr);
          if (idx < raw->status.models.size()) {
            raw->status.models[idx].trace_ready = true;
          }
        }
        ++done_count;
      }

      std::lock_guard<std::mutex> g(mu_);
      raw->status.active_model_id.clear();
      if (raw->cancel.load()) {
        for (auto& m : raw->status.models) {
          if (m.state == "queued") m.state = "cancelled";
        }
        raw->status.state = "cancelled";
        raw->status.stage = "Stopped (" + std::to_string(done_count) + "/" +
                            std::to_string(total) + " completed)";
      } else {
        raw->status.state = "done";
        raw->status.progress = 1.0;
        raw->status.stage = "Completed " + std::to_string(done_count) + "/" +
                            std::to_string(total) + " models";
      }
    } catch (const std::exception& ex) {
      std::lock_guard<std::mutex> g(mu_);
      raw->status.active_model_id.clear();
      raw->status.state = "error";
      raw->status.error = ex.what();
      raw->status.stage = std::string("Error: ") + ex.what();
    }
  });

  flight_jobs_.emplace(jid, std::move(job));
  return jid;
}

std::optional<MultiModelFlightJobStatus> XenobraneService::flight_job_status(
    const std::string& job_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = flight_jobs_.find(job_id);
  if (it == flight_jobs_.end()) return std::nullopt;
  return it->second->status;
}

std::optional<MultiModelFlightJobStatus> XenobraneService::latest_flight_job_status() const {
  std::lock_guard<std::mutex> lk(mu_);
  if (latest_flight_job_id_.empty()) return std::nullopt;
  auto it = flight_jobs_.find(latest_flight_job_id_);
  if (it == flight_jobs_.end()) return std::nullopt;
  return it->second->status;
}

std::optional<ModelFlightTrace> XenobraneService::flight_job_trace(
    const std::string& job_id, const std::string& model_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = flight_jobs_.find(job_id);
  if (it == flight_jobs_.end()) return std::nullopt;
  auto tit = it->second->traces.find(model_id);
  if (tit == it->second->traces.end()) return std::nullopt;
  return tit->second;
}

bool XenobraneService::cancel_flight_job(const std::string& job_id) {
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string target_id = job_id.empty() ? latest_flight_job_id_ : job_id;
    auto it = flight_jobs_.find(target_id);
    if (it != flight_jobs_.end()) {
      it->second->cancel.store(true);
      found = true;
    }
  }
  if (found) {
    coord_.cancel_active_generation();
  }
  return found;
}

PortPinsResult XenobraneService::port_pins(const PortPinsReq& req) {
  PortPinsResult res;
  try {
    auto bundle = load_bundle(req.bundle_id);
    for (const auto& mid : req.target_model_ids) {
      const XenobraneMemberModel* member = nullptr;
      for (const auto& mm : bundle->members) {
        if (mm.model_id == mid) {
          member = &mm;
          break;
        }
      }
      if (!member) continue;

      std::vector<SculptLockSpec> locks;
      locks.reserve(req.pins.size());
      for (const auto& pin : req.pins) {
        locks.push_back(XenobraneMath::lift_pin_to_model(
            *bundle, *member, pin, req.layer_start_override, req.layer_end_override,
            req.refine_exact_on_load));
      }

      const bool is_currently_loaded = (coord_.active_model_id() == mid);
      coord_.set_armed_sculpt_locks(mid, locks, req.apply_if_loaded);

      PortPinsResult::ModelPortSummary sum;
      sum.model_id = mid;
      sum.ported_count = static_cast<int>(locks.size());
      sum.applied_live = is_currently_loaded && req.apply_if_loaded;
      sum.locks = std::move(locks);
      res.targets.push_back(std::move(sum));
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }
  return res;
}

std::shared_ptr<const TapWpkBasis> XenobraneService::resolve_wpk_basis(const std::string& model_key,
                                                                       const ModelInfo& mi) {
  if (mi.hidden_dim <= 0) return nullptr;

  auto build_basis = [&](int H, int num_taps, int K, const std::vector<int32_t>& pack_blocks,
                         const std::vector<std::string>& pack_labels, int preferred_depth,
                         const std::vector<float>& mu_x, const std::vector<float>& w_pk,
                         const std::vector<float>& mu_t) -> std::shared_ptr<const TapWpkBasis> {
    if (H != mi.hidden_dim || num_taps <= 0 || K <= 0) return nullptr;
    const int d = std::clamp(preferred_depth, 0, num_taps - 1);
    const std::size_t mu_x_off = static_cast<std::size_t>(d) * static_cast<std::size_t>(H);
    const std::size_t w_pk_off =
        static_cast<std::size_t>(d) * static_cast<std::size_t>(H) * static_cast<std::size_t>(K);
    const std::size_t mu_t_off = static_cast<std::size_t>(d) * static_cast<std::size_t>(K);
    if (mu_x_off + static_cast<std::size_t>(H) > mu_x.size() ||
        w_pk_off + static_cast<std::size_t>(H) * static_cast<std::size_t>(K) > w_pk.size() ||
        mu_t_off + static_cast<std::size_t>(K) > mu_t.size()) {
      return nullptr;
    }

    const auto resolved_blocks =
        resolve_real_tap_blocks(pack_blocks, pack_labels, mi.default_tap_layers, mi.num_layers);
    const int target_layer = (d < static_cast<int>(resolved_blocks.size()))
                                 ? resolved_blocks[static_cast<std::size_t>(d)]
                                 : d;
    int live_tap_idx = std::clamp(d, 0, std::max(0, static_cast<int>(mi.default_tap_layers.size()) - 1));
    if (!mi.default_tap_layers.empty()) {
      int best_dist = std::abs(mi.default_tap_layers[0] - target_layer);
      live_tap_idx = 0;
      for (int i = 1; i < static_cast<int>(mi.default_tap_layers.size()); ++i) {
        const int dist = std::abs(mi.default_tap_layers[static_cast<std::size_t>(i)] - target_layer);
        if (dist < best_dist) {
          best_dist = dist;
          live_tap_idx = i;
        }
      }
    }

    auto basis = std::make_shared<TapWpkBasis>();
    basis->hidden_dim = H;
    basis->k_dim = K;
    basis->source_tap_index = live_tap_idx;
    basis->source_layer = (!mi.default_tap_layers.empty() &&
                           live_tap_idx < static_cast<int>(mi.default_tap_layers.size()))
                              ? static_cast<int32_t>(mi.default_tap_layers[static_cast<std::size_t>(live_tap_idx)])
                              : static_cast<int32_t>(target_layer);
    basis->mu_x.assign(mu_x.begin() + static_cast<std::ptrdiff_t>(mu_x_off),
                       mu_x.begin() + static_cast<std::ptrdiff_t>(mu_x_off + H));
    basis->mu_t.assign(mu_t.begin() + static_cast<std::ptrdiff_t>(mu_t_off),
                       mu_t.begin() + static_cast<std::ptrdiff_t>(mu_t_off + K));
    // Transpose [H, K] -> [K, H] once so live per-token projection is sequential SIMD dot products.
    basis->w_pk_t.resize(static_cast<std::size_t>(K) * static_cast<std::size_t>(H));
    const float* src = w_pk.data() + w_pk_off;
    for (int i = 0; i < H; ++i) {
      for (int k = 0; k < K; ++k) {
        basis->w_pk_t[static_cast<std::size_t>(k) * static_cast<std::size_t>(H) +
                      static_cast<std::size_t>(i)] =
            src[static_cast<std::size_t>(i) * static_cast<std::size_t>(K) +
                static_cast<std::size_t>(k)];
      }
    }
    return basis;
  };

  // 1. Prefer highest-k_dim XBRN v2 bundle containing this model (e.g. frontier_xenobrane_10k_256d)
  try {
    auto summaries = list_bundles();
    std::sort(summaries.begin(), summaries.end(),
              [](const XenobraneBundleSummary& a, const XenobraneBundleSummary& b) {
                if (a.k_dim != b.k_dim) return a.k_dim > b.k_dim;
                return a.concept_count > b.concept_count;
              });
    for (const auto& s : summaries) {
      const bool has_member =
          std::find(s.member_ids.begin(), s.member_ids.end(), model_key) != s.member_ids.end();
      if (!has_member) continue;
      auto bundle = try_load_bundle(s.bundle_id);
      if (!bundle) continue;
      for (const auto& mm : bundle->members) {
        if (mm.model_id == model_key && mm.hidden_dim == mi.hidden_dim) {
          if (auto b = build_basis(mm.hidden_dim, mm.num_taps, static_cast<int>(bundle->k_dim),
                                   mm.tap_blocks, mm.tap_labels, mm.optimal_tap_index, mm.mu_x,
                                   mm.w_pk, mm.mu_t)) {
            return b;
          }
        }
      }
    }
  } catch (...) {
  }

  // 2. Fallback to single-model XBRN v1 pack if present
  try {
    auto [v1_path, v1_pack] = load_v1_pack_for_model(model_key, "");
    (void)v1_path;
    if (v1_pack && static_cast<int>(v1_pack->hidden_dim) == mi.hidden_dim && v1_pack->num_taps > 0) {
      const int pref_depth = std::max(0, static_cast<int>(v1_pack->num_taps) - 1);
      if (auto b = build_basis(static_cast<int>(v1_pack->hidden_dim),
                               static_cast<int>(v1_pack->num_taps),
                               static_cast<int>(v1_pack->k_dim), v1_pack->tap_blocks,
                               v1_pack->tap_labels, pref_depth, v1_pack->mu_x, v1_pack->w_pk,
                               v1_pack->mu_t)) {
        return b;
      }
    }
  } catch (...) {
  }
  return nullptr;
}

}  // namespace autobrane
