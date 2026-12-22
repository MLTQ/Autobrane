#include "serve/xenobrane_service.h"
#include "core/npz_io.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <functional>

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
  if (id == "braid") return "#A78BFA";
  if (id == "cascade") return "#76B900";
  return "#F59E0B";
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
      s.mnn25_matrix = b.mnn25_matrix;
      s.cka_matrix = b.cka_matrix;
      for (const auto& mm : b.members) {
        s.member_ids.push_back(mm.model_id);
        s.member_names.push_back(mm.display_name);
        s.member_themes.push_back(mm.theme_hex);
        s.member_variance_captured.push_back(mm.variance_captured);
        s.member_effective_rank.push_back(mm.effective_rank);
      }
      out.push_back(std::move(s));
    } catch (...) {
    }
  }
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return a.bundle_id < b.bundle_id; });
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
        if (req.max_concepts > 1000) {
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
      std::vector<DomainMeta> domains;
      std::vector<ConceptMeta> concepts;
      load_probe_bank_json(probe_path, req.max_concepts, domains, concepts);
      if (concepts.empty()) throw std::runtime_error("Probe bank contains 0 concepts");

      std::vector<std::string> prompts;
      prompts.reserve(concepts.size());
      for (const auto& c : concepts) prompts.push_back(c.prompt);

      update([&](XenobraneBuildJobStatus& st) {
        st.state = "extracting";
        st.stage = "Extracting concept activations across " +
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
            if (arr.shape.size() == 3 && arr.shape[1] >= static_cast<int64_t>(concepts.size())) {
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
            st.stage = "Swapping VRAM -> " + ma.display_name + " & extracting concepts";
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
          // Transpose [C, T, H] -> [T, C, H]
          const int C = batch.num_items;
          const int T = batch.num_layers;
          const int H = batch.hidden_dim;
          ma.h_layers.resize(static_cast<std::size_t>(T) * C * H);
          for (int c = 0; c < C; ++c) {
            for (int d = 0; d < T; ++d) {
              std::copy_n(batch.data.data() + (static_cast<std::size_t>(c) * T + d) * H, H,
                          ma.h_layers.data() + (static_cast<std::size_t>(d) * C + c) * H);
            }
          }
          // Save reusable native .npz cache
          std::unordered_map<std::string, NpyArray> cache_out;
          cache_out["H_layers"] = NpyArray::from_f32({T, C, H}, ma.h_layers.data());
          cache_out["layers"] = NpyArray::from_strings(ma.tap_labels);
          save_npz_atomic(cache_out, cache_npz, false);

          // For large 10K multi-model builds, release host RAM between models so heavy MoE
          // models (DeepSeek-V4.1, NemoChonk) get maximum MemAvailable during extraction!
          if (spill_caches_during_extract) {
            ma.h_layers.clear();
            ma.h_layers.shrink_to_fit();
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
        const bool want_10k = (req.max_concepts > 1000);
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
      update([&](AutobraneBuildJobStatus& st) {
        st.state = "extracting";
        st.concept_count = C;
        st.progress = 0.02;
        st.stage = "Preparing " + std::to_string(C) + " FHK concepts for " + req.model_id;
      });

      ModelConceptActivations ma;
      ma.model_id = req.model_id;
      ma.theme_hex = theme_for_model(req.model_id);
      if (const auto* prof = coord_.config().find_model(req.model_id)) {
        ma.display_name = prof->display_name;
      } else {
        ma.display_name = req.model_id;
      }

      const auto cache_npz =
          xeno_dir_ / "cache" / (req.model_id + "_" + probe_path.stem().string() + ".npz");
      bool loaded_cache = false;
      if (req.reuse_cached_npz && std::filesystem::exists(cache_npz)) {
        try {
          auto npz = load_npz(cache_npz);
          const auto& arr = npz.count("H_layers") ? npz.at("H_layers") : npz.at("H_depths");
          if (arr.shape.size() == 3 && arr.shape[1] >= static_cast<int64_t>(C)) {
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
        prompts.reserve(static_cast<std::size_t>(C));
        for (const auto& c : concepts) prompts.push_back(c.prompt);

        update([&](AutobraneBuildJobStatus& st) {
          st.progress = 0.04;
          st.stage = "Swapping VRAM -> " + ma.display_name + " & extracting " +
                     std::to_string(C) + " concepts";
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
        ma.h_layers.assign(static_cast<std::size_t>(T) * C * H, 0.0f);
        for (int i = 0; i < C && i < batch.num_items; ++i) {
          for (int d = 0; d < T; ++d) {
            std::copy_n(batch.data.data() + (static_cast<std::size_t>(i) * T + d) * H, H,
                        ma.h_layers.data() + (static_cast<std::size_t>(d) * C + i) * H);
          }
        }

        try {
          std::unordered_map<std::string, NpyArray> cache_out;
          cache_out["H_layers"] = NpyArray::from_f32({T, C, H}, ma.h_layers.data());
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
          prof->autobrane_pack_path.parent_path() == out_path.parent_path()) {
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

MultiModelFlightResult XenobraneService::run_query_flight(const MultiModelFlightReq& req) {
  auto bundle = load_bundle(req.bundle_id);
  MultiModelFlightResult res;
  res.bundle_id = bundle->bundle_id;
  res.prompt = req.prompt;
  res.k_dim = static_cast<int>(bundle->k_dim);

  const std::size_t p_hash = std::hash<std::string>{}(req.prompt);

  for (const auto& mid : req.model_ids) {
    const XenobraneMemberModel* member = nullptr;
    for (const auto& mm : bundle->members) {
      if (mm.model_id == mid) {
        member = &mm;
        break;
      }
    }
    if (!member) continue;

    const std::string cache_key = bundle->bundle_id + "|" + mid + "|" + std::to_string(p_hash);
    if (req.use_cache) {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = flight_cache_.find(cache_key); it != flight_cache_.end()) {
        res.traces.push_back(it->second);
        continue;
      }
    }

    auto batch = coord_.with_model(
        mid, "xenobrane_query_flight", [&](ModelBackend& b, std::atomic<bool>&) {
          ResidualExtractReq er;
          er.prompts = {req.prompt};
          er.layers = member->tap_blocks;
          er.pool = "all_tokens";
          er.readout = "final";
          return b.extract_residuals(er);
        });

    ModelFlightTrace tr;
    tr.model_id = member->model_id;
    tr.display_name = member->display_name;
    tr.theme_hex = member->theme_hex;
    tr.num_tokens = batch.num_items;
    tr.num_taps = std::min(batch.num_layers, member->num_taps);
    tr.tap_labels = member->tap_labels;
    tr.token_texts = batch.token_texts;

    const int K = static_cast<int>(bundle->k_dim);
    const int H = member->hidden_dim;
    const std::size_t n_pts = static_cast<std::size_t>(tr.num_tokens) * tr.num_taps;
    tr.z_proj.resize(n_pts * K);
    tr.out_of_brane_ratios.resize(n_pts, 0.0f);
    double oob_sum = 0.0;
    for (int t = 0; t < tr.num_tokens; ++t) {
      for (int d = 0; d < tr.num_taps; ++d) {
        const float* h_ptr =
            batch.data.data() + (static_cast<std::size_t>(t) * batch.num_layers + d) * H;
        const auto proj = XenobraneMath::project_residual_full(*member, d, h_ptr, K);
        const std::size_t pt_idx = static_cast<std::size_t>(t) * tr.num_taps + d;
        std::copy(proj.z_unit.begin(), proj.z_unit.end(), tr.z_proj.begin() + pt_idx * K);
        tr.out_of_brane_ratios[pt_idx] = proj.out_of_brane_ratio;
        oob_sum += static_cast<double>(proj.out_of_brane_ratio);
      }
    }
    tr.mean_out_of_brane =
        n_pts > 0 ? static_cast<float>(oob_sum / static_cast<double>(n_pts)) : 0.0f;

    {
      std::lock_guard<std::mutex> lk(mu_);
      flight_cache_[cache_key] = tr;
    }
    res.traces.push_back(std::move(tr));
  }
  return res;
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

}  // namespace autobrane
