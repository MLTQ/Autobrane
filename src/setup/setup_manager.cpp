#include "setup/setup_manager.h"
#include "core/safetensors.h"
#include "setup/hf_downloader.h"
#include "setup/nvfp4_packer.h"

#include <spdlog/spdlog.h>

namespace autobrane {

SetupManager::SetupManager(HardwareInventory hw) : hw_(std::move(hw)) {}

SetupManager::~SetupManager() {
  std::vector<std::thread> to_join;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [_, j] : jobs_) {
      j->cancel.store(true);
      if (j->worker.joinable()) to_join.push_back(std::move(j->worker));
    }
  }
  for (auto& t : to_join) t.join();
}

std::string SetupManager::start_prepare(const SetupPrepareReq& req) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string id = "setup-" + std::to_string(next_id_++);
  auto job = std::make_unique<Job>();
  job->status.job_id = id;
  job->status.model_key = req.model_key;
  job->status.state = "pending";
  job->status.stage = "Queued";
  job->status.output_dir = req.target_dir;

  Job* raw_job = job.get();
  const int dev_id = req.primary_gpu >= 0 ? req.primary_gpu : hw_.primary_device;

  job->worker = std::thread([this, raw_job, req, dev_id]() {
    auto update = [&](auto fn) {
      std::lock_guard<std::mutex> g(mu_);
      fn(raw_job->status);
    };
    try {
      if (req.download_from_hf && !req.hf_repo_id.empty()) {
        update([&](SetupJobStatus& st) {
          st.state = "downloading";
          st.stage = "Fetching " + req.hf_repo_id + " from HuggingFace";
        });
        HfDownloader dl(req.hf_token);
        dl.download_model_repo(
            req.hf_repo_id, req.target_dir,
            [&](const std::string& fn, std::size_t done, std::size_t tot) {
              update([&](SetupJobStatus& st) {
                st.stage = "Downloading " + fn;
                st.bytes_done = done;
                st.bytes_total = tot;
                const double frac = tot > 0 ? static_cast<double>(done) / static_cast<double>(tot) : 0.0;
                st.progress = req.build_nvfp4_pack ? (0.70 * frac) : frac;
              });
            },
            raw_job->cancel);
      }

      if (req.build_nvfp4_pack) {
        if (dev_id < 0) {
          throw std::runtime_error("No CUDA GPU available for NVFP4 expert packing");
        }
        update([&](SetupJobStatus& st) {
          st.state = "packing";
          st.stage = "Quantizing routed MoE experts to NVFP4 on GPU";
          st.progress = req.download_from_hf ? 0.70 : 0.0;
        });
        const auto pack_path = req.target_dir / "experts_nvfp4.safetensors";
        auto pred = [](const std::string& name) {
          // Matches Nemotron-H / Qwen / DeepSeek routed MoE expert weights
          return name.find(".experts.") != std::string::npos &&
                 name.find("shared_experts") == std::string::npos &&
                 name.find(".weight") != std::string::npos;
        };
        const auto stats = pack_bf16_tensors_to_nvfp4(
            req.target_dir, pack_path, dev_id, pred,
            [&](int done, int tot, const std::string& tname) {
              update([&](SetupJobStatus& st) {
                st.tensors_packed = done;
                st.tensors_total = tot;
                st.stage = "Packing " + tname;
                const double base = req.download_from_hf ? 0.70 : 0.0;
                const double span = req.download_from_hf ? 0.30 : 1.0;
                st.progress = base + span * (tot > 0 ? static_cast<double>(done) / tot : 1.0);
              });
            },
            raw_job->cancel);
        update([&](SetupJobStatus& st) {
          st.expert_pack_path = pack_path;
          st.tensors_packed = stats.tensors_packed;
        });
        if (!req.keep_bf16_shards && stats.tensors_packed > 0 && std::filesystem::exists(pack_path)) {
          // Only remove shard files that contain exclusively packed routed-expert tensors,
          // preserving every shard holding spine, embedding, norm, or LM-head weights.
          std::error_code ec;
          for (const auto& ent : std::filesystem::directory_iterator(req.target_dir, ec)) {
            if (!ent.is_regular_file()) continue;
            const auto p = ent.path();
            if (p.extension() != ".safetensors" || p.filename() == pack_path.filename()) continue;
            try {
              const auto sf = SafetensorsFile::open(p);
              if (sf.tensors().empty()) continue;
              bool all_packed = true;
              for (const auto& [tname, tinfo] : sf.tensors()) {
                if (tinfo.dtype != "BF16" || tinfo.shape.size() != 2 || !pred(tname)) {
                  all_packed = false;
                  break;
                }
              }
              if (all_packed) {
                std::filesystem::remove(p, ec);
                spdlog::info("Reclaimed pure-expert BF16 shard {}", p.filename().string());
              }
            } catch (...) {
            }
          }
        }
      }

      if (req.on_complete) {
        try {
          req.on_complete(req.target_dir);
        } catch (const std::exception& cb_ex) {
          spdlog::warn("Setup job {} on_complete hook error: {}", raw_job->status.job_id, cb_ex.what());
        }
      }

      update([&](SetupJobStatus& st) {
        st.state = "done";
        st.progress = 1.0;
        st.stage = "Ready";
      });
    } catch (const std::exception& ex) {
      spdlog::error("Setup job {} failed: {}", raw_job->status.job_id, ex.what());
      update([&](SetupJobStatus& st) {
        st.state = raw_job->cancel.load() ? "cancelled" : "error";
        st.error = ex.what();
        st.stage = st.state;
      });
    }
  });

  jobs_.emplace(id, std::move(job));
  return id;
}

bool SetupManager::cancel_job(const std::string& job_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = jobs_.find(job_id);
  if (it == jobs_.end()) return false;
  it->second->cancel.store(true);
  return true;
}

SetupJobStatus SetupManager::job_status(const std::string& job_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = jobs_.find(job_id);
  if (it == jobs_.end()) return SetupJobStatus{};
  return it->second->status;
}

std::vector<SetupJobStatus> SetupManager::list_jobs() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<SetupJobStatus> out;
  out.reserve(jobs_.size());
  for (const auto& [_, j] : jobs_) out.push_back(j->status);
  return out;
}

}  // namespace autobrane
