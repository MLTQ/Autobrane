#pragma once

#include "autobrane/hardware.h"
#include "autobrane/setup.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace autobrane {

class SetupManager {
 public:
  explicit SetupManager(HardwareInventory hw);
  ~SetupManager();

  // Starts an asynchronous first-time download + optional GPU NVFP4 expert pack job.
  std::string start_prepare(const SetupPrepareReq& req);
  bool cancel_job(const std::string& job_id);
  SetupJobStatus job_status(const std::string& job_id) const;
  std::vector<SetupJobStatus> list_jobs() const;

 private:
  struct Job {
    SetupJobStatus status;
    std::atomic<bool> cancel{false};
    std::thread worker;
  };

  HardwareInventory hw_;
  mutable std::mutex mu_;
  std::map<std::string, std::unique_ptr<Job>> jobs_;
  uint64_t next_id_ = 1;
};

}  // namespace autobrane
