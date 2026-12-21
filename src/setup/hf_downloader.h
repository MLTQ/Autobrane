#pragma once

#include "autobrane/setup.h"

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace autobrane {

using DownloadProgressCb = std::function<void(const std::string& filename,
                                              std::size_t bytes_done,
                                              std::size_t bytes_total)>;

class HfDownloader {
 public:
  explicit HfDownloader(std::string token = {});

  // Lists repository files via HuggingFace tree API (falls back to index.json resolution).
  std::vector<HfRepoFile> list_repo_files(const std::string& repo_id,
                                          const std::string& revision = "main") const;

  // Downloads a single file with HTTP Range resume & atomic rename.
  void download_file(const std::string& repo_id, const std::string& remote_path,
                     const std::filesystem::path& local_path,
                     const std::string& revision,
                     const DownloadProgressCb& cb,
                     std::atomic<bool>& cancel) const;

  // Downloads all essential config, tokenizer, and safetensors files of a HuggingFace repo.
  void download_model_repo(const std::string& repo_id,
                           const std::filesystem::path& target_dir,
                           const DownloadProgressCb& cb,
                           std::atomic<bool>& cancel,
                           const std::string& revision = "main") const;

  static std::string resolve_token(const std::string& explicit_token = {});

 private:
  std::string token_;
};

}  // namespace autobrane
