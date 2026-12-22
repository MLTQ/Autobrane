#include "setup/hf_downloader.h"

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace autobrane {

namespace {

struct CurlGlobalInit {
  CurlGlobalInit() { curl_global_init(CURL_GLOBAL_DEFAULT); }
  ~CurlGlobalInit() { curl_global_cleanup(); }
};

void ensure_curl_init() {
  static CurlGlobalInit guard;
  (void)guard;
}

std::size_t write_string_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* s = static_cast<std::string*>(userdata);
  s->append(ptr, size * nmemb);
  return size * nmemb;
}

struct FileWriteCtx {
  std::ofstream* ofs = nullptr;
  std::size_t written = 0;
  std::atomic<bool>* cancel = nullptr;
};

std::size_t write_file_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* ctx = static_cast<FileWriteCtx*>(userdata);
  if (ctx->cancel && ctx->cancel->load()) return 0;
  const std::size_t n = size * nmemb;
  ctx->ofs->write(ptr, static_cast<std::streamsize>(n));
  if (!ctx->ofs->good()) return 0;
  ctx->written += n;
  return n;
}

struct ProgCtx {
  std::string filename;
  std::size_t base_offset = 0;
  const DownloadProgressCb* cb = nullptr;
  std::atomic<bool>* cancel = nullptr;
};

int xferinfo_cb(void* clientp, curl_off_t dltotal, curl_off_t dlnow, curl_off_t, curl_off_t) {
  auto* ctx = static_cast<ProgCtx*>(clientp);
  if (ctx->cancel && ctx->cancel->load()) return 1;
  if (ctx->cb && *ctx->cb) {
    const auto done = ctx->base_offset + static_cast<std::size_t>(std::max<curl_off_t>(0, dlnow));
    const auto tot = dltotal > 0
                         ? (ctx->base_offset + static_cast<std::size_t>(dltotal))
                         : done;
    (*ctx->cb)(ctx->filename, done, tot);
  }
  return 0;
}

std::string http_get_string(const std::string& url, const std::string& token) {
  ensure_curl_init();
  CURL* curl = curl_easy_init();
  if (!curl) throw std::runtime_error("curl_easy_init failed");

  std::string body;
  curl_slist* hdrs = nullptr;
  hdrs = curl_slist_append(hdrs, "User-Agent: autobrane/0.1");
  if (!token.empty()) {
    hdrs = curl_slist_append(hdrs, ("Authorization: Bearer " + token).c_str());
  }

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_string_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 120L);

  const CURLcode rc = curl_easy_perform(curl);
  long http_code = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(curl);

  if (rc != CURLE_OK) {
    throw std::runtime_error("HTTPS GET failed (" + url + "): " + curl_easy_strerror(rc));
  }
  if (http_code < 200 || http_code >= 300) {
    std::string hint;
    if (http_code == 401 || http_code == 403) {
      hint = " (gated or private repo: accept the repo terms on huggingface.co and set HF_TOKEN or ~/.cache/huggingface/token)";
    }
    throw std::runtime_error("HTTPS GET returned HTTP " + std::to_string(http_code) + " for " + url + hint);
  }
  return body;
}

}  // namespace

std::string HfDownloader::resolve_token(const std::string& explicit_token) {
  if (!explicit_token.empty()) return explicit_token;
  if (const char* env = std::getenv("HF_TOKEN"); env && *env) return env;
  if (const char* env = std::getenv("HUGGING_FACE_HUB_TOKEN"); env && *env) return env;
  if (const char* home = std::getenv("HOME"); home && *home) {
    const auto tok_path = std::filesystem::path(home) / ".cache/huggingface/token";
    if (std::filesystem::exists(tok_path)) {
      std::ifstream ifs(tok_path);
      std::string tok;
      std::getline(ifs, tok);
      while (!tok.empty() && (tok.back() == '\r' || tok.back() == '\n' || tok.back() == ' ')) {
        tok.pop_back();
      }
      return tok;
    }
  }
  return {};
}

HfDownloader::HfDownloader(std::string token) : token_(resolve_token(token)) {}

std::vector<HfRepoFile> HfDownloader::list_repo_files(const std::string& repo_id,
                                                     const std::string& revision) const {
  const std::string url = "https://huggingface.co/api/models/" + repo_id + "/tree/" + revision;
  const std::string raw = http_get_string(url, token_);
  const auto j = nlohmann::json::parse(raw);

  std::vector<HfRepoFile> files;
  if (!j.is_array()) return files;
  for (const auto& item : j) {
    if (item.value("type", "") != "file") continue;
    HfRepoFile f;
    f.path = item.value("path", "");
    f.size_bytes = item.value("size", static_cast<std::size_t>(0));
    if (item.contains("lfs") && item["lfs"].is_object()) {
      f.sha256 = item["lfs"].value("oid", "");
      if (f.size_bytes == 0) f.size_bytes = item["lfs"].value("size", static_cast<std::size_t>(0));
    }
    if (!f.path.empty()) files.push_back(std::move(f));
  }
  return files;
}

void HfDownloader::download_file(const std::string& repo_id, const std::string& remote_path,
                                 const std::filesystem::path& local_path,
                                 const std::string& revision,
                                 const DownloadProgressCb& cb,
                                 std::atomic<bool>& cancel) const {
  ensure_curl_init();
  if (local_path.has_parent_path()) {
    std::filesystem::create_directories(local_path.parent_path());
  }
  const auto part_path = std::filesystem::path(local_path.string() + ".part");
  std::size_t existing = 0;
  if (std::filesystem::exists(part_path)) {
    existing = std::filesystem::file_size(part_path);
  }

  std::ofstream ofs(part_path, std::ios::binary | (existing > 0 ? std::ios::app : std::ios::trunc));
  if (!ofs) throw std::runtime_error("Cannot open download destination: " + part_path.string());

  const std::string url =
      "https://huggingface.co/" + repo_id + "/resolve/" + revision + "/" + remote_path;

  CURL* curl = curl_easy_init();
  if (!curl) throw std::runtime_error("curl_easy_init failed");

  curl_slist* hdrs = nullptr;
  hdrs = curl_slist_append(hdrs, "User-Agent: autobrane/0.1");
  if (!token_.empty()) {
    hdrs = curl_slist_append(hdrs, ("Authorization: Bearer " + token_).c_str());
  }

  FileWriteCtx wctx{&ofs, 0, &cancel};
  ProgCtx pctx{remote_path, existing, &cb, &cancel};

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_file_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &wctx);
  curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, xferinfo_cb);
  curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &pctx);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
  curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
  curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
  if (existing > 0) {
    curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, static_cast<curl_off_t>(existing));
  }

  const CURLcode rc = curl_easy_perform(curl);
  long http_code = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(curl);
  ofs.close();

  if (cancel.load()) throw std::runtime_error("Download cancelled");
  if (rc != CURLE_OK) {
    throw std::runtime_error("Download failed (" + remote_path + "): " + curl_easy_strerror(rc));
  }
  // HTTP 416 means already completely downloaded in .part
  if (http_code != 200 && http_code != 206 && http_code != 416) {
    std::string hint;
    if (http_code == 401 || http_code == 403) {
      hint = " (gated or private repo: accept terms on huggingface.co and set HF_TOKEN or ~/.cache/huggingface/token)";
    }
    throw std::runtime_error("HTTP " + std::to_string(http_code) + " downloading " + remote_path + hint);
  }
  std::filesystem::rename(part_path, local_path);
}

void HfDownloader::download_model_repo(const std::string& repo_id,
                                       const std::filesystem::path& target_dir,
                                       const DownloadProgressCb& cb,
                                       std::atomic<bool>& cancel,
                                       const std::string& revision) const {
  std::filesystem::create_directories(target_dir);

  auto is_needed = [](const std::string& p) -> bool {
    if (p == "config.json" || p == "params.json" || p == "generation_config.json" ||
        p == "adapter_config.json" || p == "adapter_model.safetensors.index.json" ||
        p == "tokenizer.json" || p == "tokenizer_config.json" || p == "tekken.json" ||
        p == "tiktoken.model" || p == "chat_template.jinja" ||
        p == "model.safetensors.index.json" || p == "hf_quant_config.json" ||
        p == "packed_quant_config.json" || p == "README.md") {
      return true;
    }
    return p.size() > 12 && p.substr(p.size() - 12) == ".safetensors";
  };

  std::vector<HfRepoFile> files;
  try {
    for (auto& f : list_repo_files(repo_id, revision)) {
      if (is_needed(f.path)) files.push_back(std::move(f));
    }
  } catch (const std::exception& ex) {
    // Re-throw auth errors immediately instead of hiding gated-repo 401/403 behind a fallback.
    const std::string msg = ex.what();
    if (msg.find("HTTP 401") != std::string::npos || msg.find("HTTP 403") != std::string::npos) {
      throw;
    }
    // Fallback: download config/adapter_config + index/adapter_model directly
    const std::vector<std::string> core_files = {
        "config.json", "adapter_config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "model.safetensors.index.json", "adapter_model.safetensors.index.json"
    };
    for (const auto& cf : core_files) {
      const auto dst = target_dir / cf;
      if (!std::filesystem::exists(dst)) {
        try {
          download_file(repo_id, cf, dst, revision, cb, cancel);
        } catch (...) {
        }
      }
    }
    const auto idx_path = std::filesystem::exists(target_dir / "adapter_model.safetensors.index.json")
                              ? (target_dir / "adapter_model.safetensors.index.json")
                              : (target_dir / "model.safetensors.index.json");
    if (std::filesystem::exists(idx_path)) {
      std::ifstream ifs(idx_path);
      auto j = nlohmann::json::parse(ifs);
      std::vector<std::string> shards;
      for (auto it = j.at("weight_map").begin(); it != j.at("weight_map").end(); ++it) {
        shards.push_back(it.value().get<std::string>());
      }
      std::sort(shards.begin(), shards.end());
      shards.erase(std::unique(shards.begin(), shards.end()), shards.end());
      for (const auto& s : shards) files.push_back(HfRepoFile{s, 0, {}});
    } else if (std::filesystem::exists(target_dir / "adapter_config.json")) {
      files.push_back(HfRepoFile{"adapter_model.safetensors", 0, {}});
    }
  }

  std::size_t total_bytes = 0;
  for (const auto& f : files) total_bytes += f.size_bytes;

  std::size_t completed_bytes = 0;
  for (const auto& f : files) {
    if (cancel.load()) throw std::runtime_error("Download cancelled");
    const auto dst = target_dir / f.path;
    if (std::filesystem::exists(dst) &&
        (f.size_bytes == 0 || std::filesystem::file_size(dst) == f.size_bytes)) {
      completed_bytes += f.size_bytes;
      if (cb) cb(f.path, completed_bytes, std::max(total_bytes, completed_bytes));
      continue;
    }
    auto wrapped_cb = [&](const std::string& fn, std::size_t fdone, std::size_t ftot) {
      if (cb) {
        const std::size_t agg_done = completed_bytes + fdone;
        const std::size_t agg_tot = std::max(total_bytes, completed_bytes + ftot);
        cb(fn, agg_done, agg_tot);
      }
    };
    download_file(repo_id, f.path, dst, revision, wrapped_cb, cancel);
    completed_bytes += f.size_bytes > 0 ? f.size_bytes : std::filesystem::file_size(dst);
  }
}

}  // namespace autobrane
