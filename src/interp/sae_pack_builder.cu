#include "interp/sae_pack_builder.h"

#include "autobrane/xenobrane.h"
#include "interp/super_selfie.h"
#include "interp/xenobrane_engine.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace autobrane {
namespace {

using json = nlohmann::json;

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

std::string sanitize_utf8(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  const std::size_t n = s.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      if (c >= 0x20 || c == '\t') out.push_back(static_cast<char>(c));
      ++i;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 && c >= 0xC2) {
      out.push_back(s[i]);
      out.push_back(s[i + 1]);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80) {
      out.push_back(s[i]);
      out.push_back(s[i + 1]);
      out.push_back(s[i + 2]);
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n && c <= 0xF4 &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 3]) & 0xC0) == 0x80) {
      out.push_back(s[i]);
      out.push_back(s[i + 1]);
      out.push_back(s[i + 2]);
      out.push_back(s[i + 3]);
      i += 4;
    } else {
      ++i;
    }
  }
  return out;
}

std::string trim_copy(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string to_lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

bool has_alnum_or_utf8_word(const std::string& s) {
  int good = 0;
  for (unsigned char c : s) {
    if (std::isalnum(c) || c >= 0x80) ++good;
  }
  return good >= 2;
}

std::string utf8_truncate(const std::string& s, std::size_t max_bytes) {
  if (s.size() <= max_bytes) return s;
  std::size_t cut = max_bytes;
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
  return s.substr(0, cut);
}

struct EmpiricalFeatureMeta {
  int feat_id = -1;
  float freq = 0.0f;
  float mean_act = 0.0f;
  std::string input_label;
  std::string top_context;
};

}  // namespace

SaePackBuildResult SaePackBuilder::build_pack(ModelBackend& backend,
                                              const SaePackBuildConfig& cfg,
                                              SaePackProgressCb progress,
                                              std::function<void()> before_math_cb) {
  SaePackBuildResult res;
  const auto t_total0 = std::chrono::steady_clock::now();

  try {
    const auto info = backend.info();
    const int H = cfg.hidden_dim > 0 ? cfg.hidden_dim : info.hidden_dim;
    const int M = cfg.num_features;
    const int dev = std::max(0, cfg.device_id);
    if (M < 64 || H <= 0) {
      throw std::invalid_argument("Invalid num_features or hidden_dim for SAE pack build");
    }
    if (cfg.decoder_f32_path.empty() || !std::filesystem::exists(cfg.decoder_f32_path)) {
      throw std::invalid_argument("SAE decoder file does not exist: " + cfg.decoder_f32_path.string());
    }

    // 1. Load trained SAE decoder matrix W_dec [M, H] FP32 and unit-normalize every row
    std::vector<float> W_dec(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
    {
      std::ifstream ifs(cfg.decoder_f32_path, std::ios::binary);
      if (!ifs) throw std::runtime_error("Failed to open SAE decoder file");
      ifs.read(reinterpret_cast<char*>(W_dec.data()),
               static_cast<std::streamsize>(W_dec.size() * sizeof(float)));
      if (!ifs) {
        throw std::runtime_error("SAE decoder file truncated (expected " +
                                 std::to_string(W_dec.size() * sizeof(float)) + " bytes)");
      }
    }
    for (int i = 0; i < M; ++i) {
      float* row = W_dec.data() + static_cast<std::size_t>(i) * H;
      double sq = 0.0;
      for (int d = 0; d < H; ++d) {
        if (!std::isfinite(row[d])) row[d] = 0.0f;
        sq += static_cast<double>(row[d]) * static_cast<double>(row[d]);
      }
      const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(1e-12, sq)));
      for (int d = 0; d < H; ++d) row[d] *= inv;
    }

    res.num_features = M;
    res.hidden_dim = H;

    // 2. Load optional empirical feature metadata (firing frequency + top activating tokens)
    std::vector<EmpiricalFeatureMeta> fmeta(static_cast<std::size_t>(M));
    for (int i = 0; i < M; ++i) fmeta[static_cast<std::size_t>(i)].feat_id = i;
    if (!cfg.feature_meta_json_path.empty() && std::filesystem::exists(cfg.feature_meta_json_path)) {
      std::ifstream mfs(cfg.feature_meta_json_path);
      if (mfs) {
        const json jmeta = json::parse(mfs);
        if (jmeta.is_array()) {
          const int nm = std::min(M, static_cast<int>(jmeta.size()));
          for (int i = 0; i < nm; ++i) {
            const auto& item = jmeta[static_cast<std::size_t>(i)];
            auto& fm = fmeta[static_cast<std::size_t>(i)];
            fm.feat_id = item.value("id", i);
            fm.freq = item.value("freq", 0.0f);
            fm.mean_act = item.value("mean_act", 0.0f);
            fm.top_context = sanitize_utf8(item.value("top_context", std::string()));
            if (item.contains("top_tokens") && item["top_tokens"].is_array()) {
              std::vector<std::string> clean_toks;
              std::set<std::string> seen_lo;
              for (const auto& t : item["top_tokens"]) {
                if (!t.is_string()) continue;
                const std::string ct = trim_copy(sanitize_utf8(t.get<std::string>()));
                if (!has_alnum_or_utf8_word(ct)) continue;
                const std::string lo = to_lower_ascii(ct);
                if (seen_lo.insert(lo).second) {
                  clean_toks.push_back(ct);
                  if (clean_toks.size() >= 2) break;
                }
              }
              if (clean_toks.size() == 1) {
                fm.input_label = clean_toks[0];
              } else if (clean_toks.size() >= 2) {
                fm.input_label = clean_toks[0] + " · " + clean_toks[1];
              }
            }
          }
        }
      }
    }

    // 3. Batched GPU SuperSelfIE auto-labeling of all M SAE features (two-pass adaptive Native ξ threshold)
    if (progress) progress(0.15, "Auto-labeling " + std::to_string(M) + " SAE concepts on GPU");
    const auto t_lbl0 = std::chrono::steady_clock::now();
    std::vector<ConceptMeta> concepts(static_cast<std::size_t>(M));
    std::vector<std::string> out_labels(static_cast<std::size_t>(M));
    std::vector<float> confidences(static_cast<std::size_t>(M), 0.0f);

    constexpr int kLabelBatch = 256;
    for (int off = 0; off < M; off += kLabelBatch) {
      const int B = std::min(kLabelBatch, M - off);
      SuperSelfIEReq sreq;
      sreq.count = B;
      sreq.hidden_dim = H;
      sreq.mode = SuperSelfIEMode::SimdVocab;
      sreq.top_k = 4;
      sreq.contrastive_alpha = cfg.contrastive_alpha;
      sreq.dedup_cos_thresh = 0.9999f;
      sreq.subtract_batch_mean = (B >= 16);
      sreq.mean_peel_weight = 0.45f;
      sreq.residuals.assign(W_dec.begin() + static_cast<std::size_t>(off) * H,
                            W_dec.begin() + static_cast<std::size_t>(off + B) * H);

      const auto sres = SuperSelfIEEngine::run(backend, sreq, dev);
      for (int b = 0; b < B; ++b) {
        const int idx = off + b;
        if (b < static_cast<int>(sres.positions.size())) {
          out_labels[static_cast<std::size_t>(idx)] =
              trim_copy(sanitize_utf8(sres.positions[static_cast<std::size_t>(b)].label));
          confidences[static_cast<std::size_t>(idx)] =
              sres.positions[static_cast<std::size_t>(b)].confidence;
        }
      }
      if (progress) {
        progress(0.15 + 0.35 * (static_cast<double>(off + B) / static_cast<double>(M)),
                 "Auto-labeled " + std::to_string(off + B) + " / " + std::to_string(M) + " SAE concepts");
      }
    }

    // Adaptive Native Non-Verbal ξ threshold: bottom 22% of vocab confidence (capped by cfg.xi_confidence_thresh)
    // so intermediate-layer SAEs across any vocab size cleanly separate verbal concepts from Native ξ!
    std::vector<float> sorted_conf = confidences;
    std::sort(sorted_conf.begin(), sorted_conf.end());
    const float p22_conf = sorted_conf[static_cast<std::size_t>(std::min(M - 1, (M * 22) / 100))];
    const float eff_xi_thresh = std::min(cfg.xi_confidence_thresh, p22_conf);

    int hidden_xi_cnt = 0;
    int verbal_cnt = 0;
    for (int idx = 0; idx < M; ++idx) {
      const auto& fm = fmeta[static_cast<std::size_t>(idx)];
      const std::string& out_lbl = out_labels[static_cast<std::size_t>(idx)];
      const float conf = confidences[static_cast<std::size_t>(idx)];
      ConceptMeta cm;
      cm.id = idx;

      std::ostringstream tag_ss;
      tag_ss << "SAE";
      if (cfg.sae_layer >= 0) tag_ss << " L" << cfg.sae_layer;
      tag_ss << " F#" << fm.feat_id;
      if (fm.freq > 0.0f) {
        tag_ss << " · freq " << std::fixed << std::setprecision(2) << (fm.freq * 100.0f) << "%";
      }
      const std::string tag = tag_ss.str();

      const bool is_hidden_xi = (out_lbl.empty() || conf < eff_xi_thresh || conf <= 0.0f);
      if (is_hidden_xi) {
        cm.is_xeno = true;
        if (!fm.input_label.empty()) {
          cm.name = "ξ[" + utf8_truncate(fm.input_label, 22) + "]";
        } else if (!out_lbl.empty()) {
          cm.name = "ξ[" + utf8_truncate(out_lbl, 22) + "]";
        } else {
          cm.name = "Native ξ · F" + std::to_string(fm.feat_id);
        }
        cm.full_name = cm.name + " (" + tag +
                       (!out_lbl.empty() ? (" · out: " + out_lbl) : "") + ")";
        ++hidden_xi_cnt;
      } else {
        cm.is_xeno = false;
        // Prefer a crisp single-concept label (best empirical content word if clean, else logit-lens output)
        // while keeping both empirical input trigger and output readout inside full_name & prompt!
        if (!fm.input_label.empty()) {
          const std::string in_short = trim_copy(fm.input_label.substr(0, fm.input_label.find(" · ")));
          const std::string out_short = trim_copy(out_lbl.substr(0, out_lbl.find(" · ")));
          if (out_short.size() >= 3 && has_alnum_or_utf8_word(out_short)) {
            cm.name = utf8_truncate(out_short, 26);
          } else if (in_short.size() >= 3) {
            cm.name = utf8_truncate(in_short, 26);
          } else {
            cm.name = utf8_truncate(out_lbl, 26);
          }
        } else {
          cm.name = utf8_truncate(out_lbl, 26);
        }
        cm.full_name = cm.name + " (" + tag +
                       (!fm.input_label.empty() ? (" · in: " + fm.input_label) : "") +
                       " · out: " + out_lbl + ")";
        ++verbal_cnt;
      }
      cm.prompt = fm.top_context.empty() ? tag : (tag + " | " + utf8_truncate(fm.top_context, 160));
      concepts[static_cast<std::size_t>(idx)] = std::move(cm);
    }
    res.verbal_count = verbal_cnt;
    res.hidden_xi_count = hidden_xi_cnt;
    res.label_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lbl0).count();
    spdlog::info("[SaePackBuilder] Auto-labeled {} SAE concepts ({} verbal, {} Native ξ) in {:.0f} ms",
                 M, verbal_cnt, hidden_xi_cnt, res.label_ms);

    // Backend is no longer needed after SuperSelfIE auto-labeling; if free VRAM on `dev` is tight
    // (< 2.5 GiB, e.g. Tier-5 DeepSeek-V4.1), unload the LLM before FP64 cuSOLVER PCA/Plato's Key!
    if (before_math_cb) {
      before_math_cb();
    } else {
      size_t free_b = 0, total_b = 0;
      if (cudaSetDevice(dev) == cudaSuccess &&
          cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
          free_b < (2560ULL << 20)) {
        spdlog::info(
            "[SaePackBuilder] Free VRAM on GPU {} is {:.2f} GiB (< 2.5 GiB); unloading '{}' before cuSOLVER fit",
            dev, static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0), cfg.model_id);
        backend.unload();
      }
    }

    // 4. Build K-D principal subspace, spherical map, 15-NN layout fidelity, emergent domains
    if (progress) progress(0.55, "Computing 256D SAE manifold, spherical map & emergent domains");
    const auto t_pack0 = std::chrono::steady_clock::now();
    XenobraneMath math(dev);
    const int K = XenobraneMath::resolve_k_dim(cfg.k_dim, M);
    res.k_dim = K;

    float var_cap = 0.0f, eff_rank = 0.0f;
    const auto Z_f64 = math.top_k_pcs(W_dec.data(), M, H, K, &var_cap, &eff_rank);
    res.variance_captured = var_cap;
    res.effective_rank = eff_rank;

    std::vector<float> u_xeno(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    for (int i = 0; i < M; ++i) {
      double sq = 0.0;
      for (int k = 0; k < K; ++k) {
        const double v = Z_f64[static_cast<std::size_t>(i) * K + k];
        sq += v * v;
      }
      const double inv = 1.0 / std::sqrt(std::max(1e-12, sq));
      for (int k = 0; k < K; ++k) {
        u_xeno[static_cast<std::size_t>(i) * K + k] =
            static_cast<float>(Z_f64[static_cast<std::size_t>(i) * K + k] * inv);
      }
    }

    std::vector<float> lon, lat, canopy_h;
    XenobraneMath::compute_spherical_map(u_xeno.data(), M, K, lon, lat, canopy_h);

    std::vector<float> fid15, fid150;
    math.compute_layout_fidelity(u_xeno.data(), M, K, lon.data(), lat.data(), fid15, fid150, 15);
    float mean_f15 = 0.0f, mean_f150 = 0.0f;
    for (float v : fid15) mean_f15 += v;
    for (float v : fid150) mean_f150 += v;
    if (!fid15.empty()) mean_f15 /= static_cast<float>(fid15.size());
    if (!fid150.empty()) mean_f150 /= static_cast<float>(fid150.size());
    res.mean_layout_fidelity = mean_f15;

    // Emergent Spherical K-Means Domains (zero external ontology)
    const int D = std::clamp(cfg.num_domains, 4, 24);
    res.num_domains = D;
    const int k_clust = std::min(K, 32);
    std::vector<float> dom_cen(static_cast<std::size_t>(D) * k_clust, 0.0f);
    for (int d = 0; d < D; ++d) {
      const int seed_i = (d * M) / D;
      std::memcpy(dom_cen.data() + static_cast<std::size_t>(d) * k_clust,
                  u_xeno.data() + static_cast<std::size_t>(seed_i) * K,
                  static_cast<std::size_t>(k_clust) * sizeof(float));
    }
    std::vector<int> assign(static_cast<std::size_t>(M), 0);
    for (int it = 0; it < 14; ++it) {
      for (int i = 0; i < M; ++i) {
        const float* ui = u_xeno.data() + static_cast<std::size_t>(i) * K;
        int best_d = 0;
        float best_s = -2.0f;
        for (int d = 0; d < D; ++d) {
          const float* cd = dom_cen.data() + static_cast<std::size_t>(d) * k_clust;
          float s = 0.0f;
          for (int k = 0; k < k_clust; ++k) s += ui[k] * cd[k];
          if (s > best_s) { best_s = s; best_d = d; }
        }
        assign[static_cast<std::size_t>(i)] = best_d;
      }
      std::fill(dom_cen.begin(), dom_cen.end(), 0.0f);
      for (int i = 0; i < M; ++i) {
        const int d = assign[static_cast<std::size_t>(i)];
        const float* ui = u_xeno.data() + static_cast<std::size_t>(i) * K;
        float* cd = dom_cen.data() + static_cast<std::size_t>(d) * k_clust;
        for (int k = 0; k < k_clust; ++k) cd[k] += ui[k];
      }
      for (int d = 0; d < D; ++d) {
        float* cd = dom_cen.data() + static_cast<std::size_t>(d) * k_clust;
        double sq = 0.0;
        for (int k = 0; k < k_clust; ++k) sq += static_cast<double>(cd[k]) * static_cast<double>(cd[k]);
        const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(1e-12, sq)));
        for (int k = 0; k < k_clust; ++k) cd[k] *= inv;
      }
    }

    static const char* kPalette[16] = {
        "#38BDF8", "#A855F7", "#10B981", "#F59E0B",
        "#F43F5E", "#22D3EE", "#818CF8", "#34D399",
        "#FB923C", "#E879F9", "#60A5FA", "#FBBF24",
        "#2DD4BF", "#F472B6", "#A3E635", "#94A3B8"
    };
    std::vector<DomainMeta> domains(static_cast<std::size_t>(D));
    std::vector<int> dom_cnt(static_cast<std::size_t>(D), 0);
    std::vector<std::vector<std::pair<float, int>>> dom_top(static_cast<std::size_t>(D));
    for (int i = 0; i < M; ++i) {
      const int d = assign[static_cast<std::size_t>(i)];
      concepts[static_cast<std::size_t>(i)].domain_id = d;
      domains[static_cast<std::size_t>(d)].lon += lon[static_cast<std::size_t>(i)];
      domains[static_cast<std::size_t>(d)].lat += lat[static_cast<std::size_t>(i)];
      dom_cnt[static_cast<std::size_t>(d)] += 1;
      if (!concepts[static_cast<std::size_t>(i)].is_xeno) {
        const float score = confidences[static_cast<std::size_t>(i)] +
                            std::min(0.25f, fmeta[static_cast<std::size_t>(i)].freq * 5.0f);
        dom_top[static_cast<std::size_t>(d)].push_back({score, i});
      }
    }
    for (int d = 0; d < D; ++d) {
      domains[static_cast<std::size_t>(d)].color_hex = kPalette[d % 16];
      if (dom_cnt[static_cast<std::size_t>(d)] > 0) {
        domains[static_cast<std::size_t>(d)].lon /= static_cast<float>(dom_cnt[static_cast<std::size_t>(d)]);
        domains[static_cast<std::size_t>(d)].lat /= static_cast<float>(dom_cnt[static_cast<std::size_t>(d)]);
      }
      static const std::set<std::string> kStopWords = {
          "the", "and", "for", "with", "from", "that", "this", "these", "those", "where",
          "when", "what", "which", "there", "their", "they", "them", "have", "has", "had",
          "was", "were", "been", "will", "would", "could", "should", "may", "can", "not",
          "but", "are", "his", "her", "its", "our", "you", "your", "one", "two", "use",
          "also", "more", "much", "most", "some", "such", "into", "onto", "over", "than",
          "then", "now", "all", "any", "each", "other", "only", "very", "just", "about",
          "after", "before", "being", "between", "both", "does", "done", "even", "here",
          "how", "like", "make", "many", "new", "out", "own", "same", "see", "she", "him",
          "well", "who", "why", "way", "through", "under", "while", "without", "within"
      };
      auto& dt = dom_top[static_cast<std::size_t>(d)];
      std::sort(dt.begin(), dt.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::string dname;
      std::set<std::string> used;
      for (const auto& pr : dt) {
        const std::string& nm = concepts[static_cast<std::size_t>(pr.second)].name;
        std::string first_tok = nm;
        const auto arrow = first_tok.find(" → ");
        if (arrow != std::string::npos) first_tok = first_tok.substr(0, arrow);
        const auto dot = first_tok.find(" · ");
        if (dot != std::string::npos) first_tok = first_tok.substr(0, dot);
        first_tok = trim_copy(first_tok);
        const std::string lo = to_lower_ascii(first_tok);
        if (first_tok.size() >= 4 && kStopWords.find(lo) == kStopWords.end() && used.insert(lo).second) {
          if (!dname.empty()) dname += " / ";
          dname += first_tok;
          if (used.size() >= 2) break;
        }
      }
      domains[static_cast<std::size_t>(d)].name =
          dname.empty() ? ("SAE Basin " + std::to_string(d + 1)) : dname;
      res.domain_names.push_back(domains[static_cast<std::size_t>(d)].name);
    }

    // 5. Fit Apex Plato's Key on (W_dec -> Z_sae), plus optional exact per-tap Plato's Keys!
    if (progress) progress(0.75, "Fitting per-layer Plato's Key operators");
    const auto pk_apex = math.fit_platos_key(W_dec.data(), M, H, Z_f64.data(), K, 1e-3);

    std::vector<int32_t> tap_blocks;
    std::vector<std::string> tap_labels;
    if (!cfg.tap_blocks.empty()) {
      for (int lb : cfg.tap_blocks) {
        tap_blocks.push_back(lb);
        tap_labels.push_back("L" + std::to_string(lb) +
                             (lb == info.num_layers - 1 ? " (Final)" : ""));
      }
    } else if (!info.default_tap_layers.empty()) {
      tap_blocks = info.default_tap_layers;
      tap_labels = info.tap_labels;
    } else {
      const int L = std::max(4, info.num_layers);
      tap_blocks = {L / 4, L / 2, (3 * L) / 4, L - 1};
      tap_labels = {"L" + std::to_string(tap_blocks[0]),
                    "L" + std::to_string(tap_blocks[1]),
                    "L" + std::to_string(tap_blocks[2]),
                    "L" + std::to_string(tap_blocks[3]) + " (Final)"};
    }
    const int n_taps = static_cast<int>(tap_blocks.size());
    res.num_taps = n_taps;

    std::vector<PlatosKeyFit> tap_fits(static_cast<std::size_t>(n_taps), pk_apex);

    // Optional multi-layer paired calibration alignment:
    // Project apex calibration tokens through pk_apex -> Z_cal [N_cal, K], then solve exact
    // Plato's Key ridge regression H_cal[t] -> Z_cal for every other cortical tap layer t!
    if (!cfg.calib_layers_bf16_path.empty() &&
        std::filesystem::exists(cfg.calib_layers_bf16_path) &&
        cfg.calib_count >= 512 && cfg.calib_num_taps == n_taps &&
        cfg.apex_tap_index >= 0 && cfg.apex_tap_index < n_taps) {
      const int N_cal = cfg.calib_count;
      const std::size_t total_elems = static_cast<std::size_t>(N_cal) * n_taps * H;
      std::vector<uint16_t> cal_bf16(total_elems);
      std::ifstream cfs(cfg.calib_layers_bf16_path, std::ios::binary);
      if (cfs) {
        cfs.read(reinterpret_cast<char*>(cal_bf16.data()),
                 static_cast<std::streamsize>(total_elems * sizeof(uint16_t)));
      }
      if (cfs) {
        auto extract_tap = [&](int t_idx) -> std::vector<float> {
          std::vector<float> out(static_cast<std::size_t>(N_cal) * H);
          for (int i = 0; i < N_cal; ++i) {
            const uint16_t* src = cal_bf16.data() +
                                  (static_cast<std::size_t>(i) * n_taps + t_idx) * H;
            float* dst = out.data() + static_cast<std::size_t>(i) * H;
            for (int d = 0; d < H; ++d) {
              const float v = bf16_to_f32(src[d]);
              dst[d] = std::isfinite(v) ? v : 0.0f;
            }
          }
          return out;
        };

        // Project apex calibration tokens into the SAE 256D manifold via pk_apex
        const auto H_apex = extract_tap(cfg.apex_tap_index);
        std::vector<double> Z_cal(static_cast<std::size_t>(N_cal) * K, 0.0);
        std::vector<double> xc(static_cast<std::size_t>(H), 0.0);
        for (int i = 0; i < N_cal; ++i) {
          const float* hi = H_apex.data() + static_cast<std::size_t>(i) * H;
          double sq = 0.0;
          for (int d = 0; d < H; ++d) sq += static_cast<double>(hi[d]) * static_cast<double>(hi[d]);
          const double inv = 1.0 / std::sqrt(std::max(1e-12, sq));
          for (int d = 0; d < H; ++d) xc[static_cast<std::size_t>(d)] = hi[d] * inv - pk_apex.mu_x[static_cast<std::size_t>(d)];
          double* zi = Z_cal.data() + static_cast<std::size_t>(i) * K;
          double zsq = 0.0;
          for (int k = 0; k < K; ++k) {
            double acc = -static_cast<double>(pk_apex.mu_t[static_cast<std::size_t>(k)]);
            for (int d = 0; d < H; ++d) {
              acc += xc[d] * static_cast<double>(pk_apex.w_pk[static_cast<std::size_t>(d) * K + k]);
            }
            zi[k] = acc;
            zsq += acc * acc;
          }
          const double zinv = 1.0 / std::sqrt(std::max(1e-12, zsq));
          for (int k = 0; k < K; ++k) zi[k] *= zinv;
        }

        for (int t = 0; t < n_taps; ++t) {
          if (t == cfg.apex_tap_index) {
            tap_fits[static_cast<std::size_t>(t)] = pk_apex;
            continue;
          }
          const auto H_t = extract_tap(t);
          tap_fits[static_cast<std::size_t>(t)] = math.fit_platos_key(H_t.data(), N_cal, H, Z_cal.data(), K, 1e-2);
          spdlog::info("[SaePackBuilder] Fitted tap {} (L{}) Plato's Key on {} paired tokens: cos={:.3f}",
                       t, tap_blocks[static_cast<std::size_t>(t)], N_cal,
                       tap_fits[static_cast<std::size_t>(t)].mean_cos);
        }
        res.multi_layer_aligned = true;
      }
    }

    // 6. Assemble and write XBRN v1 pack
    XbrnV1Pack v1;
    v1.version = 1;
    v1.concept_count = static_cast<uint32_t>(M);
    v1.k_dim = static_cast<uint32_t>(K);
    v1.hidden_dim = static_cast<uint32_t>(H);
    v1.flags = 1u;
    v1.fam_tag = (cfg.display_name.empty() ? info.display_name : cfg.display_name) +
                 " · Native SAE (" + std::to_string(M) + ")";
    {
      std::ostringstream ms;
      ms << "Top-K SAE (k=" << cfg.sae_topk;
      if (cfg.sae_layer >= 0) ms << ", L" << cfg.sae_layer;
      if (cfg.sae_fvu > 0.0f && cfg.sae_fvu < 1.0f) {
        ms << ", R²=" << std::fixed << std::setprecision(1) << ((1.0f - cfg.sae_fvu) * 100.0f) << "%";
      }
      ms << ")";
      v1.mode = ms.str();
    }
    v1.brane_kind = "native_sae";
    v1.tap_blocks = tap_blocks;
    v1.tap_labels = tap_labels;
    v1.num_taps = static_cast<uint32_t>(n_taps);

    v1.probe_cos.resize(static_cast<std::size_t>(n_taps));
    v1.mu_x.resize(static_cast<std::size_t>(n_taps) * H);
    v1.w_pk.resize(static_cast<std::size_t>(n_taps) * H * K);
    v1.mu_t.resize(static_cast<std::size_t>(n_taps) * K);
    for (int t = 0; t < n_taps; ++t) {
      const auto& tf = tap_fits[static_cast<std::size_t>(t)];
      v1.probe_cos[static_cast<std::size_t>(t)] = tf.mean_cos;
      std::memcpy(v1.mu_x.data() + static_cast<std::size_t>(t) * H,
                  tf.mu_x.data(), static_cast<std::size_t>(H) * sizeof(float));
      std::memcpy(v1.w_pk.data() + static_cast<std::size_t>(t) * H * K,
                  tf.w_pk.data(), static_cast<std::size_t>(H) * K * sizeof(float));
      std::memcpy(v1.mu_t.data() + static_cast<std::size_t>(t) * K,
                  tf.mu_t.data(), static_cast<std::size_t>(K) * sizeof(float));
    }
    res.probe_cos = v1.probe_cos;

    v1.lon = std::move(lon);
    v1.lat = std::move(lat);
    v1.canopy_h = std::move(canopy_h);
    v1.u_xeno = std::move(u_xeno);
    v1.domains = std::move(domains);
    v1.concepts = std::move(concepts);
    v1.layout_fidelity = std::move(fid15);
    v1.layout_fidelity_wide = std::move(fid150);
    v1.mean_layout_fidelity = mean_f15;
    v1.mean_layout_fidelity_wide = mean_f150;
    v1.variance_captured = var_cap;
    v1.effective_rank = eff_rank;

    if (!cfg.output_path.empty()) {
      std::filesystem::create_directories(cfg.output_path.parent_path());
      save_xbrn_v1(v1, cfg.output_path);
      res.output_path = cfg.output_path;
    }

    std::vector<int> best_lbl(static_cast<std::size_t>(M));
    std::iota(best_lbl.begin(), best_lbl.end(), 0);
    std::partial_sort(best_lbl.begin(), best_lbl.begin() + std::min(20, M), best_lbl.end(),
                      [&](int a, int b) {
                        const float sa = confidences[static_cast<std::size_t>(a)] +
                                         (v1.concepts[static_cast<std::size_t>(a)].is_xeno ? -1.0f : 0.0f);
                        const float sb = confidences[static_cast<std::size_t>(b)] +
                                         (v1.concepts[static_cast<std::size_t>(b)].is_xeno ? -1.0f : 0.0f);
                        return sa > sb;
                      });
    for (int i = 0; i < std::min(20, M); ++i) {
      res.sample_labels.push_back(v1.concepts[static_cast<std::size_t>(best_lbl[static_cast<std::size_t>(i)])].name);
    }

    res.pack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pack0).count();
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    res.ok = true;
    spdlog::info(
        "[SaePackBuilder] Built {} SAE pack: {} concepts ({} verbal, {} Native ξ), "
        "multi_layer={}, fid15={:.3f}, var={:.1f}%, eff_rank={:.1f} in {:.1f} ms -> {}",
        cfg.model_id, M, verbal_cnt, hidden_xi_cnt, res.multi_layer_aligned,
        mean_f15, var_cap * 100.0f, eff_rank, res.total_ms, res.output_path.string());
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
    spdlog::error("[SaePackBuilder] Failed: {}", res.error);
  }
  return res;
}

}  // namespace autobrane
