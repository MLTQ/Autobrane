#include "serve/causal_lens_service.h"

#include "interp/rs_lens_pack.h"
#include "interp/xenobrane_engine.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace autobrane {

namespace {

using json = nlohmann::json;

double dot_f32(const float* a, const float* b, int n) noexcept {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  return s;
}

double norm_f32(const float* a, int n) noexcept {
  return std::sqrt(std::max(0.0, dot_f32(a, a, n)));
}

double rms_f32(const float* a, int n) noexcept {
  if (n <= 0) return 0.0;
  return std::sqrt(std::max(0.0, dot_f32(a, a, n)) / static_cast<double>(n));
}

bool normalize_unit(std::vector<float>& v) noexcept {
  const double n = norm_f32(v.data(), static_cast<int>(v.size()));
  if (n < 1e-10 || !std::isfinite(n)) return false;
  const float inv = static_cast<float>(1.0 / n);
  for (float& x : v) x *= inv;
  return true;
}

std::string to_lower_trimmed(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  std::string out;
  out.reserve(b - a);
  for (std::size_t i = a; i < b; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
  }
  return out;
}

std::string sanitize_utf8(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  const std::size_t n = s.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      out.push_back(static_cast<char>(c));
      ++i;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 && c >= 0xC2) {
      out.append(s, i, 2);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
               !(c == 0xE0 && static_cast<unsigned char>(s[i + 1]) < 0xA0) &&
               !(c == 0xED && static_cast<unsigned char>(s[i + 1]) >= 0xA0)) {
      out.append(s, i, 3);
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 3]) & 0xC0) == 0x80 &&
               c <= 0xF4 &&
               !(c == 0xF0 && static_cast<unsigned char>(s[i + 1]) < 0x90) &&
               !(c == 0xF4 && static_cast<unsigned char>(s[i + 1]) >= 0x90)) {
      out.append(s, i, 4);
      i += 4;
    } else {
      out.append("\xEF\xBF\xBD");
      ++i;
    }
  }
  return out;
}

bool is_meaningful_word_token(const std::string& tok) {
  const std::string t = to_lower_trimmed(sanitize_utf8(tok));
  if (t.empty()) return false;
  if (t.size() == 1 && static_cast<unsigned char>(t[0]) < 0x80) return false;
  if (t.size() >= 2 && t[0] == '<' && (t[1] == '|' || t.back() == '>')) return false;
  if (t == "[think]" || t == "[/think]") return false;
  if (t.find("\xEF\xBF\xBD") != std::string::npos) return false;
  static const std::unordered_set<std::string> kStopWords = {
      "the", "an", "of", "to", "in", "is", "are", "was", "were", "be", "been", "being",
      "by", "for", "as", "at", "on", "or", "and", "with", "that", "this", "these", "those",
      "from", "it", "its", "not", "but", "if", "so", "no", "into", "out", "up", "over",
      "under", "also", "just", "very", "than", "then", "there", "here", "have", "has", "had",
      "will", "would", "can", "could", "may", "might", "do", "does", "did", "what", "which",
      "who", "whom", "whose", "when", "where", "why", "how", "all", "any", "both", "each",
      "more", "most", "some", "such", "only", "same", "other", "my", "your", "his", "her",
      "our", "their", "they", "them", "we", "us", "you", "he", "she", "him", "about", "after",
      "before", "between", "through", "during", "without", "within", "along", "across",
  };
  if (kStopWords.count(t) > 0) return false;
  int alnum_cnt = 0;
  for (unsigned char c : t) {
    if (std::isalnum(c) || c >= 0x80) ++alnum_cnt;
  }
  return alnum_cnt >= 2;
}

std::vector<float> softmax_vec(const float* logits, int V) {
  std::vector<float> p(static_cast<std::size_t>(std::max(0, V)), 0.0f);
  if (V <= 0 || !logits) return p;
  float mx = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < V; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > mx) mx = logits[i];
  }
  if (!std::isfinite(mx)) return p;
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float v = std::isfinite(logits[i]) ? std::exp(std::clamp(logits[i] - mx, -80.0f, 0.0f)) : 0.0f;
    p[static_cast<std::size_t>(i)] = v;
    sum += static_cast<double>(v);
  }
  const float inv = static_cast<float>(1.0 / std::max(sum, 1e-30));
  for (float& x : p) x *= inv;
  return p;
}

float log_prob_of(const float* logits, int V, int32_t target_id) {
  if (!logits || V <= 0 || target_id < 0 || target_id >= V) return -20.0f;
  float mx = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < V; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > mx) mx = logits[i];
  }
  if (!std::isfinite(mx)) return -20.0f;
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    if (std::isfinite(logits[i])) {
      sum += std::exp(static_cast<double>(std::clamp(logits[i] - mx, -80.0f, 0.0f)));
    }
  }
  const double lse = static_cast<double>(mx) + std::log(std::max(sum, 1e-30));
  return static_cast<float>(static_cast<double>(logits[target_id]) - lse);
}

std::vector<std::pair<int32_t, float>> topk_indices(const float* vals, int V, int k) {
  std::vector<std::pair<int32_t, float>> out;
  if (!vals || V <= 0 || k <= 0) return out;
  const int kk = std::min(k, V);
  std::vector<int32_t> idx(static_cast<std::size_t>(V));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int32_t a, int32_t b) {
    const float va = std::isfinite(vals[a]) ? vals[a] : -1e30f;
    const float vb = std::isfinite(vals[b]) ? vals[b] : -1e30f;
    return va > vb;
  });
  out.reserve(static_cast<std::size_t>(kk));
  for (int i = 0; i < kk; ++i) {
    const int32_t id = idx[static_cast<std::size_t>(i)];
    out.emplace_back(id, vals[id]);
  }
  return out;
}

uint64_t fnv1a_64(const std::string& s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

std::vector<float> make_orthogonal_random_unit(const std::vector<float>& ref_unit, uint64_t seed) {
  const int H = static_cast<int>(ref_unit.size());
  std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> r(static_cast<std::size_t>(H), 0.0f);
  for (float& x : r) x = nd(rng);
  const float proj = static_cast<float>(dot_f32(r.data(), ref_unit.data(), H));
  for (int i = 0; i < H; ++i) r[static_cast<std::size_t>(i)] -= proj * ref_unit[static_cast<std::size_t>(i)];
  if (!normalize_unit(r)) {
    r.assign(static_cast<std::size_t>(H), 0.0f);
    if (H > 0) r[0] = 1.0f;
  }
  return r;
}

int closest_tap_idx(const XenobraneMemberModel& mm, int layer) {
  if (mm.num_taps <= 1 || mm.tap_blocks.empty()) return 0;
  int best = 0;
  int best_d = std::abs(mm.tap_blocks[0] - layer);
  for (int i = 1; i < static_cast<int>(mm.tap_blocks.size()) && i < mm.num_taps; ++i) {
    const int d = std::abs(mm.tap_blocks[static_cast<std::size_t>(i)] - layer);
    if (d < best_d) {
      best_d = d;
      best = i;
    }
  }
  return std::clamp(best, 0, std::max(0, mm.num_taps - 1));
}

// Decomposes `vec` in R^H into 256D Brane component `brane_out` + exact complement `oob_out = vec - brane_out`.
// Guarantees `brane_out + oob_out === vec` identically.
bool decompose_brane_vector(const XbrnV2Bundle& bundle, const XenobraneMemberModel& mm, int layer,
                            const float* vec, std::vector<float>& brane_out,
                            std::vector<float>& oob_out, float& brane_energy_frac_out) {
  const int H = mm.hidden_dim;
  const int K = static_cast<int>(bundle.k_dim);
  if (H <= 0 || K <= 0 || !vec) return false;
  const int d = closest_tap_idx(mm, layer);
  const std::size_t need_wpk =
      static_cast<std::size_t>(d + 1) * static_cast<std::size_t>(H) * static_cast<std::size_t>(K);
  const std::size_t need_pinv =
      static_cast<std::size_t>(d + 1) * static_cast<std::size_t>(K) * static_cast<std::size_t>(H);
  if (mm.w_pk.size() < need_wpk || mm.w_pk_pinv.size() < need_pinv) return false;

  const float* w_pk = mm.w_pk.data() + static_cast<std::size_t>(d) * H * K;
  const float* w_pinv = mm.w_pk_pinv.data() + static_cast<std::size_t>(d) * K * H;

  std::vector<float> z(static_cast<std::size_t>(K), 0.0f);
  for (int i = 0; i < H; ++i) {
    const float v = vec[i];
    const float* row = w_pk + static_cast<std::size_t>(i) * K;
    for (int k = 0; k < K; ++k) z[static_cast<std::size_t>(k)] += v * row[k];
  }

  brane_out.assign(static_cast<std::size_t>(H), 0.0f);
  for (int k = 0; k < K; ++k) {
    const float zk = z[static_cast<std::size_t>(k)];
    const float* row = w_pinv + static_cast<std::size_t>(k) * H;
    for (int i = 0; i < H; ++i) brane_out[static_cast<std::size_t>(i)] += zk * row[i];
  }

  oob_out.resize(static_cast<std::size_t>(H));
  double total_sq = 0.0;
  double brane_sq = 0.0;
  double dot_vb = 0.0;
  for (int i = 0; i < H; ++i) {
    const float v = vec[i];
    const float b = brane_out[static_cast<std::size_t>(i)];
    oob_out[static_cast<std::size_t>(i)] = v - b;
    total_sq += static_cast<double>(v) * v;
    brane_sq += static_cast<double>(b) * b;
    dot_vb += static_cast<double>(v) * b;
  }
  if (total_sq > 1e-12) {
    // Use exact energy share explained by brane_out clamped to [0, 1].
    const double frac = (dot_vb > 0.0) ? (brane_sq / total_sq) : 0.0;
    brane_energy_frac_out = static_cast<float>(std::clamp(frac, 0.0, 1.0));
  } else {
    brane_energy_frac_out = 0.0f;
  }
  return true;
}

// Projects a residual vector `h` into the 256D Brane z-space (matching AutobraneFlightItem math).
bool project_residual_to_brane_z(const XbrnV2Bundle& bundle, const XenobraneMemberModel& mm,
                                 int layer, const float* h, bool center_with_mu,
                                 std::vector<float>& z_unit_out) {
  const int H = mm.hidden_dim;
  const int K = static_cast<int>(bundle.k_dim);
  if (H <= 0 || K <= 0 || !h) return false;
  const int d = closest_tap_idx(mm, layer);
  const std::size_t need_wpk =
      static_cast<std::size_t>(d + 1) * static_cast<std::size_t>(H) * static_cast<std::size_t>(K);
  if (mm.w_pk.size() < need_wpk) return false;

  const double hn = norm_f32(h, H);
  if (hn < 1e-10) return false;
  const float inv_h = static_cast<float>(1.0 / hn);

  const float* mu_x =
      (center_with_mu && mm.mu_x.size() >= static_cast<std::size_t>(d + 1) * H)
          ? (mm.mu_x.data() + static_cast<std::size_t>(d) * H)
          : nullptr;
  const float* mu_t =
      (center_with_mu && mm.mu_t.size() >= static_cast<std::size_t>(d + 1) * K)
          ? (mm.mu_t.data() + static_cast<std::size_t>(d) * K)
          : nullptr;
  const float* w_pk = mm.w_pk.data() + static_cast<std::size_t>(d) * H * K;

  z_unit_out.assign(static_cast<std::size_t>(K), 0.0f);
  for (int i = 0; i < H; ++i) {
    const float x = h[i] * inv_h - (mu_x ? mu_x[i] : 0.0f);
    const float* row = w_pk + static_cast<std::size_t>(i) * K;
    for (int k = 0; k < K; ++k) z_unit_out[static_cast<std::size_t>(k)] += x * row[k];
  }
  if (mu_t) {
    for (int k = 0; k < K; ++k) z_unit_out[static_cast<std::size_t>(k)] += mu_t[k];
  }
  return normalize_unit(z_unit_out);
}

// Maps unit z in R^K onto exact 2.5D (lon, lat) coordinates + top concept name on the Autobrane!
void map_z_to_brane_coords(const XbrnV2Bundle& bundle, const std::vector<float>& z_unit,
                           float& lon_out, float& lat_out, std::string& top_name_out,
                           float& top_cos_out) {
  const int C = static_cast<int>(bundle.concepts.size());
  const int K = static_cast<int>(bundle.k_dim);
  lon_out = 0.0f;
  lat_out = 0.0f;
  top_name_out.clear();
  top_cos_out = 0.0f;
  if (C <= 0 || K <= 0 || static_cast<int>(z_unit.size()) < K ||
      bundle.u_xeno.size() < static_cast<std::size_t>(C) * K ||
      bundle.lon.size() < static_cast<std::size_t>(C) ||
      bundle.lat.size() < static_cast<std::size_t>(C)) {
    return;
  }
  const int n_top = std::min(12, C);
  int top_idx[12]{};
  float top_val[12];
  for (int m = 0; m < n_top; ++m) top_val[m] = -9.0f;

  for (int c = 0; c < C; ++c) {
    const float* u = bundle.u_xeno.data() + static_cast<std::size_t>(c) * K;
    const float dot = static_cast<float>(dot_f32(u, z_unit.data(), K));
    if (dot > top_val[n_top - 1]) {
      int p = n_top - 1;
      while (p > 0 && dot > top_val[p - 1]) {
        top_val[p] = top_val[p - 1];
        top_idx[p] = top_idx[p - 1];
        --p;
      }
      top_val[p] = dot;
      top_idx[p] = c;
    }
  }

  top_name_out = bundle.concepts[static_cast<std::size_t>(top_idx[0])].name;
  top_cos_out = top_val[0];

  constexpr float kPi = 3.14159265358979323846f;
  float sx = 0.0f, sy = 0.0f, sz = 0.0f;
  for (int m = 0; m < n_top; ++m) {
    const float w = std::exp((top_val[m] - top_val[0]) * 10.0f);
    const int id = top_idx[m];
    const float lon = bundle.lon[static_cast<std::size_t>(id)] * kPi;
    const float lat = bundle.lat[static_cast<std::size_t>(id)] * (0.5f * kPi);
    const float cl = std::cos(lat);
    sx += w * cl * std::cos(lon);
    sy += w * std::sin(lat);
    sz += w * cl * std::sin(lon);
  }
  const float inv = 1.0f / std::max(1e-8f, std::sqrt(sx * sx + sy * sy + sz * sz));
  sx *= inv;
  sy *= inv;
  sz *= inv;
  lon_out = std::atan2(sz, sx) / kPi;
  lat_out = std::asin(std::clamp(sy, -1.0f, 1.0f)) / (0.5f * kPi);
}

// Compute top risen & fallen Brane concepts for a causal difference vector (donor - receiver).
void top_brane_diff_concepts(const XbrnV2Bundle& bundle, const XenobraneMemberModel& mm, int layer,
                             const float* h_donor, const float* h_recv, int k_top,
                             std::vector<SwapBraneConceptDelta>& risen_out,
                             std::vector<SwapBraneConceptDelta>& fallen_out) {
  risen_out.clear();
  fallen_out.clear();
  std::vector<float> z_d, z_r;
  if (!project_residual_to_brane_z(bundle, mm, layer, h_donor, true, z_d) ||
      !project_residual_to_brane_z(bundle, mm, layer, h_recv, true, z_r)) {
    return;
  }
  const int C = static_cast<int>(bundle.concepts.size());
  const int K = static_cast<int>(bundle.k_dim);
  if (C <= 0 || K <= 0 || bundle.u_xeno.size() < static_cast<std::size_t>(C) * K) return;

  std::vector<float> dz(static_cast<std::size_t>(K));
  for (int k = 0; k < K; ++k) dz[static_cast<std::size_t>(k)] = z_d[k] - z_r[k];

  std::vector<std::pair<float, int>> scores;
  scores.reserve(static_cast<std::size_t>(C));
  for (int c = 0; c < C; ++c) {
    const float* u = bundle.u_xeno.data() + static_cast<std::size_t>(c) * K;
    scores.emplace_back(static_cast<float>(dot_f32(u, dz.data(), K)), c);
  }
  const int kk = std::min(k_top, C);
  std::partial_sort(scores.begin(), scores.begin() + kk, scores.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  for (int i = 0; i < kk; ++i) {
    const int cid = scores[static_cast<std::size_t>(i)].second;
    SwapBraneConceptDelta d;
    d.concept_id = cid;
    d.name = bundle.concepts[static_cast<std::size_t>(cid)].name;
    d.delta_cos = scores[static_cast<std::size_t>(i)].first;
    if (cid < static_cast<int>(bundle.lon.size())) d.lon = bundle.lon[static_cast<std::size_t>(cid)];
    if (cid < static_cast<int>(bundle.lat.size())) d.lat = bundle.lat[static_cast<std::size_t>(cid)];
    risen_out.push_back(std::move(d));
  }
  std::partial_sort(scores.begin(), scores.begin() + kk, scores.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
  for (int i = 0; i < kk; ++i) {
    const int cid = scores[static_cast<std::size_t>(i)].second;
    SwapBraneConceptDelta d;
    d.concept_id = cid;
    d.name = bundle.concepts[static_cast<std::size_t>(cid)].name;
    d.delta_cos = scores[static_cast<std::size_t>(i)].first;
    if (cid < static_cast<int>(bundle.lon.size())) d.lon = bundle.lon[static_cast<std::size_t>(cid)];
    if (cid < static_cast<int>(bundle.lat.size())) d.lat = bundle.lat[static_cast<std::size_t>(cid)];
    fallen_out.push_back(std::move(d));
  }
}

std::vector<int> build_sampled_layers(int L, int stride_req) {
  std::vector<int> out;
  if (L <= 0) return out;
  const int stride = (stride_req > 0) ? stride_req : std::max(1, L / 11);
  for (int l = 0; l < L; l += stride) out.push_back(l);
  if (out.empty() || out.back() != L - 1) out.push_back(L - 1);
  return out;
}

}  // namespace

CausalLensService::CausalLensService(VRAMCoordinator& coord, XenobraneService& xeno,
                                     ConceptLibraryService& concepts)
    : coord_(coord), xeno_(xeno), concepts_(concepts) {}

CausalLensService::BraneHandle CausalLensService::find_best_brane(
    const std::string& model_id, const std::string& preferred_bundle_id) const {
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

// ── 1. Swap / Interchange Activation Patching ─────────────────────────────────────────────────────

SwapPatchResult CausalLensService::run_swap(const SwapPatchReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  SwapPatchResult res;
  res.model_id = req.model_id;
  res.direction = (req.direction == "receiver_to_donor") ? "receiver_to_donor" : "donor_to_receiver";
  res.subspace_mode = (req.subspace_mode == "brane_only" || req.subspace_mode == "oob_only")
                          ? req.subspace_mode
                          : "full";

  if (req.donor_prompt.empty() || req.receiver_prompt.empty()) {
    res.ok = false;
    res.error = "donor_prompt and receiver_prompt are required";
    return res;
  }

  const BraneHandle brane = find_best_brane(req.model_id, req.bundle_id);
  res.has_brane = (brane.bundle != nullptr && brane.member != nullptr);
  res.brane_k_dim = res.has_brane ? static_cast<int>(brane.bundle->k_dim) : 0;

  try {
    coord_.with_model(req.model_id, "lens_swap", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0) ? mi.num_layers : 12;
      const int H = mi.hidden_dim;
      const std::vector<int> layers = build_sampled_layers(L, req.layer_stride);
      const int nL = static_cast<int>(layers.size());
      res.layers = layers;

      // 1. Extract all-token residuals for both prompts across sampled layers.
      ResidualExtractReq er_a;
      er_a.prompts = {req.donor_prompt};
      er_a.layers = layers;
      er_a.pool = "all_tokens";
      er_a.readout = "final";
      er_a.cancel = &cancel;
      const ResidualBatch rb_a = b.extract_residuals(er_a);

      ResidualExtractReq er_b = er_a;
      er_b.prompts = {req.receiver_prompt};
      const ResidualBatch rb_b = b.extract_residuals(er_b);

      const int Ta = rb_a.num_items;
      const int Tb = rb_b.num_items;
      if (Ta <= 0 || Tb <= 0 || rb_a.hidden_dim != H || rb_b.hidden_dim != H) {
        throw std::runtime_error("Backend returned empty residuals for swap prompts");
      }

      const int max_pos = std::clamp(req.max_positions, 2, 64);
      const int T = std::min({Ta, Tb, max_pos});
      const int off_a = Ta - T;
      const int off_b = Tb - T;
      res.aligned_exact = (Ta == Tb);

      std::vector<int32_t> ids_a(rb_a.token_ids.begin(), rb_a.token_ids.end());
      std::vector<int32_t> ids_b(rb_b.token_ids.begin(), rb_b.token_ids.end());
      res.donor_tokens.reserve(static_cast<std::size_t>(T));
      res.receiver_tokens.reserve(static_cast<std::size_t>(T));
      for (int p = 0; p < T; ++p) {
        const int pa = off_a + p;
        const int pb = off_b + p;
        res.donor_tokens.push_back(
            pa < static_cast<int>(rb_a.token_texts.size()) ? rb_a.token_texts[pa] : "");
        res.receiver_tokens.push_back(
            pb < static_cast<int>(rb_b.token_texts.size()) ? rb_b.token_texts[pb] : "");
      }

      // First position where donor and receiver differ (positions before this are identical).
      int first_diff = 0;
      if (res.aligned_exact && off_a == 0 && off_b == 0) {
        while (first_diff < T && ids_a[static_cast<std::size_t>(first_diff)] ==
                                     ids_b[static_cast<std::size_t>(first_diff)]) {
          ++first_diff;
        }
        if (first_diff >= T) first_diff = std::max(0, T - 1);
      }
      res.first_diff_pos = first_diff;

      // 2. Baseline final logits for Donor (A) and Receiver (B).
      PatchedForwardReq base_a_req;
      base_a_req.token_ids = ids_a;
      base_a_req.return_logits = true;
      base_a_req.logits_pos = Ta - 1;
      const PatchedForwardResult pf_a = b.eval_patched_forward(base_a_req);

      PatchedForwardReq base_b_req;
      base_b_req.token_ids = ids_b;
      base_b_req.return_logits = true;
      base_b_req.logits_pos = Tb - 1;
      const PatchedForwardResult pf_b = b.eval_patched_forward(base_b_req);

      if (!pf_a.supported || !pf_b.supported || pf_a.logits.empty() || pf_b.logits.empty()) {
        throw std::runtime_error("Backend does not support patched forward evaluation");
      }
      const int V = static_cast<int>(std::min(pf_a.logits.size(), pf_b.logits.size()));

      const auto top_a = topk_indices(pf_a.logits.data(), V, 4);
      const auto top_b = topk_indices(pf_b.logits.data(), V, 4);
      int32_t tok_a = (req.target_a_id >= 0 && req.target_a_id < V) ? req.target_a_id : top_a[0].first;
      int32_t tok_b = (req.target_b_id >= 0 && req.target_b_id < V) ? req.target_b_id : top_b[0].first;
      if (tok_b == tok_a) {
        // Pick the token with largest preference shift (logits_b - logits_a) as contrast answer B.
        float best_shift = -1e30f;
        int32_t best_id = (top_b.size() > 1) ? top_b[1].first : ((tok_a + 1) % V);
        for (int v = 0; v < V; ++v) {
          if (v == tok_a) continue;
          const float sh = pf_b.logits[v] - pf_a.logits[v];
          if (sh > best_shift) {
            best_shift = sh;
            best_id = v;
          }
        }
        tok_b = best_id;
      }

      res.target_a_id = tok_a;
      res.target_b_id = tok_b;
      res.target_a_text = b.decode_token_text(tok_a);
      res.target_b_text = b.decode_token_text(tok_b);
      res.baseline_gap_a = pf_a.logits[tok_a] - pf_a.logits[tok_b];
      res.baseline_gap_b = pf_b.logits[tok_a] - pf_b.logits[tok_b];
      const float denom = res.baseline_gap_a - res.baseline_gap_b;
      const float safe_denom = (std::abs(denom) > 1e-4f) ? denom : (denom >= 0.0f ? 1e-4f : -1e-4f);

      const bool carry = (res.direction == "donor_to_receiver");
      const auto& target_ids = carry ? ids_b : ids_a;

      auto residual_at = [&](const ResidualBatch& rb, int tok_idx, int li) -> const float* {
        return rb.data.data() +
               (static_cast<std::size_t>(tok_idx) * static_cast<std::size_t>(nL) +
                static_cast<std::size_t>(li)) *
                   static_cast<std::size_t>(H);
      };

      // Precompute hover readout top tokens for differing cells in one batched lm_head call!
      std::vector<float> readout_vecs;
      std::vector<std::pair<int, int>> readout_coords;  // (li, p)
      for (int li = 0; li < nL; ++li) {
        for (int p = first_diff; p < T; ++p) {
          const float* ha = residual_at(rb_a, off_a + p, li);
          const float* hb = residual_at(rb_b, off_b + p, li);
          readout_vecs.insert(readout_vecs.end(), ha, ha + H);
          readout_vecs.insert(readout_vecs.end(), hb, hb + H);
          readout_coords.emplace_back(li, p);
        }
      }
      const int n_read_vecs = static_cast<int>(readout_coords.size()) * 2;
      const std::vector<float> readout_logits =
          (n_read_vecs > 0) ? b.project_residuals_to_logits(readout_vecs, n_read_vecs)
                            : std::vector<float>{};
      std::unordered_map<int, std::pair<std::string, std::string>> cell_words;
      if (readout_logits.size() >=
          static_cast<std::size_t>(n_read_vecs) * static_cast<std::size_t>(V)) {
        for (std::size_t i = 0; i < readout_coords.size(); ++i) {
          const int key = readout_coords[i].first * 1024 + readout_coords[i].second;
          const auto ta =
              topk_indices(readout_logits.data() + (2 * i) * static_cast<std::size_t>(V), V, 1);
          const auto tb =
              topk_indices(readout_logits.data() + (2 * i + 1) * static_cast<std::size_t>(V), V, 1);
          cell_words[key] = {
              ta.empty() ? "" : b.decode_token_text(ta[0].first),
              tb.empty() ? "" : b.decode_token_text(tb[0].first),
          };
        }
      }

      // 3. Patch every (layer, pos) cell and measure exact fractional gap recovery!
      res.cells.reserve(static_cast<std::size_t>(nL) * static_cast<std::size_t>(T));
      std::vector<float> delta(static_cast<std::size_t>(H));
      std::vector<float> brane_part, oob_part;

      for (int li = 0; li < nL; ++li) {
        const int layer = layers[static_cast<std::size_t>(li)];
        for (int p = 0; p < T; ++p) {
          if (cancel.load()) throw std::runtime_error("Swap cancelled");
          SwapCell cell;
          cell.layer = layer;
          cell.pos = p;
          if (p < first_diff) {
            cell.skipped_identical = true;
            cell.recovery = 0.0f;
            cell.patched_gap = carry ? res.baseline_gap_b : res.baseline_gap_a;
            res.cells.push_back(std::move(cell));
            continue;
          }

          const float* ha = residual_at(rb_a, off_a + p, li);
          const float* hb = residual_at(rb_b, off_b + p, li);
          const float* src_h = carry ? ha : hb;
          const float* dst_h = carry ? hb : ha;
          for (int i = 0; i < H; ++i) delta[static_cast<std::size_t>(i)] = src_h[i] - dst_h[i];
          cell.delta_norm = static_cast<float>(norm_f32(delta.data(), H));

          const std::vector<float>* active_delta = &delta;
          if (res.has_brane && brane.member->hidden_dim == H) {
            float b_frac = -1.0f;
            if (decompose_brane_vector(*brane.bundle, *brane.member, layer, delta.data(),
                                       brane_part, oob_part, b_frac)) {
              cell.brane_energy_frac = b_frac;
              if (res.subspace_mode == "brane_only") active_delta = &brane_part;
              else if (res.subspace_mode == "oob_only") active_delta = &oob_part;
            }
            std::vector<SwapBraneConceptDelta> risen, fallen;
            top_brane_diff_concepts(*brane.bundle, *brane.member, layer, ha, hb, 1, risen, fallen);
            if (!risen.empty()) cell.top_brane_gain = risen[0].name;
            if (!fallen.empty()) cell.top_brane_drop = fallen[0].name;
          }

          if (auto it = cell_words.find(li * 1024 + p); it != cell_words.end()) {
            cell.donor_top_tok = it->second.first;
            cell.receiver_top_tok = it->second.second;
          }

          PatchedForwardReq pfr;
          pfr.token_ids = target_ids;
          pfr.patch_layer = layer;
          pfr.patch_layer_end = layer;
          pfr.patch_pos = (carry ? off_b : off_a) + p;
          pfr.delta_vec = *active_delta;
          pfr.scale = 1.0f;
          pfr.return_logits = true;
          pfr.logits_pos = static_cast<int>(target_ids.size()) - 1;

          const PatchedForwardResult pfo = b.eval_patched_forward(pfr);
          if (static_cast<int>(pfo.logits.size()) >= V) {
            cell.patched_gap = pfo.logits[tok_a] - pfo.logits[tok_b];
            cell.recovery = carry ? ((cell.patched_gap - res.baseline_gap_b) / safe_denom)
                                  : ((res.baseline_gap_a - cell.patched_gap) / safe_denom);
          }
          if (layer == L - 1 && p == T - 1) {
            res.final_cell_recovery = cell.recovery;
          }
          res.cells.push_back(std::move(cell));
        }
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

SwapCellInspectResult CausalLensService::inspect_swap_cell(const SwapCellInspectReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  SwapCellInspectResult res;
  res.model_id = req.model_id;
  res.layer = req.layer;
  res.pos = req.pos;
  res.subspace_mode = (req.subspace_mode == "brane_only" || req.subspace_mode == "oob_only")
                          ? req.subspace_mode
                          : "full";

  const BraneHandle brane = find_best_brane(req.model_id, req.bundle_id);
  const bool has_brane = (brane.bundle != nullptr && brane.member != nullptr);
  res.brane_k_dim = has_brane ? static_cast<int>(brane.bundle->k_dim) : 0;

  std::optional<SculptLockSpec> pin_to_arm;
  try {
    coord_.with_model(req.model_id, "lens_swap_inspect",
                      [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0) ? mi.num_layers : 12;
      const int H = mi.hidden_dim;
      const int layer = std::clamp(req.layer, 0, L - 1);
      res.layer = layer;

      ResidualExtractReq er;
      er.prompts = {req.donor_prompt};
      er.layers = {layer};
      er.pool = "all_tokens";
      er.readout = "final";
      er.cancel = &cancel;
      const ResidualBatch rb_a = b.extract_residuals(er);
      er.prompts = {req.receiver_prompt};
      const ResidualBatch rb_b = b.extract_residuals(er);

      const int Ta = rb_a.num_items;
      const int Tb = rb_b.num_items;
      const int max_pos = std::clamp(req.max_positions, 2, 64);
      const int T = std::min({Ta, Tb, max_pos});
      if (T <= 0 || rb_a.hidden_dim != H || rb_b.hidden_dim != H) {
        throw std::runtime_error("Empty residuals during swap cell inspection");
      }
      const int p = std::clamp(req.pos, 0, T - 1);
      res.pos = p;
      const int pa = (Ta - T) + p;
      const int pb = (Tb - T) + p;
      const bool carry = (req.direction != "receiver_to_donor");

      const float* ha = rb_a.data.data() + static_cast<std::size_t>(pa) * H;
      const float* hb = rb_b.data.data() + static_cast<std::size_t>(pb) * H;
      const float* src_h = carry ? ha : hb;
      const float* dst_h = carry ? hb : ha;

      std::vector<float> delta(static_cast<std::size_t>(H));
      for (int i = 0; i < H; ++i) delta[static_cast<std::size_t>(i)] = src_h[i] - dst_h[i];

      std::vector<float> brane_part, oob_part;
      const std::vector<float>* active_delta = &delta;
      if (has_brane && brane.member->hidden_dim == H) {
        float b_frac = -1.0f;
        if (decompose_brane_vector(*brane.bundle, *brane.member, layer, delta.data(),
                                   brane_part, oob_part, b_frac)) {
          res.brane_energy_frac = b_frac;
          if (res.subspace_mode == "brane_only") active_delta = &brane_part;
          else if (res.subspace_mode == "oob_only") active_delta = &oob_part;
        }
        top_brane_diff_concepts(*brane.bundle, *brane.member, layer, ha, hb, 6,
                                res.top_risen_concepts, res.top_fallen_concepts);
      }

      res.diff_unit_vec = *active_delta;
      normalize_unit(res.diff_unit_vec);

      const auto& target_ids = carry ? rb_b.token_ids : rb_a.token_ids;
      const auto& other_ids = carry ? rb_a.token_ids : rb_b.token_ids;
      PatchedForwardReq base_req;
      base_req.token_ids = target_ids;
      base_req.return_logits = true;
      base_req.logits_pos = static_cast<int>(target_ids.size()) - 1;
      const PatchedForwardResult base_res = b.eval_patched_forward(base_req);

      PatchedForwardReq other_req;
      other_req.token_ids = other_ids;
      other_req.return_logits = true;
      other_req.logits_pos = static_cast<int>(other_ids.size()) - 1;
      const PatchedForwardResult other_res = b.eval_patched_forward(other_req);

      PatchedForwardReq pat_req = base_req;
      pat_req.patch_layer = layer;
      pat_req.patch_layer_end = layer;
      pat_req.patch_pos = carry ? pb : pa;
      pat_req.delta_vec = *active_delta;
      pat_req.scale = 1.0f;
      const PatchedForwardResult pat_res = b.eval_patched_forward(pat_req);

      const int V = static_cast<int>(pat_res.logits.size());
      const int kk = std::clamp(req.top_k, 1, 16);
      if (V > 0) {
        const auto p_pat = softmax_vec(pat_res.logits.data(), V);
        for (const auto& [tid, pr] : topk_indices(p_pat.data(), V, kk)) {
          res.top_patched_tokens.emplace_back(b.decode_token_text(tid), pr);
        }
      }
      if (static_cast<int>(base_res.logits.size()) == V && V > 0) {
        const auto p_base = softmax_vec(base_res.logits.data(), V);
        for (const auto& [tid, pr] : topk_indices(p_base.data(), V, kk)) {
          res.top_baseline_tokens.emplace_back(b.decode_token_text(tid), pr);
        }
      }
      if (static_cast<int>(base_res.logits.size()) == V &&
          static_cast<int>(other_res.logits.size()) == V && V > 0) {
        const auto& lg_a = carry ? other_res.logits : base_res.logits;
        const auto& lg_b = carry ? base_res.logits : other_res.logits;
        const auto top_a = topk_indices(lg_a.data(), V, 2);
        const auto top_b = topk_indices(lg_b.data(), V, 2);
        const int32_t tok_a = top_a.empty() ? 0 : top_a[0].first;
        int32_t tok_b = top_b.empty() ? 0 : top_b[0].first;
        if (tok_b == tok_a) {
          float best_sh = -1e30f;
          for (int v = 0; v < V; ++v) {
            if (v == tok_a) continue;
            const float sh = lg_b[v] - lg_a[v];
            if (sh > best_sh) {
              best_sh = sh;
              tok_b = v;
            }
          }
        }
        const float gap_a = lg_a[tok_a] - lg_a[tok_b];
        const float gap_b = lg_b[tok_a] - lg_b[tok_b];
        const float gap_p = pat_res.logits[tok_a] - pat_res.logits[tok_b];
        const float denom = gap_a - gap_b;
        const float safe_denom = (std::abs(denom) > 1e-4f) ? denom : (denom >= 0.0f ? 1e-4f : -1e-4f);
        res.recovery = carry ? ((gap_p - gap_b) / safe_denom) : ((gap_a - gap_p) / safe_denom);
      }

      // Prepare optional 1-click Brane Sculpt Pin (armed AFTER releasing exec_mu_ to prevent AB-BA lock inversion).
      if (req.arm_sculpt_pin && !res.diff_unit_vec.empty()) {
        std::string pin_lbl = "Swap Δh L" + std::to_string(layer) + "@t" + std::to_string(p);
        if (!res.top_risen_concepts.empty()) {
          pin_lbl = "Swap: " + res.top_risen_concepts[0].name + " (L" + std::to_string(layer) + ")";
        }
        SculptLockSpec lk;
        lk.id = "swap_L" + std::to_string(layer) + "_t" + std::to_string(p);
        lk.label = pin_lbl;
        lk.direction = res.diff_unit_vec;
        lk.strength = std::abs(req.pin_strength);
        lk.directional_ablate = (req.pin_strength < 0.0f);
        lk.layer_start = std::max(0, layer - 1);
        lk.layer_end = std::min(L - 1, layer + 1);
        lk.origin = "swap_diff";
        pin_to_arm = std::move(lk);
      }
      return 0;
    });
    if (pin_to_arm.has_value()) {
      auto locks = coord_.armed_sculpt_locks(req.model_id);
      bool replaced = false;
      for (auto& existing : locks) {
        if (existing.id == pin_to_arm->id) {
          existing = *pin_to_arm;
          replaced = true;
          break;
        }
      }
      if (!replaced) locks.push_back(*pin_to_arm);
      coord_.set_armed_sculpt_locks(req.model_id, locks, true);
      res.pin_armed = true;
      res.pin_label = pin_to_arm->label;
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── 2. Logit Race (Exact Linear Residual-Ledger Margin Walk + Brane / OOB / ξ Split) ─────────────

LogitRaceResult CausalLensService::run_logit_race(const LogitRaceReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  LogitRaceResult res;
  res.model_id = req.model_id;

  if (req.prompt.empty()) {
    res.ok = false;
    res.error = "prompt is required";
    return res;
  }

  const BraneHandle brane = find_best_brane(req.model_id, req.bundle_id);
  res.has_brane = (brane.bundle != nullptr && brane.member != nullptr);
  res.brane_k_dim = res.has_brane ? static_cast<int>(brane.bundle->k_dim) : 0;

  // Load verified / xeno ξ atoms for per-layer non-verbal margin attribution.
  std::vector<ConceptAtom> xi_atoms;
  try {
    for (auto& a : concepts_.list_atoms(req.model_id, std::nullopt, /*include_directions=*/true)) {
      if ((a.status == ConceptStatus::Verified || a.status == ConceptStatus::Xeno) &&
          !a.direction.empty()) {
        xi_atoms.push_back(std::move(a));
      }
    }
  } catch (...) {
  }

  try {
    coord_.with_model(req.model_id, "lens_race", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0) ? mi.num_layers : 12;
      const int H = mi.hidden_dim;

      std::vector<int> all_layers(static_cast<std::size_t>(L));
      std::iota(all_layers.begin(), all_layers.end(), 0);

      const std::string effective_prompt =
          (req.prompt_mode == "chat") ? ("User: " + req.prompt + "\nAssistant:") : req.prompt;
      ResidualExtractReq er;
      er.prompts = {effective_prompt};
      er.layers = all_layers;
      er.pool = "all_tokens";
      er.readout = "final";
      er.cancel = &cancel;
      const ResidualBatch rb = b.extract_residuals(er);
      const int T = rb.num_items;
      if (T <= 0 || rb.num_layers != L || rb.hidden_dim != H) {
        throw std::runtime_error("Backend returned invalid residual tensor for logit race");
      }

      const int pos = (req.token_pos < 0) ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);
      res.token_pos = pos;
      res.prompt_tokens = rb.token_texts;
      res.token_text = (pos < static_cast<int>(rb.token_texts.size())) ? rb.token_texts[pos] : "";

      auto h_at = [&](int l) -> const float* {
        return rb.data.data() +
               (static_cast<std::size_t>(pos) * static_cast<std::size_t>(L) +
                static_cast<std::size_t>(l)) *
                   static_cast<std::size_t>(H);
      };

      const float* h_final = h_at(L - 1);
      const double r_ref = rms_f32(h_final, H);
      if (r_ref < 1e-10) throw std::runtime_error("Zero final residual norm in logit race");

      // Collect scaled vectors for ONE batched exact linear logit projection!
      // Layout:
      //   [0]              : h_final (exact actual final logits)
      //   [1 .. L]         : h_0, Δh_1, ..., Δh_{L-1}
      //   [L+1 .. 2L]      : brane components (if has_brane)
      //   [2L+1 .. 3L]     : top ξ atom projections (if !xi_atoms.empty())
      struct ScaledEntry {
        float scale = 0.0f;
        int batch_idx = -1;
      };
      std::vector<float> batch_vecs;
      auto push_scaled = [&](const float* v) -> ScaledEntry {
        const double rv = rms_f32(v, H);
        if (rv < 1e-11 || !std::isfinite(rv)) return {0.0f, -1};
        const int idx = static_cast<int>(batch_vecs.size() / static_cast<std::size_t>(H));
        const float mult = static_cast<float>(r_ref / rv);
        batch_vecs.resize(batch_vecs.size() + static_cast<std::size_t>(H));
        float* dst = batch_vecs.data() + static_cast<std::size_t>(idx) * H;
        for (int i = 0; i < H; ++i) dst[i] = v[i] * mult;
        return {static_cast<float>(rv / r_ref), idx};
      };

      // Row 0: exact h_final
      batch_vecs.insert(batch_vecs.end(), h_final, h_final + H);

      std::vector<ScaledEntry> step_entries(static_cast<std::size_t>(L));
      std::vector<ScaledEntry> brane_entries(static_cast<std::size_t>(L));
      std::vector<ScaledEntry> xi_entries(static_cast<std::size_t>(L));
      std::vector<float> brane_fracs(static_cast<std::size_t>(L), -1.0f);
      std::vector<float> write_norms(static_cast<std::size_t>(L), 0.0f);
      std::vector<std::string> top_brane_names(static_cast<std::size_t>(L));
      std::vector<float> top_brane_cos(static_cast<std::size_t>(L), 0.0f);
      std::vector<std::string> top_xi_ids(static_cast<std::size_t>(L));
      std::vector<std::string> top_xi_labels(static_cast<std::size_t>(L));

      std::vector<float> dh(static_cast<std::size_t>(H));
      std::vector<float> brane_p, oob_p, xi_p(static_cast<std::size_t>(H));

      for (int l = 0; l < L; ++l) {
        if (l == 0) {
          std::memcpy(dh.data(), h_at(0), static_cast<std::size_t>(H) * sizeof(float));
        } else {
          const float* cur = h_at(l);
          const float* prv = h_at(l - 1);
          for (int i = 0; i < H; ++i) dh[static_cast<std::size_t>(i)] = cur[i] - prv[i];
        }
        write_norms[static_cast<std::size_t>(l)] = static_cast<float>(norm_f32(dh.data(), H));
        step_entries[static_cast<std::size_t>(l)] = push_scaled(dh.data());

        if (res.has_brane && brane.member->hidden_dim == H) {
          float bf = -1.0f;
          if (decompose_brane_vector(*brane.bundle, *brane.member, l, dh.data(), brane_p, oob_p, bf)) {
            brane_fracs[static_cast<std::size_t>(l)] = bf;
            brane_entries[static_cast<std::size_t>(l)] = push_scaled(brane_p.data());
          }
          std::vector<float> z_dh;
          if (project_residual_to_brane_z(*brane.bundle, *brane.member, l, dh.data(), false, z_dh)) {
            float dummy_lon = 0.0f, dummy_lat = 0.0f;
            map_z_to_brane_coords(*brane.bundle, z_dh, dummy_lon, dummy_lat,
                                  top_brane_names[static_cast<std::size_t>(l)],
                                  top_brane_cos[static_cast<std::size_t>(l)]);
          }
        }

        if (!xi_atoms.empty()) {
          int best_a = -1;
          double best_abs = 0.0;
          double best_signed = 0.0;
          for (int ai = 0; ai < static_cast<int>(xi_atoms.size()); ++ai) {
            if (static_cast<int>(xi_atoms[static_cast<std::size_t>(ai)].direction.size()) != H) continue;
            const double d = dot_f32(dh.data(), xi_atoms[static_cast<std::size_t>(ai)].direction.data(), H);
            if (std::abs(d) > best_abs) {
              best_abs = std::abs(d);
              best_signed = d;
              best_a = ai;
            }
          }
          if (best_a >= 0 && best_abs > 1e-6) {
            const auto& atom = xi_atoms[static_cast<std::size_t>(best_a)];
            top_xi_ids[static_cast<std::size_t>(l)] = atom.atom_id;
            top_xi_labels[static_cast<std::size_t>(l)] =
                !atom.label.empty() ? atom.label : atom.atom_id;
            for (int i = 0; i < H; ++i) {
              xi_p[static_cast<std::size_t>(i)] =
                  static_cast<float>(best_signed) * atom.direction[static_cast<std::size_t>(i)];
            }
            xi_entries[static_cast<std::size_t>(l)] = push_scaled(xi_p.data());
          }
        }
      }

      const int total_rows = static_cast<int>(batch_vecs.size() / static_cast<std::size_t>(H));
      const std::vector<float> all_logits = b.project_residuals_to_logits(batch_vecs, total_rows);
      if (all_logits.empty() || total_rows <= 0) {
        throw std::runtime_error("Backend returned empty logits in logit race");
      }
      const int V = static_cast<int>(all_logits.size() / static_cast<std::size_t>(total_rows));
      const float* final_lg = all_logits.data();
      const auto final_probs = softmax_vec(final_lg, V);

      // Select 3 candidates: caller-specified or top-3 final predictions!
      const auto top3 = topk_indices(final_lg, V, 3);
      for (int k = 0; k < 3; ++k) {
        int32_t cid = -1;
        if (k < static_cast<int>(req.candidate_ids.size()) &&
            req.candidate_ids[static_cast<std::size_t>(k)] >= 0 &&
            req.candidate_ids[static_cast<std::size_t>(k)] < V) {
          cid = req.candidate_ids[static_cast<std::size_t>(k)];
        } else if (k < static_cast<int>(top3.size())) {
          cid = top3[static_cast<std::size_t>(k)].first;
        }
        res.candidate_ids[k] = cid;
        res.candidate_texts[k] = (cid >= 0) ? b.decode_token_text(cid) : "";
        res.actual_final_logits[k] = (cid >= 0) ? final_lg[cid] : 0.0f;
        res.actual_final_probs[k] = (cid >= 0) ? final_probs[static_cast<std::size_t>(cid)] : 0.0f;
      }

      auto eval_cands = [&](const ScaledEntry& e, float out3[3]) {
        out3[0] = out3[1] = out3[2] = 0.0f;
        if (e.batch_idx < 0) return;
        const float* row = all_logits.data() + static_cast<std::size_t>(e.batch_idx) * V;
        for (int k = 0; k < 3; ++k) {
          if (res.candidate_ids[k] >= 0) out3[k] = row[res.candidate_ids[k]] * e.scale;
        }
      };

      res.steps.clear();
      res.steps.reserve(static_cast<std::size_t>(L));
      float cum[3] = {0.0f, 0.0f, 0.0f};
      for (int l = 0; l < L; ++l) {
        LogitRaceLayerStep st;
        st.layer = l;
        st.label = (l == 0) ? "Emb+L0" : ("L" + std::to_string(l));
        st.write_norm = write_norms[static_cast<std::size_t>(l)];
        st.brane_energy_frac = brane_fracs[static_cast<std::size_t>(l)];
        st.top_brane_concept = top_brane_names[static_cast<std::size_t>(l)];
        st.top_brane_cos = top_brane_cos[static_cast<std::size_t>(l)];
        st.top_xi_atom_id = top_xi_ids[static_cast<std::size_t>(l)];
        st.top_xi_label = top_xi_labels[static_cast<std::size_t>(l)];

        eval_cands(step_entries[static_cast<std::size_t>(l)], st.delta_logits);
        for (int k = 0; k < 3; ++k) {
          cum[k] += st.delta_logits[k];
          st.cum_logits[k] = cum[k];
        }
        st.delta_margin_r1 = st.delta_logits[0] - st.delta_logits[1];
        st.delta_margin_r2 = st.delta_logits[0] - st.delta_logits[2];
        st.cum_margin_r1 = st.cum_logits[0] - st.cum_logits[1];
        st.cum_margin_r2 = st.cum_logits[0] - st.cum_logits[2];

        float b3[3];
        eval_cands(brane_entries[static_cast<std::size_t>(l)], b3);
        st.brane_margin_r1 = b3[0] - b3[1];
        st.brane_margin_r2 = b3[0] - b3[2];
        st.oob_margin_r1 = st.delta_margin_r1 - st.brane_margin_r1;
        st.oob_margin_r2 = st.delta_margin_r2 - st.brane_margin_r2;

        float x3[3];
        eval_cands(xi_entries[static_cast<std::size_t>(l)], x3);
        st.xi_margin_r1 = x3[0] - x3[1];
        st.xi_margin_r2 = x3[0] - x3[2];

        res.steps.push_back(std::move(st));
      }

      float max_err = 0.0f;
      for (int k = 0; k < 3; ++k) {
        max_err = std::max(max_err, std::abs(cum[k] - res.actual_final_logits[k]));
      }
      res.exactness_error = max_err;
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

// ── 3. Thought Chain (Causal Concept-to-Concept Graph: Verbal + ξ Atoms + Brane Coordinates) ─────

ThoughtChainResult CausalLensService::run_thought_chain(const ThoughtChainReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  ThoughtChainResult res;
  res.model_id = req.model_id;

  if (req.prompt.empty()) {
    res.ok = false;
    res.error = "prompt is required";
    return res;
  }

  const BraneHandle brane = find_best_brane(req.model_id, req.bundle_id);
  res.has_brane = (brane.bundle != nullptr && brane.member != nullptr);
  res.brane_k_dim = res.has_brane ? static_cast<int>(brane.bundle->k_dim) : 0;

  std::vector<ConceptAtom> xi_atoms;
  if (req.include_xi_atoms) {
    try {
      for (auto& a : concepts_.list_atoms(req.model_id, std::nullopt, /*include_directions=*/true)) {
        if ((a.status == ConceptStatus::Verified || a.status == ConceptStatus::Xeno) &&
            !a.direction.empty()) {
          xi_atoms.push_back(std::move(a));
          if (xi_atoms.size() >= 32) break;
        }
      }
    } catch (...) {
    }
  }

  try {
    coord_.with_model(req.model_id, "lens_thought_chain",
                      [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0) ? mi.num_layers : 12;
      const int H = mi.hidden_dim;
      const int max_thoughts = std::clamp(req.max_thoughts, 2, 14);

      // Dense ~10-12 layer grid spanning early, mid, late computation + final layer.
      std::vector<int> cap_layers;
      const int n_cap_target = std::min(L, 12);
      if (n_cap_target == L) {
        cap_layers.resize(static_cast<std::size_t>(L));
        std::iota(cap_layers.begin(), cap_layers.end(), 0);
      } else {
        for (int i = 0; i < n_cap_target; ++i) {
          const int l = (i * (L - 1)) / std::max(1, n_cap_target - 1);
          if (cap_layers.empty() || cap_layers.back() != l) cap_layers.push_back(l);
        }
      }
      const int nC = static_cast<int>(cap_layers.size());
      const int interior_nC = (nC >= 3) ? (nC - 1) : nC;  // Exclude dead final layer L-1 for hidden thoughts
      res.capture_layers = cap_layers;

      // 1. Clean baseline residual extraction across capture_layers & all tokens.
      const std::string effective_prompt =
          (req.prompt_mode == "chat") ? ("User: " + req.prompt + "\nAssistant:") : req.prompt;
      ResidualExtractReq er;
      er.prompts = {effective_prompt};
      er.layers = cap_layers;
      er.pool = "all_tokens";
      er.readout = "final";
      er.cancel = &cancel;
      const ResidualBatch rb = b.extract_residuals(er);
      const int T = rb.num_items;
      if (T <= 0 || rb.num_layers != nC || rb.hidden_dim != H) {
        throw std::runtime_error("Backend returned empty residuals for Thought Chain");
      }
      res.prompt_tokens = rb.token_texts;

      auto h_base_at = [&](int ci, int s) -> const float* {
        return rb.data.data() +
               (static_cast<std::size_t>(s) * static_cast<std::size_t>(nC) +
                static_cast<std::size_t>(ci)) *
                   static_cast<std::size_t>(H);
      };

      // Cross-position mean residual per capture layer (for centering residual knockout directions).
      std::vector<std::vector<float>> layer_mean(static_cast<std::size_t>(nC),
                                                 std::vector<float>(static_cast<std::size_t>(H), 0.0f));
      for (int ci = 0; ci < nC; ++ci) {
        for (int s = 0; s < T; ++s) {
          const float* hs = h_base_at(ci, s);
          for (int i = 0; i < H; ++i) layer_mean[static_cast<std::size_t>(ci)][i] += hs[i];
        }
        const float inv_t = 1.0f / static_cast<float>(T);
        for (float& x : layer_mean[static_cast<std::size_t>(ci)]) x *= inv_t;
      }

      // 2. Project all (s, ci) residuals through lm_head in ONE batched GPU call!
      const int total_cells = T * nC;
      const std::vector<float> base_logits = b.project_residuals_to_logits(rb.data, total_cells);
      if (base_logits.empty() || total_cells <= 0) {
        throw std::runtime_error("Backend returned empty logits for Thought Chain");
      }
      const int V = static_cast<int>(base_logits.size() / static_cast<std::size_t>(total_cells));
      if (V <= 0) {
        throw std::runtime_error("Invalid vocabulary size in Thought Chain logits");
      }

      // Final output target token at (last_layer, T - 1).
      const float* out_lg_base =
          base_logits.data() +
          static_cast<std::size_t>(static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(nC) +
                                   static_cast<std::size_t>(nC - 1)) *
              static_cast<std::size_t>(V);
      const auto out_top = topk_indices(out_lg_base, V, 2);
      if (out_top.empty()) {
        throw std::runtime_error("No finite logits at final output position in Thought Chain");
      }
      const int32_t target_id =
          (req.target_token_id >= 0 && req.target_token_id < V) ? req.target_token_id : out_top[0].first;
      const float target_logp_base = log_prob_of(out_lg_base, V, target_id);
      res.target_token_id = target_id;
      res.target_token_text = b.decode_token_text(target_id);
      res.target_base_prob = std::exp(target_logp_base);

      // 3. Nominate persistent, position-specific VERBAL thoughts (merging variants at cos >= 0.45).
      // Use vocab-size-invariant interior clarity score for nomination so 248K-vocab models surface
      // genuine mid-layer thoughts even when uncalibrated softmax is diluted by 1/V, while keeping
      // exact log-prob / probability mass in layer_curve and causal knockout measurements!
      struct TokMass {
        float nom_total = 0.0f;
        float nom_peak = 0.0f;
        int peak_ci = 0;
        std::vector<float> nom_curve;
      };
      std::vector<std::unordered_map<int32_t, TokMass>> pos_mass(static_cast<std::size_t>(T));
      std::unordered_map<int32_t, float> generic_mass;

      for (int s = 0; s < T; ++s) {
        for (int ci = 0; ci < interior_nC; ++ci) {
          const float* lg = base_logits.data() + static_cast<std::size_t>(s * nC + ci) * V;
          const auto probs = softmax_vec(lg, V);
          const auto top_lg = topk_indices(lg, V, std::min(V, 24));
          if (top_lg.empty()) continue;
          float top_sum = 0.0f;
          for (const auto& [tid, lv] : top_lg) top_sum += probs[static_cast<std::size_t>(tid)];
          const float lg_spread = top_lg.front().second - top_lg.back().second;
          const float clarity = std::clamp(lg_spread / 3.5f, 0.0f, 1.0f);
          for (const auto& [tid, lv] : top_lg) {
            const float pr = probs[static_cast<std::size_t>(tid)];
            const float p_local = (top_sum > 1e-30f) ? (pr / top_sum) : 0.0f;
            const float nom_sc = std::max(pr, p_local * clarity * 0.6f);
            if (nom_sc < 0.015f) continue;
            auto& tm = pos_mass[static_cast<std::size_t>(s)][tid];
            if (tm.nom_curve.empty()) tm.nom_curve.assign(static_cast<std::size_t>(nC), 0.0f);
            tm.nom_curve[static_cast<std::size_t>(ci)] = nom_sc;
            tm.nom_total += nom_sc;
            if (nom_sc > tm.nom_peak) {
              tm.nom_peak = nom_sc;
              tm.peak_ci = ci;
            }
          }
        }
        for (const auto& [tid, tm] : pos_mass[static_cast<std::size_t>(s)]) {
          generic_mass[tid] += tm.nom_total / static_cast<float>(T);
        }
      }

      struct CandidateThought {
        ThoughtNode node;
        std::vector<float> dir;  // Unit [H] knockout direction
        int peak_ci = 0;
        int xi_idx = -1;
        bool dir_probe = false;
      };
      std::vector<CandidateThought> cands;

      const int start_s = (T > 2) ? 1 : 0;  // Skip position 0 attention sink when prompt has > 2 tokens
      for (int s = start_s; s < T; ++s) {
        struct SpecItem {
          float spec;
          int32_t tid;
          std::string text;
          std::string stem;
        };
        std::vector<SpecItem> specs;
        for (const auto& [tid, tm] : pos_mass[static_cast<std::size_t>(s)]) {
          if (s == T - 1 && tid == target_id) continue;  // Output node is added explicitly
          const float spec = tm.nom_total - generic_mass[tid];
          if (spec < 0.04f) continue;
          const std::string tx = b.decode_token_text(tid);
          if (!is_meaningful_word_token(tx)) continue;
          specs.push_back({spec, tid, tx, to_lower_trimmed(tx)});
        }
        std::sort(specs.begin(), specs.end(),
                  [](const SpecItem& a, const SpecItem& b) { return a.spec > b.spec; });
        if (specs.size() > 12) specs.resize(12);

        // Cluster synonymous/variant tokens at the same position (stem match or layer-curve cos >= 0.72).
        std::vector<std::vector<std::size_t>> clusters;
        for (std::size_t i = 0; i < specs.size(); ++i) {
          const auto& c_i = pos_mass[static_cast<std::size_t>(s)][specs[i].tid].nom_curve;
          bool merged = false;
          for (auto& cl : clusters) {
            if (cl.size() >= 4) continue;
            const auto& head_sp = specs[cl[0]];
            const auto& c_h = pos_mass[static_cast<std::size_t>(s)][head_sp.tid].nom_curve;
            const bool stem_match =
                (head_sp.stem.size() >= 3 && specs[i].stem.size() >= 3 &&
                 (head_sp.stem.rfind(specs[i].stem, 0) == 0 ||
                  specs[i].stem.rfind(head_sp.stem, 0) == 0));
            const double cn = norm_f32(c_i.data(), nC) * norm_f32(c_h.data(), nC);
            const double curve_cos = (cn > 1e-8) ? (dot_f32(c_i.data(), c_h.data(), nC) / cn) : 0.0;
            if (stem_match || (curve_cos >= 0.72 && head_sp.stem.substr(0, 2) == specs[i].stem.substr(0, 2))) {
              cl.push_back(i);
              merged = true;
              break;
            }
          }
          if (!merged) clusters.push_back({i});
        }

        // Keep up to 2 strongest verbal clusters per position.
        const int keep_pos = std::min<int>(2, static_cast<int>(clusters.size()));
        for (int ci_idx = 0; ci_idx < keep_pos; ++ci_idx) {
          const auto& cl = clusters[static_cast<std::size_t>(ci_idx)];
          CandidateThought ct;
          ct.node.pos = s;
          ct.node.kind = "verbal";
          ct.node.layer_curve.assign(static_cast<std::size_t>(nC), 0.0f);
          std::vector<float> nom_sum_curve(static_cast<std::size_t>(nC), 0.0f);
          std::ostringstream lbl;
          float total_spec = 0.0f;
          for (std::size_t j = 0; j < cl.size(); ++j) {
            const auto& sp = specs[cl[j]];
            const auto& tm = pos_mass[static_cast<std::size_t>(s)][sp.tid];
            ct.node.token_ids.push_back(sp.tid);
            ct.node.token_texts.push_back(sp.text);
            total_spec += sp.spec;
            for (int c = 0; c < nC; ++c) nom_sum_curve[c] += tm.nom_curve[c];
            if (j > 0) lbl << " · ";
            lbl << to_lower_trimmed(sp.text);
          }
          // Compute exact probability trajectory across ALL capture layers for clean causal ratio math!
          for (int c = 0; c < nC; ++c) {
            const float* lg = base_logits.data() + static_cast<std::size_t>(s * nC + c) * V;
            float p_sum = 0.0f;
            for (int32_t tid : ct.node.token_ids) p_sum += std::exp(log_prob_of(lg, V, tid));
            ct.node.layer_curve[c] = p_sum;
          }
          ct.node.label = lbl.str();
          ct.node.specificity = total_spec;
          float best_nom = -1.0f;
          for (int c = 0; c < interior_nC; ++c) {
            ct.node.total_mass += ct.node.layer_curve[c];
            if (nom_sum_curve[c] > best_nom) {
              best_nom = nom_sum_curve[c];
              ct.node.peak_score = ct.node.layer_curve[c];
              ct.peak_ci = c;
              ct.node.peak_layer = cap_layers[static_cast<std::size_t>(c)];
            }
          }
          if (ct.node.total_mass <= 1e-12f) continue;

          // Knockout direction: prefer exact 256D Brane W_PK^+ lift when head concept matches,
          // else centered residual at (peak_ci, pos) normalized to unit L2!
          bool got_dir = false;
          if (res.has_brane && brane.member->hidden_dim == H) {
            const std::string needle = specs[cl[0]].stem;
            for (int cid = 0; cid < static_cast<int>(brane.bundle->concepts.size()); ++cid) {
              if (to_lower_trimmed(brane.bundle->concepts[cid].name) == needle) {
                XenobranePin pin;
                pin.concept_id = cid;
                pin.label = brane.bundle->concepts[cid].name;
                pin.delta_beta = 1.0f;
                const auto lifted = XenobraneMath::lift_pin_to_model(*brane.bundle, *brane.member, pin);
                if (static_cast<int>(lifted.direction.size()) == H) {
                  ct.dir = lifted.direction;
                  got_dir = normalize_unit(ct.dir);
                }
                break;
              }
            }
          }
          if (!got_dir) {
            ct.dir.resize(static_cast<std::size_t>(H));
            const float* hp = h_base_at(ct.peak_ci, s);
            const auto& mu = layer_mean[static_cast<std::size_t>(ct.peak_ci)];
            for (int i = 0; i < H; ++i) ct.dir[static_cast<std::size_t>(i)] = hp[i] - mu[i];
            if (!normalize_unit(ct.dir)) continue;
          }
          cands.push_back(std::move(ct));
        }
      }

      // 4. Nominate specific non-verbal ξ-atom thoughts (from Living Representations)!
      std::vector<CandidateThought> xi_cands;
      for (int ai = 0; ai < static_cast<int>(xi_atoms.size()); ++ai) {
        const auto& atom = xi_atoms[static_cast<std::size_t>(ai)];
        if (static_cast<int>(atom.direction.size()) != H) continue;
        std::vector<float> pos_tot(static_cast<std::size_t>(T), 0.0f);
        std::vector<std::vector<float>> pos_curves(static_cast<std::size_t>(T),
                                                   std::vector<float>(static_cast<std::size_t>(nC), 0.0f));
        float mean_tot = 0.0f;
        for (int s = 0; s < T; ++s) {
          for (int ci = 0; ci < nC; ++ci) {
            const float* hs = h_base_at(ci, s);
            const double hn = norm_f32(hs, H);
            const float act = (hn > 1e-8)
                                  ? std::max(0.0f, static_cast<float>(dot_f32(hs, atom.direction.data(), H) / hn))
                                  : 0.0f;
            pos_curves[static_cast<std::size_t>(s)][ci] = act;
            pos_tot[static_cast<std::size_t>(s)] += act;
          }
          mean_tot += pos_tot[static_cast<std::size_t>(s)] / static_cast<float>(T);
        }
        // Pick strongest specific position for this ξ atom.
        int best_s = -1;
        float best_spec = 0.15f;
        for (int s = start_s; s < T; ++s) {
          const float sp = pos_tot[static_cast<std::size_t>(s)] - mean_tot;
          if (sp > best_spec) {
            best_spec = sp;
            best_s = s;
          }
        }
        if (best_s >= 0) {
          CandidateThought ct;
          ct.node.pos = best_s;
          ct.node.kind = "xi_atom";
          ct.node.atom_id = atom.atom_id;
          ct.node.label = "ξ " + (!atom.label.empty() ? atom.label : atom.atom_id);
          ct.node.specificity = best_spec;
          ct.node.layer_curve = pos_curves[static_cast<std::size_t>(best_s)];
          ct.node.total_mass = pos_tot[static_cast<std::size_t>(best_s)];
          for (int ci = 0; ci < nC; ++ci) {
            if (ct.node.layer_curve[ci] > ct.node.peak_score) {
              ct.node.peak_score = ct.node.layer_curve[ci];
              ct.peak_ci = ci;
              ct.node.peak_layer = cap_layers[static_cast<std::size_t>(ci)];
            }
          }
          ct.dir = atom.direction;
          normalize_unit(ct.dir);
          ct.xi_idx = ai;
          ct.dir_probe = true;
          xi_cands.push_back(std::move(ct));
        }
      }

      // 4b. When uncalibrated interior lm_head thoughts are sparse (e.g. rotated/mHC streams),
      // nominate the strongest position-specific 256D Brane concepts via W_PK / W_PK^+!
      if (res.has_brane && brane.member->hidden_dim == H &&
          static_cast<int>(cands.size()) < std::max(3, max_thoughts - 2)) {
        const int C = static_cast<int>(brane.bundle->concepts.size());
        const int K = static_cast<int>(brane.bundle->k_dim);
        if (C > 0 && K > 0 && brane.bundle->u_xeno.size() >= static_cast<std::size_t>(C) * K) {
          // Project interior residuals [start_s..T-1] x [1..interior_nC-1] into 256D Brane z-space
          const int ci_begin = (interior_nC > 2) ? 1 : 0;
          std::vector<std::vector<std::vector<float>>> z_grid(
              static_cast<std::size_t>(T),
              std::vector<std::vector<float>>(static_cast<std::size_t>(interior_nC)));
          for (int s = 0; s < T; ++s) {
            for (int ci = ci_begin; ci < interior_nC; ++ci) {
              project_residual_to_brane_z(*brane.bundle, *brane.member,
                                          cap_layers[static_cast<std::size_t>(ci)],
                                          h_base_at(ci, s), true,
                                          z_grid[static_cast<std::size_t>(s)][static_cast<std::size_t>(ci)]);
            }
          }
          std::unordered_set<int> used_cids;
          for (int s = start_s; s < T; ++s) {
            int best_cid = -1;
            int best_ci = ci_begin;
            float best_spec = 0.06f;
            float best_cos = 0.0f;
            for (int ci = ci_begin; ci < interior_nC; ++ci) {
              const auto& z_s = z_grid[static_cast<std::size_t>(s)][static_cast<std::size_t>(ci)];
              if (static_cast<int>(z_s.size()) != K) continue;
              // Mean z across all tokens at this capture layer to isolate position-specific semantics
              std::vector<float> z_diff(static_cast<std::size_t>(K), 0.0f);
              int cnt = 0;
              for (int t = 0; t < T; ++t) {
                const auto& z_t = z_grid[static_cast<std::size_t>(t)][static_cast<std::size_t>(ci)];
                if (static_cast<int>(z_t.size()) != K) continue;
                for (int k = 0; k < K; ++k) z_diff[k] += z_t[k];
                ++cnt;
              }
              if (cnt > 0) {
                const float inv_c = 1.0f / static_cast<float>(cnt);
                for (int k = 0; k < K; ++k) z_diff[k] = z_s[k] - z_diff[k] * inv_c;
              }
              // Find concept with highest specificity dot(u_c, z_s - mean_z) and strong absolute cos
              int top_c = -1;
              float top_sp = best_spec;
              float top_abs = 0.0f;
              for (int c = 0; c < C; ++c) {
                if (used_cids.count(c) > 0) continue;
                const float* u = brane.bundle->u_xeno.data() + static_cast<std::size_t>(c) * K;
                const float sp = static_cast<float>(dot_f32(u, z_diff.data(), K));
                if (sp > top_sp) {
                  const float ac = static_cast<float>(dot_f32(u, z_s.data(), K));
                  if (ac >= 0.25f) {
                    top_sp = sp;
                    top_abs = ac;
                    top_c = c;
                  }
                }
              }
              if (top_c >= 0) {
                best_cid = top_c;
                best_ci = ci;
                best_spec = top_sp;
                best_cos = top_abs;
              }
            }
            if (best_cid >= 0) {
              used_cids.insert(best_cid);
              XenobranePin pin;
              pin.concept_id = best_cid;
              pin.label = brane.bundle->concepts[static_cast<std::size_t>(best_cid)].name;
              pin.delta_beta = 1.0f;
              const auto lifted = XenobraneMath::lift_pin_to_model(*brane.bundle, *brane.member, pin);
              if (static_cast<int>(lifted.direction.size()) != H) continue;
              CandidateThought ct;
              ct.dir = lifted.direction;
              if (!normalize_unit(ct.dir)) continue;
              ct.dir_probe = true;
              ct.node.pos = s;
              ct.node.kind = "verbal";
              ct.node.atom_id = "brane:" + std::to_string(best_cid);
              ct.node.label = pin.label;
              ct.node.specificity = best_spec;
              ct.node.layer_curve.assign(static_cast<std::size_t>(nC), 0.0f);
              for (int ci = 0; ci < nC; ++ci) {
                const float* hs = h_base_at(ci, s);
                const double hn = norm_f32(hs, H);
                const float act = (hn > 1e-8)
                                      ? std::max(0.0f, static_cast<float>(dot_f32(hs, ct.dir.data(), H) / hn))
                                      : 0.0f;
                ct.node.layer_curve[static_cast<std::size_t>(ci)] = act;
                if (ci < interior_nC) ct.node.total_mass += act;
              }
              ct.peak_ci = best_ci;
              ct.node.peak_layer = cap_layers[static_cast<std::size_t>(best_ci)];
              ct.node.peak_score = std::max(ct.node.layer_curve[static_cast<std::size_t>(best_ci)], best_cos);
              if (ct.node.total_mass > 1e-5f) {
                cands.push_back(std::move(ct));
              }
            }
          }
        }
      }

      std::sort(cands.begin(), cands.end(), [](const CandidateThought& a, const CandidateThought& b) {
        return a.node.specificity > b.node.specificity;
      });
      std::sort(xi_cands.begin(), xi_cands.end(),
                [](const CandidateThought& a, const CandidateThought& b) {
                  return a.node.specificity > b.node.specificity;
                });

      const int keep_xi = std::min<int>({3, static_cast<int>(xi_cands.size()), max_thoughts / 3});
      const int keep_verb = std::min<int>(max_thoughts - keep_xi, static_cast<int>(cands.size()));
      std::vector<CandidateThought> selected;
      for (int i = 0; i < keep_verb; ++i) selected.push_back(std::move(cands[static_cast<std::size_t>(i)]));
      for (int i = 0; i < keep_xi; ++i) selected.push_back(std::move(xi_cands[static_cast<std::size_t>(i)]));

      // Sort selected intermediate thoughts left-to-right by (pos, peak_layer).
      std::sort(selected.begin(), selected.end(), [](const CandidateThought& a, const CandidateThought& b) {
        if (a.node.pos != b.node.pos) return a.node.pos < b.node.pos;
        return a.node.peak_layer < b.node.peak_layer;
      });

      // Assign IDs and exact 2.5D Autobrane coordinates!
      for (int i = 0; i < static_cast<int>(selected.size()); ++i) {
        auto& ct = selected[static_cast<std::size_t>(i)];
        ct.node.id = "t" + std::to_string(i);
        if (res.has_brane && brane.member->hidden_dim == H) {
          std::vector<float> z_u;
          if (project_residual_to_brane_z(*brane.bundle, *brane.member, ct.node.peak_layer,
                                          h_base_at(ct.peak_ci, ct.node.pos), true, z_u)) {
            float dummy_cos = 0.0f;
            map_z_to_brane_coords(*brane.bundle, z_u, ct.node.brane_lon, ct.node.brane_lat,
                                  ct.node.brane_top_concept, dummy_cos);
            ct.node.has_brane_pos = true;
          }
        }
      }

      // Build Output Node ("out") at (T - 1, L - 1).
      ThoughtNode out_node;
      out_node.id = "out";
      out_node.pos = T - 1;
      out_node.kind = "output";
      out_node.label = to_lower_trimmed(res.target_token_text);
      if (out_node.label.empty()) out_node.label = res.target_token_text;
      out_node.token_ids = {target_id};
      out_node.token_texts = {res.target_token_text};
      out_node.peak_layer = L - 1;
      out_node.peak_score = res.target_base_prob;
      out_node.layer_curve.assign(static_cast<std::size_t>(nC), 0.0f);
      for (int ci = 0; ci < nC; ++ci) {
        const float* lg = base_logits.data() + static_cast<std::size_t>((T - 1) * nC + ci) * V;
        const float pr = std::exp(log_prob_of(lg, V, target_id));
        out_node.layer_curve[static_cast<std::size_t>(ci)] = pr;
        out_node.total_mass += pr;
      }
      if (res.has_brane && brane.member->hidden_dim == H) {
        std::vector<float> z_o;
        if (project_residual_to_brane_z(*brane.bundle, *brane.member, L - 1,
                                        h_base_at(nC - 1, T - 1), true, z_o)) {
          float dummy_cos = 0.0f;
          map_z_to_brane_coords(*brane.bundle, z_o, out_node.brane_lon, out_node.brane_lat,
                                out_node.brane_top_concept, dummy_cos);
          out_node.has_brane_pos = true;
        }
      }

      // Helper to evaluate a thought `w`'s curve & mass given captured residuals `[nC, T, H]`.
      auto eval_thought_curve = [&](const CandidateThought& w, const std::vector<float>& cap_res,
                                    const std::vector<float>& cap_logits,
                                    std::vector<float>& curve_out) -> float {
        curve_out.assign(static_cast<std::size_t>(nC), 0.0f);
        float mass = 0.0f;
        if (w.dir_probe || w.node.kind == "xi_atom") {
          const int lim = (w.node.kind == "xi_atom") ? nC : interior_nC;
          for (int ci = 0; ci < nC; ++ci) {
            const float* hs = cap_res.data() +
                              (static_cast<std::size_t>(ci) * T + static_cast<std::size_t>(w.node.pos)) * H;
            const double hn = norm_f32(hs, H);
            const float act = (hn > 1e-8)
                                  ? std::max(0.0f, static_cast<float>(dot_f32(hs, w.dir.data(), H) / hn))
                                  : 0.0f;
            curve_out[static_cast<std::size_t>(ci)] = act;
            if (ci < lim) mass += act;
          }
        } else {
          for (int ci = 0; ci < nC; ++ci) {
            const float* lg = cap_logits.data() +
                              (static_cast<std::size_t>(ci) * T + static_cast<std::size_t>(w.node.pos)) * V;
            float p_sum = 0.0f;
            for (int32_t tid : w.node.token_ids) {
              p_sum += std::exp(log_prob_of(lg, V, tid));
            }
            curve_out[static_cast<std::size_t>(ci)] = p_sum;
            if (ci < interior_nC) mass += p_sum;
          }
        }
        return mass;
      };

      // 5. Measure causal edges u -> w with analytical geometry subtraction & matched-norm controls!
      bool any_multi_layer = false;
      for (int ui = 0; ui < static_cast<int>(selected.size()); ++ui) {
        if (cancel.load()) throw std::runtime_error("Thought Chain cancelled");
        auto& u = selected[static_cast<std::size_t>(ui)];

        // Determine active interior layer band for thought u so downstream attention blocks see the lesion.
        int l_start = cap_layers.front();
        int l_end = cap_layers.back();
        for (int ci = 0; ci < interior_nC; ++ci) {
          if (u.node.layer_curve[ci] >= 0.15f * std::max(u.node.peak_score, 1e-4f)) {
            l_start = cap_layers[static_cast<std::size_t>(ci)];
            break;
          }
        }
        const int margin_layers = std::max(1, L / 10);
        l_start = std::min(l_start, std::max(0, u.node.peak_layer - margin_layers));
        if (L >= 2) l_start = std::min(l_start, L - 2);

        // Knockout forward pass
        PatchedForwardReq ko_req;
        ko_req.token_ids = rb.token_ids;
        ko_req.patch_layer = l_start;
        ko_req.patch_layer_end = l_end;
        ko_req.patch_pos = u.node.pos;
        ko_req.delta_vec = u.dir;
        ko_req.scale = 1.0f;
        ko_req.directional_ablate = true;
        ko_req.capture_layers = cap_layers;
        ko_req.return_logits = true;
        ko_req.logits_pos = T - 1;
        const PatchedForwardResult ko_res = b.eval_patched_forward(ko_req);
        if (!ko_res.supported) {
          throw std::runtime_error("Backend does not support patched forward for Thought Chain");
        }
        if (ko_res.used_multi_layer_stream) any_multi_layer = true;

        // Matched-norm orthogonal random direction control!
        const std::vector<float> rand_dir =
            make_orthogonal_random_unit(u.dir, fnv1a_64(req.prompt + ":" + u.node.id));
        const float* h_peak_u = h_base_at(u.peak_ci, u.node.pos);
        const float removed_mag = std::max(0.0f, static_cast<float>(dot_f32(h_peak_u, u.dir.data(), H)));
        const float rand_dot = static_cast<float>(dot_f32(h_peak_u, rand_dir.data(), H));
        std::vector<float> ctrl_dir = rand_dir;
        if (rand_dot < 0.0f) {
          for (float& x : ctrl_dir) x = -x;
        }
        // Match exact L2 removal magnitude cleanly (additive delta when rand projection is tiny).
        PatchedForwardReq ctrl_req = ko_req;
        ctrl_req.delta_vec = ctrl_dir;
        if (std::abs(rand_dot) >= 0.25f * removed_mag && removed_mag > 1e-5f) {
          ctrl_req.directional_ablate = true;
          ctrl_req.scale = std::clamp(removed_mag / std::max(std::abs(rand_dot), 1e-5f), 0.1f, 3.0f);
        } else {
          ctrl_req.directional_ablate = false;
          ctrl_req.patch_layer = u.node.peak_layer;
          ctrl_req.patch_layer_end = u.node.peak_layer;
          ctrl_req.scale = -removed_mag;
        }
        const PatchedForwardResult ctrl_res = b.eval_patched_forward(ctrl_req);

        const std::size_t need_cap_elems =
            static_cast<std::size_t>(nC) * static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
        if (!ctrl_res.supported || ko_res.num_tokens != T || ctrl_res.num_tokens != T ||
            ko_res.captured_residuals.size() < need_cap_elems ||
            ctrl_res.captured_residuals.size() < need_cap_elems) {
          throw std::runtime_error(
              "Patched forward returned truncated residuals for Thought Chain (prompt length " +
              std::to_string(T) + " may exceed backend prefill chunk limit)");
        }

        // Causal masking sanity check: positions strictly before pos_u must not drift!
        float max_pre_drift = 0.0f;
        const int last_ci = nC - 1;
        for (int t = 0; t < u.node.pos; ++t) {
          const float* hb = h_base_at(last_ci, t);
          const float* hk = ko_res.captured_residuals.data() +
                            (static_cast<std::size_t>(last_ci) * static_cast<std::size_t>(T) +
                             static_cast<std::size_t>(t)) *
                                static_cast<std::size_t>(H);
          double diff_sq = 0.0, base_sq = 0.0;
          for (int i = 0; i < H; ++i) {
            const double d = static_cast<double>(hk[i] - hb[i]);
            diff_sq += d * d;
            base_sq += static_cast<double>(hb[i]) * hb[i];
          }
          if (base_sq > 1e-10) {
            max_pre_drift = std::max(max_pre_drift, static_cast<float>(std::sqrt(diff_sq / base_sq)));
          }
        }
        u.node.pre_pos_max_drift = max_pre_drift;

        // Batch-project captured residuals at all downstream positions needed by verbal thoughts.
        const std::vector<float> ko_logits =
            b.project_residuals_to_logits(ko_res.captured_residuals, nC * T);
        const std::vector<float> ctrl_logits =
            b.project_residuals_to_logits(ctrl_res.captured_residuals, nC * T);
        const std::size_t need_logit_elems =
            static_cast<std::size_t>(nC) * static_cast<std::size_t>(T) * static_cast<std::size_t>(V);
        if (ko_logits.size() < need_logit_elems || ctrl_logits.size() < need_logit_elems) {
          throw std::runtime_error("Projected logits incomplete during Thought Chain knockout");
        }

        // Analytical same-position geometric edit (zero extra forward pass!) for pos_w == pos_u.
        std::vector<float> geo_vecs(static_cast<std::size_t>(nC) * H, 0.0f);
        for (int ci = 0; ci < nC; ++ci) {
          const float* hb = h_base_at(ci, u.node.pos);
          float* gd = geo_vecs.data() + static_cast<std::size_t>(ci) * H;
          const int l = cap_layers[static_cast<std::size_t>(ci)];
          const bool in_band =
              ko_res.used_multi_layer_stream ? (l >= l_start && l <= l_end) : (l == u.node.peak_layer);
          const float d_u = in_band ? std::max(0.0f, static_cast<float>(dot_f32(hb, u.dir.data(), H))) : 0.0f;
          for (int i = 0; i < H; ++i) gd[i] = hb[i] - d_u * u.dir[static_cast<std::size_t>(i)];
        }
        const std::vector<float> geo_logits = b.project_residuals_to_logits(geo_vecs, nC);
        if (geo_logits.size() < static_cast<std::size_t>(nC) * static_cast<std::size_t>(V)) {
          throw std::runtime_error("Projected geometric-edit logits incomplete in Thought Chain");
        }

        // Measure edge u -> w for every downstream/same-pos intermediate thought w != u.
        for (int wi = 0; wi < static_cast<int>(selected.size()); ++wi) {
          if (wi == ui) continue;
          const auto& w = selected[static_cast<std::size_t>(wi)];
          if (w.node.pos < u.node.pos) continue;

          std::vector<float> ko_curve, ctrl_curve;
          const float m_base = std::max(w.node.total_mass, 1e-9f);
          const float m_ko = eval_thought_curve(w, ko_res.captured_residuals, ko_logits, ko_curve);
          const float m_ctrl = eval_thought_curve(w, ctrl_res.captured_residuals, ctrl_logits, ctrl_curve);

          float m_geo = m_base;
          if (w.node.pos == u.node.pos) {
            m_geo = 0.0f;
            if (w.dir_probe || w.node.kind == "xi_atom") {
              const int lim = (w.node.kind == "xi_atom") ? nC : interior_nC;
              for (int ci = 0; ci < lim; ++ci) {
                const float* gd = geo_vecs.data() + static_cast<std::size_t>(ci) * H;
                const double gn = norm_f32(gd, H);
                m_geo += (gn > 1e-8)
                             ? std::max(0.0f, static_cast<float>(dot_f32(gd, w.dir.data(), H) / gn))
                             : 0.0f;
              }
            } else {
              for (int ci = 0; ci < interior_nC; ++ci) {
                const float* glg = geo_logits.data() + static_cast<std::size_t>(ci) * V;
                for (int32_t tid : w.node.token_ids) m_geo += std::exp(log_prob_of(glg, V, tid));
              }
            }
          }

          const float raw_drop = (m_base - m_ko) / m_base;
          const float geo_drop = (m_base - m_geo) / m_base;
          const float causal_eff = (m_geo - m_ko) / m_base;
          const float ctrl_eff = (m_base - m_ctrl) / m_base;
          const bool clears =
              (std::abs(causal_eff) >= 0.08f && std::abs(causal_eff) >= 2.0f * std::max(std::abs(ctrl_eff), 0.015f));

          if (std::abs(causal_eff) >= 0.05f || clears) {
            ThoughtEdge edge;
            edge.src_id = u.node.id;
            edge.dst_id = w.node.id;
            edge.causal_effect = causal_eff;
            edge.raw_drop = raw_drop;
            edge.geometry_drop = geo_drop;
            edge.control_effect = ctrl_eff;
            edge.clears_control = clears;
            edge.dst_curve_after_ko = std::move(ko_curve);
            res.edges.push_back(std::move(edge));
          }
        }

        // Measure direct edge u -> out (final output token log-prob drop!).
        if (static_cast<int>(ko_res.logits.size()) >= V) {
          const float ko_lp = log_prob_of(ko_res.logits.data(), V, target_id);
          const float ctrl_lp = (static_cast<int>(ctrl_res.logits.size()) >= V)
                                    ? log_prob_of(ctrl_res.logits.data(), V, target_id)
                                    : target_logp_base;
          u.node.output_delta_logp = ko_lp - target_logp_base;
          u.node.ctrl_delta_logp = ctrl_lp - target_logp_base;
          u.node.clears_output_ctrl =
              (std::abs(u.node.output_delta_logp) >= 0.12f &&
               std::abs(u.node.output_delta_logp) >=
                   2.0f * std::max(std::abs(u.node.ctrl_delta_logp), 0.03f));

          // Normalize output edge onto comparable probability-drop scale for rendering.
          const float out_p_ko = std::exp(ko_lp);
          const float out_p_ctrl = std::exp(ctrl_lp);
          const float denom_p = std::max(res.target_base_prob, 1e-4f);
          ThoughtEdge oe;
          oe.src_id = u.node.id;
          oe.dst_id = "out";
          oe.causal_effect = (res.target_base_prob - out_p_ko) / denom_p;
          oe.raw_drop = oe.causal_effect;
          oe.geometry_drop = 0.0f;
          oe.control_effect = (res.target_base_prob - out_p_ctrl) / denom_p;
          oe.clears_control = u.node.clears_output_ctrl;
          oe.dst_curve_after_ko.assign(static_cast<std::size_t>(nC), 0.0f);
          for (int ci = 0; ci < nC; ++ci) {
            const float* lg =
                ko_logits.data() +
                (static_cast<std::size_t>(ci) * static_cast<std::size_t>(T) +
                 static_cast<std::size_t>(T - 1)) *
                    static_cast<std::size_t>(V);
            oe.dst_curve_after_ko[static_cast<std::size_t>(ci)] = std::exp(log_prob_of(lg, V, target_id));
          }
          if (std::abs(u.node.output_delta_logp) >= 0.06f || oe.clears_control) {
            res.edges.push_back(std::move(oe));
          }
        }
      }

      res.knockout_mode = any_multi_layer ? "stream_multi_layer" : "peak_layer";
      for (auto& ct : selected) res.nodes.push_back(std::move(ct.node));
      res.nodes.push_back(std::move(out_node));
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

// ── 4. Space View C (ξ Non-Verbal Atom Elevation over 2D Vocabulary Floor) ───────────────────────

SpaceAtomsResult CausalLensService::compute_space_atoms(const std::string& model_id, int max_atoms) {
  const auto t0 = std::chrono::steady_clock::now();
  SpaceAtomsResult res;
  res.model_id = model_id;

  std::vector<ConceptAtom> atoms;
  try {
    for (auto& a : concepts_.list_atoms(model_id, std::nullopt, /*include_directions=*/true)) {
      if (a.status == ConceptStatus::Machinery) continue;
      if (!a.direction.empty()) atoms.push_back(std::move(a));
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
    return res;
  }

  // Prioritize verified & xeno atoms first, then highest AUROC.
  auto rank_status = [](ConceptStatus st) -> int {
    if (st == ConceptStatus::Xeno) return 3;
    if (st == ConceptStatus::Verified) return 2;
    if (st == ConceptStatus::Candidate) return 1;
    return 0;
  };
  std::sort(atoms.begin(), atoms.end(), [&](const ConceptAtom& a, const ConceptAtom& b) {
    if (rank_status(a.status) != rank_status(b.status)) return rank_status(a.status) > rank_status(b.status);
    return a.heldout_auroc > b.heldout_auroc;
  });
  const int limit = std::clamp(max_atoms, 1, 256);
  if (static_cast<int>(atoms.size()) > limit) atoms.resize(static_cast<std::size_t>(limit));

  if (atoms.empty()) {
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  // Only invoke GPU lm_head projection if the model is ALREADY loaded and idle (never force a slow swap or block Space view!).
  try {
    (void)coord_.try_with_loaded_model(model_id, /*wait_lock=*/false, [&](ModelBackend& b) {
      const int H = b.info().hidden_dim;
      std::vector<int> valid_idx;
      std::vector<float> flat_dirs;
      for (int i = 0; i < static_cast<int>(atoms.size()); ++i) {
        if (static_cast<int>(atoms[static_cast<std::size_t>(i)].direction.size()) == H) {
          valid_idx.push_back(i);
          flat_dirs.insert(flat_dirs.end(), atoms[static_cast<std::size_t>(i)].direction.begin(),
                           atoms[static_cast<std::size_t>(i)].direction.end());
        }
      }
      if (valid_idx.empty()) return;

      const int n_valid = static_cast<int>(valid_idx.size());
      const std::vector<float> logits = b.project_residuals_to_logits(flat_dirs, n_valid);
      if (logits.empty()) return;
      const int V = static_cast<int>(logits.size() / static_cast<std::size_t>(n_valid));

      for (int vi = 0; vi < n_valid; ++vi) {
        const auto& atom = atoms[static_cast<std::size_t>(valid_idx[static_cast<std::size_t>(vi)])];
        const float* row = logits.data() + static_cast<std::size_t>(vi) * V;

        // Compute exact z-score / normalized cosine proxy of nearest vocabulary tokens.
        double sum_sq = 0.0;
        for (int v = 0; v < V; ++v) {
          if (std::isfinite(row[v])) sum_sq += static_cast<double>(row[v]) * row[v];
        }
        const double row_rms = std::sqrt(sum_sq / std::max(1, V));
        const auto top8 = topk_indices(row, V, 8);

        SpaceAtomPoint pt;
        pt.atom_id = atom.atom_id;
        pt.label = !atom.label.empty() ? atom.label : atom.atom_id;
        pt.status = concept_status_to_string(atom.status);
        pt.auroc = atom.heldout_auroc;
        pt.layer = atom.peak_layer;

        float top_logit = top8.empty() ? 0.0f : top8[0].second;
        // Convert peak logit concentration (top / (top + 3*rms)) to calibrated [0..1] word-alignment score.
        const float word_align =
            (row_rms > 1e-6 && top_logit > 0.0f)
                ? std::clamp(static_cast<float>(top_logit / (top_logit + 4.5 * row_rms)), 0.0f, 0.98f)
                : 0.25f;
        // Verified xeno atoms sit higher above the verbal floor when word alignment is weak!
        pt.max_word_cos = word_align;
        pt.elevation = std::clamp(1.0f - word_align, 0.08f, 1.0f);

        double w_sum = 0.0;
        for (const auto& [tid, lg] : top8) {
          const float w = std::exp(std::clamp((lg - top_logit) * 0.5f, -12.0f, 0.0f));
          pt.nearest_token_ids.push_back(tid);
          pt.nearest_token_texts.push_back(b.decode_token_text(tid));
          pt.nearest_weights.push_back(w);
          w_sum += static_cast<double>(w);
        }
        if (w_sum > 1e-8) {
          for (float& w : pt.nearest_weights) w = static_cast<float>(w / w_sum);
        }
        res.atoms.push_back(std::move(pt));
      }
    });
  } catch (const std::exception& ex) {
    spdlog::warn("CausalLensService::compute_space_atoms GPU fallback: {}", ex.what());
  }

  // Fallback metadata-only points when model is in Standby (no VRAM swap required!)
  if (res.atoms.empty()) {
    for (const auto& atom : atoms) {
      SpaceAtomPoint pt;
      pt.atom_id = atom.atom_id;
      pt.label = !atom.label.empty() ? atom.label : atom.atom_id;
      pt.status = concept_status_to_string(atom.status);
      pt.auroc = atom.heldout_auroc;
      pt.layer = atom.peak_layer;
      pt.max_word_cos = (atom.status == ConceptStatus::Xeno) ? 0.18f : 0.45f;
      pt.elevation = 1.0f - pt.max_word_cos;
      for (const auto& ex : atom.exemplars) {
        if (!ex.marked_token.empty()) {
          pt.nearest_token_texts.push_back(ex.marked_token);
          pt.nearest_weights.push_back(std::max(0.1f, ex.activation));
        }
      }
      res.atoms.push_back(std::move(pt));
    }
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

// ── JSON Serializers ──────────────────────────────────────────────────────────────────────────────

namespace {
std::vector<std::string> sanitize_vec(const std::vector<std::string>& v) {
  std::vector<std::string> out;
  out.reserve(v.size());
  for (const auto& s : v) out.push_back(sanitize_utf8(s));
  return out;
}
}  // namespace

nlohmann::json CausalLensService::swap_result_to_json(const SwapPatchResult& res) {
  json cells_arr = json::array();
  for (const auto& c : res.cells) {
    cells_arr.push_back({
        {"layer", c.layer},
        {"pos", c.pos},
        {"recovery", c.recovery},
        {"patched_gap", c.patched_gap},
        {"brane_energy_frac", c.brane_energy_frac},
        {"delta_norm", c.delta_norm},
        {"donor_top_tok", sanitize_utf8(c.donor_top_tok)},
        {"receiver_top_tok", sanitize_utf8(c.receiver_top_tok)},
        {"top_brane_gain", sanitize_utf8(c.top_brane_gain)},
        {"top_brane_drop", sanitize_utf8(c.top_brane_drop)},
        {"skipped_identical", c.skipped_identical},
    });
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"direction", res.direction},
      {"subspace_mode", res.subspace_mode},
      {"aligned_exact", res.aligned_exact},
      {"has_brane", res.has_brane},
      {"brane_k_dim", res.brane_k_dim},
      {"first_diff_pos", res.first_diff_pos},
      {"target_a_id", res.target_a_id},
      {"target_b_id", res.target_b_id},
      {"target_a_text", sanitize_utf8(res.target_a_text)},
      {"target_b_text", sanitize_utf8(res.target_b_text)},
      {"baseline_gap_a", res.baseline_gap_a},
      {"baseline_gap_b", res.baseline_gap_b},
      {"final_cell_recovery", res.final_cell_recovery},
      {"layers", res.layers},
      {"donor_tokens", sanitize_vec(res.donor_tokens)},
      {"receiver_tokens", sanitize_vec(res.receiver_tokens)},
      {"cells", std::move(cells_arr)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::swap_inspect_to_json(const SwapCellInspectResult& res) {
  auto tok_arr = [](const std::vector<std::pair<std::string, float>>& v) {
    json a = json::array();
    for (const auto& [t, p] : v) a.push_back({{"token", sanitize_utf8(t)}, {"prob", p}});
    return a;
  };
  auto concept_arr = [](const std::vector<SwapBraneConceptDelta>& v) {
    json a = json::array();
    for (const auto& c : v) {
      a.push_back({{"concept_id", c.concept_id},
                   {"name", sanitize_utf8(c.name)},
                   {"delta_cos", c.delta_cos},
                   {"lon", c.lon},
                   {"lat", c.lat}});
    }
    return a;
  };
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"layer", res.layer},
      {"pos", res.pos},
      {"subspace_mode", res.subspace_mode},
      {"recovery", res.recovery},
      {"brane_energy_frac", res.brane_energy_frac},
      {"brane_k_dim", res.brane_k_dim},
      {"top_patched_tokens", tok_arr(res.top_patched_tokens)},
      {"top_baseline_tokens", tok_arr(res.top_baseline_tokens)},
      {"top_risen_concepts", concept_arr(res.top_risen_concepts)},
      {"top_fallen_concepts", concept_arr(res.top_fallen_concepts)},
      {"pin_armed", res.pin_armed},
      {"pin_label", sanitize_utf8(res.pin_label)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::logit_race_to_json(const LogitRaceResult& res) {
  json steps_arr = json::array();
  for (const auto& s : res.steps) {
    steps_arr.push_back({
        {"layer", s.layer},
        {"label", sanitize_utf8(s.label)},
        {"delta_logits", {s.delta_logits[0], s.delta_logits[1], s.delta_logits[2]}},
        {"cum_logits", {s.cum_logits[0], s.cum_logits[1], s.cum_logits[2]}},
        {"delta_margin_r1", s.delta_margin_r1},
        {"delta_margin_r2", s.delta_margin_r2},
        {"cum_margin_r1", s.cum_margin_r1},
        {"cum_margin_r2", s.cum_margin_r2},
        {"brane_margin_r1", s.brane_margin_r1},
        {"brane_margin_r2", s.brane_margin_r2},
        {"oob_margin_r1", s.oob_margin_r1},
        {"oob_margin_r2", s.oob_margin_r2},
        {"brane_energy_frac", s.brane_energy_frac},
        {"top_brane_concept", sanitize_utf8(s.top_brane_concept)},
        {"top_brane_cos", s.top_brane_cos},
        {"top_xi_atom_id", sanitize_utf8(s.top_xi_atom_id)},
        {"top_xi_label", sanitize_utf8(s.top_xi_label)},
        {"xi_margin_r1", s.xi_margin_r1},
        {"xi_margin_r2", s.xi_margin_r2},
        {"write_norm", s.write_norm},
    });
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"token_pos", res.token_pos},
      {"token_text", sanitize_utf8(res.token_text)},
      {"prompt_tokens", sanitize_vec(res.prompt_tokens)},
      {"candidate_ids", {res.candidate_ids[0], res.candidate_ids[1], res.candidate_ids[2]}},
      {"candidate_texts", {sanitize_utf8(res.candidate_texts[0]),
                           sanitize_utf8(res.candidate_texts[1]),
                           sanitize_utf8(res.candidate_texts[2])}},
      {"actual_final_logits",
       {res.actual_final_logits[0], res.actual_final_logits[1], res.actual_final_logits[2]}},
      {"actual_final_probs",
       {res.actual_final_probs[0], res.actual_final_probs[1], res.actual_final_probs[2]}},
      {"exactness_error", res.exactness_error},
      {"has_brane", res.has_brane},
      {"brane_k_dim", res.brane_k_dim},
      {"steps", std::move(steps_arr)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::thought_chain_to_json(const ThoughtChainResult& res) {
  json nodes_arr = json::array();
  for (const auto& n : res.nodes) {
    nodes_arr.push_back({
        {"id", sanitize_utf8(n.id)},
        {"pos", n.pos},
        {"kind", sanitize_utf8(n.kind)},
        {"label", sanitize_utf8(n.label)},
        {"atom_id", sanitize_utf8(n.atom_id)},
        {"token_ids", n.token_ids},
        {"token_texts", sanitize_vec(n.token_texts)},
        {"peak_layer", n.peak_layer},
        {"peak_score", n.peak_score},
        {"total_mass", n.total_mass},
        {"specificity", n.specificity},
        {"layer_curve", n.layer_curve},
        {"has_brane_pos", n.has_brane_pos},
        {"brane_lon", n.brane_lon},
        {"brane_lat", n.brane_lat},
        {"brane_top_concept", sanitize_utf8(n.brane_top_concept)},
        {"output_delta_logp", n.output_delta_logp},
        {"ctrl_delta_logp", n.ctrl_delta_logp},
        {"clears_output_ctrl", n.clears_output_ctrl},
        {"pre_pos_max_drift", n.pre_pos_max_drift},
    });
  }
  json edges_arr = json::array();
  for (const auto& e : res.edges) {
    edges_arr.push_back({
        {"src_id", sanitize_utf8(e.src_id)},
        {"dst_id", sanitize_utf8(e.dst_id)},
        {"causal_effect", e.causal_effect},
        {"raw_drop", e.raw_drop},
        {"geometry_drop", e.geometry_drop},
        {"control_effect", e.control_effect},
        {"clears_control", e.clears_control},
        {"dst_curve_after_ko", e.dst_curve_after_ko},
    });
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"knockout_mode", res.knockout_mode},
      {"has_brane", res.has_brane},
      {"brane_k_dim", res.brane_k_dim},
      {"target_token_id", res.target_token_id},
      {"target_token_text", sanitize_utf8(res.target_token_text)},
      {"target_base_prob", res.target_base_prob},
      {"capture_layers", res.capture_layers},
      {"prompt_tokens", sanitize_vec(res.prompt_tokens)},
      {"nodes", std::move(nodes_arr)},
      {"edges", std::move(edges_arr)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::space_atoms_to_json(const SpaceAtomsResult& res) {
  json arr = json::array();
  for (const auto& a : res.atoms) {
    arr.push_back({
        {"atom_id", sanitize_utf8(a.atom_id)},
        {"label", sanitize_utf8(a.label)},
        {"status", sanitize_utf8(a.status)},
        {"auroc", a.auroc},
        {"elevation", a.elevation},
        {"max_word_cos", a.max_word_cos},
        {"layer", a.layer},
        {"nearest_token_ids", a.nearest_token_ids},
        {"nearest_token_texts", sanitize_vec(a.nearest_token_texts)},
        {"nearest_weights", a.nearest_weights},
    });
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"atoms", std::move(arr)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

// ── 5. Full Layer x Token Jacobian Readout Grid & Conceptual Attractions ───────────────────────────

JacobianGridResult CausalLensService::run_jacobian_grid(const JacobianGridReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  JacobianGridResult res;
  res.model_id = req.model_id;
  res.lens_requested = (req.lens == "logit") ? "logit" : "jacobian";
  res.hub_strip = req.hub_strip;

  if (req.prompt.empty()) {
    res.ok = false;
    res.error = "prompt is required";
    return res;
  }

  try {
    coord_.with_model(req.model_id, "jacobian_grid", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      const ModelInfo mi = b.info();
      const int L = (mi.num_layers > 0) ? mi.num_layers : 12;
      const int H = mi.hidden_dim;
      const int V = mi.vocab_size;
      const int top_k = std::clamp(req.top_k, 1, std::min(32, std::max(1, V)));
      const int stride = std::clamp(req.layer_stride, 1, std::max(1, L));

      // Optional greedy continuation before reading the whole sequence through the lens.
      std::string full_prompt = req.prompt;
      int n_prompt_est = 0;
      const auto prompt_ids_initial = b.encode_plain_text(req.prompt);
      n_prompt_est = static_cast<int>(prompt_ids_initial.size());

      if (req.generate_tokens > 0) {
        const auto tg0 = std::chrono::steady_clock::now();
        Prompt gp;
        gp.raw_text = req.prompt;
        gp.enable_thinking = false;
        GenerateParams gpar;
        gpar.max_new_tokens = std::clamp(req.generate_tokens, 1, 32);
        gpar.think_budget = 0;
        gpar.sampling.temperature = 0.0f;
        gpar.sampling.top_k = 1;
        gpar.stream_taps = false;
        gpar.enable_spec = false;
        std::string cont;
        b.generate(
            gp, gpar,
            [&](const TokenDelta& d) {
              if (!d.text.empty()) cont += d.text;
              return !cancel.load();
            },
            cancel);
        res.continuation = cont;
        full_prompt += cont;
        res.gen_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0)
                .count();
      }

      std::vector<int> all_layers(static_cast<std::size_t>(L));
      std::iota(all_layers.begin(), all_layers.end(), 0);

      ResidualExtractReq er;
      er.prompts = {full_prompt};
      er.layers = all_layers;
      er.pool = "all_tokens";
      er.readout = "final";
      er.cancel = &cancel;
      const ResidualBatch rb = b.extract_residuals(er);
      const int T_full = rb.num_items;
      if (T_full <= 0 || rb.num_layers != L || rb.hidden_dim != H) {
        throw std::runtime_error("Backend returned invalid residual trajectory for Jacobian grid");
      }

      const int max_pos = std::clamp(req.max_positions, 1, T_full);
      const int pos_start = T_full - max_pos;
      const int T = max_pos;

      res.token_ids.assign(rb.token_ids.begin() + pos_start, rb.token_ids.begin() + T_full);
      res.token_texts.assign(rb.token_texts.begin() + pos_start, rb.token_texts.begin() + T_full);
      if (n_prompt_est <= 0 || req.generate_tokens <= 0) {
        res.n_prompt = T;
      } else {
        res.n_prompt = std::clamp(n_prompt_est - pos_start, 0, T);
      }

      // Select displayed layers (always include final layer L-1 as "out").
      std::vector<int> sel_layers;
      for (int l = 0; l < L; l += stride) sel_layers.push_back(l);
      if (sel_layers.empty() || sel_layers.back() != L - 1) sel_layers.push_back(L - 1);
      res.layers = sel_layers;
      res.layer_labels.reserve(sel_layers.size());
      res.depth_bands.reserve(sel_layers.size());
      for (int l : sel_layers) {
        res.layer_labels.push_back(l == L - 1 ? "out" : ("L" + std::to_string(l)));
        res.depth_bands.push_back(RSLensPack::depth_band(l, L));
      }

      const RSLensPack* rs_pack = b.rs_lens_pack();
      const bool have_pack = (rs_pack != nullptr && rs_pack->loaded() && rs_pack->has_r());
      const bool use_j_pack = (res.lens_requested == "jacobian" && have_pack);
      res.has_jacobian_pack = have_pack;
      res.lens_used = use_j_pack ? "jacobian_r_pack" : "logit_direct";

      // Rearrange raw residuals from [T_full, L, H] into [L, T, H] for fast cache & batching.
      auto cache = std::make_shared<JacobianGridCache>();
      cache->model_id = req.model_id;
      cache->lens_used = res.lens_used;
      cache->hub_strip = req.hub_strip;
      cache->total_model_layers = L;
      cache->hidden_dim = H;
      cache->layers = sel_layers;
      cache->token_ids = rb.token_ids;
      cache->token_texts = rb.token_texts;
      cache->raw_all_layers.resize(static_cast<std::size_t>(L) * T_full * H);
      for (int t = 0; t < T_full; ++t) {
        for (int l = 0; l < L; ++l) {
          const float* src = rb.data.data() +
                             (static_cast<std::size_t>(t) * L + static_cast<std::size_t>(l)) * H;
          float* dst = cache->raw_all_layers.data() +
                       (static_cast<std::size_t>(l) * T_full + static_cast<std::size_t>(t)) * H;
          std::memcpy(dst, src, static_cast<std::size_t>(H) * sizeof(float));
        }
      }

      const int nL = static_cast<int>(sel_layers.size());
      cache->transported_grid.resize(static_cast<std::size_t>(nL) * T * H);
      res.cells.resize(static_cast<std::size_t>(nL) * T);

      std::vector<float> raw_slice(static_cast<std::size_t>(T) * H);
      std::vector<float> trans_slice(static_cast<std::size_t>(T) * H);
      std::vector<int> sort_idx;

      for (int li = 0; li < nL; ++li) {
        if (cancel.load()) throw std::runtime_error("Jacobian grid cancelled");
        const int l = sel_layers[static_cast<std::size_t>(li)];
        const float* layer_base =
            cache->raw_all_layers.data() +
            (static_cast<std::size_t>(l) * T_full + static_cast<std::size_t>(pos_start)) * H;
        std::memcpy(raw_slice.data(), layer_base, static_cast<std::size_t>(T) * H * sizeof(float));

        // Final layer (l == L - 1) is already in final_mix output basis; earlier layers use J_l.
        if (use_j_pack && l < L - 1 && l < rs_pack->layers()) {
          rs_pack->apply_r_batch(l, raw_slice, T, trans_slice, req.hub_strip, rs_pack->final_rms());
        } else {
          std::memcpy(trans_slice.data(), raw_slice.data(),
                      static_cast<std::size_t>(T) * H * sizeof(float));
        }

        std::memcpy(cache->transported_grid.data() + static_cast<std::size_t>(li) * T * H,
                    trans_slice.data(), static_cast<std::size_t>(T) * H * sizeof(float));

        const auto logits_batch = b.project_residuals_to_logits(trans_slice, T);
        const int V_eff = (T > 0) ? static_cast<int>(logits_batch.size() / static_cast<std::size_t>(T))
                                  : 0;
        if (V_eff <= 0) continue;
        if (static_cast<int>(sort_idx.size()) != V_eff) {
          sort_idx.resize(static_cast<std::size_t>(V_eff));
        }
        const int kk = std::min(top_k, V_eff);

        for (int t = 0; t < T; ++t) {
          const float* lg = logits_batch.data() + static_cast<std::size_t>(t) * V_eff;
          const auto probs = softmax_vec(lg, V_eff);
          double ent = 0.0;
          for (int v = 0; v < V_eff; ++v) {
            const double p = probs[static_cast<std::size_t>(v)];
            if (p > 1e-12) ent -= p * std::log(p);
          }

          std::iota(sort_idx.begin(), sort_idx.end(), 0);
          std::partial_sort(sort_idx.begin(), sort_idx.begin() + kk, sort_idx.end(),
                            [&](int a, int b_idx) { return lg[a] > lg[b_idx]; });

          JacobianGridCell cell;
          cell.layer = l;
          cell.pos = t;
          cell.entropy = static_cast<float>(ent);
          cell.top_k.reserve(static_cast<std::size_t>(kk));
          for (int k = 0; k < kk; ++k) {
            const int tid = sort_idx[static_cast<std::size_t>(k)];
            cell.top_k.push_back(JacobianGridTokenProb{
                tid, b.decode_token_text(tid), probs[static_cast<std::size_t>(tid)], lg[tid]});
          }
          res.cells[static_cast<std::size_t>(li) * T + t] = std::move(cell);
        }
      }

      {
        std::lock_guard<std::mutex> lk(jgrid_mu_);
        cache->run_id = next_jgrid_run_id_++;
        res.run_id = cache->run_id;
        jgrid_cache_[req.model_id] = std::move(cache);
      }
    });
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

JacobianRankResult CausalLensService::compute_jacobian_ranks(const JacobianRankReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  JacobianRankResult res;
  res.token_id = req.token_id;

  std::shared_ptr<JacobianGridCache> cache;
  {
    std::lock_guard<std::mutex> lk(jgrid_mu_);
    auto it = jgrid_cache_.find(req.model_id);
    if (it != jgrid_cache_.end()) cache = it->second;
  }
  if (!cache || cache->layers.empty() || cache->hidden_dim <= 0) {
    res.ok = false;
    res.error = "Run the Jacobian grid first before computing pinned token ranks";
    return res;
  }

  const int nL = static_cast<int>(cache->layers.size());
  const int H = cache->hidden_dim;
  const int T = static_cast<int>(cache->transported_grid.size() /
                                 (static_cast<std::size_t>(nL) * static_cast<std::size_t>(H)));
  if (T <= 0) {
    res.ok = false;
    res.error = "Cached grid is empty";
    return res;
  }

  try {
    coord_.with_model(req.model_id, "jacobian_ranks", [&](ModelBackend& b, std::atomic<bool>& cancel) {
      res.token_text = b.decode_token_text(req.token_id);
      res.num_layers = nL;
      res.num_pos = T;
      res.ranks.assign(static_cast<std::size_t>(nL) * T, 1);
      res.probs.assign(static_cast<std::size_t>(nL) * T, 0.0f);

      for (int li = 0; li < nL; ++li) {
        if (cancel.load()) throw std::runtime_error("Rank computation cancelled");
        const float* layer_ptr =
            cache->transported_grid.data() + static_cast<std::size_t>(li) * T * H;
        const auto logits_batch = b.project_residuals_to_logits(
            std::span<const float>(layer_ptr, static_cast<std::size_t>(T) * H), T);
        const int V_eff = static_cast<int>(logits_batch.size() / static_cast<std::size_t>(T));
        if (V_eff <= 0 || req.token_id < 0 || req.token_id >= V_eff) continue;

        for (int t = 0; t < T; ++t) {
          const float* lg = logits_batch.data() + static_cast<std::size_t>(t) * V_eff;
          const float target_lg = lg[req.token_id];
          int rank = 1;
          float max_lg = lg[0];
          for (int v = 0; v < V_eff; ++v) {
            if (lg[v] > target_lg) ++rank;
            if (lg[v] > max_lg) max_lg = lg[v];
          }
          double sum_exp = 0.0;
          for (int v = 0; v < V_eff; ++v) {
            sum_exp += std::exp(static_cast<double>(lg[v] - max_lg));
          }
          const float prob = static_cast<float>(
              std::exp(static_cast<double>(target_lg - max_lg)) / std::max(sum_exp, 1e-12));
          res.ranks[static_cast<std::size_t>(li) * T + t] = rank;
          res.probs[static_cast<std::size_t>(li) * T + t] = prob;
        }
      }
    });
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

JacobianCellReadsResult CausalLensService::compute_jacobian_cell_reads(
    const JacobianCellReadsReq& req) {
  const auto t0 = std::chrono::steady_clock::now();
  JacobianCellReadsResult res;
  res.model_id = req.model_id;
  res.layer = req.layer;
  res.pos = req.pos;
  res.scope = (req.scope == "cumulative") ? "cumulative" : "layer";

  std::shared_ptr<JacobianGridCache> cache;
  const std::string cache_key =
      std::to_string(req.layer) + ":" + std::to_string(req.pos) + ":" + res.scope;
  {
    std::lock_guard<std::mutex> lk(jgrid_mu_);
    auto it = jgrid_cache_.find(req.model_id);
    if (it != jgrid_cache_.end()) {
      cache = it->second;
      auto cit = cache->cell_reads_cache.find(cache_key);
      if (cit != cache->cell_reads_cache.end()) {
        return cit->second;
      }
    }
  }

  if (!cache || cache->token_ids.empty() || cache->hidden_dim <= 0) {
    res.ok = false;
    res.error = "Run the Jacobian grid first";
    return res;
  }

  const int L = cache->total_model_layers;
  const int H = cache->hidden_dim;
  const int T_full = static_cast<int>(cache->token_ids.size());
  const int nL_grid = static_cast<int>(cache->layers.size());
  const int T_grid = static_cast<int>(cache->transported_grid.size() /
                                      (static_cast<std::size_t>(nL_grid) * H));
  const int pos_start = T_full - T_grid;
  const int l = std::clamp(req.layer, 0, L - 1);
  const int grid_pos = std::clamp(req.pos, 0, std::max(0, T_grid - 1));
  const int full_pos = pos_start + grid_pos;

  res.layer = l;
  res.pos = grid_pos;
  res.pos_text = (full_pos < static_cast<int>(cache->token_texts.size()))
                     ? cache->token_texts[static_cast<std::size_t>(full_pos)]
                     : "";
  res.depth_band = RSLensPack::depth_band(l, L);

  if (l == 0 || grid_pos == 0) {
    res.method = (l == 0) ? "input_embedding" : "causal_ablation";
    res.self_share = 1.0f;
    JacobianCellReadSource self_s;
    self_s.pos = grid_pos;
    self_s.token_text = res.pos_text;
    self_s.is_self = true;
    self_s.share = 1.0f;
    self_s.norm = 1.0f;
    res.sources.push_back(std::move(self_s));
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  auto raw_at = [&](int layer_idx, int full_t) -> const float* {
    return cache->raw_all_layers.data() +
           (static_cast<std::size_t>(layer_idx) * T_full + static_cast<std::size_t>(full_t)) * H;
  };

  const float* h_cur = raw_at(l, full_pos);
  const float* h_prev = raw_at(l - 1, full_pos);
  std::vector<float> write_vec(static_cast<std::size_t>(H));
  for (int d = 0; d < H; ++d) write_vec[static_cast<std::size_t>(d)] = h_cur[d] - h_prev[d];
  const double prev_norm = std::max(norm_f32(h_prev, H), 1e-8);
  const double write_norm = norm_f32(write_vec.data(), H);
  res.write_strength = static_cast<float>(write_norm / prev_norm);

  try {
    coord_.with_model(
        req.model_id, "jacobian_cell_reads", [&](ModelBackend& b, std::atomic<bool>& cancel) {
          const int max_src = std::clamp(req.max_sources, 1, 24);
          const int g_start = std::max(0, grid_pos - max_src);
          const int patch_l = (res.scope == "cumulative") ? 0 : (l - 1);

          struct RawSrc {
            int grid_s = 0;
            bool is_self = false;
            float norm = 0.0f;
            std::vector<float> delta;
          };
          std::vector<RawSrc> collected;
          std::vector<float> sum_cross(static_cast<std::size_t>(H), 0.0f);
          bool used_patched = false;

          for (int gs = g_start; gs < grid_pos; ++gs) {
            if (cancel.load()) throw std::runtime_error("Cell reads cancelled");
            const int fs = pos_start + gs;
            const float* src_h = raw_at(patch_l, fs);
            std::vector<float> unit_dir(src_h, src_h + H);
            if (!normalize_unit(unit_dir)) continue;

            PatchedForwardReq pr;
            pr.token_ids = cache->token_ids;
            pr.patch_layer = patch_l;
            pr.patch_layer_end = patch_l;
            pr.patch_pos = fs;
            pr.delta_vec = std::move(unit_dir);
            pr.scale = 1.0f;
            pr.directional_ablate = true;
            pr.capture_layers = {l};
            pr.return_logits = false;
            const PatchedForwardResult pat = b.eval_patched_forward(pr);
            if (!pat.supported ||
                pat.captured_residuals.size() < static_cast<std::size_t>(full_pos + 1) * H) {
              used_patched = false;
              collected.clear();
              break;
            }
            used_patched = true;
            const float* h_ab =
                pat.captured_residuals.data() + static_cast<std::size_t>(full_pos) * H;
            RawSrc item;
            item.grid_s = gs;
            item.delta.resize(static_cast<std::size_t>(H));
            for (int d = 0; d < H; ++d) {
              const float dv = h_cur[d] - h_ab[d];
              item.delta[static_cast<std::size_t>(d)] = dv;
              sum_cross[static_cast<std::size_t>(d)] += dv;
            }
            item.norm = static_cast<float>(norm_f32(item.delta.data(), H));
            collected.push_back(std::move(item));
          }

          if (used_patched) {
            res.method = "causal_ablation";
            // Residual self-contribution at position `grid_pos`
            RawSrc self_item;
            self_item.grid_s = grid_pos;
            self_item.is_self = true;
            self_item.delta.resize(static_cast<std::size_t>(H));
            for (int d = 0; d < H; ++d) {
              self_item.delta[static_cast<std::size_t>(d)] =
                  write_vec[static_cast<std::size_t>(d)] - sum_cross[static_cast<std::size_t>(d)];
            }
            self_item.norm = static_cast<float>(norm_f32(self_item.delta.data(), H));
            collected.push_back(std::move(self_item));
          } else {
            // Fallback for backends without eval_patched_forward: positive cosine alignment with write_vec
            res.method = "residual_fallback";
            for (int gs = g_start; gs <= grid_pos; ++gs) {
              const int fs = pos_start + gs;
              const float* sh = raw_at(patch_l, fs);
              const double sn = std::max(norm_f32(sh, H), 1e-8);
              const double wn = std::max(write_norm, 1e-8);
              const double align = std::max(0.0, dot_f32(sh, write_vec.data(), H) / (sn * wn));
              RawSrc item;
              item.grid_s = gs;
              item.is_self = (gs == grid_pos);
              item.norm = static_cast<float>(align * wn);
              item.delta.assign(sh, sh + H);
              collected.push_back(std::move(item));
            }
          }

          // Sort descending by contribution norm and compute normalized shares.
          double total_norm = 0.0;
          for (const auto& it : collected) total_norm += static_cast<double>(it.norm);
          const double inv_tot = total_norm > 1e-12 ? (1.0 / total_norm) : 0.0;
          std::sort(collected.begin(), collected.end(),
                    [](const RawSrc& a, const RawSrc& b_it) { return a.norm > b_it.norm; });

          // Keep top 8 sources for concept readout (`carries:`) + all shares for grid arcs.
          const int n_keep = std::min<int>(static_cast<int>(collected.size()), 12);
          std::vector<float> batch_in(static_cast<std::size_t>(n_keep) * H);
          std::vector<float> batch_out(static_cast<std::size_t>(n_keep) * H);
          const double target_rms = std::max(rms_f32(raw_at(L - 1, full_pos), H), 1e-3);

          for (int i = 0; i < n_keep; ++i) {
            std::memcpy(batch_in.data() + static_cast<std::size_t>(i) * H,
                        collected[static_cast<std::size_t>(i)].delta.data(),
                        static_cast<std::size_t>(H) * sizeof(float));
          }

          const RSLensPack* rs_pack = b.rs_lens_pack();
          const bool use_j = (cache->lens_used == "jacobian_r_pack" && rs_pack && rs_pack->loaded() &&
                              rs_pack->has_r() && l < L - 1 && l < rs_pack->layers());
          if (use_j) {
            rs_pack->apply_r_batch(l, batch_in, n_keep, batch_out, cache->hub_strip,
                                   rs_pack->final_rms());
          } else {
            for (int i = 0; i < n_keep; ++i) {
              float* dst = batch_out.data() + static_cast<std::size_t>(i) * H;
              const float* src = batch_in.data() + static_cast<std::size_t>(i) * H;
              const double r = std::max(rms_f32(src, H), 1e-8);
              const float sc = static_cast<float>(target_rms / r);
              for (int d = 0; d < H; ++d) dst[d] = src[d] * sc;
            }
          }

          const auto logits_batch = b.project_residuals_to_logits(batch_out, n_keep);
          const int V_eff =
              (n_keep > 0) ? static_cast<int>(logits_batch.size() / static_cast<std::size_t>(n_keep))
                           : 0;
          std::vector<int> idx(static_cast<std::size_t>(std::max(0, V_eff)));

          res.sources.reserve(collected.size());
          for (std::size_t i = 0; i < collected.size(); ++i) {
            const auto& item = collected[i];
            const int fs = pos_start + item.grid_s;
            JacobianCellReadSource s;
            s.pos = item.grid_s;
            s.is_self = item.is_self;
            s.token_text = (fs < static_cast<int>(cache->token_texts.size()))
                               ? cache->token_texts[static_cast<std::size_t>(fs)]
                               : "";
            s.norm = item.norm;
            s.share = static_cast<float>(static_cast<double>(item.norm) * inv_tot);
            if (s.is_self) res.self_share = s.share;

            if (static_cast<int>(i) < n_keep && V_eff > 0) {
              const float* lg = logits_batch.data() + i * static_cast<std::size_t>(V_eff);
              const int kk = std::min(5, V_eff);
              std::iota(idx.begin(), idx.end(), 0);
              std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                                [&](int a, int b_idx) { return lg[a] > lg[b_idx]; });
              s.carries.reserve(static_cast<std::size_t>(kk));
              for (int k = 0; k < kk; ++k) {
                s.carries.push_back(b.decode_token_text(idx[static_cast<std::size_t>(k)]));
              }
            }
            res.sources.push_back(std::move(s));
          }
        });
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  if (res.ok) {
    std::lock_guard<std::mutex> lk(jgrid_mu_);
    if (cache->cell_reads_cache.size() >= 64) cache->cell_reads_cache.clear();
    cache->cell_reads_cache[cache_key] = res;
  }
  return res;
}

JacobianTokenizeResult CausalLensService::tokenize_pin_text(const std::string& model_id,
                                                            const std::string& text) {
  JacobianTokenizeResult res;
  if (text.empty()) {
    res.ok = false;
    res.error = "text is required";
    return res;
  }
  try {
    coord_.with_model(model_id, "jacobian_tokenize", [&](ModelBackend& b, std::atomic<bool>&) {
      std::unordered_set<int32_t> seen;
      auto add_variant = [&](const std::string& v) {
        const auto ids = b.encode_plain_text(v);
        if (ids.empty()) return;
        const int32_t tid = ids.back();
        if (seen.insert(tid).second) {
          res.candidates.push_back(
              {tid, b.decode_token_text(tid), static_cast<int>(ids.size())});
        }
      };
      add_variant(" " + text);
      add_variant(text);
      if (!text.empty() && std::islower(static_cast<unsigned char>(text[0]))) {
        std::string cap = text;
        cap[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(cap[0])));
        add_variant(" " + cap);
        add_variant(cap);
      }
    });
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = ex.what();
  }
  return res;
}

nlohmann::json CausalLensService::jacobian_grid_to_json(const JacobianGridResult& res) {
  json cells_arr = json::array();
  for (const auto& c : res.cells) {
    json tk = json::array();
    for (const auto& t : c.top_k) {
      tk.push_back({{"id", t.id}, {"text", sanitize_utf8(t.text)}, {"prob", t.prob}, {"logit", t.logit}});
    }
    cells_arr.push_back({
        {"layer", c.layer},
        {"pos", c.pos},
        {"entropy", c.entropy},
        {"top_k", std::move(tk)},
    });
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"lens_requested", res.lens_requested},
      {"lens_used", res.lens_used},
      {"has_jacobian_pack", res.has_jacobian_pack},
      {"hub_strip", res.hub_strip},
      {"run_id", res.run_id},
      {"n_prompt", res.n_prompt},
      {"continuation", sanitize_utf8(res.continuation)},
      {"token_ids", res.token_ids},
      {"tokens", sanitize_vec(res.token_texts)},
      {"layers", res.layers},
      {"layer_labels", sanitize_vec(res.layer_labels)},
      {"depth_bands", sanitize_vec(res.depth_bands)},
      {"cells", std::move(cells_arr)},
      {"gen_ms", res.gen_ms},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::jacobian_rank_to_json(const JacobianRankResult& res) {
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"token_id", res.token_id},
      {"token_text", sanitize_utf8(res.token_text)},
      {"num_layers", res.num_layers},
      {"num_pos", res.num_pos},
      {"ranks", res.ranks},
      {"probs", res.probs},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::jacobian_cell_reads_to_json(const JacobianCellReadsResult& res) {
  json srcs = json::array();
  for (const auto& s : res.sources) {
    srcs.push_back({
        {"pos", s.pos},
        {"text", sanitize_utf8(s.token_text)},
        {"is_self", s.is_self},
        {"share", s.share},
        {"norm", s.norm},
        {"carries", sanitize_vec(s.carries)},
    });
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"model_id", res.model_id},
      {"layer", res.layer},
      {"pos", res.pos},
      {"pos_text", sanitize_utf8(res.pos_text)},
      {"scope", res.scope},
      {"method", res.method},
      {"depth_band", res.depth_band},
      {"write_strength", res.write_strength},
      {"self_share", res.self_share},
      {"sources", std::move(srcs)},
      {"elapsed_ms", res.elapsed_ms},
  };
}

nlohmann::json CausalLensService::jacobian_tokenize_to_json(const JacobianTokenizeResult& res) {
  json arr = json::array();
  for (const auto& c : res.candidates) {
    arr.push_back({{"id", c.id}, {"text", sanitize_utf8(c.text)}, {"n_pieces", c.n_pieces}});
  }
  return json{
      {"ok", res.ok},
      {"error", sanitize_utf8(res.error)},
      {"candidates", std::move(arr)},
  };
}

}  // namespace autobrane
