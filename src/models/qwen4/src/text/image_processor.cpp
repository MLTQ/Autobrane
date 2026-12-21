// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "text/image_processor.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb/stb_image.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwunner::text {
namespace {

inline std::uint16_t float_to_bf16_rn(float x) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const std::uint32_t lsb = (u >> 16) & 1u;
  const std::uint32_t rounding_bias = 0x7FFFu + lsb;
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  return static_cast<std::uint16_t>((u + rounding_bias) >> 16);
}

std::uint64_t hash_bytes_fnv1a(const std::uint8_t* data, std::size_t size) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  for (std::size_t i = 0; i < size; ++i) {
    h ^= static_cast<std::uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  h ^= static_cast<std::uint64_t>(size);
  h *= 1099511628211ULL;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

std::int32_t python_round(double v) noexcept {
  // Python round() uses round-half-to-even (IEEE-754 FE_TONEAREST).
  const double r = std::rint(v);
  return static_cast<std::int32_t>(r);
}

std::vector<std::uint8_t> base64_decode(std::string_view input, std::size_t max_bytes) {
  static constexpr std::array<std::int8_t, 256> kTable = [] {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(c - 'A');
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(26 + c - 'a');
    for (int c = '0'; c <= '9'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(52 + c - '0');
    t[static_cast<std::size_t>('+')] = 62;
    t[static_cast<std::size_t>('/')] = 63;
    t[static_cast<std::size_t>('-')] = 62;  // URL-safe base64 tolerance
    t[static_cast<std::size_t>('_')] = 63;
    return t;
  }();

  std::vector<std::uint8_t> out;
  out.reserve((input.size() / 4) * 3 + 3);
  std::uint32_t buf = 0;
  int bits = 0;
  for (unsigned char ch : input) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
    if (ch == '=') break;
    const std::int8_t val = kTable[ch];
    if (val < 0) {
      throw std::invalid_argument("invalid base64 character in image data");
    }
    buf = (buf << 6) | static_cast<std::uint32_t>(val);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() >= max_bytes) {
        throw std::invalid_argument("decoded image exceeds maximum size limit");
      }
      out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFFu));
    }
  }
  if (out.empty()) {
    throw std::invalid_argument("empty base64 image payload");
  }
  return out;
}

bool is_webp(const std::uint8_t* data, std::size_t size) noexcept {
  return size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
}

struct DecodedRgb {
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::vector<std::uint8_t> rgb;  // [height * width * 3]
};

bool try_decode_webp(const std::uint8_t* data, std::size_t size, DecodedRgb& out) {
  using WebPDecodeRGBFn = std::uint8_t* (*)(const std::uint8_t*, std::size_t, int*, int*);
  using WebPFreeFn = void (*)(void*);
  static void* lib = []() -> void* {
    void* h = dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libwebp.so", RTLD_LAZY | RTLD_LOCAL);
    return h;
  }();
  if (!lib) return false;
  static auto decode_rgb = reinterpret_cast<WebPDecodeRGBFn>(dlsym(lib, "WebPDecodeRGB"));
  static auto webp_free = reinterpret_cast<WebPFreeFn>(dlsym(lib, "WebPFree"));
  if (!decode_rgb || !webp_free) return false;
  int w = 0, h = 0;
  std::uint8_t* ptr = decode_rgb(data, size, &w, &h);
  if (!ptr || w <= 0 || h <= 0) {
    if (ptr) webp_free(ptr);
    return false;
  }
  out.width = w;
  out.height = h;
  out.rgb.assign(ptr, ptr + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U);
  webp_free(ptr);
  return true;
}

DecodedRgb decode_image_rgb(const std::uint8_t* data, std::size_t size) {
  if (!data || size == 0) {
    throw std::invalid_argument("empty image bytes");
  }
  DecodedRgb out;
  if (is_webp(data, size)) {
    if (try_decode_webp(data, size, out)) {
      return out;
    }
    throw std::invalid_argument("WebP image decoding failed (libwebp unavailable or corrupt image)");
  }
  int w = 0, h = 0, comp = 0;
  unsigned char* pixels =
      stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, /*desired_channels=*/3);
  if (!pixels || w <= 0 || h <= 0) {
    const char* reason = stbi_failure_reason();
    throw std::invalid_argument(std::string("failed to decode image: ") +
                                (reason ? reason : "unknown error"));
  }
  out.width = w;
  out.height = h;
  out.rgb.assign(pixels, pixels + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U);
  stbi_image_free(pixels);
  return out;
}

// PIL-compatible Catmull-Rom cubic filter (a = -0.5).
inline float bicubic_filter(float x) noexcept {
  x = std::fabs(x);
  if (x < 1.0f) {
    return ((1.5f * x - 2.5f) * x) * x + 1.0f;
  }
  if (x < 2.0f) {
    return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
  }
  return 0.0f;
}

struct ResampleTap {
  std::int32_t start = 0;
  std::int32_t count = 0;
  std::size_t weight_offset = 0;
};

void build_bicubic_table(std::int32_t in_size, std::int32_t out_size,
                         std::vector<ResampleTap>& taps, std::vector<float>& weights) {
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double filter_scale = std::max(1.0, scale);
  const double support = 2.0 * filter_scale;
  const double inv_scale = 1.0 / filter_scale;
  const std::int32_t ksize = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;

  taps.resize(static_cast<std::size_t>(out_size));
  weights.clear();
  weights.reserve(static_cast<std::size_t>(out_size) * static_cast<std::size_t>(ksize));

  for (std::int32_t xx = 0; xx < out_size; ++xx) {
    const double center = (static_cast<double>(xx) + 0.5) * scale;
    std::int32_t xmin =
        std::max<std::int32_t>(0, static_cast<std::int32_t>(std::floor(center - support)));
    std::int32_t xmax =
        std::min<std::int32_t>(in_size, static_cast<std::int32_t>(std::ceil(center + support)));
    if (xmax <= xmin) {
      xmin = std::clamp<std::int32_t>(static_cast<std::int32_t>(center), 0, in_size - 1);
      xmax = xmin + 1;
    }
    const std::size_t off = weights.size();
    double sum = 0.0;
    for (std::int32_t x = xmin; x < xmax; ++x) {
      const float w =
          bicubic_filter(static_cast<float>((static_cast<double>(x) + 0.5 - center) * inv_scale));
      weights.push_back(w);
      sum += static_cast<double>(w);
    }
    if (sum > 0.0) {
      const float inv = static_cast<float>(1.0 / sum);
      for (std::size_t i = off; i < weights.size(); ++i) weights[i] *= inv;
    }
    taps[static_cast<std::size_t>(xx)] = ResampleTap{xmin, xmax - xmin, off};
  }
}

template <typename Fn>
void parallel_for_rows(std::int32_t n_rows, std::int64_t work_units, Fn&& fn) {
  if (n_rows <= 0) return;
  const unsigned hw = std::thread::hardware_concurrency();
  std::int32_t nthreads =
      (work_units >= 65536 && n_rows >= 32)
          ? static_cast<std::int32_t>(std::min<unsigned>(8u, std::max<unsigned>(1u, hw)))
          : 1;
  nthreads = std::min(nthreads, n_rows);
  if (nthreads <= 1) {
    fn(0, n_rows);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(nthreads - 1));
  const std::int32_t chunk = (n_rows + nthreads - 1) / nthreads;
  for (std::int32_t t = 1; t < nthreads; ++t) {
    const std::int32_t lo = t * chunk;
    const std::int32_t hi = std::min(n_rows, lo + chunk);
    if (lo < hi) pool.emplace_back([&, lo, hi] { fn(lo, hi); });
  }
  fn(0, std::min(n_rows, chunk));
  for (auto& th : pool) th.join();
}

std::vector<std::uint8_t> resize_rgb_bicubic(const std::uint8_t* src, std::int32_t in_w,
                                             std::int32_t in_h, std::int32_t out_w,
                                             std::int32_t out_h) {
  if (in_w == out_w && in_h == out_h) {
    return std::vector<std::uint8_t>(
        src, src + static_cast<std::size_t>(in_w) * static_cast<std::size_t>(in_h) * 3U);
  }

  std::vector<ResampleTap> h_taps, v_taps;
  std::vector<float> h_weights, v_weights;
  build_bicubic_table(in_w, out_w, h_taps, h_weights);
  build_bicubic_table(in_h, out_h, v_taps, v_weights);

  std::vector<float> tmp(static_cast<std::size_t>(in_h) * static_cast<std::size_t>(out_w) * 3U);
  parallel_for_rows(in_h, static_cast<std::int64_t>(in_h) * out_w,
                    [&](std::int32_t y0, std::int32_t y1) {
                      for (std::int32_t y = y0; y < y1; ++y) {
                        const std::uint8_t* row_in =
                            src + static_cast<std::size_t>(y) * static_cast<std::size_t>(in_w) * 3U;
                        float* row_out =
                            tmp.data() +
                            static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w) * 3U;
                        for (std::int32_t x = 0; x < out_w; ++x) {
                          const ResampleTap& tap = h_taps[static_cast<std::size_t>(x)];
                          const float* w = h_weights.data() + tap.weight_offset;
                          float r = 0.0f, g = 0.0f, b = 0.0f;
                          const std::uint8_t* p = row_in + static_cast<std::size_t>(tap.start) * 3U;
                          for (std::int32_t k = 0; k < tap.count; ++k) {
                            const float wk = w[k];
                            r += wk * static_cast<float>(p[0]);
                            g += wk * static_cast<float>(p[1]);
                            b += wk * static_cast<float>(p[2]);
                            p += 3;
                          }
                          row_out[static_cast<std::size_t>(x) * 3U + 0U] = r;
                          row_out[static_cast<std::size_t>(x) * 3U + 1U] = g;
                          row_out[static_cast<std::size_t>(x) * 3U + 2U] = b;
                        }
                      }
                    });

  std::vector<std::uint8_t> dst(static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w) *
                                3U);
  const std::size_t row_stride = static_cast<std::size_t>(out_w) * 3U;
  parallel_for_rows(out_h, static_cast<std::int64_t>(out_h) * out_w,
                    [&](std::int32_t y0, std::int32_t y1) {
                      std::vector<float> acc(row_stride);
                      for (std::int32_t y = y0; y < y1; ++y) {
                        const ResampleTap& tap = v_taps[static_cast<std::size_t>(y)];
                        const float* w = v_weights.data() + tap.weight_offset;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        for (std::int32_t k = 0; k < tap.count; ++k) {
                          const float wk = w[k];
                          const float* srow =
                              tmp.data() + static_cast<std::size_t>(tap.start + k) * row_stride;
                          for (std::size_t c = 0; c < row_stride; ++c) acc[c] += wk * srow[c];
                        }
                        std::uint8_t* row_out = dst.data() + static_cast<std::size_t>(y) * row_stride;
                        for (std::size_t c = 0; c < row_stride; ++c) {
                          const int v =
                              static_cast<int>(std::lround(std::clamp(acc[c], 0.0f, 255.0f)));
                          row_out[c] = static_cast<std::uint8_t>(std::clamp(v, 0, 255));
                        }
                      }
                    });
  return dst;
}

}  // namespace

ResizedDims smart_resize(std::int32_t height, std::int32_t width, std::int32_t factor,
                         std::int32_t min_pixels, std::int32_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0) {
    throw std::invalid_argument("invalid image dimensions for smart_resize");
  }
  const double max_dim = static_cast<double>(std::max(height, width));
  const double min_dim = static_cast<double>(std::min(height, width));
  if (max_dim / min_dim > 200.0) {
    throw std::invalid_argument("image aspect ratio exceeds maximum supported 200:1");
  }

  std::int32_t h_bar =
      python_round(static_cast<double>(height) / static_cast<double>(factor)) * factor;
  std::int32_t w_bar =
      python_round(static_cast<double>(width) / static_cast<double>(factor)) * factor;
  const std::int64_t area = static_cast<std::int64_t>(h_bar) * static_cast<std::int64_t>(w_bar);
  if (area > static_cast<std::int64_t>(max_pixels)) {
    const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                                  static_cast<double>(max_pixels));
    h_bar = std::max<std::int32_t>(
        factor,
        static_cast<std::int32_t>(std::floor(static_cast<double>(height) / beta /
                                             static_cast<double>(factor))) *
            factor);
    w_bar = std::max<std::int32_t>(
        factor,
        static_cast<std::int32_t>(std::floor(static_cast<double>(width) / beta /
                                             static_cast<double>(factor))) *
            factor);
  } else if (area < static_cast<std::int64_t>(min_pixels)) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * static_cast<double>(width)));
    h_bar = static_cast<std::int32_t>(
                std::ceil(static_cast<double>(height) * beta / static_cast<double>(factor))) *
            factor;
    w_bar = static_cast<std::int32_t>(
                std::ceil(static_cast<double>(width) * beta / static_cast<double>(factor))) *
            factor;
  }
  h_bar = std::max<std::int32_t>(factor, h_bar);
  w_bar = std::max<std::int32_t>(factor, w_bar);
  return ResizedDims{h_bar, w_bar};
}

ProcessedImage process_image_bytes(const std::uint8_t* data, std::size_t size,
                                   const ImageProcessOptions& options) {
  if (!data || size == 0 || size > options.max_encoded_bytes) {
    throw std::invalid_argument("image payload is empty or exceeds size limit");
  }
  const std::uint64_t content_hash = hash_bytes_fnv1a(data, size);

  struct CacheKey {
    std::uint64_t hash = 0;
    std::size_t size = 0;
    std::int32_t min_pixels = 0;
    std::int32_t max_pixels = 0;
    bool operator==(const CacheKey& o) const noexcept {
      return hash == o.hash && size == o.size && min_pixels == o.min_pixels &&
             max_pixels == o.max_pixels;
    }
  };
  struct CacheKeyHash {
    std::size_t operator()(const CacheKey& k) const noexcept {
      return static_cast<std::size_t>(k.hash ^ (std::uint64_t(k.size) * 0x9e3779b97f4a7c15ULL) ^
                                      (std::uint64_t(k.max_pixels) << 16));
    }
  };
  struct CacheEntry {
    CacheKey key;
    ProcessedImage img;
  };
  static std::mutex cache_mu;
  static std::list<CacheEntry> cache_lru;
  static std::unordered_map<CacheKey, std::list<CacheEntry>::iterator, CacheKeyHash> cache_map;
  static constexpr std::size_t kMaxCachedImages = 16;

  const CacheKey ckey{content_hash, size, options.min_pixels, options.max_pixels};
  {
    std::lock_guard<std::mutex> lock(cache_mu);
    auto it = cache_map.find(ckey);
    if (it != cache_map.end()) {
      cache_lru.splice(cache_lru.begin(), cache_lru, it->second);
      return it->second->img;
    }
  }

  const DecodedRgb decoded = decode_image_rgb(data, size);
  const std::int32_t factor = options.patch_size * options.merge_size;
  const ResizedDims dims =
      smart_resize(decoded.height, decoded.width, factor, options.min_pixels, options.max_pixels);
  const std::vector<std::uint8_t> resized =
      resize_rgb_bicubic(decoded.rgb.data(), decoded.width, decoded.height, dims.width, dims.height);

  const std::int32_t p = options.patch_size;
  const std::int32_t m = options.merge_size;
  const std::int32_t tp = options.temporal_patch_size;
  const std::int32_t grid_h = dims.height / p;
  const std::int32_t grid_w = dims.width / p;
  const std::int32_t merged_h = grid_h / m;
  const std::int32_t merged_w = grid_w / m;
  const std::int32_t patch_dim = 3 * tp * p * p;

  ProcessedImage out;
  out.grid_t = 1;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.content_hash = content_hash;
  out.patches_bf16.resize(static_cast<std::size_t>(grid_h) * static_cast<std::size_t>(grid_w) *
                          static_cast<std::size_t>(patch_dim));

  std::array<std::uint16_t, 256> lut{};
  for (int i = 0; i < 256; ++i) {
    const float norm = (static_cast<float>(i) * (1.0f / 255.0f) - 0.5f) / 0.5f;
    lut[static_cast<std::size_t>(i)] = float_to_bf16_rn(norm);
  }

  // Exact Qwen2VLImageProcessor.patchify order (row-parallel across merged_h):
  //   [grid_h/m, grid_w/m, m, m, C=3, T=2, patch_h=16, patch_w=16]
  const std::size_t stride_x = 3U;
  const std::size_t stride_y = static_cast<std::size_t>(dims.width) * 3U;
  const std::size_t merged_row_elems = static_cast<std::size_t>(merged_w) *
                                       static_cast<std::size_t>(m * m) *
                                       static_cast<std::size_t>(patch_dim);
  parallel_for_rows(merged_h, static_cast<std::int64_t>(grid_h) * grid_w * 256,
                    [&](std::int32_t mh0, std::int32_t mh1) {
                      for (std::int32_t mh = mh0; mh < mh1; ++mh) {
                        std::uint16_t* dst = out.patches_bf16.data() +
                                             static_cast<std::size_t>(mh) * merged_row_elems;
                        for (std::int32_t mw = 0; mw < merged_w; ++mw) {
                          for (std::int32_t sh = 0; sh < m; ++sh) {
                            for (std::int32_t sw = 0; sw < m; ++sw) {
                              const std::int32_t py0 = (mh * m + sh) * p;
                              const std::int32_t px0 = (mw * m + sw) * p;
                              for (std::int32_t c = 0; c < 3; ++c) {
                                for (std::int32_t t = 0; t < tp; ++t) {
                                  for (std::int32_t dy = 0; dy < p; ++dy) {
                                    const std::uint8_t* row =
                                        resized.data() +
                                        static_cast<std::size_t>(py0 + dy) * stride_y +
                                        static_cast<std::size_t>(px0) * stride_x +
                                        static_cast<std::size_t>(c);
                                    for (std::int32_t dx = 0; dx < p; ++dx) {
                                      *dst++ = lut[row[static_cast<std::size_t>(dx) * 3U]];
                                    }
                                  }
                                }
                              }
                            }
                          }
                        }
                      }
                    });
  {
    std::lock_guard<std::mutex> lock(cache_mu);
    auto it = cache_map.find(ckey);
    if (it == cache_map.end()) {
      while (cache_lru.size() >= kMaxCachedImages) {
        cache_map.erase(cache_lru.back().key);
        cache_lru.pop_back();
      }
      cache_lru.push_front(CacheEntry{ckey, out});
      cache_map[ckey] = cache_lru.begin();
    }
  }
  return out;
}

ProcessedImage process_image_rgb(const std::uint8_t* rgb, std::int32_t width, std::int32_t height,
                                 const ImageProcessOptions& options) {
  if (!rgb || width <= 0 || height <= 0) {
    throw std::invalid_argument("process_image_rgb: invalid RGB buffer or dimensions");
  }
  const std::size_t rgb_bytes =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U;
  const std::uint64_t content_hash = hash_bytes_fnv1a(rgb, rgb_bytes);

  const std::int32_t factor = options.patch_size * options.merge_size;
  const ResizedDims dims =
      smart_resize(height, width, factor, options.min_pixels, options.max_pixels);
  const std::vector<std::uint8_t> resized =
      resize_rgb_bicubic(rgb, width, height, dims.width, dims.height);

  const std::int32_t p = options.patch_size;
  const std::int32_t m = options.merge_size;
  const std::int32_t tp = options.temporal_patch_size;
  const std::int32_t grid_h = dims.height / p;
  const std::int32_t grid_w = dims.width / p;
  const std::int32_t merged_h = grid_h / m;
  const std::int32_t merged_w = grid_w / m;
  const std::int32_t patch_dim = 3 * tp * p * p;

  ProcessedImage out;
  out.grid_t = 1;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.content_hash = content_hash;
  out.patches_bf16.resize(static_cast<std::size_t>(grid_h) * static_cast<std::size_t>(grid_w) *
                          static_cast<std::size_t>(patch_dim));

  std::array<std::uint16_t, 256> lut{};
  for (int i = 0; i < 256; ++i) {
    const float norm = (static_cast<float>(i) * (1.0f / 255.0f) - 0.5f) / 0.5f;
    lut[static_cast<std::size_t>(i)] = float_to_bf16_rn(norm);
  }

  const std::size_t stride_x = 3U;
  const std::size_t stride_y = static_cast<std::size_t>(dims.width) * 3U;
  const std::size_t merged_row_elems = static_cast<std::size_t>(merged_w) *
                                       static_cast<std::size_t>(m * m) *
                                       static_cast<std::size_t>(patch_dim);
  parallel_for_rows(merged_h, static_cast<std::int64_t>(grid_h) * grid_w * 256,
                    [&](std::int32_t mh0, std::int32_t mh1) {
                      for (std::int32_t mh = mh0; mh < mh1; ++mh) {
                        std::uint16_t* dst = out.patches_bf16.data() +
                                             static_cast<std::size_t>(mh) * merged_row_elems;
                        for (std::int32_t mw = 0; mw < merged_w; ++mw) {
                          for (std::int32_t sh = 0; sh < m; ++sh) {
                            for (std::int32_t sw = 0; sw < m; ++sw) {
                              const std::int32_t py0 = (mh * m + sh) * p;
                              const std::int32_t px0 = (mw * m + sw) * p;
                              for (std::int32_t c = 0; c < 3; ++c) {
                                for (std::int32_t t = 0; t < tp; ++t) {
                                  for (std::int32_t dy = 0; dy < p; ++dy) {
                                    const std::uint8_t* row =
                                        resized.data() +
                                        static_cast<std::size_t>(py0 + dy) * stride_y +
                                        static_cast<std::size_t>(px0) * stride_x +
                                        static_cast<std::size_t>(c);
                                    for (std::int32_t dx = 0; dx < p; ++dx) {
                                      *dst++ = lut[row[static_cast<std::size_t>(dx) * 3U]];
                                    }
                                  }
                                }
                              }
                            }
                          }
                        }
                      }
                    });
  return out;
}

ProcessedImage process_image_base64(std::string_view b64_payload,
                                    const ImageProcessOptions& options) {
  if (b64_payload.empty()) {
    throw std::invalid_argument("base64 image payload must not be empty");
  }
  const std::vector<std::uint8_t> bytes = base64_decode(b64_payload, options.max_encoded_bytes);
  return process_image_bytes(bytes.data(), bytes.size(), options);
}

ProcessedImage process_image_url(std::string_view url, const ImageProcessOptions& options) {
  if (url.empty()) {
    throw std::invalid_argument("image_url must not be empty");
  }
  if (url.starts_with("data:")) {
    const std::size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
      throw std::invalid_argument("malformed data URI: missing comma");
    }
    const std::string_view header = url.substr(0, comma);
    if (header.find(";base64") == std::string_view::npos) {
      throw std::invalid_argument("only base64-encoded image data URIs are supported");
    }
    const std::vector<std::uint8_t> bytes =
        base64_decode(url.substr(comma + 1), options.max_encoded_bytes);
    return process_image_bytes(bytes.data(), bytes.size(), options);
  }
  throw std::invalid_argument(
      "unsupported image URL scheme (expected data:image/...;base64,...)");
}

ExpandedVisionPrompt expand_vision_tokens_and_mrope(
    std::span<const std::int32_t> raw_ids,
    std::vector<ProcessedImage> processed_images,
    std::int32_t image_pad_token_id,
    std::int32_t spatial_merge) {
  ExpandedVisionPrompt out;
  if (processed_images.empty()) {
    out.token_ids.assign(raw_ids.begin(), raw_ids.end());
    return out;
  }

  std::size_t total_extra = 0;
  for (const auto& img : processed_images) {
    total_extra += static_cast<std::size_t>(std::max<std::int32_t>(0, img.num_tokens() - 1));
  }
  out.token_ids.reserve(raw_ids.size() + total_extra);
  out.images.reserve(processed_images.size());

  std::size_t img_idx = 0;
  for (const std::int32_t tok : raw_ids) {
    if (tok == image_pad_token_id) {
      if (img_idx >= processed_images.size()) {
        throw std::invalid_argument(
            "prompt contains more <|image_pad|> placeholders than image parts");
      }
      const std::int32_t offset = static_cast<std::int32_t>(out.token_ids.size());
      const std::int32_t count = processed_images[img_idx].num_tokens();
      out.token_ids.insert(out.token_ids.end(), static_cast<std::size_t>(count),
                           image_pad_token_id);
      out.images.push_back(PreparedVisionImage{
          std::move(processed_images[img_idx]),
          offset,
          count,
      });
      ++img_idx;
    } else {
      out.token_ids.push_back(tok);
    }
  }
  if (img_idx != processed_images.size()) {
    throw std::invalid_argument("chat prompt did not emit <|image_pad|> for every image part");
  }

  // Exact Qwen4-VL 3D mRoPE positions (matching HF / SGLang get_rope_index).
  const std::int32_t total_len = static_cast<std::int32_t>(out.token_ids.size());
  out.mrope_t.resize(static_cast<std::size_t>(total_len));
  out.mrope_h.resize(static_cast<std::size_t>(total_len));
  out.mrope_w.resize(static_cast<std::size_t>(total_len));

  std::int32_t st = 0;
  std::int32_t max_pos_plus1 = 0;
  for (const auto& pimg : out.images) {
    const std::int32_t ed = pimg.token_offset;
    const std::int32_t text_len = ed - st;
    for (std::int32_t i = 0; i < text_len; ++i) {
      const std::int32_t p = max_pos_plus1 + i;
      out.mrope_t[static_cast<std::size_t>(st + i)] = p;
      out.mrope_h[static_cast<std::size_t>(st + i)] = p;
      out.mrope_w[static_cast<std::size_t>(st + i)] = p;
    }
    const std::int32_t base = max_pos_plus1 + text_len;
    const std::int32_t gh = pimg.image.grid_h / spatial_merge;
    const std::int32_t gw = pimg.image.grid_w / spatial_merge;
    std::int32_t idx = ed;
    for (std::int32_t h = 0; h < gh; ++h) {
      for (std::int32_t w = 0; w < gw; ++w) {
        out.mrope_t[static_cast<std::size_t>(idx)] = base;
        out.mrope_h[static_cast<std::size_t>(idx)] = base + h;
        out.mrope_w[static_cast<std::size_t>(idx)] = base + w;
        ++idx;
      }
    }
    max_pos_plus1 = base + std::max({std::int32_t(1), gh, gw});
    st = ed + pimg.token_count;
  }
  for (std::int32_t i = st; i < total_len; ++i) {
    const std::int32_t p = max_pos_plus1 + (i - st);
    out.mrope_t[static_cast<std::size_t>(i)] = p;
    out.mrope_h[static_cast<std::size_t>(i)] = p;
    out.mrope_w[static_cast<std::size_t>(i)] = p;
  }
  const std::int32_t final_max_plus1 = max_pos_plus1 + (total_len - st);
  out.mrope_delta = final_max_plus1 - total_len;
  return out;
}

}  // namespace qwunner::text
