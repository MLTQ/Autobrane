#include "text/image_processor.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mask::text {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::uint16_t float_to_bf16_rn(float x) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  const std::uint32_t lsb = (u >> 16) & 1u;
  return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline double sinc(double x) noexcept {
  if (std::fabs(x) < 1e-12) return 1.0;
  const double px = kPi * x;
  return std::sin(px) / px;
}

inline double lanczos3(double x) noexcept {
  const double ax = std::fabs(x);
  if (ax >= 3.0) return 0.0;
  return sinc(ax) * sinc(ax / 3.0);
}

// Separable antialiased Lanczos-3 resize matching PILImageResampling.LANCZOS.
std::vector<float> resize_rgb_lanczos(const std::uint8_t* src, int src_w, int src_h,
                                      int dst_w, int dst_h) {
  if (src_w == dst_w && src_h == dst_h) {
    std::vector<float> out(static_cast<std::size_t>(dst_w) * dst_h * 3);
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = static_cast<float>(src[i]);
    }
    return out;
  }

  auto build_weights = [](int in_n, int out_n, std::vector<int>& bounds,
                          std::vector<double>& coeffs, int& ksize) {
    const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
    const double filter_scale = std::max(1.0, scale);
    const double support = 3.0 * filter_scale;
    ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    bounds.resize(static_cast<std::size_t>(out_n) * 2);
    coeffs.assign(static_cast<std::size_t>(out_n) * ksize, 0.0);

    for (int i = 0; i < out_n; ++i) {
      const double center = (static_cast<double>(i) + 0.5) * scale;
      const int xmin = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
      const int xmax = std::min(in_n, static_cast<int>(std::ceil(center + support + 0.5)));
      bounds[i * 2 + 0] = xmin;
      bounds[i * 2 + 1] = xmax - xmin;
      double sum = 0.0;
      for (int x = xmin; x < xmax; ++x) {
        const double w = lanczos3((static_cast<double>(x) + 0.5 - center) / filter_scale);
        coeffs[static_cast<std::size_t>(i) * ksize + (x - xmin)] = w;
        sum += w;
      }
      if (sum > 0.0) {
        for (int k = 0; k < xmax - xmin; ++k) {
          coeffs[static_cast<std::size_t>(i) * ksize + k] /= sum;
        }
      }
    }
  };

  std::vector<int> xb, yb;
  std::vector<double> xw, yw;
  int xk = 0, yk = 0;
  build_weights(src_w, dst_w, xb, xw, xk);
  build_weights(src_h, dst_h, yb, yw, yk);

  // Horizontal pass: [src_h, dst_w, 3]
  std::vector<float> tmp(static_cast<std::size_t>(src_h) * dst_w * 3, 0.0f);
  for (int y = 0; y < src_h; ++y) {
    const std::uint8_t* row_in = src + static_cast<std::size_t>(y) * src_w * 3;
    float* row_out = tmp.data() + static_cast<std::size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      const int x0 = xb[x * 2 + 0];
      const int xn = xb[x * 2 + 1];
      const double* wc = xw.data() + static_cast<std::size_t>(x) * xk;
      double r = 0.0, g = 0.0, b = 0.0;
      for (int k = 0; k < xn; ++k) {
        const double w = wc[k];
        const std::uint8_t* p = row_in + static_cast<std::size_t>(x0 + k) * 3;
        r += w * p[0];
        g += w * p[1];
        b += w * p[2];
      }
      row_out[x * 3 + 0] = static_cast<float>(r);
      row_out[x * 3 + 1] = static_cast<float>(g);
      row_out[x * 3 + 2] = static_cast<float>(b);
    }
  }

  // Vertical pass: [dst_h, dst_w, 3]
  std::vector<float> dst(static_cast<std::size_t>(dst_h) * dst_w * 3, 0.0f);
  for (int y = 0; y < dst_h; ++y) {
    const int y0 = yb[y * 2 + 0];
    const int yn = yb[y * 2 + 1];
    const double* wc = yw.data() + static_cast<std::size_t>(y) * yk;
    float* row_out = dst.data() + static_cast<std::size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      double r = 0.0, g = 0.0, b = 0.0;
      for (int k = 0; k < yn; ++k) {
        const double w = wc[k];
        const float* p = tmp.data() + (static_cast<std::size_t>(y0 + k) * dst_w + x) * 3;
        r += w * p[0];
        g += w * p[1];
        b += w * p[2];
      }
      row_out[x * 3 + 0] = static_cast<float>(std::clamp(r, 0.0, 255.0));
      row_out[x * 3 + 1] = static_cast<float>(std::clamp(g, 0.0, 255.0));
      row_out[x * 3 + 2] = static_cast<float>(std::clamp(b, 0.0, 255.0));
    }
  }
  return dst;
}

std::vector<std::uint8_t> base64_decode(std::string_view input) {
  static constexpr std::array<std::int8_t, 256> kDec = [] {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<std::int8_t>(c - 'A');
    for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<std::int8_t>(26 + c - 'a');
    for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<std::int8_t>(52 + c - '0');
    t[static_cast<unsigned char>('+')] = 62;
    t[static_cast<unsigned char>('/')] = 63;
    t[static_cast<unsigned char>('-')] = 62;
    t[static_cast<unsigned char>('_')] = 63;
    return t;
  }();
  std::vector<std::uint8_t> out;
  out.reserve((input.size() / 4) * 3 + 3);
  std::uint32_t buf = 0;
  int bits = 0;
  for (unsigned char ch : input) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
    if (ch == '=') break;
    const int d = kDec[ch];
    if (d < 0) throw std::invalid_argument("Invalid base64 in image data URL");
    buf = (buf << 6) | static_cast<std::uint32_t>(d);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFFu));
    }
  }
  return out;
}

bool try_decode_webp(const std::uint8_t* data, std::size_t size, int& w, int& h,
                     std::vector<std::uint8_t>& rgb) {
  if (size < 12 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WEBP", 4) != 0) {
    return false;
  }
  using WebPDecodeRGBFn = std::uint8_t* (*)(const std::uint8_t*, std::size_t, int*, int*);
  using WebPFreeFn = void (*)(void*);
  static void* lib = []() -> void* {
    void* handle = dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) handle = dlopen("libwebp.so", RTLD_LAZY | RTLD_LOCAL);
    return handle;
  }();
  if (!lib) return false;
  static auto decode_rgb = reinterpret_cast<WebPDecodeRGBFn>(dlsym(lib, "WebPDecodeRGB"));
  static auto webp_free = reinterpret_cast<WebPFreeFn>(dlsym(lib, "WebPFree"));
  if (!decode_rgb || !webp_free) return false;
  std::uint8_t* ptr = decode_rgb(data, size, &w, &h);
  if (!ptr || w <= 0 || h <= 0) {
    if (ptr) webp_free(ptr);
    return false;
  }
  rgb.assign(ptr, ptr + static_cast<std::size_t>(w) * h * 3);
  webp_free(ptr);
  return true;
}

}  // namespace

std::pair<std::int32_t, std::int32_t> muse_smart_resize(std::int32_t height, std::int32_t width,
                                                         std::int32_t factor,
                                                         std::int32_t max_tokens) {
  double ideal_h = static_cast<double>(height) / static_cast<double>(factor);
  double ideal_w = static_cast<double>(width) / static_cast<double>(factor);
  const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
  if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
    ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
    ideal_w = ideal_h * ratio;
  }

  const int h_lo = static_cast<int>(std::floor(ideal_h));
  const int h_hi = static_cast<int>(std::ceil(ideal_h));
  const int w_lo = static_cast<int>(std::floor(ideal_w));
  const int w_hi = static_cast<int>(std::ceil(ideal_w));

  std::vector<std::pair<int, int>> cands;
  for (int ph : {h_lo, h_hi}) {
    for (int pw : {w_lo, w_hi}) {
      if (ph >= 1 && pw >= 1 && ph * pw <= max_tokens) {
        cands.emplace_back(ph, pw);
      }
    }
  }
  if (cands.empty()) {
    cands.emplace_back(std::max(1, static_cast<int>(std::llround(ideal_h))),
                       std::max(1, static_cast<int>(std::llround(ideal_w))));
  }

  const double target_ar = static_cast<double>(height) / static_cast<double>(std::max(1, width));
  auto best = cands[0];
  double best_err = std::numeric_limits<double>::infinity();
  for (const auto& c : cands) {
    const double err = std::fabs(static_cast<double>(c.first) / static_cast<double>(c.second) - target_ar);
    if (err < best_err) {
      best_err = err;
      best = c;
    }
  }
  return {best.first * factor, best.second * factor};
}

ProcessedImage process_rgb_image(const std::uint8_t* rgb, std::int32_t width, std::int32_t height,
                                 const ImageProcessOptions& opts) {
  if (!rgb || width <= 0 || height <= 0) {
    throw std::invalid_argument("process_rgb_image: invalid RGB buffer or dimensions");
  }
  const int factor = opts.patch_size * opts.merge_size;
  const auto [rh, rw] = muse_smart_resize(height, width, factor, opts.max_image_tokens);
  const std::vector<float> resized = resize_rgb_lanczos(rgb, width, height, rw, rh);

  ProcessedImage out;
  out.orig_height = height;
  out.orig_width = width;
  out.resized_height = rh;
  out.resized_width = rw;
  out.grid_t = 1;
  out.grid_h = rh / opts.patch_size;
  out.grid_w = rw / opts.patch_size;
  out.num_patches = out.grid_t * out.grid_h * out.grid_w;
  out.num_merged_tokens = out.num_patches / (opts.merge_size * opts.merge_size);
  out.patch_dim = opts.temporal_patch_size * 3 * opts.patch_size * opts.patch_size;

  // 1. Patchify into [grid_h * grid_w, temporal_patch_size, 3, patch_size, patch_size]
  //    Rescale 1/255, normalize (v - 0.5) / 0.5 = v * 2/255 - 1.0
  out.pixel_values_bf16.resize(static_cast<std::size_t>(out.num_patches) * out.patch_dim);
  const int ps = opts.patch_size;
  const int single_frame_dim = 3 * ps * ps;
  for (int gh = 0; gh < out.grid_h; ++gh) {
    for (int gw = 0; gw < out.grid_w; ++gw) {
      std::uint16_t* dst = out.pixel_values_bf16.data() +
                           static_cast<std::size_t>(gh * out.grid_w + gw) * out.patch_dim;
      for (int c = 0; c < 3; ++c) {
        for (int py = 0; py < ps; ++py) {
          const int sy = gh * ps + py;
          for (int px = 0; px < ps; ++px) {
            const int sx = gw * ps + px;
            const float pix = resized[(static_cast<std::size_t>(sy) * rw + sx) * 3 + c];
            const float norm = (pix * (1.0f / 255.0f) - 0.5f) * 2.0f;
            const std::uint16_t b = float_to_bf16_rn(norm);
            const int off = (c * ps + py) * ps + px;
            for (int t = 0; t < opts.temporal_patch_size; ++t) {
              dst[t * single_frame_dim + off] = b;
            }
          }
        }
      }
    }
  }

  // 2. Window partitioning (window_patches = pos_emb_height = 32, un-merged spatial_merge_size=1)
  const int win_p = opts.pos_emb_height;
  out.window_index.clear();
  out.window_index.reserve(out.num_patches);
  out.cu_window_seqlens.clear();
  out.cu_window_seqlens.push_back(0);
  for (int wh = 0; wh < out.grid_h; wh += win_p) {
    const int h_end = std::min(out.grid_h, wh + win_p);
    for (int ww = 0; ww < out.grid_w; ww += win_p) {
      const int w_end = std::min(out.grid_w, ww + win_p);
      for (int h = wh; h < h_end; ++h) {
        for (int w = ww; w < w_end; ++w) {
          out.window_index.push_back(h * out.grid_w + w);
        }
      }
      out.cu_window_seqlens.push_back(static_cast<std::int32_t>(out.window_index.size()));
    }
  }
  out.cu_full_seqlens = {0, out.num_patches};

  out.reverse_window_index.resize(out.num_patches);
  for (int i = 0; i < out.num_patches; ++i) {
    out.reverse_window_index[out.window_index[i]] = i;
  }

  // 3. 2D axial RoPE position_ids in window order: (w + 1, h + 1) matching flip(-1) + 1
  out.window_pos_ids_wh.resize(static_cast<std::size_t>(out.num_patches) * 2);
  for (int i = 0; i < out.num_patches; ++i) {
    const int orig = out.window_index[i];
    const int h = orig / out.grid_w;
    const int w = orig % out.grid_w;
    out.window_pos_ids_wh[i * 2 + 0] = w + 1;
    out.window_pos_ids_wh[i * 2 + 1] = h + 1;
  }

  // 4. Bilinear position embedding interpolation (align_corners=False, padding_mode="zeros")
  // Note modeling_muse_glimmer.py line 684: grid_thw[:, [0, 2, 1]] -> patch (h, w) reads table at (w, h)!
  const int G = opts.pos_emb_height;  // 32 (square table G x G)
  out.pos_interp_idx.assign(static_cast<std::size_t>(out.num_patches) * 4, 0);
  out.pos_interp_wt.assign(static_cast<std::size_t>(out.num_patches) * 4, 0.0f);
  for (int h = 0; h < out.grid_h; ++h) {
    // Source y in [0, G-1] mapped with align_corners=False:
    // F.grid_sample maps normalized [-1, 1] via ((coord + 1) * G - 1) / 2.
    // For linspace(-1, 1, N) / cell-center: coord_y = (h + 0.5) / grid_h * G - 0.5
    const double fy = (static_cast<double>(h) + 0.5) * static_cast<double>(G) / static_cast<double>(out.grid_h) - 0.5;
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = y0 + 1;
    const double dy = fy - static_cast<double>(y0);

    for (int w = 0; w < out.grid_w; ++w) {
      const double fx = (static_cast<double>(w) + 0.5) * static_cast<double>(G) / static_cast<double>(out.grid_w) - 0.5;
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = x0 + 1;
      const double dx = fx - static_cast<double>(x0);

      // Table is indexed at (row=x, col=y) because of grid_thw[:, [0, 2, 1]] transposition!
      const int idx = h * out.grid_w + w;
      const int xs[2] = {x0, x1};
      const int ys[2] = {y0, y1};
      const double wxs[2] = {1.0 - dx, dx};
      const double wys[2] = {1.0 - dy, dy};
      int tap = 0;
      for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
          const int tx = xs[ix];
          const int ty = ys[iy];
          if (tx >= 0 && tx < G && ty >= 0 && ty < G) {
            out.pos_interp_idx[idx * 4 + tap] = tx * G + ty;
            out.pos_interp_wt[idx * 4 + tap] = static_cast<float>(wxs[ix] * wys[iy]);
          } else {
            out.pos_interp_idx[idx * 4 + tap] = 0;
            out.pos_interp_wt[idx * 4 + tap] = 0.0f;
          }
          ++tap;
        }
      }
    }
  }

  // 5. 2x2 pixel shuffle gather index matching get_vision_pixel_shuffle_index
  const int m = opts.merge_size;
  out.pixel_shuffle_index.clear();
  out.pixel_shuffle_index.reserve(out.num_patches);
  for (int bh = 0; bh < out.grid_h / m; ++bh) {
    for (int bw = 0; bw < out.grid_w / m; ++bw) {
      for (int mh = 0; mh < m; ++mh) {
        for (int mw = 0; mw < m; ++mw) {
          out.pixel_shuffle_index.push_back((bh * m + mh) * out.grid_w + (bw * m + mw));
        }
      }
    }
  }

  return out;
}

ProcessedImage process_encoded_image(const std::uint8_t* bytes, std::size_t nbytes,
                                     const ImageProcessOptions& opts) {
  if (!bytes || nbytes == 0) {
    throw std::invalid_argument("process_encoded_image: empty image buffer");
  }
  int w = 0, h = 0, comp = 0;
  std::vector<std::uint8_t> webp_rgb;
  if (try_decode_webp(bytes, nbytes, w, h, webp_rgb)) {
    return process_rgb_image(webp_rgb.data(), w, h, opts);
  }
  unsigned char* pixels = stbi_load_from_memory(bytes, static_cast<int>(nbytes), &w, &h, &comp, 3);
  if (!pixels || w <= 0 || h <= 0) {
    const char* err = stbi_failure_reason();
    throw std::invalid_argument(std::string("Failed to decode image: ") + (err ? err : "unknown"));
  }
  try {
    ProcessedImage res = process_rgb_image(pixels, w, h, opts);
    stbi_image_free(pixels);
    return res;
  } catch (...) {
    stbi_image_free(pixels);
    throw;
  }
}

ProcessedImage process_image_url_or_path(std::string_view uri, const ImageProcessOptions& opts) {
  if (uri.starts_with("data:")) {
    const std::size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
      throw std::invalid_argument("Malformed image data URL");
    }
    const auto bytes = base64_decode(uri.substr(comma + 1));
    return process_encoded_image(bytes.data(), bytes.size(), opts);
  }
  std::string path(uri);
  if (path.starts_with("file://")) {
    path = path.substr(7);
  }
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open image file: " + path);
  }
  std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
  return process_encoded_image(bytes.data(), bytes.size(), opts);
}

}  // namespace mask::text
