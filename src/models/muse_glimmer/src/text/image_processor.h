#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mask::text {

struct ProcessedImage {
  std::int32_t orig_height = 0;
  std::int32_t orig_width = 0;
  std::int32_t resized_height = 0;
  std::int32_t resized_width = 0;
  std::int32_t grid_t = 1;
  std::int32_t grid_h = 0;
  std::int32_t grid_w = 0;
  std::int32_t num_patches = 0;        // grid_t * grid_h * grid_w
  std::int32_t num_merged_tokens = 0;  // num_patches / (merge_size * merge_size)
  std::int32_t patch_dim = 1176;       // temporal_patch_size * 3 * patch_size * patch_size

  // Row-major BF16 (uint16_t raw bits) [num_patches, patch_dim]
  // Patch layout: (temporal=2, channel=3, ph=14, pw=14), normalized (x/255 - 0.5)/0.5
  std::vector<std::uint16_t> pixel_values_bf16;

  // Precomputed VisionModel index tables (100% matching HuggingFace modeling_muse_glimmer.py):
  std::vector<std::int32_t> window_index;          // [num_patches]: window-ordered -> original patch idx
  std::vector<std::int32_t> reverse_window_index;  // [num_patches]: original patch idx -> window-ordered pos
  std::vector<std::int32_t> cu_window_seqlens;     // [num_windows + 1]
  std::vector<std::int32_t> cu_full_seqlens;       // [2] = {0, num_patches}
  // 2D axial RoPE position_ids in window order: [num_patches * 2] storing (w+1, h+1)
  std::vector<std::int32_t> window_pos_ids_wh;
  // Bilinear pos_emb interpolation (4 taps per original patch, align_corners=False, padding=zeros):
  std::vector<std::int32_t> pos_interp_idx;        // [num_patches * 4]
  std::vector<float> pos_interp_wt;                // [num_patches * 4]
  // 2x2 pixel shuffle gather index: [num_patches]
  std::vector<std::int32_t> pixel_shuffle_index;
};

struct ImageProcessOptions {
  std::int32_t patch_size = 14;
  std::int32_t temporal_patch_size = 2;
  std::int32_t merge_size = 2;
  std::int32_t pos_emb_height = 32;
  std::int32_t pos_emb_width = 32;
  std::int32_t max_image_tokens = 4096;
};

// Exact Muse Glimmer 1.5 smart_resize: picks integer grid multiple of (patch_size * merge_size)
// preserving aspect ratio under max_tokens merged tokens.
std::pair<std::int32_t, std::int32_t> muse_smart_resize(std::int32_t height, std::int32_t width,
                                                         std::int32_t factor,
                                                         std::int32_t max_tokens);

// Decode raw RGB bytes (width x height x 3 uint8) into ProcessedImage.
ProcessedImage process_rgb_image(const std::uint8_t* rgb, std::int32_t width, std::int32_t height,
                                 const ImageProcessOptions& opts = {});

// Decode compressed image bytes (PNG/JPEG/BMP/GIF/WebP).
ProcessedImage process_encoded_image(const std::uint8_t* bytes, std::size_t nbytes,
                                     const ImageProcessOptions& opts = {});

// Decode image from data URL (`data:image/...;base64,...`), `file://...`, or filesystem path.
ProcessedImage process_image_url_or_path(std::string_view uri,
                                         const ImageProcessOptions& opts = {});

}  // namespace mask::text
