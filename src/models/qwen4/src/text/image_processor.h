// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#pragma once

// Qwen4-VL image decoding, preprocessing, and 3D mRoPE token expansion
// (matching HuggingFace Qwen2VLImageProcessor & get_rope_index).
// Decodes base64 data URIs / raw base64 / raw bytes (PNG/JPEG/BMP/GIF/TGA via stb_image,
// WebP via optional dlopen("libwebp.so.7")), applies smart_resize(factor=32, 65536..16777216),
// PIL-compatible bicubic resampling, [-1, 1] normalization, and spatial-merge BF16 patch packing.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace qwunner::text {

struct ProcessedImage {
  std::int32_t grid_t = 1;
  std::int32_t grid_h = 0;  // patches along height (even, multiple of spatial_merge=2)
  std::int32_t grid_w = 0;  // patches along width  (even, multiple of spatial_merge=2)
  // Raw IEEE-754 BF16 bits, shape [grid_t * grid_h * grid_w, 1536].
  std::vector<std::uint16_t> patches_bf16;
  // 64-bit content hash of the encoded image bytes (used for prefix-cache & GPU embed LRU safety).
  std::uint64_t content_hash = 0;

  [[nodiscard]] std::int32_t num_patches() const noexcept { return grid_t * grid_h * grid_w; }
  [[nodiscard]] std::int32_t num_tokens() const noexcept { return (grid_t * grid_h * grid_w) / 4; }
};

struct ImageProcessOptions {
  std::int32_t min_pixels = 65536;
  std::int32_t max_pixels = 16777216;
  std::int32_t patch_size = 16;
  std::int32_t merge_size = 2;
  std::int32_t temporal_patch_size = 2;
  std::size_t max_encoded_bytes = 32ULL << 20;  // 32 MiB encoded image limit
};

struct ResizedDims {
  std::int32_t height = 0;
  std::int32_t width = 0;
};

[[nodiscard]] ResizedDims smart_resize(std::int32_t height, std::int32_t width,
                                       std::int32_t factor = 32,
                                       std::int32_t min_pixels = 65536,
                                       std::int32_t max_pixels = 16777216);

// Decodes an image data URI ("data:image/...;base64,...") into Qwen4-VL patches.
[[nodiscard]] ProcessedImage process_image_url(std::string_view url,
                                               const ImageProcessOptions& options = {});

// Decodes raw base64-encoded image payload (e.g. Anthropic image.source.data) into patches.
[[nodiscard]] ProcessedImage process_image_base64(std::string_view b64_payload,
                                                  const ImageProcessOptions& options = {});

// Decodes raw encoded image bytes (PNG/JPEG/WebP/BMP/GIF/TGA) into Qwen4-VL patches.
[[nodiscard]] ProcessedImage process_image_bytes(const std::uint8_t* data, std::size_t size,
                                                 const ImageProcessOptions& options = {});

// Packs already-decoded RGB24 image bytes [height * width * 3] into Qwen4-VL patches.
[[nodiscard]] ProcessedImage process_image_rgb(const std::uint8_t* rgb, std::int32_t width,
                                               std::int32_t height,
                                               const ImageProcessOptions& options = {});

struct PreparedVisionImage {
  ProcessedImage image;
  std::int32_t token_offset = 0;
  std::int32_t token_count = 0;
};

struct ExpandedVisionPrompt {
  std::vector<std::int32_t> token_ids;
  std::vector<PreparedVisionImage> images;
  std::vector<std::int32_t> mrope_t;
  std::vector<std::int32_t> mrope_h;
  std::vector<std::int32_t> mrope_w;
  std::int32_t mrope_delta = 0;
};

// Expands each placeholder `image_pad_token_id` in `raw_ids` into `img.num_tokens()` copies
// and computes exact Qwen4-VL 3D interleaved mRoPE coordinates (t, h, w) and post-vision
// `mrope_delta = final_max_plus1 - total_len` (matching HuggingFace / SGLang get_rope_index).
[[nodiscard]] ExpandedVisionPrompt expand_vision_tokens_and_mrope(
    std::span<const std::int32_t> raw_ids,
    std::vector<ProcessedImage> processed_images,
    std::int32_t image_pad_token_id = 248056,
    std::int32_t spatial_merge = 2);

}  // namespace qwunner::text
