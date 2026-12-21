#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace autobrane {

struct NpyArray {
  std::string descr;              // e.g. "<f4", "<f2", "<f8", "<i4", "<i8", "<U16"
  std::vector<int64_t> shape;
  bool fortran_order = false;
  std::vector<uint8_t> raw;

  [[nodiscard]] int64_t numel() const noexcept {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }

  // Converts floating-point arrays (<f2, <f4, <f8) to FP32.
  [[nodiscard]] std::vector<float> to_f32() const;
  // Converts floating-point arrays (<f2, <f4, <f8) to FP64.
  [[nodiscard]] std::vector<double> to_f64() const;
  // Decodes Unicode (<U*) or ASCII (|S*) 1D string arrays.
  [[nodiscard]] std::vector<std::string> to_strings() const;

  static NpyArray from_f32(std::vector<int64_t> shape, const float* data);
  static NpyArray from_f64(std::vector<int64_t> shape, const double* data);
  static NpyArray from_i32(std::vector<int64_t> shape, const int32_t* data);
  static NpyArray from_strings(const std::vector<std::string>& strings);
};

// Native C++20 .npy & .npz (ZIP Store/Deflate via system zlib) I/O — zero Python.
NpyArray parse_npy_bytes(const uint8_t* data, std::size_t len);
std::vector<uint8_t> serialize_npy_bytes(const NpyArray& arr);

std::unordered_map<std::string, NpyArray> load_npz(const std::filesystem::path& path);
void save_npz_atomic(const std::unordered_map<std::string, NpyArray>& arrays,
                     const std::filesystem::path& path, bool compress = false);

}  // namespace autobrane
