// Unit tests for Meta Muse Glimmer 1.5 runtime PEFT LoRA engine (MaskLoraRuntime):
//   1. Fragment-ordered ActQuantBufs (INT8 and 2-plane INT16) dot-product + B*A accuracy vs CPU ref
//   2. CUDA graph capture/replay with live set_scale() updates (0.0x bypass, 1.0x, -0.5x) without recapture
//   3. Strict rejection of unsupported target projections (e.g. mlp.gate_proj)
//   4. Legacy BF16 hook accuracy
//   5. Real Muse-Glimmer-1.5-30B-Thinkingless adapter load & numerical check (when present locally)

#include "autobrane/lora.h"
#include "model/lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("ASSERT FAILED: " + msg);
}

void write_safetensors_bf16(
    const fs::path& path,
    const std::vector<std::tuple<std::string, std::vector<std::int64_t>, std::vector<__nv_bfloat16>>>& tensors) {
  nlohmann::json hdr = nlohmann::json::object();
  std::size_t off = 0;
  for (const auto& [name, shape, data] : tensors) {
    const std::size_t bytes = data.size() * sizeof(__nv_bfloat16);
    hdr[name] = {
        {"dtype", "BF16"},
        {"shape", shape},
        {"data_offsets", {off, off + bytes}},
    };
    off += bytes;
  }
  std::string hdr_str = hdr.dump();
  while ((8 + hdr_str.size()) % 8 != 0) hdr_str.push_back(' ');
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());

  std::ofstream ofs(path, std::ios::binary);
  require(static_cast<bool>(ofs), "failed to open " + path.string());
  ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
  ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& [name, shape, data] : tensors) {
    (void)name;
    (void)shape;
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(__nv_bfloat16)));
  }
}

void pack_row_to_act_frag(const std::vector<float>& row, bool act16,
                          std::int8_t* dst_lo, std::int8_t* dst_hi, float& out_scale) {
  const int K = static_cast<int>(row.size());
  require(K % 256 == 0, "K must be multiple of 256");
  float amax = 0.0f;
  for (float v : row) amax = std::max(amax, std::fabs(v));
  const float lim = act16 ? 32639.0f : 127.0f;
  const int ilim = static_cast<int>(lim);
  float sc = std::max(amax / lim, 5.9604645e-8f);
  out_scale = sc;

  const int n_groups = K / 256;
  for (int g = 0; g < n_groups; ++g) {
    for (int lane = 0; lane < 32; ++lane) {
      std::uint8_t lo_bytes[8]{};
      std::uint8_t hi_bytes[8]{};
      for (int j = 0; j < 8; ++j) {
        int c = static_cast<int>(std::lrintf(row[g * 256 + lane * 8 + j] / sc));
        c = std::clamp(c, -ilim, ilim);
        const std::int32_t l = static_cast<std::int32_t>(static_cast<std::int8_t>(c & 0xFF));
        const std::int32_t h = (c - l) >> 8;
        lo_bytes[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(l));
        hi_bytes[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(h));
      }
      const std::uint32_t q = static_cast<std::uint32_t>(lane) & 3u;
      const std::size_t at = static_cast<std::size_t>(g) * 256u +
                             (q & 1u) * 128u + (static_cast<std::uint32_t>(lane) >> 2) * 8u +
                             (q >> 1) * 4u;
      std::memcpy(dst_lo + at, lo_bytes, 4);
      std::memcpy(dst_lo + at + 64u, lo_bytes + 4, 4);
      if (act16 && dst_hi) {
        std::memcpy(dst_hi + at, hi_bytes, 4);
        std::memcpy(dst_hi + at + 64u, hi_bytes + 4, 4);
      }
    }
  }
}

void test_synthetic_act_and_graphs() {
  mask::TextConfig tc;
  tc.hidden_size = 512;
  tc.num_attention_heads = 4;
  tc.num_key_value_heads = 2;
  tc.head_dim = 128;  // q_dim = 512, kv_dim = 256, qkvg_rows = 1536
  tc.num_hidden_layers = 4;

  const int H = tc.hidden_size;
  const int q_dim = tc.num_attention_heads * tc.head_dim;
  const int kv_dim = tc.num_key_value_heads * tc.head_dim;
  const int qkvg_rows = 2 * q_dim + 2 * kv_dim;
  const int gate_off = q_dim + 2 * kv_dim;
  const int rank = 3;
  const int T = 5;

  const fs::path dir = fs::temp_directory_path() / "autobrane_test_muse_lora";
  fs::remove_all(dir);
  fs::create_directories(dir);

  {
    std::ofstream cfg_ofs(dir / "adapter_config.json");
    cfg_ofs << nlohmann::json{
        {"peft_type", "LORA"},
        {"base_model_name_or_path", "meta-models/Muse-Glimmer-1.5-30B"},
        {"r", rank},
        {"lora_alpha", 6.0f},  // peft_scaling = 2.0
    }.dump();
  }

  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  auto rand_bf16 = [&](int n) {
    std::vector<__nv_bfloat16> v(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = __float2bfloat16(dist(rng));
    return v;
  };

  const auto o_A = rand_bf16(rank * q_dim);
  const auto o_B = rand_bf16(H * rank);
  const auto g_A = rand_bf16(rank * H);
  const auto g_B = rand_bf16(q_dim * rank);

  write_safetensors_bf16(dir / "adapter_model.safetensors", {
      {"base_model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight", {rank, q_dim}, o_A},
      {"base_model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight", {H, rank}, o_B},
      {"base_model.model.language_model.layers.3.self_attn.gate_proj.lora_A.weight", {rank, H}, g_A},
      {"base_model.model.language_model.layers.3.self_attn.gate_proj.lora_B.weight", {q_dim, rank}, g_B},
  });

  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  mask::MaskLoraRuntime lora(tc, dir, 1.0f, 16, stream);
  require(lora.info().loaded && lora.info().num_attn_adapters == 2, "expected 2 loaded adapters");
  require(std::fabs(lora.info().peft_scaling - 2.0f) < 1e-5f, "expected peft_scaling=2.0");

  auto cpu_ref = [&](const std::vector<float>& x_q,
                     const std::vector<__nv_bfloat16>& A,
                     const std::vector<__nv_bfloat16>& B,
                     int in_d, int out_d, float user_scale, float peft_scale) {
    std::vector<float> out(static_cast<std::size_t>(T) * out_d, 0.0f);
    for (int t = 0; t < T; ++t) {
      std::vector<float> tmp(rank, 0.0f);
      for (int r = 0; r < rank; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < in_d; ++i) {
          acc += x_q[t * in_d + i] * __bfloat162float(A[r * in_d + i]);
        }
        tmp[r] = acc;
      }
      for (int n = 0; n < out_d; ++n) {
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += __bfloat162float(B[n * rank + r]) * tmp[r];
        out[t * out_d + n] = user_scale * peft_scale * acc;
      }
    }
    return out;
  };

  for (bool act16 : {false, true}) {
    std::vector<float> x_raw(static_cast<std::size_t>(T) * H);
    for (float& v : x_raw) v = dist(rng) * 3.0f;

    std::vector<std::int8_t> h_lo(static_cast<std::size_t>(T) * H, 0);
    std::vector<std::int8_t> h_hi(static_cast<std::size_t>(T) * H, 0);
    std::vector<float> h_sc(T, 1.0f);
    std::vector<float> x_deq(static_cast<std::size_t>(T) * H, 0.0f);

    for (int t = 0; t < T; ++t) {
      std::vector<float> row(x_raw.begin() + t * H, x_raw.begin() + (t + 1) * H);
      pack_row_to_act_frag(row, act16, h_lo.data() + t * H, h_hi.data() + t * H, h_sc[t]);
      const float lim = act16 ? 32639.0f : 127.0f;
      const int ilim = static_cast<int>(lim);
      for (int i = 0; i < H; ++i) {
        int c = std::clamp(static_cast<int>(std::lrintf(row[i] / h_sc[t])), -ilim, ilim);
        x_deq[t * H + i] = static_cast<float>(c) * h_sc[t];
      }
    }

    mask::kernels::ActQuantBufs act{};
    act.code_stride = H;
    check_cuda(cudaMalloc(&act.codes, h_lo.size()), "malloc codes");
    check_cuda(cudaMemcpyAsync(act.codes, h_lo.data(), h_lo.size(), cudaMemcpyHostToDevice, stream), "copy codes");
    if (act16) {
      check_cuda(cudaMalloc(&act.codes_hi, h_hi.size()), "malloc codes_hi");
      check_cuda(cudaMemcpyAsync(act.codes_hi, h_hi.data(), h_hi.size(), cudaMemcpyHostToDevice, stream), "copy codes_hi");
    }
    check_cuda(cudaMalloc(&act.scale, T * sizeof(float)), "malloc scale");
    check_cuda(cudaMemcpyAsync(act.scale, h_sc.data(), T * sizeof(float), cudaMemcpyHostToDevice, stream), "copy scale");

    float* d_y_o = nullptr;
    float* d_y_qkvg = nullptr;
    check_cuda(cudaMalloc(&d_y_o, static_cast<std::size_t>(T) * H * sizeof(float)), "malloc d_y_o");
    check_cuda(cudaMalloc(&d_y_qkvg, static_cast<std::size_t>(T) * qkvg_rows * sizeof(float)), "malloc d_y_qkvg");

    // Capture CUDA graph ONCE, then replay across different live scales (no recapture!).
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
    lora.apply_o_from_act(1, act, act16, T, d_y_o, H, stream);
    lora.apply_qkvg_from_act(3, act, act16, T, d_y_qkvg, qkvg_rows, q_dim, kv_dim, stream);
    check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&gexec, graph, 0), "instantiate");
    cudaGraphDestroy(graph);

    const std::vector<float> base_o(static_cast<std::size_t>(T) * H, 1.25f);
    const std::vector<float> base_qkvg(static_cast<std::size_t>(T) * qkvg_rows, -0.75f);

    for (float sc : {0.0f, 1.0f, -0.5f}) {
      lora.set_scale(sc, stream);
      check_cuda(cudaMemcpyAsync(d_y_o, base_o.data(), base_o.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "init o");
      check_cuda(cudaMemcpyAsync(d_y_qkvg, base_qkvg.data(), base_qkvg.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "init qkvg");
      check_cuda(cudaGraphLaunch(gexec, stream), "graph launch");
      check_cuda(cudaStreamSynchronize(stream), "sync");

      std::vector<float> got_o(base_o.size());
      std::vector<float> got_qkvg(base_qkvg.size());
      check_cuda(cudaMemcpy(got_o.data(), d_y_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h o");
      check_cuda(cudaMemcpy(got_qkvg.data(), d_y_qkvg, got_qkvg.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h qkvg");

      const auto ref_o = cpu_ref(x_deq, o_A, o_B, q_dim, H, sc, 2.0f);
      const auto ref_g = cpu_ref(x_deq, g_A, g_B, H, q_dim, sc, 2.0f);

      float max_err_o = 0.0f;
      for (std::size_t i = 0; i < got_o.size(); ++i) {
        if (sc == 0.0f) {
          require(got_o[i] == base_o[i], "scale=0 must leave o_proj bit-exact");
        }
        max_err_o = std::max(max_err_o, std::fabs(got_o[i] - (base_o[i] + ref_o[i])));
      }
      float max_err_g = 0.0f;
      for (int t = 0; t < T; ++t) {
        for (int n = 0; n < qkvg_rows; ++n) {
          const float got = got_qkvg[t * qkvg_rows + n];
          const float expected = base_qkvg[t * qkvg_rows + n] +
                                 (n >= gate_off ? ref_g[t * q_dim + (n - gate_off)] : 0.0f);
          if (sc == 0.0f || n < gate_off) {
            require(got == base_qkvg[t * qkvg_rows + n], "untouched qkvg slice must stay bit-exact");
          }
          max_err_g = std::max(max_err_g, std::fabs(got - expected));
        }
      }
      require(max_err_o < 1e-4f, "o_proj error too large: " + std::to_string(max_err_o));
      require(max_err_g < 1e-4f, "gate_proj error too large: " + std::to_string(max_err_g));
    }

    cudaGraphExecDestroy(gexec);
    cudaFree(d_y_o);
    cudaFree(d_y_qkvg);
    cudaFree(act.codes);
    if (act.codes_hi) cudaFree(act.codes_hi);
    cudaFree(act.scale);
  }

  // Test legacy BF16 path accuracy
  {
    std::vector<__nv_bfloat16> x_bf16 = rand_bf16(T * H);
    std::vector<__nv_bfloat16> y_bf16(static_cast<std::size_t>(T) * q_dim, __float2bfloat16(0.5f));
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_y = nullptr;
    check_cuda(cudaMalloc(&d_x, x_bf16.size() * 2), "malloc bf16 x");
    check_cuda(cudaMalloc(&d_y, y_bf16.size() * 2), "malloc bf16 y");
    check_cuda(cudaMemcpyAsync(d_x, x_bf16.data(), x_bf16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d x");
    check_cuda(cudaMemcpyAsync(d_y, y_bf16.data(), y_bf16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d y");
    lora.set_scale(1.0f, stream);
    lora.apply_pair_bf16(lora.layer(3).gate_proj, d_x, T, d_y, stream);
    check_cuda(cudaStreamSynchronize(stream), "sync bf16");
    std::vector<__nv_bfloat16> got(y_bf16.size());
    check_cuda(cudaMemcpy(got.data(), d_y, got.size() * 2, cudaMemcpyDeviceToHost), "d2h bf16 y");
    std::vector<float> xf(x_bf16.size());
    for (std::size_t i = 0; i < xf.size(); ++i) xf[i] = __bfloat162float(x_bf16[i]);
    const auto ref = cpu_ref(xf, g_A, g_B, H, q_dim, 1.0f, 2.0f);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
      max_err = std::max(max_err, std::fabs(__bfloat162float(got[i]) - (0.5f + ref[i])));
    }
    require(max_err < 0.02f, "bf16 gate_proj error too large: " + std::to_string(max_err));
    cudaFree(d_x);
    cudaFree(d_y);
  }

  // Test strict rejection of unsupported projection (mlp.gate_proj)
  const fs::path bad_dir = fs::temp_directory_path() / "autobrane_test_muse_lora_bad";
  fs::remove_all(bad_dir);
  fs::create_directories(bad_dir);
  write_safetensors_bf16(bad_dir / "adapter_model.safetensors", {
      {"base_model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight", {1, H}, rand_bf16(H)},
      {"base_model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight", {H, 1}, rand_bf16(H)},
  });
  bool threw = false;
  try {
    mask::MaskLoraRuntime bad(tc, bad_dir, 1.0f, 16, stream);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "expected unsupported mlp.gate_proj adapter to throw");

  cudaStreamDestroy(stream);
  fs::remove_all(dir);
  fs::remove_all(bad_dir);
  std::cout << "[PASS] synthetic INT8/INT16 fragment LoRA, CUDA graph live scale, BF16 path, bad-key reject\n";
}

void test_real_thinkingless_adapter() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const fs::path p = fs::path(home) / ".local/share/autobrane/loras/Muse-Glimmer-1.5-30B-Thinkingless";
  if (!fs::exists(p / "adapter_model.safetensors")) {
    std::cout << "[SKIP] real Thinkingless adapter not found at " << p << "\n";
    return;
  }

  const auto desc = autobrane::inspect_lora_adapter(p);
  require(desc.model_family == "muse_glimmer", "expected muse_glimmer family, got " + desc.model_family);
  require(desc.rank == 1, "expected rank=1");

  mask::TextConfig tc;
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  mask::MaskLoraRuntime lora(tc, p, 1.0f, 16, stream);
  const auto& info = lora.info();
  require(info.loaded && info.active, "expected Thinkingless loaded & active");
  require(info.rank == 1, "expected rank 1");
  require(std::fabs(info.peft_scaling - 1.0f) < 1e-6f, "expected peft_scaling 1.0");
  require(info.num_attn_adapters == 11, "expected 11 sites");
  for (int l : {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}) {
    require(lora.layer(l).o_proj.valid(), "missing o_proj at layer " + std::to_string(l));
  }
  require(lora.layer(51).gate_proj.valid(), "missing gate_proj at layer 51");
  for (int l : {0, 1, 2, 4, 40, 50}) {
    require(!lora.layer(l).has_o() && !lora.layer(l).has_qkvg(),
            "unexpected adapter at layer " + std::to_string(l));
  }
  cudaStreamDestroy(stream);
  std::cout << "[PASS] real Thinkingless adapter loaded (" << info.num_attn_adapters
            << " sites, r=" << info.rank << ", vram=" << info.vram_bytes << " B, "
            << info.load_ms << " ms)\n";
}

}  // namespace

int main() {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      std::cout << "[SKIP] no CUDA GPU available\n";
      return 0;
    }
    int best = 0;
    int best_cc = -1;
    std::size_t best_free = 0;
    for (int i = 0; i < count; ++i) {
      if (cudaSetDevice(i) != cudaSuccess) continue;
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
      std::size_t f = 0, tot = 0;
      if (cudaMemGetInfo(&f, &tot) != cudaSuccess) continue;
      const int cc = prop.major * 10 + prop.minor;
      if (cc > best_cc || (cc == best_cc && f > best_free)) {
        best_cc = cc;
        best_free = f;
        best = i;
      }
    }
    check_cuda(cudaSetDevice(best), "cudaSetDevice");
    test_synthetic_act_and_graphs();
    test_real_thinkingless_adapter();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[FAIL] " << ex.what() << "\n";
    return 1;
  }
}
