// End-to-end numerical oracle & unit tests for Autobrane PEFT LoRA framework + Inkling-2 runtime & merge CUDA engine.
#include "autobrane/config.h"
#include "autobrane/lora.h"
#include "../src/core/safetensors.h"

#include "core/device.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/prefill/prefill.h"
#include "model/lora.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

#define REQUIRE(cond, msg)                                                                   \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg) << "\n";        \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

std::uint16_t f32_to_bf16_bits(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((w >> 16) | 0x40);
  return static_cast<std::uint16_t>((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

float bf16_bits_to_f32(std::uint16_t b) {
  std::uint32_t w = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

float bf16_round_cpu(float f) { return bf16_bits_to_f32(f32_to_bf16_bits(f)); }

std::vector<float> make_rand(std::size_t n, float scale, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> b(v.size() * sizeof(float));
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

// Reference synthetic PEFT adapter matching exact wassname/inkling-2-mini-*-graft layout on layer 0 & layer 1.
struct SyntheticAdapter {
  fs::path dir;
  int r = 64;
  float alpha = 32.0f;
  float peft_scale = 0.5f;  // 32 / 64

  // Layer 0 matrices (FP32 host ground truth)
  std::vector<float> wq_A, wq_B;        // [64, 2304], [3072, 64]
  std::vector<float> wgate_A, wgate_B;  // [64, 2304], [3072, 64]
  std::vector<float> wk_A, wk_B;        // [64, 2304], [1024, 64]
  std::vector<float> wv_A, wv_B;        // [64, 2304], [1024, 64]
  std::vector<float> wo_A, wo_B;        // [64, 3072], [2304, 64]
  std::vector<float> w1_A, w1_B;        // [1, 64, 2304], [128, 1152, 64]
  std::vector<float> w3_A, w3_B;        // [1, 64, 2304], [128, 1152, 64]
  std::vector<float> w2_A, w2_B;        // [128, 64, 1152], [1, 2304, 64]
};

SyntheticAdapter write_synthetic_adapter(const fs::path& dir) {
  fs::create_directories(dir);
  std::mt19937 rng(20261222);

  SyntheticAdapter sa;
  sa.dir = dir;
  const int H = ingine::model::HIDDEN;
  const int I = ingine::model::INTER;
  const int E = ingine::model::EXPERTS;
  const int r = sa.r;

  sa.wq_A = make_rand(std::size_t(r) * H, 0.08f, rng);
  sa.wq_B = make_rand(std::size_t(3072) * r, 0.08f, rng);
  sa.wgate_A = make_rand(std::size_t(r) * H, 0.08f, rng);
  sa.wgate_B = make_rand(std::size_t(3072) * r, 0.08f, rng);
  sa.wk_A = make_rand(std::size_t(r) * H, 0.08f, rng);
  sa.wk_B = make_rand(std::size_t(1024) * r, 0.08f, rng);
  sa.wv_A = make_rand(std::size_t(r) * H, 0.08f, rng);
  sa.wv_B = make_rand(std::size_t(1024) * r, 0.08f, rng);
  sa.wo_A = make_rand(std::size_t(r) * 3072, 0.08f, rng);
  sa.wo_B = make_rand(std::size_t(H) * r, 0.08f, rng);

  sa.w1_A = make_rand(std::size_t(1) * r * H, 0.08f, rng);
  sa.w1_B = make_rand(std::size_t(E) * I * r, 0.08f, rng);
  sa.w3_A = make_rand(std::size_t(1) * r * H, 0.08f, rng);
  sa.w3_B = make_rand(std::size_t(E) * I * r, 0.08f, rng);
  sa.w2_A = make_rand(std::size_t(E) * r * I, 0.08f, rng);
  sa.w2_B = make_rand(std::size_t(1) * H * r, 0.08f, rng);

  // Write adapter_config.json matching wassname/inkling-2-mini-*-graft
  nlohmann::json cfg = {
      {"peft_type", "LORA"},
      {"base_model_name_or_path", "thinkingmachines/Inkling-2-Mini"},
      {"r", sa.r},
      {"lora_alpha", sa.alpha},
      {"use_rslora", false},
      {"target_modules", "all-linear"},
      {"task_type", "CAUSAL_LM"},
  };
  {
    std::ofstream ofs(dir / "adapter_config.json");
    ofs << cfg.dump(2) << "\n";
  }

  autobrane::SafetensorsWriter sw;
  auto add = [&](const std::string& k, std::vector<int64_t> sh, const std::vector<float>& v) {
    sw.add_tensor_owned(k, "F32", std::move(sh), f32_bytes(v));
  };
  // Populate layer 0 (used for runtime tests + NVFP4/MXFP8 merge tests sequentially)
  {
    const std::string p = "language_model.layers.0.";
    add(p + "attn.wq_du.lora_A.weight", {r, H}, sa.wq_A);
    add(p + "attn.wq_du.lora_B.weight", {3072, r}, sa.wq_B);
    add(p + "attn.gate_attn.lora_A.weight", {r, H}, sa.wgate_A);
    add(p + "attn.gate_attn.lora_B.weight", {3072, r}, sa.wgate_B);
    add(p + "attn.wk_dv.lora_A.weight", {r, H}, sa.wk_A);
    add(p + "attn.wk_dv.lora_B.weight", {1024, r}, sa.wk_B);
    add(p + "attn.wv_dv.lora_A.weight", {r, H}, sa.wv_A);
    add(p + "attn.wv_dv.lora_B.weight", {1024, r}, sa.wv_B);
    add(p + "attn.wo_ud.lora_A.weight", {r, 3072}, sa.wo_A);
    add(p + "attn.wo_ud.lora_B.weight", {H, r}, sa.wo_B);
    add(p + "mlp.experts.w1.lora_A.weight", {1, r, H}, sa.w1_A);
    add(p + "mlp.experts.w1.lora_B.weight", {E, I, r}, sa.w1_B);
    add(p + "mlp.experts.w3.lora_A.weight", {1, r, H}, sa.w3_A);
    add(p + "mlp.experts.w3.lora_B.weight", {E, I, r}, sa.w3_B);
    add(p + "mlp.experts.w2.lora_A.weight", {E, r, I}, sa.w2_A);
    add(p + "mlp.experts.w2.lora_B.weight", {1, H, r}, sa.w2_B);
  }
  sw.write_atomic(dir / "adapter_model.safetensors");
  return sa;
}

// CPU reference: y[N] = scale * B[N, r] @ (A[r, K] @ x[K])
std::vector<float> cpu_lora_matvec(const std::vector<float>& x, const float* A, const float* B,
                                   int N, int K, int r, float scale) {
  std::vector<float> z(r, 0.0f);
  for (int i = 0; i < r; ++i) {
    double s = 0.0;
    for (int k = 0; k < K; ++k) s += double(A[std::size_t(i) * K + k]) * double(x[k]);
    z[i] = static_cast<float>(s);
  }
  std::vector<float> y(N, 0.0f);
  for (int n = 0; n < N; ++n) {
    double s = 0.0;
    for (int i = 0; i < r; ++i) s += double(B[std::size_t(n) * r + i]) * double(z[i]);
    y[n] = static_cast<float>(s * double(scale));
  }
  return y;
}

float rms_rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
  REQUIRE(got.size() == ref.size(), "size mismatch");
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = double(got[i]) - double(ref[i]);
    num += d * d;
    den += double(ref[i]) * double(ref[i]);
  }
  return static_cast<float>(std::sqrt(num / std::max(den, 1e-12)));
}

void test_shared_peft_and_config(const SyntheticAdapter& sa, const fs::path& tmp_root) {
  std::cout << "[test] 1. Shared PEFT parser, discovery & config YAML roundtrip...\n";
  const auto pcfg = autobrane::parse_peft_lora_config(sa.dir);
  REQUIRE(pcfg.from_config_json, "from_config_json");
  REQUIRE(pcfg.r == 64, "rank == 64");
  REQUIRE(std::fabs(pcfg.lora_alpha - 32.0f) < 1e-5f, "alpha == 32");
  REQUIRE(std::fabs(pcfg.scaling_for("layers.0.attn.wq_du", 64) - 0.5f) < 1e-5f, "scaling == 0.5");

  autobrane::PeftLoraConfig rs = pcfg;
  rs.use_rslora = true;
  REQUIRE(std::fabs(rs.scaling_for("layers.0.attn.wq_du", 64) - (32.0f / 8.0f)) < 1e-5f, "rslora scaling == 4.0");

  const auto desc = autobrane::inspect_lora_adapter(sa.dir);
  REQUIRE(desc.model_family == "inkling", "inferred family == inkling");
  REQUIRE(desc.rank == 64, "desc.rank == 64");
  REQUIRE(desc.has_moe_adapters, "has_moe_adapters");
  REQUIRE(desc.num_tensors == 16, "16 tensors on layer 0");

  const auto found = autobrane::discover_lora_adapters({tmp_root});
  REQUIRE(found.size() == 1 && found[0].id == sa.dir.filename().string(), "discover_lora_adapters");

  // Config YAML roundtrip
  auto cfg = autobrane::build_default_config();
  cfg.lora_dir = tmp_root;
  auto* ink = cfg.find_model_mut("inkling");
  REQUIRE(ink != nullptr, "inkling profile exists");
  ink->lora_path = sa.dir;
  ink->lora_scale = 0.75f;
  ink->lora_mode = "merge";
  ink->lora_dtype = "bf16";
  const fs::path cfg_path = tmp_root / "test_config.yaml";
  autobrane::save_config(cfg, cfg_path);
  const auto cfg2 = autobrane::load_or_create_config(cfg_path);
  REQUIRE(cfg2.lora_dir == tmp_root, "lora_dir roundtrip");
  const auto* ink2 = cfg2.find_model("inkling");
  REQUIRE(ink2 != nullptr, "inkling reloaded");
  REQUIRE(ink2->lora_path == sa.dir, "lora_path roundtrip");
  REQUIRE(std::fabs(ink2->lora_scale - 0.75f) < 1e-5f, "lora_scale roundtrip");
  REQUIRE(ink2->lora_mode == "merge", "lora_mode roundtrip");
  REQUIRE(ink2->lora_dtype == "bf16", "lora_dtype roundtrip");
  std::cout << "  [PASS] shared PEFT + config roundtrip\n";
}

void test_inkling_runtime_decode_prefill_and_graph(const SyntheticAdapter& sa, ingine::model::LoraStorage storage,
                                                   const char* label, float rel_tol) {
  std::cout << "[test] 2. Inkling-2 runtime LoRA (" << label << ") decode, prefill & CUDA graph live scale...\n";
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  ingine::model::LoraControl lc;
  lc.path = sa.dir;
  lc.scale = 1.0f;
  lc.mode = ingine::model::LoraMode::Runtime;
  lc.storage = storage;
  ingine::model::LoraRuntime lora(lc, stream);
  REQUIRE(lora.info().loaded && lora.info().active, "runtime lora loaded");
  REQUIRE(lora.info().rank == 64, "rank == 64");
  REQUIRE(lora.info().num_attn_adapters == 5, "5 attn adapters on layer 0");
  REQUIRE(lora.info().num_moe_adapters == 3, "3 moe adapters on layer 0");

  std::mt19937 rng(777);
  constexpr int H = ingine::model::HIDDEN;
  constexpr int I = ingine::model::INTER;
  constexpr int M = 4;
  constexpr int R_SLID = ingine::model::PROJ_ROWS_SLIDING;

  // Prepare BF16-rounded inputs (3 input streams for msgs=true!)
  std::vector<float> h_xin(3 * M * H);
  std::vector<std::uint16_t> h_xin_bf(3 * M * H);
  for (std::size_t i = 0; i < h_xin.size(); ++i) {
    h_xin[i] = bf16_round_cpu(std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng));
    h_xin_bf[i] = f32_to_bf16_bits(h_xin[i]);
  }
  ingine::DeviceBuffer d_xin(h_xin_bf.size() * 2);
  d_xin.copy_from_host(h_xin_bf.data(), h_xin_bf.size() * 2);

  // ---- 2a. Attention proj decode & prefill
  std::vector<float> h_proj_base(M * R_SLID, 0.25f);
  std::vector<std::uint16_t> h_proj_base_bf(M * R_SLID, f32_to_bf16_bits(0.25f));
  ingine::DeviceBuffer d_proj_dec(h_proj_base.size() * 4);
  d_proj_dec.copy_from_host(h_proj_base.data(), h_proj_base.size() * 4);
  lora.apply_proj_decode(0, static_cast<const __nv_bfloat16*>(d_xin.p), M,
                         /*full=*/false, /*msgs=*/true, static_cast<float*>(d_proj_dec.p), R_SLID, stream);

  ingine::DeviceBuffer d_proj_pref(h_proj_base_bf.size() * 2);
  d_proj_pref.copy_from_host(h_proj_base_bf.data(), h_proj_base_bf.size() * 2);
  lora.apply_proj_prefill(0, static_cast<const __nv_bfloat16*>(d_xin.p), M,
                          /*full=*/false, /*msgs=*/true, static_cast<__nv_bfloat16*>(d_proj_pref.p), R_SLID, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> got_proj_dec(M * R_SLID);
  d_proj_dec.copy_to_host(got_proj_dec.data(), got_proj_dec.size() * 4);
  std::vector<std::uint16_t> got_proj_pref_bf(M * R_SLID);
  d_proj_pref.copy_to_host(got_proj_pref_bf.data(), got_proj_pref_bf.size() * 2);

  // Check Q (input 0), K (input 1), V (input 2) segments against CPU reference
  for (int m = 0; m < M; ++m) {
    std::vector<float> x0(h_xin.begin() + (0 * M + m) * H, h_xin.begin() + (0 * M + m + 1) * H);
    std::vector<float> x1(h_xin.begin() + (1 * M + m) * H, h_xin.begin() + (1 * M + m + 1) * H);
    std::vector<float> x2(h_xin.begin() + (2 * M + m) * H, h_xin.begin() + (2 * M + m + 1) * H);
    auto dq = cpu_lora_matvec(x0, sa.wq_A.data(), sa.wq_B.data(), 3072, H, sa.r, sa.peft_scale);
    auto dk = cpu_lora_matvec(x1, sa.wk_A.data(), sa.wk_B.data(), 1024, H, sa.r, sa.peft_scale);
    auto dv = cpu_lora_matvec(x2, sa.wv_A.data(), sa.wv_B.data(), 1024, H, sa.r, sa.peft_scale);
    auto check_seg = [&](int seg, const std::vector<float>& ref_delta) {
      const int b = ingine::model::SEG_BEGIN[seg];
      const int n = ingine::model::SEG_ROWS[seg];
      std::vector<float> gd(n), gp(n), rr(n);
      for (int i = 0; i < n; ++i) {
        gd[i] = got_proj_dec[m * R_SLID + b + i] - 0.25f;
        gp[i] = bf16_bits_to_f32(got_proj_pref_bf[m * R_SLID + b + i]) - 0.25f;
        rr[i] = ref_delta[i];
      }
      const float err_d = rms_rel_err(gd, rr);
      const float err_p = rms_rel_err(gp, rr);
      REQUIRE(err_d < rel_tol, "proj decode error too large: " + std::to_string(err_d));
      REQUIRE(err_p < rel_tol, "proj prefill error too large: " + std::to_string(err_p));
    };
    check_seg(ingine::model::SEG_Q, dq);
    check_seg(ingine::model::SEG_K, dk);
    check_seg(ingine::model::SEG_V, dv);
  }

  // ---- 2b. Attention wo decode + prefill
  std::vector<float> h_ao(M * 3072);
  std::vector<std::uint16_t> h_ao_bf(M * 3072);
  for (std::size_t i = 0; i < h_ao.size(); ++i) {
    h_ao[i] = bf16_round_cpu(std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng));
    h_ao_bf[i] = f32_to_bf16_bits(h_ao[i]);
  }
  ingine::DeviceBuffer d_ao(h_ao_bf.size() * 2);
  d_ao.copy_from_host(h_ao_bf.data(), h_ao_bf.size() * 2);
  const float* d_wo_del = lora.compute_wo_decode(0, static_cast<const __nv_bfloat16*>(d_ao.p), M, stream);
  REQUIRE(d_wo_del != nullptr, "wo delta non-null");
  ingine::DeviceBuffer d_wo_pref(M * H * 2);
  d_wo_pref.fill(0);
  lora.apply_wo_prefill(0, static_cast<const __nv_bfloat16*>(d_ao.p), M, static_cast<__nv_bfloat16*>(d_wo_pref.p), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> got_wo_dec(M * H);
  CUDA_CHECK(cudaMemcpy(got_wo_dec.data(), d_wo_del, got_wo_dec.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<std::uint16_t> got_wo_pref_bf(M * H);
  d_wo_pref.copy_to_host(got_wo_pref_bf.data(), got_wo_pref_bf.size() * 2);
  for (int m = 0; m < M; ++m) {
    std::vector<float> xm(h_ao.begin() + m * 3072, h_ao.begin() + (m + 1) * 3072);
    auto ref = cpu_lora_matvec(xm, sa.wo_A.data(), sa.wo_B.data(), H, 3072, sa.r, sa.peft_scale);
    std::vector<float> gd(got_wo_dec.begin() + m * H, got_wo_dec.begin() + (m + 1) * H);
    std::vector<float> gp(H);
    for (int i = 0; i < H; ++i) gp[i] = bf16_bits_to_f32(got_wo_pref_bf[m * H + i]);
    REQUIRE(rms_rel_err(gd, ref) < rel_tol, "wo decode error");
    REQUIRE(rms_rel_err(gp, ref) < rel_tol, "wo prefill error");
  }

  // ---- 2c. MoE w1/w3 (up) & w2 (down): decode + prefill vs FP32 CPU reference
  std::vector<int> h_idx(M * 8);
  std::vector<float> h_wts(M * 8);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < 8; ++k) {
      h_idx[m * 8 + k] = (m * 13 + k * 7) % 128;
      h_wts[m * 8 + k] = 0.5f + 0.1f * k;
    }
  }
  ingine::DeviceBuffer d_idx(h_idx.size() * 4);
  d_idx.copy_from_host(h_idx.data(), h_idx.size() * 4);
  ingine::DeviceBuffer d_wts(h_wts.size() * 4);
  d_wts.copy_from_host(h_wts.data(), h_wts.size() * 4);

  const float* d_up_dec = lora.compute_moe_up_decode(
      0, static_cast<const __nv_bfloat16*>(d_xin.p), static_cast<const int*>(d_idx.p), M, stream);
  REQUIRE(d_up_dec != nullptr, "moe_up delta non-null");

  // Build prefill MoeWork using real pk::moe_route
  ingine::DeviceBuffer d_counts(128 * 4), d_tiles_n(4), d_pair_tok(M * 8 * 4), d_pair_dst(M * 8 * 4);
  ingine::DeviceBuffer d_tiles(std::size_t(ingine::kernels::prefill::moe_tiles_capacity(M)) * sizeof(int4));
  std::vector<int> h_counts(128, 0);
  for (int e : h_idx) ++h_counts[e];
  d_counts.copy_from_host(h_counts.data(), 128 * 4);
  ingine::kernels::prefill::MoeWork work{
      static_cast<int*>(d_counts.p), static_cast<int*>(d_tiles_n.p),
      static_cast<int4*>(d_tiles.p), static_cast<int*>(d_pair_tok.p), static_cast<int*>(d_pair_dst.p)};
  ingine::kernels::prefill::moe_route(static_cast<const int*>(d_idx.p), M, work, stream);
  const __half* d_up_pref = lora.compute_moe_up_prefill(0, static_cast<const __nv_bfloat16*>(d_xin.p), M, work, stream);
  REQUIRE(d_up_pref != nullptr, "moe_up prefill delta non-null");
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> got_up_dec(M * 8 * 2 * I);
  CUDA_CHECK(cudaMemcpy(got_up_dec.data(), d_up_dec, got_up_dec.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<__half> got_up_pref(M * 8 * 2 * I);
  CUDA_CHECK(cudaMemcpy(got_up_pref.data(), d_up_pref, got_up_pref.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<int> h_pair_dst(M * 8);
  d_pair_dst.copy_to_host(h_pair_dst.data(), M * 8 * 4);

  // Verify every slot (m, k) against exact FP32 CPU w1 (even) and w3 (odd)
  for (int p = 0; p < M * 8; ++p) {
    const int dst_slot = h_pair_dst[p];
    const int m = dst_slot / 8;
    const int e = h_idx[dst_slot];
    std::vector<float> xm(h_xin.begin() + m * H, h_xin.begin() + (m + 1) * H);
    auto dg = cpu_lora_matvec(xm, sa.w1_A.data(), sa.w1_B.data() + std::size_t(e) * I * sa.r, I, H, sa.r, sa.peft_scale);
    auto du = cpu_lora_matvec(xm, sa.w3_A.data(), sa.w3_B.data() + std::size_t(e) * I * sa.r, I, H, sa.r, sa.peft_scale);
    std::vector<float> ref_inter(2 * I), gd(2 * I), gp(2 * I);
    for (int i = 0; i < I; ++i) {
      ref_inter[2 * i] = dg[i];
      ref_inter[2 * i + 1] = du[i];
      gd[2 * i] = got_up_dec[dst_slot * (2 * I) + 2 * i];
      gd[2 * i + 1] = got_up_dec[dst_slot * (2 * I) + 2 * i + 1];
      gp[2 * i] = __half2float(got_up_pref[p * (2 * I) + 2 * i]);
      gp[2 * i + 1] = __half2float(got_up_pref[p * (2 * I) + 2 * i + 1]);
    }
    REQUIRE(rms_rel_err(gd, ref_inter) < rel_tol, "moe_up decode error");
    REQUIRE(rms_rel_err(gp, ref_inter) < rel_tol, "moe_up prefill error");
  }

  // ---- 2d. MoE w2 (down): decode + prefill vs FP32 CPU reference
  std::vector<float> h_act_slot(M * 8 * I);
  std::vector<std::uint16_t> h_act_slot_bf(M * 8 * I);
  for (std::size_t i = 0; i < h_act_slot.size(); ++i) {
    h_act_slot[i] = bf16_round_cpu(std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng));
    h_act_slot_bf[i] = f32_to_bf16_bits(h_act_slot[i]);
  }
  // Prefill act is indexed in expert-sorted pair order p -> slot = h_pair_dst[p]
  std::vector<std::uint16_t> h_act_pair_bf(M * 8 * I);
  for (int p = 0; p < M * 8; ++p) {
    const int sl = h_pair_dst[p];
    std::memcpy(&h_act_pair_bf[p * I], &h_act_slot_bf[sl * I], I * 2);
  }
  ingine::DeviceBuffer d_act_slot(h_act_slot_bf.size() * 2);
  d_act_slot.copy_from_host(h_act_slot_bf.data(), h_act_slot_bf.size() * 2);
  ingine::DeviceBuffer d_act_pair(h_act_pair_bf.size() * 2);
  d_act_pair.copy_from_host(h_act_pair_bf.data(), h_act_pair_bf.size() * 2);

  const float* d_dn_dec = lora.compute_moe_down_decode(
      0, static_cast<const __nv_bfloat16*>(d_act_slot.p), static_cast<const int*>(d_idx.p),
      static_cast<const float*>(d_wts.p), M, stream);
  ingine::DeviceBuffer d_moe_sum(M * H * 2);
  d_moe_sum.fill(0);
  lora.apply_moe_down_prefill(0, static_cast<const __nv_bfloat16*>(d_act_pair.p), M, work,
                              static_cast<const int*>(d_idx.p), static_cast<const float*>(d_wts.p),
                              static_cast<__nv_bfloat16*>(d_moe_sum.p), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> got_dn_dec(M * H);
  CUDA_CHECK(cudaMemcpy(got_dn_dec.data(), d_dn_dec, got_dn_dec.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<std::uint16_t> got_dn_pref_bf(M * H);
  d_moe_sum.copy_to_host(got_dn_pref_bf.data(), got_dn_pref_bf.size() * 2);

  for (int m = 0; m < M; ++m) {
    std::vector<float> ref(H, 0.0f);
    for (int k = 0; k < 8; ++k) {
      const int sl = m * 8 + k;
      const int e = h_idx[sl];
      std::vector<float> ak(h_act_slot.begin() + sl * I, h_act_slot.begin() + (sl + 1) * I);
      auto dy = cpu_lora_matvec(ak, sa.w2_A.data() + std::size_t(e) * sa.r * I, sa.w2_B.data(), H, I, sa.r,
                                sa.peft_scale * h_wts[sl]);
      for (int h = 0; h < H; ++h) ref[h] += dy[h];
    }
    std::vector<float> gd(got_dn_dec.begin() + m * H, got_dn_dec.begin() + (m + 1) * H);
    std::vector<float> gp(H);
    for (int h = 0; h < H; ++h) gp[h] = bf16_bits_to_f32(got_dn_pref_bf[m * H + h]);
    REQUIRE(rms_rel_err(gd, ref) < rel_tol, "moe_down decode error");
    REQUIRE(rms_rel_err(gp, ref) < rel_tol, "moe_down prefill error");
  }

  // ---- 2e. CUDA Graph capture + live scale sweep (0.0 -> 1.0 -> -0.5) with ZERO recapture!
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  const float* g_wo = nullptr;
  const float* g_up = nullptr;
  const float* g_dn = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  g_wo = lora.compute_wo_decode(0, static_cast<const __nv_bfloat16*>(d_ao.p), M, stream);
  g_up = lora.compute_moe_up_decode(0, static_cast<const __nv_bfloat16*>(d_xin.p), static_cast<const int*>(d_idx.p), M,
                                    stream);
  g_dn = lora.compute_moe_down_decode(0, static_cast<const __nv_bfloat16*>(d_act_slot.p),
                                      static_cast<const int*>(d_idx.p), static_cast<const float*>(d_wts.p), M, stream);
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  // Replay at scale = 0.0 -> MUST be bit-exact 0.0f across all delta buffers!
  lora.set_scale(0.0f, stream);
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<float> z_wo(M * H), z_up(M * 8 * 2 * I), z_dn(M * H);
  CUDA_CHECK(cudaMemcpy(z_wo.data(), g_wo, z_wo.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(z_up.data(), g_up, z_up.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(z_dn.data(), g_dn, z_dn.size() * 4, cudaMemcpyDeviceToHost));
  for (float v : z_wo) REQUIRE(v == 0.0f, "graph scale=0 wo must be exact 0");
  for (float v : z_up) REQUIRE(v == 0.0f, "graph scale=0 up must be exact 0");
  for (float v : z_dn) REQUIRE(v == 0.0f, "graph scale=0 dn must be exact 0");

  // Replay SAME graph at scale = -0.5 -> MUST equal -0.5 * got_wo_dec / got_dn_dec!
  lora.set_scale(-0.5f, stream);
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<float> neg_wo(M * H), neg_dn(M * H);
  CUDA_CHECK(cudaMemcpy(neg_wo.data(), g_wo, neg_wo.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(neg_dn.data(), g_dn, neg_dn.size() * 4, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < neg_wo.size(); ++i) {
    REQUIRE(std::fabs(neg_wo[i] - (-0.5f * got_wo_dec[i])) < 1e-4f, "graph scale=-0.5 wo mismatch");
    REQUIRE(std::fabs(neg_dn[i] - (-0.5f * got_dn_dec[i])) < 1e-4f, "graph scale=-0.5 dn mismatch");
  }

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::cout << "  [PASS] runtime LoRA (" << label << ") decode + prefill + CUDA graph live scale verified!\n";
}

void test_inkling_merge_nvfp4_and_mxfp8(const SyntheticAdapter& sa) {
  std::cout << "[test] 3. Inkling-2 load-time GPU merge (FP8 dense + NVFP4 MoE, then BF16 dense + MXFP8 MoE)...\n";
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  constexpr int H = ingine::model::HIDDEN;
  constexpr int I = ingine::model::INTER;
  constexpr int E = ingine::model::EXPERTS;
  constexpr int R = ingine::model::PROJ_ROWS_SLIDING;
  const std::int32_t e_test = 5;

  // Compute CPU reference for first 16 rows of Q, first 16 gate/up pairs of w13[e_test], first 16 rows of w2[e_test]
  std::vector<float> ref_q(16 * H);
  for (int row = 0; row < 16; ++row) {
    for (int c = 0; c < H; ++c) {
      double s = 0.0;
      for (int k = 0; k < sa.r; ++k) s += double(sa.wq_B[row * sa.r + k]) * double(sa.wq_A[k * H + c]);
      ref_q[row * H + c] = static_cast<float>(s * sa.peft_scale);
    }
  }
  std::vector<float> ref13(32 * H);
  for (int p = 0; p < 16; ++p) {
    for (int c = 0; c < H; ++c) {
      double sg = 0.0, su = 0.0;
      for (int k = 0; k < sa.r; ++k) {
        sg += double(sa.w1_B[(std::size_t(e_test) * I + p) * sa.r + k]) * double(sa.w1_A[k * H + c]);
        su += double(sa.w3_B[(std::size_t(e_test) * I + p) * sa.r + k]) * double(sa.w3_A[k * H + c]);
      }
      ref13[(2 * p) * H + c] = static_cast<float>(sg * sa.peft_scale);
      ref13[(2 * p + 1) * H + c] = static_cast<float>(su * sa.peft_scale);
    }
  }
  std::vector<float> ref2(16 * I);
  for (int row = 0; row < 16; ++row) {
    for (int c = 0; c < I; ++c) {
      double s = 0.0;
      for (int k = 0; k < sa.r; ++k) {
        s += double(sa.w2_B[row * sa.r + k]) * double(sa.w2_A[(std::size_t(e_test) * sa.r + k) * I + c]);
      }
      ref2[row * I + c] = static_cast<float>(s * sa.peft_scale);
    }
  }

  auto make_empty_weights = [&]() {
    ingine::model::Weights w;
    w.layers.resize(ingine::model::LAYERS);
    for (int l = 0; l < ingine::model::LAYERS; ++l) {
      w.layers[l].idx = l;
      w.layers[l].full = ingine::model::is_full_layer(l);
      w.layers[l].loop = ingine::model::is_loop_layer(l);
    }
    return w;
  };
  auto alloc_zero = [](ingine::model::Weights& w, std::size_t bytes) {
    w.storage.emplace_back(bytes);
    w.storage.back().fill(0);
    return w.storage.back().p;
  };

  ingine::model::LoraControl lc;
  lc.path = sa.dir;
  lc.scale = 1.0f;
  lc.mode = ingine::model::LoraMode::Merge;

  // ---- 3a. FP8 dense + NVFP4 MoE (~595 MiB weights)
  {
    auto w = make_empty_weights();
    auto& L = w.layers[0];
    L.wproj.w = ingine::model::rm(alloc_zero(w, std::size_t(R) * H), ingine::DType::FP8_E4M3FN, {R, H});
    L.wproj.scale = ingine::model::rm(alloc_zero(w, std::size_t(R) * 4), ingine::DType::FP32, {R});
    L.wo.w = ingine::model::rm(alloc_zero(w, std::size_t(H) * 3072), ingine::DType::FP8_E4M3FN, {H, 3072});
    L.wo.scale = ingine::model::rm(alloc_zero(w, std::size_t(H) * 4), ingine::DType::FP32, {H});
    L.experts.fmt = ingine::model::ExpertFormat::NVFP4;
    L.experts.w13 = ingine::model::rm(alloc_zero(w, std::size_t(E) * 2 * I * (H / 2)), ingine::DType::U8, {E, 2 * I, H / 2});
    L.experts.w13_scale = ingine::model::rm(alloc_zero(w, std::size_t(E) * 2 * I * (H / 16)), ingine::DType::FP8_E4M3FN, {E, 2 * I, H / 16});
    L.experts.w13_factor = ingine::model::rm(alloc_zero(w, std::size_t(E) * 4), ingine::DType::FP32, {E});
    L.experts.w2 = ingine::model::rm(alloc_zero(w, std::size_t(E) * H * (I / 2)), ingine::DType::U8, {E, H, I / 2});
    L.experts.w2_scale = ingine::model::rm(alloc_zero(w, std::size_t(E) * H * (I / 16)), ingine::DType::FP8_E4M3FN, {E, H, I / 16});
    L.experts.w2_factor = ingine::model::rm(alloc_zero(w, std::size_t(E) * 4), ingine::DType::FP32, {E});

    const auto info = ingine::model::apply_lora_merge(w, lc, stream);
    REQUIRE(info.loaded && info.active && info.vram_bytes == 0, "NVFP4 merge info valid with 0 extra VRAM");
    REQUIRE(info.num_attn_adapters == 5 && info.num_moe_adapters == 3, "NVFP4 merge counts match");

    ingine::DeviceBuffer d_q0(std::size_t(3072) * H * 2);
    ingine::kernels::dense::dequant_rows(L.wproj.w.data, static_cast<const float*>(L.wproj.scale.data),
                                         3072, H, static_cast<__nv_bfloat16*>(d_q0.p), stream);
    ingine::DeviceBuffer d_eid(4);
    d_eid.copy_from_host(&e_test, 4);
    ingine::DeviceBuffer d_w13(std::size_t(2 * I) * H * 2), d_w2(std::size_t(H) * I * 2);
    ingine::kernels::moe::dequant_experts(
        L.experts.w13.data, L.experts.w13_scale.data, static_cast<const float*>(L.experts.w13_factor.data),
        static_cast<const std::int32_t*>(d_eid.p), 1, 2 * I, H, ingine::kernels::moe::Format::NVFP4,
        static_cast<__nv_bfloat16*>(d_w13.p), stream);
    ingine::kernels::moe::dequant_experts(
        L.experts.w2.data, L.experts.w2_scale.data, static_cast<const float*>(L.experts.w2_factor.data),
        static_cast<const std::int32_t*>(d_eid.p), 1, H, I, ingine::kernels::moe::Format::NVFP4,
        static_cast<__nv_bfloat16*>(d_w2.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint16_t> h_q(16 * H), h_13(32 * H), h_2(16 * I);
    d_q0.copy_to_host(h_q.data(), h_q.size() * 2);
    d_w13.copy_to_host(h_13.data(), h_13.size() * 2);
    d_w2.copy_to_host(h_2.data(), h_2.size() * 2);
    std::vector<float> g_q(16 * H), g_13(32 * H), g_2(16 * I);
    for (std::size_t i = 0; i < g_q.size(); ++i) g_q[i] = bf16_bits_to_f32(h_q[i]);
    for (std::size_t i = 0; i < g_13.size(); ++i) g_13[i] = bf16_bits_to_f32(h_13[i]);
    for (std::size_t i = 0; i < g_2.size(); ++i) g_2[i] = bf16_bits_to_f32(h_2[i]);

    const float e_fp8 = rms_rel_err(g_q, ref_q);
    const float e_nv13 = rms_rel_err(g_13, ref13);
    const float e_nv2 = rms_rel_err(g_2, ref2);
    std::cout << "  merged FP8+NVFP4 rel_err: dense_Q=" << e_fp8 << " w13=" << e_nv13 << " w2=" << e_nv2 << "\n";
    REQUIRE(e_fp8 < 0.05f, "merged FP8 dense error");
    REQUIRE(e_nv13 < 0.14f && e_nv2 < 0.14f, "NVFP4 merge error within 4-bit quantization bound");
  }

  // ---- 3b. BF16 dense + MXFP8 MoE (~1.08 GiB weights — skip gracefully only if <1.5 GiB free VRAM)
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  if (free_vram >= std::size_t(1500) * 1024 * 1024) {
    auto w = make_empty_weights();
    auto& L = w.layers[0];
    L.wproj.w = ingine::model::rm(alloc_zero(w, std::size_t(R) * H * 2), ingine::DType::BF16, {R, H});
    L.wo.w = ingine::model::rm(alloc_zero(w, std::size_t(H) * 3072 * 2), ingine::DType::BF16, {H, 3072});
    L.experts.fmt = ingine::model::ExpertFormat::MXFP8;
    L.experts.w13 = ingine::model::rm(alloc_zero(w, std::size_t(E) * 2 * I * H), ingine::DType::FP8_E4M3FN, {E, 2 * I, H});
    L.experts.w13_scale = ingine::model::rm(alloc_zero(w, std::size_t(E) * 2 * I * (H / 32)), ingine::DType::U8, {E, 2 * I, H / 32});
    L.experts.w2 = ingine::model::rm(alloc_zero(w, std::size_t(E) * H * I), ingine::DType::FP8_E4M3FN, {E, H, I});
    L.experts.w2_scale = ingine::model::rm(alloc_zero(w, std::size_t(E) * H * (I / 32)), ingine::DType::U8, {E, H, I / 32});

    const auto info = ingine::model::apply_lora_merge(w, lc, stream);
    REQUIRE(info.loaded && info.active && info.vram_bytes == 0, "MXFP8 merge info valid with 0 extra VRAM");
    REQUIRE(info.num_attn_adapters == 5 && info.num_moe_adapters == 3, "MXFP8 merge counts match");

    ingine::DeviceBuffer d_eid(4);
    d_eid.copy_from_host(&e_test, 4);
    ingine::DeviceBuffer d_w13(std::size_t(2 * I) * H * 2), d_w2(std::size_t(H) * I * 2);
    ingine::kernels::moe::dequant_experts(
        L.experts.w13.data, L.experts.w13_scale.data, nullptr, static_cast<const std::int32_t*>(d_eid.p),
        1, 2 * I, H, ingine::kernels::moe::Format::MXFP8, static_cast<__nv_bfloat16*>(d_w13.p), stream);
    ingine::kernels::moe::dequant_experts(
        L.experts.w2.data, L.experts.w2_scale.data, nullptr, static_cast<const std::int32_t*>(d_eid.p),
        1, H, I, ingine::kernels::moe::Format::MXFP8, static_cast<__nv_bfloat16*>(d_w2.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint16_t> h_q(16 * H), h_13(32 * H), h_2(16 * I);
    CUDA_CHECK(cudaMemcpy(h_q.data(), L.wproj.w.data, h_q.size() * 2, cudaMemcpyDeviceToHost));
    d_w13.copy_to_host(h_13.data(), h_13.size() * 2);
    d_w2.copy_to_host(h_2.data(), h_2.size() * 2);
    std::vector<float> g_q(16 * H), g_13(32 * H), g_2(16 * I);
    for (std::size_t i = 0; i < g_q.size(); ++i) g_q[i] = bf16_bits_to_f32(h_q[i]);
    for (std::size_t i = 0; i < g_13.size(); ++i) g_13[i] = bf16_bits_to_f32(h_13[i]);
    for (std::size_t i = 0; i < g_2.size(); ++i) g_2[i] = bf16_bits_to_f32(h_2[i]);

    const float e_bf16 = rms_rel_err(g_q, ref_q);
    const float e_mx13 = rms_rel_err(g_13, ref13);
    const float e_mx2 = rms_rel_err(g_2, ref2);
    std::cout << "  merged BF16+MXFP8 rel_err: dense_Q=" << e_bf16 << " w13=" << e_mx13 << " w2=" << e_mx2 << "\n";
    REQUIRE(e_bf16 < 0.005f, "merged BF16 dense error");
    REQUIRE(e_mx13 < 0.05f && e_mx2 < 0.05f, "MXFP8 merge error within 8-bit quantization bound");
  } else {
    std::cout << "  [SKIP] MXFP8 merge subtest (free VRAM=" << (free_vram / (1024 * 1024))
              << " MiB < 1500 MiB)\n";
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  std::cout << "  [PASS] load-time GPU merge (FP8/BF16 dense + NVFP4/MXFP8 MoE) verified!\n";
}

}  // namespace

int main() {
  const fs::path tmp_root = fs::temp_directory_path() / "autobrane_test_inkling_lora";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  const auto sa = write_synthetic_adapter(tmp_root / "inkling-2-mini-synthetic-graft");

  test_shared_peft_and_config(sa, tmp_root);

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
    // Select primary GPU (largest VRAM)
    int best_dev = 0;
    std::size_t best_mem = 0;
    for (int d = 0; d < dev_count; ++d) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.totalGlobalMem > best_mem) {
        best_mem = prop.totalGlobalMem;
        best_dev = d;
      }
    }
    CUDA_CHECK(cudaSetDevice(best_dev));
    test_inkling_runtime_decode_prefill_and_graph(sa, ingine::model::LoraStorage::BF16, "BF16", 0.015f);
    test_inkling_runtime_decode_prefill_and_graph(sa, ingine::model::LoraStorage::Auto, "Auto/FP8-MoE", 0.06f);
    test_inkling_runtime_decode_prefill_and_graph(sa, ingine::model::LoraStorage::FP8, "FP8-All", 0.07f);
    test_inkling_merge_nvfp4_and_mxfp8(sa);
  } else {
    std::cout << "[SKIP] No CUDA GPU detected; skipped GPU kernel oracle tests\n";
  }

  fs::remove_all(tmp_root, ec);
  std::cout << "[ALL PASS] test_inkling_lora\n";
  return 0;
}
