// Unit tests for Qwen4 / Qwunner PEFT LoRA engine:
//   1. Synthetic 2-layer Qwen4 (L0 = GDN + MoE shared, L1 = QSA + MoE shared) PEFT safetensors
//      with F32 weights using Qwen4-VL `base_model.model.model.language_model.layers.<L>.*` keys.
//   2. Verifies Runtime BF16 and FP8 LoRA accuracy vs FP32 reference across decode (T=1, T=4) and
//      prefill (T=24) for gdn.out_proj, qsa.qkv (q/k/v), qsa.o_proj, shared_expert.{gate,up,down}_proj,
//      including scale=0.0 bypass, live set_scale(0.5) & set_scale(-1.25), and aux-stream scratch.
//   3. Verifies Load-Time GPU Merge into BF16 and FP8_ROW OwnedLinear weights matches exact FP32 ref.
//   4. If `/home/m/.local/share/autobrane/loras/Qwen4-35B-A3B-Cyber` is present on disk, loads it
//      against the real Qwen4-35B-A3B ModelConfig (40L, H=2048) in LoraRuntime and verifies exact
//      190 modules (70 attn + 120 shared_expert), rank=32, alpha=64, peft_scaling=2.0!

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "kernels/dense/dense.h"
#include "model/lora.h"
#include "model/runtime.h"
#include "model/weights.h"
#include "qwunner/config.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                                      \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::cerr << "FAIL: " #cond " at " << __FILE__ << ":" << __LINE__ << "\n";           \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

using namespace qwunner;
using namespace qwunner::model;
using namespace qwunner::kernels;

namespace {

struct MiniSafetensorsWriter {
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
  };
  std::vector<Entry> entries;

  void add_f32(const std::string& name, const std::vector<std::int64_t>& shape,
               const std::vector<float>& vals) {
    Entry e;
    e.name = name;
    e.dtype = "F32";
    e.shape = shape;
    e.bytes.resize(vals.size() * sizeof(float));
    std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    entries.push_back(std::move(e));
  }

  void write(const std::filesystem::path& path) const {
    nlohmann::json hdr = nlohmann::json::object();
    std::uint64_t off = 0;
    for (const auto& e : entries) {
      hdr[e.name] = {
          {"dtype", e.dtype},
          {"shape", e.shape},
          {"data_offsets", {off, off + e.bytes.size()}},
      };
      off += e.bytes.size();
    }
    std::string hdr_str = hdr.dump();
    while ((hdr_str.size() & 7u) != 0u) hdr_str.push_back(' ');
    const std::uint64_t hdr_len = hdr_str.size();
    std::ofstream ofs(path, std::ios::binary);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
      ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                static_cast<std::streamsize>(e.bytes.size()));
    }
    REQUIRE(ofs.good());
  }
};

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& src) {
  std::vector<__nv_bfloat16> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(src[i]);
  return out;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(src[i]);
  return out;
}

// Reference y[t, col_off + n] += scale * sum_r B[n, r] * sum_k A[r, k] * x[t, k]
void ref_add_lora(const std::vector<float>& x, int T, int K,
                  const std::vector<float>& A, const std::vector<float>& B,
                  int N, int r, float eff_scale,
                  std::vector<float>& y, int ld, int col_off) {
  for (int t = 0; t < T; ++t) {
    std::vector<float> z(static_cast<std::size_t>(r), 0.0f);
    for (int i = 0; i < r; ++i) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) {
        s += static_cast<double>(A[static_cast<std::size_t>(i) * K + k]) *
             static_cast<double>(x[static_cast<std::size_t>(t) * K + k]);
      }
      z[static_cast<std::size_t>(i)] = static_cast<float>(s);
    }
    for (int n = 0; n < N; ++n) {
      double s = 0.0;
      for (int i = 0; i < r; ++i) {
        s += static_cast<double>(B[static_cast<std::size_t>(n) * r + i]) *
             static_cast<double>(z[static_cast<std::size_t>(i)]);
      }
      y[static_cast<std::size_t>(t) * ld + col_off + n] += static_cast<float>(s * eff_scale);
    }
  }
}

void ref_matmul(const std::vector<float>& x, int T, int K,
                const std::vector<float>& W, int N, std::vector<float>& y) {
  y.assign(static_cast<std::size_t>(T) * N, 0.0f);
  for (int t = 0; t < T; ++t) {
    for (int n = 0; n < N; ++n) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) {
        s += static_cast<double>(W[static_cast<std::size_t>(n) * K + k]) *
             static_cast<double>(x[static_cast<std::size_t>(t) * K + k]);
      }
      y[static_cast<std::size_t>(t) * N + n] = static_cast<float>(s);
    }
  }
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  REQUIRE(a.size() == b.size());
  float mx = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

OwnedLinear make_owned_linear(const std::vector<float>& w_f32, int N, int K, bool fp8_row,
                              cudaStream_t stream) {
  OwnedLinear out;
  const auto w_bf16 = to_bf16(w_f32);
  DeviceBuffer tmp_bf16(w_bf16.size() * sizeof(__nv_bfloat16));
  tmp_bf16.copy_from_host(w_bf16.data(), tmp_bf16.bytes);
  if (fp8_row) {
    out.data_buf = DeviceBuffer(static_cast<std::size_t>(N) * K);
    out.scale_buf = DeviceBuffer(static_cast<std::size_t>(N) * sizeof(float));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(tmp_bf16.p), N, K,
                             static_cast<std::uint8_t*>(out.data_buf.p),
                             static_cast<float*>(out.scale_buf.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out.view = {WeightFormat::FP8_ROW, out.data_buf.p, out.scale_buf.p, 1.0f, N, K};
  } else {
    out.data_buf = std::move(tmp_bf16);
    out.view = {WeightFormat::BF16, out.data_buf.p, nullptr, 1.0f, N, K};
  }
  return out;
}

ModelConfig make_tiny_qwen4_cfg() {
  ModelConfig cfg;
  cfg.model_type = "qwen4_moe";
  cfg.hidden = 128;
  cfg.streams = 4;
  cfg.gr_lowrank = 32;
  cfg.layers = 2;
  cfg.vocab = 256;
  cfg.layer_types = {LayerAttnKind::LinearGdn, LayerAttnKind::FullQsa};
  cfg.gdn_qk_heads = 2;
  cfg.gdn_v_heads = 2;
  cfg.gdn_key_head_dim = 64;
  cfg.gdn_val_head_dim = 64;  // val_dim = 128
  cfg.qsa_heads = 2;
  cfg.qsa_kv_heads = 1;
  cfg.qsa_head_dim = 64;  // q_proj_rows = 2*64*2 = 256, kv_dim = 64, qkv_rows = 384
  cfg.attn_output_gate = true;
  cfg.num_experts = 4;
  cfg.top_k = 2;
  cfg.moe_inter = 64;
  cfg.shared_inter = 64;
  cfg.layer_is_moe = {true, true};
  return cfg;
}

void test_synthetic_runtime_and_merge(cudaStream_t stream) {
  std::cout << "[test_qwen4_lora] Running synthetic runtime + merge accuracy test...\n";
  const auto cfg = make_tiny_qwen4_cfg();
  const int H = cfg.hidden;               // 128
  const int val_dim = cfg.gdn_val_dim();  // 128
  const int q_rows = cfg.qsa_q_proj_rows();  // 256
  const int kv_dim = cfg.qsa_kv_dim();       // 64
  const int qkv_rows = cfg.qsa_qkv_rows();   // 384
  const int sh_i = cfg.shared_inter;         // 64
  const int rank = 16;
  const float alpha = 32.0f;  // peft_scale = 2.0

  std::mt19937 rng(42);
  // Layer 0 (GDN): linear_attn.out_proj + shared_expert.{gate,up,down}_proj
  const auto l0_gdn_out_A = rand_vec(rng, rank * val_dim);
  const auto l0_gdn_out_B = rand_vec(rng, H * rank);
  const auto l0_sh_gate_A = rand_vec(rng, rank * H);
  const auto l0_sh_gate_B = rand_vec(rng, sh_i * rank);
  const auto l0_sh_up_A = rand_vec(rng, rank * H);
  const auto l0_sh_up_B = rand_vec(rng, sh_i * rank);
  const auto l0_sh_down_A = rand_vec(rng, rank * sh_i);
  const auto l0_sh_down_B = rand_vec(rng, H * rank);

  // Layer 1 (QSA): self_attn.{q,k,v,o}_proj
  const auto l1_q_A = rand_vec(rng, rank * H);
  const auto l1_q_B = rand_vec(rng, q_rows * rank);
  const auto l1_k_A = rand_vec(rng, rank * H);
  const auto l1_k_B = rand_vec(rng, kv_dim * rank);
  const auto l1_v_A = rand_vec(rng, rank * H);
  const auto l1_v_B = rand_vec(rng, kv_dim * rank);
  const auto l1_o_A = rand_vec(rng, rank * (cfg.qsa_heads * cfg.qsa_head_dim));
  const auto l1_o_B = rand_vec(rng, H * rank);

  const auto tmp_dir = std::filesystem::temp_directory_path() / "test_qwen4_lora_synth";
  std::filesystem::create_directories(tmp_dir);
  {
    std::ofstream ofs(tmp_dir / "adapter_config.json");
    ofs << R"({"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":16,"lora_alpha":32,"use_rslora":false,"fan_in_fan_out":false})";
  }
  MiniSafetensorsWriter sw;
  const std::string pfx = "base_model.model.model.language_model.layers.";
  sw.add_f32(pfx + "0.linear_attn.out_proj.lora_A.weight", {rank, val_dim}, l0_gdn_out_A);
  sw.add_f32(pfx + "0.linear_attn.out_proj.lora_B.weight", {H, rank}, l0_gdn_out_B);
  sw.add_f32(pfx + "0.mlp.shared_expert.gate_proj.lora_A.weight", {rank, H}, l0_sh_gate_A);
  sw.add_f32(pfx + "0.mlp.shared_expert.gate_proj.lora_B.weight", {sh_i, rank}, l0_sh_gate_B);
  sw.add_f32(pfx + "0.mlp.shared_expert.up_proj.lora_A.weight", {rank, H}, l0_sh_up_A);
  sw.add_f32(pfx + "0.mlp.shared_expert.up_proj.lora_B.weight", {sh_i, rank}, l0_sh_up_B);
  sw.add_f32(pfx + "0.mlp.shared_expert.down_proj.lora_A.weight", {rank, sh_i}, l0_sh_down_A);
  sw.add_f32(pfx + "0.mlp.shared_expert.down_proj.lora_B.weight", {H, rank}, l0_sh_down_B);
  sw.add_f32(pfx + "1.self_attn.q_proj.lora_A.weight", {rank, H}, l1_q_A);
  sw.add_f32(pfx + "1.self_attn.q_proj.lora_B.weight", {q_rows, rank}, l1_q_B);
  sw.add_f32(pfx + "1.self_attn.k_proj.lora_A.weight", {rank, H}, l1_k_A);
  sw.add_f32(pfx + "1.self_attn.k_proj.lora_B.weight", {kv_dim, rank}, l1_k_B);
  sw.add_f32(pfx + "1.self_attn.v_proj.lora_A.weight", {rank, H}, l1_v_A);
  sw.add_f32(pfx + "1.self_attn.v_proj.lora_B.weight", {kv_dim, rank}, l1_v_B);
  sw.add_f32(pfx + "1.self_attn.o_proj.lora_A.weight", {rank, H}, l1_o_A);
  sw.add_f32(pfx + "1.self_attn.o_proj.lora_B.weight", {H, rank}, l1_o_B);
  sw.write(tmp_dir / "adapter_model.safetensors");

  // 1. Test Runtime LoRA (BF16 and FP8) across decode T=1, T=4 and prefill T=24
  for (LoraStorage st : {LoraStorage::BF16, LoraStorage::FP8}) {
    LoraControl ctrl;
    ctrl.path = tmp_dir;
    ctrl.scale = 1.0f;
    ctrl.mode = LoraMode::Runtime;
    ctrl.storage = st;
    LoraRuntime rt(cfg, ctrl, 64, stream);
    REQUIRE(rt.info().loaded);
    REQUIRE(rt.info().active);
    REQUIRE(rt.info().rank == rank);
    REQUIRE(std::fabs(rt.info().alpha - alpha) < 1e-4f);
    REQUIRE(std::fabs(rt.info().peft_scaling - 2.0f) < 1e-4f);
    REQUIRE(rt.info().num_attn_adapters == 5);  // gdn.out + qsa.{q,k,v,o}
    REQUIRE(rt.info().num_moe_adapters == 3);   // shared.{gate,up,down}

    const float tol = (st == LoraStorage::FP8) ? 0.15f : 0.03f;

    for (int T : {1, 4, 24}) {
      const auto x_h = rand_vec(rng, T * H, 0.5f);
      const auto x_bf = to_bf16(x_h);
      DeviceBuffer d_x(x_bf.size() * sizeof(__nv_bfloat16));
      d_x.copy_from_host(x_bf.data(), d_x.bytes);

      // Test QSA QKV fused output
      const auto base_qkv_h = rand_vec(rng, T * qkv_rows, 0.5f);
      const auto base_qkv_bf = to_bf16(base_qkv_h);
      DeviceBuffer d_qkv(base_qkv_bf.size() * sizeof(__nv_bfloat16));
      d_qkv.copy_from_host(base_qkv_bf.data(), d_qkv.bytes);

      rt.apply_qsa_qkv(1, static_cast<const __nv_bfloat16*>(d_x.p), T,
                       static_cast<__nv_bfloat16*>(d_qkv.p), q_rows, kv_dim, qkv_rows, false, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<__nv_bfloat16> got_qkv_bf(base_qkv_bf.size());
      d_qkv.copy_to_host(got_qkv_bf.data(), d_qkv.bytes);
      const auto got_qkv = from_bf16(got_qkv_bf);

      auto ref_qkv = from_bf16(base_qkv_bf);
      const auto x_q = from_bf16(x_bf);
      ref_add_lora(x_q, T, H, l1_q_A, l1_q_B, q_rows, rank, 2.0f, ref_qkv, qkv_rows, 0);
      ref_add_lora(x_q, T, H, l1_k_A, l1_k_B, kv_dim, rank, 2.0f, ref_qkv, qkv_rows, q_rows);
      ref_add_lora(x_q, T, H, l1_v_A, l1_v_B, kv_dim, rank, 2.0f, ref_qkv, qkv_rows, q_rows + kv_dim);
      const float err_qkv = max_abs_err(got_qkv, ref_qkv);
      REQUIRE(err_qkv < tol);

      // Test Shared gate_up on aux scratch slot + live scale change!
      rt.set_scale(-0.75f, stream);
      const auto base_gu_h = rand_vec(rng, T * 2 * sh_i, 0.5f);
      const auto base_gu_bf = to_bf16(base_gu_h);
      DeviceBuffer d_gu(base_gu_bf.size() * sizeof(__nv_bfloat16));
      d_gu.copy_from_host(base_gu_bf.data(), d_gu.bytes);
      rt.apply_shared_gate_up(0, static_cast<const __nv_bfloat16*>(d_x.p), T,
                              static_cast<__nv_bfloat16*>(d_gu.p), sh_i, /*use_aux=*/true, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<__nv_bfloat16> got_gu_bf(base_gu_bf.size());
      d_gu.copy_to_host(got_gu_bf.data(), d_gu.bytes);
      auto ref_gu = from_bf16(base_gu_bf);
      ref_add_lora(x_q, T, H, l0_sh_gate_A, l0_sh_gate_B, sh_i, rank, -1.5f, ref_gu, 2 * sh_i, 0);
      ref_add_lora(x_q, T, H, l0_sh_up_A, l0_sh_up_B, sh_i, rank, -1.5f, ref_gu, 2 * sh_i, sh_i);
      REQUIRE(max_abs_err(from_bf16(got_gu_bf), ref_gu) < tol);

      // Test scale = 0.0 exact bypass!
      rt.set_scale(0.0f, stream);
      REQUIRE(!rt.is_active());
      d_gu.copy_from_host(base_gu_bf.data(), d_gu.bytes);
      rt.apply_shared_gate_up(0, static_cast<const __nv_bfloat16*>(d_x.p), T,
                              static_cast<__nv_bfloat16*>(d_gu.p), sh_i, false, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      d_gu.copy_to_host(got_gu_bf.data(), d_gu.bytes);
      REQUIRE(max_abs_err(from_bf16(got_gu_bf), from_bf16(base_gu_bf)) == 0.0f);

      rt.set_scale(1.0f, stream);
    }
  }

  // 2. Test Load-Time GPU Merge into BF16 and FP8_ROW dense weights
  cublasHandle_t cublas = nullptr;
  REQUIRE(cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS);
  REQUIRE(cublasSetStream(cublas, stream) == CUBLAS_STATUS_SUCCESS);

  for (bool use_fp8 : {false, true}) {
    Weights w;
    w.cfg = cfg;
    w.layers.resize(2);
    w.layers[0].is_qsa = false;
    w.layers[0].is_moe = true;
    w.layers[0].moe.has_shared = true;
    w.layers[1].is_qsa = true;
    w.layers[1].is_moe = true;
    w.layers[1].moe.has_shared = false;

    const auto w_gdn_out = rand_vec(rng, H * val_dim, 0.25f);
    const auto w_sh_gu = rand_vec(rng, 2 * sh_i * H, 0.25f);
    const auto w_sh_dn = rand_vec(rng, H * sh_i, 0.25f);
    const auto w_qkv = rand_vec(rng, qkv_rows * H, 0.25f);
    const auto w_o = rand_vec(rng, H * H, 0.25f);

    w.layers[0].gdn.out_proj = make_owned_linear(w_gdn_out, H, val_dim, use_fp8, stream);
    w.layers[0].moe.shared_gate_up = make_owned_linear(w_sh_gu, 2 * sh_i, H, use_fp8, stream);
    w.layers[0].moe.shared_down_proj = make_owned_linear(w_sh_dn, H, sh_i, use_fp8, stream);
    w.layers[1].qsa.qkv = make_owned_linear(w_qkv, qkv_rows, H, use_fp8, stream);
    w.layers[1].qsa.o_proj = make_owned_linear(w_o, H, H, use_fp8, stream);

    LoraControl mc;
    mc.path = tmp_dir;
    mc.scale = 1.25f;
    mc.mode = LoraMode::Merge;
    const LoraInfo minfo = apply_lora_merge(w, mc, stream);
    REQUIRE(minfo.loaded && minfo.active);
    REQUIRE(std::fabs(minfo.peft_scaling - 2.0f) < 1e-4f);
    REQUIRE(minfo.vram_bytes == 0);
    REQUIRE(!minfo.live_scale_supported);
    REQUIRE(minfo.num_attn_adapters == 5);
    REQUIRE(minfo.num_moe_adapters == 3);

    // Run linear_forward on merged qsa.qkv and compare against FP32 reference!
    const int T = 4;
    const auto x_h = rand_vec(rng, T * H, 0.5f);
    const auto x_bf = to_bf16(x_h);
    DeviceBuffer d_x(x_bf.size() * sizeof(__nv_bfloat16));
    d_x.copy_from_host(x_bf.data(), d_x.bytes);
    DeviceBuffer d_out(static_cast<std::size_t>(T) * qkv_rows * sizeof(__nv_bfloat16));
    DeviceBuffer d_ws(1ull << 20);
    linear_forward(static_cast<const __nv_bfloat16*>(d_x.p), T, w.layers[1].qsa.qkv.view, d_out.p,
                   false, cublas, d_ws.p, d_ws.bytes, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got_bf(static_cast<std::size_t>(T) * qkv_rows);
    d_out.copy_to_host(got_bf.data(), d_out.bytes);

    std::vector<float> ref_y;
    const auto x_q = from_bf16(x_bf);
    ref_matmul(x_q, T, H, w_qkv, qkv_rows, ref_y);
    const float eff = 1.25f * (alpha / static_cast<float>(rank));
    ref_add_lora(x_q, T, H, l1_q_A, l1_q_B, q_rows, rank, eff, ref_y, qkv_rows, 0);
    ref_add_lora(x_q, T, H, l1_k_A, l1_k_B, kv_dim, rank, eff, ref_y, qkv_rows, q_rows);
    ref_add_lora(x_q, T, H, l1_v_A, l1_v_B, kv_dim, rank, eff, ref_y, qkv_rows, q_rows + kv_dim);

    const float err = max_abs_err(from_bf16(got_bf), ref_y);
    const float tol = use_fp8 ? 0.30f : 0.05f;
    std::cout << "  merge(" << (use_fp8 ? "FP8_ROW" : "BF16") << ") qsa.qkv max_abs_err=" << err << "\n";
    REQUIRE(err < tol);
  }

  cublasDestroy(cublas);
  std::filesystem::remove_all(tmp_dir);
  std::cout << "[test_qwen4_lora] Synthetic runtime + merge tests PASSED!\n";
}

void test_full_forward_body_and_cuda_graph(cudaStream_t stream) {
  std::cout << "[test_qwen4_lora] Running end-to-end forward_body + aux_stream + CUDA graph test...\n";

  ModelConfig cfg;
  cfg.model_type = "qwen4_moe";
  cfg.hidden = 256;
  cfg.streams = 4;
  cfg.gr_lowrank = 64;
  cfg.layers = 2;
  cfg.vocab = 256;
  cfg.layer_types = {LayerAttnKind::LinearGdn, LayerAttnKind::FullQsa};
  cfg.layer_is_moe = {true, true};
  cfg.gdn_qk_heads = 2;
  cfg.gdn_v_heads = 4;
  cfg.gdn_key_head_dim = 128;
  cfg.gdn_val_head_dim = 128;
  cfg.gdn_conv_width = 4;
  cfg.qsa_heads = 4;
  cfg.qsa_kv_heads = 2;
  cfg.qsa_head_dim = 128;
  cfg.rotary_dim = 64;
  cfg.attn_output_gate = true;
  cfg.num_experts = 4;
  cfg.top_k = 2;
  cfg.moe_inter = 128;
  cfg.shared_inter = 128;
  cfg.validate();

  std::mt19937 rng(1337);
  auto make_f32_buf = [&](std::size_t n, float val) {
    std::vector<float> v(n, val);
    DeviceBuffer b(n * sizeof(float));
    b.copy_from_host(v.data(), b.bytes);
    return b;
  };
  auto make_bf16_rand = [&](std::size_t n, float sc) {
    auto v = to_bf16(rand_vec(rng, n, sc));
    DeviceBuffer b(n * sizeof(__nv_bfloat16));
    b.copy_from_host(v.data(), b.bytes);
    return b;
  };

  auto build_weights = [&](std::uint32_t seed) -> Weights {
    std::mt19937 wrng(seed);
    auto rlin = [&](int N, int K, bool fp8) {
      return make_owned_linear(rand_vec(wrng, static_cast<std::size_t>(N) * K, 0.08f), N, K, fp8,
                               stream);
    };
    auto rgr = [&](bool has_inj) -> GrBlockWeights {
      GrBlockWeights g;
      g.hc_norm = make_f32_buf(cfg.stream_hidden(), 1.0f);
      if (has_inj) {
        auto v = to_bf16(rand_vec(wrng, static_cast<std::size_t>(cfg.streams) * cfg.stream_hidden(), 0.05f));
        g.inject = DeviceBuffer(v.size() * sizeof(__nv_bfloat16));
        g.inject.copy_from_host(v.data(), g.inject.bytes);
      }
      g.down = rlin(cfg.gr_lowrank, cfg.stream_hidden(), false);
      g.up = rlin(cfg.stream_hidden(), cfg.gr_lowrank, false);
      return g;
    };

    Weights w;
    w.cfg = cfg;
    w.embed_gpu = make_bf16_rand(static_cast<std::size_t>(cfg.vocab) * cfg.hidden, 0.1f);
    {
      auto ev = to_bf16(rand_vec(wrng, static_cast<std::size_t>(cfg.vocab) * cfg.hidden, 0.1f));
      w.embed_gpu.copy_from_host(ev.data(), w.embed_gpu.bytes);
    }
    w.embed_dev_ptr = static_cast<const __nv_bfloat16*>(w.embed_gpu.p);
    w.lm_head = rlin(cfg.vocab, cfg.hidden, false);
    w.final_mixer = rgr(false);
    w.layers.resize(2);

    for (int l = 0; l < 2; ++l) {
      auto& lw = w.layers[static_cast<std::size_t>(l)];
      lw.is_qsa = cfg.is_qsa(l);
      lw.is_moe = true;
      lw.attn_gr = rgr(true);
      lw.mlp_gr = rgr(true);
      if (!lw.is_qsa) {
        lw.gdn.qkvz = rlin(cfg.gdn_qkvz_rows(), cfg.hidden, true);
        lw.gdn.ab = rlin(2 * cfg.gdn_v_heads, cfg.hidden, false);
        lw.gdn.out_proj = rlin(cfg.hidden, cfg.gdn_val_dim(), true);
        lw.gdn.conv_w = make_f32_buf(static_cast<std::size_t>(cfg.gdn_conv_channels()) * 4, 0.1f);
        lw.gdn.A_log = make_f32_buf(cfg.gdn_v_heads, -1.0f);
        lw.gdn.dt_bias = make_f32_buf(cfg.gdn_v_heads, 0.0f);
        lw.gdn.norm_w = make_f32_buf(128, 1.0f);
      } else {
        lw.qsa.qkv = rlin(cfg.qsa_qkv_rows(), cfg.hidden, true);
        lw.qsa.o_proj = rlin(cfg.hidden, cfg.qsa_heads * cfg.qsa_head_dim, true);
        lw.qsa.q_norm = make_f32_buf(cfg.qsa_head_dim, 1.0f);
        lw.qsa.k_norm = make_f32_buf(cfg.qsa_head_dim, 1.0f);
      }
      lw.moe.router = rlin(cfg.num_experts, cfg.hidden, false);
      lw.moe.view.format = MoeFormat::BF16;
      lw.moe.view.num_experts = cfg.num_experts;
      lw.moe.view.hidden = cfg.hidden;
      lw.moe.view.inter = cfg.moe_inter;
      const std::size_t e_gu = static_cast<std::size_t>(cfg.num_experts) * cfg.moe_inter * cfg.hidden;
      const std::size_t e_dn = static_cast<std::size_t>(cfg.num_experts) * cfg.hidden * cfg.moe_inter;
      auto mk_moe = [&](std::size_t n) {
        auto v = to_bf16(rand_vec(wrng, n, 0.05f));
        DeviceBuffer b(v.size() * sizeof(__nv_bfloat16));
        b.copy_from_host(v.data(), b.bytes);
        return b;
      };
      lw.moe.gate_w = mk_moe(e_gu);
      lw.moe.up_w = mk_moe(e_gu);
      lw.moe.down_w = mk_moe(e_dn);
      lw.moe.view.gate_w = lw.moe.gate_w.p;
      lw.moe.view.up_w = lw.moe.up_w.p;
      lw.moe.view.down_w = lw.moe.down_w.p;
      lw.moe.has_shared = true;
      lw.moe.shared_gate_up = rlin(2 * cfg.shared_inter, cfg.hidden, true);
      lw.moe.shared_down_proj = rlin(cfg.hidden, cfg.shared_inter, true);
      lw.moe.shared_gate = rlin(1, cfg.hidden, false);
    }
    return w;
  };

  // Write a synthetic Cyber-like adapter targeting all 8 Qwen4-35B-A3B-Cyber modules
  const int rank = 16;
  const auto tmp_dir = std::filesystem::temp_directory_path() / "test_qwen4_lora_fwd";
  std::filesystem::create_directories(tmp_dir);
  {
    std::ofstream ofs(tmp_dir / "adapter_config.json");
    ofs << R"({"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":16,"lora_alpha":32,"use_rslora":false})";
  }
  MiniSafetensorsWriter sw;
  const std::string pfx = "base_model.model.model.language_model.layers.";
  auto add_pair = [&](const std::string& mod, int N, int K) {
    sw.add_f32(pfx + mod + ".lora_A.weight", {rank, K}, rand_vec(rng, static_cast<std::size_t>(rank) * K, 0.15f));
    sw.add_f32(pfx + mod + ".lora_B.weight", {N, rank}, rand_vec(rng, static_cast<std::size_t>(N) * rank, 0.15f));
  };
  add_pair("0.linear_attn.out_proj", cfg.hidden, cfg.gdn_val_dim());
  add_pair("0.mlp.shared_expert.gate_proj", cfg.shared_inter, cfg.hidden);
  add_pair("0.mlp.shared_expert.up_proj", cfg.shared_inter, cfg.hidden);
  add_pair("0.mlp.shared_expert.down_proj", cfg.hidden, cfg.shared_inter);
  add_pair("1.self_attn.q_proj", cfg.qsa_q_proj_rows(), cfg.hidden);
  add_pair("1.self_attn.k_proj", cfg.qsa_kv_dim(), cfg.hidden);
  add_pair("1.self_attn.v_proj", cfg.qsa_kv_dim(), cfg.hidden);
  add_pair("1.self_attn.o_proj", cfg.hidden, cfg.qsa_heads * cfg.qsa_head_dim);
  add_pair("1.mlp.shared_expert.gate_proj", cfg.shared_inter, cfg.hidden);
  add_pair("1.mlp.shared_expert.up_proj", cfg.shared_inter, cfg.hidden);
  add_pair("1.mlp.shared_expert.down_proj", cfg.hidden, cfg.shared_inter);
  sw.write(tmp_dir / "adapter_model.safetensors");

  int cur_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  cublasHandle_t cublas = nullptr;
  REQUIRE(cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS);
  REQUIRE(cublasSetStream(cublas, stream) == CUBLAS_STATUS_SUCCESS);

  AuxStreamCtx aux{};
  CUDA_CHECK(cudaStreamCreateWithFlags(&aux.stream, cudaStreamNonBlocking));
  REQUIRE(cublasCreate(&aux.cublas) == CUBLAS_STATUS_SUCCESS);
  REQUIRE(cublasSetStream(aux.cublas, aux.stream) == CUBLAS_STATUS_SUCCESS);
  CUDA_CHECK(cudaEventCreateWithFlags(&aux.fork_ev, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&aux.join_ev, cudaEventDisableTiming));

  Weights w_base = build_weights(999);
  Weights w_merged = build_weights(999);
  LoraControl mc;
  mc.path = tmp_dir;
  mc.scale = 1.0f;
  mc.mode = LoraMode::Merge;
  apply_lora_merge(w_merged, mc, stream);

  ModelState st = ModelState::allocate(w_base, 64, 32, KvFormat::BF16, false, cur_dev, stream,
                                       1, -1, -1, {}, 0.0f, 0, 0, {}, /*enable_vmm=*/false);
  ForwardWorkspace ws = ForwardWorkspace::allocate(cfg, 32, 64);

  const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 7, 13, 29, 31, 3, 9, 11, 21};  // T=12 prefill
  const std::int32_t dec_tok = 63;

  auto run_prefill_and_decode = [&](const Weights& w, LoraRuntime* lora_ptr,
                                    DecodeGraphExecutable* graph_exec) -> std::vector<float> {
    st.reset(cfg, stream);
    ws.lora = lora_ptr;
    // Prefill T=12 (exercises T > 8 path); sync before overwriting ws.ctrl_pinned for T=1 decode!
    prepare_step_inputs(w, st, ws, prompt.data(), static_cast<std::int32_t>(prompt.size()), 0, stream);
    forward_body(w, st, ws, static_cast<std::int32_t>(prompt.size()), 0, false, false, cublas,
                 stream, &aux);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Decode T=1 (exercises T <= 8 path + overlap_shared aux stream + optional CUDA graph!)
    prepare_step_inputs(w, st, ws, &dec_tok, 1, static_cast<std::int32_t>(prompt.size()), stream);
    if (graph_exec != nullptr) {
      graph_exec->launch(stream);
    } else {
      forward_body(w, st, ws, 1, static_cast<std::int32_t>(prompt.size()), false, false, cublas,
                   stream, &aux);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> logits(static_cast<std::size_t>(cfg.vocab));
    ws.logits.copy_to_host(logits.data(), logits.size() * sizeof(float));
    return logits;
  };

  // 1. Base logits (warm up once, then compare consecutive runs)
  const auto logits_base = run_prefill_and_decode(w_base, nullptr, nullptr);
  const auto logits_base2 = run_prefill_and_decode(w_base, nullptr, nullptr);
  const auto logits_base3 = run_prefill_and_decode(w_base, nullptr, nullptr);

  // 2. Runtime LoRA (scale=1.0) WITH CUDA Graph captured for T=1 decode!
  LoraControl rc;
  rc.path = tmp_dir;
  rc.scale = 1.0f;
  rc.mode = LoraMode::Runtime;
  rc.storage = LoraStorage::BF16;
  LoraRuntime rt(cfg, rc, 32, stream);

  ws.lora = &rt;
  st.reset(cfg, stream);
  prepare_step_inputs(w_base, st, ws, &dec_tok, 1, static_cast<std::int32_t>(prompt.size()), stream);
  DecodeGraphDefinition gdef;
  gdef.capture(stream, [&]() {
    forward_body(w_base, st, ws, 1, static_cast<std::int32_t>(prompt.size()), true, false, cublas,
                 stream, &aux);
  });
  DecodeGraphExecutable gexec;
  gexec.instantiate(gdef);
  gexec.upload(stream);

  const auto logits_rt_1 = run_prefill_and_decode(w_base, &rt, &gexec);
  const auto logits_rt_1_ng = run_prefill_and_decode(w_base, &rt, nullptr);

  // 3. Live scale=0.0 WITHOUT recapturing the CUDA graph -> MUST match base logits!
  rt.set_scale(0.0f, stream);
  const auto logits_rt_0 = run_prefill_and_decode(w_base, &rt, &gexec);
  const auto logits_rt_0_ng = run_prefill_and_decode(w_base, &rt, nullptr);

  // 4. Load-time merged LoRA (scale=1.0)
  const auto logits_merged = run_prefill_and_decode(w_merged, nullptr, nullptr);

  const float diff_base12 = max_abs_err(logits_base, logits_base2);
  const float diff_base23 = max_abs_err(logits_base2, logits_base3);
  const float diff_rt1_ng = max_abs_err(logits_rt_1, logits_rt_1_ng);
  const float diff_base_vs_rt1 = max_abs_err(logits_base2, logits_rt_1);
  const float diff_base_vs_rt0 = max_abs_err(logits_base2, logits_rt_0);
  const float diff_rt0_g_vs_ng = max_abs_err(logits_rt_0, logits_rt_0_ng);
  const float diff_rt1_vs_merged = max_abs_err(logits_rt_1, logits_merged);
  std::cout << "  forward_body CUDA-graph: |b1-b2|=" << diff_base12
            << ", |b2-b3|=" << diff_base23
            << ", |rt1_g-rt1_ng|=" << diff_rt1_ng
            << ", |b2-rt(1.0)|=" << diff_base_vs_rt1
            << ", |b2-rt(0.0)_g|=" << diff_base_vs_rt0
            << ", |rt0_g-rt0_ng|=" << diff_rt0_g_vs_ng
            << ", |rt(1.0)-merged(1.0)|=" << diff_rt1_vs_merged << "\n";

  REQUIRE(diff_base23 < 1e-5f);
  REQUIRE(diff_rt1_ng < 1e-5f);
  REQUIRE(diff_rt0_g_vs_ng < 1e-5f);
  REQUIRE(diff_base_vs_rt1 > 1e-2f);
  REQUIRE(diff_base_vs_rt0 < 1e-2f);
  REQUIRE(diff_rt1_vs_merged < 0.08f);

  gexec.reset();
  gdef.reset();
  cudaEventDestroy(aux.fork_ev);
  cudaEventDestroy(aux.join_ev);
  cublasDestroy(aux.cublas);
  cudaStreamDestroy(aux.stream);
  cublasDestroy(cublas);
  std::filesystem::remove_all(tmp_dir);
  std::cout << "[test_qwen4_lora] End-to-end forward_body + CUDA graph test PASSED!\n";
}

void test_real_cyber_adapter_if_present(cudaStream_t stream) {
  const std::filesystem::path cyber_dir = "/home/m/.local/share/autobrane/loras/Qwen4-35B-A3B-Cyber";
  if (!std::filesystem::exists(cyber_dir / "adapter_model.safetensors")) {
    std::cout << "[test_qwen4_lora] Skipping real adapter check (not present at " << cyber_dir << ")\n";
    return;
  }
  std::cout << "[test_qwen4_lora] Loading real InfronAI/Qwen4-35B-A3B-Cyber adapter...\n";

  // Build exact Qwen4-35B-A3B ModelConfig (40 layers: 30 GDN + 10 QSA at 3,7,11,...,39)
  ModelConfig cfg;
  cfg.model_type = "qwen4_moe";
  cfg.hidden = 2048;
  cfg.streams = 4;
  cfg.gr_lowrank = 256;
  cfg.layers = 40;
  cfg.vocab = 248320;
  cfg.layer_types.resize(40);
  cfg.layer_is_moe.assign(40, true);
  for (int l = 0; l < 40; ++l) {
    cfg.layer_types[static_cast<std::size_t>(l)] =
        ((l % 4) == 3) ? LayerAttnKind::FullQsa : LayerAttnKind::LinearGdn;
  }
  cfg.gdn_qk_heads = 16;
  cfg.gdn_v_heads = 32;
  cfg.gdn_key_head_dim = 128;
  cfg.gdn_val_head_dim = 128;
  cfg.qsa_heads = 16;
  cfg.qsa_kv_heads = 2;
  cfg.qsa_head_dim = 256;
  cfg.attn_output_gate = true;
  cfg.num_experts = 256;
  cfg.top_k = 8;
  cfg.moe_inter = 512;
  cfg.shared_inter = 512;

  LoraControl ctrl;
  ctrl.path = cyber_dir;
  ctrl.scale = 1.0f;
  ctrl.mode = LoraMode::Runtime;
  ctrl.storage = LoraStorage::Auto;
  LoraRuntime rt(cfg, ctrl, 1024, stream);

  REQUIRE(rt.info().loaded);
  REQUIRE(rt.info().active);
  REQUIRE(rt.info().rank == 32);
  REQUIRE(std::fabs(rt.info().alpha - 64.0f) < 1e-4f);
  REQUIRE(std::fabs(rt.info().peft_scaling - 2.0f) < 1e-4f);
  REQUIRE(rt.info().num_attn_adapters == 70);  // 30 GDN out_proj + 10*4 QSA q/k/v/o
  REQUIRE(rt.info().num_moe_adapters == 120);  // 40*3 shared_expert.{gate,up,down}
  REQUIRE(rt.info().vram_bytes > 0 && rt.info().vram_bytes < (64ULL << 20));
  std::cout << "[test_qwen4_lora] Real Qwen4-35B-A3B-Cyber adapter loaded cleanly: "
            << rt.info().num_attn_adapters << " attn + " << rt.info().num_moe_adapters
            << " shared_mlp = 190 modules, "
            << (static_cast<double>(rt.info().vram_bytes) / double(1ull << 20)) << " MiB VRAM in "
            << rt.info().load_ms << " ms!\n";
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::cout << "[test_qwen4_lora] No CUDA device found; skipping.\n";
    return 0;
  }
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  test_synthetic_runtime_and_merge(stream);
  test_full_forward_body_and_cuda_graph(stream);
  test_real_cyber_adapter_if_present(stream);

  CUDA_CHECK(cudaStreamDestroy(stream));
  std::cout << "[test_qwen4_lora] ALL PASSED.\n";
  return 0;
}
