#include "autobrane/hardware.h"
#include "core/cuda_check.h"
#include "core/safetensors.h"
#include "kernels/attn/nope_gqa.h"
#include "kernels/quant/nvfp4_ops.h"
#include "kernels/ssm/mamba2.h"
#include "models/nemotron_cascade/cascade_backend.h"
#include "setup/nvfp4_packer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#define AB_TEST_CHECK(cond)                                                               \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

using namespace autobrane;

namespace {

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& v) {
  std::vector<__nv_bfloat16> o(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) o[i] = __float2bfloat16(v[i]);
  return o;
}

double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }
double softplus_f64(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

// 1. FP64 CPU Oracle for Nemotron-H Mamba-2 (Conv1D + SiLU + SSD + MambaRMSNormGated)
void test_mamba2_fp64_oracle(int dev) {
  AB_CUDA_CHECK(cudaSetDevice(dev));
  kernels::Mamba2Params p;
  p.num_heads = 8;
  p.head_dim = 16;
  p.state_size = 32;
  p.n_groups = 2;
  p.conv_kernel = 4;
  p.time_step_floor = 1e-4f;
  p.norm_eps = 1e-5f;

  const int T = 5;
  const int inter = p.num_heads * p.head_dim;
  const int conv_dim = inter + 2 * p.n_groups * p.state_size;
  const int proj_dim = inter + conv_dim + p.num_heads;

  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 0.3f);
  auto rand_vec = [&](std::size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
  };

  auto h_in = rand_vec(T * proj_dim);
  auto h_cw = rand_vec(conv_dim * p.conv_kernel);
  auto h_cb = rand_vec(conv_dim);
  auto h_A = rand_vec(p.num_heads);
  auto h_D = rand_vec(p.num_heads);
  auto h_dtb = rand_vec(p.num_heads);
  auto h_nw = rand_vec(inter);
  for (float& x : h_nw) x = 1.0f + 0.1f * x;

  // Quantize inputs to BF16 first so CPU oracle sees identical rounded inputs
  auto b_in = to_bf16(h_in);
  auto b_cw = to_bf16(h_cw);
  auto b_cb = to_bf16(h_cb);
  auto b_nw = to_bf16(h_nw);
  for (std::size_t i = 0; i < h_in.size(); ++i) h_in[i] = __bfloat162float(b_in[i]);
  for (std::size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = __bfloat162float(b_cw[i]);
  for (std::size_t i = 0; i < h_cb.size(); ++i) h_cb[i] = __bfloat162float(b_cb[i]);
  for (std::size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = __bfloat162float(b_nw[i]);

  // FP64 CPU reference
  std::vector<double> conv_st(conv_dim * p.conv_kernel, 0.0);
  std::vector<double> xbc_cpu(T * conv_dim, 0.0);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < conv_dim; ++c) {
      for (int k = 0; k < p.conv_kernel - 1; ++k) conv_st[c * p.conv_kernel + k] = conv_st[c * p.conv_kernel + k + 1];
      conv_st[c * p.conv_kernel + p.conv_kernel - 1] = h_in[t * proj_dim + inter + c];
      double acc = h_cb[c];
      for (int k = 0; k < p.conv_kernel; ++k) acc += conv_st[c * p.conv_kernel + k] * h_cw[c * p.conv_kernel + k];
      xbc_cpu[t * conv_dim + c] = silu_f64(acc);
    }
  }
  std::vector<double> ssm_st(p.num_heads * p.head_dim * p.state_size, 0.0);
  std::vector<double> y_cpu(T * inter, 0.0);
  for (int t = 0; t < T; ++t) {
    std::vector<double> y_pre(inter, 0.0);
    for (int h = 0; h < p.num_heads; ++h) {
      const int g = h / (p.num_heads / p.n_groups);
      const double dt = std::max(softplus_f64(h_in[t * proj_dim + inter + conv_dim + h] + h_dtb[h]),
                                 static_cast<double>(p.time_step_floor));
      const double dA = std::exp(dt * (-std::exp(static_cast<double>(h_A[h]))));
      for (int d = 0; d < p.head_dim; ++d) {
        const double xv = xbc_cpu[t * conv_dim + h * p.head_dim + d];
        double acc = 0.0;
        for (int n = 0; n < p.state_size; ++n) {
          const int idx = (h * p.head_dim + d) * p.state_size + n;
          const double Bv = xbc_cpu[t * conv_dim + inter + g * p.state_size + n];
          const double Cv = xbc_cpu[t * conv_dim + inter + p.n_groups * p.state_size + g * p.state_size + n];
          ssm_st[idx] = dA * ssm_st[idx] + dt * Bv * xv;
          acc += ssm_st[idx] * Cv;
        }
        y_pre[h * p.head_dim + d] = acc + h_D[h] * xv;
      }
    }
    const int gs = inter / p.n_groups;
    for (int g = 0; g < p.n_groups; ++g) {
      double s2 = 0.0;
      std::vector<double> gv(gs);
      for (int i = 0; i < gs; ++i) {
        gv[i] = y_pre[g * gs + i] * silu_f64(h_in[t * proj_dim + g * gs + i]);
        s2 += gv[i] * gv[i];
      }
      const double inv = 1.0 / std::sqrt(s2 / gs + p.norm_eps);
      for (int i = 0; i < gs; ++i) y_cpu[t * inter + g * gs + i] = gv[i] * inv * h_nw[g * gs + i];
    }
  }

  // GPU execution
  __nv_bfloat16 *d_in = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_nw = nullptr, *d_xbc = nullptr, *d_y = nullptr;
  float *d_A = nullptr, *d_D = nullptr, *d_dtb = nullptr, *d_cst = nullptr, *d_sst = nullptr;
  AB_CUDA_CHECK(cudaMalloc(&d_in, b_in.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_cw, b_cw.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_cb, b_cb.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_nw, b_nw.size() * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_xbc, T * conv_dim * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_y, T * inter * 2));
  AB_CUDA_CHECK(cudaMalloc(&d_A, p.num_heads * 4));
  AB_CUDA_CHECK(cudaMalloc(&d_D, p.num_heads * 4));
  AB_CUDA_CHECK(cudaMalloc(&d_dtb, p.num_heads * 4));
  AB_CUDA_CHECK(cudaMalloc(&d_cst, conv_dim * p.conv_kernel * 4));
  AB_CUDA_CHECK(cudaMalloc(&d_sst, p.num_heads * p.head_dim * p.state_size * 4));
  AB_CUDA_CHECK(cudaMemcpy(d_in, b_in.data(), b_in.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_cw, b_cw.data(), b_cw.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_cb, b_cb.data(), b_cb.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_nw, b_nw.data(), b_nw.size() * 2, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), p.num_heads * 4, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_D, h_D.data(), p.num_heads * 4, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemcpy(d_dtb, h_dtb.data(), p.num_heads * 4, cudaMemcpyHostToDevice));
  AB_CUDA_CHECK(cudaMemset(d_cst, 0, conv_dim * p.conv_kernel * 4));
  AB_CUDA_CHECK(cudaMemset(d_sst, 0, p.num_heads * p.head_dim * p.state_size * 4));

  kernels::mamba2_conv1d_silu_bf16(d_in, d_cw, d_cb, d_cst, d_xbc, T, inter, conv_dim, p.num_heads,
                                   p.conv_kernel, nullptr);
  kernels::mamba2_ssd_and_gated_norm_bf16(d_in, d_xbc, d_A, d_D, d_dtb, d_nw, d_sst, d_y, T, p,
                                          nullptr);
  std::vector<__nv_bfloat16> y_gpu(T * inter);
  AB_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 2, cudaMemcpyDeviceToHost));

  double max_err = 0.0;
  for (int i = 0; i < T * inter; ++i) {
    max_err = std::max(max_err, std::fabs(static_cast<double>(__bfloat162float(y_gpu[i])) - y_cpu[i]));
  }
  cudaFree(d_sst); cudaFree(d_cst); cudaFree(d_dtb); cudaFree(d_D); cudaFree(d_A);
  cudaFree(d_y); cudaFree(d_xbc); cudaFree(d_nw); cudaFree(d_cb); cudaFree(d_cw); cudaFree(d_in);

  std::cout << "[PASS] mamba2_fp64_oracle (max_abs_err=" << max_err << ")\n";
  AB_TEST_CHECK(max_err < 0.03);
}

// 2. End-to-End Synthetic Mini-Nemotron-Cascade-3 Test (M-E-*-E pattern + NVFP4 pack + Logit/Jacobian Lens!)
void test_mini_cascade_end_to_end(const HardwareInventory& hw) {
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_mini_cascade";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  const int H = 64, V = 64, E = 8, top_k = 2, moe_inter = 32, sh_inter = 64;
  const int m_heads = 4, m_hdim = 16, ssm_n = 16, n_grp = 2, conv_k = 4;
  const int a_heads = 4, a_kv = 2, a_hdim = 16;
  const int inter_m = m_heads * m_hdim;
  const int conv_dim = inter_m + 2 * n_grp * ssm_n;
  const int proj_m = inter_m + conv_dim + m_heads;
  const std::string pattern = "ME*E";

  nlohmann::json cfg_j = {
      {"architectures", {"NemotronHForCausalLM"}},
      {"model_type", "nemotron_h"},
      {"hidden_size", H},
      {"num_hidden_layers", 4},
      {"vocab_size", V},
      {"hybrid_override_pattern", pattern},
      {"mamba_num_heads", m_heads},
      {"mamba_head_dim", m_hdim},
      {"ssm_state_size", ssm_n},
      {"n_groups", n_grp},
      {"conv_kernel", conv_k},
      {"num_attention_heads", a_heads},
      {"num_key_value_heads", a_kv},
      {"head_dim", a_hdim},
      {"n_routed_experts", E},
      {"num_experts_per_tok", top_k},
      {"moe_intermediate_size", moe_inter},
      {"moe_shared_expert_intermediate_size", sh_inter},
      {"intermediate_size", moe_inter},
      {"norm_topk_prob", true},
      {"routed_scaling_factor", 2.5},
      {"layer_norm_epsilon", 1e-5},
      {"max_position_embeddings", 256},
      {"bos_token_id", 1},
      {"eos_token_id", -1},
  };
  {
    std::ofstream f(tmp / "config.json");
    f << cfg_j.dump(2);
  }

  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.0f, 0.12f);
  SafetensorsWriter sw;
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, float base = 0.0f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    std::vector<uint16_t> data(n);
    for (int64_t i = 0; i < n; ++i) {
      __nv_bfloat16 b = __float2bfloat16(base + nd(rng));
      std::memcpy(&data[i], &b, 2);
    }
    sw.add_tensor(name, "BF16", std::move(shape),
                  std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2));
  };
  auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, float base = 0.0f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    std::vector<float> data(n);
    for (int64_t i = 0; i < n; ++i) data[i] = base + nd(rng);
    sw.add_tensor(name, "F32", std::move(shape),
                  std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(data.data()), data.size() * 4));
  };

  add_bf16("backbone.embeddings.weight", {V, H});
  add_bf16("backbone.norm_f.weight", {H}, 1.0f);
  add_bf16("lm_head.weight", {V, H});

  for (int l = 0; l < 4; ++l) {
    const std::string p = "backbone.layers." + std::to_string(l) + ".";
    add_bf16(p + "norm.weight", {H}, 1.0f);
    if (pattern[l] == 'M') {
      add_bf16(p + "mixer.in_proj.weight", {proj_m, H});
      add_bf16(p + "mixer.conv1d.weight", {conv_dim, conv_k});
      add_bf16(p + "mixer.conv1d.bias", {conv_dim});
      add_f32(p + "mixer.A_log", {m_heads});
      add_f32(p + "mixer.D", {m_heads}, 1.0f);
      add_f32(p + "mixer.dt_bias", {m_heads});
      add_bf16(p + "mixer.norm.weight", {inter_m}, 1.0f);
      add_bf16(p + "mixer.out_proj.weight", {H, inter_m});
    } else if (pattern[l] == '*') {
      add_bf16(p + "mixer.q_proj.weight", {a_heads * a_hdim, H});
      add_bf16(p + "mixer.k_proj.weight", {a_kv * a_hdim, H});
      add_bf16(p + "mixer.v_proj.weight", {a_kv * a_hdim, H});
      add_bf16(p + "mixer.o_proj.weight", {H, a_heads * a_hdim});
    } else {
      add_f32(p + "mixer.gate.weight", {E, H});
      add_f32(p + "mixer.gate.e_score_correction_bias", {E});
      add_bf16(p + "mixer.shared_experts.up_proj.weight", {sh_inter, H});
      add_bf16(p + "mixer.shared_experts.down_proj.weight", {H, sh_inter});
      for (int e = 0; e < E; ++e) {
        const std::string ep = p + "mixer.experts." + std::to_string(e) + ".";
        add_bf16(ep + "up_proj.weight", {moe_inter, H});
        add_bf16(ep + "down_proj.weight", {H, moe_inter});
      }
    }
  }
  sw.write_atomic(tmp / "model.safetensors");

  // Run native GPU NVFP4 expert packer (first-time setup path!)
  std::atomic<bool> cancel{false};
  const auto pstats = pack_bf16_tensors_to_nvfp4(
      tmp, tmp / "experts_nvfp4.safetensors", hw.primary_device,
      [](const std::string& n) {
        return n.find(".experts.") != std::string::npos && n.find("shared_experts") == std::string::npos;
      },
      nullptr, cancel);
  AB_TEST_CHECK(pstats.tensors_packed == 2 * E * 2);

  ProfileConfig pcfg;
  pcfg.id = "cascade";
  pcfg.family = "nemotron_cascade";
  pcfg.model_dir = tmp;
  pcfg.expert_pack_path = tmp / "experts_nvfp4.safetensors";
  pcfg.max_ctx = 128;
  pcfg.kv_format = "fp8";
  pcfg.experts_quant = "nvfp4";

  auto backend = create_cascade_backend(pcfg);
  backend->load(pcfg, hw);
  AB_TEST_CHECK(backend->is_loaded());

  // Generate 5 tokens
  Prompt pr;
  pr.token_ids = {1, 5, 10, 15};
  GenerateParams gp;
  gp.max_new_tokens = 5;
  gp.sampling.temperature = 0.0f;
  const auto gs = backend->generate(pr, gp, nullptr, cancel);
  AB_TEST_CHECK(gs.generated_tokens == 5);

  // Universal Logit Lens across all 4 layers (M-E-*-E)
  LogitLensReq lr;
  lr.prompt = pr;
  lr.top_k = 4;
  const auto ll = backend->run_logit_lens(lr);
  AB_TEST_CHECK(ll.layers.size() == 4 && ll.cells.size() == 16);

  // Universal Jacobian Lens (LayerSpectrum + TokenCausal + ConceptLogit across Mamba->MoE->Attn->MoE)
  JacobianLensReq jr;
  jr.prompt = pr;
  jr.mode = JacobianMode::LayerSpectrum;
  jr.src_layer = 0;
  jr.dst_layer = 3;
  jr.rank = 4;
  const auto jspec = backend->run_jacobian_lens(jr);
  AB_TEST_CHECK(jspec.modes.size() == 4 && jspec.max_contraction > 0.01f && std::isfinite(jspec.rank_me) &&
                jspec.rank_me >= 1.0f);

  jr.mode = JacobianMode::TokenCausal;
  const auto jcaus = backend->run_jacobian_lens(jr);
  AB_TEST_CHECK(jcaus.causal_dim == 4 && jcaus.causal_matrix[0] > 0.01f);

  jr.mode = JacobianMode::ConceptLogit;
  SteeringSpec probe;
  probe.slug = "test_probe";
  probe.label = "Test Probe";
  probe.direction.assign(H, 1.0f / std::sqrt(static_cast<float>(H)));
  jr.probe_directions = {probe};
  const auto jcon = backend->run_jacobian_lens(jr);
  AB_TEST_CHECK(jcon.modes.size() == 1 && jcon.modes[0].sigma > 0.0f && !jcon.modes[0].output_vocab.empty());

  // Unload & verify clean teardown
  backend->unload();
  AB_TEST_CHECK(!backend->is_loaded());
  std::filesystem::remove_all(tmp);
  std::cout << "[PASS] mini_cascade_end_to_end (NVFP4 pack + M-E-*-E gen + LogitLens + JacobianLens sigma0="
            << jspec.max_contraction << ", RankMe=" << jspec.rank_me
            << ", causal00=" << jcaus.causal_matrix[0] << ")\n";
}

}  // namespace

int main() {
  const auto hw = probe_hardware();
  AB_TEST_CHECK(hw.has_primary_gpu());
  test_mamba2_fp64_oracle(hw.primary_device);
  test_mini_cascade_end_to_end(hw);
  std::cout << "ALL NEMOTRON CASCADE 3 ORACLE TESTS PASSED\n";
  return 0;
}
