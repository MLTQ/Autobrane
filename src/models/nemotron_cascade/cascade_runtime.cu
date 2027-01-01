#include "models/nemotron_cascade/cascade_backend.h"

#include "autobrane/decision_api.h"
#include "cache/tiered_expert_cache.h"
#include "core/cuda_check.h"
#include "core/safetensors.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"
#include "kernels/attn/nope_gqa.h"
#include "kernels/attn/selective_attn.h"
#include "kernels/interp/interp_ops.h"
#include "kernels/quant/nvfp4_ops.h"
#include "kernels/ssm/mamba2.h"
#include "text/bpe_tokenizer.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace autobrane {

namespace {

template <typename T>
struct ScopedCudaBuf {
  T* ptr = nullptr;
  ScopedCudaBuf() = default;
  explicit ScopedCudaBuf(std::size_t count) { alloc(count); }
  ~ScopedCudaBuf() { reset(); }
  ScopedCudaBuf(const ScopedCudaBuf&) = delete;
  ScopedCudaBuf& operator=(const ScopedCudaBuf&) = delete;
  ScopedCudaBuf(ScopedCudaBuf&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  ScopedCudaBuf& operator=(ScopedCudaBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  void alloc(std::size_t count) {
    reset();
    if (count > 0) AB_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  void reset() noexcept {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }
  T* get() const noexcept { return ptr; }
  operator T*() const noexcept { return ptr; }
};

enum class CascadeBlockKind : uint8_t { Mamba = 0, Attention = 1, Moe = 2, Mlp = 3 };

struct CascadeModelConfig {
  int hidden_size = 2688;
  int num_layers = 52;
  int vocab_size = 131072;
  int max_position_embeddings = 1048576;
  float norm_eps = 1e-5f;

  // Mamba-2
  int mamba_num_heads = 64;
  int mamba_head_dim = 64;
  int ssm_state_size = 128;
  int n_groups = 8;
  int conv_kernel = 4;
  float time_step_floor = 1e-4f;

  // Global NoPE GQA Attention
  int num_attention_heads = 32;
  int num_key_value_heads = 2;
  int head_dim = 128;

  // ReLU² MoE
  int n_routed_experts = 128;
  int num_experts_per_tok = 6;
  int moe_intermediate_size = 1856;
  int moe_shared_intermediate_size = 3712;
  int dense_intermediate_size = 1856;
  bool norm_topk_prob = true;
  float routed_scaling_factor = 2.5f;
  int32_t bos_token_id = 1;
  int32_t eos_token_id = 11;

  std::string pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
  std::vector<CascadeBlockKind> block_types;

  static CascadeModelConfig from_json(const std::filesystem::path& cfg_path) {
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("Cannot open Cascade config.json: " + cfg_path.string());
    const auto j = nlohmann::json::parse(ifs);
    CascadeModelConfig c;
    c.hidden_size = j.value("hidden_size", c.hidden_size);
    c.num_layers = j.value("num_hidden_layers", c.num_layers);
    c.vocab_size = j.value("vocab_size", c.vocab_size);
    c.max_position_embeddings = j.value("max_position_embeddings", c.max_position_embeddings);
    c.norm_eps = j.value("layer_norm_epsilon", j.value("norm_eps", c.norm_eps));
    c.mamba_num_heads = j.value("mamba_num_heads", c.mamba_num_heads);
    c.mamba_head_dim = j.value("mamba_head_dim", c.mamba_head_dim);
    c.ssm_state_size = j.value("ssm_state_size", c.ssm_state_size);
    c.n_groups = j.value("n_groups", c.n_groups);
    c.conv_kernel = j.value("conv_kernel", c.conv_kernel);
    c.time_step_floor = j.value("time_step_floor", c.time_step_floor);
    c.num_attention_heads = j.value("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = j.value("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = j.value("head_dim", c.head_dim);
    c.n_routed_experts = j.value("n_routed_experts", c.n_routed_experts);
    c.num_experts_per_tok = j.value("num_experts_per_tok", c.num_experts_per_tok);
    c.moe_intermediate_size = j.value("moe_intermediate_size", c.moe_intermediate_size);
    c.moe_shared_intermediate_size =
        j.value("moe_shared_expert_intermediate_size", c.moe_shared_intermediate_size);
    c.dense_intermediate_size = j.value("intermediate_size", c.dense_intermediate_size);
    c.norm_topk_prob = j.value("norm_topk_prob", c.norm_topk_prob);
    c.routed_scaling_factor = j.value("routed_scaling_factor", c.routed_scaling_factor);
    if (j.contains("bos_token_id") && j["bos_token_id"].is_number_integer()) {
      c.bos_token_id = j["bos_token_id"].get<int32_t>();
    }
    if (j.contains("eos_token_id")) {
      if (j["eos_token_id"].is_number_integer()) c.eos_token_id = j["eos_token_id"].get<int32_t>();
      else if (j["eos_token_id"].is_array() && !j["eos_token_id"].empty())
        c.eos_token_id = j["eos_token_id"][0].get<int32_t>();
    }
    c.pattern = j.value("hybrid_override_pattern", c.pattern);
    c.block_types.clear();
    for (char ch : c.pattern) {
      if (ch == 'M') c.block_types.push_back(CascadeBlockKind::Mamba);
      else if (ch == '*') c.block_types.push_back(CascadeBlockKind::Attention);
      else if (ch == 'E') c.block_types.push_back(CascadeBlockKind::Moe);
      else c.block_types.push_back(CascadeBlockKind::Mlp);
    }
    c.num_layers = static_cast<int>(c.block_types.size());
    return c;
  }
};

struct Nvfp4MatrixDev {
  uint8_t* packed = nullptr;
  uint8_t* scales = nullptr;
  const uint8_t* host_packed = nullptr;
  const uint8_t* host_scales = nullptr;
  std::size_t packed_bytes = 0;
  std::size_t scales_bytes = 0;
  float scale_2 = 1.0f;
  bool on_gpu = false;
};

struct CascadeLayerWeights {
  CascadeBlockKind kind = CascadeBlockKind::Mamba;
  int mamba_slot = -1;
  int attn_slot = -1;
  int moe_slot = -1;

  __nv_bfloat16* norm_w = nullptr;

  // Mamba-2
  __nv_bfloat16* in_proj = nullptr;
  __nv_bfloat16* conv_w = nullptr;
  __nv_bfloat16* conv_b = nullptr;
  float* A_log = nullptr;
  float* D_skip = nullptr;
  float* dt_bias = nullptr;
  __nv_bfloat16* mamba_norm_w = nullptr;
  __nv_bfloat16* out_proj = nullptr;

  // NoPE GQA Attention
  __nv_bfloat16* q_proj = nullptr;
  __nv_bfloat16* k_proj = nullptr;
  __nv_bfloat16* v_proj = nullptr;
  __nv_bfloat16* o_proj = nullptr;

  // MoE / Dense MLP
  float* router_w = nullptr;
  float* router_bias = nullptr;
  __nv_bfloat16* shared_up = nullptr;
  __nv_bfloat16* shared_down = nullptr;
  // Resident NVFP4 experts (Mode A) or Resident BF16 experts (for tiny unit-test models)
  uint8_t* fp4_layer_slab = nullptr;  // Single contiguous GPU slab per MoE layer (0 fragmentation!)
  std::vector<Nvfp4MatrixDev> experts_up_fp4;
  std::vector<Nvfp4MatrixDev> experts_down_fp4;
  std::vector<__nv_bfloat16*> experts_up_bf16;
  std::vector<__nv_bfloat16*> experts_down_bf16;
};

__nv_bfloat16* upload_bf16(const SafetensorsTensor& t, std::size_t& vram_acc) {
  __nv_bfloat16* d = nullptr;
  const std::size_t n = static_cast<std::size_t>(t.numel());
  AB_CUDA_CHECK(cudaMalloc(&d, n * sizeof(__nv_bfloat16)));
  vram_acc += n * sizeof(__nv_bfloat16);
  if (t.dtype == "BF16") {
    AB_CUDA_CHECK(cudaMemcpy(d, t.ptr, n * 2, cudaMemcpyHostToDevice));
  } else if (t.dtype == "F32") {
    std::vector<__nv_bfloat16> tmp(n);
    const auto* src = reinterpret_cast<const float*>(t.ptr);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(src[i]);
    AB_CUDA_CHECK(cudaMemcpy(d, tmp.data(), n * 2, cudaMemcpyHostToDevice));
  } else {
    throw std::runtime_error("Unsupported dtype for BF16 upload: " + t.dtype + " (" + t.name + ")");
  }
  return d;
}

float* upload_f32(const SafetensorsTensor& t, std::size_t& vram_acc) {
  float* d = nullptr;
  const std::size_t n = static_cast<std::size_t>(t.numel());
  AB_CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
  vram_acc += n * sizeof(float);
  if (t.dtype == "F32") {
    AB_CUDA_CHECK(cudaMemcpy(d, t.ptr, n * 4, cudaMemcpyHostToDevice));
  } else if (t.dtype == "BF16") {
    std::vector<float> tmp(n);
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(t.ptr);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = __bfloat162float(src[i]);
    AB_CUDA_CHECK(cudaMemcpy(d, tmp.data(), n * 4, cudaMemcpyHostToDevice));
  } else {
    throw std::runtime_error("Unsupported dtype for F32 upload: " + t.dtype);
  }
  return d;
}

int32_t sample_token_cpu(const std::vector<float>& logits, const SamplingParams& sp,
                         std::mt19937_64& rng) {
  const int V = static_cast<int>(logits.size());
  if (V == 0) return 0;
  if (sp.temperature <= 1e-4f) {
    return static_cast<int32_t>(
        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
  }
  const int k = std::clamp(sp.top_k > 0 ? sp.top_k : V, 1, V);
  std::vector<int> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  const float max_l = logits[idx[0]];
  std::vector<double> probs(k);
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    probs[i] = std::exp(static_cast<double>(logits[idx[i]] - max_l) / sp.temperature);
    sum += probs[i];
  }
  for (double& p : probs) p /= std::max(sum, 1e-12);

  // Nucleus top-p cutoff
  int cut = k;
  if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
      cum += probs[i];
      if (cum >= sp.top_p) { cut = i + 1; break; }
    }
  }
  double csum = 0.0;
  for (int i = 0; i < cut; ++i) csum += probs[i];
  std::uniform_real_distribution<double> u01(0.0, csum);
  double r = u01(rng);
  for (int i = 0; i < cut; ++i) {
    r -= probs[i];
    if (r <= 0.0) return idx[i];
  }
  return idx[0];
}

class NemotronCascadeBackend : public ModelBackend {
 public:
  explicit NemotronCascadeBackend(ProfileConfig initial_cfg) : profile_(std::move(initial_cfg)) {
    if (!profile_.model_dir.empty() && std::filesystem::exists(profile_.model_dir / "config.json")) {
      try {
        mcfg_ = CascadeModelConfig::from_json(profile_.model_dir / "config.json");
      } catch (...) {
      }
    }
  }

  ~NemotronCascadeBackend() override { unload(); }

  ModelInfo info() const override {
    ModelInfo mi;
    mi.id = profile_.id.empty() ? "cascade" : profile_.id;
    mi.family = "nemotron_cascade";
    mi.display_name = profile_.display_name.empty() ? "NVIDIA Nemotron Cascade 3" : profile_.display_name;
    mi.model_id = profile_.model_id.empty() ? "nvidia/Nemotron-Labs-Cascade-3-30B-A3B" : profile_.model_id;
    mi.theme_hex = "#76B900";
    mi.num_layers = mcfg_.num_layers;
    mi.hidden_dim = mcfg_.hidden_size;
    mi.vocab_size = mcfg_.vocab_size;
    mi.max_ctx = profile_.max_ctx;
    mi.default_tap_layers = default_taps();
    for (int l : mi.default_tap_layers) mi.tap_labels.push_back("L" + std::to_string(l));
    mi.caps = kCapText | kCapThinking | kCapTieredMoE | kCapFirstTimePack | kCapSteering |
              kCapAblation | kCapSelfIE | kCapLexotomy | kCapLogitLens | kCapJacobianLens |
              kCapRSLensPack;
    return mi;
  }

  static bool is_selective_kv_format(const std::string& kv_format) {
    return kv_format == "selective" || kv_format == "flat" || kv_format == "selective_host";
  }

  static kernels::SelectiveAttnConfig build_selective_cfg(
      const ProfileConfig& cfg, int n_q_heads, int n_kv_heads, int head_dim, int max_ctx) {
    kernels::SelectiveAttnConfig sc;
    sc.n_q_heads = n_q_heads;
    sc.n_kv_heads = n_kv_heads;
    sc.head_dim = head_dim;
    sc.max_ctx = max_ctx;
    sc.initial_ctx = std::min(max_ctx, 8192);
    sc.rope_theta = 0.0f;  // Nemotron Cascade global attention is NoPE
    sc.cold_on_host = (cfg.kv_format == "selective_host") || (max_ctx >= 524288);

    auto extra_int = [&](const char* key, int def) {
      auto it = cfg.extra.find(key);
      if (it == cfg.extra.end()) return def;
      try { return std::stoi(it->second); } catch (...) { return def; }
    };
    sc.S = extra_int("selective_s", sc.S);
    sc.W = extra_int("selective_w", sc.W);
    sc.B = extra_int("selective_b", sc.B);
    sc.r = extra_int("selective_r", sc.r);
    sc.J = extra_int("selective_j", sc.J);
    sc.k_s = extra_int("selective_ks", sc.k_s);
    sc.k_g = extra_int("selective_kg", sc.k_g);
    sc.P = extra_int("selective_p", sc.P);
    sc.eta = extra_int("selective_eta", sc.eta);
    if (auto it = cfg.extra.find("selective_cold_host"); it != cfg.extra.end()) {
      sc.cold_on_host = (it->second == "1" || it->second == "true" || it->second == "yes");
    }
    if (auto it = cfg.extra.find("selective_cert"); it != cfg.extra.end()) {
      sc.compute_cert = (it->second == "1" || it->second == "true" || it->second == "yes");
    }
    return sc;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport r;
    const bool has_fp4_pack =
        !cfg.expert_pack_path.empty() && std::filesystem::exists(cfg.expert_pack_path);
    const std::size_t spine_bytes = 3900ULL * 1024 * 1024;
    const std::size_t fp4_experts_bytes = 15500ULL * 1024 * 1024;
    std::size_t kv_bytes = 0;
    std::size_t kv_host_bytes = 0;
    if (is_selective_kv_format(cfg.kv_format)) {
      const auto sc = build_selective_cfg(cfg, 32, 2, 128, cfg.max_ctx);
      std::size_t per_vram = 0, per_host = 0;
      kernels::SelectiveKvCache::estimate_bytes(sc, cfg.max_ctx, &per_vram, &per_host);
      kv_bytes = per_vram * 6ULL;
      kv_host_bytes = per_host * 6ULL;
    } else if (cfg.kv_format == "bf16") {
      kv_bytes = static_cast<std::size_t>(cfg.max_ctx) * 6ULL * 2 * 2 * 128 * 2ULL;
    } else {
      kv_bytes = static_cast<std::size_t>(cfg.max_ctx) * 6ULL * 2 * 2 * 128;  // FP8
    }
    r.primary_vram_available_bytes = hw.usable_primary_vram();
    r.host_ram_available_bytes = hw.usable_host_ram();
    if (has_fp4_pack && cfg.experts_quant != "bf16") {
      r.primary_vram_required_bytes = spine_bytes + fp4_experts_bytes + kv_bytes;
      r.host_ram_required_bytes = 1024ULL * 1024 * 1024 + kv_host_bytes;
      r.summary = is_selective_kv_format(cfg.kv_format)
                      ? "GPU-resident NVFP4 experts + Selective Q3/Dyadic-Tree 1M KV"
                      : "GPU-resident NVFP4 experts + BF16 spine + CPU-pinned embeddings";
    } else {
      r.primary_vram_required_bytes =
          spine_bytes + kv_bytes + std::min<std::size_t>(r.primary_vram_available_bytes / 2, 12ULL << 30);
      r.host_ram_required_bytes =
          std::min<std::size_t>(r.host_ram_available_bytes, 32ULL << 30 + kv_host_bytes);
      r.summary = is_selective_kv_format(cfg.kv_format)
                      ? "Zero-conversion BF16 streaming + Selective Q3/Dyadic-Tree 1M KV"
                      : "Zero-conversion stock BF16 streaming via 3-tier expert cache";
    }
    r.fits = (r.primary_vram_required_bytes <= r.primary_vram_available_bytes) ||
             (cfg.experts_quant == "bf16");
    return r;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& hw, ProgressCb progress) override {
    unload();
    try {
    profile_ = cfg;
    if (progress) progress(0.05, "Reading Nemotron-H config and tokenizer");

    mcfg_ = CascadeModelConfig::from_json(cfg.model_dir / "config.json");
    if (std::filesystem::exists(cfg.model_dir / "tokenizer.json")) {
      tok_ = BpeTokenizer::load(cfg.model_dir);
    }

    device_id_ = cfg.preferred_primary_gpu >= 0 ? cfg.preferred_primary_gpu : hw.primary_device;
    if (device_id_ < 0) throw std::runtime_error("No CUDA primary GPU available for Nemotron Cascade 3");
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    AB_CUDA_CHECK(cudaStreamCreate(&stream_));
    AB_CUBLAS_CHECK(cublasCreate(&cublas_));
    AB_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

    auto sf = SafetensorsDir::open(cfg.model_dir);
    const auto pack_path = cfg.expert_pack_path.empty()
                               ? (cfg.model_dir / "experts_nvfp4.safetensors")
                               : cfg.expert_pack_path;
    if (cfg.experts_quant != "bf16" && std::filesystem::exists(pack_path)) {
      auto cand_pack = std::make_unique<SafetensorsFile>(SafetensorsFile::open(pack_path));
      if (!cand_pack->tensors().empty()) {
        fp4_pack_ = std::move(cand_pack);
        use_nvfp4_experts_ = true;
        spdlog::info("[Cascade] Opened NVFP4 expert pack: {} ({} tensors)",
                     pack_path.string(), fp4_pack_->tensors().size());
      } else {
        spdlog::warn("[Cascade] Ignoring empty NVFP4 expert pack at {}; falling back to BF16",
                     pack_path.string());
      }
    }

    if (progress) progress(0.15, "Loading embeddings, norms, and LM head");
    // Keep embeddings in host RAM when embed_cpu is true (saves ~704 MiB VRAM!)
    const auto& emb_t = sf.require("backbone.embeddings.weight");
    embed_host_.resize(static_cast<std::size_t>(emb_t.numel()));
    if (emb_t.dtype == "BF16") {
      std::memcpy(embed_host_.data(), emb_t.ptr, emb_t.byte_size);
    } else {
      const auto* f = reinterpret_cast<const float*>(emb_t.ptr);
      for (std::size_t i = 0; i < embed_host_.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16(f[i]);
        std::memcpy(&embed_host_[i], &b, 2);
      }
    }

    d_norm_f_ = upload_bf16(sf.require("backbone.norm_f.weight"), vram_used_);
    d_lm_head_ = upload_bf16(sf.require("lm_head.weight"), vram_used_);

    // Pass 1: Load ALL dense spine weights (Mamba-2, Attention, shared experts, routers) first!
    layers_.resize(mcfg_.num_layers);
    int mamba_cnt = 0, attn_cnt = 0, moe_cnt = 0;
    std::vector<ExpertSourceRecord> streamed_records;
    const std::size_t bf16_exp_bytes =
        2ULL * static_cast<std::size_t>(mcfg_.hidden_size) * mcfg_.moe_intermediate_size * 2ULL;

    for (int l = 0; l < mcfg_.num_layers; ++l) {
      if (progress && (l % 4 == 0)) {
        progress(0.15 + 0.35 * (static_cast<double>(l) / mcfg_.num_layers),
                 "Loading spine layer " + std::to_string(l) + "/" + std::to_string(mcfg_.num_layers));
      }
      auto& lw = layers_[l];
      lw.kind = mcfg_.block_types[l];
      const std::string pfx = "backbone.layers." + std::to_string(l) + ".";
      lw.norm_w = upload_bf16(sf.require(pfx + "norm.weight"), vram_used_);

      if (lw.kind == CascadeBlockKind::Mamba) {
        lw.mamba_slot = mamba_cnt++;
        lw.in_proj = upload_bf16(sf.require(pfx + "mixer.in_proj.weight"), vram_used_);
        lw.conv_w = upload_bf16(sf.require(pfx + "mixer.conv1d.weight"), vram_used_);
        if (const auto* cb = sf.find(pfx + "mixer.conv1d.bias")) {
          lw.conv_b = upload_bf16(*cb, vram_used_);
        }
        lw.A_log = upload_f32(sf.require(pfx + "mixer.A_log"), vram_used_);
        lw.D_skip = upload_f32(sf.require(pfx + "mixer.D"), vram_used_);
        lw.dt_bias = upload_f32(sf.require(pfx + "mixer.dt_bias"), vram_used_);
        lw.mamba_norm_w = upload_bf16(sf.require(pfx + "mixer.norm.weight"), vram_used_);
        lw.out_proj = upload_bf16(sf.require(pfx + "mixer.out_proj.weight"), vram_used_);
      } else if (lw.kind == CascadeBlockKind::Attention) {
        lw.attn_slot = attn_cnt++;
        lw.q_proj = upload_bf16(sf.require(pfx + "mixer.q_proj.weight"), vram_used_);
        lw.k_proj = upload_bf16(sf.require(pfx + "mixer.k_proj.weight"), vram_used_);
        lw.v_proj = upload_bf16(sf.require(pfx + "mixer.v_proj.weight"), vram_used_);
        lw.o_proj = upload_bf16(sf.require(pfx + "mixer.o_proj.weight"), vram_used_);
      } else if (lw.kind == CascadeBlockKind::Moe) {
        lw.moe_slot = moe_cnt++;
        lw.router_w = upload_f32(sf.require(pfx + "mixer.gate.weight"), vram_used_);
        if (const auto* rb = sf.find(pfx + "mixer.gate.e_score_correction_bias")) {
          lw.router_bias = upload_f32(*rb, vram_used_);
        }
        lw.shared_up = upload_bf16(sf.require(pfx + "mixer.shared_experts.up_proj.weight"), vram_used_);
        lw.shared_down =
            upload_bf16(sf.require(pfx + "mixer.shared_experts.down_proj.weight"), vram_used_);
      } else {
        lw.shared_up = upload_bf16(sf.require(pfx + "mixer.up_proj.weight"), vram_used_);
        lw.shared_down = upload_bf16(sf.require(pfx + "mixer.down_proj.weight"), vram_used_);
      }
    }

    // Allocate persistent Mamba-2 states and Attention KV caches BEFORE budgeting NVFP4 experts
    num_mamba_ = mamba_cnt;
    num_attn_ = attn_cnt;
    max_ctx_ = std::min(cfg.max_ctx, mcfg_.max_position_embeddings);
    use_selective_kv_ = is_selective_kv_format(cfg.kv_format);
    use_fp8_kv_ = !use_selective_kv_ && (cfg.kv_format == "fp8" || cfg.kv_format == "auto");

    const int inter_dim = mcfg_.mamba_num_heads * mcfg_.mamba_head_dim;
    const int conv_dim = inter_dim + 2 * mcfg_.n_groups * mcfg_.ssm_state_size;
    const std::size_t ssm_elems =
        static_cast<std::size_t>(mcfg_.mamba_num_heads) * mcfg_.mamba_head_dim * mcfg_.ssm_state_size;
    const std::size_t conv_elems = static_cast<std::size_t>(conv_dim) * mcfg_.conv_kernel;

    d_ssm_states_.resize(num_mamba_, nullptr);
    d_conv_states_.resize(num_mamba_, nullptr);
    for (int i = 0; i < num_mamba_; ++i) {
      AB_CUDA_CHECK(cudaMalloc(&d_ssm_states_[i], ssm_elems * sizeof(float)));
      AB_CUDA_CHECK(cudaMalloc(&d_conv_states_[i], conv_elems * sizeof(float)));
      vram_used_ += (ssm_elems + conv_elems) * sizeof(float);
    }

    const int kv_dim = mcfg_.num_key_value_heads * mcfg_.head_dim;
    d_k_cache_bf16_.resize(num_attn_, nullptr);
    d_v_cache_bf16_.resize(num_attn_, nullptr);
    d_k_cache_fp8_.resize(num_attn_, nullptr);
    d_v_cache_fp8_.resize(num_attn_, nullptr);
    d_k_scales_.resize(num_attn_, nullptr);
    d_v_scales_.resize(num_attn_, nullptr);
    selective_kv_.clear();
    if (use_selective_kv_) {
      const auto sc = build_selective_cfg(
          cfg, mcfg_.num_attention_heads, mcfg_.num_key_value_heads, mcfg_.head_dim, max_ctx_);
      selective_kv_.resize(static_cast<std::size_t>(num_attn_));
      for (int i = 0; i < num_attn_; ++i) {
        selective_kv_[static_cast<std::size_t>(i)].init(sc, device_id_);
      }
      spdlog::info("[Cascade] Enabled Selective Attention v2 KV (max_ctx={}, J={}, P={}, B={}, r={}, eta={}, cold_on_host={})",
                   max_ctx_, sc.J, sc.P, sc.B, sc.r, sc.eta, sc.cold_on_host);
    } else {
      for (int i = 0; i < num_attn_; ++i) {
        if (use_fp8_kv_) {
          const std::size_t b = static_cast<std::size_t>(max_ctx_) * kv_dim;
          const std::size_t sb = static_cast<std::size_t>(max_ctx_) * mcfg_.num_key_value_heads * sizeof(float);
          AB_CUDA_CHECK(cudaMalloc(&d_k_cache_fp8_[i], b));
          AB_CUDA_CHECK(cudaMalloc(&d_v_cache_fp8_[i], b));
          AB_CUDA_CHECK(cudaMalloc(&d_k_scales_[i], sb));
          AB_CUDA_CHECK(cudaMalloc(&d_v_scales_[i], sb));
          vram_used_ += 2 * (b + sb);
        } else {
          const std::size_t b = static_cast<std::size_t>(max_ctx_) * kv_dim * sizeof(__nv_bfloat16);
          AB_CUDA_CHECK(cudaMalloc(&d_k_cache_bf16_[i], b));
          AB_CUDA_CHECK(cudaMalloc(&d_v_cache_bf16_[i], b));
          vram_used_ += 2 * b;
        }
      }
    }

    // Pass 2: Place routed experts using ONE contiguous GPU slab per MoE layer (zero CUDA fragmentation!)
    if (use_nvfp4_experts_ && fp4_pack_) {
      auto align256 = [](std::size_t n) -> std::size_t { return (n + 255ULL) & ~255ULL; };
      const std::size_t headroom_b = 1800ULL * 1024 * 1024;  // Keep 1.8 GiB free for runtime + lenses + desktop
      std::size_t max_packed_b = 0, max_scales_b = 0;
      int gpu_layers = 0, host_layers = 0;

      for (int l = 0; l < mcfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        if (lw.kind != CascadeBlockKind::Moe) continue;
        if (progress) {
          progress(0.50 + 0.45 * (static_cast<double>(l) / mcfg_.num_layers),
                   "Placing NVFP4 experts layer " + std::to_string(l) + "/" + std::to_string(mcfg_.num_layers));
        }
        const std::string pfx = "backbone.layers." + std::to_string(l) + ".";
        std::size_t slab_bytes = 0;
        for (int e = 0; e < mcfg_.n_routed_experts; ++e) {
          const std::string ep = pfx + "mixer.experts." + std::to_string(e) + ".";
          const auto* uw = fp4_pack_->find(ep + "up_proj.weight");
          const auto* us = fp4_pack_->find(ep + "up_proj.weight_scale");
          const auto* dw = fp4_pack_->find(ep + "down_proj.weight");
          const auto* ds = fp4_pack_->find(ep + "down_proj.weight_scale");
          if (!uw || !us || !dw || !ds) {
            throw std::runtime_error("Missing NVFP4 tensor in pack at " + ep);
          }
          slab_bytes += align256(uw->byte_size) + align256(us->byte_size) +
                        align256(dw->byte_size) + align256(ds->byte_size);
          max_packed_b = std::max({max_packed_b, uw->byte_size, dw->byte_size});
          max_scales_b = std::max({max_scales_b, us->byte_size, ds->byte_size});
        }

        // Query live free VRAM right before each layer slab so OOM is impossible
        std::size_t free_b = 0, total_b = 0;
        AB_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        bool place_on_gpu = (free_b > slab_bytes + headroom_b);
        if (place_on_gpu) {
          if (cudaMalloc(&lw.fp4_layer_slab, slab_bytes) != cudaSuccess) {
            cudaGetLastError();
            lw.fp4_layer_slab = nullptr;
            place_on_gpu = false;
          }
        }
        if (place_on_gpu) {
          ++gpu_layers;
          vram_used_ += slab_bytes;
        } else {
          ++host_layers;
        }

        std::size_t off = 0;
        lw.experts_up_fp4.resize(mcfg_.n_routed_experts);
        lw.experts_down_fp4.resize(mcfg_.n_routed_experts);
        for (int e = 0; e < mcfg_.n_routed_experts; ++e) {
          const std::string ep = pfx + "mixer.experts." + std::to_string(e) + ".";
          auto load_fp4_mat = [&](const std::string& mat_stem) {
            Nvfp4MatrixDev m;
            const auto* tw = fp4_pack_->find(mat_stem + ".weight");
            const auto* ts = fp4_pack_->find(mat_stem + ".weight_scale");
            const auto* ts2 = fp4_pack_->find(mat_stem + ".weight_scale_2");
            if (!tw || !ts || !ts2) {
              throw std::runtime_error("Missing NVFP4 tensor in pack: " + mat_stem);
            }
            m.packed_bytes = tw->byte_size;
            m.scales_bytes = ts->byte_size;
            std::memcpy(&m.scale_2, ts2->ptr, sizeof(float));
            if (place_on_gpu) {
              m.packed = lw.fp4_layer_slab + off;
              off += align256(tw->byte_size);
              m.scales = lw.fp4_layer_slab + off;
              off += align256(ts->byte_size);
              AB_CUDA_CHECK(cudaMemcpyAsync(m.packed, tw->ptr, tw->byte_size, cudaMemcpyHostToDevice, stream_));
              AB_CUDA_CHECK(cudaMemcpyAsync(m.scales, ts->ptr, ts->byte_size, cudaMemcpyHostToDevice, stream_));
              m.on_gpu = true;
            } else {
              m.host_packed = reinterpret_cast<const uint8_t*>(tw->ptr);
              m.host_scales = reinterpret_cast<const uint8_t*>(ts->ptr);
              m.on_gpu = false;
            }
            return m;
          };
          lw.experts_up_fp4[e] = load_fp4_mat(ep + "up_proj");
          lw.experts_down_fp4[e] = load_fp4_mat(ep + "down_proj");
        }
        if (place_on_gpu) {
          AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
      }

      if (host_layers > 0 && max_packed_b > 0 && max_scales_b > 0) {
        AB_CUDA_CHECK(cudaMalloc(&d_fp4_stage_packed_, max_packed_b));
        AB_CUDA_CHECK(cudaMalloc(&d_fp4_stage_scales_, max_scales_b));
        vram_used_ += max_packed_b + max_scales_b;
      } else {
        fp4_pack_.reset();
      }
      spdlog::info("[Cascade] NVFP4 experts placed: {}/{} MoE layers GPU-resident (contiguous slabs), {} overflow streamed from host RAM ({} MiB VRAM used)",
                   gpu_layers, gpu_layers + host_layers, host_layers, vram_used_ / (1024ULL * 1024ULL));
    } else {
      const std::size_t est_all_bf16 =
          static_cast<std::size_t>(mcfg_.n_routed_experts) * mcfg_.num_layers * bf16_exp_bytes / 2;
      for (int l = 0; l < mcfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        if (lw.kind != CascadeBlockKind::Moe) continue;
        const std::string pfx = "backbone.layers." + std::to_string(l) + ".";
        if (est_all_bf16 < 1024ULL * 1024 * 1024) {
          lw.experts_up_bf16.resize(mcfg_.n_routed_experts);
          lw.experts_down_bf16.resize(mcfg_.n_routed_experts);
          for (int e = 0; e < mcfg_.n_routed_experts; ++e) {
            const std::string ep = pfx + "mixer.experts." + std::to_string(e) + ".";
            lw.experts_up_bf16[e] = upload_bf16(sf.require(ep + "up_proj.weight"), vram_used_);
            lw.experts_down_bf16[e] = upload_bf16(sf.require(ep + "down_proj.weight"), vram_used_);
          }
        } else {
          use_tiered_bf16_ = true;
          for (int e = 0; e < mcfg_.n_routed_experts; ++e) {
            const std::string ep = pfx + "mixer.experts." + std::to_string(e) + ".";
            const auto& tu = sf.require(ep + "up_proj.weight");
            const auto& td = sf.require(ep + "down_proj.weight");
            streamed_records.push_back(ExpertSourceRecord{
                static_cast<uint32_t>(l * 2), static_cast<uint32_t>(e), tu.shard_path,
                tu.file_offset, static_cast<uint32_t>(tu.byte_size)});
            streamed_records.push_back(ExpertSourceRecord{
                static_cast<uint32_t>(l * 2 + 1), static_cast<uint32_t>(e), td.shard_path,
                td.file_offset, static_cast<uint32_t>(td.byte_size)});
          }
        }
      }
      if (use_tiered_bf16_) {
        TieredCacheConfig tc;
        tc.primary_device = device_id_;
        tc.sidecar_device =
            (cfg.enable_sidecar_l1b && hw.has_sidecar_gpu()) ? hw.sidecar_device : -1;
        tc.record_stride = static_cast<std::size_t>(mcfg_.hidden_size) * mcfg_.moe_intermediate_size * 2ULL;
        tc.l1_vram_bytes = cfg.l1_vram_gb > 0.0
                               ? static_cast<std::size_t>(cfg.l1_vram_gb * (1ULL << 30))
                               : (hw.usable_primary_vram() > vram_used_ + (2ULL << 30)
                                      ? hw.usable_primary_vram() - vram_used_ - (2ULL << 30)
                                      : (4ULL << 30));
        tc.l2_ram_bytes = cfg.l2_ram_gb > 0.0
                              ? static_cast<std::size_t>(cfg.l2_ram_gb * (1ULL << 30))
                              : std::min<std::size_t>(hw.usable_host_ram(), 32ULL << 30);
        tc.stripe_dirs = cfg.nvme_stripe_dirs;
        expert_cache_.init(tc, std::move(streamed_records));
        vram_used_ += expert_cache_.primary_vram_bytes();
      }
    }

    // Optional R/S-Lens mmap pack
    if (!cfg.rs_lens_path.empty() && std::filesystem::exists(cfg.rs_lens_path)) {
      try {
        rs_lens_.load(cfg.rs_lens_path, mcfg_.num_layers, mcfg_.hidden_size);
      } catch (...) {
      }
    }

    reset_states();
    loaded_ = true;
    ctrl_dirty_.store(true, std::memory_order_release);
    if (progress) progress(1.0, "Nemotron Cascade 3 ready");
    } catch (...) {
      unload();
      throw;
    }
  }

  void unload() override {
    if (device_id_ >= 0) cudaSetDevice(device_id_);
    expert_cache_.release();
    rs_lens_.unload();

    auto free_ptr = [](auto*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    for (auto& lw : layers_) {
      free_ptr(lw.norm_w);
      free_ptr(lw.in_proj);
      free_ptr(lw.conv_w);
      free_ptr(lw.conv_b);
      free_ptr(lw.A_log);
      free_ptr(lw.D_skip);
      free_ptr(lw.dt_bias);
      free_ptr(lw.mamba_norm_w);
      free_ptr(lw.out_proj);
      free_ptr(lw.q_proj);
      free_ptr(lw.k_proj);
      free_ptr(lw.v_proj);
      free_ptr(lw.o_proj);
      free_ptr(lw.router_w);
      free_ptr(lw.router_bias);
      free_ptr(lw.shared_up);
      free_ptr(lw.shared_down);
      if (lw.fp4_layer_slab) {
        free_ptr(lw.fp4_layer_slab);
      } else {
        for (auto& e : lw.experts_up_fp4) { free_ptr(e.packed); free_ptr(e.scales); }
        for (auto& e : lw.experts_down_fp4) { free_ptr(e.packed); free_ptr(e.scales); }
      }
      for (auto*& e : lw.experts_up_bf16) free_ptr(e);
      for (auto*& e : lw.experts_down_bf16) free_ptr(e);
    }
    layers_.clear();
    free_ptr(d_norm_f_);
    free_ptr(d_lm_head_);
    for (auto*& p : d_ssm_states_) free_ptr(p);
    for (auto*& p : d_conv_states_) free_ptr(p);
    for (auto*& p : d_k_cache_bf16_) free_ptr(p);
    for (auto*& p : d_v_cache_bf16_) free_ptr(p);
    for (auto*& p : d_k_cache_fp8_) free_ptr(p);
    for (auto*& p : d_v_cache_fp8_) free_ptr(p);
    for (auto*& p : d_k_scales_) free_ptr(p);
    for (auto*& p : d_v_scales_) free_ptr(p);
    d_ssm_states_.clear();
    d_conv_states_.clear();
    d_k_cache_bf16_.clear();
    d_v_cache_bf16_.clear();
    d_k_cache_fp8_.clear();
    d_v_cache_fp8_.clear();
    d_k_scales_.clear();
    d_v_scales_.clear();
    selective_kv_.clear();
    fwd_scratch_.reset();
    free_steering_gpu();
    free_ptr(d_lex_ids_);
    free_ptr(d_lex_biases_);
    free_ptr(d_fp4_stage_packed_);
    free_ptr(d_fp4_stage_scales_);
    fp4_pack_.reset();
    lex_count_ = 0;

    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }

    embed_host_.clear();
    vram_used_ = 0;
    seq_len_ = 0;
    loaded_ = false;
    use_nvfp4_experts_ = false;
    use_tiered_bf16_ = false;
  }

  bool is_loaded() const override { return loaded_; }

  TelemetrySnapshot telemetry() const override {
    TelemetrySnapshot ts;
    ts.loaded = loaded_;
    ts.state = loaded_ ? "loaded" : "unloaded";
    std::size_t sel_vram = 0, sel_host = 0;
    for (const auto& skv : selective_kv_) {
      sel_vram += skv.vram_bytes();
      sel_host += skv.host_bytes();
    }
    ts.primary_vram_used_bytes = vram_used_ + sel_vram;
    ts.sidecar_vram_used_bytes = expert_cache_.sidecar_vram_bytes();
    ts.host_ram_used_bytes = embed_host_.size() * 2 + expert_cache_.host_ram_bytes() + sel_host;
    ts.kv_used_tokens = seq_len_;
    ts.kv_max_tokens = max_ctx_;
    ts.last_prefill_tps = last_prefill_tps_;
    ts.last_decode_tps = last_decode_tps_;
    const auto cs = expert_cache_.stats();
    ts.l1_hit_rate = cs.l1_hit_rate();
    ts.l1_plus_l2_hit_rate = cs.l1_plus_l2_hit_rate();
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      ts.active_steering_count = static_cast<int>(steering_.size());
      ts.active_sculpt_lock_count = static_cast<int>(sculpt_locks_.size());
    }
    return ts;
  }

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens, std::atomic<bool>& cancel) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    reset_states();

    std::vector<int32_t> ids = prompt.token_ids;
    std::string rendered_prompt = prompt.raw_text;
    if (ids.empty() && tok_.loaded()) {
      if (!prompt.messages_json.empty()) {
        try {
          const auto jmsgs = nlohmann::json::parse(prompt.messages_json);
          auto append_special = [&](const std::string& s) {
            const auto t = tok_.encode(s, /*allow_special=*/true);
            ids.insert(ids.end(), t.begin(), t.end());
          };
          auto append_data = [&](const std::string& s) {
            const auto t = tok_.encode(s, /*allow_special=*/false);
            ids.insert(ids.end(), t.begin(), t.end());
          };
          for (const auto& jm : jmsgs) {
            if (!jm.is_object()) continue;
            const std::string role = jm.value("role", "user");
            std::string content;
            if (jm.contains("content") && jm["content"].is_string()) {
              content = jm["content"].get<std::string>();
            }
            append_special("<|im_start|>" + role + "\n");
            append_data(content);
            append_special("<|im_end|>\n");
          }
          append_special("<|im_start|>assistant\n");
          if (prompt.enable_thinking.has_value() && !*prompt.enable_thinking) {
            append_special("<think>\n</think>\n");
            rendered_prompt = "<think>\n</think>\n";
          } else {
            append_special("<think>\n");
            rendered_prompt = "<think>\n";
          }
        } catch (...) {
          ids = tok_.encode(prompt.raw_text, true);
        }
      } else {
        ids = tok_.encode(prompt.raw_text, true);
      }
    }
    if (ids.empty()) ids.push_back(tok_.bos_id());
    if (max_ctx_ > 0 && static_cast<int>(ids.size()) > max_ctx_) {
      ids.erase(ids.begin(), ids.end() - max_ctx_);
    }

    GenerateStats st;
    st.prompt_tokens = static_cast<int>(ids.size());
    std::vector<int32_t> run_tokens = ids;

    const auto tp0 = std::chrono::steady_clock::now();
    std::vector<float> logits(mcfg_.vocab_size);
    const uint32_t prefill_meta = pack_tap_meta(params.sampling.temperature, false, 0.0f);
    forward_tokens(ids, 0, logits.data(), nullptr, nullptr, -1, nullptr, nullptr, params.stream_taps,
                   TapPhase::Prefill, prefill_meta);
    st.prefill_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    last_prefill_tps_ = st.prefill_tps();

    std::mt19937_64 rng(params.sampling.seed.value_or(2026));
    bool in_thinking = (rendered_prompt.find("<think>") != std::string::npos &&
                        rendered_prompt.rfind("</think>") == std::string::npos);
    int32_t im_end_id = -1;
    if (tok_.loaded()) {
      const auto im_end_toks = tok_.encode("<|im_end|>", /*allow_special=*/true);
      if (im_end_toks.size() == 1) im_end_id = im_end_toks[0];
    }
    const auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < params.max_new_tokens; ++step) {
      if (cancel.load()) { st.finish_reason = "cancelled"; break; }
      const int32_t tok_id = sample_token_cpu(logits, params.sampling, rng);
      // Exact T=1 logit uncertainty scalars (H, top1_prob, top2_margin, varentropy, selected_prob)
      const TapLogitStats lstats = compute_logit_stats_host(
          logits.data(), static_cast<int>(logits.size()), tok_id, params.sampling.temperature,
          in_thinking);
      float tok_logprob = 0.0f;
      if ((lstats.flags & kTapLogitValidSelectedProb) != 0u) {
        tok_logprob = std::log(std::max(lstats.selected_prob, 1e-12f));
      }
      const int32_t eos_id = tok_.loaded() ? tok_.eos_id() : mcfg_.eos_token_id;
      if ((eos_id >= 0 && tok_id == eos_id) ||
          (im_end_id >= 0 && tok_id == im_end_id) ||
          std::find(params.stop_ids.begin(), params.stop_ids.end(), tok_id) != params.stop_ids.end()) {
        st.finish_reason = "stop";
        break;
      }
      st.generated_tokens++;
      run_tokens.push_back(tok_id);
      const std::string piece = tok_.loaded() ? tok_.decode_token(tok_id) : ("[" + std::to_string(tok_id) + "]");
      const bool opening_think = (piece.find("<think>") != std::string::npos);
      const bool closing_think = (piece.find("</think>") != std::string::npos);
      if (opening_think) in_thinking = true;
      const bool tok_is_thinking = in_thinking && !closing_think;
      if (tok_is_thinking) {
        if (!opening_think) st.full_reasoning += piece;
      } else if (!closing_think) {
        st.full_text += piece;
      }

      if (on_tokens) {
        TokenDelta d;
        d.token_id = tok_id;
        if (tok_is_thinking) {
          if (!opening_think) d.reasoning_text = piece;
          d.is_thinking = true;
        } else if (!closing_think) {
          d.text = piece;
        }
        d.logprob = tok_logprob;
        d.has_logprob = true;
        if (!on_tokens(d)) { st.finish_reason = "cancelled"; break; }
      }
      if (closing_think) in_thinking = false;
      if (seq_len_ >= max_ctx_ - 1) { st.finish_reason = "length"; break; }
      const uint32_t dec_meta = pack_tap_meta(params.sampling.temperature, in_thinking, 0.0f);
      forward_tokens({tok_id}, seq_len_, logits.data(), nullptr, nullptr, -1, nullptr, nullptr,
                     params.stream_taps, TapPhase::Decode, dec_meta,
                     lstats.valid() ? &lstats : nullptr);
    }
    st.decode_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    last_decode_tps_ = st.decode_tps();
    last_run_tokens_ = std::move(run_tokens);
    if (tap_streamer_) tap_streamer_->emit_idle(seq_len_);
    return st;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    reset_states();
    std::vector<int32_t> ids = req.prompt.token_ids;
    if (ids.empty() && tok_.loaded()) ids = tok_.encode(req.prompt.raw_text, true);
    if (ids.empty()) ids.push_back(tok_.bos_id());

    std::vector<float> logits(mcfg_.vocab_size);
    forward_tokens(ids, 0, logits.data(), nullptr, nullptr, -1, nullptr, nullptr, false);
    const auto probs = softmax_f32(logits);

    DecisionResult res;
    double best_lp = -1e30;
    double sum_p = 0.0;
    for (int i = 0; i < static_cast<int>(req.choices.size()); ++i) {
      int32_t tid = 0;
      if (!req.choices[i].token_ids.empty()) tid = req.choices[i].token_ids[0];
      else if (tok_.loaded()) {
        auto enc = tok_.encode(req.choices[i].label, false);
        if (!enc.empty()) tid = enc[0];
      }
      const double p = (tid >= 0 && tid < mcfg_.vocab_size) ? std::max<double>(probs[tid], 1e-12) : 1e-12;
      const double lp = std::log(p);
      res.logprobs.push_back(lp);
      res.probs.push_back(p);
      sum_p += p;
      if (lp > best_lp) { best_lp = lp; res.best_index = i; }
    }
    if (sum_p > 0.0) {
      for (double& p : res.probs) p /= sum_p;
      for (double p : res.probs) {
        if (p > 1e-12) res.entropy -= p * std::log(p);
      }
    }
    return res;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    if (!loaded_ || !tok_.loaded()) return {};
    return tok_.encode(text, /*allow_special=*/false);
  }

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    AB_CUDA_CHECK(cudaSetDevice(device_id_));

    auto append_special = [&](std::vector<int32_t>& dst, const std::string& s) {
      if (s.empty() || !tok_.loaded()) return;
      const auto t = tok_.encode(s, /*allow_special=*/true);
      dst.insert(dst.end(), t.begin(), t.end());
    };
    auto append_data = [&](std::vector<int32_t>& dst, const std::string& s) {
      if (s.empty() || !tok_.loaded()) return;
      const auto t = tok_.encode(s, /*allow_special=*/false);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    std::vector<int32_t> prefix_ids;
    if (!req.null_mode && !req.messages_json.empty()) {
      const auto jmsgs = nlohmann::json::parse(req.messages_json);
      bool has_sys = false;
      for (const auto& jm : jmsgs) {
        if (jm.is_object() && (jm.value("role", "") == "system" || jm.value("role", "") == "developer")) {
          has_sys = true;
          break;
        }
      }
      if (!has_sys && !req.system_prompt.empty()) {
        append_special(prefix_ids, "<|im_start|>system\n");
        append_data(prefix_ids, req.system_prompt);
        append_special(prefix_ids, "<|im_end|>\n");
      }
      for (const auto& jm : jmsgs) {
        if (!jm.is_object()) continue;
        const std::string role = jm.value("role", "user");
        std::string content;
        if (jm.contains("content") && jm["content"].is_string()) {
          content = jm["content"].get<std::string>();
        }
        append_special(prefix_ids, "<|im_start|>" + role + "\n");
        append_data(prefix_ids, content);
        append_special(prefix_ids, "<|im_end|>\n");
      }
      append_special(prefix_ids, "<|im_start|>user\n");
    } else {
      if (!req.system_prompt.empty()) {
        append_special(prefix_ids, "<|im_start|>system\n");
        append_data(prefix_ids, req.system_prompt);
        append_special(prefix_ids, "<|im_end|>\n");
      }
      append_special(prefix_ids, "<|im_start|>user\n");
      append_data(prefix_ids, std::string("Context:\n") +
                                  (req.null_mode ? std::string(decision_api::kNullContextPlaceholder)
                                                 : req.input_text) +
                                  "\n\n");
    }
    if (prefix_ids.empty()) prefix_ids.push_back(tok_.bos_id());

    DecisionBatchRes out;
    out.prefix_tokens = static_cast<int>(prefix_ids.size());
    out.questions.reserve(req.questions.size());

    // Prefill shared prefix ONCE and snapshot Mamba-2 recurrent states on host for O(1) rollback
    const auto tp0 = std::chrono::steady_clock::now();
    reset_states();
    std::vector<float> logits(mcfg_.vocab_size);
    forward_tokens(prefix_ids, 0, logits.data(), nullptr, nullptr, -1, nullptr, nullptr, false);
    const int prefix_len = static_cast<int>(prefix_ids.size());

    const int inter_dim = mcfg_.mamba_num_heads * mcfg_.mamba_head_dim;
    const int conv_dim = inter_dim + 2 * mcfg_.n_groups * mcfg_.ssm_state_size;
    const std::size_t ssm_bytes =
        static_cast<std::size_t>(mcfg_.mamba_num_heads) * mcfg_.mamba_head_dim *
        mcfg_.ssm_state_size * sizeof(float);
    const std::size_t conv_bytes =
        static_cast<std::size_t>(conv_dim) * mcfg_.conv_kernel * sizeof(float);

    std::vector<std::vector<uint8_t>> snap_ssm;
    std::vector<std::vector<uint8_t>> snap_conv;
    if (req.questions.size() > 1 && num_mamba_ > 0) {
      snap_ssm.resize(static_cast<std::size_t>(num_mamba_));
      snap_conv.resize(static_cast<std::size_t>(num_mamba_));
      for (int i = 0; i < num_mamba_; ++i) {
        snap_ssm[i].resize(ssm_bytes);
        snap_conv[i].resize(conv_bytes);
        AB_CUDA_CHECK(cudaMemcpyAsync(snap_ssm[i].data(), d_ssm_states_[i], ssm_bytes,
                                      cudaMemcpyDeviceToHost, stream_));
        AB_CUDA_CHECK(cudaMemcpyAsync(snap_conv[i].data(), d_conv_states_[i], conv_bytes,
                                      cudaMemcpyDeviceToHost, stream_));
      }
      AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    out.prefix_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    const auto tq0 = std::chrono::steady_clock::now();
    for (std::size_t qi = 0; qi < req.questions.size(); ++qi) {
      if (cancel.load(std::memory_order_acquire)) {
        out.cancelled = true;
        return out;
      }
      if (qi > 0 && !snap_ssm.empty()) {
        for (int i = 0; i < num_mamba_; ++i) {
          AB_CUDA_CHECK(cudaMemcpyAsync(d_ssm_states_[i], snap_ssm[i].data(), ssm_bytes,
                                        cudaMemcpyHostToDevice, stream_));
          AB_CUDA_CHECK(cudaMemcpyAsync(d_conv_states_[i], snap_conv[i].data(), conv_bytes,
                                        cudaMemcpyHostToDevice, stream_));
        }
        seq_len_ = prefix_len;
      }

      const auto& q = req.questions[qi];
      std::vector<int32_t> suf_ids;
      append_data(suf_ids, q.suffix_text);
      append_special(suf_ids, "<|im_end|>\n<|im_start|>assistant\n");
      append_special(suf_ids, req.enable_thinking ? "<think>\n" : "<think>\n</think>\n");
      if (!req.answer_prefix.empty()) append_data(suf_ids, req.answer_prefix);

      if (!suf_ids.empty()) {
        forward_tokens(suf_ids, prefix_len, logits.data(), nullptr, nullptr, -1, nullptr, nullptr,
                       false);
      }

      const auto raw =
          decision_api::summarize_vocab_logits(logits.data(), mcfg_.vocab_size, q.option_token_ids);
      DecisionBatchItemResult item;
      item.option_logits = raw.option_logits;
      item.full_logsumexp = raw.full_logsumexp;
      item.suffix_tokens = static_cast<int>(suf_ids.size());
      out.questions.push_back(std::move(item));
    }
    out.questions_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
    return out;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    return eval_nll_from(tokens, 1);
  }

  double eval_nll_from(std::span<const int32_t> tokens, int start_pos) override {
    if (!loaded_ || tokens.size() < 2) return 0.0;
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    reset_states();
    const int sp = std::clamp(start_pos, 1, static_cast<int>(tokens.size()) - 1);
    std::vector<float> logits(mcfg_.vocab_size);
    double nll = 0.0;
    int count = 0;
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
      const bool score = (static_cast<int>(i) + 1 >= sp);
      forward_tokens({tokens[i]}, static_cast<int>(i), score ? logits.data() : nullptr, nullptr,
                     nullptr, -1, nullptr, nullptr, false);
      if (score) {
        const auto p = softmax_f32(logits);
        const int32_t nxt = tokens[i + 1];
        nll -= std::log(std::max<double>(nxt >= 0 && nxt < mcfg_.vocab_size ? p[nxt] : 1e-12, 1e-12));
        ++count;
      }
    }
    return count > 0 ? (nll / static_cast<double>(count)) : 0.0;
  }

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    std::vector<int> layers = req.layers.empty() ? default_taps() : req.layers;
    for (int& l : layers) l = std::clamp(l, 0, mcfg_.num_layers - 1);

    ResidualBatch out;
    out.num_layers = static_cast<int>(layers.size());
    out.hidden_dim = mcfg_.hidden_size;
    out.layer_indices = layers;
    for (int l : layers) out.layer_labels.push_back("L" + std::to_string(l));

    if (req.prompts.empty() || layers.empty()) return out;

    // Layer-major batched extraction for multi-prompt pooled requests (Xenobrane / Autobrane builds):
    // sweeps layers 0..max_layer ONCE, staging & dequantizing each of the 128 MoE experts ONCE per layer
    // with Tensor Core cuBLAS GEMMs across all routed tokens (~30-50x faster than prompt-major!).
    if (req.pool != "all_tokens" && req.prompts.size() >= 4) {
      return extract_residuals_layer_major(req, layers, std::move(out));
    }

    const std::size_t total_p = req.prompts.size();
    for (std::size_t pi = 0; pi < total_p; ++pi) {
      if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
      const auto& ptxt = req.prompts[pi];
      reset_states();
      std::vector<int32_t> ids = tok_.loaded() ? tok_.encode(ptxt, true) : std::vector<int32_t>{1};
      if (ids.empty()) ids.push_back(1);
      std::vector<float> captured;
      forward_tokens(ids, 0, nullptr, &layers, &captured, -1, nullptr, nullptr, false);
      // captured is [T, L, H]
      const int T = static_cast<int>(ids.size());
      const int L = out.num_layers;
      const int H = mcfg_.hidden_size;
      if (req.pool == "all_tokens") {
        for (int t = 0; t < T; ++t) {
          out.token_ids.push_back(ids[t]);
          out.token_texts.push_back(tok_.loaded() ? tok_.decode_token(ids[t]) : std::to_string(ids[t]));
        }
        out.data.insert(out.data.end(), captured.begin(), captured.end());
        out.num_items += T;
        out.item_token_counts.push_back(T);
      } else if (req.pool == "last") {
        const std::size_t base = static_cast<std::size_t>(T - 1) * L * H;
        out.data.insert(out.data.end(), captured.begin() + base, captured.begin() + base + L * H);
        out.num_items += 1;
        out.item_token_counts.push_back(1);
      } else {
        // Mean pool across all T tokens (or skip BOS if mean_no_bos)
        const int t0 = (req.pool == "mean_no_bos" && T > 1) ? 1 : 0;
        const int cnt = std::max(1, T - t0);
        std::vector<float> avg(static_cast<std::size_t>(L) * H, 0.0f);
        for (int t = t0; t < T; ++t) {
          for (int i = 0; i < L * H; ++i) {
            avg[i] += captured[static_cast<std::size_t>(t) * L * H + i];
          }
        }
        const float inv = 1.0f / static_cast<float>(cnt);
        for (float& v : avg) v *= inv;
        out.data.insert(out.data.end(), avg.begin(), avg.end());
        out.num_items += 1;
        out.item_token_counts.push_back(T);
      }
      if (req.progress_cb && total_p > 0) {
        req.progress_cb(static_cast<double>(pi + 1) / static_cast<double>(total_p),
                        "Prompt " + std::to_string(pi + 1) + "/" + std::to_string(total_p));
      }
    }
    return out;
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    if (static_cast<int>(req.residual.size()) != mcfg_.hidden_size) {
      throw std::invalid_argument("Cascade decode_peak: residual length mismatch (got " +
                                  std::to_string(req.residual.size()) + ", expected " +
                                  std::to_string(mcfg_.hidden_size) + ")");
    }
    const auto t0 = std::chrono::steady_clock::now();
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    reset_states();

    // Exact Patchscopes / SelfIE template with guaranteed placeholder slot index
    const std::string prefix_txt =
        !req.prefix_override.empty()
            ? req.prefix_override
            : std::string(
                  "cat -> Domestic feline\n"
                  "photosynthesis -> Plant light energy conversion\n"
                  "qualia -> Subjective conscious experience\n");
    const std::string suffix_txt =
        !req.suffix_override.empty() ? req.suffix_override : std::string(" ->");
    std::vector<int32_t> prefix_ids =
        tok_.loaded() ? tok_.encode(prefix_txt, true) : std::vector<int32_t>{1, 2, 3};
    std::vector<int32_t> ph_ids = tok_.loaded() ? tok_.encode("X", false) : std::vector<int32_t>{4};
    std::vector<int32_t> suffix_ids =
        tok_.loaded() ? tok_.encode(suffix_txt, false) : std::vector<int32_t>{5};

    std::vector<int32_t> ids = prefix_ids;
    const int inject_tok = static_cast<int>(ids.size());
    ids.push_back(ph_ids.empty() ? 1 : ph_ids[0]);
    ids.insert(ids.end(), suffix_ids.begin(), suffix_ids.end());

    const int inject_layer =
        (req.inject_layer >= 0)
            ? std::clamp(req.inject_layer, 0, std::max(0, mcfg_.num_layers - 1))
            : std::clamp(mcfg_.num_layers / 8, 1, std::max(1, mcfg_.num_layers - 1));

    ScopedCudaBuf<float> d_vec(static_cast<std::size_t>(mcfg_.hidden_size));
    AB_CUDA_CHECK(cudaMemcpy(d_vec.get(), req.residual.data(),
                             static_cast<std::size_t>(mcfg_.hidden_size) * sizeof(float),
                             cudaMemcpyHostToDevice));

    SelfIEResult res;
    std::vector<float> logits(mcfg_.vocab_size);
    PatchSpec ps{inject_layer, inject_tok, d_vec.get(), 1.0f, 1.0f, false};
    forward_tokens(ids, 0, logits.data(), nullptr, nullptr, -1, &ps, nullptr, false);
    d_vec.reset();

    SamplingParams greedy;
    greedy.temperature = 0.0f;
    std::mt19937_64 rng(1);
    const int max_toks = std::clamp(req.max_tokens, 2, 16);
    const int32_t eos_id = tok_.loaded() ? tok_.eos_id() : mcfg_.eos_token_id;
    std::string raw;
    for (int s = 0; s < max_toks; ++s) {
      const int32_t tid = sample_token_cpu(logits, greedy, rng);
      if (tid == eos_id) break;
      const std::string piece = tok_.loaded() ? tok_.decode_token(tid) : std::to_string(tid);
      if (!raw.empty() && (piece.find('\n') != std::string::npos || piece.find("->") != std::string::npos)) {
        const auto nl = piece.find('\n');
        if (nl != std::string::npos && nl > 0) raw += piece.substr(0, nl);
        break;
      }
      res.token_ids.push_back(tid);
      raw += piece;
      if (raw.find('\n') != std::string::npos && !raw.empty()) break;
      if (s + 1 >= max_toks) break;
      forward_tokens({tid}, seq_len_, logits.data(), nullptr, nullptr, -1, nullptr, nullptr, false);
    }

    if (const auto p_nl = raw.find('\n'); p_nl != std::string::npos) raw.resize(p_nl);
    if (const auto p_ar = raw.find("->"); p_ar != std::string::npos && p_ar > 0) raw.resize(p_ar);
    auto is_trim = [](unsigned char ch) {
      return ch == ' ' || ch == '\t' || ch == '\r' || ch == '"' || ch == '\'' || ch == '`';
    };
    while (!raw.empty() && is_trim(static_cast<unsigned char>(raw.front()))) raw.erase(raw.begin());
    while (!raw.empty() && (is_trim(static_cast<unsigned char>(raw.back())) || raw.back() == '.')) {
      raw.pop_back();
    }
    res.verbalization = std::move(raw);
    res.latency_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    steering_ = specs;
    ctrl_dirty_.store(true, std::memory_order_release);
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    sculpt_locks_ = locks;
    ctrl_dirty_.store(true, std::memory_order_release);
  }

  void set_control_brane(const ControlBraneSpec& spec) override {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    control_brane_ = spec;
    ctrl_dirty_.store(true, std::memory_order_release);
  }

  bool supports_control_brane() const override { return true; }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    BranchSteerResult res;
    res.branch_pos = req.branch_pos;
    std::vector<SculptLockSpec> saved_locks;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      saved_locks = sculpt_locks_;
    }
    struct LockRestoreGuard {
      NemotronCascadeBackend* self;
      std::vector<SculptLockSpec> prev;
      ~LockRestoreGuard() { self->set_sculpt_locks(prev); }
    } restore_guard{this, std::move(saved_locks)};

    set_sculpt_locks(req.pins);
    Prompt p;
    if (!last_run_tokens_.empty()) {
      const int cut = std::clamp(req.branch_pos + 1, 1, static_cast<int>(last_run_tokens_.size()));
      p.token_ids.assign(last_run_tokens_.begin(), last_run_tokens_.begin() + cut);
    } else {
      p.raw_text = "Branch continuation:";
    }
    GenerateParams gp;
    gp.max_new_tokens = std::clamp(req.max_tokens, 1, 256);
    gp.stream_taps = false;
    std::atomic<bool> cancel{false};
    const auto st = generate(
        p, gp,
        [&](const TokenDelta& d) {
          if (d.token_id >= 0) res.token_ids.push_back(d.token_id);
          return true;
        },
        cancel);
    res.text = st.full_text;
    res.reasoning = st.full_reasoning;
    return res;
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    lex_spec_ = spec;
    ctrl_dirty_.store(true, std::memory_order_release);
  }

  void set_tap_streamer(TapStreamer* streamer) override { tap_streamer_ = streamer; }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    const auto t0 = std::chrono::steady_clock::now();
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    reset_states();

    std::vector<int32_t> ids = req.prompt.token_ids;
    if (ids.empty() && tok_.loaded()) ids = tok_.encode(req.prompt.raw_text, true);
    if (ids.empty()) ids.push_back(tok_.bos_id());

    std::vector<int> layers = req.layers;
    if (layers.empty()) {
      for (int l = 0; l < mcfg_.num_layers; ++l) layers.push_back(l);
    }

    std::vector<float> captured;
    forward_tokens(ids, 0, nullptr, &layers, &captured, -1, nullptr, nullptr, false);

    const int T = static_cast<int>(ids.size());
    const int pos_start = std::max(0, T - std::max(1, req.max_positions));
    const int L = static_cast<int>(layers.size());
    const int H = mcfg_.hidden_size;

    LogitLensResult res;
    res.layers = layers;
    for (int l : layers) res.layer_labels.push_back("L" + std::to_string(l));
    for (int t = pos_start; t < T; ++t) {
      res.prompt_token_ids.push_back(ids[t]);
      res.prompt_token_texts.push_back(tok_.loaded() ? tok_.decode_token(ids[t]) : std::to_string(ids[t]));
    }

    auto dec_tok = [this](int32_t id) {
      return tok_.loaded() ? tok_.decode_token(id) : std::to_string(id);
    };

    for (int t = pos_start; t < T; ++t) {
      // Compute final layer probs first for exact KL-to-final
      const float* h_last = captured.data() + (static_cast<std::size_t>(t) * L + (L - 1)) * H;
      const auto final_logits = project_hidden_to_logits(h_last);
      const auto final_probs = softmax_f32(final_logits);

      for (int li = 0; li < L; ++li) {
        const float* h_ptr = captured.data() + (static_cast<std::size_t>(t) * L + li) * H;
        const auto lg = (li == L - 1) ? final_logits : project_hidden_to_logits(h_ptr);
        res.cells.push_back(analyze_logit_lens_cell(layers[li], t - pos_start, lg, final_probs,
                                                    req.top_k, req.track_tokens, dec_tok));
      }
    }
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    if (!loaded_) throw std::runtime_error("Nemotron Cascade 3 is not loaded");
    AB_CUDA_CHECK(cudaSetDevice(device_id_));

    std::vector<int32_t> ids = req.prompt.token_ids;
    if (ids.empty() && tok_.loaded()) ids = tok_.encode(req.prompt.raw_text, true);
    if (ids.empty()) ids.push_back(tok_.bos_id());

    const int T = static_cast<int>(ids.size());
    const int src_l = std::clamp(req.src_layer, 0, mcfg_.num_layers - 1);
    const int dst_l = req.dst_layer < 0 ? (mcfg_.num_layers - 1)
                                        : std::clamp(req.dst_layer, src_l, mcfg_.num_layers - 1);
    const int tok_pos = req.token_pos < 0 ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);
    const int H = mcfg_.hidden_size;

    auto decode_vocab = [this](const std::vector<float>& vec, int k) {
      const auto lg = project_hidden_to_logits(vec.data());
      const auto pr = softmax_f32(lg);
      const auto cell = analyze_logit_lens_cell(
          0, 0, lg, pr, k, {},
          [this](int32_t id) { return tok_.loaded() ? tok_.decode_token(id) : std::to_string(id); });
      return cell.top_k;
    };

    if (req.mode == JacobianMode::RSLensCompare) {
      const auto t0 = std::chrono::steady_clock::now();
      reset_states();
      std::vector<int> cap_l = {src_l};
      std::vector<float> cap;
      forward_tokens(ids, 0, nullptr, &cap_l, &cap, src_l, nullptr, nullptr, false);
      const float* hx = cap.data() + static_cast<std::size_t>(tok_pos) * H;

      JacobianLensResult jr;
      jr.mode = JacobianMode::RSLensCompare;
      jr.src_layer = src_l;
      jr.dst_layer = dst_l;
      jr.token_pos = tok_pos;
      jr.has_rs_pack = rs_lens_.loaded();
      jr.depth_band = RSLensPack::depth_band(src_l, mcfg_.num_layers);

      std::vector<float> r_out(H), s_out(H);
      rs_lens_.apply_r(src_l, std::span<const float>(hx, H), r_out, req.hub_strip,
                       rs_lens_.loaded() ? rs_lens_.final_rms() : 0.0f);
      rs_lens_.apply_s(src_l, std::span<const float>(hx, H), s_out, req.hub_strip, false);
      const auto r_lg = project_hidden_to_logits(r_out.data());
      jr.vocab_skew = RSLensPack::vocab_skew(r_lg);
      jr.r_lens_top = decode_vocab(r_out, req.top_k);
      jr.s_lens_top = decode_vocab(s_out, req.top_k);
      jr.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return jr;
    }

    // Measure baseline L2 norm at src_layer to scale finite-difference epsilon above BF16 ULP noise.
    // A unit perturbation v has coordinate RMS 1/sqrt(H), while BF16 ULP is ~0.0078 * RMS(h).
    // Scaling eps by max(0.05, eps_scale) * ||h||_2 yields ~6+ BF16 ULPs per coordinate while
    // remaining in the local linear regime (5% relative perturbation).
    reset_states();
    std::vector<int> cap_src = {src_l};
    std::vector<float> base_src;
    forward_tokens(ids, 0, nullptr, &cap_src, &base_src, src_l, nullptr, nullptr, false);
    double s2 = 0.0;
    const float* hs = base_src.data() + static_cast<std::size_t>(tok_pos) * H;
    for (int i = 0; i < H; ++i) s2 += static_cast<double>(hs[i]) * hs[i];
    const float norm_h = static_cast<float>(std::sqrt(s2 + 1e-8));
    const float eps = std::max(1e-3f, std::max(0.05f, req.eps_scale) * norm_h);

    ScopedCudaBuf<float> d_dir(static_cast<std::size_t>(H));

    if (req.mode == JacobianMode::ConceptLogit) {
      const auto t0 = std::chrono::steady_clock::now();
      JacobianLensResult jr;
      jr.mode = JacobianMode::ConceptLogit;
      jr.src_layer = src_l;
      jr.dst_layer = dst_l;
      jr.token_pos = tok_pos;
      const auto& probes = req.probe_directions;
      std::vector<float> lp(mcfg_.vocab_size), lm(mcfg_.vocab_size);
      const float inv = 1.0f / (2.0f * eps);
      for (std::size_t pi = 0; pi < probes.size(); ++pi) {
        if (static_cast<int>(probes[pi].direction.size()) != H) continue;
        std::vector<float> u = probes[pi].direction;
        double n2 = 0.0;
        for (float v : u) n2 += static_cast<double>(v) * v;
        const float uinv = static_cast<float>(1.0 / std::max(std::sqrt(n2), 1e-8));
        for (float& v : u) v *= uinv;
        AB_CUDA_CHECK(cudaMemcpy(d_dir, u.data(), H * sizeof(float), cudaMemcpyHostToDevice));

        PatchSpec pp{src_l, tok_pos, d_dir, eps, 1.0f, true};
        PatchSpec pm{src_l, tok_pos, d_dir, -eps, 1.0f, true};
        reset_states();
        forward_tokens(ids, 0, lp.data(), nullptr, nullptr, -1, &pp, nullptr, false);
        reset_states();
        forward_tokens(ids, 0, lm.data(), nullptr, nullptr, -1, &pm, nullptr, false);

        std::vector<float> dlogits(mcfg_.vocab_size);
        double dnorm2 = 0.0;
        for (int v = 0; v < mcfg_.vocab_size; ++v) {
          dlogits[v] = (lp[v] - lm[v]) * inv;
          dnorm2 += static_cast<double>(dlogits[v]) * dlogits[v];
        }
        JacobianSingularMode mode;
        mode.index = static_cast<int>(pi);
        mode.sigma = static_cast<float>(std::sqrt(dnorm2));
        mode.lyapunov = static_cast<float>(std::log(std::max(mode.sigma, 1e-8f)) /
                                           std::max(1, dst_l - src_l));
        const auto cell = analyze_logit_lens_cell(
            dst_l, tok_pos, dlogits, {}, req.top_k, {},
            [this](int32_t id) { return tok_.loaded() ? tok_.decode_token(id) : std::to_string(id); });
        mode.output_vocab = cell.top_k;
        jr.modes.push_back(std::move(mode));

        JacobianLensResult::ConceptSensitivity cs;
        cs.label = probes[pi].label.empty() ? probes[pi].slug : probes[pi].label;
        cs.logit_l2_norm = static_cast<float>(std::sqrt(dnorm2));
        const int kk = std::clamp(req.top_k, 1, std::min(32, mcfg_.vocab_size));
        std::vector<int> idx(mcfg_.vocab_size);
        std::iota(idx.begin(), idx.end(), 0);
        auto dec = [this](int32_t id) { return tok_.loaded() ? tok_.decode_token(id) : std::to_string(id); };
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dlogits[a] > dlogits[b]; });
        for (int i = 0; i < kk; ++i) {
          cs.top_promoted.push_back(LogitLensTokenProb{idx[i], dec(idx[i]), 0.0f, dlogits[idx[i]]});
        }
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dlogits[a] < dlogits[b]; });
        for (int i = 0; i < kk; ++i) {
          cs.top_suppressed.push_back(LogitLensTokenProb{idx[i], dec(idx[i]), 0.0f, dlogits[idx[i]]});
        }
        jr.concept_sensitivities.push_back(std::move(cs));
      }
      jr.max_contraction = jr.modes.empty() ? 0.0f : jr.modes.front().sigma;
      jr.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return jr;
    }

    if (req.mode == JacobianMode::TokenCausal) {
      const auto t0 = std::chrono::steady_clock::now();
      const int max_t = std::min(T, 24);
      const int t_off = T - max_t;
      JacobianLensResult jr;
      jr.mode = JacobianMode::TokenCausal;
      jr.src_layer = src_l;
      jr.dst_layer = dst_l;
      jr.causal_dim = max_t;
      jr.causal_matrix.assign(static_cast<std::size_t>(max_t) * max_t, 0.0f);
      for (int t = t_off; t < T; ++t) {
        jr.token_texts.push_back(tok_.loaded() ? tok_.decode_token(ids[t]) : std::to_string(ids[t]));
      }
      std::vector<int> cap_dst = {dst_l};
      for (int ti = 0; ti < max_t; ++ti) {
        // Perturb along unit-normalized residual at token (t_off + ti)
        const float* h_ti = base_src.data() + static_cast<std::size_t>(t_off + ti) * H;
        std::vector<float> u(h_ti, h_ti + H);
        double n2 = 0.0;
        for (float v : u) n2 += static_cast<double>(v) * v;
        const float inv = static_cast<float>(1.0 / std::max(std::sqrt(n2), 1e-8));
        for (float& v : u) v *= inv;
        AB_CUDA_CHECK(cudaMemcpy(d_dir, u.data(), H * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> y_plus, y_minus;
        PatchSpec pp{src_l, t_off + ti, d_dir, eps, 1.0f, true};
        PatchSpec pm{src_l, t_off + ti, d_dir, -eps, 1.0f, true};
        reset_states();
        forward_tokens(ids, 0, nullptr, &cap_dst, &y_plus, dst_l, &pp, nullptr, false);
        reset_states();
        forward_tokens(ids, 0, nullptr, &cap_dst, &y_minus, dst_l, &pm, nullptr, false);

        for (int to = ti; to < max_t; ++to) {
          double d2 = 0.0;
          const std::size_t off = static_cast<std::size_t>(t_off + to) * H;
          for (int i = 0; i < H; ++i) {
            const double diff = (static_cast<double>(y_plus[off + i]) - y_minus[off + i]) / (2.0 * eps);
            d2 += diff * diff;
          }
          jr.causal_matrix[to * max_t + ti] = static_cast<float>(std::sqrt(d2));
        }
      }
      jr.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return jr;
    }

    // Default: LayerSpectrum via randomized central finite-difference JVPs + cuSOLVER SVD
    std::vector<int> cap_dst = {dst_l};
    auto jvp_fn = [&](const std::vector<float>& v) {
      AB_CUDA_CHECK(cudaMemcpy(d_dir, v.data(), H * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<float> y_plus, y_minus;
      PatchSpec pp{src_l, tok_pos, d_dir, eps, 1.0f, true};
      PatchSpec pm{src_l, tok_pos, d_dir, -eps, 1.0f, true};
      reset_states();
      forward_tokens(ids, 0, nullptr, &cap_dst, &y_plus, dst_l, &pp, nullptr, false);
      reset_states();
      forward_tokens(ids, 0, nullptr, &cap_dst, &y_minus, dst_l, &pm, nullptr, false);

      std::vector<float> out(H);
      const std::size_t off = static_cast<std::size_t>(tok_pos) * H;
      const float inv = 1.0f / (2.0f * eps);
      for (int i = 0; i < H; ++i) out[i] = (y_plus[off + i] - y_minus[off + i]) * inv;
      return out;
    };

    auto jr = solve_jacobian_spectrum_jvp(device_id_, H, src_l, dst_l, tok_pos, req.rank,
                                          req.top_k, jvp_fn, decode_vocab);
    return jr;
  }

  const RSLensPack* rs_lens_pack() const override {
    return rs_lens_.loaded() ? &rs_lens_ : nullptr;
  }

  std::string decode_token_text(int32_t token_id) const override {
    return tok_.loaded() ? tok_.decode_token(token_id) : std::string{};
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    if (!loaded_ || count <= 0) return {};
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    const int H = mcfg_.hidden_size;
    const int V = mcfg_.vocab_size;
    if (vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) return {};
    std::vector<float> out(static_cast<std::size_t>(count) * static_cast<std::size_t>(V));
    for (int i = 0; i < count; ++i) {
      const auto lg = project_hidden_to_logits(vecs_f32.data() + static_cast<std::size_t>(i) * H);
      if (static_cast<int>(lg.size()) >= V) {
        std::copy_n(lg.data(), V, out.data() + static_cast<std::size_t>(i) * V);
      }
    }
    return out;
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    PatchedForwardResult out;
    if (!loaded_ || req.token_ids.empty()) return out;
    AB_CUDA_CHECK(cudaSetDevice(device_id_));

    const int L = mcfg_.num_layers;
    const int H = mcfg_.hidden_size;
    const int V = mcfg_.vocab_size;
    const int T = static_cast<int>(req.token_ids.size());
    const int slot = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int src_l = (req.patch_layer < 0) ? -1 : std::clamp(req.patch_layer, 0, L - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);

    std::vector<float> delta = req.delta_vec;
    float sc = req.scale;
    if (req.directional_ablate && src_l >= 0 && static_cast<int>(delta.size()) == H) {
      reset_states();
      std::vector<int> cap_s = {src_l};
      std::vector<float> base_src;
      forward_tokens(req.token_ids, 0, nullptr, &cap_s, &base_src, src_l, nullptr, nullptr, false);
      if (base_src.size() >= static_cast<std::size_t>(slot + 1) * H) {
        double dot = 0.0;
        for (int i = 0; i < H; ++i) {
          dot += static_cast<double>(base_src[static_cast<std::size_t>(slot) * H + i]) * delta[i];
        }
        sc = (dot > 0.0) ? static_cast<float>(-req.scale * dot) : 0.0f;
      }
    }

    ScopedCudaBuf<float> d_vec;
    PatchSpec ps{};
    const PatchSpec* ps_ptr = nullptr;
    if (src_l >= 0 && static_cast<int>(delta.size()) == H && sc != 0.0f) {
      d_vec.alloc(static_cast<std::size_t>(H));
      AB_CUDA_CHECK(cudaMemcpy(d_vec.get(), delta.data(), static_cast<std::size_t>(H) * sizeof(float),
                               cudaMemcpyHostToDevice));
      ps = PatchSpec{src_l, slot, d_vec.get(), sc, 1.0f, true};
      ps_ptr = &ps;
    }

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, L - 1);
    const bool need_fin_for_lpos = req.return_logits && l_pos != T - 1;
    std::vector<int> fwd_cap = cap_layers;
    int fin_cap_idx = -1;
    if (need_fin_for_lpos) {
      for (int i = 0; i < static_cast<int>(fwd_cap.size()); ++i) {
        if (fwd_cap[static_cast<std::size_t>(i)] == L - 1) fin_cap_idx = i;
      }
      if (fin_cap_idx < 0) {
        fin_cap_idx = static_cast<int>(fwd_cap.size());
        fwd_cap.push_back(L - 1);
      }
    }

    std::vector<float> cap_raw;
    std::vector<float> lg_last;
    if (req.return_logits && l_pos == T - 1) lg_last.resize(static_cast<std::size_t>(V), 0.0f);
    reset_states();
    forward_tokens(req.token_ids, 0, lg_last.empty() ? nullptr : lg_last.data(),
                   fwd_cap.empty() ? nullptr : &fwd_cap,
                   fwd_cap.empty() ? nullptr : &cap_raw, -1, ps_ptr, nullptr, false);
    d_vec.reset();

    out.supported = true;
    out.hidden_dim = H;
    out.vocab_size = V;
    out.num_tokens = T;
    out.captured_layers = cap_layers;
    // `forward_tokens` captures [T, fwd_cap.size(), H]; transpose to [cap_layers.size(), T, H].
    const int n_fwd = static_cast<int>(fwd_cap.size());
    out.captured_residuals.resize(cap_layers.size() * static_cast<std::size_t>(T) * H, 0.0f);
    if (n_fwd > 0 && cap_raw.size() >= static_cast<std::size_t>(T) * n_fwd * H) {
      for (int ci = 0; ci < static_cast<int>(cap_layers.size()); ++ci) {
        for (int t = 0; t < T; ++t) {
          const float* src =
              cap_raw.data() + (static_cast<std::size_t>(t) * n_fwd + ci) * H;
          float* dst =
              out.captured_residuals.data() + (static_cast<std::size_t>(ci) * T + t) * H;
          std::memcpy(dst, src, static_cast<std::size_t>(H) * sizeof(float));
        }
      }
    }
    if (req.return_logits) {
      if (l_pos == T - 1 && !lg_last.empty()) {
        out.logits = std::move(lg_last);
      } else if (fin_cap_idx >= 0 &&
                 cap_raw.size() >= static_cast<std::size_t>(l_pos + 1) * n_fwd * H) {
        const float* h_ptr =
            cap_raw.data() + (static_cast<std::size_t>(l_pos) * n_fwd + fin_cap_idx) * H;
        out.logits = project_hidden_to_logits(h_ptr);
      }
    }
    return out;
  }

 private:
  struct PatchSpec {
    int layer = 0;
    int tok_slot = 0;
    const float* d_vec = nullptr;
    float scale_or_eps = 1.0f;
    float blend = 1.0f;
    bool is_jvp_additive = false;
  };

  struct ActiveInterventionGpu {
    float* d_dir = nullptr;
    float strength = 0.0f;
    int layer_start = 0;
    int layer_end = 0;
    bool rms_matched = true;
    bool directional_ablate = false;
  };

  struct ActiveControlBraneLayerGpu {
    int layer = -1;
    int rank = 0;
    bool nonlinear = false;
    float scale = 0.0f;
    float max_rms_ratio = 0.25f;
    float gate_b = 0.0f;
    float* d_mu = nullptr;
    float* d_A = nullptr;
    float* d_c = nullptr;
    float* d_B_T = nullptr;
    float* d_bias = nullptr;
    float* d_gate_w = nullptr;
  };

  std::vector<int> default_taps() const {
    const int L = mcfg_.num_layers;
    if (L >= 52) return {5, 12, 19, 26, 33, 42, 47, 51};
    std::vector<int> out;
    const int n = std::min(4, L);
    for (int i = 0; i < n; ++i) out.push_back((i + 1) * L / n - 1);
    return out;
  }

  void free_steering_gpu() {
    for (auto& iv : active_ivs_) {
      if (iv.d_dir) cudaFree(iv.d_dir);
    }
    active_ivs_.clear();
    for (auto& cb : active_cb_layers_) {
      if (cb.d_mu) cudaFree(cb.d_mu);
      if (cb.d_A) cudaFree(cb.d_A);
      if (cb.d_c) cudaFree(cb.d_c);
      if (cb.d_B_T) cudaFree(cb.d_B_T);
      if (cb.d_bias) cudaFree(cb.d_bias);
      if (cb.d_gate_w) cudaFree(cb.d_gate_w);
    }
    active_cb_layers_.clear();
  }

  void sync_controls_if_dirty() {
    if (!loaded_ || !ctrl_dirty_.exchange(false, std::memory_order_acq_rel)) return;
    std::vector<SteeringSpec> steer_copy;
    std::vector<SculptLockSpec> locks_copy;
    ControlBraneSpec cb_copy;
    LexotomySpec lex_copy;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      steer_copy = steering_;
      locks_copy = sculpt_locks_;
      cb_copy = control_brane_;
      lex_copy = lex_spec_;
    }
    AB_CUDA_CHECK(cudaSetDevice(device_id_));
    if (stream_) AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
    free_steering_gpu();
    const int H = mcfg_.hidden_size;
    auto push_one = [&](const std::vector<float>& dir, float strength, int ls, int le,
                        bool rms_m, bool ablate) {
      if (dir.size() != static_cast<std::size_t>(H) || std::fabs(strength) < 1e-6f) return;
      ActiveInterventionGpu iv;
      AB_CUDA_CHECK(cudaMalloc(&iv.d_dir, H * sizeof(float)));
      try {
        AB_CUDA_CHECK(cudaMemcpy(iv.d_dir, dir.data(), H * sizeof(float), cudaMemcpyHostToDevice));
      } catch (...) {
        cudaFree(iv.d_dir);
        throw;
      }
      iv.strength = strength;
      iv.layer_start = std::max(0, ls);
      iv.layer_end = le < 0 ? (mcfg_.num_layers - 1) : std::min(le, mcfg_.num_layers - 1);
      iv.rms_matched = rms_m;
      iv.directional_ablate = ablate;
      active_ivs_.push_back(iv);
    };
    for (const auto& s : steer_copy) {
      push_one(s.direction, s.strength, s.layer_start, s.layer_end, s.rms_distributed,
               s.directional_ablate);
    }
    for (const auto& s : locks_copy) {
      push_one(s.direction, s.strength, s.layer_start, s.layer_end, true, s.directional_ablate);
    }
    auto upload_vec = [](const std::vector<float>& v) -> float* {
      if (v.empty()) return nullptr;
      float* p = nullptr;
      AB_CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(float)));
      AB_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
      return p;
    };
    if (std::fabs(cb_copy.scale) >= 1e-6f) {
      for (const auto& lspec : cb_copy.layers) {
        if (lspec.layer < 0 || lspec.layer >= mcfg_.num_layers) continue;
        const float eff_scale = cb_copy.scale * lspec.layer_scale;
        if (std::fabs(eff_scale) < 1e-6f) continue;
        const int R = std::clamp(lspec.rank, 0, 64);
        const bool has_ab = (R > 0 && lspec.A.size() == static_cast<std::size_t>(R) * H &&
                             lspec.B_T.size() == static_cast<std::size_t>(R) * H);
        const bool has_bias = (lspec.bias.size() == static_cast<std::size_t>(H));
        if (!has_ab && !has_bias) continue;
        ActiveControlBraneLayerGpu gpu;
        gpu.layer = lspec.layer;
        gpu.rank = has_ab ? R : 0;
        gpu.nonlinear = lspec.nonlinear;
        gpu.scale = eff_scale;
        gpu.max_rms_ratio = lspec.max_rms_ratio;
        gpu.gate_b = lspec.gate_b;
        if (lspec.mu.size() == static_cast<std::size_t>(H)) gpu.d_mu = upload_vec(lspec.mu);
        if (has_ab) {
          gpu.d_A = upload_vec(lspec.A);
          gpu.d_B_T = upload_vec(lspec.B_T);
          if (lspec.c.size() == static_cast<std::size_t>(R)) gpu.d_c = upload_vec(lspec.c);
        }
        if (has_bias) gpu.d_bias = upload_vec(lspec.bias);
        if (lspec.has_gate && lspec.gate_w.size() == static_cast<std::size_t>(H)) {
          gpu.d_gate_w = upload_vec(lspec.gate_w);
        }
        active_cb_layers_.push_back(gpu);
      }
    }
    if (d_lex_ids_) { cudaFree(d_lex_ids_); d_lex_ids_ = nullptr; }
    if (d_lex_biases_) { cudaFree(d_lex_biases_); d_lex_biases_ = nullptr; }
    lex_count_ = static_cast<int>(std::min(lex_copy.token_ids.size(), lex_copy.biases.size()));
    if (lex_count_ > 0) {
      AB_CUDA_CHECK(cudaMalloc(&d_lex_ids_, lex_count_ * sizeof(int32_t)));
      AB_CUDA_CHECK(cudaMalloc(&d_lex_biases_, lex_count_ * sizeof(float)));
      AB_CUDA_CHECK(cudaMemcpy(d_lex_ids_, lex_copy.token_ids.data(), lex_count_ * sizeof(int32_t),
                               cudaMemcpyHostToDevice));
      AB_CUDA_CHECK(cudaMemcpy(d_lex_biases_, lex_copy.biases.data(), lex_count_ * sizeof(float),
                               cudaMemcpyHostToDevice));
    }
  }

  void reset_states() {
    if (!loaded_ && d_ssm_states_.empty()) return;
    const int inter_dim = mcfg_.mamba_num_heads * mcfg_.mamba_head_dim;
    const int conv_dim = inter_dim + 2 * mcfg_.n_groups * mcfg_.ssm_state_size;
    const std::size_t ssm_bytes =
        static_cast<std::size_t>(mcfg_.mamba_num_heads) * mcfg_.mamba_head_dim *
        mcfg_.ssm_state_size * sizeof(float);
    const std::size_t conv_bytes =
        static_cast<std::size_t>(conv_dim) * mcfg_.conv_kernel * sizeof(float);
    for (int i = 0; i < num_mamba_; ++i) {
      AB_CUDA_CHECK(cudaMemsetAsync(d_ssm_states_[i], 0, ssm_bytes, stream_));
      AB_CUDA_CHECK(cudaMemsetAsync(d_conv_states_[i], 0, conv_bytes, stream_));
    }
    for (auto& skv : selective_kv_) {
      skv.reset(stream_);
    }
    seq_len_ = 0;
  }

  std::vector<float> project_hidden_to_logits(const float* h_f32) {
    const int H = mcfg_.hidden_size;
    const int V = mcfg_.vocab_size;
    std::vector<__nv_bfloat16> h_bf16(H);
    for (int i = 0; i < H; ++i) h_bf16[i] = __float2bfloat16(h_f32[i]);

    ScopedCudaBuf<__nv_bfloat16> d_h(static_cast<std::size_t>(H));
    ScopedCudaBuf<__nv_bfloat16> d_hn(static_cast<std::size_t>(H));
    ScopedCudaBuf<__nv_bfloat16> d_lg(static_cast<std::size_t>(V));
    AB_CUDA_CHECK(cudaMemcpyAsync(d_h.get(), h_bf16.data(), H * 2, cudaMemcpyHostToDevice, stream_));
    kernels::rmsnorm_bf16(d_h.get(), d_norm_f_, d_hn.get(), 1, H, mcfg_.norm_eps, stream_);
    kernels::bf16_linear(cublas_, d_hn.get(), d_lm_head_, d_lg.get(), 1, V, H, stream_, false);
    std::vector<__nv_bfloat16> lg_bf16(V);
    AB_CUDA_CHECK(cudaMemcpyAsync(lg_bf16.data(), d_lg.get(), V * 2, cudaMemcpyDeviceToHost, stream_));
    AB_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<float> out(V);
    for (int i = 0; i < V; ++i) out[i] = __bfloat162float(lg_bf16[i]);
    return out;
  }

  void forward_tokens(const std::vector<int32_t>& tokens, int pos0, float* host_last_logits,
                      const std::vector<int>* capture_layers, std::vector<float>* captured_out,
                      int stop_after_layer, const PatchSpec* patch,
                      const std::vector<float>* /*unused*/, bool emit_taps,
                      TapPhase tap_phase = TapPhase::Prefill, uint32_t tap_meta = 0,
                      const TapLogitStats* tap_logits = nullptr) {
    sync_controls_if_dirty();
    if (tokens.empty()) return;
    const int max_allowed = std::max(0, max_ctx_ - pos0);
    if (max_allowed <= 0) {
      throw std::runtime_error("Nemotron Cascade context window exceeded (pos=" +
                               std::to_string(pos0) + ", max_ctx=" + std::to_string(max_ctx_) + ")");
    }
    const int T = std::min<int>(static_cast<int>(tokens.size()), max_allowed);
    const int H = mcfg_.hidden_size;
    const int inter_mamba = mcfg_.mamba_num_heads * mcfg_.mamba_head_dim;
    const int conv_dim = inter_mamba + 2 * mcfg_.n_groups * mcfg_.ssm_state_size;
    const int proj_mamba = inter_mamba + conv_dim + mcfg_.mamba_num_heads;
    const int q_dim = mcfg_.num_attention_heads * mcfg_.head_dim;
    const int kv_dim = mcfg_.num_key_value_heads * mcfg_.head_dim;
    const int moe_inter = mcfg_.moe_intermediate_size;
    const int sh_inter = mcfg_.moe_shared_intermediate_size;
    const int top_k = mcfg_.num_experts_per_tok;

    // Persistent scratch + pinned host staging eliminates 17x cudaMalloc/cudaFree & pageable DMA per decode token!
    fwd_scratch_.ensure(T, H, proj_mamba, conv_dim, inter_mamba, q_dim, kv_dim,
                        std::max(sh_inter, mcfg_.dense_intermediate_size), moe_inter, top_k,
                        mcfg_.vocab_size, use_nvfp4_experts_);

    // 1. Gather embeddings into pinned host staging -> async upload BF16 [T, H]
    for (int t = 0; t < T; ++t) {
      const int32_t tid = std::clamp(tokens[t], 0, mcfg_.vocab_size - 1);
      std::memcpy(fwd_scratch_.h_emb + static_cast<std::size_t>(t) * H,
                  embed_host_.data() + static_cast<std::size_t>(tid) * H, H * 2);
    }

    auto& d_h = fwd_scratch_.d_h;
    auto& d_norm = fwd_scratch_.d_norm;
    auto& d_delta = fwd_scratch_.d_delta;
    auto& d_in_proj = fwd_scratch_.d_in_proj;
    auto& d_xbc = fwd_scratch_.d_xbc;
    auto& d_mamba_y = fwd_scratch_.d_mamba_y;
    auto& d_q = fwd_scratch_.d_q;
    auto& d_k = fwd_scratch_.d_k;
    auto& d_v = fwd_scratch_.d_v;
    auto& d_ao = fwd_scratch_.d_ao;
    auto& d_sh_mid = fwd_scratch_.d_sh_mid;
    auto& d_exp_mid = fwd_scratch_.d_exp_mid;
    auto& d_exp_out = fwd_scratch_.d_exp_out;
    auto& d_topk_ids = fwd_scratch_.d_topk_ids;
    auto& d_topk_w = fwd_scratch_.d_topk_w;

    AB_CUDA_CHECK(cudaMemcpyAsync(d_h, fwd_scratch_.h_emb, static_cast<std::size_t>(T) * H * 2,
                                  cudaMemcpyHostToDevice, stream_));

    const int L_cap = capture_layers ? static_cast<int>(capture_layers->size()) : 0;
    if (capture_layers && captured_out) {
      captured_out->assign(static_cast<std::size_t>(T) * L_cap * H, 0.0f);
    }

    const auto tap_ls = default_taps();
    std::vector<float> live_taps_buf;
    if (emit_taps && tap_streamer_) {
      live_taps_buf.assign(tap_ls.size() * H, 0.0f);
    }

    kernels::Mamba2Params mp;
    mp.num_heads = mcfg_.mamba_num_heads;
    mp.head_dim = mcfg_.mamba_head_dim;
    mp.state_size = mcfg_.ssm_state_size;
    mp.n_groups = mcfg_.n_groups;
    mp.conv_kernel = mcfg_.conv_kernel;
    mp.time_step_floor = mcfg_.time_step_floor;
    mp.norm_eps = mcfg_.norm_eps;

    const int last_l = stop_after_layer >= 0 ? std::min(stop_after_layer, mcfg_.num_layers - 1)
                                             : (mcfg_.num_layers - 1);

    for (int l = 0; l <= last_l; ++l) {
      const auto& lw = layers_[l];
      kernels::rmsnorm_bf16(d_h, lw.norm_w, d_norm, T, H, mcfg_.norm_eps, stream_);

      if (lw.kind == CascadeBlockKind::Mamba) {
        kernels::bf16_linear(cublas_, d_norm, lw.in_proj, d_in_proj, T, proj_mamba, H, stream_);
        kernels::mamba2_conv1d_silu_bf16(
            d_in_proj, lw.conv_w, lw.conv_b, d_conv_states_[lw.mamba_slot], d_xbc,
            T, inter_mamba, conv_dim, mcfg_.mamba_num_heads, mcfg_.conv_kernel, stream_);
        kernels::mamba2_ssd_and_gated_norm_bf16(
            d_in_proj, d_xbc, lw.A_log, lw.D_skip, lw.dt_bias, lw.mamba_norm_w,
            d_ssm_states_[lw.mamba_slot], d_mamba_y, T, mp, stream_);
        kernels::bf16_linear(cublas_, d_mamba_y, lw.out_proj, d_delta, T, H, inter_mamba, stream_);
      } else if (lw.kind == CascadeBlockKind::Attention) {
        kernels::bf16_linear(cublas_, d_norm, lw.q_proj, d_q, T, q_dim, H, stream_);
        kernels::bf16_linear(cublas_, d_norm, lw.k_proj, d_k, T, kv_dim, H, stream_);
        kernels::bf16_linear(cublas_, d_norm, lw.v_proj, d_v, T, kv_dim, H, stream_);
        if (use_selective_kv_) {
          selective_kv_[static_cast<std::size_t>(lw.attn_slot)].append_and_attend(
              d_q, d_k, d_v, d_ao, T, pos0, stream_);
        } else if (use_fp8_kv_) {
          kernels::nope_kv_append_fp8(d_k, d_v, d_k_cache_fp8_[lw.attn_slot],
                                      d_v_cache_fp8_[lw.attn_slot], d_k_scales_[lw.attn_slot],
                                      d_v_scales_[lw.attn_slot], T, pos0, max_ctx_,
                                      mcfg_.num_key_value_heads, mcfg_.head_dim, stream_);
          kernels::nope_gqa_attn_fp8(d_q, d_k_cache_fp8_[lw.attn_slot],
                                     d_v_cache_fp8_[lw.attn_slot], d_k_scales_[lw.attn_slot],
                                     d_v_scales_[lw.attn_slot], d_ao, T, pos0, max_ctx_,
                                     mcfg_.num_attention_heads, mcfg_.num_key_value_heads,
                                     mcfg_.head_dim, stream_);
        } else {
          kernels::nope_kv_append_bf16(d_k, d_v, d_k_cache_bf16_[lw.attn_slot],
                                       d_v_cache_bf16_[lw.attn_slot], T, pos0, max_ctx_,
                                       mcfg_.num_key_value_heads, mcfg_.head_dim, stream_);
          kernels::nope_gqa_attn_bf16(d_q, d_k_cache_bf16_[lw.attn_slot],
                                      d_v_cache_bf16_[lw.attn_slot], d_ao, T, pos0, max_ctx_,
                                      mcfg_.num_attention_heads, mcfg_.num_key_value_heads,
                                      mcfg_.head_dim, stream_);
        }
        kernels::bf16_linear(cublas_, d_ao, lw.o_proj, d_delta, T, H, q_dim, stream_);
      } else if (lw.kind == CascadeBlockKind::Moe) {
        // Shared expert (ReLU²) -> d_delta
        kernels::bf16_linear(cublas_, d_norm, lw.shared_up, d_sh_mid, T, sh_inter, H, stream_);
        kernels::relu2_bf16(d_sh_mid, static_cast<int64_t>(T) * sh_inter, stream_);
        kernels::bf16_linear(cublas_, d_sh_mid, lw.shared_down, d_delta, T, H, sh_inter, stream_);

        // Top-6 sigmoid + e_score_correction_bias routing
        kernels::nemotron_moe_route_f32(
            d_norm, lw.router_w, lw.router_bias, d_topk_ids, d_topk_w, T, H,
            mcfg_.n_routed_experts, top_k, mcfg_.norm_topk_prob, mcfg_.routed_scaling_factor,
            stream_);

        std::vector<int32_t> h_ids(static_cast<std::size_t>(T) * top_k);
        std::vector<float> h_ws(static_cast<std::size_t>(T) * top_k);
        AB_CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), d_topk_ids, h_ids.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        AB_CUDA_CHECK(cudaMemcpyAsync(h_ws.data(), d_topk_w, h_ws.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
        AB_CUDA_CHECK(cudaStreamSynchronize(stream_));

        for (int t = 0; t < T; ++t) {
          const __nv_bfloat16* x_t = d_norm + static_cast<int64_t>(t) * H;
          __nv_bfloat16* out_t = d_delta + static_cast<int64_t>(t) * H;
          for (int k = 0; k < top_k; ++k) {
            const int eid = h_ids[t * top_k + k];
            const float ew = h_ws[t * top_k + k];
            if (use_nvfp4_experts_) {
              const auto& eu = lw.experts_up_fp4[eid];
              const auto& ed = lw.experts_down_fp4[eid];
              const uint8_t* up_p = eu.packed;
              const uint8_t* up_s = eu.scales;
              if (!eu.on_gpu) {
                AB_CUDA_CHECK(cudaMemcpyAsync(d_fp4_stage_packed_, eu.host_packed, eu.packed_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                AB_CUDA_CHECK(cudaMemcpyAsync(d_fp4_stage_scales_, eu.host_scales, eu.scales_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                up_p = d_fp4_stage_packed_;
                up_s = d_fp4_stage_scales_;
              }
              kernels::nvfp4_linear_bf16(cublas_, x_t, up_p, up_s, eu.scale_2,
                                         d_exp_mid, 1, moe_inter, H, nullptr, stream_);
              kernels::relu2_bf16(d_exp_mid, moe_inter, stream_);
              const uint8_t* dn_p = ed.packed;
              const uint8_t* dn_s = ed.scales;
              if (!ed.on_gpu) {
                AB_CUDA_CHECK(cudaMemcpyAsync(d_fp4_stage_packed_, ed.host_packed, ed.packed_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                AB_CUDA_CHECK(cudaMemcpyAsync(d_fp4_stage_scales_, ed.host_scales, ed.scales_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                dn_p = d_fp4_stage_packed_;
                dn_s = d_fp4_stage_scales_;
              }
              kernels::nvfp4_linear_bf16(cublas_, d_exp_mid, dn_p, dn_s, ed.scale_2,
                                         d_exp_out, 1, H, moe_inter, nullptr, stream_);
            } else if (!lw.experts_up_bf16.empty()) {
              kernels::bf16_linear(cublas_, x_t, lw.experts_up_bf16[eid], d_exp_mid, 1, moe_inter,
                                   H, stream_);
              kernels::relu2_bf16(d_exp_mid, moe_inter, stream_);
              kernels::bf16_linear(cublas_, d_exp_mid, lw.experts_down_bf16[eid], d_exp_out, 1, H,
                                   moe_inter, stream_);
            } else {
              auto hu = expert_cache_.fetch(static_cast<uint32_t>(l * 2), static_cast<uint32_t>(eid),
                                            stream_);
              auto hd = expert_cache_.fetch(static_cast<uint32_t>(l * 2 + 1),
                                            static_cast<uint32_t>(eid), stream_);
              kernels::bf16_linear(cublas_, x_t, static_cast<const __nv_bfloat16*>(hu.device_ptr),
                                   d_exp_mid, 1, moe_inter, H, stream_);
              kernels::relu2_bf16(d_exp_mid, moe_inter, stream_);
              kernels::bf16_linear(cublas_, d_exp_mid,
                                   static_cast<const __nv_bfloat16*>(hd.device_ptr), d_exp_out, 1,
                                   H, moe_inter, stream_);
            }
            kernels::weighted_add_bf16(out_t, d_exp_out, ew, H, stream_);
          }
        }
      } else {
        kernels::bf16_linear(cublas_, d_norm, lw.shared_up, d_sh_mid, T, mcfg_.dense_intermediate_size,
                             H, stream_);
        kernels::relu2_bf16(d_sh_mid, static_cast<int64_t>(T) * mcfg_.dense_intermediate_size, stream_);
        kernels::bf16_linear(cublas_, d_sh_mid, lw.shared_down, d_delta, T, H,
                             mcfg_.dense_intermediate_size, stream_);
      }

      kernels::residual_add_bf16(d_h, d_delta, static_cast<int64_t>(T) * H, stream_);

      // Apply live steering & Xenobrane-ported sculpt locks (0% overhead when inactive)
      for (const auto& iv : active_ivs_) {
        if (l >= iv.layer_start && l <= iv.layer_end) {
          if (iv.directional_ablate) {
            kernels::ablate_resid_dir_bf16(d_h, iv.d_dir, iv.strength, T, H, stream_);
          } else {
            kernels::steer_resid_bf16(d_h, iv.d_dir, iv.strength, iv.rms_matched, T, H, stream_);
          }
        }
      }

      // Apply live state-dependent Control-Brane dynamical operator (0% overhead when inactive)
      for (const auto& cb : active_cb_layers_) {
        if (cb.layer == l) {
          kernels::control_brane_apply_bf16(d_h, T, H, cb.rank, cb.nonlinear, cb.d_mu, cb.d_A,
                                            cb.d_c, cb.d_B_T, cb.d_bias, cb.d_gate_w, cb.gate_b,
                                            cb.scale, cb.max_rms_ratio, stream_);
        }
      }

      // Optional SelfIE patch or central finite-difference JVP perturbation
      if (patch && patch->layer == l) {
        if (patch->is_jvp_additive) {
          kernels::jvp_perturb_bf16(d_h, patch->tok_slot, patch->d_vec, patch->scale_or_eps, H,
                                    stream_);
        } else {
          kernels::patch_resid_rms_matched_bf16(d_h, patch->tok_slot, patch->d_vec,
                                                patch->scale_or_eps, patch->blend, H, stream_);
        }
      }

      // Capture requested layers for Autobrane / Logit Lens / Jacobian Lens
      if (capture_layers && captured_out) {
        for (int ci = 0; ci < L_cap; ++ci) {
          if ((*capture_layers)[ci] == l) {
            std::vector<__nv_bfloat16> snap(static_cast<std::size_t>(T) * H);
            AB_CUDA_CHECK(cudaMemcpyAsync(snap.data(), d_h, snap.size() * 2,
                                          cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int t = 0; t < T; ++t) {
              float* dst = captured_out->data() + (static_cast<std::size_t>(t) * L_cap + ci) * H;
              for (int i = 0; i < H; ++i) dst[i] = __bfloat162float(snap[static_cast<std::size_t>(t) * H + i]);
            }
          }
        }
      }

      // Capture live ITAP taps on last token
      if (emit_taps && tap_streamer_) {
        for (std::size_t ti = 0; ti < tap_ls.size(); ++ti) {
          if (tap_ls[ti] == l) {
            std::vector<__nv_bfloat16> row(H);
            AB_CUDA_CHECK(cudaMemcpyAsync(row.data(), d_h + static_cast<int64_t>(T - 1) * H, H * 2,
                                          cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int i = 0; i < H; ++i) live_taps_buf[ti * H + i] = __bfloat162float(row[i]);
          }
        }
      }
    }

    if (host_last_logits) {
      kernels::rmsnorm_bf16(d_h + static_cast<int64_t>(T - 1) * H, d_norm_f_, d_norm, 1, H,
                            mcfg_.norm_eps, stream_);
      kernels::bf16_linear(cublas_, d_norm, d_lm_head_, fwd_scratch_.d_lg_bf16.get(), 1, mcfg_.vocab_size, H, stream_);

      AB_CUDA_CHECK(cudaMemcpyAsync(fwd_scratch_.h_lg, fwd_scratch_.d_lg_bf16.get(), mcfg_.vocab_size * 2,
                                    cudaMemcpyDeviceToHost, stream_));
      AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
      for (int i = 0; i < mcfg_.vocab_size; ++i) host_last_logits[i] = __bfloat162float(fwd_scratch_.h_lg[i]);
      if (lex_count_ > 0) {
        AB_CUDA_CHECK(cudaMemcpyAsync(fwd_scratch_.d_lg_f32.get(), host_last_logits,
                                      mcfg_.vocab_size * sizeof(float), cudaMemcpyHostToDevice, stream_));
        kernels::apply_lexotomy_f32(fwd_scratch_.d_lg_f32.get(), d_lex_ids_, d_lex_biases_, lex_count_,
                                    mcfg_.vocab_size, stream_);
        AB_CUDA_CHECK(cudaMemcpyAsync(host_last_logits, fwd_scratch_.d_lg_f32.get(),
                                      mcfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
      }
    }

    if (emit_taps && tap_streamer_) {
      tap_streamer_->emit_host_f32(live_taps_buf, tap_phase, tokens[T - 1], pos0 + T - 1,
                                   0, 0, tap_meta, tap_logits);
      tap_streamer_->emit_tokens(tap_phase, pos0, std::span<const int32_t>(tokens.data(), T));
    }

    AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
    seq_len_ = pos0 + T;
  }

  ResidualBatch extract_residuals_layer_major(
      const ResidualExtractReq& req, const std::vector<int>& layers, ResidualBatch out) {
    const auto t_start = std::chrono::steady_clock::now();
    const int H = mcfg_.hidden_size;
    const int L_cap = static_cast<int>(layers.size());
    const int inter_mamba = mcfg_.mamba_num_heads * mcfg_.mamba_head_dim;
    const int conv_dim = inter_mamba + 2 * mcfg_.n_groups * mcfg_.ssm_state_size;
    const int proj_mamba = inter_mamba + conv_dim + mcfg_.mamba_num_heads;
    const int q_dim = mcfg_.num_attention_heads * mcfg_.head_dim;
    const int kv_dim = mcfg_.num_key_value_heads * mcfg_.head_dim;
    const int moe_inter = mcfg_.moe_intermediate_size;
    const int sh_inter = mcfg_.moe_shared_intermediate_size;
    const int top_k = mcfg_.num_experts_per_tok;
    const int E = mcfg_.n_routed_experts;
    const std::size_t ssm_bytes =
        static_cast<std::size_t>(mcfg_.mamba_num_heads) * mcfg_.mamba_head_dim *
        mcfg_.ssm_state_size * sizeof(float);
    const std::size_t conv_bytes =
        static_cast<std::size_t>(conv_dim) * mcfg_.conv_kernel * sizeof(float);

    int last_l = 0;
    for (int l : layers) last_l = std::max(last_l, l);
    const int layers_to_run = last_l + 1;

    const std::size_t N_prompts = req.prompts.size();
    std::vector<std::vector<int32_t>> encoded(N_prompts);
    int max_p_len = 1;
    out.item_token_counts.resize(N_prompts, 0);
    for (std::size_t i = 0; i < N_prompts; ++i) {
      encoded[i] = tok_.loaded() ? tok_.encode(req.prompts[i], true) : std::vector<int32_t>{1};
      if (encoded[i].empty()) encoded[i].push_back(1);
      if (static_cast<int>(encoded[i].size()) > max_ctx_) {
        encoded[i].resize(static_cast<std::size_t>(max_ctx_));
      }
      max_p_len = std::max(max_p_len, static_cast<int>(encoded[i].size()));
      out.item_token_counts[i] =
          (req.pool == "last") ? 1 : static_cast<int>(encoded[i].size());
    }
    out.num_items = static_cast<int>(N_prompts);
    out.data.assign(N_prompts * static_cast<std::size_t>(L_cap) * static_cast<std::size_t>(H), 0.0f);

    // Partition into super-batches of <= 49,152 tokens (~1.0 GiB host RAM peak).
    constexpr std::size_t kMaxSbTokens = 49152ULL;
    constexpr int kChunk = 512;
    const int scratch_T = std::max(kChunk, max_p_len);

    std::vector<std::pair<std::size_t, std::size_t>> super_batches;
    {
      std::size_t s0 = 0;
      while (s0 < N_prompts) {
        std::size_t s1 = s0;
        std::size_t toks = 0;
        while (s1 < N_prompts) {
          const std::size_t tlen = encoded[s1].size();
          if (s1 > s0 && toks + tlen > kMaxSbTokens) break;
          toks += tlen;
          ++s1;
        }
        super_batches.emplace_back(s0, s1);
        s0 = s1;
      }
    }

    // RAII GPU + pinned host staging buffers (allocated ONCE for the whole extraction!).
    struct BatchScratch {
      NemotronCascadeBackend* self = nullptr;
      __nv_bfloat16 *d_h = nullptr, *d_norm = nullptr, *d_delta = nullptr;
      __nv_bfloat16 *d_in_proj = nullptr, *d_xbc = nullptr, *d_mamba_y = nullptr;
      __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr;
      __nv_bfloat16 *d_sh_mid = nullptr, *d_exp_mid = nullptr, *d_exp_out = nullptr;
      __nv_bfloat16* d_deq_scratch = nullptr;
      uint8_t* d_fp4_down_packed = nullptr;
      uint8_t* d_fp4_down_scales = nullptr;
      int32_t* d_topk_ids = nullptr;
      float* d_topk_w = nullptr;
      uint16_t* h_stage_x = nullptr;
      uint16_t* h_stage_out = nullptr;

      ~BatchScratch() {
        if (self) {
          cudaSetDevice(self->device_id_);
          if (self->stream_) cudaStreamSynchronize(self->stream_);
        }
        if (d_fp4_down_scales) cudaFree(d_fp4_down_scales);
        if (d_fp4_down_packed) cudaFree(d_fp4_down_packed);
        if (d_deq_scratch) cudaFree(d_deq_scratch);
        if (d_topk_w) cudaFree(d_topk_w);
        if (d_topk_ids) cudaFree(d_topk_ids);
        if (d_exp_out) cudaFree(d_exp_out);
        if (d_exp_mid) cudaFree(d_exp_mid);
        if (d_sh_mid) cudaFree(d_sh_mid);
        if (d_ao) cudaFree(d_ao);
        if (d_v) cudaFree(d_v);
        if (d_k) cudaFree(d_k);
        if (d_q) cudaFree(d_q);
        if (d_mamba_y) cudaFree(d_mamba_y);
        if (d_xbc) cudaFree(d_xbc);
        if (d_in_proj) cudaFree(d_in_proj);
        if (d_delta) cudaFree(d_delta);
        if (d_norm) cudaFree(d_norm);
        if (d_h) cudaFree(d_h);
        if (h_stage_out) cudaFreeHost(h_stage_out);
        if (h_stage_x) cudaFreeHost(h_stage_x);
        if (self) {
          try { self->reset_states(); } catch (...) {}
        }
      }
    } sc;
    sc.self = this;

    AB_CUDA_CHECK(cudaMalloc(&sc.d_h, static_cast<std::size_t>(scratch_T) * H * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_norm, static_cast<std::size_t>(scratch_T) * H * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_delta, static_cast<std::size_t>(scratch_T) * H * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_in_proj, static_cast<std::size_t>(scratch_T) * proj_mamba * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_xbc, static_cast<std::size_t>(scratch_T) * conv_dim * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_mamba_y, static_cast<std::size_t>(scratch_T) * inter_mamba * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_q, static_cast<std::size_t>(scratch_T) * q_dim * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_k, static_cast<std::size_t>(scratch_T) * kv_dim * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_v, static_cast<std::size_t>(scratch_T) * kv_dim * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_ao, static_cast<std::size_t>(scratch_T) * q_dim * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_sh_mid,
                             static_cast<std::size_t>(scratch_T) *
                                 std::max(sh_inter, mcfg_.dense_intermediate_size) * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_exp_mid, static_cast<std::size_t>(kChunk) * moe_inter * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_exp_out, static_cast<std::size_t>(kChunk) * H * 2));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_topk_ids, static_cast<std::size_t>(kChunk) * top_k * sizeof(int32_t)));
    AB_CUDA_CHECK(cudaMalloc(&sc.d_topk_w, static_cast<std::size_t>(kChunk) * top_k * sizeof(float)));
    if (use_nvfp4_experts_) {
      AB_CUDA_CHECK(cudaMalloc(&sc.d_deq_scratch, static_cast<std::size_t>(H) * moe_inter * 2));
      const std::size_t fp4_p_bytes = static_cast<std::size_t>(H) * moe_inter / 2;
      const std::size_t fp4_s_bytes = static_cast<std::size_t>(H) * moe_inter / 16;
      AB_CUDA_CHECK(cudaMalloc(&sc.d_fp4_down_packed, fp4_p_bytes));
      AB_CUDA_CHECK(cudaMalloc(&sc.d_fp4_down_scales, fp4_s_bytes));
    }
    AB_CUDA_CHECK(cudaHostAlloc(&sc.h_stage_x, static_cast<std::size_t>(scratch_T) * H * 2,
                                cudaHostAllocDefault));
    AB_CUDA_CHECK(cudaHostAlloc(&sc.h_stage_out, static_cast<std::size_t>(scratch_T) * H * 2,
                                cudaHostAllocDefault));

    kernels::Mamba2Params mp;
    mp.num_heads = mcfg_.mamba_num_heads;
    mp.head_dim = mcfg_.mamba_head_dim;
    mp.state_size = mcfg_.ssm_state_size;
    mp.n_groups = mcfg_.n_groups;
    mp.conv_kernel = mcfg_.conv_kernel;
    mp.time_step_floor = mcfg_.time_step_floor;
    mp.norm_eps = mcfg_.norm_eps;

    std::vector<int32_t> h_ids(static_cast<std::size_t>(kChunk) * top_k);
    std::vector<float> h_ws(static_cast<std::size_t>(kChunk) * top_k);
    std::vector<std::vector<std::pair<int, float>>> buckets(static_cast<std::size_t>(E));

    const int num_sb = static_cast<int>(super_batches.size());
    spdlog::info("[Cascade] Layer-major batched extraction: {} prompts across {} super-batch(es), layers=0..{}",
                 N_prompts, num_sb, last_l);

    for (int sbi = 0; sbi < num_sb; ++sbi) {
      if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
      const std::size_t sb_begin = super_batches[sbi].first;
      const std::size_t sb_end = super_batches[sbi].second;
      const std::size_t P_sb = sb_end - sb_begin;

      std::vector<std::size_t> p_off(P_sb);
      std::vector<int> p_len(P_sb);
      std::size_t T_sb = 0;
      for (std::size_t p = 0; p < P_sb; ++p) {
        p_off[p] = T_sb;
        p_len[p] = static_cast<int>(encoded[sb_begin + p].size());
        T_sb += static_cast<std::size_t>(p_len[p]);
      }

      std::vector<uint16_t> h_states(T_sb * static_cast<std::size_t>(H));
      std::vector<uint16_t> h_norm(T_sb * static_cast<std::size_t>(H));
      std::vector<float> h_delta_f32(T_sb * static_cast<std::size_t>(H), 0.0f);

      for (std::size_t p = 0; p < P_sb; ++p) {
        const auto& ids = encoded[sb_begin + p];
        for (int t = 0; t < p_len[p]; ++t) {
          const int32_t tid = std::clamp(ids[t], 0, mcfg_.vocab_size - 1);
          std::memcpy(h_states.data() + (p_off[p] + static_cast<std::size_t>(t)) * H,
                      embed_host_.data() + static_cast<std::size_t>(tid) * H,
                      static_cast<std::size_t>(H) * 2);
        }
      }

      for (int l = 0; l <= last_l; ++l) {
        if (req.cancel && req.cancel->load()) throw std::runtime_error("Extraction cancelled");
        const auto& lw = layers_[l];

        if (lw.kind == CascadeBlockKind::Mamba) {
          for (std::size_t p = 0; p < P_sb; ++p) {
            const int Tp = p_len[p];
            const std::size_t bytes = static_cast<std::size_t>(Tp) * H * 2;
            std::memcpy(sc.h_stage_x, h_states.data() + p_off[p] * H, bytes);
            AB_CUDA_CHECK(cudaMemsetAsync(d_ssm_states_[lw.mamba_slot], 0, ssm_bytes, stream_));
            AB_CUDA_CHECK(cudaMemsetAsync(d_conv_states_[lw.mamba_slot], 0, conv_bytes, stream_));
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_h, sc.h_stage_x, bytes, cudaMemcpyHostToDevice, stream_));
            kernels::rmsnorm_bf16(sc.d_h, lw.norm_w, sc.d_norm, Tp, H, mcfg_.norm_eps, stream_);
            kernels::bf16_linear(cublas_, sc.d_norm, lw.in_proj, sc.d_in_proj, Tp, proj_mamba, H, stream_);
            kernels::mamba2_conv1d_silu_bf16(
                sc.d_in_proj, lw.conv_w, lw.conv_b, d_conv_states_[lw.mamba_slot], sc.d_xbc,
                Tp, inter_mamba, conv_dim, mcfg_.mamba_num_heads, mcfg_.conv_kernel, stream_);
            kernels::mamba2_ssd_and_gated_norm_bf16(
                sc.d_in_proj, sc.d_xbc, lw.A_log, lw.D_skip, lw.dt_bias, lw.mamba_norm_w,
                d_ssm_states_[lw.mamba_slot], sc.d_mamba_y, Tp, mp, stream_);
            kernels::bf16_linear(cublas_, sc.d_mamba_y, lw.out_proj, sc.d_delta, Tp, H, inter_mamba, stream_);
            kernels::residual_add_bf16(sc.d_h, sc.d_delta, static_cast<int64_t>(Tp) * H, stream_);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.h_stage_out, sc.d_h, bytes, cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::memcpy(h_states.data() + p_off[p] * H, sc.h_stage_out, bytes);
          }
        } else if (lw.kind == CascadeBlockKind::Attention) {
          for (std::size_t p = 0; p < P_sb; ++p) {
            const int Tp = p_len[p];
            const std::size_t bytes = static_cast<std::size_t>(Tp) * H * 2;
            std::memcpy(sc.h_stage_x, h_states.data() + p_off[p] * H, bytes);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_h, sc.h_stage_x, bytes, cudaMemcpyHostToDevice, stream_));
            kernels::rmsnorm_bf16(sc.d_h, lw.norm_w, sc.d_norm, Tp, H, mcfg_.norm_eps, stream_);
            kernels::bf16_linear(cublas_, sc.d_norm, lw.q_proj, sc.d_q, Tp, q_dim, H, stream_);
            kernels::bf16_linear(cublas_, sc.d_norm, lw.k_proj, sc.d_k, Tp, kv_dim, H, stream_);
            kernels::bf16_linear(cublas_, sc.d_norm, lw.v_proj, sc.d_v, Tp, kv_dim, H, stream_);
            if (use_selective_kv_) {
              selective_kv_[static_cast<std::size_t>(lw.attn_slot)].append_and_attend(
                  sc.d_q, sc.d_k, sc.d_v, sc.d_ao, Tp, 0, stream_);
            } else if (use_fp8_kv_) {
              kernels::nope_kv_append_fp8(sc.d_k, sc.d_v, d_k_cache_fp8_[lw.attn_slot],
                                          d_v_cache_fp8_[lw.attn_slot], d_k_scales_[lw.attn_slot],
                                          d_v_scales_[lw.attn_slot], Tp, 0, max_ctx_,
                                          mcfg_.num_key_value_heads, mcfg_.head_dim, stream_);
              kernels::nope_gqa_attn_fp8(sc.d_q, d_k_cache_fp8_[lw.attn_slot],
                                         d_v_cache_fp8_[lw.attn_slot], d_k_scales_[lw.attn_slot],
                                         d_v_scales_[lw.attn_slot], sc.d_ao, Tp, 0, max_ctx_,
                                         mcfg_.num_attention_heads, mcfg_.num_key_value_heads,
                                         mcfg_.head_dim, stream_);
            } else {
              kernels::nope_kv_append_bf16(sc.d_k, sc.d_v, d_k_cache_bf16_[lw.attn_slot],
                                           d_v_cache_bf16_[lw.attn_slot], Tp, 0, max_ctx_,
                                           mcfg_.num_key_value_heads, mcfg_.head_dim, stream_);
              kernels::nope_gqa_attn_bf16(sc.d_q, d_k_cache_bf16_[lw.attn_slot],
                                          d_v_cache_bf16_[lw.attn_slot], sc.d_ao, Tp, 0, max_ctx_,
                                          mcfg_.num_attention_heads, mcfg_.num_key_value_heads,
                                          mcfg_.head_dim, stream_);
            }
            kernels::bf16_linear(cublas_, sc.d_ao, lw.o_proj, sc.d_delta, Tp, H, q_dim, stream_);
            kernels::residual_add_bf16(sc.d_h, sc.d_delta, static_cast<int64_t>(Tp) * H, stream_);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.h_stage_out, sc.d_h, bytes, cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::memcpy(h_states.data() + p_off[p] * H, sc.h_stage_out, bytes);
          }
        } else if (lw.kind == CascadeBlockKind::Moe) {
          // Step 1: Batched RMSNorm + Shared Expert + Router across all T_sb tokens
          for (auto& b : buckets) b.clear();
          for (std::size_t t0 = 0; t0 < T_sb; t0 += static_cast<std::size_t>(kChunk)) {
            const int C = static_cast<int>(std::min<std::size_t>(kChunk, T_sb - t0));
            const std::size_t bytes = static_cast<std::size_t>(C) * H * 2;
            std::memcpy(sc.h_stage_x, h_states.data() + t0 * H, bytes);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_h, sc.h_stage_x, bytes, cudaMemcpyHostToDevice, stream_));
            kernels::rmsnorm_bf16(sc.d_h, lw.norm_w, sc.d_norm, C, H, mcfg_.norm_eps, stream_);
            kernels::bf16_linear(cublas_, sc.d_norm, lw.shared_up, sc.d_sh_mid, C, sh_inter, H, stream_);
            kernels::relu2_bf16(sc.d_sh_mid, static_cast<int64_t>(C) * sh_inter, stream_);
            kernels::bf16_linear(cublas_, sc.d_sh_mid, lw.shared_down, sc.d_delta, C, H, sh_inter, stream_);
            kernels::nemotron_moe_route_f32(
                sc.d_norm, lw.router_w, lw.router_bias, sc.d_topk_ids, sc.d_topk_w, C, H,
                E, top_k, mcfg_.norm_topk_prob, mcfg_.routed_scaling_factor, stream_);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.h_stage_x, sc.d_norm, bytes, cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.h_stage_out, sc.d_delta, bytes, cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), sc.d_topk_ids, static_cast<std::size_t>(C) * top_k * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaMemcpyAsync(h_ws.data(), sc.d_topk_w, static_cast<std::size_t>(C) * top_k * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaStreamSynchronize(stream_));

            std::memcpy(h_norm.data() + t0 * H, sc.h_stage_x, bytes);
            const auto* out_bf16 = reinterpret_cast<const __nv_bfloat16*>(sc.h_stage_out);
            float* dst_f32 = h_delta_f32.data() + t0 * H;
            const std::size_t n_elems = static_cast<std::size_t>(C) * H;
            for (std::size_t i = 0; i < n_elems; ++i) dst_f32[i] = __bfloat162float(out_bf16[i]);

            for (int c = 0; c < C; ++c) {
              const int gtok = static_cast<int>(t0 + static_cast<std::size_t>(c));
              for (int k = 0; k < top_k; ++k) {
                const int eid = h_ids[static_cast<std::size_t>(c) * top_k + k];
                const float ew = h_ws[static_cast<std::size_t>(c) * top_k + k];
                if (eid >= 0 && eid < E && ew != 0.0f) {
                  buckets[static_cast<std::size_t>(eid)].emplace_back(gtok, ew);
                }
              }
            }
          }

          // Step 2: Batched Expert Tensor Core GEMMs (each expert staged over PCIe ONCE!)
          for (int eid = 0; eid < E; ++eid) {
            const auto& uses = buckets[static_cast<std::size_t>(eid)];
            if (uses.empty()) continue;

            const uint8_t *up_p = nullptr, *up_s = nullptr, *dn_p = nullptr, *dn_s = nullptr;
            float up_s2 = 1.0f, dn_s2 = 1.0f;
            const __nv_bfloat16 *up_bf16 = nullptr, *dn_bf16 = nullptr;
            if (use_nvfp4_experts_) {
              const auto& eu = lw.experts_up_fp4[eid];
              const auto& ed = lw.experts_down_fp4[eid];
              up_s2 = eu.scale_2;
              dn_s2 = ed.scale_2;
              if (eu.on_gpu) {
                up_p = eu.packed;
                up_s = eu.scales;
              } else {
                AB_CUDA_CHECK(cudaMemcpyAsync(d_fp4_stage_packed_, eu.host_packed, eu.packed_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                AB_CUDA_CHECK(cudaMemcpyAsync(d_fp4_stage_scales_, eu.host_scales, eu.scales_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                up_p = d_fp4_stage_packed_;
                up_s = d_fp4_stage_scales_;
              }
              if (ed.on_gpu) {
                dn_p = ed.packed;
                dn_s = ed.scales;
              } else {
                AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_fp4_down_packed, ed.host_packed, ed.packed_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_fp4_down_scales, ed.host_scales, ed.scales_bytes,
                                              cudaMemcpyHostToDevice, stream_));
                dn_p = sc.d_fp4_down_packed;
                dn_s = sc.d_fp4_down_scales;
              }
            } else if (!lw.experts_up_bf16.empty()) {
              up_bf16 = lw.experts_up_bf16[eid];
              dn_bf16 = lw.experts_down_bf16[eid];
            } else {
              auto hu = expert_cache_.fetch(static_cast<uint32_t>(l * 2), static_cast<uint32_t>(eid), stream_);
              auto hd = expert_cache_.fetch(static_cast<uint32_t>(l * 2 + 1), static_cast<uint32_t>(eid), stream_);
              up_bf16 = static_cast<const __nv_bfloat16*>(hu.device_ptr);
              dn_bf16 = static_cast<const __nv_bfloat16*>(hd.device_ptr);
            }

            for (std::size_t off = 0; off < uses.size(); off += static_cast<std::size_t>(kChunk)) {
              const int n = static_cast<int>(std::min<std::size_t>(kChunk, uses.size() - off));
              for (int i = 0; i < n; ++i) {
                const int gtok = uses[off + static_cast<std::size_t>(i)].first;
                std::memcpy(sc.h_stage_x + static_cast<std::size_t>(i) * H,
                            h_norm.data() + static_cast<std::size_t>(gtok) * H,
                            static_cast<std::size_t>(H) * 2);
              }
              const std::size_t bytes = static_cast<std::size_t>(n) * H * 2;
              AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_norm, sc.h_stage_x, bytes, cudaMemcpyHostToDevice, stream_));
              if (use_nvfp4_experts_) {
                kernels::nvfp4_linear_bf16(cublas_, sc.d_norm, up_p, up_s, up_s2,
                                           sc.d_exp_mid, n, moe_inter, H, sc.d_deq_scratch, stream_);
                kernels::relu2_bf16(sc.d_exp_mid, static_cast<int64_t>(n) * moe_inter, stream_);
                kernels::nvfp4_linear_bf16(cublas_, sc.d_exp_mid, dn_p, dn_s, dn_s2,
                                           sc.d_exp_out, n, H, moe_inter, sc.d_deq_scratch, stream_);
              } else {
                kernels::bf16_linear(cublas_, sc.d_norm, up_bf16, sc.d_exp_mid, n, moe_inter, H, stream_);
                kernels::relu2_bf16(sc.d_exp_mid, static_cast<int64_t>(n) * moe_inter, stream_);
                kernels::bf16_linear(cublas_, sc.d_exp_mid, dn_bf16, sc.d_exp_out, n, H, moe_inter, stream_);
              }
              AB_CUDA_CHECK(cudaMemcpyAsync(sc.h_stage_out, sc.d_exp_out, bytes, cudaMemcpyDeviceToHost, stream_));
              AB_CUDA_CHECK(cudaStreamSynchronize(stream_));

              const auto* eo = reinterpret_cast<const __nv_bfloat16*>(sc.h_stage_out);
              for (int i = 0; i < n; ++i) {
                const int gtok = uses[off + static_cast<std::size_t>(i)].first;
                const float ew = uses[off + static_cast<std::size_t>(i)].second;
                float* __restrict__ dst = h_delta_f32.data() + static_cast<std::size_t>(gtok) * H;
                const __nv_bfloat16* __restrict__ src = eo + static_cast<std::size_t>(i) * H;
                for (int d = 0; d < H; ++d) dst[d] += ew * __bfloat162float(src[d]);
              }
            }
          }

          // Step 3: Residual add back into h_states
          auto* hs = reinterpret_cast<__nv_bfloat16*>(h_states.data());
          const std::size_t tot_e = T_sb * static_cast<std::size_t>(H);
          for (std::size_t i = 0; i < tot_e; ++i) {
            hs[i] = __float2bfloat16(__bfloat162float(hs[i]) + h_delta_f32[i]);
          }
        } else {
          // Dense MLP layer: batched across T_sb in chunks of kChunk
          for (std::size_t t0 = 0; t0 < T_sb; t0 += static_cast<std::size_t>(kChunk)) {
            const int C = static_cast<int>(std::min<std::size_t>(kChunk, T_sb - t0));
            const std::size_t bytes = static_cast<std::size_t>(C) * H * 2;
            std::memcpy(sc.h_stage_x, h_states.data() + t0 * H, bytes);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.d_h, sc.h_stage_x, bytes, cudaMemcpyHostToDevice, stream_));
            kernels::rmsnorm_bf16(sc.d_h, lw.norm_w, sc.d_norm, C, H, mcfg_.norm_eps, stream_);
            kernels::bf16_linear(cublas_, sc.d_norm, lw.shared_up, sc.d_sh_mid, C,
                                 mcfg_.dense_intermediate_size, H, stream_);
            kernels::relu2_bf16(sc.d_sh_mid, static_cast<int64_t>(C) * mcfg_.dense_intermediate_size, stream_);
            kernels::bf16_linear(cublas_, sc.d_sh_mid, lw.shared_down, sc.d_delta, C, H,
                                 mcfg_.dense_intermediate_size, stream_);
            kernels::residual_add_bf16(sc.d_h, sc.d_delta, static_cast<int64_t>(C) * H, stream_);
            AB_CUDA_CHECK(cudaMemcpyAsync(sc.h_stage_out, sc.d_h, bytes, cudaMemcpyDeviceToHost, stream_));
            AB_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::memcpy(h_states.data() + t0 * H, sc.h_stage_out, bytes);
          }
        }

        // Capture requested tap layers directly from host BF16 states
        for (int ci = 0; ci < L_cap; ++ci) {
          if (layers[ci] != l) continue;
          const auto* hs = reinterpret_cast<const __nv_bfloat16*>(h_states.data());
          for (std::size_t p = 0; p < P_sb; ++p) {
            const std::size_t orig = sb_begin + p;
            const int Tp = p_len[p];
            float* dst = out.data.data() + (orig * L_cap + ci) * static_cast<std::size_t>(H);
            if (req.pool == "last") {
              const __nv_bfloat16* row = hs + (p_off[p] + static_cast<std::size_t>(Tp - 1)) * H;
              for (int d = 0; d < H; ++d) dst[d] = __bfloat162float(row[d]);
            } else {
              const int t0 = (req.pool == "mean_no_bos" && Tp > 1) ? 1 : 0;
              const int cnt = std::max(1, Tp - t0);
              const float inv = 1.0f / static_cast<float>(cnt);
              std::fill_n(dst, H, 0.0f);
              for (int t = t0; t < Tp; ++t) {
                const __nv_bfloat16* row = hs + (p_off[p] + static_cast<std::size_t>(t)) * H;
                for (int d = 0; d < H; ++d) dst[d] += __bfloat162float(row[d]);
              }
              for (int d = 0; d < H; ++d) dst[d] *= inv;
            }
          }
        }

        if (req.progress_cb) {
          const double done = static_cast<double>(sbi * layers_to_run + (l + 1));
          const double tot = static_cast<double>(num_sb * layers_to_run);
          std::string msg = "Layer " + std::to_string(l + 1) + "/" + std::to_string(layers_to_run) +
                            " (" + std::to_string(P_sb) + " concepts batched)";
          req.progress_cb(std::clamp(done / std::max(1.0, tot), 0.0, 1.0), msg);
        }
      }
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    spdlog::info("[Cascade] Layer-major extraction of {} concepts ({}L) finished in {:.2f}s",
                 N_prompts, layers_to_run, secs);
    return out;
  }

  ProfileConfig profile_;
  CascadeModelConfig mcfg_;
  BpeTokenizer tok_;
  RSLensPack rs_lens_;
  TieredExpertCache expert_cache_;

  int device_id_ = -1;
  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  bool loaded_ = false;
  bool use_nvfp4_experts_ = false;
  bool use_tiered_bf16_ = false;
  bool use_fp8_kv_ = true;
  int max_ctx_ = 65536;
  int seq_len_ = 0;
  int num_mamba_ = 0;
  int num_attn_ = 0;
  std::size_t vram_used_ = 0;
  double last_prefill_tps_ = 0.0;
  double last_decode_tps_ = 0.0;

  std::vector<uint16_t> embed_host_;
  std::unique_ptr<SafetensorsFile> fp4_pack_;
  uint8_t* d_fp4_stage_packed_ = nullptr;
  uint8_t* d_fp4_stage_scales_ = nullptr;
  __nv_bfloat16* d_norm_f_ = nullptr;
  __nv_bfloat16* d_lm_head_ = nullptr;
  std::vector<CascadeLayerWeights> layers_;

  std::vector<float*> d_ssm_states_;
  std::vector<float*> d_conv_states_;
  std::vector<__nv_bfloat16*> d_k_cache_bf16_;
  std::vector<__nv_bfloat16*> d_v_cache_bf16_;
  std::vector<uint8_t*> d_k_cache_fp8_;
  std::vector<uint8_t*> d_v_cache_fp8_;
  std::vector<float*> d_k_scales_;
  std::vector<float*> d_v_scales_;
  bool use_selective_kv_ = false;
  std::vector<kernels::SelectiveKvCache> selective_kv_;

  mutable std::mutex ctrl_mu_;
  std::atomic<bool> ctrl_dirty_{false};
  std::vector<SteeringSpec> steering_;
  std::vector<SculptLockSpec> sculpt_locks_;
  ControlBraneSpec control_brane_;
  LexotomySpec lex_spec_;
  std::vector<ActiveInterventionGpu> active_ivs_;
  std::vector<ActiveControlBraneLayerGpu> active_cb_layers_;
  int32_t* d_lex_ids_ = nullptr;
  float* d_lex_biases_ = nullptr;
  int lex_count_ = 0;
  std::vector<int32_t> last_run_tokens_;
  struct PersistentFwdScratch {
    int cap_t = 0;
    int cap_vocab = 0;
    bool has_deq = false;
    ScopedCudaBuf<__nv_bfloat16> d_h, d_norm, d_delta, d_in_proj, d_xbc, d_mamba_y;
    ScopedCudaBuf<__nv_bfloat16> d_q, d_k, d_v, d_ao, d_sh_mid, d_exp_mid, d_exp_out;
    ScopedCudaBuf<int32_t> d_topk_ids;
    ScopedCudaBuf<float> d_topk_w;
    ScopedCudaBuf<__nv_bfloat16> d_deq_scratch;
    ScopedCudaBuf<__nv_bfloat16> d_lg_bf16;
    ScopedCudaBuf<float> d_lg_f32;
    uint16_t* h_emb = nullptr;
    __nv_bfloat16* h_lg = nullptr;

    void reset() noexcept {
      d_h.reset(); d_norm.reset(); d_delta.reset(); d_in_proj.reset(); d_xbc.reset();
      d_mamba_y.reset(); d_q.reset(); d_k.reset(); d_v.reset(); d_ao.reset();
      d_sh_mid.reset(); d_exp_mid.reset(); d_exp_out.reset();
      d_topk_ids.reset(); d_topk_w.reset(); d_deq_scratch.reset();
      d_lg_bf16.reset(); d_lg_f32.reset();
      if (h_emb) { cudaFreeHost(h_emb); h_emb = nullptr; }
      if (h_lg) { cudaFreeHost(h_lg); h_lg = nullptr; }
      cap_t = 0;
      cap_vocab = 0;
      has_deq = false;
    }

    void ensure(int T, int H, int proj_mamba, int conv_dim, int inter_mamba, int q_dim, int kv_dim,
                int sh_max, int moe_inter, int top_k, int vocab_size, bool need_deq) {
      if (T > cap_t) {
        const std::size_t nt = static_cast<std::size_t>(T);
        d_h.alloc(nt * H);
        d_norm.alloc(nt * H);
        d_delta.alloc(nt * H);
        d_in_proj.alloc(nt * proj_mamba);
        d_xbc.alloc(nt * conv_dim);
        d_mamba_y.alloc(nt * inter_mamba);
        d_q.alloc(nt * q_dim);
        d_k.alloc(nt * kv_dim);
        d_v.alloc(nt * kv_dim);
        d_ao.alloc(nt * q_dim);
        d_sh_mid.alloc(nt * sh_max);
        d_topk_ids.alloc(nt * top_k);
        d_topk_w.alloc(nt * top_k);
        if (h_emb) { cudaFreeHost(h_emb); h_emb = nullptr; }
        AB_CUDA_CHECK(cudaHostAlloc(&h_emb, nt * H * sizeof(uint16_t), cudaHostAllocDefault));
        if (cap_t == 0) {
          d_exp_mid.alloc(static_cast<std::size_t>(moe_inter));
          d_exp_out.alloc(static_cast<std::size_t>(H));
        }
        cap_t = T;
      }
      if (need_deq && !has_deq) {
        d_deq_scratch.alloc(static_cast<std::size_t>(H) * moe_inter);
        has_deq = true;
      }
      if (vocab_size > cap_vocab) {
        d_lg_bf16.alloc(static_cast<std::size_t>(vocab_size));
        d_lg_f32.alloc(static_cast<std::size_t>(vocab_size));
        if (h_lg) { cudaFreeHost(h_lg); h_lg = nullptr; }
        AB_CUDA_CHECK(cudaHostAlloc(&h_lg, static_cast<std::size_t>(vocab_size) * sizeof(__nv_bfloat16),
                                    cudaHostAllocDefault));
        cap_vocab = vocab_size;
      }
    }
  };
  PersistentFwdScratch fwd_scratch_;

  TapStreamer* tap_streamer_ = nullptr;
};

}  // namespace

std::unique_ptr<ModelBackend> create_cascade_backend(const ProfileConfig& cfg) {
  return std::make_unique<NemotronCascadeBackend>(cfg);
}

}  // namespace autobrane
