#include "model/budget.h"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace lechaton {

namespace {

double to_gib(std::size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); }
double to_mib(std::size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

}  // namespace

BudgetReport estimate_budget(const CheckpointManifest& manifest, const HardwareBudget& hw) {
  BudgetReport r;
  const auto& c = manifest.config;
  r.expert_mxfp4_bytes = c.moe.expert_mxfp4_bytes();
  const int n_moe_with_mtp = c.num_moe_layers + (hw.use_mtp && c.mtp.enabled && c.mtp.is_moe ? 1 : 0);
  r.total_routed_experts =
      static_cast<std::size_t>(n_moe_with_mtp) * static_cast<std::size_t>(c.moe.num_experts);
  r.disk_total_bytes = manifest.total_checkpoint_bytes;

  // Spine bytes: in MXFP8 mode, quantized linears (DSA attn + shared + dense FFN + MTP linear)
  // drop from BF16 (2 B/param) to FP8 + 1x32 UE8M0 scale (1.03125 B/param); GDP linears stay BF16
  // (no qscale_weight in stock NemoChonk checkpoint).
  const std::size_t fp8_factor_num = hw.spine_fp8 ? 33 : 64;
  const std::size_t fp8_factor_den = 64;

  const std::size_t dsa_bytes = (manifest.spine_dsa_bytes * fp8_factor_num) / fp8_factor_den;
  const std::size_t shared_bytes = (manifest.spine_shared_bytes * fp8_factor_num) / fp8_factor_den;
  const std::size_t dense_bytes = (manifest.spine_dense_ffn_bytes * fp8_factor_num) / fp8_factor_den;
  r.vram_spine_bytes = manifest.spine_gdp_bytes + dsa_bytes + shared_bytes + dense_bytes +
                       manifest.spine_misc_bytes;

  if (hw.embed_on_cpu) {
    r.ram_embed_bytes = manifest.embed_bytes;
    r.vram_embed_bytes = 0;
  } else {
    r.ram_embed_bytes = 0;
    r.vram_embed_bytes = manifest.embed_bytes;
  }
  r.vram_lm_head_bytes = manifest.lm_head_bytes;
  r.vram_mtp_spine_bytes =
      (hw.use_mtp && c.mtp.enabled) ? (manifest.mtp_spine_bytes * fp8_factor_num) / fp8_factor_den : 0;
  r.vram_vision_bytes = (hw.use_vision && c.vision.enabled) ? manifest.vision_bytes : 0;

  // GDP state: 32 layers x [24, 64, 128] FP32 + conv [3, 16896] BF16 (constant O(1) w.r.t. context!)
  const std::size_t gdp_ssm_per_layer =
      static_cast<std::size_t>(c.gdp.n_v_heads) * static_cast<std::size_t>(c.gdp.v_head_dim) *
      static_cast<std::size_t>(c.gdp.qk_head_dim) * sizeof(float);
  const std::size_t gdp_conv_per_layer =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * static_cast<std::size_t>(c.gdp.conv_dim()) * 2ULL;
  r.vram_gdp_state_bytes =
      static_cast<std::size_t>(c.num_gdp_layers) * (gdp_ssm_per_layer + gdp_conv_per_layer);

  // DSA Sparse MQA KV + Indexer K cache:
  //   FP8: 528 B/tok (256B K + 256B V + 16B scales) + 132 B/tok (128B idx K + 4B scale) = 660 B/tok/layer
  //   BF16: 1024 B/tok (256*2 K + 256*2 V) + 256 B/tok (128*2 idx K) = 1280 B/tok/layer
  const std::size_t dsa_layers_total =
      static_cast<std::size_t>(c.num_dsa_layers + (hw.use_mtp && c.mtp.enabled ? c.mtp.n_layers : 0));
  const std::size_t kv_bytes_per_tok_layer = hw.fp8_kv ? (528ULL + 132ULL) : (1024ULL + 256ULL);
  const std::size_t total_kv_bytes = dsa_layers_total * hw.max_ctx * kv_bytes_per_tok_layer;

  if (hw.kv_on_sidecar && hw.sidecar_vram_bytes > 0) {
    r.sidecar_kv_bytes = total_kv_bytes;
    r.vram_dsa_kv_bytes = 0;
  } else {
    r.vram_dsa_kv_bytes = total_kv_bytes;
    r.sidecar_kv_bytes = 0;
  }

  // Activations + staging ring (32 slots * 3.19 MiB = ~102 MiB) + cuBLAS workspace (~256 MiB)
  r.vram_workspace_bytes = 384ULL * 1024 * 1024;

  const std::size_t vram_usable =
      (hw.vram_total_bytes > hw.vram_display_guard_bytes)
          ? (hw.vram_total_bytes - hw.vram_display_guard_bytes)
          : 0;
  const std::size_t vram_fixed = r.vram_spine_bytes + r.vram_embed_bytes + r.vram_lm_head_bytes +
                                 r.vram_gdp_state_bytes + r.vram_dsa_kv_bytes + r.vram_mtp_spine_bytes +
                                 r.vram_vision_bytes + r.vram_workspace_bytes;
  if (vram_usable > vram_fixed) {
    r.vram_l1_budget_bytes = vram_usable - vram_fixed;
    r.l1_experts = std::min(r.total_routed_experts, r.vram_l1_budget_bytes / r.expert_mxfp4_bytes);
  }

  // Optional secondary GPU L1B remote expert pool
  if (hw.sidecar_vram_bytes > 0) {
    const std::size_t side_guard = 640ULL * 1024 * 1024;
    if (hw.sidecar_vram_bytes > side_guard + r.sidecar_kv_bytes) {
      r.sidecar_l1b_bytes = hw.sidecar_vram_bytes - side_guard - r.sidecar_kv_bytes;
      const std::size_t remaining =
          (r.total_routed_experts > r.l1_experts) ? (r.total_routed_experts - r.l1_experts) : 0;
      r.sidecar_l1b_experts = std::min(remaining, r.sidecar_l1b_bytes / r.expert_mxfp4_bytes);
    }
  }

  // Host RAM L2 pinned expert pool (4 KiB aligned stride per slot)
  const std::size_t l2_stride = ((r.expert_mxfp4_bytes + 4096ULL + 4095ULL) / 4096ULL) * 4096ULL;
  const std::size_t ram_usable =
      (hw.ram_total_bytes > hw.ram_os_guard_bytes + r.ram_embed_bytes)
          ? (hw.ram_total_bytes - hw.ram_os_guard_bytes - r.ram_embed_bytes)
          : 0;
  r.ram_l2_budget_bytes = ram_usable;
  const std::size_t uncached_after_l1 =
      (r.total_routed_experts > r.l1_experts + r.sidecar_l1b_experts)
          ? (r.total_routed_experts - r.l1_experts - r.sidecar_l1b_experts)
          : 0;
  r.l2_experts = std::min(uncached_after_l1, ram_usable / l2_stride);

  if (r.total_routed_experts > 0) {
    r.total_cached_fraction =
        static_cast<double>(r.l1_experts + r.sidecar_l1b_experts + r.l2_experts) /
        static_cast<double>(r.total_routed_experts);
  }
  return r;
}

std::string format_budget_report(const BudgetReport& r, const CheckpointManifest& manifest,
                                 const HardwareBudget& hw) {
  const auto& c = manifest.config;
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "=== LeChatonFat Memory & Streaming Budget ===\n";
  os << "  Architecture : H=" << c.dim << ", " << c.blocks.size() << " blocks (" << c.n_sublayers
     << " sublayers: " << c.num_gdp_layers << " GDP, " << c.num_dsa_layers << " DSA, "
     << c.num_moe_layers << " MoE, " << c.num_dense_ffn_layers << " Dense)\n";
  os << "  Experts      : " << r.total_routed_experts << " MXFP4 experts @ "
     << to_mib(r.expert_mxfp4_bytes) << " MiB each (top-" << c.moe.num_experts_per_tok << " / "
     << c.moe.num_experts << ", latent=" << c.moe.expert_latent_dim
     << ", hidden=" << c.moe.expert_hidden_dim << ")\n";
  os << "  Checkpoint   : " << to_gib(r.disk_total_bytes) << " GiB on disk ("
     << (manifest.weights_present_on_disk ? "WEIGHTS PRESENT" : "METADATA ONLY — awaiting download")
     << ")\n\n";

  os << "  [L1A Primary GPU VRAM: " << to_gib(hw.vram_total_bytes) << " GiB total, "
     << to_gib(hw.vram_display_guard_bytes) << " GiB display guard]\n";
  os << "    Backbone Spine (" << (hw.spine_fp8 ? "MXFP8+GDP-BF16" : "Full BF16") << ") : "
     << std::setw(6) << to_gib(r.vram_spine_bytes) << " GiB\n";
  os << "    LM Head (BF16)                 : " << std::setw(6) << to_gib(r.vram_lm_head_bytes) << " GiB\n";
  if (r.vram_embed_bytes > 0) {
    os << "    Token Embeddings (BF16)        : " << std::setw(6) << to_gib(r.vram_embed_bytes) << " GiB\n";
  }
  if (r.vram_mtp_spine_bytes > 0) {
    os << "    MTP Drafter Spine (depth=" << c.mtp.depth << ")    : " << std::setw(6)
       << to_gib(r.vram_mtp_spine_bytes) << " GiB\n";
  }
  if (r.vram_vision_bytes > 0) {
    os << "    Vision Encoder (30L Pixtral)   : " << std::setw(6) << to_gib(r.vram_vision_bytes) << " GiB\n";
  }
  os << "    GDP Recurrent+Conv State (O(1)): " << std::setw(6) << to_mib(r.vram_gdp_state_bytes) << " MiB\n";
  os << "    DSA KV+Indexer (" << hw.max_ctx << " tok, " << (hw.fp8_kv ? "FP8" : "BF16") << ") : "
     << std::setw(6) << to_mib(r.vram_dsa_kv_bytes) << " MiB\n";
  os << "    Workspace + Staging Ring       : " << std::setw(6) << to_mib(r.vram_workspace_bytes) << " MiB\n";
  os << "    Hot L1A MXFP4 Expert Pool      : " << std::setw(6) << to_gib(r.vram_l1_budget_bytes)
     << " GiB -> " << r.l1_experts << " experts ("
     << (100.0 * static_cast<double>(r.l1_experts) / std::max<std::size_t>(1, r.total_routed_experts))
     << "%)\n";

  if (hw.sidecar_vram_bytes > 0) {
    os << "\n  [L1B Secondary GPU Sidecar: " << to_gib(hw.sidecar_vram_bytes) << " GiB]\n";
    os << "    Offloaded DSA KV+Indexer       : " << std::setw(6) << to_gib(r.sidecar_kv_bytes) << " GiB\n";
    os << "    Remote L1B MXFP4 Expert Pool   : " << std::setw(6) << to_gib(r.sidecar_l1b_bytes)
       << " GiB -> " << r.sidecar_l1b_experts << " experts\n";
  }

  os << "\n  [L2 Pinned Host RAM: " << to_gib(hw.ram_total_bytes) << " GiB total, "
     << to_gib(hw.ram_os_guard_bytes) << " GiB OS guard]\n";
  os << "    Token Embeddings (BF16, 0 VRAM): " << std::setw(6) << to_gib(r.ram_embed_bytes) << " GiB\n";
  os << "    Warm L2 MXFP4 Expert Pool      : " << std::setw(6) << to_gib(r.ram_l2_budget_bytes)
     << " GiB -> " << r.l2_experts << " experts\n";

  const std::size_t resident = r.l1_experts + r.sidecar_l1b_experts + r.l2_experts;
  const std::size_t cold_nvme =
      (r.total_routed_experts > resident) ? (r.total_routed_experts - resident) : 0;
  os << "\n  [Summary] Resident in VRAM+RAM: " << resident << " / " << r.total_routed_experts
     << " experts (" << (r.total_cached_fraction * 100.0) << "%)"
     << " | Cold NVMe tail: " << cold_nvme << " experts\n";
  return os.str();
}

}  // namespace lechaton
