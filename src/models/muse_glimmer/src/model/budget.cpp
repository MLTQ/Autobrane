#include "model/budget.h"

#include "kernels/attn/attn.h"
#include "kernels/attn/selective_attn.h"

#include <iomanip>
#include <sstream>

namespace mask {
namespace {

std::string fmt_gib(std::size_t bytes) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0))
      << " GiB";
  return oss.str();
}

std::string fmt_mib(std::size_t bytes) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(1) << (static_cast<double>(bytes) / (1024.0 * 1024.0))
      << " MiB";
  return oss.str();
}

}  // namespace

MemoryBudget estimate_memory_budget(const CheckpointManifest& manifest, const BudgetOptions& opts) {
  MemoryBudget b;
  b.max_ctx = opts.max_ctx;
  b.kv_mode = opts.kv_mode;
  b.embed_on_cpu = opts.embed_on_cpu;
  b.embed_bytes = manifest.total_embed_bytes;

  const std::size_t text_no_embed = (manifest.total_text_bytes >= manifest.total_embed_bytes)
                                        ? (manifest.total_text_bytes - manifest.total_embed_bytes)
                                        : manifest.total_text_bytes;
  // INT4 FRAC_Q4_256 matrices are packed into 16x256 MMA tiles at load time (2176 / 2112 = +3.03%).
  const double mma_factor =
      (manifest.config.format == CheckpointFormat::INT4_FRAC_Q4) ? (2176.0 / 2112.0) : 1.0;
  const std::size_t packed_text_no_embed =
      static_cast<std::size_t>(static_cast<double>(text_no_embed) * mma_factor);
  b.text_weights_gpu_bytes =
      opts.embed_on_cpu ? packed_text_no_embed : (packed_text_no_embed + manifest.total_embed_bytes);

  b.vision_on_gpu = opts.load_vision && manifest.has_vision_weights;
  b.vision_weights_bytes = b.vision_on_gpu ? manifest.total_vision_bytes : 0;

  b.assistant_on_gpu = opts.load_assistant && manifest.has_assistant_weights;
  // Assistant uses shared per-layer kv_mma (no duplicate kv_all_mma!) with 3.03% MMA tile overhead.
  b.assistant_weights_bytes =
      b.assistant_on_gpu
          ? static_cast<std::size_t>(static_cast<double>(manifest.total_assistant_bytes) *
                                     mma_factor)
          : 0;

  const auto& tc = manifest.config.text;
  const int n_swa = tc.num_sliding_layers();
  const int n_global = tc.num_global_layers();

  // 39 sliding layers stay in BF16 at fixed (sliding_window + 256) ring capacity
  // (headroom prevents chunked-prefill and DFlash2 speculative-verify wrap overwrites).
  b.swa_kv_bytes = static_cast<std::size_t>(n_swa) * (tc.sliding_window + 256) *
                   kernels::kv_bytes_per_token_layer(KvCacheMode::BF16, tc.num_key_value_heads);

  // 13 global layers scale with max_ctx according to kv_mode.
  std::size_t selective_host_bytes = 0;
  if (opts.kv_mode == KvCacheMode::SELECTIVE_Q3) {
    autobrane::kernels::SelectiveAttnConfig sc;
    sc.n_q_heads = tc.num_attention_heads;
    sc.n_kv_heads = tc.num_key_value_heads;
    sc.head_dim = tc.head_dim;
    sc.max_ctx = static_cast<int>(opts.max_ctx);
    sc.cold_on_host = (opts.max_ctx >= 262144ULL);
    std::size_t per_vram = 0, per_host = 0;
    autobrane::kernels::SelectiveKvCache::estimate_bytes(
        sc, static_cast<int>(opts.max_ctx), &per_vram, &per_host);
    b.global_kv_bytes = static_cast<std::size_t>(n_global) * per_vram;
    selective_host_bytes = static_cast<std::size_t>(n_global) * per_host;
  } else {
    b.global_kv_bytes = static_cast<std::size_t>(n_global) * opts.max_ctx *
                        kernels::kv_bytes_per_token_layer(opts.kv_mode, tc.num_key_value_heads);
  }

  // DFlash2 5 sliding layers (2048 x 8 KV heads x 128 x 2 bytes x 2 K/V = 40 MiB).
  if (b.assistant_on_gpu) {
    const auto& dc = manifest.config.dflash2;
    b.dflash_kv_bytes = static_cast<std::size_t>(dc.num_hidden_layers) * dc.sliding_window *
                        kernels::kv_bytes_per_token_layer(KvCacheMode::BF16, dc.num_key_value_heads);
  }

  // Activations + tiled dequant scratch (64 MiB) + logits buffer
  b.scratch_workspace_bytes = 256ULL * 1024 * 1024;

  b.total_gpu_bytes = b.text_weights_gpu_bytes + b.vision_weights_bytes + b.assistant_weights_bytes +
                      b.swa_kv_bytes + b.global_kv_bytes + b.dflash_kv_bytes + b.scratch_workspace_bytes;
  b.total_host_bytes = (opts.embed_on_cpu ? b.embed_bytes : 0) + selective_host_bytes;
  return b;
}

std::string format_memory_budget(const CheckpointManifest& manifest, const MemoryBudget& b) {
  const auto& tc = manifest.config.text;
  std::ostringstream oss;
  oss << "Mask Memory Budget — " << manifest.config.model_name
      << " (" << checkpoint_format_name(manifest.config.format) << ")\n"
      << "  Backbone:      " << tc.num_hidden_layers << " layers ("
      << tc.num_sliding_layers() << " SWA-" << tc.sliding_window << " RoPE + "
      << tc.num_global_layers() << " Full NoPE), H=" << tc.hidden_size
      << ", FFN=" << tc.intermediate_size << ", Q/KV=" << tc.num_attention_heads
      << "/" << tc.num_key_value_heads << "x" << tc.head_dim << ", V=" << tc.vocab_size << "\n"
      << "  Text Weights:  " << fmt_gib(b.text_weights_gpu_bytes)
      << (b.embed_on_cpu ? (" (embed_tokens " + fmt_mib(b.embed_bytes) + " on pinned CPU RAM)") : " (incl. embed_tokens)")
      << "\n";
  if (b.assistant_on_gpu) {
    oss << "  DFlash2 Draft: " << fmt_gib(b.assistant_weights_bytes)
        << " (" << manifest.config.dflash2.num_hidden_layers << " layers, block="
        << manifest.config.dflash2.block_size << ", selector top-"
        << manifest.config.dflash2.selector_top_k << ")\n";
  } else {
    oss << "  DFlash2 Draft: disabled / not found\n";
  }
  if (b.vision_on_gpu) {
    oss << "  Vision ViT-G:  " << fmt_gib(b.vision_weights_bytes)
        << " (" << manifest.config.vision.num_hidden_layers << " layers, H="
        << manifest.config.vision.hidden_size << ", patch=" << manifest.config.vision.patch_size << ")\n";
  } else {
    oss << "  Vision ViT-G:  disabled / not loaded\n";
  }
  const std::size_t global_bpt =
      static_cast<std::size_t>(tc.num_global_layers()) *
      kernels::kv_bytes_per_token_layer(b.kv_mode, tc.num_key_value_heads);
  oss << "  SWA KV Cache:  " << fmt_mib(b.swa_kv_bytes) << " (fixed BF16)\n"
      << "  Global KV:     " << fmt_gib(b.global_kv_bytes) << " (" << kv_cache_mode_name(b.kv_mode)
      << ", " << global_bpt << " B/tok @ ctx=" << b.max_ctx << ")\n"
      << "  DFlash2 KV:    " << fmt_mib(b.dflash_kv_bytes) << "\n"
      << "  Workspace:     " << fmt_mib(b.scratch_workspace_bytes) << "\n"
      << "  ------------------------------------------------------------\n"
      << "  Total GPU:     " << fmt_gib(b.total_gpu_bytes) << "\n"
      << "  Total Host:    " << fmt_gib(b.total_host_bytes) << "\n";
  return oss.str();
}

}  // namespace mask
