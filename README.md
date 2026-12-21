# Autobrane

**Unified Native C++20 / CUDA Inference, Mechanistic Interpretability & Cross-Model Xenobrane Platform**

Autobrane consolidates seven distinct LLM, VLM, and Toroidal inference runtimes, a native VRAM swap coordinator (replacing `vram-swap-proxy`), a GPU-accelerated cuSOLVER **Xenobrane** consensus builder, universal **Logit Lens** & **Jacobian Lens** tooling, and a themed native **Qt6 Quick** desktop studio into one zero-Python repository.

---

## Supported Model Families (Inference & Mechinterp Only)

| Tab | Model Family | Backend Key | Key Kernel Stack |
| --- | --- | --- | --- |
| 0 | **Xenobrane** (Cross-Model Observatory) | `xenobrane` | Native C++/cuBLAS/cuSOLVER 2-pass LOFO + Generalized Procrustes + `XBRN v2` + `W_PK+` pin porting |
| 1 | **Qwen 4** | `qwen4` | 4-stream GR HC, GDN, QSA 4-tok indexer + VMM/slab, CPU-mmap PLE, NVFP4/OQ3/VQ2 MoE, DFlash2/DMTP, Qwen4-VL Vision, `LoopExtension` |
| 2 | **Mistral NemoChonk** | `nemochonk` | 3-stream Wide Residual, GDP, DSA Sparse MQA + VMM KV, Shortcut Latent MXFP4 MoE (`dp4a` + INT8 TC + AVX2 + optional L1B peer), Fast Partial-MTP |
| 3 | **DeepSeek-V4.1** | `deepseek_v4` | 4-stream Sinkhorn-20 HC, Compressed Latent MLA + 2-level indexer, RHT + RTR + Hot-MXFP4 3-tier cache, NVMe Engram, LM6 head, DSpark |
| 4 | **Meta Muse Glimmer 1.5** | `muse_glimmer` | W4A8 MMA, DFlash2 block-16 drafter, Q4/FP8/BF16 KV rings, 50-layer ViT-G/14 vision encoder |
| 5 | **Inkling-2** | `inkling` | 3–5× mid-stack looped decoder (`LoopExtension`), TQ4/LoopDelta-TQ/BMS KV, DSpark, ViT-20 vision, ModalityBus, inference-only ES/ablation overlays |
| 6 | **Braid Toroid** | `braid` | Pure C++20/CUDA (zero Qt), 40L Block AttnRes 2-step Simplex Energy Routing, `StrandDelta`, `StrandLink`, `StrandMerge`, Toroid v1/v2 & Nine Muses Choir, Selves & Links |
| 7 | **NVIDIA Nemotron Cascade 3** | `nemotron_cascade` | Hybrid Mamba-2 (`M`) + NoPE GQA (`*`) + ReLU² 128-expert top-6 MoE (`E`) with built-in native HTTPS downloader & GPU BF16 → NVFP4 first-time packer |

---

## Hardware Baseline & Optionality

Autobrane dynamically discovers your hardware at runtime via `cudaGetDeviceProperties`, `cudaMemGetInfo`, and `/proc/meminfo`:

- **Target baseline**: Any workstation with at least a **24 GB+ primary CUDA GPU** (`sm_89` or `sm_120a`) and **48–64 GB host RAM**.
- **Optional Sidecar GPU**: When a second CUDA GPU (`sm_75+`) is detected and enabled in config/UI, backends automatically leverage it for split-attention KV caching (`enable_sidecar_kv`) and/or Tier 1B remote expert pooling (`enable_sidecar_l1b`). On single-GPU machines, all sidecar UI and paths gracefully hide/disable.
- **Optional Striped NVMe Streaming**: Configure one or more fast directories in `hardware.nvme_stripe_dirs` for parallel `O_DIRECT` + `io_uring` L3 expert streaming.

---

## Build & Test

### 1. Native Engine, Daemon & CLI Tools (C++20 + CUDA)

```bash
cmake --preset release
cmake --build --preset release -j$(nproc)
ctest --preset release --output-on-failure -V
```

Produces:
- `build/apps/serve/autobrane-serve` — Unified daemon (`:8010` master + optional legacy compatibility ports `:8011`, `:8013`–`:8019`, native SQLite+YAML Hermes watcher, `0 B` VRAM swap mutex)
- `build/apps/ctl/autobrane-ctl` — CLI (`status`, `swap <model>`, `unload`, `models`, `hardware`, `pack`)
- `build/apps/pack/autobrane-pack` — Native HTTPS HuggingFace downloader + GPU BF16 → NVFP4 expert packer (zero Python)
- `build/apps/inspect/autobrane-inspect` — Hardware probe + checkpoint family auto-detector
- `build/apps/bench/autobrane-bench` — Throughput benchmark CLI

Individual model families can be toggled via CMake options (`-DENABLE_QWEN4=ON`, `-DENABLE_NEMOCHONK=ON`, `-DENABLE_DEEPSEEK=ON`, `-DENABLE_MUSE=ON`, `-DENABLE_INKLING=ON`, `-DENABLE_BRAID=ON`, `-DENABLE_CASCADE=ON`, `-DENABLE_SIDECAR=ON`).

### 2. First-Time Setup for NVIDIA Nemotron Cascade 3 (Zero Python)

Download `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` and build the ~15.5 GB GPU-resident NVFP4 expert pack directly via CLI or the Studio Telemetry/Loader page:

```bash
./build/apps/pack/autobrane-pack \
  --repo nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --dir ~/.local/share/autobrane/models/Nemotron-Labs-Cascade-3-30B-A3B
```

(Set `HF_TOKEN` if pulling gated repositories. Stock BF16 3-tier streaming also works with zero conversion.)

### 3. Native Qt6 Quick Desktop Studio

```bash
cd studio
./bin/build
./bin/test
./bin/install   # Builds & installs Arch package (app launcher + CLI + systemd unit)
```

---

## Running as a Drop-In `vram-swap-proxy` Replacement

1. Copy [config/autobrane.example.yaml](config/autobrane.example.yaml) to `~/.config/autobrane/config.yaml` and point `profiles.*.model_dir` to your local checkpoints.
2. Start directly:
   ```bash
   ./build/apps/serve/autobrane-serve --config ~/.config/autobrane/config.yaml
   ```
   Or install & enable the user service [systemd/autobrane-serve.service](systemd/autobrane-serve.service):
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now autobrane-serve.service
   ```
