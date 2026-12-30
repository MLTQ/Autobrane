<p align="center">
  <img src="docs/assets/banner.png" alt="Autobrane — Unified Inference & Mechanistic Interpretability Observatory" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/logo.svg" alt="Autobrane Logo" width="44" align="absmiddle"/>
  &nbsp;&nbsp;
  <strong>100% Native C++20 / CUDA / cuSOLVER + Qt6 Quick — Zero Python, Zero Trainers</strong>
</p>

<p align="center">
  <a href="#supported-model-families">Models</a> ·
  <a href="#observatory-capabilities">Capabilities</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#build--test">Build &amp; Test</a> ·
  <a href="#hardware-baseline--optionality">Hardware</a> ·
  <a href="docs/high_d_branes_and_living_concept_library.md">Design Notes</a> ·
  <a href="docs/control_branes.md">Control-Branes</a> ·
  <a href="docs/unified_tap_protocol.md">Unified Tap</a>
</p>

---

**Autobrane** unifies seven custom CUDA LLM, VLM, and Toroidal inference runtimes, an automatic `0 B` VRAM swap coordinator (drop-in replacement for `vram-swap-proxy`), a GPU-accelerated cuSOLVER **Xenobrane** cross-model consensus builder, an **Activation-Guided Loom**, a full **Causal Lens Suite** (Swap activation patching, exact Logit Race, Thought Chain causal graphs, Logit Lens + 3D J-Volume, and GPU-JVP Jacobian Lens), and a multi-themed native **Qt6 Quick** desktop observatory into a single zero-Python codebase.

---

## Observatory Capabilities

- **256D Autobrane Cortical Terrain & Live Sculpting** — Projects live hidden states $h \in \mathbb{R}^H$ via depth-indexed ridge maps ($W_{\text{PK}}$) onto a 256D 10,000-concept manifold rendered as a real-time 2.5D cortical stack (`Flat Brane` / `3D Planet`, upper/lower depth ghost layers, and exact Out-Of-Brane $h_\perp$ energy readout). Drop and lock **Sculpt Pins** lifted via $W_{\text{PK}}^+$ to steer or directionally ablate concepts during live generation, or **`Alt+Click`** any coordinate in 3D or 2D to interpret that exact interpolated point via **SelfIE**.
- **Living Representations (`ξ` Atoms)** — Discovers and tracks non-verbal / xeno concepts (`ξ`) that lie outside the 10k lexical concept bank, validated by held-out AUROC and orthogonal causal controls, with persistent cross-session storage.
- **Xenobrane Cross-Model Observatory & Group SelfIE** — Builds shared multi-model concept manifolds (`XBRN v2`, default **10,000 concepts · 256D**) natively in C++/cuBLAS/cuSOLVER using 2-pass Leave-One-Family-Out (LOFO) + Generalized Procrustes alignment across all seven architectures. Run the same prompt through multiple models side-by-side, inspect alignment metrics (CKA / MNN25), click any coordinate for **Group SelfIE** across visible models, and port pinned activations back into any target model's Autobrane.
- **Decision Lab (Zero-Output-Token PMI Calibrator & Auto-Think Router)** — Turns any loaded model into a calibrated batch classifier/rubric engine (`POST /v1/decisions`, `output_tokens = 0`, KV-prefix reuse) using surface-variant LogSumExp pooling, cached null-context **PMI debiasing** ($\ell(y_k \mid x) - \ell(y_k \mid \text{"N/A"})$) with side-by-side Raw vs. PMI comparison bars, full-vocab `valid_mass` guardrails, 60fps client-side temperature scrubbing, and a live **Continuous Auto-Think Router** (`GET/POST /v1/auto_think`, `/v1/auto_think/probe`).
- **Activation-Guided Loom** — Interactive branching DAG with multi-turn follow-ups, multi-sample temperature rollouts, non-destructive text injection/rewriting, and a 5-lane **Sparse Stratified Activation Ribbon** (`L0 Emitted`, `L1 Rivals`, `L2 Vetoed`, `L3 Latent / ξ`, `L4 Epistemic OOB Split`). Click any transcript word to jump the ribbon, fork counterfactual knockouts/rescues with matched-norm random controls, export any single lineage chain into **3D Autobrane flight** (`Move to Autobrane`), or launch **Thought Chain** / **Logit Race** directly on any bifurcation.
- **Unified Causal Lens Suite (Integrated with 256D Branes & `ξ`)** — Run one shared prompt across all single-prompt lenses automatically:
  - **Swap (Interchange Activation Patching)** — Contrastive `(layer × token)` causal recovery heatmap with a 3-way causal subspace toggle (`FULL Δh` | `256D BRANE` | `OOB h⊥`), cell-level risen/fallen Brane concept deltas, and 1-click **Arm Diff as Sculpt Pin**.
  - **Logit Race** — Exact telescoping linear residual-ledger 2D margin walk (`margin(win − r1)` vs `margin(win − r2)`) decomposed layer-by-layer into 256D Brane vs `h⊥` OOB vs `ξ` atom contributions.
  - **Thought Chain** — Nominates persistent verbal thoughts, verified `ξ` atoms, and 256D Brane probes; runs multi-layer stream knockouts with analytical same-position geometry subtraction and `2×` matched-norm random controls; overlays verified causal arcs directly onto the **3D Autobrane** terrain.
  - **Logit Lens & 3D J-Volume + GPU-JVP Jacobian Lens** — Click-to-pin token rank heatmaps, interactive orbitable 3D `pos × layer × rank` voxel volume with golden probability spine, and singular-value / Lyapunov contraction spectra.
- **Vocabulary Space & View C (`ξ` Elevation)** — Interactive 262K-token 3D UMAP vocabulary explorer (`A3` / `A3L` / `A2`) with live generation traces plus **View C (`ξ ELEV`)**, lifting non-verbal `ξ` atoms vertically above the 2D verbal floor by their exact cosine distance ($1 - \max_w \cos(\xi, w)$) to the nearest word.
- **Runtime LoRA, Control-Branes & Affect Lab** — Live steering vector banks, hot-swappable runtime LoRA adapter scaling (Qwen 4, Meta Muse Glimmer 1.5, Inkling-2), and training-free **Bures-Wasserstein Optimal-Transport Control-Branes** (`GET/POST /v1/control_brane`, fused CUDA kernel + calibrated drift gate + Studio `CB` drawer & live 3D flow-field quiver overlay; see [Control-Branes report](docs/control_branes.md)).
- **Unified Binary Telemetry Tap (v1)** — Self-describing, versioned read-only `AF_UNIX SOCK_SEQPACKET` multi-subscriber stream (`/tmp/autobrane-taps-pub.sock`, plus legacy Studio `SOCK_DGRAM`) carrying `IMET` stream-start metadata (`model_id`, `num_layers`, `hidden_dim`, `tap_layers[]`), `ITAP`/`IXEN` BF16 residuals, `ITOK` token IDs, per-token `ILOG` logit uncertainty scalars (`H`, `top1_prob`, `top2_margin`, `varentropy`, `eff_temp`), optional 256D `IXPK` (`W_PK`) projections, and reserved optional `IATN` attention-band masses across all 8 backends (see [Unified Tap Protocol](docs/unified_tap_protocol.md) and [`scripts/tap_subscribe.py`](scripts/tap_subscribe.py)).

---

## Gallery

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/autobrane_causal_arcs.png" alt="3D Autobrane with Causal Thought Chain Arcs"/>
      <br/><sub><strong>Autobrane 3D Cortical Stack</strong> — Loom lineage flight + glowing verified Thought Chain causal arcs &amp; Sculpt pins</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/xenobrane_observatory.png" alt="Xenobrane Multi-Model Observatory"/>
      <br/><sub><strong>Xenobrane Observatory</strong> — Cross-model Procrustes flight and concept pin porting across architectures</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/activation_loom.png" alt="Activation-Guided Loom"/>
      <br/><sub><strong>Activation-Guided Loom</strong> — Interactive branching DAG, clickable transcript, and 5-lane Stratified Activation Ribbon</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/lens_swap_brane.png" alt="Swap Interchange Activation Patching"/>
      <br/><sub><strong>Swap × 256D Brane</strong> — Subspace-isolated causal recovery (<code>FULL Δh</code> | <code>256D BRANE</code> | <code>OOB h⊥</code>) &amp; Sculpt pin arming</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/lens_logit_race.png" alt="Logit Race 2D Margin Walk"/>
      <br/><sub><strong>Logit Race</strong> — Exact linear residual-ledger 2D margin walk with per-layer Brane vs OOB &amp; <code>ξ</code> attribution</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/lens_thought_chain.png" alt="Thought Chain Causal Graph"/>
      <br/><sub><strong>Thought Chain</strong> — Multi-layer stream knockouts, hover-to-lesion sparklines, and <code>2×</code> random-direction controls</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/logit_3d_volume.png" alt="Logit Lens 3D J-Volume"/>
      <br/><sub><strong>Logit Lens 3D J-Volume</strong> — Orbitable <code>pos × layer × rank</code> probability landscape with golden target spine</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/space_xi_elevation.png" alt="Space View C xi Elevation"/>
      <br/><sub><strong>Space View C (<code>ξ</code> Elevation)</strong> — Non-verbal <code>ξ</code> atoms elevated above the 2D UMAP vocabulary floor</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/decision_lab_pmi.png" alt="Decision Lab Raw vs PMI Calibrator"/>
      <br/><sub><strong>Decision Lab (0 Output Tokens)</strong> — Batch rubric scoring with side-by-side Raw vs. Null-Context PMI debiasing &amp; <code>valid_mass</code></sub>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/autothink_router.png" alt="Continuous Auto-Think Router Studio"/>
      <br/><sub><strong>Continuous Auto-Think Router</strong> — 5-tier effort rubric mapped continuously to a thinking-token budget with live curve simulation</sub>
    </td>
  </tr>
</table>

---

## Supported Model Families

| Tab | Model Family | Backend Key | Key Kernel Stack |
| --- | --- | --- | --- |
| 0 | **Xenobrane** (Cross-Model Observatory) | `xenobrane` | Native C++/cuBLAS/cuSOLVER 2-pass LOFO + Generalized Procrustes + `XBRN v2` + `W_PK+` pin porting |
| 1 | **Qwen 4** | `qwen4` | 4-stream GR HC, GDN, QSA 4-tok indexer + VMM/slab, CPU-mmap PLE, NVFP4/OQ3/VQ2 MoE, DFlash2/DMTP, Qwen4-VL Vision, `LoopExtension` |
| 2 | **Mistral NemoChonk** | `nemochonk` | 3-stream Wide Residual, GDP, DSA Sparse MQA + VMM KV, Shortcut Latent MXFP4 MoE (`dp4a` + INT8 TC + AVX2 + optional L1B peer), Fast Partial-MTP |
| 3 | **DeepSeek-V4.1** | `deepseek_v4` | 4-stream Sinkhorn-20 HC, Compressed Latent MLA + 2-level indexer, RHT + RTR + Hot-MXFP4 3-tier cache, NVMe Engram, LM6 head, DSpark |
| 4 | **Meta Muse Glimmer 1.5** | `muse_glimmer` | W4A8 MMA, DFlash2 block-16 drafter, Q4/FP8/BF16 KV rings, 50-layer ViT-G/14 vision encoder |
| 5 | **Inkling-2** | `inkling` | 3–18× Macro-Breath looped decoder (`LoopExtension`, rank-256 GPU Procrustes + Halpern bridge), TQ4/LoopDelta-TQ/BMS KV, DSpark, ViT-20 vision, ModalityBus, runtime MoE/dense LoRA |
| 6 | **Choir Toroid** | `choir` | Pure C++20/CUDA, 40L Block AttnRes 2-step Simplex Energy Routing, `StrandDelta`, `StrandLink`, `StrandMerge`, Selves & Links |
| 7 | **NVIDIA Nemotron Cascade 3** | `nemotron_cascade` | Hybrid Mamba-2 (`M`) + NoPE GQA (`*`) + ReLU² 128-expert top-6 MoE (`E`) with built-in native HTTPS downloader & GPU BF16 → NVFP4 first-time packer |

---

## Hardware Baseline & Optionality

Autobrane discovers your hardware dynamically at runtime via `cudaGetDeviceProperties`, `cudaMemGetInfo`, and `/proc/meminfo`:

- **Target baseline**: Any workstation with at least a **24 GB+ primary CUDA GPU** (`sm_89` or `sm_120a`) and **48–64 GB host RAM**.
- **Optional Sidecar GPU**: When a second CUDA GPU (`sm_75+`) is detected and enabled in config/UI, backends automatically leverage it for split-attention KV caching (`enable_sidecar_kv`) and/or Tier 1B remote expert pooling (`enable_sidecar_l1b`). On single-GPU workstations, all sidecar paths gracefully hide/disable.
- **Optional Striped NVMe Streaming**: Configure one or more fast directories in per-model `models[].nvme_stripe_dirs` (see [config/autobrane.example.yaml](config/autobrane.example.yaml)) for parallel `O_DIRECT` + `io_uring` L3 expert streaming.

---

## Build & Test

### Prerequisites

- Linux x86_64/aarch64 with C++20 compiler (`g++` / `clang++`), **CMake ≥ 3.28**, **Ninja**, and **NVIDIA CUDA Toolkit** (`nvcc`, `cuBLAS`, `cuSOLVER`)
- Native libraries: `libcurl`, `openssl`, `sqlite3`, `zlib`, `yaml-cpp`, and optional `liburing` (for `O_DIRECT` NVMe striping)
- For the desktop Studio: **Qt 6** (`qt6-base`, `qt6-declarative`, `qt6-svg`, `qt6-wayland` / `qmake6`)

### 1. Native Engine, Daemon & CLI Tools (C++20 + CUDA)

```bash
cmake --preset release
cmake --build --preset release -j$(nproc)
ctest --preset release --output-on-failure -V
```

Produces:
- `build/apps/serve/autobrane-serve` — Unified daemon (`:8010` master + optional legacy compatibility ports `:8011`, `:8013`–`:8015`, `:8017`–`:8019`, `0 B` VRAM swap mutex)
- `build/apps/ctl/autobrane-ctl` — CLI (`status`, `swap`, `load`, `unload`, `models`, `hardware`, `bundles`, `lora*`, `loop`, `loop-set`, `loop-calibrate`, `affects*`)
- `build/apps/pack/autobrane-pack` — Native HTTPS HuggingFace downloader + GPU BF16 → NVFP4 expert packer + SSPC v1 Space builder (zero Python)
- `build/apps/inspect/autobrane-inspect` — Hardware probe + checkpoint family auto-detector
- `build/apps/bench/autobrane-bench` — Throughput benchmark CLI

Individual model families can be toggled via CMake options (`-DENABLE_QWEN4=ON`, `-DENABLE_NEMOCHONK=ON`, `-DENABLE_DEEPSEEK=ON`, `-DENABLE_MUSE=ON`, `-DENABLE_INKLING=ON`, `-DENABLE_CHOIR=ON`, `-DENABLE_CASCADE=ON`, `-DENABLE_SIDECAR=ON`).

### 2. First-Time Setup for NVIDIA Nemotron Cascade 3 (Zero Python)

Download `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` and generate the ~15.5 GB GPU-resident NVFP4 expert pack directly via CLI or the Studio Telemetry/Loader page:

```bash
./build/apps/pack/autobrane-pack \
  --repo nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --dir ~/.local/share/autobrane/models/Nemotron-Labs-Cascade-3-30B-A3B
```

(Set `HF_TOKEN` if pulling gated repositories. Stock BF16 3-tier streaming also works with zero conversion.)

### 3. Prebaked 10K · 256D Xenobrane, Autobrane Packs & Concept Bank

The **Full Human Knowledge 10K concept label set** (`data/probes/full_human_knowledge_10000.json`, 10,000 concepts across 20 domains, plus the 1K fast subset `data/probes/full_human_knowledge_1000.json`) is bundled directly in this repository and auto-discovered by `autobrane-serve`.

To explore the **prebaked 10,000-concept · 256D Xenobrane & Autobrane packs** immediately without re-extracting activations from every model, run the zero-dependency fetcher (downloads verified SHA-256 assets from [GitHub Releases](https://github.com/MLTQ/Autobrane/releases/tag/v0.1.0) into `~/.local/share/autobrane`):

```bash
./scripts/fetch-prebaked-branes.sh --all
# Or fetch only the shared 5-model Xenobrane or specific models:
./scripts/fetch-prebaked-branes.sh --xenobrane-only
./scripts/fetch-prebaked-branes.sh --models qwen4,cascade
```

| Release Asset (`v0.1.0`) | Size | Coverage |
| --- | --- | --- |
| `frontier_xenobrane_10k_256d.xbrn2` | 353 MB | 5-model aligned 10K · 256D Xenobrane (`qwen4`, `nemochonk`, `deepseek`, `muse`, `cascade`) |
| `qwen4-frontier_xenobrane_10k_256d-autobrane.bin` | 19 MB | Qwen 4 — 10K · 256D Autobrane (`XBRN v1`) |
| `cascade-frontier_xenobrane_10k_256d-autobrane.bin` | 32 MB | NVIDIA Nemotron Cascade 3 — 10K · 256D Autobrane (`XBRN v1`) |
| `nemochonk-frontier_xenobrane_10k_256d-autobrane.bin` | 35 MB | Mistral NemoChonk — 10K · 256D Autobrane (`XBRN v1`) |
| `deepseek-frontier_xenobrane_10k_256d-autobrane.bin` | 51 MB | DeepSeek-V4.1 — 10K · 256D Autobrane (`XBRN v1`) |
| `muse-frontier_xenobrane_10k_256d-autobrane.bin` | 63 MB | Meta Muse Glimmer 1.5 — 10K · 256D Autobrane (`XBRN v1`) |
| `choir-fhk-10k-autobrane.bin` | 6.4 MB | Choir Toroid 520M — 10K Autobrane (`XBRN v1`) |

### 4. Native Qt6 Quick Desktop Studio

```bash
cd studio
./bin/build
./bin/test
./bin/install   # Builds & installs Arch package (app launcher + CLI + probes + systemd unit)
```

---

## Running as a Drop-In `vram-swap-proxy` Replacement

1. Copy [config/autobrane.example.yaml](config/autobrane.example.yaml) to `~/.config/autobrane/config.yaml` and point each `models[].model_dir` entry to your local checkpoints.
2. *(Optional)* Run `./scripts/fetch-prebaked-branes.sh --all` to install the prebaked 10K · 256D Xenobrane & Autobrane packs (and copy `data/probes/full_human_knowledge_10000.json` into `~/.local/share/autobrane/probes/`). You can also refit any model's 10K · 256D pack natively from the Studio **Build/Refit pack** button.
3. Start directly:
   ```bash
   ./build/apps/serve/autobrane-serve --config ~/.config/autobrane/config.yaml
   ```
   Or install the engine binaries + systemd user service [systemd/autobrane-serve.service](systemd/autobrane-serve.service) (installed automatically by `studio/bin/install` on Arch, or copy manually on other distros):
   ```bash
   install -Dm755 build/apps/serve/autobrane-serve ~/.local/bin/autobrane-serve
   install -Dm644 systemd/autobrane-serve.service ~/.config/systemd/user/autobrane-serve.service
   # Edit ExecStart= in ~/.config/systemd/user/autobrane-serve.service if installed outside /usr/bin
   systemctl --user daemon-reload
   systemctl --user enable --now autobrane-serve.service
   ```

---

## License

Released under the [MIT License](LICENSE).
