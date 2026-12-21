# Autobrane Studio

Native Qt6 Quick Omarchy desktop studio for Autobrane multi-model inference, Xenobrane cross-model alignment, and universal mechanistic interpretability.

## Features

- **Model-Logo Tab Bar + Exact Runner Themes**: Top-level logo-only tabs (`Xenobrane`, `Qwen 4`, `Mistral NemoChonk`, `DeepSeek-V4.1`, `Meta Muse Glimmer 1.5`, `Inkling-2`, `Braid Toroid`, `NVIDIA Nemotron Cascade 3`) with live status dots, armed-pin badges, and smooth per-tab palette transitions.
- **Hardware-Agnostic Telemetry**: Dynamically renders primary GPU, optional sidecar GPU, host RAM, and cache metrics from `GET /v1/hardware` and `GET /status` with zero hardcoded hardware names.
- **Xenobrane Studio**: Build cross-model `.xbrn2` bundles via GPU Procrustes, inspect Mutual-25NN & Linear CKA Grand Matrices, compare 2–7 models simultaneously in 3D Globe / Flat Brane (`Overlay All`, `A − B`, `A − Xenobrane`), and sculpt/port `+β / -β` pins straight into model tabs.
- **Universal Mechanistic Interpretability**: Per-model `AUTOBRANE` cortical brane stack, `AFFECT LAB`, `LENS LAB` (`LogitLensCanvas`, GPU JVP `JacobianLensCanvas`, and modular live `LensWidgetItem` canvas), `SPACE` 3D vocabulary manifold, `CONSOLE`, and Braid-exclusive `SELVES` & `LINKS` labs.

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `1` | Switch to Xenobrane Multi-Model Studio |
| `2` – `8` | Switch to Model Tabs 1–7 |
| `Ctrl+R` | Refresh server status, hardware, and bundles |
| `?` | Toggle keyboard shortcuts overlay |
| `Esc` | Close active overlay |
| `Q` | Quit Autobrane Studio |

## Build, Test, and Install

```sh
./bin/build
./bin/test
./bin/install
```
