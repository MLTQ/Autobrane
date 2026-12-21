# Autobrane Studio

Native Qt6 Quick Omarchy desktop studio for Autobrane multi-model inference, Xenobrane cross-model alignment, and universal mechanistic interpretability.

## Using the studio

Choose Xenobrane or a model from the logo bar. Hover over a logo for its name and shortcut, or over the server status for hardware details. Model colors identify the active workspace. Small badges track pinned concepts, steering vectors, and loaded vocabulary packs.

- **Build & atlas** aligns two to seven models against the same probes. Switch between mutual 25-nearest-neighbor overlap and linear CKA. The mean excludes self-comparisons. Hover over a cell for its pair and precise score. The labeled preview uses sample data. Opening an XBRN v2 file reads its saved alignment matrices locally.
- **Multi-model flight** and **Autobrane** share camera presets, globe and flat views, a full layer stack, and an optional legend. Use **Inspector** to make room for the surface. **Adjust** opens the display sliders. Hover over a ranked concept to locate it, click to highlight it, or use **+** to add a sculpt pin. **Sculpt & port pins** transfers pins to selected model workspaces.
- **Telemetry** shows memory use, throughput, per-token perplexity, and live output. **Model setup** opens the download and NVFP4 controls. **Configure** reveals the runtime settings. Pending changes and active setup jobs stay visible.
- **Affect lab**, **Lens lab**, **Space**, and **Console** provide steering, logit and Jacobian analysis, vocabulary exploration, and server diagnostics. Braid also has **Selves** and **Links** for per-stream controls.

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `1` | Switch to Xenobrane Multi-Model Studio |
| `2` – `8` | Switch to Model Tabs 1–7 |
| `Space` | Start or stop the server |
| `L` / `R` | Load or unload the selected model / restart the server |
| `O` | Expand or collapse live output |
| `0` | Reset steering strengths |
| `Ctrl+I` | Toggle the flight inspector |
| Wheel / `Ctrl` + wheel | Scrub through layers in full stack / zoom |
| `Shift` + click / right-click | Add an excitation pin / add an ablation pin on Xenobrane |
| `Ctrl+R` | Refresh server status, hardware, and bundles |
| `?` | Toggle keyboard shortcuts overlay |
| `Esc` | Close active overlay |
| `Q` | Quit Autobrane Studio |

## Build, Test, and Install

```sh
./bin/build
./bin/test
./build/autobrane  # Run the local build
./bin/install      # Optional system installation
```

To save the Qt test screenshots in a separate folder, set `AUTOBRANE_SCREENSHOT_DIR` when running `./bin/test`. The test suite uses an isolated tap socket and local fixtures. The tests for live taps and SelfIE require local sockets.
