# Autobrane Studio

Native Qt6 Quick Omarchy desktop studio for Autobrane multi-model inference, Xenobrane cross-model alignment, and universal mechanistic interpretability.

## Using the studio

Choose Xenobrane or a model from the logo bar. Hover over a logo for its name and shortcut, or over the server status for hardware details. Each workspace uses a softer version of its model palette, with the original colors on model markers and traces. Small badges track pinned concepts, steering vectors, and loaded vocabulary packs.

- **Build & atlas** aligns two to seven models against the same probes. Switch between mutual 25-nearest-neighbor overlap and linear CKA. The mean excludes self-comparisons. Hover over a cell for its pair and precise score. The labeled preview uses sample data. Opening an XBRN v2 file reads its saved alignment matrices locally.
- **Multi-model flight** and **Autobrane** share camera presets, globe and flat views, a full layer stack, and an optional legend. Use **Inspector** to make room for the surface. **Adjust** opens the display sliders. Hover over a ranked concept to locate it, click to highlight it, or use **+** to add a sculpt pin. **Sculpt & port pins** transfers pins to selected model workspaces.
- **Telemetry** shows memory use, throughput, per-token perplexity, and live output. **Model setup** opens the download and NVFP4 controls. **Configure** reveals the runtime settings. Pending changes and active setup jobs stay visible.
- **Affect lab**, **Lens lab**, **Space**, and **Console** provide steering, logit and Jacobian analysis, vocabulary exploration, and server diagnostics. Braid also has **Selves** and **Links** for per-stream controls.

### Reading a flight

The view selector sits above the flight. Switching views keeps the same tokens, depth, playback position and steering pins. Hover a concept for its score. Click its name to keep tracking it as the ranking changes. Selecting a concept highlights it without altering the inference.

| View | What to look for |
| --- | --- |
| **3D** | Follow the surface and neighboring layers in space. The lighter mesh marks the leading concept on an unobstructed surface. **Camera** includes **Planet**, the four viewpoints and **Dense mesh** for the original wire density. |
| **Map** | Locate concepts at their atlas coordinates. Contours encode relative surface height. Label values are concept cosines. In Xenobrane difference modes the colors show the signed terrain contrast while the callouts still refer to the focused model or consensus. |
| **Layers** | Follow one concept across the sampled layers. The line shows its cosine at each tap and Δ is the last score minus the first. Click a cell to move to that depth. Xenobrane samples each trace at the same fractional depth. |
| **Models** | Compare visible Xenobrane models at the selected fraction of the token sequence and depth. Bars show the selected concept and the range is the highest score minus the lowest. Click a column to focus a model, or click it again for the consensus. Hover for the model’s token and layer. Relative alignment can pair different tokens. |

The matrices use a fixed cosine scale from −1 (coral) through zero to +1 (teal). Their rows follow the current ranking, including any local sculpt preview. Cells and profiles use the recorded, smoothed projection before that preview. A high cosine indicates a match with an atlas direction. Testing its effect on output requires an intervention, such as comparing a steered replay with a control.

In the map and matrices, Shift-click a concept to add an excitation pin and right-click to add an ablation pin. Scroll to change depth. The **Inspector** retains the controls relevant to the selected view.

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
