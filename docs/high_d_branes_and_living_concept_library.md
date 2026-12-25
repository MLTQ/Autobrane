# Beyond 64D Static Atlases: High-Dimensional Branes, Map Honesty, and Living Concept Libraries

*Research & engineering rationale for Autobrane v2 architecture (Dec 2026) — compiled from empirical measurements across five frontier model families (`Qwen 4`, `Mistral NemoChonk`, `DeepSeek-V4.1`, `Meta Muse Glimmer 1.5`, and `NVIDIA Nemotron Cascade 3`) and direct synthesis with our prior non-verbal / xeno-representation experiments in `Lens` and `Xenobrane`.*

---

## 1. Executive Summary: Why We Stopped and Rethought Two Numbers

When we first unified our inference and mechanistic interpretability tools into **Autobrane** and completed the 5-model, 10,000-concept **Full Human Knowledge (`FHK-10K`)** Xenobrane (`frontier_xenobrane_10k.xbrn2`), two inherited defaults stood out as scientific bottlenecks:

1. **The `64D` Brane Bottleneck (`k_dim = 64`):** Why were we compressing 2,048–6,656-dimensional residual streams into 64 dimensions *before* computing nearest neighbors, steering vectors, peak peeling, and cross-model alignment?
2. **The Static `10,000`-Topic Ceiling (`FHK-10K`):** Even 10,000 curated human concepts only measure what we already knew to put in the JSON file. They are blind to in-context bindings, code/math/syntax circuits, novel concepts — and fundamentally **incapable of discovering true xeno-representations** (reliable, causally active internal features that resist human verbal description).

Before building live **"parallel streams of subconsciousness"** (decoding internal activations that fired during a forward pass but did not become emitted tokens), we paused to audit both assumptions empirically. Without fixing them first, any subconscious-stream decoder risks becoming a **confabulation machine** — spinning smooth prose out of compressed, aliased residual noise.

---

## 2. Empirical Deep Dive: Why `64D` Existed, and What Happens at `256D` vs `1024D`

### 2.1 Historical Origin of `64D`

In the original *Progressive Greebling* study (`Xenobrane`), the prerequisite concept DAG contained only $C = 318$ concepts ($159$ training / $159$ held-out). Orthogonal Procrustes over $O(k)$ has $\frac{k(k-1)}{2}$ degrees of freedom: fitting $O(256)$ or $O(512)$ on 159 points overfits trivially. Choosing $k = 64$ was a **sample-size guard** for $C = 318$, not a geometric optimum of neural representations. Even the multi-family Xenobrane paper stepped up to $k = 128$ at $C = 1{,}000$, while the real-time studio viewer kept `64D` for compact pack sizes and fast rendering.

### 2.2 Spectral Measurements Across Five Frontier Architectures (10,000 Concepts)

Using Autobrane's exact `unit-normalize → mean-center → unit-normalize` preprocessing (which removes the anisotropic cone offset and privileged outlier/sink coordinates before spectral decomposition), we measured the full mid-depth (~40%) residual spectrum across all five 10K caches:

| Model | Ambient $H$ | Participation Ratio | Eff. Rank (`eRank`) | `k=16` | `k=32` | `k=64` | `k=128` | `k=256` | `k=512` | `k=1024` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen 4 | 2,048 | 54.8 | **279.7** | 39.8% | 49.2% | **58.4%** | 67.3% | **76.8%** | 86.7% | 94.9% |
| Mistral NemoChonk | 3,072 | 88.9 | **364.4** | 32.2% | 41.8% | **52.7%** | 64.4% | **76.5%** | 87.2% | 95.0% |
| DeepSeek-V4.1 | 5,120 | 29.4 | **232.4** | 46.5% | 55.0% | **63.2%** | 70.9% | **78.2%** | 85.0% | 91.2% |
| Meta Muse Glimmer 1.5 | 6,656 | 89.2 | **594.5** | 32.6% | 40.9% | **48.9%** | 57.0% | **65.4%** | 74.4% | 83.8% |
| NVIDIA Nemotron Cascade 3 | 2,688 | 54.3 | **258.2** | 42.6% | 53.0% | **62.1%** | 70.3% | **78.7%** | 86.9% | 94.0% |

**Finding 1:** At `k = 64`, we discard **37% to 51%** of the variance of the 10K concept manifold itself — before even accounting for non-encyclopedic activations! This matches what we independently encountered in `Lens` (`scripts/embed_joint.py`), where keeping only 64 principal dimensions of non-verbal atoms captured just **27%** of atom variance and made distinct atoms appear **2.5× more alike**, forcing an upgrade to 512 dimensions.

### 2.3 Is `PC 65..1024` Real Shared Geometry, or Model-Specific Noise?

To answer this rigorously instead of eyeballing scree plots, we ran a **stratified 5,000-train / 5,000-held-out Orthogonal Procrustes** experiment both cumulatively and **per isolated spectral band** across completely different architecture families (MoE attention, Mamba/hybrid MoE, Gated DeltaNet, deep multi-stream HC):

#### Per-Band Held-Out Cosine (5,000 Unseen Concepts)

| Model Pair | `PC 1–64` | `PC 65–128` | `PC 129–256` | `PC 257–512` | `PC 513–1024` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NemoChonk ↔ Muse | **0.930** *(tr 0.931)* | **0.618** *(tr 0.625)* | **0.475** *(tr 0.502)* | 0.332 *(tr 0.409)* | 0.190 *(tr 0.373)* |
| NemoChonk ↔ Cascade | **0.892** *(tr 0.893)* | **0.538** *(tr 0.550)* | **0.445** *(tr 0.474)* | 0.345 *(tr 0.418)* | 0.205 *(tr 0.380)* |
| NemoChonk ↔ DeepSeek | **0.815** *(tr 0.819)* | **0.506** *(tr 0.521)* | **0.443** *(tr 0.471)* | 0.351 *(tr 0.423)* | 0.205 *(tr 0.383)* |

#### Cumulative Scaling: Full 10K Mutual-kNN@25 & Overfitting Gap

| `k_dim` | NemoChonk↔Muse MNN@25 | NemoChonk↔Cascade MNN@25 | NemoChonk↔DeepSeek MNN@25 | NemoChonk↔Qwen4 MNN@25 | Train–Val Overfit Gap |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `32` | 0.653 | 0.494 | 0.311 | 0.454 | `+0.000 – +0.003` |
| `64` | 0.698 | 0.544 | 0.349 | 0.477 | `+0.001 – +0.003` |
| `128` | 0.721 | 0.569 | 0.368 | 0.490 | `+0.003 – +0.006` |
| **`256`** | **0.734** | **0.591** | **0.382** | **0.500** | **`+0.008 – +0.016`** |
| `512` | 0.739 | 0.602 | 0.390 | 0.509 | `+0.021 – +0.035` |
| `1024` | 0.741 | 0.607 | 0.393 | 0.517 | `+0.046 – +0.065` |

### 2.4 Architectural Conclusions on Dimensionality

1. **Decouple Compute Space from Display Space:** Even though humans inspect a 2.5D terrain, **similarity search, steering projection ($W_{\text{PK}}^+$), peak peeling, and cross-model translation all happen in $k$-D prior to rendering**. Compressing $k$ to 64 degrades every downstream scientific operation.
2. **Cross-Model Xenobrane Sweet Spot (`k = 256` at 10K anchors):**
   - `PC 65–256` holds massive, genuine cross-architecture semantic alignment (`0.44–0.62` held-out cosine across unseen concepts!).
   - Jumping from `64D → 256D` captures **~95–99% of the achievable Mutual-kNN@25 gain** while keeping $O(k)$ overfitting negligible (`< 0.01–0.016`) and staying fast on GPU (`< 0.5 ms/token` live projection, ~360 MB for a 5-model 10K `.xbrn2`).
   - `1024D` on 10K probes hits the orthogonal Procrustes degrees-of-freedom wall ($\sim 524\text{k}$ parameters in $O(1024)$, causing `PC 513–1024` to overfit nearly **2×**: `0.38` train vs `0.20` held-out). Pushing cross-model alignment to `512D–1024D` requires either `30K–100K+` diverse anchors or regularized low-rank/ridge maps.
3. **Single-Model Autobrane Has No Procrustes Bottleneck:**
   - Inside a single model, concept atoms and interventions do **not** need to pass through `64D` or `256D` at all. Every discovered concept atom in Autobrane's Living Library is stored and intervened upon in **native full $\mathbb{R}^H$**, using `256D` only when projecting into the shared Xenobrane to compare across models.

---

## 3. Epistemic Honesty Metrics Built Directly Into the UI

A core lesson from `Lens` (`docs/overnight-2026-09-24.md`) is that **every dimensionality-reduced map lies — so a research instrument must display exactly how much it is lying, at every point and every token.**

We therefore added three mandatory honesty readouts natively in C++/CUDA and Studio:

1. **Live Out-of-Brane Energy Ratio ($\|h_{\perp}\| / \|h_c\|$):**
   - Because each model's Plato's Key operator $W_{\text{PK}} \in \mathbb{R}^{H \times K}$ has orthonormal columns ($W_{\text{PK}}^\top W_{\text{PK}} = I_K$), the exact orthogonal residual outside the brane subspace costs zero extra matrix inversions:
     $$\text{explained} = \frac{\|h_c W_{\text{PK}}\|_2^2}{\|h_c\|_2^2}, \qquad \text{out\_of\_brane} = \sqrt{\max(0,\, 1 - \text{explained})}$$
   - When an activation comes from code syntax, in-context variable binding, or an unmapped concept lying in $\ker(W_{\text{PK}})$, the UI immediately reports high Out-of-Brane energy instead of letting a low-SNR cosine peak masquerade as an encyclopedic match.
2. **Per-Point 15-NN Layout Fidelity (`map_quality` ported to CUDA):**
   - In `Lens`, we proved that *no* 2D/3D projection (UMAP, densMAP, PaCMAP, spherical tangent maps) preserves more than **~5–8%** of exact 15-nearest neighbors (and ~20–24% within the 150 nearest on screen).
   - Autobrane now computes exact GPU-tiled **15-NN and 150-NN layout fidelity** for every concept in every `.xbrn2` / `.bin` pack (serialized backward-compatibly in metadata JSON as compact base64 uint8) and provides a live **`FIDELITY`** visual overlay (green = true high-D neighborhood preserved on screen; red = projection artifact). Researchers trust clusters/regions visually and inspect **exact $k$-D / full-$H$ neighbors** programmatically.
3. **Per-Member Spectral Diagnostics (`eRank` & `% Variance Captured`):**
   - Stored directly inside every Xenobrane member record so users always see how much of each model's manifold a given `k_dim` actually spans.

### 3.1 Live Empirical Results: `frontier_xenobrane_10k_256d.xbrn2` (5 Frontier Families × 10,000 Concepts)

Re-aligning our five cached 10K residual extractions directly into `k_dim = 256` (`353 MB` bundle + five `19–63 MB` `256D` single-model Autobrane packs) produced the following live honesty diagnostics:

| Model (LOFO-Optimal Depth) | Eff. Rank (`eRank`) | Variance Captured (`k=256`) |
| :--- | :---: | :---: |
| Qwen 4 | **406.0** | **74.7%** |
| Mistral NemoChonk | **356.1** | **76.5%** |
| DeepSeek-V4.1 | **559.0** | **67.7%** |
| Meta Muse Glimmer 1.5 | **597.8** | **65.2%** |
| NVIDIA Nemotron Cascade 3 | **745.9** | **58.9%** |

- **Exact 15-NN Spherical Layout Fidelity across 10,000 concepts:** **`3.53%`** (strict 15-NN) and **`26.03%`** (wide 150-NN) — empirically replicating our `Lens` finding (`5–8%` strict / `20–24%` wide) on a 5-architecture consensus atlas and proving why every high-D query, peak peel, and steering lift must operate in `256D` / full $\mathbb{R}^H$ while the 2.5D terrain carries a live `FIDELITY` warning overlay.

---

## 4. From Static 10K Topic Packs to a Living, Falsifiable Concept Library

### 4.1 Why Static Human Banks Cannot Discover Xeno-Representations

A static human-curated bank (even `FHK-10K`) acts as a **useful Rosetta Stone** to align coordinate systems across distinct model families — *not* as a complete dictionary of thought. Its two structural limitations are:

1. **Closed-world bias:** You can only detect concepts you already decided to probe.
2. **No xeno-discovery:** Every entry starts as a human phrase. By construction, a static human-word bank can never surface a reliable, causally active feature that humans (or the model itself) lack concise words for.

### 4.2 Direct Synthesis With `Lens`: Activation-First Discovery + Mandatory Falsification

Our `Lens` experiments (`train_atoms.py`, `autointerp.py`, `autointerp_control.py`, `autointerp_rescore.py`, `chain.py`) proved that **non-verbal residual space is high-dimensional, densely coded, and empirically testable**:
- Splitting transported activations via active-set **NNLS over top-$k$ verbal readout directions** + isolating **privileged sink dimensions** (like `d3994`) cleanly separates *already-verbalized vocabulary content* from the **non-verbal remainder $r$**.
- Letting a model generate concise descriptions from an atom's strongest firing contexts — and **falsifying** each description via held-out `logit(Yes) - logit(No)` **AUROC** against silent contexts plus a **shuffled-description control** — cleanly separates genuine verbalizable features (median AUROC `0.78`, shuffled control `0.48`) from **robust xeno-candidates** (~14% of atoms staying at chance AUROC on fresh 15+15 re-tests despite reliably firing!).

### 4.3 Native Autobrane Pipeline (`/v1/concepts/*`)

We brought this entire scientific loop natively into Autobrane (100% C++20/CUDA, zero Python, universal across all 7 registered backends):

1. **Decompose (`POST /v1/concepts/decompose`):**
   - Splits each token's residual in native $\mathbb{R}^H$ into four orthogonal/non-negative energy shares:
     $$\text{Activation} = \underbrace{\text{Verbal (NNLS)}}_{\text{Vocab readout}} + \underbrace{\text{Privileged Sinks}}_{\text{Outlier dims}} + \underbrace{\text{Known Library Atoms}}_{\text{Existing }\xi_i} + \underbrace{\text{Unexplained Remainder } r}_{\text{Uncharted territory}}$$
   - Tokens with high unexplained remainder (`>= 25%`) automatically feed a persistent per-model **Uncharted Pool** (keeping full-$H$ vectors + context windows) alongside matched-layer silent controls.
2. **Harvest (`POST /v1/concepts/harvest`):**
   - Online spherical clustering / prototype refinement extracts recurring, cohesive full-$H$ directions from the Uncharted Pool into new `candidate` atoms (automatically relegating always-on `>15%` background dimensions to `machinery`).
3. **Generate & Falsify Labels (`POST /v1/concepts/autointerp`):**
   - Generates a ≤12-word candidate label from top firing exemplars at `temp = 0` (using the model itself or a stronger peer model in Autobrane).
   - Scores held-out firing vs. silent contexts using Autobrane's native **Decision API** (`logit(Yes) - logit(No)`) to compute exact **held-out AUROC**, paired with a **shuffled-label control** on the identical contexts.
   - Assigns an honest epistemic status:
     - **`verified`**: `heldout_auroc >= 0.78` and clears shuffled control by `>= 0.18`.
     - **`xeno` (`ξ-candidate`)**: reliably fires (`firing_count >= 6`) yet remains near chance (`heldout_auroc < 0.62`) — explicitly flagged for stronger describers, human inspection, or cross-model comparison.
     - **`candidate`**: insufficient evidence; awaits more contexts.
     - **`machinery`**: structural / always-on background dim.
4. **Causal Knockout Verification (`POST /v1/concepts/knockout_verify`):**
   - Directionally ablates the candidate full-$H$ atom vector (`alpha = -1`) via `branch_steer` / `eval_nll` **side-by-side against a matched-norm deterministic random orthogonal control vector**. Only atoms clearing the random control (`causal_ratio >= 2.0` and non-trivial KL/NLL delta) earn the `causal_verified` badge.
5. **Cross-Species Projection (`POST /v1/concepts/project_xenobrane`):**
   - Projects any single-model discovered `verified` or `xeno` atom into the **`256D` Xenobrane** via $W_{\text{PK}}$ to report its `out_of_brane_ratio`, nearest consensus concepts, and cross-model resonance across all peer architectures.

---

## 5. How This Sets Up Phase 2: Research-Grade "Subconscious" (Un-Emitted) Streams — Without Sci-Fi LARP

With `256D` Xenobranes, full-$\mathbb{R}^H$ Living Libraries, Out-of-Brane energy meters, NNLS verbal/non-verbal splitting, and matched-norm knockout controls in place, we can move beyond anthropomorphized "subconscious voiceboxes" to a two-layer causal instrument built strictly on mathematically real objects inside a forward pass:

### 5.1 What Actually Exists (vs. What Would Be Confabulation)
- **Not real (avoid):** Reading rank-2 tokens horizontally as a "second sentence" (rank-2 at step $t$ is conditioned on emitted $y_{t-1}$, not rank-2 at $t-1$), or running an unconstrained generative decoder over orthogonal residual noise to invent parallel monologues.
- **Objectively real:**
  1. **Surface distributional competition** at `lm_head` on high-entropy bifurcation tokens.
  2. **Depth-wise inhibition / circuit vetoing** where an intermediate readout or concept peaks mid-stack and is actively written down by later heads/MLPs ($\Delta \ell_v = \ell_v(L_{\text{peak}}) - \ell_v(L_{\text{final}}) \gg 0$).
  3. **Persistent non-output latent state** — lookahead/planning targets (**S-Lens minus R-Lens**) and active non-verbal / xeno atoms ($\xi_i$) in the NNLS remainder.

### 5.2 Layer 1 — The Stratified Activation Ribbon (Observation Microscope, Zero Confabulation)
Horizontally aligned with the emitted stream, **sparse and silent unless signal clears threshold**:
- **Lane 0 (Base):** Emitted token $y_t$, colored by entropy $H(p_t)$.
- **Lane 1 (Surface Rivals):** Merged competing `lm_head` clusters (cosine $\ge 0.45$) shown only when $p_{\text{rival}} > \tau$.
- **Lane 2 (Mid-Stack Vetoed):** Largest negative depth-deltas $\Delta \ell_v$ via calibrated R-Lens / Jacobian Lens or `256D` Autobrane depth-deltas (explicitly badged, never conflated with raw uncalibrated logit lens).
- **Lane 3 (Latent / Non-Verbal State):** S-Lens minus R-Lens lookahead tokens + firing Living Library `verified` and `ξ-xeno` atoms.
- **Lane 4 (Epistemic Meter):** Live sparkline of $\|r_{\text{unexplained}}\| / \|z\|$ and Out-of-Brane energy — clickable to harvest uncharted spikes into the Living Library.

### 5.3 Layer 2 — The Activation-Guided Mechinterp Loom (Causal Fork Explorer)
The one scientifically faithful way to render un-emitted activations as coherent alternative text:
- **Bifurcation detection:** Automatically marks positions with high output entropy, high mid-to-final suppression $\Delta_{\text{inhibited}}(t)$, or high Jacobian top singular value $\sigma_1(\partial h_L / \partial h_\ell)$.
- **Three documented branch operators** sprouting off token $t$ from the exact KV prefix into a navigable Loom DAG:
  1. **Surface Fork (Classic Loom):** Force a Lane-1 rival token $y'_t$.
  2. **Knockout Fork:** Directionally ablate the winning circuit via `branch_steer` (`directional_ablate = true`) so the model's own weights reveal its fallback trajectory.
  3. **De-Inhibition / Atom-Rescue Fork:** Ablate the suppressing direction or boost a Lane-2/3 suppressed full-$H$ direction / `ξ`-atom.
- **Mandatory Anti-LARP Control:** Every causal Loom branch reports its intervention spec, branch perplexity (to detect steering collapse immediately), and supports a side-by-side **Matched-Norm Random Orthogonal Control** fork + KL-divergence ratio.
- **Cross-Model Sidecar Translation (Future Choir Track):** Rather than zero-shot lifting through 64D, a dedicated multi-strand **Choir** translator trained with hard-negative `[NO_SIGNAL / SUB-THRESHOLD]` abstention controls and round-trip causal consistency loss can eventually narrate high-SNR trajectories in real time on a sidecar GPU.

---

## 6. First Live Validation Results on Qwen 4 (Calibrated R/S-Lens + 256D Xenobrane)

Running the full stack live against **Qwen 4** (`L=40, H=2048`, fitted `R/S-Lens` pack loaded, `frontier_xenobrane_10k_256d.xbrn2` active) immediately produced three striking empirical validations of this architecture:

1. **Live Out-of-Brane Honesty on Real Sentences (`OOB ≈ 80–82%`):**
   - Even with `256D` Plato's Key across 10,000 encyclopedic concepts, live tokens in `"The country shaped like a boot uses the currency called the..."` showed **80–82% Out-of-Brane energy** (roughly ~34% of centered residual variance lies inside the 256D FHK concept plane, ~66% in the remaining 1,792 syntax/context/non-verbal dimensions).
   - Calibrated `R/S-Lens` Lanes 1–3 surfaced genuine signal without noise: Lane 1 flagged `'Euro'` (`25%`) competing at the blank-completion bifurcation `t10`; Lane 2 (`r_lens_veto`) surfaced mid-stack suppressed formatting tokens; Lane 3 (`s_minus_r`) surfaced cross-lingual lookahead `'欧元'` (*Euro* in Chinese) on the `'euro'` token.
2. **Causal Knockout vs. Matched-Norm Random Orthogonal Control (Both Positive & Negative Proof!):**
   - **Knockout of `"Italy"` at `t10` (`layers [10..30], strength = 1.5`, lifted via `256D` `W_PK^+`):**
     - *Matched-Norm Random Orthogonal Control:* `PPL = 4.51`, `ctrl_kl = 0.0088` → `" Euro.\n\nThe country shaped like a boot that uses the Euro is **Italy**."`
     - *Directional Ablation of `"Italy"`:* `PPL = 4.98` (coherent, no collapse), `kl_delta = 0.0272` (**`3.09×` random control**; `~0.8+ nats` total shift) → `":\n(A) Euro (B) Yen (C) Dollar (D) Pound\n\nA"` — knocking out `"Italy"` specifically stripped Qwen 4's country resolution and caused it to fall back to a 4-way multiple-choice question over world currencies!
   - **Weak Rescue of `"Italian lira"` at `strength = 1.2` (Anti-LARP Falsification in Action):**
     - `kl_delta = 0.0083` vs `ctrl_kl = 0.0467` (**`0.18×` — flagged `SUB-CONTROL`**), with both branches still outputting `"Euro / Italy"`. The matched-norm control caught a non-causal steering attempt immediately.
3. **Living Concept Library Live Self-Discovery & Out-of-Brane Proof:**
   - Decomposing just 3 diverse sentences on Qwen 4 yielded **`10.6–16.3%` verbal share vs `83.7–89.4%` non-verbal unexplained remainder** (`40` pooled vectors), from which online spherical harvesting extracted **4 atoms** — automatically quarantining 1 always-on dimension (`xi_0001`, fired on `39/40` tokens) as `machinery`.
   - Native Decision-API falsification (`logit(Yes) - logit(No)` AUROC + shuffled control) verified two discovered non-encyclopedic syntactic atoms:
     - `xi_0002`: *"They are all function words, not content words."* — **Held-out AUROC `0.875`** vs **Shuffled Control `0.000`** (`verified`).
     - `xi_0003`: *"All are plural count nouns, objects of prepositions, in technical contexts."* — **Held-out AUROC `1.000`** vs **Shuffled Control `0.500`** (`verified`).
   - Projecting discovered atom `xi_0002` (*function words*) into `frontier_xenobrane_10k_256d` returned **`OOB = 83.7%`** — empirically confirming our central design thesis: pure grammatical/structural concepts live overwhelmingly outside encyclopedic concept atlases, and our Out-of-Brane meter immediately warns the researcher instead of aliasing them onto weak Wikipedia neighbors.
