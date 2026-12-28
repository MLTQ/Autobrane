# Thick Branes & Xenorepresentations: Finding What Language Models Compute That They Cannot Name

When you project a live frontier language model's residual stream onto a 256-dimensional verbal concept atlas—a map spanning thousands of human-named topics from algebraic geometry to maritime empires—you immediately run into an uncomfortable number.

**80% to 89% of the residual vector's amplitude sits Out-of-Brane (OOB).**

That single scalar (`OOB 86.2%`) is simultaneously terrifying and opaque. It tells you how much of the model's live hidden state $x \in \mathbb{R}^H$ lies in the orthogonal complement $h_\perp$ outside your verbal map, **without telling you what you are missing**. Are you staring at benign architectural plumbing—an always-on common-mode carrier, a privileged attention sink coordinate, or surface-level syntactic glue? Or is the model silently executing rich, structured, *non-verbal* computations—**xenorepresentations ($\xi$)**—that have no clean name in human language, yet drive its reasoning and next-token decisions?

To answer that question, we stopped treating concept manifolds as paper-thin 2D/2.5D sheets and gave them **signed thickness**: a **Thick Brane** where state-space occupancy is decomposed **above (`+y`)** and **below (`−y`)** the verbal crust (`y = 0`). Alongside it, we built an automated discovery, self-description, falsification, and causal knockout pipeline in **Autobrane** (building on our earlier sparse-remainder audits in **Lens**) that asks a model to find its own non-verbal directions, attempt to explain them in English, and then **falsify its own explanations** before testing whether knocking them out actually breaks the model's computation.

This post walks through what we found running live experiments on **Qwen 4 (`Qwen4-35B-A3B-NVFP4`, $H = 2048$, Layer 29)** and **Ternary-Bonsai-2-27B**, complete with real screenshots and a 30fps live-flight video of the Thick Brane space.

---

![Autobrane Studio Thick Brane Flat Slab view on Qwen 4 L29](assets/thick_brane/01_thick_brane_hero_slab.png)
*Figure 1: Live **Thick Brane** view in Autobrane Studio on Qwen 4 (`L29`, exact native $\mathbb{R}^{2048}$ decomposition) during a proof-and-geometry flight (`t56 "explanations"`, `OOB amp 86.2%`). The sculpted purple mountain range (`y = 0`) is the full `120 × 60` 256D verbal crust. Above it (`+y`, lime/cyan) rises the empirical multi-token non-verbal canopy (`60.9%` of total variance: `10.3%` Operational/Lookahead lift + `50.5%` Dense Uncharted bulk at `eRank⊥ = 37.4`), populated by floating Living Library `ξ` atoms. Below it (`−y`, slate/indigo) hangs the `13.5%` common-mode machinery keel (`xi_0001`, `xi_0002`).*

> **Live Flight Video (13s, 30fps, 1600×900 H.264):** Watch Qwen 4 fly across the Thick Brane, open the Space Representations drawer, sweep the vertical cross-section slice, morph from Flat Slab into the 3D Planet Cutaway, and unfold the orthogonal residual cloud in Bulk PCA: [`assets/thick_brane/thick_brane_qwen4_flight.mp4`](assets/thick_brane/thick_brane_qwen4_flight.mp4).

---

## 1. The Non-Verbal Remainder Is Real, Dense, and High-Dimensional

Before building Thick Branes in Autobrane, we wanted to know a basic empirical fact: *if you strip out everything a model's vocabulary can already express, how big is the leftover space, and is it just a handful of missing dictionary entries?*

In **Lens**, we took `Ternary-Bonsai-2-27B` across 1,600 fresh FineWeb documents (1,400 train / 200 held-out; 7 layers from L16 to L62; ~1.1M activation vectors). For every activation, we transported it into the canonical Jacobian-lens basis ($z = J h$), subtracted the best non-negative combination of its top-25 lens words, zeroed the known privileged outlier coordinate (`d3994`), and swept TopK Sparse Autoencoders (SAEs) over the non-verbal remainder:

| Dictionary Size | Active ($k$) | Held-Out Remainder Explained | Train Explained | Dead on Held-Out |
|---:|---:|---:|---:|---:|
| 1,024 | 24 | 54.7% | 57.7% | 0.1% |
| 2,048 | 24 | 56.2% | 60.5% | 1.9% |
| **4,096** | **24** | **57.1%** | 62.8% | 6.0% |
| 8,192 | 24 | 57.0% | 63.7% | 12.4% |
| 16,384 | 24 | 56.3% | 63.4% | 24.3% |
| 2,048 | 64 | 61.5% | 65.3% | 0% |
| **8,192** | **128** | **65.4%** | 71.4% | **0%** |

And for linear reference, plain principal components of the remainder explain 38% (24 PCs), 53% (128 PCs), 66% (512 PCs), and only **74% at 1,024 PCs**—leaving **26% unexplained even by a 1,024-dimensional linear subspace**.

Two lessons fell straight out of that sweep:
1. **The non-verbal bulk is not a tiny list of forgotten nouns.** Widening a sparse dictionary past ~4,096 atoms only causes memorization (a quarter of 16k atoms go dead on held-out text), whereas letting *more atoms fire simultaneously* (`k = 24 → 64 → 128`) keeps climbing to 65.4%. The remainder is **densely coded**: many overlapping directions active at once.
2. **Not all OOB energy is "alien thought."** In Bonsai, 44 of the 2,048 atoms fired on >10% of all activations (word-continuation carriers and always-on architectural buses), plus privileged outlier dimensions like `d3994`. If you lump that plumbing together with genuinely selective non-verbal concepts into a single `OOB%` number, you fly blind.

---

## 2. Asking a Model to Describe—and Falsify—Its Own Xenorepresentations

If a hidden direction sits outside the model's verbal basis, how do you know whether it's:
- a **nameable non-verbal concept** that merely lacked a single token in the vocabulary (e.g., *"punctuation or symbols inside Euclid's prime-product formula"*),
- **always-on computational machinery** (firing on nearly every token),
- a **correlational epiphenomenon** (describable in prose, yet causally inert), or
- a true **xenorepresentation ($\xi$)**—causally potent inside the forward pass, yet resistant to verbal description by the model itself?

We use a **three-stage scientific filter**, first prototyped in Lens on Bonsai-2-27B and now built natively into Autobrane's Living Concept Library (`/v1/concepts/*`):

1. **Self-Description (≤12 words):** Show the model an atom's strongest firing contexts, with the firing token bracketed like `[[this]]`, and ask it to write a concise ≤12-word description of what those contexts have in common.
2. **Held-Out Falsification vs. Shuffled Control (Decision API AUROC):** Take fresh firing contexts (`pos`) and silent control contexts (`neg`) the describer never saw. Score the exact next-token log-odds $\log P(\text{Yes}) - \log P(\text{No})$ for *"Does this description fit the marked token?"* Compute held-out AUROC—and repeat the exact same test using a **mismatched description borrowed from another atom** (the shuffled-label control).
   - On Bonsai-2-27B (2,048 atoms), median describability AUROC was **0.78**, dropping to **0.48** under the shuffled control. On a 3× held-out re-test (15 + 15 fresh contexts), the 50 lowest scorers stayed at **0.49** (shuffled 0.47) while 50 random atoms stayed at **0.78** (shuffled 0.54)—leaving **39 robust xeno-candidates (~14% of all atoms)** that Bonsai itself could not describe above chance. Notably, earlier layers (L16–L32) were less describable (median **0.57**) than late layers (**0.78**).
3. **Causal Knockout vs. Matched-Norm Orthogonal Control:** Describing—or failing to describe—a direction is still correlational. In Autobrane, we project out the unit direction $\hat{u}_\xi$ across a narrow layer window around its peak layer (`±2` layers) during live generation and compare the output distribution's KL divergence against projecting out a **matched-norm random orthogonal control direction**. An atom is only **causally verified** when its ablation KL exceeds the random control by $\ge 2\times$.

### Live Campaign on Qwen 4 (`L29`, $H = 2048$)

We ran this entire pipeline live on **Qwen 4 (`Qwen4-35B-A3B-NVFP4`)** across 18 diverse prompts (725 tokens spanning Euclid's proof of infinitely many primes $3 \bmod 4$, orthogonal Procrustes alignment, lock-free C++ ring buffers, Rust borrowing, repeated prisoner's dilemma, bond yield curves, hippocampal replay, SQL, counterfactual subjunctive clauses, and maritime narrative).

Across those 18 prompts, **68.1% to 86.4%** of residual energy was unexplained by top-$k$ verbal tokens (only 4.6%–14.2% directly verbal). Clustering the non-verbal pool yielded **20 Living Library atoms** (`9 verified`, `4 xeno`, `6 candidate`, `1 machinery`). Every single one of those 20 atoms projected **89.3% to 94.8% Out-of-Brane** against the 256D `frontier_xenobrane_10k_256d` verbal crust (only 10.1%–20.2% of their variance lived inside the 256D map).

Then Qwen 4 tried to explain its own atoms, falsified its own explanations, and underwent live causal knockouts:

| Atom | Status | OOB Amp | Qwen 4's Own Self-Description (≤12 words) | Held-Out AUROC (Shuf) | Causal Knockout KL Ratio | Closest 256D Crust Shadow ($\cos$) |
|---|---|---:|---|---:|---:|---|
| **`xi_0014`** | **`xeno`** | **93.8%** | *"They are all function words in the conditional clause."* | **0.375** (1.000) | **190.23×** (`0.3405` vs `0.0018`) | *Barely touches crust* ($\le 0.253$) |
| **`xi_0016`** | **`xeno`** | **90.6%** | *"All are subword fragments of 'episodic,' 'consolidating,' and 'into..."* | **0.533** (0.200) | **145.44×** (`0.5298` vs `0.0036`) | Hippocampus & Memory (`0.295`) |
| **`xi_0017`** | **`xeno`** | **91.4%** | *"All are content words in the same sentence, mostly nouns and verbs."* | **0.167** (0.278) | **51.44×** (`0.4744` vs `0.0092`) | Atlantic Charter / New Deal (`0.388`) |
| **`xi_0018`** | **`xeno`** | **92.2%** | *"All are function words: articles, prepositions, and verb fragments."* | **0.333** (0.472) | **5.88×** (`0.1869` vs `0.0318`) | AM–GM / Nonlinear Prog. (`0.394`) |
| `xi_0007` | `verified` | 94.3% | *"All are punctuation or symbols within the Euclid proof's product formula."* | **0.833** (0.333) | **41.25×** (`0.1574` vs `0.0038`) | Algebraic function (`0.303`) |
| `xi_0015` | `verified` | 94.0% | *"Tokens are punctuation, delimiters, or identifiers within C++ code."* | **0.972** (0.000) | — | *Near-orthogonal* ($\le 0.227$) |
| `xi_0002` | `verified` | 91.5% | *"They are all function words, not content words."* | **0.875** (0.000) | **121.76×** (`0.2251` vs `0.0018`) | Japanese yen (`0.412`), USD (`0.392`) |
| `xi_0004` | `verified` | 92.9% | *"Tokens are sentence-initial, mid-sentence, or punctuation, within similar contexts."* | **0.861** (0.667) | **0.74×** (`0.0053` vs `0.0071`) **✗** | Quantum field theory (`0.372`) |
| **`xi_0001`** | **`machinery`** | **92.5%** | *(Always-on: fires on **97.5%** of all tokens)* | — | **182.46×** (`0.5487` vs `0.0030`) | Markov chain (`0.291`) |

Four results in that table jump off the page:

1. **Every single `xeno` atom failed Qwen 4's self-description check yet shattered causal controls.** Look at **`xi_0014`**: Qwen 4 guessed *"They are all function words in the conditional clause,"* which completely failed held-out falsification (`AUROC = 0.375` vs. shuffled `1.000`)—because `xi_0014` actually fires across *both* function and content words (`he`, `insisted`, `have`, `to`, `present`) bound together by a counterfactual-subjunctive obligation state. Yet projecting out that single unit vector out of 2,048 dimensions causes **190.23×** more output KL divergence than a matched-norm random orthogonal control (`0.3405` vs `0.0018`).
2. **Knocking out a single non-verbal proof atom literally flips the math.** When we knocked out `xi_0007` (94.3% OOB, 41.25× causal ratio) during Euclid's proof of infinitely many primes $3 \bmod 4$:
   - **Baseline:** `... p_1 * ... * p_k - 1. N is odd, so it has a`
   - **Random orthogonal control:** `... p_1 * ... * p_k - 1. N is odd, so it has a` *(bit-identical)*
   - **Ablated (`xi_0007` removed):** `... p_1 * p_2 * ... * p_k + 3. Since N is odd` — removing one orthogonal direction flipped Euclid's construction from `- 1` to `+ 3`!
3. **Knocking out the below-brane machinery atom (`xi_0001`, 97.5% firing, 182.46× causal) breaks register and exposition:**
   - **Baseline & Control:** `"is a fundamental technique in computer science used to process hierarchical data structur..."`
   - **Ablated (`xi_0001` removed):** `"is pretty simple. We start at the root, and then we recursively call the function on the..."`
4. **Both filters are necessary (`xi_0004`).** Notice `xi_0004`: Qwen 4 wrote a description that passed AUROC (`0.861` vs `0.667`), yet causal knockout came back at **`0.74×`** (`KL = 0.0053` vs `ctrl = 0.0071`)—a correlational epiphenomenon! Conversely, an epistemic caveat we also saw in Lens (`ξ1211`, where Bonsai guessed *"before a new list item"* for infinitival `"to"` after a noun like *"opportunity to enjoy"*): ***"model can't describe it" is a starting set, not proof that no human can ever name it.*** Sometimes the model's failure mode is falling back to lazy prose (*"function words or punctuation"*), and inspecting the exemplars + causal ablation lets a human move a direction from $X$ (xeno) to $H$ (human-legible).

---

## 3. Giving the Brane Thickness: Signed Bipolar Decomposition (`+y` vs `0` vs `−y`)

Once you have the native residual $x \in \mathbb{R}^H$, the 256D verbal crust basis $W_{PK}$, the Living Library directions $\{\hat{u}_\xi\}$, and live privileged sink / common-mode detectors, you no longer have to stare at a single opaque `OOB 86%` pill.

Every token's centered residual energy decomposes via exact Pythagorean variance conservation into **seven orthogonal buckets summing to 100%**:

$$
100\% \;=\; \underbrace{\text{Crust } (y=0)}_{\|x_\parallel\|^2 / \|x\|^2}
\;+\; \underbrace{\text{Causal Xeno } (\xi) + \text{Op / Lookahead Lift} + \text{Dense Uncharted Bulk}}_{\textbf{ABOVE THE BRANE } (+y \text{ Signal})}
\;+\; \underbrace{\text{Syntax / Damped} + \text{Machinery Bus} + \text{Privileged Sinks}}_{\textbf{BELOW THE BRANE } (-y \text{ Plumbing})}
$$

- **On the Crust (`y = 0`, purple):** Exact variance captured by the 256D verbal atlas (`1 - OOB²`). Rendered at full native **`120 × 60`** bicubic resolution—preserving the exact mountain topography of the main Autobrane viewer.
- **Above the Brane (`+y`, lime / amber / cyan):** Non-verbal signal you actually care about:
  - **Causal Xeno ($\xi$):** Variance explained by orthogonalized Living Library `xeno` and low-frequency `verified` atoms projected directly onto $h_\perp$ in native $\mathbb{R}^{2048}$.
  - **Operational / Lookahead Lift:** Depth-persistent non-verbal energy ($\langle h_\perp(L), h_\perp(L_{\text{final}})\rangle > 0$) that survives to the output layers to steer future tokens.
  - **Uncharted Dense Bulk:** Token-specific, high-rank distributed residual that does not collapse into any known atom or background bus—measured live by its exact Jacobi spectral entropy **effective rank ($\text{eRank}_\perp$)** over the flight window.
- **Below the Brane (`−y`, blue / slate / indigo):** Computational substrate and architectural plumbing:
  - **Syntax / Damped Substrate:** High-frequency grammatical atoms (like `xi_0002`, *"function words"*) plus depth-inhibited residuals that get vetoed before the final layer.
  - **Always-On Machinery Bus:** Living Library `machinery` atoms (like `xi_0001`, 97.5% firing) plus the live flight's pervasive common-mode carrier (strictly gated on $N \ge 5$ tokens with $\ge 60\%$ alignment so token-specific signal never leaks into machinery).
  - **Privileged Sinks ($d_{\text{priv}}$):** Outlier coordinate spikes ($E_d > 12 \cdot \text{median}(E)$ and $>1.5\%$ share), the Qwen-family analog of Bonsai's `d3994`.

### The Payoff: Same Legacy OOB%, Opposite Sides of the Brane

Why does signed thickness matter? Look at two real tokens from the **same Qwen 4 `L29` flight** (`Flight B`, combining our counterfactual subjunctive clause, committee/regulations clause, and hippocampal replay prompt):

| Metric (`L29`, exact $\mathbb{R}^{2048}$) | `t52 "ical"` *(in `"neocortical"`)* | `t22 "committee"` |
|---|---:|---:|
| **Legacy `OOB` Amplitude** | **84.6%** | **86.5%** *(higher!)* |
| **On-Brane Verbal Crust (`y = 0`)** | 28.5% | 25.2% |
| **ABOVE (`+y` Signal)** | **54.8%** | 35.9% |
| &nbsp;&nbsp;↳ **Causal Xeno (`ξ`)** | **8.0%** *(lime spike!)* | 0.0% |
| &nbsp;&nbsp;↳ Op / Lookahead Lift | 1.6% | 1.0% |
| &nbsp;&nbsp;↳ Dense Uncharted Bulk (`eRank⊥ = 40.2`) | 45.2% | 34.8% |
| **BELOW (`−y` Plumbing / Machinery Bus)** | 16.7% | **39.0%** |
| **Signed Elevation (`y`)** | **`+0.37` (HIGH ABOVE)** | **`−0.15` (BELOW CRUST)** |

If you only looked at the old `OOB%` pill, `"committee"` (`86.5%`) looks *more* out-of-brane than `"ical"` (`84.6%`). Open the Thick Brane, and the truth flips completely:

![Flight B token "ical" high above the crust with 8.0% Causal Xeno share](assets/thick_brane/05_flightB_xeno_above.png)
*Figure 2a (`t52 "ical"`, `y = +0.37`): `8.0%` of the entire residual stream's variance lands in a single causal Xeno atom (`xi_0016`, `145.44×` knockout) with `54.8%` total variance above the crust. The collapsible left-hand **Space Representations** drawer (`+y (19)`) lists every upper-bulk atom synced directly to the 3D scene.*

![Flight B token "committee" sunk below the crust into the 39.0% machinery keel](assets/thick_brane/06_flightB_machinery_below.png)
*Figure 2b (`t22 "committee"`, `y = −0.15`): Despite a higher legacy OOB amplitude (`86.5%`), **39.0%** of its variance sits **below** the crust in the always-on machinery bus right above `xi_0001` (`182.46×` causal ratio, `97.5%` firing freq), pulling the token orb visibly beneath the purple crust.*

---

## 4. What Shapes the Upper and Lower Landscapes? (`Crust Co-Fire` vs `Bulk PCA`)

One natural question came up as soon as we built the first prototype: *the verbal crust at `y = 0` has an obvious geometry (256D concept peaks embedded on the atlas), so what gives the `+y` xeno canopy and `−y` machinery keel their 3D hills and valleys?*

In Autobrane Studio's Thick Brane Observatory, we support **two complementary, 100% empirical topologies**:

1. **Empirical Multi-Token Co-Firing Field (`Crust Co-Fire`, default):** Every token in the flight is anchored horizontally at its **instantaneous raw winning peak** on the 256D crust (rather than a sluggish exponential moving average, which previously bunched trajectories into a tight vertical stack). Then each token splats its exact `+y` energy (`xeno + opLift + denseBulk`) onto the upper canopy and its exact `−y` energy (`damped + machinery + sink`) onto the lower keel at that crust coordinate, blended with the projected crust shadows of our Living Library atoms. Where the green canopy domes high above a purple mountain, Qwen 4 is doing heavy non-verbal work *specifically while visiting that semantic continent*.
2. **Bulk PCA Unfolding (`Bulk PCA`):** Sometimes dozens of tokens in a single thought share the exact same nearest verbal crust peak—yet diverge dramatically inside the orthogonal complement $h_\perp \in \mathbb{R}^{2048}$. Toggling **`Bulk PCA`** computes the exact top-2 principal components of the flight's orthogonal residuals $\{h_\perp^{(t)}\}$ (via real-time Jacobi eigendecomposition of the Gram matrix) and unfolds that stacked column across the plane:

![Bulk PCA layout unfolding Qwen 4's orthogonal residual flight path](assets/thick_brane/04_thick_brane_bulk_pca.png)
*Figure 3 (`Bulk PCA` on Flight A, `L29`, `t56 "explanations"`): Switching from `Crust Co-Fire` to `Bulk PCA` unfolds the vertical token stack into a sweeping 3D flight ribbon across the orthogonal bulk (`eRank⊥ = 37.4`), revealing distinct semantic basins inside $h_\perp$ that collapsed onto a single verbal peak on the crust.*

### Inspecting Every Representation & Peeling Open the Planet

Two final tools make the Thick Brane practical for daily mechanistic research:
- **Space Representations Drawer & 3D Hover Tooltips:** Pull open the left-hand drawer (`Reps (34)`) to browse and filter every representation across **`+y` (Xeno / Op / Bulk)**, **`0` (Crust Landmarks)**, and **`−y` (Damped / Machinery / Sinks)**—hovering any card highlights its diamond in 3D space (and hovering any orb or diamond in 3D pops up an exact telemetry tooltip), while clicking loads its AUROC, shuffled control, OOB%, and causal knockout ratio into the right-hand inspector.
- **3D Planet Cutaway:** Wrapping the flat slab into a translucent **Cutaway 3D Planet** turns the `y = 0` crust into a curved biosphere, placing always-on machinery (`xi_0001`, `xi_0002`, `Common-Mode Machinery Bus`) in the planetary **mantle** (`r < R`) and floating `ξ` xenorepresentations (`xi_0014`, `xi_0017`, `xi_0007`) in the **upper atmosphere** (`r > R`):

![Left-hand Space Representations drawer synced to Qwen 4 L29 Thick Brane](assets/thick_brane/02_thick_brane_drawer_xeno.png)
*Figure 4: The collapsible left-hand **Space Representations** drawer (`All (34)`, `+y (19)`, `0 (12)`, `−y (3)`) on Flight A, with `xi_0007` (Euclid proof product-formula atom, `94.3%` OOB, `41.25×` causal) highlighted at the summit.*

![3D Planet Cutaway peeling open Qwen 4's crust to reveal mantle machinery and outer xeno shell](assets/thick_brane/03_thick_brane_planet_cutaway.png)
*Figure 5: **3D Planet Cutaway** mode on Flight A (`L29`), peeling open the `120 × 60` verbal crust to expose the inner machinery mantle (`−y`) and the outer non-verbal atmosphere (`+y`) where `xi_0014`, `xi_0017`, `xi_0003`, and `xi_0004` orbit.*

---

## 5. Where This Goes Next

Seeing `eRank⊥ ≈ 37–45` and `45%–58%` Dense Uncharted Bulk sitting *above* the brane even after harvesting 20 atoms is the clearest possible roadmap:

1. **Closing the Uncharted Upper Bulk:** In our 18-prompt Qwen 4 run, just 20 harvested atoms already peeled off up to `8.0%` single-token variance into named causal `ξ` directions and `39.0%` into below-brane machinery—leaving ~`40–50%` high-rank dense bulk (`eRank⊥ ~ 40`) waiting to be mapped at larger corpus scale.
2. **Cross-Model Xenorepresentation Alignment:** Just as the 256D Xenobrane aligns *verbal* continents across model families via orthogonal Procrustes, we can now test whether two independently trained models (e.g., Qwen 4 and DeepSeek / Bonsai) share the **same unnameable xenorepresentations** floating in their upper `+y` atmospheres—or whether each architecture invents private alien idioms.
3. **Human-in-the-Loop Boundary Moving:** Every time a researcher opens the Space Representations drawer, inspects a `xeno` atom that stumped Qwen 4 (`AUROC < 0.55`, causal knockout `> 50×`), and succeeds in articulating what it actually computes, we expand the boundary of human-interpretable concepts—and measure cleanly what truly remains alien.

---

*All measurements, screenshots, and video in this post were captured live on `Qwen4-35B-A3B-NVFP4` (`autobrane-serve` + native Qt6 Autobrane Studio, `L29`, exact $\mathbb{R}^{2048}$ residuals) alongside earlier `Ternary-Bonsai-2-27B` experiments in Lens. Full raw telemetry for the Qwen 4 campaign is preserved alongside the assets in [`assets/thick_brane/thick_brane_telemetry_summary.json`](assets/thick_brane/thick_brane_telemetry_summary.json).*
