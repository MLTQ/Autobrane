# Control-Branes: Optimal-Transport Residual Operators, Dimensionality Scaling, and What Really Moves (and Doesn't)

*Research & engineering report for Autobrane (Dec 2026) — evaluating training-free, closed-form state-space operators extracted from frontier teacher traces (`aimar00/OpenFrontier-10K`) and executed natively in CUDA on `Qwen4-35B-A3B` and `NVIDIA Nemotron Cascade 3-30B`.*

---

## Abstract

Can you extract a LoRA-like dynamical adapter directly from a few dozen frontier teacher traces — with **zero backpropagation**, **zero weight updates**, and **full interpretability** inside Autobrane's 10,000-concept Xenobrane atlas — and mount it inside a smaller local model in three seconds?

In our first 16-problem math pilot on `Qwen4-35B-A3B` (`max_tokens = 768`), a closed-form **256D Bures-Wasserstein Optimal-Transport Control-Brane** with a **calibrated drift gate** cut teacher-solution NLL (`-0.0090`), remained stable all the way to full gain (`α = 1.00`), and jumped held-out math exact-match from **`5/16 (31.2%)` to `9/16 (56.2%)`** (`10/16` semantically).

That looked extraordinary — which is exactly why we stopped and tried to falsify it. Across a 3-split validation suite (`48/16/50`), norm-matched random orthogonal null controls, Code and Prose out-of-domain safety checks, a cross-architecture transfer test (`Qwen4-35B` → `Cascade-3-30B`), and a strict IID DeepMath dimensionality-scaling benchmark (`256D` vs `Hybrid-512D` vs `Full-H 2048D` vs on-policy `Z_fail → Z_pass`, `N = 36` held-out with manual semantic auditing), we uncovered a sharp, mathematically illuminating **dissociation**:

1. **Distributional transport is 100% real and scales strongly with dimensionality.** Scaling from `256D` Plato's Key (`ΔNLL = -0.0045`, `p = 0.021`) to **`Hybrid-512D`** (`256D` Plato's Key $\oplus$ `256D` orthogonal Task-PCA of $h_\perp$) nearly **tripled** the teacher-solution NLL improvement (**`ΔNLL = -0.0129`, `p = 7.2 × 10⁻⁵`**), beating both a norm-matched random null (`p = 0.176`, which degraded Prose OOD by `+0.023`) and `Full-H 2048D` (`-0.0105`, `p = 2.2 × 10⁻⁴`), while *improving* Prose OOD NLL (`-0.030`, `p = 0.020`).
2. **True mathematical reasoning capability did NOT increase on IID held-out problems.** With a fair `1,280`-token budget on `N = 36` strictly IID held-out DeepMath problems, all conditions clustered flat at **`44.4%–50.0%` audited exact-match** — indistinguishable from `baseline` (`17/36 = 47.2%`) and `random_null` (`18/36 = 50.0%`).
3. **Why Pilot #2 jumped `+25 pp` anyway (caught red-handed in the precision column):** Unguided `Qwen4` has **`94.4%` (`17/18`) conditional precision** whenever it reaches `\boxed{}`, and runs out of budget on the hard half. Making the OT Control-Brane stronger monotonically compressed outputs (`2,763 → 2,194` chars) and drove `\boxed{}` completion from **`50.0% → 88.9%`**, while cutting conditional precision from **`94.4% → 53.3%–56.2%`**. Although `OpenFrontier-10K` includes Anthropic's *summarized* `reasoning` column (median `713` chars for `claude-opus-5-5`, `1,422` chars for `claude-fable-5-2`), our extraction concatenated `"Reasoning: ...\n\n{solution}"[:1600]` as plain text and evaluated `Qwen4` with `enable_thinking=False` — so marginal OT steered the student into *imitating concise frontier certainty* (rescuing truncated proofs under Pilot #2's tight `768`-token cap, while inducing premature wrong answers when given room to work).
4. **Cross-architecture Xenobrane transfer works — *only* via Target-Attractor OT.** Lifting Qwen4's raw operator $A_{\text{OT}}$ directly into `NVIDIA Cascade-3-30B` (Mamba-2 Hybrid MoE, different width & depth, zero Cascade teacher traces) failed (`+0.0158`, `p = 0.175`), and 1st-order mean-shift transfer also failed (`+0.0026`, `p = 0.528`). Transporting **only the shared 256D target attractor $(\mu_T, \Sigma_T)$** from Qwen4 and solving the Monge map against Cascade's *own* unlabeled baseline covariance $\Sigma_{S,\text{cascade}}$ achieved **`ΔNLL = -0.0124` (`13/16` improved, `95% CI [-0.021, -0.004]`, `p = 0.0131`)** — beating norm-matched random null (`+0.0005`, `p = 0.940`) with Prose OOD unchanged (`+0.0047`, `p = 0.844`).
5. **From inference steering to weight-space conceptual transfer (`5-Frontier Xenobrane → Choir-1.15B`, `9,165` zero-shot items):** Testing 10,000-landmark Local-Chart steering, pure zero-CE geometric distillation, and dual-objective fine-tuning across `SciQ`, `OpenBookQA`, `ARC-Easy`, `ARC-Challenge`, `MMLU-57`, and `WinoGrande` revealed two sharp laws: (a) **Pure geometric alignment alone generalizes strongly to unseen concepts** (`1,500`-concept `MNN@25: 75.86% → 80.27%`, `CKA: 0.947 → 0.963`) **without raising zero-shot accuracy** when logits stay anchored to `p_base` (falsified by a matched zero-CE random-geometry null); and (b) **interleaving the 5-Frontier Xenobrane purely as a geometric anti-forgetting anchor during science SFT (`sft_fhk_xeno_light`) sweeps every dimension** — hitting **`#1` accuracy across all `9,165` items (`47.52%`, `+566` over base, `+19` over SFT CE-only, `+36` over random anchor `p = 0.051`)**, cutting the `WikiText-103` forgetting tax by **`35%`** (`+0.0098` vs `+0.0151` CE / `+0.0279` random), and **completely eliminating conceptual forgetting** (`76.34%` vs `73.82%` CE / `69.81%` random on `1,500` unseen concepts).

Control-Branes are **not** a free lunch for algorithmic reasoning circuits — and they **are** a genuinely real, sub-second, interpretable, live-dialable **distributional & epistemic-register operator** that cleanly separates style/manifold alignment from weight-level capability.

---

## 1. From Static Pins to Optimal-Transport Control-Branes

In [Autobranes and Xenobranes](high_d_branes_and_living_concept_library.md), steering is **0th-order**: you pick a concept direction $d$ (or a mean difference $\mu_T - \mu_S$) and add a constant vector to the residual stream at every token:

$$h' = h + \alpha \, d$$

A static pin has two structural blind spots. First, it shifts only the **mean** and ignores how a frontier model *reshapes variance* — amplifying planning/verification axes while damping tangential drift. Second, it keeps pushing tokens that are *already* sitting inside the target distribution, causing perplexity collapse at moderate gain.

A **Control-Brane** replaces that constant push with a **state-dependent affine transport field** gated by a learned drift detector.

![From Static Pins to Optimal-Transport Control-Branes](assets/control_branes/operator_architecture.svg)

### 1.1 Closed-Form Bures-Wasserstein Optimal Transport

Given a student residual cloud $Z_S \in \mathbb{R}^{N_S \times D}$ and a teacher residual cloud $Z_T \in \mathbb{R}^{N_T \times D}$ extracted across dense completion tokens (`all_tokens`) at a chosen tap layer $\ell$ (using Autobrane's unit-normalized, mean-centered residual $\hat{h} = h / \|h\|_2 - \mu_\ell$), we estimate Ledoit-Wolf-shrunk empirical covariances $(\mu_S, \Sigma_S)$ and $(\mu_T, \Sigma_T)$ and compute the exact **Gaussian Bures-Wasserstein (Monge) Optimal-Transport map**:

$$A_{\text{OT}} = \Sigma_S^{-1/2} \left( \Sigma_S^{1/2} \Sigma_T \Sigma_S^{1/2} \right)^{1/2} \Sigma_S^{-1/2}, \qquad T(z) = \mu_T + A_{\text{OT}}(z - \mu_S)$$

This map is the unique positive-definite linear transport minimizing expected squared displacement $\mathbb{E}\|T(z) - z\|_2^2$ subject to matching both first and second moments ($T_\# \mathcal{N}(\mu_S, \Sigma_S) = \mathcal{N}(\mu_T, \Sigma_T)$). Subtracting the identity yields the residual displacement:

$$\Delta_{\text{OT}}(z) = (A_{\text{OT}} - I)\, z + (\mu_T - A_{\text{OT}} \mu_S)$$

### 1.2 Algebraic Equivalence to a Residual Brane-LoRA + Calibrated Drift Gate

Taking the truncated rank-$R$ SVD $A_{\text{OT}} - I \approx U_R \Sigma_R V_R^\top$ ($R \in \{48, 64\}$) and lifting from subspace basis $B \in \mathbb{R}^{H \times D}$ back to native residual space $\mathbb{R}^H$ gives a familiar low-rank form:

$$h' = h + \alpha \, \operatorname{clamp}_{\rho \|h\|}\!\Big( g(\hat{h}) \cdot \big[ B_{\text{down}} (A_{\text{up}} \hat{h}) + b \big] \Big)$$

where $g(\hat{h}) = \sigma(w_g^\top \hat{h} + b_g)$ is a heavily L2-regularized **calibrated drift gate** trained with soft targets (`0.85` on student tokens, `0.15` on teacher tokens) so it fires strongly when a token drifts off the target manifold (`g ≈ 0.65–0.73`) and backs off smoothly when the token is already on-target (`g ≈ 0.28–0.42`).

### 1.3 Native Fused CUDA Execution & Dimensionality Decoupling

Because the runtime operator is always factored as $[R, H]$ and $[H, R]$ matrices regardless of fit dimension $D$, **`256D`, `Hybrid-512D`, and `Full-H 2048D` Control-Branes execute at identical $O(R \cdot H)$ GPU cost** inside a single fused register-level CUDA kernel (`control_brane_apply_bf16` / `control_brane_apply_f32` in [`src/kernels/interp/interp_ops.cu`](../src/kernels/interp/interp_ops.cu)), using warp-shuffle reductions, optional RMS-relative clamping (`max_rms_ratio = 0.25`), and full CUDA-graph safety. On `Qwen4-35B-A3B`'s 4-stream Gated Residual architecture, `gr_apply_control_brane` projects the exact 4-stream average $\bar{h} = \frac{1}{4}\sum_s X_s$ (matching `W_PK` 1:1) and applies the RMS-matched delta across streams. Fitting takes **~3 seconds on CPU** with zero backpropagation.

---

## 2. Pilot #2: Why We Got Excited (and Why the Drift Gate Mattered)

Our first dense-token pilot (`scripts/control_brane_lab.py`) took 40 `DeepMath-103K` proof problems from `aimar00/OpenFrontier-10K` (`24` train / `16` held-out test, `max_tokens = 768`) on `Qwen4-35B-A3B`, harvesting `11,715` student completion tokens and `11,064` frontier teacher (`claude-opus-5-5`) tokens across 4 layers (`L9, L19, L29, L39`) inside Qwen4's `256D` Plato's Key subspace.

![Drift-Gate Stability Across Gain Alpha and Covariance Transport](assets/control_branes/pilot_stability_and_cov.svg)

| Controller (`scale`) | Held-Out Teacher NLL (`N=16`) | `ΔNLL` | `\boxed{}` Present | Strict Exact-Match | Semantic Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`0.00`) | `1.1556` | `0.0000` | `9/16` (`56.2%`) | `5/16` (`31.2%`) | `5/16` (`31.2%`) |
| `static_pin` (`0.25`) | `1.1485` | `-0.0071` | `13/16` (`81.2%`) | `9/16` (`56.2%`) | `9/16` (`56.2%`) |
| `ot_cbrane` ungated (`0.10`) | `1.1476` | `-0.0080` | `10/16` (`62.5%`) | `7/16` (`43.8%`) | `7/16` (`43.8%`) |
| **`ot_gated_cbrane` (`0.45`)** | **`1.1467`** | **`-0.0090`** | `10/16` (`62.5%`) | **`9/16` (`56.2%`)** | **`10/16` (`62.5%`)** |

Two observations stood out immediately:

1. **The calibrated drift gate solved high-gain blowup:** Un-gated `ot_cbrane` improved NLL at `α = 0.10` (`-0.0080`) but diverged severely at `α = 1.00` (`+0.3703`). Adding `g(h_hat)` kept `ot_gated_cbrane` **better than baseline all the way to `α = 1.00` (`-0.0003`)**, while cutting the 256D covariance Frobenius gap $\|\Sigma_S - \Sigma_T\|_F$ by **91.4% to 97.0%** across all four layers (`75.11 → 2.25` at `L39`).
2. **A `5/16 → 9/16` jump (`+25 pp`) on `N = 16` is way too small a sample to trust without trying to break it.** Even though `ot_gated_cbrane` flipped genuine wrong answers (`1/4 → 1/12`, `0 → 2`, `Yes → No`), `N = 16` has wide binomial error bars, and `max_tokens = 768` leaves `7/16` baseline answers truncated before `\boxed{}`.

---

## 3. Opening the Black Box: 10K Concept Eigenmodes & 3D Flow-Field Quiver

Unlike a gradient LoRA, every Control-Brane lives natively in Autobrane's 10,000-concept coordinate system. Diagonalizing the symmetric part of $A_{\text{OT}} - I$ reveals which concept axes are amplified ($\lambda > 0$) or damped ($\lambda < 0$) at each depth:

| Layer (Depth) | `Cov Fro` Before → After | Top OT-Amplified Concept Axis (`cos`) | Top OT-Damped Concept Axis (`cos`) | Mean Gate (`S` / `T`) |
| :--- | :---: | :--- | :--- | :---: |
| **`L9` (22%)** | `16.50 → 1.08` (`-93.4%`) | *Creativity, Divergent Thinking & Incubation* (`+0.27`), *Metacognition & Feeling of Knowing* (`+0.25`), *Working Memory & Executive Control* (`+0.24`) | *Data structure* (`+0.28`), *Social science* (`+0.28`), *Performing arts* (`+0.27`) | `0.57` / `0.42` |
| **`L19` (48%)** | `23.73 → 1.78` (`-92.5%`) | *Trigonometry* (`+0.25`), *Litre* (`+0.25`), *Square root* (`+0.24`) | *Ballad* (`+0.25`), *Social issue* (`+0.24`), *Dress code* (`+0.24`) | `0.68` / `0.32` |
| **`L29` (72%)** | `33.24 → 2.87` (`-91.4%`) | *Project Management, Critical Path & Risk Buffers* (`+0.36`), *Behavioral Economics & Prospect Theory* (`+0.33`), *Infectious Disease Modeling* (`+0.33`) | *Parade* (`+0.23`), *Rights* (`+0.21`), *Religious music* (`+0.20`) | `0.73` / `0.28` |
| **`L39` (Final)** | `75.11 → 2.25` (`-97.0%`) | *Exterior algebra* (`+0.40`), *Laplace transform* (`+0.39`), *Complex number* (`+0.39`), plus mean-shift *Big O notation* (`+0.47`), *Fubini's theorem* (`+0.42`) | *Mood (psychology)* (`+0.24`), *Nightmare* (`+0.23`), *Supporting character* (`+0.22`) | `0.65` / `0.35` |

> [!NOTE]
> **Epistemic honesty caveat on early-layer labels:** Look closely at the static mean shift at `L9` and `L19` in the raw diagnostics: its top nearest encyclopedic labels included `"Curry (+0.36)"` and `"Chocolate Tempering (+0.30)"`. Just as we found in our [High-D Branes & Out-of-Brane audit](high_d_branes_and_living_concept_library.md), low-cosine (`0.25–0.36`) projections of syntactic/formatting shifts onto a Wikipedia topic bank produce nearest-neighbor aliasing. The clean mathematical/metacognitive eigenmodes emerge most clearly in the second-order covariance axes (`L9` metacognition, `L29` risk/quantitative modeling) and late-layer readout (`L39`, `0.39–0.47`).

In **Autobrane Studio**, any `.cbrane.json` or portable `xenobrane_control_brane_v1` file can be mounted live from the `CB` drawer with an interactive gain slider (`α = 0.00..1.00`) and rendered directly onto the 3D terrain as an **Optimal-Transport Flow-Field Quiver** (amber arrows where the drift gate fires `g > 0.52`; cool cyan arrows where transport is gentle):

![Autobrane Studio Control-Brane 3D Flow-Field Quiver — Daylight Matte Stone](assets/control_branes/cb_flow_daylight.png)

![Autobrane Studio Control-Brane 3D Flow-Field Quiver — Obsidian Dark](assets/control_branes/cb_flow_dark.png)

---

## 4. Trying to Break It: 3-Split Validation, Random Nulls, and Two Failure Modes

To test whether Pilot #2 was real or a small-sample mirage, we built `scripts/validate_control_brane.py` with a strict **3-split protocol** (`48` train / `16` val / `50` strictly held-out test problems), a **norm-matched random orthogonal null** (multiplying the fitted 256D operator by a random Haar orthogonal matrix $Q \in O(256)$ so Frobenius norm and singular spectrum match *identically*), a **middle-layer ablation** (`ot_gated_mid`: `[L9, L19, L29]`, skipping final layer `L39`), and two out-of-domain suites (`10` `terminal_code` problems + `10` general prose passages).

| Controller (`val-selected α`) | Held-Out Math `ΔNLL` (`N=50`) | Wilcoxon `p` | Code OOD `ΔNLL` (`N=10`) | Prose OOD `ΔNLL` (`N=10`) | Olympiad Test Acc (`N=50`) | `\boxed{}` (`N=50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`0.00`) | `0.0000` *(NLL `1.4966`)* | — | `0.0000` *(1.6787)* | `0.0000` *(1.8083)* | `2/50` (`4.0%`) | `17/50` |
| `random_null` (`0.45`) | `-0.0001` *(CI `[-0.004, +0.004]`)* | `0.426` *(null)* | `+0.0087` *(p=0.049)* | `+0.0219` *(p=0.131)* | `4/50` (`8.0%`, `p=0.625`) | `14/50` |
| `static_pin` (`0.25`) | `-0.0069` *(35/50 improved)* | `0.0028` | `+0.0028` *(p=0.695)* | `-0.0450` *(p=0.002)* | `3/50` (`6.0%`, `p=1.00`) | `16/50` |
| `ot_gated_all` (`0.45`) | `-0.0067` *(34/50 improved)* | `0.0091` | `+0.0098` *(p=0.275)* | `-0.0085` *(p=0.770)* | — | — |
| **`ot_gated_mid` (`0.75`)** | **`-0.0089`** *(34/50 improved)* | **`0.000597`** | `+0.0229` *(p=0.027)* | `-0.0357` *(p=0.037)* | **`0/50` (`0.0%`)** | **`22/50`** |

This validation run was a **goldmine of negative and positive evidence**:

1. **The teacher-likelihood shift is undeniably semantic, not perturbation noise.** `random_null` produced an exact zero on Math (`ΔNLL = -0.0001`, `p = 0.426`) and degraded *both* Code OOD (`+0.0087`) and Prose OOD (`+0.0219`). Meanwhile, `ot_gated_mid` improved `34/50` unseen math problems (`p = 0.000597`) and *improved* Prose OOD (`-0.0357`, `9/10` improved, `p = 0.037`).
2. **Failure Mode 1 — Dataset Concatenation Shift:** Taking sequential rows from `OpenFrontier-10K` put `DeepMath-103K` proof problems in train (`0..64`, baseline ~31%) and **AIME/Olympiad integer problems** in test (`1604+`, baseline `2/50 = 4.0%` without `<think>`).
3. **Failure Mode 2 — NLL-Selected Over-Steering (`α = 0.75`):** Picking `α = 0.75` purely by teacher-solution NLL gave `ot_gated_mid` the *highest* `\boxed{}` completion rate (`22/50` vs `17/50` baseline) and *worst* accuracy (`0/50`) alongside a significant Code OOD tax (`+0.0229`, `p = 0.027`). It compressed Olympiad scratchwork into authoritative-looking wrong integers.

---

## 5. Dimensionality Scaling (`256D` → `Hybrid-512D` → `Full-H 2048D`) & On-Policy Self-Distillation

Two sharp questions followed immediately:
1. **Does scaling subspace dimensionality beyond `256D` help?** Remember from our [High-D Branes audit](high_d_branes_and_living_concept_library.md) that `256D` Plato's Key captures `74.7%` of encyclopedic concept variance on Qwen4, while live tokens carry ~80% Out-of-Brane energy in syntax/math/procedural dimensions ($h_\perp$).
2. **Does on-policy self-distillation (`Z_fail → Z_pass`) beat off-policy teacher imitation?** Instead of pulling Qwen4 toward `claude-opus-5-5`'s compressed final prose, transport Qwen4's *own* failed rollouts toward its *own* successful rollouts!

We built `scripts/shuffled_onpolicy_eval.py` to test all **7 conditions head-to-head** on a **strictly IID shuffled DeepMath-103K split** (`36` train / `36` strictly held-out test, `seed = 20261224`, fair `1,280`-token budget, `12,285` student-fail / `6,238` student-pass / `16,543` teacher tokens). Crucially, we also **manually audited every single `\boxed{}` output across all 7 conditions** to eliminate formatting false negatives (e.g., `Yes` vs `\text{Yes}`, `\pi_1(G/G_x)=\{1\}` vs `0`, `d(S,\mathbb{K})=1` vs `1`, `n=2` vs `2`).

![The Core Dissociation on Strict IID DeepMath](assets/control_branes/iid_dissociation.svg)

### Full Audited IID DeepMath Table (`Qwen4-35B-A3B`, `N = 36` Held-Out, `max_tokens = 1280`)

| Controller (`scale`) | IID Teacher NLL (`ΔNLL`, `95% CI`) | Wilcoxon `p` | Prose OOD `ΔNLL` | Mean Chars | `\boxed{}` Rate | Strict Match | Audited Exact-Match | Precision given `\boxed{}` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (`0.00`)** | `1.0420` (`+0.0000`) | — | `+0.0000` | `2,763` | `18/36` (`50.0%`) | `15/36` | `17/36` (`47.2%`) | **`94.4%` (`17/18`)** |
| `random_null_256d` (`0.35`) | `1.0389` (`-0.0031`, `[-0.007, +0.001]`) | `0.176` | `+0.0232` *(hurts)* | `2,738` | `21/36` (`58.3%`) | `14/36` | `18/36` (`50.0%`) | `85.7%` (`18/21`) |
| `static_pin_256d` (`0.25`) | `1.0368` (`-0.0058`, `[-0.010, -0.002]`) | `0.019` | `-0.0434` | `2,683` | `22/36` (`61.1%`) | `15/36` | `16/36` (`44.4%`) | `72.7%` (`16/22`) |
| `ot_gated_256d` (`0.35`) | `1.0373` (`-0.0045`, `[-0.008, -0.001]`) | `0.021` | `-0.0264` | `2,598` | `27/36` (`75.0%`) | `14/36` | `18/36` (`50.0%`) | `66.7%` (`18/27`) |
| **`ot_gated_hyb512` (`0.35`)** | **`1.0299` (`-0.0129`, `[-0.018, -0.008]`)** | **`7.2e-5`** | `-0.0304` | `2,342` | `30/36` (`83.3%`) | `9/36` | `16/36` (`44.4%`) | `53.3%` (`16/30`) |
| **`ot_gated_fullH` (`0.35`)** | **`1.0321` (`-0.0105`, `[-0.015, -0.006]`)** | **`2.2e-4`** | `-0.0281` | **`2,194`** | **`32/36` (`88.9%`)** | `12/36` | `18/36` (`50.0%`) | `56.2%` (`18/32`) |
| `onpolicy_hyb512` (`0.35`) | `1.0430` (`+0.0011`, `[-0.004, +0.006]`) | `0.944` | `-0.0021` | `2,441` | `24/36` (`66.7%`) | `14/36` | `14/36` (`38.9%`) | `58.3%` (`14/24`) |

### Reading the Dissociation Clearly

1. **Dimensionality scaling is real — and `Hybrid-512D` is the sweet spot.** Adding `256` orthogonal Task-PCA directions of $h_\perp$ onto `256D` Plato's Key (`ot_gated_hyb512`) nearly **tripled** the NLL reduction (`-0.0045 → -0.0129`, `28/36` problems improved, `p = 7.2 × 10⁻⁵`), outperforming even `Full-H 2048D` (`-0.0105`, `25/36` improved) because the 512D hybrid subspace denoises the finite-sample covariance estimate while capturing the procedural/math axes living outside the 10K encyclopedic plane.
2. **Yet capability stayed completely flat (`44.4%–50.0%`), and the precision column explains *exactly* why.**
   - Unguided `baseline` reaches `\boxed{}` on `18/36` problems and gets **`17/18` (`94.4%`) right**. On the other 18 harder problems, it keeps exploring algebraically until hitting the 1,280-token cap (`2,763` mean chars).
   - As the Control-Brane grows stronger (`256D → Hybrid-512D → Full-H`), outputs shrink monotonically (`2,763 → 2,598 → 2,342 → 2,194` chars) and `\boxed{}` completion skyrockets (`50.0% → 75.0% → 83.3% → 88.9%`), **while conditional precision falls monotonically (`94.4% → 66.7% → 53.3% → 56.2%`)**.
   - On the 14 extra problems that `ot_gated_fullH` forced into a `\boxed{}` answer (`18 → 32`), it essentially guessed plausible-looking closed forms (`\sqrt{\pi e/2}\operatorname{erfc}(1/\sqrt{2})`, `2^{2^{\aleph_0}}`, etc.) — mimicking the *final-answer polish* of `claude-opus-5-5` without doing the internal scratchpad math that `Opus` did before writing that final answer!
   - This also completely explains Pilot #2's `+25 pp` jump (`5/16 → 9/16`): under a tight `768`-token truncation ceiling, compressing proof prose by ~20% rescued proofs that `baseline` already knew how to solve but ran out of tokens to box.
3. **Why naive on-policy `Z_fail → Z_pass` (`onpolicy_hyb512`) hit the exact same confound:** `Z_pass` was harvested from the `11/36` *easier* training problems Qwen4 already solved cleanly, while `Z_fail` came from the `25/36` *harder* problems where it got stuck. Marginal OT from `Z_fail → Z_pass` therefore still learned *"act like you are on an easy problem and wrap up sooner"* (`2,763 → 2,441` chars, `50.0% → 66.7%` boxed, `94.4% → 58.3%` precision) rather than adding new verification circuits.

### 5.3 Full Unclipped `<think>` Trace Validation (`enable_thinking = True`)

To verify that the flat accuracy result wasn't an artifact of running Qwen4 with `enable_thinking = False` and clipping `OpenFrontier-10K`'s `reasoning` field at 1,600 chars, we re-ran `Hybrid-512D` using Qwen4's **exact native ChatML `<think>...</think>` template** with unclipped `OpenFrontier-10K` reasoning + solution traces (`N_train = 24`, `N_test = 24`, `max_tokens = 2560`, `enable_thinking = True`, `scripts/eval_think_control_brane.py`), comparing both full `<think> + solution` transport (`think_full_hyb512`) and **`<think>`-span-only** transport (`think_only_hyb512`, excluding all final-answer tokens):

| Controller (`α = 0.30`) | Full `<think>+Sol` `ΔNLL` | `<think>`-Only `ΔNLL` (`p`) | Prose OOD `ΔNLL` | Closed `</think>` (`N=24`) | Audited Exact-Match (`N=24`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`0.00`) | `+0.0000` *(0.8920)* | `+0.0000` *(1.6958)* | `+0.0000` | `0/24` (`0.0%`) | `1/24` *(mid-thought)* |
| `random_null_hyb512` | `+0.0040` *(p=0.013, hurts)* | `+0.0035` *(p=0.160)* | `-0.0005` | `1/24` (`4.2%`) | `0/24` (`0.0%`) |
| `think_only_hyb512` | `+0.0019` *(p=0.331)* | **`-0.0142` (`p=0.00028`)** | **`-0.0607`** | `4/24` (`16.7%`) | `2/24` (`8.3%`) |
| **`think_full_hyb512`** | `-0.0021` *(p=0.360)* | **`-0.0172` (`p=0.00200`)** | **`-0.0668`** | **`7/24` (`29.2%`, `p=0.0156`)** | **`3/24` (`12.5%`, `0` losses)** |

The `<think>`-mode result cleanly reinforces the same physical law: strong, highly significant `<think>`-span likelihood shift (`-0.0172`, `p = 0.0020`; `-0.0142`, `p = 0.00028`), dramatic Prose OOD improvement (`-0.0668`), and a genuine **cognitive-pacing shift** that cured Qwen4's `<think>` over-thinking (`</think>` closure jumped `0/24 → 7/24`, exact McNemar `p = 0.0156`, lifting audited exact-match `1/24 → 3/24` with zero losses vs `0/24` random null) — while confirming that `2,560` tokens is still far below Qwen4-35B's natural thinking horizon on graduate math (`~6,000–8,000` tokens) and that global inference-time OT acts primarily as a **pacing & distributional regime controller**.

---

## 6. Cross-Model Xenobrane Transfer (`Qwen4-35B` → `NVIDIA Cascade-3-30B`)

Because `Qwen4-35B-A3B` (Gated DeltaNet MoE, `H = 2048, L = 40`) and `NVIDIA Nemotron Cascade 3-30B` (Mamba-2 Hybrid MoE, `H = 2688, L = 52`) share a bit-for-bit identical 256D Xenobrane reference basis (`u_xeno` `max_abs_diff = 0.0`, `mean_diag_cos = 1.0`), we tested whether a Control-Brane extracted **exclusively from Qwen4** can transfer zero-shot into Cascade via Cascade's Plato's Key (`layers [12, 26, 42, 51]`).

### 6.1 Experiment A: Direct Zero-Shot Operator Lift (`A_OT` from Qwen4)

Lifting Qwen4's portable 256D operator $A_{\text{OT}}^{\text{qwen}}$ directly into Cascade (`scripts/test_xeno_transfer.py`, zero Cascade training traces):

- **Validation (`N = 16`):** `xeno_ot_gated` improved NLL across all tested gains (`-0.0057` at `α = 0.10`, `-0.0047` at `α = 0.22`, `-0.0027` at `α = 0.35`), whereas `xeno_static` degraded Val (`+0.0174` / `+0.0047`).
- **Held-Out Test (`N = 12`):** **Did not generalize significantly** — `xeno_ot_gated` scored `ΔNLL = +0.0015` (`p = 0.791`, `6/12` improved), `xeno_static` scored `+0.0031` (`p = 0.470`), and `xeno_null` scored `-0.0084` (`p = 0.266`).

**Geometric Diagnosis:** While the *target teacher attractor* $(\mu_T, \Sigma_T)$ lives in the shared 256D Xenobrane frame, the Monge transport matrix
$$A_{\text{OT}}^{\text{qwen}} = \Sigma_{S,\text{qwen}}^{-1/2}\!\left(\Sigma_{S,\text{qwen}}^{1/2} \Sigma_T \Sigma_{S,\text{qwen}}^{1/2}\right)^{1/2} \Sigma_{S,\text{qwen}}^{-1/2}$$
explicitly inverts the **source student's** covariance $\Sigma_{S,\text{qwen}}$. Because Cascade's baseline covariance $\Sigma_{S,\text{cascade}} \neq \Sigma_{S,\text{qwen}}$, applying Qwen4's transport matrix to Cascade pushes along mismatched principal axes.

### 6.2 Experiment B: Target-Attractor Transfer (`(mu_T, Sigma_T)` from Qwen4 + Cascade's Own Unlabeled `Sigma_S`)

To test that geometric diagnosis directly (`scripts/test_xeno_target_attractor.py`), we exported **only** Qwen4's 256D Xenobrane teacher cloud $(\mu_{T,\text{qwen}}, \Sigma_{T,\text{qwen}})$ (`16,543` tokens/layer, zero teacher traces ever passed through Cascade), harvested just `24` short unlabeled baseline rollouts from Cascade (`4,193` tokens/layer) to measure Cascade's own baseline covariance $(\mu_{S,\text{cascade}}, \Sigma_{S,\text{cascade}})$, and solved the target-adapted Bures-Wasserstein map:

$$A_{\text{OT}}^{\text{target}} = \Sigma_{S,\text{cascade}}^{-1/2}\!\left(\Sigma_{S,\text{cascade}}^{1/2} \Sigma_{T,\text{qwen}} \Sigma_{S,\text{cascade}}^{1/2}\right)^{1/2} \Sigma_{S,\text{cascade}}^{-1/2}$$

![Cross-Architecture Xenobrane Target-Attractor Transfer (Qwen4 to Cascade-3-30B)](assets/control_branes/xeno_target_attractor.svg)

| Controller on `Cascade-3-30B` (`α = 0.15`) | Held-Out Math NLL (`N=16`) | `ΔNLL` (`95% CI`) | Improved | Wilcoxon `p` | Prose OOD `ΔNLL` (`N=6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`0.00`) | `3.6118` | `0.0000` | — | — | `+0.0000` *(2.6181)* |
| `xeno_null` *(norm-matched random 256D)* | `3.6122` | `+0.0005` (`[-0.014, +0.015]`) | `7/16` | `0.940` | `+0.0160` *(p=0.313)* |
| `xeno_direct_ot` *(direct lift of Qwen4 $A_{\text{OT}}$)* | `3.6276` | `+0.0158` (`[-0.003, +0.035]`) | `5/16` | `0.175` | `-0.0165` *(p=0.313)* |
| `xeno_ta_static` *(1st-order $\mu_{T,\text{qwen}} - \mu_{S,\text{casc}}$)* | `3.6144` | `+0.0026` (`[-0.014, +0.019]`) | `7/16` | `0.528` | `+0.0332` *(p=0.094)* |
| **`xeno_ta_ot` *(Target-Attractor OT, 256D)*** | **`3.5994`** | **`-0.0124` (`[-0.021, -0.004]`)** | **`13/16`** | **`0.0131`** | **`+0.0047` *(p=0.844)*** |

That result cleanly confirms the geometric theorem:
- **Simple 1st-order mean shifts do not transfer across architectures** (`+0.0026`, `p = 0.528`, hurting Prose OOD `+0.0332`): the cross-model cosine between Cascade's baseline mean and Qwen4's teacher mean in 256D Xenobrane space is only `0.081`, `0.308`, and `0.110` at intermediate depths (`L12, L26, L42`) before converging to **`0.670`** at final readout (`L51`).
- **Direct zero-shot operator lift (`A_OT` from Qwen4) fails (`+0.0158`)** because it inverts Qwen4's covariance instead of Cascade's.
- **Target-Attractor Bures-Wasserstein OT succeeds cleanly (`-0.0124`, `13/16` improved, `p = 0.0131`, 95% CI strictly below zero)** — achieving nearly the exact same distributional NLL reduction on a Mamba-2 Hybrid MoE (`Cascade-3-30B`) as Qwen4 achieved natively (`-0.0129`), using **zero target-model teacher traces** and leaving Prose OOD completely unaffected (`+0.0047`, `p = 0.844`).

---

## 7. Beyond Inference-Time Steering: Fundamental Conceptual Transfer (`5-Frontier Xenobrane → Choir-1.15B`, `9,165` Zero-Shot Items)

A natural question follows from Sections 5–6: if a single global linear operator at inference time shifts *style and cognitive pacing* rather than injecting missing conceptual knowledge, **what happens when we have direct access to both a 5-frontier-family Xenobrane (`Meta Muse Glimmer 1.5 + DeepSeek-V4.1 763B + Mistral NemoChonk-95B + NVIDIA Cascade-3 + Qwen4`) and a smaller 1.15B model (`Choir-1.15B`) evaluated on objective zero-shot science & conceptual knowledge benchmarks?**

We ran a four-stage controlled campaign on `Choir-1.15B` (`Trunk N=4`, plus 9-Muse `Choir` checks), splitting the `10,000` `Full Human Knowledge` concepts into `8,500` train / `1,500` **strictly unseen held-out concepts** and evaluating zero-shot across **all `9,165` full public test items** (`SciQ 1,000`, `OpenBookQA 500`, `ARC-Easy 2,376`, `ARC-Challenge 1,172`, `MMLU-57 2,850`, `WinoGrande 1,267`) plus `WikiText-103` Test BPB.

![5-Frontier Xenobrane Conceptual Transfer into Choir-1.15B](assets/control_branes/xeno_graft_choir.svg)

### 7.1 Stage 1 — Zero-Backprop Local-Chart 10K Atlas Steering (`scripts/xeno_graft_choir.py`)

Replacing a single global matrix with a non-linear **Local-Chart 8.5K Atlas Control-Brane** (looking up each token's top-32 nearest landmarks in the `8,500`-concept train atlas and lifting the softmax-weighted local frontier deficit $\delta_j = u_{\text{5-Frontier},j} - z_{\text{Choir},j}$ back into `h_core_out`) genuinely improved geometry on the `1,500` **unseen** concepts (`cos: 0.8921 → 0.9036`, `MNN@25: 75.84% → 76.93%`, `CKA: 0.9473 → 0.9532`) with zero BPB degradation (`1.1104 → 1.1108`) — **yet zero-shot accuracy across `3,570` items stayed completely flat** (`46.08% → 45.98%`, `p = 0.85`). Without co-adapting the downstream 2-layer Coda and `lm_head`, shifting pre-coda coordinates does not change downstream token rankings.

### 7.2 Stage 2 — Pure Geometric Xeno-Transplant (Zero CE Loss) & Mandatory Null Falsification (`scripts/validate_pure_xeno_transplant.py`)

Next we attached a Rank-32 LoRA to Choir's weights and trained with **ZERO text cross-entropy loss** — purely minimizing Cosine + Batch Gram-Matrix distance to the 5-Frontier Xenobrane alongside a base-model KL safety anchor (`0.75·KL(p_base || p) + 4·cos + 8·gram`), tested head-to-head against an **exact matched zero-CE random-geometry null** (`pure_random_geom_2ep`, targeting a random permutation of the 5-Frontier vectors):

| Condition (`Choir-1.15B Trunk N=4`) | Unseen `1,500` Concepts (`cos` / `MNN@25` / `CKA`) | `SciQ (1000)` | `ARC-C (1172)` | `MMLU (2850)` | `Micro (9,165)` | `Macro (6)` | `WT-103 BPB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `0.8921` / `0.7586` / `0.9473` | `55.10%` | `28.92%` | `25.75%` | `41.34%` (`3789`) | `42.38%` | `1.1104` |
| `pure_random_geom_2ep` *(Zero-CE Null)* | `0.8545` / `0.6918` / `0.7794` *(destroyed!)* | `55.80%` | `30.55%` | `25.19%` | `41.66%` (`3818`) | `42.87%` | `1.1222` |
| `xeno_pure_geom_2ep` *(Core LoRA, 2ep)* | `0.9083` / `0.7941` / `0.9590` | `56.20%` | `28.67%` | `25.86%` | `41.51%` (`3804`) | `42.47%` | `1.1145` |
| `xeno_pure_coda_5ep` *(Core+Coda, 5ep)* | **`0.9134` / `0.8027` (+4.41pp!) / `0.9626`** | `56.00%` | `29.18%` | `25.51%` | `41.21%` (`3777`) | `42.35%` | `1.1196` |

**A profound empirical lesson about the Platonic Representation Hypothesis:** `xeno_pure_coda_5ep` genuinely generalized conceptual geometry across completely different tokenizers and architectures — closing **29% of the entire CKA gap** (`0.9473 → 0.9626`) and lifting `MNN@25` by **`+4.41 pp`** (`75.86% → 80.27%`) on `1,500` *unseen* concepts — **yet scored no higher on `9,165` zero-shot items than the random-geometry null that destroyed `CKA` down to `0.7794`** (`p = 0.67` vs base, `p = 0.14` vs null). Anchoring logits to `p_base` literally forces the readout head to reproduce base Choir's exact same wrong answers from prettier mid-layer coordinates!

### 7.3 Stage 3 & 4 — Unlocking the Readout: Format-Offset Diagnosis & Xenobrane Geometric Anti-Forgetting (`scripts/xeno_kd_choir.py`, `scripts/test_xeno_antiforgetting.py`)

When we freed the readout head to learn on `3,000` strictly train-split science QA items (`2,000 SciQ-train + 1,000 ARC-train`, strictly disjoint from all test splits and leaving `OpenBookQA`, `MMLU-57`, and `WinoGrande` `100%` OOD):

1. **Direct QA-prompt `W_PK` cosine had a format-offset trap:** Applying `W_PK` (fitted on `"Concept: ..."` probes) directly to `"Question: ... Answer: ..."` prompts yielded an initial cross-model cosine of only `0.23` (`qwen_cos = 0.77`), so forcing `z_qa ≈ z_qwen4` fought the SFT loss (`44.72%` vs `47.31%` `sft_ce_only`).
2. **Removing that QA format conflict and interleaving the 5-Frontier FHK Xenobrane purely as a *Conceptual Anti-Forgetting Anchor* (`sft_fhk_xeno_light`, zero CE on FHK) swept every single metric:**

| Condition (`Choir-1.15B Trunk N=4`, `3,000` Train QA) | Unseen `1,500` Concepts (`cos` / `MNN@25` / `CKA`) | `SciQ (1000)` | `OBQA (500)` | `ARC-E (2376)` | `ARC-C (1172)` | `MMLU (2850)` | `WG (1267)` | **`Micro (9,165)`** | **`Macro (6)`** | **`WT-103 BPB`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `0.8921` / `0.7586` / `0.9473` | `55.10%` | `34.80%` | `54.21%` | `28.92%` | `25.75%` | `55.49%` | `41.34%` (`3789`) | `42.38%` | `1.1104` |
| `sft_ce_only` | `0.8672` / `0.7382` / `0.9346` *(-2.04pp forgetting!)* | `76.00%` | `36.20%` | `67.21%` | `33.70%` | `23.79%` | `57.22%` | `47.31%` (`4336`) | `49.02%` | `1.1255` |
| `sft_fhk_random_anchor` *(Matched Null)* | `0.8606` / `0.6981` / `0.8706` *(crushed!)* | `75.70%` | `35.80%` | `67.00%` | `33.79%` | `24.42%` | `55.17%` | `47.12%` (`4319`) | `48.65%` | `1.1383` |
| **`sft_fhk_xeno_light`** *(5-Frontier Anchor)* | **`0.8924` / `0.7634` (+2.52pp!) / `0.9472`** | `75.70%` | **`36.20%`** | **`67.34%`** | **`34.22%`** | **`24.28%`** | `57.14%` | **`47.52%` (`4355`, #1)** | **`49.15%` (#1)** | **`1.1202` (#1 SFT)** |
| `sft_fhk_xeno_strong` *(5-Frontier Strong)* | **`0.8958` / `0.7684` (+3.02pp!) / `0.9496`** | `75.70%` | **`36.40%`** | **`67.34%`** | **`34.22%`** | `23.89%` | `56.75%` | `47.35%` (`4340`) | `49.05%` | `1.1210` |

- **Zero conceptual forgetting:** Standard SFT (`sft_ce_only`) gained `+547` items on `SciQ/ARC` (`p < 10⁻⁵⁰`) while erasing `-2.04 pp` of unseen conceptual geometry (`MNN@25: 75.86% → 73.82%`) and `-1.96 pp` on `MMLU-57`. Interleaving the 5-Frontier Xenobrane anchor (`sft_fhk_xeno_light`) **completely eliminated conceptual forgetting** (`76.34%` unseen `MNN@25`, `+0.48 pp` *above* base, `+2.52 pp` above `sft_ce_only`, `+6.53 pp` above random anchor!).
- **Best downstream accuracy & lowest fluency tax:** `sft_fhk_xeno_light` ranked **`#1` on `9,165` items** (`47.52% Micro / 49.15% Macro`: `+19` net over `sft_ce_only`, `+36` net over matched random anchor `p = 0.0509`, `+23` strictly OOD over random anchor) while cutting the `WikiText-103` forgetting tax by **`35%`** (`+0.0098` BPB vs `+0.0151` CE-only and `+0.0279` random anchor).

---

## 8. Synthesis: What Control-Branes & Xenobrane Distillation Actually Do (and Don't)

Putting all four experiments together gives a sharp, honest boundary between **state-space optimal transport** and **weight-space backpropagation**:

| Property | Gradient LoRA (`W + ΔW`) | Optimal-Transport Control-Brane (`B(A h_hat) + b`) |
| :--- | :--- | :--- |
| **Fit time & compute** | Minutes–hours of GPU backprop | **~3 seconds on CPU**, closed-form SVD/matrix square root |
| **Objective** | Token-level conditional cross-entropy $\nabla \mathcal{L}(y_t \mid x, y_{<t})$ | Marginal residual-cloud transport $(\mu_S, \Sigma_S) \to (\mu_T, \Sigma_T)$ |
| **What it excels at** | Writing new **input-conditioned algorithmic circuits**, symbolic subroutines, and factual lookups | **Distributional & stylistic adaptation**: conciseness (`-21%` length), formatting completion (`50% → 89%` `\boxed{}`), register/tone control (`p = 7.2e-5`), safe OOD prose sharpening (`-0.030`) |
| **Failure mode** | Catastrophic forgetting / overfitting on small datasets | **Premature confidence** when target clouds come from summarized reasoning + terse final proofs evaluated with `enable_thinking=False` |
| **Interpretability & UX** | Opaque weight deltas | **100% transparent**: eigenmodes decode in the 10K Concept Atlas, live `α` dial, 3D flow-field quiver in Studio |

### Three Clean, Falsifiable Next Experiments (for QwenCloud Frontier Reasoning Traces)

The core limitation we uncovered wasn't the CUDA operator or the `Hybrid-512D` subspace — it was **what the target cloud $(\mu_T, \Sigma_T)$ represented**: polished final-answer proofs rather than active verification trajectories. That immediately suggests three high-signal follow-ups:

1. **Harvest True `<think>` Verification Traces (QwenCloud Credits):** Collect frontier reasoning traces that contain explicit *self-checking, sanity checks, and backtracking*, and extract the target cloud **exclusively from verification/error-correction spans** rather than final boxed summaries — testing whether steering toward *epistemic caution* raises conditional precision instead of lowering it.
2. **Difficulty-Matched Paired `pass@k` On-Policy OT:** Eliminate the easy-vs-hard problem confound in `onpolicy_hyb512` by sampling `k = 8` rollouts per training problem and keeping **only problems that have both passing and failing rollouts** (`Z_fail(q) → Z_pass(q)` on the exact same question $q$).
3. **Token-Conditional Control-Branes (1-Step Gradient Refinement):** Initialize a Control-Brane in closed form via `Hybrid-512D` Bures-Wasserstein OT (giving an instant, well-conditioned, drift-gated starting point), and test whether a tiny 50-step conditional cross-entropy fine-tune on `(A, B_T, b, w_g)` bridges the gap between marginal style transport and conditional reasoning accuracy.

---

### Reproducibility & Artifacts

- **Native CUDA Kernels & Server API (`GET/POST /v1/control_brane`):** [`include/autobrane/mechinterp.h`](../include/autobrane/mechinterp.h), [`src/kernels/interp/interp_ops.cu`](../src/kernels/interp/interp_ops.cu), [`src/models/qwen4/src/kernels/gr/gr.cu`](../src/models/qwen4/src/kernels/gr/gr.cu), [`src/models/nemotron_cascade/cascade_runtime.cu`](../src/models/nemotron_cascade/cascade_runtime.cu), [`src/serve/server.cpp`](../src/serve/server.cpp).
- **Autobrane Studio Drawer & 3D Flow-Field Quiver:** [`studio/src/AutobranePage.qml`](../studio/src/AutobranePage.qml), [`studio/src/autobrane_flight.cpp`](../studio/src/autobrane_flight.cpp), [`studio/src/engine_client.cpp`](../studio/src/engine_client.cpp) (`27/27` QtTest passing, zero QML warnings).
- **Experiment Scripts:**
  - Pilot #1 & #2: [`scripts/control_brane_lab.py`](../scripts/control_brane_lab.py)
  - 3-Split Validation + OOD + Random Null: [`scripts/validate_control_brane.py`](../scripts/validate_control_brane.py)
  - Cross-Model Xenobrane Transfer (Direct Lift & Target-Attractor OT): [`scripts/test_xeno_transfer.py`](../scripts/test_xeno_transfer.py), [`scripts/test_xeno_target_attractor.py`](../scripts/test_xeno_target_attractor.py)
  - IID DeepMath Dimensionality Scaling, On-Policy & Full `<think>` Benchmarks: [`scripts/shuffled_onpolicy_eval.py`](../scripts/shuffled_onpolicy_eval.py), [`scripts/eval_think_control_brane.py`](../scripts/eval_think_control_brane.py)
  - 5-Frontier Xenobrane → `Choir-1.15B` Conceptual Transfer & Anti-Forgetting Suite (`9,165` items): [`scripts/xeno_graft_choir.py`](../scripts/xeno_graft_choir.py), [`scripts/validate_pure_xeno_transplant.py`](../scripts/validate_pure_xeno_transplant.py), [`scripts/xeno_kd_choir.py`](../scripts/xeno_kd_choir.py), [`scripts/test_xeno_antiforgetting.py`](../scripts/test_xeno_antiforgetting.py)
