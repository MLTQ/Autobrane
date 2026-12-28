#!/usr/bin/env python3
"""
Rigorous Control-Brane Validation Suite (Train / Val / Strictly Held-Out Test + Null Controls + OOD)
====================================================================================================
Tests whether Bures-Wasserstein Optimal-Transport Control-Branes in 256D Xenobrane space genuinely
improve reasoning beyond:
  - Baseline (untouched model)
  - Random Null Control (exact norm-matched random 256D operator of identical rank & layer RMS)
  - Static Pin (1st-moment mean shift only)

Includes:
  - Strict Train (50) / Val (16, gain & layer selection) / Held-Out Test (50) split
  - SymPy-verified + normalized \\boxed{...} math equivalence grading
  - Exact two-sided paired McNemar's test + Wilcoxon signed-rank test + bootstrap 95% CIs
  - Out-of-domain safety check (10 OpenFrontier terminal_code + 10 general prose/factual QA)
  - Layer ablation (all 4 taps [L9,L19,L29,L39] vs middle reasoning taps only [L9,L19,L29])
  - Portable 256D Xenobrane Control-Brane export for zero-shot cross-model transfer!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_brane_lab import (
    XbrnPack,
    build_teacher_completion,
    clear_control_brane,
    eval_conditional_nll,
    extract_boxed,
    extract_residuals,
    f32_b64,
    fetch_openfrontier_math,
    generate_chat,
    http_json,
    load_xbrn_v1,
    mount_control_brane,
    normalize_h,
    normalize_math_answer,
    ridge_pinv_right,
    sym_mat_pow,
)


# ── Enhanced Symbolic Math Equivalence Grader ──────────────────────────────────────────────────────


def _strip_qualifiers(s: str) -> str:
    s = s.strip()
    # Normalize "f(x)=0 for all x" -> "f(x)=0"
    s = re.sub(r"\\text\{\s*for\s+all[^}]*\}", "", s, flags=re.I)
    s = re.sub(r"\bfor\s+all\s+[a-zA-Z0-9,\s\\in]+$", "", s, flags=re.I)
    return s.strip()


def _try_sympy_parse(expr_s: str):
    if not expr_s or len(expr_s) > 80:
        return None
    s = expr_s
    s = re.sub(r"\\(left|right|displaystyle|textstyle|mathrm|mathbf)\b", "", s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\pi", "pi").replace(r"\infty", "oo").replace(r"\cdot", "*").replace(r"\times", "*")
    # Simple \frac{a}{b} -> ((a)/(b))
    for _ in range(4):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + s[m.end() :]
    for _ in range(4):
        m = re.search(r"\\sqrt\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"sqrt({m.group(1)})" + s[m.end() :]
    s = s.replace("^", "**")
    if "\\" in s or "{" in s or "}" in s:
        return None
    try:
        return sp.sympify(s, locals={"pi": sp.pi, "e": sp.E, "oo": sp.oo, "sqrt": sp.sqrt, "ln": sp.log, "log": sp.log})
    except Exception:
        return None


def math_equiv(pred: str | None, gold: str | None) -> bool:
    if not pred or not gold:
        return False
    p_clean = _strip_qualifiers(pred)
    g_clean = _strip_qualifiers(gold)
    np_ = normalize_math_answer(p_clean)
    ng_ = normalize_math_answer(g_clean)
    if not np_ or not ng_:
        return False
    if np_ == ng_:
        return True
    # Case-insensitive Yes/No/True/False match
    if np_.lower() in {"yes", "no", "true", "false"} and np_.lower() == ng_.lower():
        return True
    # Numeric float match
    try:
        if abs(float(np_) - float(ng_)) < 1e-6:
            return True
    except ValueError:
        pass
    # SymPy exact algebraic equivalence (handles \frac{2\pi}{3} == 2*pi/3, etc.)
    sp_p = _try_sympy_parse(p_clean)
    sp_g = _try_sympy_parse(g_clean)
    if sp_p is not None and sp_g is not None:
        try:
            diff = sp.simplify(sp_p - sp_g)
            if diff == 0:
                return True
            if diff.is_number and abs(complex(diff.evalf())) < 1e-6:
                return True
        except Exception:
            pass
    return False


# ── Out-Of-Domain Safety Suite (OpenFrontier terminal_code + General Prose) ────────────────────────


GENERAL_PROSE_SUITE = [
    (
        "Explain briefly why Roman concrete has survived for two millennia in seawater.\n\n",
        "Roman marine concrete was mixed with volcanic ash (pozzolana) and quicklime. When seawater infiltrates microcracks, it reacts with the lime and volcanic aluminosilicates to crystallize rare interlocking minerals such as aluminum tobermorite and phillipsite, actively sealing fractures and strengthening the matrix over centuries.",
    ),
    (
        "Summarize the ecological role of mycorrhizal fungi in temperate forests.\n\n",
        "Mycorrhizal fungi form symbiotic networks with tree roots, trading soil-foraged phosphorus, nitrogen, and water for photosynthesized carbohydrates. These hyphal webs also bind soil aggregates, buffer drought stress, and shuttle chemical defense signals between neighboring trees.",
    ),
    (
        "What is the difference between a process and a thread in an operating system?\n\n",
        "A process is an isolated execution environment with its own virtual address space, file descriptors, and kernel state. Threads live inside a process and share its heap and memory mappings while maintaining independent stacks, program counters, and CPU register contexts.",
    ),
    (
        "Describe how the printing press changed scientific publishing in early modern Europe.\n\n",
        "Movable type lowered the cost of reproducing identical diagrams, astronomical tables, and experimental logs across borders. Scholars could independently verify or refute calculations from the exact same edition, turning natural philosophy from solitary commentary into cumulative peer scrutiny.",
    ),
    (
        "Why does bread dough rise when fermented with baker's yeast?\n\n",
        "Saccharomyces cerevisiae metabolizes simple sugars in flour through anaerobic fermentation, releasing carbon dioxide gas and ethanol. The elastic gluten network formed during kneading traps these gas bubbles, expanding the dough into an airy crumb during proofing and oven spring.",
    ),
    (
        "Explain the principle behind GPS trilateration in two or three sentences.\n\n",
        "Each GPS satellite broadcasts its precise ephemeris and an atomic-clock timestamp. A receiver measures the travel time of signals from at least four satellites to solve simultaneously for its three-dimensional position and its own local clock offset.",
    ),
    (
        "What causes the color shift of the sky from blue at midday to red at sunset?\n\n",
        "Air molecules scatter shorter blue wavelengths far more strongly than longer red wavelengths via Rayleigh scattering. At sunset, sunlight traverses a much thicker path through the atmosphere, depleting the blue light before it reaches the observer and leaving warm oranges and reds.",
    ),
    (
        "Briefly explain double-entry bookkeeping and why it reduces accounting errors.\n\n",
        "Every financial transaction is recorded as equal debits and credits across at least two accounts, preserving the identity Assets = Liabilities + Equity. Any single-sided omission or transcription mistake breaks the trial balance immediately, making discrepancies straightforward to detect.",
    ),
    (
        "How does a heat pump heat a house in winter more efficiently than an electric space heater?\n\n",
        "Rather than converting electrical energy directly into heat at 100% efficiency, a heat pump uses a refrigerant vapor-compression cycle to move ambient thermal energy from the outdoor air into the building. This typically delivers two to four units of heat per unit of electricity consumed.",
    ),
    (
        "What distinguishes igneous, sedimentary, and metamorphic rocks?\n\n",
        "Igneous rocks crystallize directly from molten magma or lava; sedimentary rocks form from the compaction and cementation of weathered particles or precipitated minerals; metamorphic rocks arise when existing rocks are recrystallized under intense heat and pressure without fully melting.",
    ),
]


def fetch_openfrontier_code(cache_path: Path, target_rows: int = 10) -> list[tuple[str, str]]:
    if cache_path.exists():
        rows = [json.loads(l) for l in cache_path.read_text().splitlines() if l.strip()]
        if len(rows) >= target_rows:
            return [(r["prefix"], r["completion"]) for r in rows[:target_rows]]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    offset = 0
    while len(out) < target_rows and offset < 1200:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode(
                {
                    "dataset": "aimar00/OpenFrontier-10K",
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": 100,
                }
            )
        )
        data = http_json(url, timeout=30.0)
        for item in data.get("rows", []):
            r = item.get("row", {})
            if r.get("domain") != "terminal_code":
                continue
            p = (r.get("prompt") or "").strip()
            s = (r.get("solution") or "").strip()
            if p and s and len(p) < 1600:
                out.append({"prefix": p + "\n\n", "completion": s[:1000]})
                if len(out) >= target_rows:
                    break
        offset += 100
        time.sleep(0.15)
    with cache_path.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return [(r["prefix"], r["completion"]) for r in out]


# ── Exact Statistical Tests ────────────────────────────────────────────────────────────────────────


def mcnemar_exact(base_flags: list[bool], cand_flags: list[bool]) -> dict[str, Any]:
    gained = sum(1 for b, c in zip(base_flags, cand_flags) if (not b) and c)
    lost = sum(1 for b, c in zip(base_flags, cand_flags) if b and (not c))
    n_disc = gained + lost
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(gained, n_disc, 0.5, alternative="two-sided").pvalue)
    return {"gained": gained, "lost": lost, "discordant": n_disc, "p_two_sided": round(pval, 5)}


def paired_nll_stats(base_nlls: list[float], cand_nlls: list[float]) -> dict[str, Any]:
    deltas = np.array(cand_nlls, dtype=np.float64) - np.array(base_nlls, dtype=np.float64)
    mean_d = float(deltas.mean())
    improved = int(np.sum(deltas < 0))
    rng = np.random.default_rng(12345)
    boots = [float(rng.choice(deltas, size=len(deltas), replace=True).mean()) for _ in range(4000)]
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    try:
        w_stat, w_p = stats.wilcoxon(deltas)
        w_p = float(w_p)
    except Exception:
        w_p = 1.0
    return {
        "mean_delta_nll": round(mean_d, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "improved_count": improved,
        "total": len(deltas),
        "wilcoxon_p": round(w_p, 6),
    }


# ── Portable 256D Xenobrane Control-Brane Fitting + Norm-Matched Random Null ───────────────────────


def fit_portable_xenobrane_controllers(
    pack: XbrnPack,
    tap_indices: list[int],
    h_free: np.ndarray,
    h_teacher: np.ndarray,
    rank: int = 48,
    cov_shrink: float = 0.15,
    max_rms_ratio: float = 0.25,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Fits controllers strictly in shared 256D Xenobrane coordinates, returns:
      - portable_256d: model-agnostic dict storing (M_ot, d_ot, w_g, b_g) in 256D Xenobrane space
        (can be lifted ZERO-SHOT onto any other model with a Xenobrane XBRN pack!)
      - specs: dict of model-mounted ControlBraneSpec JSON payloads for:
          static_pin, ot_cbrane, ot_gated_all, ot_gated_mid, random_null
    """
    portable_layers = []
    static_layers = []
    ot_layers = []
    ot_gated_layers = []
    random_layers = []

    rng_null = np.random.default_rng(20261224)

    for ti_local, ti_pack in enumerate(tap_indices):
        layer_id = pack.layer_indices[ti_pack]
        label = pack.tap_labels[ti_pack]
        rel_depth = float(layer_id) / max(1.0, float(pack.layer_indices[-1]))
        H = pack.hidden_dim
        K = pack.k_dim
        mu = pack.mu_x[ti_pack]
        W = pack.w_pk[ti_pack]
        W_pinv = ridge_pinv_right(W, 1e-2)

        hf_hat = normalize_h(h_free[:, ti_local, :], mu)
        ht_hat = normalize_h(h_teacher[:, ti_local, :], mu)
        zs = (hf_hat @ W).astype(np.float64)
        zt = (ht_hat @ W).astype(np.float64)

        mu_s = zs.mean(axis=0)
        mu_t = zt.mean(axis=0)
        dz_mean = (mu_t - mu_s).astype(np.float32)

        # 1. Static Pin
        bias_static = (dz_mean @ W_pinv).astype(np.float32)
        static_layers.append(
            {
                "layer": layer_id,
                "hidden_dim": H,
                "rank": 0,
                "nonlinear": False,
                "has_gate": False,
                "layer_scale": 1.0,
                "max_rms_ratio": max_rms_ratio,
                "mu_b64": f32_b64(mu),
                "bias_b64": f32_b64(bias_static),
            }
        )

        # 2. Bures-Wasserstein Optimal Transport in 256D Xenobrane space
        zs_c = zs - mu_s[None, :]
        zt_c = zt - mu_t[None, :]
        cov_s = (zs_c.T @ zs_c) / max(1, len(zs) - 1)
        cov_t = (zt_c.T @ zt_c) / max(1, len(zt) - 1)
        tr_s = float(np.trace(cov_s)) / K
        tr_t = float(np.trace(cov_t)) / K
        S_reg = (1.0 - cov_shrink) * cov_s + cov_shrink * max(tr_s, 1e-6) * np.eye(K)
        T_reg = (1.0 - cov_shrink) * cov_t + cov_shrink * max(tr_t, 1e-6) * np.eye(K)

        S_half = sym_mat_pow(S_reg, 0.5)
        S_invhalf = sym_mat_pow(S_reg, -0.5)
        A_ot = S_invhalf @ sym_mat_pow(S_half @ T_reg @ S_half, 0.5) @ S_invhalf
        M_ot = (A_ot - np.eye(K)).astype(np.float32)
        d_ot = (mu_t - A_ot @ mu_s).astype(np.float32)

        U, S_vals, Vt = np.linalg.svd(M_ot.astype(np.float64), full_matrices=False)
        R = min(rank, K, len(S_vals))
        sqS = np.sqrt(np.maximum(S_vals[:R], 1e-12))
        M1 = (sqS[:, None] * Vt[:R, :]).astype(np.float32)
        M2 = (U[:, :R] * sqS[None, :]).astype(np.float32)

        A_ot_h = (M1 @ W.T).astype(np.float32)
        B_T_ot_h = (M2.T @ W_pinv).astype(np.float32)
        bias_ot_h = (d_ot @ W_pinv).astype(np.float32)

        ot_layers.append(
            {
                "layer": layer_id,
                "hidden_dim": H,
                "rank": R,
                "nonlinear": False,
                "has_gate": False,
                "layer_scale": 1.0,
                "max_rms_ratio": max_rms_ratio,
                "mu_b64": f32_b64(mu),
                "A_b64": f32_b64(A_ot_h),
                "B_T_b64": f32_b64(B_T_ot_h),
                "bias_b64": f32_b64(bias_ot_h),
            }
        )

        # 3. Calibrated Drift Gate in 256D Xenobrane space
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42 + ti_pack)
        n_sub = min(len(zs), len(zt), 6000)
        rng_g = np.random.default_rng(42 + ti_pack)
        is_idx = rng_g.choice(len(zs), size=n_sub, replace=False)
        it_idx = rng_g.choice(len(zt), size=n_sub, replace=False)
        gx = torch.from_numpy(np.concatenate([zs[is_idx], zt[it_idx]], axis=0).astype(np.float32)).to(dev)
        gy = torch.cat([torch.ones(n_sub, device=dev), torch.zeros(n_sub, device=dev)], dim=0)
        gate_lin = nn.Linear(K, 1).to(dev)
        opt_g = torch.optim.AdamW(gate_lin.parameters(), lr=1e-2, weight_decay=4.0)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(200):
            opt_g.zero_grad()
            loss_g = bce(gate_lin(gx).squeeze(-1), 0.15 + 0.70 * gy)
            loss_g.backward()
            opt_g.step()
        with torch.no_grad():
            g_s = float(torch.sigmoid(gate_lin(gx[:n_sub])).mean().item())
            g_t = float(torch.sigmoid(gate_lin(gx[n_sub:])).mean().item())
            w_g_k = gate_lin.weight.detach().squeeze(0).cpu().numpy().astype(np.float32)
            b_g = float(gate_lin.bias.detach().item())
        gate_w_h = (W @ w_g_k).astype(np.float32)

        ot_gated_layers.append(
            {
                "layer": layer_id,
                "hidden_dim": H,
                "rank": R,
                "nonlinear": False,
                "has_gate": True,
                "layer_scale": 1.0,
                "max_rms_ratio": max_rms_ratio,
                "gate_b": b_g,
                "mu_b64": f32_b64(mu),
                "A_b64": f32_b64(A_ot_h),
                "B_T_b64": f32_b64(B_T_ot_h),
                "bias_b64": f32_b64(bias_ot_h),
                "gate_w_b64": f32_b64(gate_w_h),
            }
        )

        # 4. Exact Norm-Matched Random Null Control in 256D Xenobrane space!
        # Random orthogonal rotation Q applied to BOTH M_ot and d_ot and w_g_k so
        # singular spectrum, rank, bias norm, and gate distribution norm are IDENTICAL,
        # while destroying all semantic alignment with the teacher!
        Q_rand, _ = np.linalg.qr(rng_null.standard_normal((K, K)))
        Q_rand = Q_rand.astype(np.float32)
        M1_rand = (M1 @ Q_rand).astype(np.float32)
        M2_rand = (Q_rand @ M2).astype(np.float32)
        d_rand = (Q_rand @ d_ot).astype(np.float32)
        wg_rand = (Q_rand @ w_g_k).astype(np.float32)
        random_layers.append(
            {
                "layer": layer_id,
                "hidden_dim": H,
                "rank": R,
                "nonlinear": False,
                "has_gate": True,
                "layer_scale": 1.0,
                "max_rms_ratio": max_rms_ratio,
                "gate_b": b_g,
                "mu_b64": f32_b64(mu),
                "A_b64": f32_b64(M1_rand @ W.T),
                "B_T_b64": f32_b64(M2_rand.T @ W_pinv),
                "bias_b64": f32_b64(d_rand @ W_pinv),
                "gate_w_b64": f32_b64(W @ wg_rand),
            }
        )

        portable_layers.append(
            {
                "source_layer": layer_id,
                "source_label": label,
                "rel_depth": round(rel_depth, 4),
                "k_dim": K,
                "rank": R,
                "max_rms_ratio": max_rms_ratio,
                "gate_mean_student": round(g_s, 3),
                "gate_mean_teacher": round(g_t, 3),
                "M1_b64": f32_b64(M1),
                "M2_b64": f32_b64(M2),
                "d_ot_b64": f32_b64(d_ot),
                "dz_mean_b64": f32_b64(dz_mean),
                "w_g_b64": f32_b64(w_g_k),
                "gate_b": b_g,
            }
        )

    portable_256d = {
        "format": "xenobrane_control_brane_v1",
        "source_model": "qwen4",
        "source_dataset": "aimar00/OpenFrontier-10K",
        "k_dim": pack.k_dim,
        "concept_count": pack.concept_count,
        "rank": rank,
        "layers": portable_layers,
    }

    specs = {
        "random_null": {
            "name": "openfrontier-random-null",
            "source": "norm-matched random 256D null",
            "mode": "random_null",
            "scale": 1.0,
            "layers": random_layers,
        },
        "static_pin": {
            "name": "openfrontier-static-pin",
            "source": "aimar00/OpenFrontier-10K",
            "mode": "static_pin",
            "scale": 1.0,
            "layers": static_layers,
        },
        "ot_cbrane": {
            "name": "openfrontier-ot-cbrane",
            "source": "aimar00/OpenFrontier-10K",
            "mode": "optimal_transport",
            "scale": 1.0,
            "layers": ot_layers,
        },
        "ot_gated_all": {
            "name": "openfrontier-ot-gated-all",
            "source": "aimar00/OpenFrontier-10K",
            "mode": "ot_gated",
            "scale": 1.0,
            "layers": ot_gated_layers,
        },
        "ot_gated_mid": {
            "name": "openfrontier-ot-gated-mid",
            "source": "aimar00/OpenFrontier-10K",
            "mode": "ot_gated_mid",
            "scale": 1.0,
            "layers": ot_gated_layers[:-1] if len(ot_gated_layers) > 1 else ot_gated_layers,
        },
    }
    return portable_256d, specs


def lift_portable_to_target_pack(
    portable_256d: dict[str, Any],
    target_pack: XbrnPack,
    use_gate: bool = True,
    static_only: bool = False,
    skip_final_layer: bool = False,
) -> dict[str, Any]:
    """Zero-shot lifts a portable 256D Xenobrane Control-Brane onto ANY target model's XBRN pack
    by matching relative cortical depth and lifting via the target model's own W_PK / W_PK^+!
    """
    from control_brane_lab import b64_f32

    target_layers_all = target_pack.layer_indices
    max_target_l = max(1, target_layers_all[-1])
    target_rel = [float(l) / float(max_target_l) for l in target_layers_all]

    src_layers = portable_256d["layers"]
    if skip_final_layer and len(src_layers) > 1:
        src_layers = src_layers[:-1]

    out_layers = []
    used_target_taps = set()
    for sl in src_layers:
        rd = float(sl["rel_depth"])
        # Pick closest unused target tap by relative depth
        best_ti = min(
            (ti for ti in range(target_pack.num_taps) if ti not in used_target_taps),
            key=lambda ti: abs(target_rel[ti] - rd),
        )
        used_target_taps.add(best_ti)
        t_layer = target_pack.layer_indices[best_ti]
        H = target_pack.hidden_dim
        K = target_pack.k_dim
        mu = target_pack.mu_x[best_ti]
        W = target_pack.w_pk[best_ti]
        W_pinv = ridge_pinv_right(W, 1e-2)

        R = int(sl["rank"])
        if static_only:
            dz_mean = b64_f32(sl["dz_mean_b64"])
            out_layers.append(
                {
                    "layer": t_layer,
                    "hidden_dim": H,
                    "rank": 0,
                    "nonlinear": False,
                    "has_gate": False,
                    "layer_scale": 1.0,
                    "max_rms_ratio": float(sl["max_rms_ratio"]),
                    "mu_b64": f32_b64(mu),
                    "bias_b64": f32_b64(dz_mean @ W_pinv),
                }
            )
        else:
            M1 = b64_f32(sl["M1_b64"]).reshape(R, K)
            M2 = b64_f32(sl["M2_b64"]).reshape(K, R)
            d_ot = b64_f32(sl["d_ot_b64"])
            w_g = b64_f32(sl["w_g_b64"])
            layer_obj: dict[str, Any] = {
                "layer": t_layer,
                "hidden_dim": H,
                "rank": R,
                "nonlinear": False,
                "has_gate": use_gate,
                "layer_scale": 1.0,
                "max_rms_ratio": float(sl["max_rms_ratio"]),
                "gate_b": float(sl["gate_b"]),
                "mu_b64": f32_b64(mu),
                "A_b64": f32_b64(M1 @ W.T),
                "B_T_b64": f32_b64(M2.T @ W_pinv),
                "bias_b64": f32_b64(d_ot @ W_pinv),
            }
            if use_gate:
                layer_obj["gate_w_b64"] = f32_b64(W @ w_g)
            out_layers.append(layer_obj)

    return {
        "name": f"xeno-transferred-{portable_256d['source_model']}",
        "source": f"zero-shot Xenobrane transfer from {portable_256d['source_model']}",
        "mode": "static_pin" if static_only else ("ot_gated" if use_gate else "optimal_transport"),
        "scale": 1.0,
        "layers": out_layers,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Rigorous 3-Split Control-Brane Validation Suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8029")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument(
        "--pack",
        default="/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin",
    )
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--train-max-tokens", type=int, default=768)
    ap.add_argument("--eval-max-tokens", type=int, default=1280)
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--cov-shrink", type=float, default=0.15)
    ap.add_argument(
        "--out-dir",
        default="/home/m/.local/share/autobrane/control_branes/validation_v1",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pack = load_xbrn_v1(args.pack)
    tap_indices = list(range(pack.num_taps))
    target_layers = [pack.layer_indices[i] for i in tap_indices]
    print(f"[1/7] Loaded pack {Path(args.pack).name}: C={pack.concept_count} K={pack.k_dim} layers={target_layers}")

    total_needed = args.n_train + args.n_val + args.n_test
    cache_math = out_dir.parent / "cache" / "openfrontier_10k_math_200.jsonl"
    all_rows = fetch_openfrontier_math(cache_math, target_rows=total_needed + 10)
    if len(all_rows) < total_needed:
        raise RuntimeError(f"Fetched {len(all_rows)} math rows, need {total_needed}")

    train_rows = all_rows[: args.n_train]
    val_rows = all_rows[args.n_train : args.n_train + args.n_val]
    test_rows = all_rows[args.n_train + args.n_val : total_needed]
    print(
        f"[2/7] Strict 3-way split on OpenFrontier-10K math: "
        f"Train={len(train_rows)} | Val={len(val_rows)} | Strictly Held-Out Test={len(test_rows)}"
    )

    code_ood = fetch_openfrontier_code(out_dir.parent / "cache" / "openfrontier_10k_code_20.jsonl", target_rows=10)
    print(f"      Loaded OOD safety suite: {len(code_ood)} terminal_code + {len(GENERAL_PROSE_SUITE)} general prose")

    clear_control_brane(args.base_url, args.model)

    # ── Phase 3: Harvest Train Student Rollouts (incremental cache) ──
    rollout_file = out_dir / f"train_rollouts_{args.model}_{args.n_train}.json"
    train_rollouts: list[dict[str, Any]] = json.loads(rollout_file.read_text()) if rollout_file.exists() else []
    if len(train_rollouts) < len(train_rows):
        print(f"[3/7] Generating unguided train rollouts ({len(train_rollouts)} -> {len(train_rows)}, max_tok={args.train_max_tokens})...")
        t0 = time.time()
        n_ok = sum(int(r["passed"]) for r in train_rollouts)
        for i in range(len(train_rollouts), len(train_rows)):
            row = train_rows[i]
            reas, ans = generate_chat(
                args.base_url, args.model, row["prompt"],
                max_tokens=args.train_max_tokens, temperature=0.0, enable_thinking=False
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            ok = math_equiv(pred, row["gold_boxed"])
            n_ok += int(ok)
            train_rollouts.append({
                "id": row["id"], "student_text": full_s, "pred": pred, "gold": row["gold_boxed"], "passed": ok
            })
            rollout_file.write_text(json.dumps(train_rollouts, indent=2))
            if (i + 1) % 6 == 0 or (i + 1) == len(train_rows):
                print(f"      train {i+1}/{len(train_rows)} | pass={n_ok}/{i+1} ({100*n_ok/(i+1):.1f}%) | {time.time()-t0:.1f}s")
    else:
        print(f"[3/7] Loaded {len(train_rollouts)} cached train rollouts.")

    # ── Phase 4: Extract Dense all_tokens Completion Trajectories ──
    npz_cache = out_dir / f"train_tokens_{args.model}_{args.n_train}.npz"
    if npz_cache.exists():
        zdata = np.load(npz_cache)
        h_free, h_teacher = zdata["h_free"], zdata["h_teacher"]
        print(f"[4/7] Loaded cached dense token clouds: student={h_free.shape[0]:,}, teacher={h_teacher.shape[0]:,}")
    else:
        print(f"[4/7] Extracting dense all_tokens completion trajectories across {len(train_rows)} train problems...")
        free_chunks, teach_chunks = [], []
        for idx, (row, ro) in enumerate(zip(train_rows, train_rollouts)):
            pref = row["prompt"] + "\n\n"
            t_comp = build_teacher_completion(row, 1400)
            s_comp = (ro["student_text"] or "Let us solve this problem.")[:1400]
            p_len = extract_residuals(args.base_url, args.model, [pref], [target_layers[0]], pool="all_tokens", batch_size=1).shape[0]
            f_arr = extract_residuals(args.base_url, args.model, [pref + s_comp], target_layers, pool="all_tokens", batch_size=1)
            t_arr = extract_residuals(args.base_url, args.model, [pref + t_comp], target_layers, pool="all_tokens", batch_size=1)
            if f_arr.shape[0] > p_len + 2:
                free_chunks.append(f_arr[p_len:])
            if t_arr.shape[0] > p_len + 2:
                teach_chunks.append(t_arr[p_len:])
        h_free = np.concatenate(free_chunks, axis=0)
        h_teacher = np.concatenate(teach_chunks, axis=0)
        np.savez(npz_cache, h_free=h_free, h_teacher=h_teacher)
        print(f"      Harvested {h_free.shape[0]:,} student tokens & {h_teacher.shape[0]:,} teacher tokens.")

    # ── Phase 5: Fit Portable 256D Xenobrane Control-Branes + Norm-Matched Null Control ──
    print("[5/7] Fitting Portable 256D Xenobrane Control-Branes & Norm-Matched Random Null...")
    portable_256d, specs = fit_portable_xenobrane_controllers(
        pack=pack, tap_indices=tap_indices, h_free=h_free, h_teacher=h_teacher,
        rank=args.rank, cov_shrink=args.cov_shrink
    )
    (out_dir / "portable_xenobrane_cb.json").write_text(json.dumps(portable_256d))
    for k, sp_obj in specs.items():
        (out_dir / f"{k}.cbrane.json").write_text(json.dumps(sp_obj))

    # ── Phase 6: Select Scale Strictly on Validation Split (16 problems) — ZERO Test Leakage! ──
    print(f"[6/7] Selecting optimal gain strictly on Val split ({len(val_rows)} problems)...")

    def score_nll_list(rows_pairs: list[tuple[str, str]]) -> tuple[float, list[float]]:
        tot_nll, tot_tok = 0.0, 0
        per_item = []
        for pref, comp in rows_pairs:
            nll, ntok = eval_conditional_nll(args.base_url, args.model, pref, comp)
            tot_nll += nll * ntok
            tot_tok += ntok
            per_item.append(nll)
        return tot_nll / max(1, tot_tok), per_item

    val_pairs = [(r["prompt"] + "\n\n", build_teacher_completion(r, 1200)) for r in val_rows]
    test_pairs = [(r["prompt"] + "\n\n", build_teacher_completion(r, 1200)) for r in test_rows]

    clear_control_brane(args.base_url, args.model)
    val_base_nll, _ = score_nll_list(val_pairs)
    print(f"      [VAL] baseline      : NLL={val_base_nll:.4f} (PPL={math.exp(val_base_nll):.3f})")

    val_sweep: dict[str, Any] = {"baseline": val_base_nll}
    best_scale: dict[str, float] = {}
    scale_grid = {
        "static_pin": [0.15, 0.25, 0.35],
        "ot_gated_all": [0.30, 0.45, 0.60],
        "ot_gated_mid": [0.35, 0.55, 0.75],
    }
    for cname, grid in scale_grid.items():
        best_n, best_s = 1e9, grid[0]
        rows_sw = []
        for sc in grid:
            mount_control_brane(args.base_url, args.model, dict(specs[cname], scale=sc))
            nll, _ = score_nll_list(val_pairs)
            rows_sw.append({"scale": sc, "nll": nll, "delta": nll - val_base_nll})
            print(f"      [VAL] {cname:14s} (scale={sc:.2f}): NLL={nll:.4f} ({nll - val_base_nll:+.4f})")
            if nll < best_n:
                best_n, best_s = nll, sc
        val_sweep[cname] = rows_sw
        best_scale[cname] = best_s

    # Pick winning OT+Gate variant (all 4 layers vs middle 3 layers) strictly by Val NLL
    best_ot_name = "ot_gated_all" if min(r["nll"] for r in val_sweep["ot_gated_all"]) <= min(r["nll"] for r in val_sweep["ot_gated_mid"]) else "ot_gated_mid"
    best_scale["random_null"] = best_scale["ot_gated_all"]
    print(f"      Selected on Val: static_pin@{best_scale['static_pin']}, {best_ot_name}@{best_scale[best_ot_name]} (null@{best_scale['random_null']})")

    # ── Phase 7: Strictly Held-Out Test Evaluation (50 Math + 10 Code OOD + 10 Prose OOD) ──
    print(f"\n[7/7] STRICTLY HELD-OUT TEST EVALUATION ({len(test_rows)} Math + 10 Code OOD + 10 Prose OOD)")

    eval_roster = [
        ("baseline", None, 0.0),
        ("random_null", specs["random_null"], best_scale["random_null"]),
        ("static_pin", specs["static_pin"], best_scale["static_pin"]),
        (best_ot_name, specs[best_ot_name], best_scale[best_ot_name]),
    ]
    # Also include the other OT variant in NLL + OOD checks for full layer ablation!
    other_ot = "ot_gated_mid" if best_ot_name == "ot_gated_all" else "ot_gated_all"
    nll_roster = eval_roster + [(other_ot, specs[other_ot], best_scale[other_ot])]

    report: dict[str, Any] = {
        "config": vars(args),
        "val_sweep": val_sweep,
        "selected_ot_variant": best_ot_name,
        "heldout_nll": {},
        "ood_code_nll": {},
        "ood_prose_nll": {},
        "heldout_accuracy": {},
        "significance": {},
    }

    base_math_list: list[float] = []
    base_code_list: list[float] = []
    base_prose_list: list[float] = []

    for cname, cspec, sc in nll_roster:
        if cspec is None:
            clear_control_brane(args.base_url, args.model)
        else:
            mount_control_brane(args.base_url, args.model, dict(cspec, scale=sc))
        m_nll, m_list = score_nll_list(test_pairs)
        c_nll, c_list = score_nll_list(code_ood)
        p_nll, p_list = score_nll_list(GENERAL_PROSE_SUITE)
        if cname == "baseline":
            base_math_list, base_code_list, base_prose_list = m_list, c_list, p_list
            m_st = c_st = p_st = {"mean_delta_nll": 0.0}
        else:
            m_st = paired_nll_stats(base_math_list, m_list)
            c_st = paired_nll_stats(base_code_list, c_list)
            p_st = paired_nll_stats(base_prose_list, p_list)
        report["heldout_nll"][cname] = {"scale": sc, "nll": round(m_nll, 5), "ppl": round(math.exp(m_nll), 4), "stats": m_st}
        report["ood_code_nll"][cname] = {"scale": sc, "nll": round(c_nll, 5), "ppl": round(math.exp(c_nll), 4), "stats": c_st}
        report["ood_prose_nll"][cname] = {"scale": sc, "nll": round(p_nll, 5), "ppl": round(math.exp(p_nll), 4), "stats": p_st}
        print(
            f"  [TEST NLL] {cname:14s} (s={sc:.2f}) | Math={m_nll:.4f} ({m_st.get('mean_delta_nll',0):+.4f}, p={m_st.get('wilcoxon_p','-')}) "
            f"| CodeOOD={c_nll:.4f} ({c_st.get('mean_delta_nll',0):+.4f}) "
            f"| ProseOOD={p_nll:.4f} ({p_st.get('mean_delta_nll',0):+.4f})"
        )

    # Full 50-problem Generative Math Exact-Match across the 4 primary conditions (incremental save!)
    print(f"\n--- Strictly Held-Out Generative Math Exact-Match (N={len(test_rows)}, max_tokens={args.eval_max_tokens}) ---")
    for cname, cspec, sc in eval_roster:
        if cspec is None:
            clear_control_brane(args.base_url, args.model)
        else:
            mount_control_brane(args.base_url, args.model, dict(cspec, scale=sc))

        item_cache = out_dir / f"test_gen_{args.model}_{cname}_s{sc:.2f}.json"
        items: list[dict[str, Any]] = json.loads(item_cache.read_text()) if item_cache.exists() else []
        t0 = time.time()
        for i in range(len(items), len(test_rows)):
            row = test_rows[i]
            reas, ans = generate_chat(
                args.base_url, args.model, row["prompt"],
                max_tokens=args.eval_max_tokens, temperature=0.0, enable_thinking=False
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            ok = math_equiv(pred, row["gold_boxed"])
            items.append({
                "id": row["id"],
                "passed": ok,
                "boxed": pred is not None,
                "pred": pred,
                "gold": row["gold_boxed"],
                "chars": len(full_s),
                "text": full_s,
            })
            item_cache.write_text(json.dumps(items, indent=2))
            if (i + 1) % 10 == 0 or (i + 1) == len(test_rows):
                corr = sum(int(x["passed"]) for x in items)
                bx = sum(int(x["boxed"]) for x in items)
                print(
                    f"  [GEN] {cname:14s} {i+1:2d}/{len(test_rows)} | "
                    f"acc={corr}/{i+1} ({100*corr/(i+1):.1f}%) | "
                    f"boxed={bx}/{i+1} | prec={100*corr/max(1,bx):.1f}% | {time.time()-t0:.0f}s"
                )
        corr = sum(int(x["passed"]) for x in items)
        bx = sum(int(x["boxed"]) for x in items)
        report["heldout_accuracy"][cname] = {
            "scale": sc,
            "correct": corr,
            "boxed": bx,
            "total": len(items),
            "accuracy_pct": round(100.0 * corr / max(1, len(items)), 2),
            "precision_given_boxed_pct": round(100.0 * corr / max(1, bx), 2),
            "mean_chars": round(float(np.mean([x["chars"] for x in items])), 1),
            "flags": [bool(x["passed"]) for x in items],
        }

    # Exact paired McNemar significance tests
    base_flags = report["heldout_accuracy"]["baseline"]["flags"]
    null_flags = report["heldout_accuracy"]["random_null"]["flags"]
    stat_flags = report["heldout_accuracy"]["static_pin"]["flags"]
    ot_flags = report["heldout_accuracy"][best_ot_name]["flags"]

    report["significance"] = {
        "static_pin_vs_baseline": mcnemar_exact(base_flags, stat_flags),
        "random_null_vs_baseline": mcnemar_exact(base_flags, null_flags),
        f"{best_ot_name}_vs_baseline": mcnemar_exact(base_flags, ot_flags),
        f"{best_ot_name}_vs_random_null": mcnemar_exact(null_flags, ot_flags),
        f"{best_ot_name}_vs_static_pin": mcnemar_exact(stat_flags, ot_flags),
    }

    clear_control_brane(args.base_url, args.model)
    out_report = out_dir / "validation_report.json"
    out_report.write_text(json.dumps(report, indent=2))
    print("\n=== EXACT PAIRED MCNEMAR SIGNIFICANCE TESTS ===")
    for k, v in report["significance"].items():
        print(f"  {k:32s}: gained={v['gained']} lost={v['lost']} p={v['p_two_sided']}")
    print(f"\nSaved full validation report to {out_report}")


if __name__ == "__main__":
    main()
