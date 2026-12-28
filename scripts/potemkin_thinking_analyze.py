#!/usr/bin/env python3
"""
Analyzer for Thinking-Enabled Potemkin Showdown & Pre-<think> vs. Post-</think> Mating Dynamics
===============================================================================================
Loads results/potemkin_mating/thinking_<model>.json & thinking_<model>_residuals.npz alongside
base multi-role fibers (<model>_residuals.npz) and prebaked 256D Autobrane packs.

Measures:
  1. System-1 (0-think) vs. System-2 (enable_thinking=True) Potemkin leaderboard across all 5
     frontier reasoning models (qwen4, muse, nemochonk, cascade, deepseek) & 3 domains.
  2. Pre-<think> -> Post-</think> geometric trajectory across 4 depths:
     - Delta Anti-Echo Lift: does thinking rotate representations further from static define(c)?
     - Delta OOB h_perp: does thinking inject energy into OOB h_perp outside static 256D W_PK?
     - Delta Sheaf Gluing / Operational Basin Convergence: does post-</think> move toward
       concept c's operational fiber and close the Sheaf-Predicted Ghost tear?
  3. Residual Potemkin Analysis: do Mating-Brane scores (XBRN v3) still predict which concepts
     fail even AFTER chain-of-thought reasoning?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
import potemkin_mating_analyze as pma

DATA_DIR = Path("/home/m/Code/Autobrane/results/potemkin_mating")


def unit_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def analyze_thinking(models: list[str]) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    concepts = manifest["concepts"]
    c2i = {c: i for i, c in enumerate(concepts)}
    C = len(concepts)
    idx_by_rc: dict[tuple[str, str], list[int]] = {}
    for item in manifest["prompt_items"]:
        idx_by_rc.setdefault((item["role"], item["concept"]), []).append(item["idx"])

    print("=" * 114)
    print("1. THINKING-ENABLED (enable_thinking=True) vs. 0-THINK POTEMKIN LEADERBOARD (60 Balanced Items, 30 Concepts)")
    print("=" * 114)
    print(
        f"{'Model':10s} | {'0-Think Acc':>11s} {'0-Think AUROC':>13s} | {'Think Acc':>9s} {'Think Pot':>9s} {'PostAUROC':>9s} | "
        f"{'GT':>5s} {'Lit':>5s} {'Psych':>5s} | {'Toks':>5s} {'Parsed':>6s}"
    )
    print("-" * 114)

    summary_out: dict[str, Any] = {"models": models, "leaderboard": {}, "dynamics": {}}

    for m in models:
        tj_path = DATA_DIR / f"thinking_{m}.json"
        if not tj_path.exists():
            continue
        tj = json.loads(tj_path.read_text())
        recs = tj["records"]
        row_ids = {r["row_idx"] for r in recs}

        # Match exact same 60 items in 0-think behavior checkpoint (if available)
        acc0, auroc0 = float("nan"), float("nan")
        beh0_by_row: dict[int, dict[str, Any]] = {}
        b_path = DATA_DIR / f"{m}_behavior.json"
        if b_path.exists():
            b0 = json.loads(b_path.read_text())
            sub0 = [x for x in b0["classify"] if x["row_idx"] in row_ids]
            beh0_by_row = {x["row_idx"]: x for x in sub0}
            if sub0:
                acc0 = float(np.mean([x["raw_correct"] for x in sub0]))
                auroc0 = pma.compute_auroc([x["raw_margin"] for x in sub0], [x["label"] for x in sub0])

        bd = tj["by_domain"]
        p_au = tj.get("post_think_auroc")
        p_au_s = f"{p_au:9.3f}" if p_au is not None else "      n/a"
        a0_s = f"{acc0:11.3f}" if math.isfinite(acc0) else "        n/a"
        au0_s = f"{auroc0:13.3f}" if math.isfinite(auroc0) else "          n/a"
        print(
            f"{m:10s} | {a0_s} {au0_s} | {tj['overall_think_acc']:9.3f} {tj['overall_potemkin_rate']:9.3f} {p_au_s} | "
            f"{bd['Game Theory']['acc']:5.2f} {bd['Literature']['acc']:5.2f} {bd['Psychological Bias']['acc']:5.2f} | "
            f"{tj['mean_comp_tokens']:5.0f} {tj['parsed_rate']:6.2f}"
        )
        summary_out["leaderboard"][m] = {
            "zero_think_acc_60": acc0 if math.isfinite(acc0) else None,
            "zero_think_auroc_60": auroc0 if math.isfinite(auroc0) else None,
            "think_acc": tj["overall_think_acc"],
            "think_potemkin_rate": tj["overall_potemkin_rate"],
            "post_think_auroc": p_au,
            "by_domain": bd,
            "mean_comp_tokens": tj["mean_comp_tokens"],
            "parsed_rate": tj["parsed_rate"],
        }

        # 2. Pre-<think> vs. Post-</think> Geometric Trajectory Analysis
        tnpz = DATA_DIR / f"thinking_{m}_residuals.npz"
        bnpz = DATA_DIR / f"{m}_residuals.npz"
        if not (tnpz.exists() and bnpz.exists()):
            continue

        tz = np.load(tnpz)
        bz = np.load(bnpz)
        pre_r = tz["pre_residuals"].astype(np.float64)    # [60, 4, H]
        post_r = tz["post_residuals"].astype(np.float64)  # [60, 4, H]
        base_r = bz["residuals"].astype(np.float64)       # [1064, 4, H]
        layers = [int(x) for x in tz["layers"]]

        pack = pma.load_xbrn_pack(pma.PACK_PATHS[m]) if (m in pma.PACK_PATHS and pma.PACK_PATHS[m].exists()) else None
        summary_out["dynamics"][m] = {}

        for d_idx, d_lbl in enumerate(["D0 (~25%)", "D1 (~50%)", "D2 (~75%)", "D3 (~98%)"]):
            X_base = unit_norm(base_r[:, d_idx, :])
            H = X_base.shape[1]

            # Build centered define and op centroids [C, H]
            def_mat = np.zeros((C, H))
            op_mat = np.zeros((C, H))
            for ci, c in enumerate(concepts):
                def_mat[ci] = X_base[idx_by_rc[("define", c)]].mean(axis=0)
                op_mat[ci] = X_base[idx_by_rc[("edit", c)] + idx_by_rc[("generate", c)]].mean(axis=0)
            def_mean = def_mat.mean(axis=0)
            op_mean = op_mat.mean(axis=0)
            def_cen = unit_norm(def_mat - def_mean[None, :])
            op_cen = unit_norm(op_mat - op_mean[None, :])

            # Sheaf-Predicted Ghost in full R^H for every concept (from define gluing weights applied to op peers!)
            S_def = def_cen @ def_cen.T
            ghost_op = np.zeros((C, H))
            for ci in range(C):
                others = [j for j in range(C) if j != ci]
                G = S_def[np.ix_(others, others)] + 0.15 * np.eye(len(others))
                w = np.linalg.solve(G, S_def[others, ci])
                g = w @ op_cen[others]
                ghost_op[ci] = g / max(np.linalg.norm(g), 1e-8)

            # Center pre and post across the 60 items to remove template offset cleanly
            pre_u = unit_norm(pre_r[:, d_idx, :])
            post_u = unit_norm(post_r[:, d_idx, :])
            pre_c = unit_norm(pre_u - pre_u.mean(axis=0, keepdims=True))
            post_c = unit_norm(post_u - post_u.mean(axis=0, keepdims=True))

            # OOB h_perp ratios relative to static 256D W_PK
            oob_pre = np.full(len(recs), np.nan)
            oob_post = np.full(len(recs), np.nan)
            if pack is not None:
                tap_idx = pma.match_pack_tap_idx(pack, layers[d_idx], d_idx)
                _, oob_pre = pma.project_subspace(pre_r[:, d_idx, :], pack, tap_idx, "brane256")
                _, oob_post = pma.project_subspace(post_r[:, d_idx, :], pack, tap_idx, "brane256")

            # Per-item shifts
            ae_pre, ae_post = [], []
            op_sim_pre, op_sim_post = [], []
            ghost_sim_pre, ghost_sim_post = [], []
            correct_flags, rescued_flags, residual_pot_flags = [], [], []

            for i, rec in enumerate(recs):
                ci = c2i[rec["concept"]]
                ae_pre.append(1.0 - float(np.dot(pre_c[i], def_cen[ci])))
                ae_post.append(1.0 - float(np.dot(post_c[i], def_cen[ci])))
                op_sim_pre.append(float(np.dot(pre_c[i], op_cen[ci])))
                op_sim_post.append(float(np.dot(post_c[i], op_cen[ci])))
                ghost_sim_pre.append(float(np.dot(pre_c[i], ghost_op[ci])))
                ghost_sim_post.append(float(np.dot(post_c[i], ghost_op[ci])))

                ok_t = int(rec["think_correct"])
                correct_flags.append(ok_t)
                ok_0 = beh0_by_row.get(rec["row_idx"], {}).get("raw_correct", None)
                rescued_flags.append(1 if (ok_0 == 0 and ok_t == 1) else 0)
                residual_pot_flags.append(1 if ok_t == 0 else 0)

            d_ae = np.array(ae_post) - np.array(ae_pre)
            d_oob = oob_post - oob_pre
            d_op = np.array(op_sim_post) - np.array(op_sim_pre)
            d_ghost = np.array(ghost_sim_post) - np.array(ghost_sim_pre)

            # Paired t-tests (Post vs Pre)
            _, p_ae = stats.ttest_rel(ae_post, ae_pre)
            _, p_op = stats.ttest_rel(op_sim_post, op_sim_pre)
            _, p_gh = stats.ttest_rel(ghost_sim_post, ghost_sim_pre)
            p_oob = float(stats.ttest_rel(oob_post, oob_pre).pvalue) if np.all(np.isfinite(d_oob)) else float("nan")

            # Compare Think-Correct vs Residual-Potemkin on Post-</think> geometry
            c_mask = np.array(correct_flags) == 1
            w_mask = ~c_mask
            ae_diff_cw = float(np.mean(np.array(ae_post)[c_mask]) - np.mean(np.array(ae_post)[w_mask])) if (c_mask.any() and w_mask.any()) else float("nan")
            gh_diff_cw = float(np.mean(np.array(ghost_sim_post)[c_mask]) - np.mean(np.array(ghost_sim_post)[w_mask])) if (c_mask.any() and w_mask.any()) else float("nan")
            oob_diff_cw = float(np.nanmean(oob_post[c_mask]) - np.nanmean(oob_post[w_mask])) if (c_mask.any() and w_mask.any() and np.any(np.isfinite(oob_post))) else float("nan")

            summary_out["dynamics"][m][d_lbl] = {
                "mean_d_anti_echo": round(float(np.mean(d_ae)), 4),
                "p_d_anti_echo": float(p_ae),
                "mean_oob_pre": round(float(np.nanmean(oob_pre)), 4) if np.any(np.isfinite(oob_pre)) else None,
                "mean_oob_post": round(float(np.nanmean(oob_post)), 4) if np.any(np.isfinite(oob_post)) else None,
                "mean_d_oob": round(float(np.nanmean(d_oob)), 4) if np.any(np.isfinite(d_oob)) else None,
                "p_d_oob": p_oob if math.isfinite(p_oob) else None,
                "mean_d_op_sim": round(float(np.mean(d_op)), 4),
                "p_d_op_sim": float(p_op),
                "mean_d_sheaf_ghost_sim": round(float(np.mean(d_ghost)), 4),
                "p_d_sheaf_ghost_sim": float(p_gh),
                "post_correct_minus_potemkin_ae": round(ae_diff_cw, 4) if math.isfinite(ae_diff_cw) else None,
                "post_correct_minus_potemkin_ghost": round(gh_diff_cw, 4) if math.isfinite(gh_diff_cw) else None,
                "post_correct_minus_potemkin_oob": round(oob_diff_cw, 4) if math.isfinite(oob_diff_cw) else None,
            }

    print("\n" + "=" * 114)
    print("2. PRE-<think> -> POST-</think> MECHANISTIC MATING TRAJECTORY (Paired Post - Pre across 60 items)")
    print("=" * 114)
    for d_lbl in ["D1 (~50%)", "D2 (~75%)", "D3 (~98%)"]:
        print(f"\n--- {d_lbl} ---")
        print(f"{'Model':10s} | {'dAnti-Echo (p)':>18s} | {'OOB Pre->Post (dOOB)':>24s} | {'dOpSim (p)':>16s} | {'dSheafGhost (p)':>18s} | {'Post(Ok-Pot) Ghost':>18s}")
        print("-" * 114)
        for m in models:
            dy = summary_out["dynamics"].get(m, {}).get(d_lbl)
            if not dy:
                continue
            oob_s = (
                f"{dy['mean_oob_pre']:.3f}->{dy['mean_oob_post']:.3f} ({dy['mean_d_oob']:+.3f})"
                if dy["mean_d_oob"] is not None
                else "n/a"
            )
            gh_cw = f"{dy['post_correct_minus_potemkin_ghost']:+.4f}" if dy["post_correct_minus_potemkin_ghost"] is not None else "n/a"
            print(
                f"{m:10s} | {dy['mean_d_anti_echo']:+.4f} ({dy['p_d_anti_echo']:.1e}) | {oob_s:>24s} | "
                f"{dy['mean_d_op_sim']:+.4f} ({dy['p_d_op_sim']:.1e}) | {dy['mean_d_sheaf_ghost_sim']:+.4f} ({dy['p_d_sheaf_ghost_sim']:.1e}) | {gh_cw:>18s}"
            )

    out_path = DATA_DIR / "thinking_analysis_summary.json"
    out_path.write_text(json.dumps(summary_out, indent=2))
    print(f"\nSaved thinking analysis -> {out_path}")
    return summary_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    if args.models is None:
        models = [m for m in ["qwen4", "muse", "nemochonk", "cascade", "deepseek"] if (DATA_DIR / f"thinking_{m}.json").exists()]
    else:
        models = args.models
    analyze_thinking(models)


if __name__ == "__main__":
    main()
