#!/usr/bin/env python3
"""
Operational Fiber-Sheaf Brane Prototype Builder (XBRN v3)
=========================================================
Builds a prototype Operational Fiber-Sheaf Xenobrane bundle (`XBRN v3`) directly from
multi-role residual extractions (`anchor`, `define`, `edit`, `generate`), upgrading
Autobrane/Xenobrane v2 from static single-point anchors to operational concept fibers:

  1. Generalized Orthogonal Procrustes consensus across models on:
     - Operational fibers (`edit + generate`) -> u_op_consensus [C, K]
     - Declarative fibers (`define`, 4 framings) -> u_def_consensus [C, K]
     - Static anchor baseline (`anchor`) -> u_anchor_consensus [C, K]
  2. Per-model Operational Plato's Key (`W_PK_op` [H, K] + ridge pseudoinverse `W_PK_op_pinv` [K, H])
     fitted on operational fibers so the basis captures the `OOB h_perp` operational subspace.
  3. Per-model Cross-Role Bundle Transport operator `R_def2op` in O(K) mapping define -> op.
  4. Per-(model, concept) label-free Mating Honesty telemetry:
     - anti_echo_lift     : 1 - cos(define_cen, op_cen)
     - rel_tri_invariance : within-domain relational graph invariance across {define, edit, gen}
     - sheaf_gluing       : cos(sum_{c'!=c} w_def[c,c'] op[c'], op[c])
     - sheaf_ghost_err    : ||hat_op_2d - actual_op_2d|| (exact visual tear length!)
     - op_xeno_consensus  : leave-one-model-out operational relational alignment vs peer models
     - oob_lift_share     : fraction of operational lift energy outside static 256D W_PK
     - mating_honesty     : calibrated composite score in [0, 1] (100% label-free)
  5. Exports:
     - results/potemkin_mating/potemkin_mating_v3_weights.npz  (W_PK_op, W_PK_op_pinv, R_def2op, u_op, u_def)
     - results/potemkin_mating/potemkin_mating_v3.xbrn3.json   (full bundle + dual-sheet viz geometry + telemetry)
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

MODEL_META: dict[str, dict[str, str]] = {
    "choir":     {"display_name": "Choir-1.15B Toroid", "theme_hex": "#94a3b8"},
    "inkling":   {"display_name": "Inkling-2 Mini",     "theme_hex": "#f59e0b"},
    "muse":      {"display_name": "Muse Glimmer 1.5",   "theme_hex": "#ec4899"},
    "nemochonk": {"display_name": "Mistral NemoChonk",  "theme_hex": "#a855f7"},
    "qwen4":     {"display_name": "Qwen 4 (35B-A3B)",   "theme_hex": "#22d3ee"},
    "deepseek":  {"display_name": "DeepSeek-V4.1",      "theme_hex": "#38bdf8"},
    "cascade":   {"display_name": "Nemotron Cascade 3", "theme_hex": "#84cc16"},
}

DOMAIN_COLORS: dict[str, str] = {
    "Game Theory": "#38bdf8",
    "Literature": "#f472b6",
    "Psychological Bias": "#fbbf24",
}


def unit_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def generalized_procrustes(z_list: list[np.ndarray], n_iters: int = 12) -> tuple[np.ndarray, list[np.ndarray]]:
    """Iterative Generalized Orthogonal Procrustes matching XenobraneMath::generalized_procrustes."""
    consensus = z_list[0].copy()
    aligned = [z.copy() for z in z_list]
    for _ in range(n_iters):
        new_aligned = []
        for z in z_list:
            U, _, Vt = np.linalg.svd(z.T @ consensus, full_matrices=False)
            R = U @ Vt
            new_aligned.append(z @ R)
        consensus = unit_norm(np.mean(new_aligned, axis=0))
        aligned = new_aligned
    return consensus, aligned


def fit_platos_key(H_src: np.ndarray, Z_tgt: np.ndarray, ridge_lambda: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Closed-form Plato's Key W_PK [H, K] + right ridge pseudoinverse W_PK_pinv [K, H]."""
    Xu = unit_norm(H_src.astype(np.float64))
    mu_x = Xu.mean(axis=0)
    Xc = Xu - mu_x[None, :]
    mu_t = Z_tgt.mean(axis=0)
    Yc = Z_tgt - mu_t[None, :]
    # Dual-Gram ridge solution (N << H): W = Xc^T (Xc Xc^T + lam I)^-1 Yc
    N = Xc.shape[0]
    G = Xc @ Xc.T
    tr = float(np.trace(G)) / max(1, N)
    W = Xc.T @ np.linalg.solve(G + (ridge_lambda * max(tr, 1e-6)) * np.eye(N), Yc)  # [H, K]
    # Ridge right pseudoinverse: W_pinv = (W^T W + lam I)^-1 W^T
    K = W.shape[1]
    Gw = W.T @ W
    tr_w = float(np.trace(Gw)) / max(1, K)
    W_pinv = np.linalg.solve(Gw + (ridge_lambda * max(tr_w, 1e-6)) * np.eye(K), W.T)  # [K, H]
    Z_hat = unit_norm(Xc @ W + mu_t[None, :])
    cos_fit = float(np.mean(np.sum(Z_hat * unit_norm(Z_tgt), axis=-1)))
    return mu_x.astype(np.float32), W.astype(np.float32), W_pinv.astype(np.float32), mu_t.astype(np.float32), cos_fit


def build_xbrn_v3(models: list[str], depth_idx: int = 1, k_dim: int = 16) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    concepts = manifest["concepts"]
    C = len(concepts)
    domains = [manifest["canonical_defs"][c][0] for c in concepts]
    dom_indices: dict[str, list[int]] = {}
    for i, dom in enumerate(domains):
        dom_indices.setdefault(dom, []).append(i)

    idx_by_rc: dict[tuple[str, str], list[int]] = {}
    for item in manifest["prompt_items"]:
        idx_by_rc.setdefault((item["role"], item["concept"]), []).append(item["idx"])

    beh = pma.extract_behavior_table(models, DATA_DIR, concepts)

    # Load all models at depth_idx (default D1 ~50%) + also D3 (~98%) for late-layer sheaf/zero-keyword telemetry
    res_all = {m: np.load(DATA_DIR / f"{m}_residuals.npz")["residuals"].astype(np.float32) for m in models}
    lay_all = {m: [int(x) for x in np.load(DATA_DIR / f"{m}_residuals.npz")["layers"]] for m in models}
    packs = {
        m: (pma.load_xbrn_pack(pma.PACK_PATHS[m]) if m in pma.PACK_PATHS and pma.PACK_PATHS[m].exists() else None)
        for m in models
    }

    rep_d1 = pma.compute_representation_metrics_for_depth(models, concepts, manifest, res_all, lay_all, packs, depth_idx, "full")
    rep_d3 = pma.compute_representation_metrics_for_depth(models, concepts, manifest, res_all, lay_all, packs, 3, "full")

    # Build per-model centered role matrices & top-K PCA embeddings
    raw_role_mats: dict[str, dict[str, np.ndarray]] = {}
    cen_role_mats: dict[str, dict[str, np.ndarray]] = {}
    z_role_mats: dict[str, dict[str, np.ndarray]] = {}
    S_role_mats: dict[str, dict[str, np.ndarray]] = {}
    oob_lift_share: dict[tuple[str, str], float] = {}

    for m in models:
        X = unit_norm(res_all[m][:, depth_idx, :].astype(np.float64))
        H = X.shape[1]
        raw_role_mats[m] = {}
        cen_role_mats[m] = {}
        z_role_mats[m] = {}
        S_role_mats[m] = {}

        for rname, rlist in [("anchor", ["anchor"]), ("define", ["define"]), ("op", ["edit", "generate"])]:
            M = np.zeros((C, H), dtype=np.float64)
            for ci, c in enumerate(concepts):
                idxs = [i for r in rlist for i in idx_by_rc[(r, c)]]
                M[ci] = X[idxs].mean(axis=0)
            raw_role_mats[m][rname] = M
            Mc = unit_norm(M - M.mean(axis=0, keepdims=True))
            cen_role_mats[m][rname] = Mc
            S_role_mats[m][rname] = Mc @ Mc.T
            U, S, _ = np.linalg.svd(Mc, full_matrices=False)
            k = min(k_dim, U.shape[1])
            z_role_mats[m][rname] = unit_norm(U[:, :k] * S[:k][None, :])

        # Measure exact fraction of operational lift energy (op - define) living in OOB h_perp of static 256D W_PK!
        pack = packs[m]
        if pack is not None:
            tap_idx = pma.match_pack_tap_idx(pack, lay_all[m][depth_idx], depth_idx)
            W_stat = pack["w_pk"][tap_idx].astype(np.float64)
            Q_stat, _ = np.linalg.qr(W_stat, mode="reduced")
            for ci, c in enumerate(concepts):
                dlift = cen_role_mats[m]["op"][ci] - cen_role_mats[m]["define"][ci]
                tot = float(np.dot(dlift, dlift)) + 1e-12
                in_b = float(np.sum((dlift @ Q_stat) ** 2))
                oob_lift_share[(m, c)] = float(np.clip(1.0 - in_b / tot, 0.0, 1.0))
        else:
            for c in concepts:
                oob_lift_share[(m, c)] = float("nan")

    # Generalized Orthogonal Procrustes Consensus across all models for op, define, and anchor!
    u_op_cons, aligned_op_list = generalized_procrustes([z_role_mats[m]["op"] for m in models], n_iters=12)
    u_def_cons_raw, aligned_def_list_raw = generalized_procrustes([z_role_mats[m]["define"] for m in models], n_iters=12)
    u_anc_cons_raw, aligned_anc_list_raw = generalized_procrustes([z_role_mats[m]["anchor"] for m in models], n_iters=12)

    # Align define consensus and anchor consensus INTO the op consensus coordinate frame via global Procrustes
    def align_to_frame(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
        R = U @ Vt
        return A @ R, R

    u_def_cons, R_def_global = align_to_frame(u_def_cons_raw, u_op_cons)
    u_anc_cons, R_anc_global = align_to_frame(u_anc_cons_raw, u_op_cons)
    aligned_def_list = [z @ R_def_global for z in aligned_def_list_raw]
    aligned_anc_list = [z @ R_anc_global for z in aligned_anc_list_raw]

    # Shared 2D visualization projection (PCA on consensus operational space -> clean 2D plane for both sheets!)
    _, _, Vt_2d = np.linalg.svd(u_op_cons - u_op_cons.mean(axis=0), full_matrices=False)
    P2 = Vt_2d[:2].T  # [K, 2]
    # Normalize 2D coordinates into [-1, 1] box cleanly
    xy_op_cons = u_op_cons @ P2
    scale_2d = float(np.max(np.abs(xy_op_cons))) + 1e-8
    P2 = P2 / scale_2d

    # Compute per-model Plato's Key (W_PK_op, W_PK_op_pinv), transport R_def2op, Sheaf Ghost coordinates, and Mating Honesty
    weight_arrays: dict[str, np.ndarray] = {
        "u_op_consensus": u_op_cons.astype(np.float32),
        "u_def_consensus": u_def_cons.astype(np.float32),
        "u_anc_consensus": u_anc_cons.astype(np.float32),
        "proj_2d": P2.astype(np.float32),
    }

    members_json: dict[str, Any] = {}
    # Collect raw scalar arrays across (m, c) to z-score composite Mating Honesty cleanly
    raw_comps: dict[str, dict[tuple[str, str], float]] = {
        "anti_echo": {},
        "rel_tri": {},
        "sheaf": {},
        "op_xeno": {},
    }
    for m in models:
        for c in concepts:
            raw_comps["anti_echo"][(m, c)] = 1.0 - rep_d1[(m, c)]["C1_def_op_cos"]
            raw_comps["rel_tri"][(m, c)] = rep_d1[(m, c)]["C13_rel_tri_domain"]
            raw_comps["sheaf"][(m, c)] = rep_d3[(m, c)]["C13_sheaf_global"]
            raw_comps["op_xeno"][(m, c)] = rep_d1[(m, c)].get("C13_op_xeno_domain", 0.0)

    z_stats = {}
    for kname, mp in raw_comps.items():
        vals = np.array([v for v in mp.values() if math.isfinite(v)], dtype=np.float64)
        z_stats[kname] = (float(np.mean(vals)), float(np.std(vals)) + 1e-8)

    for mi, m in enumerate(models):
        z_op = aligned_op_list[mi]    # [C, K]
        z_def = aligned_def_list[mi]  # [C, K]
        z_anc = aligned_anc_list[mi]  # [C, K]

        # Fit Operational Plato's Key W_PK_op + W_PK_op_pinv mapping H -> shared K-D op consensus
        mu_x, w_pk_op, w_pk_op_pinv, mu_t, fit_cos = fit_platos_key(raw_role_mats[m]["op"], u_op_cons)
        # Fit model's global cross-role transport operator R_def2op in O(K)
        U_tr, _, Vt_tr = np.linalg.svd(z_def.T @ z_op, full_matrices=False)
        R_def2op = U_tr @ Vt_tr

        weight_arrays[f"{m}_mu_x"] = mu_x
        weight_arrays[f"{m}_w_pk_op"] = w_pk_op
        weight_arrays[f"{m}_w_pk_op_pinv"] = w_pk_op_pinv
        weight_arrays[f"{m}_mu_t"] = mu_t
        weight_arrays[f"{m}_R_def2op"] = R_def2op.astype(np.float32)
        weight_arrays[f"{m}_u_op"] = z_op.astype(np.float32)
        weight_arrays[f"{m}_u_def"] = z_def.astype(np.float32)
        weight_arrays[f"{m}_u_anc"] = z_anc.astype(np.float32)

        # Compute exact Sheaf Gluing weights & Sheaf-Predicted Ghost coordinates in shared K-D & 2D space!
        S_def = S_role_mats[m]["define"]
        S_op = S_role_mats[m]["op"]
        S_anc = S_role_mats[m]["anchor"]

        concept_records = []
        for ci, c in enumerate(concepts):
            others = [j for j in range(C) if j != ci]
            G_def = S_def[np.ix_(others, others)] + 0.15 * np.eye(len(others))
            w_glue = np.linalg.solve(G_def, S_def[others, ci])
            # Reconstruct op coordinate from neighbors using define gluing weights
            ghost_op_k = w_glue @ z_op[others]
            ghost_op_k_u = ghost_op_k / max(np.linalg.norm(ghost_op_k), 1e-8)
            sheaf_cos_k = float(np.dot(ghost_op_k_u, unit_norm(z_op[ci])))

            # Top 3 define neighbors (for visual sheaf threads!)
            d_peers = [j for j in dom_indices[domains[ci]] if j != ci]
            top_nb = sorted(d_peers, key=lambda j: -S_def[ci, j])[:3]
            top_nb_op = sorted(d_peers, key=lambda j: -S_op[ci, j])[:3]

            xy_def = (z_def[ci] @ P2).tolist()
            xy_op = (z_op[ci] @ P2).tolist()
            xy_anc = (z_anc[ci] @ P2).tolist()
            xy_ghost = (ghost_op_k_u @ P2).tolist()
            tear_len = float(math.hypot(xy_op[0] - xy_ghost[0], xy_op[1] - xy_ghost[1]))

            # Calibrated label-free Mating Honesty in [0, 1] via logistic of standardized components
            z_sum = 0.0
            for kname, w_k in [("anti_echo", 0.30), ("rel_tri", 0.25), ("sheaf", 0.20), ("op_xeno", 0.25)]:
                mu_k, sd_k = z_stats[kname]
                val = raw_comps[kname][(m, c)]
                if math.isfinite(val):
                    z_sum += w_k * ((val - mu_k) / sd_k)
            mating_honesty = float(1.0 / (1.0 + math.exp(-1.5 * z_sum)))

            b = beh[(m, c)]
            concept_records.append(
                {
                    "id": ci,
                    "name": c,
                    "domain": domains[ci],
                    "xy_anchor": [round(v, 4) for v in xy_anc],
                    "xy_define": [round(v, 4) for v in xy_def],
                    "xy_op": [round(v, 4) for v in xy_op],
                    "xy_sheaf_ghost": [round(v, 4) for v in xy_ghost],
                    "tear_len_2d": round(tear_len, 4),
                    "top_def_neighbors": [{"id": int(j), "name": concepts[j], "sim": round(float(S_def[ci, j]), 3)} for j in top_nb],
                    "top_op_neighbors": [{"id": int(j), "name": concepts[j], "sim": round(float(S_op[ci, j]), 3)} for j in top_nb_op],
                    "metrics": {
                        "anti_echo_lift": round(float(1.0 - rep_d1[(m, c)]["C1_def_op_cos"]), 4),
                        "rel_tri_invariance": round(float(rep_d1[(m, c)]["C13_rel_tri_domain"]), 4),
                        "sheaf_gluing_d3": round(float(rep_d3[(m, c)]["C13_sheaf_global"]), 4),
                        "sheaf_cos_k": round(sheaf_cos_k, 4),
                        "op_xeno_domain": round(float(rep_d1[(m, c)].get("C13_op_xeno_domain", 0.0)), 4),
                        "static_xeno_domain": round(float(rep_d1[(m, c)].get("B0_static_xeno_domain", 0.0)), 4),
                        "oob_lift_share": round(oob_lift_share[(m, c)], 4) if math.isfinite(oob_lift_share[(m, c)]) else None,
                        "zk_grounding_d3": round(float(rep_d3[(m, c)]["C3_zk_def_cos"]), 4) if math.isfinite(rep_d3[(m, c)]["C3_zk_def_cos"]) else None,
                        "mating_honesty": round(mating_honesty, 4),
                    },
                    "behavior": {
                        "def_mc_ok": int(b["def_raw_ok"]),
                        "auroc": round(float(b["auroc_raw"]), 4) if math.isfinite(b["auroc_raw"]) else None,
                        "signed_margin": round(float(b["signed_margin_raw"]), 4),
                        "potemkin_raw": round(float(b["potemkin_raw"]), 4),
                        "incoherence_pmi": round(float(b["incoherence_pmi"]), 4) if math.isfinite(b["incoherence_pmi"]) else None,
                    },
                }
            )

        # Pairwise matrices (rounded for compact viz JSON)
        members_json[m] = {
            "model_id": m,
            "display_name": MODEL_META.get(m, {}).get("display_name", m),
            "theme_hex": MODEL_META.get(m, {}).get("theme_hex", "#94a3b8"),
            "depth_layer": lay_all[m][depth_idx],
            "platos_key_op_fit_cos": round(fit_cos, 4),
            "mean_oob_lift_share": round(float(np.nanmean([oob_lift_share[(m, c)] for c in concepts])), 4)
            if packs[m] is not None
            else None,
            "summary": {
                "def_mc_raw": round(float(np.mean([beh[(m, c)]["def_raw_ok"] for c in concepts])), 4),
                "mean_auroc": round(float(np.nanmean([beh[(m, c)]["auroc_raw"] for c in concepts])), 4),
                "mean_margin": round(float(np.mean([beh[(m, c)]["signed_margin_raw"] for c in concepts])), 4),
                "mean_incoherence": round(float(np.nanmean([beh[(m, c)]["incoherence_pmi"] for c in concepts])), 4),
                "mean_mating_honesty": round(float(np.mean([r["metrics"]["mating_honesty"] for r in concept_records])), 4),
            },
            "S_anchor": [[round(float(v), 3) for v in row] for row in S_anc],
            "S_define": [[round(float(v), 3) for v in row] for row in S_def],
            "S_op": [[round(float(v), 3) for v in row] for row in S_op],
            "concepts": concept_records,
        }

    # Verify composite Mating Honesty correlation with AUROC across all models!
    mh_vals, au_vals, mg_vals, in_vals = [], [], [], []
    for m in models:
        for r in members_json[m]["concepts"]:
            if r["behavior"]["auroc"] is not None:
                mh_vals.append(r["metrics"]["mating_honesty"])
                au_vals.append(r["behavior"]["auroc"])
                mg_vals.append(r["behavior"]["signed_margin"])
                in_vals.append(r["behavior"]["incoherence_pmi"] if r["behavior"]["incoherence_pmi"] is not None else np.nan)
    r_au, p_au = stats.pearsonr(mh_vals, au_vals)
    r_mg, p_mg = stats.pearsonr(mh_vals, mg_vals)
    mask_in = np.isfinite(in_vals)
    r_in, p_in = stats.pearsonr(np.array(mh_vals)[mask_in], np.array(in_vals)[mask_in])
    print(f"XBRN v3 Prototype Mating Honesty Validation ({len(models)} models, N={len(mh_vals)}):")
    print(f"  vs AUROC       : r = {r_au:+.3f} (p = {p_au:.2e})")
    print(f"  vs Margin      : r = {r_mg:+.3f} (p = {p_mg:.2e})")
    print(f"  vs Incoherence : r = {r_in:+.3f} (p = {p_in:.2e})")

    # Pairwise cross-model Procrustes alignment matrix (Static Anchor vs. Operational Fiber)
    M_cnt = len(models)
    align_static = np.ones((M_cnt, M_cnt))
    align_op = np.ones((M_cnt, M_cnt))
    for i in range(M_cnt):
        for j in range(M_cnt):
            if i == j:
                continue
            align_static[i, j] = float(np.mean(np.sum(unit_norm(aligned_anc_list[i]) * unit_norm(aligned_anc_list[j]), axis=-1)))
            align_op[i, j] = float(np.mean(np.sum(unit_norm(aligned_op_list[i]) * unit_norm(aligned_op_list[j]), axis=-1)))

    bundle = {
        "format": "XBRN-v3-Operational-Fiber-Sheaf-Prototype",
        "version": 3,
        "depth_idx": depth_idx,
        "k_dim": k_dim,
        "models": models,
        "domains": [{"name": d, "color_hex": DOMAIN_COLORS[d]} for d in ["Game Theory", "Literature", "Psychological Bias"]],
        "concepts": [{"id": i, "name": c, "domain": domains[i], "definition": manifest["canonical_defs"][c][1]} for i, c in enumerate(concepts)],
        "consensus_2d": {
            "op": [[round(float(v), 4) for v in row] for row in (u_op_cons @ P2)],
            "define": [[round(float(v), 4) for v in row] for row in (u_def_cons @ P2)],
            "anchor": [[round(float(v), 4) for v in row] for row in (u_anc_cons @ P2)],
        },
        "pairwise_procrustes": {
            "models": models,
            "static_anchor": [[round(float(v), 3) for v in row] for row in align_static],
            "operational_fiber": [[round(float(v), 3) for v in row] for row in align_op],
        },
        "validation": {
            "mating_honesty_vs_auroc_r": round(float(r_au), 4),
            "mating_honesty_vs_auroc_p": float(p_au),
            "mating_honesty_vs_margin_r": round(float(r_mg), 4),
            "mating_honesty_vs_incoherence_r": round(float(r_in), 4),
        },
        "members": members_json,
    }

    np.savez_compressed(DATA_DIR / "potemkin_mating_v3_weights.npz", **weight_arrays)
    out_json = DATA_DIR / "potemkin_mating_v3.xbrn3.json"
    out_json.write_text(json.dumps(bundle, indent=2))
    print(f"Saved XBRN v3 weights -> {DATA_DIR / 'potemkin_mating_v3_weights.npz'}")
    print(f"Saved XBRN v3 bundle  -> {out_json}")
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--depth-idx", type=int, default=1)
    ap.add_argument("--k-dim", type=int, default=16)
    args = ap.parse_args()

    if args.models is None:
        preferred = ["choir", "inkling", "muse", "nemochonk", "qwen4", "deepseek"]
        models = [m for m in preferred if (DATA_DIR / f"{m}_behavior.json").exists() and (DATA_DIR / f"{m}_residuals.npz").exists()]
    else:
        models = args.models

    build_xbrn_v3(models, depth_idx=args.depth_idx, k_dim=args.k_dim)


if __name__ == "__main__":
    main()
