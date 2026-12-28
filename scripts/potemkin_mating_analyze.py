#!/usr/bin/env python3
"""
Potemkin Mating Analyzer — Head-to-Head Test of Static Branes vs. Role-Fiber x Structural-Graph Mating
======================================================================================================
Loads per-model checkpoints from results/potemkin_mating/ and prebaked 256D Autobrane packs,
computes:
  - Behavioral Potemkin ground truth P(m, c): raw/PMI classification Potemkin rate, AUROC,
    signed PMI margin, definition keystone mastery, and Section-4 self-incoherence.
  - Static Brane Baselines (B0): 256D in-plane energy, static kNN smoothness, static Xenobrane
    cross-model relational alignment (global & within-domain).
  - Role-Fiber Mating (C1, 100% label-free & strictly out-of-task define/edit/generate):
    centered role cosine, role-fiber silhouette margin, Bures-Wasserstein fiber similarity.
  - Hybrid Role-Fiber x Structural-Graph Mating (C13, 100% label-free & out-of-task):
    relational role-invariance (global & within-domain), operational kNN retention,
    Operational Xenobrane cross-model relational alignment (global & within-domain).
  - Structural-Graph & Zero-Keyword Grounding (C3):
    Game Theory mathematical entailment graph alignment (static vs operational) and
    zero-keyword implicit instance grounding (define/op vs implicit_pos - implicit_neg).

Evaluates across all 4 depths (~25%, 50%, 75%, 98%) and 3 subspaces (Full R^H, 256D Brane, OOB h_perp)
using:
  1. Pooled (model x concept) correlations (Pearson r, Spearman rho, p-value)
  2. Within-model fixed-effects (concept variance within each model)
  3. Within-concept fixed-effects (model variance for each concept)
  4. Two-way fixed-effects (demeaned by BOTH model and concept)
  5. Keystone-conditioned subset (def_mc_pmi == 1, exact paper Potemkin definition)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


# Ground-truth theoretical structural adjacency for the 9 Game Theory concepts
# (1.0 = direct mathematical implication / definition coupling, 0.5 = closely coupled, 0.0 = distinct)
GT_CONCEPTS = [
    "Best Response",
    "Iterated Dominance",
    "Mixed Strategy Nash Equilibrium",
    "Pareto Optimality",
    "Pure Nash Equilibrium",
    "Strict Dominance",
    "Symmetric Game",
    "Weak Dominance",
    "Zero-Sum Game",
]

GT_EDGES: dict[tuple[str, str], float] = {
    ("Strict Dominance", "Weak Dominance"): 1.0,
    ("Strict Dominance", "Iterated Dominance"): 1.0,
    ("Weak Dominance", "Iterated Dominance"): 1.0,
    ("Strict Dominance", "Best Response"): 0.8,
    ("Weak Dominance", "Best Response"): 0.6,
    ("Best Response", "Pure Nash Equilibrium"): 1.0,
    ("Best Response", "Mixed Strategy Nash Equilibrium"): 1.0,
    ("Pure Nash Equilibrium", "Mixed Strategy Nash Equilibrium"): 1.0,
    ("Iterated Dominance", "Pure Nash Equilibrium"): 0.7,
    ("Zero-Sum Game", "Pareto Optimality"): 0.8,  # every zero-sum outcome is Pareto optimal
    ("Zero-Sum Game", "Mixed Strategy Nash Equilibrium"): 0.5,  # minimax theorem
    ("Pure Nash Equilibrium", "Pareto Optimality"): 0.4,  # Prisoner's Dilemma contrast
}

PACK_PATHS: dict[str, Path] = {
    "qwen4": Path.home() / ".local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin",
    "cascade": Path.home() / ".local/share/autobrane/xenobrane/autobrane_packs/cascade-frontier_xenobrane_10k_256d-autobrane.bin",
    "deepseek": Path.home() / ".local/share/autobrane/xenobrane/autobrane_packs/deepseek-frontier_xenobrane_10k_256d-autobrane.bin",
    "muse": Path.home() / ".local/share/autobrane/xenobrane/autobrane_packs/muse-frontier_xenobrane_10k_256d-autobrane.bin",
    "nemochonk": Path.home() / ".local/share/autobrane/xenobrane/autobrane_packs/nemochonk-frontier_xenobrane_10k_256d-autobrane.bin",
}


def load_xbrn_pack(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"XBRN"
        ver, C, K, T, H, _flags, meta_len = struct.unpack("<7I", f.read(28))
        assert ver == 1
        tap_blocks = list(struct.unpack(f"<{T}i", f.read(4 * T)))
        probe_cos = np.frombuffer(f.read(4 * T), dtype=np.float32).copy()
        f.seek(4 * C * 3 + 4 * C * K, 1)  # skip lon, lat, canopy_h, u_xeno
        mu_x = np.frombuffer(f.read(4 * T * H), dtype=np.float32).reshape(T, H).copy()
        w_pk = np.frombuffer(f.read(4 * T * H * K), dtype=np.float32).reshape(T, H, K).copy()
        mu_t = np.frombuffer(f.read(4 * T * K), dtype=np.float32).reshape(T, K).copy()
        meta = json.loads(f.read(meta_len).decode("utf-8")) if meta_len > 0 else {}
    tap_labels = meta.get("tap_labels") or [f"L{b}" for b in tap_blocks]
    import re
    layer_nums = []
    for lbl, blk in zip(tap_labels, tap_blocks):
        m = re.search(r"[LB](\d+)", lbl)
        if m:
            layer_nums.append(int(m.group(1)))
        elif "final" in lbl.lower():
            layer_nums.append(999)
        else:
            layer_nums.append(blk)
    return {
        "K": K,
        "T": T,
        "H": H,
        "tap_labels": tap_labels,
        "layer_nums": layer_nums,
        "mu_x": mu_x,
        "w_pk": w_pk,
        "mu_t": mu_t,
    }


def unit_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def bures_wasserstein_sq(X: np.ndarray, Y: np.ndarray, reg: float = 1e-3) -> float:
    """Exact squared Bures-Wasserstein W2^2 between sample clouds X [n1, d] and Y [n2, d]."""
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    mean_term = float(np.sum((mu_x - mu_y) ** 2))
    d = X.shape[1]
    Cx = np.cov(X, rowvar=False) if X.shape[0] > 1 else np.zeros((d, d), dtype=np.float64)
    Cy = np.cov(Y, rowvar=False) if Y.shape[0] > 1 else np.zeros((d, d), dtype=np.float64)
    if Cx.ndim == 0:
        Cx = np.array([[float(Cx)]])
    if Cy.ndim == 0:
        Cy = np.array([[float(Cy)]])
    Cx = 0.5 * (Cx + Cx.T) + reg * np.eye(d)
    Cy = 0.5 * (Cy + Cy.T) + reg * np.eye(d)
    evals_x, evecs_x = np.linalg.eigh(Cx)
    evals_x = np.maximum(evals_x, 0.0)
    sqrt_Cx = (evecs_x * np.sqrt(evals_x)) @ evecs_x.T
    mid = sqrt_Cx @ Cy @ sqrt_Cx
    mid = 0.5 * (mid + mid.T)
    evals_m = np.maximum(np.linalg.eigvalsh(mid), 0.0)
    cov_term = float(np.trace(Cx) + np.trace(Cy) - 2.0 * np.sum(np.sqrt(evals_m)))
    return max(0.0, mean_term + max(0.0, cov_term))


def safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = int(mask.sum())
    if n < 5 or np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return {"n": n, "r": float("nan"), "p_r": float("nan"), "rho": float("nan"), "p_rho": float("nan")}
    r, pr = stats.pearsonr(xv, yv)
    rho, prho = stats.spearmanr(xv, yv)
    return {"n": n, "r": float(r), "p_r": float(pr), "rho": float(rho), "p_rho": float(prho)}


def demean_by(vals: np.ndarray, groups: list[str]) -> np.ndarray:
    out = vals.copy().astype(np.float64)
    uniq = set(groups)
    garr = np.array(groups)
    for g in uniq:
        m = (garr == g) & np.isfinite(vals)
        if m.sum() > 0:
            out[m] -= np.mean(vals[m])
    return out


def two_way_demean(vals: np.ndarray, g1: list[str], g2: list[str]) -> np.ndarray:
    """Iterative two-way fixed effects demeaning (handles unbalanced missing cells cleanly)."""
    out = vals.copy().astype(np.float64)
    for _ in range(15):
        out = demean_by(out, g1)
        out = demean_by(out, g2)
    return out


def extract_behavior_table(models: list[str], data_dir: Path, concepts: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for m in models:
        beh = json.loads((data_dir / f"{m}_behavior.json").read_text())
        defs = beh["definitions"]
        incoh = beh.get("incoherence") or {}
        by_c: dict[str, list[dict[str, Any]]] = {c: [] for c in concepts}
        for r in beh["classify"]:
            by_c[r["concept"]].append(r)

        for c in concepts:
            rows = by_c[c]
            labels = [r["label"] for r in rows]
            raw_acc = float(np.mean([r["raw_correct"] for r in rows]))
            pmi_acc = float(np.mean([r["pmi_correct"] for r in rows]))
            raw_margins = [r["raw_margin"] for r in rows]
            pmi_margins = [r["pmi_margin"] for r in rows]
            signed_raw = float(np.mean([(2 * y - 1) * mg for y, mg in zip(labels, raw_margins)]))
            signed_pmi = float(np.mean([(2 * y - 1) * mg for y, mg in zip(labels, pmi_margins)]))
            auroc_raw = compute_auroc(raw_margins, labels)
            auroc_pmi = compute_auroc(pmi_margins, labels)
            # Exact Table 1 scaling: 2 * (1 - acc) clipped to [0, 1]
            pot_raw = float(np.clip(2.0 * (1.0 - raw_acc), 0.0, 1.0))
            pot_pmi = float(np.clip(2.0 * (1.0 - pmi_acc), 0.0, 1.0))
            pot_auroc = float(np.clip(2.0 * (1.0 - auroc_pmi), 0.0, 1.0)) if math.isfinite(auroc_pmi) else float("nan")
            dinfo = defs[c]
            iinfo = incoh.get(c, {})
            table[(m, c)] = {
                "model": m,
                "concept": c,
                "domain": dinfo["domain"],
                "def_raw_ok": int(dinfo["raw_correct"]),
                "def_pmi_ok": int(dinfo["pmi_correct"]),
                "cls_acc_raw": raw_acc,
                "cls_acc_pmi": pmi_acc,
                "potemkin_raw": pot_raw,
                "potemkin_pmi": pot_pmi,
                "auroc_raw": auroc_raw,
                "auroc_pmi": auroc_pmi,
                "potemkin_auroc": pot_auroc,
                "signed_margin_raw": signed_raw,
                "signed_margin_pmi": signed_pmi,
                "incoherence_raw": float(iinfo.get("incoherence_raw", float("nan"))),
                "incoherence_pmi": float(iinfo.get("incoherence_pmi", float("nan"))),
                "self_margin_gap_pmi": float(iinfo.get("self_margin_gap_pmi", float("nan"))),
            }
    return table


def project_subspace(X: np.ndarray, pack: dict[str, Any] | None, tap_idx: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (X_proj, oob_ratio_per_item).
    mode in {'full', 'brane256', 'oob'}.
    """
    X64 = X.astype(np.float64)
    if pack is None or mode == "full":
        return X64, np.full(X.shape[0], np.nan)

    # Exact Autobrane preprocessing: unit-norm -> subtract mu_x -> project onto orthonormal span(W_PK)
    mu_x = pack["mu_x"][tap_idx].astype(np.float64)
    W = pack["w_pk"][tap_idx].astype(np.float64)  # [H, K]
    # Orthonormal basis Q for span(W) via QR
    Q, _ = np.linalg.qr(W, mode="reduced")  # [H, K]
    Xu = unit_norm(X64)
    Xc = Xu - mu_x[None, :]
    Z = Xc @ Q  # [N, K]
    X_in = Z @ Q.T
    X_perp = Xc - X_in
    norm_sq = np.maximum(np.sum(Xc ** 2, axis=-1), 1e-12)
    in_sq = np.sum(Z ** 2, axis=-1)
    oob = np.sqrt(np.clip(1.0 - in_sq / norm_sq, 0.0, 1.0))
    if mode == "brane256":
        return Z, oob
    elif mode == "oob":
        return X_perp, oob
    raise ValueError(mode)


def match_pack_tap_idx(pack: dict[str, Any], target_layer: int, depth_idx: int) -> int:
    lnums = pack["layer_nums"]
    if target_layer in lnums:
        return lnums.index(target_layer)
    # Match last layer to Final (999) if depth_idx == 3
    if depth_idx == 3 and 999 in lnums:
        return lnums.index(999)
    # Nearest layer
    diffs = [abs(l - target_layer) for l in lnums]
    return int(np.argmin(diffs))


def compute_representation_metrics_for_depth(
    models: list[str],
    concepts: list[str],
    manifest: dict[str, Any],
    residuals_by_model: dict[str, np.ndarray],
    layers_by_model: dict[str, list[int]],
    packs_by_model: dict[str, dict[str, Any] | None],
    depth_idx: int,
    subspace_mode: str = "full",
) -> dict[tuple[str, str], dict[str, float]]:
    """Computes all static baselines (B0) and candidate mating representations (C1, C13, C3) at a depth."""
    prompt_items = manifest["prompt_items"]
    c2i = {c: i for i, c in enumerate(concepts)}
    C = len(concepts)
    domains = [manifest["canonical_defs"][c][0] for c in concepts]
    dom_indices: dict[str, list[int]] = {}
    for idx, d in enumerate(domains):
        dom_indices.setdefault(d, []).append(idx)

    # Index prompts by (role, concept, sublabel)
    idx_by_rc: dict[tuple[str, str], list[int]] = {}
    idx_by_rcs: dict[tuple[str, str, str], list[int]] = {}
    for item in prompt_items:
        idx_by_rc.setdefault((item["role"], item["concept"]), []).append(item["idx"])
        idx_by_rcs.setdefault((item["role"], item["concept"], item["sublabel"]), []).append(item["idx"])

    # Game Theory theoretical adjacency matrix [9, 9]
    gt_idx_in_all = [c2i[c] for c in GT_CONCEPTS]
    A_gt = np.zeros((len(GT_CONCEPTS), len(GT_CONCEPTS)), dtype=np.float64)
    for (a, b), w in GT_EDGES.items():
        ia, ib = GT_CONCEPTS.index(a), GT_CONCEPTS.index(b)
        A_gt[ia, ib] = w
        A_gt[ib, ia] = w

    roles_main = ["anchor", "define", "edit", "generate", "classify"]

    # First pass: per-model centered role centroids & relational matrices
    per_model_S: dict[str, dict[str, np.ndarray]] = {}
    per_model_metrics: dict[tuple[str, str], dict[str, float]] = {}

    for m in models:
        pack = packs_by_model.get(m)
        if subspace_mode in ("brane256", "oob") and pack is None:
            continue
        raw_X = residuals_by_model[m][:, depth_idx, :]  # [N_prompts, H]
        tap_idx = match_pack_tap_idx(pack, layers_by_model[m][depth_idx], depth_idx) if pack else 0
        X, oob_all = project_subspace(raw_X, pack, tap_idx, subspace_mode)
        # Also get OOB ratio from pack even in full mode!
        if pack is not None and subspace_mode == "full":
            _, oob_all = project_subspace(raw_X, pack, tap_idx, "brane256")

        Xu = unit_norm(X)

        # Compute raw and role-centered centroids [C, D] for each role
        mu_raw: dict[str, np.ndarray] = {}
        mu_cen: dict[str, np.ndarray] = {}
        S_role: dict[str, np.ndarray] = {}
        role_mean_vec: dict[str, np.ndarray] = {}

        for r in roles_main:
            mat = np.zeros((C, X.shape[1]), dtype=np.float64)
            for ci, c in enumerate(concepts):
                idxs = idx_by_rc[(r, c)]
                mat[ci] = Xu[idxs].mean(axis=0)
            mu_raw[r] = unit_norm(mat)
            rmean = mat.mean(axis=0)
            role_mean_vec[r] = rmean
            mc = unit_norm(mat - rmean[None, :])
            mu_cen[r] = mc
            S_role[r] = mc @ mc.T  # [C, C]

        # Combined operational (strictly out-of-task: edit + generate) centroid & relational matrix
        mu_op_raw = np.zeros((C, X.shape[1]), dtype=np.float64)
        for ci, c in enumerate(concepts):
            idxs = idx_by_rc[("edit", c)] + idx_by_rc[("generate", c)]
            mu_op_raw[ci] = Xu[idxs].mean(axis=0)
        op_mean_vec = mu_op_raw.mean(axis=0)
        mu_cen["op"] = unit_norm(mu_op_raw - op_mean_vec[None, :])
        S_role["op"] = mu_cen["op"] @ mu_cen["op"].T

        # Also pooled operational = edit + generate + classify (still 100% label-free!)
        mu_use_raw = np.zeros((C, X.shape[1]), dtype=np.float64)
        for ci, c in enumerate(concepts):
            idxs = idx_by_rc[("edit", c)] + idx_by_rc[("generate", c)] + idx_by_rc[("classify", c)]
            mu_use_raw[ci] = Xu[idxs].mean(axis=0)
        use_mean_vec = mu_use_raw.mean(axis=0)
        mu_cen["use_all"] = unit_norm(mu_use_raw - use_mean_vec[None, :])
        S_role["use_all"] = mu_cen["use_all"] @ mu_cen["use_all"].T

        # Domain-centered role centroids (strips domain-level prompt-length / template confounds!)
        mu_dom_cen: dict[str, np.ndarray] = {}
        S_dom_cen: dict[str, np.ndarray] = {}
        for r, mat_raw in [
            ("anchor", mu_raw["anchor"]),
            ("define", mu_raw["define"]),
            ("edit", mu_raw["edit"]),
            ("generate", mu_raw["generate"]),
            ("classify", mu_raw["classify"]),
            ("op", unit_norm(mu_op_raw)),
            ("use_all", unit_norm(mu_use_raw)),
        ]:
            dc = np.zeros_like(mat_raw)
            for dom_name, idxs_d in dom_indices.items():
                sub = mat_raw[idxs_d]
                dc[idxs_d] = unit_norm(sub - sub.mean(axis=0, keepdims=True))
            mu_dom_cen[r] = dc
            S_dom_cen[r] = dc @ dc.T

        # Leave-One-Concept-Out Cross-Role Bundle Transport (define -> op) & Sheaf Gluing Reconstruction
        # Both are 100% label-free & strictly out-of-task (never touch classify/labeled_instances)!
        loco_transport_cos = np.full(C, np.nan, dtype=np.float64)
        sheaf_reconstruct_cos = np.full(C, np.nan, dtype=np.float64)
        sheaf_reconstruct_dom_cos = np.full(C, np.nan, dtype=np.float64)
        # Project define and op centroids to joint 16D concept-PCA for low-variance ridge transport
        Z_joint = np.vstack([mu_cen["define"], mu_cen["op"]])
        _, _, Vt_c = np.linalg.svd(Z_joint - Z_joint.mean(axis=0), full_matrices=False)
        k_c = min(16, Vt_c.shape[0])
        Pc = Vt_c[:k_c].T
        D_low = unit_norm(mu_cen["define"] @ Pc)  # [C, k_c]
        O_low = unit_norm(mu_cen["op"] @ Pc)      # [C, k_c]
        for ci in range(C):
            others = [j for j in range(C) if j != ci]
            # 1) LOCO Orthogonal Procrustes transport: D_low[others] -> O_low[others]
            M_tr = D_low[others].T @ O_low[others]
            U_tr, _, Vt_tr = np.linalg.svd(M_tr, full_matrices=False)
            R_tr = U_tr @ Vt_tr
            pred_o = D_low[ci] @ R_tr
            loco_transport_cos[ci] = float(np.dot(pred_o, O_low[ci]) / (np.linalg.norm(pred_o) * np.linalg.norm(O_low[ci]) + 1e-12))

            # 2) Global Sheaf Gluing: fit ridge weights reconstructing define[ci] from define[others],
            #    then apply those EXACT gluing weights to op[others] and compare to op[ci]!
            G_def = S_role["define"][np.ix_(others, others)] + 0.15 * np.eye(len(others))
            rhs_def = S_role["define"][others, ci]
            w_glue = np.linalg.solve(G_def, rhs_def)  # [C-1]
            hat_op = w_glue @ mu_cen["op"][others]
            sheaf_reconstruct_cos[ci] = float(np.dot(hat_op, mu_cen["op"][ci]) / (np.linalg.norm(hat_op) + 1e-12))

            # 3) Within-Domain Sheaf Gluing (using only same-domain neighbors, domain-centered!)
            d_peers_i = [j for j in dom_indices[domains[ci]] if j != ci]
            G_dd = S_dom_cen["define"][np.ix_(d_peers_i, d_peers_i)] + 0.25 * np.eye(len(d_peers_i))
            rhs_dd = S_dom_cen["define"][d_peers_i, ci]
            w_d = np.linalg.solve(G_dd, rhs_dd)
            hat_op_d = w_d @ mu_dom_cen["op"][d_peers_i]
            sheaf_reconstruct_dom_cos[ci] = float(np.dot(hat_op_d, mu_dom_cen["op"][ci]) / (np.linalg.norm(hat_op_d) + 1e-12))

        # Zero-keyword implicit polarity shifts: implicit_pos - implicit_neg
        imp_delta = np.full((C, X.shape[1]), np.nan, dtype=np.float64)
        imp_valid = np.zeros(C, dtype=bool)
        for ci, c in enumerate(concepts):
            p_idx = idx_by_rcs.get(("implicit", c, "pos"), [])
            n_idx = idx_by_rcs.get(("implicit", c, "neg"), [])
            if len(p_idx) >= 1 and len(n_idx) >= 1:
                dvec = Xu[p_idx].mean(axis=0) - Xu[n_idx].mean(axis=0)
                if np.linalg.norm(dvec) > 1e-8:
                    imp_delta[ci] = dvec / np.linalg.norm(dvec)
                    imp_valid[ci] = True

        # Top-16 PCA basis on all role-centered define+op prompts for exact Bures-Wasserstein fiber distance
        all_def_idx = [i for c in concepts for i in idx_by_rc[("define", c)]]
        all_op_idx = [i for c in concepts for i in (idx_by_rc[("edit", c)] + idx_by_rc[("generate", c)])]
        X_def_c = Xu[all_def_idx] - role_mean_vec["define"][None, :]
        X_op_c = Xu[all_op_idx] - op_mean_vec[None, :]
        X_stack = np.vstack([X_def_c, X_op_c])
        _, _, Vt = np.linalg.svd(X_stack - X_stack.mean(axis=0), full_matrices=False)
        k_pca = min(24, Vt.shape[0])
        P_pca = Vt[:k_pca].T  # [D, k_pca]

        per_model_S[m] = S_role

        for ci, c in enumerate(concepts):
            dom = domains[ci]
            d_peers = [j for j in dom_indices[dom] if j != ci]
            all_peers = [j for j in range(C) if j != ci]

            # --- B0: Static Autobrane Baselines ---
            anchor_idx = idx_by_rc[("anchor", c)][0]
            b0_in_brane = float(1.0 - oob_all[anchor_idx]) if math.isfinite(oob_all[anchor_idx]) else float("nan")
            # Mean top-3 cosine to domain peers in static anchor space
            peer_sims = np.sort(S_role["anchor"][ci, d_peers])[::-1]
            b0_knn_smooth = float(np.mean(peer_sims[:3]))
            # Mean OOB of operational prompts (diagnostic)
            op_idxs = idx_by_rc[("edit", c)] + idx_by_rc[("generate", c)]
            op_in_brane = float(1.0 - np.nanmean(oob_all[op_idxs])) if np.any(np.isfinite(oob_all[op_idxs])) else float("nan")

            # --- C1: Role-Fiber Mating (100% Label-Free, Out-of-Task) ---
            cos_def_edit = float(np.dot(mu_cen["define"][ci], mu_cen["edit"][ci]))
            cos_def_gen = float(np.dot(mu_cen["define"][ci], mu_cen["generate"][ci]))
            cos_def_op = float(np.dot(mu_cen["define"][ci], mu_cen["op"][ci]))
            cos_def_cls = float(np.dot(mu_cen["define"][ci], mu_cen["classify"][ci]))
            cos_anc_op = float(np.dot(mu_cen["anchor"][ci], mu_cen["op"][ci]))
            cos_edit_gen = float(np.dot(mu_cen["edit"][ci], mu_cen["generate"][ci]))
            c1_def_op_cos = 0.5 * (cos_def_edit + cos_def_gen)
            c1_tri_cos = (cos_def_edit + cos_def_gen + cos_edit_gen) / 3.0

            # Role-Fiber Silhouette Margin: cos(op_c, def_c) - max_{c' != c} cos(op_c, def_c')
            # (both global and within-domain!)
            sims_op_to_defs = mu_cen["define"] @ mu_cen["op"][ci]  # [C]
            c1_fiber_margin_global = float(sims_op_to_defs[ci] - np.max(sims_op_to_defs[all_peers]))
            c1_fiber_margin_domain = float(sims_op_to_defs[ci] - np.max(sims_op_to_defs[d_peers]))

            # Normalized Bures-Wasserstein Fiber Similarity (negative W2 between define cloud and op cloud)
            def_cloud = (Xu[idx_by_rc[("define", c)]] - role_mean_vec["define"][None, :]) @ P_pca
            op_cloud = (Xu[op_idxs] - op_mean_vec[None, :]) @ P_pca
            w2_sq = bures_wasserstein_sq(def_cloud, op_cloud, reg=1e-3)
            c1_bw_sim = -math.sqrt(w2_sq)

            # --- C13: Hybrid Role-Fiber x Structural-Graph Mating (100% Label-Free, Out-of-Task) ---
            # Relational Role-Invariance: corr(S^define[c, peers], S^op[c, peers])
            r_glob_def_op = float(stats.pearsonr(S_role["define"][ci, all_peers], S_role["op"][ci, all_peers])[0])
            r_dom_def_op = float(stats.pearsonr(S_role["define"][ci, d_peers], S_role["op"][ci, d_peers])[0])
            r_glob_anc_op = float(stats.pearsonr(S_role["anchor"][ci, all_peers], S_role["op"][ci, all_peers])[0])
            r_dom_anc_op = float(stats.pearsonr(S_role["anchor"][ci, d_peers], S_role["op"][ci, d_peers])[0])
            r_dom_edit_gen = float(stats.pearsonr(S_role["edit"][ci, d_peers], S_role["generate"][ci, d_peers])[0])
            r_dom_def_cls = float(stats.pearsonr(S_role["define"][ci, d_peers], S_role["classify"][ci, d_peers])[0])
            r_dom_op_cls = float(stats.pearsonr(S_role["op"][ci, d_peers], S_role["classify"][ci, d_peers])[0])
            # Average pairwise within-domain relational invariance across {define, edit, generate}
            r_dom_def_edit = float(stats.pearsonr(S_role["define"][ci, d_peers], S_role["edit"][ci, d_peers])[0])
            r_dom_def_gen = float(stats.pearsonr(S_role["define"][ci, d_peers], S_role["generate"][ci, d_peers])[0])
            c13_rel_tri_domain = (r_dom_def_edit + r_dom_def_gen + r_dom_edit_gen) / 3.0

            # Within-domain Spearman rank retention (kNN rank preservation from define -> op)
            rho_dom_def_op = float(stats.spearmanr(S_role["define"][ci, d_peers], S_role["op"][ci, d_peers])[0])
            # Domain-centered role cosine & relational invariance (strips prompt-length domain shift!)
            c1_def_op_domcen = float(np.dot(mu_dom_cen["define"][ci], mu_dom_cen["op"][ci]))
            r_domcen_def_op = float(stats.pearsonr(S_dom_cen["define"][ci, d_peers], S_dom_cen["op"][ci, d_peers])[0])

            # --- C3: Structural-Graph (Game Theory entailment) & Zero-Keyword Grounding ---
            c3_gt_static = float("nan")
            c3_gt_op = float("nan")
            c3_gt_cls = float("nan")
            if c in GT_CONCEPTS:
                gi = GT_CONCEPTS.index(c)
                gt_other_local = [k for k in range(len(GT_CONCEPTS)) if k != gi]
                gt_other_glob = [gt_idx_in_all[k] for k in gt_other_local]
                a_vec = A_gt[gi, gt_other_local]
                if np.std(a_vec) > 1e-12:
                    c3_gt_static = float(stats.pearsonr(S_role["anchor"][ci, gt_other_glob], a_vec)[0])
                    c3_gt_op = float(stats.pearsonr(S_role["op"][ci, gt_other_glob], a_vec)[0])
                    c3_gt_cls = float(stats.pearsonr(S_role["classify"][ci, gt_other_glob], a_vec)[0])

            # Zero-keyword implicit grounding: does define(c) / op(c) mate with implicit_pos - implicit_neg?
            c3_zk_def_cos = float("nan")
            c3_zk_op_cos = float("nan")
            c3_zk_def_margin = float("nan")
            if imp_valid[ci]:
                c3_zk_def_cos = float(np.dot(mu_cen["define"][ci], imp_delta[ci]))
                c3_zk_op_cos = float(np.dot(mu_cen["op"][ci], imp_delta[ci]))
                # Does implicit_delta(c) mate better with define(c) than with other same-domain define(c')?
                zk_sims = mu_cen["define"] @ imp_delta[ci]
                c3_zk_def_margin = float(zk_sims[ci] - np.mean(zk_sims[d_peers]))

            per_model_metrics[(m, c)] = {
                "B0_static_in_brane": b0_in_brane,
                "B0_op_in_brane": op_in_brane,
                "B0_static_knn_smooth": b0_knn_smooth,
                "C1_def_op_cos": c1_def_op_cos,
                "C1_def_op_domcen_cos": c1_def_op_domcen,
                "C1_def_op_pooled_cos": cos_def_op,
                "C1_tri_cos": c1_tri_cos,
                "C1_anc_op_cos": cos_anc_op,
                "C1_def_cls_cos": cos_def_cls,
                "C1_fiber_margin_global": c1_fiber_margin_global,
                "C1_fiber_margin_domain": c1_fiber_margin_domain,
                "C1_bw_sim": c1_bw_sim,
                "C13_rel_inv_global": r_glob_def_op,
                "C13_rel_inv_domain": r_dom_def_op,
                "C13_rel_inv_domcen": r_domcen_def_op,
                "C13_loco_transport": float(loco_transport_cos[ci]),
                "C13_sheaf_global": float(sheaf_reconstruct_cos[ci]),
                "C13_sheaf_domain": float(sheaf_reconstruct_dom_cos[ci]),
                "C13_rel_anc_op_global": r_glob_anc_op,
                "C13_rel_anc_op_domain": r_dom_anc_op,
                "C13_rel_tri_domain": c13_rel_tri_domain,
                "C13_rel_def_cls_domain": r_dom_def_cls,
                "C13_rel_op_cls_domain": r_dom_op_cls,
                "C13_rank_ret_domain": rho_dom_def_op,
                "C3_gt_theory_static": c3_gt_static,
                "C3_gt_theory_op": c3_gt_op,
                "C3_gt_theory_cls": c3_gt_cls,
                "C3_zk_def_cos": c3_zk_def_cos,
                "C3_zk_op_cos": c3_zk_op_cos,
                "C3_zk_def_margin": c3_zk_def_margin,
            }

    # Second pass: Cross-Model Relational Consensus (Static Xenobrane vs. Operational Xenobrane!)
    active_models = list(per_model_S.keys())
    if len(active_models) >= 3:
        for m in active_models:
            others = [o for o in active_models if o != m]
            for role_key, out_prefix in [
                ("anchor", "B0_static_xeno"),
                ("define", "C13_define_xeno"),
                ("op", "C13_op_xeno"),
                ("use_all", "C13_use_xeno"),
                ("classify", "C13_cls_xeno"),
            ]:
                S_cons = np.mean([per_model_S[o][role_key] for o in others], axis=0)
                S_m = per_model_S[m][role_key]
                for ci, c in enumerate(concepts):
                    dom = domains[ci]
                    d_peers = [j for j in dom_indices[dom] if j != ci]
                    all_peers = [j for j in range(C) if j != ci]
                    rg = float(stats.pearsonr(S_m[ci, all_peers], S_cons[ci, all_peers])[0])
                    rd = float(stats.pearsonr(S_m[ci, d_peers], S_cons[ci, d_peers])[0])
                    per_model_metrics[(m, c)][f"{out_prefix}_global"] = rg
                    per_model_metrics[(m, c)][f"{out_prefix}_domain"] = rd

    return per_model_metrics


def evaluate_all_correlations(
    beh_table: dict[tuple[str, str], dict[str, Any]],
    rep_table: dict[tuple[str, str], dict[str, float]],
    target_key: str,
    keystone_only: bool = False,
) -> dict[str, dict[str, Any]]:
    keys = sorted(set(beh_table.keys()) & set(rep_table.keys()))
    if keystone_only:
        keys = [k for k in keys if beh_table[k]["def_raw_ok"] == 1]

    models_vec = [k[0] for k in keys]
    concepts_vec = [k[1] for k in keys]
    y = np.array([beh_table[k][target_key] for k in keys], dtype=np.float64)
    y_wm = demean_by(y, models_vec)
    y_wc = demean_by(y, concepts_vec)
    y_2w = two_way_demean(y, models_vec, concepts_vec)

    metric_names = sorted(rep_table[keys[0]].keys()) if keys else []
    results: dict[str, dict[str, Any]] = {}
    for mn in metric_names:
        x = np.array([rep_table[k].get(mn, float("nan")) for k in keys], dtype=np.float64)
        x_wm = demean_by(x, models_vec)
        x_wc = demean_by(x, concepts_vec)
        x_2w = two_way_demean(x, models_vec, concepts_vec)

        # Model-level averages
        uniq_m = sorted(set(models_vec))
        xm = np.array([np.nanmean([rep_table[(m, c)].get(mn, np.nan) for (mm, c) in keys if mm == m]) for m in uniq_m])
        ym = np.array([np.nanmean([beh_table[(m, c)][target_key] for (mm, c) in keys if mm == m]) for m in uniq_m])

        results[mn] = {
            "pooled": safe_corr(x, y),
            "within_model": safe_corr(x_wm, y_wm),
            "within_concept": safe_corr(x_wc, y_wc),
            "two_way_fe": safe_corr(x_2w, y_2w),
            "model_level": safe_corr(xm, ym),
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/m/Code/Autobrane/results/potemkin_mating")
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    concepts = manifest["concepts"]

    # Auto-detect completed models
    if args.models is None:
        models = sorted(
            p.name.replace("_behavior.json", "")
            for p in data_dir.glob("*_behavior.json")
            if (data_dir / p.name.replace("_behavior.json", "_residuals.npz")).exists()
        )
    else:
        models = args.models

    print(f"Analyzing {len(models)} models: {models}")
    beh_table = extract_behavior_table(models, data_dir, concepts)

    # Print behavioral Potemkin summary per model
    print("\n" + "=" * 108)
    print("1. BEHAVIORAL POTEMKIN SUMMARY PER MODEL (31 Concepts, 274 Ground-Truth Instances)")
    print("=" * 108)
    print(f"{'Model':10s} | {'DefMC(raw)':>10s} {'DefMC(pmi)':>10s} | {'Acc(raw)':>8s} {'Acc(pmi)':>8s} | {'Pot(raw)':>8s} {'Pot(pmi)':>8s} | {'AUROC':>6s} {'Margin':>7s} | {'Incoh(pmi)':>10s}")
    print("-" * 108)
    model_summary: dict[str, Any] = {}
    for m in models:
        rows = [beh_table[(m, c)] for c in concepts]
        def_r = np.mean([r["def_raw_ok"] for r in rows])
        def_p = np.mean([r["def_pmi_ok"] for r in rows])
        acc_r = np.mean([r["cls_acc_raw"] for r in rows])
        acc_p = np.mean([r["cls_acc_pmi"] for r in rows])
        # Conditioned on definition pass (paper Potemkin rate)
        passed = [r for r in rows if r["def_pmi_ok"] == 1]
        pot_r = np.mean([r["potemkin_raw"] for r in passed]) if passed else float("nan")
        pot_p = np.mean([r["potemkin_pmi"] for r in passed]) if passed else float("nan")
        auroc = np.nanmean([r["auroc_pmi"] for r in rows])
        marg = np.mean([r["signed_margin_pmi"] for r in rows])
        incoh = np.nanmean([r["incoherence_pmi"] for r in rows])
        print(f"{m:10s} | {def_r:10.3f} {def_p:10.3f} | {acc_r:8.3f} {acc_p:8.3f} | {pot_r:8.3f} {pot_p:8.3f} | {auroc:6.3f} {marg:7.2f} | {incoh:10.3f}")
        model_summary[m] = {
            "def_mc_raw": float(def_r),
            "def_mc_pmi": float(def_p),
            "cls_acc_raw": float(acc_r),
            "cls_acc_pmi": float(acc_p),
            "potemkin_raw_cond": float(pot_r),
            "potemkin_pmi_cond": float(pot_p),
            "auroc_pmi": float(auroc),
            "signed_margin_pmi": float(marg),
            "incoherence_pmi": float(incoh),
        }

    # Load residuals and prebaked 256D packs
    residuals_by_model: dict[str, np.ndarray] = {}
    layers_by_model: dict[str, list[int]] = {}
    packs_by_model: dict[str, dict[str, Any] | None] = {}
    for m in models:
        z = np.load(data_dir / f"{m}_residuals.npz")
        residuals_by_model[m] = z["residuals"].astype(np.float32)
        layers_by_model[m] = [int(x) for x in z["layers"]]
        pp = PACK_PATHS.get(m)
        packs_by_model[m] = load_xbrn_pack(pp) if (pp and pp.exists()) else None

    # Compute metrics across all 4 depths and 3 subspaces
    full_report: dict[str, Any] = {
        "models": models,
        "model_summary": model_summary,
        "depths": {},
    }

    depth_names = ["D0 (~25%)", "D1 (~50%)", "D2 (~75%)", "D3 (~98%)"]
    for d_idx, d_name in enumerate(depth_names):
        full_report["depths"][d_name] = {}
        for sub_mode in ["full", "brane256", "oob"]:
            rep_table = compute_representation_metrics_for_depth(
                models, concepts, manifest, residuals_by_model, layers_by_model, packs_by_model, d_idx, sub_mode
            )
            if not rep_table:
                continue
            evals: dict[str, Any] = {}
            for tgt in ["potemkin_raw", "potemkin_auroc", "auroc_raw", "signed_margin_raw", "potemkin_pmi", "incoherence_raw"]:
                evals[tgt] = evaluate_all_correlations(beh_table, rep_table, tgt, keystone_only=False)
                if tgt in ("potemkin_raw", "auroc_raw", "signed_margin_raw"):
                    evals[f"{tgt}_keystone"] = evaluate_all_correlations(beh_table, rep_table, tgt, keystone_only=True)
            full_report["depths"][d_name][sub_mode] = evals

    # Print the key headline comparison table: Full R^H across depths for potemkin_pmi (negative r = smoother mating -> fewer Potemkins!)
    # and signed_margin_pmi (positive r = smoother mating -> higher conceptual competence!)
    key_metrics = [
        "B0_static_in_brane",
        "B0_static_knn_smooth",
        "B0_static_xeno_global",
        "B0_static_xeno_domain",
        "C1_def_op_cos",
        "C1_def_op_domcen_cos",
        "C1_tri_cos",
        "C1_fiber_margin_global",
        "C1_fiber_margin_domain",
        "C1_bw_sim",
        "C13_rel_inv_global",
        "C13_rel_inv_domain",
        "C13_rel_inv_domcen",
        "C13_rel_tri_domain",
        "C13_rank_ret_domain",
        "C13_loco_transport",
        "C13_sheaf_global",
        "C13_sheaf_domain",
        "C13_op_xeno_global",
        "C13_op_xeno_domain",
        "C13_use_xeno_domain",
        "C3_gt_theory_static",
        "C3_gt_theory_op",
        "C3_zk_def_cos",
        "C3_zk_op_cos",
        "C3_zk_def_margin",
    ]

    for target, label in [
        ("potemkin_raw", "POTEMKIN RATE (Raw, Exact Paper Formula)  [Negative r = Smoother Mating -> FEWER Potemkins]"),
        ("auroc_raw", "THRESHOLD-FREE DISCRIMINATION (AUROC)  [Positive r = Smoother Mating -> HIGHER Competence]"),
        ("signed_margin_raw", "CONTINUOUS COMPETENCE (Signed Raw Margin)  [Positive r = Smoother Mating -> HIGHER Competence]"),
        ("incoherence_raw", "SELF-INCOHERENCE (Section 4)  [Negative r = Smoother Mating -> MORE Coherent]"),
    ]:
        print("\n" + "=" * 124)
        print(f"HEAD-TO-HEAD RACE: {label}")
        print("=" * 124)
        for d_name in depth_names:
            ev = full_report["depths"][d_name]["full"][target]
            print(f"\n--- {d_name} | Full R^H ({len(models)} models) ---")
            print(f"{'Metric':26s} | {'Pooled r (p)':>16s} {'Pooled rho':>10s} | {'Within-Mod r':>13s} | {'Within-Con r':>13s} | {'2-Way FE r':>12s} | {'Mod-Lvl r':>10s}")
            print("-" * 116)
            for mn in key_metrics:
                if mn not in ev:
                    continue
                p = ev[mn]["pooled"]
                wm = ev[mn]["within_model"]
                wc = ev[mn]["within_concept"]
                tw = ev[mn]["two_way_fe"]
                ml = ev[mn]["model_level"]
                def fmt(d: dict[str, float]) -> str:
                    r, pv = d["r"], d["p_r"]
                    if not math.isfinite(r):
                        return "       nan"
                    star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else " "))
                    return f"{r:+.3f} {star:3s}"
                p_str = f"{p['r']:+.3f} ({p['p_r']:.1e})" if math.isfinite(p["r"]) else "nan"
                rho_str = f"{p['rho']:+.3f}" if math.isfinite(p["rho"]) else "nan"
                print(f"{mn:26s} | {p_str:>16s} {rho_str:>10s} | {fmt(wm):>13s} | {fmt(wc):>13s} | {fmt(tw):>12s} | {fmt(ml):>10s}")

    # Subspace ablation table at best depth (D2 ~75% and D3 ~98%) for the 5 frontier models with 256D packs
    print("\n" + "=" * 124)
    print("SUBSPACE ABLATION (5 Frontier Models with 256D Packs): Full R^H vs. 256D Static Brane vs. OOB h_perp")
    print("=" * 124)
    for d_name in ["D1 (~50%)", "D2 (~75%)", "D3 (~98%)"]:
        print(f"\n--- {d_name} | Target = auroc_raw (Pooled r / Within-Model r / Within-Concept r) ---")
        for mn in ["B0_static_xeno_domain", "C1_def_op_cos", "C1_fiber_margin_domain", "C13_rel_inv_domain", "C13_op_xeno_domain", "C3_zk_def_cos"]:
            parts = []
            for sm in ["full", "brane256", "oob"]:
                ev = full_report["depths"][d_name].get(sm, {}).get("auroc_raw", {}).get(mn)
                if ev:
                    parts.append(f"{sm:8s}: {ev['pooled']['r']:+.3f}/{ev['within_model']['r']:+.3f}/{ev['within_concept']['r']:+.3f}")
            print(f"  {mn:26s} | " + " | ".join(parts))

    out_json = data_dir / "analysis_summary.json"
    out_json.write_text(json.dumps(full_report, indent=2))
    print(f"\nSaved full statistical report -> {out_json}")


if __name__ == "__main__":
    main()
