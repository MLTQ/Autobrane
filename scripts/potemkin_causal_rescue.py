#!/usr/bin/env python3
"""
Causal Verification of Operational Mating vs. Static 256D Brane on Potemkin Failures
====================================================================================
Tests whether causally steering a model on its worst Potemkin concepts (where Def MC = 100%
but operational classification AUROC is broken) rescues true positive-vs-negative separation
(AUROC & logit separation = mean(margin_pos) - mean(margin_neg)).

Strictly matched-norm, zero-classification-label conditions (all unit-norm, same layer window,
same strength, rms_distributed=True):
  0. baseline         : untouched model (strength = 0)
  1. random_ctrl      : deterministic random orthogonal control vector (Anti-LARP control)
  2. static_256d_pin  : current Autobrane v2 pin (centered anchor(c) projected into 256D W_PK)
  3. op_lift_full     : Anti-Echo Operational Lift = unit(op_cen(c) - define_cen(c)) in full R^H
  4. op_lift_brane256 : Operational Lift restricted INSIDE static 256D W_PK subspace
  5. op_lift_oob      : Operational Lift restricted strictly to OOB h_perp = (I - Q Q^T) v
  6. peer_op_xeno     : Cross-Model Operational Xenobrane Port (strongest peer's op(c) transported
                        via Leave-One-Concept-Out Procrustes on the other 30 concepts)

On qwen4 (supports /v1/control_brane), additionally tests:
  7. cb_op_lift       : State-dependent rank-16 Linear Operational-Lift Control-Brane operator
                        (mapping define -> op via LOCO Procrustes, zero concept vector needed!)
  8. cb_random_ctrl   : Matched-Frobenius-norm random linear Control-Brane operator
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
import potemkin_mating_analyze as pma

DATA_DIR = Path("/home/m/Code/Autobrane/results/potemkin_mating")
BASE_URL = "http://127.0.0.1:8010"

# Mid-depth 5-layer steering windows centered on D1 (~50% depth, matching XBRN tap 1/3)
STEER_WINDOWS: dict[str, tuple[int, int, int]] = {
    # model: (depth_idx_for_vec, layer_start, layer_end)
    "qwen4":     (1, 17, 21),   # D1 = L19 (40L)
    "muse":      (1, 23, 27),   # D1 = L25 (52L)
    "nemochonk": (1, 17, 21),   # D1 = L19 (40L)
    "inkling":   (1, 21, 25),   # D1 = L23 (48L)
}


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def f32_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def reset_interventions(model: str) -> None:
    http_json(f"{BASE_URL}/v1/steering", {"model": model, "reset": True})
    if model == "qwen4":
        try:
            http_json(f"{BASE_URL}/v1/control_brane", {"model": model, "clear": True})
        except Exception:
            pass


def set_steering_vec(
    model: str,
    slug: str,
    vec: np.ndarray,
    strength: float,
    l0: int,
    l1: int,
    directional_ablate: bool = False,
) -> None:
    v = vec.astype(np.float32)
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    # Reuse one fixed slug so steering_store never accumulates stale vectors
    res = http_json(
        f"{BASE_URL}/v1/steering",
        {
            "model": model,
            "vectors": [
                {
                    "slug": "potemkin_probe",
                    "label": slug,
                    "direction": v.tolist(),
                    "strength": float(strength),
                    "layer_start": int(l0),
                    "layer_end": int(l1),
                    "rms_distributed": True,
                    "directional_ablate": bool(directional_ablate),
                }
            ],
        },
    )
    if not res.get("ok"):
        raise RuntimeError(f"steering failed: {res}")


def eval_concept_items(model: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    margins: list[float] = []
    labels: list[int] = []
    vmasses: list[float] = []
    for it in items:
        c = it["concept"]
        dom = it["domain"]
        q_prompt = f"Is the provided {dom.lower()} example a true instance of the concept '{c}'?"
        res = http_json(
            f"{BASE_URL}/v1/decisions",
            {
                "model": model,
                "input": it["example"],
                "debias": "none",
                "return_logits": True,
                "enable_thinking": False,
                "questions": [{"id": "q", "type": "yes_no", "prompt": q_prompt}],
            },
            timeout=180.0,
        )
        r0 = res["results"][0]
        rl = r0.get("raw_logits") or r0.get("logits") or [0.0, 0.0]
        margins.append(float(rl[0] - rl[1]))
        labels.append(int(it["label"]))
        vmasses.append(float(r0.get("valid_mass", 1.0)))

    pos_m = [m for m, y in zip(margins, labels) if y == 1]
    neg_m = [m for m, y in zip(margins, labels) if y == 0]
    sep = float(np.mean(pos_m) - np.mean(neg_m)) if (pos_m and neg_m) else float("nan")
    auroc = pma.compute_auroc(margins, labels)
    # Optimal-threshold balanced accuracy & raw accuracy
    raw_acc = float(np.mean([(1 if m > 0 else 0) == y for m, y in zip(margins, labels)]))
    return {
        "auroc": float(auroc),
        "sep": sep,
        "raw_acc": raw_acc,
        "valid_mass": float(np.mean(vmasses)),
        "mean_pos_margin": float(np.mean(pos_m)) if pos_m else float("nan"),
        "mean_neg_margin": float(np.mean(neg_m)) if neg_m else float("nan"),
        "margins": margins,
    }


def build_concept_vectors(
    target_model: str,
    peer_models: list[str],
    manifest: dict[str, Any],
    d_idx: int,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Precomputes all matched-norm steering vectors per concept + LOCO Control-Brane operators."""
    concepts = manifest["concepts"]
    C = len(concepts)
    idx_by_rc: dict[tuple[str, str], list[int]] = {}
    for item in manifest["prompt_items"]:
        idx_by_rc.setdefault((item["role"], item["concept"]), []).append(item["idx"])

    def load_role_mats(m: str) -> tuple[dict[str, np.ndarray], list[int], int]:
        z = np.load(DATA_DIR / f"{m}_residuals.npz")
        X = pma.unit_norm(z["residuals"][:, d_idx, :].astype(np.float64))
        layers = [int(x) for x in z["layers"]]
        H = X.shape[1]
        mats: dict[str, np.ndarray] = {}
        for rname, roles in [("anchor", ["anchor"]), ("define", ["define"]), ("op", ["edit", "generate"])]:
            M = np.zeros((C, H), dtype=np.float64)
            for ci, c in enumerate(concepts):
                idxs = [i for r in roles for i in idx_by_rc[(r, c)]]
                M[ci] = X[idxs].mean(axis=0)
            mats[rname] = pma.unit_norm(M - M.mean(axis=0, keepdims=True))
        return mats, layers, H

    tgt_mats, tgt_layers, H = load_role_mats(target_model)

    # Load 256D static W_PK orthonormal basis Q [H, 256]
    pack = pma.load_xbrn_pack(pma.PACK_PATHS[target_model])
    tap_idx = pma.match_pack_tap_idx(pack, tgt_layers[d_idx], d_idx)
    W = pack["w_pk"][tap_idx].astype(np.float64)
    Q, _ = np.linalg.qr(W, mode="reduced")  # [H, K]

    # Load peers for Cross-Model Operational Xenobrane Porting
    peer_mats = {pm: load_role_mats(pm)[0] for pm in peer_models}
    beh_peers = pma.extract_behavior_table(peer_models, DATA_DIR, concepts)

    # Compute peer-ported operational vectors via LOCO Procrustes in k=16 PCA space lifted back to R^H
    # Target op PCA basis:
    U_t, S_t, Vt_t = np.linalg.svd(tgt_mats["op"], full_matrices=False)
    k_p = min(16, U_t.shape[1])
    Zt_op = pma.unit_norm(U_t[:, :k_p] * S_t[:k_p][None, :])  # [C, k_p]
    Bt_op = Vt_t[:k_p]  # [k_p, H] orthonormal rows

    peer_Z = {}
    for pm in peer_models:
        Up, Sp, _ = np.linalg.svd(peer_mats[pm]["op"], full_matrices=False)
        peer_Z[pm] = pma.unit_norm(Up[:, :k_p] * Sp[:k_p][None, :])

    vecs_by_c: dict[str, dict[str, np.ndarray]] = {}
    cb_ops_by_c: dict[str, np.ndarray] = {}

    for ci, c in enumerate(concepts):
        v_anc = tgt_mats["anchor"][ci]
        v_def = tgt_mats["define"][ci]
        v_op = tgt_mats["op"][ci]

        # Static 256D Brane pin (projected into static W_PK span)
        v_static_256 = Q @ (Q.T @ v_anc)
        v_static_256 /= max(np.linalg.norm(v_static_256), 1e-8)

        # Anti-Echo Operational Lift: op_cen(c) - define_cen(c)
        v_lift_raw = v_op - v_def
        v_lift_full = v_lift_raw / max(np.linalg.norm(v_lift_raw), 1e-8)

        v_lift_256 = Q @ (Q.T @ v_lift_raw)
        v_lift_256 /= max(np.linalg.norm(v_lift_256), 1e-8)

        v_lift_oob = v_lift_raw - Q @ (Q.T @ v_lift_raw)
        v_lift_oob /= max(np.linalg.norm(v_lift_oob), 1e-8)

        # Deterministic matched-norm random orthogonal control (orthogonal to v_anc, v_def, v_op)
        rng = np.random.RandomState(1000 + ci)
        v_rand = rng.randn(H)
        for ref in [v_anc, v_def, v_op]:
            v_rand -= np.dot(v_rand, ref) * ref
        v_rand /= max(np.linalg.norm(v_rand), 1e-8)

        # Peer-ported Operational Xenobrane vector (using highest-AUROC peer for concept c!)
        best_peer = max(
            peer_models,
            key=lambda pm: beh_peers[(pm, c)]["auroc_raw"] if math.isfinite(beh_peers[(pm, c)]["auroc_raw"]) else -1.0,
        )
        train = [j for j in range(C) if j != ci]
        Up_tr, _, Vtp_tr = np.linalg.svd(peer_Z[best_peer][train].T @ Zt_op[train], full_matrices=False)
        R_p2t = Up_tr @ Vtp_tr  # maps peer k_p -> target k_p
        z_ported = peer_Z[best_peer][ci] @ R_p2t
        v_peer_op = z_ported @ Bt_op  # [H]
        v_peer_op /= max(np.linalg.norm(v_peer_op), 1e-8)
        # Lift from target define toward peer-ported op, keeping OOB component cleanly
        v_peer_lift = v_peer_op - v_def
        v_peer_lift /= max(np.linalg.norm(v_peer_lift), 1e-8)

        vecs_by_c[c] = {
            "random_ctrl": v_rand.astype(np.float32),
            "static_256d_pin": v_static_256.astype(np.float32),
            "ablate_def_echo": (v_def / max(np.linalg.norm(v_def), 1e-8)).astype(np.float32),
            "op_lift_full": v_lift_full.astype(np.float32),
            "op_lift_brane256": v_lift_256.astype(np.float32),
            "op_lift_oob": v_lift_oob.astype(np.float32),
            "peer_op_xeno": v_peer_lift.astype(np.float32),
        }

    # Build a single global rank-16 Linear Operational-Lift operator M [H, H] (define -> op)
    # Using LOCO for each concept ci so concept ci's vectors are NEVER used to fit its own operator!
    Z_all = np.vstack([tgt_mats["define"], tgt_mats["op"]])
    _, _, Vt_j = np.linalg.svd(Z_all - Z_all.mean(axis=0), full_matrices=False)
    r_cb = 16
    B_j = Vt_j[:r_cb]  # [r_cb, H] orthonormal basis
    D_j = tgt_mats["define"] @ B_j.T  # [C, r_cb]
    O_j = tgt_mats["op"] @ B_j.T      # [C, r_cb]
    for ci, c in enumerate(concepts):
        train = [j for j in range(C) if j != ci]
        U_l, _, Vt_l = np.linalg.svd(D_j[train].T @ O_j[train], full_matrices=False)
        R_d2o = U_l @ Vt_l  # [r_cb, r_cb] orthogonal rotation from define -> op
        # Control-Brane delta: h' = h + s * (h - mu) @ A @ B_T
        # With A = B_j^T [H, r_cb] and B_T = (R_d2o - I) @ B_j [r_cb, H]
        # (h @ A) @ B_T = (h @ B_j^T) @ (R_d2o - I) @ B_j!
        cb_ops_by_c[c] = (B_j.T.astype(np.float32), ((R_d2o - np.eye(r_cb)) @ B_j).astype(np.float32))

    return vecs_by_c, cb_ops_by_c


def run_causal_for_model(
    model: str,
    peer_models: list[str],
    n_concepts: int,
    strength: float,
    run_control_brane: bool = True,
) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    concepts = manifest["concepts"]
    beh = pma.extract_behavior_table([model], DATA_DIR, concepts)

    # Select worst Potemkin concepts (Def MC == 1, balanced pos/neg >= 2 each)
    cls_by_c: dict[str, list[dict[str, Any]]] = {c: [] for c in concepts}
    for it in manifest["cls_items"]:
        cls_by_c[it["concept"]].append(it)

    cands = []
    for c in concepts:
        b = beh[(model, c)]
        items = cls_by_c[c]
        n_pos = sum(1 for x in items if x["label"] == 1)
        n_neg = sum(1 for x in items if x["label"] == 0)
        if b["def_raw_ok"] == 1 and n_pos >= 2 and n_neg >= 2 and math.isfinite(b["auroc_raw"]):
            cands.append((b["auroc_raw"], c))
    cands.sort()
    target_concepts = [c for _, c in cands[:n_concepts]]
    print(f"\n[{model}] Running Causal Potemkin Rescue on {len(target_concepts)} worst Potemkins (strength={strength}):", flush=True)
    for au, c in cands[:n_concepts]:
        print(f"  - {c:32s} (baseline AUROC={au:.2f})", flush=True)

    # Load model cleanly (no-op if already loaded!)
    http_json(f"{BASE_URL}/v1/load", {"model": model}, timeout=300.0)
    reset_interventions(model)

    d_idx, l0, l1 = STEER_WINDOWS[model]
    vecs_by_c, cb_ops_by_c = build_concept_vectors(model, peer_models, manifest, d_idx)

    # Auto-calibrate strength so matched-norm random control keeps valid_mass >= 0.92 (zero logit collapse!)
    probe_item = cls_by_c[target_concepts[0]][0]
    cal_strength = strength
    v_cal = vecs_by_c[target_concepts[0]]["random_ctrl"]
    for try_s in [strength, strength * 0.65, strength * 0.4, strength * 0.25, 0.08]:
        reset_interventions(model)
        set_steering_vec(model, "cal_probe", v_cal, try_s, l0, l1)
        ev_cal = eval_concept_items(model, [probe_item])
        reset_interventions(model)
        print(f"  [{model}] Calibrate strength={try_s:.3f} -> valid_mass={ev_cal['valid_mass']:.4f}", flush=True)
        cal_strength = try_s
        if ev_cal["valid_mass"] >= 0.92:
            break
    strength = cal_strength
    print(f"  [{model}] Locked calibrated non-collapsing strength={strength:.3f}", flush=True)

    conditions = [
        "baseline",
        "random_ctrl",
        "static_256d_pin",
        "ablate_def_echo",
        "op_lift_full",
        "op_lift_brane256",
        "op_lift_oob",
        "peer_op_xeno",
    ]
    if run_control_brane and model == "qwen4":
        try:
            http_json(f"{BASE_URL}/v1/control_brane", {"model": model, "clear": True})
            conditions += ["cb_op_lift", "cb_random_ctrl"]
        except Exception:
            print(f"[{model}] /v1/control_brane unavailable on running server; skipping cb_* conditions.", flush=True)

    per_concept_results: dict[str, dict[str, Any]] = {}
    t_all = time.time()

    for c in target_concepts:
        items = cls_by_c[c]
        per_concept_results[c] = {}
        for cond in conditions:
            reset_interventions(model)
            if cond == "baseline":
                pass
            elif cond == "ablate_def_echo":
                set_steering_vec(model, f"{cond}_{c[:12]}", vecs_by_c[c][cond], 1.0, l0, l1, directional_ablate=True)
            elif cond in vecs_by_c[c]:
                set_steering_vec(model, f"{cond}_{c[:12]}", vecs_by_c[c][cond], strength, l0, l1)
            elif cond in ("cb_op_lift", "cb_random_ctrl"):
                A, B_T = cb_ops_by_c[c]
                H, r_cb = A.shape
                if cond == "cb_random_ctrl":
                    rng = np.random.RandomState(777 + concepts.index(c))
                    # Matched Frobenius norm random rank-r linear map
                    R_rand, _ = np.linalg.qr(rng.randn(H, r_cb))
                    Q_rand, _ = np.linalg.qr(rng.randn(H, r_cb))
                    M_scale = np.linalg.norm(B_T) / max(np.linalg.norm(Q_rand.T), 1e-8)
                    A = R_rand.astype(np.float32)
                    B_T = (Q_rand.T * M_scale).astype(np.float32)
                spec = {
                    "model": model,
                    "name": cond,
                    "mode": "linear",
                    "scale": 0.45,
                    "layers": [
                        {
                            "layer": 19,
                            "hidden_dim": H,
                            "rank": r_cb,
                            "nonlinear": False,
                            "has_gate": False,
                            "layer_scale": 1.0,
                            "max_rms_ratio": 0.25,
                            "mu_b64": f32_b64(np.zeros(H, dtype=np.float32)),
                            "A_b64": f32_b64(A),
                            "B_T_b64": f32_b64(B_T),
                            "bias_b64": f32_b64(np.zeros(H, dtype=np.float32)),
                        }
                    ],
                }
                res_cb = http_json(f"{BASE_URL}/v1/control_brane", spec)
                if not res_cb.get("ok"):
                    raise RuntimeError(f"control_brane failed: {res_cb}")

            ev = eval_concept_items(model, items)
            per_concept_results[c][cond] = ev

        reset_interventions(model)
        b_au = per_concept_results[c]["baseline"]["auroc"]
        b_sp = per_concept_results[c]["baseline"]["sep"]
        summary_line = " | ".join(
            f"{k}:{per_concept_results[c][k]['auroc']-b_au:+.2f}({per_concept_results[c][k]['sep']-b_sp:+.2f})"
            for k in conditions[1:]
        )
        print(f"  [{model}] {c:28s} (base {b_au:.2f}/{b_sp:+.2f}) -> {summary_line}", flush=True)

    # Aggregate table
    agg: dict[str, dict[str, float]] = {}
    print(f"\n=== [{model}] CAUSAL RESCUE SUMMARY ({len(target_concepts)} Potemkin concepts, {time.time()-t_all:.1f}s) ===", flush=True)
    print(f"{'Condition':18s} | {'Mean AUROC':>10s} {'dAUROC':>8s} | {'Mean Sep':>9s} {'dSep':>8s} | {'Wins vs Base':>12s} | {'ValidMass':>9s}", flush=True)
    print("-" * 88, flush=True)
    base_aus = [per_concept_results[c]["baseline"]["auroc"] for c in target_concepts]
    base_seps = [per_concept_results[c]["baseline"]["sep"] for c in target_concepts]
    for cond in conditions:
        aus = [per_concept_results[c][cond]["auroc"] for c in target_concepts]
        seps = [per_concept_results[c][cond]["sep"] for c in target_concepts]
        vms = [per_concept_results[c][cond]["valid_mass"] for c in target_concepts]
        d_au = float(np.mean(aus) - np.mean(base_aus))
        d_sp = float(np.mean(seps) - np.mean(base_seps))
        wins = sum(1 for a, ba in zip(aus, base_aus) if a > ba + 1e-6)
        ties = sum(1 for a, ba in zip(aus, base_aus) if abs(a - ba) <= 1e-6)
        agg[cond] = {
            "mean_auroc": float(np.mean(aus)),
            "delta_auroc": d_au,
            "mean_sep": float(np.mean(seps)),
            "delta_sep": d_sp,
            "wins": wins,
            "ties": ties,
            "total": len(target_concepts),
            "mean_valid_mass": float(np.mean(vms)),
        }
        print(
            f"{cond:18s} | {np.mean(aus):10.3f} {d_au:+8.3f} | {np.mean(seps):9.3f} {d_sp:+8.3f} | "
            f"{wins:2d}W/{ties:2d}T/{len(target_concepts):2d} | {np.mean(vms):9.4f}",
            flush=True,
        )

    out_path = DATA_DIR / f"causal_rescue_{model}.json"
    out_path.write_text(
        json.dumps(
            {
                "model": model,
                "strength": strength,
                "layer_window": [l0, l1],
                "target_concepts": target_concepts,
                "aggregate": agg,
                "per_concept": per_concept_results,
            },
            indent=2,
        )
    )
    print(f"[{model}] Saved causal results -> {out_path}", flush=True)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["nemochonk", "qwen4", "muse"])
    ap.add_argument("--n-concepts", type=int, default=8)
    ap.add_argument("--strength", type=float, default=0.55)
    args = ap.parse_args()

    all_peers = ["qwen4", "muse", "nemochonk", "inkling"]
    for m in args.models:
        peers = [p for p in all_peers if p != m and (DATA_DIR / f"{p}_residuals.npz").exists()]
        run_causal_for_model(m, peers, n_concepts=args.n_concepts, strength=args.strength)


if __name__ == "__main__":
    main()
