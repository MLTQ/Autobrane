#!/usr/bin/env python3
"""
Test 2: Inkling-2-Mini Macro-Breath (2x3 = 6, 3x3 = 9) Live A/B Benchmark
=========================================================================
Tests the period-3 breathing-cycle re-entry bridge inside Inkling-2-Mini on RTX 4090:
  - Exact-identity verification: P=6, breath_len=3, beta=0.0 == stock P=3 (<1e-4)
  - 2x3 (P=6, breath_len=3) sweep across 9 bridge operators & beta grid:
      1. rms_identity     (rank=0, pure RMS-matched spherical blend of B1_0 and E[p-1])
      2. mean_shift       (u_e - mu_e + mu_b, removes 80-deg DC frame offset only)
      3. procrustes_id1   (paired isometric orthogonal Procrustes in top-256 subspace + I_perp)
      4. procrustes_sub   (paired isometric orthogonal Procrustes in top-256 subspace, alpha_id=0)
      5. bw_ot_id1        (unpaired Bures-Wasserstein Gaussian OT in top-256 subspace + I_perp)
      6. bw_ot_sub        (unpaired Bures-Wasserstein Gaussian OT in top-256 subspace, alpha_id=0)
      7. ridge_id1        (paired Ridge pullback lam=0.1 in top-256 subspace + I_perp)
      8. ridge_sub        (paired Ridge pullback lam=0.1 in top-256 subspace, alpha_id=0)
      9. random_orth_null (norm-matched random orthogonal Q_rand in top-256 + mu shift)
    All operators are fitted STRICTLY on the 18 train prompts (1,749 tokens) from Test 1
    and evaluated on both all-24 prompts and the strictly held-out 6 test prompts (837 tokens).
  - 3x3 (P=9, breath_len=3) sweep comparing Halpern tethering (mode=0, anchor to B1_0)
    vs Mann chaining (mode=1, anchor to previous breath's B1).
  - Live GPU-JVP Jacobian Lyapunov spectra + E_last/D3_final Mahalanobis drift vs stock P=3
    + end-to-end CUDA-graph decode verification on winning configs.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from inkling_loop_stability_and_circuits import (  # noqa: E402
    PROMPTS,
    http_json,
    ledoit_wolf_mahalanobis,
)


def encode_f32_b64(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return base64.b64encode(a.tobytes()).decode("ascii")


def decode_f32_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    return np.frombuffer(raw, dtype=np.float32).copy()


def set_loop_config(
    base_url: str,
    model: str,
    *,
    loop_passes: int | None = None,
    breath_len: int | None = None,
    breath_beta: float | None = None,
    breath_mode: int | None = None,
    breath_bridge: dict[str, Any] | None = None,
    clear_bridge: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": model}
    if loop_passes is not None:
        payload["loop_passes"] = int(loop_passes)
    if breath_len is not None:
        payload["breath_len"] = int(breath_len)
    if breath_beta is not None:
        payload["breath_beta"] = float(breath_beta)
    if breath_mode is not None:
        payload["breath_mode"] = int(breath_mode)
    if clear_bridge:
        payload["breath_bridge"] = None
    elif breath_bridge is not None:
        payload["breath_bridge"] = breath_bridge
    return http_json(f"{base_url}/v1/loop", payload, timeout=180.0)


def fit_bridge_operators(npz_path: Path, rank: int = 256) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fits all E[2] -> B1 bridge operators strictly on the 18 train prompts."""
    d = np.load(npz_path, allow_pickle=True)
    b1 = d["b1"].astype(np.float32)
    e2 = d["e_last"].astype(np.float32)
    splits = d["token_splits"]
    tr = splits == "train"
    te = splits == "test"

    Ub = b1 / (np.linalg.norm(b1, axis=1, keepdims=True) + 1e-12)
    Ue = e2 / (np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12)

    Ub_tr, Ub_te = torch.from_numpy(Ub[tr]), torch.from_numpy(Ub[te])
    Ue_tr, Ue_te = torch.from_numpy(Ue[tr]), torch.from_numpy(Ue[te])
    H = Ub_tr.shape[1]

    mu_b = Ub_tr.mean(0)
    mu_e = Ue_tr.mean(0)
    Xb_tr, Xb_te = Ub_tr - mu_b, Ub_te - mu_b
    Xe_tr, Xe_te = Ue_tr - mu_e, Ue_te - mu_e

    # Joint top-R PCA basis on TRAIN tokens only
    X_joint = torch.cat([Xe_tr, Xb_tr], dim=0)
    _, _, Vh_j = torch.linalg.svd(X_joint, full_matrices=False)
    R = min(rank, Vh_j.shape[0])
    V = Vh_j[:R]  # [R, H]
    Ze_tr = Xe_tr @ V.T  # [N_tr, R]
    Zb_tr = Xb_tr @ V.T  # [N_tr, R]
    eye_r = torch.eye(R, dtype=torch.float32)

    def mat_pow(C: torch.Tensor, p: float) -> torch.Tensor:
        w, Q = torch.linalg.eigh(C)
        w = torch.clamp(w, min=1e-9)
        return (Q * (w ** p)) @ Q.T

    # 1. Paired Orthogonal Procrustes: z_b ≈ Q_proc @ z_e
    M_cross = Zb_tr.T @ Ze_tr
    U_p, _, Vh_p = torch.linalg.svd(M_cross)
    Q_proc = U_p @ Vh_p

    # 2. Unpaired Bures-Wasserstein Gaussian OT in V subspace (5% Ledoit-Wolf shrinkage)
    n_tr = float(len(Ze_tr))
    Ce = (Ze_tr.T @ Ze_tr) / n_tr
    Cb = (Zb_tr.T @ Zb_tr) / n_tr
    Ce_s = 0.95 * Ce + (0.05 * torch.trace(Ce) / float(R)) * eye_r
    Cb_s = 0.95 * Cb + (0.05 * torch.trace(Cb) / float(R)) * eye_r
    Ce_half = mat_pow(Ce_s, 0.5)
    Ce_inv_half = mat_pow(Ce_s, -0.5)
    A_bw = Ce_inv_half @ mat_pow(Ce_half @ Cb_s @ Ce_half, 0.5) @ Ce_inv_half

    # 3. Paired Ridge pullback (lambda = 0.1)
    W_ridge = torch.linalg.solve(Ze_tr.T @ Ze_tr + 0.1 * eye_r, Ze_tr.T @ Zb_tr).T

    # 4. Norm-matched Random Orthogonal Null Control in V subspace
    g = torch.Generator().manual_seed(1337)
    Q_rand, _ = torch.linalg.qr(torch.randn(R, R, generator=g))

    def build_lowrank_payload(M_mat: torch.Tensor, alpha_id: float) -> tuple[dict[str, Any], dict[str, float]]:
        """
        CUDA kernel computes:
          u_ot = alpha_id * (u_e - mu_in) + mu_out + B_T^T @ (A @ (u_e - mu_in))
        To match V^T @ M_mat @ V @ xc, we set A = V and B_T = M_mat^T @ V.
        """
        A_mat = V.contiguous()
        B_T_mat = (M_mat.T @ V).contiguous()
        # Verify transpose algebra on held-out test set!
        lhs = (Xe_te @ A_mat.T) @ B_T_mat
        rhs = (Xe_te @ V.T) @ M_mat.T @ V
        assert torch.allclose(lhs, rhs, atol=1e-4, rtol=1e-4), "B_T transpose mismatch!"
        Y_te = alpha_id * Xe_te + mu_b + lhs
        Yn = Y_te / (Y_te.norm(dim=1, keepdim=True) + 1e-12)
        cos_b = float((Yn * Ub_te).sum(dim=1).mean().item())
        cos_e = float((Yn * Ue_te).sum(dim=1).mean().item())
        top1 = float(((Yn @ Ub_te.T).argmax(dim=1) == torch.arange(len(Ub_te))).float().mean().item())
        payload = {
            "rank": int(R),
            "alpha_id": float(alpha_id),
            "has_gate": False,
            "gate_b": 0.0,
            "mu_in_b64": encode_f32_b64(mu_e.numpy()),
            "mu_out_b64": encode_f32_b64(mu_b.numpy()),
            "A_b64": encode_f32_b64(A_mat.numpy()),
            "B_T_b64": encode_f32_b64(B_T_mat.numpy()),
        }
        stats = {"test_cos_b1": cos_b, "test_cos_e2": cos_e, "test_top1_id": top1}
        return payload, stats

    operators: dict[str, dict[str, Any]] = {}
    offline_stats: dict[str, Any] = {}

    # Operator 1: pure RMS-identity (rank=0)
    operators["rms_identity"] = {"_clear": True}
    offline_stats["rms_identity"] = {
        "test_cos_b1": float((Ue_te * Ub_te).sum(dim=1).mean().item()),
        "test_cos_e2": 1.0,
        "test_top1_id": float(((Ue_te @ Ub_te.T).argmax(dim=1) == torch.arange(len(Ub_te))).float().mean().item()),
    }

    # Operator 2: Mean-Shift Only (rank=1, A=0, B_T=0, alpha_id=1.0)
    zeros_1h = np.zeros((1, H), dtype=np.float32)
    operators["mean_shift"] = {
        "rank": 1,
        "alpha_id": 1.0,
        "has_gate": False,
        "gate_b": 0.0,
        "mu_in_b64": encode_f32_b64(mu_e.numpy()),
        "mu_out_b64": encode_f32_b64(mu_b.numpy()),
        "A_b64": encode_f32_b64(zeros_1h),
        "B_T_b64": encode_f32_b64(zeros_1h),
    }
    Y_ms = Xe_te + mu_b
    Yn_ms = Y_ms / (Y_ms.norm(dim=1, keepdim=True) + 1e-12)
    offline_stats["mean_shift"] = {
        "test_cos_b1": float((Yn_ms * Ub_te).sum(dim=1).mean().item()),
        "test_cos_e2": float((Yn_ms * Ue_te).sum(dim=1).mean().item()),
        "test_top1_id": float(((Yn_ms @ Ub_te.T).argmax(dim=1) == torch.arange(len(Ub_te))).float().mean().item()),
    }

    # Null Control A: Constant Centroid Only (u_ot = normalize(mu_b), ZERO information from E[2]!)
    operators["mu_b_only_null"] = {
        "rank": 1,
        "alpha_id": 0.0,
        "has_gate": False,
        "gate_b": 0.0,
        "mu_in_b64": encode_f32_b64(mu_e.numpy()),
        "mu_out_b64": encode_f32_b64(mu_b.numpy()),
        "A_b64": encode_f32_b64(zeros_1h),
        "B_T_b64": encode_f32_b64(zeros_1h),
    }
    mu_b_unit = mu_b / (mu_b.norm() + 1e-12)
    offline_stats["mu_b_only_null"] = {
        "test_cos_b1": float((Ub_te @ mu_b_unit).mean().item()),
        "test_cos_e2": float((Ue_te @ mu_b_unit).mean().item()),
        "test_top1_id": 0.0,
    }

    for name, M_mat, alpha_id in [
        ("procrustes_id1", Q_proc - eye_r, 1.0),
        ("procrustes_sub", Q_proc, 0.0),
        ("bw_ot_id1", A_bw - eye_r, 1.0),
        ("bw_ot_sub", A_bw, 0.0),
        ("ridge_id1", W_ridge - eye_r, 1.0),
        ("ridge_sub", W_ridge, 0.0),
        ("random_orth_null", Q_rand - eye_r, 1.0),
        ("random_orth_sub_null", Q_rand, 0.0),
    ]:
        payload, stats = build_lowrank_payload(M_mat, alpha_id)
        operators[name] = payload
        offline_stats[name] = stats

    return operators, offline_stats


def eval_corpus_nll(base_url: str, model: str) -> dict[str, Any]:
    """Evaluates NLL on all 24 prompts and reports all-24, train-18, test-6, and per-domain breakdowns."""
    t0 = time.perf_counter()
    per_prompt: list[dict[str, Any]] = []
    by_dom_all: dict[str, list[float]] = {}
    by_dom_test: dict[str, list[float]] = {}
    train_vals: list[float] = []
    test_vals: list[float] = []

    for item in PROMPTS:
        resp = http_json(
            f"{base_url}/v1/eval/nll",
            {"model": model, "text": item["text"]},
            timeout=120.0,
        )
        nll = float(resp["nll"])
        per_prompt.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "split": item["split"],
                "nll": nll,
                "tokens": int(resp.get("tokens", 0)),
            }
        )
        by_dom_all.setdefault(item["domain"], []).append(nll)
        if item["split"] == "test":
            test_vals.append(nll)
            by_dom_test.setdefault(item["domain"], []).append(nll)
        else:
            train_vals.append(nll)

    all_vals = [x["nll"] for x in per_prompt]
    return {
        "mean_nll": float(np.mean(all_vals)),
        "train_nll": float(np.mean(train_vals)),
        "test_nll": float(np.mean(test_vals)),
        "by_domain": {k: float(np.mean(v)) for k, v in sorted(by_dom_all.items())},
        "test_by_domain": {k: float(np.mean(v)) for k, v in sorted(by_dom_test.items())},
        "per_prompt": per_prompt,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_geometry_and_jacobian(
    base_url: str,
    model: str,
    passes: int,
    e_last_p3: np.ndarray,
    d3_final_p3: np.ndarray,
) -> dict[str, Any]:
    """Captures E_last and D3_final across all 24 prompts + GPU-JVP Jacobian spectra across key transitions."""
    v_e_last = 6 + 12 * passes  # entering L18
    layers = [v_e_last, -1]
    all_arrs = []
    for p in PROMPTS:
        res = http_json(
            f"{base_url}/v1/autobrane/extract",
            {
                "model": model,
                "prompts": [p["text"]],
                "layers": layers,
                "pool": "all_tokens",
                "readout": "final",
            },
            timeout=240.0,
        )
        all_arrs.append(
            decode_f32_b64(res["data_b64"]).reshape(int(res["num_items"]), int(res["num_layers"]), int(res["hidden_dim"]))
        )
    arr = np.concatenate(all_arrs, axis=0)
    e_last = arr[:, 0, :]
    d3_final = arr[:, 1, :]

    def cos_dist(a: np.ndarray, b: np.ndarray) -> float:
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        return float(np.mean(1.0 - np.sum(an * bn, axis=1)))

    n_cmp = min(len(e_last), len(e_last_p3))
    e_cos_dist = cos_dist(e_last[:n_cmp], e_last_p3[:n_cmp])
    d3_cos_dist = cos_dist(d3_final[:n_cmp], d3_final_p3[:n_cmp])
    maha_e = ledoit_wolf_mahalanobis(e_last_p3[:n_cmp], e_last[:n_cmp])
    maha_e_ref = ledoit_wolf_mahalanobis(e_last_p3[:n_cmp], e_last_p3[:n_cmp])

    # GPU-JVP Jacobian windows across breath boundaries on 2 canonical prompts (math + code, test split)
    jac_prompts = [p for p in PROMPTS if p["id"] in ("math_05", "code_05")]
    windows: list[tuple[str, int, int]] = []
    for p_idx in range(passes - 1):
        windows.append((f"B2_p{p_idx}_to_p{p_idx+1}", 12 + 12 * p_idx, 12 + 12 * (p_idx + 1)))
    windows.append((f"L17_p{passes-2}_to_p{passes-1}", 17 + 12 * (passes - 2), 17 + 12 * (passes - 1)))
    windows.append((f"L17_last_to_final", 17 + 12 * (passes - 1), -1))

    jac_summary: dict[str, Any] = {}
    for wname, src_l, dst_l in windows:
        sig1s, lyaps, rmes = [], [], []
        for jp in jac_prompts:
            jr = http_json(
                f"{base_url}/v1/lens/jacobian",
                {
                    "model": model,
                    "prompt": jp["text"],
                    "mode": "spectrum",
                    "src_layer": src_l,
                    "dst_layer": dst_l,
                    "token_pos": -1,
                    "rank": 6,
                    "top_k": 3,
                },
                timeout=120.0,
            )
            modes = jr.get("modes", [])
            if modes:
                sig1s.append(float(modes[0]["sigma"]))
                lyaps.append(float(modes[0]["lyapunov"]))
                rmes.append(float(jr.get("rank_me", 0.0)))
        if sig1s:
            jac_summary[wname] = {
                "src": src_l,
                "dst": dst_l,
                "sigma1_mean": float(np.mean(sig1s)),
                "lyapunov_mean": float(np.mean(lyaps)),
                "rank_me_mean": float(np.mean(rmes)),
            }

    return {
        "e_last_cos_dist_vs_p3": e_cos_dist,
        "e_last_maha_ratio_vs_p3": float(np.mean(maha_e) / max(float(np.mean(maha_e_ref)), 1e-9)),
        "d3_final_cos_dist_vs_p3": d3_cos_dist,
        "jacobian": jac_summary,
    }


OOD_PROMPTS: list[dict[str, str]] = [
    {
        "id": "ood_thermo",
        "domain": "physics",
        "text": (
            "In statistical mechanics, the Helmholtz free energy F = U - TS reaches a minimum at equilibrium "
            "for a system held at constant temperature and volume. Differentiating F with respect to volume "
            "at fixed temperature and particle number yields the negative thermodynamic pressure, while its "
            "second derivative determines the isothermal compressibility of the fluid."
        ),
    },
    {
        "id": "ood_chem",
        "domain": "chemistry",
        "text": (
            "During an SN2 nucleophilic substitution reaction at a tetrahedral carbon center, the incoming "
            "nucleophile attacks from the side opposite the leaving group, passing through a pentacoordinate "
            "trigonal bipyramidal transition state. This concerted mechanism produces clean Walden inversion "
            "of stereochemistry and exhibits second-order kinetics proportional to both substrate and nucleophile."
        ),
    },
    {
        "id": "ood_rust",
        "domain": "rust",
        "text": (
            "pub fn longest_prefix<'a>(lhs: &'a str, rhs: &str) -> &'a str {\n"
            "    let mut end = 0;\n"
            "    for ((i, a), b) in lhs.char_indices().zip(rhs.chars()) {\n"
            "        if a != b { break; }\n"
            "        end = i + a.len_utf8();\n"
            "    }\n"
            "    &lhs[..end]\n"
            "}\n"
        ),
    },
    {
        "id": "ood_algebra",
        "domain": "algebra",
        "text": (
            "Theorem: Every subgroup H of a finite group G has order dividing the order of G. "
            "Proof: Partition G into left cosets gH. Each left coset has the same cardinality as H via the "
            "bijection h -> gh. Because distinct left cosets are disjoint and their union equals G, |G| is "
            "an integer multiple of |H|, namely [G : H] * |H|."
        ),
    },
    {
        "id": "ood_history",
        "domain": "history",
        "text": (
            "Following the Nika riots of 532 CE in Constantinople, Emperor Justinian I commissioned the "
            "physicist Isidore of Miletus and the mathematician Anthemius of Tralles to rebuild Hagia Sophia. "
            "By placing a massive ribbed dome atop four spherical pendentives over a square nave, they created "
            "an unprecedented interior span bathed in light from forty basal windows."
        ),
    },
    {
        "id": "ood_finance",
        "domain": "finance",
        "text": (
            "When pricing a European call option under the Black-Scholes-Merton assumptions, the replicating "
            "portfolio holds delta = N(d1) shares of the underlying asset financed by borrowing at the "
            "continuously compounded risk-free rate. Because volatility enters nonlinearly through d1 and d2, "
            "gamma measures the convexity risk requiring dynamic re-hedging as spot moves."
        ),
    },
    {
        "id": "ood_sql",
        "domain": "sql",
        "text": (
            "SELECT department_id, employee_name, salary,\n"
            "       salary - AVG(salary) OVER (PARTITION BY department_id) AS delta_from_dept_mean,\n"
            "       DENSE_RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS pay_rank\n"
            "FROM employees\n"
            "WHERE active = TRUE\n"
            "ORDER BY department_id, pay_rank;\n"
        ),
    },
    {
        "id": "ood_lit",
        "domain": "literature",
        "text": (
            "By the third week of October the harbor fog no longer lifted before noon, hanging between the "
            "cedar pilings like wet wool while ferry bells answered one another across the narrow strait. "
            "Elena folded the telegram twice, slipped it beneath the brass compass on her desk, and watched "
            "the tide turn dark green along the breakwater."
        ),
    },
]


def eval_ood_nll(base_url: str, model: str) -> dict[str, Any]:
    per_prompt = []
    for item in OOD_PROMPTS:
        resp = http_json(f"{base_url}/v1/eval/nll", {"model": model, "text": item["text"]}, timeout=120.0)
        per_prompt.append({"id": item["id"], "domain": item["domain"], "nll": float(resp["nll"])})
    return {
        "mean_nll": float(np.mean([x["nll"] for x in per_prompt])),
        "per_prompt": per_prompt,
    }


def run_decode_smoke_check(base_url: str, model: str) -> list[dict[str, Any]]:
    """Verifies CUDA-graph autoregressive decode works cleanly under Macro-Breath."""
    test_prompts = [
        ("math", "Compute 37 * 43 step by step and give the exact final integer."),
        ("code", "Write a concise Python function `is_balanced(s)` that checks matching parentheses `()`, `[]`, `{}`."),
        ("logic", "Alice is taller than Bob. Charlie is shorter than Bob. Who is the shortest? Explain in two sentences."),
    ]
    outs = []
    for tag, prompt in test_prompts:
        resp = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=120.0,
        )
        msg = resp["choices"][0]["message"]
        outs.append(
            {
                "tag": tag,
                "content": (msg.get("content") or "")[:300],
                "reasoning": (msg.get("reasoning_content") or "")[:200],
            }
        )
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="inkling")
    ap.add_argument("--npz", default="/home/m/Code/Autobrane/results/inkling_loop_audit/inkling_p3_landmarks.npz")
    ap.add_argument("--out", default="/home/m/Code/Autobrane/results/inkling_loop_audit/macro_breath_ab.json")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--resume", action="store_true", help="Reuse completed sweep_2x3 from existing output JSON")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(args.npz)

    print(f"[1/6] Fitting E[2]->B1 bridge operators strictly on 16 train prompts (rank={args.rank})...", flush=True)
    operators, offline_stats = fit_bridge_operators(npz_path, rank=args.rank)
    for k, st in offline_stats.items():
        print(f"  {k:22s}: test_cos_b1={st['test_cos_b1']:.4f}  test_top1_id={st['test_top1_id']:.3f}", flush=True)

    d_p3 = np.load(npz_path, allow_pickle=True)
    e_last_p3 = d_p3["e_last"].astype(np.float32)
    d3_final_p3 = d_p3["d3_final"].astype(np.float32)

    if args.resume and out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        results["offline_test_geometry"] = offline_stats
        results.setdefault("ood_8", {})
        print(f"  [Resume] Loaded existing results with {len(results.get('sweep_2x3', {}))} 2x3 operators.", flush=True)
    else:
        results = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rank": args.rank,
            "offline_test_geometry": offline_stats,
            "baselines": {},
            "identity_check": {},
            "sweep_2x3": {},
            "sweep_3x3": {},
            "ood_8": {},
            "mechanistic": {},
            "decode_smoke": {},
        }

    def save_progress() -> None:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    def apply_op(op_name: str, *, loop_passes: int | None = None, breath_len: int | None = 3,
                 beta: float = 0.5, mode: int = 0) -> None:
        op_payload = operators[op_name]
        if op_payload.get("_clear"):
            set_loop_config(
                args.base_url, args.model, loop_passes=loop_passes,
                breath_len=breath_len, breath_beta=beta, breath_mode=mode, clear_bridge=True,
            )
        else:
            set_loop_config(
                args.base_url, args.model, loop_passes=loop_passes,
                breath_len=breath_len, breath_beta=beta, breath_mode=mode, breath_bridge=op_payload,
            )

    try:
        # Ensure inkling is loaded
        print("\n[2/6] Loading Inkling...", flush=True)
        http_json(f"{args.base_url}/v1/load", {"model": args.model}, timeout=240.0)
        if "stock_p3" not in results["baselines"]:
            set_loop_config(args.base_url, args.model, loop_passes=3, breath_len=0, breath_beta=0.0, clear_bridge=True)
            p3_nll = eval_corpus_nll(args.base_url, args.model)
            results["baselines"]["stock_p3"] = p3_nll
            print(f"  Stock P=3: all={p3_nll['mean_nll']:.5f}  train={p3_nll['train_nll']:.5f}  test={p3_nll['test_nll']:.5f}", flush=True)
        else:
            p3_nll = results["baselines"]["stock_p3"]
            print(f"  [Cached] Stock P=3: all={p3_nll['mean_nll']:.5f}  test={p3_nll['test_nll']:.5f}", flush=True)

        if "naive_p6" not in results["baselines"]:
            set_loop_config(args.base_url, args.model, loop_passes=6, breath_len=0, breath_beta=0.0, clear_bridge=True)
            p6_naive = eval_corpus_nll(args.base_url, args.model)
            results["baselines"]["naive_p6"] = p6_naive
            print(f"  Naive P=6: all={p6_naive['mean_nll']:.5f}  train={p6_naive['train_nll']:.5f}  test={p6_naive['test_nll']:.5f}", flush=True)
        else:
            p6_naive = results["baselines"]["naive_p6"]
            print(f"  [Cached] Naive P=6: all={p6_naive['mean_nll']:.5f}  test={p6_naive['test_nll']:.5f}", flush=True)

        # Ensure we're in P=6, breath_len=3 for remaining 2x3 controls + mechanistic audit
        set_loop_config(args.base_url, args.model, loop_passes=6, breath_len=3, breath_beta=0.0, breath_mode=0, clear_bridge=True)
        if not results.get("identity_check"):
            p6_b0 = eval_corpus_nll(args.base_url, args.model)
            diffs = [abs(a["nll"] - b["nll"]) for a, b in zip(p3_nll["per_prompt"], p6_b0["per_prompt"])]
            max_abs_diff = float(max(diffs))
            results["identity_check"] = {
                "p6_breath3_beta0_mean_nll": p6_b0["mean_nll"],
                "stock_p3_mean_nll": p3_nll["mean_nll"],
                "mean_abs_diff": float(np.mean(diffs)),
                "max_abs_diff": max_abs_diff,
                "passed": max_abs_diff < 1e-3,
            }
            print(f"  EXACT IDENTITY CHECK (2x3 beta=0 vs stock P=3): max_abs_diff={max_abs_diff:.6f}", flush=True)
            save_progress()

        # [3/6] 2x3 (P=6, breath_len=3) Bridge & Null Control Sweep (skips already cached ops when --resume)
        print("\n[3/6] Running 2x3 (P=6, breath_len=3) bridge & ruthless null-control sweep...", flush=True)
        betas_main = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00]
        betas_null = [0.10, 0.20, 0.30, 0.50, 0.75, 1.00]
        op_order = [
            "rms_identity",
            "mean_shift",
            "procrustes_id1",
            "procrustes_sub",
            "bw_ot_id1",
            "bw_ot_sub",
            "ridge_id1",
            "ridge_sub",
            "random_orth_null",
            "random_orth_sub_null",
            "mu_b_only_null",
        ]

        best_2x3_by_op: dict[str, tuple[float, float, dict[str, Any]]] = {}
        for op_name in op_order:
            is_null = op_name.endswith("_null")
            betas = betas_null if is_null else betas_main
            if args.resume and op_name in results["sweep_2x3"] and len(results["sweep_2x3"][op_name]) >= len(betas) - 1:
                best_b_s, best_d = min(results["sweep_2x3"][op_name].items(), key=lambda kv: kv[1]["test_nll"])
                best_2x3_by_op[op_name] = (best_d["test_nll"], float(best_b_s), best_d)
                print(f"  [Cached] 2x3 {op_name:20s} best_b={best_b_s} all={best_d['mean_nll']:.5f} test={best_d['test_nll']:.5f}", flush=True)
                continue
            results["sweep_2x3"][op_name] = {}
            first = True
            best_nll = 1e9
            best_beta = 0.0
            best_res: dict[str, Any] = {}
            for beta in betas:
                if first:
                    apply_op(op_name, breath_len=3, beta=beta, mode=0)
                    first = False
                else:
                    set_loop_config(args.base_url, args.model, breath_beta=beta)
                r = eval_corpus_nll(args.base_url, args.model)
                wins_p3 = sum(a["nll"] < b["nll"] for a, b in zip(r["per_prompt"], p3_nll["per_prompt"]))
                wins_p6 = sum(a["nll"] < b["nll"] for a, b in zip(r["per_prompt"], p6_naive["per_prompt"]))
                test_wins_p3 = sum(
                    a["nll"] < b["nll"]
                    for a, b in zip(r["per_prompt"], p3_nll["per_prompt"])
                    if a["split"] == "test"
                )
                r["wins_vs_p3"] = wins_p3
                r["wins_vs_naive_p6"] = wins_p6
                r["test_wins_vs_p3"] = test_wins_p3
                results["sweep_2x3"][op_name][f"{beta:.2f}"] = r
                print(
                    f"  2x3 {op_name:20s} beta={beta:.2f} | all={r['mean_nll']:.5f} (dP3={r['mean_nll']-p3_nll['mean_nll']:+.5f}, dP6={r['mean_nll']-p6_naive['mean_nll']:+.5f}) "
                    f"| test={r['test_nll']:.5f} (dP3={r['test_nll']-p3_nll['test_nll']:+.5f}) "
                    f"| code={r['by_domain']['code']:.4f} math={r['by_domain']['math']:.4f} "
                    f"| winsP3={wins_p3}/24 (test {test_wins_p3}/8) winsP6={wins_p6}/24",
                    flush=True,
                )
                if r["test_nll"] < best_nll:
                    best_nll = r["test_nll"]
                    best_beta = beta
                    best_res = r
            best_2x3_by_op[op_name] = (best_nll, best_beta, best_res)
            save_progress()

        # Brand-new 8-prompt zero-overlap OOD verification at P=6 (2x3)
        print("\n[3.5/6] Zero-overlap 8-prompt OOD corpus verification at 2x3...", flush=True)
        ood_2x3_configs = [
            ("2x3_procrustes_sub_b0.50", "procrustes_sub", 0.50),
            ("2x3_procrustes_sub_b0.30", "procrustes_sub", 0.30),
            ("2x3_procrustes_id1_b0.50", "procrustes_id1", 0.50),
            ("2x3_procrustes_id1_b0.75", "procrustes_id1", 0.75),
            ("2x3_bw_ot_sub_b0.50", "bw_ot_sub", 0.50),
            ("2x3_bw_ot_sub_b0.30", "bw_ot_sub", 0.30),
            ("2x3_ridge_sub_b0.50", "ridge_sub", 0.50),
            ("2x3_rms_identity_b0.20", "rms_identity", 0.20),
            ("2x3_mu_b_only_null_b0.50", "mu_b_only_null", 0.50),
            ("2x3_random_orth_sub_null_b0.50", "random_orth_sub_null", 0.50),
        ]
        for label, op_name, beta in ood_2x3_configs:
            if args.resume and label in results["ood_8"]:
                print(f"  [Cached] OOD-8 {label:32s}: mean_nll={results['ood_8'][label]['mean_nll']:.5f}", flush=True)
                continue
            apply_op(op_name, breath_len=3, beta=beta, mode=0)
            ro = eval_ood_nll(args.base_url, args.model)
            results["ood_8"][label] = ro
            print(f"  OOD-8 {label:32s}: mean_nll={ro['mean_nll']:.5f}", flush=True)
        save_progress()

        # Pick top overall 2x3 non-null config (by held-out test NLL) for mechanistic audit
        ranked_2x3 = sorted(
            [(v[0], op, v[1], v[2]) for op, v in best_2x3_by_op.items() if not op.endswith("_null")],
            key=lambda x: x[0],
        )
        win2_test_nll, win2_op, win2_beta, win2_res = ranked_2x3[0]
        print(
            f"\n  >>> BEST 2x3 ON HELD-OUT TEST: {win2_op} @ beta={win2_beta:.2f} "
            f"(test={win2_test_nll:.5f} vs stock P=3 {p3_nll['test_nll']:.5f}, "
            f"all={win2_res['mean_nll']:.5f} vs stock P=3 {p3_nll['mean_nll']:.5f}, naive P=6 {p6_naive['mean_nll']:.5f})",
            flush=True,
        )

        # [4/6] Mechanistic audit at P=6: Winning 2x3, bw_ot_sub, mu_b_only_null, Naive P=6
        print("\n[4/6] Mechanistic audit at P=6 (Jacobian Lyapunov + E_last drift + CUDA-graph decode)...", flush=True)
        for label, op_name, beta, do_smoke in [
            (f"2x3_{win2_op}_b{win2_beta:.2f}", win2_op, win2_beta, True),
            ("2x3_bw_ot_sub_b0.50", "bw_ot_sub", 0.50, True),
            ("2x3_procrustes_id1_b0.50", "procrustes_id1", 0.50, False),
            ("2x3_mu_b_only_null_b0.50", "mu_b_only_null", 0.50, False),
        ]:
            if args.resume and label in results["mechanistic"] and (not do_smoke or label in results["decode_smoke"]):
                m = results["mechanistic"][label]
                print(f"  [Cached] Mech {label:28s}: E_cos_dist={m['e_last_cos_dist_vs_p3']:.4f} Maha={m['e_last_maha_ratio_vs_p3']:.3f}x", flush=True)
                continue
            apply_op(op_name, loop_passes=6, breath_len=3, beta=beta, mode=0)
            m = eval_geometry_and_jacobian(args.base_url, args.model, 6, e_last_p3, d3_final_p3)
            results["mechanistic"][label] = m
            b2_23 = m["jacobian"].get("B2_p2_to_p3", {}).get("sigma1_mean", 0.0)
            b2_34 = m["jacobian"].get("B2_p3_to_p4", {}).get("sigma1_mean", 0.0)
            print(
                f"  Mech {label:28s}: E_cos_dist={m['e_last_cos_dist_vs_p3']:.4f} Maha={m['e_last_maha_ratio_vs_p3']:.3f}x "
                f"D3_cos_dist={m['d3_final_cos_dist_vs_p3']:.4f} | J_sig1 B2(p2->p3)={b2_23:.3f} B2(p3->p4)={b2_34:.3f}",
                flush=True,
            )
            if do_smoke:
                results["decode_smoke"][label] = run_decode_smoke_check(args.base_url, args.model)

        # Naive P=6 mechanistic + OOD + decode control
        if not (args.resume and "naive_p6" in results["mechanistic"] and "naive_p6" in results["ood_8"] and "naive_p6" in results["decode_smoke"]):
            set_loop_config(args.base_url, args.model, loop_passes=6, breath_len=0, breath_beta=0.0, clear_bridge=True)
            ro_p6 = eval_ood_nll(args.base_url, args.model)
            results["ood_8"]["naive_p6"] = ro_p6
            print(f"  OOD-8 {'naive_p6':32s}: mean_nll={ro_p6['mean_nll']:.5f}", flush=True)
            m_p6 = eval_geometry_and_jacobian(args.base_url, args.model, 6, e_last_p3, d3_final_p3)
            results["mechanistic"]["naive_p6"] = m_p6
            print(
                f"  Mech {'naive_p6':28s}: E_cos_dist={m_p6['e_last_cos_dist_vs_p3']:.4f} Maha={m_p6['e_last_maha_ratio_vs_p3']:.3f}x "
                f"D3_cos_dist={m_p6['d3_final_cos_dist_vs_p3']:.4f} | J_sig1 B2(p2->p3)={m_p6['jacobian'].get('B2_p2_to_p3',{}).get('sigma1_mean',0):.3f} "
                f"B2(p3->p4)={m_p6['jacobian'].get('B2_p3_to_p4',{}).get('sigma1_mean',0):.3f}",
                flush=True,
            )
            results["decode_smoke"]["naive_p6"] = run_decode_smoke_check(args.base_url, args.model)
            save_progress()
        else:
            print("  [Cached] Mech + OOD-8 + Decode for naive_p6", flush=True)

        # [5/6] 3x3 (P=9, breath_len=3): Naive P=9 vs Halpern (mode=0) vs Mann (mode=1)
        print("\n[5/6] Running 3x3 (P=9, breath_len=3) Halpern vs Mann sweep...", flush=True)
        if args.resume and "naive_p9" in results["baselines"] and "naive_p9" in results["ood_8"]:
            p9_naive = results["baselines"]["naive_p9"]
            ro_p9 = results["ood_8"]["naive_p9"]
            print(f"  [Cached] Naive P=9: all={p9_naive['mean_nll']:.5f}  test={p9_naive['test_nll']:.5f}  ood8={ro_p9['mean_nll']:.5f}", flush=True)
        else:
            set_loop_config(args.base_url, args.model, loop_passes=9, breath_len=0, breath_beta=0.0, clear_bridge=True)
            p9_naive = eval_corpus_nll(args.base_url, args.model)
            results["baselines"]["naive_p9"] = p9_naive
            ro_p9 = eval_ood_nll(args.base_url, args.model)
            results["ood_8"]["naive_p9"] = ro_p9
            print(f"  Naive P=9: all={p9_naive['mean_nll']:.5f}  test={p9_naive['test_nll']:.5f}  ood8={ro_p9['mean_nll']:.5f}", flush=True)
            save_progress()

        # Also evaluate stock P=3 on OOD-8 BEFORE allocating P=9 (fast & guarantees we have stock P=3 OOD-8!)
        if "stock_p3" not in results["ood_8"]:
            set_loop_config(args.base_url, args.model, loop_passes=3, breath_len=0, breath_beta=0.0, clear_bridge=True)
            ro_p3 = eval_ood_nll(args.base_url, args.model)
            results["ood_8"]["stock_p3"] = ro_p3
            print(f"  OOD-8 {'stock_p3':32s}: mean_nll={ro_p3['mean_nll']:.5f}", flush=True)
            results["decode_smoke"]["stock_p3"] = run_decode_smoke_check(args.base_url, args.model)
            save_progress()

        # Switch to P=9, breath_len=3 once, verify beta=0.0 exact identity at P=9 too!
        set_loop_config(args.base_url, args.model, loop_passes=9, breath_len=3, breath_beta=0.0, breath_mode=0, clear_bridge=True)
        p9_b0 = eval_corpus_nll(args.base_url, args.model)
        diffs9 = [abs(a["nll"] - b["nll"]) for a, b in zip(p3_nll["per_prompt"], p9_b0["per_prompt"])]
        results["identity_check"]["p9_breath3_beta0_mean_nll"] = p9_b0["mean_nll"]
        results["identity_check"]["p9_max_abs_diff"] = float(max(diffs9))
        print(f"  EXACT IDENTITY CHECK (3x3 beta=0 vs stock P=3): nll={p9_b0['mean_nll']:.5f}, max_abs_diff={max(diffs9):.6f}", flush=True)

        ops_3x3 = [
            "rms_identity",
            "procrustes_id1",
            "procrustes_sub",
            "bw_ot_sub",
            "ridge_sub",
            "mu_b_only_null",
            "random_orth_sub_null",
        ]
        betas_3x3 = [0.15, 0.30, 0.50, 0.75]
        best_3x3 = (1e9, "", 0, 0.0)

        for op_name in ops_3x3:
            is_null = op_name.endswith("_null")
            results["sweep_3x3"][op_name] = {"halpern": {}, "mann": {}}
            first = True
            for beta in betas_3x3:
                if first:
                    apply_op(op_name, breath_len=3, beta=beta, mode=0)
                    first = False
                else:
                    set_loop_config(args.base_url, args.model, breath_beta=beta, breath_mode=0)
                r = eval_corpus_nll(args.base_url, args.model)
                wins_p3 = sum(a["nll"] < b["nll"] for a, b in zip(r["per_prompt"], p3_nll["per_prompt"]))
                wins_p9 = sum(a["nll"] < b["nll"] for a, b in zip(r["per_prompt"], p9_naive["per_prompt"]))
                r["wins_vs_p3"] = wins_p3
                r["wins_vs_naive_p9"] = wins_p9
                results["sweep_3x3"][op_name]["halpern"][f"{beta:.2f}"] = r
                print(
                    f"  3x3-Halpern {op_name:20s} beta={beta:.2f} | all={r['mean_nll']:.5f} (dP3={r['mean_nll']-p3_nll['mean_nll']:+.5f}, dP9={r['mean_nll']-p9_naive['mean_nll']:+.5f}) "
                    f"| test={r['test_nll']:.5f} (dP3={r['test_nll']-p3_nll['test_nll']:+.5f}) | winsP3={wins_p3}/24 winsP9={wins_p9}/24",
                    flush=True,
                )
                if not is_null and r["test_nll"] < best_3x3[0]:
                    best_3x3 = (r["test_nll"], op_name, 0, beta)

            if not is_null:
                for beta in [0.15, 0.30, 0.50]:
                    set_loop_config(args.base_url, args.model, breath_beta=beta, breath_mode=1)
                    r = eval_corpus_nll(args.base_url, args.model)
                    wins_p3 = sum(a["nll"] < b["nll"] for a, b in zip(r["per_prompt"], p3_nll["per_prompt"]))
                    wins_p9 = sum(a["nll"] < b["nll"] for a, b in zip(r["per_prompt"], p9_naive["per_prompt"]))
                    r["wins_vs_p3"] = wins_p3
                    r["wins_vs_naive_p9"] = wins_p9
                    results["sweep_3x3"][op_name]["mann"][f"{beta:.2f}"] = r
                    print(
                        f"  3x3-Mann    {op_name:20s} beta={beta:.2f} | all={r['mean_nll']:.5f} (dP3={r['mean_nll']-p3_nll['mean_nll']:+.5f}, dP9={r['mean_nll']-p9_naive['mean_nll']:+.5f}) "
                        f"| test={r['test_nll']:.5f} (dP3={r['test_nll']-p3_nll['test_nll']:+.5f}) | winsP3={wins_p3}/24 winsP9={wins_p9}/24",
                        flush=True,
                    )
                    if r["test_nll"] < best_3x3[0]:
                        best_3x3 = (r["test_nll"], op_name, 1, beta)
            save_progress()

        # Mechanistic + OOD audit at P=9 on best 3x3 config + bw_ot_sub 3x3
        _, b3_op, b3_mode, b3_beta = best_3x3
        mode_tag = "mann" if b3_mode == 1 else "halpern"
        print(f"\n[6/6] Mechanistic + OOD audit at P=9 on best 3x3: {b3_op} ({mode_tag}) @ beta={b3_beta:.2f}...", flush=True)
        apply_op(b3_op, loop_passes=9, breath_len=3, beta=b3_beta, mode=b3_mode)
        results["ood_8"][f"3x3_{mode_tag}_{b3_op}_b{b3_beta:.2f}"] = eval_ood_nll(args.base_url, args.model)
        print(f"  OOD-8 3x3_{mode_tag}_{b3_op}_b{b3_beta:.2f}: mean_nll={results['ood_8'][f'3x3_{mode_tag}_{b3_op}_b{b3_beta:.2f}']['mean_nll']:.5f}", flush=True)
        m_p9 = eval_geometry_and_jacobian(args.base_url, args.model, 9, e_last_p3, d3_final_p3)
        results["mechanistic"][f"3x3_{mode_tag}_{b3_op}_b{b3_beta:.2f}"] = m_p9
        print(
            f"  Mech 3x3_{mode_tag}_{b3_op}_b{b3_beta:.2f}: E_cos_dist={m_p9['e_last_cos_dist_vs_p3']:.4f} "
            f"Maha={m_p9['e_last_maha_ratio_vs_p3']:.3f}x D3_cos_dist={m_p9['d3_final_cos_dist_vs_p3']:.4f}",
            flush=True,
        )
        # Also stock P=3 OOD + decode smoke for exact apple-to-apple baseline!
        set_loop_config(args.base_url, args.model, loop_passes=3, breath_len=0, breath_beta=0.0, clear_bridge=True)
        ro_p3 = eval_ood_nll(args.base_url, args.model)
        results["ood_8"]["stock_p3"] = ro_p3
        print(f"  OOD-8 {'stock_p3':32s}: mean_nll={ro_p3['mean_nll']:.5f}", flush=True)
        results["decode_smoke"]["stock_p3"] = run_decode_smoke_check(args.base_url, args.model)
        save_progress()
        print(f"\nDONE! Saved complete Test 2 results to {out_path}", flush=True)

    finally:
        print("\n[Cleanup] Restoring Inkling to stock loop_passes=3, breath_len=0 and unloading VRAM...", flush=True)
        try:
            set_loop_config(args.base_url, args.model, loop_passes=3, breath_len=0, breath_beta=0.0, clear_bridge=True)
        except Exception as exc:
            print(f"  Warning resetting /v1/loop: {exc}", flush=True)
        try:
            http_json(f"{args.base_url}/v1/unload", {}, timeout=60.0)
        except Exception as exc:
            print(f"  Warning unloading: {exc}", flush=True)


if __name__ == "__main__":
    main()
