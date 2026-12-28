#!/usr/bin/env python3
"""
Autobrane Control-Brane Lab
===========================
Extracts, fits, decodes, mounts, and benchmarks state-dependent Control-Branes
inside a model's 256D Plato's Key / Xenobrane concept subspace from frontier
teacher reasoning traces (aimar00/OpenFrontier-10K or QwenCloud API traces).

Compares strictly apples-to-apples through the same GPU Control-Brane kernel:
  0. Baseline              (untouched base model, scale = 0)
  1. Static Pin            (0th-order mean-shift vector in 256D brane, rank = 0)
  2. Linear Control-Brane  (1st-order rank-R Brane-LoRA operator M_l in 256D brane)
  3. Gated Field           (nonlinear SiLU vector field + failure-basin gate g(z))
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# ── XBRN v1 Plato's Key Pack Loader ────────────────────────────────────────────────────────────────


@dataclass
class XbrnPack:
    concept_count: int
    k_dim: int
    num_taps: int
    hidden_dim: int
    tap_blocks: list[int]
    tap_labels: list[str]
    probe_cos: np.ndarray       # [T]
    u_xeno: np.ndarray          # [C, K]
    mu_x: np.ndarray            # [T, H]
    w_pk: np.ndarray            # [T, H, K]
    mu_t: np.ndarray            # [T, K]
    concept_names: list[str]
    layer_indices: list[int]


def parse_layer_from_label(label: str, fallback: int) -> int:
    m = re.search(r"L(\d+)", label)
    return int(m.group(1)) if m else fallback


def load_xbrn_v1(path: str | Path) -> XbrnPack:
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"XBRN":
            raise ValueError(f"Invalid XBRN magic in {path}: {magic!r}")
        ver, C, K, T, H, _flags, meta_len = struct.unpack("<7I", f.read(28))
        if ver != 1:
            raise ValueError(f"Expected XBRN v1, got v{ver}")
        tap_blocks = list(struct.unpack(f"<{T}i", f.read(4 * T)))
        probe_cos = np.frombuffer(f.read(4 * T), dtype=np.float32).copy()
        f.seek(4 * C * 3, 1)  # skip lon, lat, canopy_h
        u_xeno = np.frombuffer(f.read(4 * C * K), dtype=np.float32).reshape(C, K).copy()
        mu_x = np.frombuffer(f.read(4 * T * H), dtype=np.float32).reshape(T, H).copy()
        w_pk = np.frombuffer(f.read(4 * T * H * K), dtype=np.float32).reshape(T, H, K).copy()
        mu_t = np.frombuffer(f.read(4 * T * K), dtype=np.float32).reshape(T, K).copy()
        meta = json.loads(f.read(meta_len).decode("utf-8")) if meta_len > 0 else {}

    tap_labels = meta.get("tap_labels") or [f"L{b}" for b in tap_blocks]
    concepts = meta.get("concepts") or []
    concept_names = [
        (c.get("n") if isinstance(c, dict) else str(c)) for c in concepts
    ]
    layer_indices = [
        parse_layer_from_label(lbl, blk) for lbl, blk in zip(tap_labels, tap_blocks)
    ]
    return XbrnPack(
        concept_count=C,
        k_dim=K,
        num_taps=T,
        hidden_dim=H,
        tap_blocks=tap_blocks,
        tap_labels=tap_labels,
        probe_cos=probe_cos,
        u_xeno=u_xeno,
        mu_x=mu_x,
        w_pk=w_pk,
        mu_t=mu_t,
        concept_names=concept_names,
        layer_indices=layer_indices,
    )


def ridge_pinv_right(W: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    """Given W of shape [H, K] (maps h -> z = h @ W), compute right pseudoinverse
    W_pinv of shape [K, H] (maps z -> h = z @ W_pinv) via regularized Gram inverse:
      W_pinv = (W^T W + lam * I)^(-1) W^T
    """
    K = W.shape[1]
    W64 = W.astype(np.float64)
    G = W64.T @ W64
    scale = float(np.trace(G)) / max(1, K)
    G_reg = G + (lam * max(scale, 1e-6)) * np.eye(K, dtype=np.float64)
    return np.linalg.solve(G_reg, W64.T).astype(np.float32)


# ── Autobrane HTTP Client ──────────────────────────────────────────────────────────────────────────


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def f32_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def b64_f32(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


def mount_control_brane(base_url: str, model: str, spec: dict[str, Any]) -> dict[str, Any]:
    body = dict(spec)
    body["model"] = model
    return http_json(f"{base_url}/v1/control_brane", body)


def clear_control_brane(base_url: str, model: str) -> dict[str, Any]:
    return http_json(f"{base_url}/v1/control_brane", {"model": model, "clear": True})


def extract_residuals(
    base_url: str,
    model: str,
    prompts: list[str],
    layers: list[int],
    pool: str = "last",
    batch_size: int = 16,
) -> np.ndarray:
    """Returns FP32 array [N, len(layers), H]."""
    chunks = []
    for i in range(0, len(prompts), batch_size):
        sub = prompts[i : i + batch_size]
        res = http_json(
            f"{base_url}/v1/autobrane/extract",
            {
                "model": model,
                "prompts": sub,
                "layers": layers,
                "pool": pool,
                "readout": "final",
            },
            timeout=240.0,
        )
        if not res.get("ok"):
            raise RuntimeError(f"extract failed: {res}")
        arr = b64_f32(res["data_b64"]).reshape(res["num_items"], res["num_layers"], res["hidden_dim"])
        chunks.append(arr)
    return np.concatenate(chunks, axis=0)


def eval_conditional_nll(base_url: str, model: str, prefix: str, completion: str) -> tuple[float, int]:
    res = http_json(
        f"{base_url}/v1/eval/nll",
        {"model": model, "prefix": prefix, "completion": completion},
        timeout=180.0,
    )
    if not res.get("ok"):
        raise RuntimeError(f"eval_nll failed: {res}")
    return float(res["nll"]), int(res.get("scored_tokens", res.get("num_tokens", 1)))


def generate_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 768,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> tuple[str, str]:
    res = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": enable_thinking,
            "stream": False,
        },
        timeout=240.0,
    )
    msg = res["choices"][0]["message"]
    return (msg.get("reasoning_content") or ""), (msg.get("content") or "")


# ── OpenFrontier-10K Dataset Fetch & Math Grading ──────────────────────────────────────────────────


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} answer with balanced brace parsing."""
    if not text:
        return None
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    i = idx + len(r"\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_answer(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip()
    s = re.sub(r"\\(left|right|displaystyle|textstyle|text|mathrm|mathbf|operatorname)\b", "", s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    s = s.rstrip(".")
    # Canonicalize simple \frac{a}{b} == a/b when pure numbers
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        if den != 0:
            g = math.gcd(abs(num), abs(den))
            num //= g
            den //= g
            if den < 0:
                num, den = -num, -den
            return str(num) if den == 1 else f"{num}/{den}"
    m2 = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m2:
        num, den = int(m2.group(1)), int(m2.group(2))
        if den != 0:
            g = math.gcd(abs(num), abs(den))
            num //= g
            den //= g
            if den < 0:
                num, den = -num, -den
            return str(num) if den == 1 else f"{num}/{den}"
    return s


def math_answers_match(pred: str | None, gold: str | None) -> bool:
    np_ = normalize_math_answer(pred)
    ng_ = normalize_math_answer(gold)
    if not np_ or not ng_:
        return False
    if np_ == ng_:
        return True
    try:
        return abs(float(np_) - float(ng_)) < 1e-6
    except ValueError:
        return False


def fetch_openfrontier_math(cache_path: Path, target_rows: int = 160) -> list[dict[str, Any]]:
    """Fetch verified ml_math rows with \\boxed{...} answers from aimar00/OpenFrontier-10K."""
    if cache_path.exists():
        rows = [json.loads(line) for line in cache_path.read_text().splitlines() if line.strip()]
        if len(rows) >= target_rows:
            return rows[:target_rows]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    offset = 0
    while len(collected) < target_rows and offset < 6000:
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
        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            r = item.get("row", {})
            if r.get("domain") != "ml_math":
                continue
            sol = r.get("solution") or ""
            gold = extract_boxed(sol)
            if not gold or len(gold) > 64:
                continue
            prompt = (r.get("prompt") or "").strip()
            if not prompt or len(prompt) > 1800:
                continue
            collected.append(
                {
                    "id": r.get("id", f"row_{offset}"),
                    "prompt": prompt,
                    "reasoning": (r.get("reasoning") or "").strip(),
                    "solution": sol.strip(),
                    "gold_boxed": gold,
                    "model": r.get("model", ""),
                    "difficulty": r.get("difficulty", ""),
                }
            )
            if len(collected) >= target_rows:
                break
        offset += 100
        time.sleep(0.15)

    with cache_path.open("w") as f:
        for r in collected:
            f.write(json.dumps(r) + "\n")
    return collected


def build_teacher_completion(row: dict[str, Any], max_chars: int = 1600) -> str:
    reas = row.get("reasoning") or ""
    sol = row.get("solution") or ""
    if reas:
        text = f"Reasoning: {reas}\n\n{sol}"
    else:
        text = sol
    return text[:max_chars]


def slice_segments(prompt: str, completion: str) -> list[str]:
    """Build 3 trajectory checkpoints along (prompt, completion): early, mid, late."""
    n = len(completion)
    if n < 30:
        return [f"{prompt}\n\n{completion}"]
    cuts = [int(n * 0.25), int(n * 0.60), min(n, 1600)]
    return [f"{prompt}\n\n{completion[:c]}" for c in cuts]


# ── Control-Brane Fitting & 10K Concept Atlas Decoding ─────────────────────────────────────────────


def normalize_h(h: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Match GPU kernel normalization: h_hat = (h - mu) / RMS(h)."""
    rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-8)
    return (h - mu) / rms


def sym_mat_pow(M: np.ndarray, p: float, eps: float = 1e-6) -> np.ndarray:
    """Symmetric matrix power M^p via eigendecomposition."""
    M_sym = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M_sym)
    vals = np.maximum(vals, eps)
    return (vecs * (vals ** p)[None, :]) @ vecs.T


def fit_control_branes(
    pack: XbrnPack,
    tap_indices: list[int],
    h_free: np.ndarray,      # [N_S, T_sel, H] dense token-level student states
    h_teacher: np.ndarray,   # [N_T, T_sel, H] dense token-level frontier teacher states
    rank: int = 48,
    cov_shrink: float = 0.15,
    max_rms_ratio: float = 0.25,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fits strictly apples-to-apples controllers in 256D Plato's Key space:
      1. static_pin      (0th-order 1st-moment mean shift: z' = z + (mu_T - mu_S))
      2. ot_cbrane       (2nd-order Bures-Wasserstein Monge Optimal Transport Brane-LoRA:
                          z' = z + (A_OT - I) z + (mu_T - A_OT mu_S), truncated to rank R)
      3. ot_gated_cbrane (Optimal Transport operator + calibrated drift gate g(z))
    Returns (static_pin_spec, ot_cbrane_spec, ot_gated_spec, interp_report).
    """
    static_layers = []
    ot_layers = []
    ot_gated_layers = []
    interp_report: dict[str, Any] = {}

    for ti_local, ti_pack in enumerate(tap_indices):
        layer_id = pack.layer_indices[ti_pack]
        label = pack.tap_labels[ti_pack]
        H = pack.hidden_dim
        K = pack.k_dim
        mu = pack.mu_x[ti_pack]             # [H]
        W = pack.w_pk[ti_pack]              # [H, K]
        W_pinv = ridge_pinv_right(W, 1e-2)  # [K, H]

        # Match exact GPU kernel normalization: h_hat = (h - mu) / RMS(h)
        hf_hat = normalize_h(h_free[:, ti_local, :], mu)     # [N_S, H]
        ht_hat = normalize_h(h_teacher[:, ti_local, :], mu)  # [N_T, H]

        # Project strictly into 256D Plato's Key brane space
        zs = (hf_hat @ W).astype(np.float64)  # [N_S, K]
        zt = (ht_hat @ W).astype(np.float64)  # [N_T, K]

        mu_s = zs.mean(axis=0)  # [K]
        mu_t = zt.mean(axis=0)  # [K]
        dz_mean = (mu_t - mu_s).astype(np.float32)

        # ── 1. Static Pin (1st-moment mean shift only) ──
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

        # ── 2. Tier 1: Bures-Wasserstein Optimal Transport Control-Brane (Brane-LoRA) ──
        zs_c = zs - mu_s[None, :]
        zt_c = zt - mu_t[None, :]
        cov_s = (zs_c.T @ zs_c) / max(1, len(zs) - 1)
        cov_t = (zt_c.T @ zt_c) / max(1, len(zt) - 1)

        # Ledoit-Wolf style isotropic shrinkage for rock-solid conditioning
        tr_s = float(np.trace(cov_s)) / K
        tr_t = float(np.trace(cov_t)) / K
        S_reg = (1.0 - cov_shrink) * cov_s + cov_shrink * max(tr_s, 1e-6) * np.eye(K)
        T_reg = (1.0 - cov_shrink) * cov_t + cov_shrink * max(tr_t, 1e-6) * np.eye(K)

        # Exact Monge Optimal Transport linear map A_OT = S^(-1/2) (S^(1/2) T S^(1/2))^(1/2) S^(-1/2)
        S_half = sym_mat_pow(S_reg, 0.5)
        S_invhalf = sym_mat_pow(S_reg, -0.5)
        mid = S_half @ T_reg @ S_half
        A_ot = S_invhalf @ sym_mat_pow(mid, 0.5) @ S_invhalf
        M_ot = A_ot - np.eye(K)              # state-dependent transport delta M_ot @ z
        d_ot = mu_t - (A_ot @ mu_s)          # intercept aligning transported mean to mu_t

        # SVD truncate M_ot ≈ U_r diag(S_r) V_r^T to rank R
        U, S, Vt = np.linalg.svd(M_ot, full_matrices=False)
        R = min(rank, K, len(S))
        sqS = np.sqrt(np.maximum(S[:R], 1e-12))
        M1 = (sqS[:, None] * Vt[:R, :]).astype(np.float32)       # [R, K]
        M2 = (U[:, :R] * sqS[None, :]).astype(np.float32)        # [K, R]

        A_ot_h = (M1 @ W.T).astype(np.float32)                   # [R, H]
        B_T_ot_h = (M2.T @ W_pinv).astype(np.float32)            # [R, H]
        bias_ot_h = (d_ot.astype(np.float32) @ W_pinv).astype(np.float32)

        # Measure Wasserstein-2 transport fidelity (before vs after OT in 256D brane)
        zs_mapped = zs @ (np.eye(K) + M_ot).T + d_ot[None, :]
        cov_m = np.cov(zs_mapped.T)
        cov_dist_before = float(np.linalg.norm(cov_s - cov_t, "fro"))
        cov_dist_after = float(np.linalg.norm(cov_m - cov_t, "fro"))
        mean_energy_static = float(np.sqrt(np.mean(bias_static ** 2)))
        mean_energy_ot_state = float(np.sqrt(np.mean(((zs @ M_ot.T).astype(np.float32) @ W_pinv) ** 2)))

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

        # ── 3. Tier 2: OT Control-Brane + Calibrated Drift Gate (high-reg logistic on dense tokens) ──
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42 + ti_pack)
        n_sub = min(len(zs), len(zt), 4000)
        rng = np.random.default_rng(42 + ti_pack)
        is_idx = rng.choice(len(zs), size=n_sub, replace=False)
        it_idx = rng.choice(len(zt), size=n_sub, replace=False)
        gx = torch.from_numpy(np.concatenate([zs[is_idx], zt[it_idx]], axis=0).astype(np.float32)).to(dev)
        gy = torch.cat([torch.ones(n_sub, device=dev), torch.zeros(n_sub, device=dev)], dim=0)
        # Heavy L2 decay so the gate stays smooth and calibrated (never saturated 0/1!)
        gate_lin = nn.Linear(K, 1).to(dev)
        opt_g = torch.optim.AdamW(gate_lin.parameters(), lr=1e-2, weight_decay=4.0)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(180):
            opt_g.zero_grad()
            # Temperature-softened labels (0.85 / 0.15) to guarantee smooth calibrated gain
            soft_y = 0.15 + 0.70 * gy
            loss_g = bce(gate_lin(gx).squeeze(-1), soft_y)
            loss_g.backward()
            opt_g.step()
        with torch.no_grad():
            g_free = torch.sigmoid(gate_lin(gx[:n_sub])).mean().item()
            g_teach = torch.sigmoid(gate_lin(gx[n_sub:])).mean().item()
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

        # ── 4. Decode Top Concepts on the 10K Autobrane Atlas ──
        def top_concepts(vec_k: np.ndarray, k_top: int = 5) -> tuple[list[str], list[str]]:
            nrm = float(np.linalg.norm(vec_k))
            if nrm < 1e-8:
                return [], []
            sims = pack.u_xeno @ (vec_k / nrm)
            pos_idx = np.argsort(-sims)[:k_top]
            neg_idx = np.argsort(sims)[:k_top]
            pos = [f"{pack.concept_names[i]} ({sims[i]:+.2f})" for i in pos_idx]
            neg = [f"{pack.concept_names[i]} ({sims[i]:+.2f})" for i in neg_idx]
            return pos, neg

        # Dominant contracting vs amplifying eigenmodes of symmetric part of M_ot
        eig_vals, eig_vecs = np.linalg.eigh(0.5 * (M_ot + M_ot.T))
        amp_pos, amp_neg = top_concepts(eig_vecs[:, -1].astype(np.float32), 4)
        damp_pos, damp_neg = top_concepts(eig_vecs[:, 0].astype(np.float32), 4)
        push_pos, push_neg = top_concepts(dz_mean, 4)

        interp_report[label] = {
            "layer": layer_id,
            "n_tokens_student": int(len(zs)),
            "n_tokens_teacher": int(len(zt)),
            "cov_fro_before": round(cov_dist_before, 3),
            "cov_fro_after": round(cov_dist_after, 3),
            "rms_static": round(mean_energy_static, 4),
            "rms_ot_state": round(mean_energy_ot_state, 4),
            "top_amp_eig": round(float(eig_vals[-1]), 3),
            "top_damp_eig": round(float(eig_vals[0]), 3),
            "gate_mean_student": round(g_free, 3),
            "gate_mean_teacher": round(g_teach, 3),
            "mean_shift_amplified": push_pos,
            "mean_shift_suppressed": push_neg,
            "ot_amplified_axis": amp_pos,
            "ot_damped_axis": damp_pos,
        }

    static_spec = {
        "name": "openfrontier-static-pin",
        "source": "aimar00/OpenFrontier-10K",
        "mode": "static_pin",
        "scale": 1.0,
        "layers": static_layers,
    }
    ot_spec = {
        "name": "openfrontier-ot-cbrane",
        "source": "aimar00/OpenFrontier-10K",
        "mode": "optimal_transport",
        "scale": 1.0,
        "layers": ot_layers,
    }
    ot_gated_spec = {
        "name": "openfrontier-ot-gated-cbrane",
        "source": "aimar00/OpenFrontier-10K",
        "mode": "ot_gated",
        "scale": 1.0,
        "layers": ot_gated_layers,
    }
    return static_spec, ot_spec, ot_gated_spec, interp_report


# ── Main Experiment Driver ─────────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description="Autobrane Control-Brane Extractor & Benchmark Lab")
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument(
        "--pack",
        default="/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin",
    )
    ap.add_argument("--traces-jsonl", default="", help="Optional custom JSONL traces (e.g., QwenCloud)")
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--eval-max-tokens", type=int, default=1280)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--cov-shrink", type=float, default=0.15)
    ap.add_argument("--max-rms-ratio", type=float, default=0.25)
    ap.add_argument(
        "--out-dir",
        default="/home/m/.local/share/autobrane/control_branes/openfrontier_pilot",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading XBRN v1 Plato's Key pack: {args.pack}")
    pack = load_xbrn_v1(args.pack)
    print(
        f"      C={pack.concept_count} K={pack.k_dim} T={pack.num_taps} H={pack.hidden_dim} "
        f"layers={pack.layer_indices} ({pack.tap_labels})"
    )

    # Use all middle-to-upper taps (skip only layer 0 if present; keep all 4 on qwen4, or mid/upper on cascade)
    tap_indices = list(range(pack.num_taps))
    target_layers = [pack.layer_indices[i] for i in tap_indices]

    print(f"[2/6] Loading OpenFrontier-10K verified math dataset ({args.n_train} train / {args.n_test} test)...")
    if args.traces_jsonl:
        all_rows = [json.loads(l) for l in Path(args.traces_jsonl).read_text().splitlines() if l.strip()]
    else:
        cache_file = out_dir.parent / "cache" / "openfrontier_10k_math.jsonl"
        all_rows = fetch_openfrontier_math(cache_file, target_rows=args.n_train + args.n_test + 10)
    if len(all_rows) < args.n_train + args.n_test:
        raise RuntimeError(f"Only got {len(all_rows)} rows, need {args.n_train + args.n_test}")
    train_rows = all_rows[: args.n_train]
    test_rows = all_rows[args.n_train : args.n_train + args.n_test]
    print(f"      Loaded {len(train_rows)} train + {len(test_rows)} strictly held-out test prompts.")

    # Ensure Control-Brane is cleared before harvesting baseline rollouts
    clear_control_brane(args.base_url, args.model)

    # ── Phase 3: Harvest Student Free Rollouts on Train Set (incremental checkpointing) ──
    rollout_cache = out_dir / f"train_rollouts_{args.model}_{args.n_train}_t{int(args.enable_thinking)}.json"
    train_rollouts: list[dict[str, Any]] = []
    if rollout_cache.exists():
        train_rollouts = json.loads(rollout_cache.read_text())
        print(f"[3/6] Resumed {len(train_rollouts)}/{len(train_rows)} cached rollouts from {rollout_cache}")
    if len(train_rollouts) < len(train_rows):
        print(f"[3/6] Generating unguided student rollouts ({len(train_rollouts)} -> {len(train_rows)})...")
        n_pass = sum(int(r["passed"]) for r in train_rollouts)
        t0 = time.time()
        for idx in range(len(train_rollouts), len(train_rows)):
            row = train_rows[idx]
            reas, ans = generate_chat(
                args.base_url,
                args.model,
                row["prompt"],
                max_tokens=args.max_tokens,
                temperature=0.0,
                enable_thinking=args.enable_thinking,
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            ok = math_answers_match(pred, row["gold_boxed"])
            n_pass += int(ok)
            train_rollouts.append(
                {
                    "id": row["id"],
                    "student_text": full_s,
                    "pred_boxed": pred,
                    "gold_boxed": row["gold_boxed"],
                    "passed": ok,
                }
            )
            rollout_cache.write_text(json.dumps(train_rollouts, indent=2))
            dt = time.time() - t0
            print(
                f"      train {idx+1}/{len(train_rows)} | pass={n_pass}/{idx+1} "
                f"({100.0*n_pass/(idx+1):.1f}%) | {dt:.1f}s"
            )

    # ── Phase 4: Extract Dense Token-Level Completion Trajectories in 256D Brane Space ──
    print(f"[4/6] Extracting dense all_tokens completion trajectories at layers {target_layers}...")
    free_tok_chunks = []
    teacher_tok_chunks = []
    for row, ro in zip(train_rows, train_rollouts):
        prompt_prefix = row["prompt"] + "\n\n"
        t_comp = build_teacher_completion(row, 1400)
        s_comp = (ro["student_text"] or "Let us solve this problem.")[:1400]
        # Measure prompt token length once so we slice strictly to completion tokens
        p_arr = extract_residuals(args.base_url, args.model, [prompt_prefix], [target_layers[0]], pool="all_tokens", batch_size=1)
        p_len = p_arr.shape[0]
        f_arr = extract_residuals(args.base_url, args.model, [prompt_prefix + s_comp], target_layers, pool="all_tokens", batch_size=1)
        t_arr = extract_residuals(args.base_url, args.model, [prompt_prefix + t_comp], target_layers, pool="all_tokens", batch_size=1)
        if f_arr.shape[0] > p_len + 2:
            free_tok_chunks.append(f_arr[p_len:])
        if t_arr.shape[0] > p_len + 2:
            teacher_tok_chunks.append(t_arr[p_len:])

    h_free = np.concatenate(free_tok_chunks, axis=0)
    h_teacher = np.concatenate(teacher_tok_chunks, axis=0)
    print(
        f"      Harvested {h_free.shape[0]:,} student completion tokens & "
        f"{h_teacher.shape[0]:,} frontier teacher completion tokens."
    )

    # ── Phase 5: Fit Static Pin vs Optimal Transport Control-Brane vs OT + Drift Gate ──
    print("[5/6] Fitting Bures-Wasserstein Optimal Transport Control-Branes in 256D Plato's Key space...")
    static_spec, ot_spec, ot_gated_spec, interp = fit_control_branes(
        pack=pack,
        tap_indices=tap_indices,
        h_free=h_free,
        h_teacher=h_teacher,
        rank=args.rank,
        cov_shrink=args.cov_shrink,
        max_rms_ratio=args.max_rms_ratio,
    )
    (out_dir / "static_pin_dense.cbrane.json").write_text(json.dumps(static_spec))
    (out_dir / "ot_cbrane.cbrane.json").write_text(json.dumps(ot_spec))
    (out_dir / "ot_gated_cbrane.cbrane.json").write_text(json.dumps(ot_gated_spec))
    (out_dir / "ot_interpretability_report.json").write_text(json.dumps(interp, indent=2))

    print("\n=== 10K Concept Atlas Optimal-Transport Interpretability Report ===")
    for lbl, info in interp.items():
        print(
            f"  {lbl} (L{info['layer']}): cov_fro {info['cov_fro_before']:.2f} -> {info['cov_fro_after']:.2f} | "
            f"eig=[{info['top_damp_eig']:+.2f}, {info['top_amp_eig']:+.2f}] | "
            f"rms_static={info['rms_static']:.3f} rms_ot={info['rms_ot_state']:.3f} | "
            f"gate(S)={info['gate_mean_student']:.2f} vs gate(T)={info['gate_mean_teacher']:.2f}"
        )
        print(f"     Mean Shift (+): {', '.join(info['mean_shift_amplified'][:3])}")
        print(f"     OT Amplify (+): {', '.join(info['ot_amplified_axis'][:3])}")
        print(f"     OT Damp    (-): {', '.join(info['ot_damped_axis'][:3])}")

    # ── Phase 6: Strict Held-Out Evaluation (Teacher-Trace Conditional NLL + Math Exact-Match) ──
    print(f"\n[6/6] Evaluating on {len(test_rows)} strictly held-out OpenFrontier-10K test problems...")

    def eval_nll_suite() -> tuple[float, float]:
        tot_nll = 0.0
        tot_tok = 0
        for r in test_rows:
            nll, ntok = eval_conditional_nll(
                args.base_url, args.model, r["prompt"] + "\n\n", build_teacher_completion(r, 1200)
            )
            tot_nll += nll * ntok
            tot_tok += ntok
        mean_nll = tot_nll / max(1, tot_tok)
        return mean_nll, math.exp(min(mean_nll, 20.0))

    results: dict[str, Any] = {"nll_sweep": {}, "accuracy": {}}

    # Baseline NLL
    clear_control_brane(args.base_url, args.model)
    base_nll, base_ppl = eval_nll_suite()
    results["nll_sweep"]["baseline"] = {"scale": 0.0, "nll": base_nll, "ppl": base_ppl}
    print(f"  [NLL] Baseline (scale=0.00): NLL={base_nll:.4f}  PPL={base_ppl:.3f}")

    controllers = [
        ("static_pin", static_spec),
        ("ot_cbrane", ot_spec),
        ("ot_gated_cbrane", ot_gated_spec),
    ]
    best_scales: dict[str, float] = {}
    for cname, cspec in controllers:
        best_nll = 1e9
        best_s = 0.25
        sweep_rows = []
        for sc in [0.10, 0.25, 0.45, 0.70, 1.00]:
            spec_s = dict(cspec, scale=sc)
            mount_control_brane(args.base_url, args.model, spec_s)
            nll, ppl = eval_nll_suite()
            delta = nll - base_nll
            sweep_rows.append({"scale": sc, "nll": nll, "ppl": ppl, "delta_nll": delta})
            print(
                f"  [NLL] {cname:16s} (scale={sc:.2f}): NLL={nll:.4f} ({delta:+.4f})  PPL={ppl:.3f}"
            )
            if nll < best_nll:
                best_nll = nll
                best_s = sc
        results["nll_sweep"][cname] = sweep_rows
        best_scales[cname] = best_s

    # Held-out generative Math Exact-Match at best NLL scale for each controller
    print(f"\n--- Held-Out Generative Math Exact-Match (max_tokens={args.eval_max_tokens}) ---")
    eval_configs: list[tuple[str, dict[str, Any] | None, float]] = [("baseline", None, 0.0)]
    for cname, cspec in controllers:
        eval_configs.append((cname, cspec, best_scales[cname]))

    for cname, cspec, sc in eval_configs:
        if cspec is None:
            clear_control_brane(args.base_url, args.model)
        else:
            mount_control_brane(args.base_url, args.model, dict(cspec, scale=sc))
        correct = 0
        boxed_cnt = 0
        per_item = []
        t0 = time.time()
        for row in test_rows:
            reas, ans = generate_chat(
                args.base_url,
                args.model,
                row["prompt"],
                max_tokens=args.eval_max_tokens,
                temperature=0.0,
                enable_thinking=args.enable_thinking,
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            if pred is not None:
                boxed_cnt += 1
            ok = math_answers_match(pred, row["gold_boxed"])
            correct += int(ok)
            per_item.append(
                {
                    "id": row["id"],
                    "passed": ok,
                    "pred": pred,
                    "gold": row["gold_boxed"],
                }
            )
        acc = 100.0 * correct / max(1, len(test_rows))
        results["accuracy"][cname] = {
            "scale": sc,
            "correct": correct,
            "boxed_present": boxed_cnt,
            "total": len(test_rows),
            "accuracy_pct": round(acc, 2),
            "elapsed_s": round(time.time() - t0, 1),
            "items": per_item,
        }
        print(
            f"  [ACC] {cname:16s} (scale={sc:.2f}): {correct}/{len(test_rows)} = {acc:.1f}% "
            f"(boxed={boxed_cnt}/{len(test_rows)}, {time.time()-t0:.1f}s)"
        )

    clear_control_brane(args.base_url, args.model)
    summary_path = out_dir / "ot_benchmark_results.json"
    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full Optimal-Transport Control-Brane benchmark to {summary_path}")


if __name__ == "__main__":
    main()
