#!/usr/bin/env python3
"""
Inkling-2-Mini Loop Instability Audit & Dynamic Circuit-Atom Compression Lab
=============================================================================
Phase 1 (Live via Autobrane HTTP API, sweeping loop_passes = 3, 4, 5):
  - Held-out NLL across 4 domains (math, code, logic, prose)
  - Full pass-to-pass trajectory extraction across all loop landmarks:
      B1 (v=6), B2[p] (v=12+12p), L17p(p) (v=17+12p), E[P-1] (L18), D3_final
  - Contraction ratios r_p = ||Δ_p|| / ||Δ_{p-1}||, oscillation cosines cos(Δ_p, Δ_{p-1}),
    3P-exit Mahalanobis drift, spectral effective rank (eRank), Block-A vs Block-B drift split
  - Pass-to-pass GPU-JVP Jacobian / Lyapunov contraction spectra (/v1/lens/jacobian)
  - Pass-to-pass Logit Lens entropy, KL-to-final, and top-1 flip rates (/v1/lens/logit)
  - Always restores loop_passes to its original value and unloads cleanly in `finally`.

Phase 2 (Offline GPU PyTorch on harvested Inkling transitions, prompt-disjoint train/test):
  - Subspace drift & Krasnoselskij/Mann damping simulation on real 4P/5P trajectories
  - Weight-Effect Compression ("Neural Circuits as Atoms") benchmark comparing:
      0. Zero / Identity
      1. Static Mean-Shift Pin
      2. Single Global Linear Control-Brane (rank 64)
      3. Single Global Nonlinear SiLU Control-Brane (rank 64)
      4. Sparse Cross-Visit Transcoder (512 scalar atoms, top-16)
      5. Routed Dynamic Circuit-Atom Bank (16 rank-16 gated SiLU operator atoms, top-4)
  - Domain specialization audit (router MI / purity) & 1..8-step Euler ODE stability vs real 4P/5P.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Curated 4-Domain Prompt Suite (18 Train / 6 Held-Out Test for Phase 2) ─────────────────────────

PROMPTS: list[dict[str, Any]] = [
    # ── MATH (6: 4 train, 2 test) ──
    {
        "id": "math_01", "domain": "math", "split": "train", "probe": True,
        "text": (
            "Problem: Compute the exact remainder when 7^100 is divided by 13.\n"
            "Solution: By Fermat's Little Theorem, since 13 is prime and gcd(7, 13) = 1, "
            "we have 7^12 = 1 (mod 13). Dividing 100 by 12 gives 100 = 8 * 12 + 4, so "
            "7^100 = (7^12)^8 * 7^4 = 7^4 (mod 13). Now 7^2 = 49 = 3 * 13 + 10 = 10 = -3 (mod 13), "
            "hence 7^4 = (-3)^2 = 9 (mod 13). Therefore the remainder is 9."
        ),
    },
    {
        "id": "math_02", "domain": "math", "split": "train", "probe": False,
        "text": (
            "Problem: Find all real x satisfying x^2 - 5x + 6 = 0 and verify their sum and product.\n"
            "Solution: Factoring the quadratic gives (x - 2)(x - 3) = 0, so x = 2 or x = 3. "
            "Check: 2 + 3 = 5 (matching -b/a = 5) and 2 * 3 = 6 (matching c/a = 6). "
            "Substituting x = 2 gives 4 - 10 + 6 = 0, and x = 3 gives 9 - 15 + 6 = 0."
        ),
    },
    {
        "id": "math_03", "domain": "math", "split": "train", "probe": False,
        "text": (
            "Theorem: There are infinitely many primes congruent to 3 modulo 4.\n"
            "Proof: Suppose only finitely many exist: p_1, p_2, ..., p_k (with p_1 = 3). "
            "Form N = 4 * p_2 * ... * p_k + 3. Then N = 3 (mod 4) and N > 1. "
            "Every prime factor of N is odd; if all were 1 (mod 4), their product N would be 1 (mod 4), "
            "contradiction. Thus some prime q | N satisfies q = 3 (mod 4). Since N = 3 (mod p_i) for i >= 2 "
            "and 3 does not divide 4 * p_2 * ... * p_k, q cannot equal any p_i. Contradiction."
        ),
    },
    {
        "id": "math_04", "domain": "math", "split": "train", "probe": False,
        "text": (
            "Problem: Evaluate the sum S = 1 + 2 + 4 + 8 + ... + 512.\n"
            "Solution: This is a geometric series with first term a = 1, ratio r = 2, and 10 terms "
            "(since 512 = 2^9). Using S = a(r^n - 1)/(r - 1), we obtain S = (2^10 - 1)/(2 - 1) = 1024 - 1 = 1023."
        ),
    },
    {
        "id": "math_05", "domain": "math", "split": "test", "probe": False,
        "text": (
            "Problem: A train travels 180 km at 60 km/h and returns the same 180 km at 90 km/h. "
            "What is its average speed for the entire round trip?\n"
            "Solution: Outbound time is 180 / 60 = 3 hours. Return time is 180 / 90 = 2 hours. "
            "Total distance is 360 km and total time is 3 + 2 = 5 hours. "
            "Thus the average speed is 360 / 5 = 72 km/h (the harmonic mean, not 75 km/h)."
        ),
    },
    {
        "id": "math_06", "domain": "math", "split": "test", "probe": False,
        "text": (
            "Problem: Compute the determinant of the 2x2 matrix [[4, 7], [2, 5]] and its inverse.\n"
            "Solution: The determinant is det(A) = 4 * 5 - 7 * 2 = 20 - 14 = 6. "
            "Since det(A) = 6 != 0, the inverse is (1/6) * [[5, -7], [-2, 4]]. "
            "Check: (1/6) * [[4*5 - 7*2, -28 + 28], [10 - 10, -14 + 20]] = [[1, 0], [0, 1]]."
        ),
    },

    # ── CODE (6: 4 train, 2 test) ──
    {
        "id": "code_01", "domain": "code", "split": "train", "probe": True,
        "text": (
            "```python\n"
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = lo + (hi - lo) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
            "```\n"
            "Loop invariant: if target is in arr, its index lies within [lo, hi]."
        ),
    },
    {
        "id": "code_02", "domain": "code", "split": "train", "probe": False,
        "text": (
            "```cpp\n"
            "template <typename T, size_t N>\n"
            "class RingBuffer {\n"
            "  std::array<T, N> buf_{};\n"
            "  std::atomic<size_t> head_{0}, tail_{0};\n"
            "public:\n"
            "  bool push(const T& v) {\n"
            "    const size_t h = head_.load(std::memory_order_relaxed);\n"
            "    const size_t next = (h + 1) % N;\n"
            "    if (next == tail_.load(std::memory_order_acquire)) return false;\n"
            "    buf_[h] = v;\n"
            "    head_.store(next, std::memory_order_release);\n"
            "    return true;\n"
            "  }\n"
            "};\n"
            "```"
        ),
    },
    {
        "id": "code_03", "domain": "code", "split": "train", "probe": False,
        "text": (
            "```python\n"
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    intervals = sorted(intervals)\n"
            "    out = [intervals[0]]\n"
            "    for start, end in intervals[1:]:\n"
            "        prev_s, prev_e = out[-1]\n"
            "        if start <= prev_e:\n"
            "            out[-1] = (prev_s, max(prev_e, end))\n"
            "        else:\n"
            "            out.append((start, end))\n"
            "    return out\n"
            "```"
        ),
    },
    {
        "id": "code_04", "domain": "code", "split": "train", "probe": False,
        "text": (
            "```sql\n"
            "WITH monthly_sales AS (\n"
            "    SELECT department_id, DATE_TRUNC('month', order_date) AS m, SUM(amount) AS rev\n"
            "    FROM orders\n"
            "    WHERE status = 'completed'\n"
            "    GROUP BY 1, 2\n"
            ")\n"
            "SELECT department_id, m, rev,\n"
            "       LAG(rev) OVER (PARTITION BY department_id ORDER BY m) AS prev_rev\n"
            "FROM monthly_sales\n"
            "ORDER BY department_id, m;\n"
            "```"
        ),
    },
    {
        "id": "code_05", "domain": "code", "split": "test", "probe": False,
        "text": (
            "```python\n"
            "def topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    adj = [[] for _ in range(num_nodes)]\n"
            "    indeg = [0] * num_nodes\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    queue = [i for i in range(num_nodes) if indeg[i] == 0]\n"
            "    order = []\n"
            "    while queue:\n"
            "        u = queue.pop(0)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                queue.append(v)\n"
            "    return order if len(order) == num_nodes else []\n"
            "```"
        ),
    },
    {
        "id": "code_06", "domain": "code", "split": "test", "probe": False,
        "text": (
            "```rust\n"
            "fn longest_common_prefix<'a>(a: &'a str, b: &str) -> &'a str {\n"
            "    let len = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();\n"
            "    let mut end = len;\n"
            "    while end > 0 && !a.is_char_boundary(end) {\n"
            "        end -= 1;\n"
            "    }\n"
            "    &a[..end]\n"
            "}\n"
            "```"
        ),
    },

    # ── LOGIC / MULTI-HOP REASONING (6: 4 train, 2 test) ──
    {
        "id": "logic_01", "domain": "logic", "split": "train", "probe": True,
        "text": (
            "Premises: Every server in Rack B runs Linux. No machine running Linux uses the legacy "
            "NTFS driver. Node-14 is mounted in Rack B, and Node-14 hosts the billing database.\n"
            "Deduction: Since Node-14 is in Rack B, Node-14 runs Linux. Since no Linux machine uses "
            "the legacy NTFS driver, Node-14 does not use the legacy NTFS driver. Therefore, the host "
            "of the billing database does not use the legacy NTFS driver."
        ),
    },
    {
        "id": "logic_02", "domain": "logic", "split": "train", "probe": False,
        "text": (
            "Puzzle: Three boxes are labeled Apples, Oranges, and Mixed, and every label is wrong. "
            "You draw one fruit from the box labeled Mixed and it is an apple.\n"
            "Reasoning: Because the Mixed label is wrong, that box cannot be mixed; since it contains "
            "an apple, it must be Apples. The box labeled Oranges cannot be Oranges and cannot be Apples, "
            "so it must be Mixed. Therefore the box labeled Apples must contain Oranges."
        ),
    },
    {
        "id": "logic_03", "domain": "logic", "split": "train", "probe": False,
        "text": (
            "Constraint tracking: Alice sits to the immediate left of Bob. Carol sits opposite Alice "
            "at a 4-seat circular table. Dave takes the remaining seat.\n"
            "Deduction: Going clockwise from Alice, the seats are Alice, Bob, Carol, Dave. "
            "Thus Dave sits opposite Bob and to the immediate left of Alice."
        ),
    },
    {
        "id": "logic_04", "domain": "logic", "split": "train", "probe": False,
        "text": (
            "Counterfactual chain: If the valve had remained closed, pressure in chamber A would have "
            "exceeded 40 bar, tripping sensor S2. Sensor S2 did not trip, and sensor S2 was functioning "
            "normally throughout the test. By modus tollens, pressure stayed at or below 40 bar, so "
            "the valve must have opened before peak load."
        ),
    },
    {
        "id": "logic_05", "domain": "logic", "split": "test", "probe": False,
        "text": (
            "Multi-hop entity resolution: The composer who wrote the Brandenburg Concertos was born "
            "in Eisenach. The river that flows through Eisenach is the Horsel. Therefore, the birthplace "
            "of Johann Sebastian Bach lies along the Horsel river in Thuringia."
        ),
    },
    {
        "id": "logic_06", "domain": "logic", "split": "test", "probe": False,
        "text": (
            "Game theory check: In a two-player finite normal-form game, strategy A strictly dominates "
            "strategy B for Player 1 whenever u1(A, s2) > u1(B, s2) for every pure strategy s2 of Player 2. "
            "Because a strictly dominated strategy can never be a best response to any belief, it receives "
            "zero probability in every Nash equilibrium."
        ),
    },

    # ── PROSE / GENERAL CONTROL (6: 4 train, 2 test) ──
    {
        "id": "prose_01", "domain": "prose", "split": "train", "probe": True,
        "text": (
            "In early modern Europe, coastal trading cities relied on seasonal wind patterns and "
            "double-entry ledgers to coordinate grain, timber, and spice shipments across the North "
            "Sea and the Mediterranean. Harbor masters recorded tonnage, crew manifests, and customs "
            "duties in parchment registers that now serve historians as quantitative economic archives."
        ),
    },
    {
        "id": "prose_02", "domain": "prose", "split": "train", "probe": False,
        "text": (
            "Hippocampal replay occurs predominantly during slow-wave sleep, when sharp-wave ripples "
            "reactivate compressed sequences of place-cell firings from recent waking exploration. "
            "Systems consolidation theories propose that this dialogue gradually transfers fragile "
            "episodic traces into distributed neocortical networks."
        ),
    },
    {
        "id": "prose_03", "domain": "prose", "split": "train", "probe": False,
        "text": (
            "Rain tapped steadily against the greenhouse roof while condensation collected along "
            "the iron ribs and dripped onto trays of rosemary cuttings. Outside, the gravel path "
            "darkened to slate grey under low October clouds."
        ),
    },
    {
        "id": "prose_04", "domain": "prose", "split": "train", "probe": False,
        "text": (
            "Thermohaline circulation redistributes heat across ocean basins because cold, saline "
            "surface water at high latitudes becomes dense enough to sink into the abyssal interior. "
            "Over centuries, deep currents travel southward before gradually upwelling and returning "
            "toward the poles near the surface."
        ),
    },
    {
        "id": "prose_05", "domain": "prose", "split": "test", "probe": False,
        "text": (
            "Violin makers select spruce for the soundboard because its high stiffness-to-weight "
            "ratio transmits vibrations efficiently along the grain, whereas denser maple forms "
            "the back, ribs, and neck to provide structural stability and acoustic reflection."
        ),
    },
    {
        "id": "prose_06", "domain": "prose", "split": "test", "probe": False,
        "text": (
            "When a suspension bridge spans a wide strait, engineers tune the deck profile and "
            "damping cables to avoid aeroelastic flutter, ensuring that periodic vortex shedding "
            "from crosswinds never resonates with the structure's natural torsional frequency."
        ),
    },
]


# ── Autobrane HTTP Helpers ─────────────────────────────────────────────────────────────────────────


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def b64_f32(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


def inkling_landmarks(passes: int) -> tuple[list[int], list[str]]:
    """Canonical visit indices for Inkling-2-Mini at P in {3, 4, 5}:
      - B1       : v = 6 (entering L6p0)
      - B2[p]    : v = 12 + 12*p  for p = 0..P-1  (entering L12p*)
      - L17p(p)  : v = 17 + 12*p  for p = 0..P-1  (entering L17p*)
      - E[P-1]   : v = 6 + 12*P   (entering L18 postlude)
      - D3_final : v = -1         (final normed hidden)
    """
    visits: list[int] = [6]
    names: list[str] = ["B1"]
    for p in range(passes):
        visits.append(12 + 12 * p)
        names.append(f"B2_p{p}")
    for p in range(passes):
        visits.append(17 + 12 * p)
        names.append(f"L17_p{p}")
    visits.append(6 + 12 * passes)
    names.append("E_last")
    visits.append(-1)
    names.append("D3_final")
    return visits, names


# ── Linear Algebra & Stability Metrics ─────────────────────────────────────────────────────────────


def unit_norm_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def rms_rows(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x * x, axis=-1) + 1e-12)


def spectral_erank_and_top1(x: np.ndarray) -> tuple[float, float]:
    """Effective rank exp(H(s^2 / sum s^2)) and top-1 variance share on centered unit rows."""
    # Subsample at most 1024 rows deterministically for instant (<20ms) exact-ish spectral entropy
    if x.shape[0] > 1024:
        idx = np.linspace(0, x.shape[0] - 1, 1024, dtype=np.int64)
        x = x[idx]
    u = unit_norm_rows(x.astype(np.float32))
    c = u - u.mean(axis=0, keepdims=True)
    # Use torch float32 eigvalsh on the smaller Gram matrix (MKL/OpenBLAS threaded -> ~10ms!)
    ct = torch.from_numpy(c)
    g = (ct @ ct.T) if c.shape[0] <= c.shape[1] else (ct.T @ ct)
    evals = torch.linalg.eigvalsh(g).clamp(min=0.0).numpy().astype(np.float64)
    tot = float(evals.sum())
    if tot <= 1e-12:
        return 0.0, 0.0
    p = evals / tot
    p_pos = p[p > 1e-12]
    erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    top1 = float(evals[-1] / tot)
    return erank, top1


def ledoit_wolf_mahalanobis(ref: np.ndarray, query: np.ndarray, shrink: float = 0.08) -> np.ndarray:
    """Computes Mahalanobis distance of query rows [N, H] to reference cloud ref [N_ref, H]
    in unit-normalized space using a ridge-shrunk covariance (fast threaded torch SVD)."""
    r = unit_norm_rows(ref.astype(np.float32))
    q = unit_norm_rows(query.astype(np.float32))
    mu = r.mean(axis=0, keepdims=True)
    rc = r - mu
    qc = q - mu
    n, d = rc.shape
    # Sample covariance via fast torch SVD of rc / sqrt(n)
    _, s_t, vh_t = torch.linalg.svd(torch.from_numpy(rc / math.sqrt(max(n, 1))), full_matrices=False)
    evals = (s_t.numpy().astype(np.float64)) ** 2
    vt = vh_t.numpy().astype(np.float64)
    qc64 = qc.astype(np.float64)
    tr_mean = float(evals.sum()) / d
    lam_perp = max(shrink * tr_mean, 1e-7)
    lam_in = (1.0 - shrink) * evals + lam_perp

    proj = qc64 @ vt.T  # [N_q, k]
    total_norm2 = np.sum(qc64 * qc64, axis=1)
    in_norm2 = np.sum(proj * proj, axis=1)
    perp_norm2 = np.maximum(0.0, total_norm2 - in_norm2)
    maha2 = np.sum((proj * proj) / lam_in[None, :], axis=1) + perp_norm2 / lam_perp
    return np.sqrt(np.maximum(maha2, 0.0) / d).astype(np.float32)


def compute_pass_dynamics(seq: np.ndarray, compute_spectrum: bool = True) -> dict[str, Any]:
    """Given seq [N_tok, P, H] of one landmark across passes p=0..P-1,
    compute step magnitudes, contraction ratios r_p, and oscillation cosines gamma_p."""
    n_tok, P, _ = seq.shape
    u = unit_norm_rows(seq.astype(np.float64))
    rms = rms_rows(seq.astype(np.float64))  # [N_tok, P]
    deltas = [u[:, p, :] - u[:, p - 1, :] for p in range(1, P)]  # P-1 steps
    step_norms = [np.linalg.norm(d, axis=1) for d in deltas]

    per_step: list[dict[str, Any]] = []
    for idx in range(len(deltas)):
        p = idx + 1
        sn = step_norms[idx]
        cos_prev = np.sum(u[:, p, :] * u[:, p - 1, :], axis=1)
        entry: dict[str, Any] = {
            "transition": f"p{p-1}->p{p}",
            "step_norm_mean": float(np.mean(sn)),
            "step_norm_median": float(np.median(sn)),
            "step_norm_p90": float(np.percentile(sn, 90)),
            "cos_adjacent_mean": float(np.mean(cos_prev)),
            "rms_ratio_mean": float(np.mean(rms[:, p] / np.maximum(rms[:, p - 1], 1e-8))),
        }
        if idx >= 1:
            prev_sn = step_norms[idx - 1]
            r_p = sn / np.maximum(prev_sn, 1e-6)
            dot = np.sum(deltas[idx] * deltas[idx - 1], axis=1)
            gamma = dot / np.maximum(sn * prev_sn, 1e-8)
            entry.update({
                "contraction_r_mean": float(np.mean(r_p)),
                "contraction_r_median": float(np.median(r_p)),
                "contraction_r_p90": float(np.percentile(r_p, 90)),
                "frac_expanding_gt1": float(np.mean(r_p > 1.0)),
                "osc_cos_mean": float(np.mean(gamma)),
                "osc_cos_p10": float(np.percentile(gamma, 10)),
                "frac_oscillating_lt_m03": float(np.mean(gamma < -0.3)),
            })
        per_step.append(entry)
    eranks, top1s = [], []
    if compute_spectrum:
        for p in range(P):
            er, t1 = spectral_erank_and_top1(seq[:, p, :])
            eranks.append(er)
            top1s.append(t1)
    return {
        "num_tokens": int(n_tok),
        "rms_by_pass": [float(np.mean(rms[:, p])) for p in range(P)],
        "erank_by_pass": eranks,
        "top1_var_by_pass": top1s,
        "steps": per_step,
    }


# ── Phase 1: Live Audit on Autobrane Server ────────────────────────────────────────────────────────


def run_phase1_live_audit(
    base_url: str,
    model: str,
    out_dir: Path,
    passes_list: list[int],
    jacobian_rank: int = 8,
    skip_jacobian: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record initial state so we always restore cleanly.
    init_loop = http_json(f"{base_url}/v1/loop?model={model}")
    orig_passes = int(init_loop.get("loop_passes") or 3)
    init_lora = http_json(f"{base_url}/v1/lora?model={model}")
    init_cfg = http_json(f"{base_url}/v1/models/{model}/config")

    cfg_obj = init_cfg.get("config") if isinstance(init_cfg.get("config"), dict) else init_cfg
    print(f"[audit] Model={model}, original loop_passes={orig_passes}, "
          f"lora={init_lora.get('configured', {}).get('path', '')} "
          f"(scale={init_lora.get('configured', {}).get('scale', 0)}), "
          f"kv={cfg_obj.get('kv_format', '?')}", flush=True)

    report: dict[str, Any] = {
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "original_loop_passes": orig_passes,
        "config_snapshot": {
            "kv_format": cfg_obj.get("kv_format"),
            "ablation_path": cfg_obj.get("ablation_path"),
            "es_overlay_path": cfg_obj.get("es_overlay_path"),
            "lora_path": init_lora.get("configured", {}).get("path"),
            "lora_scale": init_lora.get("configured", {}).get("scale"),
            "spine_fp8": cfg_obj.get("spine_fp8"),
            "experts_quant": cfg_obj.get("experts_quant"),
        },
        "prompts": [{"id": p["id"], "domain": p["domain"], "split": p["split"], "probe": p["probe"]} for p in PROMPTS],
        "by_passes": {},
    }

    extracted_by_p: dict[int, dict[str, Any]] = {}

    try:
        print(f"[audit] Loading '{model}'...", flush=True)
        t0 = time.time()
        load_res = http_json(f"{base_url}/v1/load", {"model": model}, timeout=300.0)
        print(f"[audit] Loaded in {time.time() - t0:.1f}s: {load_res.get('ok', True)}", flush=True)

        for P in passes_list:
            print(f"\n==================== LOOP PASSES P = {P} ====================", flush=True)
            t_sw = time.time()
            sw = http_json(f"{base_url}/v1/loop", {"model": model, "loop_passes": P}, timeout=120.0)
            print(f"[P={P}] Switched loop_passes in {time.time() - t_sw:.2f}s -> {sw}", flush=True)

            # 1. Held-out NLL across all 24 prompts
            nll_items = []
            domain_nlls: dict[str, list[float]] = {}
            for p in PROMPTS:
                r = http_json(f"{base_url}/v1/eval/nll", {"model": model, "text": p["text"]}, timeout=120.0)
                if not r.get("ok"):
                    raise RuntimeError(f"eval_nll failed at P={P} on {p['id']}: {r}")
                nll_val = float(r["nll"])
                nll_items.append({
                    "id": p["id"], "domain": p["domain"], "split": p["split"],
                    "nll": nll_val, "ppl": float(r["perplexity"]),
                    "num_tokens": int(r["num_tokens"]), "elapsed_ms": float(r["elapsed_ms"]),
                })
                domain_nlls.setdefault(p["domain"], []).append(nll_val)
            mean_nll = float(np.mean([it["nll"] for it in nll_items]))
            domain_summary = {d: float(np.mean(v)) for d, v in domain_nlls.items()}
            print(f"[P={P}] Mean NLL = {mean_nll:.5f} | by domain: " +
                  ", ".join(f"{d}={v:.4f}" for d, v in sorted(domain_summary.items())), flush=True)

            # 2. Extract all-token landmark residuals across all 24 prompts
            visits, names = inkling_landmarks(P)
            all_arrs = []
            token_prompt_ids: list[str] = []
            token_domains: list[str] = []
            token_splits: list[str] = []
            token_texts: list[str] = []
            prompt_token_counts: list[int] = []

            t_ex = time.time()
            for p in PROMPTS:
                r = http_json(
                    f"{base_url}/v1/autobrane/extract",
                    {
                        "model": model,
                        "prompts": [p["text"]],
                        "layers": visits,
                        "pool": "all_tokens",
                        "readout": "final",
                    },
                    timeout=240.0,
                )
                if not r.get("ok"):
                    raise RuntimeError(f"extract failed at P={P} on {p['id']}: {r}")
                arr = b64_f32(r["data_b64"]).reshape(r["num_items"], r["num_layers"], r["hidden_dim"])
                n_tok = int(r["num_items"])
                all_arrs.append(arr)
                prompt_token_counts.append(n_tok)
                token_prompt_ids.extend([p["id"]] * n_tok)
                token_domains.extend([p["domain"]] * n_tok)
                token_splits.extend([p["split"]] * n_tok)
                toks = r.get("token_texts") or [""] * n_tok
                token_texts.extend(toks[:n_tok])

            full_arr = np.concatenate(all_arrs, axis=0)  # [N_tok_total, L_marks, H]
            print(f"[P={P}] Extracted {full_arr.shape} residuals in {time.time() - t_ex:.1f}s", flush=True)

            name_to_idx = {n: i for i, n in enumerate(names)}
            b2_seq = np.stack([full_arr[:, name_to_idx[f"B2_p{k}"], :] for k in range(P)], axis=1)
            l17_seq = np.stack([full_arr[:, name_to_idx[f"L17_p{k}"], :] for k in range(P)], axis=1)
            b1_arr = full_arr[:, name_to_idx["B1"], :]
            e_last_arr = full_arr[:, name_to_idx["E_last"], :]
            final_arr = full_arr[:, name_to_idx["D3_final"], :]

            b2_dyn = compute_pass_dynamics(b2_seq)
            l17_dyn = compute_pass_dynamics(l17_seq)

            # Domain-stratified dynamics for B2 and L17 (skip redundant per-domain eigvalsh)
            dom_arr = np.array(token_domains)
            b2_dyn_by_dom = {}
            l17_dyn_by_dom = {}
            for d in sorted(set(token_domains)):
                m = dom_arr == d
                b2_dyn_by_dom[d] = compute_pass_dynamics(b2_seq[m], compute_spectrum=False)
                l17_dyn_by_dom[d] = compute_pass_dynamics(l17_seq[m], compute_spectrum=False)

            # Sub-block A (B1 -> B2[p]) vs Sub-block B (B2[p] -> L17[p]) step comparison
            # Measures how much of the pass-to-pass change originates in L6..L11 vs L12..L17!
            subblock_split = []
            u_b2 = unit_norm_rows(b2_seq.astype(np.float64))
            u_l17 = unit_norm_rows(l17_seq.astype(np.float64))
            for k in range(1, P):
                dA = u_b2[:, k, :] - u_b2[:, k - 1, :]
                dB_total = u_l17[:, k, :] - u_l17[:, k - 1, :]
                # Pure L12..L17 incremental effect change: (L17[k] - B2[k]) - (L17[k-1] - B2[k-1])
                dB_only = (u_l17[:, k, :] - u_b2[:, k, :]) - (u_l17[:, k - 1, :] - u_b2[:, k - 1, :])
                subblock_split.append({
                    "transition": f"p{k-1}->p{k}",
                    "blockA_L6_11_delta_norm": float(np.mean(np.linalg.norm(dA, axis=1))),
                    "blockB_L12_17_delta_norm": float(np.mean(np.linalg.norm(dB_only, axis=1))),
                    "total_L17_delta_norm": float(np.mean(np.linalg.norm(dB_total, axis=1))),
                    "cos_dA_dBonly": float(np.mean(
                        np.sum(dA * dB_only, axis=1) /
                        np.maximum(np.linalg.norm(dA, axis=1) * np.linalg.norm(dB_only, axis=1), 1e-8)
                    )),
                })

            print(f"[P={P}] B2 dynamics: " + " | ".join(
                f"{s['transition']} ||Δ||={s['step_norm_mean']:.3f}" +
                (f" r={s['contraction_r_median']:.3f} osc={s['osc_cos_mean']:+.3f}" if "contraction_r_median" in s else "")
                for s in b2_dyn["steps"]
            ), flush=True)
            print(f"[P={P}] L17 dynamics: " + " | ".join(
                f"{s['transition']} ||Δ||={s['step_norm_mean']:.3f}" +
                (f" r={s['contraction_r_median']:.3f} osc={s['osc_cos_mean']:+.3f}" if "contraction_r_median" in s else "")
                for s in l17_dyn["steps"]
            ), flush=True)

            # 3. Logit Lens across passes on the 4 probe prompts
            logit_lens_probes = []
            for p in PROMPTS:
                if not p["probe"]:
                    continue
                ll_res = http_json(
                    f"{base_url}/v1/lens/logit",
                    {
                        "model": model,
                        "prompt": p["text"],
                        "layers": visits,
                        "top_k": 5,
                        "max_positions": 16,
                    },
                    timeout=180.0,
                )
                if not ll_res.get("ok"):
                    raise RuntimeError(f"logit_lens failed at P={P} on {p['id']}: {ll_res}")
                n_lay = len(ll_res["layers"])
                cells = ll_res["cells"]
                n_pos = len(cells) // max(1, n_lay)
                ent_by_lay = [0.0] * n_lay
                kl_by_lay = [0.0] * n_lay
                top1_by_pos_lay: list[list[int]] = [[0] * n_lay for _ in range(n_pos)]
                for pos_i in range(n_pos):
                    for li in range(n_lay):
                        c = cells[pos_i * n_lay + li]
                        ent_by_lay[li] += float(c["entropy"])
                        kl_by_lay[li] += float(c["kl_to_final"])
                        top1_by_pos_lay[pos_i][li] = int(c["top_k"][0]["id"]) if c["top_k"] else -1
                ent_by_lay = [v / max(1, n_pos) for v in ent_by_lay]
                kl_by_lay = [v / max(1, n_pos) for v in kl_by_lay]

                # Top-1 flip rate between consecutive L17 passes
                l17_flips = {}
                for k in range(1, P):
                    li_prev = name_to_idx[f"L17_p{k-1}"]
                    li_cur = name_to_idx[f"L17_p{k}"]
                    flips = sum(
                        1 for pos_i in range(n_pos)
                        if top1_by_pos_lay[pos_i][li_prev] != top1_by_pos_lay[pos_i][li_cur]
                    )
                    l17_flips[f"p{k-1}->p{k}"] = flips / max(1, n_pos)

                logit_lens_probes.append({
                    "id": p["id"], "domain": p["domain"],
                    "layer_names": names,
                    "mean_entropy": ent_by_lay,
                    "mean_kl_to_final": kl_by_lay,
                    "l17_top1_flip_rate": l17_flips,
                })

            # 4. Pass-to-Pass GPU-JVP Jacobian / Lyapunov Spectra on the 4 probe prompts
            #    Run ALL single-pass transitions once at P = max(passes_list); at smaller P run exit->final.
            jacobian_probes = []
            if not skip_jacobian:
                t_jac = time.time()
                windows: list[tuple[str, int, int]] = []
                if P == max(passes_list):
                    for k in range(1, P):
                        windows.append((f"B2_p{k-1}->B2_p{k}", 12 + 12 * (k - 1), 12 + 12 * k))
                        windows.append((f"L17_p{k-1}->L17_p{k}", 17 + 12 * (k - 1), 17 + 12 * k))
                windows.append((f"L17_p{P-1}->final", 17 + 12 * (P - 1), -1))

                for p in PROMPTS:
                    if not p["probe"]:
                        continue
                    p_jac: dict[str, Any] = {"id": p["id"], "domain": p["domain"], "windows": {}}
                    for wname, src_l, dst_l in windows:
                        jr = http_json(
                            f"{base_url}/v1/lens/jacobian",
                            {
                                "model": model,
                                "prompt": p["text"],
                                "mode": "spectrum",
                                "src_layer": src_l,
                                "dst_layer": dst_l,
                                "token_pos": -1,
                                "rank": jacobian_rank,
                                "top_k": 5,
                            },
                            timeout=240.0,
                        )
                        if not jr.get("ok"):
                            raise RuntimeError(f"jacobian failed at P={P} {p['id']} {wname}: {jr}")
                        modes = jr.get("modes") or []
                        p_jac["windows"][wname] = {
                            "src_layer": jr["src_layer"],
                            "dst_layer": jr["dst_layer"],
                            "sigma_1": float(modes[0]["sigma"]) if modes else 0.0,
                            "lyapunov_1": float(modes[0]["lyapunov"]) if modes else 0.0,
                            "top_sigmas": [float(m["sigma"]) for m in modes[:4]],
                            "rank_me": float(jr["rank_me"]),
                            "frobenius_est": float(jr["frobenius_est"]),
                            "top_out_vocab": [t["text"] for t in (modes[0].get("output_vocab") or [])[:4]] if modes else [],
                            "elapsed_ms": float(jr["elapsed_ms"]),
                        }
                    jacobian_probes.append(p_jac)
                print(f"[P={P}] Jacobian spectra ({len(windows)} windows x {len(jacobian_probes)} prompts) "
                      f"done in {time.time() - t_jac:.1f}s", flush=True)
                # Print compact summary across probe prompts
                for wname, _, _ in windows:
                    s1s = [pj["windows"][wname]["sigma_1"] for pj in jacobian_probes]
                    lys = [pj["windows"][wname]["lyapunov_1"] for pj in jacobian_probes]
                    rms = [pj["windows"][wname]["rank_me"] for pj in jacobian_probes]
                    print(f"    [Jac {wname:16s}] sigma_1={np.mean(s1s):.3f} (max {np.max(s1s):.3f}) | "
                          f"lyap={np.mean(lys):+.4f} | rank_me={np.mean(rms):.2f}", flush=True)

            # Save compressed npz for this P
            npz_path = out_dir / f"inkling_p{P}_landmarks.npz"
            np.savez_compressed(
                npz_path,
                b1=b1_arr.astype(np.float16),
                b2=b2_seq.astype(np.float16),
                l17=l17_seq.astype(np.float16),
                e_last=e_last_arr.astype(np.float16),
                d3_final=final_arr.astype(np.float16),
                token_prompt_ids=np.array(token_prompt_ids),
                token_domains=np.array(token_domains),
                token_splits=np.array(token_splits),
                token_texts=np.array(token_texts),
                prompt_token_counts=np.array(prompt_token_counts, dtype=np.int32),
            )

            extracted_by_p[P] = {
                "b1": b1_arr, "b2": b2_seq, "l17": l17_seq,
                "e_last": e_last_arr, "d3_final": final_arr,
                "domains": token_domains, "splits": token_splits, "prompt_ids": token_prompt_ids,
            }

            report["by_passes"][str(P)] = {
                "passes": P,
                "mean_nll": mean_nll,
                "domain_nll": domain_summary,
                "nll_items": nll_items,
                "b2_dynamics": b2_dyn,
                "l17_dynamics": l17_dyn,
                "b2_dynamics_by_domain": b2_dyn_by_dom,
                "l17_dynamics_by_domain": l17_dyn_by_dom,
                "subblock_split": subblock_split,
                "logit_lens_probes": logit_lens_probes,
                "jacobian_probes": jacobian_probes,
                "npz_path": str(npz_path),
            }
            (out_dir / "phase1_partial.json").write_text(json.dumps(report, indent=2))

        # Cross-pass exit-manifold drift comparison (4P & 5P vs 3P baseline)
        if 3 in extracted_by_p:
            ref = extracted_by_p[3]
            cross: dict[str, Any] = {}
            for P in passes_list:
                if P == 3:
                    continue
                cur = extracted_by_p[P]
                d_entry: dict[str, Any] = {}
                pairs = [
                    ("B2_last", ref["b2"][:, -1, :], cur["b2"][:, -1, :]),
                    ("L17_last", ref["l17"][:, -1, :], cur["l17"][:, -1, :]),
                    ("E_last", ref["e_last"], cur["e_last"]),
                    ("D3_final", ref["d3_final"], cur["d3_final"]),
                ]
                for key, a3, aP in pairs:
                    u3 = unit_norm_rows(a3.astype(np.float64))
                    uP = unit_norm_rows(aP.astype(np.float64))
                    cos_dist = 1.0 - np.sum(u3 * uP, axis=1)
                    maha_ref = ledoit_wolf_mahalanobis(a3, a3)
                    maha_cur = ledoit_wolf_mahalanobis(a3, aP)
                    d_entry[key] = {
                        "cos_dist_mean": float(np.mean(cos_dist)),
                        "cos_dist_p90": float(np.percentile(cos_dist, 90)),
                        "maha_3p_self_mean": float(np.mean(maha_ref)),
                        "maha_to_3p_mean": float(np.mean(maha_cur)),
                        "maha_to_3p_p90": float(np.percentile(maha_cur, 90)),
                        "maha_ratio": float(np.mean(maha_cur) / max(float(np.mean(maha_ref)), 1e-6)),
                        "erank_3p": spectral_erank_and_top1(a3)[0],
                        "erank_cur": spectral_erank_and_top1(aP)[0],
                    }
                # Check pass-0/1/2 determinism (should be ~0 diff unless KV/state differs)
                u_b2_p2_3 = unit_norm_rows(ref["b2"][:, 2, :].astype(np.float64))
                u_b2_p2_P = unit_norm_rows(cur["b2"][:, 2, :].astype(np.float64))
                d_entry["sanity_p2_cos_dist"] = float(np.mean(1.0 - np.sum(u_b2_p2_3 * u_b2_p2_P, axis=1)))
                cross[f"P{P}_vs_P3"] = d_entry
                print(f"\n[drift P={P} vs P=3] E_last cos_dist={d_entry['E_last']['cos_dist_mean']:.4f}, "
                      f"Maha ratio={d_entry['E_last']['maha_ratio']:.3f}x | "
                      f"D3_final cos_dist={d_entry['D3_final']['cos_dist_mean']:.4f}, "
                      f"Maha ratio={d_entry['D3_final']['maha_ratio']:.3f}x", flush=True)
            report["cross_pass_drift"] = cross

    finally:
        # Always restore original loop_passes and unload so server & config stay clean!
        try:
            print(f"\n[cleanup] Restoring {model} loop_passes={orig_passes}...", flush=True)
            http_json(f"{base_url}/v1/loop", {"model": model, "loop_passes": orig_passes}, timeout=120.0)
        except Exception as exc:
            print(f"[cleanup] WARN failed to restore loop_passes: {exc}", flush=True)
        try:
            print("[cleanup] Unloading model from VRAM...", flush=True)
            http_json(f"{base_url}/v1/unload", {}, timeout=120.0)
        except Exception as exc:
            print(f"[cleanup] WARN failed to unload: {exc}", flush=True)

    return report


# ── Phase 2: Offline Subspace Stability & Circuit-Atom Weight-Effect Compression ───────────────────


class LinearControlBraneOp(nn.Module):
    """Single global rank-R linear residual operator: delta = B(A h_hat) + b."""
    def __init__(self, hidden: int, rank: int = 64):
        super().__init__()
        self.A = nn.Linear(hidden, rank, bias=False)
        self.B = nn.Linear(rank, hidden, bias=True)
        nn.init.zeros_(self.B.weight)
        nn.init.zeros_(self.B.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(h))


class NonlinearControlBraneOp(nn.Module):
    """Single global rank-R gated SiLU vector field (exact ControlBraneLayerSpec nonlinear=true)."""
    def __init__(self, hidden: int, rank: int = 64):
        super().__init__()
        self.A = nn.Linear(hidden, rank, bias=True)
        self.B = nn.Linear(rank, hidden, bias=True)
        self.gate = nn.Linear(hidden, 1, bias=True)
        nn.init.zeros_(self.B.weight)
        nn.init.zeros_(self.B.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(h))
        return g * self.B(F.silu(self.A(h)))


class SparseTranscoderOp(nn.Module):
    """Sparse Cross-Visit Transcoder: D scalar circuit atoms, Top-K active per token."""
    def __init__(self, hidden: int, n_atoms: int = 512, top_k: int = 16):
        super().__init__()
        self.n_atoms = n_atoms
        self.top_k = top_k
        self.enc = nn.Linear(hidden, n_atoms, bias=True)
        self.dec = nn.Linear(n_atoms, hidden, bias=True)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, h: torch.Tensor, return_acts: bool = False):
        pre = F.relu(self.enc(h))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        sparse = torch.zeros_like(pre)
        sparse.scatter_(-1, idx, vals)
        out = self.dec(sparse)
        if return_acts:
            return out, sparse
        return out


class DynamicCircuitAtomBank(nn.Module):
    """Routed Bank of M low-rank gated SiLU Operator Atoms (Top-K active per token):
       delta(h) = sum_{k in TopK(h)} w_k(h) * g_k(h) * B_k(SiLU(A_k h + c_k)) + b
    Designed for L2-resident internal weight-effect compression and Euler ODE micro-looping.
    """
    def __init__(self, hidden: int, n_atoms: int = 16, rank: int = 16, top_k: int = 4):
        super().__init__()
        self.hidden = hidden
        self.n_atoms = n_atoms
        self.rank = rank
        self.top_k = top_k
        self.router = nn.Linear(hidden, n_atoms, bias=True)
        # Batched operator atom parameters: [M, R, H], [M, R], [M, H, R], [M, H], [M]
        self.A = nn.Parameter(torch.randn(n_atoms, rank, hidden) * (1.0 / math.sqrt(hidden)))
        self.c = nn.Parameter(torch.zeros(n_atoms, rank))
        self.B = nn.Parameter(torch.zeros(n_atoms, hidden, rank))
        self.gate_w = nn.Parameter(torch.zeros(n_atoms, hidden))
        self.gate_b = nn.Parameter(torch.zeros(n_atoms))
        self.bias = nn.Parameter(torch.zeros(hidden))

    def forward(self, h: torch.Tensor, return_routing: bool = False):
        # h: [N, H]
        logits = self.router(h)  # [N, M]
        top_v, top_i = torch.topk(logits, k=self.top_k, dim=-1)  # [N, K]
        w = F.softmax(top_v, dim=-1)  # [N, K]

        # Dense routing weights [N, M] (for fast batched einsum with M=16..32)
        w_full = torch.zeros_like(logits)
        w_full.scatter_(-1, top_i, w)

        # Compute all M atoms efficiently (M=16, R=16 is tiny on GPU!)
        u = torch.einsum("nh,mrh->nmr", h, self.A) + self.c.unsqueeze(0)  # [N, M, R]
        u = F.silu(u)
        g = torch.sigmoid(torch.einsum("nh,mh->nm", h, self.gate_w) + self.gate_b.unsqueeze(0))  # [N, M]
        eff_w = w_full * g  # [N, M]
        # Weighted combination of atom outputs
        wu = u * eff_w.unsqueeze(-1)  # [N, M, R]
        delta = torch.einsum("nmr,mhr->nh", wu, self.B) + self.bias.unsqueeze(0)
        if return_routing:
            return delta, w_full, g
        return delta


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, domains: np.ndarray) -> dict[str, Any]:
    diff = y_true - y_pred
    mse = float(np.mean(diff * diff))
    var = float(np.mean((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - mse / max(var, 1e-12)
    # Cosine similarity of predicted delta vs true delta
    cos = np.sum(y_true * y_pred, axis=1) / np.maximum(
        np.linalg.norm(y_true, axis=1) * np.linalg.norm(y_pred, axis=1), 1e-8
    )
    by_dom = {}
    for d in sorted(set(domains.tolist())):
        m = domains == d
        dmse = float(np.mean((y_true[m] - y_pred[m]) ** 2))
        dvar = float(np.mean((y_true[m] - y_true[m].mean(axis=0, keepdims=True)) ** 2))
        by_dom[d] = {
            "r2": float(1.0 - dmse / max(dvar, 1e-12)),
            "cos": float(np.mean(cos[m])),
        }
    return {
        "r2": float(r2),
        "cos_mean": float(np.mean(cos)),
        "rel_l2_err": float(np.linalg.norm(diff) / max(np.linalg.norm(y_true), 1e-8)),
        "by_domain": by_dom,
    }


def train_operator(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    steps: int = 900,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    load_bal_w: float = 0.01,
) -> np.ndarray:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n = x_tr.shape[0]
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=x_tr.device)
        xb = x_tr[idx]
        yb = y_tr[idx]
        if isinstance(model, DynamicCircuitAtomBank):
            pred, w_full, _ = model(xb, return_routing=True)
            loss = F.mse_loss(pred, yb)
            # Gentle entropy / load balance regularizer so atoms don't collapse to 1 dead atom
            mean_p = w_full.mean(dim=0)
            target_p = torch.full_like(mean_p, 1.0 / model.n_atoms)
            lb_loss = F.mse_loss(mean_p, target_p) * model.n_atoms
            loss = loss + load_bal_w * lb_loss
        else:
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        out = model(x_te)
        if isinstance(out, tuple):
            out = out[0]
        return out.detach().cpu().numpy()


def simulate_ode_loop_stability(
    model: DynamicCircuitAtomBank,
    x_init: torch.Tensor,
    steps_list: list[int] = [1, 2, 4, 6, 8],
) -> dict[str, Any]:
    """Tests iterating the compressed DynamicCircuitAtomBank as an Euler ODE micro-loop:
       h_{t+1} = normalize(h_t + (1/N) * bank(h_t))
    and measures exact JVP spectral norm sigma_1 & contraction ratios."""
    model.eval()
    results = {}
    sample = x_init[:64].detach().clone()

    for N in steps_list:
        dt = 1.0 / float(N)
        traj = [sample]
        h = sample
        with torch.no_grad():
            for _ in range(N):
                dh = model(h)
                h = F.normalize(h + dt * dh, dim=-1)
                traj.append(h)
        arr = torch.stack(traj, dim=1).cpu().numpy()  # [64, N+1, H]
        dyn = compute_pass_dynamics(arr)

        # Estimate exact single-micro-step Jacobian sigma_1 via 8 power-iteration / JVP probes at final step
        h0 = traj[-2][:16].detach().clone()
        H = h0.shape[-1]
        v = torch.randn(16, H, device=h0.device)
        v = F.normalize(v, dim=-1)
        eps = 1e-3
        sigmas = []
        with torch.no_grad():
            for _ in range(6):
                hp = F.normalize(h0 + eps * v, dim=-1)
                hm = F.normalize(h0 - eps * v, dim=-1)
                fp = F.normalize(hp + dt * model(hp), dim=-1)
                fm = F.normalize(hm + dt * model(hm), dim=-1)
                jv = (fp - fm) / (2.0 * eps)
                sn = torch.norm(jv, dim=-1)
                sigmas.append(sn.mean().item())
                v = F.normalize(jv, dim=-1)
        results[f"N={N}"] = {
            "final_step_sigma_est": float(sigmas[-1]),
            "step_norms": [s["step_norm_mean"] for s in dyn["steps"]],
            "last_contraction_r": dyn["steps"][-1].get("contraction_r_median") if dyn["steps"] else None,
            "last_osc_cos": dyn["steps"][-1].get("osc_cos_mean") if dyn["steps"] else None,
        }
    return results


def run_phase2_offline_circuits(out_dir: Path) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n==================== PHASE 2: CIRCUIT-ATOM COMPRESSION ({device}) ====================", flush=True)

    cand_npzs = sorted(out_dir.glob("inkling_p*_landmarks.npz"), key=lambda p: int(p.stem.split("_p")[1].split("_")[0]))
    if not cand_npzs:
        raise FileNotFoundError(f"No inkling_p*_landmarks.npz found in {out_dir}; run Phase 1 first.")
    pmax_path = cand_npzs[-1]
    dmax = np.load(pmax_path, allow_pickle=True)
    b2_all = dmax["b2"].astype(np.float32)       # [N, P_max, H]
    l17_all = dmax["l17"].astype(np.float32)     # [N, P_max, H]
    P_max = b2_all.shape[1]
    print(f"[Phase 2] Using {pmax_path.name} (N={b2_all.shape[0]} tokens, P_max={P_max})", flush=True)
    domains = dmax["token_domains"].astype(str)
    splits = dmax["token_splits"].astype(str)
    tr_mask = splits == "train"
    te_mask = splits == "test"

    u_b2_all = unit_norm_rows(b2_all)
    u_l17_all = unit_norm_rows(l17_all)

    # ── 2A. Subspace Drift & Krasnoselskij/Mann Damping Analysis on Real Multi-Pass Trajectories ──
    print(f"\n[2A] Subspace Projection & Krasnoselskij Damping on Real {P_max}-Pass Trajectories:", flush=True)
    # Fit principal "trained-pass" subspace U_3p on train tokens' p0->p1 and p1->p2 deltas
    d1_tr = u_l17_all[tr_mask, 1, :] - u_l17_all[tr_mask, 0, :]
    d2_tr = u_l17_all[tr_mask, 2, :] - u_l17_all[tr_mask, 1, :]
    d_trained = np.concatenate([d1_tr, d2_tr], axis=0).astype(np.float64)
    _, _, vt_tr = np.linalg.svd(d_trained, full_matrices=False)

    subspace_energy: dict[str, Any] = {}
    for k_dim in [32, 64, 128, 256]:
        U = vt_tr[:k_dim, :]  # [k, H]
        per_p = {}
        for p in range(1, P_max):
            dp = (u_l17_all[te_mask, p, :] - u_l17_all[te_mask, p - 1, :]).astype(np.float64)
            proj = dp @ U.T
            frac = float(np.sum(proj * proj) / max(float(np.sum(dp * dp)), 1e-12))
            per_p[f"p{p-1}->p{p}"] = frac
        subspace_energy[f"k={k_dim}"] = per_p
        print(f"  Trained-pass top-{k_dim:3d}D subspace captures held-out delta energy: " +
              " | ".join(f"{k}={v*100:.1f}%" for k, v in per_p.items()), flush=True)

    # Simulate Krasnoselskij damping on passes >= 3: S_tilde_p = norm((1-beta) S_{p-1} + beta S_p)
    damping_sweep = []
    ref_p2_te = l17_all[te_mask, 2, :]
    ref_p2_tr = l17_all[tr_mask, 2, :]
    maha_base_p2 = float(np.mean(ledoit_wolf_mahalanobis(ref_p2_tr, ref_p2_te)))
    for beta in [1.0, 0.7, 0.5, 0.35, 0.2]:
        seq_list = [u_l17_all[te_mask, p, :].copy() for p in range(min(3, P_max))]
        for p in range(3, P_max):
            sp = unit_norm_rows((1.0 - beta) * seq_list[-1] + beta * u_l17_all[te_mask, p, :])
            seq_list.append(sp)
        seq_d = np.stack(seq_list, axis=1)
        dyn_d = compute_pass_dynamics(seq_d)
        maha_last = float(np.mean(ledoit_wolf_mahalanobis(ref_p2_tr, seq_list[-1])))
        damping_sweep.append({
            "beta": beta,
            "last_r_med": dyn_d["steps"][-1].get("contraction_r_median"),
            "last_osc_cos": dyn_d["steps"][-1].get("osc_cos_mean"),
            "last_maha_ratio_to_3p": maha_last / max(maha_base_p2, 1e-6),
        })
        print(f"  [Mann beta={beta:.2f}] p{P_max-2}->p{P_max-1} r={dyn_d['steps'][-1].get('contraction_r_median', 0):.3f}, "
              f"osc={dyn_d['steps'][-1].get('osc_cos_mean', 0):+.3f}, P{P_max}->3P Maha ratio={maha_last / max(maha_base_p2, 1e-6):.3f}x",
              flush=True)

    # ── 2B. Weight-Effect Compression Tasks ("Neural Circuits as Atoms") ──
    tasks = [("subblock_L12_17_p1", u_b2_all[:, 1, :], u_l17_all[:, 1, :] - u_b2_all[:, 1, :])]
    for p in range(1, min(P_max, 6)):
        tasks.append((f"pass_p{p-1}_to_p{p}", u_l17_all[:, p - 1, :], u_l17_all[:, p, :] - u_l17_all[:, p - 1, :]))

    torch.manual_seed(2026)
    H = u_l17_all.shape[-1]
    task_results: dict[str, Any] = {}

    for tname, X_all, Y_all in tasks:
        print(f"\n[2B] Task '{tname}' | Train={int(tr_mask.sum())} tok, Held-Out Test={int(te_mask.sum())} tok", flush=True)
        X_tr_np, Y_tr_np = X_all[tr_mask], Y_all[tr_mask]
        X_te_np, Y_te_np = X_all[te_mask], Y_all[te_mask]
        dom_te = domains[te_mask]

        X_tr = torch.from_numpy(X_tr_np).to(device)
        Y_tr = torch.from_numpy(Y_tr_np).to(device)
        X_te = torch.from_numpy(X_te_np).to(device)

        res_t: dict[str, Any] = {}

        # 0. Zero / Identity
        res_t["0_identity"] = eval_predictions(Y_te_np, np.zeros_like(Y_te_np), dom_te)

        # 1. Static Mean Shift
        mu_y = Y_tr_np.mean(axis=0, keepdims=True)
        res_t["1_static_mean_pin"] = eval_predictions(Y_te_np, np.repeat(mu_y, len(Y_te_np), axis=0), dom_te)

        # 2. Single Global Linear Control-Brane (rank 64)
        m_lin = LinearControlBraneOp(H, rank=64).to(device)
        pred_lin = train_operator(m_lin, X_tr, Y_tr, X_te, steps=900, lr=3e-3)
        res_t["2_linear_cbrane_r64"] = eval_predictions(Y_te_np, pred_lin, dom_te)
        res_t["2_linear_cbrane_r64"]["params"] = int(sum(p.numel() for p in m_lin.parameters()))

        # 3. Single Global Nonlinear SiLU Control-Brane (rank 64)
        m_nl = NonlinearControlBraneOp(H, rank=64).to(device)
        pred_nl = train_operator(m_nl, X_tr, Y_tr, X_te, steps=900, lr=3e-3)
        res_t["3_nonlinear_cbrane_r64"] = eval_predictions(Y_te_np, pred_nl, dom_te)
        res_t["3_nonlinear_cbrane_r64"]["params"] = int(sum(p.numel() for p in m_nl.parameters()))

        # 4. Sparse Cross-Visit Transcoder (512 scalar atoms, top-16)
        m_tc = SparseTranscoderOp(H, n_atoms=512, top_k=16).to(device)
        pred_tc = train_operator(m_tc, X_tr, Y_tr, X_te, steps=1100, lr=3e-3)
        res_t["4_sparse_transcoder_512k16"] = eval_predictions(Y_te_np, pred_tc, dom_te)
        res_t["4_sparse_transcoder_512k16"]["params"] = int(sum(p.numel() for p in m_tc.parameters()))

        # 5. Routed Dynamic Circuit-Atom Bank (M=16 rank-16 gated SiLU operator atoms, Top-4)
        m_bank = DynamicCircuitAtomBank(H, n_atoms=16, rank=16, top_k=4).to(device)
        pred_bank = train_operator(m_bank, X_tr, Y_tr, X_te, steps=1200, lr=3e-3, load_bal_w=0.02)
        res_t["5_circuit_atom_bank_16x16k4"] = eval_predictions(Y_te_np, pred_bank, dom_te)
        n_params_bank = int(sum(p.numel() for p in m_bank.parameters()))
        res_t["5_circuit_atom_bank_16x16k4"]["params"] = n_params_bank
        res_t["5_circuit_atom_bank_16x16k4"]["bf16_mb"] = round(n_params_bank * 2 / (1024 * 1024), 2)

        # Inspect domain specialization & ODE multi-loop stability of the Circuit-Atom Bank
        m_bank.eval()
        with torch.no_grad():
            _, w_te, g_te = m_bank(X_te, return_routing=True)
            w_np = w_te.cpu().numpy()  # [N_te, M]
            g_np = g_te.cpu().numpy()
        dom_names = sorted(set(dom_te.tolist()))
        # Domain x Atom mean routing mass
        dom_atom_mass = np.zeros((len(dom_names), m_bank.n_atoms), dtype=np.float64)
        for di, d in enumerate(dom_names):
            dom_atom_mass[di] = w_np[dom_te == d].mean(axis=0)
        # Purity of each atom: max_d P(d | atom) vs uniform 0.25
        col_sum = np.maximum(dom_atom_mass.sum(axis=0), 1e-8)
        atom_purity = dom_atom_mass.max(axis=0) / col_sum
        top_dom_for_atom = [dom_names[int(np.argmax(dom_atom_mass[:, a]))] for a in range(m_bank.n_atoms)]
        active_atoms = int(np.sum(w_np.mean(axis=0) > 0.01))

        res_t["5_circuit_atom_bank_16x16k4"]["active_atoms"] = active_atoms
        res_t["5_circuit_atom_bank_16x16k4"]["mean_gate"] = float(np.mean(g_np))
        res_t["5_circuit_atom_bank_16x16k4"]["mean_atom_domain_purity"] = float(np.mean(atom_purity))
        res_t["5_circuit_atom_bank_16x16k4"]["max_atom_domain_purity"] = float(np.max(atom_purity))
        res_t["5_circuit_atom_bank_16x16k4"]["atom_top_domains"] = [
            {"atom": a, "top_domain": top_dom_for_atom[a], "purity": round(float(atom_purity[a]), 3),
             "mass": round(float(w_np[:, a].mean()), 4)}
            for a in range(m_bank.n_atoms)
        ]

        # Test iterating the compressed Circuit-Atom Bank 1..8 micro-loops!
        if tname == "pass_p1_to_p2":
            ode_stab = simulate_ode_loop_stability(m_bank, X_te, steps_list=[1, 2, 4, 6, 8])
            res_t["5_circuit_atom_bank_16x16k4"]["ode_loop_stability"] = ode_stab
            print("  [Circuit-Atom Bank Euler ODE stability]: " + " | ".join(
                f"{k}: sig1={v['final_step_sigma_est']:.3f}" +
                (f" r={v['last_contraction_r']:.3f} osc={v['last_osc_cos']:+.3f}" if v["last_contraction_r"] is not None else "")
                for k, v in ode_stab.items()
            ), flush=True)

        for k_m, v_m in res_t.items():
            p_str = f" ({v_m['params']/1e6:.2f}M)" if "params" in v_m else ""
            print(f"  {k_m:28s}{p_str:9s} | Held-out R²={v_m['r2']:+.4f} | cos={v_m['cos_mean']:+.4f} | "
                  f"relL2={v_m['rel_l2_err']:.4f}", flush=True)

        task_results[tname] = res_t

    # ── 2C. Higher-Order Concepts Per Loop & Native SAE Brane Hierarchy ──
    concept_hierarchy = run_phase2c_loop_concept_hierarchy(
        u_l17_all, u_b2_all, domains, dmax["token_texts"].astype(str),
        sae_pack_path=Path("/home/m/.local/share/autobrane/autobrane/inkling-native-sae-16019.bin"),
    )

    return {
        "subspace_energy_capture": subspace_energy,
        "krasnoselskij_damping_sweep": damping_sweep,
        "compression_tasks": task_results,
        "loop_concept_hierarchy": concept_hierarchy,
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Exact linear CKA between [N, D] matrices (centered)."""
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    # Use feature-space Gram X^T Y when N > D, or sample-space when N <= D
    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = float(np.sum(xty * xty))
    den = math.sqrt(max(float(np.sum(xtx * xtx)) * float(np.sum(yty * yty)), 1e-18))
    return num / den


def domain_separability_ratio(x: np.ndarray, domains: np.ndarray) -> float:
    """Between-domain variance / total variance (Fisher/ANOVA eta^2) on unit-normalized rows.
    Higher eta^2 = stronger high-order abstract semantic/task clustering vs surface token variance."""
    u = unit_norm_rows(x.astype(np.float64))
    mu_all = u.mean(axis=0, keepdims=True)
    tot_var = float(np.mean(np.sum((u - mu_all) ** 2, axis=1)))
    between = 0.0
    n = len(u)
    for d in sorted(set(domains.tolist())):
        m = domains == d
        w = float(np.sum(m)) / max(n, 1)
        mu_d = u[m].mean(axis=0, keepdims=True)
        between += w * float(np.sum((mu_d - mu_all) ** 2))
    return between / max(tot_var, 1e-12)


def run_phase2c_loop_concept_hierarchy(
    u_l17_5: np.ndarray,
    u_b2_5: np.ndarray,
    domains: np.ndarray,
    token_texts: np.ndarray,
    sae_pack_path: Path,
) -> dict[str, Any]:
    """Measures how higher-order concepts evolve across loop passes p=0..4 using:
      1. Pass-to-pass linear CKA matrix (5x5)
      2. Domain semantic separability (eta^2) per pass (surface vs higher-order abstraction)
      3. Native 16,019-feature SAE Brane projection (OOB energy, verbal vs xeno xi ratio,
         top-5 concept turnover/inheritance across passes, and top concepts activated by
         each pass delta Delta_p = h_p - h_{p-1}).
    """
    print("\n[2C] Higher-Order Concepts Per Loop (CKA, Abstraction eta^2, Native 16K SAE Brane):", flush=True)
    N, P, H = u_l17_5.shape

    # 1. 5x5 Cross-Pass CKA matrix on L17[p]
    cka_mat = np.zeros((P, P), dtype=np.float64)
    for i in range(P):
        for j in range(i, P):
            c = linear_cka(u_l17_5[:, i, :], u_l17_5[:, j, :])
            cka_mat[i, j] = cka_mat[j, i] = c

    # 2. Domain semantic separability (higher-order grouping) per pass for B2 and L17
    eta2_b2 = [domain_separability_ratio(u_b2_5[:, p, :], domains) for p in range(P)]
    eta2_l17 = [domain_separability_ratio(u_l17_5[:, p, :], domains) for p in range(P)]
    # Also domain separability of the pass DELTAS themselves!
    eta2_deltas = [
        domain_separability_ratio(u_l17_5[:, p, :] - u_l17_5[:, p - 1, :], domains)
        for p in range(1, P)
    ]
    print("  Domain semantic eta^2 (L17 p0..p4): " + ", ".join(f"p{p}={v:.4f}" for p, v in enumerate(eta2_l17)), flush=True)
    print("  Domain semantic eta^2 (Δ_p p1..p4): " + ", ".join(f"Δ{p}={v:.4f}" for p, v in enumerate(eta2_deltas, 1)), flush=True)
    print("  Cross-pass CKA(L17 p0..p4) adjacent: " +
          ", ".join(f"CKA(p{p-1},p{p})={cka_mat[p-1,p]:.4f}" for p in range(1, P)) +
          f" | CKA(p0,p2)={cka_mat[0,2]:.4f}, CKA(p2,p4)={cka_mat[2,4]:.4f}", flush=True)

    out: dict[str, Any] = {
        "cka_l17_matrix": [[round(float(v), 4) for v in row] for row in cka_mat],
        "domain_eta2_b2_by_pass": [round(float(v), 5) for v in eta2_b2],
        "domain_eta2_l17_by_pass": [round(float(v), 5) for v in eta2_l17],
        "domain_eta2_delta_by_pass": [round(float(v), 5) for v in eta2_deltas],
    }

    if not sae_pack_path.exists():
        print(f"  [skip SAE] {sae_pack_path} not found.", flush=True)
        return out

    # Load Inkling's XBRN v1 Native SAE 16,019-concept pack (tap 2 = L41 = L17p2!)
    with sae_pack_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"XBRN"
        ver, C, K, T, H_pk, _flags, meta_len = struct.unpack("<7I", f.read(28))
        _taps = struct.unpack(f"<{T}i", f.read(4 * T))
        _pcos = np.frombuffer(f.read(4 * T), dtype=np.float32).copy()
        f.seek(4 * C * 3, 1)  # lon, lat, canopy_h
        u_xeno = np.frombuffer(f.read(4 * C * K), dtype=np.float32).reshape(C, K).copy()
        mu_x = np.frombuffer(f.read(4 * T * H_pk), dtype=np.float32).reshape(T, H_pk).copy()
        w_pk = np.frombuffer(f.read(4 * T * H_pk * K), dtype=np.float32).reshape(T, H_pk, K).copy()
        _mu_t = np.frombuffer(f.read(4 * T * K), dtype=np.float32).reshape(T, K).copy()
        meta = json.loads(f.read(meta_len).decode("utf-8")) if meta_len > 0 else {}

    concepts = meta.get("concepts", [])
    is_xeno = np.array([int(c.get("x", 0)) for c in concepts], dtype=np.int32)  # 1 = xi non-verbal
    c_names = [c.get("n", f"F#{i}") for i, c in enumerate(concepts)]

    # Use canonical L41 (tap 2) basis for comparing all loop passes on a single shared yardstick!
    # Orthonormalize W_PK[2] via QR for exact Pythagorean OOB energy readout
    W2 = w_pk[2].astype(np.float64)  # [H, 256]
    Q_brane, _ = np.linalg.qr(W2)    # [H, 256] orthonormal columns
    mu2 = mu_x[2].astype(np.float64)  # [H]
    u_xeno_u = unit_norm_rows(u_xeno.astype(np.float32))  # [C, 256]

    per_pass_sae = []
    top5_ids_by_pass = []
    for p in range(P):
        hc = u_l17_5[:, p, :].astype(np.float64) - mu2[None, :]
        hc_n2 = np.maximum(np.sum(hc * hc, axis=1), 1e-12)
        in_brane = hc @ Q_brane  # [N, 256]
        explained = np.sum(in_brane * in_brane, axis=1) / hc_n2
        oob_amp = np.sqrt(np.maximum(0.0, 1.0 - explained))

        # Project into exact W_PK[2] coordinates and find top-5 native SAE features per token
        z = unit_norm_rows((hc @ W2).astype(np.float32))  # [N, 256]
        sims = z @ u_xeno_u.T  # [N, 16019]
        top5 = np.argpartition(-sims, kth=5, axis=1)[:, :5]
        # Sort top-5 properly per row
        row_idx = np.arange(N)[:, None]
        top5_vals = sims[row_idx, top5]
        order = np.argsort(-top5_vals, axis=1)
        top5 = top5[row_idx, order]
        top5_vals = top5_vals[row_idx, order]
        top5_ids_by_pass.append(top5)

        xeno_share_top1 = float(np.mean(is_xeno[top5[:, 0]] == 1))
        xeno_share_top5 = float(np.mean(is_xeno[top5] == 1))
        unique_top1 = int(len(np.unique(top5[:, 0])))
        # Most frequent top-1 concepts at this pass
        vals_u, cnts_u = np.unique(top5[:, 0], return_counts=True)
        freq_ord = np.argsort(-cnts_u)[:6]
        top_concepts = [
            {"name": c_names[int(vals_u[idx])], "xeno": bool(is_xeno[int(vals_u[idx])]),
             "count": int(cnts_u[idx])}
            for idx in freq_ord
        ]
        per_pass_sae.append({
            "pass": p,
            "oob_amp_mean": round(float(np.mean(oob_amp)), 4),
            "in_brane_var_frac": round(float(np.mean(explained)), 4),
            "top1_cos_mean": round(float(np.mean(top5_vals[:, 0])), 4),
            "xeno_share_top1": round(xeno_share_top1, 4),
            "xeno_share_top5": round(xeno_share_top5, 4),
            "unique_top1_concepts": unique_top1,
            "most_common_top1": top_concepts,
        })
        print(f"  [SAE L17_p{p}] OOB={np.mean(oob_amp)*100:.1f}% | top1_cos={np.mean(top5_vals[:,0]):.3f} | "
              f"xeno_top1={xeno_share_top1*100:.1f}% (top5={xeno_share_top5*100:.1f}%) | "
              f"unique_top1={unique_top1}", flush=True)

    # Concept persistence (Jaccard of top-5 SAE features between pass p-1 and pass p) & turnover!
    turnover = []
    for p in range(1, P):
        prev5 = top5_ids_by_pass[p - 1]
        cur5 = top5_ids_by_pass[p]
        top1_same = float(np.mean(prev5[:, 0] == cur5[:, 0]))
        jacc = []
        for i in range(N):
            s0 = set(prev5[i].tolist())
            s1 = set(cur5[i].tolist())
            jacc.append(len(s0 & s1) / max(len(s0 | s1), 1))
        # Also project the pass DELTA itself onto the SAE concept atlas!
        dp = (u_l17_5[:, p, :] - u_l17_5[:, p - 1, :]).astype(np.float64)
        dp_n2 = np.maximum(np.sum(dp * dp, axis=1), 1e-12)
        dp_in = dp @ Q_brane
        dp_oob = float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - np.sum(dp_in * dp_in, axis=1) / dp_n2))))
        z_dp = unit_norm_rows((dp @ W2).astype(np.float32))
        sims_dp = z_dp @ u_xeno_u.T
        dp_top1 = np.argmax(sims_dp, axis=1)
        dp_xeno = float(np.mean(is_xeno[dp_top1] == 1))
        turnover.append({
            "transition": f"p{p-1}->p{p}",
            "top1_concept_retention": round(top1_same, 4),
            "top5_jaccard_retention": round(float(np.mean(jacc)), 4),
            "delta_oob_amp_mean": round(dp_oob, 4),
            "delta_xeno_share_top1": round(dp_xeno, 4),
        })
        print(f"  [Turnover p{p-1}->p{p}] top1_keep={top1_same*100:.1f}% | top5_Jacc={np.mean(jacc)*100:.1f}% | "
              f"Δ_OOB={dp_oob*100:.1f}% | Δ_xeno={dp_xeno*100:.1f}%", flush=True)

    out["sae_by_pass"] = per_pass_sae
    out["sae_turnover"] = turnover
    return out


# ── Phase 3 (Zero-VRAM Offline): Cached Inkling Multi-Role Loop Hierarchy & Compression ────────────


def run_offline_potemkin_loop_study(
    potemkin_dir: Path,
    sae_pack_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Zero-VRAM empirical study on cached Inkling-2-Mini 1,064 multi-role concept trajectories
    at taps [V5 (L5 pre-loop), V23 (L11p1 pass 1), V41 (L17p2 pass 2), V47 (Final)]:
      1. Higher-Order Concept vs Role vs Domain eta^2 across loop depth
      2. Weight-Space (anchor/define) <-> KV-Context-Space (implicit) alignment across loops
         (plus comparison vs unlooped Qwen4 and looped Choir!)
      3. Native 16,019 SAE verbal vs xeno (xi) activation shift & OOB energy across taps
      4. Concept-disjoint (24 train / 7 unseen test concepts) Weight-Effect Compression
         benchmark on V5->V23, V23->V41 (full loop transition!), and V41->V47, broken down
         by role (weight-space anchor/define vs KV-space implicit/classify/edit/generate)!
    """
    print("\n================ OFFLINE POTEMKIN LOOP-CONCEPT & CIRCUIT-ATOM STUDY (CPU) ================", flush=True)
    manifest = json.loads((potemkin_dir / "manifest.json").read_text())
    items = manifest["prompt_items"]
    concepts = np.array([it["concept"] for it in items])
    domains = np.array([it["domain"] for it in items])
    roles = np.array([it["role"] for it in items])

    d_ink = np.load(potemkin_dir / "inkling_residuals.npz", allow_pickle=True)
    res_ink = d_ink["residuals"].astype(np.float32)  # [1064, 4, 2304]
    tap_layers = d_ink["layers"].tolist()
    tap_names = ["V5_L5_preloop", "V23_L11p1_loop1", "V41_L17p2_loop2", "V47_final"]
    N, T, H = res_ink.shape
    u_ink = np.stack([unit_norm_rows(res_ink[:, t, :]) for t in range(T)], axis=1)

    # 1. Decomposition of variance across loop order: Concept (31) vs Domain (3) vs Role (6)
    print(f"\n[3A] Inkling-2-Mini (N={N}, taps={tap_layers}): Abstraction Hierarchy Across Loops:", flush=True)
    hierarchy_rows = []
    # Pre-index anchor/define centroids vs implicit/operational instances per concept
    uniq_concepts = sorted(set(concepts.tolist()))
    for t in range(T):
        x = u_ink[:, t, :]
        eta_concept = domain_separability_ratio(x, concepts)
        eta_domain = domain_separability_ratio(x, domains)
        eta_role = domain_separability_ratio(x, roles)
        erank, top1 = spectral_erank_and_top1(x)

        # Weight-Space (anchor+define) <-> KV-Context-Space (implicit) alignment:
        # Mean cosine of each `implicit` instance (which NEVER names the concept!) to its
        # own concept's `anchor+define` centroid vs other concepts' centroids (exact 31-way retrieval & margin!)
        c_centroids = []
        for c in uniq_concepts:
            m_ws = (concepts == c) & ((roles == "anchor") | (roles == "define"))
            c_centroids.append(unit_norm_rows(x[m_ws].mean(axis=0, keepdims=True))[0])
        C_mat = np.stack(c_centroids, axis=0)  # [31, H]
        c_to_i = {c: i for i, c in enumerate(uniq_concepts)}

        role_align: dict[str, dict[str, float]] = {}
        for rname in ["implicit", "classify", "edit", "generate", "define"]:
            m_r = roles == rname
            if not np.any(m_r):
                continue
            xr = x[m_r]
            cr = np.array([c_to_i[c] for c in concepts[m_r]])
            # Leave-self-out for define is approximate; for implicit/classify/edit/generate strictly disjoint!
            sims = xr @ C_mat.T  # [Nr, 31]
            true_sim = sims[np.arange(len(xr)), cr]
            # Mean off-diagonal sim
            mask_other = np.ones_like(sims, dtype=bool)
            mask_other[np.arange(len(xr)), cr] = False
            other_mean = np.sum(sims * mask_other, axis=1) / (len(uniq_concepts) - 1)
            margin = true_sim - other_mean
            top1_acc = float(np.mean(np.argmax(sims, axis=1) == cr))
            top5_acc = float(np.mean([cr[i] in np.argsort(-sims[i])[:5] for i in range(len(xr))]))
            role_align[rname] = {
                "mean_true_cos": round(float(np.mean(true_sim)), 4),
                "margin_vs_other": round(float(np.mean(margin)), 4),
                "top1_31way_acc": round(top1_acc, 4),
                "top5_31way_acc": round(top5_acc, 4),
            }

        row = {
            "tap": tap_names[t], "layer": tap_layers[t],
            "eta2_concept31": round(eta_concept, 4),
            "eta2_domain3": round(eta_domain, 4),
            "eta2_role6": round(eta_role, 4),
            "concept_to_role_ratio": round(eta_concept / max(eta_role, 1e-6), 3),
            "erank": round(erank, 2),
            "top1_var_share": round(top1, 4),
            "ws_to_role_alignment": role_align,
        }
        hierarchy_rows.append(row)
        imp = role_align["implicit"]
        cls = role_align["classify"]
        print(f"  {tap_names[t]:18s} | concept η²={eta_concept:.4f}, domain η²={eta_domain:.4f}, role η²={eta_role:.4f} "
              f"(C/R={row['concept_to_role_ratio']:.2f}) | implicit→WS top1={imp['top1_31way_acc']*100:.1f}% "
              f"(margin={imp['margin_vs_other']:+.4f}) | classify→WS top1={cls['top1_31way_acc']*100:.1f}%", flush=True)

    # 2. Cross-Architecture Comparison: Inkling (3-loop) vs Choir (4-loop toroid) vs Qwen4 (unlooped 40L)
    print("\n[3B] Cross-Model Comparison — Implicit (KV-Context) -> Weight-Space Concept Alignment Across Depth:", flush=True)
    cross_arch: dict[str, Any] = {}
    for mkey in ["inkling", "choir", "qwen4", "cascade"]:
        mp = potemkin_dir / f"{mkey}_residuals.npz"
        if not mp.exists():
            continue
        dm = np.load(mp, allow_pickle=True)
        rm = dm["residuals"].astype(np.float32)
        tl = dm["layers"].tolist()
        m_rows = []
        for t in range(rm.shape[1]):
            x = unit_norm_rows(rm[:, t, :])
            c_cents = np.stack([
                unit_norm_rows(x[(concepts == c) & ((roles == "anchor") | (roles == "define"))].mean(axis=0, keepdims=True))[0]
                for c in uniq_concepts
            ], axis=0)
            m_imp = roles == "implicit"
            xr = x[m_imp]
            cr = np.array([uniq_concepts.index(c) for c in concepts[m_imp]])
            sims = xr @ c_cents.T
            true_s = sims[np.arange(len(xr)), cr]
            mask_o = np.ones_like(sims, dtype=bool)
            mask_o[np.arange(len(xr)), cr] = False
            marg = float(np.mean(true_s - np.sum(sims * mask_o, axis=1) / (len(uniq_concepts) - 1)))
            t1 = float(np.mean(np.argmax(sims, axis=1) == cr))
            ec = domain_separability_ratio(x, concepts)
            er = domain_separability_ratio(x, roles)
            m_rows.append({
                "tap_idx": t, "layer": tl[t],
                "implicit_top1": round(t1, 4), "implicit_margin": round(marg, 4),
                "eta2_concept": round(ec, 4), "eta2_role": round(er, 4),
            })
        cross_arch[mkey] = m_rows
        print(f"  {mkey:8s}: " + " -> ".join(
            f"L{r['layer']}:imp={r['implicit_top1']*100:.1f}%(C/R={r['eta2_concept']/max(r['eta2_role'],1e-6):.2f})"
            for r in m_rows
        ), flush=True)

    # 3. Native 16,019 SAE Brane Projection across Inkling's 4 taps (using each tap's own fitted W_PK!)
    sae_tap_summary = []
    if sae_pack_path.exists():
        print("\n[3C] Inkling Native 16,019 SAE Pack (Matched Tap W_PK) — OOB & Verbal vs Xeno (ξ) Shift:", flush=True)
        with sae_pack_path.open("rb") as f:
            assert f.read(4) == b"XBRN"
            ver, C, K, T_pk, H_pk, _flags, meta_len = struct.unpack("<7I", f.read(28))
            _taps = struct.unpack(f"<{T_pk}i", f.read(4 * T_pk))
            _pcos = np.frombuffer(f.read(4 * T_pk), dtype=np.float32).copy()
            f.seek(4 * C * 3, 1)
            u_xeno = unit_norm_rows(np.frombuffer(f.read(4 * C * K), dtype=np.float32).reshape(C, K).copy())
            mu_x = np.frombuffer(f.read(4 * T_pk * H_pk), dtype=np.float32).reshape(T_pk, H_pk).copy()
            w_pk = np.frombuffer(f.read(4 * T_pk * H_pk * K), dtype=np.float32).reshape(T_pk, H_pk, K).copy()
            _mu_t = np.frombuffer(f.read(4 * T_pk * K), dtype=np.float32).reshape(T_pk, K).copy()
            meta = json.loads(f.read(meta_len).decode("utf-8")) if meta_len > 0 else {}
        is_xeno = np.array([int(c.get("x", 0)) for c in meta.get("concepts", [])], dtype=np.int32)
        top5_by_t = []
        for t in range(min(T, T_pk)):
            W_t = w_pk[t].astype(np.float64)
            Q_t, _ = np.linalg.qr(W_t)
            hc = u_ink[:, t, :].astype(np.float64) - mu_x[t].astype(np.float64)[None, :]
            hc_n2 = np.maximum(np.sum(hc * hc, axis=1), 1e-12)
            in_b = hc @ Q_t
            expl = np.sum(in_b * in_b, axis=1) / hc_n2
            oob = np.sqrt(np.maximum(0.0, 1.0 - expl))
            z = unit_norm_rows((hc @ W_t).astype(np.float32))
            sims = z @ u_xeno.T
            top5 = np.argpartition(-sims, kth=5, axis=1)[:, :5]
            ri = np.arange(N)[:, None]
            tv = sims[ri, top5]
            ord5 = np.argsort(-tv, axis=1)
            top5 = top5[ri, ord5]
            tv = tv[ri, ord5]
            top5_by_t.append(top5)

            # Separate OOB & xeno for weight-space (anchor/define) vs KV-context (implicit)
            m_ws = (roles == "anchor") | (roles == "define")
            m_imp = roles == "implicit"
            srow = {
                "tap": tap_names[t],
                "oob_all": round(float(np.mean(oob)), 4),
                "oob_weight_space_roles": round(float(np.mean(oob[m_ws])), 4),
                "oob_implicit_kv_role": round(float(np.mean(oob[m_imp])), 4),
                "xeno_top1_all": round(float(np.mean(is_xeno[top5[:, 0]] == 1)), 4),
                "xeno_top1_ws": round(float(np.mean(is_xeno[top5[m_ws, 0]] == 1)), 4),
                "xeno_top1_implicit": round(float(np.mean(is_xeno[top5[m_imp, 0]] == 1)), 4),
                "unique_top1": int(len(np.unique(top5[:, 0]))),
            }
            sae_tap_summary.append(srow)
            print(f"  {tap_names[t]:18s} | OOB all={srow['oob_all']*100:.1f}% (WS={srow['oob_weight_space_roles']*100:.1f}%, "
                  f"KV-imp={srow['oob_implicit_kv_role']*100:.1f}%) | "
                  f"xeno_ξ top1 all={srow['xeno_top1_all']*100:.1f}% (WS={srow['xeno_top1_ws']*100:.1f}%, "
                  f"KV-imp={srow['xeno_top1_implicit']*100:.1f}%)", flush=True)

    # 4. Concept-Disjoint Weight-Effect Compression Benchmark on Inkling's Loop Transitions (CPU!)
    # Split 24 train concepts / 7 strictly unseen test concepts (stratified across 3 domains)
    print("\n[3D] Concept-Disjoint Weight-Effect Compression (24 Train / 7 Unseen Test Concepts, CPU):", flush=True)
    test_concepts = {
        "Pareto Optimality", "Zero-Sum Game",          # Game Theory (2/9)
        "Hyperbaton", "Enthymeme", "Paradox",          # Literature (3/11)
        "Endowment Effect", "Catastrophizing",         # Psych Bias (2/11)
    }
    te_mask = np.array([c in test_concepts for c in concepts])
    tr_mask = ~te_mask
    print(f"  Split: train={int(tr_mask.sum())} items (24 concepts), held-out test={int(te_mask.sum())} items (7 unseen concepts)", flush=True)

    device = torch.device("cpu")
    torch.manual_seed(2026)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    # Transitions across Inkling's loop stages:
    transitions = [
        ("V5_to_V23_prelude_to_loop1", u_ink[:, 0, :], u_ink[:, 1, :] - u_ink[:, 0, :]),
        ("V23_to_V41_loop1_to_loop2", u_ink[:, 1, :], u_ink[:, 2, :] - u_ink[:, 1, :]),
        ("V41_to_V47_loop2_to_final", u_ink[:, 2, :], u_ink[:, 3, :] - u_ink[:, 2, :]),
    ]
    comp_results: dict[str, Any] = {}
    role_te = roles[te_mask]
    for tname, X_all, Y_all in transitions:
        print(f"\n  -- Transition: {tname} --", flush=True)
        X_tr = torch.from_numpy(X_all[tr_mask]).to(device)
        Y_tr = torch.from_numpy(Y_all[tr_mask]).to(device)
        X_te = torch.from_numpy(X_all[te_mask]).to(device)
        Y_te_np = Y_all[te_mask]

        rt: dict[str, Any] = {}
        rt["0_identity"] = eval_predictions(Y_te_np, np.zeros_like(Y_te_np), role_te)
        mu_y = Y_all[tr_mask].mean(axis=0, keepdims=True)
        rt["1_static_mean_pin"] = eval_predictions(Y_te_np, np.repeat(mu_y, len(Y_te_np), axis=0), role_te)

        m_lin = LinearControlBraneOp(H, rank=64).to(device)
        pred_lin = train_operator(m_lin, X_tr, Y_tr, X_te, steps=450, batch_size=256, lr=4e-3)
        rt["2_linear_cbrane_r64"] = eval_predictions(Y_te_np, pred_lin, role_te)
        rt["2_linear_cbrane_r64"]["params"] = int(sum(p.numel() for p in m_lin.parameters()))

        m_nl = NonlinearControlBraneOp(H, rank=64).to(device)
        pred_nl = train_operator(m_nl, X_tr, Y_tr, X_te, steps=450, batch_size=256, lr=4e-3)
        rt["3_nonlinear_cbrane_r64"] = eval_predictions(Y_te_np, pred_nl, role_te)
        rt["3_nonlinear_cbrane_r64"]["params"] = int(sum(p.numel() for p in m_nl.parameters()))

        m_tc = SparseTranscoderOp(H, n_atoms=256, top_k=16).to(device)
        pred_tc = train_operator(m_tc, X_tr, Y_tr, X_te, steps=550, batch_size=256, lr=4e-3)
        rt["4_sparse_transcoder_256k16"] = eval_predictions(Y_te_np, pred_tc, role_te)
        rt["4_sparse_transcoder_256k16"]["params"] = int(sum(p.numel() for p in m_tc.parameters()))

        m_bank = DynamicCircuitAtomBank(H, n_atoms=16, rank=16, top_k=4).to(device)
        pred_bank = train_operator(m_bank, X_tr, Y_tr, X_te, steps=600, batch_size=256, lr=4e-3, load_bal_w=0.02)
        rt["5_circuit_atom_bank_16x16k4"] = eval_predictions(Y_te_np, pred_bank, role_te)
        np_bank = int(sum(p.numel() for p in m_bank.parameters()))
        rt["5_circuit_atom_bank_16x16k4"]["params"] = np_bank
        rt["5_circuit_atom_bank_16x16k4"]["bf16_mb"] = round(np_bank * 2 / (1024 * 1024), 2)

        # Role specialization purity of the 16 circuit atoms!
        m_bank.eval()
        with torch.no_grad():
            _, w_te, g_te = m_bank(X_te, return_routing=True)
            w_np = w_te.numpy()
        rnames = sorted(set(role_te.tolist()))
        r_mat = np.stack([w_np[role_te == r].mean(axis=0) for r in rnames], axis=0)
        purity = r_mat.max(axis=0) / np.maximum(r_mat.sum(axis=0), 1e-8)
        rt["5_circuit_atom_bank_16x16k4"]["active_atoms"] = int(np.sum(w_np.mean(axis=0) > 0.01))
        rt["5_circuit_atom_bank_16x16k4"]["mean_role_purity"] = round(float(np.mean(purity)), 3)
        rt["5_circuit_atom_bank_16x16k4"]["max_role_purity"] = round(float(np.max(purity)), 3)
        rt["5_circuit_atom_bank_16x16k4"]["atom_top_roles"] = [
            {"atom": a, "top_role": rnames[int(np.argmax(r_mat[:, a]))],
             "purity": round(float(purity[a]), 3), "mass": round(float(w_np[:, a].mean()), 4)}
            for a in range(m_bank.n_atoms)
        ]

        if tname == "V23_to_V41_loop1_to_loop2":
            ode = simulate_ode_loop_stability(m_bank, X_te, steps_list=[1, 2, 4, 6, 8])
            rt["5_circuit_atom_bank_16x16k4"]["ode_loop_stability"] = ode
            print("    [Circuit-Atom Bank Euler ODE stability]: " + " | ".join(
                f"{k}: sig1={v['final_step_sigma_est']:.3f}" +
                (f" r={v['last_contraction_r']:.3f} osc={v['last_osc_cos']:+.3f}" if v["last_contraction_r"] is not None else "")
                for k, v in ode.items()
            ), flush=True)

        for km, vm in rt.items():
            bd = vm["by_domain"]  # keyed by role here!
            imp_r2 = bd.get("implicit", {}).get("r2", float("nan"))
            def_r2 = bd.get("define", {}).get("r2", float("nan"))
            cls_r2 = bd.get("classify", {}).get("r2", float("nan"))
            print(f"    {km:28s} | All R²={vm['r2']:+.4f} cos={vm['cos_mean']:+.4f} | "
                  f"define={def_r2:+.3f} classify={cls_r2:+.3f} implicit={imp_r2:+.3f}", flush=True)
        comp_results[tname] = rt

    out_obj = {
        "inkling_loop_hierarchy": hierarchy_rows,
        "cross_arch_implicit_to_ws": cross_arch,
        "sae_tap_summary": sae_tap_summary,
        "concept_disjoint_compression": comp_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "offline_potemkin_loop_study.json"
    p_out.write_text(json.dumps(out_obj, indent=2))
    print(f"\n[saved] Offline study -> {p_out}", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Loop Instability & Dynamic Circuit-Atom Lab")
    ap.add_argument("--url", default="http://127.0.0.1:8010", help="Autobrane server base URL")
    ap.add_argument("--model", default="inkling", help="Target model key")
    ap.add_argument("--out-dir", default="results/inkling_loop_audit", help="Output directory")
    ap.add_argument("--passes", default="3,4,5", help="Comma-separated loop pass counts to sweep")
    ap.add_argument("--jacobian-rank", type=int, default=8, help="JVP probe rank")
    ap.add_argument("--skip-phase1", action="store_true", help="Reuse cached npz and only run Phase 2")
    ap.add_argument("--skip-jacobian", action="store_true", help="Skip JVP Jacobian probes in Phase 1")
    ap.add_argument("--offline-potemkin", action="store_true",
                    help="Zero-VRAM CPU study on cached results/potemkin_mating/inkling_residuals.npz")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.offline_potemkin:
        run_offline_potemkin_loop_study(
            Path("results/potemkin_mating"),
            Path("/home/m/.local/share/autobrane/autobrane/inkling-native-sae-16019.bin"),
            out_dir,
        )
        return
    passes_list = [int(x.strip()) for x in args.passes.split(",") if x.strip()]

    summary_path = out_dir / "audit_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists() and args.skip_phase1:
        summary = json.loads(summary_path.read_text())

    if not args.skip_phase1:
        summary["phase1_live_audit"] = run_phase1_live_audit(
            args.url, args.model, out_dir, passes_list,
            jacobian_rank=args.jacobian_rank,
            skip_jacobian=args.skip_jacobian,
        )
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"\n[saved] Phase 1 report -> {summary_path}", flush=True)

    summary["phase2_circuit_atoms"] = run_phase2_offline_circuits(out_dir)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[done] Full report saved -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
