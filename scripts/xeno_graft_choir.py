#!/usr/bin/env python3
"""
Xeno-Graft: 5-Frontier-Architecture Conceptual Relationship Transfer -> Choir-1.15B
===================================================================================
Transfers the frozen 256D 5-Frontier-Family Xenobrane consensus
(Meta Muse Glimmer 1.5 + DeepSeek-V4.1 763B + Mistral NemoChonk-95B +
 NVIDIA Cascade-3-30B + Qwen4-35B; Choir EXCLUDED) into Choir-1.15B (Trunk, N=4)
across 10,000 Full Human Knowledge concepts (8,500 train / 1,500 strictly held-out).

Evaluates BOTH:
  Part A — Zero-Backprop Inference-Time Conceptual Steering (at Choir's pre-coda hub):
    1. baseline
    2. inf_random_null      (norm-matched random 256D orthogonal rotation)
    3. inf_global_ot        (global 256D Bures-Wasserstein OT)
    4. inf_local_chart_10k  (NEW: non-linear kNN/RBF Local-Chart 8.5K Atlas Control-Brane!)

  Part B — Weight-Space Cross-Tokenizer Xeno-LoRA Geometric Distillation
           (Rank-32 LoRA on Choir's 6 shared Toroid core layers, exact matched budget
            on the SAME 8,500 short concept prompts — ZERO overlap with eval benchmarks!):
    5. lora_ce_only         (CE + KL anchor control — pure text exposure)
    6. lora_random_geom     (CE + KL anchor + geometric loss on RANDOMLY PERMUTED targets)
    7. lora_xeno_graft      (CE + KL anchor + 5-Frontier Xenobrane Cosine + Gram Matrix loss!)
    8. lora_xeno_pure_geom  (ZERO text CE loss! Pure KL anchor + 5-Frontier Xenobrane Geometry!)

Objective Evaluation Suite (100% Zero-Shot, Never Touched During Training):
  - Held-Out 1,500 Unseen Concepts: Cosine to 5-Frontier Xenobrane, MNN@25, Linear CKA
  - 7 Zero-Shot Science & Reasoning Benchmarks (3,570 multiple-choice items + exact paired McNemar):
      SciQ (500), OpenBookQA (500), ARC-Easy (500), ARC-Challenge (500),
      PIQA (500), WinoGrande (500), MMLU-57 (570)
  - Language Modeling Safety Check: WikiText-103 Test BPB
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/home/m/Code/Choir/choir800m")
sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
from control_brane_lab import load_xbrn_v1, sym_mat_pow
from model import Choir800M, Choir800MConfig


# ── Benchmark Suite Caching (Exact byte-identical lm-eval zero-shot templates) ─────────────────────


def build_or_load_7task_suite(cache_path: Path) -> Tuple[Dict[str, List[dict]], str]:
    ext_path = Path("/home/m/Code/Choir/results/benchmarks/extended_benchmarks_cache.json")
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    wt_text = ext["wikitext103_text"]

    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8")), wt_text

    from datasets import load_dataset

    print("[bench] Building deterministic 7-task zero-shot benchmark suite (3,570 items)...", flush=True)
    rng = random.Random(2026)
    suite: Dict[str, List[dict]] = {}
    suite["sciq"] = ext["sciq"]
    suite["openbookqa"] = ext["openbookqa"]

    # ARC-Easy (500)
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    items = []
    for i in idxs[:500]:
        ex = ds[i]
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        items.append({"ctx": f"Question: {ex['question']}\nAnswer:", "choices": [" " + t for t in texts], "ans": labels.index(ex["answerKey"]), "norm": True})
    suite["arc_easy"] = items

    # ARC-Challenge (500)
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    items = []
    for i in idxs[:500]:
        ex = ds[i]
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        items.append({"ctx": f"Question: {ex['question']}\nAnswer:", "choices": [" " + t for t in texts], "ans": labels.index(ex["answerKey"]), "norm": True})
    suite["arc_challenge"] = items

    # PIQA (500)
    try:
        ds = load_dataset("baber/piqa", split="validation")
    except Exception:
        ds = load_dataset("lighteval/piqa", split="validation")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    items = []
    for i in idxs[:500]:
        ex = ds[i]
        items.append({"ctx": f"Question: {ex['goal']}\nAnswer:", "choices": [" " + ex["sol1"], " " + ex["sol2"]], "ans": int(ex["label"]), "norm": True})
    suite["piqa"] = items

    # WinoGrande (500)
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    items = []
    for i in idxs[:500]:
        ex = ds[i]
        sent = ex["sentence"]
        if "_" not in sent:
            continue
        pre, post = sent.split("_", 1)
        items.append({"winogrande": True, "ctxs": [pre + ex["option1"], pre + ex["option2"]], "cont": post, "ans": int(ex["answer"]) - 1, "norm": False})
    suite["winogrande"] = items

    # MMLU (balanced 10/subject x 57 = 570)
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: Dict[str, List[dict]] = {}
    for ex in ds:
        by_subj.setdefault(ex["subject"], []).append(ex)
    mmlu_items = []
    letters = ["A", "B", "C", "D"]
    for subj in sorted(by_subj.keys()):
        exs = list(by_subj[subj])
        rng.shuffle(exs)
        for ex in exs[:10]:
            opts = "\n".join(f"{letters[k]}. {ex['choices'][k]}" for k in range(4))
            mmlu_items.append({
                "ctx": f"Question: {ex['question']}\n{opts}\nAnswer:",
                "choices": [f" {letters[k]}" for k in range(4)],
                "ans": int(ex["answer"]),
                "norm": False,
            })
    suite["mmlu"] = mmlu_items

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(suite), encoding="utf-8")
    print(f"[bench] Cached 7-task suite -> {cache_path} ({sum(len(v) for v in suite.values())} items)", flush=True)
    return suite, wt_text


# ── Exact Zero-Shot Scoring & Statistical Testing ──────────────────────────────────────────────────


def mcnemar_exact(base_flags: List[bool], cand_flags: List[bool]) -> Dict[str, Any]:
    gained = sum(1 for b, c in zip(base_flags, cand_flags) if (not b) and c)
    lost = sum(1 for b, c in zip(base_flags, cand_flags) if b and (not c))
    n_disc = gained + lost
    p = 1.0 if n_disc == 0 else float(stats.binomtest(gained, n_disc, 0.5, alternative="two-sided").pvalue)
    return {"gained": gained, "lost": lost, "net": gained - lost, "discordant": n_disc, "p_two_sided": round(p, 6)}


@torch.no_grad()
def score_continuations(
    forward_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    tok,
    pairs: List[Tuple[str, str]],
    device: torch.device,
    batch_size: int = 16,
    max_len: int = 512,
) -> List[Tuple[float, float]]:
    encoded = []
    for ctx, cont in pairs:
        c_ids = tok.encode(ctx, add_special_tokens=False)
        t_ids = tok.encode(cont, add_special_tokens=False)
        if not t_ids:
            t_ids = [tok.eos_token_id or 0]
        full = c_ids + t_ids
        if len(full) > max_len:
            trim = len(full) - max_len
            full = full[trim:]
            c_len = max(1, len(c_ids) - trim)
        else:
            c_len = len(c_ids)
        encoded.append((full, c_len, max(1, len(cont.strip()))))

    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    out: List[Tuple[float, float]] = [(0.0, 0.0)] * len(encoded)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    for a in range(0, len(order), batch_size):
        chunk = order[a : a + batch_size]
        smax = max(len(encoded[i][0]) for i in chunk)
        x = torch.zeros((len(chunk), smax), dtype=torch.long, device=device)
        for bi, idx in enumerate(chunk):
            ids = encoded[idx][0]
            x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = forward_logits_fn(x)
        for bi, idx in enumerate(chunk):
            ids, c_len, ch_len = encoded[idx]
            start = max(1, c_len)
            end = len(ids)
            if start >= end:
                out[idx] = (-1e9, -1e9)
                continue
            tgt = torch.tensor(ids[start:end], dtype=torch.long, device=device)
            lp = F.log_softmax(logits[bi, start - 1 : end - 1].float(), dim=-1).gather(1, tgt[:, None]).squeeze(1).sum().item()
            out[idx] = (float(lp), float(lp) / float(ch_len))
    return out


@torch.no_grad()
def eval_wikitext_bpb(forward_logits_fn, tok, text: str, device: torch.device, seq_len: int = 512) -> float:
    ids = tok.encode(text[:60000], add_special_tokens=False)
    n_bytes = len(text[:60000].encode("utf-8"))
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    total_nll = 0.0
    total_toks = 0
    for i in range(0, len(ids) - 1, seq_len):
        chunk = ids[i : i + seq_len + 1]
        if len(chunk) < 8:
            break
        x = torch.tensor(chunk[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(chunk[1:], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = forward_logits_fn(x)[0].float()
        total_nll += float(F.cross_entropy(logits, y, reduction="sum").item())
        total_toks += len(y)
    # Exact bits per UTF-8 byte
    return round((total_nll / math.log(2.0)) / max(1, n_bytes), 4)


def eval_full_suite(
    name: str,
    forward_logits_fn,
    tok,
    suite: Dict[str, List[dict]],
    wt_text: str,
    device: torch.device,
    bs: int = 16,
) -> Dict[str, Any]:
    t0 = time.time()
    res: Dict[str, Any] = {"tasks": {}, "flags_by_task": {}, "all_flags": []}
    accs = []
    sr6_tasks = ["sciq", "openbookqa", "arc_easy", "arc_challenge", "piqa", "winogrande"]
    sr6_accs = []
    for task, items in suite.items():
        pairs, offsets = [], []
        for it in items:
            offsets.append(len(pairs))
            if it.get("winogrande"):
                for c in it["ctxs"]:
                    pairs.append((c, it["cont"]))
            else:
                for ch in it["choices"]:
                    pairs.append((it["ctx"], ch))
        scores = score_continuations(forward_logits_fn, tok, pairs, device, batch_size=bs)
        flags = []
        for ii, it in enumerate(items):
            off = offsets[ii]
            n_ch = 2 if it.get("winogrande") else len(it["choices"])
            use_norm = it.get("norm", False)
            vals = [scores[off + k][1 if use_norm else 0] for k in range(n_ch)]
            flags.append(int(np.argmax(vals)) == it["ans"])
        acc = round(100.0 * sum(flags) / len(flags), 2)
        res["tasks"][task] = {"acc": acc, "correct": sum(flags), "n": len(flags)}
        res["flags_by_task"][task] = flags
        res["all_flags"].extend(flags)
        accs.append(acc)
        if task in sr6_tasks:
            sr6_accs.append(acc)
    res["avg_7"] = round(float(np.mean(accs)), 2)
    res["sr_6"] = round(float(np.mean(sr6_accs)), 2)
    res["total_correct"] = sum(res["all_flags"])
    res["total_n"] = len(res["all_flags"])
    res["wt103_bpb"] = eval_wikitext_bpb(forward_logits_fn, tok, wt_text, device)
    print(
        f"  [EVAL] {name:24s} | SR-6={res['sr_6']:5.2f}% | AVG-7={res['avg_7']:5.2f}% "
        f"({res['total_correct']}/{res['total_n']}) | SciQ={res['tasks']['sciq']['acc']:5.2f} "
        f"OBQA={res['tasks']['openbookqa']['acc']:5.2f} ARC-E={res['tasks']['arc_easy']['acc']:5.2f} "
        f"ARC-C={res['tasks']['arc_challenge']['acc']:5.2f} MMLU={res['tasks']['mmlu']['acc']:5.2f} "
        f"| WT-BPB={res['wt103_bpb']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


# ── Choir Pre-Coda Forward Wrapper & Held-Out Conceptual Geometry Measurement ──────────────────────


def forward_choir_with_core_hook(
    model: Choir800M,
    input_ids: torch.Tensor,
    n_passes: int = 4,
    core_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Choir Trunk (N=4), optionally apply an inference-time operator at h_core_out, return (logits, h_core_out)."""
    cfg = model.cfg
    B, S = input_ids.shape
    dev = input_ids.device
    cos, sin = model._get_rope(S, dev)

    h = model.embed_tokens(input_ids)
    h = model._run_range(h, 0, cfg.pre_layers, cos, sin, "trunk", None, False)
    x0 = h
    c0, c1 = cfg.pre_layers, cfg.pre_layers + cfg.core_layers
    h_prev = model._run_range(x0, c0, c1, cos, sin, "trunk", None, False)
    if n_passes >= 2:
        dt = 1.0 / float(n_passes - 1)
        for p in range(1, n_passes):
            phi = model._phase_basis(max(0.0, min(1.0, float(p) * dt)), dev)
            alpha = dt * torch.sigmoid(model.nat_gate_base + torch.mv(model.nat_gate_phase, phi))
            pv = torch.mv(model.nat_phase_proj, phi)
            hc = model._torus_inject(h_prev, x0, pv)
            hc = model._run_range(hc, c0, c1, cos, sin, "trunk", None, False)
            h_prev = ((1.0 - alpha) * h_prev.float() + alpha * hc.float()).to(h_prev.dtype)

    h_core = h_prev
    if core_transform is not None:
        h_core = core_transform(h_core)

    h_out = model._run_range(h_core, c1, cfg.num_layers, cos, sin, "trunk", None, False)
    from model import rms_norm

    h_norm = rms_norm(h_out, model.norm, cfg.norm_eps)
    logits = F.linear(h_norm, model.embed_tokens.weight.to(h_norm.dtype))
    return logits, h_core


@torch.no_grad()
def extract_choir_concept_vecs(
    model: Choir800M,
    tok,
    prompts: List[str],
    device: torch.device,
    n_passes: int = 4,
    batch_size: int = 32,
    core_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> np.ndarray:
    """Mean-pooled h_core_out across all non-pad tokens for each concept prompt."""
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    encoded = [tok.encode(p, add_special_tokens=False)[:128] for p in prompts]
    out = np.zeros((len(prompts), model.cfg.hidden_size), dtype=np.float32)
    for a in range(0, len(prompts), batch_size):
        chunk = encoded[a : a + batch_size]
        smax = max(len(ids) for ids in chunk)
        x = torch.zeros((len(chunk), smax), dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), smax), dtype=torch.float32, device=device)
        for bi, ids in enumerate(chunk):
            x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[bi, : len(ids)] = 1.0
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _, h_core = forward_choir_with_core_hook(model, x, n_passes=n_passes, core_transform=core_transform)
        # Mean pool over real tokens
        hf = h_core.float()
        pooled = (hf * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        out[a : a + len(chunk)] = pooled.cpu().numpy()
    return out


def eval_heldout_geometry(
    H_te: np.ndarray,
    U_xeno_te: np.ndarray,
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
) -> Dict[str, float]:
    X = H_te.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Xc = X - mu_tr[None, :]
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    Z = Xc @ W_pk.astype(np.float64)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    U = U_xeno_te.astype(np.float64)
    cos_te = float((Z * U).sum(axis=1).mean())

    # Held-out 25-NN overlap (MNN@25)
    S_c = Z @ Z.T
    S_x = U @ U.T
    np.fill_diagonal(S_c, -2.0)
    np.fill_diagonal(S_x, -2.0)
    nn_c = np.argpartition(-S_c, 25, axis=1)[:, :25]
    nn_x = np.argpartition(-S_x, 25, axis=1)[:, :25]
    mnn = float(np.mean([len(set(a) & set(b)) / 25.0 for a, b in zip(nn_c, nn_x)]))

    # Linear CKA on centered matrices
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Uc = U - U.mean(axis=0, keepdims=True)
    hsic = float(np.sum((Zc.T @ Uc) ** 2))
    denom = math.sqrt(float(np.sum((Zc.T @ Zc) ** 2)) * float(np.sum((Uc.T @ Uc) ** 2))) + 1e-12
    cka = hsic / denom
    return {"heldout_cos": round(cos_te, 4), "heldout_mnn25": round(mnn, 4), "heldout_cka": round(cka, 4)}


# ── Part A: Inference-Time Operators (Global OT, Local-Chart 10K Atlas, Random Null) ───────────────


def build_inference_operators(
    H_tr: np.ndarray,
    U_xeno_tr: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Callable]]:
    """Fit Plato's Key W_PK on 8,500 train concepts and build Global OT, Local-Chart 8.5K, and Random Null."""
    X = H_tr.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mu_tr = X.mean(axis=0)
    Xc = X - mu_tr[None, :]
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)

    # Ridge Plato's Key W_PK: Xc @ W_PK ≈ U_xeno
    H_dim = Xc.shape[1]
    A = Xc.T @ Xc + 10.0 * np.eye(H_dim)
    W_pk = np.linalg.solve(A, Xc.T @ U_xeno_tr.astype(np.float64))  # [2048, 256]
    # Right pseudoinverse W_pinv: Z @ W_pinv -> R^H
    W_pinv = np.linalg.solve(W_pk.T @ W_pk + 1e-2 * np.eye(256), W_pk.T)  # [256, 2048]

    Z_s = Xc @ W_pk  # [8500, 256]
    Z_s_unit = Z_s / np.maximum(np.linalg.norm(Z_s, axis=1, keepdims=True), 1e-8)
    Z_t = U_xeno_tr.astype(np.float64)

    # 1. Global 256D Bures-Wasserstein OT from Z_s_unit -> Z_t
    mu_s = Z_s_unit.mean(axis=0)
    mu_t = Z_t.mean(axis=0)
    cov_s = ((Z_s_unit - mu_s).T @ (Z_s_unit - mu_s)) / (len(Z_s_unit) - 1)
    cov_t = ((Z_t - mu_t).T @ (Z_t - mu_t)) / (len(Z_t) - 1)
    S_reg = 0.85 * cov_s + 0.15 * (np.trace(cov_s) / 256.0) * np.eye(256)
    T_reg = 0.85 * cov_t + 0.15 * (np.trace(cov_t) / 256.0) * np.eye(256)
    Sh = sym_mat_pow(S_reg, 0.5)
    Sih = sym_mat_pow(S_reg, -0.5)
    A_ot = Sih @ sym_mat_pow(Sh @ T_reg @ Sh, 0.5) @ Sih
    M_ot = (A_ot - np.eye(256)).astype(np.float32)
    d_ot = (mu_t - A_ot @ mu_s).astype(np.float32)

    # 2. Random orthogonal 256D null (norm-matched!)
    rng = np.random.default_rng(77777)
    Q, _ = np.linalg.qr(rng.standard_normal((256, 256)))
    Q = Q.astype(np.float32)
    M_null = Q @ M_ot @ Q.T
    d_null = Q @ d_ot

    # Torch tensors on device
    mu_t_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_pk_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)
    W_pinv_dev = torch.tensor(W_pinv, dtype=torch.float32, device=device)
    M_ot_dev = torch.tensor(M_ot, dtype=torch.float32, device=device)
    d_ot_dev = torch.tensor(d_ot, dtype=torch.float32, device=device)
    M_null_dev = torch.tensor(M_null, dtype=torch.float32, device=device)
    d_null_dev = torch.tensor(d_null, dtype=torch.float32, device=device)

    # 3. Local-Chart 8.5K Atlas (keys = Z_s_unit [8500, 256], values = local deficit delta = Z_t - Z_s_unit)
    keys_dev = torch.tensor(Z_s_unit, dtype=torch.float32, device=device)       # [8500, 256]
    deltas_dev = torch.tensor(Z_t - Z_s_unit, dtype=torch.float32, device=device)  # [8500, 256]

    def apply_delta_h(h: torch.Tensor, delta_z: torch.Tensor, alpha: float, max_ratio: float = 0.25) -> torch.Tensor:
        orig_dtype = h.dtype
        hf = h.float()
        h_norm = hf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dh = delta_z @ W_pinv_dev  # [B, S, H]
        # Scale delta into native residual norm units and clamp safely
        dh_scaled = dh * h_norm
        dh_norm = dh_scaled.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cap = max_ratio * h_norm
        dh_clamped = dh_scaled * torch.clamp(cap / dh_norm, max=1.0)
        return (hf + alpha * dh_clamped).to(orig_dtype)

    def make_global_fn(M_mat: torch.Tensor, d_vec: torch.Tensor, alpha: float):
        def _fn(h: torch.Tensor) -> torch.Tensor:
            hf = h.float()
            hu = hf / hf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hc = hu - mu_t_dev[None, None, :]
            hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z = hc @ W_pk_dev
            z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dz = z @ M_mat.T + d_vec[None, None, :]
            return apply_delta_h(h, dz, alpha)
        return _fn

    def make_local_chart_fn(alpha: float, top_k: int = 32, temp: float = 0.08):
        def _fn(h: torch.Tensor) -> torch.Tensor:
            hf = h.float()
            hu = hf / hf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hc = hu - mu_t_dev[None, None, :]
            hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z = hc @ W_pk_dev
            z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [B, S, 256]
            B, S, K = z.shape
            zf = z.reshape(B * S, K)
            sims = zf @ keys_dev.T  # [B*S, 8500]
            top_v, top_i = torch.topk(sims, k=top_k, dim=-1)  # [B*S, k]
            w = F.softmax(top_v / temp, dim=-1)  # [B*S, k]
            local_d = deltas_dev[top_i]  # [B*S, k, 256]
            dz = torch.einsum("nk,nkd->nd", w, local_d).reshape(B, S, K)
            return apply_delta_h(h, dz, alpha)
        return _fn

    ops = {
        "inf_random_null": make_global_fn(M_null_dev, d_null_dev, alpha=0.25),
        "inf_global_ot": make_global_fn(M_ot_dev, d_ot_dev, alpha=0.25),
        "inf_local_chart_0.15": make_local_chart_fn(alpha=0.15, top_k=32, temp=0.08),
        "inf_local_chart_0.30": make_local_chart_fn(alpha=0.30, top_k=32, temp=0.08),
    }
    return mu_tr.astype(np.float32), W_pk.astype(np.float32), W_pinv.astype(np.float32), ops


# ── Part B: Weight-Space Cross-Tokenizer Xeno-LoRA Geometric Distillation ──────────────────────────


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def attach_core_lora(model: Choir800M, rank: int = 32) -> List[nn.Parameter]:
    """Freeze all base weights; wrap attention + MLP projections in the 6 shared Toroid core layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    c0, c1 = model.cfg.pre_layers, model.cfg.pre_layers + model.cfg.core_layers
    for li in range(c0, c1):
        blk = model.layers[li]
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
            if hasattr(blk, attr):
                wrapped = LoRALinear(getattr(blk, attr), rank=rank, alpha=float(rank))
                setattr(blk, attr, wrapped)
                params.extend([wrapped.lora_A, wrapped.lora_B])
    assert len(params) > 0, "attach_core_lora matched zero linear layers!"
    return params


def train_xeno_lora(
    ckpt_dir: str,
    mode: str,  # "ce_only" | "random_geom" | "xeno_graft" | "xeno_pure_geom"
    train_prompts: List[str],
    U_xeno_tr: np.ndarray,
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
    tok,
    device: torch.device,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 2e-4,
    rank: int = 32,
    save_lora_path: Optional[Path] = None,
) -> Choir800M:
    cfg = Choir800MConfig.from_native_json(str(Path(ckpt_dir) / "config.json"))
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    # Frozen reference model for KL anchor (keeps general language modeling rock-solid!)
    ref_model = Choir800M(cfg)
    ref_model.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    ref_model = ref_model.to(device=device, dtype=amp_dtype).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model = Choir800M(cfg)
    model.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    model = model.to(device=device, dtype=amp_dtype)
    lora_params = attach_core_lora(model, rank=rank)
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"\n[TRAIN] {mode:18s} | trainable LoRA params={n_trainable:,} | N={len(train_prompts)} x {epochs} ep", flush=True)

    # Pre-tokenize all 8,500 concept prompts once
    enc = [tok.encode(p, add_special_tokens=False)[:96] for p in train_prompts]

    U_target = U_xeno_tr.copy().astype(np.float32)
    if mode == "random_geom":
        rng = np.random.default_rng(12345)
        U_target = U_target[rng.permutation(len(U_target))]

    U_dev = torch.tensor(U_target, dtype=torch.float32, device=device)
    mu_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    total_steps = epochs * (len(train_prompts) // batch_size)
    t0 = time.time()
    step = 0

    for ep in range(epochs):
        rng_ep = np.random.default_rng(2026 + ep)
        order = rng_ep.permutation(len(train_prompts))
        model.train()
        for a in range(0, len(order) - batch_size + 1, batch_size):
            b_idx = order[a : a + batch_size]
            chunk = [enc[int(i)] for i in b_idx]
            smax = max(len(ids) for ids in chunk)
            x = torch.zeros((batch_size, smax), dtype=torch.long, device=device)
            mask = torch.zeros((batch_size, smax), dtype=torch.float32, device=device)
            for bi, ids in enumerate(chunk):
                x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                mask[bi, : len(ids)] = 1.0

            # Linear warmup + cosine decay
            step += 1
            if step <= 25:
                cur_lr = lr * (step / 25.0)
            else:
                prog = (step - 25) / max(1, total_steps - 25)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                ref_logits = ref_model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(x, n_passes=4, muse_mode="trunk", use_ckpt=True, return_hidden=True, bptt_steps=4)
                logits = out["logits"]
                h_core = out["hidden_core"]

            # 1. Next-token CE loss (masked)
            shift_l = logits[:, :-1, :].float()
            shift_y = x[:, 1:]
            shift_m = mask[:, 1:]
            ce_tok = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1), reduction="none").reshape_as(shift_m)
            loss_ce = (ce_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            # 2. KL anchor to base Choir (prevents language-modeling drift)
            ref_lp = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
            stu_lp = F.log_softmax(shift_l, dim=-1)
            kl_tok = (ref_lp.exp() * (ref_lp - stu_lp)).sum(dim=-1)
            loss_kl = (kl_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            # 3. 5-Frontier Xenobrane Relational Geometry Loss (Cosine + Batch Gram Matrix!)
            pooled = (h_core.float() * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            hu = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hc = hu - mu_dev[None, :]
            hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z = hc @ W_dev
            z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [B, 256]

            u_tgt = U_dev[torch.tensor(b_idx, dtype=torch.long, device=device)]  # [B, 256]
            loss_cos = (1.0 - (z * u_tgt).sum(dim=-1)).mean()
            G_s = z @ z.T
            G_t = u_tgt @ u_tgt.T
            loss_gram = F.mse_loss(G_s, G_t)

            if mode == "ce_only":
                loss = loss_ce + 0.25 * loss_kl
            elif mode in ("random_geom", "xeno_graft"):
                loss = loss_ce + 0.25 * loss_kl + 2.0 * loss_cos + 4.0 * loss_gram
            elif mode == "xeno_pure_geom":
                # ZERO text CE loss — pure 5-Frontier conceptual geometry transplant + KL safety anchor!
                loss = 0.50 * loss_kl + 3.0 * loss_cos + 6.0 * loss_gram
            else:
                raise ValueError(mode)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

            if step % 100 == 0 or step == total_steps:
                print(
                    f"  step {step:3d}/{total_steps} | ce={loss_ce.item():.3f} kl={loss_kl.item():.4f} "
                    f"cos_loss={loss_cos.item():.4f} gram={loss_gram.item():.5f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    del ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    if save_lora_path is not None:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        torch.save(sd, save_lora_path)
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/home/m/Code/Choir/checkpoints/choir-1.15b-final")
    ap.add_argument("--out-dir", default="/home/m/.local/share/autobrane/control_branes/xeno_graft_choir")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite, wt_text = build_or_load_7task_suite(out_dir / "benchmarks_7task.json")
    if args.cache_only:
        return

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

    # Load frozen 5-Frontier-Family 10K 256D Xenobrane consensus (Choir excluded!)
    qpack = load_xbrn_v1("/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin")
    U_xeno = qpack.u_xeno.astype(np.float32)  # [10000, 256]

    probes_data = json.loads(Path("/home/m/Code/Xenobrane/data/probes/full_human_knowledge_10000.json").read_text())
    concepts = probes_data["concepts"]
    prompts_all = [c["prompt"] for c in concepts]
    assert len(prompts_all) == 10000

    # Stratified random 8,500 train / 1,500 strictly held-out unseen concepts
    rng = np.random.default_rng(2026)
    perm = rng.permutation(10000)
    tr_idx = perm[:8500]
    te_idx = perm[8500:]
    train_prompts = [prompts_all[int(i)] for i in tr_idx]
    test_prompts = [prompts_all[int(i)] for i in te_idx]
    U_tr = U_xeno[tr_idx]
    U_te = U_xeno[te_idx]

    # Load base Choir-1.15B Trunk (N=4)
    cfg = Choir800MConfig.from_native_json(str(Path(args.ckpt_dir) / "config.json"))
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    base_model = Choir800M(cfg)
    base_model.load_choir520m_trunk(str(Path(args.ckpt_dir) / "model.safetensors"))
    base_model = base_model.to(device=device, dtype=amp_dtype).eval()

    # Extract exact PyTorch Choir-1.15B Trunk h_core_out on all 10,000 concepts (fast: ~25s on 4090!)
    h_cache = out_dir / "choir_trunk_10k_hcore.npy"
    if h_cache.exists():
        H_all = np.load(h_cache)
    else:
        print("[1/4] Extracting base Choir-1.15B Trunk h_core_out across 10,000 FHK concepts...", flush=True)
        H_all = extract_choir_concept_vecs(base_model, tok, prompts_all, device, n_passes=4, batch_size=64)
        np.save(h_cache, H_all)

    H_tr = H_all[tr_idx]
    H_te = H_all[te_idx]
    mu_tr, W_pk, W_pinv, inf_ops = build_inference_operators(H_tr, U_tr, device)

    report: Dict[str, Any] = {
        "source_xenobrane": "5-Frontier Consensus (Muse Glimmer + DeepSeek-V4.1 763B + NemoChonk-95B + Cascade-3 + Qwen4)",
        "student": "Choir-1.15B Trunk (N=4)",
        "n_train_concepts": 8500,
        "n_heldout_concepts": 1500,
        "results": {},
        "mcnemar_vs_baseline": {},
        "mcnemar_vs_ce_lora": {},
    }

    # ── PART A: Baseline + Inference-Time Conceptual Steering ──
    print("\n=== PART A: Zero-Backprop Inference-Time Conceptual Transfer (Choir-1.15B, 3,570 items) ===", flush=True)
    part_a_items = [("baseline", None)] + [(k, v) for k, v in inf_ops.items()]
    flags_map: Dict[str, List[bool]] = {}
    task_flags_map: Dict[str, Dict[str, List[bool]]] = {}

    for name, op in part_a_items:
        geom = eval_heldout_geometry(
            H_te if op is None else extract_choir_concept_vecs(base_model, tok, test_prompts, device, n_passes=4, batch_size=64, core_transform=op),
            U_te, mu_tr, W_pk,
        )
        ev = eval_full_suite(
            name,
            lambda x, _op=op: forward_choir_with_core_hook(base_model, x, n_passes=4, core_transform=_op)[0],
            tok, suite, wt_text, device, bs=args.eval_bs,
        )
        print(f"         held-out 1,500 unseen concepts -> cos={geom['heldout_cos']:.4f} | MNN@25={geom['heldout_mnn25']:.4f} | CKA={geom['heldout_cka']:.4f}", flush=True)
        flags_map[name] = ev.pop("all_flags")
        task_flags_map[name] = ev.pop("flags_by_task")
        report["results"][name] = {"geometry_unseen_1500": geom, "benchmarks": ev}

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # ── PART B: Weight-Space Cross-Tokenizer Xeno-LoRA Geometric Distillation ──
    print("\n=== PART B: Weight-Space Cross-Tokenizer Xeno-LoRA Geometric Distillation (8,500 concepts) ===", flush=True)
    for mode in ["ce_only", "random_geom", "xeno_graft", "xeno_pure_geom"]:
        name = f"lora_{mode}"
        lora_model = train_xeno_lora(
            args.ckpt_dir, mode, train_prompts, U_tr, mu_tr, W_pk, tok, device,
            epochs=args.epochs, batch_size=32, lr=2e-4, rank=args.rank,
            save_lora_path=(out_dir / f"{name}.pt"),
        )
        H_te_lora = extract_choir_concept_vecs(lora_model, tok, test_prompts, device, n_passes=4, batch_size=64)
        geom = eval_heldout_geometry(H_te_lora, U_te, mu_tr, W_pk)
        ev = eval_full_suite(
            name,
            lambda x, _m=lora_model: _m(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"],
            tok, suite, wt_text, device, bs=args.eval_bs,
        )
        print(f"         held-out 1,500 unseen concepts -> cos={geom['heldout_cos']:.4f} | MNN@25={geom['heldout_mnn25']:.4f} | CKA={geom['heldout_cka']:.4f}", flush=True)
        flags_map[name] = ev.pop("all_flags")
        task_flags_map[name] = ev.pop("flags_by_task")
        report["results"][name] = {"geometry_unseen_1500": geom, "benchmarks": ev}
        del lora_model
        gc.collect()
        torch.cuda.empty_cache()

    # Exact paired McNemar tests across all 3,570 items + per-task!
    base_f = flags_map["baseline"]
    ce_f = flags_map["lora_ce_only"]
    print("\n=== EXACT PAIRED MCNEMAR ACROSS ALL 3,570 ZERO-SHOT ITEMS ===", flush=True)
    for name, fl in flags_map.items():
        if name != "baseline":
            mc = mcnemar_exact(base_f, fl)
            report["mcnemar_vs_baseline"][name] = mc
            print(f"  {name:24s} vs baseline    : gained={mc['gained']:3d} lost={mc['lost']:3d} net={mc['net']:+4d} p={mc['p_two_sided']:.6f}", flush=True)
        if name.startswith("lora_") and name != "lora_ce_only":
            mc2 = mcnemar_exact(ce_f, fl)
            report["mcnemar_vs_ce_lora"][name] = mc2
            print(f"  {name:24s} vs lora_ce_only: gained={mc2['gained']:3d} lost={mc2['lost']:3d} net={mc2['net']:+4d} p={mc2['p_two_sided']:.6f}", flush=True)

    rep_path = out_dir / "xeno_graft_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete Xeno-Graft report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
