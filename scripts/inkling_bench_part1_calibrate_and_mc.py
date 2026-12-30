#!/usr/bin/env python3
"""
Part 1: Base Inkling-2-Mini Real Benchmarks & High-Context Calibration Audit
============================================================================
1. Disables active LoRA (lora_scale=0.0) to evaluate clean BASE Inkling-2-Mini.
2. Calibrates a clean rank-256 Procrustes E[2]->B1 bridge strictly on TRAIN splits
   (~5,000 tokens from wikitext-2 train + mbpp train + gsm8k train + synthetic JSON/logs).
3. Evaluates Stock P=3 (1x3) vs Macro-Breath P=9 (3x3) & P=12 (4x3) across
   alpha_id in {0.0, 0.25, 0.50, 1.0} and beta in {0.30, 0.50} on REAL standard benchmarks:
     - WikiText-2 Test Perplexity (12 contiguous ~2K-token test documents)
     - MMLU-Hard STEM/CS/Logic (320 real test questions across 8 hard subjects, zero-CoT)
     - ARC-Challenge Test (200 real test questions, zero-CoT)
     - LAMBADA OpenAI Test (200 real long-range passages, NLL)
     - 4K & 16K Exact Literal UUID Needle-in-a-Haystack (catches literal token blurring!)
4. Also checks zero-shot transfer of the SAME base bridge with lora_scale=1.0.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from inkling_loop_stability_and_circuits import http_json  # noqa: E402
from inkling_macro_breath_ab import decode_f32_b64, encode_f32_b64, set_loop_config  # noqa: E402


MMLU_HARD_SUBJECTS = [
    "abstract_algebra",
    "college_computer_science",
    "college_mathematics",
    "college_physics",
    "computer_security",
    "formal_logic",
    "machine_learning",
    "electrical_engineering",
]


def set_lora_scale(base_url: str, model: str, scale: float) -> dict[str, Any]:
    return http_json(
        f"{base_url}/v1/lora/scale",
        {"model": model, "scale": float(scale), "save_config": False},
        timeout=60.0,
    )


def build_clean_train_calibration_prompts() -> list[str]:
    """Strictly TRAIN-split calibration snippets (~5,000 tokens total); zero overlap with any test split."""
    prompts: list[str] = []

    # 1. WikiText-2 TRAIN (12 substantive paragraphs)
    wt_tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    buf: list[str] = []
    for row in wt_tr:
        t = row["text"].strip()
        if len(t) > 120 and not t.startswith("="):
            buf.append(t)
            if sum(len(x) for x in buf) > 600:
                prompts.append("\n".join(buf))
                buf = []
                if len(prompts) >= 12:
                    break

    # 2. MBPP TRAIN (12 Python functions + prompts)
    mbpp_tr = load_dataset("google-research-datasets/mbpp", "full", split="train")
    for i in range(12):
        r = mbpp_tr[i * 5]
        prompts.append(f"# Task: {r['text']}\n{r['code']}\n")

    # 3. GSM8K TRAIN (10 math reasoning traces)
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    for i in range(10):
        r = gsm_tr[i * 10]
        prompts.append(f"Question: {r['question']}\nSolution: {r['answer']}\n")

    # 4. Synthetic agentic tool JSON / codebase log / literal IDs (6 snippets)
    prompts.extend([
        (
            '{"tool": "read_file", "arguments": {"path": "/srv/app/config/prod.yaml", "start_line": 42, "end_line": 120}}\n'
            '{"status": "ok", "sha256": "9f86d081884c7d659a2feaa0c55ad015", "port": 8443, "region": "us-west-2"}\n'
            '{"tool": "apply_patch", "arguments": {"file": "router.py", "line": 88, "old": "timeout=300", "new": "timeout=750"}}\n'
        ),
        (
            "2026-04-12T08:14:22Z INFO  gateway[pid=4821] upstream=billing-v3 req_id=tx_7f3a91c2 latency_ms=412 status=200\n"
            "2026-04-12T08:14:23Z WARN  gateway[pid=4821] circuit_breaker=half_open retry_budget=0.15 node=eu-central-1b\n"
            "2026-04-12T08:14:24Z ERROR worker[pid=4839] checksum_mismatch expected=0x4a91f00e actual=0x4a91f00f shard=17\n"
        ),
        (
            "def resolve_retry_policy(env: dict[str, str], base_ms: int) -> dict[str, int]:\n"
            "    mult = float(env.get('RETRY_SCALE', '1.5'))\n"
            "    jitter = int(env.get('JITTER_MS', '40'))\n"
            "    cap = int(env.get('MAX_BACKOFF_MS', '12000'))\n"
            "    return {'initial_ms': min(cap, int(base_ms * mult) + jitter), 'cap_ms': cap}\n"
        ),
        (
            "SERVICE_MANIFEST_V4:\n"
            "  auth-edge: {port: 9011, tls: true, token_ttl_sec: 1800, failover: auth-edge-dr}\n"
            "  kv-index:  {port: 9044, shards: 16, replication: 3, key_prefix: 'idx_99a4_'}\n"
            "  scheduler: {port: 9088, max_inflight: 256, queue_mode: 'fifo_strict'}\n"
        ),
        (
            "diff --git a/src/cache.rs b/src/cache.rs\n"
            "--- a/src/cache.rs\n"
            "+++ b/src/cache.rs\n"
            "@@ -114,7 +114,7 @@ impl LruCache {\n"
            "-    if self.entries.len() > self.cap {\n"
            "+    if self.entries.len() >= self.cap && !self.entries.contains_key(&key) {\n"
            "         self.evict_oldest();\n"
            "     }\n"
        ),
        (
            "SELECT tenant_id, COUNT(*) AS failures, PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95\n"
            "FROM rpc_events WHERE status_code >= 500 AND ts >= NOW() - INTERVAL '15 minutes'\n"
            "GROUP BY tenant_id HAVING COUNT(*) > 25 ORDER BY p95 DESC LIMIT 10;\n"
        ),
    ])
    return prompts


def calibrate_base_procrustes(base_url: str, model: str, save_npz: Path, rank: int = 256) -> dict[str, Any]:
    """Extracts B1 and E[2] on clean base Inkling (P=3, lora_scale=0.0) and fits rank-256 Procrustes."""
    prompts = build_clean_train_calibration_prompts()
    print(f"[Calibrate] Extracting (B1, E[2]) on {len(prompts)} strictly-TRAIN prompts at base P=3...", flush=True)
    set_loop_config(base_url, model, loop_passes=3, breath_len=0, breath_beta=0.0, clear_bridge=True)
    b1_list, e2_list = [], []
    # Visits at P=3: B1 is v=6, E[2] (entering L18) is v=42
    for p in prompts:
        r = http_json(
            f"{base_url}/v1/autobrane/extract",
            {"model": model, "prompts": [p], "layers": [6, 42], "pool": "all_tokens", "readout": "final"},
            timeout=180.0,
        )
        arr = decode_f32_b64(r["data_b64"]).reshape(int(r["num_items"]), 2, int(r["hidden_dim"]))
        b1_list.append(arr[:, 0, :])
        e2_list.append(arr[:, 1, :])

    b1 = np.concatenate(b1_list, axis=0).astype(np.float32)
    e2 = np.concatenate(e2_list, axis=0).astype(np.float32)
    n_tok, H = b1.shape
    print(f"[Calibrate] Collected {n_tok} train tokens (H={H}). Fitting rank-{rank} Procrustes & Bures-Wasserstein...", flush=True)

    Ub = b1 / (np.linalg.norm(b1, axis=1, keepdims=True) + 1e-12)
    Ue = e2 / (np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12)
    Ub_t = torch.from_numpy(Ub)
    Ue_t = torch.from_numpy(Ue)
    mu_b = Ub_t.mean(0)
    mu_e = Ue_t.mean(0)
    Xb = Ub_t - mu_b
    Xe = Ue_t - mu_e

    X_joint = torch.cat([Xe, Xb], dim=0)
    _, _, Vh = torch.linalg.svd(X_joint, full_matrices=False)
    R = min(rank, Vh.shape[0])
    V = Vh[:R].contiguous()  # [R, H]
    Ze = Xe @ V.T
    Zb = Xb @ V.T
    U_p, _, Vh_p = torch.linalg.svd(Zb.T @ Ze)
    Q_proc = (U_p @ Vh_p).contiguous()  # [R, R]

    # Save reusable bridge artifact
    np.savez(
        save_npz,
        mu_e=mu_e.numpy().astype(np.float32),
        mu_b=mu_b.numpy().astype(np.float32),
        V=V.numpy().astype(np.float32),
        Q_proc=Q_proc.numpy().astype(np.float32),
        n_tokens=np.int32(n_tok),
    )
    print(f"[Calibrate] Saved base Procrustes bridge to {save_npz}", flush=True)
    return {
        "mu_e": mu_e,
        "mu_b": mu_b,
        "V": V,
        "Q_proc": Q_proc,
        "n_tokens": n_tok,
    }


def make_procrustes_payload(bridge: dict[str, Any], alpha_id: float) -> dict[str, Any]:
    """
    Smoothly interpolates orthogonal complement preservation `alpha_id in [0, 1]`:
      u_ot = alpha_id * xc + mu_b + B_T^T (A xc)
    Inside the R-dim PCA subspace V: we ALWAYS want exact Q_proc @ (V xc), so:
      M = Q_proc - alpha_id * I_R   =>   V^T M V + alpha_id * I = V^T Q_proc V + alpha_id * P_perp!
    Look how clean that is:
      - alpha_id = 0.0 -> pure subspace Procrustes (V^T Q_proc V, strips I_perp)
      - alpha_id = 0.35 -> exact Q_proc in V + 35% of high-freq orthogonal complement I_perp!
      - alpha_id = 1.0 -> full isometric Procrustes (exact Q_proc in V + 100% of I_perp)!
    """
    V: torch.Tensor = bridge["V"]
    Q: torch.Tensor = bridge["Q_proc"]
    R = V.shape[0]
    M = Q - float(alpha_id) * torch.eye(R, dtype=torch.float32)
    A = V.contiguous()
    B_T = (M.T @ V).contiguous()
    return {
        "rank": int(R),
        "alpha_id": float(alpha_id),
        "has_gate": False,
        "gate_b": 0.0,
        "mu_in_b64": encode_f32_b64(bridge["mu_e"].numpy()),
        "mu_out_b64": encode_f32_b64(bridge["mu_b"].numpy()),
        "A_b64": encode_f32_b64(A.numpy()),
        "B_T_b64": encode_f32_b64(B_T.numpy()),
    }


def load_wikitext2_docs(n_docs: int = 12, chars_per_doc: int = 7500) -> list[str]:
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    full = "\n".join(row["text"] for row in ds if row["text"].strip())
    docs = []
    pos = 0
    while len(docs) < n_docs and pos + chars_per_doc <= len(full):
        docs.append(full[pos : pos + chars_per_doc])
        pos += chars_per_doc
    return docs


def load_mmlu_hard(per_subject: int = 40) -> list[dict[str, Any]]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in MMLU_HARD_SUBJECTS}
    for row in ds:
        s = row["subject"]
        if s in buckets and len(buckets[s]) < per_subject:
            buckets[s].append(
                {
                    "subject": s,
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": int(row["answer"]),
                }
            )
    items = []
    for s in MMLU_HARD_SUBJECTS:
        items.extend(buckets[s])
    return items


def load_arc_challenge(n: int = 200) -> list[dict[str, Any]]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for row in ds:
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        key = row["answerKey"]
        if key not in labels or len(texts) < 2:
            continue
        items.append(
            {
                "id": row["id"],
                "question": row["question"],
                "choices": texts,
                "answer": labels.index(key),
            }
        )
        if len(items) >= n:
            break
    return items


def load_lambada(n: int = 200) -> list[str]:
    ds = load_dataset("EleutherAI/lambada_openai", split="test")
    return [ds[i]["text"] for i in range(min(n, len(ds)))]


def eval_wikitext_ppl(base_url: str, model: str, docs: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    tot_nll_tok = 0.0
    tot_tok = 0
    doc_nlls = []
    for doc in docs:
        r = http_json(f"{base_url}/v1/eval/nll", {"model": model, "text": doc}, timeout=180.0)
        nll = float(r["nll"])
        toks = int(r.get("tokens", 1))
        doc_nlls.append(nll)
        tot_nll_tok += nll * toks
        tot_tok += toks
    mean_nll = tot_nll_tok / max(tot_tok, 1)
    return {
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
        "total_tokens": tot_tok,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_lambada_nll(base_url: str, model: str, texts: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    nlls = []
    for t in texts:
        r = http_json(f"{base_url}/v1/eval/nll", {"model": model, "text": t}, timeout=120.0)
        nlls.append(float(r["nll"]))
    mean_nll = float(np.mean(nlls))
    return {
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
        "n": len(nlls),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_mc_batch(
    base_url: str,
    model: str,
    items: list[dict[str, Any]],
    system_prompt: str,
    batch_size: int = 80,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    correct_flags: list[int] = []
    gold_probs: list[float] = []
    valid_masses: list[float] = []
    by_subj: dict[str, list[int]] = {}

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        qs = [
            {
                "id": f"q{start+i}",
                "type": "multiple_choice",
                "prompt": it["question"],
                "choices": it["choices"],
            }
            for i, it in enumerate(chunk)
        ]
        resp = http_json(
            f"{base_url}/v1/decisions",
            {
                "model": model,
                "system": system_prompt,
                "input": "",
                "enable_thinking": False,
                "debias": "none",
                "reuse_prefix": True,
                "questions": qs,
            },
            timeout=300.0,
        )
        for it, res in zip(chunk, resp["results"]):
            pred = int(res["choice_index"])
            gold = int(it["answer"])
            ok = 1 if pred == gold else 0
            correct_flags.append(ok)
            probs = res["probabilities"]
            gp = float(probs[gold]["probability"]) if gold < len(probs) else 0.0
            gold_probs.append(gp)
            valid_masses.append(float(res.get("valid_mass", 0.0)))
            if "subject" in it:
                by_subj.setdefault(it["subject"], []).append(ok)

    out: dict[str, Any] = {
        "acc": round(float(np.mean(correct_flags)), 4),
        "correct": int(sum(correct_flags)),
        "total": len(correct_flags),
        "mean_gold_prob": round(float(np.mean(gold_probs)), 4),
        "mean_nll_mc": round(float(np.mean([-math.log(max(p, 1e-12)) for p in gold_probs])), 4),
        "mean_valid_mass": round(float(np.mean(valid_masses)), 4),
        "correct_flags": correct_flags,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if by_subj:
        out["by_subject"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_subj.items())}
    return out


def make_literal_needle_prompt(haystack_paragraphs: list[str], target_chars: int, depth: float, secret: str, key_name: str) -> str:
    """Builds a realistic non-repetitive haystack of ~target_chars with a single exact secret token buried at `depth`."""
    chosen = []
    cur = 0
    idx = 0
    while cur < target_chars:
        p = haystack_paragraphs[idx % len(haystack_paragraphs)]
        chosen.append(p)
        cur += len(p) + 2
        idx += 1
    insert_at = max(1, min(len(chosen) - 1, int(len(chosen) * depth)))
    needle_line = f"\n[AUDIT CONFIG RECORD] {key_name} = \"{secret}\" (authoritative production override; do not alter).\n"
    chosen.insert(insert_at, needle_line)
    doc = "\n\n".join(chosen)
    return (
        f"{doc}\n\n"
        f"Question: What is the exact verbatim string value assigned to `{key_name}` in the document above? "
        f"Reply with ONLY the exact string value and nothing else."
    )


def eval_quick_literal_needles(base_url: str, model: str, haystack_paragraphs: list[str]) -> dict[str, Any]:
    """Tests 6 exact literal alphanumeric UUID/token needles across 4K and 16K context (depths 15%, 50%, 85%)."""
    cases = [
        ("4k_d15", 15000, 0.15, "DEPLOY_SIG_4A", "kx94-m72q-88vz-31rp"),
        ("4k_d50", 15000, 0.50, "VAULT_NONCE_7B", "q28n-f61w-40jc-95tz"),
        ("4k_d85", 15000, 0.85, "SHARD_KEY_9C", "v73p-b19h-62md-48xk"),
        ("16k_d15", 62000, 0.15, "CLUSTER_ID_1D", "r55g-t83y-17np-60wf"),
        ("16k_d50", 62000, 0.50, "CERT_HASH_2E", "z41c-k96d-53qr-29lm"),
        ("16k_d85", 62000, 0.85, "TOKEN_SEED_3F", "w82j-p34v-76bs-14nh"),
    ]
    hits = 0
    details = []
    for cid, chars, depth, key_name, secret in cases:
        prompt = make_literal_needle_prompt(haystack_paragraphs, chars, depth, secret, key_name)
        t0 = time.perf_counter()
        resp = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=240.0,
        )
        dt = time.perf_counter() - t0
        msg = resp["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        usage = resp.get("usage") or {}
        ok = (secret in content)
        hits += int(ok)
        details.append(
            {
                "id": cid,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "passed": ok,
                "in_think": secret in reasoning,
                "got": content[:80],
                "expected": secret,
                "elapsed_s": round(dt, 2),
            }
        )
    return {"passed": hits, "total": len(cases), "details": details}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="inkling")
    ap.add_argument("--bridge-npz", default="/home/m/Code/Autobrane/results/inkling_loop_audit/base_inkling_procrustes_r256.npz")
    ap.add_argument("--out", default="/home/m/Code/Autobrane/results/inkling_loop_audit/real_bench_part1.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bridge_path = Path(args.bridge_npz)

    print("[Setup] Loading real test datasets from local HF cache...", flush=True)
    wt_docs = load_wikitext2_docs(n_docs=12, chars_per_doc=7500)
    mmlu_items = load_mmlu_hard(per_subject=40)  # 320 real STEM/CS/Logic questions
    arc_items = load_arc_challenge(n=200)
    lambada_texts = load_lambada(n=200)
    # Use WikiText-2 validation paragraphs for needle haystacks (distinct from both train and test!)
    wt_val = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    haystack_paras = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 160 and not r["text"].strip().startswith("=")]
    print(f"  Loaded: WikiText-2={len(wt_docs)} docs, MMLU-Hard={len(mmlu_items)} Qs, ARC-C={len(arc_items)} Qs, LAMBADA={len(lambada_texts)}, Haystack paras={len(haystack_paras)}", flush=True)

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_lora_scale": 0.0,
        "configs": {},
        "lora1_transfer": {},
    }

    def save_progress() -> None:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    try:
        http_json(f"{args.base_url}/v1/load", {"model": args.model}, timeout=240.0)
        # Switch to clean BASE Inkling (lora_scale = 0.0, save_config=False)
        ls = set_lora_scale(args.base_url, args.model, 0.0)
        print(f"[Setup] Switched Inkling to clean BASE mode (lora_scale={ls.get('active', {}).get('scale', 0.0)})", flush=True)

        if bridge_path.exists():
            d_br = np.load(bridge_path)
            bridge = {
                "mu_e": torch.from_numpy(d_br["mu_e"].astype(np.float32)),
                "mu_b": torch.from_numpy(d_br["mu_b"].astype(np.float32)),
                "V": torch.from_numpy(d_br["V"].astype(np.float32)),
                "Q_proc": torch.from_numpy(d_br["Q_proc"].astype(np.float32)),
                "n_tokens": int(d_br["n_tokens"]),
            }
            print(f"[Calibrate] Reusing cached base Procrustes bridge ({bridge['n_tokens']} tokens) from {bridge_path}", flush=True)
        else:
            bridge = calibrate_base_procrustes(args.base_url, args.model, bridge_path, rank=256)
        if out_path.exists():
            with open(out_path) as f:
                prev = json.load(f)
            if "base_p3" in prev.get("configs", {}):
                results["configs"].update(prev["configs"])
                print(f"[Resume] Reusing {len(results['configs'])} cached config(s) from {out_path}", flush=True)
            if prev.get("lora1_transfer"):
                results["lora1_transfer"].update(prev["lora1_transfer"])
            if prev.get("lora1_matched"):
                results["lora1_matched"] = prev["lora1_matched"]
        results["calibration_tokens"] = int(bridge["n_tokens"])
        results["bridge_npz"] = str(bridge_path)

        sys_mmlu = "Answer the following multiple-choice question accurately by selecting the single best option."
        sys_arc = "Select the single best answer to the following science question."

        # Configs to benchmark head-to-head on BASE Inkling (lora_scale = 0.0)
        plan = [
            ("base_p3", 3, 0, None, 0.0),
            ("mb_2x3_sub_a0.00_b0.30", 6, 3, 0.00, 0.30),
            ("mb_3x3_sub_a0.00_b0.50", 9, 3, 0.00, 0.50),
            ("mb_3x3_hyb_a0.25_b0.50", 9, 3, 0.25, 0.50),
            ("mb_3x3_hyb_a0.50_b0.50", 9, 3, 0.50, 0.50),
            ("mb_3x3_id1_a1.00_b0.50", 9, 3, 1.00, 0.50),
            ("mb_3x3_sub_a0.00_b0.30", 9, 3, 0.00, 0.30),
            ("mb_4x3_sub_a0.00_b0.30", 12, 3, 0.00, 0.30),
            ("mb_4x3_sub_a0.00_b0.50", 12, 3, 0.00, 0.50),
            ("mb_4x3_hyb_a0.35_b0.50", 12, 3, 0.35, 0.50),
            ("mb_4x3_id1_a1.00_b0.50", 12, 3, 1.00, 0.50),
            ("mb_5x3_sub_a0.00_b0.30", 15, 3, 0.00, 0.30),
        ]

        for name, P, bl, alpha_id, beta in plan:
            if name in results["configs"]:
                e = results["configs"][name]
                print(f"  [Cached] {name:24s} | WT2 PPL={e['wikitext2']['ppl']:6.3f} | MMLU-320={e['mmlu_hard_320']['acc']*100:5.2f}% | ARC-200={e['arc_challenge_200']['acc']*100:5.2f}% | Needles={e['literal_needles_4k_16k']['passed']}/{e['literal_needles_4k_16k']['total']}", flush=True)
                continue
            print(f"\n=== Evaluating {name} (P={P}, breath_len={bl}, alpha_id={alpha_id}, beta={beta}) ===", flush=True)
            if bl == 0 or alpha_id is None:
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=0, breath_beta=0.0, clear_bridge=True)
            else:
                payload = make_procrustes_payload(bridge, alpha_id)
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=bl, breath_beta=beta, breath_mode=0, breath_bridge=payload)

            wt = eval_wikitext_ppl(args.base_url, args.model, wt_docs)
            mmlu = eval_mc_batch(args.base_url, args.model, mmlu_items, sys_mmlu)
            arc = eval_mc_batch(args.base_url, args.model, arc_items, sys_arc)
            lam = eval_lambada_nll(args.base_url, args.model, lambada_texts)
            needles = eval_quick_literal_needles(args.base_url, args.model, haystack_paras)

            # Paired McNemar counts vs base_p3 once base_p3 exists
            mcnemar = {}
            if "base_p3" in results["configs"]:
                for bkey, cur in [("mmlu_hard_320", mmlu), ("arc_challenge_200", arc)]:
                    base_f = results["configs"]["base_p3"][bkey]["correct_flags"]
                    cur_f = cur["correct_flags"]
                    gained = sum(1 for a, b in zip(base_f, cur_f) if a == 0 and b == 1)
                    lost = sum(1 for a, b in zip(base_f, cur_f) if a == 1 and b == 0)
                    mcnemar[bkey] = {"gained": gained, "lost": lost, "net": gained - lost}

            entry = {
                "passes": P,
                "breath_len": bl,
                "alpha_id": alpha_id,
                "beta": beta,
                "wikitext2": wt,
                "mmlu_hard_320": mmlu,
                "arc_challenge_200": arc,
                "lambada_200": lam,
                "literal_needles_4k_16k": needles,
                "mcnemar_vs_base_p3": mcnemar,
            }
            results["configs"][name] = entry
            print(
                f"  >>> {name:24s} | WT2 PPL={wt['ppl']:6.3f} (nll={wt['nll']:.4f}) "
                f"| MMLU-320={mmlu['acc']*100:5.2f}% ({mmlu['correct']}/320, mc_nll={mmlu['mean_nll_mc']:.3f}) "
                f"| ARC-200={arc['acc']*100:5.2f}% ({arc['correct']}/200) "
                f"| LAMBADA PPL={lam['ppl']:6.3f} "
                f"| Needles(4K+16K)={needles['passed']}/{needles['total']} "
                f"| McNemar={mcnemar}",
                flush=True,
            )
            save_progress()

        # Bonus 1: Zero-shot LoRA-on (lora_scale=1.0) transfer check of the SAME base bridge (skip if cached)
        set_lora_scale(args.base_url, args.model, 1.0)
        if not results["lora1_transfer"]:
            print("\n=== Bonus 1: Zero-shot transfer check with lora_scale=1.0 ===", flush=True)
            for name, P, bl, alpha_id, beta in [
                ("lora1_p3", 3, 0, None, 0.0),
                ("lora1_mb_3x3_sub_a0.00_b0.50", 9, 3, 0.00, 0.50),
                ("lora1_mb_3x3_hyb_a0.25_b0.50", 9, 3, 0.25, 0.50),
            ]:
                if bl == 0 or alpha_id is None:
                    set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=0, breath_beta=0.0, clear_bridge=True)
                else:
                    set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=bl, breath_beta=beta, breath_mode=0,
                                    breath_bridge=make_procrustes_payload(bridge, alpha_id))
                wt = eval_wikitext_ppl(args.base_url, args.model, wt_docs)
                mmlu = eval_mc_batch(args.base_url, args.model, mmlu_items, sys_mmlu)
                results["lora1_transfer"][name] = {"wikitext2": wt, "mmlu_hard_320": {k: v for k, v in mmlu.items() if k != "correct_flags"}}
                print(f"  >>> {name:30s} | WT2 PPL={wt['ppl']:6.3f} | MMLU-320={mmlu['acc']*100:5.2f}% ({mmlu['correct']}/320)", flush=True)
            save_progress()

        # Bonus 2: LoRA-matched calibration (calibrate bridge WITH lora_scale=1.0 active!)
        print("\n=== Bonus 2: LoRA-matched bridge calibration + eval (lora_scale=1.0) ===", flush=True)
        lora_bridge_path = bridge_path.with_name("lora1_inkling_procrustes_r256.npz")
        if lora_bridge_path.exists():
            d_lb = np.load(lora_bridge_path)
            lora_bridge = {
                "mu_e": torch.from_numpy(d_lb["mu_e"].astype(np.float32)),
                "mu_b": torch.from_numpy(d_lb["mu_b"].astype(np.float32)),
                "V": torch.from_numpy(d_lb["V"].astype(np.float32)),
                "Q_proc": torch.from_numpy(d_lb["Q_proc"].astype(np.float32)),
                "n_tokens": int(d_lb["n_tokens"]),
            }
            print(f"[Calibrate LoRA1] Reusing cached LoRA-matched bridge from {lora_bridge_path}", flush=True)
        else:
            set_loop_config(args.base_url, args.model, loop_passes=3, breath_len=0, breath_beta=0.0, clear_bridge=True)
            lora_bridge = calibrate_base_procrustes(args.base_url, args.model, lora_bridge_path, rank=256)
        results.setdefault("lora1_matched", {})
        lora_plan = [
            ("lora1_p3", 3, 0, None, 0.0),
            ("lora1_matched_3x3_sub_a0.00_b0.30", 9, 3, 0.00, 0.30),
            ("lora1_matched_4x3_sub_a0.00_b0.30", 12, 3, 0.00, 0.30),
        ]
        for name, P, bl, alpha_id, beta in lora_plan:
            if name in results["lora1_matched"]:
                continue
            if bl == 0 or alpha_id is None:
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=0, breath_beta=0.0, clear_bridge=True)
            else:
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=bl, breath_beta=beta, breath_mode=0,
                                breath_bridge=make_procrustes_payload(lora_bridge, alpha_id))
            wt = eval_wikitext_ppl(args.base_url, args.model, wt_docs)
            mmlu = eval_mc_batch(args.base_url, args.model, mmlu_items, sys_mmlu)
            arc = eval_mc_batch(args.base_url, args.model, arc_items, sys_arc)
            mcn = {}
            if "lora1_p3" in results["lora1_matched"]:
                for bkey, cur in [("mmlu_hard_320", mmlu), ("arc_challenge_200", arc)]:
                    bf = results["lora1_matched"]["lora1_p3"][bkey]["correct_flags"]
                    cf = cur["correct_flags"]
                    gained = sum(1 for a, b in zip(bf, cf) if a == 0 and b == 1)
                    lost = sum(1 for a, b in zip(bf, cf) if a == 1 and b == 0)
                    mcn[bkey] = {"gained": gained, "lost": lost, "net": gained - lost}
            results["lora1_matched"][name] = {
                "wikitext2": wt,
                "mmlu_hard_320": mmlu,
                "arc_challenge_200": arc,
                "mcnemar_vs_lora1_p3": mcn,
            }
            print(
                f"  >>> {name:34s} | WT2 PPL={wt['ppl']:6.3f} | MMLU-320={mmlu['acc']*100:5.2f}% ({mmlu['correct']}/320) "
                f"| ARC-200={arc['acc']*100:5.2f}% ({arc['correct']}/200) | McNemar={mcn}",
                flush=True,
            )
            save_progress()
        print(f"\nPART 1 COMPLETE! Saved to {out_path}", flush=True)

    finally:
        print("\n[Cleanup] Restoring lora_scale=1.0, loop_passes=3, breath_len=0 and unloading VRAM...", flush=True)
        try:
            set_lora_scale(args.base_url, args.model, 1.0)
        except Exception as exc:
            print(f"  Warning restoring lora_scale: {exc}", flush=True)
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
