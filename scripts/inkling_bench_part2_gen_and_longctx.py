#!/usr/bin/env python3
"""
Part 2: Real Generative Benchmarks (GSM8K-30, MBPP-30) + High-Context Agentic Stress Gauntlet (4K..48K)
=======================================================================================================
Evaluates clean BASE Inkling-2-Mini (lora_scale=0.0): Stock P=3 vs Macro-Breath 9x (3x3) & 12x (4x3)
using the base-calibrated Procrustes bridge saved by Part 1.

Benchmarks:
  1. GSM8K Test (30 official problems, greedy max_tokens=1024, exact numeric match)
  2. MBPP Test (30 official executable Python tasks, subprocess test_list execution)
  3. High-Context Literal UUID Needles (4K, 16K, 32K tokens x 3 depths = 9 trials)
  4. High-Context 4-Hop Agentic Codebase/Log Tracing + Strict JSON Tool Call (8K & 24K tokens = 12 tasks)
  5. High-Context Systems Telemetry: VRAM (MiB), TTFT / Prefill tok/s, Decode tok/s at 4K, 16K, 32K, 48K
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from inkling_loop_stability_and_circuits import http_json  # noqa: E402
from inkling_macro_breath_ab import encode_f32_b64, set_loop_config  # noqa: E402
from inkling_bench_part1_calibrate_and_mc import (  # noqa: E402
    make_literal_needle_prompt,
    make_procrustes_payload,
    set_lora_scale,
)


def load_saved_bridge(npz_path: Path) -> dict[str, Any]:
    d = np.load(npz_path)
    return {
        "mu_e": torch.from_numpy(d["mu_e"].astype(np.float32)),
        "mu_b": torch.from_numpy(d["mu_b"].astype(np.float32)),
        "V": torch.from_numpy(d["V"].astype(np.float32)),
        "Q_proc": torch.from_numpy(d["Q_proc"].astype(np.float32)),
        "n_tokens": int(d["n_tokens"]),
    }


def query_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "1", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def chat_call(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 1024,
    system: str | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if enable_thinking is not None:
        payload["enable_thinking"] = bool(enable_thinking)
    t0 = time.perf_counter()
    resp = http_json(f"{base_url}/v1/chat/completions", payload, timeout=360.0)
    dt = max(time.perf_counter() - t0, 1e-6)
    ch = resp["choices"][0]
    msg = ch["message"]
    usage = resp.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason", ""),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "elapsed_s": round(dt, 3),
    }


def parse_gsm8k_gold(ans_str: str) -> str:
    m = re.search(r"####\s*(-?[\d,\.]+)", ans_str)
    if not m:
        return ""
    return m.group(1).replace(",", "").strip()


def parse_gsm8k_pred(content: str, reasoning: str) -> str:
    for txt in (content, reasoning):
        m = re.findall(r"FINAL\s*:\s*\$?`?\s*(-?[\d,\.]+)", txt, flags=re.IGNORECASE)
        if m:
            return m[-1].replace(",", "").strip().rstrip(".")
        m2 = re.findall(r"####\s*\$?\s*(-?[\d,\.]+)", txt)
        if m2:
            return m2[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", content)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return ""


def numbers_equal(a: str, b: str) -> bool:
    if not a or not b:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return a == b


def eval_gsm8k(base_url: str, model: str, n: int = 30, max_tokens: int = 1024) -> dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    flags, details = [], []
    t0 = time.perf_counter()
    for i in range(n):
        row = ds[i]
        gold = parse_gsm8k_gold(row["answer"])
        prompt = (
            f"{row['question']}\n\n"
            "Solve concisely step by step and end your response with `FINAL: <number>`."
        )
        g = chat_call(base_url, model, prompt, max_tokens=max_tokens)
        pred = parse_gsm8k_pred(g["content"], g["reasoning"])
        ok = numbers_equal(pred, gold)
        flags.append(1 if ok else 0)
        details.append(
            {
                "idx": i,
                "passed": ok,
                "gold": gold,
                "pred": pred,
                "stop": g["finish_reason"],
                "tok": g["completion_tokens"],
            }
        )
    return {
        "acc": round(float(np.mean(flags)), 4),
        "passed": int(sum(flags)),
        "total": n,
        "stop_rate": round(float(np.mean([1 if d["stop"] == "stop" else 0 for d in details])), 3),
        "mean_tokens": round(float(np.mean([d["tok"] for d in details])), 1),
        "correct_flags": flags,
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def extract_python_code(content: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return content


def eval_mbpp(
    base_url: str,
    model: str,
    n: int = 30,
    max_tokens: int = 1024,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    flags, details = [], []
    t0 = time.perf_counter()
    for i in range(n):
        row = ds[i]
        tests = list(row["test_list"])
        setup = row.get("test_setup_code") or ""
        sample_test = tests[0] if tests else ""
        prompt = (
            f"Write a Python function to solve the following task:\n{row['text']}\n\n"
            f"Your code must pass tests like:\n{sample_test}\n\n"
            "Provide ONLY a single ```python ... ``` code block containing the complete solution."
        )
        g = chat_call(base_url, model, prompt, max_tokens=max_tokens, enable_thinking=enable_thinking)
        code = extract_python_code(g["content"])
        script = f"{setup}\n\n{code}\n\n" + "\n".join(tests) + "\nprint('MBPP_PASS')\n"
        ok = False
        err_msg = "empty"
        if code.strip():
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(script)
                path = tf.name
            try:
                proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=5.0)
                if proc.returncode == 0 and "MBPP_PASS" in proc.stdout:
                    ok = True
                    err_msg = "PASS"
                else:
                    lines = (proc.stderr or proc.stdout).strip().splitlines()
                    err_msg = lines[-1][:100] if lines else f"rc={proc.returncode}"
            except subprocess.TimeoutExpired:
                err_msg = "timeout"
            finally:
                try:
                    Path(path).unlink(missing_ok=True)
                except Exception:
                    pass
        flags.append(1 if ok else 0)
        details.append(
            {
                "task_id": int(row["task_id"]),
                "passed": ok,
                "err": err_msg,
                "stop": g["finish_reason"],
                "tok": g["completion_tokens"],
            }
        )
    return {
        "acc": round(float(np.mean(flags)), 4),
        "passed": int(sum(flags)),
        "total": n,
        "stop_rate": round(float(np.mean([1 if d["stop"] == "stop" else 0 for d in details])), 3),
        "mean_tokens": round(float(np.mean([d["tok"] for d in details])), 1),
        "correct_flags": flags,
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def eval_long_needles_32k(base_url: str, model: str, haystack_paras: list[str]) -> dict[str, Any]:
    """9 exact literal alphanumeric UUID/token needles across 4K, 16K, and 32K tokens (depths 15%, 50%, 85%)."""
    cases = [
        ("4k_d15", 15000, 0.15, "DEPLOY_SIG_4A", "kx94-m72q-88vz-31rp"),
        ("4k_d50", 15000, 0.50, "VAULT_NONCE_7B", "q28n-f61w-40jc-95tz"),
        ("4k_d85", 15000, 0.85, "SHARD_KEY_9C", "v73p-b19h-62md-48xk"),
        ("16k_d15", 62000, 0.15, "CLUSTER_ID_1D", "r55g-t83y-17np-60wf"),
        ("16k_d50", 62000, 0.50, "CERT_HASH_2E", "z41c-k96d-53qr-29lm"),
        ("16k_d85", 62000, 0.85, "TOKEN_SEED_3F", "w82j-p34v-76bs-14nh"),
        ("32k_d15", 125000, 0.15, "INGRESS_MAC_4G", "p67d-x49a-21kc-84qt"),
        ("32k_d50", 125000, 0.50, "QUORUM_TAG_5H", "m39f-c85r-74bw-12yn"),
        ("32k_d85", 125000, 0.85, "LEDGER_PIN_6J", "h91s-v52e-68uj-37gd"),
    ]
    details = []
    by_ctx: dict[str, list[int]] = {}
    for cid, chars, depth, key_name, secret in cases:
        prompt = make_literal_needle_prompt(haystack_paras, chars, depth, secret, key_name)
        g = chat_call(base_url, model, prompt, max_tokens=768)
        ok = secret in g["content"]
        ctx_tag = cid.split("_")[0]
        by_ctx.setdefault(ctx_tag, []).append(1 if ok else 0)
        details.append(
            {
                "id": cid,
                "prompt_tokens": g["prompt_tokens"],
                "passed": ok,
                "in_think": secret in g["reasoning"],
                "got": g["content"].strip()[:80],
                "expected": secret,
                "elapsed_s": g["elapsed_s"],
            }
        )
    return {
        "passed": int(sum(d["passed"] for d in details)),
        "total": len(details),
        "by_ctx": {k: f"{sum(v)}/{len(v)}" for k, v in by_ctx.items()},
        "details": details,
    }


AGENTIC_SCENARIOS = [
    {
        "sid": "s1_retry",
        "service": "billing-gateway",
        "target_file": "billing_router.py",
        "base_val": 240,
        "regions": {"us-east-1": 2, "eu-west-1": 3, "ap-south-1": 4, "us-west-2": 5},
        "active_region": "eu-west-1",
        "offset": 35,
        "formula_desc": "effective_timeout_ms = base_timeout_ms * region_multiplier + jitter_offset_ms",
        "expected_val": 240 * 3 + 35,  # 755
        "incident_id": "INC-94A7-E21F",
    },
    {
        "sid": "s2_pool",
        "service": "ledger-sync",
        "target_file": "pool_manager.py",
        "base_val": 18,
        "regions": {"us-east-1": 4, "eu-central-1": 3, "ap-northeast-1": 6, "sa-east-1": 2},
        "active_region": "ap-northeast-1",
        "offset": 14,
        "formula_desc": "max_connections = base_pool * region_multiplier + reserve_slots",
        "expected_val": 18 * 6 + 14,  # 122
        "incident_id": "INC-31C8-B70D",
    },
    {
        "sid": "s3_cache",
        "service": "vector-index",
        "target_file": "shard_cache.yaml",
        "base_val": 128,
        "regions": {"us-west-1": 3, "eu-north-1": 5, "us-central-1": 2, "ap-east-1": 4},
        "active_region": "eu-north-1",
        "offset": 64,
        "formula_desc": "cache_mb = base_mb * region_multiplier + header_overhead_mb",
        "expected_val": 128 * 5 + 64,  # 704
        "incident_id": "INC-77F2-C49A",
    },
    {
        "sid": "s4_batch",
        "service": "ingest-worker",
        "target_file": "batch_queue.toml",
        "base_val": 45,
        "regions": {"us-east-2": 5, "eu-west-2": 2, "ap-southeast-1": 3, "ca-central-1": 4},
        "active_region": "ca-central-1",
        "offset": 20,
        "formula_desc": "batch_limit = base_batch * region_multiplier + burst_headroom",
        "expected_val": 45 * 4 + 20,  # 200
        "incident_id": "INC-58D1-A93E",
    },
]


def build_agentic_multihop_prompt(haystack_paras: list[str], sc: dict[str, Any], target_chars: int, seed: int) -> str:
    """Scatters 4 interacting codebase/config/log hops at 15%, 40%, 65%, 85% inside a realistic long document."""
    chosen = []
    cur = 0
    idx = seed * 17
    while cur < target_chars:
        p = haystack_paras[idx % len(haystack_paras)]
        chosen.append(p)
        cur += len(p) + 2
        idx += 1

    n = len(chosen)
    hop1 = (
        f"\n--- FILE: config/defaults.yaml ---\n"
        f"service: {sc['service']}\n"
        f"target_patch_file: {sc['target_file']}\n"
        f"base_parameter: {sc['base_val']}\n"
        f"--- END FILE ---\n"
    )
    reg_lines = "\n".join(f"  {r}: {m}" for r, m in sc["regions"].items())
    hop2 = (
        f"\n--- FILE: config/region_multipliers.yaml ---\n"
        f"service: {sc['service']}\n"
        f"region_multiplier:\n{reg_lines}\n"
        f"--- END FILE ---\n"
    )
    hop3 = (
        f"\n--- FILE: src/{sc['target_file']} ---\n"
        f"# Service: {sc['service']}\n"
        f"# Formula: {sc['formula_desc']}\n"
        f"ADDITIVE_OFFSET = {sc['offset']}\n"
        f"def compute_limit(base_val, mult): return base_val * mult + ADDITIVE_OFFSET\n"
        f"--- END FILE ---\n"
    )
    hop4 = (
        f"\n--- FILE: logs/incident_alert.log ---\n"
        f"2026-06-15T14:22:09Z CRITICAL service={sc['service']} incident_id={sc['incident_id']} "
        f"active_region={sc['active_region']} alert=THRESHOLD_BREACH action_required=patch_service\n"
        f"--- END FILE ---\n"
    )
    # Insert from back to front so earlier indices don't shift
    for frac, text in [(0.85, hop4), (0.65, hop3), (0.40, hop2), (0.15, hop1)]:
        pos = max(1, min(len(chosen) - 1, int(n * frac)))
        chosen.insert(pos, text)

    corpus = "\n\n".join(chosen)
    return (
        f"{corpus}\n\n"
        f"You are an automated SRE agent analyzing the repository & log dump above for service `{sc['service']}`.\n"
        "Trace the defaults, region multipliers, source formula, and incident alert log to compute the exact integer value.\n"
        "Respond with ONLY a single valid JSON object (no markdown fences, no extra prose) matching this exact schema:\n"
        '{"tool": "patch_service", "arguments": {"incident_id": "<exact incident_id>", "region": "<active_region>", "target_file": "<target_patch_file>", "computed_value": <integer>}}'
    )


def eval_agentic_multihop(base_url: str, model: str, haystack_paras: list[str]) -> dict[str, Any]:
    """8 multi-hop agentic JSON tool-call tasks (4 at ~8K tokens, 4 at ~24K tokens)."""
    details = []
    for ctx_label, chars in [("8k", 31000), ("24k", 94000)]:
        for i, sc in enumerate(AGENTIC_SCENARIOS):
            prompt = build_agentic_multihop_prompt(haystack_paras, sc, chars, seed=i + (10 if ctx_label == "24k" else 0))
            g = chat_call(base_url, model, prompt, max_tokens=768)
            raw = g["content"].strip()
            # Strip optional ```json ... ``` fences only to inspect strict vs wrapped JSON
            strict_json_ok = False
            parsed = None
            try:
                parsed = json.loads(raw)
                strict_json_ok = isinstance(parsed, dict)
            except Exception:
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                    except Exception:
                        parsed = None

            args_obj = parsed.get("arguments") if isinstance(parsed, dict) else None
            schema_ok = (
                isinstance(parsed, dict)
                and parsed.get("tool") == "patch_service"
                and isinstance(args_obj, dict)
                and all(k in args_obj for k in ("incident_id", "region", "target_file", "computed_value"))
            )
            id_ok = bool(schema_ok and str(args_obj["incident_id"]).strip() == sc["incident_id"])
            reg_ok = bool(schema_ok and str(args_obj["region"]).strip() == sc["active_region"])
            file_ok = bool(schema_ok and str(args_obj["target_file"]).strip() == sc["target_file"])
            val_ok = False
            if schema_ok:
                try:
                    val_ok = int(args_obj["computed_value"]) == int(sc["expected_val"])
                except Exception:
                    val_ok = False
            all_ok = bool(schema_ok and id_ok and reg_ok and file_ok and val_ok)
            details.append(
                {
                    "id": f"{ctx_label}_{sc['sid']}",
                    "ctx": ctx_label,
                    "prompt_tokens": g["prompt_tokens"],
                    "strict_json_ok": strict_json_ok,
                    "schema_ok": schema_ok,
                    "id_ok": id_ok,
                    "reg_ok": reg_ok,
                    "file_ok": file_ok,
                    "val_ok": val_ok,
                    "passed": all_ok,
                    "got": raw[:180],
                    "expected_val": sc["expected_val"],
                    "elapsed_s": g["elapsed_s"],
                }
            )
    by_ctx = {}
    for c in ("8k", "24k"):
        sub = [d for d in details if d["ctx"] == c]
        by_ctx[c] = f"{sum(d['passed'] for d in sub)}/{len(sub)}"
    return {
        "passed": int(sum(d["passed"] for d in details)),
        "total": len(details),
        "strict_json_rate": round(float(np.mean([d["strict_json_ok"] for d in details])), 3),
        "id_acc": round(float(np.mean([d["id_ok"] for d in details])), 3),
        "val_acc": round(float(np.mean([d["val_ok"] for d in details])), 3),
        "by_ctx": by_ctx,
        "details": details,
    }


def eval_longctx_telemetry(base_url: str, model: str, haystack_paras: list[str]) -> list[dict[str, Any]]:
    """Measures exact VRAM, TTFT/prefill latency, and decode speed at 4K, 16K, 32K, and 48K tokens."""
    rows = []
    for label, chars in [("4k", 15000), ("16k", 62000), ("32k", 125000), ("48k", 188000)]:
        prompt = make_literal_needle_prompt(haystack_paras, chars, 0.50, "tel-99x-42q", "TELEMETRY_KEY")
        # 1) Measure 1-token completion for pure TTFT/prefill latency
        t0 = time.perf_counter()
        try:
            r1 = http_json(
                f"{base_url}/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=300.0,
            )
            ttft_s = time.perf_counter() - t0
            ptok = int((r1.get("usage") or {}).get("prompt_tokens", 0))
            # 2) Measure 64-token completion (note prefix reuse may apply, so add a tiny tail tweak to measure fresh or decode delta)
            t1 = time.perf_counter()
            r2 = http_json(
                f"{base_url}/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt + " (Verify twice.)"}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=300.0,
            )
            dt_64 = time.perf_counter() - t1
            ctok = int((r2.get("usage") or {}).get("completion_tokens", 0))
            vram = query_gpu_vram_mib()
            rows.append(
                {
                    "ctx": label,
                    "prompt_tokens": ptok,
                    "ttft_s": round(ttft_s, 3),
                    "prefill_tps": round(ptok / max(ttft_s, 1e-6), 1),
                    "decode_64_s": round(dt_64, 3),
                    "completion_tokens": ctok,
                    "vram_mib": vram,
                }
            )
        except Exception as exc:
            rows.append({"ctx": label, "error": str(exc), "vram_mib": query_gpu_vram_mib()})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="inkling")
    ap.add_argument("--bridge-npz", default="/home/m/Code/Autobrane/results/inkling_loop_audit/base_inkling_procrustes_r256.npz")
    ap.add_argument("--out", default="/home/m/Code/Autobrane/results/inkling_loop_audit/real_bench_part2.json")
    ap.add_argument("--configs", default="base_p3,mb_3x3_sub_a0.00_b0.50,mb_3x3_hyb_a0.25_b0.50,mb_4x3_sub_a0.00_b0.50")
    ap.add_argument("--gsm-n", type=int, default=30)
    ap.add_argument("--mbpp-n", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bridge = load_saved_bridge(Path(args.bridge_npz))

    wt_val = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    haystack_paras = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 160 and not r["text"].strip().startswith("=")]

    config_specs = {
        "base_p3": (3, 0, None, 0.0),
        "mb_3x3_sub_a0.00_b0.50": (9, 3, 0.00, 0.50),
        "mb_3x3_hyb_a0.25_b0.50": (9, 3, 0.25, 0.50),
        "mb_3x3_hyb_a0.50_b0.50": (9, 3, 0.50, 0.50),
        "mb_3x3_id1_a1.00_b0.50": (9, 3, 1.00, 0.50),
        "mb_3x3_sub_a0.00_b0.30": (9, 3, 0.00, 0.30),
        "mb_4x3_sub_a0.00_b0.30": (12, 3, 0.00, 0.30),
        "mb_4x3_sub_a0.00_b0.50": (12, 3, 0.00, 0.50),
        "mb_4x3_hyb_a0.35_b0.50": (12, 3, 0.35, 0.50),
        "mb_4x3_id1_a1.00_b0.50": (12, 3, 1.00, 0.50),
    }
    chosen_names = [c.strip() for c in args.configs.split(",") if c.strip()]

    if args.resume and out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        print(f"[Resume] Loaded {len(results.get('configs', {}))} cached config(s) from {out_path}", flush=True)
    else:
        results = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "base_lora_scale": 0.0,
            "configs": {},
        }

    def save_progress() -> None:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    try:
        http_json(f"{args.base_url}/v1/load", {"model": args.model}, timeout=240.0)
        set_lora_scale(args.base_url, args.model, 0.0)

        for name in chosen_names:
            P, bl, alpha_id, beta = config_specs[name]
            cached = results["configs"].get(name) if args.resume else None
            if cached and "mbpp_direct" in cached:
                print(f"\n[Cached Complete] {name}", flush=True)
                continue

            print(f"\n================ {name} (P={P}, breath_len={bl}, alpha_id={alpha_id}, beta={beta}) ================", flush=True)
            if bl == 0 or alpha_id is None:
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=0, breath_beta=0.0, clear_bridge=True)
            else:
                set_loop_config(
                    args.base_url, args.model, loop_passes=P, breath_len=bl, breath_beta=beta, breath_mode=0,
                    breath_bridge=make_procrustes_payload(bridge, alpha_id),
                )

            if cached:
                print(f"  [Cached] Reusing needles/agentic/gsm8k/mbpp/telemetry for {name}; running MBPP-Direct (enable_thinking=False)...", flush=True)
                mbpp_dir = eval_mbpp(args.base_url, args.model, n=args.mbpp_n, max_tokens=512, enable_thinking=False)
                print(f"  [MBPP-Direct-{args.mbpp_n} (no-CoT)]: {mbpp_dir['passed']}/{mbpp_dir['total']} ({mbpp_dir['acc']*100:.1f}%) stop={mbpp_dir['stop_rate']*100:.0f}% avg_tok={mbpp_dir['mean_tokens']} ({mbpp_dir['elapsed_s']}s)", flush=True)
                cached["mbpp_direct"] = mbpp_dir
                if "base_p3" in results["configs"] and "mbpp_direct" in results["configs"]["base_p3"] and name != "base_p3":
                    bf = results["configs"]["base_p3"]["mbpp_direct"]["correct_flags"]
                    cf = mbpp_dir["correct_flags"]
                    gained = sum(1 for a, b in zip(bf, cf) if a == 0 and b == 1)
                    lost = sum(1 for a, b in zip(bf, cf) if a == 1 and b == 0)
                    cached.setdefault("mcnemar_vs_base_p3", {})["mbpp_direct"] = {"gained": gained, "lost": lost, "net": gained - lost}
                    print(f"  [McNemar MBPP-Direct vs base_p3]: +{gained}/-{lost} (net={gained - lost:+d})", flush=True)
                save_progress()
                continue

            vram_idle = query_gpu_vram_mib()
            print(f"  [VRAM loaded]: {vram_idle} MiB", flush=True)

            # 1. High-Context Literal Needles (4K, 16K, 32K)
            needles = eval_long_needles_32k(args.base_url, args.model, haystack_paras)
            print(f"  [Needles 4K-32K]: {needles['passed']}/{needles['total']}  by_ctx={needles['by_ctx']}", flush=True)
            for d in needles["details"]:
                if not d["passed"]:
                    print(f"    MISS {d['id']} ({d['prompt_tokens']} tok): got={d['got']!r} exp={d['expected']!r} in_think={d['in_think']}", flush=True)

            # 2. High-Context 4-Hop Agentic Codebase + Strict JSON Tool Calls (8K & 24K)
            agentic = eval_agentic_multihop(args.base_url, args.model, haystack_paras)
            print(
                f"  [Agentic 4-Hop JSON 8K+24K]: {agentic['passed']}/{agentic['total']}  by_ctx={agentic['by_ctx']} "
                f"strict_json={agentic['strict_json_rate']*100:.0f}% id_acc={agentic['id_acc']*100:.0f}% val_acc={agentic['val_acc']*100:.0f}%",
                flush=True,
            )
            for d in agentic["details"]:
                if not d["passed"]:
                    print(f"    MISS {d['id']} ({d['prompt_tokens']} tok): schema={d['schema_ok']} id={d['id_ok']} val={d['val_ok']} got={d['got'][:110]!r}", flush=True)

            # 3. GSM8K Test (with CoT)
            gsm = eval_gsm8k(args.base_url, args.model, n=args.gsm_n, max_tokens=1024)
            print(f"  [GSM8K-{args.gsm_n}]: {gsm['passed']}/{gsm['total']} ({gsm['acc']*100:.1f}%) stop={gsm['stop_rate']*100:.0f}% avg_tok={gsm['mean_tokens']} ({gsm['elapsed_s']}s)", flush=True)

            # 4. MBPP Test (with CoT + Direct zero-CoT!)
            mbpp = eval_mbpp(args.base_url, args.model, n=args.mbpp_n, max_tokens=1024)
            print(f"  [MBPP-{args.mbpp_n} (CoT)]:    {mbpp['passed']}/{mbpp['total']} ({mbpp['acc']*100:.1f}%) stop={mbpp['stop_rate']*100:.0f}% avg_tok={mbpp['mean_tokens']} ({mbpp['elapsed_s']}s)", flush=True)
            mbpp_dir = eval_mbpp(args.base_url, args.model, n=args.mbpp_n, max_tokens=512, enable_thinking=False)
            print(f"  [MBPP-Direct-{args.mbpp_n} (no-CoT)]: {mbpp_dir['passed']}/{mbpp_dir['total']} ({mbpp_dir['acc']*100:.1f}%) stop={mbpp_dir['stop_rate']*100:.0f}% avg_tok={mbpp_dir['mean_tokens']} ({mbpp_dir['elapsed_s']}s)", flush=True)

            # 5. Long-Context Telemetry (4K, 16K, 32K, 48K)
            tel = eval_longctx_telemetry(args.base_url, args.model, haystack_paras)
            print("  [Telemetry 4K..48K]:", [(r["ctx"], r.get("prompt_tokens"), r.get("ttft_s"), r.get("prefill_tps"), r.get("vram_mib"), r.get("error")) for r in tel], flush=True)

            # Paired McNemar vs base_p3
            mcnemar = {}
            if "base_p3" in results["configs"]:
                for bkey, cur in [("gsm8k", gsm), ("mbpp", mbpp), ("mbpp_direct", mbpp_dir)]:
                    if bkey not in results["configs"]["base_p3"]:
                        continue
                    bf = results["configs"]["base_p3"][bkey]["correct_flags"]
                    cf = cur["correct_flags"]
                    gained = sum(1 for a, b in zip(bf, cf) if a == 0 and b == 1)
                    lost = sum(1 for a, b in zip(bf, cf) if a == 1 and b == 0)
                    mcnemar[bkey] = {"gained": gained, "lost": lost, "net": gained - lost}
                print(f"  [McNemar vs base_p3]: {mcnemar}", flush=True)

            results["configs"][name] = {
                "passes": P,
                "breath_len": bl,
                "alpha_id": alpha_id,
                "beta": beta,
                "vram_loaded_mib": vram_idle,
                "needles_4k_32k": needles,
                "agentic_4hop_json_8k_24k": agentic,
                "gsm8k": gsm,
                "mbpp": mbpp,
                "mbpp_direct": mbpp_dir,
                "telemetry_4k_48k": tel,
                "mcnemar_vs_base_p3": mcnemar,
            }
            save_progress()

        print(f"\nPART 2 COMPLETE! Saved to {out_path}", flush=True)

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
