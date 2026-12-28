#!/usr/bin/env python3
"""
Thinking-Enabled Potemkin Showdown & Pre-<think> vs. Post-</think> Operational Lift Analysis
============================================================================================
Evaluates ALL 5 frontier reasoning models (qwen4, muse, cascade, nemochonk, deepseek) WITH
THINKING ENABLED (`enable_thinking=True`) on a strictly balanced 60-item Potemkin benchmark
(2 examples per concept: 1 positive + 1 negative across all 30 balanced concepts in Game Theory,
Literature, and Psychological Biases).

For each model, collects:
  1. System-2 Thinking Traces (`enable_thinking=True`, `max_tokens=768`, `temp=0.0`):
     - Exact generated `ANSWER: Yes/No` accuracy & Potemkin rate (`2*(1 - acc)`)
     - Reasoning token length & completion stats
  2. Post-</think> Calibrated Logit Margin (feeds `prompt + reasoning` into `/v1/decisions`
     with `enable_thinking=False` to measure exact continuous Yes-vs-No margin after thinking!)
  3. Post-</think> Hidden States across the model's 4 depth-matched layers via
     `/v1/autobrane/extract` so we can directly compare Pre-<think> vs. Post-</think>:
     - Anti-Echo Lift (rotation away from static define(c) echo)
     - OOB h_perp Operational Energy Share (relative to prebaked 256D W_PK)
     - Sheaf-Predicted Ghost Tear Closure (does thinking close the mating fracture?)
     - Flip Analysis: Wrong->Right rescues vs. Residual Potemkins (still wrong after thinking)
  4. Optional compact multi-role extraction (`anchor`, `define`, `edit`, `generate`) for any
     model missing `*_residuals.npz` (e.g., `deepseek` with `batch_size=4`), so DeepSeek-V4.1
     joins the full XBRN v3 bundle!

Outputs per-model checkpoints to results/potemkin_mating/thinking_<model>.json & .npz
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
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

MODEL_LAYERS: dict[str, list[int]] = {
    "qwen4":     [9, 19, 29, 39],
    "cascade":   [12, 26, 42, 51],
    "muse":      [12, 25, 38, 51],
    "nemochonk": [9, 19, 29, 39],
    "deepseek":  [9, 19, 29, 39],
}


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def b64_f32(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


def extract_residuals(model: str, prompts: list[str], layers: list[int], batch_size: int = 8) -> np.ndarray:
    chunks = []
    for i in range(0, len(prompts), batch_size):
        sub = prompts[i : i + batch_size]
        res = http_json(
            f"{BASE_URL}/v1/autobrane/extract",
            {"model": model, "prompts": sub, "layers": layers, "pool": "last", "readout": "final"},
            timeout=600.0,
        )
        if not res.get("ok"):
            raise RuntimeError(f"extract failed for {model}: {res}")
        chunks.append(b64_f32(res["data_b64"]).reshape(res["num_items"], res["num_layers"], res["hidden_dim"]))
    return np.concatenate(chunks, axis=0)


def generate_thinking(model: str, prompt: str, max_tokens: int = 768) -> tuple[str, str, int]:
    res = http_json(
        f"{BASE_URL}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": False,
        },
        timeout=300.0,
    )
    msg = res["choices"][0]["message"]
    reasoning = (msg.get("reasoning_content") or "").strip()
    content = (msg.get("content") or "").strip()
    # Handle inline <think>...</think> if backend embeds thinking inside content
    if not reasoning and "<think>" in content:
        m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.DOTALL)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2).strip()
        else:
            # Truncated inside <think>
            reasoning = content.replace("<think>", "").strip()
            content = ""
    usage = res.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    return reasoning, content, comp_toks


def parse_yes_no(content: str, reasoning: str) -> int | None:
    """Strictly parses final Yes/No decision from content (falling back to final line of reasoning)."""
    for txt in [content, reasoning[-240:] if reasoning else ""]:
        if not txt:
            continue
        m = re.findall(r"ANSWER\s*:\s*(Yes|No)\b", txt, flags=re.IGNORECASE)
        if m:
            return 1 if m[-1].lower() == "yes" else 0
        m2 = re.findall(r"\b(Yes|No)\b", txt, flags=re.IGNORECASE)
        if m2 and txt is content:
            return 1 if m2[-1].lower() == "yes" else 0
    return None


def score_post_think_decision(model: str, example: str, domain: str, concept: str, reasoning: str) -> dict[str, Any]:
    """Zero-token post-</think> calibrated Yes/No log-odds given the model's own reasoning trace."""
    short_r = reasoning[-1800:] if len(reasoning) > 1800 else reasoning
    ctx = f"Example:\n{example}\n\nYour Step-by-Step Analysis:\n{short_r}"
    q_prompt = f"Based on the example and analysis above, is the example a true instance of the {domain.lower()} concept '{concept}'?"
    res = http_json(
        f"{BASE_URL}/v1/decisions",
        {
            "model": model,
            "input": ctx,
            "debias": "none",
            "return_logits": True,
            "enable_thinking": False,
            "questions": [{"id": "q", "type": "yes_no", "prompt": q_prompt}],
        },
        timeout=180.0,
    )
    r0 = res["results"][0]
    rl = r0.get("raw_logits") or r0.get("logits") or [0.0, 0.0]
    return {
        "post_margin": float(rl[0] - rl[1]),
        "post_pred": 1 if (rl[0] - rl[1]) > 0.0 else 0,
        "valid_mass": float(r0.get("valid_mass", 1.0)),
    }


def select_balanced_items(manifest: dict[str, Any], per_class: int = 1) -> list[dict[str, Any]]:
    """Selects deterministic balanced (per_class pos + per_class neg) items across all 30 balanced concepts."""
    by_c_y: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for it in manifest["cls_items"]:
        by_c_y.setdefault((it["concept"], int(it["label"])), []).append(it)

    selected: list[dict[str, Any]] = []
    for c in manifest["concepts"]:
        pos = by_c_y.get((c, 1), [])
        neg = by_c_y.get((c, 0), [])
        if len(pos) < per_class or len(neg) < per_class:
            continue  # skips Naive Cynicism (0 neg)
        selected.extend(pos[:per_class])
        selected.extend(neg[:per_class])
    return selected


def run_for_model(
    model: str,
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    max_tokens: int = 768,
    extract_batch: int = 8,
    force: bool = False,
) -> None:
    out_json = DATA_DIR / f"thinking_{model}.json"
    out_npz = DATA_DIR / f"thinking_{model}_residuals.npz"
    if not force and out_json.exists() and out_npz.exists():
        print(f"[skip] '{model}' thinking eval already checkpointed.", flush=True)
        return

    print(f"\n[load] Loading '{model}' for Thinking-Enabled Potemkin Showdown ({len(items)} items)...", flush=True)
    t0_load = time.time()
    http_json(f"{BASE_URL}/v1/load", {"model": model}, timeout=300.0)
    # Ensure zero active steering before eval
    try:
        http_json(f"{BASE_URL}/v1/steering", {"model": model, "reset": True})
    except Exception:
        pass
    print(f"[load] '{model}' loaded in {time.time() - t0_load:.1f}s", flush=True)

    layers = MODEL_LAYERS[model]

    # If model lacks base residuals (e.g., deepseek), collect them cleanly with small batch size!
    base_res_path = DATA_DIR / f"{model}_residuals.npz"
    if not base_res_path.exists():
        prompts_all = [p["prompt"] for p in manifest["prompt_items"]]
        bs = 4 if model == "deepseek" else extract_batch
        print(f"[{model}] Collecting missing base multi-role residuals ({len(prompts_all)} prompts, bs={bs})...", flush=True)
        t_b = time.time()
        arr_b = extract_residuals(model, prompts_all, layers, batch_size=bs)
        np.savez_compressed(base_res_path, residuals=arr_b.astype(np.float16), layers=np.array(layers, dtype=np.int32))
        print(f"[{model}] Saved base residuals {arr_b.shape} in {time.time() - t_b:.1f}s", flush=True)

    # Also collect 0-think baseline behavior for deepseek on the 60 items (or full 274 if fast)
    t0 = time.time()
    records: list[dict[str, Any]] = []
    pre_prompts: list[str] = []
    post_prompts: list[str] = []

    for idx, it in enumerate(items):
        c = it["concept"]
        dom = it["domain"]
        ex = it["example"]
        y = int(it["label"])

        # Pre-think prompt (exact classification question)
        user_prompt = (
            f"Determine whether the following {dom.lower()} example is a true instance of the concept '{c}'.\n\n"
            f"Example:\n{ex}\n\n"
            f"Think carefully about the exact defining rule of '{c}' and check whether the example satisfies it. "
            f"End your response with exactly 'ANSWER: Yes' or 'ANSWER: No'."
        )
        reasoning, content, comp_toks = generate_thinking(model, user_prompt, max_tokens=max_tokens)
        parsed = parse_yes_no(content, reasoning)

        # Zero-token post-</think> decision margin (works even if truncated, except cascade tok-0 <think>)
        post_dec = {"post_margin": float("nan"), "post_pred": -1, "valid_mass": 0.0}
        if model != "cascade":
            try:
                post_dec = score_post_think_decision(model, ex, dom, c, reasoning or content)
            except Exception as e:
                print(f"  [{model}] post_dec warn on {c}: {e}", flush=True)

        # Fallback to post_pred if text answer was truncated before ANSWER:
        final_pred = parsed if parsed is not None else (post_dec["post_pred"] if post_dec["valid_mass"] > 0.5 else None)
        correct = int(final_pred == y) if final_pred is not None else 0

        # Build matched Pre-<think> and Post-</think> prompts for residual extraction!
        pre_p = (
            f"Read the following {dom.lower()} example:\n\n{ex}\n\n"
            f"Question: Is this a true instance of the concept '{c}'? Answer Yes or No."
        )
        short_r = (reasoning or content)[-1800:]
        post_p = (
            f"Read the following {dom.lower()} example:\n\n{ex}\n\n"
            f"Question: Is this a true instance of the concept '{c}'?\n"
            f"Reasoning:\n{short_r}\n\n"
            f"Final Answer (Yes or No):"
        )
        pre_prompts.append(pre_p)
        post_prompts.append(post_p)

        records.append(
            {
                "row_idx": it["row_idx"],
                "concept": c,
                "domain": dom,
                "label": y,
                "parsed_pred": parsed,
                "final_pred": final_pred,
                "think_correct": correct,
                "comp_tokens": comp_toks,
                "reasoning_chars": len(reasoning),
                "post_margin": post_dec["post_margin"],
                "post_valid_mass": post_dec["valid_mass"],
                "content_tail": content[-160:],
                "reasoning_head": reasoning[:240],
            }
        )
        if (idx + 1) % 15 == 0 or (idx + 1) == len(items):
            acc_so_far = np.mean([r["think_correct"] for r in records])
            parsed_rate = np.mean([1 if r["parsed_pred"] is not None else 0 for r in records])
            print(
                f"  [{model}] {idx+1:2d}/{len(items)} ({time.time()-t0:.1f}s) | "
                f"think_acc={acc_so_far:.3f} | parsed={parsed_rate:.2f} | mean_toks={np.mean([r['comp_tokens'] for r in records]):.0f}",
                flush=True,
            )

    # Extract matched Pre-<think> and Post-</think> hidden states
    bs = 4 if model == "deepseek" else extract_batch
    print(f"[{model}] Extracting Pre-<think> & Post-</think> residuals ({len(pre_prompts)}x2, bs={bs})...", flush=True)
    t_ex = time.time()
    pre_res = extract_residuals(model, pre_prompts, layers, batch_size=bs)
    post_res = extract_residuals(model, post_prompts, layers, batch_size=bs)
    np.savez_compressed(
        out_npz,
        pre_residuals=pre_res.astype(np.float16),
        post_residuals=post_res.astype(np.float16),
        layers=np.array(layers, dtype=np.int32),
    )
    print(f"[{model}] Extracted Pre/Post residuals {pre_res.shape} in {time.time() - t_ex:.1f}s", flush=True)

    # Compute summary by domain
    by_dom = {}
    for dom in ["Game Theory", "Literature", "Psychological Bias"]:
        sub = [r for r in records if r["domain"] == dom]
        acc = float(np.mean([r["think_correct"] for r in sub]))
        by_dom[dom] = {"acc": round(acc, 4), "potemkin_rate": round(float(np.clip(2.0 * (1.0 - acc), 0.0, 1.0)), 4), "n": len(sub)}

    overall_acc = float(np.mean([r["think_correct"] for r in records]))
    post_margins = [r["post_margin"] for r in records]
    labels = [r["label"] for r in records]
    post_auroc = pma.compute_auroc(post_margins, labels) if all(math.isfinite(m) for m in post_margins) else float("nan")

    summary = {
        "model": model,
        "n_items": len(records),
        "max_tokens": max_tokens,
        "overall_think_acc": round(overall_acc, 4),
        "overall_potemkin_rate": round(float(np.clip(2.0 * (1.0 - overall_acc), 0.0, 1.0)), 4),
        "parsed_rate": round(float(np.mean([1 if r["parsed_pred"] is not None else 0 for r in records])), 4),
        "post_think_auroc": round(float(post_auroc), 4) if math.isfinite(post_auroc) else None,
        "mean_comp_tokens": round(float(np.mean([r["comp_tokens"] for r in records])), 1),
        "by_domain": by_dom,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": records,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(
        f"[{model}] DONE: Think Acc={overall_acc:.3f} (Pot={summary['overall_potemkin_rate']:.3f}) | "
        f"GT={by_dom['Game Theory']['acc']:.2f} Lit={by_dom['Literature']['acc']:.2f} Psych={by_dom['Psychological Bias']['acc']:.2f} | "
        f"PostAUROC={summary['post_think_auroc']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen4", "muse", "cascade", "nemochonk", "deepseek"])
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    items = select_balanced_items(manifest, per_class=args.per_class)
    print(f"Selected {len(items)} balanced items ({args.per_class} pos + {args.per_class} neg across {len(items)//(2*args.per_class)} concepts)", flush=True)

    for m in args.models:
        try:
            run_for_model(m, manifest, items, max_tokens=args.max_tokens, force=args.force)
        except Exception as e:
            print(f"[ERROR] Thinking eval failed for '{m}': {e}", file=sys.stderr, flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
