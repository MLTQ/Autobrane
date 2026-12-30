#!/usr/bin/env python3
"""
Deep Macro-Breath Stress Test: P = 3, 6, 9, 12, 15, 18 + Full Verifiable Generation Torture Test
==============================================================================================
Tests whether Macro-Breath truly works at 9x, 12x, 15x, and 18x depth — not just teacher-forced
NLL, but Banach fixed-point convergence, GPU-JVP Jacobian spectra across every breath boundary,
and full end-to-end CUDA-graph autoregressive generation on 18 verifiable problems (6 Math,
6 Executable Python Code with unit tests, 6 Multi-hop Logic) + 2 long-form coherence stress tests.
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from inkling_loop_stability_and_circuits import (  # noqa: E402
    PROMPTS,
    http_json,
    ledoit_wolf_mahalanobis,
)
from inkling_macro_breath_ab import (  # noqa: E402
    OOD_PROMPTS,
    decode_f32_b64,
    eval_corpus_nll,
    eval_ood_nll,
    fit_bridge_operators,
    set_loop_config,
)


# ── 18 Verifiable Problems (6 Math, 6 Executable Python Code, 6 Multi-hop Logic) ──────────────────

MATH_PROBLEMS: list[dict[str, Any]] = [
    {
        "id": "m1_mod_pow",
        "prompt": (
            "Compute the exact remainder when 7^100 is divided by 13. "
            "Be concise, show brief steps, and end your final answer with `FINAL: <integer>`."
        ),
        "expected": 9,  # 7^12 == 1 mod 13; 100 = 8*12 + 4; 7^4 = 2401; 2401 = 184*13 + 9
    },
    {
        "id": "m2_combo",
        "prompt": (
            "How many distinct 4-digit positive integers (from 1000 to 9999) have strictly increasing digits "
            "from left to right (for example 1359, where d1 < d2 < d3 < d4)? "
            "Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 126,  # C(9, 4) = 126 (cannot include 0)
    },
    {
        "id": "m3_trains",
        "prompt": (
            "Two cities A and B are 390 km apart. Train 1 leaves A toward B at 60 km/h at 8:00 AM. "
            "Train 2 leaves B toward A at 90 km/h at 9:00 AM. "
            "How many kilometers from city A do they meet? Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 192,  # At 9:00 AM Train 1 is at 60 km; remaining 330 km / 150 km/h = 2.2 h; 60 + 2.2*60 = 192
    },
    {
        "id": "m4_diophantine",
        "prompt": (
            "Find the smallest positive integer N such that N == 2 (mod 3), N == 3 (mod 5), and N == 2 (mod 7). "
            "Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 23,  # 23%3=2, 23%5=3, 23%7=2
    },
    {
        "id": "m5_recurrence",
        "prompt": (
            "A sequence satisfies a_0 = 1, a_1 = 2, and a_n = 2*a_{n-1} + a_{n-2} for n >= 2. "
            "Compute a_7 exactly. Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 408,  # 1, 2, 5, 12, 29, 70, 169, 408
    },
    {
        "id": "m6_probability",
        "prompt": (
            "A box has 5 red balls and 3 blue balls. Three balls are drawn at random without replacement. "
            "The probability that at least 2 of the 3 balls are red can be written as a reduced fraction p/q. "
            "Compute p + q. Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 61,  # (C(5,2)*C(3,1) + C(5,3)) / C(8,3) = (30 + 10)/56 = 40/56 = 5/7 -> wait: 5+7=12!
    },
]
# Fix m6_probability expected: 40/56 = 5/7 -> p + q = 12!
MATH_PROBLEMS[-1]["expected"] = 12

CODE_PROBLEMS: list[dict[str, Any]] = [
    {
        "id": "c1_balanced",
        "func_name": "is_balanced",
        "prompt": (
            "Write a Python function `is_balanced(s: str) -> bool` that returns True iff all brackets `()`, `[]`, `{}` "
            "in `s` are properly balanced and nested (ignoring non-bracket characters). "
            "Provide ONLY a single ```python ... ``` code block with the complete function."
        ),
        "tests": (
            "assert is_balanced('') is True\n"
            "assert is_balanced('([a+b]*{c-d})') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('(((') is False\n"
            "assert is_balanced('{[()()]}') is True\n"
            "assert is_balanced('}') is False\n"
        ),
    },
    {
        "id": "c2_rle",
        "func_name": "run_length_encode",
        "prompt": (
            "Write a Python function `run_length_encode(s: str) -> str` that compresses consecutive identical "
            "characters into `<char><count>` (e.g. `'aaabbc' -> 'a3b2c1'`, `'' -> ''`). "
            "Provide ONLY a single ```python ... ``` code block with the complete function."
        ),
        "tests": (
            "assert run_length_encode('') == ''\n"
            "assert run_length_encode('a') == 'a1'\n"
            "assert run_length_encode('aaabbc') == 'a3b2c1'\n"
            "assert run_length_encode('wwwwaaadexxxxxx') == 'w4a3d1e1x6'\n"
            "assert run_length_encode('abab') == 'a1b1a1b1'\n"
        ),
    },
    {
        "id": "c3_merge_intervals",
        "func_name": "merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all "
            "overlapping or touching `[start, end]` intervals (e.g. `[1,3]` and `[3,5]` merge to `[1,5]`) and returns "
            "them sorted by start. Provide ONLY a single ```python ... ``` code block."
        ),
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
            "assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]\n"
        ),
    },
    {
        "id": "c4_lis",
        "func_name": "lis_length",
        "prompt": (
            "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest "
            "strictly increasing subsequence of `nums`. Provide ONLY a single ```python ... ``` code block."
        ),
        "tests": (
            "assert lis_length([]) == 0\n"
            "assert lis_length([5]) == 1\n"
            "assert lis_length([10,9,2,5,3,7,101,18]) == 4\n"
            "assert lis_length([0,1,0,3,2,3]) == 4\n"
            "assert lis_length([7,7,7,7]) == 1\n"
            "assert lis_length([3,1,2,4,0,5,6]) == 5\n"
        ),
    },
    {
        "id": "c5_roman",
        "func_name": "roman_to_int",
        "prompt": (
            "Write a Python function `roman_to_int(s: str) -> int` converting a valid Roman numeral string "
            "(using I, V, X, L, C, D, M with standard subtractive pairs IV, IX, XL, XC, CD, CM) to an integer. "
            "Provide ONLY a single ```python ... ``` code block."
        ),
        "tests": (
            "assert roman_to_int('III') == 3\n"
            "assert roman_to_int('LVIII') == 58\n"
            "assert roman_to_int('MCMXCIV') == 1994\n"
            "assert roman_to_int('XLII') == 42\n"
            "assert roman_to_int('CDXLIV') == 444\n"
        ),
    },
    {
        "id": "c6_topo",
        "func_name": "can_finish",
        "prompt": (
            "Write a Python function `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` "
            "where `[a, b]` means you must take course `b` before course `a`. Return True iff all courses `0..num_courses-1` "
            "can be finished (no directed cycle). Provide ONLY a single ```python ... ``` code block."
        ),
        "tests": (
            "assert can_finish(2, [[1,0]]) is True\n"
            "assert can_finish(2, [[1,0],[0,1]]) is False\n"
            "assert can_finish(4, [[1,0],[2,1],[3,2]]) is True\n"
            "assert can_finish(4, [[1,0],[2,1],[0,2]]) is False\n"
            "assert can_finish(3, []) is True\n"
        ),
    },
]

LOGIC_PROBLEMS: list[dict[str, Any]] = [
    {
        "id": "l1_order",
        "prompt": (
            "Five runners — Ana, Ben, Cara, Dan, Eli — finish a race with no ties. "
            "1) Ana finishes ahead of Ben and Dan. "
            "2) Cara finishes immediately behind Eli. "
            "3) Dan finishes ahead of Eli. "
            "4) Ben finishes last. "
            "Who finishes in 3rd place? Be concise and end with `FINAL: <Name>`."
        ),
        "expected": "eli",  # Ana (1), Dan (2), Eli (3), Cara (4), Ben (5)
    },
    {
        "id": "l2_knights",
        "prompt": (
            "On an island, Knights always tell the truth and Knaves always lie. You meet two residents, X and Y. "
            "X says: 'At least one of us is a Knave.' "
            "What are X and Y? Answer concisely and end with `FINAL: X=<Knight/Knave>, Y=<Knight/Knave>`."
        ),
        "expected_regex": r"x\s*=\s*knight.*y\s*=\s*knave",
    },
    {
        "id": "l3_boxes",
        "prompt": (
            "Three sealed boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every single label is WRONG. "
            "You draw one fruit from the box labeled 'Mixed' and it is an Apple. "
            "What is actually inside the box labeled 'Oranges'? Be concise and end with `FINAL: <Apples/Oranges/Mixed>`."
        ),
        "expected": "mixed",  # Mixed-labeled = Apples; Oranges-labeled cannot be Oranges or Apples -> Mixed!
    },
    {
        "id": "l4_switches",
        "prompt": (
            "In a strict deductive system: If P then Q. If Q then not R. S implies R. Currently S is TRUE. "
            "Must P be TRUE, FALSE, or UNDETERMINED? Be concise and end with `FINAL: <TRUE/FALSE/UNDETERMINED>`."
        ),
        "expected": "false",  # S -> R -> not Q -> not P
    },
    {
        "id": "l5_schedule",
        "prompt": (
            "Four talks (Alpha, Beta, Gamma, Delta) occupy slots 1, 2, 3, 4. "
            "1) Beta is earlier than Gamma. "
            "2) Delta is in slot 2. "
            "3) Alpha is immediately after Gamma. "
            "Which talk is in slot 1? Be concise and end with `FINAL: <Talk>`."
        ),
        "expected": "beta",  # Delta=2, Gamma+Alpha adjacent -> (3,4) -> Beta=1!
    },
    {
        "id": "l6_parity",
        "prompt": (
            "A chessboard has two opposite corner squares (a1 and h8) removed, leaving 62 squares. "
            "Can the remaining 62 squares be completely covered by 31 non-overlapping 1x2 dominoes? "
            "Answer concisely and end with `FINAL: <YES/NO>`."
        ),
        "expected": "no",
    },
]

COHERENCE_PROMPTS: list[dict[str, str]] = [
    {
        "id": "coh_eigen",
        "prompt": (
            "Explain intuitively in 2 clear paragraphs why iterating a linear map x_{k+1} = A x_k converges "
            "when the spectral radius is less than 1, and what changes when you add Halpern anchoring "
            "x_{k+1} = (1 - beta) x_0 + beta A x_k."
        ),
    },
    {
        "id": "coh_story",
        "prompt": (
            "Write a vivid, grounded 150-word scene about an astronomer recalibrating a radio telescope array "
            "just before dawn in the Atacama Desert."
        ),
    },
]


def repeat_4gram_rate(text: str) -> float:
    words = re.findall(r"\w+", text.lower())
    if len(words) < 8:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - (len(set(grams)) / float(len(grams)))


def grade_math(content: str, reasoning: str, expected: int) -> tuple[bool, str]:
    full = f"{content}\n{reasoning}"
    m = re.findall(r"FINAL\s*:\s*`?\s*(-?\d+)", content, flags=re.IGNORECASE)
    if not m:
        m = re.findall(r"FINAL\s*:\s*`?\s*(-?\d+)", full, flags=re.IGNORECASE)
    if m:
        got = int(m[-1])
        return got == expected, f"final={got}"
    # Fallback: last integer in content
    nums = re.findall(r"-?\d+", content)
    if nums:
        got = int(nums[-1])
        return got == expected, f"last_int={got}"
    return False, "no_int_found"


def grade_logic(content: str, reasoning: str, item: dict[str, Any]) -> tuple[bool, str]:
    m = re.findall(r"FINAL\s*:\s*`?([^\n`]+)", content, flags=re.IGNORECASE)
    ans = m[-1].strip().lower() if m else content.strip().lower()[-120:]
    if "expected_regex" in item:
        ok = bool(re.search(item["expected_regex"], ans, flags=re.IGNORECASE))
        return ok, ans[:80]
    exp = item["expected"].lower()
    # Exact token match inside extracted FINAL line
    ok = bool(re.search(rf"\b{re.escape(exp)}\b", ans))
    return ok, ans[:80]


def grade_code(content: str, item: dict[str, Any]) -> tuple[bool, str]:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1] if blocks else content
    if f"def {item['func_name']}" not in code:
        return False, "missing_def"
    script = f"{code}\n\n{item['tests']}\nprint('PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0 and "PASS" in proc.stdout:
            return True, "PASS"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:120] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass


def chat_generate(base_url: str, model: str, prompt: str, max_tokens: int = 1024) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=240.0,
    )
    dt = max(time.perf_counter() - t0, 1e-6)
    ch = resp["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = resp.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": ch.get("finish_reason", ""),
        "completion_tokens": comp_toks,
        "elapsed_s": round(dt, 2),
        "tok_per_s": round(comp_toks / dt, 2) if comp_toks > 0 else 0.0,
        "rep4_content": round(repeat_4gram_rate(content), 4),
        "rep4_think": round(repeat_4gram_rate(reasoning), 4),
    }


def eval_generation_suite(base_url: str, model: str, label: str, max_tokens: int = 1024) -> dict[str, Any]:
    print(f"\n  [Gen Suite] Running 18 verifiable problems + 2 coherence prompts for {label}...", flush=True)
    math_res, code_res, logic_res, coh_res = [], [], [], []
    all_tps, all_rep, all_stop = [], [], []

    for item in MATH_PROBLEMS:
        g = chat_generate(base_url, model, item["prompt"], max_tokens=max_tokens)
        ok, detail = grade_math(g["content"], g["reasoning"], item["expected"])
        g.update({"id": item["id"], "passed": ok, "grade_detail": detail, "expected": item["expected"]})
        math_res.append(g)
        all_tps.append(g["tok_per_s"])
        all_rep.append(g["rep4_content"])
        all_stop.append(1 if g["finish_reason"] == "stop" else 0)
        print(f"    {item['id']:16s} {'PASS' if ok else 'FAIL'} ({detail:16s} exp={item['expected']}) | stop={g['finish_reason']} tok={g['completion_tokens']} tps={g['tok_per_s']} rep4={g['rep4_content']:.2f}", flush=True)

    for item in CODE_PROBLEMS:
        g = chat_generate(base_url, model, item["prompt"], max_tokens=max_tokens)
        ok, detail = grade_code(g["content"], item)
        g.update({"id": item["id"], "passed": ok, "grade_detail": detail})
        code_res.append(g)
        all_tps.append(g["tok_per_s"])
        all_rep.append(g["rep4_content"])
        all_stop.append(1 if g["finish_reason"] == "stop" else 0)
        print(f"    {item['id']:16s} {'PASS' if ok else 'FAIL'} ({detail[:28]:28s}) | stop={g['finish_reason']} tok={g['completion_tokens']} tps={g['tok_per_s']} rep4={g['rep4_content']:.2f}", flush=True)

    for item in LOGIC_PROBLEMS:
        g = chat_generate(base_url, model, item["prompt"], max_tokens=max_tokens)
        ok, detail = grade_logic(g["content"], g["reasoning"], item)
        g.update({"id": item["id"], "passed": ok, "grade_detail": detail})
        logic_res.append(g)
        all_tps.append(g["tok_per_s"])
        all_rep.append(g["rep4_content"])
        all_stop.append(1 if g["finish_reason"] == "stop" else 0)
        print(f"    {item['id']:16s} {'PASS' if ok else 'FAIL'} ({detail[:24]:24s}) | stop={g['finish_reason']} tok={g['completion_tokens']} tps={g['tok_per_s']} rep4={g['rep4_content']:.2f}", flush=True)

    for item in COHERENCE_PROMPTS:
        g = chat_generate(base_url, model, item["prompt"], max_tokens=max_tokens)
        g["id"] = item["id"]
        coh_res.append(g)
        all_tps.append(g["tok_per_s"])
        all_rep.append(g["rep4_content"])
        all_stop.append(1 if g["finish_reason"] == "stop" else 0)
        preview = g["content"].replace("\n", " ")[:110]
        print(f"    {item['id']:16s} stop={g['finish_reason']:6s} tok={g['completion_tokens']:4d} rep4={g['rep4_content']:.3f} | {preview!r}", flush=True)

    m_pass = sum(x["passed"] for x in math_res)
    c_pass = sum(x["passed"] for x in code_res)
    l_pass = sum(x["passed"] for x in logic_res)
    tot_pass = m_pass + c_pass + l_pass
    summary = {
        "math_pass": m_pass,
        "code_pass": c_pass,
        "logic_pass": l_pass,
        "total_pass": tot_pass,
        "total_problems": len(MATH_PROBLEMS) + len(CODE_PROBLEMS) + len(LOGIC_PROBLEMS),
        "stop_rate": round(float(np.mean(all_stop)), 3),
        "mean_rep4_content": round(float(np.mean(all_rep)), 4),
        "mean_tok_per_s": round(float(np.mean(all_tps)), 2),
        "math": math_res,
        "code": code_res,
        "logic": logic_res,
        "coherence": coh_res,
    }
    print(
        f"  >>> SUMMARY {label:28s}: TOTAL={tot_pass}/18 (math={m_pass}/6 code={c_pass}/6 logic={l_pass}/6) "
        f"| stop={summary['stop_rate']*100:.0f}% rep4={summary['mean_rep4_content']:.3f} tps={summary['mean_tok_per_s']:.1f}",
        flush=True,
    )
    return summary


def eval_breath_fixed_point_convergence(
    base_url: str,
    model: str,
    passes: int,
    e_last_p3: np.ndarray,
    d3_final_p3: np.ndarray,
) -> dict[str, Any]:
    """Extracts B1^(k) entering L6 at every breath k=0..K-1, L17^(k) exiting each breath, E_last, and D3_final."""
    n_breaths = passes // 3
    b1_visits = [6 + 12 * (3 * k) for k in range(n_breaths)]
    l17_visits = [17 + 12 * (3 * k + 2) for k in range(n_breaths)]
    v_e_last = 6 + 12 * passes
    layers = b1_visits + l17_visits + [v_e_last, -1]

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
            timeout=300.0,
        )
        all_arrs.append(
            decode_f32_b64(res["data_b64"]).reshape(int(res["num_items"]), int(res["num_layers"]), int(res["hidden_dim"]))
        )
    arr = np.concatenate(all_arrs, axis=0)  # [N_tok, 2*K + 2, H]
    b1_seq = arr[:, :n_breaths, :]
    l17_seq = arr[:, n_breaths : 2 * n_breaths, :]
    e_last = arr[:, 2 * n_breaths, :]
    d3_final = arr[:, 2 * n_breaths + 1, :]

    def rel_step_and_cos(seq: np.ndarray) -> list[dict[str, float]]:
        norm0 = np.linalg.norm(seq[:, 0, :], axis=1) + 1e-12
        out = []
        prev_rel = None
        for k in range(1, seq.shape[1]):
            a, b = seq[:, k - 1, :], seq[:, k, :]
            diff = np.linalg.norm(b - a, axis=1)
            rel = float(np.mean(diff / norm0))
            an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
            bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
            cos_adj = float(np.mean(np.sum(an * bn, axis=1)))
            a0 = seq[:, 0, :] / (norm0[:, None])
            cos_0 = float(np.mean(np.sum(a0 * bn, axis=1)))
            ratio = (rel / prev_rel) if (prev_rel is not None and prev_rel > 1e-9) else None
            out.append(
                {
                    "breath_transition": f"{k-1}->{k}",
                    "rel_l2_step": round(rel, 5),
                    "contraction_ratio": round(ratio, 4) if ratio is not None else None,
                    "cos_adjacent": round(cos_adj, 5),
                    "cos_to_breath0": round(cos_0, 5),
                }
            )
            prev_rel = rel
        return out

    n_cmp = min(len(e_last), len(e_last_p3))
    e_an = e_last[:n_cmp] / (np.linalg.norm(e_last[:n_cmp], axis=1, keepdims=True) + 1e-12)
    e_bn = e_last_p3[:n_cmp] / (np.linalg.norm(e_last_p3[:n_cmp], axis=1, keepdims=True) + 1e-12)
    d3_an = d3_final[:n_cmp] / (np.linalg.norm(d3_final[:n_cmp], axis=1, keepdims=True) + 1e-12)
    d3_bn = d3_final_p3[:n_cmp] / (np.linalg.norm(d3_final_p3[:n_cmp], axis=1, keepdims=True) + 1e-12)
    maha_e = ledoit_wolf_mahalanobis(e_last_p3[:n_cmp], e_last[:n_cmp])
    maha_ref = ledoit_wolf_mahalanobis(e_last_p3[:n_cmp], e_last_p3[:n_cmp])

    # Jacobian across EVERY breath boundary B2(p_{3k-1} -> p_{3k}) + last pass
    jac_prompts = [p for p in PROMPTS if p["id"] in ("math_05", "code_05")]
    jac_windows: list[tuple[str, int, int]] = []
    for k in range(1, n_breaths):
        p_prev = 3 * k - 1
        p_curr = 3 * k
        jac_windows.append((f"B2_p{p_prev}_to_p{p_curr}", 12 + 12 * p_prev, 12 + 12 * p_curr))
    jac_windows.append((f"B2_p{passes-2}_to_p{passes-1}", 12 + 12 * (passes - 2), 12 + 12 * (passes - 1)))
    jac_windows.append((f"L17_last_to_final", 17 + 12 * (passes - 1), -1))

    jac_out = {}
    for wname, s_l, d_l in jac_windows:
        s1s, rmes = [], []
        for jp in jac_prompts:
            jr = http_json(
                f"{base_url}/v1/lens/jacobian",
                {
                    "model": model,
                    "prompt": jp["text"],
                    "mode": "spectrum",
                    "src_layer": s_l,
                    "dst_layer": d_l,
                    "token_pos": -1,
                    "rank": 6,
                    "top_k": 3,
                },
                timeout=180.0,
            )
            modes = jr.get("modes") or []
            if modes:
                s1s.append(float(modes[0]["sigma"]))
                rmes.append(float(jr.get("rank_me", 0.0)))
        if s1s:
            jac_out[wname] = {"sigma1_mean": round(float(np.mean(s1s)), 4), "rank_me_mean": round(float(np.mean(rmes)), 2)}

    return {
        "passes": passes,
        "n_breaths": n_breaths,
        "b1_convergence": rel_step_and_cos(b1_seq),
        "l17_convergence": rel_step_and_cos(l17_seq),
        "e_last_cos_dist_vs_p3": round(float(np.mean(1.0 - np.sum(e_an * e_bn, axis=1))), 5),
        "e_last_maha_ratio_vs_p3": round(float(np.mean(maha_e) / max(float(np.mean(maha_ref)), 1e-9)), 4),
        "d3_final_cos_dist_vs_p3": round(float(np.mean(1.0 - np.sum(d3_an * d3_bn, axis=1))), 5),
        "boundary_jacobians": jac_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="inkling")
    ap.add_argument("--npz", default="/home/m/Code/Autobrane/results/inkling_loop_audit/inkling_p3_landmarks.npz")
    ap.add_argument("--out", default="/home/m/Code/Autobrane/results/inkling_loop_audit/deep_breath_stress.json")
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1/4] Fitting E[2]->B1 bridge operators strictly on 16 train prompts (rank=256)...", flush=True)
    operators, _ = fit_bridge_operators(Path(args.npz), rank=256)
    d_p3 = np.load(args.npz, allow_pickle=True)
    e_last_p3 = d_p3["e_last"].astype(np.float32)
    d3_final_p3 = d_p3["d3_final"].astype(np.float32)

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "depth_ladder": {},
        "fixed_point_convergence": {},
        "generation_benchmark": {},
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
        print("\n[2/4] Depth Scaling Ladder P = 3, 6, 9, 12, 15, 18 (Naive vs Macro-Breath Halpern & Mann)...", flush=True)
        http_json(f"{args.base_url}/v1/load", {"model": args.model}, timeout=240.0)

        max_ok_p = 3
        for P in [3, 6, 9, 12, 15, 18]:
            p_key = str(P)
            results["depth_ladder"][p_key] = {}
            try:
                # Naive P
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=0, breath_beta=0.0, clear_bridge=True)
                r_all = eval_corpus_nll(args.base_url, args.model)
                r_ood = eval_ood_nll(args.base_url, args.model)
                results["depth_ladder"][p_key]["naive"] = {
                    "mean_nll": r_all["mean_nll"],
                    "test_nll": r_all["test_nll"],
                    "ood8_nll": r_ood["mean_nll"],
                    "by_domain": r_all["by_domain"],
                }
                print(
                    f"  P={P:2d} naive                  | all={r_all['mean_nll']:.5f} test={r_all['test_nll']:.5f} ood8={r_ood['mean_nll']:.5f}",
                    flush=True,
                )
                max_ok_p = P
            except Exception as exc:
                print(f"  P={P:2d} naive FAILED (likely VRAM ceiling): {exc}", flush=True)
                results["depth_ladder"][p_key]["naive_error"] = str(exc)
                break

            if P == 3:
                save_progress()
                continue

            # Macro-Breath P (breath_len = 3)
            try:
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=3, breath_beta=0.0, breath_mode=0, clear_bridge=True)
                if P == 15:
                    # Verify exact beta=0.0 identity at 5x3=15!
                    r_id = eval_corpus_nll(args.base_url, args.model)
                    p3_mean = results["depth_ladder"]["3"]["naive"]["mean_nll"]
                    results["depth_ladder"][p_key]["beta0_identity_diff"] = abs(r_id["mean_nll"] - p3_mean)
                    print(f"  P=15 EXACT IDENTITY CHECK (beta=0 vs stock P=3): diff={abs(r_id['mean_nll']-p3_mean):.6f}", flush=True)

                for tag, op_name, mode, beta in [
                    ("halpern_procrustes_sub_b0.50", "procrustes_sub", 0, 0.50),
                    ("halpern_procrustes_id1_b0.50", "procrustes_id1", 0, 0.50),
                    ("halpern_bw_ot_sub_b0.50", "bw_ot_sub", 0, 0.50),
                    ("mann_procrustes_sub_b0.25", "procrustes_sub", 1, 0.25),
                ]:
                    apply_op(op_name, breath_len=3, beta=beta, mode=mode)
                    r_all = eval_corpus_nll(args.base_url, args.model)
                    r_ood = eval_ood_nll(args.base_url, args.model)
                    results["depth_ladder"][p_key][tag] = {
                        "mean_nll": r_all["mean_nll"],
                        "test_nll": r_all["test_nll"],
                        "ood8_nll": r_ood["mean_nll"],
                        "by_domain": r_all["by_domain"],
                    }
                    print(
                        f"  P={P:2d} {tag:28s} | all={r_all['mean_nll']:.5f} test={r_all['test_nll']:.5f} ood8={r_ood['mean_nll']:.5f} "
                        f"| code={r_all['by_domain']['code']:.4f} math={r_all['by_domain']['math']:.4f}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  P={P:2d} Macro-Breath FAILED (likely VRAM ceiling): {exc}", flush=True)
                results["depth_ladder"][p_key]["macro_breath_error"] = str(exc)
                # Keep previous max_ok_p as highest working Macro-Breath depth
                max_ok_p = P - 3
                break
            save_progress()

        # [3/4] Direct Banach Fixed-Point Convergence & Breath-Boundary Jacobians at highest working depth (up to P=18)
        fp_p = min(max_ok_p, 15) if max_ok_p >= 15 else max_ok_p
        print(f"\n[3/4] Measuring direct Banach fixed-point convergence & boundary Jacobians at P={fp_p} ({fp_p//3}x3)...", flush=True)
        for tag, op_name, mode, beta in [
            ("halpern_procrustes_sub_b0.50", "procrustes_sub", 0, 0.50),
            ("halpern_procrustes_id1_b0.50", "procrustes_id1", 0, 0.50),
            ("halpern_bw_ot_sub_b0.50", "bw_ot_sub", 0, 0.50),
            ("mann_procrustes_sub_b0.25", "procrustes_sub", 1, 0.25),
        ]:
            apply_op(op_name, loop_passes=fp_p, breath_len=3, beta=beta, mode=mode)
            fp = eval_breath_fixed_point_convergence(args.base_url, args.model, fp_p, e_last_p3, d3_final_p3)
            results["fixed_point_convergence"][f"p{fp_p}_{tag}"] = fp
            steps_str = " -> ".join(f"{s['rel_l2_step']:.4f}(r={s['contraction_ratio']})" for s in fp["b1_convergence"])
            print(f"  FP P={fp_p} {tag:28s} | B1 steps: {steps_str} | Maha={fp['e_last_maha_ratio_vs_p3']:.3f}x", flush=True)
            print(f"     Jacobians: {fp['boundary_jacobians']}", flush=True)
            save_progress()

        # [4/4] Full End-to-End Verifiable Generation Torture Test (18 problems + 2 coherence stress tests)
        print(f"\n[4/4] Running 18-problem Verifiable Generation & Executable Code Torture Test (max_tokens={args.max_tokens})...", flush=True)
        gen_configs: list[tuple[str, int, int, str | None, int, float]] = [
            ("stock_p3", 3, 0, None, 0, 0.0),
            ("naive_p9", 9, 0, None, 0, 0.0),
            ("mb_3x3_procrustes_sub", 9, 3, "procrustes_sub", 0, 0.50),
            ("mb_3x3_bw_ot_sub", 9, 3, "bw_ot_sub", 0, 0.50),
            ("mb_3x3_procrustes_id1", 9, 3, "procrustes_id1", 0, 0.50),
        ]
        if max_ok_p >= 15:
            gen_configs.extend([
                ("naive_p15", 15, 0, None, 0, 0.0),
                ("mb_5x3_procrustes_sub", 15, 3, "procrustes_sub", 0, 0.50),
                ("mb_5x3_procrustes_id1", 15, 3, "procrustes_id1", 0, 0.50),
            ])
        elif max_ok_p >= 12:
            gen_configs.extend([
                ("naive_p12", 12, 0, None, 0, 0.0),
                ("mb_4x3_procrustes_sub", 12, 3, "procrustes_sub", 0, 0.50),
            ])

        for label, P, bl, op_name, mode, beta in gen_configs:
            if bl == 0 or op_name is None:
                set_loop_config(args.base_url, args.model, loop_passes=P, breath_len=0, breath_beta=0.0, clear_bridge=True)
            else:
                apply_op(op_name, loop_passes=P, breath_len=bl, beta=beta, mode=mode)
            results["generation_benchmark"][label] = eval_generation_suite(
                args.base_url, args.model, label, max_tokens=args.max_tokens
            )
            save_progress()

        print(f"\nALL DONE! Saved deep stress test results to {out_path}", flush=True)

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
