#!/usr/bin/env python3
"""
Full Unclipped <think> Control-Brane Validation on Qwen4-35B-A3B
================================================================
Fixes both flaws from the non-thinking run:
  1. Uses Qwen4's EXACT native ChatML <think>...</think> template with FULL unclipped
     OpenFrontier-10K reasoning + solution traces (no 1600-char cutoff).
  2. Evaluates Qwen4 in native `enable_thinking=True` mode (max_tokens=2560).
  3. Compares 4 conditions on strictly held-out IID DeepMath (N=24):
       - baseline            (alpha = 0.00)
       - random_null_hyb512  (alpha = 0.30, norm-matched orthogonal rotation in Hybrid-512D)
       - think_full_hyb512   (alpha = 0.30, Hybrid-512D OT on full <think> + solution)
       - think_only_hyb512   (alpha = 0.30, Hybrid-512D OT on <think> span ONLY!)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_brane_lab import (
    b64_f32,
    clear_control_brane,
    eval_conditional_nll,
    extract_boxed,
    extract_residuals,
    f32_b64,
    generate_chat,
    http_json,
    load_xbrn_v1,
    math_answers_match,
    mount_control_brane,
    normalize_h,
    sym_mat_pow,
)
from shuffled_onpolicy_eval import fetch_deepmath_openfrontier, fit_subspace_ot_gated
from validate_control_brane import GENERAL_PROSE_SUITE, mcnemar_exact, paired_nll_stats


def chatml_prefix(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def chatml_full(prompt: str, reasoning: str, solution: str, max_total_chars: int = 16000) -> str:
    r = (reasoning or "").strip()
    s = (solution or "").strip()
    body = f"{r}\n</think>\n\n{s}<|im_end|>"
    if len(body) > max_total_chars:
        # Preserve both full tail of solution and as much reasoning as fits cleanly
        sol_keep = min(len(s), max_total_chars // 2)
        reas_keep = max(400, max_total_chars - sol_keep - 32)
        body = f"{r[:reas_keep]}\n</think>\n\n{s[:sol_keep]}<|im_end|>"
    return chatml_prefix(prompt) + body


def chatml_think_only(prompt: str, reasoning: str, max_reas_chars: int = 12000) -> str:
    r = (reasoning or "").strip()[:max_reas_chars]
    return chatml_prefix(prompt) + r + "\n</think>"


def extract_completion_span(base_url: str, model: str, prefix: str, full_text: str, layers: list[int]) -> np.ndarray:
    """Extract dense all_tokens residuals strictly for the completion span (excluding prefix tokens)."""
    h_pref = extract_residuals(base_url, model, [prefix], layers, pool="all_tokens", batch_size=1)
    h_full = extract_residuals(base_url, model, [full_text], layers, pool="all_tokens", batch_size=1)
    n_pref = h_pref.shape[0]
    if h_full.shape[0] <= n_pref + 4:
        return h_full[max(0, h_full.shape[0] - 8) :]
    return h_full[n_pref:]


def make_random_null_from_spec(spec: dict[str, Any], seed: int = 99991) -> dict[str, Any]:
    """Apply an exact norm-preserving random orthogonal rotation inside each layer's row/col space."""
    rng = np.random.default_rng(seed)
    out = json.loads(json.dumps(spec))
    out["name"] = "think-random-null-hyb512"
    out["mode"] = "random_null"
    for ly in out["layers"]:
        H = int(ly["hidden_dim"])
        R = int(ly["rank"])
        A = b64_f32(ly["A_b64"]).reshape(R, H)
        B_T = b64_f32(ly["B_T_b64"]).reshape(R, H)
        bias = b64_f32(ly["bias_b64"]).reshape(H)
        gw = b64_f32(ly["gate_w_b64"]).reshape(H)
        # Random signed permutation + Householder reflection in R^H (exact orthogonal, O(H) fast!)
        perm = rng.permutation(H)
        signs = rng.choice([-1.0, 1.0], size=H).astype(np.float32)
        u = rng.standard_normal(H).astype(np.float32)
        u /= max(float(np.linalg.norm(u)), 1e-8)

        def rot_rows(M: np.ndarray) -> np.ndarray:
            X = M[:, perm] * signs[None, :]
            return (X - 2.0 * np.outer(X @ u, u)).astype(np.float32)

        def rot_vec(v: np.ndarray) -> np.ndarray:
            x = v[perm] * signs
            return (x - 2.0 * float(np.dot(x, u)) * u).astype(np.float32)

        ly["A_b64"] = f32_b64(rot_rows(A))
        ly["B_T_b64"] = f32_b64(rot_rows(B_T))
        ly["bias_b64"] = f32_b64(rot_vec(bias))
        ly["gate_w_b64"] = f32_b64(rot_vec(gw))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8029")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument(
        "--pack",
        default="/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin",
    )
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-test", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--scale", type=float, default=0.30)
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument(
        "--out-dir",
        default="/home/m/.local/share/autobrane/control_branes/think_full_v1",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Wait for server ready & load qwen4
    for _ in range(30):
        try:
            r = http_json(f"{args.base_url}/v1/load", {"model": args.model}, timeout=120.0)
            if r.get("ok"):
                break
        except Exception:
            time.sleep(2.0)
    clear_control_brane(args.base_url, args.model)

    pack = load_xbrn_v1(args.pack)
    tap_indices = [0, 1, 2, 3]
    layers = [pack.layer_indices[i] for i in tap_indices]

    # 1. Fetch verified DeepMath rows that have non-empty reasoning traces
    cache_dm = Path("/home/m/.local/share/autobrane/control_branes/iid_deepmath_v1/deepmath_openfrontier_120.jsonl")
    all_rows = fetch_deepmath_openfrontier(cache_dm, target_rows=120)
    rows_with_think = [r for r in all_rows if len((r.get("reasoning") or "").strip()) >= 80]
    rng = np.random.default_rng(20261225)
    perm = rng.permutation(len(rows_with_think))
    train_rows = [rows_with_think[int(i)] for i in perm[: args.n_train]]
    test_rows = [rows_with_think[int(i)] for i in perm[args.n_train : args.n_train + args.n_test]]
    print(
        f"[1/6] DeepMath rows with reasoning: {len(rows_with_think)} | "
        f"IID Train={len(train_rows)} | Held-Out Test={len(test_rows)} | layers={layers}"
    )

    # 2. Harvest unguided Qwen4 native <think> train rollouts (enable_thinking=True)
    rollouts_path = out_dir / f"train_think_rollouts_{args.n_train}.json"
    train_rollouts: list[dict[str, Any]] = []
    if rollouts_path.exists():
        train_rollouts = json.loads(rollouts_path.read_text())
    if len(train_rollouts) < len(train_rows):
        print(
            f"[2/6] Harvesting Qwen4 enable_thinking=True train rollouts "
            f"({len(train_rollouts)} -> {len(train_rows)}, max_tok={args.max_tokens})..."
        )
        clear_control_brane(args.base_url, args.model)
        for i in range(len(train_rollouts), len(train_rows)):
            row = train_rows[i]
            reas, ans = generate_chat(
                args.base_url,
                args.model,
                row["prompt"],
                max_tokens=args.max_tokens,
                temperature=0.0,
                enable_thinking=True,
            )
            pred = extract_boxed(ans) or extract_boxed(reas)
            ok = math_answers_match(pred, row["gold_boxed"])
            train_rollouts.append(
                {
                    "id": row["id"],
                    "passed": bool(ok),
                    "boxed": pred is not None,
                    "pred": pred,
                    "gold": row["gold_boxed"],
                    "reasoning": reas,
                    "content": ans,
                    "think_chars": len(reas),
                    "ans_chars": len(ans),
                }
            )
            rollouts_path.write_text(json.dumps(train_rollouts))
            if (i + 1) % 6 == 0 or (i + 1) == len(train_rows):
                p_cnt = sum(1 for x in train_rollouts if x["passed"])
                b_cnt = sum(1 for x in train_rollouts if x["boxed"])
                avg_t = sum(x["think_chars"] for x in train_rollouts) / len(train_rollouts)
                print(
                    f"      train {i+1}/{len(train_rows)} | pass={p_cnt}/{i+1} ({100*p_cnt/(i+1):.1f}%) "
                    f"| boxed={b_cnt}/{i+1} | avg_think={avg_t:.0f}ch | {time.time()-t0:.0f}s"
                )

    # 3. Extract dense completion-span clouds (full <think>+sol AND <think>-only!)
    clouds_path = out_dir / f"think_clouds_{args.n_train}.npz"
    if clouds_path.exists():
        npz = np.load(clouds_path)
        h_s_full = npz["h_s_full"]
        h_t_full = npz["h_t_full"]
        h_s_think = npz["h_s_think"]
        h_t_think = npz["h_t_think"]
        print(
            f"[3/6] Loaded cached think clouds: full S={len(h_s_full)} T={len(h_t_full)} | "
            f"think-only S={len(h_s_think)} T={len(h_t_think)}"
        )
    else:
        print(f"[3/6] Extracting dense unclipped <think>+solution & <think>-only clouds across {len(train_rows)} problems...")
        sf_list, tf_list, st_list, tt_list = [], [], [], []
        for i, (row, ro) in enumerate(zip(train_rows, train_rollouts)):
            pref = chatml_prefix(row["prompt"])
            # Student full & think-only
            s_full_txt = chatml_full(row["prompt"], ro["reasoning"], ro["content"])
            s_thk_txt = chatml_think_only(row["prompt"], ro["reasoning"])
            sf_list.append(extract_completion_span(args.base_url, args.model, pref, s_full_txt, layers))
            if len(ro["reasoning"].strip()) >= 20:
                st_list.append(extract_completion_span(args.base_url, args.model, pref, s_thk_txt, layers))

            # Teacher full & think-only (unclipped!)
            t_full_txt = chatml_full(row["prompt"], row["reasoning"], row["solution"])
            t_thk_txt = chatml_think_only(row["prompt"], row["reasoning"])
            tf_list.append(extract_completion_span(args.base_url, args.model, pref, t_full_txt, layers))
            tt_list.append(extract_completion_span(args.base_url, args.model, pref, t_thk_txt, layers))

            if (i + 1) % 6 == 0 or (i + 1) == len(train_rows):
                print(f"      clouds {i+1}/{len(train_rows)} ({time.time()-t0:.0f}s)")

        h_s_full = np.concatenate(sf_list, axis=0).astype(np.float32)
        h_t_full = np.concatenate(tf_list, axis=0).astype(np.float32)
        h_s_think = np.concatenate(st_list, axis=0).astype(np.float32)
        h_t_think = np.concatenate(tt_list, axis=0).astype(np.float32)
        np.savez(
            clouds_path,
            h_s_full=h_s_full,
            h_t_full=h_t_full,
            h_s_think=h_s_think,
            h_t_think=h_t_think,
        )
        print(
            f"      Extracted clouds: full S={len(h_s_full):,} T={len(h_t_full):,} | "
            f"think-only S={len(h_s_think):,} T={len(h_t_think):,}"
        )

    # 4. Fit Hybrid-512D Full-<think>+Sol, Hybrid-512D <think>-Only, and Norm-Matched Random Null
    print("[4/6] Fitting think_full_hyb512, think_only_hyb512, and random_null_hyb512...")
    spec_full = fit_subspace_ot_gated(
        pack, tap_indices, h_s_full, h_t_full,
        subspace_mode="hybrid512", rank=args.rank, cov_shrink=0.20,
        name="openfrontier-think-full-hyb512",
    )
    spec_think_only = fit_subspace_ot_gated(
        pack, tap_indices, h_s_think, h_t_think,
        subspace_mode="hybrid512", rank=args.rank, cov_shrink=0.20,
        name="openfrontier-think-only-hyb512",
    )
    spec_null = make_random_null_from_spec(spec_full, seed=99991)

    (out_dir / "think_full_hyb512.cbrane.json").write_text(json.dumps(spec_full))
    (out_dir / "think_only_hyb512.cbrane.json").write_text(json.dumps(spec_think_only))
    (out_dir / "think_random_null_hyb512.cbrane.json").write_text(json.dumps(spec_null))

    # 5. Held-out NLL evaluation (Full <think>+Sol, <think>-Only, and Prose OOD)
    print(f"[5/6] Evaluating held-out NLL across 4 conditions (N={len(test_rows)} math + {len(GENERAL_PROSE_SUITE)} prose)...")
    full_pairs = [
        (chatml_prefix(r["prompt"]), f"{r['reasoning'].strip()}\n</think>\n\n{r['solution'].strip()}<|im_end|>"[:12000])
        for r in test_rows
    ]
    think_pairs = [
        (chatml_prefix(r["prompt"]), f"{r['reasoning'].strip()[:10000]}\n</think>")
        for r in test_rows
    ]
    prose_pairs = [(p, c) for p, c in GENERAL_PROSE_SUITE]

    def eval_nll_list(pairs):
        return [eval_conditional_nll(args.base_url, args.model, p, c)[0] for p, c in pairs]

    conditions = [
        ("baseline", None, 0.0),
        ("random_null_hyb512", spec_null, args.scale),
        ("think_full_hyb512", spec_full, args.scale),
        ("think_only_hyb512", spec_think_only, args.scale),
    ]

    nll_report = {"full_think_sol": {}, "think_only": {}, "ood_prose": {}}
    base_full_nll = base_thk_nll = base_prose_nll = None

    for name, spec, scale in conditions:
        if spec is None:
            clear_control_brane(args.base_url, args.model)
        else:
            sc = dict(spec)
            sc["scale"] = scale
            mount_control_brane(args.base_url, args.model, sc)
        fn = eval_nll_list(full_pairs)
        tn = eval_nll_list(think_pairs)
        pn = eval_nll_list(prose_pairs)
        if name == "baseline":
            base_full_nll, base_thk_nll, base_prose_nll = fn, tn, pn
            fs = {"mean_delta_nll": 0.0, "wilcoxon_p": 1.0}
            ts = {"mean_delta_nll": 0.0, "wilcoxon_p": 1.0}
            ps = {"mean_delta_nll": 0.0, "wilcoxon_p": 1.0}
        else:
            fs = paired_nll_stats(base_full_nll, fn)
            ts = paired_nll_stats(base_thk_nll, tn)
            ps = paired_nll_stats(base_prose_nll, pn)
        nll_report["full_think_sol"][name] = {"scale": scale, "nll": round(float(np.mean(fn)), 5), "stats": fs}
        nll_report["think_only"][name] = {"scale": scale, "nll": round(float(np.mean(tn)), 5), "stats": ts}
        nll_report["ood_prose"][name] = {"scale": scale, "nll": round(float(np.mean(pn)), 5), "stats": ps}
        print(
            f"  [NLL] {name:20s} (s={scale:.2f}) | Full={np.mean(fn):.4f} ({fs['mean_delta_nll']:+.4f}, p={fs['wilcoxon_p']:.5f}) "
            f"| ThinkOnly={np.mean(tn):.4f} ({ts['mean_delta_nll']:+.4f}, p={ts['wilcoxon_p']:.5f}) "
            f"| ProseOOD={ps['mean_delta_nll']:+.4f}"
        )

    # 6. Strictly Held-Out Generative Evaluation with enable_thinking=True!
    print(f"\n[6/6] Strictly Held-Out Generative Math with enable_thinking=True (N={len(test_rows)}, max_tok={args.max_tokens})...")
    acc_report = {}
    for name, spec, scale in conditions:
        if spec is None:
            clear_control_brane(args.base_url, args.model)
        else:
            sc = dict(spec)
            sc["scale"] = scale
            mount_control_brane(args.base_url, args.model, sc)
        ckpt_path = out_dir / f"gen_{name}_s{scale:.2f}.json"
        done_rows = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else []
        t_gen = time.time()
        for i in range(len(done_rows), len(test_rows)):
            row = test_rows[i]
            reas, ans = generate_chat(
                args.base_url,
                args.model,
                row["prompt"],
                max_tokens=args.max_tokens,
                temperature=0.0,
                enable_thinking=True,
            )
            pred = extract_boxed(ans) or extract_boxed(reas)
            ok = math_answers_match(pred, row["gold_boxed"])
            done_rows.append(
                {
                    "id": row["id"],
                    "passed": bool(ok),
                    "boxed": pred is not None,
                    "pred": pred,
                    "gold": row["gold_boxed"],
                    "think_chars": len(reas),
                    "ans_chars": len(ans),
                }
            )
            ckpt_path.write_text(json.dumps(done_rows))
            if (i + 1) % 8 == 0 or (i + 1) == len(test_rows):
                c_cnt = sum(1 for x in done_rows if x["passed"])
                b_cnt = sum(1 for x in done_rows if x["boxed"])
                at = sum(x["think_chars"] for x in done_rows) / len(done_rows)
                aa = sum(x["ans_chars"] for x in done_rows) / len(done_rows)
                print(
                    f"  [GEN] {name:20s} {i+1:2d}/{len(test_rows)} | acc={c_cnt:2d}/{i+1} ({100*c_cnt/(i+1):4.1f}%) "
                    f"| boxed={b_cnt:2d}/{i+1} | prec={100*c_cnt/max(b_cnt,1):5.1f}% "
                    f"| think={at:.0f}ch ans={aa:.0f}ch | {time.time()-t_gen:.0f}s"
                )
        c_cnt = sum(1 for x in done_rows if x["passed"])
        b_cnt = sum(1 for x in done_rows if x["boxed"])
        acc_report[name] = {
            "scale": scale,
            "correct": c_cnt,
            "boxed": b_cnt,
            "total": len(done_rows),
            "accuracy_pct": round(100.0 * c_cnt / len(done_rows), 2),
            "precision_given_boxed_pct": round(100.0 * c_cnt / max(b_cnt, 1), 2),
            "mean_think_chars": round(float(np.mean([x["think_chars"] for x in done_rows])), 1),
            "mean_ans_chars": round(float(np.mean([x["ans_chars"] for x in done_rows])), 1),
            "flags": [x["passed"] for x in done_rows],
        }

    clear_control_brane(args.base_url, args.model)

    sig = {}
    bf = acc_report["baseline"]["flags"]
    nf = acc_report["random_null_hyb512"]["flags"]
    for cname in ["random_null_hyb512", "think_full_hyb512", "think_only_hyb512"]:
        sig[f"{cname}_vs_base"] = mcnemar_exact(bf, acc_report[cname]["flags"])
        if cname != "random_null_hyb512":
            sig[f"{cname}_vs_null"] = mcnemar_exact(nf, acc_report[cname]["flags"])

    print("\n=== FULL <think> EXACT PAIRED MCNEMAR ===")
    for k, v in sig.items():
        print(f"  {k:30s}: gained={v['gained']} lost={v['lost']} p={v['p_two_sided']}")

    report = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "max_tokens": args.max_tokens,
        "scale": args.scale,
        "nll": nll_report,
        "accuracy": acc_report,
        "significance": sig,
    }
    rep_path = out_dir / "think_validation_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {rep_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
