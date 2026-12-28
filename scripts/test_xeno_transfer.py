#!/usr/bin/env python3
"""
Zero-Shot Cross-Model Xenobrane Control-Brane Transfer Test
===========================================================
Takes a Portable 256D Xenobrane Control-Brane extracted EXCLUSIVELY from a source model
(e.g., Qwen4-35B-A3B, Gated DeltaNet MoE), lifts it ZERO-SHOT into a completely different
target model's architecture (e.g., NVIDIA Nemotron Cascade 3, Mamba-2 Hybrid MoE) using
ONLY the target model's own Plato's Key (W_PK, W_PK^+) — ZERO target-model training traces!

Evaluates on the exact same strictly held-out OpenFrontier-10K test split + OOD suite +
norm-matched random null control.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_brane_lab import (
    build_teacher_completion,
    clear_control_brane,
    eval_conditional_nll,
    extract_boxed,
    fetch_openfrontier_math,
    generate_chat,
    http_json,
    load_xbrn_v1,
    mount_control_brane,
)
from validate_control_brane import (
    GENERAL_PROSE_SUITE,
    fetch_openfrontier_code,
    lift_portable_to_target_pack,
    math_equiv,
    mcnemar_exact,
    paired_nll_stats,
)


def make_random_lifted(portable_256d: dict[str, Any], target_pack, seed: int = 99991) -> dict[str, Any]:
    """Random orthogonal 256D rotation applied BEFORE lifting to target pack (exact norm-matched null)."""
    from control_brane_lab import b64_f32, f32_b64

    rng = np.random.default_rng(seed)
    rot_portable = json.loads(json.dumps(portable_256d))
    K = int(rot_portable["k_dim"])
    for sl in rot_portable["layers"]:
        Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
        Q = Q.astype(np.float32)
        R = int(sl["rank"])
        M1 = b64_f32(sl["M1_b64"]).reshape(R, K)
        M2 = b64_f32(sl["M2_b64"]).reshape(K, R)
        d_ot = b64_f32(sl["d_ot_b64"])
        w_g = b64_f32(sl["w_g_b64"])
        sl["M1_b64"] = f32_b64(M1 @ Q)
        sl["M2_b64"] = f32_b64(Q @ M2)
        sl["d_ot_b64"] = f32_b64(Q @ d_ot)
        sl["w_g_b64"] = f32_b64(Q @ w_g)
    spec = lift_portable_to_target_pack(rot_portable, target_pack, use_gate=True)
    spec["name"] = "xeno-transfer-random-null"
    spec["mode"] = "random_null"
    return spec


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Shot Cross-Model Xenobrane Control-Brane Transfer")
    ap.add_argument("--base-url", default="http://127.0.0.1:8029")
    ap.add_argument("--target-model", default="cascade")
    ap.add_argument(
        "--target-pack",
        default="/home/m/.local/share/autobrane/xenobrane/autobrane_packs/cascade-frontier_xenobrane_10k_256d-autobrane.bin",
    )
    ap.add_argument(
        "--portable-cb",
        default="/home/m/.local/share/autobrane/control_branes/validation_v1/portable_xenobrane_cb.json",
    )
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=24)
    ap.add_argument("--eval-max-tokens", type=int, default=1280)
    ap.add_argument(
        "--out-dir",
        default="/home/m/.local/share/autobrane/control_branes/xeno_transfer_cascade",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    portable = json.loads(Path(args.portable_cb).read_text())
    target_pack = load_xbrn_v1(args.target_pack)
    print(
        f"[1/5] Zero-shot lifting 256D Xenobrane Control-Brane from '{portable['source_model']}' "
        f"-> '{args.target_model}' ({Path(args.target_pack).name}, T={target_pack.num_taps}, H={target_pack.hidden_dim})"
    )

    spec_static = lift_portable_to_target_pack(portable, target_pack, static_only=True)
    spec_ot_gated = lift_portable_to_target_pack(portable, target_pack, use_gate=True, static_only=False)
    spec_ot_mid = lift_portable_to_target_pack(portable, target_pack, use_gate=True, skip_final_layer=True)
    spec_null = make_random_lifted(portable, target_pack)

    mapped_layers = [l["layer"] for l in spec_ot_gated["layers"]]
    print(f"      Mapped source relative depths -> target layers {mapped_layers} (ZERO target training traces!)")
    (out_dir / f"xeno_transfer_{args.target_model}_ot_gated.cbrane.json").write_text(json.dumps(spec_ot_gated))

    # Load target model on server
    print(f"[2/5] Loading target model '{args.target_model}' on {args.base_url}...")
    load_res = http_json(f"{args.base_url}/v1/load", {"model": args.target_model}, timeout=120.0)
    if not load_res.get("ok"):
        raise RuntimeError(f"Failed to load {args.target_model}: {load_res}")
    clear_control_brane(args.base_url, args.target_model)

    # Same strictly disjoint val / test splits
    cache_math = Path(args.portable_cb).parent.parent / "cache" / "openfrontier_10k_math_200.jsonl"
    all_rows = fetch_openfrontier_math(cache_math, target_rows=args.n_train + args.n_val + args.n_test + 10)
    val_rows = all_rows[args.n_train : args.n_train + args.n_val]
    test_rows = all_rows[args.n_train + args.n_val : args.n_train + args.n_val + args.n_test]
    code_ood = fetch_openfrontier_code(Path(args.portable_cb).parent.parent / "cache" / "openfrontier_10k_code_20.jsonl", target_rows=10)

    def score_nll(pairs: list[tuple[str, str]]) -> tuple[float, list[float]]:
        tot_nll, tot_tok = 0.0, 0
        per = []
        for pref, comp in pairs:
            nll, ntok = eval_conditional_nll(args.base_url, args.target_model, pref, comp)
            tot_nll += nll * ntok
            tot_tok += ntok
            per.append(nll)
        return tot_nll / max(1, tot_tok), per

    val_pairs = [(r["prompt"] + "\n\n", build_teacher_completion(r, 450)) for r in val_rows[:5]]
    test_pairs = [(r["prompt"] + "\n\n", build_teacher_completion(r, 450)) for r in test_rows]

    print("[3/5] Picking transfer gain on Val subset (5 problems)...")
    val_base, _ = score_nll(val_pairs)
    print(f"      [VAL] baseline: NLL={val_base:.4f}")
    best_scales: dict[str, float] = {}
    for cname, sp_obj, grid in [
        ("xeno_static", spec_static, [0.08, 0.16]),
        ("xeno_ot_gated", spec_ot_gated, [0.10, 0.22, 0.35]),
    ]:
        bn, bs = 1e9, grid[0]
        for sc in grid:
            mount_control_brane(args.base_url, args.target_model, dict(sp_obj, scale=sc))
            nll, _ = score_nll(val_pairs)
            print(f"      [VAL] {cname:15s} (s={sc:.2f}): NLL={nll:.4f} ({nll - val_base:+.4f})")
            if nll < bn:
                bn, bs = nll, sc
        best_scales[cname] = bs
    best_scales["xeno_null"] = best_scales["xeno_ot_gated"]

    print(f"[4/5] Evaluating Zero-Shot Cross-Model Transfer on {len(test_rows)} held-out Math + OOD...")
    report: dict[str, Any] = {"target_model": args.target_model, "mapped_layers": mapped_layers, "nll": {}, "ood_prose": {}, "accuracy": {}, "significance": {}}
    roster = [
        ("baseline", None, 0.0),
        ("xeno_null", spec_null, best_scales["xeno_null"]),
        ("xeno_static", spec_static, best_scales["xeno_static"]),
        ("xeno_ot_gated", spec_ot_gated, best_scales["xeno_ot_gated"]),
    ]

    base_m_list: list[float] = []
    base_p_list: list[float] = []
    for cname, sp_obj, sc in roster:
        if sp_obj is None:
            clear_control_brane(args.base_url, args.target_model)
        else:
            mount_control_brane(args.base_url, args.target_model, dict(sp_obj, scale=sc))
        mn, ml = score_nll(test_pairs)
        pn, pl = score_nll(GENERAL_PROSE_SUITE[:6])
        if cname == "baseline":
            base_m_list, base_p_list = ml, pl
            ms = ps = {"mean_delta_nll": 0.0}
        else:
            ms = paired_nll_stats(base_m_list, ml)
            ps = paired_nll_stats(base_p_list, pl)
        report["nll"][cname] = {"scale": sc, "nll": round(mn, 5), "ppl": round(math.exp(mn), 4), "stats": ms}
        report["ood_prose"][cname] = {"scale": sc, "nll": round(pn, 5), "ppl": round(math.exp(pn), 4), "stats": ps}
        print(
            f"  [XENO TEST NLL] {cname:15s} (s={sc:.2f}) | Math={mn:.4f} ({ms.get('mean_delta_nll',0):+.4f}, p={ms.get('wilcoxon_p','-')}) "
            f"| ProseOOD={pn:.4f} ({ps.get('mean_delta_nll',0):+.4f})"
        )

    print(f"[5/5] Held-Out Generative Math Exact-Match on {args.target_model} (N={len(test_rows)})...")
    for cname, sp_obj, sc in roster:
        if sp_obj is None:
            clear_control_brane(args.base_url, args.target_model)
        else:
            mount_control_brane(args.base_url, args.target_model, dict(sp_obj, scale=sc))
        items = []
        t0 = time.time()
        for row in test_rows:
            reas, ans = generate_chat(
                args.base_url, args.target_model, row["prompt"],
                max_tokens=args.eval_max_tokens, temperature=0.0, enable_thinking=False
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            ok = math_equiv(pred, row["gold_boxed"])
            items.append({"id": row["id"], "passed": ok, "boxed": pred is not None, "pred": pred, "gold": row["gold_boxed"]})
        corr = sum(int(x["passed"]) for x in items)
        bx = sum(int(x["boxed"]) for x in items)
        report["accuracy"][cname] = {
            "scale": sc, "correct": corr, "boxed": bx, "total": len(items),
            "accuracy_pct": round(100.0 * corr / max(1, len(items)), 2),
            "precision_given_boxed_pct": round(100.0 * corr / max(1, bx), 2),
            "flags": [bool(x["passed"]) for x in items],
        }
        print(
            f"  [XENO GEN] {cname:15s} (s={sc:.2f}): {corr}/{len(items)} = {100*corr/len(items):.1f}% "
            f"(boxed={bx}/{len(items)}, {time.time()-t0:.0f}s)"
        )

    bf = report["accuracy"]["baseline"]["flags"]
    nf = report["accuracy"]["xeno_null"]["flags"]
    sf = report["accuracy"]["xeno_static"]["flags"]
    of = report["accuracy"]["xeno_ot_gated"]["flags"]
    report["significance"] = {
        "xeno_ot_gated_vs_baseline": mcnemar_exact(bf, of),
        "xeno_ot_gated_vs_null": mcnemar_exact(nf, of),
        "xeno_ot_gated_vs_static": mcnemar_exact(sf, of),
    }

    clear_control_brane(args.base_url, args.target_model)
    out_path = out_dir / "xeno_transfer_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved zero-shot cross-model Xenobrane transfer report to {out_path}")


if __name__ == "__main__":
    main()
