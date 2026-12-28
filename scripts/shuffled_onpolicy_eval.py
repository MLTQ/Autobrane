#!/usr/bin/env python3
"""
Shuffled IID Control-Brane Validation: Teacher OT vs On-Policy Self-Distilled OT vs Null Control
================================================================================================
Fixes the sub-dataset ordering shift discovered in validation_v1 by:
  1. Sampling ml_math rows across OpenFrontier-10K and shuffling IID with a fixed seed.
  2. Comparing 5 conditions on strictly held-out IID test problems at pre-registered safe gains
     (avoiding NLL-only over-steering):
       - baseline          (untouched Qwen4-35B-A3B)
       - random_null       (exact norm-matched random orthogonal 256D operator)
       - static_pin        (1st-moment mean shift in 256D brane)
       - teacher_ot_gated  (Off-Policy Frontier Teacher Bures-Wasserstein OT + Calibrated Gate)
       - onpolicy_ot_gated (On-Policy Self-Distilled OT: student failed tokens -> student passed tokens!)
  3. Computing exact paired McNemar's tests, conditional precision given \\boxed{}, and NLL/OOD checks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_brane_lab import (
    build_teacher_completion,
    clear_control_brane,
    eval_conditional_nll,
    extract_boxed,
    extract_residuals,
    f32_b64,
    generate_chat,
    http_json,
    load_xbrn_v1,
    mount_control_brane,
    normalize_h,
    ridge_pinv_right,
    sym_mat_pow,
)
from validate_control_brane import (
    GENERAL_PROSE_SUITE,
    fit_portable_xenobrane_controllers,
    math_equiv,
    mcnemar_exact,
    paired_nll_stats,
)
import torch
import torch.nn as nn


def fit_subspace_ot_gated(
    pack,
    tap_indices: list[int],
    h_src: np.ndarray,
    h_dst: np.ndarray,
    subspace_mode: str = "hybrid512",  # "hybrid512" | "fullH"
    rank: int = 64,
    cov_shrink: float = 0.20,
    max_rms_ratio: float = 0.25,
    name: str = "ot-gated-highd",
    device: str = "cuda",
) -> dict[str, Any]:
    """Fit a Bures-Wasserstein Optimal-Transport + Calibrated Drift Gate Control-Brane in either:
      - 'hybrid512': 256D Plato's Key U_PK  ⊕  256D orthonormal Task-PCA of h_perp (512D total)
      - 'fullH'    : Full native residual space R^H (2048D on Qwen4!)
    Compresses cleanly to rank-R [R, H] matrices for identical <12us GPU execution.
    """
    layers = []
    for ti_local, ti_pack in enumerate(tap_indices):
        layer_id = pack.layer_indices[ti_pack]
        H = pack.hidden_dim
        mu = pack.mu_x[ti_pack]
        W_pk = pack.w_pk[ti_pack]  # [H, K]

        hs_hat = normalize_h(h_src[:, ti_local, :], mu).astype(np.float64)
        hd_hat = normalize_h(h_dst[:, ti_local, :], mu).astype(np.float64)

        if subspace_mode == "fullH":
            # Orthonormal identity basis B = I_H (exact full-H Bures-Wasserstein OT!)
            B_basis = None
            zs = hs_hat
            zd = hd_hat
            D = H
        else:
            # Hybrid 512D: orthonormalize W_PK columns (Q_pk) + top 256 PCs of orthogonal residual h_perp
            Q_pk, _ = np.linalg.qr(W_pk.astype(np.float64))  # [H, K]
            all_h = np.concatenate([hs_hat, hd_hat], axis=0)
            proj_pk = (all_h @ Q_pk) @ Q_pk.T
            h_perp = all_h - proj_pk
            # Fast randomized/subsampled SVD for top-256 task OOB directions
            rng = np.random.default_rng(42 + ti_pack)
            sub_n = min(len(h_perp), 6000)
            sub_idx = rng.choice(len(h_perp), size=sub_n, replace=False)
            hp_sub = h_perp[sub_idx]
            hp_sub = hp_sub - hp_sub.mean(axis=0, keepdims=True)
            _, _, Vt_oob = np.linalg.svd(hp_sub, full_matrices=False)
            k_oob = min(256, H - Q_pk.shape[1], Vt_oob.shape[0])
            Q_oob_raw = Vt_oob[:k_oob].T
            # Re-orthogonalize against Q_pk
            Q_oob_raw = Q_oob_raw - Q_pk @ (Q_pk.T @ Q_oob_raw)
            Q_oob, _ = np.linalg.qr(Q_oob_raw)
            B_basis = np.concatenate([Q_pk, Q_oob], axis=1)  # [H, D] orthonormal! (B^T B = I)
            zs = hs_hat @ B_basis
            zd = hd_hat @ B_basis
            D = B_basis.shape[1]

        mu_s = zs.mean(axis=0)
        mu_d = zd.mean(axis=0)
        zs_c = zs - mu_s[None, :]
        zd_c = zd - mu_d[None, :]
        cov_s = (zs_c.T @ zs_c) / max(1, len(zs) - 1)
        cov_d = (zd_c.T @ zd_c) / max(1, len(zd) - 1)
        tr_s = float(np.trace(cov_s)) / D
        tr_d = float(np.trace(cov_d)) / D
        S_reg = (1.0 - cov_shrink) * cov_s + cov_shrink * max(tr_s, 1e-6) * np.eye(D)
        T_reg = (1.0 - cov_shrink) * cov_d + cov_shrink * max(tr_d, 1e-6) * np.eye(D)

        S_half = sym_mat_pow(S_reg, 0.5)
        S_invhalf = sym_mat_pow(S_reg, -0.5)
        A_ot = S_invhalf @ sym_mat_pow(S_half @ T_reg @ S_half, 0.5) @ S_invhalf
        M_ot = (A_ot - np.eye(D)).astype(np.float64)
        d_ot = (mu_d - A_ot @ mu_s).astype(np.float64)

        U, S_vals, Vt = np.linalg.svd(M_ot, full_matrices=False)
        R = min(rank, 64, D, len(S_vals))
        sqS = np.sqrt(np.maximum(S_vals[:R], 1e-12))
        M1 = (sqS[:, None] * Vt[:R, :])    # [R, D]
        M2 = (U[:, :R] * sqS[None, :])     # [D, R]

        # Calibrated drift gate in D-dim subspace (heavy L2 reg for smooth probabilities)
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42 + ti_pack)
        n_sub = min(len(zs), len(zd), 5000)
        rng_g = np.random.default_rng(42 + ti_pack)
        is_idx = rng_g.choice(len(zs), size=n_sub, replace=False)
        id_idx = rng_g.choice(len(zd), size=n_sub, replace=False)
        gx = torch.from_numpy(np.concatenate([zs[is_idx], zd[id_idx]], axis=0).astype(np.float32)).to(dev)
        gy = torch.cat([torch.ones(n_sub, device=dev), torch.zeros(n_sub, device=dev)], dim=0)
        gate_lin = nn.Linear(D, 1).to(dev)
        opt_g = torch.optim.AdamW(gate_lin.parameters(), lr=8e-3, weight_decay=6.0)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(180):
            opt_g.zero_grad()
            loss_g = bce(gate_lin(gx).squeeze(-1), 0.15 + 0.70 * gy)
            loss_g.backward()
            opt_g.step()
        with torch.no_grad():
            w_g_d = gate_lin.weight.detach().squeeze(0).cpu().numpy().astype(np.float64)
            b_g = float(gate_lin.bias.detach().item())

        if B_basis is None:
            A_h = M1.astype(np.float32)
            B_T_h = M2.T.astype(np.float32)
            bias_h = d_ot.astype(np.float32)
            gate_w_h = w_g_d.astype(np.float32)
        else:
            # Orthonormal basis => B_pinv = B_basis^T exactly!
            A_h = (M1 @ B_basis.T).astype(np.float32)
            B_T_h = (M2.T @ B_basis.T).astype(np.float32)
            bias_h = (d_ot @ B_basis.T).astype(np.float32)
            gate_w_h = (B_basis @ w_g_d).astype(np.float32)

        layers.append(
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
                "A_b64": f32_b64(A_h),
                "B_T_b64": f32_b64(B_T_h),
                "bias_b64": f32_b64(bias_h),
                "gate_w_b64": f32_b64(gate_w_h),
            }
        )

    return {
        "name": name,
        "source": f"OpenFrontier-10K ({subspace_mode}, R={rank})",
        "mode": subspace_mode,
        "scale": 1.0,
        "layers": layers,
    }


def fetch_deepmath_openfrontier(cache_path: Path, target_rows: int = 120) -> list[dict[str, Any]]:
    """Fetch verified ml_math rows from zwhe99/DeepMath-103K inside aimar00/OpenFrontier-10K
    so Train and Test come strictly from the SAME distribution (no sub-dataset shift)."""
    if cache_path.exists():
        rows = [json.loads(l) for l in cache_path.read_text().splitlines() if l.strip()]
        if len(rows) >= target_rows:
            return rows[:target_rows]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Scan across OpenFrontier-10K in strides to collect DeepMath-103K + general ml_math evenly
    for offset in range(0, 12000, 100):
        if len(collected) >= target_rows:
            break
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
        try:
            data = http_json(url, timeout=30.0)
        except Exception:
            continue
        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            r = item.get("row", {})
            if r.get("domain") != "ml_math":
                continue
            src = str(r.get("source") or "")
            if "DeepMath" not in src:
                continue
            rid = str(r.get("id", ""))
            if rid in seen_ids:
                continue
            sol = (r.get("solution") or "").strip()
            gold = extract_boxed(sol)
            prompt = (r.get("prompt") or "").strip()
            if not gold or len(gold) > 64 or not prompt or len(prompt) > 1800:
                continue
            seen_ids.add(rid)
            collected.append(
                {
                    "id": rid,
                    "source": src,
                    "prompt": prompt,
                    "reasoning": (r.get("reasoning") or "").strip(),
                    "solution": sol,
                    "gold_boxed": gold,
                    "model": r.get("model", ""),
                    "difficulty": r.get("difficulty", ""),
                }
            )
            if len(collected) >= target_rows:
                break
        time.sleep(0.08)

    with cache_path.open("w") as f:
        for r in collected:
            f.write(json.dumps(r) + "\n")
    return collected


def main() -> None:
    ap = argparse.ArgumentParser(description="Shuffled IID Control-Brane Validation")
    ap.add_argument("--base-url", default="http://127.0.0.1:8029")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument(
        "--pack",
        default="/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin",
    )
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--eval-max-tokens", type=int, default=1280)
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument(
        "--out-dir",
        default="/home/m/.local/share/autobrane/control_branes/iid_deepmath_v1",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model cleanly
    load_res = http_json(f"{args.base_url}/v1/load", {"model": args.model}, timeout=120.0)
    if not load_res.get("ok"):
        raise RuntimeError(f"Failed to load {args.model}: {load_res}")
    clear_control_brane(args.base_url, args.model)

    pack = load_xbrn_v1(args.pack)
    tap_indices = list(range(pack.num_taps))
    target_layers = [pack.layer_indices[i] for i in tap_indices]

    cache_file = out_dir.parent / "cache" / "openfrontier_deepmath_only.jsonl"
    all_rows = fetch_deepmath_openfrontier(cache_file, target_rows=args.n_train + args.n_test + 20)
    print(f"[1/6] Fetched {len(all_rows)} verified DeepMath-103K rows from OpenFrontier-10K.")
    if len(all_rows) < args.n_train + args.n_test:
        # Adjust gracefully if dataset has fewer than requested
        half = len(all_rows) // 2
        args.n_train = min(args.n_train, half)
        args.n_test = min(args.n_test, len(all_rows) - args.n_train)
        print(f"      Adjusted IID split to Train={args.n_train} / Test={args.n_test}")

    rng = random.Random(20261224)
    shuffled = list(all_rows)
    rng.shuffle(shuffled)
    train_rows = shuffled[: args.n_train]
    test_rows = shuffled[args.n_train : args.n_train + args.n_test]
    print(f"[2/6] Strict IID shuffled DeepMath split: Train={len(train_rows)} | Held-Out Test={len(test_rows)}")

    # Phase 3: Harvest train rollouts at eval_max_tokens so we get plenty of PASSED student trajectories!
    ro_file = out_dir / f"train_rollouts_{args.model}_{len(train_rows)}.json"
    rollouts: list[dict[str, Any]] = json.loads(ro_file.read_text()) if ro_file.exists() else []
    if len(rollouts) < len(train_rows):
        print(f"[3/6] Harvesting unguided train rollouts ({len(rollouts)} -> {len(train_rows)}, max_tok={args.eval_max_tokens})...")
        t0 = time.time()
        n_ok = sum(int(r["passed"]) for r in rollouts)
        for i in range(len(rollouts), len(train_rows)):
            row = train_rows[i]
            reas, ans = generate_chat(
                args.base_url, args.model, row["prompt"],
                max_tokens=args.eval_max_tokens, temperature=0.0, enable_thinking=False
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            ok = math_equiv(pred, row["gold_boxed"])
            n_ok += int(ok)
            rollouts.append({"id": row["id"], "student_text": full_s, "pred": pred, "gold": row["gold_boxed"], "passed": ok})
            ro_file.write_text(json.dumps(rollouts, indent=2))
            if (i + 1) % 8 == 0 or (i + 1) == len(train_rows):
                print(f"      train {i+1}/{len(train_rows)} | pass={n_ok}/{i+1} ({100*n_ok/(i+1):.1f}%) | {time.time()-t0:.0f}s")

    # Phase 4: Extract dense all_tokens clouds: student_all, student_fail, student_pass, teacher
    npz_file = out_dir / f"train_clouds_{args.model}_{len(train_rows)}.npz"
    if npz_file.exists():
        z = np.load(npz_file)
        h_s_all, h_s_fail, h_s_pass, h_teach = z["h_s_all"], z["h_s_fail"], z["h_s_pass"], z["h_teach"]
    else:
        print(f"[4/6] Extracting dense all_tokens clouds across {len(train_rows)} IID train problems...")
        s_all_c, s_fail_c, s_pass_c, t_c = [], [], [], []
        for row, ro in zip(train_rows, rollouts):
            pref = row["prompt"] + "\n\n"
            t_comp = build_teacher_completion(row, 1400)
            s_comp = (ro["student_text"] or "Let us solve this.")[:1400]
            p_len = extract_residuals(args.base_url, args.model, [pref], [target_layers[0]], pool="all_tokens", batch_size=1).shape[0]
            f_arr = extract_residuals(args.base_url, args.model, [pref + s_comp], target_layers, pool="all_tokens", batch_size=1)
            t_arr = extract_residuals(args.base_url, args.model, [pref + t_comp], target_layers, pool="all_tokens", batch_size=1)
            if f_arr.shape[0] > p_len + 2:
                toks = f_arr[p_len:]
                s_all_c.append(toks)
                if ro["passed"]:
                    s_pass_c.append(toks)
                else:
                    s_fail_c.append(toks)
            if t_arr.shape[0] > p_len + 2:
                t_c.append(t_arr[p_len:])
        h_s_all = np.concatenate(s_all_c, axis=0)
        h_s_fail = np.concatenate(s_fail_c, axis=0) if s_fail_c else h_s_all
        h_s_pass = np.concatenate(s_pass_c, axis=0) if s_pass_c else h_s_all
        h_teach = np.concatenate(t_c, axis=0)
        np.savez(npz_file, h_s_all=h_s_all, h_s_fail=h_s_fail, h_s_pass=h_s_pass, h_teach=h_teach)
    print(
        f"      Clouds: student_fail={h_s_fail.shape[0]:,}, student_pass={h_s_pass.shape[0]:,}, "
        f"teacher={h_teach.shape[0]:,}"
    )

    # Phase 5: Fit Dimensionality Scaling Suite (256D vs Hybrid-512D vs Full-2048D) + On-Policy + Null
    print("[5/6] Fitting 256D, Hybrid-512D (PK+OOB), Full-H (2048D), On-Policy (fail->pass), Static Pin & Random Null...")
    portable_teach, teach_specs = fit_portable_xenobrane_controllers(
        pack=pack, tap_indices=tap_indices, h_free=h_s_all, h_teacher=h_teach, rank=args.rank, cov_shrink=0.15
    )
    hybrid512_spec = fit_subspace_ot_gated(
        pack, tap_indices, h_s_all, h_teach, subspace_mode="hybrid512", rank=64, cov_shrink=0.20,
        name="openfrontier-ot-hybrid512"
    )
    fullh_spec = fit_subspace_ot_gated(
        pack, tap_indices, h_s_all, h_teach, subspace_mode="fullH", rank=64, cov_shrink=0.25,
        name="openfrontier-ot-fullH-2048d"
    )
    onpolicy_hybrid_spec = fit_subspace_ot_gated(
        pack, tap_indices, h_s_fail, h_s_pass, subspace_mode="hybrid512", rank=48, cov_shrink=0.25,
        name="openfrontier-onpolicy-hybrid512"
    )
    (out_dir / "portable_teacher_ot_256d.json").write_text(json.dumps(portable_teach))
    (out_dir / "teacher_ot_256d.cbrane.json").write_text(json.dumps(teach_specs["ot_gated_all"]))
    (out_dir / "teacher_ot_hybrid512.cbrane.json").write_text(json.dumps(hybrid512_spec))
    (out_dir / "teacher_ot_fullH.cbrane.json").write_text(json.dumps(fullh_spec))
    (out_dir / "onpolicy_ot_hybrid512.cbrane.json").write_text(json.dumps(onpolicy_hybrid_spec))

    # Phase 6: Pre-registered safe-gain evaluation on strictly held-out IID Test
    roster = [
        ("baseline", None, 0.0),
        ("random_null_256d", teach_specs["random_null"], 0.35),
        ("static_pin_256d", teach_specs["static_pin"], 0.25),
        ("ot_gated_256d", teach_specs["ot_gated_all"], 0.35),
        ("ot_gated_hyb512", hybrid512_spec, 0.35),
        ("ot_gated_fullH", fullh_spec, 0.35),
        ("onpolicy_hyb512", onpolicy_hybrid_spec, 0.35),
    ]

    report: dict[str, Any] = {"n_train": len(train_rows), "n_test": len(test_rows), "nll": {}, "ood_prose": {}, "accuracy": {}, "significance": {}}
    test_pairs = [(r["prompt"] + "\n\n", build_teacher_completion(r, 1200)) for r in test_rows]

    def score_nll(pairs):
        tot_nll, tot_tok = 0.0, 0
        per = []
        for pref, comp in pairs:
            nll, ntok = eval_conditional_nll(args.base_url, args.model, pref, comp)
            tot_nll += nll * ntok
            tot_tok += ntok
            per.append(nll)
        return tot_nll / max(1, tot_tok), per

    print(f"[6/6] Evaluating 5 controllers on {len(test_rows)} strictly held-out IID DeepMath problems...")
    base_m, base_p = [], []
    for cname, sp_obj, sc in roster:
        if sp_obj is None:
            clear_control_brane(args.base_url, args.model)
        else:
            mount_control_brane(args.base_url, args.model, dict(sp_obj, scale=sc))
        mn, ml = score_nll(test_pairs)
        pn, pl = score_nll(GENERAL_PROSE_SUITE)
        if cname == "baseline":
            base_m, base_p = ml, pl
            ms = ps = {"mean_delta_nll": 0.0}
        else:
            ms = paired_nll_stats(base_m, ml)
            ps = paired_nll_stats(base_p, pl)
        report["nll"][cname] = {"scale": sc, "nll": round(mn, 5), "ppl": round(math.exp(mn), 4), "stats": ms}
        report["ood_prose"][cname] = {"scale": sc, "nll": round(pn, 5), "ppl": round(math.exp(pn), 4), "stats": ps}
        print(
            f"  [IID NLL] {cname:18s} (s={sc:.2f}) | Math={mn:.4f} ({ms.get('mean_delta_nll',0):+.4f}, p={ms.get('wilcoxon_p','-')}) "
            f"| ProseOOD={pn:.4f} ({ps.get('mean_delta_nll',0):+.4f})"
        )

    print(f"\n--- Strictly Held-Out IID Generative Math Exact-Match (N={len(test_rows)}, max_tok={args.eval_max_tokens}) ---")
    for cname, sp_obj, sc in roster:
        if sp_obj is None:
            clear_control_brane(args.base_url, args.model)
        else:
            mount_control_brane(args.base_url, args.model, dict(sp_obj, scale=sc))
        cache_gen = out_dir / f"gen_{cname}_s{sc:.2f}.json"
        items = json.loads(cache_gen.read_text()) if cache_gen.exists() else []
        t0 = time.time()
        for i in range(len(items), len(test_rows)):
            row = test_rows[i]
            reas, ans = generate_chat(
                args.base_url, args.model, row["prompt"],
                max_tokens=args.eval_max_tokens, temperature=0.0, enable_thinking=False
            )
            full_s = f"{reas}\n\n{ans}".strip() if reas else ans.strip()
            pred = extract_boxed(ans) or extract_boxed(full_s)
            ok = math_equiv(pred, row["gold_boxed"])
            items.append({"id": row["id"], "passed": ok, "boxed": pred is not None, "pred": pred, "gold": row["gold_boxed"], "chars": len(full_s)})
            cache_gen.write_text(json.dumps(items, indent=2))
            if (i + 1) % 10 == 0 or (i + 1) == len(test_rows):
                corr = sum(int(x["passed"]) for x in items)
                bx = sum(int(x["boxed"]) for x in items)
                print(f"  [IID GEN] {cname:18s} {i+1:2d}/{len(test_rows)} | acc={corr}/{i+1} ({100*corr/(i+1):.1f}%) | boxed={bx}/{i+1} | prec={100*corr/max(1,bx):.1f}% | {time.time()-t0:.0f}s")
        corr = sum(int(x["passed"]) for x in items)
        bx = sum(int(x["boxed"]) for x in items)
        report["accuracy"][cname] = {
            "scale": sc, "correct": corr, "boxed": bx, "total": len(items),
            "accuracy_pct": round(100.0 * corr / max(1, len(items)), 2),
            "precision_given_boxed_pct": round(100.0 * corr / max(1, bx), 2),
            "flags": [bool(x["passed"]) for x in items],
        }

    bf = report["accuracy"]["baseline"]["flags"]
    nf = report["accuracy"]["random_null_256d"]["flags"]
    sf = report["accuracy"]["static_pin_256d"]["flags"]
    report["significance"] = {}
    for cname, _, _ in roster:
        if cname == "baseline":
            continue
        cf = report["accuracy"][cname]["flags"]
        report["significance"][f"{cname}_vs_base"] = mcnemar_exact(bf, cf)
        if cname != "random_null_256d":
            report["significance"][f"{cname}_vs_null"] = mcnemar_exact(nf, cf)
        if cname not in {"random_null_256d", "static_pin_256d"}:
            report["significance"][f"{cname}_vs_static"] = mcnemar_exact(sf, cf)
    clear_control_brane(args.base_url, args.model)
    out_path = out_dir / "iid_validation_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\n=== IID EXACT PAIRED MCNEMAR SIGNIFICANCE ===")
    for k, v in report["significance"].items():
        print(f"  {k:26s}: gained={v['gained']} lost={v['lost']} p={v['p_two_sided']}")
    print(f"Saved IID report to {out_path}")


if __name__ == "__main__":
    main()
