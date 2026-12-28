#!/usr/bin/env python3
"""Test Target-Attractor Xenobrane Transfer (Qwen4 -> Cascade-3-30B):
Transports ONLY the 256D Xenobrane target cloud (mu_T, Sigma_T) from Qwen4,
and solves Bures-Wasserstein OT against Cascade's own unlabeled baseline covariance!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
from control_brane_lab import (
    build_teacher_completion,
    clear_control_brane,
    eval_conditional_nll,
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
from shuffled_onpolicy_eval import fetch_deepmath_openfrontier
from validate_control_brane import GENERAL_PROSE_SUITE, lift_portable_to_target_pack, paired_nll_stats

BASE_URL = "http://127.0.0.1:8029"
OUT_DIR = Path("/home/m/.local/share/autobrane/control_branes/xeno_target_attractor_cascade")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_ot_and_gate_256d(Z_s: np.ndarray, Z_t: np.ndarray, rank: int = 48, cov_shrink: float = 0.15, seed: int = 42):
    K = Z_s.shape[1]
    zs = Z_s.astype(np.float64)
    zt = Z_t.astype(np.float64)
    mu_s = zs.mean(axis=0)
    mu_t = zt.mean(axis=0)
    zs_c = zs - mu_s[None, :]
    zt_c = zt - mu_t[None, :]
    cov_s = (zs_c.T @ zs_c) / max(1, len(zs) - 1)
    cov_t = (zt_c.T @ zt_c) / max(1, len(zt) - 1)
    S_reg = (1.0 - cov_shrink) * cov_s + cov_shrink * max(float(np.trace(cov_s)) / K, 1e-6) * np.eye(K)
    T_reg = (1.0 - cov_shrink) * cov_t + cov_shrink * max(float(np.trace(cov_t)) / K, 1e-6) * np.eye(K)

    S_half = sym_mat_pow(S_reg, 0.5)
    S_invhalf = sym_mat_pow(S_reg, -0.5)
    A_ot = S_invhalf @ sym_mat_pow(S_half @ T_reg @ S_half, 0.5) @ S_invhalf
    M_ot = A_ot - np.eye(K)
    d_ot = mu_t - A_ot @ mu_s

    U, S_vals, Vt = np.linalg.svd(M_ot, full_matrices=False)
    R = min(rank, 64, K, len(S_vals))
    sqS = np.sqrt(np.maximum(S_vals[:R], 1e-12))
    M1 = (sqS[:, None] * Vt[:R, :]).astype(np.float32)  # [R, K]
    M2 = (U[:, :R] * sqS[None, :]).astype(np.float32)   # [K, R]
    d_ot = d_ot.astype(np.float32)
    dz_mean = (mu_t - mu_s).astype(np.float32)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    n_sub = min(len(zs), len(zt), 5000)
    rng = np.random.default_rng(seed)
    is_idx = rng.choice(len(zs), size=n_sub, replace=False)
    it_idx = rng.choice(len(zt), size=n_sub, replace=False)
    gx = torch.from_numpy(np.concatenate([zs[is_idx], zt[it_idx]], axis=0).astype(np.float32)).to(dev)
    gy = torch.cat([torch.ones(n_sub, device=dev), torch.zeros(n_sub, device=dev)], dim=0)
    gate_lin = nn.Linear(K, 1).to(dev)
    opt = torch.optim.AdamW(gate_lin.parameters(), lr=8e-3, weight_decay=6.0)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(180):
        opt.zero_grad()
        loss = bce(gate_lin(gx).squeeze(-1), 0.15 + 0.70 * gy)
        loss.backward()
        opt.step()
    with torch.no_grad():
        w_g = gate_lin.weight.detach().squeeze(0).cpu().numpy().astype(np.float32)
        b_g = float(gate_lin.bias.detach().item())
        gs = float(torch.sigmoid(gate_lin(gx[:n_sub])).mean().item())
        gt = float(torch.sigmoid(gate_lin(gx[n_sub:])).mean().item())
    return M1, M2, d_ot, dz_mean, w_g, b_g, gs, gt


def main():
    t0 = time.time()
    cache_dm = Path("/home/m/.local/share/autobrane/control_branes/iid_deepmath_v1/deepmath_openfrontier_120.jsonl")
    rows = fetch_deepmath_openfrontier(cache_dm, target_rows=120)
    rng = np.random.default_rng(20261224)
    idx = rng.permutation(len(rows))
    train_rows = [rows[int(i)] for i in idx[:24]]
    test_rows = [rows[int(i)] for i in idx[36:72]]  # exact same 36 held-out IID DeepMath problems!

    # 1. Project Qwen4's teacher clouds into the SHARED 256D Xenobrane space
    qpack = load_xbrn_v1(
        "/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin"
    )
    q_taps = [0, 1, 2, 3]  # layers [9, 19, 29, 39]
    npz = np.load("/home/m/.local/share/autobrane/control_branes/iid_deepmath_v1/train_clouds_qwen4_36.npz")
    h_teach_q = npz["h_teach"]  # [16543, 4, 2048]
    z_teacher_qwen = {}
    for i, ti in enumerate(q_taps):
        ht = normalize_h(h_teach_q[:, i, :], qpack.mu_x[ti])
        z_teacher_qwen[i] = (ht @ qpack.w_pk[ti]).astype(np.float32)
    print(f"[1/4] Loaded Qwen4 256D Xenobrane teacher clouds: {[z.shape for z in z_teacher_qwen.values()]}")

    # 2. Load Cascade pack & map relative depths to Cascade taps
    cpack = load_xbrn_v1(
        "/home/m/.local/share/autobrane/xenobrane/autobrane_packs/cascade-frontier_xenobrane_10k_256d-autobrane.bin"
    )
    # Match layers closest to [12, 26, 42, 51]
    c_taps = [cpack.layer_indices.index(ly) for ly in [12, 26, 42, 51]]
    c_layers = [cpack.layer_indices[ti] for ti in c_taps]
    print(f"[2/4] Loading Cascade-3-30B on {BASE_URL} (taps={c_taps}, layers={c_layers})...")
    res = http_json(f"{BASE_URL}/v1/load", {"model": "cascade"}, timeout=120.0)
    if not res.get("ok"):
        raise RuntimeError(f"load cascade failed: {res}")
    clear_control_brane(BASE_URL, "cascade")

    # Extract Cascade unlabeled baseline clouds on 24 prompts (short 256-tok rollouts)
    cache_npz = OUT_DIR / "cascade_baseline_clouds_24.npz"
    if cache_npz.exists():
        print("      Loaded cached Cascade unlabeled baseline clouds.")
        c_npz = np.load(cache_npz)
        z_cascade = {i: c_npz[f"z_L{ly}"] for i, ly in enumerate(c_layers)}
    else:
        print("      Harvesting 24 unlabeled Cascade baseline rollouts (max_tok=256)...")
        full_texts = []
        for k, row in enumerate(train_rows):
            out, _ = generate_chat(BASE_URL, "cascade", row["prompt"], max_tokens=256, temperature=0.0)
            full_texts.append(f"Problem:\n{row['prompt']}\n\nSolution:\n{out}")
            if (k + 1) % 8 == 0:
                print(f"      cascade rollouts {k+1}/24 ({time.time()-t0:.0f}s)")
        print("      Extracting Cascade dense all_tokens clouds...")
        h_all = extract_residuals(BASE_URL, "cascade", full_texts, c_layers, pool="all_tokens", batch_size=4)
        z_cascade = {}
        for i, ti in enumerate(c_taps):
            hs = normalize_h(h_all[:, i, :], cpack.mu_x[ti])
            z_cascade[i] = (hs @ cpack.w_pk[ti]).astype(np.float32)
        np.savez(cache_npz, **{f"z_L{c_layers[i]}": z_cascade[i] for i in range(len(c_layers))})
        print(f"      Cascade unlabeled clouds: {[z.shape for z in z_cascade.values()]}")

    # Measure mean cosine between Cascade baseline mean and Qwen4 teacher mean in 256D Xenobrane!
    for i in range(len(c_layers)):
        ms = z_cascade[i].mean(axis=0)
        mt = z_teacher_qwen[i].mean(axis=0)
        cos = float(np.dot(ms, mt) / (np.linalg.norm(ms) * np.linalg.norm(mt) + 1e-8))
        print(f"      Layer pair Qwen L{qpack.layer_indices[q_taps[i]]} -> Cascade L{c_layers[i]}: cos(mu_S_casc, mu_T_qwen) = {cos:.3f}")

    # 3. Build Direct Lift vs Target-Attractor OT vs Target-Attractor Static vs Random Null
    portable_qwen = json.loads(
        Path("/home/m/.local/share/autobrane/control_branes/iid_deepmath_v1/portable_teacher_ot_256d.json").read_text()
    )
    spec_direct = lift_portable_to_target_pack(portable_qwen, cpack, use_gate=True)
    spec_direct["name"] = "xeno-direct-ot"

    ta_layers, static_layers, null_layers = [], [], []
    rng_null = np.random.default_rng(77771)

    for i, ti in enumerate(c_taps):
        ly = cpack.layer_indices[ti]
        H = cpack.hidden_dim
        mu = cpack.mu_x[ti]
        W = cpack.w_pk[ti]  # [H, 256]
        W_pinv = ridge_pinv_right(W, lam=1e-2)  # [256, H]

        M1, M2, d_ot, dz_mean, w_g, b_g, gs, gt = fit_ot_and_gate_256d(
            z_cascade[i], z_teacher_qwen[i], rank=48, cov_shrink=0.15, seed=42 + i
        )
        print(f"      Fitted Target-Attractor L{ly}: gate(casc)={gs:.2f}, gate(qwen_T)={gt:.2f}")

        def make_layer(M1_, M2_, d_, wg_, bg_, has_gate_=True, static_only_=False):
            R = 1 if static_only_ else M1_.shape[0]
            A_h = np.zeros((1, H), np.float32) if static_only_ else (M1_ @ W.T).astype(np.float32)
            BT_h = np.zeros((1, H), np.float32) if static_only_ else (M2_.T @ W_pinv).astype(np.float32)
            bias_h = (d_ @ W_pinv).astype(np.float32)
            gw_h = (W @ wg_).astype(np.float32) if has_gate_ else np.zeros(H, np.float32)
            return {
                "layer": int(ly),
                "hidden_dim": H,
                "rank": int(R),
                "nonlinear": False,
                "has_gate": bool(has_gate_),
                "layer_scale": 1.0,
                "max_rms_ratio": 0.25,
                "gate_b": float(bg_) if has_gate_ else 0.0,
                "mu_b64": f32_b64(mu),
                "A_b64": f32_b64(A_h),
                "B_T_b64": f32_b64(BT_h),
                "bias_b64": f32_b64(bias_h),
                "gate_w_b64": f32_b64(gw_h),
            }

        ta_layers.append(make_layer(M1, M2, d_ot, w_g, b_g, has_gate_=True, static_only_=False))
        static_layers.append(make_layer(M1, M2, dz_mean, w_g, b_g, has_gate_=False, static_only_=True))
        Q, _ = np.linalg.qr(rng_null.standard_normal((256, 256)))
        Q = Q.astype(np.float32)
        null_layers.append(make_layer(M1 @ Q, Q @ M2, Q @ d_ot, Q @ w_g, b_g, has_gate_=True, static_only_=False))

    def wrap(name, layers, scale=1.0):
        return {"name": name, "source": "Qwen4->Cascade Target-Attractor 256D", "scale": scale, "layers": layers}

    spec_ta = wrap("xeno-target-attractor-ot", ta_layers)
    spec_static = wrap("xeno-target-attractor-static", static_layers)
    spec_null = wrap("xeno-target-attractor-null", null_layers)
    (OUT_DIR / "xeno_target_attractor_cascade.cbrane.json").write_text(json.dumps(spec_ta))

    # 4. Evaluate NLL on 16 IID DeepMath (max_chars=450 for fast Cascade prefill) + 6 Prose OOD
    print("[3/4] Evaluating NLL on 16 IID DeepMath + 6 Prose OOD on Cascade-3-30B...")
    math_pairs = [(f"Problem:\n{r['prompt'][:700]}\n\nSolution:\n", build_teacher_completion(r, max_chars=450)) for r in test_rows[:16]]
    prose_pairs = [(p, c) for p, c in GENERAL_PROSE_SUITE[:6]]

    def eval_suite(pairs):
        return [eval_conditional_nll(BASE_URL, "cascade", pref, comp)[0] for pref, comp in pairs]

    clear_control_brane(BASE_URL, "cascade")
    base_m = eval_suite(math_pairs)
    base_p = eval_suite(prose_pairs)
    print(f"  baseline                     | Math={np.mean(base_m):.4f} | ProseOOD={np.mean(base_p):.4f}")

    report = {
        "target_model": "cascade",
        "source_model": "qwen4",
        "n_test_math": len(math_pairs),
        "n_ood_prose": len(prose_pairs),
        "baseline": {"math_nll": round(float(np.mean(base_m)), 5), "prose_nll": round(float(np.mean(base_p)), 5)},
        "results": {},
    }

    configs = [
        ("xeno_null_0.15", spec_null, 0.15),
        ("xeno_direct_ot_0.15", spec_direct, 0.15),
        ("xeno_ta_ot_0.15", spec_ta, 0.15),
        ("xeno_ta_static_0.15", spec_static, 0.15),
    ]
    for name, spec, scale in configs:
        s_copy = dict(spec)
        s_copy["scale"] = scale
        mount_control_brane(BASE_URL, "cascade", s_copy)
        m = eval_suite(math_pairs)
        p = eval_suite(prose_pairs)
        ms = paired_nll_stats(base_m, m)
        ps = paired_nll_stats(base_p, p)
        report["results"][name] = {
            "scale": scale,
            "math_nll": round(float(np.mean(m)), 5),
            "math_stats": ms,
            "prose_nll": round(float(np.mean(p)), 5),
            "prose_stats": ps,
        }
        print(
            f"  {name:28s} | Math={np.mean(m):.4f} ({ms['mean_delta_nll']:+.4f}, p={ms['wilcoxon_p']:.5f}) "
            f"| ProseOOD={np.mean(p):.4f} ({ps['mean_delta_nll']:+.4f}, p={ps['wilcoxon_p']:.4f})"
        )

    clear_control_brane(BASE_URL, "cascade")
    out_json = OUT_DIR / "target_attractor_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[4/4] Saved {out_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
