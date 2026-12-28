#!/usr/bin/env python3
"""
Xeno-KD: Cross-Tokenizer Frontier Hidden-State + Text Dual Distillation (Qwen4-35B -> Choir-1.15B)
==================================================================================================
Why did Pure Geometric Transplant (`KL(p_base) + Xeno-Geom`, zero CE) boost unseen 1,500-concept
MNN@25 from 75.86% -> 80.27% (+4.41pp) while leaving zero-shot MC accuracy flat?
Because anchoring logits to `p_base` froze the output head to base Choir's original predictions!

Here we allow the output head & coda to learn on strictly disjoint training splits (2,000 SciQ-train
with concept support explanations + 1,000 ARC-train, ZERO overlap with SciQ-test / ARC-test /
OpenBookQA / MMLU-57 / WinoGrande), and compare 3 strictly matched Rank-32 LoRAs on Choir-1.15B:
  1. sft_ce_only         : Standard text SFT CE + 0.15*KL(p_base)
  2. sft_plus_random_geom: Exact same SFT CE + 0.15*KL + geometric loss on RANDOMLY PERMUTED z_qwen4
  3. sft_plus_xeno_kd    : Exact same SFT CE + 0.15*KL + Cross-Tokenizer 256D Xenobrane Distillation
                           (Cosine + Batch Gram Matrix matching Choir's h_core_out -> Qwen4-35B L19
                           in the shared 256D Xenobrane space, despite totally different tokenizers!)

Evaluates on ALL 9,165 zero-shot items (including 3 strictly OOD benchmarks: OpenBookQA 500,
MMLU-57 2,850, WinoGrande 1,267) + 1,500 unseen FHK concepts + WikiText-103 BPB!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/home/m/Code/Choir/choir800m")
sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
from control_brane_lab import extract_residuals, http_json, load_xbrn_v1, normalize_h
from model import Choir800M, Choir800MConfig
from validate_pure_xeno_transplant import attach_lora, build_or_load_full_suite, eval_suite_full, load_saved_lora
from xeno_graft_choir import eval_heldout_geometry, extract_choir_concept_vecs, mcnemar_exact


def build_or_load_train_science(cache_path: Path, n_sciq: int = 2000, n_arc: int = 1000) -> List[Dict[str, str]]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from datasets import load_dataset
    rng = random.Random(20261225)
    rows: List[Dict[str, str]] = []

    # 1. SciQ TRAIN split (strictly disjoint from SciQ test!)
    ds = load_dataset("allenai/sciq", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    for i in idxs:
        ex = ds[i]
        sup = (ex.get("support") or "").strip()
        q = (ex.get("question") or "").strip()
        a = (ex.get("correct_answer") or "").strip()
        if not q or not a:
            continue
        # Mix both direct Q->A (matches zero-shot eval format) and Concept+Q->A!
        if sup and len(rows) % 2 == 0:
            text = f"Concept: {sup[:420]}\nQuestion: {q}\nAnswer: {a}"
        else:
            text = f"Question: {q}\nAnswer: {a}"
        rows.append({"src": "sciq_train", "prompt_prefix": f"Question: {q}\nAnswer:", "text": text})
        if len(rows) >= n_sciq:
            break

    # 2. ARC-Easy + ARC-Challenge TRAIN splits (strictly disjoint from ARC test!)
    arc_pool = []
    for sub in ["ARC-Easy", "ARC-Challenge"]:
        ds = load_dataset("allenai/ai2_arc", sub, split="train")
        for ex in ds:
            labels, texts = ex["choices"]["label"], ex["choices"]["text"]
            if ex["answerKey"] not in labels:
                continue
            ans_txt = texts[labels.index(ex["answerKey"])].strip()
            q = ex["question"].strip()
            arc_pool.append({
                "src": f"{sub.lower()}_train",
                "prompt_prefix": f"Question: {q}\nAnswer:",
                "text": f"Question: {q}\nAnswer: {ans_txt}",
            })
    rng.shuffle(arc_pool)
    rows.extend(arc_pool[:n_arc])
    rng.shuffle(rows)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows), encoding="utf-8")
    print(f"[data] Cached {len(rows)} strictly train-split science QA items -> {cache_path}", flush=True)
    return rows


def harvest_qwen4_xeno_targets(
    rows: List[Dict[str, str]],
    out_npy: Path,
    base_url: str = "http://127.0.0.1:8029",
) -> np.ndarray:
    """Extract Qwen4-35B L19 (48% depth) projected into the shared 256D Xenobrane space for all train items."""
    if out_npy.exists():
        arr = np.load(out_npy)
        if arr.shape == (len(rows), 256):
            print(f"[qwen4] Loaded cached Qwen4-35B 256D Xenobrane targets: {arr.shape}", flush=True)
            return arr

    # Start temporary isolated autobrane-serve on port 8029, extract, then kill immediately to free RTX 4090!
    srv = subprocess.Popen(
        [
            "/home/m/Code/Autobrane/build/apps/serve/autobrane-serve",
            "--config", "/home/m/.gemini/antigravity/brain/71abb426-fd04-4a85-8d26-30f1db57f434/scratch/cb_config.yaml",
            "--port", "8029",
            "--no-hermes",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(45):
            try:
                r = http_json(f"{base_url}/v1/load", {"model": "qwen4"}, timeout=120.0)
                if r.get("ok"):
                    break
            except Exception:
                time.sleep(2.0)

        qpack = load_xbrn_v1("/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin")
        # Tap 1 = L19 (48% depth, peak conceptual consensus hub!)
        tap_idx = 1
        layer_id = qpack.layer_indices[tap_idx]
        texts = [r["text"] for r in rows]
        print(f"[qwen4] Extracting Qwen4-35B L{layer_id} mean-pooled residuals for {len(texts)} train items...", flush=True)
        t0 = time.time()
        h_all = extract_residuals(base_url, "qwen4", texts, [layer_id], pool="mean", batch_size=32)  # [N, 1, 2048]
        h_mat = h_all[:, 0, :]
        h_hat = normalize_h(h_mat, qpack.mu_x[tap_idx])
        z = (h_hat @ qpack.w_pk[tap_idx]).astype(np.float32)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
        np.save(out_npy, z)
        print(f"[qwen4] Extracted & projected {z.shape} in {time.time()-t0:.1f}s -> {out_npy}", flush=True)
        return z
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        time.sleep(2.0)


def train_xeno_kd(
    ckpt_dir: str,
    mode: str,  # "sft_ce_only" | "sft_plus_random_geom" | "sft_plus_xeno_kd"
    rows: List[Dict[str, str]],
    Z_teacher: np.ndarray,
    fhk_prompts: List[str],
    U_fhk_tr: np.ndarray,
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
    tok,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1.5e-4,
    rank: int = 32,
    save_path: Optional[Path] = None,
) -> Choir800M:
    cfg = Choir800MConfig.from_native_json(str(Path(ckpt_dir) / "config.json"))
    amp_dtype = torch.bfloat16

    ref_model = Choir800M(cfg)
    ref_model.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    ref_model = ref_model.to(device=device, dtype=amp_dtype).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model = Choir800M(cfg)
    model.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    model = model.to(device=device, dtype=amp_dtype)
    # Core + Coda (layers 2..10) so readout co-adapts cleanly with conceptual geometry!
    lora_params = attach_lora(model, layer_range=(2, 10), rank=rank)
    print(f"\n[TRAIN] {mode:24s} | params={sum(p.numel() for p in lora_params):,} | N={len(rows)} x {epochs}ep", flush=True)

    enc_qa = [tok.encode(r["text"], add_special_tokens=False)[:160] for r in rows]
    enc_fhk = [tok.encode(p, add_special_tokens=False)[:96] for p in fhk_prompts]

    Z_t = Z_teacher.copy().astype(np.float32)
    U_f = U_fhk_tr.copy().astype(np.float32)
    if mode == "sft_plus_random_geom":
        rng_r = np.random.default_rng(88888)
        Z_t = Z_t[rng_r.permutation(len(Z_t))]
        U_f = U_f[rng_r.permutation(len(U_f))]

    Z_dev = torch.tensor(Z_t, dtype=torch.float32, device=device)
    U_dev = torch.tensor(U_f, dtype=torch.float32, device=device)
    mu_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    steps_per_ep = len(rows) // batch_size
    total_steps = epochs * steps_per_ep
    t0 = time.time()
    step = 0

    def project_z(h_core: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = (h_core.float() * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        hu = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        hc = hu - mu_dev[None, :]
        hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        z = hc @ W_dev
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    for ep in range(epochs):
        rng_ep = np.random.default_rng(202612 + ep)
        order = rng_ep.permutation(len(rows))
        fhk_order = rng_ep.permutation(len(fhk_prompts))
        fhk_ptr = 0
        model.train()

        for a in range(0, len(order) - batch_size + 1, batch_size):
            b_idx = order[a : a + batch_size]
            chunk = [enc_qa[int(i)] for i in b_idx]
            smax = max(len(ids) for ids in chunk)
            x = torch.zeros((batch_size, smax), dtype=torch.long, device=device)
            mask = torch.zeros((batch_size, smax), dtype=torch.float32, device=device)
            for bi, ids in enumerate(chunk):
                x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                mask[bi, : len(ids)] = 1.0

            step += 1
            cur_lr = lr * (step / 20.0) if step <= 20 else lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 20) / max(1, total_steps - 20))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                ref_logits = ref_model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(x, n_passes=4, muse_mode="trunk", use_ckpt=True, return_hidden=True, bptt_steps=4)
                logits = out["logits"]
                h_core = out["hidden_core"]

            shift_l = logits[:, :-1, :].float()
            shift_y = x[:, 1:]
            shift_m = mask[:, 1:]
            ce_tok = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1), reduction="none").reshape_as(shift_m)
            loss_ce = (ce_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            ref_lp = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
            stu_lp = F.log_softmax(shift_l, dim=-1)
            kl_tok = (ref_lp.exp() * (ref_lp - stu_lp)).sum(dim=-1)
            loss_kl = (kl_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            z_qa = project_z(h_core, mask)
            zt = Z_dev[torch.tensor(b_idx, dtype=torch.long, device=device)]
            loss_cos = (1.0 - (z_qa * zt).sum(dim=-1)).mean()
            loss_gram = F.mse_loss(z_qa @ z_qa.T, zt @ zt.T)

            if mode == "sft_ce_only":
                loss = loss_ce + 0.15 * loss_kl
            else:
                loss = loss_ce + 0.15 * loss_kl + 1.5 * loss_cos + 4.0 * loss_gram

            # Every 2nd step for geometric modes, also anchor onto a 32-concept batch of the 5-Frontier FHK Xenobrane (ZERO CE!)
            if mode != "sft_ce_only" and (step % 2 == 0):
                if fhk_ptr + batch_size > len(fhk_order):
                    fhk_ptr = 0
                f_idx = fhk_order[fhk_ptr : fhk_ptr + batch_size]
                fhk_ptr += batch_size
                f_chunk = [enc_fhk[int(i)] for i in f_idx]
                fmax = max(len(ids) for ids in f_chunk)
                xf = torch.zeros((batch_size, fmax), dtype=torch.long, device=device)
                mf = torch.zeros((batch_size, fmax), dtype=torch.float32, device=device)
                for bi, ids in enumerate(f_chunk):
                    xf[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    mf[bi, : len(ids)] = 1.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_f = model(xf, n_passes=4, muse_mode="trunk", use_ckpt=True, return_logits=False, return_hidden=True, bptt_steps=4)["hidden_core"]
                zf = project_z(h_f, mf)
                uf = U_dev[torch.tensor(f_idx, dtype=torch.long, device=device)]
                loss = loss + 1.5 * (1.0 - (zf * uf).sum(dim=-1)).mean() + 4.0 * F.mse_loss(zf @ zf.T, uf @ uf.T)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

            if step % 90 == 0 or step == total_steps:
                print(
                    f"  step {step:3d}/{total_steps} | ce={loss_ce.item():.3f} kl={loss_kl.item():.4f} "
                    f"qwen_cos={loss_cos.item():.4f} gram={loss_gram.item():.5f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    del ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    if save_path is not None:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        torch.save(sd, save_path)
    return model.eval()


def main() -> None:
    ckpt_dir = "/home/m/Code/Choir/checkpoints/choir-1.15b-final"
    out_dir = Path("/home/m/.local/share/autobrane/control_branes/xeno_kd_choir")
    graft_dir = Path("/home/m/.local/share/autobrane/control_branes/xeno_graft_choir")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = build_or_load_train_science(out_dir / "science_train_3000.json", n_sciq=2000, n_arc=1000)
    Z_qwen4 = harvest_qwen4_xeno_targets(rows, out_dir / "qwen4_L19_xeno256_3000.npy")

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    suite, wt_text = build_or_load_full_suite(graft_dir / "benchmarks_full_9165.json")

    qpack = load_xbrn_v1("/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin")
    U_xeno = qpack.u_xeno.astype(np.float32)
    probes = json.loads(Path("/home/m/Code/Xenobrane/data/probes/full_human_knowledge_10000.json").read_text())["concepts"]
    prompts_all = [c["prompt"] for c in probes]

    rng = np.random.default_rng(2026)
    perm = rng.permutation(10000)
    tr_idx, te_idx = perm[:8500], perm[8500:]
    fhk_tr_prompts = [prompts_all[int(i)] for i in tr_idx]
    fhk_te_prompts = [prompts_all[int(i)] for i in te_idx]
    U_tr, U_te = U_xeno[tr_idx], U_xeno[te_idx]

    H_all = np.load(graft_dir / "choir_trunk_10k_hcore.npy")
    X = H_all[tr_idx].astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mu_tr = X.mean(axis=0).astype(np.float32)
    Xc = X - mu_tr[None, :]
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    W_pk = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(Xc.shape[1]), Xc.T @ U_tr.astype(np.float64)).astype(np.float32)

    report: Dict[str, Any] = {"n_train_qa": len(rows), "total_eval_items": sum(len(v) for v in suite.values()), "results": {}, "mcnemar": {}}
    flags_map: Dict[str, List[bool]] = {}
    task_flags: Dict[str, Dict[str, List[bool]]] = {}

    def record(name: str, model: Choir800M, mode: str = "trunk", bs: int = 24):
        geom = {}
        if mode == "trunk":
            H_te = extract_choir_concept_vecs(model, tok, fhk_te_prompts, device, n_passes=4, batch_size=64)
            geom = eval_heldout_geometry(H_te, U_te, mu_tr, W_pk)
        ev = eval_suite_full(
            name,
            lambda x: model(x, n_passes=4, muse_mode=mode, use_ckpt=False)["logits"],
            tok, suite, wt_text, device, bs=bs,
        )
        if geom:
            print(f"         unseen 1,500 concepts -> cos={geom['heldout_cos']:.4f} | MNN@25={geom['heldout_mnn25']:.4f} | CKA={geom['heldout_cka']:.4f}", flush=True)
        flags_map[name] = ev.pop("all_flags")
        task_flags[name] = ev.pop("flags_by_task")
        report["results"][name] = {"geometry_unseen_1500": geom, "benchmarks": ev}

    # Baseline
    cfg = Choir800MConfig.from_native_json(str(Path(ckpt_dir) / "config.json"))
    base = Choir800M(cfg)
    base.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    base = base.to(device=device, dtype=torch.bfloat16).eval()
    record("baseline", base, mode="trunk", bs=24)
    del base; gc.collect(); torch.cuda.empty_cache()

    # Train & eval 3 strictly matched conditions
    for mode in ["sft_ce_only", "sft_plus_random_geom", "sft_plus_xeno_kd"]:
        m = train_xeno_kd(
            ckpt_dir, mode, rows, Z_qwen4, fhk_tr_prompts, U_tr, mu_tr, W_pk, tok, device,
            epochs=3, batch_size=32, lr=1.5e-4, rank=32, save_path=(out_dir / f"{mode}.pt"),
        )
        record(mode, m, mode="trunk", bs=24)
        del m; gc.collect(); torch.cuda.empty_cache()

    # Bonus: Mount sft_plus_xeno_kd into FULL 9-MUSE CHOIR-1.15B (N=4) vs 9-Muse Baseline!
    print("\n=== BONUS: Full 9-Muse Choir-1.15B (N=4) with sft_plus_xeno_kd ===", flush=True)
    c_base = Choir800M(cfg)
    c_base.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    c_base.load_native_overlay(str(Path(ckpt_dir) / "overlay.safetensors"))
    c_base = c_base.to(device=device, dtype=torch.bfloat16).eval()
    record("choir9_baseline", c_base, mode="choir", bs=4)
    del c_base; gc.collect(); torch.cuda.empty_cache()

    c_xkd = load_saved_lora(ckpt_dir, out_dir / "sft_plus_xeno_kd.pt", (2, 10), device, load_muses=True)
    record("choir9_xeno_kd", c_xkd, mode="choir", bs=4)
    del c_xkd; gc.collect(); torch.cuda.empty_cache()

    # Exact paired McNemar stats (All 9,165 + Strictly OOD subset: OBQA+MMLU+WG = 4,617 items!)
    ood_tasks = ["openbookqa", "mmlu", "winogrande"]
    ind_tasks = ["sciq", "arc_easy", "arc_challenge"]

    def subset_flags(name: str, tlist: List[str]) -> List[bool]:
        out = []
        for tk in tlist:
            out.extend(task_flags[name][tk])
        return out

    print("\n=== EXACT PAIRED MCNEMAR (ALL 9,165 | IN-DOMAIN 4,548 | STRICTLY OOD 4,617) ===", flush=True)
    for cand in ["sft_ce_only", "sft_plus_random_geom", "sft_plus_xeno_kd"]:
        mc_all = mcnemar_exact(flags_map["baseline"], flags_map[cand])
        mc_ind = mcnemar_exact(subset_flags("baseline", ind_tasks), subset_flags(cand, ind_tasks))
        mc_ood = mcnemar_exact(subset_flags("baseline", ood_tasks), subset_flags(cand, ood_tasks))
        report["mcnemar"][f"{cand}_vs_base_all"] = mc_all
        report["mcnemar"][f"{cand}_vs_base_ind"] = mc_ind
        report["mcnemar"][f"{cand}_vs_base_ood"] = mc_ood
        print(
            f"  {cand:22s} vs base   | ALL={mc_all['net']:+4d} (p={mc_all['p_two_sided']:.5f}) "
            f"| IND={mc_ind['net']:+4d} (p={mc_ind['p_two_sided']:.5f}) "
            f"| OOD={mc_ood['net']:+4d} (p={mc_ood['p_two_sided']:.5f})",
            flush=True,
        )
        if cand != "sft_ce_only":
            mc_ce_all = mcnemar_exact(flags_map["sft_ce_only"], flags_map[cand])
            mc_ce_ood = mcnemar_exact(subset_flags("sft_ce_only", ood_tasks), subset_flags(cand, ood_tasks))
            report["mcnemar"][f"{cand}_vs_ce_all"] = mc_ce_all
            report["mcnemar"][f"{cand}_vs_ce_ood"] = mc_ce_ood
            print(
                f"  {cand:22s} vs ce     | ALL={mc_ce_all['net']:+4d} (p={mc_ce_all['p_two_sided']:.5f}) "
                f"| OOD={mc_ce_ood['net']:+4d} (p={mc_ce_ood['p_two_sided']:.5f})",
                flush=True,
            )

    mc_x_vs_r_all = mcnemar_exact(flags_map["sft_plus_random_geom"], flags_map["sft_plus_xeno_kd"])
    mc_x_vs_r_ood = mcnemar_exact(subset_flags("sft_plus_random_geom", ood_tasks), subset_flags("sft_plus_xeno_kd", ood_tasks))
    report["mcnemar"]["xeno_kd_vs_random_geom_all"] = mc_x_vs_r_all
    report["mcnemar"]["xeno_kd_vs_random_geom_ood"] = mc_x_vs_r_ood
    print(f"  sft_plus_xeno_kd       vs rand   | ALL={mc_x_vs_r_all['net']:+4d} (p={mc_x_vs_r_all['p_two_sided']:.5f}) | OOD={mc_x_vs_r_ood['net']:+4d} (p={mc_x_vs_r_ood['p_two_sided']:.5f})", flush=True)

    mc_c9 = mcnemar_exact(flags_map["choir9_baseline"], flags_map["choir9_xeno_kd"])
    mc_c9_ood = mcnemar_exact(subset_flags("choir9_baseline", ood_tasks), subset_flags("choir9_xeno_kd", ood_tasks))
    report["mcnemar"]["choir9_xeno_kd_vs_base_all"] = mc_c9
    report["mcnemar"]["choir9_xeno_kd_vs_base_ood"] = mc_c9_ood
    print(f"  choir9_xeno_kd         vs choir9 | ALL={mc_c9['net']:+4d} (p={mc_c9['p_two_sided']:.5f}) | OOD={mc_c9_ood['net']:+4d} (p={mc_c9_ood['p_two_sided']:.5f})", flush=True)

    rep_p = out_dir / "xeno_kd_report.json"
    rep_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete Xeno-KD report -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
