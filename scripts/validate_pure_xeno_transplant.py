#!/usr/bin/env python3
"""
High-Powered Validation of Pure Geometric Xeno-Transplant (5-Frontier -> Choir-1.15B)
=====================================================================================
Tests whether ZERO-CE Cross-Tokenizer Xenobrane Geometric Distillation (aligning Choir-1.15B's
pre-coda conceptual hub to the frozen 5-Frontier-Architecture 256D Xenobrane consensus:
Muse Glimmer + DeepSeek-V4.1 763B + NemoChonk-95B + Cascade-3 + Qwen4, Choir excluded)
produces genuine, statistically significant zero-shot capability gains across FULL public
science & conceptual knowledge benchmarks (9,165 items + 1,500 unseen concepts + WT-103 BPB):

  - SciQ (full test: 1,000 items, acc_norm)
  - OpenBookQA (full test: 500 items, acc_norm)
  - ARC-Easy (full test: 2,376 items, acc_norm)
  - ARC-Challenge (full test: 1,172 items, acc_norm)
  - MMLU-57 (balanced 50/subject x 57 = 2,850 items, acc)
  - WinoGrande (full val: 1,267 items, acc)
  Total: 9,165 strictly zero-shot items + exact paired McNemar tests!

Strictly controlled conditions (ALL ZERO TEXT CE LOSS on concept templates):
  1. baseline               (unmodified Choir-1.15B Trunk N=4)
  2. pure_random_geom_2ep   (EXACT ZERO-CE NULL: 0.5*KL + 3*cos_rand + 6*gram_rand, 2ep)
  3. xeno_pure_geom_2ep     (Core LoRA, 0.5*KL + 3*cos + 6*gram, 2ep — loaded from prior run)
  4. xeno_pure_geom_5ep     (Core LoRA, 0.75*KL + 4*cos + 8*gram, 5ep)
  5. xeno_pure_coda_5ep     (Core+Coda LoRA layers 2..9, 0.75*KL + 4*cos + 8*gram, 5ep)
  6. choir9_baseline        (Full 9-Muse Choir-1.15B N=4 baseline)
  7. choir9_xeno_best       (Full 9-Muse Choir-1.15B N=4 with best Trunk Xeno-Transplant mounted!)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/home/m/Code/Choir/choir800m")
sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
from control_brane_lab import load_xbrn_v1
from model import Choir800M, Choir800MConfig
from xeno_graft_choir import (
    LoRALinear,
    eval_heldout_geometry,
    eval_wikitext_bpb,
    extract_choir_concept_vecs,
    mcnemar_exact,
    score_continuations,
)


def build_or_load_full_suite(cache_path: Path) -> Tuple[Dict[str, List[dict]], str]:
    ext = json.loads(Path("/home/m/Code/Choir/results/benchmarks/extended_benchmarks_cache.json").read_text())
    wt_text = ext["wikitext103_text"]
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8")), wt_text

    from datasets import load_dataset
    print("[bench] Building FULL 9,165-item zero-shot science & knowledge suite...", flush=True)
    rng = random.Random(2026)
    suite: Dict[str, List[dict]] = {}

    # 1. FULL SciQ test (1,000 items)
    ds = load_dataset("allenai/sciq", split="test")
    sciq_items = []
    for ex in ds:
        opts = [ex["distractor1"], ex["distractor2"], ex["distractor3"], ex["correct_answer"]]
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        sciq_items.append({
            "ctx": f"Question: {ex['question']}\nAnswer:",
            "choices": [" " + opts[j].strip() for j in order],
            "ans": order.index(3),
            "norm": True,
        })
    suite["sciq"] = sciq_items

    # 2. FULL OpenBookQA test (500 items)
    suite["openbookqa"] = ext["openbookqa"]

    # 3. FULL ARC-Easy test (2,376 items)
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    items = []
    for ex in ds:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        items.append({"ctx": f"Question: {ex['question']}\nAnswer:", "choices": [" " + t for t in texts], "ans": labels.index(ex["answerKey"]), "norm": True})
    suite["arc_easy"] = items

    # 4. FULL ARC-Challenge test (1,172 items)
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in ds:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        items.append({"ctx": f"Question: {ex['question']}\nAnswer:", "choices": [" " + t for t in texts], "ans": labels.index(ex["answerKey"]), "norm": True})
    suite["arc_challenge"] = items

    # 5. MMLU-57 (50/subject x 57 = 2,850 items)
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: Dict[str, List[dict]] = {}
    for ex in ds:
        by_subj.setdefault(ex["subject"], []).append(ex)
    mmlu_items = []
    letters = ["A", "B", "C", "D"]
    for subj in sorted(by_subj.keys()):
        exs = list(by_subj[subj])
        rng.shuffle(exs)
        for ex in exs[:50]:
            opts = "\n".join(f"{letters[k]}. {ex['choices'][k]}" for k in range(4))
            mmlu_items.append({
                "ctx": f"Question: {ex['question']}\n{opts}\nAnswer:",
                "choices": [f" {letters[k]}" for k in range(4)],
                "ans": int(ex["answer"]),
                "norm": False,
            })
    suite["mmlu"] = mmlu_items

    # 6. FULL WinoGrande val (1,267 items)
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wg_items = []
    for ex in ds:
        sent = ex["sentence"]
        if "_" not in sent:
            continue
        pre, post = sent.split("_", 1)
        wg_items.append({"winogrande": True, "ctxs": [pre + ex["option1"], pre + ex["option2"]], "cont": post, "ans": int(ex["answer"]) - 1, "norm": False})
    suite["winogrande"] = wg_items

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(suite), encoding="utf-8")
    print(f"[bench] Cached FULL suite -> {cache_path} ({sum(len(v) for v in suite.values())} items)", flush=True)
    return suite, wt_text


def attach_lora(model: Choir800M, layer_range: Tuple[int, int], rank: int = 32) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for li in range(layer_range[0], layer_range[1]):
        blk = model.layers[li]
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
            if hasattr(blk, attr):
                wrapped = LoRALinear(getattr(blk, attr), rank=rank, alpha=float(rank))
                setattr(blk, attr, wrapped)
                params.extend([wrapped.lora_A, wrapped.lora_B])
    assert len(params) > 0
    return params


def eval_suite_full(
    name: str,
    forward_logits_fn,
    tok,
    suite: Dict[str, List[dict]],
    wt_text: str,
    device: torch.device,
    bs: int = 24,
) -> Dict[str, Any]:
    t0 = time.time()
    res: Dict[str, Any] = {"tasks": {}, "flags_by_task": {}, "all_flags": []}
    accs = []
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
    res["macro_avg"] = round(float(np.mean(accs)), 2)
    res["micro_acc"] = round(100.0 * sum(res["all_flags"]) / len(res["all_flags"]), 2)
    res["total_correct"] = sum(res["all_flags"])
    res["total_n"] = len(res["all_flags"])
    res["wt103_bpb"] = eval_wikitext_bpb(forward_logits_fn, tok, wt_text, device)
    t = res["tasks"]
    print(
        f"  [FULL] {name:24s} | Macro={res['macro_avg']:5.2f}% Micro={res['micro_acc']:5.2f}% "
        f"({res['total_correct']}/{res['total_n']}) | SciQ={t['sciq']['acc']:5.2f} OBQA={t['openbookqa']['acc']:5.2f} "
        f"ARCE={t['arc_easy']['acc']:5.2f} ARCC={t['arc_challenge']['acc']:5.2f} MMLU={t['mmlu']['acc']:5.2f} "
        f"WG={t['winogrande']['acc']:5.2f} | BPB={res['wt103_bpb']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def train_pure_geom(
    ckpt_dir: str,
    name: str,
    train_prompts: List[str],
    U_target_np: np.ndarray,
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
    tok,
    device: torch.device,
    layer_range: Tuple[int, int] = (2, 8),
    epochs: int = 2,
    w_kl: float = 0.50,
    w_cos: float = 3.0,
    w_gram: float = 6.0,
    lr: float = 2e-4,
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
    lora_params = attach_lora(model, layer_range=layer_range, rank=rank)
    print(
        f"\n[TRAIN] {name:24s} | layers={layer_range} params={sum(p.numel() for p in lora_params):,} "
        f"| ep={epochs} w_kl={w_kl} w_cos={w_cos} w_gram={w_gram}",
        flush=True,
    )

    enc = [tok.encode(p, add_special_tokens=False)[:96] for p in train_prompts]
    U_dev = torch.tensor(U_target_np.astype(np.float32), dtype=torch.float32, device=device)
    mu_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    bs = 32
    total_steps = epochs * (len(train_prompts) // bs)
    t0 = time.time()
    step = 0

    for ep in range(epochs):
        rng_ep = np.random.default_rng(2026 + ep)
        order = rng_ep.permutation(len(train_prompts))
        model.train()
        for a in range(0, len(order) - bs + 1, bs):
            b_idx = order[a : a + bs]
            chunk = [enc[int(i)] for i in b_idx]
            smax = max(len(ids) for ids in chunk)
            x = torch.zeros((bs, smax), dtype=torch.long, device=device)
            mask = torch.zeros((bs, smax), dtype=torch.float32, device=device)
            for bi, ids in enumerate(chunk):
                x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                mask[bi, : len(ids)] = 1.0

            step += 1
            cur_lr = lr * (step / 25.0) if step <= 25 else lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 25) / max(1, total_steps - 25))))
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
            shift_m = mask[:, 1:]
            ref_lp = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
            stu_lp = F.log_softmax(shift_l, dim=-1)
            kl_tok = (ref_lp.exp() * (ref_lp - stu_lp)).sum(dim=-1)
            loss_kl = (kl_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            pooled = (h_core.float() * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            hu = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hc = hu - mu_dev[None, :]
            hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z = hc @ W_dev
            z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            u_tgt = U_dev[torch.tensor(b_idx, dtype=torch.long, device=device)]
            loss_cos = (1.0 - (z * u_tgt).sum(dim=-1)).mean()
            loss_gram = F.mse_loss(z @ z.T, u_tgt @ u_tgt.T)

            loss = w_kl * loss_kl + w_cos * loss_cos + w_gram * loss_gram
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

            if step % 150 == 0 or step == total_steps:
                print(
                    f"  step {step:4d}/{total_steps} | kl={loss_kl.item():.4f} cos={loss_cos.item():.4f} "
                    f"gram={loss_gram.item():.5f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    del ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    if save_path is not None:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        torch.save(sd, save_path)
    return model.eval()


def load_saved_lora(ckpt_dir: str, lora_path: Path, layer_range: Tuple[int, int], device: torch.device, load_muses: bool = False) -> Choir800M:
    cfg = Choir800MConfig.from_native_json(str(Path(ckpt_dir) / "config.json"))
    model = Choir800M(cfg)
    model.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    if load_muses:
        model.load_native_overlay(str(Path(ckpt_dir) / "overlay.safetensors"))
    model = model.to(device=device, dtype=torch.bfloat16)
    attach_lora(model, layer_range=layer_range, rank=32)
    sd = torch.load(lora_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    return model.eval()


def main() -> None:
    ckpt_dir = "/home/m/Code/Choir/checkpoints/choir-1.15b-final"
    out_dir = Path("/home/m/.local/share/autobrane/control_branes/xeno_graft_choir")
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

    suite, wt_text = build_or_load_full_suite(out_dir / "benchmarks_full_9165.json")

    qpack = load_xbrn_v1("/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin")
    U_xeno = qpack.u_xeno.astype(np.float32)
    probes = json.loads(Path("/home/m/Code/Xenobrane/data/probes/full_human_knowledge_10000.json").read_text())["concepts"]
    prompts_all = [c["prompt"] for c in probes]

    rng = np.random.default_rng(2026)
    perm = rng.permutation(10000)
    tr_idx, te_idx = perm[:8500], perm[8500:]
    train_prompts = [prompts_all[int(i)] for i in tr_idx]
    test_prompts = [prompts_all[int(i)] for i in te_idx]
    U_tr, U_te = U_xeno[tr_idx], U_xeno[te_idx]

    # Compute frozen Plato's Key from cached H_all (fit strictly on 8,500 train concepts)
    H_all = np.load(out_dir / "choir_trunk_10k_hcore.npy")
    X = H_all[tr_idx].astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mu_tr = X.mean(axis=0).astype(np.float32)
    Xc = X - mu_tr[None, :]
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    W_pk = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(Xc.shape[1]), Xc.T @ U_tr.astype(np.float64)).astype(np.float32)

    report: Dict[str, Any] = {"total_items": sum(len(v) for v in suite.values()), "results": {}, "mcnemar": {}}
    flags_map: Dict[str, List[bool]] = {}
    task_flags: Dict[str, Dict[str, List[bool]]] = {}

    def record(name: str, model: Choir800M, mode: str = "trunk", bs: int = 24):
        if mode == "trunk":
            H_te_m = extract_choir_concept_vecs(model, tok, test_prompts, device, n_passes=4, batch_size=64)
            geom = eval_heldout_geometry(H_te_m, U_te, mu_tr, W_pk)
        else:
            geom = {}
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

    # 1. Baseline Trunk
    cfg = Choir800MConfig.from_native_json(str(Path(ckpt_dir) / "config.json"))
    base = Choir800M(cfg)
    base.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    base = base.to(device=device, dtype=torch.bfloat16).eval()
    record("baseline", base, mode="trunk", bs=24)
    del base; gc.collect(); torch.cuda.empty_cache()

    # 2. EXACT ZERO-CE RANDOM-GEOMETRY NULL (2 epochs)
    rng_null = np.random.default_rng(54321)
    U_tr_rand = U_tr[rng_null.permutation(len(U_tr))]
    m_null = train_pure_geom(
        ckpt_dir, "pure_random_geom_2ep", train_prompts, U_tr_rand, mu_tr, W_pk, tok, device,
        layer_range=(2, 8), epochs=2, w_kl=0.50, w_cos=3.0, w_gram=6.0,
        save_path=(out_dir / "pure_random_geom_2ep.pt"),
    )
    record("pure_random_geom_2ep", m_null, mode="trunk", bs=24)
    del m_null; gc.collect(); torch.cuda.empty_cache()

    # 3. Saved xeno_pure_geom_2ep (from prior run!)
    m_2ep = load_saved_lora(ckpt_dir, out_dir / "lora_xeno_pure_geom.pt", (2, 8), device)
    record("xeno_pure_geom_2ep", m_2ep, mode="trunk", bs=24)
    del m_2ep; gc.collect(); torch.cuda.empty_cache()

    # 4. Scaled xeno_pure_geom_5ep (Core layers 2..8, 5 epochs)
    m_5ep = train_pure_geom(
        ckpt_dir, "xeno_pure_geom_5ep", train_prompts, U_tr, mu_tr, W_pk, tok, device,
        layer_range=(2, 8), epochs=5, w_kl=0.75, w_cos=4.0, w_gram=8.0,
        save_path=(out_dir / "xeno_pure_geom_5ep.pt"),
    )
    record("xeno_pure_geom_5ep", m_5ep, mode="trunk", bs=24)
    del m_5ep; gc.collect(); torch.cuda.empty_cache()

    # 5. Core + Coda co-adapted xeno_pure_coda_5ep (layers 2..10, 5 epochs)
    m_coda = train_pure_geom(
        ckpt_dir, "xeno_pure_coda_5ep", train_prompts, U_tr, mu_tr, W_pk, tok, device,
        layer_range=(2, 10), epochs=5, w_kl=0.75, w_cos=4.0, w_gram=8.0,
        save_path=(out_dir / "xeno_pure_coda_5ep.pt"),
    )
    record("xeno_pure_coda_5ep", m_coda, mode="trunk", bs=24)
    del m_coda; gc.collect(); torch.cuda.empty_cache()

    # Pick best trunk Xeno-Transplant by macro_avg on trunk
    trunk_cands = [
        ("xeno_pure_geom_2ep", out_dir / "lora_xeno_pure_geom.pt", (2, 8)),
        ("xeno_pure_geom_5ep", out_dir / "xeno_pure_geom_5ep.pt", (2, 8)),
        ("xeno_pure_coda_5ep", out_dir / "xeno_pure_coda_5ep.pt", (2, 10)),
    ]
    best_name, best_path, best_range = max(trunk_cands, key=lambda c: report["results"][c[0]]["benchmarks"]["micro_acc"])
    print(f"\n=== BONUS: Mounting best Xeno-Transplant ({best_name}) into FULL 9-MUSE CHOIR-1.15B (N=4) ===", flush=True)

    # 6. Full 9-Muse Choir baseline
    c_base = Choir800M(cfg)
    c_base.load_choir520m_trunk(str(Path(ckpt_dir) / "model.safetensors"))
    c_base.load_native_overlay(str(Path(ckpt_dir) / "overlay.safetensors"))
    c_base = c_base.to(device=device, dtype=torch.bfloat16).eval()
    record("choir9_baseline", c_base, mode="choir", bs=4)
    del c_base; gc.collect(); torch.cuda.empty_cache()

    # 7. Full 9-Muse Choir + Best Xeno-Transplant
    c_xeno = load_saved_lora(ckpt_dir, best_path, best_range, device, load_muses=True)
    record(f"choir9_{best_name}", c_xeno, mode="choir", bs=4)
    del c_xeno; gc.collect(); torch.cuda.empty_cache()

    # Exact paired McNemar stats (overall + per-task!)
    print("\n=== EXACT PAIRED MCNEMAR ACROSS ALL 9,165 ZERO-SHOT ITEMS ===", flush=True)
    bf = flags_map["baseline"]
    nf = flags_map["pure_random_geom_2ep"]
    for cand in ["pure_random_geom_2ep", "xeno_pure_geom_2ep", "xeno_pure_geom_5ep", "xeno_pure_coda_5ep"]:
        mc_b = mcnemar_exact(bf, flags_map[cand])
        report["mcnemar"][f"{cand}_vs_base"] = mc_b
        print(f"  {cand:24s} vs baseline : net={mc_b['net']:+4d} (+{mc_b['gained']}/-{mc_b['lost']}) p={mc_b['p_two_sided']:.6f}", flush=True)
        if cand != "pure_random_geom_2ep":
            mc_n = mcnemar_exact(nf, flags_map[cand])
            report["mcnemar"][f"{cand}_vs_randnull"] = mc_n
            print(f"  {cand:24s} vs randnull : net={mc_n['net']:+4d} (+{mc_n['gained']}/-{mc_n['lost']}) p={mc_n['p_two_sided']:.6f}", flush=True)
            # Per-task breakdown for SciQ & MMLU
            for tk in ["sciq", "openbookqa", "arc_easy", "arc_challenge", "mmlu", "winogrande"]:
                mc_tk = mcnemar_exact(task_flags["baseline"][tk], task_flags[cand][tk])
                report["mcnemar"][f"{cand}_{tk}_vs_base"] = mc_tk

    mc_c9 = mcnemar_exact(flags_map["choir9_baseline"], flags_map[f"choir9_{best_name}"])
    report["mcnemar"]["choir9_xeno_vs_choir9_base"] = mc_c9
    print(f"  choir9_{best_name:17s} vs choir9   : net={mc_c9['net']:+4d} (+{mc_c9['gained']}/-{mc_c9['lost']}) p={mc_c9['p_two_sided']:.6f}", flush=True)

    out_p = out_dir / "pure_xeno_validation_9165.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved 9,165-item Pure Xeno-Transplant report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
