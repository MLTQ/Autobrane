#!/usr/bin/env python3
"""
Test 5-Frontier Xenobrane Geometric Anti-Forgetting During Fine-Tuning (Choir-1.15B)
====================================================================================
Removes the misaligned QA-prompt `W_PK` cosine conflict (which hurt sft_plus_xeno_kd)
and tests whether interleaving the 5-Frontier FHK Xenobrane geometry anchor (ZERO CE on
FHK!) during science SFT preserves ALL +547 in-domain gains WHILE rescuing MMLU-57
(-1.96pp forgetting under sft_ce_only) and unseen 1,500-concept MNN@25 (-2.04pp forgetting)!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/home/m/Code/Choir/choir800m")
sys.path.insert(0, "/home/m/Code/Autobrane/scripts")
from control_brane_lab import load_xbrn_v1
from model import Choir800M, Choir800MConfig
from validate_pure_xeno_transplant import attach_lora, build_or_load_full_suite, eval_suite_full, load_saved_lora
from xeno_graft_choir import eval_heldout_geometry, extract_choir_concept_vecs, mcnemar_exact


def train_sft_fhk_anchor(
    ckpt_dir: str,
    name: str,
    rows: List[Dict[str, str]],
    fhk_prompts: List[str],
    U_fhk_tr: np.ndarray,
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
    tok,
    device: torch.device,
    w_cos: float = 0.75,
    w_gram: float = 2.0,
    randomize_fhk: bool = False,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1.5e-4,
    rank: int = 32,
    save_path: Path | None = None,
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
    lora_params = attach_lora(model, layer_range=(2, 10), rank=rank)
    print(f"\n[TRAIN] {name:26s} | w_cos={w_cos} w_gram={w_gram} rand={randomize_fhk}", flush=True)

    enc_qa = [tok.encode(r["text"], add_special_tokens=False)[:160] for r in rows]
    enc_fhk = [tok.encode(p, add_special_tokens=False)[:96] for p in fhk_prompts]

    U_f = U_fhk_tr.copy().astype(np.float32)
    if randomize_fhk:
        U_f = U_f[np.random.default_rng(77777).permutation(len(U_f))]

    U_dev = torch.tensor(U_f, dtype=torch.float32, device=device)
    mu_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    total_steps = epochs * (len(rows) // batch_size)
    t0 = time.time()
    step = 0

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
                logits = model(x, n_passes=4, muse_mode="trunk", use_ckpt=True, bptt_steps=4)["logits"]

            shift_l = logits[:, :-1, :].float()
            shift_y = x[:, 1:]
            shift_m = mask[:, 1:]
            ce_tok = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1), reduction="none").reshape_as(shift_m)
            loss_ce = (ce_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            ref_lp = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
            stu_lp = F.log_softmax(shift_l, dim=-1)
            loss_kl = ((ref_lp.exp() * (ref_lp - stu_lp)).sum(dim=-1) * shift_m).sum() / shift_m.sum().clamp_min(1.0)
            loss = loss_ce + 0.15 * loss_kl

            # Interleaved 5-Frontier FHK Xenobrane Anchor (every 2nd step, ZERO CE on FHK, ZERO QA conflict!)
            fhk_cos_val = 0.0
            if (w_cos > 0 or w_gram > 0) and (step % 2 == 0):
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
                pooled = (h_f.float() * mf[:, :, None]).sum(dim=1) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
                hu = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                hc = hu - mu_dev[None, :]
                hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                zf = hc @ W_dev
                zf = zf / zf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                uf = U_dev[torch.tensor(f_idx, dtype=torch.long, device=device)]
                l_cos = (1.0 - (zf * uf).sum(dim=-1)).mean()
                l_gram = F.mse_loss(zf @ zf.T, uf @ uf.T)
                fhk_cos_val = float(l_cos.item())
                loss = loss + w_cos * l_cos + w_gram * l_gram

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

            if step % 90 == 0 or step == total_steps:
                print(f"  step {step:3d}/{total_steps} | ce={loss_ce.item():.3f} kl={loss_kl.item():.4f} fhk_cos={fhk_cos_val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    del ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if save_path is not None:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        torch.save(sd, save_path)
    return model.eval()


def main() -> None:
    ckpt_dir = "/home/m/Code/Choir/checkpoints/choir-1.15b-final"
    kd_dir = Path("/home/m/.local/share/autobrane/control_branes/xeno_kd_choir")
    graft_dir = Path("/home/m/.local/share/autobrane/control_branes/xeno_graft_choir")
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

    rows = json.loads((kd_dir / "science_train_3000.json").read_text())
    suite, wt_text = build_or_load_full_suite(graft_dir / "benchmarks_full_9165.json")

    qpack = load_xbrn_v1("/home/m/.local/share/autobrane/xenobrane/autobrane_packs/qwen4-frontier_xenobrane_10k_256d-autobrane.bin")
    U_xeno = qpack.u_xeno.astype(np.float32)
    probes = json.loads(Path("/home/m/Code/Xenobrane/data/probes/full_human_knowledge_10000.json").read_text())["concepts"]
    prompts_all = [c["prompt"] for c in probes]

    rng = np.random.default_rng(2026)
    perm = rng.permutation(10000)
    tr_idx, te_idx = perm[:8500], perm[8500:]
    fhk_tr = [prompts_all[int(i)] for i in tr_idx]
    fhk_te = [prompts_all[int(i)] for i in te_idx]
    U_tr, U_te = U_xeno[tr_idx], U_xeno[te_idx]

    H_all = np.load(graft_dir / "choir_trunk_10k_hcore.npy")
    X = H_all[tr_idx].astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mu_tr = X.mean(axis=0).astype(np.float32)
    Xc = X - mu_tr[None, :]
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    W_pk = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(Xc.shape[1]), Xc.T @ U_tr.astype(np.float64)).astype(np.float32)

    flags_map: Dict[str, List[bool]] = {}
    task_flags: Dict[str, Dict[str, List[bool]]] = {}
    report: Dict[str, Any] = {"results": {}, "mcnemar": {}}

    def record(name: str, model: Choir800M):
        H_te = extract_choir_concept_vecs(model, tok, fhk_te, device, n_passes=4, batch_size=64)
        geom = eval_heldout_geometry(H_te, U_te, mu_tr, W_pk)
        ev = eval_suite_full(
            name,
            lambda x: model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"],
            tok, suite, wt_text, device, bs=24,
        )
        print(f"         unseen 1,500 concepts -> cos={geom['heldout_cos']:.4f} | MNN@25={geom['heldout_mnn25']:.4f} | CKA={geom['heldout_cka']:.4f}", flush=True)
        flags_map[name] = ev.pop("all_flags")
        task_flags[name] = ev.pop("flags_by_task")
        report["results"][name] = {"geometry_unseen_1500": geom, "benchmarks": ev}

    # Load saved sft_ce_only from prior run
    m_ce = load_saved_lora(ckpt_dir, kd_dir / "sft_ce_only.pt", (2, 10), device)
    record("sft_ce_only", m_ce)
    del m_ce; gc.collect(); torch.cuda.empty_cache()

    # 1. Random-target FHK anchor null (matched weights w_cos=1.5, w_gram=4.0)
    m_rand = train_sft_fhk_anchor(
        ckpt_dir, "sft_fhk_random_anchor", rows, fhk_tr, U_tr, mu_tr, W_pk, tok, device,
        w_cos=1.5, w_gram=4.0, randomize_fhk=True, save_path=(kd_dir / "sft_fhk_random_anchor.pt"),
    )
    record("sft_fhk_random_anchor", m_rand)
    del m_rand; gc.collect(); torch.cuda.empty_cache()

    # 2. 5-Frontier Xenobrane Anti-Forgetting Anchor (moderate: w_cos=0.75, w_gram=2.0)
    m_x1 = train_sft_fhk_anchor(
        ckpt_dir, "sft_fhk_xeno_light", rows, fhk_tr, U_tr, mu_tr, W_pk, tok, device,
        w_cos=0.75, w_gram=2.0, randomize_fhk=False, save_path=(kd_dir / "sft_fhk_xeno_light.pt"),
    )
    record("sft_fhk_xeno_light", m_x1)
    del m_x1; gc.collect(); torch.cuda.empty_cache()

    # 3. 5-Frontier Xenobrane Anti-Forgetting Anchor (strong: w_cos=1.5, w_gram=4.0)
    m_x2 = train_sft_fhk_anchor(
        ckpt_dir, "sft_fhk_xeno_strong", rows, fhk_tr, U_tr, mu_tr, W_pk, tok, device,
        w_cos=1.5, w_gram=4.0, randomize_fhk=False, save_path=(kd_dir / "sft_fhk_xeno_strong.pt"),
    )
    record("sft_fhk_xeno_strong", m_x2)
    del m_x2; gc.collect(); torch.cuda.empty_cache()

    ood_tasks = ["openbookqa", "mmlu", "winogrande"]
    ind_tasks = ["sciq", "arc_easy", "arc_challenge"]

    def sub(name, tlist):
        out = []
        for tk in tlist:
            out.extend(task_flags[name][tk])
        return out

    print("\n=== EXACT PAIRED MCNEMAR vs sft_ce_only & vs sft_fhk_random_anchor ===", flush=True)
    for cand in ["sft_fhk_random_anchor", "sft_fhk_xeno_light", "sft_fhk_xeno_strong"]:
        mc_all = mcnemar_exact(flags_map["sft_ce_only"], flags_map[cand])
        mc_ind = mcnemar_exact(sub("sft_ce_only", ind_tasks), sub(cand, ind_tasks))
        mc_ood = mcnemar_exact(sub("sft_ce_only", ood_tasks), sub(cand, ood_tasks))
        mc_mmlu = mcnemar_exact(task_flags["sft_ce_only"]["mmlu"], task_flags[cand]["mmlu"])
        report["mcnemar"][f"{cand}_vs_ce"] = {"all": mc_all, "ind": mc_ind, "ood": mc_ood, "mmlu": mc_mmlu}
        print(
            f"  {cand:22s} vs ce   | ALL={mc_all['net']:+4d} (p={mc_all['p_two_sided']:.5f}) "
            f"| IND={mc_ind['net']:+4d} | OOD={mc_ood['net']:+4d} (p={mc_ood['p_two_sided']:.5f}) "
            f"| MMLU={mc_mmlu['net']:+4d} (p={mc_mmlu['p_two_sided']:.5f})",
            flush=True,
        )
        if cand != "sft_fhk_random_anchor":
            mr_all = mcnemar_exact(flags_map["sft_fhk_random_anchor"], flags_map[cand])
            mr_ood = mcnemar_exact(sub("sft_fhk_random_anchor", ood_tasks), sub(cand, ood_tasks))
            report["mcnemar"][f"{cand}_vs_rand"] = {"all": mr_all, "ood": mr_ood}
            print(
                f"  {cand:22s} vs rand | ALL={mr_all['net']:+4d} (p={mr_all['p_two_sided']:.5f}) "
                f"| OOD={mr_ood['net']:+4d} (p={mr_ood['p_two_sided']:.5f})",
                flush=True,
            )

    out_p = kd_dir / "xeno_antiforgetting_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
