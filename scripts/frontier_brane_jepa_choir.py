#!/usr/bin/env python3
"""
Frontier Brane-JEPA: Transplanting Meta Muse Glimmer 1.5's Multi-Step Predictive
Conceptual Dynamics into Generative Choir-1.15B (Strict 4-Arm Controlled Experiment)
====================================================================================
Uses the pre-extracted Meta Muse Glimmer 1.5 (6,656D) 256D Xenobrane trajectories
across 3,000 unlabeled 8-sentence STEM/encyclopedia documents (800 FineMath +
1,000 SimpleWiki + 1,200 Cosmopedia — ZERO benchmark QA overlap!).

Strictly matched 4-arm comparison on Choir-1.15B Trunk (N=4, Core+Coda Rank-32 LoRA,
3 epochs over exact same 3,000 docs, identical batch order & LR schedule):
  - baseline                 : Unmodified Choir-1.15B Trunk (N=4)
  - arm1_ce_only             : Standard continual-pretraining CE + 0.05*KL
  - arm2_self_jepa           : CE + 0.05*KL + Multi-Step JEPA (h=1,2) predicting Choir's OWN base 256D latents
  - arm3_random_target_jepa  : CE + 0.05*KL + Multi-Step JEPA (h=1,2) predicting SHUFFLED Muse trajectories (null)
  - arm4_frontier_brane_jepa : CE + 0.05*KL + Multi-Step JEPA (h=1,2) predicting META MUSE GLIMMER 1.5's
                               future 256D Xenobrane states (Cross-Doc + Within-Doc InfoNCE + MSE) +
                               current-step Relational Gram + persistent 5-Frontier FHK Compass!

At inference time, all JEPA predictor heads are discarded -> 0% latency overhead!

Evaluated 100% ZERO-SHOT on:
  1. All 9,165 full public science & knowledge MC items (SciQ 1000, OBQA 500, ARC-E 2376,
     ARC-C 1172, MMLU-57 2850, WinoGrande 1267) + exact paired McNemar tests!
  2. Held-out 320x8 STEM/wiki generative BPB + LM Sentence-Order Coherence (true vs reversed / adj-swap)
  3. WikiText-103 Test BPB (general fluency check)
  4. Held-out 1,500 unseen FHK concepts (cos, MNN@25, CKA to 5-Frontier Xenobrane)
"""
from __future__ import annotations

import gc
import io
import json
import math
import sys
import tarfile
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
sys.path.insert(0, "/home/m/.gemini/antigravity/scratch/braid-jepa")
from braid_jepa.losses import SADLRegularizer, multistep_jepa_loss, relational_platonic_loss
from control_brane_lab import load_xbrn_v1
from model import Choir800M, Choir800MConfig
from validate_pure_xeno_transplant import attach_lora, build_or_load_full_suite, eval_suite_full
from xeno_graft_choir import eval_heldout_geometry, extract_choir_concept_vecs, mcnemar_exact


KIT_TAR = Path("/home/m/.gemini/antigravity/scratch/braid-jepa/dist/braid_jepa_v2_colab_kit.tar.gz")
OUT_DIR = Path("/home/m/.local/share/autobrane/control_branes/frontier_brane_jepa")
GRAFT_DIR = Path("/home/m/.local/share/autobrane/control_branes/xeno_graft_choir")
CKPT_DIR = "/home/m/Code/Choir/checkpoints/choir-1.15b-final"


def load_kit_data() -> Tuple[List[List[str]], np.ndarray, List[List[str]]]:
    with tarfile.open(KIT_TAR, "r:gz") as tf:
        corp_tr = json.load(tf.extractfile("data/corpus_3000x8_train.json"))
        docs_tr = [d["sentences"] for d in corp_tr["docs"]]
        mz = np.load(io.BytesIO(tf.extractfile("data/muse_3000x8_latents.npz").read()))
        z_muse = mz["z256"].astype(np.float32)  # [3000, 8, 256]
        z_muse /= np.maximum(np.linalg.norm(z_muse, axis=-1, keepdims=True), 1e-8)

        corp_te = json.load(tf.extractfile("data/corpus_320x8.json"))
        docs_te = [d["sentences"] for d in (corp_te["docs"] if isinstance(corp_te, dict) else corp_te)]
    return docs_tr, z_muse, docs_te


def tokenize_8sent_doc(tok, sents: List[str], max_len: int = 320) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tokenize 8 consecutive sentences into one sequence and return exact [start, end) token span per sentence."""
    ids: List[int] = []
    spans: List[Tuple[int, int]] = []
    for i, s in enumerate(sents):
        piece = s.strip() if i == 0 else (" " + s.strip())
        t_ids = tok.encode(piece, add_special_tokens=False)
        if not t_ids:
            t_ids = [tok.eos_token_id or 0]
        start = len(ids)
        if start >= max_len - 2:
            spans.append((max(0, len(ids) - 1), len(ids)))
            continue
        room = max_len - start
        t_ids = t_ids[:room]
        ids.extend(t_ids)
        spans.append((start, len(ids)))
    return ids, spans


@torch.no_grad()
def extract_choir_base_doc_latents(
    model: Choir800M,
    enc_docs: List[Tuple[List[int], List[Tuple[int, int]]]],
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract frozen base Choir's own 256D projections [N, 8, 256] for the Self-JEPA control arm."""
    mu_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)
    out = np.zeros((len(enc_docs), 8, 256), dtype=np.float32)
    for a in range(0, len(enc_docs), batch_size):
        chunk = enc_docs[a : a + batch_size]
        smax = max(len(ids) for ids, _ in chunk)
        x = torch.zeros((len(chunk), smax), dtype=torch.long, device=device)
        for bi, (ids, _) in enumerate(chunk):
            x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_core = model(x, n_passes=4, muse_mode="trunk", use_ckpt=False, return_logits=False, return_hidden=True)["hidden_core"].float()
        for bi, (_, spans) in enumerate(chunk):
            for k, (s0, s1) in enumerate(spans):
                vec = h_core[bi, s0:max(s0 + 1, s1)].mean(dim=0)
                vu = vec / vec.norm().clamp_min(1e-6)
                vc = vu - mu_dev
                vc = vc / vc.norm().clamp_min(1e-6)
                z = vc @ W_dev
                z = z / z.norm().clamp_min(1e-6)
                out[a + bi, k] = z.cpu().numpy()
    return out


@torch.no_grad()
def eval_heldout_docs_bpb_and_coherence(
    model: Choir800M,
    tok,
    docs_te: List[List[str]],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate held-out 320x8 docs on BOTH pure next-token BPB and LM generative sentence-order coherence!"""
    # 1. Pure generative BPB on first 160 held-out 8-sentence docs
    total_nll = 0.0
    total_bytes = 0
    for sents in docs_te[:160]:
        txt = " ".join(s.strip() for s in sents)
        ids = tok.encode(txt, add_special_tokens=False)[:384]
        if len(ids) < 16:
            continue
        x = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(ids[1:], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"][0].float()
        total_nll += float(F.cross_entropy(logits, y, reduction="sum").item())
        total_bytes += len(tok.decode(ids[1:]).encode("utf-8"))
    doc_bpb = round((total_nll / math.log(2.0)) / max(1, total_bytes), 4)

    # 2. Pure LM sentence-order coherence on 120 held-out docs: does LM assign higher log-prob to true order vs reversed & adj-swapped?
    def doc_nll(sents: List[str]) -> float:
        txt = " ".join(s.strip() for s in sents)
        ids = tok.encode(txt, add_special_tokens=False)[:384]
        x = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(ids[1:], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"][0].float()
        return float(F.cross_entropy(logits, y, reduction="mean").item())

    rev_ok = 0
    swap_ok = 0
    n_coh = 120
    for sents in docs_te[:n_coh]:
        n_true = doc_nll(sents)
        n_rev = doc_nll(list(reversed(sents)))
        sw = list(sents)
        sw[3], sw[4] = sw[4], sw[3]
        n_swap = doc_nll(sw)
        if n_true < n_rev:
            rev_ok += 1
        if n_true < n_swap:
            swap_ok += 1

    return {
        "heldout_doc_bpb": doc_bpb,
        "lm_true_vs_rev_acc": round(100.0 * rev_ok / n_coh, 2),
        "lm_true_vs_adjswap_acc": round(100.0 * swap_ok / n_coh, 2),
    }


class MultiStepBraneHead(nn.Module):
    """Auxiliary training-only head predicting current (h=0) and future (h=1,2) 256D Frontier Brane states."""

    def __init__(self, d_in: int = 2048, d_brane: int = 256, d_mid: int = 512, W_init: Optional[np.ndarray] = None):
        super().__init__()
        self.proj_cur = nn.Linear(d_in, d_brane, bias=True)
        if W_init is not None:
            with torch.no_grad():
                self.proj_cur.weight.copy_(torch.tensor(W_init.T, dtype=torch.float32))
                self.proj_cur.bias.zero_()
        self.pred_h1 = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_mid),
            nn.GELU(),
            nn.Linear(d_mid, d_brane),
        )
        self.pred_h2 = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_mid),
            nn.GELU(),
            nn.Linear(d_mid, d_brane),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))


def train_arm(
    arm_name: str,
    enc_docs: List[Tuple[List[int], List[Tuple[int, int]]]],
    Z_target_docs: Optional[np.ndarray],  # [3000, 8, 256] or None for ce_only
    fhk_prompts: List[str],
    U_fhk_tr: np.ndarray,
    mu_tr: np.ndarray,
    W_pk: np.ndarray,
    tok,
    device: torch.device,
    use_fhk_compass: bool = False,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 1.5e-4,
    rank: int = 32,
    save_path: Optional[Path] = None,
) -> Choir800M:
    cfg = Choir800MConfig.from_native_json(str(Path(CKPT_DIR) / "config.json"))
    amp_dtype = torch.bfloat16

    ref_model = Choir800M(cfg)
    ref_model.load_choir520m_trunk(str(Path(CKPT_DIR) / "model.safetensors"))
    ref_model = ref_model.to(device=device, dtype=amp_dtype).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model = Choir800M(cfg)
    model.load_choir520m_trunk(str(Path(CKPT_DIR) / "model.safetensors"))
    model = model.to(device=device, dtype=amp_dtype)
    lora_params = attach_lora(model, layer_range=(2, 10), rank=rank)

    head = MultiStepBraneHead(d_in=cfg.hidden_size, d_brane=256, d_mid=512, W_init=W_pk).to(device)
    sadl = SADLRegularizer(ridge=2.5e-2).to(device)

    all_params = list(lora_params)
    if Z_target_docs is not None:
        all_params += list(head.parameters())

    print(
        f"\n[TRAIN] {arm_name:26s} | LoRA={sum(p.numel() for p in lora_params):,} "
        f"| JEPA={Z_target_docs is not None} | FHK_compass={use_fhk_compass} | {epochs}ep",
        flush=True,
    )

    enc_fhk = [tok.encode(p, add_special_tokens=False)[:96] for p in fhk_prompts]
    U_dev = torch.tensor(U_fhk_tr.astype(np.float32), dtype=torch.float32, device=device)
    mu_dev = torch.tensor(mu_tr, dtype=torch.float32, device=device)
    W_dev = torch.tensor(W_pk, dtype=torch.float32, device=device)
    Z_dev = torch.tensor(Z_target_docs, dtype=torch.float32, device=device) if Z_target_docs is not None else None

    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.01)
    n_docs = len(enc_docs)
    micro_per_ep = n_docs // batch_size
    total_opt_steps = (epochs * micro_per_ep) // grad_accum
    opt_step = 0
    t0 = time.time()

    for ep in range(epochs):
        rng_ep = np.random.default_rng(20261225 + ep)
        order = rng_ep.permutation(n_docs)
        fhk_order = rng_ep.permutation(len(fhk_prompts))
        fhk_ptr = 0
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)

        for mi, a in enumerate(range(0, len(order) - batch_size + 1, batch_size)):
            b_idx = order[a : a + batch_size]
            chunk = [enc_docs[int(i)] for i in b_idx]
            smax = max(len(ids) for ids, _ in chunk)
            x = torch.zeros((batch_size, smax), dtype=torch.long, device=device)
            mask = torch.zeros((batch_size, smax), dtype=torch.float32, device=device)
            for bi, (ids, _) in enumerate(chunk):
                x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                mask[bi, : len(ids)] = 1.0

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                ref_logits = ref_model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"]

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(x, n_passes=4, muse_mode="trunk", use_ckpt=True, return_hidden=True, bptt_steps=4)
                logits = out["logits"]
                h_core = out["hidden_core"]

            # 1. Next-token CE loss (NO KL handcuffs: gentle 0.05 KL floor only!)
            shift_l = logits[:, :-1, :].float()
            shift_y = x[:, 1:]
            shift_m = mask[:, 1:]
            ce_tok = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1), reduction="none").reshape_as(shift_m)
            loss_ce = (ce_tok * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            ref_lp = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
            stu_lp = F.log_softmax(shift_l, dim=-1)
            loss_kl = ((ref_lp.exp() * (ref_lp - stu_lp)).sum(dim=-1) * shift_m).sum() / shift_m.sum().clamp_min(1.0)

            loss = loss_ce + 0.05 * loss_kl
            jepa_val = 0.0
            cur_val = 0.0

            # 2. Multi-Step Predictive Frontier Brane-JEPA Loss (h=1, 2) + Current Relational Gram + SADL!
            if Z_dev is not None:
                hf = h_core.float()
                h_sent = torch.zeros((batch_size, 8, cfg.hidden_size), dtype=torch.float32, device=device)
                h_ctx = torch.zeros((batch_size, 8, cfg.hidden_size), dtype=torch.float32, device=device)
                for bi, (_, spans) in enumerate(chunk):
                    for k, (s0, s1) in enumerate(spans):
                        s1_safe = max(s0 + 1, s1)
                        m_vec = hf[bi, s0:s1_safe].mean(dim=0)
                        e_vec = hf[bi, s1_safe - 1]
                        h_sent[bi, k] = m_vec
                        h_ctx[bi, k] = 0.5 * (m_vec + e_vec)

                z_tgt = Z_dev[torch.tensor(b_idx, dtype=torch.long, device=device)]  # [B, 8, 256]
                # Horizon h=1 (predict k+1 from <=k) and h=2 (predict k+2 from <=k)
                p_h1 = head.pred_h1(h_ctx[:, :-1, :])   # [B, 7, 256]
                p_h2 = head.pred_h2(h_ctx[:, :-2, :])   # [B, 6, 256]
                l_jepa, _ = multistep_jepa_loss(
                    [p_h1, p_h2],
                    z_tgt,
                    head.logit_scale,
                    horizon_weights=(1.0, 0.70),
                    w_mse=0.50,
                    w_cross_nce=0.65,
                    w_within_nce=0.55,
                )
                # Current-step relational Platonic alignment through trainable bridge + SADL capacity regularizer
                z_cur = head.proj_cur(h_sent).reshape(batch_size * 8, 256)
                l_cur = relational_platonic_loss(z_cur, z_tgt.reshape(batch_size * 8, 256), w_gram=0.65, w_cos=0.35)
                l_sadl = sadl(z_cur)

                jepa_val = float(l_jepa.item())
                cur_val = float(l_cur.item())
                loss = loss + 0.35 * l_jepa + 0.50 * l_cur + 0.05 * l_sadl

            # 3. Persistent 5-Frontier FHK Platonic Compass (every 4th micro-step, ZERO CE on FHK!)
            if use_fhk_compass and ((mi + 1) % 4 == 0):
                fb = 32
                if fhk_ptr + fb > len(fhk_order):
                    fhk_ptr = 0
                f_idx = fhk_order[fhk_ptr : fhk_ptr + fb]
                fhk_ptr += fb
                f_chunk = [enc_fhk[int(i)] for i in f_idx]
                fmax = max(len(ids) for ids in f_chunk)
                xf = torch.zeros((fb, fmax), dtype=torch.long, device=device)
                mf = torch.zeros((fb, fmax), dtype=torch.float32, device=device)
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
                l_fhk = 0.75 * (1.0 - (zf * uf).sum(dim=-1)).mean() + 2.0 * F.mse_loss(zf @ zf.T, uf @ uf.T)
                loss = loss + l_fhk

            (loss / float(grad_accum)).backward()

            if (mi + 1) % grad_accum == 0:
                opt_step += 1
                cur_lr = lr * (opt_step / 20.0) if opt_step <= 20 else lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (opt_step - 20) / max(1, total_opt_steps - 20))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

                if opt_step % 70 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  step {opt_step:3d}/{total_opt_steps} | ce={loss_ce.item():.3f} kl={loss_kl.item():.4f} "
                        f"jepa={jepa_val:.3f} cur={cur_val:.4f} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

    del ref_model, opt, head, sadl
    gc.collect()
    torch.cuda.empty_cache()

    if save_path is not None:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        torch.save(sd, save_path)
    return model.eval()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

    print("[1/5] Loading Meta Muse Glimmer 1.5 (3000x8x256) trajectories + 9,165-item zero-shot benchmark suite...", flush=True)
    docs_tr, z_muse_tr, docs_te = load_kit_data()
    enc_docs = [tokenize_8sent_doc(tok, sents, max_len=320) for sents in docs_tr]
    suite, wt_text = build_or_load_full_suite(GRAFT_DIR / "benchmarks_full_9165.json")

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

    H_all = np.load(GRAFT_DIR / "choir_trunk_10k_hcore.npy")
    X = H_all[tr_idx].astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mu_tr = X.mean(axis=0).astype(np.float32)
    Xc = X - mu_tr[None, :]
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    W_pk = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(Xc.shape[1]), Xc.T @ U_tr.astype(np.float64)).astype(np.float32)

    report: Dict[str, Any] = {
        "teacher_trajectories": "Meta Muse Glimmer 1.5 (6656D) -> 256D Xenobrane (3000x8 STEM/wiki docs)",
        "student": "Choir-1.15B Trunk (N=4, Core+Coda Rank-32 LoRA)",
        "results": {},
        "mcnemar": {},
    }
    flags_map: Dict[str, List[bool]] = {}
    task_flags: Dict[str, Dict[str, List[bool]]] = {}

    def record(name: str, model: Choir800M):
        H_te = extract_choir_concept_vecs(model, tok, fhk_te, device, n_passes=4, batch_size=64)
        geom = eval_heldout_geometry(H_te, U_te, mu_tr, W_pk)
        doc_ev = eval_heldout_docs_bpb_and_coherence(model, tok, docs_te, device)
        ev = eval_suite_full(
            name,
            lambda x: model(x, n_passes=4, muse_mode="trunk", use_ckpt=False)["logits"],
            tok, suite, wt_text, device, bs=24,
        )
        print(
            f"         unseen 1500 -> cos={geom['heldout_cos']:.4f} MNN={geom['heldout_mnn25']:.4f} CKA={geom['heldout_cka']:.4f} "
            f"| docBPB={doc_ev['heldout_doc_bpb']:.4f} rev={doc_ev['lm_true_vs_rev_acc']:.1f}% swap={doc_ev['lm_true_vs_adjswap_acc']:.1f}%",
            flush=True,
        )
        flags_map[name] = ev.pop("all_flags")
        task_flags[name] = ev.pop("flags_by_task")
        report["results"][name] = {"geometry_unseen_1500": geom, "heldout_docs": doc_ev, "benchmarks": ev}

    # 0. Baseline + extract Choir's own frozen 3000x8 latents for Self-JEPA control
    cfg = Choir800MConfig.from_native_json(str(Path(CKPT_DIR) / "config.json"))
    base = Choir800M(cfg)
    base.load_choir520m_trunk(str(Path(CKPT_DIR) / "model.safetensors"))
    base = base.to(device=device, dtype=torch.bfloat16).eval()

    self_cache = OUT_DIR / "choir_base_3000x8_z256.npy"
    if self_cache.exists():
        z_self_tr = np.load(self_cache)
    else:
        print("[2/5] Extracting frozen base Choir 3000x8 latents for Self-JEPA control...", flush=True)
        z_self_tr = extract_choir_base_doc_latents(base, enc_docs, mu_tr, W_pk, device, batch_size=32)
        np.save(self_cache, z_self_tr)

    record("baseline", base)
    del base; gc.collect(); torch.cuda.empty_cache()

    # Shuffled trajectories across docs & steps for Random-Target null
    rng_sh = np.random.default_rng(99999)
    z_rand_tr = z_muse_tr[rng_sh.permutation(len(z_muse_tr))].copy()
    for i in range(len(z_rand_tr)):
        z_rand_tr[i] = z_rand_tr[i, rng_sh.permutation(8)]

    arms = [
        ("arm1_ce_only", None, False),
        ("arm2_self_jepa", z_self_tr, False),
        ("arm3_random_target_jepa", z_rand_tr, False),
        ("arm4_frontier_brane_jepa", z_muse_tr, True),
    ]
    for arm_name, z_tgt, use_fhk in arms:
        m = train_arm(
            arm_name, enc_docs, z_tgt, fhk_tr, U_tr, mu_tr, W_pk, tok, device,
            use_fhk_compass=use_fhk, epochs=3, batch_size=16, grad_accum=2, lr=1.5e-4, rank=32,
            save_path=(OUT_DIR / f"{arm_name}.pt"),
        )
        record(arm_name, m)
        del m; gc.collect(); torch.cuda.empty_cache()

    print("\n=== EXACT PAIRED MCNEMAR ACROSS ALL 9,165 STRICTLY ZERO-SHOT ITEMS ===", flush=True)
    for cand in ["arm1_ce_only", "arm2_self_jepa", "arm3_random_target_jepa", "arm4_frontier_brane_jepa"]:
        mc_b = mcnemar_exact(flags_map["baseline"], flags_map[cand])
        report["mcnemar"][f"{cand}_vs_baseline"] = mc_b
        print(f"  {cand:26s} vs baseline : net={mc_b['net']:+4d} (+{mc_b['gained']}/-{mc_b['lost']}) p={mc_b['p_two_sided']:.6f}", flush=True)
    for ref in ["arm1_ce_only", "arm2_self_jepa", "arm3_random_target_jepa"]:
        mc = mcnemar_exact(flags_map[ref], flags_map["arm4_frontier_brane_jepa"])
        report["mcnemar"][f"arm4_vs_{ref}"] = mc
        print(f"  arm4_frontier_brane_jepa   vs {ref:22s}: net={mc['net']:+4d} (+{mc['gained']}/-{mc['lost']}) p={mc['p_two_sided']:.6f}", flush=True)

    rep_p = OUT_DIR / "frontier_brane_jepa_report.json"
    rep_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete 4-arm Frontier Brane-JEPA report -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
