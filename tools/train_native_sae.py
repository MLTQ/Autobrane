#!/usr/bin/env python3
"""
Autobrane Stage 2: Native Top-K + AuxK Sparse Autoencoder (SAE) Dictionary Trainer.

End-to-end pipeline for one or multiple models served by `autobrane-serve`:
  1. Streams balanced multi-domain natural text (FineWeb, Cosmopedia, Wikipedia,
     FineMath, Stack Python/C++/Rust, Project Gutenberg) through
     POST /v1/autobrane/extract_bf16 to harvest real residual-stream activations
     into memory-mapped BF16 shards (plus multi-layer paired calibration tokens).
  2. Unloads the LLM from VRAM and trains a Gao et al. (2024) Top-K SAE with
     AuxK dead-feature revival and exact unit-norm decoder projection on RTX 4090.
  3. Runs a fast GPU empirical grounding pass over 256K real tokens to record
     firing frequency, peak activation, top activating tokens, and context snippets
     for every alive SAE feature.
  4. Calls POST /v1/autobrane/build_sae_pack to auto-label all SAE features via
     GPU SuperSelfIE (flagging active low-vocab features as Native Non-Verbal ξ),
     fit per-layer Plato's Keys across all cortical taps, and emit a drop-in
     XBRN v1 Autobrane pack activated in Studio.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

API_BASE = "http://127.0.0.1:8010"
CORPUS_DIR = Path("/home/m/Code/Xenobrane/cache_corpora/raw")
WORK_ROOT = Path("/run/media/m/Minkowski/autobrane_sae")
PACK_DIR = Path("/home/m/.local/share/autobrane/autobrane")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def pick_best_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Native SAE training")
    best_idx = 0
    best_mem = -1
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        if "4090" in props.name:
            return torch.device(f"cuda:{i}")
        if props.total_memory > best_mem:
            best_mem = props.total_memory
            best_idx = i
    return torch.device(f"cuda:{best_idx}")


def http_json(method: str, path: str, payload: Optional[dict] = None, timeout: int = 3600) -> dict:
    url = API_BASE + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} on {path}: {err_body[:400]}") from e


def extract_bf16_batch(
    model: str,
    prompts: List[str],
    layers: Optional[List[int]] = None,
    include_tokens: bool = False,
    timeout: int = 600,
) -> Tuple[dict, np.ndarray]:
    """Calls POST /v1/autobrane/extract_bf16 and returns (header_dict, uint16 ndarray [T, L, H])."""
    payload: dict = {
        "model": model,
        "prompts": prompts,
        "pool": "all_tokens",
        "readout": "final",
        "include_tokens": include_tokens,
    }
    if layers is not None:
        payload["layers"] = layers
    req = urllib.request.Request(
        API_BASE + "/v1/autobrane/extract_bf16",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} on extract_bf16: {err_body[:400]}") from e
    if len(raw) < 4:
        raise RuntimeError("Empty binary response from extract_bf16")
    hdr_len = struct.unpack_from("<I", raw, 0)[0]
    hdr = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
    if not hdr.get("ok", False):
        raise RuntimeError(f"extract_bf16 failed: {hdr.get('error', 'unknown')}")
    n_items = int(hdr["num_items"])
    n_layers = int(hdr["num_layers"])
    h_dim = int(hdr["hidden_dim"])
    arr = np.frombuffer(raw, dtype=np.uint16, offset=4 + hdr_len)
    arr = arr.reshape(n_items, n_layers, h_dim)
    return hdr, arr


def unload_server_models() -> None:
    try:
        http_json("POST", "/unload-all", {}, timeout=120)
        time.sleep(1.5)
    except Exception as e:
        log(f"Warning during /unload-all: {e}")


# ── Multi-Domain Natural Text Corpus Streamer ──────────────────────────────────────────────────────

def _iter_parquet_texts(paths: List[Path], col: str, seed: int) -> Iterator[str]:
    rng = random.Random(seed)
    files = [p for p in paths if p.exists()]
    if not files:
        return
    while True:
        rng.shuffle(files)
        for fp in files:
            pf = pq.ParquetFile(fp)
            rgs = list(range(pf.num_row_groups))
            rng.shuffle(rgs)
            for rg in rgs:
                tbl = pf.read_row_group(rg, columns=[col])
                vals = tbl.column(0).to_pylist()
                rng.shuffle(vals)
                for s in vals:
                    if isinstance(s, str) and len(s) >= 240:
                        yield s


def _iter_jsonl_code(paths: List[Path], col: str, seed: int) -> Iterator[str]:
    rng = random.Random(seed)
    files = [p for p in paths if p.exists()]
    if not files:
        return
    while True:
        rng.shuffle(files)
        for fp in files:
            buf: List[str] = []
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        s = obj.get(col, "")
                        if isinstance(s, str) and len(s) >= 240:
                            buf.append(s)
                    except Exception:
                        continue
                    if len(buf) >= 256:
                        rng.shuffle(buf)
                        for item in buf:
                            yield item
                        buf.clear()
            if buf:
                rng.shuffle(buf)
                for item in buf:
                    yield item


def make_chunk_generator(max_chars: int, seed: int = 42) -> Iterator[str]:
    """Yields balanced multi-domain text chunks (~350-500 tokens each) spanning 6 diverse domains."""
    rng = random.Random(seed)
    sources: List[Tuple[float, Iterator[str]]] = []

    fw = sorted(CORPUS_DIR.glob("fineweb_*.parquet"))
    cp = sorted(CORPUS_DIR.glob("cosmopedia_*.parquet"))
    wk = sorted(CORPUS_DIR.glob("wikipedia_*.parquet"))
    fm = sorted(CORPUS_DIR.glob("finemath_*.parquet"))
    gb = sorted(CORPUS_DIR.glob("gutenberg_*.parquet"))
    cd = sorted(CORPUS_DIR.glob("stack_smol_*.json"))

    if fw:
        sources.append((0.25, _iter_parquet_texts(fw, "text", seed + 1)))
    if cp:
        sources.append((0.20, _iter_parquet_texts(cp, "text", seed + 2)))
    if wk:
        sources.append((0.15, _iter_parquet_texts(wk, "text", seed + 3)))
    if fm:
        sources.append((0.15, _iter_parquet_texts(fm, "text", seed + 4)))
    if cd:
        sources.append((0.15, _iter_jsonl_code(cd, "content", seed + 5)))
    if gb:
        sources.append((0.10, _iter_parquet_texts(gb, "TEXT", seed + 6)))

    if not sources:
        raise RuntimeError(f"No corpus files found in {CORPUS_DIR}")

    weights = [w for w, _ in sources]
    iters = [it for _, it in sources]
    total_w = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    while True:
        u = rng.random()
        idx = 0
        for i, c in enumerate(cdf):
            if u <= c:
                idx = i
                break
        try:
            doc = next(iters[idx])
        except StopIteration:
            continue
        doc = doc.strip()
        if len(doc) <= max_chars:
            yield doc
        else:
            # Sample a clean random window (preferring paragraph/line boundary)
            max_start = len(doc) - max_chars
            start = rng.randint(0, max_start)
            if start > 0:
                nl = doc.find("\n", start, min(len(doc), start + 160))
                if nl != -1 and nl < max_start:
                    start = nl + 1
            chunk = doc[start : start + max_chars].strip()
            if len(chunk) >= min(120, max_chars // 2):
                yield chunk


# ── Phase 1: Activation Harvesting ─────────────────────────────────────────────────────────────────

def harvest_model_activations(
    model: str,
    work_dir: Path,
    target_tokens: int,
    calib_tokens: int,
    token_text_cap: int,
    max_chars: int,
    batch_prompts: int,
    max_harvest_minutes: float = 75.0,
    apex_layer_override: Optional[int] = None,
    seed: int = 42,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "harvest_meta.json"
    acts_path = work_dir / "acts_apex.bf16"
    calib_path = work_dir / "calib_layers.bf16"
    toks_path = work_dir / "token_texts.json"

    if meta_path.exists() and acts_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("complete", False) and meta.get("num_tokens", 0) >= int(target_tokens * 0.95):
            log(f"[{model}] Reusing completed harvest: {meta['num_tokens']:,} tokens at L{meta['apex_layer']}")
            return meta

    # Probe model defaults with a tiny warm-up call
    log(f"[{model}] Probing model architecture & default tap layers via /v1/autobrane/extract_bf16...")
    probe_hdr, _ = extract_bf16_batch(
        model,
        ["The laws of thermodynamics govern energy and entropy across physical systems."],
        layers=None,
        include_tokens=True,
        timeout=300,
    )
    tap_layers: List[int] = list(probe_hdr["layers"])
    tap_labels: List[str] = list(probe_hdr["layer_labels"])
    hidden_dim = int(probe_hdr["hidden_dim"])
    num_taps = len(tap_layers)

    if apex_layer_override is not None and apex_layer_override in tap_layers:
        apex_tap_idx = tap_layers.index(apex_layer_override)
    elif num_taps >= 4:
        # ~70% cortical depth (semantic apex tap, e.g. index 2 of [9, 19, 29, 39])
        apex_tap_idx = num_taps - 2
    elif num_taps >= 2:
        apex_tap_idx = num_taps - 1
    else:
        apex_tap_idx = 0
    apex_layer = tap_layers[apex_tap_idx]

    log(
        f"[{model}] H={hidden_dim}, taps={tap_layers} ({tap_labels}), "
        f"selected apex=L{apex_layer} (tap idx {apex_tap_idx}), target={target_tokens:,} tokens"
    )

    chunk_gen = make_chunk_generator(max_chars=max_chars, seed=seed)

    # Stream directly to binary files and advise kernel DONTNEED so host RAM page cache stays tiny
    # (critical for large L2-RAM MoE models like NemoChonk-95B and DeepSeek-V4.1!)
    saved_tokens: List[str] = []
    n_acts = 0
    n_calib = 0
    t0 = time.time()
    last_log_t = t0

    def drop_page_cache(fobj) -> None:
        fobj.flush()
        try:
            os.posix_fadvise(fobj.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass

    acts_f = open(acts_path, "wb", buffering=4 * 1024 * 1024)
    calib_f = open(calib_path, "wb", buffering=4 * 1024 * 1024)

    try:
        # Stage 1A: Multi-layer calibration tokens (also populates first calib_tokens of acts_f)
        log(f"[{model}] Stage 1A: harvesting {calib_tokens:,} paired multi-layer tokens across {num_taps} taps...")
        while n_calib < calib_tokens:
            prompts = [next(chunk_gen) for _ in range(batch_prompts)]
            hdr, arr = extract_bf16_batch(
                model,
                prompts,
                layers=tap_layers,
                include_tokens=(len(saved_tokens) < token_text_cap),
            )
            T = arr.shape[0]
            take_cal = min(T, calib_tokens - n_calib)
            calib_f.write(np.ascontiguousarray(arr[:take_cal]).tobytes())
            n_calib += take_cal

            take_act = min(T, target_tokens - n_acts)
            acts_f.write(np.ascontiguousarray(arr[:take_act, apex_tap_idx, :]).tobytes())
            n_acts += take_act

            if len(saved_tokens) < token_text_cap:
                tt = hdr.get("token_texts", [])
                need = min(take_act, token_text_cap - len(saved_tokens), len(tt))
                saved_tokens.extend(tt[:need])

            drop_page_cache(calib_f)
            drop_page_cache(acts_f)

            now = time.time()
            if now - last_log_t >= 15.0 or n_calib >= calib_tokens:
                dt = max(1e-3, now - t0)
                log(
                    f"[{model}] Calib {n_calib:,}/{calib_tokens:,} tok "
                    f"({n_acts / dt:.0f} tok/s)"
                )
                last_log_t = now

        drop_page_cache(calib_f)
        calib_f.close()
        calib_f = None

        # Stage 1B: Fast single-layer apex harvest up to target_tokens (with graceful wall-clock cap)
        log(
            f"[{model}] Stage 1B: harvesting apex L{apex_layer} up to {target_tokens:,} tokens "
            f"(cap {max_harvest_minutes:.0f} min)..."
        )
        t_apex0 = time.time()
        n_apex_start = n_acts
        deadline_t = t0 + max_harvest_minutes * 60.0
        min_tokens_floor = min(target_tokens, max(calib_tokens * 2, 32_000))
        batch_i = 0
        while n_acts < target_tokens:
            if max_harvest_minutes > 0 and time.time() >= deadline_t and n_acts >= min_tokens_floor:
                log(
                    f"[{model}] Reached {max_harvest_minutes:.0f}m harvest cap with {n_acts:,} tokens — "
                    f"proceeding to SAE training!"
                )
                break
            prompts = [next(chunk_gen) for _ in range(batch_prompts)]
            need_toks = len(saved_tokens) < token_text_cap
            hdr, arr = extract_bf16_batch(
                model,
                prompts,
                layers=[apex_layer],
                include_tokens=need_toks,
            )
            T = arr.shape[0]
            take = min(T, target_tokens - n_acts)
            acts_f.write(np.ascontiguousarray(arr[:take, 0, :]).tobytes())
            n_acts += take
            batch_i += 1
            if (batch_i & 3) == 0:
                drop_page_cache(acts_f)

            if need_toks:
                tt = hdr.get("token_texts", [])
                nt = min(take, token_text_cap - len(saved_tokens), len(tt))
                saved_tokens.extend(tt[:nt])

            now = time.time()
            if now - last_log_t >= 20.0 or n_acts >= target_tokens:
                dt_a = max(1e-3, now - t_apex0)
                rate = (n_acts - n_apex_start) / dt_a
                eta_s = (target_tokens - n_acts) / max(1.0, rate)
                log(
                    f"[{model}] Harvest {n_acts:,}/{target_tokens:,} tok ({100.0 * n_acts / target_tokens:.1f}%) "
                    f"· {rate:.0f} tok/s · ETA {eta_s / 60.0:.1f} min"
                )
                last_log_t = now
    finally:
        if calib_f is not None:
            drop_page_cache(calib_f)
            calib_f.close()
        drop_page_cache(acts_f)
        acts_f.close()

    with open(toks_path, "w", encoding="utf-8") as f:
        json.dump(saved_tokens, f, ensure_ascii=False)

    total_s = time.time() - t0
    meta = {
        "model": model,
        "complete": True,
        "hidden_dim": hidden_dim,
        "tap_layers": tap_layers,
        "tap_labels": tap_labels,
        "num_taps": num_taps,
        "apex_tap_idx": apex_tap_idx,
        "apex_layer": apex_layer,
        "num_tokens": n_acts,
        "calib_tokens": n_calib,
        "saved_token_texts": len(saved_tokens),
        "harvest_seconds": round(total_s, 1),
        "tokens_per_sec": round(n_acts / max(1e-3, total_s), 1),
        "acts_path": str(acts_path),
        "calib_path": str(calib_path),
        "toks_path": str(toks_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log(
        f"[{model}] Harvest complete: {n_acts:,} tokens in {total_s / 60.0:.1f} min "
        f"({meta['tokens_per_sec']:.0f} tok/s)"
    )
    return meta


# ── Phase 2: Gao et al. (2024) Top-K + AuxK Sparse Autoencoder ─────────────────────────────────────

class TopKSAE(nn.Module):
    def __init__(self, d_in: int, n_latents: int, k: int, init_vecs: torch.Tensor, init_mean: torch.Tensor):
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k = k

        self.b_pre = nn.Parameter(init_mean.clone().float())
        w_init = F.normalize(init_vecs.float() - init_mean.float().unsqueeze(0), dim=-1)
        # Decoder rows are unit-norm concept vectors [M, H]
        self.W_dec = nn.Parameter(w_init.clone())
        # Encoder scaled by 1/sqrt(k) so initial Top-K sum matches unit L2 norm of inputs (FVU ~ 0.4 at step 0)
        self.W_enc = nn.Parameter(w_init.clone() * (1.0 / math.sqrt(max(1, k))))
        self.b_enc = nn.Parameter(torch.zeros(n_latents, dtype=torch.float32))

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x - self.b_pre, self.W_enc, self.b_enc)

    def forward(
        self,
        x: torch.Tensor,
        dead_mask: Optional[torch.Tensor] = None,
        k_aux: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        pre = self.encode_pre(x)
        top_vals, top_idx = torch.topk(pre, k=self.k, dim=-1, sorted=False)
        top_vals = F.relu(top_vals)

        # Sparse reconstruction via scatter + matmul (very fast on 4090 BF16 Tensor Cores)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top_idx, top_vals)
        x_hat = F.linear(z, self.W_dec.t()) + self.b_pre

        aux_loss: Optional[torch.Tensor] = None
        if dead_mask is not None:
            n_dead = int(dead_mask.sum().item())
            if n_dead > 0:
                eff_k = min(k_aux, n_dead)
                err = (x - x_hat).detach()
                # Mask alive latents to -inf so only dead latents compete in AuxK
                dead_pre = pre.masked_fill(~dead_mask.unsqueeze(0), -1e9)
                aux_vals, aux_idx = torch.topk(dead_pre, k=eff_k, dim=-1, sorted=False)
                aux_vals = F.relu(aux_vals)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, aux_idx, aux_vals)
                e_hat = F.linear(z_aux, self.W_dec.t())
                err_var = (err - err.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().clamp_min(1e-6)
                aux_loss = (err - e_hat).pow(2).sum(dim=-1).mean() / err_var

        return x_hat, top_idx, top_vals, aux_loss

    @torch.no_grad()
    def project_decoder_grad_and_norm(self) -> None:
        if self.W_dec.grad is not None:
            # Remove radial component parallel to unit-norm decoder rows
            dot = (self.W_dec.grad * self.W_dec).sum(dim=-1, keepdim=True)
            self.W_dec.grad.sub_(dot * self.W_dec)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=-1, eps=1e-8))


def load_bf16_memmap_as_tensor(path: Path, n_tokens: int, h_dim: int) -> torch.Tensor:
    mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_tokens, h_dim))
    # Copy into contiguous CPU BF16 tensor (e.g. 2M x 2048 x 2B = 8 GB; fits comfortably in 54 GB RAM)
    arr = np.array(mm, copy=True)
    del mm
    return torch.from_numpy(arr).view(torch.bfloat16)


def train_and_ground_sae(
    model: str,
    harvest_meta: dict,
    work_dir: Path,
    n_latents: int,
    top_k: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = 42,
) -> dict:
    device = pick_best_cuda_device()
    log(f"[{model}] Training Top-K SAE on {device} ({torch.cuda.get_device_name(device)})")

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_tokens = int(harvest_meta["num_tokens"])
    h_dim = int(harvest_meta["hidden_dim"])
    acts_path = Path(harvest_meta["acts_path"])

    # Load harvested BF16 activations into CPU RAM (if <= 14 GB) or chunked memmap
    est_bytes = n_tokens * h_dim * 2
    if est_bytes <= 14 * (1024**3):
        log(f"[{model}] Loading {n_tokens:,}x{h_dim} BF16 ({est_bytes / 1e9:.2f} GB) into RAM...")
        all_acts = load_bf16_memmap_as_tensor(acts_path, n_tokens, h_dim)
        in_ram = True
    else:
        log(f"[{model}] Streaming {n_tokens:,}x{h_dim} BF16 ({est_bytes / 1e9:.2f} GB) from memmap...")
        all_acts = np.memmap(acts_path, dtype=np.uint16, mode="r", shape=(n_tokens, h_dim))
        in_ram = False

    val_size = min(40960, max(8192, n_tokens // 40))
    train_size = n_tokens - val_size

    def get_batch_cpu(idxs: np.ndarray) -> torch.Tensor:
        if in_ram:
            return all_acts[torch.from_numpy(idxs)]
        sub = np.array(all_acts[idxs], copy=True)
        return torch.from_numpy(sub).view(torch.bfloat16)

    # Compute robust mean & unit-L2 scale from a 65K sample (excluding BOS/sink norm outliers)
    rng = np.random.default_rng(seed)
    stat_idx = rng.choice(train_size, size=min(65536, train_size), replace=False)
    stat_x = get_batch_cpu(stat_idx).float()
    finite_mask = torch.isfinite(stat_x).all(dim=-1)
    stat_x = stat_x[finite_mask]
    raw_norms = stat_x.norm(dim=-1)
    med_norm = float(torch.median(raw_norms).item())
    inlier_mask = raw_norms <= max(med_norm * 5.0, 1e-3)
    if int(inlier_mask.sum().item()) >= 1024:
        stat_x = stat_x[inlier_mask]
    mean_vec = stat_x.mean(dim=0)
    # Normalize to unit expected L2 norm (E[||xn||_2^2] = 1.0) so hyperparameters are scale-invariant across models!
    l2_scale = float(torch.sqrt((stat_x - mean_vec).pow(2).sum(dim=-1).mean()).item())
    l2_scale = max(l2_scale, 1e-4)
    outlier_norm_cap = 6.0  # Cap normalized L2 norm to protect against BOS attention-sink spikes

    # Sample n_latents unique normalized training directions for warm tied initialization
    init_idx = rng.choice(stat_x.shape[0], size=n_latents, replace=(stat_x.shape[0] < n_latents))
    init_vecs = (stat_x[init_idx] - mean_vec) / l2_scale
    init_mean = torch.zeros(h_dim, dtype=torch.float32)

    del stat_x
    gc.collect()

    sae = TopKSAE(h_dim, n_latents, top_k, init_vecs=init_vecs, init_mean=init_mean).to(device)
    sae.normalize_decoder()

    mean_gpu = mean_vec.to(device=device, dtype=torch.float32)
    inv_scale = 1.0 / l2_scale
    rms_scale = l2_scale

    def normalize_batch(xb: torch.Tensor) -> torch.Tensor:
        xb = torch.nan_to_num(xb, nan=0.0, posinf=0.0, neginf=0.0)
        xn = (xb - mean_gpu) * inv_scale
        norms = xn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        clip = torch.clamp(outlier_norm_cap / norms, max=1.0)
        return xn * clip

    steps_per_epoch = max(1, train_size // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(20, int(total_steps * 0.05))
    dead_token_window = 200_000
    dead_step_thresh = max(10, dead_token_window // batch_size)
    k_aux = min(512, max(64, n_latents // 32))
    aux_alpha = 1.0 / 32.0

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.0)
    last_active_step = torch.zeros(n_latents, dtype=torch.int64, device=device)

    val_idx = np.arange(train_size, n_tokens, dtype=np.int64)
    val_x_cpu = get_batch_cpu(val_idx)

    @torch.no_grad()
    def evaluate_val() -> dict:
        sae.eval()
        sse = 0.0
        var_sum = 0.0
        cos_sum = 0.0
        l0_sum = 0.0
        count = 0
        fired = torch.zeros(n_latents, dtype=torch.bool, device=device)
        for off in range(0, val_x_cpu.shape[0], batch_size):
            xb = val_x_cpu[off : off + batch_size].to(device=device, dtype=torch.float32, non_blocking=True)
            xn = normalize_batch(xb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xh, tidx, tval, _ = sae(xn, dead_mask=None)
            xh_f = xh.float()
            sse += float((xn - xh_f).pow(2).sum().item())
            var_sum += float(xn.pow(2).sum().item())
            cos_sum += float(F.cosine_similarity(xn, xh_f, dim=-1).sum().item())
            l0_sum += float((tval > 0).float().sum().item())
            active_ids = tidx[tval > 0]
            if active_ids.numel() > 0:
                fired[active_ids] = True
            count += xn.shape[0]
        fvu = sse / max(var_sum, 1e-8)
        sae.train()
        return {
            "fvu": fvu,
            "r2": 1.0 - fvu,
            "cos": cos_sum / max(1, count),
            "l0": l0_sum / max(1, count),
            "val_alive_frac": float(fired.float().mean().item()),
        }

    log(
        f"[{model}] Starting Top-K SAE training: M={n_latents:,}, k={top_k}, "
        f"train={train_size:,}, val={val_size:,}, epochs={epochs}, steps={total_steps:,}, B={batch_size}"
    )

    t_train0 = time.time()
    global_step = 0
    history = []

    for ep in range(epochs):
        perm = rng.permutation(train_size)
        ep_fvu = 0.0
        ep_aux = 0.0
        ep_steps = 0

        for off in range(0, train_size - batch_size + 1, batch_size):
            bidx = perm[off : off + batch_size]
            xb = get_batch_cpu(bidx).to(device=device, dtype=torch.float32, non_blocking=True)
            xn = normalize_batch(xb)

            # Cosine LR schedule with linear warmup
            if global_step < warmup_steps:
                cur_lr = lr * float(global_step + 1) / float(warmup_steps)
            else:
                prog = float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            dead_mask = (global_step - last_active_step) > dead_step_thresh if global_step > dead_step_thresh else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xh, tidx, tval, aux_loss = sae(xn, dead_mask=dead_mask, k_aux=k_aux)
                # Normalized MSE (FVU)
                mse = (xn - xh).pow(2).sum(dim=-1).mean()
                var = xn.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
                fvu_loss = mse / var
                loss = fvu_loss + (aux_alpha * aux_loss if aux_loss is not None else 0.0)

            loss.backward()
            sae.project_decoder_grad_and_norm()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.normalize_decoder()

            with torch.no_grad():
                active_ids = tidx[tval > 0]
                if active_ids.numel() > 0:
                    last_active_step[active_ids] = global_step

            ep_fvu += float(fvu_loss.item())
            ep_aux += float(aux_loss.item()) if aux_loss is not None else 0.0
            ep_steps += 1
            global_step += 1

        val_m = evaluate_val()
        dead_frac = float(((global_step - last_active_step) > dead_step_thresh).float().mean().item())
        rec = {
            "epoch": ep + 1,
            "train_fvu": round(ep_fvu / max(1, ep_steps), 5),
            "train_aux": round(ep_aux / max(1, ep_steps), 5),
            "val_fvu": round(val_m["fvu"], 5),
            "val_r2": round(val_m["r2"], 5),
            "val_cos": round(val_m["cos"], 5),
            "val_l0": round(val_m["l0"], 2),
            "dead_frac": round(dead_frac, 5),
            "elapsed_s": round(time.time() - t_train0, 1),
        }
        history.append(rec)
        log(
            f"[{model}] Epoch {ep + 1}/{epochs} | train_FVU={rec['train_fvu']:.4f} "
            f"| val_R²={rec['val_r2']*100:.2f}% | val_cos={rec['val_cos']:.4f} "
            f"| L0={rec['val_l0']:.1f} | dead={rec['dead_frac']*100:.2f}% | {rec['elapsed_s']:.1f}s"
        )

    train_seconds = time.time() - t_train0

    # ── Phase 2B: Fast GPU Empirical Feature Grounding Pass over saved token_texts ────────────────
    toks_path = Path(harvest_meta["toks_path"])
    token_texts: List[str] = json.loads(toks_path.read_text(encoding="utf-8")) if toks_path.exists() else []
    n_ground = min(len(token_texts), n_tokens)
    log(f"[{model}] Grounding all {n_latents:,} SAE features over {n_ground:,} real tokens...")

    TOP_EX = 6
    feat_count = np.zeros(n_latents, dtype=np.int64)
    feat_act_sum = np.zeros(n_latents, dtype=np.float64)
    top_vals_arr = np.full((n_latents, TOP_EX), -1.0, dtype=np.float32)
    top_pos_arr = np.full((n_latents, TOP_EX), -1, dtype=np.int32)

    sae.eval()
    with torch.no_grad():
        for off in range(0, n_ground, batch_size):
            end = min(n_ground, off + batch_size)
            bidx = np.arange(off, end, dtype=np.int64)
            xb = get_batch_cpu(bidx).to(device=device, dtype=torch.float32, non_blocking=True)
            xn = normalize_batch(xb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pre = sae.encode_pre(xn)
                tv, ti = torch.topk(pre, k=top_k, dim=-1, sorted=False)
                tv = F.relu(tv)

            tv_np = tv.float().cpu().numpy()
            ti_np = ti.int().cpu().numpy()

            pos_mask = tv_np > 0.0
            f_ids = ti_np[pos_mask]
            f_vals = tv_np[pos_mask]
            tok_rows = np.repeat(np.arange(off, end, dtype=np.int32), top_k)[pos_mask.ravel()]

            np.add.at(feat_count, f_ids, 1)
            np.add.at(feat_act_sum, f_ids, f_vals)

            # Update top-K activating positions only for entries beating current min
            cur_min = top_vals_arr[f_ids, TOP_EX - 1]
            better = f_vals > cur_min
            if np.any(better):
                b_fids = f_ids[better]
                b_vals = f_vals[better]
                b_rows = tok_rows[better]
                # Sort descending by value so we insert strongest first
                order = np.argsort(-b_vals)
                for oi in order:
                    fi = int(b_fids[oi])
                    vv = float(b_vals[oi])
                    rr = int(b_rows[oi])
                    if vv <= top_vals_arr[fi, TOP_EX - 1]:
                        continue
                    # Avoid duplicate adjacent token positions from same context
                    if np.any(np.abs(top_pos_arr[fi] - rr) <= 2):
                        continue
                    slot = TOP_EX - 1
                    while slot > 0 and vv > top_vals_arr[fi, slot - 1]:
                        top_vals_arr[fi, slot] = top_vals_arr[fi, slot - 1]
                        top_pos_arr[fi, slot] = top_pos_arr[fi, slot - 1]
                        slot -= 1
                    top_vals_arr[fi, slot] = vv
                    top_pos_arr[fi, slot] = rr

    # Keep all genuinely alive features (fired at least twice across n_ground tokens)
    alive_mask = feat_count >= 2
    n_alive = int(alive_mask.sum())
    if n_alive < min(512, n_latents // 2):
        alive_mask = feat_count >= 1
        n_alive = int(alive_mask.sum())
    alive_indices = np.where(alive_mask)[0]
    dead_final_frac = 1.0 - (float(n_alive) / float(n_latents))

    # Extract unit-norm FP32 decoder rows [n_alive, H] in original hidden space direction
    W_dec_np = F.normalize(sae.W_dec.detach().float(), dim=-1).cpu().numpy()
    W_dec_alive = np.ascontiguousarray(W_dec_np[alive_indices], dtype=np.float32)

    decoder_path = work_dir / "decoder_active.f32"
    W_dec_alive.tofile(decoder_path)

    # Build empirical feature_meta.json
    feature_meta = []
    for orig_id in alive_indices:
        fi = int(orig_id)
        cnt = int(feat_count[fi])
        freq = float(cnt) / float(max(1, n_ground))
        mean_act = float(feat_act_sum[fi] / max(1, cnt))
        top_toks = []
        top_ctx = ""
        for s in range(TOP_EX):
            pos = int(top_pos_arr[fi, s])
            if pos < 0 or pos >= len(token_texts):
                continue
            tok = token_texts[pos].replace("\n", " ").replace("\r", " ")
            top_toks.append(tok)
            if not top_ctx:
                a = max(0, pos - 4)
                b = min(len(token_texts), pos + 5)
                snippet = "".join(token_texts[a:b]).replace("\n", " ").replace("\r", " ").strip()
                top_ctx = snippet[:160]
        feature_meta.append(
            {
                "id": fi,
                "freq": round(freq, 6),
                "mean_act": round(mean_act, 4),
                "top_tokens": top_toks[:4],
                "top_context": top_ctx,
            }
        )

    fmeta_path = work_dir / "feature_meta.json"
    fmeta_path.write_text(json.dumps(feature_meta, ensure_ascii=False))

    # Save full PyTorch SAE checkpoint for future steering / Stage 3 dark-matter discovery
    ckpt_path = work_dir / "sae_checkpoint.pt"
    torch.save(
        {
            "model": model,
            "d_in": h_dim,
            "n_latents": n_latents,
            "k": top_k,
            "apex_layer": int(harvest_meta["apex_layer"]),
            "mean": mean_vec.cpu(),
            "rms_scale": rms_scale,
            "state_dict": {k: v.cpu().to(torch.bfloat16) for k, v in sae.state_dict().items()},
            "alive_indices": alive_indices.tolist(),
            "history": history,
        },
        ckpt_path,
    )

    final_val = history[-1]
    metrics = {
        "model": model,
        "hidden_dim": h_dim,
        "apex_layer": int(harvest_meta["apex_layer"]),
        "n_latents_total": n_latents,
        "n_latents_alive": n_alive,
        "top_k": top_k,
        "train_tokens": train_size,
        "epochs": epochs,
        "train_seconds": round(train_seconds, 1),
        "val_fvu": final_val["val_fvu"],
        "val_r2": final_val["val_r2"],
        "val_cos": final_val["val_cos"],
        "val_l0": final_val["val_l0"],
        "dead_frac": round(dead_final_frac, 5),
        "decoder_path": str(decoder_path),
        "feature_meta_path": str(fmeta_path),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }
    (work_dir / "sae_metrics.json").write_text(json.dumps(metrics, indent=2))
    log(
        f"[{model}] SAE trained & grounded: {n_alive:,}/{n_latents:,} alive ({dead_final_frac*100:.2f}% dead), "
        f"val_R²={final_val['val_r2']*100:.2f}%, val_cos={final_val['val_cos']:.4f} in {train_seconds:.1f}s"
    )

    # Free GPU memory completely before handing RTX 4090 back to autobrane-serve
    del sae, opt, mean_gpu, all_acts, val_x_cpu, last_active_step
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


# ── Phase 3: Build & Activate Drop-In XBRN v1 Pack ─────────────────────────────────────────────────

def build_and_activate_pack(
    model: str,
    harvest_meta: dict,
    sae_metrics: dict,
    out_dir: Path = PACK_DIR,
    activate: bool = True,
) -> dict:
    n_alive = int(sae_metrics["n_latents_alive"])
    out_path = out_dir / f"{model}-native-sae-{n_alive}.bin"
    payload = {
        "model": model,
        "decoder_f32_path": sae_metrics["decoder_path"],
        "feature_meta_json_path": sae_metrics["feature_meta_path"],
        "calib_layers_bf16_path": harvest_meta["calib_path"],
        "calib_count": int(harvest_meta["calib_tokens"]),
        "calib_num_taps": int(harvest_meta["num_taps"]),
        "apex_tap_index": int(harvest_meta["apex_tap_idx"]),
        "tap_blocks": harvest_meta["tap_layers"],
        "num_features": n_alive,
        "hidden_dim": int(sae_metrics["hidden_dim"]),
        "sae_layer": int(sae_metrics["apex_layer"]),
        "sae_topk": int(sae_metrics["top_k"]),
        "sae_fvu": float(sae_metrics["val_fvu"]),
        "sae_dead_frac": float(sae_metrics["dead_frac"]),
        "k_dim": 256,
        "num_domains": 16,
        "contrastive_alpha": 0.72,
        "xi_confidence_thresh": 0.14,
        "output_path": str(out_path),
        "activate_pack": activate,
    }
    log(f"[{model}] Calling /v1/autobrane/build_sae_pack -> {out_path} ...")
    res = http_json("POST", "/v1/autobrane/build_sae_pack", payload, timeout=1800)
    log(
        f"[{model}] PACK BUILT! {res['num_features']:,} concepts "
        f"({res['verbal_count']:,} verbal, {res['hidden_xi_count']:,} Native ξ), "
        f"multi_layer={res['multi_layer_aligned']}, probe_cos={[round(x, 3) for x in res.get('probe_cos', [])]}, "
        f"fid15={res['mean_layout_fidelity']:.3f}, var={res['variance_captured']*100:.1f}% "
        f"in {res['total_ms']/1000:.1f}s"
    )
    return res


def cleanup_temp_shards(work_dir: Path) -> None:
    """Removes large temporary BF16 harvest shards after checkpoint & XBRN pack are safely built."""
    for fname in ("acts_apex.bf16", "calib_layers.bf16", "token_texts.json", "decoder_active.f32"):
        p = work_dir / fname
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass


# ── Model-Specific Recipes ─────────────────────────────────────────────────────────────────────────

DEFAULT_RECIPES: Dict[str, dict] = {
    "qwen4": {
        "target_tokens": 1_200_000,
        "calib_tokens": 16_384,
        "n_latents": 16_384,
        "top_k": 48,
        "epochs": 8,
        "batch_size": 4096,
        "lr": 1.2e-3,
        "max_chars": 3400,
        "batch_prompts": 4,
        "max_harvest_minutes": 60.0,
    },
    "cascade": {
        "target_tokens": 1_000_000,
        "calib_tokens": 16_384,
        "n_latents": 16_384,
        "top_k": 48,
        "epochs": 8,
        "batch_size": 4096,
        "lr": 1.2e-3,
        "max_chars": 3400,
        "batch_prompts": 4,
        "max_harvest_minutes": 55.0,
    },
    "muse": {
        "target_tokens": 1_000_000,
        "calib_tokens": 16_384,
        "n_latents": 16_384,
        "top_k": 48,
        "epochs": 8,
        "batch_size": 4096,
        "lr": 1.2e-3,
        "max_chars": 3400,
        "batch_prompts": 4,
        "max_harvest_minutes": 55.0,
    },
    "inkling": {
        "target_tokens": 1_200_000,
        "calib_tokens": 16_384,
        "n_latents": 16_384,
        "top_k": 48,
        "epochs": 8,
        "batch_size": 4096,
        "lr": 1.2e-3,
        "max_chars": 3400,
        "batch_prompts": 4,
        "max_harvest_minutes": 55.0,
    },
    "choir": {
        "target_tokens": 1_500_000,
        "calib_tokens": 16_384,
        "n_latents": 12_288,
        "top_k": 32,
        "epochs": 8,
        "batch_size": 4096,
        "lr": 1.2e-3,
        "max_chars": 2400,
        "batch_prompts": 6,
        "max_harvest_minutes": 35.0,
    },
    "daughter": {
        "target_tokens": 600_000,
        "calib_tokens": 8_192,
        "n_latents": 8_192,
        "top_k": 32,
        "epochs": 8,
        "batch_size": 4096,
        "lr": 1.4e-3,
        "max_chars": 360,
        "batch_prompts": 16,
        "max_harvest_minutes": 25.0,
    },
    "nemochonk": {
        "target_tokens": 350_000,
        "calib_tokens": 12_288,
        "n_latents": 16_384,
        "top_k": 64,
        "epochs": 12,
        "batch_size": 4096,
        "lr": 1.0e-3,
        "max_chars": 2600,
        "batch_prompts": 2,
        "max_harvest_minutes": 65.0,
    },
    "deepseek": {
        "target_tokens": 350_000,
        "calib_tokens": 12_288,
        "n_latents": 16_384,
        "top_k": 64,
        "epochs": 12,
        "batch_size": 4096,
        "lr": 1.0e-3,
        "max_chars": 2600,
        "batch_prompts": 2,
        "max_harvest_minutes": 65.0,
    },
}


def run_model_pipeline(model: str, args: argparse.Namespace) -> dict:
    recipe = dict(DEFAULT_RECIPES.get(model, DEFAULT_RECIPES["qwen4"]))
    if args.tokens > 0:
        recipe["target_tokens"] = args.tokens
        recipe["calib_tokens"] = min(recipe["calib_tokens"], max(1024, args.tokens // 4))
    if args.latents > 0:
        recipe["n_latents"] = args.latents
    if args.topk > 0:
        recipe["top_k"] = args.topk
    if args.epochs > 0:
        recipe["epochs"] = args.epochs
    if args.max_harvest_minutes > 0:
        recipe["max_harvest_minutes"] = args.max_harvest_minutes

    work_dir = Path(args.work_root) / model
    t0 = time.time()
    log(f"================ STAGE 2 NATIVE SAE: {model} ================")
    log(f"[{model}] Recipe: {recipe}")

    if args.repack and (work_dir / "sae_checkpoint.pt").exists() and (work_dir / "sae_metrics.json").exists():
        log(f"[{model}] Repack mode: exporting decoder_active.f32 from saved sae_checkpoint.pt...")
        ckpt = torch.load(work_dir / "sae_checkpoint.pt", map_location="cpu", weights_only=False)
        sae_metrics = json.loads((work_dir / "sae_metrics.json").read_text())
        alive_idx = ckpt["alive_indices"]
        W_dec = F.normalize(ckpt["state_dict"]["W_dec"].float(), dim=-1).numpy()
        W_dec_alive = np.ascontiguousarray(W_dec[alive_idx], dtype=np.float32)
        dec_path = work_dir / "decoder_active.f32"
        W_dec_alive.tofile(dec_path)
        sae_metrics["decoder_path"] = str(dec_path)
        # Re-harvest only the 16K multi-layer calibration tokens (~25s) so per-tap Plato's Keys stay exact
        harvest_meta = harvest_model_activations(
            model=model,
            work_dir=work_dir,
            target_tokens=recipe["calib_tokens"],
            calib_tokens=recipe["calib_tokens"],
            token_text_cap=0,
            max_chars=recipe["max_chars"],
            batch_prompts=recipe["batch_prompts"],
            max_harvest_minutes=15.0,
            seed=args.seed,
        )
        pack_res = build_and_activate_pack(
            model=model,
            harvest_meta=harvest_meta,
            sae_metrics=sae_metrics,
            out_dir=Path(args.out_dir),
            activate=not args.no_activate,
        )
        if not args.keep_shards:
            cleanup_temp_shards(work_dir)
        summary = {
            "ok": True,
            "model": model,
            "repacked": True,
            "total_minutes": round((time.time() - t0) / 60.0, 2),
            "sae": {k: sae_metrics[k] for k in ("n_latents_alive", "n_latents_total", "top_k", "val_r2", "val_cos", "val_l0", "dead_frac", "train_seconds")},
            "pack": {
                "output_path": pack_res["output_path"],
                "verbal_count": pack_res["verbal_count"],
                "hidden_xi_count": pack_res["hidden_xi_count"],
                "multi_layer_aligned": pack_res["multi_layer_aligned"],
                "probe_cos": pack_res.get("probe_cos", []),
                "mean_layout_fidelity": pack_res["mean_layout_fidelity"],
                "variance_captured": pack_res["variance_captured"],
                "domain_names": pack_res.get("domain_names", []),
                "sample_labels": pack_res.get("sample_labels", [])[:12],
            },
        }
        (work_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
        log(f"[{model}] REPACK DONE in {summary['total_minutes']:.1f} min -> {pack_res['output_path']}")
        return summary

    # 1. Harvest real activations from live model
    harvest_meta = harvest_model_activations(
        model=model,
        work_dir=work_dir,
        target_tokens=recipe["target_tokens"],
        calib_tokens=recipe["calib_tokens"],
        token_text_cap=min(262_144, recipe["target_tokens"]),
        max_chars=recipe["max_chars"],
        batch_prompts=recipe["batch_prompts"],
        max_harvest_minutes=recipe["max_harvest_minutes"],
        seed=args.seed,
    )

    # 2. Unload model so RTX 4090 has full 24 GB VRAM for SAE training
    log(f"[{model}] Unloading LLM from VRAM before SAE training...")
    unload_server_models()

    # 3. Train Top-K + AuxK SAE in a dedicated subprocess so 100% of PyTorch CUDA context VRAM
    #    is returned to the OS kernel before autobrane-serve reloads the LLM for build_sae_pack!
    train_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--train-only-dir", str(work_dir),
        "--models", model,
        "--latents", str(recipe["n_latents"]),
        "--topk", str(recipe["top_k"]),
        "--epochs", str(recipe["epochs"]),
        "--batch-size", str(recipe["batch_size"]),
        "--lr", str(recipe["lr"]),
        "--seed", str(args.seed),
    ]
    rc = subprocess.run(train_cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"SAE training subprocess failed with exit code {rc}")
    sae_metrics = json.loads((work_dir / "sae_metrics.json").read_text())

    # 4. Reload model & build dual-grounded multi-layer XBRN v1 pack
    pack_res = build_and_activate_pack(
        model=model,
        harvest_meta=harvest_meta,
        sae_metrics=sae_metrics,
        out_dir=Path(args.out_dir),
        activate=not args.no_activate,
    )

    # 5. Clean up bulky temporary BF16 activation shards (keep checkpoint + metrics + .bin pack)
    if not args.keep_shards:
        cleanup_temp_shards(work_dir)

    summary = {
        "ok": True,
        "model": model,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
        "harvest": {
            "num_tokens": harvest_meta["num_tokens"],
            "apex_layer": harvest_meta["apex_layer"],
            "tokens_per_sec": harvest_meta["tokens_per_sec"],
        },
        "sae": {
            "n_latents_alive": sae_metrics["n_latents_alive"],
            "n_latents_total": sae_metrics["n_latents_total"],
            "top_k": sae_metrics["top_k"],
            "val_r2": sae_metrics["val_r2"],
            "val_cos": sae_metrics["val_cos"],
            "val_l0": sae_metrics["val_l0"],
            "dead_frac": sae_metrics["dead_frac"],
            "train_seconds": sae_metrics["train_seconds"],
        },
        "pack": {
            "output_path": pack_res["output_path"],
            "verbal_count": pack_res["verbal_count"],
            "hidden_xi_count": pack_res["hidden_xi_count"],
            "multi_layer_aligned": pack_res["multi_layer_aligned"],
            "probe_cos": pack_res.get("probe_cos", []),
            "mean_layout_fidelity": pack_res["mean_layout_fidelity"],
            "variance_captured": pack_res["variance_captured"],
            "domain_names": pack_res.get("domain_names", []),
            "sample_labels": pack_res.get("sample_labels", [])[:12],
        },
    }
    (work_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"[{model}] DONE in {summary['total_minutes']:.1f} min -> {pack_res['output_path']}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Autobrane Stage 2 Native Top-K SAE Trainer")
    ap.add_argument("--models", nargs="+", required=True, help="Model keys (e.g. qwen4 cascade muse inkling choir)")
    ap.add_argument("--tokens", type=int, default=0, help="Override harvested token count per model")
    ap.add_argument("--latents", type=int, default=0, help="Override SAE dictionary size M")
    ap.add_argument("--topk", type=int, default=0, help="Override Top-K active latents k")
    ap.add_argument("--epochs", type=int, default=0, help="Override training epochs")
    ap.add_argument("--batch-size", type=int, default=4096, help="Training batch size")
    ap.add_argument("--lr", type=float, default=1.2e-3, help="Peak learning rate")
    ap.add_argument("--train-only-dir", type=str, default="", help="Internal: train SAE from harvested dir and exit")
    ap.add_argument("--max-harvest-minutes", type=float, default=0.0, help="Override wall-clock harvest cap")
    ap.add_argument("--work-root", type=str, default=str(WORK_ROOT))
    ap.add_argument("--out-dir", type=str, default=str(PACK_DIR))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-activate", action="store_true", help="Do not set config.yaml autobrane_pack_path")
    ap.add_argument("--keep-shards", action="store_true", help="Keep temporary BF16 activation shards")
    ap.add_argument("--repack", action="store_true", help="Re-pack existing sae_checkpoint.pt without re-training (harvests only calib tokens)")
    ap.add_argument("--summary-out", type=str, default=str(WORK_ROOT / "overnight_summary.json"))
    args = ap.parse_args()

    if args.train_only_dir:
        wdir = Path(args.train_only_dir)
        hm = json.loads((wdir / "harvest_meta.json").read_text())
        train_and_ground_sae(
            model=args.models[0],
            harvest_meta=hm,
            work_dir=wdir,
            n_latents=args.latents,
            top_k=args.topk,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        return 0

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    all_results = []
    for m in args.models:
        try:
            res = run_model_pipeline(m, args)
            all_results.append(res)
        except Exception as e:
            log(f"[{m}] ERROR: {e}")
            all_results.append({"ok": False, "model": m, "error": str(e)})
            # Always clean GPU & unload before moving to next model
            try:
                unload_server_models()
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        Path(args.summary_out).write_text(json.dumps(all_results, indent=2))

    # Leave qwen4 loaded at the end if it was trained first, or leave clean
    log("================ OVERNIGHT SAE SUITE COMPLETE ================")
    for r in all_results:
        if r.get("ok"):
            log(
                f"  ✓ {r['model']:10s} | {r['sae']['n_latents_alive']:5d} features | "
                f"R²={r['sae']['val_r2']*100:5.2f}% | cos={r['sae']['val_cos']:.4f} | "
                f"dead={r['sae']['dead_frac']*100:4.2f}% | "
                f"ξ={r['pack']['hidden_xi_count']:4d} | {r['total_minutes']:.1f}m | {r['pack']['output_path']}"
            )
        else:
            log(f"  ✗ {r['model']:10s} | ERROR: {r.get('error')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
