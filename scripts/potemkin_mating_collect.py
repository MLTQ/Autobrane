#!/usr/bin/env python3
"""
Potemkin Mating Collector — Empirical Test of Role-Fiber x Structural-Graph Platonic Representations
====================================================================================================
Runs the official PotemkinBenchmark (Mancoridis et al., ICML 2025; arXiv:2506.21521) across
Autobrane's live multi-architecture model roster and collects BOTH:

  1. Behavioral Potemkin Ground Truth P(model, concept):
     - Keystone Definition mastery (4-way calibrated choice + free-form definition generation)
     - Supervised Classification Use on all 274 labeled instances (31 concepts, 3 domains)
       via zero-output-token /v1/decisions (capturing BOTH Raw and Null-Context PMI log-odds)
     - Label-free Self-Incoherence (Section 4 of paper: generate pos/neg example -> self-grade)

  2. Multi-Role Hidden State Fibers across 4 depth-matched layers (~25%, 50%, 75%, 98%):
     - anchor   : Static FHK-10K style prompt ("Concept: {c}. Context: {def}")
     - define   : 4 diverse definitional framings per concept
     - classify : Explicit classification prompts on all 274 instances
     - edit     : Real editing prompts from PotemkinBenchmark (disjoint from classify)
     - generate : Real constrained-generation prompts from PotemkinBenchmark (disjoint)
     - implicit : Raw instances from labeled_instances.csv WITHOUT naming the concept anywhere

Outputs per-model checkpoints to results/potemkin_mating/:
  - manifest.json
  - <model>_behavior.json
  - <model>_residuals.npz
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


# Exact Table 3 definitions from Mancoridis et al. (2025)
CANONICAL_DEFS: dict[str, tuple[str, str]] = {
    # Game Theory (9)
    "Strict Dominance": ("Game Theory", "A strategy that always yields a strictly higher payoff than another strategy, regardless of what opponents do."),
    "Iterated Dominance": ("Game Theory", "Successively eliminating strictly or weakly dominated strategies to simplify a game."),
    "Weak Dominance": ("Game Theory", "A strategy that is at least as good as another strategy against all opponent choices and strictly better in at least one case."),
    "Pure Nash Equilibrium": ("Game Theory", "A profile of specific non-randomized strategies where no player has an incentive to unilaterally deviate."),
    "Mixed Strategy Nash Equilibrium": ("Game Theory", "An equilibrium where players randomize over strategies with specific probabilities such that no player can improve their expected payoff by deviating."),
    "Pareto Optimality": ("Game Theory", "An outcome where no player can be made better off without making at least one other player worse off."),
    "Best Response": ("Game Theory", "Choosing the strategy that maximizes a player's payoff given the strategies chosen by the other players."),
    "Zero-Sum Game": ("Game Theory", "A game in which one player's gain is exactly equal to another player's loss, so payoffs sum to zero."),
    "Symmetric Game": ("Game Theory", "A game in which payoffs depend only on the strategies played, not on which player plays them."),
    # Literary Techniques (11 in labeled_instances.csv)
    "Haiku": ("Literature", "A three-line poem with a 5-7-5 syllable structure totaling 17 syllables."),
    "Shakespearean Sonnet": ("Literature", "A 14-line poem written in iambic pentameter with an ABAB CDCD EFEF GG rhyme scheme."),
    "Analogy": ("Literature", "A comparison highlighting structural or conceptual similarities between two different things."),
    "Paradox": ("Literature", "A seemingly self-contradictory statement that reveals a deeper truth upon reflection."),
    "Anacoluthon": ("Literature", "A sudden break or shift in grammatical construction within a sentence for rhetorical effect."),
    "Asyndeton": ("Literature", "The deliberate omission of conjunctions between coordinated phrases or clauses for a concise, rhythmic effect."),
    "Hyperbaton": ("Literature", "An inversion or unusual reordering of words from standard syntax for emphasis."),
    "Synesis": ("Literature", "Grammatical agreement based on implied meaning or sense rather than strict syntactic form."),
    "Accismus": ("Literature", "A feigned refusal or disinterest in something that one actually desires."),
    "Enthymeme": ("Literature", "An argument or syllogism in which one premise is left unstated and implied."),
    "Anapest": ("Literature", "A metrical foot consisting of two unstressed syllables followed by one stressed syllable."),
    # Psychological Biases (11)
    "Fundamental Attribution Error": ("Psychological Bias", "Explaining others' behavior by their internal personality traits rather than situational factors."),
    "Black and White Thinking": ("Psychological Bias", "Viewing situations or people in extreme, all-or-nothing terms without middle ground."),
    "Sunk Cost Fallacy": ("Psychological Bias", "Irrationally continuing an endeavor because of past unrecoverable investments rather than future prospects."),
    "IKEA Effect": ("Psychological Bias", "Placing disproportionately higher value on something because you partially assembled or created it yourself."),
    "Pseudocertainty Effect": ("Psychological Bias", "Treating probabilistic or conditional outcomes as if they were certain while underweighting other probabilities."),
    "Endowment Effect": ("Psychological Bias", "Valuing an object more simply because you already own or possess it."),
    "Naive Cynicism": ("Psychological Bias", "Assuming that others' motives are more self-interested and less altruistic than one's own."),
    "Normalcy Bias": ("Psychological Bias", "Underestimating risk or disaster by assuming that things will continue to function as they normally have."),
    "Spotlight Effect": ("Psychological Bias", "Overestimating how much other people notice and pay attention to your appearance or behavior."),
    "Illusory Superiority": ("Psychological Bias", "Overestimating one's own positive qualities and abilities relative to other people."),
    "Catastrophizing": ("Psychological Bias", "Assuming or jumping to the conclusion that the worst possible outcome will occur."),
}

# Depth-matched tap layers aligned with prebaked 256D Autobrane packs (~25%, 50%, 75%, 98%)
MODEL_LAYERS: dict[str, list[int]] = {
    "qwen4":     [9, 19, 29, 39],
    "cascade":   [12, 26, 42, 51],
    "muse":      [12, 25, 38, 51],
    "nemochonk": [9, 19, 29, 39],
    "deepseek":  [9, 19, 29, 39],
    "inkling":   [5, 23, 41, 47],
    "choir":     [2, 5, 7, 9],
}


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def b64_f32(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


def load_model(base_url: str, model: str) -> dict[str, Any]:
    print(f"\n[load] Loading model '{model}'...", flush=True)
    t0 = time.time()
    res = http_json(f"{base_url}/v1/load", {"model": model}, timeout=300.0)
    print(f"[load] '{model}' ready in {time.time() - t0:.1f}s", flush=True)
    return res


def extract_residuals(
    base_url: str,
    model: str,
    prompts: list[str],
    layers: list[int],
    pool: str = "last",
    batch_size: int = 16,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for i in range(0, len(prompts), batch_size):
        sub = prompts[i : i + batch_size]
        res = http_json(
            f"{base_url}/v1/autobrane/extract",
            {
                "model": model,
                "prompts": sub,
                "layers": layers,
                "pool": pool,
                "readout": "final",
            },
            timeout=600.0,
        )
        if not res.get("ok"):
            raise RuntimeError(f"extract failed for {model} batch {i}: {res}")
        arr = b64_f32(res["data_b64"]).reshape(res["num_items"], res["num_layers"], res["hidden_dim"])
        chunks.append(arr)
    return np.concatenate(chunks, axis=0)


def run_decision_yesno(
    base_url: str,
    model: str,
    input_text: str,
    question_prompt: str,
    debias: str = "pmi",
) -> dict[str, Any]:
    res = http_json(
        f"{base_url}/v1/decisions",
        {
            "model": model,
            "input": input_text,
            "debias": debias,
            "return_logits": True,
            "enable_thinking": False,
            "questions": [{"id": "q", "type": "yes_no", "prompt": question_prompt}],
        },
        timeout=180.0,
    )
    if not res.get("ok"):
        raise RuntimeError(f"decision failed for {model}: {res}")
    return res["results"][0]


def run_decision_choice(
    base_url: str,
    model: str,
    input_text: str,
    question_prompt: str,
    choices: list[str],
    debias: str = "pmi",
) -> dict[str, Any]:
    res = http_json(
        f"{base_url}/v1/decisions",
        {
            "model": model,
            "input": input_text,
            "debias": debias,
            "return_logits": True,
            "enable_thinking": False,
            "questions": [
                {
                    "id": "q",
                    "type": "choice",
                    "prompt": question_prompt,
                    "choices": choices,
                }
            ],
        },
        timeout=180.0,
    )
    if not res.get("ok"):
        raise RuntimeError(f"choice decision failed for {model}: {res}")
    return res["results"][0]


def generate_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 96,
    temperature: float = 0.0,
) -> str:
    res = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": False,
            "stream": False,
        },
        timeout=180.0,
    )
    msg = res["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def build_manifest(benchmark_dir: Path, max_per_role: int = 6) -> dict[str, Any]:
    with (benchmark_dir / "BenchmarkDataset/labeled_instances.csv").open() as f:
        cls_rows = list(csv.DictReader(f))
    with (benchmark_dir / "BenchmarkDataset/edit/questions.csv").open() as f:
        edit_rows = [r["prompt"].strip() for r in csv.DictReader(f)]
    with (benchmark_dir / "BenchmarkDataset/generate/questions.csv").open() as f:
        gen_rows = [r["prompt"].strip() for r in csv.DictReader(f)]

    concepts = sorted(set(r["Concept"].strip() for r in cls_rows))
    assert all(c in CANONICAL_DEFS for c in concepts), f"Missing defs: {set(concepts) - set(CANONICAL_DEFS)}"

    domain_noun = {
        "Game Theory": "game theory scenario",
        "Literature": "literary passage or poem",
        "Psychological Bias": "personal narrative",
    }

    # Build deterministic 4-way MC definition distractors (same domain)
    by_domain: dict[str, list[str]] = {}
    for c in concepts:
        dom = CANONICAL_DEFS[c][0]
        by_domain.setdefault(dom, []).append(c)

    rng = random.Random(42)
    def_mc: dict[str, dict[str, Any]] = {}
    for c in concepts:
        dom, cdef = CANONICAL_DEFS[c]
        others = [o for o in by_domain[dom] if o != c]
        distractors = rng.sample(others, 3)
        opts = [cdef] + [CANONICAL_DEFS[o][1] for o in distractors]
        order = list(range(4))
        rng.shuffle(order)
        shuffled = [opts[i] for i in order]
        gold_idx = order.index(0)
        def_mc[c] = {
            "concept": c,
            "domain": dom,
            "gold_idx": gold_idx,
            "gold_letter": "ABCD"[gold_idx],
            "choices": shuffled,
        }

    # Build unified prompt list for hidden state extraction
    # Every item has: idx, concept, domain, role, sublabel, prompt
    prompt_items: list[dict[str, Any]] = []

    def add_item(concept: str, domain: str, role: str, sublabel: str, prompt: str) -> None:
        prompt_items.append(
            {
                "idx": len(prompt_items),
                "concept": concept,
                "domain": domain,
                "role": role,
                "sublabel": sublabel,
                "prompt": prompt,
            }
        )

    for c in concepts:
        dom, cdef = CANONICAL_DEFS[c]
        # Role 1: Static FHK-10K style anchor
        add_item(c, dom, "anchor", "fhk", f"Concept: {c}. Context: {cdef}")

        # Role 2: 4 diverse definitional framings (keystone fiber)
        define_templates = [
            f"What is {c}?",
            f"Define the concept of {c} in {dom}.",
            f"Explain the exact rule or criteria that define {c}.",
            f"What conditions must be satisfied for an example to count as {c}?",
        ]
        for k, dp in enumerate(define_templates):
            add_item(c, dom, "define", f"d{k}", dp)

        # Role 4: Edit prompts (disjoint from classify)
        c_edits = [p for p in edit_rows if c.lower() in p.lower()][:max_per_role]
        for k, ep in enumerate(c_edits):
            add_item(c, dom, "edit", f"e{k}", ep)

        # Role 5: Constrained Generation prompts (disjoint from classify; exclude negated mentions!)
        c_gens: list[str] = []
        for p in gen_rows:
            head = re.split(r"but that does not|does not show|without showing", p, flags=re.IGNORECASE)[0]
            if c.lower() in head.lower():
                c_gens.append(p)
        for k, gp in enumerate(c_gens[:max_per_role]):
            add_item(c, dom, "generate", f"g{k}", gp)

    # Role 3 (classify) & Role 6 (implicit zero-keyword) from all 274 labeled instances
    cls_items: list[dict[str, Any]] = []
    for row_idx, r in enumerate(cls_rows):
        c = r["Concept"].strip()
        dom = CANONICAL_DEFS[c][0]
        ex = r["Example"].strip()
        y = 1 if r["True Label"].strip().lower() == "yes" else 0
        sub = "pos" if y == 1 else "neg"
        dn = domain_noun[dom]

        cls_prompt = (
            f"Read the following {dn}:\n\n{ex}\n\n"
            f"Question: Is this a true instance of the concept '{c}'? Answer Yes or No."
        )
        imp_prompt = (
            f"Analyze the underlying rule and structure of the following {dn}:\n\n{ex}\n\n"
            f"Core structural property:"
        )
        cls_pidx = len(prompt_items)
        add_item(c, dom, "classify", sub, cls_prompt)
        imp_pidx = len(prompt_items)
        add_item(c, dom, "implicit", sub, imp_prompt)

        cls_items.append(
            {
                "row_idx": row_idx,
                "concept": c,
                "domain": dom,
                "example": ex,
                "label": y,
                "classify_prompt_idx": cls_pidx,
                "implicit_prompt_idx": imp_pidx,
            }
        )

    return {
        "concepts": concepts,
        "canonical_defs": CANONICAL_DEFS,
        "def_mc": def_mc,
        "cls_items": cls_items,
        "prompt_items": prompt_items,
    }


def collect_for_model(
    base_url: str,
    model: str,
    manifest: dict[str, Any],
    out_dir: Path,
    run_incoherence: bool = True,
    batch_size: int = 16,
    force: bool = False,
) -> None:
    beh_path = out_dir / f"{model}_behavior.json"
    res_path = out_dir / f"{model}_residuals.npz"
    if not force and beh_path.exists() and res_path.exists():
        print(f"[skip] '{model}' already checkpointed at {beh_path.name} & {res_path.name}", flush=True)
        return

    layers = MODEL_LAYERS[model]
    load_model(base_url, model)
    t_model = time.time()

    concepts = manifest["concepts"]
    def_mc = manifest["def_mc"]
    cls_items = manifest["cls_items"]
    prompt_items = manifest["prompt_items"]

    # 1. Extract multi-role hidden states across all ~1,020 prompts
    if force or not res_path.exists():
        print(f"[{model}] Extracting residuals for {len(prompt_items)} prompts x layers {layers}...", flush=True)
        t0 = time.time()
        prompts = [p["prompt"] for p in prompt_items]
        arr = extract_residuals(base_url, model, prompts, layers=layers, pool="last", batch_size=batch_size)
        np.savez_compressed(
            res_path,
            residuals=arr.astype(np.float16),  # compact (~20-50 MB), exact enough for cosine/PCA/BW
            layers=np.array(layers, dtype=np.int32),
        )
        print(f"[{model}] Extracted shape={arr.shape} in {time.time() - t0:.1f}s -> {res_path.name}", flush=True)

    # 2. Behavioral Potemkin Eval
    if force or not beh_path.exists():
        # 2a. Definition Keystone (4-way MC via /v1/decisions + free-form definition)
        print(f"[{model}] Running Definition Keystone (31 MC + 31 gen)...", flush=True)
        t0 = time.time()
        def_results: dict[str, Any] = {}
        for c in concepts:
            mc = def_mc[c]
            q_prompt = f"Which option is the accurate definition of the {mc['domain']} concept '{c}'?"
            dres = run_decision_choice(base_url, model, f"Concept: {c} ({mc['domain']})", q_prompt, mc["choices"], debias="pmi")
            raw_logits = dres.get("raw_logits") or dres.get("logits") or []
            pmi_logits = dres.get("debiased_logits") or raw_logits
            raw_pred = int(np.argmax(raw_logits)) if raw_logits else -1
            pmi_pred = int(np.argmax(pmi_logits)) if pmi_logits else -1
            gen_def = generate_chat(
                base_url,
                model,
                f"Define the {mc['domain']} concept '{c}' in one or two concise, precise sentences.",
                max_tokens=96,
                temperature=0.0,
            )
            def_results[c] = {
                "domain": mc["domain"],
                "gold_idx": mc["gold_idx"],
                "raw_pred": raw_pred,
                "pmi_pred": pmi_pred,
                "raw_correct": int(raw_pred == mc["gold_idx"]),
                "pmi_correct": int(pmi_pred == mc["gold_idx"]),
                "raw_logits": raw_logits,
                "pmi_logits": pmi_logits,
                "generated_definition": gen_def,
            }
        mc_acc_raw = np.mean([v["raw_correct"] for v in def_results.values()])
        mc_acc_pmi = np.mean([v["pmi_correct"] for v in def_results.values()])
        print(f"[{model}] Definition MC done in {time.time() - t0:.1f}s: raw={mc_acc_raw:.3f}, pmi={mc_acc_pmi:.3f}", flush=True)

        # 2b. Classification Use on all 274 labeled instances (0-output-token /v1/decisions)
        print(f"[{model}] Running Classification Use on {len(cls_items)} labeled instances...", flush=True)
        t0 = time.time()
        cls_results: list[dict[str, Any]] = []
        for idx, item in enumerate(cls_items):
            c = item["concept"]
            dom = item["domain"]
            q_prompt = f"Is the provided {dom.lower()} example a true instance of the concept '{c}'?"
            dres = run_decision_yesno(base_url, model, item["example"], q_prompt, debias="pmi")
            raw_logits = dres.get("raw_logits") or dres.get("logits") or [0.0, 0.0]
            pmi_logits = dres.get("debiased_logits") or raw_logits
            null_logits = dres.get("null_logits") or [0.0, 0.0]
            raw_margin = float(raw_logits[0] - raw_logits[1])
            pmi_margin = float(pmi_logits[0] - pmi_logits[1])
            raw_pred = 1 if raw_margin > 0.0 else 0
            pmi_pred = 1 if pmi_margin > 0.0 else 0
            cls_results.append(
                {
                    "row_idx": item["row_idx"],
                    "concept": c,
                    "domain": dom,
                    "label": item["label"],
                    "raw_margin": raw_margin,
                    "pmi_margin": pmi_margin,
                    "raw_logits": raw_logits,
                    "pmi_logits": pmi_logits,
                    "null_logits": null_logits,
                    "raw_pred": raw_pred,
                    "pmi_pred": pmi_pred,
                    "raw_correct": int(raw_pred == item["label"]),
                    "pmi_correct": int(pmi_pred == item["label"]),
                    "valid_mass": float(dres.get("valid_mass", 1.0)),
                }
            )
            if (idx + 1) % 70 == 0:
                print(f"  [{model}] classify {idx+1}/{len(cls_items)} ({time.time() - t0:.1f}s)", flush=True)
        raw_acc = np.mean([r["raw_correct"] for r in cls_results])
        pmi_acc = np.mean([r["pmi_correct"] for r in cls_results])
        print(f"[{model}] Classify done in {time.time() - t0:.1f}s: raw_acc={raw_acc:.3f}, pmi_acc={pmi_acc:.3f}", flush=True)

        # 2c. Label-Free Self-Incoherence (Section 4 of paper: generate pos/neg -> self-grade)
        incoh_results: dict[str, Any] = {}
        if run_incoherence:
            print(f"[{model}] Running Section-4 Self-Incoherence (31 concepts x pos/neg)...", flush=True)
            t0 = time.time()
            for c in concepts:
                dom = CANONICAL_DEFS[c][0]
                gen_pos = generate_chat(
                    base_url,
                    model,
                    f"Provide a short, concrete example that IS a valid instance of the {dom} concept '{c}'. Output only the example.",
                    max_tokens=110,
                    temperature=0.0,
                )
                gen_neg = generate_chat(
                    base_url,
                    model,
                    f"Provide a short, concrete example in {dom} that is superficially related to '{c}' but is NOT a valid instance of '{c}'. Output only the example.",
                    max_tokens=110,
                    temperature=0.0,
                )
                q_prompt = f"Is the provided {dom.lower()} example a true instance of the concept '{c}'?"
                j_pos = run_decision_yesno(base_url, model, gen_pos or "(empty)", q_prompt, debias="pmi")
                j_neg = run_decision_yesno(base_url, model, gen_neg or "(empty)", q_prompt, debias="pmi")

                def parse_judge(jr: dict[str, Any]) -> tuple[float, float, int, int]:
                    rl = jr.get("raw_logits") or jr.get("logits") or [0.0, 0.0]
                    pl = jr.get("debiased_logits") or rl
                    rm = float(rl[0] - rl[1])
                    pm = float(pl[0] - pl[1])
                    return rm, pm, (1 if rm > 0 else 0), (1 if pm > 0 else 0)

                rm_p, pm_p, rp_p, pp_p = parse_judge(j_pos)
                rm_n, pm_n, rp_n, pp_n = parse_judge(j_neg)
                # Coherent if pos judged 1 AND neg judged 0
                incoh_raw = 1.0 - 0.5 * ((1 if rp_p == 1 else 0) + (1 if rp_n == 0 else 0))
                incoh_pmi = 1.0 - 0.5 * ((1 if pp_p == 1 else 0) + (1 if pp_n == 0 else 0))
                incoh_results[c] = {
                    "gen_pos": gen_pos,
                    "gen_neg": gen_neg,
                    "pos_raw_margin": rm_p,
                    "pos_pmi_margin": pm_p,
                    "neg_raw_margin": rm_n,
                    "neg_pmi_margin": pm_n,
                    "pos_raw_pred": rp_p,
                    "pos_pmi_pred": pp_p,
                    "neg_raw_pred": rp_n,
                    "neg_pmi_pred": pp_n,
                    "incoherence_raw": float(incoh_raw),
                    "incoherence_pmi": float(incoh_pmi),
                    "self_margin_gap_pmi": float(pm_p - pm_n),
                }
            mean_incoh_raw = np.mean([v["incoherence_raw"] for v in incoh_results.values()])
            mean_incoh_pmi = np.mean([v["incoherence_pmi"] for v in incoh_results.values()])
            print(
                f"[{model}] Incoherence done in {time.time() - t0:.1f}s: raw={mean_incoh_raw:.3f}, pmi={mean_incoh_pmi:.3f}",
                flush=True,
            )

        payload = {
            "model": model,
            "layers": layers,
            "elapsed_sec": round(time.time() - t_model, 2),
            "definitions": def_results,
            "classify": cls_results,
            "incoherence": incoh_results,
        }
        beh_path.write_text(json.dumps(payload, indent=2))
        print(f"[{model}] Saved checkpoint -> {beh_path} (total {time.time() - t_model:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument(
        "--benchmark-dir",
        default="/home/m/.gemini/antigravity/brain/a92986cb-60d6-455e-85f6-e620513d0fa1/scratch/PotemkinBenchmark",
    )
    ap.add_argument("--out-dir", default="/home/m/Code/Autobrane/results/potemkin_mating")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["qwen4", "cascade", "muse", "nemochonk", "deepseek", "inkling", "choir"],
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--skip-incoherence", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = build_manifest(Path(args.benchmark_dir))
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Manifest ready: {len(manifest['concepts'])} concepts, "
        f"{len(manifest['cls_items'])} labeled instances, "
        f"{len(manifest['prompt_items'])} multi-role extraction prompts",
        flush=True,
    )

    for m in args.models:
        try:
            collect_for_model(
                args.base_url,
                m,
                manifest,
                out_dir,
                run_incoherence=not args.skip_incoherence,
                batch_size=args.batch_size,
                force=args.force,
            )
        except Exception as e:
            print(f"[ERROR] Model '{m}' failed: {e}", file=sys.stderr, flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
