#!/usr/bin/env python3
"""
Generate all 6 publication-grade SVG figures + offline JSON archive for the
MLTQ.github.io blog post "Macro-Breath Looping".

Reads exact measured values directly from:
  - /home/m/Code/Autobrane/results/inkling_loop_audit/audit_summary.json
  - /home/m/Code/Autobrane/results/inkling_loop_audit/macro_breath_ab.json
  - /home/m/Code/Autobrane/results/inkling_loop_audit/deep_breath_stress.json
  - /home/m/Code/Autobrane/results/inkling_loop_audit/real_bench_part1.json
  - /home/m/Code/Autobrane/results/inkling_loop_audit/real_bench_part2.json
  - /home/m/Code/Autobrane/results/inkling_loop_audit/pareto_telemetry_3x_15x.json

Outputs to:
  - /home/m/Code/MLTQ.github.io/static/media/macro-breath/*.svg
  - /home/m/Code/MLTQ.github.io/static/macro-breath/inkling-breath-data.json
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("/home/m/Code/Autobrane/results/inkling_loop_audit")
SITE_DIR = Path("/home/m/Code/MLTQ.github.io")
MEDIA_OUT = SITE_DIR / "static" / "media" / "macro-breath"
DATA_OUT = SITE_DIR / "static" / "macro-breath" / "inkling-breath-data.json"

SANS = "Liberation Sans,Arial,sans-serif"
MONO = "Liberation Mono,Space Mono,monospace"

# Exact MLTQ editorial palette
INK = "#182139"
MUT = "#495a70"
GRID = "#e5e8ef"
RULE = "#d5dce4"
PERI = "#4b409f"
PERI_SOFT = "#edeaf8"
TEAL = "#006c5d"
TEAL_SOFT = "#e2f3ee"
LIME = "#4d7c0f"
LIME_B = "#65a30d"
LIME_SOFT = "#edf7df"
AMBER = "#b45309"
AMBER_SOFT = "#fef3dc"
ROSE = "#be123c"
ROSE_SOFT = "#fde8ee"
SLATE = "#475569"
SLATE_SOFT = "#e9edf3"
PAPER = "#fafaf7"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def exact_mcnemar_p(g: int, l: int) -> float:
    n = g + l
    if n == 0:
        return 1.0
    k = min(g, l)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def svg_wrap(w: int, h: int, title: str, desc: str, body: list[str]) -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none" stroke-linejoin="round">',
        f"<title>{esc(title)}</title>",
        f"<desc>{esc(desc)}</desc>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        *body,
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def arrow_head(x: float, y: float, angle_deg: float, color: str, size: float = 8.0) -> str:
    rad = math.radians(angle_deg)
    back = rad + math.pi
    a1 = back + 0.42
    a2 = back - 0.42
    x1, y1 = x + size * math.cos(a1), y + size * math.sin(a1)
    x2, y2 = x + size * math.cos(a2), y + size * math.sin(a2)
    return f'<polygon points="{x:.1f},{y:.1f} {x1:.1f},{y1:.1f} {x2:.1f},{y2:.1f}" fill="{color}"/>'


# =============================================================================
# FIG 01: HERO BREATHING CYCLE (840 x 620)
# =============================================================================
def build_hero_breathing_cycle() -> str:
    w, h = 840, 620
    cx, cy = 414.0, 320.0
    R = 148.0

    def pt(deg: float, rad: float = R) -> tuple[float, float]:
        t = math.radians(deg)
        return cx + rad * math.cos(t), cy + rad * math.sin(t)

    a_b1 = -138.0   # B1_0 inhale anchor (upper-left)
    a_e2 = -58.7    # E[2] end of pass 2: EXACTLY 79.3 deg clockwise from B1_0!
    a_rot = -98.0   # Rotated u = Q_proc(E[2]): ~40.0 deg from B1_0 (cos=0.762)
    a_bnew = -124.0 # Halpern blend B1_new (beta=0.30 between B1_0 and u)
    a_p0_end = 152.0
    a_p1_end = 44.0

    def arc_path(d1: float, d2: float, rad: float, large: int = 0, sweep: int = 1) -> str:
        x1, y1 = pt(d1, rad)
        x2, y2 = pt(d2, rad)
        return f"M {x1:.1f},{y1:.1f} A {rad:.1f},{rad:.1f} 0 {large} {sweep} {x2:.1f},{y2:.1f}"

    b: list[str] = []
    # Top header
    b.append(f'<text x="24" y="30" fill="{MUT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.0">INKLING-2-MINI · PERIOD-3 PHASE GEOMETRY ON S<tspan font-size="9.5" dy="-4">2303</tspan></text>')
    b.append(f'<line x1="24" y1="44" x2="816" y2="44" stroke="{RULE}" stroke-width="1.3"/>')

    # Concentric sphere rings
    b.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R + 40:.1f}" fill="#fafaf7" stroke="#eceef4" stroke-width="1.2"/>')
    b.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="#ffffff" stroke="{RULE}" stroke-width="1.5" stroke-dasharray="5 5"/>')
    b.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="94" fill="#fafafd" stroke="#eceef4" stroke-width="1.0"/>')

    # Pink 79.3 deg twist sector
    x_b1, y_b1 = pt(a_b1, R)
    x_e2, y_e2 = pt(a_e2, R)
    x_b1_in, y_b1_in = pt(a_b1, 94)
    x_e2_in, y_e2_in = pt(a_e2, 94)
    b.append(
        f'<path d="M {cx:.1f},{cy:.1f} L {x_b1_in:.1f},{y_b1_in:.1f} '
        f'A 94,94 0 0 1 {x_e2_in:.1f},{y_e2_in:.1f} Z" fill="{ROSE_SOFT}" opacity="0.65"/>'
    )
    b.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_b1:.1f}" y2="{y_b1:.1f}" stroke="{PERI}" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.65"/>')
    b.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_e2:.1f}" y2="{y_e2:.1f}" stroke="{AMBER}" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.65"/>')

    # Angle arc at r = 82 + clean white pill for 79.3 deg so dashed lines don't cross text
    b.append(f'<path d="{arc_path(a_b1, a_e2, 82, 0, 1)}" stroke="{ROSE}" stroke-width="2.2"/>')
    b.append(f'<rect x="{cx - 56:.1f}" y="{cy - 68:.1f}" width="112" height="36" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="{ROSE}" stroke-width="0.9" stroke-opacity="0.4"/>')
    b.append(f'<text x="{cx:.1f}" y="{cy - 51:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="13" font-weight="700" text-anchor="middle">θ = 79.3°</text>')
    b.append(f'<text x="{cx:.1f}" y="{cy - 37:.1f}" fill="{MUT}" font-family="{MONO}" font-size="9.8" text-anchor="middle">cos = 0.185</text>')

    # Center label (cleanly in lower half of inner circle)
    b.append(f'<text x="{cx:.1f}" y="{cy + 16:.1f}" fill="{INK}" font-family="{SANS}" font-size="13.5" font-weight="700" text-anchor="middle">L6–L17 Looped Trunk</text>')
    b.append(f'<text x="{cx:.1f}" y="{cy + 34:.1f}" fill="{MUT}" font-family="{MONO}" font-size="10.8" text-anchor="middle">3-pass breath · H = 2,304</text>')
    b.append(f'<text x="{cx:.1f}" y="{cy + 50:.1f}" fill="{MUT}" font-family="{MONO}" font-size="10.8" text-anchor="middle">128E top-8 MoE</text>')

    # Three breath phase arcs (CCW around the bottom)
    b.append(f'<path d="{arc_path(a_b1, a_p0_end, R, 0, 0)}" stroke="{PERI}" stroke-width="5.2" stroke-linecap="round"/>')
    b.append(f'<path d="{arc_path(a_p0_end, a_p1_end, R, 0, 0)}" stroke="#6d5ec9" stroke-width="5.2" stroke-linecap="round"/>')
    b.append(f'<path d="{arc_path(a_p1_end, a_e2, R, 0, 0)}" stroke="{AMBER}" stroke-width="5.2" stroke-linecap="round"/>')

    for deg_arr, col in [(178.0, PERI), (96.0, "#6d5ec9"), (-8.0, AMBER)]:
        ax, ay = pt(deg_arr, R)
        tang = math.degrees(math.atan2(-math.cos(math.radians(deg_arr)), math.sin(math.radians(deg_arr))))
        b.append(arrow_head(ax, ay, tang, col, 9.0))

    # Naive continuation runaway arc curving cleanly right and slightly up-outward BELOW the pink box
    b.append(
        f'<path d="M {x_e2 + 9:.1f},{y_e2 - 1:.1f} '
        f'C {x_e2 + 62:.1f},{y_e2 - 16:.1f} {x_e2 + 124:.1f},{y_e2 + 12:.1f} {x_e2 + 178:.1f},{y_e2 + 62:.1f}" '
        f'stroke="{ROSE}" stroke-width="2.6" stroke-dasharray="6 4"/>'
    )
    b.append(arrow_head(x_e2 + 178, y_e2 + 62, 42, ROSE, 8.5))
    b.append(f'<text x="816" y="{y_e2 + 80:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="end">Off-manifold drift (P=4…15)</text>')

    # Naive callout box (upper right, completely clear of the arc)
    b.append(f'<rect x="614" y="64" width="204" height="106" rx="4" fill="{ROSE_SOFT}" stroke="{ROSE}" stroke-width="1.4"/>')
    b.append(f'<text x="626" y="84" fill="{ROSE}" font-family="{MONO}" font-size="11" font-weight="700">NAIVE LOOP (P = 4…15)</text>')
    b.append(f'<text x="626" y="104" fill="{INK}" font-family="{SANS}" font-size="12.2">Continues past E[2] without</text>')
    b.append(f'<text x="626" y="120" fill="{INK}" font-family="{SANS}" font-size="12.2">resetting B1 or TQ4 anchors</text>')
    b.append(f'<text x="626" y="142" fill="{ROSE}" font-family="{MONO}" font-size="11.2" font-weight="700">Mid-breath drift: 0.53</text>')
    b.append(f'<text x="626" y="158" fill="{ROSE}" font-family="{MONO}" font-size="11.2" font-weight="700">9× generation: 5 / 18</text>')

    # Procrustes Bridge return arc OVER top (R_br = R + 28 = 176 -> top at y = 320 - 176 = 144, well below box ending at y = 104!)
    R_br = R + 28.0
    x_e2_o, y_e2_o = pt(a_e2, R_br)
    x_rot_o, y_rot_o = pt(a_rot, R_br)
    x_bnew, y_bnew = pt(a_bnew, R)
    x_rot, y_rot = pt(a_rot, R)

    b.append(f'<path d="M {x_e2:.1f},{y_e2:.1f} L {x_e2_o:.1f},{y_e2_o:.1f}" stroke="{TEAL}" stroke-width="2.4"/>')
    b.append(f'<path d="{arc_path(a_e2, a_rot, R_br, 0, 0)}" stroke="{TEAL}" stroke-width="3.6"/>')
    b.append(f'<path d="M {x_rot_o:.1f},{y_rot_o:.1f} L {x_rot:.1f},{y_rot:.1f}" stroke="{TEAL}" stroke-width="2.4"/>')
    b.append(arrow_head(x_rot, y_rot, a_rot + 180, TEAL, 8.2))

    # Halpern spherical blend arc
    b.append(f'<path d="{arc_path(a_rot, a_bnew, R, 0, 0)}" stroke="{LIME_B}" stroke-width="5.0" stroke-linecap="round"/>')
    b.append(f'<path d="{arc_path(a_b1, a_bnew, R, 0, 1)}" stroke="{PERI}" stroke-width="3.0" stroke-dasharray="3 3"/>')

    # Procrustes top label box (y = 58..104, clean gap above arc at y = 144!)
    b.append(f'<rect x="246" y="58" width="332" height="46" rx="4" fill="{TEAL_SOFT}" stroke="{TEAL}" stroke-width="1.5"/>')
    b.append(f'<text x="412" y="77" fill="{TEAL}" font-family="{MONO}" font-size="11.5" font-weight="700" text-anchor="middle">RANK-256 PROCRUSTES BRIDGE  Q_proc</text>')
    b.append(f'<text x="412" y="95" fill="{INK}" font-family="{SANS}" font-size="12" text-anchor="middle">Rotates E[2] → B1 frame · cos: 0.185 → 0.762</text>')
    # Subtle leader line down from Procrustes box to top of teal arc
    xm_br, ym_br = pt(-78.0, R_br)
    b.append(f'<line x1="444" y1="104" x2="{xm_br:.1f}" y2="{ym_br - 4:.1f}" stroke="{TEAL}" stroke-width="1.3" stroke-dasharray="3 3"/>')

    # Halpern Anchor callout box (upper left, x = 20..226, y = 78..176 — completely clear of B1_0 and B1_new!)
    b.append(f'<rect x="20" y="78" width="206" height="98" rx="4" fill="{LIME_SOFT}" stroke="{LIME}" stroke-width="1.4"/>')
    b.append(f'<text x="32" y="98" fill="{LIME}" font-family="{MONO}" font-size="10.8" font-weight="700">HALPERN RE-ENTRY (β=0.30)</text>')
    b.append(f'<text x="32" y="118" fill="{INK}" font-family="{MONO}" font-size="11.2">B1_new = ‖B1₀‖·norm(</text>')
    b.append(f'<text x="32" y="135" fill="{INK}" font-family="{MONO}" font-size="11.2">  0.70·B̂1₀ + 0.30·û)</text>')
    b.append(f'<text x="32" y="159" fill="{LIME}" font-family="{SANS}" font-size="11.8" font-weight="700">Anchors prompt · contracts 5×</text>')
    b.append(f'<path d="M 226,132 Q 290,132 {x_bnew - 5:.1f},{y_bnew - 9:.1f}" stroke="{LIME}" stroke-width="1.5" stroke-dasharray="3 3"/>')

    # Nodes on the ring with zero-overlap label placements
    x_e0, y_e0 = pt(a_p0_end, R)
    x_e1, y_e1 = pt(a_p1_end, R)
    nodes = [
        (x_b1, y_b1, 9.5, PERI, "B1₀", "Prompt anchor (L6p0)", -16, 12, "end"),
        (x_bnew, y_bnew, 8.2, LIME_B, "B1_new", "Breath 1 entry", -14, -4, "end"),
        (x_rot, y_rot, 7.2, TEAL, "û", "Aligned E[2]", 10, 14, "start"),
        (x_e2, y_e2, 9.5, AMBER, "E[2]", "Exhale (L17p2)", 16, -24, "start"),
        (x_e0, y_e0, 8.0, PERI, "E[0]", "After p0 (TQ4 anchor)", -14, 10, "end"),
        (x_e1, y_e1, 8.0, "#6d5ec9", "E[1]", "After p1 (LD2 delta)", 14, 14, "start"),
    ]
    for nx, ny, nr, col, lbl, sub, dx, dy, anc in nodes:
        b.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{nr}" fill="{col}" stroke="#ffffff" stroke-width="2.4"/>')
        b.append(f'<text x="{nx + dx:.1f}" y="{ny + dy:.1f}" fill="{INK}" font-family="{MONO}" font-size="12.5" font-weight="700" text-anchor="{anc}">{esc(lbl)}</text>')
        b.append(f'<text x="{nx + dx:.1f}" y="{ny + dy + 14:.1f}" fill="{MUT}" font-family="{SANS}" font-size="11.2" text-anchor="{anc}">{esc(sub)}</text>')

    # Phase captions
    b.append(f'<text x="202" y="324" fill="{PERI}" font-family="{MONO}" font-size="11.2" font-weight="700" text-anchor="end">PHASE 0 · INHALE</text>')
    b.append(f'<text x="202" y="339" fill="{MUT}" font-family="{SANS}" font-size="11.2" text-anchor="end">Un-gated + fresh TQ4</text>')
    b.append(f'<text x="{cx:.1f}" y="494" fill="#594ab8" font-family="{MONO}" font-size="11.2" font-weight="700" text-anchor="middle">PHASE 1 · REFINE (p1 msgs + LD2)</text>')
    b.append(f'<text x="612" y="344" fill="{AMBER}" font-family="{MONO}" font-size="11.2" font-weight="700" text-anchor="start">PHASE 2 · EXHALE</text>')
    b.append(f'<text x="612" y="359" fill="{MUT}" font-family="{SANS}" font-size="11.2" text-anchor="start">Final msgs → E[2]</text>')

    # Bottom 3 metric pills
    pills = [
        (24, 526, 250, PERI_SOFT, PERI, "ZERO-TRAINING CALIBRATION", "6,793 train tokens · 10 s on 4090"),
        (294, 526, 252, TEAL_SOFT, TEAL, "NEW 6× ZERO-COT PEAK", "+5.94 pp MMLU-Hard (p = 0.0013)"),
        (566, 526, 250, LIME_SOFT, LIME, "12× GENERATIVE SWEEP", "30/30 GSM8K · 9/9 32K needles"),
    ]
    for px, py, pw, bg, bd, head, txt in pills:
        b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="70" rx="4" fill="{bg}" stroke="{bd}" stroke-width="1.3"/>')
        b.append(f'<text x="{px + 12}" y="{py + 24}" fill="{bd}" font-family="{MONO}" font-size="10.6" font-weight="700">{esc(head)}</text>')
        b.append(f'<text x="{px + 12}" y="{py + 48}" fill="{INK}" font-family="{SANS}" font-size="13" font-weight="700">{esc(txt)}</text>')

    return svg_wrap(
        w, h,
        "Inkling-2-Mini period-3 breathing cycle and Macro-Breath Procrustes re-entry geometry",
        "Schematic hypersphere diagram showing Inkling-2-Mini's 3-pass loop (inhale p0, refine p1, exhale p2), the 79.3 degree phase twist between E[2] and B1_0, naive runaway drift, and the rank-256 Procrustes plus Halpern spherical bridge restoring alignment.",
        b,
    )


# =============================================================================
# FIG 02: ARCHITECTURE DIAGRAM (1000 x 568)
# =============================================================================
def build_architecture_diagram() -> str:
    w, h = 1000, 568
    b: list[str] = []

    b.append(f'<text x="22" y="28" fill="{MUT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.0">INKLING-2-MINI ARCHITECTURE · NAIVE EXTRAPOLATION VS. MACRO-BREATH ENGINE</text>')
    b.append(f'<line x1="22" y1="40" x2="978" y2="40" stroke="{RULE}" stroke-width="1.3"/>')

    def box(x: float, y: float, bw: float, bh: float, bg: str, bd: str, l1: str, l2: str = "", l3: str = "", title_col: str | None = None):
        b.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="4" fill="{bg}" stroke="{bd}" stroke-width="1.5"/>')
        tc = title_col or bd
        if l3:
            b.append(f'<text x="{x + bw/2:.1f}" y="{y + 22:.1f}" fill="{tc}" font-family="{MONO}" font-size="11" font-weight="700" text-anchor="middle">{esc(l1)}</text>')
            b.append(f'<text x="{x + bw/2:.1f}" y="{y + 42:.1f}" fill="{INK}" font-family="{SANS}" font-size="12" font-weight="600" text-anchor="middle">{esc(l2)}</text>')
            b.append(f'<text x="{x + bw/2:.1f}" y="{y + 60:.1f}" fill="{MUT}" font-family="{MONO}" font-size="10.0" text-anchor="middle">{esc(l3)}</text>')
        elif l2:
            b.append(f'<text x="{x + bw/2:.1f}" y="{y + 24:.1f}" fill="{tc}" font-family="{MONO}" font-size="11" font-weight="700" text-anchor="middle">{esc(l1)}</text>')
            b.append(f'<text x="{x + bw/2:.1f}" y="{y + 44:.1f}" fill="{INK}" font-family="{SANS}" font-size="12" text-anchor="middle">{esc(l2)}</text>')
        else:
            b.append(f'<text x="{x + bw/2:.1f}" y="{y + bh/2 + 4:.1f}" fill="{tc}" font-family="{MONO}" font-size="11.5" font-weight="700" text-anchor="middle">{esc(l1)}</text>')

    def h_arr(x1: float, x2: float, y: float, col: str = INK, dashed: bool = False):
        ds = ' stroke-dasharray="4 3"' if dashed else ""
        b.append(f'<line x1="{x1}" y1="{y}" x2="{x2 - 6}" y2="{y}" stroke="{col}" stroke-width="1.8"{ds}/>')
        b.append(arrow_head(x2, y, 0, col, 7.5))

    # ---------------- TIER A: NAIVE CONTINUATION (top) ----------------
    b.append(f'<rect x="22" y="54" width="956" height="152" rx="5" fill="#fdf6f8" stroke="{ROSE}" stroke-width="1.3" stroke-dasharray="5 3"/>')
    b.append(f'<text x="38" y="75" fill="{ROSE}" font-family="{MONO}" font-size="11.5" font-weight="700">A · NAIVE PASS EXTRAPOLATION (P = 9, breath_len = 0)  —  DRIFTS OFF-MANIFOLD</text>')

    yA = 92
    box(38, yA, 118, 74, SLATE_SOFT, SLATE, "L0–L5 PRELUDE", "6 layers · 1×", "L5 TQ4 → B1")
    h_arr(156, 184, yA + 37)
    box(184, yA, 136, 74, PERI_SOFT, PERI, "PASS p0 (TRAINED)", "L6–L17 un-gated", "Mints TQ4 anchor")
    h_arr(320, 348, yA + 37)
    box(348, yA, 140, 74, PERI_SOFT, PERI, "PASSES p1–p2", "L6–L17 msgs", "2-bit LD2 deltas")
    h_arr(488, 520, yA + 37, ROSE, dashed=True)
    box(520, yA, 224, 74, ROSE_SOFT, ROSE, "UNSEEN PASSES p3…p8", "Reuses stale B1 & stale p0 TQ4", "79.3° phase error accumulates")
    h_arr(744, 774, yA + 37, ROSE)
    box(774, yA, 186, 74, "#ffffff", ROSE, "L18–L23 CODA → 200K", "9× gen: 5/18 (28%)", "cos_dist spikes 0.53")

    b.append(f'<text x="38" y="191" fill="{ROSE}" font-family="{SANS}" font-size="12" font-weight="600">✗ Every extra pass stretches one breath further out of distribution; LD2 residuals quantize against an increasingly wrong p0 anchor.</text>')

    # ---------------- TIER B: MACRO-BREATH ARCHITECTURE (bottom) ----------------
    b.append(f'<rect x="22" y="224" width="956" height="326" rx="5" fill="#fafafd" stroke="{PERI}" stroke-width="1.5"/>')
    b.append(f'<text x="38" y="246" fill="{PERI}" font-family="{MONO}" font-size="11.5" font-weight="700">B · MACRO-BREATH ARCHITECTURE (P = k × 3, breath_len = 3, MAX_PASSES = 18)  —  CUDA-GRAPH SAFE</text>')

    yB = 292
    box(38, yB, 118, 90, SLATE_SOFT, SLATE, "L0–L5 PRELUDE", "6 layers · 1×", "Saves B0 & B1₀")
    h_arr(156, 184, yB + 45, PERI)
    box(184, yB, 186, 90, PERI_SOFT, PERI, "BREATH 0 (p0, p1, p2)", "p0 un-gated → p1, p2 msgs", "Fresh TQ4 + 2×LD2 → E[2]")
    h_arr(370, 404, yB + 45, TEAL)

    # Fused CUDA Bridge Kernel
    b.append(f'<rect x="404" y="{yB - 12}" width="210" height="114" rx="5" fill="{TEAL_SOFT}" stroke="{TEAL}" stroke-width="2.2"/>')
    b.append(f'<text x="509" y="{yB + 7}" fill="{TEAL}" font-family="{MONO}" font-size="11" font-weight="700" text-anchor="middle">apply_breath_bridge_f32</text>')
    b.append(f'<text x="509" y="{yB + 25}" fill="{INK}" font-family="{SANS}" font-size="12.5" font-weight="700" text-anchor="middle">Rank-256 Procrustes</text>')
    b.append(f'<text x="509" y="{yB + 41}" fill="{INK}" font-family="{SANS}" font-size="12.5" font-weight="700" text-anchor="middle">+ Halpern Anchor</text>')
    b.append(f'<line x1="418" y1="{yB + 49}" x2="600" y2="{yB + 49}" stroke="{TEAL}" stroke-width="0.9" opacity="0.4"/>')
    b.append(f'<text x="509" y="{yB + 65}" fill="{INK}" font-family="{MONO}" font-size="10.0" text-anchor="middle">B1 ← ‖B1₀‖·norm((1−β)B̂1₀+βû)</text>')
    b.append(f'<text x="509" y="{yB + 81}" fill="{TEAL}" font-family="{MONO}" font-size="10.0" font-weight="700" text-anchor="middle">&lt;20 µs · fixed VRAM buffers</text>')
    b.append(f'<text x="509" y="{yB + 95}" fill="{TEAL}" font-family="{MONO}" font-size="10.0" font-weight="700" text-anchor="middle">zero CUDA graph re-capture</text>')

    h_arr(614, 646, yB + 45, TEAL)
    box(646, yB, 174, 90, LIME_SOFT, LIME, "BREATH 1…k−1 (×3)", "Resets local_p = 0, 1, 2", "Fresh TQ4 + 2×LD2 each")
    h_arr(820, 846, yB + 45, LIME)
    box(846, yB, 116, 90, SLATE_SOFT, SLATE, "L18–L23 CODA", "6 layers · 1×", "200,058 logits")

    # Saved B1_0 skip rail at y = 266 (cleanly below header at y = 246!)
    b.append(f'<path d="M 97,{yB} L 97,266 L 509,266 L 509,{yB - 12}" stroke="{PERI}" stroke-width="2.0" stroke-dasharray="5 3"/>')
    b.append(arrow_head(509, yB - 12, 90, PERI, 7.5))
    b.append(f'<rect x="196" y="257" width="222" height="17" fill="#fafafd"/>')
    b.append(f'<text x="307" y="270" fill="{PERI}" font-family="{MONO}" font-size="10.5" font-weight="700" text-anchor="middle">Saved B1₀ anchor (Buffers::B1_0)</text>')

    # Feedback repeat loop from Breath 1..k-1 back to Bridge
    b.append(f'<path d="M 733,{yB + 90} L 733,{yB + 114} L 509,{yB + 114} L 509,{yB + 102}" stroke="{LIME}" stroke-width="1.8" stroke-dasharray="4 3"/>')
    b.append(arrow_head(509, yB + 102, -90, LIME, 7.0))
    b.append(f'<text x="621" y="{yB + 127}" fill="{LIME}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="middle">Repeat for k = 2, 3, 4, 5 breaths (6×…15×)</text>')

    # B0 residual skip rail
    b.append(f'<path d="M 97,{yB + 90} L 97,430 L 904,430 L 904,{yB + 90}" stroke="{SLATE}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    b.append(arrow_head(904, yB + 90, -90, SLATE, 7.0))
    b.append(f'<rect x="218" y="421" width="234" height="17" fill="#fafafd"/>')
    b.append(f'<text x="335" y="433" fill="{SLATE}" font-family="{MONO}" font-size="10.2" text-anchor="middle">B0 skip landmark → Coda (L18–L23)</text>')

    # LoopDelta-TQ KV Cache Band
    yKV = 452
    b.append(f'<rect x="38" y="{yKV}" width="924" height="82" rx="4" fill="{AMBER_SOFT}" stroke="{AMBER}" stroke-width="1.3"/>')
    b.append(f'<text x="52" y="{yKV + 21}" fill="{AMBER}" font-family="{MONO}" font-size="11" font-weight="700">LOOPDELTA-TQ KV CACHE LAYOUT (128K MAX_CTX · RTX 4090)</text>')

    segs = [
        (52, 82, SLATE_SOFT, SLATE, "L5 · TQ4", "528 B/t"),
        (142, 184, PERI_SOFT, PERI, "Breath 0 · L11, L17", "2×TQ4 + 4×LD2"),
        (334, 184, TEAL_SOFT, TEAL, "Breath 1 · L11, L17", "Fresh 2×TQ4 + 4×LD2"),
        (526, 184, LIME_SOFT, LIME, "Breath k−1 · L11, L17", "Fresh 2×TQ4 + 4×LD2"),
        (718, 86, SLATE_SOFT, SLATE, "L23 · TQ4", "528 B/t"),
    ]
    for sx, sw, sbg, sbd, sl1, sl2 in segs:
        b.append(f'<rect x="{sx}" y="{yKV + 31}" width="{sw}" height="40" rx="3" fill="{sbg}" stroke="{sbd}" stroke-width="1.2"/>')
        b.append(f'<text x="{sx + sw/2:.1f}" y="{yKV + 48}" fill="{INK}" font-family="{MONO}" font-size="10.0" font-weight="700" text-anchor="middle">{esc(sl1)}</text>')
        b.append(f'<text x="{sx + sw/2:.1f}" y="{yKV + 63}" fill="{MUT}" font-family="{MONO}" font-size="9.4" text-anchor="middle">{esc(sl2)}</text>')

    b.append(f'<text x="818" y="{yKV + 46}" fill="{INK}" font-family="{MONO}" font-size="10.4" font-weight="700">VRAM Overhead</text>')
    b.append(f'<text x="818" y="{yKV + 61}" fill="{AMBER}" font-family="{MONO}" font-size="10.4" font-weight="700">6×: +0.80 GiB</text>')
    b.append(f'<text x="818" y="{yKV + 75}" fill="{AMBER}" font-family="{MONO}" font-size="10.4" font-weight="700">12×: +2.36 GiB</text>')

    return svg_wrap(
        w, h,
        "Inkling-2-Mini Macro-Breath architecture versus naive pass extrapolation",
        "Two-tier architecture diagram comparing naive 9-pass extrapolation against the CUDA-graph-safe Macro-Breath engine with per-breath TQ4 KV anchor resets and fused apply_breath_bridge_f32 Procrustes re-entry.",
        b,
    )


# =============================================================================
# FIG 03: INFORMATION FLOW & SUBSPACE TRANSPORT (1000 x 506)
# =============================================================================
def build_information_flow_diagram() -> str:
    w, h = 1000, 506
    b: list[str] = []

    b.append(f'<text x="22" y="28" fill="{MUT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.0">INFORMATION FLOW AT A BREATH BOUNDARY · THREE INTERACTING REPRESENTATION SPACES</text>')
    b.append(f'<line x1="22" y1="40" x2="978" y2="40" stroke="{RULE}" stroke-width="1.3"/>')

    def h_arr(x1: float, x2: float, y: float, col: str = INK, dashed: bool = False):
        ds = ' stroke-dasharray="4 3"' if dashed else ""
        b.append(f'<line x1="{x1}" y1="{y}" x2="{x2 - 6}" y2="{y}" stroke="{col}" stroke-width="1.9"{ds}/>')
        b.append(arrow_head(x2, y, 0, col, 7.5))

    # Column 1: 3 incoming spaces
    b.append(f'<rect x="22" y="64" width="194" height="108" rx="4" fill="{PERI_SOFT}" stroke="{PERI}" stroke-width="1.6"/>')
    b.append(f'<text x="34" y="85" fill="{PERI}" font-family="{MONO}" font-size="10.8" font-weight="700">SPACE 1 · PROMPT ANCHOR</text>')
    b.append(f'<text x="34" y="108" fill="{INK}" font-family="{SANS}" font-size="15" font-weight="700">B1₀ ∈ ℝ<tspan font-size="10.5" dy="-5">2304</tspan></text>')
    b.append(f'<text x="34" y="128" fill="{INK}" font-family="{SANS}" font-size="12">Saved once at L6p0.</text>')
    b.append(f'<text x="34" y="145" fill="{INK}" font-family="{SANS}" font-size="12">Carries verbatim tokens,</text>')
    b.append(f'<text x="34" y="162" fill="{PERI}" font-family="{MONO}" font-size="10.6" font-weight="700">UUIDs, syntax (70% wt)</text>')

    b.append(f'<rect x="22" y="208" width="194" height="118" rx="4" fill="{TEAL_SOFT}" stroke="{TEAL}" stroke-width="1.6"/>')
    b.append(f'<text x="34" y="229" fill="{TEAL}" font-family="{MONO}" font-size="10.8" font-weight="700">SPACE 2 · BREATH EXHALE</text>')
    b.append(f'<text x="34" y="252" fill="{INK}" font-family="{SANS}" font-size="15" font-weight="700">E[p−1] ∈ ℝ<tspan font-size="10.5" dy="-5">2304</tspan></text>')
    b.append(f'<text x="34" y="272" fill="{INK}" font-family="{SANS}" font-size="12">Completed L17p2 state.</text>')
    b.append(f'<text x="34" y="289" fill="{INK}" font-family="{SANS}" font-size="12">Holds 3-pass inference,</text>')
    b.append(f'<text x="34" y="306" fill="{ROSE}" font-family="{MONO}" font-size="10.6" font-weight="700">twisted 79.3° vs B1₀</text>')

    b.append(f'<rect x="22" y="366" width="194" height="114" rx="4" fill="{AMBER_SOFT}" stroke="{AMBER}" stroke-width="1.6"/>')
    b.append(f'<text x="34" y="387" fill="{AMBER}" font-family="{MONO}" font-size="10.8" font-weight="700">SPACE 3 · KV MEMORY</text>')
    b.append(f'<text x="34" y="408" fill="{INK}" font-family="{SANS}" font-size="15" font-weight="700">LoopDelta-TQ</text>')
    b.append(f'<text x="34" y="428" fill="{INK}" font-family="{SANS}" font-size="12">Prior breath K,V stay</text>')
    b.append(f'<text x="34" y="445" fill="{INK}" font-family="{SANS}" font-size="12">sealed; new breath gets</text>')
    b.append(f'<text x="34" y="462" fill="{AMBER}" font-family="{MONO}" font-size="10.6" font-weight="700">fresh 4-bit TQ4 anchors</text>')

    # Center Kernel Box
    b.append(f'<rect x="242" y="56" width="520" height="338" rx="6" fill="#fafafd" stroke="{TEAL}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    b.append(f'<text x="256" y="76" fill="{TEAL}" font-family="{MONO}" font-size="11" font-weight="700">INSIDE FUSED CUDA KERNEL: apply_breath_bridge_f32 (256 threads / token)</text>')

    # Stage 1
    b.append(f'<rect x="256" y="220" width="124" height="94" rx="4" fill="#ffffff" stroke="{INK}" stroke-width="1.5"/>')
    b.append(f'<text x="318" y="240" fill="{MUT}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="middle">01 · NORMALIZE</text>')
    b.append(f'<text x="318" y="260" fill="{INK}" font-family="{MONO}" font-size="11.5" font-weight="700" text-anchor="middle">x_c = Ê − μ_E</text>')
    b.append(f'<text x="318" y="280" fill="{MUT}" font-family="{SANS}" font-size="11.2" text-anchor="middle">Removes scale</text>')
    b.append(f'<text x="318" y="296" fill="{MUT}" font-family="{SANS}" font-size="11.2" text-anchor="middle">&amp; mean shift</text>')

    h_arr(216, 256, 267, TEAL)

    # Fork
    b.append(f'<path d="M 380,250 L 398,250 L 398,172 L 414,172" stroke="{TEAL}" stroke-width="2.0"/>')
    b.append(arrow_head(418, 172, 0, TEAL, 7.5))
    b.append(f'<path d="M 380,284 L 398,284 L 398,320 L 414,320" stroke="{ROSE}" stroke-width="2.0" stroke-dasharray="4 3"/>')
    b.append(arrow_head(418, 320, 0, ROSE, 7.5))

    # Top Fork: 256D Procrustes (starts at y = 118, clean gap below B1_0 rail at y = 94!)
    b.append(f'<rect x="418" y="118" width="174" height="112" rx="4" fill="{TEAL_SOFT}" stroke="{TEAL}" stroke-width="1.8"/>')
    b.append(f'<text x="430" y="138" fill="{TEAL}" font-family="{MONO}" font-size="10.2" font-weight="700">02A · 256D SUBSPACE V</text>')
    b.append(f'<text x="430" y="158" fill="{INK}" font-family="{MONO}" font-size="11.2" font-weight="700">z = A x_c  (ℝ<tspan font-size="8.5" dy="-4">256</tspan><tspan dy="4">)</tspan></text>')
    b.append(f'<text x="430" y="176" fill="{INK}" font-family="{MONO}" font-size="11.2" font-weight="700">r = B_T z + μ_B</text>')
    b.append(f'<text x="430" y="197" fill="{TEAL}" font-family="{SANS}" font-size="11.5" font-weight="700">Orthogonal Procrustes</text>')
    b.append(f'<text x="430" y="214" fill="{TEAL}" font-family="{MONO}" font-size="10.4" font-weight="700">cos: 0.185 → 0.762 ✓</text>')

    # Bottom Fork: 2048D Orthogonal Complement
    b.append(f'<rect x="418" y="270" width="174" height="106" rx="4" fill="{ROSE_SOFT}" stroke="{ROSE}" stroke-width="1.5"/>')
    b.append(f'<text x="430" y="290" fill="{ROSE}" font-family="{MONO}" font-size="10.2" font-weight="700">02B · 2048D COMPLEMENT</text>')
    b.append(f'<text x="430" y="310" fill="{INK}" font-family="{MONO}" font-size="11.2" font-weight="700">+ α_id · P_⊥ x_c</text>')
    b.append(f'<text x="430" y="330" fill="{LIME}" font-family="{MONO}" font-size="10.4" font-weight="700">α = 0.0: BLOCKED ✓</text>')
    b.append(f'<text x="430" y="347" fill="{ROSE}" font-family="{SANS}" font-size="11.2">α = 1.0 leaks 80° noise</text>')
    b.append(f'<text x="430" y="363" fill="{ROSE}" font-family="{MONO}" font-size="10.2" font-weight="700">(MMLU −7.5 pp @ 12×)</text>')

    # Merge into Stage 3
    b.append(f'<path d="M 592,172 L 610,172 L 610,214 L 620,214" stroke="{TEAL}" stroke-width="2.0"/>')
    b.append(arrow_head(624, 214, 0, TEAL, 7.5))
    b.append(f'<path d="M 592,320 L 610,320 L 610,256 L 620,256" stroke="{ROSE}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    b.append(arrow_head(624, 256, 0, ROSE, 6.5))

    # B1_0 top highway at y = 94 (completely clear of 02A at y = 118!)
    b.append(f'<path d="M 216,94 L 687,94 L 687,162" stroke="{PERI}" stroke-width="2.2"/>')
    b.append(arrow_head(687, 166, 90, PERI, 8.0))
    b.append(f'<rect x="272" y="84" width="244" height="19" fill="#fafafd"/>')
    b.append(f'<text x="394" y="98" fill="{PERI}" font-family="{MONO}" font-size="10.6" font-weight="700" text-anchor="middle">B̂1₀ · weight (1 − β_eff) = 0.70</text>')

    # Stage 3 box
    b.append(f'<rect x="624" y="166" width="126" height="138" rx="4" fill="{LIME_SOFT}" stroke="{LIME}" stroke-width="1.8"/>')
    b.append(f'<text x="687" y="186" fill="{LIME}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="middle">03 · HALPERN</text>')
    b.append(f'<text x="687" y="206" fill="{INK}" font-family="{SANS}" font-size="12.5" font-weight="700" text-anchor="middle">Spherical Blend</text>')
    b.append(f'<text x="687" y="224" fill="{INK}" font-family="{MONO}" font-size="10.2" text-anchor="middle">(1−β)B̂1₀ + βû</text>')
    b.append(f'<text x="687" y="242" fill="{INK}" font-family="{MONO}" font-size="10.2" text-anchor="middle">RMS → ‖B1₀‖</text>')
    b.append(f'<line x1="636" y1="254" x2="738" y2="254" stroke="{LIME}" stroke-width="0.9" opacity="0.4"/>')
    b.append(f'<text x="687" y="270" fill="{MUT}" font-family="{MONO}" font-size="9.6" text-anchor="middle">opt. sigmoid gate:</text>')
    b.append(f'<text x="687" y="285" fill="{MUT}" font-family="{MONO}" font-size="9.6" text-anchor="middle">β_eff = β·σ(wᵀx_c+b)</text>')
    b.append(f'<text x="687" y="298" fill="{LIME}" font-family="{MONO}" font-size="9.5" font-weight="700" text-anchor="middle">β=0 → exact identity</text>')

    # Column 3: Downstream consumers
    h_arr(750, 788, 222, LIME)

    b.append(f'<rect x="788" y="92" width="190" height="174" rx="4" fill="#ffffff" stroke="{PERI}" stroke-width="1.8"/>')
    b.append(f'<text x="800" y="114" fill="{PERI}" font-family="{MONO}" font-size="10.8" font-weight="700">NEXT BREATH ENTRY</text>')
    b.append(f'<text x="800" y="136" fill="{INK}" font-family="{SANS}" font-size="15" font-weight="700">B1_new → L6p0</text>')
    b.append(f'<line x1="800" y1="146" x2="964" y2="146" stroke="{RULE}" stroke-width="1"/>')
    b.append(f'<text x="800" y="166" fill="{INK}" font-family="{SANS}" font-size="12">• 70% verbatim prompt</text>')
    b.append(f'<text x="800" y="183" fill="{PERI}" font-family="{MONO}" font-size="10.5" font-weight="700">  → 9/9 32K UUID needles</text>')
    b.append(f'<text x="800" y="204" fill="{INK}" font-family="{SANS}" font-size="12">• 30% aligned reasoning</text>')
    b.append(f'<text x="800" y="221" fill="{TEAL}" font-family="{MONO}" font-size="10.5" font-weight="700">  → +12.5 pp Formal Logic</text>')
    b.append(f'<text x="800" y="238" fill="{TEAL}" font-family="{MONO}" font-size="10.5" font-weight="700">  → 30/30 GSM8K (−33 tok)</text>')
    b.append(f'<text x="800" y="256" fill="{MUT}" font-family="{SANS}" font-size="11">Norm-matched to L6 weights</text>')

    b.append(f'<rect x="788" y="306" width="190" height="174" rx="4" fill="{AMBER_SOFT}" stroke="{AMBER}" stroke-width="1.6"/>')
    b.append(f'<text x="800" y="328" fill="{AMBER}" font-family="{MONO}" font-size="10.8" font-weight="700">KV SPACE FEEDBACK</text>')
    b.append(f'<text x="800" y="350" fill="{INK}" font-family="{SANS}" font-size="14.5" font-weight="700">Fresh TQ4 Anchors</text>')
    b.append(f'<line x1="800" y1="360" x2="964" y2="360" stroke="{AMBER}" stroke-width="0.9" opacity="0.35"/>')
    b.append(f'<text x="800" y="380" fill="{INK}" font-family="{SANS}" font-size="12">L11 &amp; L17 write refined</text>')
    b.append(f'<text x="800" y="397" fill="{INK}" font-family="{SANS}" font-size="12">keys &amp; values for this</text>')
    b.append(f'<text x="800" y="414" fill="{INK}" font-family="{SANS}" font-size="12">breath into KV space.</text>')
    b.append(f'<text x="800" y="437" fill="{AMBER}" font-family="{MONO}" font-size="10.5" font-weight="700">Later tokens attend to</text>')
    b.append(f'<text x="800" y="453" fill="{AMBER}" font-family="{MONO}" font-size="10.5" font-weight="700">deeper-reasoned history</text>')
    b.append(f'<text x="800" y="469" fill="{MUT}" font-family="{MONO}" font-size="10">8/8 4-hop JSON @ 8K–24K</text>')

    b.append(f'<line x1="883" y1="266" x2="883" y2="300" stroke="{AMBER}" stroke-width="2.0"/>')
    b.append(arrow_head(883, 306, 90, AMBER, 7.5))
    b.append(f'<path d="M 216,430 L 780,430" stroke="{AMBER}" stroke-width="1.8" stroke-dasharray="5 3"/>')
    b.append(arrow_head(788, 430, 0, AMBER, 7.5))
    b.append(f'<rect x="372" y="419" width="272" height="20" fill="#ffffff"/>')
    b.append(f'<text x="508" y="433" fill="{AMBER}" font-family="{MONO}" font-size="10.5" font-weight="700" text-anchor="middle">Causal self-attention across 48K context</text>')

    return svg_wrap(
        w, h,
        "Information flow across prompt anchor, Procrustes bridge, and LoopDelta-TQ KV memory",
        "Detailed information flow diagram showing how B1_0, E[p-1], and LoopDelta-TQ KV caches interact inside apply_breath_bridge_f32, contrasting the aligned 256D Procrustes subspace against the blocked 2048D orthogonal complement.",
        b,
    )


# =============================================================================
# FIG 04: PERIOD-3 RESONANCE & BANACH CONTRACTION (1000 x 460)
# =============================================================================
def build_period3_and_contraction(audit: dict[str, Any], ab: dict[str, Any], deep: dict[str, Any]) -> str:
    w, h = 1000, 460
    b: list[str] = []

    b.append(f'<text x="22" y="28" fill="{MUT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.0">EVIDENCE · PERIOD-3 BREATHING RESONANCE, NULL CONTROLS &amp; BANACH CONTRACTION</text>')
    b.append(f'<line x1="22" y1="40" x2="978" y2="40" stroke="{RULE}" stroke-width="1.3"/>')

    # ---------------- PANEL A (LEFT) ----------------
    b.append(f'<text x="64" y="66" fill="{INK}" font-family="{SANS}" font-size="16" font-weight="700">A. Period-3 resonance &amp; Macro-Breath recovery (NLL ↓)</text>')

    px0, px1 = 68.0, 480.0
    py0, py1 = 92.0, 356.0
    def sx(p: float) -> float:
        return px0 + (p - 3.0) / 12.0 * (px1 - px0)

    y_min, y_max = 1.32, 1.64
    def sy(nll: float) -> float:
        return py1 - (nll - y_min) / (y_max - y_min) * (py1 - py0)

    for mp in (3, 6, 9, 12, 15):
        xx = sx(mp)
        b.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="{TEAL}" stroke-width="1.0" stroke-dasharray="3 3" opacity="0.35"/>')
        b.append(f'<text x="{xx:.1f}" y="{py1 + 20}" fill="{INK}" font-family="{MONO}" font-size="11.5" font-weight="700" text-anchor="middle">{mp}×</text>')
    for mp in (4, 5, 7, 8):
        xx = sx(mp)
        b.append(f'<text x="{xx:.1f}" y="{py1 + 20}" fill="{MUT}" font-family="{MONO}" font-size="10.5" text-anchor="middle">{mp}</text>')

    for gv in (1.35, 1.40, 1.45, 1.50, 1.55, 1.60):
        yy = sy(gv)
        b.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1.1"/>')
        b.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" fill="{MUT}" font-family="{MONO}" font-size="11" text-anchor="end">{gv:.2f}</text>')

    p3_nll = float(audit["phase1_live_audit"]["by_passes"]["3"]["mean_nll"])
    y_p3 = sy(p3_nll)
    b.append(f'<line x1="{px0}" y1="{y_p3:.1f}" x2="{px1}" y2="{y_p3:.1f}" stroke="{PERI}" stroke-width="1.4" stroke-dasharray="6 4"/>')
    b.append(f'<text x="{px1 - 4}" y="{y_p3 - 6:.1f}" fill="{PERI}" font-family="{MONO}" font-size="10.4" font-weight="700" text-anchor="end">Stock 3× ({p3_nll:.3f})</text>')

    naive_pts = [(p, float(audit["phase1_live_audit"]["by_passes"][str(p)]["mean_nll"])) for p in (3, 4, 5, 6, 7, 8, 9)]
    naive_pts.append((12, float(deep["depth_ladder"]["12"]["naive"]["mean_nll"])))
    naive_pts.append((15, float(deep["depth_ladder"]["15"]["naive"]["mean_nll"])))

    path_naive = " ".join(f"{'M' if i == 0 else 'L'} {sx(p):.1f},{sy(v):.1f}" for i, (p, v) in enumerate(naive_pts))
    b.append(f'<path d="{path_naive}" stroke="{ROSE}" stroke-width="2.6"/>')
    for p, v in naive_pts:
        r = 5.0 if p in (5, 8) else 4.2
        b.append(f'<circle cx="{sx(p):.1f}" cy="{sy(v):.1f}" r="{r}" fill="{ROSE}" stroke="#ffffff" stroke-width="1.4"/>')

    b.append(f'<text x="{sx(5):.1f}" y="{sy(naive_pts[2][1]) - 11:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="10.4" font-weight="700" text-anchor="middle">P=5 spike</text>')
    b.append(f'<text x="{sx(8):.1f}" y="{sy(naive_pts[5][1]) - 11:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="10.4" font-weight="700" text-anchor="middle">P=8 spike</text>')
    b.append(f'<text x="{sx(6) - 8:.1f}" y="{sy(naive_pts[3][1]) + 18:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="9.8" text-anchor="end">6× dip</text>')
    b.append(f'<text x="{sx(15) - 4:.1f}" y="{sy(naive_pts[-1][1]) - 10:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="10.4" font-weight="700" text-anchor="end">Naive 15× (1.604)</text>')

    # Null control diamonds at P=6 with clean non-overlapping label
    r_sub = ab["sweep_2x3"]["random_orth_sub_null"]
    m_sub = ab["sweep_2x3"]["mu_b_only_null"]
    null_rand = float((r_sub.get("0.50") or r_sub.get("0.5"))["mean_nll"])
    null_mub = float((m_sub.get("0.50") or m_sub.get("0.5"))["mean_nll"])
    for nv in (null_rand, null_mub):
        nx, ny = sx(6.0), sy(nv)
        b.append(f'<polygon points="{nx:.1f},{ny-5.5:.1f} {nx+5.5:.1f},{ny:.1f} {nx:.1f},{ny+5.5:.1f} {nx-5.5:.1f},{ny:.1f}" fill="{AMBER}" stroke="{INK}" stroke-width="1.2"/>')
    # Place orange label neatly to the right of the lower diamond (well left of Stock 3x!)
    b.append(f'<text x="{sx(6.45):.1f}" y="{sy(null_mub) + 3:.1f}" fill="{AMBER}" font-family="{MONO}" font-size="9.8" font-weight="700">Null bridges @ 6× (1.45–1.51)</text>')

    mb_pts = [(3, p3_nll)] + [(p, float(deep["depth_ladder"][str(p)]["halpern_procrustes_sub_b0.50"]["mean_nll"])) for p in (6, 9, 12, 15)]
    path_mb = " ".join(f"{'M' if i == 0 else 'L'} {sx(p):.1f},{sy(v):.1f}" for i, (p, v) in enumerate(mb_pts))
    b.append(f'<path d="{path_mb}" stroke="{TEAL}" stroke-width="3.0"/>')
    for p, v in mb_pts:
        col = PERI if p == 3 else TEAL
        b.append(f'<circle cx="{sx(p):.1f}" cy="{sy(v):.1f}" r="5.2" fill="{col}" stroke="#ffffff" stroke-width="1.6"/>')
    b.append(f'<text x="{sx(9):.1f}" y="{sy(mb_pts[2][1]) + 20:.1f}" fill="{TEAL}" font-family="{MONO}" font-size="10.8" font-weight="700" text-anchor="middle">Macro-Breath 9× (1.361)</text>')
    b.append(f'<text x="{sx(15) - 4:.1f}" y="{sy(mb_pts[-1][1]) + 19:.1f}" fill="{TEAL}" font-family="{MONO}" font-size="10.4" font-weight="700" text-anchor="end">15× (1.371)</text>')

    b.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{MUT}" stroke-width="1.3"/>')
    b.append(f'<text x="{(px0 + px1)/2:.1f}" y="400" fill="{MUT}" font-family="{SANS}" font-size="12.5" text-anchor="middle">Total trunk passes (24-prompt probe suite · LoRA active)</text>')
    b.append(f'<text transform="translate(22 224) rotate(-90)" fill="{INK}" font-family="{SANS}" font-size="12.5" font-weight="700" text-anchor="middle">Mean NLL (lower is better)</text>')

    b.append(f'<rect x="68" y="416" width="412" height="28" rx="3" fill="{PAPER}" stroke="{RULE}" stroke-width="1"/>')
    b.append(f'<line x1="80" y1="430" x2="104" y2="430" stroke="{ROSE}" stroke-width="2.5"/><text x="110" y="434" fill="{INK}" font-family="{SANS}" font-size="11.5">Naive P=3..15</text>')
    b.append(f'<line x1="200" y1="430" x2="224" y2="430" stroke="{TEAL}" stroke-width="2.8"/><text x="230" y="434" fill="{INK}" font-family="{SANS}" font-size="11.5">Macro-Breath (Procrustes)</text>')
    b.append(f'<polygon points="384,425 389,430 384,435 379,430" fill="{AMBER}" stroke="{INK}" stroke-width="1"/><text x="395" y="434" fill="{INK}" font-family="{SANS}" font-size="11.5">Null bridges</text>')

    # ---------------- PANEL B (RIGHT) ----------------
    b.append(f'<text x="540" y="66" fill="{INK}" font-family="{SANS}" font-size="16" font-weight="700">B. Banach fixed-point contraction &amp; 18-task generation</text>')

    cx0, cx1 = 564.0, 964.0
    cy0, cy1 = 92.0, 238.0
    fp_h = deep["fixed_point_convergence"]["p15_halpern_procrustes_sub_b0.50"]
    fp_m = deep["fixed_point_convergence"]["p15_mann_procrustes_sub_b0.25"]
    steps_lbl = ["0→1", "1→2", "2→3", "3→4"]

    def csx(idx: int) -> float:
        return cx0 + 28 + idx / 3.0 * (cx1 - cx0 - 56)

    def csy(val: float) -> float:
        return cy1 - (val / 0.38) * (cy1 - cy0)

    for gv in (0.0, 0.10, 0.20, 0.30):
        yy = csy(gv)
        b.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1.0"/>')
        b.append(f'<text x="{cx0 - 8}" y="{yy + 4:.1f}" fill="{MUT}" font-family="{MONO}" font-size="10.5" text-anchor="end">{gv:.2f}</text>')
    for i, sl in enumerate(steps_lbl):
        b.append(f'<text x="{csx(i):.1f}" y="{cy1 + 17}" fill="{INK}" font-family="{MONO}" font-size="11" font-weight="700" text-anchor="middle">Breath {sl}</text>')

    h_b1 = [r["rel_l2_step"] for r in fp_h["b1_convergence"]]
    h_l17 = [r["rel_l2_step"] for r in fp_h["l17_convergence"]]
    m_l17 = [r["rel_l2_step"] for r in fp_m["l17_convergence"]]

    for vals, col, dash, lbl, dy in [
        (h_b1, TEAL, "", f"Halpern B1 ({h_b1[-1]:.3f}, cos=0.997)", 14),
        (h_l17, PERI, "", f"Halpern L17 ({h_l17[-1]:.3f}, r<1)", -11),
        (m_l17, ROSE, "5 3", f"Mann unanchored L17 (r=1.044 ↑)", -10),
    ]:
        pstr = " ".join(f"{'M' if i == 0 else 'L'} {csx(i):.1f},{csy(v):.1f}" for i, v in enumerate(vals))
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        b.append(f'<path d="{pstr}" stroke="{col}" stroke-width="2.4"{ds}/>')
        for i, v in enumerate(vals):
            b.append(f'<circle cx="{csx(i):.1f}" cy="{csy(v):.1f}" r="4.0" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')
        b.append(f'<text x="{csx(3) + 2:.1f}" y="{csy(vals[-1]) + dy:.1f}" fill="{col}" font-family="{MONO}" font-size="10.0" font-weight="700" text-anchor="end">{esc(lbl)}</text>')

    b.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" stroke="{MUT}" stroke-width="1.2"/>')
    # Right-aligned subtitle in clean open top-right area!
    b.append(f'<text x="{cx1}" y="{cy0 + 10}" fill="{MUT}" font-family="{MONO}" font-size="10.2" text-anchor="end">Step norm ‖Δh‖ / ‖h‖ across 5 breaths (15×)</text>')

    # Bottom half of Panel B: 18-task verifiable generation
    gy0 = 282.0
    b.append(f'<text x="540" y="{gy0 - 8}" fill="{INK}" font-family="{SANS}" font-size="13.5" font-weight="700">18-task verifiable generation (math + code + logic)</text>')
    gb = deep["generation_benchmark"]
    gen_rows = [
        ("Stock 3×", gb["stock_p3"]["total_pass"], gb["stock_p3"]["mean_tok_per_s"], PERI),
        ("Naive 9×", gb["naive_p9"]["total_pass"], gb["naive_p9"]["mean_tok_per_s"], ROSE),
        ("Macro-Breath 9×", gb["mb_3x3_procrustes_sub"]["total_pass"], gb["mb_3x3_procrustes_sub"]["mean_tok_per_s"], TEAL),
        ("Naive 15×", gb["naive_p15"]["total_pass"], gb["naive_p15"]["mean_tok_per_s"], ROSE),
        ("Macro-Breath 15×", gb["mb_5x3_procrustes_sub"]["total_pass"], gb["mb_5x3_procrustes_sub"]["mean_tok_per_s"], LIME),
    ]
    bx0, bmax_w = 664.0, 215.0
    for i, (lbl, passed, tps, col) in enumerate(gen_rows):
        ry = gy0 + 10 + i * 29
        bw = (passed / 18.0) * bmax_w
        b.append(f'<text x="{bx0 - 10}" y="{ry + 14}" fill="{INK}" font-family="{MONO}" font-size="11.2" font-weight="700" text-anchor="end">{esc(lbl)}</text>')
        b.append(f'<rect x="{bx0}" y="{ry + 1}" width="{bmax_w}" height="17" rx="2" fill="#f0f2f7"/>')
        b.append(f'<rect x="{bx0}" y="{ry + 1}" width="{bw:.1f}" height="17" rx="2" fill="{col}"/>')
        b.append(f'<text x="{bx0 + bmax_w + 8:.1f}" y="{ry + 14}" fill="{col}" font-family="{MONO}" font-size="11.2" font-weight="700">{passed}/18</text>')
        b.append(f'<text x="974" y="{ry + 14}" fill="{MUT}" font-family="{MONO}" font-size="10.2" text-anchor="end">{tps:.0f} t/s</text>')

    return svg_wrap(
        w, h,
        "Period-3 breathing resonance, Banach fixed-point contraction, and 18-task verifiable generation recovery",
        "Two-panel evidence chart showing naive period-3 sawtooth instability at P=5 and P=8, Macro-Breath recovery below stock NLL up to 15x, strict Halpern contraction versus Mann drift, and 18-task generation jumping from 5/18 naive to 18/18 Macro-Breath.",
        b,
    )


# =============================================================================
# FIG 05: INKLING PARETO FRONTIER SHIFT (1000 x 506)
# =============================================================================
def build_pareto_frontier(p1: dict[str, Any], p2: dict[str, Any], tel: dict[str, Any]) -> str:
    w, h = 1000, 506
    b: list[str] = []

    b.append(f'<text x="22" y="28" fill="{MUT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.0">INKLING-2-MINI PARETO FRONTIER SHIFT · CLEAN BASE (LORA = 0.0, RTX 4090)</text>')
    b.append(f'<line x1="22" y1="40" x2="978" y2="40" stroke="{RULE}" stroke-width="1.3"/>')

    # ---------------- PANEL A (LEFT) ----------------
    b.append(f'<text x="64" y="66" fill="{INK}" font-family="{SANS}" font-size="16" font-weight="700">A. Zero-CoT reasoning frontier (MMLU-Hard-320)</text>')

    px0, px1 = 68.0, 514.0
    py0, py1 = 92.0, 396.0
    x_min, x_max = 5.0, 33.5
    y_min, y_max = 44.0, 65.5

    def sx(ms: float) -> float:
        return px0 + (ms - x_min) / (x_max - x_min) * (px1 - px0)

    def sy(acc: float) -> float:
        return py1 - (acc - y_min) / (y_max - y_min) * (py1 - py0)

    for yv in (45, 50, 55, 60, 65):
        yy = sy(yv)
        b.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1.1"/>')
        b.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" fill="{MUT}" font-family="{MONO}" font-size="11" text-anchor="end">{yv}%</text>')
    for xv in (8, 12, 16, 20, 24, 28, 32):
        xx = sx(xv)
        b.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="{GRID}" stroke-width="1.0"/>')
        b.append(f'<text x="{xx:.1f}" y="{py1 + 19}" fill="{MUT}" font-family="{MONO}" font-size="11" text-anchor="middle">{xv} ms</text>')

    ms_map = {
        3: 1000.0 / float(tel["base_p3"]["decode_tps"]),
        6: 1000.0 / float(tel["mb_2x3_b0.30"]["decode_tps"]),
        9: 1000.0 / float(tel["mb_3x3_b0.30"]["decode_tps"]),
        12: 1000.0 / float(tel["mb_4x3_b0.30"]["decode_tps"]),
        15: 1000.0 / float(tel["mb_5x3_b0.30"]["decode_tps"]),
    }
    base_acc = float(p1["configs"]["base_p3"]["mmlu_hard_320"]["acc"]) * 100.0
    curve_b30 = [
        (3, base_acc),
        (6, float(p1["configs"]["mb_2x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["acc"]) * 100.0),
        (9, float(p1["configs"]["mb_3x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["acc"]) * 100.0),
        (12, float(p1["configs"]["mb_4x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["acc"]) * 100.0),
        (15, float(p1["configs"]["mb_5x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["acc"]) * 100.0),
    ]

    poly_pts = [(sx(ms_map[3]), sy(base_acc))] + [(sx(ms_map[p]), sy(a)) for p, a in curve_b30[1:]] + [(sx(ms_map[15]), sy(base_acc))]
    b.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in poly_pts)}" fill="{TEAL_SOFT}" opacity="0.65"/>')

    b.append(f'<line x1="{px0}" y1="{sy(base_acc):.1f}" x2="{px1}" y2="{sy(base_acc):.1f}" stroke="{PERI}" stroke-width="1.4" stroke-dasharray="5 4"/>')

    # Solid Pareto jump 3x -> 6x
    b.append(f'<path d="M {sx(ms_map[3]):.1f},{sy(base_acc):.1f} L {sx(ms_map[6]):.1f},{sy(curve_b30[1][1]):.1f}" stroke="{TEAL}" stroke-width="3.2"/>')
    # Dashed tail 6x -> 15x
    tail_path = " ".join(f"{'M' if i == 0 else 'L'} {sx(ms_map[p]):.1f},{sy(a):.1f}" for i, (p, a) in enumerate(curve_b30[1:]))
    b.append(f'<path d="{tail_path}" stroke="{TEAL}" stroke-width="2.2" stroke-dasharray="6 3"/>')

    # Failure trajectory (alpha=1.0, beta=0.50)
    fail_9 = float(p1["configs"]["mb_3x3_id1_a1.00_b0.50"]["mmlu_hard_320"]["acc"]) * 100.0
    fail_12 = float(p1["configs"]["mb_4x3_id1_a1.00_b0.50"]["mmlu_hard_320"]["acc"]) * 100.0
    b.append(f'<path d="M {sx(ms_map[3]):.1f},{sy(base_acc):.1f} L {sx(ms_map[9]):.1f},{sy(fail_9):.1f} L {sx(ms_map[12]):.1f},{sy(fail_12):.1f}" stroke="{ROSE}" stroke-width="2.0" stroke-dasharray="4 3"/>')
    for pf, af in [(9, fail_9), (12, fail_12)]:
        b.append(f'<circle cx="{sx(ms_map[pf]):.1f}" cy="{sy(af):.1f}" r="5.0" fill="{ROSE}" stroke="#ffffff" stroke-width="1.5"/>')
    b.append(f'<text x="{sx(ms_map[9]) - 10:.1f}" y="{sy(fail_9) + 15:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="end">α=1.0 @ 9× ({fail_9:.1f}%)</text>')
    b.append(f'<text x="{sx(ms_map[12]) + 10:.1f}" y="{sy(fail_12) + 4:.1f}" fill="{ROSE}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="start">α=1.0 @ 12× ({fail_12:.1f}%)</text>')

    # 3x stock dot + label cleanly BELOW-LEFT with short leader (completely clear of BOTH lines!)
    x3, y3 = sx(ms_map[3]), sy(base_acc)
    b.append(f'<circle cx="{x3:.1f}" cy="{y3:.1f}" r="6.5" fill="{PERI}" stroke="#ffffff" stroke-width="2"/>')
    b.append(f'<line x1="{x3:.1f}" y1="{y3 + 8:.1f}" x2="{x3:.1f}" y2="{y3 + 27:.1f}" stroke="{PERI}" stroke-width="1.2" stroke-dasharray="2 2"/>')
    b.append(f'<text x="{x3 - 10:.1f}" y="{y3 + 41:.1f}" fill="{PERI}" font-family="{MONO}" font-size="11.0" font-weight="700">Stock 3×</text>')
    b.append(f'<text x="{x3 - 10:.1f}" y="{y3 + 55:.1f}" fill="{MUT}" font-family="{MONO}" font-size="10.0">54.1% · {tel["base_p3"]["decode_tps"]:.0f} t/s</text>')

    # 6x PEAK KNEE — callout box at x=244..512 (clear of "↖ BETTER" at left!)
    x6, y6 = sx(ms_map[6]), sy(curve_b30[1][1])
    b.append(f'<circle cx="{x6:.1f}" cy="{y6:.1f}" r="11" fill="{TEAL}" opacity="0.18"/>')
    b.append(f'<circle cx="{x6:.1f}" cy="{y6:.1f}" r="7.2" fill="{TEAL}" stroke="#ffffff" stroke-width="2.2"/>')
    b.append(f'<rect x="244" y="102" width="268" height="46" rx="4" fill="{TEAL_SOFT}" stroke="{TEAL}" stroke-width="1.3"/>')
    b.append(f'<line x1="{x6 + 8:.1f}" y1="{y6 - 4:.1f}" x2="244" y2="128" stroke="{TEAL}" stroke-width="1.4" stroke-dasharray="3 2"/>')
    b.append(f'<text x="254" y="121" fill="{TEAL}" font-family="{MONO}" font-size="11.2" font-weight="700">NEW PARETO KNEE · 6× (2×3)</text>')
    b.append(f'<text x="254" y="138" fill="{INK}" font-family="{MONO}" font-size="10.5" font-weight="700">60.0% (+5.94 pp, p=0.0013) · {tel["mb_2x3_b0.30"]["decode_tps"]:.0f} t/s</text>')

    # 9x, 12x, 15x dots with alternating clean positions (zero overlap!)
    x9, y9 = sx(ms_map[9]), sy(curve_b30[2][1])
    x12, y12 = sx(ms_map[12]), sy(curve_b30[3][1])
    x15, y15 = sx(ms_map[15]), sy(curve_b30[4][1])

    for xx, yy in [(x9, y9), (x12, y12), (x15, y15)]:
        b.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5.6" fill="{TEAL}" stroke="#ffffff" stroke-width="1.8"/>')

    b.append(f'<text x="{x9 + 8:.1f}" y="{y9 - 12:.1f}" fill="{INK}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="start">9× · 58.1% ({tel["mb_3x3_b0.30"]["decode_tps"]:.0f} t/s)</text>')
    b.append(f'<text x="{x12 - 14:.1f}" y="{y12 + 22:.1f}" fill="{INK}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="middle">12× · 56.6% ({tel["mb_4x3_b0.30"]["decode_tps"]:.0f} t/s)</text>')
    b.append(f'<text x="{x15 + 48:.1f}" y="{y15 - 16:.1f}" fill="{INK}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="end">15× · 55.9% ({tel["mb_5x3_b0.30"]["decode_tps"]:.0f} t/s)</text>')

    b.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{MUT}" stroke-width="1.3"/>')
    b.append(f'<text x="{(px0 + px1)/2:.1f}" y="438" fill="{MUT}" font-family="{SANS}" font-size="12.5" text-anchor="middle">Measured decode latency on RTX 4090 (ms / token · lower is faster)</text>')
    b.append(f'<text transform="translate(22 244) rotate(-90)" fill="{INK}" font-family="{SANS}" font-size="12.5" font-weight="700" text-anchor="middle">MMLU-Hard-320 accuracy (0-CoT)</text>')
    b.append(f'<text x="{px0 + 8}" y="{py0 + 14}" fill="{TEAL}" font-family="{MONO}" font-size="10.2" font-weight="700">↖ FASTER &amp; SMARTER</text>')

    # ---------------- PANEL B (RIGHT) ----------------
    b.append(f'<text x="546" y="66" fill="{INK}" font-family="{SANS}" font-size="16" font-weight="700">B. Generative &amp; 32K agentic frontier (Part 2)</text>')

    c3 = p2["configs"]["base_p3"]
    c9 = p2["configs"]["mb_3x3_sub_a0.00_b0.30"]
    c12 = p2["configs"]["mb_4x3_sub_a0.00_b0.30"]

    metrics = [
        ("GSM8K-30 (exact)", c3["gsm8k"]["acc"] * 100, c9["gsm8k"]["acc"] * 100, c12["gsm8k"]["acc"] * 100),
        ("MBPP-30 Direct (0-CoT)", c3["mbpp_direct"]["acc"] * 100, c9["mbpp_direct"]["acc"] * 100, c12["mbpp_direct"]["acc"] * 100),
        ("MBPP-30 CoT (exec)", c3["mbpp"]["acc"] * 100, c9["mbpp"]["acc"] * 100, c12["mbpp"]["acc"] * 100),
        ("Needles 4K–32K (9/9)", c3["needles_4k_32k"]["passed"] / 9 * 100, c9["needles_4k_32k"]["passed"] / 9 * 100, c12["needles_4k_32k"]["passed"] / 9 * 100),
        ("4-Hop JSON 8K–24K", c3["agentic_4hop_json_8k_24k"]["passed"] / 8 * 100, c9["agentic_4hop_json_8k_24k"]["passed"] / 8 * 100, c12["agentic_4hop_json_8k_24k"]["passed"] / 8 * 100),
    ]

    b.append(f'<rect x="546" y="78" width="12" height="10" fill="{PERI}"/><text x="564" y="87" fill="{INK}" font-family="{MONO}" font-size="10.8" font-weight="700">Stock 3×</text>')
    b.append(f'<rect x="646" y="78" width="12" height="10" fill="{TEAL}"/><text x="664" y="87" fill="{INK}" font-family="{MONO}" font-size="10.8" font-weight="700">9× (β=0.30)</text>')
    b.append(f'<rect x="768" y="78" width="12" height="10" fill="{LIME_B}"/><text x="786" y="87" fill="{INK}" font-family="{MONO}" font-size="10.8" font-weight="700">12× (β=0.30)</text>')

    bx0, bmax = 696.0, 224.0
    for idx, (mlbl, v3, v9, v12) in enumerate(metrics):
        gy = 104 + idx * 54
        b.append(f'<text x="{bx0 - 10}" y="{gy + 22}" fill="{INK}" font-family="{SANS}" font-size="12" font-weight="700" text-anchor="end">{esc(mlbl)}</text>')
        for j, (val, col) in enumerate([(v3, PERI), (v9, TEAL), (v12, LIME_B)]):
            ry = gy + j * 13
            bw = (val / 100.0) * bmax
            b.append(f'<rect x="{bx0}" y="{ry}" width="{bmax}" height="10" rx="1.5" fill="#f1f3f8"/>')
            b.append(f'<rect x="{bx0}" y="{ry}" width="{bw:.1f}" height="10" rx="1.5" fill="{col}"/>')
            b.append(f'<text x="{bx0 + bmax + 6:.1f}" y="{ry + 9}" fill="{col}" font-family="{MONO}" font-size="9.8" font-weight="700">{val:.1f}%</text>')

    b.append(f'<rect x="546" y="388" width="432" height="96" rx="4" fill="{LIME_SOFT}" stroke="{LIME}" stroke-width="1.3"/>')
    b.append(f'<text x="560" y="409" fill="{LIME}" font-family="{MONO}" font-size="11" font-weight="700">LATENT DEPTH TRADES FOR SHORTER COT (12× β=0.30)</text>')
    b.append(f'<text x="560" y="429" fill="{INK}" font-family="{SANS}" font-size="12.5">• GSM8K-30: <tspan font-weight="700">30/30 (100%)</tspan> in <tspan font-weight="700">387.7 tok</tspan> vs. 420.4 tok base (−33 tok)</text>')
    b.append(f'<text x="560" y="448" fill="{INK}" font-family="{SANS}" font-size="12.5">• MBPP-30 CoT: <tspan font-weight="700">20/30</tspan> in <tspan font-weight="700">619.5 tok</tspan> vs. 643.1 tok base (−24 tok)</text>')
    b.append(f'<text x="560" y="467" fill="{MUT}" font-family="{MONO}" font-size="10.6">Cost @ 128K ctx: 6× +0.80 · 9× +1.58 · 12× +2.36 GiB VRAM</text>')

    return svg_wrap(
        w, h,
        "Inkling-2-Mini accuracy versus latency Pareto frontier shift under Macro-Breath looping",
        "Two-panel Pareto frontier plot on clean base Inkling-2-Mini showing 6x Macro-Breath jumping +5.94 percentage points on zero-CoT MMLU-Hard at 75.8 tok/s, and 12x beating or tying base across all five Part 2 generative and long-context benchmarks while shortening CoT.",
        b,
    )


# =============================================================================
# FIG 06: PER-SUBJECT GAINS & FAILURE MODE MAP (1000 x 474)
# =============================================================================
def build_subject_and_failure_map(p1: dict[str, Any]) -> str:
    w, h = 1000, 474
    b: list[str] = []

    b.append(f'<text x="22" y="28" fill="{MUT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.0">WHERE IT WINS &amp; WHERE IT BREAKS · SUBJECT DELTAS, α_id CLIFF &amp; LORA BOUNDARY</text>')
    b.append(f'<line x1="22" y1="40" x2="978" y2="40" stroke="{RULE}" stroke-width="1.3"/>')

    # ---------------- PANEL A (LEFT) ----------------
    b.append(f'<text x="24" y="66" fill="{INK}" font-family="{SANS}" font-size="15.5" font-weight="700">A. MMLU-Hard subject shift: 6× (β=0.30) vs. 3×</text>')

    base_s = p1["configs"]["base_p3"]["mmlu_hard_320"]["by_subject"]
    mb6_s = p1["configs"]["mb_2x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["by_subject"]
    labels = {
        "formal_logic": "Formal Logic",
        "college_computer_science": "College CS",
        "college_physics": "College Physics",
        "computer_security": "Computer Security",
        "electrical_engineering": "Electrical Eng.",
        "college_mathematics": "College Math",
        "machine_learning": "Machine Learning",
        "abstract_algebra": "Abstract Algebra",
    }
    rows = [(lbl, base_s[k] * 100.0, mb6_s[k] * 100.0, (mb6_s[k] - base_s[k]) * 100.0) for k, lbl in labels.items()]
    rows.sort(key=lambda r: (-round(r[3], 2), r[0]))

    ax0, ax1 = 166.0, 466.0
    d_min, d_max = -8.0, 15.0
    def dsx(d: float) -> float:
        return ax0 + (d - d_min) / (d_max - d_min) * (ax1 - ax0)

    x0 = dsx(0.0)
    for gv in (-5, 0, 5, 10, 15):
        xx = dsx(gv)
        col = INK if gv == 0 else GRID
        sw = 1.6 if gv == 0 else 1.0
        b.append(f'<line x1="{xx:.1f}" y1="86" x2="{xx:.1f}" y2="392" stroke="{col}" stroke-width="{sw}"/>')
        b.append(f'<text x="{xx:.1f}" y="410" fill="{MUT}" font-family="{MONO}" font-size="11" text-anchor="middle">{gv:+d} pp</text>')

    for i, (lbl, v0, v6, diff) in enumerate(rows):
        ry = 96 + i * 37
        b.append(f'<text x="{ax0 - 10}" y="{ry + 16}" fill="{INK}" font-family="{SANS}" font-size="12.5" font-weight="600" text-anchor="end">{esc(lbl)}</text>')
        if diff >= 0:
            bw = dsx(diff) - x0
            col = TEAL if diff >= 7.4 else LIME_B
            b.append(f'<rect x="{x0:.1f}" y="{ry + 2}" width="{bw:.1f}" height="20" rx="2" fill="{col}"/>')
            b.append(f'<text x="{x0 + bw + 6:.1f}" y="{ry + 16}" fill="{col}" font-family="{MONO}" font-size="10.8" font-weight="700">{diff:+.1f} ({v0:.0f}→{v6:.0f}%)</text>')
        else:
            bx = dsx(diff)
            bw = x0 - bx
            b.append(f'<rect x="{bx:.1f}" y="{ry + 2}" width="{bw:.1f}" height="20" rx="2" fill="{ROSE}"/>')
            b.append(f'<text x="{x0 + 6:.1f}" y="{ry + 16}" fill="{ROSE}" font-family="{MONO}" font-size="10.8" font-weight="700">{diff:+.1f} ({v0:.0f}→{v6:.0f}%)</text>')

    b.append(f'<text x="24" y="446" fill="{MUT}" font-family="{SANS}" font-size="11.5">40 test Qs/subject (320 total). 7 of 8 rise; Abstract Algebra dips.</text>')

    # ---------------- PANEL B TOP (RIGHT) ----------------
    b.append(f'<text x="546" y="66" fill="{INK}" font-family="{SANS}" font-size="15.5" font-weight="700">B. Failure mode 1 · α_id orthogonal noise cliff</text>')

    cx0, cx1 = 584.0, 966.0
    cy0, cy1 = 88.0, 232.0
    def asx(a: float) -> float:
        return cx0 + a * (cx1 - cx0)
    def asy(acc: float) -> float:
        return cy1 - (acc - 43.0) / (60.0 - 43.0) * (cy1 - cy0)

    for yv in (45, 50, 55, 60):
        yy = asy(yv)
        b.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1.0"/>')
        b.append(f'<text x="{cx0 - 8}" y="{yy + 4:.1f}" fill="{MUT}" font-family="{MONO}" font-size="10.5" text-anchor="end">{yv}%</text>')
    for xv in (0.0, 0.25, 0.50, 0.75, 1.00):
        xx = asx(xv)
        b.append(f'<text x="{xx:.1f}" y="{cy1 + 17}" fill="{MUT}" font-family="{MONO}" font-size="10.5" text-anchor="middle">α={xv:.2f}</text>')

    base_acc = p1["configs"]["base_p3"]["mmlu_hard_320"]["acc"] * 100.0
    b.append(f'<line x1="{cx0}" y1="{asy(base_acc):.1f}" x2="{cx1}" y2="{asy(base_acc):.1f}" stroke="{PERI}" stroke-width="1.3" stroke-dasharray="5 3"/>')
    b.append(f'<text x="{cx1 - 2}" y="{asy(base_acc) - 6:.1f}" fill="{PERI}" font-family="{MONO}" font-size="9.8" font-weight="700" text-anchor="end">Base 3× (54.1%)</text>')

    a9_pts = [
        (0.00, p1["configs"]["mb_3x3_sub_a0.00_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
        (0.25, p1["configs"]["mb_3x3_hyb_a0.25_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
        (0.50, p1["configs"]["mb_3x3_hyb_a0.50_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
        (1.00, p1["configs"]["mb_3x3_id1_a1.00_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
    ]
    a12_pts = [
        (0.00, p1["configs"]["mb_4x3_sub_a0.00_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
        (0.35, p1["configs"]["mb_4x3_hyb_a0.35_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
        (1.00, p1["configs"]["mb_4x3_id1_a1.00_b0.50"]["mmlu_hard_320"]["acc"] * 100.0),
    ]
    for pts, col, lbl, dy in [(a9_pts, TEAL, "9× (β=0.50)", -13), (a12_pts, ROSE, "12× (β=0.50)", 16)]:
        ps = " ".join(f"{'M' if i == 0 else 'L'} {asx(a):.1f},{asy(v):.1f}" for i, (a, v) in enumerate(pts))
        b.append(f'<path d="{ps}" stroke="{col}" stroke-width="2.4"/>')
        for a, v in pts:
            b.append(f'<circle cx="{asx(a):.1f}" cy="{asy(v):.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')
        b.append(f'<text x="{asx(1.0) - 4:.1f}" y="{asy(pts[-1][1]) + dy:.1f}" fill="{col}" font-family="{MONO}" font-size="10.2" font-weight="700" text-anchor="end">{lbl}: {pts[-1][1]:.1f}%</text>')
    b.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" stroke="{MUT}" stroke-width="1.2"/>')

    # ---------------- PANEL C BOTTOM (RIGHT) ----------------
    b.append(f'<text x="546" y="282" fill="{INK}" font-family="{SANS}" font-size="15.5" font-weight="700">C. Failure mode 2 · LoRA bridge mismatch vs. matched</text>')

    lt = p1["lora1_transfer"]
    lm = p1["lora1_matched"]
    lora_bars = [
        ("Base 3× (lora=0)", p1["configs"]["base_p3"]["mmlu_hard_320"]["acc"] * 100, SLATE, "54.1%"),
        ("LoRA 3× (lora=1)", lm["lora1_p3"]["mmlu_hard_320"]["acc"] * 100, PERI, "62.8% (base)"),
        ("LoRA + Base bridge 9×", lt["lora1_mb_3x3_sub_a0.00_b0.50"]["mmlu_hard_320"]["acc"] * 100, ROSE, "59.7% (−3.1 pp)"),
        ("LoRA + Matched 9×", lm["lora1_matched_3x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["acc"] * 100, AMBER, "61.9% (−0.9 pp)"),
        ("LoRA + Matched 12×", lm["lora1_matched_4x3_sub_a0.00_b0.30"]["mmlu_hard_320"]["acc"] * 100, TEAL, "63.4% (+0.6 pp)"),
    ]
    lbx, lbw = 702.0, 162.0
    for i, (lbl, acc, col, note) in enumerate(lora_bars):
        ry = 296 + i * 28
        frac = max(0.0, min(1.0, (acc - 45.0) / 25.0))
        b.append(f'<text x="{lbx - 8}" y="{ry + 14}" fill="{INK}" font-family="{SANS}" font-size="11.5" font-weight="600" text-anchor="end">{esc(lbl)}</text>')
        b.append(f'<rect x="{lbx}" y="{ry + 2}" width="{lbw}" height="16" rx="2" fill="#f1f3f8"/>')
        b.append(f'<rect x="{lbx}" y="{ry + 2}" width="{frac * lbw:.1f}" height="16" rx="2" fill="{col}"/>')
        b.append(f'<text x="{lbx + lbw + 8:.1f}" y="{ry + 14}" fill="{col}" font-family="{MONO}" font-size="10.2" font-weight="700">{esc(note)}</text>')

    b.append(f'<text x="546" y="452" fill="{MUT}" font-family="{SANS}" font-size="11.5">Bridges are LoRA-specific; LoRA gains partly overlap base breathing.</text>')

    return svg_wrap(
        w, h,
        "MMLU-Hard per-subject deltas, alpha_id orthogonal noise cliff, and LoRA bridge transfer versus matched calibration",
        "Three-panel breakdown showing 7 of 8 MMLU-Hard subjects rising at 6x Macro-Breath, the monotonic accuracy crash as alpha_id rises toward 1.0, and cross-LoRA bridge mismatch recovery via LoRA-matched calibration.",
        b,
    )


def build_offline_data(audit: dict, ab: dict, deep: dict, p1: dict, p2: dict, tel: dict) -> dict[str, Any]:
    """Export compact structured JSON for both the interactive explorer and public archival."""
    def cfg_row(cid: str, p1_key: str, tel_key: str, p2_key: str | None, note: str) -> dict[str, Any]:
        e1 = p1["configs"][p1_key]
        et = tel[tel_key]
        t48 = [r for r in et["telemetry"] if r["ctx"] == "48k"][0]
        mcn = e1.get("mcnemar_vs_base_p3", {}).get("mmlu_hard_320", {})
        if mcn:
            pv = exact_mcnemar_p(mcn["gained"], mcn["lost"])
            mcn_str = f"+{mcn['gained']}/-{mcn['lost']}, p={pv:.4f}"
        else:
            mcn_str = "baseline"
        if p2_key and p2_key in p2["configs"]:
            e2 = p2["configs"][p2_key]
            p2_sum = (
                f"GSM8K {e2['gsm8k']['passed']}/30 · MBPP {e2['mbpp']['passed']}/{e2['mbpp_direct']['passed']} · "
                f"Needles {e2['needles_4k_32k']['passed']}/9 · JSON {e2['agentic_4hop_json_8k_24k']['passed']}/8"
            )
        else:
            p2_sum = f"Part 1 Needles {e1['literal_needles_4k_16k']['passed']}/6 (512-tok cap)"
        return {
            "id": cid,
            "passes": int(e1["passes"]),
            "beta": float(e1["beta"]),
            "mmlu_acc": round(float(e1["mmlu_hard_320"]["acc"]) * 100.0, 2),
            "mmlu_correct": int(e1["mmlu_hard_320"]["correct"]),
            "mcnemar": mcn_str,
            "arc_acc": round(float(e1["arc_challenge_200"]["acc"]) * 100.0, 2),
            "wt2_ppl": round(float(e1["wikitext2"]["ppl"]), 4),
            "lambada_ppl": round(float(e1["lambada_200"]["ppl"]), 3),
            "decode_tps": round(float(et["decode_tps"]), 2),
            "ms_per_tok": round(1000.0 / float(et["decode_tps"]), 2),
            "vram_mib": int(et["vram_mib"]),
            "ttft_48k": round(float(t48["ttft_s"]), 3),
            "prefill_48k": round(float(t48["prefill_tps"]), 1),
            "by_subject": {k: round(float(v) * 100.0, 1) for k, v in e1["mmlu_hard_320"]["by_subject"].items()},
            "part2_summary": p2_sum,
            "note": note,
        }

    configs = [
        cfg_row(
            "base_p3", "base_p3", "base_p3", "base_p3",
            "Stock 3-pass Inkling-2-Mini (clean base, lora_scale=0.0). Fastest decode and lowest raw WikiText-2 PPL, with 54.06% zero-CoT MMLU-Hard and 29/30 GSM8K.",
        ),
        cfg_row(
            "mb_2x3", "mb_2x3_sub_a0.00_b0.30", "mb_2x3_b0.30", None,
            "Peak zero-CoT reasoning sweet spot: +5.94 pp MMLU-Hard (+26/-7, exact p=0.0013), winning 7 of 8 STEM/CS/Logic subjects for just +0.80 GiB VRAM and 75.8 tok/s steady decode.",
        ),
        cfg_row(
            "mb_3x3", "mb_3x3_sub_a0.00_b0.30", "mb_3x3_b0.30", "mb_3x3_sub_a0.00_b0.30",
            "3 full breaths (9×): +4.06 pp MMLU-Hard (+22/-9, p=0.0294), 30/30 GSM8K (-21 tok vs base), 9/9 4K–32K needles, and 8/8 strict-JSON 4-hop tool calls at 8K–24K.",
        ),
        cfg_row(
            "mb_4x3", "mb_4x3_sub_a0.00_b0.30", "mb_4x3_b0.30", "mb_4x3_sub_a0.00_b0.30",
            "4 full breaths (12×): beat or tied stock 3× on EVERY Part 2 task (30/30 GSM8K in 388 tok, 20/30 MBPP CoT, 21/30 MBPP Direct, 9/9 needles, 8/8 JSON) while still +2.50 pp on MMLU-Hard.",
        ),
        cfg_row(
            "mb_5x3", "mb_5x3_sub_a0.00_b0.30", "mb_5x3_b0.30", None,
            "5 full breaths (15×): remains coherent and +1.88 pp above base on MMLU-Hard with flat WT2 PPL (6.644), showing Banach fixed-point stability — though static-bridge over-smoothing nudges ARC-C down to 87.0%.",
        ),
    ]

    return {
        "model": "Inkling-2-Mini (clean base lora_scale=0.0; LoRA=1.0 comparisons noted separately)",
        "calibration_tokens": int(p1["calibration_tokens"]),
        "bridge_rank": 256,
        "configs": configs,
        "naive_p3_to_p9_nll": {
            k: round(float(v["mean_nll"]), 4) for k, v in audit["phase1_live_audit"]["by_passes"].items()
        },
        "generation_18task": {
            k: {"passed": v["total_pass"], "total": v["total_problems"], "tps": v["mean_tok_per_s"]}
            for k, v in deep["generation_benchmark"].items()
            if isinstance(v, dict)
        },
    }


def main() -> None:
    MEDIA_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)

    audit = json.loads((RESULTS_DIR / "audit_summary.json").read_text())
    ab = json.loads((RESULTS_DIR / "macro_breath_ab.json").read_text())
    deep = json.loads((RESULTS_DIR / "deep_breath_stress.json").read_text())
    p1 = json.loads((RESULTS_DIR / "real_bench_part1.json").read_text())
    p2 = json.loads((RESULTS_DIR / "real_bench_part2.json").read_text())
    tel = json.loads((RESULTS_DIR / "pareto_telemetry_3x_15x.json").read_text())

    svgs = {
        "hero-breathing-cycle.svg": build_hero_breathing_cycle(),
        "architecture-macro-breath.svg": build_architecture_diagram(),
        "information-flow-bridge.svg": build_information_flow_diagram(),
        "period3-resonance-and-contraction.svg": build_period3_and_contraction(audit, ab, deep),
        "pareto-frontier-inkling.svg": build_pareto_frontier(p1, p2, tel),
        "subject-diff-and-failure-map.svg": build_subject_and_failure_map(p1),
    }

    for fname, content in svgs.items():
        p = MEDIA_OUT / fname
        p.write_text(content, encoding="utf-8")
        print(f"Wrote {p} ({len(content):,} bytes)")

    data = build_offline_data(audit, ab, deep, p1, p2, tel)
    DATA_OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {DATA_OUT} ({DATA_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
