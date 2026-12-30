#!/usr/bin/env python3
"""Zero-dependency reference subscriber for the Autobrane Unified Binary Tap (v1).

Connects to Autobrane's AF_UNIX SOCK_SEQPACKET pub-sub socket
(/tmp/autobrane-taps-pub.sock by default), immediately receives an IMET
metadata frame, and decodes IMET / ITAP / IXEN / ITOK / ILOG / IXPK / IATN
frames in real time without polling any HTTP endpoints or interfering with
Autobrane Studio.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import sys
from typing import Any, Dict, Optional

MAGIC_ITAP = b"ITAP"
MAGIC_IXEN = b"IXEN"
MAGIC_ITOK = b"ITOK"
MAGIC_IMET = b"IMET"
MAGIC_ILOG = b"ILOG"
MAGIC_IXPK = b"IXPK"
MAGIC_IATN = b"IATN"

PHASE_NAMES = {0: "PREFILL", 1: "DECODE", 2: "IDLE"}

# Header struct formats (little-endian, matching include/autobrane/tap_protocol.h)
FMT_ITAP = "<4sHHHHIiiHHIQ"      # 40 bytes
FMT_ITOK = "<4sHHHHiQ"           # 24 bytes: 4+2+2+2+2+4+8
FMT_IMET = "<4sHHIIIIHHHHIIQ"    # 48 bytes: 4+2+2+4+4+4+4+2+2+2+2+4+4+8
FMT_ILOG = "<4sHHIiiIffffffQ"    # 56 bytes: 4+2+2+4+4+4+4+24+8
FMT_IXPK = "<4sHHIiiHHiHHffQ"    # 48 bytes: 4+2+2+4+4+4+2+2+4+2+2+4+4+8
FMT_IATN = "<4sHHIiiHHQ"         # 32 bytes: 4+2+2+4+4+4+2+2+8

assert struct.calcsize(FMT_ITAP) == 40
assert struct.calcsize(FMT_ITOK) == 24
assert struct.calcsize(FMT_IMET) == 48
assert struct.calcsize(FMT_ILOG) == 56
assert struct.calcsize(FMT_IXPK) == 48
assert struct.calcsize(FMT_IATN) == 32


def _clean_float(v: float) -> Optional[float]:
    return None if not math.isfinite(v) else round(v, 6)


def decode_frame(data: bytes) -> Optional[Dict[str, Any]]:
    if len(data) < 6:
        return None
    magic = data[:4]

    if magic == MAGIC_IMET and len(data) >= 48:
        (
            _, version, flags, epoch, num_layers, hidden_dim, vocab_size,
            num_taps, mid_len, fam_len, lab_len, wpk_dim, wpk_tap_idx, ts_us,
        ) = struct.unpack_from(FMT_IMET, data, 0)
        off = 48
        layers_end = off + num_taps * 4
        if len(data) < layers_end + mid_len + fam_len + lab_len:
            return None
        tap_layers = list(struct.unpack_from(f"<{num_taps}i", data, off)) if num_taps else []
        off = layers_end
        model_id = data[off : off + mid_len].decode("utf-8", errors="replace")
        off += mid_len
        family = data[off : off + fam_len].decode("utf-8", errors="replace")
        off += fam_len
        raw_labels = data[off : off + lab_len].decode("utf-8", errors="replace")
        tap_labels = raw_labels.split("\x00") if lab_len > 0 else []
        return {
            "type": "IMET",
            "version": version,
            "stream_epoch": epoch,
            "loaded": bool(flags & 1),
            "has_logits": bool(flags & 2),
            "has_wpk": bool(flags & 4),
            "has_attn": bool(flags & 8),
            "gen_start": bool(flags & 16),
            "model_id": model_id,
            "family": family,
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "vocab_size": vocab_size,
            "tap_layers": tap_layers,
            "tap_labels": tap_labels,
            "wpk_dim": wpk_dim,
            "wpk_tap_index": None if wpk_tap_idx == 0xFFFFFFFF else wpk_tap_idx,
            "timestamp_us": ts_us,
        }

    if magic in (MAGIC_ITAP, MAGIC_IXEN) and len(data) >= 40:
        (
            _, version, phase, num_taps, hidden_dim, seq, token_id, pos,
            spec_acc, spec_w, reserved, ts_us,
        ) = struct.unpack_from(FMT_ITAP, data, 0)
        thermal_valid = bool(reserved & 0x80000000)
        return {
            "type": magic.decode("ascii"),
            "version": version,
            "phase": PHASE_NAMES.get(phase, str(phase)),
            "num_taps": num_taps,
            "hidden_dim": hidden_dim,
            "seq": seq,
            "token_id": token_id,
            "pos": pos,
            "spec_accepted": spec_acc,
            "spec_width": spec_w,
            "in_thinking": bool(reserved & 0x40000000) if thermal_valid else None,
            "eff_temp_packed": round((reserved & 0xFFFF) * 0.001, 4) if thermal_valid else None,
            "payload_bytes": len(data) - 40,
            "timestamp_us": ts_us,
        }

    if magic == MAGIC_ITOK and len(data) >= 24:
        _, version, phase, num_tokens, _res, pos, ts_us = struct.unpack_from(FMT_ITOK, data, 0)
        need = 24 + num_tokens * 4
        toks = list(struct.unpack_from(f"<{num_tokens}i", data, 24)) if len(data) >= need else []
        return {
            "type": "ITOK",
            "version": version,
            "phase": PHASE_NAMES.get(phase, str(phase)),
            "pos": pos,
            "token_ids": toks,
            "timestamp_us": ts_us,
        }

    if magic == MAGIC_ILOG and len(data) >= 56:
        (
            _, version, phase, seq, token_id, pos, flags,
            entropy, top1_prob, top2_margin, varentropy, eff_temp, sel_prob, ts_us,
        ) = struct.unpack_from(FMT_ILOG, data, 0)
        return {
            "type": "ILOG",
            "version": version,
            "phase": PHASE_NAMES.get(phase, str(phase)),
            "seq": seq,
            "token_id": token_id,
            "pos": pos,
            "in_thinking": bool(flags & (1 << 5)),
            "exact_full_vocab": bool(flags & (1 << 6)),
            "entropy_nats": _clean_float(entropy) if (flags & 1) else None,
            "top1_prob": _clean_float(top1_prob) if (flags & 2) else None,
            "top2_margin": _clean_float(top2_margin) if (flags & 4) else None,
            "varentropy": _clean_float(varentropy) if (flags & 8) else None,
            "eff_temp": _clean_float(eff_temp),
            "selected_prob": _clean_float(sel_prob) if (flags & 16) else None,
            "timestamp_us": ts_us,
        }

    if magic == MAGIC_IXPK and len(data) >= 48:
        (
            _, version, phase, seq, token_id, pos, k_dim, dtype,
            src_layer, src_tap_idx, flags, explained_var, oob_ratio, ts_us,
        ) = struct.unpack_from(FMT_IXPK, data, 0)
        vec = []
        if dtype == 0 and len(data) >= 48 + k_dim * 4:
            vec = list(struct.unpack_from(f"<{k_dim}f", data, 48))
        return {
            "type": "IXPK",
            "version": version,
            "phase": PHASE_NAMES.get(phase, str(phase)),
            "seq": seq,
            "token_id": token_id,
            "pos": pos,
            "k_dim": k_dim,
            "source_layer": src_layer,
            "source_tap_index": src_tap_idx,
            "unit_norm": bool(flags & 1),
            "brane_explained_var": _clean_float(explained_var),
            "out_of_brane_ratio": _clean_float(oob_ratio),
            "z_preview": [round(x, 4) for x in vec[:4]],
            "timestamp_us": ts_us,
        }

    if magic == MAGIC_IATN and len(data) >= 32:
        _, version, phase, seq, token_id, pos, nl, nb, ts_us = struct.unpack_from(FMT_IATN, data, 0)
        count = nl * nb
        masses = list(struct.unpack_from(f"<{count}f", data, 32)) if len(data) >= 32 + count * 4 else []
        return {
            "type": "IATN",
            "version": version,
            "phase": PHASE_NAMES.get(phase, str(phase)),
            "seq": seq,
            "token_id": token_id,
            "pos": pos,
            "num_layers": nl,
            "num_bands": nb,
            "masses": [round(x, 5) for x in masses],
            "timestamp_us": ts_us,
        }

    return {"type": "UNKNOWN", "magic": magic.hex(), "bytes": len(data)}


def format_human(frame: Dict[str, Any]) -> str:
    t = frame["type"]
    if t == "IMET":
        status = "LOADED" if frame["loaded"] else "UNLOADED"
        gen = " [GEN_START]" if frame["gen_start"] else ""
        wpk = f" wpk={frame['wpk_dim']}D@tap[{frame['wpk_tap_index']}]" if frame["has_wpk"] else ""
        return (
            f"[IMET epoch={frame['stream_epoch']} {status}{gen}] "
            f"model={frame['model_id'] or '(none)'} family={frame['family']} "
            f"L={frame['num_layers']} H={frame['hidden_dim']} V={frame['vocab_size']} "
            f"taps={frame['tap_layers']}{wpk}"
        )
    if t == "ILOG":
        th = " <think>" if frame["in_thinking"] else ""
        return (
            f"[ILOG seq={frame['seq']} pos={frame['pos']} tok={frame['token_id']}{th}] "
            f"H={frame['entropy_nats']} p1={frame['top1_prob']} margin={frame['top2_margin']} "
            f"V={frame['varentropy']} T={frame['eff_temp']}"
        )
    if t == "IXPK":
        return (
            f"[IXPK seq={frame['seq']} pos={frame['pos']} tok={frame['token_id']}] "
            f"{frame['k_dim']}D L{frame['source_layer']} var={frame['brane_explained_var']} "
            f"oob={frame['out_of_brane_ratio']}"
        )
    if t in ("ITAP", "IXEN"):
        return (
            f"[{t} seq={frame['seq']} {frame['phase']} pos={frame['pos']} tok={frame['token_id']}] "
            f"{frame['num_taps']}x{frame['hidden_dim']} bf16 ({frame['payload_bytes']} B)"
        )
    if t == "ITOK":
        return f"[ITOK {frame['phase']} pos={frame['pos']}] tokens={frame['token_ids'][:8]}"
    return json.dumps(frame)


def main() -> int:
    ap = argparse.ArgumentParser(description="Subscribe to Autobrane Unified Binary Tap")
    ap.add_argument(
        "--socket",
        default="/tmp/autobrane-taps-pub.sock",
        help="Path to AF_UNIX SOCK_SEQPACKET pub-sub socket (default: /tmp/autobrane-taps-pub.sock)",
    )
    ap.add_argument("--json", action="store_true", help="Emit newline-delimited JSON")
    ap.add_argument(
        "--types",
        default="",
        help="Comma-separated frame filter, e.g. IMET,ILOG,IXPK (default: all)",
    )
    args = ap.parse_args()
    allow = {x.strip().upper() for x in args.types.split(",") if x.strip()} if args.types else None

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        sock.connect(args.socket)
    except OSError as exc:
        print(f"Failed to connect to {args.socket}: {exc}", file=sys.stderr)
        return 1

    try:
        while True:
            data = sock.recv(1 << 20)
            if not data:
                break
            frame = decode_frame(data)
            if not frame:
                continue
            if allow and frame["type"] not in allow:
                continue
            if args.json:
                print(json.dumps(frame), flush=True)
            else:
                print(format_human(frame), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
