# Autobrane Unified Binary Telemetry Tap Protocol (v1)

Autobrane exposes a **versioned, read-only, self-describing binary telemetry stream** across all model backends (`qwen4`, `deepseek_v4`, `nemochonk`, `muse_glimmer`, `inkling`, `nemotron_cascade`, `choir`, `daughter`). External tools—memory routers, viewers, loggers, epistemic monitors—can subscribe directly without polling HTTP `/v1/...` routes or tracking UI schema changes.

The canonical C/C++ wire definitions live in [`include/autobrane/tap_protocol.h`](../include/autobrane/tap_protocol.h), and a zero-dependency Python reference subscriber lives in [`scripts/tap_subscribe.py`](../scripts/tap_subscribe.py).

---

## Transport

Autobrane broadcasts identical framed binary packets on two `AF_UNIX` endpoints simultaneously:

| Endpoint | Default Path | Socket Type | Intended Consumers |
|---|---|---|---|
| **Unified Multi-Subscriber Pub-Sub** | `/tmp/autobrane-taps-pub.sock` (`tap_pub_socket`) | `AF_UNIX`, `SOCK_SEQPACKET` | Unlimited simultaneous external tools (`connect()` and `recv()`). Immediately receives an `IMET` frame on connect. |
| **Legacy Studio Unicast** | `/tmp/autobrane-taps.sock` (`tap_socket`) | `AF_UNIX`, `SOCK_DGRAM` | Single bound listener (Autobrane Studio). |

### Delivery & Backpressure Contract
* Every `recv()` on `SOCK_SEQPACKET` or `SOCK_DGRAM` yields **one complete, atomic frame** (recommended receive buffer: `>= 1 MiB` for `IXEN`, `>= 64 KiB` for standard `ITAP`).
* Sends are strictly non-blocking (`MSG_DONTWAIT | MSG_NOSIGNAL`): slow subscribers drop frames rather than stalling inference.
* Consumers **must** dispatch on the first 4-byte ASCII `magic` and ignore unrecognized magics for forward compatibility.
* All multi-byte integers and IEEE-754 floats are **little-endian**, naturally aligned, with zero struct padding.

---

## Frame Types

| Magic | Hex (`uint32` LE) | Header Size | Purpose |
|---|---|---:|---|
| `IMET` | `0x54454D49` | 48 B | Stream-start, on-connect, and model-swap metadata (`model_id`, `family`, `num_layers`, `hidden_dim`, `vocab_size`, `tap_layers[]`, `tap_labels`, `W_PK` info). |
| `ITAP` | `0x50415449` | 40 B | Multi-depth BF16 residual taps `[num_taps, hidden_dim]` (plus `phase=Idle` heartbeat with `num_taps=0`). |
| `IXEN` | `0x4E455849` | 40 B | Optional full-model BF16 residual stack `[num_layers, hidden_dim]` (when emitted by backend). |
| `ITOK` | `0x4B4F5449` | 24 B | Exact token IDs (`int32[num_tokens]`) for prefill tail or emitted decode tokens. |
| `ILOG` | `0x474F4C49` | 56 B | Per-token pre-temperature (`T=1`) logit uncertainty scalars (`entropy_nats`, `top1_prob`, `top2_margin`, `varentropy`, `eff_temp`, `selected_prob`). |
| `IXPK` | `0x4B505849` | 48 B | Optional projected 256D Plato's Key (`W_PK`) unit coordinate vector + explained variance / out-of-brane ratio (emitted automatically when a Xenobrane basis is attached). |
| `IATN` | `0x4E544149` | 32 B | Reserved optional attention-band masses (`float32[num_layers * num_bands]`). Only emitted when attention weights are already materialized; never forces FlashAttention off. |

---

## Binary Layouts

### 1. `IMET` — Stream Metadata (48 B header + variable payload)

Emitted immediately upon `SOCK_SEQPACKET` `connect()`, on every model load/unload/reconfigure, and at the start of every generation or replay flight (`flags & kTapMetaGenStart`).

```text
Offset  Size  Type       Field
0       4     uint32     magic          = 0x54454D49 ("IMET")
4       2     uint16     version        = 1
6       2     uint16     flags          bit0=loaded, bit1=has_logits, bit2=has_wpk,
                                        bit3=has_attn, bit4=gen_start
8       4     uint32     stream_epoch   monotonic model/reconfigure epoch
12      4     uint32     num_layers     total layers in active model (0 if unloaded)
16      4     uint32     hidden_dim     hidden dimension H (0 if unloaded)
20      4     uint32     vocab_size     vocabulary size V
24      2     uint16     num_taps       number of entries in tap_layers[]
26      2     uint16     model_id_len   byte length of UTF-8 model_id
28      2     uint16     family_len     byte length of UTF-8 family
30      2     uint16     labels_len     byte length of NUL-delimited tap_labels
32      4     uint32     wpk_dim        projected W_PK dimension (e.g. 256) or 0
36      4     uint32     wpk_tap_index  index into tap_layers[] projected by W_PK (0xFFFFFFFF if none)
40      8     uint64     timestamp_us   steady_clock microseconds

Trailing payload (immediately at offset 48):
  1. int32  tap_layers[num_taps]     (4 * num_taps bytes) — exact model layer indices
  2. utf8   model_id[model_id_len]   (not NUL-terminated)
  3. utf8   family[family_len]       (not NUL-terminated)
  4. utf8   labels[labels_len]       ('\0'-separated tap labels, optional)
```

> **Early-depth coverage:** Every Autobrane backend's `tap_layers[]` already includes an early-depth ~25–35% layer (e.g. `L9` on 40-layer Qwen 4, `L9`/`L14` on 40-layer DeepSeek/NemoChonk, `V11`/`V17` on Inkling). Subscribers can locate the exact layer index directly from `IMET.tap_layers[]`.

---

### 2. `ITAP` / `IXEN` — BF16 Residual Taps (40 B header + BF16 payload)

```text
Offset  Size  Type       Field
0       4     uint32     magic          = 0x50415449 ("ITAP") or 0x4E455849 ("IXEN")
4       2     uint16     version        = 1
6       2     uint16     phase          0=Prefill, 1=Decode, 2=Idle
8       2     uint16     num_taps       row count (0 when phase==Idle)
10      2     uint16     hidden_dim     H
12      4     uint32     seq            monotonic packet sequence number
16      4     int32      token_id       associated token ID (-1 if none)
20      4     int32      pos            sequence position
24      2     uint16     spec_accepted  accepted speculative drafts in step
26      2     uint16     spec_width     speculative verify width
28      4     uint32     reserved       packed thermal/thinking metadata:
                                        bit31=valid, bit30=in_thinking,
                                        bits23..16=accept_or_boost, bits15..0=eff_temp*1000
32      8     uint64     timestamp_us   steady_clock microseconds

Trailing payload:
  uint16[num_taps * hidden_dim] raw IEEE bfloat16 (convert to float32 via (uint32(b) << 16))
```

---

### 3. `ITOK` — Token IDs (24 B header + `int32[]` payload)

```text
Offset  Size  Type       Field
0       4     uint32     magic          = 0x4B4F5449 ("ITOK")
4       2     uint16     version        = 1
6       2     uint16     phase          0=Prefill, 1=Decode
8       2     uint16     num_tokens     count of int32 token IDs
10      2     uint16     reserved       0
12      4     int32      pos            sequence position
16      8     uint64     timestamp_us   steady_clock microseconds

Trailing payload:
  int32[num_tokens] exact token IDs
```

---

### 4. `ILOG` — Per-Token Logit Uncertainty Scalars (56 B fixed)

Emitted per decoded token right after `ITAP` with the **same `seq`, `pos`, and `token_id`**. Unavailable float fields are encoded as quiet `NaN` with their corresponding `flags` bit cleared.

```text
Offset  Size  Type       Field
0       4     uint32     magic          = 0x474F4C49 ("ILOG")
4       2     uint16     version        = 1
6       2     uint16     phase          0=Prefill, 1=Decode
8       4     uint32     seq            matches associated ITAP seq
12      4     int32      token_id       emitted token ID (-1 if none)
16      4     int32      pos            sequence position
20      4     uint32     flags          bit0=valid_entropy, bit1=valid_top1,
                                        bit2=valid_margin, bit3=valid_varentropy,
                                        bit4=valid_selected_prob, bit5=in_thinking,
                                        bit6=exact_full_vocab
24      4     float32    entropy_nats   T=1 Shannon entropy H = -sum p log p (nats)
28      4     float32    top1_prob      T=1 max token probability p_1 in [0, 1]
32      4     float32    top2_margin    T=1 probability margin (p_1 - p_2) in [0, 1]
36      4     float32    varentropy     T=1 varentropy Var(-log p) (nats^2)
40      4     float32    eff_temp       effective sampling temperature applied (0 = greedy)
44      4     float32    selected_prob  T=1 probability of emitted token_id (or NaN)
48      8     uint64     timestamp_us   steady_clock microseconds
```

---

### 5. `IXPK` — Optional Projected 256D `W_PK` Vector (48 B header + vector payload)

Emitted automatically whenever a Xenobrane `.xbrn2` bundle or Autobrane `.bin` pack with a matching `hidden_dim` is found in `xenobrane_dir` for the active model. Uses the exact same centered unit-sphere Plato's Key projection as `XenobraneMath::project_residual_full`.

```text
Offset  Size  Type       Field
0       4     uint32     magic                = 0x4B505849 ("IXPK")
4       2     uint16     version              = 1
6       2     uint16     phase                0=Prefill, 1=Decode
8       4     uint32     seq                  matches associated ITAP seq
12      4     int32      token_id             associated token ID
16      4     int32      pos                  sequence position
20      2     uint16     k_dim                projected dimension (typically 256)
22      2     uint16     dtype                0=float32 (k_dim*4 B), 1=bf16 (k_dim*2 B)
24      4     int32      source_layer         exact model layer index projected
28      2     uint16     source_tap_index     index into IMET.tap_layers[] projected
30      2     uint16     flags                bit0=unit_norm
32      4     float32    brane_explained_var  fraction of centered residual variance inside W_PK [0, 1]
36      4     float32    out_of_brane_ratio   sqrt(1 - brane_explained_var)
40      8     uint64     timestamp_us         steady_clock microseconds

Trailing payload:
  float32[k_dim] (when dtype == 0) or uint16[k_dim] bf16 (when dtype == 1)
```

---

### 6. `IATN` — Reserved Optional Attention-Band Masses (32 B header + float32 payload)

```text
Offset  Size  Type       Field
0       4     uint32     magic          = 0x4E544149 ("IATN")
4       2     uint16     version        = 1
6       2     uint16     phase          0=Prefill, 1=Decode
8       4     uint32     seq            matches associated ITAP seq
12      4     int32      token_id       associated token ID
16      4     int32      pos            sequence position
20      2     uint16     num_layers     number of reported layers
22      2     uint16     num_bands      number of bands per layer (e.g. 4: sink/local/mid/far)
24      8     uint64     timestamp_us   steady_clock microseconds

Trailing payload:
  float32[num_layers * num_bands] row-major band probability masses
```

---

## Quick Start (Python)

```bash
# Subscribe to the multi-subscriber SOCK_SEQPACKET stream while Studio is running:
python3 scripts/tap_subscribe.py

# Or emit newline-delimited JSON for logging / routing pipelines:
python3 scripts/tap_subscribe.py --json
```
