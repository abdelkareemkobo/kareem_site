---
permalink: /en/lab/llama-3-2-1b
title: "Llama-3.2-1B · Hexagon HMX + EAGLE-3"
description: "Kobo Lab recipe: Llama-3.2-1B (Q4_0 -> W4A8) on Snapdragon X2 Elite under Omarchy Linux. 379 to 13,716.3 tok/s pp512 prefill (36.2x CPU, 1.92x Qualcomm's reported HTP rate) and 115.5 to 257.6 tok/s lossless EAGLE-3 decode, 64/64 exact parity."
section: lab
date: 2026-12-05
lang: en
dir: ltr
publish: true
tags:
  - snapdragon-x2-elite
  - omarchy-linux
  - hexagon-npu
  - local-llm
  - llama-cpp
toc: false
comments: false
---
## Why it worked

1. **Persistent Hexagon v81 HMX ring and native 4-bit VTCM:** Keeping the NPU graph resident on a `1.5 us` ring eliminates per-op RPC and reload stalls (`10,933 tok/s` at `W8A8`), and streaming native 4-bit weights into VTCM with 2-plane writeback halves weight traffic to `12,912 tok/s`.
2. **True `CPU ‖ NPU` overlap beats the vendor figure:** Running Oryon KV-head-group attention concurrently with HMX projections reaches `13,716.3 tok/s` end-to-end `pp512` median (`13,818.6 tok/s` peak, `36.2x` CPU, and `1.92x` Qualcomm's vendor-reported `7,137 tok/s` HTP number, which was not re-measured locally). The full run stays at `52.9 °C` DSP (`68.7 °C` CPU) with `64/64` exact greedy parity (`58.65M` byte-identical KV/hidden values across 52 accepted runs).
3. **Lossless EAGLE-3 breaks the `178.5 tok/s` DRAM decode wall:** Plain `M=1` Oryon decode tops out at `146.6 tok/s` because each token must read the full weights from DRAM. Pairing a `68.7 MB` `Q4_0` EAGLE-3 draft head with batched `i8mm` verification checks three drafted tokens per DRAM pass, delivering `257.6 tok/s` on coding (`184.9–257.6 tok/s` across six open-ended prompts) with `1,152 / 1,152` exact token IDs.

## Run this today

```bash
# Pin to the 12 Oryon Prime cores on Snapdragon X2 Elite (SC8480XP)
taskset -c 6-17 llama-bench -m llama-3.2-1b-q4_0.gguf -t 12 -p 512 -n 128
```

This runs the portable ARM64 `llama.cpp` CPU baseline on Omarchy Linux; ARM64 `BFDOT` tuning lives in `llama.cpp#33837` and Snapdragon X2 hardware detection in `omarchy-local-ai#203`. The `13,716.3 tok/s` prefill path requires the Hexagon v81 HMX `dma-buf` NPU ring, and the `257.6 tok/s` decode path adds the `68.7 MB` `Q4_0` EAGLE-3 draft head.

## What applies to your machine

| Scope | Works on | What you get |
| --- | --- | --- |
| **Everyone** | Any Linux machine | Persistent resident-graph serving pattern that eliminates cold-start and per-prompt reload stalls. |
| **Architecture / OS** | Any ARMv8.6-A Linux laptop + Omarchy | Prime-core `taskset` pinning, `BFDOT` (`llama.cpp#33837`), and hardware detection (`omarchy-local-ai#203`). |
| **This chip only** | Snapdragon X2 Elite (Hexagon v81 HMX NPU) | Resident `dma-buf` HMX ring hitting `13,716.3 tok/s` prefill (`1.92x` vendor-reported HTP) at `52.9 °C` DSP, plus `257.6 tok/s` lossless EAGLE-3 decode. |

[Back to Kobo Lab](/en/lab/index.html)
