---
permalink: /en/lab/inkling-2-mini
title: "Inkling-2-Mini · Lossless Spec Decode"
description: "Kobo Lab recipe: Inkling-2-Mini (26.4B looped MoE, NVFP4 + Q4_0) on Snapdragon X2 Elite under Omarchy Linux. Expert-budgeted lossless spec decode reaches 45.61 tok/s (1.49x best plain decode, 9.1x stock llama.cpp) with 64/64 exact parity."
section: lab
series: local-ai
seriesStep: 20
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
  - inkling-2-mini
toc: false
comments: false
---
## Why it worked

1. **Expert-budgeted speculative decoding (`30.51 → 45.61 tok/s`, `1.49×` plain / `9.1×` stock):** Plain decode streams `2.90 GB` of active weights per token (`46.9 tok/s` ceiling at `136 GB/s`, which is one engine's limit; with all engines reading at once the RAM gives `186.6 GB/s`, so about `64 tok/s`), and naive spec decode loses because each drafted token wakes extra experts. Capping new experts per draft batch lets accepted tokens share one weight pass, hitting `45.61 tok/s` median at `K=4` (`46.04 tok/s` single clean `K=12` run) vs. `5.0 tok/s` decode and `6.7 tok/s` `pp256` on stock `llama.cpp`.
2. **Exact greedy parity and cool thermals (`64/64`):** Every speculative arm matched the serial greedy oracle `64/64` on `NVFP4` experts + `Q4_0` (`-c 2048`, F16 KV, Flash Attention, timed major faults discarded), peaking at `69.1 °C` CPU and `64.5 °C` DSP on the reference row.
3. **Workload and full-model honesty beat microbenchmarks:** The `45.61 tok/s` speedup holds on prompt-copying code edits ("Python edit"), while open-ended coding stayed at `K=0` (`28.7 vs 27.3 tok/s`). Likewise, our single-layer Hexagon HVX MoE kernel hit `328.1 µs` (`109.2 GB/s`, *kernel-only*), but full-model Q8 dropped to `19.58 tok/s` vs. `24.57 tok/s` on CPU and was rejected.

## Run this today

```bash
systemd-run --user --scope -p MemorySwapMax=0 \
  powerprofilesctl launch -p power-saver -- \
  taskset -c 6-17 llama-server -m Inkling-2-Mini-NVFP4-Q4_0-outq4.gguf \
    -c 2048 -t 12 -tb 12 -nr \
    --spec-type ngram-mod --spec-ngram-mod-n-max 8
```

Upstream `ngram-mod` is lossless today on `llama.cpp` (expect near plain-decode speed around `30.5 tok/s`; the expert-budget cap behind `45.61 tok/s` is not upstream yet).

## What applies to your machine

| Scope | Works on | What you get |
| --- | --- | --- |
| **Everyone** | Any bandwidth-bound MoE workflow | Lossless `ngram-mod` spec decode for code edits and refactors, plus the rule to cap expert activation before verifying draft batches. |
| **Architecture / OS** | Linux + `llama.cpp` (and ARMv8.6-A CPUs) | Zero-swap cgroup isolation (`MemorySwapMax=0`), F16 KV + Flash Attention, and upstream ARMv8.6 PRs (`#33837`, `#33872`, `#33873`). |
| **This chip only** | Snapdragon X2 Elite (SC8480XP) | 12 Prime-core pinning (`taskset -c 6-17 -t 12`), `NVFP4 + Q4_0` decode (`30.51 → 45.61 tok/s`), and the measured `69.1 °C` CPU / `64.5 °C` DSP envelope. |

← [Back to Kobo Lab](/en/lab/index.html)
