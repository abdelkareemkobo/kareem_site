---
permalink: /en/lab/qwen4-35b-a3b-rtx5090
title: "Qwen4-35B-A3B · RTX 5090 (32 GB)"
description: "Kobo Lab recipe: Qwen4-35B-A3B (UD-Q4_K_XL) locally verified on RTX 5090 (32 GB) + Ryzen 9 9950X. 271.1 tok/s plain lossless (+32.7%, 275.1 server), 10,853 tok/s pp512 (2.02x), 1,008 tok/s adaptive code edit, 2,269 tok/s steady SSE, and full 256K context in 32 GB VRAM with 64/64 exact parity."
section: lab
series: local-ai
seriesStep: 50
date: 2026-12-05
modified: 2026-12-06
lang: en
dir: ltr
publish: true
tags:
  - rtx-5090
  - qwen4
  - local-llm
  - llama-cpp
toc: false
comments: false
---
## Why it worked

1. **Zero-waste plain decode (`204.3 -> 271.1 tok/s`, `275.1` server, `64/64` exact):** Pinning dispatch to one Zen 5 CCD (`cores 8–15`) eliminates Infinity Fabric jitter, while holding all 30 Gated DeltaNet states (`60.00 MiB`) in the RTX 5090's 60 MiB persistent L2 cache cuts GDDR7 round-trips. Bypassing the sparse attention indexer when `n_past <= top_k` ([`#33873`](https://github.com/ggml-org/llama.cpp/pull/33873)) removes wasted work before a single token is routed.
2. **Adaptive speculation gate (`809.8 tok/s` reasoning, `1,007.9 tok/s` code edits, `275.4 tok/s` hard refactors):** Pairing a lightweight `Q8_0` `DFlash2` draft (`412 MB`) and `ngram-mod` with a live acceptance gate turns off drafting the instant hit rate drops. You get 3–4x bursts on structured generation with zero slowdown on hard refactors and 100% exact parity.
3. **Headroom below the `577 tok/s` GDDR7 ceiling (*kernel-only*):** A single-launch 170-SM persistent cooperative CUDA kernel runs Layer 0 in `75.74 µs` (1.42x faster than CUDA graphs, `8/8` exact experts), and lossless `DFloat11` BF16 packs weights to `10.97 bits/wt` with `0` differing bits. Both prototypes prove how much memory and launch overhead still sits on the table.

## Run this today

Reproduce the verified full-256K lossless server setup on Linux (`27.87 GiB` VRAM, 0 swap) by pinning to a single Zen 5 CCD:

```bash
taskset -c 8-15 llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
  -ngl 99 -c 262144 -fa on \
  -ctk q8_0 -ctv q8_0
```

Upstream PR for the lossless QSA sparse-indexer prefix bypass: [ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873).

## What applies to your machine

| Scope | Works on | What you get |
| :--- | :--- | :--- |
| **Everyone** | Any CPU/GPU on `llama.cpp` | QSA prefix bypass ([`#33873`](https://github.com/ggml-org/llama.cpp/pull/33873)), `q8_0` KV 256K context recipe, prefix caching (`83–93 ms` TTFT), adaptive `DFlash2 + ngram-mod` pattern. |
| **Architecture / OS** | Dual-CCD Ryzen + Linux NVIDIA GPUs | Single-CCD `taskset` pinning (`cores 8–15`), fused `q8_1` quant + GPU argmax, `-fa on` + CUDA graphs. |
| **This chip only** | RTX 5090 (32 GB, `sm_120`) | 60 MiB L2 DeltaNet persistence, 170-SM persistent cooperative CUDA kernel (*kernel-only*), fused `DFloat11` BF16 GEMV (*kernel-only*). |

Read the [full RTX 5090 deep-dive post](/blog/rtx-5090-qwen4-35b-a3b) or compare against the [Snapdragon X2 Elite laptop recipe](/en/lab/qwen4-35b-a3b.html).
