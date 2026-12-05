---
permalink: /en/lab/qwen4-35b-a3b-rtx5090
title: "Qwen4-35B-A3B · RTX 5090 (32 GB)"
description: "Kobo Lab recipe: Qwen4-35B-A3B (UD-Q4_K_XL) on one RTX 5090 (32 GB) with llama.cpp. Keeps ~24.7 GB of hot weights in VRAM and ~11.5 GB of engram tables in system RAM; 167–175 tok/s plain and 224 tok/s with MTP depth 2 (vendor-reported, pending local run)."
section: lab
date: 2026-12-05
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
## The question and reported baseline

How fast can one 32 GB RTX 5090 run Qwen4-35B-A3B (`UD-Q4_K_XL`, `33.75 GiB`) without shrinking context or spilling hot expert weights to CPU?

- **Plain decode (*vendor-reported*):** **167–175 tok/s** with `llama.cpp` CUDA.
- **MTP depth 2 (*vendor-reported*):** **224 tok/s** (+30%).
- **Memory split:** about **24.7 GB VRAM** for hot weights plus **11.5 GB system RAM** for the engram tables.
- **Status:** every figure on this page is *vendor-reported* and not yet measured on our rig.

## Why splitting hot weights and engram tables fits 32 GB

Qwen4-35B-A3B has 35B total parameters, with only ~3B active per token.

Because the full `UD-Q4_K_XL` checkpoint plus engram tables exceeds 32 GB, this recipe keeps the hot weights on the GPU and parks the lookup tables in CPU RAM.

## What is still unverified here

My RTX 5090 is busy with a training run right now.

Once it is free, I will replace these figures with local end-to-end receipts:

- Warmup plus at least 3 timed runs on a fixed prompt.
- Exact **64/64 greedy parity** between plain decode and MTP depth 2.
- Peak GPU temperature and measured VRAM / system RAM footprints.

## Takeaway

Treat this page as a discrete-GPU reference and reproducible starting recipe, not a locally verified benchmark yet.

To see how close a 35 W Linux laptop gets on the same checkpoint, read the [Snapdragon X2 Elite Qwen4-35B-A3B recipe](/en/lab/qwen4-35b-a3b.html).
