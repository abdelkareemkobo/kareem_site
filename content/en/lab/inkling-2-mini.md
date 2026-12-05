---
permalink: /en/lab/inkling-2-mini
title: "Inkling-2-Mini · Lossless Spec Decode"
description: "Kobo Lab recipe: Inkling-2-Mini (26.4B looped MoE, NVFP4 + Q4_0) on Snapdragon X2 Elite under Omarchy Linux. Expert-budgeted lossless spec decode reaches 45.61 tok/s (1.49x best plain decode, 9.1x stock llama.cpp) with 64/64 exact parity."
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
  - inkling-2-mini
toc: false
comments: false
---
## The question and measured result

Can speculative decoding speed up a bandwidth-bound 26.4B looped MoE model on a 35 W laptop without waking extra experts or changing a single token?

- **Setup:** Snapdragon X2 Elite (SC8480XP), Omarchy Linux, `NVFP4` experts + `Q4_0`, `taskset -c 6-17 -t 12`, `-c 2048`, F16 KV, Flash Attention, greedy sampling, timed major faults discarded.
- **Decode (end-to-end lossless K=4):** **45.61 tok/s** median (`46.04 tok/s` single clean `K=12` run). That is **1.49x** our tuned `30.51 tok/s` plain M=1 baseline and **9.1x** stock `llama.cpp` (`5.0 tok/s` decode, `6.7 tok/s` pp256 prefill).
- **Parity & thermals:** **64/64** exact greedy match against the serial oracle on every arm; **69.1 °C CPU / 64.5 °C DSP** peak on the reference row.

## Why plain MoE speculative decoding usually loses

In plain decode, Inkling-2-Mini streams **2.90 GB** of active weights per token.

At the **136 GB/s** spec bandwidth, that sets a **46.9 tok/s** plain-decode *physics ceiling*.

Standard speculative decoding fails here because every drafted token routes to different experts, waking *more* weights per step instead of fewer.

## How expert-budgeted verification fixes it

Before verifying a draft batch, we cap how many new experts it may wake.

Accepted tokens then share a single pass over the active weights, letting spec decode approach the **46.9 tok/s** ceiling with zero quality loss.

## Where the claim stops holding

- **Workload bound:** the `45.61 tok/s` speedup is measured on a prompt-copying "Python edit" workload. On open-ended coding, the drafter stayed at `K=0` (`28.7 vs 27.3 tok/s`).
- **Kernel-only vs. full model:** our Hexagon HVX MoE kernel ran one layer in `328.1 us` (`109.2 GB/s`, *kernel-only*), but at full-model level in Q8 it scored `19.58 tok/s` vs `24.57 tok/s` on CPU and was rejected.

## Takeaway

On bandwidth-bound MoE models, speculative decoding only wins when you budget expert activation.

Use prompt-copying spec decode for code edits and refactors, and expect plain-decode speed (~30.5 tok/s) on open-ended generation.
