---
permalink: /en/lab/cohere-transcribe-2-rtx5090
title: "Cohere Transcribe 2.0 · RTX 5090 + Ryzen 9 9950X"
description: "Kobo Lab recipe: Cohere Transcribe 2.0 Nano (450M) and 2B verified on RTX 5090 (32 GB) + AMD Ryzen 9 9950X. 551x RT Arabic (18.2 ms) and 742x RT English (13.5 ms) on CUDA Graph, 2,074x RT 8-layer alignment (4.8 ms), and 107x RT on Zen 5 AVX-512 with 64/64 + 42/42 exact parity."
section: lab
series: local-ai
seriesStep: 40
date: 2026-12-08
lang: en
dir: ltr
publish: true
tags:
  - rtx-5090
  - ryzen-9950x
  - avx-512
  - asr
  - cohere-transcribe
  - arabic-nlp
toc: false
comments: false
---
<div class="c2-race-mount" data-lang="en" data-hw="desktop"></div>
<script src="/static/cohere2-race-widget.js" defer></script>

## Why this works on RTX 5090 + Ryzen 9 9950X

1. **RTX 5090 Blackwell CUDA Graph (`551.3× RT` Arabic / `741.7× RT` English, `64/64` & `42/42` exact):** Running the entire encoder in cuBLAS BF16 Tensor Cores (`3.07 ms` for 10s of audio) and capturing the autoregressive decoder loop inside a conditional CUDA Graph brings Nano Arabic down from `116.84 ms` (PyTorch CUDA eager) to **`26.66 ms` (`375.9× RT`)** in pure BF16, and **`18.18 ms` (`551.3× RT`)** with an asymmetric 4-bit decoder — beating both `transcribe.cpp` CUDA BF16 (`19.60 ms`) and `Q4_K_M` (`21.75 ms`) with **0 word edits** and **0 NaNs** at `38 °C`.
2. **Ryzen 9 9950X Zen 5 hidden power (`107.2× RT` Arabic / `115.3× RT` English on CPU alone):** Native 512-bit `VDPBF16PS` (BF16) and `VPDPBUSD` (`Q4_0` weights × `Q8` activations) on **16 physical cores** (`taskset -c 0-15`) runs Nano Arabic in **`191.81 ms` (`52.2× RT`)** lossless BF16 (**4.3× faster** than `transcribe.cpp` CPU BF16 at `823.73 ms`) and **`93.50 ms` (`107.2× RT`)** with the 4-bit decoder (**3.2× faster** than `transcribe.cpp` CPU `Q4_K_M` at `295.23 ms`). Avoiding 32-thread SMT prevented a **2.5× slowdown** (`480.76 ms`).
3. **2,074× RT forced alignment & pipelined Hybrid mode:** Stopping at the model's built-in 8-layer CTC head aligns a 10-second clip in **`4.83–4.85 ms` (`2,066–2,074× RT`)** on RTX 5090 and **`31.50–35.27 ms` (`284–318× RT`)** on 9950X. Pipelining CPU Mel/Viterbi with GPU ASR + CTC sustains **`366.6× RT` Arabic** and **`526.7× RT` English** end-to-end (`186.4× / 262.4×` on the 2B flagship).

## Scoreboard (10.02s FLEURS clips, exact 64/64 AR & 42/42 EN)

| Engine & mode | Nano Arabic | Nano English | 2B Arabic | 2B English |
|---|---:|---:|---:|---:|
| PyTorch CPU BF16 (9950X) | `28.7×` (`348.7 ms`) | `40.3×` (`248.4 ms`) | `12.7×` (`788.2 ms`) | `15.9×` (`629.8 ms`) |
| `transcribe.cpp` CPU BF16 / `Q4_K_M` | `12.2×` / `33.9×` | `16.4×` / `43.7×` | — | — |
| **Native Zen 5 AVX-512 BF16 (16P)** | **`52.2×` (`191.8 ms`)** | **`66.6×` (`150.5 ms`)** | **`17.1×` (`584.6 ms`)** | **`20.7×` (`484.9 ms`)** |
| **Native Zen 5 AVX-512 `Q4_0` (16P)** | **`107.2×` (`93.5 ms`)** | **`115.3×` (`86.9 ms`)** | **`25.0×` (`400.5 ms`)** | **`27.2×` (`367.9 ms`)** |
| PyTorch CUDA BF16 eager (5090) | `85.8×` (`116.8 ms`) | `129.9×` (`77.2 ms`) | `50.9×` (`196.9 ms`) | `75.0×` (`133.6 ms`) |
| PyTorch CUDA compiled + static dec | `248.5×` (`40.3 ms`) | `328.1×` (`30.5 ms`) | `138.2×` (`72.5 ms`) | `184.2×` (`54.4 ms`) |
| `transcribe.cpp` CUDA BF16 / `Q4_K_M` | `511.3×` / `460.7×` | `696.2×` / `599.0×` | — | — |
| **Native CUDA BF16 Graph (5090)** | **`375.9×` (`26.7 ms`)** | **`535.0×` (`18.7 ms`)** | **`190.2×` (`52.7 ms`)** | **`266.4×` (`37.6 ms`)** |
| **Native CUDA `Q4_0` Graph (5090)** | **`551.3×` (`18.2 ms`)** | **`741.7×` (`13.5 ms`)** | **`227.5×` (`44.0 ms`)** | **`313.7×` (`31.9 ms`)** |
| **8-Layer Forced Aligner (5090 / 9950X)** | **`2,066×` / `284×`** | **`2,075×` / `318×`** | **`1,701×` / `151×`** | **`1,854×` / `153×`** |

[Read the full Cohere Transcribe 2.0 engineering post](/blog/snapdragon-x2-cohere-transcribe-2-lossless.html) · [Compare with Snapdragon X2 Elite](/en/lab/cohere-transcribe-2-nano.html) · [Back to Kobo Lab](/en/lab/index.html)
