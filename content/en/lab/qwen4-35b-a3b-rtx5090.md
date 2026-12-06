---
permalink: /en/lab/qwen4-35b-a3b-rtx5090
title: "Qwen4-35B-A3B · RTX 5090 (32 GB)"
description: "Kobo Lab recipe: Qwen4-35B-A3B (UD-Q4_K_XL) locally verified on RTX 5090 (32 GB) + Ryzen 9 9950X. 271.1 tok/s plain lossless (+32.7%, 275.1 server), 10,853 tok/s pp512 (2.02x), 1,008 tok/s adaptive code edit, 2,269 tok/s steady SSE, and full 256K context in 32 GB VRAM with 64/64 exact parity."
section: lab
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
## The question and verified result

How fast can a single **32 GB RTX 5090** paired with a **Ryzen 9 9950X** run **Qwen4-35B-A3B** (`UD-Q4_K_XL`, 100% lossless) from plain single-token decode all the way to real-world HTTP serving and full 256K context — without dropping a single token of greedy parity?

- **Plain lossless decode (`tg128`):** `204.3 -> 271.1 tok/s` (**+32.7%**), **`275.1 tok/s`** via server, with **64/64 exact parity** at **49 °C** GPU peak and **0 swap**.
- **Prefill (`pp512`):** `5,380 -> 10,853 tok/s` (**2.02x** faster).
- **Adaptive speculative decoding (`Q8_0` `DFlash2` `412 MB` + `ngram-mod`):** **`275.4 tok/s`** on hard refactors (no slowdown!), **`809.8 tok/s`** on reasoning, and **`1,007.9 tok/s`** on code edits (**100%** exact parity across 126 runs).
- **Real-world HTTP/SSE serving:** **`1,829 tok/s`** steady SSE at `n=256`, **`2,269 tok/s`** steady SSE at `n=512`, and **`1,193 tok/s`** on warm `n=64` HTTP requests (192 verified HTTP runs, `61 °C` max).
- **Full 256K context inside 32 GB VRAM:** `262,080` input tokens fit cleanly in VRAM (**`30.28 GiB`** `f16` KV / **`27.87 GiB`** `q8_0` KV, 0 swap), with multi-turn prefix reuse slashing 32K TTFT from **`3,750 -> 83 ms`** (**45x**) and 128K TTFT from **`15,430 -> 93 ms`** (**166x**).

## Why plain decode jumped from 204.3 to 271.1 tok/s

Four simple hardware-aligned changes removed wasted latency and memory traffic without changing a single output bit:

- **Pinning dispatch to one Zen 5 CCD (`cores 8–15`):** A dual-CCD Ryzen 9 9950X pays an Infinity Fabric tax whenever host threads bounce between chiplets. Pinning `llama-server` to a single CCD keeps GPU dispatch jitter flat.
- **Fitting all 30 Gated DeltaNet states inside L2 cache:** Qwen4's 30 recurrent Gated DeltaNet states total exactly **`60.00 MiB`** — matching the RTX 5090's **`60 MiB`** persistent L2 cache set-aside. Keeping those states on-chip eliminates repeated GDDR7 round-trips on every generated token.
- **Bypassing the sparse attention indexer when `n_past <= top_k`:** When the prompt is shorter than or equal to the sparse top-k budget, every token is selected anyway. Skipping the indexer scores avoids wasted work on both GPU and ARM64 CPU (now open upstream as [ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873)).
- **Fusing `q8_1` activation quantization + GPU argmax:** Fusing quantization and keeping token selection on the GPU cuts kernel-launch overhead and host-device sync stalls.

## Persistent cooperative CUDA kernel prototype (Layer 0)

Even with CUDA graphs, launching dozens of small kernels per transformer layer leaves a gap between `271.1 tok/s` and the RTX 5090's **`577.01 tok/s`** cold GDDR7 physics ceiling.

To measure how much headroom remains, I built a single-launch persistent cooperative CUDA kernel across all **170 SMs** for Layer 0, cutting grid barriers from **`22 -> 13`**:

- **Layer-0 step time (*kernel-only*):** `107.30 µs -> 75.74 µs` (**1.42x** faster than CUDA graphs).
- **Measured cold weight bandwidth:** **`866.4 GB/s`** (`48.3%` of peak GDDR7).
- **Correctness:** **`8/8`** exact top-8 routed experts, **`1.1e-7`** relative L2 error, and **`0`** `compute-sanitizer` errors.
- **40-layer projection:** **`~412 tok/s`** plain lossless decode if extended across the full model (*prototype projection, not yet end-to-end*).

## Why the adaptive speculation gate matters

Speculative decoding is famous for speeding up easy completions while silently *slowing down* hard refactors when draft acceptance drops. Pairing a lightweight `Q8_0` `DFlash2` draft (`412 MB`) + `ngram-mod` with an **online adaptive speculation gate** monitors acceptance in real time and automatically falls back to plain decode when drafting stops paying off:

- **Hard refactor:** `188.6 -> 275.4 tok/s` (matches plain server speed instead of regressing).
- **Reasoning:** **`809.8 tok/s`** (`100%` exact parity).
- **Code edit:** **`1,007.9 tok/s`** (`100%` exact parity).

## Bit-exact BF16 compression proof (`DFloat11`)

To test how much VRAM can be reclaimed without *any* quantization loss, I verified lossless BF16 exponent-Huffman compression (`DFloat11`) across all **330 BF16 tensors** of `Inkling-2-Mini`:

- **Differing bits:** **`0`** (`100.000%` bit-for-bit identical reconstruction).
- **Effective bit-width:** **`16.0 -> 10.97 bits/weight`** (`31.45%` smaller).
- **VRAM saved:** **`3.57 GB`** (`11.36 GB -> 7.78 GB`, including framing and codebooks).

## Public open-source PRs

Everything clean enough to help the broader community is going upstream:

- [ggml-org/llama.cpp#33837](https://github.com/ggml-org/llama.cpp/pull/33837) — ARMv8.6-A `BFDOT` (`vbfdotq_f32`) path in `ggml_vec_dot_bf16`.
- [ggml-org/llama.cpp#33872](https://github.com/ggml-org/llama.cpp/pull/33872) — ARMv8.6-A `i8mm` 2x2 tiles in `MUL_MAT_ID` and `Q5_K`.
- [ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873) — Lossless `qwen4exp` QSA lightning-indexer prefix bypass (`n_past <= top_k`).
- [omacom/omarchy-local-ai#203](https://github.com/omacom/omarchy-local-ai/pull/203) — Snapdragon X2 Elite (`qcom,glymur`) + 48 GB RAM class detection.

To compare with a 35 W Linux laptop running the exact same checkpoint (plus live Hexagon v81 HMX multimodal vision), see the [Snapdragon X2 Elite Qwen4-35B-A3B recipe](/en/lab/qwen4-35b-a3b.html).
