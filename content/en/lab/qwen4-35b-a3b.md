---
permalink: /en/lab/qwen4-35b-a3b
title: "Qwen4-35B-A3B · Async CPU ‖ NPU"
description: "Kobo Lab recipe: Qwen4-35B-A3B (UD-Q4_K_XL, 33.75 GiB) on Snapdragon X2 Elite under Omarchy Linux. Async Hexagon HMX + Oryon BFDOT/i8mm reaches 184.38 tok/s pp214 prefill (2.68x CPU) and 32.06 tok/s plain M=1 decode at 61.7 °C, 64/64 exact, 0 swap."
section: lab
series: local-ai
seriesStep: 30
date: 2026-12-05
modified: 2026-12-06
lang: en
dir: ltr
publish: true
tags:
  - snapdragon-x2-elite
  - omarchy-linux
  - hexagon-npu
  - local-llm
  - llama-cpp
  - qwen4
toc: false
comments: false
---
## Why it worked

1. **Profiling caught a hidden scalar BF16 loop (`653 ms`, 33% of prefill).** A 19-line ARMv8.6 `BFDOT` kernel (`#33837`), 2×2 `i8mm` MoE tiles (`#33872`), and QSA prefix bypass (`#33873`) pushed plain lossless decode past `32 tok/s` (`57.7 tok/s` warm `mtp+ngram`, `64/64` exact).
2. **Async `CPU ‖ NPU` overlap.** Packing 405 dense `Q8_0` ops into `1.68 GiB` dma-buf on Hexagon v81 HMX lifted `pp214` prefill from `68.7 -> 184.4 tok/s` (`2.68×`) and sped up `768×768` multimodal vision encode `2.54×` (`4,658 -> 1,837 ms`).
3. **Honest thermal and physics boundaries.** Locking Prime cores to `2.611 GHz` keeps a `33.75 GiB` model repeatable at `61.7 °C` (`4.454 GHz` hit `89.6 °C` and was discarded), against a `47.02 tok/s` one-engine DRAM ceiling (`142 GB/s`). With all engines reading at once, the RAM gives `186.6 GB/s`, which raises the ceiling to about `62 tok/s`.

## Run this today

```bash
cmake -B build -DGGML_NATIVE=ON \
  -DCMAKE_C_FLAGS="-march=armv8.6-a+i8mm+bf16+dotprod" \
  -DCMAKE_CXX_FLAGS="-march=armv8.6-a+i8mm+bf16+dotprod"
cmake --build build --target llama-cli -j$(nproc)

taskset -c 6-17 ./build/bin/llama-cli \
  -m Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
  -t 12 -ngl 0 -fa on
```

Upstream PRs: [llama.cpp#33837](https://github.com/ggml-org/llama.cpp/pull/33837) (`BFDOT`), [llama.cpp#33872](https://github.com/ggml-org/llama.cpp/pull/33872) (`2×2 i8mm` MoE), [llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873) (QSA prefix bypass), and [omarchy-local-ai#203](https://github.com/omacom/omarchy-local-ai/pull/203) (Snapdragon X2 Elite + 48 GB class).

## What applies to your machine

| Scope | Works on | What you get |
| --- | --- | --- |
| **Everyone** | Any CPU/GPU on `llama.cpp` | QSA prefix bypass (`#33873`, `+11.7–16.1%` plain decode) + `mtp+ngram` code-edit recipe. |
| **Architecture / OS** | Any ARMv8.6-A Linux/macOS machine (Snapdragon, Apple Silicon, Graviton) + Omarchy | `BFDOT` (`#33837`), 2×2 `i8mm` MoE tiles (`#33872`), Prime-core `taskset`, `omarchy-local-ai#203`. |
| **This chip only** | Snapdragon X2 Elite (SC8480XP, Hexagon v81 NPU) | Async `CPU ‖ NPU` HMX prefill (`184.4 tok/s`), 110-op ViT vision offload (`2.54×`), `2.611 GHz` thermal clamp (`61.7 °C`). |

Companion discrete-GPU reference on the same checkpoint: [RTX 5090 (32 GB) recipe](/en/lab/qwen4-35b-a3b-rtx5090.html).
