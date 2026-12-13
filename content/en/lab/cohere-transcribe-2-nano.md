---
permalink: /en/lab/cohere-transcribe-2-nano
title: "Cohere Transcribe 2 Nano · Lossless X2 Elite ASR"
description: "Kobo Lab recipe: Cohere Transcribe 2.0 Nano (450M) and 2B lossless BF16/FP16 on Snapdragon X2 Elite under Omarchy Linux. 8.9x faster Arabic ASR (65.7x RT, 152.6 ms for 10s), 89.3x RT English, 59.0 C DSP, 64/64 + 42/42 exact parity."
section: lab
series: local-ai
seriesStep: 40
date: 2026-12-08
lang: en
dir: ltr
publish: true
tags:
  - snapdragon-x2-elite
  - omarchy-linux
  - hexagon-npu
  - asr
  - cohere-transcribe
  - arabic-nlp
toc: false
comments: false
---
<div class="c2-race-mount" data-lang="en"></div>
<script src="/static/cohere2-race-widget.js" defer></script>

## Why this works on Snapdragon X2 Elite

1. **Zero-quantization FP16 NPU matches Cohere 2.0's outlier profile:** Inspecting `fp8_scales.safetensors` revealed activation scale spikes up to `2,954×` the median (`4.35`) on layers 12, 13, and 19–23 `feed_forward{1,2}.down_proj`. Naive single-scale INT8 clips those layers, whereas full-precision **FP16 Hexagon HMX** (`max 65,504`) runs all 288 encoder GEMMs in `11.6 ms` DSP (`37.15 ms` full encoder, **`19.7×`** faster than PyTorch `730.4 ms`) with **`64/64`** Arabic and **`42/42`** English exact greedy token parity at **`59.0 °C` DSP**.
2. **Prime-core pinning + hardware `vbfdotq_f32` BF16 decoder:** Pinning to the 12 Oryon Prime cores (`taskset -c 6-17`), replacing mutex wakeups with an atomic spin-barrier, and streaming BF16 weights with `PRFM PLDL1STRM` lifted the 4-layer GQA decoder from `92.4 tok/s` (PyTorch) to **`546.6–572.9 tok/s`** (`63.6%` of the `900.5 tok/s` cold LPDDR5X ceiling) with zero quantization.
3. **Lossless memory efficiency (`688.8 MiB` RSS / `52.1 MiB` streaming buffer):** Releasing `mmap`'d BF16 encoder pages via `madvise(MADV_DONTNEED)` after staging cuts peak RSS nearly in half. For `cohere-transcribe-2.0` (2B, `4.1 GB`), 1-layer streaming runs at **`23.1× RT` (`434.6 ms`, `310 tok/s` decode)** inside **`102.1 MiB`** of accelerator memory (`39×` less than resident).

## Reproduce today (public baseline on Snapdragon X2 Elite)

```bash
# 1. Download official Hugging Face checkpoints (Nano 450M or 2B)
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir ./cohere-transcribe-2.0-nano

# 2. Pin PyTorch BF16 baseline to the 12 Oryon Prime cores (avoids E-core stragglers)
OMP_NUM_THREADS=12 taskset -c 6-17 python3 -c "
import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
m = AutoModelForSpeechSeq2Seq.from_pretrained('./cohere-transcribe-2.0-nano', dtype=torch.bfloat16)
print('Loaded lossless BF16:', sum(p.numel() for p in m.parameters())/1e6, 'M params')
"

# 3. Verify the 2,954x activation outlier spike yourself
python3 -c "
from safetensors.torch import load_file
s = sorted((float(v.max()), k) for k, v in load_file('./cohere-transcribe-2.0-nano/fp8_scales.safetensors').items())
print('median:', s[len(s)//2][0], '| top-3:', s[-3:])
"
```

> [!note] Custom C99 / Hexagon NPU runtime status
> The `65.7× RT` Arabic / `89.3× RT` English and `52–102 MiB` streaming receipts above were measured on our standalone C99 + Hexagon v81 FP16 prototype (`100%` lossless vs the PyTorch BF16 oracle above). That C99 runtime is not yet packaged as a public release; the general techniques are documented in full in the blog post below so any inference engine can adopt them.

## What applies to your machine

| Scope | Works on | What you get |
| --- | --- | --- |
| **Everyone** | Any Linux / macOS / Windows (x86 or ARM) | Outlier-aware precision choice (`fp8_scales.safetensors`), direct `safetensors` `mmap` + `MADV_DONTNEED`, load-time `BatchNorm1d` folding, built-in `aux_ctc` 80 ms timestamps, atomic spin-barrier, and 4-buffer scratch reuse. |
| **ARM64 Linux** | Any ARMv8.6-A+ laptop (Snapdragon, Graviton, Apple Silicon) | Hardware `vbfdotq_f32` BF16 decode (`546.6 tok/s` Nano / `310 tok/s` 2B), `PLDL1STRM` L2 protection, Prime-core pinning (`taskset -c 6-17`), and avoiding `+sve` on 128-bit SVE cores. |
| **Snapdragon X2 Elite** | ASUS Zenbook A16 (`SC8480XP`, Hexagon v81 NPU) | Persistent FP16 HMX encoder (`11.6 ms` Nano / `59.0 ms` 2B DSP, `59.0 °C` peak) and 1-layer streaming (`52–102 MiB` accelerator RAM). |

[Read the full universal engineering post](/blog/snapdragon-x2-cohere-transcribe-2-lossless.html) · [Back to Kobo Lab](/en/lab/index.html)
