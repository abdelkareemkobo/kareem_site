---
permalink: /blog/snapdragon-x2-cohere-transcribe-2-lossless
section: blog
series: local-ai
seriesStep: 40
title: "Cohere Transcribe 2.0: 65×–137× Real-Time, Without Losing a Word"
description: "Universal lossless lessons from profiling Cohere Transcribe 2.0 Nano (450M) and 2B: why naive INT8 clips on a 2,954x outlier, 6 hardware-agnostic speedups that cut RAM in half, and our Snapdragon X2 Elite test bench hitting 65.7x-89.3x real-time with 64/64 + 42/42 exact parity."
author: kareem
publish: true
lang: en
dir: ltr
date: 2026-12-08
modified: 2026-12-08
tags:
  - ai-inference
  - asr
  - cohere-transcribe
  - arabic-nlp
  - performance
  - snapdragon-x2-elite
  - omarchy-linux
socialImage: cohere-transcribe-2-lossless-cover.webp
---

<figure class="article-plate">
  <img class="field-plate" src="/static/field/plates/mic.svg" alt="A studio microphone with a sound wave." width="480" height="360">
  <figcaption>Cohere Transcribe 2 Nano<br>The median encoder activation scale was 4.35. The largest was 2,954. <a href="cohere-transcribe-2-lossless-cover.webp">View the original chart</a></figcaption>
</figure>

<p class="post-lang-link"><a href="/blog/snapdragon-x2-cohere-transcribe-2-lossless-ar.html" hreflang="ar" lang="ar" dir="rtl">اقرأ هذا المقال بالعربية</a></p>

I wanted fast, private Arabic and English voice transcription on a laptop — instant enough for daily dictation, without losing accuracy or burning gigabytes of RAM.

When **Cohere Transcribe 2.0** launched, it finally had the multilingual accuracy I wanted.

The catch was speed. Transcribing 10 seconds of Arabic in PyTorch took **`1.36 seconds`** and **`1.45 GB` of RAM**.

Without losing a single word of accuracy, we brought that same 10-second clip down to:

- **`0.15 seconds` (`65.7×` real time)** for Arabic and **`0.11 seconds` (`89.3×`)** for English, with half the RAM (`689 MB`).
- **`0.07 seconds` (`137×` real time)** with an optional 4-bit decoder.
- **`0.02 seconds` (`404×–439×` real time)** to word-align an existing transcript.

Press play to hear the clip and watch all four engines race:

<div class="c2-race-mount" data-lang="en"></div>
<script src="/static/cohere2-race-widget.js" defer></script>

<figure style="margin:1.5rem 0">
  <video controls playsinline preload="metadata" style="width:100%;border-radius:12px;border:1px solid var(--ed-line,#e4ddd0);display:block">
    <source src="cohere2-3way-race-en.mp4" type="video/mp4" />
  </video>
  <figcaption style="margin-top:.55rem;font-size:.86rem;color:var(--ed-muted,#6b665d)">Real-time Omarchy desktop capture on Snapdragon X2 Elite (100.2s English, 10 × 10.02s): Stock PyTorch BF16 (<code>8.25s</code>) vs Hex 3.7.0 Vulkan (<code>4.21s</code>) vs our X2 Elite NPU 4-bit decoder (<code>1.12s</code>).</figcaption>
</figure>

### How One 10-Second Clip Flows Through the System

Think of Cohere Transcribe 2.0 as a two-step factory:

1. **Listening (the Encoder):** Reads all 10 seconds of audio at once and converts the sound into dense features.
2. **Writing (the Decoder):** Reads those features and writes the transcript one token at a time.

Out of the box, PyTorch spent `730 ms` listening and `628 ms` writing. Roughly 90% of the laptop sat idle on single-threaded loops, OS thread locks, and duplicate memory copies.

Every optimization below follows one rule: **keep exact word-for-word parity first**, and separate what works on **any** machine from what is specific to our Snapdragon X2 Elite test bench.

| Workload (10s FLEURS WAV) | PyTorch BF16 | Standalone C99 | Gain |
| :--- | ---: | ---: | ---: |
| Nano Arabic (lossless BF16, 64/64) | 1,358 ms | **152.6 ms (65.7×)** | **8.9×** |
| Nano English (lossless BF16, 42/42) | 1,064 ms | **112.2 ms (89.3×)** | **9.5×** |
| Nano Arabic (4-bit decoder)* | 1,358 ms | **73.1 ms (137.1×)** | **18.6×** |
| Nano English (4-bit decoder)* | 1,064 ms | **73.9 ms (135.6×)** | **14.4×** |
| 8-layer forced aligner (AR / EN) | separate | **24.8 / 22.8 ms** | **404–439×** |
| Peak RSS / 2B 1-layer stream | 1.45 / 3.96 GB | **689 / 102 MB** | **-52% / 39×** |

*\*Optional asymmetric mode (`FP16` encoder + `4-bit` decoder, inspired by [`BradleyFarquharson/cohere-metal`](https://github.com/BradleyFarquharson/cohere-metal)): keeps 64/64 AR and 42/42 EN on the reference clips (`72/72` on extra EN, `132/133` on extra AR); default BF16 mode stays 100% bit-exact.*

> [!tip] Want the Snapdragon X2 Elite hardware recipe?
> This post covers the **general lessons for any chip**. For the X2 Elite-specific setup, thermal receipts (`59.0 °C` DSP), and interactive timeline, see [Kobo Lab · Cohere Transcribe 2 (EN)](/en/lab/cohere-transcribe-2-nano.html) or [مختبر كوبو (AR)](/lab/cohere-transcribe-2-nano.html).

<style>
.kchart{margin:1.25rem 0;padding:1rem 1.2rem;border:1px solid var(--lightgray,rgb(212,208,197));border-radius:12px;background:var(--light,transparent)}
.kchart input[type="radio"]{position:absolute;opacity:0;pointer-events:none}
.kchart .ktabs{display:flex;flex-wrap:wrap;align-items:center;gap:.45rem;margin-bottom:.8rem}
.kchart label{padding:.32rem .8rem;border-radius:999px;border:1px solid var(--lightgray,rgb(200,195,184));font-size:.8rem;font-weight:600;cursor:pointer;user-select:none;transition:all .15s}
.kchart label:hover{border-color:rgb(30,107,79)}
.kchart .kpanel{display:none}
.kchart .ksub{font-size:.78rem;opacity:.72;margin:0 0 .55rem}
.kchart [id="c1"]:checked ~ .ktabs label[for="c1"],.kchart [id="c2"]:checked ~ .ktabs label[for="c2"]{background:rgb(30,107,79);border-color:rgb(30,107,79);color:rgb(255,255,255)}
.kchart [id="c1"]:checked ~ .c1,.kchart [id="c2"]:checked ~ .c2{display:block !important}
</style>

<div class="kchart">
  <input type="radio" name="coh2" id="c1" checked>
  <input type="radio" name="coh2" id="c2">
  <div class="ktabs">
    <label for="c1">End-to-End Speed (× Real-Time)</label>
    <label for="c2">Encoder Latency (ms · Lower is better)</label>
  </div>
  <div class="kpanel c1"><p class="ksub">Cohere Transcribe 2.0 · 10.02 s FLEURS WAV · 100% Exact Lossless Parity · Higher is faster</p><svg viewBox="0 0 580 128" style="width:100%;height:auto;display:block;"><rect x="0" y="2" width="580" height="26" rx="6" fill="rgba(220,38,38,0.06)" stroke="#dc2626" stroke-dasharray="3 3" stroke-width="1"/><text x="172" y="18" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">PyTorch BF16 (AR)</text><rect x="182" y="6" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="6" width="20.7" height="16" rx="8" fill="#dc2626" opacity="0.75"/><text x="210.7" y="18" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">7.4× RT (1,358 ms)</text><text x="172" y="48" text-anchor="end" font-size="11.5" font-weight="600" fill="currentColor">Cohere 2B Stream (AR)</text><rect x="182" y="36" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="36" width="64.7" height="16" rx="8" fill="#2563eb" opacity="0.90"/><text x="254.7" y="48" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">23.1× RT (435 ms)</text><rect x="0" y="62" width="580" height="26" rx="6" fill="rgba(30,107,79,0.09)" stroke="#1e6b4f" stroke-width="1"/><text x="172" y="78" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">Nano FP16 NPU (AR)</text><rect x="182" y="66" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="66" width="183.9" height="16" rx="8" fill="#1e6b4f" opacity="0.95"/><text x="373.9" y="78" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">65.7× RT (152.6 ms)</text><text x="172" y="108" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">Nano FP16 NPU (EN)</text><rect x="182" y="96" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="96" width="250.0" height="16" rx="8" fill="#10b981" opacity="0.95"/><text x="440.0" y="108" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">89.3× RT (112.2 ms)</text></svg></div>
  <div class="kpanel c2"><p class="ksub">24-Layer Nano FastConformer Encoder · 10.02 s Arabic Clip · Lower is faster</p><svg viewBox="0 0 580 128" style="width:100%;height:auto;display:block;"><rect x="0" y="2" width="580" height="26" rx="6" fill="rgba(220,38,38,0.06)" stroke="#dc2626" stroke-dasharray="3 3" stroke-width="1"/><text x="172" y="18" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">PyTorch BF16 (12T)</text><rect x="182" y="6" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="6" width="250.0" height="16" rx="8" fill="#dc2626" opacity="0.75"/><text x="440.0" y="18" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">730.4 ms (1.0×)</text><text x="172" y="48" text-anchor="end" font-size="11.5" font-weight="600" fill="currentColor">Portable C99 CPU</text><rect x="182" y="36" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="36" width="103.2" height="16" rx="8" fill="#64748b" opacity="0.85"/><text x="293.2" y="48" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">301.6 ms (2.4×)</text><text x="172" y="78" text-anchor="end" font-size="11.5" font-weight="600" fill="currentColor">NPU v1 (serial host)</text><rect x="182" y="66" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="66" width="83.2" height="16" rx="8" fill="#2563eb" opacity="0.90"/><text x="273.2" y="78" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">243.2 ms (3.0×)</text><rect x="0" y="92" width="580" height="26" rx="6" fill="rgba(30,107,79,0.09)" stroke="#1e6b4f" stroke-width="1"/><text x="172" y="108" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">NPU v3 (parallel)</text><rect x="182" y="96" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="96" width="12.7" height="16" rx="8" fill="#1e6b4f" opacity="0.95"/><text x="202.7" y="108" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">37.15 ms (19.7×)</text></svg></div>
</div>

---

## 1. Check the Activation Scales First: The 2,954× Outlier Trap

Whether you deploy Cohere Transcribe 2.0 on an NVIDIA GPU, Apple Silicon, an x86 server, or a mobile NPU, inspect the bundled `fp8_scales.safetensors` before choosing a quantization scheme. You can verify this in five lines of Python on any machine:

```python
from safetensors.torch import load_file
scales = load_file("fp8_scales.safetensors")
vals = sorted((float(v.max()), k) for k, v in scales.items())
print("median:", vals[len(vals)//2][0])
for s, k in vals[-5:]:
    print(f"{s:8.1f}  {k}")
```

Across Nano's `216` calibrated encoder scales, the **median scale is `4.35`** — but **eight `feed_forward{1,2}.down_proj` layers (layers 12, 13, and 19–23) spike up to `2,954.0` (`680×` the median)**.

- **What this means on any hardware:** Naive per-tensor single-scale INT8 clips or crushes those eight layers. If you quantize Cohere 2.0 to INT8, you need per-channel/groupwise scaling or selective FP16/BF16 fallback on those `down_proj` layers.
- **Why FP16/BF16 stays clean:** Full FP16 (`max 65,504`) and BF16 absorb `2,954.0` effortlessly with zero clipping — giving `64/64` Arabic and `42/42` English exact greedy parity against PyTorch.

---

## 2. Three Architectural Gifts in Cohere Transcribe 2.0

Compared to Cohere Transcribe v1 (and many older Conformer ASR models), Cohere 2.0 removes the biggest runtime headaches for *every* backend:

1. **RoPE + QK-Norm replaces `O(T²)` relative-position shifts:** v1 spent a huge chunk of encoder time on `linear_pos` projections and `matrix_bd` diagonal shifts. Cohere 2.0 drops them completely (`0` relative-position GEMMs), so standard FlashAttention works out of the box.
2. **64-aligned projection shapes everywhere:** Every linear dimension in Nano (`768, 2304, 1024, 3072`) and 2B (`1280, 3840, 1024, 3072`) is an exact multiple of `64` — zero padding waste on tensor cores, AVX-512, SME, or NPUs.
3. **Built-in `aux_ctc` 80 ms word timestamps:** A lightweight CTC head taps Layer 8 of the encoder directly (`3.85 ms`), eliminating the need for a separate forced-alignment model.

**Further reading:**
- [Cohere Transcribe 2.0: robust speech recognition with timestamps](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07) (Dec 7, 2026) — explains Bayes Risk CTC 10 ms timestamps and standalone forced alignment.
- [BradleyFarquharson/cohere-metal](https://github.com/BradleyFarquharson/cohere-metal) — Apple Silicon Metal port using the same FP16-encoder + 4-bit-decoder split (`397× RT` on M5 Pro, `1.77%` WER on LibriSpeech).

---

## 3. Six Universal Lossless Speedups (Any CPU, GPU, or NPU)

Even after moving the encoder's matrix multiplications onto a fast accelerator (`12.0 ms`), our first prototype still took **`243.2 ms`** end-to-end. Profiling exposed six bottlenecks that apply to almost *any* Conformer ASR runtime:

1. **Parallelize the 2D convolutional stem (`108.4 → 11.2 ms`):** The three stride-2 `3×3` / depthwise+pointwise subsampling layers look tiny on paper, yet running them single-threaded consumed nearly half the encoder. Splitting across the 256 output channels cut subsampling by **`9.7×`**.
2. **Fold `BatchNorm1d` into `dw_conv` at load time:** Every Conformer block runs a depthwise 1D convolution followed by `BatchNorm1d`. Folding the scale and shift directly into the conv weights and bias once at startup removes an entire memory pass per layer with mathematically identical output.
3. **Reuse packed inputs across sibling projections (`37.6 → 3.55 ms`):** `(ff_gate, ff_up)` and `(Q, K, V)` read the exact same normalized activation matrix. Packing/converting the input once and reusing it across sibling GEMMs cut input preparation by `42%`.
4. **Precompute RoPE trig tables & parallelize elementwise ops (`62.5 → 7.4 ms`):** Computing `cos`/`sin` tables once per clip and parallelizing SwiGLU, GLU, RMSNorm, and `dw_conv` eliminated `21.6 ms` of hidden single-core loops.
5. **Replace OS mutexes with an atomic spin-barrier in tiny-layer decoders (`205 → 546.6 tok/s`):** A 4-layer GQA decoder executes `45` tiny matrix-vector multiplies per token (`2,610` thread barriers across 58 tokens). Standard `pthread_mutex` wakeups dominate runtime at microsecond granularity; a C11 atomic spin-barrier keeps worker threads hot and pushes CPU decode to **`63.6%`** of the theoretical DRAM bandwidth ceiling.
6. **Cut RAM in half without losing a bit (`~1,450 → 688.8 MiB` RSS):**
   - **Direct `safetensors` `mmap` + `madvise(MADV_DONTNEED)`:** After converting/staging weights for an accelerator, release the `mmap`'d source pages so the OS doesn't hold two copies in RAM.
   - **4-buffer scratch reuse:** Reusing 4 activation ping-pong buffers instead of 9 trims scratch RAM by `60%`.
   - **1-layer streaming for large checkpoints:** When a 2B model (`4.1 GB`) won't fit inside a fixed accelerator buffer, staging one layer at a time keeps accelerator memory at **`52.1 MiB`** (Nano) and **`102.1 MiB`** (2B) — a **`13×`–`39×`** reduction.
   - **Lossless BF16 exponent entropy (`DFloat11`):** Offline entropy analysis shows Nano's BF16 weights only use 33 distinct exponents (`11.72 bpw` lossless), leaving another **`-26.8%` RAM** available with zero bits lost.

---

## 4. Same Ideas on Desktop: Ryzen 9 9950X & RTX 5090

To prove these techniques are not ARM-only, we ported the same architecture to a Linux workstation with an **AMD Ryzen 9 9950X** (16 Zen 5 cores, 512-bit `AVX512_BF16` + `AVX512_VNNI`) and an **NVIDIA RTX 5090** (32 GB GDDR7, `sm_120`).

Every unquantized and 4-bit decoder path below matched the exact `64/64` Arabic and `42/42` English oracle tokens with zero NaNs and cool thermals (`34–42 °C` GPU, `66.5–82.5 °C` CPU).

| Engine & Mode (10.02s FLEURS) | Nano Arabic | Nano English | 2B Arabic | 2B English |
|---|---:|---:|---:|---:|
| PyTorch CPU BF16 (9950X) | `28.7×` (`348.7 ms`) | `40.3×` (`248.4 ms`) | `12.7×` (`788.2 ms`) | `15.9×` (`629.8 ms`) |
| `transcribe.cpp` CPU BF16 / `Q4_K_M` | `12.2×` / `33.9×` | `16.4×` / `43.7×` | — | — |
| **Zen 5 AVX-512 BF16 (16 physical)** | **`52.2×` (`191.8 ms`)** | **`66.6×` (`150.5 ms`)** | **`17.1×` (`584.6 ms`)** | **`20.7×` (`484.9 ms`)** |
| **Zen 5 AVX-512 `Q4_0` (16 physical)** | **`107.2×` (`93.5 ms`)** | **`115.3×` (`86.9 ms`)** | **`25.0×` (`400.5 ms`)** | **`27.2×` (`367.9 ms`)** |
| PyTorch CUDA BF16 eager (5090) | `85.8×` (`116.8 ms`) | `129.9×` (`77.2 ms`) | `50.9×` (`196.9 ms`) | `75.0×` (`133.6 ms`) |
| PyTorch CUDA compiled + static dec | `248.5×` (`40.3 ms`) | `328.1×` (`30.5 ms`) | `138.2×` (`72.5 ms`) | `184.2×` (`54.4 ms`) |
| `transcribe.cpp` CUDA BF16 / `Q4_K_M` | `511.3×` / `460.7×` | `696.2×` / `599.0×` | — | — |
| **RTX 5090 CUDA BF16 Graph** | **`375.9×` (`26.7 ms`)** | **`535.0×` (`18.7 ms`)** | **`190.2×` (`52.7 ms`)** | **`266.4×` (`37.6 ms`)** |
| **RTX 5090 CUDA `Q4_0` Graph** | **`551.3×` (`18.2 ms`)** | **`741.7×` (`13.5 ms`)** | **`227.5×` (`44.0 ms`)** | **`313.7×` (`31.9 ms`)** |
| **8-Layer Forced Aligner (5090 / 9950X)** | **`2,066×` / `284×`** | **`2,075×` / `318×`** | **`1,701×` / `151×`** | **`1,854×` / `153×`** |

**Three lessons from x86 and Blackwell:**
- **Zen 5 hidden power (and the SMT trap):** Native 512-bit `VDPBF16PS` and `VPDPBUSD` hit **`107.2× RT`** on CPU alone — **3.2× faster** than `transcribe.cpp` CPU `Q4_K_M`. Running all 32 SMT threads was **2.5× slower** (`480.8 ms` vs `191.8 ms`) due to sibling contention.
- **CUDA Graph beats Python launch tax:** Capturing the decoder loop inside a conditional CUDA Graph pushed RTX 5090 to **`551.3× RT` Arabic (`18.2 ms`)** and **`741.7× RT` English (`13.5 ms`)**, beating both `transcribe.cpp` CUDA BF16 and `Q4_K_M` with zero word edits.
- **2,074× RT alignment & Hybrid pipeline:** Stopping at Layer 8 aligns 10 seconds of audio in **`4.83 ms`** on RTX 5090 (`31.5 ms` on 9950X). Pipelining CPU Mel/Viterbi with GPU ASR sustains **`366.6×` Arabic** and **`526.7×` English** end-to-end.

Full desktop receipts, CCD sweeps, and thermal logs: [Kobo Lab · Cohere Transcribe 2 on RTX 5090 + 9950X](/en/lab/cohere-transcribe-2-rtx5090.html).

### Drop-In Optimized GGUFs (Hugging Face Hub)

We also packaged these findings into two drop-in mixed-precision GGUFs at **[Abdelkareem/cohere-transcribe-2.0-nano-gguf](https://huggingface.co/Abdelkareem/cohere-transcribe-2.0-nano-gguf)** for unmodified `transcribe.cpp 0.6.0` and **Hex 3.7.0**:

- **`cohere-transcribe-2.0-nano-BF16enc-Q4Kdec.gguf` (`830 MB`):** Keeps all 840 encoder/aux tensors in pure `BF16` and quantizes only the 75 decoder tensors to `Q4_K_M`. On RTX 5090 CUDA it hits **`18.3 ms` Arabic (`547×`) / `14.0 ms` English (`714×`)** — faster than both official `BF16` (`20.7 / 15.9 ms`) and `Q4_K_M` (`22.1 / 17.4 ms`).
- **`cohere-transcribe-2.0-nano-OutlierSafe-Q4_K_M.gguf` (`367 MB`):** Keeps only the 14 `2,954×` spike tensors (`enc.blocks.{12,13,19–23}.ff{1,2}.down_proj`) in `BF16` and the rest in `Q4_K_M`, hitting **`253.3 ms` (`39.6×`)** on Ryzen 9 9950X CPU (`16P`).

---

## 5. What Applies to Your Machine

**Any laptop or server (Linux, macOS, Windows — x86 or ARM):**
- Check `fp8_scales.safetensors` before quantizing to catch the `2,954×` activation spikes.
- Use direct `safetensors` `mmap` + `MADV_DONTNEED`, load-time `BatchNorm1d` folding, 4-buffer scratch reuse, parallel subsampling/SwiGLU/RoPE, atomic spin-barriers, and the built-in 8-layer `aux_ctc` aligner.

**Any ARM64 machine (Apple Silicon, Snapdragon, Graviton):**
- Hardware `vbfdotq_f32` BF16 decode (`546.6 tok/s` Nano / `310 tok/s` 2B on 12 Prime cores), `i8mm` 4-bit decode (`1,895 tok/s`), `PRFM PLDL1STRM` L2 protection, and performance-core pinning (`taskset`).

**Desktop x86 & NVIDIA GPUs (Ryzen Zen 5 / RTX 5090):**
- Pin to physical cores (`taskset -c 0-15`) to avoid 2.5× SMT contention, use 512-bit `VDPBF16PS` / `VPDPBUSD`, and capture the decoder loop in a conditional CUDA Graph — full recipe on [Kobo Lab (RTX 5090 + 9950X)](/en/lab/cohere-transcribe-2-rtx5090.html).

**Snapdragon X2 Elite (`SC8480XP`, Omarchy Linux):**
- FP16 NPU encoder (`11.6 ms` Nano / `59.0 ms` 2B DSP at `59.0 °C`) and 1-layer streaming (`52–102 MiB` accelerator RAM) — full recipe on [Kobo Lab (X2 Elite)](/en/lab/cohere-transcribe-2-nano.html).

---

## Honest Limitations & What Failed

- **Naive single-scale INT8:** Rejected for lossless use after we independently inspected `fp8_scales.safetensors` and found `2,954×` activation outliers on layers 12–23 `ff.down_proj`.
- **Static `enc_to_dec → cross-K/V` bridge fold:** Inspired by [`cohere-metal`](https://github.com/BradleyFarquharson/cohere-metal), folding the encoder-to-decoder projection into cross-attention `K/V` saved `0.8–0.9 ms` (`2.91 → 2.09 ms`) and kept `64/64` + `42/42` tokens, but changed BF16 intermediate rounding on `1.03M` K/V floats — so we kept it out of our strict bit-exact default.
- **Cold SSD fault latency on 2B:** The very first uncached run of the `4.1 GB` 2B checkpoint spent `6.4 s` faulting pages from SSD before warm runs settled at **`434.6 ms` (`23.1× RT`)**.
- **Test scope:** Parity (`64/64` Arabic, `42/42` English) and speedups were verified on `10.02 s` FLEURS WAV clips; longer multi-minute clips scale linearly in subsampling/GEMMs and quadratically only in attention.

**Takeaway:** Before quantizing a new ASR model, inspect its activation scales and measure the memory-bandwidth floor.

Removing serial host overhead, thread locks, and duplicate RAM copies often delivers an **`8×`–`20×`** speedup with **zero accuracy loss**. For the Snapdragon X2 Elite setup and thermal receipts, see [Kobo Lab · Cohere Transcribe 2](/en/lab/cohere-transcribe-2-nano.html).
