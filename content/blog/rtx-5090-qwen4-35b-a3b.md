---
permalink: /blog/rtx-5090-qwen4-35b-a3b
section: blog
series: local-ai
seriesStep: 50
title: "Qwen4-35B-A3B on an RTX 5090: Closing the Bandwidth Gap"
description: "How we tuned Qwen4-35B-A3B (UD-Q4_K_XL) on a single 32 GB RTX 5090 + Ryzen 9 9950X from 204 tok/s stock to 275 tok/s server, 319.7 tok/s persistent CUDA, 1,008 tok/s adaptive code edits, and 256K context with 64/64 exact parity."
author: kareem
publish: true
lang: en
dir: ltr
date: 2026-12-06
modified: 2026-12-06
tags:
  - ai-inference
  - rtx-5090
  - qwen4
  - cuda
  - llama-cpp
  - speculative-decoding
  - local-llm
socialImage: rtx-5090-qwen4-cover.webp
---

<figure class="article-plate">
  <img class="field-plate" src="/static/field/plates/gpu.svg" alt="Illustration of a dual-fan desktop graphics card." width="480" height="360">
  <figcaption>RTX 5090 · 32 GB GDDR7<br>1,792 GB/s peak memory bandwidth</figcaption>
</figure>

`204 tok/s` on a local 35B model sounds fast until you check the hardware physics. **Qwen4-35B-A3B** (`UD-Q4_K_XL`, 3B active) only streams `~3.1 GB` of weights per token — which puts an RTX 5090's cold GDDR7 ceiling (`1,792 GB/s`) near **`577 tok/s`**. Stock `llama.cpp` was leaving almost two-thirds of the GPU's bandwidth unused.

Most of the fixes below work on **any CUDA GPU** — bypassing a wasted sparse-attention indexer (`#33873`), fitting full `256K` context inside `32 GB` VRAM with `q8_0` KV cache, and an adaptive speculation gate that never slows down hard refactors.

On our RTX 5090 + Ryzen 9 9950X workstation, they lifted plain decode to **`275–320 tok/s`**, prefill to **`10,853 tok/s`**, and code edits to **`1,008 tok/s`** with **`64/64` exact greedy parity**, `0` swap, and `49–61 °C` GPU thermals:

| Workload (`64/64` exact parity, `0` swap) | Stock | Tuned | Gain |
| :--- | ---: | ---: | :--- |
| Plain decode (`tg128` server / persistent CUDA) | 204.3 tok/s | **275.1** / **319.7 tok/s** | **+34.6%** / **+56.5%** |
| Prefill (`pp512`) | 5,380 tok/s | **10,853 tok/s** | **2.02×** |
| Adaptive speculation (reasoning / code edit) | 204.3 tok/s | **809.8** / **1,007.9 tok/s** | **3.96×** / **4.93×** |
| Hard refactor (adaptive gate) / Steady SSE (`n=512`) | 188.6 / 204.3 tok/s | **275.4** / **2,269.4 tok/s** | **0% regression** / **11.1×** |
| 256K context VRAM (`q8_0` KV) | OOM / swap | **27.87 GiB** | **0 swap** in 32 GB |
| 128K multi-turn TTFT (prefix reuse) | 15,430 ms | **92.9 ms** | **166×** faster |
| Fused `DFloat11` BF16 (*kernel-only*) | 1,792 GB/s | **1,890.5 GB/s** | **Beats GDDR7 peak** |

> [!tip] Copy-paste recipes & agent-ready JSON
> Want the exact `llama-server` flags, thermal receipts, or machine-readable deploy spec? Jump to [Kobo Lab · RTX 5090](/en/lab/qwen4-35b-a3b-rtx5090.html), [Kobo Lab · Snapdragon X2 Elite](/en/lab/qwen4-35b-a3b.html), or fetch [`/static/lab-llms.txt`](/static/lab-llms.txt).

<figure style="margin:1.25rem 0;">
  <video autoplay loop muted playsinline controls style="width:100%;border-radius:12px;border:1px solid rgba(118,185,0,0.35);display:block;background:#090d0a;">
    <source src="rtx-5090-qwen4-race.mp4" type="video/mp4" />
  </video>
  <figcaption style="font-size:.8rem;opacity:.75;margin-top:.45rem;text-align:center;">
    Real measured headless rates replayed in <code>fframes</code> (0% recording interference): Stock <code>llama.cpp</code> (204.3 tok/s, 2.51s) vs. Tuned + Adaptive Spec (1,007.9 tok/s, 0.51s — 4.93× faster, 64/64 exact).
  </figcaption>
</figure>

<style>
.kchart{margin:1.25rem 0;padding:1rem 1.2rem;border:1px solid var(--lightgray,rgb(212,208,197));border-radius:12px;background:var(--light,transparent)}
.kchart input[type="radio"]{position:absolute;opacity:0;pointer-events:none}
.kchart .ktabs{display:flex;flex-wrap:wrap;align-items:center;gap:.45rem;margin-bottom:.8rem}
.kchart label{padding:.32rem .8rem;border-radius:999px;border:1px solid var(--lightgray,rgb(200,195,184));font-size:.8rem;font-weight:600;cursor:pointer;user-select:none;transition:all .15s}
.kchart label:hover{border-color:rgb(30,107,79)}
.kchart .kpanel{display:none}
.kchart .ksub{font-size:.78rem;opacity:.72;margin:0 0 .55rem}
.kchart [id="r1"]:checked ~ .ktabs label[for="r1"],.kchart [id="r2"]:checked ~ .ktabs label[for="r2"]{background:rgb(30,107,79);border-color:rgb(30,107,79);color:rgb(255,255,255)}
.kchart [id="r1"]:checked ~ .r1,.kchart [id="r2"]:checked ~ .r2{display:block !important}
</style>

<div class="kchart">
  <input type="radio" name="rtx" id="r1" checked>
  <input type="radio" name="rtx" id="r2">
  <div class="ktabs">
    <label for="r1">Plain Lossless Decode (tok/s)</label>
    <label for="r2">Adaptive Speculative &amp; SSE (tok/s)</label>
  </div>
  <div class="kpanel r1"><p class="ksub">Qwen4-35B-A3B UD-Q4_K_XL · RTX 5090 (32 GB) · 100% Exact Greedy Parity · Higher is faster</p><svg viewBox="0 0 580 128" style="width:100%;height:auto;display:block;"><rect x="0" y="2" width="580" height="26" rx="6" fill="rgba(220,38,38,0.06)" stroke="#dc2626" stroke-dasharray="3 3" stroke-width="1"/><text x="172" y="18" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">Stock llama.cpp</text><rect x="182" y="6" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="6" width="159.8" height="16" rx="8" fill="#dc2626" opacity="0.75"/><text x="350.0" y="18" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">204.3 tok/s (1.00×)</text><text x="172" y="48" text-anchor="end" font-size="11.5" font-weight="600" fill="currentColor">Tuned llama-server</text><rect x="182" y="36" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="36" width="215.1" height="16" rx="8" fill="#2563eb" opacity="0.90"/><text x="405.0" y="48" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">275.1 tok/s (1.35×)</text><rect x="0" y="62" width="580" height="26" rx="6" fill="rgba(30,107,79,0.09)" stroke="#1e6b4f" stroke-width="1"/><text x="172" y="78" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">40L Persistent CUDA</text><rect x="182" y="66" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="66" width="250.0" height="16" rx="8" fill="#1e6b4f" opacity="0.95"/><text x="440.0" y="78" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">319.7 tok/s (1.56×)</text><text x="172" y="108" text-anchor="end" font-size="11.5" font-weight="500" fill="currentColor" opacity="0.75">40L M=4 Verify (amort.)</text><rect x="182" y="96" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="96" width="250.0" height="16" rx="8" fill="#10b981" opacity="0.80"/><text x="440.0" y="108" font-size="11.5" font-weight="600" font-family="monospace" fill="currentColor">577.7 tok/s (1.73 ms/t)</text></svg></div>
  <div class="kpanel r2"><p class="ksub">Lossless Adaptive Speculation (DFlash2 Q8_0 + ngram-mod) · Higher is faster</p><svg viewBox="0 0 580 128" style="width:100%;height:auto;display:block;"><text x="172" y="18" text-anchor="end" font-size="11.5" font-weight="600" fill="currentColor">Hard Refactor (gated)</text><rect x="182" y="6" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="6" width="30.3" height="16" rx="8" fill="#64748b" opacity="0.85"/><text x="220.0" y="18" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">275.4 tok/s (0% loss)</text><text x="172" y="48" text-anchor="end" font-size="11.5" font-weight="600" fill="currentColor">Reasoning (DFlash2)</text><rect x="182" y="36" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="36" width="89.2" height="16" rx="8" fill="#2563eb" opacity="0.90"/><text x="279.0" y="48" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">809.8 tok/s (3.96×)</text><text x="172" y="78" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">Code Edit (adaptive)</text><rect x="182" y="66" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="66" width="111.0" height="16" rx="8" fill="#1e6b4f" opacity="0.95"/><text x="301.0" y="78" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">1,007.9 tok/s (4.93×)</text><rect x="0" y="92" width="580" height="26" rx="6" fill="rgba(16,185,129,0.08)" stroke="#10b981" stroke-width="1"/><text x="172" y="108" text-anchor="end" font-size="11.5" font-weight="700" fill="currentColor">Steady SSE (n=512)</text><rect x="182" y="96" width="250.0" height="16" rx="8" fill="currentColor" opacity="0.08"/><rect x="182" y="96" width="250.0" height="16" rx="8" fill="#10b981" opacity="0.95"/><text x="440.0" y="108" font-size="11.5" font-weight="700" font-family="monospace" fill="currentColor">2,269.4 tok/s (11.1×)</text></svg></div>
</div>

---

## 1. Four Bottlenecks Between 204 and 275 tok/s

Before touching a single kernel, we profiled one decode step of `Qwen4-35B-A3B` end-to-end. Four concrete bottlenecks jumped out immediately, none requiring lossy quantization:

1. **Dual-CCD CPU dispatch jitter (`Ryzen 9 9950X`):** The 9950X has two 8-core Zen 5 chiplets (CCDs) connected over Infinity Fabric. When host threads bounce across CCDs while feeding the GPU, launch latency jitters. Pinning `llama-server` to a single CCD (`CPUAffinity=8-15`) stabilized dispatch immediately (and boosted `Inkling-2-Mini` `pp512` by `+3.14%` to `6,974 tok/s`).
2. **All 30 Gated DeltaNet states fit inside RTX 5090 L2 cache:** Qwen4's 30 recurrent Gated DeltaNet states total **exactly `60.00 MiB`**, matching the RTX 5090's **`60 MiB`** persistent L2 cache set-aside (`cudaAccessPropertyPersisting`). Pinning those recurrent states in L2 eliminates 30 GDDR7 read-modify-write round-trips on *every single token*.
3. **Redundant sparse-attention indexer on short/medium prompts (`n_past <= top_k`):** On Qwen4's 10 QSA layers, when every live key-pool already fits inside `indexer_top_k` (`2048`), top-k selection retains every causal token anyway. Bypassing the indexer query projection, RoPE, scoring, top-k, and mask scatter while keeping pooled key writes intact is **100% lossless** (opened upstream as [ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873), where an independent AVX-512 fork already confirmed bit-exact parity across the 2048-token crossing).
4. **Fused `q8_1` activation quantization + on-GPU argmax:** Eliminated host-device synchronization stalls and cut per-layer launch count, taking `llama-server` from **`204.3 → 275.1 tok/s`** plain decode and **`5,380 → 10,853 tok/s`** `pp512`.

---

## 2. Going Beyond CUDA Graphs: Persistent Cooperative Kernels (`319.67 tok/s`)

Even with CUDA Graphs enabled, `llama.cpp` still launches hundreds of tiny kernels per token. Each kernel boundary is a red light: warps drain, registers spill to memory, and the 170 SMs sit idle for microseconds while the next grid spins up.

To measure the true headroom, we built a **40-layer standalone persistent cooperative CUDA runtime** across all 170 Blackwell SMs:

- **Plain `M=1` 40-layer decode:** **`319.67 tok/s` live / `319.38 tok/s` cold** (**+56.5%** over stock `204.3`), running in just **21 kernel launches** and **83 grid barriers** across the entire 40-layer forward pass (`640/640` bit-exact layer outputs, `5,120/5,120` ordered top-8 experts, `16/16` exact greedy tokens, `0` `compute-sanitizer` errors, `49 °C`).
- **Full 40-layer `M=4` cooperative speculative verify:** **`6.923 ms/batch` (`1.731 ms/token`, `1.799×` amortized)** with `40/40` layers, `1,280/1,280` experts, and `40,960/40,960` QSA KV positions bit-exact.

---

## 3. Adaptive Speculation: Never Regressing on Hard Prompts

Speculative decoding has an ugly secret: a fixed drafter looks amazing on repetitive code edits and silently **makes hard refactors or vision turns slower** when acceptance length (`τ`) drops below the breakeven threshold `τ* = (draft_ms + verify_ms) / plain_ms`.

The fix is a **non-anticipating online bandit gate** (it reads only *completed* cycles and never peeks at future draft tokens, so it stays **100% mathematically lossless even at `temp > 0`**):

- When `EMA(τ)` drops below `τ*`, the gate automatically falls back to plain decode (`275.4 tok/s` on hard refactors instead of regressing to `188.6 tok/s`) and runs a periodic cheap probe cycle to detect when drafting becomes profitable again.
- When the workload shifts to reasoning or repetitive edits, it engages our `Q8_0` `DFlash2` (`412 MB`) + `ngram-mod` drafter, hitting **`809.8 tok/s`** (reasoning) and **`1,007.9 tok/s`** (code edits), and **`1,829–2,269 tok/s`** over steady HTTP/SSE streaming.

---

## 4. Breaking the `1,792 GB/s` GDDR7 Wall with Lossless `DFloat11`

Once you remove software overhead, single-token decode hits a hard physics wall:

$$\text{Max tok/s} = \frac{\text{Memory Bandwidth}}{\text{Active Bytes / Token}}$$

You cannot beat `1,792 GB/s` by writing a faster GEMV loop. You have to shrink the **denominator** (`Active Bytes / Token`) without losing accuracy.

In `BF16` weights, the 8-bit IEEE exponent field has tiny Shannon entropy (`~2.6–3.1 bits` instead of `8 bits`). By Huffman-coding *only* the exponent bits (`DFloat11`) and decoding them **fused inside GPU registers** during the GEMV:

- **Offline proof across all 330 `BF16` tensors of `Inkling-2-Mini`:** **`10.9673 bits/weight`** (`31.45%` smaller, **`3.57 GB` VRAM saved**), **`0` differing bits**.
- **Live fused `DFloat11`-in-registers `BF16` CUDA GEMV on RTX 5090 (*kernel-only*):** **`89.86 µs`** vs **`104.16 µs`** raw `BF16` (**`-13.73%`**), achieving **`1,890.46 GB/s` effective bandwidth** (above the RTX 5090's **`1,792 GB/s`** hardware GDDR7 ceiling) with **`33,792/33,792` bit-identical outputs** and **`0` `compute-sanitizer` errors**.

*(Mental model: GDDR7 is the delivery truck, SM registers are the workbench. Shipping flat-pack Huffman exponents lets the truck carry `1.45×` more weights per trip and assemble them on the workbench for free while waiting on memory.)*

---

## 5. Full 256K Context & Multimodal Video Inside 32 GB VRAM

- **256K context in 32 GB VRAM:** `262,080` input tokens fit cleanly with `0` swap (`30.28 GiB` `f16` KV / `27.87 GiB` `q8_0` KV). Multi-turn prefix reuse slashes 32K TTFT **`3,750 → 83.2 ms` (45×)** and 128K TTFT **`15,430 → 92.9 ms` (166×)**.
- **Multimodal Vision + NVDEC:** FP8 ViT reaches **`499.5 TFLOPS` (`2.43×`)**, `768p` ViT encode runs in **`28.9 ms`**, and hardware **NVDEC** decodes `1080p60` HEVC at **`754 fps`** concurrently alongside LLM decode with only **`-0.18%`** decode interference.

---

## What Failed (Honest Negative Results)

Not every clever idea survives real silicon:
- **L2 software prefetch for next-layer MoE weights (`N1`):** Added **`+2.08 µs`** regression. The Blackwell memory controller already prefetches sequential streams cleanly, so manual prefetching polluted active L2 lines.
- **Low-rank expert approximation (`M1`):** Falsified at rank 4 (accuracy degradation failed our lossless gate).

---

## Upstream PRs & Takeaway

Everything portable is live upstream:
- [ggml-org/llama.cpp#33837](https://github.com/ggml-org/llama.cpp/pull/33837): ARMv8.6-A `BFDOT` (`vbfdotq_f32`) in `ggml_vec_dot_bf16`.
- [ggml-org/llama.cpp#33872](https://github.com/ggml-org/llama.cpp/pull/33872): ARMv8.6-A `i8mm` 2×2 tiles in `MUL_MAT_ID` and `Q5_K`.
- [ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873): Lossless `qwen4exp` QSA lightning-indexer prefix bypass (`n_past <= top_k`).
- [omacom/omarchy-local-ai#203](https://github.com/omacom/omarchy-local-ai/pull/203): Snapdragon X2 Elite (`qcom,glymur`) + 48 GB RAM class detection.
- [lightonai/pylate-rs#9](https://github.com/lightonai/pylate-rs/pull/9): Exact `O(N*W)` chunked sliding-window attention for ModernBERT local layers (`5.3×–59.2×` faster, `0.00e0–1.49e-7` parity).

**Carry-forward takeaway:** Always measure the hardware physics ceiling (`Bandwidth / Active Bytes`) before trusting stock framework numbers. Start with host pinning, L2/KV footprint, and redundant graph ops before writing custom CUDA kernels. Grab the exact copy-paste command or agent deploy spec on [Kobo Lab · RTX 5090](/en/lab/qwen4-35b-a3b-rtx5090.html).
