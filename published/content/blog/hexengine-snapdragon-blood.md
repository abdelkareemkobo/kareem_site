---
section: blog
series: local-ai
seriesStep: 60
title: Why I Built My Own Inference Engine for Snapdragon
seoTitle: 'HexEngine: Building a Snapdragon NPU Inference Engine in Blood'
description: >-
  I started with llama.cpp and ended up building HexEngine in Pure Blood. Here
  is how designing around Snapdragon's shared 152 GB/s memory bus unlocked
  Hexagon HMX batching, Arabic ASR, and standalone Android inference on a stock
  OnePlus Pad 3.
author: kareem
publish: true
plate: chip
socialImage: /assets/d7a2f900267b77724ee89b47.webp
lang: en
dir: ltr
date: '2026-12-24'
tags:
  - hexengine
  - snapdragon-x2-elite
  - hexagon-npu
  - oryon-cpu
  - blood
  - llama-cpp
  - asr
  - cohere-transcribe
  - omarchy-linux
  - local-ai
---

Snapdragon chips are much stronger for local AI than their current software ecosystem makes them look. A thin Snapdragon laptop or flagship Android tablet already has enough compute for daily LLMs, speech recognition (ASR), text-to-speech, and image generation.

In practice, that silicon rarely gets real attention. The developer audience on Snapdragon is smaller than on CUDA or Apple Silicon, and most popular engines were built around big CPUs or discrete GPUs with dedicated VRAM.

I actually started with **`llama.cpp`**. I tried getting Hexagon NPU execution running on my Snapdragon laptop and submitted upstream PRs, but upstream reviews move slowly and nothing landed. Fighting that wall is what pushed me to build **HexEngine**.

<figure style="margin:1.5rem 0">
  <video controls playsinline preload="metadata" poster="hexengine-blood-cover.webp" style="width:100%;border-radius:12px;border:1px solid var(--ed-line,#e4ddd0);display:block">
    <source src="/assets/2890c8afe643e01f106b126d.mp4" type="video/mp4" />
  </video>
  <figcaption style="margin-top:.55rem;font-size:.86rem;color:var(--ed-muted,#6b665d)">HexEngine in 28 seconds: Pure Blood connecting Hexagon NPU, Oryon CPU, and Adreno GPU on Snapdragon X2 Elite, plus standalone Hexagon v79 execution on a stock OnePlus Pad 3.</figcaption>
</figure>

## Why I Built HexEngine

![Old runtime assumption of private RAM versus Snapdragon reality of NPU, CPU, and GPU sharing one narrow RAM bus](/assets/5f22bc2d5d80c149624b3c2c.svg)

I do not own a Mac, and I have not dug into how MLX works internally, though from the outside it seems to embrace the same instinct: design the runtime around the real unified-memory chip instead of pretending it is a desktop GPU.

I wanted to push that idea further on Snapdragon, both to help speed up real software adoption on these chips and to learn AI systems engineering from the hardware up.

That pushed me toward four core principles for HexEngine:

1. **Never treat an SoC as one giant compute box.** Hexagon NPU (`HMX`, `HVX`, `DMA64`), Oryon CPU (`SME`), and Adreno GPU all share one tight `152 GB/s` LPDDR5X bus on X2 Elite. Good inference routes each layer to the unit built for it without fighting over the bus or cooking a thin laptop's battery.
2. **Respect what makes real models different.** Even two versions of the same family do not always execute the same way underneath. [Cohere Transcribe 2.0](/blog/snapdragon-x2-cohere-transcribe-2-lossless.md) and its earlier sibling needed distinct verified execution paths rather than one generic graph.
3. **Keep the core engine lean and decoupled.** HexEngine's job is core execution. Desktop UI, mobile apps, and host integrations stay separate so the engine can run on Linux, Android, Windows, or eventually plug into `llama.cpp`. HexEngine Studio is a separate hobby and testing workspace, not a requirement glued onto the core.
4. **Build openly and credit clearly.** HexEngine builds on ideas from `llama.cpp` (GGUF specs, quantization formats, and our same-laptop CPU baseline), `Blood`, and `inferrax` (which inspired our bounded SLRU expert pool and prefix-cache ideas). Whenever I borrow or adapt an idea, I want the notes to state clearly what came from others and what is mine.

## Why Not `llama.cpp`, Genie, or PyTorch?

![Op-by-op runtime making three slow RAM round trips versus a HexEngine fused layer running inside on-chip VTCM SRAM](/assets/2380eec57f4395b8815b29d1.svg)

The fair question from any engineer reading this is: why build a new engine instead of improving what already exists?

Trying to wire Hexagon NPU into **`llama.cpp`** taught me an architectural lesson beyond slow PR reviews. `llama.cpp` is an incredible project, and HexEngine still loads GGUF files and benchmarks against `llama.cpp` CPU.

Its core design, though, is CPU-first and built around op-by-op backends. On Snapdragon, speed lives in keeping weights inside on-chip `VTCM` SRAM, aligning `DMA64` transfers with `HMX` tiles, avoiding DDR contention, and fusing whole layers into one DSP call.

Bolting that onto a general-purpose graph runtime meant fighting its assumptions at every step. Building a small, dedicated core lets me iterate directly on silicon today while keeping the boundary clean enough to plug into `llama.cpp` as a backend later.

What about vendor runtimes like **Qualcomm Genie / QNN**? I have not built deeply on top of Genie myself, so I want to be honest about my limits here.

From looking at its workflow, Genie leans heavily on ahead-of-time graph compilation, heavy vendor conversion pipelines, and Windows or OEM packaging. That fits fixed shipping apps, not a small transparent Linux runtime where I can drop in standard GGUF weights and measure my own kernels.

And **PyTorch** is built for a different job. It is great for research and training, not native Hexagon NPU execution on Snapdragon Linux or low-RSS daily local serving on a thin laptop.

## Inside Snapdragon Silicon (And What Is Still Missing)

![Inside the Hexagon NPU: DMA64 asynchronously prefetches from 152 GB/s DDR into on-chip VTCM SRAM feeding HMX matrix and HVX 128-byte SIMD units](/assets/fadf489dacd2ce883934fdef.svg)

Once you stop treating Snapdragon X2 Elite like a slow desktop GPU and look at the die, the hardware gets really interesting. You are programming three distinct engines sitting inches apart on one shared `152 GB/s` LPDDR5X memory bus:

- **Hexagon NPU (`v81` on X2 Elite, `v79` on OnePlus Pad 3):** The NPU itself is three sub-units working together. **`HMX`** is the dense matrix engine (`82.7 TOPS` on X2 Elite). Give it a single token (`M=1`) and it finishes the math long before DDR finishes streaming weights; give it 4 to 8 sequences or a full prompt (`pp512`), and it reads weights once and lights up the whole array. Right beside it sits **`HVX`** (128-byte SIMD vectors, `8` hardware threads on X2 Elite and `6` on OnePlus Pad 3) for norms, activations, dequantization, and shuffles without bouncing back to the CPU. Under both sits **`VTCM`** SRAM fed by **`DMA64`**, prefetching the next weight tile while compute runs.
- **Oryon CPU (`SME`):** Fast general-purpose cores with Scalable Matrix Extension support for host control, tokenization, sampling, and small CPU-side paths without waking the NPU.
- **Adreno GPU (Vulkan):** A second independent accelerator on the same chip, giving HexEngine a full compute path that leaves the Hexagon CDSP completely free when needed.

The catch tying all three together is that shared `152 GB/s` bus. Fire up two heavy units against main memory carelessly and they throttle each other. Coordinate the bus and keep hot tiles inside `VTCM`, and a thin laptop stays quiet and cool.

That is the cool part. Now for the honest part: **what is still missing on this silicon?**

1. **Documentation and real-world examples are thin.** Learning how `HMX`, `HVX`, `VTCM`, and unsigned-PD FastRPC behave on Linux means reading SDK headers, writing microbenchmarks, and probing real silicon.
2. **Linux driver sharp edges are unforgiving.** On Snapdragon X2 Elite Linux `7.3`, killing an active CDSP process with `kill -9` can crash the unsigned protection domain and leak SMMU mappings, and `rmmod fastrpc` bricks audio (`remoteproc1`) until reboot. A runtime here cannot be sloppy with handle lifetimes.
3. **Single-token memory bandwidth still obeys physics.** `152 GB/s` is strong for a thin battery-powered laptop, especially with 2-bit/4-bit weights or batching, but `M=1` decode on large dense models will never match a 450-watt desktop GPU with terabytes per second of VRAM bandwidth.
4. **Community tooling is barely there.** Turnkey Linux profilers, reproducible NPU benchmark suites, and clean GGUF-to-Hexagon runners barely exist yet. Half of building HexEngine has been building small tools to measure the chip honestly.

## Why Omarchy Linux Makes Snapdragon Hackable

![Omarchy Linux terminal connecting directly to /dev/fastrpc-cdsp and /sys telemetry on the laptop and deploying the same core over adb to OnePlus Pad 3](/assets/faa5e3d2e8c9471f5d21dea6.svg)

Hardware potential means very little if the operating system gets in your way. One of the biggest reasons I built HexEngine this fast is working on **Omarchy Linux** right on my [Snapdragon X2 Elite laptop](/blog/zenbook-a16-linux.md).

On a brand-new ARM laptop, Linux hardware support can easily turn into a full-time distraction. Omarchy keeps actively shipping real support for this machine: working battery management, a daily-drivable desktop, and live Hexagon NPU support on Linux `7.3`.

Because the base machine actually works, Linux gives me an unusually direct view of the silicon:

- **Direct device and telemetry access:** `/dev/fastrpc-cdsp` lives right in userspace, and `/sys` exposes live NPU, CPU, and GPU temperatures alongside DDR and GPU clocks in plain text.
- **Fast, reproducible cross-builds:** Containerized Podman builds compile the Hexagon DSP skeleton (`-mv81` for X2 Elite or `-mv79` for Snapdragon 8 Elite), and the same terminal cross-compiles and deploys over `adb` to my stock unrooted OnePlus Pad 3.
- **Open low-level NPU access:** Since I do not own a Mac, I will not pretend to have firsthand experience programming Apple M-series chips. From the outside, the clear structural difference is openness at the NPU layer: on Snapdragon Linux, independent developers can write low-level Hexagon DSP code (`HVX`, `HMX`, `VTCM`, `DMA64`), talk to the NPU over FastRPC, and carry those exact kernels to stock Android devices, whereas Apple's Neural Engine does not expose an open low-level NPU programming model.

## Why I Moved the Host Engine to Blood

![Comparison between the old C host wrapper with 4,060 lines of C glue and 8.7 GiB RSS versus the Pure Blood host with 0 C glue, 1.9 GiB RSS, and automatic 0 W idle](/assets/e776232d8edea1a5e341a90c.svg)

First, this is not an anti-C story. The Hexagon DSP kernels themselves are still written in C for Qualcomm's Hexagon toolchain, and an earlier C host proved the initial math. Nothing is wrong with C.

I moved the host engine, server, and tooling to **[Blood](https://blood-lang.org/)** for a practical reason: Blood gave me low-level systems control and AI/application building blocks in one fast-compiling toolchain, without forcing a solo developer to glue together CMake, Python, custom audio/HTTP stacks, and separate UI frameworks.

Four things mattered immediately for HexEngine:

1. **Everything I needed came in one fast toolchain.** Blood's compiler keeps hardware experiments tight, and its standard library and official packages (`pkg/audio`, `pkg/flac`, HTTP/JSON, `@derive(cli.Command)`, native Wayland and Android Vulkan UI) let me focus on Snapdragon execution. Even the optional HexEngine Studio app runs natively on Linux Wayland and Android 17 Vulkan (`210 ms` cold start on OnePlus Pad 3) in the same language, with zero Electron or Kotlin.
2. **Lifetimes match real hardware traps.** Blood's `linear` ownership and `defer`/`errdefer` tie CDSP sessions, memory maps, and DMA-BUF handles directly to lexical lifetimes, so releasing `/dev/fastrpc-cdsp` back to `0 W` idle after 6 seconds is enforced by structure rather than memory discipline alone.
3. **Zero-C FastRPC on the host.** Calling `libcdsprpc.so` dynamically straight from Pure Blood (`fastrpc_dyn.blood`) deleted `4,060` lines of C host glue, dropped the link-time dependency and env vars, cut warm `8B` host RSS `4.6x` (to `1.9 GiB`), and adapted cleanly to Android's `/vendor/lib64/libcdsprpc.so` in `+59` net lines.
4. **Offline-verifiable core (`caps: []`).** Pure packages like the compiler IR, tokenizer, GGUF header inspection, and `ModelRecipe` declare zero ambient capabilities (`caps: []`), so they check and test offline in milliseconds without touching the NPU.

One honest lesson from the middle of the project: a good language does not stop you from writing bloated code if you rush.

At one point the codebase crept past `56,000` lines, with a `737`-line `main` (cyclomatic complexity `272`) and `108` manual resource-close calls written like C translated into Blood.

Stopping to think natively in Blood (`@derive(cli.Command)`, `@derive(std.Json)`, `defer`/`errdefer`, adopting official `pkg/audio` and `pkg/flac`, and extracting Studio into its own repo) cut `16,906` lines out of the core and shrank `main` to `27` lines (complexity `9`).

And because every cleanup was measured, I reverted one hot-math deduplication that came back `0.70%` slower across a paired 24-run CPU check.

## What Actually Moved the Needle (Live on X2 Elite and OnePlus Pad 3)

Today HexEngine is a working, standalone stack built from four decoupled pieces:

- A Pure-Blood host binary and server (`hexnpu`) exposing OpenAI, Anthropic, Audio, and Embeddings endpoints with zero Python and zero environment variables.
- A Hexagon DSP kernel skeleton compiled for both `-mv81` (Snapdragon X2 Elite) and `-mv79` (Snapdragon 8 Elite / OnePlus Pad 3).
- An Adreno Vulkan execution path that runs independently with zero CDSP sessions.
- A separate, optional `hexengine-studio` workspace app written in Pure Blood for Linux Wayland and Android 17 Vulkan.

Every measurement below ran live on a **Snapdragon X2 Elite (`X2E-96-100`)** on Linux `7.3` or a stock unrooted **OnePlus Pad 3 (`SM8750P`)** on Android `17`.

For CPU comparisons, my reference ruler is `llama.cpp` CPU (`-t 12`) on the exact same laptop. Batching gains are measured against HexEngine's own single-sequence decode. Host RSS is always reported separately from NPU DMA-BUF and GPU allocations.

### 1. Reading DDR once instead of eight times (HMX batching & prefill)

![Reading Qwen3-8B weights once for 1 token at 31.0 tok/s versus reading the same weights once for 8 tokens at 140.6 tok/s, a 4.53x gain](/assets/66b694d2c9b9e1e02c9f7d13.svg)

At `M=1` single-token decode on `Qwen3-8B` (`Q4` KV), Hexagon `HMX` spends most of its time waiting on the `152 GB/s` bus (`31.0 tok/s`).

Feeding multiple active sequences through one shared weight pass reaches **`87.4 tok/s`** at `--cc 4` (`2.80x`) and **`140.6 tok/s`** at `--cc 8` (`4.53x` over `M=1`, `0/100` mismatches).

Aggregate batched throughput is not single-user decode speed, of course, but it shows how much matrix compute was sitting idle on the same memory reads.

The same weight-reuse effect drives prompt prefill (`pp512`): `Qwen3-8B` reaches **`708.7 tok/s`** burst (**`4.28x`** faster than same-laptop `llama.cpp` CPU `-t 12`, or `516.5 tok/s` thermally capped), while `Llama-3.2-1B` hits **`5,155 tok/s`** (`3.15x`).

### 2. Single-user decode, Arabic speech, MoE streaming, and 48K context

For single-user latency, cutting bytes off the `152 GB/s` bus matters most. On `Qwen3-8B`, default `Q4_K_M` runs at `35.1` to `36.1 tok/s`.

Native HMX 2-bit weights (`weight.c`) trim `1.06 GiB` off DSP weights and hit **`~44.1 tok/s`** (`1.69x` vs same-laptop `llama.cpp` CPU `Q4_K_M`, trading weight precision for memory savings and speed).

On `Llama-3.2-1B`, plain NPU decode runs at `254.7 tok/s` and reaches **`404.0 tok/s`** with Suffix64 speculative decoding (`2.44x` vs `llama.cpp` CPU).

Daily speech recognition was one of my original reasons for hacking on Snapdragon NPU.

Running Cohere Transcribe in Pure Blood plus Hexagon HMX transcribes an `8.77 s` Arabic clip in **`47.6 ms`** on Nano `456M` (`184.2x` real time) and **`110.5 ms`** on v2 `2B` (`79.4x` real time) at `54` to `58 °C` NPU.

Real-time factor here is clip length divided by compute latency, and parity was checked against reference model outputs rather than a separate human WER benchmark.

![Streaming only active experts from a 12 GiB MoE model on NVMe through a bounded 364 MiB SLRU slab into Hexagon NPU with 0 B swap](/assets/03e7041ce02c15482dae8565.svg)

For large sparse models and long context, two separate mechanisms keep a thin laptop comfortable:

- **Bounded SLRU MoE streaming:** For sparse `12 GiB`-class Mixture-of-Experts weights, a cache-coherent DMA-BUF slab pool streams `3,072` NVMe extents through a bounded **`364 MiB`** expert pool with `0 B` swap (`19 us` DSP lookup, `min_cos = 0.999897`).
- **48K context across NPU or GPU:** Even at `48K` context, HexEngine runs on Hexagon at **`29.3 tok/s`** or moves the workload entirely onto Adreno Vulkan (`Qwen3-8B` / `48K` path at **`21.4 tok/s`**, **`316 MiB`** host RSS with Vulkan buffers allocated separately in unified memory, zero CDSP sessions), and handles `30B` overflow models at `7.0` to `9.3 tok/s`.

### 3. The portability test: stock unrooted OnePlus Pad 3

![One Pure-Blood core calling qurt_hvx_get_units() to scale across X2 Elite Linux with 8 HVX units and OnePlus Pad 3 Android with 6 HVX units at 91.6 tok/s](/assets/dfacdaab27c398b5daf9df7f.svg)

```c
/* dsp/hex2_hvx_pool.c: ask QuRT at runtime (8 HVX on X2 Elite v81, 6 on OnePlus Pad 3 v79) */
const uint32_t units = ((uint32_t)qurt_hvx_get_units() >> 8) & 0xFFU;
p->n_workers = units > HEX2_HVX_MAX_WORKERS ? HEX2_HVX_MAX_WORKERS : (units ? units : 1U);
```

The cleanest test of whether the core was actually lean came when I moved it to mobile silicon.

Adding dynamic `qurt_hvx_get_units()` worker detection (`6x` HVX on Pad 3 vs `8x` on X2 Elite) and Snapdragon 8 Elite (`-mv79`) support took **`+19` net lines** on the DSP and **`+59` net lines** on the Pure-Blood host.

Pushing `hexnpu`, `libhex2_skel.so`, and `Llama-3.2-1B-Instruct-Q4_0` onto a stock unrooted OnePlus Pad 3 ran 100% standalone on-device: **`533.3 tok/s`** prefill, **`91.6 tok/s`** cold / **`70.6 tok/s`** warm decode, **`16/16`** exact token parity against X2 Elite, **`40.7 °C`** peak NPU, and **`0 W`** idle after 6 seconds.

### 4. Respecting the battery when you stop typing

None of these numbers matter on a thin laptop if the NPU stays pinned at high power between prompts.

Releasing `/dev/fastrpc-cdsp` automatically after 6 seconds of idle time drops NPU power back to **`0 W`**, and warm HXMF loading brings `Llama-3.2-1B` back up in under `100 ms` on X2 Elite.

## Where HexEngine Goes Next

My goal is simple: help make Snapdragon laptops, tablets, and phones feel like first-class machines for daily local AI without turning the runtime into a massive monolith.

Looking ahead, four areas matter most to me right now:

1. **Up-front hardware safety and fit estimation:** Before loading a model, the engine should tell you clearly whether it fits safely on your exact chip (memory, thermal headroom, and expected speed) rather than letting you guess and hit an OOM or throttle wall.
2. **Keeping the toolchain decoupled from the core server:** If the execution core stays cleanly separated from any specific harness, HexEngine can keep running standalone while also plugging cleanly into `llama.cpp`, Windows, or mobile apps later.
3. **Supporting new model architectures without bloating the core:** Hybrid and non-standard models will keep coming. Isolating model-specific choices behind `ModelRecipe` plus reusable math primitives lets us support new architectures cleanly without cluttering the core loop.
4. **Better hardware-aware profiling and faster verification loops:** Traditional synthetic unit tests miss the hardest NPU problems (DDR bus contention, thermal throttling, numerical drift, and FastRPC lifetime traps). Building smarter Blood-native profiling and real-hardware benchmark verification loops is the next big step so every design change can be tested and released faster with real confidence.

HexEngine is evolving in public at [github.com/abdelkareemkobo/hexengine](https://github.com/abdelkareemkobo/hexengine). If you are building on Snapdragon Linux, Android NPUs, Blood, or new model architectures, jump into the code and push it further.
