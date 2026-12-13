---
permalink: /blog/zenbook-a16-linux
section: blog
series: local-ai
seriesStep: 10
title: "I Do AI Research. Why Did I Buy a Laptop Without NVIDIA?"
seoTitle: "ASUS Zenbook A16 Linux Review: Why I Skipped NVIDIA"
description: "I paid 100,000 EGP for a Snapdragon X2 Elite Extreme laptop. Here’s how I use Omarchy for coding and local AI, and what my battery logs missed."
author: kareem
publish: true
socialImage: zenbook-a16-linux-card.jpg
lang: en
dir: ltr
date: 2026-12-12
tags:
  - review
  - product_review
  - snapdragon-x2-elite
  - omarchy-linux
  - local-llm
  - hexagon-npu
---

I knew I'd bought the right laptop when I finally got Inkling 2 Mini, a 26-billion-parameter language model, running on the Snapdragon NPU under Linux.

The NPU read my prompt. The CPU wrote the answer. Getting them to share one copy of the model took more work than installing Linux on the laptop in the first place.

But the reason I went shopping for a laptop had very little to do with running language models. I live in Egypt, and sometimes the electricity goes out.

My old MSI had a GTX 1660 Ti. By the end, I couldn't count on getting even an hour out of the battery. Sometimes the charge would drop while the laptop was plugged in. If the power went out, the laptop could shut down immediately.

I wanted to be able to finish what I was doing.

<figure class="article-plate">
  <img class="field-plate" src="/static/field/plates/laptop.svg" alt="An open laptop with a terminal on screen." width="480" height="360">
  <figcaption>ASUS Zenbook A16<br>Snapdragon X2 Elite Extreme · Omarchy</figcaption>
</figure>

## I already bought the expensive GPU

Earlier this year I wrote about [building a PC for AI research in Egypt](/blog/posts/products_reviews/building_ai_pc_in_egypt.html). I made the case for buying an RTX 5090 instead of renting GPUs. Now I'm going to tell you why I'd rent a GPU before buying another one in a laptop.

The difference is how often I need it and for how long.

A fine-tuning run can take me a week. If I'm doing that regularly, paying by the hour gets expensive. I can leave the job running on my 5090 and connect to it from whatever laptop I'm using.

For an occasional experiment, I can try Kaggle or Colab, use Hugging Face, or rent a machine on RunPod. And when a job needs an H200, I'd have to rent one anyway.

Honestly, I didn't even look at NVIDIA laptops this time. I already knew what I wanted from my next laptop, and another dedicated GPU wasn't on the list.

There's an obvious hole in my setup. If the power goes out at home, my desktop can go down too. The Zenbook doesn't save a training run. It lets me keep writing code, reading papers and testing things locally.

## What 100,000 EGP bought me

I bought the ASUS Zenbook A16 (UX3607OA) with the 18-core Snapdragon X2 Elite Extreme, 48 GB of memory and a 512 GB SSD.

The first thing I'd tell you about the hardware is how little it weighs for a 16-inch laptop. Pick it up and you'd expect ASUS to have compromised somewhere on the build. I think the build quality is excellent.

If I wanted a big screen, a lot of memory and good battery life, why not a MacBook Pro? I was curious what it would cost in Egypt to get the same 48 GB of memory in a 16-inch Mac.

| | [Zenbook A16](https://www.asus.com/eg-en/laptops/for-home/zenbook/asus-zenbook-a16-ux3607/techspec/) | [MacBook Pro 16, M5 Pro](https://www.apple.com/eg/macbook-pro/specs/) |
| :--- | :--- | :--- |
| Price | 100,000 EGP paid | 247,700–252,999 EGP listed |
| Memory | 48 GB | 48 GB |
| SSD | 512 GB | 1 TB |
| Weight | 1.20 kg | 2.14 kg |
| Display | 2880 × 1800 OLED | 3456 × 2234 Liquid Retina XDR |
| Peak memory bandwidth | 228 GB/s | 307 GB/s |

Those Mac prices are from [Techmart](https://techmartme.com/product/macbook-pro-16-inch-m5-pro-18-core-cpu-20-core-gpu-48gb-unified-memory-1tb-ssd-storage/) and [2B](https://2b.com.eg/en/apple-macbook-pro-m5-chip-with-18-core-cpu-and-20-core-gpu-48gb-1tb-ssd-16-liquid-retina-macos-space-black.html) in December 2026. The Mac comes with twice the storage. It also costs about two and a half times what I paid.

I'd take the Zenbook's 120 Hz OLED for the dark terminal and editor I spend most of my day looking at. The MacBook Pro has a higher resolution and gets brighter outdoors.

What I envy is Apple's memory bandwidth. When you're generating text one token at a time, you can spend more time getting the weights out of memory than doing the math.

One small annoyance with the ASUS: only one USB-A port. There are two USB4 Type-C ports, HDMI, an SD card reader and a headphone jack. Plug in the USB-C charger and you have one Type-C port left.

## Installing Omarchy was the easy part

I installed Omarchy on November 18. By December 11, my package log showed 34 kernel upgrades. I'm on the development channel, so don't expect the same experience from a stable installation.

I work in Tern, Antigravity and Omnigent. Python, Node.js, Rust, Clang, Docker and Zed all have native ARM64 builds on my machine.

Before switching, check the tools you can't replace. Docker running on ARM doesn't mean your team's image ships an ARM build.

I timed one small part of my edit-and-build loop: rebuilding [HexEngine](https://github.com/abdelkareemkobo/hexengine)'s JSON schema library. Compiling and linking two C files with Clang 23 at `-O3` took 193 ms, the median of five warm builds on the balanced profile.

I wish the webcam had been that straightforward. At one point I had a separate kernel entry in my boot menu just to test the camera. On November 26, Omarchy shipped [support for the A16 camera](https://github.com/omacom/omarchy-pkgs/pull/3617).

I can use the webcam now. I still don't like the image quality, and I don't know how much of that is software. The infrared camera shows up in Linux, but I can't use it to unlock my laptop.

[Omarchy capped the SSD connection at PCIe Gen 3](https://github.com/omacom/omarchy/commit/39d35ba4f451ed784453e6ce96ef1be256a07e3f) after drives dropped offline under load at Gen 4. My laptop has that limit too. In Omarchy's tests, read latency and throughput stayed the same because disk encryption was already the bottleneck.

If you need to open the box on Sunday and join a client call on Monday, I'd check the current state of the camera and audio before buying. A review of this machine from three weeks ago would already give you a different answer.

## I went to sleep. My agents didn't.

I went back through the battery history to see how long I could work unplugged. On December 7, the charge went from 76% to 33% in just under two hours. ActivityWatch showed Antigravity in the foreground for 104 of those 120 minutes.

You could easily label that “two hours of programming.” But the window I was looking at tells you very little about what the rest of the machine was doing.

I had agents running experiments in parallel. Some kept going while I slept, using the CPU, GPU and NPU.

On another morning, the battery went from 98% to 10% in two hours and eight minutes. I was away from the keyboard for 45 of those minutes.

I don't have a clean comparison with a MacBook doing the same work. I wouldn't use either session to tell you how long the Zenbook lasts if you're just editing code and running your jobs remotely.

I can tell you how quickly it charges. On two different days, I went from **20% to 70% in 33 and 37 minutes** while using the laptop. On desk days I have it set to stop at 80%.

The fans do come on. During one four-minute local coding-agent test, the hottest CPU reading was 77°C and the DSP reached 75°C. I wouldn't buy it expecting a fanless machine.

Since buying the Zenbook, the electricity has gone out several times.

I turn on my phone's hotspot and continue working.

That's it.

If you've spent years working on a laptop that could shut down the moment the electricity went out, you'll understand how much I appreciate how boring this has become.

## What can I run when the 5090 is unavailable?

Here's a simplified version of a bug I gave a local coding agent. This Python function splits a list into pages. Can you see which page goes missing?

```python
def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items) - 1, size)]
```

Try it with `[1, 2, 3]` and a page size of two. You get `[[1, 2]]`. The last item disappears because `range(0, 2, 2)` never reaches index 2.

I connected OpenCode to a local llama.cpp server running Inkling 2 Mini. I used my own Hexagon library for the NPU and ran generation on the CPU. You won't get this setup just by installing Omarchy.

With the model already loaded, the agent took 47 seconds to find the bug, remove the `- 1` and run the tests. The fix passed the hidden checks too.

What I liked most about this example was that the agent got the explanation wrong.

It said the last page was lost whenever it wasn't full. Try five items with a page size of three. The last page has two items, and the original code returns both.

The bug only eats a page when there's exactly one item on it.

I'd let this model work on another small bug. I'd still run the example before repeating its explanation to somebody else.

### Why I use the NPU to read and the CPU to write

ASUS advertises an 80 TOPS NPU. When I ask an agent a question about a file, the two numbers I care about are how long I wait for the first word and how long I wait for the answer to finish.

I tried the same 512-token prompt with Qwen3 8B, quantized to Q4_K_M, and asked for 64 tokens back. I used 12 threads, the power-saver profile and a warm model with no cached prompt. Each configuration ran twice.

The first token comes out of prompt processing. That leaves 63 more generation steps. I timed each whole request on the client, from sending the prompt to receiving the complete answer.

| Qwen3 8B on the A16 | Reading the prompt | Writing the answer | Request time |
| :--- | ---: | ---: | ---: |
| llama.cpp, CPU | 110–111 tok/s | 21.5–21.6 tok/s | 7.55–7.56 s |
| llama.cpp, packaged Hexagon backend | 1,380–1,385 tok/s | 8.9 tok/s | 7.46–7.47 s |
| HexEngine, NPU prefill and CPU decode | 672–710 tok/s | 20.8–20.9 tok/s | 3.76–3.78 s |
| llama.cpp, locally tuned Hexagon library | 1,815–1,837 tok/s | 23.5–23.6 tok/s | 2.96–2.97 s |

All eight runs produced the same 64 token IDs. Look at the first two rows. The NPU read the prompt more than 12 times as fast, and I saved about a tenth of a second on the whole request.

While reading a prompt, the model can work on many tokens together. When writing, it typically needs the previous token before it can produce the next one. The packaged backend gave almost all the time back during generation.

That's why splitting the work made sense for [my first Inkling experiment](/blog/snapdragon-x2-npu-hybrid-llm.html). The last row is why I keep experimenting. Changing the software on the same chip beat my split implementation on this particular test.

The Adreno GPU hasn't convinced me yet. In one short, instrumented [Qwen4 35B A3B](/en/lab/qwen4-35b-a3b.html) test, Vulkan generated about 12 tokens per second against 26 on the CPU. That's one model and one driver setup.

I've put the details of [Inkling's code editing experiments](/en/lab/inkling-2-mini.html) in Kobo Lab. The software is changing fast. [Some of the firmware files I needed for the NPU](https://github.com/omacom/omarchy-pkgs/pull/5330) only reached my Omarchy installation on December 11.

### One extra word in Arabic

I also tried [Cohere Transcribe 2 Nano](/en/lab/cohere-transcribe-2-nano.html) on a 10-second Egyptian Arabic clip. The model took 156 ms, the median of three warm passes excluding loading and audio preprocessing.

The transcript matched the model's published output exactly. It also had an extra word, <bdi lang="ar" dir="rtl">أو</bdi> (“or”), that wasn't in the [human transcript](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/main/tests/samples.json#L70-L88). I could check that my optimizations hadn't changed the answer and still be looking at a transcription error.

## Would I take the MacBook if it were free?

I'd keep the Zenbook. I don't want to be locked into macOS.

If this were my only computer and I needed to develop CUDA kernels away from an internet connection, I'd buy an NVIDIA laptop. If I wanted a Linux laptop I could set up once and forget about, I'd be cautious about this particular Snapdragon today.

My situation is a little different. I already have a machine for training. I wanted a laptop I could keep working on when the electricity went out.

I could have sent that first Inkling prompt to my 5090. I'd have got the answer sooner, and I'd still have no idea how to make the Snapdragon do it.
