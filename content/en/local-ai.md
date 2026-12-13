---
permalink: /en/local-ai
section: page
guideFor: local-ai
title: Making AI smaller and faster
seoTitle: Local AI on Snapdragon and RTX 5090 | Kareem’s experiments
description: Follow my Linux inference experiments from choosing a laptop to splitting work between the CPU and NPU, checking Arabic transcripts and fitting Qwen4 in 32 GB.
lang: en
dir: ltr
publish: true
comments: false
toc: false
questions:
  10: Why buy a laptop without NVIDIA?
  20: Why read the prompt on the NPU and generate on the CPU?
  30: Where did the CPU spend its time?
  40: Did the faster model transcribe the same words?
  50: What changes with 32 GB of GPU memory?
---

I have an RTX 5090 at home. What can I still run when I take just my laptop and leave the house?

Start with the laptop decision, or jump to the model you use. Each lab page gives the test setup. Check which commands are public before comparing your results with mine.

One distinction matters throughout: getting the first word quickly and generating the rest quickly are different problems. Inkling is where I found a use for both processors.
