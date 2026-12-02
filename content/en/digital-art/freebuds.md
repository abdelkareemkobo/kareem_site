---
permalink: /en/digital-art/freebuds
title: FreeBuds on Omarchy
description: An Omarchy plugin for controlling Huawei FreeBuds from Linux and seeing when the earbud microphone is in use.
section: digital-art
date: 2026-12-02
lang: en
dir: ltr
publish: true
toc: false
comments: false
cssclasses: [art-plugin-guide]
---

I wanted to check the battery and change noise modes on my FreeBuds 7i from the desktop. I put those controls next to Now Playing in the Omarchy bar. The mic indicator watches PipeWire’s audio links so I can see when an app is actually using the earbuds’ microphone.

Change noise mode, skip a track, or start a sample call above to see the mic indicator. The demo simulates the panel without requesting audio permissions.

## Listening from the bar

- **Battery and playback.** See the charge for each earbud and the case. Play, pause, or skip tracks from the same panel.
- **Noise and spatial audio.** Switch between noise cancellation, **Off**, and **Awareness**, which lets outside sound through. Supported models can also use fixed or head-tracked spatial audio.
- **Microphone.** The bar shows a mic icon when an app is using the earbuds' microphone. The panel also says **FreeBuds mic in use**.

![FreeBuds listening panel showing separate battery levels, playback controls, noise modes, and the microphone indicator](../../digital-art/screenshots/freebuds-listening.png)
*The listening panel with a sample track and the mic indicator active.*

## Device settings

On the FreeBuds 7i, turn on **Pause when removed** to pause playback when you take a bud out. **Auto-reconnect** tries to reconnect when you take the buds out of the case. You can also set head gestures and one-earbud noise cancellation here.

![FreeBuds Device settings with switches for wear detection, head gestures, single-earbud noise cancellation, and auto-reconnect](../../digital-art/screenshots/freebuds-settings.png)
*The 7i settings shown with sample preferences.*

[Source code and installation on GitHub](https://github.com/abdelkareemkobo/omarchy-freebuds) · [My FreeBuds 7i review](/blog/posts/products_reviews/huawei-freebuds-7i.html)
