---
permalink: /lab/qwen4-35b-a3b
title: "Qwen4-35B-A3B · تداخل CPU ‖ NPU"
description: "وصفة مختبر كوبو: Qwen4-35B-A3B بصيغة UD-Q4_K_XL ‏(33.75 GiB) على Snapdragon X2 Elite تحت Omarchy Linux. تداخل Hexagon HMX غير المتزامن مع BFDOT وi8mm يصل إلى 184.38 tok/s معالجة مسبقة (2.68× CPU) و32.06 tok/s فك ترميز عادي عند 61.7 °C، بتطابق 64/64 وبدون swap."
section: lab
series: local-ai
seriesStep: 30
date: 2026-12-05
modified: 2026-12-06
lang: ar
dir: rtl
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
## لماذا نجح هذا التحسين

1. **كشف التتبع حلقة BF16 قياسية مخفية (`653 ms`، أي 33% من المعالجة المسبقة).** نواة `BFDOT` من 19 سطرًا على ARMv8.6 (`#33837`) مع بلاطات `2×2 i8mm` لخبراء MoE (`#33872`) وتجاوز مفهرس QSA (`#33873`) رفعت الفك العادي بلا خسارة فوق `32 tok/s` (`57.7 tok/s` مع `mtp+ngram` الدافئ، بتطابق `64/64`).
2. **تداخل `CPU ‖ NPU` غير المتزامن.** حزم 405 عمليات `Q8_0` كثيفة داخل `1.68 GiB` من dma-buf على Hexagon v81 HMX رفع معالجة `pp214` من `68.7` إلى `184.4 tok/s` (`2.68×`) وسرّع ترميز الرؤية `768×768` بمقدار `2.54×` (`4,658 -> 1,837 ms`).
3. **حدود حرارية وفيزيائية صريحة.** تثبيت أنوية Prime على `2.611 GHz` يبقي نموذج `33.75 GiB` قابلًا للتكرار عند `61.7 °C` (بينما بلغت `4.454 GHz` حرارة `89.6 °C` وأُهملت)، أمام سقف DRAM لمحرك واحد يبلغ `47.02 tok/s` (`142 GB/s`). وعندما تقرأ كل المحركات معًا تعطي الذاكرة `186.6 GB/s`، فيرتفع السقف إلى نحو `62 tok/s`.

## جرّبها اليوم

```bash
cmake -B build -DGGML_NATIVE=ON \
  -DCMAKE_C_FLAGS="-march=armv8.6-a+i8mm+bf16+dotprod" \
  -DCMAKE_CXX_FLAGS="-march=armv8.6-a+i8mm+bf16+dotprod"
cmake --build build --target llama-cli -j$(nproc)

taskset -c 6-17 ./build/bin/llama-cli \
  -m Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
  -t 12 -ngl 0 -fa on
```

طلبات الدمج المفتوحة: [llama.cpp#33837](https://github.com/ggml-org/llama.cpp/pull/33837) (`BFDOT`)، و[llama.cpp#33872](https://github.com/ggml-org/llama.cpp/pull/33872) (`2×2 i8mm` لـ MoE)، و[llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873) (تجاوز مفهرس QSA)، و[omarchy-local-ai#203](https://github.com/omacom/omarchy-local-ai/pull/203) (دعم Snapdragon X2 Elite وفئة 48 GB).

## ما الذي يعمل على جهازك؟

| النطاق | يعمل على | ماذا تستفيد |
| --- | --- | --- |
| **للجميع** | أي CPU أو GPU على `llama.cpp` | تجاوز مفهرس QSA (`#33873`، زيادة `+11.7–16.1%` في الفك العادي) مع وصفة تعديل الكود `mtp+ngram`. |
| **المعمارية / النظام** | أي جهاز ARMv8.6-A يعمل بـ Linux أو macOS (Snapdragon وApple Silicon وGraviton) + Omarchy | نواة `BFDOT` (`#33837`) وبلاطات `2×2 i8mm` (`#33872`) وتثبيت أنوية Prime عبر `taskset` ودعم `omarchy-local-ai#203`. |
| **هذه الشريحة فقط** | Snapdragon X2 Elite (SC8480XP ومعالج Hexagon v81 NPU) | معالجة مسبقة بتداخل `CPU ‖ NPU` على HMX (`184.4 tok/s`)، وتفريغ 110 عمليات ViT للرؤية (`2.54×`)، وتثبيت حراري عند `2.611 GHz` (`61.7 °C`). |

للمقارنة مع بطاقة مكتبية للنموذج نفسه: [وصفة RTX 5090 (32 GB)](/lab/qwen4-35b-a3b-rtx5090.html).
