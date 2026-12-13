---
permalink: /lab/cohere-transcribe-2-nano
title: "Cohere Transcribe 2 Nano · تحويل صوت بلا خسارة على X2 Elite"
description: "وصفة مختبر كوبو: نموذج Cohere Transcribe 2.0 Nano (450M) و2B بدقة BF16/FP16 بلا خسارة على Snapdragon X2 Elite تحت Omarchy Linux. تحويل عربي أسرع بـ8.9× (65.7× الزمن الحقيقي، 152.6 ms لـ10 ثوانٍ) وإنجليزي بـ89.3× وتطابق تام 64/64 و42/42."
section: lab
series: local-ai
seriesStep: 40
date: 2026-12-08
lang: ar
dir: rtl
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
<div class="c2-race-mount" data-lang="ar"></div>
<script src="/static/cohere2-race-widget.js" defer></script>

## لماذا ينجح هذا التحسين على Snapdragon X2 Elite

1. **دقة FP16 على NPU بلا تكميم تناسب القيم الشاذة في Cohere 2.0:** أظهر فحص `fp8_scales.safetensors` قفزات تنشيط تصل إلى `2,954×` الوسيط (`4.35`) في طبقات `feed_forward{1,2}.down_proj` عند الطبقات 12 و13 و19–23. التكميم الساذج إلى INT8 بمقياس واحد يشوّه هذه الطبقات، بينما تنفّذ وحدة **Hexagon FP16 HMX** جميع عمليات الضرب الـ288 في المُشفِّر خلال `11.6 ms` على DSP (`37.15 ms` للمُشفِّر كاملًا، أسرع بـ**`19.7×`** من PyTorch البالغ `730.4 ms`) بتطابق جشع تام **`64/64`** للعربية و**`42/42`** للإنجليزية عند **`59.0 °C`**.
2. **تثبيت نوى Prime + فك ترميز `vbfdotq_f32` على Oryon:** تثبيت التنفيذ على نوى Oryon Prime الـ12 (`taskset -c 6-17`) مع استبدال أقفال `pthread_mutex` بحاجز دوران ذرّي وقراءة أوزان BF16 عبر `PRFM PLDL1STRM` رفع سرعة فك الترميز من `92.4 tok/s` إلى **`546.6–572.9 tok/s`** (`63.6%` من سقف LPDDR5X الفيزيائي) دون أي تكميم.
3. **كفاءة ذاكرة بلا خسارة (`688.8 MiB` RSS / `52.1 MiB` بوضع التدفق):** تحرير صفحات BF16 المربوطة بـ`mmap` عبر `madvise(MADV_DONTNEED)` خفّض ذروة الذاكرة إلى النصف تقريبًا. أما نموذج `cohere-transcribe-2.0` (2B بحجم `4.1 GB`) فيعمل بوضع التدفق طبقةً بطبقة بسرعة **`23.1×` الزمن الحقيقي (`434.6 ms` وفك `310 tok/s`)** داخل **`102.1 MiB`** فقط من ذاكرة المسرّع (أقل بـ`39×`).

## جرّبها اليوم (المرجع العام على Snapdragon X2 Elite)

```bash
# 1. تحميل النموذج الرسمي من Hugging Face (Nano 450M أو 2B)
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir ./cohere-transcribe-2.0-nano

# 2. تثبيت مرجع PyTorch BF16 على نوى Oryon Prime الـ12 لتجنب بطء نوى الكفاءة
OMP_NUM_THREADS=12 taskset -c 6-17 python3 -c "
import torch
from transformers import AutoModelForSpeechSeq2Seq
m = AutoModelForSpeechSeq2Seq.from_pretrained('./cohere-transcribe-2.0-nano', dtype=torch.bfloat16)
print('Loaded lossless BF16:', sum(p.numel() for p in m.parameters())/1e6, 'M params')
"

# 3. تحقّق بنفسك من قفزة القيم الشاذة 2,954× في fp8_scales.safetensors
python3 -c "
from safetensors.torch import load_file
s = sorted((float(v.max()), k) for k, v in load_file('./cohere-transcribe-2.0-nano/fp8_scales.safetensors').items())
print('median:', s[len(s)//2][0], '| top-3:', s[-3:])
"
```

> [!note] حالة محرك C99 / Hexagon NPU المخصص
> قياسات `65.7× RT` للعربية و`89.3× RT` للإنجليزية وذاكرة التدفق `52–102 MiB` أُخذت على نموذجنا الأولي المستقل بلغة C99 مع وحدة Hexagon v81 FP16 (بتطابق تام بلا خسارة أمام مرجع PyTorch BF16 أعلاه). لم يُحزَم هذا المحرك للنشر العام بعد؛ لكن جميع التقنيات العامة مشروحة بالكامل في المقال أدناه ليستفيد منها أي محرك تشغيل.

## ما الذي يعمل على جهازك؟

| النطاق | يعمل على | ماذا تستفيد |
| --- | --- | --- |
| **الجميع** | أي جهاز لينكس أو macOS أو Windows (x86 أو ARM) | اكتشاف القيم الشاذة قبل التكميم (`fp8_scales.safetensors`)، قراءة `safetensors` مباشرة عبر `mmap` مع `MADV_DONTNEED`، طي `BatchNorm1d` رياضيًا، رأس `aux_ctc` لتوقيت الكلمات كل 80 ms، حاجز الدوران الذرّي، وإعادة استخدام 4 مصفوفات مؤقتة. |
| **أجهزة ARM64** | أي حاسوب ARMv8.6-A+ (Snapdragon أو Graviton أو Apple Silicon) | فك ترميز BF16 عتادي بـ`vbfdotq_f32` (`546.6 tok/s` لـNano و`310 tok/s` لـ2B)، حماية كاش L2 عبر `PLDL1STRM`، تثبيت نوى Prime (`taskset -c 6-17`)، وتجنب `+sve` على نوى 128-bit SVE. |
| **Snapdragon X2 Elite** | ASUS Zenbook A16 (`SC8480XP` مع Hexagon v81 NPU) | مُشفِّر FP16 HMX مقيم (`11.6 ms` لـNano و`59.0 ms` لـ2B على DSP عند `59.0 °C`) ووضع تدفق طبقة بطبقة (`52–102 MiB`). |

[اقرأ المقال الهندسي العام](/blog/snapdragon-x2-cohere-transcribe-2-lossless-ar.html) · [النسخة الإنجليزية](/blog/snapdragon-x2-cohere-transcribe-2-lossless.html) · [العودة إلى مختبر كوبو](/lab/index.html)
