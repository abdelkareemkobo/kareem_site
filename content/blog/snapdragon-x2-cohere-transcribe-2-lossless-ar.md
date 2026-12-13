---
permalink: /blog/snapdragon-x2-cohere-transcribe-2-lossless-ar
section: blog
series: local-ai
seriesStep: 40
title: "تشغيل Cohere Transcribe 2.0 بسرعة 65×–137× بلا خسارة"
description: "دروس عامة من تحليل أداء Cohere Transcribe 2.0 Nano ‏(450M) و2B: لماذا يفشل التكميم الساذج إلى INT8 أمام قيمة شاذة تبلغ 2,954×، و6 تسريعات تصلح لأي معالج وتخفض الذاكرة إلى النصف، مع قياسات على Snapdragon X2 Elite بلغت 65.7× و89.3× الزمن الحقيقي بتطابق تام 64/64 و42/42."
author: kareem
publish: true
unlisted: true
lang: ar
dir: rtl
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
  <img class="field-plate" src="/static/field/plates/mic.svg" alt="ميكروفون استوديو وموجة صوتية." width="480" height="360">
  <figcaption><bdi>Cohere Transcribe 2 Nano</bdi><br>بلغ وسيط مقاييس التنشيط في المُشفِّر 4.35، ووصلت أعلى قيمة إلى 2,954. <a href="cohere-transcribe-2-lossless-cover.webp">شاهد الرسم الأصلي</a></figcaption>
</figure>

<p class="post-lang-link"><a href="/blog/snapdragon-x2-cohere-transcribe-2-lossless.html" hreflang="en" lang="en" dir="ltr">Read this post in English</a></p>

أردت تفريغًا صوتيًا سريعًا وخاصًا للعربية والإنجليزية على حاسوب محمول — فوريًا للإملاء اليومي، دون التضحية بالدقة أو استهلاك الذاكرة.

حين أطلقت Cohere نموذج **Cohere Transcribe 2.0**، قدّم أخيرًا الدقة التي أبحث عنها.

المشكلة كانت السرعة. تفريغ 10 ثوانٍ من العربية في PyTorch استغرق **1.36 ثانية** و **1.45 GB** من الذاكرة.

دون خسارة كلمة واحدة من الدقة، وصلنا بالمقطع نفسه إلى:

- **0.15 ثانية (65.7×)** للعربية و **0.11 ثانية (89.3×)** للإنجليزية بنصف الذاكرة (689 MB).
- **0.07 ثانية (137×)** بوضع فك 4 بت اختياري.
- **0.02 ثانية (404×–439×)** لمحاذاة نص جاهز بالكلمات.

اضغط تشغيل لتستمع إلى المقطع وتشاهد المحركات الأربعة تتسابق:

<div class="c2-race-mount" data-lang="ar"></div>
<script src="/static/cohere2-race-widget.js" defer></script>

<figure style="margin:1.5rem 0">
  <video controls playsinline preload="metadata" style="width:100%;border-radius:12px;border:1px solid var(--ed-line,#e4ddd0);display:block">
    <source src="cohere2-3way-race-en.mp4" type="video/mp4" />
  </video>
  <figcaption style="margin-top:.55rem;font-size:.86rem;color:var(--ed-muted,#6b665d)">تسجيل حي بالزمن الحقيقي على Snapdragon X2 Elite (100.2 ثانية إنجليزية): PyTorch (<code>8.25s</code>) مقابل Hex 3.7.0 Vulkan (<code>4.21s</code>) مقابل محركنا على X2 Elite NPU (<code>1.12s</code>).</figcaption>
</figure>

### كيف يمر مقطع مدته 10 ثوانٍ داخل النظام؟

تخيّل Cohere Transcribe 2.0 كمصنع من خطوتين:

1. **الاستماع (المُشفِّر / Encoder):** يقرأ الثواني العشر كلها دفعةً واحدة ويحوّل الصوت إلى تمثيلات رياضية.
2. **الكتابة (المُفكِّك / Decoder):** يقرأ هذه التمثيلات ويكتب النص كلمةً تلو الأخرى.

افتراضيًا، قضى PyTorch نحو <span dir="ltr">730 ms</span> في الاستماع و<span dir="ltr">628 ms</span> في الكتابة. بقي نحو 90% من الحاسوب خاملًا بسبب حلقات أحادية الخيط وأقفال نظام التشغيل ونسخ الذاكرة المكررة.

كل تحسين أدناه يبدأ بقاعدة واحدة: **تطابق تام كلمةً بكلمة أولًا**، مع فصل ما يعمل على أي جهاز عمّا يخص حاسوب الاختبار Snapdragon X2 Elite.

| المهمة (مقطع 10 ثوانٍ) | PyTorch BF16 | محرك C99 | المكسب |
| :--- | ---: | ---: | ---: |
| Nano عربي (BF16 بلا خسارة، 64/64) | <span dir="ltr">1,358 ms</span> | <strong><span dir="ltr">152.6 ms (65.7×)</span></strong> | <strong><span dir="ltr">8.9×</span></strong> |
| Nano إنجليزي (BF16 بلا خسارة، 42/42) | <span dir="ltr">1,064 ms</span> | <strong><span dir="ltr">112.2 ms (89.3×)</span></strong> | <strong><span dir="ltr">9.5×</span></strong> |
| Nano عربي (فك 4 بت غير متماثل)* | <span dir="ltr">1,358 ms</span> | <strong><span dir="ltr">73.1 ms (137.1×)</span></strong> | <strong><span dir="ltr">18.6×</span></strong> |
| Nano إنجليزي (فك 4 بت غير متماثل)* | <span dir="ltr">1,064 ms</span> | <strong><span dir="ltr">73.9 ms (135.6×)</span></strong> | <strong><span dir="ltr">14.4×</span></strong> |
| محاذاة قسرية بـ8 طبقات (عربي / إنجليزي) | أداة منفصلة | <strong><span dir="ltr">24.8 / 22.8 ms</span></strong> | <strong><span dir="ltr">404–439×</span></strong> |
| ذروة RSS / تدفق 2B بطبقة واحدة | <span dir="ltr">1.45 / 3.96 GB</span> | <strong><span dir="ltr">689 / 102 MB</span></strong> | <strong><span dir="ltr">-52% / 39×</span></strong> |

*\*وضع اختياري غير متماثل (مُشفِّر FP16 + مُفكِّك 4 بت، مستلهم من [`BradleyFarquharson/cohere-metal`](https://github.com/BradleyFarquharson/cohere-metal) بينما اكتشفنا قفزة <span dir="ltr">2,954×</span> بشكل مستقل): حقّق <span dir="ltr">64/64</span> عربيًا و<span dir="ltr">42/42</span> إنجليزيًا (<span dir="ltr">72/72</span> إنجليزي إضافي و<span dir="ltr">132/133</span> عربي إضافي)، بينما يبقى وضع BF16 الافتراضي مطابقًا بتًّا ببت.*

> [!tip] تريد وصفة Snapdragon X2 Elite نفسها؟
> هذا المقال يشرح **الدروس العامة لأي شريحة**. أما إعداد X2 Elite تحديدًا، وقياسات الحرارة (<span dir="ltr">59.0 °C</span> على DSP)، والخط الزمني التفاعلي، فتجدها في [مختبر كوبو · Cohere Transcribe 2](/lab/cohere-transcribe-2-nano.html) أو [النسخة الإنجليزية من المختبر](/en/lab/cohere-transcribe-2-nano.html).

---

## 1. افحص مقاييس التنشيط أولًا: فخ القيم الشاذة 2,954×

سواء نشرت Cohere Transcribe 2.0 على بطاقة NVIDIA أو Apple Silicon أو خادم x86 أو NPU في هاتف، افتح الملف المرفق `fp8_scales.safetensors` قبل أن تختار طريقة التكميم. يكفيك خمسة أسطر على أي جهاز:

```python
from safetensors.torch import load_file
scales = load_file("fp8_scales.safetensors")
vals = sorted((float(v.max()), k) for k, v in scales.items())
print("median:", vals[len(vals)//2][0])
print("top-5:", vals[-5:])
```

من بين <span dir="ltr">216</span> مقياسًا معايَرًا في مُشفِّر Nano، **يبلغ الوسيط <span dir="ltr">4.35</span>**، لكن **ثماني طبقات من نوع <span dir="ltr">feed_forward{1,2}.down_proj</span> (الطبقات 12 و13 و19–23) تقفز حتى <span dir="ltr">2,954.0</span>**، أي نحو <span dir="ltr">680×</span> الوسيط.

- **ماذا يعني هذا على أي عتاد؟** التكميم الساذج إلى INT8 بمقياس واحد لكل مصفوفة يقص هذه الطبقات الثماني أو يسحقها. إن أردت INT8 فعلًا، فاستخدم مقياسًا لكل قناة أو لكل مجموعة، أو أبقِ طبقات <span dir="ltr">down_proj</span> هذه على FP16 أو BF16.
- **لماذا تبقى FP16 وBF16 سليمتين؟** مدى FP16 يصل إلى <span dir="ltr">65,504</span>، وBF16 أوسع منه، فكلاهما يستوعب <span dir="ltr">2,954.0</span> دون أي قص، وهذا ما أعطانا تطابقًا جشعًا تامًا <span dir="ltr">64/64</span> للعربية و<span dir="ltr">42/42</span> للإنجليزية أمام PyTorch.

---

## 2. ثلاث هدايا معمارية في Cohere Transcribe 2.0

مقارنةً بالإصدار الأول ومعظم نماذج Conformer الأقدم، يزيل Cohere 2.0 أكبر صداع في وقت التشغيل لكل المحركات:

1. **RoPE مع QK-Norm بدل إزاحات الموضع النسبي:** كان الإصدار الأول يقضي جزءًا كبيرًا من وقت المُشفِّر في إسقاطات <span dir="ltr">linear_pos</span> وإزاحات <span dir="ltr">matrix_bd</span> القطرية ذات الكلفة التربيعية. الإصدار الثاني حذفها تمامًا، فيعمل FlashAttention القياسي مباشرةً.
2. **أبعاد مضاعفة لـ64 في كل مكان:** كل بُعد خطي في Nano ‏(<span dir="ltr">768, 2304, 1024, 3072</span>) وفي 2B ‏(<span dir="ltr">1280, 3840, 1024, 3072</span>) مضاعف دقيق لـ64، فلا هدر في الحشو على Tensor Cores أو AVX-512 أو SME أو وحدات NPU.
3. **توقيت كلمات مدمج كل <span dir="ltr">80 ms</span> عبر <span dir="ltr">aux_ctc</span>:** رأس CTC خفيف يقرأ مباشرةً من الطبقة الثامنة في المُشفِّر (<span dir="ltr">3.85 ms</span>)، فلا تحتاج إلى نموذج محاذاة منفصل.

**للاستزادة:**
- [التقرير التقني الرسمي من Cohere](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07) (7 ديسمبر 2026) — يشرح تدريب Bayes Risk CTC لتوقيتات <span dir="ltr">10 ms</span> والمحاذاة القسرية المستقلة.
- [BradleyFarquharson/cohere-metal](https://github.com/BradleyFarquharson/cohere-metal) — تطبيق Metal على Apple Silicon بنفس تقسيم مُشفِّر FP16 + مُفكِّك 4 بت (<span dir="ltr">397×</span> على M5 Pro بمعدل خطأ <span dir="ltr">1.77%</span>).

---

## 3. ستة تسريعات بلا خسارة تصلح لأي CPU أو GPU أو NPU

حتى بعد نقل عمليات ضرب المصفوفات في المُشفِّر إلى مسرّع سريع (<span dir="ltr">12.0 ms</span>)، استغرق نموذجنا الأولي <strong><span dir="ltr">243.2 ms</span></strong> من البداية للنهاية. كشف تحليل الأداء ستة اختناقات تنطبق على أي محرك Conformer تقريبًا:

1. **وزّع طبقات الالتفاف الأولى على الأنوية (<span dir="ltr">108.4 → 11.2 ms</span>):** طبقات الاختزال الثلاث تبدو صغيرة على الورق، لكن تشغيلها على خيط واحد استهلك نحو نصف وقت المُشفِّر. توزيع القنوات الـ256 على الأنوية سرّعها <strong><span dir="ltr">9.7×</span></strong>.
2. **ادمج <span dir="ltr">BatchNorm1d</span> في الالتفاف العمقي عند التحميل:** كل كتلة Conformer تمرر الناتج عبر التفاف عمقي ثم <span dir="ltr">BatchNorm1d</span>. دمج المعاملين في أوزان الالتفاف وانحيازه مرة واحدة عند بدء التشغيل يحذف مرورًا كاملًا على الذاكرة في كل طبقة، والنتيجة متطابقة رياضيًا.
3. **أعد استخدام المدخلات المحزومة بين الإسقاطات الشقيقة (<span dir="ltr">37.6 → 3.55 ms</span>):** الإسقاطات <span dir="ltr">(ff_gate, ff_up)</span> و<span dir="ltr">(Q, K, V)</span> تقرأ مصفوفة التنشيط نفسها. حزمها وتحويلها مرة واحدة ثم إعادة استخدامها خفّض تجهيز المدخلات بـ<span dir="ltr">42%</span>.
4. **احسب جداول RoPE مسبقًا ووزّع العمليات العنصرية (<span dir="ltr">62.5 → 7.4 ms</span>):** حساب جداول <span dir="ltr">cos/sin</span> مرة لكل مقطع، وتوزيع SwiGLU وGLU وRMSNorm والالتفاف العمقي على الأنوية، أزال <span dir="ltr">21.6 ms</span> من حلقات خفية على نواة واحدة.
5. **استبدل أقفال نظام التشغيل بحاجز دوران ذرّي في مُفكِّكات الترميز الصغيرة (<span dir="ltr">205 → 546.6 tok/s</span>):** مُفكِّك الترميز ذو الطبقات الأربع ينفذ 45 عملية ضرب مصفوفة في متجه لكل رمز، أي <span dir="ltr">2,610</span> نقطة تزامن عبر 58 رمزًا. عند هذا المستوى من الدقة الزمنية يهيمن إيقاظ <span dir="ltr">pthread_mutex</span> على الوقت؛ أما حاجز الدوران الذرّي بلغة C11 فيبقي الخيوط ساخنة ويوصل فك الترميز على CPU إلى <strong><span dir="ltr">63.6%</span></strong> من السقف النظري لعرض نطاق الذاكرة.
6. **اخفض الذاكرة إلى النصف دون فقدان بت واحد (<span dir="ltr">~1,450 → 688.8 MiB</span>):**
   - **ربط ملفات safetensors مباشرة عبر <span dir="ltr">mmap</span> مع <span dir="ltr">madvise(MADV_DONTNEED)</span>:** بعد تحويل الأوزان وتجهيزها للمسرّع، حرّر الصفحات المصدرية حتى لا يحتفظ النظام بنسختين في الذاكرة.
   - **إعادة استخدام 4 مصفوفات مؤقتة:** تدوير 4 مصفوفات تنشيط بدل 9 يخفض الذاكرة المؤقتة بـ<span dir="ltr">60%</span>.
   - **التدفق طبقةً بطبقة للنماذج الكبيرة:** حين لا يتسع نموذج 2B ‏(<span dir="ltr">4.1 GB</span>) في ذاكرة المسرّع الثابتة، يبقي تجهيز طبقة واحدة في كل مرة ذاكرة المسرّع عند <strong><span dir="ltr">52.1 MiB</span></strong> لـNano و <strong><span dir="ltr">102.1 MiB</span></strong> لـ2B، أي أقل بـ <strong><span dir="ltr">13×–39×</span></strong>.
   - **ضغط أُسس BF16 بلا خسارة (DFloat11):** يُظهر تحليل الإنتروبيا أن أوزان Nano لا تستخدم سوى 33 أسًّا مختلفًا (<span dir="ltr">11.72 bpw</span> بلا خسارة)، ما يترك <strong><span dir="ltr">26.8%</span></strong> إضافية من الذاكرة قابلة للتوفير دون فقدان أي بت.

---

## 4. الأفكار نفسها على الحاسوب المكتبي: Ryzen 9 9950X وRTX 5090

لإثبات أن هذه التقنيات ليست حكرًا على معمارية ARM، نقلنا البنية نفسها إلى محطة Linux تضم معالج **AMD Ryzen 9 9950X** (16 نواة Zen 5 بتعليمات `AVX512_BF16` و`AVX512_VNNI` بعرض 512 بت) وبطاقة **NVIDIA RTX 5090** (32 GB GDDR7).

جميع مسارات BF16 ومسارات فك 4-بت غير المتماثل أدناه طابقت الرموز المرجعية تامًا (`64/64` عربية و`42/42` إنجليزية) بصفر أخطاء كلمات وحرارة هادئة (`34–42 °C` للبطاقة و`66.5–82.5 °C` للمعالج).

| المحرك والوضع (10.02 ثانية FLEURS) | Nano عربية | Nano إنجليزية | 2B عربية | 2B إنجليزية |
|---|---:|---:|---:|---:|
| PyTorch CPU BF16 (9950X) | `28.7×` (`348.7 ms`) | `40.3×` (`248.4 ms`) | `12.7×` (`788.2 ms`) | `15.9×` (`629.8 ms`) |
| `transcribe.cpp` CPU BF16 / `Q4_K_M` | `12.2×` / `33.9×` | `16.4×` / `43.7×` | — | — |
| **Zen 5 AVX-512 BF16 (16 نواة فعلية)** | **`52.2×` (`191.8 ms`)** | **`66.6×` (`150.5 ms`)** | **`17.1×` (`584.6 ms`)** | **`20.7×` (`484.9 ms`)** |
| **Zen 5 AVX-512 `Q4_0` (16 نواة فعلية)** | **`107.2×` (`93.5 ms`)** | **`115.3×` (`86.9 ms`)** | **`25.0×` (`400.5 ms`)** | **`27.2×` (`367.9 ms`)** |
| PyTorch CUDA BF16 eager (5090) | `85.8×` (`116.8 ms`) | `129.9×` (`77.2 ms`) | `50.9×` (`196.9 ms`) | `75.0×` (`133.6 ms`) |
| PyTorch CUDA compiled + static dec | `248.5×` (`40.3 ms`) | `328.1×` (`30.5 ms`) | `138.2×` (`72.5 ms`) | `184.2×` (`54.4 ms`) |
| `transcribe.cpp` CUDA BF16 / `Q4_K_M` | `511.3×` / `460.7×` | `696.2×` / `599.0×` | — | — |
| **RTX 5090 CUDA BF16 Graph** | **`375.9×` (`26.7 ms`)** | **`535.0×` (`18.7 ms`)** | **`190.2×` (`52.7 ms`)** | **`266.4×` (`37.6 ms`)** |
| **RTX 5090 CUDA `Q4_0` Graph** | **`551.3×` (`18.2 ms`)** | **`741.7×` (`13.5 ms`)** | **`227.5×` (`44.0 ms`)** | **`313.7×` (`31.9 ms`)** |
| **المحاذاة 8 طبقات (5090 / 9950X)** | **`2,066×` / `284×`** | **`2,075×` / `318×`** | **`1,701×` / `151×`** | **`1,854×` / `153×`** |

**ثلاثة دروس من x86 وBlackwell:**
- **القوة الكامنة في Zen 5 (وفخ SMT):** تعليمات `VDPBF16PS` و`VPDPBUSD` الأصلية بعرض 512 بت وصلت إلى **`107.2×`** على المعالج وحده — **أسرع بـ3.2×** من `transcribe.cpp` CPU `Q4_K_M`. بينما كان تشغيل 32 خيطًا مع SMT **أبطأ بـ2.5×** (`480.8 ms` مقابل `191.8 ms`).
- **رسوم CUDA Graph تهزم عبء Python:** حصر حلقة فك التشفير داخل CUDA Graph دفع بطاقة RTX 5090 إلى **`551.3×` عربية (`18.2 ms`)** و**`741.7×` إنجليزية (`13.5 ms`)**، متفوقًا على `transcribe.cpp` CUDA BF16 و`Q4_K_M` بصفر أخطاء.
- **محاذاة بسرعة `2,074×` وتشغيل هجين:** التوقف عند الطبقة الثامنة يُحاذي 10 ثوانٍ من الصوت في **`4.83 ms`** على RTX 5090 (`31.5 ms` على 9950X)، وتداخل المعالج مع البطاقة يحقق **`366.6×` عربية** و**`526.7×` إنجليزية** مستمرًا.

الوصفة الكاملة وقياسات الحرارة: [مختبر كوبو · Cohere Transcribe 2 على RTX 5090 و9950X](/lab/cohere-transcribe-2-rtx5090.html).

### ملفات GGUF محسّنة جاهزة للتشغيل (Hugging Face Hub)

حوّلنا هذه النتائج إلى ملفي GGUF جاهزين للتشغيل المباشر في `transcribe.cpp 0.6.0` و**Hex 3.7.0** على **[Abdelkareem/cohere-transcribe-2.0-nano-gguf](https://huggingface.co/Abdelkareem/cohere-transcribe-2.0-nano-gguf)**:

- **`cohere-transcribe-2.0-nano-BF16enc-Q4Kdec.gguf` (`830 MB`):** يبقي كامل المُشفِّر بـ`BF16` ويُكمِّم المُفكِّك فقط إلى `Q4_K_M`. يحقق على RTX 5090 CUDA **`18.3 ms` عربية (`547×`) / `14.0 ms` إنجليزية (`714×`)** — أسرع من ملفي `BF16` و`Q4_K_M` الرسميين.
- **`cohere-transcribe-2.0-nano-OutlierSafe-Q4_K_M.gguf` (`367 MB`):** يحمي فقط الأوزان الـ14 ذات قفزة `2,954×` بـ`BF16` والباقي `Q4_K_M`، ويحقق **`253.3 ms` (`39.6×`)** على معالج Ryzen 9 9950X وحده.

---

## 5. ما الذي ينطبق على جهازك؟

**أي حاسوب أو خادم (Linux أو macOS أو Windows — معمارية x86 أو ARM):**
- فحص `fp8_scales.safetensors` قبل التكميم لاكتشاف قفزات 2,954×.
- ربط safetensors عبر mmap مع `MADV_DONTNEED`، دمج BatchNorm1d عند التحميل، إعادة استخدام 4 مصفوفات مؤقتة، توزيع الاختزال وSwiGLU وRoPE على الأنوية، حاجز الدوران الذرّي، والمحاذاة القسرية المدمجة بـ8 طبقات.

**أي جهاز ARM64 (Apple Silicon وSnapdragon وGraviton):**
- فك ترميز BF16 عتادي عبر `vbfdotq_f32` (546.6 tok/s لـNano و310 tok/s لـ2B)، وفك 4 بت عبر `i8mm` (1,895 tok/s)، وحماية كاش L2 مع تثبيت خيوط التنفيذ على نوى الأداء (`taskset`).

**حواسيب x86 وبطاقات NVIDIA (Ryzen Zen 5 وRTX 5090):**
- التثبيت على الأنوية الفعلية (`taskset -c 0-15`) لتفادي تباطؤ SMT بـ2.5×، واستخدام `VDPBF16PS` و`VPDPBUSD`، وحصر فك التشفير داخل CUDA Graph — الوصفة الكاملة في [مختبر كوبو (RTX 5090 و9950X)](/lab/cohere-transcribe-2-rtx5090.html).

**Snapdragon X2 Elite (ASUS Zenbook A16 مع Omarchy Linux):**
- مُشفِّر FP16 على NPU (11.6 ms لـNano و59.0 ms لـ2B عند 59.0 °C) وتدفق طبقة بطبقة (52–102 MiB) — الوصفة الكاملة في [مختبر كوبو (X2 Elite)](/lab/cohere-transcribe-2-nano.html).

---

## حدود صريحة وما لم ينجح

- **التكميم الساذج إلى INT8 بمقياس واحد:** استبعدناه للاستخدام بلا خسارة بعد أن كشف `fp8_scales.safetensors` قيمًا شاذة تبلغ <span dir="ltr">2,954×</span> في طبقات <span dir="ltr">ff.down_proj</span> بين 12 و23.
- **بطء القراءة الأولى من SSD لنموذج 2B:** أول تشغيل بارد لنموذج 2B ‏(<span dir="ltr">4.1 GB</span>) قضى <span dir="ltr">6.4</span> ثانية في تحميل الصفحات من القرص، ثم استقرت التشغيلات التالية عند <strong><span dir="ltr">434.6 ms</span></strong> ‏(<span dir="ltr">23.1×</span> الزمن الحقيقي).
- **نطاق الاختبار:** تحققنا من التطابق (<span dir="ltr">64/64</span> للعربية و<span dir="ltr">42/42</span> للإنجليزية) ومن التسريع على مقاطع FLEURS مدتها <span dir="ltr">10.02</span> ثانية. في المقاطع الأطول تتدرج كلفة الاختزال وضرب المصفوفات خطيًا، أما الانتباه فوحده يتدرج تربيعيًا.

**الخلاصة:** قبل أن تكمّم نموذج كلام جديدًا، افحص مقاييس التنشيط فيه وقِس حد عرض نطاق الذاكرة. إزالة التنفيذ التسلسلي، وإيقاظ الأقفال، والنسخ المكررة في الذاكرة تعطي غالبًا تسريعًا بين **<span dir="ltr">8×</span> و<span dir="ltr">20×</span>** دون أي خسارة في الدقة.

لإعداد Snapdragon X2 Elite وقياسات الحرارة: [مختبر كوبو · Cohere Transcribe 2](/lab/cohere-transcribe-2-nano.html) · [Kobo Lab (English)](/en/lab/cohere-transcribe-2-nano.html) · [النسخة الإنجليزية من هذا المقال](/blog/snapdragon-x2-cohere-transcribe-2-lossless.html)
