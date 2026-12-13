import fs from "fs"
import path from "path"
import type { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"

// Benchmark values come from data/lab/recipes.json. The notes supply context.
type L = { ar: string; en: string }
type Tag = "end-to-end" | "kernel-only" | "physics-ceiling" | "vendor-reported" | "in-progress" | "target" | "pending-local"
type Num = { label?: L; value: number | string; unit: string; tag: Tag; receipt: string; before?: string; gain?: string; fillPct?: number }
type Step = { label: L; value: number; show?: string; tag: Tag; why: L }
type Recipe = {
  id: string; hw: string; status: "verified" | "in-progress"; title: L; subtitle: L
  cardTitle?: string; cardOpt?: L
  model: { name: string; quant: string; engines: string }
  headline: Num & { label: L }
  delta?: { before: number; beforeShow?: string; beforeLabel: L; after: number; afterShow?: string; afterLabel: L; unit: string; gain: L; kind: "verified" | "target" | "vendor" }
  mini: { label: L; value: string }[]
  compare: (Num & { ratio: number; label: L }) | null
  baseline: (Num & { label: L; gain: string }) | null
  stats: (Num & { label: L; baselineMs?: number })[]
  ceiling: { value: number; unit: string; tag: Tag; basis: string; receipt: string; markers: { label: L; value: number }[]; target?: number } | null
  progress: { unit: string; metric: L; receipt: string; steps: Step[] } | null
  thermals: { cpuPeakC?: number; gpuPeakC?: number; dspPeakC?: number; failedRunC?: number; failedNote?: L; receipt: string } | null
  parity: { kind: string; result: string; detail: L; receipt: string } | null
  caveat?: L; milestone1?: L & { receipt: string }
  rejected?: L[]; roadmap?: (L & { state: string })[]
  warnings: string[]; story?: string; storyAr?: string; storyTitle?: L
  viz?: { lanes: string[]; states: { id: string; label: L; rate: string; caption: L; segs: [number, number, number, string, string][] }[] }
  video?: { src: string; caption: L }
  board?: string; links?: string[]
  reproduce?: { cmd: string; upstream: L; experimental: L }
}
type Row = { chip: string; spec: L; result: string; source: L; ours?: boolean }
type Rig = { id: string; short: L; name: string; device: L; rows: { k: L; v: string | L }[]; note: L }
type Data = {
  tags: Record<Tag, L>; gates: { cpuC: number; dspC: number; gpuC?: number }
  rigs: Rig[]; recipes: Recipe[]; warnings: Record<string, { level: string } & L>
  vizNote: L; boardNote: L; boards: Record<string, Row[]>; links: Record<string, { href: string; label: L }>
}
const read = (): Data => JSON.parse(fs.readFileSync(path.join(process.cwd(), "data", "lab", "recipes.json"), "utf8"))

const fmt = (v: number | string) => typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 2 }) : v
const pct = (v: number, max: number) => `width:${Math.max(2, Math.min(100, (v / max) * 100)).toFixed(1)}%`

function parse(slug: string) {
  const m = /^(en\/)?lab\/([^/]+)$/.exec(slug)
  return m ? { en: Boolean(m[1]), page: m[2] } : null
}
export function isLabHub(slug: string) {
  return parse(slug)?.page === "index"
}

const Stamp = ({ tag, d, en }: { tag: Tag; d: Data; en: boolean }) =>
  <span class="lab-stamp" data-tag={tag}>{d.tags[tag][en ? "en" : "ar"]}</span>
const Status = ({ r, d, en }: { r: Recipe; d: Data; en: boolean }) =>
  r.status === "in-progress" ? <Stamp tag="in-progress" d={d} en={en} /> : null
// 14x14 brand marks: chip die (Snapdragon), Arch-style peak (Omarchy), GPU board (RTX).
const Mark = ({ k }: { k: "chip" | "omarchy" | "gpu" }) => <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.3">
  {k === "chip" && <><rect x="3" y="3" width="8" height="8" rx="1.5" /><rect x="5.5" y="5.5" width="3" height="3" fill="currentColor" stroke="none" /><path d="M5.5 1v2M8.5 1v2M5.5 11v2M8.5 11v2M1 5.5h2M1 8.5h2M11 5.5h2M11 8.5h2" /></>}
  {k === "omarchy" && <path d="M7 1.2 12.8 12.8 7 9.9 1.2 12.8Z" fill="currentColor" stroke="none" />}
  {k === "gpu" && <><rect x="1" y="3.5" width="12" height="7" rx="1.2" /><circle cx="5" cy="7" r="1.9" /><path d="M9 6h2.3M9 8h2.3M3 10.5v2" /></>}
</svg>
function HwPill({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const rig = d.rigs.find(g => g.id === r.hw)!
  const [name, extra] = rig.short[en ? "en" : "ar"].split(" · ")
  return <span class="lab-hwpill" data-hw={r.hw} dir="ltr">
    <Mark k={r.hw === "5090" ? "gpu" : "chip"} />{name} · {r.hw === "x2" && <Mark k="omarchy" />}{extra}
  </span>
}
const Receipt = ({ src, en }: { src: string; en: boolean }) =>
  <span class="lab-src" dir="ltr" title={en ? "Lab receipt" : "إيصال القياس من المختبر"}>↳ {src}</span>
const Value = ({ n, d, en }: { n: Num; d: Data; en: boolean }) =>
  <span class="lab-val" dir="ltr"><strong>{fmt(n.value)}</strong> {n.unit}{n.tag !== "end-to-end" ? <> <Stamp tag={n.tag} d={d} en={en} /></> : null}</span>

function Thermal({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const t = r.thermals
  if (!t) return null
  const rows: [string, number, number][] = []
  if (t.cpuPeakC !== undefined) rows.push(["CPU", t.cpuPeakC, d.gates.cpuC])
  if (t.gpuPeakC !== undefined) rows.push(["GPU", t.gpuPeakC, d.gates.gpuC ?? 85])
  if (t.dspPeakC !== undefined) rows.push(["DSP", t.dspPeakC, d.gates.dspC])
  return <div class="lab-thermal">
    {rows.map(([k, v, gate]) => <div class="lab-gauge" role="img" aria-label={`${k} ${v} °C / ${gate} °C`} data-hot={v > gate ? "" : undefined}>
      <span dir="ltr">{k} {v} °C <small>/ {gate} °C</small></span><i style={pct(v, gate)} />
    </div>)}
    {t.failedRunC && <p class="lab-fail"><strong>{en ? `Failed thermal gate: ${t.failedRunC} °C` : `فشل حد الحرارة: ${t.failedRunC} °C`}</strong> {t.failedNote?.[en ? "en" : "ar"]}</p>}
    <Receipt src={t.receipt} en={en} />
  </div>
}

// Scope of the published commands, separate from the measured implementation.
const tryAtHome: Record<string, L> = {
  "cohere-transcribe-2-nano": {
    en: "Inspect the spikes in Nano’s activation scales. The timed run used a private Hexagon runtime.",
    ar: "افحص القيم الشاذة في مقاييس التنشيط لنموذج Nano. استخدمتُ في القياس محرّكًا خاصًا لـ Hexagon.",
  },
  "cohere-transcribe-2-rtx5090": {
    en: "Load Nano and configure a CUDA build. The commands don’t time a transcription.",
    ar: "حمّل نموذج Nano واضبط إعدادات بناء transcribe.cpp مع CUDA. لا تقيس هذه الأوامر زمن التفريغ.",
  },
  "llama-3-2-1b": {
    en: "Measure prompt processing on the CPU with llama-bench. The faster run also used the NPU.",
    ar: "قِس سرعة معالجة المدخلات على المعالج باستخدام llama-bench. شاركت وحدة NPU في التجربة الأسرع.",
  },
  "inkling-2-mini": {
    en: "Use ngram-mod to edit Python code. The faster run also limited how many experts each draft could use.",
    ar: "استخدم ngram-mod لتعديل كود بايثون. في التجربة الأسرع حدّدتُ أيضًا عدد الخبراء لكل مسوّدة.",
  },
  "qwen4-35b-a3b": {
    en: "Run the CPU version with llama-cli. The asynchronous NPU prompt path isn’t in stock llama.cpp.",
    ar: "شغّل نسخة المعالج المركزي باستخدام llama-cli. مسار قراءة السؤال على المعالج العصبي غير متاح في النسخة الرسمية من llama.cpp.",
  },
  "qwen4-35b-a3b-rtx5090": {
    en: "Start a server with a long context and a quantized KV cache. The commands don’t enable adaptive drafting.",
    ar: "شغّل خادمًا بسياق طويل وذاكرة KV مكمّمة. لا تفعّل هذه الأوامر التوليد التخميني التكيّفي.",
  },
}

type Experiment = {
  recipe: Recipe
  model: string
  task: string
  title: string
  description: string
  note: string
  unit: string
  value: number | string
  pair?: { reference: string; test: string; before: number }
}

// The X2 Qwen receipts disagree on the CPU prompt length. Use the standalone
// generation observation, never the ratio between differently labelled runs.
const qwenX2 = (r: Recipe) => r.id === "qwen4-35b-a3b"
const promptCaution: L = {
  en: "The CPU receipt says pp256 and the CPU + NPU receipt says pp214. The prompt lengths differ, so these runs don’t establish a speedup.",
  ar: "يسجّل قياس المعالج المركزي pp256 وقياس المعالجين معًا pp214. يختلف طول السؤال، لذلك لا يصح حساب نسبة تسريع بين القياسين.",
}

function experiment(r: Recipe, en: boolean): Experiment {
  const lang = en ? "en" : "ar"
  const { headline, baseline } = r
  const latency = r.stats.find(s => s.unit === "ms" && s.baselineMs !== undefined)
  if (latency) {
    const desktop = r.hw === "5090"
    const ms = Math.round(Number(latency.value)).toLocaleString(en ? "en-US" : "ar-EG")
    return {
      recipe: r, model: "Cohere 2 Nano", task: en ? "Transcription" : "تفريغ الصوت",
      title: en ? `Ten seconds of Arabic in ${ms} ms` : `عشر ثوانٍ من الكلام في ${ms} مللي ثانية`,
      description: en ? "Cohere Transcribe 2 Nano · 10.02 s Arabic clip. End-to-end time, lower is better."
        : "نموذج كوهير نانو، مقطع عربي مدته ١٠٫٠٢ ثانية. الزمن الكلي، والأقل أفضل.",
      note: en ? "All 64 tokens matched PyTorch on this clip. That tells me the outputs agree, not how accurately either one transcribed the speaker."
        : "تطابقت الرموز الـ٦٤ كلها مع ناتج PyTorch على هذا المقطع. لكن تطابق الناتجين لا يخبرنا بمدى دقتهما في نقل كلام المتحدث.",
      value: latency.value, unit: latency.unit,
      pair: {
        before: latency.baselineMs!,
        reference: desktop ? "PyTorch CUDA · BF16" : "PyTorch BF16 · CPU",
        test: desktop ? "CUDA Graph · Q4_0" : "Hexagon HMX + BFDOT",
      },
    }
  }

  const task = en ? "Generation" : "توليد النص"
  if (qwenX2(r)) {
    const generation = r.stats.find(s => s.label.en.includes("M=1"))!
    return {
      recipe: r, model: "Qwen4 35B", task,
      title: en ? "Running a 35B model on a laptop" : "تشغيل نموذج بـ٣٥ مليار معامل على لابتوب",
      description: en ? `${r.model.name} · ${r.model.quant}. Plain M=1 generation on the Oryon CPU.`
        : `توليد النص على المعالج المركزي Oryon باستخدام ${r.model.name} بصيغة ${r.model.quant}.`,
      note: en ? "This is the speed of writing the answer. Reading the prompt is a separate measurement."
        : "هذه سرعة كتابة الإجابة. سرعة قراءة السؤال قياس منفصل.",
      value: generation.value, unit: generation.unit.split(" · ", 1)[0],
    }
  }

  const observation = { recipe: r, value: headline.value, unit: headline.unit }
  const pair = (reference: string, test: string) =>
    baseline && baseline.unit === headline.unit && headline.tag === "end-to-end"
      ? { reference, test, before: Number(baseline.value) } : undefined
  switch (r.id) {
    case "inkling-2-mini":
      return {
        ...observation, model: "Inkling 2 Mini", task,
        title: en ? "A faster Python edit, not a faster chat" : "تحرير الكود أسرع، لكن ليس الحوار",
        description: en ? "Median generation rate on a Python edit that copies part of the prompt. Higher is better."
          : "وسيط سرعة توليد النص عند تعديل كود بايثون ينسخ جزءًا من السؤال. الأعلى أفضل.",
        note: r.caveat![lang],
        pair: pair("Q4_0 · M=1", "Speculative · K=4"),
      }
    case "llama-3-2-1b":
      return {
        ...observation, model: "Llama 3.2 1B", task: en ? "Prompt processing" : "قراءة السؤال",
        title: en ? "Reading a 512-token prompt" : "قراءة سؤال بطول ٥١٢ رمزًا",
        description: en ? "Median prompt processing speed. Higher is better."
          : "وسيط سرعة قراءة السؤال. الأعلى أفضل.",
        note: en ? "The CPU run used a shorter prompt. These rates measure prompt processing, not text generation."
          : "كان السؤال أقصر في تجربة المعالج المركزي وحده. هذه سرعة قراءة السؤال فقط، وليست سرعة توليد النص.",
        pair: pair("CPU · pp256", "CPU + Hexagon HMX · pp512"),
      }
    case "qwen4-35b-a3b-rtx5090":
      return {
        ...observation, model: "Qwen4 35B", task,
        title: en ? "Generating 128 tokens on the RTX 5090" : "توليد ١٢٨ رمزًا على بطاقة RTX 5090",
        description: en ? "Plain generation, no speculative decoding. Higher is better."
          : "سرعة توليد النص دون استخدام التوليد التخميني. الأعلى أفضل.",
        note: en ? "All 64 greedy checks matched. The test machine paired the GPU with a Ryzen 9 9950X."
          : "تطابقت نتائج الاختبارات الـ٦٤. استخدمت البطاقة مع معالج Ryzen 9 9950X.",
        pair: pair("Baseline · tg128", "Optimized · tg128"),
      }
    default:
      return {
        ...observation, model: r.cardTitle ?? r.model.name, task: headline.label[lang],
        title: r.title[lang], description: r.model.engines, note: r.caveat?.[lang] ?? "",
      }
  }
}

function Measurement({ run }: { run: Experiment }) {
  const { pair, value, unit } = run
  if (!pair) return <bdi dir="ltr" class="lab-single">{fmt(value)} {unit}</bdi>
  const max = Math.max(pair.before, Number(value))
  const row = (name: string, v: number) => <div class="lab-sample">
    <div class="lab-label"><bdi dir="ltr">{name}</bdi><bdi dir="ltr">{fmt(v)} {unit}</bdi></div>
    <div class="lab-scale" aria-hidden="true"><i style={{ width: `${100 * v / max}%` }} /></div>
  </div>
  return <div class="lab-comparison">
    {row(pair.reference, pair.before)}
    {row(pair.test, Number(value))}
  </div>
}

function Panel({ run, d, en }: { run: Experiment; d: Data; en: boolean }) {
  const { recipe: r } = run
  const scope = tryAtHome[r.id]?.[en ? "en" : "ar"]
  const story = en ? r.story : r.storyAr
  return <section class="lab-panel" data-lab-panel id={r.id} aria-labelledby={`title-${r.id}`}>
    <div class="lab-static"><HwPill r={r} d={d} en={en} /></div>
    <div class="lab-eyebrow"><span><bdi dir="ltr">{run.model}</bdi> / {run.task}</span><Status r={r} d={d} en={en} /></div>
    <h2 id={`title-${r.id}`}>{run.title}</h2>
    <p class="lab-description">{run.description}</p>
    <Measurement run={run} />
    {run.note && <p>{run.note}</p>}
    {scope && <p class="lab-scope"><strong>{en ? "What you can try:" : "ما يمكنك تجربته:"}</strong> {scope}</p>}
    <div class="lab-links">
      <a href={`${en ? "/en" : ""}/lab/${r.id}.html`} class="lab-primary">
        {en ? "See the test and commands" : "القياسات والأوامر"} <span dir="ltr" aria-hidden="true">↗</span>
      </a>
      {story && r.storyTitle && <a href={story}>{en ? "Read the article" : "اقرأ المقال"} <span dir="ltr" aria-hidden="true">{en ? "→" : "←"}</span></a>}
    </div>
  </section>
}

function Hub({ d, en, allFiles }: { d: Data; en: boolean; allFiles: QuartzComponentProps["allFiles"] }) {
  const lang = en ? "en" : "ar"
  const prefix = en ? "en/" : ""
  const seriesSlug = `${prefix}local-ai`
  const series = allFiles.find(f => f.slug === seriesSlug && f.frontmatter?.publish === true && !f.frontmatter.unlisted)
  const runs = d.recipes.map(r => experiment(r, en))
  // Keep the prompt-only benchmark after the generation experiments.
  runs.sort((a, b) => Number(a.recipe.id === "llama-3-2-1b") - Number(b.recipe.id === "llama-3-2-1b"))
  const chooser = en ? "Experiment" : "التجربة"
  return <section class="lab lab-hub" aria-labelledby="lab-title">
    <div class="lab-intro lab-rule">
      <div>
        <span class="lab-eyebrow">{en ? "Local AI on Linux" : "تجارب على لينكس"}</span>
        <h1 id="lab-title">{en ? "Kobo Lab" : "مختبر كوبو"}</h1>
        <p>{en ? "What can you run on your machine? Here’s what I measured on my laptop and desktop, and what you can try yourself."
          : "ماذا يعمل على جهازك؟ هذه قياساتي على اللابتوب والكمبيوتر المكتبي، وما يمكنك تجربته بنفسك."}</p>
      </div>
      <img class="field-plate" src="/static/field/die.webp" width="550" height="346" alt=""
        loading="eager" fetchPriority="high" sizes="(max-width: 760px) min(32vw, 172px), min(36vw, 400px)" />
    </div>
    <div class="lab-machine lab-rule">
      <div class="lab-filter" role="group" aria-label={en ? "Hardware" : "الجهاز"}>
        {d.rigs.map(g => <button type="button" data-lab-filter={g.id} key={g.id}>
          <svg viewBox="0 0 28 24" width="25" height="24" aria-hidden="true">
            {g.id === "x2" ? <path d="M4 4h20v14H4zM4 18l-2 3h24l-2-3" />
              : <><path d="M2 5h24v14H2zM3 21h11" /><circle cx="9" cy="12" r="4" /><circle cx="19" cy="12" r="4" /></>}
          </svg>
          <bdi dir="ltr">{g.short[lang].split(" · ", 1)[0]}</bdi>
        </button>)}
      </div>
      {d.rigs.map(g => {
        const laptop = g.id === "x2"
        const memory = g.rows.find(row => row.k.en === (laptop ? "Memory" : "VRAM"))!.v
        const capacity = (typeof memory === "string" ? memory : memory.en).split(" ", 2).join(" ")
        const platform = (laptop ? g.short[lang] : g.device[lang]).split(" · ")[1]
        return <bdi key={g.id} data-hw={g.id} dir="ltr" class="lab-cap">{platform} · {capacity} {laptop ? "RAM" : "VRAM"}</bdi>
      })}
    </div>
    <div class="lab-book lab-rule">
      <div class="lab-chooser">
        <div class="lab-options" role="group" aria-label={chooser}>
          <div class="lab-cap">{en ? chooser : "اختر تجربة"}</div>
          {runs.map(({ recipe: r, model, task }) => <button key={r.id} type="button" data-lab-run={r.id}
            data-hw={r.hw} data-model={r.model.name} aria-controls={r.id}>
            <span><strong dir="ltr">{model}</strong><small>{task}</small></span>
            <span dir="ltr" aria-hidden="true">{en ? "→" : "←"}</span>
          </button>)}
        </div>
        <label class="lab-picker">
          <span class="lab-cap">{chooser}</span>
          <select>{runs.map(({ recipe: r, model }) => <option key={r.id} dir="ltr" value={r.id} data-hw={r.hw}>{model}</option>)}</select>
        </label>
      </div>
      <div class="lab-results" aria-live="polite">
        {runs.map(run => <Panel key={run.recipe.id} run={run} d={d} en={en} />)}
      </div>
    </div>
    <div class="lab-notes">
      <h2>{en ? "Test hardware" : "أجهزة الاختبار"}</h2>
      <div class="lab-rigs">{d.rigs.map(g => <div class="lab-hw" data-hw={g.id} key={g.id}>
        <h3><bdi>{g.name}</bdi></h3>
        <p class="lab-sub"><bdi>{g.device[lang]}</bdi></p>
        <dl>{g.rows.map(row => <div key={row.k.en}><dt>{row.k[lang]}</dt><dd><bdi>{typeof row.v === "string" ? row.v : row.v[lang]}</bdi></dd></div>)}</dl>
        <p class="lab-sub">{g.note[lang]}</p>
        <div class="callout lab-safety" data-callout="warning"><p>
          <strong>{en ? "Safety first." : "السلامة أولًا."}</strong>{" "}
          {g.id === "x2" ? `${d.warnings.thermal[lang]} ${d.warnings.memory[lang]} ${d.warnings.disclaimer[lang]}` : d.warnings.vram[lang]}
        </p></div>
      </div>)}</div>
      <p class="lab-sub">{en ? "Read the warnings in each recipe before running its commands." : "اقرأ التحذيرات في كل وصفة قبل تنفيذ الأوامر."}</p>
      <h2>{en ? "Further reading and data" : "مقالات وبيانات"}</h2>
      {series && <p>{en ? "Related series: " : "سلسلة المقالات: "}<a href={`/${seriesSlug}.html`}>{series.frontmatter?.title}</a></p>}
      <p><a href="/blog/snapdragon-x2-npu-hybrid-llm.html">{en ? "How Inkling runs on Snapdragon X2 Elite" : "كيف يعمل Inkling على Snapdragon X2 Elite (بالإنجليزية)"}</a></p>
      <p>{en ? "Recipes for AI agents: " : "الوصفات لوكلاء الذكاء الاصطناعي: "}<bdi dir="ltr"><a href="/static/lab-llms.txt">llms.txt</a> · <a href="/static/lab-recipes.json">recipes.json</a></bdi></p>
    </div>
  </section>
}

// "How we got here": every step renders with its final bar and its explanation,
// so the chart is complete without JavaScript. The script adds Play / Step.
function Progress({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const p = r.progress
  if (!p) return null
  const lang = en ? "en" : "ar"
  const max = Math.max(...p.steps.map(s => s.value))
  const first = p.steps[0].value
  const mixedPrompts = qwenX2(r) || r.id === "llama-3-2-1b"
  return <figure class="lab-prog" data-lab-prog>
    <figcaption><strong>{en ? "How we got here" : "كيف وصلنا"}</strong> <span class="lab-sub">{qwenX2(r) ? (en ? "Prompt processing" : "قراءة السؤال") : p.metric[lang]} · <span dir="ltr">{p.unit}</span></span></figcaption>
    <div class="lab-prog-ctl" hidden>
      <button type="button" class="lab-btn" data-prog="play">{en ? "Play steps" : "عرض الخطوات"}</button>
      <button type="button" class="lab-btn" data-prog="step">{en ? "Step →" : "الخطوة التالية ←"}</button>
    </div>
    <ol>{p.steps.map((s, i) => <li key={i} data-tag={s.tag}>
      <button type="button" data-step={i} data-w={pct(s.value, max)} aria-pressed={i === p.steps.length - 1}>
        <span class="lab-prog-n" dir="ltr">{i + 1}</span>
        <span class="lab-prog-l">{s.label[lang]}{mixedPrompts && i === 0 && " · pp256"}{qwenX2(r) && i > 0 && " · pp214"}{s.tag !== "end-to-end" && <Stamp tag={s.tag} d={d} en={en} />}</span>
        <span class="lab-bar"><i style={pct(s.value, max)} /></span>
        <span class="lab-prog-v" dir="ltr">{s.show ?? fmt(s.value)}{i > 0 && !mixedPrompts && !s.show && r.status === "verified" ? <small> {(s.value / first).toFixed(2)}×</small> : null}</span>
      </button>
      <p class="lab-why">{qwenX2(r) && i === p.steps.length - 1
        ? (en ? "Opening the ring early removed a 26 ms wake delay. Non-blocking submissions let Oryon and Hexagon work concurrently."
          : "أزال فتح الحلقة مبكرًا تأخير الاستيقاظ البالغ 26 مللي ثانية. سمح الإرسال غير الحاجز لـ Oryon وHexagon بالعمل بالتوازي.")
        : s.why[lang]}</p>
    </li>)}</ol>
    <p class="lab-why-out" aria-live="polite" hidden />
    <Receipt src={p.receipt} en={en} />
  </figure>
}

// Architecture micro-diagram: engine lanes before and after. Without JavaScript
// both states render stacked; the script turns them into a toggle.
function Viz({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const v = r.viz
  if (!v) return null
  const lang = en ? "en" : "ar"
  return <figure class="lab-viz" data-lab-viz>
    <figcaption><strong>{en ? "Inside the silicon" : "داخل الشريحة"}</strong></figcaption>
    <div class="lab-prog-ctl" role="group" aria-label={en ? "Compare configurations" : "قارن الإعدادات"} hidden>{v.states.map((s, i) =>
      <button type="button" class="lab-btn" data-viz={s.id} aria-pressed={i === v.states.length - 1} key={s.id}>{s.label[lang]}</button>)}</div>
    {v.states.map(s => <div class="lab-viz-s" data-s={s.id} key={s.id}>
      <p><strong>{s.label[lang]}</strong> <span class="lab-val" dir="ltr">{qwenX2(r) && s.id === "before" && r.baseline
        ? `${fmt(r.baseline.value)} ${r.baseline.unit} pp256` : s.rate}</span></p>
      <div class="lab-lanes" dir="ltr">{v.lanes.map((lane, li) => <div key={lane}>
        <span>{lane}</span>
        <b>{s.segs.filter(g => g[0] === li).map(([, x, w, k, t]) =>
          <i data-k={k} title={t} style={`left:${x}%;width:${w}%;animation-delay:${(x / 100).toFixed(2)}s`}>{t}</i>)}</b>
      </div>)}</div>
      <p class="lab-sub">{s.caption[lang]}</p>
    </div>)}
    <p class="lab-sub">{d.vizNote[lang]}</p>
  </figure>
}

function agentPrompt(r: Recipe, d: Data): string {
  const rig = d.rigs.find(g => g.id === r.hw)
  const run = experiment(r, true)
  const lines = [
    `# Kobo Lab Deploy Recipe: ${r.model.name} on ${rig ? rig.name : r.hw}`,
    `- Source: https://kareemai.com/en/lab/${r.id}.html`,
    `- Quant / Footprint: ${r.model.quant}`,
    `- Engines: ${r.model.engines}`,
    `- Verified Result: ${run.task} · ${fmt(run.value)} ${run.unit} (${run.description})`,
  ]
  if (run.pair) lines.push(`- Reference: ${run.pair.reference} ${fmt(run.pair.before)} ${run.unit}; tested: ${run.pair.test}`)
  if (qwenX2(r)) lines.push(`- Prompt processing: ${promptCaution.en}`)
  if (r.parity) lines.push(`- Parity: ${r.parity.result} (${r.parity.detail.en})`)
  if (r.thermals) {
    const t = [r.thermals.gpuPeakC && `GPU ${r.thermals.gpuPeakC}C`, r.thermals.cpuPeakC && `CPU ${r.thermals.cpuPeakC}C`, r.thermals.dspPeakC && `DSP ${r.thermals.dspPeakC}C`].filter(Boolean).join(", ")
    if (t) lines.push(`- Thermals: ${t}`)
  }
  if (r.caveat) lines.push(`- Caveat: ${r.caveat.en}`)
  if (r.reproduce?.cmd) {
    lines.push("", "## Public setup", r.reproduce.experimental.en)
    for (const w of r.warnings) lines.push(`- ${d.warnings[w].en}`)
    lines.push("", "```bash", r.reproduce.cmd, "```")
  }
  lines.push("", "Full machine-readable index: https://kareemai.com/static/lab-llms.txt")
  return lines.join("\n")
}

// The article's hands-on example can differ from the server setup below it.
// Use the actual translated heading ID, including when a paragraph precedes the code.
function commandHeading(file: QuartzComponentProps["fileData"]) {
  let heading: string | undefined
  for (const node of file.htmlAst?.children ?? []) {
    if (node.type !== "element") continue
    if (node.tagName === "h2" && typeof node.properties.id === "string") heading = node.properties.id
    if (node.tagName === "pre" || (node.tagName === "figure" && node.children.some(n => n.type === "element" && n.tagName === "pre"))) return heading
  }
}

// Resource limits must be visible before the first runnable example.
const resourceLimit = (d: Data, key: string) => d.warnings[key].level === "danger" || key === "vram"

function RecipeTop({ r, d, en, commands }: { r: Recipe; d: Data; en: boolean; commands?: string }) {
  const lang = en ? "en" : "ar"
  const b = r.baseline
  const scope = tryAtHome[r.id]
  const run = experiment(r, en)
  const parityText = r.parity
    ? (r.parity.detail[lang].startsWith(r.parity.result) ? r.parity.detail[lang].slice(r.parity.result.length).trim() : r.parity.detail[lang])
    : ""
  return <section class="lab lab-receipt" aria-label={en ? "Lab result" : "نتيجة المختبر"}>
    <header>
      <a href={`${en ? "/en" : ""}/lab/index.html#${r.id}`}>{en ? "← Kobo Lab" : "مختبر كوبو ←"}</a>
      <HwPill r={r} d={d} en={en} /><Status r={r} d={d} en={en} />
    </header>
    <div class="lab-hero">
      <div class="lab-eyebrow">{run.task}</div>
      <p class="lab-measure">{run.description}</p>
      <Measurement run={run} />
      {r.caveat ? <p>{r.caveat[lang]}</p> : run.note && <p>{run.note}</p>}
      {qwenX2(r) && <p class="lab-limit">{promptCaution[lang]}</p>}
    </div>
    {r.reproduce && <div class="lab-try">
      {scope && <p><strong>{en ? "Try it yourself:" : "جرّب بنفسك:"}</strong> {scope[lang]}</p>}
      {r.warnings.map(w => resourceLimit(d, w) && <p key={w} class="lab-limit">{d.warnings[w][lang]}</p>)}
      <div class="lab-actions">
        <a href={commands ? `#${commands}` : "#lab-steps"}>{en ? "Public commands ↓" : "الأوامر المتاحة ↓"}</a>
        {r.warnings.some(w => !resourceLimit(d, w)) && <a href="#lab-steps">{en ? "More precautions ↓" : "بقية التحذيرات ↓"}</a>}
      </div>
    </div>}
    <details>
      <summary>{en ? "Measurements, parity and heat" : "القياسات والتطابق والحرارة"}</summary>
      <p dir="ltr">{r.model.quant} · {r.model.engines}</p>
      <Receipt src={r.headline.receipt} en={en} />
      {b && b.receipt !== r.headline.receipt && <Receipt src={b.receipt} en={en} />}
      <dl class="lab-stats">
        <div><dt>{r.headline.label[lang]}</dt><dd><Value n={r.headline} d={d} en={en} /></dd></div>
        {b && <div><dt>{b.label[lang]}</dt><dd><Value n={b} d={d} en={en} /></dd></div>}
        {r.stats.map(s => <div key={s.label.en}>
        <dt>{s.label[lang]}</dt>
        <dd>
          <bdi dir="ltr">
            {s.baselineMs !== undefined ? <span class="lab-before">{fmt(s.baselineMs)} ms → </span>
              : s.before && <span class="lab-before">{s.before} → </span>}
            <Value n={s} d={d} en={en} />
            {s.gain && <span class="lab-gain">{s.gain}</span>}
          </bdi>
          {s.fillPct !== undefined && <span class="lab-ba-track" aria-hidden="true">
            <span style={`width:${Math.max(4, Math.min(100, s.fillPct))}%`} />
          </span>}
        </dd>
      </div>)}</dl>
      {r.parity
        ? <p><strong dir="ltr">{r.parity.result}</strong> {parityText}</p>
        : <p><Stamp tag="pending-local" d={d} en={en} /> {en ? "Parity and thermals will be checked on the first local run." : "التطابق والحرارة سيُفحصان في أول تشغيل محلي."}</p>}
      <Thermal r={r} d={d} en={en} />
    </details>
    {(r.progress || r.viz) && <details>
      <summary>{en ? "Measurements at each step" : "القياسات في كل خطوة"}</summary>
      <Progress r={r} d={d} en={en} />
      <Viz r={r} d={d} en={en} />
    </details>}
    {r.video && <figure class="lab-hero-video">
      <video loop muted playsinline controls preload="metadata" aria-describedby="lab-video-caption">
        <source src={r.video.src} type="video/mp4" />
      </video>
      <figcaption id="lab-video-caption">{r.video.caption[lang]}</figcaption>
    </figure>}
    {r.roadmap && <ol class="lab-road">{r.roadmap.map(m => <li data-state={m.state} key={m.en}>{m[lang]}</li>)}</ol>}
    {r.story && <a class="lab-study" href={en ? r.story : r.storyAr ?? r.story}>{r.storyTitle
      ? (en ? `Read the study: ${r.storyTitle.en} →` : `اقرأ تفاصيل التجربة: ${r.storyTitle.ar}${r.storyAr ? "" : " (بالإنجليزية)"} ←`)
      : en ? "Read the Dec 3 baseline study: Inkling 2 Mini on Snapdragon X2 Elite →" : "اقرأ تجربة Inkling 2 Mini على Snapdragon X2 Elite في 3 ديسمبر (بالإنجليزية) ←"}</a>}
  </section>
}

function RecipeEnd({ r, d, en, text }: { r: Recipe; d: Data; en: boolean; text?: string }) {
  const lang = en ? "en" : "ar"
  const others = d.recipes.filter(x => x.id !== r.id)
  const rp = r.reproduce
  const board = r.board ? d.boards[r.board] : null
  const precautions = r.warnings.filter(w => !resourceLimit(d, w))
  return <section class="lab lab-steps" aria-label={en ? "Setup and references" : "الإعداد والمراجع"}>
    <h2 id="lab-steps">{en ? "Linux setup" : "الإعداد على لينكس"}</h2>
    {precautions.length > 0 && <ul class="lab-limit">{precautions.map(w => <li key={w}>{d.warnings[w][lang]}</li>)}</ul>}
    {rp && <>
      <p>{rp.experimental[lang]}</p>
      {!text?.includes(rp.cmd) && <div class="codebox" dir="ltr">
        <div class="codebox-bar"><span>bash</span><button type="button" class="copy" data-copy>{en ? "Copy" : "نسخ"}</button></div>
        <pre tabindex={0}><code>{rp.cmd}</code></pre>
      </div>}
      <div class="lab-agent-bar">
        <button type="button" class="lab-agent-btn" aria-live="polite" data-copy-agent={agentPrompt(r, d)} data-copied={en ? "Copied for Agent ✓" : "تم النسخ للوكيل ✓"}>
          {en ? "Copy for AI Agent" : "نسخ للوكيل الذكي"}
        </button>
        <span class="lab-agent-links" dir="ltr">
          <a href="/static/lab-llms.txt">llms.txt</a>
          <a href="/static/lab-recipes.json">recipes.json</a>
        </span>
      </div>
      <p>{rp.upstream[lang]}</p>
    </>}
    {r.rejected && <><h2>{en ? "What didn’t work" : "ما لم ينجح"}</h2><ul>{r.rejected.map(x => <li key={x.en}>{x[lang]}</li>)}</ul></>}
    {board && <>
      <h2>{en ? "Cross-chip reference board" : "لوحة مرجعية عبر الشرائح"}</h2>
      <div class="callout" data-callout="note"><p>{d.boardNote[lang]}</p></div>
      <div class="lab-lb" tabindex={0} role="region" aria-label={en ? "Chip comparison" : "مقارنة الشرائح"}><table>
        <thead><tr><th>{en ? "Chip" : "الشريحة"}</th><th>{en ? "Setup" : "الإعداد"}</th><th>{en ? "Result" : "النتيجة"}</th><th>{en ? "Source" : "المصدر"}</th></tr></thead>
        <tbody>{board.map(x => <tr data-ours={x.ours ? "" : undefined} key={x.chip}>
          <td dir="ltr">{x.chip}</td><td>{x.spec[lang]}</td><td dir="ltr">{x.result}</td><td>{x.source[lang]}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
    {r.links && <><h2>{en ? "Links and credits" : "روابط وشكر"}</h2>
      <ul>{r.links.map(k => <li key={k}><a href={d.links[k].href} rel="noopener">{d.links[k].label[lang]}</a></li>)}</ul></>}
    <h2>{en ? "More from Kobo Lab" : "المزيد من مختبر كوبو"}</h2>
    <ul>{others.map(x => <li key={x.id}><a href={`${en ? "/en" : ""}/lab/${x.id}.html`}>{x.title[lang]}</a></li>)}</ul>
  </section>
}

export const LabGallery: QuartzComponent = ({ fileData, allFiles }) => {
  const p = parse(String(fileData.slug))
  if (!p) return null
  const d = read()
  if (p.page === "index") return <Hub d={d} en={p.en} allFiles={allFiles} />
  const r = d.recipes.find(x => x.id === p.page)
  return r ? <RecipeEnd r={r} d={d} en={p.en} text={fileData.text} /> : null
}

export default (() => {
  const Lab: QuartzComponent = ({ fileData }) => {
    const p = parse(String(fileData.slug))
    if (!p || p.page === "index") return null
    const d = read()
    const r = d.recipes.find(x => x.id === p.page)
    return r ? <RecipeTop r={r} d={d} en={p.en} commands={commandHeading(fileData)} /> : null
  }
  Lab.afterDOMLoaded = `if (document.querySelector(".lab")) import("./quartz/components/scripts/lab.inline.ts")`
  return Lab
}) satisfies QuartzComponentConstructor
