import fs from "fs"
import path from "path"
import type { QuartzComponent, QuartzComponentConstructor } from "./types"
// @ts-ignore Quartz bundles .inline.ts files as browser scripts.
import script from "./scripts/lab.inline"

// Kobo Lab. Every number comes from data/lab/recipes.json;
// the Arabic and English notes carry prose only.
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
  stats: (Num & { label: L })[]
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
const name = (en: boolean) => en ? "Kobo Lab" : "مختبر كوبو"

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
const HwPill = ({ r }: { r: Recipe; d: Data; en: boolean }) =>
  <span class="lab-hwpill" data-hw={r.hw} dir="ltr">{r.hw === "5090"
    ? <><Mark k="gpu" />RTX 5090 · 32 GB</>
    : <><Mark k="chip" />Snapdragon X2 Elite · <Mark k="omarchy" />Omarchy</>}</span>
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

// Recipe card: clean header, one crisp Before -> After metric row, 2-column secondary stats.
function Card({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const lang = en ? "en" : "ar"
  const href = `${en ? "/en" : ""}/lab/${r.id}.html`
  return <article class="lab-card" data-hw={r.hw}>
    <div class="lab-card-top">
      <h2 dir="auto"><a href={href}>{r.cardTitle ?? r.title[lang]}</a></h2>
      <div class="lab-chips"><HwPill r={r} d={d} en={en} /><Status r={r} d={d} en={en} /></div>
    </div>
    <p class="lab-sub">{r.cardOpt ? r.cardOpt[lang] : r.subtitle[lang]}</p>
    <div class="lab-hero">
      {r.delta ? <>
        <div class="lab-ba-head" dir="ltr">
          <span class="lab-before">{r.delta.beforeShow ?? fmt(r.delta.before)}</span>
          <span class="lab-arr" aria-hidden="true">→</span>
          <strong class="lab-after">{r.delta.afterShow ?? fmt(r.delta.after)}</strong>
          <span class="lab-unit">{r.delta.unit}</span>
          <span class="lab-gain" data-kind={r.delta.kind} dir="auto">{r.delta.gain[lang]}</span>
        </div>
        <div class="lab-card-bars" dir="ltr" aria-hidden="true">
          <span class="lab-card-before-bar" style={pct(r.delta.before, Math.max(r.delta.before, r.delta.after))} />
          <span class="lab-card-after-bar" style={pct(r.delta.after, Math.max(r.delta.before, r.delta.after))} />
        </div>
        <small>{r.headline.label[lang]}{r.headline.tag !== "end-to-end" ? <> · <Stamp tag={r.headline.tag} d={d} en={en} /></> : null}</small>
      </> : <>
        <span class="lab-val" dir="ltr"><strong>{fmt(r.headline.value)}</strong> {r.headline.unit}</span>
        <small>{r.headline.label[lang]}</small>
      </>}
    </div>
    <dl class="lab-mini">{r.mini.slice(0, 2).map(m => <div key={m.label.en}><dt>{m.label[lang]}</dt><dd dir="ltr">{m.value}</dd></div>)}</dl>
  </article>
}

function Hero({ en }: { d: Data; en: boolean }) {
  return <section class="lab-intro" aria-label={name(en)}>
    <p class="lab-eyebrow">{name(en)} · <span dir="ltr"><Mark k="omarchy" /> Omarchy Linux</span></p>
    <p class="lab-lead">{en
      ? "Pushing Snapdragon ARM & RTX 5090 to their silicon limits on Omarchy Linux."
      : "ندفع Snapdragon ARM وRTX 5090 لأقصى حدودهما على Omarchy Linux."}</p>
  </section>
}

function Hub({ d, en }: { d: Data; en: boolean }) {
  const lang = en ? "en" : "ar"
  const filters: [string, string][] = [["all", en ? "All" : "الكل"], ...d.rigs.map(g => [g.id, g.short[lang]] as [string, string])]
  return <section class="lab" aria-label={en ? "Kobo Lab recipes" : "وصفات مختبر كوبو"}>
    <div class="lab-filter" role="group" aria-label={en ? "Filter by hardware" : "تصفية حسب العتاد"}>
      {filters.map(([id, label]) => <button type="button" class="lab-btn" data-lab-filter={id} aria-pressed={id === "all"} key={id} dir="auto">{label}</button>)}
      <span class="lab-agent-links" dir="ltr">
        <a href="/static/lab-llms.txt" class="lab-agent-pill" title="Machine-readable deploy recipes for AI agents">llms.txt</a>
        <a href="/static/lab-recipes.json" class="lab-agent-pill" title="Structured JSON deploy recipes for AI agents">recipes.json</a>
      </span>
    </div>
    <div class="lab-grid">{d.recipes.map(r => <Card r={r} d={d} en={en} key={r.id} />)}</div>
    <h2>{en ? "The machines" : "الأجهزة"}</h2>
    <div class="lab-rigs">{d.rigs.map(g => <div class="lab-hw" data-hw={g.id} key={g.id}>
      <div class="lab-hw-head">
        <span class="lab-hwpill" data-hw={g.id} dir="ltr">{g.id === "5090" ? <><Mark k="gpu" />Blackwell · CUDA</> : <><Mark k="chip" />Snapdragon · ARM64</>}</span>
        <h3 dir="ltr">{g.name}</h3>
      </div>
      <p class="lab-sub" dir="ltr">{g.device[lang]}</p>
      <dl>{g.rows.map(row => <div key={row.k.en}><dt>{row.k[lang]}</dt><dd dir={typeof row.v === "string" ? "ltr" : "auto"}>{typeof row.v === "string" ? row.v : row.v[lang]}</dd></div>)}</dl>
      <p class="lab-sub">{g.note[lang]}</p>
    </div>)}</div>
    <div class="callout lab-safety" data-callout="warning"><p><strong>{en ? "Safety first." : "السلامة أولًا."}</strong> {d.warnings.thermal[lang]} {d.warnings.memory[lang]} {d.warnings.disclaimer[lang]}</p></div>
    <p class="lab-sub">{en ? "Every recipe lists its own warnings before the reproduce commands." : "كل وصفة تعرض تحذيراتها قبل أوامر إعادة التجربة."} <a href="/blog/snapdragon-x2-npu-hybrid-llm.html">{en ? "Read the Dec 3 deep-dive →" : "اقرأ المقال التفصيلي (3 ديسمبر، بالإنجليزية) ←"}</a></p>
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
  return <figure class="lab-prog" data-lab-prog>
    <figcaption><strong>{en ? "How we got here" : "كيف وصلنا"}</strong> <span class="lab-sub">{p.metric[lang]} · <span dir="ltr">{p.unit}</span></span></figcaption>
    <div class="lab-prog-ctl" hidden>
      <button type="button" class="lab-btn" data-prog="play">{en ? "▶ Play" : "▶ تشغيل"}</button>
      <button type="button" class="lab-btn" data-prog="step">{en ? "Step →" : "الخطوة التالية ←"}</button>
    </div>
    <ol>{p.steps.map((s, i) => <li key={i} data-tag={s.tag}>
      <button type="button" data-step={i} data-w={pct(s.value, max)} aria-pressed={i === p.steps.length - 1}>
        <span class="lab-prog-n" dir="ltr">{i + 1}</span>
        <span class="lab-prog-l">{s.label[lang]}</span>
        <span class="lab-bar"><i style={pct(s.value, max)} /></span>
        <span class="lab-prog-v" dir="ltr">{s.show ?? fmt(s.value)}{i > 0 && !s.show && r.status === "verified" ? <small> {(s.value / first).toFixed(2)}×</small> : null}</span>
      </button>
      <p class="lab-why"><Stamp tag={s.tag} d={d} en={en} /> {s.why[lang]}</p>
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
    <div class="lab-filter" role="group" hidden>{v.states.map((s, i) =>
      <button type="button" class="lab-btn" data-viz={s.id} aria-pressed={i === v.states.length - 1} key={s.id}>{s.label[lang]}</button>)}</div>
    {v.states.map(s => <div class="lab-viz-s" data-s={s.id} key={s.id}>
      <p><strong>{s.label[lang]}</strong> <span class="lab-val" dir="ltr">{s.rate}</span></p>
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
  const b = r.baseline
  const lines = [
    `# Kobo Lab Deploy Recipe: ${r.model.name} on ${rig ? rig.name : r.hw}`,
    `- Source: https://kareemai.com/en/lab/${r.id}.html`,
    `- Quant / Footprint: ${r.model.quant}`,
    `- Engines: ${r.model.engines}`,
    `- Verified Result: ${b ? `${fmt(b.value)} -> ` : ""}${fmt(r.headline.value)} ${r.headline.unit} (${r.headline.label.en}${b ? `, ${b.gain}` : ""})`,
  ]
  if (r.parity) lines.push(`- Parity: ${r.parity.result} (${r.parity.detail.en})`)
  if (r.thermals) {
    const t = [r.thermals.gpuPeakC && `GPU ${r.thermals.gpuPeakC}C`, r.thermals.cpuPeakC && `CPU ${r.thermals.cpuPeakC}C`, r.thermals.dspPeakC && `DSP ${r.thermals.dspPeakC}C`].filter(Boolean).join(", ")
    if (t) lines.push(`- Thermals: ${t}`)
  }
  if (r.reproduce?.cmd) lines.push("", "```bash", r.reproduce.cmd, "```")
  lines.push("", "Full machine-readable index: https://kareemai.com/static/lab-llms.txt")
  return lines.join("\n")
}

function RecipeTop({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const lang = en ? "en" : "ar"
  const b = r.baseline
  const spotlights = r.stats.slice(0, 3)
  const ledger = r.stats.slice(3)
  const parityText = r.parity
    ? (r.parity.detail[lang].startsWith(r.parity.result) ? r.parity.detail[lang].slice(r.parity.result.length).trim() : r.parity.detail[lang])
    : ""
  return <div class="lab">
    <a class="art-back" href={(en ? "/en" : "") + "/lab/index.html"}>{en ? "← Kobo Lab" : "مختبر كوبو ←"}</a>
    {r.video && <figure class="lab-hero-video" data-hw={r.hw}>
      <video autoplay loop muted playsinline controls>
        <source src={r.video.src} type="video/mp4" />
      </video>
      <figcaption>{r.video.caption[lang]}</figcaption>
    </figure>}
    <section class="lab-receipt" data-hw={r.hw} aria-label={en ? "Receipt" : "إيصال القياس"}>
      <header><div class="lab-chips"><HwPill r={r} d={d} en={en} /><Status r={r} d={d} en={en} /></div><span class="lab-sub" dir="ltr">{r.model.quant}</span></header>
      <div class="lab-hero">
        <div class="lab-ba-head" dir="ltr">
          {b && <><span class="lab-before">{fmt(b.value)}</span><span class="lab-arr" aria-hidden="true">→</span></>}
          <strong class="lab-after">{fmt(r.headline.value)}</strong>
          <span class="lab-unit">{r.headline.unit}</span>
          {b && <span class="lab-gain" data-kind={r.status === "verified" ? "verified" : "target"}>{b.gain}</span>}
        </div>
        <small>{r.headline.label[lang]}{b ? <> · {b.label[lang]}</> : null}</small>
      </div>
      {spotlights.length > 0 && <dl class="lab-kpi-strip">{spotlights.map(s => <div key={s.label.en}>
        <dt>{s.label[lang]}</dt>
        <dd><Value n={s} d={d} en={en} /></dd>
        {s.gain && <span class="lab-kpi-gain" dir="ltr">{s.gain}</span>}
      </div>)}</dl>}
      {ledger.length > 0 && <div class="lab-ba-bars">{ledger.map(s => <div class="lab-ba-row" key={s.label.en}>
        <div class="lab-ba-meta">
          <span class="lab-ba-label">{s.label[lang]}</span>
          <span class="lab-ba-nums" dir="ltr">
            {s.before && <><span class="lab-before">{s.before}</span><span class="lab-arr">→</span></>}
            <Value n={s} d={d} en={en} />
            {s.gain && <span class="lab-gain" data-kind="verified">{s.gain}</span>}
          </span>
        </div>
        {s.fillPct !== undefined && <div class="lab-ba-track" dir="ltr">
          <span class="lab-ba-fill" style={`width:${Math.max(4, Math.min(100, s.fillPct))}%`} />
        </div>}
      </div>)}</div>}
      {r.parity
        ? <p class="lab-parity"><strong dir="ltr">{r.parity.result}</strong> {parityText}</p>
        : <p class="lab-parity"><Stamp tag="pending-local" d={d} en={en} /> {en ? "Parity and thermals will be checked on the first local run." : "التطابق والحرارة سيُفحصان في أول تشغيل محلي."}</p>}
      <Thermal r={r} d={d} en={en} />
      <div class="lab-agent-bar">
        <button type="button" class="lab-agent-btn" data-copy-agent={agentPrompt(r, d)} data-copied={en ? "Copied for Agent ✓" : "تم النسخ للوكيل ✓"}>
          {en ? "Copy for AI Agent" : "نسخ للوكيل الذكي"}
        </button>
        <span class="lab-agent-links" dir="ltr">
          <a href="/static/lab-llms.txt" class="lab-agent-pill">llms.txt</a>
          <a href="/static/lab-recipes.json" class="lab-agent-pill">recipes.json</a>
        </span>
      </div>
    </section>
    {r.caveat && <div class="callout" data-callout="warning"><p>{r.caveat[lang]}</p></div>}
    <Viz r={r} d={d} en={en} />
    <Progress r={r} d={d} en={en} />
    {r.roadmap && <ol class="lab-road">{r.roadmap.map(m => <li data-state={m.state} key={m.en}>{m[lang]}</li>)}</ol>}
  </div>
}

function RecipeEnd({ r, d, en }: { r: Recipe; d: Data; en: boolean }) {
  const lang = en ? "en" : "ar"
  const others = d.recipes.filter(x => x.id !== r.id)
  const rp = r.reproduce
  const board = r.board ? d.boards[r.board] : null
  return <section class="lab" aria-label={en ? "Reproduce" : "أعِد التجربة"}>
    {r.rejected && <><h2>{en ? "Tried and lost" : "جرّبناه ولم ينجح"}</h2><ul>{r.rejected.map(x => <li key={x.en}>{x[lang]}</li>)}</ul></>}
    <h2>{en ? "Safety warnings" : "تحذيرات السلامة"}</h2>
    {r.warnings.map(w => <div class="callout" data-callout={d.warnings[w].level} key={w}><p>{d.warnings[w][lang]}</p></div>)}
    {rp && <>
      <h2>{en ? "Reproduce on Omarchy Linux" : "أعِد التجربة على Omarchy Linux"} <span class="lab-sub" dir="ltr">(llama.cpp + omarchy-local-ai)</span></h2>
      <div class="codebox" dir="ltr"><div class="codebox-bar"><span>bash</span><button type="button" class="copy" data-copy>{en ? "Copy" : "نسخ"}</button></div><pre><code>{rp.cmd}</code></pre></div>
      <ul><li>{rp.upstream[lang]}</li><li>{rp.experimental[lang]}</li></ul>
    </>}
    {board && <>
      <h2>{en ? "Cross-chip reference board" : "لوحة مرجعية عبر الشرائح"}</h2>
      <div class="callout" data-callout="note"><p>{d.boardNote[lang]}</p></div>
      <div class="lab-lb"><table>
        <thead><tr><th>{en ? "Chip" : "الشريحة"}</th><th>{en ? "Setup" : "الإعداد"}</th><th>{en ? "Result" : "النتيجة"}</th><th>{en ? "Source" : "المصدر"}</th></tr></thead>
        <tbody>{board.map(x => <tr data-ours={x.ours ? "" : undefined} key={x.chip}>
          <td dir="ltr">{x.chip}</td><td>{x.spec[lang]}</td><td dir="ltr">{x.result}</td><td>{x.source[lang]}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
    {r.links && <><h2>{en ? "Links and credits" : "روابط وشكر"}</h2>
      <ul>{r.links.map(k => <li key={k}><a href={d.links[k].href} rel="noopener">{d.links[k].label[lang]}</a></li>)}</ul></>}
    {r.story && <p><a href={en ? r.story : r.storyAr ?? r.story}>{r.storyTitle
      ? (en ? `Read the deep-dive: ${r.storyTitle.en} →` : `اقرأ المقال التفصيلي: ${r.storyTitle.ar} ←`)
      : en ? "Read the Dec 3 deep-dive: Inkling 2 Mini on Snapdragon X2 Elite →" : "اقرأ المقال التفصيلي (3 ديسمبر، بالإنجليزية): Inkling 2 Mini على Snapdragon X2 Elite ←"}</a></p>}
    <h2>{en ? "More from Kobo Lab" : "المزيد من مختبر كوبو"}</h2>
    <ul>{others.map(x => <li key={x.id}><a href={`${en ? "/en" : ""}/lab/${x.id}.html`}>{x.title[lang]}</a></li>)}</ul>
  </section>
}

export const LabGallery: QuartzComponent = ({ fileData }) => {
  const p = parse(String(fileData.slug))
  if (!p) return null
  const d = read()
  if (p.page === "index") return <Hub d={d} en={p.en} />
  const r = d.recipes.find(x => x.id === p.page)
  return r ? <RecipeEnd r={r} d={d} en={p.en} /> : null
}

export default (() => {
  const Lab: QuartzComponent = ({ fileData }) => {
    const p = parse(String(fileData.slug))
    if (!p) return null
    const d = read()
    if (p.page === "index") return <Hero d={d} en={p.en} />
    const r = d.recipes.find(x => x.id === p.page)
    return r ? <RecipeTop r={r} d={d} en={p.en} /> : null
  }
  Lab.afterDOMLoaded = script
  return Lab
}) satisfies QuartzComponentConstructor
