import type { QuartzPluginData } from "../plugins/vfile"

const cohere = "blog/snapdragon-x2-cohere-transcribe-2-lossless"

// Only pair actual translations, never an unrelated landing page.
export function translations(slug: string): [string, string] | undefined {
  if (slug === cohere || slug === `${cohere}-ar`) return [`${cohere}-ar`, cohere]
  const ar = slug.replace(/^en\//, "")
  if (/^(index|about|publish|local-ai|(?:lab|digital-art)\/.+)$/.test(ar)) return [ar, `en/${ar}`]
}

export const pageURL = (slug: string) => slug === "index" ? "/" : `/${slug}.html`
const isEnglish = (file: QuartzPluginData) => String(file.frontmatter?.lang).startsWith("en")
const listed = (file: QuartzPluginData) => file.frontmatter?.publish === true && !file.frontmatter.unlisted && !file.frontmatter.draft
const step = (file: QuartzPluginData) => Number(file.frontmatter?.seriesStep ?? Infinity)
const isLab = (file: QuartzPluginData) => file.frontmatter?.section === "lab"

interface ReadingPath {
  guide: QuartzPluginData
  en: boolean
  entries: QuartzPluginData[]
  stories: QuartzPluginData[]
  related: (file: QuartzPluginData) => QuartzPluginData[]
  question: (file: QuartzPluginData) => string | undefined
}

export function readingPath(files: QuartzPluginData[], id: string, en: boolean, current?: QuartzPluginData): ReadingPath | undefined {
  // The embedding feed is a broader collection. Only its numbered BM25 posts form a sequence.
  const collection = id === "embedding"
  if (collection && current && !Number.isFinite(step(current))) return
  const guide = files.find(f => (collection ? f.frontmatter?.listing === id :
    f.frontmatter?.guideFor === id && isEnglish(f) === en) && listed(f))
  if (!guide) return
  const members = files.filter(f => f.frontmatter?.series === id && !f.frontmatter.listing && listed(f)
    && (!collection || Number.isFinite(step(f))))
  // The published Arabic translation is deliberately omitted from the chronological
  // feed. Follow the existing alternate in its place, never list both as stories.
  if (!en && members.some(f => f.slug === cohere)) {
    const arabic = files.find(f => f.slug === `${cohere}-ar` && f.frontmatter?.publish === true &&
      !f.frontmatter.draft && f.frontmatter.unlisted && f.frontmatter.series === id)
    if (arabic) members.push(arabic)
  }
  const slugs = new Set(members.map(f => String(f.slug)))
  const entries = members.filter(f => {
    const preferred = translations(String(f.slug))?.[en ? 1 : 0]
    return !preferred || preferred === f.slug || !slugs.has(preferred)
  }).sort((a, b) => step(a) - step(b) || String(a.frontmatter?.date).localeCompare(String(b.frontmatter?.date)))
  const stories = entries.filter(f => !isLab(f))
  // A shared editorial step pairs a story with its measurements. Unnumbered work stands alone.
  const related = (file: QuartzPluginData) => Number.isFinite(step(file))
    ? entries.filter(f => step(f) === step(file) && isLab(f) !== isLab(file)) : []
  const questions = guide.frontmatter?.questions as Record<number, string> | undefined
  const question = (file: QuartzPluginData) => questions?.[step(file)]
  return { guide, stories, related, question, entries, en }
}

function link(file: QuartzPluginData, en: boolean, label?: string) {
  const english = isEnglish(file)
  return <a href={pageURL(String(file.slug))}>
    {label ?? <bdi lang={english ? "en" : "ar"} dir={english ? "ltr" : "rtl"}>{file.frontmatter?.title}</bdi>}
    {english !== en && <small lang={english ? "en" : "ar"}> ({english ? "English" : "العربية"})</small>}
  </a>
}

export function SeriesFeature({ path }: { path: ReadingPath }) {
  const { guide, en, stories, question } = path
  return <section class="series-feature">
    <div class="series-label">{en ? "Reading series" : "سلسلة مقالات"}</div>
    <h2>{link(guide, en)}</h2>
    {stories.slice(0, 3).map((story, i) => <div class="series-row"><span dir="ltr">0{i + 1}</span>{link(story, en, question(story))}</div>)}
    <a class="series-all" href={pageURL(String(guide.slug))}>{en ? "All experiments and lab notes →" : "كل التجارب وملاحظات المختبر ←"}</a>
  </section>
}

export function SeriesGuide({ path }: { path: ReadingPath }) {
  const { en, entries, question, related } = path
  const rows = entries.filter(f => !isLab(f) || !related(f).length)
  return <section class="reading-path">
    <h2 class="series-label">{en ? "Reading order" : "ترتيب القراءة"}</h2>
    <ol>{rows.map((story, i) => <li class="series-row">
      <span dir="ltr">{String(i + 1).padStart(2, "0")}</span>
      <div>
        <h3>{link(story, en, question(story))}</h3>
        {question(story) && <div class="series-title"><bdi dir="auto">{story.frontmatter?.title}</bdi></div>}
        {related(story).map(file => <div class="series-extra">{en ? "Lab: " : "المختبر: "}{link(file, en)}</div>)}
      </div>
    </li>)}</ol>
    <p><a href={en ? "/en/lab/index.html" : "/lab/index.html"}>{en ? "Browse Kobo Lab" : "تصفّح مختبر كوبو"}</a> · <a href="/index.xml">{en ? "Follow all writing via RSS" : "تابع كل الكتابات عبر RSS"}</a></p>
  </section>
}

export function SeriesEnd({ path, current }: { path: ReadingPath; current: QuartzPluginData }) {
  const { en, guide, stories, related, question } = path
  const links = related(current)
  const index = stories.findIndex(f => f.slug === (isLab(current) ? links[0]?.slug : current.slug))
  const next = index >= 0 ? stories[index + 1] : undefined
  return <nav class="series-end" aria-label={en ? "In this series" : "في هذه السلسلة"}>
    <div class="series-label">{en ? "Series" : "سلسلة"} · {link(guide, en)}</div>
    {links.map(item => <div>{isLab(item) ? (en ? "Lab: " : "المختبر: ") : (en ? "The experiment: " : "التجربة: ")}{link(item, en)}</div>)}
    {next && <div>{en ? "Next: " : "التالي: "}{link(next, en, question(next))}</div>}
  </nav>
}
