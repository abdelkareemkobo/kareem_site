import type { QuartzPluginData } from "../plugins/vfile"
import type { QuartzComponent, QuartzComponentConstructor } from "./types"
import { pageURL, readingPath, translations } from "./KareemSeries"
import SpeechSpecimen from "./KareemSpeechSpecimen"

const isEnglish = (file: QuartzPluginData) => String(file.frontmatter?.lang).startsWith("en")
const isPost = (file: QuartzPluginData) => ["blog", "til"].includes(String(file.frontmatter?.section)) && !file.frontmatter?.listing
const hasToc = (file: QuartzPluginData) => file.toc?.length && file.frontmatter?.toc !== false && !file.frontmatter?.listing && !["index", "en/index"].includes(String(file.slug))
const label = (file: QuartzPluginData) => isEnglish(file) ? "On this page" : "في هذه الصفحة"
const entries = (file: QuartzPluginData) => <ol>{file.toc?.map(entry => <li class={`depth-${entry.depth}`}><a href={`#${entry.slug}`}>{entry.text}</a></li>)}</ol>

function Byline({ en, labs }: { en: boolean; labs: QuartzPluginData[] }) {
  const measurements = en ? "Hardware & measurements" : "إعداد الجهاز والقياسات"
  const arrow = <span aria-hidden="true">{en ? " ↗" : " ↖"}</span>
  return <div class="reading-context">
    <a class="reading-author" rel="author" href={en ? "/en/about.html" : "/about.html"}>
      <img src="/static/avatar.webp" alt="" width="36" height="36" decoding="async" />
      {en ? "Abdelkareem Elkhateb" : "عبدالكريم الخطيب"}
    </a>
    {labs.length === 1 && <a href={pageURL(String(labs[0].slug))}>{measurements}{arrow}</a>}
    {labs.length > 1 && <details>
      <summary>{measurements}</summary>
      {labs.map(lab => <a href={pageURL(String(lab.slug))}>
        <bdi lang={isEnglish(lab) ? "en" : "ar"}>{lab.frontmatter?.title}</bdi>{arrow}
      </a>)}
    </details>}
  </div>
}

export default (() => {
  const Contents: QuartzComponent = ({ fileData, allFiles }) => {
    const en = isEnglish(fileData)
    const outline = hasToc(fileData) ? <details class="kareem-contents" dir={en ? "ltr" : "rtl"}>
      <summary>{label(fileData)}</summary>
      {entries(fileData)}
    </details> : null
    if (!isPost(fileData)) return outline

    const note = fileData.frontmatter?.section === "til"
    const archive = note ? "/til/index" : "/blog/feed"
    const archiveTitle = note ? (en ? "Short notes" : "ملاحظات قصيرة") : (en ? "Writing" : "المقالات")
    const archiveURL = `${archive}.html${en ? "#en" : ""}`
    const series = fileData.frontmatter?.series
    const path = typeof series === "string" ? readingPath(allFiles, series, en) : undefined
    // The embeddings series has a collection rather than a numbered reading guide.
    const guide = path?.guide ?? (series === "embedding" ? allFiles.find(f => f.frontmatter?.listing === series && f.frontmatter.publish) : undefined)
    const index = path?.stories.findIndex(f => f.slug === fileData.slug) ?? -1
    const number = (n: number) => en ? n : n.toLocaleString("ar-EG")
    const speech = translations(String(fileData.slug))?.[1] === "blog/snapdragon-x2-cohere-transcribe-2-lossless"

    return <>
      <nav class="reading-prelude" aria-label={en ? "Reading guide" : "دليل القراءة"}>
        <a href={guide ? pageURL(String(guide.slug)) : archiveURL}>
          <span aria-hidden="true">{en ? "← " : "→ "}</span>
          {guide ? <bdi lang={isEnglish(guide) ? "en" : "ar"}>{guide.frontmatter?.title}</bdi> : archiveTitle}
          {path && index >= 0 && <span class="reading-position"> · {number(index + 1)} {en ? "of" : "من"} {number(path.stories.length)}</span>}
        </a>
        {guide ? <a href={archiveURL}>{archiveTitle}</a> : <a href={`${archive}.xml`}>RSS</a>}
      </nav>
      {speech && <SpeechSpecimen en={en} />}
      <Byline en={en} labs={path?.related(fileData) ?? []} />
      {outline}
    </>
  }
  // Give only overflowing tables a keyboard stop and a scrolling cue.
  Contents.afterDOMLoaded = `(() => {
    const tables = document.querySelectorAll('.markdown-rendered .table-container');
    if (!tables.length) return;
    const resize = new ResizeObserver(entries => {
      for (const { target } of entries) {
        if (target.scrollWidth <= target.clientWidth + 1) {
          target.removeAttribute('tabindex');
          target.removeAttribute('data-scroll-hint');
          target.removeAttribute('aria-label');
          target.removeAttribute('role');
          continue;
        }
        const hint = document.documentElement.lang.startsWith('ar')
          ? 'مرّر أفقيًا لعرض باقي الأعمدة' : 'Scroll sideways for more columns';
        target.tabIndex = 0;
        target.setAttribute('role', 'region');
        target.setAttribute('aria-label', hint);
        target.dataset.scrollHint = hint;
      }
    });
    for (const table of tables) resize.observe(table);
  })();`
  return Contents
}) satisfies QuartzComponentConstructor

// Always-visible contents beside the article on wide screens, highlighting the current section.
export const SideContents = (() => {
  const Side: QuartzComponent = ({ fileData }) => {
    if (!hasToc(fileData)) return null
    return <nav class="toc-side side-col" dir={isEnglish(fileData) ? "ltr" : "rtl"} aria-label={label(fileData)}>
      <p class="toc-side-title">{label(fileData)}</p>
      {entries(fileData)}
    </nav>
  }
  Side.afterDOMLoaded = `(() => {
    let observer;
    const setup = () => {
      observer?.disconnect();
      const nav = document.querySelector('.toc-side');
      if (!nav) return;
      const links = new Map([...nav.querySelectorAll('a')].map(a => [decodeURIComponent(a.hash.slice(1)), a]));
      const headings = [...document.querySelectorAll('article :is(h2, h3, h4)[id]')].filter(h => links.has(h.id));
      const mark = (id) => {
        nav.querySelector('[aria-current]')?.removeAttribute('aria-current');
        links.get(id).setAttribute('aria-current', 'location');
      };
      observer = new IntersectionObserver((items) => {
        const visible = items.filter(i => i.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length) mark(visible[0].target.id);
      }, { rootMargin: '0px 0px -70% 0px' });
      headings.forEach(h => observer.observe(h));
    };
    document.addEventListener('nav', setup);
    setup();
  })();`
  return Side
}) satisfies QuartzComponentConstructor

// "Recent posts" under the side contents on wide screens (docs-style navigation between posts).
export const RecentSide = (() => {
  const Recent: QuartzComponent = ({ fileData, allFiles }) => {
    if (!isPost(fileData)) return null
    const en = isEnglish(fileData)
    const pair = translations(String(fileData.slug))
    const recent = allFiles
      .filter(f => f.slug !== fileData.slug && !pair?.includes(String(f.slug)) && f.frontmatter?.publish === true && !f.frontmatter.listing && !f.frontmatter.unlisted && f.frontmatter.section === "blog" && f.frontmatter.date)
      .sort((a, b) => String(b.frontmatter?.date).localeCompare(String(a.frontmatter?.date)))
      .slice(0, 6)
    if (!recent.length) return null
    return <nav class="recent-side side-col" dir={en ? "ltr" : "rtl"} aria-label={en ? "Recent posts" : "أحدث المقالات"}>
      <p class="toc-side-title">{en ? "Recent posts" : "أحدث المقالات"}</p>
      <ol>{recent.map(f => <li><a href={pageURL(String(f.slug))} lang={isEnglish(f) ? "en" : "ar"} dir={isEnglish(f) ? "ltr" : "rtl"}>{f.frontmatter?.title}</a></li>)}</ol>
      <a class="recent-all" href={en ? "/blog/feed.html#en" : "/blog/feed.html"}>{en ? "All posts →" : "كل المقالات ←"}</a>
    </nav>
  }
  return Recent
}) satisfies QuartzComponentConstructor
