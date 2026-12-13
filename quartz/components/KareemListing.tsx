import { QuartzComponent, QuartzComponentConstructor } from "./types"
import type { QuartzPluginData } from "../plugins/vfile"
import { pageURL, readingPath, SeriesGuide, translations } from "./KareemSeries"
import { coverArt } from "./KareemCover"
import fs from "node:fs"
import path from "node:path"

const isEnglish = (lang: unknown) => String(lang ?? "ar").startsWith("en")
const dateOf = (note: QuartzPluginData) => String(note.frontmatter?.modified ?? note.frontmatter?.updated ?? note.frontmatter?.date ?? "")
const published = (note: QuartzPluginData) => note.frontmatter?.publish === true && !note.frontmatter.draft
const date = (note: QuartzPluginData) => String(note.frontmatter?.date ?? "").slice(0, 10)
const url = (note: QuartzPluginData) => pageURL(String(note.slug))
const copy = (en: string, ar: string) => <><span data-edition="en" lang="en">{en}</span><span data-edition="ar" lang="ar">{ar}</span></>
const arrow = <span class="writing-arrow" aria-hidden="true">↗</span>

// Public translations can be omitted from the RSS feed to avoid a duplicate
// story. Only expose an unlisted alternate if its listed article is public.
function inArchive(note: QuartzPluginData, files: QuartzPluginData[]) {
  const meta = note.frontmatter
  if (!published(note) || meta?.listing || (meta?.section !== "blog" && meta?.section !== "til")) return false
  if (!meta.unlisted) return true
  const pair = translations(String(note.slug))
  return pair && files.some(f => f.slug === pair[isEnglish(meta.lang) ? 0 : 1] &&
    published(f) && !f.frontmatter?.unlisted && f.frontmatter?.section === meta.section)
}

const topics: Record<string, [string, string]> = {
  review: ["Hardware", "العتاد"],
  "inkling-2-mini": ["Inkling 2 Mini", "Inkling 2 Mini"],
  arm64: ["ARM kernels", "نوى ARM"],
  "cohere-transcribe": ["Cohere Transcribe", "Cohere Transcribe"],
  qwen4: ["Qwen4", "Qwen4"],
  sparse: ["Hybrid search", "البحث الهجين"],
  benchmark: ["Benchmarks", "اختبارات الأداء"],
  qdrant: ["Qdrant", "Qdrant"],
}

function storyLabel(note: QuartzPluginData, en: boolean) {
  const meta = note.frontmatter
  const tag = meta?.tags?.find(tag => Object.hasOwn(topics, tag))
  const topic = tag && topics[tag][en ? 0 : 1]
  const kind = meta?.section === "til" ? (en ? "Note" : "ملاحظة") : !topic && (en ? "Article" : "مقال")
  const language = en !== isEnglish(meta?.lang) && (en ? "العربية" : "English")
  return [topic, kind, language].filter(Boolean).join(" · ")
}

function Series({ files, entries, en }: { files: QuartzPluginData[]; entries: QuartzPluginData[]; en: boolean }) {
  const block = (guide: QuartzPluginData, title: string, subtitle: string, stories: QuartzPluginData[],
    question?: (story: QuartzPluginData) => string | undefined) => {
    if (!stories.length) return null
    const parts = stories.length
    return <section class="writing-series-block">
      <div>
        <span class="writing-label">{en ? "Series" : "سلسلة"} <span class="series-index" /> · {parts} {en ? (parts === 1 ? "part" : "parts") : parts <= 10 ? "أجزاء" : "جزءًا"}</span>
        <a class="writing-guide" href={url(guide)}>
          <h2>{title}</h2>
          <p>{subtitle} <span aria-hidden="true">{en ? "→" : "←"}</span></p>
        </a>
      </div>
      <ol>{stories.map((story, i) => {
        const prompt = question?.(story)
        const english = prompt ? en : isEnglish(story.frontmatter?.lang)
        return <li><a href={url(story)} hreflang={isEnglish(story.frontmatter?.lang) ? "en" : "ar"}>
          <span class="writing-number" dir="ltr">{String(i + 1).padStart(2, "0")}</span>
          <span><small>{storyLabel(story, en)}</small>
            <strong dir={english ? "ltr" : "rtl"} lang={english ? "en" : "ar"}>{prompt ?? story.frontmatter?.title}</strong>
          </span>
          {arrow}
        </a></li>
      })}</ol>
    </section>
  }
  const guides = files.filter(f => f.frontmatter?.guideFor && published(f) && !f.frontmatter.unlisted &&
    isEnglish(f.frontmatter.lang) === en)
  // The embeddings hub already curates the BM25 posts in reading order.
  const hub = files.find(f => f.frontmatter?.listing === "embedding" && published(f) && !f.frontmatter.unlisted)
  const order: readonly string[] | undefined = hub?.links
  const bm25 = entries.filter(f => f.frontmatter?.series === "embedding" && /^BM25\b/i.test(f.frontmatter.title))
    .sort((a, b) => (order?.indexOf(String(a.slug)) ?? -1) - (order?.indexOf(String(b.slug)) ?? -1) ||
      date(a).localeCompare(date(b)))
  return <div data-edition={en ? "en" : "ar"} lang={en ? "en" : "ar"} dir={en ? "ltr" : "rtl"}>
    {guides.map(guide => {
      const path = readingPath(files, String(guide.frontmatter?.guideFor), en)
      return path && block(guide, guide.frontmatter!.title, en ? "Reading guide & lab notes" : "دليل القراءة وملاحظات المختبر", path.stories, path.question)
    })}
    {hub && block(hub, en ? "Search with BM25" : "البحث باستخدام BM25",
      en ? "Python · Arabic and English" : "بايثون · العربية والإنجليزية", bm25)}
  </div>
}

const shortDates = ["ar-EG-u-nu-latn", "en-GB"].map(locale =>
  new Intl.DateTimeFormat(locale, { day: "2-digit", month: "short", timeZone: "UTC" }))

function ArchiveRow({ note }: { note: QuartzPluginData }) {
  const meta = note.frontmatter!
  const en = isEnglish(meta.lang)
  const when = date(note)
  return <li data-kind={meta.section} data-topics={meta.tags?.join(" ")} lang={en ? "en" : "ar"}>
    <a href={url(note)}>
      <time dateTime={when || undefined} dir={en ? "ltr" : "rtl"}>{when && shortDates[en ? 1 : 0].format(new Date(when))}</time>
      <span class="writing-text" dir={en ? "ltr" : "rtl"}>
        <strong>{meta.title}</strong>
        {meta.description && <span class="writing-description">{meta.description}</span>}
      </span>
      <small>{meta.section === "til" ? (en ? "Note" : "ملاحظة") : en ? "EN" : "عربي"}</small>
      <img class="field-plate field-thumb" width="128" height="96" src={coverArt(note)} loading="lazy" decoding="async" alt="" />
      {arrow}
    </a>
  </li>
}

export default (() => {
  const Listing: QuartzComponent = ({ fileData, allFiles }) => {
    const english = isEnglish(fileData.frontmatter?.lang)
    const guide = fileData.frontmatter?.guideFor
    if (typeof guide === "string") {
      const series = readingPath(allFiles, guide, english)
      return series ? <SeriesGuide path={series} /> : null
    }

    // Homepages: the latest writing (Arabic homepage shows everything, English homepage shows English).
    if (fileData.slug === "index" || fileData.slug === "en/index") {
      const published = allFiles.filter(note => note.frontmatter?.publish === true && !note.frontmatter.listing && !note.frontmatter.unlisted && ["blog", "til"].includes(String(note.frontmatter.section)))
      let videos: { id: string; title: string; date: string }[] = []
      try { videos = JSON.parse(fs.readFileSync(path.join(process.cwd(), "data", "site-stats.json"), "utf8")).videos ?? [] } catch {}
      const recent = published.filter(note => !english || isEnglish(note.frontmatter?.lang))
        .sort((a, b) => dateOf(b).localeCompare(dateOf(a))).slice(0, 8)
      return <section class="garden-recent" dir={english ? "ltr" : "rtl"}>
        <h2>{english ? "Latest writing" : "أحدث الكتابات والملاحظات"}</h2>
        <ul>{recent.map(note => <li><a href={`/${note.slug}.html`} lang={String(note.frontmatter?.lang ?? "ar")} dir={isEnglish(note.frontmatter?.lang) ? "ltr" : "rtl"}>{note.frontmatter?.title}</a><time>{dateOf(note).slice(0, 10)}</time></li>)}</ul>
        <p>{english
          ? <><a href="/blog/feed.html#en">All articles</a> · <a href="/til/index.html#en">Short notes</a></>
          : <><a href="/blog/feed.html">جميع المقالات</a> · <a href="/til/index.html">الملاحظات القصيرة</a></>}</p>
        {videos.length > 0 && <div class="home-videos">
          <h2>{english ? "On YouTube" : "على يوتيوب"}</h2>
          <div class="video-grid">{videos.map(v => <a class="vcard" href={`https://www.youtube.com/watch?v=${v.id}`}>
            <span class="vthumb"><img src={`/static/yt/${v.id}.jpg`} alt="" width="320" height="180" loading="lazy" decoding="async" /><span class="vplay" aria-hidden="true"><svg viewBox="0 0 24 24" width="22" height="22"><path d="M8 5v14l11-7z" fill="currentColor" /></svg></span></span>
            <span class="vbody"><span class="vtitle" dir="auto">{v.title}</span><time>{v.date}</time></span>
          </a>)}</div>
          <p><a href="https://www.youtube.com/@abdelkareemai">{english ? "All videos" : "كل الفيديوهات"}</a></p>
        </div>}
      </section>
    }

    const kind = fileData.frontmatter?.listing
    if (!kind) return null
    const writing = kind === "blog"
    const notes = kind === "til"
    const entries = allFiles.filter(f => inArchive(f, allFiles) &&
      (writing || (notes ? f.frontmatter?.section === "til" : f.frontmatter?.series === kind)))
      .sort((a, b) => date(b).localeCompare(date(a)))
    const years = new Map<string, QuartzPluginData[]>()
    for (const entry of entries) {
      const year = date(entry).slice(0, 4) || "—"
      const group = years.get(year)
      if (group) group.push(entry)
      else years.set(year, [entry])
    }
    return <section class="kareem-listing" data-listing={kind} lang={english ? "en" : "ar"} dir={english ? "ltr" : "rtl"}>
      {writing && <>
        <div class="writing-mast">
          <div>
            <h1>{copy("Writing", "الكتابات")}</h1>
            <p>{copy("Experiments in Arabic AI, search and running models on everyday hardware.",
              "تجاربي مع نماذج اللغة العربية والبحث وتشغيل النماذج على الأجهزة العادية.")}</p>
          </div>
          <img class="field-plate" src="/static/field/folio.svg" alt="" width="460" height="230" loading="eager" fetchPriority="high" />
        </div>
        <nav class="writing-tabs" aria-label="تصفّح الكتابات">
          <a href="#series" data-view="series" aria-current="true">{copy("Reading series", "سلاسل القراءة")}</a>
          <a href="#latest" data-view="latest">{copy("Latest", "الأحدث")}</a>
          <a href="#archive" data-view="archive">{copy("Archive", "الأرشيف")} {arrow}</a>
        </nav>
        <div id="series">
          <Series files={allFiles} entries={entries} en={false} />
          <Series files={allFiles} entries={entries} en={true} />
        </div>
      </>}
      {notes && <p data-edition="en" class="writing-intro">Small experiments, tools and things I learned while working.</p>}
      <div id="latest">
        <div id="archive" class="writing-filters" hidden>
          <input type="search" dir="auto" autoComplete="off" aria-label="بحث في الكتابات" placeholder="بحث في الكتابات" />
          <select aria-label="اللغة">
            <option value="all">كل اللغات</option>
            <option value="ar" lang="ar">العربية</option>
            <option value="en" lang="en">English</option>
          </select>
        </div>
        {[...years].map(([year, group]) => <section class="writing-year">
          <div class="writing-index">
            <h2 class="writing-label"><bdi>{year}</bdi> · {writing
              ? <><span class="writing-recent">{copy("Articles & notes", "مقالات وملاحظات")}</span><span class="writing-archive">{copy("Articles", "مقالات")}</span></>
              : notes ? copy("Short notes", "ملاحظات قصيرة") : copy("Articles in this series", "مقالات السلسلة")}</h2>
            {writing && <a data-archive href="/til/index.html">{copy("All notes", "كل الملاحظات")} {arrow}</a>}
          </div>
          <ol>{group.map(note => <ArchiveRow note={note} />)}</ol>
        </section>)}
        <p class="writing-empty" role="status" hidden>{copy("No matches.", "لا توجد نتائج.")} <button type="button">{copy("Clear filters", "امسح عوامل التصفية")}</button></p>
      </div>
      <nav class="writing-links" aria-label="روابط الكتابات">
        <a data-archive href="/blog/feed.html#archive">{copy("Articles", "المقالات")}</a>
        <a data-archive href="/til/index.html" aria-current={notes ? "page" : undefined}>{copy("Short notes", "ملاحظات قصيرة")}</a>
        <a href="/tags/index.html">{copy("Topics", "الموضوعات")}</a>
        <a href={notes ? "/til/index.xml" : "/blog/feed.xml"}>RSS</a>
      </nav>
    </section>
  }

  // Both views are server-rendered. Without JS the archive follows the series.
  Listing.afterDOMLoaded = `(() => {
    const list = document.querySelector('.kareem-listing');
    if (!list) return;
    const writing = list.dataset.listing === 'blog';
    const notes = list.dataset.listing === 'til';
    const tabs = list.querySelector('.writing-tabs');
    const series = list.querySelector('#series');
    const latest = list.querySelector('#latest');
    const filters = list.querySelector('.writing-filters');
    const input = filters.querySelector('input');
    const select = filters.querySelector('select');
    const empty = list.querySelector('.writing-empty');
    const heading = document.querySelector('h1.article-title');
    const original = heading?.textContent;
    const title = document.title;
    const initial = list.lang;
    const normalize = text => text.toLowerCase().replace(/[\\u064B-\\u065F\\u0670\\u0640]/g, '').replace(/[-_]/g, ' ');
    const years = Array.from(list.querySelectorAll('.writing-year'), year => ({
      year, notesLink: year.querySelector('.writing-index a'), rows: year.querySelectorAll('li')
    }));
    const index = new WeakMap();

    const filter = () => {
      const query = normalize(input.value.trim());
      const recent = list.dataset.view === 'latest';
      const counts = { en: 0, ar: 0 };
      let count = 0;
      for (const { year, notesLink, rows } of years) {
        const before = count;
        for (const row of rows) {
          let match = !writing || recent || row.dataset.kind === 'blog';
          if (match && query) {
            if (!index.has(row)) index.set(row, normalize(row.textContent + ' ' + (row.dataset.topics || '')));
            match = index.get(row).includes(query);
          }
          if (match) counts[row.lang]++;
          row.hidden = !match || (select.value !== 'all' && row.lang !== select.value) ||
            (recent && !query && count >= 10);
          if (!row.hidden) count++;
        }
        year.hidden = before === count;
        notesLink?.toggleAttribute('hidden', before > 0);
      }
      select.options[0].textContent = (list.lang === 'en' ? 'All' : 'الكل') + ' (' + (counts.en + counts.ar) + ')';
      select.options[1].textContent = 'العربية (' + counts.ar + ')';
      select.options[2].textContent = 'English (' + counts.en + ')';
      empty.hidden = count > 0;
    };

    const route = view => {
      const lang = select.value === 'all' ? (list.lang === 'en' ? 'en-all' : '') : select.value;
      if (view === 'series') return lang || 'series';
      return view ? view + (lang ? '-' + lang : '') : lang;
    };

    const render = () => {
      const hash = location.hash.slice(1).split('-');
      const view = !writing ? 'archive' : ['latest', 'archive'].includes(hash[0]) ? hash[0] : 'series';
      const language = hash.find(part => part === 'en' || part === 'ar');
      const en = (writing || notes ? language || initial : initial) === 'en';
      list.dataset.view = view;
      list.lang = en ? 'en' : 'ar';
      list.dir = en ? 'ltr' : 'rtl';
      if (writing || notes) {
        for (const el of [document.documentElement, document.body]) {
          el.lang = list.lang;
          el.dir = list.dir;
        }
        document.title = en ? (writing ? 'Writing' : 'Short notes') + ' — Abdelkareem Elkhateb' : title;
        if (notes && heading) {
          heading.textContent = en ? 'Short notes' : original;
          heading.lang = list.lang;
          heading.dir = list.dir;
        }
      }
      select.value = hash.includes('all') ? 'all' : language || 'all';
      select.setAttribute('aria-label', en ? 'Filter by language' : 'التصفية حسب اللغة');
      input.placeholder = en ? 'Search writing' : 'بحث في الكتابات';
      input.setAttribute('aria-label', input.placeholder);
      list.querySelector('.writing-links').setAttribute('aria-label', en ? 'Writing links' : 'روابط الكتابات');
      if (writing) {
        tabs.setAttribute('aria-label', en ? 'Browse writing' : 'تصفّح الكتابات');
        for (const link of document.querySelectorAll('.kareem-nav .lang-switch')) {
          link.hash = view === 'series' ? link.lang : view + '-' + link.lang;
        }
        for (const tab of tabs.querySelectorAll('a')) {
          tab.hash = route(tab.dataset.view);
          tab.setAttribute('aria-current', String(tab.dataset.view === view));
        }
        series.hidden = view !== 'series';
        latest.hidden = !series.hidden;
      }
      for (const link of list.querySelectorAll('a[data-archive]')) {
        link.hash = route(link.pathname === '/blog/feed.html' ? 'archive' : '');
      }
      filters.hidden = false;
      if (!latest.hidden) filter();
    };

    const navigate = hash => {
      if (hash !== location.hash.slice(1)) history.pushState(null, '', location.pathname + location.search + (hash ? '#' + hash : ''));
      render();
    };
    list.addEventListener('click', event => {
      const link = event.target.closest('a[data-view], a[data-archive]');
      if (!link || link.pathname !== location.pathname || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigate(link.hash.slice(1));
      if (!link.dataset.view) {
        input.focus({ preventScroll: true });
        (tabs || filters).scrollIntoView();
      }
    });
    input.addEventListener('input', filter);
    select.addEventListener('change', () => navigate(route(writing ? list.dataset.view : '')));
    empty.querySelector('button').addEventListener('click', () => {
      input.value = '';
      select.value = 'all';
      navigate(route(writing ? list.dataset.view : ''));
      input.focus();
    });
    window.addEventListener('hashchange', render);
    render();
  })();`
  return Listing
}) satisfies QuartzComponentConstructor
