import { QuartzComponent, QuartzComponentConstructor } from "./types"
import { pathToRoot } from "../util/path"
import fs from "node:fs"
import path from "node:path"

const isEnglish = (lang: unknown) => String(lang ?? "ar").startsWith("en")
const dateOf = (note: any) => String(note.frontmatter?.modified ?? note.frontmatter?.updated ?? note.frontmatter?.date ?? "")

export default (() => {
  const Listing: QuartzComponent = ({ fileData, allFiles }) => {
    const published = allFiles.filter(note => note.frontmatter?.publish === true && !note.frontmatter?.listing && !note.frontmatter?.unlisted && ["blog", "til"].includes(String(note.frontmatter?.section)))

    // Homepages: the latest writing (Arabic homepage shows everything, English homepage shows English).
    if (fileData.slug === "index" || fileData.slug === "en/index") {
      const english = fileData.slug === "en/index"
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
    const notes = allFiles.filter(f => !f.frontmatter?.listing && !f.frontmatter?.unlisted && f.frontmatter?.publish === true && (kind === "embedding" ? f.frontmatter?.series === "embedding" : f.frontmatter?.section === (kind === "til" ? "til" : "blog")))
      .sort((a, b) => String(b.frontmatter?.date ?? "").localeCompare(String(a.frontmatter?.date ?? "")))
    const root = pathToRoot(fileData.slug!)
    const english = isEnglish(fileData.frontmatter?.lang)
    const heading = kind === "embedding" ? (english ? "Articles in this series" : "مقالات هذه السلسلة") : kind === "til" ? "أحدث الملاحظات" : "أحدث المقالات"
    const counts = { all: notes.length, ar: notes.filter(n => !isEnglish(n.frontmatter?.lang)).length, en: notes.filter(n => isEnglish(n.frontmatter?.lang)).length }
    const years: [string, typeof notes][] = []
    for (const note of notes) {
      const year = String(note.frontmatter?.date ?? "").slice(0, 4) || "—"
      const group = years.at(-1)
      if (group && group[0] === year) group[1].push(note)
      else years.push([year, [note]])
    }
    const months = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]
    const monthsEn = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    const shortDate = (value: string, en: boolean) => {
      const [, m, d] = value.split("-").map(Number)
      return m ? (en ? `${monthsEn[m - 1]} ${d}` : `${d} ${months[m - 1]}`) : ""
    }
    const showFilter = kind !== "embedding" && counts.ar > 0 && counts.en > 0
    return <section class="kareem-listing" aria-label={english ? "Articles" : "المقالات"}>
      <div class="listing-head">
        <h2>{heading}</h2>
        {showFilter && <div class="lang-filter" role="group" aria-label="اللغة">
          <button type="button" data-lang-filter="all" aria-pressed="true">الكل <small>{counts.all}</small></button>
          <button type="button" data-lang-filter="ar" aria-pressed="false">العربية <small>{counts.ar}</small></button>
          <button type="button" data-lang-filter="en" aria-pressed="false" lang="en">English <small>{counts.en}</small></button>
        </div>}
      </div>
      {years.map(([year, group]) => <div class="note-year">
        <h3 class="note-year-label">{year}</h3>
        <div class="note-grid">{group.map(note => {
          const en = isEnglish(note.frontmatter?.lang)
          return <article class="note-card" data-lang={en ? "en" : "ar"} lang={String(note.frontmatter?.lang ?? "ar")} dir={en ? "ltr" : "rtl"}>
            <div class="note-card-body">
              <h3><a href={`${root}/${note.slug}.html`}>{note.frontmatter?.title}</a></h3>
              <p>{String(note.frontmatter?.description ?? "")}</p>
              <time dateTime={String(note.frontmatter?.date ?? "")}>{shortDate(String(note.frontmatter?.date ?? ""), en)}</time>
            </div>
            {note.frontmatter?.socialImage && <a class="note-cover" href={`${root}/${note.slug}.html`} tabIndex={-1} aria-hidden="true"><img src={String(note.frontmatter.socialImage)} alt="" loading="lazy" decoding="async" /></a>}
          </article>
        })}</div>
      </div>)}
    </section>
  }
  // Language filter: buttons + #ar / #en in the URL so links can preselect a language.
  Listing.afterDOMLoaded = `(() => {
    const apply = (lang) => {
      const list = document.querySelector('.kareem-listing');
      if (!list || !list.querySelector('.lang-filter')) return;
      if (!['all', 'ar', 'en'].includes(lang)) lang = 'all';
      for (const b of list.querySelectorAll('[data-lang-filter]')) b.setAttribute('aria-pressed', String(b.dataset.langFilter === lang));
      for (const card of list.querySelectorAll('.note-card')) card.hidden = lang !== 'all' && card.dataset.lang !== lang;
      for (const year of list.querySelectorAll('.note-year')) year.hidden = !year.querySelector('.note-card:not([hidden])');
    };
    const init = () => apply(location.hash.slice(1));
    if (!window.kareemFilterReady) {
      window.kareemFilterReady = true;
      document.addEventListener('click', (event) => {
        const button = event.target instanceof Element ? event.target.closest('[data-lang-filter]') : null;
        if (!button) return;
        const lang = button.dataset.langFilter;
        history.replaceState(null, '', lang === 'all' ? location.pathname : '#' + lang);
        apply(lang);
      });
      document.addEventListener('nav', init);
      window.addEventListener('hashchange', init);
    }
    init();
  })();`
  return Listing
}) satisfies QuartzComponentConstructor
