import type { QuartzComponent, QuartzComponentConstructor } from "./types"
import type { QuartzPluginData } from "../plugins/vfile"
import { pageURL, readingPath, SeriesEnd } from "./KareemSeries"
import { isTopic } from "./KareemTags"
import { TelegramNote } from "./KareemTelegram"

const isEnglish = (lang: unknown) => String(lang ?? "ar").startsWith("en")
const tagsOf = (note: QuartzPluginData) => (note.frontmatter?.tags ?? []).filter(isTopic)

// Shown after every published article or note: who wrote it, what to read next, how to get in touch.
export default (() => {
  const ArticleEnd: QuartzComponent = ({ fileData, allFiles }) => {
    const section = String(fileData.frontmatter?.section ?? "")
    if (!["blog", "til", "lab"].includes(section) || fileData.frontmatter?.listing) return null
    const en = isEnglish(fileData.frontmatter?.lang)
    const series = fileData.frontmatter?.series
    const path = typeof series === "string" ? readingPath(allFiles, series, en, fileData) : undefined
    if (section === "lab") return path ? <SeriesEnd path={path} current={fileData} /> : null
    const t = en
      ? { more: "Keep reading", prev: "Previous", next: "Next", bio: "AI engineer and Arabic NLP researcher. I write about embeddings, semantic search, speech and small, fast models.", work: "Open to Arabic NLP and applied AI work —", email: "email me", about: "About me" }
      : { more: "اقرأ أيضاً", prev: "السابق", next: "التالي", bio: "مهندس ذكاء اصطناعي وباحث في معالجة اللغة العربية. أكتب عن التضمين والبحث الدلالي والصوت والنماذج الصغيرة السريعة.", work: "أرحّب بالعمل على مشاريع NLP عربية وذكاء اصطناعي تطبيقي —", email: "راسلني", about: "عنّي" }

    // A guide can cross from a post into a short note and back, irrespective of publication date.
    const siblings = path?.stories ?? allFiles
      .filter(n => n.frontmatter?.publish === true && !n.frontmatter.listing && !n.frontmatter.unlisted && String(n.frontmatter.section) === section && n.frontmatter.date)
      .sort((a, b) => String(a.frontmatter?.date).localeCompare(String(b.frontmatter?.date)))
    const index = siblings.findIndex(n => n.slug === fileData.slug)
    const prev = index > 0 ? siblings[index - 1] : undefined
    const next = index >= 0 && index < siblings.length - 1 ? siblings[index + 1] : undefined

    const mine = path ? undefined : new Set(tagsOf(fileData))
    const related = !mine ? [] : allFiles
      .filter(n => n.slug !== fileData.slug && n.frontmatter?.publish === true && !n.frontmatter.listing && !n.frontmatter.unlisted && ["blog", "til"].includes(String(n.frontmatter.section)) && n !== prev && n !== next)
      .map(n => ({ n, score: (series && n.frontmatter?.series === series ? 3 : 0) + tagsOf(n).filter(x => mine.has(x)).length + (isEnglish(n.frontmatter?.lang) === en ? 0.5 : 0) }))
      .filter(x => x.score >= 1)
      .sort((a, b) => b.score - a.score || String(b.n.frontmatter?.date ?? "").localeCompare(String(a.n.frontmatter?.date ?? "")))
      .slice(0, 3).map(x => x.n)

    const link = (n: QuartzPluginData) => {
      const english = isEnglish(n.frontmatter?.lang)
      const question = path?.question(n)
      return <a href={pageURL(String(n.slug))}>
        {question ?? <bdi lang={english ? "en" : "ar"} dir={english ? "ltr" : "rtl"}>{n.frontmatter?.title}</bdi>}
        {english !== en && <span lang={english ? "en" : "ar"}> ({english ? "English" : "العربية"})</span>}
      </a>
    }

    return <section class="article-end" dir={en ? "ltr" : "rtl"} lang={en ? "en" : "ar"}>
      {related.length > 0 && <div class="related">
        <h2>{t.more}</h2>
        <ul>{related.map(n => <li>{link(n)}</li>)}</ul>
      </div>}
      {(prev || next || path) && <nav class="prev-next" aria-label={path ? (en ? "In this series" : "في هذه السلسلة") : (en ? "More articles" : "مقالات أخرى")}>
        {prev && <div class="prev"><small>{en ? "← " : "→ "}{t.prev}</small>{link(prev)}</div>}
        {next && <div class="next"><small>{t.next}{en ? " →" : " ←"}</small>{link(next)}</div>}
        {!next && path && <div class="next">{series === "embedding"
          ? <a href={pageURL(String(path.guide.slug))}>More on embeddings and search →</a>
          : <a href={en ? "/en/lab/index.html" : "/lab/index.html"}>{en ? "Explore Kobo Lab →" : "تصفّح مختبر كوبو ←"}</a>}
        </div>}
      </nav>}
      <aside class="author-box" aria-label={t.about}>
        <a href={en ? "/en/about.html" : "/about.html"}>{t.about}</a>
        <p>{t.bio}</p>
        <TelegramNote en={en} />
        <p>{t.work} <a href="mailto:kareem01095134688@gmail.com">{t.email}</a> · <a href="https://www.linkedin.com/in/abdelkareem-elkhateb-202b6b377/">LinkedIn</a> · <a href="https://www.youtube.com/@abdelkareemai">YouTube</a></p>
      </aside>
    </section>
  }
  return ArticleEnd
}) satisfies QuartzComponentConstructor
