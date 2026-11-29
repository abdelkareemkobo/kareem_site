import { QuartzComponent, QuartzComponentConstructor } from "./types"

const isEnglish = (lang: unknown) => String(lang ?? "ar").startsWith("en")
const tagsOf = (note: any): string[] => (Array.isArray(note.frontmatter?.tags) ? note.frontmatter.tags : []).map(String).filter((t: string) => !["blogging", "templates", "til"].includes(t))

// Shown after every published article or note: who wrote it, what to read next, how to get in touch.
export default (() => {
  const ArticleEnd: QuartzComponent = ({ fileData, allFiles }) => {
    const section = String(fileData.frontmatter?.section ?? "")
    if (!["blog", "til"].includes(section) || fileData.frontmatter?.listing) return null
    const en = isEnglish(fileData.frontmatter?.lang)
    const t = en
      ? { more: "Keep reading", prev: "Previous", next: "Next", bio: "AI engineer and Arabic NLP researcher. I write about embeddings, semantic search, speech and small, fast models.", work: "Open to Arabic NLP and applied AI work —", email: "email me", about: "About me" }
      : { more: "اقرأ أيضاً", prev: "السابق", next: "التالي", bio: "مهندس ذكاء اصطناعي وباحث في معالجة اللغة العربية. أكتب عن التضمين والبحث الدلالي والصوت والنماذج الصغيرة السريعة.", work: "أرحّب بالعمل على مشاريع NLP عربية وذكاء اصطناعي تطبيقي —", email: "راسلني", about: "عنّي" }

    const siblings = allFiles
      .filter(n => n.frontmatter?.publish === true && !n.frontmatter?.listing && String(n.frontmatter?.section) === section && n.frontmatter?.date)
      .sort((a, b) => String(a.frontmatter?.date).localeCompare(String(b.frontmatter?.date)))
    const index = siblings.findIndex(n => n.slug === fileData.slug)
    const prev = index > 0 ? siblings[index - 1] : undefined
    const next = index >= 0 && index < siblings.length - 1 ? siblings[index + 1] : undefined

    const mine = new Set(tagsOf(fileData))
    const series = fileData.frontmatter?.series
    const related = allFiles
      .filter(n => n.slug !== fileData.slug && n.frontmatter?.publish === true && !n.frontmatter?.listing && ["blog", "til"].includes(String(n.frontmatter?.section)) && n !== prev && n !== next)
      .map(n => ({ n, score: (series && n.frontmatter?.series === series ? 3 : 0) + tagsOf(n).filter(x => mine.has(x)).length + (isEnglish(n.frontmatter?.lang) === en ? 0.5 : 0) }))
      .filter(x => x.score >= 1)
      .sort((a, b) => b.score - a.score || String(b.n.frontmatter?.date ?? "").localeCompare(String(a.n.frontmatter?.date ?? "")))
      .slice(0, 3).map(x => x.n)

    const link = (n: any) => <a href={`/${n.slug}.html`} lang={String(n.frontmatter?.lang ?? "ar")} dir={isEnglish(n.frontmatter?.lang) ? "ltr" : "rtl"}>{n.frontmatter?.title}</a>

    return <section class="article-end" dir={en ? "ltr" : "rtl"} lang={en ? "en" : "ar"}>
      {related.length > 0 && <div class="related">
        <h2>{t.more}</h2>
        <ul>{related.map(n => <li>{link(n)}</li>)}</ul>
      </div>}
      {(prev || next) && <nav class="prev-next" aria-label={en ? "More articles" : "مقالات أخرى"}>
        {prev ? <div class="prev"><small>{t.prev}</small>{link(prev)}</div> : <div />}
        {next ? <div class="next"><small>{t.next}</small>{link(next)}</div> : <div />}
      </nav>}
      <aside class="author-box">
        <img src="/static/avatar.webp" alt="" width="56" height="64" loading="lazy" />
        <div>
          <p class="author-name">{en ? "Abdelkareem Elkhateb" : "عبدالكريم الخطيب"}</p>
          <p>{t.bio}</p>
          <p>{t.work} <a href="mailto:kareem01095134688@gmail.com">{t.email}</a> · <a href="https://www.linkedin.com/in/abdelkareem-elkhateb-202b6b377/">LinkedIn</a> · <a href="https://www.youtube.com/@abdelkareemai">YouTube</a> · <a href={en ? "/en/about.html" : "/about.html"}>{t.about}</a></p>
        </div>
      </aside>
    </section>
  }
  return ArticleEnd
}) satisfies QuartzComponentConstructor
