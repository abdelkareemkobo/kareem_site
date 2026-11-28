import { QuartzComponent, QuartzComponentConstructor } from "./types"
import { pathToRoot } from "../util/path"

export default (() => {
  const Listing: QuartzComponent = ({ fileData, allFiles }) => {
    if (fileData.slug === "index") {
      const recent = allFiles.filter(note => note.frontmatter?.publish === true && !note.frontmatter?.listing && ["blog", "til"].includes(String(note.frontmatter?.section)))
        .sort((a, b) => String(b.frontmatter?.modified ?? b.frontmatter?.updated ?? b.frontmatter?.date ?? "").localeCompare(String(a.frontmatter?.modified ?? a.frontmatter?.updated ?? a.frontmatter?.date ?? ""))).slice(0, 8)
      return <section class="garden-recent"><h2>أحدث الكتابات والملاحظات</h2><ul>{recent.map(note => <li><a href={`/${note.slug}.html`} lang={String(note.frontmatter?.lang ?? "ar")} dir={note.frontmatter?.dir === "ltr" ? "ltr" : "rtl"}>{note.frontmatter?.title}</a><time>{String(note.frontmatter?.modified ?? note.frontmatter?.updated ?? note.frontmatter?.date ?? "")}</time></li>)}</ul><p><a href="/blog/feed.html">جميع المقالات ←</a> · <a href="/til/index.html">الملاحظات اليومية ←</a></p></section>
    }
    const kind = fileData.frontmatter?.listing
    if (!kind) return null
    const notes = allFiles.filter(f => !f.frontmatter?.listing && f.frontmatter?.publish === true && (kind === "embedding" ? f.frontmatter?.series === "embedding" : f.frontmatter?.section === (kind === "til" ? "til" : "blog")))
      .sort((a, b) => String(b.frontmatter?.date ?? "").localeCompare(String(a.frontmatter?.date ?? "")))
    const root = pathToRoot(fileData.slug!)
    const english = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
    const heading = kind === "embedding" ? (english ? "Articles in this series" : "مقالات هذه السلسلة") : kind === "til" ? "أحدث الملاحظات" : "أحدث المقالات"
    const years: [string, typeof notes][] = []
    for (const note of notes) {
      const year = String(note.frontmatter?.date ?? "").slice(0, 4) || "—"
      const group = years.at(-1)
      if (group && group[0] === year) group[1].push(note)
      else years.push([year, [note]])
    }
    const months = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]
    const shortDate = (value: string) => {
      const [, m, d] = value.split("-").map(Number)
      return m ? (english ? value.slice(5) : `${d} ${months[m - 1]}`) : ""
    }
    return <section class="kareem-listing" aria-label={english ? "Articles" : "المقالات"}><h2>{heading}</h2>{years.map(([year, group]) => <div class="note-year">
      <h3 class="note-year-label">{year}</h3>
      <div class="note-grid">{group.map(note => <article class="note-card" lang={String(note.frontmatter?.lang ?? "ar")} dir={note.frontmatter?.dir === "ltr" ? "ltr" : "rtl"}>
      <div class="note-card-body">
      <h3><a href={`${root}/${note.slug}.html`}>{note.frontmatter?.title}</a></h3>
      <p>{String(note.frontmatter?.description ?? "")}</p>
      <time dateTime={String(note.frontmatter?.date ?? "")}>{shortDate(String(note.frontmatter?.date ?? ""))}</time>
      </div>
      {note.frontmatter?.socialImage && <a class="note-cover" href={`${root}/${note.slug}.html`} tabIndex={-1} aria-hidden="true"><img src={String(note.frontmatter.socialImage)} alt="" loading="lazy" decoding="async" /></a>}
    </article>)}</div></div>)}</section>
  }
  return Listing
}) satisfies QuartzComponentConstructor
