import { QuartzComponent, QuartzComponentConstructor } from "./types"
import { simplifySlug } from "../util/path"

const isEnglish = (lang: unknown) => String(lang ?? "ar").startsWith("en")

// "Pages linking here" drawn as a small tree: this note at the root, linking pages
// grouped by type underneath. Homepages are skipped since they link to everything.
export default (() => {
  const Backlinks: QuartzComponent = ({ fileData, allFiles }) => {
    const slug = String(fileData.slug)
    if (["index", "en/index"].includes(slug) || slug.startsWith("tags/") || fileData.frontmatter?.listing) return null
    const current = simplifySlug(fileData.slug!)
    const linking = allFiles.filter(f => f.slug !== fileData.slug && !["index", "en/index"].includes(String(f.slug)) && f.frontmatter?.publish === true && (f.links as string[] | undefined)?.includes(current))
    if (!linking.length) return null
    const en = isEnglish(fileData.frontmatter?.lang)
    const groups: [string, typeof linking][] = [
      [en ? "Articles" : "مقالات", linking.filter(f => f.frontmatter?.section === "blog")],
      [en ? "Notes" : "ملاحظات", linking.filter(f => f.frontmatter?.section === "til")],
      [en ? "Pages" : "صفحات", linking.filter(f => !["blog", "til"].includes(String(f.frontmatter?.section)))],
    ]
    return <section class="backlink-tree" dir={en ? "ltr" : "rtl"}>
      <h2>{en ? "Pages linking here" : "صفحات تشير إلى هذه الملاحظة"}</h2>
      <div class="tree-root"><span class="tree-node" aria-hidden="true" />{fileData.frontmatter?.title}</div>
      <ul class="tree">{groups.filter(([, items]) => items.length).map(([label, items]) => <li>
        <span class="tree-group">{label} <small>{items.length}</small></span>
        <ul>{items.map(f => <li><a href={`/${f.slug}.html`} dir={isEnglish(f.frontmatter?.lang) ? "ltr" : "rtl"}>{f.frontmatter?.title}</a></li>)}</ul>
      </li>)}</ul>
    </section>
  }
  return Backlinks
}) satisfies QuartzComponentConstructor
