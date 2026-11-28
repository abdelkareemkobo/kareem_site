import { QuartzComponent, QuartzComponentConstructor } from "./types"
import { pathToRoot } from "../util/path"

// Main menu. Arabic pages get Arabic labels and a link to the English pages;
// English pages get English labels and a link back to Arabic.
export default (() => {
  const Navigation: QuartzComponent = ({ fileData }) => {
    const root = pathToRoot(fileData.slug!)
    const english = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
    const slug = String(fileData.slug)
    const links: [string, string][] = english
      ? [["Home", "en/index"], ["Articles", "blog/feed"], ["Notes", "til/index"], ["Research", "papers"], ["Projects", "publish"], ["About", "en/about"]]
      : [["الرئيسية", "index"], ["مقالات", "blog/feed"], ["ملاحظات", "til/index"], ["أبحاث", "papers"], ["مشاريع", "publish"], ["عنّي", "about"]]
    const switchTo = english
      ? { label: "العربية", slug: slug === "en/about" ? "about" : "index", lang: "ar" }
      : { label: "English", slug: slug === "about" ? "en/about" : "en/index", lang: "en" }
    return <nav class="kareem-nav" dir={english ? "ltr" : "rtl"} aria-label={english ? "Main menu" : "التنقل الرئيسي"}>
      {links.map(([label, target]) => <a href={`${root}/${target}.html`} aria-current={slug === target ? "page" : undefined}>{label}</a>)}
      <a class="lang-switch" href={`${root}/${switchTo.slug}.html`} lang={switchTo.lang} hreflang={switchTo.lang}>{switchTo.label}</a>
    </nav>
  }
  return Navigation
}) satisfies QuartzComponentConstructor
