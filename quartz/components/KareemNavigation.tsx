import { QuartzComponent, QuartzComponentConstructor } from "./types"
import { pageURL, translations } from "./KareemSeries"

export default (() => {
  const Navigation: QuartzComponent = ({ fileData }) => {
    const slug = String(fileData.slug)
    const archive = slug === "blog/feed" || slug === "til/index"
    const section = /^(en\/)?lab\//.test(slug) ? "lab/index"
      : slug === "papers" || slug.includes("digital-art/") ? "publish"
      : /^(blog|til|tags|notes)\//.test(slug) || fileData.frontmatter?.guideFor ? "blog/feed" : null
    const pair = translations(slug)
    const menu = (en: boolean) => {
      const prefix = en ? "en/" : ""
      const other = en ? "ar" : "en"
      const switchTo = archive ? `#${other}` : pair ? pageURL(pair[en ? 0 : 1]) : en ? "/" : "/en/index.html"
      const links = [
        [en ? "Writing" : "الكتابات", "blog/feed"],
        [en ? "Kobo Lab" : "مختبر كوبو", prefix + "lab/index"],
        [en ? "Projects" : "المشاريع", prefix + "publish"],
        [en ? "About" : "عنّي", prefix + "about"],
      ]
      return <nav class="kareem-nav" lang={en ? "en" : "ar"} dir={en ? "ltr" : "rtl"} aria-label={en ? "Main menu" : "التنقل الرئيسي"}>
        <a class="field-brand" href={pageURL(prefix + "index")} aria-current={slug === prefix + "index" ? "page" : undefined}>
          <img class="field-plate" src="/static/field/star.svg" width="32" height="32" alt="" />
          {en ? "Abdelkareem Elkhateb" : "عبدالكريم الخطيب"}
        </a>
        <div class="field-pages">
          {links.map(([label, target]) => <a href={pageURL(target) + (en && target === "blog/feed" ? "#en" : "")}
            aria-current={slug === target ? "page" : section && target.endsWith(section) ? "location" : undefined}>{label}</a>)}
        </div>
        <a class="lang-switch" href={switchTo} lang={other} hreflang={archive ? undefined : other} aria-label={pair || archive ? undefined : en ? "الصفحة الرئيسية بالعربية" : "English homepage"}>{en ? "العربية" : "English"}</a>
        <a class="field-contact" href="mailto:kareem01095134688@gmail.com">{en ? "Contact" : "راسلني"}<span aria-hidden="true">↗</span></a>
      </nav>
    }
    return archive ? <>{menu(false)}{menu(true)}</> : menu(String(fileData.frontmatter?.lang ?? "ar").startsWith("en"))
  }
  return Navigation
}) satisfies QuartzComponentConstructor
