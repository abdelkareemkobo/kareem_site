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
      ? [["Home", "en/index"], ["Articles", "blog/feed"], ["Notes", "til/index"], ["Research", "papers"], ["Projects", "publish"], ["Kobo Lab", "en/lab/index"], ["Digital Art", "en/digital-art/index"], ["About", "en/about"]]
      : [["الرئيسية", "index"], ["مقالات", "blog/feed"], ["ملاحظات", "til/index"], ["أبحاث", "papers"], ["مشاريع", "publish"], ["مختبر كوبو", "lab/index"], ["فن رقمي", "digital-art/index"], ["عنّي", "about"]]
    const art = /^(en\/)?(digital-art|lab)\//.test(slug)
    const section = /^(?:en\/)?(digital-art|lab)\//.exec(slug)?.[1]
    const switchTo = english
      ? { label: "العربية", slug: art ? slug.slice(3) : slug === "en/about" ? "about" : "index", lang: "ar" }
      : { label: "English", slug: art ? `en/${slug}` : slug === "about" ? "en/about" : "en/index", lang: "en" }
    return <nav class="kareem-nav" dir={english ? "ltr" : "rtl"} aria-label={english ? "Main menu" : "التنقل الرئيسي"}>
      {links.map(([label, target]) => <a href={`${root}/${target}.html`} aria-current={slug === target ? "page" : section && target.endsWith(section + "/index") ? "location" : undefined}>{label}</a>)}
      <a class="lang-switch" href={`${root}/${switchTo.slug}.html`} lang={switchTo.lang} hreflang={switchTo.lang}>{switchTo.label}</a>
    </nav>
  }
  return Navigation
}) satisfies QuartzComponentConstructor

// Profile icons in the header band, next to search and the theme toggle.
export const Social = (() => {
  const icon = (d: string) => <svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true"><path d={d} fill="currentColor" /></svg>
  const links: [string, string, string][] = [
    ["GitHub", "https://github.com/abdelkareemkobo", "M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.29-1.69-1.29-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.8 1.19 1.83 1.19 3.09 0 4.42-2.7 5.39-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5z"],
    ["LinkedIn", "https://www.linkedin.com/in/abdelkareem-elkhateb-202b6b377/", "M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.86 0-2.14 1.45-2.14 2.94v5.67H9.34V9h3.42v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.13 2.06 2.06 0 0 1 0 4.13zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z"],
    ["YouTube", "https://www.youtube.com/@abdelkareemai", "M23.5 6.2a3 3 0 0 0-2.1-2.1C19.5 3.6 12 3.6 12 3.6s-7.5 0-9.4.5A3 3 0 0 0 .5 6.2 31 31 0 0 0 0 12a31 31 0 0 0 .5 5.8 3 3 0 0 0 2.1 2.1c1.9.5 9.4.5 9.4.5s7.5 0 9.4-.5a3 3 0 0 0 2.1-2.1A31 31 0 0 0 24 12a31 31 0 0 0-.5-5.8zM9.6 15.6V8.4l6.3 3.6-6.3 3.6z"],
  ]
  const Social: QuartzComponent = () => <nav class="header-social" aria-label="Profiles">
    {links.map(([label, href, d]) => <a href={href} aria-label={label} title={label}>{icon(d)}</a>)}
  </nav>
  return Social
}) satisfies QuartzComponentConstructor
