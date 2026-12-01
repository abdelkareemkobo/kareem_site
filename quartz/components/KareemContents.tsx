import { QuartzComponent, QuartzComponentConstructor } from "./types"

const hasToc = (fileData: any) => fileData.toc?.length && fileData.frontmatter?.toc !== false && !fileData.frontmatter?.listing && !["index", "en/index"].includes(String(fileData.slug))
const label = (fileData: any) => String(fileData.frontmatter?.lang ?? "ar").startsWith("en") ? "On this page" : "في هذه الصفحة"
const entries = (fileData: any) => <ol>{fileData.toc.map((entry: any) => <li class={`depth-${entry.depth}`}><a href={`#${entry.slug}`}>{entry.text}</a></li>)}</ol>

// Collapsed contents above the article; shown on narrow screens only.
export default (() => {
  const Contents: QuartzComponent = ({ fileData }) => {
    if (!hasToc(fileData)) return null
    const en = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
    return <details class="kareem-contents" dir={en ? "ltr" : "rtl"}>
      <summary>{label(fileData)}</summary>
      {entries(fileData)}
    </details>
  }
  return Contents
}) satisfies QuartzComponentConstructor

// Always-visible contents beside the article on wide screens, highlighting the current section.
export const SideContents = (() => {
  const Side: QuartzComponent = ({ fileData }) => {
    if (!hasToc(fileData)) return null
    const en = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
    return <nav class="toc-side side-col" dir={en ? "ltr" : "rtl"} aria-label={label(fileData)}>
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
      const mark = (id) => { for (const [key, a] of links) a.toggleAttribute('aria-current', key === id); };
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
    if (!["blog", "til"].includes(String(fileData.frontmatter?.section)) || fileData.frontmatter?.listing) return null
    const en = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
    const recent = allFiles
      .filter(f => f.slug !== fileData.slug && f.frontmatter?.publish === true && !f.frontmatter?.listing && f.frontmatter?.section === "blog" && f.frontmatter?.date)
      .sort((a, b) => String(b.frontmatter?.date).localeCompare(String(a.frontmatter?.date)))
      .slice(0, 6)
    if (!recent.length) return null
    return <nav class="recent-side side-col" dir={en ? "ltr" : "rtl"} aria-label={en ? "Recent posts" : "أحدث المقالات"}>
      <p class="toc-side-title">{en ? "Recent posts" : "أحدث المقالات"}</p>
      <ol>{recent.map(f => <li><a href={`/${f.slug}.html`} dir={String(f.frontmatter?.lang ?? "ar").startsWith("en") ? "ltr" : "rtl"}>{f.frontmatter?.title}</a></li>)}</ol>
      <a class="recent-all" href={en ? "/blog/feed.html#en" : "/blog/feed.html"}>{en ? "All posts →" : "كل المقالات ←"}</a>
    </nav>
  }
  return Recent
}) satisfies QuartzComponentConstructor
