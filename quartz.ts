import { loadQuartzConfig, loadQuartzLayout } from "./quartz/plugins/loader/config-loader"
import { PageTypeDispatcher } from "./quartz/plugins/pageTypes/dispatcher"
import Navigation from "./quartz/components/KareemNavigation"
import { telegramURL } from "./quartz/components/KareemTelegram"
import Listing from "./quartz/components/KareemListing"
import Contents, { SideContents, RecentSide } from "./quartz/components/KareemContents"
import Tags, { isTopic, tagLabel } from "./quartz/components/KareemTags"
import ArticleEnd from "./quartz/components/KareemArticleEnd"
import Home from "./quartz/components/KareemHome"
import DigitalArt, { DigitalArtGallery, isDigitalArtGallery } from "./quartz/components/KareemDigitalArt"
import Lab, { LabGallery, isLabHub } from "./quartz/components/KareemLab"
import BacklinkTree from "./quartz/components/KareemBacklinks"
import { QuartzComponent } from "./quartz/components/types"
import { h, cloneElement } from "preact"
import { QuartzPageTypePluginInstance } from "./quartz/plugins/types"

const config = await loadQuartzConfig({ analytics: process.env.KAREEM_PRODUCTION === "1" ? { provider: "google", tagId: "G-XFPC3M9TMG" } : null })
export const layout = await loadQuartzLayout()
for (const entry of config.plugins.pageTypes ?? []) if (entry.layout === "tag") {
  const pageType = entry as QuartzPageTypePluginInstance
  pageType.body = Tags
  const generate = pageType.generate
  if (generate) pageType.generate = args => generate(args).map(page => {
    const title = tagLabel(page.slug.replace(/^tags\/?/, ""))
    return { ...page, title, data: { ...page.data, frontmatter: { ...page.data.frontmatter, title, tags: [], lang: "ar", dir: "rtl", comments: false, description: `تصفّح مقالات عبدالكريم الخطيب وتجاربه وملاحظاته حول ${title}.` } } }
  })
}
const folderPage = config.plugins.pageTypes?.find(entry => entry.layout === "folder")
const contentPage = config.plugins.pageTypes?.find(entry => entry.layout === "content")
// These pages are composed from site data, not a second Markdown introduction.
const isHub = (slug: string) => /^(?:en\/)?(?:index|publish)$/.test(slug) || slug === "blog/feed" || isLabHub(slug)
if (contentPage) {
  const body = contentPage.body
  contentPage.body = options => {
    const content = body(options)
    return Object.assign(((props) => isHub(String(props.fileData.slug)) ? null : content(props)) as QuartzComponent, content)
  }
}
if (folderPage && contentPage) {
  const folderBody = folderPage.body
  folderPage.body = options => {
    const folder = folderBody(options)
    const content = contentPage.body(undefined)
    // Curated indexes supply their own links instead of the automatic folder tree.
    return Object.assign(((props) => isDigitalArtGallery(String(props.fileData.slug)) || isHub(String(props.fileData.slug)) || props.fileData.frontmatter?.listing
      ? content(props) : folder(props)) as QuartzComponent, folder)
  }
}
const navigation = Navigation()
navigation.afterDOMLoaded = `(() => {
  const system = matchMedia("(prefers-color-scheme: dark)");
  window.kareemApplyTheme = () => {
    const mode = localStorage.getItem("theme") ?? "light";
    const theme = mode === "auto" ? (system.matches ? "dark" : "light") : mode;
    document.documentElement.setAttribute("saved-theme", theme);
    document.body.classList.remove("theme-light", "theme-dark");
    document.body.classList.add("theme-" + theme);
    const ar = document.documentElement.lang.startsWith("ar");
    const names = ar ? { light: "الوضع الفاتح", dark: "الوضع الداكن", auto: "تلقائي حسب النظام" } : { light: "Light theme", dark: "Dark theme", auto: "Auto (system)" };
    for (const button of document.querySelectorAll("button.darkmode")) { button.dataset.mode = mode; button.title = names[mode]; button.setAttribute("aria-label", names[mode]); }
    document.dispatchEvent(new CustomEvent("themechange", { detail: { theme } }));
  };
  window.kareemApplyTheme();
  if (window.kareemHeaderReady) return;
  window.kareemHeaderReady = true;
  for (const explorer of document.querySelectorAll(".explorer")) {
    explorer.classList.add("collapsed");
    explorer.setAttribute("aria-expanded", "false");
    const button = explorer.querySelector(".mobile-explorer");
    button?.classList.remove("hide-until-loaded");
    button?.setAttribute("aria-expanded", "false");
  }
  document.addEventListener("nav", () => window.kareemApplyTheme());
  system.addEventListener("change", () => { if (localStorage.getItem("theme") === "auto") window.kareemApplyTheme(); });
  document.addEventListener("click", event => {
    const target = event.target instanceof Element ? event.target : null;
    if (target?.closest("button.darkmode")) {
      const shown = document.documentElement.getAttribute("saved-theme") === "dark" ? "dark" : "light";
      localStorage.setItem("theme", shown === "dark" ? "light" : "dark");
      window.kareemApplyTheme();
    }
    const toggle = target?.closest(".explorer-toggle");
    const explorer = toggle?.closest(".explorer");
    if (explorer) {
      const closed = explorer.classList.toggle("collapsed");
      explorer.setAttribute("aria-expanded", String(!closed));
      toggle.setAttribute("aria-expanded", String(!closed));
      document.documentElement.classList.toggle("mobile-no-scroll", !closed);
      if (!closed) document.dispatchEvent(new CustomEvent("explorer-open", { detail: { url: document.body.dataset.slug } }));
    }
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    for (const explorer of document.querySelectorAll('.explorer[aria-expanded="true"]')) {
      explorer.classList.add("collapsed"); explorer.setAttribute("aria-expanded", "false");
      explorer.querySelector(".explorer-toggle")?.setAttribute("aria-expanded", "false");
    }
    document.documentElement.classList.remove("mobile-no-scroll");
  });
})();`
const listing = Listing()
const articleEnd = ArticleEnd()
const home = Home()
const digitalArt = DigitalArt()
const lab = Lab()
const backlinkTree = BacklinkTree()
const contents = Contents()
const sideContents = SideContents()
const recentSide = RecentSide()
const metadataWrappers = new Map<QuartzComponent, QuartzComponent>()
const uiWrappers = new Map<QuartzComponent, QuartzComponent>()
function adaptUI(component: QuartzComponent): QuartzComponent {
  if (uiWrappers.has(component)) return uiWrappers.get(component)!
  const earlyScripts = Array.isArray(component.beforeDOMLoaded) ? component.beforeDOMLoaded : component.beforeDOMLoaded ? [component.beforeDOMLoaded] : []
  // The toolbar bundles Quartz's system-theme listener. Only the site's toggle
  // owns the saved preference; set it before first paint on every route.
  component.beforeDOMLoaded = earlyScripts.map(script =>
    script.includes("saved-theme") && script.includes("prefers-color-scheme")
      ? `(() => {
          const mode = localStorage.getItem("theme") ?? "light";
          const dark = mode === "dark" || (mode === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
          document.documentElement.setAttribute("saved-theme", dark ? "dark" : "light");
        })();`
      : script)
  const scripts = Array.isArray(component.afterDOMLoaded) ? component.afterDOMLoaded : component.afterDOMLoaded ? [component.afterDOMLoaded] : []
  component.afterDOMLoaded = scripts.map(original => {
    if (original.includes("[Graph]")) {
      const replacements = [
        ['text:iu.text,style:{fontSize:We*15,fill:ze,fontFamily:Ne}', 'text:_.classList.contains("global-graph-container")&&iu.text.length>44?iu.text.slice(0,43)+"…":iu.text,style:{fontSize:We*15,fill:ze,fontFamily:"Arial",wordWrap:true,wordWrapWidth:170,align:"center"}'],
        ['return 2+Math.sqrt(l)}).iterations(3)', 'return _.classList.contains("global-graph-container")?48:2+Math.sqrt(l)}).iterations(3)'],
        ['var nu=new a.Container', `await document.fonts.load('14px "Kareem UI"');var nu=new a.Container`],
        ['ou.on("tick",function(){})', 'ou.on("tick",function(){if(_.classList.contains("global-graph-container")){for(var node of ru){node.x=Math.max(-O/2+100,Math.min(O/2-100,node.x));node.y=Math.max(-G/2+160,Math.min(G/2-35,node.y))}}})'],
        ['var le=!1;function se()', 'var labelFrame=0;var le=!1;function se()'],
        ['for(var i=0;i<I.length;i++){var C=I[i]', 'if(_.classList.contains("global-graph-container")&&++labelFrame%4===0){var occupied=[];for(var visible of P){if(_u===visible.simulationData.id){visible.label.alpha=1;continue}var box=visible.label.getBounds();var overlaps=occupied.some(function(other){return box.x<other.x+other.width+8&&box.x+box.width+8>other.x&&box.y<other.y+other.height+6&&box.y+box.height+6>other.y});visible.label.alpha=overlaps?0:.9;if(!overlaps)occupied.push(box)}}for(var i=0;i<I.length;i++){var C=I[i]'],
        ['ee=h(Z.getPropertyValue("--lightgray").trim(),"#d4d4d4")', 'ee=h(document.documentElement.getAttribute("saved-theme")==="dark"?"#536576":"#c8d2dd","#c8d2dd")'],
        ['Du.alpha=0', 'Du.alpha=_.classList.contains("global-graph-container")?.9:0'],
        ['F=Math.max((l-1)/3.75,0)', 'F=_.classList.contains("global-graph-container")?Math.min(1,Math.max(.75,(l-1)/3.75)):Math.max((l-1)/3.75,0)'],
        ['Wu(F.id),T=C.alpha,Eu||Au()', 'Wu(F.id),T=C.alpha,C.text=F.text,Eu||Au()'],
        ['Wu(null),C.alpha=T,Eu||Au()', 'Wu(null),C.text=_.classList.contains("global-graph-container")&&F.text.length>44?F.text.slice(0,43)+"…":F.text,C.alpha=T,Eu||Au()'],
      ]
      let graphScript = original.replaceAll("await fetchData", "await fetchNavigationData")
      for (const [before, after] of replacements) {
        if (!graphScript.includes(before)) throw new Error("Graph plugin changed; review readable labels")
        graphScript = graphScript.replaceAll(before, after)
      }
      return graphScript + `;(() => { const enhance = () => { for (const panel of document.querySelectorAll('.global-graph-container')) { if (!panel.querySelector('canvas') || panel.querySelector('.graph-help')) continue; const help = document.createElement('div'); help.className = 'graph-help'; help.innerHTML = '<strong>استكشف الملاحظات</strong><span>اسحب للتحريك · مرّر للتكبير · اضغط على ملاحظة لفتحها</span>'; const close = document.createElement('button'); close.className = 'graph-close'; close.type = 'button'; close.setAttribute('aria-label', 'إغلاق خريطة الروابط'); close.textContent = '×'; close.addEventListener('click', () => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))); panel.append(help, close); } }; enhance(); new MutationObserver(enhance).observe(document.body, { childList: true, subtree: true }); document.addEventListener('nav', enhance); })();`
    }
    if (original.includes("[Explorer]")) {
      // The drawer starts closed on both desktop and mobile. Don't fetch the
      // navigation index or build the tree until the reader opens it.
      const startup = 'document.addEventListener("nav",L);document.addEventListener("render",L);'
      if (!original.includes(startup)) throw new Error("Explorer plugin changed; review drawer initialization")
      return original.replaceAll("await fetchData", "await fetchNavigationData")
        .replace('l.addEventListener("click",o),s.push(()=>l.removeEventListener("click",o))', "")
        .replace('n.checkVisibility&&n.checkVisibility()&&(t.classList.add("collapsed")', 'n.checkVisibility&&n.checkVisibility()&&t.getAttribute("aria-expanded")!=="true"&&(t.classList.add("collapsed")')
        .replace(startup, `document.addEventListener("explorer-open", async event => {
          const tree = document.querySelector(".explorer-ul");
          if (!tree || tree.hasAttribute("aria-busy") || tree.querySelector("a")) return;
          tree.setAttribute("aria-busy", "true");
          try { await L(event) } finally { tree.removeAttribute("aria-busy") }
        });`)
    }
    // Flex groups copy their children's scripts when the layout is constructed.
    if (!original.includes('async function Mn(){Ai(),await Ti(),await wi(),Li()}')) return original
    const replacements = [
      ["Ai(),await Ti(),await wi(),Li()", "Ai(),await wi(),Li()"],
      ["W=_=>{Me=_", "W=_=>{Ti().catch(console.error);Me=_"],
      ["nt=async _=>{let A=_.target.value", "nt=async _=>{await Ti();let A=_.target.value"],
      ...([['"Search results"', '"نتائج البحث"'], ['"Tag suggestions"', '"وسوم مقترحة"'],
      ['"No results."', '"لا توجد نتائج"'], ['"Try another search term?"', '"جرّب كلمات أخرى"'],
      ['"No matching tags"', '"لا توجد وسوم مطابقة"'], ['"Filter by tag"', '"تصفية حسب الوسم"'],
      // Arabic on Arabic pages, the plugin's English on English pages.
      ] as const).map(([en, ar]) => [en, `(document.documentElement.lang.startsWith("ar")?${ar}:${en})`]),
    ]
    // The pinned plugin bundles FlexSearch and an unused Preact runtime before
    // its browser UI. Keep the UI synchronous (especially focus on mobile).
    const uiStart = original.indexOf('function _i(){return typeof document>"u"?"":document.body?.dataset?.basepath??""}')
    if (uiStart < 0 || !original.startsWith("var Rn=Object.create;") ||
        !original.includes("le=new ln.Document(")) {
      throw new Error("Search plugin changed; review the deferred engine boundary")
    }
    let script = original.slice(uiStart).replace("le=new ln.Document(", "le,createIndex=ln=>new ln.Document(")
    for (const [before, after] of replacements) {
      if (!script.includes(before) && before.includes("=")) throw new Error(`Search plugin changed; review site adaptation: ${before}`)
      script = script.replaceAll(before, after)
    }
    // Indexing is shared by clicks and keystrokes, including slow first searches.
    const initialization = "var Rt=!1;async function Ti(){Rt||(Z=await bi(),await ki(),Rt=!0)}"
    if (!script.includes(initialization)) throw new Error("Search plugin changed; review deferred indexing")
    script = script.replace(initialization, `var Rt=false,siteSearchReady;
      function Ti(){
        return siteSearchReady ??= Promise.all([bi(), import("flexsearch")]).then(async ([data, engine]) => {
          Z = data;
          le = createIndex(engine);
          await ki();
          Rt = true;
        }).catch(e => { siteSearchReady = undefined; throw e })
      }`)
    return script
  })
  let adapted = component
  if (component.name === "Comments") {
    adapted = Object.assign(((props) => String(props.fileData.slug).startsWith("tags/") ? null : component(props)) as QuartzComponent, component)
  }
  if (component.name === "ArticleTitle") {
    adapted = Object.assign(((props) => {
      const slug = String(props.fileData.slug)
      if (isHub(slug)) return null
      if (slug.startsWith("tags/")) return h("h1", { class: "article-title", dir: "rtl" }, tagLabel(slug.slice(5)))
      // Keep numeric ranges and their units in reading order inside Arabic headlines.
      const title = props.fileData.frontmatter?.title
      if (title && /\p{Script=Arabic}/u.test(title)) {
        const parts = title.split(/(\d+(?:\.\d+)?[×%]?[-–]\d+(?:\.\d+)?[×%]?)/)
        if (parts.length > 1) return h("h1", { class: "article-title", dir: "rtl" },
          parts.map((part, i) => i % 2 ? h("bdi", { dir: "ltr" }, part) : part))
      }
      return component(props)
    }) as QuartzComponent, component)
  }
  if (component.name === "Footer") {
    adapted = Object.assign(((props) => {
      const footer = component(props)
      if (!footer) return null
      const en = String(props.fileData.frontmatter?.lang ?? "ar").startsWith("en")
      const links: [string, string][] = [
        [en ? "Email" : "البريد", "mailto:kareem01095134688@gmail.com"],
        ["LinkedIn", "https://www.linkedin.com/in/abdelkareem-elkhateb-202b6b377/"],
        ["GitHub", "https://github.com/abdelkareemkobo"],
        ["Google Scholar", "https://scholar.google.com/citations?user=lF1wxvcAAAAJ"],
        ["YouTube", "https://www.youtube.com/@abdelkareemai"],
        ["Telegram", telegramURL],
        ["RSS", "/index.xml"],
      ]
      return cloneElement(footer, { dir: en ? "ltr" : "rtl", class: "kareem-footer" }, [
        h("ul", { class: "footer-links" }, [
          [en ? "Short notes" : "ملاحظات قصيرة", en ? "/til/index.html#en" : "/til/index.html"],
          [en ? "Research" : "الأبحاث", "/papers.html"],
          [en ? "Digital art" : "الفن الرقمي", en ? "/en/digital-art/index.html" : "/digital-art/index.html"],
        ].map(([label, href]) => h("li", null, h("a", { href }, label)))),
        h("p", { class: "footer-name" }, en ? "Abdelkareem Elkhateb — AI engineer & Arabic NLP researcher" : "عبدالكريم الخطيب — مهندس ذكاء اصطناعي وباحث في معالجة اللغة العربية"),
        h("ul", { class: "footer-links" }, links.map(([label, href]) => h("li", null, h("a", { href }, label)))),
        en
          ? h("p", { class: "kareem-support", dir: "ltr", lang: "en" }, "Built with care · Open benchmarks & Arabic NLP")
          : h("p", { class: "kareem-support", dir: "rtl", lang: "ar" }, "يمكنك دعمي بدعوة صادقة!"),
      ])
    }) as QuartzComponent, component)
  }
  if (component.name === "Breadcrumbs" || (component.name === "ConditionalRender" && String(component.css ?? "").includes(".breadcrumb-container"))) {
    // English trails start at the English homepage instead of the Arabic root crumb.
    adapted = Object.assign(((props) => {
      let crumbs: any = component(props)
      const en = String(props.fileData.frontmatter?.lang ?? "ar").startsWith("en")
      if (en && typeof crumbs?.type === "function") crumbs = crumbs.type(crumbs.props) // unwrap the not-index condition
      if (!en || !crumbs || !Array.isArray(crumbs.props?.children)) return crumbs
      if (crumbs.props.children.length < 3) return null // the English homepage needs no trail
      return cloneElement(crumbs, { dir: "ltr" }, crumbs.props.children.slice(1))
    }) as QuartzComponent, component)
  }
  if (component.name === "ExplorerComponent" || component.name === "Explorer") {
    // The explorer's mapFn ships in the HTML; English pages get English folder labels.
    const englishMap = `(node) => { if (node.isFolder) { const names = { blog: "Blog", posts: "Posts", til: "TIL", tils: "Notes", courses: "Courses", ds_and_algo: "Data structures & algorithms", dspy: "DSPy", fl: "Federated learning", life_style: "Life & work", math: "Math", minishlab: "MinishLab", ml_life: "Working in ML", mteb_encoding: "Embedding benchmarks", nlp: "NLP", embedding_world: "Embeddings & vector search", sparse_embedding: "Sparse embeddings", on_device: "On-device AI", products_reviews: "Hardware reviews", seo: "SEO", speech_recognition: "Speech recognition", tools_reviews: "Tool reviews", voice: "Voice", lab: "Kobo Lab" }; node.displayName = names[node.slugSegment] ?? node.displayName; } else { const titles = { papers: "Papers", publish: "Projects", about: "About", "blog/feed": "Blog", "til/index": "TIL" }; node.displayName = titles[node.slug] ?? node.displayName; } return node; }`
    adapted = Object.assign(((props) => {
      const explorer: any = component(props)
      const en = String(props.fileData.frontmatter?.lang ?? "ar").startsWith("en")
      const fns = explorer?.props?.["data-data-fns"]
      if (!en || typeof fns !== "string") return explorer
      return cloneElement(explorer, { "data-data-fns": JSON.stringify({ ...JSON.parse(fns), mapFn: englishMap }) })
    }) as QuartzComponent, component)
  }
  if (component.name === "Backlinks") {
    adapted = Object.assign(((props) => {
      const links = component(props)
      if (!links) return null
      const english = String(props.fileData.frontmatter?.lang ?? "ar").startsWith("en")
      return h("section", { class: "kareem-backlinks" }, h("h2", null, english ? "Pages linking here" : "صفحات تشير إلى هذه الملاحظة"), links)
    }) as QuartzComponent, component)
  }
  if (component.name === "Graph" && component.afterDOMLoaded) {
    const script = (component.afterDOMLoaded as string[]).join("\n")
    adapted = Object.assign(((props) => h("section", { class: "kareem-graph" }, component(props))) as QuartzComponent, component)
    adapted.afterDOMLoaded = script
    component.afterDOMLoaded = adapted.afterDOMLoaded
  }
  uiWrappers.set(component, adapted)
  return adapted
}
for (const slots of [layout.defaults, ...Object.values(layout.byPageType)]) {
  if (slots.footer) slots.footer = adaptUI(slots.footer)
  for (const position of ["left", "right", "beforeBody", "afterBody", "header"] as const) slots[position] = slots[position]?.map(adaptUI)
  if (slots.left?.length) slots.left = [navigation, ...slots.left.filter(component => component.name !== "PageTitle")]
  slots.right = slots.right?.filter(component => component.name !== "TableOfContents")
  slots.right = [sideContents, recentSide, ...(slots.right ?? []).filter(component => component.name !== "Backlinks")]
  // Topics are useful for further reading, not a prerequisite to starting a post.
  const before = slots.beforeBody ?? []
  const topics = before.filter(component => component.name === "TagList").map(component =>
    Object.assign(((props) => {
      const { fileData } = props
      const meta = fileData.frontmatter
      if (!meta?.tags?.length) return null
      const tags = meta.tags.filter(isTopic)
      if (!tags.length) return null
      return component({ ...props, fileData: { ...fileData, frontmatter: { ...meta, tags } } })
    }) as QuartzComponent, component))
  slots.beforeBody = [...before.filter(component => component.name !== "TagList"), contents, home, digitalArt, lab]
  slots.afterBody = [DigitalArtGallery, LabGallery, listing, articleEnd, ...topics, backlinkTree, ...(slots.afterBody ?? [])]
  slots.beforeBody = slots.beforeBody?.map(component => {
    if (component.name !== "ContentMetadata") return component
    let wrapped = metadataWrappers.get(component)
    if (!wrapped) {
      // Own date + reading time: one digit style, with a separator between them.
      wrapped = Object.assign(((props) => {
        if (isHub(String(props.fileData.slug))) return null
        const raw = props.fileData.frontmatter?.date
        if (!raw) return null
        const en = String(props.fileData.frontmatter?.lang ?? "ar").startsWith("en")
        const date = new Date(String(raw))
        const words = String(props.fileData.text ?? "").split(/\s+/).filter(Boolean).length
        const minutes = Math.max(1, Math.round(words / 200))
        const dateText = isNaN(date.getTime()) ? String(raw) : date.toLocaleDateString(en ? "en-US" : "ar-EG-u-nu-latn", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" })
        const readText = en ? `${minutes} min read` : minutes === 1 ? "دقيقة للقراءة" : minutes === 2 ? "دقيقتان للقراءة" : `${minutes} ${minutes <= 10 ? "دقائق" : "دقيقة"} للقراءة`
        return h("p", { class: "content-meta", dir: en ? "ltr" : "rtl" }, h("time", { dateTime: isNaN(date.getTime()) ? undefined : date.toISOString().slice(0, 10) }, dateText), h("span", { class: "meta-sep", "aria-hidden": "true" }, " · "), h("span", null, readText))
      }) as QuartzComponent, component)
      metadataWrappers.set(component, wrapped)
    }
    return wrapped
  })
}
config.plugins.emitters = config.plugins.emitters.filter(e => e.name !== "PageTypeDispatcher")
config.plugins.emitters.push(PageTypeDispatcher(layout))
export default config
