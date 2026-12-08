import { i18n } from "../i18n"
import { FullSlug, getFileExtension, joinSegments, pathToRoot } from "../util/path"
import { CSSResourceToStyleElement, JSResourceToScriptElement } from "../util/resources"
import { googleFontHref, googleFontSubsetHref } from "../util/theme"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { unescapeHTML } from "../util/escape"
export default (() => {
  const Head: QuartzComponent = ({
    cfg,
    fileData,
    externalResources,
  }: QuartzComponentProps) => {
    const titleSuffix = cfg.pageTitleSuffix ?? ""
    // Search results cut titles near 60 characters, so long titles drop the site-name suffix.
    const baseTitle = String(fileData.frontmatter?.title ?? i18n(cfg.locale).propertyDefaults.title)
    const title =
      String(fileData.frontmatter?.seoTitle ?? (baseTitle.length + titleSuffix.length > 60 ? baseTitle : baseTitle + titleSuffix))
    const description =
      fileData.frontmatter?.socialDescription ??
      fileData.frontmatter?.description ??
      unescapeHTML(fileData.description?.trim() ?? i18n(cfg.locale).propertyDefaults.description)

    const { css, js, additionalHead } = externalResources

    const url = new URL(`https://${cfg.baseUrl ?? "example.com"}`)
    const path = url.pathname as FullSlug
    const baseDir = fileData.slug === "404" ? path : pathToRoot(fileData.slug!)
    const iconPath = joinSegments(baseDir, "static/favicon.png")

    // Url of current page
    const socialUrl = new URL(fileData.slug === "index" ? "/" : `/${fileData.slug}.html`, url).href
    const image = fileData.frontmatter?.socialImage
    const imagePath = typeof image === "string" ? image : "/static/kareem.webp"
    const ogImageDefaultPath = new URL(imagePath, new URL(`/${fileData.slug}.html`, url)).href
    const isoDate = (value: unknown) => {
      if (value === undefined || value === null) return undefined
      const date = new Date(String(value))
      return Number.isNaN(date.getTime()) ? undefined : date.toISOString()
    }
    const dated = isoDate(fileData.frontmatter?.date)
    const modified = isoDate(fileData.frontmatter?.modified ?? fileData.frontmatter?.updated) ?? dated
    const home = fileData.slug === "index"
    const language = String(fileData.frontmatter?.lang ?? "ar")
    const person = {
      "@type": "Person", "@id": `${url.origin}/#person`,
      name: "Abdelkareem Elkhateb", alternateName: "عبدالكريم الخطيب",
      url: `${url.origin}/about.html`, image: `${url.origin}/static/kareem.webp`, jobTitle: "Arabic NLP Researcher & AI Engineer",
      knowsAbout: ["Arabic natural language processing", "Text embeddings", "Semantic search", "Retrieval-augmented generation", "Arabic speech recognition", "On-device AI", "Machine learning"],
      alumniOf: { "@type": "CollegeOrUniversity", name: "Kafrelsheikh University" }, nationality: { "@type": "Country", name: "Egypt" },
      sameAs: ["https://github.com/abdelkareemkobo", "https://scholar.google.com/citations?user=lF1wxvcAAAAJ", "https://www.linkedin.com/in/abdelkareem-elkhateb-202b6b377/", "https://x.com/AbdelkareemElk1", "https://www.youtube.com/@abdelkareemai"],
    }
    const section = fileData.frontmatter?.section
    const hub = section === "til" ? { name: "ملاحظات", url: `${url.origin}/til/index.html` } : section === "blog" ? { name: "المدونة", url: `${url.origin}/blog/feed.html` } : section === "lab" ? (language.startsWith("en") ? { name: "Kobo Lab", url: `${url.origin}/en/lab/index.html` } : { name: "مختبر كوبو", url: `${url.origin}/lab/index.html` }) : undefined
    const englishPage = language.startsWith("en")
    const breadcrumbs = [{ "@type": "ListItem", position: 1, name: englishPage ? "Home" : "الرئيسية", item: url.origin + (englishPage ? "/en/index.html" : "/") }, ...(dated && hub ? [{ "@type": "ListItem", position: 2, name: hub.name, item: hub.url }] : []), { "@type": "ListItem", position: dated && hub ? 3 : 2, name: String(fileData.frontmatter?.title ?? title), item: socialUrl }]
    const schema = {
      "@context": "https://schema.org",
      "@graph": [
        ...(home ? [{ "@type": "WebSite", "@id": `${url.origin}/#website`, url: url.origin + "/", name: cfg.pageTitle, alternateName: ["Abdelkareem Elkhateb", "Kareem AI"], inLanguage: ["ar", "en"], publisher: person }, person] : []),
        { "@type": "WebPage", "@id": socialUrl + "#webpage", url: socialUrl, name: title, description, inLanguage: language, isPartOf: { "@id": `${url.origin}/#website` }, ...(home ? { mainEntity: { "@id": person["@id"] } } : {}) },
        ...(dated ? [{ "@type": "BlogPosting", "@id": socialUrl + "#article", headline: fileData.frontmatter?.title, description, image: ogImageDefaultPath, datePublished: dated, dateModified: modified, inLanguage: language, author: person, publisher: person, mainEntityOfPage: { "@id": socialUrl + "#webpage" } }] : []),
        ...(!home && fileData.slug !== "404" && fileData.slug !== "en/index" ? [{ "@type": "BreadcrumbList", itemListElement: breadcrumbs }] : []),
      ],
    }

    return (
      <head>
        <title>{title}</title>
        <meta charSet="utf-8" />
        {cfg.theme.cdnCaching && cfg.theme.fontOrigin === "googleFonts" && (
          <>
            <link rel="preconnect" href="https://fonts.googleapis.com" />
            <link rel="preconnect" href="https://fonts.gstatic.com" />
            <link rel="stylesheet" href={googleFontHref(cfg.theme)} />
            {cfg.theme.typography.title && (
              <link rel="stylesheet" href={googleFontSubsetHref(cfg.theme, cfg.pageTitle)} />
            )}
          </>
        )}
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <link rel="canonical" href={socialUrl} />
        <link rel="alternate" type="application/rss+xml" title="جميع كتابات عبدالكريم" href={`${baseDir}/index.xml`} />
        <link rel="alternate" type="application/rss+xml" title="مدونة عبدالكريم" href={`${baseDir}/blog/feed.xml`} />
        <link rel="alternate" type="application/rss+xml" title="ملاحظات عبدالكريم" href={`${baseDir}/til/index.xml`} />
        {fileData.frontmatter?.series === "embedding" && <link rel="alternate" type="application/rss+xml" title="Embedding Models & Vector Search" href={`${baseDir}/blog/posts/nlp/embedding_world/index.xml`} />}
        {(language.startsWith("ar")
          ? ["ibm-plex-sans-arabic-arabic-400-normal", "ibm-plex-sans-arabic-arabic-700-normal"]
          : ["ibm-plex-sans-arabic-latin-400-normal", "jetbrains-mono-latin-500-normal"]
        ).map(font => <link rel="preload" href={`${baseDir}/static/fonts/${font}.woff2`} as="font" type="font/woff2" crossOrigin="anonymous" />)}
        {(() => {
          const pairs: Record<string, [string, string]> = { "index": ["/", "/en/index.html"], "en/index": ["/", "/en/index.html"], "about": ["/about.html", "/en/about.html"], "en/about": ["/about.html", "/en/about.html"], "blog/snapdragon-x2-cohere-transcribe-2-lossless": ["/blog/snapdragon-x2-cohere-transcribe-2-lossless-ar.html", "/blog/snapdragon-x2-cohere-transcribe-2-lossless.html"], "blog/snapdragon-x2-cohere-transcribe-2-lossless-ar": ["/blog/snapdragon-x2-cohere-transcribe-2-lossless-ar.html", "/blog/snapdragon-x2-cohere-transcribe-2-lossless.html"] }
          const pair = pairs[String(fileData.slug)]
          return pair ? <>
            <link rel="alternate" hrefLang="ar" href={url.origin + pair[0]} />
            <link rel="alternate" hrefLang="en" href={url.origin + pair[1]} />
            <link rel="alternate" hrefLang="x-default" href={url.origin + pair[0]} />
          </> : null
        })()}
        <link rel="apple-touch-icon" href={`${baseDir}/static/icon.png`} />
        <meta name="robots" content={
          // Auto-generated folder listings and tag pages are thin duplicates: keep them out of search, follow their links.
          fileData.slug === "404" || String(fileData.slug).startsWith("tags/") || String(fileData.slug) === "tags" || (String(fileData.slug).endsWith("/index") && fileData.frontmatter?.publish !== true)
            ? "noindex, follow" : "max-image-preview:large"} />
        {schema && <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(schema).replace(/</g, "\\u003c") }} />}

        <meta property="og:site_name" content={cfg.pageTitle}></meta>
        <meta property="og:title" content={title} />
        <meta property="og:type" content={dated ? "article" : "website"} />
        {dated && <meta property="article:published_time" content={dated} />}
        {dated && <meta property="article:modified_time" content={modified} />}
        <meta property="og:locale" content={String(fileData.frontmatter?.lang ?? "ar").startsWith("ar") ? "ar_AR" : "en_US"} />
        <meta name="twitter:creator" content="@AbdelkareemElk1" />
        <meta name="twitter:card" content="summary_large_image" />
        <meta name="twitter:title" content={title} />
        <meta name="twitter:description" content={description} />
        <meta property="og:description" content={description} />
        <meta property="og:image:alt" content={String(fileData.frontmatter?.title ?? cfg.pageTitle)} />
        <meta name="twitter:image:alt" content={String(fileData.frontmatter?.title ?? cfg.pageTitle)} />

        {(
          <>
            <meta property="og:image" content={ogImageDefaultPath} />
            <meta property="og:image:url" content={ogImageDefaultPath} />
            <meta name="twitter:image" content={ogImageDefaultPath} />
            <meta
              property="og:image:type"
              content={`image/${(getFileExtension(ogImageDefaultPath) ?? ".png").slice(1).replace("jpg", "jpeg")}`}
            />
          </>
        )}

        {cfg.baseUrl && (
          <>
            <meta property="twitter:domain" content={cfg.baseUrl}></meta>
            <meta property="og:url" content={socialUrl}></meta>
            <meta property="twitter:url" content={socialUrl}></meta>
          </>
        )}

        <link rel="icon" href={iconPath} />
        <meta name="description" content={description} />
        <meta name="generator" content="Quartz" />

        {css.map((resource) => CSSResourceToStyleElement(resource, true))}
        {js
          .filter((resource) => resource.loadTime === "beforeDOMReady")
          .map((res) => JSResourceToScriptElement(res, true))}
        {additionalHead.map((resource) => {
          if (typeof resource === "function") {
            return resource(fileData)
          } else {
            return resource
          }
        })}
      </head>
    )
  }

  return Head
}) satisfies QuartzComponentConstructor
