import fs from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import sharp from 'sharp'
import { Features, transform } from 'lightningcss'
import { fromHtml } from 'hast-util-from-html'
import { toHtml } from 'hast-util-to-html'
import { visit } from 'unist-util-visit'
import { fieldCovers } from './field-covers.mjs'

// Compile the page-specific sheets too: older browsers otherwise drop nested rules.
function minifyCSS(code, filename) {
  return transform({ filename, code, minify: true, include: Features.Nesting }).code
}

async function allFiles(dir) {
  const entries = await fs.readdir(dir, { withFileTypes: true })
  return (await Promise.all(entries.map(e => e.isDirectory() ? allFiles(path.join(dir, e.name)) : path.join(dir, e.name)))).flat()
}

export async function optimizeOutput(output) {
  const paths = new Set((await allFiles(output)).map(file => path.relative(output, file).split(path.sep).join('/')))
  const assetVersions = new Map()
  const inlineStyles = new Map()
  for (const name of paths) {
    if (/^(?:index\.css|static\/[^/]+\.css|(?:pre|post)script\.js)$/.test(name)) {
      const file = path.join(output, name)
      let bytes = await fs.readFile(file)
      if (name.startsWith('static/')) {
        bytes = minifyCSS(bytes, name)
        await fs.writeFile(file, bytes)
      }
      assetVersions.set(name, createHash('sha256').update(bytes).digest('hex').slice(0, 16))
    }
  }
  const localURL = (ref, file) => {
    try {
      const url = new URL(ref, `https://kareemai.com/${file}`)
      if (url.origin !== 'https://kareemai.com') return null
      const relative = decodeURIComponent(url.pathname.slice(1))
      if (relative.split('/').includes('..')) return null
      return { url, relative }
    } catch { return null }
  }
  const media = new Map()
  async function imageInfo(relative) {
    if (media.has(relative)) return media.get(relative)
    const bytes = await fs.readFile(path.join(output, relative))
    let meta
    try { meta = await sharp(bytes, { animated: true }).metadata() } catch { return null }
    if (!meta.width || !meta.height) return null
    const info = { width: meta.autoOrient?.width ?? meta.width, height: meta.pageHeight ?? meta.autoOrient?.height ?? meta.height, variants: [] }
    media.set(relative, info)
    if (meta.pages > 1 || !['png', 'jpeg', 'webp', 'avif'].includes(meta.format) || bytes.length < 80000) return info
    const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 24)
    for (const width of [480, 960, 1440]) {
      if (width > info.width) continue
      const encoded = await sharp(bytes).rotate().resize({ width, withoutEnlargement: true }).webp({ quality: 80, effort: 5 }).toBuffer()
      if (encoded.length >= bytes.length * 0.85) continue
      const asset = `assets/responsive/${hash}-${width}.webp`
      await fs.mkdir(path.dirname(path.join(output, asset)), { recursive: true })
      await fs.writeFile(path.join(output, asset), encoded)
      info.variants.push({ file: asset, width })
    }
    return info
  }
  // List thumbnails are shown at 128×96; a 256×192 crop keeps them sharp on retina screens.
  const thumbs = new Map()
  async function thumbnail(relative) {
    if (thumbs.has(relative)) return thumbs.get(relative)
    let result = null
    try {
      const bytes = await fs.readFile(path.join(output, relative))
      const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 24)
      const asset = `assets/thumbs/${hash}-256x192.webp`
      await fs.mkdir(path.join(output, 'assets/thumbs'), { recursive: true })
      await fs.writeFile(path.join(output, asset), await sharp(bytes, { animated: false }).rotate().resize(256, 192, { fit: 'cover', position: 'attention' }).webp({ quality: 72, effort: 5 }).toBuffer())
      result = asset
    } catch {}
    thumbs.set(relative, result)
    return result
  }
  const renderCover = fieldCovers(output)
  const cards = new Map()
  async function socialCard(relative) {
    if (cards.has(relative)) return cards.get(relative)
    let result = null
    try {
      const bytes = await fs.readFile(path.join(output, relative))
      const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 24)
      const asset = `assets/og/${hash}-1200x630.jpg`
      await fs.mkdir(path.join(output, 'assets/og'), { recursive: true })
      await fs.writeFile(path.join(output, asset), await sharp(bytes, { animated: false }).rotate().flatten({ background: '#f1efe6' }).resize(1200, 630, { fit: 'cover', position: 'attention' }).jpeg({ quality: 82, mozjpeg: true }).toBuffer())
      result = asset
    } catch {}
    cards.set(relative, result)
    return result
  }
  const mark = 'static/field/star.svg'
  if (paths.has(mark)) {
    await sharp(path.join(output, mark)).resize(48, 48).png().toFile(path.join(output, 'static/favicon.png'))
  }
  const searchFile = path.join(output, 'static/contentIndex.json')
  const search = JSON.parse(await fs.readFile(searchFile, 'utf8'))
  const navigation = {}
  for (const [slug, data] of Object.entries(search)) {
    delete data.richContent
    navigation[slug] = { slug: data.slug, title: data.title, links: data.links, tags: data.tags }
  }
  await fs.writeFile(searchFile, JSON.stringify(search))
  await fs.writeFile(path.join(output, 'static/navigationIndex.json'), JSON.stringify(navigation))

  for (const file of paths) {
    if (!file.endsWith('.html')) continue
    const target = path.join(output, file)
    const tree = fromHtml(await fs.readFile(target, 'utf8'))
    const images = []
    let hasMath = false
    let hasMermaid = false
    let hasCode = false
    const og = new Map()
    visit(tree, 'element', node => {
      const p = node.properties
      if (node.tagName === 'meta' && p.property?.startsWith('og:')) og.set(p.property, p)
      for (const key of node.tagName === 'link' ? ['href'] : node.tagName === 'script' ? ['src'] : []) {
        const local = localURL(p[key], file)
        if (local && assetVersions.has(local.relative)) p[key] = `/${local.relative}?v=${assetVersions.get(local.relative)}`
      }
      if (Array.isArray(p.className) && p.className.includes('katex')) hasMath = true
      if (Array.isArray(p.className) && p.className.includes('mermaid')) hasMermaid = true
      if (node.tagName === 'pre') hasCode = true
      if (node.tagName === 'img' && typeof p.src === 'string') images.push(node)
      if (node.tagName === 'iframe') p.loading ??= 'lazy'
      // Point server-rendered links directly to the same URLs used by canonicals.
      if (node.tagName === 'a' && typeof p.href === 'string' && !p.href.startsWith('#')) {
        const local = localURL(p.href, file)
        if (!local) return
        let page = local.relative
        if (!page || page === 'index' || page === 'index.html') page = ''
        else if (paths.has(page + '.html')) page += '.html'
        else if (page.endsWith('/') && paths.has(page + 'index.html')) page += 'index.html'
        else if (!paths.has(page) && paths.has(page + '/index.html')) page += '/index.html'
        if (page === '' || page.endsWith('.html') && paths.has(page)) p.href = '/' + page + local.url.search + local.url.hash
      }
    })
    // Quartz injects plugin styles and scripts even on pages without the feature.
    visit(tree, 'element', (node, index, parent) => {
      const { tagName, properties: p } = node
      if (tagName !== 'link' && tagName !== 'script' && tagName !== 'style') return
      if (tagName === 'script' && p.type === 'application/ld+json') return
      const text = node.children[0]
      const source = text?.type === 'text' ? text.value : ''
      if ((!hasMath && /katex@/.test(p.href ?? p.src ?? '')) ||
          (!hasMermaid && source.includes('mermaid-controls')) ||
          (!hasCode && source.includes('clipboard-button'))) {
        parent.children.splice(index, 1)
        return index
      }
      if (tagName === 'style' && source) {
        if (!inlineStyles.has(source)) inlineStyles.set(source, minifyCSS(Buffer.from(source), file).toString())
        text.value = inlineStyles.get(source)
      }
      if (tagName === 'script' && source.includes('clipboard-button')) text.value = source.replaceAll('"Copy source"', '"نسخ الكود"')
      if ((tagName === 'script' && p.type === 'application/javascript') ||
          (tagName === 'link' && p.type === 'text/css' && p.rel?.includes('stylesheet'))) delete p.type
    })
    for (const [index, node] of images.entries()) {
      const p = node.properties
      p.decoding ??= 'async'
      p.loading ??= index === 0 ? 'eager' : 'lazy'
      const local = localURL(p.src, file)
      if (!local || !paths.has(local.relative)) continue
      if (p.className?.includes('field-thumb') && !local.relative.endsWith('.svg')) {
        const small = await thumbnail(local.relative)
        if (small) { p.src = '/' + small; p.width = 256; p.height = 192; delete p.srcSet; delete p.sizes; continue }
      }
      const info = await imageInfo(local.relative)
      if (!info) continue
      if (!p.width && !p.height) { p.width = info.width; p.height = info.height }
      else if (p.width && !p.height && Number(p.width)) p.height = Math.round(Number(p.width) * info.height / info.width)
      else if (p.height && !p.width && Number(p.height)) p.width = Math.round(Number(p.height) * info.width / info.height)
      if (info.variants.length && !p.srcSet) {
        p.srcSet = [...info.variants.map(v => `/${v.file} ${v.width}w`), ...(info.variants.some(v => v.width === info.width) ? [] : [`${p.src} ${info.width}w`])].join(', ')
        p.sizes ??= (p.loading === 'lazy' ? 'auto, ' : '') + '(max-width: 800px) calc(100vw - 32px), (max-width: 1200px) calc(100vw - 290px), 750px'
      }
    }
    // Social previews: a 1200×630 JPEG works on every network (WebP and multi-MB
    // images often show no preview on LinkedIn/WhatsApp).
    const image = og.get('og:image')
    const social = image?.content
    const socialFile = social && localURL(social, file)
    if (image?.dataEdition && !paths.has(socialFile?.relative)) throw new Error(`${file}: missing cover artwork ${social}`)
    if (socialFile && paths.has(socialFile.relative)) {
      let card
      if (image.dataEdition) {
        const bytes = await renderCover(socialFile.relative, og.get('og:image:alt').content.trim(), og.get('og:locale').content === 'ar_AR', image.dataEdition)
        delete image.dataEdition
        const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 24)
        card = `assets/og/${hash}-1200x630.jpg`
        await fs.mkdir(path.join(output, 'assets/og'), { recursive: true })
        await fs.writeFile(path.join(output, card), bytes)
      } else {
        card = await socialCard(socialFile.relative)
      }
      if (card) {
        const url = `https://kareemai.com/${card}`
        visit(tree, 'element', node => {
          const p = node.properties
          if (node.tagName === 'meta' && ['og:image', 'og:image:url'].includes(p.property)) p.content = url
          if (node.tagName === 'meta' && p.name === 'twitter:image') p.content = url
          if (node.tagName === 'meta' && p.property === 'og:image:type') p.content = 'image/jpeg'
          if (node.tagName === 'script' && p.type === 'application/ld+json') for (const child of node.children) if (child.type === 'text') {
            const schema = JSON.parse(child.value)
            for (const entry of schema['@graph'] ?? [schema]) {
              if (entry['@type'] === 'BlogPosting' && entry.image === social) entry.image = url
            }
            child.value = JSON.stringify(schema).replaceAll('<', '\\u003c')
          }
          if (node.tagName === 'head') for (const [key, value] of [['width', 1200], ['height', 630]]) node.children.push({ type: 'element', tagName: 'meta', properties: { property: 'og:image:' + key, content: String(value) }, children: [] })
        })
      }
    }
    await fs.writeFile(target, toHtml(tree, { allowDangerousHtml: true, collapseEmptyAttributes: true }))
  }
  console.log(`Optimized images and metadata; ${Object.keys(navigation).length} notes in the lightweight navigation index.`)
}
