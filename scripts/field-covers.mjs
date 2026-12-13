import path from 'node:path'
import { fileURLToPath } from 'node:url'
import sharp from 'sharp'

const fonts = fileURLToPath(new URL('./fonts/', import.meta.url))
const paper = '#f8f7f2'
const ink = '#1b1c19'
const rust = '#ac3718'
const frame = Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630">
  <path d="M46 0v630M1154 0v630M0 116h1200M0 576h1200" stroke="#b7b5a9" stroke-width="1.4" stroke-dasharray="4 6"/>
  <path d="M38 116h16m-8 -8v16M1146 116h16m-8 -8v16M38 576h16m-8 -8v16M1146 576h16m-8 -8v16" stroke="#736f66" stroke-width="2"/>
</svg>`)

// Sharp's Pango renderer needs the TrueType versions of the site's two WOFF2
// faces. Loading both also shapes Latin model names inside Arabic titles.
async function typeset(text, rtl, size, color, width = 0) {
  const family = rtl ? 'IBM Plex Sans Arabic Medium' : 'DM Sans 9pt Medium'
  const fontfile = path.join(fonts, rtl ? 'ibm-plex-sans-arabic-arabic-500-normal.ttf' : 'dm-sans-latin.ttf')
  const escaped = text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
  const isolated = rtl ? '\u200f' + escaped.replace(/\d+(?:\.\d+)?(?:[×%]?[-–]\d+(?:\.\d+)?[×%]?| (?:GB|MB|TB)\b)/g, '\u2066$&\u2069') : escaped
  const layout = {
    text: `<span foreground="${color}" letter_spacing="${rtl ? 0 : -Math.round(size * 36)}">${isolated}</span>`,
    font: `${family} ${size}`, fontfile, rgba: true, wrap: 'word',
    ...(width ? { width, spacing: rtl ? 0 : -Math.round(size * 0.12) } : {}),
  }
  const { data, info } = await sharp({ text: layout }).png().toBuffer({ resolveWithObject: true })
  return { input: data, width: info.width, height: info.height }
}

async function headline(title, rtl) {
  let size = Math.min(80, Math.round(462 / Math.sqrt(title.length)))
  while (size >= 24) {
    const line = await typeset(title, rtl, size, ink, 592)
    if (line.width <= 596 && line.height <= 362) return line
    size -= 3
  }
  throw new Error(`Cover title is too long: ${title}`)
}

export function fieldCovers(output) {
  // Use the project fonts even on hosts without an installed Arabic typeface.
  process.env.FONTCONFIG_PATH = fonts
  process.env.FONTCONFIG_FILE = path.join(fonts, 'fonts.conf')
  const cache = new Map()
  function once(key, create) {
    if (!cache.has(key)) cache.set(key, create())
    return cache.get(key)
  }
  return async (art, title, rtl, section) => {
    const brand = await once('brand', () => typeset('kareemai.com', false, 33, ink))
    const label = await once('label:' + section, () => typeset(section, rtl, 27, rust))
    const mark = await once('star', () => sharp(path.join(output, 'static/field/star.svg')).resize(42).png().toBuffer())
    const drawing = await once(art, () => sharp(path.join(output, art), { density: 180 })
      .resize(460, 374, { fit: 'contain', background: paper }).flatten({ background: paper }).png().toBuffer())
    const block = await headline(title, rtl)
    const place = (item, left, center) => ({ input: item.input, left, top: Math.round(center - item.height / 2) })
    return sharp({ create: { width: 1200, height: 630, channels: 3, background: paper } })
      .composite([
        { input: frame }, { input: mark, top: 40, left: rtl ? 1076 : 82 },
        place(brand, rtl ? 1062 - brand.width : 138, 61),
        place(label, rtl ? 82 : 1118 - label.width, 61),
        place(block, rtl ? 1118 - block.width : 82, 343),
        { input: drawing, left: rtl ? 56 : 684, top: 159 },
      ]).jpeg({ quality: 90, chromaSubsampling: '4:4:4' }).toBuffer()
  }
}
