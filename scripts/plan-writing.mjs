import fs from 'node:fs'
import path from 'node:path'
import { parseArgs } from 'node:util'
import matter from 'gray-matter'
import internalTags from '../data/internal-tags.json' with { type: 'json' }

const usage = 'Usage: bun run plan:writing [path-to-markdown] [--json]'
const common = new Set(`the and for are was with from that this into how why what when where who your you our not can
  use using used without about more than one two first new today learned guide introduction building running
  work writing blog post notes project review test testing code learning data machine model models language
  arabic english local performance faster fast speed benchmark benchmarks research nlp llm inference linux
  cpu gpu hardware software product tools mini series tutorial system
  علي الى الي هذا هذه ذلك التي الذي كيف لماذا كان تكون بين عند بعد قبل مع من عن في هنا تجربة تجربتي
  شرح مقدمة استخدام باستخدام تعلم اليوم مقال مراجعة اداء نماذج نموذج لغة عربية ذكاء اصطناعي تشغيل تسريع`.split(/\s+/))

function readNote(file) {
  // gray-matter otherwise accepts executable ---js and ---javascript headers.
  return matter(fs.readFileSync(file, 'utf8'), {
    engines: { javascript: () => { throw new Error('Unsupported frontmatter') } },
  })
}

function topics(tags) {
  const values = Array.isArray(tags) ? tags : [tags]
  return [...new Set(values.filter(tag => typeof tag === 'string').map(tag => tag.trim())
    .filter(tag => tag && !internalTags.includes(tag.toLowerCase())))]
}

const dateOf = date => date instanceof Date ? date.toISOString().slice(0, 10) : date
const route = permalink => typeof permalink === 'string' ? permalink.replace(/\.html$/, '').replace(/\/$/, '/index') : ''

function inventory(root) {
  const manifest = path.join(root, 'publish-manifest.json')
  if (fs.realpathSync(manifest) !== manifest) throw new Error('Not a portable export')
  const { records, notes } = JSON.parse(fs.readFileSync(manifest, 'utf8'))
  const approved = new Set(notes)
  const items = []
  for (const { note, permalink, section } of records) {
    if (!approved.has(note) || section === 'page') continue
    const slug = route(permalink)
    if (slug + '.md' !== '/' + note || /[?#%\\]/.test(note)) continue
    if (note.split('/').some(part => !part || part === '.' || part === '..')) continue
    const file = path.join(root, 'content', note)
    if (fs.realpathSync(file) !== file) continue
    const { data } = readNote(file)
    if (data.publish !== true || data.draft || data.unlisted || data.listing || data.guideFor) continue
    items.push({
      url: slug + '.html', title: data.title, lang: data.lang, section, date: dateOf(data.date),
      tags: topics(data.tags), series: data.series ?? null, seriesStep: data.seriesStep,
      description: data.description,
    })
  }
  return items.sort((a, b) => String(b.date ?? '').localeCompare(String(a.date ?? '')))
}

function normalize(text) {
  return text.toLowerCase().normalize('NFKD').replace(/[\p{M}ـ]/gu, '').replace(/ى/g, 'ي')
    .replace(/[^\p{L}\p{N}]+/gu, ' ').trim().replace(/(^| )و?ال(?=\p{Script=Arabic}{3})/gu, '$1')
}

function terms(text) {
  return new Set(normalize(text).split(' ').filter(word =>
    (word.length >= 3 || /\p{L}\d/u.test(word)) && /\p{L}/u.test(word) && !common.has(word)))
}

function matches(items, data, content, lang, previous) {
  const supplied = topics(data.tags)
  const focus = [data.title, data.description, ...supplied].join(' ')
  const opening = content.slice(0, 2400).replace(/```[\s\S]*?```|<[^>]*>|\]\([^)]+\)|https?:\/\/\S+/g, ' ')
  const text = `${focus} ${opening}`
  const phrase = ` ${normalize(text)} `
  const primary = terms(focus)
  const words = terms(text)
  const ranks = []
  const tags = new Set()
  for (const item of items) {
    const direct = item.tags.filter(tag => phrase.includes(` ${normalize(tag)} `))
    for (const tag of direct) tags.add(tag)
    if (item === previous) continue
    const title = terms(item.title)
    const shared = [...terms([item.title, ...item.tags, item.description].join(' '))].filter(word => words.has(word))
    const focused = shared.filter(word => primary.has(word) || !primary.size)
    // Common topics may be useful tags, but don't count as evidence for a collection.
    const specific = direct.filter(tag => terms(tag).size)
    const named = specific.length > 0 || shared.some(word => /\d/.test(word))
    const inTitle = shared.filter(word => title.has(word)).length
    if (!named && inTitle < 2) continue
    const strong = shared.length >= 2 && focused.length > 0 && (named || focused.length >= 2)
    const score = shared.length + 2 * focused.length + 3 * specific.length + 2 * inTitle + Number(item.lang === lang)
    ranks.push({ item, score, strong })
  }
  ranks.sort((a, b) => b.score - a.score)
  const preferred = new Set([...supplied, ...ranks.flatMap(rank => rank.item.tags), ...tags])
  // Legacy archives contain aliases (machine_learning / machine-learning)
  // and single-letter tags. Don't suggest incidental words or duplicate topics.
  const suggestions = new Map()
  for (const tag of preferred) {
    if (!tags.has(tag)) continue
    const key = normalize(tag)
    if (key.length < 2 && !supplied.includes(tag)) continue
    if (!suggestions.has(key)) suggestions.set(key, tag)
    if (suggestions.size === 6) break
  }
  return { ranks, tags: [...suggestions.values()] }
}

function review(items, file, root) {
  const { data, content } = readNote(file)
  const lang = data.lang ?? (/\p{Script=Arabic}/u.test(data.title || content.slice(0, 300)) ? 'ar' : 'en')
  const url = route(data.permalink) + '.html'
  const previous = items.find(item => item.url === url || path.join(root, 'content', item.url.slice(1, -5) + '.md') === file)
    ?? items.find(item => item.title === data.title && item.lang === lang)
  const checks = []
  const missing = ['title', 'description', 'lang', 'date'].filter(key => !data[key])
  if (missing.length) checks.push(`Missing: ${missing.join(', ')}.`)
  if (previous) {
    if (url !== previous.url) checks.push(`Existing permalink: ${previous.url}`)
    else if (data.title && data.title !== previous.title) checks.push(`This permalink currently belongs to “${previous.title}”.`)
    if (data.section && data.section !== previous.section) checks.push(`Previously in section: ${previous.section}.`)
    if (data.date && dateOf(data.date) !== previous.date) checks.push(`Original publication date: ${previous.date}.`)
  }

  const { ranks, tags } = matches(items, data, content, lang, previous)
  const existing = items.find(item => item.series && item.series === data.series)
  if (data.series && !existing) checks.push('Series not found in the approved export.')
  const series = existing?.series ?? previous?.series ?? ranks.find(rank => rank.strong && rank.item.series)?.item.series ?? null
  const step = data.seriesStep ?? previous?.seriesStep
  const grouped = series && typeof step === 'number'
    ? items.filter(item => item !== previous && item.series === series && typeof item.seriesStep === 'number')
    : []
  const ranked = ranks.map(rank => rank.item)
  const reads = ranked.filter(item => item.section !== 'lab')
  const paired = grouped.filter(item => item.section === 'lab' && item.seriesStep === step)
  const recipe = (data.section ?? previous?.section) === 'lab' ? null :
    paired.find(item => item.lang === lang) ?? paired[0] ?? ranked.find(item => item.section === 'lab') ?? null
  const following = grouped.filter(item => item.section !== 'lab' && item.seriesStep > step)
    .sort((a, b) => a.seriesStep - b.seriesStep || Number(b.lang === lang) - Number(a.lang === lang))
  const next = following[0] ?? (grouped.length ? null : reads[1] ?? reads[0] ?? null)
  const link = item => item && ({ title: item.title, url: item.url, lang: item.lang })
  return { series, tags, related: reads.filter(item => item !== next).slice(0, 3).map(link), recipe: link(recipe), next: link(next), checks }
}

export function planWriting(root, draft) {
  const items = inventory(root)
  if (draft) return review(items, path.resolve(draft), root)
  const sections = Object.create(null), series = Object.create(null), tags = Object.create(null)
  for (const item of items) {
    sections[item.section] = (sections[item.section] ?? 0) + 1
    if (item.series) series[item.series] = (series[item.series] ?? 0) + 1
    for (const tag of item.tags) tags[tag] = (tags[tag] ?? 0) + 1
  }
  return { sections, series, tags, items }
}

function print(plan) {
  const link = item => `${item.title} (${item.lang}) ${item.url}`
  if (plan.items) {
    const counts = values => Object.entries(values).map(([key, count]) => `${key}: ${count}`).join(', ')
    console.log(`${plan.items.length} approved works (${counts(plan.sections)})`)
    console.log('Series:', counts(plan.series) || 'none')
    for (const item of plan.items) console.log(`${item.date ?? ''} [${item.section}] ${link(item)} · ${item.series ?? 'independent'} · ${item.tags.join(', ')}`)
    return
  }
  console.log(`Series: ${plan.series ?? 'independent'}\nTags: ${plan.tags.join(', ') || 'no clear matches'}`)
  for (const item of plan.related) console.log('Related:', link(item))
  if (plan.recipe) console.log('Try it:', link(plan.recipe))
  if (plan.next) console.log('Next read:', link(plan.next))
  for (const check of plan.checks) console.log('Check:', check)
}

if (process.argv[1] === import.meta.filename) {
  let error = usage
  try {
    const { values, positionals } = parseArgs({ allowPositionals: true, options: { json: { type: 'boolean' }, help: { type: 'boolean' } } })
    const [draft] = positionals
    if (values.help) console.log(usage)
    else if (positionals.length > 1 || (draft !== undefined && !/\.(md|markdown)$/i.test(draft))) throw new Error(usage)
    else {
      error = 'Cannot read the approved export or draft. Check file access and YAML frontmatter.'
      const plan = planWriting(path.resolve(import.meta.dirname, '../published'), draft)
      if (values.json) console.log(JSON.stringify(plan, null, 2))
      else print(plan)
    }
  } catch {
    // Parser and filesystem errors can include private draft text and paths.
    console.error(error)
    process.exitCode = 1
  }
}
