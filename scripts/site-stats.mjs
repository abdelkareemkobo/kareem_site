// Public numbers for the homepage: Hugging Face downloads, GitHub stars, latest YouTube videos.
// Saved to data/site-stats.json (committed). Any failed request keeps the previous value,
// so the build never depends on the network.
import fs from 'node:fs/promises'
import path from 'node:path'

const HF_USER = 'Abdelkareem'
const HF_EXTRA_MODELS = ['NAMAA-Space/bojji', 'NAMAA-Space/zarra']
const GITHUB_USER = 'abdelkareemkobo'
const GITHUB_REPOS = ['seo_otter', 'hyperrun']
const YOUTUBE_CHANNEL = 'UCAtHuOrRYrdOkfzfHbd7IEA'
const MAX_AGE_MS = 6 * 60 * 60 * 1000

async function get(url, as = 'json') {
  const response = await fetch(url, { signal: AbortSignal.timeout(8000), headers: { 'User-Agent': 'kareemai-site-build' } })
  if (!response.ok) throw new Error(`${response.status} ${url}`)
  return as === 'json' ? response.json() : response.text()
}

const settle = async (label, task) => {
  try { return await task() } catch (error) { console.warn(`site-stats: ${label} unavailable (${error.message}); keeping previous value`); return undefined }
}

export async function refreshStats(root, { force = false } = {}) {
  const file = path.join(root, 'data', 'site-stats.json')
  const previous = JSON.parse(await fs.readFile(file, 'utf8').catch(() => '{}'))
  const age = Date.now() - Date.parse(previous.updated ?? 0)
  if (!force && !process.env.CI && age < MAX_AGE_MS) return previous

  const next = structuredClone(previous)
  next.models ??= {}; next.repos ??= {}

  const own = await settle('Hugging Face models', () => get(`https://huggingface.co/api/models?author=${HF_USER}&limit=500&expand[]=downloadsAllTime`))
  const extra = await settle('Hugging Face extra models', () => Promise.all(HF_EXTRA_MODELS.map(id => get(`https://huggingface.co/api/models/${id}?expand[]=downloadsAllTime`))))
  const datasets = await settle('Hugging Face datasets', () => get(`https://huggingface.co/api/datasets?author=${HF_USER}&limit=500&expand[]=downloadsAllTime`))
  for (const model of [...(own ?? []), ...(extra ?? [])]) next.models[model.id] = model.downloadsAllTime ?? 0
  if (own) next.hfModelCount = own.length
  if (datasets) { next.hfDatasetCount = datasets.length; next.hfDatasetDownloads = datasets.reduce((sum, d) => sum + (d.downloadsAllTime ?? 0), 0) }
  if (own || extra || datasets) next.hfDownloads = Object.values(next.models).reduce((a, b) => a + b, 0) + (next.hfDatasetDownloads ?? 0)

  const repos = await settle('GitHub repos', () => Promise.all(GITHUB_REPOS.map(name => get(`https://api.github.com/repos/${GITHUB_USER}/${name}`))))
  for (const repo of repos ?? []) next.repos[repo.name] = repo.stargazers_count

  const feed = await settle('YouTube feed', () => get(`https://www.youtube.com/feeds/videos.xml?channel_id=${YOUTUBE_CHANNEL}`, 'text'))
  if (feed) {
    const decode = s => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    next.videos = [...feed.matchAll(/<entry>[\s\S]*?<yt:videoId>([^<]+)<\/yt:videoId>[\s\S]*?<title>([^<]+)<\/title>[\s\S]*?<published>([^<]+)<\/published>/g)]
      .map(([, id, title, published]) => ({ id, title: decode(title).trim(), date: published.slice(0, 10) }))
      .filter(video => !video.title.includes('#')) // Shorts are tagged; keep the technical videos
      .slice(0, 4)
  }

  // Video thumbnails are served from the site itself, so pages make no requests to YouTube.
  const thumbs = path.join(root, 'quartz', 'static', 'yt')
  await fs.mkdir(thumbs, { recursive: true })
  for (const video of next.videos ?? []) {
    const target = path.join(thumbs, `${video.id}.jpg`)
    if (await fs.access(target).then(() => true, () => false)) continue
    await settle(`thumbnail ${video.id}`, async () => {
      const response = await fetch(`https://i.ytimg.com/vi/${video.id}/mqdefault.jpg`, { signal: AbortSignal.timeout(8000) })
      if (!response.ok) throw new Error(String(response.status))
      await fs.writeFile(target, Buffer.from(await response.arrayBuffer()))
    })
  }

  next.updated = new Date().toISOString()
  await fs.mkdir(path.dirname(file), { recursive: true })
  await fs.writeFile(file, JSON.stringify(next, null, 2) + '\n')
  return next
}
