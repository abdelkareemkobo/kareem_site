import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import matter from 'gray-matter'
import { planWriting } from './plan-writing.mjs'

async function fixture(t, entries) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'writing-plan-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  await fs.mkdir(path.join(root, 'content'))
  const records = []
  for (const [name, data] of Object.entries(entries)) {
    const meta = { publish: true, title: name, section: 'blog', lang: 'en', ...data }
    await fs.writeFile(path.join(root, 'content', name + '.md'), matter.stringify('', meta))
    records.push({ note: name + '.md', section: meta.section, permalink: '/' + name })
  }
  await fs.writeFile(path.join(root, 'publish-manifest.json'), JSON.stringify({ records, notes: records.map(record => record.note) }))
  return root
}

test('a private standalone draft cannot enter the inventory or inherit a series from broad tags', async t => {
  const root = await fixture(t, {
    public: { series: 'benchmarks', tags: ['ai', 'llm', 'performance', 'arabic-nlp'] },
    hidden: { unlisted: true }, draft: { draft: true }, private: { publish: false },
    guide: { section: 'page', guideFor: 'benchmarks' },
  })
  const file = path.join(root, 'content', 'not-in-manifest.md')
  await fs.writeFile(file, '---\ntitle: Personal journal\npublish: true\ntags: [ai, llm, performance, arabic-nlp, secret]\n---\nToday I learned about a new model.')
  assert.deepEqual(planWriting(root).items.map(item => item.url), ['/public.html'])
  const review = planWriting(root, file)
  assert.equal(review.series, null)
  assert.equal(review.next, null)
  assert.doesNotMatch(JSON.stringify(review), /journal|secret|not-in-manifest/)
  await fs.writeFile(file, '---js\n({ title: \"Executable\" })\n---\n')
  assert.throws(() => planWriting(root, file), /Unsupported frontmatter/)
})

test('a legacy tag alias does not displace the draft’s chosen spelling', async t => {
  const root = await fixture(t, {
    first: { tags: ['a', 'machine_learning'] }, second: { tags: ['machine-learning'] },
  })
  const file = path.join(root, 'draft.md')
  await fs.writeFile(file, '---\ntitle: Training a model\ntags: [machine-learning]\n---\n')
  assert.deepEqual(planWriting(root, file).tags, ['machine-learning'])
})

test('same-day articles follow the series order without looping back to an earlier part', async t => {
  const meta = { series: 'embedding', date: '2025-12-19', tags: ['bm25', 'blog/status/draft', 'idea_Forge'] }
  const root = await fixture(t, {
    benchmark: { ...meta, seriesStep: 30 },
    basics: { ...meta, seriesStep: 10 },
    hybrid: { ...meta, seriesStep: 20 },
  })
  const review = name => planWriting(root, path.join(root, 'content', `${name}.md`))
  assert.equal(review('basics').next.url, '/hybrid.html')
  assert.equal(review('hybrid').next.url, '/benchmark.html')
  assert.equal(review('benchmark').next, null)
  assert.deepEqual(planWriting(root).items[0].tags, ['bm25'])
})

test('an Arabic draft can find a technical series and the Arabic recipe without suggesting itself', async t => {
  const story = { series: 'acceleration', tags: ['qwen4', 'llama-cpp'], title: 'Qwen4 on llama.cpp' }
  const root = await fixture(t, {
    original: { lang: 'ar', title: 'تسريع Qwen4' },
    article: story,
    recipe: { ...story, section: 'lab' },
    arabic: { ...story, section: 'lab', lang: 'ar' },
  })
  const file = path.join(root, 'draft.md')
  await fs.writeFile(file, '---\ntitle: تشغيل Qwen4 مع llama.cpp\npermalink: /original\n---\n')
  const result = planWriting(root, file)
  assert.deepEqual(result.tags, ['qwen4', 'llama-cpp'])
  assert.equal(result.series, 'acceleration')
  assert.equal(result.recipe.url, '/arabic.html')
  assert.equal(result.next.url, '/article.html')
})
