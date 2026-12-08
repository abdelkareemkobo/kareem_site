#!/usr/bin/env node
import fs from 'node:fs'
import path from 'node:path'

const PRIVATE_RE = /\b(hexopt|hexrt|blackrt|ws_arena|reuse_a|rpcmem|cohere2_cli|parakeet06b_cli)\b|\/home\/kobo\b/i
const MAX_PARA_WORDS = 45
const MAX_NUM_CELL_CHARS = 26

const args = process.argv.slice(2)
const targets = args.length
  ? args
  : fs.readdirSync('content/blog')
      .filter(f => f.endsWith('.md') && f !== 'feed.md')
      .map(f => path.join('content/blog', f))

let leaks = 0
let warnings = 0

function stripMd(s) {
  return s
    .replace(/<[^>]+>/g, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[`*_~]/g, '')
    .trim()
}

for (const file of targets) {
  const raw = fs.readFileSync(file, 'utf8')
  const lines = raw.split(/\r?\n/)
  let inFm = false
  let inCode = false
  let inHtml = false
  let para = []
  let paraStart = 0
  let rightCols = new Set()

  const flushPara = () => {
    if (!para.length) return
    const text = stripMd(para.join(' '))
    const words = text.split(/\s+/).filter(Boolean).length
    if (words > MAX_PARA_WORDS) {
      warnings++
      console.log(`[LONG-PARA] ${file}:${paraStart} (${words} words > ${MAX_PARA_WORDS}): "${text.slice(0, 75)}..."`)
    }
    para = []
  }

  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i]
    const num = i + 1
    if (num === 1 && ln.trim() === '---') { inFm = true; continue }
    if (inFm) { if (ln.trim() === '---') inFm = false; continue }

    if (PRIVATE_RE.test(ln)) {
      leaks++
      console.log(`[LEAK]      ${file}:${num}: ${ln.trim().slice(0, 90)}`)
    }

    if (/^```/.test(ln.trim())) { flushPara(); inCode = !inCode; continue }
    if (inCode) continue
    if (/^<(style|div|svg|section|script)\b/i.test(ln.trim())) { flushPara(); inHtml = !/<\/(style|div|svg|section|script)>/i.test(ln); continue }
    if (inHtml) { if (/<\/(style|div|svg|section|script)>/i.test(ln)) inHtml = false; continue }

    // Markdown tables
    if (ln.trim().startsWith('|')) {
      flushPara()
      const cells = ln.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim())
      if (cells.every(c => /^:?-{2,}:?$/.test(c))) {
        rightCols = new Set(cells.map((c, idx) => (c.endsWith(':') && !c.startsWith(':') ? idx : -1)).filter(idx => idx >= 0))
      } else {
        for (const idx of rightCols) {
          if (idx < cells.length) {
            const vis = stripMd(cells[idx])
            if (vis.length > MAX_NUM_CELL_CHARS) {
              warnings++
              console.log(`[WIDE-CELL] ${file}:${num} col ${idx + 1} (${vis.length} chars > ${MAX_NUM_CELL_CHARS}): "${vis}"`)
            }
          }
        }
      }
      continue
    } else {
      rightCols = new Set()
    }

    const t = ln.trim()
    if (!t || /^([#>-]|!\[|\d+\.\s|\*\s|-\s|---)/.test(t) || /^<p\b/i.test(t)) {
      flushPara()
      continue
    }
    if (!para.length) paraStart = num
    para.push(t)
  }
  flushPara()
}

console.log(`\nlint-prose: ${targets.length} file(s) scanned | ${warnings} readability warning(s) | ${leaks} private leak(s)`)
process.exit(leaks > 0 ? 1 : 0)
