import fs from "node:fs"
import path from "node:path"
import { QuartzComponent, QuartzComponentConstructor } from "./types"

// Homepage hero (name, buttons, stat chips, typed terminal) and project cards.
// Numbers come from data/site-stats.json, refreshed at build time by scripts/site-stats.mjs.

type Stats = { hfDownloads?: number; hfModelCount?: number; models?: Record<string, number>; repos?: Record<string, number>; videos?: { id: string; title: string; date: string }[] }
const readStats = (): Stats => { try { return JSON.parse(fs.readFileSync(path.join(process.cwd(), "data", "site-stats.json"), "utf8")) } catch { return {} } }
const short = (n?: number) => n === undefined ? "" : n >= 10000 ? `${Math.floor(n / 1000)}k+` : n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k` : String(n)

// Line-art icons: 2px strokes in currentColor, one rust accent each.
const svg = (body: string) => <svg viewBox="0 0 48 48" width="48" height="48" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" dangerouslySetInnerHTML={{ __html: body }} />
const icons: Record<string, string> = {
  ocr: `<path d="M10 6h20l8 8v28H10z"/><path d="M30 6v8h8"/><path d="M16 18h12M16 23h16M16 28h9"/><circle cx="31" cy="33" r="6" class="accent-stroke"/><path d="M35.5 37.5 41 43" class="accent-stroke"/>`,
  embed: `<circle cx="10" cy="38" r="3"/><path d="M12 36 34 12M12 37l26 0M12 35l12-22"/><circle cx="35" cy="11" r="3" class="accent-fill"/><circle cx="40" cy="37" r="3"/><circle cx="25" cy="11" r="3"/><path d="M28 11h4"/>`,
  falcon: `<path d="M8 30c4-12 14-20 26-20 4 0 6 2 6 5 0 2-2 3-4 3l4 4c-3 2-7 2-10 0"/><path d="M8 30c6 2 12 2 18-2"/><path d="M14 38c6 0 12-2 16-6"/><circle cx="31" cy="16" r="1.6" class="accent-fill"/><path d="M36 18l4 4" class="accent-stroke"/>`,
  tools: `<path d="M8 10h26a4 4 0 0 1 4 4v12a4 4 0 0 1-4 4H20l-8 7v-7H8a4 4 0 0 1-4-4V14a4 4 0 0 1 4-4z"/><path d="M33 31l8 8" class="accent-stroke"/><circle cx="31" cy="29" r="4" class="accent-stroke"/><path d="M12 18h14M12 23h9"/>`,
  run: `<path d="M10 6h20l8 8v28H10z"/><path d="M30 6v8h8"/><path d="M26 16l-7 11h7l-4 10 10-13h-7l4-8z" class="accent-stroke"/>`,
  seo: `<path d="M6 40h36"/><path d="M10 34l8-8 6 5 12-14"/><path d="M30 17h6v6"/><circle cx="17" cy="15" r="7" class="accent-stroke"/><path d="M22 20l5 5" class="accent-stroke"/>`,
}

type Project = { icon: string; name: string; ar: string; en: string; read?: string; model?: string; repo?: string; paper?: string; videoTitle?: string; downloads?: (s: Stats) => number | undefined }
const projects: Project[] = [
  { icon: "ocr", name: "QARI-OCR", ar: "قراءة النصوص العربية من الصور والمخطوطات بنماذج لغوية متعددة الوسائط.", en: "Reads Arabic text from images and manuscripts with a multimodal LLM.", paper: "https://arxiv.org/abs/2506.02295" },
  { icon: "embed", name: "Bojji & Zarra", ar: "نماذج تضمين عربية ثابتة، صغيرة وسريعة على المعالج.", en: "Small, fast static Arabic embeddings that run on a CPU.", read: "/blog/posts/minishlab/blog_zaraah.html", model: "https://huggingface.co/NAMAA-Space/bojji", downloads: s => (s.models?.["NAMAA-Space/bojji"] ?? 0) + (s.models?.["NAMAA-Space/zarra"] ?? 0) },
  { icon: "falcon", name: "Sakr · صقر", ar: "نموذج بحجم 50 مليون معامل لتوليد بيانات عربية على المعالج.", en: "A 50M-parameter model that generates Arabic data on a CPU.", read: "/blog/posts/nlp/embedding_world/sakr_v1.html", model: "https://huggingface.co/Abdelkareem/sakr-50m-arabic-base", downloads: s => s.models?.["Abdelkareem/sakr-50m-arabic-base"] },
  { icon: "tools", name: "Gemma Arabic tools", ar: "ضبط Gemma 3 لاستدعاء الأدوات بالعربية دون RAG.", en: "Gemma 3 fine-tuned to call tools from Arabic requests, no RAG.", read: "/blog/posts/nlp/gemma_tool_calling.html", model: "https://huggingface.co/Abdelkareem/gemma3-ar-toolcall-best-gguf", downloads: s => (s.models?.["Abdelkareem/gemma3-ar-toolcall-best-gguf"] ?? 0) + (s.models?.["Abdelkareem/functiongemma-ar-toolcall"] ?? 0) },
  { icon: "run", name: "HyperRun", ar: "بحث وإجابة من التوثيق التقني، مستضاف ذاتياً.", en: "Self-hosted search and answers over technical docs.", read: "/blog/posts/nlp/embedding_world/hyperrun.html", repo: "https://github.com/abdelkareemkobo/hyperrun" },
  { icon: "seo", name: "SEO Otter", ar: "أداة مفتوحة المصدر لتدقيق SEO ببيانات Search Console.", en: "Open-source SEO auditor built on Search Console data.", repo: "https://github.com/abdelkareemkobo/seo_otter", videoTitle: "SEO Otter" },
]

const terminal = [
  ["qari-ocr read manuscript.png", "→ Arabic text from a manuscript image · arXiv 2025"],
  ["sakr generate --device cpu", "→ 50M params · Arabic data on a laptop CPU"],
  ["zarra embed \"أهلاً بالعالم\"", "→ static Arabic embeddings · 8–30 MB"],
  ["gemma-ar call_tool \"احجز موعداً غداً\"", "→ Arabic request to tool call, no RAG"],
  ["hyperrun ask \"how do I deploy?\"", "→ answer from your docs, self-hosted"],
  ["seo-otter audit kareemai.com", "→ SEO audit from Search Console data"],
]

export default (() => {
  const Home: QuartzComponent = ({ fileData }) => {
    const slug = String(fileData.slug)
    if (slug !== "index" && slug !== "en/index") return null
    const en = slug === "en/index"
    const s = readStats()
    const t = en
      ? { line: "AI engineer and Arabic NLP researcher. I build small, fast Arabic models that run on ordinary hardware.", projects: "Projects", writing: "Writing", contact: "Contact", downloads: "downloads of my models & datasets", papers: "research papers", models: "open models", projectsTitle: "Projects", read: "Read", model: "Model", code: "Code", paper: "Paper", video: "Video", dl: "downloads", stars: "stars", writingHref: "/blog/feed.html#en" }
      : { line: "مهندس ذكاء اصطناعي وباحث في معالجة اللغة العربية. أبني نماذج عربية صغيرة وسريعة تعمل على أجهزة عادية.", projects: "المشاريع", writing: "المقالات", contact: "تواصل معي", downloads: "تنزيل لنماذجي وبياناتي", papers: "أوراق بحثية", models: "نموذجاً مفتوحاً", projectsTitle: "المشاريع", read: "اقرأ", model: "النموذج", code: "الكود", paper: "الورقة", video: "فيديو", dl: "تنزيل", stars: "نجمة", writingHref: "/blog/feed.html" }
    return <div class="home" dir={en ? "ltr" : "rtl"}>
      <section class="hero">
        <div class="hero-text">
          <img class="hero-portrait" src="/static/avatar.webp" alt="" width="56" height="64" />
          <h1>{en ? "Abdelkareem Elkhateb" : "عبدالكريم الخطيب"}</h1>
          <p class="hero-line">{t.line}</p>
          <p class="hero-actions">
            <a class="btn btn-primary" href="#projects">{t.projects}</a>
            <a class="btn" href={t.writingHref}>{t.writing}</a>
            <a class="btn" href="mailto:kareem01095134688@gmail.com">{t.contact}</a>
          </p>
          <ul class="hero-chips">
            {s.hfDownloads ? <li><b>{short(s.hfDownloads)}</b> {t.downloads}</li> : null}
            <li><b>6</b> {t.papers}</li>
            {s.hfModelCount ? <li><b>{s.hfModelCount}</b> {t.models}</li> : null}
          </ul>
        </div>
        <figure class="term" dir="ltr" aria-label={en ? "What my projects do" : "ماذا تفعل مشاريعي"}>
          <figcaption><span class="term-dot" />kareem@ai <span>~/projects</span></figcaption>
          <ol class="term-lines">{terminal.map(([cmd, out]) => <li><code class="cmd">{cmd}</code><code class="out">{out}</code></li>)}</ol>
        </figure>
      </section>

      <section class="projects-grid-wrap" id="projects">
        <h2 class="home-label">{t.projectsTitle}</h2>
        <div class="projects-grid">{projects.map(p => {
          const downloads = p.downloads?.(s)
          const stars = p.repo ? s.repos?.[p.repo.split("/").pop()!] : undefined
          const video = p.videoTitle ? s.videos?.find(v => v.title.startsWith(p.videoTitle!)) : undefined
          return <div class="pcard">
            <div class="pcard-icon">{svg(icons[p.icon])}</div>
            <div class="pcard-body">
              <h3>{p.name}</h3>
              <p>{en ? p.en : p.ar}</p>
              <div class="pcard-links">
                {p.read && <a class="chip chip-solid" href={p.read}>{t.read}</a>}
                {p.paper && <a class="chip chip-solid" href={p.paper}>{t.paper}</a>}
                {p.model && <a class="chip" href={p.model}>{t.model}</a>}
                {p.repo && <a class="chip" href={p.repo}>{t.code}</a>}
                {video && <a class="chip" href={`https://www.youtube.com/watch?v=${video.id}`}>{t.video}</a>}
                {downloads ? <span class="pstat">↓ {short(downloads)} {t.dl}</span> : null}
                {stars ? <span class="pstat">★ {stars} {t.stars}</span> : null}
              </div>
            </div>
          </div>
        })}</div>
      </section>
    </div>
  }

  // Types the terminal one line at a time while it is visible; static for reduced motion.
  Home.afterDOMLoaded = `(() => {
    const start = () => {
      const term = document.querySelector('.term');
      if (!term || term.dataset.ready) return;
      term.dataset.ready = '1';
      if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      const items = [...term.querySelectorAll('.term-lines li')];
      const texts = items.map(li => [...li.querySelectorAll('code')].map(c => c.textContent));
      let visible = true, timer;
      const sleep = ms => new Promise(r => { timer = setTimeout(r, ms); });
      const type = async (el, text, speed) => { el.textContent = ''; for (const ch of text) { if (!document.contains(el)) return; el.textContent += ch; await sleep(speed); } };
      const loop = async () => {
        term.classList.add('typing');
        while (document.contains(term)) {
          items.forEach(li => { li.hidden = true; li.classList.remove('done'); });
          for (let i = 0; i < items.length; i++) {
            while (!visible) await sleep(400);
            const li = items[i], [cmd, out] = li.querySelectorAll('code');
            li.hidden = false; out.textContent = '';
            await type(cmd, texts[i][0], 28);
            await sleep(220);
            out.textContent = texts[i][1]; li.classList.add('done');
            await sleep(500);
          }
          await sleep(3500);
        }
      };
      new IntersectionObserver(([e]) => { visible = e.isIntersecting && !document.hidden; }).observe(term);
      document.addEventListener('visibilitychange', () => { visible = !document.hidden; });
      loop();
    };
    document.addEventListener('nav', start);
    start();
  })();`
  return Home
}) satisfies QuartzComponentConstructor
