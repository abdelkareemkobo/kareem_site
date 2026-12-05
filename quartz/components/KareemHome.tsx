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
  font: `<path d="M6 8h14a4 4 0 0 1 4 4v28a3 3 0 0 0-3-3H6z"/><path d="M42 8H28a4 4 0 0 0-4 4v28a3 3 0 0 1 3-3h15z"/><path d="M10 20c2-3 6-3 7 0s-3 6-7 6" class="accent-stroke"/><path d="M29 17h8M29 22h8M29 27h5"/>`,
  gpu: `<rect x="10" y="10" width="28" height="28"/><rect x="17" y="17" width="14" height="14" class="accent-stroke"/><path d="M16 4v6M24 4v6M32 4v6M16 38v6M24 38v6M32 38v6M4 16h6M4 24h6M4 32h6M38 16h6M38 24h6M38 32h6"/>`,
  pen: `<path d="M30 8l10 10-20 20H10V28z"/><path d="M26 12l10 10" class="accent-stroke"/><path d="M8 42h32"/>`,
  seo: `<path d="M6 40h36"/><path d="M10 34l8-8 6 5 12-14"/><path d="M30 17h6v6"/><circle cx="17" cy="15" r="7" class="accent-stroke"/><path d="M22 20l5 5" class="accent-stroke"/>`,
}

type Project = { icon: string; name: string; ar: string; en: string; read?: string; model?: string; repo?: string; paper?: string; videoTitle?: string; downloads?: (s: Stats) => number | undefined; extra?: boolean; snippet?: { lang: string; code: string } }
const projects: Project[] = [
  { icon: "ocr", name: "QARI-OCR", ar: "قراءة النصوص العربية من الصور والمخطوطات بنماذج لغوية متعددة الوسائط.", en: "Reads Arabic text from images and manuscripts with a multimodal LLM.", paper: "https://arxiv.org/abs/2506.02295", model: "https://huggingface.co/NAMAA-Space/Qari-OCR-0.4.0-VL-4B-Instruct" },
  { icon: "embed", name: "Bojji & Zarra", ar: "نماذج تضمين عربية ثابتة، صغيرة وسريعة على المعالج.", en: "Small, fast static Arabic embeddings that run on a CPU.", read: "/blog/posts/minishlab/blog_zaraah.html", model: "https://huggingface.co/NAMAA-Space/bojji", downloads: s => (s.models?.["NAMAA-Space/bojji"] ?? 0) + (s.models?.["NAMAA-Space/zarra"] ?? 0),
    snippet: { lang: "python", code: `from model2vec import StaticModel\n\nmodel = StaticModel.from_pretrained("NAMAA-Space/zarra")\nvectors = model.encode(["مرحباً بالعالم"])` } },
  { icon: "falcon", name: "Sakr · صقر", ar: "نموذج بحجم 50 مليون معامل لتوليد بيانات عربية على المعالج.", en: "A 50M-parameter model that generates Arabic data on a CPU.", read: "/blog/posts/nlp/embedding_world/sakr_v1.html", model: "https://huggingface.co/Abdelkareem/sakr-50m-arabic-base", downloads: s => s.models?.["Abdelkareem/sakr-50m-arabic-base"],
    snippet: { lang: "python", code: `from transformers import pipeline\n\ngenerate = pipeline("text-generation", model="Abdelkareem/sakr-50m-arabic-base")\nprint(generate("الذكاء الاصطناعي", max_new_tokens=40)[0]["generated_text"])` } },
  { icon: "tools", name: "Gemma Arabic tools", ar: "ضبط Gemma 3 لاستدعاء الأدوات بالعربية دون RAG.", en: "Gemma 3 fine-tuned to call tools from Arabic requests, no RAG.", read: "/blog/posts/nlp/gemma_tool_calling.html", model: "https://huggingface.co/Abdelkareem/gemma3-ar-toolcall-best-gguf", downloads: s => (s.models?.["Abdelkareem/gemma3-ar-toolcall-best-gguf"] ?? 0) + (s.models?.["Abdelkareem/functiongemma-ar-toolcall"] ?? 0),
    snippet: { lang: "bash", code: `huggingface-cli download Abdelkareem/gemma3-ar-toolcall-best-gguf --local-dir gemma-ar\nllama-cli -m gemma-ar/gemma-3-1b-it.Q4_K_M.gguf \\\n  --lora gemma-ar/gemma3_ar_toolcall_lora.gguf` } },
  { icon: "run", name: "HyperRun", ar: "بحث وإجابة من التوثيق التقني، مستضاف ذاتياً.", en: "Self-hosted search and answers over technical docs.", read: "/blog/posts/nlp/embedding_world/hyperrun.html", repo: "https://github.com/abdelkareemkobo/hyperrun",
    snippet: { lang: "bash", code: `git clone https://github.com/abdelkareemkobo/hyperrun\ncd hyperrun && uv sync` } },
  { icon: "seo", name: "SEO Otter", ar: "أداة مفتوحة المصدر لتدقيق SEO ببيانات Search Console.", en: "Open-source SEO auditor built on Search Console data.", repo: "https://github.com/abdelkareemkobo/seo_otter", videoTitle: "SEO Otter",
    snippet: { lang: "bash", code: `pip install git+https://github.com/abdelkareemkobo/seo_otter\nseo-otter-audit --help` } },
  { icon: "gpu", name: "Kobo Lab", ar: "وصفات محلية لنماذج اللغة بإيصالات قياس: Snapdragon X2 Elite على Omarchy Linux، وRTX 5090.", en: "Receipt-backed local LLM recipes: Snapdragon X2 Elite on Omarchy Linux, plus RTX 5090.", read: "/lab/index.html" },
  { icon: "font", name: "Arabic font search", ar: "التعرّف على خطوط الكتب العربية القديمة بالبحث بصور DINOv3.", en: "Identifies fonts in historical Arabic books with DINOv3 image search.", read: "/blog/posts/nlp/dinvo3-for-arabic-scripts.html", extra: true },
  { icon: "gpu", name: "GPUVec", ar: "مقارنة أسعار وحدات GPU السحابية لاختيار الأرخص للتدريب والتشغيل.", en: "Compares cloud GPU prices to find the cheapest for training and inference.", read: "/blog/posts/life_style/gpuvec.html", extra: true },
]
type Paper = { title: string; year: number; venue: string; cites?: number; link: string; site: string }
const research: { icon: string; ar: string; en: string; papers: Paper[] }[] = [
  { icon: "ocr", ar: "تقنيات اللغة العربية", en: "Arabic language technology", papers: [
    { title: "QARI-OCR: High-Fidelity Arabic Text Recognition through Multimodal LLM Adaptation", year: 2025, venue: "arXiv", cites: 11, link: "https://arxiv.org/abs/2506.02295", site: "arXiv" },
  ] },
  { icon: "pulse", ar: "الذكاء الاصطناعي الطبي", en: "Medical AI", papers: [
    { title: "Explainable AI for Alzheimer’s Detection via Particle Swarm Optimization", year: 2023, venue: "IEEE Access", cites: 65, link: "https://www.researchgate.net/publication/375102394", site: "ResearchGate" },
    { title: "Explainable Self-Supervised Learning for Medical Image Diagnosis Based on DINO V2", year: 2025, venue: "Scientific Reports", cites: 8, link: "https://www.nature.com/articles/s41598-025-15604-6", site: "Nature" },
    { title: "Leverage DINOv2 on Parasitic Egg Detection", year: 2025, venue: "Springer ISBC", link: "https://link.springer.com/chapter/10.1007/978-3-031-87721-4_16", site: "Springer" },
    { title: "Optimizing Medical Image Classification with Advanced Segmentation", year: 2024, venue: "ICFTAC", link: "https://www.researchgate.net/publication/390783955", site: "ResearchGate" },
    { title: "AI-Powered ICare: Infant Cry Analysis and Speech Therapy", year: 2024, venue: "Egyptian Journal of AI", cites: 1, link: "https://www.researchgate.net/publication/384044186", site: "ResearchGate" },
  ] },
  { icon: "community", ar: "التعلّم الاتحادي ونماذج اللغة", en: "Federated learning & LLMs", papers: [
    { title: "Flowertune: A Cross-Domain Benchmark for Federated Fine-Tuning of LLMs", year: 2026, venue: "NeurIPS 2026", cites: 11, link: "https://arxiv.org/abs/2506.02961", site: "arXiv" },
  ] },
]
const allPapers = research.flatMap(g => g.papers)
const drafts = [
  { ar: "دليل معالجة اللغة العربية", en: "The Arabic NLP Handbook", arNote: "بناء أنظمة حديثة للعربية، من التحليل الصرفي إلى ضبط نماذج اللغة.", enNote: "Building modern Arabic systems, from morphology to fine-tuning LLMs." },
  { ar: "المحوّلات الفعّالة", en: "Efficient Transformers", arNote: "التقطير والتكميم والتقليم لتشغيل النماذج على أجهزة محدودة.", enNote: "Distillation, quantisation and pruning for limited hardware." },
  { ar: "الذكاء الاصطناعي في الإنتاج", en: "Production AI", arNote: "تشغيل النماذج وإدارتها ومراقبتها في أنظمة حقيقية.", enNote: "Serving, managing and monitoring models in real systems." },
]
const labels = (en: boolean) => en
  ? { line: "AI engineer and Arabic NLP researcher. I build small, fast Arabic models that run on ordinary hardware.", projects: "Projects", writing: "Writing", contact: "Contact", downloads: "downloads of my models & datasets", papers: "research papers", models: "open models", projectsTitle: "Projects", read: "Read", model: "Model", code: "Code", paper: "Paper", video: "Video", dl: "downloads", stars: "stars", writingHref: "/blog/feed.html#en", allProjects: "All projects", drafts: "Writing in progress", draft: "In progress" }
  : { line: "مهندس ذكاء اصطناعي وباحث في معالجة اللغة العربية. أبني نماذج عربية صغيرة وسريعة تعمل على أجهزة عادية.", projects: "المشاريع", writing: "المقالات", contact: "تواصل معي", downloads: "تنزيل لنماذجي وبياناتي", papers: "أوراق بحثية", models: "نموذجاً مفتوحاً", projectsTitle: "المشاريع", read: "اقرأ", model: "النموذج", code: "الكود", paper: "الورقة", video: "فيديو", dl: "تنزيل", stars: "نجمة", writingHref: "/blog/feed.html", allProjects: "كل المشاريع", drafts: "قيد الكتابة", draft: "قيد الكتابة" }

const projectCard = (p: Project, en: boolean, s: Stats) => {
  const t = labels(en)
  const downloads = p.downloads?.(s)
  const stars = p.repo ? s.repos?.[p.repo.split("/").pop()!] : undefined
  const video = p.videoTitle ? s.videos?.find(v => v.title.startsWith(p.videoTitle!)) : undefined
  return <div class="pcard">
    <div class="pcard-icon">{svg(icons[p.icon])}</div>
    <div class="pcard-body">
      <h3>{p.name}</h3>
      <p>{en ? p.en : p.ar}</p>
      <div class="pcard-links">
        {p.read && <a class="chip chip-solid" href={en && p.read.startsWith("/lab/") ? "/en" + p.read : p.read}>{t.read}</a>}
        {p.paper && <a class="chip chip-solid" href={p.paper}>{t.paper}</a>}
        {p.model && <a class="chip" href={p.model}>{t.model}</a>}
        {p.repo && <a class="chip" href={p.repo}>{t.code}</a>}
        {video && <a class="chip" href={`https://www.youtube.com/watch?v=${video.id}`}>{t.video}</a>}
        {downloads ? <span class="pstat">↓ {short(downloads)} {t.dl}</span> : null}
        {stars ? <span class="pstat">★ {stars} {t.stars}</span> : null}
      </div>
      {p.snippet && <details class="try">
        <summary>{en ? "Try it" : "جرّبه"}</summary>
        <div class="codebox" dir="ltr"><div class="codebox-bar"><span>{p.snippet.lang}</span><button type="button" class="copy" data-copy>{en ? "Copy" : "نسخ"}</button></div><pre><code>{p.snippet.code}</code></pre></div>
      </details>}
    </div>
  </div>
}

const terminal = [
  ["qari-ocr read manuscript.png", "→ Arabic text from a manuscript image · arXiv 2025"],
  ["sakr generate --device cpu", "→ 50M params · Arabic data on a laptop CPU"],
  ["zarra embed \"أهلاً بالعالم\"", "→ static Arabic embeddings · 8–30 MB"],
  ["gemma-ar call_tool \"احجز موعداً غداً\"", "→ Arabic request to tool call, no RAG"],
  ["hyperrun ask \"how do I deploy?\"", "→ answer from your docs, self-hosted"],
  ["seo-otter audit kareemai.com", "→ SEO audit from Search Console data"],
  ["cat lab/llama-3.2-1b-pp512.receipt", "→ 13,716 tok/s prefill on a laptop NPU · 1.92× reported HTP"],
]


// Career journey, oldest first. `metrics` count up when the stop scrolls into view.
const stopIcons: Record<string, string> = {
  cap: `<path d="M4 18l20-9 20 9-20 9z"/><path d="M12 22v10c0 3 6 6 12 6s12-3 12-6V22"/><path d="M44 18v12" class="accent-stroke"/><circle cx="44" cy="32" r="2" class="accent-fill"/>`,
  match: `<path d="M8 6h18l6 6v30H8z"/><path d="M14 18h12M14 23h12M14 28h8"/><circle cx="34" cy="32" r="7" class="accent-stroke"/><path d="M31 32l2 2 4-4" class="accent-stroke"/>`,
  community: `<circle cx="24" cy="12" r="5"/><circle cx="10" cy="34" r="5"/><circle cx="38" cy="34" r="5"/><path d="M21 16l-8 13M27 16l8 13M15 34h18" /><circle cx="24" cy="12" r="1.6" class="accent-fill"/>`,
  building: `<path d="M8 42V16l12-6v32M20 42V20l20 6v16"/><path d="M4 42h40"/><path d="M13 20v2M13 27v2M13 34v2M27 29v2M33 29v2M27 35v2M33 35v2" class="accent-stroke"/>`,
  pulse: `<path d="M24 41S6 30 6 18a9 9 0 0 1 18-3 9 9 0 0 1 18 3c0 12-18 23-18 23z"/><path d="M10 24h8l3-6 4 11 3-5h10" class="accent-stroke"/>`,
  eye: `<path d="M4 24s7-13 20-13 20 13 20 13-7 13-20 13S4 24 4 24z"/><circle cx="24" cy="24" r="6" class="accent-stroke"/><circle cx="24" cy="24" r="2" class="accent-fill"/>`,
  spark: `<path d="M20 6l3 10 10 3-10 3-3 10-3-10-10-3 10-3z"/><path d="M36 28l1.6 4.4L42 34l-4.4 1.6L36 40l-1.6-4.4L30 34l4.4-1.6z" class="accent-stroke"/>`,
  flag: `<path d="M10 44V6"/><path d="M10 8h24l-5 7 5 7H10" class="accent-stroke"/>`,
}
type Stop = { icon: string; when: { ar: string; en: string }; role: { ar: string; en: string }; org: string; where: { ar: string; en: string }; notes: { ar: string[]; en: string[] }; metrics?: { from: number; to: number; unit: string; label: { ar: string; en: string } }[] }
const journey: Stop[] = [
  { icon: "cap", when: { ar: "2020 – 2024", en: "2020 – 2024" }, role: { ar: "بكالوريوس علوم الحاسب", en: "BSc Computer Science" }, org: "Kafrelsheikh University", where: { ar: "مصر · المعدل 3.54", en: "Egypt · GPA 3.54" },
    notes: { ar: ["مشروع التخرج: تطبيق يحلّل بكاء الرضّع بالذكاء الاصطناعي."], en: ["Graduation project: an AI app that analyses infant cries."] } },
  { icon: "match", when: { ar: "نوفمبر 2023 – مايو 2024", en: "Nov 2023 – May 2024" }, role: { ar: "مهندس تعلّم آلي", en: "Machine Learning Engineer" }, org: "Repotech", where: { ar: "عن بُعد", en: "Remote" },
    notes: { ar: ["نظام ATS يطابق السير الذاتية مع الوظائف باستخدام NLP ونماذج اللغة."], en: ["An ATS that matches CVs to jobs with NLP and LLMs."] } },
  { icon: "community", when: { ar: "نوفمبر 2024 – أكتوبر 2025", en: "Nov 2024 – Oct 2025" }, role: { ar: "باحث تعلّم آلي", en: "Machine Learning Researcher" }, org: "NAMAA Community", where: { ar: "مجتمع مفتوح المصدر · دوام جزئي", en: "Open source · Part-time" },
    notes: { ar: ["نماذج عربية للغة والتضمين وOCR والتعرّف على الكلام.", "مشرف في مجتمع NAMAA."], en: ["Arabic LLMs, embeddings, OCR and speech models.", "Maintainer in the NAMAA community."] } },
  { icon: "building", when: { ar: "أبريل – ديسمبر 2025", en: "Apr – Dec 2025" }, role: { ar: "مهندس ذكاء اصطناعي", en: "AI Engineer" }, org: "xBites", where: { ar: "منصة عقارية · عن بُعد", en: "Real-estate platform · Remote" },
    notes: { ar: ["بحث دلالي عبر 500 مشروع، ومساعد RAG، ووكلاء متعددون."], en: ["Semantic search across 500 projects, a RAG assistant and multi-agent workflows."] },
    metrics: [{ from: 30, to: 92, unit: "%", label: { ar: "دقة البحث", en: "search accuracy" } }, { from: 90, to: 15, unit: "s", label: { ar: "زمن سير العمل", en: "broker workflow" } }] },
  { icon: "pulse", when: { ar: "أبريل – يوليو 2026", en: "Apr – Jul 2026" }, role: { ar: "مهندس ذكاء اصطناعي طبي", en: "AI Medical Engineer" }, org: "GraviLog", where: { ar: "الإمارات · عن بُعد · دوام جزئي", en: "UAE · Remote · Part-time" },
    notes: { ar: ["تطبيقات طبية بالذكاء الاصطناعي باستخدام Python والتعلّم العميق."], en: ["Medical AI applications with Python and deep learning."] } },
  { icon: "eye", when: { ar: "يوليو 2026", en: "Jul 2026" }, role: { ar: "مهندس رؤية حاسوبية", en: "Computer Vision Engineer" }, org: "Upwork", where: { ar: "عمل حر", en: "Freelance" },
    notes: { ar: ["نماذج لتوليد الفن واستنساخ الصوت.", "تحسين أداء خدمات عقارية ويوتيوب."], en: ["Generative art models and voice cloning.", "Faster backends for real-estate and YouTube services."] } },
  { icon: "spark", when: { ar: "يوليو – أكتوبر 2026", en: "Jul – Oct 2026" }, role: { ar: "مهندس ذكاء اصطناعي توليدي", en: "Generative AI Engineer" }, org: "Nancy AI", where: { ar: "عن بُعد · دوام كامل", en: "Remote · Full-time" },
    notes: { ar: ["بناء منتجات بالذكاء الاصطناعي التوليدي."], en: ["Building generative AI products."] } },
  { icon: "cap", when: { ar: "الآن", en: "Now" }, role: { ar: "ماجستير (قيد الدراسة)", en: "Master’s (in progress)" }, org: "Efficient transformers for Arabic NLP", where: { ar: "بحث", en: "Research" },
    notes: { ar: ["تحسين كفاءة المحوّلات لمعالجة اللغة العربية."], en: ["Making transformers more efficient for Arabic NLP."] } },
]

const journeySection = (en: boolean) => (
      <section class="journey" id="journey">
      <h2 class="home-label">{en ? "Experience" : "الخبرات"}</h2>
      <ol class="journey-road">
        {journey.map((stop, i) => <li class="stop reveal" style={`--i:${i}`}>
          <div class="stop-node">{svg(stopIcons[stop.icon])}</div>
          <details class="stop-card" open={!!stop.metrics || i === journey.length - 1}>
            <summary>
              <span class="stop-when">{en ? stop.when.en : stop.when.ar}</span>
              <span class="stop-role">{en ? stop.role.en : stop.role.ar}</span>
              <span class="stop-org">{stop.org} · {en ? stop.where.en : stop.where.ar}</span>
            </summary>
            <ul class="stop-notes">{(en ? stop.notes.en : stop.notes.ar).map(n => <li>{n}</li>)}</ul>
            {stop.metrics && <div class="stop-metrics">{stop.metrics.map(m => <div class="metric">
              <b dir="ltr"><span data-from={m.from}>{m.from}</span>{m.unit} → <span data-count-to={m.to} data-from={m.from}>{m.to}</span>{m.unit}</b>
              <small>{en ? m.label.en : m.label.ar}</small>
            </div>)}</div>}
          </details>
        </li>)}
        <li class="stop stop-next reveal" style={`--i:${journey.length}`}>
          <div class="stop-node">{svg(stopIcons.flag)}</div>
          <div class="stop-card stop-cta">
            <span class="stop-when">{en ? "Next" : "التالي"}</span>
            <span class="stop-role">{en ? "Your Arabic NLP or applied AI project?" : "مشروعك القادم في NLP العربية أو الذكاء الاصطناعي التطبيقي؟"}</span>
            <a class="btn-mini" href="mailto:kareem01095134688@gmail.com">{en ? "Get in touch" : "تواصل معي"}</a>
          </div>
        </li>
      </ol>
      <p class="journey-more"><a href={en ? "/en/about.html" : "/about.html"}>{en ? "Full CV" : "السيرة الكاملة"}</a></p>
    </section>
)

export default (() => {
  const Home: QuartzComponent = ({ fileData, allFiles }) => {
    const slug = String(fileData.slug)
    const s = readStats()
    if (slug === "publish") {
      const en = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
      const t = labels(en)
      return <div class="home projects-page" dir={en ? "ltr" : "rtl"}>
        <p class="projects-intro">{en ? "Things I built or helped build, with links to the write-ups. Most are open source." : "مشاريع بنيتها أو شاركت في بنائها، ومعها روابط لما كتبته عنها. أغلبها مفتوح المصدر."}</p>
        <div class="projects-grid">{projects.map(p => projectCard(p, en, s))}</div>
        <p class="journey-more"><a href={en ? "/en/lab/index.html" : "/lab/index.html"}>{en ? "Explore Kobo Lab" : "تصفّح مختبر كوبو"}</a> · <a href={en ? "/en/digital-art/index.html" : "/digital-art/index.html"}>{en ? "Explore Digital Art" : "تصفّح معرض الفن الرقمي"}</a></p>
        <h2 class="home-label">{t.drafts}</h2>
        <div class="projects-grid">{drafts.map(d => <div class="pcard pcard-draft">
          <div class="pcard-icon">{svg(icons.pen)}</div>
          <div class="pcard-body"><h3>{en ? d.en : d.ar}</h3><p>{en ? d.enNote : d.arNote}</p><span class="pstat">{t.draft}</span></div>
        </div>)}</div>
      </div>
    }
    if (slug === "about" || slug === "en/about") {
      const en = slug === "en/about"
      return <div class="home about-page" dir={en ? "ltr" : "rtl"}>
        <p class="projects-intro">{en ? "I build smaller, faster Arabic models and AI systems that are used in real products. My interests are text embeddings, semantic search, on-device AI and Arabic speech recognition." : "أعمل على بناء نماذج عربية أصغر وأسرع، وأنظمة ذكاء اصطناعي تُستخدم في منتجات حقيقية. تدور اهتماماتي حول نماذج التضمين، والبحث الدلالي، وتشغيل النماذج على الأجهزة، والتعرّف على الكلام العربي."}</p>
        {journeySection(en)}
      </div>
    }
    if (slug === "papers") {
      const en = String(fileData.frontmatter?.lang ?? "ar").startsWith("en")
      const cites = allPapers.reduce((a, p) => a + (p.cites ?? 0), 0)
      return <div class="home research-page" dir={en ? "ltr" : "rtl"}>
        <p class="projects-intro">{en ? "Research on Arabic text recognition, explainable medical AI, federated fine-tuning and efficient NLP, bridging research and real use for under-served languages and fields." : "أبحاث في التعرّف على النصوص العربية، والذكاء الاصطناعي الطبي القابل للتفسير، والضبط الاتحادي لنماذج اللغة، وكفاءة معالجة اللغة؛ تصل بين البحث والتطبيق للغات والمجالات الأقل اهتماماً."}</p>
        <ul class="research-stats">
          <li><b>{allPapers.length}</b>{en ? "papers" : "أوراق بحثية"}</li>
          <li><b>{cites}</b>{en ? "citations" : "استشهاداً"}</li>
          <li><b dir="ltr">NeurIPS · Nature · IEEE</b>{en ? "selected venues" : "من أماكن النشر"}</li>
        </ul>
        {research.map(group => <section class="paper-group">
          <h2 class="home-label">{en ? group.en : group.ar}</h2>
          <div class="paper-list">{group.papers.map(p => <a class="paper-card" href={p.link}>
            <span class="pcard-icon">{svg(stopIcons[group.icon] ?? icons[group.icon])}</span>
            <span class="paper-body">
              <span class="paper-meta" dir="ltr"><span class="paper-venue">{p.venue}</span><span>{p.year}</span>{p.cites ? <span>{p.cites} {en ? "citations" : "استشهاد"}</span> : null}</span>
              <span class="paper-title" dir="ltr" lang="en">{p.title}</span>
              <span class="chip">{p.site} ↗</span>
            </span>
          </a>)}</div>
        </section>)}
      </div>
    }
    if (slug !== "index" && slug !== "en/index") return null
    const en = slug === "en/index"
    const t = labels(en)
    return <div class="home" dir={en ? "ltr" : "rtl"}>
      <section class="hero">
        <div class="hero-text">
          {(() => {
            // Announcement: the newest article (English homepage: newest English article).
            const latest = allFiles.filter(f => f.frontmatter?.publish === true && f.frontmatter?.section === "blog" && f.frontmatter?.date && (!en || String(f.frontmatter?.lang ?? "").startsWith("en")))
              .sort((a, b) => String(b.frontmatter?.date).localeCompare(String(a.frontmatter?.date)))[0]
            return latest ? <a class="announce" href={`/${latest.slug}.html`}><span class="announce-tag">{en ? "New" : "جديد"}</span><span class="announce-text" dir="auto">{latest.frontmatter?.title}</span><span class="announce-arrow" aria-hidden="true">{en ? "→" : "←"}</span></a> : null
          })()}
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
            <li><b>{allPapers.length}</b> {t.papers}</li>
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
        <div class="projects-grid">{projects.filter(p => !p.extra).map(p => projectCard(p, en, s))}</div>
        <p class="journey-more"><a href="/publish.html">{t.allProjects}</a> · <a href={en ? "/en/lab/index.html" : "/lab/index.html"}>{en ? "Kobo Lab" : "مختبر كوبو"}</a> · <a href={en ? "/en/digital-art/index.html" : "/digital-art/index.html"}>{en ? "Digital Art" : "فن رقمي"}</a></p>
      </section>

      {journeySection(en)}
    </div>
  }

  // One delegated handler copies any snippet with a [data-copy] button.
  const copyScript = `(() => {
    if (window.kareemCopyReady) return; window.kareemCopyReady = true;
    document.addEventListener('click', async (event) => {
      const button = event.target instanceof Element ? event.target.closest('[data-copy]') : null;
      if (!button) return;
      const code = button.closest('.codebox, figure, pre')?.querySelector('code');
      if (!code) return;
      const text = code.innerText.replace(/\\n$/, '');
      let ok = false;
      try { await navigator.clipboard.writeText(text); ok = true; } catch {}
      if (!ok) { const area = document.createElement('textarea'); area.value = text; area.style.cssText = 'position:fixed;opacity:0'; document.body.append(area); area.select(); try { ok = document.execCommand('copy'); } catch {} area.remove(); }
      if (!ok) return;
      const label = button.textContent; button.textContent = document.documentElement.lang.startsWith('ar') ? 'تم النسخ ✓' : 'Copied ✓'; button.classList.add('copied');
      setTimeout(() => { button.textContent = label; button.classList.remove('copied'); }, 1600);
    });
  })();`
  // Types the terminal one line at a time while it is visible; static for reduced motion.
  Home.afterDOMLoaded = copyScript + `(() => {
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
  })();
  ;(() => {
    // Journey: cards slide in, the road fills as you scroll, metrics count when visible.
    const start = () => {
      const road = document.querySelector('.journey-road');
      if (!road || road.dataset.ready) return;
      road.dataset.ready = '1';
      const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
      const stops = [...road.querySelectorAll('.reveal')];
      const count = (el) => {
        const from = +el.dataset.from, to = +el.dataset.countTo, t0 = performance.now(), dur = 1200;
        const step = (t) => { const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3); el.textContent = Math.round(from + (to - from) * e); if (k < 1) requestAnimationFrame(step); };
        requestAnimationFrame(step);
      };
      if (reduce) { stops.forEach(s => s.classList.add('in')); road.style.setProperty('--progress', 1); return; }
      road.classList.add('animate');
      const seen = new IntersectionObserver((entries) => entries.forEach(e => {
        if (!e.isIntersecting) return;
        e.target.classList.add('in'); seen.unobserve(e.target);
        e.target.querySelectorAll('[data-count-to]').forEach(count);
      }), { rootMargin: '0px 0px -12% 0px' });
      stops.forEach(s => seen.observe(s));
      let ticking = false;
      const fill = () => { ticking = false; const r = road.getBoundingClientRect(); const p = (innerHeight * 0.7 - r.top) / r.height; road.style.setProperty('--progress', Math.max(0, Math.min(1, p)).toFixed(3)); };
      const onScroll = () => {
        if (!document.contains(road)) { removeEventListener('scroll', onScroll); return; } // left the page
        if (!ticking) { ticking = true; requestAnimationFrame(fill); }
      };
      addEventListener('scroll', onScroll, { passive: true });
      fill();
    };
    document.addEventListener('nav', start);
    start();
  })();`
  return Home
}) satisfies QuartzComponentConstructor
