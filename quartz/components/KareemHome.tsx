import fs from "node:fs"
import path from "node:path"
import { toString } from "hast-util-to-string"
import type { ComponentChildren } from "preact"
import { visit } from "unist-util-visit"
import type { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { pageURL, readingPath, SeriesFeature } from "./KareemSeries"
import { TelegramNote } from "./KareemTelegram"

// Public Hugging Face, GitHub and YouTube data refreshed by scripts/site-stats.mjs.

type Stats = { hfDownloads?: number; hfModelCount?: number; models?: Record<string, number>; repos?: Record<string, number>; videos?: { id: string; title: string; date: string }[] }
const readStats = (): Stats => { try { return JSON.parse(fs.readFileSync(path.join(process.cwd(), "data", "site-stats.json"), "utf8")) } catch { return {} } }
const short = (n?: number) => n === undefined ? "" : n >= 10000 ? `${Math.floor(n / 1000)}k+` : n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k` : String(n)

// Line-art icons: 2px strokes in currentColor, one rust accent each.
const svg = (body: string) => <svg viewBox="0 0 48 48" width="48" height="48" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" dangerouslySetInnerHTML={{ __html: body }} />
const ocrIcon = `<path d="M10 6h20l8 8v28H10z"/><path d="M30 6v8h8"/><path d="M16 18h12M16 23h16M16 28h9"/><circle cx="31" cy="33" r="6" class="accent-stroke"/><path d="M35.5 37.5 41 43" class="accent-stroke"/>`

const sakrId = "Abdelkareem/sakr-50m-arabic-base"
const sakrArticle = "blog/posts/nlp/embedding_world/sakr_v1"
const qariId = "NAMAA-Space/Qari-OCR-0.4.0-VL-4B-Instruct"
const bojjiId = "NAMAA-Space/bojji"
const zarraId = "NAMAA-Space/zarra"
const gemmaId = "Abdelkareem/gemma3-ar-toolcall-best-gguf"
const modelURL = (id: string) => `https://huggingface.co/${id}`
const qariPaper = "https://arxiv.org/abs/2506.02295"
const scholar = "https://scholar.google.com/citations?user=lF1wxvcAAAAJ"

type Paper = { title: string; year: number; venue: string; cites?: number; link: string; site: string; selected?: boolean }
const research: { icon: string; ar: string; en: string; papers: Paper[] }[] = [
  { icon: "ocr", ar: "تقنيات اللغة العربية", en: "Arabic language technology", papers: [
    { title: "QARI-OCR: High-Fidelity Arabic Text Recognition through Multimodal Large Language Model Adaptation", year: 2025, venue: "arXiv", cites: 11, link: qariPaper, site: "arXiv", selected: true },
  ] },
  { icon: "pulse", ar: "الذكاء الاصطناعي الطبي", en: "Medical AI", papers: [
    { title: "Explainable AI for Alzheimer’s Detection via Particle Swarm Optimization", year: 2023, venue: "IEEE Access", cites: 65, link: "https://www.researchgate.net/publication/375102394", site: "ResearchGate", selected: true },
    { title: "Explainable Self-Supervised Learning for Medical Image Diagnosis Based on DINO V2", year: 2025, venue: "Scientific Reports", cites: 8, link: "https://www.nature.com/articles/s41598-025-15604-6", site: "Nature", selected: true },
    { title: "Leverage DINOv2 on Parasitic Egg Detection", year: 2025, venue: "Springer ISBC", link: "https://link.springer.com/chapter/10.1007/978-3-031-87721-4_16", site: "Springer" },
    { title: "Optimizing Medical Image Classification with Advanced Segmentation", year: 2024, venue: "ICFTAC", link: "https://www.researchgate.net/publication/390783955", site: "ResearchGate" },
    { title: "AI-Powered ICare: Infant Cry Analysis and Speech Therapy", year: 2024, venue: "Egyptian Journal of AI", cites: 1, link: "https://www.researchgate.net/publication/384044186", site: "ResearchGate" },
  ] },
]
const allPapers = research.flatMap(g => g.papers)
const flowerTune = "https://arxiv.org/abs/2506.02961"
function contribution(en: boolean) {
  const role = en ? "Benchmark contributor, not a paper author" : "ساهمت في المعيار ولم أشارك في تأليف الورقة"
  return <a href={flowerTune}><bdi lang="en">FlowerTune · NeurIPS 2025</bdi> · {role}</a>
}
const drafts = [
  { ar: "دليل معالجة اللغة العربية", en: "The Arabic NLP Handbook", arNote: "بناء أنظمة حديثة للعربية، من التحليل الصرفي إلى ضبط نماذج اللغة.", enNote: "Building modern Arabic systems, from morphology to fine-tuning LLMs." },
  { ar: "المحوّلات الفعّالة", en: "Efficient Transformers", arNote: "التقطير والتكميم والتقليم لتشغيل النماذج على أجهزة محدودة.", enNote: "Distillation, quantisation and pruning for limited hardware." },
  { ar: "الذكاء الاصطناعي في الإنتاج", en: "Production AI", arNote: "تشغيل النماذج وإدارتها ومراقبتها في أنظمة حقيقية.", enNote: "Serving, managing and monitoring models in real systems." },
]

type Files = QuartzComponentProps["allFiles"]
type Link = [string, string]
type Snippet = { title: string; lang: "Python" | "Bash"; code: ComponentChildren; note?: string }

function example({ title, lang, code, note }: Snippet, en: boolean) {
  return <details class="field-example">
    <summary>{title}</summary>
    {note && <p>{note}</p>}
    <pre dir="ltr" tabIndex={0}><code>{code}</code></pre>
    <button type="button" data-copy aria-live="polite">{en ? `Copy ${lang}` : `نسخ كود ${lang}`}</button>
  </details>
}

// The published CUDA evaluation is the source of the quoted text. Keep its
// original spelling and stop at the chosen phrase, not an arbitrary character.
const excerpts = [
  { prompt: "الطقس اليوم", end: "بشكل كبير", en: "“The weather today” drifts into football. This model continues text; it doesn’t check facts.", ar: "بدأ النص بالطقس وانتقل إلى كرة القدم. صقر يُكمل النص ولا يتحقق من صحة المعلومات." },
  { prompt: "مرحبا، اسمي", end: "بحياتي", en: "“Hello, my name is” leads into a colloquial first-person story.", ar: "بعد «مرحبا، اسمي» يحكي صقر قصة بالعامية على لسان المتكلم." },
  { prompt: "اللغة العربية هي", end: "التركية والعربية.", en: "“The Arabic language is” opens like a definition, then mixes up languages.", ar: "يبدأ النص كأنه تعريف للغة العربية، ثم يخلط بين اللغات." },
]

function savedOutputs(files: Files) {
  const article = files.find(file => file.slug === sakrArticle)
  const outputs = new Map<string, string>()
  if (article?.htmlAst) visit(article.htmlAst, "element", node => {
    if (node.tagName !== "code" || outputs.size === excerpts.length) return
    const text = toString(node).trim()
    for (const { prompt, end } of excerpts) {
      if (outputs.has(prompt) || !text.startsWith(prompt)) continue
      const stop = text.indexOf(end, prompt.length)
      if (stop !== -1) outputs.set(prompt, text.slice(prompt.length, stop + end.length))
    }
  })
  return excerpts.map(excerpt => {
    const output = outputs.get(excerpt.prompt)
    if (!output) throw new Error(`Missing Sakr evaluation excerpt in ${sakrArticle}: ${excerpt.prompt}`)
    return { ...excerpt, output }
  })
}

function sakrSpotlight(files: Files, en: boolean, stats: Stats) {
  const samples = savedOutputs(files)
  const downloads = stats.models?.[sakrId]
  return <section class="sakr-spotlight" id="sakr">
    <div class="sakr-portrait">
      <img class="field-plate" src="/static/field/sakr.svg" width="400" height="300" alt="" />
      <span class="field-label">{en ? "01   /   Arabic generation" : "٠١   /   توليد النصوص العربية"}</span>
      <h2><bdi lang="en">Sakr</bdi> <span lang="ar">صقر</span></h2>
      <p>{en ? "A 50M-parameter base model trained from scratch on Arabic web pages. It runs on a CPU." : "نموذج أساسي من ٥٠ مليون معامل، درّبته من الصفر على صفحات ويب عربية. يعمل على المعالج المركزي."}</p>
      <div class="field-resources">
        <a href={modelURL(sakrId)}>{en ? "Model files" : "ملفات النموذج"} ↗</a>
        <a href={pageURL(sakrArticle)} hrefLang="ar">{en ? <>Training notes · <bdi lang="ar">عربي</bdi></> : "كيف درّبت صقر؟"} ↗</a>
      </div>
      {!!downloads && <small>{short(downloads)} {en ? "downloads" : "تنزيلاً"}</small>}
    </div>
    <div class="sakr-samples">
      <h3>{en ? "What comes next?" : "كيف سيُكمل صقر النص؟"}</h3>
      <p>{en ? "Choose a prompt to inspect a saved output from the CUDA evaluation. No model runs in this page." : "اختر بداية جملة لترى مقتطفًا من نتائج الاختبار على CUDA. هذه نتائج محفوظة، ولا يعمل النموذج على الصفحة."}</p>
      <div class="sakr-choices" role="group" aria-label={en ? "Arabic prompt" : "بداية الجملة"}>
        {samples.map(({ prompt }, i) => <button type="button" lang="ar" dir="rtl" aria-pressed={i === 0} aria-controls={`sakr-output-${i}`}>{prompt}</button>)}
      </div>
      <div aria-live="polite" aria-atomic="true">
        {samples.map((sample, i) => <div class="sakr-output" id={`sakr-output-${i}`} hidden={i !== 0}>
          <blockquote dir="rtl" lang="ar"><em>{sample.prompt}</em>{sample.output} …</blockquote>
          <p>{en ? sample.en : sample.ar}</p>
        </div>)}
      </div>
      {example({
        title: en ? "Try Sakr in Python" : "جرّب صقر باستخدام بايثون",
        note: en ? "Install PyTorch and Transformers. The first run downloads the base checkpoint from Hugging Face. Sampling varies by run." : "ثبّت PyTorch وTransformers. عند التشغيل لأول مرة ستُنَزَّل أوزان النموذج من Hugging Face. تختلف النتيجة من مرة لأخرى.",
        lang: "Python",
        code: <>{`from transformers import pipeline

generate = pipeline(
    "text-generation",
    model="${sakrId}",
    device=-1,
)
print(generate("`}<bdi lang="ar" dir="rtl">{samples[0].prompt}</bdi>{`", max_new_tokens=40,
               do_sample=True)[0]["generated_text"])`}</>,
      }, en)}
    </div>
  </section>
}

type Project = {
  name: string
  task: string
  description: string
  links: Link[]
  snippet?: Snippet
  downloads?: number
  stars?: number
}

function catalogue(en: boolean, stats: Stats): Project[] {
  const source = en ? "Source" : "الكود"
  const read = en ? "Read" : "اقرأ بالإنجليزية"
  const hyperrun = "https://github.com/abdelkareemkobo/hyperrun"
  const otter = "https://github.com/abdelkareemkobo/seo_otter"
  const demo = stats.videos?.find(v => v.title.startsWith("SEO Otter"))
  return [
    {
      name: "QARI-OCR",
      task: en ? "Read Arabic scans" : "قراءة الصفحات الممسوحة ضوئيًا",
      description: en ? "A vision-language model for Arabic manuscripts and printed books. The model card documents the 4B release; the paper describes the earlier research." : "نموذج لقراءة الكتب والمخطوطات العربية. تشرح بطاقة النموذج استخدام إصدار ٤ مليارات معامل، وتعرض الورقة البحثية الإصدارات السابقة.",
      links: [[en ? "4B usage" : "استخدام إصدار 4B", `${modelURL(qariId)}#usage`], [en ? "Paper" : "الورقة البحثية", qariPaper]],
    },
    {
      name: "Bojji & Zarra",
      task: en ? "Find related sentences" : "البحث عن جمل متقاربة في المعنى",
      description: en ? "Static Arabic embeddings for CPU search. Compare similarity and retrieval results before choosing a model." : "نماذج تضمين ثابتة للعربية تعمل على المعالج المركزي. قارن نتائج التشابه والاسترجاع قبل اختيار النموذج.",
      links: [["Bojji", modelURL(bojjiId)], ["Zarra", modelURL(zarraId)], [en ? "Evaluation" : "التقييم بالإنجليزية", "/blog/posts/minishlab/blog_zaraah.html"]],
      downloads: (stats.models?.[bojjiId] ?? 0) + (stats.models?.[zarraId] ?? 0),
      snippet: {
        title: en ? "Try Zarra in Python" : "جرّب Zarra باستخدام بايثون", lang: "Python",
        code: `from model2vec import StaticModel

model = StaticModel.from_pretrained("${zarraId}")
vectors = model.encode(["مرحباً بالعالم"])`,
      },
    },
    {
      name: "Gemma Arabic tools",
      task: en ? "Call a tool in Arabic" : "استدعاء الأدوات بالعربية",
      description: en ? "A Gemma 3 fine-tune that searches with grep instead of a vector database." : "ضبطت Gemma 3 للبحث باستخدام grep بدلًا من قاعدة بيانات متجهات.",
      links: [[en ? "GGUF & adapter" : "ملفات GGUF والمحوّل", modelURL(gemmaId)], [en ? "Method" : "الطريقة بالإنجليزية", "/blog/posts/nlp/gemma_tool_calling.html"]],
      downloads: stats.models?.[gemmaId],
      snippet: {
        title: en ? "Load the adapter with llama.cpp" : "شغّل المحوّل باستخدام llama.cpp", lang: "Bash",
        code: `hf download ${gemmaId} --include '*.gguf' --local-dir gemma-ar
llama-cli -m gemma-ar/gemma-3-1b-it.Q4_K_M.gguf \\
  --lora gemma-ar/gemma3_ar_toolcall_lora.gguf`,
      },
    },
    {
      name: "HyperRun",
      task: en ? "Search documentation" : "البحث في التوثيق",
      description: en ? "A self-hosted question box for documentation sites, with ColGrep for code search." : "أداة تستضيفها على خادمك للإجابة عن أسئلة زوّار موقع التوثيق، وتستخدم ColGrep للبحث في الكود.",
      links: [[source, hyperrun], [en ? "Walkthrough" : "الشرح بالإنجليزية", "/blog/posts/nlp/embedding_world/hyperrun.html"]],
      stars: stats.repos?.hyperrun,
      snippet: { title: en ? "Set up HyperRun" : "إعداد HyperRun", lang: "Bash", code: `git clone ${hyperrun}\ncd hyperrun && uv sync` },
    },
    {
      name: "SEO Otter",
      task: en ? "Audit a website" : "تدقيق موقع",
      description: en ? "Inspect search queries and page performance using Google Search Console data." : "راجع عبارات البحث وأداء صفحات موقعك من بيانات Google Search Console.",
      links: [[source, otter], [en ? "Demo" : "فيديو", `https://www.youtube.com/watch?v=${demo?.id ?? "AMZbVEM1-Ck"}`]],
      stars: stats.repos?.seo_otter,
      snippet: { title: en ? "Install SEO Otter" : "تثبيت SEO Otter", lang: "Bash", code: `uv tool install git+${otter}.git\nseootter --help` },
    },
    {
      name: "Kobo Lab",
      task: en ? "Compare local inference runs" : "مقارنة أداء النماذج محليًا",
      description: en ? "Compare my results on a Snapdragon laptop and an RTX 5090, then try the public commands." : "قارن قياساتي على لابتوب بمعالج Snapdragon وبطاقة RTX 5090، وجرّب الأوامر المتاحة.",
      links: [
        [en ? "Compare runs" : "قارن النتائج", en ? "/en/lab/index.html" : "/lab/index.html"],
        [en ? "How I ran the models" : "كيف شغّلت النماذج؟", en ? "/en/local-ai.html" : "/local-ai.html"],
      ],
    },
    {
      name: "Arabic font search",
      task: en ? "Identify Arabic typefaces" : "التعرّف على الخطوط العربية",
      description: en ? "Match scans from historical Arabic books against 300 fonts with DINOv3 and Qdrant." : "مطابقة صور من كتب عربية قديمة مع ٣٠٠ خط باستخدام DINOv3 وQdrant.",
      links: [[read, "/blog/posts/nlp/dinvo3-for-arabic-scripts.html"]],
    },
    {
      name: "GPUVec",
      task: en ? "Compare cloud GPUs" : "مقارنة بطاقات الرسوميات السحابية",
      description: en ? "Compare GPU rental prices across providers for training and inference." : "مقارنة أسعار استئجار بطاقات الرسوميات من مزوّدين مختلفين للتدريب وتشغيل النماذج.",
      links: [[read, "/blog/posts/life_style/gpuvec.html"]],
    },
  ]
}

function projectsPage(files: Files, en: boolean) {
  const stats = readStats()
  return <div class="field-projects" dir={en ? "ltr" : "rtl"}>
    <div class="field-project-title">
      <h1>{en ? "Projects" : "المشاريع"}</h1>
      <a href="#projects">{en ? "All projects" : "كل المشاريع"} ↓</a>
    </div>
    {sakrSpotlight(files, en, stats)}
    <section class="field-catalogue" id="projects">
      <h2>{en ? "More models & tools" : "نماذج وأدوات أخرى"}</h2>
      {catalogue(en, stats).map((p, i) => <div class="field-project">
        <span class="field-number" dir="ltr">{String(i + 2).padStart(2, "0")}</span>
        <h3><bdi lang="en">{p.name}</bdi></h3>
        <div>
          <strong>{p.task}</strong>
          <p>{p.description}</p>
          {!!p.downloads && <small>{short(p.downloads)} {en ? "downloads" : "تنزيلاً"}</small>}
          {!!p.stars && <small>{p.stars} {en ? "GitHub stars" : "نجمة على GitHub"}</small>}
        </div>
        <div class="field-resources">{p.links.map(([label, href]) => <a href={href}>{label} ↗</a>)}</div>
        {p.snippet && example(p.snippet, en)}
      </div>)}
    </section>
    <section class="field-catalogue">
      <h2>{en ? "Writing in progress" : "قيد الكتابة"}</h2>
      {drafts.map(d => <div class="field-draft">
        <h3>{en ? d.en : d.ar}</h3>
        <p>{en ? d.enNote : d.arNote}</p>
      </div>)}
    </section>
    <div class="field-resources field-more">
      <a href="/papers.html">{en ? "Research papers" : "الأوراق البحثية"}</a>
      <a href={en ? "/en/lab/index.html" : "/lab/index.html"}>{en ? "Kobo Lab" : "مختبر كوبو"}</a>
      <a href={en ? "/en/digital-art/index.html" : "/digital-art/index.html"}>{en ? "Digital art" : "الفن الرقمي"}</a>
      <a href={en ? "/publish.html" : "/en/publish.html"} lang={en ? "ar" : "en"}>{en ? "المشاريع بالعربية" : "Projects in English"}</a>
    </div>
  </div>
}

function homePage(files: Files, en: boolean) {
  const stats = readStats()
  const series = readingPath(files, "local-ai", en)
  const experiment = series?.stories.find(story => story.slug === "blog/snapdragon-x2-npu-hybrid-llm")
  const projects = en ? "/en/publish.html" : "/publish.html"
  const lab = en ? "/en/lab/index.html" : "/lab/index.html"
  const arrow = en ? "→" : "←"
  const picks = [
    { title: "QARI-OCR", href: modelURL(qariId), detail: en ? "Read Arabic text from scanned pages and manuscripts." : "تحويل صفحات الكتب والمخطوطات إلى نص عربي." },
    { title: "Bojji", href: modelURL(bojjiId), detail: en ? "Find similar Arabic sentences using CPU embeddings." : "البحث عن جمل متقاربة في المعنى على المعالج العادي." },
    { title: "Cohere Transcribe 2", href: lab, detail: en ? "How long does it take to transcribe ten seconds of Arabic?" : "كم يستغرق تفريغ عشر ثوانٍ من الصوت العربي؟" },
  ]

  return <div class="field-home" dir={en ? "ltr" : "rtl"}>
    <section class="field-hero">
      <h1>{en ? <>How small can an<br />Arabic model be?</> : <>ما أصغر نموذج يمكنه<br />توليد نص عربي؟</>}</h1>
      <img class="field-plate" src="/static/field/arabic.svg" width="1000" height="316" loading="eager" fetchPriority="high"
        alt={en ? "The word العربية in Ruqaa script between two eight-pointed rosettes" : "العربية بخط الرقعة بين زخرفتين ثمانيّتين"} />
    </section>
    <section class="field-strip">
      <p>{en ? "I’m Kareem, an AI engineer in Egypt. I trained Sakr, a 50-million-parameter model that generates Arabic text on a CPU." : "أنا عبد الكريم الخطيب. درّبت صقر، نموذجًا بـ٥٠ مليون معامل، ليولّد نصوصًا عربية على المعالج العادي من غير كارت شاشة."}</p>
      <div class="field-actions">
        <a class="field-action" href={modelURL(sakrId)}>{en ? "Get Sakr" : "نموذج صقر"} <span aria-hidden="true">↗</span></a>
        <a href={pageURL(sakrArticle)} hrefLang="ar">{en ? <>How I trained it · <bdi lang="ar">عربي</bdi></> : "كيف درّبته؟"} <span aria-hidden="true">{arrow}</span></a>
      </div>
    </section>
    <section class="field-selection" id="projects">
      <div>
        <span class="field-label">{en ? "Selected work" : "من أعمالي"}</span>
        <h2>{en ? "Arabic on your own hardware" : "العربية على جهازك"}</h2>
      </div>
      <div>
        {picks.map(({ title, href, detail }, i) => <a class="field-row" href={href}>
          <span class="field-number" dir="ltr">{String(i + 1).padStart(2, "0")}</span>
          <span><bdi lang="en">{title}</bdi><small>{detail}</small></span>
          <span aria-hidden="true">{href.startsWith("/") ? arrow : "↗"}</span>
        </a>)}
        <div class="field-resources">
          <a href={projects}>{en ? "All projects" : "كل المشاريع"} {arrow}</a>
          <a href={`${projects}#sakr`}>{en ? "Try Sakr" : "جرّب صقر"} {arrow}</a>
          <a href={en ? "/en/digital-art/index.html" : "/digital-art/index.html"}>{en ? "Digital art" : "الفن الرقمي"} {arrow}</a>
        </div>
      </div>
    </section>
    {experiment && <section class="field-experiment">
      <div>
        <span class="field-label">{en ? "From the notebook" : "سلسلة تجارب"}</span>
        <h2>{en ? "One model, two processors. Why share the weights?" : "كيف تستفيد من معالجين ونسخة واحدة من النموذج؟"}</h2>
        <p>{en ? "My laptop reads the prompt on the NPU and writes the answer on the CPU. Here’s how I got both to use the same copy of the model." : "أقرأ السؤال على المعالج العصبي وأولّد الإجابة على المعالج المركزي. هذه تجاربي على لابتوب لينكس."}</p>
        <a class="field-action" href={pageURL(String(experiment.slug))} hrefLang="en">{en ? "Read the experiment" : "اقرأ التجربة بالإنجليزية"} <span aria-hidden="true">{arrow}</span></a>
      </div>
      <img class="field-plate" src="/static/field/die.webp" width="1260" height="793" loading="lazy" alt="" />
    </section>}
    {series && <SeriesFeature path={series} />}
    <section class="field-selection">
      <div>
        <span class="field-label">{en ? "Research" : "أبحاث"}</span>
        <h2>{en ? "Selected papers" : "أوراق مختارة"}</h2>
        <div class="field-resources">
          <a href="/papers.html">{en ? "All research" : "كل الأبحاث"}</a>
          <a href={scholar}>Google Scholar ↗</a>
        </div>
      </div>
      <div>
        {allPapers.filter(p => p.selected).map(p => <a class="field-row" href={p.link}>
          <span class="field-number" dir="ltr">{p.year}</span>
          <span lang="en" dir="ltr">{p.title}<small>{p.venue}</small></span>
          <span aria-hidden="true">↗</span>
        </a>)}
        <div class="field-resources">{contribution(en)}</div>
      </div>
    </section>
    <div class="field-evidence">
      {!!stats.hfDownloads && <a href="https://huggingface.co/Abdelkareem"><b dir="ltr">{short(stats.hfDownloads)}</b> {en ? "model & dataset downloads" : "تنزيل للنماذج والبيانات"}</a>}
      <a href="/papers.html"><b>{allPapers.length}</b> {en ? "research papers" : "أوراق بحثية"}</a>
      {!!stats.hfModelCount && <a href="https://huggingface.co/models?author=Abdelkareem"><b>{stats.hfModelCount}</b> {en ? "models on Hugging Face" : "نموذجًا على Hugging Face"}</a>}
    </div>
  </div>
}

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
    if (slug === "index" || slug === "en/index") return homePage(allFiles, slug === "en/index")
    if (slug === "publish" || slug === "en/publish") return projectsPage(allFiles, slug === "en/publish")
    if (slug === "about" || slug === "en/about") {
      const en = slug === "en/about"
      return <div class="home about-page" dir={en ? "ltr" : "rtl"}>
        <p class="projects-intro">{en ? "I build smaller, faster Arabic models and AI systems that are used in real products. My interests are text embeddings, semantic search, on-device AI and Arabic speech recognition." : "أعمل على بناء نماذج عربية أصغر وأسرع، وأنظمة ذكاء اصطناعي تُستخدم في منتجات حقيقية. تدور اهتماماتي حول نماذج التضمين، والبحث الدلالي، وتشغيل النماذج على الأجهزة، والتعرّف على الكلام العربي."}</p>
        <TelegramNote en={en} />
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
          <li><b dir="ltr">Scientific Reports · IEEE Access</b>{en ? "selected journals" : "من المجلات العلمية"}</li>
        </ul>
        {research.map(group => <section class="paper-group">
          <h2 class="home-label">{en ? group.en : group.ar}</h2>
          <div class="paper-list">{group.papers.map(p => <a class="paper-card" href={p.link}>
            <span class="pcard-icon">{svg(group.icon === "ocr" ? ocrIcon : stopIcons[group.icon])}</span>
            <span class="paper-body">
              <span class="paper-meta" dir="ltr"><span class="paper-venue">{p.venue}</span><span>{p.year}</span>{p.cites ? <span>{p.cites} {en ? "citations" : "استشهاد"}</span> : null}</span>
              <span class="paper-title" dir="ltr" lang="en">{p.title}</span>
              <span class="chip">{p.site} ↗</span>
            </span>
          </a>)}</div>
        </section>)}
        <section class="paper-group">
          <h2 class="home-label">{en ? "Benchmark contribution" : "مساهمة في تقييم النماذج"}</h2>
          <p>{contribution(en)}</p>
        </section>
      </div>
    }
    return null
  }

  // Project examples and Lab recipes share the same clipboard behavior.
  const copyScript = `(() => {
    if (window.kareemCopyReady) return; window.kareemCopyReady = true;
    const samples = document.querySelector('.sakr-samples');
    if (samples) {
      const choices = samples.querySelectorAll('.sakr-choices button');
      const prompt = samples.querySelector('code bdi');
      const copy = samples.querySelector('[data-copy]');
      choices.forEach(choice => choice.addEventListener('click', () => {
        choices.forEach(other => {
          other.setAttribute('aria-pressed', String(other === choice));
          document.getElementById(other.getAttribute('aria-controls')).hidden = other !== choice;
        });
        prompt.textContent = choice.textContent;
        copy.textContent = copy.dataset.label;
        copy.classList.remove('copied');
      }));
    }
    document.querySelectorAll('[data-copy]').forEach(button => {
      const code = button.closest('.field-example, .codebox, figure, pre')?.querySelector('code');
      if (!code) return;
      const ar = document.documentElement.lang.startsWith('ar');
      button.dataset.label = button.textContent;
      let timer;
      button.addEventListener('click', async () => {
        const text = code.textContent.replace(/\\n$/, '');
        let ok = false;
        try { await navigator.clipboard.writeText(text); ok = true; } catch {
          window.getSelection().selectAllChildren(code);
          try { ok = document.execCommand('copy'); } catch {}
          if (ok) window.getSelection().removeAllRanges();
        }
        if (code.textContent.replace(/\\n$/, '') !== text) return;
        clearTimeout(timer);
        button.textContent = ok ? (ar ? 'تم النسخ' : 'Copied') : (ar ? 'تم التحديد، انسخ يدويًا' : 'Selected — copy manually');
        button.classList.toggle('copied', ok);
        timer = setTimeout(() => { button.textContent = button.dataset.label; button.classList.remove('copied'); }, 2000);
      });
    });
  })();`
  Home.afterDOMLoaded = copyScript + `(() => {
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
