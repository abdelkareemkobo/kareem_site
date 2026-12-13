import { QuartzComponent, QuartzComponentConstructor } from "./types"
import { coverArt } from "./KareemCover"
import internalTags from "../../data/internal-tags.json"

export const isTopic = (tag: string) => !!tag && !internalTags.includes(tag.toLowerCase())
const labels: Record<string, string> = {
  embedding: "نماذج التضمين",
  nlp: "معالجة اللغة الطبيعية",
  arabic: "اللغة العربية",
  qdrant: "Qdrant",
  sparse: "البحث المتناثر",
  transformers: "المحوّلات",
  vector_db: "قواعد البيانات المتجهية",
  benchmark: "اختبارات الأداء",
  papers: "أوراق بحثية",
  architecture: "بنية النماذج",
  llm: "النماذج اللغوية",
  "fine-tuning": "الضبط الدقيق",
  "tool-calling": "استدعاء الأدوات",
  "local-llm": "تشغيل النماذج اللغوية محليًا",
  "machine-learning": "تعلّم الآلة",
  "arabic-nlp": "معالجة اللغة العربية",
  speech_recognition: "التعرّف على الكلام",
  tts: "تحويل النص إلى صوت",
  bm25: "BM25",
  "blog/learn/concept": "شرح المفاهيم",
  "blog/learn/journey": "تجارب شخصية",
  "blog/opinion/tech": "آراء في التقنية",
  "blog/review/book": "مراجعات الكتب",
}
export const tagLabel = (tag: string) => tag === "index" || !tag ? "تصفّح المواضيع" : labels[tag] ?? tag.replaceAll("_", " ")
const noteCount = (count: number) => count === 1 ? "ملاحظة واحدة" : count === 2 ? "ملاحظتان" : `${count} ${count <= 10 ? "ملاحظات" : "ملاحظة"}`
const tagURL = (tag: string) => `/tags/${tag.split("/").map(encodeURIComponent).join("/")}.html`

export default (() => {
  const Tags: QuartzComponent = ({ fileData, allFiles }) => {
    const tag = String(fileData.slug).replace(/^tags\/?/, "")
    const publicNotes = allFiles.filter(note => note.frontmatter?.publish === true && note.unlisted !== true && !note.frontmatter?.listing)
    if (!tag || tag === "index") {
      const counts = new Map<string, number>()
      for (const note of publicNotes) for (const topic of new Set(note.frontmatter?.tags ?? [])) {
        if (isTopic(topic)) counts.set(topic, (counts.get(topic) ?? 0) + 1)
      }
      const topics = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      return <section class="tag-directory" dir="rtl">
        <p class="tag-intro">اختر موضوعاً لاستكشاف المقالات والتجارب والملاحظات المرتبطة به.</p>
        <label class="topic-filter-label">ابحث عن موضوع
          <input class="topic-filter" type="search" dir="auto" placeholder="مثل: التضمين، الصوت، embedding…" />
        </label>
        <p class="topic-filter-status" aria-live="polite"></p>
        <div class="topic-grid">{topics.map(([topic, count]) =>
          <a href={tagURL(topic)} data-topic={topic}><span>{tagLabel(topic)}</span><small>{noteCount(count)}</small></a>
        )}</div>
      </section>
    }
    const notes = publicNotes.filter(note => (note.frontmatter?.tags ?? []).some(topic => topic === tag || topic.startsWith(tag + "/")))
      .sort((a, b) => tag === "bm25"
        ? Number(a.frontmatter?.seriesStep ?? Infinity) - Number(b.frontmatter?.seriesStep ?? Infinity)
        : String(b.frontmatter?.date ?? "").localeCompare(String(a.frontmatter?.date ?? "")))
    return <section class="tag-collection" dir="rtl"><div class="tag-intro"><p>مقالات وتجارب وملاحظات حول <strong>{tagLabel(tag)}</strong>.</p><div class="tag-collection-meta"><span>{noteCount(notes.length)}</span><span dir="ltr">#{tag}</span><a href="/tags/index.html">جميع المواضيع ←</a></div></div><div class="note-grid">{notes.map(note => {
      const href = `/${note.slug}.html`
      const topics = (note.frontmatter?.tags ?? []).filter(topic => topic !== tag && isTopic(topic)).slice(0, 3)
      const date = String(note.frontmatter?.date ?? "")
      return <article class="note-card" lang={String(note.frontmatter?.lang ?? "ar")} dir={note.frontmatter?.dir === "ltr" ? "ltr" : "rtl"}>
        <a class="note-cover" href={href} tabIndex={-1} aria-hidden="true">
          <img class="field-plate field-thumb" src={coverArt(note)} width="128" height="96" alt="" loading="lazy" decoding="async" />
        </a>
        <div class="note-card-body">{date && <time dateTime={date}>{date}</time>}<h2><a href={href}>{note.frontmatter?.title}</a></h2><p>{String(note.frontmatter?.description ?? note.description ?? "").slice(0, 240)}</p><div class="topic-links">{topics.map(topic => <a href={tagURL(topic)}>{tagLabel(topic)}</a>)}</div></div>
      </article>
    })}</div></section>
  }
  Tags.afterDOMLoaded = `(() => {
    const setup = () => {
      const input = document.querySelector('.topic-filter');
      if (!input || input.dataset.bound) return;
      input.dataset.bound = 'true';
      const normalize = text => text.toLowerCase().replace(/[\\u064B-\\u065F]/g, '').replace(/[-_\\s/]+/g, ' ').trim();
      const cards = [...document.querySelectorAll('.topic-grid > a')].map(card =>
        [card, normalize(card.firstElementChild.textContent + ' ' + card.dataset.topic)]);
      const status = document.querySelector('.topic-filter-status');
      const filter = () => {
        const query = normalize(input.value);
        let count = 0;
        for (const [card, name] of cards) {
          card.hidden = !name.includes(query);
          if (!card.hidden) count++;
        }
        status.textContent = count === 1 ? 'موضوع واحد' : count === 2 ? 'موضوعان' : count ? count + ' موضوعاً' : 'لا توجد مواضيع مطابقة';
      };
      input.addEventListener('input', filter);
      filter();
    };
    document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', setup) : setup();
    document.addEventListener('nav', setup);
  })();`
  return Tags
}) satisfies QuartzComponentConstructor
