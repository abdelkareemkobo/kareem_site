import type { QuartzPluginData } from "../plugins/vfile"

const plates = {
  arabic: "arabic.svg", book: "folio.svg", chip: "die.webp", falcon: "sakr.svg",
  buds: "plates/buds.svg", compass: "plates/compass.svg", gpu: "plates/gpu.svg",
  index: "plates/index.svg", keys: "plates/keys.svg", laptop: "plates/laptop.svg",
  lens: "plates/lens.svg", mic: "plates/mic.svg", pen: "plates/pen.svg",
  tablet: "plates/tablet.svg", tower: "plates/tower.svg", vector: "plates/vector.svg",
  watch: "plates/watch.svg", nutrition: "plates/nutrition.svg",
}

type Plate = keyof typeof plates

// Series share a visual vocabulary. Prefer the subject over incidental tags
// (e.g. a laptop review can mention both GPUs and Linux).
const subjects: [RegExp, Plate][] = [
  [/zenbook|laptop|labtop|حاسوب محمول/i, "laptop"],
  [/freebuds|earbuds/i, "buds"],
  [/watch[ _-]?gt/i, "watch"],
  [/mate[ _-]?pad|one[ _-]?plus[ _-]?pad|tablet/i, "tablet"],
  [/calorie|proteinai|protienai|كالوري|بروتين/i, "nutrition"],
  [/building (?:a|ai) pc/i, "tower"],
  [/sakr|صقر/i, "falcon"],
  [/cohere|transcrib|speech|\btts\b|livekit|voice|صوت/i, "mic"],
  [/\bgpu|rtx[ -]?\d|cuda/i, "gpu"],
  [/snapdragon|inkling|qwen|hexagon|arm64|armv8|llama\.cpp|litert|npu/i, "chip"],
  [/arabic (books|tokenizer)|quran|tarteel|القرآن/i, "arabic"],
  [/vector databases|from scratch|research experiences/i, "book"],
  [/pyversity|semantic search|embedding|colpali/i, "vector"],
  [/\bseo\b|google ads|benchmark|mteb|pricing|تحسين محركات/i, "lens"],
  [/\bbm25|colbert|qdrant|\bsearch\b|retrieval|indexing|البحث/i, "index"],
  [/vector|transformer|federated|math|rag\b|تضمين/i, "vector"],
  [/blogging|substack|writing|publishing|youtube|تدوين|يوتيوب/i, "pen"],
  [/python|llm|tool|code|rust|cloudflare|fasthtml|ollama|engineer interview/i, "keys"],
  [/minimalism|journey|career|failures|privacy|تأملات|بوصلة|بوصلتك|الرقمية/i, "compass"],
]

function subject(note: QuartzPluginData): Plate {
  const meta = note.frontmatter
  const override = String(meta?.plate ?? "")
  if (Object.hasOwn(plates, override)) return override as Plate
  const slug = String(note.slug).replace(/^en\//, "")
  if (slug === "index") return "arabic"
  if (slug === "publish") return "falcon"
  if (slug === "lab/index" || slug === "local-ai") return "chip"
  if (slug === "papers" || slug === "blog/feed") return "book"
  if (slug === "til/index") return "pen"
  const topic = `${meta?.title ?? ""} ${slug.split("/").at(-1)}`.replaceAll("_", " ")
  return subjects.find(([pattern]) => pattern.test(topic))?.[1]
    ?? (meta?.section === "til" ? "pen" : meta?.section === "lab" ? "chip" : "book")
}

export function coverArt(note: QuartzPluginData) {
  return `/static/field/${plates[subject(note)]}`
}
