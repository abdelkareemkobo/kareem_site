import type { ComponentChildren } from "preact"
import type { QuartzComponent, QuartzComponentConstructor } from "./types"

const artwork = "/static/digital-art"
const pieces = [
  { id: "khati", image: "khati", width: 466, height: 466, en: "Prayer watch face", ar: "واجهة ساعة للصلاة", altEn: "Round dark-green Huawei Watch GT 4 face showing the time and the five daily prayer times", altAr: "واجهة ساعة Huawei GT 4 دائرية خضراء تعرض الوقت ومواقيت الصلاة الخمس" },
  { id: "watch-faces", image: "collection-preview", width: 888, height: 592, en: "Watch face collection", ar: "مجموعة واجهات ساعة", altEn: "Five round Huawei watch faces in Omarchy desktop theme colours", altAr: "خمس واجهات ساعة هواوي دائرية بألوان سمات سطح مكتب Omarchy" },
  { id: "freebuds", image: "freebuds", width: 592, height: 817, en: "Omarchy plugin", ar: "إضافة لـ Omarchy", altEn: "Huawei FreeBuds 7i panel on the Omarchy desktop with battery levels and music controls", altAr: "لوحة سماعات Huawei FreeBuds 7i على سطح مكتب Omarchy تعرض البطارية والتحكم في الموسيقى" },
  { id: "watch-gt4", image: "watch-gt4", width: 429, height: 579, en: "Omarchy plugin", ar: "إضافة لـ Omarchy", altEn: "Huawei Watch GT 4 panel on the Omarchy desktop showing the watch connection and daily activity", altAr: "لوحة ساعة Huawei Watch GT 4 على سطح مكتب Omarchy تعرض حالة الاتصال والنشاط اليومي" },
] as const

export function galleryCover(slug: string) {
  const piece = pieces.find(item => item.id === slug.split("/").at(-1))
  return `${artwork}/${piece?.image ?? "collection-preview"}.png`
}

const themes = [
  { id: "tokyo-night", name: "Tokyo Night", colors: ["#1a1b26", "#7aa2f7", "#bb9af7", "#c0caf5"] },
  { id: "catppuccin-latte", name: "Catppuccin Latte", colors: ["#eff1f5", "#1e66f5", "#8839ef", "#4c4f69"] },
  { id: "gruvbox", name: "Gruvbox", colors: ["#282828", "#fabd2f", "#fb4934", "#ebdbb2"] },
  { id: "everforest", name: "Everforest", colors: ["#2d353b", "#a7c080", "#83c092", "#d3c6aa"] },
  { id: "hackerman", name: "Hackerman", colors: ["#0b0e17", "#7cff98", "#7ee7ef", "#e2f0ee"] },
] as const

const prayers = [
  { en: "Fajr", ar: "الفجر", time: "05:04" },
  { en: "Dhuhr", ar: "الظهر", time: "11:45" },
  { en: "Asr", ar: "العصر", time: "14:33" },
  { en: "Maghrib", ar: "المغرب", time: "16:52" },
  { en: "Isha", ar: "العشاء", time: "18:16" },
] as const

function Demo({ id, en, children }: { id: string; en: boolean; children: ComponentChildren }) {
  return <section class="art-demo" data-art-demo={id} lang={en ? "en" : "ar"} aria-labelledby="demo-title" id="demo">
    <header class="art-demo-heading">
      <h2 id="demo-title">{en ? "Try the demo" : "جرّب بنفسك"}</h2>
      <span>{en ? "Simulation · Sample data" : "محاكاة · بيانات تجريبية"}</span>
    </header>
    <fieldset class="art-demo-controls" aria-labelledby="demo-title" data-demo-controls disabled>
      {children}
    </fieldset>
    <noscript>{en ? "Enable JavaScript to use the controls." : "فعّل JavaScript لاستخدام أدوات المحاكاة."}</noscript>
  </section>
}

function Transport({ en }: { en: boolean }) {
  return <div class="art-actions" dir="ltr">
    <button type="button" data-action="previous" aria-label={en ? "Previous track" : "المقطع السابق"}>‹‹</button>
    <button type="button" data-action="play" aria-label={en ? "Pause" : "إيقاف مؤقت"}>{en ? "Pause" : "إيقاف مؤقت"}</button>
    <button type="button" data-action="next" aria-label={en ? "Next track" : "المقطع التالي"}>››</button>
  </div>
}

function FreeBuds({ en }: { en: boolean }) {
  const modes = en ? ["Off", "Cancel noise", "Awareness"] : ["إيقاف", "عزل الضوضاء", "سماع المحيط"]
  return <Demo id="freebuds" en={en}>
    <div class="art-demo-grid">
      <div class="art-device-panel">
        <div class="art-device-heading"><strong dir="ltr">FreeBuds 7i</strong><span class="art-pill">{en ? "Connected" : "متصلة"}</span></div>
        <dl class="art-readings">{(en ? ["Left bud", "Right bud", "Case"] : ["اليسرى", "اليمنى", "العلبة"]).map((name, index) => <div key={name}>
          <dt>{name}</dt><dd dir="ltr">{[78, 76, 54][index]}%</dd>
        </div>)}</dl>
        <div class="art-player">
          <span class="art-label">{en ? "Now playing" : "يعمل الآن"}</span>
          <strong data-output="track" dir="ltr" aria-live="polite">Midnight Signal</strong>
          <Transport en={en} />
        </div>
      </div>
      <div class="art-device-panel">
        <strong id="noise-label">{en ? "Noise control" : "التحكم في الضوضاء"}</strong>
        <div class="art-actions" role="group" aria-labelledby="noise-label">
          {modes.map((name, index) => <button key={name} type="button" data-action="noise" data-choice={index} aria-pressed={index === 1}>{name}</button>)}
        </div>
        <p class="art-feedback" data-output="noise" role="status">{en ? "Noise cancellation is on." : "عزل الضوضاء مفعّل."}</p>
        <div class="art-divider" />
        <button class="art-primary" type="button" data-action="mic" aria-pressed="false">{en ? "Start a sample call" : "ابدأ مكالمة تجريبية"}</button>
        <p class="art-feedback" data-output="mic" role="status">{en ? "Microphone idle" : "الميكروفون غير مستخدم"}</p>
      </div>
    </div>
  </Demo>
}

function WatchGT4({ en }: { en: boolean }) {
  return <Demo id="watch-gt4" en={en}>
    <div class="art-demo-grid">
      <div class="art-device-panel">
        <div class="art-device-heading">
          <strong dir="ltr">Watch GT 4</strong>
          <span class="art-pill" data-output="connection" role="status">{en ? "Connected" : "متصلة"}</span>
        </div>
        <dl class="art-readings">
          <div><dt>{en ? "Battery" : "البطارية"}</dt><dd dir="ltr">74%</dd></div>
          <div><dt>{en ? "Steps" : "الخطوات"}</dt><dd dir="ltr">4,280</dd></div>
          <div><dt>{en ? "Queued" : "في الانتظار"}</dt><dd dir="ltr" data-output="queue" aria-live="polite">0</dd></div>
        </dl>
        <div class="art-actions">
          <button type="button" data-action="connection">{en ? "Disconnect watch" : "افصل الساعة"}</button>
          <button class="art-primary" type="button" data-action="notice">{en ? "Send test notification" : "أرسل إشعارًا تجريبيًا"}</button>
        </div>
        <p class="art-feedback" data-output="notice" role="status">{en ? "Waiting for a notification." : "بانتظار إشعار."}</p>
      </div>
      <div class="art-device-panel art-remote">
        <span class="art-label" dir="ltr">Assistant·TODAY</span>
        <strong data-output="track" dir="ltr" aria-live="polite">Midnight Signal</strong>
        <Transport en={en} />
        <p class="art-feedback" data-output="player" role="status">{en ? "Playing on Linux" : "يعمل على لينكس"}</p>
      </div>
    </div>
  </Demo>
}

function Faces({ en }: { en: boolean }) {
  const first = themes[0]
  return <Demo id="watch-faces" en={en}>
    <div class="art-demo-grid art-face-demo">
      <div class="art-face-stage">
        <img src={artwork + "/" + first.id + ".png"} data-output="face" alt={first.name} width="466" height="466" />
      </div>
      <div class="art-device-panel">
        <strong id="face-label">{en ? "Choose an Omarchy theme" : "اختر سمة Omarchy"}</strong>
        <div class="art-actions art-theme-picker" role="group" aria-labelledby="face-label" dir="ltr">
          {themes.map(theme => <button key={theme.id} type="button" data-action="theme" data-src={artwork + "/" + theme.id + ".png"} data-colors={theme.colors.join(",")} aria-pressed={theme === first}>{theme.name}</button>)}
        </div>
        <div class="art-palette" aria-hidden="true">{first.colors.map(color => <span key={color} style={{ backgroundColor: color }} />)}</div>
        <p class="art-feedback" data-output="theme" role="status" dir="auto">{first.name}</p>
      </div>
    </div>
  </Demo>
}

const arDigits = (text: string, en: boolean) => en ? text : text.replace(/[0-9]/g, d => "٠١٢٣٤٥٦٧٨٩"[Number(d)])

function Khati({ en }: { en: boolean }) {
  return <Demo id="khati" en={en}>
    <div class="art-demo-grid">
      <div class="art-prayer-face" aria-label={en ? "Simulated watch face" : "محاكاة واجهة الساعة"}>
        <strong class="art-prayer-name" lang="ar" dir="rtl">خطي</strong>
        <output class="art-prayer-clock" data-output="clock" dir="ltr">{arDigits("13:15", en)}</output>
        <div class="art-prayer-next" aria-live="polite">
          <div><span>{en ? "Next prayer" : "الصلاة القادمة"}</span><strong data-output="prayer">{en ? "Asr" : "العصر"}</strong></div>
          <div><span>{en ? "Time left" : "الوقت المتبقي"}</span><strong data-output="remaining">{en ? "1h 18m" : "١ س ١٨ د"}</strong></div>
        </div>
        <progress aria-label={en ? "Time elapsed since the last prayer" : "الوقت منذ الصلاة السابقة"} data-output="progress" value="54" max="100" />
        <div class="art-prayer-times">{prayers.map(prayer => <div data-prayer={prayer.time} key={prayer.en}>
          <span>{en ? prayer.en : prayer.ar}</span><time dir="ltr" dateTime={prayer.time}>{arDigits(prayer.time, en)}</time>
        </div>)}</div>
      </div>
      <div class="art-device-panel">
        <label for="demo-time"><strong>{en ? "Set sample time" : "اضبط وقت المحاكاة"}</strong></label>
        <input type="range" id="demo-time" min="0" max="1439" step="1" value="795" aria-valuetext={arDigits("13:15", en)} />
        <div class="art-divider" />
        <div class="art-device-heading">
          <strong>{en ? "Mosque walk" : "المشي إلى المسجد"}</strong>
          <span class="art-pill" data-output="walk" role="status">{en ? "Ready" : "جاهز"}</span>
        </div>
        <output class="art-step-count" data-output="steps" aria-live="polite" aria-label={en ? "Walk steps" : "خطوات المشي"}>0</output>
        <div class="art-actions">
          <button class="art-primary" type="button" data-action="walk">{en ? "Start walk" : "ابدأ المشي"}</button>
          <button type="button" data-action="step" disabled>{en ? "Add 120 steps" : "أضف ١٢٠ خطوة"}</button>
        </div>
      </div>
    </div>
  </Demo>
}

const demos = { khati: Khati, "watch-faces": Faces, freebuds: FreeBuds, "watch-gt4": WatchGT4 }

export function isDigitalArtGallery(slug: string) {
  return slug === "digital-art/index" || slug === "en/digital-art/index"
}

export const DigitalArtGallery: QuartzComponent = ({ fileData, allFiles }) => {
  const slug = String(fileData.slug)
  if (!isDigitalArtGallery(slug)) return null
  const en = slug.startsWith("en/")
  const base = en ? "/en/digital-art" : "/digital-art"
  return <section class="digital-art art-card-grid" aria-label={en ? "Digital Art gallery" : "معرض الفن الرقمي"}>
    {pieces.map(piece => {
      const route = base + "/" + piece.id
      const note = allFiles.find(file => "/" + file.slug === route)?.frontmatter
      if (!note) return null
      return <a class="art-card" href={route + ".html"} key={piece.id} data-piece={piece.id} data-no-popover="true">
        <div class="art-cover"><img src={artwork + "/" + piece.image + ".png"} alt={en ? piece.altEn : piece.altAr} width={piece.width} height={piece.height} decoding="async" /></div>
        <div class="art-card-copy">
          <p class="art-label">{en ? piece.en : piece.ar}</p>
          <h2 dir="auto">{note.title}</h2>
          <p>{note.description}</p>
          <span class="art-card-action">{en ? "Read and try the demo →" : "اقرأ وجرّب المحاكاة ←"}</span>
        </div>
      </a>
    })}
  </section>
}

export default (() => {
  const DigitalArt: QuartzComponent = ({ fileData }) => {
    const slug = String(fileData.slug)
    const match = /^(en\/)?digital-art\/(khati|watch-faces|freebuds|watch-gt4)$/.exec(slug)
    if (!match) return null
    const en = Boolean(match[1])
    const base = en ? "/en/digital-art" : "/digital-art"
    const Simulator = demos[match[2] as keyof typeof demos]
    return <div class="digital-art">
      <a class="art-back" href={base + "/index.html"}>{en ? "← Digital Art" : "فن رقمي ←"}</a>
      <p class="art-intro">{fileData.frontmatter?.description}</p>
      <Simulator en={en} />
    </div>
  }
  DigitalArt.afterDOMLoaded = `if (document.querySelector("[data-art-demo]")) import("./quartz/components/scripts/digital-art.inline.ts")`
  return DigitalArt
}) satisfies QuartzComponentConstructor
