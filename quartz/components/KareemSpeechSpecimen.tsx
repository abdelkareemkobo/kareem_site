// Peaks of the Arabic FLEURS sample, measured over 360 equal intervals.
const wave = [
  1,1,1,1,1,2,1,4,2,15,5,2,2,41,2,1,2,1,5,2,30,79,70,77,65,43,6,3,50,96,
  94,20,12,80,86,81,63,43,32,45,48,16,19,5,1,4,18,25,29,15,23,37,64,77,97,97,87,91,99,95,
  58,45,38,29,29,26,28,69,73,54,5,12,77,74,36,32,30,40,40,21,19,45,27,26,16,12,12,9,12,23,
  30,31,18,45,67,51,17,15,12,44,3,81,60,46,33,8,3,1,8,3,3,3,4,6,5,5,1,8,57,96,
  78,21,7,33,34,19,23,74,84,82,14,13,16,14,17,23,52,36,45,41,24,24,29,29,82,96,96,98,74,60,
  64,31,19,26,24,11,9,5,3,2,2,2,3,4,3,3,2,1,1,1,20,24,29,31,30,28,24,25,45,48,
  25,9,4,1,69,97,95,58,11,12,12,17,27,60,85,83,97,99,71,15,14,9,6,63,48,65,61,41,44,42,
  40,65,48,82,79,67,27,18,16,14,9,4,39,28,26,26,18,19,17,30,47,63,53,81,97,97,61,30,42,33,
  14,17,22,11,25,40,48,71,65,72,43,18,14,8,1,1,15,33,42,46,58,93,97,95,68,9,5,44,92,80,
  60,22,7,8,9,4,4,31,35,58,47,24,46,77,94,55,45,51,29,31,24,95,96,82,40,44,61,38,23,23,
  25,19,23,48,70,69,70,66,27,65,71,62,64,41,46,54,17,5,3,1,1,1,1,9,7,7,5,2,1,1,
  1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
].map((peak, i) => `M${2 * i + 1} -${peak}v${2 * peak}`).join("")

const clip = "/static/cohere2-ar.mp3"

export default function SpeechSpecimen({ en }: { en: boolean }) {
  return <>
    <p class="reading-scope">
      {en ? "All 64 tokens matched PyTorch on this clip, not a human reference. On additional Arabic audio, the optional 4-bit decoder matched 132 of 133 tokens."
        : <>تطابقت الرموز الـ٦٤ في هذا المقطع مع ناتج <bdi>PyTorch</bdi>، لا مع نص راجعه إنسان. وفي اختبار عربي إضافي، طابق المفكّك الاختياري بدقّة ٤ بت ١٣٢ من ١٣٣ رمزًا.</>}
    </p>
    <figure class="reading-specimen" dir="ltr">
      <figcaption lang="en"><span>FLEURS / AR</span><span>10.02 s</span></figcaption>
      <audio src={clip} controls preload="none" aria-label={en ? "Arabic speech sample" : "عيّنة صوتية بالعربية"} />
      <div class="specimen-controls" hidden>
        <div class="specimen-player">
          <button type="button" aria-label={en ? "Play Arabic clip" : "تشغيل التسجيل العربي"} data-pause={en ? "Pause Arabic clip" : "إيقاف مؤقت"}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3v18l15-9z" /></svg>
          </button>
          <svg class="specimen-wave" viewBox="0 -80 720 160" preserveAspectRatio="none" aria-hidden="true">
            <path transform="scale(1 .74)" stroke="currentColor" stroke-width="1.45" d={wave} />
          </svg>
        </div>
        <input type="range" min="0" max="10.02" value="0" step="0.01" aria-label={en ? "Playback position" : "موضع التشغيل"} />
      </div>
      <div class="specimen-caption">
        <span class="specimen-time" lang="en" hidden>0.00 s</span>
        <a href={clip} download dir={en ? "ltr" : "rtl"}>{en ? "Download clip ↓" : "تنزيل العيّنة ↓"}</a>
      </div>
      <details dir={en ? "ltr" : "rtl"}>
        <summary>{en ? "Arabic transcript" : "نص التسجيل"}</summary>
        <p lang="ar" dir="rtl">لا تجعل القماش يصبح ساخنا أو أكثر من اللازم، مما قد يؤدي إلى انكماشه أو احتراقه في أسوأ الحالات.</p>
      </details>
      <span role="status" data-failure={en ? "Playback unavailable. You can still download the clip." : "تعذّر التشغيل. يمكنك تنزيل العيّنة."}></span>
    </figure>
    <script defer src="/static/field-audio.js"></script>
  </>
}
