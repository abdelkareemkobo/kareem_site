document.querySelectorAll<HTMLElement>("[data-art-demo]").forEach(demo => {
  const en = demo.lang === "en"
  const copy = (english: string, arabic: string) => en ? english : arabic
  const output = (name: string) => demo.querySelector<HTMLElement>(`[data-output="${name}"]`)!
  const button = (name: string) => demo.querySelector<HTMLButtonElement>(`[data-action="${name}"]`)!
  const controls = demo.querySelector<HTMLFieldSetElement>("[data-demo-controls]")!
  const actions = (handler: (target: HTMLButtonElement) => void) => {
    controls.addEventListener("click", event => {
      const target = event.target instanceof Element ? event.target.closest<HTMLButtonElement>("button[data-action]") : null
      if (target && !target.disabled) handler(target)
    })
  }
  // Arabic pages show Arabic-Indic digits, like the watch face itself.
  const digits = (text: string) => en ? text : text.replace(/[0-9]/g, d => "٠١٢٣٤٥٦٧٨٩"[Number(d)])
  const select = (target: HTMLButtonElement) => {
    controls.querySelectorAll(`button[data-action="${target.dataset.action}"]`).forEach(choice => {
      choice.setAttribute("aria-pressed", String(choice === target))
    })
  }

  if (demo.dataset.artDemo === "khati") {
    const time = controls.querySelector<HTMLInputElement>("#demo-time")!
    const rows = [...controls.querySelectorAll<HTMLElement>("[data-prayer]")]
    const schedule = rows.map(row => {
      const [hour, minute] = row.dataset.prayer!.split(":").map(Number)
      return { minute: hour * 60 + minute, name: row.querySelector("span")!.textContent!, row }
    })
    const number = new Intl.NumberFormat(en ? "en" : "ar-EG")
    function renderTime() {
      const minutes = time.valueAsNumber
      const clock = `${String(Math.floor(minutes / 60)).padStart(2, "0")}:${String(minutes % 60).padStart(2, "0")}`
      time.setAttribute("aria-valuetext", digits(clock))
      const index = schedule.findIndex(prayer => prayer.minute >= minutes)
      const next = schedule[index < 0 ? 0 : index]
      const nextMinute = index < 0 ? next.minute + 1440 : next.minute
      const previousMinute = index === 0 ? schedule.at(-1)!.minute - 1440 : schedule[index < 0 ? schedule.length - 1 : index - 1].minute
      const remaining = nextMinute - minutes
      const hours = number.format(Math.floor(remaining / 60))
      const rest = number.format(remaining % 60)
      output("clock").textContent = digits(clock)
      output("prayer").textContent = next.name
      output("remaining").textContent = remaining < 60 ? copy(`${rest}m`, `${rest} د`) : copy(`${hours}h ${rest}m`, `${hours} س ${rest} د`)
      const progress = output("progress") as HTMLProgressElement
      progress.value = (minutes - previousMinute) * 100 / (nextMinute - previousMinute)
      rows.forEach(row => row.toggleAttribute("data-next", row === next.row))
    }
    let walking = false
    let steps = 0
    time.addEventListener("input", renderTime)
    actions(target => {
      if (target.dataset.action === "walk") {
        walking = !walking
        if (walking) steps = 0
        target.textContent = walking ? copy("Finish walk", "أنهِ المشي") : copy("Start walk", "ابدأ المشي")
        output("walk").textContent = walking ? copy("In progress", "قيد المشي") : copy("Walk complete", "اكتمل المشي")
        button("step").disabled = !walking
      } else if (target.dataset.action === "step" && walking) {
        steps += 120
      }
      output("steps").textContent = number.format(steps)
    })
    renderTime()
  } else if (demo.dataset.artDemo === "watch-faces") {
    actions(target => {
      const image = output("face") as HTMLImageElement
      const name = target.textContent!
      image.removeAttribute("srcset")
      image.src = target.dataset.src!
      image.alt = name
      output("theme").textContent = name
      select(target)
      target.dataset.colors!.split(",").forEach((color, index) => {
        const swatch = demo.querySelectorAll<HTMLElement>(".art-palette span")[index]
        swatch.style.backgroundColor = color
      })
    })
  } else {
    const tracks = ["Midnight Signal", "Soft Circuits", "Night Walk"]
    let track = 0
    let playing = true
    let mic = false
    let connected = true
    let queued = 0
    let delivered = 0
    const watch = demo.dataset.artDemo === "watch-gt4"
    function renderPlayer() {
      const label = playing ? copy("Pause", "إيقاف مؤقت") : copy("Play", "تشغيل")
      button("play").textContent = label
      button("play").setAttribute("aria-label", label)
      output("track").textContent = tracks[track]
      if (watch) output("player").textContent = playing ? copy("Playing on Linux", "يعمل على لينكس") : copy("Paused on Linux", "متوقف مؤقتًا على لينكس")
    }
    function renderNotice() {
      output("queue").textContent = digits(String(queued))
      const deliveredText = copy(`Delivered to watch: ${delivered}`, `وصل إلى الساعة: ${digits(String(delivered))}`)
      output("notice").textContent = queued ? copy(`Queued until reconnect: ${queued}`, `في الانتظار حتى إعادة الاتصال: ${digits(String(queued))}`) : deliveredText
    }
    actions(target => {
      switch (target.dataset.action) {
        case "play": playing = !playing; renderPlayer(); break
        case "previous": track = (track + tracks.length - 1) % tracks.length; renderPlayer(); break
        case "next": track = (track + 1) % tracks.length; renderPlayer(); break
        case "noise": {
          select(target)
          const modes = en ? ["Noise control is off.", "Noise cancellation is on.", "Awareness lets outside sound through."] : ["التحكم في الضوضاء متوقف.", "عزل الضوضاء مفعّل.", "يمكنك سماع الأصوات المحيطة الآن."]
          output("noise").textContent = modes[Number(target.dataset.choice)]
          break
        }
        case "mic":
          mic = !mic
          target.setAttribute("aria-pressed", String(mic))
          target.textContent = mic ? copy("End sample call", "أنهِ المكالمة التجريبية") : copy("Start a sample call", "ابدأ مكالمة تجريبية")
          output("mic").textContent = mic ? copy("FreeBuds mic in use", "ميكروفون FreeBuds قيد الاستخدام") : copy("Microphone idle", "الميكروفون غير مستخدم")
          output("mic").toggleAttribute("data-active", mic)
          break
        case "connection":
          connected = !connected
          target.textContent = connected ? copy("Disconnect watch", "افصل الساعة") : copy("Reconnect watch", "أعد توصيل الساعة")
          output("connection").textContent = connected ? copy("Connected", "متصلة") : copy("Disconnected", "غير متصلة")
          output("connection").toggleAttribute("data-offline", !connected)
          for (const action of ["previous", "play", "next"]) button(action).disabled = !connected
          if (connected && queued) {
            delivered += queued
            queued = 0
            renderNotice()
          }
          break
        case "notice":
          if (connected) delivered++
          else if (queued < 50) queued++
          renderNotice()
          break
      }
    })
  }
  controls.disabled = false
})
