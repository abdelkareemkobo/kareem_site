// Kobo Lab: progressive enhancement only. Every block already shows a
// complete static state rendered at build time.
const press = (group: Element, target: Element, selector: string) =>
  group.querySelectorAll(selector).forEach(b => b.setAttribute("aria-pressed", String(b === target)))
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches

// The static hub contains every experiment and its links. The desktop list and
// mobile picker share a recipe slug, including across history and translations.
document.querySelectorAll<HTMLElement>(".lab-hub").forEach(hub => {
  const machines = [...hub.querySelectorAll<HTMLButtonElement>("[data-lab-filter]")]
  const runs = [...hub.querySelectorAll<HTMLButtonElement>("[data-lab-run]")]
  const panels = hub.querySelectorAll<HTMLElement>("[data-lab-panel]")
  const hardware = hub.querySelectorAll<HTMLElement>(".lab-machine [data-hw], .lab-hw")
  const picker = hub.querySelector<HTMLSelectElement>(".lab-picker select")!
  const options = [...picker.options]
  const translation = document.querySelector<HTMLAnchorElement>("a.lang-switch[hreflang]")
  let current: HTMLButtonElement | undefined

  function select(run: HTMLButtonElement, navigate = true) {
    if (current === run) return
    const { hw, labRun } = run.dataset
    if (current?.dataset.hw !== hw) {
      machines.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.labFilter === hw)))
      hardware.forEach(el => { el.hidden = el.dataset.hw !== hw })
      runs.forEach(b => { b.hidden = b.dataset.hw !== hw })
      picker.replaceChildren(...options.filter(option => option.dataset.hw === hw))
    }
    current = run
    press(hub, run, "[data-lab-run]")
    picker.value = labRun!
    panels.forEach(el => { el.hidden = el.id !== labRun })
    if (translation) translation.hash = labRun!
    if (navigate) history.pushState(null, "", `#${labRun}`)
  }

  function fromURL() {
    select(runs.find(b => b.dataset.labRun === location.hash.slice(1)) ?? runs[0], false)
  }
  fromURL()
  hub.dataset.js = ""
  window.addEventListener("hashchange", fromURL)
  picker.addEventListener("change", () => select(runs.find(b => b.dataset.labRun === picker.value)!))
  runs.forEach(b => b.addEventListener("click", () => select(b)))
  machines.forEach(machine => machine.addEventListener("click", () => {
    const hw = machine.dataset.labFilter
    select(runs.find(b => b.dataset.hw === hw && b.dataset.model === current?.dataset.model)
      ?? runs.find(b => b.dataset.hw === hw)!)
  }))

  // Natural Tab/Space/Enter still work. Arrow keys move along each control group.
  hub.addEventListener("keydown", event => {
    const target = event.target
    if (!(target instanceof HTMLButtonElement) || event.altKey || event.ctrlKey || event.metaKey) return
    const horizontal = machines.includes(target)
    const buttons = horizontal ? machines : runs.filter(b => !b.hidden)
    const index = buttons.indexOf(target)
    if (index < 0) return
    const rtl = document.documentElement.dir === "rtl"
    const next = horizontal ? (rtl ? "ArrowLeft" : "ArrowRight") : "ArrowDown"
    const prev = horizontal ? (rtl ? "ArrowRight" : "ArrowLeft") : "ArrowUp"
    let to: number
    if (event.key === next) to = (index + 1) % buttons.length
    else if (event.key === prev) to = (index + buttons.length - 1) % buttons.length
    else if (event.key === "Home") to = 0
    else if (event.key === "End") to = buttons.length - 1
    else return
    event.preventDefault()
    buttons[to].focus()
    buttons[to].click()
  })
})

// Silicon diagram: one state at a time. Showing a state restarts its CSS lane animation.
document.querySelectorAll<HTMLElement>("[data-lab-viz]").forEach(fig => {
  const bar = fig.querySelector<HTMLElement>("[role=group]")!
  const show = (id: string) => fig.querySelectorAll<HTMLElement>(".lab-viz-s").forEach(s => { s.hidden = s.dataset.s !== id })
  fig.dataset.js = ""; bar.hidden = false
  show(bar.querySelector<HTMLElement>("[aria-pressed=true]")!.dataset.viz!)
  bar.addEventListener("click", e => {
    const b = e.target instanceof Element ? e.target.closest<HTMLButtonElement>("[data-viz]") : null
    if (!b) return
    press(bar, b, "[data-viz]")
    show(b.dataset.viz!)
  })
})

// "How we got here": pick a step, or Play / Step through them.
document.querySelectorAll<HTMLElement>("[data-lab-prog]").forEach(fig => {
  const steps = [...fig.querySelectorAll<HTMLButtonElement>("[data-step]")]
  const out = fig.querySelector<HTMLElement>(".lab-why-out")!
  const ctl = fig.querySelector<HTMLElement>(".lab-prog-ctl")!
  let at = steps.length - 1, timer = 0
  const show = (i: number) => {
    at = i
    steps.forEach((b, j) => {
      b.setAttribute("aria-pressed", String(j === i))
      b.closest("li")!.toggleAttribute("data-off", j > i)
      b.querySelector<HTMLElement>(".lab-bar i")!.setAttribute("style", j <= i ? b.dataset.w! : "width:0%")
    })
    out.innerHTML = steps[i].closest("li")!.querySelector(".lab-why")!.innerHTML
  }
  const stop = () => { clearInterval(timer); timer = 0 }
  fig.dataset.js = ""; ctl.hidden = false; out.hidden = false
  show(at)
  fig.addEventListener("click", e => {
    const t = e.target instanceof Element ? e.target : null
    const step = t?.closest<HTMLButtonElement>("[data-step]")
    const cmd = t?.closest<HTMLButtonElement>("[data-prog]")?.dataset.prog
    if (step) { stop(); show(Number(step.dataset.step)) }
    if (cmd === "step") { stop(); show((at + 1) % steps.length) }
    if (cmd === "play") {
      stop()
      if (still()) return show(steps.length - 1)
      show(0)
      timer = window.setInterval(() => at + 1 < steps.length ? show(at + 1) : stop(), 1600)
    }
  })
})

// Copy machine-readable deploy recipe for AI agents.
document.querySelectorAll<HTMLButtonElement>("[data-copy-agent]").forEach(btn => {
  btn.addEventListener("click", async () => {
    const text = btn.dataset.copyAgent || ""
    try {
      await navigator.clipboard.writeText(text)
      const orig = btn.textContent
      btn.textContent = btn.dataset.copied || "Copied ✓"
      btn.dataset.state = "copied"
      window.setTimeout(() => { btn.textContent = orig; delete btn.dataset.state }, 1800)
    } catch { /* clipboard unavailable */ }
  })
})
