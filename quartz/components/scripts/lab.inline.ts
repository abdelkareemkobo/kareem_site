// Kobo Lab: progressive enhancement only. Every block already shows a
// complete static state rendered at build time.
const press = (group: Element, target: Element, selector: string) =>
  group.querySelectorAll(selector).forEach(b => b.setAttribute("aria-pressed", String(b === target)))
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches

// Hub hardware filter.
document.querySelectorAll<HTMLElement>(".lab-filter").forEach(bar => bar.addEventListener("click", e => {
  const b = e.target instanceof Element ? e.target.closest<HTMLButtonElement>("[data-lab-filter]") : null
  if (!b) return
  press(bar, b, "[data-lab-filter]")
  const f = b.dataset.labFilter!
  document.querySelectorAll<HTMLElement>(".lab-card, .lab-hw").forEach(c => { c.hidden = f !== "all" && c.dataset.hw !== f })
}))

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
