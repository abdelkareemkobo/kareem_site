// Loaded only alongside the Cohere sample. Leave the browser's player in place without JS.
(() => {
  const specimen = document.querySelector(".reading-specimen")
  const audio = specimen.querySelector("audio")
  const controls = specimen.querySelector(".specimen-controls")
  const button = controls.querySelector("button")
  const playLabel = button.getAttribute("aria-label")
  const icon = button.querySelector("path")
  const seek = controls.querySelector("input")
  const time = specimen.querySelector(".specimen-time")
  const status = specimen.querySelector('[role="status"]')
  const seconds = document.documentElement.lang.startsWith("ar") ? " ثانية" : " seconds"

  function updatePosition() {
    const value = audio.currentTime.toFixed(2)
    seek.value = value
    seek.setAttribute("aria-valuetext", value + seconds)
    time.textContent = value + " s"
  }
  function syncButton() {
    button.setAttribute("aria-label", audio.paused ? playLabel : button.dataset.pause)
    icon.setAttribute("d", audio.paused ? "M6 3v18l15-9z" : "M5 4h5v16H5zm9 0h5v16h-5z")
  }
  button.addEventListener("click", async () => {
    if (!audio.paused) return audio.pause()
    status.textContent = ""
    try {
      await audio.play()
    } catch (error) {
      if (error.name !== "AbortError") status.textContent = status.dataset.failure
      syncButton()
    }
  })
  seek.addEventListener("input", () => {
    audio.currentTime = seek.valueAsNumber
    updatePosition()
  })
  audio.addEventListener("loadedmetadata", () => {
    seek.max = audio.duration.toFixed(2)
    updatePosition()
  })
  audio.addEventListener("timeupdate", updatePosition)
  audio.addEventListener("play", syncButton)
  audio.addEventListener("pause", syncButton)
  // The race uses its own detached Audio element; yield to it and to the article video.
  document.addEventListener("click", event => {
    if (!audio.paused && event.target.closest(".c2w-play")) audio.pause()
  }, true)
  document.addEventListener("play", event => {
    if (event.target !== audio) audio.pause()
  }, true)
  updatePosition()
  audio.controls = false
  controls.hidden = false
  time.hidden = false
})()
