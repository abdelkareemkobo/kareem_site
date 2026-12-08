(() => {
  const DATA = {
    x2: {
      foot: "Snapdragon X2 Elite · 100% Exact Greedy Parity (64/64 AR · 42/42 EN)",
      en: {
        dir: "ltr",
        title: "10s English Speech to Text · Snapdragon X2 Elite",
        audio: "/static/cohere2-en.mp3",
        listen: "Press Play to hear the 10.56s FLEURS English clip and watch all 5 engines race.",
        readyBadge: "NPU Q4 READY IN 74 ms",
        words: [
          "However,", "due", "to", "the", "slow", "communication", "channels,", "styles", "in",
          "the", "West", "could", "lag", "behind", "by", "25", "to", "30", "years."
        ],
        lanes: [
          { name: "Stock transcribe.cpp", sub: "2B CPU · 8.5 GB RAM", load: 1.831, run: 1.815, badge: "6×", ours: false, winner: false },
          { name: "Hex Default (GPU)", sub: "4.7 GB RAM · Q8_0", load: 0.0, run: 0.905, badge: "11×", ours: false, winner: false },
          { name: "Ours · Cohere 2B", sub: "102 MB NPU · 100% exact", load: 0.033, run: 0.373, badge: "27×", ours: true, winner: false },
          { name: "Ours · Nano Lossless", sub: "689 MB RAM · BF16/FP16", load: 0.064, run: 0.112, badge: "89×", ours: true, winner: false },
          { name: "Ours · Nano Q4 Dec", sub: "FP16 NPU + 4-bit Dec · exact", load: 0.064, run: 0.074, badge: "136×", ours: true, winner: true },
        ],
      },
      ar: {
        dir: "rtl",
        title: "10s Arabic Speech to Text · Snapdragon X2 Elite",
        audio: "/static/cohere2-ar.mp3",
        listen: "Press Play to hear the 10.02s FLEURS Arabic clip and watch all 5 engines race.",
        readyBadge: "NPU Q4 READY IN 73 ms",
        words: [
          "لا", "تجعل", "القماش", "يصبح", "ساخنا", "أو", "أكثر", "من", "اللازم،",
          "مما", "قد", "يؤدي", "إلى", "انكماشه", "أو", "احتراقه", "في", "أسوأ", "الحالات."
        ],
        lanes: [
          { name: "Stock transcribe.cpp", sub: "2B CPU · 8.5 GB RAM", load: 1.831, run: 1.919, badge: "5×", ours: false, winner: false },
          { name: "Hex Default (GPU)", sub: "4.7 GB RAM · misses 1 word", load: 0.0, run: 0.882, badge: "11×", ours: false, winner: false },
          { name: "Ours · Cohere 2B", sub: "102 MB NPU · 100% exact", load: 0.033, run: 0.451, badge: "22×", ours: true, winner: false },
          { name: "Ours · Nano Lossless", sub: "689 MB RAM · BF16/FP16", load: 0.064, run: 0.153, badge: "66×", ours: true, winner: false },
          { name: "Ours · Nano Q4 Dec", sub: "FP16 NPU + 4-bit Dec · exact", load: 0.064, run: 0.073, badge: "137×", ours: true, winner: true },
        ],
      },
    },
    desktop: {
      foot: "RTX 5090 (sm_120) + AMD Ryzen 9 9950X (Zen 5 AVX-512) · Warm Steady-State · 100% Exact",
      en: {
        dir: "ltr",
        title: "10s English Speech to Text · RTX 5090 + Ryzen 9 9950X",
        audio: "/static/cohere2-en.mp3",
        listen: "Press Play to watch 6 desktop engines race on the exact same 10s English clip (warm runs).",
        readyBadge: "RTX 5090 Q4 READY IN 13.5 ms (742×)",
        words: [
          "However,", "due", "to", "the", "slow", "communication", "channels,", "styles", "in",
          "the", "West", "could", "lag", "behind", "by", "25", "to", "30", "years."
        ],
        lanes: [
          { name: "transcribe.cpp CPU", sub: "9950X · BF16 GGUF", load: 0.0, run: 0.610, badge: "16×", ours: false, winner: false },
          { name: "PyTorch CPU BF16", sub: "9950X · 16 physical cores", load: 0.0, run: 0.248, badge: "40×", ours: false, winner: false },
          { name: "Ours · 9950X AVX-512", sub: "16P Zen 5 · VDPBF16 + Q4", load: 0.0, run: 0.087, badge: "115×", ours: true, winner: false },
          { name: "PyTorch CUDA Eager", sub: "RTX 5090 · BF16 eager", load: 0.0, run: 0.077, badge: "130×", ours: false, winner: false },
          { name: "transcribe.cpp CUDA", sub: "RTX 5090 · BF16 GGUF", load: 0.0, run: 0.0144, badge: "696×", ours: false, winner: false },
          { name: "Ours · RTX 5090 Q4", sub: "CUDA Graph · 42/42 exact", load: 0.0, run: 0.0135, badge: "742×", ours: true, winner: true },
        ],
      },
      ar: {
        dir: "rtl",
        title: "10s Arabic Speech to Text · RTX 5090 + Ryzen 9 9950X",
        audio: "/static/cohere2-ar.mp3",
        listen: "Press Play to watch 6 desktop engines race on the exact same 10s Arabic clip (warm runs).",
        readyBadge: "RTX 5090 Q4 READY IN 18.2 ms (551×)",
        words: [
          "لا", "تجعل", "القماش", "يصبح", "ساخنا", "أو", "أكثر", "من", "اللازم،",
          "مما", "قد", "يؤدي", "إلى", "انكماشه", "أو", "احتراقه", "في", "أسوأ", "الحالات."
        ],
        lanes: [
          { name: "transcribe.cpp CPU", sub: "9950X · BF16 GGUF", load: 0.0, run: 0.824, badge: "12×", ours: false, winner: false },
          { name: "PyTorch CPU BF16", sub: "9950X · 16 physical cores", load: 0.0, run: 0.349, badge: "29×", ours: false, winner: false },
          { name: "PyTorch CUDA Eager", sub: "RTX 5090 · BF16 eager", load: 0.0, run: 0.117, badge: "86×", ours: false, winner: false },
          { name: "Ours · 9950X AVX-512", sub: "16P Zen 5 · VDPBF16 + Q4", load: 0.0, run: 0.0935, badge: "107×", ours: true, winner: false },
          { name: "transcribe.cpp CUDA", sub: "RTX 5090 · BF16 GGUF", load: 0.0, run: 0.0196, badge: "511×", ours: false, winner: false },
          { name: "Ours · RTX 5090 Q4", sub: "CUDA Graph · 64/64 exact", load: 0.0, run: 0.0182, badge: "551×", ours: true, winner: true },
        ],
      },
    },
  };

  function fmtDur(sec) {
    if (sec < 0.1) return (sec * 1000).toFixed(1) + "ms";
    return sec.toFixed(2) + "s";
  }

  function injectStyles() {
    if (document.getElementById("c2-race-styles")) return;
    const style = document.createElement("style");
    style.id = "c2-race-styles";
    style.textContent = `
      .c2w{
        --c2-bg:var(--ed-card,#1e1c19);--c2-card:var(--ed-paper,#161513);--c2-win:color-mix(in srgb,#2d6a4f 16%,var(--ed-paper,#161513));--c2-track:var(--ed-line,#302d28);
        --c2-ink:var(--ed-ink,#e9e4da);--c2-muted:var(--ed-muted,#a39d92);--c2-amber:#d97706;--c2-slate:#78716c;
        --c2-em:#2d6a4f;--c2-em-soft:#6ec99e;--c2-em-pill:rgba(110,201,158,.14);--c2-pill:var(--ed-line,#302d28);
        --c2-border:var(--ed-line,#302d28);
        margin:1.5rem 0;padding:1.25rem 1.35rem;border-radius:14px;
        background:var(--c2-bg);color:var(--c2-ink);border:1px solid var(--c2-border);
        font-family:var(--bodyFont,"Kareem UI",system-ui,-apple-system,sans-serif);
        direction:ltr;text-align:left;box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 8px 24px -8px rgba(0,0,0,.4);
      }
      :root[saved-theme="light"] .c2w, :root:not([saved-theme]) .c2w{
        --c2-bg:var(--ed-card,#f4efe5);--c2-card:var(--ed-paper,#fbf8f2);--c2-win:color-mix(in srgb,#2d6a4f 8%,var(--ed-paper,#fbf8f2));--c2-track:var(--ed-line,#e4ddd0);
        --c2-ink:var(--ed-ink,#1f1d1a);--c2-muted:var(--ed-muted,#6b665d);--c2-slate:#78716c;
        --c2-em:#2d6a4f;--c2-em-soft:#1e523c;--c2-em-pill:rgba(45,106,79,.12);--c2-pill:var(--ed-line,#e4ddd0);
        --c2-border:var(--ed-line,#e4ddd0);box-shadow:0 1px 2px rgba(31,29,26,.05),0 8px 20px -8px rgba(31,29,26,.09);
      }
      .c2w-top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.75rem;margin-bottom:1rem}
      .c2w-title{font-size:1.12rem;font-weight:700;letter-spacing:-.015em;margin:0;color:var(--c2-ink)}
      .c2w-clock{font-family:var(--codeFont,ui-monospace,monospace);font-size:1.2rem;font-weight:700;font-variant-numeric:tabular-nums;color:var(--c2-ink);min-width:4.5rem;text-align:right}
      .c2w-clock.done{color:var(--c2-em-soft)}
      .c2w-controls{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;margin-bottom:1rem}
      .c2w-play{
        appearance:none;border:0;border-radius:10px;padding:.5rem .95rem;cursor:pointer;
        background:var(--c2-em);color:#fff;font-weight:700;font-size:.86rem;
        display:inline-flex;align-items:center;gap:.4rem;transition:transform .12s,opacity .15s;
      }
      .c2w-play:hover{opacity:.92}.c2w-play:active{transform:scale(.98)}
      .c2w-seg{display:inline-flex;background:var(--c2-card);border:1px solid var(--c2-border);border-radius:10px;padding:3px;gap:2px}
      .c2w-seg button{
        appearance:none;border:0;background:transparent;color:var(--c2-muted);
        padding:.32rem .66rem;border-radius:7px;font-size:.8rem;font-weight:600;cursor:pointer;transition:all .15s;
      }
      .c2w-seg button.active{background:var(--c2-track);color:var(--c2-ink)}
      .c2w-speed{
        appearance:none;border:1px solid var(--c2-border);background:transparent;color:var(--c2-muted);
        padding:.36rem .66rem;border-radius:9px;font-size:.78rem;font-weight:600;cursor:pointer;
      }
      .c2w-speed.slow{color:var(--c2-em-soft);border-color:var(--c2-em)}
      .c2w-hero{
        display:flex;align-items:center;justify-content:space-between;gap:1rem;
        padding:.85rem 1rem;border-radius:12px;background:var(--c2-card);margin-bottom:.85rem;
        min-height:3.4rem;transition:background .25s;
      }
      .c2w-hero.ready{background:var(--c2-win)}
      .c2w-hero-meta{display:flex;flex-direction:column;gap:.3rem;flex-shrink:0}
      .c2w-eq{display:flex;align-items:center;gap:3px;height:18px}
      .c2w-eq i{display:block;width:3px;border-radius:2px;background:var(--c2-muted);opacity:.45;height:6px;transition:height .12s,background .2s}
      .c2w-hero.playing .c2w-eq i{background:var(--c2-em);opacity:1;animation:c2eq .7s ease-in-out infinite alternate}
      .c2w-eq i:nth-child(2){animation-delay:.12s}.c2w-eq i:nth-child(3){animation-delay:.24s}
      .c2w-eq i:nth-child(4){animation-delay:.36s}.c2w-eq i:nth-child(5){animation-delay:.18s}
      @keyframes c2eq{from{height:5px}to{height:18px}}
      .c2w-hero-tag{font-family:var(--codeFont,ui-monospace,monospace);font-size:.7rem;font-weight:700;letter-spacing:.03em;color:var(--c2-muted)}
      .c2w-hero.ready .c2w-hero-tag{color:var(--c2-em-soft)}
      .c2w-transcript{font-size:1rem;font-weight:600;line-height:1.45;color:var(--c2-ink);flex:1;margin:0}
      .c2w-transcript.idle{color:var(--c2-muted);font-weight:400;font-size:.88rem}
      .c2w-rows{display:flex;flex-direction:column;gap:.5rem}
      .c2w-row{
        position:relative;display:grid;grid-template-columns:minmax(168px,1.25fr) minmax(135px,2fr) auto;
        align-items:center;gap:.85rem;padding:.72rem .95rem;border-radius:12px;background:var(--c2-card);
      }
      .c2w-row.winner{background:var(--c2-win)}
      .c2w-row.winner::before{
        content:"";position:absolute;left:0;top:14%;bottom:14%;width:4px;border-radius:0 4px 4px 0;background:var(--c2-em);
      }
      .c2w-name{font-size:.93rem;font-weight:700;color:var(--c2-ink);line-height:1.25}
      .c2w-sub{font-size:.76rem;color:var(--c2-muted);margin-top:.14rem}
      .c2w-row.ours .c2w-sub{color:var(--c2-em-soft)}
      .c2w-track{height:15px;border-radius:6px;background:var(--c2-track);overflow:hidden;display:flex}
      .c2w-bar-load{height:100%;background:var(--c2-amber);width:0%}
      .c2w-bar-run{height:100%;background:var(--c2-slate);width:0%}
      .c2w-row.ours .c2w-bar-run{background:var(--c2-em)}
      .c2w-stat{display:flex;align-items:center;justify-content:flex-end;gap:.45rem;min-width:7.6rem;font-family:var(--codeFont,ui-monospace,monospace);font-variant-numeric:tabular-nums}
      .c2w-time{font-size:.94rem;font-weight:700;color:var(--c2-muted)}
      .c2w-time.live{color:var(--c2-ink)}
      .c2w-time.done-ours{color:var(--c2-em-soft)}
      .c2w-time.done-base{color:var(--c2-ink)}
      .c2w-phase{font-size:.7rem;font-family:var(--bodyFont,sans-serif);color:var(--c2-muted)}
      .c2w-phase.loading{color:var(--c2-amber)}
      .c2w-pill{
        font-size:.76rem;font-weight:700;padding:.2rem .46rem;border-radius:7px;
        background:var(--c2-pill);color:var(--c2-muted);opacity:0;transform:scale(.85);transition:all .18s ease-out;
      }
      .c2w-row.ours .c2w-pill{background:var(--c2-em-pill);color:var(--c2-em-soft)}
      .c2w-pill.show{opacity:1;transform:scale(1)}
      .c2w-foot{display:flex;flex-wrap:wrap;justify-content:space-between;gap:.5rem;margin-top:.85rem;font-size:.77rem;color:var(--c2-muted)}
      .c2w-leg{display:inline-flex;align-items:center;gap:.85rem}
      .c2w-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:.32rem;vertical-align:middle}
      @media(max-width:640px){
        .c2w-row{grid-template-columns:1fr auto;gap:.45rem .6rem}
        .c2w-track{grid-column:1 / -1;order:3}
        .c2w-hero{flex-direction:column;align-items:stretch}
      }
    `;
    document.head.appendChild(style);
  }

  function mountWidget(el) {
    if (el.dataset.c2Ready === "1") return;
    el.dataset.c2Ready = "1";
    let hw = el.dataset.hw === "desktop" ? "desktop" : "x2";
    let lang = el.dataset.lang === "ar" ? "ar" : "en";
    let slow = false;
    let running = false;
    let rafId = null;
    let startTs = 0;
    let elapsed = 0;
    const audio = new Audio();
    audio.preload = "metadata";

    el.className = "c2w";
    el.innerHTML = `
      <div class="c2w-top">
        <h4 class="c2w-title"></h4>
        <div class="c2w-clock">0.00s</div>
      </div>
      <div class="c2w-controls">
        <button type="button" class="c2w-play">▶ Play Live Race</button>
        <div class="c2w-seg c2w-hw" role="group" aria-label="Hardware">
          <button type="button" data-hw="x2">X2 Elite Laptop</button>
          <button type="button" data-hw="desktop">RTX 5090 + 9950X</button>
        </div>
        <div class="c2w-seg c2w-lang" role="group" aria-label="Language">
          <button type="button" data-l="en">English</button>
          <button type="button" data-l="ar">العربية</button>
        </div>
        <button type="button" class="c2w-speed">1× Real-Time</button>
      </div>
      <div class="c2w-hero">
        <div class="c2w-hero-meta">
          <div class="c2w-eq"><i></i><i></i><i></i><i></i><i></i></div>
          <div class="c2w-hero-tag">LIVE AUDIO</div>
        </div>
        <p class="c2w-transcript idle"></p>
      </div>
      <div class="c2w-rows"></div>
      <div class="c2w-foot">
        <span class="c2w-leg">
          <span><i class="c2w-dot" style="background:var(--c2-amber)"></i>Load</span>
          <span><i class="c2w-dot" style="background:var(--c2-em)"></i>Transcribe (measured 1:1)</span>
        </span>
        <span class="c2w-foot-hw"></span>
      </div>
    `;

    const titleEl = el.querySelector(".c2w-title");
    const clockEl = el.querySelector(".c2w-clock");
    const playBtn = el.querySelector(".c2w-play");
    const speedBtn = el.querySelector(".c2w-speed");
    const heroEl = el.querySelector(".c2w-hero");
    const heroTag = el.querySelector(".c2w-hero-tag");
    const transEl = el.querySelector(".c2w-transcript");
    const rowsEl = el.querySelector(".c2w-rows");
    const footHwEl = el.querySelector(".c2w-foot-hw");
    const hwBtns = el.querySelectorAll(".c2w-hw button");
    const langBtns = el.querySelectorAll(".c2w-lang button");

    let rowNodes = [];

    function curCfg() {
      return DATA[hw][lang];
    }

    function stopAudio() {
      audio.pause();
      try { audio.currentTime = 0; } catch (_) {}
      heroEl.classList.remove("playing");
    }

    function renderRows() {
      const cfg = curCfg();
      titleEl.textContent = cfg.title;
      footHwEl.textContent = DATA[hw].foot;
      hwBtns.forEach(b => b.classList.toggle("active", b.dataset.hw === hw));
      langBtns.forEach(b => b.classList.toggle("active", b.dataset.l === lang));
      audio.src = cfg.audio;
      rowsEl.innerHTML = "";
      rowNodes = cfg.lanes.map(lane => {
        const div = document.createElement("div");
        div.className = "c2w-row" + (lane.ours ? " ours" : "") + (lane.winner ? " winner" : "");
        div.innerHTML = `
          <div>
            <div class="c2w-name">${lane.name}</div>
            <div class="c2w-sub">${lane.sub}</div>
          </div>
          <div class="c2w-track">
            <div class="c2w-bar-load"></div>
            <div class="c2w-bar-run"></div>
          </div>
          <div class="c2w-stat">
            <span class="c2w-time">0.00s</span>
            <span class="c2w-pill">${lane.badge}</span>
          </div>
        `;
        rowsEl.appendChild(div);
        return {
          lane,
          loadBar: div.querySelector(".c2w-bar-load"),
          runBar: div.querySelector(".c2w-bar-run"),
          timeEl: div.querySelector(".c2w-time"),
          pillEl: div.querySelector(".c2w-pill"),
        };
      });
      paint(0, false);
    }

    function paint(t, active) {
      const cfg = curCfg();
      const maxS = Math.max(...cfg.lanes.map(l => l.load + l.run));
      const winLane = cfg.lanes.find(l => l.winner) || cfg.lanes[cfg.lanes.length - 1];
      const winTotal = winLane.load + winLane.run;
      const clampedT = Math.min(t, maxS);
      clockEl.textContent = clampedT.toFixed(2) + "s";
      clockEl.classList.toggle("done", t >= winTotal);

      const winDone = t >= winTotal;
      heroEl.classList.toggle("ready", winDone);
      heroTag.textContent = winDone ? cfg.readyBadge : (active ? "TRANSCRIBING..." : "LIVE AUDIO");

      if (t <= 0.01) {
        transEl.textContent = cfg.listen;
        transEl.className = "c2w-transcript idle";
        transEl.dir = "ltr";
      } else {
        const span = Math.max(0.08, Math.min(0.36, winTotal * 2.5));
        const frac = Math.min(1, Math.max(0, t / span));
        const n = Math.max(1, Math.ceil(frac * cfg.words.length));
        transEl.textContent = cfg.words.slice(0, n).join(" ");
        transEl.className = "c2w-transcript";
        transEl.dir = cfg.dir;
      }

      rowNodes.forEach(({ lane, loadBar, runBar, timeEl, pillEl }) => {
        const total = lane.load + lane.run;
        const done = t >= total;
        const lDone = Math.min(t, lane.load);
        const rDone = Math.max(0, Math.min(t - lane.load, lane.run));
        loadBar.style.width = ((lDone / maxS) * 100).toFixed(2) + "%";
        runBar.style.width = ((rDone / maxS) * 100).toFixed(2) + "%";

        if (t <= 0.001) {
          timeEl.textContent = "0.00s";
          timeEl.className = "c2w-time";
          pillEl.classList.remove("show");
        } else if (!done) {
          const isLoad = t < lane.load;
          timeEl.innerHTML = `${fmtDur(t)} <span class="c2w-phase ${isLoad ? "loading" : ""}">${isLoad ? "load" : "run"}</span>`;
          timeEl.className = "c2w-time live";
          pillEl.classList.remove("show");
        } else {
          timeEl.textContent = fmtDur(total);
          timeEl.className = "c2w-time " + (lane.ours ? "done-ours" : "done-base");
          pillEl.classList.add("show");
        }
      });
    }

    function step(now) {
      if (!running) return;
      const cfg = curCfg();
      const maxS = Math.max(...cfg.lanes.map(l => l.load + l.run));
      const rate = slow ? 0.25 : 1.0;
      elapsed = ((now - startTs) / 1000) * rate;
      paint(elapsed, true);
      if (elapsed >= maxS) {
        running = false;
        playBtn.textContent = "↺ Replay Race";
        return;
      }
      rafId = requestAnimationFrame(step);
    }

    function startRace() {
      cancelAnimationFrame(rafId);
      stopAudio();
      running = true;
      elapsed = 0;
      startTs = performance.now();
      playBtn.textContent = "■ Stop";
      heroEl.classList.add("playing");
      audio.playbackRate = slow ? 0.85 : 1.0;
      audio.play().catch(() => {});
      rafId = requestAnimationFrame(step);
    }

    function resetRace() {
      cancelAnimationFrame(rafId);
      running = false;
      elapsed = 0;
      stopAudio();
      playBtn.textContent = "▶ Play Live Race";
      paint(0, false);
    }

    audio.addEventListener("ended", () => heroEl.classList.remove("playing"));

    playBtn.addEventListener("click", () => {
      if (running || !audio.paused) {
        resetRace();
      } else {
        startRace();
      }
    });

    hwBtns.forEach(btn => {
      btn.addEventListener("click", () => {
        if (btn.dataset.hw === hw) return;
        hw = btn.dataset.hw;
        resetRace();
        renderRows();
      });
    });

    langBtns.forEach(btn => {
      btn.addEventListener("click", () => {
        if (btn.dataset.l === lang) return;
        lang = btn.dataset.l;
        resetRace();
        renderRows();
      });
    });

    speedBtn.addEventListener("click", () => {
      slow = !slow;
      speedBtn.textContent = slow ? "0.25× Slow-Mo" : "1× Real-Time";
      speedBtn.classList.toggle("slow", slow);
      if (running) startRace();
    });

    renderRows();
  }

  function initAll() {
    injectStyles();
    document.querySelectorAll(".c2-race-mount").forEach(mountWidget);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
  document.addEventListener("nav", initAll);
})();
