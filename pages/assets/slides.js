(function () {
  "use strict";
  const stage = document.getElementById("stage");
  const slides = Array.from(stage.querySelectorAll(".slide"));
  const bar = document.querySelector("#bar i");
  const count = document.getElementById("count");
  const hud = document.getElementById("hud");
  let i = 0;

  function fit() {
    const s = Math.min(innerWidth / 1280, innerHeight / 720);
    stage.style.transform = "scale(" + s + ")";
  }
  function show(n, push) {
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((s, k) => s.classList.toggle("on", k === i));
    bar.style.width = ((i + 1) / slides.length * 100) + "%";
    count.textContent = (i + 1) + " / " + slides.length;
    if (push !== false) history.replaceState(null, "", "#" + (i + 1));
    document.title = (slides[i].dataset.title || "Slides") + " · Infinite Texture Synthesis";
  }
  const next = () => show(i + 1), prev = () => show(i - 1);

  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case "ArrowRight": case "ArrowDown": case "PageDown": case " ": case "Enter": e.preventDefault(); next(); break;
      case "ArrowLeft": case "ArrowUp": case "PageUp": case "Backspace": e.preventDefault(); prev(); break;
      case "Home": show(0); break;
      case "End": show(slides.length - 1); break;
      case "f": case "F": toggleFs(); break;
    }
  });
  function toggleFs() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen && document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  }
  document.getElementById("prev").addEventListener("click", prev);
  document.getElementById("next").addEventListener("click", next);
  document.getElementById("fs").addEventListener("click", toggleFs);
  document.getElementById("pdf").addEventListener("click", () => print());

  let tx = null;
  addEventListener("touchstart", (e) => { tx = e.touches[0].clientX; }, { passive: true });
  addEventListener("touchend", (e) => {
    if (tx === null) return; const dx = e.changedTouches[0].clientX - tx; tx = null;
    if (Math.abs(dx) > 40) dx < 0 ? next() : prev();
  });
  let hideT; const wake = () => { hud.classList.remove("hide"); clearTimeout(hideT); hideT = setTimeout(() => hud.classList.add("hide"), 2500); };
  addEventListener("mousemove", wake); wake();
  addEventListener("resize", fit);
  addEventListener("hashchange", () => show((parseInt(location.hash.slice(1), 10) || 1) - 1, false));

  // title slide backdrop: the same hashed-noise idea, drawn at a far-away coordinate
  const c = document.getElementById("titleCanvas");
  if (c) {
    const W = 320, H = 180; c.width = W; c.height = H;
    const mix = (h) => { h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16; return h >>> 0; };
    const hs = (x, y, s) => { let h = mix(s * 0x9e3779b1); h = mix(h ^ (x | 0)); h = mix(h ^ (y | 0)); return h / 4294967296; };
    const lat = (S, x, y) => { const fx = x / S, fy = y / S, cx = Math.floor(fx), cy = Math.floor(fy); let tx = fx - cx, ty = fy - cy; tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty);
      const a = hs(cx, cy, S), b = hs(cx + 1, cy, S), d = hs(cx, cy + 1, S), e = hs(cx + 1, cy + 1, S); return (a + (b - a) * tx) * (1 - ty) + (d + (e - d) * tx) * ty; };
    const PAL = [[26, 20, 16], [78, 54, 36], [150, 104, 62], [214, 178, 128], [240, 226, 196]];
    const img = new ImageData(W, H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let v = 0.42 * lat(128, x + 1000000, y) + 0.3 * lat(32, x + 1000000, y) + 0.18 * lat(8, x + 1000000, y) + 0.1 * hs(x + 1000000, y, 1);
      v = Math.max(0, Math.min(1, (v - 0.5) * 3.4 + 0.5)); const f = v * 4, k = Math.min(3, Math.floor(f)), t = f - k, p = PAL[k], q = PAL[k + 1], o = (y * W + x) * 4;
      img.data[o] = p[0] + (q[0] - p[0]) * t; img.data[o + 1] = p[1] + (q[1] - p[1]) * t; img.data[o + 2] = p[2] + (q[2] - p[2]) * t; img.data[o + 3] = 255;
    }
    c.getContext("2d").putImageData(img, 0, 0);
  }

  fit();
  show((parseInt(location.hash.slice(1), 10) || 1) - 1, false);
})();
