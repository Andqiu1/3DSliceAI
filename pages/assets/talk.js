/* Slides: moving between them, the pan demo, and starting each demo when its slide comes up. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const stage = $("stage"), slides = Array.from(stage.querySelectorAll(".slide"));
  let at = 0, scale = 1;
  slides.forEach((s, i) => { if (i) { const n = document.createElement("div"); n.className = "page"; n.textContent = i + 1; s.appendChild(n); } });

  function fit() {
    scale = Math.min(innerWidth / 1280, innerHeight / 720);
    stage.style.transform = "scale(" + scale + ") translate(-50%, -50%)";
  }
  function show(n) {
    at = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((s, i) => s.classList.toggle("on", i === at));
    history.replaceState(null, "", "#" + (at + 1));
    if (slides[at].id === "panSlide") startPan();
    if (slides[at].id === "cutSlide" && !$("cGate").hidden && !$("cLoad").disabled) $("cLoad").click();
  }
  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input, canvas")) return;   // those use the keys themselves
    const onButton = e.target.closest("button, a");
    if (["ArrowRight", "PageDown"].includes(e.key) || (e.key === " " && !onButton)) { e.preventDefault(); show(at + 1); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); show(at - 1); }
    else if (e.key === "Home") show(0);
    else if (e.key === "End") show(slides.length - 1);
    else if (e.key === "f") full();
  });
  addEventListener("keyup", (e) => { if (e.key === "Escape" && e.target.blur) e.target.blur(); });
  function full() { if (document.fullscreenElement) document.exitFullscreen(); else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen(); }
  $("prev").addEventListener("click", () => show(at - 1));
  $("next").addEventListener("click", () => show(at + 1));
  $("full").addEventListener("click", full);
  let hide = 0;
  const wake = () => { $("nav").classList.add("show"); clearTimeout(hide); hide = setTimeout(() => $("nav").classList.remove("show"), 2500); };
  addEventListener("pointermove", wake); addEventListener("pointerdown", wake);
  addEventListener("resize", fit);
  addEventListener("hashchange", () => show((parseInt(location.hash.slice(1), 10) || 1) - 1));

  /* ---- the pan demo: squares of 128 pixels, each generated on its own when it comes into view ---- */
  const T = 128, NAMES = { soil: "Soil", pine: "Pine", dark_rock: "Dark rock", marble: "Marble", osb: "Wood board", desert_sand: "Sand", carved_layer_stack: "Carved stone" };
  const canvas = $("tCanvas"), ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  let model = null, started = false, tiles = new Map(), busy = false, x = 0, y = 0, name = "soil", last = 0;
  const key = (i, j) => name + "," + i + "," + j;
  async function startPan() {
    if (started) return;
    started = true;
    $("tInfo").textContent = "Loading the network…";
    try { model = await UniversalModel.load("assets/model/"); }
    catch (e) { $("tInfo").textContent = "This browser cannot run the network: " + e.message; return; }
    for (const n of model.names) {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = NAMES[n] || n; b.setAttribute("aria-pressed", n === name);
      b.addEventListener("click", () => {
        name = n; model.setCode(n);
        Array.from($("tNames").children).forEach((o) => o.setAttribute("aria-pressed", o === b));
        paint();
      });
      $("tNames").appendChild(b);
    }
    model.setCode(name); paint();
  }
  function paint() {
    if (!model) return;
    ctx.fillStyle = "#eee"; ctx.fillRect(0, 0, W, H);
    let want = null, near = 1e9;
    for (let j = Math.floor(y / T); j * T < y + H; j++) for (let i = Math.floor(x / T); i * T < x + W; i++) {
      const c = tiles.get(key(i, j)), px = i * T - x, py = j * T - y;
      if (c) ctx.drawImage(c, px, py);
      else { const d = Math.hypot(px + T / 2 - W / 2, py + T / 2 - H / 2); if (d < near) { near = d; want = [i, j]; } }
      if ($("tGrid").checked) { ctx.strokeStyle = "#fff"; ctx.strokeRect(px + 0.5, py + 0.5, T, T); }
    }
    $("tInfo").textContent = "x " + x.toLocaleString("en-US") + ", y " + y.toLocaleString("en-US") + (last ? ". Last square took " + last.toFixed(0) + " ms on this computer." : "");
    if (want && !busy) { busy = true; requestAnimationFrame(() => { busy = false; make(want); }); }
  }
  function make([i, j]) {
    const start = performance.now();
    let px;
    try { px = model.region(i * T, j * T, T, T); } catch (e) { $("tInfo").textContent = "The network stopped: " + e.message; return; }
    last = performance.now() - start;
    const c = document.createElement("canvas"); c.width = c.height = T;
    c.getContext("2d").putImageData(new ImageData(px, T, T), 0, 0);
    if (tiles.size > 600) tiles.delete(tiles.keys().next().value);   // oldest first: it can always be made again
    tiles.set(key(i, j), c);
    paint();
  }
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY, x, y]; canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag"); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    x = Math.round(drag[2] - (e.clientX - drag[0]) / scale); y = Math.round(drag[3] - (e.clientY - drag[1]) / scale); paint();
  });
  for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, () => { drag = null; canvas.classList.remove("drag"); });
  canvas.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: [-64, 0], ArrowRight: [64, 0], ArrowUp: [0, -64], ArrowDown: [0, 64] }[e.key];
    if (d) { e.preventDefault(); x += d[0]; y += d[1]; paint(); }
  });
  $("tHome").addEventListener("click", () => { x = y = 0; paint(); });
  $("tFar").addEventListener("click", () => { x = y = 1000000; paint(); });
  $("tGrid").addEventListener("change", paint);

  fit();
  show((parseInt(location.hash.slice(1), 10) || 1) - 1);
})();
