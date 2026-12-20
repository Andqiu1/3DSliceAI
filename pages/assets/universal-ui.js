/* Viewer for the universal model demo (see universal.js for the network). */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const gate = $("uGate");
  if (!gate) return;

  const LABEL = { soil: "Soil", pine: "Coated pine", dark_rock: "Dark rock", marble: "Marble cliff", osb: "OSB", desert_sand: "Desert sand", carved_layer_stack: "Carved layers" };
  const T = 128;                       // tile size in pixels
  const W = 768, H = 432;              // canvas size
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmt = (n) => Math.round(n).toLocaleString("en-US");
  const OFF = $("uTex");               // texture buttons container

  let model = null, ctx = null;
  const view = { x: 0, y: 0 };
  const st = { a: 0, b: 0, mix: 0, seed: 0, grid: false, auto: false, drag: false };
  let cache = new Map(), stale = new Map(), key = "", queue = [], pending = new Set();
  let tiles = 0, msSum = 0;

  function codeKey() { return [st.a, st.b, st.mix, st.seed].join("|"); }
  function applyCode() {
    model.setCode(st.a, st.b, st.mix / 100);
    stale = cache; cache = new Map(); pending.clear(); queue = []; key = codeKey();
    // keep only the tiles near the view as "stale" backdrop so memory stays bounded
    schedule();
  }

  function tileRange() {
    return [Math.floor(view.x / T), Math.floor((view.x + W - 1) / T), Math.floor(view.y / T), Math.floor((view.y + H - 1) / T)];
  }
  function schedule() {
    const [x0, x1, y0, y1] = tileRange(), cx = view.x + W / 2, cy = view.y + H / 2, want = [];
    for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) {
      const id = tx + "," + ty;
      if (!cache.has(id)) want.push({ id, tx, ty, d: Math.hypot(tx * T + T / 2 - cx, ty * T + T / 2 - cy) });
    }
    want.sort((p, q) => p.d - q.d);
    queue = want;
    pump();
  }
  let pumping = false;
  function pump() {
    if (pumping || !queue.length) return;
    pumping = true;
    requestAnimationFrame(() => {
      pumping = false;
      const t = queue.shift();
      if (t && !cache.has(t.id)) {
        const k0 = key, t0 = performance.now();
        let px;
        try { px = model.region(t.tx * T, t.ty * T, T, T, st.seedValue); } catch (e) { fail(e); return; }
        const ms = performance.now() - t0;
        if (k0 === key) {
          const c = document.createElement("canvas"); c.width = c.height = T;
          c.getContext("2d").putImageData(new ImageData(px, T, T), 0, 0);
          cache.set(t.id, c);
          tiles++; msSum += ms;
          $("uTiles").textContent = fmt(tiles); $("uLast").textContent = ms.toFixed(0) + " ms";
          $("uMs").textContent = ms.toFixed(0) + " ms";
          $("uMsNote").textContent = "per " + T + " px tile (" + T + "×" + T + "), on this GPU. Same cost at any coordinate.";
          draw();
        }
      }
      if (queue.length) pump();
    });
  }

  function draw() {
    ctx.fillStyle = "#101312"; ctx.fillRect(0, 0, W, H);
    const [x0, x1, y0, y1] = tileRange();
    for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) {
      const id = tx + "," + ty, c = cache.get(id) || stale.get(id);
      const px = tx * T - view.x, py = ty * T - view.y;
      if (c) ctx.drawImage(c, px, py);
      else { ctx.fillStyle = "#171b19"; ctx.fillRect(px, py, T, T); }
    }
    if (st.grid) {
      ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.lineWidth = 1; ctx.beginPath();
      for (let tx = x0; tx <= x1 + 1; tx++) { const px = tx * T - view.x + 0.5; ctx.moveTo(px, 0); ctx.lineTo(px, H); }
      for (let ty = y0; ty <= y1 + 1; ty++) { const py = ty * T - view.y + 0.5; ctx.moveTo(0, py); ctx.lineTo(W, py); }
      ctx.stroke();
    }
    $("uX").textContent = fmt(view.x); $("uY").textContent = fmt(view.y);
  }

  function move(dx, dy) {
    view.x += dx; view.y += dy;
    draw(); schedule();
    // forget tiles that are far away
    if (cache.size > 160) {
      const [x0, x1, y0, y1] = tileRange();
      for (const id of cache.keys()) { const [tx, ty] = id.split(",").map(Number); if (tx < x0 - 3 || tx > x1 + 3 || ty < y0 - 3 || ty > y1 + 3) cache.delete(id); }
    }
    if (stale.size > 160) stale = new Map();
  }
  function jump(x, y) {
    view.x = Math.round(x - W / 2); view.y = Math.round(y - H / 2);
    stale = new Map(); cache = new Map(); key = codeKey(); queue = [];
    draw(); schedule();
  }

  /** One selectable texture; text and image are set through the DOM, so a user-supplied name cannot inject markup. */
  function addTexButton(i, label, src) {
    const b = document.createElement("button"), img = document.createElement("img"), sp = document.createElement("span");
    b.className = "tex"; b.dataset.i = i; b.setAttribute("aria-pressed", i === st.a);
    img.src = src; img.alt = ""; sp.textContent = label;
    b.append(img, sp);
    b.addEventListener("click", () => { st.a = i; OFF.querySelectorAll(".tex").forEach((o) => o.setAttribute("aria-pressed", o === b)); applyCode(); });
    OFF.appendChild(b);
    return b;
  }

  /** Register a new code (your picture's closest blend, or one fitted offline) and show it. */
  function addOwnTexture(label, code, thumb) {
    const i = model.addCode(label, code);
    if (!thumb) {                                     // draw a small sample of the new texture as its thumbnail
      model.setCodeVector(code);
      const c = document.createElement("canvas"); c.width = c.height = 96;
      c.getContext("2d").putImageData(new ImageData(model.region(1000000, 0, 96, 96, model.seed), 96, 96), 0, 0);
      thumb = c.toDataURL("image/jpeg", 0.85);
    }
    const b = addTexButton(i, label, thumb);
    const o = document.createElement("option"); o.value = i; o.textContent = label; $("uB").appendChild(o);
    b.click();
    return i;
  }

  function initOwn() {
    const out = $("uOwnOut"), fitBtn = $("uFit"), say = (t, bad) => { out.textContent = t; out.style.color = bad ? "var(--warn)" : ""; };
    let source = null, objectUrl = null, fileName = "your picture";
    const show = (url) => { const im = $("uOwnImg"); im.src = url; im.hidden = false; };
    async function takePicture(file) {
      if (!file) return;
      if (!/^image\//.test(file.type)) { say("That file is not a picture.", true); return; }
      if (file.size > 30 * 1024 * 1024) { say("That picture is larger than 30 MB; please shrink it first.", true); return; }
      try {
        const bmp = await createImageBitmap(file);
        source = bmp; fileName = file.name.replace(/\.[^.]*$/, "").slice(0, 24) || "your picture";
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        objectUrl = URL.createObjectURL(file); show(objectUrl);
        fitBtn.disabled = false;
        say(bmp.width + " × " + bmp.height + " px. Press the button to find the closest blend.");
      } catch (e) { source = null; fitBtn.disabled = true; say("Could not read that picture (" + (e && e.message ? e.message : "unsupported format") + ").", true); }
    }
    $("uFile").addEventListener("change", (e) => takePicture(e.target.files[0]));
    const box = $("uOwn");
    box.addEventListener("dragover", (e) => { e.preventDefault(); box.classList.add("over"); });
    box.addEventListener("dragleave", () => box.classList.remove("over"));
    box.addEventListener("drop", (e) => { e.preventDefault(); box.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f && /json$/i.test(f.name)) loadCode(f); else takePicture(f); });

    fitBtn.addEventListener("click", async () => {
      if (!source) return;
      fitBtn.disabled = true;
      try {
        const r = await UniversalFit.matchBlend(model, source, { scale: $("uFitScale").value, onProgress: (f, t) => say(t) });
        const top = r.weights.map((w, k) => [w, k]).sort((p, q) => q[0] - p[0]).filter((p) => p[0] >= 0.05).slice(0, 4);
        addOwnTexture(fileName + " (blend)", r.code, objectUrl);
        say("Closest blend: " + top.map(([w, k]) => Math.round(w * 100) + "% " + (LABEL[r.names[k]] || r.names[k])).join(", ") +
          ". Picture read at " + Math.round(r.scale * 100) + "% size. Pan the viewer above to see it extend; use the Blend control to mix it with another texture.");
      } catch (e) { say("Could not match: " + (e && e.message ? e.message : e), true); }
      fitBtn.disabled = false;
      model.setCode(st.a, st.b, st.mix / 100);
    });

    async function loadCode(file) {
      try {
        if (file.size > 200 * 1024) throw new Error("that file is too large for a texture code");
        const j = JSON.parse(await file.text());
        if (!j || j.format !== "tex-synth-code" || !Array.isArray(j.code)) throw new Error("this is not a tex-synth code file (made by scripts/fit_texture.py)");
        if (j.embedDim !== model.man.embedDim || j.code.length !== model.man.embedDim) throw new Error("this code has the wrong length for the model");
        if (j.modelParams && j.modelParams !== model.man.params) throw new Error("this code was fitted to a different version of the model (" + fmt(j.modelParams) + " parameters, this page runs " + fmt(model.man.params) + ")");
        const code = Float32Array.from(j.code.map(Number));
        const label = String(j.name || file.name.replace(/\.json$/i, "")).slice(0, 24);
        addOwnTexture(label, code);
        say("Loaded the fitted code \u201c" + label + "\u201d. It is a real fit of the code to a picture, not a blend of the known textures.");
      } catch (e) { say("Could not load that code: " + (e && e.message ? e.message : e), true); }
    }
    $("uCodeFile").addEventListener("change", (e) => { if (e.target.files[0]) loadCode(e.target.files[0]); e.target.value = ""; });
    $("uExample").addEventListener("click", async () => {
      try { const r = await fetch("assets/fit/trail.json"); loadCode(new File([await r.blob()], "trail.json", { type: "application/json" })); } catch (e) { say("Could not fetch the example.", true); }
    });
  }

  function buildUI() {
    model.names.forEach((n, i) => addTexButton(i, LABEL[n] || n, "assets/materials/" + n + "_diff.jpg"));
    const sel = $("uB");
    model.names.forEach((n, i) => { const o = document.createElement("option"); o.value = i; o.textContent = LABEL[n] || n; sel.appendChild(o); });
    st.b = 1; sel.value = 1;
    sel.addEventListener("change", () => { st.b = +sel.value; if (st.mix) applyCode(); });
    let deb = 0;
    $("uMix").addEventListener("input", (e) => {
      st.mix = +e.target.value; $("uMixV").textContent = st.mix + "%";
      clearTimeout(deb); deb = setTimeout(applyCode, 200);
    });
    document.querySelectorAll("[data-ujump]").forEach((b) => b.addEventListener("click", () => { const [x, y] = b.dataset.ujump.split(",").map(Number); jump(x, y); }));
    $("uGrid").addEventListener("change", (e) => { st.grid = e.target.checked; draw(); });
    $("uAuto").addEventListener("change", (e) => { st.auto = e.target.checked; });
    $("uSeed").addEventListener("click", () => { st.seed++; st.seedValue = (model.seed + st.seed * 7919) >>> 0; applyCode(); });
    $("uVerify").addEventListener("click", verify);

    const cv = $("uCanvas");
    let drag = null;
    cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; st.drag = true; cv.setPointerCapture(e.pointerId); cv.classList.add("drag"); });
    cv.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const k = W / cv.getBoundingClientRect().width;
      move(-Math.round((e.clientX - drag.x) * k), -Math.round((e.clientY - drag.y) * k));
      drag.x = e.clientX; drag.y = e.clientY;
    });
    const end = () => { drag = null; st.drag = false; cv.classList.remove("drag"); };
    cv.addEventListener("pointerup", end); cv.addEventListener("pointercancel", end);
    cv.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-48, 0], ArrowRight: [48, 0], ArrowUp: [0, -48], ArrowDown: [0, 48] }[e.key];
      if (d) { e.preventDefault(); move(d[0], d[1]); }
    });
    // auto-scroll: drift right and slightly down; pauses while dragging, hidden or off-screen
    let last = 0, visible = true;
    new IntersectionObserver((en) => { visible = en[0].isIntersecting; }).observe(cv);
    const loop = (now) => {
      if (st.auto && !st.drag && visible && !document.hidden && queue.length < 3) {
        const dt = Math.min(64, now - (last || now)); move(Math.round(dt * 0.09) || 1, 0);
      }
      last = now; requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  function verify() {
    const out = $("uVerifyOut"), x0 = 1000003, y0 = -2001, w = 160, h = 96;
    const seed = st.seedValue;
    const t0 = performance.now();
    const whole = model.region(x0, y0, w, h, seed);
    const again = model.region(x0, y0, w, h, seed);
    const xs = [0, 53, 107, 160], ys = [0, 37, 96];
    const stitched = new Uint8ClampedArray(w * h * 4);
    for (let j = 0; j < 2; j++) for (let i = 0; i < 3; i++) {
      const pw = xs[i + 1] - xs[i], ph = ys[j + 1] - ys[j];
      const piece = model.region(x0 + xs[i], y0 + ys[j], pw, ph, seed);
      for (let r = 0; r < ph; r++) stitched.set(piece.subarray(r * pw * 4, (r + 1) * pw * 4), ((ys[j] + r) * w + xs[i]) * 4);
    }
    let diff = 0, rep = 0;
    for (let i = 0; i < w * h * 4; i += 4) {
      if (whole[i] !== stitched[i] || whole[i + 1] !== stitched[i + 1] || whole[i + 2] !== stitched[i + 2]) diff++;
      if (whole[i] !== again[i] || whole[i + 1] !== again[i + 1] || whole[i + 2] !== again[i + 2]) rep++;
    }
    out.textContent = "Region at x = 1,000,003, y = −2,001 (" + w + "×" + h + "), current texture: six independent pieces vs one shot: " + fmt(diff) +
      " of " + fmt(w * h) + " px differ. Repeat run: " + fmt(rep) + " differ. (" + (performance.now() - t0).toFixed(0) + " ms)";
    model.clearPool();
    out.style.color = diff === 0 && rep === 0 ? "var(--accent2)" : "var(--warn)";
  }

  function fail(e) {
    console.error(e);
    $("uApp").hidden = true; gate.hidden = false; $("uLoad").disabled = false; $("uLoad").textContent = "Try again";
    $("uErr").textContent = "Could not run the model here: " + (e && e.message ? e.message : e) + ". The gallery above shows what it produces.";
  }

  $("uLoad").addEventListener("click", async () => {
    const btn = $("uLoad");
    btn.disabled = true; btn.textContent = "Loading…"; $("uErr").textContent = "";
    try {
      model = await UniversalModel.load("assets/model/");
      const cv = $("uCanvas"); cv.width = W; cv.height = H; ctx = cv.getContext("2d");
      st.seedValue = model.seed; key = codeKey();
      buildUI(); initOwn();
      $("uParams").textContent = (model.man.params / 1e6).toFixed(2) + " M";
      $("uRf").textContent = model.man.receptiveField;
      $("uGpu").textContent = model.gpu.replace(/^ANGLE \((.*)\)$/, "$1");
      gate.hidden = true; $("uApp").hidden = false;
      st.auto = !reduce; $("uAuto").checked = st.auto;
      jump(1000000, 0);
    } catch (e) { fail(e); }
  });
})();
