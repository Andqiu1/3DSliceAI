/* Viewer for the universal model demo (see universal.js for the network).
 * Two models: the seven-material colour model, and the newer one that also makes height, from which the
 * normals are computed. The newer one is downloaded only when it is picked. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const gate = $("uGate");
  if (!gate) return;

  const LABEL = { soil: "Soil", pine: "Pine", dark_rock: "Dark rock", marble: "Marble", osb: "Strand board", desert_sand: "Sand", carved_layer_stack: "Carved stone" };
  // the newer model's textures; "new" ones were never part of its training
  const LABEL_MAPS = { brick_wall_006: "Brick wall", castle_brick_broken_06: "Broken brick (new)", whitewashed_brick: "Painted brick (new)",
    cobblestone_floor_01: "Cobbles", rock_wall_10: "Rock wall", trail: "Dirt trail (new)" };
  const MODELS = { color: { base: "assets/model/" }, maps: { base: "assets/model_height/" } };
  const T = 128;                       // tile size in pixels
  const W = 768, H = 432;              // canvas size
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmt = (n) => Math.round(n).toLocaleString("en-US");
  const OFF = $("uTex");               // texture buttons container

  let model = null, ctx = null;
  const view = { x: 0, y: 0 };
  const st = { a: 0, seed: 0, grid: false, auto: false, drag: false, model: "color", view: "color", light: [-0.55, 0.6, 0.58] };
  let cache = new Map(), stale = new Map(), key = "", queue = [], pending = new Set();
  let tiles = 0;

  function codeKey() { return [st.model, st.a, st.seed].join("|"); }
  function applyCode() {
    model.setCode(st.a);
    // the newer model is slower: show empty squares, not the previous texture, while it works
    stale = st.model === "maps" ? new Map() : cache; cache = new Map(); pending.clear(); queue = []; key = codeKey();
    // keep only the tiles near the view as "stale" backdrop so memory stays bounded
    schedule();
  }

  // A tile holds its maps; its canvas shows the chosen view and is repainted only when the view or light changes.
  function tileCanvas(t) {
    const want = st.view === "lit" ? "lit|" + st.light.join(",") : st.view;
    if (t.shown === want) return t.canvas;
    let px = t.maps[st.view === "lit" ? "color" : st.view] || t.maps.color;
    if (st.view === "lit" && t.maps.normal) px = light(t.maps.color, t.maps.normal);
    t.canvas.getContext("2d").putImageData(new ImageData(px, T, T), 0, 0);
    t.shown = want;
    return t.canvas;
  }
  // Lambert shading of the colour through the normal map, as texsynth.maps.lit
  function light(color, normal) {
    const out = new Uint8ClampedArray(color.length), [lx, ly, lz] = st.light, len = Math.hypot(lx, ly, lz);
    for (let i = 0; i < color.length; i += 4) {
      const d = ((normal[i] / 127.5 - 1) * lx + (normal[i + 1] / 127.5 - 1) * ly + (normal[i + 2] / 127.5 - 1) * lz) / len;
      const shade = (0.25 + 0.75 * Math.min(1, Math.max(0, d))) * 1.3;
      out[i] = color[i] * shade; out[i + 1] = color[i + 1] * shade; out[i + 2] = color[i + 2] * shade; out[i + 3] = 255;
    }
    return out;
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
        let maps;
        try {
          maps = st.model === "maps" ? model.maps(t.tx * T, t.ty * T, T, T, st.seedValue)
            : { color: model.region(t.tx * T, t.ty * T, T, T, st.seedValue) };
        } catch (e) { fail(e); return; }
        const ms = performance.now() - t0;
        if (k0 === key) {
          const c = document.createElement("canvas"); c.width = c.height = T;
          cache.set(t.id, { maps, canvas: c, shown: null });
          tiles++;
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
      if (c) ctx.drawImage(tileCanvas(c), px, py);
      else { ctx.fillStyle = "#171b19"; ctx.fillRect(px, py, T, T); }
    }
    if (st.grid) {
      ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.lineWidth = 1; ctx.beginPath();
      for (let tx = x0; tx <= x1 + 1; tx++) { const px = tx * T - view.x + 0.5; ctx.moveTo(px, 0); ctx.lineTo(px, H); }
      for (let ty = y0; ty <= y1 + 1; ty++) { const py = ty * T - view.y + 0.5; ctx.moveTo(0, py); ctx.lineTo(W, py); }
      ctx.stroke();
    }
    $("uX").textContent = fmt(view.x + W / 2); $("uY").textContent = fmt(view.y + H / 2);          // the middle, where a jump leads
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

  const labelOf = (n) => (st.model === "maps" && LABEL_MAPS[n]) || LABEL[n] || n;
  function buildTextures() {
    OFF.textContent = "";
    OFF.classList.toggle("six", st.model === "maps");
    model.names.forEach((n, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "tex"; b.dataset.i = i; b.setAttribute("aria-pressed", i === st.a);
      // textures without a photo are shown by a picture of what the model makes
      const own = st.model !== "maps" || model.man.textures[i].photo;
      const src = own ? "assets/materials/" + n + "_diff.jpg" : MODELS.maps.base + "thumb_" + n + ".jpg";
      b.innerHTML = '<img src="' + src + '" alt=""><span>' + labelOf(n) + "</span>";
      b.addEventListener("click", () => { st.a = i; OFF.querySelectorAll(".tex").forEach((o) => o.setAttribute("aria-pressed", o === b)); applyCode(); });
      OFF.appendChild(b);
    });
  }

  /* "ANGLE (Intel, Intel(R) Iris(R) Xe Graphics (0x0000A7A0) Direct3D11 vs_5_0 ps_5_0, D3D11)" is an Intel Iris Xe Graphics. */
  function card(s) {
    const inner = /^ANGLE \((.*)\)$/.exec(s), parts = inner ? inner[1].split(", ") : [s];
    return (parts[1] || parts[0]).replace(/^ANGLE Metal Renderer: /, "").replace(/\((R|TM|C)\)/gi, "").replace(/ \(0x.*$| Direct3D.*$| OpenGL.*$/i, "").replace(/ +/g, " ").trim() || s;
  }
  function info() {
    const maps = st.model === "maps";
    $("uParams").textContent = (model.man.params / 1e6).toFixed(2) + " M";
    $("uShared").textContent = maps ? "parameters, trained on 135 textures" : "parameters, shared by 7 textures";
    $("uNoise").textContent = maps ? "plus brick and tile lattices read from each photo, and fine noise for detail"
      : "noise at four scales, the coarsest with 256 px cells";
    $("uRf").textContent = model.man.receptiveField;
    $("uStep").textContent = maps ? "9,000 steps" : "step 8,500";
    $("uStepNote").textContent = maps ? "Trained on an H100 with height maps; 16 textures held out to check it."
      : "Trained on an H100 in three stages with growing crops; stopped early, before the planned schedule ended.";
    $("uGpu").textContent = card(model.gpu);
  }

  function pressed(attr, value) {
    document.querySelectorAll("[" + attr + "]").forEach((b) => b.setAttribute("aria-pressed", b.getAttribute(attr) === value));
  }
  function setView(v) {
    st.view = v; pressed("data-uview", v);
    $("uModelNote").textContent = v === "lit" ? (matchMedia("(hover: none)").matches ? "Drag the picture, and the light goes where your finger is." : "Move your pointer over the picture to move the light.") : v === "height" ? "White is high and black is low." : "";
    draw();
  }
  let loading = null, after = null;                            // the view that is on its way while a network loads, and what was picked meanwhile
  async function setModel(kind, view) {
    if (loading) { after = [kind, view]; return; }
    if (kind === st.model) { setView(view); return; }
    loading = view;
    const note = $("uModelNote");
    try {
      if (!MODELS[kind].model) {
        note.textContent = "Loading the network with height (6.6 MB)…";
        MODELS[kind].model = await UniversalModel.load(MODELS[kind].base);
      }
      const name = model.names[st.a];
      st.model = kind; model = MODELS[kind].model;
      st.a = Math.max(0, model.names.indexOf(name));           // keep the texture if both models have it
      st.seedValue = (model.seed + st.seed * 7919) >>> 0;
      pressed("data-umodel", kind);
      buildTextures(); info(); setView(view);
      cache = new Map(); applyCode(); stale = new Map(); draw();
    } catch (e) {
      console.error(e);
      note.textContent = "Could not load the network with height: " + (e && e.message ? e.message : e);
    } finally { loading = null; }
    if (after) { const last = after; after = null; setModel(...last); }
  }

  function buildUI() {
    buildTextures();
    document.querySelectorAll("[data-umodel]").forEach((b) => b.addEventListener("click", () => setModel(b.dataset.umodel, b.dataset.umodel === "color" ? "color" : loading || st.view)));
    // only the newer model has height, so the other views switch to it
    document.querySelectorAll("[data-uview]").forEach((b) => b.addEventListener("click", () => setModel(b.dataset.uview === "color" ? st.model : "maps", b.dataset.uview)));
    document.querySelectorAll("[data-ujump]").forEach((b) => b.addEventListener("click", () => { jump(Number(b.dataset.ujump), view.y + H / 2); }));
    $("uGrid").addEventListener("change", (e) => { st.grid = e.target.checked; draw(); });
    $("uAuto").addEventListener("change", (e) => { st.auto = e.target.checked; });
    $("uSeed").addEventListener("click", () => { st.seed++; st.seedValue = (model.seed + st.seed * 7919) >>> 0; applyCode(); });
    $("uVerify").addEventListener("click", () => {
      const out = $("uVerifyOut"), b = $("uVerify"), before = out.textContent;
      out.style.color = ""; out.textContent = "Making the pieces and comparing them. This can take a few seconds."; b.disabled = true;
      setTimeout(() => { try { verify(); } catch (e) { out.textContent = before; fail(e); } finally { b.disabled = false; } }, 60);      // after the browser has drawn that line
    });

    const cv = $("uCanvas");
    let drag = null;
    cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; st.drag = true; cv.setPointerCapture(e.pointerId); cv.classList.add("drag"); lamp(e); });
    let lightFrame = false;
    const lamp = (e) => {                                      // a finger is over the picture only while it drags, so it does both
      if (st.view !== "lit" || lightFrame || (drag && e.pointerType === "mouse")) return;
      const r = cv.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * 2 - 1, y = 1 - ((e.clientY - r.top) / r.height) * 2;
      st.light = [Math.round(x * 20) / 20, Math.round(y * 20) / 20, 0.55];
      lightFrame = true; requestAnimationFrame(() => { lightFrame = false; draw(); });
    };
    cv.addEventListener("pointermove", (e) => {
      lamp(e);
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
    const seed = st.seedValue, names = st.model === "maps" ? ["color", "height", "normal"] : ["color"];
    const get = (x, y, pw, ph) => (st.model === "maps" ? model.maps(x, y, pw, ph, seed) : { color: model.region(x, y, pw, ph, seed) });
    const t0 = performance.now();
    const whole = get(x0, y0, w, h), again = get(x0, y0, w, h);
    const xs = [0, 53, 107, 160], ys = [0, 37, 96];
    const stitched = {};
    for (const n of names) stitched[n] = new Uint8ClampedArray(w * h * 4);
    for (let j = 0; j < 2; j++) for (let i = 0; i < 3; i++) {
      const pw = xs[i + 1] - xs[i], ph = ys[j + 1] - ys[j];
      const piece = get(x0 + xs[i], y0 + ys[j], pw, ph);
      for (const n of names) for (let r = 0; r < ph; r++) stitched[n].set(piece[n].subarray(r * pw * 4, (r + 1) * pw * 4), ((ys[j] + r) * w + xs[i]) * 4);
    }
    let diff = 0, rep = 0;
    for (let i = 0; i < w * h * 4; i += 4) {
      const differs = (other) => names.some((n) => whole[n][i] !== other[n][i] || whole[n][i + 1] !== other[n][i + 1] || whole[n][i + 2] !== other[n][i + 2]);
      if (differs(stitched)) diff++;
      if (differs(again)) rep++;
    }
    out.textContent = "One piece against six" + (names.length > 1 ? ", with height and normals" : "") + ": " + fmt(diff) + " of " + fmt(w * h) + " pixels differ. Making it a second time changed " + fmt(rep) +
      ". All of it took " + ((performance.now() - t0) / 1000).toFixed(1) + " s, at x = 1,000,003.";
    model.clearPool();
    out.style.color = diff === 0 && rep === 0 ? "var(--accent2)" : "var(--warn)";
  }

  function fail(e) {
    console.error(e);
    $("uApp").hidden = true; gate.hidden = false; $("uLoad").disabled = false; $("uLoad").textContent = "Try again";
    $("uErr").textContent = "Could not run the network here: " + (e && e.message ? e.message : e) + ". The first page has pictures of what it makes.";
  }

  let built = false;                   // the controls are wired once, also when "Try again" loads the model again
  $("uLoad").addEventListener("click", async () => {
    const btn = $("uLoad");
    btn.disabled = true; btn.textContent = "Loading…"; $("uErr").textContent = "";
    try {
      // After a failure this starts again from the colour model; the newer one is loaded afresh when picked.
      MODELS.maps.model = null;
      st.model = "color"; st.view = "color"; st.a = 0; st.seed = 0;
      pressed("data-umodel", "color"); pressed("data-uview", "color"); $("uModelNote").textContent = "";
      model = MODELS.color.model = await UniversalModel.load(MODELS.color.base);
      const cv = $("uCanvas"); cv.width = W; cv.height = H; ctx = cv.getContext("2d");
      st.seedValue = model.seed; key = codeKey();
      if (built) buildTextures(); else { buildUI(); built = true; }
      info();
      gate.hidden = true; $("uApp").hidden = false;
      st.auto = !reduce; $("uAuto").checked = st.auto;
      jump(0, 0);
    } catch (e) { fail(e); }
  });
})();
