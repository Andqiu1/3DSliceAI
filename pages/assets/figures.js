/* The figures of the first page, and the lamp on the details page.  Each is an ordinary picture in the HTML; this script makes it answer the reader.
 *
 *   #pair   a photograph beside the surface the network makes of it (universal.js).  Both move together: the photograph is laid
 *           again and again, the network goes on.
 *   #far    the photograph laid side by side, and the network's surface, seen from closer or further away
 *   #faces  one broken face as the physics calculation and as the network give it, in the same place
 *   #all    one piece of each of the 135 materials of the newer network
 *   #cracks four simulated blows and the network's answers, below each other or the answers drawn into the simulation
 *   data-lit="brick"  the lit picture in a set of maps (assets/img/maps_brick_*.jpg): the lamp goes where the pointer is
 *
 * What only makes sense with the script (a line that says "drag") carries data-js and is hidden until its figure works.
 * A word of the text with data-pair, data-far or data-all becomes a button that puts the figure into the state it names.
 * scripts/web/make_figures_web.py writes the pictures. */
(function () {
  "use strict";
  const HERE = document.currentScript.src.replace(/[^/]*$/, "");       // the folder of this script: the first page lies outside pages/, the details page in it
  const V = "?v=20261229a", MADE = HERE + "made/";
  const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const button = (text, on, label) => { const b = make("button", "", text); b.type = "button"; b.onclick = on; if (label) b.setAttribute("aria-label", label); return b; };
  const group = (label, ...list) => { const g = make("div", "seg"); g.setAttribute("role", "group"); g.setAttribute("aria-label", label); g.append(...list); return g; };
  const picture = (src) => new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => no(new Error(src)); im.src = src + V; });
  const works = (box) => document.querySelectorAll(`[data-js="${box.id}"]`).forEach((e) => { e.hidden = false; });
  const words = (kind, act, box) => document.querySelectorAll(`span[data-${kind}]`).forEach((e) => { const b = make("button", "say"); b.type = "button"; b.append(...e.childNodes); b.onclick = () => { act(e.dataset[kind]); const r = box.getBoundingClientRect(); if (r.bottom < 90 || r.top > innerHeight - 90) box.scrollIntoView(); }; e.replaceWith(b); });     // on a phone the figure may have left the screen
  const near = (id, start, box = document.getElementById(id)) => {
    if (!box) return;
    const seen = new IntersectionObserver((e) => { if (!e.some((x) => x.isIntersecting)) return; seen.disconnect(); Promise.resolve(start(box)).catch((err) => console.warn(id + ":", err.message)); }, { rootMargin: "500px" });
    seen.observe(box);
  };
  const sharp = () => Math.min(2, window.devicePixelRatio || 1);

  /* ---------------------------------------------------------------- the photograph and the endless surface */
  near("pair", async (box) => {
    const T = 128, NAMES = [["soil", "Soil"], ["pine", "Pine"], ["dark_rock", "Dark rock"], ["marble", "Marble"], ["osb", "Strand board"], ["desert_sand", "Sand"], ["carved_layer_stack", "Carved stone"]];
    const X0 = 1000000, READY = { x: X0 - 128, y: -64, w: 1280, h: 512 };                  // the piece that is there as a picture
    const frames = [box.querySelector(".photo"), box.querySelector(".made")], both = [make("canvas"), make("canvas")], [one, canvas] = both, p = one.getContext("2d"), g = canvas.getContext("2d");
    const where = make("span"), copy = make("output"), say = make("span"), read = (name) => Promise.all([picture(MADE + name + "_photo.jpg"), picture(MADE + name + ".jpg")]);
    let now = "marble", [photo, base] = await read(now), model = null, asked = null, off = false, wanted = now, tiles = new Map(), queue = [], busy = false, x = X0, y = 0, w = 0, h = 0;

    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "Surface made by the network. Drag it, or move it with the arrow keys.");
    one.setAttribute("role", "img"); one.setAttribute("aria-label", "The photo, repeated. It moves with the other picture.");
    function draw() {
      const s = canvas.width / w, n = photo.width, u = (((x - X0) % n) + n) % n, v = ((y % n) + n) % n;
      // On whole pixels of the screen: a square that ends inside one would leave a faint line, which looks like a seam.
      const put = (to, im, a, b) => { const l = Math.round(a * s), t = Math.round(b * s); to.drawImage(im, l, t, Math.round((a + im.width) * s) - l, Math.round((b + im.height) * s) - t); };
      for (let j = -v; j < h; j += n) for (let i = -u; i < w; i += n) put(p, photo, i, j);
      g.clearRect(0, 0, canvas.width, canvas.height); put(g, base, READY.x - x, READY.y - y);
      for (const [k, c] of tiles) { const [i, j] = k.split(",").map(Number), a = i * T - x, b = j * T - y; if (a > -T && b > -T && a < w && b < h) put(g, c, a, b); }
      const far = Math.round(Math.hypot(x - X0, y)), nth = Math.abs(Math.floor((x - X0 + w / 2) / n)) + Math.abs(Math.floor((y + h / 2) / n));   // the copy in the middle
      where.textContent = far ? far.toLocaleString("en-US") + (far === 1 ? " pixel" : " pixels") + " from the start" : ""; copy.textContent = nth ? ", copy " + (nth + 1) : "";
    }
    const inPicture = (i, j) => i * T >= READY.x && j * T >= READY.y && (i + 1) * T <= READY.x + READY.w && (j + 1) * T <= READY.y + READY.h;
    function want() {
      if (!model) return;
      const list = [], cx = x + w / 2, cy = y + h / 2;
      for (let j = Math.floor(y / T); j * T < y + h; j++) for (let i = Math.floor(x / T); i * T < x + w; i++)
        if (!inPicture(i, j) && !tiles.has(i + "," + j)) list.push([i, j, Math.hypot(i * T + T / 2 - cx, j * T + T / 2 - cy)]);
      queue = list.sort((a, b) => a[2] - b[2]);
      if (tiles.size > 400) for (const k of tiles.keys()) { const [i, j] = k.split(",").map(Number); if (Math.abs(i * T - cx) > 3 * w || Math.abs(j * T - cy) > 3 * h) tiles.delete(k); }
      next();
    }
    function next() {
      if (busy || !queue.length) return;
      busy = true;
      requestAnimationFrame(() => {
        busy = false; const t = queue.shift(); if (!t) return;
        try {
          const c = make("canvas"); c.width = c.height = T;
          c.getContext("2d").putImageData(new ImageData(model.region(t[0] * T, t[1] * T, T, T), T, T), 0, 0);
          tiles.set(t[0] + "," + t[1], c); draw();
        } catch (e) { stop(e); return; }
        next();
      });
    }
    const hold = () => { x = Math.max(READY.x, Math.min(READY.x + READY.w - w, x)); y = Math.max(READY.y, Math.min(READY.y + READY.h - h, y)); };
    function stop(e) { model = null; off = true; queue = []; hold(); draw(); say.textContent = "The network does not run in this browser (" + e.message + "), so the surface ends here."; }
    function network() {
      if (!asked && !off) asked = UniversalModel.load(HERE + "model/").then(async (m) => { await m.compile(); model = m; say.textContent = ""; m.setCode(m.names.indexOf(now)); want(); })
        .catch((e) => { stop(e); asked = null; say.textContent = "The network could not be loaded (" + e.message + "), so the surface ends here for now."; });
      return asked;
    }
    const retry = () => { if (!model && !asked) off = false; };                          // the download failed: each new press tries again
    function move(dx, dy) {
      x += dx; y += dy;
      if (off) hold();
      draw(); network(); want();
    }
    async function choose(name) {
      wanted = name; let got;
      try { got = await read(name); }
      catch (e) { if (wanted === name) { wanted = now; say.textContent = "The pictures of this material could not be loaded."; } return; }
      if (wanted !== name) return;                                                       // another was picked while this one loaded
      if (!off) say.textContent = "";
      now = name; [photo, base] = got; tiles = new Map(); queue = []; x = X0; y = 0;
      if (model) model.setCode(model.names.indexOf(name));
      row.querySelectorAll("button").forEach((q) => q.setAttribute("aria-pressed", String(q.dataset.m === name)));
      draw(); want();
    }

    let held = null;                                     // the finger or mouse button that drags
    for (const c of both) {
      c.addEventListener("pointerdown", (e) => { if (e.button) return; held = { id: e.pointerId, x: e.clientX, y: e.clientY }; c.setPointerCapture(e.pointerId); c.classList.add("drag"); retry(); network(); });
      c.addEventListener("pointermove", (e) => { if (!held || held.id !== e.pointerId) return; move(held.x - e.clientX, held.y - e.clientY); held.x = e.clientX; held.y = e.clientY; });
      for (const t of ["pointerup", "pointercancel"]) c.addEventListener(t, () => { held = null; c.classList.remove("drag"); });
    }
    canvas.addEventListener("keydown", (e) => { const d = { ArrowLeft: [-64, 0], ArrowRight: [64, 0], ArrowUp: [0, -64], ArrowDown: [0, 64] }[e.key]; if (d) { e.preventDefault(); retry(); move(...d); } });

    const row = make("div", "swatches"); row.setAttribute("role", "group"); row.setAttribute("aria-label", "Material");
    NAMES.forEach(([m, text], k) => {
      const b = button("", () => choose(m)), i = make("i"); b.dataset.m = m; b.setAttribute("aria-pressed", String(m === now));
      i.style.backgroundImage = `url("${MADE}swatches.jpg${V}")`; i.style.backgroundPosition = `${(100 * k) / 6}% 0`; b.append(i, make("span", "", text)); row.append(b);
    });
    const step = () => Math.round(w / 2), line = make("div", "controls"), go = (dx, dy) => { retry(); move(dx, dy); };
    say.setAttribute("aria-live", "polite");
    line.append(group("Move both pictures", button("Left", () => go(-step(), 0)), button("Right", () => go(step(), 0)), button("Up", () => go(0, -Math.round(step() / 2))), button("Down", () => go(0, Math.round(step() / 2)))), button("Back to the start", () => move(X0 - x, -y)), where, say);
    line.children[1].className = "btn small";

    function fit() {
      w = frames[1].clientWidth; h = frames[1].clientHeight; const s = sharp();
      for (const c of both) { c.width = Math.round(w * s); c.height = Math.round(h * s); }
      draw(); want();
    }
    frames.forEach((f, k) => f.querySelector("img").replaceWith(both[k])); box.querySelector(".lab").append(copy); box.append(row, line); fit(); works(box); words("pair", choose, box);
    new ResizeObserver(fit).observe(frames[1]);
  });

  /* ---------------------------------------------------------------- further away */
  near("far", async (box) => {
    const [tile, small, close, wide] = await Promise.all(["marble_photo.jpg", "far_photo_small.jpg", "far_close.jpg", "far_wide.jpg"].map((f) => picture(MADE + f)));
    const cells = [...box.querySelectorAll(".view")], range = make("input"), out = make("output"), label = make("label", "", "Distance"), line = make("div", "slide");
    const two = cells.map((c) => { const k = make("canvas"); k.setAttribute("role", "img"); k.setAttribute("aria-label", c.querySelector("img").alt); c.querySelector("img").replaceWith(k); return k; });
    range.type = "range"; range.min = 1; range.max = 6; range.step = 0.05; range.value = 6; range.id = "farRange"; label.htmlFor = "farRange";
    function draw() {
      const z = Number(range.value), s = sharp(); out.textContent = z.toFixed(1).replace(".0", "") + "\u00d7"; range.setAttribute("aria-valuetext", z.toFixed(1) + " times as far away as at the start");
      two.forEach((k, n) => {
        const w = cells[n].clientWidth, h = cells[n].clientHeight, g = k.getContext("2d");
        k.width = Math.round(w * s); k.height = Math.round(h * s); g.imageSmoothingQuality = "high";
        const im = n ? (z <= 2 ? close : wide) : z <= 2 ? tile : small, each = z <= 2 ? 1 : 3;     // the wide pictures have a third of the size
        g.setTransform((s * each) / z, 0, 0, (s * each) / z, k.width / 2, k.height / 2);
        if (n) g.drawImage(im, -im.width / 2, -im.height / 2);
        else { const reach = Math.ceil((w * z) / each / im.width / 2) + 1; for (let j = -reach; j <= reach; j++) for (let i = -reach; i <= reach; i++) g.drawImage(im, (i - 0.5) * im.width, (j - 0.5) * im.height); }
      });
    }
    range.addEventListener("input", draw); line.append(label, range, out); box.append(line); draw(); works(box);
    words("far", (z) => { range.value = z; draw(); }, box);
    new ResizeObserver(draw).observe(cells[0]);
  });

  /* ---------------------------------------------------------------- the broken face, calculated and learned */
  near("faces", async (box) => {
    const cells = [...box.children], names = cells.map((c) => c.querySelector(".lab").textContent), line = make("div", "controls");
    await Promise.all(cells.map((c) => c.querySelector("img").decode().catch(() => {})));
    const show = (k) => { cells.forEach((c, n) => { c.hidden = n !== k; }); seg.querySelectorAll("button").forEach((b, n) => b.setAttribute("aria-pressed", String(n === k))); };
    const seg = group("Where the broken face comes from", ...names.map((t, k) => button(t, () => show(k))));
    cells.forEach((c, k) => { c.querySelector(".lab").remove(); c.querySelector("img").onclick = () => show(1 - k); });
    line.append(seg); box.classList.add("one"); box.append(line); show(0); works(box);
  });

  /* ---------------------------------------------------------------- the 135 materials */
  near("all", async (box) => {
    const data = await fetch(MADE + "all.json" + V).then((r) => { if (!r.ok) throw new Error("all.json"); return r.json(); });
    const sheet = box.querySelector(".sheet"), big = box.querySelector(".large img"), name = box.querySelector(".large span"), n = data.names.length, across = data.across, down = Math.ceil(n / across);
    const grid = make("div", "grid135"), list = []; let on = data.names.indexOf(data.first);
    grid.setAttribute("role", "group"); grid.setAttribute("aria-label", "The 135 materials");
    const NAMES = { osb: "Strand board", t_concrete_wall_002: "Concrete wall 2", hessian_380: "Hessian", leather_white: "White leather", moon_02: "Moon ground", moon_dusted_02: "Dusty moon ground", desert_sand: "Sand", carved_layer_stack: "Carved stone" };
    const tidy = (s) => { const t = s.replace(/_0*(\d+)$/, " $1").replace(/_/g, " ").replace(/\bgrey\b/g, "gray"); return NAMES[s] || t[0].toUpperCase() + t.slice(1); };
    function show(k) { list[on].tabIndex = -1; list[on].removeAttribute("aria-current"); on = k; list[k].tabIndex = 0; list[k].setAttribute("aria-current", "true"); big.src = MADE + "all/" + data.names[k] + ".jpg" + V; big.alt = tidy(data.names[k]) + ", made by the network"; name.textContent = tidy(data.names[k]); }
    data.names.forEach((s, k) => {
      const b = button("", () => show(k), tidy(s)); b.tabIndex = k === on ? 0 : -1; b.title = tidy(s);
      b.style.backgroundImage = `url("${MADE}all.jpg${V}")`; b.style.backgroundSize = `${across * 100}% ${down * 100}%`; b.style.backgroundPosition = `${(100 * (k % across)) / (across - 1)}% ${(100 * Math.floor(k / across)) / (down - 1)}%`;
      list.push(b); grid.append(b);
    });
    grid.addEventListener("keydown", (e) => {
      const cols = getComputedStyle(grid).gridTemplateColumns.split(" ").length, d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key];
      if (!d) return; e.preventDefault(); const k = Math.max(0, Math.min(n - 1, on + d)); show(k); list[k].focus();
    });
    sheet.querySelector("img").replaceWith(grid); show(on); works(box); words("all", (s) => show(data.names.indexOf(s)), box);
  });

  /* ---------------------------------------------------------------- the network's cracks on those of the simulation */
  near("cracks", async (box) => {
    const im = box.querySelector("img"); await im.decode();
    const w = im.naturalWidth, h = 360, low = im.naturalHeight - h, canvas = make("canvas"), g = canvas.getContext("2d", { willReadFrequently: true }), line = make("div", "controls");
    canvas.width = w; canvas.height = h; canvas.hidden = true; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "The four simulated hits with the cracks of the network drawn over them in blue.");
    g.drawImage(im, 0, -low); const net = g.getImageData(0, 0, w, h).data;
    g.drawImage(im, 0, 0); const all = g.getImageData(0, 0, w, h), o = all.data, ink = [90, 170, 255];
    for (let i = 0; i < o.length; i += 4) {
      const t = Math.min(1, Math.max(0, (110 - Math.max(net[i], net[i + 1], net[i + 2])) / 60));       // how much of a drawn line lies here
      for (let k = 0; k < 3; k++) o[i + k] += (ink[k] - o[i + k]) * t;
    }
    g.putImageData(all, 0, 0);
    const show = (on) => { canvas.hidden = !on; im.hidden = on; seg.querySelectorAll("button").forEach((b, n) => b.setAttribute("aria-pressed", String(n === Number(on)))); };
    const seg = group("How the cracks are compared", button("Below each other", () => show(false)), button("On top of each other", () => show(true)));
    line.append(seg); box.append(canvas, line); show(false); works(box);
  });

  /* ---------------------------------------------------------------- a lamp over a set of maps */
  document.querySelectorAll("img[data-lit]").forEach((still) => near("lamp", async () => {
    const [color, normal] = await Promise.all(["diff", "nor"].map((k) => picture(HERE + "img/maps_" + still.dataset.lit + "_" + k + ".jpg")));
    const n = color.width, canvas = make("canvas"), g = canvas.getContext("2d", { willReadFrequently: true }); canvas.width = canvas.height = n;
    const read = (im) => { g.drawImage(im, 0, 0, n, n); return g.getImageData(0, 0, n, n).data; }, C = read(color), M = read(normal), N = new Float32Array(n * n * 3);
    for (let i = 0; i < n * n; i++) {                                                       // OpenGL normals: green points up, the picture's y down
      const a = M[i * 4] / 127.5 - 1, b = 1 - M[i * 4 + 1] / 127.5, c = M[i * 4 + 2] / 127.5 - 1, l = Math.hypot(a, b, c) || 1;
      N[i * 3] = a / l; N[i * 3 + 1] = b / l; N[i * 3 + 2] = c / l;
    }
    const out = g.createImageData(n, n), o = out.data; let lamp = [0.15, 0.15], asked = false;
    function draw() {                                                                       // the lamp hangs over one point, 0.3 of the width above it
      asked = false;
      const [u, v] = lamp, H = 0.3;
      for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
        const a = u - x / n, b = v - y / n, l = 1 / Math.sqrt(a * a + b * b + H * H), d = (N[i * 3] * a + N[i * 3 + 1] * b + N[i * 3 + 2] * H) * l, f = 0.2 + (d > 0 ? d : 0) * (0.35 + 1.15 * H * l);
        o[i * 4] = C[i * 4] * f; o[i * 4 + 1] = C[i * 4 + 1] * f; o[i * 4 + 2] = C[i * 4 + 2] * f; o[i * 4 + 3] = 255;
      }
      g.putImageData(out, 0, 0);
    }
    const put = (u, v) => { lamp = [Math.min(1, Math.max(0, u)), Math.min(1, Math.max(0, v))]; if (!asked) { asked = true; requestAnimationFrame(draw); } };
    const to = (e) => { const r = canvas.getBoundingClientRect(); put((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height); };
    canvas.className = "lamp"; canvas.tabIndex = 0; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", still.alt + ". The arrow keys move the light.");
    canvas.onpointermove = to; canvas.onpointerdown = to;
    canvas.onkeydown = (e) => { const d = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key]; if (d) { e.preventDefault(); put(lamp[0] + d[0], lamp[1] + d[1]); } };
    draw(); still.replaceWith(canvas);
    document.querySelectorAll('[data-js="lamp"]').forEach((e) => { e.hidden = false; });
  }, still));

  // A link to a section arrives before the figures above it have grown their buttons and pushed it down: stay with it until somebody scrolls.
  const target = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
  if (target) {
    const watch = new ResizeObserver(() => target.scrollIntoView({ behavior: "instant" })), end = () => watch.disconnect();
    watch.observe(document.body);
    for (const kind of ["wheel", "touchstart", "pointerdown", "keydown"]) addEventListener(kind, end, { once: true, passive: true });
    setTimeout(end, 6000);
  }
})();
