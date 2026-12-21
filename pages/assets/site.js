/* Infinite Texture Synthesis — project site scripts.
   NOTE: the generator below is a small fixed stand-in (hashed multi-scale noise + local filters).
   It demonstrates random access, halo + crop and seam behaviour. It is NOT the trained network. */
(function () {
  "use strict";

  /* ---------- hashed noise (integer hash, split 53-bit coordinates) ---------- */
  function mix(h) {
    h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b);
    h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35);
    h ^= h >>> 16; return h >>> 0;
  }
  function hash(x, y, seed, scale) {
    const xh = Math.floor(x / 4294967296), yh = Math.floor(y / 4294967296);
    const xl = x - xh * 4294967296, yl = y - yh * 4294967296;
    let h = mix(seed ^ Math.imul(scale, 0x9e3779b1));
    h = mix(h ^ xl); h = mix(h ^ Math.imul(xh, 0x27d4eb2f));
    h = mix(h ^ yl); h = mix(h ^ Math.imul(yh, 0x165667b1));
    return h / 4294967296;
  }

  /* lattice of noise at spacing S (a power of two), sampled with smooth interpolation */
  function lattice(S, x0, y0, x1, y1, seed) {
    const cx0 = Math.floor(x0 / S), cy0 = Math.floor(y0 / S);
    const n = Math.floor(x1 / S) + 2 - cx0, m = Math.floor(y1 / S) + 2 - cy0;
    const d = new Float32Array(n * m);
    for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) d[j * n + i] = hash(cx0 + i, cy0 + j, seed, S);
    return { S, cx0, cy0, n, d };
  }
  function sample(L, x, y) {
    const fx = x / L.S, fy = y / L.S;
    const cx = Math.floor(fx), cy = Math.floor(fy);
    let tx = fx - cx, ty = fy - cy;
    tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty);
    const i = cx - L.cx0, j = cy - L.cy0, n = L.n, d = L.d;
    const a = d[j * n + i], b = d[j * n + i + 1], c = d[(j + 1) * n + i], e = d[(j + 1) * n + i + 1];
    return (a + (b - a) * tx) * (1 - ty) + (c + (e - c) * tx) * ty;
  }

  const PAL = [[26, 20, 16], [78, 54, 36], [150, 104, 62], [214, 178, 128], [240, 226, 196]];
  function palette(v, out, o) {
    v = v < 0 ? 0 : v > 1 ? 1 : v;
    const f = v * 4, k = Math.min(3, Math.floor(f)), t = f - k, a = PAL[k], b = PAL[k + 1];
    out[o] = a[0] + (b[0] - a[0]) * t; out[o + 1] = a[1] + (b[1] - a[1]) * t; out[o + 2] = a[2] + (b[2] - a[2]) * t; out[o + 3] = 255;
  }

  /* Generate region [x0,x0+w) x [y0,y0+h): hash noise for region + halo, filter, crop. */
  function genRegion(x0, y0, w, h, seed) {
    const x1 = x0 + w, y1 = y0 + h;
    const L128 = lattice(128, x0, y0, x1, y1, seed);
    const L32 = lattice(32, x0, y0, x1, y1, seed);
    const L8 = lattice(8, x0, y0, x1, y1, seed);
    const fw = w + 2, fine = new Float32Array(fw * (h + 2));
    for (let j = 0; j < h + 2; j++) for (let i = 0; i < fw; i++) fine[j * fw + i] = hash(x0 - 1 + i, y0 - 1 + j, seed, 1);
    const out = new Uint8ClampedArray(w * h * 4);
    for (let j = 0; j < h; j++) {
      for (let i = 0; i < w; i++) {
        const x = x0 + i, y = y0 + j;
        let fb = 0;
        for (let dj = 0; dj < 3; dj++) for (let di = 0; di < 3; di++) fb += fine[(j + dj) * fw + i + di];
        fb /= 9;
        let v = 0.42 * sample(L128, x, y) + 0.3 * sample(L32, x, y) + 0.18 * sample(L8, x, y) + 0.1 * fb;
        v = (v - 0.5) * 3.4 + 0.5;
        palette(v, out, (j * w + i) * 4);
      }
    }
    return out;
  }
  const CH = 64; // chunk size in the demo

  function fmt(n) { return Math.round(n).toLocaleString("en-US"); }

  /* ---------- hero: slow drift over a far-away region ---------- */
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const hero = document.getElementById("heroCanvas");
  if (hero) {
    const W = 360, H = 200, ctx = hero.getContext("2d");
    hero.width = W; hero.height = H;
    const ticker = document.getElementById("ticker");
    let x = 1000000, shown = null;
    const draw = () => {
      if (Math.floor(x) === shown) return;                 // the picture only changes with a whole pixel
      shown = Math.floor(x);
      const img = new ImageData(genRegion(shown, 4096, W, H, 7), W, H);
      ctx.putImageData(img, 0, 0);
      if (ticker) ticker.textContent = "x = " + fmt(x) + "  ·  y = 4,096  ·  seed 7";
    };
    draw();
    if (!reduce) {
      let last = 0, onScreen = true;                       // nothing is generated while the strip is scrolled away
      new IntersectionObserver((en) => { onScreen = en[0].isIntersecting; }).observe(hero);
      const loop = (now) => {
        if (document.hidden || !onScreen || now - last < 50) return requestAnimationFrame(loop);
        x += Math.min(100, now - (last || now)) * 0.012; last = now; draw(); requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
  }

  /* ---------- concept demo ---------- */
  const cv = document.getElementById("demoCanvas");
  if (cv) {
    const W = 640, H = 360, ctx = cv.getContext("2d");
    cv.width = W; cv.height = H;
    const S = { mode: "infinite", x: 0, y: 0, seed: 7, grid: true };
    const $ = (id) => document.getElementById(id);
    let anim = 0;

    function whole(x, y) { return genRegion(x, y, W, H, S.seed); }
    function chunked(x, y, order) {
      const out = new Uint8ClampedArray(W * H * 4);
      const gx0 = Math.floor(x / CH), gy0 = Math.floor(y / CH);
      const gx1 = Math.floor((x + W - 1) / CH), gy1 = Math.floor((y + H - 1) / CH);
      const cells = [];
      for (let gy = gy0; gy <= gy1; gy++) for (let gx = gx0; gx <= gx1; gx++) cells.push([gx, gy]);
      if (order) order(cells);
      const paint = (c) => {
        const cx = c[0] * CH, cy = c[1] * CH;
        const px = genRegion(cx, cy, CH, CH, S.seed);
        for (let j = 0; j < CH; j++) {
          const yy = cy + j - y; if (yy < 0 || yy >= H) continue;
          for (let i = 0; i < CH; i++) {
            const xx = cx + i - x; if (xx < 0 || xx >= W) continue;
            const s = (j * CH + i) * 4, d = (yy * W + xx) * 4;
            out[d] = px[s]; out[d + 1] = px[s + 1]; out[d + 2] = px[s + 2]; out[d + 3] = 255;
          }
        }
      };
      return { out, cells, paint };
    }
    function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } }

    let tile = null;
    function tiled(x, y) {
      if (!tile) tile = genRegion(0, 0, 128, 128, S.seed);
      const out = new Uint8ClampedArray(W * H * 4);
      for (let j = 0; j < H; j++) {
        const ty = (((y + j) % 128) + 128) % 128;
        for (let i = 0; i < W; i++) {
          const tx = (((x + i) % 128) + 128) % 128, s = (ty * 128 + tx) * 4, d = (j * W + i) * 4;
          out[d] = tile[s]; out[d + 1] = tile[s + 1]; out[d + 2] = tile[s + 2]; out[d + 3] = 255;
        }
      }
      return out;
    }

    function overlay() {
      if (S.mode === "chunked" && S.grid) {
        ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.lineWidth = 1; ctx.beginPath();
        for (let gx = Math.ceil(S.x / CH) * CH; gx < S.x + W; gx += CH) { const px = gx - S.x + .5; ctx.moveTo(px, 0); ctx.lineTo(px, H); }
        for (let gy = Math.ceil(S.y / CH) * CH; gy < S.y + H; gy += CH) { const py = gy - S.y + .5; ctx.moveTo(0, py); ctx.lineTo(W, py); }
        ctx.stroke();
      }
      if (S.mode === "tiled" && S.grid) {
        ctx.strokeStyle = "rgba(226,166,90,.7)"; ctx.lineWidth = 1; ctx.beginPath();
        const ox = (((-S.x) % 128) + 128) % 128, oy = (((-S.y) % 128) + 128) % 128;
        for (let px = ox; px < W; px += 128) { ctx.moveTo(px + .5, 0); ctx.lineTo(px + .5, H); }
        for (let py = oy; py < H; py += 128) { ctx.moveTo(0, py + .5); ctx.lineTo(W, py + .5); }
        ctx.stroke();
      }
    }

    function labels() {
      $("rdX").textContent = fmt(S.x); $("rdY").textContent = fmt(S.y);
    }

    function timed(fn) { const t = performance.now(); fn(); $("rdTime").textContent = (performance.now() - t).toFixed(1) + " ms"; }

    function render(animate) {
      cancelAnimationFrame(anim);
      labels();
      if (S.mode === "infinite") {
        timed(() => ctx.putImageData(new ImageData(whole(S.x, S.y), W, H), 0, 0));
        overlay();
      } else if (S.mode === "tiled") {
        timed(() => ctx.putImageData(new ImageData(tiled(S.x, S.y), W, H), 0, 0));
        overlay();
      } else if (animate) {
        // chunks arrive one at a time in random order, each generated on its own
        const cells = chunked(S.x, S.y, shuffle).cells;
        ctx.fillStyle = "#0e1110"; ctx.fillRect(0, 0, W, H);
        let k = 0, spent = 0;
        const step = () => {
          const s0 = performance.now();
          for (let n = 0; n < 3 && k < cells.length; n++, k++) {
            const cc = cells[k];
            const px = genRegion(cc[0] * CH, cc[1] * CH, CH, CH, S.seed);
            ctx.putImageData(new ImageData(px, CH, CH), cc[0] * CH - S.x, cc[1] * CH - S.y); // canvas clips the edges
          }
          spent += performance.now() - s0;
          if (k < cells.length) anim = requestAnimationFrame(step);
          else { overlay(); $("rdTime").textContent = spent.toFixed(1) + " ms"; }
        };
        step();
      } else {
        timed(() => { const c = chunked(S.x, S.y, shuffle); c.cells.forEach(c.paint); ctx.putImageData(new ImageData(c.out, W, H), 0, 0); });
        overlay();
      }
      clearTimeout(S.testTimer);
      S.testTimer = setTimeout(seamTest, 250);
    }

    function seamTest() {
      const a = whole(S.x, S.y);
      const c = chunked(S.x, S.y, shuffle); c.cells.forEach(c.paint);
      let diff = 0;
      for (let i = 0; i < a.length; i += 4) if (a[i] !== c.out[i] || a[i + 1] !== c.out[i + 1] || a[i + 2] !== c.out[i + 2]) diff++;
      const el = $("rdSeam");
      el.textContent = fmt(diff) + " of " + fmt(W * H) + " px differ";
      el.className = "v " + (diff === 0 ? "ok" : "");
    }

    // modes
    document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => {
      S.mode = b.dataset.mode;
      document.querySelectorAll("[data-mode]").forEach((o) => o.setAttribute("aria-pressed", o === b));
      render(S.mode === "chunked");
    }));
    // offsets
    document.querySelectorAll("[data-jump]").forEach((b) => b.addEventListener("click", () => {
      const [x, y] = b.dataset.jump.split(",").map(Number); S.x = x; S.y = y; render(false);
    }));
    $("gridToggle").addEventListener("change", (e) => { S.grid = e.target.checked; render(false); });
    $("replay").addEventListener("click", () => { S.mode = "chunked"; document.querySelectorAll("[data-mode]").forEach((o) => o.setAttribute("aria-pressed", o.dataset.mode === "chunked")); render(true); });
    $("reseed").addEventListener("click", () => { S.seed = (S.seed * 2654435761 + 12345) >>> 0; tile = null; render(false); });

    // drag to pan
    let drag = null, pending = false;
    cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, sx: S.x, sy: S.y }; cv.setPointerCapture(e.pointerId); cv.classList.add("drag"); });
    cv.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const k = W / cv.getBoundingClientRect().width;
      S.x = Math.round(drag.sx - (e.clientX - drag.x) * k); S.y = Math.round(drag.sy - (e.clientY - drag.y) * k);
      if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; render(false); }); }
    });
    const end = () => { drag = null; cv.classList.remove("drag"); };
    cv.addEventListener("pointerup", end); cv.addEventListener("pointercancel", end);
    cv.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-32, 0], ArrowRight: [32, 0], ArrowUp: [0, -32], ArrowDown: [0, 32] }[e.key];
      if (d) { e.preventDefault(); S.x += d[0]; S.y += d[1]; render(false); }
    });
    render(false);
  }

  /* ---------- material gallery & relighting (exemplar maps, not generated output) ---------- */
  const gcv = document.getElementById("galCanvas");
  if (gcv) {
    const MATS = [
      ["soil", "Soil"], ["marble", "Marble cliff"], ["osb", "OSB"], ["pine", "Coated pine"],
      ["trail", "Rocky trail"], ["dark_rock", "Dark rock"], ["desert_sand", "Desert sand"], ["carved_layer_stack", "Carved layer stack"],
    ];
    const N = 512, ctx = gcv.getContext("2d", { willReadFrequently: true });
    gcv.width = N; gcv.height = N;
    const st = { mat: "soil", view: "lit", lx: 0.35, ly: -0.45, auto: true };
    const cache = {};
    const load = (src) => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
    const px = (img) => { const c = document.createElement("canvas"); c.width = c.height = N; const x = c.getContext("2d"); x.drawImage(img, 0, 0, N, N); return x.getImageData(0, 0, N, N).data; };

    async function getMat(m) {
      if (cache[m]) return cache[m];
      const [d, h, n] = await Promise.all(["diff", "disp", "nor"].map((k) => load("assets/materials/" + m + "_" + k + ".jpg")));
      const diff = px(d), disp = px(h), nor = px(n);
      // auto-level displacement (the source heights occupy a narrow part of the range)
      const hist = new Uint32Array(256); for (let i = 0; i < N * N; i++) hist[disp[i * 4]]++;
      let lo = 0, hi = 255, acc = 0; const tot = N * N;
      for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc > tot * 0.01) { lo = i; break; } }
      acc = 0; for (let i = 255; i >= 0; i--) { acc += hist[i]; if (acc > tot * 0.01) { hi = i; break; } }
      const hv = new Uint8ClampedArray(N * N * 4);
      for (let i = 0; i < N * N; i++) { const v = (disp[i * 4] - lo) / Math.max(1, hi - lo) * 255; hv[i * 4] = hv[i * 4 + 1] = hv[i * 4 + 2] = v; hv[i * 4 + 3] = 255; }
      // unit normals, once a material: the lit view reads them on every frame
      const unit = new Float32Array(N * N * 3);
      for (let i = 0; i < N * N; i++) {
        const nx = nor[i * 4] / 127.5 - 1, ny = nor[i * 4 + 1] / 127.5 - 1, nz = nor[i * 4 + 2] / 127.5 - 1;
        const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        unit[i * 3] = nx / nl; unit[i * 3 + 1] = ny / nl; unit[i * 3 + 2] = nz / nl;
      }
      return (cache[m] = { diff, disp: hv, nor, unit });
    }

    let cur = null, queued = false;
    const out = ctx.createImageData(N, N), o = out.data;   // one buffer: every view fills all of it
    function draw() {
      queued = false; if (!cur) return;
      if (st.view === "diff") o.set(cur.diff);
      else if (st.view === "disp") o.set(cur.disp);
      else if (st.view === "nor") o.set(cur.nor);
      else {
        let lx = st.lx, ly = st.ly; const lz = 0.55, inv = 1 / Math.hypot(lx, ly, lz); lx *= inv; ly *= inv; const lzn = lz * inv;
        const D = cur.diff, U = cur.unit;
        for (let i = 0; i < N * N; i++) {
          const k = i * 4, u = i * 3;
          // OpenGL convention: +Y points up, image y grows downward, so flip light y
          let s = U[u] * lx - U[u + 1] * ly + U[u + 2] * lzn; s = s < 0 ? 0 : s;
          const f = 0.18 + 1.05 * s;
          o[k] = D[k] * f; o[k + 1] = D[k + 1] * f; o[k + 2] = D[k + 2] * f; o[k + 3] = 255;
        }
      }
      ctx.putImageData(out, 0, 0);
    }
    const sched = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };
    async function setMat(m) {
      st.mat = m;
      document.querySelectorAll(".thumb").forEach((t) => t.setAttribute("aria-pressed", t.dataset.m === m));
      const mat = await getMat(m);
      if (st.mat !== m) return;                            // another material was picked while this one loaded
      cur = mat; sched();
      const name = MATS.find((x) => x[0] === m)[1]; document.getElementById("galName").textContent = name;
    }
    const tw = document.getElementById("thumbs");
    MATS.forEach(([id, name]) => {
      const b = document.createElement("button"); b.className = "thumb"; b.dataset.m = id; b.title = name; b.setAttribute("aria-label", name); b.setAttribute("aria-pressed", id === "soil");
      const im = new Image(); im.src = "assets/materials/" + id + "_diff.jpg"; im.alt = ""; im.loading = "lazy"; b.appendChild(im);
      b.addEventListener("click", () => setMat(id)); tw.appendChild(b);
    });
    document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => {
      st.view = b.dataset.view; document.querySelectorAll("[data-view]").forEach((o) => o.setAttribute("aria-pressed", o === b)); sched();
      document.getElementById("lightHint").style.visibility = st.view === "lit" ? "visible" : "hidden";
    }));
    const move = (e) => {
      const r = gcv.getBoundingClientRect();
      st.lx = ((e.clientX - r.left) / r.width - 0.5) * 2; st.ly = ((e.clientY - r.top) / r.height - 0.5) * 2; st.auto = false; sched();
    };
    gcv.addEventListener("pointermove", move); gcv.addEventListener("pointerdown", move);
    if (!reduce) {
      let a = 0, onScreen = true;
      new IntersectionObserver((en) => { onScreen = en[0].isIntersecting; }).observe(gcv);
      const spin = () => { if (st.auto && st.view === "lit" && onScreen && !document.hidden) { a += 0.02; st.lx = Math.cos(a) * 0.8; st.ly = Math.sin(a) * 0.8; sched(); } requestAnimationFrame(spin); };
      spin();
    }
    setMat("soil");
  }
})();
