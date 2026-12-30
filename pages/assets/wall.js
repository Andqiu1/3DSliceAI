/* The brick wall on the first page: click it and it breaks there.
 *
 * What comes off is decided as in the game (VillageBreak.cpp: Structure::features and Structure::strike): the network in
 * wall-net.js reads 64 x 64 cells of 4 cm around the blow and says which borders between cells crack; what the cracks cut off
 * from the rest is loose; bricks go mostly whole and some snap.  How the bricks then fall is a few lines of our own here, in
 * two dimensions; in the game that is Unreal's physics.
 *
 * The other switch position shows a wall that was cut into pieces beforehand.  No network is asked there: the piece that is
 * hit comes off, and a heavy blow takes its nearest neighbor along.
 *
 * WallModel has no page in it, so that tests/test_wall_web.py can run it in node. */
(function (root) {
  "use strict";
  const PATCH = 64, HAMMER = { light: 0.85, heavy: 1.9 };     // the two blows of the game's hammer

  function hash(a, b, c) {
    let h = Math.imul(a | 0, 0x9E3779B1) ^ Math.imul(b | 0, 0x85EBCA77) ^ Math.imul(c | 0, 0xC2B2AE3D);
    h = Math.imul(h ^ (h >>> 15), 0x2C1B3C6D); h = Math.imul(h ^ (h >>> 12), 0x297A2D39);
    return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
  }
  function noise(seed, x, y) {                                  // smooth, between -1 and 1
    const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, s = u * u * (3 - 2 * u), t = v * v * (3 - 2 * v);
    const at = (a, b) => 2 * hash(seed, i + a, j + b) - 1;
    return (at(0, 0) * (1 - s) + at(1, 0) * s) * (1 - t) + (at(0, 1) * (1 - s) + at(1, 1) * s) * t;
  }

  class WallModel {
    constructor(data) {
      this.w = data.wide; this.h = data.high; this.cell = data.cell; this.brick = Int32Array.from(data.brick);
      this.cells = [];                                           // the cells of each brick
      this.brick.forEach((b, c) => (this.cells[b] = this.cells[b] || []).push(c));
      this.thick = 11.5;                                         // cm
      this.reset();
    }
    reset() { const n = this.w * this.h; this.solid = new Uint8Array(n).fill(1); this.right = new Uint8Array(n); this.below = new Uint8Array(n); this.blows = 0; }
    has(i, j) { return i >= 0 && j >= 0 && i < this.w && j < this.h && this.solid[j * this.w + i] === 1; }

    /* How strong the bond is between a cell and the one right of it (or below it): Slab::strength, for old brick. */
    strength(i, j, down) {
      const u = (i + (down ? 0.5 : 1)) * this.cell, v = (j + (down ? 1 : 0.5)) * this.cell, c = j * this.w + i, d = down ? c + this.w : c + 1;
      let k = Math.exp(0.12 * 1.6 * (0.7 * noise(1, u / 40, v / 40) + 0.8 * noise(2, u / 9, v / 9)));
      if (this.brick[c] !== this.brick[d]) k *= 0.22 * Math.exp(0.25 * noise(3, u / 16, v / 16));
      return (down ? this.below : this.right)[c] ? 0.15 * k : k;
    }

    /* What the network reads.  x and y: the blow, in cells. */
    features(x, y, power) {
      const P = PATCH, A = P * P, out = new Float32Array(7 * A), i0 = Math.round(x) - P / 2, j0 = Math.round(y) - P / 2;
      const thick = this.thick / 2, spread = 0.4 * thick + 1.5 * Math.min(power, 2.5), f = 2.2 * 2.2 + spread * spread;
      const mu = 2 * (x - i0), mv = 2 * (y - j0);
      for (let r = 0; r < P; r++) for (let c = 0; c < P; c++) {
        const i = i0 + c, j = j0 + r, o = r * P + c;
        out[6 * A + o] = Math.log2(thick / 5);
        if (!this.has(i, j)) continue;
        if (c + 1 < P && this.has(i + 1, j)) out[o] = 0.5 * Math.log(Math.max(1e-3, this.strength(i, j, false)));
        if (r + 1 < P && this.has(i, j + 1)) out[A + o] = 0.5 * Math.log(Math.max(1e-3, this.strength(i, j, true)));
        out[2 * A + o] = 1;
        // The ground holds the wall, and at its two ends and at the rim of what the network sees the wall goes on.
        const goesOn = i === 0 || i === this.w - 1 || (c === 0 && this.has(i - 1, j)) || (c === P - 1 && this.has(i + 1, j)) || (r === 0 && this.has(i, j - 1)) || (r === P - 1 && this.has(i, j + 1));
        out[3 * A + o] = j >= this.h - 3 || goesOn ? 1 : 0;
        let p = 0;
        for (let k = 0; k < 4; k++) { const a = 2 * c + (k & 1) + 0.5 - mu, b = 2 * r + (k >> 1) + 0.5 - mv; p += 0.25 * Math.exp(-0.5 * (a * a + b * b) / f); }
        p *= power;
        out[4 * A + o] = Math.log1p(4 * p);
        out[5 * A + o] = Math.min(3, p / 2);
      }
      return { input: out, i0, j0 };
    }

    /* Takes the network's answer and returns the pieces that come loose, each a list of cells. */
    apply(x, y, power, seen, answer) {
      const P = PATCH, A = P * P, W = this.w, H = this.h, { input, i0, j0 } = seen, salt = ++this.blows;
      const cutR = new Uint8Array(W * H), cutD = new Uint8Array(W * H), reach = new Uint8Array(W * H), todo = [];
      for (let r = 0; r < P; r++) for (let c = 0; c < P; c++) {
        const i = i0 + c, j = j0 + r, o = r * P + c, d = j * W + i;
        if (!this.has(i, j)) continue;
        if (c + 1 < P && this.has(i + 1, j) && answer[o] > 0) cutR[d] = 1;                      // a chance above one half
        if (r + 1 < P && this.has(i, j + 1) && answer[A + o] > 0) cutD[d] = 1;
        if (input[3 * A + o] > 0.5) { reach[d] = 1; todo.push(d); }
      }
      const isR = (d) => cutR[d] || this.right[d], isD = (d) => cutD[d] || this.below[d];
      const inside = (i, j) => i >= i0 && j >= j0 && i < i0 + P && j < j0 + P && this.has(i, j);
      while (todo.length) {
        const d = todo.pop(), i = d % W, j = (d / W) | 0;
        if (inside(i + 1, j) && !reach[d + 1] && !isR(d)) { reach[d + 1] = 1; todo.push(d + 1); }
        if (inside(i - 1, j) && !reach[d - 1] && !isR(d - 1)) { reach[d - 1] = 1; todo.push(d - 1); }
        if (inside(i, j + 1) && !reach[d + W] && !isD(d)) { reach[d + W] = 1; todo.push(d + W); }
        if (inside(i, j - 1) && !reach[d - W] && !isD(d - W)) { reach[d - W] = 1; todo.push(d - W); }
      }
      const off = new Uint8Array(W * H); let any = false;
      for (let j = Math.max(0, j0); j < Math.min(H, j0 + P); j++) for (let i = Math.max(0, i0); i < Math.min(W, i0 + P); i++) { const d = j * W + i; if (this.solid[d] && !reach[d]) { off[d] = 1; any = true; } }

      const struck = this.has(Math.floor(x), Math.floor(y)) ? this.brick[Math.floor(y) * W + Math.floor(x)] : -1;
      if (any) this.byBrick(off, struck, power, salt);
      const pieces = this.lumps(off, 0.30, salt);

      for (let d = 0; d < W * H; d++) {                          // the cracks stay in what still stands
        if (off[d]) { this.solid[d] = 0; continue; }
        if (cutR[d] && !off[d + 1]) this.right[d] = 1;
        if (cutD[d] && !off[d + W]) this.below[d] = 1;
      }
      const late = this.unheld();
      return { pieces, late: this.lumps(late, 0.55, salt + 1000) };
    }

    /* A brick goes when most of it is loose; some snap in two, and what hangs on by a corner comes along. */
    byBrick(off, struck, power, salt) {
      const W = this.w, through = Math.min(0.72, 0.42 + 0.12 * power), snap = [];
      const loose = (d) => off[d] === 1;
      const beside = (d) => (d % W > 0 && loose(d - 1)) || (d % W < W - 1 && loose(d + 1));
      const alive = this.cells.map((q) => q.filter((d) => this.solid[d]));
      alive.forEach((q, b) => {
        if (!q.length) return;
        const n = q.filter(loose).length, whole = hash(salt, 12, b) > through;
        if (!whole && b !== struck) { if (n || (q.some(beside) && hash(salt, 14, b) < 0.5)) snap.push(b); }
        else if (n) { const go = n / q.length > 0.42 || b === struck; for (const d of q) off[d] = go ? 1 : 0; }
      });
      for (const b of snap) {
        const q = alive[b]; let a0 = W, a1 = 0;
        for (const d of q) { a0 = Math.min(a0, d % W); a1 = Math.max(a1, d % W); }
        if (a1 === a0) { for (const d of q) off[d] = 1; continue; }
        const cut = a0 + Math.max(1, Math.min(a1 - a0, Math.round((a1 - a0 + 1) * (0.3 + 0.4 * hash(salt, 72, b)))));
        let left = 0, right = 0;
        for (const d of q) if (loose(d) || beside(d)) (d % W < cut) ? left++ : right++;
        const go = left !== right ? left > right : hash(salt, 73, b) < 0.5;
        const put = q.map((d) => ((d % W < cut) === go ? 1 : 0));
        q.forEach((d, k) => { off[d] = put[k]; });
      }
      for (let round = 0; round < 2; round++) for (const q of alive) {
        if (!q.length || q.every(loose)) continue;
        let open = 0, held = 0; const b = this.brick[q[0]];
        for (const d of q) {
          if (loose(d)) continue;
          const i = d % W, j = (d / W) | 0;
          for (const [a, c] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
            if (a < 0 || a >= W || c >= this.h) { held++; continue; }
            const e = c * W + a;
            if (c < 0 || !this.solid[e] || loose(e)) open++; else if (this.brick[e] !== b) held++;
          }
        }
        if (open && held < 0.38 * (open + held)) for (const d of q) off[d] = 1;
      }
    }

    /* Bricks that hang over too far.  A brick is carried by those under it; the mortar holds a few in a row beside or below. */
    unheld() {
      const W = this.w, H = this.h, n = this.cells.length, cost = new Float64Array(n).fill(1e9), out = new Uint8Array(W * H), todo = [];
      const next = Array.from({ length: n }, () => new Map());
      const join = (a, b, c) => { const m = next[a]; if (!m.has(b) || m.get(b) > c) m.set(b, c); };
      const under = Array.from({ length: n }, () => new Map());
      for (let d = 0; d < W * H; d++) {
        if (!this.solid[d]) continue;
        const i = d % W, j = (d / W) | 0, b = this.brick[d];
        if (i === 0 || i === W - 1 || j === H - 1) { if (cost[b] > 0) { cost[b] = 0; todo.push(b); } }
        if (i + 1 < W && this.solid[d + 1] && this.brick[d + 1] !== b) { const c = this.right[d] ? 2.2 : 1; join(b, this.brick[d + 1], c); join(this.brick[d + 1], b, c); }
        if (j + 1 < H && this.solid[d + W] && this.brick[d + W] !== b) { const e = this.brick[d + W]; under[b].set(e, (under[b].get(e) || 0) + 1); join(b, e, this.below[d] ? 3 : 1.6); }
      }
      under.forEach((m, b) => { const all = this.cells[b].filter((d) => this.solid[d]).length / 2; m.forEach((k, e) => join(e, b, k >= 0.6 * all ? 0 : k >= 0.3 * all ? 0.45 : 1.2)); });
      while (todo.length) {                                      // few bricks: no need for a heap
        let k = 0; for (let q = 1; q < todo.length; q++) if (cost[todo[q]] < cost[todo[k]]) k = q;
        const b = todo.splice(k, 1)[0];
        next[b].forEach((c, e) => { if (cost[b] + c < cost[e]) { cost[e] = cost[b] + c; todo.push(e); } });
      }
      for (let d = 0; d < W * H; d++) if (this.solid[d] && cost[this.brick[d]] > 3.6) { out[d] = 1; this.solid[d] = 0; }
      return out;
    }

    /* The loose cells as pieces: bricks, some of them still stuck to a neighbor. */
    lumps(off, stick, salt) {
      const W = this.w, up = new Map(), find = (a) => { while (up.get(a) !== a) a = up.get(a); return a; };
      for (let d = 0; d < off.length; d++) if (off[d]) up.set(this.brick[d], this.brick[d]);
      const size = new Map(); up.forEach((_, b) => size.set(b, 1));
      const glue = (a, b) => { const x = find(a), y = find(b); if (x !== y && size.get(x) + size.get(y) <= 4 && hash(salt, Math.min(a, b), Math.max(a, b)) < stick) { up.set(x, y); size.set(y, size.get(x) + size.get(y)); } };
      for (let d = 0; d < off.length; d++) {
        if (!off[d]) continue;
        if (d % W < W - 1 && off[d + 1] && this.brick[d + 1] !== this.brick[d]) glue(this.brick[d], this.brick[d + 1]);
        if (d + W < off.length && off[d + W] && this.brick[d + W] !== this.brick[d]) glue(this.brick[d], this.brick[d + W]);
      }
      const out = new Map();
      for (let d = 0; d < off.length; d++) if (off[d]) { const g = find(this.brick[d]); if (!out.has(g)) out.set(g, []); out.get(g).push(d); }
      return [...out.values()];
    }
  }
  root.WallModel = WallModel; root.WallModel.HAMMER = HAMMER; root.WallModel.hash = hash;
})(typeof self !== "undefined" ? self : globalThis);
/* Draws the wall of wall.js on the page and lets a reader hit it. */
(function () {
  "use strict";
  if (typeof document === "undefined") return;
  const box = document.getElementById("wall");
  if (!box || !window.WallModel || !window.Worker || !window.fetch) return;              // the still picture stays
  const HERE = document.currentScript.src.replace(/[^/]*$/, "");
  const V = "?v=20261230a", C = 16, SKY = 22, GROUND = 128, EYE = 400, THICK = 11.5;       // 16 px a cell, 4 px a centimeter
  const hash = WallModel.hash, calm = matchMedia("(prefers-reduced-motion: reduce)");
  const token = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const make = (w, h) => { const c = document.createElement("canvas"); c.width = Math.max(1, Math.ceil(w)); c.height = Math.max(1, Math.ceil(h)); return c; };
  const picture = (src) => new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => no(new Error(src)); im.src = src; });

  let wall, art, ground, canvas, g, say, worker, W, H, view, front, base, floor, mode = "net", power = "heavy", ring = null, aim = null;
  let flying = [], heap, busy = false, frame = 0, last = 0, jobs = new Map(), job = 0, ready = null, cut = null, round = 0, later = null;

  /* The edge of a set of cells, as a path.  Along a joint it is straight; through a brick it is ragged, the same from both sides. */
  function ragged(p, cells, inSet, ox, oy) {
    const w = wall.w, B = wall.brick;
    const side = (x0, y0, x1, y1, d, e, salt) => {
      const inBrick = e >= 0 && B[d] === B[e];
      if (inBrick) for (const t of [0.25, 0.5, 0.75]) {
        const k = (hash(salt, Math.min(d, e), t * 4) - 0.5) * 9, x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t;
        p.lineTo(x + (y1 !== y0 ? k : 0) - ox, y + (x1 !== x0 ? k : 0) - oy);
      }
      p.lineTo(x1 - ox, y1 - oy);
    };
    for (const d of cells) {
      const i = d % w, j = (d / w) | 0, x = i * C, y = j * C, out = (e, ok) => (ok && !inSet(e) ? e : -1);
      p.moveTo(x - ox, y - oy);
      side(x, y, x + C, y, d, out(d - w, j > 0), 5);
      side(x + C, y, x + C, y + C, d, out(d + 1, i < w - 1), 6);
      side(x + C, y + C, x, y + C, d, out(d + w, j < wall.h - 1), 5);
      side(x, y + C, x, y, d, out(d - 1, i > 0), 6);
      p.closePath();
    }
  }
  const outline = (p, poly, ox, oy) => { poly.forEach((q, k) => (k ? p.lineTo(q[0] - ox, q[1] - oy) : p.moveTo(q[0] - ox, q[1] - oy))); p.closePath(); };

  /* One loose piece as a picture of its own, with some depth under it. */
  function sprite(draw, x0, y0, x1, y1) {
    const m = 8, w = x1 - x0 + 2 * m, h = y1 - y0 + 2 * m, face = make(w, h), f = face.getContext("2d"), p = new Path2D();
    draw(p, x0 - m, y0 - m);
    f.save(); f.clip(p, "nonzero"); f.drawImage(art, x0 - m, y0 - m, w, h, 0, 0, w, h); f.restore();
    const dark = make(w, h), k = dark.getContext("2d");
    k.drawImage(face, 0, 0); k.globalCompositeOperation = "source-atop"; k.fillStyle = "rgba(20,14,10,.62)"; k.fillRect(0, 0, w, h);
    const all = make(w + 8, h + 12), a = all.getContext("2d");
    for (let q = 10; q > 0; q -= 2) a.drawImage(dark, q * 0.5, q);
    a.drawImage(face, 0, 0);
    return { pic: all, x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0, ax: w / 2, ay: h / 2 };
  }
  function fromCells(cells) {
    let a = 1e9, b = 1e9, c = -1, d = -1; const set = new Set(cells);
    for (const q of cells) { const i = q % wall.w, j = (q / wall.w) | 0; a = Math.min(a, i); b = Math.min(b, j); c = Math.max(c, i + 1); d = Math.max(d, j + 1); }
    return sprite((p, ox, oy) => ragged(p, cells, (e) => set.has(e), ox, oy), a * C, b * C, c * C, d * C);
  }

  /* The picture of what still stands: the front with its holes, and behind it the thickness of the wall. */
  function erase(path) { const f = front.getContext("2d"); f.save(); f.globalCompositeOperation = "destination-out"; f.fill(path); if (mode === "cut") { f.lineWidth = 3; f.stroke(path); } f.restore(); }
  function crack() {
    const f = front.getContext("2d"), w = wall.w; f.save(); f.globalCompositeOperation = "source-atop"; f.strokeStyle = "rgba(12,8,6,.8)"; f.lineWidth = 2.2; f.beginPath();
    for (let d = 0; d < wall.solid.length; d++) {
      if (!wall.solid[d]) continue; const x = (d % w) * C, y = ((d / w) | 0) * C, k = (s) => (hash(s, d, 9) - 0.5) * 5;
      if (wall.right[d] && wall.solid[d + 1]) { f.moveTo(x + C, y); f.lineTo(x + C + k(1), y + C / 2); f.lineTo(x + C, y + C); }
      if (wall.below[d] && wall.solid[d + w]) { f.moveTo(x, y + C); f.lineTo(x + C / 2, y + C + k(2)); f.lineTo(x + C, y + C); }
    }
    f.stroke(); f.restore();
  }
  /* The pieces are cut out one by one along ragged lines, and between two of them a sliver can stay: the whole hole is cut out once more. */
  function clear() { const gone = [], p = new Path2D(); wall.solid.forEach((v, d) => { if (!v) gone.push(d); }); if (gone.length) { ragged(p, gone, (e) => !wall.solid[e], 0, 0); erase(p); } }
  function stand() {
    if (mode === "net") clear();
    const b = base.getContext("2d"), dark = make(W, H), k = dark.getContext("2d");
    k.drawImage(front, 0, 0); k.globalCompositeOperation = "source-atop"; k.fillStyle = "rgba(24,17,12,.66)"; k.fillRect(0, 0, W, H);
    b.clearRect(0, 0, W, H);
    const cx = view.x + view.w / 2, cy = H * 0.45;
    for (let q = 12; q > 0; q--) { const s = EYE / (EYE + (THICK * q) / 12); b.setTransform(s, 0, 0, s, cx * (1 - s), cy * (1 - s)); b.drawImage(dark, 0, 0); }
    b.setTransform(1, 0, 0, 1, 0, 0); b.drawImage(front, 0, 0);
  }

  function paint() {
    const s = canvas.width / view.w;
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, canvas.width, canvas.height);
    g.setTransform(s, 0, 0, s, -view.x * s, SKY * s);
    g.drawImage(ground, 0, H - 20, W, GROUND + 20);
    const shade = g.createLinearGradient(0, H - 4, 0, H + 44); shade.addColorStop(0, "rgba(10,8,6,.62)"); shade.addColorStop(1, "rgba(10,8,6,0)");
    g.fillStyle = shade; g.fillRect(view.x, H - 4, view.w, 48);
    g.drawImage(base, 0, 0); g.drawImage(floor, 0, -SKY);
    for (const p of flying) put(g, p, 1);
    if (ring) { g.lineWidth = 3 / s; g.strokeStyle = token("--on-stage"); g.beginPath(); g.arc(ring.x, ring.y, 26, 0, 7); g.stroke(); g.strokeStyle = token("--red"); g.beginPath(); g.arc(ring.x, ring.y, 26 - 3 / s, 0, 7); g.stroke(); }
    if (aim && document.activeElement === canvas) { g.lineWidth = 3 / s; g.strokeStyle = token("--on-stage"); g.beginPath(); g.moveTo(aim.x - 18, aim.y); g.lineTo(aim.x + 18, aim.y); g.moveTo(aim.x, aim.y - 18); g.lineTo(aim.x, aim.y + 18); g.stroke(); }
  }
  function put(c, p, z) { c.save(); c.translate(p.x, p.y); c.rotate(p.a); const s = (p.s || 1) * z; c.scale(s, s); c.drawImage(p.pic, -p.ax, -p.ay); c.restore(); }

  /* Falling, in two dimensions.  A piece lies down on the ground or on what already lies there. */
  const bed = (p) => { let k = 0; for (let x = Math.max(0, ((p.x - p.w / 2) / C) | 0); x <= Math.min(heap.length - 1, ((p.x + p.w / 2) / C) | 0); x++) k = Math.max(k, heap[x]); return k; };
  function launch(p, x, y, force, delay) {
    const dx = p.x - x, dy = p.y - y, far = Math.hypot(dx, dy), kick = force * Math.exp(-far / 150), r = hash(job, p.x | 0, p.y | 0), q = hash(job + 7, p.y | 0, p.x | 0);
    p.vx = (dx / (far + 30)) * 260 * kick + (r - 0.5) * 90; p.vy = -60 * kick + (dy / (far + 30)) * 60 * kick; p.a = 0; p.va = (q - 0.5) * 7 * (0.4 + kick); p.s = 1;
    p.wait = delay + Math.min(0.16, far / 2600); p.deep = 26 + 74 * hash(job + 3, p.x | 0, p.y | 0); p.lie = (r - 0.5) * 0.5; flying.push(p);
  }
  function rest(p) {
    const k = bed(p); p.y = H + p.deep - k - p.h / 2;
    for (let x = Math.max(0, ((p.x - p.w / 2) / C) | 0); x <= Math.min(heap.length - 1, ((p.x + p.w / 2) / C) | 0); x++) heap[x] = Math.min(150, Math.max(heap[x], k + p.h * 0.34));
    const f = floor.getContext("2d"); f.save(); f.translate(0, SKY); f.globalAlpha = 0.34; f.filter = "blur(4px) brightness(0)"; put(f, { ...p, x: p.x + 5, y: p.y + 11 }, 1); f.restore();
    f.save(); f.translate(0, SKY); put(f, p, 1); f.restore();
  }
  function step(t) {
    const dt = Math.min(0.033, (t - last) / 1000 || 0.016); last = t;
    for (const p of flying) {
      if ((p.wait -= dt) > 0) continue;
      p.vy += 3300 * dt; p.x += p.vx * dt; p.y += p.vy * dt; p.a += p.va * dt; p.s = Math.min(1.05, p.s + 0.25 * dt);
      const lies = H + p.deep - bed(p) - p.h / 2;
      if (p.y < lies) continue;
      p.y = lies;
      if (p.vy > 420 && !p.hop) { p.hop = 1; p.vy *= -0.18; p.vx *= 0.5; p.va *= 0.5; continue; }
      p.a = Math.round(p.a / Math.PI) * Math.PI + p.lie; p.done = true; rest(p);
    }
    flying = flying.filter((p) => !p.done); paint();
    frame = flying.length ? requestAnimationFrame(step) : 0;
  }
  function run() {
    if (calm.matches) { while (flying.length) { const p = flying.shift(); p.x += p.vx * 0.3; p.a = p.lie; rest(p); } paint(); return; }
    if (!frame) { last = performance.now(); frame = requestAnimationFrame(step); }
  }

  /* Pieces cut beforehand: the nearest of some fixed points, as games often do it. */
  function precut() {
    const nx = 9, ny = 5, pts = [], all = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) pts.push([(i + 0.5 + 0.75 * (hash(31, i, j) - 0.5)) * W / nx, (j + 0.5 + 0.75 * (hash(32, i, j) - 0.5)) * H / ny]);
    pts.forEach((a, m) => {
      let poly = [[0, 0, -1], [W, 0, -1], [W, H, -2], [0, H, -1]];                        // the third number: what lies beyond the side that starts here
      poly[1][2] = -3; poly[3][2] = -3; poly[2][2] = -2;
      pts.forEach((b, n) => {
        if (n === m) return;
        const nxx = b[0] - a[0], nyy = b[1] - a[1], c = (b[0] * b[0] + b[1] * b[1] - a[0] * a[0] - a[1] * a[1]) / 2, f = (q) => q[0] * nxx + q[1] * nyy - c, out = [];
        poly.forEach((q, k) => {
          const r = poly[(k + 1) % poly.length], u = f(q), v = f(r);
          if (u <= 0) out.push(q);
          if (u <= 0 !== v <= 0) { const t = u / (u - v), x = q[0] + t * (r[0] - q[0]), y = q[1] + t * (r[1] - q[1]); out.push(u <= 0 ? [x, y, n] : [x, y, q[2]]); }
        });
        poly = out;
      });
      all.push({ poly, x: a[0], y: a[1], gone: false });
    });
    return all;
  }
  function hitCut(x, y, force) {
    const by = cut.filter((q) => !q.gone).sort((a, b) => Math.hypot(a.x - x, a.y - y) - Math.hypot(b.x - x, b.y - y)), all = cut.slice().sort((a, b) => Math.hypot(a.x - x, a.y - y) - Math.hypot(b.x - x, b.y - y));
    const off = []; if (!all[0].gone) off.push(all[0]);
    if (force > 1 && off.length && by[1]) off.push(by[1]);
    off.forEach((q) => { q.gone = true; });
    const held = new Set(), todo = [];
    cut.forEach((q, k) => { if (!q.gone && q.poly.some((e) => e[2] === -2 || e[2] === -3)) { held.add(k); todo.push(k); } });
    while (todo.length) for (const e of cut[todo.pop()].poly) if (e[2] >= 0 && !cut[e[2]].gone && !held.has(e[2])) { held.add(e[2]); todo.push(e[2]); }
    const late = cut.filter((q, k) => !q.gone && !held.has(k)); late.forEach((q) => { q.gone = true; });
    const lift = (q) => { const p = new Path2D(); outline(p, q.poly, 0, 0); erase(p); const xs = q.poly.map((e) => e[0]), ys = q.poly.map((e) => e[1]); return sprite((r, ox, oy) => outline(r, q.poly, ox, oy), Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)); };
    return { pieces: off.map(lift), late: late.map(lift) };
  }

  function fall(pieces, late, x, y, force) {
    stand(); pieces.forEach((p) => launch(p, x, y, force, 0)); late.forEach((p) => launch(p, x, y, 0, 0.3)); run();
  }
  const lift = (cells) => { const p = new Path2D(), set = new Set(cells); ragged(p, cells, (e) => set.has(e), 0, 0); erase(p); return fromCells(cells); };
  const count = (n) => (n === 0 ? "Nothing came off" : n === 1 ? "One piece came off" : n + " pieces came off");

  function net() {
    if (!ready) ready = new Promise((ok, no) => {
      worker = new Worker(HERE + "wall-net.js" + V);
      worker.onmessage = (e) => { if (e.data.ready) ok(); else if (e.data.id === undefined) no(new Error(e.data.error)); else { const f = jobs.get(e.data.id); jobs.delete(e.data.id); f && f(e.data); } };
      worker.onerror = (e) => no(new Error(e.message || "worker")); worker.postMessage({ load: "wall/" });
    });
    ready.catch(() => { worker.terminate(); ready = null; });       // the next hit tries again
    return ready;
  }
  async function hit(x, y) {
    if (y > H) say.textContent = "Only the wall breaks here, not the ground.";
    if (y > H || y < 0) return;
    if (busy) { later = [x, y]; return; }                            // it comes next, when the hit before it is worked out
    ring = { x, y }; job++; const force = WallModel.HAMMER[power];
    if (mode === "cut") { const r = hitCut(x, y, force); say.textContent = r.pieces.length ? count(r.pieces.length + r.late.length) + ", cut in advance." : "That piece is already gone."; fall(r.pieces, r.late, x, y, force); return; }
    busy = true; paint(); const mine = round;                       // whole() begins a new round, and what comes in for an old one is dropped
    try {
      const slow = setTimeout(() => { if (mine === round) say.textContent = "Loading the network (1.1 MB)."; }, 250);
      try { await net(); } finally { clearTimeout(slow); }
      if (mine !== round) return;
      const seen = wall.features(x / C, y / C, force), id = ++job, input = seen.input.slice();
      const a = await new Promise((ok) => { jobs.set(id, ok); worker.postMessage({ id, input }, [input.buffer]); });
      if (mine !== round) return;
      if (a.error) throw new Error(a.error);
      const r = wall.apply(x / C, y / C, force, seen, a.out);
      const now = r.pieces.map(lift), late = r.late.map(lift); crack();
      say.textContent = count(now.length + late.length) + ". The network took " + (a.ms / 1000).toFixed(2) + " s in this browser.";
      fall(now, late, x, y, force);
    } catch (e) { if (mine === round) later = null; if (mine === round) say.textContent = "The network could not be loaded (" + e.message + "). Hit the wall again to retry."; }
    if (mine !== round) return;
    busy = false;
    if (later) { const [a, b] = later; later = null; hit(a, b); }
  }

  function whole() {
    round++; busy = false; later = null; cancelAnimationFrame(frame); frame = 0; flying = []; heap = new Float32Array(Math.ceil(W / C)); ring = null; wall.reset(); cut = precut();
    front = make(W, H); front.getContext("2d").drawImage(art, 0, 0); base = make(W, H); floor = make(W, SKY + H + GROUND); stand();
  }
  function fit() {
    const w = box.clientWidth, dpr = Math.min(2, window.devicePixelRatio || 1), narrow = w < 620, vw = narrow ? 52 * C : W;
    view = { x: narrow ? 20 * C : 0, w: vw }; const high = SKY + H + GROUND;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round((w * dpr * high) / vw); canvas.style.aspectRatio = vw + " / " + high;
    if (base) { stand(); paint(); }
  }
  const seg = (label, list, on, pick) => {
    const s = document.createElement("div"); s.className = "seg"; s.setAttribute("role", "group"); s.setAttribute("aria-label", label);
    list.forEach(([key, text]) => { const b = document.createElement("button"); b.type = "button"; b.textContent = text; b.setAttribute("aria-pressed", String(key === on)); b.onclick = () => { s.querySelectorAll("button").forEach((q) => q.setAttribute("aria-pressed", String(q === b))); pick(key); }; s.append(b); });
    return s;
  };

  async function start() {
    const [data, a, b] = await Promise.all([fetch(HERE + "wall/wall.json" + V).then((r) => { if (!r.ok) throw new Error("wall.json"); return r.json(); }), picture(HERE + "wall/wall.jpg" + V), picture(HERE + "wall/ground.jpg" + V)]);
    wall = new WallModel(data); art = a; ground = b; W = wall.w * C; H = wall.h * C;
    canvas = document.createElement("canvas"); canvas.tabIndex = 0; canvas.setAttribute("aria-label", "A brick wall. Click it to hit it there, or move the cross with the arrow keys and press Enter."); g = canvas.getContext("2d");
    say = document.createElement("p"); say.className = "small"; say.setAttribute("aria-live", "polite");
    const row = document.createElement("div"); row.className = "controls";
    const again = document.createElement("button"); again.type = "button"; again.className = "btn small"; again.textContent = "Put the wall back"; again.onclick = () => { whole(); if (mode === "cut") cutLines(); paint(); say.textContent = ""; };
    row.append(seg("How the wall breaks", [["net", "Our network"], ["cut", "Pre-cut pieces"]], mode, (k) => { mode = k; whole(); if (k === "cut") cutLines(); paint(); say.textContent = ""; }), seg("How hard", [["light", "Light hit"], ["heavy", "Hard hit"]], power, (k) => { power = k; }), again);
    fit(); whole();
    if (data.first) { const f = data.first, off = f.pieces.map(lift); wall.solid.forEach((_, d) => { if (f.gone.includes(d)) wall.solid[d] = 0; }); f.right.forEach((d) => { wall.right[d] = 1; }); f.below.forEach((d) => { wall.below[d] = 1; }); crack(); stand(); ring = { x: f.x * C, y: f.y * C }; job = 1; off.forEach((p) => { launch(p, ring.x, ring.y, f.power, 0); }); while (flying.length) { const p = flying.shift(); p.x += p.vx * 0.32; p.a = p.lie + (p.va > 0 ? 0 : Math.PI); rest(p); } }
    aim = { x: view.x + view.w / 2, y: H / 2 };
    const at = (e) => { const r = canvas.getBoundingClientRect(); return [view.x + ((e.clientX - r.left) * view.w) / r.width, ((e.clientY - r.top) * view.w) / r.width - SKY]; };
    canvas.addEventListener("click", (e) => { const [x, y] = at(e); aim = { x, y: Math.min(H, Math.max(0, y)) }; hit(x, y); });
    canvas.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-24, 0], ArrowRight: [24, 0], ArrowUp: [0, -24], ArrowDown: [0, 24] }[e.key];
      if (d) { e.preventDefault(); aim.x = Math.min(view.x + view.w - 8, Math.max(view.x + 8, aim.x + d[0])); aim.y = Math.min(H - 8, Math.max(8, aim.y + d[1])); paint(); }
      else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); hit(aim.x, aim.y); }
    });
    canvas.addEventListener("blur", () => paint()); canvas.addEventListener("focus", () => paint());
    canvas.addEventListener("pointerenter", () => { net().catch(() => {}); }, { once: true });
    box.querySelector("img").replaceWith(canvas); canvas.after(row, say); paint();
    new ResizeObserver(() => fit()).observe(box);
    document.querySelectorAll('[data-js="wall"]').forEach((e) => { e.hidden = false; });
    document.querySelectorAll("span[data-wall]").forEach((e) => {                          // a word in the text that sets the switch
      const b = document.createElement("button"); b.type = "button"; b.className = "say"; b.append(...e.childNodes); e.replaceWith(b);
      b.onclick = () => row.querySelectorAll(".seg")[0].children[e.dataset.wall === "cut" ? 1 : 0].click();
    });
  }
  function cutLines() { const f = front.getContext("2d"); f.save(); f.strokeStyle = "rgba(255,255,255,.55)"; f.lineWidth = 2; for (const q of cut) { const p = new Path2D(); outline(p, q.poly, 0, 0); f.stroke(p); } f.restore(); stand(); }

  const near = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) { near.disconnect(); start().catch((err) => console.warn("wall:", err.message)); } }, { rootMargin: "600px" });
  near.observe(box);
})();
