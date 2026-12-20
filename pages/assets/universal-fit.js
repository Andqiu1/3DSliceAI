/* Quick match of a picture to the universal model, in the browser (no upload, nothing leaves the page).
 *
 * This is NOT the training-based fit of scripts/fit_texture.py (that needs VGG-19 and gradients).  It finds
 * the closest blend of the model's known texture codes: a handful of image statistics (colour, tone,
 * edge strength at four scales, autocorrelation) are compared between your picture and the model's output,
 * and a small random search moves the blend weights to lower the distance.  The result is a mix of the
 * seven known textures, so it can match colour, grain and rough structure but not new shapes.
 */
(function (global) {
  "use strict";
  const SIDE = 160;                                   // size of the generated test region
  const SCALES = [0.25, 0.5, 1, 2];                   // how the picture may be resampled to meet the model's pixel scale
  const LAGS = [2, 4, 8, 16, 32];

  const lum = (rgba, n) => { const L = new Float32Array(n); for (let i = 0; i < n; i++) L[i] = (0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]) / 255; return L; };
  function box(L, w, h, s) {
    if (s === 1) return { L, w, h };
    const nw = Math.floor(w / s), nh = Math.floor(h / s), o = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      let a = 0;
      for (let j = 0; j < s; j++) for (let i = 0; i < s; i++) a += L[(y * s + j) * w + x * s + i];
      o[y * nw + x] = a / (s * s);
    }
    return { L: o, w: nw, h: nh };
  }

  /** Feature vector of a w x h RGBA picture. */
  function features(rgba, w, h) {
    const n = w * h, f = [], L = lum(rgba, n);
    for (let c = 0; c < 3; c++) {
      let m = 0, v = 0;
      for (let i = 0; i < n; i++) m += rgba[4 * i + c];
      m /= n * 255;
      for (let i = 0; i < n; i++) { const d = rgba[4 * i + c] / 255 - m; v += d * d; }
      f.push(m, Math.sqrt(v / n));
    }
    const sorted = Float32Array.from(L).sort();
    for (const q of [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]) f.push(sorted[Math.floor(q * (n - 1))]);
    for (const s of [1, 2, 4, 8]) {                    // edge energy per scale, horizontal and vertical
      const b = box(L, w, h, s); let gx = 0, gy = 0, cx = 0, cy = 0;
      for (let y = 0; y < b.h; y++) for (let x = 0; x < b.w; x++) {
        if (x + 1 < b.w) { gx += Math.abs(b.L[y * b.w + x + 1] - b.L[y * b.w + x]); cx++; }
        if (y + 1 < b.h) { gy += Math.abs(b.L[(y + 1) * b.w + x] - b.L[y * b.w + x]); cy++; }
      }
      f.push(gx / cx, gy / cy);
    }
    let m = 0; for (let i = 0; i < n; i++) m += L[i]; m /= n;
    let v = 0; for (let i = 0; i < n; i++) v += (L[i] - m) * (L[i] - m); v = v / n + 1e-9;
    for (const lag of LAGS) {                          // autocorrelation along x and along y
      let ax = 0, ay = 0, nx = 0, ny = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const d = L[y * w + x] - m;
        if (x + lag < w) { ax += d * (L[y * w + x + lag] - m); nx++; }
        if (y + lag < h) { ay += d * (L[(y + lag) * w + x] - m); ny++; }
      }
      f.push(ax / nx / v, ay / ny / v);
    }
    return Float64Array.from(f);
  }

  /** Centre crop of `img` (ImageData-like canvas source) after resampling by `scale`; returns RGBA of SIDE*sz. */
  function crop(source, scale, side) {
    const sw = source.width, sh = source.height;
    const cw = Math.max(1, Math.round(sw * scale)), ch = Math.max(1, Math.round(sh * scale));
    if (cw < side || ch < side) return null;           // too small at this scale
    const c = document.createElement("canvas"); c.width = cw; c.height = ch;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high"; g.drawImage(source, 0, 0, cw, ch);
    return g.getImageData(Math.floor((cw - side) / 2), Math.floor((ch - side) / 2), side, side).data;
  }

  const softmax = (u) => { const m = Math.max(...u), e = u.map((x) => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); };
  const tick = () => new Promise((r) => setTimeout(r, 0));

  /**
   * @param model   a loaded UniversalModel
   * @param source  an <img>, <canvas> or ImageBitmap with the picture
   * @param opts    { scale: "auto" | number, steps, onProgress(frac, text), x, y, seed }
   * @returns {weights, names, code, scale, loss, startLoss}
   */
  async function matchBlend(model, source, opts) {
    opts = opts || {};
    const names = model.names.slice(0, model.man.names.length), K = names.length, E = model.man.embedDim;
    const x0 = opts.x == null ? 1000000 : opts.x, y0 = opts.y == null ? 0 : opts.y, seed = opts.seed == null ? model.seed : opts.seed;
    const steps = opts.steps || 90, say = opts.onProgress || (() => {});
    const gen = (w) => {                              // features of the model's output for blend weights w
      const code = new Float32Array(E);
      for (let k = 0; k < K; k++) if (w[k]) for (let e = 0; e < E; e++) code[e] += w[k] * model.codes[k][e];
      model.setCodeVector(code);
      return features(model.region(x0, y0, SIDE, SIDE, seed), SIDE, SIDE);
    };
    const oneHot = (k) => names.map((_, i) => (i === k ? 1 : 0));

    say(0, "Rendering the seven known textures…"); await tick();
    const known = names.map((_, k) => gen(oneHot(k)));
    const D = known[0].length, spread = new Float64Array(D);
    for (let d = 0; d < D; d++) {
      let m = 0; for (const f of known) m += f[d]; m /= K;
      let v = 0; for (const f of known) v += (f[d] - m) * (f[d] - m);
      spread[d] = Math.sqrt(v / K) + 1e-3;
    }
    const dist = (a, b) => { let s = 0; for (let d = 0; d < D; d++) { const z = (a[d] - b[d]) / spread[d]; s += z * z; } return s / D; };

    // pick the scale at which the picture is closest to any known texture (unless the user chose one)
    const want = opts.scale && opts.scale !== "auto" ? [+opts.scale] : SCALES;
    let best = null;
    for (const sc of want) {
      const px = crop(source, sc, SIDE);
      if (!px) continue;
      const t = features(px, SIDE, SIDE);
      for (let k = 0; k < K; k++) { const d = dist(known[k], t); if (!best || d < best.d) best = { d, k, sc, t }; }
    }
    if (!best) throw new Error("the picture is too small: it needs at least " + SIDE + " px on its shorter side at the chosen scale");
    const target = best.t;
    let u = names.map((_, i) => (i === best.k ? 3 : 0)), w = softmax(u), cur = dist(gen(w), target), start = best.d;
    let sigma = 1.2, bestLoss = cur, bestU = u.slice();
    for (let it = 0; it < steps; it++) {
      const cand = u.map((x) => x + sigma * (Math.random() * 2 - 1) * (Math.random() < 0.5 ? 1 : 0.3));
      const wc = softmax(cand), l = dist(gen(wc), target);
      if (l < cur) { u = cand; w = wc; cur = l; if (l < bestLoss) { bestLoss = l; bestU = cand.slice(); } }
      sigma = Math.max(0.15, sigma * 0.975);
      if (it % 3 === 0) { say((it + 1) / steps, "Searching blends… " + Math.round(100 * (it + 1) / steps) + "%"); await tick(); }
    }
    w = softmax(bestU);
    const code = new Float32Array(E);
    for (let k = 0; k < K; k++) for (let e = 0; e < E; e++) code[e] += w[k] * model.codes[k][e];
    return { weights: w, names, code, scale: best.sc, loss: bestLoss, startLoss: start };
  }

  global.UniversalFit = { matchBlend, features };
})(window);
