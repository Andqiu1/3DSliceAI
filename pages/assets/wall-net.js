/* The network that says where a wall breaks in the game (src/texsynth/panelnet.py), in plain JavaScript on the processor.
 * The page starts this file as a worker.  scripts/web/make_wall_web.py writes its weights, tests/test_wall_web.py holds it
 * against PyTorch.  It reads 7 numbers for each of 64 x 64 cells of 4 cm around a blow and answers with 3: the chance of
 * a crack along the cell's right border and along its lower one (as logits), and how fast the cell flies off. */
(function (root) {
  "use strict";
  const N = 64;

  function halves(buffer) {                                    // float16 to float32
    const h = new Uint16Array(buffer), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const v = h[i], e = (v >> 10) & 31, m = v & 1023, s = v & 32768 ? -1 : 1;
      out[i] = e === 0 ? s * m * Math.pow(2, -24) : s * (1 + m / 1024) * Math.pow(2, e - 15);
    }
    return out;
  }

  /* x: channels x n x n.  Convolutions of size 3 are padded by one cell of zeros, so a row is computed on a padded copy. */
  function conv(x, n, layer, w) {
    const { in: ci, out: co, size, stride, at } = layer, m = n / stride, area = m * m;
    const out = new Float32Array(co * area), bias = at + ci * co * size * size;
    if (size === 1) {
      for (let o = 0; o < co; o++) {
        const O = o * area;
        for (let k = 0; k < area; k++) out[O + k] = w[bias + o];
        for (let i = 0; i < ci; i++) {
          const a = w[at + o * ci + i], I = i * area;
          for (let k = 0; k < area; k++) out[O + k] += a * x[I + k];
        }
      }
      return out;
    }
    const p = n + 2, pad = new Float32Array(ci * p * p);
    for (let i = 0; i < ci; i++) for (let y = 0; y < n; y++) pad.set(x.subarray((i * n + y) * n, (i * n + y + 1) * n), i * p * p + (y + 1) * p + 1);
    for (let o = 0; o < co; o++) {
      const O = o * area;
      for (let k = 0; k < area; k++) out[O + k] = w[bias + o];
      let i = 0;
      for (; i + 1 < ci; i += 2) {                             // two channels at a time: half as many trips to `out`
        const q = at + (o * ci + i) * 9;
        const a = w[q], b = w[q + 1], c = w[q + 2], d = w[q + 3], e = w[q + 4], f = w[q + 5], g = w[q + 6], h = w[q + 7], j = w[q + 8];
        const A = w[q + 9], B = w[q + 10], C = w[q + 11], D = w[q + 12], E = w[q + 13], F = w[q + 14], G = w[q + 15], H = w[q + 16], J = w[q + 17];
        for (let y = 0; y < m; y++) {
          let r = i * p * p + y * stride * p, s = r + p, t = s + p, R = r + p * p, S = R + p, T = S + p, k = O + y * m;
          for (const end = k + m; k < end; k++, r += stride, s += stride, t += stride, R += stride, S += stride, T += stride)
            out[k] += a * pad[r] + b * pad[r + 1] + c * pad[r + 2] + d * pad[s] + e * pad[s + 1] + f * pad[s + 2] + g * pad[t] + h * pad[t + 1] + j * pad[t + 2]
              + A * pad[R] + B * pad[R + 1] + C * pad[R + 2] + D * pad[S] + E * pad[S + 1] + F * pad[S + 2] + G * pad[T] + H * pad[T + 1] + J * pad[T + 2];
        }
      }
      if (i < ci) {
        const q = at + (o * ci + i) * 9;
        const a = w[q], b = w[q + 1], c = w[q + 2], d = w[q + 3], e = w[q + 4], f = w[q + 5], g = w[q + 6], h = w[q + 7], j = w[q + 8];
        for (let y = 0; y < m; y++) {
          let r = i * p * p + y * stride * p, k = O + y * m;
          for (let xx = 0; xx < m; xx++, r += stride, k++)
            out[k] += a * pad[r] + b * pad[r + 1] + c * pad[r + 2] + d * pad[r + p] + e * pad[r + p + 1] + f * pad[r + p + 2]
              + g * pad[r + 2 * p] + h * pad[r + 2 * p + 1] + j * pad[r + 2 * p + 2];
        }
      }
    }
    return out;
  }
  const silu = (x) => { for (let k = 0; k < x.length; k++) x[k] = x[k] / (1 + Math.exp(-x[k])); return x; };
  const add = (x, y) => { for (let k = 0; k < x.length; k++) x[k] += y[k]; return x; };
  function twice(x, n) {                                       // every value becomes a square of four
    const c = x.length / (n * n), m = 2 * n, out = new Float32Array(c * m * m);
    for (let i = 0; i < c; i++) for (let y = 0; y < m; y++) for (let k = 0; k < m; k++) out[(i * m + y) * m + k] = x[(i * n + (y >> 1)) * n + (k >> 1)];
    return out;
  }

  class WallNet {
    constructor(man, buffer) { this.man = man; this.w = halves(buffer); this.by = {}; for (const l of man.layers) this.by[l.name] = l; }
    c(name, x, n) { return conv(x, n, this.by[name], this.w); }
    block(name, x, n) {
      const y = this.c(name + ".b", silu(this.c(name + ".a", x, n)), n);
      return silu(add(y, this.by[name + ".skip"] ? this.c(name + ".skip", x, n) : x));
    }
    run(input) {
      const deep = this.man.widths.length - 1, kept = [this.block("first", input, N)];
      let n = N;
      for (let k = 0; k < deep; k++) { const y = silu(this.c("down." + k, kept[k], n)); n /= 2; kept.push(this.block("deep." + k, y, n)); }
      let y = kept.pop();
      for (let k = deep - 1; k >= 0; k--) { y = twice(this.c("up." + k, y, n), n); n *= 2; y = this.block("back." + k, add(y, kept.pop()), n); }
      return this.c("out", y, n);
    }
    static async load(base) {
      const get = async (f) => { const r = await fetch(base + f); if (!r.ok) throw new Error(f + ": " + r.status); return r; };
      const [man, bin] = await Promise.all([get("model.json").then((r) => r.json()), get("model.bin").then((r) => r.arrayBuffer())]);
      return new WallNet(man, bin);
    }
  }
  root.WallNet = WallNet;

  if (typeof document === "undefined" && typeof postMessage === "function" && typeof importScripts === "function") {
    let net = null;
    onmessage = async (e) => {
      try {
        if (e.data.load) { net = await WallNet.load(e.data.load); postMessage({ ready: true }); return; }
        const t = performance.now(), out = net.run(e.data.input);
        postMessage({ id: e.data.id, out, ms: performance.now() - t }, [out.buffer]);
      } catch (err) { postMessage({ id: e.data.id, error: String((err && err.message) || err) }); }
    };
  }
})(typeof self !== "undefined" ? self : globalThis);
