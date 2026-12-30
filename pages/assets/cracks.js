/* In-browser runner for the crack network, which decides where the cracks of a hammer blow go.
 *
 * Mirrors src/texsynth/cracks.py: the map around the point that was hit (64 distances by 128 directions),
 * the small convolutional network that reads it, and the search that follows the cracks from the point to
 * the edge.  It runs on the CPU in well under a second.  Weights come from scripts/web/export_cracks_web.py.
 *
 *   const c = await CrackModel.load("assets/cracks/");
 *   const x = c.features({ material, energy, grain: [0, 0], seed, at: [u, v], inside: (u, v) => ..., color: (u, v, k) => ... });
 *   c.predict(x).paths   // each a list of [du, dv], in voxels from the point, out to the edge of the piece
 */
(function (global) {
  "use strict";
  const ANGLES = 128, RINGS = 64, CHANNELS = 6, TURN = 2 * Math.PI / ANGLES, FIRST = 12.5, SUB = 2;
  const DEPTHS = 8, FLAWS = [[12, 3020], [40, 3021]], APART = 8, SLIVER = 0.03, STEEP = 45 * Math.PI / 180;

  /** Layer weights of the toughness below the point: cracks start at the top, so the top counts more. */
  const DEPTH_WEIGHTS = (() => {
    const w = Array.from({ length: DEPTHS }, (_, k) => Math.exp(-2 * (k + 0.5) / DEPTHS)), sum = w.reduce((a, b) => a + b, 0);
    return w.map((v) => v / sum);
  })();

  /** Smooth hashed noise of about unit variance at the points (us[i], vs[i]), in voxels. */
  function flaws(seed, us, vs) {
    const out = new Float64Array(us.length);
    for (const [size, level] of FLAWS) {
      let i0 = 1e18, i1 = -1e18, j0 = 1e18, j1 = -1e18;
      for (let n = 0; n < us.length; n++) {
        const i = Math.floor(us[n] / size), j = Math.floor(vs[n] / size);
        if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j;
      }
      const w = i1 - i0 + 2, lattice = global.FractureModel.noiseVolume(seed, i0, j0, 0, w, j1 - j0 + 2, 1, 1, level);
      for (let n = 0; n < us.length; n++) {
        const x = us[n] / size, y = vs[n] / size, i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j;
        const k = (j - j0) * w + i - i0, at = (m) => lattice[4 * m];
        out[n] += (at(k) * (1 - fx) + at(k + 1) * fx) * (1 - fy) + (at(k + w) * (1 - fx) + at(k + w + 1) * fx) * fy;
      }
    }
    const scale = Math.sqrt(FLAWS.length) * 2 / 3;
    return out.map((v) => v / scale);
  }

  class CrackModel {
    static async read(base) {
      const ask = (name) => fetch(base + name).then((r) => { if (!r.ok) throw new Error(name + ": " + r.status); return r; });
      const [man, buf] = await Promise.all([ask("model.json").then((r) => r.json()), ask("model.bin").then((r) => r.arrayBuffer())]);
      return [man, global.FractureModel.floats16(new Uint16Array(buf))];
    }
    static async load(base) { return new CrackModel(...await CrackModel.read(base)); }
    constructor(man, weights) { this.man = man; this.weights = weights; global.FractureModel.setHash(man.hashZ); }
    handles(material) { return !!this.man.luminance[material]; }

    /** The way a hammer goes in for a blow along d, and the share of its energy that does.  Both vectors have
     * length 1, and n points out of the face that is hit.  Past 45 degrees from straight on the hammer slips. */
    static drive(d, n) {
      const straight = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]), bite = Math.cos(STEEP);
      if (straight >= bite) return { d, share: 1 };
      const side = d.map((v, i) => v + straight * n[i]), long = Math.hypot(side[0], side[1], side[2]);
      return { d: side.map((v, i) => v / long * Math.sin(STEEP) - n[i] * bite), share: Math.max(0, straight) / bite };
    }

    /** Toughness of a color (bytes): 1, and less where the material is dark, because veins are weak. */
    softness(r, g, b, material) {
      const [low, high] = this.man.luminance[material], vein = this.man.vein[material] || 0.8;
      const dark = 1 - Math.min(1, Math.max(0, ((r * 0.299 + g * 0.587 + b * 0.114) / 255 - low) / (high - low)));
      const t = Math.min(1, Math.max(0, (dark - 0.4) / 0.4));
      return 1 - vein * t * t * (3 - 2 * t);
    }

    /** The network's input.  `at` is the point in the section's own coordinates (u, v), in voxels.
     * inside(u, v) says whether the piece is there, and color(u, v, k) gives the [r, g, b] bytes of the struck
     * face (k = -1) or of layer k of the block below it.  grain is the direction of the fibres in (u, v). */
    features(a) {
      const R = RINGS * SUB, A = ANGLES * SUB, us = new Float64Array(R * A), vs = new Float64Array(R * A);
      for (let k = 0; k < R; k++) {
        const r = FIRST * Math.exp(((k + 0.5) / SUB - 0.5) * TURN);
        for (let j = 0; j < A; j++) {
          const t = ((j + 0.5) / SUB - 0.5) * TURN;
          us[k * A + j] = a.at[0] + r * Math.cos(t); vs[k * A + j] = a.at[1] + r * Math.sin(t);
        }
      }
      const flaw = flaws(a.seed, us, vs), n = RINGS * ANGLES, x = new Float32Array(CHANNELS * n), area = new Float64Array(n), sum = new Float64Array(n);
      for (let i = 0; i < us.length; i++) {
        if (!a.inside(us[i], vs[i])) continue;
        const soft = (k) => { const c = a.color(us[i], vs[i], k); return this.softness(c[0], c[1], c[2], a.material); };
        let tough = 0.5 * soft(-1);
        for (let k = 0; k < DEPTHS; k++) tough += 0.5 * DEPTH_WEIGHTS[k] * soft(k);
        const cell = Math.floor(i / A / SUB) * ANGLES + Math.floor((i % A) / SUB);
        area[cell] += 1 / (SUB * SUB); sum[cell] += (Math.log(tough) + this.man.disorder * flaw[i]) / (SUB * SUB);
      }
      const [g0, g1] = a.grain, strong = g0 * g0 + g1 * g1, lead = Math.atan2(g1, g0);
      for (let k = 0; k < RINGS; k++) for (let j = 0; j < ANGLES; j++) {
        const i = k * ANGLES + j, along = 2 * (j * TURN - lead);
        x[i] = sum[i] / Math.max(area[i], 1e-6); x[n + i] = area[i]; x[2 * n + i] = Math.log(a.energy);
        x[3 * n + i] = -1 + 2 * k / (RINGS - 1); x[4 * n + i] = strong * Math.cos(along); x[5 * n + i] = strong * Math.sin(along);
      }
      return x;
    }

    /** One 3 x 3 convolution.  Directions (columns) wrap around, distances (rows) are padded with zeros. */
    _conv(name, x, h, w, stride, act) {
      const { cin, cout, w: at, b } = this.man.ops[name], W = this.weights, H = h / stride, V = w / stride, p = w + 2;
      const pad = new Float32Array(cin * (h + 2) * p), out = new Float32Array(cout * H * V);
      for (let c = 0; c < cin; c++) for (let j = 0; j < h; j++) {
        const from = (c * h + j) * w, to = (c * (h + 2) + j + 1) * p;
        pad.set(x.subarray(from, from + w), to + 1); pad[to] = x[from + w - 1]; pad[to + w + 1] = x[from];
      }
      for (let o = 0; o < cout; o++) {
        out.fill(W[this.man.biasAt + b + o], o * H * V, (o + 1) * H * V);
        for (let c = 0; c < cin; c++) for (let t = 0; t < 3; t++) {
          const k = at + ((o * cin + c) * 3 + t) * 3, k0 = W[k], k1 = W[k + 1], k2 = W[k + 2];
          for (let j = 0; j < H; j++) {
            let q = (c * (h + 2) + j * stride + t) * p, r = (o * H + j) * V;
            for (const end = r + V; r < end; r++, q += stride) out[r] += k0 * pad[q] + k1 * pad[q + 1] + k2 * pad[q + 2];
          }
        }
      }
      if (act) for (let i = 0; i < out.length; i++) out[i] /= 1 + Math.exp(-out[i]);
      return out;
    }

    /** The chance of a crack at every place of the map. */
    chance(x) {
      const join = (a, b) => { const o = new Float32Array(a.length + b.length); o.set(a); o.set(b, a.length); return o; };
      const sum = (a, b) => a.map((v, i) => v + b[i]);
      const up = (a, c, h, w) => {
        const o = new Float32Array(a.length * 4);
        for (let k = 0; k < c; k++) for (let j = 0; j < 2 * h; j++) for (let i = 0; i < 2 * w; i++) o[(k * 2 * h + j) * 2 * w + i] = a[(k * h + (j >> 1)) * w + (i >> 1)];
        return o;
      };
      const [a, b, c] = this.man.widths, h = RINGS, w = ANGLES;
      const fine = this._conv("inp", x, h, w, 2, true);
      let half = this._conv("down1", fine, h / 2, w / 2, 2, true);
      half = sum(half, this._conv("mid1", half, h / 4, w / 4, 1, true));
      let y = this._conv("down2", half, h / 4, w / 4, 2, true);
      for (const name of ["body1", "body2", "body3"]) y = sum(y, this._conv(name, y, h / 8, w / 8, 1, true));
      y = this._conv("up1", join(up(y, c, h / 8, w / 8), half), h / 4, w / 4, 1, true);
      y = this._conv("up2", join(up(y, b, h / 4, w / 4), fine), h / 2, w / 2, 1, true);
      y = this._conv("up3", join(up(y, a, h / 2, w / 2), x), h, w, 1, true);
      return this._conv("out", y, h, w, 1, false).map((v) => 1 / (1 + Math.exp(-v)));
    }

    /** The cracks in a map of chances, the surest first: the column of each at every ring it passes. */
    trace(chance, area) {
      const n = RINGS * ANGLES, cost = new Float64Array(n), found = [], wrap = (j) => ((j % ANGLES) + ANGLES) % ANGLES;
      for (let i = 0; i < n; i++) cost[i] = Math.log(this.man.likely) - Math.log(Math.min(1, Math.max(1e-4, chance[i])));
      while (found.length < 8) {
        let value = new Float64Array(ANGLES); const step = new Int8Array(n);
        for (let k = RINGS - 1; k >= 0; k--) {
          const next = new Float64Array(ANGLES);
          for (let j = 0; j < ANGLES; j++) {
            let best = 1e18;
            for (let d = -2; d <= 2; d++) { const v = value[wrap(j + d)] + 0.05 * Math.abs(d); if (v < best) { best = v; step[k * ANGLES + j] = d; } }
            next[j] = area[k * ANGLES + j] < 0.5 ? 0 : cost[k * ANGLES + j] + best;
          }
          value = next;
        }
        let a = 0;
        for (let j = 1; j < ANGLES; j++) if (value[j] < value[a]) a = j;
        if (value[a] >= 0) break;
        const path = [];
        for (let k = 0; k < RINGS && area[k * ANGLES + a] >= 0.5; k++) {
          let total = 0, lean = 0;                                  // the middle of the ridge, between columns
          for (let d = -2; d <= 2; d++) { const v = chance[k * ANGLES + wrap(a + d)] + 1e-6; total += v; lean += v * d; }
          let at = a + lean / total;
          if (path.length) at += ANGLES * Math.round((path[path.length - 1] - at) / ANGLES);
          path.push(at);
          for (let d = -APART; d <= APART; d++) cost[k * ANGLES + wrap(a + d)] = 1e3;
          a = wrap(a + step[k * ANGLES + a]);
        }
        found.push(path.length > 4 ? path.map((v, k) => (k && k < path.length - 1 ? 0.25 * path[k - 1] + 0.5 * v + 0.25 * path[k + 1] : v)) : path);
      }
      return found;
    }

    // Drops cracks until every two neighbours have a piece between them.  Two always stay.
    thin(found, area, sliver = SLIVER) {
      const turn = (v) => ((v % ANGLES) + ANGLES) % ANGLES, size = (k) => Math.pow(FIRST * Math.exp(k * TURN) * TURN, 2);
      let all = 0;
      for (let k = 0; k < RINGS; k++) for (let j = 0; j < ANGLES; j++) all += area[k * ANGLES + j] * size(k);
      found = found.slice();
      while (found.length > 2) {
        const n = found.length, order = found.map((_, i) => i).sort((a, b) => turn(found[a][0]) - turn(found[b][0]));
        const at = (p, k) => p[Math.min(k, p.length - 1)], between = order.map((a, i) => {
          const b = order[(i + 1) % n]; let sum = 0;
          for (let k = 0; k < RINGS; k++) {
            const wide = turn(at(found[b], k) - at(found[a], k));
            for (let j = 0; j < ANGLES; j++) if (turn(j - at(found[a], k)) < wide) sum += area[k * ANGLES + j] * size(k);
          }
          return sum;
        });
        let i = 0;
        for (let j = 1; j < n; j++) if (between[j] < between[i]) i = j;
        if (between[i] >= sliver * all) break;
        const a = order[i], b = order[(i + 1) % n], before = between[(i + n - 1) % n], after = between[(i + 1) % n];
        found.splice(Math.min(before, after) >= sliver * all ? Math.max(a, b) : before < after ? a : b, 1);
      }
      return found;
    }

    predict(x, sliver = SLIVER) {
      const start = performance.now(), n = RINGS * ANGLES, chance = this.chance(x), area = x.subarray(n, 2 * n), columns = this.thin(this.trace(chance, area), area, sliver);
      const paths = columns.map((path) => path.map((c, k) => { const r = FIRST * Math.exp(k * TURN); return [r * Math.cos(c * TURN), r * Math.sin(c * TURN)]; }));
      return { paths, columns, chance, ms: performance.now() - start };
    }
  }

  global.CrackModel = Object.assign(CrackModel, { DEPTHS, flaws });
})(window);
