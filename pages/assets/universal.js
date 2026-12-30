/* In-browser runner for the shared texture model (WebGL2).
 *
 * Mirrors src/texsynth: hashed lattice noise (64-bit integer hash, exact at any coordinate), then the
 * fully convolutional generator (valid 3x3 convolutions with per-texture FiLM modulation, SiLU, x2 upsampling),
 * so any region of the infinite texture is generated from "region + halo" with no stored state.
 * Weights come from scripts/web/export_web.py (model.json + model.bin, float16).
 *
 * A model with height (four outputs, assets/model_height/) also takes a parametric lattice and fine noise, as
 * src/texsynth/noise.py builds them, and `maps()` returns colour, height and normals (src/texsynth/maps.py).
 *
 *   const m = await UniversalModel.load("assets/model/");
 *   m.setCode("soil", "marble", 0.3);          // texture A, texture B, mix
 *   const rgba = m.region(1000000, -2000, 128, 128);   // Uint8ClampedArray, w*h*4
 *   const { color, height, normal } = m.maps(1000000, -2000, 128, 128);   // height models only
 */
(function (global) {
  "use strict";

  /* ------------------------------------------------------------------ 64-bit hash on 32-bit halves */
  let H = 0, L = 0; // result registers (high, low 32 bits)
  function mul64(ah, al, bh, bl) {
    const a0 = al & 0xffff, a1 = al >>> 16, b0 = bl & 0xffff, b1 = bl >>> 16;
    const p00 = a0 * b0, mid = a0 * b1 + a1 * b0, p11 = a1 * b1;
    const lo = p00 + (mid % 65536) * 65536;
    const carry = lo >= 4294967296 ? 1 : 0;
    H = (p11 + Math.floor(mid / 65536) + carry + Math.imul(ah, bl) + Math.imul(al, bh)) >>> 0;
    L = lo >>> 0;
  }
  function add64(ah, al, bh, bl) {
    const s = al + bl;
    L = s >>> 0;
    H = (ah + bh + (s >= 4294967296 ? 1 : 0)) >>> 0;
  }
  const C1H = 0xBF58476D, C1L = 0x1CE4E5B9, C2H = 0x94D049BB, C2L = 0x133111EB;
  const C1L0 = C1L & 0xffff, C1L1 = C1L >>> 16, C2L0 = C2L & 0xffff, C2L1 = C2L >>> 16;
  function mix(h, l) { // SplitMix64 finalizer
    let xh = h, xl = l;
    // z ^= z >> 30
    xl = (xl ^ ((xh << 2) | (xl >>> 30))) >>> 0; xh = (xh ^ (xh >>> 30)) >>> 0;
    mul64(xh, xl, C1H, C1L); xh = H; xl = L;
    // z ^= z >> 27
    xl = (xl ^ ((xh << 5) | (xl >>> 27))) >>> 0; xh = (xh ^ (xh >>> 27)) >>> 0;
    mul64(xh, xl, C2H, C2L); xh = H; xl = L;
    // z ^= z >> 31
    xl = (xl ^ ((xh << 1) | (xl >>> 31))) >>> 0; xh = (xh ^ (xh >>> 31)) >>> 0;
    H = xh; L = xl;
  }
  const GH = 0x9E3779B9, GL = 0x7F4A7C15, CXH = 0xD6E8FEB8, CXL = 0x6659FD93, CYH = 0xA0761D64, CYL = 0x78BD642F;
  const TWO32 = 4294967296;
  function split(x) { // signed integer (|x| < 2^53) -> two's-complement 64-bit halves
    if (x >= 0) { const h = Math.floor(x / TWO32); return [h >>> 0, (x - h * TWO32) >>> 0]; }
    const ax = -x, ah = Math.floor(ax / TWO32), al = (ax - ah * TWO32) >>> 0;
    return [(~ah + (al === 0 ? 1 : 0)) >>> 0, (~al + 1) >>> 0];
  }
  const SQRT3 = Math.fround(Math.sqrt(3));

  /** noise_field: Float32Array (channels, h, w), uniform on [-sqrt3, sqrt3). */
  function noiseField(seed, x0, y0, w, h, channels, level) {
    const [sh, sl] = split(seed);
    mul64(GH, GL, 0, level + 1); add64(sh, sl, H, L); mix(H, L);
    const bh = H, bl = L;
    const hxH = new Uint32Array(w), hxL = new Uint32Array(w), hyH = new Uint32Array(h), hyL = new Uint32Array(h);
    for (let i = 0; i < w; i++) {
      const [xh, xl] = split(x0 + i);
      mul64(xh, xl, GH, GL); add64(H, L, CXH, CXL); mix(H, L);
      mix(bh ^ H, bl ^ L); hxH[i] = H; hxL[i] = L;
    }
    for (let j = 0; j < h; j++) {
      const [yh, yl] = split(y0 + j);
      mul64(yh, yl, GH, GL); add64(H, L, CYH, CYL); mix(H, L);
      add64(bh, bl, H, L); mix(H, L); hyH[j] = H; hyL[j] = L;
    }
    // From here on the same arithmetic as mix() and mul64(), but on 32-bit integers in local variables: about ten times faster.
    for (let i = 0; i < w; i++) { mul64(hxH[i], hxL[i], CXH, CXL); hxH[i] = H; hxL[i] = L; }
    const chH = new Int32Array(channels), chL = new Int32Array(channels);
    for (let c = 0; c < channels; c++) { mul64(0, c + 1, GH, GL); chH[c] = H; chL[c] = L; }
    const out = new Float32Array(channels * h * w), plane = h * w;
    for (let j = 0; j < h; j++) {
      const yh = hyH[j] | 0, yl = hyL[j] | 0;
      for (let i = 0; i < w; i++) {
        let zh = yh ^ hxH[i], zl = yl ^ hxL[i], a = 0, b = 0, t = 0, u = 0;
        zl ^= (zh << 2) | (zl >>> 30); zh ^= zh >>> 30;
        a = zl & 0xffff; b = zl >>> 16; t = (Math.imul(b, C1L0) >>> 0) + (Math.imul(a, C1L0) >>> 16); u = (Math.imul(a, C1L1) >>> 0) + (t & 0xffff);
        zh = (Math.imul(b, C1L1) + (t >>> 16) + (u >>> 16) + Math.imul(zh, C1L) + Math.imul(zl, C1H)) | 0; zl = Math.imul(zl, C1L);
        zl ^= (zh << 5) | (zl >>> 27); zh ^= zh >>> 27;
        a = zl & 0xffff; b = zl >>> 16; t = (Math.imul(b, C2L0) >>> 0) + (Math.imul(a, C2L0) >>> 16); u = (Math.imul(a, C2L1) >>> 0) + (t & 0xffff);
        zh = (Math.imul(b, C2L1) + (t >>> 16) + (u >>> 16) + Math.imul(zh, C2L) + Math.imul(zl, C2H)) | 0; zl = Math.imul(zl, C2L);
        zl ^= (zh << 1) | (zl >>> 31); zh ^= zh >>> 31;
        for (let c = 0, at = j * w + i; c < channels; c++, at += plane) {
          let l = (zl + chL[c]) | 0, m = (zh + chH[c] + ((l >>> 0) < (zl >>> 0) ? 1 : 0)) | 0;
          l ^= (m << 2) | (l >>> 30); m ^= m >>> 30;
          a = l & 0xffff; b = l >>> 16; t = (Math.imul(b, C1L0) >>> 0) + (Math.imul(a, C1L0) >>> 16); u = (Math.imul(a, C1L1) >>> 0) + (t & 0xffff);
          m = (Math.imul(b, C1L1) + (t >>> 16) + (u >>> 16) + Math.imul(m, C1L) + Math.imul(l, C1H)) | 0; l = Math.imul(l, C1L);
          l ^= (m << 5) | (l >>> 27); m ^= m >>> 27;
          a = l & 0xffff; b = l >>> 16; t = (Math.imul(b, C2L0) >>> 0) + (Math.imul(a, C2L0) >>> 16); u = (Math.imul(a, C2L1) >>> 0) + (t & 0xffff);
          m = (Math.imul(b, C2L1) + (t >>> 16) + (u >>> 16) + Math.imul(m, C2L) + Math.imul(l, C2H)) | 0;
          m ^= m >>> 31;
          out[at] = ((m >>> 8) / 16777216 * 2 - 1) * SQRT3;      // top 24 bits
        }
      }
    }
    return out;
  }

  /* ------------------------------------------------------ parametric lattice (noise.param_lattice_field) */
  const N_PL = 10, PL_UNIT = 64, PL_LEVEL = 900, STAGE_NOISE_LEVEL = 600;
  const fr = Math.fround;
  const floorDiv = (a, b) => Math.floor(a / b);
  const floorMod = (a, b) => a - Math.floor(a / b) * b;

  function baseHash(seed, level) { // _base
    const [sh, sl] = split(seed);
    mul64(GH, GL, 0, level + 1); add64(sh, sl, H, L); mix(H, L);
    return [H, L];
  }
  function hashVals(base, keys) { // _hash_vals: 64-bit result left in H, L
    let h = base[0], l = base[1];
    for (const k of keys) {
      const [kh, kl] = split(k);
      mul64(kh, kl, GH, GL); add64(H, L, CXH, CXL); mix(H, L);
      mix(h ^ H, l ^ L); h = H; l = L;
    }
    H = h >>> 0; L = l >>> 0;
  }
  const toUnit = () => fr((((H >>> 8) / 16777216) * 2 - 1) * SQRT3);
  const hashMod = (p) => ((H % p) * (TWO32 % p) + (L % p)) % p;

  /** Float32Array (N_PL, h, w): the lattice channels of one texture for cells [x0, x0+w) x [y0, y0+h),
   *  each cell `stride` pixels wide.  `lat` = [Px, Py, bondNum, bondDen, vert, sx, sy] (pitches in 1/64 px). */
  function latticeField(seed, x0, y0, w, h, lat, stride) {
    const [Px, Py, num, den, vert, sx, sy] = lat;
    const out = new Float32Array(N_PL * h * w);
    if (!Px && !Py) return out;
    const Pu = vert ? Py : Px, Pv = vert ? Px : Py;          // u runs along the rows, v across them
    const base = baseHash(seed, PL_LEVEL);
    let offU = 0, offV = 0;
    if (Pu) { hashVals(base, [1]); offU = hashMod(Pu); }
    if (Pv) { hashVals(base, [2]); offV = hashMod(Pv); }
    const sa = fr(Math.max(sx, sy)), fsx = fr(sx), fsy = fr(sy);
    const cellVal = (r, c) => { hashVals(base, [3, r, c]); return toUnit(); }, rowVal = (r) => { hashVals(base, [4, r]); return toUnit(); };
    const feats = (rem, P, f) => { // four features of the position inside a cell
      const frac = rem / P, ang = frac * (2 * Math.PI), d = Math.min(rem, P - rem) / PL_UNIT;
      f[0] = 2 * Math.min(frac, 1 - frac); f[1] = Math.min(d, 12) / 12; f[2] = Math.sin(ang); f[3] = Math.cos(ang);
    };
    const shiftOf = (r) => (Pu && Pv && num ? floorMod(floorMod(r, Pu) * Math.floor((Pu * num) / den), Pu) : 0);
    // Pixel by pixel within a line, what changes along it is worked out once per cell, row or shift, not once per pixel.
    const W = w * stride, line = new Float32Array(N_PL * W), acc = new Float32Array(N_PL * w), n2 = stride * stride;
    const xCh = [2, 4, 6, 7], yCh = [3, 5, 8, 9], f = new Float32Array(4);
    const alongU = new Map();                               // shift of the row -> cell and features of every x
    const rowsV = vert ? { r: new Float64Array(W) } : null;
    if (vert) {
      for (let b = 0; b < W; b++) {
        let r = 0;
        if (Pv) { const vq = PL_UNIT * (x0 * stride + b) + offV; r = floorDiv(vq, Pv); feats(vq - r * Pv, Pv, f); for (let k = 0; k < 4; k++) line[xCh[k] * W + b] = fr(f[k] * fsx); }
        rowsV.r[b] = r;
        if (Pv) line[W + b] = b && rowsV.r[b - 1] === r ? line[W + b - 1] : fr(rowVal(r) * sa);
      }
    }
    let lastR = NaN;
    for (let j = 0; j < h; j++) {
      acc.fill(0);
      for (let a = 0; a < stride; a++) {                     // the same summation order as the Python code
        const Y = (y0 + j) * stride + a;
        if (vert) {
          let r0 = NaN, cell = 0;
          for (let b = 0; b < W; b++) {
            const r = rowsV.r[b];
            if (r !== r0) {
              r0 = r;
              let c = 0;
              if (Pu) { const uq = PL_UNIT * Y + offU + shiftOf(r); c = floorDiv(uq, Pu); feats(uq - c * Pu, Pu, f); }
              cell = fr(cellVal(r, c) * sa);
            }
            line[b] = cell;
            if (Pu) for (let k = 0; k < 4; k++) line[yCh[k] * W + b] = fr(f[k] * fsy);
          }
        } else {
          let r = 0;
          if (Pv) { const vq = PL_UNIT * Y + offV; r = floorDiv(vq, Pv); feats(vq - r * Pv, Pv, f); for (let k = 0; k < 4; k++) line.fill(fr(f[k] * fsy), yCh[k] * W, (yCh[k] + 1) * W); }
          if (r !== lastR) {
            lastR = r;
            const shift = shiftOf(r);
            let along = alongU.get(shift);
            if (!along) {
              along = { c: new Float64Array(W), x: [0, 1, 2, 3].map(() => new Float32Array(W)) };
              if (Pu) for (let b = 0; b < W; b++) {
                const uq = PL_UNIT * (x0 * stride + b) + offU + shift, c = floorDiv(uq, Pu);
                along.c[b] = c; feats(uq - c * Pu, Pu, f);
                for (let k = 0; k < 4; k++) along.x[k][b] = fr(f[k] * fsx);
              }
              alongU.set(shift, along);
            }
            if (Pu) for (let k = 0; k < 4; k++) line.set(along.x[k], xCh[k] * W);
            if (Pv) line.fill(fr(rowVal(r) * sa), W, 2 * W);
            for (let b = 0; b < W; b++) line[b] = b && along.c[b] === along.c[b - 1] ? line[b - 1] : fr(cellVal(r, along.c[b]) * sa);
          }
        }
        for (let k = 0; k < N_PL; k++) for (let i = 0, p = k * W; i < w; i++) for (let b = 0; b < stride; b++, p++) acc[k * w + i] += line[p];
      }
      for (let k = 0; k < N_PL; k++) for (let i = 0; i < w; i++) out[(k * h + j) * w + i] = acc[k * w + i] / n2;
    }
    return out;
  }

  /** Channels (C, h, w) laid out as [layer][y][x][4], starting at channel `base` of `out`. */
  function packInto(out, base, src, channels, w, h) {
    for (let k = 0; k < channels; k++) {
      const ch = base + k, l = ch >> 2, c = ch & 3;
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) out[((l * h + j) * w + i) * 4 + c] = src[(k * h + j) * w + i];
    }
  }

  /** The extra channels appended at a later stage: lattice and white noise at that stage's own resolution. */
  function stageInput(man, seed, x0, y0, w, h, lat, stage) {
    const nl = man.platticeStages ? N_PL : 0, nn = man.noiseStages || 0, layers = Math.ceil((nl + nn) / 4);
    const data = new Float32Array(layers * h * w * 4);
    if (nl) packInto(data, 0, latticeField(seed, x0, y0, w, h, lat, man.stride >> stage), nl, w, h);
    if (nn) packInto(data, nl, noiseField(seed, x0, y0, w, h, nn, STAGE_NOISE_LEVEL + stage), nn, w, h);
    return { data, layers };
  }

  /** Generator input window [x0,x0+w) x [y0,y0+h) packed four channels per texel: [layer][y][x][4]. */
  function buildInput(man, seed, x0, y0, w, h, lat) {
    const cin = man.noiseCh + man.coarse.reduce((s, c) => s + c[1], 0) + (man.plattice ? N_PL : 0);
    const layers = Math.ceil(cin / 4);
    const out = new Float32Array(layers * h * w * 4);
    let base = 0;
    const put = (ch, get) => { // write channel `ch` of the full input from a (h*w) getter
      const l = ch >> 2, c = ch & 3;
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) out[((l * h + j) * w + i) * 4 + c] = get(j, i);
    };
    const f0 = noiseField(seed, x0, y0, w, h, man.noiseCh, 0);
    for (let c = 0; c < man.noiseCh; c++) put(base + c, (j, i) => f0[(c * h + j) * w + i]);
    base += man.noiseCh;
    man.coarse.forEach(([f, ch], idx) => {
      const lv = idx + 1;
      if (man.coarseInterp === "block") {
        const cx0 = Math.floor(x0 / f), cx1 = Math.ceil((x0 + w) / f), cy0 = Math.floor(y0 / f), cy1 = Math.ceil((y0 + h) / f);
        const cw = cx1 - cx0, chh = cy1 - cy0;
        const c = noiseField(seed, cx0, cy0, cw, chh, ch, lv);
        for (let k = 0; k < ch; k++) put(base + k, (j, i) => c[(k * chh + (Math.floor((y0 + j) / f) - cy0)) * cw + (Math.floor((x0 + i) / f) - cx0)]);
      } else {
        const axis = (a0, n) => {
          const cc = new Float64Array(n), ss = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            const idx2 = a0 + i, c = Math.floor(idx2 / f), t = (idx2 - c * f) / f;
            cc[i] = c; ss[i] = Math.fround(t * t * (3 - 2 * t));
          }
          return [cc, ss];
        };
        const [cx, sx] = axis(x0, w), [cy, sy] = axis(y0, h);
        const cx0 = cx[0], cy0 = cy[0], cw = cx[w - 1] - cx0 + 2, chh = cy[h - 1] - cy0 + 2;
        const c = noiseField(seed, cx0, cy0, cw, chh, ch, lv);
        for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
          const ix = cx[i] - cx0, iy = cy[j] - cy0, tx = sx[i], ty = sy[j], from = iy * cw + ix;
          const norm = Math.sqrt(((1 - tx) * (1 - tx) + tx * tx) * ((1 - ty) * (1 - ty) + ty * ty));
          for (let k = 0; k < ch; k++) {
            const at = k * chh * cw + from;
            const top = (1 - tx) * c[at] + tx * c[at + 1], bot = (1 - tx) * c[at + cw] + tx * c[at + cw + 1];
            out[(((base + k) >> 2) * h + j) * w * 4 + i * 4 + ((base + k) & 3)] = ((1 - ty) * top + ty * bot) / norm;
          }
        }
      }
      base += ch;
    });
    if (man.plattice) packInto(out, base, latticeField(seed, x0, y0, w, h, lat, man.stride), N_PL, w, h);
    return { data: out, layers };
  }

  /* ------------------------------------------------------------------ WebGL2 network */
  const VS = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }`;
  const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DArray;
uniform sampler2DArray uIn; uniform sampler2D uW; uniform int uWW;
out vec4 o;
vec4 fetchW(int i){ return texelFetch(uW, ivec2(i & (uWW-1), i / uWW), 0); }
`;
  const conv = (cinL) => HEAD + `
#define CINL ${cinL}
uniform int uDil, uWBase; uniform vec4 uA, uB;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 acc = vec4(0.0); int wi = uWBase;
  for (int t = 0; t < 9; t++) {
    ivec2 q = p + ivec2(t % 3, t / 3) * uDil;
    for (int il = 0; il < CINL; il++) {
      vec4 v = texelFetch(uIn, ivec3(q, il), 0);
      acc += vec4(dot(fetchW(wi), v), dot(fetchW(wi+1), v), dot(fetchW(wi+2), v), dot(fetchW(wi+3), v));
      wi += 4;
    }
  }
  vec4 x = acc * uA + uB; o = x / (1.0 + exp(-x));
}`;
  const FS_UP = HEAD + `uniform int uLayer; void main(){ o = texelFetch(uIn, ivec3(ivec2(gl_FragCoord.xy) >> 1, uLayer), 0); }`;
  const FS_UPBLUR = HEAD + `uniform int uLayer;
void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = vec4(0.0);
  for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
    float k = (i == 1 ? 2.0 : 1.0) * (j == 1 ? 2.0 : 1.0) / 16.0;
    s += k * texelFetch(uIn, ivec3((p + ivec2(i, j)) >> 1, uLayer), 0);
  } o = s; }`;
  const FS_OUT = (cinL) => HEAD + `
#define CINL ${cinL}
uniform int uWBase; uniform ivec2 uCrop; uniform vec4 uBias;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy) + uCrop; vec4 acc = vec4(0.0); int wi = uWBase;
  for (int il = 0; il < CINL; il++) {
    vec4 v = texelFetch(uIn, ivec3(p, il), 0);
    acc += vec4(dot(fetchW(wi), v), dot(fetchW(wi+1), v), dot(fetchW(wi+2), v), dot(fetchW(wi+3), v)); wi += 4;
  }
  vec3 c = 1.0 / (1.0 + exp(-(acc.rgb + uBias.rgb)));
  o = vec4(floor(clamp(c, 0.0, 1.0) * 255.0 + 0.5) / 255.0, 1.0);
}`;

  const FS_OUTF = (cinL) => HEAD + `
#define CINL ${cinL}
uniform int uWBase; uniform ivec2 uCrop; uniform vec4 uBias;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy) + uCrop; vec4 acc = vec4(0.0); int wi = uWBase;
  for (int il = 0; il < CINL; il++) {
    vec4 v = texelFetch(uIn, ivec3(p, il), 0);
    acc += vec4(dot(fetchW(wi), v), dot(fetchW(wi+1), v), dot(fetchW(wi+2), v), dot(fetchW(wi+3), v)); wi += 4;
  }
  o = 1.0 / (1.0 + exp(-(acc + uBias)));
}`;

  let f16tab = null;
  function f16table() {
    if (f16tab) return f16tab;
    f16tab = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      f16tab[h] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15);
    }
    return f16tab;
  }

  class UniversalModel {
    static async load(base, opts) {
      const [man, buf] = await Promise.all([
        fetch(base + "model.json").then((r) => { if (!r.ok) throw new Error("model.json: " + r.status); return r.json(); }),
        fetch(base + "model.bin").then((r) => { if (!r.ok) throw new Error("model.bin: " + r.status); return r.arrayBuffer(); }),
      ]);
      return new UniversalModel(man, new Uint16Array(buf), opts || {});
    }

    constructor(man, half, opts) {
      this.man = man;
      const tab = f16table();
      const get = (t) => { const a = new Float32Array(t.n); for (let i = 0; i < t.n; i++) a[i] = tab[half[t.off + i]]; return a; };
      this.get = get;
      const canvas = opts.canvas || document.createElement("canvas");
      const gl = canvas.getContext("webgl2", { antialias: false, depth: false, alpha: false, preserveDrawingBuffer: false });
      if (!gl) throw new Error("WebGL2 is not available in this browser");
      if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("Float render targets (EXT_color_buffer_float) are not available");
      this.gl = gl;
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      this.gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      this.progs = new Map();
      this.pool = new Map();
      this.fbo = gl.createFramebuffer();
      this.vao = gl.createVertexArray();

      // weights: copy every conv's packed block to a texel-aligned place in one RGBA32F texture
      let texels = 0;
      const blocks = [];
      const place = (t) => { const base = texels; texels += Math.ceil(t.n / 4); blocks.push([t, base]); return base; };
      this.convs = man.ops.map((op) => (op.t === "conv" ? { op, wBase: place(op.w), cinL: Math.ceil(op.cin / 4), coutL: Math.ceil(op.cout / 4) } : { op }));
      this.outConv = { wBase: place(man.out.w), cinL: Math.ceil(man.out.cin / 4) };
      this.WW = 2048;
      const rows = Math.ceil(texels / this.WW);
      const wdata = new Float32Array(rows * this.WW * 4);
      for (const [t, base] of blocks) wdata.set(get(t), base * 4);
      this.wtex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.wtex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, this.WW, rows);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.WW, rows, gl.RGBA, gl.FLOAT, wdata);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);

      this.names = man.names;
      this.codes = man.names.map((_, i) => get({ off: man.codes.off + i * man.embedDim, n: man.embedDim }));
      this.film = man.ops.map((op) => (op.t === "conv" ? { fw: get(op.fw), fb: get(op.fb), b: get(op.b) } : null));
      this.outBias = get(man.out.b);
      this.seed = man.seed;
      this.setCode(man.names[0]);
    }

    /** Texture code = (1-mix) * code(a) + mix * code(b); per-conv FiLM scale/shift are recomputed here. */
    setCode(a, b, mix) {
      const ia = typeof a === "number" ? a : this.names.indexOf(a);
      const ib = b == null ? ia : typeof b === "number" ? b : this.names.indexOf(b);
      const m = mix || 0, E = this.man.embedDim;
      const code = new Float32Array(E);
      for (let i = 0; i < E; i++) code[i] = (1 - m) * this.codes[ia][i] + m * this.codes[ib][i];
      this.tex = this.man.textures ? this.man.textures[ia] : null;   // lattice, colour correction, normal steepness
      this.ab = this.film.map((f, k) => {
        if (!f) return null;
        const co = this.man.ops[k].cout, A = new Float32Array(co), B = new Float32Array(co);
        for (let c = 0; c < co; c++) {
          let g = f.fb[c], s = f.fb[co + c];
          for (let e = 0; e < E; e++) { g += f.fw[c * E + e] * code[e]; s += f.fw[(co + c) * E + e] * code[e]; }
          A[c] = 1 + g; B[c] = f.b[c] * (1 + g) + s;
        }
        return { A, B };
      });
    }

    // --- geometry along one axis, in absolute coordinates (mirrors Generator.in_range / out_range)
    _pads() { return this.man.ops.map((op) => (op.t === "conv" ? ["conv", op.dil] : op.t === "binomial" ? ["conv", 1] : ["up", 2])); }
    inRange(a, b) {
      for (const [k, p] of this._pads().reverse()) { if (k === "conv") { a -= p; b += p; } else { a = Math.floor(a / 2); b = Math.ceil(b / 2); } }
      return [a, b];
    }
    outRange(a, b) {
      for (const [k, p] of this._pads()) { if (k === "conv") { a += p; b -= p; } else { a *= 2; b *= 2; } }
      return [a, b];
    }

    // --- GL helpers
    /** Compile everything a region needs without holding up the page: the browser does it aside and is asked now and then. */
    async compile() {
      const gl = this.gl, aside = gl.getExtension("KHR_parallel_shader_compile"), wanted = new Map(), started = [];
      for (const c of this.convs) if (c && c.cinL) wanted.set("conv" + c.cinL, conv(c.cinL));
      wanted.set("upblur", FS_UPBLUR);
      const n = this.outConv.cinL;
      if (this.man.textures) wanted.set("outf" + n, FS_OUTF(n)); else wanted.set("out" + n, FS_OUT(n));
      if (!aside) return;                                  // then they are compiled at their first use
      for (const [key, fs] of wanted) {
        if (this.progs.has(key)) continue;
        const prog = gl.createProgram();
        for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) { const sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(prog, sh); }
        gl.linkProgram(prog);
        started.push(prog);
      }
      for (const prog of started) while (!gl.getProgramParameter(prog, aside.COMPLETION_STATUS_KHR)) await new Promise((go) => setTimeout(go, 10));
    }
    _prog(key, fs) {
      let p = this.progs.get(key);
      if (p) return p;
      const gl = this.gl, mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
      const prog = gl.createProgram();
      gl.attachShader(prog, mk(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, mk(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      p = { prog, u: {} };
      const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < n; i++) { const nm = gl.getActiveUniform(prog, i).name; p.u[nm] = gl.getUniformLocation(prog, nm); }
      this.progs.set(key, p);
      return p;
    }
    _tex(w, h, layers) {
      const key = w + "x" + h + "x" + layers, list = this.pool.get(key);
      if (list && list.length) return list.pop();
      const gl = this.gl, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA32F, w, h, layers);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, p, gl.NEAREST);
      return { t, w, h, layers, key };
    }
    _free(tx) { if (!this.pool.has(tx.key)) this.pool.set(tx.key, []); this.pool.get(tx.key).push(tx); }
    _run(p, inTex, outTex, w, h, layer, set) {
      const gl = this.gl;
      gl.useProgram(p.prog);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D_ARRAY, inTex ? inTex.t : null); gl.uniform1i(p.u.uIn, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.wtex); gl.uniform1i(p.u.uW, 1); gl.uniform1i(p.u.uWW, this.WW);
      set && set(gl, p.u);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      if (outTex.target === "2d") gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex.t, 0);
      else gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, outTex.t, 0, layer);
      gl.viewport(0, 0, w, h);
      gl.bindVertexArray(this.vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    /** The window [lo, hi) of the activation after op `upto`, in that op's cells, for a stage-0 window [a, b). */
    _window(a, b, upto) {
      const pads = this._pads();
      for (let i = 0; i <= upto; i++) { const [k, p] = pads[i]; if (k === "conv") { a += p; b -= p; } else { a *= 2; b *= 2; } }
      return [a, b];
    }

    /** Run the network up to its last layer for pixels [x0,x0+w) x [y0,y0+h). */
    _forward(x0, y0, w, h, seed) {
      const steps = this._steps(x0, y0, w, h, seed);
      for (;;) { const s = steps.next(); if (s.done) return s.value; }
    }
    /** The same one draw at a time. Each step tells how much it asked of the graphics card (texels read). */
    *_steps(x0, y0, w, h, seed) {
      const gl = this.gl, man = this.man;
      seed = seed == null ? this.seed : seed;
      const [ax0, ax1] = this.inRange(x0, x0 + w), [ay0, ay1] = this.inRange(y0, y0 + h);
      let cw = ax1 - ax0, ch = ay1 - ay0;
      const lat = this.tex ? this.tex.lattice : null;
      const z = buildInput(man, seed, ax0, ay0, cw, ch, lat);
      let stage = 0;
      let cur = this._tex(cw, ch, z.layers);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, cur.t);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, cw, ch, z.layers, gl.RGBA, gl.FLOAT, z.data);

      const ops = man.ops;
      for (let k = 0; k < ops.length; k++) {
        const op = ops[k];
        if (op.t === "conv") {
          const c = this.convs[k], ow = cw - 2 * op.dil, oh = ch - 2 * op.dil, ab = this.ab[k];
          const out = this._tex(ow, oh, c.coutL), p = this._prog("conv" + c.cinL, conv(c.cinL));
          for (let l = 0; l < c.coutL; l++) {
            this._run(p, cur, out, ow, oh, l, (g, u) => {
              g.uniform1i(u.uDil, op.dil); g.uniform1i(u.uWBase, c.wBase + l * 9 * c.cinL * 4);
              g.uniform4f(u.uA, ab.A[4 * l], ab.A[4 * l + 1], ab.A[4 * l + 2], ab.A[4 * l + 3]);
              g.uniform4f(u.uB, ab.B[4 * l], ab.B[4 * l + 1], ab.B[4 * l + 2], ab.B[4 * l + 3]);
            });
            yield ow * oh * 9 * c.cinL;
          }
          this._free(cur); cur = out; cw = ow; ch = oh;
        } else if (op.t === "up") {
          const blur = ops[k + 1] && ops[k + 1].t === "binomial";
          const ow = blur ? 2 * cw - 2 : 2 * cw, oh = blur ? 2 * ch - 2 : 2 * ch;
          // a height model appends lattice and noise channels after the blur of each upsampling
          let extra = null;
          if (blur && man.inject && man.inject.includes(k + 1)) {
            stage++;
            // the stage's window in absolute coordinates, at that stage's resolution
            const [wx] = this._window(ax0, ax1, k + 1), [wy] = this._window(ay0, ay1, k + 1);
            extra = stageInput(man, seed, wx, wy, ow, oh, lat, stage);
          }
          const out = this._tex(ow, oh, cur.layers + (extra ? extra.layers : 0)), p = this._prog(blur ? "upblur" : "up", blur ? FS_UPBLUR : FS_UP);
          if (extra) {
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D_ARRAY, out.t);
            gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, cur.layers, ow, oh, extra.layers, gl.RGBA, gl.FLOAT, extra.data);
          }
          for (let l = 0; l < cur.layers; l++) { this._run(p, cur, out, ow, oh, l, (g, u) => g.uniform1i(u.uLayer, l)); yield ow * oh * 9; }
          this._free(cur); cur = out; cw = ow; ch = oh;
          if (blur) k++; // the binomial blur was fused into this pass
        } else {
          throw new Error("binomial blur must follow an upsample");
        }
      }
      const [ox0] = this.outRange(ax0, ax1), [oy0] = this.outRange(ay0, ay1);
      return { cur, cropX: x0 - ox0, cropY: y0 - oy0 };
    }

    /** Generate pixels [x0,x0+w) x [y0,y0+h) of the infinite texture. Returns Uint8ClampedArray RGBA, row 0 = y0. */
    region(x0, y0, w, h, seed) {
      if (this.man.textures) return this.maps(x0, y0, w, h, seed).color;
      const gl = this.gl;
      seed = seed == null ? this.seed : seed;
      const { cur, cropX, cropY } = this._forward(x0, y0, w, h, seed);
      // final 1x1 conv + sigmoid + 8-bit quantisation, cropped to the requested region
      const fb = this._outTarget(w, h), p = this._prog("out" + this.outConv.cinL, FS_OUT(this.outConv.cinL));
      this._run(p, cur, fb, w, h, 0, (g, u) => {
        g.uniform1i(u.uWBase, this.outConv.wBase); g.uniform2i(u.uCrop, cropX, cropY);
        g.uniform4f(u.uBias, this.outBias[0], this.outBias[1], this.outBias[2], 0);
      });
      this._free(cur);
      const px = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
      const err = gl.getError();
      if (err) throw new Error("WebGL error 0x" + err.toString(16));
      return new Uint8ClampedArray(px.buffer);
    }

    /** Colour, height and normal maps of a region (height models). Each is RGBA, w*h*4, row 0 = y0.
     *  Normals are the slope of the generated height, so the region is made one pixel larger on every side. */
    maps(x0, y0, w, h, seed) {
      if (!this.tex) throw new Error("this model has no height");
      return this._maps(this._forward(x0 - 1, y0 - 1, w + 2, h + 2, seed == null ? this.seed : seed), w, h);
    }
    /** The same maps, asked of the graphics card in slices of about `ms` milliseconds, never more than two at a time. The card draws the page
     *  as well, and it finishes what it was given first: a whole region in one go holds up every click for as long as it takes. */
    async mapsAside(x0, y0, w, h, seed, ms = 6) {
      if (!this.tex) throw new Error("this model has no height");
      const gl = this.gl, asked = [], steps = this._steps(x0 - 1, y0 - 1, w + 2, h + 2, seed == null ? this.seed : seed);
      let given = 0, last = performance.now();
      const slice = () => { asked.push({ given, fence: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) }); gl.flush(); given = 0; };
      const wait = async (left) => {                       // until no more than `left` slices are still to be drawn
        while (asked.length > left) {
          if (gl.getSyncParameter(asked[0].fence, gl.SYNC_STATUS) !== gl.SIGNALED) { await new Promise((go) => setTimeout(go, 1)); continue; }
          const one = asked.shift(), now = performance.now();
          gl.deleteSync(one.fence);
          this.read = 0.95 * (this.read || 0) + one.given;  // texels, and the milliseconds they took: a running mean
          this.took = 0.95 * (this.took || 0) + now - last;
          last = now;
        }
      };
      for (;;) {
        const s = steps.next();
        if (s.done) { slice(); await wait(0); return this._maps(s.value, w, h); }
        given += s.value;
        if (this.took && given < (this.read / this.took) * ms) continue;
        slice();
        await wait(1);
      }
    }
    /** Last layer, colours and normals from what `_forward` left. */
    _maps({ cur, cropX, cropY }, w, h) {
      const gl = this.gl, t = this.tex, W = w + 2, Hh = h + 2;
      const fb = this._floatTarget(W, Hh), p = this._prog("outf" + this.outConv.cinL, FS_OUTF(this.outConv.cinL));
      this._run(p, cur, fb, W, Hh, 0, (g, u) => {
        g.uniform1i(u.uWBase, this.outConv.wBase); g.uniform2i(u.uCrop, cropX, cropY);
        g.uniform4f(u.uBias, this.outBias[0], this.outBias[1], this.outBias[2], this.outBias[3]);
      });
      this._free(cur);
      const f = new Float32Array(W * Hh * 4);
      gl.readPixels(0, 0, W, Hh, gl.RGBA, gl.FLOAT, f);
      const err = gl.getError();
      if (err) throw new Error("WebGL error 0x" + err.toString(16));

      const color = new Uint8ClampedArray(w * h * 4), height = new Uint8ClampedArray(w * h * 4), normal = new Uint8ClampedArray(w * h * 4);
      const A = t.colorA, b = t.colorB, k = t.strength, clamp = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
      const byte = (v) => Math.floor(clamp(v) * 255 + 0.5);
      for (let j = 0; j < h; j++) {
        for (let i = 0; i < w; i++) {
          const s = ((j + 1) * W + i + 1) * 4, d = (j * w + i) * 4;
          let r = f[s], g = f[s + 1], bl = f[s + 2];
          if (A) {
            const cr = A[0][0] * r + A[0][1] * g + A[0][2] * bl + b[0];
            const cg = A[1][0] * r + A[1][1] * g + A[1][2] * bl + b[1];
            const cb = A[2][0] * r + A[2][1] * g + A[2][2] * bl + b[2];
            r = cr; g = cg; bl = cb;
          }
          color[d] = byte(r); color[d + 1] = byte(g); color[d + 2] = byte(bl); color[d + 3] = 255;
          height[d] = height[d + 1] = height[d + 2] = byte(f[s + 3]); height[d + 3] = 255;
          const right = (f[s + 7] - f[s - 1]) * 0.5, up = (f[s - W * 4 + 3] - f[s + W * 4 + 3]) * 0.5;
          const nx = -k * right, ny = -k * up, len = Math.hypot(nx, ny, 1);
          normal[d] = byte((nx / len) * 0.5 + 0.5); normal[d + 1] = byte((ny / len) * 0.5 + 0.5); normal[d + 2] = byte((1 / len) * 0.5 + 0.5); normal[d + 3] = 255;
        }
      }
      return { color, height, normal };
    }

    _floatTarget(w, h) {
      const gl = this.gl;
      if (!this._outF || this._outF.w !== w || this._outF.h !== h) {
        if (this._outF) gl.deleteTexture(this._outF.t);
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, w, h);
        this._outF = { t, w, h, target: "2d" };
      }
      return this._outF;
    }

    /** Free pooled GPU textures (call after one-off regions of unusual size). */
    clearPool() {
      for (const list of this.pool.values()) for (const t of list) this.gl.deleteTexture(t.t);
      this.pool.clear();
    }

    _outTarget(w, h) {
      const gl = this.gl;
      if (!this._out || this._out.w !== w || this._out.h !== h) {
        if (this._out) gl.deleteTexture(this._out.t);
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
        this._out = { t, w, h, target: "2d" };
      }
      return this._out;
    }
  }

  global.UniversalModel = UniversalModel;
  global.UniversalNoise = { noiseField, buildInput, latticeField };
})(typeof window !== "undefined" ? window : globalThis);
