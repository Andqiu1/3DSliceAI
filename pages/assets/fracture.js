/* In-browser runner for the fracture network (WebGL2).
 *
 * Mirrors src/texsynth/toughness.py and src/texsynth/fracnet.py.  Given the colors of a struck face and
 * the blow, it builds the toughness of the 32-voxel slab around the face (dark veins, hashed grains,
 * hashed flaws, shattered stone around the blow), runs the network on it, and slides the surface downhill
 * in its own fracture energy for a few steps.  Weights come from scripts/web/export_fracture_web.py.
 *
 *   const f = await FractureModel.load("assets/fracture/");
 *   const b = f.predict({ color, w, h, material: "marble", seed: 7, u0: 0, v0: 0, strike: [40, 60, 1] });
 *   b.height   // Float32Array (h * w): how far the break stands off the cutting plane, in voxels
 */
(function (global) {
  "use strict";
  const LEVEL = 3000, SQRT3 = Math.fround(Math.sqrt(3)), STRIKE_RADIUS = 28, NOTCH_RADIUS = 5;   // float32, as noise.py's
  const GRAINS = [[1, 64], [2, 32], [3, 8], [8, 5]], FLAWS = [[4, 4], [5, 16], [6, 64]];   // hash level, cell size

  /* ---- the 3D hash of texsynth.solid.noise_volume, 64-bit arithmetic on 32-bit halves ---------------- */
  let H = 0, L = 0;
  function mul(ah, al, bh, bl) {
    const a0 = al & 0xffff, a1 = al >>> 16, b0 = bl & 0xffff, b1 = bl >>> 16;
    const mid = a0 * b1 + a1 * b0, lo = a0 * b0 + (mid % 65536) * 65536;
    H = (a1 * b1 + Math.floor(mid / 65536) + (lo >= 4294967296 ? 1 : 0) + Math.imul(ah, bl) + Math.imul(al, bh)) >>> 0;
    L = lo >>> 0;
  }
  function add(ah, al, bh, bl) { const s = al + bl; L = s >>> 0; H = (ah + bh + (s >= 4294967296 ? 1 : 0)) >>> 0; }
  function mix(h, l) {
    l = (l ^ ((h << 2) | (l >>> 30))) >>> 0; h = (h ^ (h >>> 30)) >>> 0; mul(h, l, 0xBF58476D, 0x1CE4E5B9); h = H; l = L;
    l = (l ^ ((h << 5) | (l >>> 27))) >>> 0; h = (h ^ (h >>> 27)) >>> 0; mul(h, l, 0x94D049BB, 0x133111EB); h = H; l = L;
    L = (l ^ ((h << 1) | (l >>> 31))) >>> 0; H = (h ^ (h >>> 31)) >>> 0;
  }
  const G = [0x9E3779B9, 0x7F4A7C15], CX = [0xD6E8FEB8, 0x6659FD93], CY = [0xA0761D64, 0x78BD642F];
  function split(x) {
    const h = Math.floor(x / 4294967296);
    return [h >>> 0, (x - h * 4294967296) >>> 0];              // two's complement halves, also for negative x
  }
  let CZ = null;                                               // the z constant comes with the weights
  /** The noise box as Float32Array (d * h * w * 4), `channels` <= 4 values per cell, uniform on [-sqrt3, sqrt3). */
  function noiseVolume(seed, x0, y0, z0, w, h, d, channels, level) {
    const [sh, sl] = split(seed);
    mul(G[0], G[1], 0, level + 1); add(sh, sl, H, L); mix(H, L);
    const bh = H, bl = L;
    const axis = (start, n, c, how) => {
      const hi = new Uint32Array(n), lo = new Uint32Array(n);
      for (let i = 0; i < n; i++) {
        const [a, b] = split(start + i);
        mul(a, b, G[0], G[1]); add(H, L, c[0], c[1]); mix(H, L);
        if (how === "xor") mix(bh ^ H, bl ^ L); else { add(bh, bl, H, L); mix(H, L); }
        hi[i] = H; lo[i] = L;
      }
      return [hi, lo];
    };
    const [xh, xl] = axis(x0, w, CX, "xor"), [yh, yl] = axis(y0, h, CY, "add"), [zh, zl] = axis(z0, d, CZ, "xor");
    const out = new Float32Array(d * h * w * 4);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      mul(xh[i], xl[i], CX[0], CX[1]); mix(yh[j] ^ H, yl[j] ^ L);
      const ph = H, pl = L;
      for (let k = 0; k < d; k++) {
        mul(zh[k], zl[k], CY[0], CY[1]); add(ph, pl, H, L); mix(H, L);
        const ch = H, cl = L;
        for (let c = 0; c < channels; c++) {
          mul(0, c + 1, G[0], G[1]); add(ch, cl, H, L); mix(H, L);
          out[((k * h + j) * w + i) * 4 + c] = ((H >>> 8) / 16777216 * 2 - 1) * SQRT3;
        }
      }
    }
    return out;
  }

  /* ---- shaders --------------------------------------------------------------------------------------- */
  const VS = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }`;

  // Four layers of the slab per pass: the logarithm of toughness.py's stone_toughness.
  const FS_TOUGH = `#version 300 es
precision highp float; precision highp int; precision highp sampler3D; precision highp sampler2D;
uniform sampler3D uG0, uG1, uG2, uG3, uF0, uF1, uF2;   // jittered points of the grains, lattices of the flaws
uniform sampler2D uSeam;                                // how weak the vein under each pixel is
uniform ivec3 uOrg;                                     // lattice position of pixel (0, 0) inside its first cells
uniform ivec2 uOG0, uOG1, uOG2, uOG3, uOF0, uOF1, uOF2; // where pixel (0, 0) falls in each lattice, in voxels
uniform float uDisorder, uDepth; uniform vec3 uStrike; uniform int uLayer;
out vec4 o;
float grain(sampler3D pts, ivec3 v, ivec2 off, int s) {
  ivec3 at = ivec3(v.xy + off, v.z); ivec3 cell = at / s; vec3 f = (vec3(at - cell * s) + 0.5) / float(s);
  float near = 1e9, next = 1e9;
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    ivec3 q = ivec3(x, y, z);
    vec3 d = texelFetch(pts, cell + q + 1, 0).xyz / ${(2 * SQRT3).toFixed(9)} + 0.5 + vec3(q) - f;
    float g = dot(d, d); next = min(next, max(near, g)); near = min(near, g);
  }
  return sqrt(next) - sqrt(near);
}
float smoothNoise(sampler3D lat, ivec3 v, ivec2 off, int s) {
  ivec3 at = ivec3(v.xy + off, v.z); ivec3 c = at / s; vec3 f = vec3(at - c * s) / float(s);
  float r = 0.0;
  for (int z = 0; z <= 1; z++) for (int y = 0; y <= 1; y++) for (int x = 0; x <= 1; x++)
    r += texelFetch(lat, c + ivec3(x, y, z), 0).x * (x == 1 ? f.x : 1.0 - f.x) * (y == 1 ? f.y : 1.0 - f.y) * (z == 1 ? f.z : 1.0 - f.z);
  return r / ${SQRT3.toFixed(9)};
}
float edge(float gap, float width, float low) { float t = clamp(gap / width, 0.0, 1.0); return low + (1.0 - low) * t * t * (3.0 - 2.0 * t); }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); float seam = texelFetch(uSeam, p, 0).r; vec4 r = vec4(0.0);
  for (int i = 0; i < 4; i++) {
    ivec3 v = ivec3(p, uLayer * 4 + i);
    float t = seam * edge(grain(uG0, v, uOG0, 64), 0.06, 0.4) * edge(grain(uG1, v, uOG1, 32), 0.12, 0.3) * edge(grain(uG2, v, uOG2, 8), 0.3, 0.5);
    float flaws = (smoothNoise(uF0, v, uOF0, 4) + smoothNoise(uF1, v, uOF1, 16) + smoothNoise(uF2, v, uOF2, 64)) / ${Math.sqrt(3 * (1 / 3) * Math.pow(2 / 3, 3)).toFixed(9)};
    float e = log(t) + uDisorder * flaws;
    if (uStrike.z > 0.0) {
      vec2 d = vec2(p) - uStrike.xy; float r2 = dot(d, d), z = float(v.z) - (uDepth - 1.0) / 2.0;
      float zone = exp(-r2 / (${(STRIKE_RADIUS * STRIKE_RADIUS).toFixed(1)} * uStrike.z));
      e += log((1.0 - zone) + zone * 0.7 * edge(grain(uG3, v, uOG3, 5), 0.35, 0.15));
      e += log(1.0 - 0.9 * exp(-(r2 + z * z) / ${(NOTCH_RADIUS * NOTCH_RADIUS).toFixed(1)}));
    }
    r[i] = e;
  }
  o = r;
}`;

  // One 3x3 convolution with zero padding.  Input A may be read at half resolution (nearest upsampling) and
  // input B, when there is one, follows A's channels, as torch.cat([upsampled A, B]) does.
  const conv = (la, lb) => `#version 300 es
precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler2D;
uniform sampler2DArray uA${lb ? ", uB" : ""}; uniform sampler2D uW;
uniform int uDil, uStride, uShift, uBase, uAct, uSkip, uLayer; uniform ivec2 uSize; uniform vec4 uBias;
out vec4 o;
vec4 W(int i){ return texelFetch(uW, ivec2(i & 2047, i >> 11), 0); }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 acc = uBias; int wi = uBase;
  for (int t = 0; t < 9; t++) {
    ivec2 q = p * uStride + (ivec2(t % 3, t / 3) - 1) * uDil;
    if (q.x < 0 || q.y < 0 || q.x >= uSize.x || q.y >= uSize.y) { wi += ${(la + lb) * 4}; continue; }
    for (int l = 0; l < ${la}; l++) { vec4 v = texelFetch(uA, ivec3(q >> uShift, l), 0);
      acc += vec4(dot(W(wi), v), dot(W(wi+1), v), dot(W(wi+2), v), dot(W(wi+3), v)); wi += 4; }
    ${lb ? `for (int l = 0; l < ${lb}; l++) { vec4 v = texelFetch(uB, ivec3(q, l), 0);
      acc += vec4(dot(W(wi), v), dot(W(wi+1), v), dot(W(wi+2), v), dot(W(wi+3), v)); wi += 4; }` : ""}
  }
  o = uAct == 1 ? acc / (1.0 + exp(-acc)) : acc;
  if (uSkip == 1) o += texelFetch(uA, ivec3(p, uLayer), 0);
}`;

  function floats16(half) {
    const out = new Float32Array(half.length);
    for (let i = 0; i < half.length; i++) {
      const h = half[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      out[i] = e === 0 ? s * f * 5.960464477539063e-8 : s * (1 + f / 1024) * Math.pow(2, e - 15);
    }
    return out;
  }

  class FractureModel {
    /** The settings and weights, from which one is made here or in break-worker.js. */
    static async read(base) {
      const ask = (name) => fetch(base + name).then((r) => { if (!r.ok) throw new Error(name + ": " + r.status); return r; });
      const [man, buf] = await Promise.all([ask("model.json").then((r) => r.json()), ask("model.bin").then((r) => r.arrayBuffer())]);
      return [man, floats16(new Uint16Array(buf))];
    }
    static async load(base) { return new FractureModel(...await FractureModel.read(base)); }

    constructor(man, weights) {
      this.man = man; this.depth = man.depth; CZ = man.hashZ;
      const canvas = self.document ? document.createElement("canvas") : new OffscreenCanvas(1, 1);     // a worker has no document
      const gl = this.gl = canvas.getContext("webgl2", { antialias: false, depth: false, alpha: false });
      if (!gl) throw new Error("WebGL2 is not available");
      if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("this GPU cannot draw to float textures");
      this.progs = new Map(); this.fbo = gl.createFramebuffer(); this.vao = gl.createVertexArray();
      const rows = Math.ceil(weights.length / 4 / 2048), data = new Float32Array(rows * 2048 * 4);
      data.set(weights.subarray(0, man.biasAt));
      this.bias = weights.subarray(man.biasAt);
      this.wtex = this._plain(gl.TEXTURE_2D);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 2048, rows);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 2048, rows, gl.RGBA, gl.FLOAT, data);
    }
    handles(material) { return !!this.man.luminance[material]; }

    _plain(target) {
      const gl = this.gl, t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE15);                          // a spare unit, so nothing in use is unbound
      gl.bindTexture(target, t);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(target, p, gl.NEAREST);
      return t;
    }
    _target(w, h, layers) {
      const gl = this.gl, t = this._plain(gl.TEXTURE_2D_ARRAY);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA32F, w, h, layers);
      this.made.push(t);
      return { t, w, h, layers };
    }
    _prog(key, source) {
      let p = this.progs.get(key);
      if (p) return p;
      const gl = this.gl, prog = gl.createProgram();
      for (const [type, text] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, source]]) {
        const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(prog, s);
      }
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      p = { prog, u: {} };
      for (let i = 0, n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS); i < n; i++) {
        const name = gl.getActiveUniform(prog, i).name; p.u[name] = gl.getUniformLocation(prog, name);
      }
      this.progs.set(key, p);
      return p;
    }
    _draw(out, layer) {
      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, out.t, 0, layer);
      gl.viewport(0, 0, out.w, out.h); gl.bindVertexArray(this.vao); gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    _bind(unit, target, t, where) {
      const gl = this.gl; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t); gl.uniform1i(where, unit);
    }

    /** Logarithm of the toughness of the slab, eight layers of four. */
    _toughness(a) {
      const gl = this.gl, { w, h, u0, v0, seed } = a, D = this.depth, [low, high] = this.man.luminance[a.material];
      // Dark veins are weak: brightness against the material's own range, blurred over 3 x 3 pixels.
      const dark = new Float32Array(w * h), seam = new Float32Array(w * h);
      for (let i = 0; i < w * h; i++) {
        const y = (0.299 * a.color[4 * i] + 0.587 * a.color[4 * i + 1] + 0.114 * a.color[4 * i + 2]) / 255;
        dark[i] = 1 - Math.min(1, Math.max(0, (y - low) / (high - low)));
      }
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let s = 0;
        for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
          s += dark[Math.min(h - 1, Math.max(0, y + j)) * w + Math.min(w - 1, Math.max(0, x + i))];
        }
        const t = Math.min(1, Math.max(0, (s / 9 - 0.4) / 0.4));
        seam[y * w + x] = 1 - 0.8 * t * t * (3 - 2 * t);
      }
      const p = this._prog("tough", FS_TOUGH);
      gl.useProgram(p.prog);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      const mod = (n, s) => n - Math.floor(n / s) * s;
      const lattice = (unit, name, level, s, grains) => {
        const cx = Math.floor(u0 / s), cy = Math.floor(v0 / s), pad = grains ? 1 : 0;
        const n = (start, count) => Math.floor((start + count - 1) / s) - Math.floor(start / s) + 2 + pad;
        const nx = n(u0, w), ny = n(v0, h), nz = n(0, D);
        const t = this._plain(gl.TEXTURE_3D); this.made.push(t);
        gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA32F, nx, ny, nz);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl.RGBA, gl.FLOAT,
          noiseVolume(seed, cx - pad, cy - pad, -pad, nx, ny, nz, grains ? 3 : 1, LEVEL + level));
        this._bind(unit, gl.TEXTURE_3D, t, p.u["u" + name]);
        gl.uniform2i(p.u["uO" + name], mod(u0, s), mod(v0, s));
      };
      GRAINS.forEach(([level, s], k) => lattice(k, "G" + k, level, s, true));
      FLAWS.forEach(([level, s], k) => lattice(4 + k, "F" + k, level, s, false));
      const st = this._plain(gl.TEXTURE_2D); this.made.push(st);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, w, h);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.FLOAT, seam);
      this._bind(7, gl.TEXTURE_2D, st, p.u.uSeam);
      gl.uniform1f(p.u.uDisorder, this.man.disorder); gl.uniform1f(p.u.uDepth, D);
      const s = a.strike;
      gl.uniform3f(p.u.uStrike, s ? s[0] - u0 : 0, s ? s[1] - v0 : 0, s ? s[2] : 0);
      const out = this._target(w, h, D / 4);
      for (let l = 0; l < D / 4; l++) { gl.uniform1i(p.u.uLayer, l); this._draw(out, l); }
      return out;
    }

    _conv(op, a, b, size, dil, stride, shift, act, skip) {
      const gl = this.gl, out = this._target(Math.ceil(size[0] / stride), Math.ceil(size[1] / stride), Math.ceil(op.cout / 4));
      const lb = b ? b.layers : 0, p = this._prog("c" + a.layers + "," + lb, conv(a.layers, lb));
      gl.useProgram(p.prog);
      this._bind(0, gl.TEXTURE_2D_ARRAY, a.t, p.u.uA);
      if (b) this._bind(1, gl.TEXTURE_2D_ARRAY, b.t, p.u.uB);
      this._bind(2, gl.TEXTURE_2D, this.wtex, p.u.uW);
      gl.uniform1i(p.u.uDil, dil); gl.uniform1i(p.u.uStride, stride); gl.uniform1i(p.u.uShift, shift);
      gl.uniform1i(p.u.uAct, act ? 1 : 0); gl.uniform1i(p.u.uSkip, skip ? 1 : 0); gl.uniform2i(p.u.uSize, size[0], size[1]);
      for (let l = 0; l < out.layers; l++) {
        const B = (k) => (4 * l + k < op.cout ? this.bias[op.b + 4 * l + k] : 0);
        gl.uniform4f(p.u.uBias, B(0), B(1), B(2), B(3));
        gl.uniform1i(p.u.uBase, op.w / 4 + l * 9 * (a.layers + lb) * 4); gl.uniform1i(p.u.uLayer, l);
        this._draw(out, l);
      }
      return out;
    }
    _read(target, layer) {
      const gl = this.gl, data = new Float32Array(target.w * target.h * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, target.t, 0, layer);
      gl.readPixels(0, 0, target.w, target.h, gl.RGBA, gl.FLOAT, data);
      return data;
    }

    /** Break one face.  color is RGBA bytes, row by row; w and h must be multiples of 4. */
    predict(a) {
      const { w, h } = a, D = this.depth, o = this.man.ops;
      if (w % 4 || h % 4) throw new Error("the sides of the face must be multiples of 4");
      if (!this.handles(a.material)) throw new Error("the network was not trained on " + a.material);
      this.made = [];
      const start = performance.now();
      const slab = this._toughness(a);
      const full = [w, h], half = [w / 2, h / 2], quarter = [w / 4, h / 4];
      const fine = this._conv(o.inp, slab, null, full, 1, 1, 0, true);
      const mid = this._conv(o.mid, this._conv(o.down1, fine, null, full, 1, 2, 0, true), null, half, 1, 1, 0, true);
      let x = this._conv(o.down2, mid, null, half, 1, 2, 0, true);
      this.man.dilations.forEach((d, k) => { x = this._conv(o["body" + k], x, null, quarter, d, 1, 0, true, true); });
      x = this._conv(o.up1, x, mid, half, 1, 1, 1, true);
      x = this._conv(o.up2, x, fine, full, 1, 1, 1, true);
      x = this._conv(o.out, x, null, full, 1, 1, 0, false);
      const raw = this._read(x, 0), height = new Float32Array(w * h);
      for (let i = 0; i < w * h; i++) height[i] = Math.min(D - 0.5, Math.max(0.5, D / 2 + raw[4 * i]));
      const tough = new Float32Array(D * w * h);                    // [pixel][layer], for the polish
      for (let l = 0; l < D / 4; l++) {
        const part = this._read(slab, l);
        for (let i = 0; i < w * h; i++) for (let k = 0; k < 4; k++) tough[i * D + 4 * l + k] = Math.exp(part[4 * i + k]);
      }
      const err = this.gl.getError();
      this.made.forEach((t) => this.gl.deleteTexture(t)); this.made = [];
      if (err) throw new Error("WebGL error 0x" + err.toString(16));
      const network = performance.now() - start;
      const steps = a.polish == null ? this.man.polish : a.polish;
      if (steps) lowerCost(height, tough, w, h, D, steps, 0.15);
      for (let i = 0; i < w * h; i++) height[i] -= D / 2;
      return { height, w, h, networkMs: network, polishMs: performance.now() - start - network };
    }
  }

  /** fracnet.lower_cost: Adam on the fracture energy of the surface, in place. */
  function lowerCost(z, tough, w, h, D, steps, rate) {
    const n = w * h, m = new Float32Array(n), v = new Float32Array(n), g = new Float32Array(n), c = new Float32Array(n);
    const scale = 1 / ((w - 1) * (h - 1)), top = D - 0.5;
    for (let s = 1; s <= steps; s++) {
      g.fill(0);
      for (let i = 0; i < n; i++) c[i] = Math.min(top, Math.max(0.5, z[i]));
      for (let y = 0; y < h - 1; y++) for (let x = 0; x < w - 1; x++) {
        const i = y * w + x, at = c[i] - 0.5, k = Math.min(D - 2, Math.floor(at)), t = at - k;
        const a0 = tough[i * D + k], a1 = tough[i * D + k + 1], cost = a0 * (1 - t) + a1 * t;
        const sx = c[i + 1] - c[i], sy = c[i + w] - c[i], area = Math.sqrt(1 + sx * sx + sy * sy), f = cost / area;
        g[i] += (a1 - a0) * area - f * (sx + sy); g[i + 1] += f * sx; g[i + w] += f * sy;
      }
      const b1 = 1 - Math.pow(0.9, s), b2 = 1 - Math.pow(0.999, s);
      for (let i = 0; i < n; i++) {
        const d = z[i] < 0.5 || z[i] > top ? 0 : g[i] * scale;
        m[i] = 0.9 * m[i] + 0.1 * d; v[i] = 0.999 * v[i] + 0.001 * d * d;
        z[i] -= rate * (m[i] / b1) / (Math.sqrt(v[i] / b2) + 1e-8);
      }
    }
    for (let i = 0; i < n; i++) z[i] = Math.min(top, Math.max(0.5, z[i]));
  }

  // The crack network (cracks.js) uses the same hash and the same weight format.
  global.FractureModel = Object.assign(FractureModel, { noiseVolume, floats16, lowerCost, setHash: (z) => { CZ = z; } });
})(window);
