/* Cutting demo.
 *
 * Slices a stored block of a 3D solid texture.  The blocks are listed in assets/cut/index.json and were
 * generated ahead of time.  Each block is two atlases of its z slices (color as JPEG, height as 8-bit
 * PNG), repacked into one RGBA 3D texture: rgb = color, a = height.
 *
 * A fragment shader ray casts the block.  A cut is one surface shared by the pieces on its two sides: its
 * signed distance from the cutting plane is (height - 0.5) * relief depth, with the height read at the
 * point projected onto the plane.  A saw cut has no relief, so it is the plane itself.  For a hammer cut
 * in stone the height is predicted here, by the fracture network (fracture.js), from the colors of that
 * face and from where and how hard the hammer lands.  In wood, and in browsers that cannot run the
 * network, it is the height stored in the block.
 *
 * The block can be cut up to four times.  Each cut splits one piece in two, so a piece is the block on
 * one chosen side of every cut that bounds it.  Pieces drawn from the same cut read the same surface,
 * so they fit together whatever the relief is, and a later cut ends where an earlier one passes.
 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const gate = $("cGate");
  if (!gate) return;

  const BASE = "assets/cut/";
  const FOV_TAN = Math.tan(16 * Math.PI / 180);   // half the vertical field of view
  const MAX_PIXELS = 1.5e6;                       // drawing-buffer budget, for integrated graphics
  const FILL = 0.88;                              // share of the view the block may fill
  const DEFAULTS = { gap: 6, open: 52, relief: null, yaw: 0.16, pitch: 0.42 };
  const MAXC = 4, MAXP = MAXC + 1;                // cuts and pieces: must match the shader
  const PLANES = [[0, 0], [8, 82], [68, 18], [-12, -42]];   // tilt and turn each new cut starts with
  const newCut = (k, tool, target) => ({ tilt: PLANES[k][0], turn: PLANES[k][1], pos: 0, tool, target, blow: [0.5, 0.5], power: 1, brk: null });
  const firstCut = () => newCut(0, "hammer", 0);
  const BREAK_SIZE = 512;                         // texels a side of the texture that holds one predicted break
  const BREAK_MARGIN = 24;                        // voxels predicted past the edge of the face
  const fmt = (n) => Math.round(n).toLocaleString("en-US");

  const VS = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

  const FS = `#version 300 es
precision highp float;
precision highp sampler3D;
const int MAXC = 4;                                  // cuts
const int MAXP = 5;                                  // pieces: every cut adds one
const int STEPS = 80;
precision highp sampler2DArray;
uniform sampler3D uVol;                              // the solid: what a cut exposes
uniform sampler2DArray uSkinTex;                     // the outside: six faces made by the 2D texture model
uniform vec3 uSkinFit;                               // the part of a skin cell each kind of face fills, and 0 if there is no skin
uniform vec3 uDim;                                   // voxels along x, y, z
uniform vec2 uRes, uTan;
uniform vec3 uCam, uRight, uUp, uFwd;
uniform vec3 uHalf, uHinge;
uniform int uNP;
uniform vec3 uCN[MAXC], uCT1[MAXC], uCT2[MAXC];      // each cut: its normal and two directions along its plane,
uniform float uCD[MAXC], uCR[MAXC];                  // its offset from the centre and its relief depth (0 for a saw cut)
uniform sampler2DArray uBreak;                       // heights the fracture network predicted, one layer per cut
uniform vec4 uBR[MAXC];                              // where that layer starts on the plane and its size in voxels, 0 if there is none
uniform vec3 uBlow[MAXC];                            // where the hammer landed, and 1 to mark it
uniform vec3 uBack;                                  // the page behind the block, or negative for the dark default
uniform mat3 uPRot[MAXP];                            // each piece: how it is turned,
uniform vec3 uPOff[MAXP];                            // how far it is pulled out,
uniform vec4 uPSide[MAXP];                           // and its side of each cut: -1, +1, or 0 where the cut does not bound it
uniform float uSkin, uLod, uVox;
uniform int uMode;
out vec4 o;

vec3 tc(vec3 p) { return vec3(p.x / uHalf.x, -p.y / uHalf.y, p.z / uHalf.z) * 0.5 + 0.5; }
float hgt(vec3 p) { return textureLod(uVol, tc(p), uLod).a; }
vec2 onCut(int c, vec3 p) { return vec2(dot(uCT1[c], p), dot(uCT2[c], p)) / uVox; }
// Height of the break of cut c over the point p of its plane: from the fracture network, or from the solid.
float cutH(int c, vec3 p) {
  vec4 b = uBR[c];
  if (b.z <= 0.0) return hgt(p);
  return textureLod(uBreak, vec3(clamp(onCut(c, p) - b.xy, vec2(0.5), b.zw - 0.5) / 512.0, float(c)), 0.0).r;
}

// Offset of p from the surface of cut c: negative on its first side, positive on its second.
float surf(int c, vec3 p) {
  float u = dot(uCN[c], p) - uCD[c];
  return u - (cutH(c, p - u * uCN[c]) - 0.5) * uCR[c];
}

// Whether p belongs to the piece with these sides.  Further than half the relief depth from a plane the
// answer needs no height, so only points near a cut cost a texture read.
bool inside(vec4 side, vec3 p) {
  for (int c = 0; c < MAXC; c++) {
    float s = side[c];
    if (s == 0.0) continue;
    float w = s * (dot(uCN[c], p) - uCD[c]), hr = 0.5 * uCR[c];
    if (w >= hr) continue;
    if (w <= -hr || s * surf(c, p) <= 0.0) return false;
  }
  return true;
}

// The cut whose surface p lies on, or -1.
int cutAt(vec4 side, vec3 p) {
  int best = -1; float least = 1e9;
  for (int c = 0; c < MAXC; c++) {
    if (side[c] == 0.0) continue;
    if (abs(dot(uCN[c], p) - uCD[c]) > 0.5 * uCR[c] + 2.0 * uVox) continue;
    float a = abs(surf(c, p));
    if (a < least) { least = a; best = c; }
  }
  return best;
}

// First point of one piece along a ray, in block coordinates.  cut is the cut whose face was hit, or -1
// for an outer face of the block.
bool trace(vec4 side, vec3 ro, vec3 rd, out float tHit, out vec3 p, out vec3 fn, out int cut) {
  tHit = 0.0; p = vec3(0.0); fn = vec3(0.0); cut = -1;
  vec3 inv = 1.0 / rd;
  vec3 a = (-uHalf - ro) * inv, b = (uHalf - ro) * inv;
  vec3 lo = min(a, b), hi = max(a, b);
  float t0 = max(max(lo.x, lo.y), lo.z), t1 = min(min(hi.x, hi.y), hi.z);
  if (t0 >= t1 || t0 <= 0.0) return false;
  fn = -sign(rd) * step(vec3(t0), lo);              // the box face the ray enters through

  // w is the distance from a cut's plane, counted positive into the piece.  Below -hr the point is surely
  // outside the piece and above +hr it is surely on the piece's side of that cut.  So along the ray the
  // piece can only begin between ts, where the ray has left every "surely outside" region, and te, where
  // it is surely inside every cut (or where it leaves the block, if that never happens).
  float ts = t0, tx = t1, sa = t0, sb = t1;
  for (int c = 0; c < MAXC; c++) {
    float s = side[c];
    if (s == 0.0) continue;
    float hr = 0.5 * uCR[c];
    float w0 = s * (dot(uCN[c], ro) - uCD[c]), dw = s * dot(uCN[c], rd);
    if (dw > 0.0) { ts = max(ts, (-hr - w0) / dw); sa = max(sa, (hr - w0) / dw); }
    else if (dw < 0.0) { tx = min(tx, (-hr - w0) / dw); sb = min(sb, (hr - w0) / dw); }
    else { if (w0 < -hr) return false; if (w0 < hr) sb = -1.0; }
  }
  if (ts >= tx) return false;
  bool closes = sa < sb;
  float te = closes ? sa : tx;

  if (inside(side, ro + rd * ts)) {                 // already inside where the piece can begin
    tHit = ts; p = ro + rd * ts;
    if (ts > t0) cut = cutAt(side, p);
    return true;
  }
  float span = max(te - ts, 0.0);
  int n = int(clamp(ceil(span / uVox), 1.0, float(STEPS)));
  float dt = span / float(n), tp = ts;
  for (int i = 1; i <= STEPS; i++) {
    if (i > n) break;
    float t = ts + dt * float(i);
    if (inside(side, ro + rd * t)) {
      float ta = tp, tb = t;
      for (int k = 0; k < 6; k++) {
        float tm = 0.5 * (ta + tb);
        if (inside(side, ro + rd * tm)) tb = tm; else ta = tm;
      }
      tHit = tb; p = ro + rd * tb; cut = cutAt(side, p); return true;
    }
    tp = t;
  }
  if (closes) { tHit = te; p = ro + rd * te; cut = cutAt(side, p); return true; }
  return false;
}

void main() {
  vec2 uv = gl_FragCoord.xy / uRes * 2.0 - 1.0;
  vec3 rd = normalize(uFwd + uv.x * uTan.x * uRight + uv.y * uTan.y * uUp);
  float best = 1e9, SG = 0.0; int CUT = -1; vec3 P = vec3(0.0), FN = vec3(0.0); mat3 R = mat3(1.0);
  for (int i = 0; i < MAXP; i++) {
    if (i >= uNP) break;
    mat3 rot = uPRot[i];
    mat3 back = transpose(rot);
    vec3 ro2 = back * (uCam - uHinge) + uHinge - uPOff[i];
    vec3 rd2 = back * rd;
    rd2 += 1e-6 * (vec3(1.0) - abs(sign(rd2)));
    float t; int cut; vec3 p, fn;
    if (trace(uPSide[i], ro2, rd2, t, p, fn, cut) && t < best) {
      best = t; P = p; FN = fn; CUT = cut; R = rot;
      SG = cut < 0 ? 0.0 : uPSide[i][cut];
    }
  }
  if (best > 1e8) {
    o = vec4(uBack.r >= 0.0 ? uBack : mix(vec3(0.040, 0.048, 0.045), vec3(0.078, 0.094, 0.087), 0.5 + 0.5 * uv.y), 1.0);
    return;
  }

  // Tangent frame of the face as seen from outside (A to the right, B up, N0 outward), and the factor k
  // that turns the height into elevation along N0.
  vec3 A, B, N0, q = P; float k;
  if (CUT >= 0) {
    vec3 n = uCN[CUT];
    q = P - (dot(n, P) - uCD[CUT]) * n; A = SG * uCT1[CUT]; B = uCT2[CUT]; N0 = -SG * n; k = -SG * uCR[CUT];
  } else {
    vec3 an = abs(FN);
    if (an.y > an.x && an.y > an.z) { N0 = vec3(0.0, sign(FN.y), 0.0); B = vec3(0.0, 0.0, -N0.y); }
    else if (an.x > an.z) { N0 = vec3(sign(FN.x), 0.0, 0.0); B = vec3(0.0, 1.0, 0.0); }
    else { N0 = vec3(0.0, 0.0, sign(FN.z)); B = vec3(0.0, 1.0, 0.0); }
    A = cross(B, N0);
    k = uSkin;                                      // shading only: the outer faces stay flat
  }
  float e = uVox * max(1.0, exp2(uLod));
  vec2 g = k / (2.0 * e) * (CUT >= 0
    ? vec2(cutH(CUT, q + A * e) - cutH(CUT, q - A * e), cutH(CUT, q + B * e) - cutH(CUT, q - B * e))
    : vec2(hgt(q + A * e) - hgt(q - A * e), hgt(q + B * e) - hgt(q - B * e)));
  vec3 ts = normalize(vec3(-g, 1.0));               // tangent-space normal, OpenGL convention
  vec3 N = R * normalize(ts.x * A + ts.y * B + ts.z * N0);

  vec4 tex = textureLod(uVol, tc(P), uLod);
  if (CUT < 0 && uSkinFit.z > 0.0) {
    // An outer face of the block: its color was made by the texture model when the object was made, and it
    // has no height.  Faces are stored in the order -x, +x, -y, +y, -z, +z.
    vec3 t = tc(P), an = abs(FN); vec2 st; float layer;
    if (an.y > an.x && an.y > an.z) { st = t.xz * uDim.xz; layer = FN.y > 0.0 ? 3.0 : 2.0; }
    else if (an.x > an.z) { st = t.zy * uDim.zy; layer = FN.x > 0.0 ? 1.0 : 0.0; }
    else { st = t.xy * uDim.xy; layer = FN.z > 0.0 ? 5.0 : 4.0; }
    tex = vec4(textureLod(uSkinTex, vec3(st / uSkinFit.xy, layer), uLod).rgb, 0.5);
  }
  // A key light from the upper left and a weaker fill from the right, both on the viewer's side,
  // so no face that can be seen is left in the dark.
  vec3 key = normalize(-0.45 * uRight + 0.60 * uUp - 0.66 * uFwd);
  vec3 fill = normalize(0.62 * uRight + 0.15 * uUp - 0.77 * uFwd);
  vec3 col;
  if (uMode == 0) col = tex.rgb * (0.28 + 0.66 * max(dot(N, key), 0.0) + 0.28 * max(dot(N, fill), 0.0));
  else if (uMode == 1) col = tex.rgb;
  else if (uMode == 2) col = vec3(CUT >= 0 ? cutH(CUT, q) : tex.a);
  else col = ts * 0.5 + 0.5;
  if (CUT >= 0 && uMode < 2 && uBlow[CUT].z > 0.0) {                 // a ring where the hammer landed
    col = mix(vec3(0.86, 0.16, 0.10), col, smoothstep(0.9, 1.7, abs(length(onCut(CUT, q) - uBlow[CUT].xy) - 5.0)));
  }
  o = vec4(col, 1.0);
}`;

  // ---- small vector helpers --------------------------------------------------------------------
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const add = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
  const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  function rotation(axis, angle) {                 // rows of the rotation matrix (Rodrigues)
    const [x, y, z] = axis, c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
    return [[c + t * x * x, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, c + t * y * y, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, c + t * z * z]];
  }
  const apply = (m, v) => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
  const columns = (m) => new Float32Array([m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]]);

  // ---- state -----------------------------------------------------------------------------------
  // Nothing here moves by itself: the picture changes only when a control does, so there is no motion to reduce.
  const canvas = $("cCanvas");
  let gl = null, prog = null, uni = {}, tex = null;
  let blocks = [], block = null, loading = null, half = [1, 1, 1], vox = 1, reliefMax = 0, loadToken = 0;
  const st = Object.assign({ mode: 0 }, DEFAULTS);
  let skinTex = null, skinFit = [1, 1, 0];        // the outside of the block, where index.json lists one
  let cuts = [firstCut()];                        // in the order they were made; the sliders move the last one
  const live = () => cuts[cuts.length - 1];
  let voxels = null;                              // the block's voxels, for the colors under a blow
  let net = null, netFailed = false, breakTex = null, breaking = 0;   // the fracture network, if this browser can run it
  const predicts = () => !!(net && block && net.handles(block.name));
  let view = null;                                // camera and layout of the last frame, for picking a piece
  let pending = 0, quick = false, settle = 0;

  function fail(message) {
    $("cApp").hidden = true; gate.hidden = false;
    $("cLoad").disabled = false; $("cLoad").textContent = "Try again";
    $("cErr").textContent = message;
  }
  const status = (text) => { $("cStatus").textContent = text; };

  // ---- WebGL -----------------------------------------------------------------------------------
  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || "shader did not compile");
    return s;
  }
  function initGL() {
    gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("this browser or device does not offer WebGL2, which the demo needs for 3D textures");
    prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(prog, 0, "aPos");
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) || "shader did not link");
    uni = {};
    for (let i = 0, n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS); i < n; i++) {
      const name = gl.getActiveUniform(prog, i).name;
      uni[name.replace(/\[0\]$/, "")] = gl.getUniformLocation(prog, name);   // arrays are listed as name[0]
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);   // one triangle over the view
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    tex = null; breakTex = null;
  }

  // ---- loading a block -------------------------------------------------------------------------
  async function fetchImage(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(url + " returned " + res.status);
    const blob = await res.blob();
    let image;
    if (self.createImageBitmap) {
      image = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    } else {
      image = await new Promise((ok, bad) => {
        const im = new Image(), src = URL.createObjectURL(blob);
        im.onload = () => { URL.revokeObjectURL(src); ok(im); };
        im.onerror = () => { URL.revokeObjectURL(src); bad(new Error("could not decode " + url)); };
        im.src = src;
      });
    }
    return { image, bytes: blob.size };
  }

  // Copy the two atlases, one slice at a time, into RGBA voxels (x fastest, then y, then z).
  async function pack(b, color, height, token) {
    const [W, H, D] = b.size, out = new Uint8Array(W * H * D * 4);
    const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
    const cx = cv.getContext("2d", { willReadFrequently: true });
    cx.globalCompositeOperation = "copy";
    for (let k = 0; k < D; k++) {
      const sx = (k % b.cols) * W, sy = Math.floor(k / b.cols) * H, off = k * W * H * 4;
      cx.drawImage(color, sx, sy, W, H, 0, 0, W, H);
      out.set(cx.getImageData(0, 0, W, H).data, off);
      cx.drawImage(height, sx, sy, W, H, 0, 0, W, H);
      const hd = cx.getImageData(0, 0, W, H).data;
      for (let i = 0; i < W * H; i++) out[off + 4 * i + 3] = hd[4 * i];
      if (k % 24 === 23) {                           // let the page breathe on large blocks
        status("Unpacking " + b.label + ": slice " + (k + 1) + " of " + D);
        await new Promise((r) => setTimeout(r));
        if (token !== loadToken) return null;
      }
    }
    return out;
  }

  function checkBlock(b) {
    const ok = b && Array.isArray(b.size) && b.size.length === 3 && b.size.every((n) => Number.isInteger(n) && n > 0) &&
      Number.isInteger(b.cols) && Number.isInteger(b.rows) && b.cols * b.rows >= b.size[2] && b.color && b.height &&
      (!b.skin || (b.skin.file && Array.isArray(b.skin.cell) && b.skin.cell.length === 2 &&
        b.skin.cell.every((n) => Number.isInteger(n) && n > 0)));
    if (!ok) throw new Error("the entry for " + ((b && b.name) || "a block") + " in index.json is incomplete");
  }

  const press = (name) => document.querySelectorAll("#cBlocks button").forEach((o) => o.setAttribute("aria-pressed", o.dataset.name === name));

  async function loadBlock(b) {
    const token = ++loadToken;
    loading = b.name;
    press(b.name);
    status("Downloading " + b.label + "…");
    try {
      checkBlock(b);
      const [W, H, D] = b.size, limit = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
      if (Math.max(W, H, D) > limit) throw new Error("this GPU takes 3D textures up to " + limit + " voxels a side");
      const [c, h, k] = await Promise.all([fetchImage(BASE + b.color), fetchImage(BASE + b.height),
        b.skin ? fetchImage(BASE + b.skin.file) : null]);
      if (token !== loadToken) return;
      if (k && (k.image.width !== 2 * b.skin.cell[0] || k.image.height !== 3 * b.skin.cell[1])) {
        throw new Error("the outside of " + b.label + " does not match the size in index.json");
      }
      for (const im of [c.image, h.image]) {
        if (im.width !== b.cols * W || im.height !== b.rows * H) throw new Error("an atlas of " + b.label + " does not match the size in index.json");
      }
      const packed = await pack(b, c.image, h.image, token);
      if (!packed || token !== loadToken) return;
      await loadNet();
      if (token !== loadToken) return;
      voxels = packed;
      if (c.image.close) { c.image.close(); h.image.close(); }

      if (!tex) tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, W, H, D, 0, gl.RGBA, gl.UNSIGNED_BYTE, voxels);
      gl.generateMipmap(gl.TEXTURE_3D);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      for (const wrap of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, wrap, gl.CLAMP_TO_EDGE);
      storeSkin(b, k && k.image);
      if (k && k.image.close) k.image.close();
      const err = gl.getError();
      if (err) throw new Error("WebGL error 0x" + err.toString(16) + " while storing the block");

      block = b; loading = null;
      const big = Math.max(W, H, D);
      half = [W / big, H / big, D / big]; vox = 2 / big;       // the longest side spans -1..1
      reliefMax = Math.round(RELIEF_CAP * big);                // relief depth is set in voxels
      $("cRelief").max = reliefMax;
      st.relief = startRelief(b);                              // a property of the material: set it per block
      cuts.forEach((k) => { k.brk = null; });
      $("cRelief").value = st.relief;
      $("cSize").textContent = W + " × " + H + " × " + D + " voxels · " + ((c.bytes + h.bytes + (k ? k.bytes : 0)) / 1e6).toFixed(1) + " MB";
      $("cGen").textContent = "cut faces: split model, " + (b.params > 0 ? (b.params / 1e6).toFixed(2) + " M parameters" : "size not given") +
        (b.steps > 0 ? ", step " + fmt(b.steps) : "") + " · outside: " +
        (b.skin ? "texture model" + (b.skin.params > 0 ? ", " + (b.skin.params / 1e6).toFixed(2) + " M parameters" : "") : "the same model") +
        (predicts() ? " · breaks: fracture network, " + (net.man.params / 1e6).toFixed(2) + " M parameters, running here" : "");
      const note = $("cBlockNote");
      note.hidden = !b.note || predicts(); note.textContent = b.note || "";
      status("");
      refresh();
    } catch (e) {
      if (token !== loadToken) return;
      loading = null;
      const why = "Could not load " + b.label + ": " + (e && e.message ? e.message : e) + ".";
      if (block) { status(why + " Still showing " + block.label + "."); press(block.name); }
      else { status(""); fail(why); }
    }
  }

  // The outside: six cells of one image become the six layers of an array texture.  A block without one
  // gets a single blank layer and the shader falls back to the solid's own color.
  function storeSkin(b, image) {
    if (!skinTex) skinTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, skinTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (!image) {
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
      skinFit = [1, 1, 0];
    } else {
      const [cw, ch] = b.skin.cell;
      const canvas2 = document.createElement("canvas");
      canvas2.width = 2 * cw; canvas2.height = 3 * ch;
      const ctx = canvas2.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(image, 0, 0);
      const layers = new Uint8Array(6 * cw * ch * 4);
      for (let i = 0; i < 6; i++) layers.set(ctx.getImageData((i % 2) * cw, (i >> 1) * ch, cw, ch).data, i * cw * ch * 4);
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, cw, ch, 6, 0, gl.RGBA, gl.UNSIGNED_BYTE, layers);
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      skinFit = [cw, ch, 1];
    }
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, image ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, image ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.activeTexture(gl.TEXTURE0);
  }

  // ---- breaking stone: the fracture network -------------------------------------------------------
  async function loadNet() {
    if (net || netFailed || !self.FractureModel) return;
    status("Downloading the fracture network…");
    try { net = await FractureModel.load("assets/fracture/"); }
    catch (e) { netFailed = true; console.warn("The fracture network does not run here, so breaks keep the stored relief.", e); }
  }

  // The face cut k exposes, as a window of its plane in voxels: [u0, v0, width, height].
  function faceWindow(k, geo, pieces) {
    const g = geo[k], lower = pieces[cuts[k].target].filter(([j]) => j < k);
    const rim = cornersOf(planesOf(lower, geo).concat([[g.n, g.d], [[-g.n[0], -g.n[1], -g.n[2]], -g.d]]));
    if (!rim.length) return null;
    const us = rim.map((p) => dot(p, g.t1) / vox), vs = rim.map((p) => dot(p, g.t2) / vox);
    const u0 = Math.floor(Math.min.apply(null, us)), v0 = Math.floor(Math.min.apply(null, vs));
    return [u0, v0, Math.ceil(Math.max.apply(null, us)) - u0, Math.ceil(Math.max.apply(null, vs)) - v0];
  }
  const planeKey = (c, g) => [block.name, c.tilt, c.turn, g.d.toFixed(5)].join(",");
  const blowKey = (c) => c.blow[0].toFixed(3) + "," + c.blow[1].toFixed(3) + "," + c.power;

  // Predict every break that is out of date.  It runs once the controls rest: until then the face is flat.
  function breakFaces() {
    breaking = 0;
    if (!predicts() || gl.isContextLost()) return;
    const { geo, pieces } = layout();
    let spent = 0;
    for (let k = 0; k < cuts.length; k++) {
      const c = cuts[k], g = geo[k], plane = planeKey(c, g);
      if (c.tool === "saw" || (c.brk && c.brk.plane === plane && c.brk.blow === blowKey(c))) continue;
      const face = faceWindow(k, geo, pieces);
      if (!face) continue;
      const u0 = face[0] - BREAK_MARGIN, v0 = face[1] - BREAK_MARGIN, even = (n) => Math.min(BREAK_SIZE, Math.ceil((n + 2 * BREAK_MARGIN) / 4) * 4);
      const w = even(face[2]), h = even(face[3]), color = new Uint8Array(w * h * 4), [W, H, D] = block.size;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const p = add(add(add([0, 0, 0], g.n, g.d), g.t1, (u0 + x + 0.5) * vox), g.t2, (v0 + y + 0.5) * vox);
        const at = (t, n) => Math.min(n - 1, Math.max(0, Math.floor((t * 0.5 + 0.5) * n)));
        const i = 4 * ((at(p[2] / half[2], D) * H + at(-p[1] / half[1], H)) * W + at(p[0] / half[0], W)), j = 4 * (y * w + x);
        color[j] = voxels[i]; color[j + 1] = voxels[i + 1]; color[j + 2] = voxels[i + 2]; color[j + 3] = 255;
      }
      const strike = [face[0] + c.blow[0] * face[2], face[1] + c.blow[1] * face[3], c.power];
      let seed = 7;                                    // the grains inside the stone are fixed by where the cut runs
      for (const ch of plane) seed = (Math.imul(seed, 31) + ch.charCodeAt(0)) >>> 0;
      let out;
      try { out = net.predict({ color, w, h, material: block.name, seed, u0, v0, strike }); }
      catch (e) { net = null; netFailed = true; console.warn(e); status("The fracture network stopped, so breaks use the stored relief."); break; }
      const data = new Float32Array(w * h);
      for (let i = 0; i < data.length; i++) data[i] = out.height[i] / net.depth + 0.5;
      gl.activeTexture(gl.TEXTURE2);
      if (!breakTex) {
        breakTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex);
        gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R16F, BREAK_SIZE, BREAK_SIZE, MAXC);
        for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, f, gl.LINEAR);
        for (const t of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, t, gl.CLAMP_TO_EDGE);
      }
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, k, w, h, 1, gl.RED, gl.FLOAT, data);
      gl.activeTexture(gl.TEXTURE0);
      c.brk = { plane, blow: blowKey(c), at: [u0, v0, w, h], face, strike };
      spent += out.networkMs + out.polishMs;
      status("The network broke this face in " + Math.round(out.networkMs + out.polishMs) + " ms (" + w + " × " + h + " voxels). Click the broken face to hit it somewhere else.");
    }
    if (spent) { labels(); draw(false); }
  }
  function breakSoon() {
    if (!predicts()) return;
    clearTimeout(breaking);
    breaking = setTimeout(breakFaces, 180);
  }

  // ---- geometry of the cuts ---------------------------------------------------------------------
  const boxPlanes = () => [[[1, 0, 0], half[0]], [[-1, 0, 0], half[0]], [[0, 1, 0], half[1]], [[0, -1, 0], half[1]],
                           [[0, 0, 1], half[2]], [[0, 0, -1], half[2]]];
  // The half-spaces n . p <= limit that bound a piece, with every cut taken as its flat plane.
  const planesOf = (sides, geo) => boxPlanes().concat(sides.map(([k, sg]) =>
    [[-sg * geo[k].n[0], -sg * geo[k].n[1], -sg * geo[k].n[2]], -sg * geo[k].d]));
  // Corners of such a region: the points where three of the planes meet and no half-space is violated.
  function cornersOf(planes) {
    const out = [];
    for (let i = 0; i < planes.length; i++) for (let j = i + 1; j < planes.length; j++) for (let k = j + 1; k < planes.length; k++) {
      const a = planes[i][0], b = planes[j][0], c = planes[k][0], bc = cross(b, c), det = dot(a, bc);
      if (Math.abs(det) < 1e-7) continue;
      const p = add(add(add([0, 0, 0], bc, planes[i][1] / det), cross(c, a), planes[j][1] / det), cross(a, b), planes[k][1] / det);
      if (planes.every(([n, limit]) => dot(n, p) <= limit + 1e-6)) out.push(p);
    }
    return out;
  }

  // The pieces the cuts leave.  Each cut splits one piece: the part below its plane keeps that piece's
  // number and the part above gets the next free one.  A piece is the list of [cut, side] that bound it.
  function layout() {
    const geo = [], pieces = [[]];
    for (let k = 0; k < cuts.length; k++) {
      const c = cuts[k];
      c.target = Math.max(0, Math.min(c.target, pieces.length - 1));
      const tilt = c.tilt * Math.PI / 180, turn = c.turn * Math.PI / 180;
      const n = [Math.cos(tilt) * Math.cos(turn), Math.sin(tilt), Math.cos(tilt) * Math.sin(turn)];
      const t1 = norm(cross(n, [0, 1, 0])), t2 = cross(t1, n);
      // The plane passes through the piece it cuts: the position slider moves it between the piece's ends.
      let lo = 1e9, hi = -1e9;
      for (const p of cornersOf(planesOf(pieces[c.target], geo))) { const v = dot(n, p); lo = Math.min(lo, v); hi = Math.max(hi, v); }
      if (lo > hi) lo = hi = 0;
      const d = (lo + hi) / 2 + c.pos / 100 * 0.9 * (hi - lo) / 2;
      // A saw leaves the face flat.  A hammer leaves the break the network predicts for this face, or the
      // solid's own relief where the network does not apply.  Same plane, same color either way.
      const g = { n, t1, t2, d, relief: c.tool === "saw" ? 0 : st.relief * vox, brk: null };
      if (g.relief && predicts()) {
        if (c.brk && c.brk.plane === planeKey(c, g)) g.brk = c.brk; else g.relief = 0;
      }
      geo.push(g);
      const base = pieces[c.target];
      pieces[c.target] = base.concat([[k, -1]]);
      pieces.push(base.concat([[k, 1]]));
    }
    return { geo, pieces };
  }

  // The piece with the most material, counted on a coarse grid of points.  A new cut starts there.
  function largestPiece() {
    const { geo, pieces } = layout();
    let best = 0, most = -1;
    pieces.forEach((sides, i) => {
      const planes = planesOf(sides, geo);
      let count = 0;
      for (let a = 0; a < 9; a++) for (let b = 0; b < 9; b++) for (let c = 0; c < 9; c++) {
        const p = [((a + 0.5) / 4.5 - 1) * half[0], ((b + 0.5) / 4.5 - 1) * half[1], ((c + 0.5) / 4.5 - 1) * half[2]];
        if (planes.every(([n, limit]) => dot(n, p) <= limit)) count++;
      }
      if (count > most) { most = count; best = i; }
    });
    return best;
  }

  function scene() {
    const { geo, pieces } = layout();
    const first = geo[0], gap = st.gap / 100, open = st.open * Math.PI / 180;
    // The outer faces are lit with half the relief of a surface map.  A height that stands for a break
    // says nothing about faces that were never broken, so those are lit flat.
    const skin = block && (block.skin || block.reliefSource === "fracture") ? 0 : 0.5 * st.relief * vox;
    // The two sides of the first cut open like a book towards +t1, hinged on the far end of that cut.
    const rotA = rotation(first.t2, -open), rotB = rotation(first.t2, open);
    const rim = cornersOf(boxPlanes().concat([[first.n, first.d], [[-first.n[0], -first.n[1], -first.n[2]], -first.d]]));
    const far = rim.length ? Math.min.apply(null, rim.map((p) => dot(p, first.t1))) : 0;
    const hinge = add(add([0, 0, 0], first.n, first.d), first.t1, far);
    // Every piece moves away from each of its cuts by half the gap, so pieces on the two sides of a cut part.
    const parts = pieces.map((sides) => {
      let off = [0, 0, 0];
      for (const [k, sg] of sides) off = add(off, geo[k].n, sg * gap / 2);
      return { sides, off, rot: sides[0][1] < 0 ? rotA : rotB, planes: planesOf(sides, geo) };
    });

    // Where the corners are drawn, to aim and fit the camera.  Relief can reach past a plane by the bulge.
    const bulge = reliefMax * vox / 2, pts = [];
    for (const part of parts) {
      const place = (p) => add(apply(part.rot, add(add(p, part.off, 1), hinge, -1)), hinge, 1);
      for (const p of cornersOf(part.planes)) {
        pts.push(place(p));
        for (const [k, sg] of part.sides) {
          if (Math.abs(dot(geo[k].n, p) - geo[k].d) < 1e-4) pts.push(place(add(p, geo[k].n, -sg * bulge)));
        }
      }
    }
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const p of pts) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
    const centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    return { geo, parts, hinge, skin, centre, pts };
  }

  // What is drawn under a point of the page: the piece, or -1, and if it shows a cut face there, that cut
  // and the point of its plane in voxels.  Cuts count as their flat planes here.
  function pick(x, y) {
    const none = { piece: -1, cut: -1 };
    if (!view) return none;
    const r = canvas.getBoundingClientRect();
    if (!r.width || !r.height) return none;
    const u = (x - r.left) / r.width * 2 - 1, v = 1 - (y - r.top) / r.height * 2;
    const rd = norm(add(add(view.fwd, view.right, u * FOV_TAN * view.aspect), view.up, v * FOV_TAN));
    let best = 1e9, hit = none;
    view.s.parts.forEach((part, i) => {
      const m = part.rot, back = [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]];
      const ro = add(add(apply(back, add(view.cam, view.s.hinge, -1)), view.s.hinge, 1), part.off, -1), d = apply(back, rd);
      let t0 = 0, t1 = 1e9, through = -1;
      for (let j = 0; j < part.planes.length; j++) {
        const [n, limit] = part.planes[j], den = dot(n, d), num = limit - dot(n, ro);
        if (den > 1e-9) t1 = Math.min(t1, num / den);
        else if (den < -1e-9) { if (num / den > t0) { t0 = num / den; through = j; } }
        else if (num < 0) return;
      }
      if (t0 < t1 && t0 < best) {
        best = t0; hit = { piece: i, cut: -1 };
        if (through >= 6) {                            // the six faces of the block come first
          const k = part.sides[through - 6][0], p = add(ro, d, t0), g = view.s.geo[k];
          hit = { piece: i, cut: k, u: dot(p, g.t1) / vox, v: dot(p, g.t2) / vox };
        }
      }
    });
    return hit;
  }

  // ---- drawing ---------------------------------------------------------------------------------
  function draw(fast) {
    quick = quick || !!fast;
    if (pending) return;
    pending = requestAnimationFrame(() => {
      pending = 0;
      const wasQuick = quick; quick = false;
      render(wasQuick ? 0.75 : 1);
      clearTimeout(settle);
      if (wasQuick) settle = setTimeout(() => draw(false), 160);   // sharpen once the input rests
    });
  }

  function render(quality) {
    if (!gl || !block || gl.isContextLost()) return;
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (!cw || !ch) return;
    let scale = Math.min(2, Math.max(1.5, window.devicePixelRatio || 1));
    scale = Math.min(scale, Math.sqrt(MAX_PIXELS / (cw * ch))) * quality;
    const bw = Math.max(1, Math.round(cw * scale)), bh = Math.max(1, Math.round(ch * scale));
    if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }

    const s = scene(), aspect = bw / bh;
    const dir = [Math.sin(st.yaw) * Math.cos(st.pitch), Math.sin(st.pitch), Math.cos(st.yaw) * Math.cos(st.pitch)];
    const fwd = [-dir[0], -dir[1], -dir[2]], right = norm(cross(fwd, [0, 1, 0])), up = cross(right, fwd);
    let dist = 0;                                    // the nearest camera that keeps every corner in view
    for (const p of s.pts) {
      const v = add(p, s.centre, -1), near = dot(v, dir);
      dist = Math.max(dist, Math.abs(dot(v, right)) / (FOV_TAN * aspect * FILL) + near,
                            Math.abs(dot(v, up)) / (FOV_TAN * FILL) + near);
    }
    const cam = add(s.centre, dir, dist);
    const lod = Math.min(4, Math.max(0, Math.log2(2 * dist * FOV_TAN / bh / vox)));
    view = { cam, right, up, fwd, aspect, s };

    gl.viewport(0, 0, bw, bh);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.uniform1i(uni.uVol, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D_ARRAY, skinTex);
    gl.uniform1i(uni.uSkinTex, 1); gl.activeTexture(gl.TEXTURE0);
    gl.uniform3fv(uni.uSkinFit, skinFit); gl.uniform3fv(uni.uDim, block.size);
    gl.uniform2f(uni.uRes, bw, bh); gl.uniform2f(uni.uTan, FOV_TAN * aspect, FOV_TAN);
    gl.uniform3fv(uni.uCam, cam); gl.uniform3fv(uni.uRight, right); gl.uniform3fv(uni.uUp, up); gl.uniform3fv(uni.uFwd, fwd);
    const CN = new Float32Array(MAXC * 3), CT1 = new Float32Array(MAXC * 3), CT2 = new Float32Array(MAXC * 3);
    const CD = new Float32Array(MAXC), CR = new Float32Array(MAXC);
    const BR = new Float32Array(MAXC * 4), Blow = new Float32Array(MAXC * 3);
    s.geo.forEach((g, k) => { if (g.brk) { BR.set(g.brk.at, 4 * k); Blow.set([g.brk.strike[0], g.brk.strike[1], 1], 3 * k); } });
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex); gl.uniform1i(uni.uBreak, 2); gl.activeTexture(gl.TEXTURE0);
    gl.uniform4fv(uni.uBR, BR); gl.uniform3fv(uni.uBlow, Blow);
    gl.uniform3fv(uni.uBack, canvas.dataset.paper ? [1, 1, 1] : [-1, -1, -1]);
    s.geo.forEach((g, k) => { CN.set(g.n, 3 * k); CT1.set(g.t1, 3 * k); CT2.set(g.t2, 3 * k); CD[k] = g.d; CR[k] = g.relief; });
    const PRot = new Float32Array(MAXP * 9), POff = new Float32Array(MAXP * 3), PSide = new Float32Array(MAXP * 4);
    s.parts.forEach((part, i) => {
      PRot.set(columns(part.rot), 9 * i); POff.set(part.off, 3 * i);
      for (const [k, sg] of part.sides) PSide[4 * i + k] = sg;
    });
    gl.uniform3fv(uni.uHalf, half); gl.uniform3fv(uni.uHinge, s.hinge); gl.uniform1i(uni.uNP, s.parts.length);
    gl.uniform3fv(uni.uCN, CN); gl.uniform3fv(uni.uCT1, CT1); gl.uniform3fv(uni.uCT2, CT2);
    gl.uniform1fv(uni.uCD, CD); gl.uniform1fv(uni.uCR, CR);
    gl.uniformMatrix3fv(uni.uPRot, false, PRot); gl.uniform3fv(uni.uPOff, POff); gl.uniform4fv(uni.uPSide, PSide);
    gl.uniform1f(uni.uSkin, s.skin);
    gl.uniform1f(uni.uLod, lod); gl.uniform1f(uni.uVox, vox); gl.uniform1i(uni.uMode, st.mode);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // ---- controls --------------------------------------------------------------------------------
  // The first view of a block uses its own depth, so it does not exaggerate.  b.relief is the voxels of depth
  // that the full height range stands for: measured from the photographed normal map (reliefSource "photo"),
  // or the depth of the simulated break the height was trained on ("fracture").  A material measured as
  // flat starts flat, because its height is then only noise.
  const RELIEF_CAP = 0.24;                                     // deepest relief on screen, as a share of the longest side
  function startRelief(b) {
    if (net && net.handles(b.name)) return net.depth;          // a predicted break spans the slab it was computed in
    const big = Math.max.apply(null, b.size);
    const own = Number.isFinite(b.relief) ? Math.abs(b.relief) : 0.07 * big;
    return Math.min(Math.round(own), Math.round(RELIEF_CAP * big));
  }
  // The first three sliders move the latest cut.  The others belong to the whole view.
  const SLIDERS = [["cTilt", "tilt", 1], ["cTurn", "turn", 1], ["cPos", "pos", 1], ["cBlow", "power", 1], ["cGap", "gap", 0], ["cOpen", "open", 0], ["cRelief", "relief", 0]];
  function labels() {
    const c = live(), n = cuts.length;
    $("cTiltV").textContent = c.tilt + "°"; $("cTurnV").textContent = c.turn + "°";
    $("cPosV").textContent = (c.pos > 0 ? "+" : "") + c.pos + "%";
    $("cGapV").textContent = st.gap + "%"; $("cOpenV").textContent = st.open + "°";
    const broken = cuts.some((k) => k.tool !== "saw");            // the relief belongs to the hammer cuts
    $("cReliefV").textContent = broken ? st.relief + " vox" : "flat";
    const blow = predicts() && c.tool !== "saw";
    $("cBlowV").textContent = blow ? c.power + "×" : "not used";
    $("cBlow").disabled = !blow;
    $("cRelief").disabled = !broken;
    const own = block && Number.isFinite(block.relief) ? Math.abs(block.relief) : null;
    const simulated = block && block.reliefSource === "fracture";
    $("cReliefOut").textContent = !broken ? "flat · a saw cut has no relief" : st.relief + " voxels on screen · " +
      (predicts() ? net.depth + " is true scale" : own == null ? "not measured" : simulated ? "about " + Math.round(own) + " in the simulated break"
        : own < 0.5 ? "under 1 voxel measured" : "about " + Math.round(own) + " measured");
    $("cCutInfo").textContent = (n === 1 ? "1 cut" : n + " cuts") + " (" + cuts.map((k) => k.tool).join(", ") + ") · " +
      (n + 1) + " pieces" + (n > 1 ? " · the sliders and the tool move cut " + n + " · click the outside of a piece to cut that one instead" : "") +
      (predicts() && broken ? " · click a broken face to move the blow" : "");
    $("cAgain").disabled = n >= MAXC; $("cOther").disabled = n < 2; $("cUndo").disabled = n < 2;
  }
  function syncSliders() {
    for (const [id, key, onCut] of SLIDERS) $(id).value = (onCut ? live() : st)[key];
    document.querySelectorAll("[data-ctool]").forEach((o) => o.setAttribute("aria-pressed", o.dataset.ctool === live().tool));
  }
  const refresh = () => { syncSliders(); labels(); draw(false); breakSoon(); };
  // Move the latest cut to another piece.  Pieces are numbered as layout() numbers them, so the last one
  // is the upper part of the latest cut and stands for the piece that cut already goes through.
  function retarget(piece) {
    const c = live(), n = cuts.length;
    if (n < 2 || piece < 0) return;
    const target = piece === n ? c.target : piece;
    if (target === c.target) return;
    c.target = target; refresh();
  }

  function wire() {
    for (const [id, key, onCut] of SLIDERS) {
      $(id).addEventListener("input", (e) => { (onCut ? live() : st)[key] = +e.target.value; labels(); draw(true); if (onCut) breakSoon(); });
    }
    document.querySelectorAll("[data-cview]").forEach((b) => b.addEventListener("click", () => {
      st.mode = +b.dataset.cview;
      document.querySelectorAll("[data-cview]").forEach((o) => o.setAttribute("aria-pressed", o === b));
      draw(false);
    }));
    document.querySelectorAll("[data-ctool]").forEach((b) => b.addEventListener("click", () => {
      live().tool = b.dataset.ctool;
      refresh();
    }));
    $("cAgain").addEventListener("click", () => {
      if (cuts.length >= MAXC) return;
      cuts.push(newCut(cuts.length, live().tool, largestPiece()));
      st.gap = Math.max(st.gap, 14);                 // far enough apart to see the new faces
      refresh();
    });
    $("cOther").addEventListener("click", () => { if (cuts.length > 1) { live().target = (live().target + 1) % cuts.length; refresh(); } });
    $("cUndo").addEventListener("click", () => { if (cuts.length > 1) { cuts.pop(); refresh(); } });
    $("cReset").addEventListener("click", () => {
      Object.assign(st, DEFAULTS, { relief: block ? startRelief(block) : null });
      cuts = [firstCut()];
      refresh();
    });
    $("cClose").addEventListener("click", () => { st.gap = 0; st.open = 0; refresh(); });

    let drag = null;
    const orbit = (dyaw, dpitch) => {
      st.yaw += dyaw; st.pitch = Math.max(-1.45, Math.min(1.45, st.pitch + dpitch)); draw(true);
    };
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, moved: 0 }; canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag = { x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(dx) + Math.abs(dy) };
      if (drag.moved > 4) orbit(-dx * 0.008, dy * 0.008);          // a press that does not move is a click
    });
    const release = () => { drag = null; canvas.classList.remove("drag"); };
    canvas.addEventListener("pointerup", (e) => {
      const click = drag && drag.moved <= 4;
      release();
      if (!click) return;
      const hit = pick(e.clientX, e.clientY), c = cuts[hit.cut];
      if (c && c.brk && c.tool !== "saw" && predicts()) {          // a click on a break is a new blow there
        const [u0, v0, w, h] = c.brk.face, share = (t) => Math.min(1, Math.max(0, t));
        c.blow = [share((hit.u - u0) / w), share((hit.v - v0) / h)];
        refresh();
      } else retarget(hit.piece);
    });
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("keydown", (e) => {
      const step = 0.09, move = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
      if (move) { e.preventDefault(); orbit(move[0], move[1]); }
    });
    if (self.ResizeObserver) new ResizeObserver(() => draw(false)).observe(canvas);
    else addEventListener("resize", () => draw(false));

    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); status("The browser took the graphics context away. Waiting for it to come back…"); });
    canvas.addEventListener("webglcontextrestored", () => {
      try { initGL(); } catch (e) { fail(e.message); return; }
      const again = block; block = null;
      if (again) loadBlock(again);
    });
  }

  // ---- start -----------------------------------------------------------------------------------
  let wired = false;
  $("cLoad").addEventListener("click", async () => {
    const btn = $("cLoad");
    btn.disabled = true; btn.textContent = "Loading…"; $("cErr").textContent = "";
    try {
      if (!gl) initGL();
      const res = await fetch(BASE + "index.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("the list of blocks returned " + res.status);
      blocks = ((await res.json()).blocks || []).filter((b) => b && b.name);
      if (!blocks.length) throw new Error("no block has been published yet");
      const row = $("cBlocks");
      row.textContent = "";
      for (const b of blocks) {
        b.label = b.label || b.name;
        const el = document.createElement("button");
        el.type = "button"; el.dataset.name = b.name; el.textContent = b.label; el.setAttribute("aria-pressed", "false");
        el.addEventListener("click", () => {
          if (loading === b.name) return;
          if (!block || block.name !== b.name) { loadBlock(b); return; }
          if (loading) { loadToken++; loading = null; press(b.name); status(""); }   // back to the block on screen
        });
        row.appendChild(el);
      }
      if (!wired) { wire(); wired = true; }
      gate.hidden = true; $("cApp").hidden = false;
      syncSliders();
      await loadBlock(blocks[0]);
    } catch (e) {
      fail("Could not start the cutting demo: " + (e && e.message ? e.message : e) + ".");
    }
  });
})();
