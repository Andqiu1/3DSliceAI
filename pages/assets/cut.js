/* Cutting and breaking demo.
 *
 * Takes apart a stored block of a 3D solid texture.  The blocks are listed in assets/cut/index.json and
 * were generated ahead of time.  Each block is two atlases of its z slices (color as JPEG, height as 8-bit
 * PNG), repacked into one RGBA 3D texture: rgb = color, a = height.
 *
 * A click is a hammer blow.  Cracks start at that point and run outward and down through the block, in the
 * directions where the stone under the blow is weakest, so a blow leaves two to four pieces that meet at
 * the point.  Each crack is a surface given as a height over a plane through the blow: a bend where two
 * cracks leave the point at an angle, a slow wander, and the break itself.  In marble and dark rock the
 * break is predicted here by the fracture network (fracture.js).  Wood splits along its grain and takes the
 * relief stored in the block, and so does stone in a browser that cannot run the network.  A saw cut is a
 * flat plane.
 *
 * A fragment shader ray casts the pieces.  A piece is the block on one chosen side of every surface that
 * bounds it.  The pieces on the two sides of a crack read the same heights, so they fit together.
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
  const DEFAULTS = { open: 60, yaw: 0.42, pitch: 0.46 };
  const MAXC = 6, MAXP = MAXC + 1;                // surfaces and pieces: must match the shader
  const PLANES = [[0, 0], [8, 82], [68, 18], [-12, -42], [30, 60], [-50, 10]];   // tilt and turn of each new saw cut
  const GRAIN = { pine: [1, 0, 0] };              // wood splits along this direction
  const WINDOW = 512, MARGIN = 24;                // texels a side that hold one crack; voxels computed past its edge
  const RELIEF_CAP = 0.24;                        // deepest stored relief, as a share of the longest side
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const fmt = (n) => Math.round(n).toLocaleString("en-US");

  const VS = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

  const FS = `#version 300 es
precision highp float;
precision highp sampler3D;
precision highp sampler2DArray;
const int MAXC = 6;                                  // cracks and saw cuts
const int MAXP = 7;                                  // pieces: every one of them adds a piece
const int STEPS = 120;
uniform sampler3D uVol;                              // the solid: what a cut exposes
uniform sampler2DArray uSkinTex;                     // the outside: six faces made by the 2D texture model
uniform vec3 uSkinFit;                               // the part of a skin cell each kind of face fills, and 0 if there is no skin
uniform vec3 uDim;                                   // voxels along x, y, z
uniform vec2 uRes, uTan;
uniform vec3 uCam, uRight, uUp, uFwd, uHalf;
uniform int uNP, uNC;
uniform vec3 uCN[MAXC], uCT1[MAXC], uCT2[MAXC];      // each surface: the normal of its plane, two directions along it,
uniform float uCD[MAXC], uCR[MAXC];                  // the plane's offset, and the range of the heights over it (0: flat)
uniform sampler2DArray uBreak;                       // those heights, one layer per crack, 0.5 on the plane
uniform vec4 uBR[MAXC];                              // where a layer starts on the plane, and its size, in voxels
uniform float uFresh[MAXC];                          // 1 for the cracks to draw as lines on the outside
uniform vec3 uHit;                                   // where that blow landed
uniform float uFront, uMark;                         // how far those lines reach from it, and 1 to mark the point
uniform mat3 uPRot[MAXP];                            // each piece: how it is turned,
uniform vec3 uPOff[MAXP];                            // how far it is moved before that,
uniform float uPSide[MAXP * MAXC];                   // and its side of each surface: -1, +1, or 0 where that does not bound it
uniform vec3 uBack;                                  // the page behind the block, or negative for the dark default
uniform vec2 uPick;                                  // modes 10 to 13 read back the point drawn at this place
uniform float uLod, uVox;
uniform int uMode;
out vec4 o;

vec3 tc(vec3 p) { return vec3(p.x / uHalf.x, -p.y / uHalf.y, p.z / uHalf.z) * 0.5 + 0.5; }

// Height of surface c over the point p of its plane.
float cutH(int c, vec3 p) {
  if (uCR[c] <= 0.0) return 0.5;
  vec4 b = uBR[c];
  vec2 at = vec2(dot(uCT1[c], p), dot(uCT2[c], p)) / uVox - b.xy;
  return textureLod(uBreak, vec3(clamp(at, vec2(0.5), b.zw - 0.5) / 512.0, float(c)), 0.0).r;
}
// Offset of p from surface c: negative on its first side, positive on its second.
float surf(int c, vec3 p) {
  float u = dot(uCN[c], p) - uCD[c];
  return u - (cutH(c, p - u * uCN[c]) - 0.5) * uCR[c];
}
// How far p is inside piece i, measured across its nearest bounding surface: negative outside it.
float within(int i, vec3 p) {
  float least = 1e9;
  for (int c = 0; c < MAXC; c++) {
    if (c >= uNC) break;
    float s = uPSide[i * MAXC + c];
    if (s == 0.0) continue;
    float w = s * (dot(uCN[c], p) - uCD[c]), hr = 0.5 * uCR[c];
    least = min(least, w >= hr ? w : s * surf(c, p));   // past the range of the heights no texture read is needed
  }
  return least;
}
// The surface p lies on, or -1.
int cutAt(int i, vec3 p) {
  int best = -1; float least = 1e9;
  for (int c = 0; c < MAXC; c++) {
    if (c >= uNC) break;
    if (uPSide[i * MAXC + c] == 0.0) continue;
    float a = abs(surf(c, p));
    if (a < least) { least = a; best = c; }
  }
  return best;
}

// First point of piece i along a ray, in block coordinates.  cut is the surface that was hit, or -1 for an
// outer face of the block.
bool trace(int i, vec3 ro, vec3 rd, out float tHit, out vec3 p, out vec3 fn, out int cut) {
  tHit = 0.0; p = vec3(0.0); fn = vec3(0.0); cut = -1;
  vec3 inv = 1.0 / rd;
  vec3 a = (-uHalf - ro) * inv, b = (uHalf - ro) * inv;
  vec3 lo = min(a, b), hi = max(a, b);
  float t0 = max(max(lo.x, lo.y), lo.z), t1 = min(min(hi.x, hi.y), hi.z);
  if (t0 >= t1 || t0 <= 0.0) return false;
  fn = -sign(rd) * step(vec3(t0), lo);              // the box face the ray enters through

  // w is the distance from a surface's plane, counted positive into the piece.  Below -hr the point is
  // surely outside the piece and above +hr it is surely on the piece's side.  So along the ray the piece
  // can only begin between ts, where the ray has left every "surely outside" region, and te, where it is
  // surely inside (or where it leaves the block, if that never happens).
  float ts = t0, tx = t1, sa = t0, sb = t1;
  for (int c = 0; c < MAXC; c++) {
    if (c >= uNC) break;
    float s = uPSide[i * MAXC + c];
    if (s == 0.0) continue;
    float hr = 0.5 * uCR[c];
    float w0 = s * (dot(uCN[c], ro) - uCD[c]), dw = s * dot(uCN[c], rd);
    if (dw > 0.0) { ts = max(ts, (-hr - w0) / dw); sa = max(sa, (hr - w0) / dw); }
    else if (dw < 0.0) { tx = min(tx, (-hr - w0) / dw); sb = min(sb, (hr - w0) / dw); }
    else { if (w0 < -hr) return false; if (w0 < hr) sb = -1.0; }
  }
  if (ts >= tx) return false;
  bool closes = sa < sb;
  float te = closes ? sa : tx, t = ts, tp = ts;
  for (int n = 0; n < STEPS; n++) {
    float m = within(i, ro + rd * t);
    if (m > 0.0) {
      if (n == 0) { tHit = ts; p = ro + rd * ts; if (ts > t0) cut = cutAt(i, p); return true; }
      for (int k = 0; k < 7; k++) {
        float tm = 0.5 * (tp + t);
        if (within(i, ro + rd * tm) > 0.0) t = tm; else tp = tm;
      }
      tHit = t; p = ro + rd * t; cut = cutAt(i, p); return true;
    }
    if (t >= te) break;
    tp = t; t = min(te, t + max(0.8 * uVox, -0.35 * m));
  }
  if (closes) { tHit = te; p = ro + rd * te; cut = te > t0 ? cutAt(i, p) : -1; return true; }
  return false;
}

vec3 bytes(float v) {                                // a number from 0 to 1 as three bytes
  float n = floor(clamp(v, 0.0, 1.0) * 16777215.0 + 0.5);
  return vec3(floor(n / 65536.0), floor(mod(n, 65536.0) / 256.0), mod(n, 256.0)) / 255.0;
}

void main() {
  vec2 uv = uMode >= 10 ? uPick : gl_FragCoord.xy / uRes * 2.0 - 1.0;
  vec3 rd = normalize(uFwd + uv.x * uTan.x * uRight + uv.y * uTan.y * uUp);
  float best = 1e9, SG = 0.0; int CUT = -1, PART = -1; vec3 P = vec3(0.0), FN = vec3(0.0); mat3 R = mat3(1.0);
  for (int i = 0; i < MAXP; i++) {
    if (i >= uNP) break;
    mat3 rot = uPRot[i], back = transpose(rot);
    vec3 ro2 = back * uCam - uPOff[i], rd2 = back * rd;
    rd2 += 1e-6 * (vec3(1.0) - abs(sign(rd2)));
    float t; int cut; vec3 p, fn;
    if (trace(i, ro2, rd2, t, p, fn, cut) && t < best) {
      best = t; P = p; FN = fn; CUT = cut; R = rot; PART = i;
      SG = cut < 0 ? 0.0 : uPSide[i * MAXC + cut];
    }
  }
  if (uMode == 10) {
    vec3 f = abs(FN); float face = f.x > 0.5 ? 0.0 : f.y > 0.5 ? 2.0 : 4.0;
    o = vec4(float(PART + 1), float(CUT + 1), face + (FN.x + FN.y + FN.z > 0.0 ? 1.0 : 0.0), 255.0) / 255.0; return;
  }
  if (uMode > 10) { o = vec4(bytes(P[uMode - 11] * 0.25 + 0.5), 1.0); return; }
  if (PART < 0) {
    o = vec4(uBack.r >= 0.0 ? uBack : mix(vec3(0.040, 0.048, 0.045), vec3(0.078, 0.094, 0.087), 0.5 + 0.5 * uv.y), 1.0);
    return;
  }

  // Tangent frame of the face as seen from outside (A to the right, B up, N0 outward), and the slope of the
  // surface in it.  The outer faces are flat: nothing has broken them.
  vec3 A, B, N0; vec2 g = vec2(0.0);
  if (CUT >= 0) {
    vec3 n = uCN[CUT], q = P - (dot(n, P) - uCD[CUT]) * n;
    A = SG * uCT1[CUT]; B = uCT2[CUT]; N0 = -SG * n;
    float e = uVox * max(1.0, exp2(uLod));
    g = -SG * uCR[CUT] / (2.0 * e) * vec2(cutH(CUT, q + A * e) - cutH(CUT, q - A * e), cutH(CUT, q + B * e) - cutH(CUT, q - B * e));
  } else {
    vec3 an = abs(FN);
    if (an.y > an.x && an.y > an.z) { N0 = vec3(0.0, sign(FN.y), 0.0); B = vec3(0.0, 0.0, -N0.y); }
    else if (an.x > an.z) { N0 = vec3(sign(FN.x), 0.0, 0.0); B = vec3(0.0, 1.0, 0.0); }
    else { N0 = vec3(0.0, 0.0, sign(FN.z)); B = vec3(0.0, 1.0, 0.0); }
    A = cross(B, N0);
  }
  vec3 ts = normalize(vec3(-g, 1.0));               // tangent-space normal, OpenGL convention
  vec3 N = R * normalize(ts.x * A + ts.y * B + ts.z * N0);

  vec4 tex = textureLod(uVol, tc(P), uLod);
  if (CUT < 0 && uSkinFit.z > 0.0) {
    // An outer face of the block: its color was made by the texture model when the object was made.  Faces
    // are stored in the order -x, +x, -y, +y, -z, +z.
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
  else if (uMode == 2) col = vec3(CUT >= 0 ? cutH(CUT, P - (dot(uCN[CUT], P) - uCD[CUT]) * uCN[CUT]) : 0.5);
  else col = ts * 0.5 + 0.5;
  float away = distance(P, uHit);
  if (CUT < 0 && uFront > 0.0 && away < uFront) {     // cracks that are spreading, or closed up
    for (int c = 0; c < MAXC; c++) {
      if (c >= uNC) break;
      if (uFresh[c] == 0.0 || uPSide[PART * MAXC + c] == 0.0) continue;
      col *= mix(0.12, 1.0, smoothstep(0.7, 1.9, abs(surf(c, P)) / uVox));
    }
  }
  if (uMark > 0.0 && uMode < 2) col = mix(vec3(0.86, 0.16, 0.10), col, smoothstep(0.8, 1.6, abs(away / uVox - 5.0)));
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
  const canvas = $("cCanvas");
  let gl = null, prog = null, uni = {}, tex = null, skinTex = null, skinFit = [1, 1, 0], breakTex = null, pickFbo = null;
  let blocks = [], block = null, loading = null, half = [1, 1, 1], vox = 1, loadToken = 0;
  let voxels = null;                              // the block's voxels, for the colors along a crack
  let net = null, netFailed = false;              // the fracture network, if this browser can run it
  const st = Object.assign({ mode: 0, power: 1.5 }, DEFAULTS);
  let ops = [];                                   // saw cuts and blows, in the order they were made
  let grid = [], laid = null;                     // points of the block, and the layout they were last sorted into
  let view = null, busy = false, front = -1;      // camera of the last frame; a blow is being worked out or shown
  let pending = 0, quick = false, settle = 0;
  const last = () => ops[ops.length - 1];
  const used = () => ops.reduce((n, op) => n + (op.tool === "saw" ? 1 : op.cracks.length), 0);
  const predicts = () => !!(net && block && net.handles(block.name));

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
    tex = skinTex = breakTex = pickFbo = null;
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

  async function loadNet() {
    if (net || netFailed || !self.FractureModel) return;
    status("Downloading the fracture network\u2026");
    try { net = await FractureModel.load("assets/fracture/"); }
    catch (e) { netFailed = true; console.warn("The fracture network does not run here, so breaks keep the stored relief.", e); }
  }

  async function loadBlock(b) {
    const token = ++loadToken;
    loading = b.name;
    press(b.name);
    status("Downloading " + b.label + "\u2026");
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
      grid = [];
      const G = 12;
      for (let x = 0; x <= G; x++) for (let y = 0; y <= G; y++) for (let z = 0; z <= G; z++) {
        const p = [(2 * x / G - 1) * half[0], (2 * y / G - 1) * half[1], (2 * z / G - 1) * half[2]];
        p.rim = x % G === 0 || y % G === 0 || z % G === 0;
        grid.push(p);
      }
      ops = []; changed();                                     // a new block is whole
      $("cSize").textContent = W + " \u00d7 " + H + " \u00d7 " + D + " voxels, " + ((c.bytes + h.bytes + (k ? k.bytes : 0)) / 1e6).toFixed(1) + " MB";
      const M = (n) => (n / 1e6).toFixed(2) + " M parameters";
      $("cGen").textContent = "Inside: split model" + (b.params > 0 ? ", " + M(b.params) : "") + (b.steps > 0 ? ", step " + fmt(b.steps) : "") +
        ". Outside: " + (b.skin ? "texture model" + (b.skin.params > 0 ? ", " + M(b.skin.params) : "") : "the same model") + "." +
        (predicts() ? " Breaks: fracture network, " + M(net.man.params) + ", running here." : "");
      const note = $("cBlockNote");
      note.hidden = !b.note || predicts(); note.textContent = b.note || "";
      status("Click the block to hit it with a hammer. Drag to turn it.");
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

  // ---- surfaces and pieces ----------------------------------------------------------------------
  // A surface g is a plane (normal n, offset d, directions t1 and t2 along it) and, for a crack, heights
  // over a window of it.  Its offset at a point is negative on its first side and positive on its second.
  function offsetAt(g, p) {
    const u = dot(g.n, p) - g.d;
    if (!g.data) return u;
    const [u0, v0, w, h] = g.win;
    const x = Math.min(w - 1, Math.max(0, Math.floor(dot(g.t1, p) / vox - u0))), y = Math.min(h - 1, Math.max(0, Math.floor(dot(g.t2, p) / vox - v0)));
    return u - g.data[y * w + x];
  }
  const inPiece = (sides, geo, p) => sides.every(([k, s]) => (s > 0 ? offsetAt(geo[k], p) >= 0 : offsetAt(geo[k], p) < 0));
  function frame(n, t1, through) { return { n, t1, t2: cross(t1, n), d: dot(n, through), range: 0, win: null, data: null }; }

  // The pieces after every operation.  A surface splits one piece: the part on its first side keeps that
  // piece's number and the other part gets the next free one.  sides lists the surfaces that bound a piece,
  // and path the part of each operation it belongs to, which is how it moves when the block is opened.
  function layout() {
    if (laid) return laid;
    const geo = [], pieces = [{ sides: [], path: [] }];
    const split = (target, k) => {
      const base = pieces[target];
      pieces[target] = { sides: base.sides.concat([[k, -1]]), path: base.path };
      pieces.push({ sides: base.sides.concat([[k, 1]]), path: base.path });
      return pieces.length - 1;
    };
    const part = (i, o, b) => { pieces[i].path = pieces[i].path.concat([[o, b]]); };
    ops.forEach((op, o) => {
      const at = op.target = Math.max(0, Math.min(op.target, pieces.length - 1));
      if (op.tool === "saw") {
        const tilt = op.tilt * Math.PI / 180, turn = op.turn * Math.PI / 180;
        const n = [Math.cos(tilt) * Math.cos(turn), Math.sin(tilt), Math.cos(tilt) * Math.sin(turn)];
        let lo = 1e9, hi = -1e9;                      // the position slider moves the plane between the piece's ends
        for (const p of grid) if (inPiece(pieces[at].sides, geo, p)) { const v = dot(n, p); lo = Math.min(lo, v); hi = Math.max(hi, v); }
        if (lo > hi) lo = hi = 0;
        op.cut = frame(n, norm(cross(n, [0, 1, 0])), [0, 0, 0]);
        op.cut.d = (lo + hi) / 2 + op.pos / 100 * 0.9 * (hi - lo) / 2;
        geo.push(op.cut);
        const other = split(at, geo.length - 1);
        part(at, o, 0); part(other, o, 1);
        return;
      }
      // A blow: its first crack runs through the point from one arm to another, and each further crack is one
      // more arm that splits the part it runs into.
      const k = geo.length, ids = [at];
      op.cracks.forEach((g) => geo.push(g));
      ids[1] = split(at, k);
      op.cracks.slice(1).forEach((g, i) => { ids.push(split(ids[g.part], k + 1 + i)); });
      ids.forEach((id, b) => part(id, o, b));
    });
    for (const piece of pieces) { piece.rim = []; piece.count = 0; }
    for (const p of grid) for (const piece of pieces) if (inPiece(piece.sides, geo, p)) { piece.count++; if (p.rim) piece.rim.push(p); break; }
    return (laid = { geo, pieces });
  }
  function changed() { laid = null; }

  // How one part of an operation moves when the block is opened: a rotation about a point, then a shift.
  function motion(op, o, b) {
    const open = st.open / 60 * (op.grow == null ? 1 : op.grow), first = o === 0;
    if (op.tool === "saw") {                          // the two sides of the first cut open like a book
      const s = b ? 1 : -1, g = op.cut, far = Math.min.apply(null, grid.map((p) => dot(p, g.t1)));
      return { rot: rotation(g.t2, first ? s * open * 52 * Math.PI / 180 : 0), about: add(add([0, 0, 0], g.n, g.d), g.t1, far), shift: add([0, 0, 0], g.n, s * 0.05 * open) };
    }
    // Pieces of a blow fall away from its axis, turning about the far end of it.
    const r = op.away[b], out = add([0, 0, 0], op.inward, -1);
    return { rot: rotation(norm(cross(out, r)), (first ? 21 : 13) * open * Math.PI / 180), about: op.far, shift: add([0, 0, 0], r, 0.07 * open) };
  }
  const product = (a, b) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
  const turned = (m) => [0, 1, 2].map((i) => [m[0][i], m[1][i], m[2][i]]);

  function scene() {
    const { geo, pieces } = layout(), pts = [];
    const parts = pieces.map((piece) => {
      let rot = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], move = [0, 0, 0];     // x -> rot x + move, latest operation first
      for (const [o, b] of piece.path.slice().reverse()) {
        const m = motion(ops[o], o, b);
        move = add(add(apply(m.rot, add(move, m.about, -1)), m.about, 1), m.shift, 1);
        rot = product(m.rot, rot);
      }
      for (const p of piece.rim) pts.push(add(apply(rot, p), move, 1));
      return { sides: piece.sides, rot, off: apply(turned(rot), move) };
    });
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const p of pts) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
    return { geo, parts, pts, centre: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2] };
  }

  // ---- the hammer ---------------------------------------------------------------------------------
  function hash(a, b, c) {                             // a number from 0 to 1 fixed by three integers
    let h = Math.imul(a | 0, 0x9E3779B1) ^ Math.imul(b | 0, 0x85EBCA77) ^ Math.imul(c | 0, 0xC2B2AE3D);
    h = Math.imul(h ^ (h >>> 15), 0x2C1B3C6D); h = Math.imul(h ^ (h >>> 12), 0x297A2D39);
    return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
  }
  function drift(seed, x, y) {                         // smooth hashed noise in [-1, 1]
    const i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, s = f * f * (3 - 2 * f), t = g * g * (3 - 2 * g);
    const a = hash(seed, i, j) * (1 - s) + hash(seed, i + 1, j) * s, b = hash(seed, i, j + 1) * (1 - s) + hash(seed, i + 1, j + 1) * s;
    return 2 * (a * (1 - t) + b * t) - 1;
  }
  function voxelAt(p) {
    const [W, H, D] = block.size, at = (t, n) => Math.min(n - 1, Math.max(0, Math.floor((t * 0.5 + 0.5) * n)));
    return 4 * ((at(p[2] / half[2], D) * H + at(-p[1] / half[1], H)) * W + at(p[0] / half[0], W));
  }

  // Which way the cracks leave the point: angles around the axis of the blow, the first two of which share
  // one surface.  Every direction is scored by how pale, so how tough, the stone under it is, down to the far
  // side.  The cheapest set whose cracks keep 50 degrees apart wins, so cracks follow dark veins.
  function chooseArms(op, count, sides, geo) {
    const N = 36, cost = [];
    for (let a = 0; a < N; a++) {
      const dir = op.arm(a * 10); let sum = 0, n = 0;
      for (let r = 0.04; r < 2.6; r += 0.05) for (let z = 0.02; z < op.depth; z += 0.08) {
        const p = add(add(op.point, dir, r), op.inward, z);
        if (Math.abs(p[0]) > half[0] || Math.abs(p[1]) > half[1] || Math.abs(p[2]) > half[2] || !inPiece(sides, geo, p)) continue;
        const i = voxelAt(p); sum += 0.299 * voxels[i] + 0.587 * voxels[i + 1] + 0.114 * voxels[i + 2]; n++;
      }
      cost.push(n ? sum / n : 255);
    }
    const mean = cost.reduce((a, b) => a + b, 0) / N, spread = Math.sqrt(cost.reduce((a, b) => a + (b - mean) ** 2, 0) / N) || 1;
    const c = cost.map((v, a) => (v - mean) / spread + 1.2 * hash(op.seed, a, 5));   // flaws the color does not show
    let best = null, least = 1e9;
    const between = (from, to) => {                    // the cheapest direction well inside the sector from..to
      let arm = -1, v = 1e9;
      for (let a = from + 5; a <= to - 5; a++) if (c[a % N] < v) { v = c[a % N]; arm = a; }
      return [arm, v];
    };
    for (let i = 0; i < N; i++) for (let j = i + 13; j <= i + 23; j++) {
      let v = c[i] + c[j % N]; const arms = [i, j];
      if (count > 2) { const [a, w] = between(i, j); if (a < 0) continue; arms.push(a); v += w; }
      if (count > 3) { const [a, w] = between(j, i + N); if (a < 0) continue; arms.push(a); v += w; }
      v += count === 3 ? Math.max(0, N - (j - i) - 20) * 2 : 0;      // three cracks leave no side much wider than half
      if (v < least) { least = v; best = arms; }
    }
    return best.map((a) => a * 10);
  }

  // The heights of one crack over its plane, in block units: the bend at the point, a slow wander that grows
  // with the distance from it, and the break.  Returns the milliseconds the network took.
  function breakAlong(op, g, points, layer, seed) {
    const us = points.map((p) => dot(p, g.t1) / vox), vs = points.map((p) => dot(p, g.t2) / vox);
    const u0 = Math.floor(Math.min.apply(null, us)) - MARGIN, v0 = Math.floor(Math.min.apply(null, vs)) - MARGIN;
    const size = (list, from) => Math.min(WINDOW, Math.ceil((Math.max.apply(null, list) + MARGIN - from) / 4) * 4);
    const w = size(us, u0), h = size(vs, v0), data = new Float32Array(w * h), color = new Uint8Array(w * h * 4), stored = new Float32Array(w * h);
    const pu = dot(op.point, g.t1), pv = dot(op.point, g.t2), wood = GRAIN[block.name], sway = wood ? 0.025 : 0.085;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const u = (u0 + x + 0.5) * vox, v = (v0 + y + 0.5) * vox, du = u - pu, r = Math.hypot(du, v - pv), k = y * w + x;
      const reach = Math.min(1, r / 0.7);
      data[k] = g.bend * (Math.sqrt(du * du + 0.0016) - 0.04) + sway * reach * reach * (3 - 2 * reach) * drift(seed, u / 0.5 + 40, v / 0.5 + 40);
      const i = voxelAt(add(add(add([0, 0, 0], g.n, g.d + data[k]), g.t1, u), g.t2, v));
      color[4 * k] = voxels[i]; color[4 * k + 1] = voxels[i + 1]; color[4 * k + 2] = voxels[i + 2]; color[4 * k + 3] = 255;
      stored[k] = voxels[i + 3] / 255 - 0.5;
    }
    let spent = 0, predicted = null;
    if (predicts()) {
      try {
        const out = net.predict({ color, w, h, material: block.name, seed, u0, v0, strike: [pu / vox, pv / vox, op.power] });
        predicted = out.height; spent = out.networkMs + out.polishMs;
      } catch (e) { net = null; netFailed = true; console.warn(e); }
    }
    const deep = Math.min(Number.isFinite(block.relief) ? Math.abs(block.relief) : 16, RELIEF_CAP * Math.max.apply(null, block.size));
    let most = 0;
    for (let k = 0; k < data.length; k++) { data[k] += (predicted ? predicted[k] : stored[k] * deep) * vox; most = Math.max(most, Math.abs(data[k])); }
    g.win = [u0, v0, w, h]; g.data = data; g.range = 2.02 * most + 1e-6; g.layer = layer;
    upload(g);
    return spent;
  }
  function upload(g) {
    const [, , w, h] = g.win, linear = !!gl.getExtension("OES_texture_float_linear");
    gl.activeTexture(gl.TEXTURE2);
    if (!breakTex) {
      breakTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, linear ? gl.R32F : gl.R16F, WINDOW, WINDOW, MAXC);
      for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, f, gl.LINEAR);
      for (const t of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, t, gl.CLAMP_TO_EDGE);
    }
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, g.layer, w, h, 1, gl.RED, gl.FLOAT, g.data.map((v) => v / g.range + 0.5));
    gl.activeTexture(gl.TEXTURE0);
  }

  // One blow at a point of a piece, going in along `inward`.  The harder it is, the more cracks leave the point.
  async function strike(target, point, inward) {
    const room = MAXC - used();
    if (busy || !block) return;
    if (room < 1) { status("That is as many pieces as this demo can draw. Undo or start over to hit it again."); return; }
    busy = true; labels();
    status("Cracking\u2026");
    const { geo, pieces } = layout(), sides = pieces[target].sides, points = grid.filter((p) => inPiece(sides, geo, p));
    const op = { tool: "hammer", target, point, inward, power: st.power, cracks: [], grow: 0 };
    op.seed = Math.floor(hash(Math.round(point[0] * 500), Math.round(point[1] * 500), Math.round(point[2] * 500)) * 2147483647);
    op.depth = Math.max.apply(null, points.concat([point]).map((p) => dot(add(p, point, -1), inward)));
    op.far = add(point, inward, op.depth);
    const grain = GRAIN[block.name], along = grain ? dot(grain, inward) : 0, split = grain && Math.abs(along) < 0.8;
    const lead = split ? add(grain, inward, -along) : Math.abs(inward[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const e1 = norm(add(lead, inward, -dot(lead, inward))), e2 = cross(inward, e1);
    op.arm = (deg) => add(add([0, 0, 0], e1, Math.cos(deg * Math.PI / 180)), e2, Math.sin(deg * Math.PI / 180));
    await new Promise((r) => setTimeout(r, 20));
    const count = Math.min(room + 1, st.power < 0.8 ? 2 : st.power < 1.4 ? 3 : 4);
    const arms = split ? [0, 180] : chooseArms(op, count, sides, geo);   // wood hit from the side only splits along its grain

    const [i, j] = arms, wide = (j - i) * Math.PI / 180, first = frame(op.arm((i + j) / 2), norm(add(op.arm(j), op.arm(i), -1)), point);
    first.bend = Math.cos(wide / 2) / Math.sin(wide / 2);
    op.cracks.push(first);
    op.away = [op.arm((i + j) / 2 + 180), op.arm((i + j) / 2)];
    arms.slice(2).forEach((a, m) => {                                    // the third arm runs between the first two, the fourth outside them
      const g = frame(op.arm(a + 90), op.arm(a), point), [from, to] = m ? [j, i + 360] : [i, j];
      g.bend = 0; g.part = m ? 0 : 1; op.cracks.push(g);
      op.away[g.part] = op.arm((from + a) / 2); op.away.push(op.arm((a + to) / 2));
    });
    let spent = 0; const layer = used();
    for (let k = 0; k < op.cracks.length; k++) {
      const g = op.cracks[k], on = k ? points.filter((p) => (g.part ? offsetAt(first, p) >= 0 : offsetAt(first, p) < 0)) : points;
      spent += breakAlong(op, g, on.concat([point, op.far]), layer + k, (op.seed + 977 * k) >>> 0);
      await new Promise((r) => setTimeout(r));
      if (!busy) return;                                                 // the block was changed meanwhile
    }
    ops.push(op); changed(); labels();
    const parts = op.cracks.length + 1;
    status((split ? "Wood splits along its grain, so this blow left 2 pieces." : parts === 2 ? "One crack runs through the point and leaves 2 pieces."
        : parts + " cracks run out from the point and leave " + parts + " pieces.") +
      (spent ? " The network took " + (spent / 1000).toFixed(1) + " seconds." : ""));
    show(op);
  }
  // The cracks run out from the point, then the pieces fall apart.
  function show(op) {
    const done = () => { op.grow = 1; front = -1; busy = false; labels(); draw(false); };
    if (calm.matches) { done(); return; }
    const start = performance.now(), ease = (t) => t * t * (3 - 2 * t);
    const step = () => {
      if (last() !== op) { front = -1; busy = false; return; }
      const t = performance.now() - start;
      if (t > 1500) { done(); return; }
      front = Math.min(1, t / 750) ** 1.3 * 2.9;
      op.grow = t < 750 ? 0 : ease((t - 750) / 750);
      render(0.75); requestAnimationFrame(step);
    };
    step();
  }

  // What is drawn under a point of the page: the piece, the surface it shows there or -1, and the point.
  function pick(x, y) {
    const r = canvas.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    if (!pickFbo) {
      const t = gl.createTexture(); pickFbo = gl.createFramebuffer();
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 1, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, pickFbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    }
    render(0.75);                                                        // leaves this frame's settings in place
    if (!view) return null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, pickFbo); gl.viewport(0, 0, 1, 1);
    gl.uniform2f(uni.uPick, (x - r.left) / r.width * 2 - 1, 1 - (y - r.top) / r.height * 2);
    const read = (mode) => { const px = new Uint8Array(4); gl.uniform1i(uni.uMode, mode); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); return px; };
    const id = read(10), at = [11, 12, 13].map((m) => { const b = read(m); return ((b[0] * 65536 + b[1] * 256 + b[2]) / 16777215 - 0.5) * 4; });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    draw(false);
    if (!id[0]) return null;
    const piece = id[0] - 1, cut = id[1] - 1, inward = [0, 0, 0];
    if (cut >= 0) {
      const side = view.s.parts[piece].sides.find(([k]) => k === cut);
      return { piece, point: at, inward: add(inward, view.s.geo[cut].n, side ? side[1] : 1) };
    }
    inward[id[2] >> 1] = id[2] & 1 ? -1 : 1;
    return { piece, point: at, inward };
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
    view = { s };

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, bw, bh);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex); gl.uniform1i(uni.uBreak, 2);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D_ARRAY, skinTex); gl.uniform1i(uni.uSkinTex, 1);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex); gl.uniform1i(uni.uVol, 0);
    gl.uniform3fv(uni.uSkinFit, skinFit); gl.uniform3fv(uni.uDim, block.size); gl.uniform3fv(uni.uHalf, half);
    gl.uniform2f(uni.uRes, bw, bh); gl.uniform2f(uni.uTan, FOV_TAN * aspect, FOV_TAN);
    gl.uniform3fv(uni.uCam, cam); gl.uniform3fv(uni.uRight, right); gl.uniform3fv(uni.uUp, up); gl.uniform3fv(uni.uFwd, fwd);
    const list = (n) => new Float32Array(n), CN = list(MAXC * 3), CT1 = list(MAXC * 3), CT2 = list(MAXC * 3), CD = list(MAXC), CR = list(MAXC), BR = list(MAXC * 4), fresh = list(MAXC);
    const op = last(), blow = op && op.tool === "hammer" ? op : null, shut = st.open === 0 && front < 0;
    s.geo.forEach((g, k) => {
      CN.set(g.n, 3 * k); CT1.set(g.t1, 3 * k); CT2.set(g.t2, 3 * k); CD[k] = g.d; CR[k] = g.range;
      if (g.win) BR.set(g.win, 4 * k);
      if (shut || (blow && blow.cracks.includes(g))) fresh[k] = 1;
    });
    const PRot = list(MAXP * 9), POff = list(MAXP * 3), PSide = list(MAXP * MAXC);
    s.parts.forEach((part, i) => {
      PRot.set(columns(part.rot), 9 * i); POff.set(part.off, 3 * i);
      for (const [k, sg] of part.sides) PSide[i * MAXC + k] = sg;
    });
    gl.uniform1i(uni.uNP, s.parts.length); gl.uniform1i(uni.uNC, s.geo.length);
    gl.uniform3fv(uni.uCN, CN); gl.uniform3fv(uni.uCT1, CT1); gl.uniform3fv(uni.uCT2, CT2);
    gl.uniform1fv(uni.uCD, CD); gl.uniform1fv(uni.uCR, CR); gl.uniform4fv(uni.uBR, BR); gl.uniform1fv(uni.uFresh, fresh);
    gl.uniform3fv(uni.uHit, blow ? blow.point : [9, 9, 9]); gl.uniform1f(uni.uFront, shut ? 99 : front); gl.uniform1f(uni.uMark, blow ? 1 : 0);
    gl.uniformMatrix3fv(uni.uPRot, false, PRot); gl.uniform3fv(uni.uPOff, POff); gl.uniform1fv(uni.uPSide, PSide);
    gl.uniform3fv(uni.uBack, canvas.dataset.paper ? [1, 1, 1] : [-1, -1, -1]);
    gl.uniform1f(uni.uLod, lod); gl.uniform1f(uni.uVox, vox); gl.uniform1i(uni.uMode, st.mode);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // ---- controls --------------------------------------------------------------------------------
  const SAW = [["cTilt", "tilt", "\u00b0"], ["cTurn", "turn", "\u00b0"], ["cPos", "pos", "%"]];
  function labels() {
    const op = last(), saw = op && op.tool === "saw" ? op : null;
    for (const [id, key, unit] of SAW) {
      $(id).disabled = !saw || busy; $(id).value = saw ? saw[key] : 0;
      $(id + "V").textContent = saw ? saw[key] + unit : "";
    }
    $("cPower").value = st.power; $("cPowerV").textContent = st.power < 0.8 ? "a tap" : st.power < 1.4 ? "medium" : "hard";
    $("cOpen").value = st.open; $("cOpenV").textContent = st.open + "%";
    const blows = ops.filter((k) => k.tool === "hammer").length, cuts = ops.length - blows;
    const many = (n, word) => n + " " + word + (n === 1 ? "" : "s");
    $("cCutInfo").textContent = ops.length ? [blows && many(blows, "blow"), cuts && many(cuts, "saw cut")].filter(Boolean).join(" and ") + ", " + (used() + 1) + " pieces" : "The block is whole";
    $("cSaw").disabled = busy || used() >= MAXC; $("cUndo").disabled = busy || !ops.length; $("cReset").disabled = busy;
  }
  const refresh = () => { labels(); draw(false); };

  function wire() {
    for (const [id, key] of SAW) $(id).addEventListener("input", (e) => { const op = last(); if (busy || !op || op.tool !== "saw") return; op[key] = +e.target.value; changed(); labels(); draw(true); });
    $("cOpen").addEventListener("input", (e) => { st.open = +e.target.value; labels(); draw(true); });
    $("cPower").addEventListener("input", (e) => { st.power = +e.target.value; labels(); });
    document.querySelectorAll("[data-cview]").forEach((b) => b.addEventListener("click", () => {
      st.mode = +b.dataset.cview;
      document.querySelectorAll("[data-cview]").forEach((o) => o.setAttribute("aria-pressed", o === b));
      draw(false);
    }));
    $("cSaw").addEventListener("click", () => {                          // through the piece with the most material
      if (busy || used() >= MAXC) return;
      const { pieces } = layout(), [tilt, turn] = PLANES[ops.length % PLANES.length];
      const target = pieces.reduce((best, p, i) => (p.count > pieces[best].count ? i : best), 0);
      ops.push({ tool: "saw", target, tilt, turn, pos: 0 });
      status("Move the cut with the sliders."); changed(); refresh();
    });
    $("cUndo").addEventListener("click", () => { if (busy) return; ops.pop(); changed(); status(ops.length ? "" : "Click the block to hit it with a hammer."); refresh(); });
    $("cClose").addEventListener("click", () => { st.open = st.open ? 0 : DEFAULTS.open; refresh(); });
    $("cReset").addEventListener("click", () => { if (busy) return; Object.assign(st, DEFAULTS); ops = []; changed(); status("Click the block to hit it with a hammer."); refresh(); });

    let drag = null;
    const orbit = (dyaw, dpitch) => {
      st.yaw += dyaw; st.pitch = Math.max(-1.45, Math.min(1.45, st.pitch + dpitch)); if (!busy) draw(true);
    };
    const hit = (x, y) => { if (busy || loading) return; const at = pick(x, y); if (at) strike(at.piece, at.point, at.inward); };
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, moved: 0 }; canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag = { x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(dx) + Math.abs(dy) };
      if (drag.moved > 4) orbit(-dx * 0.008, dy * 0.008);          // a press that does not move is a blow
    });
    const release = () => { drag = null; canvas.classList.remove("drag"); };
    canvas.addEventListener("pointerup", (e) => {
      const click = drag && drag.moved <= 4;
      release();
      if (click) hit(e.clientX, e.clientY);
    });
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("keydown", (e) => {
      const step = 0.09, move = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
      if (move) { e.preventDefault(); orbit(move[0], move[1]); }
      else if (e.key === "Enter" || e.key === " ") {                // a blow in the middle of the view
        e.preventDefault(); const r = canvas.getBoundingClientRect(); hit(r.left + r.width / 2, r.top + r.height / 2);
      }
    });
    if (self.ResizeObserver) new ResizeObserver(() => draw(false)).observe(canvas);
    else addEventListener("resize", () => draw(false));

    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); status("The browser took the graphics context away. Waiting for it to come back\u2026"); });
    canvas.addEventListener("webglcontextrestored", () => {
      try { initGL(); } catch (e) { fail(e.message); return; }
      const again = block; block = null; busy = false;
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
          if (loading === b.name || busy) return;
          if (!block || block.name !== b.name) { loadBlock(b); return; }
          if (loading) { loadToken++; loading = null; press(b.name); status(""); }   // back to the block on screen
        });
        row.appendChild(el);
      }
      if (!wired) { wire(); wired = true; }
      gate.hidden = true; $("cApp").hidden = false;
      await loadBlock(blocks[0]);
    } catch (e) {
      fail("Could not start the cutting demo: " + (e && e.message ? e.message : e) + ".");
    }
  });
})();
