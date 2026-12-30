/* Cutting and breaking demo.
 *
 * Takes apart a stored block of a 3D solid texture.  The blocks are listed in assets/cut/index.json and
 * were generated ahead of time.  Each block is two atlases of its z slices (color as JPEG, height as 8-bit
 * PNG), repacked into one RGBA 3D texture: rgb = color, a = height.
 *
 * A click is a hammer blow.  The crack network (cracks.js) looks at the piece around that point and decides
 * how many cracks leave it, which way they go and how they bend on the way to the edge, or that the piece
 * holds.  The hammer goes in the way you are looking, so the cracks run into the piece along that line and
 * the same point breaks differently from another side.  The pieces meet along that line.  Each crack
 * is a surface given as a height over a plane through the blow: the path the network drew, and the break
 * itself.  In marble and dark rock the break is predicted here by the fracture network (fracture.js), at the
 * steepness measured on real stone.  Wood
 * takes the relief stored in the block, and so does stone in a browser that cannot run that network.  A saw
 * cut is a flat plane.
 *
 * A fragment shader ray casts the pieces.  A piece is the block on one chosen side of every surface that
 * bounds it.  The pieces on the two sides of a crack read the same heights, so they fit together.
 *
 * A click can pick a piece instead.  The picked piece can be shown alone, which is how you work on it up
 * close, or deleted.
 *
 * Not every blow splits a piece.  When the crack network finds fewer than two cracks, a hard enough blow takes
 * a chip off instead, and the chisel always does: a flake under the point, about a fifth as deep as it is wide,
 * stretched along the one crack the network found (or the way the chisel slides), with the break of the
 * fracture network on its face.  It is one more surface, so the piece keeps its number and the chip falls away.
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
  const MAXC = 24, MAXP = 14;                     // surfaces and pieces: must match the shader
  const FINE = 40, CLOSEST = 0.16;                // steps of the dense grid over a small piece; the smallest half height of the view
  const PLANES = [[0, 0], [8, 82], [68, 18], [-12, -42], [30, 60], [-50, 10]];   // tilt and turn of each new saw cut
  const GRAIN = { pine: [1, 0, 0] };              // the direction of the fibres in wood
  const INSET = 14, ARMS = 5, STEEPEST = 2;       // voxels a blow keeps from an edge; cracks a blow may draw; slope of a crack over its plane
  const WINDOW = 512, MARGIN = 24;                // texels a side that hold one crack; voxels computed past its edge
  const STONE = { predicted: 1 / 3, stored: 0.6 };   // share of a break's height that stone keeps, to be as steep as real stone (fracnet.RELIEF)
  const RELIEF_CAP = 0.24;                        // deepest stored relief, as a share of the longest side
  const CHIP = { radius: 18, chisel: 12, depth: 0.4, relief: 0.5, sliver: 0.004, edge: 6, back: 5, wide: 0.4 };
  // chips: voxels across per unit of energy, depth for that and roughness; for the crack network's chisel section,
  // the smallest chip it keeps, half the chisel's edge in voxels, how near the face a crack ends that came back to
  // it, and half the chip's width across the chisel as a share of its length
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const fmt = (n) => Math.round(n).toLocaleString("en-US");

  const VS = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

  const FS = `#version 300 es
precision highp float;
precision highp sampler3D;
precision highp sampler2DArray;
const int MAXC = 24;                                 // cracks and saw cuts
const int MAXP = 14;                                 // pieces
const int STEPS = 120;
uniform sampler3D uVol;                              // the solid: what a cut exposes
uniform sampler2DArray uSkinTex;                     // the outside: six faces made by the 2D texture model
uniform vec3 uSkinFit;                               // the part of a skin cell each kind of face fills, and 0 if there is no skin
uniform vec3 uDim;                                   // voxels along x, y, z
uniform vec2 uRes, uTan;
uniform vec3 uCam, uRight, uUp, uFwd, uHalf;
uniform int uNP, uNC;
uniform vec4 uCN[MAXC], uCT1[MAXC], uCT2[MAXC];      // each surface: the normal of its plane and two directions along it.  The last
#define CN(c) uCN[c].xyz                             // numbers are the offset of the plane, the range of the heights over it (0: flat)
#define CT1(c) uCT1[c].xyz                           // and 1 for the cracks to draw as lines on the outside.
#define CT2(c) uCT2[c].xyz
#define CD(c) uCN[c].w
#define CR(c) uCT1[c].w
#define FRESH(c) uCT2[c].w
uniform sampler2DArray uBreak;                       // those heights, one layer per crack, 0.5 on the plane
uniform vec4 uBR[MAXC];                              // where a layer starts on the plane, and its size, in voxels
uniform vec3 uHit;                                   // where that blow landed
uniform float uFront, uMark;                         // how far those lines reach from it, and 1 to mark the point
uniform mat3 uPRot[MAXP];                            // each piece: how it is turned,
uniform vec3 uPOff[MAXP];                            // how far it is moved before that,
uniform uvec2 uPSide[MAXP];                          // and one bit per surface: whether it bounds the piece, and on which side
uniform int uPicked;                                 // the piece to tint, or -1
uniform vec3 uBack;                                  // the page behind the block, or negative for the dark default
uniform vec2 uPick;                                  // modes 10 to 13 read back the point drawn at this place
uniform float uLod, uVox;
uniform float uRelief;                               // depth that a stored height of 1 stands for on an outer face, 0 for flat
uniform int uMode;
out vec4 o;

// The side of surface c that piece i lies on: -1, +1, or 0 where the surface does not bound it.
float side(int i, int c) {
  uint bit = 1u << uint(c);
  return (uPSide[i].x & bit) == 0u ? 0.0 : (uPSide[i].y & bit) == 0u ? -1.0 : 1.0;
}
vec3 tc(vec3 p) { return vec3(p.x / uHalf.x, -p.y / uHalf.y, p.z / uHalf.z) * 0.5 + 0.5; }

// Height of surface c over the point p of its plane.
float cutH(int c, vec3 p) {
  if (CR(c) <= 0.0) return 0.5;
  vec4 b = uBR[c];
  vec2 at = vec2(dot(CT1(c), p), dot(CT2(c), p)) / uVox - b.xy;
  return textureLod(uBreak, vec3(clamp(at, vec2(0.5), b.zw - 0.5) / 512.0, float(c)), 0.0).r;
}
// Offset of p from surface c: negative on its first side, positive on its second.
float surf(int c, vec3 p) {
  float u = dot(CN(c), p) - CD(c);
  return u - (cutH(c, p - u * CN(c)) - 0.5) * CR(c);
}
// How far p is inside piece i, measured across its nearest bounding surface: negative outside it.
float within(int i, vec3 p) {
  float least = 1e9;
  for (int c = 0; c < MAXC; c++) {
    if (c >= uNC) break;
    float s = side(i, c);
    if (s == 0.0) continue;
    float w = s * (dot(CN(c), p) - CD(c)), hr = 0.5 * CR(c);
    least = min(least, w >= hr ? w : s * surf(c, p));   // past the range of the heights no texture read is needed
  }
  return least;
}
// The surface p lies on, or -1.
int cutAt(int i, vec3 p) {
  int best = -1; float least = 1e9;
  for (int c = 0; c < MAXC; c++) {
    if (c >= uNC) break;
    if (side(i, c) == 0.0) continue;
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
    float s = side(i, c);
    if (s == 0.0) continue;
    float hr = 0.5 * CR(c);
    float w0 = s * (dot(CN(c), ro) - CD(c)), dw = s * dot(CN(c), rd);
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
      SG = cut < 0 ? 0.0 : side(i, cut);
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
  // surface in it.  An outer face is a slice of the solid like a cut, so it takes the height the solid stores
  // there, standing out of the face; a skin from the 2D model has no height and stays flat.
  vec3 A, B, N0; vec2 g = vec2(0.0);
  if (CUT >= 0) {
    vec3 n = CN(CUT), q = P - (dot(n, P) - CD(CUT)) * n;
    A = SG * CT1(CUT); B = CT2(CUT); N0 = -SG * n;
    float e = uVox * max(1.0, exp2(uLod));
    g = -SG * CR(CUT) / (2.0 * e) * vec2(cutH(CUT, q + A * e) - cutH(CUT, q - A * e), cutH(CUT, q + B * e) - cutH(CUT, q - B * e));
  } else {
    vec3 an = abs(FN);
    if (an.y > an.x && an.y > an.z) { N0 = vec3(0.0, sign(FN.y), 0.0); B = vec3(0.0, 0.0, -N0.y); }
    else if (an.x > an.z) { N0 = vec3(sign(FN.x), 0.0, 0.0); B = vec3(0.0, 1.0, 0.0); }
    else { N0 = vec3(0.0, 0.0, sign(FN.z)); B = vec3(0.0, 1.0, 0.0); }
    A = cross(B, N0);
    if (uRelief > 0.0 && uSkinFit.z == 0.0) {
      float e = uVox * max(1.0, exp2(uLod));
      g = uRelief / (2.0 * e) * vec2(textureLod(uVol, tc(P + A * e), uLod).a - textureLod(uVol, tc(P - A * e), uLod).a,
                                     textureLod(uVol, tc(P + B * e), uLod).a - textureLod(uVol, tc(P - B * e), uLod).a);
    }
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
  else if (uMode == 2) col = vec3(CUT >= 0 ? cutH(CUT, P - (dot(CN(CUT), P) - CD(CUT)) * CN(CUT)) : uSkinFit.z == 0.0 ? tex.a : 0.5);
  else col = ts * 0.5 + 0.5;
  float away = distance(P, uHit);
  if (CUT < 0 && uFront > 0.0 && away < uFront) {     // cracks that are spreading, or closed up
    for (int c = 0; c < MAXC; c++) {
      if (c >= uNC) break;
      if (FRESH(c) == 0.0 || side(PART, c) == 0.0) continue;
      col *= mix(0.12, 1.0, smoothstep(0.7, 1.9, abs(surf(c, P)) / uVox));
    }
  }
  if (PART == uPicked && uMode < 2) col = mix(col, vec3(0.20, 0.48, 0.95), 0.34);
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
  let voxels = null, skin = null;                 // the block's voxels and its outside, for the colors along a crack
  let cracks = null;                              // the crack network
  let net = null, netFailed = false;              // the fracture network, if this browser can run it: its settings and weights
  let worker = null, alone = false, calls = 0;    // the worker in which both networks work; `alone` where there is none
  const waiting = new Map();                      // what has been asked of it
  const st = Object.assign({ mode: 0, power: 1.5, tool: "hit" }, DEFAULTS);
  let ops = [];                                   // saw cuts, blows and deleted pieces, in the order they were made
  let picked = -1, focus = null;                  // the picked piece, and the pieces to show (a Set) when zoomed in
  let slots = [], glide = null;                   // the surface in each place of the shader; a move of the camera under way
  let grid = [], laid = null;                     // points of the block, and the layout they were last sorted into
  let view = null, busy = false, front = -1;      // camera of the last frame; a blow is being worked out or shown
  let pending = 0, quick = false, settle = 0;
  const last = () => ops[ops.length - 1];
  const alive = () => layout().pieces.filter((p) => !p.gone);
  const shown = () => alive().filter((p) => !focus || focus.has(p.id));
  const room = () => {                            // how many more cracks can be drawn; each one adds a piece
    const left = alive(), bounds = new Set();
    for (const p of left) for (const [k] of p.sides) bounds.add(k);
    return Math.min(MAXC - bounds.size, MAXP - left.length);
  };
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
    tex = skinTex = breakTex = pickFbo = null; slots = [];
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

  let nets = null;                                     // one download, also when another block is picked meanwhile
  const loadNet = () => (nets = nets || loadNets().finally(() => { nets = null; }));
  async function loadNets() {
    if (!cracks) { status("Downloading the crack network\u2026"); cracks = await CrackModel.load("assets/cracks/"); }
    if (!net && !netFailed) {
      status("Downloading the fracture network\u2026");
      try {
        const [man, weights] = await FractureModel.read("assets/fracture/");
        net = { man, weights, handles: (material) => !!man.luminance[material] };
      } catch (e) { withoutNet(e); }
    }
    if (!worker && !alone) {
      try { startWorker(); await ask("start", [[cracks.man, cracks.weights], net && [net.man, net.weights]]); }
      catch (e) { stopWorker(e); }
    }
    if (alone && net && !net.model) { try { net.model = new FractureModel(net.man, net.weights); } catch (e) { withoutNet(e); } }
  }
  function withoutNet(e) { net = null; netFailed = true; console.warn("The fracture network does not run here, so breaks keep the stored relief.", e); }

  // The networks work beside the page, in break-worker.js, so that the page can be scrolled and the block turned
  // meanwhile.  Where that fails, such as in a browser without WebGL2 in a worker, they work in the page itself.
  function startWorker() {
    worker = new Worker("assets/break-worker.js?v=20261230a");
    worker.onmessage = ({ data }) => {
      const { yes, no } = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.error) no(new Error(data.error)); else yes(data.out);
    };
    worker.onerror = (e) => { for (const { no } of waiting.values()) no(new Error(e.message || "the worker did not start")); waiting.clear(); };
  }
  function stopWorker(e) {
    console.warn("The networks work in the page itself, which stands still meanwhile.", e);
    if (worker) worker.terminate();
    worker = null; alone = true; waiting.clear();
  }
  const ask = (which, what) => new Promise((yes, no) => { waiting.set(++calls, { yes, no }); worker.postMessage({ id: calls, which, what }); });
  const painted = () => (alone ? new Promise((r) => setTimeout(r, 20)) : null);   // let the page show its message before it stands still
  async function predict(which, ...what) {
    if (worker) { try { return await ask(which, what); } catch (e) { stopWorker(e); } }
    if (which === "cracks") return cracks.predict(...what);
    net.model = net.model || new FractureModel(net.man, net.weights);
    return net.model.predict(...what);
  }

  async function loadBlock(b) {
    const token = ++loadToken;
    loading = b.name;
    press(b.name);
    status("Downloading " + b.label + "\u2026");
    let replaced = false;                             // set once the block on screen has been overwritten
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
      voxels = packed; replaced = true;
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
      ops = []; whole(); changed();                            // a new block is whole
      $("cSize").textContent = W + " \u00d7 " + H + " \u00d7 " + D + " voxels, " + ((c.bytes + h.bytes + (k ? k.bytes : 0)) / 1e6).toFixed(1) + " MB";
      const M = (n) => (n / 1e6).toFixed(2) + " M parameters";
      $("cGen").textContent = "Inside: split model" + (b.params > 0 ? ", " + M(b.params) : "") + (b.steps > 0 ? ", step " + fmt(b.steps) : "") +
        ". Outside: " + (b.skin ? "texture model" + (b.skin.params > 0 ? ", " + M(b.skin.params) : "") : b.outside === "solid" ? "the same solid, so edges and corners match" : "the same model") + "." +
        " Where it cracks: crack network, " + M(cracks.man.params) + "." +
        (predicts() ? " Broken faces: fracture network, " + M(net.man.params) + "." : "");
      const note = $("cBlockNote");
      note.hidden = !b.note || predicts(); note.textContent = b.note || "";
      status(START);
      refresh();
    } catch (e) {
      if (token !== loadToken) return;
      loading = null;
      const why = "Could not load " + b.label + ": " + (e && e.message ? e.message : e) + ".";
      if (block && !replaced) { status(why + " Still showing " + block.label + "."); press(block.name); }
      else { block = null; status(""); fail(why); }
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
      skinFit = [1, 1, 0]; skin = null;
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
      skinFit = [cw, ch, 1]; skin = { cw, ch, layers };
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
    const geo = [], pieces = [{ id: 0, sides: [], path: [] }];
    const split = (target, k) => {
      const base = pieces[target];
      pieces[target] = { id: target, sides: base.sides.concat([[k, -1]]), path: base.path };
      pieces.push({ id: pieces.length, sides: base.sides.concat([[k, 1]]), path: base.path });
      return pieces.length - 1;
    };
    const part = (i, o, b) => { pieces[i].path = pieces[i].path.concat([[o, b]]); };
    ops.forEach((op, o) => {
      const at = op.target = Math.max(0, Math.min(op.target, pieces.length - 1));
      if (op.tool === "delete") { pieces[at].gone = true; return; }       // its number stays taken, so the others keep theirs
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
      if (op.tool === "chip") {                       // a chip: the piece keeps its number and the chip gets the next one
        geo.push(op.cracks[0]);
        const other = split(at, geo.length - 1);
        part(at, o, 0); part(other, o, 1);
        if (op.off) pieces[other].gone = true;      // it has fallen away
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
  function changed() {                                 // also drops what no longer exists, after an undo or a delete
    laid = null;
    const there = new Set(alive().map((p) => p.id));
    if (!there.has(picked)) picked = -1;
    if (focus) { focus = new Set([...focus].filter((id) => there.has(id))); if (!focus.size || focus.size === there.size) focus = null; }
  }
  function whole() { picked = -1; focus = null; st.tool = "hit"; }

  // Points in a piece: those of the coarse grid, or of a fine one where the piece is too small for that.
  function pointsIn(piece) {
    if (piece.points) return piece.points;
    const { geo } = layout();
    let points = grid.filter((p) => inPiece(piece.sides, geo, p));
    if (points.length < 200) {
      points = [];
      for (let x = 0; x <= FINE; x++) for (let y = 0; y <= FINE; y++) for (let z = 0; z <= FINE; z++) {
        const p = [(2 * x / FINE - 1) * half[0], (2 * y / FINE - 1) * half[1], (2 * z / FINE - 1) * half[2]];
        if (inPiece(piece.sides, geo, p)) points.push(p);
      }
    }
    return (piece.points = points);
  }
  // The outermost points of a piece, for fitting it into the view.
  function corners(piece) {
    if (piece.corners) return piece.corners;
    const points = pointsIn(piece), out = new Set();
    if (points.length) for (let x = -2; x <= 2; x++) for (let y = -2; y <= 2; y++) for (let z = -2; z <= 2; z++) {
      let best = points[0], most = -1e9;
      for (const p of points) { const v = p[0] * x + p[1] * y + p[2] * z; if (v > most) { most = v; best = p; } }
      out.add(best);
    }
    return (piece.corners = [...out]);
  }

  // How one part of an operation moves when the block is opened: a rotation about a point, then a shift.
  function motion(op, o, b) {
    const open = st.open / 60 * (op.grow == null ? 1 : op.grow), first = o === 0;
    if (op.tool === "saw") {                          // the two sides of the first cut open like a book
      const s = b ? 1 : -1, g = op.cut;
      if (g.far == null) g.far = Math.min.apply(null, grid.map((p) => dot(p, g.t1)));   // once a cut, not once a frame
      const far = g.far;
      return { rot: rotation(g.t2, first ? s * open * 52 * Math.PI / 180 : 0), about: add(add([0, 0, 0], g.n, g.d), g.t1, far), shift: add([0, 0, 0], g.n, s * 0.05 * open) };
    }
    if (op.tool === "chip") {                         // the chip lifts off the face and turns; the rest stays
      const none = { rot: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], about: op.point, shift: [0, 0, 0] };
      return b ? { rot: rotation(op.cracks[0].t1, 25 * open * Math.PI / 180), about: op.point, shift: add([0, 0, 0], op.inward, -0.12 * open) } : none;
    }
    // Pieces of a blow fall away from its axis, turning about the far end of it.
    const r = op.away[b], out = add([0, 0, 0], op.inward, -1);
    return { rot: rotation(norm(cross(out, r)), (first ? 21 : 13) * open * Math.PI / 180), about: op.far, shift: add([0, 0, 0], r, 0.07 * open) };
  }
  const product = (a, b) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
  const turned = (m) => [0, 1, 2].map((i) => [m[0][i], m[1][i], m[2][i]]);

  function scene() {
    const { geo } = layout(), pts = [], cuts = new Set();
    const parts = shown().map((piece) => {
      let rot = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], move = [0, 0, 0];     // x -> rot x + move, latest operation first
      for (const [o, b] of piece.path.slice().reverse()) {
        const m = motion(ops[o], o, b);
        move = add(add(apply(m.rot, add(move, m.about, -1)), m.about, 1), m.shift, 1);
        rot = product(m.rot, rot);
      }
      for (const p of focus ? corners(piece) : piece.rim) pts.push(add(apply(rot, p), move, 1));
      const sides = piece.sides.map(([k, side]) => [geo[k], side]);
      for (const [g] of sides) cuts.add(g);
      return { id: piece.id, sides, rot, off: apply(turned(rot), move) };
    });
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const p of pts) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
    if (!pts.length) { pts.push([0, 0, 0]); lo.fill(0); hi.fill(0); }
    place(cuts);
    return { parts, pts, centre: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2] };
  }

  // ---- the hammer ---------------------------------------------------------------------------------
  function hash(a, b, c) {                             // a number from 0 to 1 fixed by three integers
    let h = Math.imul(a | 0, 0x9E3779B1) ^ Math.imul(b | 0, 0x85EBCA77) ^ Math.imul(c | 0, 0xC2B2AE3D);
    h = Math.imul(h ^ (h >>> 15), 0x2C1B3C6D); h = Math.imul(h ^ (h >>> 12), 0x297A2D39);
    return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
  }
  function voxelAt(p) {
    const [W, H, D] = block.size, at = (t, n) => Math.min(n - 1, Math.max(0, Math.floor((t * 0.5 + 0.5) * n)));
    return 4 * ((at(p[2] / half[2], D) * H + at(-p[1] / half[1], H)) * W + at(p[0] / half[0], W));
  }

  // The color of the block's outside at a point of face `axis`, `sign`, as an index into skin.layers.
  function skinAt(p, axis, sign) {
    const at = (a, flip) => ((flip ? -1 : 1) * p[a] / half[a] * 0.5 + 0.5) * block.size[a];
    const s = axis === 0 ? at(2) : at(0), v = axis === 1 ? at(2) : at(1, true), keep = (x, n) => Math.min(n - 1, Math.max(0, Math.floor(x)));
    return 4 * (((axis * 2 + (sign > 0 ? 1 : 0)) * skin.ch + keep(v, skin.ch)) * skin.cw + keep(s, skin.cw));
  }

  // Where the line from p along d runs through a piece: how far along it enters and leaves, and the axis of the
  // block's face it enters through, or -1 for a broken or sawn face.  Null when it misses the piece.
  function through(p, d, sides, geo) {
    let enter = -1e9, leave = 1e9, axis = -1;
    for (let a = 0; a < 3; a++) {
      if (Math.abs(d[a]) < 1e-9) { if (Math.abs(p[a]) > half[a]) return null; continue; }
      const one = (-half[a] - p[a]) / d[a], two = (half[a] - p[a]) / d[a];
      if (Math.min(one, two) > enter) { enter = Math.min(one, two); axis = a; }
      leave = Math.min(leave, Math.max(one, two));
    }
    if (leave <= enter) return null;
    if (!sides.length) return [enter, leave, axis];
    const there = (z) => inPiece(sides, geo, add(p, d, z)), step = 3 * vox, skim = 0.25 * vox;
    const edge = (from, way, end) => {                   // walk in from one end until the piece starts, then close in on the spot
      if (there(from + way * skim)) return from;
      let z = from + way * step;
      while ((end - z) * way > 0 && !there(z)) z += way * step;
      if ((end - z) * way <= 0) return null;
      let out = z - way * step;
      for (let k = 0; k < 4; k++) { const m = (out + z) / 2; if (there(m)) z = m; else out = m; }
      return z;
    };
    const first = edge(enter, 1, leave);
    if (first === null) return null;
    const final = edge(leave, -1, first);
    return final === null ? null : [first, final, first === enter ? axis : -1];
  }

  // Ask the network where the cracks of a blow go.  (e1, e2) are directions across the blow.  Each place of the
  // network's map is a line through the piece along the blow.  A hammer head is wide, so a blow close to an
  // edge is first moved INSET voxels in.  Returns the cracks as lists of [du, dv], in voxels from op.point.
  async function findCracks(op, sides, geo, e1, e2) {
    const across = (p, u, v) => add(add(p, e1, u * vox), e2, v * vox), thin = Math.min(3 * vox, 0.1 * op.depth);
    const line = (u, v) => { const z = through(across(op.point, u, v), op.inward, sides, geo); return z && z[1] - z[0] > thin ? z : null; };
    const turn = (k, n) => [Math.cos(2 * Math.PI * k / n), Math.sin(2 * Math.PI * k / n)];
    const room = (u, v, r) => { for (let k = 0; k < 16; k++) { const [c, s] = turn(k, 16); if (!line(u + r * c, v + r * s)) return false; } return true; };
    search: for (const r of [INSET, INSET / 2, INSET / 4]) {
      for (let d = 0; d <= 2.5 * r; d += 1) for (let k = 0; k < (d ? 24 : 1); k++) {
        const [c, s] = turn(k, 24), z = room(d * c, d * s, r) && line(d * c, d * s);
        if (z) { op.point = add(across(op.point, d * c, d * s), op.inward, z[0]); break search; }
      }
    }
    const grain = GRAIN[block.name], at = [dot(op.point, e1) / vox, dot(op.point, e2) / vox], middle = line(0, 0);
    op.far = add(op.point, op.inward, middle ? middle[1] : op.depth);                     // where the blow would come out
    let z = null;                                                                         // the line of the place being read
    const x = cracks.features({
      material: block.name, energy: op.power, at, grain: grain ? [dot(grain, e1), dot(grain, e2)] : [0, 0],
      seed: Math.floor(hash(Math.round(op.inward[0] * 50), Math.round(op.inward[1] * 50), Math.round(op.inward[2] * 50)) * 2147483647),
      inside: (u, v) => !!(z = line(u - at[0], v - at[1])),
      color: (u, v, k) => {
        const p = add(across(op.point, u - at[0], v - at[1]), op.inward, z[0] + (k < 0 ? 0 : (k + 0.5) / CrackModel.DEPTHS * (z[1] - z[0])));
        if (k < 0 && skin && z[2] >= 0) { const i = skinAt(p, z[2], -op.inward[z[2]]); return [skin.layers[i], skin.layers[i + 1], skin.layers[i + 2]]; }
        const i = voxelAt(p); return [voxels[i], voxels[i + 1], voxels[i + 2]];
      },
    });
    return predict("cracks", x);
  }

  // A crack as a height over a plane: h(u) at whole voxels u along the plane, from the points [u, h] of the
  // crack on one side of the blow.  A height has one value at every u, so a crack that doubles back is cut
  // short there, and slopes stay under STEEPEST, which the ray caster counts on.
  function profile(points, reach) {
    const h = new Float32Array(reach + 1); let u0 = 0, h0 = 0, u = 0;
    for (const [pu, ph] of points) {
      const u1 = Math.max(pu, u0 + Math.abs(ph - h0) / STEEPEST);
      if (u1 <= u0) continue;
      for (; u <= Math.min(reach, u1); u++) h[u] = h0 + (ph - h0) * (u - u0) / (u1 - u0);
      u0 = u1; h0 = ph;
    }
    for (; u <= reach; u++) h[u] = h0;
    return h;
  }
  function shapeOf(ahead, behind) {                    // the two sides joined, with the corner at the point rounded off
    const reach = WINDOW; let h = new Float32Array(2 * reach + 1);
    const a = profile(ahead, reach), b = profile(behind, reach);
    for (let u = 0; u <= reach; u++) { h[reach + u] = a[u]; h[reach - u] = b[u]; }
    for (let k = 0; k < 4; k++) h = h.map((v, i) => (i && i < 2 * reach ? 0.25 * h[i - 1] + 0.5 * v + 0.25 * h[i + 1] : v));
    return (u) => { const x = Math.min(2 * reach - 1e-3, Math.max(0, u + reach)), i = Math.floor(x); return h[i] * (1 - x + i) + h[i + 1] * (x - i); };
  }

  // Turn the network's cracks into surfaces.  The two that run most nearly opposite each other share the
  // first one.  Every further crack is one more surface that splits the part it runs into.
  function buildCracks(op, paths, e1, e2) {
    const arms = paths.map((path) => {                 // the angle of a crack: towards its far half
      let x = 0, y = 0;
      for (const p of path.slice(path.length >> 1)) { x += p[0]; y += p[1]; }
      return { path, angle: (Math.atan2(y, x) * 180 / Math.PI + 360) % 360 };
    });
    const arm = (deg) => add(add([0, 0, 0], e1, Math.cos(deg * Math.PI / 180)), e2, Math.sin(deg * Math.PI / 180));
    const gap = (a, b) => (((b - a) % 360) + 360) % 360;
    // The points of a crack over the plane with directions t (along) and n (across), given as angles.
    const over = (path, t) => { const c = Math.cos(t * Math.PI / 180), s = Math.sin(t * Math.PI / 180); return path.map(([x, y]) => [x * c + y * s, y * c - x * s]); };
    let pair = [0, 1];
    for (let i = 0; i < arms.length; i++) for (let j = i + 1; j < arms.length; j++) {
      if (Math.abs(gap(arms[i].angle, arms[j].angle) - 180) < Math.abs(gap(arms[pair[0]].angle, arms[pair[1]].angle) - 180)) pair = [i, j];
    }
    let [i, j] = pair.map((k) => arms[k]);
    if (gap(i.angle, j.angle) > 180) [i, j] = [j, i];
    const wide = gap(i.angle, j.angle), mid = i.angle + wide / 2, along = mid + 90;       // the plane runs from i to j
    const first = frame(arm(mid), arm(along), op.point);
    const right = (points) => points.map(([u, h]) => [u, -h]);                            // heights count towards the side of mid
    first.shape = shapeOf(right(over(j.path, along)), right(over(i.path, along)).map(([u, h]) => [-u, h]));
    op.cracks = [first];
    const parts = [{ from: j.angle, size: 360 - wide }, { from: i.angle, size: wide }];
    arms.forEach((a, k) => {
      if (pair.includes(k)) return;
      const id = parts.findIndex((s) => gap(s.from, a.angle) < s.size), s = parts[id], before = gap(s.from, a.angle);
      // Behind the point this surface must stay out of the part it splits, so it bends into the rest there.
      const rest = 360 - s.size, centre = s.from + s.size + rest / 2, back = a.angle + 180;
      const off = gap(centre, back + 180) - 180, free = Math.max(0, rest / 2 - 15), lean = Math.max(-free, Math.min(free, off)) - off;
      const slope = Math.tan(Math.max(-60, Math.min(60, lean)) * Math.PI / 180);
      const g = frame(arm(a.angle + 90), arm(a.angle), op.point);
      g.shape = shapeOf(over(a.path, a.angle), [[WINDOW, -slope * WINDOW]]);
      g.part = id; op.cracks.push(g);
      parts[id] = { from: s.from, size: before }; parts.push({ from: a.angle, size: s.size - before });
    });
    op.away = parts.map((s) => arm(s.from + s.size / 2));
  }

  // The heights of one crack over its plane, in block units: the path the crack network drew and the break.
  // Returns the milliseconds the fracture network took.
  async function breakAlong(op, g, points, seed) {
    const us = points.map((p) => dot(p, g.t1) / vox), vs = points.map((p) => dot(p, g.t2) / vox);
    const u0 = Math.floor(Math.min.apply(null, us)) - MARGIN, v0 = Math.floor(Math.min.apply(null, vs)) - MARGIN;
    const size = (list, from) => Math.min(WINDOW, Math.ceil((Math.max.apply(null, list) + MARGIN - from) / 4) * 4);
    const w = size(us, u0), h = size(vs, v0), data = new Float32Array(w * h), color = new Uint8Array(w * h * 4), stored = new Float32Array(w * h);
    const pu = dot(op.point, g.t1), pv = dot(op.point, g.t2), path = Float32Array.from({ length: w }, (_, x) => g.shape(u0 + x + 0.5 - pu / vox) * vox);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const u = (u0 + x + 0.5) * vox, v = (v0 + y + 0.5) * vox, k = y * w + x;
      data[k] = path[x];
      const i = voxelAt(add(add(add([0, 0, 0], g.n, g.d + data[k]), g.t1, u), g.t2, v));
      color[4 * k] = voxels[i]; color[4 * k + 1] = voxels[i + 1]; color[4 * k + 2] = voxels[i + 2]; color[4 * k + 3] = 255;
      stored[k] = voxels[i + 3] / 255 - 0.5;
    }
    let spent = 0, predicted = null;
    if (predicts()) {
      try {
        const out = await predict("fracture", { color, w, h, material: block.name, seed, u0, v0, strike: [pu / vox, pv / vox, op.power] });
        predicted = out.height; spent = out.networkMs + out.polishMs;
      } catch (e) { withoutNet(e); }
    }
    const deep = storedDeep();
    let most = 0;
    for (let k = 0; k < data.length; k++) { data[k] += (predicted ? predicted[k] * STONE.predicted : stored[k] * deep) * vox; most = Math.max(most, Math.abs(data[k])); }
    g.win = [u0, v0, w, h]; g.data = data; g.range = 2.02 * most + 1e-6;
    return spent;
  }
  // Voxels of depth that a stored height of 1 stands for, for a break that takes the block's own relief and for
  // the outer faces.  Stone keeps a share of it, to be as steep as real stone.
  function storedDeep() {
    return (GRAIN[block.name] ? 1 : STONE.stored) * Math.min(Number.isFinite(block.relief) ? Math.abs(block.relief) : 16, RELIEF_CAP * Math.max.apply(null, block.size));
  }
  // Give every surface that is drawn a place in the shader's lists.  Those that keep bounding something stay put.
  function place(cuts) {
    for (let k = 0; k < MAXC; k++) if (!cuts.has(slots[k])) slots[k] = null;
    for (const g of cuts) if (!slots.includes(g)) {
      const k = slots.indexOf(null);
      if (k < 0) throw new Error("more surfaces than the shader can draw");
      slots[k] = g;
      if (g.data) upload(g, k);
    }
  }
  function upload(g, layer) {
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
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layer, w, h, 1, gl.RED, gl.FLOAT, g.data.map((v) => v / g.range + 0.5));
    gl.activeTexture(gl.TEXTURE0);
  }

  // One blow at a point of a piece, seen along `ray`.  `into` points straight into the face that is hit.
  async function strike(target, point, into, ray) {
    if (busy || !block) return;
    const left = room();
    if (left < 1) { status("That is as many pieces as this demo can draw. Delete some, undo, or start over."); return; }
    busy = true; labels();
    const turn = loadToken;                                              // another one, once the block was loaded anew meanwhile
    status("Working out the cracks\u2026");
    const { geo, pieces } = layout(), sides = pieces[target].sides, points = pointsIn(pieces[target]), before = pieces.length;
    // A bump on a broken face can look at you while the face as a whole does not.  The hammer then bites as it comes.
    const { d: inward, share } = dot(ray, into) > 0.02 ? CrackModel.drive(ray, into.map((v) => -v)) : { d: ray, share: 1 };
    const op = { tool: "hammer", target, point, inward, power: st.power * share, cracks: [], grow: 0 };
    op.seed = Math.floor(hash(Math.round(point[0] * 500), Math.round(point[1] * 500), Math.round(point[2] * 500)) * 2147483647);
    op.depth = Math.max.apply(null, points.concat([point]).map((p) => dot(add(p, point, -1), inward)));
    const lead = Math.abs(inward[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const e1 = norm(add(lead, inward, -dot(lead, inward))), e2 = cross(inward, e1);
    await new Promise((r) => setTimeout(r, 20));
    const found = await findCracks(op, sides, geo, e1, e2);
    if (turn !== loadToken) return;
    if (found.paths.length < 2) {                                        // one crack alone does not take a piece apart
      busy = false; labels();
      if (op.power < 0.6) {
        status(share < 0.8 ? "The hammer slipped and it held. Turn the block to look at that spot more directly." : "It held. Try hitting it harder, or closer to an edge.");
        return;
      }
      // It still takes a chip off, along the crack the network did find, else the way the hammer slid.
      const face = norm(into), path = found.paths[0];
      let lean = add(ray, face, -dot(ray, face));
      if (path && path.length) {
        let su = 0, sv = 0;
        for (let i = path.length >> 1; i < path.length; i++) { su += path[i][0]; sv += path[i][1]; }
        const l = Math.hypot(su, sv) || 1;
        lean = add(add([0, 0, 0], e1, 0.8 * su / l), e2, 0.8 * sv / l);
      }
      return takeChip(target, point, face, op.power, CHIP.radius * Math.sqrt(op.power), lean, "It did not split, but a small chip came off where you hit it.");
    }
    buildCracks(op, found.paths.slice(0, Math.min(left + 1, ARMS)), e1, e2);
    let spent = found.ms;
    for (let k = 0; k < op.cracks.length; k++) {
      const g = op.cracks[k], on = k ? points.filter((p) => (g.part === 0 ? offsetAt(op.cracks[0], p) < 0 : offsetAt(op.cracks[0], p) >= 0) || g.part > 1) : points;
      if (predicts()) { status("Working out broken face " + (k + 1) + " of " + op.cracks.length + "\u2026"); await painted(); }
      spent += await breakAlong(op, g, on.concat([op.point, op.far]), (op.seed + 977 * k) >>> 0);
      await new Promise((r) => setTimeout(r));
      if (turn !== loadToken) return;
    }
    ops.push(op); picked = -1;
    if (focus) for (let id = before; id < before + op.cracks.length; id++) focus.add(id);   // zoomed in, the new pieces stay in view
    changed(); labels();
    const parts = op.cracks.length + 1;
    status((parts === 2 ? "It split in two." : parts + " cracks, " + parts + " pieces.") + " The networks took " + (spent / 1000).toFixed(1) + " seconds.");
    show(op);
  }
  // The direction along a face that a push or a lean gives, or any direction along it.
  function along(into, lean) {
    let l = add(lean, into, -dot(lean, into));
    if (Math.hypot(l[0], l[1], l[2]) < 1e-6) { const lead = Math.abs(into[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]; l = add(lead, into, -dot(lead, into)); }
    return norm(l);
  }
  // A bowl under the point, stretched along the lean.  Used where the crack network finds no chip.
  function bowl(into, radius, lean) {
    const stretch = Math.min(1, Math.hypot(lean[0], lean[1], lean[2])), ra = radius * (1 + 0.6 * stretch);
    const deep = CHIP.depth * radius;
    return { l: along(into, lean), left: ra, right: ra, wide: radius * (1 - 0.2 * stretch), depth: (a, ext) => deep * (1 - (a / ext) ** 2), most: deep };
  }
  // A chip as the crack network sees it: the section along the chisel, u the way it slides and v into the piece,
  // as in the chisel blows it learned from (scripts/train/train_cracks.py --edge).  The cracks that come back to the
  // face, or stop well short of the far side, bound the chip; their depth along u is its depth, both kept within a
  // few times the tool's size.  Null when none does.
  async function chipShape(target, point, into, lean, power, radius) {
    if (!cracks) return null;
    const { geo, pieces } = layout(), sides = pieces[target].sides, l = along(into, lean), edge = cross(into, l);
    const start = add(point, into, 2 * vox), at = [dot(start, l) / vox, dot(start, into) / vox], grain = GRAIN[block.name];
    const place = (u, v) => add(add(start, l, (u - at[0]) * vox), into, (v - at[1]) * vox);
    const x = cracks.features({
      material: block.name, energy: power, at, grain: grain ? [dot(grain, l), dot(grain, into)] : [0, 0],
      seed: Math.floor(hash(Math.round(point[0] * 70), Math.round(point[1] * 70), Math.round(point[2] * 70)) * 2147483647),
      inside: (u, v) => inPiece(sides, geo, place(u, v)),
      color: (u, v, k) => {
        const i = voxelAt(add(place(u, v), edge, k < 0 ? 0 : (-CHIP.edge + (k + 0.5) / CrackModel.DEPTHS * 2 * CHIP.edge) * vox));
        return [voxels[i], voxels[i + 1], voxels[i + 2]];
      },
    });
    // A crack that ends near the face, or well short of the far side, bounds a chip; one that runs on would split the piece.
    const chord = through(add(point, into, -vox), into, sides, geo), far = Math.max(CHIP.back, Math.min(2.5 * radius, chord ? 0.4 * (chord[1] - chord[0]) / vox : 0));
    const back = (await predict("cracks", x, CHIP.sliver)).paths.filter((p) => p.length > 2 && p[p.length - 1][1] < far);
    const side = (s) => back.filter((p) => p[p.length - 1][0] * s > 0).sort((a, b) => Math.abs(a[a.length - 1][0]) - Math.abs(b[b.length - 1][0]))[0];
    const r = side(1), q = side(-1);
    if (!r && !q) return null;
    const reach = (p) => Math.min(3 * radius, Math.max(4, Math.abs(p[p.length - 1][0])));   // a chisel's chip stays near its size
    const curve = (p) => profile(p.map(([du, dv]) => [Math.abs(du), Math.max(0, dv + 2)]), Math.ceil(reach(p)) + 1);
    const one = r || q, right = r ? reach(r) : 0.35 * reach(q), left = q ? reach(q) : 0.35 * reach(r);
    const cr = curve(r || one), cq = curve(q || one), sr = r ? 1 : reach(one) / right, sq = q ? 1 : reach(one) / left;
    const look = (h, a) => { const i = Math.min(h.length - 1, Math.floor(a)), f = Math.min(1, a - i); return h[i] * (1 - f) + h[Math.min(h.length - 1, i + 1)] * f; };
    let most = 0;
    for (const v of cr) most = Math.max(most, v);
    for (const v of cq) most = Math.max(most, v);
    return { l, left, right, wide: CHIP.wide * (left + right), most: Math.max(most, 1),
             depth: (a, ext, s) => Math.min(1, 4 * (1 - a / ext)) * (s > 0 ? look(cr, a * sr) : look(cq, a * sq)) };
  }
  // A flake under the point: the part of the piece above a surface whose plane is the struck face, with the
  // normal out of the piece, so the chip is on the far side of it and the rest keeps the piece's number.
  async function makeChip(target, point, into, power, shape) {
    const g = frame(into.map((v) => -v), shape.l, point);
    const pu = dot(point, g.t1) / vox, pv = dot(point, g.t2) / vox, wc = Math.max(2, shape.wide);
    const u0 = Math.floor(pu - 1.5 * shape.left) - 4, v0 = Math.floor(pv - 1.5 * wc) - 4;
    const w = Math.min(WINDOW, Math.ceil((1.5 * (shape.left + shape.right) + 8) / 4) * 4), h = Math.min(WINDOW, Math.ceil((3 * wc + 8) / 4) * 4);
    const data = new Float32Array(w * h), color = new Uint8Array(w * h * 4), stored = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const a = u0 + x + 0.5 - pu, c = v0 + y + 0.5 - pv, k = y * w + x, s = a >= 0 ? 1 : -1, ext = Math.max(1, s > 0 ? shape.right : shape.left);
      const r2 = (a / ext) ** 2 + (c / wc) ** 2, across = wc * Math.sqrt(Math.max(1e-6, 1 - (a / ext) ** 2));
      // Inside the outline the depth of the crack, rounded off across; past it the surface climbs clear of the piece.
      data[k] = (r2 < 1 ? -shape.depth(Math.abs(a), ext, s) * (1 - (c / across) ** 2) : 6 * shape.most * (r2 - 1)) * vox;
      const i = voxelAt(add(add(add([0, 0, 0], g.n, g.d + data[k]), g.t1, (u0 + x + 0.5) * vox), g.t2, (v0 + y + 0.5) * vox));
      color[4 * k] = voxels[i]; color[4 * k + 1] = voxels[i + 1]; color[4 * k + 2] = voxels[i + 2]; color[4 * k + 3] = 255;
      stored[k] = voxels[i + 3] / 255 - 0.5;
    }
    let spent = 0, predicted = null;
    if (predicts()) {
      try {
        const seed = Math.floor(hash(Math.round(point[0] * 500), Math.round(point[1] * 500), Math.round(point[2] * 500)) * 2147483647);
        const out = await predict("fracture", { color, w, h, material: block.name, seed, u0, v0, strike: [pu, pv, power] });
        predicted = out.height; spent = out.networkMs + out.polishMs;
      } catch (e) { withoutNet(e); }
    }
    const deep = storedDeep();
    let most = 0;
    for (let k = 0; k < data.length; k++) { data[k] += CHIP.relief * (predicted ? predicted[k] * STONE.predicted : stored[k] * deep) * vox; most = Math.max(most, Math.abs(data[k])); }
    g.win = [u0, v0, w, h]; g.data = data; g.range = 2.02 * most + 1e-6;
    // Only a chip that holds some of the piece is a chip.
    const sides = layout().pieces[target].sides, geo = layout().geo, ext = Math.max(shape.left, shape.right);
    let inside = 0;
    for (let i = -6; i <= 6; i++) for (let j = -6; j <= 6; j++) for (let k = 1; k <= 3; k++) {
      const p = add(add(add(point, g.t1, i * ext / 6 * vox), g.t2, j * wc / 6 * vox), into, k * shape.most / 4 * vox);
      if (inPiece(sides, geo, p) && offsetAt(g, p) >= 0) inside++;
    }
    if (inside < 3) return null;
    return { op: { tool: "chip", target, point, inward: into, far: point, power, cracks: [g], away: [[0, 0, 0], into.map((v) => -v)], grow: 0 }, spent };
  }
  async function takeChip(target, point, into, power, radius, lean, said) {
    if (busy || !block) return;
    if (MAXP - alive().length < 1 || room() < 1) { status("That is as many pieces as this demo can draw. Delete some, undo, or start over."); return; }
    busy = true; labels();
    const turn = loadToken;
    status("Working out the chip\u2026"); await painted();
    const learned = await chipShape(target, point, into, lean, power, radius);
    if (turn !== loadToken) return;
    const drawn = learned && await makeChip(target, point, into, power, learned), made = drawn || await makeChip(target, point, into, power, bowl(into, radius, lean));
    if (turn !== loadToken) return;
    busy = false;
    if (!made) { labels(); status("Nothing came off there."); return; }
    ops.push(made.op); picked = -1; busy = true;
    changed(); labels();
    status(said + (drawn ? " The crack network drew its outline." : "") + (made.spent ? " The fracture network took " + (made.spent / 1000).toFixed(1) + " seconds." : ""));
    show(made.op);
  }
  // A chisel: a small chip under the point, pushed the way the chisel slides along the face.
  function chisel(target, point, into, ray) {
    const face = norm(into), push = add(ray, face, -dot(ray, face)).map((v) => 2 * v);
    return takeChip(target, point, face, st.power * 0.6, CHIP.chisel * Math.sqrt(Math.max(0.25, st.power * 0.6)), push, "A chip came off.");
  }

  // The cracks run out from the point, then the pieces fall apart.
  function show(op) {
    const done = () => { op.grow = 1; front = -1; busy = false; if (op.tool === "chip") { op.off = true; changed(); } labels(); draw(false); };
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
    const part = view.s.parts[id[0] - 1], piece = part.id, cut = slots[id[1] - 1], inward = [0, 0, 0];
    const ray = norm(add(at, add(apply(turned(part.rot), view.cam), part.off, -1), -1));  // from the eye to the point, as the piece sees it
    if (cut) {
      const side = part.sides.find(([g]) => g === cut);
      return { piece, point: at, ray, inward: add(inward, cut.n, side ? side[1] : 1) };
    }
    inward[id[2] >> 1] = id[2] & 1 ? -1 : 1;
    return { piece, point: at, ray, inward };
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
    let centre = s.centre; dist = Math.max(dist, CLOSEST / FOV_TAN);
    if (glide) {                                     // on the way from one fit to the next
      const t = Math.min(1, (performance.now() - glide.start) / 450), e = t * t * (3 - 2 * t);
      centre = add(add([0, 0, 0], glide.centre, 1 - e), s.centre, e); dist = glide.dist + (dist - glide.dist) * e;
      if (t < 1) draw(true); else glide = null;
    }
    const cam = add(centre, dir, dist);
    const lod = Math.min(4, Math.max(0, Math.log2(2 * dist * FOV_TAN / bh / vox)));
    view = { s, centre, dist, cam };

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, bw, bh);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D_ARRAY, breakTex); gl.uniform1i(uni.uBreak, 2);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D_ARRAY, skinTex); gl.uniform1i(uni.uSkinTex, 1);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex); gl.uniform1i(uni.uVol, 0);
    gl.uniform3fv(uni.uSkinFit, skinFit); gl.uniform3fv(uni.uDim, block.size); gl.uniform3fv(uni.uHalf, half);
    gl.uniform2f(uni.uRes, bw, bh); gl.uniform2f(uni.uTan, FOV_TAN * aspect, FOV_TAN);
    gl.uniform3fv(uni.uCam, cam); gl.uniform3fv(uni.uRight, right); gl.uniform3fv(uni.uUp, up); gl.uniform3fv(uni.uFwd, fwd);
    const list = (n) => new Float32Array(n), CN = list(MAXC * 4), CT1 = list(MAXC * 4), CT2 = list(MAXC * 4), BR = list(MAXC * 4);
    const op = ops.filter((k) => k.tool !== "delete").pop(), blow = op && (op.tool === "hammer" || op.tool === "chip") ? op : null, shut = st.open === 0 && front < 0;
    let count = 0;
    slots.forEach((g, k) => {
      if (!g) return;
      count = k + 1;
      CN.set(g.n, 4 * k); CN[4 * k + 3] = g.d; CT1.set(g.t1, 4 * k); CT1[4 * k + 3] = g.range;
      CT2.set(g.t2, 4 * k); CT2[4 * k + 3] = shut || (blow && blow.cracks.includes(g)) ? 1 : 0;
      if (g.win) BR.set(g.win, 4 * k);
    });
    const PRot = list(MAXP * 9), POff = list(MAXP * 3), PSide = new Uint32Array(MAXP * 2);
    s.parts.forEach((part, i) => {
      PRot.set(columns(part.rot), 9 * i); POff.set(part.off, 3 * i);
      for (const [g, sg] of part.sides) { const k = slots.indexOf(g); PSide[2 * i] |= 1 << k; if (sg > 0) PSide[2 * i + 1] |= 1 << k; }
    });
    gl.uniform1i(uni.uNP, s.parts.length); gl.uniform1i(uni.uNC, count); gl.uniform1i(uni.uPicked, s.parts.findIndex((p) => p.id === picked));
    gl.uniform4fv(uni.uCN, CN); gl.uniform4fv(uni.uCT1, CT1); gl.uniform4fv(uni.uCT2, CT2); gl.uniform4fv(uni.uBR, BR);
    gl.uniform3fv(uni.uHit, blow ? blow.point : [9, 9, 9]); gl.uniform1f(uni.uFront, shut ? 99 : front); gl.uniform1f(uni.uMark, blow ? 1 : 0);
    gl.uniformMatrix3fv(uni.uPRot, false, PRot); gl.uniform3fv(uni.uPOff, POff); gl.uniform2uiv(uni.uPSide, PSide);
    gl.uniform3fv(uni.uBack, canvas.dataset.paper ? [1, 1, 1] : [-1, -1, -1]);
    gl.uniform1f(uni.uLod, lod); gl.uniform1f(uni.uVox, vox); gl.uniform1i(uni.uMode, st.mode);
    gl.uniform1f(uni.uRelief, storedDeep() * vox);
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
    const made = (tool) => ops.filter((k) => k.tool === tool).length, blows = made("hammer"), cuts = made("saw"), gone = made("delete"), chips = made("chip");
    const left = alive().length;
    const many = (n, word) => n + " " + word + (n === 1 ? "" : "s");
    $("cCutInfo").textContent = ops.length ? [blows && many(blows, "hit"), chips && many(chips, "chip"), cuts && many(cuts, "saw cut"), gone && many(gone, "piece") + " deleted"].filter(Boolean).join(", ") + ", " + many(left, "piece") + " left" : "The block is whole";
    document.querySelectorAll("[data-ctool]").forEach((b) => { b.setAttribute("aria-pressed", b.dataset.ctool === st.tool); b.disabled = busy || (b.dataset.ctool === "pick" && left < 2); });
    document.querySelectorAll("#cBlocks button").forEach((b) => { b.disabled = busy; });
    canvas.style.cursor = st.tool === "pick" ? "pointer" : "";
    const alone = picked >= 0 && focus && focus.size === 1;
    $("cZoom").textContent = focus && (picked < 0 || alone) ? "Show all pieces" : "Zoom in on it"; $("cZoom").disabled = busy || (!focus && picked < 0);
    $("cDelete").disabled = busy || picked < 0 || left < 2;
    $("cSaw").disabled = busy || room() < 1; $("cUndo").disabled = busy || !ops.length; $("cReset").disabled = busy;
  }
  const refresh = () => { labels(); draw(false); };
  const START = "Click the block to hit it. The hammer goes in the way you are looking. Drag to turn the block.";

  // ---- working on one piece ----------------------------------------------------------------------
  function useTool(tool) {
    st.tool = tool; if (tool === "hit") picked = -1;
    status(tool === "pick" ? "Click a piece to pick it." : tool === "chisel" ? "Click the block to take a chip off. The chisel slides the way you are looking." : START); refresh();
  }
  function choose(id) {
    picked = id === picked ? -1 : id;
    status(picked < 0 ? "Click a piece to pick it." : "Zoom in on this piece, or delete it."); refresh();
  }
  function reframe(change) {                           // change what is shown, and move the camera there
    const from = view; change();
    glide = from && !calm.matches ? { centre: from.centre, dist: from.dist, start: performance.now() } : null;
    refresh();
  }
  function zoom() {
    if (busy || (picked < 0 && !focus)) return;
    const into = picked >= 0 && !(focus && focus.size === 1);
    reframe(() => { focus = into ? new Set([picked]) : null; picked = -1; if (into) st.tool = "hit"; });
    status(into ? "Only this piece is shown. Click it to hit it, or pick what breaks off and delete it." : "");
  }
  function remove() {
    if (busy || picked < 0 || alive().length < 2) return;
    reframe(() => { ops.push({ tool: "delete", target: picked }); changed(); if (shown().length < 2) st.tool = "hit"; });
    status(st.tool === "hit" ? "Deleted. Click to hit what is left." : "Deleted. Pick another piece, or go back to hitting.");
  }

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
      if (busy || room() < 1) return;
      const [tilt, turn] = PLANES[ops.length % PLANES.length], before = layout().pieces.length;
      const target = picked >= 0 ? picked : shown().reduce((best, p) => (p.count > best.count ? p : best)).id;
      ops.push({ tool: "saw", target, tilt, turn, pos: 0 }); picked = -1;
      if (focus) focus.add(before);
      status("Move the cut with the sliders."); changed(); refresh();
    });
    $("cUndo").addEventListener("click", () => { if (busy) return; reframe(() => { ops.pop(); changed(); if (alive().length < 2) whole(); }); status(ops.length ? "" : START); });
    $("cClose").addEventListener("click", () => { st.open = st.open ? 0 : DEFAULTS.open; refresh(); });
    $("cReset").addEventListener("click", () => { if (busy) return; Object.assign(st, DEFAULTS); reframe(() => { ops = []; whole(); changed(); }); status(START); });
    document.querySelectorAll("[data-ctool]").forEach((b) => b.addEventListener("click", () => { if (!busy) useTool(b.dataset.ctool); }));
    $("cZoom").addEventListener("click", zoom); $("cDelete").addEventListener("click", remove);

    let drag = null;
    const orbit = (dyaw, dpitch) => {
      st.yaw += dyaw; st.pitch = Math.max(-1.45, Math.min(1.45, st.pitch + dpitch)); if (front < 0) draw(true);      // show() draws while the pieces fall apart
    };
    const hit = (x, y) => {
      if (busy || loading) return;
      const at = pick(x, y);
      if (st.tool === "pick") choose(at ? at.piece : -1);
      if (st.tool === "pick" || !at) return;
      const turn = loadToken;
      (st.tool === "chisel" ? chisel : strike)(at.piece, at.point, at.inward, at.ray).catch((e) => {
        if (turn !== loadToken) return;                                  // the block was loaded anew meanwhile
        console.error(e); busy = false; labels(); status("This hit could not be worked out: " + (e && e.message ? e.message : e) + ".");
      });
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
      if (click) hit(e.clientX, e.clientY);
    });
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("keydown", (e) => {
      const step = 0.09, move = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
      if (move) { e.preventDefault(); orbit(move[0], move[1]); }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); remove(); }
      else if (e.key === "Enter" || e.key === " ") {                // a click in the middle of the view
        e.preventDefault(); const r = canvas.getBoundingClientRect(); hit(r.left + r.width / 2, r.top + r.height / 2);
      }
    });
    if (self.ResizeObserver) new ResizeObserver(() => draw(false)).observe(canvas);
    else addEventListener("resize", () => draw(false));

    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); status("The browser took the graphics context away. Waiting for it to come back\u2026"); });
    canvas.addEventListener("webglcontextrestored", () => {
      try { initGL(); } catch (e) { loadToken++; loading = null; busy = false; gl = null; fail(e.message); return; }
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
