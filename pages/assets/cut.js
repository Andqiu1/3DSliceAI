/* Cutting demo.
 *
 * Slices a stored block of a 3D solid texture.  The blocks are listed in assets/cut/index.json and were
 * generated ahead of time; no network runs here.  Each block is two atlases of its z slices (color as
 * JPEG, height as 8-bit PNG), repacked into one RGBA 3D texture: rgb = color, a = height.
 *
 * A fragment shader ray casts the block.  The cut is one surface shared by both halves: its signed
 * distance from the cutting plane is (height - 0.5) * relief depth, with the height read at the point
 * projected onto the plane.  The first half is the block on one side of that surface and the second
 * half is the block on the other side, so they fit together whatever the relief is.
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
  const DEFAULTS = { tilt: 0, turn: 0, pos: 0, gap: 6, open: 52, relief: null, tool: "hammer", yaw: 0.16, pitch: 0.42 };
  const fmt = (n) => Math.round(n).toLocaleString("en-US");

  const VS = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

  const FS = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D uVol;
uniform vec2 uRes, uTan;
uniform vec3 uCam, uRight, uUp, uFwd;
uniform vec3 uHalf, uN, uT1, uT2, uHinge;
uniform mat3 uRotA, uRotB;
uniform float uD, uGap, uRelief, uSkin, uLod, uVox;
uniform int uMode;
out vec4 o;
const int STEPS = 64;

vec3 tc(vec3 p) { return vec3(p.x / uHalf.x, -p.y / uHalf.y, p.z / uHalf.z) * 0.5 + 0.5; }
float hgt(vec3 p) { return textureLod(uVol, tc(p), uLod).a; }

// Offset of p from the shared cut surface: negative on the first half's side, positive on the second's.
float surf(vec3 p) {
  float u = dot(uN, p) - uD;
  return u - (hgt(p - u * uN) - 0.5) * uRelief;
}

// First point of one half along a ray, in block coordinates.  sg = -1 for the first half, +1 for the second.
bool trace(vec3 ro, vec3 rd, float sg, out float tHit, out vec3 p, out vec3 fn, out float cut) {
  tHit = 0.0; p = vec3(0.0); fn = vec3(0.0); cut = 0.0;
  vec3 inv = 1.0 / rd;
  vec3 a = (-uHalf - ro) * inv, b = (uHalf - ro) * inv;
  vec3 lo = min(a, b), hi = max(a, b);
  float t0 = max(max(lo.x, lo.y), lo.z), t1 = min(min(hi.x, hi.y), hi.z);
  if (t0 >= t1 || t0 <= 0.0) return false;
  fn = -sign(rd) * step(vec3(t0), lo);              // the box face the ray enters through

  // w is the distance from the plane, counted positive into this half.  Beyond +hr the point is surely
  // inside the half, beyond -hr surely outside; only the slab between needs the height.
  float hr = 0.5 * uRelief;
  float w0 = sg * (dot(uN, ro) - uD), dw = sg * dot(uN, rd);
  float ts = t0, w = w0 + dw * t0;
  if (w > hr) { tHit = t0; p = ro + rd * t0; return true; }
  if (w < -hr) {
    if (dw <= 0.0) return false;
    ts = (-hr - w0) / dw;
    if (ts >= t1) return false;
  }
  float te = t1; bool closes = false;
  if (dw > 0.0) { float tx = (hr - w0) / dw; if (tx <= te) { te = tx; closes = true; } }
  else if (dw < 0.0) te = min(te, (-hr - w0) / dw);

  if (sg * surf(ro + rd * ts) > 0.0) {              // already inside where the ray enters the box
    tHit = ts; p = ro + rd * ts; cut = ts > t0 ? 1.0 : 0.0; return true;
  }
  float span = max(te - ts, 0.0);
  int n = int(clamp(ceil(span / uVox), 1.0, float(STEPS)));
  float dt = span / float(n), tp = ts;
  for (int i = 1; i <= STEPS; i++) {
    if (i > n) break;
    float t = ts + dt * float(i);
    if (sg * surf(ro + rd * t) > 0.0) {
      float ta = tp, tb = t;
      for (int k = 0; k < 6; k++) {
        float tm = 0.5 * (ta + tb);
        if (sg * surf(ro + rd * tm) > 0.0) tb = tm; else ta = tm;
      }
      tHit = tb; p = ro + rd * tb; cut = 1.0; return true;
    }
    tp = t;
  }
  if (closes) { tHit = te; p = ro + rd * te; cut = 1.0; return true; }
  return false;
}

void main() {
  vec2 uv = gl_FragCoord.xy / uRes * 2.0 - 1.0;
  vec3 rd = normalize(uFwd + uv.x * uTan.x * uRight + uv.y * uTan.y * uUp);
  float best = 1e9, CUT = 0.0, SG = 0.0; vec3 P = vec3(0.0), FN = vec3(0.0); mat3 R = mat3(1.0);
  for (int h = 0; h < 2; h++) {
    float sg = h == 0 ? -1.0 : 1.0;
    mat3 rot = h == 0 ? uRotA : uRotB;
    mat3 back = transpose(rot);
    vec3 ro2 = back * (uCam - uHinge) + uHinge - sg * 0.5 * uGap * uN;
    vec3 rd2 = back * rd;
    rd2 += 1e-6 * (vec3(1.0) - abs(sign(rd2)));
    float t, cut; vec3 p, fn;
    if (trace(ro2, rd2, sg, t, p, fn, cut) && t < best) { best = t; P = p; FN = fn; CUT = cut; SG = sg; R = rot; }
  }
  if (best > 1e8) {
    o = vec4(mix(vec3(0.040, 0.048, 0.045), vec3(0.078, 0.094, 0.087), 0.5 + 0.5 * uv.y), 1.0);
    return;
  }

  // Tangent frame of the face as seen from outside (A to the right, B up, N0 outward), and the factor k
  // that turns the height into elevation along N0.
  vec3 A, B, N0, q = P; float k;
  if (CUT > 0.5) {
    float u = dot(uN, P) - uD;
    q = P - u * uN; A = SG * uT1; B = uT2; N0 = -SG * uN; k = -SG * uRelief;
  } else {
    vec3 an = abs(FN);
    if (an.y > an.x && an.y > an.z) { N0 = vec3(0.0, sign(FN.y), 0.0); B = vec3(0.0, 0.0, -N0.y); }
    else if (an.x > an.z) { N0 = vec3(sign(FN.x), 0.0, 0.0); B = vec3(0.0, 1.0, 0.0); }
    else { N0 = vec3(0.0, 0.0, sign(FN.z)); B = vec3(0.0, 1.0, 0.0); }
    A = cross(B, N0);
    k = uSkin;                                      // shading only: the outer faces stay flat
  }
  float e = uVox * max(1.0, exp2(uLod));
  vec2 g = k * vec2(hgt(q + A * e) - hgt(q - A * e), hgt(q + B * e) - hgt(q - B * e)) / (2.0 * e);
  vec3 ts = normalize(vec3(-g, 1.0));               // tangent-space normal, OpenGL convention
  vec3 N = R * normalize(ts.x * A + ts.y * B + ts.z * N0);

  vec4 tex = textureLod(uVol, tc(P), uLod);
  // A key light from the upper left and a weaker fill from the right, both on the viewer's side,
  // so no face that can be seen is left in the dark.
  vec3 key = normalize(-0.45 * uRight + 0.60 * uUp - 0.66 * uFwd);
  vec3 fill = normalize(0.62 * uRight + 0.15 * uUp - 0.77 * uFwd);
  vec3 col;
  if (uMode == 0) col = tex.rgb * (0.28 + 0.66 * max(dot(N, key), 0.0) + 0.28 * max(dot(N, fill), 0.0));
  else if (uMode == 1) col = tex.rgb;
  else if (uMode == 2) col = vec3(tex.a);
  else col = ts * 0.5 + 0.5;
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
      uni[name] = gl.getUniformLocation(prog, name);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);   // one triangle over the view
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    tex = null;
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
      Number.isInteger(b.cols) && Number.isInteger(b.rows) && b.cols * b.rows >= b.size[2] && b.color && b.height;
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
      const [c, h] = await Promise.all([fetchImage(BASE + b.color), fetchImage(BASE + b.height)]);
      if (token !== loadToken) return;
      for (const im of [c.image, h.image]) {
        if (im.width !== b.cols * W || im.height !== b.rows * H) throw new Error("an atlas of " + b.label + " does not match the size in index.json");
      }
      const voxels = await pack(b, c.image, h.image, token);
      if (!voxels || token !== loadToken) return;
      if (c.image.close) { c.image.close(); h.image.close(); }

      if (!tex) tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, W, H, D, 0, gl.RGBA, gl.UNSIGNED_BYTE, voxels);
      gl.generateMipmap(gl.TEXTURE_3D);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      for (const wrap of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, wrap, gl.CLAMP_TO_EDGE);
      const err = gl.getError();
      if (err) throw new Error("WebGL error 0x" + err.toString(16) + " while storing the block");

      block = b; loading = null;
      const big = Math.max(W, H, D);
      half = [W / big, H / big, D / big]; vox = 2 / big;       // the longest side spans -1..1
      reliefMax = Math.round(RELIEF_CAP * big);                // relief depth is set in voxels
      $("cRelief").max = reliefMax;
      st.relief = startRelief(b);                              // a property of the material: set it per block
      $("cRelief").value = st.relief;
      $("cSize").textContent = W + " × " + H + " × " + D + " voxels · " + ((c.bytes + h.bytes) / 1e6).toFixed(1) + " MB";
      $("cGen").textContent = (b.params > 0 ? (b.params / 1e6).toFixed(2) + " M parameters" : "size not given") +
        " · " + (b.steps > 0 ? "step " + fmt(b.steps) : "steps not given");
      const note = $("cBlockNote");
      note.hidden = !b.note; note.textContent = b.note || "";
      status("");
      labels(); draw(false);
    } catch (e) {
      if (token !== loadToken) return;
      loading = null;
      const why = "Could not load " + b.label + ": " + (e && e.message ? e.message : e) + ".";
      if (block) { status(why + " Still showing " + block.label + "."); press(block.name); }
      else { status(""); fail(why); }
    }
  }

  // ---- geometry of the current cut -------------------------------------------------------------
  function scene() {
    const tilt = st.tilt * Math.PI / 180, turn = st.turn * Math.PI / 180;
    const n = [Math.cos(tilt) * Math.cos(turn), Math.sin(tilt), Math.cos(tilt) * Math.sin(turn)];
    const t1 = norm(cross(n, [0, 1, 0])), t2 = cross(t1, n);
    const reach = (v) => Math.abs(v[0]) * half[0] + Math.abs(v[1]) * half[1] + Math.abs(v[2]) * half[2];
    const d = st.pos / 100 * 0.9 * reach(n);
    // A saw leaves the face flat.  A hammer leaves the learned relief.  Same plane, same color either way.
    const gap = st.gap / 100, relief = st.tool === "saw" ? 0 : st.relief * vox, open = st.open * Math.PI / 180;
    // The outer faces are lit with half the relief of a surface map.  A height that stands for a break
    // says nothing about faces that were never broken, so those are lit flat.
    const skin = block && block.reliefSource === "fracture" ? 0 : 0.5 * relief;
    const rotA = rotation(t2, -open), rotB = rotation(t2, open);

    // Corners of the two halves: the box corners on each side, and the points where the plane crosses an edge.
    const corners = [], sides = [], rim = [];
    for (let i = 0; i < 8; i++) corners.push([i & 1 ? half[0] : -half[0], i & 2 ? half[1] : -half[1], i & 4 ? half[2] : -half[2]]);
    for (let i = 0; i < 8; i++) {
      const u = dot(n, corners[i]) - d;
      sides.push(u < 0 ? -1 : 1);
      for (const bit of [1, 2, 4]) {
        if (i & bit) continue;
        const u2 = dot(n, corners[i | bit]) - d;
        if ((u < 0) !== (u2 < 0)) rim.push(add(corners[i], add(corners[i | bit], corners[i], -1), u / (u - u2)));
      }
    }
    // The halves open like a book towards +t1, hinged on the far end of the cut.
    const far = rim.length ? Math.min.apply(null, rim.map((p) => dot(p, t1))) : -reach(t1);
    const hinge = add(add([0, 0, 0], n, d), t1, far);
    const place = (p, sg) => add(apply(sg < 0 ? rotA : rotB, add(add(p, n, sg * gap / 2), hinge, -1)), hinge, 1);
    const pts = corners.map((p, i) => place(p, sides[i]));     // where they are drawn, to aim and fit the camera
    const bulge = reliefMax * vox / 2;                         // how far the deepest relief can reach past the plane
    for (const p of rim) pts.push(place(add(p, n, bulge), -1), place(add(p, n, -bulge), 1));
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const p of pts) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
    const centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    return { n, t1, t2, d, gap, relief, skin, hinge, rotA, rotB, centre, pts };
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

    gl.viewport(0, 0, bw, bh);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.uniform1i(uni.uVol, 0);
    gl.uniform2f(uni.uRes, bw, bh); gl.uniform2f(uni.uTan, FOV_TAN * aspect, FOV_TAN);
    gl.uniform3fv(uni.uCam, cam); gl.uniform3fv(uni.uRight, right); gl.uniform3fv(uni.uUp, up); gl.uniform3fv(uni.uFwd, fwd);
    gl.uniform3fv(uni.uHalf, half); gl.uniform3fv(uni.uN, s.n); gl.uniform3fv(uni.uT1, s.t1); gl.uniform3fv(uni.uT2, s.t2);
    gl.uniform3fv(uni.uHinge, s.hinge);
    gl.uniformMatrix3fv(uni.uRotA, false, columns(s.rotA)); gl.uniformMatrix3fv(uni.uRotB, false, columns(s.rotB));
    gl.uniform1f(uni.uD, s.d); gl.uniform1f(uni.uGap, s.gap); gl.uniform1f(uni.uRelief, s.relief); gl.uniform1f(uni.uSkin, s.skin);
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
    const big = Math.max.apply(null, b.size);
    const own = Number.isFinite(b.relief) ? Math.abs(b.relief) : 0.07 * big;
    return Math.min(Math.round(own), Math.round(RELIEF_CAP * big));
  }
  const SLIDERS = [["cTilt", "tilt"], ["cTurn", "turn"], ["cPos", "pos"], ["cGap", "gap"], ["cOpen", "open"], ["cRelief", "relief"]];
  function labels() {
    $("cTiltV").textContent = st.tilt + "°"; $("cTurnV").textContent = st.turn + "°";
    $("cPosV").textContent = (st.pos > 0 ? "+" : "") + st.pos + "%";
    $("cGapV").textContent = st.gap + "%"; $("cOpenV").textContent = st.open + "°";
    const sawn = st.tool === "saw";
    $("cReliefV").textContent = sawn ? "flat" : st.relief + " vox";
    $("cRelief").disabled = sawn;
    const own = block && Number.isFinite(block.relief) ? Math.abs(block.relief) : null;
    const simulated = block && block.reliefSource === "fracture";
    $("cReliefOut").textContent = sawn ? "flat · a saw cut has no relief" : st.relief + " voxels on screen · " +
      (own == null ? "not measured" : simulated ? "about " + Math.round(own) + " in the simulated break"
        : own < 0.5 ? "under 1 voxel measured" : "about " + Math.round(own) + " measured");
  }
  function syncSliders() {
    for (const [id, key] of SLIDERS) $(id).value = st[key];
    document.querySelectorAll("[data-ctool]").forEach((o) => o.setAttribute("aria-pressed", o.dataset.ctool === st.tool));
  }

  function wire() {
    for (const [id, key] of SLIDERS) {
      $(id).addEventListener("input", (e) => { st[key] = +e.target.value; labels(); draw(true); });
    }
    document.querySelectorAll("[data-cview]").forEach((b) => b.addEventListener("click", () => {
      st.mode = +b.dataset.cview;
      document.querySelectorAll("[data-cview]").forEach((o) => o.setAttribute("aria-pressed", o === b));
      draw(false);
    }));
    document.querySelectorAll("[data-ctool]").forEach((b) => b.addEventListener("click", () => {
      st.tool = b.dataset.ctool;
      syncSliders(); labels(); draw(false);
    }));
    $("cReset").addEventListener("click", () => {
      Object.assign(st, DEFAULTS, { relief: block ? startRelief(block) : null });
      syncSliders(); labels(); draw(false);
    });
    $("cClose").addEventListener("click", () => { st.gap = 0; st.open = 0; syncSliders(); labels(); draw(false); });

    let drag = null;
    const orbit = (dyaw, dpitch) => {
      st.yaw += dyaw; st.pitch = Math.max(-1.45, Math.min(1.45, st.pitch + dpitch)); draw(true);
    };
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      orbit(-(e.clientX - drag.x) * 0.008, (e.clientY - drag.y) * 0.008);
      drag = { x: e.clientX, y: e.clientY };
    });
    const release = () => { drag = null; canvas.classList.remove("drag"); };
    canvas.addEventListener("pointerup", release); canvas.addEventListener("pointercancel", release);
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
