/* Makes the two pictures of a round, away from the page so that its buttons stay quick.
 * Real: a piece of a scanned photograph with its measured height, cut out at a random place.
 * Generated: colour and height from the village game's network (assets/model_village/, run by universal.js) at a random seed and place.
 * Both then go through the same steps: one sun from the round's direction, slopes, cast shadows, darker hollows, one exposure.
 * A picture is made from its recipe alone, a text like photo~soil~120~344~-35~40 (kind, name, place, sun), so stored answers can be turned back into pictures. */
"use strict";
importScripts("universal.js?v=20261222");
const SIZE = 480, RIM = 48, N = SIZE + 2 * RIM, SCAN = 1024;      // the rim lets shadows fall in from outside the picture
let list = null, model = null, queue = Promise.resolve();
const scans = new Map();

async function get(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(path + ": " + r.status);
  return r;
}
async function pixels(path) {
  const bitmap = await createImageBitmap(await (await get(path)).blob(), { colorSpaceConversion: "none" });
  const x = new OffscreenCanvas(SCAN, SCAN).getContext("2d", { willReadFrequently: true });
  x.drawImage(bitmap, 0, 0);
  return x.getImageData(0, 0, SCAN, SCAN).data;
}
function scan(name) {
  if (!scans.has(name)) scans.set(name, Promise.all([pixels("real/scans/" + name + ".jpg"), pixels("real/scans/" + name + "_height.png")]));
  return scans.get(name);
}

/** A piece of a scan. The scans repeat without a seam, so the piece may run over the edge. */
async function photograph(name, x0, y0) {
  const [c, h] = await scan(name), color = new Uint8ClampedArray(N * N * 4), height = new Uint8ClampedArray(N * N * 4);
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const s = (((y0 - RIM + j) & 1023) * SCAN + ((x0 - RIM + i) & 1023)) * 4, d = (j * N + i) * 4;
    for (let k = 0; k < 3; k++) color[d + k] = c[s + k];
    height[d] = h[s];
  }
  return { color, height };
}
/** The same from the network, in four parts, so that the graphics card has time for the page between them. */
async function generated(name, seed, x0, y0) {
  const color = new Uint8ClampedArray(N * N * 4), height = new Uint8ClampedArray(N * N * 4), P = N / 2;
  model.setCode(name);
  for (let b = 0; b < 2; b++) for (let a = 0; a < 2; a++) {
    const m = model.maps(x0 - RIM + a * P, y0 - RIM + b * P, P, P, seed);
    for (let j = 0; j < P; j++) {
      const from = j * P * 4, to = ((b * P + j) * N + a * P) * 4;
      color.set(m.color.subarray(from, from + P * 4), to);
      height.set(m.height.subarray(from, from + P * 4), to);
    }
    await new Promise((go) => setTimeout(go, 0));
  }
  return { color, height };
}

const LINEAR = new Float32Array(256).map((_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); });
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const SRGB = new Uint8ClampedArray(4097).map((_, i) => { const c = i / 4096; return 255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055); });
const FILM = new Uint8ClampedArray(4097).map((_, i) => SRGB[Math.round(4096 * (1 - Math.exp(-1.2 * i / 512)))]);   // bright parts roll off, as in a photograph

/** Mean over (2r+1) x (2r+1) pixels. */
function blur(a, r) {
  let from = a;
  for (const [step, line] of [[1, N], [N, 1]]) {
    const to = new Float32Array(N * N);
    for (let l = 0; l < N; l++) {
      let sum = 0;
      for (let k = -r; k <= r; k++) sum += from[l * line + clamp(k, 0, N - 1) * step];
      for (let i = 0; i < N; i++) {
        to[l * line + i * step] = sum / (2 * r + 1);
        sum += from[l * line + Math.min(i + r + 1, N - 1) * step] - from[l * line + Math.max(i - r, 0) * step];
      }
    }
    from = to;
  }
  return from;
}

/** Colour and height in the sun. `relief`: how many pixels the highest places stand above the lowest.
 *  `turn`: degrees the sun stands to the right of straight up. `rise`: degrees it stands off the surface. */
function light(color, height, relief, turn, rise) {
  const t = (turn * Math.PI) / 180, e = (rise * Math.PI) / 180;
  const sx = Math.sin(t) * Math.cos(e), sy = -Math.cos(t) * Math.cos(e), sz = Math.sin(e);        // x right, y down, z out of the picture
  let h = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) h[i] = height[i * 4] / 255;
  h = blur(h, 1);                                                                                // 256 levels would show as steps on gentle slopes
  const hollow = blur(h, 10), out = new Float32Array(SIZE * SIZE * 3), bright = new Float32Array(SIZE * SIZE);
  const STEPS = 16, soft = Math.max(0.6, 0.06 * relief), way = new Int32Array(STEPS), high = new Float32Array(STEPS);
  let steps = 0;                                                                                 // places towards the sun, and how high its ray is there
  for (let k = 1; k <= STEPS; k++) {
    const d = (k * relief) / STEPS, x = Math.round((d * sx) / sz), y = Math.round((d * sy) / sz);
    if (Math.abs(x) > RIM || Math.abs(y) > RIM) break;
    way[steps] = y * N + x; high[steps++] = d;
  }
  for (let j = 0; j < SIZE; j++) for (let i = 0; i < SIZE; i++) {
    const p = (j + RIM) * N + i + RIM, z = h[p] * relief;
    const gx = (h[p + 1] - h[p - 1]) * 0.5 * relief, gy = (h[p + N] - h[p - N]) * 0.5 * relief;
    let sun = Math.max(0, (sz - gx * sx - gy * sy) / Math.sqrt(gx * gx + gy * gy + 1));
    if (sun > 0) {
      let over = 0;
      for (let k = 0; k < steps && z + high[k] < relief; k++) {
        const o = h[p + way[k]] * relief - z - high[k];
        if (o > over) over = o;
      }
      sun *= 1 - clamp(over / soft, 0, 1);
    }
    const sky = clamp(0.75 + 1.6 * (h[p] - hollow[p]), 0.3, 1.1), q = (j * SIZE + i) * 3;
    out[q] = LINEAR[color[p * 4]] * (1.55 * sun + 0.42 * sky);
    out[q + 1] = LINEAR[color[p * 4 + 1]] * (1.46 * sun + 0.47 * sky);
    out[q + 2] = LINEAR[color[p * 4 + 2]] * (1.32 * sun + 0.56 * sky);
    bright[j * SIZE + i] = 0.3 * out[q] + 0.59 * out[q + 1] + 0.11 * out[q + 2];
  }
  // Exposure by the brightness that 60 of 100 pixels stay under.
  const some = bright.filter((_, i) => i % 7 === 0).sort(), gain = 512 * Math.pow(0.2 / Math.max(1e-4, some[Math.floor(some.length * 0.6)]), 0.7), im = new ImageData(SIZE, SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    for (let k = 0; k < 3; k++) im.data[i * 4 + k] = FILM[Math.min(4096, (out[i * 3 + k] * gain + 0.5) | 0)];
    im.data[i * 4 + 3] = 255;
  }
  return im;
}

async function picture(recipe) {
  const [kind, name, ...rest] = recipe.split("~"), n = rest.map(Number);
  if (kind !== "photo" && kind !== "net." + list.model) throw new Error("another version of the network made this: " + kind);
  const m = kind === "photo" ? await photograph(name, n[0], n[1]) : await generated(name, n[0], n[1], n[2]);
  const [turn, rise] = n.slice(-2), relief = list.materials.find((x) => (kind === "photo" ? x.scan : x.net) === name).relief;
  const c = new OffscreenCanvas(SIZE, SIZE);
  c.getContext("2d").putImageData(light(m.color, m.height, relief, turn, rise), 0, 0);
  return c.convertToBlob({ type: "image/jpeg", quality: 0.9 });
}

async function start() {
  list = await (await get("real/materials.json")).json();
  model = await UniversalModel.load("model_village/", { canvas: new OffscreenCanvas(16, 16) });
  await picture("net." + list.model + "~" + list.materials[0].net + "~1~0~0~0~40");                               // the shaders are compiled at the first use
  return list;
}
onmessage = (e) => {
  const { id, recipes } = e.data;
  queue = queue.then(async () => {
    try { postMessage({ id, result: recipes ? [await picture(recipes[0]), await picture(recipes[1])] : await start() }); }
    catch (err) { postMessage({ id, error: String(err.message || err) }); }
  });
};
