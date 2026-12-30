/* Makes the pictures of a round, away from the page so that its buttons stay quick.
 * Real: a piece of a scanned photograph with its measured height, cut out at a random place.
 * Generated: colour and height from a network, run by universal.js, at a random seed and place: the village game's (assets/model_village/),
 * or for a few materials the shared one (assets/model_height/).
 * Both then go through the same steps: the same zoom, one sun, slopes, cast shadows, darker hollows, one exposure.
 *
 * A picture is made from its recipe alone, so stored answers can be turned back into pictures:
 *   scan~<photograph>~<x>~<y>~<zoom>~<way>~<turn>~<rise>            net.<version>~<material>~<seed>~<x>~<y>~<zoom>~<turn>~<rise>
 * zoom: pixels of the scan or of the network per 100 pixels of the picture. way: 0 to 7, quarter turns, and 4 more if mirrored.
 * turn and rise: where the sun stands, in degrees. Answers from before 22 December 2026, 13:00 (Pacific), have no zoom and no way: 100 and 0,
 * and their photographs are called photo instead of scan. */
"use strict";
importScripts("universal.js?v=20261230a");
const SIZE = 480, RIM = 48, N = SIZE + 2 * RIM;      // the rim lets shadows fall in from outside the picture
const PART = 288;                                    // the network always makes parts of this size, so that the card needs one set of buffers
let list = null, queue = Promise.resolve();
const scans = new Map(), models = new Map();

async function get(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(path + ": " + r.status);
  return r;
}
const canvas = (w) => new OffscreenCanvas(w, w).getContext("2d", { willReadFrequently: true });
const bitmap = async (path) => createImageBitmap(await (await get(path)).blob(), { colorSpaceConversion: "none" });
function scan(name) {
  if (!scans.has(name)) {
    const both = Promise.all([bitmap("real/scans/" + name + ".jpg"), bitmap("real/scans/" + name + "_height.png")]);
    both.catch(() => scans.delete(name));
    scans.set(name, both);
  }
  return scans.get(name);
}
/** A square canvas at the size of the picture with its rim. */
function fit(c) {
  if (c.canvas.width === N) return c.getImageData(0, 0, N, N).data;
  const to = canvas(N);
  to.imageSmoothingQuality = "high";
  to.drawImage(c.canvas, 0, 0, N, N);
  return to.getImageData(0, 0, N, N).data;
}

/** A piece of a scan. The scans repeat without a seam, so the piece may run over the edge. */
async function photograph(name, x, y, zoom, way) {
  const M = 2 * Math.round((N * zoom) / 200);
  const [color, height] = (await scan(name)).map((im) => {
    const c = canvas(M);
    c.translate(M / 2, M / 2); c.rotate(((way & 3) * Math.PI) / 2); if (way & 4) c.scale(-1, 1); c.translate(-M / 2 - x, -M / 2 - y);
    c.fillStyle = c.createPattern(im, "repeat");
    c.fillRect(x - 1, y - 1, M + 2, M + 2);
    return fit(c);
  });
  return { color, height };
}
function network(version) {
  if (!list.models[version]) throw new Error("another version of the network made this: " + version);
  if (!models.has(version)) {
    const m = UniversalModel.load(list.models[version], { canvas: new OffscreenCanvas(16, 16) }).then(async (got) => { await got.compile(); return got; });
    m.catch(() => models.delete(version));
    models.set(version, m);
  }
  return models.get(version);
}
/** The same from a network, in parts and slowly, so that the graphics card always has time for the page. */
async function generated(model, name, seed, x0, y0, zoom) {
  const M = 2 * Math.round((N * zoom) / 200), c = canvas(M), h = canvas(M);
  model.setCode(name);
  for (let b = 0; b < M; b += PART) for (let a = 0; a < M; a += PART) {
    const m = await model.mapsAside(x0 + a, y0 + b, PART, PART, seed, 8);
    c.putImageData(new ImageData(m.color, PART, PART), a, b);
    h.putImageData(new ImageData(m.height, PART, PART), a, b);
  }
  return { color: fit(c), height: fit(h) };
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
  const [kind, name, ...rest] = recipe.split("~"), n = rest.map(Number), real = kind === "scan";
  const m = real ? await photograph(name, n[0], n[1], n[2], n[3]) : await generated(await network(kind.slice(4)), name, n[0], n[1], n[2], n[3]);
  const [zoom, turn, rise] = real ? [n[2], n[4], n[5]] : n.slice(-3), relief = ((real ? list.scans[name] : list.materials.find((x) => x.net === name && kind === "net." + x.model).relief) * 100) / zoom;
  const c = new OffscreenCanvas(SIZE, SIZE);
  c.getContext("2d").putImageData(light(m.color, m.height, Math.min(relief, 36), turn, rise), 0, 0);
  return c.convertToBlob({ type: "image/jpeg", quality: 0.9 });
}

async function start() {
  list = await (await get("real/materials.json")).json();
  await network(list.materials[0].model);
  return list;
}
onmessage = (e) => {
  const { id, recipes } = e.data;
  queue = queue.then(async () => {
    try {
      let result;
      if (!recipes) result = await start();
      else { result = []; for (const r of recipes) result.push(await picture(r)); }
      postMessage({ id, result });
    }
    catch (err) { postMessage({ id, error: String(err.message || err) }); }
  });
};
